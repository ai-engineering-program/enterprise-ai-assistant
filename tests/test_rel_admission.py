import asyncio

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from starlette.requests import Request

from app.reliability.admission import (
    ACTION_ADMIT,
    ACTION_QUEUE,
    ACTION_REJECT,
    DISCIPLINE_FIFO,
    DISCIPLINE_LIFO,
    EVENT_ADMITTED,
    EVENT_COMPLETED,
    EVENT_REJECTED,
    REASON_DEADLINE,
    REASON_EVICTED,
    REASON_QUEUE_FULL,
    REASON_WAIT_TIMEOUT,
    AdmissionController,
    AdmissionRejected,
    ConcurrencyLimit,
    HoldTimeEstimator,
    Ticket,
    decide_admission,
    expected_wait_s,
    install_admission,
    make_admission_dependency,
    parse_deadline_header,
    rejection_response,
    retry_after_seconds,
)
from app.reliability.deadline import request_deadline
from app.reliability.vtime import ManualClock, now, run_virtual


def _run(coro):
    """Сценарий под страховочным таймаутом: взаимная блокировка даёт падение, а не зависание."""

    async def guarded():
        return await asyncio.wait_for(coro, timeout=100_000)

    return run_virtual(guarded())


def _decide(**kw):
    base = dict(in_flight=0, waiting=0, limit=4, max_waiting=2, mean_hold_s=2.0)
    base.update(kw)
    return decide_admission(**base)


# ---------------------------------------------------------------- Задание 1


@pytest.mark.unit
class TestExpectedWait:
    def test_free_slot_no_wait(self):
        assert expected_wait_s(in_flight=3, waiting=0, limit=4, mean_hold_s=2.0) == 0.0

    def test_littles_law_queue(self):
        # (waiting + 1) * W / N = 6 * 2.5 / 48
        w = expected_wait_s(in_flight=48, waiting=5, limit=48, mean_hold_s=2.5)
        assert w == pytest.approx(6 * 2.5 / 48)

    def test_full_without_queue_waits_one_turn(self):
        assert expected_wait_s(in_flight=4, waiting=0, limit=4, mean_hold_s=2.0) == pytest.approx(0.5)

    def test_lifo_newcomer_jumps_queue(self):
        w = expected_wait_s(in_flight=4, waiting=10, limit=4, mean_hold_s=2.0, discipline=DISCIPLINE_LIFO)
        assert w == pytest.approx(0.5)

    def test_slots_busy_even_if_in_flight_above_limit(self):
        w = expected_wait_s(in_flight=6, waiting=0, limit=4, mean_hold_s=2.0)
        assert w == pytest.approx(0.5)

    @pytest.mark.parametrize(
        "kw",
        [
            dict(limit=0),
            dict(mean_hold_s=0.0),
            dict(mean_hold_s=float("nan")),
            dict(mean_hold_s=float("inf")),
            dict(waiting=-1),
            dict(in_flight=-1),
            dict(discipline="random"),
        ],
    )
    def test_validation(self, kw):
        base = dict(in_flight=1, waiting=0, limit=4, mean_hold_s=2.0)
        base.update(kw)
        with pytest.raises(ValueError):
            expected_wait_s(**base)


@pytest.mark.unit
class TestRetryAfter:
    def test_ceil_and_minimum(self):
        assert retry_after_seconds(2.1) == 3
        assert retry_after_seconds(0.0) == 1
        assert retry_after_seconds(0.2) == 1

    def test_maximum(self):
        assert retry_after_seconds(500) == 60
        assert retry_after_seconds(500, maximum=120) == 120

    def test_float_noise_does_not_add_second(self):
        assert retry_after_seconds(2.0000000000000004) == 2

    def test_jitter_uses_rng(self):
        assert retry_after_seconds(10, jitter=0.5, rng=lambda: 1.0) == 15
        assert retry_after_seconds(10, jitter=0.5, rng=lambda: 0.0) == 10
        assert retry_after_seconds(10, jitter=0.5) == 10

    @pytest.mark.parametrize(
        "kw",
        [dict(wait_s=-1), dict(wait_s=float("nan")), dict(wait_s=float("inf")), dict(minimum=0),
         dict(minimum=5, maximum=2), dict(jitter=-0.1)],
    )
    def test_validation(self, kw):
        base = dict(wait_s=1.0)
        base.update(kw)
        with pytest.raises(ValueError):
            retry_after_seconds(**base)


@pytest.mark.unit
class TestHoldTimeEstimator:
    def test_initial_then_first_observation_replaces(self):
        est = HoldTimeEstimator(initial_s=5.0)
        assert est.mean_s == 5.0 and est.count == 0
        est.observe(2.0)
        assert est.mean_s == 2.0 and est.count == 1

    def test_ewma(self):
        est = HoldTimeEstimator(alpha=0.5)
        est.observe(2.0)
        est.observe(4.0)
        assert est.mean_s == pytest.approx(3.0)

    def test_floor(self):
        est = HoldTimeEstimator(floor_s=0.01)
        est.observe(0.0)
        assert est.mean_s == 0.01

    def test_bad_observation(self):
        est = HoldTimeEstimator()
        for bad in (-1.0, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                est.observe(bad)
        assert est.count == 0


@pytest.mark.unit
class TestDecideAdmission:
    def test_free_slot_admits(self):
        v = _decide(in_flight=2)
        assert v.action == ACTION_ADMIT and v.expected_wait_s == 0.0 and v.reason is None

    def test_busy_queues(self):
        v = _decide(in_flight=4, waiting=1)
        assert v.action == ACTION_QUEUE
        assert v.expected_wait_s == pytest.approx(2 * 2.0 / 4)
        assert not v.evict_oldest

    def test_queue_full_rejects_fifo(self):
        v = _decide(in_flight=4, waiting=2)
        assert v.action == ACTION_REJECT and v.reason == REASON_QUEUE_FULL
        assert v.expected_wait_s == pytest.approx(3 * 2.0 / 4)

    def test_no_queue_configured(self):
        v = _decide(in_flight=4, waiting=0, max_waiting=0)
        assert v.action == ACTION_REJECT and v.reason == REASON_QUEUE_FULL

    def test_lifo_full_queue_evicts_oldest(self):
        v = _decide(in_flight=4, waiting=2, discipline=DISCIPLINE_LIFO)
        assert v.action == ACTION_QUEUE and v.evict_oldest
        assert v.expected_wait_s == pytest.approx(0.5)

    def test_lifo_without_queue_still_rejects(self):
        v = _decide(in_flight=4, waiting=0, max_waiting=0, discipline=DISCIPLINE_LIFO)
        assert v.action == ACTION_REJECT and v.reason == REASON_QUEUE_FULL

    def test_deadline_too_short_for_wait_plus_service(self):
        # ожидание 1.5 с (waiting=2 -> 3 * 2 / 4), нужно 1 с работы, осталось 2 с
        v = _decide(in_flight=4, waiting=2, max_waiting=5, remaining_s=2.0, service_s=1.0)
        assert v.action == ACTION_REJECT and v.reason == REASON_DEADLINE
        assert v.expected_wait_s == pytest.approx(1.5)

    def test_deadline_boundary_is_accepted(self):
        v = _decide(in_flight=4, waiting=2, max_waiting=5, remaining_s=2.5, service_s=1.0)
        assert v.action == ACTION_QUEUE

    def test_deadline_checked_even_with_free_slot(self):
        v = _decide(in_flight=0, remaining_s=0.3, service_s=0.5)
        assert v.action == ACTION_REJECT and v.reason == REASON_DEADLINE

    def test_expired_deadline_always_rejects(self):
        v = _decide(in_flight=0, remaining_s=0.0, service_s=0.0)
        assert v.action == ACTION_REJECT and v.reason == REASON_DEADLINE
        v = _decide(in_flight=0, remaining_s=-3.0)
        assert v.reason == REASON_DEADLINE

    def test_deadline_has_priority_over_queue_full(self):
        v = _decide(in_flight=4, waiting=2, remaining_s=0.1, service_s=0.0)
        assert v.reason == REASON_DEADLINE

    def test_unbounded_remaining_ok(self):
        assert _decide(in_flight=0, remaining_s=float("inf")).action == ACTION_ADMIT

    @pytest.mark.parametrize(
        "kw",
        [dict(max_waiting=-1), dict(service_s=-1.0), dict(remaining_s=float("nan")), dict(discipline="x"),
         dict(limit=0), dict(mean_hold_s=0.0)],
    )
    def test_validation(self, kw):
        with pytest.raises(ValueError):
            _decide(**kw)


# ---------------------------------------------------------------- Задание 2


def _controller(limit=2, **kw):
    kw.setdefault("estimator", HoldTimeEstimator(initial_s=2.0))
    return AdmissionController(limit, **kw)


@pytest.mark.unit
class TestConcurrencyLimit:
    def test_clamp_and_notify(self):
        lim = ConcurrencyLimit(4, minimum=2, maximum=8)
        seen = []
        lim.subscribe(seen.append)
        lim.limit = 100
        lim.limit = 100
        lim.limit = 0
        assert lim.limit == 2 and seen == [8, 2]


@pytest.mark.unit
class TestAdmitBasics:
    def test_immediate_admit_and_release(self):
        async def scenario():
            c = _controller(2, clock=now)
            t1 = await c.admit()
            t2 = await c.admit()
            assert (c.in_flight, c.waiting) == (2, 0)
            assert t1.waited_s == 0.0 and not t1.queued
            await asyncio.sleep(3)
            t1.release()
            t1.release()  # идемпотентно
            assert c.in_flight == 1
            assert c.estimator.mean_s == pytest.approx(3.0)
            t2.release(ok=False)
            s = c.stats()
            assert (s.admitted, s.completed, s.failed, s.in_flight) == (2, 2, 1, 0)

        _run(scenario())

    def test_queue_full_rejects_instantly_with_retry_after(self):
        async def scenario():
            c = _controller(1, max_waiting=0, clock=now)
            await c.admit()
            t0 = now()
            with pytest.raises(AdmissionRejected) as info:
                await c.admit()
            assert now() == t0
            assert info.value.reason == REASON_QUEUE_FULL
            assert info.value.retry_after_s == 2  # (0+1) * 2.0 / 1
            assert c.stats().rejected[REASON_QUEUE_FULL] == 1

        _run(scenario())

    def test_limit_never_exceeded_and_fifo_order(self):
        async def scenario():
            c = _controller(2, max_waiting=10, clock=now)
            peak = 0
            order = []

            async def worker(i):
                nonlocal peak
                async with c.slot():
                    order.append(i)
                    peak = max(peak, c.in_flight)
                    await asyncio.sleep(1)

            tasks = []
            for i in range(6):
                tasks.append(asyncio.create_task(worker(i)))
                await asyncio.sleep(0)
            await asyncio.gather(*tasks)
            assert peak == 2
            assert order == [0, 1, 2, 3, 4, 5]
            assert now() == pytest.approx(3.0)
            assert c.in_flight == 0 and c.waiting == 0
            assert c.stats().queued == 4

        _run(scenario())

    def test_waited_s_reported(self):
        async def scenario():
            c = _controller(1, max_waiting=3, clock=now)
            first = await c.admit()
            task = asyncio.create_task(c.admit())
            await asyncio.sleep(4)
            first.release()
            second = await task
            assert second.queued and second.waited_s == pytest.approx(4.0)
            assert c.stats().wait_total_s == pytest.approx(4.0)

        _run(scenario())

    def test_slot_releases_on_error_and_marks_failed(self):
        async def scenario():
            c = _controller(1, clock=now)
            with pytest.raises(RuntimeError):
                async with c.slot():
                    raise RuntimeError("boom")
            s = c.stats()
            assert s.in_flight == 0 and s.failed == 1

        _run(scenario())

    def test_sync_ticket_context_manager(self):
        async def scenario():
            c = _controller(1, clock=now)
            with await c.admit() as ticket:
                assert isinstance(ticket, Ticket)
            assert c.in_flight == 0

        _run(scenario())


@pytest.mark.unit
class TestDeadlineAwareAdmission:
    def test_rejected_when_wait_does_not_fit(self):
        async def scenario():
            c = _controller(1, max_waiting=5, clock=now)
            await c.admit()
            for _ in range(2):
                asyncio.create_task(c.admit())
            await asyncio.sleep(0)
            # waiting=2 -> ожидание 3 * 2 / 1 = 6 с
            t0 = now()
            with pytest.raises(AdmissionRejected) as info:
                await c.admit(remaining_s=5.0, service_s=0.5)
            assert info.value.reason == REASON_DEADLINE and now() == t0
            assert info.value.retry_after_s == 6

        _run(scenario())

    def test_context_deadline_is_used(self):
        async def scenario():
            c = _controller(1, max_waiting=5, clock=now)
            await c.admit()
            with request_deadline(1.0):
                with pytest.raises(AdmissionRejected) as info:
                    await c.admit(service_s=0.5)  # ожидание 2 с > 1 с
            assert info.value.reason == REASON_DEADLINE
            with request_deadline(1.0):
                # явный остаток не может расширить срок из контекста
                with pytest.raises(AdmissionRejected):
                    await c.admit(remaining_s=100.0, service_s=0.5)

        _run(scenario())

    def test_use_context_false_ignores_deadline(self):
        async def scenario():
            c = _controller(2, clock=now)
            with request_deadline(0.1):
                t = await c.admit(service_s=5.0, use_context=False)
            assert t.waited_s == 0.0

        _run(scenario())

    def test_waiter_gives_up_at_deadline_minus_service(self):
        async def scenario():
            c = _controller(1, max_waiting=3, clock=now, estimator=HoldTimeEstimator(initial_s=1.0))
            await c.admit()  # занимает слот и не отпускает
            t0 = now()
            with pytest.raises(AdmissionRejected) as info:
                await c.admit(remaining_s=3.0, service_s=1.0)  # оценка ожидания 1 с, но слот не освободится
            assert info.value.reason == REASON_WAIT_TIMEOUT
            assert now() - t0 == pytest.approx(2.0)
            assert info.value.waited_s == pytest.approx(2.0)
            assert c.waiting == 0
            assert c.stats().rejected[REASON_WAIT_TIMEOUT] == 1

        _run(scenario())

    def test_max_wait_cap(self):
        async def scenario():
            c = _controller(1, max_waiting=3, max_wait_s=1.5, clock=now,
                            estimator=HoldTimeEstimator(initial_s=1.0))
            await c.admit()
            t0 = now()
            with pytest.raises(AdmissionRejected) as info:
                await c.admit()
            assert info.value.reason == REASON_WAIT_TIMEOUT and now() - t0 == pytest.approx(1.5)

        _run(scenario())


@pytest.mark.unit
class TestQueueSafety:
    def test_cancelled_waiter_leaves_no_ghost(self):
        async def scenario():
            c = _controller(1, max_waiting=3, clock=now)
            first = await c.admit()
            task = asyncio.create_task(c.admit())
            await asyncio.sleep(1)
            assert c.waiting == 1
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert c.waiting == 0
            first.release()
            assert c.in_flight == 0
            nxt = await c.admit()
            assert not nxt.queued

        _run(scenario())

    def test_cancel_after_grant_returns_slot(self):
        async def scenario():
            c = _controller(1, max_waiting=3, clock=now)
            first = await c.admit()
            w1 = asyncio.create_task(c.admit())
            w2 = asyncio.create_task(c.admit())
            await asyncio.sleep(1)
            first.release()          # слот передан w1 (ещё не проснулся)
            w1.cancel()              # отмена в тот же момент
            await asyncio.gather(w1, return_exceptions=True)
            ticket = await w2        # слот не потерян: достаётся следующему
            assert ticket.queued and c.in_flight == 1 and c.waiting == 0
            ticket.release()
            assert c.in_flight == 0

        _run(scenario())

    def test_slot_not_leaked_after_wait_timeout(self):
        async def scenario():
            c = _controller(1, max_waiting=3, max_wait_s=1.0, clock=now,
                            estimator=HoldTimeEstimator(initial_s=0.5))
            first = await c.admit()
            with pytest.raises(AdmissionRejected):
                await c.admit()
            first.release()
            assert c.in_flight == 0 and c.waiting == 0
            t = await c.admit()
            assert t.waited_s == 0.0

        _run(scenario())

    def test_lowering_limit_drains_before_new_admissions(self):
        async def scenario():
            lim = ConcurrencyLimit(3)
            c = _controller(lim, max_waiting=5, clock=now)
            tickets = [await c.admit() for _ in range(3)]
            waiter = asyncio.create_task(c.admit())
            await asyncio.sleep(0)
            lim.limit = 1
            tickets[0].release()
            tickets[1].release()
            await asyncio.sleep(0)
            assert c.in_flight == 1 and not waiter.done()
            tickets[2].release()
            t = await waiter
            assert t.queued and c.in_flight == 1

        _run(scenario())

    def test_raising_limit_wakes_waiters(self):
        async def scenario():
            lim = ConcurrencyLimit(1)
            c = _controller(lim, max_waiting=5, clock=now)
            await c.admit()
            w = [asyncio.create_task(c.admit()) for _ in range(2)]
            await asyncio.sleep(1)
            assert c.waiting == 2
            lim.limit = 3
            tickets = await asyncio.gather(*w)
            assert c.in_flight == 3 and c.waiting == 0 and all(t.queued for t in tickets)

        _run(scenario())


@pytest.mark.unit
class TestLifo:
    def test_lifo_serves_newest_first_and_evicts_oldest(self):
        async def scenario():
            c = _controller(1, max_waiting=2, discipline=DISCIPLINE_LIFO, clock=now)
            first = await c.admit()
            results = {}

            async def client(name):
                try:
                    t = await c.admit()
                    results[name] = "served"
                    t.release()
                except AdmissionRejected as exc:
                    results[name] = exc.reason

            tasks = []
            for name in ("a", "b", "c"):
                tasks.append(asyncio.create_task(client(name)))
                await asyncio.sleep(0.1)
            # очередь [a, b] была полна, когда пришёл c: a вытеснен
            assert results == {"a": REASON_EVICTED}
            first.release()
            await asyncio.gather(*tasks)
            assert results == {"a": REASON_EVICTED, "b": "served", "c": "served"}
            assert c.stats().rejected[REASON_EVICTED] == 1

        _run(scenario())

    def test_lifo_order_of_service(self):
        async def scenario():
            c = _controller(1, max_waiting=5, discipline=DISCIPLINE_LIFO, clock=now)
            first = await c.admit()
            order = []

            async def client(name):
                async with c.slot():
                    order.append(name)

            tasks = []
            for name in ("a", "b", "c"):
                tasks.append(asyncio.create_task(client(name)))
                await asyncio.sleep(0.1)
            first.release()
            await asyncio.gather(*tasks)
            assert order == ["c", "b", "a"]

        _run(scenario())

    def test_fifo_order_of_service(self):
        async def scenario():
            c = _controller(1, max_waiting=5, discipline=DISCIPLINE_FIFO, clock=now)
            first = await c.admit()
            order = []

            async def client(name):
                async with c.slot():
                    order.append(name)

            tasks = []
            for name in ("a", "b", "c"):
                tasks.append(asyncio.create_task(client(name)))
                await asyncio.sleep(0.1)
            first.release()
            await asyncio.gather(*tasks)
            assert order == ["a", "b", "c"]

        _run(scenario())


@pytest.mark.unit
class TestEventsAndStats:
    def test_listener_receives_events_and_errors_are_swallowed(self):
        async def scenario():
            c = _controller(1, max_waiting=0, clock=now)
            events = []
            c.add_listener(lambda e: (_ for _ in ()).throw(RuntimeError("bad listener")))
            c.add_listener(events.append)
            t = await c.admit()
            with pytest.raises(AdmissionRejected):
                await c.admit()
            await asyncio.sleep(2)
            t.release()
            kinds = [e.kind for e in events]
            assert kinds == [EVENT_ADMITTED, EVENT_REJECTED, EVENT_COMPLETED]
            assert events[1].reason == REASON_QUEUE_FULL
            assert events[2].duration_s == pytest.approx(2.0) and events[2].ok

        _run(scenario())

    def test_stats_rejected_share(self):
        async def scenario():
            c = _controller(1, max_waiting=0, clock=now)
            await c.admit()
            for _ in range(3):
                with pytest.raises(AdmissionRejected):
                    await c.admit()
            s = c.stats()
            assert s.rejected_total == 3 and s.rejected_share == pytest.approx(0.75)
            assert set(s.rejected) >= {REASON_QUEUE_FULL, REASON_DEADLINE, REASON_WAIT_TIMEOUT, REASON_EVICTED}

        _run(scenario())

    def test_validation(self):
        with pytest.raises(ValueError):
            AdmissionController(0)
        with pytest.raises(ValueError):
            AdmissionController(1, max_waiting=-1)
        with pytest.raises(ValueError):
            AdmissionController(1, discipline="random")


@pytest.mark.unit
class TestOverloadScenario:
    """История урока: 32 запроса/с при ёмкости 19,2 запроса/с (48 слотов, 2,5 с на запрос)."""

    def _run(self, max_waiting, patience_s=10.0, duration_s=60):
        async def scenario():
            c = AdmissionController(
                48, max_waiting=max_waiting, estimator=HoldTimeEstimator(initial_s=2.5), clock=now
            )
            stats = {"useful": 0, "stale": 0, "rejected": 0}

            async def client():
                t0 = now()
                try:
                    async with c.slot():
                        await asyncio.sleep(2.5)
                except AdmissionRejected:
                    stats["rejected"] += 1
                    return
                stats["useful" if now() - t0 <= patience_s else "stale"] += 1

            tasks = []
            for _ in range(int(duration_s * 32)):
                tasks.append(asyncio.create_task(client()))
                await asyncio.sleep(1 / 32)
            await asyncio.gather(*tasks)
            return stats

        return _run(scenario())

    def test_bounded_queue_keeps_serving_in_time(self):
        # хвост очереди на 7,5 с: ожидание не больше 7,5 с + 2,5 с работы = 10 с
        stats = self._run(max_waiting=int(7.5 * 48 / 2.5) - 1)
        assert stats["stale"] == 0
        assert stats["rejected"] > 0.3 * 60 * 32
        assert stats["useful"] > 0.55 * 60 * 32

    def test_unbounded_queue_collapses(self):
        stats = self._run(max_waiting=10**6)
        assert stats["stale"] > stats["useful"]


# ---------------------------------------------------------------- HTTP


def _request(headers=None):
    raw = [(k.lower().encode(), v.encode()) for k, v in (headers or {}).items()]
    return Request({"type": "http", "method": "POST", "path": "/query", "headers": raw})


@pytest.mark.unit
class TestHttp:
    def test_parse_deadline_header(self):
        assert parse_deadline_header("1500") == 1.5
        assert parse_deadline_header(" 250 ") == 0.25
        assert parse_deadline_header("0") == 0.0
        for bad in (None, "", "abc", "-5", "nan", "inf"):
            assert parse_deadline_header(bad) is None

    def test_rejection_response(self):
        exc = AdmissionRejected(REASON_QUEUE_FULL, 7)
        resp = rejection_response(exc)
        assert resp.status_code == 503
        assert resp.headers["retry-after"] == "7"
        import json

        body = json.loads(resp.body)
        assert body["status"] == "overloaded" and body["reason"] == "queue_full"
        assert body["retryable"] is True and body["retry_after_s"] == 7
        assert rejection_response(exc, status_code=429).status_code == 429

    def test_dependency_admits_and_releases(self):
        async def scenario():
            c = _controller(1, clock=now)
            dep = make_admission_dependency(c)
            gen = dep(_request())
            ticket = await gen.__anext__()
            assert isinstance(ticket, Ticket) and c.in_flight == 1
            with pytest.raises(StopAsyncIteration):
                await gen.__anext__()
            assert c.in_flight == 0 and c.stats().failed == 0

        _run(scenario())

    def test_dependency_marks_failure_when_handler_raises(self):
        async def scenario():
            c = _controller(1, clock=now)
            gen = make_admission_dependency(c)(_request())
            await gen.__anext__()
            with pytest.raises(RuntimeError):
                await gen.athrow(RuntimeError("handler failed"))
            assert c.in_flight == 0 and c.stats().failed == 1

        _run(scenario())

    def test_dependency_uses_header_deadline(self):
        async def scenario():
            c = _controller(2, clock=now)
            dep = make_admission_dependency(c, service_s=0.5)
            with pytest.raises(AdmissionRejected) as info:
                await dep(_request({"X-Deadline-Ms": "100"})).__anext__()
            assert info.value.reason == REASON_DEADLINE
            gen = dep(_request({"X-Deadline-Ms": "garbage"}))
            await gen.__anext__()  # битый заголовок игнорируется
            await gen.aclose()

        _run(scenario())

    def test_dependency_takes_smaller_of_header_and_default(self):
        async def scenario():
            c = _controller(2, clock=now)
            dep = make_admission_dependency(c, default_deadline_s=0.2, service_s=0.5)
            with pytest.raises(AdmissionRejected):
                await dep(_request({"X-Deadline-Ms": "5000"})).__anext__()

        _run(scenario())

    def test_end_to_end_with_test_client(self):
        clock = ManualClock()
        controller = AdmissionController(
            1, max_waiting=0, estimator=HoldTimeEstimator(initial_s=5.0), clock=clock
        )
        app = FastAPI()
        install_admission(app)
        admission = make_admission_dependency(controller, service_s=0.5)

        @app.post("/query")
        async def query(ticket: Ticket = Depends(admission)):
            return {"answer": "ok", "in_flight": controller.in_flight}

        client = TestClient(app)

        async def occupy():
            return await controller.admit()

        held = _run(occupy())
        resp = client.post("/query")
        assert resp.status_code == 503
        assert resp.json()["reason"] == REASON_QUEUE_FULL
        assert resp.headers["retry-after"] == "5"  # (0 + 1) * 5.0 / 1
        assert controller.stats().rejected[REASON_QUEUE_FULL] == 1
        held.release()

        resp = client.post("/query")
        assert resp.status_code == 200 and resp.json()["in_flight"] == 1
        assert controller.in_flight == 0

        resp = client.post("/query", headers={"X-Deadline-Ms": "100"})
        assert resp.status_code == 503
        assert resp.json()["reason"] == REASON_DEADLINE
        assert resp.headers["retry-after"] == "1"


@pytest.mark.integration
class TestAdmissionIntegration:
    def test_against_running_service(self):
        pytest.skip("Требуется запущенный сервис: запускайте вручную")
