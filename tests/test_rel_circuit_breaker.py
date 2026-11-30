import asyncio

import httpx
import pytest

from app.reliability.circuit_breaker import (
    ATTR_CALLS,
    ATTR_FAILURE_RATE,
    ATTR_FROM_STATE,
    ATTR_KEY,
    ATTR_REASON,
    ATTR_TO_STATE,
    CODE_CIRCUIT_OPEN,
    OUTCOME_FAILURE,
    OUTCOME_IGNORED,
    REASON_FAILURE_RATE,
    REASON_FORCED_OPEN,
    REASON_OPEN_ELAPSED,
    REASON_PROBE_FAILED,
    REASON_PROBES_OK,
    REASON_RESET,
    REASON_SLOW_RATE,
    SPAN_NAME,
    STATE_CLOSED,
    STATE_HALF_OPEN,
    STATE_OPEN,
    Breaker,
    BreakerConfig,
    BreakerEvent,
    BreakerRegistry,
    CircuitOpenError,
    WindowStats,
    breaker_key,
    classify_failure,
    guard_call,
    make_breaker_admit,
    tracing_listener,
)
from app.reliability.vtime import ManualClock, now, run_virtual
from app.routing.fallback import ProviderError


class Boom(Exception):
    def __init__(self, status=None, kind=None):
        super().__init__("boom")
        self.status = status
        self.kind = kind


def cfg(**kw):
    base = dict(window_s=60.0, window_max_calls=100, min_calls=4, failure_rate_threshold=0.5,
                open_for_s=30.0, half_open_probes=2)
    base.update(kw)
    return BreakerConfig(**base)


def make(clock=None, **kw):
    clock = clock or ManualClock()
    events = []
    breaker = Breaker("openai:gpt-main", cfg(**kw), clock=clock, rng=lambda: 0.5, on_event=events.append)
    return breaker, clock, events


def feed(breaker, clock, outcomes, step=0.1, duration=None):
    """outcomes: строка из 'o' (успех) и 'x' (отказ); между вызовами проходит step секунд."""
    for ch in outcomes:
        permit = breaker.acquire()
        assert permit is not None
        if ch == "o":
            breaker.record_success(permit, duration)
        else:
            breaker.record_failure(permit, duration)
        clock.advance(step)


def trip(breaker, clock):
    feed(breaker, clock, "xxxx")
    assert breaker.state == STATE_OPEN


# --------------------------------------------------------------------------------------
@pytest.mark.unit
class TestConfig:
    def test_defaults_are_valid(self):
        c = BreakerConfig()
        assert c.min_calls >= 1 and 0 < c.failure_rate_threshold <= 1

    @pytest.mark.parametrize(
        "kw",
        [
            dict(window_s=0),
            dict(min_calls=0),
            dict(min_calls=10, window_max_calls=5),
            dict(failure_rate_threshold=0),
            dict(failure_rate_threshold=1.5),
            dict(slow_rate_threshold=0),
            dict(slow_call_s=0),
            dict(open_for_s=0),
            dict(open_jitter=1.0),
            dict(open_jitter=-0.1),
            dict(half_open_probes=0),
        ],
    )
    def test_invalid_values_rejected(self, kw):
        with pytest.raises(ValueError):
            BreakerConfig(**kw)

    def test_window_stats_rates(self):
        s = WindowStats(calls=8, failures=2, slow=4)
        assert s.failure_rate == 0.25
        assert s.slow_rate == 0.5
        assert WindowStats().failure_rate == 0.0 and WindowStats().slow_rate == 0.0


# --------------------------------------------------------------------------------------
@pytest.mark.unit
class TestClassify:
    @pytest.mark.parametrize(
        "exc",
        [
            TimeoutError(),
            asyncio.TimeoutError(),
            ConnectionResetError(),
            httpx.ConnectTimeout("t"),
            httpx.ConnectError("c"),
            Boom(status=500),
            Boom(status=503),
            Boom(status=408),
            Boom(kind="timeout"),
            Boom(kind="connection"),
        ],
    )
    def test_health_signals_are_failures(self, exc):
        assert classify_failure(exc) == OUTCOME_FAILURE

    @pytest.mark.parametrize(
        "exc",
        [
            Boom(status=429),
            Boom(status=400),
            Boom(status=401),
            Boom(status=404),
            Boom(kind="context_length"),
            Boom(kind="content_policy"),
            KeyError("x"),
            ValueError("x"),
            Boom(status=True),
        ],
    )
    def test_not_about_provider_health_are_ignored(self, exc):
        assert classify_failure(exc) == OUTCOME_IGNORED

    def test_rate_limit_can_be_counted_explicitly(self):
        assert classify_failure(Boom(status=429), count_rate_limited=True) == OUTCOME_FAILURE
        assert classify_failure(Boom(status=400), count_rate_limited=True) == OUTCOME_IGNORED

    def test_circuit_open_error_is_ignored_despite_connection_kind(self):
        assert classify_failure(CircuitOpenError("a:b", 3.0)) == OUTCOME_IGNORED

    def test_circuit_open_error_is_fallback_friendly_provider_error(self):
        err = CircuitOpenError("openai:gpt-main", 12.5)
        assert isinstance(err, ProviderError)
        assert err.kind == "connection"
        assert err.status is None
        assert err.key == "openai:gpt-main"
        assert err.retry_in_s == 12.5


# --------------------------------------------------------------------------------------
@pytest.mark.unit
class TestTripping:
    def test_stays_closed_below_min_calls(self):
        b, clock, events = make(min_calls=5)
        feed(b, clock, "xxxx")
        assert b.state == STATE_CLOSED
        assert events == []

    def test_opens_when_failure_rate_reaches_threshold(self):
        b, clock, events = make()
        feed(b, clock, "oxox")      # 2 из 4 = 0.5 — порог достигнут
        assert b.state == STATE_OPEN
        assert [(e.from_state, e.to_state, e.reason) for e in events] == [
            (STATE_CLOSED, STATE_OPEN, REASON_FAILURE_RATE)
        ]
        assert events[0].failure_rate == 0.5 and events[0].calls == 4

    def test_stays_closed_just_below_threshold(self):
        b, clock, _ = make(failure_rate_threshold=0.6)
        feed(b, clock, "oxox")      # 0.5 < 0.6
        assert b.state == STATE_CLOSED

    def test_successes_dilute_failures(self):
        b, clock, _ = make(min_calls=10, failure_rate_threshold=0.5)
        feed(b, clock, "xxxx" + "oooooo")  # на десятом вызове 4/10 = 0.4
        assert b.state == STATE_CLOSED

    def test_old_calls_leave_time_window(self):
        b, clock, _ = make(min_calls=4, window_s=10.0)
        feed(b, clock, "xxx", step=1.0)
        clock.advance(20.0)                  # три отказа ушли из окна
        feed(b, clock, "x", step=1.0)
        assert b.stats().calls == 1
        assert b.state == STATE_CLOSED

    def test_call_exactly_window_old_is_evicted(self):
        b, clock, _ = make(window_s=10.0, min_calls=100, window_max_calls=100)
        feed(b, clock, "x", step=10.0)       # прошло ровно window_s
        assert b.stats().calls == 0

    def test_count_window_keeps_last_calls_only(self):
        b, clock, _ = make(min_calls=4, window_max_calls=4, failure_rate_threshold=0.75)
        feed(b, clock, "oooo", step=0.1)
        feed(b, clock, "xx", step=0.1)       # в окне: o o x x -> 0.5
        assert b.state == STATE_CLOSED
        assert b.stats() == WindowStats(calls=4, failures=2, slow=0)
        feed(b, clock, "x", step=0.1)        # o x x x -> 0.75
        assert b.state == STATE_OPEN

    def test_slow_calls_open_breaker_even_without_errors(self):
        b, clock, events = make(slow_call_s=5.0, slow_rate_threshold=0.75)
        feed(b, clock, "oooo", duration=6.0)
        assert b.state == STATE_OPEN
        assert events[0].reason == REASON_SLOW_RATE
        assert events[0].slow_rate == 1.0 and events[0].failure_rate == 0.0

    def test_slow_tracking_disabled_by_default(self):
        b, clock, _ = make()
        feed(b, clock, "oooooooo", duration=600.0)
        assert b.state == STATE_CLOSED
        assert b.stats().slow == 0

    def test_failure_reason_has_priority_over_slow(self):
        b, clock, events = make(slow_call_s=5.0)
        feed(b, clock, "xxxx", duration=6.0)
        assert events[0].reason == REASON_FAILURE_RATE

    def test_slow_failure_counts_in_both_rates(self):
        b, clock, _ = make(slow_call_s=5.0, min_calls=10)
        feed(b, clock, "xo", duration=5.0)
        assert b.stats() == WindowStats(calls=2, failures=1, slow=2)


# --------------------------------------------------------------------------------------
@pytest.mark.unit
class TestStateMachine:
    def test_open_rejects_without_consuming_anything(self):
        b, clock, _ = make()
        trip(b, clock)
        assert b.acquire() is None
        assert b.allow() is False
        assert b.peek() is False
        assert b.rejected == 2     # peek не считается отказом

    def test_retry_in_s_counts_down(self):
        b, clock, _ = make(open_for_s=30.0)
        assert b.retry_in_s() == 0.0
        trip(b, clock)
        clock.advance(10.0)
        assert b.retry_in_s() == pytest.approx(19.9)   # 0,1 с прошло после размыкания внутри trip()
        clock.advance(100.0)
        assert b.retry_in_s() == 0.0

    def test_moves_to_half_open_after_timeout(self):
        b, clock, events = make(open_for_s=30.0)
        trip(b, clock)
        clock.advance(29.0)
        assert b.state == STATE_OPEN
        clock.advance(1.0)
        assert b.state == STATE_HALF_OPEN
        assert events[-1].reason == REASON_OPEN_ELAPSED
        assert (events[-1].from_state, events[-1].to_state) == (STATE_OPEN, STATE_HALF_OPEN)

    def test_half_open_lets_only_limited_probes(self):
        b, clock, _ = make(half_open_probes=2)
        trip(b, clock)
        clock.advance(30.0)
        p1, p2, p3 = b.acquire(), b.acquire(), b.acquire()
        assert p1 is not None and p1.probe and p2 is not None and p3 is None
        assert b.peek() is False

    def test_probes_succeed_closes_with_clean_window(self):
        b, clock, events = make(half_open_probes=2)
        trip(b, clock)
        clock.advance(30.0)
        p1, p2 = b.acquire(), b.acquire()
        b.record_success(p1, 0.2)
        assert b.state == STATE_HALF_OPEN
        b.record_success(p2, 0.2)
        assert b.state == STATE_CLOSED
        assert events[-1].reason == REASON_PROBES_OK
        assert b.stats() == WindowStats()
        assert b.acquire() is not None and not b.acquire().probe

    def test_probe_failure_reopens_and_restarts_timer(self):
        b, clock, events = make(half_open_probes=2)
        trip(b, clock)
        clock.advance(30.0)
        p1 = b.acquire()
        b.record_failure(p1, 0.2)
        assert b.state == STATE_OPEN
        assert events[-1].reason == REASON_PROBE_FAILED
        assert b.retry_in_s() == pytest.approx(30.0)
        clock.advance(29.0)
        assert b.state == STATE_OPEN
        clock.advance(1.0)
        assert b.state == STATE_HALF_OPEN

    def test_slow_probe_counts_as_failed_probe(self):
        b, clock, events = make(slow_call_s=5.0)
        trip(b, clock)
        clock.advance(30.0)
        p = b.acquire()
        b.record_success(p, 9.0)
        assert b.state == STATE_OPEN
        assert events[-1].reason == REASON_PROBE_FAILED

    def test_released_probe_slot_can_be_reused(self):
        b, clock, _ = make(half_open_probes=1)
        trip(b, clock)
        clock.advance(30.0)
        p = b.acquire()
        assert b.acquire() is None
        b.release(p)
        assert b.acquire() is not None

    def test_stale_permit_is_ignored(self):
        b, clock, _ = make(half_open_probes=1)
        slow_call = b.acquire()              # вызов начался, пока breaker был замкнут
        trip(b, clock)
        clock.advance(30.0)
        assert b.state == STATE_HALF_OPEN
        b.record_success(slow_call, 40.0)    # и закончился уже в другую эпоху: пробой он не является
        assert b.state == STATE_HALF_OPEN
        assert b.stats() == WindowStats()
        probe = b.acquire()                  # пробный слот на месте
        assert probe is not None and probe.probe
        b.record_failure(slow_call)          # и чужой отказ повторное размыкание не вызывает
        assert b.state == STATE_HALF_OPEN

    def test_records_while_open_are_ignored(self):
        b, clock, events = make()
        trip(b, clock)
        n = len(events)
        b.record_success()
        b.record_failure()
        assert b.state == STATE_OPEN and len(events) == n

    def test_record_without_permit_works_for_allow_style(self):
        b, clock, _ = make()
        for _ in range(4):
            assert b.allow()
            b.record_failure()
        assert b.state == STATE_OPEN

    def test_open_jitter_spreads_reopen_time(self):
        for r, expected in ((0.0, 30.0), (0.5, 33.0), (1.0, 36.0)):
            clock = ManualClock()
            b = Breaker("k", cfg(open_jitter=0.2), clock=clock, rng=lambda r=r: r)
            feed(b, clock, "xxxx", step=0.0)
            assert b.retry_in_s() == pytest.approx(expected)

    def test_force_open_and_reset(self):
        b, clock, events = make()
        b.force_open()
        assert b.state == STATE_OPEN and events[-1].reason == REASON_FORCED_OPEN
        b.force_open()                        # повтор не плодит события
        assert len(events) == 1
        b.reset()
        assert b.state == STATE_CLOSED and events[-1].reason == REASON_RESET
        assert b.acquire() is not None

    def test_full_cycle_event_sequence(self):
        b, clock, events = make(half_open_probes=1)
        trip(b, clock)
        clock.advance(30.0)
        b.record_success(b.acquire(), 0.1)
        assert [(e.from_state, e.to_state) for e in events] == [
            (STATE_CLOSED, STATE_OPEN),
            (STATE_OPEN, STATE_HALF_OPEN),
            (STATE_HALF_OPEN, STATE_CLOSED),
        ]
        assert events[1].at > events[0].at

    def test_snapshot(self):
        b, clock, _ = make()
        feed(b, clock, "ox")
        snap = b.snapshot()
        assert snap["key"] == "openai:gpt-main" and snap["state"] == STATE_CLOSED
        assert snap["calls"] == 2 and snap["failures"] == 1 and snap["failure_rate"] == 0.5
        feed(b, clock, "xx")                  # в окне o x x x
        snap = b.snapshot()
        assert snap["state"] == STATE_OPEN and snap["opened_total"] == 1
        assert snap["retry_in_s"] > 0


# --------------------------------------------------------------------------------------
@pytest.mark.unit
class TestEvents:
    def test_event_dict_and_attributes(self):
        e = BreakerEvent("p:m", STATE_CLOSED, STATE_OPEN, REASON_FAILURE_RATE, 12.0, 0.123456, 0.0, 20)
        assert e.to_dict()["to_state"] == STATE_OPEN
        attrs = e.to_attributes()
        assert attrs[ATTR_KEY] == "p:m"
        assert attrs[ATTR_FROM_STATE] == STATE_CLOSED and attrs[ATTR_TO_STATE] == STATE_OPEN
        assert attrs[ATTR_REASON] == REASON_FAILURE_RATE
        assert attrs[ATTR_FAILURE_RATE] == 0.1235
        assert attrs[ATTR_CALLS] == 20


@pytest.mark.unit
class TestCallWrappers:
    def test_sync_call_success_and_failure_recorded(self):
        b, clock, _ = make()

        def slow_ok():
            clock.advance(0.7)
            return "ответ"

        assert b.call(slow_ok) == "ответ"
        with pytest.raises(Boom):
            b.call(lambda: (_ for _ in ()).throw(Boom(status=503)))
        assert b.stats() == WindowStats(calls=2, failures=1, slow=0)

    def test_sync_call_ignores_client_errors_and_rate_limits(self):
        b, _, _ = make()
        for exc in (Boom(status=429), Boom(status=400), KeyError("x")):
            with pytest.raises(type(exc)):
                b.call(lambda exc=exc: (_ for _ in ()).throw(exc))
        assert b.stats() == WindowStats()

    def test_sync_call_open_raises_without_calling(self):
        b, clock, _ = make()
        trip(b, clock)
        called = []
        with pytest.raises(CircuitOpenError) as info:
            b.call(lambda: called.append(1))
        assert called == []
        assert info.value.key == "openai:gpt-main" and info.value.retry_in_s > 0

    def test_bad_result_counts_as_failure_but_is_returned(self):
        b, _, _ = make()
        assert b.call(lambda: "", is_bad_result=lambda r: not r) == ""
        assert b.stats() == WindowStats(calls=1, failures=1, slow=0)

    def test_sync_call_measures_duration_for_slow_calls(self):
        b, clock, _ = make(slow_call_s=2.0)

        def fn():
            clock.advance(3.0)
            return 1

        b.call(fn)
        assert b.stats().slow == 1

    def test_keyboard_interrupt_releases_probe_slot(self):
        b, clock, _ = make(half_open_probes=1)
        trip(b, clock)
        clock.advance(30.0)
        with pytest.raises(KeyboardInterrupt):
            b.call(lambda: (_ for _ in ()).throw(KeyboardInterrupt()))
        assert b.acquire() is not None

    def test_async_success_failure_and_open(self):
        async def scenario():
            b = Breaker("p:m", cfg(), clock=now, rng=lambda: 0.0)

            async def ok():
                await asyncio.sleep(0.5)
                return "ok"

            async def bad():
                await asyncio.sleep(0.1)
                raise Boom(status=502)

            assert await b.acall(ok) == "ok"
            for _ in range(3):
                with pytest.raises(Boom):
                    await b.acall(bad)
            assert b.state == STATE_OPEN
            t0 = now()
            with pytest.raises(CircuitOpenError):
                await b.acall(ok)
            assert now() == t0           # отказ мгновенный: ничего не ждали
            return b.stats()

        stats = run_virtual(scenario())
        assert stats == WindowStats()   # после размыкания окно очищено

    def test_async_timeout_inside_breaker_is_a_failure(self):
        async def scenario():
            b = Breaker("p:m", cfg(min_calls=2), clock=now)

            async def hang():
                await asyncio.sleep(40)

            t0 = now()
            for _ in range(2):
                with pytest.raises(asyncio.TimeoutError):
                    await b.acall(hang, timeout_s=8.0)
            return now() - t0, b.state

        elapsed, state = run_virtual(scenario())
        assert elapsed == pytest.approx(16.0)
        assert state == STATE_OPEN

    def test_async_timeout_outside_breaker_is_invisible(self):
        async def scenario():
            b = Breaker("p:m", cfg(min_calls=2), clock=now)

            async def hang():
                await asyncio.sleep(40)

            for _ in range(5):
                with pytest.raises(asyncio.TimeoutError):
                    await asyncio.wait_for(b.acall(hang), 8.0)
            return b.state, b.stats()

        state, stats = run_virtual(scenario())
        assert state == STATE_CLOSED and stats == WindowStats()

    def test_async_cancellation_releases_probe_slot(self):
        async def scenario():
            b = Breaker("p:m", cfg(half_open_probes=1), clock=now)
            b.force_open()
            await asyncio.sleep(31)
            assert b.state == STATE_HALF_OPEN

            async def hang():
                await asyncio.sleep(1000)

            task = asyncio.create_task(b.acall(hang))
            await asyncio.sleep(1)
            assert b.peek() is False       # слот занят пробой
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            return b.peek(), b.state

        peek, state = run_virtual(scenario())
        assert peek is True and state == STATE_HALF_OPEN

    def test_async_recovery_through_half_open(self):
        async def scenario():
            b = Breaker("p:m", cfg(half_open_probes=2, open_for_s=30.0), clock=now)
            healthy = {"v": False}

            async def fn():
                await asyncio.sleep(0.2)
                if not healthy["v"]:
                    raise Boom(status=503)
                return "ok"

            for _ in range(4):
                with pytest.raises(Boom):
                    await b.acall(fn)
            assert b.state == STATE_OPEN
            await asyncio.sleep(31)
            healthy["v"] = True
            results = await asyncio.gather(*(b.acall(fn) for _ in range(2)))
            return results, b.state

        results, state = run_virtual(scenario())
        assert results == ["ok", "ok"] and state == STATE_CLOSED

    def test_herd_is_limited_to_probe_count(self):
        async def scenario():
            b = Breaker("p:m", cfg(half_open_probes=3), clock=now)
            b.force_open()
            await asyncio.sleep(30)
            reached = []

            async def fn():
                reached.append(1)
                await asyncio.sleep(1)
                return "ok"

            outcomes = await asyncio.gather(
                *(b.acall(fn) for _ in range(50)), return_exceptions=True
            )
            rejected = sum(isinstance(o, CircuitOpenError) for o in outcomes)
            return len(reached), rejected

        reached, rejected = run_virtual(scenario())
        assert reached == 3 and rejected == 47


# --------------------------------------------------------------------------------------
@pytest.mark.unit
class TestRegistry:
    def test_key_building(self):
        assert breaker_key("openai", "gpt-main") == "openai:gpt-main"
        assert breaker_key("ollama", "llama3:8b") == "ollama:llama3:8b"
        assert breaker_key("embeddings") == "embeddings"
        for bad in (("", "m"), ("a b", "m"), ("a:b", "m"), ("p", ""), ("p", "m x")):
            with pytest.raises(ValueError):
                breaker_key(*bad)

    def test_get_creates_once_and_isolates_keys(self):
        clock = ManualClock()
        reg = BreakerRegistry(cfg(), clock=clock)
        a = reg.get("openai:gpt-main")
        assert reg.get("openai:gpt-main") is a
        assert reg.for_model("openai", "gpt-main") is a
        b = reg.get("openai:gpt-mini")
        assert a is not b and len(reg) == 2 and "openai:gpt-mini" in reg
        feed(a, clock, "xxxx")
        assert reg.open_keys() == ["openai:gpt-main"]
        assert b.state == STATE_CLOSED

    def test_overrides_by_key_then_provider_then_default(self):
        default = cfg()
        emb = cfg(min_calls=10)
        exact = cfg(min_calls=7)
        reg = BreakerRegistry(default, {"embed": emb, "embed:big": exact})
        assert reg.get("embed:big").config is exact
        assert reg.get("embed:small").config is emb
        assert reg.get("openai:gpt").config is default

    def test_events_history_and_listeners(self):
        clock = ManualClock()
        reg = BreakerRegistry(cfg(), clock=clock)
        seen = []
        reg.add_listener(seen.append)
        feed(reg.get("a:m"), clock, "xxxx")
        assert [e.key for e in reg.events] == ["a:m"] and seen == reg.events

    def test_listener_exception_does_not_break_breaker(self):
        clock = ManualClock()
        reg = BreakerRegistry(cfg(), clock=clock)

        def bad_listener(event):
            raise RuntimeError("tracing down")

        good = []
        reg.add_listener(bad_listener)
        reg.add_listener(good.append)
        feed(reg.get("a:m"), clock, "xxxx")
        assert reg.get("a:m").state == STATE_OPEN
        assert len(good) == 1 and len(reg.events) == 1

    def test_history_is_bounded(self):
        clock = ManualClock()
        reg = BreakerRegistry(cfg(min_calls=1, open_for_s=1.0, half_open_probes=1), clock=clock)
        b = reg.get("a:m")
        for _ in range(150):
            b.record_failure()          # closed -> open
            clock.advance(1.0)
            b.record_failure(b.acquire())   # open -> half_open -> open
        assert len(reg.events) == 200

    def test_snapshot_sorted_by_key(self):
        reg = BreakerRegistry(cfg(), clock=ManualClock())
        reg.get("b:x")
        reg.get("a:x")
        snap = reg.snapshot()
        assert list(snap) == ["a:x", "b:x"]
        assert snap["a:x"]["state"] == STATE_CLOSED

    def test_tracing_listener_opens_span_with_attributes(self):
        spans = []

        class FakeTracer:
            def span(self, name, *, kind="other", attributes=None, parent=None):
                spans.append((name, kind, dict(attributes or {})))

                class _Ctx:
                    def __enter__(self_inner):
                        return None

                    def __exit__(self_inner, *a):
                        return False

                return _Ctx()

        clock = ManualClock()
        reg = BreakerRegistry(cfg(), clock=clock)
        reg.add_listener(tracing_listener(FakeTracer()))
        feed(reg.get("a:m"), clock, "xxxx")
        assert len(spans) == 1
        name, kind, attrs = spans[0]
        assert name == SPAN_NAME and kind == "other"
        assert attrs[ATTR_KEY] == "a:m" and attrs[ATTR_TO_STATE] == STATE_OPEN


# --------------------------------------------------------------------------------------
@pytest.mark.unit
class TestFallbackIntegration:
    def _setup(self):
        clock = ManualClock()
        reg = BreakerRegistry(cfg(), clock=clock)
        key_of = lambda model: f"prov:{model}"   # noqa: E731
        return clock, reg, key_of

    def test_admit_allows_healthy_and_rejects_open(self):
        clock, reg, key_of = self._setup()
        admit = make_breaker_admit(reg, key_of)
        assert admit("gpt-mini") == ()
        feed(reg.get("prov:gpt-mini"), clock, "xxxx")
        assert admit("gpt-mini") == (CODE_CIRCUIT_OPEN,)
        assert admit("gpt-main") == ()

    def test_admit_does_not_consume_probe_slots(self):
        clock, reg, key_of = self._setup()
        admit = make_breaker_admit(reg, key_of)
        b = reg.get("prov:m")
        feed(b, clock, "xxxx")
        clock.advance(30.0)
        for _ in range(10):
            assert admit("m") == ()
        assert b.acquire() is not None and b.acquire() is not None

    def test_admit_fails_open_when_key_of_breaks(self):
        _, reg, _ = self._setup()

        def broken(model):
            raise KeyError(model)

        assert make_breaker_admit(reg, broken)("m") == ()

    def test_guarded_call_passes_model_and_timeout(self):
        clock, reg, key_of = self._setup()
        seen = []

        def call(model, timeout_s):
            seen.append((model, timeout_s))
            return f"ответ {model}"

        guarded = guard_call(reg, key_of, call)
        assert guarded("m", 2.5) == "ответ m"
        assert seen == [("m", 2.5)]
        assert reg.get("prov:m").stats().calls == 1

    def test_guarded_call_counts_failures_then_fails_fast(self):
        clock, reg, key_of = self._setup()
        calls = []

        def call(model, timeout_s):
            calls.append(model)
            raise Boom(status=503)

        guarded = guard_call(reg, key_of, call)
        for _ in range(4):
            with pytest.raises(Boom):
                guarded("m", 1.0)
        with pytest.raises(CircuitOpenError):
            guarded("m", 1.0)
        assert len(calls) == 4

    def test_guarded_call_keeps_breakers_per_model(self):
        clock, reg, key_of = self._setup()

        def call(model, timeout_s):
            if model == "bad":
                raise Boom(status=500)
            return "ok"

        guarded = guard_call(reg, key_of, call)
        for _ in range(4):
            with pytest.raises(Boom):
                guarded("bad", None)
            assert guarded("good", None) == "ok"
        assert reg.open_keys() == ["prov:bad"]

    def test_story_dead_provider_gets_few_calls(self):
        """Провайдер мёртв 25 минут, 10 запросов в секунду: без breaker — 15000 обращений."""
        clock = ManualClock()
        reg = BreakerRegistry(
            BreakerConfig(window_s=30.0, min_calls=20, failure_rate_threshold=0.5, open_for_s=30.0,
                          half_open_probes=3),
            clock=clock,
        )
        reached = {"n": 0}

        def call(model, timeout_s):
            reached["n"] += 1
            raise Boom(kind="timeout")

        guarded = guard_call(reg, lambda m: "emb:" + m, call)
        fast_failures = 0
        for _ in range(25 * 60 * 10):
            try:
                guarded("embed", 8.0)
            except CircuitOpenError:
                fast_failures += 1
            except Boom:
                pass
            clock.advance(0.1)
        assert reached["n"] < 150
        assert fast_failures > 14_800


# --------------------------------------------------------------------------------------
@pytest.mark.integration
class TestWithRealFallbackChain:
    """Нужен рабочий call_with_fallback из курса 5 (урок 6.1 этого курса); иначе тест пропускается."""

    def test_open_primary_goes_to_next_model_without_waiting(self):
        from app.routing.fallback import FallbackChain, call_with_fallback

        clock = ManualClock()
        reg = BreakerRegistry(cfg(), clock=clock)
        key_of = lambda m: f"prov:{m}"   # noqa: E731
        feed(reg.get("prov:big"), clock, "xxxx")
        called = []

        def call(model, timeout_s):
            called.append(model)
            return f"ответ {model}"

        result = call_with_fallback(
            FallbackChain("big", ("small",)),
            guard_call(reg, key_of, call),
            admit=make_breaker_admit(reg, key_of),
        )
        if result is None:
            pytest.skip("call_with_fallback курса 5 ещё не реализована")
        assert result.ok and result.model == "small"
        assert called == ["small"]
