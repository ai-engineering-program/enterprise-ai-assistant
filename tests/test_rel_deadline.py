import asyncio
import math
import time

import pytest

from app.reliability.deadline import (
    DEADLINE_HEADER,
    MIN_STAGE_S,
    OUTCOME_CANCELLED,
    OUTCOME_ERROR,
    OUTCOME_NO_TIME,
    OUTCOME_OK,
    OUTCOME_TIMEOUT,
    DeadlineLedger,
    RequestDeadline,
    RequestDeadlineExceeded,
    StageStats,
    current_deadline,
    outbound_headers,
    remaining_s,
    request_deadline,
    stage,
    stage_budget,
    with_stage,
)
from app.reliability.vtime import ManualClock, now, run_virtual
from app.routing.latency_guard import DeadlineExceeded


# ---------------------------------------------------------------------------
# Задание 1: RequestDeadline, contextvar, бюджет этапа
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestRequestDeadline:
    def test_remaining_elapsed_expired(self):
        clock = ManualClock(100.0)
        d = RequestDeadline(115.0, clock, 15.0)
        assert d.remaining() == 15.0
        assert d.elapsed() == 0.0
        clock.advance(6.0)
        assert d.remaining() == 9.0
        assert d.elapsed() == 6.0
        assert not d.expired()

    def test_remaining_never_negative_and_zero_means_expired(self):
        clock = ManualClock(0.0)
        d = RequestDeadline(10.0, clock, 10.0)
        clock.advance(10.0)
        assert d.remaining() == 0.0
        assert d.expired()
        clock.advance(5.0)
        assert d.remaining() == 0.0
        assert d.elapsed() == 15.0

    def test_narrow_cannot_extend(self):
        clock = ManualClock(0.0)
        d = RequestDeadline(10.0, clock, 10.0)
        clock.advance(4.0)
        shorter = d.narrow(2.0)
        assert shorter.expires_at == 6.0
        assert shorter.total_s == 2.0
        assert shorter.remaining() == 2.0
        longer = d.narrow(100.0)
        assert longer.expires_at == 10.0
        assert longer.total_s == 6.0

    def test_narrow_keeps_ledger_and_clock(self):
        ledger = DeadlineLedger()
        clock = ManualClock(0.0)
        d = RequestDeadline(10.0, clock, 10.0, ledger)
        child = d.narrow(3.0)
        assert child.ledger is ledger
        clock.advance(1.0)
        assert child.remaining() == 2.0

    @pytest.mark.parametrize("bad", [0.0, -1.0, math.nan])
    def test_narrow_validates(self, bad):
        with pytest.raises(ValueError):
            RequestDeadline(10.0, ManualClock(0.0), 10.0).narrow(bad)

    def test_to_header_rounds_down(self):
        clock = ManualClock(0.0)
        d = RequestDeadline(10.0, clock, 10.0)
        clock.advance(2.0005)
        assert d.to_header() == "7999"
        clock.advance(100.0)
        assert d.to_header() == "0"


@pytest.mark.unit
class TestRequestDeadlineContext:
    def test_no_deadline_by_default(self):
        assert current_deadline() is None
        assert remaining_s() is None
        assert outbound_headers() == {}

    def test_sets_and_restores(self):
        clock = ManualClock(50.0)
        with request_deadline(15.0, clock=clock) as d:
            assert current_deadline() is d
            assert d.expires_at == 65.0
            assert d.total_s == 15.0
            clock.advance(5.0)
            assert remaining_s() == 10.0
        assert current_deadline() is None

    def test_restores_on_exception(self):
        with pytest.raises(RuntimeError):
            with request_deadline(5.0, clock=ManualClock()):
                raise RuntimeError("boom")
        assert current_deadline() is None

    def test_elapsed_before_entering_app_is_subtracted(self):
        clock = ManualClock(0.0)
        with request_deadline(15.0, clock=clock, elapsed_s=4.0) as d:
            assert d.remaining() == 11.0
            assert d.total_s == 15.0
            assert d.elapsed() == 4.0

    @pytest.mark.parametrize(
        "kwargs",
        [{"total_s": 0.0}, {"total_s": -3.0}, {"total_s": math.nan}, {"total_s": math.inf}, {"total_s": 5.0, "elapsed_s": -1.0}],
    )
    def test_validation(self, kwargs):
        with pytest.raises(ValueError):
            with request_deadline(clock=ManualClock(), **kwargs):
                pass

    def test_nested_cannot_extend_parent(self):
        clock = ManualClock(0.0)
        with request_deadline(10.0, clock=clock) as outer:
            with request_deadline(100.0, clock=clock) as inner:
                assert inner.expires_at == 10.0
                assert current_deadline() is inner
            assert current_deadline() is outer
            with request_deadline(3.0, clock=clock) as shorter:
                assert shorter.expires_at == 3.0

    def test_ledger_inherited_by_nested(self):
        ledger = DeadlineLedger()
        with request_deadline(10.0, clock=ManualClock(), ledger=ledger):
            with request_deadline(5.0, clock=ManualClock()) as inner:
                assert inner.ledger is ledger

    def test_default_clock_outside_loop_is_monotonic(self):
        before = time.monotonic()
        with request_deadline(60.0) as d:
            assert before + 59.0 < d.expires_at < time.monotonic() + 61.0

    def test_outbound_headers(self):
        clock = ManualClock(0.0)
        with request_deadline(15.0, clock=clock):
            clock.advance(3.5)
            assert outbound_headers() == {DEADLINE_HEADER: "11500"}


@pytest.mark.unit
class TestStageBudget:
    def test_no_deadline_returns_cap(self):
        assert stage_budget("retrieval") is None
        assert stage_budget("retrieval", cap_s=7.0) == 7.0

    def test_full_remaining_by_default(self):
        with request_deadline(15.0, clock=ManualClock()):
            assert stage_budget("generation") == 15.0

    def test_share_reserve_and_cap(self):
        with request_deadline(20.0, clock=ManualClock()):
            assert stage_budget("a", share=0.5) == 10.0
            assert stage_budget("a", reserve_s=4.0) == 16.0
            # резерв вычитается до доли
            assert stage_budget("a", share=0.5, reserve_s=4.0) == 8.0
            assert stage_budget("a", share=0.5, cap_s=3.0) == 3.0
            assert stage_budget("a", cap_s=30.0) == 20.0

    def test_budget_shrinks_as_time_passes(self):
        clock = ManualClock(0.0)
        with request_deadline(15.0, clock=clock):
            clock.advance(6.0)
            assert stage_budget("rerank", cap_s=10.0) == 9.0
            clock.advance(5.0)
            assert stage_budget("generation", reserve_s=1.0) == 3.0

    def test_below_min_refuses_immediately(self):
        clock = ManualClock(0.0)
        with request_deadline(10.0, clock=clock):
            clock.advance(9.7)
            with pytest.raises(RequestDeadlineExceeded) as info:
                stage_budget("generation")
            exc = info.value
            assert exc.stage == "generation"
            assert exc.outcome == OUTCOME_NO_TIME
            assert exc.needed_s == MIN_STAGE_S
            assert exc.remaining_s == pytest.approx(0.3)

    def test_threshold_compared_after_share_reserve_and_cap(self):
        with request_deadline(10.0, clock=ManualClock()):
            with pytest.raises(RequestDeadlineExceeded):
                stage_budget("a", share=0.04)           # 0.4 < 0.5
            with pytest.raises(RequestDeadlineExceeded):
                stage_budget("a", reserve_s=9.8)        # 0.2 < 0.5
            with pytest.raises(RequestDeadlineExceeded):
                stage_budget("a", cap_s=0.4)            # потолок этапа ниже порога
            assert stage_budget("a", share=0.05) == 0.5      # ровно порог -> можно
            assert stage_budget("a", reserve_s=9.5) == 0.5

    def test_expired_refuses_even_with_zero_min(self):
        clock = ManualClock(0.0)
        with request_deadline(5.0, clock=clock):
            clock.advance(5.0)
            with pytest.raises(RequestDeadlineExceeded):
                stage_budget("a", min_s=0.0)

    def test_reserve_larger_than_remaining_refuses(self):
        with request_deadline(5.0, clock=ManualClock()):
            with pytest.raises(RequestDeadlineExceeded):
                stage_budget("a", reserve_s=6.0, min_s=0.0)

    def test_arguments_validated_even_without_deadline(self):
        for kwargs in ({"share": 0.0}, {"share": 1.5}, {"reserve_s": -1.0}, {"min_s": -1.0}, {"cap_s": 0.0}):
            with pytest.raises(ValueError):
                stage_budget("a", **kwargs)

    def test_exception_is_compatible_with_course5(self):
        assert issubclass(RequestDeadlineExceeded, DeadlineExceeded)
        assert not issubclass(RequestDeadlineExceeded, TimeoutError)
        with request_deadline(1.0, clock=ManualClock()):
            with pytest.raises(DeadlineExceeded):
                stage_budget("a", min_s=2.0)


# ---------------------------------------------------------------------------
# Задание 2: учёт этапов и stage()
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestLedger:
    def test_counts_and_hit_rate(self):
        ledger = DeadlineLedger()
        for _ in range(6):
            ledger.record("generation", OUTCOME_OK, 2.0)
        ledger.record("generation", OUTCOME_TIMEOUT, 4.0)
        ledger.record("generation", OUTCOME_NO_TIME)
        ledger.record("generation", OUTCOME_ERROR, 1.0)
        ledger.record("generation", OUTCOME_CANCELLED, 0.5)
        s = ledger.stats("generation")
        assert (s.entered, s.ok, s.timeout, s.no_time, s.error, s.cancelled) == (10, 6, 1, 1, 1, 1)
        assert s.hits == 2
        assert s.hit_rate == pytest.approx(0.2)
        assert s.spent_s == pytest.approx(17.5)
        assert s.timeout_spent_s == pytest.approx(4.0)

    def test_unknown_stage_is_zero(self):
        s = DeadlineLedger().stats("nope")
        assert s == StageStats("nope")
        assert s.hit_rate == 0.0

    def test_validation(self):
        ledger = DeadlineLedger()
        with pytest.raises(ValueError):
            ledger.record("a", "weird")
        with pytest.raises(ValueError):
            ledger.record("", OUTCOME_OK)
        with pytest.raises(ValueError):
            ledger.record("a", OUTCOME_OK, -1.0)
        with pytest.raises(ValueError):
            ledger.record("a", OUTCOME_OK, math.nan)
        assert ledger.snapshot() == []

    def test_snapshot_sorted_by_name(self):
        ledger = DeadlineLedger()
        ledger.record("rerank", OUTCOME_OK)
        ledger.record("generation", OUTCOME_OK)
        ledger.record("retrieval", OUTCOME_OK)
        assert [s.stage for s in ledger.snapshot()] == ["generation", "rerank", "retrieval"]

    def test_top_offenders_ordering(self):
        ledger = DeadlineLedger()
        # generation: 2 из 10 (20%), rerank: 1 из 2 (50%), tools: 2 из 10 (20%), retrieval: без попаданий
        for _ in range(8):
            ledger.record("generation", OUTCOME_OK)
        ledger.record("generation", OUTCOME_TIMEOUT)
        ledger.record("generation", OUTCOME_NO_TIME)
        ledger.record("rerank", OUTCOME_OK)
        ledger.record("rerank", OUTCOME_NO_TIME)
        for _ in range(8):
            ledger.record("tools", OUTCOME_OK)
        ledger.record("tools", OUTCOME_NO_TIME)
        ledger.record("tools", OUTCOME_TIMEOUT)
        ledger.record("retrieval", OUTCOME_OK)
        top = ledger.top_offenders()
        assert [s.stage for s in top] == ["rerank", "generation", "tools"]  # при равенстве — по имени
        assert [s.stage for s in ledger.top_offenders(limit=1)] == ["rerank"]
        assert "retrieval" not in [s.stage for s in ledger.top_offenders(limit=10)]

    def test_top_offenders_min_entered_and_hits_tiebreak(self):
        ledger = DeadlineLedger()
        ledger.record("rare", OUTCOME_NO_TIME)                      # 1 из 1 = 100%
        for _ in range(4):
            ledger.record("busy", OUTCOME_NO_TIME)                  # 4 из 4 = 100%
        assert [s.stage for s in ledger.top_offenders()] == ["busy", "rare"]
        assert [s.stage for s in ledger.top_offenders(min_entered=2)] == ["busy"]

    def test_top_offenders_validation(self):
        with pytest.raises(ValueError):
            DeadlineLedger().top_offenders(limit=0)
        with pytest.raises(ValueError):
            DeadlineLedger().top_offenders(min_entered=0)

    def test_error_and_cancel_are_not_hits(self):
        ledger = DeadlineLedger()
        ledger.record("a", OUTCOME_ERROR)
        ledger.record("a", OUTCOME_CANCELLED)
        assert ledger.top_offenders() == []


@pytest.mark.unit
class TestStageBudgetLedger:
    def test_refusal_is_recorded_in_ledger(self):
        ledger = DeadlineLedger()
        clock = ManualClock(0.0)
        with request_deadline(5.0, clock=clock, ledger=ledger):
            clock.advance(4.9)
            with pytest.raises(RequestDeadlineExceeded):
                stage_budget("rerank")
        s = ledger.stats("rerank")
        assert (s.entered, s.no_time, s.ok) == (1, 1, 0)


@pytest.mark.unit
class TestStage:
    def test_ok_stage_gets_budget_and_records(self):
        async def scenario():
            ledger = DeadlineLedger()
            with request_deadline(15.0, ledger=ledger):
                async with stage("retrieval", cap_s=10.0) as scope:
                    assert scope.stage == "retrieval"
                    assert scope.budget_s == 10.0
                    await asyncio.sleep(2.0)
            return ledger.stats("retrieval")

        s = run_virtual(scenario())
        assert (s.entered, s.ok) == (1, 1)
        assert s.spent_s == pytest.approx(2.0)

    def test_timeout_converted_with_time_and_ledger(self):
        async def scenario():
            ledger = DeadlineLedger()
            with request_deadline(15.0, ledger=ledger):
                with pytest.raises(RequestDeadlineExceeded) as info:
                    async with stage("generation", share=0.4):
                        await asyncio.sleep(100.0)
                assert isinstance(info.value.__cause__, TimeoutError)
                assert info.value.outcome == OUTCOME_TIMEOUT
                assert info.value.stage == "generation"
                return now(), ledger.stats("generation")

        t, s = run_virtual(scenario())
        assert t == pytest.approx(6.0)
        assert (s.timeout, s.ok) == (1, 0)
        assert s.timeout_spent_s == pytest.approx(6.0)

    def test_no_time_refuses_before_body_without_waiting(self):
        async def scenario():
            ledger = DeadlineLedger()
            ran = False
            with request_deadline(5.0, ledger=ledger):
                await asyncio.sleep(4.8)
                with pytest.raises(RequestDeadlineExceeded) as info:
                    async with stage("rerank"):
                        ran = True
                assert info.value.outcome == OUTCOME_NO_TIME
            return ran, now(), ledger.stats("rerank")

        ran, t, s = run_virtual(scenario())
        assert ran is False
        assert t == pytest.approx(4.8)
        assert (s.no_time, s.entered) == (1, 1)

    def test_story_scenario_fits_sla(self):
        # SLA 15 с: retrieval 6 с, rerank 4 с, генерация зависла, на сборку ответа оставлен резерв
        async def scenario():
            ledger = DeadlineLedger()
            outcome = []
            with request_deadline(15.0, ledger=ledger):
                async with stage("retrieval", cap_s=10.0):
                    await asyncio.sleep(6.0)
                async with stage("rerank", cap_s=10.0):
                    await asyncio.sleep(4.0)
                try:
                    async with stage("generation", reserve_s=1.0, cap_s=30.0):
                        await asyncio.sleep(30.0)
                except RequestDeadlineExceeded as exc:
                    outcome.append(exc.outcome)
                async with stage("assemble", min_s=0.5):
                    await asyncio.sleep(0.5)
            return now(), outcome, ledger

        t, outcome, ledger = run_virtual(scenario())
        assert t == pytest.approx(14.5)
        assert outcome == [OUTCOME_TIMEOUT]
        assert [s.stage for s in ledger.top_offenders()] == ["generation"]

    def test_nested_stage_sees_stage_ceiling_not_request_deadline(self):
        async def scenario():
            with request_deadline(20.0):
                async with stage("generation", cap_s=4.0):
                    inner = remaining_s()
                    budget = stage_budget("tool", min_s=0.0)
                    await asyncio.sleep(1.0)
                    after = remaining_s()
                outer = remaining_s()
            return inner, budget, after, outer

        inner, budget, after, outer = run_virtual(scenario())
        assert inner == pytest.approx(4.0)
        assert budget == pytest.approx(4.0)
        assert after == pytest.approx(3.0)
        assert outer == pytest.approx(19.0)

    def test_deadline_restored_after_stage(self):
        async def scenario():
            with request_deadline(20.0) as d:
                async with stage("a", cap_s=3.0):
                    pass
                assert current_deadline() is d
                with pytest.raises(RequestDeadlineExceeded):
                    async with stage("b", cap_s=1.0):
                        await asyncio.sleep(5.0)
                assert current_deadline() is d

        run_virtual(scenario())

    def test_nested_stage_inner_timeout_is_attributed_to_inner(self):
        async def scenario():
            ledger = DeadlineLedger()
            with request_deadline(20.0, ledger=ledger):
                with pytest.raises(RequestDeadlineExceeded) as info:
                    async with stage("agent", cap_s=10.0):
                        async with stage("tool", cap_s=2.0):
                            await asyncio.sleep(50.0)
                assert info.value.stage == "tool"
            return ledger

        ledger = run_virtual(scenario())
        assert ledger.stats("tool").timeout == 1
        assert ledger.stats("agent").entered == 1
        assert ledger.stats("agent").error == 1  # исключение тела — ошибка этапа, но не «срок» агента
        assert ledger.stats("agent").timeout == 0

    def test_foreign_timeout_error_is_error_not_deadline(self):
        async def scenario():
            ledger = DeadlineLedger()
            with request_deadline(20.0, ledger=ledger):
                with pytest.raises(TimeoutError) as info:
                    async with stage("provider"):
                        raise TimeoutError("upstream read timeout")
                assert not isinstance(info.value, RequestDeadlineExceeded)
            return ledger.stats("provider")

        s = run_virtual(scenario())
        assert (s.error, s.timeout) == (1, 0)

    def test_other_exception_passes_through_as_error(self):
        async def scenario():
            ledger = DeadlineLedger()
            with request_deadline(20.0, ledger=ledger):
                with pytest.raises(ValueError, match="boom"):
                    async with stage("parse"):
                        raise ValueError("boom")
            return ledger.stats("parse")

        s = run_virtual(scenario())
        assert (s.error, s.ok) == (1, 0)

    def test_external_cancel_is_recorded_and_not_swallowed(self):
        async def scenario():
            ledger = DeadlineLedger()

            async def worker():
                with request_deadline(30.0, ledger=ledger):
                    async with stage("generation"):
                        await asyncio.sleep(20.0)

            task = asyncio.create_task(worker())
            await asyncio.sleep(3.0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            return task.cancelled(), ledger.stats("generation"), now()

        cancelled, s, t = run_virtual(scenario())
        assert cancelled is True
        assert (s.cancelled, s.timeout, s.error) == (1, 0, 0)
        assert t == pytest.approx(3.0)

    def test_without_deadline_stage_is_unbounded_or_capped(self):
        async def scenario():
            async with stage("free") as scope:
                assert scope.budget_s is None
                await asyncio.sleep(5.0)
            with pytest.raises(RequestDeadlineExceeded):
                async with stage("capped", cap_s=1.0):
                    await asyncio.sleep(5.0)
            return now()

        assert run_virtual(scenario()) == pytest.approx(6.0)

    def test_without_ledger_nothing_breaks(self):
        async def scenario():
            with request_deadline(10.0):
                async with stage("a"):
                    await asyncio.sleep(1.0)

        run_virtual(scenario())

    def test_deadline_propagates_into_tasks_and_gather(self):
        async def child(name):
            async with stage(name, cap_s=2.0):
                await asyncio.sleep(1.0)
            return remaining_s()

        async def scenario():
            with request_deadline(10.0):
                task = asyncio.create_task(child("t1"))
                results = await asyncio.gather(child("g1"), child("g2"))
                return await task, results

        rem, results = run_virtual(scenario())
        assert rem == pytest.approx(9.0)
        assert results == [pytest.approx(9.0), pytest.approx(9.0)]

    def test_deadline_does_not_leak_between_requests(self):
        async def request(total):
            with request_deadline(total) as d:
                await asyncio.sleep(0.1)
                return d.total_s, remaining_s()

        async def scenario():
            return await asyncio.gather(request(5.0), request(20.0))

        (t1, r1), (t2, r2) = run_virtual(scenario())
        assert (t1, t2) == (5.0, 20.0)
        assert r1 == pytest.approx(4.9) and r2 == pytest.approx(19.9)

    def test_default_clock_is_loop_time(self):
        async def scenario():
            await asyncio.sleep(100.0)
            with request_deadline(15.0) as d:
                return d.expires_at

        assert run_virtual(scenario()) == pytest.approx(115.0)


@pytest.mark.unit
class TestWithStage:
    def test_decorator_wraps_async_function(self):
        ledger = DeadlineLedger()

        @with_stage("rerank", share=0.5)
        async def rerank(docs):
            """Переранжирование."""
            await asyncio.sleep(1.0)
            return sorted(docs)

        assert rerank.__name__ == "rerank"
        assert rerank.__doc__ == "Переранжирование."

        async def scenario():
            with request_deadline(10.0, ledger=ledger):
                return await rerank([3, 1, 2])

        assert run_virtual(scenario()) == [1, 2, 3]
        assert ledger.stats("rerank").ok == 1

    def test_decorator_enforces_budget(self):
        @with_stage("generation", share=0.5)
        async def generate():
            await asyncio.sleep(100.0)

        async def scenario():
            with request_deadline(10.0):
                with pytest.raises(RequestDeadlineExceeded):
                    await generate()
                return now()

        assert run_virtual(scenario()) == pytest.approx(5.0)

    def test_decorator_rejects_sync_function(self):
        with pytest.raises(TypeError):
            with_stage("x")(lambda: None)

    def test_decorator_refuses_instantly_without_time(self):
        calls = []

        @with_stage("tool")
        async def tool():
            calls.append(1)

        async def scenario():
            with request_deadline(5.0):
                await asyncio.sleep(4.9)
                with pytest.raises(RequestDeadlineExceeded):
                    await tool()

        run_virtual(scenario())
        assert calls == []


@pytest.mark.integration
class TestDeadlineIntegration:
    """Нужен запущенный сервис: проверка сквозного срока в живом /query."""

    def test_live_api_returns_504_with_stage(self):
        pytest.skip("Requires running API — run manually")
