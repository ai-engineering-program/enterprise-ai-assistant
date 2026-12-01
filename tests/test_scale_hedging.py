import asyncio
import math
from dataclasses import replace

import pytest

from app.reliability.vtime import now, run_virtual
from app.scaling.hedging import (
    FanoutResult,
    HedgeBudget,
    HedgeResult,
    LatencyModel,
    PartialResultError,
    PercentileThreshold,
    SimConfig,
    attempt_latency_s,
    every_nth_request,
    fanout_partial,
    hedge_rate_upper_bound,
    hedged_call,
    percentile,
    required_component_quantile,
    simulate,
    slow_request_probability,
)

# ---------------------------------------------------------------------------
# Вспомогательные фабрики вызовов
# ---------------------------------------------------------------------------


class Scripted:
    """Вызов, у которого задержка и исход каждой попытки заданы заранее."""

    def __init__(self, script):
        # script[i] = (delay_s, value_or_exception)
        self.script = script
        self.started: list[tuple[int, float]] = []
        self.cancelled: list[int] = []
        self.finished: list[int] = []

    async def __call__(self, attempt: int):
        self.started.append((attempt, now()))
        delay, outcome = self.script[min(attempt, len(self.script) - 1)]
        try:
            await asyncio.sleep(delay)
        except asyncio.CancelledError:
            self.cancelled.append(attempt)
            raise
        self.finished.append(attempt)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


# ---------------------------------------------------------------------------
# Формулы
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestFormulas:
    def test_slow_request_probability(self):
        assert slow_request_probability(0.01, 1) == pytest.approx(0.01)
        assert slow_request_probability(0.01, 6) == pytest.approx(1 - 0.99**6)
        assert slow_request_probability(0.01, 6) == pytest.approx(0.05852, abs=1e-5)
        assert slow_request_probability(0.0, 50) == 0.0
        assert slow_request_probability(1.0, 3) == 1.0

    def test_every_nth_request_matches_story(self):
        assert every_nth_request(0.01, 6) == pytest.approx(17.09, abs=0.01)
        assert math.isinf(every_nth_request(0.0, 6))

    def test_fanout_grows_with_n(self):
        values = [slow_request_probability(0.01, n) for n in (1, 6, 17, 50, 100)]
        assert values == sorted(values)
        assert values[-1] == pytest.approx(0.634, abs=0.001)

    def test_required_component_quantile(self):
        assert required_component_quantile(0.95, 6) == pytest.approx(0.99149, abs=1e-5)
        assert required_component_quantile(0.99, 1) == pytest.approx(0.99)

    def test_hedge_rate_upper_bound(self):
        assert hedge_rate_upper_bound(0.95, 0) == 0.0
        assert hedge_rate_upper_bound(0.95, 1) == pytest.approx(0.05)
        assert hedge_rate_upper_bound(0.95, 2) == pytest.approx(0.05 + 0.0025)
        assert hedge_rate_upper_bound(0.99, 1) == pytest.approx(0.01)

    @pytest.mark.parametrize(
        "call",
        [
            lambda: slow_request_probability(-0.1, 3),
            lambda: slow_request_probability(1.1, 3),
            lambda: slow_request_probability(0.1, 0),
            lambda: every_nth_request(0.1, 0),
            lambda: required_component_quantile(1.0, 6),
            lambda: required_component_quantile(0.0, 6),
            lambda: required_component_quantile(0.9, 0),
            lambda: hedge_rate_upper_bound(1.0, 1),
            lambda: hedge_rate_upper_bound(0.9, -1),
        ],
    )
    def test_invalid_arguments(self, call):
        with pytest.raises(ValueError):
            call()

    def test_percentile_linear_interpolation(self):
        assert percentile([1, 2, 3, 4], 50) == pytest.approx(2.5)
        assert percentile([4, 1, 3, 2], 0) == 1
        assert percentile([4, 1, 3, 2], 100) == 4
        assert percentile(list(range(101)), 95) == pytest.approx(95.0)
        assert percentile([10, 20], 25) == pytest.approx(12.5)
        assert percentile([7.0], 99) == 7.0

    def test_percentile_does_not_mutate_and_validates(self):
        data = [3.0, 1.0, 2.0]
        percentile(data, 50)
        assert data == [3.0, 1.0, 2.0]
        with pytest.raises(ValueError):
            percentile([], 50)
        with pytest.raises(ValueError):
            percentile([1.0], 101)
        with pytest.raises(ValueError):
            percentile([1.0], -1)


# ---------------------------------------------------------------------------
# Порог и бюджет
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestThresholdAndBudget:
    def test_default_until_enough_samples(self):
        thr = PercentileThreshold(95.0, window=100, min_samples=5, default_s=0.2)
        assert thr.threshold_s() == 0.2
        for x in (0.01, 0.02, 0.03, 0.04):
            thr.observe(x)
        assert thr.samples == 4
        assert thr.threshold_s() == 0.2
        thr.observe(0.05)
        assert thr.threshold_s() == pytest.approx(percentile([0.01, 0.02, 0.03, 0.04, 0.05], 95.0))

    def test_window_slides(self):
        thr = PercentileThreshold(50.0, window=4, min_samples=4, default_s=1.0)
        for x in (10.0, 10.0, 10.0, 10.0):
            thr.observe(x)
        assert thr.threshold_s() == pytest.approx(10.0)
        for x in (1.0, 1.0, 1.0, 1.0):
            thr.observe(x)
        assert thr.samples == 4
        assert thr.threshold_s() == pytest.approx(1.0)

    def test_threshold_validation(self):
        with pytest.raises(ValueError):
            PercentileThreshold(0.0)
        with pytest.raises(ValueError):
            PercentileThreshold(100.0)
        with pytest.raises(ValueError):
            PercentileThreshold(95.0, window=10, min_samples=11)
        with pytest.raises(ValueError):
            PercentileThreshold(95.0, default_s=0)
        with pytest.raises(ValueError):
            PercentileThreshold(95.0).observe(-0.1)

    def test_budget_starts_full_and_spends(self):
        b = HedgeBudget(ratio=0.1, burst=3)
        assert b.tokens == 3.0
        assert [b.try_acquire() for _ in range(4)] == [True, True, True, False]
        assert b.hedges == 3
        assert b.denied == 1
        assert b.tokens == pytest.approx(0.0)

    def test_budget_refills_per_request_up_to_burst(self):
        b = HedgeBudget(ratio=0.25, burst=2)
        assert b.try_acquire() and b.try_acquire()
        assert not b.try_acquire()
        for _ in range(4):
            b.record_request()
        assert b.tokens == pytest.approx(1.0)
        assert b.try_acquire()
        for _ in range(100):
            b.record_request()
        assert b.tokens == pytest.approx(2.0)  # не выше burst
        assert b.requests == 104

    def test_budget_extra_load_ratio(self):
        b = HedgeBudget(ratio=1.0, burst=5)
        assert b.extra_load_ratio == 0.0
        for _ in range(10):
            b.record_request()
        for _ in range(2):
            b.try_acquire()
        assert b.extra_load_ratio == pytest.approx(0.2)

    def test_budget_validation(self):
        with pytest.raises(ValueError):
            HedgeBudget(ratio=-0.1)
        with pytest.raises(ValueError):
            HedgeBudget(ratio=1.5)
        with pytest.raises(ValueError):
            HedgeBudget(burst=-1)


# ---------------------------------------------------------------------------
# hedged_call
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestHedgedCall:
    def test_fast_primary_no_hedge(self):
        call = Scripted([(0.03, "a")])

        async def main():
            return await hedged_call(call, threshold_s=0.06)

        res = run_virtual(main())
        assert isinstance(res, HedgeResult)
        assert (res.value, res.winner, res.launched, res.hedges, res.cancelled) == ("a", 0, 1, 0, 0)
        assert res.latency_s == pytest.approx(0.03)
        assert [a for a, _ in call.started] == [0]

    def test_slow_primary_hedge_wins_and_primary_cancelled(self):
        call = Scripted([(1.0, "slow"), (0.02, "fast")])

        async def main():
            res = await hedged_call(call, threshold_s=0.06)
            return res, now()

        res, finished_at = run_virtual(main())
        assert res.value == "fast"
        assert (res.winner, res.launched, res.hedges, res.cancelled) == (1, 2, 1, 1)
        assert res.latency_s == pytest.approx(0.08)
        assert finished_at == pytest.approx(0.08)  # не ждали 1 секунду
        assert call.cancelled == [0]
        assert call.started[1][1] == pytest.approx(0.06)

    def test_primary_wins_after_hedge_started(self):
        call = Scripted([(0.07, "primary"), (0.05, "hedge")])

        async def main():
            return await hedged_call(call, threshold_s=0.06)

        res = run_virtual(main())
        assert (res.value, res.winner, res.launched, res.cancelled) == ("primary", 0, 2, 1)
        assert res.latency_s == pytest.approx(0.07)
        assert call.cancelled == [1]

    def test_zero_max_hedges_disables_hedging(self):
        call = Scripted([(1.0, "slow"), (0.01, "fast")])

        async def main():
            return await hedged_call(call, threshold_s=0.06, max_hedges=0)

        res = run_virtual(main())
        assert (res.value, res.launched, res.hedges) == ("slow", 1, 0)
        assert res.latency_s == pytest.approx(1.0)

    def test_second_hedge_launched_one_threshold_after_first(self):
        call = Scripted([(5.0, "p"), (5.0, "h1"), (0.01, "h2")])

        async def main():
            return await hedged_call(call, threshold_s=0.06, max_hedges=2)

        res = run_virtual(main())
        assert (res.value, res.winner, res.launched, res.hedges, res.cancelled) == ("h2", 2, 3, 2, 2)
        assert [round(t, 6) for _, t in call.started] == [0.0, 0.06, 0.12]
        assert res.latency_s == pytest.approx(0.13)
        assert sorted(call.cancelled) == [0, 1]

    def test_hedges_are_limited_by_max_hedges(self):
        call = Scripted([(5.0, "p"), (5.0, "h1"), (5.0, "h2")])

        async def main():
            return await hedged_call(call, threshold_s=0.06, max_hedges=1)

        res = run_virtual(main())
        assert res.launched == 2
        assert res.winner == 0  # основная быстрее, чем hedge, запущенный позже
        assert res.latency_s == pytest.approx(5.0)

    def test_budget_denies_hedge(self):
        call = Scripted([(1.0, "slow"), (0.01, "fast")])
        budget = HedgeBudget(ratio=0.0, burst=0)

        async def main():
            return await hedged_call(call, threshold_s=0.06, budget=budget)

        res = run_virtual(main())
        assert (res.value, res.launched, res.hedges) == ("slow", 1, 0)
        assert res.latency_s == pytest.approx(1.0)
        assert budget.requests == 1
        assert budget.denied == 1
        assert budget.hedges == 0

    def test_budget_allows_hedge_and_counts(self):
        call = Scripted([(1.0, "slow"), (0.01, "fast")])
        budget = HedgeBudget(ratio=0.0, burst=1)

        async def main():
            return await hedged_call(call, threshold_s=0.06, budget=budget)

        res = run_virtual(main())
        assert res.value == "fast"
        assert budget.hedges == 1
        assert budget.tokens == pytest.approx(0.0)

    def test_fast_primary_does_not_spend_budget(self):
        call = Scripted([(0.01, "ok")])
        budget = HedgeBudget(ratio=0.0, burst=1)

        async def main():
            return await hedged_call(call, threshold_s=0.06, budget=budget)

        run_virtual(main())
        assert budget.tokens == pytest.approx(1.0)
        assert budget.requests == 1
        assert budget.hedges == 0

    def test_primary_failure_launches_hedge_immediately(self):
        call = Scripted([(0.01, RuntimeError("boom")), (0.02, "ok")])

        async def main():
            return await hedged_call(call, threshold_s=0.5)

        res = run_virtual(main())
        assert (res.value, res.winner, res.launched) == ("ok", 1, 2)
        assert res.latency_s == pytest.approx(0.03)
        assert call.started[1][1] == pytest.approx(0.01)

    def test_all_attempts_fail_raises_last_error(self):
        call = Scripted([(0.01, KeyError("primary")), (0.02, ValueError("hedge"))])

        async def main():
            return await hedged_call(call, threshold_s=0.5)

        with pytest.raises(ValueError, match="hedge"):
            run_virtual(main())

    def test_failure_without_budget_raises_primary_error(self):
        call = Scripted([(0.01, KeyError("primary")), (0.02, "ok")])
        budget = HedgeBudget(ratio=0.0, burst=0)

        async def main():
            return await hedged_call(call, threshold_s=0.5, budget=budget)

        with pytest.raises(KeyError):
            run_virtual(main())
        assert [a for a, _ in call.started] == [0]

    def test_failed_hedge_does_not_beat_slow_primary(self):
        call = Scripted([(0.5, "primary"), (0.04, RuntimeError("hedge failed"))])

        async def main():
            return await hedged_call(call, threshold_s=0.06)

        res = run_virtual(main())
        assert (res.value, res.winner, res.launched) == ("primary", 0, 2)
        assert res.latency_s == pytest.approx(0.5)

    def test_outer_cancellation_cancels_attempts(self):
        call = Scripted([(10.0, "p"), (10.0, "h")])

        async def main():
            task = asyncio.ensure_future(hedged_call(call, threshold_s=0.06))
            await asyncio.sleep(0.1)  # основная и hedge уже запущены
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            return sorted(call.cancelled)

        assert run_virtual(main()) == [0, 1]

    def test_losers_are_finished_before_return(self):
        call = Scripted([(1.0, "slow"), (0.02, "fast")])

        async def main():
            await hedged_call(call, threshold_s=0.06)
            assert call.cancelled == [0]
            assert call.finished == [1]
            return len(asyncio.all_tasks()) - 1  # без самой main

        assert run_virtual(main()) == 0

    @pytest.mark.parametrize("kwargs", [{"threshold_s": 0.0}, {"threshold_s": -1.0}, {"threshold_s": math.nan}, {"threshold_s": 0.1, "max_hedges": -1}])
    def test_validation(self, kwargs):
        async def main():
            return await hedged_call(Scripted([(0.0, 1)]), **kwargs)

        with pytest.raises(ValueError):
            run_virtual(main())


# ---------------------------------------------------------------------------
# fanout_partial
# ---------------------------------------------------------------------------


def _shard_calls(delays, fail=()):
    log = {"cancelled": []}

    def make(i, d):
        async def call():
            try:
                await asyncio.sleep(d)
            except asyncio.CancelledError:
                log["cancelled"].append(i)
                raise
            if i in fail:
                raise RuntimeError(f"shard {i} failed")
            return f"shard-{i}"

        return call

    return [make(i, d) for i, d in enumerate(delays)], log


@pytest.mark.unit
class TestFanoutPartial:
    def test_all_complete_returns_early(self):
        calls, _ = _shard_calls([0.02, 0.05, 0.03])

        async def main():
            res = await fanout_partial(calls, deadline_s=1.0)
            return res, now()

        res, t = run_virtual(main())
        assert isinstance(res, FanoutResult)
        assert res.complete
        assert res.results == {0: "shard-0", 1: "shard-1", 2: "shard-2"}
        assert res.missing == () and res.failed == ()
        assert res.elapsed_s == pytest.approx(0.05)
        assert t == pytest.approx(0.05)

    def test_partial_result_at_deadline(self):
        calls, log = _shard_calls([0.04, 0.04, 5.0, 0.04, 0.04, 0.04])

        async def main():
            res = await fanout_partial(calls, deadline_s=0.2, min_results=5)
            return res, now()

        res, t = run_virtual(main())
        assert not res.complete
        assert sorted(res.results) == [0, 1, 3, 4, 5]
        assert res.missing == (2,)
        assert res.failed == ()
        assert res.elapsed_s == pytest.approx(0.2)
        assert t == pytest.approx(0.2)
        assert log["cancelled"] == [2]

    def test_default_requires_all_results(self):
        calls, log = _shard_calls([0.04, 5.0, 0.04])

        async def main():
            await fanout_partial(calls, deadline_s=0.2)

        with pytest.raises(PartialResultError) as info:
            run_virtual(main())
        err = info.value
        assert (err.got, err.needed) == (2, 3)
        assert err.partial.missing == (1,)
        assert sorted(err.partial.results) == [0, 2]
        assert err.partial.elapsed_s == pytest.approx(0.2)
        assert log["cancelled"] == [1]

    def test_failed_call_is_reported_not_raised(self):
        calls, _ = _shard_calls([0.01, 0.02, 0.03], fail=(1,))

        async def main():
            return await fanout_partial(calls, deadline_s=1.0, min_results=2)

        res = run_virtual(main())
        assert res.failed == (1,)
        assert res.missing == ()
        assert sorted(res.results) == [0, 2]
        assert not res.complete

    def test_too_many_failures_raise(self):
        calls, _ = _shard_calls([0.01, 0.02, 0.03], fail=(0, 1))

        async def main():
            await fanout_partial(calls, deadline_s=1.0, min_results=2)

        with pytest.raises(PartialResultError) as info:
            run_virtual(main())
        assert info.value.partial.failed == (0, 1)

    def test_outer_cancellation_cancels_calls(self):
        calls, log = _shard_calls([10.0, 10.0])

        async def main():
            task = asyncio.ensure_future(fanout_partial(calls, deadline_s=100.0))
            await asyncio.sleep(0.1)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        run_virtual(main())
        assert sorted(log["cancelled"]) == [0, 1]

    @pytest.mark.parametrize(
        "n, deadline, min_results",
        [(0, 1.0, None), (2, 0.0, None), (2, -1.0, None), (2, 1.0, 0), (2, 1.0, 3)],
    )
    def test_validation(self, n, deadline, min_results):
        calls, _ = _shard_calls([0.01] * n)

        async def main():
            await fanout_partial(calls, deadline_s=deadline, min_results=min_results)

        with pytest.raises(ValueError):
            run_virtual(main())

    def test_hedged_shards_inside_fanout(self):
        # шард 1: основная попытка 3 с, hedge 0.03 с; шард 0 обычный
        scripts = {0: Scripted([(0.04, "s0")]), 1: Scripted([(3.0, "s1-slow"), (0.03, "s1")])}

        def shard(i):
            async def call():
                return (await hedged_call(scripts[i], threshold_s=0.06)).value

            return call

        async def main():
            return await fanout_partial([shard(0), shard(1)], deadline_s=0.5)

        res = run_virtual(main())
        assert res.complete
        assert res.results == {0: "s0", 1: "s1"}
        assert res.elapsed_s == pytest.approx(0.09)
        assert scripts[1].cancelled == [0]


# ---------------------------------------------------------------------------
# Симуляция
# ---------------------------------------------------------------------------

REQ = 400


def _shard_latencies(cfg: SimConfig, req: int):
    return [
        [attempt_latency_s(cfg.latency, cfg.seed, req, s, a) for a in range(2)]
        for s in range(cfg.shards)
    ]


def _expected_latencies(cfg: SimConfig, hedge: bool, thr: float | None = None):
    out = []
    for req in range(cfg.requests):
        per_shard = []
        for l0, l1 in _shard_latencies(cfg, req):
            per_shard.append(min(l0, thr + l1) if hedge else l0)
        out.append(max(per_shard))
    return out


@pytest.mark.unit
class TestSimulation:
    def test_attempt_latency_is_deterministic_and_heavy_tailed(self):
        model = LatencyModel()
        a = attempt_latency_s(model, 7, 1, 2, 0)
        assert a == attempt_latency_s(model, 7, 1, 2, 0)
        assert a != attempt_latency_s(model, 7, 1, 2, 1)
        sample = [attempt_latency_s(model, 7, r, 0, 0) for r in range(3000)]
        assert percentile(sample, 50) == pytest.approx(0.040, rel=0.1)
        assert percentile(sample, 95) == pytest.approx(0.060, rel=0.15)
        assert percentile(sample, 99.5) > 0.5

    def test_config_validation(self):
        with pytest.raises(ValueError):
            SimConfig(shards=0)
        with pytest.raises(ValueError):
            SimConfig(requests=0)
        with pytest.raises(ValueError):
            SimConfig(max_hedges=-1)
        with pytest.raises(ValueError):
            SimConfig(threshold_s=0.0)
        with pytest.raises(ValueError):
            SimConfig(min_results=7)

    def test_baseline_matches_independent_computation(self):
        cfg = SimConfig(requests=REQ, max_hedges=0)
        rep = simulate(cfg)
        expected = _expected_latencies(cfg, hedge=False)
        assert rep.requests == REQ
        assert rep.primary_calls == REQ * cfg.shards
        assert rep.hedges == 0
        assert rep.extra_load_ratio == 0.0
        assert rep.partial_share == 0.0 and rep.failed_share == 0.0
        assert rep.p50_s == pytest.approx(percentile(expected, 50))
        assert rep.p95_s == pytest.approx(percentile(expected, 95))
        assert rep.p99_s == pytest.approx(percentile(expected, 99))
        assert rep.p99_s > 0.7  # хвост шарда виден в запросе

    def test_hedging_without_budget_matches_independent_computation(self):
        cfg = SimConfig(requests=REQ, budget_ratio=None, threshold_s=0.060)
        rep = simulate(cfg)
        expected = _expected_latencies(cfg, hedge=True, thr=0.060)
        assert rep.p50_s == pytest.approx(percentile(expected, 50))
        assert rep.p95_s == pytest.approx(percentile(expected, 95))
        assert rep.p99_s == pytest.approx(percentile(expected, 99))
        slow_primaries = sum(
            1 for req in range(REQ) for l0, _ in _shard_latencies(cfg, req) if l0 > 0.060
        )
        assert rep.primary_calls == REQ * cfg.shards
        assert rep.hedges == slow_primaries
        assert rep.extra_load_ratio == pytest.approx(slow_primaries / (REQ * cfg.shards))
        assert 0.03 < rep.extra_load_ratio < 0.10

    def test_hedging_cuts_the_tail(self):
        base = simulate(SimConfig(requests=REQ, max_hedges=0))
        hedged = simulate(SimConfig(requests=REQ, budget_ratio=None))
        assert hedged.p99_s < base.p99_s / 4
        assert hedged.p95_s < base.p95_s
        assert hedged.p50_s == pytest.approx(base.p50_s, rel=0.01)  # медиану hedging не трогает

    def test_budget_caps_extra_load(self):
        cfg = SimConfig(requests=REQ, budget_ratio=0.02, budget_burst=5.0)
        rep = simulate(cfg)
        calls = REQ * cfg.shards
        assert rep.hedges <= 5.0 + 0.02 * calls + 1e-9
        assert rep.extra_load_ratio < 0.03
        full = simulate(replace(cfg, budget_ratio=None))
        assert full.hedges > rep.hedges
        assert rep.p99_s > full.p99_s  # слишком маленький бюджет оставляет хвост

    def test_partial_results_by_deadline(self):
        cfg = SimConfig(requests=REQ, max_hedges=0, deadline_s=0.2, min_results=5)
        rep = simulate(cfg)
        slow_counts = [
            sum(1 for l0, _ in _shard_latencies(cfg, req) if l0 > 0.2) for req in range(REQ)
        ]
        assert rep.partial_share == pytest.approx(sum(1 for c in slow_counts if c >= 1) / REQ)
        assert rep.failed_share == pytest.approx(sum(1 for c in slow_counts if c >= 2) / REQ)
        assert rep.p99_s == pytest.approx(0.2)  # запрос не ждёт дольше дедлайна
        assert 0 < rep.partial_share < 0.15

    def test_adaptive_threshold(self):
        base = simulate(SimConfig(requests=REQ, max_hedges=0))
        rep = simulate(SimConfig(requests=REQ, threshold_s=None, threshold_pct=95.0, budget_ratio=None))
        assert 0 < rep.hedges
        assert rep.extra_load_ratio < 0.15
        assert rep.p99_s < base.p99_s / 3

    def test_simulation_is_deterministic(self):
        cfg = SimConfig(requests=150)
        assert simulate(cfg) == simulate(cfg)
        assert simulate(cfg) != simulate(replace(cfg, seed=8))
