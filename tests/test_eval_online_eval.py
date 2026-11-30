import asyncio
import json
import re
from dataclasses import dataclass

import pytest

from app.evaluation.cases import CaseResult, EvalCase, MetricScore
from app.evaluation.metrics import (
    COST_FREE,
    COST_MEDIUM,
    KIND_DETERMINISTIC,
    KIND_HUMAN,
    KIND_REFERENCE_BASED,
    KIND_REFERENCE_FREE,
    COST_HIGH,
    Metric,
    MetricRegistry,
    MetricSpec,
)
from app.evaluation.online_eval import (
    BASIS_NEW_SLICE,
    BASIS_RISK,
    BASIS_SLICE,
    BASIS_UNIFORM,
    DIM_ALL,
    KIND_MEAN,
    KIND_PROPORTION,
    SKIP_BUDGET,
    SKIP_NOT_SELECTED,
    InMemoryResultSink,
    OnlineAggregator,
    OnlineBudget,
    OnlineEvaluator,
    OnlineResult,
    OnlineSampler,
    SamplingDecision,
    SamplingPolicy,
    SliceTracker,
    TrafficRecord,
    expected_evaluated,
    export_candidates,
    find_problem_results,
    known_slices_from_cases,
    online_metrics,
    rate_for_halfwidth,
    to_thread_scorer,
)
from app.evaluation.slices import wilson_interval


# --------------------------------------------------------------------------
# Помощники
# --------------------------------------------------------------------------


class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def record(i, *, intent="refund", risk="low", created_at=0.0, cost=1.0, query=None, answer="ответ"):
    return TrafficRecord(
        trace_id=f"trace-{i:06d}",
        query=query or f"вопрос номер {i}",
        answer=answer,
        created_at=created_at,
        slices={"intent": intent, "risk": risk},
        contexts=("фрагмент регламента",),
        cost_rub=cost,
    )


def decision(rec: TrafficRecord, *, sampled: bool = True) -> SamplingDecision:
    return SamplingDecision(rec.trace_id, sampled, 0.1, BASIS_UNIFORM, "" if sampled else SKIP_NOT_SELECTED)


def make_sampler(clock, *, policy=None, share=1.0, estimate=0.001, reserve=0.5, known=(("intent", "refund"),)):
    return OnlineSampler(
        policy or SamplingPolicy(),
        OnlineBudget(share, estimate, reserve_share=reserve),
        SliceTracker(clock, known=known),
    )


def faithfulness(case, result):
    bad = "выдумка" in result.output
    return MetricScore("faithfulness", 0.0 if bad else 1.0, passed=not bad)


def tone(case, result):
    return MetricScore("tone", 0.8 if "грубо" not in result.output else 0.2)


def result_at(i, *, observed_at=0.0, intent="refund", risk="low", scores=(), errors=(), cost=0.5, query=None, answer="ответ"):
    return OnlineResult(
        trace_id=f"trace-{i:06d}",
        observed_at=observed_at,
        evaluated_at=observed_at + 30.0,
        slices={"intent": intent, "risk": risk},
        scores=tuple(scores),
        query=query or f"вопрос номер {i}",
        answer=answer,
        contexts=("ctx",),
        errors=tuple(errors),
        cost_rub=cost,
        basis=BASIS_UNIFORM,
    )


@dataclass(frozen=True)
class FakeMatch:
    pii_type: str


class FakeSanitizer:
    """Маскирует телефоны и email; возвращает найденные совпадения как PIISanitizer."""

    def sanitize(self, text, mode="mask"):
        found = []

        def phone(_):
            found.append(FakeMatch("phone"))
            return "[PHONE]"

        def email(_):
            found.append(FakeMatch("email"))
            return "[EMAIL]"

        text = re.sub(r"\+?\d[\d\- ]{8,}\d", phone, text)
        text = re.sub(r"[\w.]+@[\w.]+", email, text)
        return text, found


class BrokenSanitizer:
    def sanitize(self, text, mode="mask"):
        raise RuntimeError("sanitizer down")


# ==========================================================================
# Задание 1: семплер, бюджет, планирование
# ==========================================================================


@pytest.mark.unit
class TestPolicy:
    def test_uniform_by_default(self):
        policy = SamplingPolicy()
        rate, basis = policy.rate_for(record(1, risk="low"))
        assert (rate, basis) == (0.02, BASIS_UNIFORM)

    def test_risk_rate_raises_share(self):
        rate, basis = SamplingPolicy().rate_for(record(1, risk="high"))
        assert (rate, basis) == (0.25, BASIS_RISK)

    def test_explicit_slice_rate(self):
        policy = SamplingPolicy(slice_rates={"tariff": 0.1})
        assert policy.rate_for(record(1, intent="tariff")) == (0.1, BASIS_SLICE)

    def test_new_slice_is_boosted(self):
        clock = FakeClock()
        tracker = SliceTracker(clock)
        tracker.observe("intent", "new_product")
        rate, basis = SamplingPolicy().rate_for(record(1, intent="new_product"), tracker)
        assert (rate, basis) == (0.2, BASIS_NEW_SLICE)

    def test_maximum_wins(self):
        clock = FakeClock()
        tracker = SliceTracker(clock)
        tracker.observe("intent", "new_product")
        rate, basis = SamplingPolicy().rate_for(record(1, intent="new_product", risk="high"), tracker)
        assert (rate, basis) == (0.25, BASIS_RISK)

    def test_lower_rate_never_reduces_base(self):
        policy = SamplingPolicy(base_rate=0.1, risk_rates={"low": 0.01})
        assert policy.rate_for(record(1, risk="low")) == (0.1, BASIS_UNIFORM)

    def test_without_tracker_new_slice_is_ignored(self):
        assert SamplingPolicy().rate_for(record(1, intent="new_product"), None) == (0.02, BASIS_UNIFORM)

    def test_invalid_rate_rejected(self):
        with pytest.raises(ValueError):
            SamplingPolicy(base_rate=1.5)
        with pytest.raises(ValueError):
            SamplingPolicy(risk_rates={"high": -0.1})


@pytest.mark.unit
class TestSliceTracker:
    def test_first_seen_is_new_then_expires(self):
        clock = FakeClock(1000.0)
        tracker = SliceTracker(clock, new_for_s=3600)
        tracker.observe("intent", "x")
        assert tracker.is_new("intent", "x")
        clock.advance(3599)
        assert tracker.is_new("intent", "x")
        clock.advance(1)
        assert not tracker.is_new("intent", "x")

    def test_first_observation_time_is_kept(self):
        clock = FakeClock()
        tracker = SliceTracker(clock, new_for_s=100)
        tracker.observe("intent", "x")
        clock.advance(90)
        tracker.observe("intent", "x")  # повторное наблюдение не продлевает «новизну»
        clock.advance(20)
        assert not tracker.is_new("intent", "x")

    def test_unseen_and_known_are_not_new(self):
        clock = FakeClock()
        tracker = SliceTracker(clock, known={("intent", "refund")})
        tracker.observe("intent", "refund")
        assert not tracker.is_new("intent", "refund")
        assert not tracker.is_new("intent", "never_seen")

    def test_dimensions_are_independent(self):
        tracker = SliceTracker(FakeClock())
        tracker.observe("intent", "x")
        assert not tracker.is_new("risk", "x")

    def test_known_from_cases(self):
        cases = [
            EvalCase(case_id="a", input="q1", slices={"intent": "refund", "risk": "low"}),
            EvalCase(case_id="b", input="q2", slices={"intent": "tariff"}),
            EvalCase(case_id="c", input="q3"),
        ]
        assert known_slices_from_cases(cases) == {("intent", "refund"), ("intent", "tariff")}

    def test_invalid_window(self):
        with pytest.raises(ValueError):
            SliceTracker(FakeClock(), new_for_s=0)


@pytest.mark.unit
class TestBudget:
    def test_nothing_allowed_before_traffic(self):
        budget = OnlineBudget(0.05, 0.5)
        assert not budget.can_spend(priority=True)

    def test_allowance_is_share_of_traffic(self):
        budget = OnlineBudget(0.05, 0.5)
        budget.observe_traffic(100.0)
        assert budget.allowance_rub == pytest.approx(5.0)

    def test_priority_uses_full_allowance_uniform_only_unreserved(self):
        budget = OnlineBudget(0.05, 0.5, reserve_share=0.5)
        budget.observe_traffic(100.0)  # 5 рублей = 10 оценок; для uniform доступно 2,5 = 5 оценок
        spent_uniform = 0
        while budget.can_spend(priority=False):
            budget.spend()
            spent_uniform += 1
        assert spent_uniform == 5
        spent_priority = 0
        while budget.can_spend(priority=True):
            budget.spend()
            spent_priority += 1
        assert spent_priority == 5
        assert budget.spent_rub == pytest.approx(5.0)
        assert budget.utilization == pytest.approx(1.0)

    def test_spend_returns_estimate(self):
        budget = OnlineBudget(0.5, 0.25)
        budget.observe_traffic(10.0)
        assert budget.spend() == 0.25
        assert budget.spent_rub == 0.25

    def test_utilization_without_traffic_is_zero(self):
        assert OnlineBudget(0.1, 1.0).utilization == 0.0

    def test_validation(self):
        for args in ((0.0, 1.0), (1.5, 1.0), (0.1, 0.0)):
            with pytest.raises(ValueError):
                OnlineBudget(*args)
        with pytest.raises(ValueError):
            OnlineBudget(0.1, 1.0, reserve_share=1.0)
        with pytest.raises(ValueError):
            OnlineBudget(0.1, 1.0).observe_traffic(-1.0)


@pytest.mark.unit
class TestSampler:
    def test_decision_is_stable_by_trace_id(self):
        s1 = make_sampler(FakeClock())
        s2 = make_sampler(FakeClock())
        rec = [record(i) for i in range(500)]
        first = [s1.consider(r).sampled for r in rec]
        second = [s2.consider(r).sampled for r in rec]
        assert first == second

    def test_uniform_share_matches_rate(self):
        sampler = make_sampler(FakeClock())
        n = sum(sampler.consider(record(i)).sampled for i in range(20000))
        assert 330 <= n <= 470  # ожидание 400 при доле 2%

    def test_high_risk_sampled_more(self):
        sampler = make_sampler(FakeClock())
        n = sum(sampler.consider(record(i, risk="high")).sampled for i in range(4000))
        assert 0.21 <= n / 4000 <= 0.29

    def test_sampled_at_low_rate_stays_sampled_at_higher(self):
        low = make_sampler(FakeClock(), policy=SamplingPolicy(base_rate=0.02))
        high = make_sampler(FakeClock(), policy=SamplingPolicy(base_rate=0.2))
        for i in range(3000):
            rec = record(i)
            if low.consider(rec).sampled:
                assert high.consider(rec).sampled

    def test_decision_fields(self):
        sampler = make_sampler(FakeClock(), policy=SamplingPolicy(base_rate=1.0))
        d = sampler.consider(record(1))
        assert d.sampled and d.trace_id == "trace-000001"
        assert d.rate == 1.0 and d.basis == BASIS_UNIFORM and d.skipped == ""
        assert d.reserved_rub == pytest.approx(0.001)

    def test_not_selected_reason(self):
        sampler = make_sampler(FakeClock(), policy=SamplingPolicy(base_rate=0.0))
        d = sampler.consider(record(1))
        assert not d.sampled and d.skipped == SKIP_NOT_SELECTED and d.reserved_rub == 0.0

    def test_new_slice_boost_then_expires(self):
        clock = FakeClock()
        sampler = make_sampler(clock, known={("intent", "refund")})
        first = sum(sampler.consider(record(i, intent="new_product")).sampled for i in range(3000))
        assert 0.16 <= first / 3000 <= 0.24
        clock.advance(8 * 86400)
        later = sum(sampler.consider(record(10000 + i, intent="new_product")).sampled for i in range(3000))
        assert later / 3000 <= 0.04
        assert sampler.stats.by_basis[BASIS_NEW_SLICE] == first

    def test_tracker_sees_unsampled_requests_too(self):
        clock = FakeClock()
        sampler = make_sampler(clock, policy=SamplingPolicy(base_rate=0.0, new_slice_rate=0.0))
        sampler.consider(record(1, intent="new_product"))
        assert sampler.tracker.is_new("intent", "new_product")

    def test_known_slice_is_not_boosted(self):
        sampler = make_sampler(FakeClock(), known={("intent", "refund")})
        n = sum(sampler.consider(record(i, intent="refund")).sampled for i in range(3000))
        assert n / 3000 <= 0.04

    def test_budget_caps_total_spend(self):
        policy = SamplingPolicy(base_rate=1.0)
        sampler = make_sampler(FakeClock(), policy=policy, share=0.01, estimate=1.0)
        decisions = [sampler.consider(record(i, cost=1.0)) for i in range(1000)]
        sampled = [d for d in decisions if d.sampled]
        assert len(sampled) == 5  # доступно половина бюджета для uniform: 0,5% от 1000 ₽
        skipped = [d for d in decisions if d.skipped == SKIP_BUDGET]
        assert len(skipped) == 995
        assert sampler.stats.seen == 1000 and sampler.stats.sampled == 5 and sampler.stats.skipped_budget == 995
        assert sampler.budget.spent_rub <= sampler.budget.allowance_rub + 1e-9

    def test_priority_traffic_uses_reserved_budget(self):
        policy = SamplingPolicy(base_rate=0.5, risk_rates={"high": 1.0})
        sampler = make_sampler(FakeClock(), policy=policy, share=0.05, estimate=1.0)
        for i in range(1000):
            sampler.consider(record(i, risk="low", cost=1.0))
        uniform_spent = sampler.budget.spent_rub
        assert uniform_spent <= 0.5 * sampler.budget.allowance_rub + 1e-9
        high = [sampler.consider(record(5000 + i, risk="high", cost=1.0)) for i in range(1000)]
        assert sum(d.sampled for d in high) >= 50
        assert sampler.budget.spent_rub <= sampler.budget.allowance_rub + 1e-9


@pytest.mark.unit
class TestPlanning:
    def test_expected_evaluated(self):
        assert expected_evaluated(20000, 0.2, 0.02, 3) == pytest.approx(240.0)
        assert expected_evaluated(1000, 0.2, 0.02, 3) == pytest.approx(12.0)
        assert expected_evaluated(1000, 0.2, 0.2, 3) == pytest.approx(120.0)

    def test_expected_validation(self):
        with pytest.raises(ValueError):
            expected_evaluated(-1, 0.2, 0.02, 3)
        with pytest.raises(ValueError):
            expected_evaluated(1000, 1.2, 0.02, 3)
        with pytest.raises(ValueError):
            expected_evaluated(1000, 0.2, 2.0, 3)

    def test_rate_for_halfwidth(self):
        # 246 оценённых запросов для полуширины 0,05 при p=0,8; пул 5000*0,2*3 = 3000
        assert rate_for_halfwidth(5000, 0.2, 3, 0.05) == pytest.approx(246 / 3000)

    def test_rate_is_capped_at_one(self):
        assert rate_for_halfwidth(100, 0.2, 3, 0.05) == 1.0

    def test_wider_interval_needs_lower_rate(self):
        assert rate_for_halfwidth(5000, 0.2, 3, 0.10) < rate_for_halfwidth(5000, 0.2, 3, 0.05)

    def test_empty_pool_rejected(self):
        with pytest.raises(ValueError):
            rate_for_halfwidth(0, 0.2, 3, 0.05)


def _registry() -> MetricRegistry:
    def fn(case, result):
        return MetricScore("x", 1.0)

    def metric(name, kind, cost, ref=False):
        return Metric(MetricSpec(name, kind, cost, needs_reference=ref), fn)

    return MetricRegistry(
        [
            metric("contract_ok", KIND_DETERMINISTIC, COST_FREE),
            metric("exact", KIND_REFERENCE_BASED, COST_FREE, ref=True),
            metric("faith", KIND_REFERENCE_FREE, COST_MEDIUM),
            metric("expert", KIND_HUMAN, COST_HIGH),
        ]
    )


@pytest.mark.unit
class TestOnlineMetrics:
    def test_only_reference_free_and_automatic(self):
        names = [m.name for m in online_metrics(_registry())]
        assert names == ["contract_ok", "faith"]

    def test_cost_limit(self):
        names = [m.name for m in online_metrics(_registry(), max_cost=COST_FREE)]
        assert names == ["contract_ok"]

    def test_kind_filter(self):
        names = [m.name for m in online_metrics(_registry(), kinds=[KIND_REFERENCE_FREE])]
        assert names == ["faith"]


# ==========================================================================
# Задание 2: очередь, агрегаты, кандидаты
# ==========================================================================


def run_pipeline(scorers, records, *, clock=None, sink=None, **kwargs):
    clock = clock or FakeClock(1000.0)
    sink = sink or InMemoryResultSink()
    evaluator = OnlineEvaluator(scorers, sink, clock=clock, **kwargs)

    async def main():
        await evaluator.start()
        for rec in records:
            evaluator.submit(rec, decision(rec))
        await evaluator.stop()

    asyncio.run(main())
    return evaluator, sink


@pytest.mark.unit
class TestEvaluator:
    def test_submit_does_not_block_or_run_scorers(self):
        started = []

        def scorer(case, result):
            started.append(case.case_id)
            return MetricScore("m", 1.0)

        evaluator = OnlineEvaluator([scorer], InMemoryResultSink(), clock=FakeClock())
        rec = record(1)
        assert evaluator.submit(rec, decision(rec)) is True  # без запущенного цикла событий
        assert evaluator.pending == 1
        assert started == []
        assert evaluator.stats.submitted == 1

    def test_unsampled_decision_is_ignored(self):
        evaluator = OnlineEvaluator([faithfulness], InMemoryResultSink(), clock=FakeClock())
        rec = record(1)
        assert evaluator.submit(rec, decision(rec, sampled=False)) is False
        assert evaluator.pending == 0 and evaluator.stats.submitted == 0

    def test_full_queue_drops_instead_of_blocking(self):
        evaluator = OnlineEvaluator([faithfulness], InMemoryResultSink(), clock=FakeClock(), max_queue=2)
        outcomes = [evaluator.submit(r, decision(r)) for r in (record(1), record(2), record(3))]
        assert outcomes == [True, True, False]
        assert evaluator.stats.dropped_full == 1 and evaluator.pending == 2

    def test_results_are_scored_and_linked_to_trace(self):
        async def async_tone(case, result):
            await asyncio.sleep(0)
            return [MetricScore("tone", 0.8)]

        clock = FakeClock(5000.0)
        records = [record(i, created_at=4000.0 + i) for i in range(6)]
        evaluator, sink = run_pipeline([faithfulness, async_tone], records, clock=clock, eval_cost_rub=0.4)
        assert len(sink.results) == 6
        assert evaluator.stats.evaluated == 6 and evaluator.stats.with_errors == 0
        first = sink.for_trace("trace-000003")
        assert first is not None and first.ok
        assert [s.name for s in first.scores] == ["faithfulness", "tone"]
        assert first.observed_at == 4003.0 and first.evaluated_at == 5000.0
        assert first.slices == {"intent": "refund", "risk": "low"}
        assert first.cost_rub == 0.4 and first.basis == BASIS_UNIFORM
        assert first.query == "вопрос номер 3" and first.answer == "ответ"
        assert pytest.approx(first.to_case_result().cost_rub) == 0.4

    def test_scorer_sees_contexts_slices_and_answer(self):
        seen = {}

        def spy(case, result):
            seen.update(
                input=case.input,
                slices=dict(case.slices),
                output=result.output,
                contexts=list(result.metadata["contexts"]),
                case_id=case.case_id,
            )
            return MetricScore("spy", 1.0)

        run_pipeline([spy], [record(7, intent="tariff")])
        assert seen == {
            "input": "вопрос номер 7",
            "slices": {"intent": "tariff", "risk": "low"},
            "output": "ответ",
            "contexts": ["фрагмент регламента"],
            "case_id": "trace-000007",
        }

    def test_scorer_failure_is_isolated(self):
        def boom(case, result):
            raise ValueError("judge returned garbage")

        evaluator, sink = run_pipeline([boom, faithfulness], [record(i) for i in range(4)])
        assert len(sink.results) == 4  # воркеры живы, все запросы обработаны
        for result in sink.results:
            assert [s.name for s in result.scores] == ["faithfulness"]
            assert len(result.errors) == 1
            assert result.errors[0] == "scorer boom: ValueError: judge returned garbage"
            assert not result.ok
        assert evaluator.stats.with_errors == 4

    def test_timeout_is_recorded_not_raised(self):
        async def hang(case, result):
            await asyncio.Event().wait()

        _, sink = run_pipeline([hang, faithfulness], [record(1)], timeout_s=0.01)
        [result] = sink.results
        assert result.errors == ("scorer hang: timeout",)
        assert [s.name for s in result.scores] == ["faithfulness"]

    def test_concurrency_is_limited(self):
        state = {"now": 0, "max": 0}

        async def slow(case, result):
            state["now"] += 1
            state["max"] = max(state["max"], state["now"])
            for _ in range(5):
                await asyncio.sleep(0)
            state["now"] -= 1
            return MetricScore("m", 1.0)

        _, sink = run_pipeline([slow], [record(i) for i in range(12)], concurrency=3)
        assert len(sink.results) == 12
        assert state["max"] == 3

    def test_sink_failure_does_not_kill_workers(self):
        class FlakySink(InMemoryResultSink):
            def __init__(self):
                super().__init__()
                self.calls = 0

            def add(self, result):
                self.calls += 1
                if self.calls == 1:
                    raise OSError("disk full")
                super().add(result)

        sink = FlakySink()
        evaluator, _ = run_pipeline([faithfulness], [record(i) for i in range(5)], sink=sink, concurrency=1)
        assert len(sink.results) == 4
        assert evaluator.stats.sink_errors == 1 and evaluator.stats.evaluated == 4

    def test_stop_without_drain_leaves_queue(self):
        evaluator = OnlineEvaluator([faithfulness], InMemoryResultSink(), clock=FakeClock(), concurrency=1)

        async def main():
            await evaluator.start()
            for i in range(5):
                rec = record(i)
                evaluator.submit(rec, decision(rec))
            await evaluator.stop(drain=False)

        asyncio.run(main())
        assert evaluator.stats.evaluated < 5

    def test_to_thread_scorer_runs_sync_code(self):
        def sync_scorer(case, result):
            return MetricScore("sync_judge", 1.0, passed=True)

        wrapped = to_thread_scorer(sync_scorer, name="sync_judge")
        _, sink = run_pipeline([wrapped], [record(1)])
        assert sink.results[0].score("sync_judge").passed is True

    def test_invalid_config(self):
        with pytest.raises(ValueError):
            OnlineEvaluator([], InMemoryResultSink(), clock=FakeClock(), concurrency=0)
        with pytest.raises(ValueError):
            OnlineEvaluator([], InMemoryResultSink(), clock=FakeClock(), timeout_s=0)


def passed_score(ok: bool, name="faithfulness"):
    return MetricScore(name, 1.0 if ok else 0.0, passed=ok)


@pytest.mark.unit
class TestAggregator:
    def test_proportion_with_wilson_interval(self):
        agg = OnlineAggregator(3600.0, clock=FakeClock(10_000.0))
        for i in range(10):
            agg.add(result_at(i, observed_at=100.0 + i, scores=[passed_score(i < 8)]))
        rows = [r for r in agg.report() if (r.dimension, r.value) == (DIM_ALL, DIM_ALL)]
        [row] = rows
        low, high = wilson_interval(8, 10)
        assert row.kind == KIND_PROPORTION and row.n == 10 and row.metric == "faithfulness"
        assert row.estimate == pytest.approx(0.8)
        assert (row.ci_low, row.ci_high) == pytest.approx((low, high))
        assert (row.window_start, row.window_end) == (0.0, 3600.0)

    def test_mean_with_normal_interval(self):
        agg = OnlineAggregator(3600.0, clock=FakeClock(10_000.0))
        for i, value in enumerate([0.2, 0.4, 0.6, 0.8]):
            agg.add(result_at(i, observed_at=10.0, scores=[MetricScore("tone", value)]))
        row = next(r for r in agg.report() if r.dimension == DIM_ALL)
        assert row.kind == KIND_MEAN and row.n == 4
        assert row.estimate == pytest.approx(0.5)
        assert row.ci_low == pytest.approx(0.5 - 1.96 * (0.0666667**0.5) / 2, abs=1e-3)
        assert row.ci_high == pytest.approx(0.5 + 1.96 * (0.0666667**0.5) / 2, abs=1e-3)

    def test_mean_interval_is_clipped_and_single_value_is_uninformative(self):
        agg = OnlineAggregator(3600.0, clock=FakeClock(10_000.0))
        agg.add(result_at(1, observed_at=1.0, scores=[MetricScore("tone", 0.9)]))
        row = next(r for r in agg.report() if r.dimension == DIM_ALL)
        assert (row.ci_low, row.ci_high) == (0.0, 1.0)
        for i in range(2, 6):
            agg.add(result_at(i, observed_at=1.0, scores=[MetricScore("tone", 1.0 if i % 2 else 0.0)]))
        row = next(r for r in agg.report() if r.dimension == DIM_ALL)
        assert 0.0 <= row.ci_low <= row.ci_high <= 1.0

    def test_windows_by_observation_time(self):
        agg = OnlineAggregator(3600.0, clock=FakeClock(100_000.0))
        agg.add(result_at(1, observed_at=100.0, scores=[passed_score(True)]))
        late = result_at(2, observed_at=3599.0, scores=[passed_score(False)])
        agg.add(late)  # evaluated_at = 3629: оценка пришла уже в следующем окне, но запрос — из первого
        agg.add(result_at(3, observed_at=3700.0, scores=[passed_score(True)]))
        rows = [r for r in agg.report() if r.dimension == DIM_ALL]
        assert [(r.window_start, r.n) for r in rows] == [(0.0, 2), (3600.0, 1)]
        assert rows[0].estimate == pytest.approx(0.5)

    def test_slice_rows_and_order(self):
        agg = OnlineAggregator(3600.0, clock=FakeClock(10_000.0))
        agg.add(result_at(1, observed_at=1.0, intent="new_product", risk="high", scores=[passed_score(False)]))
        agg.add(result_at(2, observed_at=1.0, intent="refund", risk="high", scores=[passed_score(True)]))
        rows = agg.report()
        keys = [(r.dimension, r.value) for r in rows]
        assert keys[0] == (DIM_ALL, DIM_ALL)
        assert set(keys) == {
            (DIM_ALL, DIM_ALL),
            ("intent", "new_product"),
            ("intent", "refund"),
            ("risk", "high"),
        }
        new = next(r for r in rows if r.value == "new_product")
        assert new.estimate == 0.0 and new.n == 1
        high = next(r for r in rows if r.value == "high")
        assert high.n == 2 and high.estimate == pytest.approx(0.5)

    def test_missing_slice_goes_to_unknown(self):
        agg = OnlineAggregator(3600.0, clock=FakeClock(10_000.0), dimensions=("intent", "channel"))
        agg.add(result_at(1, observed_at=1.0, scores=[passed_score(True)]))
        assert ("channel", "unknown") in {(r.dimension, r.value) for r in agg.report()}

    def test_complete_flag_uses_injected_clock_and_grace(self):
        clock = FakeClock(3600.0)
        agg = OnlineAggregator(3600.0, clock=clock, grace_s=600.0)
        agg.add(result_at(1, observed_at=10.0, scores=[passed_score(True)]))
        assert not agg.report()[0].complete
        assert agg.report(only_complete=True) == []
        clock.advance(600.0)
        assert agg.report()[0].complete
        assert len(agg.report(only_complete=True)) == len(agg.report())

    def test_budget_used(self):
        agg = OnlineAggregator(3600.0, clock=FakeClock(10_000.0), budget_share=0.05)
        for i in range(2):
            agg.add(result_at(i, observed_at=1.0, cost=0.5, scores=[passed_score(True)]))
        for i in range(100):
            agg.add_traffic(record(i, created_at=10.0, cost=1.0))
        row = agg.report()[0]
        assert row.spent_rub == pytest.approx(1.0)
        assert row.budget_used == pytest.approx(1.0 / (0.05 * 100.0))

    def test_budget_used_unknown_without_traffic(self):
        agg = OnlineAggregator(3600.0, clock=FakeClock(10_000.0), budget_share=0.05)
        agg.add(result_at(1, observed_at=1.0, scores=[passed_score(True)]))
        assert agg.report()[0].budget_used is None
        agg2 = OnlineAggregator(3600.0, clock=FakeClock(10_000.0))
        agg2.add_traffic(record(1, created_at=1.0, cost=5.0))
        agg2.add(result_at(1, observed_at=1.0, scores=[passed_score(True)]))
        assert agg2.report()[0].budget_used is None

    def test_failed_results_counted_and_metric_n_can_be_smaller(self):
        agg = OnlineAggregator(3600.0, clock=FakeClock(10_000.0))
        agg.add(result_at(1, observed_at=1.0, scores=[passed_score(True)]))
        agg.add(result_at(2, observed_at=1.0, scores=[], errors=["scorer faithfulness: timeout"]))
        row = next(r for r in agg.report() if r.dimension == DIM_ALL)
        assert row.n == 1 and row.n_results == 2 and row.n_failed == 1
        assert not row.reliable(30) and row.reliable(1)

    def test_multiple_metrics_sorted_by_name(self):
        agg = OnlineAggregator(3600.0, clock=FakeClock(10_000.0))
        agg.add(result_at(1, observed_at=1.0, scores=[MetricScore("tone", 0.9), passed_score(True)]))
        names = [r.metric for r in agg.report() if r.dimension == DIM_ALL]
        assert names == ["faithfulness", "tone"]

    def test_to_dict_is_json_serialisable(self):
        agg = OnlineAggregator(3600.0, clock=FakeClock(10_000.0), budget_share=0.1)
        agg.add(result_at(1, observed_at=1.0, scores=[passed_score(True)]))
        data = agg.report()[0].to_dict()
        assert set(data) == {
            "window", "slice", "metric", "kind", "n", "estimate", "ci",
            "n_results", "n_failed", "spent_rub", "budget_used", "complete",
        }
        json.dumps(data)

    def test_validation(self):
        with pytest.raises(ValueError):
            OnlineAggregator(0, clock=FakeClock())
        with pytest.raises(ValueError):
            OnlineAggregator(60, clock=FakeClock(), grace_s=-1)

    def test_empty_report(self):
        assert OnlineAggregator(60.0, clock=FakeClock()).report() == []


@pytest.mark.unit
class TestProblems:
    def test_failed_metric_and_user_negative_are_found(self):
        results = [
            result_at(1, scores=[passed_score(True)]),
            result_at(2, scores=[passed_score(False)]),
            result_at(3, scores=[passed_score(True)]),
        ]
        findings = find_problem_results(results, negative_trace_ids={"trace-000003"})
        assert [f.result.trace_id for f in findings] == ["trace-000002", "trace-000003"]
        assert findings[0].failed_metrics == ("faithfulness",)
        assert findings[1].user_negative and findings[1].failed_metrics == ()

    def test_threshold_applies_only_to_scores_without_verdict(self):
        results = [
            result_at(1, scores=[MetricScore("tone", 0.3)]),
            result_at(2, scores=[MetricScore("tone", 0.9)]),
            result_at(3, scores=[MetricScore("faithfulness", 0.1, passed=True)]),
        ]
        findings = find_problem_results(results, thresholds={"tone": 0.5, "faithfulness": 0.5})
        assert [f.result.trace_id for f in findings] == ["trace-000001"]

    def test_sorted_by_severity(self):
        results = [
            result_at(1, observed_at=1.0, scores=[passed_score(False)]),
            result_at(2, observed_at=2.0, scores=[passed_score(False), passed_score(False, "groundedness")]),
            result_at(3, observed_at=3.0, scores=[passed_score(False)]),
        ]
        findings = find_problem_results(results, negative_trace_ids=["trace-000003"])
        assert [f.result.trace_id for f in findings] == ["trace-000002", "trace-000003", "trace-000001"]
        assert [f.severity for f in findings] == [2, 2, 1]

    def test_errors_alone_are_not_quality_problems(self):
        assert find_problem_results([result_at(1, errors=["scorer x: timeout"])]) == []


def _finding_pair(i, *, intent="refund", query=None, answer="ответ", user_negative=False, failed=("faithfulness",)):
    results = [
        result_at(i, intent=intent, query=query, answer=answer, scores=[passed_score(False)] if failed else [])
    ]
    return find_problem_results(results, negative_trace_ids=[results[0].trace_id] if user_negative else ())


@pytest.mark.unit
class TestExport:
    def test_candidate_is_sanitized_and_traceable(self):
        findings = find_problem_results(
            [
                result_at(
                    1,
                    intent="new_product",
                    query="Верните деньги, мой телефон +7 999 123-45-67 и почта ivan@mail.ru",
                    answer="Позвоним на +7 999 123-45-67",
                    scores=[passed_score(False)],
                )
            ],
            negative_trace_ids=["trace-000001"],
        )
        batch = export_candidates(findings, sanitizer=FakeSanitizer())
        [case] = batch.candidates
        assert isinstance(case, EvalCase)
        assert "+7 999" not in case.input and "ivan@" not in case.input
        assert "[PHONE]" in case.input and "[EMAIL]" in case.input
        assert case.metadata["known_bad_answer"] == "Позвоним на [PHONE]"
        assert case.metadata["pii_redacted"] == {"email": 1, "phone": 2}
        assert case.metadata["trace_id"] == "trace-000001"
        assert case.metadata["source"] == "online" and case.metadata["needs_reference"] is True
        assert case.metadata["failed_metrics"] == ["faithfulness"]
        assert case.metadata["user_negative"] is True
        assert case.reference_answer == ""
        assert case.slices["intent"] == "new_product"
        assert set(case.tags) == {"online", "candidate", "failed:faithfulness", "user_negative"}
        assert re.fullmatch(r"online-[0-9a-f]{12}", case.case_id)
        json.dumps(case.to_dict())

    def test_case_id_is_stable_per_trace(self):
        a = export_candidates(_finding_pair(1), sanitizer=FakeSanitizer()).candidates[0]
        b = export_candidates(_finding_pair(1, query="другой текст"), sanitizer=FakeSanitizer()).candidates[0]
        c = export_candidates(_finding_pair(2), sanitizer=FakeSanitizer()).candidates[0]
        assert a.case_id == b.case_id != c.case_id

    def test_sanitizer_failure_fails_closed(self):
        findings = _finding_pair(1, query="секретный номер 8-800-555-35-35")
        batch = export_candidates(findings, sanitizer=BrokenSanitizer())
        assert batch.candidates == () and batch.skipped_sanitizer == 1

    def test_empty_after_sanitizing_is_skipped(self):
        class Eraser:
            def sanitize(self, text, mode="mask"):
                return "   ", []

        batch = export_candidates(_finding_pair(1), sanitizer=Eraser())
        assert batch.candidates == () and batch.skipped_sanitizer == 1

    def test_duplicates_against_dataset_and_within_batch(self):
        existing = [EvalCase(case_id="g1", input="  Как  ВЕРНУТЬ деньги за заказ? ")]
        findings = (
            _finding_pair(1, query="как вернуть деньги за заказ?")
            + _finding_pair(2, query="Где мой заказ?")
            + _finding_pair(3, query="где  мой заказ?")
        )
        batch = export_candidates(findings, sanitizer=FakeSanitizer(), existing_cases=existing)
        assert [c.input for c in batch.candidates] == ["Где мой заказ?"]
        assert batch.skipped_duplicate == 2

    def test_duplicates_are_compared_after_sanitizing(self):
        findings = _finding_pair(1, query="Мой номер +7 999 123-45-67") + _finding_pair(
            2, query="Мой номер +7 911 222-33-44"
        )
        batch = export_candidates(findings, sanitizer=FakeSanitizer())
        assert len(batch.candidates) == 1 and batch.skipped_duplicate == 1

    def test_per_slice_cap(self):
        findings = (
            _finding_pair(1, intent="new_product", query="q1")
            + _finding_pair(2, intent="new_product", query="q2")
            + _finding_pair(3, intent="new_product", query="q3")
            + _finding_pair(4, intent="refund", query="q4")
        )
        batch = export_candidates(findings, sanitizer=FakeSanitizer(), max_per_slice=2)
        assert [c.input for c in batch.candidates] == ["q1", "q2", "q4"]
        assert batch.skipped_slice_cap == 1

    def test_limit_keeps_most_severe_first(self):
        results = [
            result_at(1, observed_at=1.0, query="легкий", scores=[passed_score(False)]),
            result_at(2, observed_at=2.0, query="тяжелый", scores=[passed_score(False), passed_score(False, "g")]),
        ]
        findings = find_problem_results(results)
        batch = export_candidates(findings, sanitizer=FakeSanitizer(), limit=1)
        assert [c.input for c in batch.candidates] == ["тяжелый"]

    def test_no_findings_no_candidates(self):
        batch = export_candidates([], sanitizer=FakeSanitizer())
        assert batch.candidates == () and batch.skipped_duplicate == 0


@pytest.mark.unit
class TestEndToEnd:
    def test_new_intent_regression_is_visible_in_window_and_exported(self):
        clock = FakeClock(0.0)
        known = {("intent", "refund")}
        policy = SamplingPolicy(base_rate=0.05, new_slice_rate=0.5)
        sampler = make_sampler(clock, policy=policy, known=known, estimate=0.01)
        sink = InMemoryResultSink()
        evaluator = OnlineEvaluator([faithfulness], sink, clock=clock, concurrency=2, eval_cost_rub=0.01)
        aggregator = OnlineAggregator(3600.0, clock=clock, budget_share=1.0)
        records = []
        for i in range(600):
            new = i % 5 == 0
            bad = new and i % 2 == 0
            records.append(
                record(
                    i,
                    intent="new_product" if new else "refund",
                    created_at=float(i),
                    answer="выдумка про тариф" if bad else "ответ по регламенту",
                    query=f"вопрос {i} про {'новый продукт' if new else 'возврат'}",
                )
            )

        async def main():
            await evaluator.start()
            for rec in records:
                aggregator.add_traffic(rec)
                evaluator.submit(rec, sampler.consider(rec))
            await evaluator.stop()

        asyncio.run(main())
        for result in sink.results:
            aggregator.add(result)
        clock.advance(7200.0)
        rows = aggregator.report(only_complete=True)
        new_row = next(r for r in rows if (r.dimension, r.value) == ("intent", "new_product"))
        refund_row = next(r for r in rows if (r.dimension, r.value) == ("intent", "refund"))
        assert new_row.n > refund_row.n * 0.5  # повышенная доля семплирования для нового среза
        assert new_row.estimate < 0.8 < refund_row.estimate
        batch = export_candidates(
            find_problem_results(sink.results), sanitizer=FakeSanitizer(), max_per_slice=5
        )
        assert 0 < len(batch.candidates) <= 5
        assert all(c.slices["intent"] == "new_product" for c in batch.candidates)
