import math
from dataclasses import dataclass

import pytest

from app.agents.reliability import (
    AgentRunModel,
    RunRecord,
    SelfCheck,
    StepModel,
    StepOutcome,
    cost_per_success,
    estimate_agent,
    estimate_chain,
    percentile_steps,
    required_agent_step_reliability,
    run_from_ledger,
    sample_runs,
    step_expected_cost_rub,
    step_outcome,
    summarize_runs,
)
from app.economics.token_ledger import STAGE_GENERATION, TokenEntry, TokenLedger
from app.structured.reliability_math import StepSpec, analyze_pipeline


@dataclass
class FakeTrajectory:
    """Любой объект с steps / cost_rub / success подходит под RunLike."""

    steps: int
    cost_rub: float
    success: bool


def agent(p=0.95, finish=0.1, max_steps=30, growth=0.0, cost=1.0, attempts=1, check=None) -> AgentRunModel:
    step = StepModel("act", p, cost, attempts=attempts, check=check)
    return AgentRunModel(step, finish_probability=finish, max_steps=max_steps, context_growth_rub=growth)


@pytest.mark.unit
class TestValidation:
    def test_step_model_rejects_bad_values(self):
        with pytest.raises(ValueError):
            StepModel("s", 1.2, 1.0)
        with pytest.raises(ValueError):
            StepModel("s", 0.9, -1.0)
        with pytest.raises(ValueError):
            StepModel("s", 0.9, 1.0, attempts=0)
        with pytest.raises(ValueError):
            StepModel("s", 0.9, 1.0, retry_reliability=-0.1)

    def test_self_check_rejects_bad_values(self):
        with pytest.raises(ValueError):
            SelfCheck(detect_rate=1.5)
        with pytest.raises(ValueError):
            SelfCheck(detect_rate=0.5, false_alarm_rate=-0.1)
        with pytest.raises(ValueError):
            SelfCheck(detect_rate=0.5, cost_rub=-1)

    def test_agent_model_rejects_bad_values(self):
        step = StepModel("s", 0.9, 1.0)
        with pytest.raises(ValueError):
            AgentRunModel(step, finish_probability=0.0, max_steps=5)
        with pytest.raises(ValueError):
            AgentRunModel(step, finish_probability=0.5, max_steps=0)
        with pytest.raises(ValueError):
            AgentRunModel(step, finish_probability=0.5, max_steps=5, context_growth_rub=-1)

    def test_run_record_rejects_bad_values(self):
        with pytest.raises(ValueError):
            RunRecord(steps=0, cost_rub=1.0, success=True)
        with pytest.raises(ValueError):
            RunRecord(steps=1, cost_rub=-1.0, success=True)

    def test_to_spec_wraps_reliability_math_type(self):
        spec = StepModel("classify", 0.97, 1.5).to_spec()
        assert isinstance(spec, StepSpec)
        assert (spec.name, spec.reliability, spec.attempt_cost_rub) == ("classify", 0.97, 1.5)


@pytest.mark.unit
class TestStepOutcome:
    def test_without_check_matches_course6_formulas(self):
        o = step_outcome(StepModel("s", 0.9, 1.0, attempts=2))
        assert o.valid == pytest.approx(0.99)
        assert o.undetected == 0.0
        assert o.exhausted == pytest.approx(0.01)
        assert o.expected_attempts == pytest.approx(1.1)
        assert o.accepted == pytest.approx(0.99)

    def test_retry_reliability_is_used_for_second_attempt(self):
        o = step_outcome(StepModel("s", 0.9, 1.0, attempts=2, retry_reliability=0.5))
        assert o.valid == pytest.approx(0.95)
        assert o.expected_attempts == pytest.approx(1.1)

    def test_self_check_single_attempt(self):
        o = step_outcome(StepModel("s", 0.9, 2.0, check=SelfCheck(0.8, 0.1, 0.5)))
        assert o.valid == pytest.approx(0.81)
        assert o.undetected == pytest.approx(0.02)
        assert o.exhausted == pytest.approx(0.17)
        assert o.expected_attempts == pytest.approx(1.0)

    def test_self_check_with_retry(self):
        o = step_outcome(StepModel("s", 0.9, 2.0, attempts=2, check=SelfCheck(0.8, 0.1, 0.5)))
        assert o.valid == pytest.approx(0.9477)
        assert o.undetected == pytest.approx(0.0234)
        assert o.exhausted == pytest.approx(0.0289)
        assert o.expected_attempts == pytest.approx(1.17)

    def test_outcome_probabilities_sum_to_one(self):
        step = StepModel("s", 0.7, 1.0, attempts=3, retry_reliability=0.6, check=SelfCheck(0.6, 0.2, 0.1))
        o = step_outcome(step)
        assert o.valid + o.undetected + o.exhausted == pytest.approx(1.0)

    def test_perfect_check_equals_no_check(self):
        plain = step_outcome(StepModel("s", 0.8, 1.0, attempts=3, retry_reliability=0.5))
        checked = step_outcome(StepModel("s", 0.8, 1.0, attempts=3, retry_reliability=0.5, check=SelfCheck(1.0, 0.0, 0.0)))
        assert checked.valid == pytest.approx(plain.valid)
        assert checked.undetected == pytest.approx(0.0)
        assert checked.expected_attempts == pytest.approx(plain.expected_attempts)

    def test_expected_cost_counts_check_and_extra(self):
        step = StepModel("s", 0.9, 2.0, attempts=2, check=SelfCheck(0.8, 0.1, 0.5))
        assert step_expected_cost_rub(step) == pytest.approx(1.17 * 2.5)
        assert step_expected_cost_rub(step, extra_attempt_cost_rub=1.0) == pytest.approx(1.17 * 3.5)

    def test_negative_extra_cost_rejected(self):
        with pytest.raises(ValueError):
            step_expected_cost_rub(StepModel("s", 0.9, 1.0), extra_attempt_cost_rub=-0.1)


@pytest.mark.unit
class TestEstimateChain:
    def test_five_steps_match_course6_numbers(self):
        est = estimate_chain([StepModel(f"s{i}", 0.98, 2.0) for i in range(5)])
        assert est.success_probability == pytest.approx(0.9039207968, abs=1e-9)
        assert est.expected_cost_rub == pytest.approx(9.60792032, abs=1e-6)
        assert est.expected_llm_calls == pytest.approx(4.80396016, abs=1e-6)
        assert len(est.outcomes) == 5

    def test_agrees_with_analyze_pipeline_with_retries(self):
        steps = [StepModel("a", 0.9, 1.0, attempts=3), StepModel("b", 0.8, 4.0, attempts=3)]
        est = estimate_chain(steps)
        report = analyze_pipeline([s.to_spec() for s in steps], daily_volume=1, manual_review_cost_rub=0.0, max_attempts=3)
        assert est.success_probability == pytest.approx(report.end_to_end_reliability)
        assert est.expected_cost_rub == pytest.approx(report.llm_cost_rub)

    def test_twelve_steps_of_95_percent(self):
        est = estimate_chain([StepModel(f"s{i}", 0.95, 1.0) for i in range(12)])
        assert est.success_probability == pytest.approx(0.5404, abs=1e-4)
        assert est.expected_cost_rub == pytest.approx(9.1928, abs=1e-3)
        assert est.cost_per_success_rub == pytest.approx(17.012, abs=1e-2)

    def test_failed_runs_are_paid_for(self):
        est = estimate_chain([StepModel("a", 0.5, 1.0), StepModel("b", 0.5, 1.0)])
        assert est.expected_cost_rub == pytest.approx(1.5)  # второй шаг запускается только в половине прогонов
        assert est.cost_per_success_rub == pytest.approx(1.5 / 0.25)

    def test_undetected_error_does_not_stop_the_chain_but_kills_success(self):
        weak = StepModel("a", 0.5, 1.0, check=SelfCheck(detect_rate=0.0))
        est = estimate_chain([weak, StepModel("b", 1.0, 1.0)])
        assert est.success_probability == pytest.approx(0.5)
        assert est.expected_cost_rub == pytest.approx(2.0)  # шаг b запускается всегда: брак не замечен

    def test_self_check_with_retry_raises_success_and_cost(self):
        no_check = [StepModel(f"s{i}", 0.9, 1.0) for i in range(4)]
        checked = [StepModel(f"s{i}", 0.9, 1.0, attempts=2, check=SelfCheck(0.9, 0.0, 0.3)) for i in range(4)]
        assert estimate_chain(no_check).success_probability == pytest.approx(0.6561)
        assert estimate_chain(checked).success_probability == pytest.approx(0.981 ** 4)
        assert estimate_chain(checked).expected_cost_rub > estimate_chain(no_check).expected_cost_rub

    def test_imperfect_check_is_worse_than_deterministic_validator(self):
        validator = [StepModel(f"s{i}", 0.9, 1.0, attempts=2) for i in range(4)]
        llm_check = [StepModel(f"s{i}", 0.9, 1.0, attempts=2, check=SelfCheck(0.9, 0.0, 0.3)) for i in range(4)]
        assert estimate_chain(llm_check).success_probability < estimate_chain(validator).success_probability

    def test_zero_success_gives_infinite_cost_per_success(self):
        est = estimate_chain([StepModel("a", 0.0, 1.0)])
        assert est.success_probability == 0.0
        assert math.isinf(est.cost_per_success_rub)

    def test_empty_chain_rejected(self):
        with pytest.raises(ValueError):
            estimate_chain([])


@pytest.mark.unit
class TestEstimateAgent:
    def test_single_iteration_agent_is_one_step(self):
        est = estimate_agent(agent(p=0.9, finish=1.0, max_steps=1, cost=2.0))
        assert est.success_probability == pytest.approx(0.9)
        assert est.expected_steps == pytest.approx(1.0)
        assert est.expected_cost_rub == pytest.approx(2.0)
        assert est.steps_pmf == pytest.approx((1.0,))
        assert est.limit_hit_probability == pytest.approx(0.0)

    def test_hand_computed_two_iterations_with_context_growth(self):
        est = estimate_agent(agent(p=0.9, finish=0.5, max_steps=2, growth=1.0, cost=1.0))
        assert est.success_probability == pytest.approx(0.6525)
        assert est.expected_steps == pytest.approx(1.45)
        assert est.expected_cost_rub == pytest.approx(1.9)
        assert est.limit_hit_probability == pytest.approx(0.2025)
        assert est.steps_pmf == pytest.approx((0.55, 0.45))
        assert est.percentile_steps(50) == 1
        assert est.percentile_steps(95) == 2

    def test_pmf_sums_to_one_and_outcomes_balance(self):
        est = estimate_agent(agent(p=0.9, finish=0.2, max_steps=12, attempts=2, check=SelfCheck(0.7, 0.05, 0.1)))
        assert sum(est.steps_pmf) == pytest.approx(1.0)
        assert len(est.steps_pmf) == 12
        assert 0.0 < est.success_probability < 1.0
        assert est.success_probability + est.limit_hit_probability < 1.0

    def test_long_tail_of_steps(self):
        est = estimate_agent(agent(p=0.95, finish=0.1, max_steps=30))
        assert est.success_probability == pytest.approx(0.6492, abs=1e-3)
        assert est.expected_steps == pytest.approx(6.8338, abs=1e-3)
        assert est.percentile_steps(50) == 5
        assert est.percentile_steps(95) == 20
        assert est.percentile_steps(95) > 2.5 * est.expected_steps

    def test_context_growth_makes_cost_superlinear(self):
        flat = estimate_agent(agent(growth=0.0))
        growing = estimate_agent(agent(growth=0.1))
        assert growing.expected_cost_rub == pytest.approx(10.675, abs=1e-2)
        assert growing.expected_steps == pytest.approx(flat.expected_steps)
        assert growing.cost_per_success_rub == pytest.approx(16.443, abs=1e-2)

    def test_step_limit_trades_success_for_cost(self):
        short = estimate_agent(agent(finish=0.1, max_steps=5))
        long_ = estimate_agent(agent(finish=0.1, max_steps=30))
        assert short.limit_hit_probability > long_.limit_hit_probability
        assert short.expected_cost_rub < long_.expected_cost_rub
        assert short.success_probability < long_.success_probability

    def test_percentile_validates_q(self):
        est = estimate_agent(agent())
        with pytest.raises(ValueError):
            est.percentile_steps(0)
        with pytest.raises(ValueError):
            est.percentile_steps(101)

    def test_zero_reliability_agent_never_succeeds(self):
        est = estimate_agent(agent(p=0.0))
        assert est.success_probability == 0.0
        assert math.isinf(est.cost_per_success_rub)
        assert est.percentile_steps(95) == 1


@pytest.mark.unit
class TestSampleRuns:
    def test_deterministic_degenerate_case(self):
        runs = sample_runs(agent(p=1.0, finish=1.0, max_steps=3, cost=2.0), count=5)
        assert all(r == RunRecord(1, 2.0, True) for r in runs)

    def test_failing_step_stops_run_and_costs_all_attempts(self):
        runs = sample_runs(agent(p=0.0, finish=0.5, max_steps=5, cost=1.0, attempts=3), count=4)
        assert all(r.steps == 1 and r.success is False and r.cost_rub == pytest.approx(3.0) for r in runs)

    def test_step_limit_marks_failure(self):
        runs = sample_runs(agent(p=1.0, finish=0.0001, max_steps=4, cost=1.0), count=3, seed=1)
        assert all(r.steps == 4 and r.success is False and r.cost_rub == pytest.approx(4.0) for r in runs)

    def test_same_seed_same_runs(self):
        model = agent(attempts=2, check=SelfCheck(0.7, 0.05, 0.1))
        assert sample_runs(model, 200, seed=7) == sample_runs(model, 200, seed=7)

    def test_count_validated(self):
        with pytest.raises(ValueError):
            sample_runs(agent(), 0)

    def test_sample_matches_analytic_estimate(self):
        model = agent(p=0.95, finish=0.2, max_steps=15, growth=0.05, attempts=2, check=SelfCheck(0.7, 0.05, 0.2))
        est = estimate_agent(model)
        summary = summarize_runs(sample_runs(model, 20000, seed=1))
        assert summary.success_rate == pytest.approx(est.success_probability, abs=0.02)
        assert summary.mean_steps == pytest.approx(est.expected_steps, abs=0.15)
        assert summary.mean_cost_rub == pytest.approx(est.expected_cost_rub, abs=0.3)
        assert abs(summary.p95_steps - est.percentile_steps(95)) <= 1


@pytest.mark.unit
class TestRunStatistics:
    def test_percentile_nearest_rank(self):
        runs = [FakeTrajectory(n, 1.0, True) for n in range(1, 21)]
        assert percentile_steps(runs, 95) == 19
        assert percentile_steps(runs, 50) == 10
        assert percentile_steps(runs, 100) == 20
        assert percentile_steps(runs[:1], 95) == 1

    def test_percentile_input_order_does_not_matter(self):
        runs = [FakeTrajectory(n, 1.0, True) for n in (9, 1, 5, 3, 7)]
        assert percentile_steps(runs, 50) == 5

    def test_percentile_rejects_bad_input(self):
        with pytest.raises(ValueError):
            percentile_steps([], 95)
        with pytest.raises(ValueError):
            percentile_steps([FakeTrajectory(1, 1.0, True)], 0)
        with pytest.raises(ValueError):
            percentile_steps([FakeTrajectory(1, 1.0, True)], 100.5)

    def test_cost_per_success_pays_for_failures(self):
        runs = [FakeTrajectory(3, 3.0, True), FakeTrajectory(10, 12.0, False), FakeTrajectory(5, 5.0, True)]
        assert cost_per_success(runs) == pytest.approx(10.0)

    def test_cost_per_success_without_successes_is_infinite(self):
        assert math.isinf(cost_per_success([FakeTrajectory(2, 1.0, False)]))

    def test_cost_per_success_rejects_empty(self):
        with pytest.raises(ValueError):
            cost_per_success([])

    def test_summary_shows_long_tail(self):
        runs = [FakeTrajectory(2, 1.0, True) for _ in range(18)]
        runs += [FakeTrajectory(4, 2.0, True), FakeTrajectory(30, 15.0, False)]
        s = summarize_runs(runs)
        assert s.runs == 20
        assert s.success_rate == pytest.approx(0.95)
        assert s.mean_steps == pytest.approx(3.5)
        assert (s.p50_steps, s.p95_steps) == (2, 4)
        assert s.tail_ratio == pytest.approx(2.0)
        assert s.mean_cost_rub == pytest.approx(35.0 / 20)
        assert s.p95_cost_rub == pytest.approx(2.0)
        assert s.cost_per_success_rub == pytest.approx(35.0 / 19)
        assert s.cost_per_step_rub == pytest.approx(0.5)

    def test_summary_rejects_empty(self):
        with pytest.raises(ValueError):
            summarize_runs([])

    def test_cost_per_step_hides_failures_that_cost_per_success_shows(self):
        s = summarize_runs(sample_runs(agent(p=0.95, finish=0.1, max_steps=30, cost=1.0), 5000, seed=3))
        assert s.cost_per_step_rub == pytest.approx(1.0)
        assert s.cost_per_success_rub > 5 * s.cost_per_step_rub


@pytest.mark.unit
class TestRunFromLedger:
    @staticmethod
    def make_ledger() -> TokenLedger:
        ledger = TokenLedger()
        for rid, cost, tin, tout in [("r1", 1.5, 100, 20), ("r1", 2.0, 150, 30), ("r2", 7.0, 400, 50)]:
            ledger.add(
                TokenEntry(
                    contract_id="agent_step@1",
                    stage=STAGE_GENERATION,
                    model="mid",
                    input_tokens=tin,
                    output_tokens=tout,
                    cost_rub=cost,
                    request_id=rid,
                )
            )
        return ledger

    def test_filters_by_request_id(self):
        run = run_from_ledger(self.make_ledger(), steps=2, success=True, request_id="r1")
        assert run == RunRecord(steps=2, cost_rub=3.5, success=True, tokens=300)

    def test_empty_request_id_sums_everything(self):
        run = run_from_ledger(self.make_ledger(), steps=5, success=False)
        assert run.cost_rub == pytest.approx(10.5)
        assert run.tokens == 750
        assert run.success is False

    def test_result_is_run_like(self):
        run = run_from_ledger(self.make_ledger(), steps=2, success=True, request_id="r2")
        assert cost_per_success([run]) == pytest.approx(7.0)


@pytest.mark.unit
class TestRequiredReliability:
    def test_rounds_steps_up(self):
        assert required_agent_step_reliability(0.9, 12.2) == pytest.approx(0.9 ** (1 / 13))

    def test_integer_steps(self):
        assert required_agent_step_reliability(0.9, 10) == pytest.approx(0.9 ** 0.1)

    def test_rejects_bad_input(self):
        with pytest.raises(ValueError):
            required_agent_step_reliability(0.9, 0.5)
        with pytest.raises(ValueError):
            required_agent_step_reliability(1.5, 5)


@pytest.mark.unit
def test_step_outcome_type():
    assert isinstance(step_outcome(StepModel("s", 0.9, 1.0)), StepOutcome)
