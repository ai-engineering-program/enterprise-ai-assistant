import dataclasses

import pytest

from app.structured.reliability_math import (
    PipelineReport,
    StepSpec,
    analyze_pipeline,
    expected_attempts,
    expected_failures,
    pipeline_reliability,
    required_step_reliability,
    step_reliability_with_retries,
)


def five_steps(reliability: float = 0.98, cost: float = 2.0) -> list[StepSpec]:
    return [StepSpec(f"step_{i}", reliability, cost) for i in range(1, 6)]


@pytest.mark.unit
class TestPipelineReliability:
    def test_five_steps_of_98_percent(self):
        assert pipeline_reliability([0.98] * 5) == pytest.approx(0.9039207968, abs=1e-9)

    def test_single_step_is_itself(self):
        assert pipeline_reliability([0.93]) == pytest.approx(0.93)

    def test_different_steps_multiply(self):
        assert pipeline_reliability([0.99, 0.95, 0.9]) == pytest.approx(0.84645)

    def test_perfect_steps(self):
        assert pipeline_reliability([1.0, 1.0]) == 1.0

    def test_zero_step_kills_chain(self):
        assert pipeline_reliability([0.99, 0.0, 0.99]) == 0.0

    def test_empty_raises(self):
        with pytest.raises(ValueError):
            pipeline_reliability([])

    @pytest.mark.parametrize("bad", [-0.01, 1.01])
    def test_out_of_range_raises(self, bad):
        with pytest.raises(ValueError):
            pipeline_reliability([0.98, bad])

    def test_more_steps_never_improves(self):
        assert pipeline_reliability([0.98] * 6) < pipeline_reliability([0.98] * 5)


@pytest.mark.unit
class TestExpectedFailures:
    def test_story_numbers(self):
        r = pipeline_reliability([0.98] * 5)
        assert expected_failures(r, 100_000) == pytest.approx(9607.92, abs=0.01)

    def test_not_rounded(self):
        assert expected_failures(0.9, 7) == pytest.approx(0.7)

    def test_zero_volume(self):
        assert expected_failures(0.9, 0) == 0.0

    def test_perfect_reliability(self):
        assert expected_failures(1.0, 100_000) == 0.0

    @pytest.mark.parametrize("reliability, volume", [(1.1, 10), (-0.1, 10), (0.9, -1)])
    def test_invalid_raises(self, reliability, volume):
        with pytest.raises(ValueError):
            expected_failures(reliability, volume)


@pytest.mark.unit
class TestRequiredStepReliability:
    @pytest.mark.parametrize(
        "target, steps, expected",
        [
            (0.99, 5, 0.9979919516614258),
            (0.95, 5, 0.9897937816869885),
            (0.999, 8, 0.9998749452782957),
            (0.95, 3, 0.9830475724915585),
        ],
    )
    def test_equal_steps(self, target, steps, expected):
        assert required_step_reliability(target, steps) == pytest.approx(expected, abs=1e-9)

    def test_round_trip(self):
        r = required_step_reliability(0.97, 6)
        assert pipeline_reliability([r] * 6) == pytest.approx(0.97)

    def test_single_step_equals_target(self):
        assert required_step_reliability(0.9, 1) == pytest.approx(0.9)

    def test_with_fixed_steps(self):
        # два шага по 0.99 уже есть; на три оставшихся нужно (0.95 / 0.9801) ** (1/3)
        got = required_step_reliability(0.95, 3, fixed_reliabilities=[0.99, 0.99])
        assert got == pytest.approx((0.95 / 0.9801) ** (1 / 3))
        assert pipeline_reliability([0.99, 0.99, got, got, got]) == pytest.approx(0.95)

    def test_unreachable_target_raises(self):
        with pytest.raises(ValueError):
            required_step_reliability(0.95, 2, fixed_reliabilities=[0.9])

    def test_zero_fixed_raises(self):
        with pytest.raises(ValueError):
            required_step_reliability(0.5, 2, fixed_reliabilities=[0.0])

    @pytest.mark.parametrize("target, steps", [(0.0, 3), (1.01, 3), (-0.5, 3), (0.9, 0)])
    def test_invalid_raises(self, target, steps):
        with pytest.raises(ValueError):
            required_step_reliability(target, steps)

    def test_target_one_requires_perfect_steps(self):
        assert required_step_reliability(1.0, 4) == pytest.approx(1.0)


@pytest.mark.unit
class TestRetries:
    def test_single_attempt_is_p(self):
        assert step_reliability_with_retries(0.98, 1) == pytest.approx(0.98)

    def test_independent_retry(self):
        assert step_reliability_with_retries(0.98, 2) == pytest.approx(0.9996)

    def test_three_independent_attempts(self):
        assert step_reliability_with_retries(0.98, 3) == pytest.approx(0.999992)

    def test_correlated_retry(self):
        # повтор на «трудном» документе удаётся лишь в половине случаев
        assert step_reliability_with_retries(0.98, 2, retry_p=0.5) == pytest.approx(0.99)
        assert step_reliability_with_retries(0.98, 3, retry_p=0.5) == pytest.approx(0.995)

    def test_hopeless_retry_changes_nothing(self):
        # детерминированная модель: на сбойном входе повтор даёт тот же сбой
        assert step_reliability_with_retries(0.98, 5, retry_p=0.0) == pytest.approx(0.98)

    def test_expected_attempts_single(self):
        assert expected_attempts(0.98, 1) == pytest.approx(1.0)

    def test_expected_attempts_two(self):
        assert expected_attempts(0.98, 2) == pytest.approx(1.02)

    def test_expected_attempts_three_correlated(self):
        assert expected_attempts(0.98, 3, retry_p=0.5) == pytest.approx(1.03)

    def test_expected_attempts_hopeless_retry(self):
        # retry_p == 0: все попытки после первого сбоя будут использованы
        assert expected_attempts(0.98, 3, retry_p=0.0) == pytest.approx(1.04)

    def test_perfect_step_needs_one_attempt(self):
        assert expected_attempts(1.0, 4) == pytest.approx(1.0)

    @pytest.mark.parametrize("p, attempts, retry_p", [(1.2, 2, None), (0.9, 0, None), (0.9, 2, 1.5)])
    def test_invalid_raises(self, p, attempts, retry_p):
        with pytest.raises(ValueError):
            step_reliability_with_retries(p, attempts, retry_p)
        with pytest.raises(ValueError):
            expected_attempts(p, attempts, retry_p)


@pytest.mark.unit
class TestAnalyzePipeline:
    def test_story_without_retries(self):
        report = analyze_pipeline(five_steps(), daily_volume=100_000, manual_review_cost_rub=60.0)
        assert isinstance(report, PipelineReport)
        assert report.end_to_end_reliability == pytest.approx(0.9039207968, abs=1e-9)
        assert report.expected_failures == pytest.approx(9607.92, abs=0.01)
        assert report.manual_review_cost_rub == pytest.approx(576_475.2, abs=0.5)
        # шаг запускается только если предыдущие успешны: 2 * (1 + 0.98 + ... + 0.98^4) * 100 000
        assert report.llm_cost_rub == pytest.approx(960_792.03, abs=0.5)
        assert report.total_cost_rub == pytest.approx(report.llm_cost_rub + report.manual_review_cost_rub)

    def test_with_independent_retry(self):
        report = analyze_pipeline(
            five_steps(), daily_volume=100_000, manual_review_cost_rub=60.0, max_attempts=2
        )
        assert report.end_to_end_reliability == pytest.approx(0.9980015993601282, abs=1e-9)
        assert report.expected_failures == pytest.approx(199.84, abs=0.01)
        assert report.manual_review_cost_rub == pytest.approx(11_990.4, abs=0.5)
        assert report.llm_cost_rub == pytest.approx(1_019_184.33, abs=1.0)

    def test_with_correlated_retry(self):
        report = analyze_pipeline(
            five_steps(),
            daily_volume=100_000,
            manual_review_cost_rub=60.0,
            max_attempts=2,
            retry_p=0.5,
        )
        assert report.end_to_end_reliability == pytest.approx(0.99 ** 5, abs=1e-9)
        assert report.expected_failures == pytest.approx(4900.995, abs=0.01)
        assert report.manual_review_cost_rub == pytest.approx(294_059.7, abs=0.5)
        assert report.llm_cost_rub == pytest.approx(999_802.98, abs=1.0)

    def test_retries_are_cheaper_than_manual_review(self):
        base = analyze_pipeline(five_steps(), 100_000, 60.0)
        retry = analyze_pipeline(five_steps(), 100_000, 60.0, max_attempts=2)
        assert retry.total_cost_rub < base.total_cost_rub

    def test_different_step_costs(self):
        steps = [StepSpec("a", 0.9, 1.0), StepSpec("b", 0.8, 10.0)]
        report = analyze_pipeline(steps, daily_volume=1000, manual_review_cost_rub=100.0)
        # (1 * 1 + 0.9 * 10) * 1000
        assert report.llm_cost_rub == pytest.approx(10_000.0)
        assert report.end_to_end_reliability == pytest.approx(0.72)
        assert report.expected_failures == pytest.approx(280.0)
        assert report.manual_review_cost_rub == pytest.approx(28_000.0)

    def test_zero_volume(self):
        report = analyze_pipeline(five_steps(), 0, 60.0)
        assert report.expected_failures == 0.0
        assert report.total_cost_rub == 0.0

    def test_empty_steps_raises(self):
        with pytest.raises(ValueError):
            analyze_pipeline([], 100, 60.0)

    @pytest.mark.parametrize("volume, manual", [(-1, 60.0), (100, -1.0)])
    def test_invalid_numbers_raise(self, volume, manual):
        with pytest.raises(ValueError):
            analyze_pipeline(five_steps(), volume, manual)

    def test_does_not_mutate_steps(self):
        steps = five_steps()
        before = list(steps)
        analyze_pipeline(steps, 100, 60.0, max_attempts=2)
        assert steps == before


@pytest.mark.unit
class TestStepSpec:
    def test_is_frozen(self):
        spec = StepSpec("extract", 0.98, 2.0)
        with pytest.raises(dataclasses.FrozenInstanceError):
            spec.reliability = 0.5  # type: ignore[misc]

    @pytest.mark.parametrize("reliability, cost", [(1.1, 1.0), (-0.1, 1.0), (0.9, -1.0)])
    def test_invalid_raises(self, reliability, cost):
        with pytest.raises(ValueError):
            StepSpec("x", reliability, cost)
