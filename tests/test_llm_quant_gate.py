from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

import pytest

from app.llm.quant_gate import (
    DECISION_BLOCK,
    DECISION_RELEASE,
    DECISION_RESTRICT,
    KIND_INSUFFICIENT_DATA,
    KIND_OVERALL_DROP,
    KIND_SLICE_DROP,
    OVERALL_DIM,
    OVERALL_VALUE,
    UNKNOWN_SLICE,
    CriticalSlice,
    GatePolicy,
    SliceComparison,
    compare_eval_runs,
    difference_interval,
    evaluate_gate,
    needs_fallback,
    wilson_interval,
)

# Лёгкие заглушки: модуль работает со структурой (case_id / passed / slices), поэтому тесты
# не зависят от датаклассов курса 8 (EvalRun, CaseResult, EvalCase подходят под те же Protocol).


@dataclass(frozen=True)
class FakeResult:
    case_id: str
    passed: bool


@dataclass(frozen=True)
class FakeRun:
    results: tuple[FakeResult, ...]


@dataclass(frozen=True)
class FakeCase:
    case_id: str
    slices: Mapping[str, str] = field(default_factory=dict)


def build(spec: dict[str, tuple[int, int, int]], dim: str = "task"):
    """spec: значение среза -> (n, сколько прошла база, сколько прошёл кандидат)."""
    cases, base, cand = [], [], []
    for value, (n, bp, cp) in spec.items():
        for i in range(n):
            cid = f"{value}-{i}"
            cases.append(FakeCase(cid, {dim: value}))
            base.append(FakeResult(cid, i < bp))
            cand.append(FakeResult(cid, i < cp))
    return FakeRun(tuple(base)), FakeRun(tuple(cand)), cases


def story_comparison(min_cases: int = 30):
    # Эксплуатационный сценарий урока: средняя деградация 2 п.п., на двух срезах — по 10 п.п.
    spec = {"numbers": (120, 108, 96), "long_docs": (100, 85, 75), "other": (980, 863, 861)}
    base, cand, cases = build(spec)
    return compare_eval_runs(base, cand, cases, min_cases=min_cases)


STORY_TRAFFIC = {("task", "numbers"): 0.12, ("task", "long_docs"): 0.10}


@pytest.mark.unit
class TestIntervals:
    def test_wilson_reference_values(self):
        low, high = wilson_interval(50, 100)
        assert low == pytest.approx(0.40383, abs=1e-4)
        assert high == pytest.approx(0.59617, abs=1e-4)

    def test_wilson_edges_stay_in_unit_interval(self):
        assert wilson_interval(0, 10) == (0.0, pytest.approx(0.27754, abs=1e-4))
        low, high = wilson_interval(10, 10)
        assert low == pytest.approx(0.72246, abs=1e-4) and high == 1.0

    def test_wilson_empty_slice_knows_nothing(self):
        assert wilson_interval(0, 0) == (0.0, 1.0)

    @pytest.mark.parametrize("args", [(-1, 10), (11, 10), (1, -1)])
    def test_wilson_invalid_counts(self, args):
        with pytest.raises(ValueError):
            wilson_interval(*args)

    def test_wilson_invalid_z(self):
        with pytest.raises(ValueError):
            wilson_interval(5, 10, z=0)

    def test_difference_equal_rates_is_symmetric_around_zero(self):
        low, high = difference_interval(50, 50, 100)
        assert low == pytest.approx(-0.136, abs=1e-3)
        assert high == pytest.approx(0.136, abs=1e-3)

    def test_difference_reference_value(self):
        low, high = difference_interval(108, 96, 120)
        assert low == pytest.approx(0.0091, abs=1e-3)
        assert high == pytest.approx(0.1906, abs=1e-3)

    def test_difference_sign_follows_drop(self):
        low, high = difference_interval(180, 100, 200)
        assert 0 < low < 0.4 < high
        low2, high2 = difference_interval(100, 180, 200)
        assert high2 < 0

    def test_difference_empty_and_invalid(self):
        assert difference_interval(0, 0, 0) == (-1.0, 1.0)
        with pytest.raises(ValueError):
            difference_interval(11, 5, 10)
        with pytest.raises(ValueError):
            difference_interval(5, -1, 10)
        with pytest.raises(ValueError):
            difference_interval(5, 5, 10, z=-1)


@pytest.mark.unit
class TestSliceComparison:
    def make(self, n=100, bp=90, cp=80, min_cases=30):
        return SliceComparison("task", "x", n, bp, cp, (0.8, 0.95), (0.7, 0.87), (0.0, 0.2), min_cases)

    def test_rates_and_drop(self):
        item = self.make()
        assert item.base_rate == pytest.approx(0.9)
        assert item.cand_rate == pytest.approx(0.8)
        assert item.drop == pytest.approx(0.1)
        assert item.key == ("task", "x")

    def test_empty_slice_rates_are_zero(self):
        item = self.make(n=0, bp=0, cp=0)
        assert (item.base_rate, item.cand_rate, item.drop) == (0.0, 0.0, 0.0)

    def test_reliable_by_min_cases(self):
        assert self.make(n=30).reliable
        assert not self.make(n=29).reliable


@pytest.mark.unit
class TestCompareRuns:
    def test_counts_overall_and_slices(self):
        cmp = story_comparison()
        assert (cmp.overall.dimension, cmp.overall.value) == (OVERALL_DIM, OVERALL_VALUE)
        assert cmp.overall.n == 1200
        assert (cmp.overall.base_passed, cmp.overall.cand_passed) == (1056, 1032)
        assert cmp.overall.base_rate == pytest.approx(0.88)
        assert cmp.overall.cand_rate == pytest.approx(0.86)
        numbers = cmp.get("task", "numbers")
        assert (numbers.n, numbers.base_passed, numbers.cand_passed) == (120, 108, 96)
        assert numbers.drop == pytest.approx(0.10)
        assert numbers.base_ci == pytest.approx(wilson_interval(108, 120))
        assert numbers.drop_ci == pytest.approx(difference_interval(108, 96, 120))
        assert numbers.min_cases == 30

    def test_slices_sorted_by_dimension_then_value(self):
        cmp = story_comparison()
        assert [s.key for s in cmp.slices] == [
            ("task", "long_docs"), ("task", "numbers"), ("task", "other"),
        ]

    def test_get_unknown_returns_none_and_overall_is_reachable(self):
        cmp = story_comparison()
        assert cmp.get("task", "nope") is None
        assert cmp.get(OVERALL_DIM, OVERALL_VALUE) is cmp.overall

    def test_two_dimensions_and_unknown_value(self):
        cases = [
            FakeCase("a", {"task": "x", "lang": "ru"}),
            FakeCase("b", {"task": "x"}),
            FakeCase("c", {"task": "y", "lang": "ru"}),
        ]
        base = FakeRun(tuple(FakeResult(c.case_id, True) for c in cases))
        cand = FakeRun(tuple(FakeResult(c.case_id, c.case_id != "a") for c in cases))
        cmp = compare_eval_runs(base, cand, cases)
        keys = [s.key for s in cmp.slices]
        assert keys == [("lang", "ru"), ("lang", UNKNOWN_SLICE), ("task", "x"), ("task", "y")]
        assert cmp.get("lang", "ru").n == 2
        assert cmp.get("lang", UNKNOWN_SLICE).n == 1
        assert cmp.get("task", "x").cand_passed == 1

    def test_dimensions_argument_restricts_report(self):
        cases = [FakeCase("a", {"task": "x", "lang": "ru"})]
        run = FakeRun((FakeResult("a", True),))
        cmp = compare_eval_runs(run, run, cases, dimensions=["lang"])
        assert [s.dimension for s in cmp.slices] == ["lang"]

    def test_only_shared_cases_are_compared(self):
        base, cand, cases = build({"x": (10, 8, 8)})
        base = FakeRun(base.results[:9])          # у базы нет x-9
        cand = FakeRun(cand.results[1:])          # у кандидата нет x-0
        cmp = compare_eval_runs(base, cand, cases, min_cases=1)
        assert cmp.overall.n == 8
        assert cmp.missing_case_ids == ("x-0", "x-9")
        assert cmp.get("task", "x").n == 8

    def test_slice_with_only_missing_cases_has_n_zero(self):
        cases = [FakeCase("a", {"task": "x"}), FakeCase("b", {"task": "y"})]
        run = FakeRun((FakeResult("a", True),))
        cmp = compare_eval_runs(run, run, cases)
        assert cmp.get("task", "y").n == 0
        assert cmp.missing_case_ids == ("b",)

    def test_errors_in_inputs(self):
        base, cand, cases = build({"x": (3, 3, 3)})
        with pytest.raises(ValueError):
            compare_eval_runs(base, cand, cases + [cases[0]])
        stray = FakeRun(cand.results + (FakeResult("ghost", True),))
        with pytest.raises(ValueError):
            compare_eval_runs(base, stray, cases)
        with pytest.raises(ValueError):
            compare_eval_runs(base, cand, cases, min_cases=0)
        with pytest.raises(ValueError):
            compare_eval_runs(base, cand, cases, dimensions=[""])

    def test_empty_inputs_do_not_crash(self):
        cmp = compare_eval_runs(FakeRun(()), FakeRun(()), [])
        assert cmp.overall.n == 0
        assert cmp.slices == ()


@pytest.mark.unit
class TestPolicy:
    def test_critical_slice_validation(self):
        with pytest.raises(ValueError):
            CriticalSlice("", "x")
        with pytest.raises(ValueError):
            CriticalSlice("task", "")
        with pytest.raises(ValueError):
            CriticalSlice("task", "x", max_drop=1.5)
        assert CriticalSlice("task", "x", max_drop=0.0).max_drop == 0.0

    @pytest.mark.parametrize(
        "kwargs",
        [{"max_overall_drop": -0.1}, {"max_critical_drop": 1.1}, {"max_routed_share": 2.0}],
    )
    def test_policy_thresholds_validated(self, kwargs):
        with pytest.raises(ValueError):
            GatePolicy(**kwargs)

    def test_duplicate_critical_slices_rejected(self):
        with pytest.raises(ValueError):
            GatePolicy(critical=(CriticalSlice("task", "x"), CriticalSlice("task", "x", 0.1)))

    def test_critical_stored_as_tuple_and_limit_for(self):
        policy = GatePolicy(
            max_critical_drop=0.05,
            critical=[CriticalSlice("task", "a"), CriticalSlice("task", "b", 0.01)],
        )
        assert isinstance(policy.critical, tuple)
        assert policy.limit_for(policy.critical[0]) == 0.05
        assert policy.limit_for(policy.critical[1]) == 0.01


@pytest.mark.unit
class TestGate:
    CRITICAL = (CriticalSlice("task", "numbers"), CriticalSlice("task", "long_docs"))

    def test_average_hides_critical_slices(self):
        cmp = story_comparison()
        # Только средняя метрика: 0,88 -> 0,86 укладывается в 3 п.п., релиз проходит.
        mean_only = evaluate_gate(cmp, GatePolicy(max_overall_drop=0.03))
        assert mean_only.decision == DECISION_RELEASE
        assert mean_only.violations == ()
        assert mean_only.routing == ()
        # Те же данные с критичными срезами: релиз с ограничением.
        report = evaluate_gate(cmp, GatePolicy(critical=self.CRITICAL), traffic=STORY_TRAFFIC)
        assert report.decision == DECISION_RESTRICT

    def test_restrict_report_contents(self):
        report = evaluate_gate(story_comparison(), GatePolicy(critical=self.CRITICAL), traffic=STORY_TRAFFIC)
        assert [(v.key, v.kind) for v in report.violations] == [
            (("task", "numbers"), KIND_SLICE_DROP),
            (("task", "long_docs"), KIND_SLICE_DROP),
        ]
        first = report.violations[0]
        assert first.measured == pytest.approx(0.10)
        assert first.limit == 0.05
        assert first.confident is False   # нижняя граница интервала падения (0,9 п.п.) ниже порога 5 п.п.
        assert report.routing == (("task", "numbers"), ("task", "long_docs"))
        assert report.routed_share == pytest.approx(0.22)
        assert report.comparison is not None

    def test_confident_flag_when_lower_bound_exceeds_limit(self):
        base, cand, cases = build({"numbers": (200, 180, 100), "other": (800, 700, 700)})
        cmp = compare_eval_runs(base, cand, cases)
        report = evaluate_gate(cmp, GatePolicy(max_overall_drop=0.2, critical=(CriticalSlice("task", "numbers"),)))
        violation = report.violations[0]
        assert violation.kind == KIND_SLICE_DROP
        assert violation.confident is True

    def test_release_when_everything_within_limits(self):
        base, cand, cases = build({"numbers": (100, 90, 88), "other": (300, 270, 270)})
        cmp = compare_eval_runs(base, cand, cases)
        report = evaluate_gate(cmp, GatePolicy(critical=(CriticalSlice("task", "numbers"),)))
        assert report.decision == DECISION_RELEASE
        assert report.violations == () and report.routing == ()
        assert report.routed_share is None

    def test_drop_exactly_at_limit_is_not_a_violation(self):
        base, cand, cases = build({"numbers": (100, 90, 85), "other": (100, 90, 90)})
        cmp = compare_eval_runs(base, cand, cases)
        report = evaluate_gate(cmp, GatePolicy(critical=(CriticalSlice("task", "numbers"),), max_critical_drop=0.05))
        assert report.decision == DECISION_RELEASE

    def test_overall_drop_blocks(self):
        base, cand, cases = build({"a": (200, 180, 160), "b": (200, 180, 160)})
        cmp = compare_eval_runs(base, cand, cases)
        report = evaluate_gate(cmp, GatePolicy())
        assert report.decision == DECISION_BLOCK
        assert [(v.key, v.kind) for v in report.violations] == [((OVERALL_DIM, OVERALL_VALUE), KIND_OVERALL_DROP)]
        assert report.violations[0].measured == pytest.approx(0.10)
        assert report.violations[0].confident is True
        assert report.routing == ()

    def test_overall_block_wins_over_routing(self):
        base, cand, cases = build({"numbers": (100, 90, 50), "other": (100, 90, 70)})
        cmp = compare_eval_runs(base, cand, cases)
        report = evaluate_gate(cmp, GatePolicy(critical=(CriticalSlice("task", "numbers"),)))
        assert report.decision == DECISION_BLOCK
        kinds = [v.kind for v in report.violations]
        assert kinds == [KIND_OVERALL_DROP, KIND_SLICE_DROP]
        assert report.routing == (("task", "numbers"),)

    def test_no_fallback_blocks(self):
        report = evaluate_gate(
            story_comparison(), GatePolicy(critical=self.CRITICAL, fallback_available=False)
        )
        assert report.decision == DECISION_BLOCK

    def test_too_much_traffic_to_route_blocks(self):
        report = evaluate_gate(
            story_comparison(),
            GatePolicy(critical=self.CRITICAL, max_routed_share=0.2),
            traffic=STORY_TRAFFIC,
        )
        assert report.routed_share == pytest.approx(0.22)
        assert report.decision == DECISION_BLOCK

    def test_routed_share_at_limit_is_allowed_and_capped_at_one(self):
        ok = evaluate_gate(
            story_comparison(),
            GatePolicy(critical=self.CRITICAL, max_routed_share=0.22),
            traffic=STORY_TRAFFIC,
        )
        assert ok.decision == DECISION_RESTRICT
        huge = evaluate_gate(
            story_comparison(),
            GatePolicy(critical=self.CRITICAL, max_routed_share=1.0),
            traffic={("task", "numbers"): 0.9, ("task", "long_docs"): 0.9},
        )
        assert huge.routed_share == 1.0

    def test_missing_traffic_key_counts_as_zero(self):
        report = evaluate_gate(
            story_comparison(), GatePolicy(critical=self.CRITICAL), traffic={("task", "numbers"): 0.1}
        )
        assert report.routed_share == pytest.approx(0.1)

    def test_per_slice_limit_overrides_default(self):
        base, cand, cases = build({"numbers": (100, 90, 87), "other": (100, 90, 90)})
        cmp = compare_eval_runs(base, cand, cases)
        lenient = GatePolicy(critical=(CriticalSlice("task", "numbers"),))
        strict = GatePolicy(critical=(CriticalSlice("task", "numbers", max_drop=0.01),))
        assert evaluate_gate(cmp, lenient).decision == DECISION_RELEASE
        report = evaluate_gate(cmp, strict)
        assert report.decision == DECISION_RESTRICT
        assert report.violations[0].limit == 0.01

    def test_small_critical_slice_is_not_trusted(self):
        base, cand, cases = build({"numbers": (10, 10, 10), "other": (300, 270, 270)})
        cmp = compare_eval_runs(base, cand, cases)
        report = evaluate_gate(cmp, GatePolicy(critical=(CriticalSlice("task", "numbers"),)))
        assert report.decision == DECISION_RESTRICT
        v = report.violations[0]
        assert (v.kind, v.measured, v.limit, v.confident) == (KIND_INSUFFICIENT_DATA, 10.0, 30.0, False)
        assert report.routing == (("task", "numbers"),)

    def test_critical_slice_absent_from_comparison(self):
        base, cand, cases = build({"other": (300, 270, 270)})
        cmp = compare_eval_runs(base, cand, cases)
        report = evaluate_gate(cmp, GatePolicy(critical=(CriticalSlice("task", "numbers"),)))
        assert report.decision == DECISION_RESTRICT
        v = report.violations[0]
        assert v.kind == KIND_INSUFFICIENT_DATA and v.measured == 0.0

    def test_small_overall_set_blocks(self):
        base, cand, cases = build({"x": (10, 9, 9)})
        report = evaluate_gate(compare_eval_runs(base, cand, cases), GatePolicy())
        assert report.decision == DECISION_BLOCK
        assert report.violations[0].kind == KIND_INSUFFICIENT_DATA
        assert report.violations[0].key == (OVERALL_DIM, OVERALL_VALUE)

    def test_non_critical_slice_does_not_gate(self):
        base, cand, cases = build({"rare": (100, 90, 40), "other": (2000, 1800, 1800)})
        cmp = compare_eval_runs(base, cand, cases)
        report = evaluate_gate(cmp, GatePolicy(max_overall_drop=0.05))
        assert report.decision == DECISION_RELEASE

    def test_upper_bound_mode_is_stricter(self):
        base, cand, cases = build({"numbers": (100, 90, 88), "other": (400, 360, 360)})
        cmp = compare_eval_runs(base, cand, cases)
        crit = (CriticalSlice("task", "numbers"),)
        assert evaluate_gate(cmp, GatePolicy(critical=crit)).decision == DECISION_RELEASE
        strict = evaluate_gate(cmp, GatePolicy(max_overall_drop=0.5, critical=crit, use_upper_bound=True))
        assert strict.decision == DECISION_RESTRICT
        assert strict.violations[0].measured == pytest.approx(cmp.get("task", "numbers").drop_ci[1])

    def test_improvement_is_never_a_violation(self):
        base, cand, cases = build({"numbers": (100, 80, 95), "other": (300, 270, 270)})
        cmp = compare_eval_runs(base, cand, cases)
        report = evaluate_gate(cmp, GatePolicy(critical=(CriticalSlice("task", "numbers"),)))
        assert report.decision == DECISION_RELEASE


@pytest.mark.unit
class TestNeedsFallback:
    def report(self, **policy_kwargs):
        return evaluate_gate(
            story_comparison(),
            GatePolicy(critical=(CriticalSlice("task", "numbers"), CriticalSlice("task", "long_docs")), **policy_kwargs),
            traffic=STORY_TRAFFIC,
        )

    def test_restrict_routes_only_matching_requests(self):
        report = self.report()
        assert report.decision == DECISION_RESTRICT
        assert needs_fallback(report, {"task": "numbers"}) is True
        assert needs_fallback(report, {"task": "long_docs", "lang": "ru"}) is True
        assert needs_fallback(report, {"task": "other"}) is False
        assert needs_fallback(report, {}) is False

    def test_block_sends_everything_to_fallback(self):
        report = self.report(fallback_available=False)
        assert report.decision == DECISION_BLOCK
        assert needs_fallback(report, {"task": "other"}) is True

    def test_release_routes_nothing(self):
        cmp = story_comparison()
        report = evaluate_gate(cmp, GatePolicy())
        assert report.decision == DECISION_RELEASE
        assert needs_fallback(report, {"task": "numbers"}) is False


@pytest.mark.integration
class TestWithCourse8Types:
    """Проверка на настоящих EvalRun/CaseResult курса 8: нужны выполненные задания уроков 1.1 курса 8."""

    def test_real_eval_run_is_accepted(self):
        pytest.importorskip("app.evaluation.cases")
        from app.evaluation.cases import CaseResult, EvalCase, EvalRun, SystemVersion

        if CaseResult(case_id="probe").passed is not True:
            pytest.skip("CaseResult.passed ещё не реализован (урок 1.1 курса 8)")

        cases = [EvalCase(case_id=f"c{i}", input=f"q{i}", slices={"task": "numbers"}) for i in range(40)]

        def run(model: str, passing: int) -> EvalRun:
            results = tuple(CaseResult(case_id=f"c{i}", error="" if i < passing else "boom") for i in range(40))
            return EvalRun("r-" + model, SystemVersion("p1", model), "ds1", results)

        cmp = compare_eval_runs(run("fp16", 40), run("q4", 30), cases)
        assert cmp.overall.n == 40
        assert cmp.overall.drop == pytest.approx(0.25)
