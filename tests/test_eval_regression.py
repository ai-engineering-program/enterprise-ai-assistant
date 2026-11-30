import asyncio
import json
import math
import random
import statistics
from pathlib import Path

import pytest

from app.evaluation.cases import CaseResult, EvalCase, EvalRun, MetricScore, SystemVersion
from app.evaluation.regression import (
    DECISION_FAIL,
    DECISION_PASS,
    EXIT_FAIL,
    EXIT_PASS,
    PASS_RATE,
    REASON_DATASET_MISMATCH,
    REASON_METRIC,
    REASON_MISSING_CASES,
    REASON_NEW_ERRORS,
    REASON_NO_PAIRS,
    REASON_REGRESSED_CASES,
    REASON_SLICE,
    REASON_UNDERPOWERED,
    STATUS_IMPROVED,
    STATUS_REGRESSED,
    STATUS_UNCHANGED,
    VERDICT_INFO,
    VERDICT_OK,
    VERDICT_REGRESSED,
    VERDICT_UNDERPOWERED,
    CaseDelta,
    MetricDelta,
    RegressionConfig,
    RegressionReport,
    classify_case,
    compare_metrics,
    compare_runs,
    compare_slices,
    noise_floor,
    pair_runs,
    paired_diff_interval,
    render_report,
)
from app.evaluation.runner import EvalRunner, InMemoryResponseCache, load_run_jsonl

FIXTURES = Path(__file__).parent / "fixtures" / "eval"
SYSTEM = SystemVersion("v12", "fake-model", config={"temperature": 0})


# ---------- помощники ----------


def make_case(case_id: str, **slices: str) -> EvalCase:
    return EvalCase(case_id=case_id, input=f"вопрос {case_id}", slices=slices)


def make_result(case_id: str, *, passed: bool = True, scores: dict[str, float] | None = None, error: str = "") -> CaseResult:
    named = tuple(MetricScore(name, value, passed=None) for name, value in (scores or {}).items())
    if not passed and not named:
        named = (MetricScore("keyword", 0.0, passed=False),)
    return CaseResult(case_id=case_id, output="ответ", scores=named, error=error)


def make_run(run_id: str, results: list[CaseResult], dataset: str = "ds-v1") -> EvalRun:
    return EvalRun(run_id=run_id, system=SYSTEM, dataset_version=dataset, results=tuple(results))


def synthetic_run(run_id: str, cases: list[EvalCase], passed: set[str]) -> EvalRun:
    results = [
        CaseResult(
            case_id=c.case_id,
            output="ответ",
            scores=(MetricScore("keyword", 1.0 if c.case_id in passed else 0.0, passed=c.case_id in passed),),
        )
        for c in cases
    ]
    return make_run(run_id, results)


# ---------- задание 1: допуски, парное сравнение, метрики ----------


@pytest.mark.unit
class TestConfig:
    def test_defaults_are_valid(self):
        cfg = RegressionConfig()
        assert cfg.pass_rate_tolerance == 0.02
        assert cfg.is_critical("risk", "high")
        assert not cfg.is_critical("risk", "low")
        assert cfg.dimensions == ("risk", "intent")

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"default_tolerance": -0.01},
            {"pass_rate_tolerance": float("nan")},
            {"case_score_tolerance": -1.0},
            {"non_inferiority_margin": 0.0},
            {"non_inferiority_margin": 1.0},
            {"min_slice_cases": 0},
            {"max_new_errors": -1},
            {"max_regressed_cases": -1},
            {"z": 0.0},
            {"metric_tolerances": {"faithfulness": -0.1}},
            {"critical_slices": {"risk": ("",)}},
        ],
    )
    def test_invalid_values_rejected(self, kwargs):
        with pytest.raises(ValueError):
            RegressionConfig(**kwargs)

    def test_tolerance_for(self):
        cfg = RegressionConfig(metric_tolerances={"faithfulness": 0.05}, default_tolerance=0.03, pass_rate_tolerance=0.01)
        assert cfg.tolerance_for("faithfulness") == 0.05
        assert cfg.tolerance_for("relevance") == 0.03
        assert cfg.tolerance_for(PASS_RATE) == 0.01

    def test_metric_override_beats_pass_rate_default(self):
        cfg = RegressionConfig(metric_tolerances={PASS_RATE: 0.07})
        assert cfg.tolerance_for(PASS_RATE) == 0.07

    def test_lists_are_normalized_to_tuples(self):
        cfg = RegressionConfig(critical_slices={"intent": ["refund", "contract"]}, lower_is_better=["hallucination"])
        assert cfg.critical_slices["intent"] == ("refund", "contract")
        assert cfg.lower_is_better == ("hallucination",)
        assert cfg.dimensions == ("intent", "risk")


@pytest.mark.unit
class TestNoiseFloor:
    def test_is_k_standard_deviations(self):
        deltas = [0.01, -0.01, 0.0, 0.02]
        assert noise_floor(deltas) == pytest.approx(2 * statistics.stdev(deltas))
        assert noise_floor(deltas, k=3.0) == pytest.approx(3 * statistics.stdev(deltas))

    def test_identical_deltas_give_zero(self):
        assert noise_floor([0.01, 0.01, 0.01]) == 0.0

    @pytest.mark.parametrize("deltas", [[], [0.01], [0.01, float("nan")]])
    def test_bad_input_rejected(self, deltas):
        with pytest.raises(ValueError):
            noise_floor(deltas)

    def test_k_must_be_positive(self):
        with pytest.raises(ValueError):
            noise_floor([0.0, 0.1], k=0)


@pytest.mark.unit
class TestPairedDiffInterval:
    def test_reference_values(self):
        assert paired_diff_interval(9, 0, 0, 1) == pytest.approx((0.0, -0.2220321, 0.2220321), abs=1e-6)
        assert paired_diff_interval(8, 1, 0, 1) == pytest.approx((-0.1, -0.3343706, 0.1623350), abs=1e-6)
        assert paired_diff_interval(80, 10, 2, 8) == pytest.approx((-0.08, -0.1467747, -0.0069102), abs=1e-6)

    def test_all_pass_has_zero_phi_but_valid_bounds(self):
        diff, low, high = paired_diff_interval(10, 0, 0, 0)
        assert diff == 0.0
        assert low == pytest.approx(-0.2775402, abs=1e-6)
        assert high == pytest.approx(0.2775402, abs=1e-6)

    def test_empty_slice_knows_nothing(self):
        assert paired_diff_interval(0, 0, 0, 0) == (0.0, -1.0, 1.0)

    def test_more_cases_narrower_interval(self):
        _, low_small, _ = paired_diff_interval(18, 1, 1, 0 + 0)
        _, low_big, _ = paired_diff_interval(180, 10, 10, 0)
        assert low_big > low_small

    def test_regression_lowers_the_bounds(self):
        _, low_same, high_same = paired_diff_interval(80, 5, 5, 10)
        _, low_worse, high_worse = paired_diff_interval(75, 10, 0, 15)
        assert low_worse < low_same and high_worse < high_same

    def test_bounds_clipped_to_unit_interval(self):
        diff, low, high = paired_diff_interval(0, 0, 10, 0)
        assert diff == 1.0 and high == 1.0 and -1.0 <= low <= 1.0

    def test_negative_counts_rejected(self):
        with pytest.raises(ValueError):
            paired_diff_interval(1, -1, 0, 0)


@pytest.mark.unit
class TestPairing:
    def test_pairs_follow_baseline_order(self):
        base = make_run("b", [make_result("c"), make_result("a"), make_result("b")])
        cand = make_run("c", [make_result("b"), make_result("a"), make_result("c")])
        paired = pair_runs(base, cand)
        assert paired.case_ids == ("c", "a", "b")
        assert all(b.case_id == c.case_id for b, c in paired.pairs)

    def test_unmatched_cases_are_reported(self):
        base = make_run("b", [make_result("a"), make_result("x")])
        cand = make_run("c", [make_result("a"), make_result("y"), make_result("z")])
        paired = pair_runs(base, cand)
        assert paired.case_ids == ("a",)
        assert paired.only_baseline == ("x",)
        assert paired.only_candidate == ("y", "z")


@pytest.mark.unit
class TestClassifyCase:
    def test_passed_to_failed_is_regressed_and_names_metric(self):
        delta = classify_case(make_result("a"), make_result("a", passed=False))
        assert delta.status == STATUS_REGRESSED
        assert delta.flipped
        assert "passed -> failed" in delta.reason and "keyword" in delta.reason

    def test_failed_to_passed_is_improved(self):
        delta = classify_case(make_result("a", passed=False), make_result("a"))
        assert delta.status == STATUS_IMPROVED
        assert not delta.flipped
        assert delta.reason == "failed -> passed"

    def test_new_error_is_regressed(self):
        delta = classify_case(make_result("a"), make_result("a", error="TimeoutError: slow " + "x" * 200))
        assert delta.status == STATUS_REGRESSED
        assert delta.reason.startswith("new error: TimeoutError")
        assert len(delta.reason) <= len("new error: ") + 80
        assert delta.score_deltas == {}

    def test_fixed_error_and_double_error(self):
        assert classify_case(make_result("a", error="boom"), make_result("a")).status == STATUS_IMPROVED
        both = classify_case(make_result("a", error="boom"), make_result("a", error="boom"))
        assert both.status == STATUS_UNCHANGED and both.reason == "error in both runs"

    def test_score_drop_beyond_tolerance_is_regressed(self):
        delta = classify_case(
            make_result("a", scores={"faithfulness": 0.9, "relevance": 0.8}),
            make_result("a", scores={"faithfulness": 0.5, "relevance": 0.79}),
            score_tolerance=0.1,
        )
        assert delta.status == STATUS_REGRESSED
        assert "faithfulness -0.40" in delta.reason and "relevance" not in delta.reason
        assert delta.score_deltas["faithfulness"] == pytest.approx(-0.4)
        assert list(delta.score_deltas) == ["faithfulness", "relevance"]

    def test_tolerance_boundary_is_inclusive(self):
        base = make_result("a", scores={"m": 0.9})
        assert classify_case(base, make_result("a", scores={"m": 0.8}), score_tolerance=0.1).status == STATUS_UNCHANGED
        assert classify_case(base, make_result("a", scores={"m": 0.79}), score_tolerance=0.1).status == STATUS_REGRESSED
        exact = make_result("a", scores={"m": 1.0})
        assert classify_case(exact, make_result("a", scores={"m": 0.75}), score_tolerance=0.25).status == STATUS_UNCHANGED
        assert classify_case(exact, make_result("a", scores={"m": 1.25}), score_tolerance=0.25).status == STATUS_UNCHANGED

    def test_gain_without_drop_is_improved_and_mixed_is_regressed(self):
        base = make_result("a", scores={"x": 0.5, "y": 0.5})
        up = make_result("a", scores={"x": 0.9, "y": 0.5})
        mixed = make_result("a", scores={"x": 0.9, "y": 0.1})
        assert classify_case(base, up).status == STATUS_IMPROVED
        assert classify_case(base, mixed).status == STATUS_REGRESSED

    def test_lower_is_better_flips_direction(self):
        base = make_result("a", scores={"hallucination": 0.1})
        worse = make_result("a", scores={"hallucination": 0.6})
        assert classify_case(base, worse, lower_is_better=("hallucination",)).status == STATUS_REGRESSED
        assert classify_case(base, worse).status == STATUS_IMPROVED

    def test_only_common_metrics_are_compared(self):
        delta = classify_case(make_result("a", scores={"x": 1.0}), make_result("a", scores={"y": 0.0}))
        assert delta.score_deltas == {}
        assert delta.status == STATUS_UNCHANGED

    def test_bad_arguments(self):
        with pytest.raises(ValueError):
            classify_case(make_result("a"), make_result("b"))
        with pytest.raises(ValueError):
            classify_case(make_result("a"), make_result("a"), score_tolerance=-0.1)


@pytest.mark.unit
class TestCompareMetrics:
    def test_pass_rate_goes_first_then_metrics_sorted(self):
        base = make_run("b", [make_result("a", scores={"relevance": 0.8, "faithfulness": 0.9}), make_result("b", passed=False)])
        cand = make_run("c", [make_result("a", scores={"relevance": 0.6, "faithfulness": 0.9}), make_result("b", passed=False)])
        deltas = compare_metrics(pair_runs(base, cand), RegressionConfig())
        assert [d.name for d in deltas] == [PASS_RATE, "faithfulness", "keyword", "relevance"]
        assert deltas[0].baseline == 0.5 and deltas[0].n == 2

    def test_means_use_only_cases_where_both_runs_have_metric(self):
        base = make_run("b", [make_result("a", scores={"m": 1.0}), make_result("b", scores={"m": 0.0}), make_result("c")])
        cand = make_run("c", [make_result("a", scores={"m": 0.5}), make_result("b", error="boom"), make_result("c", scores={"m": 1.0})])
        metric = next(d for d in compare_metrics(pair_runs(base, cand), RegressionConfig()) if d.name == "m")
        assert metric.n == 1
        assert metric.baseline == 1.0 and metric.candidate == 0.5
        assert metric.delta == pytest.approx(-0.5)

    def test_errors_count_as_failures_in_pass_rate(self):
        base = make_run("b", [make_result("a"), make_result("b")])
        cand = make_run("c", [make_result("a"), make_result("b", error="boom")])
        rate = compare_metrics(pair_runs(base, cand), RegressionConfig())[0]
        assert rate.baseline == 1.0 and rate.candidate == 0.5 and rate.delta == -0.5

    def test_tolerance_decides_regression(self):
        cfg = RegressionConfig(metric_tolerances={"m": 0.05})
        base = make_run("b", [make_result("a", scores={"m": 0.90})])
        small = make_run("c", [make_result("a", scores={"m": 0.86})])
        big = make_run("c", [make_result("a", scores={"m": 0.84})])
        get = lambda cand: next(d for d in compare_metrics(pair_runs(base, cand), cfg) if d.name == "m")
        assert get(small).tolerance == 0.05
        assert not get(small).regressed
        assert get(big).regressed

    def test_boundary_and_improvement_are_not_regressions(self):
        base = make_run("b", [make_result("a", scores={"m": 0.90})])
        edge = make_run("c", [make_result("a", scores={"m": 0.88})])
        up = make_run("c", [make_result("a", scores={"m": 0.99})])
        cfg = RegressionConfig(default_tolerance=0.02)
        assert not next(d for d in compare_metrics(pair_runs(base, edge), cfg) if d.name == "m").regressed
        assert not next(d for d in compare_metrics(pair_runs(base, up), cfg) if d.name == "m").regressed

    def test_lower_is_better_metric(self):
        base = make_run("b", [make_result("a", scores={"hallucination": 0.1})])
        cand = make_run("c", [make_result("a", scores={"hallucination": 0.3})])
        d = next(x for x in compare_metrics(pair_runs(base, cand), RegressionConfig(lower_is_better=("hallucination",))) if x.name == "hallucination")
        assert not d.higher_is_better and d.worsening == pytest.approx(0.2) and d.regressed

    def test_empty_pairing_gives_no_metrics(self):
        assert compare_metrics(pair_runs(make_run("b", []), make_run("c", [])), RegressionConfig()) == []


# ---------- задание 2: срезы, решение, отчёт ----------


def grid(n_high: int, n_low: int) -> list[EvalCase]:
    cases = [make_case(f"h{i:03d}", risk="high", intent="refund") for i in range(n_high)]
    cases += [make_case(f"l{i:03d}", risk="low", intent="faq") for i in range(n_low)]
    return cases


def ids(cases: list[EvalCase], prefix: str) -> set[str]:
    return {c.case_id for c in cases if c.case_id.startswith(prefix)}


@pytest.mark.unit
class TestCompareSlices:
    def test_critical_slice_regression_is_detected(self):
        cases = grid(100, 100)
        base = synthetic_run("b", cases, ids(cases, "h") | ids(cases, "l"))
        broken = {f"h{i:03d}" for i in range(30)}
        cand = synthetic_run("c", cases, (ids(cases, "h") - broken) | ids(cases, "l"))
        deltas = compare_slices(base, cand, cases, RegressionConfig())
        high = next(s for s in deltas if (s.dimension, s.value) == ("risk", "high"))
        assert high.verdict == VERDICT_REGRESSED and high.critical
        assert high.n == 100
        assert high.baseline_pass_rate == 1.0 and high.candidate_pass_rate == pytest.approx(0.7)
        assert high.delta == pytest.approx(-0.3)
        assert high.diff_low < -0.10
        low = next(s for s in deltas if (s.dimension, s.value) == ("risk", "low"))
        assert low.verdict == VERDICT_INFO and not low.critical and low.delta == 0.0

    def test_identical_runs_are_non_inferior_with_enough_cases(self):
        cases = grid(100, 40)
        passed = {c.case_id for i, c in enumerate(cases) if i % 10}
        base = synthetic_run("b", cases, passed)
        cand = synthetic_run("c", cases, passed)
        high = next(s for s in compare_slices(base, cand, cases, RegressionConfig()) if s.value == "high")
        assert high.verdict == VERDICT_OK
        assert high.delta == 0.0 and high.diff_low > -0.10

    def test_small_critical_slice_is_underpowered(self):
        cases = grid(10, 100)
        passed = {c.case_id for c in cases}
        base = synthetic_run("b", cases, passed)
        cand = synthetic_run("c", cases, passed)
        high = next(s for s in compare_slices(base, cand, cases, RegressionConfig(min_slice_cases=30)) if s.value == "high")
        assert high.verdict == VERDICT_UNDERPOWERED and high.n == 10

    def test_missing_critical_slice_is_reported_as_underpowered(self):
        cases = [make_case(f"l{i}", risk="low", intent="faq") for i in range(5)]
        run = synthetic_run("b", cases, {c.case_id for c in cases})
        deltas = compare_slices(run, run, cases, RegressionConfig(critical_slices={"risk": ("high",)}))
        high = next(s for s in deltas if s.value == "high")
        assert high.n == 0 and high.verdict == VERDICT_UNDERPOWERED and high.critical
        assert (high.diff_low, high.diff_high) == (-1.0, 1.0)

    def test_only_paired_cases_are_compared(self):
        cases = grid(60, 0)
        base = synthetic_run("b", cases, {c.case_id for c in cases})
        cand = synthetic_run("c", cases[:40], {c.case_id for c in cases[:40]})
        high = next(s for s in compare_slices(base, cand, cases, RegressionConfig(min_slice_cases=30)) if s.value == "high")
        assert high.n == 40

    def test_order_follows_dimensions_then_value(self):
        cases = grid(35, 35)
        run = synthetic_run("b", cases, {c.case_id for c in cases})
        deltas = compare_slices(run, run, cases, RegressionConfig())
        assert [(s.dimension, s.value) for s in deltas] == [
            ("risk", "high"), ("risk", "low"), ("intent", "faq"), ("intent", "refund"),
        ]

    def test_non_critical_dimension_never_blocks(self):
        cases = grid(60, 60)
        base = synthetic_run("b", cases, {c.case_id for c in cases})
        cand = synthetic_run("c", cases, ids(cases, "h"))
        low = next(s for s in compare_slices(base, cand, cases, RegressionConfig()) if (s.dimension, s.value) == ("risk", "low"))
        assert low.delta == -1.0 and low.verdict == VERDICT_INFO


@pytest.mark.unit
class TestCompareRuns:
    def _identical(self, n_high: int = 100, n_low: int = 100):
        cases = grid(n_high, n_low)
        passed = {c.case_id for i, c in enumerate(cases) if i % 10}
        return cases, synthetic_run("base", cases, passed), passed

    def test_identical_runs_pass(self):
        cases, base, passed = self._identical()
        report = compare_runs(base, synthetic_run("cand", cases, passed), cases)
        assert report.decision == DECISION_PASS and report.passed
        assert report.exit_code == EXIT_PASS
        assert report.reasons == () and report.regressed_cases == ()
        assert report.n_paired == 200 and report.n_unchanged == 200 and report.n_improved == 0
        assert (report.baseline_id, report.candidate_id) == ("base", "cand")

    def test_pass_rate_drop_beyond_tolerance_fails(self):
        cases, base, passed = self._identical()
        broken = sorted(passed & ids(cases, "l"))[:10]
        cand = synthetic_run("cand", cases, passed - set(broken))
        report = compare_runs(base, cand, cases)
        assert report.decision == DECISION_FAIL and report.exit_code == EXIT_FAIL
        assert report.reason_codes == (REASON_METRIC,)
        assert report.reasons[0].subject == PASS_RATE
        assert report.metric(PASS_RATE).delta == pytest.approx(-0.05)
        assert len(report.regressed_cases) == 10

    def test_drop_within_tolerance_passes_but_cases_are_listed(self):
        cases, base, passed = self._identical()
        broken = sorted(passed & ids(cases, "l"))[:3]
        report = compare_runs(base, synthetic_run("cand", cases, passed - set(broken)), cases)
        assert report.passed
        assert [c.case_id for c in report.regressed_cases] == broken
        assert report.regressed_cases[0].slices == {"risk": "low", "intent": "faq"}

    def test_critical_slice_blocks_even_when_average_is_fine(self):
        cases = grid(100, 100)
        passed = {c.case_id for i, c in enumerate(cases) if i % 10}
        base = synthetic_run("base", cases, passed)
        broken = sorted(passed & ids(cases, "h"))[:12]
        fixed = sorted(ids(cases, "l") - passed)
        cand = synthetic_run("cand", cases, (passed - set(broken)) | set(fixed))
        report = compare_runs(base, cand, cases)
        assert report.metric(PASS_RATE).delta == pytest.approx((len(fixed) - 12) / 200)
        assert not report.metric(PASS_RATE).regressed
        assert report.decision == DECISION_FAIL
        assert report.reason_codes == (REASON_SLICE,)
        assert report.reasons[0].subject == "risk=high"
        assert report.slice("risk", "high").verdict == VERDICT_REGRESSED

    def test_new_errors_block(self):
        cases, base, passed = self._identical()
        results = list(base.results)
        results[5] = make_result(results[5].case_id, error="TimeoutError: slow")
        cand = make_run("cand", results)
        report = compare_runs(base, cand, cases, RegressionConfig(pass_rate_tolerance=0.5, max_new_errors=0))
        assert REASON_NEW_ERRORS in report.reason_codes
        allowed = compare_runs(base, cand, cases, RegressionConfig(pass_rate_tolerance=0.5, max_new_errors=1))
        assert REASON_NEW_ERRORS not in allowed.reason_codes

    def test_missing_cases_and_dataset_mismatch_block(self):
        cases, base, passed = self._identical()
        cand = EvalRun(run_id="cand", system=SYSTEM, dataset_version="ds-v2", results=base.results[:-5])
        report = compare_runs(base, cand, cases)
        assert REASON_DATASET_MISMATCH in report.reason_codes
        assert REASON_MISSING_CASES in report.reason_codes
        assert len(report.only_baseline) == 5
        lenient = compare_runs(base, make_run("cand", list(base.results[:-5])), cases, RegressionConfig(allow_missing_cases=True))
        assert lenient.passed

    def test_no_common_cases_fails_without_crashing(self):
        cases = grid(5, 5)
        base = synthetic_run("b", cases[:5], {c.case_id for c in cases[:5]})
        cand = synthetic_run("c", cases[5:], {c.case_id for c in cases[5:]})
        report = compare_runs(base, cand, cases)
        assert report.decision == DECISION_FAIL
        assert report.reason_codes[0] == REASON_NO_PAIRS
        assert report.n_paired == 0 and report.metric_deltas == () and report.slice_deltas == ()

    def test_underpowered_critical_slice_blocks_unless_allowed(self):
        cases = grid(10, 100)
        passed = {c.case_id for c in cases}
        base = synthetic_run("b", cases, passed)
        cand = synthetic_run("c", cases, passed)
        report = compare_runs(base, cand, cases)
        assert report.reason_codes == (REASON_UNDERPOWERED,)
        relaxed = compare_runs(base, cand, cases, RegressionConfig(fail_on_underpowered=False))
        assert relaxed.passed

    def test_max_regressed_cases_limit(self):
        cases, base, passed = self._identical()
        broken = sorted(passed & ids(cases, "l"))[:3]
        cand = synthetic_run("cand", cases, passed - set(broken))
        strict = compare_runs(base, cand, cases, RegressionConfig(max_regressed_cases=2))
        assert strict.reason_codes == (REASON_REGRESSED_CASES,)
        ok = compare_runs(base, cand, cases, RegressionConfig(max_regressed_cases=3))
        assert ok.passed

    def test_regressed_cases_sorted_flips_first_then_worst_drop(self):
        cases = [make_case(f"c{i}", risk="low") for i in range(4)]
        base = make_run("b", [make_result(c.case_id, scores={"m": 0.9}) for c in cases])
        cand = make_run("c", [
            make_result("c0", scores={"m": 0.7}),
            make_result("c1", scores={"m": 0.2}),
            make_result("c2", passed=False),
            make_result("c3", scores={"m": 0.9}),
        ])
        cfg = RegressionConfig(critical_slices={}, pass_rate_tolerance=1.0, default_tolerance=1.0, case_score_tolerance=0.1)
        report = compare_runs(base, cand, cases, cfg)
        assert [c.case_id for c in report.regressed_cases] == ["c2", "c1", "c0"]
        assert report.n_unchanged == 1

    def test_improved_cases_are_counted(self):
        cases = [make_case(f"c{i}") for i in range(3)]
        base = make_run("b", [make_result("c0", passed=False), make_result("c1", passed=False), make_result("c2")])
        cand = make_run("c", [make_result("c0"), make_result("c1"), make_result("c2")])
        report = compare_runs(base, cand, cases, RegressionConfig(critical_slices={}))
        assert report.passed and report.n_improved == 2 and report.n_unchanged == 1

    def test_to_dict_is_json_serializable(self):
        cases, base, passed = self._identical()
        cand = synthetic_run("cand", cases, passed - set(sorted(passed & ids(cases, "l"))[:10]))
        data = compare_runs(base, cand, cases).to_dict()
        assert json.loads(json.dumps(data))["decision"] == DECISION_FAIL
        assert data["exit_code"] == EXIT_FAIL and len(data["regressed_cases"]) == 10


@pytest.mark.unit
class TestRender:
    def _failing_report(self):
        cases = [make_case(f"c{i:02d}", risk="low", intent="faq") for i in range(6)]
        base = make_run("base-v12", [make_result(c.case_id) for c in cases])
        cand = make_run("cand-v13", [make_result(c.case_id, passed=i >= 3) for i, c in enumerate(cases)])
        return compare_runs(base, cand, cases, RegressionConfig(critical_slices={}))

    def test_header_reasons_and_tables(self):
        text = render_report(self._failing_report())
        lines = text.split("\n")
        assert lines[0] == "## Regression check: FAIL"
        assert lines[1] == "baseline: base-v12 | candidate: cand-v13 | paired cases: 6"
        assert "### Reasons" in text and "- [metric_regression] pass_rate: 1.000 -> 0.500 (-0.500), tolerance 0.020" in text
        assert "| pass_rate | 1.000 | 0.500 | -0.500 | 0.020 | REGRESSED |" in text
        assert not text.endswith("\n")

    def test_regressed_cases_are_listed_with_slices(self):
        text = render_report(self._failing_report())
        assert "### Regressed cases (showing 3 of 3)" in text
        assert "- c00 [intent=faq, risk=low]: passed -> failed: keyword" in text

    def test_limit_truncates_and_counts_the_rest(self):
        text = render_report(self._failing_report(), max_cases=2)
        assert "(showing 2 of 3)" in text
        assert "c00" in text and "c01" in text and "c02" not in text
        assert "- ... and 1 more" in text

    def test_zero_limit_still_reports_count(self):
        text = render_report(self._failing_report(), max_cases=0)
        assert "(showing 0 of 3)" in text and "- ... and 3 more" in text

    def test_pass_report_without_regressions(self):
        cases = [make_case(f"c{i}") for i in range(3)]
        run = make_run("a", [make_result(c.case_id) for c in cases])
        text = render_report(compare_runs(run, make_run("b", list(run.results)), cases, RegressionConfig(critical_slices={})))
        assert text.startswith("## Regression check: PASS")
        assert "### Reasons" not in text and "### Critical slices" not in text
        assert "### Regressed cases: none" in text

    def test_critical_slice_table(self):
        cases = grid(60, 0)
        passed = {c.case_id for c in cases}
        report = compare_runs(synthetic_run("b", cases, passed), synthetic_run("c", cases, passed), cases)
        text = render_report(report)
        assert "### Critical slices" in text
        assert "| risk=high | 60 | 1.000 | 1.000 | +0.000 |" in text and "| ok |" in text

    def test_negative_limit_rejected(self):
        with pytest.raises(ValueError):
            render_report(self._failing_report(), max_cases=-1)


# ---------- pytest-обвязка: уровни smoke и full ----------

SMOKE_CONFIG = RegressionConfig(pass_rate_tolerance=0.03, default_tolerance=0.03, non_inferiority_margin=0.35, min_slice_cases=10)
BASELINE_BROKEN = {"smoke-003", "smoke-015", "smoke-033"}


def load_smoke_cases() -> list[EvalCase]:
    lines = (FIXTURES / "smoke_cases.jsonl").read_text(encoding="utf-8").splitlines()
    return [EvalCase.from_dict(json.loads(line)) for line in lines if line.strip()]


def keyword_check(case: EvalCase, result: CaseResult):
    ok = case.metadata["must_contain"] in result.output
    return [
        MetricScore("keyword", 1.0 if ok else 0.0, passed=ok),
        MetricScore("brevity", max(0.0, 1.0 - len(result.output) / 200)),
    ]


def fake_system(broken: set[str]):
    async def system(case: EvalCase) -> str:
        return "Не знаю, обратитесь к оператору." if case.case_id in broken else case.reference_answer

    return system


def run_candidate(cases: list[EvalCase], broken: set[str], cache: InMemoryResponseCache | None = None):
    runner = EvalRunner(
        fake_system(broken), SystemVersion("v13", "fake-model", config={"temperature": 0}),
        scorers=[keyword_check], cache=cache, now=lambda: "2026-11-02T10:00:00Z",
    )
    run = asyncio.run(runner.run(cases, dataset_version="smoke-v1", run_id="candidate-v13"))
    return run, runner


@pytest.mark.smoke
@pytest.mark.unit
class TestSmokeLevel:
    """Быстрый уровень: 40 кейсов, детерминированные проверки, baseline из JSONL. Для каждого PR."""

    def test_baseline_fixture_matches_cases(self):
        baseline = load_run_jsonl(FIXTURES / "smoke_baseline.jsonl")
        cases = load_smoke_cases()
        assert [r.case_id for r in baseline.results] == [c.case_id for c in cases]
        assert baseline.dataset_version == "smoke-v1"
        assert baseline.summary().pass_rate == pytest.approx(0.925)

    def test_unchanged_system_passes(self):
        cases = load_smoke_cases()
        candidate, _ = run_candidate(cases, set(BASELINE_BROKEN))
        report = compare_runs(load_run_jsonl(FIXTURES / "smoke_baseline.jsonl"), candidate, cases, SMOKE_CONFIG)
        assert report.passed, render_report(report)
        assert report.exit_code == 0 and report.regressed_cases == ()

    def test_regression_in_high_risk_slice_blocks_and_names_cases(self):
        cases = load_smoke_cases()
        broken = set(BASELINE_BROKEN) | {"smoke-001", "smoke-002", "smoke-004", "smoke-005"}
        candidate, _ = run_candidate(cases, broken)
        report = compare_runs(load_run_jsonl(FIXTURES / "smoke_baseline.jsonl"), candidate, cases, SMOKE_CONFIG)
        assert report.decision == DECISION_FAIL and report.exit_code == 1
        assert {c.case_id for c in report.regressed_cases} == {"smoke-001", "smoke-002", "smoke-004", "smoke-005"}
        assert REASON_SLICE in report.reason_codes
        text = render_report(report)
        assert "smoke-001 [intent=refund, risk=high]" in text and "risk=high" in text

    def test_single_noise_case_does_not_block_but_is_visible(self):
        cases = load_smoke_cases()
        candidate, _ = run_candidate(cases, set(BASELINE_BROKEN) | {"smoke-034"})
        report = compare_runs(load_run_jsonl(FIXTURES / "smoke_baseline.jsonl"), candidate, cases, SMOKE_CONFIG)
        assert report.passed
        assert [c.case_id for c in report.regressed_cases] == ["smoke-034"]

    def test_second_run_is_served_from_cache(self):
        cases = load_smoke_cases()
        cache = InMemoryResponseCache()
        _, first = run_candidate(cases, set(BASELINE_BROKEN), cache)
        _, second = run_candidate(cases, set(BASELINE_BROKEN), cache)
        assert first.last_stats.system_calls == 40
        assert second.last_stats.system_calls == 0 and second.last_stats.cache_hits == 40


def build_full_dataset(n_per_slice: int = 300):
    specs = [("refund", "high"), ("tariff", "medium"), ("faq", "low")]
    cases = [
        make_case(f"{intent[:3]}-{i:03d}", intent=intent, risk=risk)
        for intent, risk in specs
        for i in range(n_per_slice)
    ]
    passed = {c.case_id for i, c in enumerate(cases) if i % 10 != 0}
    return cases, passed


def noisy(cases: list[EvalCase], passed: set[str], rng: random.Random, p_flip: float) -> set[str]:
    return {c.case_id for c in cases if (c.case_id in passed) != (rng.random() < p_flip)}


@pytest.mark.full
@pytest.mark.unit
class TestFullLevel:
    """Полный уровень: 900 кейсов и шум судьи. Запускается перед релизом: pytest -m full."""

    def test_judge_noise_alone_does_not_block(self):
        cases, truth = build_full_dataset()
        rng = random.Random(11)
        base = synthetic_run("base", cases, noisy(cases, truth, rng, 0.04))
        cand = synthetic_run("cand", cases, noisy(cases, truth, rng, 0.04))
        report = compare_runs(base, cand, cases, RegressionConfig(pass_rate_tolerance=0.03))
        assert report.passed, render_report(report)
        assert report.regressed_cases, "шум всё равно переворачивает отдельные кейсы"

    def test_slice_regression_hidden_by_average_is_caught(self):
        cases, truth = build_full_dataset()
        high_pass = sorted(c.case_id for c in cases if c.slices["risk"] == "high" and c.case_id in truth)
        low_fail = sorted(c.case_id for c in cases if c.slices["risk"] != "high" and c.case_id not in truth)[:40]
        cand_passed = (truth - set(high_pass[:36])) | set(low_fail)
        cfg = RegressionConfig(pass_rate_tolerance=0.02)
        report = compare_runs(synthetic_run("base", cases, truth), synthetic_run("cand", cases, cand_passed), cases, cfg)
        assert report.metric(PASS_RATE).delta > 0, "в среднем кандидат лучше"
        assert report.decision == DECISION_FAIL
        assert report.reason_codes == (REASON_SLICE,)
        assert report.slice("risk", "high").delta == pytest.approx(-0.12)
        assert len(report.regressed_cases) == 36

    def test_calibrated_tolerance_ignores_aa_noise(self):
        cases, truth = build_full_dataset()
        rng = random.Random(5)
        base = synthetic_run("base", cases, noisy(cases, truth, rng, 0.05))
        aa_deltas = []
        for k in range(8):
            other = synthetic_run(f"aa{k}", cases, noisy(cases, truth, rng, 0.05))
            aa_deltas.append(compare_metrics(pair_runs(base, other), RegressionConfig())[0].delta)
        tolerance = noise_floor(aa_deltas)
        assert 0.0 < tolerance < 0.03
        candidate = synthetic_run("cand", cases, noisy(cases, truth, rng, 0.05))
        cfg = RegressionConfig(pass_rate_tolerance=tolerance, default_tolerance=tolerance)
        report = compare_runs(base, candidate, cases, cfg)
        assert report.metric(PASS_RATE).tolerance == tolerance
        assert report.passed, render_report(report)
