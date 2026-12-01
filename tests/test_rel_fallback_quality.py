from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Mapping

import pytest

from app.reliability.degradation import (
    ATTEMPT_ANSWERED,
    ATTEMPT_ERROR,
    ATTEMPT_SKIPPED,
    KIND_MODEL,
    KIND_TEMPLATE,
    LEVEL_ALT_MODEL,
    LEVEL_LOCAL,
    LEVEL_PRIMARY,
    LEVEL_TEMPLATE,
    DegradationLadder,
    LadderRequest,
    Step,
    StepOutput,
    template_step,
)
from app.reliability.fallback_quality import (
    ACTION_ESCALATE,
    ACTION_FALLBACK,
    ACTION_REFUSE,
    DIM_COMPLEXITY,
    DIM_INTENT,
    DIM_RISK,
    SKIP_QUALITY,
    SKIP_UNEVALUATED,
    SKIP_UNPROVEN,
    UNKNOWN_SLICE,
    VERDICT_ALLOWED,
    VERDICT_DENIED,
    VERDICT_UNPROVEN,
    AdmissibilityMatrix,
    FallbackPlan,
    QualityPolicy,
    StepQuality,
    build_matrix,
    coverage_report,
    judge,
    make_quality_filter,
    make_slice_mapper,
    no_fallback_action,
    plan_fallback,
    rate_step,
    wilson_interval,
)
from app.reliability.vtime import run_virtual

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


# Набор кейсов ассистента поддержки: намерение -> (сколько кейсов, риск, сложность).
INTENTS = {
    "tariff": (100, "medium", "medium"),
    "refund": (60, "high", "complex"),
    "faq": (100, "low", "simple"),
    "order_status": (40, "low", "simple"),
}

# Сколько кейсов каждого намерения проходит ступень.
PASSING = {
    "primary": {"tariff": 91, "refund": 57, "faq": 97, "order_status": 39},
    "alt_model": {"tariff": 93, "refund": 54, "faq": 95, "order_status": 38},
    "local": {"tariff": 54, "refund": 30, "faq": 93, "order_status": 38},
}


def make_cases() -> list[FakeCase]:
    cases = []
    for intent, (n, risk, complexity) in INTENTS.items():
        for i in range(n):
            cases.append(FakeCase(f"{intent}-{i}", {"intent": intent, "risk": risk, "complexity": complexity}))
    return cases


def make_run(step: str) -> FakeRun:
    results = []
    for intent, (n, _risk, _cx) in INTENTS.items():
        passing = PASSING[step][intent]
        results.extend(FakeResult(f"{intent}-{i}", i < passing) for i in range(n))
    return FakeRun(tuple(results))


def reports(*steps: str):
    cases = make_cases()
    return {step: rate_step(step, make_run(step), cases) for step in steps}


def default_matrix(policy: QualityPolicy | None = None) -> AdmissibilityMatrix:
    return build_matrix(reports("alt_model", "local"), policy)


def slices_of(intent: str) -> dict[str, str]:
    _n, risk, complexity = INTENTS[intent]
    return {"intent": intent, "risk": risk, "complexity": complexity}


# --------------------------------------------------------------------------------------------------
# Упражнение 1: качество ступеней по срезам и матрица допустимости
# --------------------------------------------------------------------------------------------------


@pytest.mark.unit
class TestWilson:
    def test_known_value(self):
        lo, hi = wilson_interval(50, 100)
        assert lo == pytest.approx(0.404, abs=1e-3)
        assert hi == pytest.approx(0.596, abs=1e-3)

    def test_story_numbers(self):
        # 91% и 54% на срезе из 200 кейсов: интервалы не пересекаются
        lo91, hi91 = wilson_interval(182, 200)
        lo54, hi54 = wilson_interval(108, 200)
        assert lo91 == pytest.approx(0.8622, abs=1e-3)
        assert hi54 == pytest.approx(0.6077, abs=1e-3)
        assert hi54 < lo91

    def test_empty_slice_knows_nothing(self):
        assert wilson_interval(0, 0) == (0.0, 1.0)

    def test_bounds_are_clipped(self):
        lo, hi = wilson_interval(12, 12)
        assert hi == 1.0 and lo == pytest.approx(0.7575, abs=1e-3)
        lo, hi = wilson_interval(0, 12)
        assert lo == 0.0 and hi == pytest.approx(0.2425, abs=1e-3)

    def test_more_data_narrows_interval(self):
        small = wilson_interval(9, 10)
        large = wilson_interval(900, 1000)
        assert (large[1] - large[0]) < (small[1] - small[0])

    def test_validation(self):
        for args in [(-1, 10), (11, 10), (1, -1)]:
            with pytest.raises(ValueError):
                wilson_interval(*args)
        with pytest.raises(ValueError):
            wilson_interval(5, 10, z=0)


@pytest.mark.unit
class TestRateStep:
    def test_overall_and_slices(self):
        report = rate_step("local", make_run("local"), make_cases())
        assert report.step == "local"
        assert (report.overall.dimension, report.overall.value) == ("all", "*")
        assert report.overall.n == 300 and report.overall.passed == 54 + 30 + 93 + 38
        tariff = report.get("intent", "tariff")
        assert tariff.n == 100 and tariff.passed == 54
        assert tariff.rate == pytest.approx(0.54)
        assert tariff.ci == wilson_interval(54, 100)
        assert report.get("risk", "low").n == 140
        assert report.get("risk", "low").passed == 93 + 38
        assert report.get("intent", "nobody") is None
        assert report.get("all", "*") is report.overall

    def test_slices_are_sorted_by_dimension_then_value(self):
        report = rate_step("local", make_run("local"), make_cases())
        keys = [q.key for q in report.slices]
        assert keys == sorted(keys)
        assert {k[0] for k in keys} == {"complexity", "intent", "risk"}

    def test_dimensions_filter(self):
        report = rate_step("local", make_run("local"), make_cases(), ["risk"])
        assert {q.dimension for q in report.slices} == {"risk"}

    def test_missing_results_are_reported_not_counted(self):
        cases = make_cases()
        run = FakeRun(tuple(r for r in make_run("local").results if r.case_id != "faq-0" and r.case_id != "faq-1"))
        report = rate_step("local", run, cases)
        assert report.missing_case_ids == ("faq-0", "faq-1")
        assert report.get("intent", "faq").n == 98
        assert report.overall.n == 298

    def test_slice_with_only_missing_cases_has_n_zero(self):
        cases = [FakeCase("a", {"intent": "x"}), FakeCase("b", {"intent": "y"})]
        report = rate_step("s", FakeRun((FakeResult("a", True),)), cases)
        assert report.get("intent", "y").n == 0
        assert report.get("intent", "y").rate == 0.0
        assert report.get("intent", "y").ci == (0.0, 1.0)

    def test_case_without_dimension_goes_to_unknown(self):
        cases = [FakeCase("a", {"intent": "x"}), FakeCase("b", {})]
        report = rate_step("s", FakeRun((FakeResult("a", True), FakeResult("b", False))), cases, ["intent"])
        assert report.get("intent", UNKNOWN_SLICE).n == 1

    def test_truthy_passed_counts_as_success(self):
        cases = [FakeCase("a", {"k": "v"}), FakeCase("b", {"k": "v"})]
        run = FakeRun((SimpleNamespace(case_id="a", passed=1), SimpleNamespace(case_id="b", passed=0)))
        assert rate_step("s", run, cases).overall.passed == 1

    def test_validation(self):
        cases = make_cases()
        run = make_run("local")
        with pytest.raises(ValueError):
            rate_step("", run, cases)
        with pytest.raises(ValueError):
            rate_step("s", run, cases, z=0)
        with pytest.raises(ValueError):
            rate_step("s", run, cases, [])
        with pytest.raises(ValueError):
            rate_step("s", run, cases, [""])
        with pytest.raises(ValueError):
            rate_step("s", run, cases + [cases[0]])
        with pytest.raises(ValueError):
            rate_step("s", FakeRun((FakeResult("ghost", True),)), cases)
        with pytest.raises(ValueError):
            rate_step("s", FakeRun((FakeResult("faq-0", True), FakeResult("faq-0", False))), cases)

    def test_empty_run(self):
        report = rate_step("s", FakeRun(()), make_cases())
        assert report.overall.n == 0
        assert len(report.missing_case_ids) == 300


@pytest.mark.unit
class TestPolicyAndJudge:
    def quality(self, passed: int, n: int, dim="intent", value="tariff") -> StepQuality:
        return StepQuality("s", dim, value, n, passed, wilson_interval(passed, n))

    def test_policy_validation(self):
        for kwargs in [
            {"threshold": 0.0},
            {"threshold": 1.2},
            {"min_cases": 0},
            {"thresholds": {("risk", "high"): 1.5}},
            {"thresholds": {"risk": 0.9}},
            {"escalate_slices": frozenset({"risk"})},
        ]:
            with pytest.raises(ValueError):
                QualityPolicy(**kwargs)

    def test_threshold_for_uses_override(self):
        policy = QualityPolicy(threshold=0.8, thresholds={("risk", "high"): 0.95})
        assert policy.threshold_for("risk", "high") == 0.95
        assert policy.threshold_for("risk", "low") == 0.8

    def test_policy_copies_thresholds(self):
        source = {("risk", "high"): 0.95}
        policy = QualityPolicy(thresholds=source)
        source[("risk", "high")] = 0.1
        assert policy.threshold_for("risk", "high") == 0.95

    def test_allowed_when_lower_bound_above_threshold(self):
        cell = judge("s", self.quality(93, 100), QualityPolicy())
        assert cell.verdict == VERDICT_ALLOWED
        assert cell.bound == pytest.approx(0.8625, abs=1e-3)
        assert cell.threshold == 0.8
        assert (cell.step, cell.key, cell.n, cell.passed) == ("s", ("intent", "tariff"), 100, 93)
        assert cell.rate == pytest.approx(0.93)
        assert (cell.ci_low, cell.ci_high) == wilson_interval(93, 100)

    def test_denied_when_quality_is_low(self):
        assert judge("s", self.quality(54, 100), QualityPolicy()).verdict == VERDICT_DENIED

    def test_good_rate_but_wide_interval_is_denied_by_lower_bound_only(self):
        q = self.quality(54, 60)  # rate 0.9, lower bound 0.7985
        assert judge("s", q, QualityPolicy()).verdict == VERDICT_DENIED
        relaxed = judge("s", q, QualityPolicy(use_lower_bound=False))
        assert relaxed.verdict == VERDICT_ALLOWED
        assert relaxed.bound == pytest.approx(0.9)

    def test_few_cases_are_unproven_even_with_perfect_rate(self):
        assert judge("s", self.quality(12, 12), QualityPolicy()).verdict == VERDICT_UNPROVEN
        assert judge("s", self.quality(0, 0), QualityPolicy()).verdict == VERDICT_UNPROVEN
        assert judge("s", self.quality(12, 12), QualityPolicy(min_cases=10, threshold=0.7)).verdict == VERDICT_ALLOWED

    def test_unproven_wins_over_denied_when_too_few_cases(self):
        assert judge("s", self.quality(1, 5), QualityPolicy()).verdict == VERDICT_UNPROVEN

    def test_exactly_at_threshold_is_allowed(self):
        policy = QualityPolicy(threshold=0.8, use_lower_bound=False)
        assert judge("s", self.quality(80, 100), policy).verdict == VERDICT_ALLOWED
        assert judge("s", self.quality(79, 100), policy).verdict == VERDICT_DENIED

    def test_float_noise_does_not_flip_boundary(self):
        # 0.9 - 0.85 в float даёт 0.05000000000000004: порог 0.85 и качество 0.85 должны сойтись
        policy = QualityPolicy(threshold=0.85, use_lower_bound=False)
        assert judge("s", self.quality(85, 100), policy).verdict == VERDICT_ALLOWED

    def test_per_slice_threshold_is_applied(self):
        policy = QualityPolicy(thresholds={("intent", "tariff"): 0.95})
        cell = judge("s", self.quality(93, 100), policy)
        assert cell.threshold == 0.95
        assert cell.verdict == VERDICT_DENIED


def cell_verdict(matrix: AdmissibilityMatrix, step: str, dimension: str, value: str) -> str:
    # в упражнении 1 метод matrix.verdict ещё не написан: читаем готовую ячейку напрямую
    return matrix.cell(step, dimension, value).verdict


@pytest.mark.unit
class TestBuildMatrix:
    def test_cells_cover_every_slice_of_every_step(self):
        matrix = default_matrix()
        assert matrix.steps == ("alt_model", "local")
        assert matrix.dimensions == ("complexity", "intent", "risk")
        # 3 измерения: complexity(3) + intent(4) + risk(3) = 10 срезов на ступень
        assert len(matrix.cells()) == 20
        assert len(matrix.cells("local")) == 10

    def test_verdicts_of_story_scenario(self):
        matrix = default_matrix()
        # локальная модель: тарифы и возвраты недопустимы, FAQ и статус заказа допустимы
        assert cell_verdict(matrix, "local", "intent", "tariff") == VERDICT_DENIED
        assert cell_verdict(matrix, "local", "intent", "refund") == VERDICT_DENIED
        assert cell_verdict(matrix, "local", "intent", "faq") == VERDICT_ALLOWED
        assert cell_verdict(matrix, "local", "intent", "order_status") == VERDICT_ALLOWED  # 38/40, нижняя граница 0,835
        # другой провайдер: тарифы допустимы, возвраты — нет (нижняя граница 0,7985 < 0,8)
        assert cell_verdict(matrix, "alt_model", "intent", "tariff") == VERDICT_ALLOWED
        assert cell_verdict(matrix, "alt_model", "intent", "refund") == VERDICT_DENIED

    def test_cell_values_are_taken_from_report(self):
        matrix = default_matrix()
        cell = matrix.cell("local", "intent", "tariff")
        assert (cell.n, cell.passed) == (100, 54)
        assert cell.rate == pytest.approx(0.54)
        assert matrix.cell("local", "intent", "nobody") is None

    def test_policy_changes_verdicts(self):
        strict = default_matrix(QualityPolicy(threshold=0.9))
        assert cell_verdict(strict, "local", "intent", "order_status") == VERDICT_DENIED
        assert strict.policy.threshold == 0.9

    def test_small_slice_is_unproven(self):
        cases = [FakeCase(f"c{i}", {"intent": "rare"}) for i in range(10)]
        run = FakeRun(tuple(FakeResult(c.case_id, True) for c in cases))
        matrix = build_matrix({"local": rate_step("local", run, cases)})
        assert cell_verdict(matrix, "local", "intent", "rare") == VERDICT_UNPROVEN

    def test_default_policy_is_used(self):
        assert default_matrix().policy == QualityPolicy()

    def test_empty_input_is_rejected(self):
        with pytest.raises(ValueError):
            build_matrix({})

    def test_report_without_slices_is_rejected(self):
        cases = [FakeCase("a", {})]
        report = rate_step("s", FakeRun((FakeResult("a", True),)), cases, ["intent"])
        assert len(report.slices) == 1  # unknown
        empty = rate_step("s", FakeRun(()), [])
        with pytest.raises(ValueError):
            build_matrix({"s": empty})


# --------------------------------------------------------------------------------------------------
# Упражнение 2: допустимость запроса, фильтр лестницы, отчёт о покрытии
# --------------------------------------------------------------------------------------------------


@pytest.mark.unit
class TestMatrixQueries:
    def test_missing_cell_is_unproven(self):
        assert default_matrix().verdict("local", "intent", "nobody") == VERDICT_UNPROVEN
        assert default_matrix().verdict("ghost", "intent", "faq") == VERDICT_UNPROVEN

    def test_check_allows_when_all_slices_are_allowed(self):
        matrix = default_matrix()
        assert matrix.check("local", slices_of("faq")) is None
        assert matrix.check("alt_model", slices_of("tariff")) is None

    def test_check_denies_on_any_denied_slice(self):
        matrix = default_matrix()
        assert matrix.check("local", slices_of("tariff")) == SKIP_QUALITY
        # намерение подходит, но срез риска не подходит: ступень допустима только на всех срезах запроса
        mixed = {"intent": "faq", "risk": "high", "complexity": "simple"}
        assert matrix.check("local", mixed) == SKIP_QUALITY

    def test_unknown_step_is_unevaluated(self):
        assert default_matrix().check("cache", slices_of("faq")) == SKIP_UNEVALUATED

    def test_unknown_slice_value_is_unproven(self):
        matrix = default_matrix()
        assert matrix.check("local", {"intent": "warranty", "risk": "low", "complexity": "simple"}) == SKIP_UNPROVEN

    def test_missing_dimension_counts_as_unknown(self):
        matrix = default_matrix()
        assert matrix.check("local", {"intent": "faq", "risk": "low"}) == SKIP_UNPROVEN
        assert matrix.check("local", {}) == SKIP_UNPROVEN

    def test_denied_has_priority_over_unproven(self):
        matrix = default_matrix()
        # complexity и intent «не доказаны» (идут раньше по алфавиту), а risk=high измерен и провален
        slices = {"intent": "warranty", "risk": "high", "complexity": "exotic"}
        assert matrix.check("local", slices) == SKIP_QUALITY

    def test_allowed_steps_keeps_candidate_order(self):
        matrix = default_matrix()
        assert matrix.allowed_steps(slices_of("tariff")) == ("alt_model",)
        assert matrix.allowed_steps(slices_of("faq")) == ("alt_model", "local")
        assert matrix.allowed_steps(slices_of("faq"), ["local", "alt_model", "local"]) == ("local", "alt_model")
        assert matrix.allowed_steps(slices_of("refund")) == ()
        assert matrix.allowed_steps(slices_of("faq"), ["cache"]) == ()


@pytest.mark.unit
class TestSliceMapper:
    def test_maps_request_to_slices(self):
        mapper = make_slice_mapper(
            lambda text: "tariff" if "тариф" in text else None,
            risk_by_intent={"tariff": "medium", "refund": "high"},
        )
        slices = mapper(LadderRequest("Сколько стоит тариф?", request_class="medium"))
        assert slices == {DIM_INTENT: "tariff", DIM_RISK: "medium", DIM_COMPLEXITY: "medium"}

    def test_unknown_intent_gets_default_risk(self):
        mapper = make_slice_mapper(lambda text: None, risk_by_intent={"tariff": "medium"}, default_risk="high")
        slices = mapper(LadderRequest("???", request_class="simple"))
        assert slices == {DIM_INTENT: UNKNOWN_SLICE, DIM_RISK: "high", DIM_COMPLEXITY: "simple"}

    def test_no_classifier_means_unknown_intent(self):
        assert make_slice_mapper()(LadderRequest("x"))[DIM_INTENT] == UNKNOWN_SLICE

    def test_classifier_failure_is_not_fatal(self):
        def boom(text):
            raise RuntimeError("classifier down")

        slices = make_slice_mapper(boom)(LadderRequest("x"))
        assert slices[DIM_INTENT] == UNKNOWN_SLICE

    def test_non_string_or_blank_intent_is_unknown(self):
        for value in (42, "", "   ", None):
            assert make_slice_mapper(lambda t, v=value: v)(LadderRequest("x"))[DIM_INTENT] == UNKNOWN_SLICE

    def test_intent_is_stripped(self):
        assert make_slice_mapper(lambda t: " refund ")(LadderRequest("x"))[DIM_INTENT] == "refund"

    def test_extra_slices_do_not_override_core_ones(self):
        mapper = make_slice_mapper(
            lambda t: "faq",
            extra=lambda r: {"tenant": r.tenant, "intent": "hacked", "empty": ""},
        )
        slices = mapper(LadderRequest("x", tenant="acme"))
        assert slices["tenant"] == "acme"
        assert slices[DIM_INTENT] == "faq"
        assert "empty" not in slices

    def test_extra_failure_is_not_fatal(self):
        def boom(request):
            raise RuntimeError("x")

        slices = make_slice_mapper(lambda t: "faq", extra=boom)(LadderRequest("x"))
        assert slices[DIM_INTENT] == "faq"

    def test_validation(self):
        with pytest.raises(ValueError):
            make_slice_mapper(default_risk=" ")
        with pytest.raises(ValueError):
            make_slice_mapper(risk_by_intent={"tariff": ""})
        with pytest.raises(ValueError):
            make_slice_mapper(risk_by_intent={"": "high"})

    def test_mapper_does_not_share_state_between_calls(self):
        mapper = make_slice_mapper(lambda t: "faq")
        first = mapper(LadderRequest("a"))
        first["intent"] = "mutated"
        assert mapper(LadderRequest("b"))[DIM_INTENT] == "faq"


def fake_step(name: str, level: int, kind: str = KIND_MODEL):
    return SimpleNamespace(name=name, level=level, kind=kind)


def mapper_by_prompt():
    return lambda request: slices_of(request.prompt)


@pytest.mark.unit
class TestQualityFilter:
    def test_primary_and_template_are_never_filtered(self):
        flt = make_quality_filter(default_matrix(), mapper_by_prompt())
        request = LadderRequest("refund")
        assert flt(fake_step("primary", LEVEL_PRIMARY), request) is None
        assert flt(fake_step("template", LEVEL_TEMPLATE, KIND_TEMPLATE), request) is None

    def test_skip_codes_for_fallback_steps(self):
        flt = make_quality_filter(default_matrix(), mapper_by_prompt())
        assert flt(fake_step("local", LEVEL_LOCAL), LadderRequest("tariff")) == SKIP_QUALITY
        assert flt(fake_step("local", LEVEL_LOCAL), LadderRequest("faq")) is None
        assert flt(fake_step("alt_model", LEVEL_ALT_MODEL), LadderRequest("tariff")) is None
        assert flt(fake_step("alt_model", LEVEL_ALT_MODEL), LadderRequest("refund")) == SKIP_QUALITY

    def test_step_without_evaluation_is_skipped(self):
        flt = make_quality_filter(default_matrix(), mapper_by_prompt())
        assert flt(fake_step("cache", 3, "cache"), LadderRequest("faq")) == SKIP_UNEVALUATED

    def test_exemptions_are_configurable(self):
        flt = make_quality_filter(default_matrix(), mapper_by_prompt(), exempt_levels=(LEVEL_PRIMARY, LEVEL_LOCAL))
        assert flt(fake_step("local", LEVEL_LOCAL), LadderRequest("tariff")) is None
        flt2 = make_quality_filter(default_matrix(), mapper_by_prompt(), exempt_kinds=())
        assert flt2(fake_step("template", LEVEL_TEMPLATE, KIND_TEMPLATE), LadderRequest("faq")) == SKIP_UNEVALUATED

    def test_mapper_failure_is_conservative(self):
        def boom(request):
            raise RuntimeError("x")

        flt = make_quality_filter(default_matrix(), boom)
        assert flt(fake_step("local", LEVEL_LOCAL), LadderRequest("faq")) == SKIP_UNPROVEN


def build_ladder(calls: list[str], *, alt_fails: bool = False) -> DegradationLadder:
    def runner(name: str, fails: bool = False):
        async def run(request, timeout_s):
            calls.append(name)
            if fails:
                raise RuntimeError(f"{name} down")
            return StepOutput(f"ответ {name}")

        return run

    steps = [
        Step("primary", KIND_MODEL, LEVEL_PRIMARY, runner("primary", True), min_s=0.5),
        Step("alt_model", KIND_MODEL, LEVEL_ALT_MODEL, runner("alt_model", alt_fails), min_s=0.5),
        Step("local", KIND_MODEL, LEVEL_LOCAL, runner("local"), min_s=0.5, personal_data_ok=True),
        template_step({}, "Сейчас не могу ответить, оператор свяжется с вами", notice="честный отказ"),
    ]
    ladder = DegradationLadder(steps, remaining=lambda: None)
    ladder.add_filter(make_quality_filter(default_matrix(), mapper_by_prompt()))
    return ladder


@pytest.mark.unit
class TestWithLadder:
    """Нужна готовая лестница из урока 4.1 (app/reliability/degradation.py)."""

    def test_good_slice_gets_allowed_fallback(self):
        calls: list[str] = []
        answer = run_virtual(build_ladder(calls).answer(LadderRequest("tariff")))
        assert answer.step == "alt_model"
        assert calls == ["primary", "alt_model"]

    def test_filter_skips_local_model_for_tariff_when_alt_is_down(self):
        calls: list[str] = []
        answer = run_virtual(build_ladder(calls, alt_fails=True).answer(LadderRequest("tariff")))
        # локальная модель на тарифах давала 54%: честный отказ лучше
        assert answer.step == "template"
        assert calls == ["primary", "alt_model"]
        by_step = {a.step: a for a in answer.attempts}
        assert by_step["local"].outcome == ATTEMPT_SKIPPED and by_step["local"].code == SKIP_QUALITY
        assert by_step["alt_model"].outcome == ATTEMPT_ERROR

    def test_faq_still_uses_local_model(self):
        calls: list[str] = []
        answer = run_virtual(build_ladder(calls, alt_fails=True).answer(LadderRequest("faq")))
        assert answer.step == "local" and answer.level == LEVEL_LOCAL
        assert [a.outcome for a in answer.attempts] == [ATTEMPT_ERROR, ATTEMPT_ERROR, ATTEMPT_ANSWERED]

    def test_plan_marks_denied_steps(self):
        plan = build_ladder([]).plan(LadderRequest("refund"))
        skips = {entry.step.name: entry.skip for entry in plan}
        assert skips == {"primary": None, "alt_model": SKIP_QUALITY, "local": SKIP_QUALITY, "template": None}


@pytest.mark.unit
class TestFallbackPlan:
    def test_fallback_when_something_is_allowed(self):
        plan = plan_fallback(default_matrix(), slices_of("tariff"), ["alt_model", "local"])
        assert isinstance(plan, FallbackPlan)
        assert plan.allowed == ("alt_model",)
        assert plan.denied == {"local": SKIP_QUALITY}
        assert plan.action == ACTION_FALLBACK
        assert plan.escalation_risk == 0.0

    def test_refusal_for_ordinary_slice_without_fallback(self):
        plan = plan_fallback(default_matrix(), slices_of("tariff"), ["local"])
        assert plan.allowed == ()
        assert plan.action == ACTION_REFUSE
        assert plan.escalation_risk == 0.0

    def test_escalation_for_high_risk_slice_without_fallback(self):
        plan = plan_fallback(default_matrix(), slices_of("refund"), ["alt_model", "local"])
        assert plan.allowed == ()
        assert plan.action == ACTION_ESCALATE
        assert plan.escalation_risk == 1.0
        assert plan.denied == {"alt_model": SKIP_QUALITY, "local": SKIP_QUALITY}

    def test_candidates_are_deduplicated_and_order_is_kept(self):
        plan = plan_fallback(default_matrix(), slices_of("faq"), ["local", "alt_model", "local"])
        assert plan.allowed == ("local", "alt_model")

    def test_unevaluated_candidate_is_denied_with_code(self):
        plan = plan_fallback(default_matrix(), slices_of("faq"), ["cache", "local"])
        assert plan.allowed == ("local",)
        assert plan.denied == {"cache": SKIP_UNEVALUATED}

    def test_no_fallback_action_follows_policy(self):
        policy = QualityPolicy(escalate_slices=frozenset({("intent", "contract")}))
        assert no_fallback_action({"intent": "contract", "risk": "low"}, policy) == ACTION_ESCALATE
        assert no_fallback_action({"intent": "refund", "risk": "high"}, policy) == ACTION_REFUSE
        assert no_fallback_action({"risk": "high"}, QualityPolicy()) == ACTION_ESCALATE
        assert no_fallback_action({}, QualityPolicy(escalate_slices=frozenset())) == ACTION_REFUSE

    def test_plan_keeps_slices(self):
        plan = plan_fallback(default_matrix(), {"intent": "faq", "risk": "low", "complexity": "simple"}, ["local"])
        assert plan.slices["intent"] == "faq"


def traffic_sample() -> list[dict[str, str]]:
    sample = []
    for intent, count in [("tariff", 30), ("refund", 10), ("faq", 40), ("order_status", 15)]:
        sample.extend(dict(slices_of(intent)) for _ in range(count))
    sample.extend({"intent": "warranty", "risk": "medium", "complexity": "simple"} for _ in range(5))
    return sample


@pytest.mark.unit
class TestCoverage:
    def test_when_primary_is_down_and_both_fallbacks_work(self):
        report = coverage_report(default_matrix(), traffic_sample(), ["alt_model", "local"])
        assert report.total == 100
        # alt_model допустим на тарифах, FAQ и статусе заказа: 30 + 40 + 15
        assert report.covered_share == pytest.approx(0.85)
        assert report.uncovered_share == pytest.approx(0.15)
        assert report.by_step["alt_model"] == pytest.approx(0.85)
        assert report.by_step["local"] == pytest.approx(0.55)
        assert report.share_of(ACTION_ESCALATE) == pytest.approx(0.10)  # возвраты
        assert report.share_of(ACTION_REFUSE) == pytest.approx(0.05)    # неизвестное намерение
        assert report.share_of(ACTION_FALLBACK) == pytest.approx(0.85)

    def test_when_provider_account_is_down_only_local_remains(self):
        report = coverage_report(default_matrix(), traffic_sample(), ["local"])
        # локальная допустима только на FAQ и статусе заказа: 40 + 15
        assert report.covered_share == pytest.approx(0.55)
        uncovered = {dict(g.profile)[DIM_INTENT]: g for g in report.uncovered()}
        assert set(uncovered) == {"tariff", "refund", "warranty"}
        assert uncovered["tariff"].action == ACTION_REFUSE
        assert uncovered["refund"].action == ACTION_ESCALATE
        assert uncovered["warranty"].action == ACTION_REFUSE
        assert uncovered["tariff"].count == 30 and uncovered["tariff"].share == pytest.approx(0.3)

    def test_groups_are_sorted_by_traffic_and_profile_uses_matrix_dimensions(self):
        report = coverage_report(default_matrix(), traffic_sample(), ["local"])
        counts = [g.count for g in report.groups]
        assert counts == sorted(counts, reverse=True)
        assert report.groups[0].profile == (("complexity", "simple"), ("intent", "faq"), ("risk", "low"))
        assert sum(counts) == 100

    def test_missing_dimension_in_traffic_means_unknown(self):
        report = coverage_report(default_matrix(), [{"intent": "faq"}], ["local"])
        assert report.covered_share == 0.0
        assert report.groups[0].profile == (("complexity", UNKNOWN_SLICE), ("intent", "faq"), ("risk", UNKNOWN_SLICE))

    def test_traffic_can_be_a_generator(self):
        report = coverage_report(default_matrix(), (s for s in traffic_sample()), ["alt_model"])
        assert report.total == 100

    def test_without_candidates_nothing_is_covered(self):
        report = coverage_report(default_matrix(), traffic_sample(), [])
        assert report.covered_share == 0.0
        assert report.by_step == {}

    def test_empty_traffic_is_rejected(self):
        with pytest.raises(ValueError):
            coverage_report(default_matrix(), [], ["local"])

    def test_stricter_policy_leaves_more_traffic_uncovered(self):
        strict = default_matrix(QualityPolicy(threshold=0.9))
        loose = default_matrix()
        s = coverage_report(strict, traffic_sample(), ["alt_model", "local"]).uncovered_share
        l = coverage_report(loose, traffic_sample(), ["alt_model", "local"]).uncovered_share
        assert s > l


@pytest.mark.integration
class TestWithCourse8Types:
    """Проверка на настоящих EvalRun/CaseResult/EvalCase курса 8: нужны выполненные задания урока 1.1 курса 8."""

    def test_real_eval_run_is_accepted(self):
        pytest.importorskip("app.evaluation.cases")
        from app.evaluation.cases import CaseResult, EvalCase, EvalRun, SystemVersion

        if CaseResult(case_id="probe").passed is not True:
            pytest.skip("CaseResult.passed ещё не реализован (урок 1.1 курса 8)")

        cases = [EvalCase(case_id=f"c{i}", input=f"q{i}", slices={"intent": "tariff"}) for i in range(40)]
        results = tuple(CaseResult(case_id=f"c{i}", error="" if i < 30 else "boom") for i in range(40))
        run = EvalRun("r1", SystemVersion("p1", "small-local"), "ds1", results)
        report = rate_step("local", run, cases)
        assert report.overall.n == 40 and report.overall.passed == 30
        assert report.get("intent", "tariff").rate == pytest.approx(0.75)
