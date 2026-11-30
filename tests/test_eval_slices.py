from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from app.evaluation.cases import CaseResult, EvalCase, EvalRun, MetricScore, SystemVersion
from app.evaluation.slices import (
    DEFAULT_MIN_CASES_BY_RISK,
    UNKNOWN_SLICE,
    build_coverage_matrix,
    label_cases,
    min_cases_for_halfwidth,
    reweighted_score,
    slice_report,
    traffic_from_texts,
    wilson_interval,
)

RISKS = {"refund": "high", "faq": "low"}


class FakeClassifier:
    """Скриптованный классификатор: слово в тексте -> намерение. Считает вызовы."""

    def __init__(self, table=None, complexity="simple", fail_on=None):
        self.table = table or {"возврат": "refund", "тариф": "tariff", "статус": "faq"}
        self.complexity = complexity
        self.fail_on = fail_on
        self.calls: list[str] = []

    def predict(self, text: str):
        self.calls.append(text)
        if self.fail_on and self.fail_on in text:
            raise RuntimeError("model is down")
        for word, intent in self.table.items():
            if word in text:
                return SimpleNamespace(intent=intent, complexity=self.complexity)
        return SimpleNamespace(intent=None, complexity=self.complexity)


def case(cid: str, text: str = "вопрос", **slices) -> EvalCase:
    return EvalCase(case_id=cid, input=text, slices=slices)


def result(cid: str, ok: bool = True, *, error: str = "", faith: float | None = None) -> CaseResult:
    scores = [MetricScore("correct", 1.0 if ok else 0.0, passed=ok)]
    if faith is not None:
        scores.append(MetricScore("faithfulness", faith))
    if error:
        # упавший кейс может оставить частичные оценки: в средние они попадать не должны
        return CaseResult(cid, error=error, scores=(MetricScore("faithfulness", 0.0), MetricScore("correct", 0.0)))
    return CaseResult(cid, output="ответ", scores=tuple(scores))


def make_run(results, run_id="r1") -> EvalRun:
    return EvalRun(run_id, SystemVersion("p1", "m1"), "ds-1", tuple(results))


def sliced(prefix: str, n: int, **slices) -> list[EvalCase]:
    return [case(f"{prefix}-{i}", **slices) for i in range(n)]


# ---------------------------------------------------------------- статистика


@pytest.mark.unit
class TestStats:
    def test_wilson_known_values(self):
        low, high = wilson_interval(7, 9)
        assert low == pytest.approx(0.453, abs=0.002)
        assert high == pytest.approx(0.937, abs=0.002)
        low, high = wilson_interval(42, 60)
        assert (low, high) == pytest.approx((0.575, 0.801), abs=0.002)

    def test_wilson_edges(self):
        assert wilson_interval(0, 0) == (0.0, 1.0)
        low, high = wilson_interval(10, 10)
        assert high == 1.0 and 0.6 < low < 1.0
        low, high = wilson_interval(0, 10)
        assert low == 0.0 and 0.0 < high < 0.4

    def test_wilson_narrows_with_n(self):
        w9 = wilson_interval(7, 9)
        w90 = wilson_interval(70, 90)
        assert (w90[1] - w90[0]) < (w9[1] - w9[0])

    @pytest.mark.parametrize("args", [(-1, 5), (6, 5), (1, -1)])
    def test_wilson_validation(self, args):
        with pytest.raises(ValueError):
            wilson_interval(*args)
        with pytest.raises(ValueError):
            wilson_interval(1, 2, z=0)

    def test_min_cases_values(self):
        assert min_cases_for_halfwidth(0.10) == 62
        assert min_cases_for_halfwidth(0.15) == 28
        assert min_cases_for_halfwidth(0.20) == 16
        assert min_cases_for_halfwidth(0.05) == 246
        assert min_cases_for_halfwidth(0.10, p=0.5) == 97

    def test_min_cases_grows_as_halfwidth_shrinks(self):
        assert min_cases_for_halfwidth(0.05) > min_cases_for_halfwidth(0.10) > min_cases_for_halfwidth(0.20)

    def test_min_cases_exact_boundary_not_inflated(self):
        # z=2, p=0.5, h=0.1 -> ровно 100, а не 101 из-за плавающей точки
        assert min_cases_for_halfwidth(0.1, p=0.5, z=2.0) == 100

    @pytest.mark.parametrize("kwargs", [{"half_width": 0}, {"half_width": 1}, {"half_width": 0.1, "p": 0},
                                        {"half_width": 0.1, "p": 1}, {"half_width": 0.1, "z": 0}])
    def test_min_cases_validation(self, kwargs):
        with pytest.raises(ValueError):
            min_cases_for_halfwidth(**kwargs)


# ---------------------------------------------------------------- разметка


@pytest.mark.unit
class TestLabelCases:
    def test_labels_intent_complexity_risk(self):
        out = label_cases([case("a", "Хочу возврат"), case("b", "Какой статус")], FakeClassifier(),
                          risk_by_intent=RISKS)
        assert out[0].slices == {"intent": "refund", "complexity": "simple", "risk": "high"}
        assert out[1].slices["intent"] == "faq" and out[1].slices["risk"] == "low"

    def test_does_not_mutate_input_and_keeps_order(self):
        src = [case("a", "возврат"), case("b", "статус"), case("c", "возврат")]
        out = label_cases(src, FakeClassifier(), risk_by_intent=RISKS)
        assert [c.case_id for c in out] == ["a", "b", "c"]
        assert all(dict(c.slices) == {} for c in src)
        assert out[0] is not src[0]

    def test_manual_labels_win_and_classifier_not_called(self):
        clf = FakeClassifier()
        src = case("a", "возврат", intent="contract", risk="low")
        out = label_cases([src], clf, risk_by_intent=RISKS)
        assert clf.calls == []
        assert out[0].slices == {"intent": "contract", "risk": "low"}

    def test_manual_intent_gets_missing_risk(self):
        out = label_cases([case("a", "x", intent="refund")], FakeClassifier(), risk_by_intent=RISKS)
        assert out[0].slices == {"intent": "refund", "risk": "high"}

    def test_overwrite_replaces_but_keeps_other_slices(self):
        src = case("a", "возврат", intent="faq", risk="low", tenant="acme")
        out = label_cases([src], FakeClassifier(), risk_by_intent=RISKS, overwrite=True)
        assert out[0].slices["intent"] == "refund"
        assert out[0].slices["risk"] == "high"
        assert out[0].slices["tenant"] == "acme"

    def test_unknown_intent_gets_default_risk(self):
        out = label_cases([case("a", "что-то странное")], FakeClassifier(), risk_by_intent=RISKS,
                          default_risk="high")
        assert out[0].slices["intent"] == UNKNOWN_SLICE
        assert out[0].slices["risk"] == "high"

    def test_classifier_failure_does_not_lose_case(self):
        clf = FakeClassifier(fail_on="сломай")
        out = label_cases([case("a", "сломай возврат"), case("b", "возврат")], clf, risk_by_intent=RISKS)
        assert out[0].slices["intent"] == UNKNOWN_SLICE
        assert out[1].slices["intent"] == "refund"

    def test_no_complexity_when_absent(self):
        clf = FakeClassifier()
        clf.predict = lambda text: SimpleNamespace(intent="faq")
        out = label_cases([case("a")], clf, risk_by_intent=RISKS)
        assert "complexity" not in out[0].slices

    def test_extra_slices(self):
        def extra(c: EvalCase):
            return {"language": "ru" if "ё" in c.input or "а" in c.input else "en", "intent": "ignored"}

        out = label_cases([case("a", "возврат")], FakeClassifier(), risk_by_intent=RISKS, extra=extra)
        assert out[0].slices["language"] == "ru"
        assert out[0].slices["intent"] == "refund"  # extra не перезаписывает без overwrite

    def test_validation(self):
        with pytest.raises(ValueError):
            label_cases([case("a")], FakeClassifier(), default_risk=" ")
        with pytest.raises(ValueError):
            label_cases([case("a")], FakeClassifier(), risk_by_intent={"refund": ""})

    def test_traffic_from_texts(self):
        texts = ["возврат"] * 3 + ["статус"] * 6 + ["непонятно"]
        traffic = traffic_from_texts(texts, FakeClassifier(), risk_by_intent=RISKS)
        assert traffic == pytest.approx({("faq", "low"): 0.6, ("refund", "high"): 0.3, ("unknown", "medium"): 0.1})
        assert list(traffic) == sorted(traffic)
        assert sum(traffic.values()) == pytest.approx(1.0)
        assert traffic_from_texts([], FakeClassifier()) == {}


# ---------------------------------------------------------------- матрица покрытия


def story_cases():
    cases = []
    spec = [("order_status", "low", 50), ("faq", "low", 36), ("tariff", "medium", 36),
            ("refund", "high", 9), ("refund", "medium", 12), ("contract", "high", 7)]
    for intent, risk, n in spec:
        cases += sliced(f"{intent}-{risk}", n, intent=intent, risk=risk)
    return cases


STORY_TRAFFIC = {("order_status", "low"): 0.34, ("faq", "low"): 0.22, ("tariff", "medium"): 0.20,
                 ("refund", "high"): 0.06, ("refund", "medium"): 0.05, ("contract", "high"): 0.03,
                 ("unknown", "medium"): 0.10}


@pytest.mark.unit
class TestCoverageMatrix:
    def test_story_matrix(self):
        m = build_coverage_matrix(story_cases(), STORY_TRAFFIC)
        assert m.total_cases == 150
        refund = m.get("refund", "high")
        assert (refund.cases, refund.required, refund.deficit) == (9, 60, 51)
        assert refund.undercovered
        assert refund.case_share == pytest.approx(0.06)
        assert not m.get("order_status", "low").undercovered
        assert m.get("order_status", "low").deficit == 0

    def test_undercovered_order_and_shares(self):
        m = build_coverage_matrix(story_cases(), STORY_TRAFFIC)
        keys = [(c.intent, c.risk) for c in m.undercovered()]
        assert keys == [("unknown", "medium"), ("refund", "high"), ("refund", "medium"), ("contract", "high")]
        assert m.uncovered_traffic_share == pytest.approx(0.24)
        assert m.empty_traffic_share == pytest.approx(0.10)

    def test_cell_with_traffic_but_no_cases_is_present(self):
        m = build_coverage_matrix(story_cases(), STORY_TRAFFIC)
        cell = m.get("unknown", "medium")
        assert cell is not None and cell.cases == 0 and cell.deficit == 30

    def test_cell_with_cases_but_no_traffic_requires_nothing(self):
        cases = sliced("x", 3, intent="legacy", risk="high")
        m = build_coverage_matrix(cases, {("faq", "low"): 1.0})
        cell = m.get("legacy", "high")
        assert cell.cases == 3 and cell.traffic_share == 0.0 and cell.required == 0 and not cell.undercovered

    def test_counts_are_normalized(self):
        a = build_coverage_matrix(story_cases(), STORY_TRAFFIC)
        b = build_coverage_matrix(story_cases(), {k: v * 1000 for k, v in STORY_TRAFFIC.items()})
        assert [c.traffic_share for c in a.cells] == pytest.approx([c.traffic_share for c in b.cells])
        assert sum(c.traffic_share for c in b.cells) == pytest.approx(1.0)

    def test_min_traffic_share_ignores_tail(self):
        m = build_coverage_matrix(story_cases(), STORY_TRAFFIC, min_traffic_share=0.04)
        assert m.get("contract", "high").required == 0
        assert m.get("refund", "high").required == 60

    def test_custom_limits_and_unknown_risk_is_strict(self):
        cases = sliced("a", 5, intent="x", risk="critical")
        m = build_coverage_matrix(cases, {("x", "critical"): 1.0}, min_cases_by_risk={"high": 40, "low": 10})
        assert m.get("x", "critical").required == 40

    def test_missing_slices_count_as_unknown(self):
        m = build_coverage_matrix([case("a")], {("unknown", "unknown"): 1.0})
        assert m.get("unknown", "unknown").cases == 1

    def test_empty_inputs(self):
        m = build_coverage_matrix([], {})
        assert m.cells == () and m.total_cases == 0 and m.undercovered() == []
        m = build_coverage_matrix([], {("faq", "low"): 1.0})
        assert m.get("faq", "low").case_share == 0.0

    @pytest.mark.parametrize("traffic", [{("faq",): 1.0}, {("faq", ""): 1.0}, {("faq", "low"): -1.0},
                                         {("faq", "low"): float("nan")}, {("faq", "low"): 0.0}])
    def test_traffic_validation(self, traffic):
        with pytest.raises(ValueError):
            build_coverage_matrix([], traffic)

    def test_limit_validation(self):
        with pytest.raises(ValueError):
            build_coverage_matrix([], {}, min_cases_by_risk={})
        with pytest.raises(ValueError):
            build_coverage_matrix([], {}, min_cases_by_risk={"high": 0})
        with pytest.raises(ValueError):
            build_coverage_matrix([], {}, min_traffic_share=1.0)

    def test_default_limits_constant(self):
        assert dict(DEFAULT_MIN_CASES_BY_RISK) == {"high": 60, "medium": 30, "low": 15}


# ---------------------------------------------------------------- отчёт по срезам


def simpson_setup(old_ok: dict[str, tuple[int, int]], name="A"):
    """old_ok: срез -> (пройдено, всего). Возвращает (cases, run)."""
    cases, results = [], []
    for value, (ok, total) in old_ok.items():
        for i in range(total):
            cid = f"{name}-{value}-{i}"
            cases.append(case(cid, intent=value))
            results.append(result(cid, ok=i < ok))
    return cases, make_run(results)


@pytest.mark.unit
class TestSliceReport:
    def test_basic_counts_and_ci(self):
        cases = sliced("r", 9, intent="refund", risk="high") + sliced("f", 21, intent="faq", risk="low")
        results = [result(f"r-{i}", ok=i < 7) for i in range(9)] + [result(f"f-{i}") for i in range(21)]
        rep = slice_report(make_run(results), cases, min_cases=10)
        refund = rep.get("intent", "refund")
        assert (refund.n, refund.n_passed, refund.n_errors) == (9, 7, 0)
        assert refund.pass_rate == pytest.approx(7 / 9)
        assert (refund.ci_low, refund.ci_high) == pytest.approx((0.453, 0.937), abs=0.002)
        assert not refund.reliable and rep.get("intent", "faq").reliable
        assert rep.overall.n == 30 and rep.overall.pass_rate == pytest.approx(28 / 30)
        assert (rep.overall.dimension, rep.overall.value) == ("all", "*")

    def test_dimensions_and_value_order(self):
        cases = [case("a", intent="refund", risk="high"), case("b", intent="faq", risk="low"),
                 case("c", intent="faq", risk="low")]
        rep = slice_report(make_run([result("a"), result("b"), result("c")]), cases, ("intent", "risk"))
        assert list(rep.slices) == ["intent", "risk"]
        assert [s.value for s in rep.slices["intent"]] == ["faq", "refund"]
        assert rep.get("risk", "low").n == 2
        assert rep.get("risk", "nope") is None and rep.get("nodim", "x") is None

    def test_missing_dimension_value_is_unknown(self):
        rep = slice_report(make_run([result("a")]), [case("a")], ("tenant",))
        assert rep.get("tenant", UNKNOWN_SLICE).n == 1

    def test_errors_are_failures_and_do_not_dilute_metrics(self):
        cases = [case(f"c{i}", intent="faq") for i in range(4)]
        results = [result("c0", faith=0.8), result("c1", faith=0.6), result("c2", error="timeout"),
                   result("c3", ok=False, faith=1.0)]
        stats = slice_report(make_run(results), cases, ("intent",)).get("intent", "faq")
        assert stats.n == 4 and stats.n_errors == 1 and stats.n_passed == 2
        assert stats.pass_rate == 0.5
        assert stats.metric_means["faithfulness"] == pytest.approx((0.8 + 0.6 + 1.0) / 3)
        assert stats.metric_means["correct"] == pytest.approx(2 / 3)
        assert list(stats.metric_means) == sorted(stats.metric_means)

    def test_metric_means_are_read_only(self):
        stats = slice_report(make_run([result("a", faith=0.5)]), [case("a")], ("intent",)).overall
        with pytest.raises(TypeError):
            stats.metric_means["x"] = 1.0  # type: ignore[index]

    def test_missing_results(self):
        cases = [case("a", intent="faq"), case("b", intent="refund"), case("c", intent="faq")]
        rep = slice_report(make_run([result("a")]), cases, ("intent",))
        assert rep.missing_case_ids == ("b", "c")
        assert rep.get("intent", "refund").n == 0
        assert rep.get("intent", "refund").pass_rate == 0.0
        assert (rep.get("intent", "refund").ci_low, rep.get("intent", "refund").ci_high) == (0.0, 1.0)
        assert rep.get("intent", "faq").n == 1
        assert rep.overall.n == 1

    def test_undercovered_list(self):
        cases = sliced("a", 5, intent="a") + sliced("b", 40, intent="b") + sliced("c", 2, intent="c")
        run = make_run([result(c.case_id) for c in cases if not c.case_id.startswith("c-")])
        rep = slice_report(run, cases, ("intent",), min_cases=30)
        assert [(s.value, s.n) for s in rep.undercovered()] == [("c", 0), ("a", 5)]

    def test_unknown_result_and_duplicate_case(self):
        with pytest.raises(ValueError):
            slice_report(make_run([result("zzz")]), [case("a")])
        with pytest.raises(ValueError):
            slice_report(make_run([]), [case("a"), case("a")])

    def test_validation(self):
        with pytest.raises(ValueError):
            slice_report(make_run([]), [], min_cases=0)
        with pytest.raises(ValueError):
            slice_report(make_run([]), [], dimensions=())
        with pytest.raises(ValueError):
            slice_report(make_run([]), [], dimensions=("",))

    def test_empty_run(self):
        rep = slice_report(make_run([]), [])
        assert rep.overall.n == 0 and rep.slices["intent"] == () and rep.undercovered() == []

    def test_works_with_labeled_cases_end_to_end(self):
        raw = [case("a", "возврат денег"), case("b", "статус заказа"), case("c", "возврат товара")]
        labeled = label_cases(raw, FakeClassifier(), risk_by_intent=RISKS)
        rep = slice_report(make_run([result("a", ok=False), result("b"), result("c")]), labeled, ("intent", "risk"))
        assert rep.get("intent", "refund").pass_rate == 0.5
        assert rep.get("risk", "high").n == 2


# ---------------------------------------------------------------- парадокс Симпсона


@pytest.mark.unit
class TestSimpson:
    def test_aggregate_improves_while_every_slice_gets_worse(self):
        cases_a, run_a = simpson_setup({"easy": (45, 50), "hard": (90, 150)}, "A")
        cases_b, run_b = simpson_setup({"easy": (210, 240), "hard": (30, 60)}, "B")
        a = slice_report(run_a, cases_a, ("intent",), min_cases=10)
        b = slice_report(run_b, cases_b, ("intent",), min_cases=10)
        assert a.overall.pass_rate == pytest.approx(0.675)
        assert b.overall.pass_rate == pytest.approx(0.80)
        assert b.get("intent", "easy").pass_rate < a.get("intent", "easy").pass_rate
        assert b.get("intent", "hard").pass_rate < a.get("intent", "hard").pass_rate

    def test_reweighting_to_traffic_removes_the_reversal(self):
        cases_a, run_a = simpson_setup({"easy": (45, 50), "hard": (90, 150)}, "A")
        cases_b, run_b = simpson_setup({"easy": (210, 240), "hard": (30, 60)}, "B")
        traffic = {"easy": 70, "hard": 30}
        a = reweighted_score(slice_report(run_a, cases_a, ("intent",)), "intent", traffic)
        b = reweighted_score(slice_report(run_b, cases_b, ("intent",)), "intent", traffic)
        assert a.value == pytest.approx(0.81)
        assert b.value == pytest.approx(0.7625)
        assert a.value > b.value
        assert a.covered_share == pytest.approx(1.0) and a.used_slices == ("easy", "hard")


@pytest.mark.unit
class TestReweightedScore:
    def _report(self):
        cases = ([case(f"f{i}", intent="faq") for i in range(4)] + [case(f"r{i}", intent="refund") for i in range(4)]
                 + [case("e0", intent="empty")])
        results = ([result(f"f{i}", faith=0.9) for i in range(4)]
                   + [result(f"r{i}", ok=i < 2, faith=0.5) for i in range(4)])
        return slice_report(make_run(results), cases, ("intent",))

    def test_pass_rate_and_metric(self):
        rep = self._report()
        assert reweighted_score(rep, "intent", {"faq": 0.5, "refund": 0.5}).value == pytest.approx(0.75)
        assert reweighted_score(rep, "intent", {"faq": 0.5, "refund": 0.5}, metric="faithfulness").value == \
            pytest.approx(0.7)

    def test_skips_empty_and_absent_slices(self):
        rep = self._report()
        out = reweighted_score(rep, "intent", {"faq": 6, "refund": 2, "empty": 1, "ghost": 1})
        assert out.used_slices == ("faq", "refund")
        assert out.covered_share == pytest.approx(0.8)
        assert out.value == pytest.approx((6 * 1.0 + 2 * 0.5) / 8)

    def test_no_coverage_gives_zero(self):
        out = reweighted_score(self._report(), "intent", {"ghost": 1.0})
        assert out.value == 0.0 and out.covered_share == 0.0 and out.used_slices == ()

    def test_metric_missing_in_slice_is_skipped(self):
        rep = slice_report(make_run([result("a", faith=0.4), result("b")]),
                           [case("a", intent="x"), case("b", intent="y")], ("intent",))
        out = reweighted_score(rep, "intent", {"x": 1, "y": 1}, metric="faithfulness")
        assert out.used_slices == ("x",) and out.value == pytest.approx(0.4) and out.covered_share == 0.5

    @pytest.mark.parametrize("dimension,traffic", [("nodim", {"faq": 1}), ("intent", {}), ("intent", {"faq": 0}),
                                                   ("intent", {"faq": -1}), ("intent", {"faq": math.inf})])
    def test_validation(self, dimension, traffic):
        with pytest.raises(ValueError):
            reweighted_score(self._report(), dimension, traffic)


@pytest.mark.unit
def test_release_blocking_idea_with_story_numbers():
    """Среднее выросло, критичный срез упал: сравнение по срезам ловит то, что пропустило среднее."""
    cases = sliced("r", 9, intent="refund") + sliced("o", 141, intent="other")
    old = make_run([result(c.case_id, faith=0.84 if c.slices["intent"] == "refund" else 0.86) for c in cases], "old")
    new = make_run([result(c.case_id, faith=0.61 if c.slices["intent"] == "refund" else 0.896) for c in cases], "new")
    old_rep, new_rep = (slice_report(r, cases, ("intent",)) for r in (old, new))
    assert new_rep.overall.metric_means["faithfulness"] > old_rep.overall.metric_means["faithfulness"]
    drop = (old_rep.get("intent", "refund").metric_means["faithfulness"]
            - new_rep.get("intent", "refund").metric_means["faithfulness"])
    assert drop == pytest.approx(0.23)
