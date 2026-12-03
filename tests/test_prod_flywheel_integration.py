from pathlib import Path

import pytest

from app.evaluation.cases import SystemVersion
from app.flywheel.feedback import RATING_DOWN, RATING_UP, FeedbackEvent
from app.production.flywheel_integration import (
    BLOCK_DIVERGED,
    BLOCK_GOLDEN_INCONCLUSIVE,
    BLOCK_GOLDEN_REGRESSED,
    BLOCK_JUDGE_UNTRUSTED,
    LABELER_HUMAN,
    LABELER_JUDGE,
    ORIGIN_EXPERT,
    ORIGIN_FEEDBACK,
    ORIGIN_SYNTHETIC,
    PROBLEM_BAD_WEEK,
    PROBLEM_JUDGE_WITHOUT_MODEL,
    PROBLEM_NO_GENERATOR,
    PROBLEM_NO_SOURCES,
    PROBLEM_UNKNOWN_LABELER,
    PROBLEM_UNKNOWN_ORIGIN,
    REASON_GAP_EXCEEDED,
    REASON_GOLDEN_TOO_SMALL,
    REASON_INSUFFICIENT_HISTORY,
    REASON_OPPOSITE_TRENDS,
    REJECT_DUPLICATE_ID,
    REJECT_DUPLICATE_QUESTION,
    REJECT_GOLDEN_LEAK,
    REJECT_JUDGE_QUOTA,
    REJECT_SYNTHETIC_QUOTA,
    RISK_DERIVED_FROM_SYSTEM,
    RISK_JUDGE_IS_GENERATOR,
    RISK_JUDGE_SAME_FAMILY,
    SKIP_DUPLICATE_EVENT,
    SKIP_LABEL_REJECTED,
    SKIP_NO_CORRECTION,
    SKIP_NO_QUESTION,
    SKIP_NOT_NEGATIVE,
    VERDICT_DIVERGED,
    VERDICT_INCONCLUSIVE,
    VERDICT_OK,
    AgreementPolicy,
    DivergenceConfig,
    DivergenceReport,
    FlywheelCase,
    LabelVerdict,
    Provenance,
    QuotaPolicy,
    RegressionSet,
    WeeklyMetrics,
    candidates_from_feedback,
    detect_divergence,
    judge_agreement,
    judge_trust_blockers,
    load_control_pairs,
    load_golden_questions,
    normalize_question,
    provenance_problems,
    release_decision,
    self_confirmation_risks,
    simulate_self_confirmation,
    slope,
)

DATA = Path(__file__).resolve().parent.parent / "data"
SYSTEM = "acme-large-2"          # модель, которая отвечает пользователям


def prov(**kw):
    base = dict(
        origin=ORIGIN_FEEDBACK,
        source_ids=("t1",),
        producer_model=SYSTEM,
        generator_model="",
        labeler=LABELER_HUMAN,
        labeler_model="",
        week=1,
    )
    base.update(kw)
    return Provenance(**base)


def case(i, question=None, **kw):
    return FlywheelCase(
        case_id=f"c{i}",
        question=question or f"Вопрос номер {i} про тариф?",
        reference="Эталон",
        slice="tariffs",
        provenance=prov(**kw),
    )


def synthetic(i, **kw):
    base = dict(origin=ORIGIN_SYNTHETIC, source_ids=("chunk-1",), producer_model="", generator_model="other-gen-1")
    base.update(kw)
    return case(i, **base)


def event(i, *, rating=RATING_DOWN, correction="Правильно так", trace="t", user=None, topic="tariffs"):
    return FeedbackEvent(
        event_id=f"e{i}",
        trace_id=f"{trace}{i}",
        request_id=f"r{i}",
        user_hash=user or f"u{i}",
        rating=rating,
        created_at=float(i),
        correction=correction,
        system=SystemVersion("p1", SYSTEM),
        slices={"topic": topic},
    )


class FakeLabeler:
    def __init__(self, valid=True, labeler=LABELER_HUMAN, model=""):
        self.valid, self.labeler, self.model = valid, labeler, model
        self.calls = []

    def label(self, question, correction):
        self.calls.append((question, correction))
        return LabelVerdict(self.valid, self.labeler, self.model)


# ----------------------------------------------------------------------------------------
# Упражнение 1
# ----------------------------------------------------------------------------------------


@pytest.mark.unit
class TestProvenanceProblems:
    def test_clean_provenance(self):
        assert provenance_problems(prov()) == ()
        assert provenance_problems(prov(origin=ORIGIN_EXPERT, source_ids=())) == ()

    def test_unknown_origin_and_labeler(self):
        assert provenance_problems(prov(origin="scraped")) == (PROBLEM_UNKNOWN_ORIGIN,)
        assert provenance_problems(prov(labeler="robot")) == (PROBLEM_UNKNOWN_LABELER,)

    def test_sources_required_for_feedback_and_synthetic_only(self):
        assert provenance_problems(prov(source_ids=())) == (PROBLEM_NO_SOURCES,)
        assert PROBLEM_NO_SOURCES in provenance_problems(prov(origin=ORIGIN_SYNTHETIC, source_ids=(), generator_model="g-1"))
        assert provenance_problems(prov(origin=ORIGIN_EXPERT, source_ids=())) == ()

    def test_synthetic_needs_generator(self):
        assert provenance_problems(prov(origin=ORIGIN_SYNTHETIC, generator_model="  ")) == (PROBLEM_NO_GENERATOR,)

    def test_judge_needs_model(self):
        assert provenance_problems(prov(labeler=LABELER_JUDGE, labeler_model=" ")) == (PROBLEM_JUDGE_WITHOUT_MODEL,)
        assert provenance_problems(prov(labeler=LABELER_JUDGE, labeler_model="j-1")) == ()

    def test_bad_week_and_order(self):
        assert provenance_problems(prov(week=-1)) == (PROBLEM_BAD_WEEK,)
        everything = prov(origin="x", source_ids=(), labeler="y", week=-3)
        assert provenance_problems(everything) == (PROBLEM_UNKNOWN_ORIGIN, PROBLEM_UNKNOWN_LABELER, PROBLEM_BAD_WEEK)
        multi = prov(origin=ORIGIN_SYNTHETIC, source_ids=(), generator_model="", labeler=LABELER_JUDGE, labeler_model="")
        assert provenance_problems(multi) == (PROBLEM_NO_SOURCES, PROBLEM_NO_GENERATOR, PROBLEM_JUDGE_WITHOUT_MODEL)


@pytest.mark.unit
class TestSelfConfirmationRisks:
    def test_human_labeled_feedback_has_no_risks(self):
        assert self_confirmation_risks(case(1), SYSTEM) == ()

    def test_judge_from_system_family(self):
        c = case(1, labeler=LABELER_JUDGE, labeler_model="Acme-Small-1")
        assert self_confirmation_risks(c, SYSTEM) == (RISK_JUDGE_SAME_FAMILY,)

    def test_family_is_not_exact_name(self):
        c = case(1, labeler=LABELER_JUDGE, labeler_model="vendor/acme-mini")
        assert RISK_JUDGE_SAME_FAMILY in self_confirmation_risks(c, "ACME-large-9")

    def test_independent_judge_is_fine_for_feedback(self):
        c = case(1, labeler=LABELER_JUDGE, labeler_model="other-judge-3")
        assert self_confirmation_risks(c, SYSTEM) == ()

    def test_judge_is_generator(self):
        c = synthetic(1, labeler=LABELER_JUDGE, labeler_model="other-judge-3", generator_model="other-gen-1")
        assert self_confirmation_risks(c, SYSTEM) == (RISK_JUDGE_IS_GENERATOR,)

    def test_feedback_case_never_judge_is_generator(self):
        c = case(1, labeler=LABELER_JUDGE, labeler_model="other-j", generator_model="other-g")
        assert self_confirmation_risks(c, SYSTEM) == ()

    def test_derived_from_system_output(self):
        c = synthetic(1, producer_model="acme-large-2")
        assert self_confirmation_risks(c, SYSTEM) == (RISK_DERIVED_FROM_SYSTEM,)

    def test_all_three_in_order(self):
        c = synthetic(1, producer_model=SYSTEM, generator_model="acme-gen", labeler=LABELER_JUDGE, labeler_model="acme-judge")
        assert self_confirmation_risks(c, SYSTEM) == (
            RISK_JUDGE_SAME_FAMILY,
            RISK_JUDGE_IS_GENERATOR,
            RISK_DERIVED_FROM_SYSTEM,
        )

    def test_empty_family_gives_no_risk(self):
        c = synthetic(1, producer_model="", labeler=LABELER_JUDGE, labeler_model="j-1", generator_model="g-1")
        assert self_confirmation_risks(c, "") == ()


@pytest.mark.unit
class TestCandidatesFromFeedback:
    def test_builds_case_with_provenance(self):
        labeler = FakeLabeler(labeler=LABELER_JUDGE, model="other-judge-3")
        ev = event(1, correction="  Верный ответ  ")
        res = candidates_from_feedback([ev], {"t1": "Какая комиссия?"}, labeler=labeler, week=5)
        assert len(res.cases) == 1 and dict(res.skipped) == {}
        c = res.cases[0]
        assert c.case_id == "fb-e1"
        assert (c.question, c.reference, c.slice) == ("Какая комиссия?", "Верный ответ", "tariffs")
        p = c.provenance
        assert (p.origin, p.source_ids, p.producer_model, p.generator_model) == (ORIGIN_FEEDBACK, ("t1", "e1"), SYSTEM, "")
        assert (p.labeler, p.labeler_model, p.week) == (LABELER_JUDGE, "other-judge-3", 5)
        assert labeler.calls == [("Какая комиссия?", "Верный ответ")]

    def test_skip_reasons_and_counts(self):
        events = [
            event(1, rating=RATING_UP),
            event(2, correction="   "),
            event(3),                                  # вопрос неизвестен
            event(4),
            event(5),
        ]
        questions = {"t1": "q1", "t2": "q2", "t4": "q4", "t5": "q5"}
        labeler = FakeLabeler(valid=False)
        res = candidates_from_feedback(events, questions, labeler=labeler, week=1)
        assert res.cases == ()
        assert dict(res.skipped) == {
            SKIP_NOT_NEGATIVE: 1,
            SKIP_NO_CORRECTION: 1,
            SKIP_NO_QUESTION: 1,
            SKIP_LABEL_REJECTED: 2,
        }
        assert len(labeler.calls) == 2

    def test_blank_question_is_missing(self):
        res = candidates_from_feedback([event(1)], {"t1": "  "}, labeler=FakeLabeler(), week=1)
        assert dict(res.skipped) == {SKIP_NO_QUESTION: 1}

    def test_duplicate_event_not_labeled_twice(self):
        e1 = event(1, user="same")
        e2 = FeedbackEvent(**{**e1.__dict__, "event_id": "e1b"})   # тот же trace_id и user_hash
        labeler = FakeLabeler()
        res = candidates_from_feedback([e1, e2], {"t1": "q"}, labeler=labeler, week=1)
        assert [c.case_id for c in res.cases] == ["fb-e1"]
        assert dict(res.skipped) == {SKIP_DUPLICATE_EVENT: 1}
        assert len(labeler.calls) == 1

    def test_duplicate_is_checked_before_labeling(self):
        # дубль определяется до разметки: второе событие отбрасывается как дубль, а не как отклонённое
        e1 = event(1, user="same")
        e2 = FeedbackEvent(**{**e1.__dict__, "event_id": "e1b"})
        res = candidates_from_feedback([e1, e2], {"t1": "q"}, labeler=FakeLabeler(valid=False), week=1)
        assert dict(res.skipped) == {SKIP_LABEL_REJECTED: 1, SKIP_DUPLICATE_EVENT: 1}

    def test_default_slice_unknown(self):
        ev = FeedbackEvent(**{**event(1).__dict__, "slices": {}})
        res = candidates_from_feedback([ev], {"t1": "q"}, labeler=FakeLabeler(), week=1)
        assert res.cases[0].slice == "unknown"


@pytest.mark.unit
class TestRegressionSet:
    def test_admits_clean_human_case(self):
        rs = RegressionSet(SYSTEM)
        d = rs.add(case(1))
        assert d.admitted and d.reasons == () and d.case_id == "c1"
        assert len(rs) == 1 and rs.cases[0].case_id == "c1"

    def test_provenance_problem_rejects_immediately(self):
        rs = RegressionSet(SYSTEM)
        d = rs.add(case(1, source_ids=()))
        assert not d.admitted
        assert d.reasons == ("provenance:" + PROBLEM_NO_SOURCES,)
        assert len(rs) == 0 and rs.rejected == {"provenance:" + PROBLEM_NO_SOURCES: 1}

    def test_duplicate_id_and_question(self):
        rs = RegressionSet(SYSTEM)
        rs.add(case(1, question="Какая комиссия за перевод?"))
        assert rs.add(case(1, question="Совсем другой вопрос")).reasons == (REJECT_DUPLICATE_ID,)
        d = rs.add(case(2, question="  какая КОМИССИЯ за перевод ??"))
        assert d.reasons == (REJECT_DUPLICATE_QUESTION,)
        both = rs.add(case(1, question="Какая комиссия за перевод?"))
        assert both.reasons == (REJECT_DUPLICATE_ID, REJECT_DUPLICATE_QUESTION)

    def test_golden_leak_uses_real_golden_file(self):
        golden = load_golden_questions(DATA / "golden_set_findoc.json")
        assert len(golden) == 5
        rs = RegressionSet(SYSTEM, golden_questions=golden)
        leaked = case(1, question="Какие документы нужны для открытия вклада физическому лицу")
        assert rs.add(leaked).reasons == (REJECT_GOLDEN_LEAK,)
        assert rs.add(case(2, question="Как закрыть вклад?")).admitted

    def test_same_family_judge_is_rejected(self):
        rs = RegressionSet(SYSTEM)
        rs.add(case(0)), rs.add(case(2))
        d = rs.add(case(1, labeler=LABELER_JUDGE, labeler_model="acme-judge"))
        assert d.reasons == ("risk:" + RISK_JUDGE_SAME_FAMILY,)

    def test_derived_from_system_needs_human_label(self):
        rs = RegressionSet(SYSTEM, QuotaPolicy(max_synthetic_share=1.0))
        rs.add(case(0))
        by_judge = synthetic(1, producer_model=SYSTEM, labeler=LABELER_JUDGE, labeler_model="other-judge-3", generator_model="third-gen")
        assert rs.add(by_judge).reasons == ("risk:" + RISK_DERIVED_FROM_SYSTEM,)
        by_human = synthetic(2, producer_model=SYSTEM, labeler=LABELER_HUMAN, generator_model="third-gen")
        assert rs.add(by_human).admitted

    def test_judge_is_generator_rejected_even_with_independent_family(self):
        rs = RegressionSet(SYSTEM, QuotaPolicy(max_synthetic_share=1.0, max_judge_share=1.0))
        c = synthetic(1, labeler=LABELER_JUDGE, labeler_model="other-judge", generator_model="other-gen")
        assert rs.add(c).reasons == ("risk:" + RISK_JUDGE_IS_GENERATOR,)

    def test_synthetic_quota_counts_the_new_case(self):
        rs = RegressionSet(SYSTEM, QuotaPolicy(max_synthetic_share=0.25))
        for i in range(3):
            assert rs.add(case(i)).admitted
        # 1 синтетика из 4 = 0.25: граница включительно
        assert rs.add(synthetic(10)).admitted
        d = rs.add(synthetic(11))                      # 2 из 5 = 0.4
        assert d.reasons == (REJECT_SYNTHETIC_QUOTA,)
        assert rs.synthetic_share() == pytest.approx(0.25)
        assert rs.add(case(3)).admitted and rs.add(case(4)).admitted
        assert rs.add(synthetic(12)).reasons == (REJECT_SYNTHETIC_QUOTA,)    # 2 из 7 = 0.286
        assert rs.add(case(5)).admitted
        assert rs.add(synthetic(13)).admitted                                # 2 из 8 = 0.25

    def test_first_synthetic_in_empty_set_is_rejected(self):
        rs = RegressionSet(SYSTEM)
        assert rs.add(synthetic(1)).reasons == (REJECT_SYNTHETIC_QUOTA,)

    def test_judge_quota(self):
        rs = RegressionSet(SYSTEM, QuotaPolicy(max_judge_share=0.5))
        assert rs.add(case(1)).admitted
        assert rs.add(case(2, labeler=LABELER_JUDGE, labeler_model="other-judge")).admitted    # 1 из 2
        d = rs.add(case(3, labeler=LABELER_JUDGE, labeler_model="other-judge"))                # 2 из 3
        assert d.reasons == (REJECT_JUDGE_QUOTA,)
        assert rs.judge_share() == pytest.approx(0.5)

    def test_reasons_accumulate_and_are_counted(self):
        rs = RegressionSet(SYSTEM)
        bad = synthetic(1, labeler=LABELER_JUDGE, labeler_model="acme-judge", generator_model="acme-gen", producer_model=SYSTEM)
        d = rs.add(bad)
        assert d.reasons == (
            "risk:" + RISK_JUDGE_SAME_FAMILY,
            "risk:" + RISK_JUDGE_IS_GENERATOR,
            "risk:" + RISK_DERIVED_FROM_SYSTEM,
            REJECT_SYNTHETIC_QUOTA,
            REJECT_JUDGE_QUOTA,
        )
        rs.add(FlywheelCase("c1", "Другой вопрос", "e", "s", bad.provenance))
        assert rs.rejected[REJECT_SYNTHETIC_QUOTA] == 2
        assert sum(rs.rejected.values()) == 10

    def test_rejected_case_is_not_stored(self):
        rs = RegressionSet(SYSTEM)
        rs.add(synthetic(1))
        assert len(rs) == 0 and rs.provenance_counts() == {ORIGIN_FEEDBACK: 0, ORIGIN_SYNTHETIC: 0, ORIGIN_EXPERT: 0}

    def test_provenance_counts_and_shares(self):
        rs = RegressionSet(SYSTEM, QuotaPolicy(max_synthetic_share=0.5, max_judge_share=0.5))
        assert rs.synthetic_share() == 0.0 and rs.judge_share() == 0.0
        rs.add(case(1))
        rs.add(case(2, origin=ORIGIN_EXPERT, source_ids=()))
        rs.add(synthetic(3, labeler=LABELER_JUDGE, labeler_model="other-judge", generator_model="third-gen"))
        assert rs.provenance_counts() == {ORIGIN_FEEDBACK: 1, ORIGIN_SYNTHETIC: 1, ORIGIN_EXPERT: 1}
        assert rs.synthetic_share() == pytest.approx(1 / 3)
        assert rs.judge_share() == pytest.approx(1 / 3)

    def test_policy_validation(self):
        with pytest.raises(ValueError):
            QuotaPolicy(max_synthetic_share=1.2)

    def test_pipeline_keeps_synthetic_under_quota(self):
        rs = RegressionSet(SYSTEM, QuotaPolicy(max_synthetic_share=0.3))
        res = candidates_from_feedback(
            [event(i) for i in range(1, 8)],
            {f"t{i}": f"Вопрос из фидбека {i}" for i in range(1, 8)},
            labeler=FakeLabeler(),
            week=1,
        )
        for c in res.cases:
            assert rs.add(c).admitted
        admitted = sum(rs.add(synthetic(100 + i)).admitted for i in range(20))
        assert admitted == 3                              # 3 из 10 = 0.3
        assert rs.synthetic_share() <= 0.3 + 1e-9


# ----------------------------------------------------------------------------------------
# Упражнение 2
# ----------------------------------------------------------------------------------------


@pytest.mark.unit
class TestJudgeAgreement:
    def test_perfect_agreement(self):
        a = judge_agreement([("a", "a"), ("b", "b"), ("a", "a"), ("b", "b")])
        assert (a.n, a.accuracy, a.kappa) == (4, 1.0, 1.0)

    def test_kappa_value(self):
        pairs = [("a", "a")] * 40 + [("a", "b")] * 10 + [("b", "a")] * 5 + [("b", "b")] * 45
        a = judge_agreement(pairs)
        # po = 0.85, pe = 0.5 * 0.45 + 0.5 * 0.55 = 0.5, kappa = 0.35 / 0.5
        assert a.accuracy == pytest.approx(0.85)
        assert a.kappa == pytest.approx(0.7)

    def test_kappa_penalises_majority_class(self):
        pairs = [("a", "a")] * 90 + [("a", "b")] * 10                  # judge всегда говорит «a»
        a = judge_agreement(pairs)
        assert a.accuracy == pytest.approx(0.9)
        assert a.kappa == pytest.approx(0.0)

    def test_degenerate_single_class(self):
        assert judge_agreement([("a", "a")] * 5).kappa == 1.0
        assert judge_agreement([("a", "a")] * 5).accuracy_lower < 1.0
        assert judge_agreement([("a", "b")] * 5).kappa == 0.0

    def test_empty_raises(self):
        with pytest.raises(ValueError):
            judge_agreement([])

    def test_wilson_lower_is_set(self):
        a = judge_agreement([("a", "a")] * 90 + [("a", "b")] * 10)
        assert 0.82 < a.accuracy_lower < 0.84

    def test_control_sample_from_data_dir(self):
        pairs = load_control_pairs(DATA / "control_sample_w08_w11.jsonl")
        assert len(pairs) == 800                                      # 60 строк без human_confirmed исключены
        a = judge_agreement(pairs)
        assert a.accuracy == pytest.approx(0.965)
        assert a.kappa == pytest.approx(0.9238, abs=1e-3)
        assert a.accuracy_lower == pytest.approx(0.9499, abs=1e-3)
        assert judge_trust_blockers(a) == ()


@pytest.mark.unit
class TestJudgeTrustBlockers:
    def test_ok(self):
        a = judge_agreement(([("a", "a")] * 120 + [("b", "b")] * 120))
        assert judge_trust_blockers(a) == ()

    def test_small_sample_blocks(self):
        a = judge_agreement([("a", "a")] * 50 + [("b", "b")] * 50)
        assert judge_trust_blockers(a) == ("calibration_size",)

    def test_accuracy_and_kappa_order(self):
        a = judge_agreement([("a", "a")] * 270 + [("a", "b")] * 30)    # accuracy 0.9, kappa 0
        assert judge_trust_blockers(a) == ("accuracy", "kappa")

    def test_custom_policy(self):
        a = judge_agreement([("a", "a")] * 30 + [("b", "b")] * 30)
        assert judge_trust_blockers(a, AgreementPolicy(min_n=50, min_accuracy_lower=0.95, min_kappa=0.9)) == ("accuracy",)
        assert judge_trust_blockers(a, AgreementPolicy(min_n=50, min_accuracy_lower=0.9, min_kappa=0.9)) == ()


@pytest.mark.unit
class TestSlope:
    def test_values(self):
        assert slope([1.0, 2.0, 3.0]) == pytest.approx(1.0)
        assert slope([0.9, 0.8, 0.7, 0.6]) == pytest.approx(-0.1)
        assert slope([0.5, 0.5, 0.5]) == pytest.approx(0.0)
        assert slope([0.0, 1.0, 0.0, 1.0]) == pytest.approx(0.2)

    def test_short(self):
        assert slope([]) == 0.0 and slope([0.7]) == 0.0


def wm(week, internal, golden, n=200):
    return WeeklyMetrics(week=week, internal=internal, golden=golden, golden_n=n)


@pytest.mark.unit
class TestDetectDivergence:
    def test_insufficient_history(self):
        r = detect_divergence([wm(1, 0.7, 0.7), wm(2, 0.8, 0.6), wm(3, 0.9, 0.5)])
        assert (r.verdict, r.reasons) == (VERDICT_INCONCLUSIVE, (REASON_INSUFFICIENT_HISTORY,))
        assert (r.internal_slope, r.golden_slope, r.gap) == (0.0, 0.0, 0.0)

    def test_small_golden(self):
        hist = [wm(1, 0.7, 0.7), wm(2, 0.75, 0.68), wm(3, 0.8, 0.66, n=5), wm(4, 0.85, 0.64)]
        r = detect_divergence(hist)
        assert (r.verdict, r.reasons) == (VERDICT_INCONCLUSIVE, (REASON_GOLDEN_TOO_SMALL,))

    def test_opposite_trends_without_big_gap(self):
        hist = [wm(1, 0.70, 0.74), wm(2, 0.715, 0.72), wm(3, 0.73, 0.70), wm(4, 0.745, 0.68)]
        r = detect_divergence(hist)
        assert r.verdict == VERDICT_DIVERGED and r.reasons == (REASON_OPPOSITE_TRENDS,)
        assert r.internal_slope == pytest.approx(0.015) and r.golden_slope == pytest.approx(-0.02)
        assert r.gap == pytest.approx(0.065)

    def test_gap_without_trends(self):
        hist = [wm(i, 0.90, 0.78) for i in range(1, 5)]
        r = detect_divergence(hist)
        assert r.verdict == VERDICT_DIVERGED and r.reasons == (REASON_GAP_EXCEEDED,)

    def test_both_reasons_in_order(self):
        hist = [wm(1, 0.70, 0.74), wm(2, 0.76, 0.70), wm(3, 0.82, 0.66), wm(4, 0.88, 0.62)]
        assert detect_divergence(hist).reasons == (REASON_OPPOSITE_TRENDS, REASON_GAP_EXCEEDED)

    def test_healthy_growth(self):
        hist = [wm(1, 0.70, 0.70), wm(2, 0.72, 0.71), wm(3, 0.74, 0.73), wm(4, 0.76, 0.75)]
        r = detect_divergence(hist)
        assert (r.verdict, r.reasons) == (VERDICT_OK, ())

    def test_only_window_matters_and_order_is_by_week(self):
        old_bad = [wm(1, 0.5, 0.9), wm(2, 0.6, 0.8)]
        good = [wm(3, 0.70, 0.70), wm(4, 0.72, 0.71), wm(5, 0.74, 0.73), wm(6, 0.76, 0.75)]
        assert detect_divergence(list(reversed(old_bad + good))).verdict == VERDICT_OK

    def test_custom_config(self):
        hist = [wm(1, 0.80, 0.74), wm(2, 0.80, 0.74)]
        cfg = DivergenceConfig(window=2, max_gap=0.05)
        assert detect_divergence(hist, cfg).reasons == (REASON_GAP_EXCEEDED,)

    def test_gap_boundary_is_not_exceeded(self):
        hist = [wm(i, 0.75, 0.6875) for i in range(1, 5)]          # разрыв ровно 0.0625 (точно в двоичной записи)
        assert detect_divergence(hist, DivergenceConfig(max_gap=0.0625)).verdict == VERDICT_OK
        assert detect_divergence(hist, DivergenceConfig(max_gap=0.0624)).verdict == VERDICT_DIVERGED


@pytest.mark.unit
class TestSimulationDetection:
    def test_unsafe_loop_is_caught_when_window_fills(self):
        sim = simulate_self_confirmation(weeks=8, safeguards=False)
        internal = [m.internal for m in sim]
        assert all(b > a for a, b in zip(internal, internal[1:]))        # внутренняя метрика растёт каждую неделю
        assert sim[-1].golden < sim[0].golden - 0.05                     # независимая падает
        first = next(
            m.week for m in sim if detect_divergence([x for x in sim if x.week <= m.week]).verdict == VERDICT_DIVERGED
        )
        assert first == 4                                                 # как только набралось окно из 4 недель
        assert detect_divergence(sim).verdict == VERDICT_DIVERGED

    def test_safeguards_keep_metrics_together(self):
        sim = simulate_self_confirmation(weeks=8, safeguards=True)
        for end in range(4, 9):
            assert detect_divergence([m for m in sim if m.week <= end]).verdict == VERDICT_OK
        assert sim[-1].golden > sim[0].golden
        assert max(m.synthetic_share for m in sim) <= 0.3 + 1e-9

    def test_simulation_is_deterministic(self):
        assert simulate_self_confirmation(safeguards=False) == simulate_self_confirmation(safeguards=False)


@pytest.mark.unit
class TestReleaseDecision:
    OK = DivergenceReport(VERDICT_OK, (), 0.01, 0.01, 0.0)
    BAD = DivergenceReport(VERDICT_DIVERGED, (REASON_OPPOSITE_TRENDS,), 0.02, -0.02, 0.1)
    UNKNOWN = DivergenceReport(VERDICT_INCONCLUSIVE, (REASON_GOLDEN_TOO_SMALL,), 0.0, 0.0, 0.0)

    def test_all_clear(self):
        d = release_decision(judge_blockers=(), divergence=self.OK, golden_delta=0.01)
        assert d.allowed and d.blockers == ()

    def test_each_blocker(self):
        assert release_decision(judge_blockers=("kappa",), divergence=self.OK, golden_delta=0.0).blockers == (BLOCK_JUDGE_UNTRUSTED,)
        assert release_decision(judge_blockers=(), divergence=self.BAD, golden_delta=0.0).blockers == (BLOCK_DIVERGED,)
        assert release_decision(judge_blockers=(), divergence=self.UNKNOWN, golden_delta=0.0).blockers == (BLOCK_GOLDEN_INCONCLUSIVE,)
        assert release_decision(judge_blockers=(), divergence=self.OK, golden_delta=-0.05).blockers == (BLOCK_GOLDEN_REGRESSED,)

    def test_golden_drop_boundary_is_allowed(self):
        assert release_decision(judge_blockers=(), divergence=self.OK, golden_delta=-0.02).allowed
        assert not release_decision(judge_blockers=(), divergence=self.OK, golden_delta=-0.0201).allowed
        assert release_decision(judge_blockers=(), divergence=self.OK, golden_delta=-0.04, max_golden_drop=0.05).allowed

    def test_all_blockers_order(self):
        d = release_decision(judge_blockers=("size",), divergence=self.BAD, golden_delta=-0.1)
        assert not d.allowed
        assert d.blockers == (BLOCK_JUDGE_UNTRUSTED, BLOCK_DIVERGED, BLOCK_GOLDEN_REGRESSED)

    def test_internal_improvement_cannot_override_golden(self):
        sim = simulate_self_confirmation(weeks=8, safeguards=False)
        report = detect_divergence(sim)
        delta = sim[-1].golden - sim[-5].golden
        d = release_decision(judge_blockers=(), divergence=report, golden_delta=delta)
        assert not d.allowed and BLOCK_DIVERGED in d.blockers and BLOCK_GOLDEN_REGRESSED in d.blockers


@pytest.mark.unit
class TestHelpers:
    def test_normalize_question(self):
        assert normalize_question("  Какой ЛИМИТ,  ёмкость?? ") == "какой лимит емкость"
