import random

import numpy as np
import pytest

from app.flywheel.auto_labeling import (
    AUDIT_FAIL,
    AUDIT_INCONCLUSIVE,
    AUDIT_PASS,
    ORIGIN_AUDIT,
    ORIGIN_SELECTION,
    REASON_DISAGREEMENT,
    REASON_LOW_CONFIDENCE,
    REASON_NO_LABEL,
    REASON_TIED,
    ROUTE_AUTO,
    ROUTE_EXPERT,
    ROUTE_RULE,
    AuditEstimate,
    Candidate,
    Cascade,
    CascadeConfig,
    CascadeDecision,
    LabelRule,
    apply_rules,
    audit_sample_size,
    audit_verdict,
    budget_weeks,
    candidates_from_decisions,
    estimate_auto_accuracy,
    expert_records,
    route_ensemble,
    route_summary,
    sample_for_audit,
    select_for_experts,
    split_budget,
    store_expert_records,
    submit_to_experts,
    to_review_item,
    uncertainty_score,
    wilson_interval,
)
from app.flywheel.llm_labeling import (
    SOURCE_ENSEMBLE,
    SOURCE_EXPERT,
    EnsembleLabel,
    LabelRecord,
    LabelStore,
    Provenance,
)
from app.hitl.review_queue import ReviewItem, ReviewQueue, Reviewer

CLASSES = ("question", "complaint", "claim", "other")


# --------------------------------------------------------------------------
# Вспомогательное
# --------------------------------------------------------------------------


def ens(item_id, label="question", confidence=0.9, agreement=1.0, tied=False) -> EnsembleLabel:
    """Готовый EnsembleLabel без вызова LLM и без aggregate_votes."""
    return EnsembleLabel(
        item_id=item_id,
        label=label,
        confidence=confidence,
        agreement=agreement,
        disagreement=1.0 - agreement,
        tied=tied,
        votes=(),
        provenance=Provenance(source=SOURCE_ENSEMBLE),
    )


class ScriptedEnsemble:
    """Ансамбль со скриптом ответов по item_id; считает вызовы."""

    def __init__(self, answers):
        self.answers = answers
        self.calls = []

    def label(self, item_id, text):
        self.calls.append(item_id)
        return self.answers[item_id]


class DictEmbedder:
    def __init__(self, vectors):
        self.vectors = vectors
        self.calls = 0

    def embed(self, texts):
        self.calls += 1
        return np.array([self.vectors[t] for t in texts], dtype=float)


class FakeClock:
    def __init__(self, now=1000.0):
        self.now = now

    def __call__(self):
        return self.now


def decision(item_id, route=ROUTE_AUTO, label="question", *, text=None, confidence=0.9,
             uncertainty=0.1, reasons=()):
    return CascadeDecision(
        item_id=item_id,
        text=text if text is not None else f"текст {item_id}",
        route=route,
        label=label,
        confidence=confidence,
        uncertainty=uncertainty,
        reasons=reasons,
    )


def vec(*values):
    return np.array(values, dtype=float)


A = vec(1, 0, 0)
A_NEAR = vec(0.999, 0.01, 0)
B = vec(0, 1, 0)
C = vec(0, 0, 1)

RULES = [
    LabelRule("rospotrebnadzor", r"роспотребнадзор|в суд", "claim"),
    LabelRule("thanks", r"^спасибо", "other", confidence=0.9),
]


# --------------------------------------------------------------------------
# Правила
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestRules:
    def test_no_rule_matches(self):
        assert apply_rules(RULES, "Как узнать статус заказа?") is None

    def test_first_matching_rule_wins_with_its_fields(self):
        hit = apply_rules(RULES, "Подам жалобу в Роспотребнадзор")
        assert (hit.rule, hit.label, hit.confidence) == ("rospotrebnadzor", "claim", 0.95)

    def test_matching_is_case_insensitive(self):
        assert apply_rules(RULES, "СПАСИБО за помощь").label == "other"

    def test_conflicting_labels_give_no_hit(self):
        # «спасибо» -> other, «в суд» -> claim: правило не угадывает
        assert apply_rules(RULES, "Спасибо, но я подам в суд") is None

    def test_same_label_rules_report_first_rule(self):
        rules = [
            LabelRule("first", r"возврат", "claim", confidence=0.8),
            LabelRule("second", r"деньги", "claim", confidence=0.99),
        ]
        hit = apply_rules(rules, "верните деньги, нужен возврат")
        assert (hit.rule, hit.confidence) == ("first", 0.8)

    def test_empty_rule_list(self):
        assert apply_rules([], "что угодно") is None


# --------------------------------------------------------------------------
# Неопределённость и маршрутизация
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestUncertaintyAndRouting:
    def test_no_label_is_max_uncertainty(self):
        assert uncertainty_score(ens("x", label=None, confidence=0.0, agreement=0.0)) == 1.0

    def test_formula_mixes_confidence_and_disagreement(self):
        label = ens("x", confidence=0.6, agreement=2 / 3)
        assert uncertainty_score(label) == pytest.approx(0.5 * 0.4 + 0.5 * (1 / 3))
        assert uncertainty_score(label, confidence_weight=1.0) == pytest.approx(0.4)
        assert uncertainty_score(label, confidence_weight=0.0) == pytest.approx(1 / 3)

    def test_confident_unanimous_is_low(self):
        assert uncertainty_score(ens("x", confidence=0.95, agreement=1.0)) == pytest.approx(0.025)

    def test_invalid_weight_rejected(self):
        with pytest.raises(ValueError):
            uncertainty_score(ens("x"), confidence_weight=1.5)

    def test_confident_unanimous_goes_auto(self):
        assert route_ensemble(ens("x", confidence=0.9, agreement=1.0), CascadeConfig()) == (ROUTE_AUTO, ())

    def test_no_label_goes_to_expert_with_single_reason(self):
        label = ens("x", label=None, confidence=0.0, agreement=0.0, tied=True)
        assert route_ensemble(label, CascadeConfig()) == (ROUTE_EXPERT, (REASON_NO_LABEL,))

    def test_low_confidence_reason(self):
        route, reasons = route_ensemble(ens("x", confidence=0.7, agreement=1.0), CascadeConfig())
        assert (route, reasons) == (ROUTE_EXPERT, (REASON_LOW_CONFIDENCE,))

    def test_disagreement_reason(self):
        config = CascadeConfig(auto_confidence=0.3, min_agreement=0.8)
        route, reasons = route_ensemble(ens("x", confidence=0.6, agreement=0.67), config)
        assert (route, reasons) == (ROUTE_EXPERT, (REASON_DISAGREEMENT,))

    def test_reasons_come_in_fixed_order(self):
        label = ens("x", confidence=0.4, agreement=0.5, tied=True)
        route, reasons = route_ensemble(label, CascadeConfig())
        assert route == ROUTE_EXPERT
        assert reasons == (REASON_TIED, REASON_LOW_CONFIDENCE, REASON_DISAGREEMENT)

    def test_value_exactly_on_threshold_passes(self):
        config = CascadeConfig(auto_confidence=0.75, min_agreement=0.5)
        assert route_ensemble(ens("x", confidence=0.75, agreement=0.5), config)[0] == ROUTE_AUTO

    def test_config_validates_ranges(self):
        with pytest.raises(ValueError):
            CascadeConfig(auto_confidence=1.2)


# --------------------------------------------------------------------------
# Каскад
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestCascade:
    def make(self, answers):
        labeler = ScriptedEnsemble(answers)
        return Cascade(RULES, labeler), labeler

    def test_rule_hit_does_not_call_ensemble(self):
        cascade, labeler = self.make({})
        result = cascade.decide("t1", "Пишу в Роспотребнадзор")
        assert labeler.calls == []
        assert (result.route, result.label, result.rule) == (ROUTE_RULE, "claim", "rospotrebnadzor")
        assert result.confidence == 0.95
        assert result.uncertainty == pytest.approx(0.05)
        assert result.ensemble is None

    def test_confident_ensemble_is_auto_with_one_call(self):
        answer = ens("t2", "question", confidence=0.9, agreement=1.0)
        cascade, labeler = self.make({"t2": answer})
        result = cascade.decide("t2", "Где мой заказ?")
        assert labeler.calls == ["t2"]
        assert (result.route, result.label, result.reasons) == (ROUTE_AUTO, "question", ())
        assert result.confidence == 0.9
        assert result.uncertainty == pytest.approx(0.05)
        assert result.ensemble is answer

    def test_uncertain_ensemble_goes_to_expert_with_suggestion(self):
        answer = ens("t3", "complaint", confidence=0.4, agreement=0.5, tied=True)
        cascade, _ = self.make({"t3": answer})
        result = cascade.decide("t3", "Курьер опоздал, верните деньги?")
        assert result.route == ROUTE_EXPERT
        assert result.label == "complaint"  # предложение, не результат
        assert result.reasons == (REASON_TIED, REASON_LOW_CONFIDENCE, REASON_DISAGREEMENT)
        assert result.uncertainty == pytest.approx(0.5 * 0.6 + 0.5 * 0.5)

    def test_unlabeled_example_goes_to_expert(self):
        answer = ens("t4", None, confidence=0.0, agreement=0.0)
        cascade, _ = self.make({"t4": answer})
        result = cascade.decide("t4", "???")
        assert (result.route, result.label, result.uncertainty) == (ROUTE_EXPERT, None, 1.0)
        assert result.reasons == (REASON_NO_LABEL,)

    def test_config_weight_is_used(self):
        answer = ens("t5", "question", confidence=0.6, agreement=2 / 3)
        cascade = Cascade([], ScriptedEnsemble({"t5": answer}), CascadeConfig(confidence_weight=1.0))
        assert cascade.decide("t5", "текст").uncertainty == pytest.approx(0.4)

    def test_run_keeps_order_and_summary_counts(self):
        answers = {
            "a": ens("a", confidence=0.95),
            "b": ens("b", confidence=0.3, agreement=0.4),
        }
        cascade, labeler = self.make(answers)
        decisions = cascade.run([("r", "в суд подам"), ("a", "вопрос"), ("b", "странно")])
        assert [d.item_id for d in decisions] == ["r", "a", "b"]
        assert labeler.calls == ["a", "b"]
        summary = route_summary(decisions)
        assert dict(summary.by_route) == {ROUTE_RULE: 1, ROUTE_AUTO: 1, ROUTE_EXPERT: 1}
        assert summary.expert_share == pytest.approx(1 / 3)
        assert summary.llm_calls == 2

    def test_budget_weeks_matches_story_arithmetic(self):
        assert budget_weeks(1500, 1400) == pytest.approx(1500 / 1400)
        assert budget_weeks(1500, 0) == float("inf")


# --------------------------------------------------------------------------
# Отбор для экспертов
# --------------------------------------------------------------------------


def cand(item_id, uncertainty, vector):
    return Candidate(item_id, uncertainty, vector)


@pytest.mark.unit
class TestSelection:
    def test_candidates_from_decisions_takes_only_expert_route_in_one_batch(self):
        embedder = DictEmbedder({"т1": [1.0, 0.0], "т3": [0.0, 1.0]})
        decisions = [
            decision("1", ROUTE_EXPERT, text="т1", uncertainty=0.8),
            decision("2", ROUTE_AUTO, text="т2"),
            decision("3", ROUTE_EXPERT, text="т3", uncertainty=0.4),
        ]
        result = candidates_from_decisions(decisions, embedder)
        assert [c.item_id for c in result] == ["1", "3"]
        assert [c.uncertainty for c in result] == [0.8, 0.4]
        assert embedder.calls == 1

    def test_first_pick_is_most_uncertain(self):
        cands = [cand("a", 0.5, A), cand("b", 0.9, B), cand("c", 0.7, C)]
        selection = select_for_experts(cands, 1)
        assert selection.selected_ids == ("b",)
        assert selection.selected[0].novelty == 1.0
        assert selection.leftover == ("a", "c")

    def test_near_duplicate_is_dropped_and_recorded(self):
        cands = [cand("a1", 0.9, A), cand("a2", 0.88, A_NEAR), cand("b", 0.6, B), cand("c", 0.5, C)]
        selection = select_for_experts(cands, 2)
        assert selection.selected_ids == ("a1", "b")
        assert dict(selection.duplicates) == {"a2": "a1"}
        assert selection.selected[0].represents == ("a2",)
        assert selection.selected[1].represents == ()
        assert selection.leftover == ("c",)

    def test_uncertainty_only_wastes_budget_on_duplicates(self):
        cands = [cand("a1", 0.9, A), cand("a2", 0.88, A_NEAR), cand("b", 0.6, B)]
        selection = select_for_experts(cands, 2, diversity_weight=0.0, duplicate_distance=0.0)
        assert selection.selected_ids == ("a1", "a2")
        assert dict(selection.duplicates) == {}

    def test_diversity_weight_prefers_new_cluster_even_without_dedup(self):
        cands = [cand("a1", 0.9, A), cand("a2", 0.88, A_NEAR), cand("b", 0.6, B)]
        selection = select_for_experts(cands, 2, diversity_weight=0.5, duplicate_distance=0.0)
        assert selection.selected_ids == ("a1", "b")

    def test_novelty_and_score_are_recorded_at_pick_time(self):
        cands = [cand("a", 0.9, A), cand("b", 0.6, B)]
        first, second = select_for_experts(cands, 2).selected
        assert first.score == pytest.approx(0.5 * 0.9 + 0.5 * 1.0)
        assert second.novelty == pytest.approx(1.0)
        assert second.score == pytest.approx(0.5 * 0.6 + 0.5 * 1.0)

    def test_novelty_uses_distance_to_nearest_selected(self):
        mid = vec(1, 1, 0)  # косинусное расстояние до A: 1 - 1/sqrt(2)
        cands = [cand("a", 0.9, A), cand("m", 0.5, mid)]
        second = select_for_experts(cands, 2).selected[1]
        assert second.novelty == pytest.approx(1 - 1 / np.sqrt(2))

    def test_duplicate_threshold_is_strict(self):
        # расстояние ровно 0.0 при пороге 0.0 — не дубликат: порог 0 отключает дедупликацию
        cands = [cand("a1", 0.9, A), cand("a2", 0.8, A)]
        selection = select_for_experts(cands, 2, duplicate_distance=0.0)
        assert selection.selected_ids == ("a1", "a2")
        assert dict(selection.duplicates) == {}

    def test_budget_is_not_spent_on_duplicates(self):
        cands = [cand("a1", 0.9, A), cand("a2", 0.8, A), cand("a3", 0.7, A)]
        selection = select_for_experts(cands, 3)
        assert selection.selected_ids == ("a1",)
        assert dict(selection.duplicates) == {"a2": "a1", "a3": "a1"}
        assert selection.leftover == ()

    def test_budget_larger_than_pool(self):
        cands = [cand("a", 0.9, A), cand("b", 0.6, B)]
        assert len(select_for_experts(cands, 10).selected) == 2

    def test_ties_break_by_uncertainty_then_item_id(self):
        cands = [cand("z", 0.5, A), cand("b", 0.5, B)]
        assert select_for_experts(cands, 2).selected_ids == ("b", "z")

    def test_vector_scale_does_not_matter(self):
        cands = [cand("a", 0.9, A * 100), cand("a2", 0.5, A * 0.01), cand("b", 0.4, B)]
        selection = select_for_experts(cands, 3)
        assert dict(selection.duplicates) == {"a2": "a"}

    def test_zero_budget_and_empty_input(self):
        cands = [cand("b", 0.6, B), cand("a", 0.9, A)]
        selection = select_for_experts(cands, 0)
        assert selection.selected == ()
        assert selection.leftover == ("a", "b")
        assert select_for_experts([], 5).selected == ()

    def test_invalid_arguments(self):
        cands = [cand("a", 0.9, A)]
        with pytest.raises(ValueError):
            select_for_experts(cands, -1)
        with pytest.raises(ValueError):
            select_for_experts(cands, 1, diversity_weight=1.5)
        with pytest.raises(ValueError):
            select_for_experts(cands, 1, duplicate_distance=-0.1)
        with pytest.raises(ValueError):
            select_for_experts([cand("a", 0.9, A), cand("a", 0.8, B)], 1)
        with pytest.raises(ValueError):
            select_for_experts([cand("z", 0.9, vec(0, 0, 0))], 1)

    def test_story_scenario_diversity_beats_uncertainty_only(self):
        # 40 шаблонов обращений; у 10 самых неопределённых по 4 копии с мелким шумом
        rng = np.random.default_rng(3)
        centers = rng.normal(size=(40, 16))
        cands, clusters = [], []
        for k in range(40):
            copies = 4 if k < 10 else 1
            for j in range(copies):
                noise = 0.002 * rng.normal(size=16)
                cands.append(cand(f"c{k:02d}_{j}", 0.95 - 0.01 * k, centers[k] + noise))
                clusters.append(k)
        cluster_of = {c.item_id: k for c, k in zip(cands, clusters)}
        plain = select_for_experts(cands, 20, diversity_weight=0.0, duplicate_distance=0.0)
        smart = select_for_experts(cands, 20)
        assert len({cluster_of[i] for i in plain.selected_ids}) <= 10
        assert len({cluster_of[i] for i in smart.selected_ids}) == 20


@pytest.mark.unit
class TestBudgetSplit:
    def test_split(self):
        assert split_budget(1500, 0.1) == (1350, 150)
        assert split_budget(1500, 0.0) == (1500, 0)
        assert split_budget(10, 1.0) == (0, 10)

    def test_rounds_half_up(self):
        assert split_budget(10, 0.25) == (7, 3)

    def test_invalid(self):
        with pytest.raises(ValueError):
            split_budget(-1, 0.1)
        with pytest.raises(ValueError):
            split_budget(10, 1.1)


# --------------------------------------------------------------------------
# Аудит авто-меток
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestAudit:
    def test_sample_size(self):
        assert audit_sample_size(0.05) == 385
        assert audit_sample_size(0.03) == 1068
        assert audit_sample_size(0.05, expected=0.9) == 139

    def test_sample_size_validates(self):
        with pytest.raises(ValueError):
            audit_sample_size(0.0)
        with pytest.raises(ValueError):
            audit_sample_size(0.05, expected=1.5)

    def test_wilson_known_values(self):
        low, high = wilson_interval(372, 400)
        assert low == pytest.approx(0.9007, abs=1e-4)
        assert high == pytest.approx(0.9511, abs=1e-4)

    def test_wilson_edges(self):
        assert wilson_interval(0, 0) == (0.0, 1.0)
        low, high = wilson_interval(10, 10)
        assert high == 1.0 and 0.65 < low < 0.75
        low, high = wilson_interval(0, 10)
        assert low == 0.0 and 0.25 < high < 0.35

    def test_wilson_shrinks_with_sample(self):
        small = wilson_interval(93, 100)
        large = wilson_interval(930, 1000)
        assert (large[1] - large[0]) < (small[1] - small[0])

    def test_wilson_validates(self):
        with pytest.raises(ValueError):
            wilson_interval(5, 4)
        with pytest.raises(ValueError):
            wilson_interval(-1, 4)

    def pool(self):
        items = [decision(f"q{i:02d}", ROUTE_AUTO, "question") for i in range(60)]
        items += [decision(f"m{i:02d}", ROUTE_RULE, "complaint") for i in range(30)]
        items += [decision(f"c{i:02d}", ROUTE_AUTO, "claim") for i in range(10)]
        items += [decision(f"e{i:02d}", ROUTE_EXPERT, "question") for i in range(20)]
        return items

    def test_sample_is_stratified_and_skips_expert_route(self):
        chosen = sample_for_audit(self.pool(), 20, random.Random(1))
        assert len(chosen) == len(set(chosen)) == 20
        assert not any(i.startswith("e") for i in chosen)
        assert sum(i.startswith("q") for i in chosen) == 12
        assert sum(i.startswith("m") for i in chosen) == 6
        assert sum(i.startswith("c") for i in chosen) == 2

    def test_largest_remainder_goes_to_rare_class(self):
        chosen = sample_for_audit(self.pool(), 7, random.Random(1))
        assert sum(i.startswith("q") for i in chosen) == 4
        assert sum(i.startswith("m") for i in chosen) == 2
        assert sum(i.startswith("c") for i in chosen) == 1

    def test_same_seed_same_sample_sorted(self):
        first = sample_for_audit(self.pool(), 15, random.Random(42))
        second = sample_for_audit(self.pool(), 15, random.Random(42))
        assert first == second == sorted(first)

    def test_n_not_smaller_than_pool_returns_all(self):
        chosen = sample_for_audit(self.pool(), 500, random.Random(0))
        assert len(chosen) == 100

    def test_negative_n_rejected(self):
        with pytest.raises(ValueError):
            sample_for_audit(self.pool(), -1, random.Random(0))

    def test_estimate_uses_only_common_items(self):
        auto = {"a": "claim", "b": "claim", "c": "other", "only_auto": "other"}
        expert = {"a": "claim", "b": "complaint", "c": "other", "only_expert": "claim"}
        estimate = estimate_auto_accuracy(auto, expert)
        assert (estimate.n, estimate.correct) == (3, 2)
        assert estimate.accuracy == pytest.approx(2 / 3)
        assert (estimate.low, estimate.high) == wilson_interval(2, 3)

    def test_estimate_without_overlap(self):
        estimate = estimate_auto_accuracy({"a": "claim"}, {"b": "claim"})
        assert (estimate.n, estimate.accuracy, estimate.low, estimate.high) == (0, 0.0, 0.0, 1.0)

    def test_verdict(self):
        good = AuditEstimate(400, 396, 0.99, *wilson_interval(396, 400))
        bad = AuditEstimate(400, 340, 0.85, *wilson_interval(340, 400))
        unsure = AuditEstimate(400, 372, 0.93, *wilson_interval(372, 400))
        assert audit_verdict(good, 0.95) == AUDIT_PASS
        assert audit_verdict(bad, 0.95) == AUDIT_FAIL
        assert audit_verdict(unsure, 0.95) == AUDIT_INCONCLUSIVE
        assert audit_verdict(AuditEstimate(0, 0, 0.0, 0.0, 1.0), 0.5) == AUDIT_INCONCLUSIVE

    def test_verdict_boundaries_are_inclusive_for_pass_only(self):
        assert audit_verdict(AuditEstimate(10, 9, 0.9, 0.95, 0.99), 0.95) == AUDIT_PASS
        assert audit_verdict(AuditEstimate(10, 9, 0.9, 0.1, 0.95), 0.95) == AUDIT_INCONCLUSIVE

    def test_verdict_validates_target(self):
        with pytest.raises(ValueError):
            audit_verdict(AuditEstimate(1, 1, 1.0, 0.2, 1.0), 1.5)


# --------------------------------------------------------------------------
# Очередь экспертов (нужны задания уроков 7.1 и 8.3)
# --------------------------------------------------------------------------


def make_queue():
    clock = FakeClock()
    queue = ReviewQueue(clock, rng=random.Random(0))
    queue.add_reviewer(Reviewer("ann", daily_capacity=20))
    queue.add_reviewer(Reviewer("bob", daily_capacity=20))
    return queue


@pytest.mark.unit
class TestReviewItem:
    def test_payload_is_text_only_and_suggestion_in_metadata(self):
        d = decision("t1", ROUTE_EXPERT, "claim", text="Верните деньги", confidence=0.4,
                     reasons=(REASON_TIED, REASON_LOW_CONFIDENCE))
        item = to_review_item(d, origin=ORIGIN_SELECTION, skill="billing", reviews_required=2)
        assert item.kind == "label"
        assert item.payload == "Верните деньги"
        assert "claim" not in item.payload
        assert item.confidence == 0.4
        assert (item.skill, item.reviews_required) == ("billing", 2)
        assert dict(item.metadata) == {
            "origin": ORIGIN_SELECTION,
            "suggested": "claim",
            "route": ROUTE_EXPERT,
            "reasons": "tied,low_confidence",
        }

    def test_missing_suggestion_is_empty_string(self):
        d = decision("t2", ROUTE_EXPERT, None, confidence=0.0)
        item = to_review_item(d, origin=ORIGIN_AUDIT)
        assert item.metadata["suggested"] == ""
        assert item.metadata["origin"] == ORIGIN_AUDIT

    def test_unknown_origin_rejected(self):
        with pytest.raises(ValueError):
            to_review_item(decision("t3"), origin="random")


@pytest.mark.unit
class TestQueueIntegration:
    def items(self, *ids):
        return [to_review_item(decision(i, ROUTE_EXPERT, "claim"), origin=ORIGIN_SELECTION) for i in ids]

    def test_submit_forces_items_into_queue(self):
        queue = make_queue()
        # confidence 0.9 выше порога политики — без force очередь отправила бы пример только по spot-check
        report = submit_to_experts(queue, self.items("a", "b"))
        assert report.submitted == ("a", "b")
        assert report.already_queued == ()
        assert queue.next_for("ann").item.item_id == "a"

    def test_repeat_submission_is_idempotent(self):
        queue = make_queue()
        submit_to_experts(queue, self.items("a", "b"))
        report = submit_to_experts(queue, self.items("b", "c"))
        assert report.submitted == ("c",)
        assert report.already_queued == ("b",)

    def test_expert_verdicts_become_expert_records(self):
        queue = make_queue()
        submit_to_experts(queue, self.items("a", "b"))
        results = []
        for _ in range(2):
            assignment = queue.next_for("ann")
            verdict = "claim" if assignment.item.item_id == "a" else "complaint"
            results.append(queue.complete(assignment.assignment_id, verdict))
        records, unresolved = expert_records(results, CLASSES)
        assert unresolved == []
        assert [(r.item_id, r.label, r.source, r.confidence) for r in records] == [
            ("a", "claim", SOURCE_EXPERT, 1.0),
            ("b", "complaint", SOURCE_EXPERT, 1.0),
        ]
        assert all(r.provenance is None for r in records)

    def test_tie_between_reviewers_is_unresolved(self):
        queue = make_queue()
        items = [to_review_item(decision("a", ROUTE_EXPERT), origin=ORIGIN_SELECTION, reviews_required=2)]
        submit_to_experts(queue, items)
        first = queue.next_for("ann")
        second = queue.next_for("bob")
        queue.complete(first.assignment_id, "claim")
        result = queue.complete(second.assignment_id, "complaint")
        records, unresolved = expert_records([result], CLASSES)
        assert records == []
        assert unresolved == ["a"]

    def test_non_label_results_are_skipped(self):
        queue = make_queue()
        answer = ReviewItem("ans", "ответ ассистента")  # kind="answer"
        queue.submit(answer, force=True)
        result = queue.complete(queue.next_for("ann").assignment_id, "approve")
        assert expert_records([result], CLASSES) == ([], [])

    def test_verdict_outside_classes_is_rejected(self):
        queue = make_queue()
        submit_to_experts(queue, self.items("a"))
        result = queue.complete(queue.next_for("ann").assignment_id, "спам")
        with pytest.raises(ValueError):
            expert_records([result], CLASSES)

    def test_records_land_in_label_store(self):
        store = LabelStore()
        records = [LabelRecord("a", "claim", SOURCE_EXPERT), LabelRecord("b", "other", SOURCE_EXPERT)]
        assert store_expert_records(store, records) == 2
        assert store_expert_records(store, [LabelRecord("a", "complaint", SOURCE_EXPERT)]) == 1
        assert store.get("a", SOURCE_EXPERT).label == "complaint"
        assert store.source_counts()[SOURCE_EXPERT] == 2
