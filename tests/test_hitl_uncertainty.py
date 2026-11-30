from __future__ import annotations

import json

import pytest

from app.context.conflict_analyzer import ConflictFinding, ConflictType, ContextFragment
from app.context.source_registry import SourceType
from app.hitl.uncertainty import (
    DECISION_RULES,
    DEFAULT_CONFIG,
    NEXT_CLARIFY,
    NEXT_HANDOFF,
    NEXT_NONE,
    NEXT_OUT_OF_SCOPE,
    REFUSAL_TEMPLATES,
    SIGNAL_AMBIGUITY,
    SIGNAL_NAMES,
    SIGNAL_OUT_OF_DOMAIN,
    SIGNAL_RETRIEVAL_GAP,
    SIGNAL_RETRIEVAL_QUALITY,
    SIGNAL_SELF_CONSISTENCY,
    SIGNAL_SOURCE_CONFLICT,
    AnswerAction,
    AnswerDecision,
    UncertaintyConfig,
    UncertaintyProfile,
    UncertaintySignal,
    collect_uncertainty,
    conflict_signal,
    decide_answerability,
    domain_signals,
    draw_samples,
    normalize_answer,
    render_refusal,
    retrieval_gap_signal,
    retrieval_quality_signal,
    self_consistency_signal,
    unavailable,
)
from app.routing.classifier import UNKNOWN_INTENT, Prediction


# ---------- вспомогательные объекты (fake без сети и без реальных моделей) ----------


def make_prediction(similarity=0.8, intent="tariff", intent_confidence=0.9) -> Prediction:
    return Prediction(
        complexity="simple",
        top_class="simple",
        confidence=0.9,
        highest_class="simple",
        best_similarity=similarity,
        escalated=False,
        intent=intent,
        intent_confidence=intent_confidence,
    )


class FakeClassifier:
    def __init__(self, prediction=None, error=None):
        self.prediction = prediction
        self.error = error
        self.queries: list[str] = []

    def predict(self, text):
        self.queries.append(text)
        if self.error:
            raise self.error
        return self.prediction


class FakeAnalyzer:
    def __init__(self, findings=None, error=None):
        self.findings = findings or []
        self.error = error
        self.calls = 0

    def analyze(self, fragments):
        self.calls += 1
        if self.error:
            raise self.error
        return self.findings


class ScriptedSampler:
    """Отвечает по скрипту; элемент-исключение бросается. Запоминает seed каждого вызова."""

    def __init__(self, script):
        self.script = list(script)
        self.seeds: list[int] = []

    def sample(self, query, seed):
        self.seeds.append(seed)
        item = self.script[len(self.seeds) - 1]
        if isinstance(item, Exception):
            raise item
        return item


def fragment(name="confluence", text="x", source_type=SourceType.CONFLUENCE) -> ContextFragment:
    return ContextFragment(source_name=name, source_type=source_type, text=text)


def finding(recommended, conflict_type=ConflictType.STALE_VS_FRESH) -> ConflictFinding:
    return ConflictFinding(
        fragment_a=fragment("a"),
        fragment_b=fragment("b"),
        conflict_type=conflict_type,
        recommended_source_name=recommended,
        reason="test",
    )


def profile_with(**flags) -> UncertaintyProfile:
    """Профиль из шести сигналов: flags — имена, которые подняты (flagged=True)."""
    signals = tuple(
        UncertaintySignal(name, 0.9 if name in flags else 0.1, True, name in flags) for name in SIGNAL_NAMES
    )
    return UncertaintyProfile("q", signals)


# ---------- модель данных ----------


@pytest.mark.unit
class TestSignalModel:
    def test_signal_names_are_stable_contract(self):
        assert SIGNAL_NAMES == (
            "retrieval_quality",
            "retrieval_gap",
            "source_conflict",
            "self_consistency",
            "out_of_domain",
            "ambiguity",
        )

    @pytest.mark.parametrize("value", [-0.01, 1.01, float("nan")])
    def test_value_must_be_normalized(self, value):
        with pytest.raises(ValueError):
            UncertaintySignal("x", value)

    def test_boundary_values_allowed(self):
        assert UncertaintySignal("x", 0.0).value == 0.0
        assert UncertaintySignal("x", 1.0).value == 1.0

    def test_empty_name_rejected(self):
        with pytest.raises(ValueError):
            UncertaintySignal("", 0.5)

    def test_unavailable_signal_must_be_neutral(self):
        with pytest.raises(ValueError):
            UncertaintySignal("x", 0.5, available=False)
        with pytest.raises(ValueError):
            UncertaintySignal("x", 0.0, available=False, flagged=True)
        s = unavailable("x", "not_configured")
        assert (s.value, s.available, s.flagged, s.detail) == (0.0, False, False, "not_configured")

    def test_config_validation(self):
        with pytest.raises(ValueError):
            UncertaintyConfig(min_top_score=1.2)
        with pytest.raises(ValueError):
            UncertaintyConfig(min_agreement=-0.1)
        with pytest.raises(ValueError):
            UncertaintyConfig(gap_scale=0.0)
        assert UncertaintyConfig(min_top_score=1.0).min_top_score == 1.0


@pytest.mark.unit
class TestProfile:
    def test_duplicate_names_rejected(self):
        with pytest.raises(ValueError):
            UncertaintyProfile("q", (UncertaintySignal("a", 0.1), UncertaintySignal("a", 0.2)))

    def test_signals_list_converted_to_tuple(self):
        p = UncertaintyProfile("q", [UncertaintySignal("a", 0.1)])
        assert isinstance(p.signals, tuple)

    def test_signal_lookup(self):
        p = profile_with()
        assert p.signal(SIGNAL_AMBIGUITY).name == SIGNAL_AMBIGUITY
        with pytest.raises(KeyError):
            p.signal("nope")

    def test_flagged_keeps_order_and_ignores_unavailable(self):
        p = UncertaintyProfile(
            "q",
            (
                UncertaintySignal("a", 0.9, True, True),
                UncertaintySignal("b", 0.1, True, False),
                unavailable("c", "x"),
                UncertaintySignal("d", 0.8, True, True),
            ),
        )
        assert p.flagged == ("a", "d")

    def test_max_value_over_available_only(self):
        p = UncertaintyProfile("q", (UncertaintySignal("a", 0.2), UncertaintySignal("b", 0.7), unavailable("c", "x")))
        assert p.max_value == pytest.approx(0.7)
        assert UncertaintyProfile("q", (unavailable("c", "x"),)).max_value == 0.0
        assert UncertaintyProfile("q", ()).max_value == 0.0

    def test_to_dict_is_json_serializable(self):
        p = UncertaintyProfile("где мой заказ", (UncertaintySignal("a", 0.9, True, True, "d"), unavailable("b", "x")))
        data = json.loads(json.dumps(p.to_dict(), ensure_ascii=False))
        assert data["query"] == "где мой заказ"
        assert data["flagged"] == ["a"]
        assert data["max_value"] == pytest.approx(0.9)
        assert data["signals"][0] == {"name": "a", "value": 0.9, "available": True, "flagged": True, "detail": "d"}
        assert data["signals"][1]["available"] is False


# ---------- отдельные сигналы ----------


@pytest.mark.unit
class TestRetrievalSignals:
    def test_strong_top_is_not_flagged(self):
        s = retrieval_quality_signal([0.82, 0.4, 0.1])
        assert s.name == SIGNAL_RETRIEVAL_QUALITY
        assert s.value == pytest.approx(0.18)
        assert s.available and not s.flagged

    def test_weak_top_is_flagged(self):
        s = retrieval_quality_signal([0.31, 0.3])
        assert s.flagged
        assert s.value == pytest.approx(0.69)

    def test_threshold_is_inclusive_for_good_scores(self):
        assert not retrieval_quality_signal([0.5]).flagged
        assert retrieval_quality_signal([0.49]).flagged

    def test_no_context_is_maximum_uncertainty(self):
        s = retrieval_quality_signal([])
        assert s.value == 1.0 and s.available and s.flagged
        assert s.detail == "no_context"

    def test_scores_are_clamped_and_order_does_not_matter(self):
        assert retrieval_quality_signal([-0.5, 1.4]).value == 0.0
        assert retrieval_quality_signal([0.2, 0.9, 0.4]).value == pytest.approx(0.1)

    def test_nan_score_rejected(self):
        with pytest.raises(ValueError):
            retrieval_quality_signal([float("nan"), 0.5])

    def test_custom_threshold(self):
        cfg = UncertaintyConfig(min_top_score=0.8)
        assert retrieval_quality_signal([0.7], cfg).flagged

    def test_clear_winner_has_low_gap_uncertainty(self):
        s = retrieval_gap_signal([0.9, 0.5, 0.2])
        assert s.name == SIGNAL_RETRIEVAL_GAP
        assert s.value == 0.0  # разрыв 0.4 больше gap_scale 0.2
        assert not s.flagged

    def test_tiny_gap_is_flagged(self):
        s = retrieval_gap_signal([0.71, 0.70, 0.2])
        assert s.flagged
        assert s.value == pytest.approx(1.0 - 0.01 / 0.2)

    def test_gap_uses_sorted_scores(self):
        assert retrieval_gap_signal([0.2, 0.9, 0.5]).value == 0.0

    def test_gap_partial_value(self):
        s = retrieval_gap_signal([0.8, 0.7])
        assert s.value == pytest.approx(0.5)
        assert not s.flagged

    @pytest.mark.parametrize("scores", [[], [0.9]])
    def test_gap_needs_two_scores(self, scores):
        s = retrieval_gap_signal(scores)
        assert not s.available and not s.flagged and s.value == 0.0


@pytest.mark.unit
class TestConflictSignal:
    def test_no_findings(self):
        s = conflict_signal([])
        assert s.name == SIGNAL_SOURCE_CONFLICT
        assert s.value == 0.0 and s.available and not s.flagged

    def test_resolved_conflict_is_mild(self):
        s = conflict_signal([finding("confluence")])
        assert s.value == pytest.approx(DEFAULT_CONFIG.resolved_conflict_value)
        assert not s.flagged

    def test_unresolved_conflict_is_flagged(self):
        s = conflict_signal([finding("confluence"), finding(None, ConflictType.CONTRADICTORY_WITHIN_SOURCE)])
        assert s.value == 1.0 and s.flagged
        assert "total=2" in s.detail and "unresolved=1" in s.detail

    def test_custom_resolved_value(self):
        cfg = UncertaintyConfig(resolved_conflict_value=0.5)
        assert conflict_signal([finding("jira")], cfg).value == 0.5


@pytest.mark.unit
class TestSelfConsistency:
    def test_normalize_answer(self):
        assert normalize_answer("  Тариф  «Базовый» — 590 руб.  ") == "тариф «базовый» — 590 руб"
        assert normalize_answer("ДА!") == "да"
        assert normalize_answer("  ...  ") == ""

    def test_full_agreement(self):
        s = self_consistency_signal(["590 рублей", "590 Рублей.", " 590  рублей "])
        assert s.name == SIGNAL_SELF_CONSISTENCY
        assert s.value == 0.0 and not s.flagged

    def test_split_votes_flagged(self):
        s = self_consistency_signal(["590", "790", "590", "990", "1190"])
        assert s.value == pytest.approx(1 - 2 / 5)
        assert s.flagged  # согласие 0.4 < 0.6

    def test_agreement_threshold_is_inclusive(self):
        s = self_consistency_signal(["a", "a", "a", "b", "c"])  # 3/5 = 0.6
        assert not s.flagged
        assert s.value == pytest.approx(0.4)

    def test_blank_answers_are_dropped(self):
        s = self_consistency_signal(["590", "", "590", "  ."])
        assert s.available and s.value == 0.0

    def test_too_few_valid_samples_unavailable(self):
        for answers in ([], ["590"], ["590", "", " "]):
            s = self_consistency_signal(answers)
            assert not s.available and not s.flagged and s.value == 0.0

    def test_custom_normalizer(self):
        digits = lambda t: "".join(ch for ch in t if ch.isdigit())
        s = self_consistency_signal(["590 руб", "590 рублей", "по тарифу 590"], normalize=digits)
        assert s.value == 0.0

    def test_draw_samples_passes_seeds_and_skips_failures(self):
        sampler = ScriptedSampler(["a", RuntimeError("429"), "b", "c"])
        assert draw_samples(sampler, "q", 4) == ["a", "b", "c"]
        assert sampler.seeds == [0, 1, 2, 3]

    def test_draw_samples_validates_n(self):
        with pytest.raises(ValueError):
            draw_samples(ScriptedSampler([]), "q", 0)


@pytest.mark.unit
class TestDomainSignals:
    def test_in_domain_query(self):
        ood, amb = domain_signals(make_prediction(similarity=0.8, intent="tariff", intent_confidence=0.9))
        assert ood.name == SIGNAL_OUT_OF_DOMAIN and amb.name == SIGNAL_AMBIGUITY
        assert ood.value == pytest.approx(0.2) and not ood.flagged
        assert amb.value == pytest.approx(0.1) and not amb.flagged

    def test_out_of_domain_query(self):
        ood, _ = domain_signals(make_prediction(similarity=0.2))
        assert ood.flagged and ood.value == pytest.approx(0.8)

    def test_ood_boundary(self):
        ood, _ = domain_signals(make_prediction(similarity=DEFAULT_CONFIG.ood_min_similarity))
        assert not ood.flagged

    def test_unknown_intent_is_ambiguity(self):
        _, amb = domain_signals(make_prediction(intent=UNKNOWN_INTENT, intent_confidence=0.55))
        assert amb.flagged and amb.value == pytest.approx(0.45)

    def test_low_intent_confidence_is_ambiguity(self):
        _, amb = domain_signals(make_prediction(intent="refund", intent_confidence=0.5))
        assert amb.flagged

    def test_no_intent_labels_makes_ambiguity_unavailable(self):
        ood, amb = domain_signals(make_prediction(intent=None, intent_confidence=0.0))
        assert ood.available
        assert not amb.available and not amb.flagged

    def test_similarity_clamped(self):
        ood, _ = domain_signals(make_prediction(similarity=-0.3))
        assert ood.value == 1.0 and ood.flagged


# ---------- сбор профиля ----------


@pytest.mark.unit
class TestCollectUncertainty:
    def full_kwargs(self, **overrides):
        kwargs = dict(
            retrieval_scores=[0.8, 0.5],
            fragments=[fragment("confluence"), fragment("jira", source_type=SourceType.JIRA)],
            conflict_analyzer=FakeAnalyzer([]),
            sampler=ScriptedSampler(["590"] * 5),
            classifier=FakeClassifier(make_prediction()),
        )
        kwargs.update(overrides)
        return kwargs

    def test_all_signals_in_fixed_order(self):
        p = collect_uncertainty("тариф Базовый", **self.full_kwargs())
        assert tuple(s.name for s in p.signals) == SIGNAL_NAMES
        assert p.query == "тариф Базовый"
        assert p.flagged == ()
        assert all(s.available for s in p.signals)

    def test_nothing_configured_gives_all_unavailable(self):
        p = collect_uncertainty("q")
        assert tuple(s.name for s in p.signals) == SIGNAL_NAMES
        assert not any(s.available for s in p.signals)
        assert all(s.detail == "not_configured" for s in p.signals)

    def test_blank_query_and_bad_n_rejected(self):
        with pytest.raises(ValueError):
            collect_uncertainty("   ")
        with pytest.raises(ValueError):
            collect_uncertainty("q", n_samples=1)

    def test_new_service_without_docs_is_flagged(self):
        """История урока: вопрос о новой услуге, документов нет."""
        p = collect_uncertainty(
            "Как подключить новую услугу «Кредитные каникулы»?",
            retrieval_scores=[0.38, 0.37],
            sampler=ScriptedSampler(["по тарифу А", "по тарифу Б", "по тарифу А", "по тарифу В", "не знаю"]),
            classifier=FakeClassifier(make_prediction(similarity=0.6, intent=UNKNOWN_INTENT, intent_confidence=0.4)),
        )
        assert SIGNAL_RETRIEVAL_QUALITY in p.flagged
        assert SIGNAL_RETRIEVAL_GAP in p.flagged
        assert SIGNAL_SELF_CONSISTENCY in p.flagged
        assert SIGNAL_AMBIGUITY in p.flagged
        assert SIGNAL_OUT_OF_DOMAIN not in p.flagged

    def test_empty_retrieval_means_no_context(self):
        p = collect_uncertainty("q", retrieval_scores=[])
        assert p.signal(SIGNAL_RETRIEVAL_QUALITY).flagged
        assert not p.signal(SIGNAL_RETRIEVAL_GAP).available

    def test_conflict_analyzer_called_with_fragments(self):
        analyzer = FakeAnalyzer([finding(None)])
        frags = [fragment("confluence"), fragment("slack", source_type=SourceType.SLACK)]
        p = collect_uncertainty("q", fragments=frags, conflict_analyzer=analyzer)
        assert analyzer.calls == 1
        assert p.signal(SIGNAL_SOURCE_CONFLICT).flagged

    def test_single_fragment_skips_analyzer(self):
        analyzer = FakeAnalyzer([finding(None)])
        p = collect_uncertainty("q", fragments=[fragment()], conflict_analyzer=analyzer)
        assert analyzer.calls == 0
        s = p.signal(SIGNAL_SOURCE_CONFLICT)
        assert s.available and s.value == 0.0

    def test_fragments_without_analyzer_not_configured(self):
        p = collect_uncertainty("q", fragments=[fragment(), fragment("jira")])
        assert not p.signal(SIGNAL_SOURCE_CONFLICT).available

    def test_samples_requested_with_n_samples(self):
        sampler = ScriptedSampler(["a", "a", "a"])
        p = collect_uncertainty("q", sampler=sampler, n_samples=3)
        assert sampler.seeds == [0, 1, 2]
        assert p.signal(SIGNAL_SELF_CONSISTENCY).value == 0.0

    def test_failing_components_degrade_to_unavailable(self):
        p = collect_uncertainty(
            "q",
            retrieval_scores=[float("nan")],
            fragments=[fragment(), fragment("jira")],
            conflict_analyzer=FakeAnalyzer(error=KeyError("unknown source")),
            sampler=ScriptedSampler([RuntimeError("timeout")] * 5),
            classifier=FakeClassifier(error=RuntimeError("model not loaded")),
        )
        assert p.flagged == ()
        assert not any(s.available for s in p.signals)
        assert p.signal(SIGNAL_SOURCE_CONFLICT).detail == "error:KeyError"
        assert p.signal(SIGNAL_OUT_OF_DOMAIN).detail == "error:RuntimeError"
        assert p.signal(SIGNAL_RETRIEVAL_QUALITY).detail == "error:ValueError"
        assert p.signal(SIGNAL_SELF_CONSISTENCY).detail.startswith("valid_samples=0")

    def test_one_failure_does_not_hide_other_signals(self):
        p = collect_uncertainty(
            "q",
            retrieval_scores=[0.2],
            classifier=FakeClassifier(error=RuntimeError("boom")),
        )
        assert p.signal(SIGNAL_RETRIEVAL_QUALITY).flagged
        assert not p.signal(SIGNAL_OUT_OF_DOMAIN).available

    def test_classifier_receives_the_query(self):
        clf = FakeClassifier(make_prediction())
        collect_uncertainty("вопрос про договор", classifier=clf)
        assert clf.queries == ["вопрос про договор"]

    def test_profile_is_json_serializable(self):
        p = collect_uncertainty("q", **self.full_kwargs())
        json.dumps(p.to_dict(), ensure_ascii=False)


# ---------- решение «отвечать или нет» ----------


@pytest.mark.unit
class TestAnswerability:
    def test_clean_profile_answers(self):
        d = decide_answerability(profile_with())
        assert d.action is AnswerAction.ANSWER and d.answers
        assert d.next_step == NEXT_NONE
        assert d.reasons == ()

    def test_no_evidence_refuses_with_handoff(self):
        d = decide_answerability(profile_with(**{SIGNAL_RETRIEVAL_QUALITY: 1}))
        assert d.action is AnswerAction.REFUSE and not d.answers
        assert d.next_step == NEXT_HANDOFF
        assert d.reasons == (SIGNAL_RETRIEVAL_QUALITY,)

    def test_out_of_domain_wins_over_everything(self):
        d = decide_answerability(
            profile_with(**{SIGNAL_OUT_OF_DOMAIN: 1, SIGNAL_RETRIEVAL_QUALITY: 1, SIGNAL_AMBIGUITY: 1})
        )
        assert d.action is AnswerAction.REFUSE
        assert d.next_step == NEXT_OUT_OF_SCOPE
        assert set(d.reasons) == {SIGNAL_OUT_OF_DOMAIN, SIGNAL_RETRIEVAL_QUALITY, SIGNAL_AMBIGUITY}

    def test_ambiguity_alone_asks_clarification(self):
        d = decide_answerability(profile_with(**{SIGNAL_AMBIGUITY: 1}))
        assert d.action is AnswerAction.CLARIFY
        assert d.next_step == NEXT_CLARIFY

    def test_evidence_problem_beats_ambiguity(self):
        d = decide_answerability(profile_with(**{SIGNAL_AMBIGUITY: 1, SIGNAL_SOURCE_CONFLICT: 1}))
        assert d.action is AnswerAction.REFUSE
        assert d.next_step == NEXT_HANDOFF

    def test_unresolved_conflict_refuses(self):
        d = decide_answerability(profile_with(**{SIGNAL_SOURCE_CONFLICT: 1}))
        assert (d.action, d.next_step) == (AnswerAction.REFUSE, NEXT_HANDOFF)

    def test_inconsistent_samples_refuse(self):
        d = decide_answerability(profile_with(**{SIGNAL_SELF_CONSISTENCY: 1}))
        assert (d.action, d.next_step) == (AnswerAction.REFUSE, NEXT_HANDOFF)

    def test_weak_gap_signal_alone_does_not_refuse(self):
        d = decide_answerability(profile_with(**{SIGNAL_RETRIEVAL_GAP: 1}))
        assert d.action is AnswerAction.ANSWER
        assert d.reasons == (SIGNAL_RETRIEVAL_GAP,)

    def test_unavailable_signals_are_ignored(self):
        p = UncertaintyProfile("q", tuple(unavailable(n, "not_configured") for n in SIGNAL_NAMES))
        assert decide_answerability(p).action is AnswerAction.ANSWER

    def test_rules_cover_known_signals(self):
        assert {name for name, _, _ in DECISION_RULES} <= set(SIGNAL_NAMES)
        for _, action, next_step in DECISION_RULES:
            assert action is not AnswerAction.ANSWER
            assert next_step in REFUSAL_TEMPLATES

    def test_render_refusal(self):
        for step in (NEXT_CLARIFY, NEXT_OUT_OF_SCOPE, NEXT_HANDOFF):
            action = AnswerAction.CLARIFY if step == NEXT_CLARIFY else AnswerAction.REFUSE
            text = render_refusal(AnswerDecision(action, step, ("x",)))
            assert text == REFUSAL_TEMPLATES[step]
            assert text

    def test_render_refusal_rejects_answer(self):
        with pytest.raises(ValueError):
            render_refusal(AnswerDecision(AnswerAction.ANSWER, NEXT_NONE, ()))

    def test_end_to_end_new_service_gets_handoff_not_guess(self):
        p = collect_uncertainty(
            "Как подключить новую услугу?",
            retrieval_scores=[0.35, 0.33],
            classifier=FakeClassifier(make_prediction(similarity=0.7)),
        )
        d = decide_answerability(p)
        assert d.action is AnswerAction.REFUSE
        assert "оператор" in render_refusal(d)


@pytest.mark.integration
class TestUncertaintyIntegration:
    def test_with_real_classifier_and_retriever(self):
        pytest.skip("Требуется обученный EmbeddingClassifier и запущенный Qdrant — запускается вручную")
