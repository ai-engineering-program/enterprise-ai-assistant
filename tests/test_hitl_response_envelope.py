from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.api import routes
from app.hitl.confidence import LEVEL_HIGH, LEVEL_LOW, LEVEL_MEDIUM, ConfidenceResult
from app.hitl.response_envelope import (
    ACTION_CLARIFY,
    ACTION_HANDOFF,
    ACTION_OUT_OF_SCOPE,
    ACTION_USE,
    ACTION_VERIFY,
    ACTION_WAIT_REVIEW,
    ALL_LEVELS,
    CAVEAT_CONFLICT,
    CAVEAT_STALE,
    CAVEAT_VERIFY,
    DEFAULT_POLICY,
    MAX_CAVEATS,
    REVIEW_APPROVED,
    REVIEW_HANDED_OFF,
    REVIEW_NONE,
    REVIEW_PENDING,
    REVIEW_REJECTED,
    Caveat,
    ResponseEnvelope,
    ReviewInfo,
    Source,
    UsageRecord,
    WordingPolicy,
    build_envelope,
    build_refusal,
    cap_level,
    choose_action,
    feedback_options,
    review_status_from,
    select_caveats,
    select_sources,
    trust_report,
)
from app.hitl.review_queue import VERDICT_APPROVE, VERDICT_REJECT, ReviewItem, ReviewResult
from app.hitl.uncertainty import (
    NEXT_CLARIFY,
    NEXT_HANDOFF,
    NEXT_NONE,
    NEXT_OUT_OF_SCOPE,
    REFUSAL_TEMPLATES,
    AnswerAction,
    AnswerDecision,
)
from app.rag.retriever import RetrievedChunk


# ----------------------------------------------------------------------------------------
# Помощники
# ----------------------------------------------------------------------------------------

SRC_REFUND = Source(doc_id="refund_policy", title="Регламент возвратов", locator="п. 4.2")
SRC_TARIFF = Source(doc_id="tariffs", title="Тарифы 2026")


def conf(level: str, value: float = 0.9) -> ConfidenceResult:
    return ConfidenceResult(raw=value, confidence=value, level=level, calibrated=True, missing=())


ANSWER = AnswerDecision(AnswerAction.ANSWER, NEXT_NONE, ())


def review_result(consensus):
    item = ReviewItem(item_id="r1", payload="ответ")
    return ReviewResult(
        item=item,
        reason="low_confidence",
        verdicts=(("rev-1", consensus or VERDICT_APPROVE),),
        consensus=consensus,
        unanimous=consensus is not None,
        enqueued_at=0.0,
        completed_at=60.0,
        sla_met=True,
    )


def make_envelope(**overrides) -> ResponseEnvelope:
    data = dict(
        text="Возврат возможен в течение 14 дней.",
        level=LEVEL_HIGH,
        confidence=0.9,
        sources=(SRC_REFUND,),
        action=ACTION_USE,
    )
    data.update(overrides)
    return ResponseEnvelope(**data)


# ----------------------------------------------------------------------------------------
# Задание 1: контракт и правила выбора формулировок
# ----------------------------------------------------------------------------------------


@pytest.mark.unit
class TestContract:
    def test_valid_envelope(self):
        env = make_envelope()
        assert env.answered is True
        assert env.review.status == REVIEW_NONE
        assert env.version == 1

    def test_high_level_requires_sources(self):
        with pytest.raises(ValidationError):
            make_envelope(sources=())

    def test_medium_without_sources_is_allowed_but_not_verify(self):
        env = make_envelope(level=LEVEL_MEDIUM, sources=(), action=ACTION_HANDOFF)
        assert env.action == ACTION_HANDOFF
        with pytest.raises(ValidationError):
            make_envelope(level=LEVEL_MEDIUM, sources=(), action=ACTION_VERIFY)

    def test_unknown_level_or_action_rejected(self):
        with pytest.raises(ValidationError):
            make_envelope(level="very_high")
        with pytest.raises(ValidationError):
            make_envelope(action="do_whatever")

    def test_blank_text_rejected(self):
        with pytest.raises(ValidationError):
            make_envelope(text="   ")

    def test_answer_cannot_ask_for_clarification(self):
        with pytest.raises(ValidationError):
            make_envelope(action=ACTION_CLARIFY)
        with pytest.raises(ValidationError):
            make_envelope(action=ACTION_OUT_OF_SCOPE)

    def test_refusal_rules(self):
        ok = ResponseEnvelope(
            text="Передаю оператору.", answered=False, level=LEVEL_LOW, confidence=None, action=ACTION_HANDOFF
        )
        assert ok.answered is False
        with pytest.raises(ValidationError):  # у отказа нет действия «используйте»
            ResponseEnvelope(text="x", answered=False, level=LEVEL_LOW, action=ACTION_USE)
        with pytest.raises(ValidationError):  # отказ не бывает уверенным
            ResponseEnvelope(text="x", answered=False, level=LEVEL_HIGH, action=ACTION_HANDOFF)
        with pytest.raises(ValidationError):  # у отказа нет источников
            ResponseEnvelope(
                text="x", answered=False, level=LEVEL_LOW, action=ACTION_HANDOFF, sources=(SRC_REFUND,)
            )

    def test_duplicate_caveats_rejected(self):
        c = Caveat(code=CAVEAT_STALE, text="Документ мог устареть.")
        with pytest.raises(ValidationError):
            make_envelope(caveats=(c, c))

    def test_extra_fields_forbidden_and_frozen(self):
        with pytest.raises(ValidationError):
            make_envelope(bonus="x")
        env = make_envelope()
        with pytest.raises(ValidationError):
            env.text = "другое"

    def test_confidence_range(self):
        with pytest.raises(ValidationError):
            make_envelope(confidence=1.5)

    def test_client_dict_hides_confidence(self):
        env = make_envelope(confidence=0.87)
        client = env.to_client_dict()
        assert "confidence" not in client
        assert client["level"] == LEVEL_HIGH
        assert client["sources"][0]["locator"] == "п. 4.2"
        assert env.to_internal_dict()["confidence"] == 0.87

    def test_client_dict_is_json_serializable(self):
        import json

        json.dumps(make_envelope().to_client_dict())


@pytest.mark.unit
class TestSelectSources:
    def test_dedup_by_doc_and_locator(self):
        a = Source(doc_id="d1", title="Doc 1", locator="п. 1")
        dup = Source(doc_id="d1", title="Doc 1 (копия)", locator="п. 1")
        other_place = Source(doc_id="d1", title="Doc 1", locator="п. 2")
        assert select_sources([a, dup, other_place]) == (a, other_place)

    def test_sources_with_locator_come_first_stable(self):
        no_loc_1 = Source(doc_id="a", title="A")
        with_loc = Source(doc_id="b", title="B", locator="п. 3")
        no_loc_2 = Source(doc_id="c", title="C")
        with_loc_2 = Source(doc_id="d", title="D", locator="п. 1")
        result = select_sources([no_loc_1, with_loc, no_loc_2, with_loc_2], limit=4)
        assert [s.doc_id for s in result] == ["b", "d", "a", "c"]

    def test_limit_applies_after_ordering(self):
        sources = [Source(doc_id=f"d{i}", title="t") for i in range(5)] + [
            Source(doc_id="best", title="t", locator="п. 9")
        ]
        result = select_sources(sources, limit=3)
        assert len(result) == 3
        assert result[0].doc_id == "best"

    def test_zero_limit_and_negative_limit(self):
        assert select_sources([SRC_REFUND], limit=0) == ()
        with pytest.raises(ValueError):
            select_sources([SRC_REFUND], limit=-1)

    def test_default_limit_is_three(self):
        sources = [Source(doc_id=f"d{i}", title="t") for i in range(10)]
        assert len(select_sources(sources)) == 3


@pytest.mark.unit
class TestCapLevel:
    def test_high_without_sources_drops_to_medium(self):
        assert cap_level(LEVEL_HIGH, False) == LEVEL_MEDIUM

    def test_other_cases_unchanged(self):
        assert cap_level(LEVEL_HIGH, True) == LEVEL_HIGH
        assert cap_level(LEVEL_MEDIUM, False) == LEVEL_MEDIUM
        assert cap_level(LEVEL_LOW, False) == LEVEL_LOW

    def test_unknown_level(self):
        with pytest.raises(ValueError):
            cap_level("sure", True)


@pytest.mark.unit
class TestSelectCaveats:
    def codes(self, caveats):
        return [c.code for c in caveats]

    def test_high_level_without_findings_has_no_caveats(self):
        assert select_caveats(LEVEL_HIGH) == ()

    def test_medium_gets_single_verify_caveat(self):
        result = select_caveats(LEVEL_MEDIUM)
        assert self.codes(result) == [CAVEAT_VERIFY]
        assert result[0].text == DEFAULT_POLICY.caveat_texts[CAVEAT_VERIFY]

    def test_low_gets_verify_caveat(self):
        assert self.codes(select_caveats(LEVEL_LOW)) == [CAVEAT_VERIFY]

    def test_human_approval_removes_generic_verify(self):
        assert select_caveats(LEVEL_MEDIUM, review_status=REVIEW_APPROVED) == ()

    def test_pending_review_keeps_verify(self):
        assert self.codes(select_caveats(LEVEL_MEDIUM, review_status=REVIEW_PENDING)) == [CAVEAT_VERIFY]

    def test_specific_caveats_for_high_level(self):
        result = select_caveats(LEVEL_HIGH, stale=True)
        assert self.codes(result) == [CAVEAT_STALE]

    def test_limit_drops_least_important_first(self):
        result = select_caveats(LEVEL_MEDIUM, conflict=True, stale=True)
        assert len(result) == MAX_CAVEATS == 2
        assert self.codes(result) == [CAVEAT_CONFLICT, CAVEAT_STALE]

    def test_priority_order_is_fixed(self):
        policy = WordingPolicy(max_caveats=3)
        result = select_caveats(LEVEL_LOW, conflict=True, stale=True, policy=policy)
        assert self.codes(result) == [CAVEAT_CONFLICT, CAVEAT_STALE, CAVEAT_VERIFY]

    def test_zero_limit_means_no_caveats(self):
        policy = WordingPolicy(max_caveats=0)
        assert select_caveats(LEVEL_LOW, conflict=True, policy=policy) == ()

    def test_validation(self):
        with pytest.raises(ValueError):
            select_caveats("sure")
        with pytest.raises(ValueError):
            select_caveats(LEVEL_HIGH, review_status="maybe")


@pytest.mark.unit
class TestChooseAction:
    def test_by_level_without_review(self):
        assert choose_action(LEVEL_HIGH) == ACTION_USE
        assert choose_action(LEVEL_MEDIUM) == ACTION_VERIFY
        assert choose_action(LEVEL_LOW) == ACTION_HANDOFF

    def test_verify_requires_a_source(self):
        assert choose_action(LEVEL_MEDIUM, has_sources=False) == ACTION_HANDOFF

    def test_human_approval_allows_use_at_any_level(self):
        for level in (LEVEL_HIGH, LEVEL_MEDIUM, LEVEL_LOW):
            assert choose_action(level, review_status=REVIEW_APPROVED, has_sources=False) == ACTION_USE

    def test_rejected_and_handed_off_go_to_operator(self):
        for status in (REVIEW_REJECTED, REVIEW_HANDED_OFF):
            assert choose_action(LEVEL_HIGH, review_status=status) == ACTION_HANDOFF

    def test_pending_review_blocks_only_non_high(self):
        assert choose_action(LEVEL_MEDIUM, review_status=REVIEW_PENDING) == ACTION_WAIT_REVIEW
        assert choose_action(LEVEL_LOW, review_status=REVIEW_PENDING) == ACTION_WAIT_REVIEW
        # выборочная проверка уверенного ответа не должна задерживать пользователя
        assert choose_action(LEVEL_HIGH, review_status=REVIEW_PENDING) == ACTION_USE

    def test_validation(self):
        with pytest.raises(ValueError):
            choose_action("sure")
        with pytest.raises(ValueError):
            choose_action(LEVEL_HIGH, review_status="maybe")


@pytest.mark.unit
class TestReviewStatusFrom:
    def test_no_result(self):
        assert review_status_from(None) == REVIEW_NONE
        assert review_status_from(None, handed_off=True) == REVIEW_HANDED_OFF

    def test_consensus_maps_to_status(self):
        assert review_status_from(review_result(VERDICT_APPROVE)) == REVIEW_APPROVED
        assert review_status_from(review_result(VERDICT_REJECT)) == REVIEW_REJECTED

    def test_tie_is_still_pending(self):
        assert review_status_from(review_result(None)) == REVIEW_PENDING

    def test_result_wins_over_handoff_flag(self):
        assert review_status_from(review_result(VERDICT_APPROVE), handed_off=True) == REVIEW_APPROVED

    def test_unknown_verdict_is_not_approval(self):
        assert review_status_from(review_result("needs_edit")) == REVIEW_PENDING


# ----------------------------------------------------------------------------------------
# Задание 2: построители, обратная связь, метрики доверия, endpoint /query
# ----------------------------------------------------------------------------------------


@pytest.mark.unit
class TestBuildEnvelope:
    def test_high_confidence_with_source(self):
        env = build_envelope("  Возврат возможен.  ", conf(LEVEL_HIGH, 0.93), sources=[SRC_REFUND])
        assert env.text == "Возврат возможен."
        assert env.answered is True
        assert env.level == LEVEL_HIGH
        assert env.action == ACTION_USE
        assert env.caveats == ()
        assert env.headline == DEFAULT_POLICY.level_headlines[LEVEL_HIGH]
        assert env.confidence == 0.93
        assert env.review.status == REVIEW_NONE

    def test_medium_confidence_asks_to_verify_in_source(self):
        env = build_envelope("Ответ.", conf(LEVEL_MEDIUM, 0.7), sources=[SRC_REFUND])
        assert env.action == ACTION_VERIFY
        assert [c.code for c in env.caveats] == [CAVEAT_VERIFY]
        assert env.sources[0].locator == "п. 4.2"

    def test_high_without_sources_is_capped_and_goes_to_operator(self):
        env = build_envelope("Ответ из головы модели.", conf(LEVEL_HIGH, 0.95))
        assert env.level == LEVEL_MEDIUM
        assert env.action == ACTION_HANDOFF
        assert env.sources == ()

    def test_low_confidence_goes_to_operator(self):
        env = build_envelope("Черновик.", conf(LEVEL_LOW, 0.3), sources=[SRC_REFUND])
        assert env.action == ACTION_HANDOFF
        assert env.headline == DEFAULT_POLICY.level_headlines[LEVEL_LOW]

    def test_sources_are_deduplicated_and_limited(self):
        many = [Source(doc_id=f"d{i}", title="t") for i in range(6)] + [SRC_REFUND, SRC_REFUND]
        env = build_envelope("Ответ.", conf(LEVEL_HIGH), sources=many)
        assert len(env.sources) == 3
        assert env.sources[0] == SRC_REFUND

    def test_not_found_and_flags_are_passed_through(self):
        env = build_envelope(
            "Ответ.",
            conf(LEVEL_HIGH),
            sources=[SRC_TARIFF],
            not_found=["условия возврата для подарочных карт"],
            stale=True,
        )
        assert env.not_found == ("условия возврата для подарочных карт",)
        assert [c.code for c in env.caveats] == [CAVEAT_STALE]

    def test_human_approval(self):
        env = build_envelope(
            "Ответ.", conf(LEVEL_MEDIUM, 0.6), sources=[SRC_REFUND], review=review_result(VERDICT_APPROVE)
        )
        assert env.review.status == REVIEW_APPROVED
        assert env.action == ACTION_USE
        assert env.caveats == ()
        assert env.headline == DEFAULT_POLICY.approved_headline

    def test_pending_review(self):
        env = build_envelope("Ответ.", conf(LEVEL_MEDIUM), sources=[SRC_REFUND], review=review_result(None))
        assert env.review.status == REVIEW_PENDING
        assert env.action == ACTION_WAIT_REVIEW
        assert env.headline == DEFAULT_POLICY.pending_headline

    def test_rejected_by_reviewer_is_not_shown(self):
        env = build_envelope(
            "Неверный ответ.", conf(LEVEL_HIGH), sources=[SRC_REFUND], review=review_result(VERDICT_REJECT)
        )
        assert env.answered is False
        assert "Неверный" not in env.text
        assert env.text == REFUSAL_TEMPLATES[NEXT_HANDOFF]
        assert env.review.status == REVIEW_REJECTED
        assert env.action == ACTION_HANDOFF

    def test_refusal_decision_replaces_answer(self):
        decision = AnswerDecision(AnswerAction.REFUSE, NEXT_HANDOFF, ("retrieval_quality",))
        env = build_envelope("Выдуманный ответ.", conf(LEVEL_MEDIUM), decision=decision, sources=[SRC_REFUND])
        assert env.answered is False
        assert env.text == REFUSAL_TEMPLATES[NEXT_HANDOFF]
        assert env.sources == ()

    def test_answer_decision_does_not_change_anything(self):
        with_decision = build_envelope("Ответ.", conf(LEVEL_HIGH), decision=ANSWER, sources=[SRC_REFUND])
        without = build_envelope("Ответ.", conf(LEVEL_HIGH), sources=[SRC_REFUND])
        assert with_decision == without

    def test_handed_off_flag(self):
        env = build_envelope("Ответ.", conf(LEVEL_LOW), sources=[SRC_REFUND], handed_off=True)
        assert env.review.status == REVIEW_HANDED_OFF
        assert env.action == ACTION_HANDOFF

    def test_blank_text_is_error(self):
        with pytest.raises(ValueError):
            build_envelope("  ", conf(LEVEL_HIGH), sources=[SRC_REFUND])

    def test_custom_policy_limits(self):
        policy = WordingPolicy(max_sources=1)
        env = build_envelope("Ответ.", conf(LEVEL_HIGH), sources=[SRC_REFUND, SRC_TARIFF], policy=policy)
        assert len(env.sources) == 1

    def test_envelope_text_has_no_percentages(self):
        env = build_envelope("Ответ.", conf(LEVEL_MEDIUM, 0.87), sources=[SRC_REFUND])
        client = env.to_client_dict()
        assert "87" not in str(client)
        assert "confidence" not in client


@pytest.mark.unit
class TestBuildRefusal:
    @pytest.mark.parametrize(
        "next_step, action",
        [
            (NEXT_CLARIFY, ACTION_CLARIFY),
            (NEXT_OUT_OF_SCOPE, ACTION_OUT_OF_SCOPE),
            (NEXT_HANDOFF, ACTION_HANDOFF),
        ],
    )
    def test_action_and_text_from_decision(self, next_step, action):
        kind = AnswerAction.CLARIFY if next_step == NEXT_CLARIFY else AnswerAction.REFUSE
        env = build_refusal(AnswerDecision(kind, next_step, ("x",)))
        assert env.answered is False
        assert env.action == action
        assert env.text == REFUSAL_TEMPLATES[next_step]
        assert env.level == LEVEL_LOW
        assert env.confidence is None
        assert env.headline == DEFAULT_POLICY.refusal_headlines[action]

    def test_handoff_sets_review_status(self):
        env = build_refusal(AnswerDecision(AnswerAction.REFUSE, NEXT_HANDOFF, ()))
        assert env.review.status == REVIEW_HANDED_OFF
        env = build_refusal(AnswerDecision(AnswerAction.CLARIFY, NEXT_CLARIFY, ()))
        assert env.review.status == REVIEW_NONE

    def test_not_found_is_kept(self):
        env = build_refusal(
            AnswerDecision(AnswerAction.REFUSE, NEXT_HANDOFF, ()), not_found=["тариф для юрлиц"]
        )
        assert env.not_found == ("тариф для юрлиц",)

    def test_answer_decision_is_error(self):
        with pytest.raises(ValueError):
            build_refusal(ANSWER)


@pytest.mark.unit
class TestFeedbackOptions:
    def test_answered_envelope(self):
        options = feedback_options(make_envelope())
        assert options == ("factual_error", "outdated", "irrelevant", "incomplete", "bad_source", "other")

    def test_other_is_always_last(self):
        for env in (make_envelope(), make_envelope(level=LEVEL_MEDIUM, sources=(), action=ACTION_HANDOFF)):
            assert feedback_options(env)[-1] == "other"

    def test_no_sources_no_bad_source_reason(self):
        env = make_envelope(level=LEVEL_MEDIUM, sources=(), action=ACTION_HANDOFF)
        assert "bad_source" not in feedback_options(env)

    def test_stale_caveat_puts_outdated_first(self):
        env = build_envelope("Ответ.", conf(LEVEL_HIGH), sources=[SRC_REFUND], stale=True)
        options = feedback_options(env)
        assert options[0] == "outdated"
        assert options.count("outdated") == 1

    def test_refusal(self):
        env = build_refusal(AnswerDecision(AnswerAction.REFUSE, NEXT_HANDOFF, ()))
        assert feedback_options(env) == ("irrelevant", "other")


@pytest.mark.unit
class TestTrustReport:
    def records(self):
        # high: 10 ответов, 9 верных; следовали 10 (один раз ошибочно)
        # medium: 10 ответов, 6 верных; следовали 5 (две ошибки, у трёх верных не последовали)
        out = [UsageRecord(LEVEL_HIGH, True, True)] * 9 + [UsageRecord(LEVEL_HIGH, True, False)]
        out += [UsageRecord(LEVEL_MEDIUM, True, True)] * 3
        out += [UsageRecord(LEVEL_MEDIUM, True, False)] * 2
        out += [UsageRecord(LEVEL_MEDIUM, False, True)] * 3
        out += [UsageRecord(LEVEL_MEDIUM, False, False)] * 2
        return out

    def test_per_level_stats(self):
        report = trust_report(self.records())
        high = report[LEVEL_HIGH]
        assert high.n == 10
        assert high.follow_rate == pytest.approx(1.0)
        assert high.accuracy == pytest.approx(0.9)
        assert high.overtrust_rate == pytest.approx(0.1)
        assert high.undertrust_rate == pytest.approx(0.0)
        assert high.trust_gap == pytest.approx(0.1)
        medium = report[LEVEL_MEDIUM]
        assert medium.follow_rate == pytest.approx(0.5)
        assert medium.accuracy == pytest.approx(0.6)
        assert medium.overtrust_rate == pytest.approx(0.2)
        assert medium.undertrust_rate == pytest.approx(0.3)
        assert medium.trust_gap == pytest.approx(-0.1)

    def test_overall_row(self):
        report = trust_report(self.records())
        total = report[ALL_LEVELS]
        assert total.n == 20
        assert total.overtrust_rate == pytest.approx(3 / 20)
        assert total.undertrust_rate == pytest.approx(3 / 20)

    def test_levels_without_records_are_absent_and_order_is_fixed(self):
        report = trust_report(self.records())
        assert list(report) == [LEVEL_HIGH, LEVEL_MEDIUM, ALL_LEVELS]
        assert LEVEL_LOW not in report

    def test_empty_input(self):
        assert trust_report([]) == {}

    def test_unknown_level(self):
        with pytest.raises(ValueError):
            trust_report([UsageRecord("sure", True, True)])

    def test_same_trust_at_every_level_is_the_story_failure(self):
        # «87%» не различал 55% и 95%: пользователи следовали ответам одинаково, ошибочные действия — там, где ответы неверны
        records = [UsageRecord(LEVEL_HIGH, True, True)] * 19 + [UsageRecord(LEVEL_HIGH, True, False)]
        records += [UsageRecord(LEVEL_LOW, True, True)] * 11 + [UsageRecord(LEVEL_LOW, True, False)] * 9
        report = trust_report(records)
        assert report[LEVEL_LOW].trust_gap > 0.4
        assert report[LEVEL_LOW].trust_gap > report[LEVEL_HIGH].trust_gap * 5


# ----------------------------------------------------------------------------------------
# Подключение к /query
# ----------------------------------------------------------------------------------------

CHUNK = RetrievedChunk(text="Возврат возможен в течение 14 дней.", source="refund_policy", score=0.91)


def _assessment(level, value, decision):
    return lambda query, docs: (conf(level, value), decision)


@pytest.fixture()
def client(monkeypatch):
    async def retrieve(query):
        return [CHUNK]

    monkeypatch.setattr(routes, "_retrieve_primary", retrieve)
    return TestClient(routes_app())


def routes_app():
    from app.main import app

    return app


@pytest.mark.unit
class TestQueryWiring:
    def test_default_response_is_unchanged(self, client):
        response = client.post("/query", json={"text": "Можно вернуть товар?"})
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert "answer" in data
        assert "envelope" not in data
        assert "X-Response-Time-Ms" in response.headers

    def test_envelope_flag_false_is_default(self, client):
        data = client.post("/query", json={"text": "Можно вернуть товар?", "envelope": False}).json()
        assert "envelope" not in data

    def test_sources_from_docs(self):
        sources = routes._sources_from_docs([CHUNK])
        assert len(sources) == 1
        assert sources[0].doc_id == "refund_policy"
        assert routes._sources_from_docs([]) == []

    def test_envelope_for_confident_answer(self, client, monkeypatch):
        monkeypatch.setattr(routes, "_assess_answer", _assessment(LEVEL_HIGH, 0.93, ANSWER))
        response = client.post("/query", json={"text": "Можно вернуть товар?", "envelope": True})
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        envelope = data["envelope"]
        assert data["answer"] == envelope["text"]
        assert envelope["level"] == LEVEL_HIGH
        assert envelope["action"] == ACTION_USE
        assert envelope["sources"][0]["doc_id"] == "refund_policy"
        assert envelope["review"]["status"] == REVIEW_NONE
        assert "confidence" not in envelope
        assert "X-Response-Time-Ms" in response.headers

    def test_envelope_for_medium_answer_asks_to_verify(self, client, monkeypatch):
        monkeypatch.setattr(routes, "_assess_answer", _assessment(LEVEL_MEDIUM, 0.7, ANSWER))
        envelope = client.post("/query", json={"text": "q", "envelope": True}).json()["envelope"]
        assert envelope["level"] == LEVEL_MEDIUM
        assert envelope["action"] == ACTION_VERIFY
        assert [c["code"] for c in envelope["caveats"]] == [CAVEAT_VERIFY]

    def test_envelope_for_refusal(self, client, monkeypatch):
        decision = AnswerDecision(AnswerAction.REFUSE, NEXT_HANDOFF, ("retrieval_quality",))
        monkeypatch.setattr(routes, "_assess_answer", _assessment(LEVEL_LOW, 0.2, decision))
        response = client.post("/query", json={"text": "q", "envelope": True})
        assert response.status_code == 200
        data = response.json()
        assert data["answer"] == REFUSAL_TEMPLATES[NEXT_HANDOFF]
        assert data["envelope"]["answered"] is False
        assert data["envelope"]["sources"] == []
        assert data["envelope"]["action"] == ACTION_HANDOFF

    def test_old_clients_keep_working_when_assessment_is_broken(self, client, monkeypatch):
        def boom(query, docs):
            raise RuntimeError("scorer down")

        monkeypatch.setattr(routes, "_assess_answer", boom)
        response = client.post("/query", json={"text": "q"})
        assert response.status_code == 200
        assert "envelope" not in response.json()


def _hitl_ready() -> bool:
    try:
        from app.hitl.confidence import ConfidenceScorer
        from app.hitl.uncertainty import collect_uncertainty

        result = ConfidenceScorer().score(collect_uncertainty("q", retrieval_scores=[0.9]))
        return isinstance(result, ConfidenceResult) and isinstance(result.confidence, float)
    except Exception:
        return False


@pytest.mark.unit
class TestRealAssessment:
    """Работает, когда выполнены задания уроков 6.1 и 6.2 (иначе пропускается)."""

    def test_assess_answer_returns_confidence_and_decision(self):
        if not _hitl_ready():
            pytest.skip("нужны задания уроков 6.1 и 6.2")
        confidence, decision = routes._assess_answer("Можно вернуть товар?", [CHUNK])
        assert isinstance(confidence, ConfidenceResult)
        assert isinstance(decision, AnswerDecision)
        assert confidence.level in (LEVEL_HIGH, LEVEL_MEDIUM, LEVEL_LOW)

    def test_empty_retrieval_leads_to_refusal_envelope(self, monkeypatch):
        if not _hitl_ready():
            pytest.skip("нужны задания уроков 6.1 и 6.2")

        async def retrieve(query):
            return []

        monkeypatch.setattr(routes, "_retrieve_primary", retrieve)
        data = TestClient(routes_app()).post("/query", json={"text": "Можно вернуть товар?", "envelope": True}).json()
        assert data["envelope"]["answered"] is False


@pytest.mark.integration
class TestEnvelopeIntegration:
    def test_full_stack_with_real_retrieval(self):
        pytest.skip("Нужен запущенный Qdrant и реальная LLM — проверьте вручную: curl с envelope=true")
