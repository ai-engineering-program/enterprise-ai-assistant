from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from app.agents import checkpoints
from app.agents.checkpoints import NotWaitingError, run_or_resume, thread_status
from app.agents.trajectory import (
    KIND_FINAL,
    KIND_MODEL_ERROR,
    KIND_TOOL_CALL,
    KIND_UNKNOWN_TOOL,
    Trajectory,
    TrajectoryStep,
)
from app.flywheel.llm_labeling import SOURCE_EXPERT, LabelRecord, LabelStore
from app.hitl.confidence import LEVEL_HIGH, LEVEL_LOW, LEVEL_MEDIUM, ConfidenceResult
from app.hitl.escalation import (
    ACTION_ACCEPTED,
    ACTION_EDITED,
    ACTION_REWRITTEN,
    DEFAULT_POLICY,
    DEFAULT_TABLE,
    KIND_ESCALATION,
    KIND_ESCALATION_RESOLUTION,
    PRIORITY_HIGH,
    PRIORITY_NORMAL,
    PRIORITY_URGENT,
    TICKET_CLAIMED,
    TICKET_OPEN,
    TICKET_RESOLVED,
    TRIGGER_HIGH_RISK,
    TRIGGER_LOW_CONFIDENCE,
    TRIGGER_REPEATED_FAILURE,
    TRIGGER_SENSITIVE_TOPIC,
    TRIGGER_USER_REQUEST,
    TRIGGERS,
    EscalationDecision,
    EscalationDesk,
    EscalationPolicy,
    EscalationSignals,
    HandoffPacket,
    HumanResolution,
    RoutingTable,
    TicketStateError,
    UnknownTicketError,
    build_packet,
    classify_resolution,
    count_failures,
    deliver_resolution,
    detect_topics,
    detect_user_request,
    evaluate_escalation,
    escalation_request,
    make_escalation_gate,
    make_graph_resumer,
    render_packet,
    resolution_answer,
    resolution_to_label,
    route_escalation,
    ticket_id_for,
    waiting_message,
)

# --------------------------------------------------------------------------
# Вспомогательные построители
# --------------------------------------------------------------------------


class Clock:
    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def conf(level: str, value: float = 0.4) -> ConfidenceResult:
    return ConfidenceResult(raw=value, confidence=value, level=level, calibrated=True, missing=())


def tool_step(n: int, tool: str = "orders__get", obs: str = "Заказ ORD-1: доставлен", **over: Any) -> TrajectoryStep:
    args = over.pop("arguments", {"order_id": "ORD-1"})
    return TrajectoryStep(step=n, kind=KIND_TOOL_CALL, tool_name=tool, arguments=args, observation=obs, **over)


def final_step(n: int, answer: str, **over: Any) -> TrajectoryStep:
    return TrajectoryStep(step=n, kind=KIND_FINAL, answer=answer, **over)


def make_traj(*steps: TrajectoryStep, task: str = "Где мой возврат по заказу ORD-1?") -> Trajectory:
    return Trajectory(run_id="run-1", task=task, stop_reason="final_answer", entries=tuple(steps))


def decision(*triggers: str, topics: tuple[str, ...] = ()) -> EscalationDecision:
    ordered = tuple(t for t in TRIGGERS if t in triggers)
    return EscalationDecision(bool(ordered), ordered, topics)


def raw_packet(
    ticket_id: str = "esc-t1-1",
    *,
    skill: str = "billing",
    priority: int = PRIORITY_NORMAL,
    created_at: float = 1000.0,
    sla: float = 900.0,
    draft: str = "Возврат оформлен, деньги придут за 3-5 рабочих дней.",
    thread_id: str = "t1",
) -> HandoffPacket:
    return HandoffPacket(
        ticket_id=ticket_id,
        thread_id=thread_id,
        created_at=created_at,
        deadline=created_at + sla,
        summary="Низкая уверенность. Запрос клиента: где возврат",
        customer_message="Где мой возврат?",
        facts=(),
        attempts=(),
        draft=draft,
        draft_complete=True,
        confidence=0.4,
        confidence_level=LEVEL_LOW,
        triggers=(TRIGGER_LOW_CONFIDENCE,),
        topics=(),
        skill=skill,
        queue=f"escalation.{skill}",
        priority=priority,
        sla_seconds=sla,
    )


def resolved_ticket(desk: EscalationDesk, answer: str, ticket_id: str = "esc-t1-1", operator_id: str = "op-1"):
    desk.open(raw_packet(ticket_id))
    desk.claim(operator_id, {"billing"})
    return desk.resolve(HumanResolution(ticket_id, operator_id, answer))


# --------------------------------------------------------------------------
# Упражнение 1: политика, маршрутизация, пакет передачи
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestDetectUserRequest:
    def test_detects_phrase(self):
        assert detect_user_request("Соедините меня с оператором, пожалуйста")

    def test_yo_and_case_are_normalized(self):
        assert detect_user_request("Хочу ЖИВОГО человека")
        assert detect_user_request("ПОЗОВИТЕ кого-нибудь")

    def test_ordinary_question_is_not_request(self):
        assert not detect_user_request("Сколько стоит тариф «Бизнес» в месяц?")

    def test_custom_phrases(self):
        assert detect_user_request("нужен консультант", ("консультант",))
        assert not detect_user_request("нужен оператор", ("консультант",))

    def test_blank_phrase_never_matches_everything(self):
        assert not detect_user_request("любой текст", ("", "   "))


@pytest.mark.unit
class TestDetectTopics:
    def test_whole_token_match(self):
        assert detect_topics("Подам в суд, если не вернёте деньги") == ("legal",)

    def test_whole_token_does_not_match_inside_other_word(self):
        assert detect_topics("судя по сайту, тариф подорожал") == ()
        assert detect_topics("искать ли договор в личном кабинете") == ()

    def test_prefix_keyword(self):
        assert detect_topics("Пишу претензию по заказу") == ("legal",)
        assert detect_topics("Это мошенничество!") == ("fraud",)

    def test_several_topics_follow_mapping_order(self):
        text = "С моей карты украли деньги, подаю иск"
        assert detect_topics(text) == ("legal", "fraud")

    def test_custom_topics(self):
        topics = {"vip": ("платина*",)}
        assert detect_topics("Я клиент уровня Платиновый", topics) == ()
        assert detect_topics("карта Платина", topics) == ("vip",)

    def test_empty_message(self):
        assert detect_topics("") == ()


@pytest.mark.unit
class TestCountFailures:
    def test_counts_tool_errors_unknown_tools_and_model_errors(self):
        traj = make_traj(
            tool_step(1, is_error=True, obs="timeout"),
            TrajectoryStep(step=2, kind=KIND_UNKNOWN_TOOL, tool_name="no_such", error="no_such"),
            TrajectoryStep(step=3, kind=KIND_MODEL_ERROR, error="boom"),
            tool_step(4),
            final_step(5, "ответ"),
        )
        assert count_failures(traj) == 3

    def test_clean_run_has_no_failures(self):
        assert count_failures(make_traj(tool_step(1), final_step(2, "ok"))) == 0

    def test_empty_run(self):
        assert count_failures(make_traj()) == 0


@pytest.mark.unit
class TestPolicyValidation:
    @pytest.mark.parametrize("risk", [0.0, -0.1, 1.1])
    def test_bad_risk_threshold(self, risk):
        with pytest.raises(ValueError):
            EscalationPolicy(risk_threshold=risk)

    def test_bad_max_failures(self):
        with pytest.raises(ValueError):
            EscalationPolicy(max_failures=0)

    def test_unknown_level(self):
        with pytest.raises(ValueError):
            EscalationPolicy(low_levels=("terrible",))

    def test_topics_are_copied(self):
        raw = {"legal": ["суд"]}
        policy = EscalationPolicy(topics=raw)
        raw["legal"].append("иск")
        raw["new"] = ["x"]
        assert set(policy.topics) == {"legal"}
        assert policy.topics["legal"] == ("суд",)

    def test_signals_validation(self):
        with pytest.raises(ValueError):
            EscalationSignals(risk=1.5)
        with pytest.raises(ValueError):
            EscalationSignals(failures=-1)


@pytest.mark.unit
class TestEvaluateEscalation:
    def test_calm_request_is_not_escalated(self):
        result = evaluate_escalation(EscalationSignals("Как сменить тариф?", conf(LEVEL_HIGH, 0.95), risk=0.1))
        assert result.escalate is False
        assert result.triggers == () and result.primary == "" and result.reasons == ()

    def test_low_confidence_triggers(self):
        result = evaluate_escalation(EscalationSignals("Как сменить тариф?", conf(LEVEL_LOW, 0.3)))
        assert result.triggers == (TRIGGER_LOW_CONFIDENCE,)
        assert result.escalate

    def test_medium_confidence_does_not_trigger_by_default(self):
        assert not evaluate_escalation(EscalationSignals("вопрос", conf(LEVEL_MEDIUM, 0.6))).escalate

    def test_custom_low_levels(self):
        policy = EscalationPolicy(low_levels=(LEVEL_MEDIUM, LEVEL_LOW))
        assert evaluate_escalation(EscalationSignals("вопрос", conf(LEVEL_MEDIUM, 0.6)), policy).escalate

    def test_missing_confidence_is_not_a_trigger_by_itself(self):
        assert not evaluate_escalation(EscalationSignals("вопрос", None)).escalate

    def test_high_risk_boundary_is_inclusive(self):
        policy = EscalationPolicy(risk_threshold=0.8)
        assert evaluate_escalation(EscalationSignals("вопрос", conf(LEVEL_HIGH), risk=0.8), policy).triggers == (
            TRIGGER_HIGH_RISK,
        )
        assert not evaluate_escalation(EscalationSignals("вопрос", conf(LEVEL_HIGH), risk=0.79), policy).escalate

    def test_high_risk_escalates_even_with_high_confidence(self):
        assert evaluate_escalation(EscalationSignals("вопрос", conf(LEVEL_HIGH, 0.99), risk=0.95)).escalate

    def test_repeated_failure(self):
        assert not evaluate_escalation(EscalationSignals("вопрос", conf(LEVEL_HIGH), failures=1)).escalate
        result = evaluate_escalation(EscalationSignals("вопрос", conf(LEVEL_HIGH), failures=2))
        assert result.triggers == (TRIGGER_REPEATED_FAILURE,)

    def test_user_request(self):
        result = evaluate_escalation(EscalationSignals("Позовите оператора", conf(LEVEL_HIGH, 0.95)))
        assert result.triggers == (TRIGGER_USER_REQUEST,)

    def test_sensitive_topic_records_topics(self):
        result = evaluate_escalation(EscalationSignals("Подам в суд", conf(LEVEL_HIGH, 0.95)))
        assert result.triggers == (TRIGGER_SENSITIVE_TOPIC,)
        assert result.topics == ("legal",)

    def test_triggers_are_ordered_by_urgency(self):
        signals = EscalationSignals("Хочу оператора, иначе иск", conf(LEVEL_LOW, 0.2), risk=0.9, failures=3)
        result = evaluate_escalation(signals)
        assert result.triggers == TRIGGERS
        assert result.primary == TRIGGER_SENSITIVE_TOPIC
        assert len(result.reasons) == len(TRIGGERS)

    def test_to_dict_is_json_friendly(self):
        result = evaluate_escalation(EscalationSignals("Подам в суд", conf(LEVEL_LOW)))
        assert result.to_dict() == {
            "escalate": True,
            "triggers": [TRIGGER_SENSITIVE_TOPIC, TRIGGER_LOW_CONFIDENCE],
            "topics": ["legal"],
            "primary": TRIGGER_SENSITIVE_TOPIC,
        }


@pytest.mark.unit
class TestRouteEscalation:
    def test_no_escalation_raises(self):
        with pytest.raises(ValueError):
            route_escalation(EscalationDecision(False))

    def test_default_skill_and_queue(self):
        route = route_escalation(decision(TRIGGER_LOW_CONFIDENCE))
        assert route.skill == "general"
        assert route.queue == "escalation.general"
        assert route.priority == PRIORITY_NORMAL
        assert route.sla_seconds == 7200.0
        assert route.reason == TRIGGER_LOW_CONFIDENCE

    def test_intent_selects_skill(self):
        assert route_escalation(decision(TRIGGER_LOW_CONFIDENCE), intent="refund").skill == "billing"

    def test_unknown_intent_falls_back_to_default(self):
        assert route_escalation(decision(TRIGGER_LOW_CONFIDENCE), intent="weather").skill == "general"

    def test_topic_beats_intent(self):
        route = route_escalation(decision(TRIGGER_SENSITIVE_TOPIC, topics=("legal",)), intent="refund")
        assert route.skill == "legal"
        assert route.queue == "escalation.legal"

    def test_unmapped_topic_falls_back_to_intent(self):
        route = route_escalation(decision(TRIGGER_SENSITIVE_TOPIC, topics=("exotic",)), intent="tech")
        assert route.skill == "tech"

    def test_priority_is_the_most_urgent_trigger(self):
        route = route_escalation(decision(TRIGGER_LOW_CONFIDENCE, TRIGGER_USER_REQUEST))
        assert route.priority == PRIORITY_HIGH and route.sla_seconds == 1800.0
        route = route_escalation(decision(TRIGGER_LOW_CONFIDENCE, TRIGGER_HIGH_RISK))
        assert route.priority == PRIORITY_URGENT and route.sla_seconds == 900.0

    def test_vip_gets_one_step_up(self):
        assert route_escalation(decision(TRIGGER_LOW_CONFIDENCE), vip=True).priority == PRIORITY_HIGH
        assert route_escalation(decision(TRIGGER_USER_REQUEST), vip=True).priority == PRIORITY_URGENT

    def test_vip_never_goes_above_urgent(self):
        assert route_escalation(decision(TRIGGER_HIGH_RISK), vip=True).priority == PRIORITY_URGENT

    def test_vip_bump_can_be_disabled(self):
        table = RoutingTable(vip_bump=False)
        assert route_escalation(decision(TRIGGER_LOW_CONFIDENCE), vip=True, table=table).priority == PRIORITY_NORMAL

    def test_custom_sla(self):
        table = RoutingTable(sla_by_priority={1: 300.0, 2: 600.0, 3: 1200.0})
        assert route_escalation(decision(TRIGGER_HIGH_RISK), table=table).sla_seconds == 300.0

    def test_table_validation(self):
        with pytest.raises(ValueError):
            RoutingTable(sla_by_priority={1: 900.0, 2: 1800.0})
        with pytest.raises(ValueError):
            RoutingTable(sla_by_priority={1: 900.0, 2: 600.0, 3: 7200.0})
        with pytest.raises(ValueError):
            RoutingTable(sla_by_priority={1: 0.0, 2: 600.0, 3: 7200.0})
        with pytest.raises(ValueError):
            RoutingTable(default_skill="  ")

    def test_table_is_copied(self):
        raw = {"legal": "legal"}
        table = RoutingTable(skill_by_topic=raw)
        raw["fraud"] = "security"
        assert "fraud" not in table.skill_by_topic


@pytest.mark.unit
class TestBuildPacket:
    def build(self, traj: Trajectory, dec: EscalationDecision | None = None, **over: Any) -> HandoffPacket:
        dec = dec or decision(TRIGGER_LOW_CONFIDENCE)
        route = route_escalation(dec, intent="refund")
        kwargs: dict[str, Any] = {"ticket_id": "esc-t1-1", "now": 1000.0, "thread_id": "t1"}
        kwargs.update(over)
        return build_packet(traj, dec, route, **kwargs)

    def test_basic_fields(self):
        traj = make_traj(tool_step(1), final_step(2, "Возврат в обработке"))
        packet = self.build(traj, confidence=conf(LEVEL_LOW, 0.42))
        assert packet.ticket_id == "esc-t1-1" and packet.thread_id == "t1"
        assert packet.customer_message == "Где мой возврат по заказу ORD-1?"
        assert packet.created_at == 1000.0 and packet.deadline == 1000.0 + 7200.0
        assert (packet.skill, packet.queue, packet.priority) == ("billing", "escalation.billing", PRIORITY_NORMAL)
        assert packet.sla_seconds == 7200.0
        assert packet.triggers == (TRIGGER_LOW_CONFIDENCE,)
        assert packet.confidence == 0.42 and packet.confidence_level == LEVEL_LOW

    def test_summary_names_reason_and_clips_message(self):
        traj = make_traj(task="А" * 300)
        packet = self.build(traj)
        assert packet.summary.startswith("Низкая уверенность. Запрос клиента: ")
        assert packet.summary.endswith("А" * 120)
        assert len(packet.summary) == len("Низкая уверенность. Запрос клиента: ") + 120

    def test_confidence_absent(self):
        packet = self.build(make_traj())
        assert packet.confidence is None and packet.confidence_level == ""

    def test_facts_skip_errors_empty_and_duplicates(self):
        traj = make_traj(
            tool_step(1, obs="Заказ ORD-1: доставлен"),
            tool_step(2, tool="payments__status", obs="  ", is_error=False),
            tool_step(3, tool="payments__status", obs="timeout", is_error=True),
            tool_step(4, obs="Заказ ORD-1: доставлен"),
            tool_step(5, tool="payments__status", obs="Возврат 1500 ₽: в обработке"),
        )
        facts = self.build(traj).facts
        assert [(f.source, f.step) for f in facts] == [("orders__get", 1), ("payments__status", 5)]
        assert facts[1].text == "Возврат 1500 ₽: в обработке"

    def test_facts_keep_latest_max_facts(self):
        traj = make_traj(*(tool_step(i, obs=f"факт {i}") for i in range(1, 5)))
        assert [f.step for f in self.build(traj, max_facts=2).facts] == [3, 4]
        assert self.build(traj, max_facts=0).facts == ()

    def test_attempts_describe_actions(self):
        traj = make_traj(
            tool_step(1, arguments={"order_id": "ORD-1", "город": "Москва"}),
            tool_step(2, tool="payments__status", obs="timeout", is_error=True),
            TrajectoryStep(step=3, kind=KIND_UNKNOWN_TOOL, tool_name="no_such", arguments={}, error="no_such"),
            TrajectoryStep(step=4, kind=KIND_MODEL_ERROR, error="LLM down"),
            final_step(5, "ответ"),
        )
        attempts = self.build(traj).attempts
        assert [a.step for a in attempts] == [1, 2, 3, 4]
        assert attempts[0].action == 'orders__get({"order_id": "ORD-1", "город": "Москва"})'
        assert [a.ok for a in attempts] == [True, False, False, False]
        assert attempts[1].note == "timeout"
        assert attempts[2].note == "no_such"
        assert attempts[3].action == "model_call" and attempts[3].note == "LLM down"

    def test_attempts_keep_latest_and_clip_notes(self):
        traj = make_traj(*(tool_step(i, obs="x" * 50) for i in range(1, 6)))
        packet = self.build(traj, max_attempts=2, note_chars=10)
        assert [a.step for a in packet.attempts] == [4, 5]
        assert packet.attempts[0].note == "x" * 10
        assert self.build(traj, max_attempts=0).attempts == ()

    def test_explicit_draft_wins(self):
        traj = make_traj(final_step(1, "ответ из траектории"))
        packet = self.build(traj, draft="  Черновик от генератора  ")
        assert packet.draft == "Черновик от генератора" and packet.draft_complete is True

    def test_draft_from_last_final_answer(self):
        traj = make_traj(final_step(1, "первый"), final_step(2, "второй"))
        packet = self.build(traj)
        assert packet.draft == "второй" and packet.draft_complete is True

    def test_truncated_final_answer_is_incomplete(self):
        packet = self.build(make_traj(final_step(1, "обрезанный отве", truncated=True)))
        assert packet.draft == "обрезанный отве" and packet.draft_complete is False

    def test_no_draft(self):
        packet = self.build(make_traj(tool_step(1)))
        assert packet.draft == "" and packet.draft_complete is False

    def test_redactor_is_applied_to_every_text(self):
        def redact(text: str) -> str:
            return text.replace("+7 900 111-22-33", "[PHONE]")

        phone = "+7 900 111-22-33"
        traj = make_traj(
            tool_step(1, obs=f"Клиент {phone}"),
            tool_step(2, tool="crm__find", obs=f"сбой для {phone}", is_error=True),
            task=f"Мой телефон {phone}, где возврат?",
        )
        packet = self.build(traj, draft=f"Позвоним на {phone}", redact=redact)
        assert phone not in packet.customer_message
        assert phone not in packet.facts[0].text
        assert phone not in packet.attempts[1].note
        assert phone not in packet.draft
        assert "[PHONE]" in packet.customer_message and "[PHONE]" in packet.draft

    def test_validation(self):
        traj = make_traj()
        with pytest.raises(ValueError):
            build_packet(traj, EscalationDecision(False), route_escalation(decision(TRIGGER_HIGH_RISK)),
                         ticket_id="t", now=0.0)
        with pytest.raises(ValueError):
            self.build(traj, ticket_id="  ")
        with pytest.raises(ValueError):
            self.build(traj, max_facts=-1)
        with pytest.raises(ValueError):
            self.build(traj, max_attempts=-1)

    def test_to_dict_and_render(self):
        traj = make_traj(tool_step(1), final_step(2, "Возврат в обработке"))
        packet = self.build(traj, confidence=conf(LEVEL_LOW))
        as_dict = packet.to_dict()
        assert as_dict["ticket_id"] == "esc-t1-1" and as_dict["facts"][0]["source"] == "orders__get"
        card = render_packet(packet)
        assert "esc-t1-1" in card and "Где мой возврат" in card and "Черновик ответа" in card

    def test_ticket_id_for(self):
        assert ticket_id_for("t1") == "esc-t1-1"
        assert ticket_id_for("t1", 2) == "esc-t1-2"
        with pytest.raises(ValueError):
            ticket_id_for(" ")


# --------------------------------------------------------------------------
# Упражнение 2: очередь операторов, ожидание, возврат решения
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestClassifyResolution:
    DRAFT = "Возврат оформлен, деньги придут за 3-5 рабочих дней."

    def test_accepted_ignores_whitespace(self):
        assert classify_resolution(self.DRAFT, "  Возврат оформлен,   деньги придут\nза 3-5 рабочих дней. ") == ACTION_ACCEPTED

    def test_edited(self):
        answer = "Возврат оформлен, деньги придут в течение 3-5 рабочих дней. Номер заявки 5521."
        assert classify_resolution(self.DRAFT, answer) == ACTION_EDITED

    def test_rewritten(self):
        assert classify_resolution(self.DRAFT, "Мы не можем вернуть деньги, обратитесь в банк.") == ACTION_REWRITTEN

    def test_empty_draft_is_rewritten(self):
        assert classify_resolution("", "Ответ оператора") == ACTION_REWRITTEN

    def test_threshold_is_configurable(self):
        answer = "Возврат оформлен, деньги придут в течение 3-5 рабочих дней. Номер заявки 5521."
        assert classify_resolution(self.DRAFT, answer, edited_min_ratio=0.95) == ACTION_REWRITTEN

    def test_bad_ratio(self):
        with pytest.raises(ValueError):
            classify_resolution("a", "b", edited_min_ratio=0.0)


@pytest.mark.unit
class TestDesk:
    def test_open_is_idempotent(self):
        desk = EscalationDesk(Clock())
        first = desk.open(raw_packet())
        again = desk.open(raw_packet(draft="другой черновик"))
        assert again is first
        assert first.status == TICKET_OPEN and len(desk.tickets()) == 1
        assert first.created_at == 1000.0 and first.deadline == 1900.0

    def test_open_after_resolution_returns_resolved_ticket(self):
        desk = EscalationDesk(Clock())
        resolved = resolved_ticket(desk, "Ответ")
        assert desk.open(raw_packet()).status == TICKET_RESOLVED
        assert desk.open(raw_packet()) == resolved

    def test_claim_matches_skill(self):
        desk = EscalationDesk(Clock())
        desk.open(raw_packet("a", skill="legal"))
        assert desk.claim("op-1", {"billing"}) is None
        ticket = desk.claim("op-2", {"legal"})
        assert ticket is not None and ticket.status == TICKET_CLAIMED
        assert ticket.operator_id == "op-2" and ticket.claimed_at == 1000.0

    def test_general_tickets_go_to_anyone(self):
        desk = EscalationDesk(Clock())
        desk.open(raw_packet("a", skill="general"))
        assert desk.claim("op-1", {"billing"}).ticket_id == "a"

    def test_claim_order_priority_then_deadline(self):
        desk = EscalationDesk(Clock())
        desk.open(raw_packet("late-p3", priority=3, created_at=0.0))
        desk.open(raw_packet("p1-a", priority=1, created_at=200.0))
        desk.open(raw_packet("p1-z", priority=1, created_at=100.0))
        desk.open(raw_packet("p2", priority=2, created_at=0.0))
        order = [desk.claim("op", {"billing"}).ticket_id for _ in range(4)]
        assert order == ["p1-z", "p1-a", "p2", "late-p3"]
        assert desk.claim("op", {"billing"}) is None

    def test_claim_requires_operator(self):
        with pytest.raises(ValueError):
            EscalationDesk(Clock()).claim(" ", {"billing"})

    def test_resolve_flow_and_sla(self):
        clock = Clock()
        desk = EscalationDesk(clock)
        desk.open(raw_packet())
        desk.claim("op-1", {"billing"})
        clock.advance(600)
        ticket = desk.resolve(HumanResolution("esc-t1-1", "op-1", "Готово"))
        assert ticket.status == TICKET_RESOLVED and ticket.resolved_at == 1600.0
        assert ticket.sla_met is True and ticket.resolution.answer == "Готово"
        assert desk.get("esc-t1-1") == ticket

    def test_sla_missed(self):
        clock = Clock()
        desk = EscalationDesk(clock)
        desk.open(raw_packet())
        desk.claim("op-1", {"billing"})
        clock.advance(901)
        assert desk.resolve(HumanResolution("esc-t1-1", "op-1", "Готово")).sla_met is False

    def test_sla_met_unknown_until_resolved(self):
        assert EscalationDesk(Clock()).open(raw_packet()).sla_met is None

    def test_resolve_errors(self):
        desk = EscalationDesk(Clock())
        with pytest.raises(UnknownTicketError):
            desk.resolve(HumanResolution("nope", "op-1", "x"))
        desk.open(raw_packet())
        with pytest.raises(TicketStateError):
            desk.resolve(HumanResolution("esc-t1-1", "op-1", "x"))  # не взято в работу
        desk.claim("op-1", {"billing"})
        with pytest.raises(TicketStateError):
            desk.resolve(HumanResolution("esc-t1-1", "op-2", "x"))  # чужое обращение
        desk.resolve(HumanResolution("esc-t1-1", "op-1", "x"))
        with pytest.raises(TicketStateError):
            desk.resolve(HumanResolution("esc-t1-1", "op-1", "y"))  # повторно

    def test_human_resolution_validation(self):
        for args in (("", "op", "a"), ("t", " ", "a"), ("t", "op", "  ")):
            with pytest.raises(ValueError):
                HumanResolution(*args)

    def test_overdue(self):
        clock = Clock()
        desk = EscalationDesk(clock)
        desk.open(raw_packet("b", created_at=1000.0, sla=900.0))
        desk.open(raw_packet("a", created_at=500.0, sla=900.0))
        desk.open(raw_packet("c", created_at=1000.0, sla=9000.0))
        assert desk.overdue(now=1400.0) == []
        assert [t.ticket_id for t in desk.overdue(now=2000.0)] == ["a", "b"]
        clock.now = 2000.0
        assert [t.ticket_id for t in desk.overdue()] == ["a", "b"]

    def test_overdue_excludes_resolved_and_boundary(self):
        desk = EscalationDesk(Clock())
        resolved_ticket(desk, "ok")
        desk.open(raw_packet("x", created_at=1000.0, sla=900.0))
        assert desk.overdue(now=1900.0) == []  # дедлайн ровно сейчас — ещё не просрочено
        assert [t.ticket_id for t in desk.overdue(now=1900.1)] == ["x"]

    def test_mark_flags_require_resolved(self):
        desk = EscalationDesk(Clock())
        desk.open(raw_packet())
        with pytest.raises(UnknownTicketError):
            desk.mark_delivered("nope")
        with pytest.raises(TicketStateError):
            desk.mark_labeled("esc-t1-1")
        desk.claim("op-1", {"billing"})
        desk.resolve(HumanResolution("esc-t1-1", "op-1", "x"))
        assert desk.mark_delivered("esc-t1-1").delivered is True
        ticket = desk.mark_labeled("esc-t1-1")
        assert ticket.delivered and ticket.labeled
        assert desk.tickets(TICKET_RESOLVED) == [ticket] and desk.tickets(TICKET_OPEN) == []


@pytest.mark.unit
class TestWaitingMessage:
    def make(self, claimed: bool = False):
        desk = EscalationDesk(Clock())
        desk.open(raw_packet())  # дедлайн 1900
        if claimed:
            return desk.claim("op-1", {"billing"})
        return desk.get("esc-t1-1")

    def test_open_ticket(self):
        text = waiting_message(self.make(), now=1000.0)
        assert "esc-t1-1" in text and "15 мин" in text and "Повторять" in text

    def test_minutes_round_up(self):
        assert "14 мин" in waiting_message(self.make(), now=1100.0)  # осталось 800 с

    def test_minutes_at_least_one(self):
        assert "1 мин" in waiting_message(self.make(), now=1899.0)

    def test_claimed_ticket(self):
        text = waiting_message(self.make(claimed=True), now=1000.0)
        assert "в работу" in text and "15 мин" in text

    def test_overdue_does_not_promise_new_time(self):
        text = waiting_message(self.make(), now=1901.0)
        assert "esc-t1-1" in text and "мин" not in text and "прощения" in text

    def test_deadline_itself_is_not_overdue(self):
        assert "прощения" not in waiting_message(self.make(), now=1900.0)

    def test_resolved_raises(self):
        ticket = resolved_ticket(EscalationDesk(Clock()), "ok")
        with pytest.raises(ValueError):
            waiting_message(ticket, now=1500.0)


@pytest.mark.unit
class TestResolutionPayloads:
    def test_answer_contains_action_and_ids(self):
        ticket = resolved_ticket(EscalationDesk(Clock()), "Мы не можем вернуть деньги, обратитесь в банк.")
        payload = resolution_answer(ticket)
        assert payload == {
            "kind": KIND_ESCALATION_RESOLUTION,
            "ticket_id": "esc-t1-1",
            "operator": "op-1",
            "answer": "Мы не можем вернуть деньги, обратитесь в банк.",
            "action": ACTION_REWRITTEN,
            "note": "",
        }

    def test_request_is_plain_data(self):
        ticket = EscalationDesk(Clock()).open(raw_packet())
        request = escalation_request(ticket)
        assert request["kind"] == KIND_ESCALATION and request["ticket_id"] == "esc-t1-1"
        assert request["thread_id"] == "t1" and request["queue"] == "escalation.billing"

    def test_label_record(self):
        clock = Clock()
        desk = EscalationDesk(clock)
        desk.open(raw_packet())
        desk.claim("op-1", {"billing"})
        clock.advance(120)
        ticket = desk.resolve(HumanResolution("esc-t1-1", "op-1", "Возврат оформлен, деньги придут за 3-5 рабочих дней."))
        record = resolution_to_label(ticket)
        assert isinstance(record, LabelRecord)
        assert record.item_id == "escalation:esc-t1-1"
        assert record.label == ACTION_ACCEPTED and record.source == SOURCE_EXPERT and record.confidence == 1.0
        assert record.provenance is not None
        assert record.provenance.source == SOURCE_EXPERT and record.provenance.annotator == "op-1"
        assert record.provenance.created_at == 1120.0

    def test_label_requires_resolved_ticket(self):
        ticket = EscalationDesk(Clock()).open(raw_packet())
        with pytest.raises(TicketStateError):
            resolution_to_label(ticket)
        with pytest.raises(TicketStateError):
            resolution_answer(ticket)


class ListSink:
    def __init__(self, fail: bool = False) -> None:
        self.records: list[LabelRecord] = []
        self.replace_flags: list[bool] = []
        self.fail = fail

    def add(self, record: LabelRecord, *, replace: bool = False) -> None:
        if self.fail:
            raise RuntimeError("label store down")
        self.records.append(record)
        self.replace_flags.append(replace)


class Resumer:
    def __init__(self, fail_times: int = 0) -> None:
        self.calls: list[tuple[str, dict]] = []
        self.fail_times = fail_times

    def __call__(self, thread_id: str, answer: Any) -> str:
        self.calls.append((thread_id, dict(answer)))
        if len(self.calls) <= self.fail_times:
            raise NotWaitingError("поток не ждёт")
        return "resumed"


@pytest.mark.unit
class TestDeliverResolution:
    def setup_method(self):
        self.desk = EscalationDesk(Clock())
        resolved_ticket(self.desk, "Возврат оформлен, деньги придут за 3-5 рабочих дней.")

    def test_delivers_and_labels(self):
        resume, sink = Resumer(), ListSink()
        report = deliver_resolution(self.desk, "esc-t1-1", resume, sink)
        assert (report.delivered, report.labeled, report.error) == (True, True, "")
        assert resume.calls[0][0] == "t1"
        assert resume.calls[0][1]["ticket_id"] == "esc-t1-1" and resume.calls[0][1]["action"] == ACTION_ACCEPTED
        assert [r.label for r in sink.records] == [ACTION_ACCEPTED] and sink.replace_flags == [True]
        ticket = self.desk.get("esc-t1-1")
        assert ticket.delivered and ticket.labeled

    def test_second_call_does_nothing(self):
        resume, sink = Resumer(), ListSink()
        deliver_resolution(self.desk, "esc-t1-1", resume, sink)
        report = deliver_resolution(self.desk, "esc-t1-1", resume, sink)
        assert (report.delivered, report.labeled, report.error) == (True, True, "")
        assert len(resume.calls) == 1 and len(sink.records) == 1

    def test_delivery_failure_is_reported_and_retryable(self):
        resume, sink = Resumer(fail_times=1), ListSink()
        report = deliver_resolution(self.desk, "esc-t1-1", resume, sink)
        assert report.delivered is False and "NotWaitingError" in report.error
        assert report.labeled is True  # работа оператора не теряется
        assert self.desk.get("esc-t1-1").delivered is False
        retry = deliver_resolution(self.desk, "esc-t1-1", resume, sink)
        assert retry.delivered is True and retry.error == "" and len(resume.calls) == 2
        assert len(sink.records) == 1

    def test_label_failure_does_not_undo_delivery(self):
        resume = Resumer()
        report = deliver_resolution(self.desk, "esc-t1-1", resume, ListSink(fail=True))
        assert report.delivered is True and report.labeled is False and "RuntimeError" in report.error
        assert self.desk.get("esc-t1-1").delivered and not self.desk.get("esc-t1-1").labeled

    def test_without_label_sink(self):
        report = deliver_resolution(self.desk, "esc-t1-1", Resumer())
        assert report.delivered is True and report.labeled is False and report.error == ""

    def test_unknown_and_unresolved_tickets(self):
        with pytest.raises(UnknownTicketError):
            deliver_resolution(self.desk, "nope", Resumer())
        self.desk.open(raw_packet("esc-t2-1", thread_id="t2"))
        resume = Resumer()
        with pytest.raises(TicketStateError):
            deliver_resolution(self.desk, "esc-t2-1", resume)
        assert resume.calls == []


@pytest.mark.unit
class TestEscalationGate:
    def test_gate_is_idempotent_across_reruns(self):
        desk = EscalationDesk(Clock())
        asked: list[Any] = []
        answer = {"kind": KIND_ESCALATION_RESOLUTION, "ticket_id": "esc-t1-1", "answer": "Ответ человека"}

        def ask(value: Any) -> Any:
            asked.append(value)
            return answer

        gate = make_escalation_gate(desk, lambda state: raw_packet(), ask=ask)
        first = gate({"question": "q"})
        second = gate({"question": "q"})  # повторный запуск узла после resume
        assert first == second == {"human_answer": "Ответ человека", "escalation_ticket": "esc-t1-1"}
        assert len(desk.tickets()) == 1
        assert asked[0]["kind"] == KIND_ESCALATION and asked[0]["ticket_id"] == "esc-t1-1"

    def test_gate_passes_state_to_builder(self):
        desk = EscalationDesk(Clock())
        seen: list[Any] = []

        def build(state: Any) -> HandoffPacket:
            seen.append(state["thread"])
            return raw_packet()

        gate = make_escalation_gate(
            desk, build, ask=lambda v: {"kind": KIND_ESCALATION_RESOLUTION, "ticket_id": "esc-t1-1", "answer": "a"}
        )
        gate({"thread": "t1"})
        assert seen == ["t1"]

    @pytest.mark.parametrize(
        "bad",
        [
            "просто строка",
            {"kind": "tool_approval", "ticket_id": "esc-t1-1", "answer": "x"},
            {"kind": KIND_ESCALATION_RESOLUTION, "ticket_id": "esc-OTHER-1", "answer": "x"},
        ],
    )
    def test_gate_rejects_foreign_answers(self, bad):
        gate = make_escalation_gate(EscalationDesk(Clock()), lambda s: raw_packet(), ask=lambda v: bad)
        with pytest.raises(ValueError):
            gate({})


# --------------------------------------------------------------------------
# Сквозные тесты на настоящем LangGraph (нужно задание урока 3.3 курса 7: app/agents/checkpoints.py)
# --------------------------------------------------------------------------




def _label_store_ready() -> bool:
    try:
        store = LabelStore()
        store.add(LabelRecord("probe", "accepted", SOURCE_EXPERT))
        return store.records() is not None and len(store.records()) == 1
    except Exception:
        return False


class FlowState(TypedDict, total=False):
    question: str
    log: Annotated[list[str], operator.add]
    human_answer: str
    escalation_ticket: str


def _checkpoints_ready() -> bool:
    # Проба: готовы ли thread_config, thread_status и run_or_resume (задание 1 урока 3.3 курса 7).
    try:
        builder = StateGraph(FlowState)
        builder.add_node("noop", lambda state: {"log": ["noop"]})
        builder.add_edge(START, "noop")
        builder.add_edge("noop", END)
        graph = builder.compile(checkpointer=InMemorySaver())
        report = run_or_resume(graph, "probe", {"question": "q"})
        return bool(report.finished) and thread_status(graph, "probe").status == checkpoints.STATUS_FINISHED
    except Exception:
        return False


needs_checkpoints = pytest.mark.skipif(
    not _checkpoints_ready(), reason="сначала выполните задание урока 3.3 курса 7 (app/agents/checkpoints.py)"
)


class EscalationFlow:
    def __init__(self, desk: EscalationDesk) -> None:
        self.desk = desk
        self.runs = {"prepare": 0, "escalate": 0, "finish": 0}

    def build_packet(self, state: Any) -> HandoffPacket:
        return raw_packet(ticket_id=ticket_id_for("t1"), thread_id="t1")

    def graph(self):
        gate = make_escalation_gate(self.desk, self.build_packet)

        def prepare(state: FlowState) -> dict[str, Any]:
            self.runs["prepare"] += 1
            return {"log": ["prepare"]}

        def escalate(state: FlowState) -> dict[str, Any]:
            self.runs["escalate"] += 1
            return gate(state)

        def finish(state: FlowState) -> dict[str, Any]:
            self.runs["finish"] += 1
            return {"log": ["finish"]}

        builder = StateGraph(FlowState)
        builder.add_node("prepare", prepare)
        builder.add_node("escalate", escalate)
        builder.add_node("finish", finish)
        builder.add_edge(START, "prepare")
        builder.add_edge("prepare", "escalate")
        builder.add_edge("escalate", "finish")
        builder.add_edge("finish", END)
        return builder.compile(checkpointer=InMemorySaver())


@pytest.mark.unit
@needs_checkpoints
class TestRealGraph:
    def test_pause_resolve_resume(self):
        desk = EscalationDesk(Clock())
        flow = EscalationFlow(desk)
        graph = flow.graph()

        report = run_or_resume(graph, "t1", {"question": "Где возврат?"})
        assert report.waiting_for_human
        request = report.status.interrupts[0]
        assert request["kind"] == KIND_ESCALATION and request["ticket_id"] == "esc-t1-1"
        assert desk.get("esc-t1-1").status == TICKET_OPEN

        desk.claim("op-1", {"billing"})
        desk.resolve(HumanResolution("esc-t1-1", "op-1", "Возврат оформлен, деньги придут за 3-5 рабочих дней."))
        sink = ListSink()
        result = deliver_resolution(desk, "esc-t1-1", make_graph_resumer(graph), sink)

        assert result.delivered and result.labeled and result.error == ""
        final = thread_status(graph, "t1")
        assert final.finished
        assert final.values["human_answer"].startswith("Возврат оформлен")
        assert final.values["escalation_ticket"] == "esc-t1-1"
        assert final.values["log"] == ["prepare", "finish"]
        # узел с interrupt выполнился заново, предыдущий — нет; обращение по-прежнему одно
        assert flow.runs == {"prepare": 1, "escalate": 2, "finish": 1}
        assert len(desk.tickets()) == 1
        assert sink.records[0].label == ACTION_ACCEPTED

    def test_resumer_refuses_wrong_ticket(self):
        desk = EscalationDesk(Clock())
        graph = EscalationFlow(desk).graph()
        run_or_resume(graph, "t1", {"question": "q"})
        resume = make_graph_resumer(graph)
        with pytest.raises(NotWaitingError):
            resume("t1", {"kind": KIND_ESCALATION_RESOLUTION, "ticket_id": "esc-OTHER-1", "answer": "x"})
        assert thread_status(graph, "t1").waiting_for_human

    def test_resumer_refuses_finished_and_unknown_threads(self):
        desk = EscalationDesk(Clock())
        flow = EscalationFlow(desk)
        graph = flow.graph()
        run_or_resume(graph, "t1", {"question": "q"})
        desk.claim("op-1", {"billing"})
        desk.resolve(HumanResolution("esc-t1-1", "op-1", "Ответ"))
        resume = make_graph_resumer(graph)
        answer = resolution_answer(desk.get("esc-t1-1"))
        resume("t1", answer)
        with pytest.raises(NotWaitingError):
            resume("t1", answer)  # поток уже завершён
        with pytest.raises(NotWaitingError):
            resume("no-such-thread", answer)

    def test_failed_delivery_keeps_ticket_resolved_for_retry(self):
        desk = EscalationDesk(Clock())
        graph = EscalationFlow(desk).graph()
        desk.open(raw_packet(ticket_id="esc-t1-1"))
        desk.claim("op-1", {"billing"})
        desk.resolve(HumanResolution("esc-t1-1", "op-1", "Ответ"))
        resume = make_graph_resumer(graph)
        report = deliver_resolution(desk, "esc-t1-1", resume)  # граф ещё не доходил до паузы
        assert report.delivered is False and "NotWaitingError" in report.error
        run_or_resume(graph, "t1", {"question": "q"})
        assert deliver_resolution(desk, "esc-t1-1", resume).delivered is True

    def test_approval_interrupt_is_not_mistaken_for_escalation(self):
        def ask_approval(state: FlowState) -> dict[str, Any]:
            interrupt({"kind": "tool_approval", "ticket_id": "esc-t1-1"})
            return {}

        builder = StateGraph(FlowState)
        builder.add_node("ask", ask_approval)
        builder.add_edge(START, "ask")
        builder.add_edge("ask", END)
        graph = builder.compile(checkpointer=InMemorySaver())
        assert run_or_resume(graph, "t1", {"question": "q"}).waiting_for_human
        with pytest.raises(NotWaitingError):
            make_graph_resumer(graph)(
                "t1", {"kind": KIND_ESCALATION_RESOLUTION, "ticket_id": "esc-t1-1", "answer": "x"}
            )


@pytest.mark.unit
@pytest.mark.skipif(not _label_store_ready(), reason="сначала выполните задание урока 8.3 (LabelStore)")
class TestLabelStoreHook:
    def test_expert_label_lands_in_training_set(self):
        desk = EscalationDesk(Clock())
        resolved_ticket(desk, "Мы не можем вернуть деньги, обратитесь в банк.")
        store = LabelStore()
        report = deliver_resolution(desk, "esc-t1-1", Resumer(), store)
        assert report.labeled
        records = store.records(SOURCE_EXPERT)
        assert [(r.item_id, r.label) for r in records] == [("escalation:esc-t1-1", ACTION_REWRITTEN)]
        assert store.training_set([SOURCE_EXPERT])[0].source == SOURCE_EXPERT
        deliver_resolution(desk, "esc-t1-1", Resumer(), store)  # повтор не создаёт дубликата
        assert len(store.records(SOURCE_EXPERT)) == 1
