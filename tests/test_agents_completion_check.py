from __future__ import annotations

import json

import pytest

from app.agents.completion_check import (
    ACTION_ACCEPT,
    ACTION_PARTIAL,
    ACTION_RETURN,
    CLAIM_PATTERN,
    CLAIM_STRUCTURED,
    EVIDENCE_NO_CALL,
    EVIDENCE_ONLY_FAILED,
    EVIDENCE_OK,
    EVIDENCE_SUBJECT_MISMATCH,
    EVIDENCE_UNVERIFIABLE,
    GOAL_HEADER,
    HINT_BAD_FORMAT,
    HINT_FOOTER,
    HINT_HEADER,
    PARTIAL_FOOTER,
    PARTIAL_HEADER,
    REASON_BAD_FORMAT,
    REASON_CRITERIA_UNMET,
    REASON_DECLARED_INCOMPLETE,
    REASON_OK,
    REASON_RETURN_LIMIT,
    REASON_UNSUPPORTED_CLAIMS,
    REFUND_CRITERIA,
    REFUND_RULES,
    STATUS_DONE,
    STATUS_PARTIAL,
    Claim,
    ClaimsFormatError,
    CompletionPolicy,
    Criterion,
    CriterionResult,
    EvidenceLog,
    FinalAnswer,
    GoalReminderModel,
    VerifyingModel,
    build_hint,
    build_partial_answer,
    check_completion,
    collect_claims,
    evaluate_criteria,
    extract_claims_by_patterns,
    is_goal_reminder,
    parse_final_answer,
    render_criteria,
    render_goal_reminder,
    verify_claims,
)
from app.agents.loop import (
    ROLE_ASSISTANT,
    ROLE_SYSTEM,
    ROLE_TOOL,
    ROLE_USER,
    AgentResult,
    Message,
    ModelTurn,
    StopReason,
    run_agent,
)
from app.agents.trajectory import KIND_FINAL, KIND_TOOL_CALL, KIND_UNKNOWN_TOOL, TrajectoryStep
from app.routing.tool_guard import ToolCall


def call(step, tool, args=None, *, error=False, kind=KIND_TOOL_CALL):
    return TrajectoryStep(step=step, kind=kind, tool_name=tool, arguments=args or {}, is_error=error)


def structured(answer, claims=(), status=None):
    payload = {"answer": answer, "claims": [dict(c) for c in claims]}
    if status:
        payload["status"] = status
    return json.dumps(payload, ensure_ascii=False)


REFUND_OK = call(2, "issue_refund", {"order_id": "ORD-1001"})
REFUND_FAILED = call(2, "issue_refund", {"order_id": "ORD-1001"}, error=True)
TICKET_OK = call(3, "create_ticket", {"title": "возврат"})


# ------------------------------------------------------------------ извлечение заявлений


@pytest.mark.unit
class TestParseFinalAnswer:
    def test_structured_answer(self):
        text = structured(
            "Возврат оформлен",
            [{"action": "refund_created", "subject": " ORD-1001 "}, {"action": "ticket_created"}],
            status="done",
        )
        fa = parse_final_answer(text)
        assert fa.structured is True
        assert fa.text == "Возврат оформлен"
        assert fa.status == STATUS_DONE
        assert fa.claims == (
            Claim("refund_created", "ORD-1001", CLAIM_STRUCTURED),
            Claim("ticket_created", "", CLAIM_STRUCTURED),
        )

    def test_status_default_and_explicit(self):
        assert parse_final_answer(structured("x")).status == STATUS_DONE
        assert parse_final_answer(structured("x", status="partial")).status == STATUS_PARTIAL

    def test_plain_text_is_not_structured(self):
        fa = parse_final_answer("Возврат оформлен по заказу ORD-1001")
        assert fa == FinalAnswer(text="Возврат оформлен по заказу ORD-1001", structured=False)
        assert fa.claims == ()

    @pytest.mark.parametrize("raw", ['["a"]', '{"answer": "x"}', '{"claims": []}', '{"answer": 5, "claims": []}', "{oops"])
    def test_json_without_contract_is_plain(self, raw):
        fa = parse_final_answer(raw)
        assert fa.structured is False
        assert fa.text == raw

    @pytest.mark.parametrize(
        "payload",
        [
            {"answer": "x", "claims": "refund_created"},
            {"answer": "x", "claims": ["refund_created"]},
            {"answer": "x", "claims": [{"subject": "ORD-1"}]},
            {"answer": "x", "claims": [{"action": "  "}]},
            {"answer": "x", "claims": [], "status": "success"},
        ],
    )
    def test_contract_violation_raises(self, payload):
        with pytest.raises(ClaimsFormatError):
            parse_final_answer(json.dumps(payload))


@pytest.mark.unit
class TestPatternClaims:
    def test_claim_with_subject(self):
        claims = extract_claims_by_patterns("Возврат оформлен по заказу ORD-1001, ждите 3 дня.", REFUND_RULES)
        assert claims == (Claim("refund_created", "ORD-1001", CLAIM_PATTERN),)

    def test_several_rules_in_rule_order(self):
        text = "Я создал тикет SUP-9. Возврат оформлен."
        actions = [c.action for c in extract_claims_by_patterns(text, REFUND_RULES)]
        assert actions == ["refund_created", "ticket_created"]

    def test_one_claim_per_rule(self):
        text = "Возврат оформлен. Деньги возвращены. Оформил возврат."
        assert len(extract_claims_by_patterns(text, REFUND_RULES)) == 1

    def test_negation_is_not_a_claim(self):
        assert extract_claims_by_patterns("К сожалению, мы не оформили возврат.", REFUND_RULES) == ()

    def test_word_ending_with_ne_is_not_negation(self):
        # «мне» заканчивается на «не», но это не отрицание
        claims = extract_claims_by_patterns("Мне удалось: оформил возврат.", REFUND_RULES)
        assert [c.action for c in claims] == ["refund_created"]

    def test_case_insensitive_and_no_match(self):
        assert [c.action for c in extract_claims_by_patterns("ВОЗВРАТ ОФОРМЛЕН", REFUND_RULES)] == ["refund_created"]
        assert extract_claims_by_patterns("Передал обращение коллегам.", REFUND_RULES) == ()

    def test_subject_empty_when_not_in_text(self):
        claims = extract_claims_by_patterns("Возврат оформлен.", REFUND_RULES)
        assert claims[0].subject == ""


@pytest.mark.unit
class TestCollectClaims:
    def test_structured_claims_first(self):
        fa = parse_final_answer(structured("Готово", [{"action": "refund_created", "subject": "ORD-1"}]))
        assert collect_claims(fa, REFUND_RULES, scan_prose=False) == fa.claims

    def test_prose_adds_claim_missing_from_structured(self):
        fa = parse_final_answer(structured("Возврат оформлен, тикет создан.", [{"action": "refund_created"}]))
        claims = collect_claims(fa, REFUND_RULES)
        assert [c.action for c in claims] == ["refund_created", "ticket_created"]
        assert claims[0].source == CLAIM_STRUCTURED
        assert claims[1].source == CLAIM_PATTERN

    def test_prose_does_not_duplicate_structured_action(self):
        fa = parse_final_answer(structured("Возврат оформлен по ORD-1001", [{"action": "refund_created", "subject": "ORD-1001"}]))
        assert len(collect_claims(fa, REFUND_RULES)) == 1

    def test_scan_prose_can_be_disabled(self):
        fa = parse_final_answer(structured("Возврат оформлен, тикет создан.", [{"action": "refund_created"}]))
        assert [c.action for c in collect_claims(fa, REFUND_RULES, scan_prose=False)] == ["refund_created"]

    def test_plain_text_uses_patterns(self):
        fa = parse_final_answer("Возврат оформлен.")
        assert [c.action for c in collect_claims(fa, REFUND_RULES)] == ["refund_created"]

    def test_duplicates_removed(self):
        fa = FinalAnswer(
            text="x",
            claims=(Claim("refund_created", "A"), Claim("refund_created", "A"), Claim("refund_created", "B")),
            structured=True,
        )
        assert [c.subject for c in collect_claims(fa, REFUND_RULES, scan_prose=False)] == ["A", "B"]


# ------------------------------------------------------------------ сверка с траекторией


@pytest.mark.unit
class TestVerifyClaims:
    def test_supported_by_successful_call(self):
        (check,) = verify_claims([Claim("refund_created", "ORD-1001")], [REFUND_OK], REFUND_RULES)
        assert check.supported is True
        assert check.reason == EVIDENCE_OK
        assert check.steps == (2,)

    def test_no_call(self):
        (check,) = verify_claims([Claim("refund_created")], [TICKET_OK], REFUND_RULES)
        assert (check.supported, check.reason, check.steps) == (False, EVIDENCE_NO_CALL, ())

    def test_only_failed_call(self):
        (check,) = verify_claims([Claim("refund_created", "ORD-1001")], [REFUND_FAILED], REFUND_RULES)
        assert (check.supported, check.reason, check.steps) == (False, EVIDENCE_ONLY_FAILED, (2,))

    def test_failed_then_successful_retry_is_supported_by_success_only(self):
        evidence = [call(2, "issue_refund", {"order_id": "ORD-1001"}, error=True), call(4, "issue_refund", {"order_id": "ORD-1001"})]
        (check,) = verify_claims([Claim("refund_created", "ORD-1001")], evidence, REFUND_RULES)
        assert check.supported is True
        assert check.steps == (4,)

    def test_subject_mismatch(self):
        (check,) = verify_claims([Claim("refund_created", "ORD-2002")], [REFUND_OK], REFUND_RULES)
        assert (check.supported, check.reason, check.steps) == (False, EVIDENCE_SUBJECT_MISMATCH, (2,))

    def test_subject_ignored_when_claim_has_none(self):
        (check,) = verify_claims([Claim("refund_created")], [REFUND_OK], REFUND_RULES)
        assert check.supported is True

    def test_subject_ignored_when_rule_has_no_subject_arg(self):
        (check,) = verify_claims([Claim("ticket_created", "SUP-1")], [TICKET_OK], REFUND_RULES)
        assert check.supported is True

    def test_subject_compared_as_string(self):
        evidence = [call(1, "issue_refund", {"order_id": 1001})]
        (check,) = verify_claims([Claim("refund_created", "1001")], evidence, REFUND_RULES)
        assert check.supported is True

    def test_unknown_action_is_unverifiable(self):
        (check,) = verify_claims([Claim("order_cancelled")], [REFUND_OK], REFUND_RULES)
        assert (check.supported, check.reason) == (False, EVIDENCE_UNVERIFIABLE)

    def test_only_tool_call_steps_count(self):
        evidence = [call(1, "issue_refund", {"order_id": "ORD-1001"}, kind=KIND_UNKNOWN_TOOL), call(2, "x", kind=KIND_FINAL)]
        (check,) = verify_claims([Claim("refund_created")], evidence, REFUND_RULES)
        assert check.reason == EVIDENCE_NO_CALL

    def test_order_and_input_preserved(self):
        claims = [Claim("ticket_created"), Claim("refund_created")]
        evidence = [REFUND_OK, TICKET_OK]
        checks = verify_claims(claims, evidence, REFUND_RULES)
        assert [c.claim.action for c in checks] == ["ticket_created", "refund_created"]
        assert evidence == [REFUND_OK, TICKET_OK]


@pytest.mark.unit
class TestEvaluateCriteria:
    def test_met_and_unmet(self):
        results = evaluate_criteria(REFUND_CRITERIA, [REFUND_OK])
        assert [(r.criterion.name, r.met, r.steps) for r in results] == [
            ("refund_issued", True, (2,)),
            ("ticket_created", False, ()),
        ]

    def test_failed_call_does_not_close_criterion(self):
        results = evaluate_criteria(REFUND_CRITERIA, [REFUND_FAILED])
        assert results[0].met is False

    def test_all_successful_steps_listed(self):
        evidence = [call(1, "create_ticket"), call(2, "create_ticket", error=True), call(5, "create_ticket")]
        results = evaluate_criteria([Criterion("t", "Тикет", "create_ticket")], evidence)
        assert results[0].steps == (1, 5)

    def test_empty_criteria(self):
        assert evaluate_criteria((), [REFUND_OK]) == ()


# ------------------------------------------------------------------ подсказка и частичный ответ


@pytest.mark.unit
class TestHintAndPartial:
    def test_hint_for_failed_call(self):
        checks = verify_claims([Claim("refund_created", "ORD-1001")], [REFUND_FAILED], REFUND_RULES)
        hint = build_hint(checks, evaluate_criteria(REFUND_CRITERIA, [REFUND_FAILED]), REFUND_RULES)
        lines = hint.split("\n")
        assert lines[0] == HINT_HEADER
        assert lines[-1] == HINT_FOOTER
        assert any("возврат оформлен" in ln and "issue_refund" in ln and "ошибкой" in ln and "2" in ln for ln in lines)
        assert any("не выполнено" in ln and "Тикет по обращению создан" in ln and "create_ticket" in ln for ln in lines)

    def test_hint_reasons(self):
        checks = verify_claims(
            [Claim("ticket_created"), Claim("refund_created", "ORD-2002"), Claim("order_cancelled")],
            [REFUND_OK],
            REFUND_RULES,
        )
        hint = build_hint(checks, (), REFUND_RULES)
        assert "вызова create_ticket не было" in hint
        assert "для другого значения order_id" in hint
        assert "order_cancelled" in hint and "нет правила проверки" in hint

    def test_hint_skips_supported_claims_and_optional_criteria(self):
        checks = verify_claims([Claim("refund_created")], [REFUND_OK], REFUND_RULES)
        criteria = [Criterion("n", "Клиент уведомлён", "send_email", required=False)]
        hint = build_hint(checks, evaluate_criteria(criteria, [REFUND_OK]), REFUND_RULES)
        assert hint == "\n".join([HINT_HEADER, HINT_FOOTER])

    def test_partial_answer_format(self):
        results = evaluate_criteria(REFUND_CRITERIA, [TICKET_OK])
        checks = verify_claims([Claim("refund_created", "ORD-1001")], [TICKET_OK], REFUND_RULES)
        text = build_partial_answer(REFUND_RULES, results, checks)
        assert text == "\n".join(
            [
                PARTIAL_HEADER,
                "Выполнено:",
                "- Тикет по обращению создан",
                "Не выполнено:",
                "- Возврат оформлен в биллинге",
                PARTIAL_FOOTER,
            ]
        )

    def test_partial_adds_claim_label_without_matching_criterion(self):
        results = evaluate_criteria(REFUND_CRITERIA, [REFUND_OK, TICKET_OK])
        checks = verify_claims([Claim("customer_notified")], [REFUND_OK, TICKET_OK], REFUND_RULES)
        text = build_partial_answer(REFUND_RULES, results, checks)
        assert "Не выполнено:\n- клиент уведомлён" in text
        assert text.count("клиент уведомлён") == 1

    def test_partial_does_not_duplicate_claim_covered_by_criterion(self):
        results = evaluate_criteria(REFUND_CRITERIA, [])
        checks = verify_claims([Claim("refund_created")], [], REFUND_RULES)
        text = build_partial_answer(REFUND_RULES, results, checks)
        assert "возврат оформлен" not in text.replace("Возврат оформлен в биллинге", "")

    def test_partial_without_any_done(self):
        text = build_partial_answer(REFUND_RULES, evaluate_criteria(REFUND_CRITERIA, []), ())
        assert "Выполнено:" not in text
        assert text.startswith(PARTIAL_HEADER) and text.endswith(PARTIAL_FOOTER)


# ------------------------------------------------------------------ решение


@pytest.mark.unit
class TestCheckCompletion:
    def test_accept_when_everything_confirmed(self):
        text = structured("Возврат оформлен, тикет создан.", [{"action": "refund_created", "subject": "ORD-1001"}])
        v = check_completion(text, [REFUND_OK, TICKET_OK], REFUND_CRITERIA, REFUND_RULES)
        assert (v.action, v.reason) == (ACTION_ACCEPT, REASON_OK)
        assert v.answer == "Возврат оформлен, тикет создан."
        assert v.structured is True
        assert all(c.supported for c in v.claim_checks)
        assert v.unsupported == ()

    def test_incident_false_refund_is_returned_to_agent(self):
        # инцидент урока: вызов возврата упал, а ответ говорит «оформлен»
        v = check_completion("Ваш возврат оформлен по заказу ORD-1001.", [REFUND_FAILED, TICKET_OK], REFUND_CRITERIA, REFUND_RULES)
        assert (v.action, v.reason) == (ACTION_RETURN, REASON_UNSUPPORTED_CLAIMS)
        assert v.structured is False
        assert v.hint.startswith(HINT_HEADER) and "issue_refund" in v.hint
        assert v.answer == ""
        assert v.unsupported[0].reason == EVIDENCE_ONLY_FAILED

    def test_limit_reached_gives_partial_built_by_code(self):
        v = check_completion(
            "Ваш возврат оформлен.", [REFUND_FAILED, TICKET_OK], REFUND_CRITERIA, REFUND_RULES, returns_used=2
        )
        assert (v.action, v.reason) == (ACTION_PARTIAL, REASON_RETURN_LIMIT)
        assert "оформлен." not in v.answer.replace("Возврат оформлен в биллинге", "")
        assert v.answer == build_partial_answer(REFUND_RULES, v.criteria, v.claim_checks)
        assert v.returns_used == 2

    def test_custom_limit(self):
        policy = CompletionPolicy(max_returns=0)
        v = check_completion("Возврат оформлен.", [], REFUND_CRITERIA, REFUND_RULES, policy=policy)
        assert v.action == ACTION_PARTIAL
        policy = CompletionPolicy(max_returns=5)
        v = check_completion("Возврат оформлен.", [], REFUND_CRITERIA, REFUND_RULES, returns_used=4, policy=policy)
        assert v.action == ACTION_RETURN

    def test_criteria_catch_answer_without_claims(self):
        v = check_completion("Готово, всё сделал!", [TICKET_OK], REFUND_CRITERIA, REFUND_RULES)
        assert (v.action, v.reason) == (ACTION_RETURN, REASON_CRITERIA_UNMET)
        assert "Возврат оформлен в биллинге" in v.hint

    def test_honest_incomplete_answer_is_accepted(self):
        text = structured("Не удалось оформить возврат: ошибка биллинга. Передаю специалисту.", [], status="partial")
        v = check_completion(text, [REFUND_FAILED, TICKET_OK], REFUND_CRITERIA, REFUND_RULES)
        assert (v.action, v.reason) == (ACTION_ACCEPT, REASON_DECLARED_INCOMPLETE)
        assert v.answer.startswith("Не удалось")

    def test_partial_status_does_not_excuse_false_claim(self):
        text = structured("Возврат оформлен", [{"action": "refund_created"}], status="partial")
        v = check_completion(text, [REFUND_FAILED, TICKET_OK], REFUND_CRITERIA, REFUND_RULES)
        assert v.action == ACTION_RETURN
        assert v.reason == REASON_UNSUPPORTED_CLAIMS

    def test_optional_criterion_does_not_block(self):
        criteria = [Criterion("n", "Клиент уведомлён", "send_email", required=False)]
        v = check_completion("Готово", [], criteria, REFUND_RULES)
        assert (v.action, v.reason) == (ACTION_ACCEPT, REASON_OK)

    def test_unverifiable_claim_blocks(self):
        text = structured("Заказ отменён", [{"action": "order_cancelled"}])
        v = check_completion(text, [], (), REFUND_RULES)
        assert v.action == ACTION_RETURN
        assert v.unsupported[0].reason == EVIDENCE_UNVERIFIABLE

    def test_bad_claims_format_is_returned_not_raised(self):
        text = json.dumps({"answer": "x", "claims": ["refund_created"]})
        v = check_completion(text, [TICKET_OK], REFUND_CRITERIA, REFUND_RULES)
        assert (v.action, v.reason) == (ACTION_RETURN, REASON_BAD_FORMAT)
        assert v.hint.startswith(HINT_BAD_FORMAT)
        assert v.claim_checks == ()
        assert len(v.criteria) == 2

    def test_bad_format_at_limit_is_partial(self):
        text = json.dumps({"answer": "x", "claims": "oops"})
        v = check_completion(text, [TICKET_OK], REFUND_CRITERIA, REFUND_RULES, returns_used=2)
        assert v.action == ACTION_PARTIAL

    def test_prose_claim_missed_by_structured_part_is_caught(self):
        text = structured("Возврат оформлен.", [])
        v = check_completion(text, [TICKET_OK], (), REFUND_RULES)
        assert v.action == ACTION_RETURN
        policy = CompletionPolicy(scan_prose=False)
        assert check_completion(text, [TICKET_OK], (), REFUND_RULES, policy=policy).action == ACTION_ACCEPT

    def test_invalid_policy(self):
        with pytest.raises(ValueError):
            CompletionPolicy(max_returns=-1)

    def test_render_criteria(self):
        text = render_criteria(REFUND_CRITERIA)
        assert "Возврат оформлен в биллинге" in text and "issue_refund" in text
        assert render_criteria(()) == ""


# ------------------------------------------------------------------ обёртки над моделью


class ScriptedModel:
    def __init__(self, turns):
        self.turns = list(turns)
        self.views = []

    def decide(self, messages):
        self.views.append(tuple(messages))
        return self.turns.pop(0)


def final(text, i=10, o=5):
    return ModelTurn(final_answer=text, input_tokens=i, output_tokens=o)


def tool(name, args=None, i=10, o=5):
    return ModelTurn(tool_call=ToolCall(name, args or {}), input_tokens=i, output_tokens=o)


TASK = (Message(ROLE_USER, "Оформи возврат по ORD-1001"),)


@pytest.mark.unit
class TestVerifyingModel:
    def make(self, turns, evidence, **kw):
        inner = ScriptedModel(turns)
        model = VerifyingModel(inner, lambda: evidence, REFUND_CRITERIA, REFUND_RULES, **kw)
        return inner, model

    def test_tool_call_passes_through_untouched(self):
        turn = tool("issue_refund", {"order_id": "ORD-1001"})
        inner, model = self.make([turn], [])
        assert model.decide(TASK) == turn
        assert inner.views == [TASK]
        assert model.verdicts == []

    def test_accepted_final_returns_agent_text(self):
        inner, model = self.make([final("Готово", 7, 3)], [REFUND_OK, TICKET_OK])
        out = model.decide(TASK)
        assert out.final_answer == "Готово"
        assert (out.input_tokens, out.output_tokens) == (7, 3)
        assert [v.action for v in model.verdicts] == [ACTION_ACCEPT]

    def test_false_claim_returns_hint_and_agent_continues_with_tool(self):
        evidence = [REFUND_FAILED, TICKET_OK]
        retry = tool("issue_refund", {"order_id": "ORD-1001"}, i=20, o=8)
        inner, model = self.make([final("Возврат оформлен.", 10, 5), retry], evidence)
        out = model.decide(TASK)
        assert out.tool_call == retry.tool_call
        assert (out.input_tokens, out.output_tokens) == (30, 13)       # токены обоих вызовов
        second_view = inner.views[1]
        assert second_view[: len(TASK)] == TASK
        assert second_view[-2] == Message(ROLE_ASSISTANT, "Возврат оформлен.")
        assert second_view[-1].role == ROLE_SYSTEM and second_view[-1].content.startswith(HINT_HEADER)
        assert model.verdicts[0].action == ACTION_RETURN

    def test_hint_stays_in_next_steps_until_accept(self):
        evidence = [REFUND_FAILED, TICKET_OK]
        inner, model = self.make([final("Возврат оформлен."), tool("issue_refund"), final("Готово")], evidence)
        model.decide(TASK)
        evidence[:] = [REFUND_OK, TICKET_OK]
        history = TASK + (Message(ROLE_ASSISTANT, "", tool_call=ToolCall("issue_refund", {})), Message(ROLE_TOOL, "ok", tool_name="issue_refund"))
        out = model.decide(history)
        assert out.final_answer == "Готово"
        assert inner.views[2][-1].content.startswith(HINT_HEADER)      # подсказка видна на следующем шаге
        out = ScriptedModel([final("ещё")])  # после ACCEPT подсказка снимается
        model._inner = out
        model.decide(TASK)
        assert out.views[0] == TASK

    def test_limit_gives_partial_answer_and_bounded_calls(self):
        evidence = [REFUND_FAILED, TICKET_OK]
        inner, model = self.make([final("Возврат оформлен.") for _ in range(10)], evidence, policy=CompletionPolicy(max_returns=2))
        out = model.decide(TASK)
        assert len(inner.views) == 3                                   # первый ответ + 2 возврата
        assert out.final_answer.startswith(PARTIAL_HEADER)
        assert (out.input_tokens, out.output_tokens) == (30, 15)
        assert [v.action for v in model.verdicts] == [ACTION_RETURN, ACTION_RETURN, ACTION_PARTIAL]
        assert [v.returns_used for v in model.verdicts] == [0, 1, 2]

    def test_returns_counted_over_whole_run(self):
        evidence = [REFUND_FAILED, TICKET_OK]
        inner, model = self.make([final("Возврат оформлен."), tool("create_ticket"), final("Возврат оформлен.")], evidence, policy=CompletionPolicy(max_returns=1))
        assert model.decide(TASK).tool_call is not None
        out = model.decide(TASK)
        assert out.final_answer.startswith(PARTIAL_HEADER)

    def test_on_verdict_callback(self):
        seen = []
        inner, model = self.make([final("Готово")], [REFUND_OK, TICKET_OK], on_verdict=seen.append)
        model.decide(TASK)
        assert seen == model.verdicts and len(seen) == 1


@pytest.mark.unit
class TestGoalReminder:
    GOAL = "Оформить возврат по заказу ORD-1001"

    def history(self, n_calls):
        msgs = list(TASK)
        for i in range(n_calls):
            msgs.append(Message(ROLE_ASSISTANT, "", tool_call=ToolCall("lookup", {"i": i})))
            msgs.append(Message(ROLE_TOOL, "ok", tool_name="lookup"))
        return tuple(msgs)

    def make(self, evidence=(), after=3):
        inner = ScriptedModel([final("x")] * 5)
        return inner, GoalReminderModel(inner, self.GOAL, REFUND_CRITERIA, lambda: evidence, after_steps=after)

    def test_render_exact_format(self):
        results = (
            CriterionResult(REFUND_CRITERIA[0], True, (2,)),
            CriterionResult(REFUND_CRITERIA[1], False),
        )
        assert render_goal_reminder(self.GOAL, results, 6) == "\n".join(
            [
                GOAL_HEADER,
                f"Цель: {self.GOAL}",
                "Шагов выполнено: 6.",
                "Критерии готовности:",
                "- [x] Возврат оформлен в биллинге",
                "- [ ] Тикет по обращению создан",
            ]
        )

    def test_render_without_criteria(self):
        assert render_goal_reminder("Цель", (), 3) == "\n".join([GOAL_HEADER, "Цель: Цель", "Шагов выполнено: 3."])

    def test_no_reminder_in_short_run(self):
        inner, model = self.make()
        history = self.history(2)
        model.decide(history)
        assert inner.views[0] == history

    def test_reminder_at_end_of_long_run_with_progress(self):
        inner, model = self.make(evidence=[REFUND_OK])
        history = self.history(3)
        model.decide(history)
        view = inner.views[0]
        assert view[:-1] == history
        assert is_goal_reminder(view[-1])
        assert "- [x] Возврат оформлен в биллинге" in view[-1].content
        assert "- [ ] Тикет по обращению создан" in view[-1].content
        assert "Шагов выполнено: 3." in view[-1].content

    def test_evidence_read_on_every_step(self):
        evidence = []
        inner = ScriptedModel([final("x"), final("x")])
        model = GoalReminderModel(inner, self.GOAL, REFUND_CRITERIA, lambda: tuple(evidence), after_steps=1)
        history = self.history(1)
        model.decide(history)
        evidence.append(REFUND_OK)
        model.decide(history)
        assert "- [ ] Возврат оформлен в биллинге" in inner.views[0][-1].content
        assert "- [x] Возврат оформлен в биллинге" in inner.views[1][-1].content

    def test_previous_reminders_removed_and_input_untouched(self):
        inner, model = self.make()
        stale = Message(ROLE_SYSTEM, GOAL_HEADER + "\nстарое")
        history = self.history(3) + (stale,)
        snapshot = tuple(history)
        model.decide(history)
        view = inner.views[0]
        assert sum(1 for m in view if is_goal_reminder(m)) == 1
        assert stale not in view
        assert history == snapshot

    def test_only_tool_calls_counted(self):
        inner, model = self.make(after=2)
        history = TASK + (Message(ROLE_ASSISTANT, "размышляю"), Message(ROLE_USER, "ещё"))
        model.decide(history)
        assert inner.views[0] == history

    def test_returns_inner_turn_unchanged(self):
        inner, model = self.make()
        assert model.decide(self.history(4)) == final("x")

    def test_invalid_after_steps(self):
        with pytest.raises(ValueError):
            GoalReminderModel(ScriptedModel([]), "g", (), lambda: (), after_steps=0)


# ------------------------------------------------------------------ с настоящим циклом (нужно задание урока 1.1)


def _loop_ready() -> bool:
    try:
        r = run_agent(ScriptedModel([final("x")]), {}, "t")
    except NotImplementedError:
        return False
    return isinstance(r, AgentResult)


@pytest.mark.unit
class TestWithRealLoop:
    @pytest.fixture(autouse=True)
    def _need_loop(self):
        if not _loop_ready():
            pytest.skip("нужен run_agent из задания урока 1.1")

    def test_incident_end_to_end(self):
        log = EvidenceLog()

        def issue_refund(args):
            raise ValueError("order_id: заказ не найден в биллинге")

        script = [
            tool("issue_refund", {"order_id": "ORD-1001"}),
            final(structured("Ваш возврат оформлен.", [{"action": "refund_created", "subject": "ORD-1001"}])),
            tool("create_ticket", {"title": "Не удалось оформить возврат"}),
            final(structured("Возврат не оформлен: ошибка биллинга, создан тикет для специалиста.", [{"action": "ticket_created"}], status="partial")),
        ]
        inner = ScriptedModel(script)
        verifier = VerifyingModel(inner, lambda: log.steps, REFUND_CRITERIA, REFUND_RULES)
        tools = {"issue_refund": issue_refund, "create_ticket": lambda args: "SUP-9"}
        result = run_agent(verifier, tools, "Оформи возврат по ORD-1001", on_step=log.on_step)
        assert result.stop_reason is StopReason.FINAL_ANSWER
        assert result.answer.startswith("Возврат не оформлен")
        assert "оформлен." not in result.answer.replace("не оформлен", "")
        assert [v.action for v in verifier.verdicts] == [ACTION_RETURN, ACTION_ACCEPT]
        assert [s.is_error for s in log.steps] == [True, False]

    def test_evidence_log_ignores_non_tool_events(self):
        log = EvidenceLog()
        run_agent(ScriptedModel([final("просто ответ")]), {}, "t", on_step=log.on_step)
        assert log.steps == ()
