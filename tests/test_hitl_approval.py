from __future__ import annotations

import math
import re
import threading
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest

from app.agents.tool_registry import SIDE_EFFECT_IRREVERSIBLE
from app.agents.tool_safety import (
    DECISION_ALLOW,
    DECISION_DENY,
    REASON_CONFIRMATION_INVALID,
    CallContext,
    ConfirmationError,
    Principal,
    ToolGuard,
    ToolPolicy,
)
from app.hitl.approval import (
    DECISION_APPROVE,
    DECISION_REJECT,
    EVENT_APPROVED,
    EVENT_AUTO_APPROVED,
    EVENT_INVALIDATED,
    EVENT_REFUSED,
    EVENT_REJECTED,
    EVENT_SUBMITTED,
    EVENT_TOKEN_ISSUED,
    GENESIS_HASH,
    LEVEL_AUTO,
    LEVEL_BOARD,
    LEVEL_DUAL,
    LEVEL_SINGLE,
    REASON_ALREADY_APPROVED,
    REASON_ALREADY_USED,
    REASON_BAD_SIGNATURE,
    REASON_DUPLICATE_APPROVER,
    REASON_EXPIRED,
    REASON_GUARD_REFUSED,
    REASON_HASH_MISMATCH,
    REASON_INVALIDATED,
    REASON_NOT_APPROVED,
    REASON_NOT_FOUND,
    REASON_REASON_REQUIRED,
    REASON_REJECTED,
    REASON_ROLE_DENIED,
    REASON_SELF_APPROVAL,
    REASON_TENANT_MISMATCH,
    REASON_TOO_FAST,
    RISK_CRITICAL,
    RISK_HIGH,
    RISK_LOW,
    RISK_MEDIUM,
    STATUS_APPROVED,
    STATUS_CONSUMED,
    STATUS_EXPIRED,
    STATUS_INVALIDATED,
    STATUS_PENDING,
    STATUS_REJECTED,
    ActionProposal,
    ApprovalError,
    ApprovalPipeline,
    ApprovalRecord,
    Approver,
    AuditLog,
    action_hash,
    default_policy,
    sign_record,
    verify_record,
)
from app.routing.tool_guard import CallVerdict, ToolCall
from app.routing.tools import ToolSelection

# --------------------------------------------------------------------------
# Вспомогательные объекты
# --------------------------------------------------------------------------

SECRET = b"approval-unit-secret"
START = 1_000_000.0
TOOL = "contracts__send_change"

MANAGER = Approver("boris", frozenset({"manager"}))
FINANCE = Approver("vera", frozenset({"finance_controller"}))
CFO = Approver("gleb", frozenset({"cfo"}))


class FakeClock:
    def __init__(self, now: float = START) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def proposal(**over: Any) -> ActionProposal:
    base: dict[str, Any] = {
        "tool": TOOL,
        "arguments": {"contract_id": "CT-77", "supplier": "ООО Вектор", "new_price": 1_200_000},
        "requester_id": "anna",
        "tenant_id": "acme",
        "risk": RISK_MEDIUM,
        "amount_rub": 50_000.0,
        "summary": "Изменить цену по договору CT-77",
    }
    base.update(over)
    return ActionProposal(**base)


def make_pipeline(clock: FakeClock | None = None, **policy_over: Any) -> tuple[ApprovalPipeline, FakeClock]:
    clock = clock or FakeClock()
    policy = replace(default_policy(), **policy_over) if policy_over else default_policy()
    return ApprovalPipeline(policy, secret=SECRET, clock=clock), clock


def decide(pipe: ApprovalPipeline, clock: FakeClock, request, approver: Approver, reason: str = "проверил"):
    """Человек посмотрел на запрос 11 секунд и одобрил то, что видел."""
    clock.advance(11)
    return pipe.approve(request.request_id, approver, reason, seen_hash=request.action_hash)


def approve_all(pipe: ApprovalPipeline, clock: FakeClock, request, *approvers: Approver):
    for approver in approvers:
        request = decide(pipe, clock, request, approver)
    return request


def code_of(exc: pytest.ExceptionInfo[ApprovalError]) -> str:
    return exc.value.code


class FakeGuard:
    """Двойник ToolGuard.confirm: запоминает вызовы и либо выдаёт токен, либо бросает ConfirmationError."""

    def __init__(self, token: str = "tok-1", error: Exception | None = None) -> None:
        self.token = token
        self.error = error
        self.calls: list[tuple[Any, ToolCall, str]] = []

    def confirm(self, ctx: Any, call: ToolCall, *, idempotency_key: str = "") -> str:
        self.calls.append((ctx, call, idempotency_key))
        if self.error is not None:
            raise self.error
        return self.token


def fake_ctx(tenant: str = "acme") -> Any:
    return SimpleNamespace(principal=SimpleNamespace(tenant_id=tenant, user_id="anna"))


# --------------------------------------------------------------------------
# Упражнение 1: уровни, хэш действия, подпись, аудит-журнал
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestLevelPolicy:
    @pytest.mark.parametrize(
        "risk, amount, level, basis",
        [
            (RISK_LOW, 0.0, LEVEL_AUTO, "both"),
            (RISK_LOW, 99_999.99, LEVEL_AUTO, "both"),
            (RISK_MEDIUM, 0.0, LEVEL_SINGLE, "risk"),
            (RISK_HIGH, 0.0, LEVEL_DUAL, "risk"),
            (RISK_CRITICAL, 0.0, LEVEL_BOARD, "risk"),
            (RISK_LOW, 100_000.0, LEVEL_SINGLE, "amount"),
            (RISK_LOW, 1_000_000.0, LEVEL_DUAL, "amount"),
            (RISK_LOW, 18_000_000.0, LEVEL_BOARD, "amount"),
            (RISK_HIGH, 150_000.0, LEVEL_DUAL, "risk"),
            (RISK_MEDIUM, 150_000.0, LEVEL_SINGLE, "both"),
            (RISK_MEDIUM, 2_000_000.0, LEVEL_DUAL, "amount"),
            (RISK_HIGH, 20_000_000.0, LEVEL_BOARD, "amount"),
        ],
    )
    def test_level_is_max_of_risk_and_amount(self, risk, amount, level, basis):
        decision = default_policy().level_for(proposal(risk=risk, amount_rub=amount))
        assert decision.level == level
        assert decision.basis == basis

    def test_decision_exposes_both_sources(self):
        decision = default_policy().level_for(proposal(risk=RISK_MEDIUM, amount_rub=2_000_000.0))
        assert decision.by_risk == LEVEL_SINGLE
        assert decision.by_amount == LEVEL_DUAL

    def test_unknown_risk_fails_closed(self):
        with pytest.raises(ValueError):
            default_policy().level_for(proposal(risk="negligible"))

    @pytest.mark.parametrize("amount", [-1.0, math.nan, math.inf])
    def test_invalid_amount_rejected(self, amount):
        with pytest.raises(ValueError):
            default_policy().level_for(proposal(amount_rub=amount))

    def test_policy_does_not_depend_on_tiers_order(self):
        policy = default_policy()
        shuffled = replace(policy, amount_tiers=tuple(reversed(policy.amount_tiers)))
        assert shuffled.level_for(proposal(risk=RISK_LOW, amount_rub=18_000_000.0)).level == LEVEL_BOARD


@pytest.mark.unit
class TestActionHash:
    def test_shape(self):
        assert re.fullmatch(r"[0-9a-f]{64}", action_hash(proposal()))

    def test_argument_order_does_not_matter(self):
        a = proposal(arguments={"x": 1, "y": {"b": 1, "a": 2}})
        b = proposal(arguments={"y": {"a": 2, "b": 1}, "x": 1})
        assert action_hash(a) == action_hash(b)

    def test_integral_float_equals_int(self):
        assert action_hash(proposal(arguments={"new_price": 1500})) == action_hash(proposal(arguments={"new_price": 1500.0}))

    def test_summary_is_not_part_of_hash(self):
        assert action_hash(proposal(summary="один текст")) == action_hash(proposal(summary="другой текст"))

    @pytest.mark.parametrize(
        "change",
        [
            {"tool": "contracts__cancel"},
            {"arguments": {"contract_id": "CT-77", "supplier": "ООО Вектор", "new_price": 1_200_001}},
            {"arguments": {"contract_id": "CT-77", "supplier": "ООО Вектор", "new_price": 1_200_000, "extra": 1}},
            {"tenant_id": "other"},
            {"requester_id": "boris"},
            {"risk": RISK_LOW},
            {"amount_rub": 50_001.0},
        ],
    )
    def test_every_bound_field_changes_hash(self, change):
        assert action_hash(proposal(**change)) != action_hash(proposal())

    def test_non_finite_amount_raises(self):
        with pytest.raises(ValueError):
            action_hash(proposal(amount_rub=math.nan))

    def test_nested_list_order_matters(self):
        assert action_hash(proposal(arguments={"items": [1, 2]})) != action_hash(proposal(arguments={"items": [2, 1]}))


def _record(**over: Any) -> ApprovalRecord:
    base: dict[str, Any] = {
        "request_id": "apr_000001",
        "stage": "manager",
        "approver_id": "boris",
        "decision": DECISION_APPROVE,
        "reason": "Договор проверен, цена по прайсу",
        "action_hash": "a" * 64,
        "decided_at": START,
        "signature": "",
    }
    base.update(over)
    return ApprovalRecord(**base)


@pytest.mark.unit
class TestRecordSignature:
    def test_sign_is_hex_and_deterministic(self):
        record = _record()
        sig = sign_record(SECRET, record)
        assert re.fullmatch(r"[0-9a-f]{64}", sig)
        assert sig == sign_record(SECRET, record)

    def test_signature_field_is_not_signed(self):
        assert sign_record(SECRET, _record()) == sign_record(SECRET, _record(signature="что угодно"))

    def test_verify_roundtrip(self):
        record = _record()
        assert verify_record(SECRET, replace(record, signature=sign_record(SECRET, record)))

    @pytest.mark.parametrize(
        "change",
        [
            {"request_id": "apr_000002"},
            {"stage": "finance"},
            {"approver_id": "anna"},
            {"decision": DECISION_REJECT},
            {"reason": "другая причина"},
            {"action_hash": "b" * 64},
            {"decided_at": START + 1},
        ],
    )
    def test_any_field_change_breaks_signature(self, change):
        record = _record()
        signed = replace(record, signature=sign_record(SECRET, record))
        assert not verify_record(SECRET, replace(signed, **change))

    def test_other_secret_does_not_verify(self):
        record = _record()
        signed = replace(record, signature=sign_record(SECRET, record))
        assert not verify_record(b"other-secret", signed)

    def test_garbage_signature_is_false_not_error(self):
        assert verify_record(SECRET, _record(signature="не hex")) is False


@pytest.mark.unit
class TestAuditLog:
    def test_chain_links_events(self):
        clock = FakeClock()
        log = AuditLog(clock=clock)
        first = log.append(EVENT_SUBMITTED, "apr_1", actor="anna", action_hash="h")
        clock.advance(5)
        second = log.append(EVENT_APPROVED, "apr_1", actor="boris", reason="ок")
        assert (first.seq, second.seq) == (1, 2)
        assert first.prev_hash == GENESIS_HASH
        assert second.prev_hash == first.hash
        assert second.ts == START + 5
        assert re.fullmatch(r"[0-9a-f]{64}", first.hash)
        assert first.hash != second.hash

    def test_events_filter_and_copy(self):
        log = AuditLog(clock=FakeClock())
        log.append(EVENT_SUBMITTED, "apr_1")
        log.append(EVENT_SUBMITTED, "apr_2")
        log.append(EVENT_APPROVED, "apr_1")
        assert [e.event for e in log.events("apr_1")] == [EVENT_SUBMITTED, EVENT_APPROVED]
        assert len(log.events()) == 3
        assert isinstance(log.events(), tuple)

    def test_details_are_copied(self):
        log = AuditLog(clock=FakeClock())
        details = {"code": "x"}
        event = log.append(EVENT_REFUSED, "apr_1", details=details)
        details["code"] = "изменили снаружи"
        assert event.details["code"] == "x"
        assert log.events()[0].details["code"] == "x"

    def test_intact_chain_verifies(self):
        log = AuditLog(clock=FakeClock())
        for i in range(5):
            log.append(EVENT_APPROVED, f"apr_{i}", actor="boris", reason=f"причина {i}", details={"n": i})
        assert AuditLog.verify_chain(log.events()) is True
        assert AuditLog.verify_chain(()) is True

    def test_edited_event_is_detected(self):
        log = AuditLog(clock=FakeClock())
        for i in range(4):
            log.append(EVENT_APPROVED, "apr_1", actor="boris", reason=f"причина {i}")
        events = list(log.events())
        events[1] = replace(events[1], reason="одобрил за три секунды, но написал иначе")
        assert AuditLog.verify_chain(events) is False

    def test_deleted_event_is_detected(self):
        log = AuditLog(clock=FakeClock())
        for i in range(4):
            log.append(EVENT_APPROVED, "apr_1", reason=str(i))
        events = list(log.events())
        del events[1]
        assert AuditLog.verify_chain(events) is False

    def test_reordered_events_are_detected(self):
        log = AuditLog(clock=FakeClock())
        for i in range(3):
            log.append(EVENT_APPROVED, "apr_1", reason=str(i))
        events = list(log.events())
        events[0], events[1] = events[1], events[0]
        assert AuditLog.verify_chain(events) is False

    def test_truncated_tail_still_verifies_but_head_cut_does_not(self):
        log = AuditLog(clock=FakeClock())
        for i in range(3):
            log.append(EVENT_APPROVED, "apr_1", reason=str(i))
        events = list(log.events())
        assert AuditLog.verify_chain(events[:2]) is True
        assert AuditLog.verify_chain(events[1:]) is False

    def test_concurrent_appends_keep_chain(self):
        log = AuditLog(clock=FakeClock())

        def work(n: int) -> None:
            for i in range(25):
                log.append(EVENT_APPROVED, f"apr_{n}", reason=str(i))

        threads = [threading.Thread(target=work, args=(n,)) for n in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len(log.events()) == 200
        assert AuditLog.verify_chain(log.events()) is True


# --------------------------------------------------------------------------
# Упражнение 2: pipeline и интеграция с ToolGuard
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestSubmit:
    def test_pending_request_with_stages(self):
        pipe, clock = make_pipeline()
        request = pipe.submit(proposal(risk=RISK_HIGH))
        assert request.request_id == "apr_000001"
        assert request.status == STATUS_PENDING
        assert request.level == LEVEL_DUAL
        assert [s.name for s in request.stages] == ["manager", "finance"]
        assert request.action_hash == action_hash(proposal(risk=RISK_HIGH))
        assert request.created_at == clock.now
        assert pipe.store.get(request.request_id) == request

    def test_ids_are_sequential(self):
        pipe, _ = make_pipeline()
        assert [pipe.submit(proposal()).request_id for _ in range(3)] == ["apr_000001", "apr_000002", "apr_000003"]

    def test_low_risk_is_auto_approved_and_logged(self):
        pipe, clock = make_pipeline()
        request = pipe.submit(proposal(risk=RISK_LOW, amount_rub=0.0))
        assert request.level == LEVEL_AUTO
        assert request.status == STATUS_APPROVED
        assert request.approved_at == clock.now
        events = pipe.audit.events(request.request_id)
        assert [e.event for e in events] == [EVENT_AUTO_APPROVED]
        assert events[0].action_hash == request.action_hash

    def test_submit_event_has_level_details(self):
        pipe, _ = make_pipeline()
        request = pipe.submit(proposal(risk=RISK_LOW, amount_rub=18_000_000.0))
        event = pipe.audit.events(request.request_id)[0]
        assert event.event == EVENT_SUBMITTED
        assert event.actor == "anna"
        assert event.details["level"] == LEVEL_BOARD
        assert event.details["basis"] == "amount"
        assert event.details["tool"] == TOOL

    @pytest.mark.parametrize("change", [{"requester_id": ""}, {"tenant_id": ""}, {"risk": "unknown"}, {"amount_rub": math.nan}])
    def test_invalid_proposal_rejected(self, change):
        pipe, _ = make_pipeline()
        with pytest.raises(ValueError):
            pipe.submit(proposal(**change))

    def test_empty_secret_rejected(self):
        with pytest.raises(ValueError):
            ApprovalPipeline(default_policy(), secret=b"")


@pytest.mark.unit
class TestApprove:
    def test_single_stage_flow_produces_signed_record(self):
        pipe, clock = make_pipeline()
        request = pipe.submit(proposal())
        approved = decide(pipe, clock, request, MANAGER, "  Цена соответствует прайсу  ")
        assert approved.status == STATUS_APPROVED
        assert approved.approved_at == clock.now
        (record,) = approved.records
        assert (record.stage, record.approver_id, record.decision) == ("manager", "boris", DECISION_APPROVE)
        assert record.reason == "Цена соответствует прайсу"
        assert record.action_hash == request.action_hash
        assert record.decided_at == clock.now
        assert verify_record(SECRET, record)
        assert pipe.store.get(request.request_id) == approved

    def test_dual_flow_needs_both_stages_in_order(self):
        pipe, clock = make_pipeline()
        request = pipe.submit(proposal(risk=RISK_HIGH))
        after_first = decide(pipe, clock, request, MANAGER)
        assert after_first.status == STATUS_PENDING
        assert after_first.approved_at is None
        final = decide(pipe, clock, after_first, FINANCE)
        assert final.status == STATUS_APPROVED
        assert [r.stage for r in final.records] == ["manager", "finance"]

    def test_approval_is_logged_with_reason(self):
        pipe, clock = make_pipeline()
        request = pipe.submit(proposal())
        decide(pipe, clock, request, MANAGER, "Сверил с договором")
        event = pipe.audit.events(request.request_id)[-1]
        assert event.event == EVENT_APPROVED
        assert event.actor == "boris"
        assert event.reason == "Сверил с договором"
        assert event.details["stage"] == "manager"
        assert event.details["stages_done"] == 1
        assert event.details["stages_total"] == 1

    def test_requester_cannot_approve_own_request(self):
        pipe, clock = make_pipeline()
        request = pipe.submit(proposal(risk=RISK_LOW, amount_rub=18_000_000.0, requester_id="anna"))
        clock.advance(11)
        author = Approver("anna", frozenset({"manager", "finance_controller", "cfo"}))
        with pytest.raises(ApprovalError) as exc:
            pipe.approve(request.request_id, author, "сам проверил", seen_hash=request.action_hash)
        assert code_of(exc) == REASON_SELF_APPROVAL
        assert pipe.status(request.request_id) == STATUS_PENDING
        refused = pipe.audit.events(request.request_id)[-1]
        assert refused.event == EVENT_REFUSED
        assert refused.actor == "anna"
        assert refused.details["code"] == REASON_SELF_APPROVAL

    def test_same_person_cannot_sign_two_stages(self):
        pipe, clock = make_pipeline()
        request = pipe.submit(proposal(risk=RISK_HIGH))
        both = Approver("boris", frozenset({"manager", "finance_controller"}))
        request = decide(pipe, clock, request, both)
        with pytest.raises(ApprovalError) as exc:
            decide(pipe, clock, request, both)
        assert code_of(exc) == REASON_DUPLICATE_APPROVER

    def test_role_is_checked_against_current_stage(self):
        pipe, clock = make_pipeline()
        request = pipe.submit(proposal(risk=RISK_HIGH))
        with pytest.raises(ApprovalError) as exc:
            decide(pipe, clock, request, FINANCE)  # финансы не могут идти первыми
        assert code_of(exc) == REASON_ROLE_DENIED
        with pytest.raises(ApprovalError) as exc:
            decide(pipe, clock, request, Approver("nobody", frozenset()))
        assert code_of(exc) == REASON_ROLE_DENIED

    def test_three_second_approval_is_refused(self):
        pipe, clock = make_pipeline()
        request = pipe.submit(proposal())
        clock.advance(3)
        with pytest.raises(ApprovalError) as exc:
            pipe.approve(request.request_id, MANAGER, "ок", seen_hash=request.action_hash)
        assert code_of(exc) == REASON_TOO_FAST
        clock.advance(7)  # ровно min_review_s с момента создания
        assert pipe.approve(request.request_id, MANAGER, "ок", seen_hash=request.action_hash).status == STATUS_APPROVED

    def test_review_time_of_second_stage_counts_from_first_decision(self):
        pipe, clock = make_pipeline()
        request = pipe.submit(proposal(risk=RISK_HIGH))
        request = decide(pipe, clock, request, MANAGER)
        clock.advance(2)
        with pytest.raises(ApprovalError) as exc:
            pipe.approve(request.request_id, FINANCE, "ок", seen_hash=request.action_hash)
        assert code_of(exc) == REASON_TOO_FAST

    def test_reason_is_required(self):
        pipe, clock = make_pipeline()
        request = pipe.submit(proposal())
        for empty in ("", "   \n"):
            with pytest.raises(ApprovalError) as exc:
                decide(pipe, clock, request, MANAGER, empty)
            assert code_of(exc) == REASON_REASON_REQUIRED

    def test_stale_hash_is_refused_without_invalidation(self):
        pipe, clock = make_pipeline()
        request = pipe.submit(proposal())
        clock.advance(11)
        with pytest.raises(ApprovalError) as exc:
            pipe.approve(request.request_id, MANAGER, "ок", seen_hash=action_hash(proposal(amount_rub=1.0)))
        assert code_of(exc) == REASON_HASH_MISMATCH
        assert pipe.status(request.request_id) == STATUS_PENDING

    def test_second_approve_after_final_is_refused(self):
        pipe, clock = make_pipeline()
        request = decide(pipe, clock, pipe.submit(proposal()), MANAGER)
        for reason in ("ещё раз", ""):  # статус проверяется раньше причины
            with pytest.raises(ApprovalError) as exc:
                decide(pipe, clock, request, MANAGER, reason)
            assert code_of(exc) == REASON_ALREADY_APPROVED

    def test_unknown_request(self):
        pipe, _ = make_pipeline()
        with pytest.raises(ApprovalError) as exc:
            pipe.approve("apr_999999", MANAGER, "ок", seen_hash="x")
        assert code_of(exc) == REASON_NOT_FOUND

    def test_every_refusal_is_in_audit_with_code(self):
        pipe, clock = make_pipeline()
        request = pipe.submit(proposal(risk=RISK_HIGH))
        for approver, reason in [(FINANCE, "ок"), (MANAGER, "")]:
            with pytest.raises(ApprovalError):
                decide(pipe, clock, request, approver, reason)
        codes = [e.details["code"] for e in pipe.audit.events(request.request_id) if e.event == EVENT_REFUSED]
        assert codes == [REASON_ROLE_DENIED, REASON_REASON_REQUIRED]


@pytest.mark.unit
class TestReject:
    def test_reject_is_signed_and_terminal(self):
        pipe, clock = make_pipeline()
        request = pipe.submit(proposal(risk=RISK_HIGH))
        clock.advance(1)  # отказать можно быстро
        rejected = pipe.reject(request.request_id, MANAGER, "Цена не согласована с закупками")
        assert rejected.status == STATUS_REJECTED
        (record,) = rejected.records
        assert record.decision == DECISION_REJECT
        assert verify_record(SECRET, record)
        event = pipe.audit.events(request.request_id)[-1]
        assert (event.event, event.actor, event.reason) == (EVENT_REJECTED, "boris", "Цена не согласована с закупками")
        with pytest.raises(ApprovalError) as exc:
            decide(pipe, clock, request, MANAGER)
        assert code_of(exc) == REASON_REJECTED

    def test_reject_requires_reason_and_role(self):
        pipe, _ = make_pipeline()
        request = pipe.submit(proposal())
        with pytest.raises(ApprovalError) as exc:
            pipe.reject(request.request_id, MANAGER, " ")
        assert code_of(exc) == REASON_REASON_REQUIRED
        with pytest.raises(ApprovalError) as exc:
            pipe.reject(request.request_id, CFO, "не мой этап")
        assert code_of(exc) == REASON_ROLE_DENIED
        assert pipe.status(request.request_id) == STATUS_PENDING

    def test_rejected_cannot_be_used(self):
        pipe, _ = make_pipeline()
        request = pipe.submit(proposal())
        pipe.reject(request.request_id, MANAGER, "нет")
        with pytest.raises(ApprovalError) as exc:
            pipe.authorize(request.request_id, proposal())
        assert code_of(exc) == REASON_REJECTED


@pytest.mark.unit
class TestExpiry:
    def test_approved_request_expires(self):
        pipe, clock = make_pipeline(approval_ttl_s=900.0)
        request = decide(pipe, clock, pipe.submit(proposal()), MANAGER)
        clock.advance(899)
        assert pipe.status(request.request_id) == STATUS_APPROVED
        assert pipe.authorize(request.request_id, proposal()).request_id == request.request_id
        clock.advance(1)
        assert pipe.status(request.request_id) == STATUS_EXPIRED
        with pytest.raises(ApprovalError) as exc:
            pipe.authorize(request.request_id, proposal())
        assert code_of(exc) == REASON_EXPIRED

    def test_ttl_counts_from_last_stage(self):
        pipe, clock = make_pipeline(approval_ttl_s=900.0)
        request = pipe.submit(proposal(risk=RISK_HIGH))
        request = decide(pipe, clock, request, MANAGER)
        clock.advance(600)
        request = decide(pipe, clock, request, FINANCE)
        clock.advance(800)
        assert pipe.authorize(request.request_id, proposal(risk=RISK_HIGH)).status == STATUS_APPROVED

    def test_pending_request_expires_and_cannot_be_approved(self):
        pipe, clock = make_pipeline(request_ttl_s=3600.0)
        request = pipe.submit(proposal())
        clock.advance(3600)
        assert pipe.status(request.request_id) == STATUS_EXPIRED
        with pytest.raises(ApprovalError) as exc:
            pipe.approve(request.request_id, MANAGER, "ок", seen_hash=request.action_hash)
        assert code_of(exc) == REASON_EXPIRED

    def test_auto_approval_also_expires(self):
        pipe, clock = make_pipeline(approval_ttl_s=60.0)
        request = pipe.submit(proposal(risk=RISK_LOW, amount_rub=0.0))
        clock.advance(60)
        with pytest.raises(ApprovalError) as exc:
            pipe.authorize(request.request_id, proposal(risk=RISK_LOW, amount_rub=0.0))
        assert code_of(exc) == REASON_EXPIRED


@pytest.mark.unit
class TestAuthorize:
    def test_pending_is_not_usable(self):
        pipe, _ = make_pipeline()
        request = pipe.submit(proposal())
        with pytest.raises(ApprovalError) as exc:
            pipe.authorize(request.request_id, proposal())
        assert code_of(exc) == REASON_NOT_APPROVED

    def test_partially_approved_is_not_usable(self):
        pipe, clock = make_pipeline()
        request = decide(pipe, clock, pipe.submit(proposal(risk=RISK_HIGH)), MANAGER)
        with pytest.raises(ApprovalError) as exc:
            pipe.authorize(request.request_id, proposal(risk=RISK_HIGH))
        assert code_of(exc) == REASON_NOT_APPROVED

    def test_approved_same_action_is_usable(self):
        pipe, clock = make_pipeline()
        request = decide(pipe, clock, pipe.submit(proposal()), MANAGER)
        assert pipe.authorize(request.request_id, proposal()).status == STATUS_APPROVED
        assert pipe.status(request.request_id) == STATUS_APPROVED  # authorize ничего не тратит

    def test_equivalent_arguments_are_the_same_action(self):
        pipe, clock = make_pipeline()
        request = decide(pipe, clock, pipe.submit(proposal(arguments={"a": 1500, "b": 2})), MANAGER)
        assert pipe.authorize(request.request_id, proposal(arguments={"b": 2, "a": 1500.0}))

    def test_changed_action_invalidates_approval_for_good(self):
        pipe, clock = make_pipeline()
        request = decide(pipe, clock, pipe.submit(proposal()), MANAGER)
        changed = proposal(arguments={"contract_id": "CT-77", "supplier": "ООО Вектор", "new_price": 18_000_000})
        with pytest.raises(ApprovalError) as exc:
            pipe.authorize(request.request_id, changed)
        assert code_of(exc) == REASON_HASH_MISMATCH
        assert pipe.status(request.request_id) == STATUS_INVALIDATED
        event = pipe.audit.events(request.request_id)[-1]
        assert event.event == EVENT_INVALIDATED
        assert event.details["code"] == REASON_HASH_MISMATCH
        assert event.details["approved_hash"] == request.action_hash
        assert event.details["current_hash"] == action_hash(changed)
        with pytest.raises(ApprovalError) as exc:  # возврат к исходному действию одобрение не оживляет
            pipe.authorize(request.request_id, proposal())
        assert code_of(exc) == REASON_INVALIDATED

    def test_tampered_reason_breaks_signature(self):
        pipe, clock = make_pipeline()
        request = decide(pipe, clock, pipe.submit(proposal()), MANAGER, "проверил")
        forged = replace(request.records[0], reason="переписали задним числом")
        pipe.store.put(replace(request, records=(forged,)))
        with pytest.raises(ApprovalError) as exc:
            pipe.authorize(request.request_id, proposal())
        assert code_of(exc) == REASON_BAD_SIGNATURE
        assert pipe.status(request.request_id) == STATUS_INVALIDATED

    def test_record_signed_for_other_action_is_rejected(self):
        pipe, clock = make_pipeline()
        request = decide(pipe, clock, pipe.submit(proposal()), MANAGER)
        other = replace(request.records[0], action_hash="f" * 64)
        other = replace(other, signature=sign_record(SECRET, other))  # подпись верна, но хэш чужой
        pipe.store.put(replace(request, records=(other,)))
        with pytest.raises(ApprovalError) as exc:
            pipe.authorize(request.request_id, proposal())
        assert code_of(exc) == REASON_BAD_SIGNATURE

    def test_missing_stage_record_is_rejected(self):
        pipe, clock = make_pipeline()
        request = pipe.submit(proposal(risk=RISK_HIGH))
        request = approve_all(pipe, clock, request, MANAGER, FINANCE)
        pipe.store.put(replace(request, records=request.records[:1]))  # статус approved, а подписей меньше
        with pytest.raises(ApprovalError) as exc:
            pipe.authorize(request.request_id, proposal(risk=RISK_HIGH))
        assert code_of(exc) == REASON_BAD_SIGNATURE

    def test_unknown_request(self):
        pipe, _ = make_pipeline()
        with pytest.raises(ApprovalError) as exc:
            pipe.authorize("apr_000042", proposal())
        assert code_of(exc) == REASON_NOT_FOUND


@pytest.mark.unit
class TestIssueConfirmation:
    def test_token_is_issued_for_exact_action_and_spent(self):
        pipe, clock = make_pipeline()
        request = decide(pipe, clock, pipe.submit(proposal()), MANAGER)
        guard = FakeGuard(token="tok-xyz")
        ctx = fake_ctx()
        token = pipe.issue_confirmation(request.request_id, proposal(), guard, ctx, idempotency_key="k-1")
        assert token == "tok-xyz"
        (seen_ctx, call, key) = guard.calls[0]
        assert seen_ctx is ctx
        assert call == ToolCall(TOOL, dict(proposal().arguments))
        assert key == "k-1"
        assert pipe.status(request.request_id) == STATUS_CONSUMED
        events = pipe.audit.events(request.request_id)
        assert events[-1].event == EVENT_TOKEN_ISSUED
        assert "tok-xyz" not in repr(events)

    def test_second_issue_is_refused(self):
        pipe, clock = make_pipeline()
        request = decide(pipe, clock, pipe.submit(proposal()), MANAGER)
        guard = FakeGuard()
        pipe.issue_confirmation(request.request_id, proposal(), guard, fake_ctx())
        with pytest.raises(ApprovalError) as exc:
            pipe.issue_confirmation(request.request_id, proposal(), guard, fake_ctx())
        assert code_of(exc) == REASON_ALREADY_USED
        assert len(guard.calls) == 1

    def test_not_approved_never_reaches_guard(self):
        pipe, _ = make_pipeline()
        request = pipe.submit(proposal())
        guard = FakeGuard()
        with pytest.raises(ApprovalError) as exc:
            pipe.issue_confirmation(request.request_id, proposal(), guard, fake_ctx())
        assert code_of(exc) == REASON_NOT_APPROVED
        assert guard.calls == []

    def test_changed_action_never_reaches_guard(self):
        pipe, clock = make_pipeline()
        request = decide(pipe, clock, pipe.submit(proposal()), MANAGER)
        guard = FakeGuard()
        with pytest.raises(ApprovalError) as exc:
            pipe.issue_confirmation(request.request_id, proposal(amount_rub=18_000_000.0), guard, fake_ctx())
        assert code_of(exc) == REASON_HASH_MISMATCH
        assert guard.calls == []

    def test_foreign_tenant_context_is_refused(self):
        pipe, clock = make_pipeline()
        request = decide(pipe, clock, pipe.submit(proposal()), MANAGER)
        guard = FakeGuard()
        with pytest.raises(ApprovalError) as exc:
            pipe.issue_confirmation(request.request_id, proposal(), guard, fake_ctx("other"))
        assert code_of(exc) == REASON_TENANT_MISMATCH
        assert guard.calls == []
        assert pipe.status(request.request_id) == STATUS_APPROVED

    def test_guard_refusal_does_not_spend_approval(self):
        pipe, clock = make_pipeline()
        request = decide(pipe, clock, pipe.submit(proposal()), MANAGER)
        broken = FakeGuard(error=ConfirmationError("already_executed"))
        with pytest.raises(ApprovalError) as exc:
            pipe.issue_confirmation(request.request_id, proposal(), broken, fake_ctx())
        assert code_of(exc) == REASON_GUARD_REFUSED
        assert "already_executed" in str(exc.value)
        assert pipe.status(request.request_id) == STATUS_APPROVED
        assert pipe.issue_confirmation(request.request_id, proposal(), FakeGuard(token="ok"), fake_ctx()) == "ok"

    def test_auto_level_also_goes_through_confirmation(self):
        pipe, _ = make_pipeline()
        auto = proposal(risk=RISK_LOW, amount_rub=0.0)
        request = pipe.submit(auto)
        assert pipe.issue_confirmation(request.request_id, auto, FakeGuard(token="t"), fake_ctx()) == "t"

    def test_concurrent_issue_gives_exactly_one_token(self):
        pipe, clock = make_pipeline()
        request = decide(pipe, clock, pipe.submit(proposal()), MANAGER)
        guard = FakeGuard()
        results: list[str] = []
        errors: list[str] = []

        def work() -> None:
            try:
                results.append(pipe.issue_confirmation(request.request_id, proposal(), guard, fake_ctx()))
            except ApprovalError as exc:
                errors.append(exc.code)

        threads = [threading.Thread(target=work) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len(results) == 1
        assert errors == [REASON_ALREADY_USED] * 7
        assert len(guard.calls) == 1


@pytest.mark.unit
class TestExplain:
    def test_explanation_for_dual_in_progress(self):
        pipe, clock = make_pipeline()
        request = pipe.submit(proposal(risk=RISK_HIGH))
        request = decide(pipe, clock, request, MANAGER, "Сверил цену")
        info = pipe.explain(request.request_id)
        assert info.level == LEVEL_DUAL
        assert info.basis == "risk"
        assert info.stages == ("manager", "finance")
        assert info.missing_stages == ("finance",)
        assert info.status == STATUS_PENDING
        assert info.requester_id == "anna"
        assert info.action_hash == request.action_hash
        assert [(d.stage, d.approver_id, d.reason) for d in info.decisions] == [("manager", "boris", "Сверил цену")]

    def test_explanation_for_amount_driven_level(self):
        pipe, _ = make_pipeline()
        request = pipe.submit(proposal(risk=RISK_LOW, amount_rub=18_000_000.0))
        info = pipe.explain(request.request_id)
        assert (info.level, info.basis) == (LEVEL_BOARD, "amount")
        assert info.missing_stages == ("manager", "finance", "cfo")

    def test_rejected_and_invalidated_have_nothing_missing(self):
        pipe, clock = make_pipeline()
        rejected = pipe.submit(proposal(risk=RISK_HIGH))
        pipe.reject(rejected.request_id, MANAGER, "нет")
        assert pipe.explain(rejected.request_id).missing_stages == ()
        assert pipe.explain(rejected.request_id).status == STATUS_REJECTED
        approved = decide(pipe, clock, pipe.submit(proposal()), MANAGER)
        with pytest.raises(ApprovalError):
            pipe.authorize(approved.request_id, proposal(amount_rub=1.0))
        assert pipe.explain(approved.request_id).status == STATUS_INVALIDATED

    def test_explanation_reflects_expiry(self):
        pipe, clock = make_pipeline(request_ttl_s=100.0)
        request = pipe.submit(proposal())
        clock.advance(100)
        assert pipe.explain(request.request_id).status == STATUS_EXPIRED

    def test_unknown_request(self):
        pipe, _ = make_pipeline()
        with pytest.raises(ApprovalError) as exc:
            pipe.explain("apr_000001")
        assert code_of(exc) == REASON_NOT_FOUND


@pytest.mark.unit
class TestStory:
    """Инцидент закупок: изменение на 18 млн рублей."""

    def test_author_cannot_approve_and_three_seconds_are_not_enough(self):
        pipe, clock = make_pipeline()
        big = proposal(risk=RISK_LOW, amount_rub=18_000_000.0, requester_id="anna")
        request = pipe.submit(big)
        assert request.level == LEVEL_BOARD
        author = Approver("anna", frozenset({"manager", "finance_controller", "cfo"}))
        clock.advance(11)
        with pytest.raises(ApprovalError) as exc:
            pipe.approve(request.request_id, author, "сама проверила", seen_hash=request.action_hash)
        assert code_of(exc) == REASON_SELF_APPROVAL
        other = pipe.submit(big)
        clock.advance(3)
        with pytest.raises(ApprovalError) as exc:
            pipe.approve(other.request_id, MANAGER, "ок", seen_hash=other.action_hash)
        assert code_of(exc) == REASON_TOO_FAST

    def test_three_stage_flow_token_and_audit_chain(self):
        pipe, clock = make_pipeline()
        big = proposal(risk=RISK_LOW, amount_rub=18_000_000.0)
        request = approve_all(pipe, clock, pipe.submit(big), MANAGER, FINANCE, CFO)
        assert request.status == STATUS_APPROVED
        assert pipe.issue_confirmation(request.request_id, big, FakeGuard(token="t"), fake_ctx()) == "t"
        kinds = [e.event for e in pipe.audit.events(request.request_id)]
        assert kinds == [EVENT_SUBMITTED, EVENT_APPROVED, EVENT_APPROVED, EVENT_APPROVED, EVENT_TOKEN_ISSUED]
        assert AuditLog.verify_chain(pipe.audit.events()) is True

    def test_substituted_amount_after_approval_is_blocked(self):
        pipe, clock = make_pipeline()
        small = proposal(risk=RISK_MEDIUM, amount_rub=50_000.0)
        request = decide(pipe, clock, pipe.submit(small), MANAGER)
        swapped = proposal(risk=RISK_MEDIUM, amount_rub=18_000_000.0)
        with pytest.raises(ApprovalError) as exc:
            pipe.issue_confirmation(request.request_id, swapped, FakeGuard(), fake_ctx())
        assert code_of(exc) == REASON_HASH_MISMATCH


# --------------------------------------------------------------------------
# Интеграция с настоящим ToolGuard курса 7
# --------------------------------------------------------------------------

GUARD_SECRET = b"guard-unit-secret"


class _Authorize:
    def __call__(self, call: ToolCall, selection: ToolSelection, **kwargs: Any) -> CallVerdict:
        return CallVerdict(True, "ok")


def _selection() -> ToolSelection:
    return ToolSelection(intent="reference", primary=TOOL, allowed=(TOOL,), reason="marker", prompt_tokens=0)


def _real_guard(clock: FakeClock) -> ToolGuard:
    return ToolGuard(
        effects={TOOL: SIDE_EFFECT_IRREVERSIBLE},
        policies=(ToolPolicy(TOOL),),
        secret=GUARD_SECRET,
        clock=clock,
        authorize=_Authorize(),
    )


def _real_ctx() -> CallContext:
    return CallContext(principal=Principal("acme", "anna", frozenset()), run_id="run-1", selection=_selection(), model="m")


def _guard_ready() -> bool:
    # Тесты с настоящим ToolGuard работают, только когда выполнено задание курса 7 по app/agents/tool_safety.py.
    try:
        clock = FakeClock()
        guard = _real_guard(clock)
        call = ToolCall(TOOL, {"a": 1})
        token = guard.confirm(_real_ctx(), call)
        return isinstance(token, str) and guard.check(call, _real_ctx(), confirmation=token).status == DECISION_ALLOW
    except Exception:
        return False


@pytest.mark.unit
@pytest.mark.skipif(not _guard_ready(), reason="нужно выполнить задание курса 7 по app/agents/tool_safety.py")
class TestWithRealToolGuard:
    def test_approved_action_gets_token_that_guard_accepts(self):
        pipe, clock = make_pipeline()
        guard = _real_guard(clock)
        prop = proposal()
        request = decide(pipe, clock, pipe.submit(prop), MANAGER)
        token = pipe.issue_confirmation(request.request_id, prop, guard, _real_ctx())
        decision = guard.check(ToolCall(prop.tool, dict(prop.arguments)), _real_ctx(), confirmation=token)
        assert decision.status == DECISION_ALLOW

    def test_token_does_not_fit_changed_arguments(self):
        pipe, clock = make_pipeline()
        guard = _real_guard(clock)
        prop = proposal()
        request = decide(pipe, clock, pipe.submit(prop), MANAGER)
        token = pipe.issue_confirmation(request.request_id, prop, guard, _real_ctx())
        changed = ToolCall(prop.tool, {**prop.arguments, "new_price": 18_000_000})
        decision = guard.check(changed, _real_ctx(), confirmation=token)
        assert decision.status == DECISION_DENY
        assert decision.reason == REASON_CONFIRMATION_INVALID

    def test_pipeline_refuses_before_guard_when_action_changed(self):
        pipe, clock = make_pipeline()
        guard = _real_guard(clock)
        request = decide(pipe, clock, pipe.submit(proposal()), MANAGER)
        changed = proposal(arguments={"contract_id": "CT-77", "new_price": 18_000_000})
        with pytest.raises(ApprovalError) as exc:
            pipe.issue_confirmation(request.request_id, changed, guard, _real_ctx())
        assert code_of(exc) == REASON_HASH_MISMATCH

    def test_guard_without_confirmation_requirement_is_reported(self):
        pipe, clock = make_pipeline()
        read_guard = ToolGuard(
            effects={TOOL: "read"}, secret=GUARD_SECRET, clock=clock, authorize=_Authorize(),
        )
        request = decide(pipe, clock, pipe.submit(proposal()), MANAGER)
        with pytest.raises(ApprovalError) as exc:
            pipe.issue_confirmation(request.request_id, proposal(), read_guard, _real_ctx())
        assert code_of(exc) == REASON_GUARD_REFUSED
        assert pipe.status(request.request_id) == STATUS_APPROVED


@pytest.mark.integration
class TestPersistentStoreIntegration:
    """Нужна БД с версионированием строк: в unit-прогоне пропускается."""

    def test_with_real_database(self):
        pytest.skip("Требуется запущенная БД — выполняется вручную")
