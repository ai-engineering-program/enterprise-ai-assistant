from __future__ import annotations

import math
import re
import threading
from typing import Any, Mapping

import pytest

from app.agents.tool_registry import (
    SIDE_EFFECT_IRREVERSIBLE,
    SIDE_EFFECT_READ,
    SIDE_EFFECT_REVERSIBLE_WRITE,
    CreateTicketArgs,
    ToolSpec,
)
from app.agents.tool_safety import (
    DECISION_ALLOW,
    DECISION_DENY,
    DECISION_DUPLICATE,
    DECISION_IN_PROGRESS,
    DECISION_NEEDS_CONFIRMATION,
    REASON_CONFIRMATION_EXPIRED,
    REASON_CONFIRMATION_INVALID,
    REASON_CONFIRMATION_REQUIRED,
    REASON_KEY_CONFLICT,
    REASON_NO_POLICY,
    REASON_PLAN_FAILED,
    REASON_ROLE_DENIED,
    REASON_TENANT_MISMATCH,
    REASON_TOOL_BLOCKED,
    REASON_USER_MISMATCH,
    RECORD_DONE,
    RECORD_PENDING,
    RECORD_UNKNOWN,
    ActionPlan,
    CallContext,
    ConfirmationError,
    InMemoryIdempotencyStore,
    Principal,
    ToolGuard,
    ToolPolicy,
    arguments_hash,
    canonical_json,
    effects_from_specs,
    idempotency_key,
)
from app.routing.tool_guard import (
    VERDICT_IDENTITY_MISSING,
    VERDICT_NOT_ALLOWED,
    VERDICT_OWNER_MISMATCH,
    VERDICT_UNKNOWN_TOOL,
    CallVerdict,
    ToolCall,
)
from app.routing.tools import ToolSelection

# --------------------------------------------------------------------------
# Вспомогательные объекты
# --------------------------------------------------------------------------

SECRET = b"unit-test-secret"
START = 1_000_000.0

GET = "orders__get_order"           # чтение
COMMENT = "tickets__add_comment"    # обратимая запись
CLOSE = "tickets__close"            # обратимая запись без политики прав
REFUND = "payments__refund"         # необратимое
CANCEL = "orders__cancel"           # необратимое, те же аргументы, что у возврата

EFFECTS = {
    GET: SIDE_EFFECT_READ,
    COMMENT: SIDE_EFFECT_REVERSIBLE_WRITE,
    CLOSE: SIDE_EFFECT_REVERSIBLE_WRITE,
    REFUND: SIDE_EFFECT_IRREVERSIBLE,
    CANCEL: SIDE_EFFECT_IRREVERSIBLE,
}
POLICIES = (
    ToolPolicy(GET, tenant_argument="tenant_id"),
    ToolPolicy(COMMENT, allowed_roles=frozenset({"support", "admin"}), tenant_argument="tenant_id"),
    ToolPolicy(REFUND, allowed_roles=frozenset({"support_lead"}), tenant_argument="tenant_id", user_argument="requested_by"),
    ToolPolicy(CANCEL, tenant_argument="tenant_id"),
)

REFUND_ARGS = {"order_id": "ORD-1042", "amount": 1500}


class FakeClock:
    def __init__(self, now: float = START) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class FakeAuthorize:
    """Двойник authorize_call курса 5: разрешает инструмент, если он в selection. Запоминает вызовы."""

    def __init__(self) -> None:
        self.calls: list[tuple[ToolCall, ToolSelection, dict[str, Any]]] = []

    def __call__(self, call: ToolCall, selection: ToolSelection, **kwargs: Any) -> CallVerdict:
        self.calls.append((call, selection, kwargs))
        if call.name == selection.primary or call.name in selection.allowed:
            return CallVerdict(True, "ok")
        return CallVerdict(False, VERDICT_NOT_ALLOWED)


def selection(*names: str) -> ToolSelection:
    names = names or (GET, COMMENT, CLOSE, REFUND, CANCEL)
    return ToolSelection(intent="reference", primary=names[0], allowed=tuple(names), reason="marker", prompt_tokens=0)


def principal(**over: Any) -> Principal:
    base: dict[str, Any] = {"tenant_id": "acme", "user_id": "ilya", "roles": frozenset({"support", "support_lead"})}
    base.update(over)
    return Principal(**base)


def make_ctx(run_id: str = "run-1", sel: ToolSelection | None = None, **over: Any) -> CallContext:
    p = over.pop("principal", principal())
    return CallContext(principal=p, run_id=run_id, selection=sel or selection(), model="mid-domestic", **over)


def make_guard(clock: FakeClock | None = None, **over: Any) -> ToolGuard:
    clock = clock or FakeClock()
    kwargs: dict[str, Any] = {
        "effects": EFFECTS,
        "policies": POLICIES,
        "secret": SECRET,
        "clock": clock,
        "authorize": FakeAuthorize(),
    }
    kwargs.update(over)
    return ToolGuard(**kwargs)


def refund_call(**args: Any) -> ToolCall:
    return ToolCall(REFUND, {**REFUND_ARGS, **args})


# --------------------------------------------------------------------------
# Упражнение 1: канонизация, ключи, хранилище
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestCanonicalJson:
    def test_key_order_does_not_matter(self):
        assert canonical_json({"a": 1, "b": {"x": 1, "y": 2}}) == canonical_json({"b": {"y": 2, "x": 1}, "a": 1})

    def test_exact_format(self):
        assert canonical_json({"b": [1, 2.0], "a": None}) == '{"a":null,"b":[1,2]}'

    def test_integral_float_equals_int(self):
        assert canonical_json({"amount": 1500.0}) == canonical_json({"amount": 1500})

    def test_non_integral_float_kept(self):
        assert canonical_json({"amount": 1500.5}) == '{"amount":1500.5}'

    def test_bool_is_not_number(self):
        assert canonical_json({"flag": True}) == '{"flag":true}'
        assert canonical_json({"flag": True}) != canonical_json({"flag": 1})

    def test_list_order_matters(self):
        assert canonical_json([1, 2]) != canonical_json([2, 1])

    def test_nested_floats_in_lists(self):
        assert canonical_json({"items": [{"qty": 2.0}]}) == '{"items":[{"qty":2}]}'

    def test_unicode_not_escaped(self):
        assert canonical_json({"reason": "возврат"}) == '{"reason":"возврат"}'

    @pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
    def test_non_finite_rejected(self, bad: float):
        with pytest.raises(ValueError):
            canonical_json({"amount": bad})

    def test_input_not_mutated(self):
        data = {"items": [{"qty": 2.0}], "amount": 10.0}
        canonical_json(data)
        assert data == {"items": [{"qty": 2.0}], "amount": 10.0}
        assert isinstance(data["amount"], float)

    def test_unsupported_type_raises_type_error(self):
        with pytest.raises(TypeError):
            canonical_json({"s": {1, 2}})


@pytest.mark.unit
class TestKeys:
    def test_arguments_hash_shape_and_order(self):
        h = arguments_hash({"a": 1, "b": 2})
        assert re.fullmatch(r"[0-9a-f]{64}", h)
        assert h == arguments_hash({"b": 2, "a": 1})

    def test_arguments_hash_differs_by_value(self):
        assert arguments_hash({"a": 1}) != arguments_hash({"a": 2})

    def test_key_is_deterministic(self):
        k1 = idempotency_key("run-1", REFUND, REFUND_ARGS)
        k2 = idempotency_key("run-1", REFUND, dict(reversed(list(REFUND_ARGS.items()))))
        assert k1 == k2
        assert re.fullmatch(r"idem_[0-9a-f]{32}", k1)

    def test_key_ignores_int_vs_float(self):
        assert idempotency_key("r", REFUND, {"amount": 1500}) == idempotency_key("r", REFUND, {"amount": 1500.0})

    def test_key_differs_by_scope_tool_arguments(self):
        base = idempotency_key("run-1", REFUND, REFUND_ARGS)
        assert idempotency_key("run-2", REFUND, REFUND_ARGS) != base
        assert idempotency_key("run-1", CANCEL, REFUND_ARGS) != base
        assert idempotency_key("run-1", REFUND, {**REFUND_ARGS, "amount": 1501}) != base

    def test_key_scope_and_tool_not_confusable(self):
        # границы полей не должны «склеиваться»
        assert idempotency_key("ab", "c", {}) != idempotency_key("a", "bc", {})

    @pytest.mark.parametrize("scope,tool", [("", REFUND), ("run-1", "")])
    def test_key_requires_scope_and_tool(self, scope: str, tool: str):
        with pytest.raises(ValueError):
            idempotency_key(scope, tool, {})

    def test_effects_from_specs_uses_qualified_names(self):
        specs = [
            ToolSpec("create_ticket", "Создаёт тикет в Jira по обращению клиента", CreateTicketArgs,
                     side_effect=SIDE_EFFECT_REVERSIBLE_WRITE, namespace="jira"),
            ToolSpec("lookup", "Ищет заказ по номеру в CRM", CreateTicketArgs),
        ]
        assert effects_from_specs(specs) == {"jira__create_ticket": SIDE_EFFECT_REVERSIBLE_WRITE, "lookup": SIDE_EFFECT_READ}


@pytest.mark.unit
class TestInMemoryStore:
    def make(self, **over: Any) -> tuple[InMemoryIdempotencyStore, FakeClock]:
        clock = FakeClock()
        return InMemoryIdempotencyStore(clock=clock, ttl_s=100.0, pending_lease_s=10.0, **over), clock

    def test_reserve_new_then_existing(self):
        store, _ = self.make()
        rec, acquired = store.reserve("k", "fp")
        assert acquired and rec.status == RECORD_PENDING and rec.attempts == 1 and rec.fingerprint == "fp"
        rec2, acquired2 = store.reserve("k", "fp")
        assert not acquired2 and rec2.status == RECORD_PENDING

    def test_get_missing_is_none(self):
        store, _ = self.make()
        assert store.get("nope") is None

    def test_ttl_expiry(self):
        store, clock = self.make()
        store.reserve("k", "fp")
        store.complete("k", "ok")
        clock.advance(99)
        assert store.get("k") is not None
        clock.advance(1)
        assert store.get("k") is None
        _, acquired = store.reserve("k", "fp")
        assert acquired

    def test_lease_expiry_makes_outcome_unknown(self):
        store, clock = self.make()
        store.reserve("k", "fp")
        clock.advance(10)
        assert store.get("k").status == RECORD_UNKNOWN

    def test_reacquire_unknown(self):
        store, clock = self.make()
        store.reserve("k", "fp")
        clock.advance(10)
        rec, acquired = store.reserve("k", "fp")
        assert acquired and rec.status == RECORD_PENDING and rec.attempts == 2
        # новая аренда: сразу после этого запись снова pending
        assert store.get("k").status == RECORD_PENDING

    def test_pending_with_live_lease_not_acquired(self):
        store, clock = self.make()
        store.reserve("k", "fp")
        clock.advance(9)
        _, acquired = store.reserve("k", "fp")
        assert not acquired

    def test_complete_stores_result_and_refreshes_ttl(self):
        store, clock = self.make()
        store.reserve("k", "fp")
        clock.advance(5)
        rec = store.complete("k", "REFUND-1")
        assert rec.status == RECORD_DONE and rec.result == "REFUND-1"
        clock.advance(99)
        assert store.get("k").result == "REFUND-1"
        _, acquired = store.reserve("k", "fp")
        assert not acquired

    def test_complete_after_lost_lease(self):
        store, clock = self.make()
        store.reserve("k", "fp")
        clock.advance(50)
        assert store.complete("k", "late").status == RECORD_DONE

    def test_complete_keeps_first_result(self):
        store, _ = self.make()
        store.reserve("k", "fp")
        store.complete("k", "first")
        assert store.complete("k", "second").result == "first"

    def test_complete_missing_raises(self):
        store, _ = self.make()
        with pytest.raises(KeyError):
            store.complete("nope", "x")

    def test_mark_unknown_and_missing(self):
        store, _ = self.make()
        store.reserve("k", "fp")
        assert store.mark_unknown("k").status == RECORD_UNKNOWN
        with pytest.raises(KeyError):
            store.mark_unknown("nope")

    def test_mark_unknown_does_not_touch_done(self):
        store, _ = self.make()
        store.reserve("k", "fp")
        store.complete("k", "r")
        assert store.mark_unknown("k").status == RECORD_DONE

    def test_release(self):
        store, _ = self.make()
        store.reserve("k", "fp")
        assert store.release("k") is True
        assert store.get("k") is None
        assert store.release("k") is False
        store.reserve("d", "fp")
        store.complete("d", "r")
        assert store.release("d") is False
        assert store.get("d").status == RECORD_DONE

    @pytest.mark.parametrize("kwargs", [{"ttl_s": 0}, {"ttl_s": -1}, {"pending_lease_s": 0}])
    def test_bad_parameters(self, kwargs: dict[str, float]):
        with pytest.raises(ValueError):
            InMemoryIdempotencyStore(clock=FakeClock(), **kwargs)

    def test_concurrent_reserve_has_single_winner(self):
        store, _ = self.make()
        winners: list[bool] = []
        lock = threading.Lock()
        barrier = threading.Barrier(16)

        def worker() -> None:
            barrier.wait()
            _, acquired = store.reserve("k", "fp")
            with lock:
                winners.append(acquired)

        threads = [threading.Thread(target=worker) for _ in range(16)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert winners.count(True) == 1


# --------------------------------------------------------------------------
# Упражнение 2: ToolGuard (нужно выполненное упражнение 1)
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestGuardConstruction:
    def test_bad_effect_value(self):
        with pytest.raises(ValueError):
            make_guard(effects={GET: "dangerous"})

    def test_policy_for_unknown_tool(self):
        with pytest.raises(ValueError):
            make_guard(policies=[ToolPolicy("nope__tool")])

    def test_duplicate_policy(self):
        with pytest.raises(ValueError):
            make_guard(policies=[ToolPolicy(GET), ToolPolicy(GET, tenant_argument="tenant_id")])

    def test_planner_for_unknown_tool(self):
        with pytest.raises(ValueError):
            make_guard(planners={"nope__tool": lambda p, a: ActionPlan("x")})

    def test_empty_secret(self):
        with pytest.raises(ValueError):
            make_guard(secret=b"")

    @pytest.mark.parametrize("kwargs", [{"confirmation_ttl_s": 0}, {"max_calls": 0}])
    def test_bad_limits(self, kwargs: dict[str, float]):
        with pytest.raises(ValueError):
            make_guard(**kwargs)

    def test_call_context_requires_run_id(self):
        with pytest.raises(ValueError):
            CallContext(principal=principal(), run_id="", selection=selection())


@pytest.mark.unit
class TestGuardPermissions:
    def test_authorize_receives_call_context(self):
        auth = FakeAuthorize()
        sentinel = object()
        guard = make_guard(authorize=auth, registry=sentinel, max_calls=5)
        sel = selection(GET)
        guard.check(ToolCall(GET, {"order_id": "ORD-1"}), make_ctx(sel=sel, calls_made=2))
        (call, got_sel, kwargs), = auth.calls
        assert call.name == GET and got_sel is sel
        assert kwargs["user_id"] == "ilya" and kwargs["model"] == "mid-domestic"
        assert kwargs["calls_made"] == 2 and kwargs["max_calls"] == 5 and kwargs["registry"] is sentinel

    def test_course5_verdict_is_passed_through(self):
        guard = make_guard()
        d = guard.check(ToolCall(GET, {"order_id": "ORD-1"}), make_ctx(sel=selection(COMMENT)))
        assert d.status == DECISION_DENY and d.reason == VERDICT_NOT_ALLOWED and d.message

    def test_unknown_tool_fails_closed_before_authorize(self):
        auth = FakeAuthorize()
        guard = make_guard(authorize=auth)
        d = guard.check(ToolCall("crm__wipe", {}), make_ctx())
        assert d.status == DECISION_DENY and d.reason == VERDICT_UNKNOWN_TOOL
        assert auth.calls == []

    @pytest.mark.parametrize("over", [{"tenant_id": ""}, {"user_id": ""}])
    def test_identity_required(self, over: dict[str, str]):
        d = make_guard().check(ToolCall(GET, {}), make_ctx(principal=principal(**over)))
        assert d.status == DECISION_DENY and d.reason == VERDICT_IDENTITY_MISSING

    def test_blocked_tool(self):
        guard = make_guard()
        guard.block(GET)
        assert guard.is_blocked(GET)
        d = guard.check(ToolCall(GET, {}), make_ctx())
        assert d.status == DECISION_DENY and d.reason == REASON_TOOL_BLOCKED
        guard.unblock(GET)
        guard.unblock(GET)  # повторно — не ошибка
        assert not guard.is_blocked(GET)
        assert guard.check(ToolCall(GET, {}), make_ctx()).allowed

    def test_block_unknown_tool(self):
        with pytest.raises(ValueError):
            make_guard().block("nope__tool")

    def test_write_tool_without_policy_is_denied(self):
        d = make_guard().check(ToolCall(CLOSE, {"key": "SUP-1"}), make_ctx())
        assert d.status == DECISION_DENY and d.reason == REASON_NO_POLICY

    def test_role_check(self):
        guard = make_guard()
        call = ToolCall(COMMENT, {"key": "SUP-1", "text": "Передано в доставку"})
        denied = guard.check(call, make_ctx(principal=principal(roles=frozenset({"viewer"}))))
        assert denied.status == DECISION_DENY and denied.reason == REASON_ROLE_DENIED
        assert guard.check(call, make_ctx(principal=principal(roles=frozenset({"viewer", "admin"})))).allowed

    def test_tenant_mismatch(self):
        d = make_guard().check(ToolCall(GET, {"tenant_id": "rival", "order_id": "ORD-1"}), make_ctx())
        assert d.status == DECISION_DENY and d.reason == REASON_TENANT_MISMATCH

    def test_tenant_injected_without_mutating_call(self):
        original = ToolCall(GET, {"order_id": "ORD-1"})
        d = make_guard().check(original, make_ctx())
        assert d.allowed
        assert dict(d.call.arguments) == {"order_id": "ORD-1", "tenant_id": "acme"}
        assert dict(original.arguments) == {"order_id": "ORD-1"}

    def test_matching_tenant_is_accepted(self):
        d = make_guard().check(ToolCall(GET, {"tenant_id": "acme", "order_id": "ORD-1"}), make_ctx())
        assert d.allowed and d.call.arguments["tenant_id"] == "acme"

    def test_user_argument_checked_and_injected(self):
        guard = make_guard()
        d = guard.check(refund_call(requested_by="mallory"), make_ctx())
        assert d.status == DECISION_DENY and d.reason == REASON_USER_MISMATCH
        d2 = guard.check(refund_call(), make_ctx())
        assert d2.status == DECISION_NEEDS_CONFIRMATION
        assert d2.call.arguments["requested_by"] == "ilya" and d2.call.arguments["tenant_id"] == "acme"

    def test_read_has_no_key_and_is_not_deduplicated(self):
        store = InMemoryIdempotencyStore(clock=FakeClock())
        guard = make_guard(store=store)
        call = ToolCall(GET, {"order_id": "ORD-1"})
        d1, d2 = guard.check(call, make_ctx()), guard.check(call, make_ctx())
        assert d1.allowed and d2.allowed
        assert d1.idempotency_key == "" and d1.store_key == ""
        assert d1.side_effect == SIDE_EFFECT_READ
        guard.complete(d1, "result")  # у чтения — без эффекта
        guard.fail(d2, outcome_unknown=True)


@pytest.mark.unit
class TestGuardIdempotency:
    COMMENT_CALL = ToolCall(COMMENT, {"key": "SUP-1", "text": "Клиент подтвердил адрес"})

    def test_allow_carries_derived_key(self):
        d = make_guard().check(self.COMMENT_CALL, make_ctx())
        assert d.allowed and d.reason == "ok" and d.side_effect == SIDE_EFFECT_REVERSIBLE_WRITE
        assert d.idempotency_key == idempotency_key("run-1", COMMENT, d.call.arguments)
        assert d.store_key == f"acme/{d.idempotency_key}"
        assert d.args_hash == arguments_hash(d.call.arguments)
        assert not d.retry_of_unknown

    def test_repeat_while_running_is_in_progress(self):
        guard = make_guard()
        guard.check(self.COMMENT_CALL, make_ctx())
        d = guard.check(self.COMMENT_CALL, make_ctx())
        assert d.status == DECISION_IN_PROGRESS and not d.allowed and d.message

    def test_repeat_after_success_returns_stored_result(self):
        guard = make_guard()
        first = guard.check(self.COMMENT_CALL, make_ctx())
        guard.complete(first, "comment-77")
        d = guard.check(self.COMMENT_CALL, make_ctx())
        assert d.status == DECISION_DUPLICATE and d.stored_result == "comment-77"
        assert "comment-77" in d.message and not d.allowed

    def test_equivalent_arguments_deduplicate(self):
        guard = make_guard()
        first = guard.check(ToolCall(COMMENT, {"key": "SUP-1", "text": "ok", "priority": 2}), make_ctx())
        guard.complete(first, "r")
        d = guard.check(ToolCall(COMMENT, {"priority": 2.0, "text": "ok", "key": "SUP-1"}), make_ctx())
        assert d.status == DECISION_DUPLICATE

    def test_different_arguments_or_run_are_new_operations(self):
        guard = make_guard()
        first = guard.check(self.COMMENT_CALL, make_ctx())
        guard.complete(first, "r")
        other_args = guard.check(ToolCall(COMMENT, {"key": "SUP-1", "text": "Другой текст"}), make_ctx())
        other_run = guard.check(self.COMMENT_CALL, make_ctx(run_id="run-2"))
        assert other_args.allowed and other_run.allowed

    def test_ttl_expiry_allows_new_execution(self):
        clock = FakeClock()
        guard = make_guard(clock, store=InMemoryIdempotencyStore(clock=clock, ttl_s=60.0))
        first = guard.check(self.COMMENT_CALL, make_ctx())
        guard.complete(first, "r")
        clock.advance(61)
        assert guard.check(self.COMMENT_CALL, make_ctx()).allowed

    def test_explicit_key_is_used(self):
        d = make_guard().check(self.COMMENT_CALL, make_ctx(), idempotency_key="order-1042-comment")
        assert d.allowed and d.idempotency_key == "order-1042-comment"

    def test_explicit_key_reused_with_other_request_conflicts(self):
        guard = make_guard()
        guard.check(self.COMMENT_CALL, make_ctx(), idempotency_key="k1")
        d = guard.check(ToolCall(COMMENT, {"key": "SUP-2", "text": "Иначе"}), make_ctx(), idempotency_key="k1")
        assert d.status == DECISION_DENY and d.reason == REASON_KEY_CONFLICT

    def test_explicit_key_reused_for_other_tool_conflicts(self):
        guard = make_guard()
        args = {"order_id": "ORD-1"}
        guard.check(ToolCall(COMMENT, {"key": "SUP-1", "text": "x"}), make_ctx(), idempotency_key="k1")
        d = guard.check(ToolCall(GET, args), make_ctx(), idempotency_key="k1")
        assert d.allowed  # чтение ключей не использует
        d2 = guard.check(refund_call(), make_ctx(), idempotency_key="k1")
        assert d2.status == DECISION_DENY and d2.reason == REASON_KEY_CONFLICT

    def test_same_explicit_key_same_request_is_duplicate(self):
        guard = make_guard()
        first = guard.check(self.COMMENT_CALL, make_ctx(), idempotency_key="k1")
        guard.complete(first, "r1")
        d = guard.check(self.COMMENT_CALL, make_ctx(run_id="other-run"), idempotency_key="k1")
        assert d.status == DECISION_DUPLICATE and d.stored_result == "r1"

    def test_keys_are_isolated_between_tenants(self):
        guard = make_guard()
        a = guard.check(self.COMMENT_CALL, make_ctx(), idempotency_key="shared")
        guard.complete(a, "result-of-acme")
        other = principal(tenant_id="globex")
        b = guard.check(self.COMMENT_CALL, make_ctx(principal=other), idempotency_key="shared")
        assert b.allowed and b.stored_result == ""

    def test_fail_before_send_releases_key(self):
        guard = make_guard()
        first = guard.check(self.COMMENT_CALL, make_ctx())
        guard.fail(first, outcome_unknown=False)
        retry = guard.check(self.COMMENT_CALL, make_ctx())
        assert retry.allowed and not retry.retry_of_unknown

    def test_unknown_outcome_retry_keeps_same_key(self):
        guard = make_guard()
        first = guard.check(self.COMMENT_CALL, make_ctx())
        guard.fail(first, outcome_unknown=True)
        retry = guard.check(self.COMMENT_CALL, make_ctx())
        assert retry.allowed and retry.retry_of_unknown
        assert retry.idempotency_key == first.idempotency_key
        guard.complete(retry, "r")
        assert guard.check(self.COMMENT_CALL, make_ctx()).status == DECISION_DUPLICATE

    def test_lost_lease_allows_retry_with_same_key(self):
        clock = FakeClock()
        store = InMemoryIdempotencyStore(clock=clock, pending_lease_s=30.0)
        guard = make_guard(clock, store=store)
        first = guard.check(self.COMMENT_CALL, make_ctx())
        clock.advance(31)
        retry = guard.check(self.COMMENT_CALL, make_ctx())
        assert retry.allowed and retry.retry_of_unknown and retry.idempotency_key == first.idempotency_key

    def test_complete_and_fail_require_allow(self):
        guard = make_guard()
        denied = guard.check(ToolCall(CLOSE, {"key": "SUP-1"}), make_ctx())
        with pytest.raises(ValueError):
            guard.complete(denied, "r")
        with pytest.raises(ValueError):
            guard.fail(denied, outcome_unknown=False)

    def test_refund_timeout_does_not_double_pay(self):
        """История урока: таймаут платёжного сервиса и повтор вызова."""

        class Payments:
            def __init__(self) -> None:
                self.by_key: dict[str, str] = {}
                self.fail_first_response = True

            def refund(self, args: Mapping[str, Any], key: str) -> str:
                if key not in self.by_key:  # система-источник дедуплицирует по ключу
                    self.by_key[key] = f"REFUND-{len(self.by_key) + 1}"
                if self.fail_first_response:  # возврат прошёл, а ответ потерялся
                    self.fail_first_response = False
                    raise TimeoutError("payments timeout")
                return self.by_key[key]

        guard, payments = make_guard(), Payments()
        call = refund_call()
        ctx = make_ctx()
        token = guard.confirm(ctx, call)

        def attempt() -> str:
            d = guard.check(call, ctx, confirmation=token)
            assert d.allowed
            try:
                result = payments.refund(d.call.arguments, d.idempotency_key)
            except TimeoutError:
                guard.fail(d, outcome_unknown=True)
                raise
            guard.complete(d, result)
            return result

        with pytest.raises(TimeoutError):
            attempt()
        assert attempt() == "REFUND-1"
        assert len(payments.by_key) == 1
        assert guard.check(call, ctx, confirmation=token).status == DECISION_DUPLICATE


@pytest.mark.unit
class TestGuardConfirmation:
    def test_irreversible_needs_confirmation_and_does_not_reserve(self):
        store = InMemoryIdempotencyStore(clock=FakeClock())
        guard = make_guard(store=store)
        d = guard.check(refund_call(), make_ctx())
        assert d.status == DECISION_NEEDS_CONFIRMATION and d.reason == REASON_CONFIRMATION_REQUIRED
        assert not d.allowed and d.plan is not None
        assert d.idempotency_key.startswith("idem_") and d.store_key == f"acme/{d.idempotency_key}"
        assert d.side_effect == SIDE_EFFECT_IRREVERSIBLE and d.args_hash == arguments_hash(d.call.arguments)
        assert store.get(d.store_key) is None

    def test_default_plan_names_tool_and_arguments(self):
        d = make_guard().check(refund_call(), make_ctx())
        assert REFUND in d.plan.summary and "ORD-1042" in d.plan.summary
        assert d.plan.consequences and d.plan.reversible is False
        assert d.plan.summary in d.message

    def test_planner_plan_is_used_with_scoped_arguments(self):
        seen: list[tuple[Principal, Mapping[str, Any]]] = []

        def planner(p: Principal, args: Mapping[str, Any]) -> ActionPlan:
            seen.append((p, args))
            return ActionPlan(f"Вернуть {args['amount']} руб. по заказу {args['order_id']}",
                              ("Деньги уйдут на карту клиента", "Отменить возврат нельзя"))

        guard = make_guard(planners={REFUND: planner})
        d = guard.check(refund_call(), make_ctx())
        assert d.plan.summary == "Вернуть 1500 руб. по заказу ORD-1042"
        assert "Деньги уйдут на карту клиента" in d.message and "Отменить возврат нельзя" in d.message
        assert seen[0][0].user_id == "ilya" and seen[0][1]["tenant_id"] == "acme"

    def test_planner_failure_denies(self):
        def planner(p: Principal, args: Mapping[str, Any]) -> ActionPlan:
            raise RuntimeError("billing is down")

        d = make_guard(planners={REFUND: planner}).check(refund_call(), make_ctx())
        assert d.status == DECISION_DENY and d.reason == REASON_PLAN_FAILED

    def test_token_is_never_in_decision_message(self):
        guard = make_guard()
        ctx = make_ctx()
        d = guard.check(refund_call(), ctx)
        token = guard.confirm(ctx, refund_call())
        assert token and token not in d.message

    def test_confirmed_call_is_allowed_and_reserved(self):
        guard = make_guard()
        ctx = make_ctx()
        token = guard.confirm(ctx, refund_call())
        d = guard.check(refund_call(), ctx, confirmation=token)
        assert d.allowed and d.side_effect == SIDE_EFFECT_IRREVERSIBLE and d.idempotency_key.startswith("idem_")
        assert guard.check(refund_call(), ctx).status == DECISION_IN_PROGRESS

    def test_reversible_write_does_not_need_confirmation(self):
        d = make_guard().check(ToolCall(COMMENT, {"key": "SUP-1", "text": "x"}), make_ctx())
        assert d.status == DECISION_ALLOW

    def test_token_bound_to_arguments(self):
        guard = make_guard()
        ctx = make_ctx()
        token = guard.confirm(ctx, refund_call())
        d = guard.check(refund_call(amount=150000), ctx, confirmation=token)
        assert d.status == DECISION_DENY and d.reason == REASON_CONFIRMATION_INVALID

    def test_token_bound_to_arguments_even_with_explicit_key(self):
        # при явном ключе ключ от аргументов не зависит: привязку к хешу аргументов обеспечивает сам токен
        guard = make_guard()
        ctx = make_ctx()
        token = guard.confirm(ctx, refund_call(), idempotency_key="k1")
        d = guard.check(refund_call(amount=150000), ctx, confirmation=token, idempotency_key="k1")
        assert d.status == DECISION_DENY and d.reason == REASON_CONFIRMATION_INVALID

    def test_token_bound_to_tool(self):
        guard = make_guard()
        ctx = make_ctx()
        token = guard.confirm(ctx, ToolCall(CANCEL, REFUND_ARGS))
        d = guard.check(ToolCall(REFUND, REFUND_ARGS), ctx, confirmation=token)
        assert d.status == DECISION_DENY and d.reason == REASON_CONFIRMATION_INVALID

    def test_token_bound_to_user_and_tenant(self):
        guard = make_guard()
        token = guard.confirm(make_ctx(), refund_call())
        other_user = make_ctx(principal=principal(user_id="mallory"))
        other_tenant = make_ctx(principal=principal(tenant_id="globex"))
        # у чужого пользователя аргумент requested_by подставится другой: токен не подходит
        for ctx in (other_user, other_tenant):
            d = guard.check(refund_call(), ctx, confirmation=token)
            assert d.status == DECISION_DENY and d.reason == REASON_CONFIRMATION_INVALID

    def test_token_bound_to_run(self):
        guard = make_guard()
        token = guard.confirm(make_ctx(run_id="run-1"), refund_call())
        d = guard.check(refund_call(), make_ctx(run_id="run-2"), confirmation=token)
        assert d.status == DECISION_DENY and d.reason == REASON_CONFIRMATION_INVALID

    def test_token_bound_to_explicit_key(self):
        guard = make_guard()
        ctx = make_ctx()
        token = guard.confirm(ctx, refund_call(), idempotency_key="k1")
        assert guard.check(refund_call(), ctx, confirmation=token, idempotency_key="k2").reason == REASON_CONFIRMATION_INVALID
        assert guard.check(refund_call(), ctx, confirmation=token, idempotency_key="k1").allowed

    @pytest.mark.parametrize("bad", ["garbage", "123.abc", "x.y.z", "1000600." + "0" * 64])
    def test_malformed_or_forged_token(self, bad: str):
        d = make_guard().check(refund_call(), make_ctx(), confirmation=bad)
        assert d.status == DECISION_DENY and d.reason == REASON_CONFIRMATION_INVALID

    def test_tampered_signature(self):
        guard = make_guard()
        ctx = make_ctx()
        token = guard.confirm(ctx, refund_call())
        head, sig = token.split(".")
        tampered = head + "." + ("0" if sig[0] != "0" else "1") + sig[1:]
        assert guard.check(refund_call(), ctx, confirmation=tampered).reason == REASON_CONFIRMATION_INVALID

    def test_extended_expiry_is_rejected(self):
        guard = make_guard()
        ctx = make_ctx()
        head, sig = guard.confirm(ctx, refund_call()).split(".")
        stretched = f"{int(head) + 100000}.{sig}"
        assert guard.check(refund_call(), ctx, confirmation=stretched).reason == REASON_CONFIRMATION_INVALID

    def test_token_expires(self):
        clock = FakeClock()
        guard = make_guard(clock, confirmation_ttl_s=600.0)
        ctx = make_ctx()
        token = guard.confirm(ctx, refund_call())
        clock.advance(599)
        assert guard.check(refund_call(), ctx, confirmation=token).allowed is True

    def test_expired_token_is_reported_as_expired(self):
        clock = FakeClock()
        guard = make_guard(clock, confirmation_ttl_s=600.0)
        ctx = make_ctx()
        token = guard.confirm(ctx, refund_call())
        clock.advance(600)  # граница: now == expires_at уже просрочено
        d = guard.check(refund_call(), ctx, confirmation=token)
        assert d.status == DECISION_DENY and d.reason == REASON_CONFIRMATION_EXPIRED

    def test_token_cannot_be_replayed_after_execution(self):
        guard = make_guard()
        ctx = make_ctx()
        token = guard.confirm(ctx, refund_call())
        d = guard.check(refund_call(), ctx, confirmation=token)
        guard.complete(d, "REFUND-1")
        again = guard.check(refund_call(), ctx, confirmation=token)
        assert again.status == DECISION_DUPLICATE and again.stored_result == "REFUND-1"

    def test_duplicate_does_not_ask_confirmation_again(self):
        guard = make_guard()
        ctx = make_ctx()
        d = guard.check(refund_call(), ctx, confirmation=guard.confirm(ctx, refund_call()))
        guard.complete(d, "REFUND-1")
        assert guard.check(refund_call(), ctx).status == DECISION_DUPLICATE

    def test_unknown_outcome_retry_still_needs_confirmation(self):
        guard = make_guard()
        ctx = make_ctx()
        token = guard.confirm(ctx, refund_call())
        d = guard.check(refund_call(), ctx, confirmation=token)
        guard.fail(d, outcome_unknown=True)
        assert guard.check(refund_call(), ctx).status == DECISION_NEEDS_CONFIRMATION
        retry = guard.check(refund_call(), ctx, confirmation=token)
        assert retry.allowed and retry.retry_of_unknown and retry.idempotency_key == d.idempotency_key

    def test_confirm_refuses_calls_that_do_not_need_it(self):
        guard = make_guard()
        ctx = make_ctx()
        with pytest.raises(ConfirmationError):
            guard.confirm(ctx, ToolCall(GET, {"order_id": "ORD-1"}))  # чтение
        with pytest.raises(ConfirmationError):
            guard.confirm(ctx, ToolCall(COMMENT, {"key": "SUP-1", "text": "x"}))  # обратимая запись
        with pytest.raises(ConfirmationError):
            guard.confirm(make_ctx(principal=principal(roles=frozenset({"viewer"}))), refund_call())  # нет роли
        with pytest.raises(ConfirmationError):
            guard.confirm(ctx, ToolCall("crm__wipe", {}))  # неизвестный

    def test_confirm_refuses_already_executed_call(self):
        guard = make_guard()
        ctx = make_ctx()
        d = guard.check(refund_call(), ctx, confirmation=guard.confirm(ctx, refund_call()))
        guard.complete(d, "REFUND-1")
        with pytest.raises(ConfirmationError):
            guard.confirm(ctx, refund_call())

    def test_no_role_means_no_plan_leak(self):
        # проверка прав идёт раньше плана: чужой пользователь не видит даже плана действия
        called: list[int] = []

        def planner(p: Principal, args: Mapping[str, Any]) -> ActionPlan:
            called.append(1)
            return ActionPlan("секрет")

        guard = make_guard(planners={REFUND: planner})
        d = guard.check(refund_call(), make_ctx(principal=principal(roles=frozenset({"viewer"}))))
        assert d.status == DECISION_DENY and d.reason == REASON_ROLE_DENIED and called == []


# --------------------------------------------------------------------------
# Интеграция с authorize_call курса 5 (нужны выполненные задания курса 5: ToolRegistry, authorize_call)
# --------------------------------------------------------------------------


@pytest.mark.integration
class TestWithCourse5Authorize:
    def real_guard(self) -> ToolGuard:
        effects = {"ticket_stats": SIDE_EFFECT_READ, "leave_balance": SIDE_EFFECT_READ, REFUND: SIDE_EFFECT_IRREVERSIBLE}
        policies = [ToolPolicy(REFUND, allowed_roles=frozenset({"support_lead"}), tenant_argument="tenant_id")]
        return ToolGuard(effects=effects, policies=policies, secret=SECRET, clock=FakeClock())

    def ctx(self, *allowed: str) -> CallContext:
        return make_ctx(sel=selection(*allowed))

    def test_read_tool_from_selection_is_allowed(self):
        d = self.real_guard().check(ToolCall("ticket_stats", {"query": "open"}), self.ctx("ticket_stats"))
        assert d.allowed

    def test_tool_outside_selection_is_denied(self):
        d = self.real_guard().check(ToolCall("leave_balance", {}), self.ctx("ticket_stats"))
        assert d.status == DECISION_DENY and d.reason == VERDICT_NOT_ALLOWED

    def test_foreign_employee_is_denied(self):
        d = self.real_guard().check(
            ToolCall("leave_balance", {"employee_id": "someone-else"}), self.ctx("leave_balance"),
        )
        assert d.status == DECISION_DENY and d.reason == VERDICT_OWNER_MISMATCH

    def test_write_tool_needs_passport_in_course5_registry(self):
        # refund нет в реестре паспортов курса 5: authorize_call отвечает unknown_tool, пока паспорт не заведён
        d = self.real_guard().check(refund_call(), self.ctx(REFUND))
        assert d.status == DECISION_DENY and d.reason == VERDICT_UNKNOWN_TOOL
