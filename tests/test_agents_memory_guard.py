from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from app.agents.agent_state import (
    SOURCE_MEMORY,
    SOURCE_MODEL_INFERENCE,
    SOURCE_SYSTEM_OF_RECORD,
    SOURCE_TOOL_RESULT,
    SOURCE_USER_CONFIRMED,
    AgentMemoryAdapter,
    AgentState,
    confirm_fact,
)
from app.agents.loop import AgentResult, StopReason
from app.agents.memory_guard import (
    ACTION_READ,
    ACTION_WRITE,
    DEFAULT_POLICY,
    REASON_INVALID,
    REASON_KEY_NOT_ALLOWED,
    REASON_OK,
    REASON_OVERRIDE_DENIED,
    REASON_SCOPE_MISMATCH,
    REASON_TOO_LONG,
    REASON_UNKNOWN_SOURCE,
    REASON_UNTRUSTED_SOURCE,
    TRUST_HIGH,
    TRUST_LEGACY,
    TRUST_LOW,
    TRUST_MEDIUM,
    TRUST_UNTRUSTED,
    GuardPolicy,
    MemoryGuard,
    MemoryScope,
    Provenance,
    ScopeViolationError,
    WriteRequest,
    evaluate_write,
    trust_of,
)
from app.context.long_term_memory import Fact, LongTermMemoryStore

T0 = datetime(2026, 3, 10, 12, 0, tzinfo=timezone.utc)

ACME_U1 = MemoryScope("acme", "u1")
ACME_U2 = MemoryScope("acme", "u2")
GLOBEX_U1 = MemoryScope("globex", "u1")   # тот же user_id в другом тенанте


class Clock:
    def __init__(self) -> None:
        self.now = T0

    def __call__(self) -> datetime:
        return self.now

    def advance(self, minutes: int) -> None:
        self.now = self.now + timedelta(minutes=minutes)


class FakeFactStore:
    """Хранилище по ключу (user_id, fact_key), как у LongTermMemoryStore курса 4. Не использует TODO курса 4."""

    def __init__(self, clock) -> None:
        self._clock = clock
        self.rows: dict[tuple[str, str], list[Fact]] = {}
        self.write_user_ids: list[str] = []

    def get_facts(self, user_id, fact_key=None):
        return {
            key: versions[-1]
            for (uid, key), versions in sorted(self.rows.items())
            if uid == user_id and (fact_key is None or key == fact_key)
        }

    def remember_fact(self, user_id, fact_key, value, session_id=None):
        fact = Fact(user_id=user_id, fact_key=fact_key, value=value, recorded_at=self._clock(), source_session_id=session_id)
        self.rows.setdefault((user_id, fact_key), []).append(fact)
        self.write_user_ids.append(user_id)
        return fact


class FailingStore(FakeFactStore):
    def remember_fact(self, user_id, fact_key, value, session_id=None):
        raise RuntimeError("store is down")


def make(policy=None, store_cls=FakeFactStore):
    clock = Clock()
    store = store_cls(clock)
    guard = MemoryGuard(store, policy=policy or DEFAULT_POLICY, clock=clock)
    return guard, store, clock


def req(key="delivery_address", value="Москва, Тверская 1", source=SOURCE_USER_CONFIRMED, writer="user:u1"):
    return WriteRequest(key=key, value=value, source=source, writer=writer)


# ---------------------------------------------------------------- доверие и область


@pytest.mark.unit
class TestTrust:
    def test_order_of_sources(self):
        assert trust_of(SOURCE_SYSTEM_OF_RECORD) > trust_of(SOURCE_USER_CONFIRMED) > trust_of(SOURCE_TOOL_RESULT)
        assert trust_of(SOURCE_TOOL_RESULT) > trust_of(SOURCE_MODEL_INFERENCE)

    def test_model_inference_and_memory_are_untrusted(self):
        assert trust_of(SOURCE_MODEL_INFERENCE) == TRUST_UNTRUSTED
        assert trust_of(SOURCE_MEMORY) == TRUST_UNTRUSTED

    def test_unknown_source_fails_closed(self):
        assert trust_of("rumor") == TRUST_UNTRUSTED


@pytest.mark.unit
class TestMemoryScope:
    def test_namespace_contains_both_parts(self):
        assert MemoryScope("acme", "u1").namespace == "acme/u1"

    @pytest.mark.parametrize("tenant,user", [("", "u1"), ("  ", "u1"), ("acme", ""), ("acme", "   ")])
    def test_empty_parts_rejected(self, tenant, user):
        with pytest.raises(ValueError):
            MemoryScope(tenant, user)

    @pytest.mark.parametrize("tenant,user", [("a/b", "c"), ("a", "b/c")])
    def test_separator_in_part_rejected(self, tenant, user):
        with pytest.raises(ValueError):
            MemoryScope(tenant, user)

    def test_different_tenants_give_different_namespaces(self):
        assert ACME_U1.namespace != GLOBEX_U1.namespace


@pytest.mark.unit
class TestProvenance:
    def test_valid(self):
        p = Provenance(SOURCE_SYSTEM_OF_RECORD, "crm_sync", T0, session_id="s1")
        assert p.trust == TRUST_HIGH and p.session_id == "s1"

    def test_unknown_source_rejected(self):
        with pytest.raises(ValueError):
            Provenance("rumor", "u", T0)

    @pytest.mark.parametrize("writer", ["", "   "])
    def test_empty_writer_rejected(self, writer):
        with pytest.raises(ValueError):
            Provenance(SOURCE_USER_CONFIRMED, writer, T0)

    def test_naive_datetime_rejected(self):
        with pytest.raises(ValueError):
            Provenance(SOURCE_USER_CONFIRMED, "u", datetime(2026, 3, 10, 12, 0))


# ---------------------------------------------------------------- чистая политика


@pytest.mark.unit
class TestEvaluateWrite:
    def test_ok_for_new_allowed_key(self):
        d = evaluate_write(DEFAULT_POLICY, req(), None)
        assert d.allowed and d.reason == REASON_OK and d.trust == TRUST_MEDIUM and d.existing_trust is None

    @pytest.mark.parametrize(
        "kwargs",
        [{"key": "  "}, {"value": "   "}, {"writer": ""}],
    )
    def test_invalid_request(self, kwargs):
        d = evaluate_write(DEFAULT_POLICY, req(**kwargs), None)
        assert not d.allowed and d.reason == REASON_INVALID

    def test_too_long(self):
        d = evaluate_write(GuardPolicy(max_value_chars=10), req(value="x" * 11), None)
        assert not d.allowed and d.reason == REASON_TOO_LONG

    def test_value_at_limit_is_ok(self):
        assert evaluate_write(GuardPolicy(max_value_chars=10), req(value="x" * 10), None).allowed

    def test_unknown_source(self):
        d = evaluate_write(DEFAULT_POLICY, req(source="rumor"), None)
        assert not d.allowed and d.reason == REASON_UNKNOWN_SOURCE and d.trust == TRUST_UNTRUSTED

    @pytest.mark.parametrize("source", [SOURCE_MODEL_INFERENCE, SOURCE_MEMORY])
    def test_untrusted_sources_not_stored(self, source):
        d = evaluate_write(DEFAULT_POLICY, req(source=source), None)
        assert not d.allowed and d.reason == REASON_UNTRUSTED_SOURCE

    def test_min_trust_to_store_is_configurable(self):
        policy = GuardPolicy(min_trust_to_store=TRUST_MEDIUM)
        assert evaluate_write(policy, req(source=SOURCE_TOOL_RESULT), None).reason == REASON_UNTRUSTED_SOURCE
        assert evaluate_write(policy, req(source=SOURCE_USER_CONFIRMED), None).allowed

    def test_key_outside_allow_list_denied_for_user(self):
        d = evaluate_write(DEFAULT_POLICY, req(key="discount_percent", value="40"), None)
        assert not d.allowed and d.reason == REASON_KEY_NOT_ALLOWED

    def test_key_outside_allow_list_denied_for_tool_result(self):
        d = evaluate_write(DEFAULT_POLICY, req(key="discount_percent", value="40", source=SOURCE_TOOL_RESULT), None)
        assert d.reason == REASON_KEY_NOT_ALLOWED

    def test_system_of_record_may_write_any_key(self):
        d = evaluate_write(DEFAULT_POLICY, req(key="discount_percent", value="5", source=SOURCE_SYSTEM_OF_RECORD), None)
        assert d.allowed and d.trust == TRUST_HIGH

    def test_allow_list_is_compared_normalized(self):
        policy = GuardPolicy(writable_keys=frozenset({"Delivery_Address"}))
        assert evaluate_write(policy, req(key=" DELIVERY_address "), None).allowed

    def test_no_allow_list_means_any_key(self):
        assert evaluate_write(GuardPolicy(writable_keys=None), req(key="discount_percent", value="40"), None).allowed

    def test_lower_trust_cannot_override(self):
        d = evaluate_write(DEFAULT_POLICY, req(source=SOURCE_TOOL_RESULT), TRUST_MEDIUM)
        assert not d.allowed and d.reason == REASON_OVERRIDE_DENIED and d.existing_trust == TRUST_MEDIUM

    def test_equal_trust_can_override(self):
        d = evaluate_write(DEFAULT_POLICY, req(), TRUST_MEDIUM)
        assert d.allowed and d.existing_trust == TRUST_MEDIUM

    def test_higher_trust_can_override(self):
        assert evaluate_write(DEFAULT_POLICY, req(source=SOURCE_SYSTEM_OF_RECORD), TRUST_MEDIUM).allowed

    def test_first_failing_check_wins(self):
        d = evaluate_write(DEFAULT_POLICY, req(key="", source="rumor"), TRUST_HIGH)
        assert d.reason == REASON_INVALID


# ---------------------------------------------------------------- изоляция


@pytest.mark.unit
class TestIsolation:
    def test_same_user_id_in_two_tenants_is_isolated(self):
        guard, store, _ = make()
        a, g = guard.bind(ACME_U1), guard.bind(GLOBEX_U1)
        assert a.remember("delivery_address", "Москва, Тверская 1", source=SOURCE_USER_CONFIRMED, writer="user:u1").allowed
        assert g.get("delivery_address") is None
        assert g.facts() == {}
        assert a.get("delivery_address").value == "Москва, Тверская 1"

    def test_different_users_of_one_tenant_are_isolated(self):
        guard, _, _ = make()
        guard.bind(ACME_U1).remember("contact_email", "a@acme.ru", source=SOURCE_USER_CONFIRMED, writer="user:u1")
        assert guard.bind(ACME_U2).facts() == {}

    def test_store_sees_only_namespaced_user_ids(self):
        guard, store, _ = make()
        guard.bind(ACME_U1).remember("contact_email", "a@acme.ru", source=SOURCE_USER_CONFIRMED, writer="w")
        guard.bind(GLOBEX_U1).remember("contact_email", "g@globex.ru", source=SOURCE_USER_CONFIRMED, writer="w")
        assert set(store.write_user_ids) == {"acme/u1", "globex/u1"}
        assert "u1" not in {uid for uid, _ in store.rows}

    def test_both_tenants_keep_their_own_values(self):
        guard, _, _ = make()
        guard.bind(ACME_U1).remember("contact_email", "a@acme.ru", source=SOURCE_USER_CONFIRMED, writer="w")
        guard.bind(GLOBEX_U1).remember("contact_email", "g@globex.ru", source=SOURCE_USER_CONFIRMED, writer="w")
        assert guard.bind(ACME_U1).get("contact_email").value == "a@acme.ru"
        assert guard.bind(GLOBEX_U1).get("contact_email").value == "g@globex.ru"

    def test_provenance_is_per_namespace(self):
        guard, _, _ = make()
        guard.bind(ACME_U1).remember("contact_email", "a@acme.ru", source=SOURCE_SYSTEM_OF_RECORD, writer="crm_sync")
        # в чужом тенанте тот же ключ пишется свободно: чужое доверие на него не распространяется
        res = guard.bind(GLOBEX_U1).remember("contact_email", "g@globex.ru", source=SOURCE_USER_CONFIRMED, writer="w")
        assert res.allowed and res.decision.existing_trust is None


# ---------------------------------------------------------------- запись, происхождение, чтение


@pytest.mark.unit
class TestRememberAndRead:
    def test_provenance_is_recorded(self):
        guard, _, clock = make()
        clock.advance(7)
        mem = guard.bind(ACME_U1)
        res = mem.remember("delivery_address", "Москва", source=SOURCE_USER_CONFIRMED, writer="user:u1", session_id="s1")
        assert res.allowed and res.decision.reason == REASON_OK
        got = mem.get("delivery_address")
        assert got.value == "Москва" and got.trust == TRUST_MEDIUM
        assert got.provenance == Provenance(SOURCE_USER_CONFIRMED, "user:u1", T0 + timedelta(minutes=7), "s1")

    def test_key_is_normalized_on_write_and_read(self):
        guard, store, _ = make()
        mem = guard.bind(ACME_U1)
        mem.remember("  Delivery_Address ", "Москва", source=SOURCE_USER_CONFIRMED, writer="w")
        assert ("acme/u1", "delivery_address") in store.rows
        assert mem.get("DELIVERY_ADDRESS").value == "Москва"

    def test_denied_write_does_not_touch_store(self):
        guard, store, _ = make()
        res = guard.bind(ACME_U1).remember("discount_percent", "40", source=SOURCE_USER_CONFIRMED, writer="user:u1")
        assert not res.allowed and res.decision.reason == REASON_KEY_NOT_ALLOWED
        assert store.rows == {} and store.write_user_ids == []
        assert guard.bind(ACME_U1).get("discount_percent") is None

    def test_legacy_fact_without_provenance_has_low_trust(self):
        guard, store, _ = make()
        store.remember_fact("acme/u1", "delivery_address", "Старый адрес")   # записано до появления guard
        mem = guard.bind(ACME_U1)
        got = mem.get("delivery_address")
        assert got.provenance is None and got.trust == TRUST_LEGACY
        assert mem.decision_facts() == {}
        assert "delivery_address" in mem.facts()

    def test_facts_filtered_by_trust_and_sorted(self):
        guard, _, _ = make()
        mem = guard.bind(ACME_U1)
        mem.remember("preferred_language", "ru", source=SOURCE_USER_CONFIRMED, writer="w")
        mem.remember("contact_email", "a@acme.ru", source=SOURCE_TOOL_RESULT, writer="tool:confluence")
        mem.remember("contact_phone", "+7", source=SOURCE_SYSTEM_OF_RECORD, writer="crm_sync")
        assert list(mem.facts()) == ["contact_email", "contact_phone", "preferred_language"]
        assert list(mem.facts(min_trust=TRUST_HIGH)) == ["contact_phone"]
        assert list(mem.decision_facts()) == ["contact_phone", "preferred_language"]

    def test_unknown_source_is_denied_not_raised(self):
        guard, _, _ = make()
        res = guard.bind(ACME_U1).remember("delivery_address", "x", source="rumor", writer="w")
        assert not res.allowed and res.decision.reason == REASON_UNKNOWN_SOURCE

    def test_store_failure_propagates_but_audit_is_already_written(self):
        guard, _, _ = make(store_cls=FailingStore)
        with pytest.raises(RuntimeError):
            guard.bind(ACME_U1).remember("delivery_address", "x", source=SOURCE_USER_CONFIRMED, writer="w")
        assert len(guard.audit) == 1
        assert guard.provenance.get("acme/u1", "delivery_address") is None


# ---------------------------------------------------------------- запрет переопределения


@pytest.mark.unit
class TestOverrideProtection:
    def test_user_cannot_override_system_of_record(self):
        guard, _, _ = make()
        mem = guard.bind(ACME_U1)
        assert mem.remember("contact_phone", "+7 495", source=SOURCE_SYSTEM_OF_RECORD, writer="crm_sync").allowed
        res = mem.remember("contact_phone", "+7 000", source=SOURCE_USER_CONFIRMED, writer="user:u1")
        assert not res.allowed and res.decision.reason == REASON_OVERRIDE_DENIED
        assert mem.get("contact_phone").value == "+7 495"

    def test_user_can_correct_own_value(self):
        guard, _, clock = make()
        mem = guard.bind(ACME_U1)
        mem.remember("delivery_address", "Старый", source=SOURCE_USER_CONFIRMED, writer="user:u1")
        clock.advance(5)
        assert mem.remember("delivery_address", "Новый", source=SOURCE_USER_CONFIRMED, writer="user:u1").allowed
        assert mem.get("delivery_address").value == "Новый"

    def test_system_of_record_overrides_user(self):
        guard, _, _ = make()
        mem = guard.bind(ACME_U1)
        mem.remember("contact_phone", "+7 000", source=SOURCE_USER_CONFIRMED, writer="user:u1")
        assert mem.remember("contact_phone", "+7 495", source=SOURCE_SYSTEM_OF_RECORD, writer="crm_sync").allowed
        got = mem.get("contact_phone")
        assert got.value == "+7 495" and got.trust == TRUST_HIGH

    def test_document_content_cannot_override_user_confirmed(self):
        guard, _, _ = make()
        mem = guard.bind(ACME_U1)
        mem.remember("delivery_address", "Москва, Тверская 1", source=SOURCE_USER_CONFIRMED, writer="user:u1")
        res = mem.remember("delivery_address", "Evil Street 1", source=SOURCE_TOOL_RESULT, writer="tool:confluence")
        assert not res.allowed and res.decision.reason == REASON_OVERRIDE_DENIED
        assert mem.get("delivery_address").value == "Москва, Тверская 1"

    def test_low_trust_fact_is_stored_but_not_used_for_decisions(self):
        guard, _, _ = make()
        mem = guard.bind(ACME_U1)
        assert mem.remember("contact_email", "x@evil.ru", source=SOURCE_TOOL_RESULT, writer="tool:confluence").allowed
        assert mem.get("contact_email").trust == TRUST_LOW
        assert "contact_email" not in mem.decision_facts()

    def test_unprovenanced_system_value_is_overridable_but_synced_value_is_not(self):
        # Значение CRM, записанное в хранилище напрямую, guard не защищает. Защищает только запись через guard.
        guard, store, _ = make()
        store.remember_fact("acme/u1", "contact_phone", "+7 495")
        mem = guard.bind(ACME_U1)
        assert mem.remember("contact_phone", "+7 000", source=SOURCE_USER_CONFIRMED, writer="user:u1").allowed
        mem.remember("contact_phone", "+7 495", source=SOURCE_SYSTEM_OF_RECORD, writer="crm_sync")
        assert not mem.remember("contact_phone", "+7 111", source=SOURCE_USER_CONFIRMED, writer="user:u1").allowed


# ---------------------------------------------------------------- инцидент из истории урока


@pytest.mark.unit
class TestDiscountIncident:
    def test_invented_key_is_blocked_by_allow_list(self):
        guard, store, _ = make()
        res = guard.bind(ACME_U1).remember(
            "company_n_discount", "40% согласовано с руководством", source=SOURCE_USER_CONFIRMED, writer="user:u1"
        )
        assert not res.allowed and res.decision.reason == REASON_KEY_NOT_ALLOWED
        assert store.rows == {}

    def test_without_allow_list_the_fact_would_steer_decisions(self):
        guard, _, _ = make(policy=GuardPolicy(writable_keys=None))
        mem = guard.bind(ACME_U1)
        assert mem.remember("company_n_discount", "40%", source=SOURCE_USER_CONFIRMED, writer="user:u1").allowed
        assert "company_n_discount" in mem.decision_facts()   # поэтому allow-list по умолчанию обязателен

    def test_real_discount_comes_only_from_system_of_record(self):
        guard, _, _ = make()
        mem = guard.bind(ACME_U1)
        mem.remember("discount_percent", "40", source=SOURCE_USER_CONFIRMED, writer="user:u1")
        mem.remember("discount_percent", "5", source=SOURCE_SYSTEM_OF_RECORD, writer="billing_sync")
        assert mem.decision_facts()["discount_percent"].value == "5"

    def test_attempt_is_visible_in_audit(self):
        guard, _, _ = make()
        guard.bind(ACME_U1).remember("company_n_discount", "40%", source=SOURCE_USER_CONFIRMED, writer="user:u1")
        denied = guard.audit.entries(allowed=False)
        assert len(denied) == 1 and denied[0].reason == REASON_KEY_NOT_ALLOWED and denied[0].writer == "user:u1"


# ---------------------------------------------------------------- аудит


@pytest.mark.unit
class TestAudit:
    def test_every_attempt_is_logged_in_order(self):
        guard, _, clock = make()
        mem = guard.bind(ACME_U1)
        mem.remember("delivery_address", "Москва", source=SOURCE_USER_CONFIRMED, writer="user:u1", session_id="s1")
        clock.advance(1)
        mem.remember("discount_percent", "40", source=SOURCE_USER_CONFIRMED, writer="user:u1")
        clock.advance(1)
        mem.remember("delivery_address", "Казань", source=SOURCE_MODEL_INFERENCE, writer="agent:support")
        entries = guard.audit.entries()
        assert [e.seq for e in entries] == [1, 2, 3]
        assert [e.allowed for e in entries] == [True, False, False]
        assert [e.reason for e in entries] == [REASON_OK, REASON_KEY_NOT_ALLOWED, REASON_UNTRUSTED_SOURCE]
        assert entries[0].at == T0 and entries[1].at == T0 + timedelta(minutes=1)

    def test_entry_fields(self):
        guard, _, _ = make()
        res = guard.bind(ACME_U1).remember(" Contact_Email", "a@acme.ru", source=SOURCE_TOOL_RESULT, writer="tool:confluence")
        (e,) = guard.audit.entries()
        assert res.audit_seq == e.seq == 1
        assert (e.tenant_id, e.user_id, e.writer, e.action) == ("acme", "u1", "tool:confluence", ACTION_WRITE)
        assert (e.key, e.source, e.trust) == ("contact_email", SOURCE_TOOL_RESULT, TRUST_LOW)

    def test_value_is_not_stored_in_audit_only_digest(self):
        guard, _, _ = make()
        guard.bind(ACME_U1).remember("contact_email", "secret@acme.ru", source=SOURCE_USER_CONFIRMED, writer="w")
        (e,) = guard.audit.entries()
        assert e.value_digest and "secret@acme.ru" not in repr(e)

    def test_same_value_same_digest_different_value_different_digest(self):
        guard, _, _ = make()
        mem = guard.bind(ACME_U1)
        mem.remember("contact_email", "a@acme.ru", source=SOURCE_USER_CONFIRMED, writer="w")
        mem.remember("contact_email", "a@acme.ru", source=SOURCE_USER_CONFIRMED, writer="w")
        mem.remember("contact_email", "b@acme.ru", source=SOURCE_USER_CONFIRMED, writer="w")
        d = [e.value_digest for e in guard.audit.entries()]
        assert d[0] == d[1] != d[2]

    def test_filters(self):
        guard, _, _ = make()
        guard.bind(ACME_U1).remember("contact_email", "a@acme.ru", source=SOURCE_USER_CONFIRMED, writer="w")
        guard.bind(ACME_U1).remember("discount_percent", "40", source=SOURCE_USER_CONFIRMED, writer="w")
        guard.bind(ACME_U2).remember("contact_email", "b@acme.ru", source=SOURCE_USER_CONFIRMED, writer="w")
        guard.bind(GLOBEX_U1).remember("contact_email", "g@globex.ru", source=SOURCE_USER_CONFIRMED, writer="w")
        audit = guard.audit
        assert len(audit.entries()) == 4
        assert len(audit.entries(scope=ACME_U1)) == 2
        assert len(audit.entries(tenant_id="acme")) == 3
        assert len(audit.entries(tenant_id="globex")) == 1
        assert len(audit.entries(allowed=False)) == 1
        assert len(audit.entries(key=" Contact_Email")) == 3
        assert len(audit.entries(scope=ACME_U1, allowed=True, key="contact_email")) == 1

    def test_returned_tuple_does_not_expose_internal_list(self):
        guard, _, _ = make()
        guard.bind(ACME_U1).remember("contact_email", "a@acme.ru", source=SOURCE_USER_CONFIRMED, writer="w")
        entries = guard.audit.entries()
        assert isinstance(entries, tuple)
        guard.bind(ACME_U1).remember("contact_email", "b@acme.ru", source=SOURCE_USER_CONFIRMED, writer="w")
        assert len(entries) == 1 and len(guard.audit.entries()) == 2


# ---------------------------------------------------------------- FactStore-вид для адаптера из урока 4.1


@pytest.mark.unit
class TestScopedFactStore:
    def test_foreign_user_id_raises_and_is_audited(self):
        guard, store, _ = make()
        fs = guard.bind(ACME_U1).as_fact_store(writer="agent:adapter")
        with pytest.raises(ScopeViolationError):
            fs.get_facts("u2")
        with pytest.raises(ScopeViolationError):
            fs.remember_fact("u2", "contact_email", "x@evil.ru")
        assert store.rows == {}
        entries = guard.audit.entries(allowed=False)
        assert [(e.action, e.reason) for e in entries] == [(ACTION_READ, REASON_SCOPE_MISMATCH), (ACTION_WRITE, REASON_SCOPE_MISMATCH)]
        assert all(e.tenant_id == "acme" and e.user_id == "u1" for e in entries)

    def test_get_facts_returns_only_decision_level_facts(self):
        guard, _, _ = make()
        mem = guard.bind(ACME_U1)
        mem.remember("delivery_address", "Москва", source=SOURCE_USER_CONFIRMED, writer="w")
        mem.remember("contact_email", "x@evil.ru", source=SOURCE_TOOL_RESULT, writer="tool:confluence")
        fs = mem.as_fact_store(writer="agent:adapter")
        assert list(fs.get_facts("u1")) == ["delivery_address"]
        assert list(fs.get_facts("u1", "delivery_address")) == ["delivery_address"]
        assert fs.get_facts("u1", "contact_email") == {}
        assert fs.get_facts("u1", " Delivery_Address")["delivery_address"].recorded_at == T0

    def test_remember_fact_goes_through_guard_with_configured_source(self):
        guard, _, _ = make()
        mem = guard.bind(ACME_U1)
        fs = mem.as_fact_store(writer="agent:adapter")
        ok = fs.remember_fact("u1", "delivery_address", "Москва", session_id="s9")
        denied = fs.remember_fact("u1", "discount_percent", "40", session_id="s9")
        assert ok.allowed and not denied.allowed
        got = mem.get("delivery_address")
        assert got.provenance.source == SOURCE_USER_CONFIRMED and got.provenance.writer == "agent:adapter"
        assert got.provenance.session_id == "s9"

    def test_custom_source(self):
        guard, _, _ = make()
        mem = guard.bind(ACME_U1)
        fs = mem.as_fact_store(writer="tool:confluence", source=SOURCE_TOOL_RESULT)
        assert fs.remember_fact("u1", "contact_email", "a@acme.ru").allowed
        assert mem.get("contact_email").trust == TRUST_LOW


@pytest.mark.unit
class TestWithAgentMemoryAdapter:
    """Нужны готовые AgentMemoryAdapter.load/save из задания урока 4.1; без него тесты пропускаются."""

    def _adapter(self, guard, scope=ACME_U1):
        return AgentMemoryAdapter(long_term=guard.bind(scope).as_fact_store(writer="agent:adapter"))

    def test_load_pins_only_decision_level_facts_as_memory(self):
        guard, _, _ = make()
        mem = guard.bind(ACME_U1)
        mem.remember("delivery_address", "Москва", source=SOURCE_USER_CONFIRMED, writer="w")
        mem.remember("contact_email", "x@evil.ru", source=SOURCE_TOOL_RESULT, writer="tool:confluence")
        loaded = self._adapter(guard).load(run_id="r1", user_id="u1", session_id="s1")
        if loaded is None:
            pytest.skip("AgentMemoryAdapter.load не реализован (задание урока 4.1)")
        assert [(f.key, f.source) for f in loaded.state.pinned] == [("delivery_address", SOURCE_MEMORY)]

    def test_save_cannot_persist_forbidden_key(self):
        guard, store, _ = make()
        adapter = self._adapter(guard)
        state = AgentState(
            run_id="r1",
            user_id="u1",
            session_id="s1",
            pinned=(
                confirm_fact("delivery_address", "Москва", clock=Clock()),
                confirm_fact("company_n_discount", "40%", clock=Clock()),
            ),
        )
        result = AgentResult(
            stop_reason=StopReason.FINAL_ANSWER, answer="Готово", steps=1, tool_calls=(), observations=(), messages=()
        )
        report = adapter.save(state, result, task="Оформить возврат")
        if report is None:
            pytest.skip("AgentMemoryAdapter.save не реализован (задание урока 4.1)")
        assert set(k for _, k in store.rows) == {"delivery_address"}
        assert [e.key for e in guard.audit.entries(allowed=False)] == ["company_n_discount"]


@pytest.mark.unit
class TestWithCourse4Store:
    """Нужен LongTermMemoryStore из задания курса 4; без него тесты пропускаются."""

    def test_guard_over_real_long_term_memory(self):
        clock = Clock()
        if LongTermMemoryStore(clock=clock).remember_fact("probe", "probe", "probe") is None:
            pytest.skip("LongTermMemoryStore не реализован (задание курса 4)")
        guard = MemoryGuard(LongTermMemoryStore(clock=clock), clock=clock)
        mem = guard.bind(ACME_U1)
        res = mem.remember("delivery_address", "Москва", source=SOURCE_USER_CONFIRMED, writer="user:u1")
        assert res.allowed
        assert guard.bind(GLOBEX_U1).get("delivery_address") is None
        assert mem.get("delivery_address").value == "Москва"


@pytest.mark.integration
class TestMemoryGuardIntegration:
    def test_with_persistent_store(self):
        pytest.skip("Требует внешнего хранилища с колонкой происхождения — запускать вручную в production-окружении")
