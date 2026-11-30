from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import get_args

import pytest
from pydantic import ValidationError

from app.agents.agent_state import PERSISTABLE_SOURCES, SOURCES
from app.agents.loop import AgentResult, ModelTurn, StopReason, run_agent
from app.agents.memory_tools import (
    DEFAULT_MAX_RECORDS,
    DEFAULT_TTL_DAYS,
    FACT_ACCOUNT,
    FACT_CONTACT_RULE,
    FACT_NOTE,
    FACT_PREFERENCE,
    FACT_TYPES,
    FORGET_SPEC,
    MAX_RECALL_LIMIT,
    RECALL_SPEC,
    REMEMBER_SPEC,
    REASON_CONFIDENCE,
    REASON_NO_SIGNAL,
    REASON_QUOTA,
    REASON_SOURCE,
    REASON_TOO_SHORT,
    REASON_TRANSIENT,
    REASON_VOLATILE,
    STATUS_DUPLICATE,
    STATUS_REJECTED,
    STATUS_STORED,
    STATUS_UPDATED,
    AgentMemoryStore,
    ForgetArgs,
    MemoryPolicy,
    MemoryRecord,
    RecallArgs,
    assess_worthiness,
    build_memory_tools,
    forget_tool,
    normalize_value,
    recall_tool,
    register_memory_tools,
    remember_tool,
)
from app.agents.tool_registry import (
    SIDE_EFFECT_READ,
    SIDE_EFFECT_REVERSIBLE_WRITE,
    AgentToolRegistry,
    ToolArgumentsError,
)
from app.context.long_term_memory import DURABLE_FACT_KEYWORDS, TRANSIENT_ACKNOWLEDGEMENT_PHRASES, Fact
from app.routing.tool_guard import ToolCall

T0 = datetime(2026, 3, 10, 12, 0, tzinfo=timezone.utc)


class Clock:
    def __init__(self, now: datetime = T0) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **kwargs) -> None:
        self.now += timedelta(**kwargs)


def record(
    key="delivery_address",
    value="Москва, Тверская 1",
    *,
    fact_type=FACT_ACCOUNT,
    source="user_confirmed",
    confidence=0.95,
    ttl_days=None,
) -> MemoryRecord:
    return MemoryRecord(
        fact_type=fact_type, key=key, value=value, source=source, confidence=confidence, ttl_days=ttl_days
    )


def make_store(clock=None, **policy_kwargs) -> tuple[AgentMemoryStore, Clock]:
    clock = clock or Clock()
    return AgentMemoryStore(MemoryPolicy(**policy_kwargs), clock=clock), clock


# ---------------------------------------------------------------- контракт записи (готовая часть)


@pytest.mark.unit
class TestContract:
    def test_valid_record(self):
        r = record()
        assert r.key == "delivery_address" and r.ttl_days is None

    def test_contract_literals_match_module_constants(self):
        fact_type_literal = get_args(MemoryRecord.model_fields["fact_type"].annotation)
        source_literal = get_args(MemoryRecord.model_fields["source"].annotation)
        assert set(fact_type_literal) == set(FACT_TYPES)
        assert set(source_literal) == set(SOURCES)

    @pytest.mark.parametrize("key", ["Delivery Address", "delivery-address", "1abc", "a", "адрес", "x" * 41])
    def test_bad_key_rejected(self, key):
        with pytest.raises(ValidationError):
            record(key=key)

    def test_unknown_fact_type_rejected(self):
        with pytest.raises(ValidationError):
            MemoryRecord(fact_type="gossip", key="k_x", value="vv", source="user_confirmed", confidence=0.9)

    def test_extra_field_rejected(self):
        with pytest.raises(ValidationError):
            MemoryRecord(
                fact_type="note", key="k_x", value="vv", source="user_confirmed", confidence=0.9, user_id="other"
            )

    @pytest.mark.parametrize("confidence", [-0.1, 1.5])
    def test_confidence_range(self, confidence):
        with pytest.raises(ValidationError):
            record(confidence=confidence)

    @pytest.mark.parametrize("ttl", [0, -3, 731])
    def test_ttl_range(self, ttl):
        with pytest.raises(ValidationError):
            record(ttl_days=ttl)

    def test_blank_value_rejected_and_stripped(self):
        with pytest.raises(ValidationError):
            record(value="   ")
        assert record(value="  Москва  ").value == "Москва"

    def test_user_id_is_not_a_model_argument(self):
        for model in (MemoryRecord, RecallArgs, ForgetArgs):
            assert "user_id" not in model.model_fields

    def test_every_field_is_documented_for_the_model(self):
        for model in (MemoryRecord, RecallArgs, ForgetArgs):
            for name, info in model.model_fields.items():
                assert info.description, f"{model.__name__}.{name} без description"


# ---------------------------------------------------------------- политика «достойно ли памяти»


@pytest.mark.unit
class TestNormalize:
    def test_case_spaces_and_edge_punctuation(self):
        assert normalize_value("  Спасибо!  ") == "спасибо"
        assert normalize_value("Москва,   Тверская\n1.") == "москва, тверская 1"

    def test_inner_punctuation_is_kept(self):
        assert normalize_value("Москва, Тверская 1") == "москва, тверская 1"


@pytest.mark.unit
class TestWorthiness:
    def test_good_record_is_worthy(self):
        v = assess_worthiness(record())
        assert v.worthy is True and v.reason == ""

    def test_model_inference_is_not_persisted(self):
        v = assess_worthiness(record(source="model_inference"))
        assert (v.worthy, v.reason) == (False, REASON_SOURCE)

    def test_default_allowed_sources_follow_lesson_4_1(self):
        assert MemoryPolicy().allowed_sources == PERSISTABLE_SOURCES

    def test_custom_policy_can_allow_other_source(self):
        policy = MemoryPolicy(allowed_sources=("user_confirmed", "system_of_record"))
        assert assess_worthiness(record(source="system_of_record"), policy).worthy is True

    def test_low_confidence(self):
        v = assess_worthiness(record(confidence=0.3))
        assert (v.worthy, v.reason) == (False, REASON_CONFIDENCE)

    def test_confidence_threshold_is_inclusive(self):
        assert assess_worthiness(record(confidence=0.6)).worthy is True

    @pytest.mark.parametrize("key", ["today", "weekday", "order_status", "current_date"])
    def test_volatile_keys(self, key):
        v = assess_worthiness(record(key=key, value="вторник"))
        assert (v.worthy, v.reason) == (False, REASON_VOLATILE)

    @pytest.mark.parametrize("value", ["спасибо", "Спасибо!", "  ОК.  ", "Хорошо"])
    def test_transient_acknowledgements(self, value):
        v = assess_worthiness(record(key="small_talk", value=value, fact_type=FACT_PREFERENCE))
        assert (v.worthy, v.reason) == (False, REASON_TRANSIENT)

    def test_transient_is_exact_match_not_substring(self):
        v = assess_worthiness(record(key="channel", value="Хорошо, пишите в Telegram", fact_type=FACT_PREFERENCE))
        assert v.worthy is True

    def test_all_course4_phrases_are_used(self):
        for phrase in TRANSIENT_ACKNOWLEDGEMENT_PHRASES:
            assert assess_worthiness(record(key="small_talk", value=phrase)).reason == REASON_TRANSIENT

    def test_too_short(self):
        v = assess_worthiness(record(key="lang", value="я", fact_type=FACT_PREFERENCE))
        assert (v.worthy, v.reason) == (False, REASON_TOO_SHORT)

    def test_short_but_meaningful_value_is_fine(self):
        assert assess_worthiness(record(key="lang", value="ru", fact_type=FACT_PREFERENCE)).worthy is True

    def test_note_without_durable_signal(self):
        v = assess_worthiness(record(key="remark", value="клиент был вежлив", fact_type=FACT_NOTE))
        assert (v.worthy, v.reason) == (False, REASON_NO_SIGNAL)

    @pytest.mark.parametrize("keyword", DURABLE_FACT_KEYWORDS)
    def test_note_with_each_course4_keyword_passes(self, keyword):
        v = assess_worthiness(record(key="remark", value=f"Важно: {keyword} учитывать", fact_type=FACT_NOTE))
        assert v.worthy is True

    def test_signal_is_required_only_for_notes(self):
        v = assess_worthiness(record(key="remark", value="клиент был вежлив", fact_type=FACT_PREFERENCE))
        assert v.worthy is True

    def test_rule_order_source_before_confidence_before_volatile(self):
        both = record(source="model_inference", confidence=0.1)
        assert assess_worthiness(both).reason == REASON_SOURCE
        low_and_volatile = record(key="today", value="вторник", confidence=0.1)
        assert assess_worthiness(low_and_volatile).reason == REASON_CONFIDENCE
        volatile_and_transient = record(key="today", value="спасибо")
        assert assess_worthiness(volatile_and_transient).reason == REASON_VOLATILE


# ---------------------------------------------------------------- запись: дедупликация, TTL, квота


@pytest.mark.unit
class TestStoreWrite:
    def test_new_key_is_stored(self):
        store, _ = make_store()
        res = store.write("u1", record(), session_id="s1")
        assert (res.status, res.key, res.version) == (STATUS_STORED, "delivery_address", 1)
        assert store.count("u1") == 1

    def test_empty_user_id_is_error(self):
        store, _ = make_store()
        with pytest.raises(ValueError):
            store.write("  ", record())

    def test_rejected_record_changes_nothing_and_explains(self):
        store, _ = make_store()
        res = store.write("u1", record(key="small_talk", value="спасибо"))
        assert res.status == STATUS_REJECTED and res.reason == REASON_TRANSIENT
        assert res.message
        assert store.count("u1") == 0

    def test_same_value_is_duplicate(self):
        store, _ = make_store()
        store.write("u1", record(value="Москва, Тверская 1"))
        res = store.write("u1", record(value="  москва,  тверская 1. "))
        assert (res.status, res.version) == (STATUS_DUPLICATE, 1)
        assert store.count("u1") == 1
        # текст исходной записи не заменён «эквивалентным»
        assert store.search("u1", "address")[0].record.value == "Москва, Тверская 1"

    def test_duplicate_extends_expiry_but_never_shortens_it(self):
        store, clock = make_store()
        store.write("u1", record(ttl_days=10))
        first = store.search("u1", "address")[0].expires_at
        clock.advance(days=5)
        store.write("u1", record(ttl_days=10))
        assert store.search("u1", "address")[0].expires_at == first + timedelta(days=5)
        store.write("u1", record(ttl_days=1))
        assert store.search("u1", "address")[0].expires_at == first + timedelta(days=5)

    def test_new_value_updates_and_bumps_version(self):
        store, clock = make_store()
        store.write("u1", record(value="Москва, Тверская 1"), session_id="s1")
        clock.advance(hours=1)
        res = store.write("u1", record(value="Казань, Баумана 5"), session_id="s2")
        assert (res.status, res.version, res.previous_value) == (STATUS_UPDATED, 2, "Москва, Тверская 1")
        assert store.count("u1") == 1
        entry = store.search("u1", "address")[0]
        assert entry.record.value == "Казань, Баумана 5"
        assert entry.recorded_at == clock.now and entry.session_id == "s2" and entry.version == 2

    def test_ttl_from_record(self):
        store, clock = make_store()
        store.write("u1", record(ttl_days=3))
        assert store.search("u1", "address")[0].expires_at == T0 + timedelta(days=3)

    @pytest.mark.parametrize("fact_type", FACT_TYPES)
    def test_default_ttl_by_type(self, fact_type):
        store, _ = make_store()
        value = "не звони по вечерам" if fact_type == FACT_NOTE else "значение"
        store.write("u1", record(key="some_key", value=value, fact_type=fact_type))
        assert store.search("u1", "some")[0].expires_at == T0 + timedelta(days=DEFAULT_TTL_DAYS[fact_type])

    def test_expired_entry_disappears(self):
        store, clock = make_store()
        store.write("u1", record(ttl_days=2))
        clock.advance(days=1, hours=23)
        assert store.count("u1") == 1
        clock.advance(hours=1)                      # ровно expires_at: уже просрочено
        assert store.count("u1") == 0
        assert store.search("u1", "address") == []

    def test_write_after_expiry_starts_a_new_record(self):
        store, clock = make_store()
        store.write("u1", record(value="Москва, Тверская 1", ttl_days=1))
        clock.advance(days=2)
        res = store.write("u1", record(value="Москва, Тверская 1"))
        assert (res.status, res.version) == (STATUS_STORED, 1)

    def test_quota_blocks_new_keys_not_updates(self):
        store, _ = make_store(max_records_per_user=2)
        assert store.write("u1", record(key="k_one", value="aa")).status == STATUS_STORED
        assert store.write("u1", record(key="k_two", value="bb")).status == STATUS_STORED
        res = store.write("u1", record(key="k_three", value="cc"))
        assert (res.status, res.reason) == (STATUS_REJECTED, REASON_QUOTA)
        assert store.count("u1") == 2
        assert store.write("u1", record(key="k_one", value="aa2")).status == STATUS_UPDATED
        assert store.write("u1", record(key="k_two", value="bb")).status == STATUS_DUPLICATE

    def test_forget_and_expiry_free_quota(self):
        store, clock = make_store(max_records_per_user=2)
        store.write("u1", record(key="k_one", value="aa", ttl_days=1))
        store.write("u1", record(key="k_two", value="bb"))
        assert store.write("u1", record(key="k_three", value="cc")).reason == REASON_QUOTA
        store.forget("u1", "k_two")
        assert store.write("u1", record(key="k_three", value="cc")).status == STATUS_STORED
        assert store.write("u1", record(key="k_four", value="dd")).reason == REASON_QUOTA
        clock.advance(days=2)                       # k_one истёк
        assert store.write("u1", record(key="k_four", value="dd")).status == STATUS_STORED

    def test_default_quota_is_the_documented_constant(self):
        assert MemoryPolicy().max_records_per_user == DEFAULT_MAX_RECORDS == 50

    def test_quota_is_per_user(self):
        store, _ = make_store(max_records_per_user=1)
        assert store.write("u1", record(key="k_one", value="aa")).status == STATUS_STORED
        assert store.write("u2", record(key="k_one", value="aa")).status == STATUS_STORED
        assert store.count("u1") == 1 and store.count("u2") == 1

    def test_users_do_not_see_each_other(self):
        store, _ = make_store()
        store.write("u1", record(value="Москва, Тверская 1"))
        assert store.search("u2", "address") == []
        assert store.forget("u2", "delivery_address") is False
        assert store.count("u1") == 1


# ---------------------------------------------------------------- поиск, удаление, экспорт


@pytest.mark.unit
class TestSearchForgetExport:
    def seeded(self):
        store, clock = make_store()
        store.write("u1", record(key="delivery_address", value="Москва, Тверская 1"), session_id="s1")
        clock.advance(minutes=1)
        store.write("u1", record(key="contact_channel", value="Писать в Telegram", fact_type=FACT_CONTACT_RULE), session_id="s2")
        clock.advance(minutes=1)
        store.write("u1", record(key="tariff", value="Тариф Про", fact_type=FACT_ACCOUNT))
        return store, clock

    def test_matches_by_key_with_underscores_and_by_value(self):
        store, _ = self.seeded()
        assert [e.record.key for e in store.search("u1", "delivery address")] == ["delivery_address"]
        assert [e.record.key for e in store.search("u1", "telegram")] == ["contact_channel"]

    def test_no_match_and_blank_query(self):
        store, _ = self.seeded()
        assert store.search("u1", "ипотека") == []
        assert store.search("u1", "   ") == []
        assert store.search("u1", "!!!") == []

    def test_more_matching_tokens_rank_higher(self):
        store, _ = self.seeded()
        found = store.search("u1", "тариф про telegram")
        assert [e.record.key for e in found] == ["tariff", "contact_channel"]

    def test_equal_score_newer_first_then_key(self):
        store, clock = make_store()
        store.write("u1", record(key="k_old", value="общий признак"))
        clock.advance(minutes=1)
        store.write("u1", record(key="k_new", value="общий признак"))
        store.write("u1", record(key="k_aaa", value="общий признак"))
        assert [e.record.key for e in store.search("u1", "признак")] == ["k_aaa", "k_new", "k_old"]

    def test_fact_type_filter_and_limit(self):
        store, _ = self.seeded()
        assert [e.record.key for e in store.search("u1", "telegram тариф москва", fact_type=FACT_ACCOUNT)] == [
            "tariff",
            "delivery_address",
        ]
        assert len(store.search("u1", "telegram тариф москва", limit=2)) == 2
        assert store.search("u1", "telegram", limit=0) == []

    def test_search_is_read_only(self):
        store, clock = make_store()
        store.write("u1", record(ttl_days=1))
        clock.advance(days=2)
        assert store.search("u1", "address") == []
        assert len(store._entries) == 1          # просроченная запись физически не удалена чтением
        assert store.count("u1") == 0
        assert len(store._entries) == 1

    def test_forget(self):
        store, _ = self.seeded()
        assert store.forget("u1", "tariff") is True
        assert store.forget("u1", "tariff") is False
        assert store.search("u1", "тариф") == []
        assert store.count("u1") == 2

    def test_forget_keeps_a_log_entry(self):
        store, _ = self.seeded()
        store.forget("u1", "tariff")
        log = store.forgotten_log("u1")
        assert [e.record.key for e in log] == ["tariff"]
        assert store.forgotten_log("u2") == ()

    def test_forget_expired_is_not_found(self):
        store, clock = make_store()
        store.write("u1", record(ttl_days=1))
        clock.advance(days=3)
        assert store.forget("u1", "delivery_address") is False
        assert store.forgotten_log("u1") == ()

    def test_remember_again_after_forget_starts_at_version_1(self):
        store, _ = self.seeded()
        store.forget("u1", "tariff")
        res = store.write("u1", record(key="tariff", value="Тариф Про", fact_type=FACT_ACCOUNT))
        assert (res.status, res.version) == (STATUS_STORED, 1)

    def test_export_facts_for_course4_store(self):
        store, clock = self.seeded()
        store.write("u1", record(key="old_fact", value="устареет", ttl_days=1))
        clock.advance(days=2)
        facts = store.export_facts("u1")
        assert all(isinstance(f, Fact) for f in facts)
        assert [f.fact_key for f in facts] == ["contact_channel", "delivery_address", "tariff"]
        by_key = {f.fact_key: f for f in facts}
        assert by_key["delivery_address"].source_session_id == "s1"
        assert by_key["tariff"].source_session_id is None
        assert by_key["delivery_address"].value == "Москва, Тверская 1" and by_key["delivery_address"].user_id == "u1"
        assert store.export_facts("u2") == []


# ---------------------------------------------------------------- инструменты (без реестра)


@pytest.mark.unit
class TestTools:
    def test_three_tools_in_order_with_side_effects(self):
        store, _ = make_store()
        tools = build_memory_tools(store, user_id="u1")
        assert [t.spec.name for t in tools] == ["remember", "recall", "forget"]
        assert [t.spec.side_effect for t in tools] == [
            SIDE_EFFECT_REVERSIBLE_WRITE,
            SIDE_EFFECT_READ,
            SIDE_EFFECT_REVERSIBLE_WRITE,
        ]
        assert tools[0].spec is REMEMBER_SPEC and tools[1].spec is RECALL_SPEC and tools[2].spec is FORGET_SPEC

    def test_blank_user_id_is_error(self):
        store, _ = make_store()
        with pytest.raises(ValueError):
            build_memory_tools(store, user_id=" ")

    def test_remember_then_recall_through_tool_functions(self):
        store, _ = make_store()
        remember, recall, forget = (t.fn for t in build_memory_tools(store, user_id="u1", session_id="s9"))
        res = remember(record())
        assert res.status == STATUS_STORED
        found = recall(RecallArgs(query="address"))
        assert found.count == 1
        fact = found.facts[0]
        assert (fact.key, fact.value, fact.fact_type, fact.source) == (
            "delivery_address",
            "Москва, Тверская 1",
            FACT_ACCOUNT,
            "user_confirmed",
        )
        assert fact.confidence == 0.95
        assert datetime.fromisoformat(fact.recorded_at) == T0
        assert datetime.fromisoformat(fact.expires_at) == T0 + timedelta(days=DEFAULT_TTL_DAYS[FACT_ACCOUNT])
        assert store.search("u1", "address")[0].session_id == "s9"
        assert forget(ForgetArgs(key="delivery_address")).status == "forgotten"
        assert forget(ForgetArgs(key="delivery_address")).status == "not_found"
        assert recall(RecallArgs(query="address")).count == 0

    def test_rejection_is_a_result_not_an_exception(self):
        store, _ = make_store()
        remember = build_memory_tools(store, user_id="u1")[0].fn
        res = remember(record(key="small_talk", value="спасибо"))
        assert res.status == STATUS_REJECTED and res.reason == REASON_TRANSIENT and res.message

    def test_empty_recall_is_not_an_error(self):
        store, _ = make_store()
        res = recall_tool(store, "u1", RecallArgs(query="address"))
        assert (res.count, res.facts) == (0, [])

    def test_tools_are_bound_to_their_user(self):
        store, _ = make_store()
        a = build_memory_tools(store, user_id="alice")
        b = build_memory_tools(store, user_id="bob")
        a[0].fn(record(value="Москва, Тверская 1"))
        assert b[1].fn(RecallArgs(query="address")).count == 0
        assert b[2].fn(ForgetArgs(key="delivery_address")).status == "not_found"
        assert a[1].fn(RecallArgs(query="address")).count == 1

    def test_recall_limit_is_bounded_by_contract(self):
        with pytest.raises(ValidationError):
            RecallArgs(query="x", limit=MAX_RECALL_LIMIT + 1)

    def test_plain_functions_match_tool_closures(self):
        store, _ = make_store()
        assert remember_tool(store, "u1", record(), session_id="s").status == STATUS_STORED
        assert recall_tool(store, "u1", RecallArgs(query="address", limit=1)).count == 1
        assert forget_tool(store, "u1", ForgetArgs(key="delivery_address")).status == "forgotten"


# ---------------------------------------------------------------- реестр урока 2.1 и цикл урока 1.1


def _registry_ready() -> bool:
    try:
        store, _ = make_store()
        registry = AgentToolRegistry(build_memory_tools(store, user_id="probe"))
        out = registry.call("recall", {"query": "x"})
        return isinstance(out, str) and "count" in out
    except Exception:
        return False


def _loop_ready() -> bool:
    class Done:
        def decide(self, messages):
            return ModelTurn(final_answer="ok")

    try:
        res = run_agent(Done(), {}, "ping")
        return isinstance(res, AgentResult) and res.ok
    except Exception:
        return False


class ScriptedModel:
    def __init__(self, turns):
        self._turns = list(turns)
        self.views = []

    def decide(self, messages):
        self.views.append(tuple(messages))
        return self._turns.pop(0)


def call(name, **arguments):
    return ModelTurn(tool_call=ToolCall(name=name, arguments=arguments))


GOOD = dict(
    fact_type="contact_rule",
    key="contact_channel",
    value="Не звонить, писать в Telegram",
    source="user_confirmed",
    confidence=0.95,
)


@pytest.mark.unit
class TestWithToolRegistry:
    def make(self):
        store, clock = make_store()
        registry = AgentToolRegistry()
        names = register_memory_tools(registry, store, user_id="u1", session_id="s1")
        return store, registry, names

    def test_registration(self):
        if not _registry_ready():
            pytest.skip("сначала выполните задание урока 2.1 (AgentToolRegistry) и все TODO этого модуля")
        store, registry, names = self.make()
        assert names == ("remember", "recall", "forget")
        assert registry.names() == names
        assert registry.spec("remember").side_effect == SIDE_EFFECT_REVERSIBLE_WRITE

    def test_call_validates_arguments_against_the_contract(self):
        if not _registry_ready():
            pytest.skip("сначала выполните задание урока 2.1 (AgentToolRegistry) и все TODO этого модуля")
        store, registry, _ = self.make()
        with pytest.raises(ToolArgumentsError):
            registry.call("remember", {**GOOD, "fact_type": "gossip"})
        with pytest.raises(ToolArgumentsError):
            registry.call("remember", {**GOOD, "confidence": 3})
        with pytest.raises(ToolArgumentsError):
            registry.call("remember", {**GOOD, "user_id": "someone_else"})
        assert store.count("u1") == 0

    def test_call_returns_json_the_model_can_read(self):
        if not _registry_ready():
            pytest.skip("сначала выполните задание урока 2.1 (AgentToolRegistry) и все TODO этого модуля")
        _, registry, _ = self.make()
        stored = json.loads(registry.call("remember", GOOD))
        assert stored["status"] == STATUS_STORED and stored["version"] == 1
        rejected = json.loads(registry.call("remember", {**GOOD, "key": "small_talk", "value": "Спасибо!"}))
        assert rejected["status"] == STATUS_REJECTED and rejected["reason"] == REASON_TRANSIENT
        found = json.loads(registry.call("recall", {"query": "telegram"}))
        assert found["count"] == 1 and found["facts"][0]["key"] == "contact_channel"

    def test_descriptions_can_be_sent_to_a_provider(self):
        if not _registry_ready():
            pytest.skip("сначала выполните задание урока 2.1 (AgentToolRegistry) и все TODO этого модуля")
        _, registry, _ = self.make()
        described = registry.describe("openai")
        assert [d["function"]["name"] for d in described] == ["remember", "recall", "forget"]
        remember_schema = described[0]["function"]["parameters"]
        assert set(remember_schema["required"]) >= {"fact_type", "key", "value", "source", "confidence"}
        assert "user_id" not in remember_schema["properties"]

    def test_incident_agent_with_memory_tools_keeps_memory_clean(self):
        if not (_registry_ready() and _loop_ready()):
            pytest.skip("сначала выполните задания уроков 2.1 и 1.1 (реестр инструментов и цикл) и все TODO этого модуля")
        store, registry, _ = self.make()
        model = ScriptedModel(
            [
                call("remember", **{**GOOD, "fact_type": "note", "key": "small_talk", "value": "Спасибо!"}),
                call("remember", **{**GOOD, "fact_type": "account_attribute", "key": "weekday", "value": "вторник"}),
                call("remember", **GOOD),
                call("remember", **{**GOOD, "value": "не звонить, писать в telegram"}),
                call("recall", query="связь telegram"),
                ModelTurn(final_answer="Запомнил: пишем в Telegram"),
            ]
        )
        result = run_agent(model, registry.as_tools(), "Спасибо! И не звоните мне, пишите в Telegram.")
        assert result.stop_reason == StopReason.FINAL_ANSWER
        statuses = [json.loads(o.content).get("status") for o in result.observations[:4]]
        assert statuses == [STATUS_REJECTED, STATUS_REJECTED, STATUS_STORED, STATUS_DUPLICATE]
        assert json.loads(result.observations[4].content)["count"] == 1
        assert store.count("u1") == 1
        assert [f.fact_key for f in store.export_facts("u1")] == ["contact_channel"]


@pytest.mark.integration
class TestIntegration:
    def test_with_real_database(self):
        pytest.skip("Требует внешнего хранилища памяти (БД) — запускайте вручную")
