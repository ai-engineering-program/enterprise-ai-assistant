from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import pytest

from app.agents.agent_state import (
    DEFAULT_MAX_LOADED_FACTS,
    EPISODES_HEADER,
    PERSISTABLE_SOURCES,
    PINNED_HEADER,
    SOURCE_MEMORY,
    SOURCE_MODEL_INFERENCE,
    SOURCE_SYSTEM_OF_RECORD,
    SOURCE_TOOL_RESULT,
    SOURCE_USER_CONFIRMED,
    AgentMemoryAdapter,
    AgentState,
    PinnedContextModel,
    PinnedFact,
    confirm_fact,
    inject_pinned,
    is_pinned_message,
    merge_notes,
    merge_pinned,
    pin_fact,
    render_pinned_facts,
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
from app.context.episodic_memory import OUTCOME_ESCALATED, OUTCOME_RESOLVED, OUTCOME_UNRESOLVED, Episode
from app.context.long_term_memory import Fact
from app.context.session_memory import Turn
from app.routing.tool_guard import ToolCall

T0 = datetime(2026, 3, 10, 12, 0, tzinfo=timezone.utc)


def fact(key="delivery_address", value="Москва, Тверская 1", *, source=SOURCE_USER_CONFIRMED, minutes=0, step=1):
    return PinnedFact(key=key, value=value, source=source, confirmed_at=T0 + timedelta(minutes=minutes), step=step)


def result(*, answer="Готово", stop=StopReason.FINAL_ANSWER, error=""):
    return AgentResult(
        stop_reason=stop, answer=answer, steps=2, tool_calls=(), observations=(), messages=(), error=error
    )


# ---------------------------------------------------------------- fake-хранилища (без TODO курса 4)


class FakeSession:
    def __init__(self, turns=()):
        self.turns = list(turns)
        self.requests = []

    def get_history(self, session_id, max_tokens=None, max_turns=None):
        self.requests.append((session_id, max_tokens, max_turns))
        return list(self.turns)

    def append_turn(self, session_id, role, content):
        self.turns.append(Turn(role=role, content=content))


class FakeLongTerm:
    def __init__(self, facts=()):
        self.facts = {f.fact_key: f for f in facts}
        self.writes = []

    def get_facts(self, user_id, fact_key=None):
        return dict(self.facts)

    def remember_fact(self, user_id, fact_key, value, session_id=None):
        f = Fact(user_id=user_id, fact_key=fact_key, value=value, recorded_at=T0, source_session_id=session_id)
        self.facts[fact_key] = f
        self.writes.append((user_id, fact_key, value, session_id))
        return f


class FakeEpisodic:
    def __init__(self, episodes=()):
        self.episodes = list(episodes)
        self.queries = []
        self.recorded = []

    def retrieve_relevant_episodes(self, user_id, query_topic=None, top_k=3):
        self.queries.append((user_id, query_topic, top_k))
        return self.episodes[:top_k]

    def record_episode(self, user_id, summary, outcome, topic=None, ticket_id=None):
        self.recorded.append(
            {"user_id": user_id, "summary": summary, "outcome": outcome, "topic": topic, "ticket_id": ticket_id}
        )
        return None


def lt_fact(key, value, minutes=0, naive=False):
    at = T0 + timedelta(minutes=minutes)
    return Fact(user_id="u1", fact_key=key, value=value, recorded_at=at.replace(tzinfo=None) if naive else at)


# ---------------------------------------------------------------- PinnedFact


@pytest.mark.unit
class TestPinnedFact:
    @pytest.mark.parametrize("key,value", [("", "x"), ("   ", "x"), ("k", ""), ("k", "  ")])
    def test_empty_key_or_value_rejected(self, key, value):
        with pytest.raises(ValueError):
            PinnedFact(key=key, value=value, source=SOURCE_USER_CONFIRMED, confirmed_at=T0)

    def test_unknown_source_rejected(self):
        with pytest.raises(ValueError):
            PinnedFact(key="k", value="v", source="rumor", confirmed_at=T0)

    def test_naive_datetime_rejected(self):
        with pytest.raises(ValueError):
            PinnedFact(key="k", value="v", source=SOURCE_USER_CONFIRMED, confirmed_at=datetime(2026, 3, 10, 12, 0))

    def test_negative_step_rejected(self):
        with pytest.raises(ValueError):
            PinnedFact(key="k", value="v", source=SOURCE_USER_CONFIRMED, confirmed_at=T0, step=-1)

    def test_dict_round_trip(self):
        f = fact(source=SOURCE_SYSTEM_OF_RECORD, minutes=5, step=3)
        raw = f.to_dict()
        assert raw["source"] == SOURCE_SYSTEM_OF_RECORD and raw["step"] == 3
        assert PinnedFact.from_dict(raw) == f

    def test_confirm_fact_uses_injected_clock(self):
        f = confirm_fact("order_id", "A-17", step=2, clock=lambda: T0)
        assert f.confirmed_at == T0 and f.source == SOURCE_USER_CONFIRMED and f.step == 2


# ---------------------------------------------------------------- pin_fact / merge_pinned


@pytest.mark.unit
class TestPinFact:
    def test_new_key_appended(self):
        a, b = fact("a", "1"), fact("b", "2")
        assert pin_fact((a,), b) == (a, b)

    def test_does_not_mutate_input(self):
        a = fact("a", "1")
        src = [a]
        out = pin_fact(src, fact("b", "2"))
        assert src == [a] and isinstance(out, tuple)

    def test_newer_replaces_in_place(self):
        a, b = fact("a", "1", minutes=0), fact("b", "2", minutes=0)
        a2 = fact("a", "10", minutes=5)
        assert pin_fact((a, b), a2) == (a2, b)

    def test_older_confirmation_is_ignored(self):
        new = fact("address", "Москва", minutes=10)
        stale = fact("address", "Казань", minutes=1)
        assert pin_fact((new,), stale) == (new,)

    def test_equal_time_new_wins(self):
        a = fact("a", "1", minutes=3)
        a2 = fact("a", "2", minutes=3)
        assert pin_fact((a,), a2) == (a2,)

    def test_timezones_compared_as_instants(self):
        msk = timezone(timedelta(hours=3))
        old = PinnedFact("a", "old", SOURCE_USER_CONFIRMED, datetime(2026, 3, 10, 15, 30, tzinfo=msk))  # 12:30 UTC
        new = PinnedFact("a", "new", SOURCE_USER_CONFIRMED, datetime(2026, 3, 10, 12, 45, tzinfo=timezone.utc))
        assert pin_fact((old,), new) == (new,)


@pytest.mark.unit
class TestMergePinned:
    def test_none_left_and_right(self):
        a = fact("a", "1")
        assert merge_pinned(None, None) == ()
        assert merge_pinned((a,), None) == (a,)
        assert merge_pinned(None, [a]) == (a,)

    def test_single_fact_as_right(self):
        a = fact("a", "1")
        assert merge_pinned((), a) == (a,)

    def test_folds_in_order(self):
        a, b = fact("a", "1"), fact("b", "2")
        a2 = fact("a", "9", minutes=2)
        assert merge_pinned((a,), [b, a2]) == (a2, b)

    def test_order_of_updates_does_not_matter_for_same_key(self):
        old, new = fact("a", "old", minutes=0), fact("a", "new", minutes=5)
        assert merge_pinned((), [old, new]) == merge_pinned((), [new, old]) == (new,)

    def test_merge_notes(self):
        assert merge_notes({"a": "1", "b": "2"}, {"b": "3"}) == {"a": "1", "b": "3"}
        assert merge_notes(None, None) == {}


# ---------------------------------------------------------------- рендер и внедрение в историю


@pytest.mark.unit
class TestRender:
    def test_empty_is_empty_string(self):
        assert render_pinned_facts(()) == ""

    def test_exact_format(self):
        text = render_pinned_facts([fact("delivery_address", "Москва, Тверская 1", minutes=7, step=4)])
        assert text == (
            PINNED_HEADER
            + "\n- delivery_address: Москва, Тверская 1 "
            "[источник: user_confirmed; подтверждено: 2026-03-10 12:07 UTC; шаг 4]"
        )

    def test_time_converted_to_utc_and_order_kept(self):
        msk = timezone(timedelta(hours=3))
        late = PinnedFact("z", "1", SOURCE_TOOL_RESULT, datetime(2026, 3, 10, 15, 0, tzinfo=msk), 2)
        early = fact("a", "2")
        lines = render_pinned_facts([late, early]).split("\n")
        assert lines[0] == PINNED_HEADER
        assert lines[1].startswith("- z: 1") and "2026-03-10 12:00 UTC" in lines[1]
        assert lines[2].startswith("- a: 2")


@pytest.mark.unit
class TestInject:
    HISTORY = (
        Message(ROLE_SYSTEM, "Ты ассистент поддержки"),
        Message(ROLE_USER, "Оформи возврат"),
        Message(ROLE_ASSISTANT, "", tool_call=ToolCall("find_order", {"q": "A-17"})),
        Message(ROLE_TOOL, "заказ найден", tool_name="find_order"),
    )

    def test_block_goes_after_leading_system(self):
        out = inject_pinned(self.HISTORY, [fact()])
        assert isinstance(out, tuple) and len(out) == 5
        assert out[0] == self.HISTORY[0]
        assert out[1].role == ROLE_SYSTEM and out[1].content == render_pinned_facts([fact()])
        assert out[2:] == self.HISTORY[1:]

    def test_no_facts_means_no_block(self):
        assert inject_pinned(self.HISTORY, []) == self.HISTORY

    def test_history_without_system_prompt(self):
        history = self.HISTORY[1:]
        out = inject_pinned(history, [fact()])
        assert is_pinned_message(out[0]) and out[1:] == history

    def test_idempotent_and_replaces_stale_block(self):
        once = inject_pinned(self.HISTORY, [fact("a", "1")])
        twice = inject_pinned(once, [fact("a", "1")])
        assert once == twice
        updated = inject_pinned(once, [fact("a", "2")])
        assert sum(is_pinned_message(m) for m in updated) == 1
        assert "a: 2" in updated[1].content

    def test_removes_block_when_facts_gone(self):
        once = inject_pinned(self.HISTORY, [fact()])
        assert inject_pinned(once, []) == self.HISTORY

    def test_prefix_after_pinned_before_history(self):
        prefix = (Message(ROLE_USER, "вчера: хочу возврат"), Message(ROLE_ASSISTANT, "оформляю"))
        out = inject_pinned(self.HISTORY, [fact()], prefix=prefix)
        assert out[0] == self.HISTORY[0] and is_pinned_message(out[1])
        assert out[2:4] == prefix and out[4:] == self.HISTORY[1:]

    def test_inputs_not_mutated(self):
        history = list(self.HISTORY)
        facts = [fact()]
        inject_pinned(history, facts)
        assert history == list(self.HISTORY) and len(facts) == 1

    def test_is_pinned_message_requires_system_role(self):
        assert not is_pinned_message(Message(ROLE_USER, PINNED_HEADER + "\n- a: 1"))
        assert not is_pinned_message(Message(ROLE_SYSTEM, "обычный system"))


# ---------------------------------------------------------------- AgentState


@pytest.mark.unit
class TestAgentState:
    def test_pin_returns_new_state(self):
        s0 = AgentState("r1", "u1", "s1")
        s1 = s0.pin(fact("a", "1"))
        assert s0.pinned == () and len(s1.pinned) == 1
        assert s1.run_id == "r1" and s1.user_id == "u1"

    def test_pin_applies_time_rule(self):
        s = AgentState("r1", "u1", "s1").pin(fact("a", "new", minutes=5)).pin(fact("a", "stale", minutes=1))
        assert [f.value for f in s.pinned] == ["new"]

    def test_with_note_copies(self):
        s0 = AgentState("r1", "u1", "s1", notes={"order_id": "A-17"})
        s1 = s0.with_note("ticket", "SUP-9")
        assert dict(s0.notes) == {"order_id": "A-17"}
        assert dict(s1.notes) == {"order_id": "A-17", "ticket": "SUP-9"}

    def test_with_note_empty_key(self):
        with pytest.raises(ValueError):
            AgentState("r1", "u1", "s1").with_note("  ", "x")


# ---------------------------------------------------------------- PinnedContextModel


class RecordingModel:
    def __init__(self, turns):
        self.turns = list(turns)
        self.seen = []

    def decide(self, messages):
        self.seen.append(tuple(messages))
        return self.turns.pop(0)


@pytest.mark.unit
class TestPinnedContextModel:
    def test_state_read_on_every_call(self):
        inner = RecordingModel([ModelTurn(final_answer="1"), ModelTurn(final_answer="2")])
        box = {"state": AgentState("r", "u", "s")}
        model = PinnedContextModel(inner, lambda: box["state"])
        model.decide([Message(ROLE_USER, "привет")])
        box["state"] = box["state"].pin(fact("address", "Москва"))
        model.decide([Message(ROLE_USER, "привет")])
        assert not any(is_pinned_message(m) for m in inner.seen[0])
        assert any(is_pinned_message(m) and "address: Москва" in m.content for m in inner.seen[1])

    def test_returns_inner_turn_and_passes_prefix(self):
        turn = ModelTurn(final_answer="ок", input_tokens=5)
        inner = RecordingModel([turn])
        prefix = (Message(ROLE_USER, "вчера"),)
        model = PinnedContextModel(inner, lambda: AgentState("r", "u", "s"), prefix=prefix)
        assert model.decide([Message(ROLE_USER, "сегодня")]) is turn
        assert inner.seen[0] == (Message(ROLE_USER, "вчера"), Message(ROLE_USER, "сегодня"))

    def test_survives_history_truncation(self):
        # Инцидент урока: подтверждение адреса вытеснила компрессия истории. Факт в состоянии остаётся виден.
        state = AgentState("r", "u", "s").pin(fact("delivery_address", "Москва, Тверская 1"))
        inner = RecordingModel([ModelTurn(final_answer="ок")])
        model = PinnedContextModel(inner, lambda: state)
        compacted = [Message(ROLE_SYSTEM, "Ты ассистент"), Message(ROLE_USER, "Сводка: клиент оформляет возврат")]
        model.decide(compacted)
        assert all("Тверская" not in m.content for m in compacted)
        assert any("Тверская 1" in m.content for m in inner.seen[0])

    def test_with_real_loop(self):
        probe = run_agent(RecordingModel([ModelTurn(final_answer="x")]), {}, "t")
        if probe is None:
            pytest.skip("сначала выполните задание урока 1.1: run_agent в app/agents/loop.py")
        state = AgentState("r", "u", "s").pin(fact("delivery_address", "Москва, Тверская 1"))
        inner = RecordingModel(
            [ModelTurn(tool_call=ToolCall("find_order", {"q": "A-17"})), ModelTurn(final_answer="Возврат оформлен")]
        )
        out = run_agent(
            PinnedContextModel(inner, lambda: state), {"find_order": lambda a: "заказ найден"}, "Оформи возврат"
        )
        assert out.ok and len(inner.seen) == 2
        for view in inner.seen:
            assert sum(is_pinned_message(m) for m in view) == 1
        # история цикла не загрязнена блоком закреплённых фактов
        assert not any(is_pinned_message(m) for m in out.messages)


# ---------------------------------------------------------------- AgentMemoryAdapter.load


@pytest.mark.unit
class TestAdapterLoad:
    def test_all_stores_none(self):
        loaded = AgentMemoryAdapter().load(run_id="r", user_id="u1", session_id="s1")
        assert loaded.state.pinned == () and loaded.history == () and loaded.episodes == ()
        assert (loaded.state.run_id, loaded.state.user_id, loaded.state.session_id) == ("r", "u1", "s1")
        assert loaded.context_prefix() == ()

    def test_history_converted_with_budget(self):
        session = FakeSession([Turn("user", "Привет"), Turn("assistant", "Здравствуйте")])
        adapter = AgentMemoryAdapter(session=session, history_max_tokens=300, history_max_turns=4)
        loaded = adapter.load(run_id="r", user_id="u1", session_id="s1")
        assert loaded.history == (Message(ROLE_USER, "Привет"), Message(ROLE_ASSISTANT, "Здравствуйте"))
        assert session.requests == [("s1", 300, 4)]

    def test_long_term_facts_become_pinned_with_memory_source(self):
        lt = FakeLongTerm([lt_fact("tariff", "Про", minutes=5), lt_fact("email", "a@b.ru", minutes=1)])
        loaded = AgentMemoryAdapter(long_term=lt).load(run_id="r", user_id="u1", session_id="s1")
        pinned = loaded.state.pinned
        assert [p.key for p in pinned] == ["email", "tariff"]  # порядок по ключу
        assert all(p.source == SOURCE_MEMORY and p.step == 0 for p in pinned)
        assert pinned[1].value == "Про" and pinned[1].confirmed_at == T0 + timedelta(minutes=5)

    def test_naive_recorded_at_treated_as_utc(self):
        lt = FakeLongTerm([lt_fact("tariff", "Про", naive=True)])
        loaded = AgentMemoryAdapter(long_term=lt).load(run_id="r", user_id="u1", session_id="s1")
        assert loaded.state.pinned[0].confirmed_at == T0

    def test_only_freshest_facts_loaded(self):
        lt = FakeLongTerm([lt_fact(f"k{i}", f"v{i}", minutes=i) for i in range(5)])
        loaded = AgentMemoryAdapter(long_term=lt, max_loaded_facts=2).load(run_id="r", user_id="u1", session_id="s1")
        assert [p.key for p in loaded.state.pinned] == ["k3", "k4"]
        assert DEFAULT_MAX_LOADED_FACTS == 10

    def test_episodes_rendered_and_prefix_built(self):
        episode = Episode(user_id="u1", summary="Возврат за доставку", outcome="resolved", occurred_at=T0)
        epi = FakeEpisodic([episode, episode, episode, episode])
        session = FakeSession([Turn("user", "вчера")])
        adapter = AgentMemoryAdapter(session=session, episodic=epi, max_episodes=2)
        loaded = adapter.load(run_id="r", user_id="u1", session_id="s1", topic="refund")
        assert epi.queries == [("u1", "refund", 2)]
        assert loaded.episodes == ("2026-03-10 [resolved] Возврат за доставку",) * 2
        prefix = loaded.context_prefix()
        assert prefix[0].role == ROLE_SYSTEM and prefix[0].content.startswith(EPISODES_HEADER)
        assert prefix[1:] == (Message(ROLE_USER, "вчера"),)


# ---------------------------------------------------------------- AgentMemoryAdapter.save


@pytest.mark.unit
class TestAdapterSave:
    def state_with(self, *facts):
        state = AgentState("r1", "u1", "s1")
        for f in facts:
            state = state.pin(f)
        return state

    def test_session_turns_written(self):
        session = FakeSession()
        report = AgentMemoryAdapter(session=session).save(self.state_with(), result(answer="Готово"), task="Возврат")
        assert [(t.role, t.content) for t in session.turns] == [("user", "Возврат"), ("assistant", "Готово")]
        assert report.session_turns == 2

    def test_no_answer_only_user_turn(self):
        session = FakeSession()
        res = result(answer=None, stop=StopReason.MAX_STEPS)
        report = AgentMemoryAdapter(session=session).save(self.state_with(), res, task="Возврат")
        assert [t.role for t in session.turns] == ["user"] and report.session_turns == 1

    def test_only_user_confirmed_facts_persisted(self):
        lt = FakeLongTerm()
        state = self.state_with(
            fact("delivery_address", "Москва", source=SOURCE_USER_CONFIRMED),
            fact("order_status", "shipped", source=SOURCE_SYSTEM_OF_RECORD),
            fact("tracking", "TRK1", source=SOURCE_TOOL_RESULT),
            fact("guess", "VIP", source=SOURCE_MODEL_INFERENCE),
            fact("tariff", "Про", source=SOURCE_MEMORY),
        )
        report = AgentMemoryAdapter(long_term=lt).save(state, result(), task="t")
        assert lt.writes == [("u1", "delivery_address", "Москва", "s1")]
        assert report.facts_saved == ("delivery_address",)
        assert PERSISTABLE_SOURCES == (SOURCE_USER_CONFIRMED,)

    def test_unchanged_fact_not_rewritten_changed_fact_is(self):
        lt = FakeLongTerm([lt_fact("delivery_address", "Москва"), lt_fact("phone", "+7 900")])
        state = self.state_with(fact("delivery_address", "Москва"), fact("phone", "+7 911"))
        report = AgentMemoryAdapter(long_term=lt).save(state, result(), task="t")
        assert report.facts_skipped == ("delivery_address",)
        assert report.facts_saved == ("phone",)
        assert lt.writes == [("u1", "phone", "+7 911", "s1")]

    def test_episode_outcomes_and_summary(self):
        epi = FakeEpisodic()
        adapter = AgentMemoryAdapter(episodic=epi)
        state = self.state_with()
        r1 = adapter.save(state, result(answer="Возврат оформлен"), task="Оформи возврат", topic="refund", ticket_id="SUP-9")
        adapter.save(state, result(answer=None, stop=StopReason.MAX_STEPS, error="лимит шагов"), task="Долго", topic="refund")
        adapter.save(state, result(answer=None, stop=StopReason.MODEL_ERROR), task="Падение")
        adapter.save(state, result(answer="Передаю менеджеру"), task="Скидка", escalated=True)
        assert r1.episode_recorded is True
        outcomes = [e["outcome"] for e in epi.recorded]
        assert outcomes == [OUTCOME_RESOLVED, OUTCOME_UNRESOLVED, OUTCOME_UNRESOLVED, OUTCOME_ESCALATED]
        assert epi.recorded[0]["summary"] == "Задача: Оформи возврат. Итог: Возврат оформлен"
        assert epi.recorded[0]["topic"] == "refund" and epi.recorded[0]["ticket_id"] == "SUP-9"
        assert epi.recorded[1]["summary"].endswith("Итог: лимит шагов")
        assert epi.recorded[2]["summary"].endswith("Итог: model_error")

    def test_summary_is_clipped(self):
        epi = FakeEpisodic()
        AgentMemoryAdapter(episodic=epi).save(
            self.state_with(), result(answer="я" * 500), task="з" * 500
        )
        assert epi.recorded[0]["summary"] == "Задача: " + "з" * 120 + ". Итог: " + "я" * 200

    def test_no_stores_is_noop(self):
        report = AgentMemoryAdapter().save(self.state_with(fact()), result(), task="t")
        assert report.session_turns == 0 and report.facts_saved == () and report.episode_recorded is False


# ---------------------------------------------------------------- состояние графа LangGraph


@pytest.mark.unit
class TestGraphState:
    def test_reducers_in_a_real_graph(self):
        pytest.importorskip("langgraph")
        from langgraph.graph import END, START, StateGraph

        from app.agents.agent_state import AgentGraphState

        def read_order(state):
            return {
                "messages": [Message(ROLE_TOOL, "заказ A-17", tool_name="find_order")],
                "pinned": (fact("order_id", "A-17", source=SOURCE_TOOL_RESULT, minutes=1),),
                "notes": {"step": "read"},
            }

        def confirm_address(state):
            return {
                "messages": [Message(ROLE_USER, "Да, адрес верный")],
                "pinned": (
                    fact("delivery_address", "Москва", minutes=2),
                    fact("order_id", "A-17-OLD", source=SOURCE_MODEL_INFERENCE, minutes=0),  # устаревшее: игнорируется
                ),
                "notes": {"answered": "yes"},
            }

        graph = StateGraph(AgentGraphState)
        graph.add_node("read_order", read_order)
        graph.add_node("confirm_address", confirm_address)
        graph.add_edge(START, "read_order")
        graph.add_edge("read_order", "confirm_address")
        graph.add_edge("confirm_address", END)
        out = graph.compile().invoke({"messages": [], "pinned": (), "notes": {}, "user_id": "u1", "session_id": "s1"})

        assert [m.content for m in out["messages"]] == ["заказ A-17", "Да, адрес верный"]
        assert {f.key: f.value for f in out["pinned"]} == {"order_id": "A-17", "delivery_address": "Москва"}
        assert out["notes"] == {"step": "read", "answered": "yes"}
        # тот же блок для контекста, что и в цикле из loop.py
        assert render_pinned_facts(out["pinned"]).startswith(PINNED_HEADER)


# ---------------------------------------------------------------- настоящие хранилища курса 4


def _course4_ready():
    from app.context.long_term_memory import LongTermMemoryStore

    probe = LongTermMemoryStore(clock=lambda: T0)
    return probe.remember_fact("probe", "k", "v") is not None


@pytest.mark.unit
class TestWithCourse4Stores:
    def test_round_trip_through_real_memory(self):
        from app.context.episodic_memory import EpisodicMemoryStore
        from app.context.long_term_memory import LongTermMemoryStore
        from app.context.session_memory import SessionMemory

        if not _course4_ready():
            pytest.skip("сначала выполните задания курса 4 (уроки 5.1-5.3): SessionMemory, LongTermMemoryStore, EpisodicMemoryStore")
        session = SessionMemory(clock=lambda: T0)
        lt = LongTermMemoryStore(clock=lambda: T0)
        epi = EpisodicMemoryStore(clock=lambda: T0)
        adapter = AgentMemoryAdapter(session=session, long_term=lt, episodic=epi)

        first = adapter.load(run_id="r1", user_id="u1", session_id="s1")
        assert first.state.pinned == () and first.history == ()
        state = first.state.pin(fact("delivery_address", "Москва, Тверская 1"))
        adapter.save(state, result(answer="Адрес сохранён"), task="Доставьте по новому адресу", topic="delivery")

        second = adapter.load(run_id="r2", user_id="u1", session_id="s2", topic="delivery")
        assert [(p.key, p.value, p.source) for p in second.state.pinned] == [
            ("delivery_address", "Москва, Тверская 1", SOURCE_MEMORY)
        ]
        assert len(second.episodes) == 1
        s1_history = adapter.load(run_id="r3", user_id="u1", session_id="s1").history
        assert [m.content for m in s1_history] == ["Доставьте по новому адресу", "Адрес сохранён"]


@pytest.mark.integration
class TestIntegration:
    def test_with_external_stores(self):
        pytest.skip("Требует внешних хранилищ памяти (Redis/БД) — запускайте вручную")
