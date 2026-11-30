from __future__ import annotations

from datetime import datetime, timezone

import pytest

from app.agents.agent_state import PINNED_HEADER, AgentState, PinnedContextModel, PinnedFact, SOURCE_USER_CONFIRMED
from app.agents.loop import (
    ROLE_ASSISTANT,
    ROLE_SYSTEM,
    ROLE_TOOL,
    ROLE_USER,
    Message,
    ModelTurn,
    run_agent,
)
from app.agents.trajectory_compaction import (
    COMPACTED_PREFIX,
    DEFAULT_TARGET_TOKENS,
    DEFAULT_TRIGGER_TOKENS,
    STRATEGY_CLEAR,
    STRATEGY_OFFLOAD,
    STRATEGY_SUMMARY,
    CompactingModel,
    CompactionConfig,
    Exchange,
    InMemoryArtifactStore,
    build_summary_prompt,
    check_pairing,
    choose_strategy,
    compact_history,
    config_from_budget,
    cumulative_input_tokens,
    cumulative_input_tokens_compacted,
    find_exchanges,
    history_budget,
    history_tokens,
    is_compacted_message,
    make_artifact_tool,
    message_tokens,
    render_compacted,
)
from app.context.token_budget_allocator import BudgetCategory, TokenBudgetAllocator
from app.routing.tool_guard import ToolCall

# В тестах «1 символ = 1 токен»: размеры считаются в уме, а тесты не зависят от estimate_tokens курса 4.
count = len

CFG = CompactionConfig(
    trigger_tokens=6000, target_tokens=5000, keep_last_steps=2, min_replace_tokens=300, offload_min_tokens=1500
)


def call(name: str = "find_order", **args) -> Message:
    return Message(ROLE_ASSISTANT, "", tool_call=ToolCall(name, args))


def result(text: str, name: str = "find_order") -> Message:
    return Message(ROLE_TOOL, text, tool_name=name)


def body(i: int, size: int) -> str:
    """Уникальный результат заданного размера: номер шага + заполнитель."""
    return f"#{i} " + "x" * (size - len(f"#{i} "))


def history(steps: int, size: int = 1000, *, extra_system: str | None = None) -> list[Message]:
    msgs = [Message(ROLE_SYSTEM, "Ты ассистент поддержки"), Message(ROLE_USER, "Оформи возврат по заказу A-17")]
    if extra_system:
        msgs.insert(1, Message(ROLE_SYSTEM, extra_system))
    for i in range(1, steps + 1):
        msgs += [call(order=f"A-{i}"), result(body(i, size))]
    return msgs


def tool_contents(msgs) -> list[str]:
    return [m.content for m in msgs if m.role == ROLE_TOOL]


class RecordingModel:
    """Fake-модель: запоминает вид истории, который ей показали, отвечает по сценарию."""

    def __init__(self, turns=None):
        self.turns = list(turns or [])
        self.seen: list[tuple[Message, ...]] = []

    def decide(self, messages):
        self.seen.append(tuple(messages))
        return self.turns.pop(0) if self.turns else ModelTurn(final_answer="готово")


class CountingSummarizer:
    def __init__(self, text="Заказ A-17 найден, статус: доставлен 2026-03-01"):
        self.text = text
        self.prompts: list[str] = []

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.text


# ---------------------------------------------------------------- конфигурация


@pytest.mark.unit
class TestConfig:
    def test_defaults_are_valid(self):
        cfg = CompactionConfig()
        assert cfg.trigger_tokens == DEFAULT_TRIGGER_TOKENS
        assert cfg.target_tokens == DEFAULT_TARGET_TOKENS
        assert cfg.target_tokens <= cfg.trigger_tokens

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"trigger_tokens": 0},
            {"target_tokens": 0},
            {"trigger_tokens": 100, "target_tokens": 101},
            {"keep_last_steps": -1},
            {"min_replace_tokens": -1},
            {"offload_min_tokens": -1},
            {"preview_chars": 0},
        ],
    )
    def test_invalid_config_rejected(self, kwargs):
        with pytest.raises(ValueError):
            CompactionConfig(**kwargs)

    def test_zero_keep_and_equal_thresholds_allowed(self):
        cfg = CompactionConfig(trigger_tokens=100, target_tokens=100, keep_last_steps=0, min_replace_tokens=0)
        assert cfg.keep_last_steps == 0


# ---------------------------------------------------------------- токены и разбор истории


@pytest.mark.unit
class TestTokens:
    def test_message_tokens_content_only(self):
        assert message_tokens(Message(ROLE_USER, "abcd"), count) == 4

    def test_message_tokens_include_tool_call(self):
        msg = call("find_order", order="A-1")
        assert message_tokens(msg, count) == len('find_order {"order": "A-1"}')

    def test_arguments_serialized_with_sorted_keys_and_unicode(self):
        msg = Message(ROLE_ASSISTANT, "", tool_call=ToolCall("note", {"b": "я", "a": 1}))
        assert message_tokens(msg, count) == len('note {"a": 1, "b": "я"}')

    def test_history_tokens_sums_and_handles_empty(self):
        msgs = [Message(ROLE_USER, "aa"), result("bbb")]
        assert history_tokens(msgs, count) == 5
        assert history_tokens([], count) == 0


@pytest.mark.unit
class TestExchangesAndPairing:
    def test_find_exchanges(self):
        msgs = history(3)
        assert find_exchanges(msgs) == (Exchange(2, 3), Exchange(4, 5), Exchange(6, 7))

    def test_call_without_result_has_none(self):
        msgs = history(1) + [call("send_email")]
        assert find_exchanges(msgs)[-1] == Exchange(4, None)

    def test_result_of_other_tool_is_not_a_pair(self):
        msgs = [call("find_order"), result("x", "get_ticket")]
        assert find_exchanges(msgs) == (Exchange(0, None),)

    def test_check_pairing_ok(self):
        assert check_pairing(history(4)) == ()
        assert check_pairing([]) == ()

    def test_check_pairing_reports_call_without_result(self):
        problems = check_pairing(history(2) + [call("send_email")])
        assert len(problems) == 1 and "вызов без результата" in problems[0] and "6" in problems[0]

    def test_check_pairing_reports_orphan_result(self):
        msgs = history(2)
        del msgs[2]  # убрали вызов первого шага: его результат остался один
        problems = check_pairing(msgs)
        assert len(problems) == 1 and "результат без вызова" in problems[0] and "2" in problems[0]

    def test_check_pairing_reports_name_mismatch_twice(self):
        problems = check_pairing([call("find_order"), result("x", "get_ticket")])
        assert len(problems) == 2


# ---------------------------------------------------------------- формат замены и выбор стратегии


@pytest.mark.unit
class TestRendering:
    def test_render_without_ref(self):
        text = render_compacted(STRATEGY_CLEAR, "find_order", 4200, "Начало")
        assert text == f"{COMPACTED_PREFIX} clear; инструмент find_order; было ~4200 ток.]\nНачало"

    def test_render_with_ref(self):
        text = render_compacted(STRATEGY_OFFLOAD, "find_order", 4200, "Сводка", ref="art-1a2b3c4d")
        assert text == f"{COMPACTED_PREFIX} offload; инструмент find_order; было ~4200 ток.; ref=art-1a2b3c4d]\nСводка"

    def test_is_compacted_message(self):
        assert is_compacted_message(result(f"{COMPACTED_PREFIX} clear; ...]"))
        assert not is_compacted_message(result("обычный результат"))
        # не-tool сообщение с таким же началом компактором не считается
        assert not is_compacted_message(Message(ROLE_USER, f"{COMPACTED_PREFIX} x"))

    def test_summary_prompt_contains_task_tool_and_full_content(self):
        prompt = build_summary_prompt("Оформи возврат", "find_order", "ТЕЛО-РЕЗУЛЬТАТА " * 10)
        assert "Оформи возврат" in prompt and "find_order" in prompt and ("ТЕЛО-РЕЗУЛЬТАТА " * 10) in prompt

    @pytest.mark.parametrize(
        "tokens,summarizer,store,expected",
        [
            (299, True, True, None),
            (300, False, False, STRATEGY_CLEAR),
            (300, True, False, STRATEGY_SUMMARY),
            (1499, True, True, STRATEGY_SUMMARY),
            (1500, True, True, STRATEGY_OFFLOAD),
            (1500, False, True, STRATEGY_OFFLOAD),
            (5000, True, False, STRATEGY_SUMMARY),
            (5000, False, False, STRATEGY_CLEAR),
        ],
    )
    def test_choose_strategy(self, tokens, summarizer, store, expected):
        assert choose_strategy(tokens, CFG, has_summarizer=summarizer, has_store=store) == expected


# ---------------------------------------------------------------- compact_history


@pytest.mark.unit
class TestCompactHistory:
    def test_below_trigger_nothing_changes(self):
        msgs = history(3)  # ~3.2k токенов < 6000
        summarizer = CountingSummarizer()
        res = compact_history(msgs, CFG, count_tokens=count, summarize_fn=summarizer)
        assert not res.triggered and res.messages == tuple(msgs)
        assert res.tokens_before == res.tokens_after == history_tokens(msgs, count)
        assert res.replacements == () and res.tokens_saved == 0
        assert summarizer.prompts == []

    def test_clear_strategy_replaces_old_results_only(self):
        msgs = history(10)
        res = compact_history(msgs, CFG, count_tokens=count)
        assert res.triggered and res.tokens_after <= CFG.target_tokens
        assert res.tokens_before == history_tokens(msgs, count) and res.tokens_saved > 0
        assert all(r.strategy == STRATEGY_CLEAR for r in res.replacements)
        # последние 2 обмена дословно
        assert res.messages[-4:] == tuple(msgs[-4:])
        # заменённые сообщения — результаты инструмента с тем же именем и ролью
        for r in res.replacements:
            before, after = msgs[r.index], res.messages[r.index]
            assert after.role == ROLE_TOOL and after.tool_name == before.tool_name
            assert is_compacted_message(after) and "было ~1000 ток." in after.content

    def test_pairing_and_shape_preserved(self):
        msgs = history(10)
        res = compact_history(msgs, CFG, count_tokens=count, summarize_fn=CountingSummarizer(), store=InMemoryArtifactStore())
        assert len(res.messages) == len(msgs)
        assert [m.role for m in res.messages] == [m.role for m in msgs]
        assert check_pairing(res.messages) == ()
        # вызовы инструментов остались ровно теми же
        assert [m.tool_call for m in res.messages] == [m.tool_call for m in msgs]
        assert res.messages[:2] == tuple(msgs[:2])

    def test_oldest_first_and_stops_at_target(self):
        msgs = history(10)
        res = compact_history(msgs, CFG, count_tokens=count)
        replaced = [r.index for r in res.replacements]
        assert replaced == sorted(replaced) and replaced[0] == 3  # первый результат — самый старый
        assert len(res.replacements) < 8  # дожимать всё подряд не нужно: остановились на целевом размере
        untouched_old = [i for i in range(3, len(msgs) - 4, 2) if i not in replaced]
        assert untouched_old, "часть старых результатов должна остаться дословной"
        assert res.tokens_after > CFG.target_tokens - 1000  # и не пережали сильно ниже цели

    def test_keep_last_steps_zero_allows_replacing_everything(self):
        cfg = CompactionConfig(trigger_tokens=2000, target_tokens=500, keep_last_steps=0, min_replace_tokens=100)
        res = compact_history(history(4), cfg, count_tokens=count)
        assert len(res.replacements) == 4
        assert all(is_compacted_message(m) for m in res.messages if m.role == ROLE_TOOL)

    def test_keep_last_steps_protects_call_and_result(self):
        cfg = CompactionConfig(trigger_tokens=2000, target_tokens=100, keep_last_steps=3, min_replace_tokens=100)
        msgs = history(6)
        res = compact_history(msgs, cfg, count_tokens=count)
        assert res.messages[-6:] == tuple(msgs[-6:])
        assert {r.index for r in res.replacements} == {3, 5, 7}

    def test_small_results_are_left_alone(self):
        msgs = history(10, size=200)  # каждый результат < min_replace_tokens
        cfg = CompactionConfig(trigger_tokens=1000, target_tokens=500, keep_last_steps=1, min_replace_tokens=300)
        res = compact_history(msgs, cfg, count_tokens=count)
        assert res.triggered and res.replacements == () and res.messages == tuple(msgs)

    def test_pinned_message_is_never_touched(self):
        pinned_text = PINNED_HEADER + "\n- delivery_address: " + "Москва, Тверская 1 " * 80
        msgs = history(10, extra_system=pinned_text)
        res = compact_history(msgs, CFG, count_tokens=count)
        assert res.messages[1].content == pinned_text
        assert res.tokens_before == history_tokens(msgs, count)  # закреплённый блок входит в размер истории
        assert res.messages[1] in msgs

    def test_pinned_tool_like_message_between_exchanges_survives(self):
        pinned = Message(ROLE_SYSTEM, PINNED_HEADER + "\n- k: v")
        msgs = history(10)
        msgs.insert(6, pinned)
        res = compact_history(msgs, CFG, count_tokens=count)
        assert pinned in res.messages

    def test_summary_strategy_uses_task_aware_prompt(self):
        summarizer = CountingSummarizer("Заказ A-17: статус доставлен")
        res = compact_history(history(10), CFG, count_tokens=count, summarize_fn=summarizer, task="Оформи возврат")
        assert res.replacements and all(r.strategy == STRATEGY_SUMMARY for r in res.replacements)
        assert len(summarizer.prompts) == len(res.replacements)
        assert all("Оформи возврат" in p and "find_order" in p for p in summarizer.prompts)
        first = res.messages[res.replacements[0].index].content
        assert first == render_compacted(STRATEGY_SUMMARY, "find_order", 1000, "Заказ A-17: статус доставлен")

    @pytest.mark.parametrize("bad", ["", "   ", "y" * 5000], ids=["empty", "blank", "longer_than_original"])
    def test_bad_summary_falls_back_to_clear(self, bad):
        res = compact_history(history(10), CFG, count_tokens=count, summarize_fn=CountingSummarizer(bad))
        assert res.replacements and all(r.strategy == STRATEGY_CLEAR for r in res.replacements)
        assert res.tokens_after <= CFG.target_tokens

    def test_summarizer_exception_does_not_break_compaction(self):
        def boom(prompt: str) -> str:
            raise RuntimeError("модель сводки недоступна")

        res = compact_history(history(10), CFG, count_tokens=count, summarize_fn=boom)
        assert res.triggered and all(r.strategy == STRATEGY_CLEAR for r in res.replacements)
        assert check_pairing(res.messages) == ()

    def test_offload_big_results_with_reference(self):
        store = InMemoryArtifactStore()
        msgs = history(6, size=2000)
        res = compact_history(msgs, CFG, count_tokens=count, store=store)
        assert res.replacements and all(r.strategy == STRATEGY_OFFLOAD for r in res.replacements)
        for r in res.replacements:
            assert r.ref and f"ref={r.ref}" in res.messages[r.index].content
            assert store.get(r.ref) == msgs[r.index].content  # оригинал сохранён целиком
        assert len(store) == len(res.replacements)

    def test_offload_with_summarizer_puts_summary_in_body(self):
        store = InMemoryArtifactStore()
        res = compact_history(
            history(6, size=2000), CFG, count_tokens=count, store=store, summarize_fn=CountingSummarizer("Сводка X")
        )
        first = res.replacements[0]
        assert res.messages[first.index].content == render_compacted(
            STRATEGY_OFFLOAD, "find_order", 2000, "Сводка X", ref=first.ref
        )

    def test_mixed_sizes_choose_strategy_per_result(self):
        msgs = [Message(ROLE_USER, "задача")]
        for i, size in enumerate([2000, 800, 100, 2000, 900, 900], start=1):
            msgs += [call(n=i), result(body(i, size))]
        cfg = CompactionConfig(trigger_tokens=3000, target_tokens=500, keep_last_steps=1, min_replace_tokens=300, offload_min_tokens=1500)
        res = compact_history(msgs, cfg, count_tokens=count, summarize_fn=CountingSummarizer(), store=InMemoryArtifactStore())
        by_index = {r.index: r.strategy for r in res.replacements}
        assert by_index == {2: STRATEGY_OFFLOAD, 4: STRATEGY_SUMMARY, 8: STRATEGY_OFFLOAD, 10: STRATEGY_SUMMARY}

    def test_already_compacted_results_are_skipped(self):
        stub = render_compacted(STRATEGY_CLEAR, "find_order", 1000, "Н" * 400)  # заглушка длиннее min_replace_tokens
        msgs = [Message(ROLE_USER, "задача")]
        for i in range(1, 11):
            msgs += [call(n=i), result(stub if i <= 3 else body(i, 1000))]
        summarizer = CountingSummarizer()
        res = compact_history(msgs, CFG, count_tokens=count, summarize_fn=summarizer)
        assert all(r.index not in (2, 4, 6) for r in res.replacements)
        assert all(res.messages[i].content == stub for i in (2, 4, 6))

    def test_replacement_that_does_not_save_tokens_is_not_applied(self):
        cfg = CompactionConfig(trigger_tokens=100, target_tokens=50, keep_last_steps=0, min_replace_tokens=0, preview_chars=500)
        msgs = [Message(ROLE_USER, "t" * 200), call(n=1), result("коротко")]
        res = compact_history(msgs, cfg, count_tokens=count)
        assert res.replacements == () and res.messages == tuple(msgs)

    def test_input_is_not_mutated(self):
        msgs = history(10)
        snapshot = list(msgs)
        compact_history(msgs, CFG, count_tokens=count)
        assert msgs == snapshot

    def test_tokens_saved_matches_replacements(self):
        res = compact_history(history(10), CFG, count_tokens=count, summarize_fn=CountingSummarizer())
        assert res.tokens_saved == sum(r.tokens_before - r.tokens_after for r in res.replacements)
        assert res.tokens_after == history_tokens(res.messages, count)


# ---------------------------------------------------------------- хранилище артефактов


@pytest.mark.unit
class TestArtifactStore:
    def test_put_get_roundtrip_and_ref_format(self):
        store = InMemoryArtifactStore()
        ref = store.put("оригинал")
        assert ref.startswith("art-") and len(ref) == len("art-") + 8
        assert store.get(ref) == "оригинал"

    def test_same_content_same_ref_no_duplicates(self):
        store = InMemoryArtifactStore()
        assert store.put("текст") == store.put("текст")
        assert len(store) == 1
        assert store.put("другой") != store.put("текст")
        assert len(store) == 2

    def test_unknown_ref_raises_key_error(self):
        with pytest.raises(KeyError):
            InMemoryArtifactStore().get("art-00000000")

    def test_artifact_tool_returns_original(self):
        store = InMemoryArtifactStore()
        ref = store.put("полный JSON заказа")
        tool = make_artifact_tool(store)
        assert tool({"ref": ref}) == "полный JSON заказа"

    def test_artifact_tool_errors_propagate(self):
        tool = make_artifact_tool(InMemoryArtifactStore())
        with pytest.raises(KeyError):
            tool({"ref": "art-ffffffff"})
        with pytest.raises(KeyError):
            tool({})


# ---------------------------------------------------------------- CompactingModel


def run_steps(model: CompactingModel, steps: int, size: int = 1000):
    """Имитация цикла: на каждом шаге модели отдают всю накопленную историю."""
    full = history(0)
    views = []
    for i in range(1, steps + 1):
        model.decide(tuple(full))
        views.append(model.last_result.messages)
        full += [call(order=f"A-{i}"), result(body(i, size))]
    return full, views


@pytest.mark.unit
class TestCompactingModel:
    def test_inner_sees_compacted_view_and_returns_its_turn(self):
        inner = RecordingModel([ModelTurn(final_answer="ответ")])
        model = CompactingModel(inner, CFG, count_tokens=count)
        full = history(10)
        turn = model.decide(tuple(full))
        assert turn.final_answer == "ответ"
        seen = inner.seen[0]
        assert history_tokens(seen, count) <= CFG.target_tokens
        assert any(is_compacted_message(m) for m in seen)
        assert len(seen) == len(full)

    def test_below_threshold_passes_history_unchanged(self):
        inner = RecordingModel()
        model = CompactingModel(inner, CFG, count_tokens=count)
        full = history(2)
        model.decide(tuple(full))
        assert inner.seen[0] == tuple(full)
        assert model.stats.calls == 1 and model.stats.compactions == 0 and model.stats.tokens_saved == 0

    def test_stats_accumulate_over_run(self):
        model = CompactingModel(RecordingModel(), CFG, count_tokens=count)
        run_steps(model, 14)
        st = model.stats
        assert st.calls == 14 and 0 < st.compactions < 14
        assert st.tokens_saved == st.tokens_before - st.tokens_after > 0
        assert st.replaced > 0 and st.offloaded == 0

    def test_every_view_respects_budget_after_trigger(self):
        model = CompactingModel(RecordingModel(), CFG, count_tokens=count)
        full, views = run_steps(model, 20)
        # без компакции 21-й запрос весил бы ~21 тысячу токенов; со сжатием он не выходит за ~6-7 тысяч:
        # окно из последних шагов дословно + по короткой заглушке на каждый старый шаг
        assert max(history_tokens(v, count) for v in views) < history_tokens(full, count) / 2.5

    def test_summaries_are_computed_once_per_result(self):
        summarizer = CountingSummarizer()
        model = CompactingModel(RecordingModel(), CFG, count_tokens=count, summarize_fn=summarizer)
        run_steps(model, 14)
        # каждый старый результат уникален: число вызовов сводки = числу разных заменённых результатов, а не сумме по шагам
        assert len(summarizer.prompts) == len(set(summarizer.prompts))
        assert len(summarizer.prompts) < model.stats.replaced

    def test_already_compacted_prefix_is_stable_between_steps(self):
        model = CompactingModel(RecordingModel(), CFG, count_tokens=count, summarize_fn=CountingSummarizer())
        _, views = run_steps(model, 14)
        for prev, nxt in zip(views, views[1:]):
            for i, msg in enumerate(prev):
                if is_compacted_message(msg):
                    assert nxt[i] == msg, "заменённое на предыдущем шаге не должно меняться: ломает кэш префикса"

    def test_offload_stats_and_store(self):
        store = InMemoryArtifactStore()
        model = CompactingModel(RecordingModel(), CFG, count_tokens=count, store=store)
        run_steps(model, 10, size=2000)
        assert model.stats.offloaded > 0 and len(store) > 0

    def test_full_history_is_not_modified(self):
        model = CompactingModel(RecordingModel(), CFG, count_tokens=count)
        full, _ = run_steps(model, 12)
        assert not any(is_compacted_message(m) for m in full)
        assert check_pairing(full) == ()

    def test_composition_with_pinned_context_model(self):
        probe = PinnedContextModel(RecordingModel(), lambda: AgentState("r", "u", "s"))
        fact = PinnedFact("delivery_address", "Москва, Тверская 1", SOURCE_USER_CONFIRMED, datetime(2026, 3, 10, tzinfo=timezone.utc), 4)
        state = AgentState("r", "u", "s").pin(fact)
        inner = RecordingModel()
        model = PinnedContextModel(CompactingModel(inner, CFG, count_tokens=count), lambda: state)
        full = tuple(history(10))
        if probe.decide(full[:2]) is None:
            pytest.skip("сначала выполните задание урока 4.1: PinnedContextModel в app/agents/agent_state.py")
        model.decide(full)
        view = inner.seen[-1]
        pinned = [m for m in view if m.content.startswith(PINNED_HEADER)]
        assert len(pinned) == 1 and "Тверская 1" in pinned[0].content
        assert any(is_compacted_message(m) for m in view)
        assert check_pairing(view) == ()
        assert not any(m.content.startswith(PINNED_HEADER) for m in full)

    def test_with_real_loop(self):
        probe = run_agent(RecordingModel([ModelTurn(final_answer="x")]), {}, "t")
        if probe is None:
            pytest.skip("сначала выполните задание урока 1.1: run_agent в app/agents/loop.py")
        turns = [ModelTurn(tool_call=ToolCall("find_order", {"n": i})) for i in range(1, 11)] + [
            ModelTurn(final_answer="Возврат оформлен")
        ]
        inner = RecordingModel(turns)
        model = CompactingModel(inner, CFG, count_tokens=count)
        out = run_agent(model, {"find_order": lambda a: body(int(a["n"]), 1000)}, "Оформи возврат", max_steps=12)
        assert out.ok and out.steps == 11
        # цикл хранит ПОЛНУЮ историю: ничего не сжато, пары целы
        assert not any(is_compacted_message(m) for m in out.messages)
        assert check_pairing(out.messages) == ()
        # а модели на поздних шагах показывали сжатый вид, и он тоже парный
        last = inner.seen[-1]
        assert any(is_compacted_message(m) for m in last) and check_pairing(last) == ()
        assert history_tokens(last, count) < history_tokens(out.messages, count)
        assert model.stats.tokens_saved > 0


# ---------------------------------------------------------------- бюджеты курса 4


class StubAllocator:
    def __init__(self, budgets):
        self._budgets = budgets

    def allocate_category_budgets(self):
        return dict(self._budgets)


@pytest.mark.unit
class TestBudgets:
    def test_history_budget_default_category(self):
        alloc = StubAllocator({BudgetCategory.SESSION_HISTORY: 18_000, BudgetCategory.USER_MESSAGE: 5_000})
        assert history_budget(alloc) == 18_000
        assert history_budget(alloc, BudgetCategory.USER_MESSAGE) == 5_000

    def test_history_budget_missing_or_zero_category(self):
        with pytest.raises(ValueError):
            history_budget(StubAllocator({BudgetCategory.USER_MESSAGE: 10}))
        with pytest.raises(ValueError):
            history_budget(StubAllocator({BudgetCategory.SESSION_HISTORY: 0}))

    def test_config_from_budget(self):
        cfg = config_from_budget(10_000)
        assert (cfg.trigger_tokens, cfg.target_tokens) == (10_000, 7_000)
        cfg2 = config_from_budget(10_000, target_ratio=0.5, keep_last_steps=1, offload_min_tokens=900)
        assert (cfg2.target_tokens, cfg2.keep_last_steps, cfg2.offload_min_tokens) == (5_000, 1, 900)

    @pytest.mark.parametrize("budget,ratio", [(0, 0.7), (-5, 0.7), (1000, 0.0), (1000, 1.5)])
    def test_config_from_budget_rejects_bad_input(self, budget, ratio):
        with pytest.raises(ValueError):
            config_from_budget(budget, target_ratio=ratio)

    def test_with_real_allocator(self):
        try:
            alloc = TokenBudgetAllocator(100_000)
            budget = history_budget(alloc)
        except (AttributeError, TypeError):
            pytest.skip("сначала выполните задание урока 6.1 курса 4: TokenBudgetAllocator")
        assert budget == int(0.15 * (100_000 - 1024))
        assert config_from_budget(budget).trigger_tokens == budget


# ---------------------------------------------------------------- квадратичный рост


@pytest.mark.unit
class TestCostGrowth:
    def test_story_numbers(self):
        # 6000 токенов базы, по 4500 токенов на каждый обмен, 15 шагов
        assert cumulative_input_tokens(15, base_tokens=6000, step_tokens=4500) == 562_500
        assert cumulative_input_tokens(1, base_tokens=6000, step_tokens=4500) == 6000
        assert cumulative_input_tokens(0, base_tokens=6000, step_tokens=4500) == 0

    def test_matches_brute_force(self):
        for n in range(0, 12):
            expected = sum(7 + 13 * (k - 1) for k in range(1, n + 1))
            assert cumulative_input_tokens(n, base_tokens=7, step_tokens=13) == expected

    def test_growth_is_quadratic_not_linear(self):
        c10 = cumulative_input_tokens(10, base_tokens=0, step_tokens=1000)
        c20 = cumulative_input_tokens(20, base_tokens=0, step_tokens=1000)
        assert c20 / c10 > 3.5  # вдвое больше шагов -> почти вчетверо дороже

    def test_returns_int(self):
        assert isinstance(cumulative_input_tokens(7, base_tokens=1, step_tokens=1), int)

    @pytest.mark.parametrize("kwargs", [{"steps": -1}, {"base_tokens": -1}, {"step_tokens": -1}])
    def test_invalid_arguments(self, kwargs):
        args = {"steps": 5, "base_tokens": 1, "step_tokens": 1, **kwargs}
        steps = args.pop("steps")
        with pytest.raises(ValueError):
            cumulative_input_tokens(steps, **args)

    @pytest.mark.parametrize(
        "steps,expected",
        [(5, 70_750), (10, 173_250), (15, 282_000), (30, 645_750)],
    )
    def test_compacted_values(self, steps, expected):
        got = cumulative_input_tokens_compacted(
            steps, base_tokens=6000, step_tokens=4500, keep_last_steps=3, stub_tokens=250
        )
        assert got == expected

    def test_compacted_equals_plain_when_window_covers_run(self):
        plain = cumulative_input_tokens(4, base_tokens=100, step_tokens=50)
        assert cumulative_input_tokens_compacted(4, base_tokens=100, step_tokens=50, keep_last_steps=3, stub_tokens=5) == plain

    def test_compacted_equals_plain_when_stub_equals_step(self):
        plain = cumulative_input_tokens(12, base_tokens=100, step_tokens=50)
        assert cumulative_input_tokens_compacted(12, base_tokens=100, step_tokens=50, keep_last_steps=2, stub_tokens=50) == plain

    def test_compacted_grows_slower(self):
        kw = dict(base_tokens=6000, step_tokens=4500, keep_last_steps=3, stub_tokens=250)
        c15 = cumulative_input_tokens_compacted(15, **kw)
        c30 = cumulative_input_tokens_compacted(30, **kw)
        p15 = cumulative_input_tokens(15, base_tokens=6000, step_tokens=4500)
        p30 = cumulative_input_tokens(30, base_tokens=6000, step_tokens=4500)
        assert c15 < p15 and c30 < p30
        assert p30 / c30 > p15 / c15  # выигрыш растёт с длиной прогона

    def test_compacted_invalid_arguments(self):
        with pytest.raises(ValueError):
            cumulative_input_tokens_compacted(5, base_tokens=1, step_tokens=1, keep_last_steps=-1, stub_tokens=1)
        with pytest.raises(ValueError):
            cumulative_input_tokens_compacted(5, base_tokens=1, step_tokens=1, keep_last_steps=1, stub_tokens=-1)
        with pytest.raises(ValueError):
            cumulative_input_tokens_compacted(-1, base_tokens=1, step_tokens=1, keep_last_steps=1, stub_tokens=1)
