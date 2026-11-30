from __future__ import annotations

import asyncio
import threading
from typing import Any, Callable

import pytest
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.agents.loop import Observation, ToolCall, UnknownAgentToolError
from app.agents.tool_executor import (
    DEFAULT_TRUNCATION_HINT,
    ERROR_BAD_RESULT,
    ERROR_BLOCKED,
    ERROR_CRASHED,
    ERROR_INVALID_ARGUMENTS,
    ERROR_REJECTED,
    ERROR_TIMEOUT,
    ERROR_UNAVAILABLE,
    ERROR_UNKNOWN_TOOL,
    SEVERITY_FATAL,
    SEVERITY_FIXABLE,
    TRUNCATION_MARKER,
    FatalToolError,
    GuardVerdict,
    ToolCallFailed,
    ToolExecutor,
    ToolInputError,
    ToolUnavailableError,
    classify_error,
    clip_to_tokens,
    normalize_text,
    truncation_note,
)
from app.agents.tool_registry import ToolArgumentsError, ToolResultError, ToolSpec


# --------------------------------------------------------------------------
# Вспомогательные объекты. Тесты не используют TODO-функции других уроков:
# счётчик токенов, каталог и часы — свои.
# --------------------------------------------------------------------------


class WordCounter:
    """Один токен = одно слово (последовательность без пробелов). Монотонный и детерминированный."""

    def count(self, text: str) -> int:
        return len(text.split())


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SearchArgs(Strict):
    query: str = Field(min_length=3, description="Поисковый запрос")
    top_k: int = Field(default=5, ge=1, le=10, description="Сколько результатов вернуть")


class FakeCatalog:
    """Минимальный каталог с интерфейсом ToolCatalog: проверка аргументов по Pydantic-модели, вызов функции."""

    def __init__(self) -> None:
        self._tools: dict[str, tuple[ToolSpec, Callable[[Any], Any]]] = {}

    def add(self, name: str, fn: Callable[[Any], Any], args_model: type[BaseModel] = SearchArgs) -> FakeCatalog:
        spec = ToolSpec(name, "Тестовый инструмент: ищет данные. Для записи не годится.", args_model)
        self._tools[name] = (spec, fn)
        return self

    def names(self) -> tuple[str, ...]:
        return tuple(self._tools)

    def spec(self, name: str) -> ToolSpec:
        if name not in self._tools:
            raise UnknownAgentToolError(name)
        return self._tools[name][0]

    def validate(self, name: str, arguments: Any) -> BaseModel:
        spec = self.spec(name)
        try:
            return spec.args_model.model_validate(dict(arguments))
        except ValidationError as exc:
            errors = [f"{'.'.join(str(p) for p in e['loc']) or '$'}: {e['msg']}" for e in exc.errors()]
            raise ToolArgumentsError(name, errors) from None

    def call(self, name: str, arguments: Any) -> Any:
        parsed = self.validate(name, arguments)
        return self._tools[name][1](parsed)


class StepClock:
    """Часы, которые возвращают заданные значения по очереди и считают обращения."""

    def __init__(self, *values: float) -> None:
        self._values = list(values)
        self.calls = 0

    def __call__(self) -> float:
        value = self._values[min(self.calls, len(self._values) - 1)]
        self.calls += 1
        return value


def ok_tool(args: Any) -> str:
    return f"найдено по запросу {args.query}: 3 страницы"


def make_executor(fn: Callable[[Any], Any] = ok_tool, **kw: Any) -> ToolExecutor:
    kw.setdefault("counter", WordCounter())
    catalog = kw.pop("catalog", None) or FakeCatalog().add("search", fn)
    return ToolExecutor(catalog, **kw)


def call(name: str = "search", **arguments: Any) -> ToolCall:
    return ToolCall(name, arguments or {"query": "возврат денег"})


# --------------------------------------------------------------------------
# Классификация ошибок
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestClassifyError:
    def test_invalid_arguments_is_fixable(self):
        exc = ToolArgumentsError("search", ["query: слишком короткий"])
        info = classify_error(exc)
        assert info.kind == ERROR_INVALID_ARGUMENTS
        assert info.severity == SEVERITY_FIXABLE
        assert info.message == str(exc)
        assert not info.fatal

    def test_unknown_tool_is_fixable_and_names_tool(self):
        info = classify_error(UnknownAgentToolError("crm_delete"))
        assert info.kind == ERROR_UNKNOWN_TOOL
        assert info.severity == SEVERITY_FIXABLE
        assert "crm_delete" in info.message

    def test_tool_input_error_is_fixable(self):
        info = classify_error(ToolInputError("Заказ ORD-9 не найден, проверьте номер"))
        assert info.kind == ERROR_REJECTED
        assert info.severity == SEVERITY_FIXABLE
        assert info.message == "Заказ ORD-9 не найден, проверьте номер"

    def test_timeout_is_fatal_even_though_it_is_oserror(self):
        info = classify_error(TimeoutError("нет ответа за 2 с"))
        assert info.kind == ERROR_TIMEOUT
        assert info.severity == SEVERITY_FATAL
        assert info.fatal
        assert "нет ответа за 2 с" in info.detail

    def test_asyncio_timeout_is_timeout(self):
        assert classify_error(asyncio.TimeoutError()).kind == ERROR_TIMEOUT

    @pytest.mark.parametrize("exc", [ToolUnavailableError("503"), ConnectionError("refused")])
    def test_unavailable_is_fatal(self, exc: Exception):
        info = classify_error(exc)
        assert info.kind == ERROR_UNAVAILABLE
        assert info.severity == SEVERITY_FATAL
        assert type(exc).__name__ in info.detail

    def test_bad_result_is_fatal(self):
        info = classify_error(ToolResultError("search", ["key: Field required"]))
        assert info.kind == ERROR_BAD_RESULT
        assert info.severity == SEVERITY_FATAL

    def test_unexpected_exception_does_not_leak_text_to_model(self):
        info = classify_error(RuntimeError("password=hunter2 host=10.0.0.5"))
        assert info.kind == ERROR_CRASHED
        assert info.severity == SEVERITY_FATAL
        assert "RuntimeError" in info.message
        assert "hunter2" not in info.message and "10.0.0.5" not in info.message
        assert "hunter2" in info.detail and "RuntimeError" in info.detail

    def test_plain_value_error_is_not_fixable(self):
        # Только ToolInputError означает «модель может исправить»; обычный ValueError — баг инструмента
        assert classify_error(ValueError("boom")).severity == SEVERITY_FATAL


# --------------------------------------------------------------------------
# Нормализация и сокращение по токенам
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestNormalizeText:
    def test_line_endings_and_trailing_spaces(self):
        assert normalize_text("a  \r\nb\t\rc") == "a\nb\nc"

    def test_collapses_blank_lines_to_one(self):
        assert normalize_text("a\n\n\n\n\nb") == "a\n\nb"

    def test_two_newlines_kept(self):
        assert normalize_text("a\n\nb") == "a\n\nb"

    def test_strips_edges(self):
        assert normalize_text("\n\n  текст  \n\n") == "текст"

    def test_inner_spaces_untouched(self):
        assert normalize_text("a  b") == "a  b"

    def test_empty(self):
        assert normalize_text("") == ""


@pytest.mark.unit
class TestClipToTokens:
    def test_short_text_unchanged(self):
        result = clip_to_tokens("один два три", WordCounter(), 10)
        assert result.text == "один два три"
        assert result.truncated is False
        assert result.original_tokens == result.returned_tokens == 3

    def test_exactly_at_limit_unchanged(self):
        result = clip_to_tokens("а б в", WordCounter(), 3)
        assert result.truncated is False and result.text == "а б в"

    def test_empty_text(self):
        result = clip_to_tokens("", WordCounter(), 5)
        assert result.text == "" and result.truncated is False and result.original_tokens == 0

    def test_long_text_fits_budget_and_has_marker(self):
        counter = WordCounter()
        text = " ".join(f"слово{i}" for i in range(200))
        result = clip_to_tokens(text, counter, 50)
        assert result.truncated is True
        assert counter.count(result.text) <= 50
        assert result.returned_tokens == counter.count(result.text)
        assert result.original_tokens == 200
        assert TRUNCATION_MARKER in result.text
        assert DEFAULT_TRUNCATION_HINT in result.text
        assert "200" in result.text
        assert result.text.startswith("слово0 слово1 ")

    def test_fills_budget_exactly(self):
        counter = WordCounter()
        words = [f"w{i}" for i in range(100)]
        text = " ".join(words)
        note_tokens = counter.count(truncation_note(100))
        result = clip_to_tokens(text, counter, 20)
        keep = 20 - note_tokens
        assert result.text.startswith(" ".join(words[:keep]) + "\n\n" + TRUNCATION_MARKER)
        assert result.returned_tokens == 20

    def test_custom_hint(self):
        text = " ".join(["x"] * 100)
        result = clip_to_tokens(text, WordCounter(), 40, hint="Укажите номер заказа.")
        assert "Укажите номер заказа." in result.text
        assert DEFAULT_TRUNCATION_HINT not in result.text

    def test_budget_smaller_than_note_raises(self):
        text = " ".join(["x"] * 100)
        with pytest.raises(ValueError):
            clip_to_tokens(text, WordCounter(), 3)

    def test_short_text_with_tiny_budget_is_fine(self):
        assert clip_to_tokens("да", WordCounter(), 1).text == "да"

    def test_non_positive_budget_raises(self):
        with pytest.raises(ValueError):
            clip_to_tokens("текст", WordCounter(), 0)

    def test_character_counter_respects_budget(self):
        class CharsCounter:
            def count(self, text: str) -> int:
                return -(-len(text) // 4)

        counter = CharsCounter()
        result = clip_to_tokens("а" * 5000, counter, 300)
        assert result.truncated
        assert counter.count(result.text) <= 300
        # заполнено почти до предела: от бюджета не отброшено больше одного токена
        assert counter.count(result.text) >= 299


# --------------------------------------------------------------------------
# Один вызов
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestExecuteDetailed:
    def test_success(self):
        clock = StepClock(10.0, 10.5)
        executor = make_executor(clock=clock)
        outcome = executor.execute_detailed(call())
        assert outcome.ok and not outcome.fatal
        assert outcome.observation == Observation("search", "найдено по запросу возврат денег: 3 страницы", False)
        record = outcome.record
        assert record.ok and record.tool == "search"
        assert record.error_kind == "" and record.severity == ""
        assert record.latency_s == pytest.approx(0.5)
        assert record.original_tokens == record.returned_tokens == 7
        assert record.truncated is False
        assert clock.calls == 2

    def test_clock_called_twice_on_error_path_too(self):
        clock = StepClock(1.0, 4.0)
        executor = make_executor(clock=clock)
        outcome = executor.execute_detailed(ToolCall("nope", {}))
        assert not outcome.ok
        assert clock.calls == 2
        assert outcome.record.latency_s == pytest.approx(3.0)

    def test_negative_latency_is_clamped(self):
        executor = make_executor(clock=StepClock(5.0, 4.0))
        assert executor.execute_detailed(call()).record.latency_s == 0.0

    def test_unknown_tool_lists_available(self):
        calls = []
        catalog = FakeCatalog().add("search", lambda a: calls.append(a) or "x").add("get_order", lambda a: "y")
        executor = make_executor(catalog=catalog)
        outcome = executor.execute_detailed(ToolCall("delete_all", {}))
        assert outcome.observation.is_error
        assert outcome.record.error_kind == ERROR_UNKNOWN_TOOL
        assert outcome.record.severity == SEVERITY_FIXABLE
        assert "delete_all" in outcome.observation.content
        assert "search" in outcome.observation.content and "get_order" in outcome.observation.content
        assert calls == []

    def test_invalid_arguments_do_not_reach_tool(self):
        calls = []
        executor = make_executor(lambda a: calls.append(a) or "x")
        outcome = executor.execute_detailed(ToolCall("search", {"query": "ab", "extra": 1}))
        assert calls == []
        assert outcome.observation.is_error and outcome.observation.tool_name == "search"
        assert outcome.record.error_kind == ERROR_INVALID_ARGUMENTS
        assert outcome.record.severity == SEVERITY_FIXABLE
        assert not outcome.fatal
        assert "search" in outcome.observation.content
        assert "Не повторяйте" not in outcome.observation.content

    def test_tool_input_error_is_fixable_observation(self):
        def tool(args: Any) -> str:
            raise ToolInputError("Заказ ORD-9 не найден, проверьте номер")

        outcome = make_executor(tool).execute_detailed(call())
        assert outcome.observation.is_error
        assert "Заказ ORD-9 не найден" in outcome.observation.content
        assert outcome.record.error_kind == ERROR_REJECTED and not outcome.fatal

    def test_crash_is_fatal_and_hides_exception_text(self):
        def tool(args: Any) -> str:
            raise RuntimeError("password=hunter2")

        executor = make_executor(tool)
        outcome = executor.execute_detailed(call())
        assert outcome.fatal and outcome.observation.is_error
        assert outcome.record.error_kind == ERROR_CRASHED
        assert "hunter2" not in outcome.observation.content
        assert "RuntimeError" in outcome.observation.content
        assert "Не повторяйте" in outcome.observation.content
        assert "hunter2" in outcome.record.detail
        assert executor.has_fatal

    def test_bad_result_is_fatal(self):
        def tool(args: Any) -> str:
            raise ToolResultError("search", ["key: Field required"])

        outcome = make_executor(tool).execute_detailed(call())
        assert outcome.record.error_kind == ERROR_BAD_RESULT and outcome.fatal

    def test_tool_returning_non_string_is_stringified(self):
        outcome = make_executor(lambda a: {"found": 3}).execute_detailed(call())
        assert outcome.ok and outcome.observation.content == "{'found': 3}"

    def test_empty_result_is_not_an_error(self):
        outcome = make_executor(lambda a: "").execute_detailed(call())
        assert outcome.ok and outcome.observation.content == "" and not outcome.observation.is_error

    def test_result_is_normalized(self):
        outcome = make_executor(lambda a: "  строка 1 \r\n\r\n\r\n\r\nстрока 2\n").execute_detailed(call())
        assert outcome.observation.content == "строка 1\n\nстрока 2"

    def test_large_result_is_clipped_with_hint(self):
        big = " ".join(f"стр{i}" for i in range(500))
        executor = make_executor(lambda a: big, max_result_tokens=40, truncation_hints={"search": "Добавьте номер заказа."})
        outcome = executor.execute_detailed(call())
        assert outcome.ok and not outcome.observation.is_error
        content = outcome.observation.content
        assert WordCounter().count(content) <= 40
        assert TRUNCATION_MARKER in content and "Добавьте номер заказа." in content
        record = outcome.record
        assert record.truncated and record.original_tokens == 500 and record.returned_tokens <= 40

    def test_budget_smaller_than_note_is_fatal_not_exception(self):
        big = " ".join(["слово"] * 100)
        outcome = make_executor(lambda a: big, max_result_tokens=3).execute_detailed(call())
        assert outcome.fatal and outcome.observation.is_error
        assert outcome.record.error_kind == ERROR_CRASHED

    def test_small_result_not_marked_truncated(self):
        outcome = make_executor(max_result_tokens=40).execute_detailed(call())
        assert not outcome.record.truncated and TRUNCATION_MARKER not in outcome.observation.content

    def test_arguments_in_record_are_a_copy(self):
        arguments = {"query": "возврат денег"}
        record = make_executor().execute_detailed(ToolCall("search", arguments)).record
        arguments["query"] = "другое"
        assert record.arguments == {"query": "возврат денег"}

    def test_errors_do_not_count_tokens(self):
        record = make_executor().execute_detailed(ToolCall("nope", {})).record
        assert record.original_tokens == 0 and record.returned_tokens == 0 and not record.truncated

    def test_execute_returns_the_same_observation(self):
        executor = make_executor()
        observation = executor.execute(call())
        assert isinstance(observation, Observation)
        assert observation == Observation("search", "найдено по запросу возврат денег: 3 страницы", False)
        bad = executor.execute(ToolCall("nope", {}))
        assert bad.is_error


# --------------------------------------------------------------------------
# Таймауты
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestTimeouts:
    def test_injected_runner_timeout_becomes_fatal_observation(self):
        seen: list[float] = []

        def runner(fn: Callable[[], Any], timeout_s: float) -> Any:
            seen.append(timeout_s)
            raise TimeoutError("вышло время")

        executor = make_executor(timeout_runner=runner, timeout_s=7.0)
        outcome = executor.execute_detailed(call())
        assert seen == [7.0]
        assert outcome.fatal and outcome.record.error_kind == ERROR_TIMEOUT
        assert outcome.observation.is_error
        assert "Не повторяйте" in outcome.observation.content

    def test_per_tool_timeout_overrides_default(self):
        seen: list[float] = []

        def runner(fn: Callable[[], Any], timeout_s: float) -> Any:
            seen.append(timeout_s)
            return fn()

        catalog = FakeCatalog().add("search", ok_tool).add("get_page", ok_tool)
        executor = make_executor(catalog=catalog, timeout_runner=runner, timeout_s=5.0, tool_timeouts={"get_page": 30.0})
        executor.execute_detailed(call("search"))
        executor.execute_detailed(call("get_page"))
        assert seen == [5.0, 30.0]

    def test_runner_not_used_when_arguments_invalid(self):
        seen: list[float] = []

        def runner(fn: Callable[[], Any], timeout_s: float) -> Any:
            seen.append(timeout_s)
            return fn()

        make_executor(timeout_runner=runner).execute_detailed(ToolCall("search", {"query": "x"}))
        make_executor(timeout_runner=runner).execute_detailed(ToolCall("nope", {}))
        assert seen == []

    def test_default_runner_stops_waiting_for_hung_tool(self):
        # Инструмент «зависает» на Event до конца теста: исход не зависит от скорости машины.
        hang = threading.Event()
        try:
            executor = make_executor(lambda a: hang.wait(30) and "поздно", timeout_s=0.05)
            outcome = executor.execute_detailed(call())
        finally:
            hang.set()
        assert outcome.fatal and outcome.record.error_kind == ERROR_TIMEOUT

    def test_default_runner_passes_result_through(self):
        assert make_executor(timeout_s=5.0).execute_detailed(call()).ok


# --------------------------------------------------------------------------
# Guard «до вызова» — точка расширения урока 2.3
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestGuards:
    def test_guard_blocks_call(self):
        calls = []
        executor = make_executor(lambda a: calls.append(a) or "x")
        executor.add_guard(lambda c, s: GuardVerdict.deny("Для этого действия нужно подтверждение клиента"))
        outcome = executor.execute_detailed(call())
        assert calls == []
        assert outcome.observation.is_error
        assert "нужно подтверждение клиента" in outcome.observation.content
        assert outcome.record.error_kind == ERROR_BLOCKED
        assert outcome.record.severity == SEVERITY_FIXABLE

    def test_fatal_denial(self):
        executor = make_executor(guards=[lambda c, s: GuardVerdict.deny("Нет прав", fatal=True)])
        outcome = executor.execute_detailed(call())
        assert outcome.fatal and outcome.record.error_kind == ERROR_BLOCKED

    def test_guard_receives_call_and_spec(self):
        seen: list[tuple[ToolCall, ToolSpec]] = []

        def guard(c: ToolCall, s: ToolSpec) -> GuardVerdict:
            seen.append((c, s))
            return GuardVerdict.allow()

        executor = make_executor(guards=[guard])
        the_call = call()
        assert executor.execute_detailed(the_call).ok
        assert len(seen) == 1 and seen[0][0] is the_call and seen[0][1].name == "search"

    def test_guards_run_in_order_and_stop_at_first_denial(self):
        order: list[str] = []

        def first(c: ToolCall, s: ToolSpec) -> GuardVerdict:
            order.append("first")
            return GuardVerdict.deny("первый")

        def second(c: ToolCall, s: ToolSpec) -> GuardVerdict:
            order.append("second")
            return GuardVerdict.allow()

        executor = make_executor(guards=[first])
        executor.add_guard(second)
        outcome = executor.execute_detailed(call())
        assert order == ["first"] and "первый" in outcome.observation.content

    def test_guard_exception_fails_closed(self):
        calls = []

        def guard(c: ToolCall, s: ToolSpec) -> GuardVerdict:
            raise KeyError("policy-db")

        executor = make_executor(lambda a: calls.append(a) or "x", guards=[guard])
        outcome = executor.execute_detailed(call())
        assert calls == []
        assert outcome.fatal and outcome.record.error_kind == ERROR_BLOCKED
        assert "policy-db" not in outcome.observation.content
        assert "policy-db" in outcome.record.detail

    def test_guard_not_called_for_unknown_tool_or_invalid_arguments(self):
        seen: list[str] = []

        def guard(c: ToolCall, s: ToolSpec) -> GuardVerdict:
            seen.append(c.name)
            return GuardVerdict.allow()

        executor = make_executor(guards=[guard])
        executor.execute_detailed(ToolCall("nope", {}))
        executor.execute_detailed(ToolCall("search", {"query": "x"}))
        assert seen == []

    def test_constructor_guards_are_copied(self):
        guards = [lambda c, s: GuardVerdict.allow()]
        executor = make_executor(guards=guards)
        guards.append(lambda c, s: GuardVerdict.deny("поздно"))
        assert executor.execute_detailed(call()).ok


# --------------------------------------------------------------------------
# Журнал записей и хук
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestRecords:
    def test_records_accumulate_in_order(self):
        executor = make_executor()
        executor.execute_detailed(call())
        executor.execute_detailed(ToolCall("nope", {}))
        records = executor.records
        assert isinstance(records, tuple) and len(records) == 2
        assert [r.ok for r in records] == [True, False]
        assert not executor.has_fatal

    def test_records_is_a_copy(self):
        executor = make_executor()
        executor.execute_detailed(call())
        snapshot = executor.records
        executor.execute_detailed(call())
        assert len(snapshot) == 1 and len(executor.records) == 2

    def test_on_record_hook_receives_record(self):
        got = []
        executor = make_executor(on_record=got.append)
        outcome = executor.execute_detailed(call())
        assert got == [outcome.record]

    def test_broken_hook_does_not_break_call(self):
        def hook(record: Any) -> None:
            raise RuntimeError("sink down")

        executor = make_executor(on_record=hook)
        outcome = executor.execute_detailed(call())
        assert outcome.ok and len(executor.records) == 1

    def test_record_to_dict_is_json_friendly(self):
        record = make_executor().execute_detailed(call()).record
        data = record.to_dict()
        assert data["tool"] == "search" and data["ok"] is True and data["arguments"] == {"query": "возврат денег"}

    def test_raise_if_fatal(self):
        def tool(args: Any) -> str:
            raise RuntimeError("x")

        outcome = make_executor(tool).execute_detailed(call())
        with pytest.raises(FatalToolError):
            outcome.raise_if_fatal()
        make_executor().execute_detailed(call()).raise_if_fatal()


@pytest.mark.unit
class TestConstructor:
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"max_result_tokens": 0},
            {"timeout_s": 0},
            {"timeout_s": -1.0},
            {"max_concurrency": 0},
            {"tool_timeouts": {"search": 0}},
        ],
    )
    def test_invalid_parameters(self, kwargs: dict[str, Any]):
        with pytest.raises(ValueError):
            make_executor(**kwargs)


# --------------------------------------------------------------------------
# Адаптер к циклу из loop.py
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestAsTools:
    def make(self) -> ToolExecutor:
        def broken(args: Any) -> str:
            raise RuntimeError("boom")

        catalog = FakeCatalog().add("search", ok_tool).add("get_order", ok_tool).add("flaky", broken)
        return make_executor(catalog=catalog)

    def test_keys_follow_catalog_order(self):
        assert list(self.make().as_tools()) == ["search", "get_order", "flaky"]

    def test_filter_keeps_catalog_order(self):
        assert list(self.make().as_tools(["flaky", "search"])) == ["search", "flaky"]

    def test_unknown_name_in_filter(self):
        with pytest.raises(UnknownAgentToolError):
            self.make().as_tools(["search", "nope"])

    def test_success_returns_text(self):
        tools = self.make().as_tools()
        assert tools["search"]({"query": "возврат денег"}) == "найдено по запросу возврат денег: 3 страницы"

    def test_fixable_error_raises_tool_call_failed_with_text(self):
        tools = self.make().as_tools()
        with pytest.raises(ToolCallFailed) as info:
            tools["search"]({"query": "x"})
        assert not isinstance(info.value, FatalToolError)
        assert "search" in str(info.value) and ERROR_INVALID_ARGUMENTS in str(info.value)

    def test_fatal_error_raises_fatal_tool_error(self):
        tools = self.make().as_tools()
        with pytest.raises(FatalToolError) as info:
            tools["flaky"]({"query": "возврат денег"})
        assert "Не повторяйте" in str(info.value)

    def test_each_function_bound_to_its_own_name(self):
        executor = self.make()
        tools = executor.as_tools()
        tools["get_order"]({"query": "возврат денег"})
        tools["search"]({"query": "возврат денег"})
        assert [r.tool for r in executor.records] == ["get_order", "search"]

    def test_adapter_records_calls(self):
        executor = self.make()
        executor.as_tools()["search"]({"query": "возврат денег"})
        assert len(executor.records) == 1 and executor.records[0].ok


# --------------------------------------------------------------------------
# Параллельные вызовы
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestExecuteMany:
    def test_empty(self):
        assert asyncio.run(make_executor().execute_many([])) == []

    def test_results_in_call_order_not_completion_order(self):
        second_done = threading.Event()

        def tool(args: Any) -> str:
            if args.query == "первый":
                assert second_done.wait(10), "второй вызов должен выполняться параллельно с первым"
            else:
                second_done.set()
            return f"ответ на {args.query}"

        executor = make_executor(tool, timeout_s=30)
        outcomes = asyncio.run(executor.execute_many([call(query="первый"), call(query="второй")], max_concurrency=2))
        assert [o.observation.content for o in outcomes] == ["ответ на первый", "ответ на второй"]
        assert all(o.ok for o in outcomes)

    def test_one_failure_does_not_cancel_others(self):
        def tool(args: Any) -> str:
            if args.query == "плохой":
                raise RuntimeError("упал")
            return f"ответ на {args.query}"

        executor = make_executor(tool)
        calls = [call(query="первый"), call(query="плохой"), call(query="третий")]
        outcomes = asyncio.run(executor.execute_many(calls))
        assert [o.ok for o in outcomes] == [True, False, True]
        assert outcomes[1].fatal and executor.has_fatal
        assert len(executor.records) == 3

    def test_concurrency_is_limited(self):
        lock = threading.Lock()
        release = threading.Event()
        third_started = threading.Event()
        state = {"active": 0, "peak": 0, "started": 0}

        def tool(args: Any) -> str:
            with lock:
                state["active"] += 1
                state["started"] += 1
                state["peak"] = max(state["peak"], state["active"])
                if state["started"] >= 3:
                    third_started.set()
            release.wait(10)
            with lock:
                state["active"] -= 1
            return "ok"

        executor = make_executor(tool, timeout_s=30)
        calls = [call(query=f"запрос {i}") for i in range(5)]

        async def scenario() -> tuple[bool, list]:
            task = asyncio.ensure_future(executor.execute_many(calls, max_concurrency=2))
            # Отрицательная проверка с ограниченным ожиданием: третий вызов не должен начаться, пока заняты оба слота.
            started_third = await asyncio.to_thread(third_started.wait, 0.3)
            release.set()
            return started_third, await task

        started_third, outcomes = asyncio.run(scenario())
        assert started_third is False
        assert state["peak"] == 2
        assert len(outcomes) == 5 and all(o.ok for o in outcomes)

    def test_constructor_limit_is_default(self):
        lock = threading.Lock()
        state = {"active": 0, "peak": 0}

        def tool(args: Any) -> str:
            with lock:
                state["active"] += 1
                state["peak"] = max(state["peak"], state["active"])
            with lock:
                state["active"] -= 1
            return "ok"

        executor = make_executor(tool, max_concurrency=1)
        outcomes = asyncio.run(executor.execute_many([call(query=f"запрос {i}") for i in range(4)]))
        assert state["peak"] == 1 and len(outcomes) == 4

    def test_invalid_limit(self):
        with pytest.raises(ValueError):
            asyncio.run(make_executor().execute_many([call()], max_concurrency=0))


# --------------------------------------------------------------------------
# Интеграция с уроками 1.1, 1.2 и 2.1 (нужны выполненные задания этих уроков)
# --------------------------------------------------------------------------


@pytest.mark.integration
class TestWithAgentLoop:
    def test_run_agent_survives_tool_errors_and_records_them(self):
        from app.agents.loop import ModelTurn, run_agent
        from app.agents.tool_registry import AgentToolRegistry, ExecutableTool

        class ScriptedModel:
            def __init__(self, turns: list[ModelTurn]) -> None:
                self._turns = list(turns)

            def decide(self, messages: Any) -> ModelTurn:
                return self._turns.pop(0)

        def flaky(args: Any) -> str:
            raise ToolUnavailableError("503")

        registry = AgentToolRegistry(
            [
                ExecutableTool(ToolSpec("search", "Ищет страницы базы знаний. Для записи не годится.", SearchArgs), ok_tool),
                ExecutableTool(ToolSpec("flaky", "Нестабильный инструмент чтения данных клиента.", SearchArgs), flaky),
            ]
        )
        executor = ToolExecutor(registry, counter=WordCounter())
        model = ScriptedModel(
            [
                ModelTurn(tool_call=ToolCall("search", {"query": "x"})),                  # неверные аргументы
                ModelTurn(tool_call=ToolCall("search", {"query": "возврат денег"})),     # исправленный вызов
                ModelTurn(tool_call=ToolCall("flaky", {"query": "возврат денег"})),      # система недоступна
                ModelTurn(final_answer="Данных по заказу получить не удалось."),
            ]
        )
        result = run_agent(model, executor.as_tools(), "Где мой возврат?")
        assert result.ok
        assert [o.is_error for o in result.observations] == [True, False, True]
        assert [r.severity for r in executor.records] == [SEVERITY_FIXABLE, "", SEVERITY_FATAL]
        assert executor.has_fatal
