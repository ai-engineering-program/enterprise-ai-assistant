from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from app.agents.graph_guards import LoopLimits
from app.agents.loop import AgentModel, Message, ModelTurn, Observation, ToolCall
from app.agents.support_graph import NODE_AGENT, NODE_REWRITE
from app.structured.contract import GenerationRequest, LLMResponse

__all__ = [
    "KIND_LLM",
    "KIND_AGENT",
    "KIND_TOOL",
    "KINDS",
    "GOLDEN_SCHEMA_VERSION",
    "COUNTER_KEYS",
    "RULE_NODE_VISITS",
    "RULE_MODEL_CALLS",
    "RULE_TOOL_CALLS",
    "RULE_IDENTICAL_CALLS",
    "RULE_REQUIRED_NODE",
    "RULE_FORBIDDEN_NODE",
    "RULE_FORBIDDEN_TOOL",
    "RULE_NODE_ORDER",
    "RULE_OUTCOME",
    "ScriptError",
    "ScriptExhaustedError",
    "ReplayDivergenceError",
    "InvariantViolationError",
    "RecordedModelError",
    "ScriptedFake",
    "FakeAgentModel",
    "FakeLLM",
    "FakeTools",
    "verify_fakes",
    "RecordedCall",
    "GraphTrajectory",
    "GoldenCase",
    "load_golden",
    "save_golden",
    "golden_paths",
    "Violation",
    "TrajectoryRules",
    "rules_from_dict",
    "rules_from_limits",
    "check_invariants",
    "assert_invariants",
    "CallLog",
    "RecordingAgentModel",
    "RecordingLLM",
    "RecordingTools",
    "build_trajectory",
    "record",
    "turn_from_call",
    "response_from_call",
    "ReplayTools",
    "ReplayKit",
    "build_replay_kit",
    "diff_with_trajectory",
    "ReplayResult",
    "replay",
    "CheckpointInfo",
    "thread_config",
    "checkpoint_history",
    "find_checkpoint",
    "time_travel",
]

# --------------------------------------------------------------------------
# Константы, исключения и типы данных (готово, не менять).
# На них опираются тесты и золотые фикстуры tests/fixtures/agents/*.json.
# --------------------------------------------------------------------------

# Что записано в траектории: вызов LLMClient, шаг AgentModel или вызов инструмента.
KIND_LLM = "llm"
KIND_AGENT = "agent"
KIND_TOOL = "tool"
KINDS = (KIND_LLM, KIND_AGENT, KIND_TOOL)

GOLDEN_SCHEMA_VERSION = 1

# Счётчики состояния графа, которые попадают в траекторию и сравниваются при replay.
COUNTER_KEYS = ("llm_calls", "input_tokens", "output_tokens", "agent_steps", "tool_calls", "rewrites")

# Коды нарушенных инвариантов (Violation.rule).
RULE_NODE_VISITS = "node_visits"
RULE_MODEL_CALLS = "model_calls"
RULE_TOOL_CALLS = "tool_calls"
RULE_IDENTICAL_CALLS = "identical_calls"
RULE_REQUIRED_NODE = "required_node"
RULE_FORBIDDEN_NODE = "forbidden_node"
RULE_FORBIDDEN_TOOL = "forbidden_tool"
RULE_NODE_ORDER = "node_order"
RULE_OUTCOME = "outcome"


class ScriptError(AssertionError):
    """Тестовая инфраструктура поймала расхождение со сценарием. AssertionError: pytest покажет его как провал теста."""


class ScriptExhaustedError(ScriptError):
    """Код вызвал fake больше раз, чем в скрипте."""


class ReplayDivergenceError(ScriptError):
    """При replay граф запросил не то, что записано (другой инструмент, другие аргументы, лишний вызов)."""


class InvariantViolationError(AssertionError):
    """Траектория нарушила инвариант."""


class RecordedModelError(RuntimeError):
    """Модель упала при записи; при replay падает с тем же текстом."""


# --------------------------------------------------------------------------
# Задание 1. Fake-объекты со скриптом ответов — ВАШЕ ЗАДАНИЕ
# --------------------------------------------------------------------------


class ScriptedFake:
    """Общая основа fake-объектов: очередь ответов, счётчики вызовов, проверка «скрипт использован ровно»."""

    label = "ScriptedFake"                 # имя в сообщениях об ошибках
    accepted: tuple[type, ...] = (object,)  # какие элементы допустимы в скрипте

    def __init__(self, script: Sequence[Any]) -> None:
        # TODO: элементы скрипта не из self.accepted -> TypeError (с именами типов неподходящих элементов)
        # TODO: сохранить копию скрипта (list), позицию = 0, счётчик вызовов = 0, счётчик лишних вызовов = 0
        ...

    @property
    def calls(self) -> int:
        # TODO: сколько раз вызвали _next (включая лишние вызовы)
        ...

    @property
    def remaining(self) -> int:
        # TODO: сколько ответов скрипта ещё не выдано
        ...

    @property
    def overruns(self) -> int:
        # TODO: сколько вызовов пришло сверх скрипта
        ...

    def _next(self) -> Any:
        # TODO: calls += 1
        # TODO: скрипт кончился -> overruns += 1 и ScriptExhaustedError(f"{label}: скрипт из N ответов исчерпан (вызов K)")
        #       Повторять последний ответ нельзя: «лишний» вызов не должен проходить незамеченным
        # TODO: иначе вернуть следующий элемент скрипта по порядку и сдвинуть позицию
        ...

    def problems(self) -> list[str]:
        # TODO: remaining > 0 -> f"{label}: не использовано ответов: {remaining}"
        # TODO: overruns > 0 -> f"{label}: лишних вызовов: {overruns}"
        # TODO: порядок — как выше; всё в порядке -> пустой список
        ...

    def verify(self) -> None:
        # TODO: verify_fakes(self)
        ...


class FakeAgentModel(ScriptedFake):
    """AgentModel со скриптом ModelTurn. Элемент-исключение: модель «падает» на этом вызове."""

    label = "FakeAgentModel"
    accepted = (ModelTurn, Exception)

    def __init__(self, script: Sequence[ModelTurn | Exception]) -> None:
        super().__init__(script)
        self.histories: list[tuple[Message, ...]] = []   # снимок истории, который модель увидела на каждом вызове

    def decide(self, messages: Sequence[Message]) -> ModelTurn:
        # TODO: ПЕРЕД выдачей ответа сохранить tuple(messages) в self.histories (лишние вызовы тоже)
        # TODO: item = self._next(); ModelTurn -> вернуть; исключение -> raise item
        ...


class FakeLLM(ScriptedFake):
    """LLMClient со скриптом: строка, готовый LLMResponse или исключение."""

    label = "FakeLLM"
    accepted = (str, LLMResponse, Exception)

    def __init__(self, script: Sequence[str | LLMResponse | Exception], *, input_tokens: int = 100, output_tokens: int = 20, model: str = "fake") -> None:
        super().__init__(script)
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.model = model
        self.requests: list[GenerationRequest] = []

    def complete(self, request: GenerationRequest) -> LLMResponse:
        # TODO: ПЕРЕД выдачей ответа сохранить request в self.requests (лишние вызовы тоже)
        # TODO: item = self._next(); строка -> LLMResponse(text=item, input_tokens=..., output_tokens=..., model=self.model)
        #       LLMResponse -> как есть; исключение -> raise item
        ...


class FakeTools:
    """ToolRunner: результат по имени инструмента. Значение: строка, Observation или исключение (исполнитель «падает»)."""

    label = "FakeTools"

    def __init__(self, results: Mapping[str, str | Observation | Exception] | None = None) -> None:
        self.results = dict(results or {})
        self.calls: list[ToolCall] = []
        self.unexpected: list[ToolCall] = []   # вызовы инструментов, которых нет в results

    def execute(self, call: ToolCall) -> Observation:
        # TODO: добавить call в self.calls
        # TODO: имени нет в results -> добавить в self.unexpected и ScriptError(f"{label}: неожиданный инструмент {call.name}")
        # TODO: строка -> Observation(call.name, строка); Observation -> как есть; исключение -> raise
        ...

    def problems(self) -> list[str]:
        # TODO: по строке f"{label}: неожиданный инструмент {имя}" на каждый элемент self.unexpected, в порядке вызовов
        ...


def verify_fakes(*fakes: Any) -> None:
    # TODO: собрать problems() всех объектов (в порядке аргументов)
    # TODO: проблемы есть -> ScriptError("\n".join(проблемы)); иначе ничего не делать
    # Зачем: граф ловит исключения узлов (agent_node, tools_node) и превращает их в деградацию. Исключение fake
    # из теста «проглочено», и только эта проверка после прогона сообщает, что скрипт был нарушен.
    ...


# --------------------------------------------------------------------------
# Записанные данные (готово, не менять): формат траектории графа и золотых фикстур
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class RecordedCall:
    """Один вызов за границей графа: к LLM, к модели агента или к инструменту."""

    kind: str                                  # KIND_*
    name: str = ""                             # agent: имя запрошенного инструмента (пусто = финальный ответ); tool: имя
    arguments: Mapping[str, Any] = field(default_factory=dict)
    text: str = ""                             # llm: текст; agent: финальный ответ; tool: результат; при is_error — «Тип: сообщение»
    is_error: bool = False                     # llm/agent: вызов упал; tool: ошибка инструмента
    input_tokens: int = 0
    output_tokens: int = 0

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"неизвестный вид вызова: {self.kind!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "name": self.name,
            "arguments": dict(self.arguments),
            "text": self.text,
            "is_error": self.is_error,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> RecordedCall:
        unknown = set(raw) - {"kind", "name", "arguments", "text", "is_error", "input_tokens", "output_tokens"}
        if unknown:
            raise ValueError(f"неизвестные поля вызова: {sorted(unknown)}")
        return cls(
            kind=raw["kind"],
            name=raw.get("name", ""),
            arguments=dict(raw.get("arguments", {})),
            text=raw.get("text", ""),
            is_error=bool(raw.get("is_error", False)),
            input_tokens=int(raw.get("input_tokens", 0)),
            output_tokens=int(raw.get("output_tokens", 0)),
        )


@dataclass(frozen=True)
class GraphTrajectory:
    """Прогон графа: вход, порядок узлов, вызовы за границей графа и итог. Это и запись, и золотой эталон."""

    question: str
    trace: tuple[str, ...]
    calls: tuple[RecordedCall, ...] = ()
    outcome: str = ""
    answer: str = ""
    counters: Mapping[str, int] = field(default_factory=dict)

    def calls_of(self, kind: str) -> tuple[RecordedCall, ...]:
        return tuple(c for c in self.calls if c.kind == kind)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": GOLDEN_SCHEMA_VERSION,
            "question": self.question,
            "trace": list(self.trace),
            "calls": [c.to_dict() for c in self.calls],
            "outcome": self.outcome,
            "answer": self.answer,
            "counters": dict(self.counters),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> GraphTrajectory:
        if raw.get("schema_version") != GOLDEN_SCHEMA_VERSION:
            raise ValueError(f"неподдерживаемая версия схемы: {raw.get('schema_version')!r}")
        return cls(
            question=raw["question"],
            trace=tuple(raw["trace"]),
            calls=tuple(RecordedCall.from_dict(c) for c in raw.get("calls", [])),
            outcome=raw.get("outcome", ""),
            answer=raw.get("answer", ""),
            counters={k: int(v) for k, v in raw.get("counters", {}).items()},
        )

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    @classmethod
    def from_json(cls, text: str) -> GraphTrajectory:
        return cls.from_dict(json.loads(text))


@dataclass(frozen=True)
class GoldenCase:
    """Файл tests/fixtures/agents/<name>.json: как собрать граф (setup) и что он должен сделать (trajectory)."""

    name: str
    description: str
    setup: Mapping[str, Any]
    trajectory: GraphTrajectory
    rules: Mapping[str, Any] = field(default_factory=dict)   # необязательные инварианты сценария, см. rules_from_dict

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": GOLDEN_SCHEMA_VERSION,
            "name": self.name,
            "description": self.description,
            "setup": dict(self.setup),
            "rules": dict(self.rules),
            "trajectory": self.trajectory.to_dict(),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> GoldenCase:
        if raw.get("schema_version") != GOLDEN_SCHEMA_VERSION:
            raise ValueError(f"неподдерживаемая версия схемы: {raw.get('schema_version')!r}")
        return cls(
            name=raw["name"],
            description=raw.get("description", ""),
            setup=dict(raw.get("setup", {})),
            trajectory=GraphTrajectory.from_dict(raw["trajectory"]),
            rules=dict(raw.get("rules", {})),
        )


def load_golden(path: str | Path) -> GoldenCase:
    return GoldenCase.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def save_golden(path: str | Path, case: GoldenCase) -> None:
    Path(path).write_text(json.dumps(case.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def golden_paths(directory: str | Path) -> list[Path]:
    """Все фикстуры каталога в алфавитном порядке: порядок прогона не должен зависеть от файловой системы."""
    return sorted(Path(directory).glob("*.json"))


# --------------------------------------------------------------------------
# Задание 1. Инварианты траектории — ВАШЕ ЗАДАНИЕ
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Violation:
    rule: str      # RULE_*
    detail: str    # человекочитаемое описание


@dataclass(frozen=True)
class TrajectoryRules:
    """Свойства, которые должны выполняться для ЛЮБОГО прогона, а не для одного конкретного."""

    max_node_visits: Mapping[str, int] = field(default_factory=dict)   # узел -> максимум заходов в trace
    max_model_calls: int | None = None                                 # llm + agent вместе
    max_tool_calls: int | None = None
    max_identical_tool_calls: int | None = None                        # один инструмент с теми же аргументами
    required_nodes: tuple[str, ...] = ()                               # узлы, которые обязаны быть в trace
    forbidden_nodes: frozenset[str] = frozenset()
    forbidden_tools: frozenset[str] = frozenset()
    node_order: tuple[tuple[str, str], ...] = ()                       # (раньше, позже)
    allowed_outcomes: frozenset[str] = frozenset()                     # пусто = любой исход

    def __post_init__(self) -> None:
        # TODO: ValueError, если любой из max_node_visits, max_model_calls, max_tool_calls < 0
        # TODO: ValueError, если max_identical_tool_calls не None и < 1
        # TODO: ValueError, если в node_order есть пара из двух одинаковых имён
        ...


def rules_from_dict(raw: Mapping[str, Any]) -> TrajectoryRules:
    """Готово: правила из JSON-фикстуры. Неизвестный ключ — ошибка, а не молчаливое игнорирование."""
    allowed = {
        "max_node_visits",
        "max_model_calls",
        "max_tool_calls",
        "max_identical_tool_calls",
        "required_nodes",
        "forbidden_nodes",
        "forbidden_tools",
        "node_order",
        "allowed_outcomes",
    }
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(f"неизвестные правила: {sorted(unknown)}")
    data = dict(raw)
    for key in ("required_nodes",):
        if key in data:
            data[key] = tuple(data[key])
    for key in ("forbidden_nodes", "forbidden_tools", "allowed_outcomes"):
        if key in data:
            data[key] = frozenset(data[key])
    if "node_order" in data:
        data["node_order"] = tuple((str(a), str(b)) for a, b in data["node_order"])
    return TrajectoryRules(**data)


def rules_from_limits(limits: LoopLimits, *, max_tool_calls: int | None = None) -> TrajectoryRules:
    # TODO: TrajectoryRules с max_node_visits = {NODE_AGENT: limits.max_agent_steps, NODE_REWRITE: limits.max_rewrites}
    #       и переданным max_tool_calls. Лимиты графа становятся инвариантом траектории: тест проверяет не «три шага»,
    #       а «не больше, чем разрешено конфигурацией»
    ...


def check_invariants(trajectory: GraphTrajectory, rules: TrajectoryRules) -> list[Violation]:
    # Функция не меняет аргументы и собирает ВСЕ нарушения, а не только первое. Порядок проверок и порядок
    # нарушений внутри проверки фиксированы:
    # TODO: 1) RULE_NODE_VISITS — для каждого (узел, лимит) в порядке словаря: trace.count(узел) > лимита
    # TODO: 2) RULE_MODEL_CALLS — вызовов видов KIND_LLM и KIND_AGENT вместе больше max_model_calls
    # TODO: 3) RULE_TOOL_CALLS — вызовов KIND_TOOL больше max_tool_calls
    # TODO: 4) RULE_IDENTICAL_CALLS — пары (имя, аргументы) среди вызовов KIND_TOOL: аргументы сравниваются
    #          по json.dumps(sort_keys=True, ensure_ascii=False, default=str); пара встречается больше
    #          max_identical_tool_calls раз; нарушения в порядке первого появления пары
    # TODO: 5) RULE_REQUIRED_NODE — для каждого узла из required_nodes (в их порядке), которого нет в trace
    # TODO: 6) RULE_FORBIDDEN_NODE — для каждого узла из sorted(forbidden_nodes), который есть в trace
    # TODO: 7) RULE_FORBIDDEN_TOOL — для каждого имени из sorted(forbidden_tools), которое есть среди вызовов KIND_TOOL
    # TODO: 8) RULE_NODE_ORDER — для каждой пары (раньше, позже): если «позже» есть в trace, то «раньше» обязано быть
    #          в trace, и его первое вхождение — левее первого вхождения «позже»
    # TODO: 9) RULE_OUTCOME — allowed_outcomes не пусто и trajectory.outcome не входит в него
    # TODO: None-лимиты не проверяются; каждое нарушение — Violation(rule, detail) с понятным detail
    ...


def assert_invariants(trajectory: GraphTrajectory, rules: TrajectoryRules) -> None:
    # TODO: нарушения есть -> InvariantViolationError; текст: по строке f"[{rule}] {detail}" на каждое нарушение
    ...


# --------------------------------------------------------------------------
# Задание 2. Запись траектории — ВАШЕ ЗАДАНИЕ
# --------------------------------------------------------------------------


class CallLog:
    """Общий журнал вызовов за границей графа. Обёртки ниже пишут в него в порядке вызовов (готово)."""

    def __init__(self) -> None:
        self.calls: list[RecordedCall] = []

    def add(self, call: RecordedCall) -> None:
        self.calls.append(call)


class RecordingAgentModel:
    """Обёртка над AgentModel: прозрачно передаёт вызов и записывает его в журнал."""

    def __init__(self, inner: AgentModel, log: CallLog) -> None:
        self._inner = inner
        self._log = log

    def decide(self, messages: Sequence[Message]) -> ModelTurn:
        # TODO: turn = self._inner.decide(messages)
        # TODO: исключение -> записать RecordedCall(KIND_AGENT, text=f"{ТипИсключения}: {сообщение}", is_error=True)
        #       и пробросить ТО ЖЕ исключение дальше (обёртка не меняет поведение)
        # TODO: turn.tool_call -> RecordedCall(KIND_AGENT, name=имя, arguments=dict(аргументы), токены хода)
        # TODO: turn.final_answer -> RecordedCall(KIND_AGENT, text=ответ, токены хода); вернуть turn
        ...


class RecordingLLM:
    """Обёртка над LLMClient (курс 6)."""

    def __init__(self, inner: Any, log: CallLog) -> None:
        self._inner = inner
        self._log = log

    def complete(self, request: GenerationRequest) -> LLMResponse:
        # TODO: response = self._inner.complete(request); записать RecordedCall(KIND_LLM, text=response.text, токены)
        # TODO: исключение -> RecordedCall(KIND_LLM, text=f"{Тип}: {сообщение}", is_error=True) и пробросить то же исключение
        ...


class RecordingTools:
    """Обёртка над ToolRunner."""

    def __init__(self, inner: Any, log: CallLog) -> None:
        self._inner = inner
        self._log = log

    def execute(self, call: ToolCall) -> Observation:
        # TODO: observation = self._inner.execute(call); записать RecordedCall(KIND_TOOL, name=call.name,
        #       arguments=dict(call.arguments), text=observation.content, is_error=observation.is_error)
        # TODO: исключение исполнителя -> RecordedCall(KIND_TOOL, ..., text=f"{Тип}: {сообщение}", is_error=True), пробросить то же
        ...


def build_trajectory(question: str, state: Mapping[str, Any], log: CallLog) -> GraphTrajectory:
    # TODO: trace = tuple(state.get("trace", ())); calls = tuple(log.calls) (копия: журнал может расти дальше)
    # TODO: outcome и answer — строки из state (нет поля -> ""); counters = {ключ: int(state.get(ключ, 0)) для ключей COUNTER_KEYS}
    ...


def record(question: str, run: Callable[[CallLog], Mapping[str, Any]]) -> GraphTrajectory:
    # TODO: log = CallLog(); state = run(log); вернуть build_trajectory(question, state, log)
    # run сам строит граф из зависимостей, обёрнутых в Recording*, и возвращает итоговое состояние
    ...


# --------------------------------------------------------------------------
# Задание 2. Replay — ВАШЕ ЗАДАНИЕ
# --------------------------------------------------------------------------


def turn_from_call(call: RecordedCall) -> ModelTurn | Exception:
    # TODO: call.kind != KIND_AGENT -> ValueError
    # TODO: is_error -> RecordedModelError(call.text) (вернуть исключение, не бросать: оно попадёт в скрипт FakeAgentModel)
    # TODO: name непусто -> ModelTurn(tool_call=ToolCall(name, dict(arguments)), токены); иначе ModelTurn(final_answer=text, токены)
    ...


def response_from_call(call: RecordedCall) -> LLMResponse | Exception:
    # TODO: call.kind != KIND_LLM -> ValueError
    # TODO: is_error -> RecordedModelError(call.text); иначе LLMResponse(text=call.text, токены, model="replay")
    ...


class ReplayTools:
    """ToolRunner, который отдаёт записанные результаты по порядку и сверяет запрос с записью."""

    label = "ReplayTools"

    def __init__(self, recorded: Sequence[RecordedCall]) -> None:
        self._recorded = list(recorded)
        self._position = 0
        self.calls: list[ToolCall] = []
        self.divergences: list[str] = []

    def execute(self, call: ToolCall) -> Observation:
        # TODO: добавить call в self.calls
        # TODO: записей больше нет -> divergence f"{label}: лишний вызов {call.name}" и ReplayDivergenceError с тем же текстом
        # TODO: имя или аргументы (dict(call.arguments) == dict(записанные)) не совпали с очередной записью ->
        #       divergence f"{label}: ожидался {записанное имя}, пришёл {call.name}" (текст одинаков для разных имён и разных
        #       аргументов) и ReplayDivergenceError; позиция при этом НЕ сдвигается
        # TODO: совпало -> сдвинуть позицию и вернуть Observation(запись.name, запись.text, is_error=запись.is_error)
        ...

    def problems(self) -> list[str]:
        # TODO: сначала все self.divergences (в порядке появления)
        # TODO: затем, если записи остались: f"{label}: не использовано записанных вызовов: {сколько}"
        ...


@dataclass
class ReplayKit:
    """Всё, чем replay заменяет внешний мир: модели и инструменты, проигрывающие запись (готово)."""

    llm: FakeLLM
    agent_model: FakeAgentModel
    tools: ReplayTools

    def problems(self) -> list[str]:
        return [*self.llm.problems(), *self.agent_model.problems(), *self.tools.problems()]

    def verify(self) -> None:
        verify_fakes(self.llm, self.agent_model, self.tools)


def build_replay_kit(trajectory: GraphTrajectory) -> ReplayKit:
    # TODO: FakeLLM из вызовов KIND_LLM (response_from_call), FakeAgentModel из KIND_AGENT (turn_from_call),
    #       ReplayTools из KIND_TOOL — каждый вид в порядке записи
    ...


def diff_with_trajectory(trajectory: GraphTrajectory, state: Mapping[str, Any]) -> list[str]:
    # Сравнивает ожидаемую (записанную) траекторию с итоговым состоянием нового прогона. Совпало -> [].
    # TODO: trace: tuple(state.get("trace", ())) против trajectory.trace; расхождение -> строка
    #       f"trace: ожидалось {list(ожидаемое)!r}, получено {list(полученное)!r}"
    # TODO: outcome и answer (state.get(..., "")) -> строки f"outcome: ожидалось {...!r}, получено {...!r}", так же answer
    # TODO: счётчики в порядке COUNTER_KEYS: ожидаемое — trajectory.counters.get(ключ, 0), полученное — state.get(ключ, 0);
    #       расхождение -> f"counters.{ключ}: ожидалось {...}, получено {...}"
    # TODO: порядок строк: trace, outcome, answer, затем счётчики
    ...


@dataclass(frozen=True)
class ReplayResult:
    state: Mapping[str, Any]
    differences: tuple[str, ...]   # расхождения с записью (diff_with_trajectory)
    problems: tuple[str, ...]      # нарушения сценария: лишние вызовы, неиспользованные записи, расхождение аргументов

    @property
    def ok(self) -> bool:
        return not self.differences and not self.problems


def replay(trajectory: GraphTrajectory, run: Callable[[ReplayKit], Mapping[str, Any]]) -> ReplayResult:
    # TODO: kit = build_replay_kit(trajectory); state = run(kit) — исключения run НЕ перехватывать
    # TODO: ReplayResult(state, tuple(diff_with_trajectory(trajectory, state)), tuple(kit.problems()))
    # run строит граф так же, как при записи, но подставляет kit.llm, kit.agent_model, kit.tools
    ...


# --------------------------------------------------------------------------
# Задание 2. Time travel по checkpoint-ам — ВАШЕ ЗАДАНИЕ (нужен граф, скомпилированный с checkpointer)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class CheckpointInfo:
    checkpoint_id: str
    step: int                       # номер супершага; -1 — вход графа до первого узла
    next: tuple[str, ...]           # какие узлы выполнятся следующими; пусто — прогон закончен
    trace: tuple[str, ...]          # какие узлы уже отработали
    source: str                     # откуда появился checkpoint: input, loop, update, fork
    config: Mapping[str, Any]       # config с thread_id и checkpoint_id: с ним можно возобновлять и ветвить


def thread_config(thread_id: str) -> dict[str, Any]:
    """Готово: config одного диалога/прогона."""
    return {"configurable": {"thread_id": thread_id}}


def checkpoint_history(graph: Any, config: Mapping[str, Any]) -> list[CheckpointInfo]:
    # TODO: snapshots = graph.get_state_history(config) — LangGraph отдаёт от НОВЫХ к старым; вернуть список от СТАРЫХ к новым
    # TODO: checkpoint_id = snapshot.config["configurable"]["checkpoint_id"]; step/source из snapshot.metadata
    #       (нет поля -> step = -1, source = ""); next = tuple(snapshot.next); trace = tuple(snapshot.values.get("trace", ()));
    #       config = dict(snapshot.config)
    ...


def find_checkpoint(history: Sequence[CheckpointInfo], *, before_node: str, occurrence: int = 1) -> CheckpointInfo:
    # TODO: occurrence < 1 -> ValueError
    # TODO: «состояние прямо перед узлом»: checkpoint, у которого before_node входит в next.
    #       Взять occurrence-й по порядку (с 1) — так выбирается, например, вторая итерация цикла
    # TODO: такого нет -> LookupError с перечнем узлов, перед которыми есть checkpoint-ы
    ...


def time_travel(
    graph: Any,
    config: Mapping[str, Any],
    *,
    before_node: str,
    occurrence: int = 1,
    update: Mapping[str, Any] | None = None,
    as_node: str | None = None,
) -> Mapping[str, Any]:
    # TODO: target = find_checkpoint(checkpoint_history(graph, config), before_node=before_node, occurrence=occurrence)
    # TODO: update не None -> новая ветка: cfg = graph.update_state(target.config, dict(update), as_node=as_node)
    #       иначе cfg = target.config
    # TODO: вернуть graph.invoke(None, cfg) — узлы ПОСЛЕ checkpoint-а выполнятся заново (вызовы моделей тоже)
    ...
