from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Mapping, Protocol, Sequence

from app.routing.tool_guard import ToolCall
from app.structured.contract import GenerationRequest, LLMClient

__all__ = [
    "DEFAULT_MAX_STEPS",
    "ROLE_SYSTEM",
    "ROLE_USER",
    "ROLE_ASSISTANT",
    "ROLE_TOOL",
    "StopReason",
    "ToolCall",
    "Message",
    "Observation",
    "ModelTurn",
    "AgentModel",
    "ToolFn",
    "StepEvent",
    "StepHook",
    "AgentResult",
    "UnknownAgentToolError",
    "LLMClientAgentModel",
    "initial_messages",
    "execute_tool",
    "run_agent",
]

# Потолок шагов по умолчанию. Шаг = один вызов модели; на шаге модель либо отвечает, либо просит один инструмент.
DEFAULT_MAX_STEPS = 8

ROLE_SYSTEM = "system"
ROLE_USER = "user"
ROLE_ASSISTANT = "assistant"
ROLE_TOOL = "tool"


# --------------------------------------------------------------------------
# Базовые типы слоя агентов (готово, не менять).
# Их же будут использовать trajectory.py, reliability.py, workflows.py и все следующие модули курса.
# --------------------------------------------------------------------------


class StopReason(str, Enum):
    """Почему прогон закончился. Каждый прогон заканчивается ровно одной причиной.
    Следующие уроки добавят сюда причины (бюджет, зацикливание); существующие значения не меняются."""

    FINAL_ANSWER = "final_answer"      # модель сама вернула финальный ответ
    MAX_STEPS = "max_steps"            # исчерпан лимит шагов
    MODEL_ERROR = "model_error"        # модель выбросила исключение (или вернула мусор)
    UNKNOWN_TOOL = "unknown_tool"      # модель попросила инструмент, которого нет в наборе


@dataclass(frozen=True)
class Message:
    """Сообщение истории, которую агент показывает модели на каждом шаге."""

    role: str                          # ROLE_*
    content: str = ""
    tool_call: ToolCall | None = None  # у ROLE_ASSISTANT: какой инструмент модель попросила
    tool_name: str = ""                # у ROLE_TOOL: чей это результат


@dataclass(frozen=True)
class Observation:
    """Результат вызова инструмента, каким его увидит модель на следующем шаге."""

    tool_name: str
    content: str
    is_error: bool = False             # инструмент упал: ошибка тоже observation, а не исключение цикла


@dataclass(frozen=True)
class ModelTurn:
    """Ответ модели на одном шаге: ровно одно из двух — финальный ответ или вызов инструмента."""

    final_answer: str | None = None
    tool_call: ToolCall | None = None
    input_tokens: int = 0
    output_tokens: int = 0

    def __post_init__(self) -> None:
        if (self.final_answer is None) == (self.tool_call is None):
            raise ValueError("ModelTurn: нужно ровно одно из final_answer и tool_call")


class AgentModel(Protocol):
    """Модель агента. Любой объект с таким методом годится: SDK-адаптер, LLMClientAgentModel или fake в тестах."""

    def decide(self, messages: Sequence[Message]) -> ModelTurn: ...


# Инструмент: аргументы -> текст результата. Исключение инструмента цикл превращает в Observation.
ToolFn = Callable[[Mapping[str, Any]], Any]


@dataclass(frozen=True)
class StepEvent:
    """Что произошло на одном шаге. Точка расширения: урок 1.2 запишет по этим событиям траекторию."""

    step: int                          # номер шага, с 1
    turn: ModelTurn | None             # ответ модели; None, если модель упала
    observation: Observation | None    # результат инструмента; None, если инструмент не вызывали
    error: str = ""                    # текст ошибки модели или имя неизвестного инструмента


StepHook = Callable[[StepEvent], None]


@dataclass(frozen=True)
class AgentResult:
    stop_reason: StopReason
    answer: str | None                 # финальный ответ; None, если прогон закончился иначе
    steps: int                         # сколько раз вызывали модель
    tool_calls: tuple[ToolCall, ...]   # какие инструменты запросила модель (включая неизвестный)
    observations: tuple[Observation, ...]
    messages: tuple[Message, ...]      # итоговая история
    input_tokens: int = 0
    output_tokens: int = 0
    error: str = ""

    @property
    def ok(self) -> bool:
        return self.stop_reason is StopReason.FINAL_ANSWER


class UnknownAgentToolError(KeyError):
    """Модель попросила инструмент, которого нет в наборе агента (готово, не менять)."""


# --------------------------------------------------------------------------
# Адаптер над LLMClient курса 6 (готово, не менять): не новый клиент, а новый «взгляд» на старый.
# Протокол ответа: JSON {"final": "..."} или {"tool": "name", "arguments": {...}}.
# В уроке 2.1 текстовый протокол заменит нативный tool calling провайдера, а AgentModel останется прежним.
# --------------------------------------------------------------------------


class LLMClientAgentModel:
    def __init__(
        self,
        client: LLMClient,
        tool_names: Sequence[str],
        *,
        model: str | None = None,
        contract_name: str = "agent_step",
    ) -> None:
        self._client = client
        self._tool_names = tuple(tool_names)
        self._model = model
        self._contract_name = contract_name
        self._calls = 0

    def decide(self, messages: Sequence[Message]) -> ModelTurn:
        self._calls += 1
        lines = []
        for m in messages:
            if m.tool_call is not None:
                lines.append(f"{m.role}: CALL {m.tool_call.name} {json.dumps(dict(m.tool_call.arguments), ensure_ascii=False)}")
            else:
                label = f"{m.role}[{m.tool_name}]" if m.tool_name else m.role
                lines.append(f"{label}: {m.content}")
        request = GenerationRequest(
            prompt="\n".join(lines),
            contract_name=self._contract_name,
            contract_version="1",
            model=self._model,
            attempt=self._calls,
            params={"tools": list(self._tool_names)},
        )
        response = self._client.complete(request)
        try:
            data = json.loads(response.text)
        except json.JSONDecodeError as exc:
            raise ValueError("ответ модели не JSON") from exc
        if not isinstance(data, dict):
            raise ValueError("ответ модели не объект")
        usage = {"input_tokens": response.input_tokens, "output_tokens": response.output_tokens}
        if isinstance(data.get("final"), str):
            return ModelTurn(final_answer=data["final"], **usage)
        if isinstance(data.get("tool"), str):
            arguments = data.get("arguments") or {}
            if not isinstance(arguments, dict):
                raise ValueError("arguments должен быть объектом")
            return ModelTurn(tool_call=ToolCall(data["tool"], arguments), **usage)
        raise ValueError("в ответе нет ни final, ни tool")


# --------------------------------------------------------------------------
# Задание урока 1.1
# --------------------------------------------------------------------------


def initial_messages(task: str, system_prompt: str = "") -> list[Message]:
    # Готово, не менять: история начинается с system (если задан) и задачи пользователя.
    messages: list[Message] = []
    if system_prompt:
        messages.append(Message(ROLE_SYSTEM, system_prompt))
    messages.append(Message(ROLE_USER, task))
    return messages


def execute_tool(tools: Mapping[str, ToolFn], call: ToolCall) -> Observation:
    # Выполняет ОДИН вызов, который предложила модель.
    # TODO: call.name нет в tools -> UnknownAgentToolError(call.name); инструмент НЕ вызывать
    # TODO: вызвать tools[call.name](call.arguments)
    # TODO: результат -> Observation(call.name, str(результат)); пустую строку НЕ подменять и не отбрасывать
    # TODO: инструмент бросил Exception -> НЕ пробрасывать: Observation(call.name, f"{type(exc).__name__}: {exc}",
    #       is_error=True). Ошибка инструмента — это информация для модели, а не причина уронить прогон
    ...


def run_agent(
    model: AgentModel,
    tools: Mapping[str, ToolFn],
    task: str,
    *,
    max_steps: int = DEFAULT_MAX_STEPS,
    system_prompt: str = "",
    on_step: StepHook | None = None,
) -> AgentResult:
    # Агентный цикл: модель -> вызов инструмента -> observation -> модель. Лимит шагов обязателен.
    # TODO: max_steps < 1 -> ValueError (до первого вызова модели)
    # TODO: messages = initial_messages(task, system_prompt); накапливать tool_calls, observations и токены
    # TODO: for step in 1..max_steps:
    #   1. turn = model.decide(tuple(messages)) — модели отдаём СНИМОК истории (tuple), а не живой список.
    #      Exception модели -> on_step(StepEvent(step, None, None, error=str(exc))) и
    #      AgentResult(MODEL_ERROR, answer=None, error=<тип и текст исключения>); steps включает упавший шаг.
    #      Исключения цикла наружу не выходят
    #   2. токены turn прибавить к суммам
    #   3. turn.final_answer не None -> добавить Message(ROLE_ASSISTANT, ответ), on_step(StepEvent(step, turn, None)),
    #      вернуть FINAL_ANSWER с answer
    #   4. иначе: tool_calls += [turn.tool_call]; Message(ROLE_ASSISTANT, "", tool_call=...) в историю;
    #      execute_tool(...). UnknownAgentToolError -> on_step(StepEvent(step, turn, None, error=имя)) и
    #      AgentResult(UNKNOWN_TOOL, error=имя) — инструмент не выполнялся
    #   5. Observation -> в observations, Message(ROLE_TOOL, observation.content, tool_name=...) в историю,
    #      on_step(StepEvent(step, turn, observation))
    # TODO: цикл закончился без ответа -> AgentResult(MAX_STEPS, answer=None, steps=max_steps).
    #       Запрос инструмента на последнем шаге выполняется: лимит один и для шагов, и для вызовов
    # TODO: во всех исходах AgentResult.messages — итоговая история (tuple), tool_calls/observations — tuple
    ...
