from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Mapping

from app.agents.loop import (
    DEFAULT_MAX_STEPS,
    AgentModel,
    AgentResult,
    StepEvent,
    StopReason,
    ToolFn,
    run_agent,
)

__all__ = [
    "SCHEMA_VERSION",
    "DEFAULT_PREVIEW_CHARS",
    "KIND_TOOL_CALL",
    "KIND_FINAL",
    "KIND_MODEL_ERROR",
    "KIND_UNKNOWN_TOOL",
    "STEP_KINDS",
    "ClockFn",
    "CostFn",
    "TrajectoryStep",
    "TrajectorySummary",
    "Trajectory",
    "TrajectoryRecorder",
    "clip_text",
    "run_recorded",
]

# Версия формата JSON. Меняется при несовместимых изменениях полей: читатель старых записей должен это видеть.
SCHEMA_VERSION = 1

# Сколько символов результата инструмента и ответа храним в шаге. Полный текст живёт в истории сообщений прогона.
DEFAULT_PREVIEW_CHARS = 200

# Что произошло на шаге. Соответствует исходам одного шага цикла из loop.py.
KIND_TOOL_CALL = "tool_call"          # модель попросила известный инструмент, получен observation
KIND_FINAL = "final_answer"           # модель вернула финальный ответ
KIND_MODEL_ERROR = "model_error"      # модель упала, решения нет
KIND_UNKNOWN_TOOL = "unknown_tool"    # модель попросила инструмент, которого нет; он не выполнялся
STEP_KINDS = (KIND_TOOL_CALL, KIND_FINAL, KIND_MODEL_ERROR, KIND_UNKNOWN_TOOL)

# Часы возвращают секунды (монотонное время). В production — time.monotonic, в тестах — управляемая подделка.
ClockFn = Callable[[], float]

# Стоимость одного вызова модели в рублях по токенам: (input_tokens, output_tokens) -> ₽.
# В production — обёртка над CostCalculator.cost из app/routing/cost.py с именем модели агента.
CostFn = Callable[[int, int], float]


def clip_text(text: str, limit: int) -> tuple[str, bool]:
    # TODO: limit < 0 -> ValueError
    # TODO: len(text) <= limit -> (text, False); иначе (text[:limit], True). Без многоточий: длина результата <= limit
    ...


@dataclass(frozen=True)
class TrajectoryStep:
    """Один шаг прогона: решение модели, вызов, результат, токены, задержка, стоимость."""

    step: int                                   # номер шага, с 1
    kind: str                                   # KIND_*
    tool_name: str = ""                         # какой инструмент попросила модель (tool_call, unknown_tool)
    arguments: Mapping[str, Any] = field(default_factory=dict)
    observation: str = ""                       # результат инструмента, обрезанный до preview_chars
    answer: str = ""                            # финальный ответ, обрезанный до preview_chars
    truncated: bool = False                     # observation или answer были обрезаны
    is_error: bool = False                      # инструмент вернул ошибку (Observation.is_error)
    error: str = ""                             # текст ошибки модели или имя неизвестного инструмента
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0                      # время шага: от конца предыдущего до конца этого
    cost_rub: float = 0.0                       # стоимость вызова модели на этом шаге

    def __post_init__(self) -> None:
        # TODO: step < 1 или kind не из STEP_KINDS -> ValueError
        # TODO: input_tokens, output_tokens, latency_s или cost_rub < 0 -> ValueError
        ...

    def to_dict(self) -> dict[str, Any]:
        # TODO: обычный dict со всеми полями; arguments — копия dict(self.arguments)
        ...

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> TrajectoryStep:
        # TODO: собрать шаг из словаря (обратная операция к to_dict); неизвестные ключи -> ValueError
        ...


@dataclass(frozen=True)
class TrajectorySummary:
    """Сводка прогона. Содержит steps, cost_rub и success, поэтому годится как RunLike из reliability.py (урок 1.3)."""

    run_id: str
    stop_reason: str
    steps: int                                  # RunLike: число шагов (вызовов модели)
    cost_rub: float                             # RunLike: полная стоимость прогона
    success: bool                               # RunLike: прогон закончился финальным ответом
    tool_calls: int                             # сколько инструментов запросила модель (включая неизвестные)
    tool_errors: int                            # сколько результатов были ошибками
    tool_counts: Mapping[str, int]              # сколько раз вызывали каждый инструмент
    input_tokens: int
    output_tokens: int
    latency_s: float                            # суммарное время прогона
    slowest_step: int                           # номер самого медленного шага (0, если шагов нет)
    max_step_latency_s: float

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def to_dict(self) -> dict[str, Any]:
        # Готово, не менять.
        return {**asdict(self), "total_tokens": self.total_tokens}


@dataclass(frozen=True)
class Trajectory:
    """Структурированная запись прогона. Первичный артефакт: логи, метрики и отчёты строятся из неё."""

    run_id: str
    task: str
    stop_reason: str                            # StopReason.value
    entries: tuple[TrajectoryStep, ...]         # шаги по порядку; steps в сводке = len(entries)
    error: str = ""

    def summary(self) -> TrajectorySummary:
        # TODO: steps = len(entries); success = (stop_reason == StopReason.FINAL_ANSWER.value)
        # TODO: tool_calls — шаги kind tool_call и unknown_tool; tool_errors — шаги с is_error
        # TODO: tool_counts — {имя инструмента: сколько раз} по тем же шагам, порядок первого появления
        # TODO: суммы токенов, стоимости и задержки; slowest_step — номер первого шага с максимальной задержкой
        #       (0 и 0.0, если шагов нет)
        ...

    def to_dict(self) -> dict[str, Any]:
        # TODO: {"schema_version": SCHEMA_VERSION, "run_id", "task", "stop_reason", "error",
        #        "entries": [шаг.to_dict(), ...], "summary": self.summary().to_dict()}
        ...

    def to_json(self, *, indent: int | None = None) -> str:
        # TODO: json.dumps(to_dict(), ensure_ascii=False, indent=indent, default=str)
        #       кириллица остаётся читаемой; значение, которое нельзя сериализовать, не должно ронять запись
        ...

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Trajectory:
        # TODO: schema_version отсутствует или != SCHEMA_VERSION -> ValueError
        # TODO: собрать Trajectory из run_id, task, stop_reason, error и entries (через TrajectoryStep.from_dict);
        #       поле "summary" производное — игнорировать, пересчитывается из entries
        ...

    @classmethod
    def from_json(cls, text: str) -> Trajectory:
        # TODO: json.loads + from_dict; Trajectory.from_json(t.to_json()) == t
        ...


class TrajectoryRecorder:
    """Собирает траекторию из событий цикла. Подключается к run_agent через хук on_step."""

    def __init__(
        self,
        *,
        run_id: str = "",
        task: str = "",
        clock: ClockFn = time.monotonic,
        cost_fn: CostFn | None = None,
        preview_chars: int = DEFAULT_PREVIEW_CHARS,
    ) -> None:
        # TODO: preview_chars < 0 -> ValueError
        # TODO: сохранить параметры; пустой список шагов; отметку времени mark = clock() — РОВНО ОДИН вызов часов здесь
        ...

    def on_step(self, event: StepEvent) -> None:
        # TODO: ровно один вызов clock() на событие; latency_s = max(0.0, now - mark); затем mark = now
        # TODO: event.turn is None -> шаг KIND_MODEL_ERROR: error = event.error, токены 0, стоимость 0
        # TODO: turn.final_answer не None -> KIND_FINAL: answer = clip_text(ответ, preview_chars)
        # TODO: turn.tool_call есть, а event.observation is None -> KIND_UNKNOWN_TOOL:
        #       tool_name и arguments из вызова, error = event.error
        # TODO: иначе KIND_TOOL_CALL: tool_name, arguments, observation = clip_text(content), is_error из Observation
        # TODO: input_tokens/output_tokens из turn; cost_rub = cost_fn(input, output), если cost_fn задан (иначе 0.0);
        #       cost_fn не вызывать, когда модель упала
        # TODO: truncated = True, если был обрезан observation или answer
        # TODO: arguments копировать (dict(...)): запись не должна менять словарь вызова
        ...

    def finish(self, result: AgentResult) -> Trajectory:
        # TODO: Trajectory(run_id, task, result.stop_reason.value, tuple(записанные шаги), error=result.error)
        #       можно вызвать повторно: каждый раз возвращается равная траектория, записанные шаги не очищаются
        ...


def run_recorded(
    model: AgentModel,
    tools: Mapping[str, ToolFn],
    task: str,
    *,
    run_id: str = "",
    clock: ClockFn = time.monotonic,
    cost_fn: CostFn | None = None,
    preview_chars: int = DEFAULT_PREVIEW_CHARS,
    max_steps: int = DEFAULT_MAX_STEPS,
    system_prompt: str = "",
) -> tuple[AgentResult, Trajectory]:
    # TODO: создать TrajectoryRecorder (task передать в него) и запустить run_agent с on_step=recorder.on_step
    # TODO: вернуть (result, recorder.finish(result)); исключения run_agent (например max_steps < 1) не перехватывать
    ...
