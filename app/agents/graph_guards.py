from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

__all__ = [
    "LOOP_AGENT",
    "LOOP_REWRITE",
    "LOOPS",
    "ROUTE_CONTINUE",
    "ROUTE_DEGRADE",
    "REASON_MAX_ITERATIONS",
    "REASON_TOKEN_BUDGET",
    "REASON_MODEL_ERROR",
    "REASON_UNKNOWN",
    "OUTCOME_DEGRADED",
    "NODE_GUARD_AGENT",
    "NODE_GUARD_REWRITE",
    "NODE_DEGRADE",
    "DEFAULT_DEGRADED_MESSAGE",
    "PARTIAL_HEADER",
    "LoopLimits",
    "GuardVerdict",
    "tokens_used",
    "check_limits",
    "guard_update",
    "route_after_guard",
    "degraded_update",
    "required_recursion_limit",
]

# --------------------------------------------------------------------------
# Константы и типы (готово, не менять; задание — __post_init__ у LoopLimits и функции ниже).
# На них опираются support_graph.py и тесты.
# --------------------------------------------------------------------------

LOOP_AGENT = "agent"      # цикл «агент -> инструменты -> агент»
LOOP_REWRITE = "rewrite"  # цикл «проверка не прошла -> переписать -> проверка»
LOOPS = (LOOP_AGENT, LOOP_REWRITE)

# Метки, которые возвращает route_after_guard (имена узлов от них отделены).
ROUTE_CONTINUE = "continue"
ROUTE_DEGRADE = "degrade"

# Причины выхода. Пишутся в состояние как degrade_reason.
REASON_MAX_ITERATIONS = "max_iterations"
REASON_TOKEN_BUDGET = "token_budget"
REASON_MODEL_ERROR = "model_error"
REASON_UNKNOWN = "unknown"

OUTCOME_DEGRADED = "degraded"

# Имена узлов. guard-узел цикла называется f"guard_{loop}".
NODE_GUARD_AGENT = f"guard_{LOOP_AGENT}"
NODE_GUARD_REWRITE = f"guard_{LOOP_REWRITE}"
NODE_DEGRADE = "degrade"

DEFAULT_DEGRADED_MESSAGE = (
    "Не получилось подготовить полный ответ автоматически. "
    "Уточните вопрос или обратитесь к специалисту поддержки."
)
PARTIAL_HEADER = "Что удалось выяснить:"
PARTIAL_PREVIEW_CHARS = 200


@dataclass(frozen=True)
class LoopLimits:
    """Лимиты циклов. Живут в конфигурации графа, а счётчики — в состоянии прогона."""

    max_agent_steps: int = 6            # сколько раз цикл агента может вызвать модель
    max_rewrites: int = 2               # сколько раз можно переписать ответ после неудачной проверки
    max_total_tokens: int = 20_000      # бюджет токенов прогона (input + output) на оба цикла
    step_reserve_tokens: int = 0        # запас на следующий шаг: guard останавливает цикл заранее

    def __post_init__(self) -> None:
        # TODO: ValueError, если max_agent_steps < 1, max_rewrites < 0, max_total_tokens < 1 или step_reserve_tokens < 0
        ...


@dataclass(frozen=True)
class GuardVerdict:
    proceed: bool
    reason: str = ""  # пусто, если proceed; иначе одна из REASON_*


def tokens_used(state: Mapping[str, Any]) -> int:
    """Готово: токены, потраченные прогоном. Счётчики в состоянии — приращения, их суммирует reducer."""
    return int(state.get("input_tokens", 0)) + int(state.get("output_tokens", 0))


# --------------------------------------------------------------------------
# ВАШЕ ЗАДАНИЕ
# --------------------------------------------------------------------------


def check_limits(state: Mapping[str, Any], limits: LoopLimits, *, loop: str) -> GuardVerdict:
    # Чистая функция: читает счётчики из state и ничего не меняет. Вызывается ПЕРЕД очередной итерацией цикла.
    # TODO: loop не из LOOPS -> ValueError
    # TODO: LOOP_AGENT: сравнить state["agent_steps"] с limits.max_agent_steps;
    #       LOOP_REWRITE: сравнить state["rewrites"] с limits.max_rewrites. Нет счётчика в состоянии -> 0
    # TODO: счётчик достиг лимита (>=) -> GuardVerdict(False, REASON_MAX_ITERATIONS). Проверяется ПЕРВОЙ
    # TODO: tokens_used(state) + limits.step_reserve_tokens >= limits.max_total_tokens ->
    #       GuardVerdict(False, REASON_TOKEN_BUDGET). Бюджет общий для обоих циклов
    # TODO: иначе GuardVerdict(True)
    ...


def guard_update(state: Mapping[str, Any], limits: LoopLimits, *, loop: str) -> dict[str, Any]:
    # Тело guard-узла: возвращает ТОЛЬКО изменения состояния, state не менять.
    # TODO: verdict = check_limits(...)
    # TODO: proceed -> {"guard_route": ROUTE_CONTINUE, "trace": [f"guard_{loop}"]} (ключа degrade_reason нет)
    # TODO: иначе -> {"guard_route": ROUTE_DEGRADE, "degrade_reason": verdict.reason, "trace": [f"guard_{loop}"]}
    ...


def route_after_guard(state: Mapping[str, Any]) -> str:
    # TODO: ROUTE_CONTINUE только при state["guard_route"] == ROUTE_CONTINUE; нет поля или другое значение -> ROUTE_DEGRADE
    #       (fail-closed: неизвестное состояние не должно продолжать цикл)
    ...


def degraded_update(
    state: Mapping[str, Any],
    *,
    message: str = DEFAULT_DEGRADED_MESSAGE,
    max_partial: int = 3,
) -> dict[str, Any]:
    # Тело узла деградированного ответа: возвращает ТОЛЬКО изменения состояния.
    # TODO: reason = state["degrade_reason"], а если его нет или он пуст — REASON_UNKNOWN
    # TODO: observations = непустые (после strip) строки из state.get("observations", [])
    # TODO: нет observations или max_partial <= 0 -> answer = message
    # TODO: иначе answer = message, пустая строка, строка PARTIAL_HEADER, затем по строке "- <observation>" для последних
    #       max_partial наблюдений (в порядке появления); части соединяются символами перевода строки;
    #       наблюдение длиннее PARTIAL_PREVIEW_CHARS обрезать и дописать "…"
    # TODO: вернуть {"answer": answer, "outcome": OUTCOME_DEGRADED, "degrade_reason": reason, "trace": [NODE_DEGRADE]}
    ...


def required_recursion_limit(limits: LoopLimits, *, with_agent: bool, margin: int = 3) -> int:
    # Минимальный recursion_limit, при котором ХУДШИЙ прогон support_graph завершается, + margin запаса.
    # TODO: margin < 0 -> ValueError
    # TODO: with_agent: 3 * max_agent_steps + 3 * max_rewrites + 5; без агента: 3 * max_rewrites + 7
    #       (формулу и её вывод разберите в упражнении; число — супершаги графа, а не вызовы модели)
    # TODO: вернуть худший случай + margin
    ...
