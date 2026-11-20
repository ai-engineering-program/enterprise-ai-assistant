from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping

from app.routing.cost import CostCalculator


__all__ = [
    "HISTORY_TOKENS_PER_EXCHANGE",
    "TOOL_DESCRIPTIONS_TOKENS",
    "LOOP_STEP_TOKENS",
    "LOOP_CALL_OUTPUT_TOKENS",
    "LOST_OUTPUT_TOKENS",
    "RequestClass",
    "LADOGA_CLASSES",
    "DIALOGS_TODAY",
    "ScaleScenario",
    "position_weights",
    "loop_cost",
    "lost_attempt_cost",
    "request_cost",
    "cost_per_request",
    "monthly_cost",
]

HISTORY_TOKENS_PER_EXCHANGE = 180   # один обмен «вопрос + ответ» в истории (урок 2.2)
TOOL_DESCRIPTIONS_TOKENS = 800      # описания инструментов (урок 2.2)
LOOP_STEP_TOKENS = 510              # на сколько растёт вход при каждом следующем обращении цикла (вызов + результат)
LOOP_CALL_OUTPUT_TOKENS = 110       # выход промежуточного обращения цикла (вызов инструмента)
LOST_OUTPUT_TOKENS = 500            # сколько выхода успевает сгенерировать оборванная попытка (урок 2.2)


@dataclass(frozen=True)
class RequestClass:
    """Класс запросов «Навигатора». Токены — для сильной модели, БЕЗ истории диалога."""

    name: str
    share: float             # доля класса в трафике; у набора классов сумма долей = 1
    capability: int          # 1..3, какая модель реестра минимально нужна (урок 2.3)
    input_tokens: int        # весь вход без истории: инструкция, инструменты, поиск, вопрос
    output_tokens: int
    rag_tokens: int = 0      # часть input_tokens, занятая контекстом поиска
    has_tools: bool = False  # описания инструментов уже входят в input_tokens
    hold_seconds: float = 0.0  # сколько секунд обращение занимает слот модели (урок 1.3)


# Состав запросов из урока 2.2 минус история (её теперь считаем отдельно, по номеру хода в диалоге).
LADOGA_CLASSES: tuple[RequestClass, ...] = (
    RequestClass("simple", 0.70, 1, 500, 120, rag_tokens=60, has_tools=False, hold_seconds=2.7),
    RequestClass("medium", 0.22, 2, 750, 220, rag_tokens=300, has_tools=False, hold_seconds=4.0),
    RequestClass("complex", 0.08, 3, 1860, 800, rag_tokens=600, has_tools=True, hold_seconds=11.6),
)

# Доли ДИАЛОГОВ по числу ходов: сейчас почти все диалоги — один вопрос.
DIALOGS_TODAY: Mapping[int, float] = {1: 0.92, 2: 0.05, 3: 0.02, 8: 0.01}


@dataclass(frozen=True)
class ScaleScenario:
    """Один месяц работы «Навигатора» при заданном масштабе и режимах."""

    users: int
    requests_per_user: float = 150.0
    dialog_lengths: Mapping[int, float] = field(default_factory=lambda: dict(DIALOGS_TODAY))
    rag_factor: float = 1.0                # во сколько раз вырос контекст поиска
    tool_loop_share: float = 0.0           # доля запросов, идущих через цикл вызовов инструментов
    tool_loop_calls: int = 3               # обращений к модели в цикле
    retry_rate: float = 0.0025             # доля запросов с одной потерянной попыткой
    fanout_share: float = 0.0              # доля запросов с веерной отправкой
    fanout_copies: int = 2                 # сколько копий запроса уходит в веерной отправке
    history_cap_exchanges: int | None = None  # потолок истории в обменах; None — история не ограничена

    def __post_init__(self) -> None:
        # TODO: users < 0 или requests_per_user < 0 -> ValueError
        # TODO: dialog_lengths пуст, или есть длина диалога < 1, или доля <= 0 -> ValueError
        # TODO: rag_factor <= 0 -> ValueError
        # TODO: tool_loop_share, retry_rate, fanout_share вне [0, 1] -> ValueError
        # TODO: tool_loop_calls < 1 или fanout_copies < 1 -> ValueError
        # TODO: history_cap_exchanges отрицательный (не None) -> ValueError
        ...

    @property
    def requests_per_month(self) -> float:
        return self.users * self.requests_per_user


def position_weights(dialog_lengths: Mapping[int, float]) -> dict[int, float]:
    # TODO: на входе доли ДИАЛОГОВ по числу ходов, на выходе {сколько обменов уже в истории: доля ЗАПРОСОВ}
    # TODO: диалог из n ходов даёт по одному запросу с историей 0, 1, ..., n-1 обменов; вес диалога — его доля p
    # TODO: нормировать на сумму p * n, чтобы доли запросов давали 1; ключи по возрастанию
    # TODO: пустой словарь, длина диалога < 1, доля <= 0 -> ValueError; входной словарь не менять
    ...


def loop_cost(
    calculator: CostCalculator,
    model: str,
    input_tokens: int,
    output_tokens: int,
    calls: int,
    *,
    step_tokens: int = LOOP_STEP_TOKENS,
    call_output_tokens: int = LOOP_CALL_OUTPUT_TOKENS,
    extra_input_tokens: int = 0,
) -> float:
    # TODO: стоимость цикла из calls обращений; calls == 1 — обычный запрос
    # TODO: вход обращения j (j = 0..calls-1): input_tokens + extra_input_tokens + j * step_tokens
    # TODO: выход: call_output_tokens у всех обращений, кроме последнего; у последнего — output_tokens
    # TODO: цену каждого обращения считать через calculator.cost(...) и сложить
    # TODO: calls < 1 или extra_input_tokens < 0 -> ValueError
    ...


def lost_attempt_cost(
    calculator: CostCalculator,
    model: str,
    input_tokens: int,
    output_tokens: int,
    lost_output_tokens: int = LOST_OUTPUT_TOKENS,
) -> float:
    # TODO: оборванная попытка оплачивается: весь вход + min(output_tokens, lost_output_tokens) выхода
    ...


def request_cost(
    calculator: CostCalculator,
    model: str,
    request_class: RequestClass,
    scenario: ScaleScenario,
    prior_exchanges: int,
) -> float:
    # TODO: prior_exchanges < 0 -> ValueError; если задан history_cap_exchanges — взять min(prior, потолок)
    # TODO: вход = input_tokens - rag_tokens + ceil(rag_tokens * rag_factor) + HISTORY_TOKENS_PER_EXCHANGE * prior
    # TODO: plain = calculator.cost(model, вход, output_tokens)
    # TODO: loop = loop_cost(..., calls=scenario.tool_loop_calls,
    #       extra_input_tokens = 0, если у класса has_tools, иначе TOOL_DESCRIPTIONS_TOKENS)
    # TODO: base = (1 - tool_loop_share) * plain + tool_loop_share * loop
    # TODO: retry = retry_rate * lost_attempt_cost(..., вход, output_tokens)
    # TODO: результат = (base + retry) * (1 + fanout_share * (fanout_copies - 1))
    # TODO: неизвестная модель -> UnknownModelError (его бросает калькулятор)
    ...


def cost_per_request(
    calculator: CostCalculator,
    scenario: ScaleScenario,
    class_models: Mapping[str, str],
    classes: tuple[RequestClass, ...] = LADOGA_CLASSES,
) -> float:
    # TODO: сумма долей классов равна 1 (допуск 1e-6), иначе ValueError
    # TODO: средняя стоимость запроса = сумма по классам: share * (сумма по w, k из position_weights(...):
    #       w * request_cost(calculator, class_models[имя_класса], класс, scenario, k))
    # TODO: нет модели для класса в class_models -> KeyError с именем класса (так делает обычный словарь)
    ...


def monthly_cost(
    calculator: CostCalculator,
    scenario: ScaleScenario,
    class_models: Mapping[str, str],
    classes: tuple[RequestClass, ...] = LADOGA_CLASSES,
) -> float:
    # TODO: scenario.requests_per_month * cost_per_request(...)
    ...
