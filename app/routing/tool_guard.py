from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

from app.routing.tools import (
    DIRECT_TOOL,
    PERSONAL_DATA_MODELS,
    ToolRegistry,
    ToolSelection,
    default_registry,
    select_tools,
)
from app.routing.router import RouteRequest


__all__ = [
    "MAX_CALLS_PER_REQUEST",
    "OWNER_ARGUMENT",
    "ACTION_UNAVAILABLE",
    "ACTION_FALLBACK_SEARCH",
    "VERDICT_OK",
    "VERDICT_UNKNOWN_TOOL",
    "VERDICT_NOT_ALLOWED",
    "VERDICT_TOO_MANY_CALLS",
    "VERDICT_IDENTITY_MISSING",
    "VERDICT_OWNER_MISMATCH",
    "VERDICT_PERSONAL_DATA_MODEL",
    "ToolCall",
    "CallVerdict",
    "authorize_call",
    "FailureResponse",
    "on_tool_failure",
    "expected_prompt_tokens",
    "monthly_saving_rub",
]

# Потолок обращений инструментов на один пользовательский запрос (урок 2.2: «скажем, три»).
MAX_CALLS_PER_REQUEST = 3
# Имя аргумента, в котором модель называет сотрудника, чьи данные просит.
OWNER_ARGUMENT = "employee_id"

# Что делать пользователю, когда система-источник не ответила.
ACTION_UNAVAILABLE = "unavailable"             # честно сказать, что данных нет
ACTION_FALLBACK_SEARCH = "fallback_search"     # ответить по документам и предупредить об устаревании

# Вердикты проверки вызова.
VERDICT_OK = "ok"
VERDICT_UNKNOWN_TOOL = "unknown_tool"
VERDICT_NOT_ALLOWED = "not_allowed"
VERDICT_TOO_MANY_CALLS = "too_many_calls"
VERDICT_IDENTITY_MISSING = "identity_missing"
VERDICT_OWNER_MISMATCH = "owner_mismatch"
VERDICT_PERSONAL_DATA_MODEL = "personal_data_model"


@dataclass(frozen=True)
class ToolCall:
    """Вызов инструмента, который предложила модель."""

    name: str
    arguments: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CallVerdict:
    allowed: bool
    reason: str      # одно из VERDICT_*


def authorize_call(
    call: ToolCall,
    selection: ToolSelection,
    *,
    user_id: str,
    model: str,
    pd_allowed: Callable[[str], bool] | None = None,
    registry: ToolRegistry | None = None,
    calls_made: int = 0,
    max_calls: int = MAX_CALLS_PER_REQUEST,
) -> CallVerdict:
    # Модель только ПРЕДЛАГАЕТ вызов. Решает приложение: эта функция — последний рубеж перед системой-источником.
    # Чистая функция: ничего не выполняет, не изменяет call и selection.
    # TODO: registry=None -> default_registry(); pd_allowed=None -> «model входит в PERSONAL_DATA_MODELS»
    # Порядок проверок (первая сработавшая определяет вердикт):
    # 1. call.name нет в реестре -> VERDICT_UNKNOWN_TOOL (модель может выдумать имя)
    # 2. call.name == DIRECT_TOOL или нет ни в selection.allowed, ни среди selection.primary
    #    -> VERDICT_NOT_ALLOWED (инструмент существует, но для этого запроса не разрешён)
    # 3. calls_made >= max_calls -> VERDICT_TOO_MANY_CALLS
    # 4. инструмент персональный (sensitivity == "personal"):
    #    a. user_id пуст -> VERDICT_IDENTITY_MISSING
    #    b. в call.arguments есть OWNER_ARGUMENT и он не равен user_id -> VERDICT_OWNER_MISMATCH
    #       (отсутствие аргумента допустимо: приложение подставит user_id само)
    #    c. модель не проходит pd_allowed -> VERDICT_PERSONAL_DATA_MODEL
    # 5. иначе VERDICT_OK
    # TODO: max_calls < 1 -> ValueError
    ...


@dataclass(frozen=True)
class FailureResponse:
    action: str      # ACTION_UNAVAILABLE или ACTION_FALLBACK_SEARCH
    message: str     # что сказать пользователю


def on_tool_failure(tool_name: str, registry: ToolRegistry | None = None) -> FailureResponse:
    # Главное правило урока: отказ системы, где живут актуальные данные, нельзя «лечить» поиском по документам
    # без предупреждения — именно так «Навигатор» назвал число тикетов 47 вместо 63.
    # TODO: registry=None -> default_registry(); неизвестное имя -> UnknownToolError (пробросить)
    # TODO: tool_name == DIRECT_TOOL -> ValueError: у прямого ответа нет внешней системы, которая может отказать
    # TODO: tool.stale_ok -> ACTION_FALLBACK_SEARCH; в message назвать tool.backend и предупредить,
    #       что сведения могут быть устаревшими
    # TODO: иначе ACTION_UNAVAILABLE; в message назвать tool.backend и предложить повторить позже;
    #       в message нет чисел, кроме тех, что входят в название системы: любое число о данных было бы выдумкой
    ...


def expected_prompt_tokens(
    intent_shares: Mapping[str, float],
    registry: ToolRegistry | None = None,
    department: str = "category_mgmt",
    user_id: str = "employee-1",
) -> float:
    # Средний размер описаний инструментов в запросе при фильтрации по намерению.
    # TODO: доли должны быть неотрицательны и давать в сумме 1 (допуск 1e-6), иначе ValueError; пустой словарь — тоже
    # TODO: для каждого намерения взять select_tools(intent, RouteRequest(text="", department=department,
    #       user_id=user_id), registry).prompt_tokens и усреднить с весами долей
    ...


def monthly_saving_rub(
    requests_per_month: int,
    tokens_before: float,
    tokens_after: float,
    price_per_million_rub: float,
) -> float:
    # TODO: requests_per_month × (tokens_before − tokens_after) × price_per_million_rub / 1 000 000
    # TODO: отрицательные аргументы -> ValueError; tokens_after > tokens_before -> ValueError
    #       (фильтрация не должна увеличивать запрос; значит, где-то ошибка в данных)
    ...
