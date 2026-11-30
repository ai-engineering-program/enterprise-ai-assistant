from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Protocol, Sequence

from app.routing.registry import ModelSpec


__all__ = [
    "PART_NAMES",
    "CONTEXT_WINDOW_EXCEEDED",
    "MAX_OUTPUT_EXCEEDED",
    "COST_EXCEEDED",
    "TokenCounter",
    "HeuristicCounter",
    "CallableCounter",
    "PromptParts",
    "BudgetPlan",
    "BudgetIssue",
    "CostForecast",
    "PreflightResult",
    "TokenBudgetPlanner",
    "reasoning_ratio",
    "suggest_reasoning_budget",
]

# Части входа в порядке сборки промпта. Выход (output) и reasoning — отдельные статьи бюджета.
PART_NAMES = ("system", "schema", "context", "history", "user")

# Коды проблем бюджета: по ним срабатывают алерты и ветки логики (не по тексту сообщения).
CONTEXT_WINDOW_EXCEEDED = "context_window_exceeded"   # вход + output + reasoning > context_window
MAX_OUTPUT_EXCEEDED = "max_output_exceeded"           # output + reasoning > max_output_tokens
COST_EXCEEDED = "cost_exceeded"                       # прогноз худшего случая дороже лимита на запрос


class TokenCounter(Protocol):
    """Подключаемый счётчик токенов: эвристика, локальный tokenizer или вызов count-tokens API."""

    def count(self, text: str) -> int: ...


@dataclass(frozen=True)
class HeuristicCounter:
    """Счётчик по умолчанию: символы / chars_per_token (значение берётся из реестра моделей)."""

    chars_per_token: float

    def __post_init__(self) -> None:
        # TODO: chars_per_token <= 0 -> ValueError (проверять сразу при создании)
        ...

    def count(self, text: str) -> int:
        # TODO: len(text) / chars_per_token с округлением ВВЕРХ; пустой текст -> 0;
        #       любой непустой текст -> не меньше 1 токена
        ...


@dataclass(frozen=True)
class CallableCounter:
    """Адаптер: любая функция text -> int (tokenizer модели, обёртка над count-tokens API провайдера)."""

    fn: Callable[[str], int]

    def count(self, text: str) -> int:
        n = self.fn(text)
        if n < 0:
            raise ValueError("счётчик токенов вернул отрицательное число")
        return n


@dataclass(frozen=True)
class PromptParts:
    """Тексты частей входа. Пустая строка — части в запросе нет."""

    system: str = ""
    schema: str = ""      # JSON Schema, сериализованная так, как уйдёт провайдеру
    context: str = ""     # найденные фрагменты документов (состав выбирает курс 4)
    history: str = ""     # история диалога
    user: str = ""        # текст документа или вопрос сотрудника

    def as_dict(self) -> dict[str, str]:
        return {name: getattr(self, name) for name in PART_NAMES}


@dataclass(frozen=True)
class BudgetPlan:
    """Бюджет одного запроса в токенах. Вход уже включает запас на ошибку счётчика."""

    model: str
    parts: dict[str, int]       # токены каждой части входа (с запасом)
    output_tokens: int          # потолок видимого ответа
    reasoning_tokens: int       # потолок скрытых рассуждений
    context_window: int
    max_output_tokens: int

    @property
    def input_tokens(self) -> int:
        return sum(self.parts.values())

    @property
    def completion_tokens(self) -> int:
        """Всё, что модель может сгенерировать: именно эта величина упирается в max_output_tokens."""
        return self.output_tokens + self.reasoning_tokens

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.completion_tokens

    @property
    def headroom(self) -> int:
        """Сколько токенов окна остаётся свободными (может быть отрицательным)."""
        return self.context_window - self.total_tokens


@dataclass(frozen=True)
class BudgetIssue:
    code: str       # одна из констант *_EXCEEDED
    message: str    # для человека; логику строим по code


@dataclass(frozen=True)
class CostForecast:
    expected_rub: float      # при ожидаемых output/reasoning
    worst_case_rub: float    # при заполненных потолках output и reasoning
    reasoning_rub: float     # сколько из expected_rub стоят рассуждения


@dataclass(frozen=True)
class PreflightResult:
    plan: BudgetPlan
    issues: tuple[BudgetIssue, ...]
    forecast: CostForecast | None

    @property
    def allowed(self) -> bool:
        return not self.issues


class TokenBudgetPlanner:
    """Планировщик токенного бюджета запроса: считает до вызова модели, ничего не отправляет."""

    def __init__(
        self,
        spec: ModelSpec,
        counter: TokenCounter | None = None,
        calculator: Any | None = None,
        *,
        safety_margin_pct: int = 10,
    ) -> None:
        # calculator — CostCalculator из app/routing/cost.py (нужен метод cost(model, input_tokens,
        # output_tokens, cached_input_tokens=0, batch=False)); без него forecast/preflight с деньгами недоступны.
        # TODO: safety_margin_pct < 0 -> ValueError
        # TODO: counter не задан -> HeuristicCounter(spec.chars_per_token)
        # TODO: сохранить spec, counter, calculator, safety_margin_pct
        ...

    def count_parts(self, parts: PromptParts) -> dict[str, int]:
        # TODO: для каждой части из PART_NAMES: raw = counter.count(текст), затем запас в ЦЕЛЫХ числах:
        #       ceil(raw * (100 + safety_margin_pct) / 100) — без float, чтобы 1000 при 10% дало ровно 1100
        # TODO: вернуть словарь со ВСЕМИ ключами PART_NAMES (пустая часть -> 0)
        ...

    def plan(self, parts: PromptParts, *, output_tokens: int, reasoning_tokens: int = 0) -> BudgetPlan:
        # TODO: output_tokens < 0 или reasoning_tokens < 0 -> ValueError
        # TODO: собрать BudgetPlan: model=spec.name, parts=count_parts(parts), лимиты окна и вывода — из spec
        ...

    def check(self, plan: BudgetPlan) -> tuple[BudgetIssue, ...]:
        # TODO: CONTEXT_WINDOW_EXCEEDED, если plan.total_tokens > plan.context_window
        # TODO: MAX_OUTPUT_EXCEEDED, если plan.completion_tokens > plan.max_output_tokens
        #       (output + reasoning вместе: у большинства провайдеров лимит на генерацию включает рассуждения;
        #       проверьте это у своего провайдера)
        # TODO: оба нарушения возможны одновременно; порядок — как выше; всё в порядке -> пустой кортеж
        ...

    def flexible_limit(self, parts: PromptParts, *, output_tokens: int, reasoning_tokens: int = 0) -> int:
        # Сколько токенов можно отдать «гибким» частям (context + history) — это вход для
        # TokenBudgetAllocator (app/context/token_budget_allocator.py): делить лимит между ними — его задача.
        # TODO: фиксированные части = system + schema + user, посчитанные через count_parts (с запасом);
        #       context и history из parts здесь игнорируются
        # TODO: available = context_window - фиксированные - output_tokens - reasoning_tokens
        # TODO: вернуть max(0, available), пересчитанный обратно в токены счётчика БЕЗ запаса:
        #       available * 100 // (100 + safety_margin_pct)
        ...

    def forecast(
        self,
        plan: BudgetPlan,
        *,
        expected_output: int | None = None,
        expected_reasoning: int | None = None,
        cached_input_tokens: int = 0,
        batch: bool = False,
    ) -> CostForecast:
        # TODO: calculator не задан -> ValueError
        # TODO: expected_output / expected_reasoning по умолчанию равны потолкам из плана
        # TODO: reasoning тарифицируется как output (так у большинства провайдеров — сверьтесь со своим прайсом):
        #       расходы считать ОДНИМ вызовом calculator.cost(plan.model, plan.input_tokens,
        #       output_tokens=output + reasoning, cached_input_tokens=..., batch=...)
        # TODO: expected_rub — при ожидаемых значениях; worst_case_rub — при потолках из плана;
        #       reasoning_rub = expected_rub - стоимость того же запроса при expected_reasoning = 0
        ...

    def max_reasoning_tokens(self, input_tokens: int, output_tokens: int, max_cost_rub: float) -> int:
        # Сколько токенов reasoning можно разрешить, чтобы запрос не стоил больше max_cost_rub.
        # TODO: стоимость монотонно растёт с числом reasoning-токенов -> бинарный поиск по calculator.cost
        # TODO: верхняя граница поиска — min(max_output_tokens - output_tokens, context_window - input_tokens - output_tokens),
        #       не меньше 0
        # TODO: если не помещается уже при reasoning = 0 — вернуть 0 (preflight отметит COST_EXCEEDED)
        # TODO: calculator не задан -> ValueError
        ...

    def preflight(
        self,
        parts: PromptParts,
        *,
        output_tokens: int,
        reasoning_tokens: int = 0,
        max_cost_rub: float | None = None,
    ) -> PreflightResult:
        # TODO: plan -> check -> (если есть calculator) forecast
        # TODO: max_cost_rub задан, а calculator нет -> ValueError
        # TODO: если worst_case_rub > max_cost_rub — добавить BudgetIssue(COST_EXCEEDED, ...) в конец списка проблем
        # TODO: вернуть PreflightResult(plan, tuple(issues), forecast); модель НЕ вызывается
        ...


def reasoning_ratio(samples: Sequence[tuple[int, int]]) -> float:
    # samples — пары (output_tokens, reasoning_tokens) из логов usage реальных запросов.
    # TODO: sum(reasoning) / sum(output); пустой список или нулевая сумма output -> ValueError
    ...


def suggest_reasoning_budget(reasoning_samples: Sequence[int], *, percentile: float = 0.95) -> int:
    # TODO: percentile вне (0, 1] или пустая выборка -> ValueError
    # TODO: метод ближайшего ранга: отсортировать, взять элемент с индексом ceil(percentile * n) - 1
    ...
