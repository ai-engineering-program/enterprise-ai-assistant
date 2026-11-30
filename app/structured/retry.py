from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Mapping, Protocol, Sequence

from app.structured.contract import (
    STAGE_GENERATION,
    STAGE_PARSE,
    STAGE_VALIDATE,
    ContractError,
    ContractFailure,
    ContractResult,
    ContractValidationError,
    FailureDecision,
    GenerationRequest,
    LLMClient,
    LLMResponse,
    ParseError,
)
from app.structured.providers import PARAM_MODE, StructuredMode

__all__ = [
    "PARAM_TEMPERATURE",
    "VARY_TEMPERATURE",
    "VARY_HINT",
    "VARY_MODE",
    "VARY_MODEL",
    "STOP_SUCCESS",
    "STOP_MAX_ATTEMPTS",
    "STOP_BUDGET",
    "STOP_NO_VARIATION",
    "STOP_REPEATED_OUTPUT",
    "STOP_GENERATION_ERROR",
    "OUTCOME_OK",
    "OUTCOME_FAILED",
    "PURPOSE_GENERATION",
    "DEFAULT_HINTS",
    "CostFn",
    "ContractLike",
    "OutputRetryPolicy",
    "AttemptPlan",
    "AttemptRecord",
    "AttemptLog",
    "OutputRetryResult",
    "ProviderRetryClient",
    "calculator_cost_fn",
    "routing_retry_runner",
    "build_plan",
    "apply_plan",
    "check_response",
    "error_signature",
    "budget_allows",
    "success_rate",
    "expected_cost",
    "call_with_output_retry",
]

# Нейтральный ключ GenerationRequest.params (как PARAM_MODE в providers.py): настоящий SDK-адаптер
# переводит его в параметр температуры конкретного провайдера.
PARAM_TEMPERATURE = "temperature"

# Что именно изменили между попытками (AttemptPlan.varied, AttemptRecord.varied).
VARY_TEMPERATURE = "temperature"
VARY_HINT = "hint"
VARY_MODE = "mode"
VARY_MODEL = "model"

# Почему цикл остановился (OutputRetryResult.stop_reason).
STOP_SUCCESS = "success"
STOP_MAX_ATTEMPTS = "max_attempts"            # лимит попыток исчерпан
STOP_BUDGET = "budget"                        # следующая попытка не уложилась бы в бюджет
STOP_NO_VARIATION = "no_variation"            # при temperature 0 менять нечего: повтор вернул бы то же самое
STOP_REPEATED_OUTPUT = "repeated_output"      # модель выдала тот же текст, что и в прошлой попытке
STOP_GENERATION_ERROR = "generation_error"    # исключение клиента: это уровень провайдера, а не вывода

# Исход одной попытки и её назначение в журнале. Урок 4.2 будет писать в тот же журнал
# записи с purpose="repair", урок 5.4 группирует расход токенов по purpose и модели.
OUTCOME_OK = "ok"
OUTCOME_FAILED = "failed"
PURPOSE_GENERATION = "generation"

# Нейтральные подсказки-переформулировки. Они НЕ содержат текст ошибки предыдущей попытки:
# возврат ошибки модели — это repair loop (урок 4.2).
DEFAULT_HINTS: tuple[str, ...] = (
    "Верни только JSON-объект по схеме, без пояснений и без markdown-обрамления. "
    "Если данных в документе нет, ставь null.",
    "Отвечай строго по схеме: числа — числами без валюты и пробелов, даты — в формате YYYY-MM-DD, "
    "неизвестные значения — null. Лишних полей не добавляй.",
)

# Стоимость одной попытки в рублях: (модель, входные токены, выходные токены) -> ₽.
CostFn = Callable[[str, int, int], float]

# Запуск вызова клиента «с повторами провайдера»: получает функцию без аргументов, возвращает ответ.
ProviderRetryRunner = Callable[[Callable[[], LLMResponse]], LLMResponse]


class ContractLike(Protocol):
    """То, что нужно циклу от контракта. Настоящий OutputContract (урок 1.4) подходит как есть;
    в тестах этого урока вместо него используется маленький fake."""

    @property
    def contract_id(self) -> str: ...

    @property
    def name(self) -> str: ...

    @property
    def version(self) -> str: ...

    @property
    def generation_params(self) -> Mapping[str, Any]: ...

    def json_schema(self) -> dict[str, Any]: ...

    def parse(self, raw_text: str) -> Any: ...

    def validate(self, data: Any) -> Any: ...

    def on_failure(self, failure: ContractFailure) -> FailureDecision: ...


# --------------------------------------------------------------------------
# Политика и план попытки
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class OutputRetryPolicy:
    """Как менять запрос между попытками. Каждая «лестница» (temperatures, hints, modes, models)
    описывает ПОВТОРЫ: элемент с индексом i используется на попытке i + 2, последний элемент
    повторяется. Первая попытка всегда идёт с исходными параметрами контракта.
    Пустая лестница — этот параметр не меняется."""

    max_attempts: int = 3
    temperatures: tuple[float, ...] = (0.3, 0.7)
    hints: tuple[str, ...] = DEFAULT_HINTS
    modes: tuple[StructuredMode, ...] = ()
    models: tuple[str, ...] = ()
    max_cost_rub: float | None = None   # потолок суммарной стоимости попыток одного запроса; None — без потолка
    stop_on_repeat: bool = True         # остановиться, если ответ дословно совпал с прошлым

    def __post_init__(self) -> None:
        # TODO: max_attempts < 1 -> ValueError
        # TODO: температура вне [0, 2] -> ValueError
        # TODO: max_cost_rub задан и <= 0 -> ValueError
        # TODO: пустая строка в hints или в models -> ValueError
        ...


@dataclass(frozen=True)
class AttemptPlan:
    attempt: int                       # номер попытки, первая = 1
    model: str | None
    temperature: float | None
    mode: str | None                   # StructuredMode.value или None (режим выбирает адаптер)
    hint: str                          # "" — подсказки нет
    varied: tuple[str, ...] = ()       # какие из VARY_* отличаются от ПРЕДЫДУЩЕЙ попытки


def _ladder_value(values: Sequence[Any], attempt: int, default: Any) -> Any:
    """Готово: значение лестницы для попытки. Попытка 1 и пустая лестница — default."""
    if attempt <= 1 or not values:
        return default
    return values[min(attempt - 2, len(values) - 1)]


def build_plan(
    policy: OutputRetryPolicy,
    attempt: int,
    *,
    base_model: str | None = None,
    base_temperature: float | None = None,
    base_mode: str | None = None,
) -> AttemptPlan:
    # TODO: attempt < 1 -> ValueError
    # TODO: значения попытки взять через _ladder_value: model (policy.models, default base_model),
    #       temperature (policy.temperatures, default base_temperature),
    #       mode (policy.modes -> .value, default base_mode), hint (policy.hints, default "")
    # TODO: varied — те измерения, чьё значение отличается от значения ПРЕДЫДУЩЕЙ попытки
    #       (для attempt == 1 varied пуст; для 2 сравнивать с исходными параметрами).
    #       Порядок в кортеже: VARY_MODEL, VARY_TEMPERATURE, VARY_MODE, VARY_HINT.
    #       Если ступень лестницы совпала с предыдущей (например, 0.7 и снова 0.7) — это НЕ вариация
    ...


def apply_plan(
    contract: ContractLike,
    base_prompt: str,
    plan: AttemptPlan,
) -> GenerationRequest:
    # TODO: собрать GenerationRequest: prompt = base_prompt, а при непустом hint — base_prompt + "\n\n" + hint
    #       (подсказка не накапливается: на каждой попытке только её собственная);
    #       contract_name/contract_version из контракта; model = plan.model; attempt = plan.attempt;
    #       response_schema = contract.json_schema()
    # TODO: params = dict(contract.generation_params); если plan.temperature не None — params[PARAM_TEMPERATURE];
    #       если plan.mode не None — params[PARAM_MODE]. Исходный generation_params не мутировать
    ...


# --------------------------------------------------------------------------
# Журнал попыток (структура зафиксирована: её читают уроки 4.4 и 5.4)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class AttemptRecord:
    attempt: int
    purpose: str                        # PURPOSE_GENERATION здесь; "repair" — в уроке 4.2
    model: str
    temperature: float | None
    mode: str | None
    varied: tuple[str, ...]
    outcome: str                        # OUTCOME_OK / OUTCOME_FAILED
    stage: str = ""                     # "" при успехе, иначе STAGE_*
    error_signature: str = ""           # устойчивый отпечаток ошибок; "" при успехе (см. error_signature)
    error_count: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_rub: float = 0.0
    provider_calls: int = 1             # сколько раз вызывали провайдера внутри попытки (повторы курса 5)
    latency_s: float = 0.0
    output_fingerprint: str = ""        # sha256-отпечаток текста ответа (первые 12 hex); "" если ответа не было
    duplicate_of_previous: bool = False

    def to_dict(self) -> dict[str, Any]:
        # Готово: плоский словарь для логов, метрик и выгрузки в журнал токенов (урок 5.4)
        return {
            "attempt": self.attempt,
            "purpose": self.purpose,
            "model": self.model,
            "temperature": self.temperature,
            "mode": self.mode,
            "varied": list(self.varied),
            "outcome": self.outcome,
            "stage": self.stage,
            "error_signature": self.error_signature,
            "error_count": self.error_count,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost_rub": self.cost_rub,
            "provider_calls": self.provider_calls,
            "latency_s": self.latency_s,
            "output_fingerprint": self.output_fingerprint,
            "duplicate_of_previous": self.duplicate_of_previous,
        }


class AttemptLog:
    def __init__(self) -> None:
        self._records: list[AttemptRecord] = []

    def add(self, record: AttemptRecord) -> None:
        # Готово
        self._records.append(record)

    def __len__(self) -> int:
        return len(self._records)

    def __iter__(self) -> Iterator[AttemptRecord]:
        return iter(self._records)

    @property
    def records(self) -> tuple[AttemptRecord, ...]:
        return tuple(self._records)

    @property
    def last(self) -> AttemptRecord | None:
        return self._records[-1] if self._records else None

    @property
    def input_tokens(self) -> int:
        return sum(r.input_tokens for r in self._records)

    @property
    def output_tokens(self) -> int:
        return sum(r.output_tokens for r in self._records)

    def signatures(self) -> list[str]:
        # Готово: отпечатки ошибок по порядку попыток — вход для контроля сходимости (урок 4.4)
        return [r.error_signature for r in self._records if r.outcome == OUTCOME_FAILED]

    def to_rows(self) -> list[dict[str, Any]]:
        # Готово
        return [r.to_dict() for r in self._records]

    @property
    def total_cost_rub(self) -> float:
        # TODO: сумма cost_rub всех записей (округлить до 6 знаков, чтобы не копить хвосты float)
        ...

    @property
    def wasted_cost_rub(self) -> float:
        # TODO: сумма cost_rub записей с outcome == OUTCOME_FAILED — деньги, потраченные впустую (до 6 знаков)
        ...

    def usage_by_model(self) -> dict[str, dict[str, float]]:
        # TODO: {модель: {"calls": число записей, "input_tokens", "output_tokens", "cost_rub"}}
        #       calls — число ПОПЫТОК (записей), не provider_calls
        ...


@dataclass(frozen=True)
class OutputRetryResult:
    result: ContractResult              # итог в том же виде, что у generate_with_contract
    log: AttemptLog
    stop_reason: str                    # STOP_*


# --------------------------------------------------------------------------
# Повторы провайдера внутри одной попытки (готово, не менять)
# --------------------------------------------------------------------------


class ProviderRetryClient:
    """LLMClient-обёртка: каждый вызов complete() выполняется «с повторами провайдера» (429/5xx, backoff, retry budget
    из app/routing/retry.py, курс 5). Для цикла из этого модуля вся такая серия — ОДНА попытка по выводу.
    Сколько раз реально звали провайдера, видно в last_calls."""

    def __init__(self, inner: LLMClient, runner: ProviderRetryRunner) -> None:
        self._inner = inner
        self._runner = runner
        self.last_calls = 0

    def complete(self, request: GenerationRequest) -> LLMResponse:
        calls = 0

        def _once() -> LLMResponse:
            nonlocal calls
            calls += 1
            return self._inner.complete(request)

        try:
            return self._runner(_once)
        finally:
            self.last_calls = calls


def routing_retry_runner(
    budgets: Mapping[str, Any],
    *,
    model: str,
    policy: Any = None,
    **kwargs: Any,
) -> ProviderRetryRunner:
    """Готово: runner на базе RetryingCaller из app/routing/retry.py (нужно выполненное задание курса 5).
    Бюджет повторов провайдера — по модели; пауза/решение «повторять ли» — политика курса 5."""
    from app.routing.retry import RetryingCaller

    def _run(call: Callable[[], LLMResponse]) -> LLMResponse:
        caller = RetryingCaller(lambda _model, _timeout: call(), budgets, policy=policy, **kwargs)
        return caller(model)

    return _run


def calculator_cost_fn(calculator: Any) -> CostFn:
    """Готово: адаптер CostCalculator (app/routing/cost.py) к CostFn."""

    def _cost(model: str, input_tokens: int, output_tokens: int) -> float:
        return float(calculator.cost(model, input_tokens, output_tokens))

    return _cost


# --------------------------------------------------------------------------
# Проверка ответа, отпечатки, деньги
# --------------------------------------------------------------------------


def check_response(contract: ContractLike, text: str) -> tuple[Any, ContractFailure | None]:
    """Готово: разбор + валидация. (значение, None) при успехе, (None, ContractFailure) при сбое."""
    try:
        data = contract.parse(text)
    except ParseError as exc:
        return None, ContractFailure(STAGE_PARSE, str(exc), raw_text=text, contract_id=contract.contract_id)
    try:
        value = contract.validate(data)
    except ContractValidationError as exc:
        return None, ContractFailure(
            STAGE_VALIDATE, str(exc), raw_text=text, errors=tuple(exc.errors), contract_id=contract.contract_id
        )
    return value, None


def _fingerprint(text: str) -> str:
    """Готово: короткий отпечаток текста ответа."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def error_signature(failure: ContractFailure) -> str:
    # Устойчивый отпечаток ошибки: два сбоя «про одно и то же» дают одну строку, порядок ошибок не важен.
    # TODO: ключ = stage + "|" + отсортированные failure.errors через ";" (без дублей);
    #       если errors пусты — stage + "|" + message
    # TODO: вернуть первые 12 hex sha256 от этой строки (utf-8)
    ...


def budget_allows(spent_rub: float, last_attempt_cost_rub: float, max_cost_rub: float | None) -> bool:
    # TODO: max_cost_rub None -> True; иначе можно ли начать ещё одну попытку, если она обойдётся
    #       примерно как предыдущая: spent + last <= max (с допуском 1e-9)
    ...


def success_rate(p_first: float, p_retry: float, max_attempts: int) -> float:
    # Доля запросов, закончившихся валидным выводом: первая попытка успешна с p_first,
    # каждая из (max_attempts - 1) повторных — с p_retry (условно, после провала предыдущих).
    # TODO: вероятности вне [0, 1] или max_attempts < 1 -> ValueError
    # TODO: p_first + (1 - p_first) * (1 - (1 - p_retry) ** (max_attempts - 1))
    ...


def expected_cost(
    p_first: float,
    p_retry: float,
    cost_first: float,
    cost_retry: float,
    max_attempts: int,
) -> float:
    # Средняя стоимость одного запроса. Повтор происходит, только если все предыдущие попытки провалились.
    # TODO: те же проверки, что в success_rate; отрицательные стоимости -> ValueError
    # TODO: cost_first + (1 - p_first) * cost_retry * sum((1 - p_retry) ** k for k in range(max_attempts - 1))
    #       (k-я повторная попытка выполняется, если провалились первая и k повторов до неё)
    ...


# --------------------------------------------------------------------------
# Цикл повторов — ВАШЕ ГЛАВНОЕ ЗАДАНИЕ
# --------------------------------------------------------------------------


def call_with_output_retry(
    contract: ContractLike,
    client: LLMClient,
    prompt: str,
    *,
    cost_fn: CostFn,
    policy: OutputRetryPolicy | None = None,
    model: str | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> OutputRetryResult:
    # policy None -> OutputRetryPolicy(). base_temperature и base_mode берутся из contract.generation_params
    # (ключи PARAM_TEMPERATURE и PARAM_MODE; mode может быть строкой или StructuredMode).
    # Цикл по попыткам 1..policy.max_attempts:
    # TODO: plan = build_plan(...); request = apply_plan(contract, prompt, plan)
    # TODO: до первой попытки и перед каждым повтором — условия остановки (в этом порядке):
    #       - attempt > 1 и plan.varied пуст и температура попытки равна 0 (детерминированная генерация):
    #         STOP_NO_VARIATION — повтор того же запроса даст тот же ответ, платить за него нельзя
    #       - attempt > 1 и не budget_allows(...) по накопленной стоимости и стоимости последней попытки:
    #         STOP_BUDGET
    # TODO: t0 = clock(); response = client.complete(request); исключение клиента -> записать попытку
    #       (outcome failed, stage STAGE_GENERATION, токены 0, cost 0) и остановиться с STOP_GENERATION_ERROR:
    #       ошибка провайдера — зона RetryingCaller/FallbackChain курса 5, а не повтора по выводу
    #       (иначе слои перемножаются: 3 попытки по выводу × 3 попытки провайдера = 9 вызовов)
    # TODO: модель попытки = response.model или plan.model или model или ""; стоимость = cost_fn(модель, in, out);
    #       provider_calls = getattr(client, "last_calls", 1)
    # TODO: value, failure = check_response(contract, response.text)
    # TODO: AttemptRecord (purpose PURPOSE_GENERATION, temperature/mode/varied из plan, error_signature и error_count
    #       из failure, output_fingerprint текста ответа, latency_s = clock() - t0);
    #       duplicate_of_previous — отпечаток совпал с отпечатком предыдущей попытки
    # TODO: успех -> ContractResult(ok=True, value=value, contract_id=..., raw_text=..., attempts=число попыток,
    #       input_tokens/output_tokens — СУММА по журналу, model — последней попытки), STOP_SUCCESS
    # TODO: провал и duplicate_of_previous при policy.stop_on_repeat -> STOP_REPEATED_OUTPUT
    # TODO: цикл закончился без успеха -> STOP_MAX_ATTEMPTS
    # TODO: при любой остановке без успеха применить decision = contract.on_failure(последний failure) ровно как
    #       generate_with_contract: RAISE -> ContractError(failure); RETURN -> ContractResult(ok=False, failure=...,
    #       raw_text=..., attempts, суммарные токены); FALLBACK -> ContractResult(ok=True, value=fallback_value,
    #       fallback_used=True, failure=...). Для STOP_GENERATION_ERROR и STOP_NO_VARIATION failure — последний сбой
    # TODO: вернуть OutputRetryResult(result, log, stop_reason)
    ...
