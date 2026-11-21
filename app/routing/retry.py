from __future__ import annotations

import logging
import math
import random
import threading
import time
from collections import Counter
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Callable, Mapping, Sequence

from app.routing.fallback import (
    ACTION_BIGGER_CONTEXT,
    ACTION_RETRY,
    ACTION_STOP,
    RETRY_AFTER_MAX_S,
    FallbackChain,
    FallbackResult,
    call_with_fallback,
    classify_error,
)

__all__ = [
    "VERDICT_RETRY",
    "VERDICT_SWITCH",
    "VERDICT_STOP",
    "CODE_ATTEMPTS_EXHAUSTED",
    "CODE_BUDGET_EXHAUSTED",
    "CODE_NO_BUDGET",
    "CODE_NO_TIME",
    "CODE_DEADLINE",
    "CODE_PARTIAL",
    "CODE_NOT_IDEMPOTENT",
    "DEFAULT_MAX_ATTEMPTS",
    "DEFAULT_BASE_S",
    "DEFAULT_CAP_S",
    "DEFAULT_EXPECTED_CALL_S",
    "DEFAULT_CONNECTION_RETRIES",
    "DEFAULT_BUDGET_RATIO",
    "DEFAULT_BUDGET_BURST",
    "PartialResponseError",
    "RetryPolicy",
    "RetryVerdict",
    "backoff_delay",
    "parse_retry_after",
    "expected_attempts",
    "layered_attempts",
    "RetryBudget",
    "make_budgets",
    "AttemptDeadline",
    "should_retry",
    "RetryStats",
    "RetryingCaller",
    "call_with_retries_and_fallback",
]

logger = logging.getLogger(__name__)

# Решение политики повторов после неудачной попытки (результат should_retry).
VERDICT_RETRY = "retry"      # повторить на той же модели после паузы
VERDICT_SWITCH = "switch"    # на этой модели больше не пробуем: пусть цепочка (урок 6.1) идёт к следующей
VERDICT_STOP = "stop"        # остановиться совсем: ни повтор, ни запасная модель ошибку не исправят

# Коды причин, которые добавляет именно политика повторов (остальные берутся из classify_error).
CODE_ATTEMPTS_EXHAUSTED = "attempts_exhausted"
CODE_BUDGET_EXHAUSTED = "budget_exhausted"
CODE_NO_BUDGET = "no_budget"
CODE_NO_TIME = "no_time_for_retry"
CODE_DEADLINE = "deadline_exceeded"
CODE_PARTIAL = "partial_response"
CODE_NOT_IDEMPOTENT = "not_idempotent"

# Параметры, утверждённые Марией Воронцовой после разбора инцидента 10 декабря (урок 6.2).
DEFAULT_MAX_ATTEMPTS = 3          # всего попыток на одной модели: первая и не больше двух повторов
DEFAULT_BASE_S = 0.2              # верхняя граница паузы перед первым повтором
DEFAULT_CAP_S = 2.0               # потолок окна паузы
DEFAULT_EXPECTED_CALL_S = 1.0     # типичное время вызова; в приложении задаётся по модели и классу запроса
DEFAULT_CONNECTION_RETRIES = 1    # сколько раз повторяем после обрыва соединения
DEFAULT_BUDGET_RATIO = 0.1        # повторы не больше 10% от числа запросов к провайдеру
DEFAULT_BUDGET_BURST = 10.0       # запас жетонов на всплеск


class PartialResponseError(Exception):
    """Потоковый ответ оборван. delivered_chars — сколько знаков уже ушло пользователю."""

    def __init__(self, message: str = "", *, delivered_chars: int = 0) -> None:
        # TODO: передать message в super().__init__ и сохранить delivered_chars в атрибут с тем же именем
        ...


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = DEFAULT_MAX_ATTEMPTS
    base_s: float = DEFAULT_BASE_S
    cap_s: float = DEFAULT_CAP_S
    expected_call_s: float = DEFAULT_EXPECTED_CALL_S
    connection_retries: int = DEFAULT_CONNECTION_RETRIES
    retry_after_max_s: float = RETRY_AFTER_MAX_S

    def __post_init__(self) -> None:
        # TODO: ValueError, если max_attempts < 1, base_s <= 0, cap_s < base_s, expected_call_s < 0,
        #       connection_retries < 0 или retry_after_max_s < 0
        ...


@dataclass(frozen=True)
class RetryVerdict:
    action: str            # VERDICT_RETRY / VERDICT_SWITCH / VERDICT_STOP
    code: str              # код причины для журнала и метрик
    delay_s: float = 0.0   # пауза перед повтором (только для VERDICT_RETRY)


def backoff_delay(attempt: int, base_s: float, cap_s: float, rng: Callable[[], float]) -> float:
    # Экспоненциальная задержка с полным разбросом. attempt — номер ТОЛЬКО ЧТО неудавшейся попытки (первая = 1).
    # TODO: attempt < 1, base_s <= 0 или cap_s < base_s -> ValueError
    # TODO: окно = min(cap_s, base_s * 2 ** (attempt - 1)); результат = rng() * окно (rng() вызывается ровно один раз).
    #       Осторожно с очень большим attempt (например 5000): степень двойки не должна переполнить float
    ...


def parse_retry_after(value: str | None, *, now: datetime | None = None) -> float | None:
    # Заголовок Retry-After бывает числом секунд или датой HTTP (RFC 7231). Результат — секунды ожидания.
    # TODO: None, пустую строку и пробелы -> None
    # TODO: число (целое или дробное) >= 0 -> float; отрицательное, NaN и бесконечность -> None
    # TODO: иначе разобрать как дату (email.utils.parsedate_to_datetime; дата без пояса считается UTC),
    #       вернуть секунды от now (по умолчанию — текущий момент UTC), но не меньше 0.0; не разобралось -> None
    ...


def expected_attempts(p: float, max_attempts: int) -> float:
    # Среднее число попыток на один запрос, если каждая попытка независимо заканчивается отказом с вероятностью p.
    # TODO: p вне [0, 1] или max_attempts < 1 -> ValueError
    # TODO: p == 1 -> max_attempts; иначе (1 - p ** max_attempts) / (1 - p)
    ...


def layered_attempts(layers: Sequence[int]) -> int:
    # Сколько попыток дойдёт до провайдера, если КАЖДЫЙ слой повторяет независимо (клиент × маршрутизатор × SDK × прокси).
    # TODO: произведение числа попыток слоёв; пустой список -> 1; слой меньше 1 -> ValueError
    ...


class RetryBudget:
    """Бюджет повторов: корзина с жетонами (token bucket) для одного провайдера в одном процессе.

    Каждый запрос добавляет ratio жетона (до burst), каждый повтор тратит один. Дополнительно корзина может
    пополняться по времени (min_rate_per_s жетонов в секунду) — чтобы при малом трафике повторы не пропадали совсем.
    """

    def __init__(
        self,
        ratio: float = DEFAULT_BUDGET_RATIO,
        burst: float = DEFAULT_BUDGET_BURST,
        min_rate_per_s: float = 0.0,
        clock: Callable[[], float] = time.monotonic,
        initial: float | None = None,
    ) -> None:
        # TODO: ratio вне [0, 1], burst < 1 или min_rate_per_s < 0 -> ValueError
        # TODO: сохранить параметры и clock; блокировка threading.Lock; жетонов сначала initial (по умолчанию burst,
        #       но в пределах от 0 до burst); запомнить момент последнего пополнения; счётчики requests, spent, denied
        ...

    def on_request(self) -> None:
        # TODO: под блокировкой: пополнить по времени, посчитать запрос, добавить ratio жетона (не больше burst)
        ...

    def try_spend(self, cost: float = 1.0) -> bool:
        # TODO: cost <= 0 -> ValueError
        # TODO: под блокировкой: пополнить по времени; если жетонов хватает — списать cost и вернуть True (spent += 1),
        #       иначе denied += 1 и False. Осторожно: десять раз по 0,1 в float дают 0,9999999999999999,
        #       и это должно считаться «одним жетоном» (допуск порядка 1e-9)
        ...

    @property
    def tokens(self) -> float:
        # TODO: текущее число жетонов (после пополнения по времени)
        ...

    def snapshot(self) -> dict[str, Any]:
        # TODO: {"tokens" (4 знака), "requests", "spent", "denied"}
        ...

    def _refill(self) -> None:
        # TODO: вызывается под блокировкой. Прибавить (прошло_секунд * min_rate_per_s) жетонов, не больше burst;
        #       запомнить новый момент. Если часы пошли назад — ничего не менять и не уходить в минус
        ...


def make_budgets(
    models: Sequence[str],
    *,
    ratio: float = DEFAULT_BUDGET_RATIO,
    burst: float = DEFAULT_BUDGET_BURST,
    min_rate_per_s: float = 0.0,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, RetryBudget]:
    # TODO: по отдельной (независимой) корзине на каждую модель: бюджет считается на провайдера, а не на всех сразу
    ...


class AttemptDeadline:
    """Срок попыток на одной модели: меньшее из «остатка срока запроса» и «доли срока, выданной звену цепочки»."""

    def __init__(
        self,
        remaining_s: Callable[[], float] | None,
        timeout_s: float | None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        # remaining_s — остаток срока ВСЕГО запроса (как в call_with_fallback); timeout_s — доля, выданная звену.
        # TODO: timeout_s задан и <= 0 -> ValueError; запомнить момент окончания окна звена = clock() + timeout_s
        ...

    def remaining(self) -> float:
        # TODO: меньшее из доступных значений (остаток запроса, остаток окна звена), не меньше 0.0;
        #       ничего не задано -> math.inf
        ...

    def call_timeout(self) -> float | None:
        # TODO: таймаут для вызова клиента: remaining(), а если срок не ограничен (inf) — None
        ...


def should_retry(
    error: BaseException,
    attempt: int,
    deadline: Any,
    budget: RetryBudget | None,
    policy: RetryPolicy | None = None,
    *,
    rng: Callable[[], float] = random.random,
    classify: Callable[[BaseException], Any] = classify_error,
    idempotent: bool = True,
    expected_call_s: float | None = None,
) -> RetryVerdict:
    # attempt — номер только что неудавшейся попытки (первая = 1). deadline — любой объект с методом remaining()
    # (Deadline из урока 4.4, AttemptDeadline) или None (срок не ограничен). policy None -> RetryPolicy().
    # Порядок проверок важен: жетон бюджета тратится ТОЛЬКО если все остальные проверки пройдены.
    # TODO: attempt < 1 -> ValueError
    # TODO: PartialResponseError: delivered_chars > 0 -> VERDICT_STOP, CODE_PARTIAL (пользователь уже видит текст,
    #       прозрачный повтор невозможен). delivered_chars == 0 — как обрыв соединения: код "connection"
    # TODO: иначе info = classify(error): ACTION_STOP -> VERDICT_STOP с info.code;
    #       ACTION_BIGGER_CONTEXT -> VERDICT_SWITCH с info.code
    # TODO: idempotent=False и код не "rate_limited" -> VERDICT_STOP, CODE_NOT_IDEMPOTENT
    #       (повторять можно только отказ до начала обработки)
    # TODO: что вообще можно повторять на той же модели:
    #   - код "rate_limited" и info.action == ACTION_RETRY (короткое Retry-After): если retry_after больше
    #     policy.retry_after_max_s -> VERDICT_SWITCH, "rate_limited"
    #   - код "connection": повторяем, пока attempt <= policy.connection_retries, иначе VERDICT_SWITCH, "connection"
    #   - всё остальное (таймаут, 5xx, 429 без короткого ожидания) -> VERDICT_SWITCH с info.code
    # TODO: attempt >= policy.max_attempts -> VERDICT_SWITCH, CODE_ATTEMPTS_EXHAUSTED
    # TODO: пауза = backoff_delay(attempt, policy.base_s, policy.cap_s, rng); для 429 с Retry-After пауза = Retry-After + эта
    #       величина (Retry-After — нижняя граница, разброс — сверху)
    # TODO: остаток = deadline.remaining() (нет срока -> бесконечность). Остаток <= 0 -> VERDICT_STOP, CODE_DEADLINE;
    #       остаток < пауза + ожидаемое время вызова (expected_call_s или policy.expected_call_s) ->
    #       VERDICT_SWITCH, CODE_NO_TIME
    # TODO: budget None -> VERDICT_SWITCH, CODE_NO_BUDGET; budget.try_spend() == False -> VERDICT_SWITCH,
    #       CODE_BUDGET_EXHAUSTED
    # TODO: иначе RetryVerdict(VERDICT_RETRY, код ошибки, пауза)
    ...


class RetryStats:
    """Счётчики решений политики повторов для GET /metrics/routing и тревог."""

    def __init__(self) -> None:
        # TODO: блокировка threading.Lock; Counter повторов по моделям; Counter переключений и остановок по ключу
        #       "<модель>:<код>"; счётчик отказов бюджета
        ...

    def record(self, model: str, verdict: RetryVerdict) -> None:
        # TODO: под блокировкой учесть решение: retry -> повторы модели; switch -> переключения "<модель>:<код>";
        #       stop -> остановки "<модель>:<код>"; код CODE_BUDGET_EXHAUSTED -> ещё и счётчик отказов бюджета
        ...

    def retries(self, model: str) -> int:
        # TODO: сколько повторов сделано на модели (нет модели -> 0)
        ...

    def snapshot(self) -> dict[str, Any]:
        # TODO: {"retries": {...}, "switches": {...}, "stops": {...}, "budget_denied": число}; словари по ключу
        ...


class RetryingCaller:
    """Клиент модели с политикой повторов. Один экземпляр — на один логический запрос.

    Его можно передать в call_with_fallback как call(model, timeout_s): повторы идут ВНУТРИ звена цепочки,
    а когда политика говорит «переключиться» или «остановиться», исключение уходит наверх, и решает цепочка.
    """

    def __init__(
        self,
        call: Callable[[str, float | None], Any],
        budgets: Mapping[str, RetryBudget],
        *,
        policy: RetryPolicy | None = None,
        remaining_s: Callable[[], float] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        rng: Callable[[], float] = random.random,
        clock: Callable[[], float] = time.monotonic,
        classify: Callable[[BaseException], Any] = classify_error,
        stats: RetryStats | None = None,
        idempotent: bool = True,
        expected_call_s: float | None = None,
    ) -> None:
        # TODO: сохранить аргументы в атрибуты с теми же именами (policy None -> RetryPolicy());
        #       self.retries: dict[str, int] — сколько повторов сделано на каждой модели в этом запросе
        ...

    def __call__(self, model: str, timeout_s: float | None = None) -> Any:
        # TODO: budget = budgets.get(model); есть бюджет -> budget.on_request() (один раз на вызов, не на попытку)
        # TODO: window = AttemptDeadline(remaining_s, timeout_s, clock); attempt = 1
        # TODO: цикл: вызвать call(model, window.call_timeout()); успех -> вернуть значение
        # TODO: исключение (Exception, но не KeyboardInterrupt) -> verdict = should_retry(исключение, attempt, window, budget,
        #       policy, rng=..., classify=..., idempotent=..., expected_call_s=...); stats.record(model, verdict), если stats есть
        # TODO: verdict.action != VERDICT_RETRY -> пробросить ТО ЖЕ исключение (raise без аргументов)
        # TODO: иначе self.retries[model] += 1, sleep(verdict.delay_s), attempt += 1 и новая попытка
        ...


def call_with_retries_and_fallback(
    chain: FallbackChain,
    call: Callable[[str, float | None], Any],
    *,
    budgets: Mapping[str, RetryBudget],
    policy: RetryPolicy | None = None,
    remaining_s: Callable[[], float] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    rng: Callable[[], float] = random.random,
    clock: Callable[[], float] = time.monotonic,
    stats: RetryStats | None = None,
    idempotent: bool = True,
    expected_call_s: float | None = None,
    **fallback_kwargs: Any,
) -> FallbackResult:
    # Повторы на модели + переключение по цепочке: ровно ОДИН слой повторов (этот), SDK и прокси повторов не делают.
    # TODO: caller = RetryingCaller(...); result = call_with_fallback(chain, caller, remaining_s=remaining_s,
    #       clock=clock, **fallback_kwargs) — call_with_fallback из урока 6.1 менять не нужно
    # TODO: к result.reason СЛЕВА добавить сегменты "retried:<модель>:<число повторов>" для моделей, на которых были
    #       повторы (в порядке chain.models()), через ";". Повторов не было -> result без изменений.
    #       Используйте dataclasses.replace: FallbackResult неизменяем
    ...
