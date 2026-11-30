from __future__ import annotations

import asyncio
import contextvars
import hashlib
import math
import random
import threading
import time
from collections import Counter
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, TypeVar

from app.reliability.deadline import remaining_s as deadline_remaining_s
from app.reliability.vtime import ClockFn, SleepFn
from app.routing.latency_guard import DeadlineExceeded
from app.routing.retry import DEFAULT_BUDGET_BURST, DEFAULT_BUDGET_RATIO, RetryPolicy

__all__ = [
    "CODE_RETRY",
    "CODE_DEADLINE",
    "CODE_NO_TIME",
    "CODE_ATTEMPTS_EXHAUSTED",
    "CODE_BUDGET_EXHAUSTED",
    "CODE_NO_BUDGET",
    "CODE_NOT_RETRYABLE",
    "CODE_NOT_IDEMPOTENT",
    "CODE_RETRY_AFTER_TOO_LONG",
    "CODE_PARTIAL",
    "CODE_UNKNOWN",
    "jittered_backoff",
    "parse_retry_after_s",
    "retry_after_of",
    "expected_attempts_per_request",
    "load_amplification",
    "budget_amplification_cap",
    "idempotency_key",
    "GlobalRetryBudget",
    "ErrorClass",
    "classify_for_retry",
    "RetryDecision",
    "decide_retry",
    "retry_owner",
    "retries_allowed",
    "retry_scope",
    "RetryStats",
    "RetryExecutor",
]

T = TypeVar("T")

# Коды причин (поле RetryDecision.code). Для решения «повторить» это код ошибки: rate_limited, server_error...
CODE_RETRY = "retry"
CODE_DEADLINE = "deadline_exceeded"
CODE_NO_TIME = "no_time_for_retry"
CODE_ATTEMPTS_EXHAUSTED = "attempts_exhausted"
CODE_BUDGET_EXHAUSTED = "budget_exhausted"
CODE_NO_BUDGET = "no_budget"
CODE_NOT_RETRYABLE = "not_retryable"
CODE_NOT_IDEMPOTENT = "not_idempotent"
CODE_RETRY_AFTER_TOO_LONG = "retry_after_too_long"
CODE_PARTIAL = "partial_response"
CODE_UNKNOWN = "unknown_error"


# ---------------------------------------------------------------------------
# Задание 1: формулы, Retry-After, ключ идемпотентности, бюджет ретраев
# ---------------------------------------------------------------------------


def jittered_backoff(attempt: int, base_s: float, cap_s: float, rng: Callable[[], float]) -> float:
    # attempt — номер ТОЛЬКО ЧТО неудавшейся попытки (первая = 1).
    # TODO: attempt < 1, base_s <= 0 или cap_s < base_s -> ValueError
    # TODO: окно = min(cap_s, base_s * 2 ** (attempt - 1)); результат = rng() * окно (full jitter, rng() — ровно один раз).
    #       Осторожно с очень большим attempt (5000): степень двойки не должна переполнить float
    ...


def parse_retry_after_s(value: str | float | int | None, *, now: datetime | None = None) -> float | None:
    # TODO: None и bool -> None; число (int/float) >= 0 и конечное -> float, иначе None
    # TODO: строка: пустая/пробелы -> None; число в строке (" 1.5 ") -> как число; отрицательное, nan, inf -> None
    # TODO: иначе дата HTTP (email.utils.parsedate_to_datetime; без пояса — UTC): секунды от now
    #       (по умолчанию текущий момент UTC), не меньше 0.0; не разобралось -> None
    ...


def retry_after_of(error: BaseException) -> float | None:
    # TODO: атрибут error.retry_after_s (если разбирается parse_retry_after_s), иначе заголовок "retry-after"
    #       в error.headers (Mapping; имя регистронезависимо). Нет ни того, ни другого -> None
    ...


def expected_attempts_per_request(p: float, max_attempts: int) -> float:
    # Среднее число попыток на запрос, если каждая попытка независимо отказывает с вероятностью p.
    # TODO: p вне [0, 1] или max_attempts < 1 -> ValueError
    # TODO: p == 1 -> max_attempts; иначе (1 - p ** max_attempts) / (1 - p)
    ...


def load_amplification(layers: Sequence[int], failure_rate: float = 1.0) -> float:
    # Во сколько раз растёт число вызовов провайдера, если КАЖДЫЙ слой повторяет независимо.
    # layers — число попыток слоёв, от ближайшего к провайдеру (SDK) к внешнему (агент).
    # TODO: failure_rate вне [0, 1] или слой меньше 1 -> ValueError; пустой список -> 1.0
    # TODO: q = failure_rate; для каждого слоя n: итог *= expected_attempts_per_request(q, n); q = q ** n
    #       (слой n делает вызовы нижнего слоя, который целиком отказывает с вероятностью q)
    ...


def budget_amplification_cap(ratio: float) -> float:
    # TODO: ratio вне [0, 1] -> ValueError; иначе верхняя граница усиления при бюджете: 1 + ratio
    ...


def idempotency_key(request_id: str, operation: str, payload: str = "") -> str:
    # Ключ ОДИН на все попытки одной операции — тогда сервер-получатель не выполнит её дважды.
    # TODO: пустые request_id или operation -> ValueError
    # TODO: sha256 от "\x1f".join((request_id, operation, payload)) в UTF-8; первые 32 hex-символа
    ...


class GlobalRetryBudget:
    """Бюджет ретраев: token bucket. Запрос добавляет ratio жетона (до burst), ретрай тратит один.

    Опционально пополняется по времени (min_rate_per_s жетонов в секунду), чтобы при малом трафике ретраи не исчезали.
    """

    def __init__(
        self,
        ratio: float = DEFAULT_BUDGET_RATIO,
        burst: float = DEFAULT_BUDGET_BURST,
        min_rate_per_s: float = 0.0,
        clock: ClockFn = time.monotonic,
        initial: float | None = None,
    ) -> None:
        # TODO: ratio вне [0, 1], burst < 1 или min_rate_per_s < 0 -> ValueError
        # TODO: сохранить параметры (ratio, burst как float, min_rate_per_s), clock, threading.Lock;
        #       жетонов сначала initial (по умолчанию burst, в пределах от 0 до burst); момент последнего пополнения;
        #       публичные счётчики requests, spent, denied = 0
        ...

    def on_request(self) -> None:
        # TODO: под блокировкой: пополнить по времени, requests += 1, добавить ratio жетона (не больше burst)
        ...

    def try_spend(self, cost: float = 1.0) -> bool:
        # TODO: cost <= 0 -> ValueError
        # TODO: под блокировкой: пополнить по времени; если жетонов хватает (допуск 1e-9: десять раз по 0.1 — это 1.0) —
        #       списать, spent += 1, True; иначе denied += 1, False
        ...

    @property
    def tokens(self) -> float:
        # TODO: текущее число жетонов после пополнения по времени
        ...

    def retry_ratio(self) -> float:
        # TODO: spent / requests (нет запросов -> 0.0)
        ...

    def snapshot(self) -> dict[str, Any]:
        # TODO: {"tokens" (округлено до 4 знаков), "requests", "spent", "denied"}
        ...

    def _refill(self) -> None:
        # TODO: вызывается под блокировкой. Прибавить (прошло_секунд * min_rate_per_s), не больше burst,
        #       и запомнить момент. Часы пошли назад или не сдвинулись — ничего не менять
        ...


# ---------------------------------------------------------------------------
# Задание 2: классификация, решение, маркер «ретраи уже есть», исполнитель
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ErrorClass:
    retryable: bool
    code: str
    retry_after_s: float | None = None


def classify_for_retry(error: BaseException) -> ErrorClass:
    # Порядок проверок важен. Читаем поля по имени (getattr), как у ProviderError / ProviderFault.
    # TODO: DeadlineExceeded (в т.ч. RequestDeadlineExceeded) -> ErrorClass(False, CODE_DEADLINE)
    # TODO: уже отдано пользователю: delivered_chars или tokens_emitted > 0 -> ErrorClass(False, CODE_PARTIAL)
    # TODO: retry_after = retry_after_of(error); kind "connection"/"timeout" -> retryable, код = kind;
    #       kind "context_length"/"content_policy"/"insufficient_balance" -> не ретраится, код = kind
    # TODO: status (int, не bool): 429 -> retryable "rate_limited" (с retry_after); 408 -> "timeout";
    #       500..599 -> "server_error"; прочие 4xx -> не ретраится, "client_error"
    # TODO: встроенный TimeoutError -> retryable "timeout"; ConnectionError -> retryable "connection"
    # TODO: всё остальное (наш баг: KeyError, ValueError...) -> ErrorClass(False, CODE_UNKNOWN)
    ...


@dataclass(frozen=True)
class RetryDecision:
    retry: bool
    code: str
    delay_s: float = 0.0


def decide_retry(
    error: BaseException,
    attempt: int,
    *,
    budget: GlobalRetryBudget | None,
    policy: RetryPolicy | None = None,
    remaining_s: float | None = None,
    rng: Callable[[], float] = random.random,
    idempotent: bool = True,
    classify: Callable[[BaseException], ErrorClass] = classify_for_retry,
    expected_call_s: float | None = None,
) -> RetryDecision:
    # attempt — номер только что неудавшейся попытки (первая = 1). remaining_s=None -> остаток из контекста
    # (app.reliability.deadline.remaining_s; в контексте нет срока -> время не ограничено).
    # Жетон бюджета тратится ТОЛЬКО если все остальные проверки пройдены. Отказ -> RetryDecision(False, код).
    # TODO: attempt < 1 -> ValueError; policy None -> RetryPolicy()
    # TODO: info = classify(error); не retryable -> отказ с info.code
    # TODO: idempotent=False и код не "rate_limited" -> CODE_NOT_IDEMPOTENT
    # TODO: код "connection" и attempt > policy.connection_retries -> CODE_ATTEMPTS_EXHAUSTED
    # TODO: attempt >= policy.max_attempts -> CODE_ATTEMPTS_EXHAUSTED
    # TODO: info.retry_after_s > policy.retry_after_max_s -> CODE_RETRY_AFTER_TOO_LONG
    # TODO: delay = jittered_backoff(attempt, policy.base_s, policy.cap_s, rng); если есть Retry-After — прибавить
    #       его (нижняя граница, разброс сверху)
    # TODO: остаток (аргумент или из контекста); если он известен: <= 0 -> CODE_DEADLINE;
    #       меньше delay + (expected_call_s или policy.expected_call_s) -> CODE_NO_TIME
    # TODO: budget None -> CODE_NO_BUDGET; budget.try_spend() == False -> CODE_BUDGET_EXHAUSTED
    # TODO: иначе RetryDecision(True, info.code, delay)
    ...


_OWNER: contextvars.ContextVar[str | None] = contextvars.ContextVar("retry_owner", default=None)


def retry_owner() -> str | None:
    # TODO: имя слоя, который сейчас владеет ретраями, или None
    ...


def retries_allowed() -> bool:
    # TODO: True, если владельца ещё нет (можно стать им)
    ...


@contextmanager
def retry_scope(owner: str) -> Iterator[bool]:
    # TODO: пустой owner -> ValueError
    # TODO: владелец уже есть -> yield False и ничего не менять (вложенный слой ретраить не будет)
    # TODO: иначе установить маркер (ContextVar.set), yield True, в finally вернуть прежнее значение по токену
    ...


class RetryStats:
    def __init__(self) -> None:
        # TODO: публичные счётчики calls, attempts, retries, passthrough (int = 0);
        #       retries_by_code и give_ups — Counter[str]
        ...

    def record_call(self) -> None:
        # TODO: calls += 1
        ...

    def record_attempt(self) -> None:
        # TODO: attempts += 1
        ...

    def record_decision(self, decision: RetryDecision) -> None:
        # TODO: retry -> retries += 1 и retries_by_code[code] += 1; иначе give_ups[code] += 1
        ...

    def record_passthrough(self) -> None:
        # TODO: passthrough += 1
        ...

    def amplification(self) -> float:
        # TODO: attempts / calls (нет вызовов -> 1.0)
        ...

    def snapshot(self) -> dict[str, Any]:
        # TODO: {"calls", "attempts", "retries", "passthrough", "amplification" (4 знака),
        #        "retries_by_code": dict, "give_ups": dict}
        ...


class RetryExecutor:
    """Единственная точка ретраев запроса: await executor.call(lambda: provider.generate(...))."""

    def __init__(
        self,
        budget: GlobalRetryBudget,
        *,
        policy: RetryPolicy | None = None,
        owner: str = "reliability",
        sleep: SleepFn = asyncio.sleep,
        rng: Callable[[], float] = random.random,
        classify: Callable[[BaseException], ErrorClass] = classify_for_retry,
        stats: RetryStats | None = None,
        expected_call_s: float | None = None,
    ) -> None:
        # TODO: сохранить аргументы в атрибуты с теми же именами (policy None -> RetryPolicy(),
        #       stats None -> RetryStats())
        ...

    async def call(self, fn: Callable[[], Awaitable[T]], *, idempotent: bool = True) -> T:
        # TODO: with retry_scope(self.owner) as owns:
        # TODO: owns == False (выше уже есть слой ретраев): stats.record_passthrough(), record_call(), record_attempt();
        #       вернуть await fn() — один раз, без ретраев, исключение летит как есть; бюджет не трогать
        # TODO: owns == True: stats.record_call(); budget.on_request() ОДИН раз на вызов; attempt = 1
        # TODO: цикл: record_attempt(); return await fn(); на Exception (не BaseException: CancelledError не ловим)
        #       decision = decide_retry(...) со всеми настройками исполнителя и idempotent;
        #       stats.record_decision(decision); не retry -> raise (то же исключение);
        #       иначе await self.sleep(decision.delay_s); attempt += 1
        ...
