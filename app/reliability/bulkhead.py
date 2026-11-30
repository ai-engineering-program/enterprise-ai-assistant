from __future__ import annotations

import asyncio
import math
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from typing import AsyncIterator, Awaitable, Callable, Mapping, Sequence, TypeVar

from app.reliability.vtime import ClockFn

__all__ = [
    "REASON_QUEUE_FULL",
    "REASON_WAIT_TIMEOUT",
    "QUOTA_OK",
    "QUOTA_OVER_CEILING",
    "QUOTA_NO_BORROW",
    "QUOTA_POOL_EXHAUSTED",
    "QUOTA_TOO_LARGE",
    "DEFAULT_HEADROOM",
    "DEFAULT_WINDOW_S",
    "BulkheadRejected",
    "CompartmentConfig",
    "CompartmentStats",
    "Compartment",
    "Bulkhead",
    "QuotaShare",
    "QuotaDecision",
    "QuotaStats",
    "TpmAllocator",
    "littles_law_in_flight",
    "compartment_size",
    "capacity_rps",
    "queue_size_for_wait",
    "fair_guarantees",
]

T = TypeVar("T")

# Причины отказа отсека (поле BulkheadRejected.reason).
REASON_QUEUE_FULL = "queue_full"        # все слоты заняты и очередь ожидания заполнена: отказ мгновенный
REASON_WAIT_TIMEOUT = "wait_timeout"    # простояли в очереди дольше допустимого и не дождались слота

# Причины решения аллокатора TPM (поле QuotaDecision.reason).
QUOTA_OK = "ok"
QUOTA_OVER_CEILING = "over_ceiling"          # отсек упёрся в собственный потолок max_tpm
QUOTA_NO_BORROW = "no_borrow"                # гарантия исчерпана, а заимствовать отсеку нельзя
QUOTA_POOL_EXHAUSTED = "pool_exhausted"      # свободного остатка нет: остальное зарезервировано чужими гарантиями
QUOTA_TOO_LARGE = "too_large"                # запрос больше потолка отсека: никогда не пройдёт

DEFAULT_HEADROOM = 1.3     # запас размера отсека над средней нагрузкой по закону Литтла
DEFAULT_WINDOW_S = 60.0    # окно учёта токенов: «токены в минуту»


class BulkheadRejected(Exception):
    """Отсек отказал вызову: слота нет и ждать нельзя (очередь полна) либо ждать пришлось слишком долго."""

    def __init__(self, compartment: str, reason: str, waited_s: float = 0.0) -> None:
        super().__init__(f"отсек {compartment!r}: {reason} (ждали {waited_s:.3f} с)")
        self.compartment = compartment
        self.reason = reason
        self.waited_s = waited_s


# --------------------------------------------------------------------------
# Расчёт размеров
# --------------------------------------------------------------------------


def _check_finite(**values: float) -> None:
    for name, value in values.items():
        if math.isnan(value) or math.isinf(value):
            raise ValueError(f"{name} должен быть конечным числом, получено {value}")


def littles_law_in_flight(rate_rps: float, mean_hold_s: float) -> float:
    # TODO: закон Литтла: среднее число одновременных вызовов L = rate_rps * mean_hold_s.
    #       rate_rps < 0, mean_hold_s <= 0, NaN или бесконечность -> ValueError (_check_finite уже готов)
    ...


def compartment_size(
    rate_rps: float, mean_hold_s: float, headroom: float = DEFAULT_HEADROOM, minimum: int = 1
) -> int:
    # TODO: headroom < 1 или minimum < 1 -> ValueError
    # TODO: размер = max(minimum, ceil(round(L * headroom, 9))): округление до 9 знаков убирает «шум» float
    #       (5 * 2 * 1.3 = 13.000000000000002 не должно давать 14 слотов)
    ...


def capacity_rps(limit: int, mean_hold_s: float) -> float:
    # TODO: максимальная интенсивность, которую отсек выдерживает без очереди: limit / mean_hold_s
    #       limit < 1 или mean_hold_s <= 0 -> ValueError
    ...


def queue_size_for_wait(limit: int, mean_hold_s: float, max_wait_s: float) -> int:
    # TODO: самый длинный допустимый хвост очереди q, при котором ожидание нового запроса (q + 1) * mean_hold_s / limit
    #       не больше max_wait_s: q = floor(round(max_wait_s * limit / mean_hold_s, 9)) - 1, но не меньше 0
    #       limit < 1, mean_hold_s <= 0, max_wait_s < 0 -> ValueError
    ...


def fair_guarantees(
    total_tpm: int, weights: Mapping[str, float], *, reserve_fraction: float = 0.0
) -> dict[str, int]:
    # TODO: total_tpm <= 0, пустые weights или reserve_fraction вне [0, 1) -> ValueError;
    #       вес <= 0, NaN или бесконечность -> ValueError
    # TODO: pool = total_tpm * (1 - reserve_fraction); гарантия отсека = floor(round(pool * weight / sum(weights), 9)).
    #       Остаток от округления вниз и reserve_fraction остаются свободными в общем пуле
    ...


# --------------------------------------------------------------------------
# Отсеки конкурентности
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class CompartmentConfig:
    name: str
    limit: int
    max_waiting: int = 0
    wait_timeout_s: float = 0.0

    def __post_init__(self) -> None:
        if not self.name or self.name != self.name.strip():
            raise ValueError("name: непустая строка без пробелов по краям")
        if self.limit < 1:
            raise ValueError("limit должен быть >= 1")
        if self.max_waiting < 0:
            raise ValueError("max_waiting не может быть отрицательным")
        if math.isnan(self.wait_timeout_s) or math.isinf(self.wait_timeout_s) or self.wait_timeout_s < 0:
            raise ValueError("wait_timeout_s: конечное число >= 0")


@dataclass(frozen=True)
class CompartmentStats:
    name: str
    limit: int
    in_flight: int
    waiting: int
    admitted: int = 0
    completed: int = 0
    rejected_queue_full: int = 0
    rejected_wait_timeout: int = 0
    wait_total_s: float = 0.0

    @property
    def utilization(self) -> float:
        return self.in_flight / self.limit

    @property
    def rejected(self) -> int:
        return self.rejected_queue_full + self.rejected_wait_timeout

    @property
    def rejection_rate(self) -> float:
        total = self.admitted + self.rejected
        return self.rejected / total if total else 0.0

    @property
    def mean_wait_s(self) -> float:
        return self.wait_total_s / self.admitted if self.admitted else 0.0


class Compartment:
    def __init__(self, config: CompartmentConfig, *, clock: ClockFn | None = None) -> None:
        # TODO: сохранить config и clock (None -> время event loop); asyncio.Semaphore(config.limit);
        #       счётчики: in_flight, waiting, admitted, completed, rejected_full, rejected_timeout, wait_total_s
        ...

    @property
    def config(self) -> CompartmentConfig:
        # TODO: вернуть конфигурацию
        ...

    @property
    def name(self) -> str:
        # TODO: имя отсека
        ...

    @property
    def in_flight(self) -> int:
        # TODO: сколько слотов занято сейчас
        ...

    @property
    def waiting(self) -> int:
        # TODO: сколько вызовов стоит в очереди перед слотом
        ...

    async def acquire(self, max_wait_s: float | None = None) -> float:
        # TODO: вернуть, сколько секунд пришлось ждать слот (по self._clock или asyncio.get_running_loop().time())
        # TODO: 1. слот свободен (семафор не заблокирован: sem.locked() is False, чужих ожидающих нет) ->
        #          занять сразу, in_flight += 1, admitted += 1, вернуть 0.0; max_wait_s не учитывается
        # TODO: 2. таймаут ожидания = config.wait_timeout_s, а если задан max_wait_s (остаток дедлайна) —
        #          min(wait_timeout_s, max(0, max_wait_s)): дедлайн ограничивает ожидание, но не продлевает его
        # TODO: 3. waiting >= config.max_waiting -> rejected_full += 1, BulkheadRejected(name, REASON_QUEUE_FULL)
        # TODO: 4. таймаут <= 0 -> rejected_timeout += 1, BulkheadRejected(name, REASON_WAIT_TIMEOUT); в очередь не вставать
        # TODO: 5. встать в очередь (waiting += 1) и ждать семафор под asyncio.timeout(таймаут). По TimeoutError ->
        #          rejected_timeout += 1, BulkheadRejected(name, REASON_WAIT_TIMEOUT, waited_s=прошедшее время).
        #          waiting -= 1 должно выполняться ВСЕГДА (и при таймауте, и при отмене задачи): finally
        # TODO: 6. слот получен: in_flight += 1, admitted += 1, wait_total_s += ожидание; вернуть ожидание
        ...

    def release(self) -> None:
        # TODO: in_flight <= 0 -> ValueError; иначе in_flight -= 1, completed += 1, вернуть слот семафору
        ...

    @asynccontextmanager
    async def slot(self, max_wait_s: float | None = None) -> AsyncIterator[float]:
        # TODO: acquire(max_wait_s) -> yield время ожидания -> release() в finally (слот возвращается и при исключении)
        ...
        yield 0.0

    def stats(self) -> CompartmentStats:
        # TODO: собрать CompartmentStats из текущих счётчиков
        ...


class Bulkhead:
    def __init__(self, configs: Sequence[CompartmentConfig], *, clock: ClockFn | None = None) -> None:
        # TODO: пустой список или повтор имени -> ValueError; по одному Compartment на конфиг (в порядке конфигов)
        ...

    @property
    def names(self) -> tuple[str, ...]:
        # TODO: имена отсеков в порядке создания
        ...

    def compartment(self, name: str) -> Compartment:
        # TODO: отсек по имени; неизвестное имя -> KeyError
        ...

    def slot(self, name: str, max_wait_s: float | None = None):
        # TODO: async context manager отсека name (делегируйте Compartment.slot)
        ...

    async def run(
        self, name: str, call: Callable[[], Awaitable[T]], *, max_wait_s: float | None = None
    ) -> T:
        # TODO: выполнить call() внутри слота отсека; слот освобождается и при исключении call
        ...

    def stats(self) -> dict[str, CompartmentStats]:
        # TODO: снимок статистики по всем отсекам (ключ — имя отсека)
        ...


# --------------------------------------------------------------------------
# Распределение TPM-квоты
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class QuotaShare:
    name: str
    guaranteed_tpm: int = 0
    max_tpm: int | None = None
    can_borrow: bool = True

    def __post_init__(self) -> None:
        if not self.name or self.name != self.name.strip():
            raise ValueError("name: непустая строка без пробелов по краям")
        if self.guaranteed_tpm < 0:
            raise ValueError("guaranteed_tpm не может быть отрицательным")
        if self.max_tpm is not None and (self.max_tpm <= 0 or self.max_tpm < self.guaranteed_tpm):
            raise ValueError("max_tpm должен быть > 0 и не меньше guaranteed_tpm")


@dataclass(frozen=True)
class QuotaDecision:
    name: str
    tokens: int
    allowed: bool
    reason: str
    borrowed: int = 0
    retry_after_s: float = 0.0


@dataclass(frozen=True)
class QuotaStats:
    name: str
    used_tpm: int
    guaranteed_tpm: int
    allowed_calls: int
    denied_calls: int

    @property
    def borrowed_tpm(self) -> int:
        return max(0, self.used_tpm - self.guaranteed_tpm)


class TpmAllocator:
    def __init__(
        self,
        total_tpm: int,
        shares: Sequence[QuotaShare],
        *,
        window_s: float = DEFAULT_WINDOW_S,
        clock: ClockFn,
    ) -> None:
        # TODO: total_tpm <= 0, window_s <= 0 или пустые shares -> ValueError; повтор имени -> ValueError;
        #       сумма guaranteed_tpm больше total_tpm -> ValueError
        # TODO: на каждую долю — очередь записей (момент, токены) и текущая сумма в окне; счётчики allowed / denied
        ...

    @property
    def total_tpm(self) -> int:
        # TODO: вся квота провайдера
        ...

    @property
    def names(self) -> tuple[str, ...]:
        # TODO: имена долей в порядке создания
        ...

    def share(self, name: str) -> QuotaShare:
        # TODO: доля по имени; неизвестное -> KeyError
        ...

    def used(self, name: str) -> int:
        # TODO: токены доли за последние window_s секунд (сначала удалить устаревшие записи). KeyError для неизвестной.
        #       Запись устарела, если момент <= clock() - window_s: ровно через window_s она уже не считается
        ...

    def free_pool(self) -> int:
        # TODO: total_tpm минус токены всех долей в окне
        ...

    def available(self, name: str) -> int:
        # TODO: максимум токенов, которые try_consume пропустил бы прямо сейчас одним вызовом:
        #       max(0, min(потолок - used, запас)), где запас = гарантия - used; если can_borrow, то запас не меньше
        #       free_pool - (неиспользованные гарантии ДРУГИХ долей). Потолок = min(max_tpm или total_tpm, total_tpm)
        ...

    def try_consume(self, name: str, tokens: int) -> QuotaDecision:
        # TODO: tokens <= 0 -> ValueError; неизвестная доля -> KeyError; сначала удалить устаревшие записи
        # TODO: tokens > потолок доли -> отказ QUOTA_TOO_LARGE, retry_after_s = math.inf
        # TODO: used + tokens > потолок -> отказ QUOTA_OVER_CEILING (retry_after — по старейшей записи ЭТОЙ доли)
        # TODO: used + tokens <= гарантии -> разрешить, borrowed = 0 (гарантия не зависит от соседей)
        # TODO: иначе нужно заимствовать: can_borrow == False -> отказ QUOTA_NO_BORROW (retry_after — по своей старейшей
        #       записи); иначе разрешить, только если сумма токенов всех долей + tokens + неиспользованные гарантии
        #       ДРУГИХ долей (max(0, гарантия - used) по каждой) не больше total_tpm, иначе отказ QUOTA_POOL_EXHAUSTED
        #       (retry_after — по старейшей записи среди ВСЕХ долей)
        # TODO: retry_after_s = старейшая запись + window_s - clock(), не меньше 0; записей нет -> 0.0
        # TODO: borrowed = used + tokens - max(гарантия, used): сколько токенов этого вызова сверх гарантии
        # TODO: разрешённый вызов записать (момент clock(), tokens) и увеличить allowed; отказ — только denied += 1,
        #       использование не меняется
        ...

    def set_guaranteed(self, name: str, guaranteed_tpm: int) -> QuotaShare:
        # TODO: заменить гарантию доли (dataclasses.replace; ошибки QuotaShare — ValueError). Сумма гарантий всех долей
        #       больше total_tpm -> ValueError. При любой ошибке состояние не меняется. Вернуть новую долю
        ...

    def stats(self) -> dict[str, QuotaStats]:
        # TODO: снимок по всем долям: токены в окне, гарантия, число разрешённых и отказанных вызовов
        ...
