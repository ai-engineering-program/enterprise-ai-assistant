from __future__ import annotations

import asyncio
import math  # noqa: F401
import random
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar  # noqa: F401

from app.reliability.vtime import ClockFn, run_virtual  # noqa: F401

__all__ = [
    "HedgeError",
    "PartialResultError",
    "HedgeResult",
    "FanoutResult",
    "LatencyModel",
    "SimConfig",
    "SimulationReport",
    "slow_request_probability",
    "every_nth_request",
    "required_component_quantile",
    "hedge_rate_upper_bound",
    "percentile",
    "PercentileThreshold",
    "HedgeBudget",
    "attempt_latency_s",
    "hedged_call",
    "fanout_partial",
    "simulate",
]

T = TypeVar("T")


class HedgeError(Exception):
    """Базовая ошибка модуля."""


class PartialResultError(HedgeError):
    """К дедлайну набралось меньше успешных ответов, чем min_results."""

    def __init__(self, got: int, needed: int, partial: "FanoutResult") -> None:
        super().__init__(f"получено {got} ответов из {needed} необходимых")
        self.got = got
        self.needed = needed
        self.partial = partial


@dataclass(frozen=True)
class HedgeResult(Generic[T]):
    value: T
    winner: int  # номер победившей попытки: 0 — основная, 1.. — hedge
    launched: int  # сколько попыток запущено всего
    hedges: int  # сколько из них дублирующих (launched - 1)
    cancelled: int  # сколько проигравших отменено
    latency_s: float  # время от старта до победы


@dataclass(frozen=True)
class FanoutResult(Generic[T]):
    results: dict[int, T]  # индекс вызова -> значение (только успешные)
    missing: tuple[int, ...]  # не успели к дедлайну
    failed: tuple[int, ...]  # завершились исключением
    elapsed_s: float

    @property
    def complete(self) -> bool:
        return not self.missing and not self.failed


@dataclass(frozen=True)
class LatencyModel:
    """Готово: задержка одной попытки с тяжёлым хвостом (смесь двух режимов)."""

    median_s: float = 0.040
    sigma: float = 0.25
    slow_prob: float = 0.01
    slow_s: float = 0.9

    def sample(self, rng: random.Random) -> float:
        z = rng.gauss(0.0, 1.0)
        u = rng.random()
        jitter = rng.random()
        if u < self.slow_prob:
            return self.slow_s * (0.8 + 0.4 * jitter)
        return self.median_s * math.exp(self.sigma * z)


@dataclass(frozen=True)
class SimConfig:
    shards: int = 6
    requests: int = 2000
    latency: LatencyModel = field(default_factory=LatencyModel)
    seed: int = 7
    threshold_s: float | None = 0.060  # None — адаптивный порог по threshold_pct
    threshold_pct: float = 95.0
    max_hedges: int = 1  # 0 — без hedging (базовая линия)
    budget_ratio: float | None = 0.10  # None — без бюджета
    budget_burst: float = 10.0
    deadline_s: float | None = None  # None — ждать все шарды
    min_results: int | None = None  # None — нужны все шарды

    def __post_init__(self) -> None:
        if self.shards < 1 or self.requests < 1 or self.max_hedges < 0:
            raise ValueError("shards и requests >= 1, max_hedges >= 0")
        if self.threshold_s is not None and self.threshold_s <= 0:
            raise ValueError("threshold_s должен быть положительным")
        if self.deadline_s is not None and self.deadline_s <= 0:
            raise ValueError("deadline_s должен быть положительным")
        if self.min_results is not None and not 1 <= self.min_results <= self.shards:
            raise ValueError("min_results вне [1, shards]")


@dataclass(frozen=True)
class SimulationReport:
    requests: int
    p50_s: float
    p95_s: float
    p99_s: float
    primary_calls: int
    hedges: int
    extra_load_ratio: float  # hedges / primary_calls
    partial_share: float  # доля запросов, у которых не все шарды вернули ответ
    failed_share: float  # доля запросов с PartialResultError


# ---------------------------------------------------------------------------
# Задание 1: формулы
# ---------------------------------------------------------------------------


def slow_request_probability(p: float, n: int) -> float:
    # TODO: вероятность того, что хотя бы один из n независимых компонентов медленный: 1 - (1 - p) ** n
    # TODO: p вне [0, 1] или n < 1 -> ValueError
    raise NotImplementedError


def every_nth_request(p: float, n: int) -> float:
    # TODO: 1 / slow_request_probability(p, n): «каждый N-й запрос медленный»; при вероятности 0 -> math.inf
    raise NotImplementedError


def required_component_quantile(q: float, n: int) -> float:
    # TODO: какой квантиль компонента нужен, чтобы запрос из n компонентов уложился в квантиль q: q ** (1 / n)
    # TODO: q вне (0, 1) или n < 1 -> ValueError
    raise NotImplementedError


def hedge_rate_upper_bound(quantile: float, max_hedges: int) -> float:
    # TODO: верхняя оценка доли дублирующих запросов, если порог hedging = квантиль распределения
    #       (0 < quantile < 1): сумма (1 - quantile) ** k по k = 1..max_hedges; max_hedges = 0 -> 0.0
    # TODO: недопустимые аргументы -> ValueError
    raise NotImplementedError


def percentile(values: Sequence[float], pct: float) -> float:
    # TODO: перцентиль pct (0..100) с линейной интерполяцией между соседними элементами
    #       отсортированной копии (как numpy.percentile): позиция = (n - 1) * pct / 100
    # TODO: пустая выборка или pct вне [0, 100] -> ValueError; входную последовательность не менять
    raise NotImplementedError


# ---------------------------------------------------------------------------
# Задание 2: порог и бюджет
# ---------------------------------------------------------------------------


class PercentileThreshold:
    def __init__(
        self, pct: float = 95.0, *, window: int = 500, min_samples: int = 30, default_s: float = 0.1
    ) -> None:
        # TODO: проверить 0 < pct < 100, window >= 1, 1 <= min_samples <= window, default_s > 0 (иначе ValueError)
        # TODO: хранить скользящее окно последних window наблюдений
        ...

    def observe(self, latency_s: float) -> None:
        # TODO: добавить наблюдение в окно; отрицательное значение или NaN -> ValueError
        ...

    @property
    def samples(self) -> int:
        # TODO: сколько наблюдений сейчас в окне
        raise NotImplementedError

    def threshold_s(self) -> float:
        # TODO: пока наблюдений меньше min_samples — default_s, иначе percentile(окно, pct)
        raise NotImplementedError


class HedgeBudget:
    def __init__(self, ratio: float = 0.05, burst: float = 10.0) -> None:
        # TODO: ratio вне [0, 1] или burst < 0 -> ValueError
        # TODO: токены стартуют полными (= burst); счётчики requests, hedges, denied = 0
        ...

    @property
    def tokens(self) -> float:
        # TODO: текущее число токенов
        raise NotImplementedError

    @property
    def extra_load_ratio(self) -> float:
        # TODO: hedges / requests (0.0, если запросов не было)
        raise NotImplementedError

    def record_request(self) -> None:
        # TODO: requests += 1; токены += ratio, но не больше burst
        ...

    def try_acquire(self) -> bool:
        # TODO: если токенов >= 1 — списать 1, hedges += 1, вернуть True; иначе denied += 1 и False
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Задание 3: hedged_call и fanout_partial
# ---------------------------------------------------------------------------


def attempt_latency_s(model: LatencyModel, seed: int, request: int, shard: int, attempt: int) -> float:
    """Готово: задержка попытки не зависит от порядка планирования задач."""

    return model.sample(random.Random(f"{seed}:{request}:{shard}:{attempt}"))


async def hedged_call(
    call: Callable[[int], Awaitable[T]],
    *,
    threshold_s: float,
    max_hedges: int = 1,
    budget: HedgeBudget | None = None,
    clock: ClockFn | None = None,
) -> HedgeResult[T]:
    # call(i) — запуск попытки номер i (0 — основная, 1.. — hedge; на практике разные реплики).
    # TODO: threshold_s не положительное (или NaN) или max_hedges < 0 -> ValueError
    # TODO: clock по умолчанию — asyncio.get_running_loop().time; budget.record_request() ровно один раз в начале
    # TODO: запустить попытку 0 как задачу; ждать (asyncio.wait, FIRST_COMPLETED) не дольше threshold_s
    #       с момента последнего запуска; если никто не завершился — запросить budget.try_acquire()
    #       (budget=None — разрешено) и запустить следующую попытку, всего не больше max_hedges дополнительных;
    #       при отказе бюджета больше не запускать hedge в этом вызове
    # TODO: первая успешно завершившаяся попытка побеждает; остальные отменить (cancel) и дождаться их
    #       завершения до return; HedgeResult: winner, launched, hedges = launched - 1, cancelled, latency_s
    # TODO: упавшая попытка не побеждает; если не осталось работающих попыток — сразу запустить следующий
    #       hedge (если лимит и бюджет позволяют), иначе поднять исключение последней завершившейся ошибкой попытки
    # TODO: при отмене самого hedged_call (CancelledError) отменить и дождаться все запущенные попытки (try/finally)
    raise NotImplementedError


async def fanout_partial(
    calls: Sequence[Callable[[], Awaitable[T]]],
    *,
    deadline_s: float,
    min_results: int | None = None,
    clock: ClockFn | None = None,
) -> FanoutResult[T]:
    # TODO: пустой calls, deadline_s <= 0 (или NaN), min_results вне [1, len(calls)] -> ValueError;
    #       min_results=None означает «нужны все»
    # TODO: запустить все вызовы параллельно; ждать все, но не дольше deadline_s (asyncio.wait с timeout);
    #       если все завершились раньше — вернуть сразу
    # TODO: успешные -> results[индекс], упавшие с исключением -> failed, не успевшие -> missing
    #       (кортежи индексов по возрастанию); не успевшие должны быть отменены и дождаться отмены
    # TODO: успешных меньше min_results -> PartialResultError(got, needed, partial) с готовым FanoutResult
    # TODO: при отмене самого fanout_partial отменить все вызовы; elapsed_s = время от старта до возврата
    raise NotImplementedError


# ---------------------------------------------------------------------------
# Задание 4: симуляция
# ---------------------------------------------------------------------------


def simulate(cfg: SimConfig) -> SimulationReport:
    # TODO: внутри run_virtual выполнить cfg.requests запросов подряд; каждый запрос — fanout_partial
    #       по cfg.shards шардам (deadline_s=None -> очень большой дедлайн), каждый шард — hedged_call
    # TODO: задержка попытки i шарда s запроса r = attempt_latency_s(cfg.latency, cfg.seed, r, s, i);
    #       попытка ждёт её через asyncio.sleep; один общий HedgeBudget на всю симуляцию
    #       (budget_ratio=None — без бюджета); порог — cfg.threshold_s, а при None — PercentileThreshold(cfg.threshold_pct),
    #       общий для шардов, в который попадает latency_s каждого завершённого шарда
    # TODO: считать запуски попыток внутри самой попытки: i == 0 -> primary_calls, i > 0 -> hedges
    # TODO: задержка запроса = elapsed_s из FanoutResult (или из PartialResultError.partial)
    # TODO: partial_share — доля запросов, где не все шарды вернули ответ; failed_share — доля PartialResultError
    # TODO: собрать SimulationReport: p50/p95/p99 через percentile, extra_load_ratio = hedges / primary_calls
    raise NotImplementedError
