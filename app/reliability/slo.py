from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

from app.observability.quality_alerts import BurnPolicy
from app.observability.usage import SEVERITY_CRITICAL, SEVERITY_WARNING
from app.reliability.vtime import ClockFn

__all__ = [
    "DAY_S", "DEFAULT_PERIOD_S",
    "OUTCOME_OK", "OUTCOME_DEGRADED", "OUTCOME_SLOW", "OUTCOME_ERROR", "OUTCOMES",
    "LEVEL_NORMAL", "LEVEL_WARNING", "LEVEL_ALERT", "LEVELS",
    "STATE_OK", "STATE_FIRING", "STATE_INSUFFICIENT",
    "Component", "Series", "Fallback", "Cached", "Node",
    "series_availability", "parallel_availability", "cached_availability", "fallback_availability",
    "chain_availability", "downtime_shares", "allowed_downtime_s", "availability_from_downtime",
    "required_availability",
    "AvailabilitySLO", "WindowCounts", "BudgetStatus", "PolicyResult", "SLOVerdict",
    "RELIABILITY_BURN_POLICIES", "burn_rate", "BudgetTracker",
]

DAY_S = 86400.0
DEFAULT_PERIOD_S = 30 * DAY_S

# Исход одного запроса с точки зрения пользователя (классификацию делает вызывающий код).
OUTCOME_OK = "ok"              # полноценный ответ вовремя
OUTCOME_DEGRADED = "degraded"  # ответ от fallback / из кэша / честный деградированный ответ
OUTCOME_SLOW = "slow"          # ответ получен, но не уложился в latency-бюджет
OUTCOME_ERROR = "error"        # ошибка, отказ или load shedding
OUTCOMES = (OUTCOME_OK, OUTCOME_DEGRADED, OUTCOME_SLOW, OUTCOME_ERROR)

LEVEL_NORMAL = "normal"
LEVEL_WARNING = "warning"
LEVEL_ALERT = "alert"
LEVELS = (LEVEL_NORMAL, LEVEL_WARNING, LEVEL_ALERT)  # по возрастанию тяжести

STATE_OK = "ok"
STATE_FIRING = "firing"
STATE_INSUFFICIENT = "insufficient"


# --- Композиция надёжности ------------------------------------------------------------------------------------

def series_availability(availabilities: Iterable[float]) -> float:
    """Последовательная цепочка: запрос успешен, только если успешны все звенья."""
    # TODO: каждое значение вне [0, 1] -> ValueError
    # TODO: произведение значений; пустая цепочка -> 1.0
    ...


def parallel_availability(availabilities: Sequence[float], correlation: float = 0.0) -> float:
    """Резервные звенья: запрос успешен, если работает хотя бы одно."""
    # TODO: пустая последовательность, значение вне [0, 1] или correlation вне [0, 1] -> ValueError
    # TODO: недоступность q_i = 1 - a_i; q_indep = произведение q_i; q_corr = min(q_i)
    # TODO: q = (1 - correlation) * q_indep + correlation * q_corr; вернуть 1 - q
    #       (correlation=0 — независимые отказы, correlation=1 — общая причина: резерв ничего не даёт)
    ...


def cached_availability(source: float, hit_ratio: float, cache: float = 1.0) -> float:
    """Источник за кэшем: попадание в кэш обслуживается, даже если источник лежит."""
    # TODO: любой аргумент вне [0, 1] -> ValueError
    # TODO: source + cache * hit_ratio * (1 - source)
    ...


def fallback_availability(primary: float, backup: float, switch: float = 1.0, correlation: float = 0.0) -> float:
    """Основной путь + резерв, в который нужно ещё успешно переключиться (switch — вероятность переключения)."""
    # TODO: switch вне [0, 1] -> ValueError (остальное проверяет parallel_availability)
    # TODO: q_both = 1 - parallel_availability([primary, backup], correlation)  — отказали оба
    # TODO: P(основной упал, резерв работает) = (1 - primary) - q_both
    # TODO: primary + switch * (эта вероятность)   (switch=1 даёт parallel_availability)
    ...


@dataclass(frozen=True)
class Component:
    name: str
    availability: float


@dataclass(frozen=True)
class Series:
    parts: tuple["Node", ...]


@dataclass(frozen=True)
class Fallback:
    primary: "Node"
    backup: "Node"
    switch: float = 1.0
    correlation: float = 0.0


@dataclass(frozen=True)
class Cached:
    source: "Node"
    hit_ratio: float
    cache: float = 1.0


Node = Component | Series | Fallback | Cached


def chain_availability(node: Node) -> float:
    """Доступность дерева зависимостей (рекурсивно)."""
    # TODO: Component -> его availability (вне [0, 1] -> ValueError)
    # TODO: Series -> series_availability по дочерним узлам
    # TODO: Fallback -> fallback_availability(доступность primary, доступность backup, switch, correlation)
    # TODO: Cached -> cached_availability(доступность source, hit_ratio, cache)
    # TODO: любой другой тип -> TypeError
    ...


def downtime_shares(availabilities: Mapping[str, float]) -> dict[str, float]:
    """Вклад каждого звена последовательной цепочки в общую недоступность; доли в сумме дают 1."""
    # TODO: вклад звена = ln(a_i) / ln(произведения): так деление точное, а не «по сумме недоступностей»
    # TODO: любое a_i == 0 или пустой словарь -> ValueError; если все a_i == 1 (простоя нет) -> все доли 0.0
    ...


def allowed_downtime_s(objective: float, period_s: float = DEFAULT_PERIOD_S) -> float:
    """Сколько секунд простоя за период допускает SLO."""
    # TODO: objective вне [0, 1] или period_s <= 0 -> ValueError
    # TODO: (1 - objective) * period_s
    ...


def availability_from_downtime(downtime_s: float, period_s: float = DEFAULT_PERIOD_S) -> float:
    """Обратное преобразование: доступность по фактическому простою за период."""
    # TODO: period_s <= 0, downtime_s < 0 или downtime_s > period_s -> ValueError
    # TODO: 1 - downtime_s / period_s
    ...


def required_availability(objective: float, others: Iterable[float]) -> float | None:
    """Какая доступность нужна ещё одному последовательному звену, чтобы цепочка достигла objective."""
    # TODO: objective вне (0, 1] -> ValueError; значения others проверяет series_availability
    # TODO: objective / series_availability(others); результат больше 1 (цель недостижима при таких остальных) -> None
    ...


# --- SLO и учёт error budget ----------------------------------------------------------------------------------

@dataclass(frozen=True)
class AvailabilitySLO:
    """Цель по доле «хороших» исходов за период. Что считать хорошим — определяет good_outcomes."""

    name: str
    objective: float
    period_s: float = DEFAULT_PERIOD_S
    good_outcomes: frozenset[str] = frozenset({OUTCOME_OK, OUTCOME_DEGRADED})

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("name must be non-empty")
        if not 0.0 < self.objective < 1.0:
            raise ValueError("objective must be within (0, 1)")
        if self.period_s <= 0:
            raise ValueError("period_s must be > 0")
        unknown = set(self.good_outcomes) - set(OUTCOMES)
        if unknown or not self.good_outcomes:
            raise ValueError(f"good_outcomes must be a non-empty subset of OUTCOMES, got {sorted(unknown)}")

    @property
    def error_budget(self) -> float:
        return 1.0 - self.objective


@dataclass(frozen=True)
class WindowCounts:
    good: int
    bad: int

    @property
    def total(self) -> int:
        return self.good + self.bad


@dataclass(frozen=True)
class BudgetStatus:
    total: int
    bad: int
    allowed_bad: float   # сколько плохих исходов допускает бюджет при этом объёме трафика
    consumed: float      # bad / allowed_bad; больше 1 — бюджет превышен
    remaining: float     # max(0, 1 - consumed)

    @property
    def exhausted(self) -> bool:
        return self.consumed >= 1.0


@dataclass(frozen=True)
class PolicyResult:
    policy: BurnPolicy
    state: str            # STATE_OK / STATE_FIRING / STATE_INSUFFICIENT
    long_burn: float | None
    short_burn: float | None
    long_n: int
    short_n: int


@dataclass(frozen=True)
class SLOVerdict:
    slo: AvailabilitySLO
    at: float
    level: str            # LEVEL_NORMAL / LEVEL_WARNING / LEVEL_ALERT
    results: tuple[PolicyResult, ...]
    status: BudgetStatus

    @property
    def firing(self) -> tuple[PolicyResult, ...]:
        return tuple(r for r in self.results if r.state == STATE_FIRING)


# Числа иллюстративные: 14.4 за 1 час съедает 2% бюджета 30 суток, 6 за 6 часов — 5%.
RELIABILITY_BURN_POLICIES = (
    BurnPolicy("fast", long_s=3600.0, short_s=300.0, factor=14.4, severity=SEVERITY_CRITICAL, min_n=30),
    BurnPolicy("slow", long_s=21600.0, short_s=1800.0, factor=6.0, severity=SEVERITY_WARNING, min_n=30),
)


def burn_rate(bad: int, total: int, objective: float) -> float | None:
    """Во сколько раз текущая доля плохих исходов превышает допустимую бюджетом."""
    # TODO: objective вне (0, 1) или bad вне [0, total] -> ValueError
    # TODO: total == 0 -> None (нет данных)
    # TODO: (bad / total) / (1 - objective)
    ...


class BudgetTracker:
    """Журнал исходов запросов для одного SLO: счётчики по окнам, расход бюджета и решение «норма / предупреждение / алерт»."""

    def __init__(self, slo: AvailabilitySLO, clock: ClockFn = time.monotonic) -> None:
        self.slo = slo
        self._clock = clock
        self._events: deque[tuple[float, bool, int]] = deque()  # (время, хороший ли исход, сколько запросов)

    def record(self, outcome: str, *, count: int = 1) -> None:
        # TODO: outcome не из OUTCOMES или count < 1 -> ValueError
        # TODO: добавить (clock(), outcome in slo.good_outcomes, count) в журнал; события старше периода выбросить
        ...

    def counts(self, window_s: float | None = None) -> WindowCounts:
        # TODO: window_s None -> весь период slo.period_s; window_s <= 0 -> ValueError; окно длиннее периода обрезается до периода
        # TODO: учитываются события с временем в (now - window_s, now]: событие ровно на границе окна уже не входит
        # TODO: good и bad — суммы count по хорошим и плохим событиям
        ...

    def sli(self, window_s: float | None = None) -> float | None:
        # TODO: good / total по counts(window_s); событий нет -> None
        ...

    def burn(self, window_s: float) -> float | None:
        # TODO: burn_rate(bad, total, slo.objective) по counts(window_s)
        ...

    def meets_slo(self) -> bool | None:
        # TODO: за весь период: событий нет -> None; иначе sli >= slo.objective
        ...

    def budget_status(self, expected_total: int | None = None) -> BudgetStatus:
        # TODO: expected_total — ожидаемое число запросов за период; None -> фактический total за период
        # TODO: expected_total < 0 -> ValueError; allowed_bad = slo.error_budget * (expected_total или total)
        # TODO: allowed_bad == 0 (запросов нет) -> consumed = 0.0; иначе consumed = bad / allowed_bad
        # TODO: remaining = max(0.0, 1.0 - consumed)
        ...

    def evaluate(self, policies: Sequence[BurnPolicy] = RELIABILITY_BURN_POLICIES) -> SLOVerdict:
        # TODO: по одному PolicyResult на политику, в порядке policies: длинное окно long_s и короткое short_s от clock()
        # TODO: n в длинном ИЛИ коротком окне < policy.min_n -> STATE_INSUFFICIENT (burn считается, если n > 0, иначе None)
        # TODO: оба burn >= policy.factor -> STATE_FIRING, иначе STATE_OK (проверка min_n — раньше сравнения с factor)
        # TODO: level: есть firing с severity SEVERITY_CRITICAL -> LEVEL_ALERT; иначе есть firing -> LEVEL_WARNING;
        #       иначе LEVEL_NORMAL (insufficient — не алерт и не повод считать систему здоровой: уровень остаётся normal)
        # TODO: status = budget_status(); at = clock()
        ...
