from __future__ import annotations

import hashlib  # noqa: F401
import math  # noqa: F401
import random  # noqa: F401
import time
from collections import deque  # noqa: F401
from dataclasses import dataclass, field, replace  # noqa: F401
from typing import Any, Protocol, Sequence

from app.reliability.vtime import ClockFn, ManualClock  # noqa: F401

__all__ = [
    "ACTION_PROMOTE",
    "ACTION_WAIT",
    "ACTION_ROLLBACK",
    "PHASE_PENDING",
    "PHASE_RUNNING",
    "PHASE_COMPLETED",
    "PHASE_ROLLED_BACK",
    "REASON_HEALTHY",
    "REASON_REGRESSION",
    "REASON_INSUFFICIENT_DATA",
    "REASON_MIN_DWELL",
    "REASON_STALLED",
    "REASON_MANUAL",
    "VERDICT_OK",
    "VERDICT_VIOLATION",
    "VERDICT_INCONCLUSIVE",
    "METRIC_ERROR_RATE",
    "METRIC_SLOW_RATE",
    "METRIC_QUALITY_FAIL",
    "METRIC_CAPACITY",
    "METRIC_OUTPUT_TOKENS",
    "METRIC_COST",
    "RATE_METRICS",
    "MEAN_METRICS",
    "DEFAULT_STAGES",
    "RolloutError",
    "GateRejected",
    "RolloutStateError",
    "Approval",
    "GateVerdict",
    "approval_of",
    "MetricRule",
    "DEFAULT_RULES",
    "RolloutConfig",
    "MeanStat",
    "VersionWindow",
    "MetricCheck",
    "Decision",
    "wilson_interval",
    "rate_diff_interval",
    "mean_diff_interval",
    "min_samples_for_margin",
    "time_to_samples_s",
    "check_rate",
    "check_mean",
    "check_metric",
    "evaluate_stage",
    "RolloutController",
    "rollback_time_s",
    "VersionProfile",
    "Scenario",
    "RequestSample",
    "SimulationReport",
    "sample_request",
    "healthy_scenario",
    "capacity_regression_scenario",
    "longer_answers_scenario",
    "quality_regression_scenario",
    "simulate_rollout",
]

ACTION_PROMOTE = "promote"
ACTION_WAIT = "wait"
ACTION_ROLLBACK = "rollback"

PHASE_PENDING = "pending"
PHASE_RUNNING = "running"
PHASE_COMPLETED = "completed"
PHASE_ROLLED_BACK = "rolled_back"

REASON_HEALTHY = "healthy"                      # все проверки пройдены: можно продвигаться
REASON_REGRESSION = "regression"                # доказана просадка по метрике (см. Decision.metric)
REASON_INSUFFICIENT_DATA = "insufficient_data"  # выборки мало или интервал не позволяет вывод
REASON_MIN_DWELL = "min_dwell"                  # на ступени ещё не выдержано минимальное время
REASON_STALLED = "stalled"                      # данных так и не набралось за max_dwell_s
REASON_MANUAL = "manual"                        # откат вручную

VERDICT_OK = "ok"                      # доказано: ухудшение не больше допуска
VERDICT_VIOLATION = "violation"        # доказано: ухудшение больше допуска
VERDICT_INCONCLUSIVE = "inconclusive"  # доказать ни то ни другое не удалось

METRIC_ERROR_RATE = "error_rate"          # доля запросов с ошибкой
METRIC_SLOW_RATE = "slow_rate"            # доля запросов медленнее latency_slo_s
METRIC_QUALITY_FAIL = "quality_fail_rate"  # доля проваленных онлайн-оценок качества
METRIC_CAPACITY = "capacity_goodput"      # ёмкость реплики (goodput, rps): чем меньше, тем хуже
METRIC_OUTPUT_TOKENS = "output_tokens"    # средняя длина ответа в токенах
METRIC_COST = "cost_rub"                  # средняя стоимость запроса

RATE_METRICS = (METRIC_ERROR_RATE, METRIC_SLOW_RATE, METRIC_QUALITY_FAIL)
MEAN_METRICS = (METRIC_CAPACITY, METRIC_OUTPUT_TOKENS, METRIC_COST)
_LOWER_IS_WORSE = (METRIC_CAPACITY,)

DEFAULT_STAGES = (0.05, 0.25, 0.5, 1.0)


class RolloutError(Exception):
    """Базовая ошибка модуля."""


class GateRejected(RolloutError):
    """Выкатку нельзя начинать: один из предварительных гейтов не одобрил кандидата."""


class RolloutStateError(RolloutError):
    """Операция недопустима в текущей фазе выкатки."""


# --- Связь с гейтами курсов 8 и 9 (готово) ----------------------------------------------------------------
# Контроллер не вызывает release_gate / quant_gate: ему достаточно вердикта. Подходят GateDecision курса 8
# (свойство approved) и GateReport из app/llm/quant_gate.py (decision == "release").

class Approval(Protocol):
    @property
    def approved(self) -> bool: ...


@dataclass(frozen=True)
class GateVerdict:
    name: str
    approved: bool
    reasons: tuple[str, ...] = ()


def approval_of(report: Any) -> bool:
    approved = getattr(report, "approved", None)
    if isinstance(approved, bool):
        return approved
    decision = getattr(report, "decision", None)
    if isinstance(decision, str):
        return decision == "release"
    raise TypeError(f"не вижу вердикта у {type(report).__name__}: нужны .approved или .decision")


# --- Конфигурация (готово) --------------------------------------------------------------------------------

@dataclass(frozen=True)
class MetricRule:
    """Правило сравнения одной метрики: допуск ухудшения и минимальный объём выборки в каждой группе.

    Для долей tolerance — абсолютный допуск (0.01 = один процентный пункт), для средних — относительный
    (0.2 = «не хуже чем на 20% от среднего у старой версии»).
    """

    metric: str
    tolerance: float
    min_samples: int

    def __post_init__(self) -> None:
        if self.metric not in RATE_METRICS + MEAN_METRICS:
            raise ValueError(f"неизвестная метрика: {self.metric!r}")
        if self.tolerance < 0:
            raise ValueError("tolerance не может быть отрицательным")
        if self.min_samples < 2:
            raise ValueError("min_samples должен быть не меньше 2")


DEFAULT_RULES = (
    MetricRule(METRIC_ERROR_RATE, 0.01, 250),
    MetricRule(METRIC_SLOW_RATE, 0.03, 150),
    MetricRule(METRIC_CAPACITY, 0.15, 4),
    MetricRule(METRIC_QUALITY_FAIL, 0.05, 150),
    MetricRule(METRIC_OUTPUT_TOKENS, 0.20, 100),
    MetricRule(METRIC_COST, 0.25, 100),
)


@dataclass(frozen=True)
class RolloutConfig:
    stages: tuple[float, ...] = DEFAULT_STAGES
    rules: tuple[MetricRule, ...] = DEFAULT_RULES
    min_dwell_s: float = 300.0          # раньше этого срока ступень не продвигаем (откат возможен и раньше)
    max_dwell_s: float = 1800.0         # если к этому сроку вывода нет — откат с причиной «stalled»
    z_rollback: float = 2.58            # для вывода «ухудшение доказано» (строго: меньше ложных откатов при подглядывании)
    z_promote: float = 1.64             # для вывода «ухудшения нет» (односторонний 95%)
    latency_slo_s: float = 4.0          # запрос медленнее этого порога считается нарушившим SLO по задержке
    evaluate_interval_s: float = 30.0   # как часто симуляция вызывает step()

    def __post_init__(self) -> None:
        stages = tuple(float(s) for s in self.stages)
        if not stages or any(not 0.0 < s <= 1.0 for s in stages) or any(b <= a for a, b in zip(stages, stages[1:])):
            raise ValueError("stages: непустая строго возрастающая последовательность долей из (0, 1]")
        if len(stages) < 2 or stages[-1] != 1.0:
            raise ValueError("нужно минимум две ступени, последняя равна 1.0 (полный переход, сравнивать уже не с чем)")
        if not 0.0 <= self.min_dwell_s <= self.max_dwell_s:
            raise ValueError("нужно 0 <= min_dwell_s <= max_dwell_s")
        if self.z_rollback <= 0 or self.z_promote <= 0:
            raise ValueError("z должен быть положительным")
        if self.latency_slo_s <= 0 or self.evaluate_interval_s <= 0:
            raise ValueError("latency_slo_s и evaluate_interval_s должны быть положительными")
        names = [r.metric for r in self.rules]
        if len(set(names)) != len(names):
            raise ValueError("метрики в rules не должны повторяться")
        object.__setattr__(self, "stages", stages)
        object.__setattr__(self, "rules", tuple(self.rules))


# --- Статистика -------------------------------------------------------------------------------------------

def wilson_interval(bad: int, n: int, z: float = 1.96) -> tuple[float, float]:
    # TODO: bad < 0, bad > n или n < 0 -> ValueError; z <= 0 -> ValueError
    # TODO: n == 0 -> (0.0, 1.0): про пустую выборку ничего не известно
    # TODO: p = bad / n; denom = 1 + z^2 / n; center = (p + z^2 / (2n)) / denom;
    #       half = z * sqrt(p(1-p)/n + z^2 / (4 n^2)) / denom; вернуть (center - half, center + half),
    #       обрезав границы до [0, 1]
    ...


def rate_diff_interval(
    bad_a: int, n_a: int, bad_b: int, n_b: int, z: float = 1.96
) -> tuple[float, float]:
    """Интервал Ньюкома для разности долей d = p_a - p_b двух независимых выборок."""
    # TODO: n_a < 0 или n_b < 0 -> ValueError; остальные проверки (bad, z) — через wilson_interval
    # TODO: n_a == 0 или n_b == 0 -> (-1.0, 1.0)
    # TODO: p1 = bad_a / n_a, p2 = bad_b / n_b; (l1, u1) и (l2, u2) = wilson_interval для каждой группы
    # TODO: d = p1 - p2;
    #       low  = d - sqrt((p1 - l1)^2 + (u2 - p2)^2);
    #       high = d + sqrt((u1 - p1)^2 + (p2 - l2)^2);
    #       вернуть (low, high), обрезав границы до [-1, 1]
    ...


class MeanStat:
    """Онлайн-среднее и дисперсия (алгоритм Велфорда)."""

    def __init__(self) -> None:
        self._n = 0
        self._mean = 0.0
        self._m2 = 0.0

    @property
    def n(self) -> int:
        return self._n

    @property
    def mean(self) -> float:
        # TODO: среднее; 0.0, пока наблюдений нет
        ...

    @property
    def variance(self) -> float:
        # TODO: несмещённая выборочная дисперсия (делитель n - 1); 0.0 при n < 2
        ...

    def add(self, x: float) -> None:
        # TODO: алгоритм Велфорда: n += 1; delta = x - mean; mean += delta / n; m2 += delta * (x - mean)
        ...


def mean_diff_interval(a: MeanStat, b: MeanStat, z: float = 1.96) -> tuple[float, float]:
    """Интервал для разности средних mean(a) - mean(b), нормальное приближение (Уэлч без поправки на df)."""
    # TODO: a.n < 1 или b.n < 1 -> ValueError; z <= 0 -> ValueError
    # TODO: d = a.mean - b.mean; se = sqrt(var_a / n_a + var_b / n_b); вернуть (d - z*se, d + z*se)
    ...


def min_samples_for_margin(
    base_rate: float, margin: float, z_alpha: float = 1.64, z_beta: float = 0.84
) -> int:
    """Сколько наблюдений нужно в каждой группе, чтобы заметить рост доли на margin при мощности z_beta."""
    # TODO: base_rate вне (0, 1), margin <= 0, z_alpha <= 0 или z_beta < 0 -> ValueError
    # TODO: n = (z_alpha + z_beta)^2 * 2 * p * (1 - p) / margin^2, округлить вверх, не меньше 1
    ...


def time_to_samples_s(total_rps: float, share: float, samples: int) -> float:
    """За сколько секунд канарейка с долей share наберёт samples запросов при общей нагрузке total_rps."""
    # TODO: total_rps <= 0, share вне (0, 1] или samples < 0 -> ValueError
    # TODO: samples / (total_rps * share)
    ...


# --- Окно метрик одной версии -----------------------------------------------------------------------------

@dataclass
class VersionWindow:
    latency_slo_s: float
    requests: int = 0
    errors: int = 0
    slow: int = 0
    quality_total: int = 0
    quality_failed: int = 0
    tokens: MeanStat = field(default_factory=MeanStat)
    cost: MeanStat = field(default_factory=MeanStat)
    capacity: MeanStat = field(default_factory=MeanStat)

    def record(
        self,
        *,
        latency_s: float,
        error: bool = False,
        output_tokens: float | None = None,
        cost_rub: float | None = None,
        quality_passed: bool | None = None,
    ) -> None:
        # TODO: latency_s < 0, output_tokens < 0, cost_rub < 0 -> ValueError (до любых изменений состояния)
        # TODO: requests += 1; error -> errors += 1; latency_s > latency_slo_s (строго) -> slow += 1
        # TODO: output_tokens и cost_rub учитываются (tokens.add / cost.add) только для запросов без ошибки и только если не None
        # TODO: quality_passed не None -> quality_total += 1, а при False ещё quality_failed += 1
        ...

    def record_capacity(self, goodput_rps: float) -> None:
        # TODO: goodput_rps < 0 -> ValueError; иначе capacity.add(goodput_rps)
        ...

    def counts(self, metric: str) -> tuple[int, int]:
        # TODO: METRIC_ERROR_RATE -> (errors, requests); METRIC_SLOW_RATE -> (slow, requests);
        #       METRIC_QUALITY_FAIL -> (quality_failed, quality_total); любая другая метрика -> ValueError
        ...

    def stat(self, metric: str) -> MeanStat:
        # TODO: METRIC_OUTPUT_TOKENS -> tokens; METRIC_COST -> cost; METRIC_CAPACITY -> capacity;
        #       любая другая метрика -> ValueError
        ...


# --- Проверки и решение -----------------------------------------------------------------------------------

@dataclass(frozen=True)
class MetricCheck:
    metric: str
    verdict: str                 # VERDICT_*
    n_canary: int
    n_baseline: int
    delta: float | None          # насколько канарейка ХУЖЕ базовой версии (>0 — хуже); None, если не посчитать
    tolerance: float             # допуск в абсолютных единицах метрики
    low: float | None = None     # нижняя граница delta на уровне z_rollback: доказательство нарушения
    high: float | None = None    # верхняя граница delta на уровне z_promote: доказательство «не хуже допуска»


@dataclass(frozen=True)
class Decision:
    action: str                  # ACTION_*
    reason: str                  # REASON_*
    metric: str | None           # метрика, из-за которой принято решение (если есть)
    checks: tuple[MetricCheck, ...]
    stage_index: int
    share: float
    elapsed_s: float
    at_s: float = 0.0


def check_rate(
    rule: MetricRule,
    canary: VersionWindow,
    baseline: VersionWindow,
    *,
    z_rollback: float,
    z_promote: float,
) -> MetricCheck:
    # TODO: bad_c, n_c = canary.counts(rule.metric); bad_b, n_b = baseline.counts(rule.metric)
    # TODO: delta = p_canary - p_baseline (None, если в какой-то группе нет наблюдений)
    # TODO: n_c или n_b меньше rule.min_samples -> MetricCheck(..., VERDICT_INCONCLUSIVE, n_c, n_b, delta, rule.tolerance), low/high = None
    # TODO: low — нижняя граница rate_diff_interval(canary, baseline) при z_rollback; high — верхняя при z_promote
    # TODO: low > rule.tolerance -> VERDICT_VIOLATION; иначе high <= rule.tolerance -> VERDICT_OK; иначе VERDICT_INCONCLUSIVE
    #       (допуск абсолютный; «ровно на допуске» нарушением не считается)
    ...


def check_mean(
    rule: MetricRule,
    canary: VersionWindow,
    baseline: VersionWindow,
    *,
    z_rollback: float,
    z_promote: float,
) -> MetricCheck:
    # TODO: c, b = canary.stat(rule.metric), baseline.stat(rule.metric); допуск в единицах метрики: rule.tolerance * abs(b.mean)
    # TODO: «насколько хуже» — положительное число: для METRIC_CAPACITY (чем меньше, тем хуже) это b.mean - c.mean,
    #       для остальных c.mean - b.mean; интервал считайте mean_diff_interval в том же порядке аргументов
    # TODO: c.n или b.n меньше rule.min_samples -> VERDICT_INCONCLUSIVE (delta посчитайте, если есть наблюдения в обеих группах)
    # TODO: low (z_rollback) > tolerance -> VERDICT_VIOLATION; high (z_promote) <= tolerance -> VERDICT_OK; иначе VERDICT_INCONCLUSIVE
    # TODO: в MetricCheck кладите tolerance в единицах метрики (после умножения на среднее старой версии)
    ...


def check_metric(
    rule: MetricRule,
    canary: VersionWindow,
    baseline: VersionWindow,
    *,
    z_rollback: float,
    z_promote: float,
) -> MetricCheck:
    fn = check_rate if rule.metric in RATE_METRICS else check_mean
    return fn(rule, canary, baseline, z_rollback=z_rollback, z_promote=z_promote)


def evaluate_stage(
    config: RolloutConfig,
    canary: VersionWindow,
    baseline: VersionWindow,
    *,
    stage_index: int,
    elapsed_s: float,
) -> Decision:
    # TODO: checks = по одной проверке на каждое правило config.rules (в порядке правил), через check_metric
    #       с z_rollback / z_promote из config; share = config.stages[stage_index]
    # TODO: есть VERDICT_VIOLATION -> Decision(ACTION_ROLLBACK, REASON_REGRESSION, metric первого нарушения, ...) — даже до min_dwell_s
    # TODO: иначе elapsed_s < config.min_dwell_s -> ACTION_WAIT, REASON_MIN_DWELL
    # TODO: иначе есть VERDICT_INCONCLUSIVE: elapsed_s >= config.max_dwell_s -> ACTION_ROLLBACK, REASON_STALLED;
    #       иначе ACTION_WAIT, REASON_INSUFFICIENT_DATA; metric в обоих случаях — первая неопределённая метрика
    # TODO: иначе ACTION_PROMOTE, REASON_HEALTHY (metric None). Без правил (rules=()) проверять нечего — только min_dwell_s
    ...


# --- Контроллер -------------------------------------------------------------------------------------------

class RolloutController:
    def __init__(
        self,
        config: RolloutConfig | None = None,
        *,
        clock: ClockFn = time.monotonic,
        baseline: str = "stable",
        canary: str = "canary",
        salt: str = "",
    ) -> None:
        if baseline == canary:
            raise ValueError("имена версий должны различаться")
        self.config = config or RolloutConfig()
        self._clock = clock
        self.baseline_name = baseline
        self.canary_name = canary
        self.salt = salt
        self.phase = PHASE_PENDING
        self.stage_index = 0
        self._stage_started = 0.0
        self._windows = self._new_windows()
        self._history: list[Decision] = []

    def _new_windows(self) -> dict[str, VersionWindow]:
        slo = self.config.latency_slo_s
        return {self.baseline_name: VersionWindow(slo), self.canary_name: VersionWindow(slo)}

    @property
    def share(self) -> float:
        if self.phase == PHASE_RUNNING:
            return self.config.stages[self.stage_index]
        if self.phase == PHASE_COMPLETED:
            return 1.0
        return 0.0

    @property
    def history(self) -> tuple[Decision, ...]:
        return tuple(self._history)

    @property
    def baseline_window(self) -> VersionWindow:
        return self._windows[self.baseline_name]

    @property
    def canary_window(self) -> VersionWindow:
        return self._windows[self.canary_name]

    @property
    def elapsed_s(self) -> float:
        return self._clock() - self._stage_started

    def start(self, gates: Sequence[Any] = ()) -> None:
        # TODO: фаза не PHASE_PENDING -> RolloutStateError
        # TODO: гейты: каждый, для кого approval_of(g) ложно, -> GateRejected со списком имён (getattr(g, "name", type(g).__name__))
        # TODO: phase = PHASE_RUNNING, stage_index = 0, начало ступени = clock(), новые пустые окна
        ...

    def _window(self, version: str) -> VersionWindow:
        try:
            return self._windows[version]
        except KeyError:
            raise ValueError(f"неизвестная версия: {version!r}") from None

    def record(self, version: str, **kwargs: Any) -> None:
        # TODO: окно версии (неизвестное имя -> ValueError, даже если фаза не RUNNING); в фазе RUNNING — window.record(**kwargs),
        #       в остальных фазах запись молча игнорируется (запоздавшие ответы после отката)
        ...

    def record_capacity(self, version: str, goodput_rps: float) -> None:
        # TODO: так же, как record: неизвестная версия -> ValueError; в фазе RUNNING — window.record_capacity(goodput_rps)
        ...

    def route(self, key: str) -> str:
        # TODO: bucket = первые 8 байт sha256(f"{salt}:{key}") как беззнаковое целое (big-endian) / 2**64, в [0, 1)
        # TODO: bucket < self.share -> имя канарейки, иначе имя базовой версии (при share == 0 — всегда базовая)
        ...

    def step(self) -> Decision:
        # TODO: фаза не PHASE_RUNNING -> RolloutStateError
        # TODO: decision = evaluate_stage(config, canary_window, baseline_window, stage_index=..., elapsed_s=self.elapsed_s);
        #       запишите в at_s текущее время (dataclasses.replace)
        # TODO: PROMOTE: решение в историю; если следующая ступень равна 1.0 (у старой версии не остаётся трафика, сравнивать не с чем) —
        #       phase = PHASE_COMPLETED; иначе stage_index += 1, начало ступени = clock(), окна обнулить (новая доля — новая выборка)
        # TODO: ROLLBACK: решение в историю, phase = PHASE_ROLLED_BACK (share станет 0.0); WAIT: ничего не менять, в историю не писать
        # TODO: вернуть решение
        ...

    def abort(self) -> Decision:
        # TODO: фаза не PHASE_RUNNING -> RolloutStateError
        # TODO: Decision(ACTION_ROLLBACK, REASON_MANUAL, None, (), stage_index, share, elapsed_s, at_s=clock()) в историю,
        #       phase = PHASE_ROLLED_BACK, вернуть решение (share в решении — до отката)
        ...


def rollback_time_s(*, keep_old_warm: bool, cold_start_s: float, switch_s: float = 5.0) -> float:
    """Готово: старая версия тёплая — откат равен переключению трафика; иначе добавляется холодный старт."""
    return switch_s if keep_old_warm else switch_s + cold_start_s


# --- Симуляция --------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class VersionProfile:
    name: str
    replica_rps: float          # устойчивая ёмкость одной реплики, запросов/с в пределах SLO
    service_s: float            # время обслуживания без очереди
    error_rate: float           # доля ошибок вне перегрузки
    tokens_mean: float
    tokens_sd: float
    price_per_1k_tokens_rub: float
    quality_pass_rate: float


@dataclass(frozen=True)
class Scenario:
    baseline: VersionProfile
    canary: VersionProfile
    fleet_replicas: int = 40
    total_rps: float = 40.0
    duration_cap_s: float = 7200.0
    step_s: float = 10.0
    quality_sample_rate: float = 0.25      # доля запросов, прошедших онлайн-оценку
    probe_interval_s: float | None = 15.0  # период замера ёмкости пробным прогоном (None — без замеров)
    slo_window_s: float = 300.0
    slo_budget: float = 0.05               # допустимая доля медленных запросов по всему трафику в окне
    keep_old_warm: bool = True
    cold_start_s: float = 840.0


@dataclass(frozen=True)
class RequestSample:
    latency_s: float
    error: bool
    output_tokens: float
    cost_rub: float


@dataclass(frozen=True)
class SimulationReport:
    final_phase: str
    final_decision: Decision | None
    final_share: float
    max_share: float
    duration_s: float
    total_requests: int
    canary_requests: int
    slow_requests: int
    peak_window_slow_share: float
    slo_budget: float
    rollback_time_s: float
    decisions: tuple[Decision, ...]

    @property
    def rolled_back(self) -> bool:
        return self.final_phase == PHASE_ROLLED_BACK

    @property
    def completed(self) -> bool:
        return self.final_phase == PHASE_COMPLETED

    @property
    def slo_violated(self) -> bool:
        return self.peak_window_slow_share > self.slo_budget


def sample_request(profile: VersionProfile, utilization: float, rng: random.Random) -> RequestSample:
    """Готово: один запрос к версии при заданной загрузке реплики (ρ = нагрузка / ёмкость)."""
    shed = max(0.0, 1.0 - 1.0 / utilization) if utilization > 1.0 else 0.0
    if rng.random() < min(1.0, profile.error_rate + shed):
        return RequestSample(0.05, True, 0.0, 0.0)
    wait = 1.0 + (20.0 if utilization >= 1.0 else min(20.0, utilization**2 / (1.0 - utilization)))
    latency = profile.service_s * wait * math.exp(0.25 * rng.gauss(0.0, 1.0))
    if rng.random() < 0.01:
        latency *= 5.0
    tokens = max(1.0, rng.gauss(profile.tokens_mean, profile.tokens_sd))
    return RequestSample(latency, False, tokens, tokens / 1000.0 * profile.price_per_1k_tokens_rub)


_STABLE = VersionProfile("v1", 1.5, 0.8, 0.002, 180.0, 60.0, 4.0, 0.97)


def healthy_scenario() -> Scenario:
    return Scenario(_STABLE, replace(_STABLE, name="v2"))


def capacity_regression_scenario(drop: float = 0.3, *, probes: bool = True) -> Scenario:
    canary = replace(_STABLE, name="v2", replica_rps=_STABLE.replica_rps * (1.0 - drop))
    return Scenario(_STABLE, canary, probe_interval_s=15.0 if probes else None)


def longer_answers_scenario(factor: float = 1.4) -> Scenario:
    canary = replace(_STABLE, name="v2", tokens_mean=_STABLE.tokens_mean * factor, tokens_sd=_STABLE.tokens_sd * factor)
    return Scenario(_STABLE, canary)


def quality_regression_scenario(pass_rate: float = 0.85) -> Scenario:
    return Scenario(_STABLE, replace(_STABLE, name="v2", quality_pass_rate=pass_rate))


def simulate_rollout(scenario: Scenario, config: RolloutConfig, *, seed: int = 0) -> SimulationReport:
    # Шаг симуляции (step_s = scenario.step_s) на виртуальных часах ManualClock — реальных пауз нет.
    # TODO: rng = random.Random(seed); контроллер с именами версий из сценария, clock=ManualClock(); start()
    # TODO: пока фаза RUNNING и время < scenario.duration_cap_s:
    #       - доля канарейки share = ctl.share; реплик канарейки: fleet при share >= 1.0, иначе max(1, min(fleet, ceil(share * fleet)));
    #         реплик старой версии всегда fleet (она остаётся тёплой, трафик делится долей)
    #       - для каждой версии (сначала старая, потом канарейка): rps = total_rps * (1 - share) или total_rps * share;
    #         utilization = rps / (реплики * profile.replica_rps); число запросов за шаг n = int(rps * step_s + rng.random())
    #       - каждый запрос: s = sample_request(profile, utilization, rng); затем бросок rng.random() < quality_sample_rate
    #         (выбран для оценки) и, если выбран, rng.random() < profile.quality_pass_rate (прошёл);
    #         ctl.record(имя, latency_s=..., error=..., output_tokens/cost_rub = None для ошибок, quality_passed=... или None)
    #       - медленный запрос: latency_s > config.latency_slo_s; ведите счётчики total / canary / slow
    #       - кольцевое окно последних ceil(slo_window_s / step_s) шагов (n, slow); пик доли медленных =
    #         max по шагам sum(slow) / max(sum(n), total_rps * slo_window_s) («недостающее» окно считаем чистым)
    #       - clock.advance(step_s); если probe_interval_s задан и пора — по одному замеру ёмкости каждой версии:
    #         ctl.record_capacity(имя, replica_rps * (1 + 0.05 * rng.gauss(0, 1))), сначала старая, потом канарейка;
    #         следующий замер += probe_interval_s (первый — когда время >= probe_interval_s)
    #       - если время >= следующей оценки — ctl.step(); следующая оценка += config.evaluate_interval_s (первая — через evaluate_interval_s)
    # TODO: SimulationReport: final_phase, final_decision (последнее решение истории или None), final_share, max_share (наибольшая доля
    #       за выкатку, включая итоговую), duration_s = время часов, счётчики, peak_window_slow_share, slo_budget,
    #       rollback_time_s(keep_old_warm=..., cold_start_s=...) и decisions = ctl.history
    ...
