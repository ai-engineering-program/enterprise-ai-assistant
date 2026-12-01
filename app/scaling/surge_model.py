from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "SIGNAL_NONE",
    "SIGNAL_CPU",
    "SIGNAL_QUEUE_WAIT",
    "TrafficProfile",
    "FleetConfig",
    "ScaleRule",
    "ScaleEvent",
    "SurgeReport",
    "required_replicas",
    "cpu_utilization",
    "queue_wait_s",
    "first_overload_s",
    "warm_reserve_needed",
    "simulate_surge",
    "compare_rules",
    "monday_profile",
    "monday_fleet",
    "standard_rules",
]

_EPS = 1e-9  # допуск при сравнении времени и при округлении вверх

SIGNAL_NONE = "none"
SIGNAL_CPU = "cpu"
SIGNAL_QUEUE_WAIT = "queue_wait"
_SIGNALS = (SIGNAL_NONE, SIGNAL_CPU, SIGNAL_QUEUE_WAIT)


@dataclass(frozen=True)
class TrafficProfile:
    base_rps: float        # фоновая интенсивность до всплеска и после него
    peak_rps: float        # интенсивность на плато всплеска
    ramp_start_s: float    # когда начинается рост
    ramp_s: float          # длительность линейного роста от base до peak
    hold_s: float          # сколько держится плато; потом мгновенный возврат к base

    def __post_init__(self) -> None:
        # TODO: ValueError, если base_rps <= 0 или не конечен; peak_rps < base_rps или не конечен;
        #       ramp_start_s, ramp_s, hold_s < 0 или не конечны;
        #       peak_rps > base_rps при ramp_s + hold_s == 0 (всплеск нулевой длительности)
        ...

    @property
    def end_s(self) -> float:
        return self.ramp_start_s + self.ramp_s + self.hold_s

    @property
    def multiplier(self) -> float:
        return self.peak_rps / self.base_rps

    def rate_at(self, t_s: float) -> float:
        # TODO: интенсивность в момент t_s.
        #       До ramp_start_s и начиная с end_s -> base_rps; на плато [ramp_start_s + ramp_s, end_s) -> peak_rps;
        #       на участке роста (ramp_s > 0) — линейная интерполяция от base_rps к peak_rps
        ...


@dataclass(frozen=True)
class FleetConfig:
    replica_rps: float           # ёмкость одной реплики: запросов в секунду в пределах SLO
    initial_replicas: int        # сколько реплик готово в начале
    cold_start_s: float          # от решения о добавлении до готовности реплики
    slo_wait_s: float            # сколько запрос может ждать в очереди в пределах SLO
    max_replicas: int            # потолок: готовые + запускаемые (включая тёплый резерв)
    queue_limit: float | None = None  # ёмкость очереди (admission control); None — без ограничения

    def __post_init__(self) -> None:
        # TODO: ValueError, если replica_rps <= 0 или не конечен; initial_replicas < 1;
        #       cold_start_s или slo_wait_s < 0 или не конечны; max_replicas < initial_replicas;
        #       queue_limit не None и (< 0 или не конечен)
        ...


@dataclass(frozen=True)
class ScaleRule:
    name: str
    signal: str = SIGNAL_NONE      # SIGNAL_NONE | SIGNAL_CPU | SIGNAL_QUEUE_WAIT
    threshold: float = 0.0         # cpu: доля 0..1; queue_wait: секунды ожидания
    step: int = 1                  # сколько реплик добавлять за одно решение
    cooldown_s: float = 60.0       # минимальный интервал между решениями
    warm_reserve: int = 0          # тёплый резерв: реплики сверх initial_replicas, готовые с t = 0
    cpu_at_saturation: float = 0.3  # CPU хоста на полностью загруженной по GPU реплике

    def __post_init__(self) -> None:
        # TODO: ValueError, если name пустое или из одних пробелов; signal не из _SIGNALS;
        #       signal != SIGNAL_NONE при threshold <= 0 или не конечном; step < 1;
        #       cooldown_s < 0 или не конечен; warm_reserve < 0; cpu_at_saturation вне (0, 1]
        ...


@dataclass(frozen=True)
class ScaleEvent:
    decided_at_s: float
    ready_at_s: float
    added: int


@dataclass(frozen=True)
class SurgeReport:
    name: str
    arrived: float                       # всего запросов пришло
    served: float                        # обслужено
    rejected: float                      # отклонено переполнением очереди
    late: float                          # принято, но ожидание дольше slo_wait_s
    final_backlog: float                 # осталось в очереди в конце симуляции
    out_of_slo_share: float              # (rejected + late) / arrived
    peak_backlog: float
    peak_wait_s: float
    peak_replicas: int                   # максимум готовых реплик
    replica_seconds: float               # сумма готовых реплик по времени (основа стоимости)
    first_violation_at_s: float | None   # начало первого шага, где были late или rejected
    recovered_at_s: float | None         # конец последнего шага с нарушением, если после него нарушений нет
    scale_events: tuple[ScaleEvent, ...]

    @property
    def outage_s(self) -> float | None:
        # TODO: длительность нарушения SLO.
        #       Нарушений не было (first_violation_at_s is None) -> 0.0;
        #       до конца симуляции не восстановились (recovered_at_s is None) -> None;
        #       иначе recovered_at_s - first_violation_at_s
        ...


def required_replicas(rps: float, replica_rps: float, target_utilization: float = 1.0) -> int:
    # TODO: сколько реплик нужно на rps: ceil(rps / (replica_rps * target_utilization)).
    #       Из-за float 2.1 / 0.7 = 3.0000000000000004: вычитайте _EPS перед ceil. rps == 0 -> 0.
    #       rps < 0 или не конечен, replica_rps <= 0 или не конечен, target_utilization вне (0, 1] -> ValueError
    ...


def cpu_utilization(
    arrival_rps: float, ready_replicas: int, replica_rps: float, cpu_at_saturation: float = 0.3
) -> float:
    # TODO: CPU хоста реплики: cpu_at_saturation * min(1, arrival_rps / (ready_replicas * replica_rps)).
    #       GPU-bound реплика упирается в GPU раньше, чем CPU заметно вырастет.
    #       arrival_rps < 0, ready_replicas < 1, replica_rps <= 0 или не конечен,
    #       cpu_at_saturation вне (0, 1] -> ValueError
    ...


def queue_wait_s(backlog: float, ready_replicas: int, replica_rps: float) -> float:
    # TODO: сколько секунд занимает разбор очереди перед новым запросом: backlog / (ready_replicas * replica_rps).
    #       backlog < 0, ready_replicas < 1, replica_rps <= 0 или не конечен -> ValueError
    ...


def first_overload_s(profile: TrafficProfile, capacity_rps: float) -> float | None:
    # TODO: момент, когда интенсивность впервые превышает capacity_rps (без симуляции, по формуле).
    #       capacity_rps <= 0 или не конечна -> ValueError.
    #       base_rps > capacity_rps -> 0.0; peak_rps <= capacity_rps -> None;
    #       ramp_s == 0 -> ramp_start_s; иначе ramp_start_s + ramp_s * (capacity - base) / (peak - base)
    ...


def warm_reserve_needed(
    profile: TrafficProfile, fleet: FleetConfig, target_utilization: float = 1.0
) -> int:
    # TODO: сколько реплик тёплого резерва нужно, чтобы пережить холодный старт без очереди.
    #       capacity = initial_replicas * replica_rps * target_utilization.
    #       t_react = first_overload_s(profile, capacity); None -> 0.
    #       Новые реплики будут готовы в t_ready = t_react + cold_start_s; до этого момента автоскейлер помочь не может.
    #       Худшая интенсивность к t_ready: peak_rps, если t_ready >= profile.end_s, иначе rate_at(t_ready).
    #       Ответ: max(0, required_replicas(худшая, replica_rps, target_utilization) - initial_replicas).
    #       target_utilization вне (0, 1] -> ValueError
    ...


def simulate_surge(
    profile: TrafficProfile,
    fleet: FleetConfig,
    rule: ScaleRule,
    *,
    duration_s: float,
    step_s: float = 1.0,
) -> SurgeReport:
    # TODO: дискретная симуляция, шаги k = 0 .. ceil(duration_s / step_s - _EPS) - 1, t = k * step_s.
    #       duration_s или step_s <= 0 или не конечны -> ValueError.
    #       Состояние: backlog (очередь, float, изначально 0), запускаемые реплики (ready_at, count),
    #       число готовых = initial_replicas + warm_reserve + добавленные, чей ready_at <= t (с допуском _EPS).
    #       Порядок на каждом шаге:
    #         1. Перевести в готовые реплики с ready_at <= t + _EPS; capacity_rps = ready * replica_rps.
    #         2. rate = profile.rate_at(t); arrivals = rate * step_s; wait_s = queue_wait_s(backlog, ready, replica_rps)
    #            (ожидание считается по очереди на НАЧАЛО шага).
    #         3. Решение autoscaler (если signal != none): значение сигнала — cpu_utilization(rate, ready, ...)
    #            или wait_s; сработало, если значение > threshold и с последнего решения прошло >= cooldown_s
    #            (первое решение — без ограничения). Добавить min(step, max_replicas - (ready + запускаемые)) реплик;
    #            если добавлять нечего — решения нет (cooldown не сбрасывается). Реплики готовы в t + cold_start_s,
    #            решение записать в scale_events.
    #         4. total = backlog + arrivals; done = min(total, capacity_rps * step_s); remaining = total - done.
    #            Если queue_limit не None и remaining > queue_limit: step_rejected = remaining - queue_limit,
    #            remaining = queue_limit.
    #         5. step_late = arrivals - step_rejected, если wait_s > slo_wait_s + _EPS, иначе 0.
    #         6. Накопить arrived, served (done), rejected, late; backlog = remaining; peak_backlog, peak_wait_s,
    #            peak_replicas (по готовым), replica_seconds += ready * step_s.
    #         7. Шаг «плохой», если step_late > _EPS или step_rejected > _EPS: запомнить первый такой t
    #            (first_violation_at_s) и конец последнего (t + step_s).
    #       recovered_at_s = конец последнего плохого шага, если он был и последний шаг симуляции не плохой, иначе None.
    #       out_of_slo_share = (rejected + late) / arrived.
    ...


def compare_rules(
    profile: TrafficProfile,
    fleet: FleetConfig,
    rules: Iterable[ScaleRule],
    *,
    duration_s: float,
    step_s: float = 1.0,
) -> dict[str, SurgeReport]:
    # TODO: прогнать simulate_surge для каждого правила; вернуть словарь «имя правила -> отчёт» в порядке
    #       следования. Повторяющееся имя -> ValueError (до того, как результат будет возвращён).
    ...


def monday_profile() -> TrafficProfile:
    """Всплеск после рассылки: 0,7 -> 5,6 rps (в 8 раз) за 10 минут, плато 30 минут."""
    return TrafficProfile(base_rps=0.7, peak_rps=5.6, ramp_start_s=300.0, ramp_s=600.0, hold_s=1800.0)


def monday_fleet() -> FleetConfig:
    """Шесть реплик по 0,4 rps в пределах SLO; холодный старт 14 минут; квота 16 GPU; SLO ожидания 5 с."""
    return FleetConfig(
        replica_rps=0.4,
        initial_replicas=6,
        cold_start_s=840.0,
        slo_wait_s=5.0,
        max_replicas=16,
    )


def standard_rules() -> tuple[ScaleRule, ...]:
    """Три сценария урока: autoscaler по CPU (порог 15%), по очереди и по очереди с тёплым резервом из двух реплик."""
    return (
        ScaleRule("cpu", SIGNAL_CPU, threshold=0.15, step=2, cooldown_s=60.0),
        ScaleRule("queue", SIGNAL_QUEUE_WAIT, threshold=5.0, step=2, cooldown_s=60.0),
        ScaleRule("warm", SIGNAL_QUEUE_WAIT, threshold=5.0, step=2, cooldown_s=60.0, warm_reserve=2),
    )
