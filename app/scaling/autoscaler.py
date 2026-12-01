from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Iterable, Protocol, Sequence

from app.scaling.signals import STATE_UNKNOWN, PoolReport, PoolSignals
from app.scaling.surge_model import FleetConfig, ScaleEvent, monday_fleet

__all__ = [
    "METRIC_CONCURRENCY",
    "METRIC_WAITING",
    "METRIC_KV",
    "METRIC_CPU",
    "METRIC_GPU_UTIL",
    "REASON_NO_SIGNAL",
    "REASON_STEADY",
    "REASON_HELD",
    "REASON_SCALE_UP",
    "REASON_SCALE_DOWN",
    "AutoscalerConfig",
    "Decision",
    "Autoscaler",
    "pool_load",
    "desired_replicas",
    "stabilize",
    "limit_step",
    "max_target_utilization",
    "concurrency_target",
    "RateProfile",
    "BurstProfile",
    "ramp_profile",
    "bursty_profile",
    "scenario_fleet",
    "ServiceModel",
    "ScalingPolicy",
    "FleetReport",
    "simulate_fleet",
    "compare_policies",
    "standard_policies",
]

_EPS = 1e-9  # допуск при сравнении времени и при округлении вверх

# Метрики. Первые три берутся из PoolSignals (урок 1.3); cpu и gpu_util есть только в симуляторе.
METRIC_CONCURRENCY = "concurrency"  # running + waiting, суммарно по пулу
METRIC_WAITING = "waiting"          # только очередь
METRIC_KV = "kv_cache"              # kv_mean * число реплик
METRIC_CPU = "cpu"                  # CPU хоста реплики (только симулятор)
METRIC_GPU_UTIL = "gpu_util"        # «GPU utilization» (только симулятор)
_POOL_METRICS = (METRIC_CONCURRENCY, METRIC_WAITING, METRIC_KV)
_ALL_METRICS = _POOL_METRICS + (METRIC_CPU, METRIC_GPU_UTIL)

REASON_NO_SIGNAL = "no_signal"      # метрик нет: держим текущее число реплик
REASON_STEADY = "steady"            # менять нечего
REASON_HELD = "held"                # изменение рекомендовано, но окно стабилизации или лимит шага его не пустили
REASON_SCALE_UP = "scale_up"
REASON_SCALE_DOWN = "scale_down"


@dataclass(frozen=True)
class AutoscalerConfig:
    target_per_replica: float          # целевое значение метрики на одну реплику (в единицах метрики)
    min_replicas: int = 1
    max_replicas: int = 16
    tolerance: float = 0.1             # «мёртвая зона» вокруг цели, как у HPA
    scale_up_window_s: float = 0.0     # окно стабилизации вверх: берём МИНИМУМ рекомендаций за окно
    scale_down_window_s: float = 300.0  # окно стабилизации вниз: берём МАКСИМУМ рекомендаций за окно
    scale_up_pods: int | None = None   # не больше стольких реплик за scale_up_period_s; None — без лимита
    scale_up_period_s: float = 60.0
    scale_down_pods: int | None = None
    scale_down_period_s: float = 60.0
    count_warming: bool = True         # считать запускаемые реплики уже «заказанными»

    def __post_init__(self) -> None:
        # TODO: ValueError, если target_per_replica <= 0 или не конечен; min_replicas < 1;
        #       max_replicas < min_replicas; tolerance вне [0, 1) или не конечен;
        #       scale_up_window_s / scale_down_window_s < 0 или не конечны;
        #       scale_up_period_s / scale_down_period_s <= 0 или не конечны;
        #       scale_up_pods / scale_down_pods не None и < 1
        ...


@dataclass(frozen=True)
class Decision:
    t_s: float
    current: int        # сколько реплик учтено на входе (ready + warming или только ready — см. count_warming)
    raw_desired: int    # желаемое число после допуска и границ min/max, до окон и лимитов
    stabilized: int     # после окон стабилизации
    target: int         # итог после лимита шага
    reason: str         # REASON_*

    @property
    def delta(self) -> int:
        return self.target - self.current


def pool_load(signals: PoolSignals, metric: str = METRIC_CONCURRENCY) -> float | None:
    # TODO: суммарная нагрузка пула в единицах метрики (autoscaler делит её на цель на реплику).
    #       metric вне METRIC_CONCURRENCY / METRIC_WAITING / METRIC_KV -> ValueError.
    #       signals.replicas <= 0 -> None (сигнала нет — это не «нагрузка ноль»).
    #       concurrency: running + waiting; waiting: waiting;
    #       kv_cache: kv_mean * replicas, а при kv_mean is None -> None
    ...


def desired_replicas(
    total_load: float, target_per_replica: float, planned: int, tolerance: float = 0.1
) -> int:
    # TODO: желаемое число реплик по правилу HPA: ceil(total_load / target_per_replica).
    #       Из-за float вычитайте _EPS перед ceil. total_load == 0 -> 0.
    #       Мёртвая зона: при planned > 0 считайте ratio = total_load / (planned * target_per_replica);
    #       если abs(ratio - 1) <= tolerance + _EPS — вернуть planned без изменений.
    #       total_load < 0 или не конечен, target_per_replica <= 0 или не конечен, planned < 0,
    #       tolerance вне [0, 1) или не конечен -> ValueError
    ...


def stabilize(
    history: Sequence[tuple[float, int]],
    now_s: float,
    current: int,
    desired: int,
    up_window_s: float,
    down_window_s: float,
) -> int:
    # TODO: окна стабилизации как у HPA. history — прошлые рекомендации (время, число реплик),
    #       текущая рекомендация desired в history НЕ входит, но учитывается.
    #       up   = min(desired, рекомендации с возрастом now_s - t < up_window_s)
    #       down = max(desired, рекомендации с возрастом now_s - t < down_window_s)
    #       Результат: start = current; если start < up -> start = up; если start > down -> start = down.
    #       Граница окна строгая: рекомендация возрастом ровно в окно уже не учитывается
    ...


def limit_step(
    current: int,
    target: int,
    actions: Sequence[tuple[float, int]],
    now_s: float,
    *,
    up_pods: int | None,
    down_pods: int | None,
    up_period_s: float,
    down_period_s: float,
) -> int:
    # TODO: ограничить скорость изменения. actions — уже выполненные изменения (время, знаковая дельта).
    #       target > current: up_pods is None -> target; иначе used = сумма положительных дельт
    #       с возрастом now_s - t < up_period_s; разрешено max(0, up_pods - used); вернуть min(target, current + разрешено).
    #       target < current — симметрично по отрицательным дельтам, down_pods и down_period_s:
    #       вернуть max(target, current - разрешено). target == current -> target
    ...


def max_target_utilization(
    growth_rps_per_s: float, cold_start_s: float, ready_replicas: int, replica_rps: float
) -> float:
    # TODO: до какой загрузки можно «целиться», если ёмкость появляется через cold_start_s,
    #       а поток растёт на growth_rps_per_s каждую секунду:
    #       max(0, 1 - growth_rps_per_s * cold_start_s / (ready_replicas * replica_rps)).
    #       0 означает: никакой порог не спасает, нужен заранее прогретый запас (урок 6.2).
    #       growth_rps_per_s или cold_start_s < 0 или не конечны; ready_replicas < 1;
    #       replica_rps <= 0 или не конечен -> ValueError
    ...


def concurrency_target(utilization: float, replica_rps: float, stream_s: float) -> float:
    # TODO: перевести целевую загрузку в цель по числу запросов в работе на реплику (закон Литтла):
    #       utilization * replica_rps * stream_s.
    #       utilization вне (0, 1], replica_rps <= 0, stream_s <= 0 (или не конечны) -> ValueError
    ...


class Autoscaler:
    """Контроллер числа реплик. Состояние: история рекомендаций и уже выполненных изменений.
    Предполагается, что вызывающий применяет Decision.delta: контроллер сам записывает его как выполненное."""

    def __init__(self, config: AutoscalerConfig) -> None:
        self.config = config
        self._recs: list[tuple[float, int]] = []     # (время, raw_desired)
        self._actions: list[tuple[float, int]] = []  # (время, знаковая дельта)
        self._last_t: float | None = None

    @property
    def recommendations(self) -> tuple[tuple[float, int], ...]:
        return tuple(self._recs)

    @property
    def actions(self) -> tuple[tuple[float, int], ...]:
        return tuple(self._actions)

    def decide(
        self, now_s: float, total_load: float | None, *, ready: int, warming: int = 0
    ) -> Decision:
        # TODO: один цикл контроллера.
        #       0. ready < 0 или warming < 0 -> ValueError; now_s меньше предыдущего вызова -> ValueError.
        #       1. current = ready + warming, если config.count_warming, иначе ready.
        #       2. total_load is None -> Decision(now_s, current, current, current, current, REASON_NO_SIGNAL);
        #          в историю ничего не пишем.
        #       3. raw = desired_replicas(total_load, target_per_replica, current, tolerance),
        #          затем в границы [min_replicas, max_replicas].
        #       4. stabilized = stabilize(self._recs, now_s, current, raw, окна из config).
        #       5. target = limit_step(current, stabilized, self._actions, now_s, лимиты из config).
        #       6. Дописать (now_s, raw) в self._recs. Старые записи можно выбрасывать:
        #          нужны только те, что моложе max(scale_up_window_s, scale_down_window_s).
        #       7. delta = target - current; если не 0 — дописать (now_s, delta) в self._actions
        #          (хранить достаточно записи моложе max(scale_up_period_s, scale_down_period_s)).
        #       8. reason: delta > 0 -> REASON_SCALE_UP; delta < 0 -> REASON_SCALE_DOWN;
        #          иначе REASON_STEADY, если raw == current, и REASON_HELD, если raw != current.
        ...

    def decide_report(
        self, report: PoolReport, *, ready: int, warming: int = 0, metric: str = METRIC_CONCURRENCY
    ) -> Decision:
        """Вход «из урока 1.3»: готовый PoolReport. Состояние unknown — это отсутствие сигнала."""
        load = None if report.state == STATE_UNKNOWN else pool_load(report.signals, metric)
        return self.decide(report.t_s, load, ready=ready, warming=warming)


# ---------------------------------------------------------------------------
# Симулятор флота со scale down
# ---------------------------------------------------------------------------


class RateProfile(Protocol):
    """Подходит и surge_model.TrafficProfile (если выполнено задание 1.1), и BurstProfile."""

    def rate_at(self, t_s: float) -> float: ...


@dataclass(frozen=True)
class BurstProfile:
    """Всплеск base -> peak: рост start_s..start_s+ramp_s, плато hold_s, мгновенный возврат.
    При period_s всплеск повторяется каждые period_s секунд."""

    base_rps: float
    peak_rps: float
    start_s: float
    ramp_s: float
    hold_s: float
    period_s: float | None = None

    def rate_at(self, t_s: float) -> float:
        u = t_s if self.period_s is None else t_s % self.period_s
        if u < self.start_s:
            return self.base_rps
        if u < self.start_s + self.ramp_s:
            return self.base_rps + (self.peak_rps - self.base_rps) * (u - self.start_s) / self.ramp_s
        if u < self.start_s + self.ramp_s + self.hold_s:
            return self.peak_rps
        return self.base_rps


def ramp_profile() -> BurstProfile:
    """Медленный рост 0,7 -> 3,6 rps за 15 минут, плато 20 минут, период 1 час."""
    return BurstProfile(0.7, 3.6, 300.0, 900.0, 1200.0, period_s=3600.0)


def bursty_profile() -> BurstProfile:
    """Резкие короткие всплески: рост 100 с, плато 500 с, период 25 минут."""
    return BurstProfile(0.7, 3.6, 100.0, 100.0, 500.0, period_s=1500.0)


def scenario_fleet() -> FleetConfig:
    """Флот «понедельника» (6 реплик по 0,4 rps, потолок 16, SLO ожидания 5 с), но холодный старт 5 минут:
    допущение примера — образ и веса уже лежат на ноде (урок 5.1)."""
    return dataclasses.replace(monday_fleet(), cold_start_s=300.0)


@dataclass(frozen=True)
class ServiceModel:
    stream_s: float = 20.0          # сколько запрос живёт на реплике (закон Литтла: в работе = rps * stream_s)
    drain_deadline_s: float = 30.0  # сколько реплика дорабатывает стримы при scale down; 0 — убить сразу

    def __post_init__(self) -> None:
        if not (math.isfinite(self.stream_s) and self.stream_s > 0):
            raise ValueError("stream_s должен быть положительным и конечным")
        if not (math.isfinite(self.drain_deadline_s) and self.drain_deadline_s >= 0):
            raise ValueError("drain_deadline_s должен быть неотрицательным и конечным")


@dataclass(frozen=True)
class ScalingPolicy:
    name: str
    metric: str                  # METRIC_CONCURRENCY | METRIC_CPU | METRIC_GPU_UTIL
    config: AutoscalerConfig     # target_per_replica — в единицах метрики: доля для cpu/gpu_util, запросы для concurrency
    interval_s: float = 15.0     # период принятия решений (в HPA это период синхронизации)
    cpu_at_saturation: float = 0.3  # «физика» примера: CPU хоста полностью загруженной реплики

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("name не может быть пустым")
        if self.metric not in _ALL_METRICS:
            raise ValueError(f"неизвестная метрика {self.metric!r}")
        if self.metric in (METRIC_WAITING, METRIC_KV):
            raise ValueError("симулятор поддерживает метрики concurrency, cpu, gpu_util")
        if not (math.isfinite(self.interval_s) and self.interval_s > 0):
            raise ValueError("interval_s должен быть положительным и конечным")
        if not 0 < self.cpu_at_saturation <= 1:
            raise ValueError("cpu_at_saturation должен быть в (0, 1]")


@dataclass(frozen=True)
class FleetReport:
    name: str
    arrived: float
    served: float
    rejected: float
    late: float
    final_backlog: float
    out_of_slo_share: float          # (rejected + late) / arrived
    peak_backlog: float
    peak_wait_s: float
    peak_replicas: int               # максимум оплачиваемых реплик: ready + warming + draining
    final_replicas: int              # ready + warming в конце симуляции
    replica_seconds: float           # оплачиваемые реплики * время (основа GPU-часов)
    warming_seconds: float           # из них: реплики, которые платят, но ещё не обслуживают
    cold_starts: int                 # сколько реплик запущено за время симуляции
    replicas_removed: int            # сколько реплик убрано (отменённые warming + ушедшие в drain)
    aborted_streams: float           # стримы, оборванные scale down
    first_violation_at_s: float | None
    recovered_at_s: float | None
    scale_events: tuple[ScaleEvent, ...]  # added > 0 — запуск (ready_at_s = decided + cold start), added < 0 — удаление

    @property
    def outage_s(self) -> float | None:
        if self.first_violation_at_s is None:
            return 0.0
        if self.recovered_at_s is None:
            return None
        return self.recovered_at_s - self.first_violation_at_s

    @property
    def reversals(self) -> int:
        """Сколько раз направление масштабирования сменилось (вверх -> вниз или вниз -> вверх)."""
        signs = [1 if e.added > 0 else -1 for e in self.scale_events if e.added != 0]
        return sum(1 for a, b in zip(signs, signs[1:]) if a != b)

    def gpu_hours(self, gpus_per_replica: int = 1) -> float:
        return self.replica_seconds * gpus_per_replica / 3600.0


def simulate_fleet(
    profile: RateProfile,
    fleet: FleetConfig,
    policy: ScalingPolicy,
    *,
    service: ServiceModel | None = None,
    duration_s: float,
    step_s: float = 1.0,
) -> FleetReport:
    # TODO: дискретная симуляция, шаги k = 0 .. ceil(duration_s / step_s - _EPS) - 1, t = k * step_s.
    #       duration_s или step_s <= 0 или не конечны -> ValueError. service по умолчанию ServiceModel().
    #       Состояние: ready = fleet.initial_replicas; warming — список (ready_at, число);
    #       draining — список (stop_at, число); backlog = 0 (float); autoscaler = Autoscaler(policy.config);
    #       next_decision = 0.0. Реплик не меньше одной: ready никогда не опускается ниже 1.
    #
    #       Порядок на каждом шаге:
    #       1. Завершения: warming с ready_at <= t + _EPS переходят в ready; draining с stop_at <= t + _EPS исчезают.
    #       2. rate = profile.rate_at(t); arrivals = rate * step_s; capacity_rps = ready * fleet.replica_rps;
    #          wait_s = backlog / capacity_rps (по очереди на НАЧАЛО шага);
    #          busy = min(1, (rate + backlog / step_s) / capacity_rps) — доля занятости реплик.
    #       3. Решение, если t >= next_decision - _EPS (затем next_decision = t + policy.interval_s):
    #          метрика: cpu -> total = cpu_at_saturation * busy * ready; gpu_util -> total = busy * ready;
    #          concurrency -> throughput = busy * capacity_rps, сигналы пула
    #          PoolSignals(t_s=t, replicas=ready, running=throughput * service.stream_s, waiting=backlog),
    #          total = pool_load(signals, METRIC_CONCURRENCY).
    #          d = autoscaler.decide(t, total, ready=ready, warming=<сумма warming>).
    #          d.delta > 0: свободные места = fleet.max_replicas - (ready + warming + draining);
    #            add = min(d.delta, max(0, места)); если add > 0 — warming.append((t + fleet.cold_start_s, add)),
    #            cold_starts += add, ScaleEvent(t, t + fleet.cold_start_s, add).
    #          d.delta < 0: need = -d.delta. Сначала отменить warming — с самых поздних по ready_at
    #            (они ещё ничего не обслуживали, стримов нет). Остаток k = min(need, ready - 1) снять с ready:
    #            в работе на каждой снятой реплике busy * replica_rps * stream_s запросов;
    #            оборвано из них долю max(0, min(1, 1 - drain_deadline_s / stream_s)) (стримы заканчиваются
    #            равномерно в пределах stream_s); aborted_streams += k * в_работе * доля;
    #            ready -= k; если drain_deadline_s > 0 — draining.append((t + min(drain_deadline_s, stream_s), k)),
    #            иначе реплики исчезают сразу. capacity_rps пересчитать.
    #            replicas_removed += отменённые + k; если их > 0 — ScaleEvent(t, t, -(отменённые + k)).
    #       4. Обслуживание: total = backlog + arrivals; done = min(total, capacity_rps * step_s);
    #          remaining = total - done; при fleet.queue_limit не None и remaining > queue_limit:
    #          step_rejected = remaining - queue_limit, remaining = queue_limit.
    #       5. step_late = arrivals - step_rejected, если wait_s > fleet.slo_wait_s + _EPS, иначе 0.
    #       6. Учёт: arrived, served (done), rejected, late; backlog = remaining; peak_backlog; peak_wait_s;
    #          оплачиваемых paid = ready + warming + draining (ПОСЛЕ решения): peak_replicas = max(paid),
    #          replica_seconds += paid * step_s, warming_seconds += warming * step_s.
    #       7. Шаг «плохой», если step_late > _EPS или step_rejected > _EPS: first_violation_at_s — начало
    #          первого плохого шага, конец последнего плохого — t + step_s.
    #       recovered_at_s = конец последнего плохого шага, если он был и последний шаг симуляции не плохой, иначе None.
    #       out_of_slo_share = (rejected + late) / arrived (0.0, если arrived == 0);
    #       final_replicas = ready + warming в конце; name = policy.name.
    ...


def compare_policies(
    profile: RateProfile,
    fleet: FleetConfig,
    policies: Iterable[ScalingPolicy],
    *,
    service: ServiceModel | None = None,
    duration_s: float,
    step_s: float = 1.0,
) -> dict[str, FleetReport]:
    # TODO: simulate_fleet для каждой политики; вернуть словарь «имя -> отчёт» в порядке следования.
    #       Повторяющееся имя -> ValueError
    ...


def standard_policies(fleet: FleetConfig) -> tuple[ScalingPolicy, ...]:
    """Три политики урока: HPA «по CPU» (цель 15%), HPA «по GPU utilization» (цель 80%) и «по сигналам пула»:
    запросов в работе на реплику 4,8 = загрузка 60% при 0,4 rps и 20 с на запрос (max_target_utilization для
    потока, который растёт на ~0,0032 rps/с при холодном старте 300 с), окно вниз 10 минут, вверх не больше 4 реплик
    в минуту, вниз не больше 1 реплики в 2 минуты. Минимум — стартовый размер флота, максимум — квота."""
    lo, hi = fleet.initial_replicas, fleet.max_replicas
    return (
        ScalingPolicy("cpu", METRIC_CPU, AutoscalerConfig(0.15, lo, hi, scale_down_window_s=300.0)),
        ScalingPolicy("gpu_util", METRIC_GPU_UTIL, AutoscalerConfig(0.8, lo, hi, scale_down_window_s=300.0)),
        ScalingPolicy(
            "signal",
            METRIC_CONCURRENCY,
            AutoscalerConfig(
                4.8, lo, hi,
                scale_down_window_s=600.0,
                scale_up_pods=4, scale_up_period_s=60.0,
                scale_down_pods=1, scale_down_period_s=120.0,
            ),
        ),
    )
