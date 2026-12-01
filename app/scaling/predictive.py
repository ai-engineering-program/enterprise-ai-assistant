from __future__ import annotations

import math
import random
import statistics
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from app.scaling.autoscaler import Autoscaler, AutoscalerConfig
from app.scaling.surge_model import FleetConfig

__all__ = [
    "WEEK_S",
    "STAT_MEDIAN",
    "STAT_MEAN",
    "STAT_MAX",
    "MODE_REACTIVE",
    "MODE_PREDICTIVE",
    "MODE_COMBINED",
    "LoadSeries",
    "KnownEvent",
    "SeasonalModel",
    "ForecastError",
    "Strategy",
    "Violation",
    "WeekReport",
    "slot_of_week",
    "weekly_growth",
    "fit_seasonal",
    "apply_events",
    "peak_forecast_rps",
    "forecast_error",
    "margin_for_coverage",
    "replicas_for_rps",
    "lead_time_s",
    "target_replicas",
    "replica_schedule",
    "warm_pool_size",
    "decision_load",
    "extra_cost_per_saved_request_rub",
    "weekly_history",
    "week_fleet",
    "thursday_campaign",
    "standard_strategies",
    "simulate_week",
    "compare_strategies",
]

_EPS = 1e-9

WEEK_S = 7 * 24 * 3600.0  # длина недели в секундах; неделя начинается в понедельник 00:00

# Статистики, которыми свёртываются недели истории в один профиль.
STAT_MEDIAN = "median"
STAT_MEAN = "mean"
STAT_MAX = "max"
_STATISTICS = (STAT_MEDIAN, STAT_MEAN, STAT_MAX)

# Режимы стратегии масштабирования.
MODE_REACTIVE = "reactive"      # нагрузка из наблюдения (running + waiting), как в уроке 6.1
MODE_PREDICTIVE = "predictive"  # нагрузка только из прогноза
MODE_COMBINED = "combined"      # максимум из наблюдения и прогноза
_MODES = (MODE_REACTIVE, MODE_PREDICTIVE, MODE_COMBINED)


# ---------------------------------------------------------------------------
# Данные: ряд нагрузки и известные события (готово)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LoadSeries:
    """Ряд нагрузки: values[i] — средний rps в интервале [i * step_s, (i + 1) * step_s).
    Время 0 — понедельник 00:00. step_s должен делить неделю нацело."""

    step_s: float
    values: tuple[float, ...]

    def __post_init__(self) -> None:
        if not (math.isfinite(self.step_s) and self.step_s > 0):
            raise ValueError("step_s должен быть положительным и конечным")
        slots = WEEK_S / self.step_s
        if abs(slots - round(slots)) > 1e-6:
            raise ValueError("step_s должен делить неделю нацело")
        if any((not math.isfinite(v)) or v < 0 for v in self.values):
            raise ValueError("значения нагрузки должны быть неотрицательными и конечными")

    @property
    def slots_per_week(self) -> int:
        return int(round(WEEK_S / self.step_s))

    @property
    def duration_s(self) -> float:
        return len(self.values) * self.step_s

    @property
    def full_weeks(self) -> int:
        return len(self.values) // self.slots_per_week

    def week(self, index: int) -> tuple[float, ...]:
        n = self.slots_per_week
        if not 0 <= index < self.full_weeks:
            raise IndexError("такой полной недели в ряду нет")
        return self.values[index * n : (index + 1) * n]

    def slice_weeks(self, first: int, stop: int) -> "LoadSeries":
        """Недели [first, stop) как новый ряд; время нового ряда снова начинается с понедельника 00:00."""
        if not 0 <= first < stop <= self.full_weeks:
            raise ValueError("недопустимый диапазон недель")
        n = self.slots_per_week
        return LoadSeries(self.step_s, self.values[first * n : stop * n])

    def rate_at(self, t_s: float) -> float:
        """Совместимо с RateProfile из autoscaler.py. Вне ряда нагрузка равна нулю."""
        if t_s < 0 or t_s >= self.duration_s:
            return 0.0
        return self.values[int((t_s + _EPS) // self.step_s)]


@dataclass(frozen=True)
class KnownEvent:
    """Известное заранее событие (рассылка, акция, релиз). Время — от понедельника 00:00 прогнозируемой недели.
    Действует на [start_s, start_s + duration_s): нагрузка умножается на multiplier, затем прибавляется extra_rps."""

    name: str
    start_s: float
    duration_s: float
    extra_rps: float = 0.0
    multiplier: float = 1.0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.start_s) and math.isfinite(self.duration_s) and self.duration_s > 0):
            raise ValueError("start_s и duration_s должны быть конечными, duration_s > 0")
        if not (math.isfinite(self.extra_rps) and self.extra_rps >= 0):
            raise ValueError("extra_rps должен быть неотрицательным и конечным")
        if not (math.isfinite(self.multiplier) and self.multiplier > 0):
            raise ValueError("multiplier должен быть положительным и конечным")

    def active_at(self, t_s: float) -> bool:
        return self.start_s <= t_s < self.start_s + self.duration_s


# ---------------------------------------------------------------------------
# Прогноз по недельной сезонности (задание 1)
# ---------------------------------------------------------------------------


def slot_of_week(t_s: float, step_s: float) -> int:
    # TODO: номер интервала внутри недели: int((t_s % WEEK_S) / step_s), с поправкой _EPS на float.
    #       Время может быть отрицательным (оборачивается назад: -step_s -> последний слот) и больше недели.
    #       Результат в [0, слотов_в_неделе). t_s не конечен, step_s <= 0 или не конечен,
    #       step_s не делит неделю нацело (|слотов * step_s - WEEK_S| > 1e-6) -> ValueError
    ...


def weekly_growth(history: LoadSeries) -> float:
    # TODO: рост «неделя к неделе» по полным неделям истории (history.full_weeks, history.week(i)).
    #       Нет полной недели -> ValueError; одна неделя -> 1.0.
    #       Иначе (сумма последней недели / сумма первой) ** (1 / (n - 1)): среднее геометрическое
    #       отношений соседних недель. Если сумма первой или последней недели <= 0 -> 1.0.
    #       Неполный хвост ряда не учитывается
    ...


@dataclass(frozen=True)
class SeasonalModel:
    """Недельный профиль, приведённый к уровню последней недели истории, и рост от недели к неделе."""

    step_s: float
    profile: tuple[float, ...]   # rps по слотам недели на уровне последней недели истории
    growth_per_week: float       # множитель «неделя к неделе»
    weeks_fitted: int
    statistic: str = STAT_MEDIAN

    def predict(self, t_s: float, events: Sequence[KnownEvent] = ()) -> float:
        # TODO: прогноз rps в момент t_s (секунды от понедельника 00:00 ПРОГНОЗИРУЕМОЙ недели).
        #       t_s < 0 или не конечно -> ValueError.
        #       week = int(t_s // WEEK_S); base = profile[slot_of_week(t_s, step_s)] * growth_per_week ** (week + 1):
        #       профиль приведён к уровню последней недели истории, поэтому первая прогнозируемая неделя
        #       стоит на ОДИН шаг роста впереди неё. Затем apply_events(base, events, t_s)
        ...


def fit_seasonal(
    history: LoadSeries, *, statistic: str = STAT_MEDIAN, trend: bool = True
) -> SeasonalModel:
    # TODO: недельный профиль по истории.
    #       statistic не из STAT_MEDIAN / STAT_MEAN / STAT_MAX -> ValueError; нет полной недели -> ValueError.
    #       growth = weekly_growth(history), если trend и недель >= 2, иначе 1.0.
    #       Каждую неделю k (из n) приведите к уровню последней: значения * growth ** (n - 1 - k)
    #       (более ранняя неделя была меньше, её нужно УВЕЛИЧИТЬ). Затем по каждому слоту недели
    #       возьмите статистику по неделям (median / mean / max; при чётном числе недель median — середина двух).
    #       Вернуть SeasonalModel(history.step_s, profile, growth, n, statistic)
    ...


def apply_events(base_rps: float, events: Sequence[KnownEvent], t_s: float) -> float:
    # TODO: нагрузка с учётом событий, активных в момент t_s (KnownEvent.active_at: начало включительно,
    #       конец исключительно). Все активные события перемножают нагрузку (multiplier), затем
    #       суммы extra_rps прибавляются: (base * prod(multiplier)) + sum(extra_rps). Нет активных -> base_rps
    ...


def peak_forecast_rps(
    model: SeasonalModel, t_s: float, horizon_s: float, events: Sequence[KnownEvent] = ()
) -> float:
    # TODO: максимум прогноза model.predict(., events) на отрезке [t_s, t_s + horizon_s], ГРАНИЦЫ ВКЛЮЧИТЕЛЬНО.
    #       horizon_s < 0 или не конечен -> ValueError.
    #       Прогноз кусочно-постоянный, поэтому достаточно проверить точки: t_s; каждую границу слота
    #       k * step_s, попавшую в (t_s, t_s + horizon_s] (с допуском _EPS); и начала событий events,
    #       попавшие в (t_s, t_s + horizon_s] (событие может начаться в середине слота).
    #       Окно может перейти в следующую неделю: predict сам применит рост
    ...


@dataclass(frozen=True)
class ForecastError:
    wape: float         # sum|f - a| / sum a: средняя относительная ошибка, взвешенная нагрузкой
    bias: float         # (sum f - sum a) / sum a: смещение, меньше нуля — прогноз занижает
    under_share: float  # доля запросов в слотах, где прогноз ниже факта больше чем на tolerance
    slots: int


def forecast_error(
    model: SeasonalModel,
    actual: LoadSeries,
    events: Sequence[KnownEvent] = (),
    *,
    tolerance: float = 0.1,
) -> ForecastError:
    # TODO: сравнить прогноз с фактом по слотам: f_i = model.predict(i * actual.step_s, events), a_i = actual.values[i].
    #       actual.step_s != model.step_s -> ValueError; tolerance вне [0, 1) -> ValueError.
    #       wape = sum|f - a| / sum a; bias = (sum f - sum a) / sum a (меньше нуля: прогноз занижает);
    #       under_share = (сумма a по слотам, где f < a * (1 - tolerance) - _EPS) / sum a.
    #       sum a == 0 -> ForecastError(0.0, 0.0, 0.0, число слотов). slots = число слотов ряда
    ...


def margin_for_coverage(
    model: SeasonalModel,
    actual: LoadSeries,
    *,
    coverage: float = 0.95,
    events: Sequence[KnownEvent] = (),
    only_above_rps: float = 0.0,
) -> float:
    # TODO: запас на неточность прогноза: во сколько раз его нужно умножить, чтобы покрыть долю coverage слотов.
    #       Для слотов, где прогноз f_i > only_above_rps и f_i > 0, соберите отношения a_i / f_i
    #       (f_i = model.predict(i * step_s, events)), возьмите квантиль уровня coverage
    #       (линейная интерполяция, как numpy.quantile) и верните max(1.0, квантиль).
    #       Подходящих слотов нет -> 1.0. actual.step_s != model.step_s или coverage вне (0, 1] -> ValueError
    ...


# ---------------------------------------------------------------------------
# Планирование реплик с упреждением и warm pool (задание 2)
# ---------------------------------------------------------------------------


def replicas_for_rps(rps: float, replica_rps: float, target_utilization: float = 1.0) -> int:
    # TODO: сколько реплик нужно под rps: ceil(rps / (replica_rps * target_utilization)); из-за float вычитайте _EPS
    #       перед ceil (1,1 / 0,1 = 11,000000000000002 не должно давать 12). rps == 0 -> 0.
    #       rps < 0 или не конечен, replica_rps <= 0 или не конечен, target_utilization вне (0, 1] -> ValueError
    ...


def lead_time_s(cold_start_s: float, interval_s: float, safety_s: float = 0.0) -> float:
    # TODO: на сколько секунд вперёд нужно смотреть, чтобы заказать реплику вовремя:
    #       cold_start_s + interval_s + safety_s (решение принимается раз в interval_s,
    #       поэтому в худшем случае реплику заказывают на целый интервал позже).
    #       Любой аргумент < 0 или не конечен -> ValueError
    ...


def target_replicas(
    model: SeasonalModel,
    t_s: float,
    *,
    lead_s: float,
    replica_rps: float,
    target_utilization: float = 1.0,
    margin: float = 1.0,
    events: Sequence[KnownEvent] = (),
    min_replicas: int = 0,
    max_replicas: int | None = None,
) -> int:
    # TODO: сколько реплик должно быть заказано в момент t_s, чтобы пережить прогнозный пик ближайших lead_s секунд:
    #       peak = peak_forecast_rps(model, t_s, lead_s, events) * margin;
    #       n = replicas_for_rps(peak, replica_rps, target_utilization); затем в границы [min_replicas, max_replicas].
    #       margin <= 0 или не конечен, min_replicas < 0, max_replicas < min_replicas -> ValueError
    ...


def replica_schedule(
    model: SeasonalModel,
    *,
    duration_s: float,
    step_s: float,
    lead_s: float,
    replica_rps: float,
    target_utilization: float = 1.0,
    margin: float = 1.0,
    events: Sequence[KnownEvent] = (),
    min_replicas: int = 0,
    max_replicas: int | None = None,
) -> tuple[int, ...]:
    # TODO: расписание числа реплик: для i = 0 .. ceil(duration_s / step_s - _EPS) - 1 вызвать target_replicas
    #       в момент i * step_s с теми же параметрами. duration_s или step_s <= 0 или не конечны -> ValueError.
    #       Результат — кортеж длиной «число шагов»; его используют capacity review (урок 9.1) и финальный проект
    ...


def warm_pool_size(
    rise_rps: float,
    ramp_s: float,
    cold_start_s: float,
    replica_rps: float,
    target_utilization: float = 1.0,
) -> int:
    # TODO: сколько реплик держать прогретыми заранее, чтобы пережить рост, пока стартуют новые.
    #       Пока реплика стартует cold_start_s, успевает прийти не весь рост, а:
    #         ramp_s <= cold_start_s: весь рост rise_rps;
    #         иначе:                  rise_rps * cold_start_s / ramp_s.
    #       Вернуть replicas_for_rps(это значение, replica_rps, target_utilization).
    #       rise_rps, ramp_s или cold_start_s < 0 или не конечны -> ValueError (ramp_s = 0 — мгновенный скачок)
    ...


def decision_load(mode: str, observed: float | None, forecast: float | None) -> float | None:
    # TODO: какую нагрузку подать в Autoscaler.decide. Режим не из MODE_* -> ValueError.
    #       MODE_REACTIVE: observed (прогноз игнорируется, даже если он больше);
    #       MODE_PREDICTIVE: forecast (наблюдение игнорируется);
    #       MODE_COMBINED: максимум из тех двух, что не None; оба None -> None.
    #       Ноль — настоящее значение, а не «нет сигнала»
    ...


def extra_cost_per_saved_request_rub(
    base: "WeekReport", other: "WeekReport", rub_per_replica_hour: float
) -> float | None:
    # TODO: сколько рублей стоит каждый спасённый запрос: other против base.
    #       rub_per_replica_hour < 0 или не конечен -> ValueError.
    #       saved = base.late - other.late; saved <= _EPS -> None (ничего не спасено).
    #       extra_hours = (other.replica_seconds - base.replica_seconds) / 3600.
    #       Вернуть extra_hours * rub_per_replica_hour / saved (может быть отрицательным: other и дешевле, и лучше)
    ...


# ---------------------------------------------------------------------------
# Сценарий недели и симулятор (готово, не задание)
# ---------------------------------------------------------------------------

_WEEKDAY_POINTS = ((0.0, 0.6), (6.0, 0.6), (9.0, 1.6), (12.0, 2.2), (14.0, 2.4), (18.0, 2.0), (22.0, 1.0), (24.0, 0.6))
_WEEKEND_POINTS = ((0.0, 0.5), (8.0, 0.5), (12.0, 1.0), (20.0, 0.8), (24.0, 0.5))
SPIKE_START_S = 9 * 3600.0   # понедельник 09:00
SPIKE_RAMP_S = 150.0         # рост за 2,5 минуты
SPIKE_HOLD_S = 1200.0        # плато 20 минут
SPIKE_PEAK_RPS = 5.6


def _daily_rate(day: int, hour: float) -> float:
    pts = _WEEKEND_POINTS if day >= 5 else _WEEKDAY_POINTS
    return float(np.interp(hour, [p[0] for p in pts], [p[1] for p in pts]))


def weekly_history(
    weeks: int,
    *,
    seed: int = 7,
    step_s: float = 60.0,
    weekly_growth: float = 1.03,
    noise: float = 0.05,
    spike_jitter: float = 0.10,
    events_by_week: dict[int, Sequence[KnownEvent]] | None = None,
) -> LoadSeries:
    """Синтетическая история ассистента поддержки: суточный профиль, выходные, понедельничный пик в 09:00
    (рассылка: рост до 5,6 rps за 150 с, плато 20 минут, амплитуда меняется на ±spike_jitter от недели к неделе),
    рост объёма на weekly_growth в неделю и шум noise в каждом интервале. Детерминирована при заданном seed.
    events_by_week[w] — события недели w (время от начала этой недели): они входят в факт."""
    if weeks < 1:
        raise ValueError("weeks должен быть не меньше 1")
    rng = random.Random(seed)
    slots = int(round(WEEK_S / step_s))
    events_by_week = events_by_week or {}
    out: list[float] = []
    for w in range(weeks):
        level = weekly_growth ** w
        amp = SPIKE_PEAK_RPS * (1.0 + rng.uniform(-spike_jitter, spike_jitter))
        evs = tuple(events_by_week.get(w, ()))
        for i in range(slots):
            t = (i + 0.5) * step_s  # середина интервала
            day, sec = divmod(t, 86400.0)
            base = _daily_rate(int(day), sec / 3600.0)
            if int(day) == 0:
                u = t - SPIKE_START_S
                if 0 <= u < SPIKE_RAMP_S:
                    base += (amp - base) * u / SPIKE_RAMP_S
                elif SPIKE_RAMP_S <= u < SPIKE_RAMP_S + SPIKE_HOLD_S:
                    base = amp
            rate = base
            for ev in evs:  # события факта; собственная копия правила, чтобы генератор не зависел от задания
                if ev.active_at(t):
                    rate = rate * ev.multiplier + ev.extra_rps
            rate *= level * max(0.0, 1.0 + rng.gauss(0.0, noise))
            out.append(max(0.0, rate))
    return LoadSeries(step_s, tuple(out))


def week_fleet() -> FleetConfig:
    """Флот недели: 0,4 rps на реплику в пределах SLO, минимум 4 реплики, потолок 28, холодный старт 8 минут,
    SLO ожидания 5 с."""
    return FleetConfig(
        replica_rps=0.4, initial_replicas=4, cold_start_s=480.0, slo_wait_s=5.0, max_replicas=28
    )


def thursday_campaign() -> KnownEvent:
    """Известное событие: пуш-кампания в четверг 14:00, плюс 2 rps на 30 минут."""
    return KnownEvent("push_campaign", 3 * 86400.0 + 14 * 3600.0, 1800.0, extra_rps=2.0)


@dataclass(frozen=True)
class Strategy:
    name: str
    mode: str = MODE_REACTIVE
    utilization: float = 0.7        # целевая загрузка реплики относительно replica_rps
    lead_s: float = 0.0             # упреждение прогноза (для predictive и combined)
    margin: float = 1.0             # запас на неточность прогноза
    warm_pool: int = 0              # постоянный запас реплик сверх fleet.initial_replicas (пол min_replicas)
    interval_s: float = 30.0        # период решений контроллера
    scale_down_window_s: float = 600.0

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("name не может быть пустым")
        if self.mode not in _MODES:
            raise ValueError(f"неизвестный режим {self.mode!r}")
        if not 0 < self.utilization <= 1:
            raise ValueError("utilization должна быть в (0, 1]")
        if self.warm_pool < 0 or self.lead_s < 0 or self.margin <= 0 or self.interval_s <= 0:
            raise ValueError("недопустимые параметры стратегии")


@dataclass(frozen=True)
class Violation:
    start_s: float
    end_s: float
    late: float  # запросов, обслуженных вне SLO в этом окне


@dataclass(frozen=True)
class WeekReport:
    name: str
    arrived: float
    late: float                   # запросы, пришедшие, когда ожидание в очереди превышало SLO
    final_backlog: float
    peak_wait_s: float
    peak_replicas: int            # максимум оплачиваемых реплик: ready + warming
    replica_seconds: float        # оплачиваемые реплики * время
    warming_seconds: float        # из них: платят, но ещё не обслуживают
    cold_starts: int
    violations: tuple[Violation, ...]

    @property
    def out_of_slo_share(self) -> float:
        return self.late / self.arrived if self.arrived > 0 else 0.0

    @property
    def violation_s(self) -> float:
        return sum(v.end_s - v.start_s for v in self.violations)

    def gpu_hours(self, gpus_per_replica: int = 1) -> float:
        return self.replica_seconds * gpus_per_replica / 3600.0

    def cost_rub(self, rub_per_replica_hour: float) -> float:
        return self.replica_seconds / 3600.0 * rub_per_replica_hour


def simulate_week(
    actual: LoadSeries,
    fleet: FleetConfig,
    strategy: Strategy,
    *,
    model: SeasonalModel | None = None,
    events: Sequence[KnownEvent] = (),
    stream_s: float = 20.0,
    step_s: float = 30.0,
) -> WeekReport:
    """Дискретная симуляция флота под фактической нагрузкой actual. Контроллер — Autoscaler урока 6.1;
    нагрузка для него зависит от режима (decision_load). Ёмкость даёт только ready; warming оплачивается.
    Нужен выполненный урок 6.1 (Autoscaler.decide). events — известные события, о которых знает прогноз."""
    if strategy.mode != MODE_REACTIVE and model is None:
        raise ValueError("для режимов predictive и combined нужна модель прогноза")
    if not (math.isfinite(step_s) and step_s > 0):
        raise ValueError("step_s должен быть положительным и конечным")
    target = strategy.utilization * fleet.replica_rps * stream_s
    floor = fleet.initial_replicas + strategy.warm_pool
    scaler = Autoscaler(
        AutoscalerConfig(
            target_per_replica=target,
            min_replicas=floor,
            max_replicas=max(fleet.max_replicas, floor),
            scale_down_window_s=strategy.scale_down_window_s,
            scale_down_pods=2,
            scale_down_period_s=60.0,
        )
    )
    ready = floor
    warming: list[tuple[float, int]] = []
    backlog = 0.0
    next_decision = 0.0
    arrived = late = 0.0
    peak_wait = 0.0
    peak_replicas = ready
    replica_seconds = warming_seconds = 0.0
    cold_starts = 0
    violations: list[Violation] = []
    open_start: float | None = None
    open_late = 0.0
    steps = math.ceil(actual.duration_s / step_s - _EPS)

    for k in range(steps):
        t = k * step_s
        done = [w for w in warming if w[0] <= t + _EPS]
        warming = [w for w in warming if w[0] > t + _EPS]
        ready += sum(c for _, c in done)
        rate = actual.rate_at(t)
        arrivals = rate * step_s
        capacity_rps = ready * fleet.replica_rps
        wait_s = backlog / capacity_rps
        busy = min(1.0, (rate + backlog / step_s) / capacity_rps)
        n_warming = sum(c for _, c in warming)
        if t >= next_decision - _EPS:
            next_decision = t + strategy.interval_s
            observed = busy * capacity_rps * stream_s + backlog
            forecast = None
            if strategy.mode != MODE_REACTIVE:
                forecast = peak_forecast_rps(model, t, strategy.lead_s, events) * strategy.margin * stream_s
            load = decision_load(strategy.mode, observed, forecast)
            d = scaler.decide(t, load, ready=ready, warming=n_warming)
            if d.delta > 0:
                slots = fleet.max_replicas - (ready + n_warming)
                add = min(d.delta, max(0, slots))
                if add > 0:
                    warming.append((t + fleet.cold_start_s, add))
                    cold_starts += add
            elif d.delta < 0:
                need = -d.delta
                while need > 0 and warming:
                    ready_at, count = warming[-1]
                    take = min(count, need)
                    need -= take
                    if take == count:
                        warming.pop()
                    else:
                        warming[-1] = (ready_at, count - take)
                ready -= max(0, min(need, ready - 1))
                capacity_rps = ready * fleet.replica_rps
        total = backlog + arrivals
        served = min(total, capacity_rps * step_s)
        backlog = total - served
        step_late = arrivals if wait_s > fleet.slo_wait_s + _EPS else 0.0
        arrived += arrivals
        late += step_late
        peak_wait = max(peak_wait, wait_s)
        n_warming = sum(c for _, c in warming)
        paid = ready + n_warming
        peak_replicas = max(peak_replicas, paid)
        replica_seconds += paid * step_s
        warming_seconds += n_warming * step_s
        if step_late > _EPS:
            if open_start is None:
                open_start, open_late = t, 0.0
            open_late += step_late
        elif open_start is not None:
            violations.append(Violation(open_start, t, open_late))
            open_start = None
    if open_start is not None:
        violations.append(Violation(open_start, steps * step_s, open_late))
    return WeekReport(
        name=strategy.name,
        arrived=arrived,
        late=late,
        final_backlog=backlog,
        peak_wait_s=peak_wait,
        peak_replicas=peak_replicas,
        replica_seconds=replica_seconds,
        warming_seconds=warming_seconds,
        cold_starts=cold_starts,
        violations=tuple(violations),
    )


def standard_strategies(
    fleet: FleetConfig,
    *,
    margin: float = 1.0,
    warm_pool: int | None = None,
    interval_s: float = 30.0,
    safety_s: float = 60.0,
) -> tuple[Strategy, ...]:
    """Четыре стратегии урока: реактивная (как «signal» из 6.1), реактивная со статичным warm pool,
    предиктивная и комбинированная. Упреждение прогноза = lead_time_s(холодный старт, интервал, запас).
    Статичный warm pool по умолчанию — warm_pool_size для понедельничного пика (рост 4 rps за 150 с)."""
    lead = lead_time_s(fleet.cold_start_s, interval_s, safety_s)
    if warm_pool is None:
        warm_pool = warm_pool_size(
            SPIKE_PEAK_RPS - 1.6, SPIKE_RAMP_S, fleet.cold_start_s, fleet.replica_rps, 0.7
        )
    return (
        Strategy("reactive", MODE_REACTIVE, interval_s=interval_s),
        Strategy("reactive+warm", MODE_REACTIVE, warm_pool=warm_pool, interval_s=interval_s),
        Strategy("predictive", MODE_PREDICTIVE, lead_s=lead, margin=margin, interval_s=interval_s),
        Strategy("combined", MODE_COMBINED, lead_s=lead, margin=margin, interval_s=interval_s),
    )


def compare_strategies(
    actual: LoadSeries,
    fleet: FleetConfig,
    strategies: Iterable[Strategy],
    *,
    model: SeasonalModel | None = None,
    events: Sequence[KnownEvent] = (),
    stream_s: float = 20.0,
    step_s: float = 30.0,
) -> dict[str, WeekReport]:
    out: dict[str, WeekReport] = {}
    for s in strategies:
        if s.name in out:
            raise ValueError(f"повторяющееся имя стратегии {s.name!r}")
        out[s.name] = simulate_week(
            actual, fleet, s, model=model, events=events, stream_s=stream_s, step_s=step_s
        )
    return out
