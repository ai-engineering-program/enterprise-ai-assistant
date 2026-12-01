from __future__ import annotations

import heapq
import math
import random
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Protocol

from app.scaling.lifecycle import DEFAULT_DRAIN_DEADLINE_S

__all__ = [
    "REPLACE_SPOT",
    "REPLACE_ON_DEMAND",
    "REPLACE_NONE",
    "PriceBook",
    "MixPolicy",
    "AvailabilityLimits",
    "HourAllocation",
    "DayReport",
    "SpotConfig",
    "SpotReport",
    "PaidTime",
    "hourly_to_rate",
    "exponential_notice",
    "profile_from_rps",
    "required_replicas",
    "percentile_reserved",
    "optimal_reserved_percentile",
    "allocate_hour",
    "day_report",
    "best_reserved",
    "spot_breakeven_loss_share",
    "effective_price_rub_h",
    "job_loss_probability",
    "simulate_spot",
    "paid_not_ready_cost_rub",
]

# ---------------------------------------------------------------- константы и данные (готово)

REPLACE_SPOT = "spot"  # замена отозванной реплики — снова spot
REPLACE_ON_DEMAND = "on_demand"  # замена — on-demand (дороже, но не отзывается)
REPLACE_NONE = "none"  # заменить нечем: ёмкость потеряна

_REPLACEMENTS = (REPLACE_SPOT, REPLACE_ON_DEMAND, REPLACE_NONE)


@dataclass(frozen=True)
class PriceBook:
    """Цена одного replica-часа в рублях. Значения по умолчанию — УСЛОВНЫЕ допущения примера, не прайс провайдера."""

    reserved_rub_h: float = 180.0  # платим за каждый час всегда, нужна реплика или нет
    on_demand_rub_h: float = 300.0  # платим только за занятое время, но ёмкость может закончиться
    spot_rub_h: float = 105.0  # скидка 65% к on-demand, но реплику могут отозвать

    def __post_init__(self) -> None:
        for name in ("reserved_rub_h", "on_demand_rub_h", "spot_rub_h"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} должен быть конечным и положительным, получено {value!r}")
        if self.reserved_rub_h > self.on_demand_rub_h or self.spot_rub_h > self.on_demand_rub_h:
            raise ValueError("reserved и spot не могут быть дороже on-demand")


@dataclass(frozen=True)
class MixPolicy:
    """Как раскладывать нагрузку по слоям."""

    reserved: int = 0  # сколько реплик в reserved (оплачиваются все часы)
    interactive_spot_share: float = 0.0  # какая доля интерактивной нагрузки сверх reserved идёт на spot
    batch_on_spot: bool = True  # batch сверх свободного reserved идёт на spot (иначе на on-demand)

    def __post_init__(self) -> None:
        if isinstance(self.reserved, bool) or not isinstance(self.reserved, int) or self.reserved < 0:
            raise ValueError(f"reserved должен быть целым >= 0, получено {self.reserved!r}")
        if not 0.0 <= self.interactive_spot_share <= 1.0:
            raise ValueError(f"interactive_spot_share вне [0, 1]: {self.interactive_spot_share!r}")


@dataclass(frozen=True)
class AvailabilityLimits:
    """Сколько реплик провайдер реально даст в час. None — без ограничения."""

    on_demand_max: int | None = None
    spot_max: int | None = None

    def __post_init__(self) -> None:
        for name in ("on_demand_max", "spot_max"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
                raise ValueError(f"{name} должен быть None или целым >= 0, получено {value!r}")


@dataclass(frozen=True)
class HourAllocation:
    """Раскладка одного часа по слоям (в репликах)."""

    reserved_interactive: int
    reserved_batch: int
    reserved_idle: int  # оплачено, но не занято
    on_demand_interactive: int
    on_demand_batch: int
    spot_interactive: int
    spot_batch: int
    interactive_unmet: int  # интерактивная нагрузка, которой не хватило ёмкости (нарушение SLO)
    batch_unmet: int  # batch, отложенный из-за нехватки ёмкости

    @property
    def on_demand(self) -> int:
        return self.on_demand_interactive + self.on_demand_batch

    @property
    def spot(self) -> int:
        return self.spot_interactive + self.spot_batch


@dataclass(frozen=True)
class DayReport:
    hours: int
    reserved_rub: float
    on_demand_rub: float
    spot_rub: float
    total_rub: float
    paid_replica_hours: float  # reserved (все часы) + on-demand + spot
    idle_reserved_hours: float
    idle_share: float  # idle_reserved_hours / paid_replica_hours
    paid_utilization: float  # доля оплаченных replica-часов, которые заняты работой
    in_slo_share: float  # доля интерактивных replica-часов, которым хватило ёмкости
    requests_in_slo: float
    cost_per_1000_rub: float  # total_rub / requests_in_slo * 1000
    interactive_unmet_hours: float
    batch_unmet_hours: float


@dataclass(frozen=True)
class SpotConfig:
    """Симуляция пакета задач на spot-репликах с отзывами."""

    instances: int  # стартовое число spot-реплик
    notice_s: float = 120.0  # между уведомлением об отзыве и остановкой (условно, у провайдеров по-разному)
    drain_deadline_s: float = DEFAULT_DRAIN_DEADLINE_S
    startup_s: float = 180.0  # холодный старт замены: оплачивается, трафика нет
    replacement: str = REPLACE_SPOT
    avoid_doomed: bool = False  # «оракул»: не брать задачу, которая не успеет до остановки (момент отзыва известен заранее)
    horizon_s: float = 4 * 3600.0  # дедлайн пакета

    def __post_init__(self) -> None:
        if isinstance(self.instances, bool) or not isinstance(self.instances, int) or self.instances < 1:
            raise ValueError(f"instances должен быть целым >= 1, получено {self.instances!r}")
        for name in ("notice_s", "startup_s"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} должен быть конечным и >= 0, получено {value!r}")
        for name in ("drain_deadline_s", "horizon_s"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} должен быть конечным и > 0, получено {value!r}")
        if self.replacement not in _REPLACEMENTS:
            raise ValueError(f"replacement должен быть одним из {_REPLACEMENTS}, получено {self.replacement!r}")

    @property
    def drain_budget_s(self) -> float:
        """Сколько секунд после уведомления реплика реально может дорабатывать задачу."""
        return min(self.notice_s, self.drain_deadline_s)


@dataclass(frozen=True)
class SpotReport:
    total_jobs: int
    completed: int
    unfinished: int
    revocations: int  # сколько уведомлений об отзыве обработано
    lost_attempts: int  # сколько попыток задач оборвано отзывом и возвращено в очередь
    wasted_s: float  # секунд GPU-работы, потраченных на оборванные попытки
    makespan_s: float  # момент последнего завершения; при unfinished > 0 — horizon_s
    spot_hours: float
    on_demand_hours: float
    cost_rub: float
    in_slo_share: float  # completed / total_jobs
    cost_per_1000_jobs_rub: float  # cost_rub / completed * 1000; math.inf, если ничего не завершено


class PaidTime(Protocol):
    """Подходит ReplicaSnapshot из lifecycle.py (урок 5.2): нужно только поле paid_not_ready_s."""

    paid_not_ready_s: float


def hourly_to_rate(prob_per_hour: float) -> float:
    """Готово: вероятность отзыва в течение часа -> интенсивность экспоненциального потока (1/час)."""
    if not 0.0 <= prob_per_hour < 1.0:
        raise ValueError(f"вероятность в час должна лежать в [0, 1), получено {prob_per_hour!r}")
    return -math.log1p(-prob_per_hour)


def exponential_notice(prob_per_hour: float, rng: random.Random) -> Callable[[], float]:
    """Готово: источник «через сколько секунд после старта придёт уведомление об отзыве» для simulate_spot."""
    rate_per_s = hourly_to_rate(prob_per_hour) / 3600.0

    def draw() -> float:
        return rng.expovariate(rate_per_s) if rate_per_s > 0 else math.inf

    return draw


def _check_profile(name: str, values: Sequence[int]) -> tuple[int, ...]:
    """Готово: суточный профиль — непустая последовательность целых >= 0."""
    out = tuple(values)
    if not out:
        raise ValueError(f"{name}: профиль не должен быть пустым")
    for v in out:
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise ValueError(f"{name}: ожидались целые >= 0, получено {v!r}")
    return out


# ---------------------------------------------------------------- часть 1: стоимость флота по слоям


def required_replicas(rps: float, goodput_rps: float, target_utilization: float = 0.7) -> int:
    # TODO: ceil(rps / (goodput_rps * target_utilization)) с защитой от шума float: math.ceil(round(x, 9))
    # TODO: нулевая нагрузка -> 0
    # TODO: ValueError: нечисла/NaN/inf/bool, rps < 0, goodput_rps <= 0, target_utilization вне (0, 1]
    ...


def profile_from_rps(rps_profile: Iterable[float], goodput_rps: float, target_utilization: float = 0.7) -> list[int]:
    """Готово: часовой профиль нагрузки (rps) -> профиль нужных реплик."""
    return [required_replicas(rps, goodput_rps, target_utilization) for rps in rps_profile]


def percentile_reserved(profile: Sequence[int], pct: float) -> int:
    # TODO: профиль проверить через _check_profile; pct вне [0, 100], NaN, bool -> ValueError
    # TODO: nearest-rank: отсортировать копию, k = max(1, ceil(round(pct / 100 * n, 9))), вернуть k-е по возрастанию
    #       (входной список не менять)
    ...


def optimal_reserved_percentile(prices: PriceBook) -> float:
    # TODO: 100 * (1 - reserved / on_demand): reserved окупается там, где реплика нужна чаще,
    #       чем доля reserved / on_demand часов
    ...


def allocate_hour(
    interactive: int,
    batch: int,
    policy: MixPolicy,
    limits: AvailabilityLimits | None = None,
) -> HourAllocation:
    # TODO: interactive и batch — целые >= 0 (не bool), иначе ValueError; limits=None -> без ограничений
    # TODO: reserved сначала занимает интерактив, оставшиеся (свободные) reserved-реплики берут batch
    # TODO: из интерактива сверх reserved на spot идёт floor(остаток * interactive_spot_share) (но не больше spot_max),
    #       всё остальное — на on-demand (но не больше on_demand_max); нехватка spot для интерактива уходит в on-demand
    # TODO: batch сверх reserved: при batch_on_spot — на остаток spot_max после интерактива, остаток откладывается
    #       (в on-demand НЕ переходит); при batch_on_spot=False — на on-demand в пределах остатка on_demand_max
    # TODO: reserved_idle = reserved - reserved_interactive - reserved_batch;
    #       interactive_unmet и batch_unmet — то, что никуда не поместилось
    ...


def day_report(
    interactive: Sequence[int],
    batch: Sequence[int],
    policy: MixPolicy,
    prices: PriceBook,
    limits: AvailabilityLimits | None = None,
    *,
    requests_per_replica_hour: float = 1000.0,
    spot_loss_share: float = 0.0,
) -> DayReport:
    # TODO: профили через _check_profile, разной длины -> ValueError; requests_per_replica_hour <= 0 или нечисло -> ValueError;
    #       spot_loss_share вне [0, 1) -> ValueError
    # TODO: по каждому часу allocate_hour; reserved оплачивается ВСЕ часы: reserved * hours * reserved_rub_h;
    #       on-demand и spot — только занятые replica-часы
    # TODO: полезная работа spot-часов = spot * (1 - spot_loss_share) (платим за все часы, а считаем часть)
    # TODO: in_slo_share = обслуженный интерактив / интерактивный спрос (нет спроса -> 1.0)
    # TODO: requests_in_slo = (обслуженный интерактив + обслуженный batch) * requests_per_replica_hour
    # TODO: cost_per_1000_rub = total / requests_in_slo * 1000 (нет запросов -> math.inf)
    # TODO: idle_share и paid_utilization считать от paid_replica_hours (0 оплаченных часов -> 0.0 для обоих)
    ...


def best_reserved(
    interactive: Sequence[int],
    batch: Sequence[int],
    prices: PriceBook,
    *,
    policy: MixPolicy | None = None,
    limits: AvailabilityLimits | None = None,
    min_in_slo_share: float = 1.0,
    requests_per_replica_hour: float = 1000.0,
    spot_loss_share: float = 0.0,
) -> int:
    # TODO: min_in_slo_share вне [0, 1] или профили разной длины -> ValueError
    # TODO: перебрать reserved от 0 до max(interactive[h] + batch[h]); остальные поля политики взять из policy
    #       (по умолчанию MixPolicy()), подставляя reserved через dataclasses.replace
    # TODO: для каждого кандидата day_report; пропустить тех, у кого in_slo_share < min_in_slo_share (допуск 1e-9)
    # TODO: вернуть reserved с наименьшей total_rub; при равенстве (допуск 1e-9) — меньший
    ...


def spot_breakeven_loss_share(prices: PriceBook) -> float:
    # TODO: 1 - spot / on_demand: при такой доле потерянных часов цена полезного spot-часа равна on-demand
    ...


def effective_price_rub_h(price_rub_h: float, loss_share: float) -> float:
    # TODO: price / (1 - loss_share); price < 0 или не конечна, loss_share вне [0, 1) -> ValueError
    ...


def paid_not_ready_cost_rub(snapshots: Iterable[PaidTime], rub_per_hour: float) -> float:
    # TODO: сумма snapshot.paid_not_ready_s по всем репликам, в часы, умножить на цену часа
    # TODO: rub_per_hour < 0 или не конечна, отрицательный paid_not_ready_s -> ValueError; пустой набор -> 0.0
    ...


# ---------------------------------------------------------------- часть 2: отзывы spot и перенос задач


def job_loss_probability(prob_per_hour: float, job_s: float, drain_s: float) -> float:
    # TODO: rate = hourly_to_rate(prob_per_hour); job_s <= 0, не конечное job_s, отрицательное или не конечное drain_s -> ValueError
    # TODO: задача теряется, если уведомление пришло раньше, чем за drain_s до её конца:
    #       job_s <= drain_s -> 0.0, иначе 1 - exp(-rate * (job_s - drain_s) / 3600)
    ...


# События симуляции. Ключ кучи — (время, порядковый номер постановки, вид, номер реплики):
# при равных моментах события обрабатываются в порядке постановки.
_DONE, _LOST, _NOTICE, _FREE = "done", "lost", "notice", "free"


def simulate_spot(
    jobs: Sequence[float],
    cfg: SpotConfig,
    prices: PriceBook,
    *,
    notice_in_s: Callable[[], float],
) -> SpotReport:
    # TODO: jobs пуст, длительность не конечна или <= 0 -> ValueError; вход не менять. Очередь — номера задач по порядку
    #
    # Реплики. Создаются cfg.instances spot-реплик в момент 0 без холодного старта (готовы сразу). Для spot-реплики
    # при создании ровно один раз вызвать notice_in_s(): уведомление придёт в момент start + это значение
    # (inf — никогда). У on-demand-реплик отзыва нет, notice_in_s для них НЕ вызывается.
    # Оплата реплики — с момента заказа (start) до момента, когда она ушла (gone) или симуляция закончилась.
    #
    # События (heapq, ключ (время, seq, ...)). При создании реплики: если уведомление конечно — поставить NOTICE,
    # затем FREE в момент start + startup_s (для стартовых реплик startup 0).
    #   FREE: реплика была в starting -> idle -> попытаться взять задачу.
    #   Взять задачу: первая в очереди (по порядку), которая подходит. Задача на spot-реплике «обречена», если
    #   t + длительность > notice_t + drain_budget (cfg.drain_budget_s); при cfg.avoid_doomed такие пропускаются
    #   (если подходящей нет — реплика остаётся idle). Обречённая задача -> событие LOST в notice_t + drain_budget,
    #   иначе DONE в t + длительность (равенство — успела).
    #   NOTICE: уже ушла -> игнорировать. Иначе revocations += 1; starting/idle -> реплика уходит в этот момент;
    #   busy -> draining (дорабатывает). Если cfg.replacement != REPLACE_NONE — заказать замену этого вида
    #   в момент уведомления, со стартом cfg.startup_s (spot-замена тоже получает свой notice_in_s()).
    #   DONE: completed += 1; все задачи готовы -> конец симуляции. draining -> реплика уходит; иначе берёт следующую.
    #   LOST: lost_attempts += 1; wasted_s += t - момент начала попытки; задача возвращается в ГОЛОВУ очереди;
    #   реплика уходит; затем все idle-реплики (по возрастанию номера) пытаются взять задачу.
    # События позже cfg.horizon_s не обрабатываются (в момент горизонта — обрабатываются).
    #
    # Итог. Конец оплаты не ушедших реплик: момент последнего завершения, если все задачи готовы, иначе horizon_s.
    # makespan_s — тот же момент. Деньги: spot_hours * spot_rub_h + on_demand_hours * on_demand_rub_h.
    # cost_per_1000_jobs_rub = cost / completed * 1000 (completed == 0 -> math.inf); in_slo_share = completed / total.
    ...


# Подсказка: сначала часть 1 (через unit-тесты TestAllocateHour, TestDayReport), потом simulate_spot.
_ = (heapq, replace)  # используются в вашей реализации
