from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from app.scaling.capacity_plan import apply_redundancy

__all__ = [
    "DEFAULT_DEGRADED_COST",
    "PlacementError",
    "Zone",
    "Pool",
    "TenantTraffic",
    "PoolPlacement",
    "PlacementPlan",
    "TenantOutcome",
    "PoolOutcome",
    "FailureReport",
    "base_replicas",
    "eligible_zones",
    "plan_placement",
    "zone_capacity_rps",
    "loss_margins",
    "survives_any_zone_loss",
    "degrade_split",
    "tenant_zones",
    "simulate_zone_failure",
    "survival_matrix",
    "worst_failure",
]

DEFAULT_DEGRADED_COST = 0.25   # допущение: деградированный ответ занимает 25% ёмкости полного
_EPS = 1e-9


class PlacementError(ValueError):
    """Некорректная конфигурация зон, пулов или тенантов."""


# --------------------------------------------------------------------------
# Входные данные (готово)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Zone:
    """Зона доступности: регион, квота GPU по типам и то, что в ней реально лежит (индекс, кэш весов)."""

    name: str
    region: str
    gpu_quota: Mapping[str, int] = field(default_factory=dict)
    assets: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if not self.name or not self.region:
            raise PlacementError("у зоны должны быть имя и регион")
        if any(q < 0 for q in self.gpu_quota.values()):
            raise PlacementError("квота GPU не может быть отрицательной")


@dataclass(frozen=True)
class Pool:
    """Пул реплик одного класса нагрузки: какой GPU нужен, какой пик и сколько тянет одна реплика."""

    name: str
    gpu_type: str
    peak_rps: float
    replica_goodput_rps: float          # goodput реплики на боевом профиле (replica_capacity из урока 1.2)
    gpus_per_replica: int = 1
    requires: frozenset[str] = frozenset()   # что должно лежать в зоне: «weights:...», «vector_index»
    target_utilization: float = 0.7
    spare_replicas: int = 1

    def __post_init__(self) -> None:
        if self.peak_rps < 0 or not math.isfinite(self.peak_rps):
            raise PlacementError("peak_rps должен быть неотрицательным числом")
        if not (self.replica_goodput_rps > 0 and math.isfinite(self.replica_goodput_rps)):
            raise PlacementError("replica_goodput_rps должен быть положительным")
        if self.gpus_per_replica < 1 or self.spare_replicas < 0:
            raise PlacementError("некорректный размер реплики или запас")
        if not 0 < self.target_utilization <= 1:
            raise PlacementError("target_utilization должна быть в (0, 1]")


@dataclass(frozen=True)
class TenantTraffic:
    """Доля трафика тенанта и регионы, за пределы которых его данные выходить не должны."""

    name: str
    share: float
    residency: frozenset[str] = frozenset()   # пусто = без ограничений

    def __post_init__(self) -> None:
        if not 0 <= self.share <= 1:
            raise PlacementError("share должна быть в [0, 1]")


# --------------------------------------------------------------------------
# Результаты (готово)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class PoolPlacement:
    pool: str
    base: int                      # реплик под пик без резерва
    wanted: int                    # с резервом на потерю зоны
    replicas: Mapping[str, int]    # зона -> число реплик (только > 0)

    @property
    def total(self) -> int:
        return sum(self.replicas.values())

    @property
    def shortfall(self) -> int:
        return max(0, self.wanted - self.total)


@dataclass(frozen=True)
class PlacementPlan:
    placements: Mapping[str, PoolPlacement]
    free_gpus: Mapping[tuple[str, str], int]    # (зона, тип GPU) -> сколько осталось в квоте

    @property
    def complete(self) -> bool:
        return all(p.shortfall == 0 for p in self.placements.values())

    def shortfalls(self) -> dict[str, int]:
        return {n: p.shortfall for n, p in self.placements.items() if p.shortfall > 0}


@dataclass(frozen=True)
class TenantOutcome:
    tenant: str
    demand_rps: float
    full_rps: float
    degraded_rps: float
    dropped_rps: float
    violation_rps: float     # обслужено вне разрешённых регионов


@dataclass(frozen=True)
class PoolOutcome:
    pool: str
    demand_rps: float
    full_rps: float
    degraded_rps: float
    dropped_rps: float
    violation_rps: float
    tenants: tuple[TenantOutcome, ...]


@dataclass(frozen=True)
class FailureReport:
    failed_zone: str | None
    pools: tuple[PoolOutcome, ...]

    def _sum(self, attr: str) -> float:
        return sum(getattr(p, attr) for p in self.pools)

    @property
    def demand_rps(self) -> float:
        return self._sum("demand_rps")

    @property
    def full_rps(self) -> float:
        return self._sum("full_rps")

    @property
    def degraded_rps(self) -> float:
        return self._sum("degraded_rps")

    @property
    def dropped_rps(self) -> float:
        return self._sum("dropped_rps")

    @property
    def violation_rps(self) -> float:
        return self._sum("violation_rps")

    @property
    def served_share(self) -> float:
        d = self.demand_rps
        return (self.full_rps + self.degraded_rps) / d if d > 0 else 1.0

    @property
    def degraded_share(self) -> float:
        d = self.demand_rps
        return self.degraded_rps / d if d > 0 else 0.0

    @property
    def dropped_share(self) -> float:
        d = self.demand_rps
        return self.dropped_rps / d if d > 0 else 0.0


# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
# Задание 1: план размещения
# --------------------------------------------------------------------------


def base_replicas(pool: Pool) -> int:
    # TODO: ceil(peak_rps / (replica_goodput_rps * target_utilization)); peak_rps == 0 -> 0.
    #       Вычтите _EPS из дроби перед ceil: 2.1 / 0.7 в float даёт 3.0000000000000004, а реплик нужно 3.
    ...


def eligible_zones(pool: Pool, zones: Sequence[Zone]) -> list[Zone]:
    # TODO: зоны (в порядке входа), где gpu_quota[pool.gpu_type] >= gpus_per_replica
    #       и pool.requires является подмножеством zone.assets. Нет ключа в квоте = 0.
    ...


def plan_placement(pools: Sequence[Pool], zones: Sequence[Zone]) -> PlacementPlan:
    # TODO: PlacementError при повторяющихся именах зон или пулов.
    #       free = остаток квоты {(зона, тип GPU): число}; пулы обрабатываются по порядку и делят квоту.
    #       Для каждого пула: elig = eligible_zones; base = base_replicas(pool);
    #       wanted = apply_redundancy(base, pool.spare_replicas, max(1, len(elig)));
    #       размещать wanted реплик по одной: среди зон из elig, где free >= gpus_per_replica,
    #       выбрать зону с минимумом (реплик этого пула в зоне, -free, индекс зоны во входном списке);
    #       если подходящих зон нет - остановиться (остаток станет shortfall).
    #       Результат: PoolPlacement(pool.name, base, wanted, {зона: n > 0}) и PlacementPlan(placements, free).
    ...


def zone_capacity_rps(pool: Pool, placement: PoolPlacement, zone: str) -> float:
    # TODO: реплик в зоне * replica_goodput_rps * target_utilization (нет зоны -> 0.0)
    ...


def loss_margins(pool: Pool, placement: PoolPlacement) -> dict[str, float]:
    # TODO: для каждой зоны из placement.replicas: ёмкость остальных зон / peak_rps - 1.
    #       Запас 0.0 = ёмкости хватает ровно; отрицательный = не хватает. При peak_rps == 0 запас math.inf.
    ...


def survives_any_zone_loss(pool: Pool, placement: PoolPlacement) -> bool:
    # TODO: peak_rps == 0 -> True; пустое размещение при нагрузке -> False;
    #       иначе все запасы из loss_margins >= -_EPS.
    ...


# --------------------------------------------------------------------------
# Задание 2: симуляция отказа зоны
# --------------------------------------------------------------------------


def degrade_split(demand: float, available: float, degraded_cost: float = DEFAULT_DEGRADED_COST
                  ) -> tuple[float, float, float]:
    # TODO: вернуть (full, degraded, dropped) в rps. ValueError: demand/available < 0, degraded_cost вне (0, 1).
    #       Хватает ёмкости (available + _EPS >= demand): (demand, 0, 0).
    #       Иначе часть ответов деградируем: full + degraded_cost * degraded == available, full + degraded == demand,
    #       degraded = (demand - available) / (1 - degraded_cost).
    #       Если и все деградированные не помещаются (available < degraded_cost * demand):
    #       full = 0, degraded = available / degraded_cost, dropped = demand - degraded.
    ...


def tenant_zones(tenant: TenantTraffic, zones: Sequence[Zone], enforce_residency: bool = True
                 ) -> tuple[list[Zone], list[Zone]]:
    # TODO: вернуть (allowed, others). residency пуст -> (все зоны, []).
    #       Иначе allowed = зоны с region из residency; others = остальные зоны, если enforce_residency=False, иначе [].
    ...


def simulate_zone_failure(
    plan: PlacementPlan,
    pools: Sequence[Pool],
    zones: Sequence[Zone],
    tenants: Sequence[TenantTraffic],
    failed_zone: str | None = None,
    *,
    enforce_residency: bool = True,
    degraded_cost: float = DEFAULT_DEGRADED_COST,
) -> FailureReport:
    # TODO: ValueError: неизвестная failed_zone, пула нет в plan.placements; PlacementError: доли тенантов не дают 1 (допуск 1e-6).
    #       alive = зоны без failed_zone. Каждый пул считается независимо:
    #       remaining[зона] = zone_capacity_rps(...) для живых зон;
    #       тенанты по порядку (число allowed-зон среди живых, имя) - сначала самые ограниченные;
    #       demand = pool.peak_rps * tenant.share; avail = сумма remaining по allowed + others;
    #       (full, degraded, dropped) = degrade_split(demand, avail, degraded_cost);
    #       списать consumed = full + degraded * degraded_cost ёмкости: сначала из allowed, потом из others,
    #       внутри группы - зоны по убыванию remaining, затем по имени;
    #       violation_rps = обслуженный объём (full + degraded) в пропорции ёмкости, списанной из others.
    #       TenantOutcome-строки отсортировать по имени тенанта; PoolOutcome суммирует строки; пулы - в порядке входа.
    ...


def survival_matrix(plan: PlacementPlan, pools: Sequence[Pool], zones: Sequence[Zone],
                    tenants: Sequence[TenantTraffic], **kwargs) -> dict[str, FailureReport]:
    # TODO: {имя зоны: simulate_zone_failure(..., failed_zone=имя, **kwargs)} в порядке zones
    ...


def worst_failure(matrix: Mapping[str, FailureReport]) -> FailureReport:
    # TODO: ValueError на пустой матрице. Худший отказ: наибольший dropped_share, затем наибольший degraded_share,
    #       затем меньшее имя зоны. Сравнивайте доли, округлённые до 9 знаков.
    ...
