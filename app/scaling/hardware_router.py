from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from app.scaling.signals import (
    STATE_CONTEXT_SATURATION,
    STATE_REQUEST_SATURATION,
    STATE_UNKNOWN,
    PoolReport,
)

__all__ = [
    "KIND_GPU",
    "KIND_CPU",
    "KIND_CLOUD",
    "AVAIL_OK",
    "AVAIL_UNKNOWN",
    "AVAIL_SATURATED",
    "REASON_PREFERRED",
    "REASON_SPILLOVER",
    "REASON_BLIND",
    "REASON_LEAST_SATURATED",
    "REASON_NO_POOL",
    "ModelProfile",
    "PoolSpec",
    "SloClass",
    "DEFAULT_SLO_CLASSES",
    "RoutingPolicy",
    "DEFAULT_POLICY",
    "RouteRequest",
    "RouteDecision",
    "TrafficClass",
    "Placement",
    "FleetEvaluation",
    "service_time_s",
    "request_cost_rub",
    "is_eligible",
    "rank_pools",
    "pool_availability",
    "route",
    "max_utilization",
    "evaluate_traffic",
    "compare_configurations",
    "cheapest_meeting_slo",
]

# Тип пула. Облачный провайдер — тоже пул: у него нет своих сигналов загрузки, зато есть цена за токены.
KIND_GPU = "gpu"
KIND_CPU = "cpu"
KIND_CLOUD = "cloud"
_KINDS = (KIND_GPU, KIND_CPU, KIND_CLOUD)

# Доступность пула для конкретного запроса (по сигналам из signals.py).
AVAIL_OK = "ok"
AVAIL_UNKNOWN = "unknown"          # «слепой» пул: свежих сигналов нет
AVAIL_SATURATED = "saturated"

# Причина решения роутера.
REASON_PREFERRED = "preferred"                  # выбран самый выгодный допустимый пул
REASON_SPILLOVER = "spillover"                  # самый выгодный занят, запрос перелит в следующий
REASON_BLIND = "blind"                          # здоровых пулов нет, выбран пул без сигналов
REASON_LEAST_SATURATED = "least_saturated"      # все пулы насыщены, выбран наименее загруженный
REASON_NO_POOL = "no_eligible_pool"             # ни один пул не подходит запросу

_EPS = 1e-9


# ---------------------------------------------------------------- готовые типы


@dataclass(frozen=True)
class ModelProfile:
    """Как одна модель ведёт себя на одной реплике пула.

    rps_per_replica — устойчивая пропускная способность реплики для типичных запросов этой модели;
    base_latency_s — время до результата для пустого входа; prefill_s_per_1k_tokens — добавка на каждые
    1000 токенов входа. Для embeddings и классификаторов это время полного ответа, для генерации — TTFT."""

    rps_per_replica: float
    base_latency_s: float
    prefill_s_per_1k_tokens: float = 0.0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.rps_per_replica) and self.rps_per_replica > 0):
            raise ValueError("rps_per_replica должно быть положительным")
        for name in ("base_latency_s", "prefill_s_per_1k_tokens"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value >= 0):
                raise ValueError(f"{name} должно быть конечным и неотрицательным")


@dataclass(frozen=True)
class PoolSpec:
    """Пул железа: GPU-нодa, CPU-ноды или облачный провайдер.

    replicas для облака — условные «единицы квоты»: обычно 1 реплика с rps_per_replica = лимит провайдера.
    Свои пулы платят rub_per_hour_per_replica всегда, независимо от трафика; облако — rub_per_1k_tokens
    только за реально отправленные токены (вход + выход)."""

    name: str
    kind: str
    replicas: int
    profiles: Mapping[str, ModelProfile]
    max_input_tokens: int
    rub_per_hour_per_replica: float = 0.0
    rub_per_1k_tokens: float = 0.0

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("пустое имя пула")
        if self.kind not in _KINDS:
            raise ValueError(f"неизвестный тип пула {self.kind!r}")
        if isinstance(self.replicas, bool) or not isinstance(self.replicas, int) or self.replicas < 1:
            raise ValueError("replicas должно быть целым >= 1")
        if not self.profiles:
            raise ValueError("у пула нет ни одной модели")
        if self.max_input_tokens < 1:
            raise ValueError("max_input_tokens должно быть >= 1")
        for name in ("rub_per_hour_per_replica", "rub_per_1k_tokens"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value >= 0):
                raise ValueError(f"{name} должно быть конечным и неотрицательным")

    def serves(self, model: str) -> bool:
        return model in self.profiles


@dataclass(frozen=True)
class SloClass:
    """Класс SLO: предельное время до результата и право уходить в облако."""

    name: str
    latency_s: float
    allow_cloud: bool = True

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("пустое имя класса SLO")
        if not (math.isfinite(self.latency_s) and self.latency_s > 0):
            raise ValueError("latency_s должно быть положительным")


DEFAULT_SLO_CLASSES: Mapping[str, SloClass] = {
    c.name: c
    for c in (
        SloClass("interactive", 1.0),
        SloClass("standard", 3.0),
        SloClass("batch", 60.0, allow_cloud=False),
    )
}


@dataclass(frozen=True)
class RoutingPolicy:
    max_utilization: float = 0.8      # выше этой загрузки пул в расчётах не заполняем
    heavy_input_tokens: int = 2000    # вход не короче — «тяжёлый» контекст (для context_saturation)

    def __post_init__(self) -> None:
        if not 0 < self.max_utilization <= 1:
            raise ValueError("max_utilization должно быть в (0, 1]")
        if self.heavy_input_tokens < 1:
            raise ValueError("heavy_input_tokens должно быть >= 1")


DEFAULT_POLICY = RoutingPolicy()


@dataclass(frozen=True)
class RouteRequest:
    model: str
    input_tokens: int
    output_tokens: int = 0
    slo_class: str = "interactive"

    def __post_init__(self) -> None:
        if not self.model:
            raise ValueError("пустая модель")
        if self.input_tokens < 0 or self.output_tokens < 0:
            raise ValueError("число токенов не может быть отрицательным")


@dataclass(frozen=True)
class RouteDecision:
    pool: str | None                                   # None — подходящего пула нет
    reason: str                                        # REASON_*
    preferred: str | None = None                       # самый выгодный допустимый пул (без учёта загрузки)
    candidates: tuple[str, ...] = ()                   # допустимые пулы в порядке предпочтения
    availability: Mapping[str, str] = field(default_factory=dict)   # имя пула -> AVAIL_*
    est_latency_s: float | None = None                 # время до результата в выбранном пуле без очереди
    est_cost_rub: float | None = None

    @property
    def spilled(self) -> bool:
        return self.pool is not None and self.pool != self.preferred


@dataclass(frozen=True)
class TrafficClass:
    """Класс трафика для оценки конфигурации: сколько запросов в секунду и какого вида."""

    name: str
    rps: float
    request: RouteRequest

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("пустое имя класса трафика")
        if not (math.isfinite(self.rps) and self.rps >= 0):
            raise ValueError("rps должно быть конечным и неотрицательным")


@dataclass(frozen=True)
class Placement:
    traffic: str
    pool: str
    rps: float


@dataclass(frozen=True)
class FleetEvaluation:
    placements: tuple[Placement, ...]
    unserved_rps: Mapping[str, float]                  # класс трафика -> rps, которому не нашлось места
    pool_utilization: Mapping[str, float]              # пул -> занятая доля реплик (0..1)
    slo_share: float                                   # доля rps, размещённых с соблюдением SLO
    slo_share_by_class: Mapping[str, float]
    spill_share: float                                 # доля rps, ушедшая не в самый выгодный пул
    fixed_cost_rub: float                              # реплики, которые платим всегда
    variable_cost_rub: float                           # токены облака
    cost_rub: float
    served_requests: float                             # за период
    cost_per_1000_rub: float | None                    # None, если никого не обслужили


# ---------------------------------------------------------------- задание 1: выбор пула для запроса


def _profile(pool: PoolSpec, request: RouteRequest) -> ModelProfile:
    if request.model not in pool.profiles:
        raise ValueError(f"пул {pool.name!r} не обслуживает модель {request.model!r}")
    return pool.profiles[request.model]


def service_time_s(pool: PoolSpec, request: RouteRequest) -> float:
    # TODO: профиль модели в пуле через готовый _profile(pool, request) (нет модели -> ValueError)
    # TODO: base_latency_s + prefill_s_per_1k_tokens * input_tokens / 1000
    ...


def request_cost_rub(pool: PoolSpec, request: RouteRequest) -> float:
    # TODO: профиль модели в пуле через готовый _profile(pool, request) (нет модели -> ValueError)
    # TODO: облако (KIND_CLOUD): (input_tokens + output_tokens) / 1000 * rub_per_1k_tokens
    # TODO: свой пул: rub_per_hour_per_replica / 3600 / rps_per_replica (цена запроса при полной загрузке реплики;
    #       от длины запроса не зависит)
    ...


def is_eligible(pool: PoolSpec, request: RouteRequest, slo: SloClass) -> bool:
    # TODO: пул обслуживает модель; input_tokens <= max_input_tokens (граница включительно)
    # TODO: облачный пул недоступен классам SLO с allow_cloud=False
    # TODO: service_time_s(pool, request) <= slo.latency_s (граница включительно)
    ...


def _slo_of(request: RouteRequest, slo_classes: Mapping[str, SloClass]) -> SloClass:
    if request.slo_class not in slo_classes:
        raise ValueError(f"неизвестный класс SLO {request.slo_class!r}")
    return slo_classes[request.slo_class]


def rank_pools(pools: Sequence[PoolSpec], request: RouteRequest, slo: SloClass) -> list[PoolSpec]:
    # TODO: оставить допустимые пулы (is_eligible), отсортировать по ключу:
    #       (облако ли, request_cost_rub, name) — свои пулы раньше облака, внутри группы дешёвый раньше дорогого
    ...


def pool_availability(
    pool: PoolSpec,
    report: PoolReport | None,
    request: RouteRequest,
    policy: RoutingPolicy = DEFAULT_POLICY,
) -> str:
    # TODO: report is None: облачный пул -> AVAIL_OK, свой -> AVAIL_UNKNOWN
    # TODO: STATE_UNKNOWN -> AVAIL_UNKNOWN; STATE_REQUEST_SATURATION -> AVAIL_SATURATED
    # TODO: STATE_CONTEXT_SATURATION -> AVAIL_SATURATED только для запросов с input_tokens >= policy.heavy_input_tokens,
    #       короткие запросы остаются в пуле (AVAIL_OK)
    # TODO: остальные состояния (normal, replica_degraded) -> AVAIL_OK
    ...


def route(
    request: RouteRequest,
    pools: Sequence[PoolSpec],
    reports: Mapping[str, PoolReport],
    *,
    policy: RoutingPolicy = DEFAULT_POLICY,
    slo_classes: Mapping[str, SloClass] = DEFAULT_SLO_CLASSES,
) -> RouteDecision:
    # TODO: slo = _slo_of(request, slo_classes); ranked = rank_pools(...); пусто -> RouteDecision(None, REASON_NO_POOL)
    # TODO: availability по каждому допустимому пулу: pool_availability(p, reports.get(p.name), request, policy)
    # TODO: 1) первый пул с AVAIL_OK: REASON_PREFERRED, если это самый выгодный (ranked[0]), иначе REASON_SPILLOVER
    #       2) иначе первый пул с AVAIL_UNKNOWN -> REASON_BLIND
    #       3) иначе (все насыщены) пул с минимальным reports[name].index.value -> REASON_LEAST_SATURATED
    #          (при равенстве — более выгодный по рангу)
    # TODO: вернуть RouteDecision(pool, reason, preferred=ranked[0].name, candidates=имена по рангу,
    #       availability=словарь, est_latency_s=service_time_s(...), est_cost_rub=request_cost_rub(...)) для выбранного пула
    ...


# ---------------------------------------------------------------- задание 2: оценка конфигурации пулов


def max_utilization(
    pool: PoolSpec,
    request: RouteRequest,
    slo: SloClass,
    policy: RoutingPolicy = DEFAULT_POLICY,
) -> float:
    # TODO: запас по SLO: 1 - service_time_s / slo.latency_s; результат = min(policy.max_utilization, запас), не меньше 0
    ...


def evaluate_traffic(
    pools: Sequence[PoolSpec],
    traffic: Sequence[TrafficClass],
    *,
    policy: RoutingPolicy = DEFAULT_POLICY,
    slo_classes: Mapping[str, SloClass] = DEFAULT_SLO_CLASSES,
    hours: float = 1.0,
    priority: bool = True,
) -> FleetEvaluation:
    # TODO: hours <= 0, повтор имён классов трафика или имён пулов -> ValueError; неизвестный класс SLO -> ValueError (_slo_of)
    # TODO: ranked = rank_pools(...) для каждого класса; ёмкость пула считаем в репликах: поток r модели с q занимает r / q реплик
    # TODO: priority=True: классы по возрастанию slo.latency_s (равные — в порядке входа). Класс обходит пулы по рангу:
    #       свободно реплик = max(0, replicas * max_utilization(...) - занято); take = min(остаток rps, свободно * q)
    # TODO: priority=False (общая очередь без приоритетов): проходим уровни ранга 0, 1, 2...; на каждом уровне для пула собираем
    #       классы с остатком, чей пул на этом уровне — он. Спрос = сумма остаток / q; предел загрузки пула = минимум
    #       max_utilization среди этих классов (очередь общая, страдают все); свободно = max(0, replicas * предел - занято);
    #       доля = 1, если спрос <= свободно, иначе свободно / спрос; каждый класс берёт остаток * доля. Остаток идёт на следующий уровень
    # TODO: Placement записывать, только если take > 1e-9; остаток -> unserved_rps для КАЖДОГО класса (шум < 1e-9 -> 0.0)
    # TODO: spill_share = доля общего rps, размещённая не в самый выгодный пул (ранг > 0)
    # TODO: variable_cost = облачные placements: rps * 3600 * hours * request_cost_rub; fixed_cost = сумма
    #       replicas * rub_per_hour_per_replica * hours по ВСЕМ пулам (свои реплики платим, даже если простаивают)
    # TODO: slo_share = размещённый rps / общий (общий 0 -> 1.0); то же по классам (rps класса 0 -> 1.0);
    #       served_requests = размещённый rps * 3600 * hours; pool_utilization = занято / replicas;
    #       cost_per_1000_rub = cost / served * 1000 или None
    ...


def compare_configurations(
    configs: Mapping[str, Sequence[PoolSpec]],
    traffic: Sequence[TrafficClass],
    *,
    policy: RoutingPolicy = DEFAULT_POLICY,
    slo_classes: Mapping[str, SloClass] = DEFAULT_SLO_CLASSES,
    hours: float = 1.0,
    priority: bool = True,
) -> dict[str, FleetEvaluation]:
    """Готовая обёртка: оценивает каждую конфигурацию на одном и том же трафике."""
    return {
        name: evaluate_traffic(pools, traffic, policy=policy, slo_classes=slo_classes, hours=hours, priority=priority)
        for name, pools in configs.items()
    }


def cheapest_meeting_slo(evaluations: Mapping[str, FleetEvaluation], min_slo_share: float = 0.99) -> str | None:
    # TODO: min_slo_share вне [0, 1] -> ValueError
    # TODO: среди конфигураций со slo_share >= min_slo_share (с допуском 1e-9) вернуть имя с минимальным cost_rub; нет таких -> None
    ...

