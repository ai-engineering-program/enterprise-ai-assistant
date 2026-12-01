from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Optional

import numpy as np

from app.observability.tracing import Trace
from app.scaling.critical_path import span_stage


__all__ = [
    "ATTR_WAIT_S",
    "LIMITED_SLOTS",
    "LIMITED_RATE",
    "LIMITED_NONE",
    "EPS",
    "StageCapacity",
    "StageProfile",
    "TraceProfile",
    "StageLimit",
    "StageLoad",
    "CapacityReport",
    "ScalingForecast",
    "RoadmapStep",
    "Roadmap",
    "profile_stages",
    "rank_by_wait",
    "stage_limit_rps",
    "erlang_c",
    "expected_wait_s",
    "amdahl_speedup",
    "amdahl_ceiling",
    "analyze_capacity",
    "scale_stage",
    "forecast_scaling",
    "scaling_roadmap",
]

# Атрибут span-а: сколько секунд span провёл в ожидании ресурса (пул, семафор, очередь) до начала работы.
ATTR_WAIT_S = "app.wait_s"

LIMITED_SLOTS = "slots"        # предел задаёт число слотов: слоты / спрос на запрос
LIMITED_RATE = "rate_limit"    # предел задаёт внешний лимит запросов в секунду
LIMITED_NONE = "none"          # предела нет: спрос нулевой и лимита нет

EPS = 1e-9


@dataclass(frozen=True)
class StageCapacity:
    """Ёмкость этапа: сколько запросов он обслуживает одновременно и есть ли внешний лимит частоты."""

    stage: str
    slots: int                                # соединения пула, семафор, число одновременных запросов флота
    rate_limit_rps: Optional[float] = None    # лимит провайдера/инструмента в вызовах в секунду (None — нет)

    def __post_init__(self) -> None:
        if not self.stage:
            raise ValueError("stage must be non-empty")
        if isinstance(self.slots, bool) or not isinstance(self.slots, int) or self.slots < 1:
            raise ValueError(f"slots must be an int >= 1, got {self.slots!r}")
        if self.rate_limit_rps is not None and not (self.rate_limit_rps > 0):
            raise ValueError(f"rate_limit_rps must be > 0, got {self.rate_limit_rps!r}")


@dataclass(frozen=True)
class StageProfile:
    """Что трейсы говорят об одном этапе. Все времена — секунды, усреднены по визитам."""

    stage: str
    traces_with: int            # в скольких трейсах этап встретился
    visits_per_request: float   # визитов на запрос (по ВСЕМ завершённым трейсам, включая те, где этапа нет)
    service_s: float            # среднее время работы за визит (без ожидания)
    wait_s: float               # среднее ожидание ресурса за визит
    wait_p95_s: float           # p95 ожидания по визитам

    @property
    def demand_s(self) -> float:
        """Спрос: слот-секунды этапа на один запрос."""
        return self.visits_per_request * self.service_s

    @property
    def wait_per_request_s(self) -> float:
        return self.visits_per_request * self.wait_s

    @property
    def wait_share(self) -> float:
        """Доля ожидания во времени визита (ожидание + работа)."""
        total = self.wait_s + self.service_s
        return self.wait_s / total if total > 0 else 0.0


@dataclass(frozen=True)
class TraceProfile:
    n_traces: int
    skipped: int
    stages: tuple[StageProfile, ...]    # по имени этапа

    def stage(self, name: str) -> Optional[StageProfile]:
        for item in self.stages:
            if item.stage == name:
                return item
        return None


@dataclass(frozen=True)
class StageLimit:
    rps: float          # максимум запросов в секунду, которые этап пропустит (inf — без предела)
    limited_by: str     # LIMITED_SLOTS / LIMITED_RATE / LIMITED_NONE


@dataclass(frozen=True)
class StageLoad:
    stage: str
    slots: int
    demand_s: float
    visits_per_request: float
    limit_rps: float
    limited_by: str
    utilization: float      # rps / limit_rps (0, если предела нет)
    in_use: float           # закон Литтла: слотов занято в среднем = rps * demand_s
    wait_s: float           # ожидание за визит по модели M/M/c (inf при перегрузке)


@dataclass(frozen=True)
class CapacityReport:
    rps: float
    stages: tuple[StageLoad, ...]   # от самого узкого к самому широкому
    unbounded: tuple[str, ...]      # этапы трейсов без записи в конфигурации ёмкости

    @property
    def max_rps(self) -> float:
        return self.stages[0].limit_rps if self.stages else math.inf

    @property
    def bottleneck(self) -> Optional[str]:
        if self.stages and math.isfinite(self.stages[0].limit_rps):
            return self.stages[0].stage
        return None

    @property
    def saturated(self) -> bool:
        return any(item.utilization >= 1.0 - EPS for item in self.stages)

    def load(self, stage: str) -> Optional[StageLoad]:
        for item in self.stages:
            if item.stage == stage:
                return item
        return None


@dataclass(frozen=True)
class ScalingForecast:
    stage: str
    factor: float
    slots_before: int
    slots_after: int
    max_rps_before: float
    max_rps_after: float
    new_bottleneck: Optional[str]
    limited_by_after: str

    @property
    def gain(self) -> float:
        """Относительный прирост пропускной способности системы (0.15 = +15%)."""
        if not math.isfinite(self.max_rps_before) or self.max_rps_before <= 0:
            return 0.0
        return self.max_rps_after / self.max_rps_before - 1.0


@dataclass(frozen=True)
class RoadmapStep:
    stage: str
    slots_before: int
    slots_after: int
    max_rps_before: float
    max_rps_after: float
    new_bottleneck: Optional[str]


@dataclass(frozen=True)
class Roadmap:
    target_rps: float
    steps: tuple[RoadmapStep, ...]
    reached: bool
    blocked_by: Optional[str]       # этап с внешним лимитом, который слотами не расширить


def _finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def profile_stages(traces: Iterable[Trace]) -> TraceProfile:
    # TODO: трейс «завершён», если у него есть корень (trace.spans[0]) с end_time не None и end >= start.
    #       Остальные — в skipped. Ни одного завершённого -> ValueError. Трейсы могут быть одноразовым итератором
    # TODO: из каждого завершённого трейса берутся ЛИСТОВЫЕ span-ы: не корень (индекс 0), завершённые,
    #       и ни один завершённый span трейса не ссылается на них как на parent_id. Родительские span-ы
    #       («retrieval» вокруг «embed» и «search») пропускаются, иначе время посчитается дважды
    # TODO: длительность = max(0, end - start). Ожидание — атрибут ATTR_WAIT_S: конечное число (не bool, не NaN),
    #       зажатое в [0, длительность]; иначе 0. Работа = длительность - ожидание
    # TODO: этап span-а — span_stage(span). По каждому этапу собрать: число визитов, сумму работы,
    #       список ожиданий по визитам, число трейсов, где этап встретился
    # TODO: StageProfile: visits_per_request = визитов / ВСЕХ завершённых трейсов (а не только тех, где этап есть),
    #       service_s и wait_s — средние по визитам, wait_p95_s — numpy.percentile(ожидания, 95) (линейная
    #       интерполяция по умолчанию), traces_with — число трейсов с этапом
    # TODO: TraceProfile(n_traces, skipped, stages) со stages по имени этапа
    ...


def rank_by_wait(profile: TraceProfile) -> list[StageProfile]:
    # TODO: этапы с wait_per_request_s > 0, по убыванию wait_per_request_s, при равенстве по имени этапа
    #       Этапы без ожидания в результат не попадают
    ...


def stage_limit_rps(capacity: StageCapacity, profile: StageProfile) -> StageLimit:
    # TODO: по слотам: capacity.slots / profile.demand_s (demand_s == 0 -> бесконечность)
    # TODO: по внешнему лимиту: rate_limit_rps / visits_per_request (нет лимита или нет визитов -> бесконечность):
    #       лимит провайдера считается в вызовах, а запрос делает несколько вызовов этапа (или меньше одного)
    # TODO: предел = меньший из двух. Лимит строго меньше -> LIMITED_RATE; предел конечный -> LIMITED_SLOTS
    #       (при равенстве выигрывают слоты); оба бесконечны -> StageLimit(inf, LIMITED_NONE)
    ...


def erlang_c(servers: int, offered_load: float) -> float:
    # TODO: servers < 1 или offered_load отрицательна/NaN -> ValueError
    # TODO: offered_load == 0 -> 0.0; offered_load >= servers -> 1.0 (очередь растёт без предела)
    # TODO: формула Эрланга C через устойчивую рекурсию Эрланга B:
    #       B = 1; для k = 1..servers: B = a * B / (k + a * B)   (a = offered_load)
    #       C = B / (1 - rho * (1 - B)), rho = a / servers
    #       Факториалы не нужны: при servers = 500 они бы переполнились
    ...


def expected_wait_s(servers: int, arrival_rps: float, service_s: float) -> float:
    # TODO: servers < 1, arrival_rps < 0 или service_s < 0 (и NaN) -> ValueError
    # TODO: arrival_rps == 0 или service_s == 0 -> 0.0
    # TODO: offered = arrival_rps * service_s; offered >= servers -> inf (очередь растёт без предела)
    # TODO: среднее ожидание в очереди M/M/c: erlang_c(servers, offered) * service_s / (servers - offered)
    ...


def amdahl_speedup(fraction: float, factor: float) -> float:
    # TODO: fraction вне [0, 1] или factor <= 0 (и NaN) -> ValueError
    # TODO: 1 / ((1 - fraction) + fraction / factor)
    ...


def amdahl_ceiling(fraction: float) -> float:
    # TODO: fraction вне [0, 1] -> ValueError; fraction == 1 -> inf; иначе 1 / (1 - fraction)
    ...


def analyze_capacity(
    profile: TraceProfile,
    capacities: Mapping[str, StageCapacity],
    rps: float,
) -> CapacityReport:
    # TODO: rps отрицательный, NaN или inf -> ValueError; пустой capacities -> ValueError;
    #       этап из capacities, которого нет в профиле (опечатка) -> ValueError
    # TODO: для каждого этапа профиля, у которого есть запись в capacities, собрать StageLoad:
    #       limit_rps/limited_by из stage_limit_rps; utilization = rps / limit_rps (предел бесконечный -> 0.0);
    #       in_use = rps * demand_s (закон Литтла); wait_s = expected_wait_s(slots, rps * visits_per_request, service_s)
    # TODO: stages отсортировать по (limit_rps, имя этапа): самое узкое место первым
    # TODO: unbounded — отсортированные имена этапов профиля без записи в capacities
    ...


def scale_stage(
    capacities: Mapping[str, StageCapacity],
    stage: str,
    factor: float,
) -> dict[str, StageCapacity]:
    # TODO: этапа нет в capacities, factor <= 0, NaN или inf -> ValueError
    # TODO: вернуть НОВЫЙ словарь (исходный не менять); у этапа новое число слотов
    #       max(1, math.ceil(round(slots * factor, 9))); rate_limit_rps не меняется — внешний лимит слоты не расширяют
    ...


def forecast_scaling(
    profile: TraceProfile,
    capacities: Mapping[str, StageCapacity],
    stage: Optional[str] = None,
    factor: float = 2.0,
) -> ScalingForecast:
    # TODO: before = analyze_capacity(profile, capacities, 0.0): пределы от нагрузки не зависят
    # TODO: stage=None -> текущее узкое место (before.bottleneck); если его нет -> ValueError
    # TODO: scaled = scale_stage(capacities, stage, factor); after = analyze_capacity(profile, scaled, 0.0)
    # TODO: ScalingForecast: слоты до/после, max_rps до/после, new_bottleneck = after.bottleneck,
    #       limited_by_after = limited_by самого узкого этапа после масштабирования
    ...


def scaling_roadmap(
    profile: TraceProfile,
    capacities: Mapping[str, StageCapacity],
    target_rps: float,
    *,
    factor: float = 2.0,
    max_steps: int = 10,
) -> Roadmap:
    # TODO: target_rps <= 0, NaN или inf, factor <= 1 (или NaN, inf), max_steps < 1 -> ValueError
    # TODO: цикл до max_steps шагов с рабочей копией capacities (входной словарь не менять):
    #       - report = analyze_capacity(..., 0.0); max_rps >= target_rps - EPS -> Roadmap(reached=True)
    #       - самый узкий этап ограничен LIMITED_RATE -> слотами не поможешь:
    #         Roadmap(reached=False, blocked_by=этот этап)
    #       - иначе масштабировать самый узкий этап в factor раз и записать RoadmapStep
    #         (new_bottleneck — узкое место после шага)
    # TODO: шаги кончились: reached = max_rps итоговой конфигурации >= target_rps - EPS, blocked_by=None
    ...


