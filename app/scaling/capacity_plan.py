from __future__ import annotations

import math  # noqa: F401 - понадобится в kv_sequence_limit / replicas_for_peak / worst_case_loss
from collections.abc import Sequence
from dataclasses import dataclass, replace  # noqa: F401 - replace понадобится в prompt_sensitivity

from app.llm.benchmark import BenchReport, StepReport

__all__ = [
    "HOURS_PER_MONTH",
    "DEFAULT_PREFILL_SPEEDUP",
    "LIMIT_COMPUTE",
    "LIMIT_KV_CACHE",
    "CapacityError",
    "LengthProfile",
    "ReplicaSpec",
    "LoadClass",
    "PlanPolicy",
    "ReplicaCapacity",
    "PlanCost",
    "ClassPlan",
    "CapacityPlan",
    "SensitivityPoint",
    "select_operating_step",
    "request_work_units",
    "kv_sequence_limit",
    "replica_capacity",
    "replicas_for_peak",
    "worst_case_loss",
    "apply_redundancy",
    "plan_cost",
    "plan_capacity",
    "prompt_sensitivity",
    "max_prompt_factor",
]

HOURS_PER_MONTH = 730
DEFAULT_PREFILL_SPEEDUP = 6.0     # допущение: токен промпта (prefill) в 6 раз «дешевле» токена ответа (decode)
LIMIT_COMPUTE = "compute"
LIMIT_KV_CACHE = "kv_cache"


class CapacityError(ValueError):
    """План невозможен: нет рабочей ступени бенчмарка или реплика не вмещает даже один запрос."""


# --------------------------------------------------------------------------
# Входные данные (готово)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class LengthProfile:
    """Средняя длина запроса: токены промпта (вместе с RAG-контекстом) и токены ответа."""

    prompt_tokens: float
    output_tokens: float

    def __post_init__(self) -> None:
        if not (self.prompt_tokens > 0 and self.output_tokens > 0):
            raise ValueError("prompt_tokens и output_tokens должны быть положительными")
        if not (math.isfinite(self.prompt_tokens) and math.isfinite(self.output_tokens)):
            raise ValueError("длины должны быть конечными числами")

    @property
    def total_tokens(self) -> float:
        return self.prompt_tokens + self.output_tokens

    def scaled(self, prompt_factor: float) -> LengthProfile:
        """Тот же профиль, но промпт длиннее (или короче) в prompt_factor раз; ответ не меняется."""
        if not (prompt_factor > 0 and math.isfinite(prompt_factor)):
            raise ValueError("prompt_factor должен быть положительным конечным числом")
        return LengthProfile(self.prompt_tokens * prompt_factor, self.output_tokens)


@dataclass(frozen=True)
class ReplicaSpec:
    """Одна реплика: сколько токенов KV cache она вмещает (см. plan_memory из app/llm/kv_cache.py),
    сколько GPU занимает и сколько стоит GPU-час (условное допущение, рубли)."""

    name: str
    kv_tokens: int
    gpu_hour_rub: float
    gpus: int = 1

    def __post_init__(self) -> None:
        if self.kv_tokens < 0 or self.gpus < 1 or self.gpu_hour_rub < 0:
            raise ValueError("некорректная спецификация реплики")


@dataclass(frozen=True)
class LoadClass:
    """Класс нагрузки со своим пулом реплик: чат, RAG, агенты, batch."""

    name: str
    avg_rps: float
    profile: LengthProfile
    peak_to_average: float = 1.0
    growth: float = 0.0            # прогноз роста трафика, 0.25 = +25%

    def __post_init__(self) -> None:
        if self.avg_rps < 0 or self.peak_to_average < 1.0 or self.growth <= -1.0:
            raise ValueError("некорректный класс нагрузки")

    @property
    def peak_rps(self) -> float:
        return self.avg_rps * self.peak_to_average * (1.0 + self.growth)


@dataclass(frozen=True)
class PlanPolicy:
    target_utilization: float = 0.7    # доля goodput, которую мы согласны занять в пике
    spare_replicas: int = 1            # N+1: запасных реплик на класс
    zones: int = 1                     # зон доступности; при zones > 1 план переживает потерю одной зоны
    kv_utilization: float = 0.9        # какую долю KV cache разрешаем занять
    prefill_speedup: float = DEFAULT_PREFILL_SPEEDUP
    min_good_share: float = 0.95       # рабочая ступень бенчмарка: доля запросов в пределах SLO

    def __post_init__(self) -> None:
        if not 0 < self.target_utilization <= 1 or not 0 < self.kv_utilization <= 1:
            raise ValueError("утилизация должна быть в (0, 1]")
        if self.spare_replicas < 0 or self.zones < 1 or self.prefill_speedup <= 0:
            raise ValueError("некорректная политика")
        if not 0 < self.min_good_share <= 1:
            raise ValueError("min_good_share должна быть в (0, 1]")


# --------------------------------------------------------------------------
# Результаты (готово)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ReplicaCapacity:
    operating_concurrency: int      # concurrency рабочей ступени бенчмарка
    bench_goodput_rps: float        # goodput этой ступени на профиле бенчмарка
    work_ratio: float               # во сколько раз боевой запрос «тяжелее» запроса бенчмарка
    compute_goodput_rps: float      # bench_goodput_rps / work_ratio
    kv_max_sequences: int           # сколько боевых последовательностей вмещает KV cache
    kv_factor: float                # min(1, kv_max_sequences / operating_concurrency)
    goodput_rps: float              # итог: compute_goodput_rps * kv_factor
    limited_by: str                 # LIMIT_COMPUTE или LIMIT_KV_CACHE


@dataclass(frozen=True)
class PlanCost:
    gpus: int
    gpu_hours_month: float
    cost_rub_month: float
    requests_month: float
    cost_per_1000_rub: float | None   # None, если запросов нет


@dataclass(frozen=True)
class ClassPlan:
    name: str
    peak_rps: float
    capacity: ReplicaCapacity
    base_replicas: int                       # под пик при целевой утилизации
    replicas: int                            # с учётом N+1 и отказа зоны
    gpus: int
    headroom: float | None                   # replicas * goodput / peak - 1 (None при нулевом пике)
    headroom_after_loss: float | None        # то же после потери worst_case_loss реплик, с целевой утилизацией
    cost: PlanCost


@dataclass(frozen=True)
class CapacityPlan:
    operating_concurrency: int
    classes: tuple[ClassPlan, ...]
    total_replicas: int
    total_gpus: int
    cost: PlanCost
    policy: PlanPolicy

    def class_plan(self, name: str) -> ClassPlan:
        for item in self.classes:
            if item.name == name:
                return item
        raise KeyError(name)


@dataclass(frozen=True)
class SensitivityPoint:
    prompt_factor: float
    total_replicas: int
    total_gpus: int
    cost_rub_month: float
    extra_replicas: int                  # относительно плана при prompt_factor = 1.0
    kv_bound_classes: tuple[str, ...]    # классы, где ёмкость упёрлась в KV cache


# --------------------------------------------------------------------------
# Задание 1: ёмкость одной реплики на боевом профиле
# --------------------------------------------------------------------------


def select_operating_step(steps: Sequence[StepReport], min_good_share: float = 0.95) -> StepReport:
    # TODO: выбрать рабочую ступень бенчмарка.
    #       ValueError: steps пуст, concurrency не строго по возрастанию, min_good_share вне (0, 1].
    #       Идти по ступеням по порядку и остановиться на первой, где good_share < min_good_share
    #       (строго; граница «хорошая»). Среди ступеней ДО неё взять ту, у которой наибольший goodput_rps
    #       (при равенстве — с меньшим concurrency). Последующие «снова хорошие» ступени не учитываются.
    #       Нет ни одной подходящей ступени (уже первая не проходит) -> CapacityError.
    ...


def request_work_units(profile: LengthProfile, prefill_speedup: float = DEFAULT_PREFILL_SPEEDUP) -> float:
    # TODO: «вес» запроса в единицах работы GPU: prompt_tokens / prefill_speedup + output_tokens.
    #       prefill_speedup <= 0 или не конечное число -> ValueError
    ...


def kv_sequence_limit(kv_tokens: int, profile: LengthProfile, kv_utilization: float = 0.9) -> int:
    # TODO: сколько последовательностей профиля помещается в KV cache:
    #       floor(kv_tokens * kv_utilization / profile.total_tokens), с допуском 1e-9 на шум float
    #       (math.floor(x + 1e-9)). Считаем, что последовательность занимает prompt + output токенов целиком.
    #       ValueError: kv_tokens < 0, kv_utilization вне (0, 1]
    ...


def replica_capacity(
    step: StepReport,
    bench_profile: LengthProfile,
    prod_profile: LengthProfile,
    *,
    kv_tokens: int,
    kv_utilization: float = 0.9,
    prefill_speedup: float = DEFAULT_PREFILL_SPEEDUP,
) -> ReplicaCapacity:
    # TODO: ёмкость реплики на боевом профиле по рабочей ступени бенчмарка.
    #       work_ratio = request_work_units(prod) / request_work_units(bench);
    #       compute_goodput_rps = step.goodput_rps / work_ratio;
    #       kv_max_sequences = kv_sequence_limit(kv_tokens, prod_profile, kv_utilization);
    #       kv_factor = min(1.0, kv_max_sequences / step.concurrency);
    #       goodput_rps = compute_goodput_rps * kv_factor;
    #       limited_by = LIMIT_KV_CACHE, если kv_factor < 1.0, иначе LIMIT_COMPUTE.
    #       ValueError: step.concurrency < 1 или step.goodput_rps < 0.
    ...


# --------------------------------------------------------------------------
# Задание 2: число реплик, стоимость, чувствительность
# --------------------------------------------------------------------------


def replicas_for_peak(peak_rps: float, goodput_rps: float, target_utilization: float = 0.7) -> int:
    # TODO: ceil(peak_rps / (goodput_rps * target_utilization)); перед ceil округлить до 9 знаков
    #       (math.ceil(round(x, 9)), чтобы шум float не давал лишнюю реплику).
    #       ValueError: peak_rps < 0, target_utilization вне (0, 1].
    #       peak_rps == 0 -> 0. goodput_rps <= 0 при peak_rps > 0 -> CapacityError.
    ...


def worst_case_loss(total_replicas: int, zones: int) -> int:
    # TODO: сколько реплик теряем в худшем случае.
    #       zones == 1 -> одна реплика (но 0, если total_replicas == 0);
    #       zones > 1 -> отказ самой крупной зоны: ceil(total_replicas / zones).
    #       ValueError: total_replicas < 0, zones < 1.
    ...


def apply_redundancy(base_replicas: int, spare_replicas: int, zones: int) -> int:
    # TODO: итоговое число реплик. base_replicas == 0 -> 0. Иначе начать с base + spare;
    #       при zones > 1 увеличивать на 1, пока total - worst_case_loss(total, zones) < base_replicas.
    #       ValueError: base < 0, spare < 0, zones < 1.
    ...


def plan_cost(replicas: int, spec: ReplicaSpec, avg_rps: float, hours: float = HOURS_PER_MONTH) -> PlanCost:
    # TODO: gpus = replicas * spec.gpus; gpu_hours_month = gpus * hours;
    #       cost_rub_month = gpu_hours_month * spec.gpu_hour_rub;
    #       requests_month = avg_rps * 3600 * hours;
    #       cost_per_1000_rub = cost_rub_month / (requests_month / 1000), None при requests_month == 0.
    #       ValueError: replicas < 0, avg_rps < 0, hours <= 0.
    ...


def plan_capacity(
    report: BenchReport,
    bench_profile: LengthProfile,
    classes: Sequence[LoadClass],
    spec: ReplicaSpec,
    policy: PlanPolicy | None = None,
) -> CapacityPlan:
    # TODO: policy=None -> PlanPolicy(). ValueError: classes пуст или имена повторяются.
    #       1) step = select_operating_step(report.steps, policy.min_good_share);
    #       2) для каждого класса (в порядке входа): capacity = replica_capacity(step, bench_profile, c.profile,
    #          kv_tokens=spec.kv_tokens, kv_utilization=..., prefill_speedup=...);
    #          base = replicas_for_peak(c.peak_rps, capacity.goodput_rps, policy.target_utilization);
    #          replicas = apply_redundancy(base, policy.spare_replicas, policy.zones);
    #          loss = worst_case_loss(replicas, policy.zones);
    #          headroom = replicas * goodput / peak - 1 (None при peak == 0);
    #          headroom_after_loss = (replicas - loss) * goodput * target_utilization / peak - 1 (None при peak == 0);
    #          cost = plan_cost(replicas, spec, c.avg_rps); gpus = replicas * spec.gpus;
    #       3) итог: суммы реплик и GPU; cost = plan_cost(total_replicas, spec, сумма avg_rps классов);
    #          operating_concurrency = step.concurrency.
    ...


def prompt_sensitivity(
    report: BenchReport,
    bench_profile: LengthProfile,
    classes: Sequence[LoadClass],
    spec: ReplicaSpec,
    factors: Sequence[float] = (1.0, 1.25, 1.5, 2.0),
    policy: PlanPolicy | None = None,
) -> list[SensitivityPoint]:
    # TODO: как меняется план, если средний промпт каждого класса вырастет в factor раз.
    #       ValueError: factors пуст или есть factor <= 0.
    #       Базовый план — при factor 1.0 (считать отдельно, даже если 1.0 нет в factors).
    #       Для каждого factor (в порядке входа): классы с profile.scaled(factor) (dataclasses.replace),
    #       plan_capacity(...) -> SensitivityPoint; extra_replicas = total_replicas - total_replicas базового плана;
    #       kv_bound_classes — имена классов (в порядке классов), у которых capacity.limited_by == LIMIT_KV_CACHE.
    ...


def max_prompt_factor(
    plan: CapacityPlan,
    report: BenchReport,
    bench_profile: LengthProfile,
    classes: Sequence[LoadClass],
    spec: ReplicaSpec,
    *,
    max_factor: float = 4.0,
    step: float = 0.05,
    keep_redundancy: bool = True,
) -> float:
    # TODO: наибольший рост промпта, который выдерживает УЖЕ установленный plan.
    #       ValueError: step <= 0, max_factor < 1, имена классов не совпадают с именами в plan.
    #       Перебирать factor = round(1.0 + i * step, 10) для i = 1, 2, ... пока factor <= max_factor.
    #       Для каждого пересчитать plan_capacity с plan.policy и промптами в factor раз длиннее;
    #       «выдерживает», если для КАЖДОГО класса нужное число реплик <= установленного в plan:
    #       при keep_redundancy=True нужное = replicas (с N+1 / зонами), при False — base_replicas
    #       (резерв разрешено «съесть»).
    #       Остановиться на первом factor, который не выдерживается; вернуть последний выдержанный
    #       (1.0, если не выдержан уже первый шаг).
    ...
