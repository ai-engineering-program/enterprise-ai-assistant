from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

import yaml

from app.reliability.slo import OUTCOME_DEGRADED, OUTCOME_ERROR, OUTCOME_OK, OUTCOME_SLOW
from app.reliability.stack import REJECT_ADMISSION, WORKLOAD_AGENTS, WORKLOAD_BATCH, WORKLOAD_CHAT, StackRequest, StackResponse
from app.reliability.vtime import ManualClock
from app.scaling.autoscaler import Autoscaler, AutoscalerConfig
from app.scaling.backlog import drain_time_s
from app.scaling.fair_scheduler import FairScheduler
from app.scaling.fleet_cost import PriceBook, paid_not_ready_cost_rub
from app.scaling.hardware_router import (
    KIND_CPU,
    KIND_GPU,
    ModelProfile,
    PoolSpec,
    RouteRequest,
    RoutingPolicy,
    SloClass,
    route,
)
from app.scaling.job_queue import FifoSelector, JobQueue
from app.scaling.lifecycle import STATE_DRAINING, STATE_READY, STATE_STARTING, STATE_STOPPED, ReplicaLifecycle
from app.scaling.load_balancer import (
    Balancer,
    LbRequest,
    LeastOutstanding,
    NoReadyReplica,
    PowerOfTwoChoices,
    PrefixAffinity,
    PrefixCacheModel,
    ReplicaView,
    RoundRobin,
)
from app.scaling.predictive import lead_time_s, warm_pool_size
from app.scaling.rollout import (
    ACTION_ROLLBACK,
    PHASE_COMPLETED,
    PHASE_ROLLED_BACK,
    PHASE_RUNNING,
    GateRejected,
    GateVerdict,
    MetricRule,
    RolloutConfig,
    RolloutController,
    METRIC_CAPACITY,
    METRIC_SLOW_RATE,
    rollback_time_s,
)
from app.scaling.signals import PoolReport, ReplicaSnapshot, SignalThresholds, SignalTracker
from app.scaling.spillover import (
    ACTION_DEGRADE,
    ACTION_SPILL,
    CLASS_BATCH,
    CLASS_INTERACTIVE,
    CLASS_STANDARD,
    DATA_CLASSES,
    DATA_INTERNAL,
    DATA_PERSONAL,
    DATA_PUBLIC,
    DATA_RESTRICTED,
    LOCAL_ONLY_DATA,
    SpillPolicy,
    SpillRequest,
    SpillRouter,
)

__all__ = [
    "VERSION_STABLE",
    "VERSION_CANARY",
    "PATH_LOCAL",
    "PATH_SPILL",
    "PATH_SHED",
    "PATH_NO_POOL",
    "BALANCERS",
    "PlatformConfigError",
    "SloSettings",
    "PoolConfig",
    "CloudConfig",
    "ScalingConfig",
    "SpillSettings",
    "BatchSettings",
    "RolloutSettings",
    "TenantConfig",
    "PlatformConfig",
    "DEFAULT_CONFIG",
    "default_config",
    "parse_platform_config",
    "SurgeEvent",
    "BatchLoad",
    "RolloutPlan",
    "PeakDayScenario",
    "default_scenario",
    "Arrival",
    "TrafficGenerator",
    "RequestOutcome",
    "SimReplica",
    "PoolRuntime",
    "BackendCatalog",
    "data_class_of",
    "service_class_of",
    "warm_pool_floor",
    "build_spill_policy",
    "make_balancer",
    "Platform",
    "build_platform",
    "OutcomeSummary",
    "WindowStats",
    "summarize_outcomes",
    "PoolUsage",
    "FleetCost",
    "price_fleet",
    "BatchReport",
    "RolloutReport",
    "PeakDayReport",
    "run_peak_day",
    "render_report",
]

VERSION_STABLE = "stable"
VERSION_CANARY = "canary"

# Как запрос был обслужен (RequestOutcome.path).
PATH_LOCAL = "local"        # на своём флоте (в том числе в облегчённом режиме)
PATH_SPILL = "spill"        # перелит в облако
PATH_SHED = "shed"          # быстрый отказ: очередь на реплике длиннее допустимой
PATH_NO_POOL = "no_pool"    # ни один пул не подходит запросу

BALANCERS = ("round_robin", "least_outstanding", "power_of_two", "prefix_affinity")

_EPS = 1e-9
_STOP_OUTSTANDING = 0.05      # drain заканчивается, когда на реплике почти не осталось работы
_DRAIN_DEADLINE_S = 60.0      # или по дедлайну
_MIN_UNITS = 0.3              # запрос не может «весить» меньше, даже при попадании в prefix cache
_CACHE_SAVING = 0.5           # какую долю работы экономит полное попадание префикса


class PlatformConfigError(ValueError):
    """Конфигурация слоя неверна или слой нельзя собрать из переданных зависимостей."""


# ---------------------------------------------------------------------------
# Настройки (готово)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SloSettings:
    interactive_s: float = 20.0     # ответ интерактивного запроса не позже этого срока
    shed_wait_s: float = 40.0       # ожидание на реплике дольше срока: быстрый отказ вместо зависшего запроса
    local_wait_s: float = 5.0       # ожидание не дольше срока: «на своём флоте есть место»
    degrade_factor: float = 0.5     # во сколько раз облегчённый ответ дешевле полного

    def __post_init__(self) -> None:
        for name in ("interactive_s", "shed_wait_s", "local_wait_s"):
            if not (math.isfinite(getattr(self, name)) and getattr(self, name) > 0):
                raise ValueError(f"{name} должно быть положительным")
        if not 0.0 < self.degrade_factor <= 1.0:
            raise ValueError("degrade_factor должен быть в (0, 1]")
        if self.local_wait_s >= self.shed_wait_s:
            raise ValueError("local_wait_s должно быть меньше shed_wait_s")


@dataclass(frozen=True)
class PoolConfig:
    name: str
    kind: str                                  # "gpu" или "cpu"
    models: tuple[str, ...]
    replicas: int                              # столько реплик живёт всегда (и стартует тёплыми)
    max_replicas: int
    replica_rps: float                         # устойчивая ёмкость реплики, запросов/с
    service_s: float                           # время обслуживания одного запроса без очереди
    slots: int                                 # одновременно обслуживаемых запросов
    cold_start_s: float = 330.0
    max_input_tokens: int = 32_000
    rub_per_hour: float = 0.0                  # цена replica-часа для роутера (стоимость запроса при выборе пула)
    autoscale: bool = False
    backend: str = ""                          # имя бэкенда в реестре app/llm/registry.py ("" — не из реестра)

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("пустое имя пула")
        if self.kind not in (KIND_GPU, KIND_CPU):
            raise ValueError(f"тип локального пула: gpu или cpu, получено {self.kind!r}")
        if not self.models:
            raise ValueError("у пула нет моделей")
        if self.replicas < 1 or self.max_replicas < self.replicas:
            raise ValueError("нужно 1 <= replicas <= max_replicas")
        for name in ("replica_rps", "service_s", "cold_start_s"):
            if not (math.isfinite(getattr(self, name)) and getattr(self, name) > 0):
                raise ValueError(f"{name} должно быть положительным")
        if self.slots < 1:
            raise ValueError("slots должно быть >= 1")
        if abs(self.slots / self.service_s - self.replica_rps) > 0.05 * self.replica_rps:
            raise ValueError("replica_rps должна согласовываться с slots / service_s (допуск 5%)")


@dataclass(frozen=True)
class CloudConfig:
    rub_per_1k_tokens: float = 1.5     # условная цена облачного API
    latency_s: float = 4.0
    backend: str = ""                  # имя облачного бэкенда в реестре

    def __post_init__(self) -> None:
        if self.rub_per_1k_tokens < 0 or self.latency_s <= 0:
            raise ValueError("цена не может быть отрицательной, latency_s должна быть положительной")


@dataclass(frozen=True)
class ScalingConfig:
    enabled: bool = True
    target_per_replica: float = 2.1        # целевое число запросов в системе на реплику (running + waiting)
    tolerance: float = 0.1
    scale_down_window_s: float = 300.0
    warm_pool: bool = True                 # поднимать запас реплик до известного события
    warm_safety_s: float = 60.0
    warm_utilization: float = 0.7


@dataclass(frozen=True)
class SpillSettings:
    enabled: bool = True
    daily_budget_rub: float = 3000.0
    spillable_data: frozenset[str] = frozenset({DATA_PUBLIC, DATA_INTERNAL})
    local_only_tenants: frozenset[str] = frozenset({"bank"})
    enter_index: float = 1.0
    exit_index: float = 0.8
    min_active_s: float = 120.0


@dataclass(frozen=True)
class BatchSettings:
    policy: str = "fair"                   # "fair" (FairScheduler) или "fifo"
    workers: int = 3
    docs_per_job: int = 5000
    doc_cost_units: float = 0.001           # во сколько «запросов» обходится один документ
    tokens_per_doc: int = 120
    max_util: float = 0.9                  # какую долю ёмкости готовых реплик можно занять работой в сумме
    min_rps: float = 0.0                   # гарантированный минимум для batch, запросов-эквивалентов/с
    lease_s: float = 3600.0


@dataclass(frozen=True)
class RolloutSettings:
    enabled: bool = True
    stages: tuple[float, ...] = (0.1, 0.5, 1.0)
    min_dwell_s: float = 120.0
    max_dwell_s: float = 600.0
    evaluate_interval_s: float = 30.0
    slow_min_samples: int = 30
    slow_tolerance: float = 0.05
    capacity_min_samples: int = 3
    capacity_tolerance: float = 0.15
    switch_s: float = 5.0                  # переключение трафика назад на тёплую старую версию


@dataclass(frozen=True)
class TenantConfig:
    name: str
    share: float
    data_class: str
    personal_share: float = 0.0            # доля запросов, помеченных как содержащие персональные данные
    conversations: int = 40

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("пустое имя тенанта")
        if self.data_class not in DATA_CLASSES:
            raise ValueError(f"неизвестный класс данных {self.data_class!r}")
        if not (self.share > 0 and 0.0 <= self.personal_share <= 1.0 and self.conversations >= 1):
            raise ValueError("share > 0, personal_share в [0, 1], conversations >= 1")


@dataclass(frozen=True)
class PlatformConfig:
    tick_s: float = 30.0
    horizon_s: float = 5400.0
    seed: int = 7
    slo: SloSettings = field(default_factory=SloSettings)
    pools: tuple[PoolConfig, ...] = ()
    cloud: CloudConfig = field(default_factory=CloudConfig)
    balancer: str = "prefix_affinity"
    scaling: ScalingConfig = field(default_factory=ScalingConfig)
    spill: SpillSettings = field(default_factory=SpillSettings)
    batch: BatchSettings = field(default_factory=BatchSettings)
    rollout: RolloutSettings = field(default_factory=RolloutSettings)
    tenants: tuple[TenantConfig, ...] = ()
    prices: PriceBook = field(default_factory=PriceBook)
    thresholds: SignalThresholds = field(default_factory=lambda: SignalThresholds(target_waiting_per_replica=0.5, ttft_slo_s=8.0))

    def __post_init__(self) -> None:
        if not (self.tick_s > 0 and self.horizon_s >= self.tick_s):
            raise ValueError("нужно tick_s > 0 и horizon_s >= tick_s")
        names = [p.name for p in self.pools]
        if len(set(names)) != len(names):
            raise ValueError("имена пулов повторяются")


DEFAULT_CONFIG: Mapping[str, Any] = {
    "tick_s": 30,
    "horizon_s": 5400,
    "seed": 7,
    "slo": {"interactive_s": 20.0, "shed_wait_s": 40.0, "local_wait_s": 5.0, "degrade_factor": 0.5},
    "pools": {
        "gpu": {
            "kind": "gpu", "models": ["chat", "triage"], "replicas": 2, "max_replicas": 5,
            "replica_rps": 0.25, "service_s": 12.0, "slots": 3, "cold_start_s": 330, "max_input_tokens": 32000,
            "rub_per_hour": 180.0, "autoscale": True, "backend": "vllm-chat",
        },
        "cpu": {
            "kind": "cpu", "models": ["triage"], "replicas": 2, "max_replicas": 2,
            "replica_rps": 2.0, "service_s": 1.0, "slots": 2, "cold_start_s": 60, "max_input_tokens": 2000,
            "rub_per_hour": 40.0,
        },
    },
    "cloud": {"rub_per_1k_tokens": 1.5, "latency_s": 4.0, "backend": "cloud-api"},
    "balancer": "prefix_affinity",
    "scaling": {
        "enabled": True, "target_per_replica": 2.1, "tolerance": 0.1, "scale_down_window_s": 300,
        "warm_pool": True, "warm_safety_s": 60, "warm_utilization": 0.7,
    },
    "spill": {
        "enabled": True, "daily_budget_rub": 3000, "spillable_data": ["public", "internal"],
        "local_only_tenants": ["bank"], "enter_index": 1.0, "exit_index": 0.8, "min_active_s": 120,
    },
    "batch": {
        "policy": "fair", "workers": 3, "docs_per_job": 5000, "doc_cost_units": 0.001,
        "tokens_per_doc": 120, "max_util": 0.9, "min_rps": 0.0, "lease_s": 3600,
    },
    "rollout": {
        "enabled": True, "stages": [0.1, 0.5, 1.0], "min_dwell_s": 120, "max_dwell_s": 600,
        "evaluate_interval_s": 30, "slow_min_samples": 30, "slow_tolerance": 0.05,
        "capacity_min_samples": 3, "capacity_tolerance": 0.15, "switch_s": 5,
    },
    "tenants": {
        "retail": {"share": 0.5, "data_class": "public", "personal_share": 0.15},
        "corp": {"share": 0.3, "data_class": "internal"},
        "bank": {"share": 0.15, "data_class": "internal", "personal_share": 0.5},
        "partner": {"share": 0.05, "data_class": "restricted"},
    },
    "prices": {"reserved_rub_h": 180, "on_demand_rub_h": 300, "spot_rub_h": 105},
    "signals": {"target_waiting_per_replica": 0.5, "ttft_slo_s": 8.0},
}

_TOP_KEYS = frozenset(DEFAULT_CONFIG)


def _section(raw: Mapping[str, Any], key: str, allowed: Collection[str]) -> dict[str, Any]:
    value = raw.get(key)
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise PlatformConfigError(f"{key}: ожидался словарь")
    unknown = sorted(set(value) - set(allowed))
    if unknown:
        raise PlatformConfigError(f"{key}: неизвестные ключи {unknown}")
    return dict(value)


def _build(section: str, factory: Callable[..., Any], values: Mapping[str, Any]) -> Any:
    try:
        return factory(**values)
    except PlatformConfigError:
        raise
    except (TypeError, ValueError) as exc:
        raise PlatformConfigError(f"{section}: {exc}") from exc


def _field_names(cls: type) -> frozenset[str]:
    return frozenset(cls.__dataclass_fields__)


def default_config() -> PlatformConfig:
    return PlatformConfig(
        pools=(
            PoolConfig("gpu", KIND_GPU, ("chat", "triage"), 2, 5, 0.25, 12.0, 3, 330.0, 32_000, 180.0, True, "vllm-chat"),
            PoolConfig("cpu", KIND_CPU, ("triage",), 2, 2, 2.0, 1.0, 2, 60.0, 2000, 40.0, False, ""),
        ),
        cloud=CloudConfig(backend="cloud-api"),
        tenants=(
            TenantConfig("retail", 0.5, DATA_PUBLIC, 0.15),
            TenantConfig("corp", 0.3, DATA_INTERNAL),
            TenantConfig("bank", 0.15, DATA_INTERNAL, 0.5),
            TenantConfig("partner", 0.05, DATA_RESTRICTED),
        ),
    )


# ---------------------------------------------------------------------------
# Задание 1, часть A: конфигурация
# ---------------------------------------------------------------------------


def parse_platform_config(raw: Mapping[str, Any] | str | Path) -> PlatformConfig:
    # TODO: raw — словарь, строка YAML (yaml.safe_load) или Path к YAML-файлу; всё остальное, а также YAML, который
    #       не разобрался в словарь, -> PlatformConfigError. Входной словарь не изменять.
    # TODO: неизвестные ключи верхнего уровня (множество _TOP_KEYS) -> PlatformConfigError, в сообщении имя ключа;
    #       для вложенных секций сообщение содержит имя секции и ключа (готовые _section и _build помогут:
    #       _section(raw, "slo", _field_names(SloSettings)); _field_names(...) - {"name"} для пулов и тенантов)
    # TODO: секции slo, cloud, scaling, spill, batch, rollout собираются из одноимённых датасклассов;
    #       prices -> PriceBook; signals -> SignalThresholds (отсутствует — значение по умолчанию default_config().thresholds);
    #       ошибки валидации датакласса (TypeError / ValueError) -> PlatformConfigError с именем секции
    # TODO: pools и tenants — непустые словари «имя -> настройки» (иначе ошибка с именем секции); имя берётся из ключа,
    #       секция пула в сообщении об ошибке называется pools.<имя>, тенанта — tenants.<имя>; в pools списки (models) -> tuple;
    #       в spill списки spillable_data и local_only_tenants -> frozenset; rollout.stages -> tuple
    # TODO: верхнеуровневые tick_s, horizon_s, seed, balancer (по умолчанию "prefix_affinity"); balancer не из BALANCERS ->
    #       PlatformConfigError, в сообщении недопустимое значение
    # TODO: проверки согласованности: пулов нет -> ошибка; тенантов нет -> ошибка; spillable_data содержит DATA_RESTRICTED -> ошибка
    #       (restricted наружу не уходит никогда; в сообщении слово restricted); в local_only_tenants неизвестный тенант ->
    #       ошибка с именем тенанта; batch.policy не "fair" и не "fifo" -> ошибка (в сообщении batch.policy)
    ...


# ---------------------------------------------------------------------------
# Сценарий дня (готово)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SurgeEvent:
    """Известный заранее всплеск: рассылка. Нагрузка растёт линейно, держится, затем так же спадает."""

    name: str
    start_s: float
    ramp_s: float
    hold_s: float
    decay_s: float
    multiplier: float

    def __post_init__(self) -> None:
        if self.multiplier < 1.0 or min(self.ramp_s, self.hold_s, self.decay_s) < 0 or self.ramp_s <= 0:
            raise ValueError("multiplier >= 1, ramp_s > 0, hold_s и decay_s неотрицательны")

    @property
    def end_s(self) -> float:
        return self.start_s + self.ramp_s + self.hold_s + self.decay_s

    def multiplier_at(self, t_s: float) -> float:
        if t_s < self.start_s or t_s >= self.end_s:
            return 1.0
        extra = self.multiplier - 1.0
        if t_s < self.start_s + self.ramp_s:
            return 1.0 + extra * (t_s - self.start_s) / self.ramp_s
        if t_s < self.start_s + self.ramp_s + self.hold_s:
            return self.multiplier
        if self.decay_s <= 0:
            return 1.0
        return 1.0 + extra * (self.end_s - t_s) / self.decay_s


@dataclass(frozen=True)
class BatchLoad:
    name: str
    tenant: str
    at_s: float
    docs: int


@dataclass(frozen=True)
class RolloutPlan:
    start_s: float
    canary_slowdown: float = 1.8      # новая версия отвечает дольше: ёмкость реплики падает в столько раз
    gate_approved: bool = True        # вердикт предварительных гейтов (курс 8 и 9)


@dataclass(frozen=True)
class PeakDayScenario:
    base_rps: float
    surges: tuple[SurgeEvent, ...] = ()
    batches: tuple[BatchLoad, ...] = ()
    rollout: RolloutPlan | None = None
    triage_share: float = 0.2


def default_scenario() -> PeakDayScenario:
    return PeakDayScenario(
        base_rps=0.35,
        surges=(SurgeEvent("mailing", 1800.0, 900.0, 1200.0, 300.0, 6.0),),
        batches=(
            BatchLoad("contracts", "bulk", 300.0, 1_000_000),
            BatchLoad("reports", "reports", 1200.0, 20_000),
        ),
        rollout=RolloutPlan(start_s=2700.0),
    )


@dataclass(frozen=True)
class Arrival:
    request_id: str
    t_s: float
    request: StackRequest
    model: str
    input_tokens: int
    output_tokens: int
    prefix_key: str | None = None
    prefix_tokens: int = 0


class TrafficGenerator:
    """Детерминированный поток интерактивных запросов: число запросов на шаге — интеграл от скорости, остальное — seed."""

    def __init__(self, config: PlatformConfig, scenario: PeakDayScenario, rng: random.Random) -> None:
        self._config = config
        self._scenario = scenario
        self._rng = rng
        self._carry = 0.0
        self._n = 0
        self._tenants = list(config.tenants)
        self._weights = [t.share for t in self._tenants]

    def rate_at(self, t_s: float) -> float:
        mult = 1.0
        for event in self._scenario.surges:
            mult = max(mult, event.multiplier_at(t_s))
        return self._scenario.base_rps * mult

    def arrivals(self, t0: float, t1: float) -> list[Arrival]:
        steps = 4
        dt = (t1 - t0) / steps
        expected = sum(self.rate_at(t0 + (i + 0.5) * dt) * dt for i in range(steps))
        self._carry += expected
        count = int(self._carry + _EPS)
        self._carry -= count
        out: list[Arrival] = []
        for i in range(count):
            t = t0 + (i + 0.5) * (t1 - t0) / count
            out.append(self._make(t))
        return out

    def _make(self, t_s: float) -> Arrival:
        rng = self._rng
        self._n += 1
        tenant = rng.choices(self._tenants, weights=self._weights)[0]
        conversation = rng.randrange(tenant.conversations)
        triage = rng.random() < self._scenario.triage_share
        if triage:
            model, inp, out = "triage", rng.choice((200, 400, 600)), 30
        else:
            model = "chat"
            inp = 12_000 if rng.random() < 0.03 else rng.choice((400, 800, 1500, 3000))
            out = rng.choice((150, 300, 600))
        personal = rng.random() < tenant.personal_share
        request = StackRequest(
            prompt=f"{tenant.name}:{self._n}", workload=WORKLOAD_CHAT, request_class="simple",
            personal_data=personal, tenant=tenant.name,
        )
        return Arrival(
            f"r{self._n}", t_s, request, model, inp, out,
            prefix_key=f"{tenant.name}-{conversation}", prefix_tokens=min(inp, 800),
        )


# ---------------------------------------------------------------------------
# Результат одного запроса (готово)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RequestOutcome:
    request_id: str
    t_s: float
    tenant: str
    model: str
    data_class: str
    path: str                       # PATH_*
    outcome: str                    # OUTCOME_OK / OUTCOME_DEGRADED / OUTCOME_SLOW / OUTCOME_ERROR
    latency_s: float
    in_slo: bool
    pool: str | None = None
    replica: str | None = None
    version: str = VERSION_STABLE
    degraded: bool = False
    spilled: bool = False
    violation: bool = False         # данные ушли за периметр вопреки политике
    cost_rub: float = 0.0           # только облако: свои GPU оплачиваются в целом за флот
    reason: str = ""
    retry_after_s: float | None = None

    def to_stack_response(self) -> StackResponse:
        """Тот же результат в формате стека надёжности курса 9: слой подключается к /query через эти типы."""
        shed = self.path == PATH_SHED
        return StackResponse(
            outcome=self.outcome,
            workload=WORKLOAD_CHAT,
            step=self.pool or self.path,
            degraded=self.degraded,
            rejected=REJECT_ADMISSION if shed else "",
            retry_after_s=self.retry_after_s if shed else None,
            elapsed_s=self.latency_s,
        )


# ---------------------------------------------------------------------------
# Физика флота (готово): реплика как M/M/c-подобная очередь на слотах
# ---------------------------------------------------------------------------


class SimReplica:
    def __init__(self, replica_id: str, pool: PoolConfig, clock: ManualClock, now_s: float, ready_at_s: float) -> None:
        self.replica_id = replica_id
        self.pool = pool
        self.lifecycle = ReplicaLifecycle(clock=clock)
        self.created_at_s = now_s
        self.ready_at_s = ready_at_s
        self.stopped_at_s: float | None = None
        self.drain_started_s: float | None = None
        self.version = VERSION_STABLE
        self.slowdown = 1.0
        self.outstanding = 0.0
        self.served_units = 0.0
        self._t = now_s
        self._cache = PrefixCacheModel(40_000)
        self.hit_tokens = 0
        self.prompt_tokens = 0

    # --- состояние
    @property
    def state(self) -> str:
        return self.lifecycle.state

    @property
    def service_s(self) -> float:
        return self.pool.service_s * self.slowdown

    @property
    def capacity_rps(self) -> float:
        return self.pool.slots / self.service_s

    def set_version(self, version: str, slowdown: float) -> None:
        self.version = version
        self.slowdown = slowdown

    # --- время
    def advance(self, t_s: float) -> None:
        dt = t_s - self._t
        if dt <= 0:
            return
        self._t = t_s
        out, s, c = self.outstanding, self.service_s, self.pool.slots
        if out > c:
            linear_s = (out - c) * s / c
            if dt <= linear_s:
                out -= c * dt / s
            else:
                out = c * math.exp(-(dt - linear_s) / s)
        else:
            out *= math.exp(-dt / s)
        self.served_units += self.outstanding - out
        self.outstanding = max(out, 0.0)

    def wait_s(self) -> float:
        free = self.pool.slots - self.outstanding
        if free >= 1.0:
            return 0.0
        return (self.outstanding - self.pool.slots + 1.0) * self.service_s / self.pool.slots

    def accept(self, arrival: Arrival, *, factor: float = 1.0) -> tuple[float, bool]:
        """Принять запрос: вернуть (латентность, был ли prefix cache hit)."""
        hit = self._cache.lookup(arrival.prefix_key, arrival.prefix_tokens)
        self._cache.store(arrival.prefix_key, arrival.prefix_tokens)
        self.hit_tokens += hit
        self.prompt_tokens += arrival.input_tokens
        units = max(_MIN_UNITS, 1.0 - _CACHE_SAVING * hit / max(arrival.input_tokens, 1)) * factor
        latency = self.wait_s() + self.service_s * units
        self.outstanding += units
        return latency, hit > 0

    # --- наблюдаемость
    def view(self) -> ReplicaView:
        out = int(round(self.outstanding))
        return ReplicaView(self.replica_id, outstanding=out, outstanding_tokens=out * 1500, ready=self.state == STATE_READY)

    def snapshot(self, now_s: float) -> ReplicaSnapshot:
        running = min(self.outstanding, float(self.pool.slots))
        waiting = max(0.0, self.outstanding - self.pool.slots)
        return ReplicaSnapshot(
            self.replica_id, now_s, running=running, waiting=waiting,
            kv_cache_usage=min(1.0, 0.6 * running / self.pool.slots), preemptions_total=0.0,
            ttft_p95_s=0.3 * self.service_s + self.wait_s(),
        )


class PoolRuntime:
    """Живые реплики одного пула, их трекер сигналов и (если пул масштабируется) autoscaler."""

    def __init__(self, config: PoolConfig, spec: PoolSpec, clock: ManualClock, tracker: SignalTracker,
                 autoscaler: Autoscaler | None) -> None:
        self.config = config
        self.spec = spec
        self.clock = clock
        self.tracker = tracker
        self.autoscaler = autoscaler
        self.replicas: list[SimReplica] = []
        self._seq = 0
        self.peak_replicas = config.replicas
        self.scale_ups = 0
        self.scale_downs = 0

    @property
    def name(self) -> str:
        return self.config.name

    def add_replica(self, now_s: float, *, ready: bool = False) -> SimReplica:
        self._seq += 1
        replica = SimReplica(f"{self.name}-{self._seq}", self.config, self.clock, now_s,
                             now_s if ready else now_s + self.config.cold_start_s)
        if ready:
            replica.lifecycle.mark_loaded()
            replica.lifecycle.mark_warm()
        self.replicas.append(replica)
        return replica

    def in_state(self, state: str) -> list[SimReplica]:
        return [r for r in self.replicas if r.state == state]

    def ready(self) -> list[SimReplica]:
        return sorted(self.in_state(STATE_READY), key=lambda r: r.replica_id)

    def alive(self) -> list[SimReplica]:
        return [r for r in self.replicas if r.state != STATE_STOPPED]

    def by_id(self, replica_id: str) -> SimReplica:
        for r in self.replicas:
            if r.replica_id == replica_id:
                return r
        raise KeyError(replica_id)

    def advance_all(self, now_s: float) -> None:
        for r in self.replicas:
            if r.state != STATE_STOPPED:
                r.advance(now_s)

    def capacity_rps(self) -> float:
        return sum(r.capacity_rps for r in self.ready())

    def settle(self, now_s: float) -> None:
        """Переходы по времени: холодный старт закончился -> ready; drain закончился -> stopped."""
        for r in self.replicas:
            if r.state == STATE_STARTING and now_s >= r.ready_at_s - _EPS:
                r.lifecycle.mark_loaded()
                r.lifecycle.mark_warm()
            elif r.state == STATE_DRAINING:
                r.advance(now_s)
                if r.outstanding <= _STOP_OUTSTANDING or now_s - (r.drain_started_s or now_s) >= _DRAIN_DEADLINE_S:
                    r.lifecycle.mark_stopped()
                    r.stopped_at_s = now_s

    def start_drain(self, replica: SimReplica, now_s: float) -> None:
        if replica.lifecycle.request_drain():
            replica.drain_started_s = now_s
            self.tracker.forget(replica.replica_id)


class BackendCatalog(Protocol):
    """Минимум от InferenceRegistry (app/llm/registry.py): описание бэкенда по имени; неизвестное имя — LookupError."""

    def spec(self, name: str) -> Any: ...


# ---------------------------------------------------------------------------
# Задание 1, часть B: мелкие функции композиции
# ---------------------------------------------------------------------------


def data_class_of(request: StackRequest, tenants: Mapping[str, TenantConfig]) -> str:
    # TODO: класс данных запроса для политики перелива. Запрос, помеченный personal_data, — DATA_PERSONAL независимо от тенанта;
    #       иначе класс тенанта из tenants; тенант неизвестен -> DATA_RESTRICTED (fail closed: лучше не отдать наружу лишнее)
    ...


def service_class_of(workload: str) -> str:
    # TODO: класс обслуживания для роутера и политики перелива по типу нагрузки стека курса 9:
    #       WORKLOAD_CHAT -> CLASS_INTERACTIVE, WORKLOAD_AGENTS -> CLASS_STANDARD, WORKLOAD_BATCH -> CLASS_BATCH;
    #       иначе ValueError
    ...


def warm_pool_floor(
    scaling: ScalingConfig,
    pool: PoolConfig,
    events: Sequence[SurgeEvent],
    base_rps: float,
    now_s: float,
    interval_s: float,
) -> int:
    # TODO: нижняя граница числа реплик пула из прогноза известных событий (warm pool, урок 6.2).
    #       0, если scaling.warm_pool выключен или событий нет.
    #       Для каждого события окно действия: от start_s - lead до start_s + ramp_s + hold_s (правый край не включается),
    #       lead = lead_time_s(pool.cold_start_s, interval_s, scaling.warm_safety_s).
    #       Внутри окна граница события = pool.replicas + warm_pool_size(base_rps * (multiplier - 1), ramp_s, pool.cold_start_s,
    #       pool.replica_rps, scaling.warm_utilization). Результат — максимум по событиям в окне, не выше pool.max_replicas.
    ...


def build_spill_policy(config: PlatformConfig) -> SpillPolicy:
    # TODO: SpillPolicy из config.spill и config.cloud: пороги enter_index / exit_index / min_active_s, белый список
    #       spillable_data, local_only_tenants, daily_budget_rub, rub_per_1k_tokens = config.cloud.rub_per_1k_tokens
    ...


def make_balancer(name: str, rng: random.Random) -> Balancer:
    # TODO: round_robin -> RoundRobin(), least_outstanding -> LeastOutstanding(), power_of_two -> PowerOfTwoChoices(rng),
    #       prefix_affinity -> PrefixAffinity(); другое имя -> PlatformConfigError
    ...


# ---------------------------------------------------------------------------
# Слой Deployment + Scaling (у каждой части номер задания)
# ---------------------------------------------------------------------------


@dataclass
class _Running:
    job_id: str
    tenant: str
    worker: str
    remaining: float
    wait_s: float
    docs: int


class Platform:
    """Собранный слой. Все компоненты приходят из build_platform; сам класс ничего не конструирует."""

    def __init__(
        self,
        *,
        config: PlatformConfig,
        scenario: PeakDayScenario,
        clock: ManualClock,
        pools: dict[str, PoolRuntime],
        balancer: Balancer,
        spill: SpillRouter | None,
        queue: JobQueue,
        rollout: RolloutController | None,
        tenants: dict[str, TenantConfig],
        slo_classes: dict[str, SloClass],
    ) -> None:
        self.config = config
        self.scenario = scenario
        self.clock = clock
        self.pools = pools
        self.balancer = balancer
        self.spill = spill
        self.queue = queue
        self.rollout = rollout
        self.tenants = tenants
        self.slo_classes = slo_classes
        self.specs = [p.spec for p in pools.values()]
        self.routing_policy = RoutingPolicy()
        self.reports: dict[str, PoolReport] = {}
        self.rollout_log: list[Any] = []
        self.rollout_blocked = False
        self.rolled_back_at_s: float | None = None
        self.rollout_started_s: float | None = None
        self.canary_requests = 0
        self.canary_slowdown = 1.0
        self.running: list[_Running] = []
        self.docs_total = 0
        self.docs_done = 0
        self.jobs_done = 0
        self.batch_waits: dict[str, list[float]] = defaultdict(list)
        self._interactive_units = 0.0
        self.interactive_rate = 0.0
        self._last_rollout_step = -math.inf
        self.units_remaining = 0.0

    # ------------------------------------------------------------------ сигналы (задание 1)

    def refresh_reports(self, now_s: float) -> dict[str, PoolReport]:
        # TODO: для каждого пула: settle(now_s) и advance_all(now_s); затем tracker.observe(replica.snapshot(now_s)) для каждой
        #       ГОТОВОЙ реплики (starting и draining сигналов не отдают); self.reports[имя пула] = tracker.report(now_s).
        #       Вернуть self.reports.
        ...

    # ------------------------------------------------------------------ интерактивный запрос (задание 1)

    def handle(self, arrival: Arrival) -> RequestOutcome:
        # TODO: путь одного интерактивного запроса (now = arrival.t_s). Порядок слоёв:
        #  1) data_class = data_class_of(arrival.request, self.tenants); класс обслуживания — service_class_of(workload);
        #     workload == WORKLOAD_BATCH сюда не приходит (ValueError: batch идёт через submit_batch).
        #  2) пул: route(RouteRequest(model, input_tokens, output_tokens, класс), self.specs, self.reports,
        #     policy=self.routing_policy, slo_classes=self.slo_classes). pool is None -> исход PATH_NO_POOL, OUTCOME_ERROR, in_slo=False.
        #  3) версия: rollout.route(arrival.request_id), если выкатка настроена, иначе VERSION_STABLE. Кандидаты — готовые реплики
        #     пула этой версии; если таких нет — все готовые. pool.advance_all(now) до выбора.
        #  4) реплика: balancer.pick(LbRequest(request_id, t_s, input_tokens, output_tokens, prefix_key, prefix_tokens),
        #     [r.view() ...]). Нет готовых реплик (NoReadyReplica) — ожидание считается бесконечным: запрос не принимается локально.
        #  5) «место на флоте»: wait_s реплики <= slo.local_wait_s. Для GPU-пула и включённого перелива
        #     решение spill.decide(SpillRequest(id, tenant, класс, data_class, input+output токенов), отчёт пула,
        #     local_has_room=...). ACTION_SPILL -> PATH_SPILL: latency = cloud.latency_s, cost_rub из решения, spilled=True;
        #     violation = data_class в LOCAL_ONLY_DATA или тенант в spill.local_only_tenants (истина — конфигурация, а не политика!).
        #     ACTION_DEGRADE -> локальный запрос с factor = slo.degrade_factor, degraded=True.
        #  6) локально: если ожидание реплики > slo.shed_wait_s (или реплик нет) — быстрый отказ PATH_SHED, OUTCOME_ERROR,
        #     latency_s = 0.0, in_slo=False, retry_after_s = ожидание реплики в секундах (если реплик нет — tick_s),
        #     запрос на реплику не кладётся и self._interactive_units не растёт. Иначе replica.accept(arrival, factor=...),
        #     self._interactive_units += 1.
        #  7) исход (latency_s — то, что вернул replica.accept; запрос на CPU-пуле считается так же): latency <= slo.interactive_s -> in_slo=True и OUTCOME_OK (или OUTCOME_DEGRADED для облегчённого);
        #     дольше -> OUTCOME_SLOW, in_slo=False. Облако в SLO, если latency_s облака <= interactive_s.
        #  8) выкатка: для локально обслуженного запроса rollout.record(replica.version, latency_s=latency, error=False);
        #     запросы канареечной версии считай в self.canary_requests.
        ...

    # ------------------------------------------------------------------ управление флотом (задание 2)

    def control(self, now_s: float) -> None:
        # TODO: один шаг управления в конце шага симуляции (часы уже передвинуты на now_s).
        #  1) reports = refresh_reports(now_s).
        #  2) для каждого пула с autoscaler (и scaling.enabled): ready = число готовых реплик, warming = число starting;
        #     decision = autoscaler.decide_report(reports[имя], ready=ready, warming=warming);
        #     target = max(decision.target, warm_pool_floor(..., interval_s=config.tick_s)), не выше pool.config.max_replicas;
        #     current = ready + warming. target > current: добавить replicas холодным стартом (add_replica(now_s)), обновить
        #     pool.scale_ups и peak_replicas; target < current: остановить лишние через start_drain — сначала starting
        #     (новейшие), затем ready с наименьшим outstanding; pool.scale_downs. Никогда не гасить ниже pool.config.replicas.
        #  3) выкатка (если controller есть и фаза RUNNING): назначить версии готовым GPU-репликам по порядку replica_id —
        #     первые n = ceil(share * готовых) (минимум 1) получают VERSION_CANARY и slowdown = self.canary_slowdown, остальные stable;
        #     rollout.record_capacity(version, replica.capacity_rps) для каждой готовой GPU-реплики;
        #     если now_s - последний шаг >= rollout.config.evaluate_interval_s — decision = rollout.step(), сохранить в rollout_log.
        #     Откат (ACTION_ROLLBACK): rolled_back_at_s = now_s. После отката все GPU-реплики снова VERSION_STABLE и slowdown 1.0
        #     (set_version(VERSION_STABLE, 1.0)); после завершения выкатки (фаза COMPLETED) — VERSION_CANARY со slowdown выкатки:
        #     новая версия стала основной. Контроллера нет или фаза PENDING — версии не трогать.
        ...

    def start_rollout(self, now_s: float, plan: RolloutPlan) -> bool:
        # TODO: начать выкатку по плану. Контроллера нет (rollout выключен) -> False. Иначе canary_slowdown = plan.canary_slowdown,
        #       rollout.start(gates=(GateVerdict("release_gate", plan.gate_approved),)); GateRejected -> self.rollout_blocked = True,
        #       False (трафик на новую версию не идёт). Успех: rollout_started_s = now_s, _last_rollout_step = now_s, True.
        ...

    # ------------------------------------------------------------------ batch (задание 2)

    def submit_batch(self, load: BatchLoad) -> int:
        # TODO: разбить load.docs на задачи по batch.docs_per_job документов (последняя — остаток) и поставить в self.queue:
        #       enqueue({"docs": d, "units": d * doc_cost_units}, tenant=load.tenant, job_class="batch",
        #       est_tokens=d * tokens_per_doc, idempotency_key=f"{load.name}-{k}"). Обновить docs_total и units_remaining.
        #       Вернуть число задач. Повторная постановка той же нагрузки новых задач не создаёт (идемпотентность очереди), docs_total
        #       при этом не растёт.
        ...

    def run_batch(self, now_s: float, dt_s: float) -> float:
        # TODO: отдать batch свободную ёмкость за шаг dt_s и вернуть число потраченных единиц работы.
        #  capacity = суммарная capacity_rps готовых реплик GPU-пулов; interactive_rate = self._interactive_units / dt_s
        #  (затем счётчик обнулить, значение сохранить в self.interactive_rate);
        #  spare = max(batch.min_rps, capacity * batch.max_util - interactive_rate); бюджет = spare * dt_s.
        #  Воркеры (batch.workers) берут задачи из self.queue.dequeue(worker_id) — выбор задачи делает селектор очереди (честный или FIFO).
        #  Бюджет тратится последовательно по запущенным задачам (payload["units"] — работа задачи); завершённую задачу подтверждает
        #  queue.ack(job_id, worker_id, result), в batch_waits[tenant] добавляется ожидание started_at - enqueued_at,
        #  растут docs_done и jobs_done, уменьшается units_remaining. Освободившийся воркер берёт следующую задачу в этом же шаге.
        #  Задача, на которую бюджета не хватило, остаётся запущенной до следующего шага.
        ...

    # ------------------------------------------------------------------ учёт (готово)

    def usage(self, now_s: float) -> list["PoolUsage"]:
        result = []
        for pool in self.pools.values():
            seconds = sum((r.stopped_at_s if r.stopped_at_s is not None else now_s) - r.created_at_s for r in pool.replicas)
            result.append(
                PoolUsage(
                    pool.name, pool.config.kind, pool.config.replicas, seconds,
                    tuple(r.lifecycle.snapshot() for r in pool.replicas), pool.config.rub_per_hour,
                )
            )
        return result


# ---------------------------------------------------------------------------
# Сборка слоя (задание 1)
# ---------------------------------------------------------------------------


def build_platform(
    config: PlatformConfig,
    scenario: PeakDayScenario,
    *,
    clock: ManualClock,
    rng: random.Random | None = None,
    catalog: BackendCatalog | None = None,
) -> Platform:
    # TODO: собрать слой из конфигурации. rng=None -> random.Random(config.seed). Порядок:
    #  1) catalog (если передан): для каждого пула с backend и для cloud.backend вызвать catalog.spec(name);
    #     LookupError (неизвестное имя) -> PlatformConfigError с именем бэкенда; если у описания облачного бэкенда
    #     personal_data_ok == False, а spill.spillable_data содержит personal или restricted -> PlatformConfigError
    #     (политика шире возможностей бэкенда).
    #  2) для каждого PoolConfig: PoolSpec(name, kind, replicas, {модель: ModelProfile(replica_rps, service_s)}, max_input_tokens,
    #     rub_per_hour_per_replica=rub_per_hour); SignalTracker(config.thresholds); Autoscaler(AutoscalerConfig(
    #     target_per_replica=scaling.target_per_replica, min_replicas=replicas, max_replicas=max_replicas, tolerance,
    #     scale_down_window_s, count_warming=True)) только для autoscale-пулов; PoolRuntime; replicas тёплых реплик сразу готовы (add_replica(0, ready=True)).
    #  3) balancer = make_balancer(config.balancer, rng); spill = SpillRouter(build_spill_policy(config)) или None, если перелив выключен.
    #  4) JobQueue(clock=clock, visibility_timeout_s=batch.lease_s, selector=FairScheduler() для policy "fair", иначе FifoSelector()).
    #  5) RolloutController(RolloutConfig(stages, min_dwell_s, max_dwell_s, evaluate_interval_s, latency_slo_s=slo.interactive_s,
    #     rules=(MetricRule(METRIC_SLOW_RATE, slow_tolerance, slow_min_samples), MetricRule(METRIC_CAPACITY, capacity_tolerance,
    #     capacity_min_samples))), clock=clock, baseline=VERSION_STABLE, canary=VERSION_CANARY) или None, если выкатка выключена.
    #  6) slo_classes: interactive (slo.interactive_s), standard (4 * interactive_s), batch (60 * interactive_s, allow_cloud=False).
    #  7) вернуть Platform(...); перед возвратом вызвать refresh_reports(clock()), чтобы у роутера были сигналы с первого запроса.
    ...


# ---------------------------------------------------------------------------
# Отчёт и сценарий дня (задание 2)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WindowStats:
    start_s: float
    requests: int
    in_slo_share: float
    spilled: int


@dataclass(frozen=True)
class OutcomeSummary:
    requests: int
    in_slo: int
    degraded: int
    shed: int
    spilled: int
    slow: int
    violations: int
    p95_latency_s: float | None          # по обслуженным запросам (не shed и не no_pool)
    cloud_cost_rub: float
    windows: tuple[WindowStats, ...] = ()

    @property
    def in_slo_share(self) -> float:
        return self.in_slo / self.requests if self.requests else 1.0

    @property
    def spill_share(self) -> float:
        return self.spilled / self.requests if self.requests else 0.0

    @property
    def shed_share(self) -> float:
        return self.shed / self.requests if self.requests else 0.0

    @property
    def degraded_share(self) -> float:
        return self.degraded / self.requests if self.requests else 0.0


def summarize_outcomes(outcomes: Sequence[RequestOutcome], *, window_s: float = 600.0) -> OutcomeSummary:
    # TODO: свести исходы. requests = len; in_slo = число outcome.in_slo; degraded — с флагом degraded; shed — path == PATH_SHED;
    #       spilled — флаг spilled; slow — OUTCOME_SLOW; violations — флаг violation; cloud_cost_rub — сумма cost_rub.
    #       p95_latency_s — перцентиль 95 (линейная интерполяция, как numpy.percentile) latency_s по обслуженным запросам
    #       (path local или spill); обслуженных нет -> None.
    #       windows: окна по window_s (индекс floor(t_s / window_s)), только непустые, по возрастанию начала:
    #       число запросов, доля in_slo, число перелитых. window_s <= 0 -> ValueError.
    ...


@dataclass(frozen=True)
class PoolUsage:
    pool: str
    kind: str
    reserved: int                    # базовые реплики пула (оплачиваются весь горизонт)
    replica_seconds: float           # сколько секунд суммарно жили реплики (от создания до остановки или конца горизонта)
    snapshots: tuple[Any, ...]       # lifecycle-снимки реплик: нужен paid_not_ready_s
    rub_per_hour: float = 0.0        # цена replica-часа для CPU-пула


@dataclass(frozen=True)
class FleetCost:
    gpu_hours: float
    gpu_rub: float
    cpu_rub: float
    cloud_rub: float
    paid_not_ready_rub: float        # из gpu_rub: деньги за прогрев и drain, когда трафика на реплике не было
    total_rub: float


def price_fleet(usages: Sequence[PoolUsage], prices: PriceBook, horizon_s: float, cloud_rub: float) -> FleetCost:
    # TODO: стоимость флота. Для GPU-пулов: reserved-реплики оплачиваются весь горизонт по prices.reserved_rub_h; остальные
    #       секунды реплик (replica_seconds - reserved * horizon_s, не меньше нуля) — по prices.on_demand_rub_h.
    #       gpu_hours = сумма replica_seconds GPU-пулов / 3600. paid_not_ready_rub = paid_not_ready_cost_rub(снимки GPU-пулов,
    #       prices.on_demand_rub_h). CPU-пулы: replica_seconds / 3600 * rub_per_hour. total = gpu + cpu + cloud_rub.
    #       horizon_s <= 0 -> ValueError.
    ...


@dataclass(frozen=True)
class BatchReport:
    docs_total: int
    docs_done: int
    jobs_done: int
    eta_s: float | None                  # оценка времени до конца работы (backlog.drain_time_s); None — всё сделано
    mean_wait_s: Mapping[str, float]     # среднее ожидание начала задач по тенантам

    @property
    def done_share(self) -> float:
        return self.docs_done / self.docs_total if self.docs_total else 1.0


@dataclass(frozen=True)
class RolloutReport:
    phase: str
    blocked: bool
    canary_requests: int
    rolled_back_at_s: float | None
    rollback_time_s: float | None
    decisions: int


@dataclass(frozen=True)
class PeakDayReport:
    summary: OutcomeSummary
    cost: FleetCost
    batch: BatchReport
    rollout: RolloutReport
    peak_replicas: Mapping[str, int]
    scale_ups: int
    prefix_hit_ratio: float
    horizon_s: float

    @property
    def violations(self) -> int:
        return self.summary.violations

    @property
    def cost_per_1000_rub(self) -> float | None:
        served = self.summary.requests - self.summary.shed
        return self.cost.total_rub / served * 1000.0 if served else None


def run_peak_day(
    config: PlatformConfig,
    scenario: PeakDayScenario,
    *,
    catalog: BackendCatalog | None = None,
    seed: int | None = None,
) -> PeakDayReport:
    # TODO: сценарий «пиковый день» на виртуальном времени (ManualClock(0.0); реальных пауз нет).
    #  platform = build_platform(config, scenario, clock=clock, rng=random.Random(config.seed if seed is None else seed), catalog=catalog);
    #  traffic = TrafficGenerator(config, scenario, тот же rng — создайте его один раз и отдайте и платформе, и генератору).
    #  Шагов ceil(horizon_s / tick_s). Шаг i: t0 = i * tick, t1 = t0 + tick.
    #   a) события, срок которых наступил (at_s < t1, каждое один раз): submit_batch для каждой BatchLoad по порядку at_s;
    #      start_rollout(t0, plan), когда rollout.start_s < t1;
    #   b) для каждого traffic.arrivals(t0, t1): outcomes.append(platform.handle(arrival));
    #   c) clock.advance(tick); platform.control(t1); platform.run_batch(t1, tick).
    #  Отчёт: summarize_outcomes(outcomes); price_fleet(platform.usage(horizon), config.prices, horizon, summary.cloud_cost_rub);
    #  BatchReport (eta_s = backlog.drain_time_s(units_remaining, capacity * batch.max_util, interactive_rate), None, если работы нет;
    #  mean_wait_s по тенантам); RolloutReport (rollback_time_s = rollout.rollback_time_s(keep_old_warm=True, cold_start_s=gpu.cold_start_s,
    #  switch_s=rollout.switch_s) только если откат случился); peak_replicas по пулам; scale_ups — сумма; prefix_hit_ratio — доля токенов
    #  промптов, попавших в prefix cache, по всем репликам (0.0 без запросов).
    ...


def render_report(report: PeakDayReport) -> str:
    """Текстовый отчёт «пиковый день» для обсуждения с руководителем (готово)."""
    s, c, b, r = report.summary, report.cost, report.batch, report.rollout
    p95 = "нет данных" if s.p95_latency_s is None else f"{s.p95_latency_s:.1f} с"
    lines = [
        f"Пиковый день: {s.requests} запросов за {report.horizon_s / 3600:.1f} ч",
        f"SLO: {s.in_slo_share:.1%} в срок, p95 {p95}, отказов {s.shed_share:.1%}, облегчённых {s.degraded_share:.1%}",
        f"Перелив в облако: {s.spill_share:.1%} запросов, {c.cloud_rub:.0f} ₽; нарушений политик данных: {s.violations}",
        f"GPU: {c.gpu_hours:.1f} GPU-часов, {c.gpu_rub:.0f} ₽ (за прогрев и drain {c.paid_not_ready_rub:.0f} ₽); итого {c.total_rub:.0f} ₽",
        f"Реплики: пик {dict(report.peak_replicas)}, запусков {report.scale_ups}; prefix cache {report.prefix_hit_ratio:.0%}",
        f"Batch: {b.docs_done}/{b.docs_total} документов ({b.done_share:.0%}), задач {b.jobs_done}",
    ]
    if b.mean_wait_s:
        lines.append("Ожидание batch по тенантам: " + ", ".join(f"{t} {w:.0f} с" for t, w in sorted(b.mean_wait_s.items())))
    rollback = "-" if r.rollback_time_s is None else f"{r.rollback_time_s:.0f} с"
    lines.append(f"Выкатка: {r.phase}, на канарейку ушло {r.canary_requests} запросов, откат за {rollback}")
    return "\n".join(lines)
