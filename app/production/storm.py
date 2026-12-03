from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Mapping, Optional, Protocol, Sequence

from app.production.testkit import (
    FAULT_PROVIDER_ERRORS,
    ROUTE_CLOUD,
    TENANT_ANALYTICS,
    TENANTS,
    TENANT_PROFILES,
    Fault,
    SimRequest,
    SimSystem,
    SystemConfig,
)
from app.scaling.autoscaler import BurstProfile

__all__ = [
    "BREAKER_CLOSED",
    "BREAKER_OPEN",
    "BREAKER_HALF_OPEN",
    "KIND_NEW",
    "KIND_SPILL",
    "KIND_RETRY",
    "KIND_FALLBACK",
    "CLASS_INTERACTIVE",
    "CLASS_BATCH",
    "API_DEADLINE_S",
    "BATCH_DEADLINE_S",
    "RateProfile",
    "TenantSpec",
    "default_tenants",
    "FleetSpec",
    "StormScenario",
    "game_day_2_scenario",
    "surge_profile",
    "expected_calls",
    "RetryPolicy",
    "RetryBudget",
    "CircuitBreaker",
    "BreakerConfig",
    "allocate",
    "spill_amount",
    "desired_replicas",
    "Strategy",
    "UNCOORDINATED",
    "BOUNDED",
    "COORDINATED",
    "LEVERS",
    "run_ablation",
    "SteadyState",
    "steady_state",
    "strategy_from_config",
    "Step",
    "Timeline",
    "simulate",
    "retry_share",
    "amplification",
    "goodput_ratio",
    "replica_seconds",
    "TenantImpact",
    "BlastRadius",
    "blast_radius",
    "recovery_time",
    "StormReport",
    "build_report",
    "compare_strategies",
    "render_comparison",
    "Calibration",
    "calibrate_with_testkit",
]

BREAKER_CLOSED = "closed"
BREAKER_OPEN = "open"
BREAKER_HALF_OPEN = "half_open"

KIND_NEW = "new"            # первая попытка запроса, выбравшего облако
KIND_SPILL = "spill"        # первая попытка запроса, перелитого из локальной очереди (spillover)
KIND_RETRY = "retry"        # повторный вызов провайдера
KIND_FALLBACK = "fallback"  # запрос, отданный локальному флоту после неудачи в облаке

CLASS_INTERACTIVE = "interactive"
CLASS_BATCH = "batch"
API_DEADLINE_S = 30.0       # как api_deadline_s у стенда
BATCH_DEADLINE_S = 120.0    # у аналитиков пакетные задачи: срок длиннее

_EPS = 1e-9


# ============================================================================== сценарий


class RateProfile(Protocol):
    """Любой профиль интенсивности: BurstProfile из app/scaling/autoscaler.py, TrafficProfile, ConstantRate стенда."""

    def rate_at(self, t_s: float) -> float: ...


def surge_profile(base_rps: float = 5.0, factor: float = 3.0, *, start_s: float = 300.0, ramp_s: float = 60.0,
                  hold_s: float = 600.0) -> BurstProfile:
    return BurstProfile(base_rps, base_rps * factor, start_s, ramp_s, hold_s)


@dataclass(frozen=True)
class TenantSpec:
    name: str
    share: float                 # доля в потоке
    local_only: bool = False     # данные не покидают периметр: к провайдеру такой тенант не обращается никогда
    deadline_s: float = API_DEADLINE_S

    @property
    def request_class(self) -> str:
        return CLASS_BATCH if self.deadline_s > 2 * API_DEADLINE_S else CLASS_INTERACTIVE


def default_tenants() -> tuple[TenantSpec, ...]:
    return tuple(
        TenantSpec(t, TENANT_PROFILES[t].traffic_share, TENANT_PROFILES[t].local_only,
                   BATCH_DEADLINE_S if t == TENANT_ANALYTICS else API_DEADLINE_S)
        for t in TENANTS
    )


@dataclass(frozen=True)
class FleetSpec:
    replica_rps: float = 1.0       # сколько запросов в секунду обслуживает одна реплика
    start_replicas: int = 6
    min_replicas: int = 6
    max_replicas: int = 16
    warmup_s: float = 60.0         # реплика заказана -> реплика готова
    target_wait_s: float = 10.0    # ожидание в очереди, которое autoscaler считает нормой
    down_window_s: float = 300.0   # окно стабилизации при уменьшении

    def __post_init__(self) -> None:
        if self.replica_rps <= 0 or self.target_wait_s <= 0:
            raise ValueError("replica_rps and target_wait_s must be > 0")
        if not (1 <= self.min_replicas <= self.start_replicas <= self.max_replicas):
            raise ValueError("need 1 <= min_replicas <= start_replicas <= max_replicas")
        if self.warmup_s < 0 or self.down_window_s < 0:
            raise ValueError("warmup_s and down_window_s must be >= 0")


@dataclass(frozen=True)
class StormScenario:
    profile: RateProfile
    faults: tuple[Fault, ...] = ()
    tenants: tuple[TenantSpec, ...] = field(default_factory=default_tenants)
    fleet: FleetSpec = field(default_factory=FleetSpec)
    cloud_share: float = 0.4           # доля запросов нешифрованных тенантов, которые routing отправляет в облако
    provider_limit_rps: float = 6.5    # лимит провайдера: вызовы сверх него получают 429
    provider_latency_s: float = 3.0
    local_latency_s: float = 2.0
    horizon_s: float = 2400.0
    dt_s: float = 1.0

    def __post_init__(self) -> None:
        if self.dt_s <= 0 or self.horizon_s <= 0:
            raise ValueError("dt_s and horizon_s must be > 0")
        if not (0.0 <= self.cloud_share <= 1.0):
            raise ValueError("cloud_share must be in [0, 1]")
        if self.provider_limit_rps <= 0:
            raise ValueError("provider_limit_rps must be > 0")
        if not self.tenants or abs(sum(t.share for t in self.tenants) - 1.0) > 1e-6:
            raise ValueError("tenant shares must sum to 1")

    @property
    def incident_window(self) -> tuple[float, float]:
        """Окно отказов провайдера: от начала первого до конца последнего. Без отказов — (0, 0)."""
        windows = [(f.start_s, min(f.end_s, self.horizon_s)) for f in self.faults if f.kind == FAULT_PROVIDER_ERRORS]
        if not windows:
            return (0.0, 0.0)
        return (min(w[0] for w in windows), max(w[1] for w in windows))

    def provider_error_rate(self, t_s: float, tenant: str) -> float:
        """Доля вызовов, которые провайдер отвергает независимо от нагрузки (инъекция provider_errors стенда)."""
        ok = 1.0
        for f in self.faults:
            if f.kind == FAULT_PROVIDER_ERRORS and f.active(t_s, tenant):
                ok *= 1.0 - f.intensity
        return 1.0 - ok


def game_day_2_scenario(*, intensity: float = 0.5, factor: float = 3.0, fault_start_s: float = 420.0,
                        fault_end_s: float = 1320.0, **overrides) -> StormScenario:
    """Второй game day: всплеск x3 (300-1320 с) и 429 от провайдера в окне 420-1320 с (15 минут)."""
    return StormScenario(
        profile=surge_profile(5.0, factor, start_s=300.0, ramp_s=60.0, hold_s=960.0),
        faults=(Fault(FAULT_PROVIDER_ERRORS, start_s=fault_start_s, end_s=fault_end_s, intensity=intensity),),
        **overrides,
    )


# ============================================================================== механизмы


def expected_calls(p_fail: float, max_calls: int) -> float:
    """Ожидаемое число вызовов провайдера на один запрос: 1 + p + p^2 + ... (не больше max_calls членов)."""
    # TODO: ValueError, если p_fail вне [0, 1] или max_calls < 1.
    # TODO: сумма геометрической прогрессии sum_{k=0}^{max_calls-1} p_fail^k; при p_fail == 1 — max_calls.
    #       Вызов k+1 происходит только если все k предыдущих провалились
    ...


@dataclass(frozen=True)
class RetryPolicy:
    max_calls: int = 3             # всего вызовов на запрос, включая первый
    base_delay_s: float = 1.0
    factor: float = 2.0
    max_delay_s: float = 30.0
    deadline_aware: bool = False   # не планировать повтор, который закончится после дедлайна пользователя

    def __post_init__(self) -> None:
        if self.max_calls < 1 or self.base_delay_s < 0 or self.factor < 1 or self.max_delay_s < self.base_delay_s:
            raise ValueError("invalid retry policy")

    def delay_s(self, attempt: int) -> float:
        """Пауза перед повтором, если провалилась попытка номер attempt (1 — первая)."""
        # TODO: экспоненциальный backoff base_delay_s * factor ** (attempt - 1), не больше max_delay_s.
        #       attempt < 1 -> ValueError
        ...

    def allows(self, attempt: int, age_s: float, deadline_s: float) -> bool:
        """Можно ли повторять после неудачи попытки attempt, если запросу уже age_s секунд, а дедлайн deadline_s."""
        # TODO: попытки остались (attempt < max_calls); при deadline_aware повтор должен
        #       стартовать строго раньше дедлайна: age_s + delay_s(attempt) < deadline_s
        ...


@dataclass
class RetryBudget:
    """Корзина повторов: на каждый новый запрос в неё падает ratio токенов, повтор тратит токен."""

    ratio: float = 0.1
    burst: float = 20.0
    tokens: float = -1.0           # -1 при создании означает «полная корзина»

    def __post_init__(self) -> None:
        if self.ratio < 0 or self.burst < 0:
            raise ValueError("ratio and burst must be >= 0")
        if self.tokens < 0:
            self.tokens = self.burst

    def accrue(self, requests: float) -> None:
        """Пополнить корзину по числу первых попыток."""
        # TODO: tokens += ratio * requests, но не больше burst; requests < 0 -> ValueError
        ...

    def grant(self, wanted: float) -> float:
        """Сколько из wanted повторов разрешено. Выданное списывается из корзины."""
        # TODO: выдать min(wanted, tokens) и списать; wanted < 0 -> ValueError
        ...


@dataclass(frozen=True)
class BreakerConfig:
    failure_ratio: float = 0.5   # доля неудач в окне, при которой breaker открывается
    min_calls: float = 20.0      # меньше вызовов в окне — статистике не верим
    window_s: float = 10.0
    open_s: float = 30.0         # сколько breaker открыт до пробных вызовов
    probe_calls: float = 2.0     # сколько вызовов за один шаг пропускает half-open


class CircuitBreaker:
    """Circuit breaker на виртуальном времени. Вызовы и неудачи приходят пачками: record(t, calls, failures)."""

    def __init__(self, config: BreakerConfig = BreakerConfig()) -> None:
        self.config = config
        self._window: deque[tuple[float, float, float]] = deque()
        self._opened_at: Optional[float] = None
        self.opened_count = 0

    def state(self, t_s: float) -> str:
        """closed, open (первые open_s после открытия) или half_open (после этого, пока пробы не закроют breaker)."""
        # TODO: _opened_at None -> closed; t_s < _opened_at + open_s -> open; иначе half_open
        ...

    def allowed_calls(self, t_s: float, wanted: float) -> float:
        """Сколько из wanted вызовов можно отправить провайдеру в момент t_s."""
        # TODO: closed -> wanted; open -> 0; half_open -> min(wanted, probe_calls)
        ...

    def record(self, t_s: float, calls: float, failures: float) -> None:
        """Учесть пачку вызовов, отправленных на шаге t_s (failures <= calls)."""
        # TODO: calls <= 0 -> ничего не делать; failures вне [0, calls] -> ValueError.
        # TODO: state == half_open: failures/calls >= failure_ratio -> снова открыть (_opened_at = t_s,
        #       opened_count += 1, окно очистить), иначе закрыть (_opened_at = None, окно очистить).
        # TODO: state == open: пачку игнорировать.
        # TODO: state == closed: добавить пачку в окно, выбросить записи старше window_s (время <= t_s - window_s);
        #       если в окне вызовов >= min_calls и failures/calls >= failure_ratio — открыть (как выше)
        ...

    def _open(self, t_s: float) -> None:
        self._opened_at = t_s
        self.opened_count += 1
        self._window.clear()


def allocate(capacity: float, first: float, retry: float, *, priority_new: bool) -> tuple[float, float]:
    """Распределить ёмкость между первыми попытками и повторами. Возвращает (принято_первых, принято_повторов)."""
    # TODO: отрицательные аргументы -> ValueError. Если first + retry <= capacity — принять всё.
    # TODO: иначе priority_new=True: первые попытки идут первыми (min(first, capacity)), повторы получают остаток;
    #       priority_new=False: ёмкость делится пропорционально спросу (одинаковая доля принятых у обоих)
    ...


def spill_amount(local_wait_s: float, candidates: float, *, threshold_s: float, breaker_state: str,
                 follow_breaker: bool) -> float:
    """Сколько из candidates (нового локального трафика без local_only) перелить провайдеру на этом шаге."""
    # TODO: local_wait_s <= threshold_s -> 0 (локальная очередь справляется).
    # TODO: follow_breaker и breaker_state != closed -> 0: провайдер болен, лить в него нельзя.
    # TODO: иначе доля = min(1, (local_wait_s - threshold_s) / threshold_s); вернуть candidates * доля
    #       (threshold_s <= 0 -> ValueError)
    ...


def desired_replicas(queue: float, inflow_rps: float, fleet: FleetSpec) -> int:
    """Сколько реплик нужно, чтобы обслужить приток и вычерпать очередь за target_wait_s."""
    # TODO: нужная ёмкость = inflow_rps + queue / target_wait_s; реплик = ceil(ёмкость / replica_rps),
    #       но в пределах [min_replicas, max_replicas]. Отрицательные queue/inflow_rps -> ValueError.
    #       Погрешность округления: ceil(x - 1e-9)
    ...


# ============================================================================== стратегии


@dataclass(frozen=True)
class Strategy:
    name: str
    retry: RetryPolicy = RetryPolicy()
    retry_budget_ratio: Optional[float] = None   # None — повторов без лимита
    retry_budget_burst: float = 20.0
    priority_new: bool = False                   # новый трафик впереди повторов (у провайдера и в локальной очереди)
    breaker: Optional[BreakerConfig] = None
    spill_wait_s: Optional[float] = 5.0          # порог ожидания, после которого льём в облако; None — spillover выключен
    spill_follows_breaker: bool = False
    drop_expired: bool = False                   # не обслуживать запросы, чей дедлайн прошёл
    fallback_local: bool = True                  # после неудачи в облаке отдать запрос локальному флоту
    autoscale_counts_retries: bool = True        # считать повторы в сигнале autoscaler


# Стратегия «как нашли на game day»: вызовы и backoff — из staging_as_found() (3 * 3 * 3 = 27 вызовов на запрос).
# Повторы без лимита, FIFO везде, spillover не смотрит на провайдера, autoscaler считает повторы в очереди.
UNCOORDINATED = Strategy(name="без координации", retry=RetryPolicy(max_calls=27, base_delay_s=0.4))

# Те же механизмы, но каждый слой «правильный»: один владелец retry на 3 вызова (после урока 1.1). Всё остальное — как выше.
BOUNDED = Strategy(name="3 вызова, без координации", retry=RetryPolicy(max_calls=3))

COORDINATED = Strategy(
    name="координация",
    retry=RetryPolicy(max_calls=3, deadline_aware=True),
    retry_budget_ratio=0.1,
    priority_new=True,
    breaker=BreakerConfig(),
    spill_follows_breaker=True,
    drop_expired=True,
    autoscale_counts_retries=False,
)


def strategy_from_config(config: SystemConfig, *, name: str = "из конфигурации") -> Strategy:
    """Некоординированная стратегия, вызовы и backoff которой взяты из SystemConfig стенда.

    Число вызовов на запрос — произведение попыток слоёв, если структурный retry срабатывает на ошибках провайдера
    (staging: 3 * 3 * 3 = 27, на стенде видно max llm_calls = 27), иначе — только reliability_attempts."""
    cascade = config.structured_retry_on_errors
    calls = (config.routing_attempts * config.structured_attempts * config.reliability_attempts
             if cascade else config.reliability_attempts)
    return Strategy(name=name, retry=RetryPolicy(max_calls=max(1, calls), base_delay_s=config.retry_backoff_s))


# По одному рычагу координации поверх UNCOORDINATED (для разбора: что даёт каждый и что бывает от одного из них).
LEVERS: dict[str, dict] = {
    "лимит повторов": {"retry_budget_ratio": 0.1, "autoscale_counts_retries": False},
    "приоритет нового": {"priority_new": True},
    "срок запроса": {"drop_expired": True, "retry": RetryPolicy(max_calls=27, base_delay_s=0.4, deadline_aware=True)},
    "breaker + spillover": {"breaker": BreakerConfig(), "spill_follows_breaker": True},
    "3 вызова": {"retry": RetryPolicy(max_calls=3)},
}


def run_ablation(scenario: StormScenario, base: Strategy = UNCOORDINATED,
                 levers: Mapping[str, Mapping] = LEVERS) -> dict[str, StormReport]:
    """Прогнать базу и базу с каждым рычагом по отдельности."""
    out = {base.name: build_report(simulate(scenario, base))}
    for name, change in levers.items():
        out[name] = build_report(simulate(scenario, replace(base, name=name, **change)))
    return out


@dataclass(frozen=True)
class SteadyState:
    failure: float        # доля вызовов провайдера, которые заканчиваются неудачей
    amplification: float  # вызовов провайдера на один запрос
    retry_share: float    # доля повторов среди вызовов
    offered_rps: float    # вызовов в секунду, которые клиенты предъявляют провайдеру
    converged: bool


def steady_state(first_rps: float, limit_rps: float, p_fault: float, max_calls: int, *, start_failure: float = 0.0,
                 iterations: int = 500, tol: float = 1e-9) -> SteadyState:
    """Установившаяся доля неудач при положительной обратной связи «неудачи -> повторы -> перегрузка -> неудачи».

    Модель без очередей: первые попытки идут потоком first_rps, провайдер принимает limit_rps вызовов в секунду
    и ещё случайно отвергает долю p_fault принятых. Если доля неудач f, вызовов на запрос expected_calls(f, max_calls),
    предъявленная нагрузка D = first_rps * expected_calls(f, max_calls), принято min(1, limit_rps / D) от D,
    а успешна доля (1 - p_fault) от принятого: f_next = 1 - (1 - p_fault) * min(1, limit_rps / D)."""
    # TODO: ValueError, если first_rps <= 0, limit_rps <= 0, p_fault вне [0, 1], start_failure вне [0, 1].
    # TODO: итерировать f = start_failure -> f_next по формуле выше (не больше iterations шагов), пока |f_next - f| > tol.
    #       Вернуть SteadyState: failure = f, amplification = expected_calls(f, max_calls),
    #       retry_share = 1 - 1 / amplification, offered_rps = first_rps * amplification,
    #       converged = сошлось ли за iterations шагов
    ...


# ============================================================================== симулятор (готов)


@dataclass(frozen=True)
class Step:
    t_s: float
    arrived: Mapping[str, float]       # новые запросы по тенантам
    good: Mapping[str, float]          # закончились успешно в пределах дедлайна
    late: Mapping[str, float]          # обслужены, но пользователь уже не ждал
    failed: Mapping[str, float]        # провал: повторы и запасной путь исчерпаны
    expired: Mapping[str, float]       # сняты с обслуживания по дедлайну (работа не потрачена)
    calls_first: float                 # вызовы провайдера: первые попытки (new + spill)
    calls_retry: float                 # вызовы провайдера: повторы
    calls_ok: float
    calls_429: float                   # отвергнуты (лимит провайдера или инъекция)
    queue: float                       # локальная очередь, запросов
    pending_retries: float             # повторы, ждущие backoff
    replicas: int                      # готовые реплики
    replicas_ordered: int              # готовые + запускаемые (за них платим)
    breaker: str


@dataclass(frozen=True)
class Timeline:
    scenario: StormScenario
    strategy: Strategy
    steps: tuple[Step, ...]

    def window(self, t0_s: float, t1_s: float) -> tuple[Step, ...]:
        return tuple(s for s in self.steps if t0_s <= s.t_s < t1_s)


@dataclass
class _Cohort:
    tenant: str
    born: float
    amount: float
    kind: str
    attempt: int = 1


def simulate(scenario: StormScenario, strategy: Strategy) -> Timeline:
    """Дискретная симуляция на виртуальном времени (без asyncio и без случайности: поток описывается долями)."""
    dt, fleet = scenario.dt_s, scenario.fleet
    pol = strategy.retry
    spec = {t.name: t for t in scenario.tenants}
    breaker = CircuitBreaker(strategy.breaker) if strategy.breaker is not None else None
    budget = (RetryBudget(strategy.retry_budget_ratio, strategy.retry_budget_burst)
              if strategy.retry_budget_ratio is not None else None)
    q_hi: deque[_Cohort] = deque()
    q_lo: deque[_Cohort] = deque()
    queue_total = 0.0
    sched: dict[int, list[_Cohort]] = {}
    pending = 0.0
    ready, ordered = fleet.start_replicas, []   # ordered: [(ready_at_s, n)]
    recs: deque[tuple[float, int]] = deque()
    steps: list[Step] = []
    n_steps = int(math.ceil(scenario.horizon_s / dt - _EPS))
    names = tuple(spec)

    for i in range(n_steps):
        t = i * dt
        good = dict.fromkeys(names, 0.0)
        late = dict.fromkeys(names, 0.0)
        failed = dict.fromkeys(names, 0.0)
        expired = dict.fromkeys(names, 0.0)
        arrived = dict.fromkeys(names, 0.0)
        # реплики, дозревшие к этому шагу
        still = []
        for ready_at, n in ordered:
            if ready_at <= t + _EPS:
                ready += n
            else:
                still.append((ready_at, n))
        ordered = still
        capacity_local = ready * fleet.replica_rps
        wait_est = queue_total / capacity_local if capacity_local > 0 else math.inf
        bstate = breaker.state(t) if breaker is not None else BREAKER_CLOSED

        local_new: list[_Cohort] = []
        first: list[_Cohort] = []
        rate = max(0.0, scenario.profile.rate_at(t))
        for name in names:
            ten = spec[name]
            amount = rate * dt * ten.share
            arrived[name] = amount
            if ten.local_only:
                local_new.append(_Cohort(name, t, amount, KIND_NEW))
                continue
            cloud = amount * scenario.cloud_share
            first.append(_Cohort(name, t, cloud, KIND_NEW))
            local_new.append(_Cohort(name, t, amount - cloud, KIND_NEW))
        # spillover: часть нового локального трафика (кроме local_only) уходит провайдеру
        if strategy.spill_wait_s is not None:
            cands = sum(c.amount for c in local_new if not spec[c.tenant].local_only)
            spilled = spill_amount(wait_est, cands, threshold_s=strategy.spill_wait_s, breaker_state=bstate,
                                   follow_breaker=strategy.spill_follows_breaker)
            if spilled > _EPS and cands > _EPS:
                share = min(1.0, spilled / cands)
                for c in local_new:
                    if not spec[c.tenant].local_only and c.amount > 0:
                        moved = c.amount * share
                        c.amount -= moved
                        first.append(_Cohort(c.tenant, c.born, moved, KIND_SPILL))
        retries = sched.pop(i, [])
        pending -= sum(c.amount for c in retries)
        f_amt = sum(c.amount for c in first)
        r_amt = sum(c.amount for c in retries)
        # breaker, затем лимит провайдера
        allowed = breaker.allowed_calls(t, f_amt + r_amt) if breaker is not None else f_amt + r_amt
        s_first, s_retry = allocate(allowed, f_amt, r_amt, priority_new=strategy.priority_new)
        a_first, a_retry = allocate(scenario.provider_limit_rps * dt, s_first, s_retry,
                                    priority_new=strategy.priority_new)
        sent_frac = {KIND_NEW: s_first / f_amt if f_amt > _EPS else 0.0, KIND_RETRY: s_retry / r_amt if r_amt > _EPS else 0.0}
        acc_frac = {KIND_NEW: a_first / s_first if s_first > _EPS else 0.0, KIND_RETRY: a_retry / s_retry if s_retry > _EPS else 0.0}
        if budget is not None:
            budget.accrue(s_first)
        ok_total = 0.0
        to_fallback: list[_Cohort] = []
        new_retries: list[_Cohort] = []
        for c in first + retries:
            fam = KIND_RETRY if c.kind == KIND_RETRY else KIND_NEW
            sent = c.amount * sent_frac[fam]
            blocked = c.amount - sent
            ok = sent * acc_frac[fam] * (1.0 - scenario.provider_error_rate(t, c.tenant))
            bad = sent - ok
            ok_total += ok
            deadline = spec[c.tenant].deadline_s
            if ok > _EPS:
                if t + scenario.provider_latency_s - c.born <= deadline + _EPS:
                    good[c.tenant] += ok
                else:
                    late[c.tenant] += ok
            gave_up = blocked
            if bad > _EPS:
                age = t - c.born
                if pol.allows(c.attempt, age, deadline):
                    granted = budget.grant(bad) if budget is not None else bad
                    if granted > _EPS:
                        new_retries.append(_Cohort(c.tenant, c.born, granted, KIND_RETRY, c.attempt + 1))
                    gave_up += bad - granted
                else:
                    gave_up += bad
            if gave_up > _EPS:
                to_fallback.append(_Cohort(c.tenant, c.born, gave_up, KIND_FALLBACK))
        sent_total = s_first + s_retry
        if breaker is not None:
            breaker.record(t, sent_total, max(0.0, sent_total - ok_total))
        for c in new_retries:
            due = max(i + 1, int(math.ceil((t + pol.delay_s(c.attempt - 1)) / dt - _EPS)))
            sched.setdefault(due, []).append(c)
            pending += c.amount
        # запасной путь: локальный флот
        local_in = 0.0
        for c in to_fallback:
            if not strategy.fallback_local:
                failed[c.tenant] += c.amount
            elif strategy.drop_expired and t - c.born > spec[c.tenant].deadline_s:
                expired[c.tenant] += c.amount
            else:
                (q_lo if strategy.priority_new else q_hi).append(c)
                queue_total += c.amount
                local_in += c.amount
        for c in local_new:
            if c.amount > _EPS:
                q_hi.append(c)
                queue_total += c.amount
                local_in += c.amount
        # обслуживание локальной очереди
        cap = capacity_local * dt
        for dq in (q_hi, q_lo):
            while dq and cap > _EPS:
                c = dq[0]
                if strategy.drop_expired and t - c.born > spec[c.tenant].deadline_s:
                    expired[c.tenant] += c.amount
                    queue_total -= c.amount
                    dq.popleft()
                    continue
                take = min(c.amount, cap)
                if t + scenario.local_latency_s - c.born <= spec[c.tenant].deadline_s + _EPS:
                    good[c.tenant] += take
                else:
                    late[c.tenant] += take
                c.amount -= take
                cap -= take
                queue_total -= take
                if c.amount <= _EPS:
                    queue_total -= c.amount
                    dq.popleft()
        if strategy.drop_expired:   # протухшие в начале очередей не должны раздувать сигнал autoscaler
            for dq in (q_hi, q_lo):
                while dq and t - dq[0].born > spec[dq[0].tenant].deadline_s:
                    expired[dq[0].tenant] += dq[0].amount
                    queue_total -= dq[0].amount
                    dq.popleft()
        queue_total = max(0.0, queue_total)
        # autoscaler
        sig_queue = queue_total + (max(0.0, pending) if strategy.autoscale_counts_retries else 0.0)
        sig_inflow = (local_in + (r_amt if strategy.autoscale_counts_retries else 0.0)) / dt
        want = desired_replicas(sig_queue, sig_inflow, fleet)
        recs.append((t, want))
        while recs and recs[0][0] <= t - fleet.down_window_s:
            recs.popleft()
        in_flight = ready + sum(n for _, n in ordered)
        if want > in_flight:
            ordered.append((t + fleet.warmup_s, want - in_flight))
        else:
            floor = max(w for _, w in recs)
            if floor < ready:
                ready = max(fleet.min_replicas, floor)
        steps.append(Step(
            t_s=t, arrived=arrived, good=good, late=late, failed=failed, expired=expired,
            calls_first=s_first, calls_retry=s_retry, calls_ok=ok_total, calls_429=max(0.0, sent_total - ok_total),
            queue=queue_total, pending_retries=max(0.0, pending), replicas=ready,
            replicas_ordered=ready + sum(n for _, n in ordered), breaker=bstate,
        ))
    return Timeline(scenario, strategy, tuple(steps))


# ============================================================================== измерения


def retry_share(timeline: Timeline, t0_s: float, t1_s: float) -> float:
    """Доля повторов среди вызовов провайдера в окне [t0_s, t1_s). Вызовов не было — 0.0."""
    # TODO: sum(calls_retry) / sum(calls_first + calls_retry) по шагам окна (timeline.window)
    ...


def amplification(timeline: Timeline, t0_s: float, t1_s: float) -> float:
    """Во сколько раз вызовов провайдера больше, чем первых попыток. Первых попыток не было — 1.0."""
    # TODO: sum(calls_first + calls_retry) / sum(calls_first) по окну
    ...


def goodput_ratio(timeline: Timeline, t0_s: float, t1_s: float, *, tenants: Optional[Sequence[str]] = None) -> float:
    """Полезная работа: ответы в пределах дедлайна на единицу пришедших запросов. Запросов не было — 1.0."""
    # TODO: sum(good) / sum(arrived) по окну; tenants=None — все тенанты, иначе только перечисленные
    ...


def replica_seconds(timeline: Timeline, t0_s: float, t1_s: float) -> float:
    """Сколько реплико-секунд оплачено в окне (готовые и запускаемые)."""
    # TODO: sum(replicas_ordered * dt_s) по окну
    ...


@dataclass(frozen=True)
class TenantImpact:
    tenant: str
    request_class: str
    arrived: float
    good: float
    late: float
    failed: float
    expired: float
    success_ratio: float
    affected: bool


@dataclass(frozen=True)
class BlastRadius:
    window: tuple[float, float]
    slo: float
    tenants: tuple[TenantImpact, ...]

    @property
    def affected(self) -> tuple[str, ...]:
        return tuple(t.tenant for t in self.tenants if t.affected)

    @property
    def traffic_share_affected(self) -> float:
        total = sum(t.arrived for t in self.tenants)
        return sum(t.arrived for t in self.tenants if t.affected) / total if total > _EPS else 0.0

    @property
    def by_class(self) -> dict[str, float]:
        out: dict[str, list[float]] = {}
        for t in self.tenants:
            a = out.setdefault(t.request_class, [0.0, 0.0])
            a[0] += t.arrived
            a[1] += t.good
        return {k: (v[1] / v[0] if v[0] > _EPS else 1.0) for k, v in out.items()}

    def impact(self, tenant: str) -> TenantImpact:
        return next(t for t in self.tenants if t.tenant == tenant)


def blast_radius(timeline: Timeline, t0_s: float, t1_s: float, *, slo: float = 0.95) -> BlastRadius:
    """Кто пострадал в окне: по каждому тенанту пришло/успешно/опоздало/провалилось/снято и доля успешных."""
    # TODO: по тенантам сценария (порядок timeline.scenario.tenants) просуммировать по окну arrived, good, late,
    #       failed, expired. success_ratio = good / arrived (arrived == 0 -> 1.0); affected = success_ratio < slo.
    #       request_class берётся из TenantSpec. Вернуть BlastRadius((t0_s, t1_s), slo, impacts)
    ...


def recovery_time(timeline: Timeline, incident_end_s: float, *, max_retry_share: float = 0.1,
                  min_goodput: float = 0.95, hold_s: float = 60.0) -> Optional[float]:
    """Через сколько секунд после конца отказа система вернулась в норму и продержалась hold_s. None — не вернулась."""
    # TODO: перебрать моменты t = шаги таймлайна с t >= incident_end_s по возрастанию. Норма на [t, t + hold_s):
    #       retry_share <= max_retry_share и goodput_ratio >= min_goodput. Окно должно целиком лежать внутри
    #       горизонта (t + hold_s <= конец последнего шага). Вернуть t - incident_end_s для первого такого t,
    #       нет такого — None
    ...


@dataclass(frozen=True)
class StormReport:
    strategy: str
    peak_retry_share: float          # максимум по скользящему окну 60 с за время инцидента и 12 минут после него
    retry_share_12min: float         # доля повторов через 12 минут после начала отказа (окно 60 с)
    amplification_peak: float
    goodput_incident: float          # в окне инцидента [start, end)
    goodput_after: float             # через 5 минут после конца отказа (окно 5 минут)
    blast: BlastRadius               # окно: от начала отказа до конца горизонта
    recovery_s: Optional[float]
    replica_seconds: float
    peak_replicas: int
    breaker_opened_s: float          # сколько секунд breaker был не closed


def build_report(timeline: Timeline) -> StormReport:
    """Сводка сценария (готова): использует измерения выше."""
    sc = timeline.scenario
    start, end = sc.incident_window
    horizon = timeline.steps[-1].t_s + sc.dt_s
    shares, amps = [], []
    t = start
    while t + 60.0 <= min(end + 720.0, horizon) + _EPS:
        shares.append(retry_share(timeline, t, t + 60.0))
        amps.append(amplification(timeline, t, t + 60.0))
        t += 30.0
    return StormReport(
        strategy=timeline.strategy.name,
        peak_retry_share=max(shares, default=0.0),
        retry_share_12min=retry_share(timeline, start + 660.0, start + 720.0),
        amplification_peak=max(amps, default=1.0),
        goodput_incident=goodput_ratio(timeline, start, end),
        goodput_after=goodput_ratio(timeline, end, min(end + 300.0, horizon)),
        blast=blast_radius(timeline, start, horizon),
        recovery_s=recovery_time(timeline, end),
        replica_seconds=replica_seconds(timeline, 0.0, horizon),
        peak_replicas=max(s.replicas_ordered for s in timeline.steps),
        breaker_opened_s=sum(sc.dt_s for s in timeline.steps if s.breaker != BREAKER_CLOSED),
    )


def compare_strategies(scenario: StormScenario, strategies: Sequence[Strategy] = (UNCOORDINATED, COORDINATED)
                       ) -> dict[str, StormReport]:
    return {s.name: build_report(simulate(scenario, s)) for s in strategies}


def render_comparison(reports: Mapping[str, StormReport]) -> str:
    rows = ["стратегия | повторы пик | повторы на 12-й мин | goodput в инциденте | восстановление, с | пострадали"]
    for r in reports.values():
        rec = "нет" if r.recovery_s is None else f"{r.recovery_s:.0f}"
        rows.append(f"{r.strategy} | {r.peak_retry_share:.0%} | {r.retry_share_12min:.0%} | "
                    f"{r.goodput_incident:.0%} | {rec} | {', '.join(r.blast.affected) or '-'}")
    return "\n".join(rows)


# ============================================================================== связь со стендом (готово)


@dataclass(frozen=True)
class Calibration:
    intensity: float
    cloud_requests: int
    calls_per_request_healthy: float
    calls_per_request_faulty: float
    extra_calls_stand: float        # на стенде: лишние вызовы на облачный запрос из-за отказа
    extra_calls_model: float        # по формуле expected_calls(p, max_calls) - 1


def calibrate_with_testkit(config: SystemConfig, intensity: float, requests: Sequence[SimRequest], *, seed: int = 0,
                           max_calls: Optional[int] = None) -> Calibration:
    """Сверить параметрическую модель повторов со стендом: прогон тех же запросов без отказа и с provider_errors."""
    healthy = SimSystem(config, seed=seed, record_traces=False)
    faulty = SimSystem(config, faults=[Fault(FAULT_PROVIDER_ERRORS, intensity=intensity)], seed=seed,
                       record_traces=False)
    calls0 = calls1 = n = 0
    for r in requests:
        a = healthy.handle(r)
        if a.route != ROUTE_CLOUD:
            continue
        b = faulty.handle(r)
        calls0 += a.llm_calls
        calls1 += b.llm_calls
        n += 1
    cap = max_calls if max_calls is not None else strategy_from_config(config).retry.max_calls
    n = max(n, 1)
    return Calibration(intensity, n, calls0 / n, calls1 / n, (calls1 - calls0) / n, expected_calls(intensity, cap) - 1.0)
