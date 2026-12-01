from __future__ import annotations

import itertools
import math
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from app.reliability.vtime import ManualClock
from app.scaling.job_queue import JobQueue, JobSelector, PendingJob


__all__ = [
    "DEFAULT_CLASS_PRIORITY",
    "Quota",
    "TokenBucket",
    "FairScheduler",
    "Arrival",
    "JobSample",
    "TenantStats",
    "SimReport",
    "jain_index",
    "summarize",
    "simulate",
    "noisy_neighbor_arrivals",
]


# Чем меньше число, тем выше приоритет. Неизвестный класс считается самым низким.
DEFAULT_CLASS_PRIORITY: dict[str, int] = {"interactive": 0, "batch": 1}
MIN_COST_TOKENS = 1.0


def _finite_positive(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} должно быть конечным числом > 0")
    return float(value)


@dataclass(frozen=True)
class Quota:
    """Квота тенанта в токенах: пополнение ``tokens_per_s``, максимальный запас ``burst_tokens``."""

    tokens_per_s: float
    burst_tokens: float

    def __post_init__(self) -> None:
        _finite_positive(self.tokens_per_s, "tokens_per_s")
        _finite_positive(self.burst_tokens, "burst_tokens")


class TokenBucket:
    """Токен-бакет на явном времени: часы не хранит, ``now`` передаёт вызывающий. Стартует полным."""

    def __init__(self, quota: Quota, *, now: float = 0.0) -> None:
        self.quota = quota
        self._level = float(quota.burst_tokens)
        self._updated_at = float(now)

    def available(self, now: float) -> float:
        # TODO: сколько токенов в бакете в момент now, не меняя состояние:
        #   min(burst, level + max(0, now - updated_at) * tokens_per_s); время назад не пополняет бакет
        ...

    def try_consume(self, amount: float, now: float) -> bool:
        # TODO: amount < 0 -> ValueError; если available(now) < amount -> False и состояние не меняется;
        #   иначе списать amount, запомнить now как момент обновления (не раньше прежнего) и вернуть True
        ...


class FairScheduler:
    """Селектор для ``JobQueue``: классы приоритета со старением, WFQ между тенантами в токенах, квоты."""

    def __init__(
        self,
        *,
        weights: Mapping[str, float] | None = None,
        default_weight: float = 1.0,
        class_priority: Mapping[str, int] | None = None,
        aging_s: float | None = None,
        quotas: Mapping[str, Quota] | None = None,
        default_quota: Quota | None = None,
    ) -> None:
        self._weights = {t: _finite_positive(w, f"weight[{t}]") for t, w in (weights or {}).items()}
        self._default_weight = _finite_positive(default_weight, "default_weight")
        self._class_priority = dict(DEFAULT_CLASS_PRIORITY if class_priority is None else class_priority)
        if not self._class_priority:
            raise ValueError("class_priority не должен быть пустым")
        self._lowest = max(self._class_priority.values())
        if aging_s is not None:
            _finite_positive(aging_s, "aging_s")
        self._aging_s = aging_s
        self._quotas = dict(quotas or {})
        self._default_quota = default_quota
        self._buckets: dict[str, TokenBucket] = {}
        self._vservice: dict[str, float] = {}
        self._vtime = 0.0
        self._active: set[str] = set()
        self._served: dict[str, float] = defaultdict(float)

    # --- готовые помощники ---

    def weight(self, tenant: str) -> float:
        return self._weights.get(tenant, self._default_weight)

    def quota_for(self, tenant: str) -> Quota | None:
        return self._quotas.get(tenant, self._default_quota)

    def served_tokens(self) -> dict[str, float]:
        return dict(self._served)

    def virtual_service(self, tenant: str) -> float:
        return self._vservice.get(tenant, 0.0)

    def _bucket(self, tenant: str, now: float) -> TokenBucket | None:
        quota = self.quota_for(tenant)
        if quota is None:
            return None
        if tenant not in self._buckets:
            self._buckets[tenant] = TokenBucket(quota, now=now)
        return self._buckets[tenant]

    @staticmethod
    def _need(job: PendingJob, quota: Quota) -> float:
        return min(float(job.est_tokens), quota.burst_tokens)

    # --- задание ---

    def effective_priority(self, job: PendingJob, now: float) -> int:
        # TODO: базовый приоритет класса (неизвестный класс -> self._lowest);
        #   при aging_s: за каждые полные aging_s ожидания приоритет повышается на 1 (число уменьшается), не ниже 0
        ...

    def select(self, pending: Sequence[PendingJob], now: float) -> str | None:
        # TODO: алгоритм из задания:
        #   1) пусто -> self._active = set(), None
        #   2) тенант, которого не было в self._active (новая очередь), получает
        #      vservice = max(его прежний vservice, self._vtime)
        #   3) «голова» тенанта = задача с минимумом (effective_priority, seq)
        #   4) кандидаты — тенанты, чья голова проходит квоту (self._bucket / self._need); нет кандидатов -> None
        #   5) оставить кандидатов лучшего (минимального) эффективного приоритета
        #   6) выбрать тенанта с минимумом (vservice, seq головы); vtime = его прежний vservice;
        #      vservice += max(est_tokens, MIN_COST_TOKENS) / weight; served += est_tokens; списать квоту
        #   7) self._active = тенанты, у которых после выдачи остались ожидающие задачи; вернуть job_id головы
        ...


def jain_index(values: Sequence[float]) -> float:
    # TODO: (sum x)^2 / (n * sum x^2); пусто или все нули -> 1.0; отрицательное значение -> ValueError
    ...


# --- симуляция «шумного соседа» ---


@dataclass(frozen=True)
class Arrival:
    at: float
    tenant: str
    job_class: str
    est_tokens: int


@dataclass(frozen=True)
class JobSample:
    tenant: str
    job_class: str
    est_tokens: int
    enqueued_at: float
    started_at: float
    finished_at: float

    @property
    def wait_s(self) -> float:
        return self.started_at - self.enqueued_at

    @property
    def service_s(self) -> float:
        return self.finished_at - self.started_at


@dataclass(frozen=True)
class TenantStats:
    tenant: str
    submitted: int
    completed: int
    mean_wait_s: float
    p95_wait_s: float
    max_wait_s: float
    tokens_served: int
    satisfaction: float         # доля спроса (в токенах) к моменту checkpoint, уже обслуженная; 1.0, если спроса не было


@dataclass(frozen=True)
class SimReport:
    by_tenant: dict[str, TenantStats]
    makespan_s: float
    completed: int
    unfinished: int
    jain_index: float


def _percentile(values: Sequence[float], pct: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    rank = (len(ordered) - 1) * pct / 100.0
    low = math.floor(rank)
    high = math.ceil(rank)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def summarize(
    samples: Sequence[JobSample],
    arrivals: Sequence[Arrival],
    *,
    makespan_s: float,
    checkpoint_s: float,
) -> SimReport:
    # TODO: статистика по каждому тенанту из arrivals (по имени, в алфавитном порядке):
    #   submitted, completed, mean/p95 (_percentile)/max ожидания (wait_s) завершённых, tokens_served,
    #   satisfaction = токены задач, завершённых к checkpoint_s / токены спроса (arrivals с at <= checkpoint_s);
    #   спроса нет -> 1.0. jain_index — по satisfaction тенантов со спросом. unfinished = len(arrivals) - len(samples)
    ...


def simulate(
    arrivals: Sequence[Arrival],
    selector: JobSelector,
    *,
    workers: int = 4,
    worker_tokens_per_s: float = 2000.0,
    poll_s: float = 1.0,
    horizon_s: float = 3600.0,
    checkpoint_s: float = 60.0,
) -> SimReport:
    # TODO: дискретно-событийная симуляция поверх настоящего JobQueue на ManualClock (см. задание)
    ...


def noisy_neighbor_arrivals(
    *,
    seed: int = 0,
    victims: int = 5,
    victim_rate_per_s: float = 0.4,
    duration_s: float = 120.0,
    noisy_jobs: int = 60,
    noisy_tokens: int = 10_000,
    victim_tokens: tuple[int, int] = (300, 900),
) -> list[Arrival]:
    rng = random.Random(seed)
    arrivals = [Arrival(0.0, "acme-batch", "interactive", noisy_tokens) for _ in range(noisy_jobs)]
    for i in range(victims):
        t = 0.0
        while True:
            t += rng.expovariate(victim_rate_per_s)
            if t >= duration_s:
                break
            arrivals.append(Arrival(round(t, 3), f"client-{i + 1}", "interactive", rng.randint(*victim_tokens)))
    arrivals.sort(key=lambda a: a.at)
    return arrivals
