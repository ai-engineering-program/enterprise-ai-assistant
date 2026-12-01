from __future__ import annotations

import heapq
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

__all__ = [
    "DEFAULT_QUANTILE",
    "DEFAULT_MAX_SERVERS",
    "QueueSimConfig",
    "QueueSimResult",
    "utilization",
    "erlang_c",
    "mmc_mean_wait",
    "mmc_wait_quantile",
    "mean_queue_length",
    "mg1_mean_wait",
    "mgc_mean_wait_approx",
    "retry_amplification",
    "min_servers_for_wait_slo",
    "sample_service_time",
    "simulate_queue",
]

DEFAULT_QUANTILE = 0.95
DEFAULT_MAX_SERVERS = 10_000

_TOL = 1e-9


def _require_finite(name: str, value: float) -> None:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")


def _require_servers(servers: int) -> None:
    if isinstance(servers, bool) or not isinstance(servers, int) or servers < 1:
        raise ValueError(f"servers must be an integer >= 1, got {servers!r}")


def _check_rates(arrival_rate: float, service_rate: float, servers: int) -> None:
    _require_finite("arrival_rate", arrival_rate)
    _require_finite("service_rate", service_rate)
    _require_servers(servers)
    if arrival_rate < 0:
        raise ValueError("arrival_rate must be >= 0")
    if service_rate <= 0:
        raise ValueError("service_rate must be > 0")


def _check_service(arrival_rate: float, mean_service_s: float, service_cv: float) -> None:
    _require_finite("arrival_rate", arrival_rate)
    _require_finite("mean_service_s", mean_service_s)
    _require_finite("service_cv", service_cv)
    if arrival_rate < 0:
        raise ValueError("arrival_rate must be >= 0")
    if mean_service_s <= 0:
        raise ValueError("mean_service_s must be > 0")
    if service_cv < 0:
        raise ValueError("service_cv must be >= 0")


@dataclass(frozen=True)
class QueueSimConfig:
    arrival_rate: float
    duration_s: float
    workers: int
    mean_service_s: float
    service_cv: float = 1.0
    patience_s: float | None = None
    retry_prob: float = 0.0
    max_retries: int = 3
    retry_delay_s: float = 1.0
    skip_expired: bool = False


@dataclass(frozen=True)
class QueueSimResult:
    users: int
    retries: int
    served_in_time: int
    abandoned: int
    skipped: int
    dead_processed: int
    busy_s: float
    useful_busy_s: float
    dead_busy_s: float
    mean_wait_s: float
    p95_wait_s: float
    max_wait_s: float
    finish_time_s: float

    @property
    def attempts(self) -> int:
        return self.users + self.retries

    @property
    def dead_work_share(self) -> float:
        return self.dead_busy_s / self.busy_s if self.busy_s > 0 else 0.0

    @property
    def in_time_share(self) -> float:
        return self.served_in_time / self.attempts if self.attempts > 0 else 0.0


def utilization(arrival_rate: float, service_rate: float, servers: int) -> float:
    # TODO: _check_rates(...), затем ρ = λ / (c · μ). Значение может быть больше 1
    ...


def erlang_c(servers: int, offered_load: float) -> float:
    # TODO: проверить servers (_require_servers) и offered_load (конечное, >= 0)
    # TODO: offered_load == 0 -> 0.0; offered_load >= servers -> 1.0
    # TODO: Эрланг B по рекуррентной формуле B(0) = 1, B(k) = a·B(k-1) / (k + a·B(k-1)),
    #       затем C = B / (1 - ρ·(1 - B)), где ρ = a / servers
    ...


def mmc_mean_wait(arrival_rate: float, service_rate: float, servers: int) -> float:
    # TODO: _check_rates; λ == 0 -> 0.0; λ >= c·μ -> math.inf
    # TODO: Wq = C(c, λ/μ) / (c·μ - λ)
    ...


def mmc_wait_quantile(arrival_rate: float, service_rate: float, servers: int, quantile: float) -> float:
    # TODO: _check_rates; quantile должен быть конечным и лежать в [0, 1), иначе ValueError
    # TODO: λ == 0 -> 0.0; λ >= c·μ -> math.inf
    # TODO: C <= 1 - quantile -> 0.0; иначе ln(C / (1 - quantile)) / (c·μ - λ)
    ...


def mean_queue_length(arrival_rate: float, service_rate: float, servers: int) -> float:
    # TODO: закон Литтла для очереди: Lq = λ · Wq (при λ == 0 -> 0.0, при перегрузке -> math.inf)
    ...


def mg1_mean_wait(arrival_rate: float, mean_service_s: float, service_cv: float) -> float:
    # TODO: _check_service(...); ρ = λ · E[S]; ρ >= 1 -> math.inf
    # TODO: Поллачек-Хинчин: Wq = ρ / (1 - ρ) · (1 + cv²) / 2 · E[S]
    ...


def mgc_mean_wait_approx(
    arrival_rate: float, mean_service_s: float, servers: int, service_cv: float
) -> float:
    # TODO: _check_service(...); приближение Аллена-Каннина:
    #       Wq(M/G/c) ≈ Wq(M/M/c) · (1 + cv²) / 2, где μ = 1 / mean_service_s
    ...


def retry_amplification(abandon_prob: float, retry_prob: float, max_retries: int) -> float:
    # TODO: проверить аргументы (вероятности в [0, 1], max_retries — целое >= 0), иначе ValueError
    # TODO: x = abandon_prob · retry_prob; ожидаемое число попыток на пользователя —
    #       сумма x^k для k = 0..max_retries (при x == 1 — max_retries + 1)
    ...


def min_servers_for_wait_slo(
    arrival_rate: float,
    mean_service_s: float,
    max_wait_s: float,
    quantile: float = DEFAULT_QUANTILE,
    max_servers: int = DEFAULT_MAX_SERVERS,
) -> int:
    # TODO: проверить аргументы (ValueError); μ = 1 / mean_service_s
    # TODO: перебирать c от floor(λ/μ) + 1 (минимальное устойчивое число, не меньше 1) до max_servers
    #       и вернуть первое c, для которого квантиль ожидания <= max_wait_s (+ _TOL)
    # TODO: не нашлось — ValueError
    ...


def sample_service_time(mean_s: float, cv: float, rng: random.Random) -> float:
    if cv == 0:
        return mean_s
    shape = 1.0 / (cv * cv)
    return rng.gammavariate(shape, mean_s / shape)


def _validate_config(cfg: QueueSimConfig) -> None:
    for name in ("arrival_rate", "duration_s", "mean_service_s", "service_cv", "retry_prob", "retry_delay_s"):
        _require_finite(name, getattr(cfg, name))
    _require_servers(cfg.workers)
    if cfg.arrival_rate < 0 or cfg.duration_s <= 0 or cfg.mean_service_s <= 0:
        raise ValueError("arrival_rate >= 0, duration_s > 0, mean_service_s > 0 required")
    if cfg.service_cv < 0 or cfg.retry_delay_s < 0:
        raise ValueError("service_cv >= 0 and retry_delay_s >= 0 required")
    if not 0.0 <= cfg.retry_prob <= 1.0:
        raise ValueError("retry_prob must be in [0, 1]")
    if isinstance(cfg.max_retries, bool) or not isinstance(cfg.max_retries, int) or cfg.max_retries < 0:
        raise ValueError("max_retries must be an integer >= 0")
    if cfg.patience_s is not None:
        _require_finite("patience_s", cfg.patience_s)
        if cfg.patience_s <= 0:
            raise ValueError("patience_s must be > 0")


def _percentile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    idx = max(0, math.ceil(q * len(sorted_values)) - 1)
    return sorted_values[idx]


def simulate_queue(
    config: QueueSimConfig,
    rng: random.Random | None = None,
    arrivals: Sequence[float] | None = None,
) -> QueueSimResult:
    # TODO: _validate_config(config); rng по умолчанию random.Random(0)
    # TODO: моменты прихода: если arrivals не заданы — пуассоновский поток через rng.expovariate(λ)
    #       на [0, duration_s); иначе отсортированная копия (конечные и >= 0, иначе ValueError)
    # TODO: куча ожидающих запросов (arrival, seq, attempt) и куча моментов освобождения воркеров
    # TODO: брать запрос с наименьшим arrival (FIFO); start = max(время освобождения, arrival);
    #       deadline = arrival + patience (inf, если терпения нет)
    # TODO: skip_expired и start >= deadline -> запрос пропущен без затрат (воркер не занят)
    # TODO: иначе service = sample_service_time(...); finish = start + service; воркер занят до finish;
    #       finish <= deadline -> полезная работа, иначе «мёртвая»
    # TODO: ушедший пользователь (пропущен или мёртвый запрос): если attempt < max_retries, то один
    #       вызов rng.random() < retry_prob -> повтор приходит в deadline + retry_delay_s
    # TODO: собрать QueueSimResult; ожидания считаются только у запросов, которые начали обслуживаться
    ...
