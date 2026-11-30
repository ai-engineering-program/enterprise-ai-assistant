from __future__ import annotations

import math
import random
from bisect import bisect_left
from collections import OrderedDict
from dataclasses import dataclass
from itertools import accumulate
from typing import Callable, Sequence


__all__ = [
    "SECONDS_PER_MONTH",
    "CacheScenario",
    "SavingsBreakdown",
    "LogEntry",
    "ShadowResult",
    "ShadowEstimate",
    "saved_cost_per_hit_rub",
    "net_savings",
    "breakeven_hit_rate",
    "breakeven_volume",
    "generate_zipf_log",
    "repeat_ceiling",
    "simulate_cache",
    "hit_rate_by_ttl",
    "estimate_from_shadow",
]

SECONDS_PER_MONTH = 30 * 24 * 3600

# Как в app/structured/retry.py и app/economics/token_ledger.py:
# функция (модель, входные токены, выходные токены) -> стоимость в рублях.
# Для реальных цен используйте адаптер calculator_cost_fn из app/structured/retry.py.
CostFn = Callable[[str, int, int], float]


@dataclass(frozen=True)
class CacheScenario:
    """Месячный сценарий кеша: что он экономит и сколько стоит."""

    requests_per_month: int
    hit_rate: float                              # доля попаданий, 0..1
    saved_cost_per_hit_rub: float                # сколько стоил бы запрос без кеша
    infra_rub_month: float                       # Redis/хранилище/мониторинг, ₽ в месяц
    embedding_cost_per_request_rub: float = 0.0  # семантический кеш: эмбеддинг на КАЖДЫЙ запрос
    false_hit_share: float = 0.0                 # доля ложных среди попаданий, 0..1
    false_hit_cost_rub: float = 0.0              # цена одной ошибки: исправление, эскалация, ущерб

    def __post_init__(self) -> None:
        # Проверки уже готовы: неверный сценарий не должен давать красивую цифру.
        if self.requests_per_month < 0:
            raise ValueError("requests_per_month must be >= 0")
        for name in ("hit_rate", "false_hit_share"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        for name in (
            "saved_cost_per_hit_rub",
            "infra_rub_month",
            "embedding_cost_per_request_rub",
            "false_hit_cost_rub",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")


@dataclass(frozen=True)
class SavingsBreakdown:
    gross_saving_rub: float   # попадания x сэкономленная стоимость
    infra_rub: float
    embedding_rub: float
    false_hit_loss_rub: float
    net_rub: float            # gross - infra - embedding - false_hit_loss


@dataclass(frozen=True)
class LogEntry:
    """Строка shadow-лога: в лог пишется только ключ и время, ответ не хранится."""

    key: str
    timestamp: float  # секунды


@dataclass(frozen=True)
class ShadowResult:
    requests: int
    hits: int
    misses: int
    expired: int      # промахи, где запись была, но TTL истёк
    evictions: int    # записи, вытесненные из-за размера
    hit_rate: float


@dataclass(frozen=True)
class ShadowEstimate:
    result: ShadowResult
    scenario: CacheScenario
    breakdown: SavingsBreakdown
    breakeven_hit_rate: float | None
    pays_off: bool


def saved_cost_per_hit_rub(cost_fn: CostFn, model: str, input_tokens: int, output_tokens: int) -> float:
    # TODO: попадание экономит ровно одну генерацию — вернуть cost_fn(model, input_tokens, output_tokens)
    # TODO: отрицательные токены -> ValueError
    ...


def net_savings(scenario: CacheScenario) -> SavingsBreakdown:
    # TODO: gross = requests * hit_rate * saved_cost_per_hit_rub
    # TODO: infra = infra_rub_month
    # TODO: embedding = requests * embedding_cost_per_request_rub  (на ВСЕ запросы, не только на промахи)
    # TODO: false_hit_loss = requests * hit_rate * false_hit_share * false_hit_cost_rub
    # TODO: net = gross - infra - embedding - false_hit_loss; округление не нужно
    ...


def breakeven_hit_rate(
    *,
    requests_per_month: int,
    saved_cost_per_hit_rub: float,
    infra_rub_month: float,
    embedding_cost_per_request_rub: float = 0.0,
    false_hit_share: float = 0.0,
    false_hit_cost_rub: float = 0.0,
) -> float | None:
    # TODO: net = 0  =>  hit_rate = (infra + N * embedding) / (N * (saved - false_hit_share * false_hit_cost))
    # TODO: если N == 0 или выгода от одного попадания (saved - false_hit_share * false_hit_cost) <= 0 —
    #       кеш не окупится ни при каком hit rate: вернуть None
    # TODO: значение > 1 возвращайте как есть: это честный ответ «при таком объёме не окупится никогда»
    ...


def breakeven_volume(
    *,
    hit_rate: float,
    saved_cost_per_hit_rub: float,
    infra_rub_month: float,
    embedding_cost_per_request_rub: float = 0.0,
    false_hit_share: float = 0.0,
    false_hit_cost_rub: float = 0.0,
) -> int | None:
    # TODO: net = 0  =>  N = infra / (hit_rate * (saved - false_hit_share * false_hit_cost) - embedding)
    # TODO: если знаменатель <= 0 — вернуть None (с ростом объёма кеш не выходит в плюс)
    # TODO: результат округлить ВВЕРХ до целого запроса (math.ceil)
    ...


def generate_zipf_log(
    n_requests: int,
    n_keys: int,
    *,
    exponent: float = 1.0,
    seed: int = 0,
    duration_s: float = 86_400.0,
    key_prefix: str = "q",
) -> list[LogEntry]:
    # TODO: ключи f"{key_prefix}{rank}" для rank = 1..n_keys; вероятность ключа ~ 1 / rank ** exponent
    # TODO: ВСЕ случайные числа — только из random.Random(seed) (никакого глобального random):
    #       одинаковый seed обязан давать побайтно одинаковый лог
    # TODO: кумулятивные веса через itertools.accumulate, выбор ключа — bisect_left по rng.random() * total
    # TODO: метки времени равномерные: i * duration_s / n_requests для i = 0..n_requests-1
    # TODO: n_requests < 1, n_keys < 1, exponent < 0 или duration_s <= 0 -> ValueError
    ...


def repeat_ceiling(log: Sequence[LogEntry]) -> float:
    # TODO: потолок hit rate при бесконечном кеше и бесконечном TTL:
    #       доля запросов, ключ которых уже встречался раньше = (N - уникальных ключей) / N
    # TODO: пустой лог -> ValueError
    ...


def simulate_cache(
    log: Sequence[LogEntry],
    *,
    capacity: int,
    ttl_s: float | None,
) -> ShadowResult:
    # TODO: лог должен быть упорядочен по времени, иначе ValueError; capacity < 1 или ttl_s <= 0 -> ValueError
    # TODO: кеш — OrderedDict key -> время записи, вытеснение LRU при превышении capacity (evictions += 1)
    # TODO: запись есть и (ttl_s is None или timestamp - записано < ttl_s) -> hit, ключ становится «самым свежим»
    #       по использованию, но время записи НЕ обновляется (TTL считается от записи)
    # TODO: запись есть, но TTL истёк -> miss и expired += 1; ключа нет -> miss
    # TODO: при miss ключ записывается заново (время записи = timestamp запроса)
    # TODO: hit_rate = hits / requests; пустой лог -> ValueError
    ...


def hit_rate_by_ttl(
    log: Sequence[LogEntry],
    *,
    capacity: int,
    ttls: Sequence[float | None],
) -> dict[float | None, float]:
    # TODO: для каждого TTL прогнать simulate_cache и вернуть {ttl: hit_rate} в порядке ttls
    ...


def estimate_from_shadow(
    log: Sequence[LogEntry],
    *,
    capacity: int,
    ttl_s: float | None,
    saved_cost_per_hit_rub: float,
    infra_rub_month: float,
    embedding_cost_per_request_rub: float = 0.0,
    false_hit_share: float = 0.0,
    false_hit_cost_rub: float = 0.0,
    requests_per_month: int | None = None,
) -> ShadowEstimate:
    # TODO: result = simulate_cache(log, capacity=..., ttl_s=...) — реального хранилища нет
    # TODO: requests_per_month, если не задан, экстраполировать по логу:
    #       round(len(log) / длительность_лога_с * SECONDS_PER_MONTH); при нулевой длительности — len(log)
    # TODO: scenario = CacheScenario(... hit_rate=result.hit_rate ...), breakdown = net_savings(scenario)
    # TODO: breakeven_hit_rate посчитать для того же объёма; pays_off = breakdown.net_rub > 0
    ...
