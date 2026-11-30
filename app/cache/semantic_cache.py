from __future__ import annotations

import math
import re
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Callable, Protocol

__all__ = [
    "Embedder",
    "normalize_query",
    "cosine_similarity",
    "CachedEmbedder",
    "GuardRule",
    "DEFAULT_GUARD_RULES",
    "QueryVerdict",
    "QueryGuard",
    "extract_years",
    "CacheScope",
    "partition_key",
    "CacheLookup",
    "CacheStats",
    "SemanticAnswerCache",
    "LabeledPair",
    "ScoredPair",
    "ThresholdPoint",
    "score_pairs",
    "threshold_curve",
    "pick_threshold",
    "net_saving_per_request",
    "break_even_false_hit_rate",
]


# ---------------------------------------------------------------------------
# Эмбеддер и вспомогательные функции (готово)
# ---------------------------------------------------------------------------


class Embedder(Protocol):
    """Инжектируемый эмбеддер: в проде — модель или API, в тестах — детерминированный fake."""

    def embed(self, text: str) -> list[float]: ...


def normalize_query(text: str) -> str:
    """Минимальная нормализация для ключа кеша эмбеддингов.

    Нижний регистр, схлопнутые пробелы, без завершающих знаков препинания.
    Полная нормализация для точного кеша ответов — в уроке 6.2.
    """
    return re.sub(r"\s+", " ", text.strip().lower()).rstrip("?!. ")


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Косинусное сходство; для нулевого вектора возвращает 0.0."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


# ---------------------------------------------------------------------------
# Кеш эмбеддингов запросов
# ---------------------------------------------------------------------------


class CachedEmbedder:
    """Обёртка над Embedder: LRU-кеш по нормализованному тексту + метрики.

    Свойства-счётчики (только чтение):
      - underlying_calls: сколько раз реально вызван внутренний эмбеддер;
      - calls_saved: сколько вызовов сэкономил кеш;
      - hit_rate: calls_saved / (calls_saved + underlying_calls), 0.0 если вызовов не было.
    """

    def __init__(self, embedder: Embedder, max_size: int = 1024) -> None:
        if max_size < 1:
            raise ValueError("max_size must be >= 1")
        self._embedder = embedder
        self._max_size = max_size
        self._cache: OrderedDict[str, list[float]] = OrderedDict()
        self._underlying_calls = 0
        self._calls_saved = 0

    @property
    def underlying_calls(self) -> int:
        return self._underlying_calls

    @property
    def calls_saved(self) -> int:
        return self._calls_saved

    @property
    def hit_rate(self) -> float:
        # TODO: calls_saved / (calls_saved + underlying_calls), 0.0 при нуле вызовов
        ...

    def embed(self, text: str) -> list[float]:
        # TODO: ключ = normalize_query(text)
        # TODO: есть в кеше -> calls_saved += 1, move_to_end, вернуть вектор
        # TODO: нет -> вызвать внутренний эмбеддер, underlying_calls += 1, сохранить,
        #       вытеснить самую давнюю запись при превышении max_size
        ...


# ---------------------------------------------------------------------------
# Детектор персональных и зависящих от времени запросов
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GuardRule:
    name: str  # короткое имя причины: "personal", "relative_time", ...
    pattern: str  # регулярное выражение; применяется к тексту в нижнем регистре


DEFAULT_GUARD_RULES: tuple[GuardRule, ...] = (
    GuardRule(
        "personal",
        r"\b(у меня|мне|меня|мой|моя|моё|мое|мои|моих|моего|моей|моему|мною|мо[йе]м)\b",
    ),
    GuardRule(
        "relative_time",
        r"\b(сегодня|сейчас|вчера|завтра|на данный момент|текущ\w*|последн\w*"
        r"|в этом (году|месяце|квартале)|на этой неделе|в прошлом году)\b",
    ),
)


@dataclass(frozen=True)
class QueryVerdict:
    cacheable: bool
    reasons: tuple[str, ...] = ()


class QueryGuard:
    """Правило-ориентированный детектор: можно ли кешировать/искать этот запрос.

    Явные годы (2024, 2025) НЕ блокируют запрос: они уходят в ключ раздела
    (см. extract_years и partition_key).
    """

    def __init__(
        self,
        rules: tuple[GuardRule, ...] = DEFAULT_GUARD_RULES,
        extra_rules: tuple[GuardRule, ...] = (),
    ) -> None:
        self._rules = tuple(rules) + tuple(extra_rules)

    def check(self, query: str) -> QueryVerdict:
        # TODO: привести запрос к нижнему регистру
        # TODO: собрать имена ВСЕХ сработавших правил (re.search), порядок как в self._rules
        # TODO: cacheable = причин нет
        ...


def extract_years(text: str) -> tuple[str, ...]:
    """Явные годы 1900-2099 из текста, без повторов, по возрастанию (в том числе из дат 12.03.2025)."""
    # TODO: найти четырёхзначные годы, не являющиеся частью более длинного числа
    # TODO: убрать дубликаты, отсортировать, вернуть кортеж строк
    ...


# ---------------------------------------------------------------------------
# Разделение пространства кеша
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CacheScope:
    tenant: str
    acl_scope: str  # например "all-staff" или "hr-managers"
    policy_version: str = ""  # версия регламента/контракта, если известна источнику


def partition_key(scope: CacheScope, years: tuple[str, ...] = ()) -> str:
    """Ключ раздела: поиск по сходству выполняется ТОЛЬКО внутри одного раздела."""
    years_part = ",".join(years) if years else "-"
    return f"{scope.tenant}|{scope.acl_scope}|{scope.policy_version or '-'}|y={years_part}"


@dataclass(frozen=True)
class CacheLookup:
    status: str  # "hit" | "miss" | "bypass"
    answer: str | None = None
    similarity: float = 0.0  # лучшее найденное сходство (0.0, если искать было негде)
    reasons: tuple[str, ...] = ()  # причины bypass

    @property
    def hit(self) -> bool:
        return self.status == "hit"


@dataclass(frozen=True)
class CacheStats:
    hits: int
    misses: int
    bypasses: int
    size: int  # записей во всех разделах
    hit_rate: float  # hits / (hits + misses); bypass в знаменатель не входит
    embed_calls: int  # реальных вызовов эмбеддера
    embed_calls_saved: int  # сэкономлено кешем эмбеддингов


@dataclass
class _Entry:
    embedding: list[float]
    query: str
    answer: str
    created_at: float = field(default_factory=time.monotonic)


class SemanticAnswerCache:
    """Семантический кеш ГОТОВЫХ ОТВЕТОВ (не результатов поиска, как app/rag/semantic_cache.py)."""

    def __init__(
        self,
        embedder: Embedder,
        *,
        threshold: float = 0.92,
        max_size_per_partition: int = 1000,
        ttl_seconds: float = 3600.0,
        guard: QueryGuard | None = None,
        clock: Callable[[], float] = time.monotonic,
        embedding_cache_size: int = 1024,
    ) -> None:
        self.threshold = threshold
        self.max_size_per_partition = max_size_per_partition
        self.ttl_seconds = ttl_seconds
        self.guard = guard or QueryGuard()
        self._clock = clock
        self._embedder = CachedEmbedder(embedder, max_size=embedding_cache_size)
        self._partitions: dict[str, OrderedDict[str, _Entry]] = {}
        self._hits = 0
        self._misses = 0
        self._bypasses = 0

    def get(self, query: str, scope: CacheScope) -> CacheLookup:
        # TODO: guard.check(query); если нельзя кешировать -> bypasses += 1 и
        #       CacheLookup("bypass", reasons=...) БЕЗ вызова эмбеддера
        # TODO: вектор запроса через self._embedder (кеш эмбеддингов) - всегда, если не bypass
        # TODO: ключ раздела = partition_key(scope, extract_years(query));
        #       раздела нет или он пуст -> miss (misses += 1, similarity 0.0)
        # TODO: перебрать записи ТОЛЬКО этого раздела: просроченные (ttl) удалить,
        #       найти максимум cosine_similarity
        # TODO: максимум >= threshold -> hit (move_to_end, hits += 1, answer из записи),
        #       иначе miss (misses += 1, similarity = лучшее найденное)
        ...

    def put(self, query: str, answer: str, scope: CacheScope) -> bool:
        # TODO: запрос не прошёл guard -> вернуть False, ничего не сохранять и не эмбеддить
        # TODO: раздел как в get; вектор через self._embedder
        # TODO: запись с тем же нормализованным текстом в разделе заменяется;
        #       created_at новой записи = self._clock() (не time.monotonic по умолчанию)
        # TODO: при превышении max_size_per_partition вытеснить самую давнюю (LRU)
        # TODO: вернуть True
        ...

    def stats(self) -> CacheStats:
        # TODO: собрать CacheStats; embed_calls/embed_calls_saved - из CachedEmbedder
        ...


# ---------------------------------------------------------------------------
# Калибровка порога по размеченным парам
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LabeledPair:
    query_a: str
    query_b: str
    is_duplicate: bool  # True: на оба вопроса один и тот же ответ допустим


@dataclass(frozen=True)
class ScoredPair:
    similarity: float
    is_duplicate: bool


@dataclass(frozen=True)
class ThresholdPoint:
    threshold: float
    tp: int  # дубликаты, выше порога (верные попадания)
    fp: int  # не дубликаты, выше порога (ЛОЖНЫЕ попадания)
    fn: int  # дубликаты, ниже порога (упущенная экономия)
    precision: float  # tp / (tp + fp)
    recall: float  # tp / (tp + fn), 0.0 если дубликатов нет


def score_pairs(pairs: list[LabeledPair], embedder: Embedder) -> list[ScoredPair]:
    # TODO: для каждой пары посчитать cosine_similarity эмбеддингов query_a и query_b
    ...


def threshold_curve(scored: list[ScoredPair]) -> list[ThresholdPoint]:
    # TODO: кандидаты порога - различные значения similarity, по возрастанию
    # TODO: для каждого кандидата t считать "попадание" как similarity >= t
    # TODO: заполнить tp/fp/fn/precision/recall (precision = 1.0, если нет предсказанных попаданий)
    ...


def pick_threshold(curve: list[ThresholdPoint], *, min_precision: float) -> ThresholdPoint | None:
    # TODO: вернуть точку с НАИМЕНЬШИМ порогом, у которой precision >= min_precision
    #       (recall не растёт с порогом, значит, это максимум recall при заданной точности)
    # TODO: ни одна точка не подходит -> None (кешировать по сходству нельзя)
    ...


# ---------------------------------------------------------------------------
# Экономика семантического кеша
# ---------------------------------------------------------------------------


def net_saving_per_request(
    *,
    correct_hit_rate: float,
    false_hit_rate: float,
    gen_cost_rub: float,
    false_hit_cost_rub: float,
    embed_cost_rub: float,
    embed_cache_hit_rate: float = 0.0,
    bypass_share: float = 0.0,
) -> float:
    """Чистая экономия на один запрос потока (₽).

    Доли correct_hit_rate и false_hit_rate - от ВСЕХ запросов потока.
    """
    # TODO: проверить, что все доли в [0, 1], стоимости >= 0, иначе ValueError
    # TODO: экономия = correct_hit_rate * gen_cost_rub
    #                - false_hit_rate * false_hit_cost_rub
    #                - (1 - bypass_share) * (1 - embed_cache_hit_rate) * embed_cost_rub
    ...


def break_even_false_hit_rate(
    *,
    correct_hit_rate: float,
    gen_cost_rub: float,
    false_hit_cost_rub: float,
    embed_cost_rub: float,
    embed_cache_hit_rate: float = 0.0,
    bypass_share: float = 0.0,
) -> float:
    """Доля ложных попаданий, при которой кеш выходит в ноль (может быть < 0: кеш не окупается даже без ошибок)."""
    # TODO: false_hit_cost_rub == 0 -> float("inf")
    # TODO: (correct_hit_rate * gen_cost_rub - затраты на эмбеддинги) / false_hit_cost_rub
    ...
