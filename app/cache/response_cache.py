from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
import unicodedata
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Iterable, Protocol, TypeVar

from app.structured.contract import ContractResult

__all__ = [
    "STATUS_HIT",
    "STATUS_STALE",
    "STATUS_MISS",
    "STATUS_COALESCED",
    "STATUS_BYPASS",
    "DEGRADED_MAX_STALE_S",
    "YO_PROTECTED",
    "CacheContext",
    "CacheEntry",
    "CacheLookup",
    "CacheOutcome",
    "CacheMetrics",
    "ResponseBackend",
    "InMemoryLRUBackend",
    "SingleFlight",
    "ResponseCache",
    "normalize_query",
    "acl_scope_id",
    "build_cache_key",
    "default_cacheable",
    "serve_degraded",
]

T = TypeVar("T")

# Статусы ответа кеша.
STATUS_HIT = "hit"              # свежая запись
STATUS_STALE = "stale"          # запись старше TTL, но в пределах допустимого устаревания (деградированный режим)
STATUS_MISS = "miss"            # записи нет (или она протухла): пришлось звать LLM
STATUS_COALESCED = "coalesced"  # ждали результат чужого вызова по тому же ключу (single-flight)
STATUS_BYPASS = "bypass"        # запрос нельзя кешировать: кеш не трогали

# В деградированном режиме ответ из кеша может быть старше TTL, но не более чем на 6 часов.
DEGRADED_MAX_STALE_S = 6 * 3600.0

# Слова, где «ё» отличает смысл: «всё» и «все» — разные слова, их не склеиваем.
YO_PROTECTED = frozenset({"всё"})

# Знаки, которые срезаются с КРАЁВ слова. Внутри слова (15.03.2024, 1,5, ООО-12) ничего не трогаем.
EDGE_PUNCTUATION = ".,;:!?…\"'«»“”„"


@dataclass(frozen=True)
class CacheContext:
    """Всё, от чего зависит ответ, кроме текста запроса. Готово, не менять."""

    model: str
    contract_fingerprint: str          # contract_fingerprint(schema, prompt_version) из app/structured/registry.py
    tenant: str
    acl_scopes: tuple[str, ...] = ()   # группы доступа пользователя; ответ зависит от доступных документов
    extra: str = ""                    # напр. версия базы знаний (инвалидация — урок 6.4)
    user_specific: bool = False        # ответ зависит от конкретного пользователя («мой остаток отпуска»)


@dataclass(frozen=True)
class CacheEntry:
    value: Any
    stored_at: float          # по часам кеша (clock)
    ttl_s: float
    cost_rub: float = 0.0     # сколько стоила генерация: именно столько экономит каждое попадание


@dataclass(frozen=True)
class CacheLookup:
    status: str               # STATUS_HIT / STATUS_STALE / STATUS_MISS / STATUS_BYPASS
    value: Any = None
    age_s: float = 0.0
    cost_rub: float = 0.0


@dataclass(frozen=True)
class CacheOutcome:
    value: Any
    status: str               # STATUS_HIT / STATUS_MISS / STATUS_COALESCED / STATUS_BYPASS
    result: ContractResult | None = None   # результат вызова LLM (есть у лидера, у ждущих и при bypass)
    stored: bool = False      # записан ли ответ в кеш этим вызовом


@dataclass
class CacheMetrics:
    hits: int = 0
    stale_hits: int = 0
    misses: int = 0           # вызовов LLM «лидерами» (на один ключ при одновременных промахах — один)
    coalesced: int = 0        # запросов, дождавшихся чужого вызова
    bypassed: int = 0
    rejected: int = 0         # ответов, которые НЕ записали в кеш из-за невалидности
    errors: int = 0           # исключений при вызове LLM
    saved_rub: float = 0.0    # сэкономлено: сумма cost_rub записей по каждому попаданию
    spent_rub: float = 0.0    # потрачено на вызовы LLM при промахах

    @property
    def total(self) -> int:
        # TODO: запросы, прошедшие через кеш: hits + stale_hits + misses + coalesced (bypassed не входят)
        ...

    @property
    def hit_rate(self) -> float:
        # TODO: hits / total; 0.0, если total == 0
        ...

    @property
    def effective_hit_rate(self) -> float:
        # TODO: доля запросов, ради которых НЕ вызывали LLM: (hits + stale_hits + coalesced) / total; 0.0 при total == 0
        ...

    @property
    def savings_share(self) -> float:
        # TODO: saved_rub / (saved_rub + spent_rub) — какую долю расходов «съел» кеш; 0.0, если знаменатель 0
        ...


# --------------------------------------------------------------------------------------------------
# Часть 1: нормализация, ключ, backend, TTL, метрики
# --------------------------------------------------------------------------------------------------


def normalize_query(text: str, *, fold_yo: bool = True) -> str:
    # TODO: привести запрос к канонической форме, НЕ меняя смысл:
    #   1. unicodedata.normalize("NFC", text)
    #   2. разбить по любым пробельным символам (str.split() понимает и неразрывный пробел, и табы)
    #   3. у каждого слова срезать EDGE_PUNCTUATION только с начала и конца (strip), внутри слова не трогать:
    #      «15.03.2024.» -> «15.03.2024», «1,5» остаётся «1,5», «ООО-12» остаётся
    #   4. casefold(); если fold_yo — заменить «ё» на «е», кроме слов из YO_PROTECTED
    #   5. выбросить пустые слова (например, одинокое «?»), склеить через один пробел
    # Не переставляйте слова, не меняйте числа, даты и имена. Результат должен быть идемпотентен:
    # normalize_query(normalize_query(x)) == normalize_query(x).
    ...


def acl_scope_id(groups: Iterable[str]) -> str:
    # TODO: стабильный идентификатор набора групп: уникальные группы, отсортированные, склеить через "\n",
    #       взять первые 12 hex-символов sha256. Порядок и дубли в groups результат не меняют.
    #       Пустой набор -> фиксированный идентификатор (например, для «публичных» ответов).
    ...


def build_cache_key(
    query: str,
    ctx: CacheContext,
    normalizer: Callable[[str], str] | None = normalize_query,
) -> str:
    # TODO: вернуть sha256 (64 hex-символа) от JSON-списка частей ключа:
    #   [normalizer(query) (или query как есть, если normalizer is None),
    #    ctx.model, ctx.contract_fingerprint, ctx.tenant, acl_scope_id(ctx.acl_scopes), ctx.extra]
    #   JSON (json.dumps(..., ensure_ascii=False)) нужен, чтобы части нельзя было «сдвинуть» через разделитель:
    #   запрос «a» + тенант «bc» не должен совпасть с запросом «ab» + тенантом «c».
    #   Пустой ctx.tenant -> ValueError: ответ без тенанта в ключе может утечь между компаниями.
    ...


def default_cacheable(query: str, ctx: CacheContext) -> bool:
    # TODO: кешировать можно, только если ответ не зависит от пользователя (not ctx.user_specific).
    #       Классификатор «персональный ли запрос» — урок 6.3; здесь только флаг от вызывающего кода.
    ...


class ResponseBackend(Protocol):
    """Хранилище записей. Реализация на Redis подойдёт под этот интерфейс без изменений в ResponseCache.
    Не путать с CacheBackend из app/rag/cache_invalidator.py: тот про инвалидацию кеша поиска."""

    def get(self, key: str) -> CacheEntry | None: ...

    def set(self, key: str, entry: CacheEntry) -> None: ...

    def delete(self, key: str) -> bool: ...

    def __len__(self) -> int: ...


class InMemoryLRUBackend:
    def __init__(self, max_entries: int = 1000) -> None:
        # TODO: max_entries < 1 -> ValueError; завести OrderedDict и счётчик evictions
        self._data: OrderedDict[str, CacheEntry] = OrderedDict()
        self.max_entries = max_entries
        self.evictions = 0

    def get(self, key: str) -> CacheEntry | None:
        # TODO: вернуть запись и пометить её «недавно использованной» (move_to_end); нет записи -> None
        ...

    def set(self, key: str, entry: CacheEntry) -> None:
        # TODO: записать (перезапись обновляет и «свежесть»); если записей больше max_entries —
        #       выбросить самую давно использованную и увеличить evictions
        ...

    def delete(self, key: str) -> bool:
        # TODO: удалить; вернуть True, если запись была
        ...

    def __len__(self) -> int:
        # TODO
        ...


# --------------------------------------------------------------------------------------------------
# Часть 2: single-flight и сам кеш
# --------------------------------------------------------------------------------------------------


class SingleFlight:
    """Схлопывает одновременные вызовы с одним ключом в один (asyncio)."""

    def __init__(self) -> None:
        self._inflight: dict[str, asyncio.Future[Any]] = {}

    @property
    def inflight(self) -> int:
        # TODO: сколько ключей сейчас «в полёте»
        ...

    async def do(self, key: str, fn: Callable[[], Awaitable[T]]) -> tuple[T, bool]:
        # TODO: вернуть (результат, is_leader).
        #   - Если по ключу ничего не летит: лидер создаёт задачу asyncio.ensure_future(fn()), кладёт её в
        #     self._inflight[key] и навешивает add_done_callback, который убирает ключ (только если там
        #     всё ещё эта же задача). Ключ должен исчезать и при успехе, и при исключении.
        #   - Если летит: ждущий берёт существующую задачу, is_leader=False; fn() второй раз НЕ вызывать.
        #   - И лидер, и ждущие ждут через await asyncio.shield(task): отмена одного ожидающего
        #     не должна отменять общий вызов и ломать остальных.
        #   - Исключение из fn() получают все участники.
        ...


class ResponseCache:
    def __init__(
        self,
        backend: ResponseBackend | None = None,
        *,
        ttl_s: float = 3600.0,
        clock: Callable[[], float] = time.monotonic,
        cacheable: Callable[[str, CacheContext], bool] = default_cacheable,
        normalizer: Callable[[str], str] | None = normalize_query,
        cost_fn: Callable[[ContractResult], float] | None = None,
        single_flight: SingleFlight | None = None,
        metrics: CacheMetrics | None = None,
    ) -> None:
        self.backend: ResponseBackend = backend if backend is not None else InMemoryLRUBackend()
        self.ttl_s = ttl_s
        self.clock = clock
        self.cacheable = cacheable
        self.normalizer = normalizer
        self.cost_fn = cost_fn
        self.single_flight = single_flight if single_flight is not None else SingleFlight()
        self.metrics = metrics if metrics is not None else CacheMetrics()

    def key_for(self, query: str, ctx: CacheContext) -> str:
        return build_cache_key(query, ctx, self.normalizer)

    def _probe(self, key: str, max_stale_s: float = 0.0) -> CacheLookup:
        # TODO: чистая проверка БЕЗ изменения метрик.
        #   Нет записи -> STATUS_MISS.
        #   age = clock() - entry.stored_at.
        #   age <= entry.ttl_s -> STATUS_HIT (value, age_s, cost_rub из записи).
        #   entry.ttl_s < age <= entry.ttl_s + max_stale_s -> STATUS_STALE (запись остаётся в backend).
        #   Старше -> удалить запись из backend и вернуть STATUS_MISS.
        ...

    def _record(self, lookup: CacheLookup) -> None:
        # TODO: учесть результат в метриках: HIT -> hits += 1 и saved_rub += lookup.cost_rub;
        #       STALE -> stale_hits += 1 и saved_rub; MISS -> misses += 1 (используется публичным lookup())
        ...

    def lookup(self, query: str, ctx: CacheContext, *, max_stale_s: float = 0.0) -> CacheLookup:
        # TODO: если not self.cacheable(query, ctx) -> metrics.bypassed += 1 и CacheLookup(STATUS_BYPASS);
        #       иначе _probe по self.key_for(query, ctx), затем _record, вернуть результат.
        ...

    def put(self, query: str, ctx: CacheContext, value: Any, *, cost_rub: float = 0.0, ttl_s: float | None = None) -> bool:
        # TODO: если запрос нельзя кешировать — ничего не писать и вернуть False.
        #       Иначе записать CacheEntry(value, stored_at=clock(), ttl_s=ttl_s или self.ttl_s, cost_rub) и вернуть True.
        ...

    async def get_or_compute(
        self,
        query: str,
        ctx: CacheContext,
        compute: Callable[[], Awaitable[ContractResult]],
    ) -> CacheOutcome:
        # TODO: порядок такой.
        #   1. Нельзя кешировать -> metrics.bypassed += 1; result = await compute(); вернуть
        #      CacheOutcome(result.value, STATUS_BYPASS, result) — без записи и без single-flight.
        #   2. _probe(key): HIT -> _record и CacheOutcome(value, STATUS_HIT).
        #   3. Промах -> self.single_flight.do(key, load). Внутри load() (выполняется один раз на ключ):
        #        а) повторная проверка кеша _probe(key): пока вы ждали очереди, лидер предыдущей волны мог
        #           уже записать ответ; если запись свежая — вернуть её, LLM не звать (метрика hits);
        #        б) metrics.misses += 1; result = await compute();
        #        в) cost = cost_fn(result) если cost_fn задан, иначе 0.0; metrics.spent_rub += cost;
        #        г) если result.ok — записать CacheEntry(result.value, ..., cost_rub=cost) в backend;
        #           если нет — metrics.rejected += 1 и НЕ записывать (невалидный ответ не кешируем).
        #      Исключение из compute(): metrics.errors += 1 и пробросить дальше; в кеш ничего не попадает.
        #   4. Лидер (is_leader=True) возвращает CacheOutcome(..., STATUS_MISS, result, stored=...).
        #      Ждущий (is_leader=False) возвращает STATUS_COALESCED: metrics.coalesced += 1 и
        #      saved_rub += стоимость вызова лидера.
        # Подсказка: load() должен вернуть всё, что нужно ждущим (result, cost, stored), — например, кортеж.
        ...


def serve_degraded(
    cache: ResponseCache,
    query: str,
    ctx: CacheContext,
    *,
    use_cache: bool,
    max_stale_s: float = DEGRADED_MAX_STALE_S,
) -> CacheLookup:
    # TODO: ответ из кеша в деградированном режиме (флаг use_cache берётся из ModePlan, app/routing/modes.py).
    #   use_cache=False -> CacheLookup(STATUS_BYPASS), кеш не трогать.
    #   Иначе cache.lookup(query, ctx, max_stale_s=max_stale_s): запись старше TTL, но не старше
    #   TTL + max_stale_s, вернётся как STATUS_STALE (вызывающий код добавит пометку о возрасте ответа).
    #   LLM здесь не вызывается: при STATUS_MISS решение «честно отказать» принимает вызывающий код.
    ...
