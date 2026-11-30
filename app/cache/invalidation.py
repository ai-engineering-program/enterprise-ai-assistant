from __future__ import annotations

import enum
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Protocol, Sequence


__all__ = [
    "DATA_REGULATION",
    "DATA_REFERENCE",
    "DATA_PERSONAL",
    "TtlRule",
    "TtlPolicy",
    "DEFAULT_TTL_POLICY",
    "CachedRecord",
    "CacheEntry",
    "EntryStore",
    "InMemoryEntryStore",
    "DocumentKeyIndex",
    "LookupStatus",
    "Lookup",
    "InvalidationStats",
    "InvalidatingCache",
]

DATA_REGULATION = "regulation"   # регламенты и политики: меняются редко, но неверный ответ дорог
DATA_REFERENCE = "reference"     # справочники: контрагенты, ставки, коды
DATA_PERSONAL = "personal"       # персональные данные сотрудников и клиентов: НЕ кешируются


@dataclass(frozen=True)
class TtlRule:
    ttl_s: float | None          # None — этот класс данных не кешируется
    swr_window_s: float = 0.0    # сколько после истечения TTL можно отдавать устаревшее


@dataclass(frozen=True)
class TtlPolicy:
    rules: Mapping[str, TtlRule]
    negative_ttl_s: float = 60.0  # «ответа нет» живёт коротко: документ может появиться

    def ttl_for(self, data_class: str) -> float | None:
        # TODO: вернуть ttl_s правила для data_class
        # TODO: неизвестный класс данных или ttl_s is None -> None (по умолчанию НЕ кешируем)
        ...

    def swr_window_for(self, data_class: str) -> float:
        # TODO: swr_window_s правила; неизвестный класс -> 0.0
        ...

    def is_cacheable(self, data_class: str) -> bool:
        # TODO: True, только если ttl_for(data_class) не None
        ...


# TTL — страховка на случай потерянного события, а не основной механизм свежести.
DEFAULT_TTL_POLICY = TtlPolicy(
    rules={
        DATA_REGULATION: TtlRule(ttl_s=24 * 3600, swr_window_s=3600),
        DATA_REFERENCE: TtlRule(ttl_s=6 * 3600, swr_window_s=1800),
        DATA_PERSONAL: TtlRule(ttl_s=None),
    },
    negative_ttl_s=60.0,
)


class CachedRecord(Protocol):
    """Что кеш инвалидации требует от записи. Хранилище вправе держать свой тип."""

    key: str
    value: Any
    doc_ids: Sequence[str]   # документы курса 3, из которых получен ответ
    data_class: str
    created_at: float
    ttl_s: float
    swr_window_s: float
    negative: bool           # True — запомнено «ответа нет»


@dataclass
class CacheEntry:
    key: str
    value: Any
    doc_ids: tuple[str, ...]
    data_class: str
    created_at: float
    ttl_s: float
    swr_window_s: float = 0.0
    negative: bool = False


class EntryStore(Protocol):
    """Хранилище записей. Redis-реализация в production, словарь в тестах."""

    def get(self, key: str) -> CachedRecord | None: ...

    def set(self, entry: CachedRecord) -> None: ...

    def delete(self, *keys: str) -> int: ...

    def keys(self) -> list[str]: ...


class InMemoryEntryStore:
    """Готовая in-memory реализация EntryStore (без TTL: срок жизни проверяет InvalidatingCache)."""

    def __init__(self) -> None:
        self._data: dict[str, CachedRecord] = {}

    def get(self, key: str) -> CachedRecord | None:
        return self._data.get(key)

    def set(self, entry: CachedRecord) -> None:
        self._data[entry.key] = entry

    def delete(self, *keys: str) -> int:
        return sum(1 for key in keys if self._data.pop(key, None) is not None)

    def keys(self) -> list[str]:
        return list(self._data)


class DocumentKeyIndex:
    """Индекс «документ -> ключи кеша» (идея CacheIndex из app/rag/cache_invalidator.py, курс 2).

    Отличие: хранится и обратная связь «ключ -> документы», чтобы удаление
    одной записи не требовало обхода всего индекса.
    """

    def __init__(self) -> None:
        self._by_doc: dict[str, set[str]] = {}
        self._by_key: dict[str, set[str]] = {}

    def register(self, key: str, doc_ids: Iterable[str]) -> None:
        # TODO: если ключ уже зарегистрирован — сначала remove_key(key): новый ответ может опираться на другие документы
        # TODO: добавить связи в обе стороны (_by_doc и _by_key)
        ...

    def keys_for(self, doc_id: str) -> set[str]:
        # TODO: вернуть КОПИЮ множества ключей документа; неизвестный документ -> пустое множество
        ...

    def docs_for(self, key: str) -> set[str]:
        # TODO: копия множества документов ключа; неизвестный ключ -> пустое множество
        ...

    def remove_key(self, key: str) -> None:
        # TODO: убрать ключ из _by_key и из множеств _by_doc; пустые множества документов удалить
        ...

    def __len__(self) -> int:
        return len(self._by_key)


class LookupStatus(enum.Enum):
    HIT = "hit"            # свежий ответ
    STALE = "stale"        # устаревший, отдан в окне stale-while-revalidate
    NEGATIVE = "negative"  # запомнено «ответа нет»
    MISS = "miss"


@dataclass(frozen=True)
class Lookup:
    status: LookupStatus
    value: Any = None


@dataclass
class InvalidationStats:
    hits: int = 0
    stale_hits: int = 0
    negative_hits: int = 0
    misses: int = 0
    expired: int = 0       # записи, удалённые по истечении TTL (и окна SWR)
    invalidated: int = 0   # записи, удалённые по событиям документов
    revalidations_scheduled: int = 0
    stale_results_dropped: int = 0


class InvalidatingCache:
    """Кеш ответов с инвалидацией по событиям документов, TTL по типам данных, SWR и negative caching.

    Время и фоновое обновление приходят снаружи: clock() и revalidate(key),
    поэтому тесты не используют потоки и не спят.
    """

    def __init__(
        self,
        store: EntryStore,
        *,
        policy: TtlPolicy = DEFAULT_TTL_POLICY,
        clock: Callable[[], float] = time.monotonic,
        revalidate: Callable[[str], None] | None = None,
    ) -> None:
        self.store = store
        self.policy = policy
        self.clock = clock
        self.revalidate = revalidate      # планировщик фонового обновления; None — SWR выключен
        self.index = DocumentKeyIndex()
        self.stats = InvalidationStats()
        self._refreshing: set[str] = set()
        self._seen_event_ids: set[str] = set()

    def put(self, key: str, value: Any, *, doc_ids: Sequence[str], data_class: str) -> bool:
        # TODO: класс данных не кешируется (policy.is_cacheable) -> ничего не писать, вернуть False
        # TODO: записать CacheEntry (created_at = clock(), ttl и swr_window — из policy), зарегистрировать в index
        # TODO: запись под этим ключом теперь свежая: убрать ключ из self._refreshing
        # TODO: вернуть True
        ...

    def put_negative(self, key: str, *, data_class: str) -> bool:
        # TODO: некешируемый класс -> False (по «ответа нет» про персональные данные тоже можно узнать лишнее)
        # TODO: запись с negative=True, value=None, пустыми doc_ids, ttl_s = policy.negative_ttl_s, swr_window_s = 0
        ...

    def get(self, key: str) -> Lookup:
        # TODO: записи нет -> MISS (stats.misses)
        # TODO: age = clock() - created_at; age < ttl_s -> HIT (или NEGATIVE для negative-записи)
        # TODO: не negative, TTL истёк, но age < ttl_s + swr_window_s и revalidate задан -> STALE со старым значением;
        #       если ключ ещё не в self._refreshing — добавить и ОДИН раз вызвать revalidate(key)
        # TODO: иначе запись удалить из store и index (stats.expired) и вернуть MISS
        ...

    def complete_revalidation(self, key: str, value: Any, *, doc_ids: Sequence[str], data_class: str) -> bool:
        # TODO: результат принимается только если ключ ещё в self._refreshing;
        #       если обновление отменено инвалидацией — результат устарел: stats.stale_results_dropped, вернуть False
        # TODO: иначе записать через put и вернуть True
        ...

    def abort_revalidation(self, key: str) -> None:
        # TODO: фоновое обновление упало — убрать ключ из self._refreshing, чтобы следующий get мог запланировать его снова
        ...

    def invalidate_docs(self, doc_ids: Iterable[str]) -> int:
        # TODO: собрать ключи всех документов через index.keys_for (без дублей)
        # TODO: ЖЁСТКО удалить записи из store и index — после события обновления устаревший ответ не отдаётся даже в окне SWR
        # TODO: убрать эти ключи из self._refreshing (идущее обновление построено на старом документе)
        # TODO: stats.invalidated += число удалённых; вернуть его
        ...

    def drop_negative(self) -> int:
        # TODO: удалить все negative-записи (появился новый документ — «ответа нет» могло стать неверным)
        # TODO: stats.invalidated += число удалённых; вернуть его
        ...

    def handle_event(self, event: Mapping[str, Any]) -> int:
        # TODO: тип события — event["event_type"], а если его нет — последняя часть event["type"] после точки
        #       ("document.updated" -> "updated"), как в app/ingestion/event_handler.py и app/event_bus/bus.py
        # TODO: event_id уже встречался -> 0 (at-least-once доставка: дубль не должен ничего удалять повторно)
        # TODO: "updated" и "deleted" -> invalidate_docs([event["doc_id"]]); "created" -> drop_negative()
        # TODO: прочие типы -> 0; event_id запоминать только после успешной обработки; вернуть число удалённых записей
        ...

    def attach(self, bus: Any, event_types: Sequence[str] = ("document.created", "document.updated", "document.deleted")) -> list[str]:
        # TODO: подписать handle_event на каждый тип через bus.subscribe(event_type, handler)
        # TODO: вернуть список subscription_id (InMemoryEventBus из app/event_bus/bus.py)
        ...
