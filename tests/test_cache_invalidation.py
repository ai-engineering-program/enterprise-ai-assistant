import pytest

from app.cache.invalidation import (
    DATA_PERSONAL,
    DATA_REFERENCE,
    DATA_REGULATION,
    DEFAULT_TTL_POLICY,
    CacheEntry,
    DocumentKeyIndex,
    InMemoryEntryStore,
    InvalidatingCache,
    LookupStatus,
    TtlPolicy,
    TtlRule,
)
from app.event_bus.bus import InMemoryEventBus


class FakeClock:
    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


POLICY = TtlPolicy(
    rules={
        DATA_REGULATION: TtlRule(ttl_s=100, swr_window_s=50),
        DATA_REFERENCE: TtlRule(ttl_s=30),
        DATA_PERSONAL: TtlRule(ttl_s=None),
    },
    negative_ttl_s=10,
)


def make_cache(clock: FakeClock, scheduled: list[str] | None = None, policy: TtlPolicy = POLICY):
    store = InMemoryEntryStore()
    revalidate = scheduled.append if scheduled is not None else None
    return InvalidatingCache(store, policy=policy, clock=clock, revalidate=revalidate), store


@pytest.mark.unit
class TestTtlPolicy:
    def test_default_policy_by_type(self):
        assert DEFAULT_TTL_POLICY.ttl_for(DATA_REGULATION) == 24 * 3600
        assert DEFAULT_TTL_POLICY.ttl_for(DATA_REFERENCE) == 6 * 3600
        assert DEFAULT_TTL_POLICY.ttl_for(DATA_PERSONAL) is None

    def test_personal_and_unknown_are_not_cacheable(self):
        assert DEFAULT_TTL_POLICY.is_cacheable(DATA_REGULATION)
        assert not DEFAULT_TTL_POLICY.is_cacheable(DATA_PERSONAL)
        assert not DEFAULT_TTL_POLICY.is_cacheable("something_new")

    def test_swr_window(self):
        assert POLICY.swr_window_for(DATA_REGULATION) == 50
        assert POLICY.swr_window_for(DATA_REFERENCE) == 0
        assert POLICY.swr_window_for("unknown") == 0


@pytest.mark.unit
class TestDocumentKeyIndex:
    def test_register_and_lookup_both_ways(self):
        idx = DocumentKeyIndex()
        idx.register("k1", ["d1", "d2"])
        idx.register("k2", ["d2"])
        assert idx.keys_for("d2") == {"k1", "k2"}
        assert idx.keys_for("d1") == {"k1"}
        assert idx.docs_for("k1") == {"d1", "d2"}
        assert idx.keys_for("missing") == set()
        assert len(idx) == 2

    def test_returns_copies(self):
        idx = DocumentKeyIndex()
        idx.register("k1", ["d1"])
        idx.keys_for("d1").add("hacked")
        assert idx.keys_for("d1") == {"k1"}

    def test_remove_key_cleans_empty_docs(self):
        idx = DocumentKeyIndex()
        idx.register("k1", ["d1", "d2"])
        idx.register("k2", ["d2"])
        idx.remove_key("k1")
        assert idx.keys_for("d1") == set()
        assert idx.keys_for("d2") == {"k2"}
        assert idx.docs_for("k1") == set()
        idx.remove_key("unknown")  # не падает

    def test_reregister_replaces_old_links(self):
        idx = DocumentKeyIndex()
        idx.register("k1", ["d1"])
        idx.register("k1", ["d2"])
        assert idx.keys_for("d1") == set()
        assert idx.keys_for("d2") == {"k1"}


@pytest.mark.unit
class TestPutGetTtl:
    def test_hit_within_ttl_then_miss_and_cleanup(self):
        clock = FakeClock()
        cache, store = make_cache(clock)
        assert cache.put("k", "answer", doc_ids=["d1"], data_class=DATA_REGULATION) is True
        clock.advance(99)
        got = cache.get("k")
        assert (got.status, got.value) == (LookupStatus.HIT, "answer")
        clock.advance(100)  # SWR выключен (revalidate=None), окно не используется
        assert cache.get("k").status is LookupStatus.MISS
        assert store.get("k") is None
        assert cache.index.keys_for("d1") == set()
        assert cache.stats.expired == 1

    def test_personal_data_is_never_cached(self):
        cache, store = make_cache(FakeClock())
        assert cache.put("k", "ФИО, оклад", doc_ids=["hr1"], data_class=DATA_PERSONAL) is False
        assert store.keys() == []
        assert cache.get("k").status is LookupStatus.MISS

    def test_unknown_class_not_cached(self):
        cache, store = make_cache(FakeClock())
        assert cache.put("k", "x", doc_ids=[], data_class="mystery") is False
        assert store.keys() == []

    def test_ttl_differs_by_type(self):
        clock = FakeClock()
        cache, _ = make_cache(clock)
        cache.put("reg", "r", doc_ids=["d1"], data_class=DATA_REGULATION)
        cache.put("ref", "s", doc_ids=["d2"], data_class=DATA_REFERENCE)
        clock.advance(40)
        assert cache.get("reg").status is LookupStatus.HIT
        assert cache.get("ref").status is LookupStatus.MISS

    def test_entry_satisfies_protocol_fields(self):
        clock = FakeClock(5.0)
        cache, store = make_cache(clock)
        cache.put("k", "v", doc_ids=["d1", "d2"], data_class=DATA_REGULATION)
        entry = store.get("k")
        assert entry.created_at == 5.0 and entry.ttl_s == 100 and entry.swr_window_s == 50
        assert set(entry.doc_ids) == {"d1", "d2"} and entry.negative is False


@pytest.mark.unit
class TestStaleWhileRevalidate:
    def test_stale_served_and_revalidation_scheduled_once(self):
        clock = FakeClock()
        scheduled: list[str] = []
        cache, _ = make_cache(clock, scheduled)
        cache.put("k", "old", doc_ids=["d1"], data_class=DATA_REGULATION)
        clock.advance(120)  # TTL 100 истёк, окно SWR 50 ещё открыто
        first = cache.get("k")
        second = cache.get("k")
        assert (first.status, first.value) == (LookupStatus.STALE, "old")
        assert second.status is LookupStatus.STALE
        assert scheduled == ["k"]  # фоновое обновление ставится один раз
        assert cache.stats.stale_hits == 2 and cache.stats.revalidations_scheduled == 1

    def test_complete_revalidation_makes_entry_fresh(self):
        clock = FakeClock()
        scheduled: list[str] = []
        cache, _ = make_cache(clock, scheduled)
        cache.put("k", "old", doc_ids=["d1"], data_class=DATA_REGULATION)
        clock.advance(120)
        cache.get("k")
        assert cache.complete_revalidation("k", "new", doc_ids=["d1"], data_class=DATA_REGULATION) is True
        got = cache.get("k")
        assert (got.status, got.value) == (LookupStatus.HIT, "new")
        assert scheduled == ["k"]

    def test_window_closes(self):
        clock = FakeClock()
        scheduled: list[str] = []
        cache, store = make_cache(clock, scheduled)
        cache.put("k", "old", doc_ids=["d1"], data_class=DATA_REGULATION)
        clock.advance(151)  # 100 + 50 = окно закрыто
        assert cache.get("k").status is LookupStatus.MISS
        assert scheduled == []
        assert store.get("k") is None

    def test_class_without_swr_window_misses_right_after_ttl(self):
        clock = FakeClock()
        scheduled: list[str] = []
        cache, _ = make_cache(clock, scheduled)
        cache.put("k", "v", doc_ids=["d2"], data_class=DATA_REFERENCE)
        clock.advance(31)
        assert cache.get("k").status is LookupStatus.MISS
        assert scheduled == []

    def test_failed_revalidation_can_be_rescheduled(self):
        clock = FakeClock()
        scheduled: list[str] = []
        cache, _ = make_cache(clock, scheduled)
        cache.put("k", "old", doc_ids=["d1"], data_class=DATA_REGULATION)
        clock.advance(120)
        cache.get("k")
        cache.abort_revalidation("k")
        cache.get("k")
        assert scheduled == ["k", "k"]

    def test_unsolicited_revalidation_result_is_dropped(self):
        cache, store = make_cache(FakeClock(), [])
        assert cache.complete_revalidation("k", "x", doc_ids=["d1"], data_class=DATA_REGULATION) is False
        assert store.get("k") is None
        assert cache.stats.stale_results_dropped == 1

    def test_event_beats_swr_and_drops_inflight_result(self):
        clock = FakeClock()
        scheduled: list[str] = []
        cache, store = make_cache(clock, scheduled)
        cache.put("k", "old", doc_ids=["d1"], data_class=DATA_REGULATION)
        clock.advance(120)
        assert cache.get("k").status is LookupStatus.STALE
        cache.handle_event({"event_id": "e1", "event_type": "updated", "doc_id": "d1"})
        # после обновления документа устаревшее не отдаётся даже внутри окна SWR
        assert cache.get("k").status is LookupStatus.MISS
        # обновление, начатое по старому документу, пишет в кеш устаревший ответ — результат отбрасывается
        assert cache.complete_revalidation("k", "built-on-old-doc", doc_ids=["d1"], data_class=DATA_REGULATION) is False
        assert store.get("k") is None


@pytest.mark.unit
class TestNegativeCaching:
    def test_negative_entry_short_ttl(self):
        clock = FakeClock()
        cache, _ = make_cache(clock)
        assert cache.put_negative("q", data_class=DATA_REGULATION) is True
        clock.advance(9)
        got = cache.get("q")
        assert got.status is LookupStatus.NEGATIVE and got.value is None
        clock.advance(2)  # короткий TTL (10 с) истёк
        assert cache.get("q").status is LookupStatus.MISS
        assert cache.stats.negative_hits == 1

    def test_negative_has_no_swr_even_for_class_with_window(self):
        clock = FakeClock()
        scheduled: list[str] = []
        cache, _ = make_cache(clock, scheduled)
        cache.put_negative("q", data_class=DATA_REGULATION)
        clock.advance(20)
        assert cache.get("q").status is LookupStatus.MISS
        assert scheduled == []

    def test_negative_not_stored_for_personal(self):
        cache, store = make_cache(FakeClock())
        assert cache.put_negative("q", data_class=DATA_PERSONAL) is False
        assert store.keys() == []

    def test_new_document_drops_negative_entries_only(self):
        cache, store = make_cache(FakeClock())
        cache.put_negative("q", data_class=DATA_REGULATION)
        cache.put("k", "v", doc_ids=["d1"], data_class=DATA_REGULATION)
        removed = cache.handle_event({"event_id": "e1", "event_type": "created", "doc_id": "d9"})
        assert removed == 1
        assert store.get("q") is None
        assert store.get("k") is not None


@pytest.mark.unit
class TestEventInvalidation:
    def _filled(self):
        cache, store = make_cache(FakeClock())
        cache.put("k1", "a", doc_ids=["d1"], data_class=DATA_REGULATION)
        cache.put("k2", "b", doc_ids=["d1", "d2"], data_class=DATA_REGULATION)
        cache.put("k3", "c", doc_ids=["d3"], data_class=DATA_REFERENCE)
        return cache, store

    def test_updated_event_deletes_only_dependent_keys(self):
        cache, store = self._filled()
        removed = cache.handle_event({"event_id": "e1", "event_type": "updated", "doc_id": "d1", "content": "..."})
        assert removed == 2
        assert sorted(store.keys()) == ["k3"]
        assert cache.index.keys_for("d1") == set() and cache.index.keys_for("d2") == set()
        assert cache.stats.invalidated == 2

    def test_key_with_two_docs_dies_on_either(self):
        cache, store = self._filled()
        assert cache.handle_event({"event_id": "e1", "event_type": "deleted", "doc_id": "d2"}) == 1
        assert store.get("k2") is None and store.get("k1") is not None

    def test_bus_style_event_type(self):
        cache, store = self._filled()
        assert cache.handle_event({"type": "document.updated", "doc_id": "d3"}) == 1
        assert store.get("k3") is None

    def test_duplicate_event_ignored(self):
        cache, store = self._filled()
        event = {"event_id": "e1", "event_type": "updated", "doc_id": "d1"}
        assert cache.handle_event(event) == 2
        cache.put("k1", "rebuilt", doc_ids=["d1"], data_class=DATA_REGULATION)
        assert cache.handle_event(event) == 0  # at-least-once: дубль не стирает свежую запись
        assert store.get("k1") is not None

    def test_unknown_event_and_unknown_doc(self):
        cache, store = self._filled()
        assert cache.handle_event({"event_id": "e1", "event_type": "viewed", "doc_id": "d1"}) == 0
        assert cache.handle_event({"event_id": "e2", "event_type": "updated", "doc_id": "nope"}) == 0
        assert len(store.keys()) == 3

    def test_overwritten_key_follows_new_documents(self):
        cache, store = self._filled()
        cache.put("k1", "a2", doc_ids=["d7"], data_class=DATA_REGULATION)
        assert cache.handle_event({"event_id": "e1", "event_type": "updated", "doc_id": "d1"}) == 1  # только k2
        assert store.get("k1") is not None
        assert cache.handle_event({"event_id": "e2", "event_type": "updated", "doc_id": "d7"}) == 1
        assert store.get("k1") is None

    def test_invalidate_docs_batch_no_double_count(self):
        cache, store = self._filled()
        assert cache.invalidate_docs(["d1", "d2", "d3"]) == 3
        assert store.keys() == []

    def test_attach_to_event_bus(self):
        cache, store = self._filled()
        bus = InMemoryEventBus()
        sub_ids = cache.attach(bus)
        assert len(sub_ids) == 3
        bus.publish({"type": "document.updated", "event_id": "e1", "doc_id": "d1"})
        assert sorted(store.keys()) == ["k3"]
        bus.publish({"type": "document.deleted", "event_id": "e2", "doc_id": "d3"})
        assert store.keys() == []


@pytest.mark.integration
class TestRedisStore:
    """Redis-реализация EntryStore. Запустите вручную, когда поднимете Redis."""

    def test_redis_entry_store(self):
        pytest.skip("Требуется Redis — запустите вручную")


@pytest.mark.unit
def test_cache_entry_dataclass_defaults():
    entry = CacheEntry("k", "v", ("d1",), DATA_REGULATION, 0.0, 10.0)
    assert entry.swr_window_s == 0.0 and entry.negative is False
