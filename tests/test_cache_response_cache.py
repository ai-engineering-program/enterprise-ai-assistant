"""Тесты кеша ответов по точному совпадению (урок 6.2).

Unit-тесты запускаются без сервисов и без LLM:
    pytest tests/test_cache_response_cache.py -v -m unit
Часть 1 (нормализация, ключ, LRU, TTL, метрики) — задание 1; часть 2 (single-flight) — задание 2.
"""
from __future__ import annotations

import asyncio
import dataclasses

import pytest

from app.cache.response_cache import (
    DEGRADED_MAX_STALE_S,
    STATUS_BYPASS,
    STATUS_COALESCED,
    STATUS_HIT,
    STATUS_MISS,
    STATUS_STALE,
    CacheContext,
    CacheEntry,
    CacheMetrics,
    InMemoryLRUBackend,
    ResponseCache,
    SingleFlight,
    acl_scope_id,
    build_cache_key,
    normalize_query,
    serve_degraded,
)
from app.structured.contract import ContractResult


class FakeClock:
    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def make_ctx(**overrides) -> CacheContext:
    base = dict(model="strong-default", contract_fingerprint="fp-v1", tenant="acme", acl_scopes=("hr", "all"))
    base.update(overrides)
    return CacheContext(**base)


def ok_result(value="answer", **kw) -> ContractResult:
    return ContractResult(ok=True, value=value, **kw)


class FakeLLM:
    """Считает вызовы; ждёт ворота, чтобы можно было удержать «лидера» посреди вызова."""

    def __init__(self, result: ContractResult | None = None, *, gated: bool = False, error: Exception | None = None):
        self.calls = 0
        self.result = result if result is not None else ok_result()
        self.error = error
        self.gate = asyncio.Event()
        if not gated:
            self.gate.set()

    async def __call__(self) -> ContractResult:
        self.calls += 1
        await self.gate.wait()
        if self.error is not None:
            raise self.error
        return self.result


async def spin(times: int = 10) -> None:
    for _ in range(times):
        await asyncio.sleep(0)


# ==================================================================================================
# Часть 1
# ==================================================================================================


@pytest.mark.unit
class TestNormalize:
    def test_case_spaces_punctuation(self):
        variants = ["Как оформить отпуск?", "как  оформить отпуск", "  КАК оформить\tотпуск!!! ", "«Как» оформить отпуск."]
        assert len({normalize_query(v) for v in variants}) == 1
        assert normalize_query("Как оформить отпуск?") == "как оформить отпуск"

    def test_nbsp_and_newlines(self):
        assert normalize_query("где шаблон\nдоговора") == "где шаблон договора"

    def test_yo_folded(self):
        assert normalize_query("Сколько длится отпуск ёжика") == normalize_query("сколько длится отпуск ежика")

    def test_yo_protected_word_keeps_meaning(self):
        assert normalize_query("Всё оплачено?") != normalize_query("Все оплачено?")
        assert normalize_query("Всё оплачено?") == "всё оплачено"

    def test_numbers_and_dates_untouched(self):
        assert normalize_query("Счёт от 15.03.2024.") == "счет от 15.03.2024"
        assert normalize_query("сумма 1,5 млн") == "сумма 1,5 млн"
        assert normalize_query("ИНН 7707083893?") == "инн 7707083893"
        assert normalize_query("ООО-12") == "ооо-12"

    def test_different_numbers_stay_different(self):
        assert normalize_query("ИНН 7707083893") != normalize_query("ИНН 7707083839")
        assert normalize_query("сумма 1,5 млн") != normalize_query("сумма 15 млн")

    def test_word_order_is_not_changed(self):
        assert normalize_query("отпуск оформить как") != normalize_query("как оформить отпуск")

    def test_idempotent(self):
        for text in ["  Как   оформить ОТПУСК?! ", "Счёт от 15.03.2024.", "«Всё»"]:
            once = normalize_query(text)
            assert normalize_query(once) == once

    def test_empty_inputs(self):
        assert normalize_query("") == ""
        assert normalize_query("  ?!  ") == ""

    def test_fold_yo_can_be_disabled(self):
        assert normalize_query("Ёлка", fold_yo=False) == "ёлка"


@pytest.mark.unit
class TestCacheKey:
    def test_stable_and_hex(self):
        key = build_cache_key("Как оформить отпуск?", make_ctx())
        assert key == build_cache_key("Как оформить отпуск?", make_ctx())
        assert len(key) == 64 and int(key, 16) >= 0

    def test_normalization_variants_share_key(self):
        assert build_cache_key("Как оформить отпуск?", make_ctx()) == build_cache_key("как   оформить отпуск", make_ctx())

    @pytest.mark.parametrize(
        "override",
        [
            {"model": "mid-domestic"},
            {"contract_fingerprint": "fp-v2"},
            {"tenant": "globex"},
            {"acl_scopes": ("all",)},
            {"extra": "kb-2024-12"},
        ],
    )
    def test_each_part_changes_key(self, override):
        assert build_cache_key("q", make_ctx()) != build_cache_key("q", make_ctx(**override))

    def test_acl_order_and_duplicates_do_not_matter(self):
        a = build_cache_key("q", make_ctx(acl_scopes=("hr", "all")))
        b = build_cache_key("q", make_ctx(acl_scopes=("all", "hr", "hr")))
        assert a == b

    def test_acl_scope_id(self):
        assert acl_scope_id(["b", "a"]) == acl_scope_id(["a", "b", "a"])
        assert acl_scope_id(["a"]) != acl_scope_id(["b"])
        assert len(acl_scope_id([])) == 12

    def test_parts_cannot_shift_through_delimiter(self):
        k1 = build_cache_key("a", make_ctx(tenant="bc"))
        k2 = build_cache_key("ab", make_ctx(tenant="c"))
        assert k1 != k2

    def test_empty_tenant_rejected(self):
        with pytest.raises(ValueError):
            build_cache_key("q", make_ctx(tenant=""))

    def test_custom_normalizer_none_keeps_text_exact(self):
        assert build_cache_key("Q", make_ctx(), None) != build_cache_key("q", make_ctx(), None)


@pytest.mark.unit
class TestLRUBackend:
    @staticmethod
    def entry(v) -> CacheEntry:
        return CacheEntry(value=v, stored_at=0.0, ttl_s=10.0)

    def test_set_get_delete_len(self):
        b = InMemoryLRUBackend(max_entries=3)
        b.set("a", self.entry(1))
        assert b.get("a").value == 1
        assert b.get("zzz") is None
        assert len(b) == 1
        assert b.delete("a") is True and b.delete("a") is False
        assert len(b) == 0

    def test_evicts_least_recently_used(self):
        b = InMemoryLRUBackend(max_entries=2)
        b.set("a", self.entry(1))
        b.set("b", self.entry(2))
        b.get("a")                      # «a» стал свежим, «b» — самым старым
        b.set("c", self.entry(3))
        assert b.get("b") is None
        assert b.get("a") is not None and b.get("c") is not None
        assert b.evictions == 1 and len(b) == 2

    def test_overwrite_does_not_evict(self):
        b = InMemoryLRUBackend(max_entries=2)
        b.set("a", self.entry(1))
        b.set("b", self.entry(2))
        b.set("a", self.entry(10))
        assert len(b) == 2 and b.evictions == 0 and b.get("a").value == 10

    def test_invalid_size(self):
        with pytest.raises(ValueError):
            InMemoryLRUBackend(max_entries=0)


@pytest.mark.unit
class TestTTLAndLookup:
    def test_hit_then_expiry(self):
        clock = FakeClock()
        cache = ResponseCache(ttl_s=60, clock=clock)
        ctx = make_ctx()
        assert cache.lookup("q", ctx).status == STATUS_MISS
        assert cache.put("q", ctx, "ans", cost_rub=4.0) is True
        clock.advance(59)
        got = cache.lookup("Q?", ctx)
        assert got.status == STATUS_HIT and got.value == "ans" and got.age_s == pytest.approx(59)
        clock.advance(2)
        assert cache.lookup("q", ctx).status == STATUS_MISS
        assert len(cache.backend) == 0          # протухшая запись удалена

    def test_per_entry_ttl_override(self):
        clock = FakeClock()
        cache = ResponseCache(ttl_s=60, clock=clock)
        cache.put("q", make_ctx(), "ans", ttl_s=5)
        clock.advance(6)
        assert cache.lookup("q", make_ctx()).status == STATUS_MISS

    def test_stale_allowed_within_max_stale(self):
        clock = FakeClock()
        cache = ResponseCache(ttl_s=60, clock=clock)
        cache.put("q", make_ctx(), "ans", cost_rub=2.0)
        clock.advance(3600)
        got = cache.lookup("q", make_ctx(), max_stale_s=7200)
        assert got.status == STATUS_STALE and got.value == "ans"
        assert cache.metrics.stale_hits == 1
        assert len(cache.backend) == 1          # запись осталась
        clock.advance(7200)
        assert cache.lookup("q", make_ctx(), max_stale_s=7200).status == STATUS_MISS

    def test_different_context_is_miss(self):
        cache = ResponseCache()
        cache.put("q", make_ctx(), "ans")
        assert cache.lookup("q", make_ctx(contract_fingerprint="fp-v2")).status == STATUS_MISS
        assert cache.lookup("q", make_ctx(tenant="globex")).status == STATUS_MISS
        assert cache.lookup("q", make_ctx(acl_scopes=("finance",))).status == STATUS_MISS


@pytest.mark.unit
class TestCacheability:
    def test_user_specific_is_bypassed_and_not_stored(self):
        cache = ResponseCache()
        ctx = make_ctx(user_specific=True)
        assert cache.put("сколько у меня дней отпуска", ctx, "21") is False
        assert len(cache.backend) == 0
        assert cache.lookup("сколько у меня дней отпуска", ctx).status == STATUS_BYPASS
        assert cache.metrics.bypassed == 1

    def test_custom_classifier(self):
        cache = ResponseCache(cacheable=lambda query, ctx: "паспорт" not in query)
        assert cache.put("мой паспорт", make_ctx(), "x") is False
        assert cache.put("шаблон договора", make_ctx(), "x") is True


@pytest.mark.unit
class TestMetrics:
    def test_rates_and_savings(self):
        m = CacheMetrics(hits=40, misses=60, coalesced=0, saved_rub=40 * 3.0, spent_rub=60 * 1.0)
        assert m.total == 100
        assert m.hit_rate == pytest.approx(0.4)
        assert m.savings_share == pytest.approx(120 / 180)

    def test_effective_hit_rate_counts_coalesced_and_stale(self):
        m = CacheMetrics(hits=30, stale_hits=5, coalesced=15, misses=50, bypassed=100)
        assert m.total == 100                       # bypassed не входят
        assert m.hit_rate == pytest.approx(0.30)
        assert m.effective_hit_rate == pytest.approx(0.50)

    def test_empty_metrics(self):
        m = CacheMetrics()
        assert m.total == 0 and m.hit_rate == 0.0 and m.effective_hit_rate == 0.0 and m.savings_share == 0.0

    def test_lookup_counts_hits_and_saved(self):
        cache = ResponseCache()
        cache.lookup("q", make_ctx())
        cache.put("q", make_ctx(), "ans", cost_rub=4.05)
        cache.lookup("q", make_ctx())
        cache.lookup("q", make_ctx())
        assert (cache.metrics.hits, cache.metrics.misses) == (2, 1)
        assert cache.metrics.saved_rub == pytest.approx(8.1)

    def test_story_numbers(self):
        # 45 попаданий по 4,05 ₽ и 55 промахов по 1,4 ₽: кеш «съедает» ≈70% расходов
        m = CacheMetrics(hits=45, misses=55, saved_rub=45 * 4.05, spent_rub=55 * 1.4)
        assert round(m.savings_share, 2) == 0.70


# ==================================================================================================
# Часть 2
# ==================================================================================================


@pytest.mark.unit
class TestSingleFlight:
    def test_concurrent_calls_run_once(self):
        async def scenario():
            sf = SingleFlight()
            calls = 0
            gate = asyncio.Event()

            async def fn():
                nonlocal calls
                calls += 1
                await gate.wait()
                return "v"

            tasks = [asyncio.create_task(sf.do("k", fn)) for _ in range(10)]
            await spin()
            assert sf.inflight == 1
            gate.set()
            results = await asyncio.gather(*tasks)
            return calls, results, sf.inflight

        calls, results, inflight = asyncio.run(scenario())
        assert calls == 1
        assert [r[0] for r in results] == ["v"] * 10
        assert sum(1 for _, leader in results if leader) == 1
        assert inflight == 0

    def test_different_keys_do_not_block_each_other(self):
        async def scenario():
            sf = SingleFlight()
            calls = []

            async def make(name):
                async def fn():
                    calls.append(name)
                    return name
                return fn

            a, b = await asyncio.gather(sf.do("a", await make("a")), sf.do("b", await make("b")))
            return calls, a, b

        calls, a, b = asyncio.run(scenario())
        assert sorted(calls) == ["a", "b"] and a[0] == "a" and b[0] == "b"

    def test_exception_reaches_everyone_and_key_is_released(self):
        async def scenario():
            sf = SingleFlight()
            gate = asyncio.Event()
            calls = 0

            async def bad():
                nonlocal calls
                calls += 1
                await gate.wait()
                raise RuntimeError("provider down")

            async def good():
                return "ok"

            tasks = [asyncio.create_task(sf.do("k", bad)) for _ in range(5)]
            await spin()
            gate.set()
            results = await asyncio.gather(*tasks, return_exceptions=True)
            again = await sf.do("k", good)          # ключ освобождён, новый вызов возможен
            return calls, results, again, sf.inflight

        calls, results, again, inflight = asyncio.run(scenario())
        assert calls == 1
        assert all(isinstance(r, RuntimeError) for r in results)
        assert again == ("ok", True) and inflight == 0

    def test_cancelled_waiter_does_not_break_others(self):
        async def scenario():
            sf = SingleFlight()
            gate = asyncio.Event()
            calls = 0

            async def fn():
                nonlocal calls
                calls += 1
                await gate.wait()
                return "v"

            leader = asyncio.create_task(sf.do("k", fn))
            await spin()
            waiter = asyncio.create_task(sf.do("k", fn))
            await spin()
            leader.cancel()                         # отменили вызывающего лидера, но не сам вызов
            await spin()
            gate.set()
            value, is_leader = await waiter
            return calls, value, is_leader

        calls, value, is_leader = asyncio.run(scenario())
        assert calls == 1 and value == "v" and is_leader is False


@pytest.mark.unit
class TestGetOrCompute:
    def test_n_concurrent_misses_one_llm_call(self):
        async def scenario():
            llm = FakeLLM(ok_result({"answer": 1}, input_tokens=1000, output_tokens=250), gated=True)
            cache = ResponseCache(cost_fn=lambda r: 4.05)
            ctx = make_ctx()
            tasks = [asyncio.create_task(cache.get_or_compute("Как оформить отпуск?", ctx, llm)) for _ in range(30)]
            await spin()
            llm.gate.set()
            outcomes = await asyncio.gather(*tasks)
            return llm, cache, outcomes

        llm, cache, outcomes = asyncio.run(scenario())
        assert llm.calls == 1
        assert all(o.value == {"answer": 1} for o in outcomes)
        statuses = [o.status for o in outcomes]
        assert statuses.count(STATUS_MISS) == 1 and statuses.count(STATUS_COALESCED) == 29
        m = cache.metrics
        assert (m.misses, m.coalesced, m.hits) == (1, 29, 0)
        assert m.effective_hit_rate == pytest.approx(29 / 30)
        assert m.spent_rub == pytest.approx(4.05)
        assert m.saved_rub == pytest.approx(29 * 4.05)

    def test_spelling_variants_are_coalesced_too(self):
        async def scenario():
            llm = FakeLLM(gated=True)
            cache = ResponseCache()
            variants = ["Как оформить отпуск?", "как оформить  отпуск", "КАК ОФОРМИТЬ ОТПУСК!"]
            tasks = [asyncio.create_task(cache.get_or_compute(v, make_ctx(), llm)) for v in variants]
            await spin()
            llm.gate.set()
            await asyncio.gather(*tasks)
            return llm

        assert asyncio.run(scenario()).calls == 1

    def test_second_call_is_hit(self):
        async def scenario():
            llm = FakeLLM()
            cache = ResponseCache(cost_fn=lambda r: 2.0)
            first = await cache.get_or_compute("q", make_ctx(), llm)
            second = await cache.get_or_compute("q", make_ctx(), llm)
            return llm, cache, first, second

        llm, cache, first, second = asyncio.run(scenario())
        assert llm.calls == 1
        assert (first.status, first.stored) == (STATUS_MISS, True)
        assert second.status == STATUS_HIT and second.value == "answer"
        assert cache.metrics.saved_rub == pytest.approx(2.0)

    def test_different_keys_call_llm_separately(self):
        async def scenario():
            llm = FakeLLM()
            cache = ResponseCache()
            await asyncio.gather(
                cache.get_or_compute("q1", make_ctx(), llm),
                cache.get_or_compute("q2", make_ctx(), llm),
                cache.get_or_compute("q1", make_ctx(tenant="globex"), llm),
            )
            return llm

        assert asyncio.run(scenario()).calls == 3

    def test_invalid_result_is_not_cached(self):
        async def scenario():
            bad = ContractResult(ok=False, value=None, raw_text='{"amount": ')
            llm = FakeLLM(bad)
            cache = ResponseCache()
            first = await cache.get_or_compute("q", make_ctx(), llm)
            second = await cache.get_or_compute("q", make_ctx(), llm)
            return llm, cache, first, second

        llm, cache, first, second = asyncio.run(scenario())
        assert llm.calls == 2                      # невалидное не запомнили: второй запрос снова идёт в LLM
        assert first.stored is False and first.result.ok is False
        assert len(cache.backend) == 0
        assert cache.metrics.rejected == 2

    def test_waiters_share_invalid_result_without_extra_calls(self):
        async def scenario():
            llm = FakeLLM(ContractResult(ok=False), gated=True)
            cache = ResponseCache()
            tasks = [asyncio.create_task(cache.get_or_compute("q", make_ctx(), llm)) for _ in range(5)]
            await spin()
            llm.gate.set()
            outcomes = await asyncio.gather(*tasks)
            return llm, cache, outcomes

        llm, cache, outcomes = asyncio.run(scenario())
        assert llm.calls == 1
        assert all(o.result is not None and o.result.ok is False for o in outcomes)
        assert len(cache.backend) == 0 and cache.metrics.rejected == 1

    def test_exception_not_cached_and_counted(self):
        async def scenario():
            cache = ResponseCache()
            bad = FakeLLM(error=RuntimeError("429"))
            with pytest.raises(RuntimeError):
                await cache.get_or_compute("q", make_ctx(), bad)
            good = FakeLLM()
            outcome = await cache.get_or_compute("q", make_ctx(), good)
            return cache, outcome, good

        cache, outcome, good = asyncio.run(scenario())
        assert cache.metrics.errors == 1
        assert outcome.status == STATUS_MISS and good.calls == 1
        assert cache.single_flight.inflight == 0

    def test_schema_version_in_key_invalidates(self):
        async def scenario():
            llm = FakeLLM()
            cache = ResponseCache()
            await cache.get_or_compute("q", make_ctx(contract_fingerprint="fp-v1"), llm)
            await cache.get_or_compute("q", make_ctx(contract_fingerprint="fp-v2"), llm)
            await cache.get_or_compute("q", make_ctx(contract_fingerprint="fp-v1"), llm)
            return llm

        assert asyncio.run(scenario()).calls == 2   # v1 (miss), v2 (miss), v1 снова (hit)

    def test_user_specific_bypasses_cache_and_single_flight(self):
        async def scenario():
            llm = FakeLLM()
            cache = ResponseCache()
            ctx = make_ctx(user_specific=True)
            a = await cache.get_or_compute("мой отпуск", ctx, llm)
            b = await cache.get_or_compute("мой отпуск", ctx, llm)
            return llm, cache, a, b

        llm, cache, a, b = asyncio.run(scenario())
        assert llm.calls == 2 and a.status == b.status == STATUS_BYPASS
        assert len(cache.backend) == 0 and cache.metrics.bypassed == 2

    def test_ttl_expiry_triggers_new_call(self):
        async def scenario():
            clock = FakeClock()
            llm = FakeLLM()
            cache = ResponseCache(ttl_s=60, clock=clock)
            await cache.get_or_compute("q", make_ctx(), llm)
            clock.advance(61)
            await cache.get_or_compute("q", make_ctx(), llm)
            return llm

        assert asyncio.run(scenario()).calls == 2

    def test_leader_rechecks_cache_before_calling_llm(self):
        class LateBackend(InMemoryLRUBackend):
            """Первый get «не видит» запись (как будто её записали, пока мы ждали), следующие видят."""

            def __init__(self):
                super().__init__()
                self.reads = 0

            def get(self, key):
                self.reads += 1
                return None if self.reads == 1 else super().get(key)

        async def scenario():
            backend = LateBackend()
            cache = ResponseCache(backend=backend)
            backend.set(cache.key_for("q", make_ctx()), CacheEntry("cached", stored_at=cache.clock(), ttl_s=60))
            llm = FakeLLM()
            outcome = await cache.get_or_compute("q", make_ctx(), llm)
            return llm, outcome

        llm, outcome = asyncio.run(scenario())
        assert llm.calls == 0
        assert outcome.value == "cached" and outcome.status == STATUS_HIT


@pytest.mark.unit
class TestServeDegraded:
    def test_use_cache_false_bypasses(self):
        cache = ResponseCache()
        cache.put("q", make_ctx(), "ans")
        assert serve_degraded(cache, "q", make_ctx(), use_cache=False).status == STATUS_BYPASS

    def test_fresh_and_stale_and_too_old(self):
        clock = FakeClock()
        cache = ResponseCache(ttl_s=3600, clock=clock)
        cache.put("q", make_ctx(), "ans")
        assert serve_degraded(cache, "q", make_ctx(), use_cache=True).status == STATUS_HIT
        clock.advance(3 * 3600)                    # старше TTL на 2 часа, допустимо до 6
        got = serve_degraded(cache, "q", make_ctx(), use_cache=True)
        assert got.status == STATUS_STALE and got.value == "ans" and got.age_s == pytest.approx(3 * 3600)
        clock.advance(DEGRADED_MAX_STALE_S)
        assert serve_degraded(cache, "q", make_ctx(), use_cache=True).status == STATUS_MISS

    def test_custom_max_stale(self):
        clock = FakeClock()
        cache = ResponseCache(ttl_s=60, clock=clock)
        cache.put("q", make_ctx(), "ans")
        clock.advance(600)
        assert serve_degraded(cache, "q", make_ctx(), use_cache=True, max_stale_s=100).status == STATUS_MISS
        cache.put("q", make_ctx(), "ans")
        clock.advance(120)
        assert serve_degraded(cache, "q", make_ctx(), use_cache=True, max_stale_s=100).status == STATUS_STALE


@pytest.mark.unit
def test_context_is_frozen():
    ctx = make_ctx()
    with pytest.raises(dataclasses.FrozenInstanceError):
        ctx.tenant = "other"  # type: ignore[misc]


@pytest.mark.integration
class TestResponseCacheIntegration:
    """Нужен реальный backend (например, Redis с тем же интерфейсом ResponseBackend)."""

    def test_with_real_backend(self):
        pytest.skip("Requires a real backend — run manually")
