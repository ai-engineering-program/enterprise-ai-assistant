import pytest

from app.cache.semantic_cache import (
    CachedEmbedder,
    CacheScope,
    GuardRule,
    LabeledPair,
    QueryGuard,
    ScoredPair,
    SemanticAnswerCache,
    break_even_false_hit_rate,
    extract_years,
    net_saving_per_request,
    normalize_query,
    partition_key,
    pick_threshold,
    score_pairs,
    threshold_curve,
)

# Детерминированные 2D-векторы: косинус считается в уме, моделей и сети нет.
VECTORS = {
    "сколько дней отпуска положено сотруднику": [1.0, 0.0],
    "какой отпуск положен сотруднику": [0.97, 0.2431],  # cos ~ 0.97 к первому
    "как оформить командировку": [0.0, 1.0],
    "регламент командировок 2024": [0.02, 1.0],
    "регламент командировок 2025": [0.0, 1.0],
}


class FakeEmbedder:
    def __init__(self, vectors: dict[str, list[float]] | None = None) -> None:
        self.vectors = vectors or VECTORS
        self.calls: list[str] = []

    def embed(self, text: str) -> list[float]:
        self.calls.append(text)
        return list(self.vectors[normalize_query(text)])


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


HR = CacheScope(tenant="acme", acl_scope="all-staff")


@pytest.mark.unit
class TestCachedEmbedder:
    def test_same_normalized_text_calls_embedder_once(self):
        fake = FakeEmbedder()
        cached = CachedEmbedder(fake)
        v1 = cached.embed("Как оформить командировку?")
        v2 = cached.embed("  как оформить   командировку ")
        assert v1 == v2
        assert len(fake.calls) == 1
        assert cached.underlying_calls == 1
        assert cached.calls_saved == 1
        assert cached.hit_rate == pytest.approx(0.5)

    def test_hit_rate_zero_without_calls(self):
        assert CachedEmbedder(FakeEmbedder()).hit_rate == 0.0

    def test_lru_eviction(self):
        fake = FakeEmbedder()
        cached = CachedEmbedder(fake, max_size=2)
        cached.embed("как оформить командировку")
        cached.embed("регламент командировок 2024")
        cached.embed("как оформить командировку")  # освежили: самая давняя теперь 2024
        cached.embed("регламент командировок 2025")  # вытесняет 2024
        before = cached.underlying_calls
        cached.embed("как оформить командировку")
        assert cached.underlying_calls == before  # осталась в кеше
        cached.embed("регламент командировок 2024")
        assert cached.underlying_calls == before + 1  # была вытеснена


@pytest.mark.unit
class TestQueryGuard:
    @pytest.mark.parametrize(
        "query",
        [
            "Сколько дней отпуска осталось у меня?",
            "Какой мой остаток отпуска",
            "Покажи мои заявки",
        ],
    )
    def test_personal_queries_blocked(self, query):
        verdict = QueryGuard().check(query)
        assert verdict.cacheable is False
        assert "personal" in verdict.reasons

    @pytest.mark.parametrize(
        "query",
        [
            "Какой курс сегодня?",
            "Что изменилось в этом году в регламенте",
            "Какая текущая версия регламента",
        ],
    )
    def test_relative_time_blocked(self, query):
        verdict = QueryGuard().check(query)
        assert verdict.cacheable is False
        assert "relative_time" in verdict.reasons

    def test_neutral_and_explicit_year_allowed(self):
        guard = QueryGuard()
        assert guard.check("Сколько дней отпуска положено сотруднику").cacheable is True
        assert guard.check("Регламент командировок 2025").cacheable is True

    def test_all_reasons_collected(self):
        verdict = QueryGuard().check("Сколько отпуска у меня осталось сегодня")
        assert verdict.reasons == ("personal", "relative_time")

    def test_extra_rule(self):
        guard = QueryGuard(extra_rules=(GuardRule("salary", r"\bзарплат\w*"),))
        verdict = guard.check("Какая зарплата у главбуха")
        assert verdict.cacheable is False
        assert verdict.reasons == ("salary",)


@pytest.mark.unit
class TestExtractYears:
    def test_years_from_text_and_dates(self):
        assert extract_years("Приказ от 12.03.2025 и регламент 2024, затем снова 2025") == ("2024", "2025")

    def test_no_years(self):
        assert extract_years("как оформить командировку") == ()

    def test_long_numbers_are_not_years(self):
        assert extract_years("счёт 120250 и номер 20251") == ()


@pytest.mark.unit
class TestPartitionKey:
    def test_partitions_differ_by_every_component(self):
        base = partition_key(HR, ())
        assert base != partition_key(CacheScope("other", "all-staff"), ())
        assert base != partition_key(CacheScope("acme", "hr-managers"), ())
        assert base != partition_key(CacheScope("acme", "all-staff", "v2"), ())
        assert base != partition_key(HR, ("2025",))


@pytest.mark.unit
class TestSemanticAnswerCache:
    def make(self, **kwargs):
        fake = FakeEmbedder()
        cache = SemanticAnswerCache(fake, threshold=0.95, **kwargs)
        return cache, fake

    def test_paraphrase_hits_within_same_scope(self):
        cache, _ = self.make()
        assert cache.put("Сколько дней отпуска положено сотруднику", "28 календарных дней", HR) is True
        result = cache.get("Какой отпуск положен сотруднику", HR)
        assert result.hit is True
        assert result.status == "hit"
        assert result.answer == "28 календарных дней"
        assert result.similarity == pytest.approx(0.97, abs=1e-3)

    def test_threshold_is_respected(self):
        fake = FakeEmbedder()
        cache = SemanticAnswerCache(fake, threshold=0.98)
        cache.put("Сколько дней отпуска положено сотруднику", "28 дней", HR)
        result = cache.get("Какой отпуск положен сотруднику", HR)
        assert result.status == "miss"
        assert result.answer is None
        assert result.similarity == pytest.approx(0.97, abs=1e-3)

    def test_tenant_isolation(self):
        cache, _ = self.make()
        cache.put("Сколько дней отпуска положено сотруднику", "28 дней", HR)
        other = CacheScope(tenant="globex", acl_scope="all-staff")
        assert cache.get("Сколько дней отпуска положено сотруднику", other).status == "miss"

    def test_acl_isolation(self):
        cache, _ = self.make()
        managers = CacheScope("acme", "hr-managers")
        cache.put("Сколько дней отпуска положено сотруднику", "ответ для HR", managers)
        assert cache.get("Сколько дней отпуска положено сотруднику", HR).status == "miss"
        assert cache.get("Сколько дней отпуска положено сотруднику", managers).hit is True

    def test_policy_version_isolation(self):
        cache, _ = self.make()
        v1 = CacheScope("acme", "all-staff", "v1")
        v2 = CacheScope("acme", "all-staff", "v2")
        cache.put("Сколько дней отпуска положено сотруднику", "по v1", v1)
        assert cache.get("Сколько дней отпуска положено сотруднику", v2).status == "miss"

    def test_explicit_year_separates_partitions(self):
        cache, _ = self.make()
        cache.put("Регламент командировок 2024", "правила 2024", HR)
        # Векторы 2024 и 2025 почти совпадают (cos ~ 0.9998), но годы разные.
        assert cache.get("Регламент командировок 2025", HR).status == "miss"
        assert cache.get("Регламент командировок 2024", HR).answer == "правила 2024"

    def test_personal_query_is_bypassed_without_embedding(self):
        cache, fake = self.make()
        assert cache.put("Сколько дней отпуска осталось у меня", "чужой остаток", HR) is False
        result = cache.get("Сколько дней отпуска осталось у меня", HR)
        assert result.status == "bypass"
        assert result.answer is None
        assert "personal" in result.reasons
        assert fake.calls == []  # даже эмбеддер не вызывался
        stats = cache.stats()
        assert stats.bypasses == 1
        assert stats.size == 0

    def test_ttl_expiry(self):
        clock = FakeClock()
        cache, _ = self.make(ttl_seconds=60.0, clock=clock)
        cache.put("Как оформить командировку", "через портал", HR)
        clock.now += 30
        assert cache.get("Как оформить командировку", HR).hit is True
        clock.now += 61
        assert cache.get("Как оформить командировку", HR).status == "miss"
        assert cache.stats().size == 0

    def test_lru_eviction_per_partition(self):
        cache, _ = self.make(max_size_per_partition=2)
        cache.put("Как оформить командировку", "a", HR)
        cache.put("Сколько дней отпуска положено сотруднику", "b", HR)
        cache.get("Как оформить командировку", HR)  # освежили "a"
        cache.put("Какой отпуск положен сотруднику", "c", HR)  # вытесняет "b"
        assert cache.stats().size == 2
        assert cache.get("Как оформить командировку", HR).answer == "a"
        assert cache.get("Сколько дней отпуска положено сотруднику", HR).answer != "b"

    def test_put_same_query_replaces_answer(self):
        cache, _ = self.make()
        cache.put("Как оформить командировку", "старый", HR)
        cache.put("как оформить командировку?", "новый", HR)
        assert cache.stats().size == 1
        assert cache.get("Как оформить командировку", HR).answer == "новый"

    def test_stats_and_embedding_cache_savings(self):
        cache, fake = self.make()
        assert cache.get("Как оформить командировку", HR).status == "miss"  # эмбеддинг посчитан
        cache.put("Как оформить командировку", "через портал", HR)  # эмбеддинг из кеша
        assert cache.get("Как оформить командировку", HR).hit is True  # снова из кеша
        stats = cache.stats()
        assert (stats.hits, stats.misses, stats.bypasses) == (1, 1, 0)
        assert stats.hit_rate == pytest.approx(0.5)
        assert stats.embed_calls == 1
        assert stats.embed_calls_saved == 2
        assert len(fake.calls) == 1


@pytest.mark.unit
class TestCalibration:
    SCORED = [
        ScoredPair(0.99, True),
        ScoredPair(0.95, True),
        ScoredPair(0.90, True),
        ScoredPair(0.93, False),
        ScoredPair(0.80, False),
    ]

    def test_score_pairs_uses_embedder(self):
        pairs = [
            LabeledPair("сколько дней отпуска положено сотруднику", "какой отпуск положен сотруднику", True),
            LabeledPair("сколько дней отпуска положено сотруднику", "как оформить командировку", False),
        ]
        scored = score_pairs(pairs, FakeEmbedder())
        assert scored[0].similarity == pytest.approx(0.97, abs=1e-3)
        assert scored[0].is_duplicate is True
        assert scored[1].similarity == pytest.approx(0.0, abs=1e-9)
        assert scored[1].is_duplicate is False

    def test_curve_values(self):
        curve = threshold_curve(self.SCORED)
        assert [p.threshold for p in curve] == [0.80, 0.90, 0.93, 0.95, 0.99]
        first, second, third, fourth, last = curve
        assert (first.tp, first.fp, first.fn) == (3, 2, 0)
        assert first.precision == pytest.approx(0.6)
        assert first.recall == pytest.approx(1.0)
        assert (second.tp, second.fp, second.fn) == (3, 1, 0)
        assert (third.tp, third.fp, third.fn) == (2, 1, 1)
        assert (fourth.tp, fourth.fp, fourth.fn) == (2, 0, 1)
        assert fourth.precision == pytest.approx(1.0)
        assert fourth.recall == pytest.approx(2 / 3)
        assert (last.tp, last.fp, last.fn) == (1, 0, 2)
        assert last.recall == pytest.approx(1 / 3)

    def test_pick_threshold_maximizes_recall_under_precision_target(self):
        curve = threshold_curve(self.SCORED)
        assert pick_threshold(curve, min_precision=0.75).threshold == 0.90
        assert pick_threshold(curve, min_precision=0.9).threshold == 0.95
        assert pick_threshold(curve, min_precision=1.0).threshold == 0.95

    def test_pick_threshold_none_when_unreachable(self):
        scored = [ScoredPair(0.5, True), ScoredPair(0.9, False)]
        assert pick_threshold(threshold_curve(scored), min_precision=0.9) is None


@pytest.mark.unit
class TestEconomics:
    KWARGS = dict(
        correct_hit_rate=0.30,
        false_hit_rate=0.02,
        gen_cost_rub=6.0,
        false_hit_cost_rub=50.0,
        embed_cost_rub=0.05,
    )

    def test_net_saving_without_embedding_cache(self):
        # 0.30*6 - 0.02*50 - 0.05 = 1.8 - 1.0 - 0.05
        assert net_saving_per_request(**self.KWARGS) == pytest.approx(0.75)

    def test_embedding_cache_and_bypass_reduce_embed_cost(self):
        value = net_saving_per_request(**self.KWARGS, embed_cache_hit_rate=0.4)
        assert value == pytest.approx(0.77)
        value = net_saving_per_request(**self.KWARGS, embed_cache_hit_rate=0.4, bypass_share=0.5)
        assert value == pytest.approx(1.8 - 1.0 - 0.5 * 0.6 * 0.05)

    def test_false_hits_can_make_cache_unprofitable(self):
        kwargs = dict(self.KWARGS, false_hit_rate=0.05)
        assert net_saving_per_request(**kwargs) < 0

    def test_break_even_false_hit_rate(self):
        value = break_even_false_hit_rate(
            correct_hit_rate=0.30,
            gen_cost_rub=6.0,
            false_hit_cost_rub=50.0,
            embed_cost_rub=0.05,
            embed_cache_hit_rate=0.4,
        )
        assert value == pytest.approx((1.8 - 0.03) / 50.0)

    def test_break_even_infinite_when_false_hit_is_free(self):
        value = break_even_false_hit_rate(
            correct_hit_rate=0.3, gen_cost_rub=6.0, false_hit_cost_rub=0.0, embed_cost_rub=0.05
        )
        assert value == float("inf")

    def test_break_even_negative_when_embedding_exceeds_savings(self):
        value = break_even_false_hit_rate(
            correct_hit_rate=0.001, gen_cost_rub=1.0, false_hit_cost_rub=10.0, embed_cost_rub=0.05
        )
        assert value < 0

    def test_invalid_rates_rejected(self):
        with pytest.raises(ValueError):
            net_saving_per_request(**dict(self.KWARGS, correct_hit_rate=1.2))
        with pytest.raises(ValueError):
            net_saving_per_request(**dict(self.KWARGS, embed_cost_rub=-1.0))


@pytest.mark.integration
class TestSemanticCacheIntegration:
    """Нужна реальная модель эмбеддингов: запускайте вручную."""

    def test_calibration_on_real_embedder(self):
        pytest.skip("Requires a real embedding model - run manually")
