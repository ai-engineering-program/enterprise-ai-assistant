import pytest

from app.economics.cache_economics import (
    SECONDS_PER_MONTH,
    CacheScenario,
    LogEntry,
    breakeven_hit_rate,
    breakeven_volume,
    estimate_from_shadow,
    generate_zipf_log,
    hit_rate_by_ttl,
    net_savings,
    repeat_ceiling,
    saved_cost_per_hit_rub,
    simulate_cache,
)

# Цены strong-default из app/routing/models.yaml, ₽ за млн токенов
PRICE_IN, PRICE_OUT = 2700.0, 5400.0

# Допущения урока (не рыночные цены): кластер Redis и мониторинг, эмбеддинг запроса, цена ошибки
INFRA_RUB = 180_000.0
EMBED_RUB = 0.02
FALSE_SHARE = 0.02
FALSE_COST_RUB = 150.0


def fake_cost_fn(model: str, input_tokens: int, output_tokens: int) -> float:
    return (input_tokens * PRICE_IN + output_tokens * PRICE_OUT) / 1_000_000


def story_scenario(hit_rate: float) -> CacheScenario:
    # Корпоративный ассистент: 200 000 запросов в месяц, ответ 4 000 токенов на входе и 500 на выходе
    return CacheScenario(
        requests_per_month=200_000,
        hit_rate=hit_rate,
        saved_cost_per_hit_rub=13.5,
        infra_rub_month=INFRA_RUB,
        embedding_cost_per_request_rub=EMBED_RUB,
        false_hit_share=FALSE_SHARE,
        false_hit_cost_rub=FALSE_COST_RUB,
    )


def make_log(*pairs: tuple[str, float]) -> list[LogEntry]:
    return [LogEntry(key, ts) for key, ts in pairs]


@pytest.mark.unit
class TestScenarioValidation:
    def test_invalid_scenarios_raise(self):
        with pytest.raises(ValueError):
            CacheScenario(100, 1.5, 1.0, 0.0)
        with pytest.raises(ValueError):
            CacheScenario(100, 0.5, -1.0, 0.0)
        with pytest.raises(ValueError):
            CacheScenario(-1, 0.5, 1.0, 0.0)


@pytest.mark.unit
class TestNetSavings:
    def test_saved_cost_per_hit(self):
        assert saved_cost_per_hit_rub(fake_cost_fn, "strong-default", 4000, 500) == pytest.approx(13.5)

    def test_negative_tokens_rejected(self):
        with pytest.raises(ValueError):
            saved_cost_per_hit_rub(fake_cost_fn, "strong-default", -1, 500)

    def test_story_scenario_loses_money_at_6_percent(self):
        b = net_savings(story_scenario(0.06))
        assert b.gross_saving_rub == pytest.approx(162_000)
        assert b.infra_rub == pytest.approx(180_000)
        assert b.embedding_rub == pytest.approx(4_000)
        assert b.false_hit_loss_rub == pytest.approx(36_000)
        assert b.net_rub == pytest.approx(-58_000)

    def test_good_hit_rate_pays_off(self):
        b = net_savings(story_scenario(0.35))
        # 200000 * 0.35 * (13.5 - 0.02 * 150) - 180000 - 4000
        assert b.net_rub == pytest.approx(200_000 * 0.35 * 10.5 - 184_000)
        assert b.net_rub > 0

    def test_embeddings_are_paid_on_every_request_even_at_zero_hits(self):
        b = net_savings(story_scenario(0.0))
        assert b.gross_saving_rub == 0
        assert b.embedding_rub == pytest.approx(4_000)
        assert b.net_rub == pytest.approx(-184_000)

    def test_exact_key_cache_has_no_embedding_and_false_hits(self):
        s = CacheScenario(200_000, 0.06, 13.5, 0.0)
        assert net_savings(s).net_rub == pytest.approx(162_000)


@pytest.mark.unit
class TestBreakeven:
    KW = dict(
        saved_cost_per_hit_rub=13.5,
        infra_rub_month=INFRA_RUB,
        embedding_cost_per_request_rub=EMBED_RUB,
        false_hit_share=FALSE_SHARE,
        false_hit_cost_rub=FALSE_COST_RUB,
    )

    def test_breakeven_hit_rate_story(self):
        h = breakeven_hit_rate(requests_per_month=200_000, **self.KW)
        assert h == pytest.approx(184_000 / (200_000 * 10.5))
        assert 0.06 < h < 0.09

    def test_net_is_zero_at_breakeven(self):
        h = breakeven_hit_rate(requests_per_month=200_000, **self.KW)
        assert net_savings(story_scenario(h)).net_rub == pytest.approx(0, abs=1e-6)

    def test_low_volume_needs_impossible_hit_rate(self):
        h = breakeven_hit_rate(requests_per_month=10_000, **self.KW)
        assert h is not None and h > 1.0

    def test_never_pays_if_false_hit_costs_more_than_saving(self):
        assert breakeven_hit_rate(
            requests_per_month=200_000,
            saved_cost_per_hit_rub=13.5,
            infra_rub_month=1000.0,
            false_hit_share=0.1,
            false_hit_cost_rub=200.0,
        ) is None

    def test_zero_volume(self):
        assert breakeven_hit_rate(requests_per_month=0, **self.KW) is None

    def test_breakeven_volume_at_6_percent(self):
        n = breakeven_volume(hit_rate=0.06, **self.KW)
        assert n == 295_082  # 180000 / (0.06 * 10.5 - 0.02), округление вверх
        assert net_savings(CacheScenario(n, 0.06, 13.5, INFRA_RUB, EMBED_RUB, FALSE_SHARE, FALSE_COST_RUB)).net_rub >= 0

    def test_breakeven_volume_none_when_embeddings_eat_saving(self):
        # 0.01 * 10.5 = 0.105 ₽ на запрос, а эмбеддинг стоит 0.2 ₽: растущий объём только углубляет убыток
        assert breakeven_volume(
            hit_rate=0.01,
            saved_cost_per_hit_rub=13.5,
            infra_rub_month=INFRA_RUB,
            embedding_cost_per_request_rub=0.2,
            false_hit_share=FALSE_SHARE,
            false_hit_cost_rub=FALSE_COST_RUB,
        ) is None


@pytest.mark.unit
class TestZipfLog:
    def test_deterministic_for_same_seed(self):
        a = generate_zipf_log(500, 100, exponent=1.0, seed=7)
        b = generate_zipf_log(500, 100, exponent=1.0, seed=7)
        assert a == b

    def test_different_seed_differs(self):
        assert generate_zipf_log(500, 100, seed=1) != generate_zipf_log(500, 100, seed=2)

    def test_shape_and_timestamps(self):
        log = generate_zipf_log(1000, 50, duration_s=1000.0, key_prefix="k")
        assert len(log) == 1000
        assert log[0].timestamp == 0.0
        assert log[1].timestamp == pytest.approx(1.0)
        assert all(a.timestamp <= b.timestamp for a, b in zip(log, log[1:]))
        ranks = {int(e.key[1:]) for e in log}
        assert min(ranks) >= 1 and max(ranks) <= 50

    def test_head_is_heavier_than_tail(self):
        log = generate_zipf_log(5000, 200, exponent=1.0, seed=3)
        counts: dict[str, int] = {}
        for e in log:
            counts[e.key] = counts.get(e.key, 0) + 1
        assert counts["q1"] > counts.get("q100", 0) * 5

    def test_does_not_touch_global_random(self):
        import random

        random.seed(123)
        expected = random.random()
        random.seed(123)
        generate_zipf_log(100, 10, seed=5)
        assert random.random() == expected

    @pytest.mark.parametrize("kwargs", [dict(n_requests=0, n_keys=5), dict(n_requests=5, n_keys=0), dict(n_requests=5, n_keys=5, exponent=-1.0), dict(n_requests=5, n_keys=5, duration_s=0)])
    def test_invalid_args(self, kwargs):
        with pytest.raises(ValueError):
            generate_zipf_log(**kwargs)


@pytest.mark.unit
class TestSimulateCache:
    def test_lru_and_evictions(self):
        log = make_log(("a", 0), ("b", 1), ("a", 2), ("c", 3), ("a", 4), ("b", 5))
        r = simulate_cache(log, capacity=2, ttl_s=None)
        assert (r.requests, r.hits, r.misses) == (6, 2, 4)
        assert r.evictions == 2
        assert r.hit_rate == pytest.approx(1 / 3)

    def test_ttl_expiry_counts_as_miss(self):
        log = make_log(("x", 0), ("x", 50), ("x", 100))
        r = simulate_cache(log, capacity=10, ttl_s=60)
        # TTL считается от записи, а не от последнего обращения: на 100-й секунде запись мертва
        assert (r.hits, r.misses, r.expired) == (1, 2, 1)

    def test_rewrite_after_expiry_starts_new_ttl(self):
        log = make_log(("x", 0), ("x", 100), ("x", 150))
        r = simulate_cache(log, capacity=10, ttl_s=60)
        assert r.hits == 1  # 100 — промах и перезапись, 150 — попадание

    def test_unordered_log_rejected(self):
        with pytest.raises(ValueError):
            simulate_cache(make_log(("a", 5), ("a", 1)), capacity=2, ttl_s=None)

    def test_invalid_params(self):
        log = make_log(("a", 0))
        with pytest.raises(ValueError):
            simulate_cache(log, capacity=0, ttl_s=None)
        with pytest.raises(ValueError):
            simulate_cache(log, capacity=1, ttl_s=0)
        with pytest.raises(ValueError):
            simulate_cache([], capacity=1, ttl_s=None)

    def test_infinite_cache_reaches_repeat_ceiling(self):
        log = generate_zipf_log(3000, 300, exponent=1.0, seed=11)
        r = simulate_cache(log, capacity=300, ttl_s=None)
        assert r.hit_rate == pytest.approx(repeat_ceiling(log))

    def test_larger_capacity_never_hurts_lru(self):
        log = generate_zipf_log(3000, 500, exponent=0.8, seed=5)
        rates = [simulate_cache(log, capacity=c, ttl_s=None).hit_rate for c in (10, 50, 200, 500)]
        assert rates == sorted(rates)
        assert rates[0] < rates[-1]


@pytest.mark.unit
class TestDistributionAndTtl:
    def test_repeat_ceiling_simple(self):
        assert repeat_ceiling(make_log(("a", 0), ("b", 1), ("a", 2), ("a", 3))) == pytest.approx(0.5)

    def test_flatter_distribution_means_lower_hit_rate(self):
        head = generate_zipf_log(5000, 2000, exponent=1.2, seed=1)
        tail = generate_zipf_log(5000, 2000, exponent=0.3, seed=1)
        h_head = simulate_cache(head, capacity=2000, ttl_s=None).hit_rate
        h_tail = simulate_cache(tail, capacity=2000, ttl_s=None).hit_rate
        assert h_head > h_tail + 0.2

    def test_ttl_shorter_than_gap_kills_cache(self):
        log = generate_zipf_log(2000, 100, duration_s=86_400.0, seed=2)  # шаг между запросами 43.2 с
        rates = hit_rate_by_ttl(log, capacity=100, ttls=[10.0, 3600.0, None])
        assert list(rates) == [10.0, 3600.0, None]
        assert rates[10.0] == 0.0
        assert rates[3600.0] > 0.0
        assert rates[None] == pytest.approx(repeat_ceiling(log))
        assert rates[10.0] < rates[3600.0] <= rates[None]


@pytest.mark.unit
class TestShadowEstimate:
    KW = dict(
        saved_cost_per_hit_rub=13.5,
        infra_rub_month=INFRA_RUB,
        embedding_cost_per_request_rub=EMBED_RUB,
        false_hit_share=FALSE_SHARE,
        false_hit_cost_rub=FALSE_COST_RUB,
    )

    def test_long_tail_does_not_pay_off(self):
        # 5000 запросов за сутки (150 тыс. в месяц), почти плоское распределение по 100 тыс. ключей
        log = generate_zipf_log(5000, 100_000, exponent=0.3, seed=42)
        est = estimate_from_shadow(log, capacity=10_000, ttl_s=3600.0, **self.KW)
        assert est.scenario.requests_per_month == pytest.approx(150_000, rel=1e-3)
        assert est.result.hit_rate < est.breakeven_hit_rate
        assert est.breakdown.net_rub < 0
        assert est.pays_off is False

    def test_head_heavy_traffic_pays_off(self):
        log = generate_zipf_log(5000, 300, exponent=1.2, seed=42)
        est = estimate_from_shadow(log, capacity=300, ttl_s=None, **self.KW)
        assert est.result.hit_rate > 0.8
        assert est.result.hit_rate > est.breakeven_hit_rate
        assert est.pays_off is True
        assert est.breakdown.net_rub == pytest.approx(net_savings(est.scenario).net_rub)

    def test_explicit_volume_overrides_extrapolation(self):
        log = make_log(("a", 0), ("a", 1), ("a", 2), ("b", 3))
        est = estimate_from_shadow(log, capacity=5, ttl_s=None, requests_per_month=1_000_000, **self.KW)
        assert est.scenario.requests_per_month == 1_000_000
        assert est.scenario.hit_rate == pytest.approx(0.5)

    def test_extrapolation_from_log_duration(self):
        log = make_log(("a", 0), ("b", 1), ("c", 2), ("d", 3))
        est = estimate_from_shadow(log, capacity=5, ttl_s=None, saved_cost_per_hit_rub=1.0, infra_rub_month=0.0)
        assert est.scenario.requests_per_month == round(4 / 3 * SECONDS_PER_MONTH)

    def test_zero_duration_log_uses_its_length(self):
        log = make_log(("a", 5), ("a", 5))
        est = estimate_from_shadow(log, capacity=5, ttl_s=None, saved_cost_per_hit_rub=1.0, infra_rub_month=0.0)
        assert est.scenario.requests_per_month == 2


@pytest.mark.integration
class TestWithRealLogs:
    """Интеграционная проверка на реальном логе ключей из production (shadow cache)."""

    def test_real_shadow_log(self):
        pytest.skip("Требуется выгрузка ключей из логов сервиса — запустите вручную")
