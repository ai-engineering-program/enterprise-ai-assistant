import random

import pytest

from app.scaling.speculative import (
    AcceptanceStats,
    LoadModel,
    Recommendation,
    WorkloadProfile,
    breakeven_alpha,
    expected_tokens_per_step,
    max_useful_batch,
    recommend,
    simulate_acceptance,
    speedup,
    speedup_simple,
)

C = 0.1  # стоимость одного шага draft относительно шага целевой модели
LOAD = LoadModel(ridge_tokens=48.0)


class CountingRandom(random.Random):
    def __init__(self, seed: int = 0) -> None:
        super().__init__(seed)
        self.calls = 0

    def random(self) -> float:
        self.calls += 1
        return super().random()


@pytest.mark.unit
class TestExpectedTokens:
    def test_reference_values(self):
        assert expected_tokens_per_step(0.75, 3) == pytest.approx(2.734375)
        assert expected_tokens_per_step(0.8, 4) == pytest.approx(3.3616)
        assert expected_tokens_per_step(0.5, 1) == pytest.approx(1.5)

    def test_edges(self):
        assert expected_tokens_per_step(0.0, 5) == pytest.approx(1.0)
        assert expected_tokens_per_step(1.0, 5) == pytest.approx(6.0)
        assert expected_tokens_per_step(0.7, 0) == pytest.approx(1.0)

    def test_equals_geometric_sum(self):
        for alpha in (0.1, 0.5, 0.9):
            for k in range(0, 9):
                assert expected_tokens_per_step(alpha, k) == pytest.approx(sum(alpha**i for i in range(k + 1)))

    def test_monotone_and_bounded(self):
        vals = [expected_tokens_per_step(0.8, k) for k in range(0, 12)]
        assert all(b > a for a, b in zip(vals, vals[1:]))
        assert vals[-1] < 1 / (1 - 0.8)

    @pytest.mark.parametrize("alpha,k", [(-0.1, 3), (1.1, 3), (0.5, -1)])
    def test_invalid(self, alpha, k):
        with pytest.raises(ValueError):
            expected_tokens_per_step(alpha, k)


@pytest.mark.unit
class TestSpeedup:
    def test_simple_model(self):
        assert speedup_simple(0.75, 3, C) == pytest.approx(2.10337, abs=1e-4)
        assert speedup_simple(0.375, 3, C) == pytest.approx(1.20643, abs=1e-4)

    def test_simple_free_draft(self):
        assert speedup_simple(0.5, 4, 0.0) == pytest.approx(expected_tokens_per_step(0.5, 4))

    def test_simple_invalid_cost(self):
        with pytest.raises(ValueError):
            speedup_simple(0.5, 3, -0.1)

    def test_load_model_step_factor(self):
        assert LOAD.step_factor(0) == 1.0
        assert LOAD.step_factor(48) == 1.0
        assert LOAD.step_factor(96) == pytest.approx(2.0)
        with pytest.raises(ValueError):
            LOAD.step_factor(-1)
        with pytest.raises(ValueError):
            LoadModel(ridge_tokens=0)

    def test_small_batch_matches_simple_model(self):
        # пока B*(k+1) не превышает ridge, шаг целевой модели не растёт
        for batch in (1, 4, 12):
            assert speedup(0.75, 3, C, batch, LOAD) == pytest.approx(speedup_simple(0.75, 3, C))

    def test_story_numbers(self):
        assert speedup(0.75, 3, C, 1, LOAD) == pytest.approx(2.1034, abs=1e-3)
        assert speedup(0.75, 3, C, 40, LOAD) == pytest.approx(0.7529, abs=1e-3)
        assert speedup(0.375, 3, C, 40, LOAD) == pytest.approx(0.4316, abs=1e-3)
        assert speedup(0.75, 3, C, 16, LOAD) == pytest.approx(1.674, abs=1e-3)

    def test_k_zero_is_baseline(self):
        assert speedup(0.9, 0, C, 40, LOAD) == 1.0

    def test_not_increasing_in_batch(self):
        vals = [speedup(0.75, 3, C, b, LOAD) for b in range(1, 200)]
        assert all(b <= a + 1e-12 for a, b in zip(vals, vals[1:]))

    def test_compute_bound_limit(self):
        small = LoadModel(8.0)
        limit = expected_tokens_per_step(0.75, 3) / (3 * C + 3 + 1)
        assert speedup(0.75, 3, C, 5000, small) == pytest.approx(limit, rel=1e-6)
        assert limit < 1.0

    def test_invalid(self):
        with pytest.raises(ValueError):
            speedup(0.75, 3, C, 0, LOAD)
        with pytest.raises(ValueError):
            speedup(0.75, 3, -1.0, 1, LOAD)


@pytest.mark.unit
class TestBreakeven:
    def test_low_load(self):
        a = breakeven_alpha(3, C, 1, LOAD)
        assert a == pytest.approx(0.23304, abs=1e-4)
        assert speedup(a, 3, C, 1, LOAD) == pytest.approx(1.0, abs=1e-6)

    def test_rises_with_batch(self):
        a1 = breakeven_alpha(3, C, 1, LOAD)
        a24 = breakeven_alpha(3, C, 24, LOAD)
        a40 = breakeven_alpha(3, C, 40, LOAD)
        assert a1 < a24 < a40
        assert a24 == pytest.approx(0.63664, abs=1e-4)
        assert a40 == pytest.approx(0.93622, abs=1e-4)

    def test_never_pays_off(self):
        assert breakeven_alpha(3, C, 5000, LOAD) is None

    def test_free_draft_inside_memory_bound(self):
        assert breakeven_alpha(3, 0.0, 1, LOAD) == 0.0

    def test_invalid_k(self):
        with pytest.raises(ValueError):
            breakeven_alpha(0, C, 1, LOAD)


@pytest.mark.unit
class TestMaxUsefulBatch:
    def test_reference_values(self):
        assert max_useful_batch(0.75, 3, C, LOAD) == 29
        assert max_useful_batch(0.375, 3, C, LOAD) == 15
        assert max_useful_batch(0.75, 3, C, LOAD, min_gain=1.5) == 18

    def test_none_useful(self):
        assert max_useful_batch(0.0, 3, C, LOAD) == 0

    def test_cap(self):
        assert max_useful_batch(0.75, 3, 0.0, LoadModel(1e9), max_batch=10) == 10

    def test_invalid_cap(self):
        with pytest.raises(ValueError):
            max_useful_batch(0.75, 3, C, LOAD, max_batch=0)


@pytest.mark.unit
class TestSimulateAcceptance:
    def test_deterministic(self):
        a = simulate_acceptance(0.7, 4, 500, random.Random(1))
        b = simulate_acceptance(0.7, 4, 500, random.Random(1))
        assert a == b
        assert a != simulate_acceptance(0.7, 4, 500, random.Random(2))

    def test_always_accept(self):
        s = simulate_acceptance(1.0, 3, 10, random.Random(0))
        assert s == AcceptanceStats(steps=10, tokens=40, accepted=30, trials=30, rejections=0)

    def test_always_reject(self):
        s = simulate_acceptance(0.0, 3, 10, random.Random(0))
        assert s == AcceptanceStats(steps=10, tokens=10, accepted=0, trials=10, rejections=10)

    def test_k_zero(self):
        s = simulate_acceptance(0.9, 0, 7, random.Random(0))
        assert s.tokens == 7 and s.trials == 0 and s.alpha_hat is None
        assert s.mean_tokens_per_step == 1.0

    def test_stops_after_first_reject(self):
        rng = CountingRandom(0)
        simulate_acceptance(0.0, 5, 10, rng)
        assert rng.calls == 10  # после первого отказа остальные позиции не проверяются
        rng = CountingRandom(0)
        simulate_acceptance(1.0, 5, 10, rng)
        assert rng.calls == 50

    def test_matches_formula(self):
        s = simulate_acceptance(0.75, 3, 20000, random.Random(7))
        assert s.mean_tokens_per_step == pytest.approx(expected_tokens_per_step(0.75, 3), abs=0.04)
        assert s.alpha_hat == pytest.approx(0.75, abs=0.015)
        assert s.tokens == s.accepted + s.steps
        assert s.trials == s.accepted + s.rejections

    def test_naive_estimate_is_biased(self):
        s = simulate_acceptance(0.75, 3, 20000, random.Random(7))
        naive = s.accepted / (s.steps * 3)
        assert naive < s.alpha_hat - 0.1

    def test_invalid(self):
        with pytest.raises(ValueError):
            simulate_acceptance(1.5, 3, 10, random.Random(0))
        with pytest.raises(ValueError):
            simulate_acceptance(0.5, 3, 0, random.Random(0))
        with pytest.raises(ValueError):
            simulate_acceptance(0.5, -1, 10, random.Random(0))


@pytest.mark.unit
class TestRecommend:
    def test_low_load_english_picks_larger_k(self):
        r = recommend(WorkloadProfile("bench", 0.75, 1), draft_cost_ratio=C, load=LOAD)
        assert isinstance(r, Recommendation)
        assert r.enable is True
        assert r.k == 5
        assert r.speedup == pytest.approx(2.192, abs=1e-3)
        assert set(r.speedup_by_k) == set(range(1, 9))
        assert r.speedup_by_k[3] == pytest.approx(speedup(0.75, 3, C, 1, LOAD))

    def test_low_acceptance_picks_small_k(self):
        r = recommend(WorkloadProfile("ru-legal", 0.375, 1), draft_cost_ratio=C, load=LOAD)
        assert r.enable is True
        assert r.k == 2
        assert r.speedup == pytest.approx(1.263, abs=1e-3)

    def test_high_load_disables(self):
        r = recommend(WorkloadProfile("prod", 0.75, 40), draft_cost_ratio=C, load=LOAD)
        assert r.enable is False
        assert r.k == 0
        assert r.speedup == 1.0
        assert r.speedup_by_k[3] == pytest.approx(0.7529, abs=1e-3)

    def test_threshold_min_gain(self):
        p = WorkloadProfile("bench", 0.75, 1)
        assert recommend(p, draft_cost_ratio=C, load=LOAD, min_gain=2.5).enable is False
        assert recommend(p, draft_cost_ratio=C, load=LOAD, min_gain=2.0).enable is True

    def test_k_max_limits_choice(self):
        r = recommend(WorkloadProfile("bench", 0.75, 1), draft_cost_ratio=C, load=LOAD, k_max=3)
        assert r.k == 3
        assert set(r.speedup_by_k) == {1, 2, 3}

    def test_tie_prefers_smaller_k(self):
        r = recommend(WorkloadProfile("flat", 0.0, 1), draft_cost_ratio=0.0, load=LOAD, min_gain=1.0)
        assert r.enable is True
        assert r.k == 1

    def test_invalid(self):
        with pytest.raises(ValueError):
            recommend(WorkloadProfile("x", 0.5, 1), draft_cost_ratio=C, load=LOAD, k_max=0)
        with pytest.raises(ValueError):
            WorkloadProfile("", 0.5, 1)
        with pytest.raises(ValueError):
            WorkloadProfile("x", 1.5, 1)
        with pytest.raises(ValueError):
            WorkloadProfile("x", 0.5, 0)


@pytest.mark.integration
class TestSpeculativeIntegration:
    """Сравнение с реальным бенчмарком vLLM на своём трафике — запускается вручную."""

    def test_measured_acceptance_vs_model(self):
        pytest.skip("Требует запущенный vLLM со speculative decoding — запустите вручную")
