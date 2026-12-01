import math
import random

import pytest

from app.scaling.queue_model import (
    QueueSimConfig,
    QueueSimResult,
    erlang_c,
    mean_queue_length,
    mg1_mean_wait,
    mgc_mean_wait_approx,
    min_servers_for_wait_slo,
    mmc_mean_wait,
    mmc_wait_quantile,
    retry_amplification,
    simulate_queue,
    utilization,
)


def _erlang_c_direct(c: int, a: float) -> float:
    top = a**c / math.factorial(c) * c / (c - a)
    bottom = sum(a**k / math.factorial(k) for k in range(c)) + top
    return top / bottom


@pytest.mark.unit
class TestUtilization:
    def test_basic(self):
        assert utilization(5.2, 1 / 7.0, 40) == pytest.approx(0.91)

    def test_can_exceed_one(self):
        assert utilization(10.0, 1.0, 5) == pytest.approx(2.0)

    def test_zero_arrivals(self):
        assert utilization(0.0, 1.0, 3) == 0.0

    @pytest.mark.parametrize(
        "args",
        [(-1.0, 1.0, 1), (1.0, 0.0, 1), (1.0, -2.0, 1), (1.0, 1.0, 0), (float("nan"), 1.0, 1), (1.0, float("inf"), 1)],
    )
    def test_invalid(self, args):
        with pytest.raises(ValueError):
            utilization(*args)


@pytest.mark.unit
class TestErlangC:
    def test_single_server_equals_rho(self):
        assert erlang_c(1, 0.5) == pytest.approx(0.5)
        assert erlang_c(1, 0.9) == pytest.approx(0.9)

    def test_two_servers_known_value(self):
        assert erlang_c(2, 1.0) == pytest.approx(1 / 3)

    @pytest.mark.parametrize("c,a", [(3, 2.0), (5, 4.0), (10, 8.0), (10, 9.5), (20, 15.0), (40, 36.4)])
    def test_matches_textbook_formula(self, c, a):
        assert erlang_c(c, a) == pytest.approx(_erlang_c_direct(c, a), rel=1e-9)

    def test_pooling_effect(self):
        # одна и та же утилизация 0.8: чем больше воркеров, тем реже приходится ждать
        values = [erlang_c(c, 0.8 * c) for c in (1, 2, 5, 10, 40)]
        assert values == sorted(values, reverse=True)
        assert values[0] == pytest.approx(0.8)
        assert values[-1] < 0.15

    def test_zero_load(self):
        assert erlang_c(4, 0.0) == 0.0

    def test_overload_returns_one(self):
        assert erlang_c(4, 4.0) == 1.0
        assert erlang_c(4, 10.0) == 1.0

    def test_large_pool_is_numerically_stable(self):
        value = erlang_c(1000, 900.0)
        assert math.isfinite(value)
        assert 0.0 < value < 1.0

    @pytest.mark.parametrize("args", [(0, 1.0), (-1, 1.0), (2, -0.1), (2, float("nan")), (2, float("inf"))])
    def test_invalid(self, args):
        with pytest.raises(ValueError):
            erlang_c(*args)


@pytest.mark.unit
class TestMMcWait:
    def test_mm1_closed_form(self):
        # Wq = rho / (mu - lambda)
        assert mmc_mean_wait(0.8, 1.0, 1) == pytest.approx(4.0)
        assert mmc_mean_wait(0.5, 1.0, 1) == pytest.approx(1.0)

    def test_mmc_value(self):
        # 40 воркеров, время обслуживания 7 с, 5.2 запр./с: ρ = 0.91
        assert mmc_mean_wait(5.2, 1 / 7.0, 40) == pytest.approx(0.8859, abs=1e-3)

    def test_wait_is_nonlinear_in_utilization(self):
        waits = [mmc_mean_wait(rho * 40 / 7.0, 1 / 7.0, 40) for rho in (0.5, 0.8, 0.9, 0.95, 0.98)]
        assert waits == sorted(waits)
        assert waits[-1] / waits[2] > 8

    def test_zero_arrivals_no_wait(self):
        assert mmc_mean_wait(0.0, 1.0, 2) == 0.0

    def test_unstable_is_infinite(self):
        assert mmc_mean_wait(2.0, 1.0, 2) == math.inf
        assert mmc_mean_wait(5.0, 1.0, 2) == math.inf

    def test_invalid(self):
        with pytest.raises(ValueError):
            mmc_mean_wait(1.0, 0.0, 2)
        with pytest.raises(ValueError):
            mmc_mean_wait(-1.0, 1.0, 2)
        with pytest.raises(ValueError):
            mmc_mean_wait(1.0, 1.0, 0)


@pytest.mark.unit
class TestMMcQuantile:
    def test_mm1_closed_form(self):
        # P(Wq > t) = rho * exp(-(mu - lambda) t)
        expected = math.log(0.8 / 0.05) / 0.2
        assert mmc_wait_quantile(0.8, 1.0, 1, 0.95) == pytest.approx(expected)

    def test_quantile_below_wait_probability_is_zero(self):
        # P(Wq > 0) = 0.8, поэтому 10-й перцентиль равен нулю
        assert mmc_wait_quantile(0.8, 1.0, 1, 0.1) == 0.0
        assert mmc_wait_quantile(0.8, 1.0, 1, 0.0) == 0.0

    def test_p95_of_mmc(self):
        assert mmc_wait_quantile(5.2, 1 / 7.0, 40, 0.95) == pytest.approx(4.2964, abs=1e-3)

    def test_monotone_in_quantile(self):
        values = [mmc_wait_quantile(0.8, 1.0, 1, q) for q in (0.5, 0.9, 0.95, 0.99)]
        assert values == sorted(values)
        assert values[0] > 0.0

    def test_p95_above_mean_wait(self):
        assert mmc_wait_quantile(0.9 * 40 / 7.0, 1 / 7.0, 40, 0.95) > mmc_mean_wait(0.9 * 40 / 7.0, 1 / 7.0, 40)

    def test_zero_arrivals_and_unstable(self):
        assert mmc_wait_quantile(0.0, 1.0, 2, 0.95) == 0.0
        assert mmc_wait_quantile(3.0, 1.0, 2, 0.95) == math.inf

    @pytest.mark.parametrize("q", [1.0, 1.5, -0.1, float("nan")])
    def test_invalid_quantile(self, q):
        with pytest.raises(ValueError):
            mmc_wait_quantile(0.5, 1.0, 1, q)


@pytest.mark.unit
class TestLittleAndPK:
    def test_mean_queue_length_littles_law(self):
        # L_q = λ · W_q; для M/M/1 ρ²/(1−ρ)
        assert mean_queue_length(0.8, 1.0, 1) == pytest.approx(3.2)
        lam = 5.2
        assert mean_queue_length(lam, 1 / 7.0, 40) == pytest.approx(lam * mmc_mean_wait(lam, 1 / 7.0, 40))

    def test_mean_queue_length_edges(self):
        assert mean_queue_length(0.0, 1.0, 2) == 0.0
        assert mean_queue_length(3.0, 1.0, 2) == math.inf

    def test_mg1_pollaczek_khinchine(self):
        lam, s = 0.08, 10.0  # ρ = 0.8
        assert mg1_mean_wait(lam, s, 0.0) == pytest.approx(20.0)
        assert mg1_mean_wait(lam, s, 0.5) == pytest.approx(25.0)
        assert mg1_mean_wait(lam, s, 1.0) == pytest.approx(40.0)
        assert mg1_mean_wait(lam, s, 2.0) == pytest.approx(100.0)

    def test_mg1_unstable_and_invalid(self):
        assert mg1_mean_wait(0.1, 10.0, 1.0) == math.inf
        with pytest.raises(ValueError):
            mg1_mean_wait(0.08, 0.0, 1.0)
        with pytest.raises(ValueError):
            mg1_mean_wait(0.08, 10.0, -0.1)
        with pytest.raises(ValueError):
            mg1_mean_wait(-0.08, 10.0, 1.0)

    def test_mgc_reduces_to_mmc_for_exponential(self):
        assert mgc_mean_wait_approx(5.2, 7.0, 40, 1.0) == pytest.approx(mmc_mean_wait(5.2, 1 / 7.0, 40))

    def test_mgc_scales_with_variability(self):
        base = mmc_mean_wait(5.2, 1 / 7.0, 40)
        assert mgc_mean_wait_approx(5.2, 7.0, 40, 0.0) == pytest.approx(base / 2)
        assert mgc_mean_wait_approx(5.2, 7.0, 40, 2.0) == pytest.approx(base * 2.5)

    def test_mgc_single_server_matches_pk(self):
        assert mgc_mean_wait_approx(0.08, 10.0, 1, 2.0) == pytest.approx(mg1_mean_wait(0.08, 10.0, 2.0))

    def test_mgc_unstable_and_invalid(self):
        assert mgc_mean_wait_approx(10.0, 7.0, 40, 1.0) == math.inf
        with pytest.raises(ValueError):
            mgc_mean_wait_approx(1.0, 7.0, 40, -1.0)


@pytest.mark.unit
class TestRetryAmplification:
    def test_geometric_sum(self):
        # 1 + 0.42 + 0.42² + 0.42³
        assert retry_amplification(0.6, 0.7, 3) == pytest.approx(1.670488)

    def test_no_retries_allowed(self):
        assert retry_amplification(0.9, 1.0, 0) == 1.0

    def test_nobody_abandons_or_retries(self):
        assert retry_amplification(0.0, 1.0, 5) == 1.0
        assert retry_amplification(1.0, 0.0, 5) == 1.0

    def test_every_attempt_fails_and_retries(self):
        assert retry_amplification(1.0, 1.0, 3) == pytest.approx(4.0)

    def test_grows_with_probabilities(self):
        assert retry_amplification(0.8, 0.9, 3) > retry_amplification(0.6, 0.7, 3) > retry_amplification(0.3, 0.7, 3)

    @pytest.mark.parametrize("args", [(-0.1, 0.5, 1), (0.5, 1.1, 1), (0.5, 0.5, -1), (float("nan"), 0.5, 1)])
    def test_invalid(self, args):
        with pytest.raises(ValueError):
            retry_amplification(*args)


@pytest.mark.unit
class TestMinServers:
    def test_known_values(self):
        assert min_servers_for_wait_slo(5.2, 7.0, 5.0) == 40
        assert min_servers_for_wait_slo(5.2, 7.0, 1.0) == 45
        assert min_servers_for_wait_slo(5.2, 7.0, 0.0) == 48

    def test_result_is_minimal(self):
        for lam, s, slo in [(5.2, 7.0, 2.0), (3.0, 4.0, 1.0), (20.0, 2.0, 0.5)]:
            c = min_servers_for_wait_slo(lam, s, slo)
            assert mmc_wait_quantile(lam, 1 / s, c, 0.95) <= slo + 1e-9
            assert mmc_wait_quantile(lam, 1 / s, c - 1, 0.95) > slo

    def test_stricter_quantile_needs_more_servers(self):
        p50 = min_servers_for_wait_slo(5.2, 7.0, 1.0, quantile=0.5)
        p99 = min_servers_for_wait_slo(5.2, 7.0, 1.0, quantile=0.99)
        assert p50 <= 45 <= p99
        assert p99 > p50

    def test_retries_inflate_required_workers(self):
        base = min_servers_for_wait_slo(5.2, 7.0, 5.0)
        inflated = min_servers_for_wait_slo(5.2 * retry_amplification(0.6, 0.7, 3), 7.0, 5.0)
        assert inflated > base * 1.5

    def test_zero_load_needs_one_server(self):
        assert min_servers_for_wait_slo(0.0, 7.0, 1.0) == 1

    def test_unreachable_raises(self):
        with pytest.raises(ValueError):
            min_servers_for_wait_slo(5.2, 7.0, 1.0, max_servers=10)

    def test_invalid(self):
        with pytest.raises(ValueError):
            min_servers_for_wait_slo(-1.0, 7.0, 1.0)
        with pytest.raises(ValueError):
            min_servers_for_wait_slo(5.2, 0.0, 1.0)
        with pytest.raises(ValueError):
            min_servers_for_wait_slo(5.2, 7.0, -1.0)


def _cfg(**kw) -> QueueSimConfig:
    base = dict(arrival_rate=1.0, duration_s=100.0, workers=1, mean_service_s=1.0, service_cv=0.0)
    base.update(kw)
    return QueueSimConfig(**base)


@pytest.mark.unit
class TestSimulationDeterministic:
    def test_two_workers_four_simultaneous_requests(self):
        res = simulate_queue(_cfg(workers=2, mean_service_s=10.0), arrivals=[0, 0, 0, 0])
        assert isinstance(res, QueueSimResult)
        assert res.users == 4 and res.retries == 0 and res.attempts == 4
        assert res.served_in_time == 4 and res.abandoned == 0
        assert res.busy_s == pytest.approx(40.0)
        assert res.mean_wait_s == pytest.approx(5.0)
        assert res.p95_wait_s == pytest.approx(10.0)
        assert res.max_wait_s == pytest.approx(10.0)
        assert res.finish_time_s == pytest.approx(20.0)
        assert res.dead_work_share == 0.0
        assert res.in_time_share == 1.0

    def test_unsorted_arrivals_are_accepted(self):
        a = simulate_queue(_cfg(workers=1, mean_service_s=2.0), arrivals=[5, 0, 1])
        b = simulate_queue(_cfg(workers=1, mean_service_s=2.0), arrivals=[0, 1, 5])
        assert a == b

    def test_idle_worker_waits_for_arrival(self):
        res = simulate_queue(_cfg(mean_service_s=2.0), arrivals=[10.0])
        assert res.mean_wait_s == 0.0
        assert res.finish_time_s == pytest.approx(12.0)

    def test_dead_work_without_skipping(self):
        # один воркер, 3 запроса по 10 с, терпение 15 с
        res = simulate_queue(_cfg(mean_service_s=10.0, patience_s=15.0), arrivals=[0, 0, 0])
        assert res.served_in_time == 1
        assert res.abandoned == 2 and res.skipped == 0 and res.dead_processed == 2
        assert res.busy_s == pytest.approx(30.0)
        assert res.useful_busy_s == pytest.approx(10.0)
        assert res.dead_busy_s == pytest.approx(20.0)
        assert res.dead_work_share == pytest.approx(2 / 3)
        assert res.finish_time_s == pytest.approx(30.0)

    def test_skip_expired_saves_dead_work(self):
        res = simulate_queue(_cfg(mean_service_s=10.0, patience_s=15.0, skip_expired=True), arrivals=[0, 0, 0])
        assert res.served_in_time == 1
        assert res.skipped == 1 and res.dead_processed == 1 and res.abandoned == 2
        assert res.busy_s == pytest.approx(20.0)
        assert res.dead_busy_s == pytest.approx(10.0)
        assert res.finish_time_s == pytest.approx(20.0)
        assert res.max_wait_s == pytest.approx(10.0)

    def test_finish_exactly_at_deadline_is_in_time(self):
        res = simulate_queue(_cfg(mean_service_s=10.0, patience_s=10.0), arrivals=[0.0])
        assert res.served_in_time == 1 and res.abandoned == 0

    def test_retries_of_abandoned_users(self):
        cfg = _cfg(mean_service_s=10.0, patience_s=5.0, retry_prob=1.0, max_retries=1, retry_delay_s=1.0)
        res = simulate_queue(cfg, arrivals=[0, 0])
        assert res.users == 2 and res.retries == 2 and res.attempts == 4
        assert res.served_in_time == 0 and res.abandoned == 4
        assert res.busy_s == pytest.approx(40.0)
        assert res.dead_work_share == pytest.approx(1.0)
        # ожидания: 0, 10 (первичные) и 14, 24 (повторы приходят в момент 6)
        assert res.mean_wait_s == pytest.approx(12.0)
        assert res.max_wait_s == pytest.approx(24.0)

    def test_retry_limits(self):
        no_retries = _cfg(mean_service_s=10.0, patience_s=5.0, retry_prob=1.0, max_retries=0)
        assert simulate_queue(no_retries, arrivals=[0, 0]).retries == 0
        no_prob = _cfg(mean_service_s=10.0, patience_s=5.0, retry_prob=0.0, max_retries=3)
        assert simulate_queue(no_prob, arrivals=[0, 0]).retries == 0
        chain = _cfg(mean_service_s=100.0, patience_s=5.0, retry_prob=1.0, max_retries=3)
        res = simulate_queue(chain, arrivals=[0.0])
        assert res.users == 1 and res.retries == 3 and res.abandoned == 4

    def test_no_patience_means_nobody_abandons(self):
        res = simulate_queue(_cfg(mean_service_s=10.0, retry_prob=1.0), arrivals=[0, 0, 0])
        assert res.abandoned == 0 and res.retries == 0 and res.served_in_time == 3

    def test_empty_run(self):
        res = simulate_queue(_cfg(arrival_rate=0.0), random.Random(1))
        assert res.users == 0 and res.attempts == 0 and res.busy_s == 0.0
        assert res.mean_wait_s == 0.0 and res.p95_wait_s == 0.0 and res.finish_time_s == 0.0
        assert res.dead_work_share == 0.0 and res.in_time_share == 0.0

    def test_invalid_config(self):
        with pytest.raises(ValueError):
            simulate_queue(_cfg(workers=0), arrivals=[0])
        with pytest.raises(ValueError):
            simulate_queue(_cfg(mean_service_s=0.0), arrivals=[0])
        with pytest.raises(ValueError):
            simulate_queue(_cfg(retry_prob=1.5), arrivals=[0])
        with pytest.raises(ValueError):
            simulate_queue(_cfg(patience_s=-1.0), arrivals=[0])
        with pytest.raises(ValueError):
            simulate_queue(_cfg(), arrivals=[-1.0])


@pytest.mark.unit
class TestSimulationStochastic:
    def test_same_seed_same_result(self):
        cfg = _cfg(arrival_rate=3.0, duration_s=200.0, workers=4, mean_service_s=1.2, service_cv=1.0, patience_s=5.0)
        assert simulate_queue(cfg, random.Random(7)) == simulate_queue(cfg, random.Random(7))

    def test_poisson_arrival_count(self):
        cfg = _cfg(arrival_rate=10.0, duration_s=1000.0, workers=50, mean_service_s=1.0)
        res = simulate_queue(cfg, random.Random(3))
        assert res.users == pytest.approx(10_000, rel=0.04)

    @pytest.mark.parametrize("seed", [1, 2, 3])
    def test_counters_are_consistent(self, seed):
        cfg = _cfg(
            arrival_rate=5.0, duration_s=300.0, workers=4, mean_service_s=1.0, service_cv=1.0,
            patience_s=4.0, retry_prob=0.6, max_retries=2, retry_delay_s=0.5,
        )
        for skip in (False, True):
            res = simulate_queue(QueueSimConfig(**{**cfg.__dict__, "skip_expired": skip}), random.Random(seed))
            assert res.attempts == res.users + res.retries
            assert res.attempts == res.served_in_time + res.abandoned
            assert res.abandoned == res.skipped + res.dead_processed
            assert res.busy_s == pytest.approx(res.useful_busy_s + res.dead_busy_s)
            assert res.max_wait_s >= res.p95_wait_s >= 0.0
            assert res.retries > 0

    @pytest.mark.parametrize("seed", [11, 12])
    def test_matches_mmc_theory(self, seed):
        # 10 воркеров, время обслуживания 1 с (экспоненциальное), λ = 8: ρ = 0.8
        cfg = _cfg(arrival_rate=8.0, duration_s=12_000.0, workers=10, mean_service_s=1.0, service_cv=1.0)
        res = simulate_queue(cfg, random.Random(seed))
        assert res.mean_wait_s == pytest.approx(0.2236, rel=0.25)
        assert res.busy_s / res.users == pytest.approx(1.0, rel=0.02)

    def test_service_variability_increases_wait(self):
        # M/G/1, ρ = 0.8: по Поллачеку-Хинчину ожидание 2·S при cv=0 и 10·S при cv=2
        steady = simulate_queue(
            _cfg(arrival_rate=0.8, duration_s=15_000.0, service_cv=0.0), random.Random(5)
        )
        bursty = simulate_queue(
            _cfg(arrival_rate=0.8, duration_s=15_000.0, service_cv=2.0), random.Random(5)
        )
        assert steady.mean_wait_s == pytest.approx(2.0, rel=0.3)
        assert bursty.mean_wait_s > 2.5 * steady.mean_wait_s

    def test_overload_turns_into_dead_work(self):
        # ρ = 1.2, терпение 30 с: почти вся работа уходит на ответы, которые никто не прочитает
        cfg = _cfg(
            arrival_rate=6.0, duration_s=600.0, workers=5, mean_service_s=1.0, service_cv=1.0, patience_s=30.0
        )
        res = simulate_queue(cfg, random.Random(1))
        assert res.dead_work_share > 0.5
        assert res.in_time_share < 0.6
        assert res.mean_wait_s > 20.0

    def test_healthy_system_has_no_dead_work(self):
        cfg = _cfg(
            arrival_rate=3.0, duration_s=600.0, workers=5, mean_service_s=1.0, service_cv=1.0, patience_s=30.0
        )
        res = simulate_queue(cfg, random.Random(1))
        assert res.dead_work_share < 0.01
        assert res.in_time_share > 0.99

    @pytest.mark.parametrize("seed", [1, 2, 3])
    def test_skipping_expired_helps_under_overload(self, seed):
        base = dict(arrival_rate=6.0, duration_s=600.0, workers=5, mean_service_s=1.0, service_cv=1.0,
                    patience_s=30.0, retry_prob=0.7, max_retries=3, retry_delay_s=1.0)
        plain = simulate_queue(_cfg(**base), random.Random(seed))
        skipping = simulate_queue(_cfg(**base, skip_expired=True), random.Random(seed))
        assert skipping.skipped > 0
        assert skipping.max_wait_s < 30.0
        assert skipping.mean_wait_s < plain.mean_wait_s / 3
        assert skipping.served_in_time > plain.served_in_time

    def test_retries_amplify_load(self):
        base = dict(arrival_rate=6.0, duration_s=600.0, workers=5, mean_service_s=1.0, service_cv=1.0,
                    patience_s=30.0)
        quiet = simulate_queue(_cfg(**base), random.Random(2))
        storm = simulate_queue(_cfg(**base, retry_prob=0.8, max_retries=3), random.Random(2))
        assert quiet.retries == 0
        assert storm.retries > storm.users
        assert storm.in_time_share < quiet.in_time_share
