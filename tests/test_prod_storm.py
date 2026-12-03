import math
from dataclasses import replace

import pytest

from app.production.storm import (
    BREAKER_CLOSED,
    BREAKER_HALF_OPEN,
    BREAKER_OPEN,
    BOUNDED,
    COORDINATED,
    UNCOORDINATED,
    BreakerConfig,
    CircuitBreaker,
    LEVERS,
    FleetSpec,
    RetryBudget,
    RetryPolicy,
    Step,
    StormScenario,
    TenantSpec,
    Timeline,
    allocate,
    amplification,
    blast_radius,
    build_report,
    calibrate_with_testkit,
    compare_strategies,
    default_tenants,
    desired_replicas,
    expected_calls,
    game_day_2_scenario,
    goodput_ratio,
    recovery_time,
    replica_seconds,
    retry_share,
    run_ablation,
    simulate,
    spill_amount,
    steady_state,
    strategy_from_config,
    surge_profile,
)
from app.production.testkit import (
    TENANT_ANALYTICS,
    TENANT_LEGAL,
    TENANT_OPS,
    TENANT_SUPPORT,
    TENANTS,
    staging_as_found,
    traffic,
)


def approx(x, rel=1e-6, abs_=1e-9):
    return pytest.approx(x, rel=rel, abs=abs_)


# ======================================================================= задание 1: механизмы


@pytest.mark.unit
class TestExpectedCalls:
    def test_no_failures_one_call(self):
        assert expected_calls(0.0, 5) == approx(1.0)

    def test_geometric_sum(self):
        assert expected_calls(0.5, 3) == approx(1.75)
        assert expected_calls(0.3, 3) == approx(1.39)

    def test_single_call_never_retries(self):
        assert expected_calls(0.9, 1) == approx(1.0)

    def test_certain_failure_uses_all_calls(self):
        assert expected_calls(1.0, 27) == approx(27.0)

    def test_cascade_grows_fast(self):
        assert expected_calls(0.9, 27) == approx((1 - 0.9 ** 27) / 0.1)

    @pytest.mark.parametrize("p, n", [(-0.1, 3), (1.1, 3), (0.5, 0)])
    def test_invalid(self, p, n):
        with pytest.raises(ValueError):
            expected_calls(p, n)


@pytest.mark.unit
class TestRetryPolicy:
    def test_backoff_doubles_and_is_capped(self):
        pol = RetryPolicy(max_calls=10, base_delay_s=1.0, factor=2.0, max_delay_s=30.0)
        assert [pol.delay_s(k) for k in range(1, 7)] == [1.0, 2.0, 4.0, 8.0, 16.0, 30.0]

    def test_staging_backoff(self):
        pol = RetryPolicy(max_calls=27, base_delay_s=0.4)
        assert pol.delay_s(3) == approx(1.6)

    def test_attempt_must_be_positive(self):
        with pytest.raises(ValueError):
            RetryPolicy().delay_s(0)

    def test_calls_limit(self):
        pol = RetryPolicy(max_calls=3)
        assert pol.allows(1, 0.0, 30.0) and pol.allows(2, 0.0, 30.0)
        assert not pol.allows(3, 0.0, 30.0)

    def test_without_deadline_awareness_deadline_is_ignored(self):
        assert RetryPolicy(max_calls=5).allows(1, 100.0, 30.0)

    def test_deadline_aware_retry_must_start_before_deadline(self):
        pol = RetryPolicy(max_calls=5, base_delay_s=1.0, deadline_aware=True)
        assert pol.allows(3, 20.0, 30.0)         # повтор через 4 с стартует на 24-й секунде
        assert not pol.allows(3, 27.0, 30.0)     # на 31-й — поздно
        assert not pol.allows(3, 26.0, 30.0)     # ровно в дедлайн — тоже поздно (строго раньше)

    def test_deadline_does_not_override_call_limit(self):
        assert not RetryPolicy(max_calls=2, deadline_aware=True).allows(2, 0.0, 30.0)


@pytest.mark.unit
class TestRetryBudget:
    def test_starts_full(self):
        assert RetryBudget(ratio=0.1, burst=5.0).tokens == 5.0

    def test_grant_spends_tokens(self):
        b = RetryBudget(ratio=0.1, burst=5.0)
        assert b.grant(3.0) == approx(3.0)
        assert b.tokens == approx(2.0)
        assert b.grant(5.0) == approx(2.0)
        assert b.grant(1.0) == 0.0

    def test_accrue_is_ratio_of_requests_and_capped(self):
        b = RetryBudget(ratio=0.1, burst=5.0)
        b.grant(5.0)
        b.accrue(10.0)
        assert b.tokens == approx(1.0)
        b.accrue(10_000.0)
        assert b.tokens == approx(5.0)

    def test_grant_of_nothing(self):
        assert RetryBudget(ratio=0.1).grant(0.0) == 0.0

    def test_negative_values(self):
        b = RetryBudget(ratio=0.1)
        with pytest.raises(ValueError):
            b.accrue(-1.0)
        with pytest.raises(ValueError):
            b.grant(-1.0)

    def test_retries_stay_a_fraction_of_requests(self):
        b = RetryBudget(ratio=0.1, burst=5.0)
        b.grant(5.0)                          # корзина пуста
        granted = 0.0
        for _ in range(100):
            b.accrue(10.0)
            granted += b.grant(50.0)          # хотели бы повторять в 5 раз больше, чем запросов
        assert granted == approx(100.0)       # 10% от 1000 запросов


CFG = BreakerConfig(failure_ratio=0.5, min_calls=10.0, window_s=10.0, open_s=30.0, probe_calls=2.0)


@pytest.mark.unit
class TestCircuitBreaker:
    def test_starts_closed_and_lets_everything_pass(self):
        b = CircuitBreaker(CFG)
        assert b.state(0.0) == BREAKER_CLOSED
        assert b.allowed_calls(0.0, 123.0) == 123.0

    def test_opens_on_failure_ratio_over_window(self):
        b = CircuitBreaker(CFG)
        b.record(0.0, 20.0, 5.0)
        assert b.state(0.0) == BREAKER_CLOSED
        b.record(1.0, 20.0, 15.0)               # в окне 40 вызовов, 20 неудач = 0.5
        assert b.state(1.0) == BREAKER_OPEN
        assert b.opened_count == 1
        assert b.allowed_calls(5.0, 100.0) == 0.0

    def test_few_calls_are_not_statistics(self):
        b = CircuitBreaker(CFG)
        b.record(0.0, 5.0, 5.0)
        assert b.state(0.0) == BREAKER_CLOSED

    def test_old_calls_leave_the_window(self):
        b = CircuitBreaker(CFG)
        b.record(0.0, 8.0, 8.0)
        b.record(10.0, 8.0, 8.0)                # запись в t=0 старше window_s: выпала
        assert b.state(10.0) == BREAKER_CLOSED
        c = CircuitBreaker(CFG)
        c.record(0.0, 8.0, 8.0)
        c.record(9.0, 8.0, 8.0)                 # ещё в окне: 16 вызовов, все неудачи
        assert c.state(9.0) == BREAKER_OPEN

    def test_half_open_after_open_s(self):
        b = CircuitBreaker(CFG)
        b.record(1.0, 40.0, 40.0)
        assert b.state(30.9) == BREAKER_OPEN
        assert b.state(31.0) == BREAKER_HALF_OPEN
        assert b.allowed_calls(31.0, 100.0) == 2.0
        assert b.allowed_calls(31.0, 1.0) == 1.0

    def test_failed_probe_reopens(self):
        b = CircuitBreaker(CFG)
        b.record(1.0, 40.0, 40.0)
        b.record(31.0, 2.0, 2.0)
        assert b.state(32.0) == BREAKER_OPEN
        assert b.state(60.9) == BREAKER_OPEN
        assert b.state(61.0) == BREAKER_HALF_OPEN
        assert b.opened_count == 2

    def test_successful_probe_closes_and_forgets_history(self):
        b = CircuitBreaker(CFG)
        b.record(1.0, 40.0, 40.0)
        b.record(31.0, 2.0, 0.0)
        assert b.state(31.0) == BREAKER_CLOSED
        b.record(32.0, 8.0, 8.0)                # старая статистика не должна добавляться: 8 < min_calls
        assert b.state(32.0) == BREAKER_CLOSED

    def test_records_while_open_are_ignored(self):
        b = CircuitBreaker(CFG)
        b.record(1.0, 40.0, 40.0)
        b.record(5.0, 100.0, 0.0)
        assert b.state(10.0) == BREAKER_OPEN

    def test_empty_batch_is_noop_and_bad_batch_rejected(self):
        b = CircuitBreaker(CFG)
        b.record(0.0, 0.0, 0.0)
        assert b.state(0.0) == BREAKER_CLOSED
        with pytest.raises(ValueError):
            b.record(0.0, 5.0, 6.0)

    def test_empty_probe_step_keeps_half_open(self):
        b = CircuitBreaker(CFG)
        b.record(1.0, 40.0, 40.0)
        b.record(40.0, 0.0, 0.0)
        assert b.state(40.0) == BREAKER_HALF_OPEN


@pytest.mark.unit
class TestAllocate:
    def test_everything_fits(self):
        assert allocate(20.0, 8.0, 8.0, priority_new=True) == (8.0, 8.0)
        assert allocate(20.0, 8.0, 8.0, priority_new=False) == (8.0, 8.0)

    def test_priority_gives_remainder_to_retries(self):
        a_first, a_retry = allocate(10.0, 8.0, 8.0, priority_new=True)
        assert (a_first, a_retry) == (approx(8.0), approx(2.0))

    def test_priority_can_starve_retries(self):
        a_first, a_retry = allocate(10.0, 12.0, 5.0, priority_new=True)
        assert (a_first, a_retry) == (approx(10.0), approx(0.0))

    def test_proportional_share(self):
        a_first, a_retry = allocate(10.0, 8.0, 12.0, priority_new=False)
        assert (a_first, a_retry) == (approx(4.0), approx(6.0))

    def test_zero_capacity(self):
        assert allocate(0.0, 3.0, 2.0, priority_new=True) == (0.0, 0.0)
        assert allocate(0.0, 3.0, 2.0, priority_new=False) == (0.0, 0.0)

    def test_never_exceeds_capacity_or_demand(self):
        for pr in (True, False):
            a, b = allocate(7.0, 5.0, 9.0, priority_new=pr)
            assert a + b == approx(7.0)
            assert a <= 5.0 + 1e-9 and b <= 9.0 + 1e-9

    def test_negative_arguments(self):
        with pytest.raises(ValueError):
            allocate(-1.0, 1.0, 1.0, priority_new=True)
        with pytest.raises(ValueError):
            allocate(1.0, -1.0, 1.0, priority_new=False)


@pytest.mark.unit
class TestSpillAmount:
    def test_local_queue_copes(self):
        assert spill_amount(3.0, 10.0, threshold_s=5.0, breaker_state=BREAKER_CLOSED, follow_breaker=True) == 0.0
        assert spill_amount(5.0, 10.0, threshold_s=5.0, breaker_state=BREAKER_CLOSED, follow_breaker=True) == 0.0

    def test_share_grows_with_excess_wait(self):
        assert spill_amount(7.5, 10.0, threshold_s=5.0, breaker_state=BREAKER_CLOSED,
                            follow_breaker=False) == approx(5.0)

    def test_everything_after_double_threshold(self):
        assert spill_amount(40.0, 10.0, threshold_s=5.0, breaker_state=BREAKER_CLOSED,
                            follow_breaker=False) == approx(10.0)

    def test_follows_breaker(self):
        for state in (BREAKER_OPEN, BREAKER_HALF_OPEN):
            assert spill_amount(40.0, 10.0, threshold_s=5.0, breaker_state=state, follow_breaker=True) == 0.0

    def test_ignores_breaker_when_uncoordinated(self):
        assert spill_amount(40.0, 10.0, threshold_s=5.0, breaker_state=BREAKER_OPEN,
                            follow_breaker=False) == approx(10.0)

    def test_infinite_wait(self):
        assert spill_amount(math.inf, 4.0, threshold_s=5.0, breaker_state=BREAKER_CLOSED,
                            follow_breaker=False) == approx(4.0)

    def test_threshold_must_be_positive(self):
        with pytest.raises(ValueError):
            spill_amount(1.0, 1.0, threshold_s=0.0, breaker_state=BREAKER_CLOSED, follow_breaker=False)


@pytest.mark.unit
class TestDesiredReplicas:
    FLEET = FleetSpec(replica_rps=1.0, start_replicas=2, min_replicas=2, max_replicas=10, target_wait_s=10.0)

    def test_floor(self):
        assert desired_replicas(0.0, 0.0, self.FLEET) == 2
        assert desired_replicas(0.0, 0.5, self.FLEET) == 2

    def test_inflow_plus_queue(self):
        assert desired_replicas(50.0, 3.0, self.FLEET) == 8     # 3 + 50/10

    def test_rounds_up(self):
        assert desired_replicas(0.0, 4.2, self.FLEET) == 5

    def test_exact_value_does_not_round_up(self):
        assert desired_replicas(0.0, 4.0, self.FLEET) == 4
        assert desired_replicas(10.0, 3.0, self.FLEET) == 4

    def test_ceiling(self):
        assert desired_replicas(10_000.0, 100.0, self.FLEET) == 10

    def test_replica_throughput(self):
        fleet = replace(self.FLEET, replica_rps=2.0)
        assert desired_replicas(0.0, 9.0, fleet) == 5

    def test_negative(self):
        with pytest.raises(ValueError):
            desired_replicas(-1.0, 0.0, self.FLEET)
        with pytest.raises(ValueError):
            desired_replicas(0.0, -1.0, self.FLEET)


@pytest.mark.unit
class TestSteadyState:
    def test_no_fault_no_overload(self):
        s = steady_state(5.1, 6.5, 0.0, 3)
        assert s.converged and s.failure == approx(0.0, abs_=1e-6)
        assert s.amplification == approx(1.0) and s.retry_share == approx(0.0, abs_=1e-6)

    def test_three_calls_under_fault(self):
        s = steady_state(5.1, 6.5, 0.3, 3)
        assert s.converged
        assert s.failure == pytest.approx(0.476, abs=0.005)
        assert s.retry_share == pytest.approx(0.41, abs=0.01)       # «ретраи добавили ~40%»
        assert s.offered_rps == pytest.approx(5.1 * s.amplification)

    def test_heavier_fault(self):
        s = steady_state(5.1, 6.5, 0.5, 3)
        assert s.failure == pytest.approx(0.713, abs=0.005)
        assert s.retry_share == pytest.approx(0.55, abs=0.01)

    def test_cascade_of_27_calls_is_mostly_retries(self):
        s = steady_state(5.1, 6.5, 0.5, 27)
        assert s.retry_share > 0.9
        assert s.offered_rps > 10 * 5.1 * 0.9

    def test_more_calls_more_load_same_fault(self):
        a = steady_state(5.1, 6.5, 0.3, 3)
        b = steady_state(5.1, 6.5, 0.3, 27)
        assert b.offered_rps > a.offered_rps and b.failure > a.failure

    def test_invalid(self):
        for args in ((0.0, 6.5, 0.3, 3), (5.0, 0.0, 0.3, 3), (5.0, 6.5, 1.2, 3)):
            with pytest.raises(ValueError):
                steady_state(*args)
        with pytest.raises(ValueError):
            steady_state(5.0, 6.5, 0.3, 3, start_failure=2.0)


# ======================================================================= задание 2: измерения


def _zero():
    return {t: 0.0 for t in TENANTS}


def _step(t, *, arrived=None, good=None, late=None, failed=None, expired=None, first=0.0, retry=0.0, ordered=6):
    return Step(
        t_s=float(t), arrived={**_zero(), **(arrived or {})}, good={**_zero(), **(good or {})},
        late={**_zero(), **(late or {})}, failed={**_zero(), **(failed or {})},
        expired={**_zero(), **(expired or {})}, calls_first=first, calls_retry=retry, calls_ok=first,
        calls_429=retry, queue=0.0, pending_retries=0.0, replicas=6, replicas_ordered=ordered, breaker=BREAKER_CLOSED,
    )


def _timeline(steps):
    sc = StormScenario(profile=surge_profile())
    return Timeline(sc, UNCOORDINATED, tuple(steps))


def _recovering_timeline():
    """100 шагов по 1 с: до t=30 повторы 50% и половина ответов теряется, потом норма."""
    steps = []
    for t in range(100):
        bad = t < 30
        steps.append(_step(t, arrived={TENANT_SUPPORT: 10.0}, good={TENANT_SUPPORT: 5.0 if bad else 10.0},
                           first=10.0, retry=10.0 if bad else 0.0))
    return _timeline(steps)


@pytest.mark.unit
class TestRetryShareAndAmplification:
    def test_share_of_retries_among_calls(self):
        tl = _timeline([_step(0, first=6.0, retry=4.0), _step(1, first=30.0, retry=0.0)])
        assert retry_share(tl, 0.0, 2.0) == approx(4.0 / 40.0)      # доля по сумме вызовов, а не среднее долей по шагам
        assert retry_share(tl, 0.0, 1.0) == approx(0.4)

    def test_window_is_half_open(self):
        tl = _timeline([_step(0, first=5.0, retry=5.0), _step(1, first=5.0, retry=0.0), _step(2, first=5.0, retry=0.0)])
        assert retry_share(tl, 1.0, 3.0) == approx(0.0, abs_=1e-12)
        assert retry_share(tl, 0.0, 1.0) == approx(0.5)

    def test_no_calls(self):
        tl = _timeline([_step(0), _step(1)])
        assert retry_share(tl, 0.0, 2.0) == 0.0
        assert amplification(tl, 0.0, 2.0) == 1.0

    def test_amplification(self):
        tl = _timeline([_step(0, first=5.0, retry=15.0), _step(1, first=5.0, retry=5.0)])
        assert amplification(tl, 0.0, 2.0) == approx(30.0 / 10.0)

    def test_share_and_amplification_are_consistent(self):
        tl = _timeline([_step(0, first=4.0, retry=6.0)])
        assert retry_share(tl, 0.0, 1.0) == approx(1.0 - 1.0 / amplification(tl, 0.0, 1.0))


@pytest.mark.unit
class TestGoodputAndCost:
    def test_goodput_is_good_per_arrived(self):
        tl = _timeline([
            _step(0, arrived={TENANT_SUPPORT: 10.0, TENANT_LEGAL: 10.0}, good={TENANT_SUPPORT: 5.0, TENANT_LEGAL: 10.0}),
            _step(1, arrived={TENANT_SUPPORT: 10.0, TENANT_LEGAL: 10.0}, good={TENANT_SUPPORT: 10.0, TENANT_LEGAL: 10.0}),
        ])
        assert goodput_ratio(tl, 0.0, 2.0) == approx(35.0 / 40.0)
        assert goodput_ratio(tl, 0.0, 1.0) == approx(15.0 / 20.0)

    def test_goodput_for_selected_tenants(self):
        tl = _timeline([_step(0, arrived={TENANT_SUPPORT: 10.0, TENANT_LEGAL: 10.0},
                              good={TENANT_SUPPORT: 5.0, TENANT_LEGAL: 10.0})])
        assert goodput_ratio(tl, 0.0, 1.0, tenants=[TENANT_LEGAL]) == approx(1.0)
        assert goodput_ratio(tl, 0.0, 1.0, tenants=[TENANT_SUPPORT]) == approx(0.5)

    def test_late_answers_are_not_goodput(self):
        tl = _timeline([_step(0, arrived={TENANT_OPS: 10.0}, good={TENANT_OPS: 4.0}, late={TENANT_OPS: 6.0})])
        assert goodput_ratio(tl, 0.0, 1.0) == approx(0.4)

    def test_no_arrivals(self):
        assert goodput_ratio(_timeline([_step(0)]), 0.0, 1.0) == 1.0

    def test_replica_seconds_uses_ordered_replicas(self):
        tl = _timeline([_step(0, ordered=6), _step(1, ordered=10), _step(2, ordered=12)])
        assert replica_seconds(tl, 0.0, 3.0) == approx(28.0)
        assert replica_seconds(tl, 1.0, 3.0) == approx(22.0)


@pytest.mark.unit
class TestBlastRadius:
    def _tl(self):
        a = {TENANT_LEGAL: 10.0, TENANT_SUPPORT: 50.0, TENANT_ANALYTICS: 10.0, TENANT_OPS: 30.0}
        g = {TENANT_LEGAL: 10.0, TENANT_SUPPORT: 30.0, TENANT_ANALYTICS: 9.0, TENANT_OPS: 29.0}
        return _timeline([
            _step(0, arrived=a, good=g, late={TENANT_SUPPORT: 12.0}, failed={TENANT_SUPPORT: 5.0},
                  expired={TENANT_SUPPORT: 3.0, TENANT_OPS: 1.0}),
        ])

    def test_tenants_in_scenario_order(self):
        br = blast_radius(self._tl(), 0.0, 1.0)
        assert [t.tenant for t in br.tenants] == [t.name for t in default_tenants()]

    def test_success_ratio_and_flag(self):
        br = blast_radius(self._tl(), 0.0, 1.0, slo=0.95)
        assert br.impact(TENANT_LEGAL).success_ratio == approx(1.0)
        assert br.impact(TENANT_SUPPORT).success_ratio == approx(0.6)
        assert br.impact(TENANT_ANALYTICS).success_ratio == approx(0.9)
        assert br.impact(TENANT_OPS).success_ratio == approx(29.0 / 30.0)
        assert br.affected == (TENANT_SUPPORT, TENANT_ANALYTICS)

    def test_slo_is_strict_lower_bound(self):
        br = blast_radius(self._tl(), 0.0, 1.0, slo=0.9)
        assert TENANT_ANALYTICS not in br.affected          # ровно 0.9 — не нарушение

    def test_counters(self):
        s = blast_radius(self._tl(), 0.0, 1.0).impact(TENANT_SUPPORT)
        assert (s.arrived, s.good, s.late, s.failed, s.expired) == (50.0, 30.0, 12.0, 5.0, 3.0)
        assert s.request_class == "interactive"
        assert blast_radius(self._tl(), 0.0, 1.0).impact(TENANT_ANALYTICS).request_class == "batch"

    def test_traffic_share_and_classes(self):
        br = blast_radius(self._tl(), 0.0, 1.0)
        assert br.traffic_share_affected == approx(60.0 / 100.0)
        assert br.by_class["batch"] == approx(0.9)
        assert br.by_class["interactive"] == approx(69.0 / 90.0)

    def test_tenant_without_traffic_is_not_affected(self):
        br = blast_radius(_timeline([_step(0, arrived={TENANT_OPS: 10.0}, good={TENANT_OPS: 10.0})]), 0.0, 1.0)
        assert br.impact(TENANT_LEGAL).success_ratio == 1.0 and not br.impact(TENANT_LEGAL).affected

    def test_window_restricts_the_sum(self):
        steps = [_step(0, arrived={TENANT_OPS: 10.0}, good={TENANT_OPS: 0.0}),
                 _step(1, arrived={TENANT_OPS: 10.0}, good={TENANT_OPS: 10.0})]
        br = blast_radius(_timeline(steps), 1.0, 2.0)
        assert br.impact(TENANT_OPS).arrived == 10.0 and TENANT_OPS not in br.affected
        assert br.window == (1.0, 2.0)


@pytest.mark.unit
class TestRecoveryTime:
    def test_strict_thresholds(self):
        tl = _recovering_timeline()
        r = recovery_time(tl, 20.0, max_retry_share=0.0, min_goodput=1.0, hold_s=10.0)
        assert r == approx(10.0)      # норма начинается с t=30; отсчёт от конца отказа (t=20)

    def test_window_average_is_used(self):
        tl = _recovering_timeline()
        # окно [29, 39): один плохой шаг из десяти — доля повторов 10/110 = 0.09 <= 0.1, goodput 95/100 >= 0.95
        assert recovery_time(tl, 20.0, max_retry_share=0.1, min_goodput=0.95, hold_s=10.0) == approx(9.0)

    def test_already_healthy_at_incident_end(self):
        assert recovery_time(_recovering_timeline(), 50.0, hold_s=10.0) == approx(0.0)

    def test_never_recovers(self):
        steps = [_step(t, arrived={TENANT_SUPPORT: 10.0}, good={TENANT_SUPPORT: 2.0}, first=10.0, retry=40.0)
                 for t in range(60)]
        assert recovery_time(_timeline(steps), 10.0, hold_s=10.0) is None

    def test_window_must_fit_in_horizon(self):
        assert recovery_time(_recovering_timeline(), 20.0, hold_s=80.0) is None
        assert recovery_time(_recovering_timeline(), 20.0, hold_s=70.0, max_retry_share=0.5,
                             min_goodput=0.5) is not None

    def test_hold_means_sustained(self):
        steps = []
        for t in range(100):
            glitch = 40 <= t < 45
            bad = t < 30 or glitch
            steps.append(_step(t, arrived={TENANT_SUPPORT: 10.0}, good={TENANT_SUPPORT: 5.0 if bad else 10.0},
                               first=10.0, retry=10.0 if bad else 0.0))
        tl = _timeline(steps)
        r = recovery_time(tl, 20.0, max_retry_share=0.0, min_goodput=1.0, hold_s=20.0)
        assert r == approx(25.0)      # короткая «ровная» полоса 30-39 не считается: окно 20 с захватывает сбой

    def test_empty_timeline(self):
        assert recovery_time(_timeline([]), 0.0) is None


# ======================================================================= итог: сценарий целиком (нужны оба задания)


@pytest.fixture(scope="module")
def scenario():
    return game_day_2_scenario()


@pytest.fixture(scope="module")
def timelines(scenario):
    return {s.name: simulate(scenario, s) for s in (UNCOORDINATED, BOUNDED, COORDINATED)}


def _accounted(tl):
    arrived = sum(sum(s.arrived.values()) for s in tl.steps)
    done = sum(sum(s.good.values()) + sum(s.late.values()) + sum(s.failed.values()) + sum(s.expired.values())
               for s in tl.steps)
    last = tl.steps[-1]
    return arrived, done + last.queue + last.pending_retries


@pytest.mark.unit
class TestStormScenario:
    def test_no_request_is_lost_or_invented(self, timelines):
        for tl in timelines.values():
            arrived, accounted = _accounted(tl)
            assert accounted == pytest.approx(arrived, rel=1e-6)

    def test_surge_is_three_times(self, scenario):
        assert scenario.profile.rate_at(0.0) == 5.0
        assert scenario.profile.rate_at(600.0) == 15.0
        assert scenario.incident_window == (420.0, 1320.0)

    def test_uncoordinated_is_mostly_retries(self, scenario, timelines):
        tl = timelines[UNCOORDINATED.name]
        start, _ = scenario.incident_window
        assert retry_share(tl, start + 660.0, start + 720.0) > 0.85       # «через 12 минут — в основном повторы»
        assert amplification(tl, start + 600.0, start + 720.0) > 5.0

    def test_uncoordinated_matches_analytic_steady_state(self, scenario, timelines):
        tl = timelines[BOUNDED.name]
        s = steady_state(5.1, scenario.provider_limit_rps, 0.5, 3)
        assert retry_share(tl, 900.0, 1300.0) == pytest.approx(s.retry_share, abs=0.08)

    def test_story_number_about_forty_percent(self):
        sc = game_day_2_scenario(intensity=0.3)
        tl = simulate(sc, BOUNDED)
        assert 0.33 <= retry_share(tl, 800.0, 1300.0) <= 0.48

    def test_coordination_keeps_retries_small(self, scenario, timelines):
        tl = timelines[COORDINATED.name]
        assert retry_share(tl, 600.0, 1300.0) < 0.15

    def test_goodput_and_recovery(self, scenario, timelines):
        start, end = scenario.incident_window
        bad, good = timelines[UNCOORDINATED.name], timelines[COORDINATED.name]
        assert goodput_ratio(bad, start, end) < 0.85
        assert goodput_ratio(good, start, end) > 0.95
        r_bad, r_good = recovery_time(bad, end), recovery_time(good, end)
        assert r_bad is None or r_bad > 120.0
        assert r_good is not None and r_good <= 30.0

    def test_blast_radius_is_smaller_with_coordination(self, scenario, timelines):
        start, _ = scenario.incident_window
        horizon = scenario.horizon_s
        bad = blast_radius(timelines[UNCOORDINATED.name], start, horizon)
        good = blast_radius(timelines[COORDINATED.name], start, horizon)
        assert len(bad.affected) >= 2 and len(good.affected) == 0
        assert TENANT_LEGAL not in bad.affected      # local_only тенант не ходит к провайдеру

    def test_autoscaler_pays_for_retries(self, scenario, timelines):
        bad, good = timelines[UNCOORDINATED.name], timelines[COORDINATED.name]
        assert replica_seconds(bad, 0.0, scenario.horizon_s) > replica_seconds(good, 0.0, scenario.horizon_s)

    def test_breaker_opens_only_when_enabled(self, timelines):
        assert all(s.breaker == BREAKER_CLOSED for s in timelines[UNCOORDINATED.name].steps)

    def test_local_only_tenants_never_call_the_provider(self):
        tenants = tuple(TenantSpec(t.name, t.share, True, t.deadline_s) for t in default_tenants())
        sc = game_day_2_scenario(tenants=tenants)
        tl = simulate(sc, UNCOORDINATED)
        assert sum(s.calls_first + s.calls_retry for s in tl.steps) == 0.0

    def test_report_fields(self, timelines):
        rep = build_report(timelines[COORDINATED.name])
        assert rep.strategy == COORDINATED.name and rep.peak_replicas >= 6
        assert 0.0 <= rep.peak_retry_share <= 1.0

    def test_each_lever_alone(self, scenario):
        reps = run_ablation(scenario)
        base = reps[UNCOORDINATED.name]
        assert reps["лимит повторов"].peak_retry_share < 0.2
        assert reps["лимит повторов"].goodput_incident > base.goodput_incident
        # один лишь приоритет нового трафика шторм не гасит: повторы по-прежнему занимают провайдера
        assert reps["приоритет нового"].peak_retry_share > 0.8
        assert (reps["приоритет нового"].recovery_s or math.inf) > 60.0

    def test_breaker_alone_moves_the_storm_to_the_local_fleet(self):
        tight = game_day_2_scenario(fleet=FleetSpec(max_replicas=12))      # GPU-флот ограничен бюджетом
        alone = run_ablation(tight, levers={"breaker": LEVERS["breaker + spillover"]})["breaker"]
        assert alone.goodput_incident < 0.3            # всё облачное ушло в FIFO-очередь локального флота
        assert TENANT_LEGAL in alone.blast.affected    # пострадал тенант, который к провайдеру не ходит
        full = build_report(simulate(tight, COORDINATED))
        assert full.goodput_incident > 0.65 and TENANT_LEGAL not in full.blast.affected
        assert (full.recovery_s or 0.0) <= 30.0

    def test_compare_strategies_keys(self, scenario):
        reps = compare_strategies(scenario, (BOUNDED, COORDINATED))
        assert list(reps) == [BOUNDED.name, COORDINATED.name]


@pytest.mark.unit
class TestStandCalibration:
    def test_strategy_from_config(self):
        st = strategy_from_config(staging_as_found())
        assert st.retry.max_calls == 27 and st.retry.base_delay_s == 0.4

    def test_model_matches_stand(self):
        reqs = traffic(1500, seed=1)
        cal = calibrate_with_testkit(staging_as_found(), 0.5, reqs)
        assert cal.cloud_requests > 400
        assert cal.extra_calls_stand == pytest.approx(cal.extra_calls_model, abs=0.35)
        assert cal.calls_per_request_faulty > cal.calls_per_request_healthy
