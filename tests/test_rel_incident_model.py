from __future__ import annotations

import math
from dataclasses import replace

import pytest

from app.reliability.incident_model import (
    CascadeReport,
    IncidentScenario,
    SimulationReport,
    analyze,
    compare_scenarios,
    friday_incident_scenarios,
    littles_law,
    max_timeout_s,
    mean_hold_s,
    occupancy_at,
    rejected_share,
    request_hold_s,
    simulate,
    time_to_exhaustion_s,
    timed_out_share,
)


def make(**overrides) -> IncidentScenario:
    params = dict(
        name="s",
        arrival_rate_rps=4.0,
        pool_size=64,
        normal_latency_s=3.0,
        slow_latency_s=35.0,
        timeout_s=None,
    )
    params.update(overrides)
    return IncidentScenario(**params)


@pytest.mark.unit
class TestLittlesLaw:
    def test_basic(self):
        assert littles_law(4.0, 3.0) == pytest.approx(12.0)
        assert littles_law(4.0, 35.0) == pytest.approx(140.0)

    def test_zero_rate_is_zero_even_for_infinite_latency(self):
        assert littles_law(0.0, math.inf) == 0.0

    def test_infinite_latency(self):
        assert littles_law(4.0, math.inf) == math.inf

    @pytest.mark.parametrize("rate, latency", [(-1.0, 1.0), (1.0, -0.5)])
    def test_negative_arguments(self, rate, latency):
        with pytest.raises(ValueError):
            littles_law(rate, latency)


@pytest.mark.unit
class TestRequestHold:
    def test_no_timeout_holds_for_natural_latency(self):
        assert request_hold_s(35.0, None) == 35.0
        assert request_hold_s(math.inf, None) == math.inf

    def test_fast_response_under_timeout(self):
        assert request_hold_s(3.0, 10.0, max_attempts=3) == 3.0

    def test_response_exactly_at_timeout_succeeds(self):
        assert request_hold_s(10.0, 10.0, max_attempts=3) == 10.0

    def test_timeout_burns_every_attempt(self):
        assert request_hold_s(35.0, 10.0) == 10.0
        assert request_hold_s(35.0, 10.0, max_attempts=3) == 30.0
        assert request_hold_s(math.inf, 600.0, max_attempts=2) == 1200.0

    @pytest.mark.parametrize(
        "args",
        [(-1.0, 10.0, 1), (5.0, 0.0, 1), (5.0, -3.0, 1), (5.0, 10.0, 0)],
    )
    def test_validation(self, args):
        with pytest.raises(ValueError):
            request_hold_s(*args)


@pytest.mark.unit
class TestScenarioValidation:
    @pytest.mark.parametrize(
        "overrides",
        [
            {"name": ""},
            {"name": "   "},
            {"arrival_rate_rps": 0.0},
            {"arrival_rate_rps": -1.0},
            {"pool_size": 0},
            {"normal_latency_s": 0.0},
            {"slow_latency_s": -1.0},
            {"slow_latency_s": math.inf},
            {"timeout_s": 0.0},
            {"timeout_s": -5.0},
            {"max_attempts": 0},
            {"hang_share": -0.1},
            {"hang_share": 1.1},
        ],
    )
    def test_invalid_values(self, overrides):
        with pytest.raises(ValueError):
            make(**overrides)

    def test_is_frozen(self):
        scenario = make()
        with pytest.raises(Exception):
            scenario.pool_size = 1  # type: ignore[misc]

    def test_friday_scenarios(self):
        names = [s.name for s in friday_incident_scenarios()]
        assert names == ["no_timeout", "timeout_600s", "timeout_10s"]


@pytest.mark.unit
class TestMeanHold:
    def test_normal_phase(self):
        assert mean_hold_s(make(), slow=False) == pytest.approx(3.0)

    def test_slow_phase_no_timeout(self):
        assert mean_hold_s(make()) == pytest.approx(35.0)

    def test_timeout_caps_the_hold(self):
        assert mean_hold_s(make(timeout_s=10.0)) == pytest.approx(10.0)
        assert mean_hold_s(make(timeout_s=600.0)) == pytest.approx(35.0)

    def test_retries_multiply_the_hold(self):
        assert mean_hold_s(make(timeout_s=10.0, max_attempts=3)) == pytest.approx(30.0)

    def test_hung_requests_hold_until_timeout(self):
        scenario = make(timeout_s=600.0, hang_share=0.05)
        assert mean_hold_s(scenario) == pytest.approx(0.95 * 35.0 + 0.05 * 600.0)

    def test_hung_requests_without_timeout_are_infinite(self):
        assert mean_hold_s(make(hang_share=0.05)) == math.inf

    def test_zero_hang_share_does_not_produce_nan(self):
        value = mean_hold_s(make(hang_share=0.0))
        assert value == pytest.approx(35.0)
        assert not math.isnan(value)

    def test_full_hang_with_timeout(self):
        assert mean_hold_s(make(timeout_s=10.0, hang_share=1.0)) == pytest.approx(10.0)


@pytest.mark.unit
class TestOccupancy:
    def test_before_slowdown_is_steady_state(self):
        assert occupancy_at(make(), -5.0) == pytest.approx(12.0)
        assert occupancy_at(make(), 0.0) == pytest.approx(12.0)

    def test_old_requests_leave_as_new_ones_arrive(self):
        # пока не прошло normal_latency_s, занято столько же, сколько было
        assert occupancy_at(make(), 1.5) == pytest.approx(12.0)
        assert occupancy_at(make(), 3.0) == pytest.approx(12.0)

    def test_growth_without_timeout(self):
        assert occupancy_at(make(), 10.0) == pytest.approx(40.0)
        assert occupancy_at(make(), 16.0) == pytest.approx(64.0)
        assert occupancy_at(make(), 35.0) == pytest.approx(140.0)
        assert occupancy_at(make(), 1000.0) == pytest.approx(140.0)

    def test_timeout_flattens_growth(self):
        scenario = make(timeout_s=10.0)
        assert occupancy_at(scenario, 10.0) == pytest.approx(40.0)
        assert occupancy_at(scenario, 1000.0) == pytest.approx(40.0)

    def test_hung_requests_keep_accumulating(self):
        scenario = make(slow_latency_s=2.0, normal_latency_s=1.0, arrival_rate_rps=1.0, hang_share=0.1)
        assert occupancy_at(scenario, 2.0) == pytest.approx(2.0)
        assert occupancy_at(scenario, 12.0) == pytest.approx(0.9 * 2.0 + 0.1 * 12.0)


@pytest.mark.unit
class TestTimeToExhaustion:
    def test_story_numbers(self):
        # 4 запроса/с, 64 слота, ответы по 35 с, таймаута нет
        assert time_to_exhaustion_s(make()) == pytest.approx(16.0)

    def test_default_600s_timeout_is_no_protection(self):
        assert time_to_exhaustion_s(make(timeout_s=600.0)) == pytest.approx(16.0)

    def test_short_timeout_never_exhausts_pool(self):
        assert time_to_exhaustion_s(make(timeout_s=10.0)) is None

    def test_retries_bring_the_exhaustion_back(self):
        assert time_to_exhaustion_s(make(timeout_s=10.0, max_attempts=3)) == pytest.approx(16.0)

    def test_pool_already_full(self):
        assert time_to_exhaustion_s(make(pool_size=10)) == 0.0

    def test_depends_on_rate_not_on_slow_latency(self):
        assert time_to_exhaustion_s(make(arrival_rate_rps=8.0)) == pytest.approx(8.0)
        assert time_to_exhaustion_s(make(slow_latency_s=120.0)) == pytest.approx(16.0)

    def test_hung_tail_exhausts_slowly(self):
        scenario = make(
            arrival_rate_rps=1.0,
            pool_size=10,
            normal_latency_s=1.0,
            slow_latency_s=2.0,
            hang_share=0.1,
        )
        assert time_to_exhaustion_s(scenario) == pytest.approx(82.0)

    def test_hung_tail_with_timeout_stops_growing(self):
        scenario = make(
            arrival_rate_rps=1.0,
            pool_size=10,
            normal_latency_s=1.0,
            slow_latency_s=2.0,
            hang_share=0.1,
            timeout_s=50.0,
        )
        # на плато занято 0.9*2 + 0.1*50 = 6.8 < 10
        assert time_to_exhaustion_s(scenario) is None

    def test_crossing_between_breakpoints_is_interpolated(self):
        scenario = make(
            arrival_rate_rps=2.0,
            pool_size=30,
            normal_latency_s=1.0,
            slow_latency_s=100.0,
        )
        assert time_to_exhaustion_s(scenario) == pytest.approx(15.0)


@pytest.mark.unit
class TestShares:
    def test_rejected_share_saturated(self):
        assert rejected_share(make()) == pytest.approx(1 - 64 / 140)
        assert rejected_share(make(timeout_s=600.0)) == pytest.approx(1 - 64 / 140)

    def test_rejected_share_when_pool_is_enough(self):
        assert rejected_share(make(timeout_s=10.0)) == 0.0

    def test_rejected_share_exactly_at_capacity(self):
        assert rejected_share(make(timeout_s=16.0)) == pytest.approx(0.0)

    def test_hung_without_timeout_rejects_everything(self):
        assert rejected_share(make(hang_share=0.05)) == 1.0

    def test_hung_with_long_timeout(self):
        demand = 4.0 * (0.95 * 35.0 + 0.05 * 600.0)
        assert rejected_share(make(timeout_s=600.0, hang_share=0.05)) == pytest.approx(1 - 64 / demand)

    def test_timed_out_share(self):
        assert timed_out_share(make()) == 0.0
        assert timed_out_share(make(timeout_s=600.0)) == 0.0
        assert timed_out_share(make(timeout_s=10.0)) == 1.0
        assert timed_out_share(make(timeout_s=40.0)) == 0.0
        assert timed_out_share(make(timeout_s=600.0, hang_share=0.05)) == pytest.approx(0.05)
        assert timed_out_share(make(timeout_s=10.0, hang_share=0.05)) == pytest.approx(1.0)


@pytest.mark.unit
class TestMaxTimeout:
    def test_values(self):
        assert max_timeout_s(4.0, 64) == pytest.approx(12.8)
        assert max_timeout_s(4.0, 64, utilization_limit=1.0) == pytest.approx(16.0)
        assert max_timeout_s(4.0, 64, max_attempts=3) == pytest.approx(0.8 * 64 / 12.0)

    def test_result_really_keeps_pool_alive(self):
        limit = max_timeout_s(4.0, 64)
        assert time_to_exhaustion_s(make(timeout_s=limit)) is None
        assert time_to_exhaustion_s(make(timeout_s=limit * 1.5)) is not None

    @pytest.mark.parametrize(
        "args",
        [(0.0, 64, 0.8, 1), (4.0, 0, 0.8, 1), (4.0, 64, 0.0, 1), (4.0, 64, 1.5, 1), (4.0, 64, 0.8, 0)],
    )
    def test_validation(self, args):
        with pytest.raises(ValueError):
            max_timeout_s(*args)


@pytest.mark.unit
class TestAnalyze:
    def test_no_timeout_report(self):
        report = analyze(make(name="no_timeout"))
        assert isinstance(report, CascadeReport)
        assert report.name == "no_timeout"
        assert report.pool_size == 64
        assert report.normal_in_flight == pytest.approx(12.0)
        assert report.demand_in_flight == pytest.approx(140.0)
        assert report.saturated is True
        assert report.time_to_exhaustion_s == pytest.approx(16.0)
        assert report.rejected_share == pytest.approx(1 - 64 / 140)
        assert report.timed_out_share == 0.0
        assert report.failed_share == pytest.approx(1 - 64 / 140)

    def test_short_timeout_report(self):
        report = analyze(make(name="t10", timeout_s=10.0))
        assert report.saturated is False
        assert report.time_to_exhaustion_s is None
        assert report.rejected_share == 0.0
        assert report.timed_out_share == 1.0
        assert report.failed_share == 1.0
        assert report.demand_in_flight == pytest.approx(40.0)

    def test_failed_share_combines_rejected_and_timed_out(self):
        report = analyze(make(timeout_s=10.0, max_attempts=3))
        assert report.rejected_share == pytest.approx(1 - 64 / 120)
        assert report.timed_out_share == 1.0
        assert report.failed_share == pytest.approx(1.0)

        report = analyze(make(timeout_s=600.0, hang_share=0.05))
        expected = report.rejected_share + (1 - report.rejected_share) * 0.05
        assert report.failed_share == pytest.approx(expected)

    def test_infinite_demand_is_reported(self):
        report = analyze(make(hang_share=0.05))
        assert report.demand_in_flight == math.inf
        assert report.saturated is True
        assert report.rejected_share == 1.0

    def test_compare_keeps_order_and_names(self):
        result = compare_scenarios(friday_incident_scenarios())
        assert list(result) == ["no_timeout", "timeout_600s", "timeout_10s"]
        assert result["no_timeout"].saturated and result["timeout_600s"].saturated
        assert not result["timeout_10s"].saturated
        assert result["no_timeout"].rejected_share == pytest.approx(result["timeout_600s"].rejected_share)

    def test_compare_rejects_duplicate_names(self):
        with pytest.raises(ValueError):
            compare_scenarios([make(name="a"), make(name="a", timeout_s=5.0)])

    def test_compare_accepts_any_iterable(self):
        result = compare_scenarios(s for s in [make(name="a"), make(name="b", timeout_s=5.0)])
        assert list(result) == ["a", "b"]


@pytest.mark.unit
class TestSimulation:
    def test_accounting_is_consistent(self):
        report = simulate(make(), slow_start_s=60.0, duration_s=300.0)
        assert isinstance(report, SimulationReport)
        assert report.arrived == 1200
        assert report.accepted + report.rejected == report.arrived
        assert report.ok + report.timed_out + report.hung == report.accepted
        assert report.slow_arrived == 960

    def test_no_timeout_exhausts_pool_like_the_formula(self):
        scenario = make()
        report = simulate(scenario, slow_start_s=60.0, duration_s=300.0)
        assert report.peak_in_flight == 64
        assert report.first_full_at_s is not None
        assert abs(report.first_full_at_s - time_to_exhaustion_s(scenario)) <= 1 / 4.0 + 1e-9
        assert report.rejected > 0

    def test_rejected_share_matches_analytic_estimate(self):
        scenario = make()
        report = simulate(scenario, slow_start_s=60.0, duration_s=1260.0)
        assert report.rejected_share_slow == pytest.approx(rejected_share(scenario), abs=0.02)

    def test_short_timeout_keeps_pool_alive(self):
        report = simulate(make(timeout_s=10.0), slow_start_s=60.0, duration_s=300.0)
        assert report.peak_in_flight == 40
        assert report.rejected == 0
        assert report.first_full_at_s is None
        assert report.timed_out == report.slow_arrived
        assert report.ok == report.arrived - report.slow_arrived

    def test_timeout_with_retries_exhausts_again(self):
        report = simulate(make(timeout_s=10.0, max_attempts=3), slow_start_s=60.0, duration_s=300.0)
        assert report.peak_in_flight == 64
        assert report.rejected > 0

    def test_hang_share_is_deterministic_and_exact(self):
        scenario = make(
            arrival_rate_rps=1.0,
            pool_size=1000,
            normal_latency_s=1.0,
            slow_latency_s=2.0,
            hang_share=0.1,
        )
        first = simulate(scenario, slow_start_s=0.0, duration_s=100.0)
        second = simulate(scenario, slow_start_s=0.0, duration_s=100.0)
        assert first == second
        assert first.hung == 10
        assert first.ok == 90
        assert first.rejected == 0

    def test_hung_requests_with_timeout_are_timed_out(self):
        scenario = make(
            arrival_rate_rps=1.0,
            pool_size=1000,
            normal_latency_s=1.0,
            slow_latency_s=2.0,
            hang_share=0.1,
            timeout_s=5.0,
        )
        report = simulate(scenario, slow_start_s=0.0, duration_s=100.0)
        assert report.hung == 0
        assert report.timed_out == 10
        assert report.ok == 90

    def test_slot_freed_at_the_same_instant_is_reusable(self):
        scenario = make(
            arrival_rate_rps=1.0,
            pool_size=1,
            normal_latency_s=1.0,
            slow_latency_s=1.0,
        )
        report = simulate(scenario, slow_start_s=1000.0, duration_s=10.0)
        assert report.arrived == 10
        assert report.rejected == 0

    @pytest.mark.parametrize("rate, pool", [(2.0, 32), (4.0, 64), (8.0, 100), (5.0, 50)])
    def test_formula_and_simulation_agree(self, rate, pool):
        scenario = make(arrival_rate_rps=rate, pool_size=pool)
        expected = time_to_exhaustion_s(scenario)
        report = simulate(scenario, slow_start_s=60.0, duration_s=400.0)
        assert expected is not None and report.first_full_at_s is not None
        assert abs(report.first_full_at_s - expected) <= 1 / rate + 1e-9

    def test_validation(self):
        with pytest.raises(ValueError):
            simulate(make(), slow_start_s=-1.0, duration_s=10.0)
        with pytest.raises(ValueError):
            simulate(make(), slow_start_s=0.0, duration_s=0.0)

    def test_scenarios_do_not_share_state(self):
        base = make()
        a = simulate(base, slow_start_s=60.0, duration_s=200.0)
        simulate(replace(base, timeout_s=10.0), slow_start_s=60.0, duration_s=200.0)
        assert simulate(base, slow_start_s=60.0, duration_s=200.0) == a
