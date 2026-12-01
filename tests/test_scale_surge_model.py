import dataclasses
import math

import pytest

from app.scaling.surge_model import (
    SIGNAL_CPU,
    SIGNAL_NONE,
    SIGNAL_QUEUE_WAIT,
    FleetConfig,
    ScaleRule,
    SurgeReport,
    TrafficProfile,
    compare_rules,
    cpu_utilization,
    first_overload_s,
    monday_fleet,
    monday_profile,
    queue_wait_s,
    required_replicas,
    simulate_surge,
    standard_rules,
    warm_reserve_needed,
)

DURATION_S = 7200.0


def _flat_overload_fleet(**kw) -> FleetConfig:
    params = dict(replica_rps=1.0, initial_replicas=1, cold_start_s=5.0, slo_wait_s=3.0, max_replicas=4)
    params.update(kw)
    return FleetConfig(**params)


def _flat_profile(rps: float = 2.0) -> TrafficProfile:
    return TrafficProfile(base_rps=rps, peak_rps=rps, ramp_start_s=0.0, ramp_s=0.0, hold_s=0.0)


@pytest.fixture(scope="module")
def reports() -> dict[str, SurgeReport]:
    rules = list(standard_rules()) + [
        ScaleRule("warm_full", SIGNAL_QUEUE_WAIT, threshold=5.0, step=2, cooldown_s=60.0, warm_reserve=8),
        ScaleRule("cpu_50", SIGNAL_CPU, threshold=0.5, step=2, cooldown_s=60.0),
    ]
    return compare_rules(monday_profile(), monday_fleet(), rules, duration_s=DURATION_S)


@pytest.mark.unit
class TestValidation:
    def test_profile_rejects_bad_values(self):
        ok = dict(base_rps=0.7, peak_rps=5.6, ramp_start_s=300.0, ramp_s=600.0, hold_s=1800.0)
        TrafficProfile(**ok)
        for field, value in [
            ("base_rps", 0.0),
            ("base_rps", math.inf),
            ("peak_rps", 0.5),
            ("peak_rps", math.inf),
            ("ramp_start_s", -1.0),
            ("ramp_s", -1.0),
            ("hold_s", math.inf),
        ]:
            with pytest.raises(ValueError):
                TrafficProfile(**{**ok, field: value})
        with pytest.raises(ValueError):
            TrafficProfile(base_rps=1.0, peak_rps=2.0, ramp_start_s=0.0, ramp_s=0.0, hold_s=0.0)

    def test_fleet_rejects_bad_values(self):
        ok = dict(replica_rps=0.4, initial_replicas=6, cold_start_s=840.0, slo_wait_s=5.0, max_replicas=16)
        FleetConfig(**ok)
        for field, value in [
            ("replica_rps", 0.0),
            ("replica_rps", math.inf),
            ("initial_replicas", 0),
            ("cold_start_s", -1.0),
            ("slo_wait_s", -0.1),
            ("max_replicas", 5),
            ("queue_limit", -1.0),
        ]:
            with pytest.raises(ValueError):
                FleetConfig(**{**ok, field: value})
        FleetConfig(**{**ok, "queue_limit": 0.0})

    def test_rule_rejects_bad_values(self):
        ScaleRule("none")
        ScaleRule("q", SIGNAL_QUEUE_WAIT, threshold=5.0)
        for kwargs in [
            dict(name="  "),
            dict(name="x", signal="gpu"),
            dict(name="x", signal=SIGNAL_CPU, threshold=0.0),
            dict(name="x", signal=SIGNAL_QUEUE_WAIT, threshold=math.inf),
            dict(name="x", step=0),
            dict(name="x", cooldown_s=-1.0),
            dict(name="x", warm_reserve=-1),
            dict(name="x", cpu_at_saturation=0.0),
            dict(name="x", cpu_at_saturation=1.5),
        ]:
            with pytest.raises(ValueError):
                ScaleRule(**kwargs)

    def test_simulate_rejects_bad_time_arguments(self):
        for kwargs in [dict(duration_s=0.0), dict(duration_s=10.0, step_s=0.0), dict(duration_s=math.inf)]:
            with pytest.raises(ValueError):
                simulate_surge(monday_profile(), monday_fleet(), ScaleRule("none"), **kwargs)


@pytest.mark.unit
class TestProfile:
    def test_rate_at_phases(self):
        p = monday_profile()
        assert p.rate_at(0.0) == pytest.approx(0.7)
        assert p.rate_at(299.0) == pytest.approx(0.7)
        assert p.rate_at(300.0) == pytest.approx(0.7)
        assert p.rate_at(600.0) == pytest.approx(0.7 + 4.9 * 0.5)
        assert p.rate_at(900.0) == pytest.approx(5.6)
        assert p.rate_at(2699.0) == pytest.approx(5.6)
        assert p.rate_at(2700.0) == pytest.approx(0.7)
        assert p.rate_at(5000.0) == pytest.approx(0.7)

    def test_instant_ramp_and_multiplier(self):
        p = TrafficProfile(base_rps=1.0, peak_rps=4.0, ramp_start_s=10.0, ramp_s=0.0, hold_s=20.0)
        assert p.rate_at(9.9) == 1.0
        assert p.rate_at(10.0) == 4.0
        assert p.rate_at(29.9) == 4.0
        assert p.rate_at(30.0) == 1.0
        assert p.multiplier == 4.0
        assert monday_profile().multiplier == pytest.approx(8.0)


@pytest.mark.unit
class TestFormulas:
    def test_required_replicas(self):
        assert required_replicas(5.6, 0.4) == 14
        assert required_replicas(2.1, 0.7) == 3  # 2.1 / 0.7 = 3.0000000000000004 в float
        assert required_replicas(4.2, 0.7) == 6
        assert required_replicas(5.6, 0.4, 0.8) == 18
        assert required_replicas(0.4, 0.4) == 1
        assert required_replicas(0.41, 0.4) == 2
        assert required_replicas(0.0, 0.4) == 0

    def test_required_replicas_validation(self):
        for args in [(-1.0, 0.4), (math.inf, 0.4), (1.0, 0.0), (1.0, 0.4, 0.0), (1.0, 0.4, 1.1)]:
            with pytest.raises(ValueError):
                required_replicas(*args)

    def test_cpu_utilization_is_capped_by_gpu_saturation(self):
        assert cpu_utilization(1.2, 6, 0.4) == pytest.approx(0.15)
        assert cpu_utilization(2.4, 6, 0.4) == pytest.approx(0.3)
        assert cpu_utilization(50.0, 6, 0.4) == pytest.approx(0.3)  # перегрузка CPU не добавляет
        assert cpu_utilization(2.4, 6, 0.4, cpu_at_saturation=0.5) == pytest.approx(0.5)
        with pytest.raises(ValueError):
            cpu_utilization(1.0, 0, 0.4)

    def test_queue_wait(self):
        assert queue_wait_s(0.0, 6, 0.4) == 0.0
        assert queue_wait_s(12.0, 6, 0.4) == pytest.approx(5.0)
        assert queue_wait_s(12.0, 12, 0.4) == pytest.approx(2.5)
        with pytest.raises(ValueError):
            queue_wait_s(-1.0, 6, 0.4)
        with pytest.raises(ValueError):
            queue_wait_s(1.0, 0, 0.4)

    def test_first_overload(self):
        p = monday_profile()
        assert first_overload_s(p, 2.4) == pytest.approx(300.0 + 600.0 * 1.7 / 4.9)
        assert first_overload_s(p, 5.6) is None
        assert first_overload_s(p, 10.0) is None
        assert first_overload_s(p, 0.5) == 0.0
        step = TrafficProfile(base_rps=1.0, peak_rps=4.0, ramp_start_s=10.0, ramp_s=0.0, hold_s=20.0)
        assert first_overload_s(step, 2.0) == 10.0
        with pytest.raises(ValueError):
            first_overload_s(p, 0.0)

    def test_warm_reserve_needed(self):
        p, f = monday_profile(), monday_fleet()
        # к моменту готовности новых реплик (508 + 840 с) трафик уже на плато 5,6 rps = 14 реплик
        assert warm_reserve_needed(p, f) == 14 - 6
        assert warm_reserve_needed(p, f, target_utilization=0.8) == 18 - 6
        calm = TrafficProfile(base_rps=0.7, peak_rps=2.0, ramp_start_s=0.0, ramp_s=60.0, hold_s=60.0)
        assert warm_reserve_needed(calm, f) == 0

    def test_warm_reserve_depends_on_cold_start(self):
        p = monday_profile()
        fast = dataclasses.replace(monday_fleet(), cold_start_s=60.0)
        # через минуту после начала перегрузки рост ещё не закончился
        t_ready = 300.0 + 600.0 * 1.7 / 4.9 + 60.0
        expected = required_replicas(p.rate_at(t_ready), 0.4) - 6
        assert warm_reserve_needed(p, fast) == expected
        assert 0 < expected < 8


@pytest.mark.unit
class TestSimulationByHand:
    def test_overload_without_scaling_matches_hand_calculation(self):
        r = simulate_surge(_flat_profile(2.0), _flat_overload_fleet(), ScaleRule("none"), duration_s=10.0)
        assert r.arrived == pytest.approx(20.0)
        assert r.served == pytest.approx(10.0)
        assert r.final_backlog == pytest.approx(10.0)
        assert r.late == pytest.approx(12.0)  # шаги 4..9: ожидание k секунд > SLO 3 с, по 2 запроса
        assert r.rejected == 0.0
        assert r.out_of_slo_share == pytest.approx(0.6)
        assert r.peak_backlog == pytest.approx(10.0)
        assert r.peak_wait_s == pytest.approx(9.0)
        assert r.peak_replicas == 1
        assert r.replica_seconds == pytest.approx(10.0)
        assert r.first_violation_at_s == 4.0
        assert r.recovered_at_s is None and r.outage_s is None
        assert r.scale_events == ()

    def test_queue_limit_rejects_overflow(self):
        fleet = _flat_overload_fleet(queue_limit=3.0, slo_wait_s=2.0)
        r = simulate_surge(_flat_profile(2.0), fleet, ScaleRule("none"), duration_s=10.0)
        assert r.rejected == pytest.approx(7.0)  # шаги 3..9 по одному запросу
        assert r.late == pytest.approx(7.0)      # принятые на тех же шагах ждут 3 с > 2 с
        assert r.peak_backlog == pytest.approx(3.0)
        assert r.first_violation_at_s == 3.0
        assert r.arrived == pytest.approx(r.served + r.rejected + r.final_backlog)

    def test_no_violation_when_capacity_is_enough(self):
        fleet = _flat_overload_fleet(initial_replicas=2, max_replicas=2)
        r = simulate_surge(_flat_profile(2.0), fleet, ScaleRule("none"), duration_s=10.0)
        assert r.late == 0.0 and r.rejected == 0.0
        assert r.first_violation_at_s is None
        assert r.recovered_at_s is None
        assert r.outage_s == 0.0
        assert r.final_backlog == pytest.approx(0.0)

    def test_recovery_is_reported_after_spike(self):
        p = TrafficProfile(base_rps=0.5, peak_rps=3.0, ramp_start_s=2.0, ramp_s=0.0, hold_s=10.0)
        fleet = _flat_overload_fleet(slo_wait_s=2.0)
        r = simulate_surge(p, fleet, ScaleRule("none"), duration_s=60.0)
        assert r.first_violation_at_s is not None
        assert r.recovered_at_s is not None and r.recovered_at_s < 60.0
        assert r.outage_s == pytest.approx(r.recovered_at_s - r.first_violation_at_s)
        assert r.outage_s > 0
        assert r.final_backlog == pytest.approx(0.0, abs=1e-6)


@pytest.mark.unit
class TestAutoscalerMechanics:
    def test_scale_event_respects_cold_start_cooldown_and_cap(self):
        fleet = _flat_overload_fleet(cold_start_s=7.0, max_replicas=4)
        rule = ScaleRule("q", SIGNAL_QUEUE_WAIT, threshold=1.0, step=1, cooldown_s=3.0)
        r = simulate_surge(_flat_profile(3.0), fleet, rule, duration_s=60.0)
        assert r.scale_events, "перегрузка должна вызвать масштабирование"
        for e in r.scale_events:
            assert e.ready_at_s - e.decided_at_s == pytest.approx(7.0)
            assert e.added == 1
        decided = [e.decided_at_s for e in r.scale_events]
        assert all(b - a >= 3.0 - 1e-9 for a, b in zip(decided, decided[1:]))
        assert sum(e.added for e in r.scale_events) == 3        # 1 + 3 = потолок 4
        assert r.peak_replicas == 4
        assert r.scale_events[0].decided_at_s == 1.0            # к t = 1 очередь 2 запроса, ожидание 2 с > порога 1 с

    def test_step_is_clipped_by_max_replicas(self):
        fleet = _flat_overload_fleet(max_replicas=3)
        rule = ScaleRule("q", SIGNAL_QUEUE_WAIT, threshold=1.0, step=5, cooldown_s=0.0)
        r = simulate_surge(_flat_profile(3.0), fleet, rule, duration_s=30.0)
        assert [e.added for e in r.scale_events] == [2]
        assert r.peak_replicas == 3

    def test_new_replicas_are_not_ready_before_cold_start(self):
        fleet = _flat_overload_fleet(cold_start_s=1000.0)
        rule = ScaleRule("q", SIGNAL_QUEUE_WAIT, threshold=1.0, step=2, cooldown_s=0.0)
        r = simulate_surge(_flat_profile(3.0), fleet, rule, duration_s=100.0)
        assert r.scale_events
        assert r.peak_replicas == 1
        assert r.replica_seconds == pytest.approx(100.0)

    def test_warm_reserve_is_ready_immediately_and_costs_replica_seconds(self):
        fleet = _flat_overload_fleet(max_replicas=4)
        r = simulate_surge(_flat_profile(2.0), fleet, ScaleRule("w", warm_reserve=1), duration_s=10.0)
        assert r.peak_replicas == 2
        assert r.replica_seconds == pytest.approx(20.0)
        assert r.late == 0.0

    def test_cpu_rule_with_low_threshold_does_react(self):
        fleet = _flat_overload_fleet(max_replicas=4)
        rule = ScaleRule("cpu", SIGNAL_CPU, threshold=0.2, step=1, cooldown_s=1.0)
        r = simulate_surge(_flat_profile(2.0), fleet, rule, duration_s=30.0)
        assert r.scale_events and r.scale_events[0].decided_at_s == 0.0

    def test_step_count_is_not_inflated_by_float_noise(self):
        r = simulate_surge(_flat_profile(1.0), _flat_overload_fleet(), ScaleRule("none"), duration_s=2.1, step_s=0.7)
        assert r.replica_seconds == pytest.approx(2.1)  # 3 шага, а не 4 (2.1 / 0.7 = 3.0000000000000004)
        assert r.arrived == pytest.approx(2.1)

    def test_step_s_changes_resolution_not_the_story(self):
        p, f = monday_profile(), monday_fleet()
        rule = standard_rules()[1]
        coarse = simulate_surge(p, f, rule, duration_s=DURATION_S, step_s=1.0)
        fine = simulate_surge(p, f, rule, duration_s=DURATION_S, step_s=0.5)
        assert fine.arrived == pytest.approx(coarse.arrived, rel=1e-3)
        assert fine.out_of_slo_share == pytest.approx(coarse.out_of_slo_share, abs=0.02)


@pytest.mark.unit
class TestMondayIncident:
    def test_same_traffic_for_all_rules(self, reports):
        arrived = {round(r.arrived, 6) for r in reports.values()}
        assert len(arrived) == 1
        assert list(reports) == ["cpu", "queue", "warm", "warm_full", "cpu_50"]

    def test_mass_balance(self, reports):
        for r in reports.values():
            assert r.arrived == pytest.approx(r.served + r.rejected + r.final_backlog, rel=1e-9)

    def test_standard_cpu_rule_reacts_early_but_cold_start_decides(self, reports):
        r, q = reports["cpu"], reports["queue"]
        first = r.scale_events[0]
        assert first.decided_at_s == pytest.approx(362.0, abs=2.0)  # CPU > 0.15 при потоке выше половины ёмкости
        assert first.ready_at_s - first.decided_at_s == pytest.approx(840.0)
        assert first.decided_at_s < q.scale_events[0].decided_at_s
        assert r.peak_replicas == 16
        assert r.first_violation_at_s == pytest.approx(563.0, abs=2.0)  # очередь всё равно вырастает
        assert r.out_of_slo_share == pytest.approx(0.757, abs=0.01)
        assert r.outage_s == pytest.approx(2285.0, abs=3.0)
        # решение на 200 секунд раньше почти ничего не меняет: доминирует холодный старт
        assert abs(r.out_of_slo_share - q.out_of_slo_share) < 0.03

    def test_cpu_rule_with_high_threshold_never_scales(self, reports):
        r = reports["cpu_50"]
        assert r.scale_events == ()
        assert r.peak_replicas == 6
        assert r.replica_seconds == pytest.approx(6 * DURATION_S)
        assert r.out_of_slo_share > 0.9
        assert r.first_violation_at_s == pytest.approx(563.0, abs=2.0)

    def test_queue_rule_scales_but_cold_start_dominates(self, reports):
        r = reports["queue"]
        first = r.scale_events[0]
        assert first.decided_at_s == pytest.approx(563.0, abs=2.0)
        assert first.ready_at_s - first.decided_at_s == pytest.approx(840.0)
        assert r.first_violation_at_s == pytest.approx(first.decided_at_s, abs=2.0)
        assert r.peak_replicas == 16
        assert r.out_of_slo_share == pytest.approx(0.764, abs=0.01)
        assert r.out_of_slo_share < reports["cpu_50"].out_of_slo_share
        # до готовности первых новых реплик очередь уже огромна
        assert r.peak_wait_s > 500

    def test_outage_lasts_far_beyond_the_spike_rise(self, reports):
        r = reports["queue"]
        assert r.outage_s == pytest.approx(2426.0, abs=3.0)
        assert r.recovered_at_s == pytest.approx(2989.0, abs=3.0)
        assert reports["cpu_50"].outage_s == pytest.approx(5887.0, abs=3.0)

    def test_two_warm_replicas_help_only_a_little(self, reports):
        q, w = reports["queue"], reports["warm"]
        assert w.out_of_slo_share < q.out_of_slo_share
        assert w.out_of_slo_share == pytest.approx(0.7365, abs=0.01)
        assert q.out_of_slo_share - w.out_of_slo_share < 0.1
        assert w.replica_seconds > q.replica_seconds
        assert w.first_violation_at_s > q.first_violation_at_s

    def test_reserve_computed_by_formula_removes_the_violation(self, reports):
        p, f = monday_profile(), monday_fleet()
        needed = warm_reserve_needed(p, f)
        assert needed == 8
        r = reports["warm_full"]
        assert r.late == 0.0 and r.rejected == 0.0
        assert r.first_violation_at_s is None and r.outage_s == 0.0
        assert r.peak_replicas == f.initial_replicas + needed
        assert r.scale_events == ()

    def test_one_replica_less_than_needed_is_not_enough(self):
        p, f = monday_profile(), monday_fleet()
        rule = ScaleRule("warm7", SIGNAL_QUEUE_WAIT, threshold=5.0, step=2, cooldown_s=60.0, warm_reserve=7)
        r = simulate_surge(p, f, rule, duration_s=DURATION_S)
        assert r.out_of_slo_share > 0.0

    def test_queue_limit_turns_waiting_into_rejections(self):
        p = monday_profile()
        f = dataclasses.replace(monday_fleet(), queue_limit=60.0)
        r = simulate_surge(p, f, standard_rules()[1], duration_s=DURATION_S)
        assert r.rejected > 0
        assert r.peak_backlog <= 60.0 + 1e-9
        assert r.peak_wait_s <= 60.0 / (6 * 0.4) + 1e-6
        assert r.out_of_slo_share == pytest.approx(0.377, abs=0.01)

    def test_simulation_is_deterministic(self):
        a = simulate_surge(monday_profile(), monday_fleet(), standard_rules()[1], duration_s=DURATION_S)
        b = simulate_surge(monday_profile(), monday_fleet(), standard_rules()[1], duration_s=DURATION_S)
        assert a == b
        assert a.arrived > 0 and a.scale_events


@pytest.mark.unit
class TestCompare:
    def test_duplicate_names_are_rejected(self):
        rules = [ScaleRule("a"), ScaleRule("a", SIGNAL_NONE)]
        with pytest.raises(ValueError):
            compare_rules(monday_profile(), monday_fleet(), rules, duration_s=100.0)

    def test_order_is_preserved(self):
        rules = [ScaleRule("b"), ScaleRule("a"), ScaleRule("c")]
        out = compare_rules(monday_profile(), monday_fleet(), rules, duration_s=100.0)
        assert list(out) == ["b", "a", "c"]
        assert all(out[k].name == k for k in out)
