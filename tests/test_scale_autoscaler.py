import dataclasses
import math

import pytest

from app.scaling.autoscaler import (
    METRIC_CONCURRENCY,
    METRIC_CPU,
    METRIC_GPU_UTIL,
    METRIC_KV,
    METRIC_WAITING,
    REASON_HELD,
    REASON_NO_SIGNAL,
    REASON_SCALE_DOWN,
    REASON_SCALE_UP,
    REASON_STEADY,
    Autoscaler,
    AutoscalerConfig,
    BurstProfile,
    ScalingPolicy,
    ServiceModel,
    bursty_profile,
    compare_policies,
    concurrency_target,
    desired_replicas,
    limit_step,
    max_target_utilization,
    pool_load,
    ramp_profile,
    scenario_fleet,
    simulate_fleet,
    stabilize,
    standard_policies,
)
from app.scaling.signals import (
    STATE_NORMAL,
    STATE_UNKNOWN,
    PoolReport,
    PoolSignals,
    SaturationIndex,
)
from app.scaling.surge_model import FleetConfig, TrafficProfile, monday_fleet, monday_profile


def _fleet(**kw) -> FleetConfig:
    base = dict(replica_rps=0.4, initial_replicas=6, cold_start_s=300.0, slo_wait_s=5.0, max_replicas=16)
    base.update(kw)
    return FleetConfig(**base)


def _signal_policy(target=4.8, lo=6, hi=16, **cfg) -> ScalingPolicy:
    return ScalingPolicy("signal", METRIC_CONCURRENCY, AutoscalerConfig(target, lo, hi, **cfg))


def _report(signals: PoolSignals, state: str = STATE_NORMAL) -> PoolReport:
    idx = SaturationIndex(value=0.5, dominant="queue", components={})
    return PoolReport(t_s=signals.t_s, state=state, index=idx, signals=signals, raw=signals)


# ---------------------------------------------------------------------------
# Конфигурация
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestConfig:
    def test_defaults_are_valid(self):
        cfg = AutoscalerConfig(target_per_replica=6.0)
        assert cfg.min_replicas == 1 and cfg.tolerance == 0.1
        assert cfg.scale_down_window_s == 300.0 and cfg.scale_up_window_s == 0.0
        assert cfg.count_warming is True

    @pytest.mark.parametrize(
        "kw",
        [
            dict(target_per_replica=0.0),
            dict(target_per_replica=math.inf),
            dict(target_per_replica=1.0, min_replicas=0),
            dict(target_per_replica=1.0, min_replicas=5, max_replicas=4),
            dict(target_per_replica=1.0, tolerance=1.0),
            dict(target_per_replica=1.0, tolerance=-0.1),
            dict(target_per_replica=1.0, scale_up_window_s=-1.0),
            dict(target_per_replica=1.0, scale_down_window_s=math.nan),
            dict(target_per_replica=1.0, scale_up_period_s=0.0),
            dict(target_per_replica=1.0, scale_down_period_s=-5.0),
            dict(target_per_replica=1.0, scale_up_pods=0),
            dict(target_per_replica=1.0, scale_down_pods=0),
        ],
    )
    def test_invalid_config(self, kw):
        with pytest.raises(ValueError):
            AutoscalerConfig(**kw)


# ---------------------------------------------------------------------------
# Чистые функции контроллера
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestPoolLoad:
    def test_concurrency_is_running_plus_waiting(self):
        s = PoolSignals(t_s=0.0, replicas=4, running=30.0, waiting=6.0)
        assert pool_load(s, METRIC_CONCURRENCY) == 36.0
        assert pool_load(s) == 36.0

    def test_waiting_only(self):
        s = PoolSignals(t_s=0.0, replicas=4, running=30.0, waiting=6.0)
        assert pool_load(s, METRIC_WAITING) == 6.0

    def test_kv_is_mean_times_replicas(self):
        s = PoolSignals(t_s=0.0, replicas=4, kv_mean=0.5)
        assert pool_load(s, METRIC_KV) == pytest.approx(2.0)

    def test_no_signal_is_none_not_zero(self):
        assert pool_load(PoolSignals(t_s=0.0, replicas=0), METRIC_CONCURRENCY) is None
        assert pool_load(PoolSignals(t_s=0.0, replicas=3, kv_mean=None), METRIC_KV) is None

    def test_cpu_and_unknown_metrics_are_rejected(self):
        s = PoolSignals(t_s=0.0, replicas=1)
        for metric in (METRIC_CPU, METRIC_GPU_UTIL, "bogus"):
            with pytest.raises(ValueError):
                pool_load(s, metric)


@pytest.mark.unit
class TestDesiredReplicas:
    def test_ceil_of_load_over_target(self):
        assert desired_replicas(36.0, 6.0, 4, tolerance=0.0) == 6
        assert desired_replicas(37.0, 6.0, 4, tolerance=0.0) == 7

    def test_float_noise_does_not_add_a_replica(self):
        # 2.1 / 0.7 == 3.0000000000000004
        assert desired_replicas(2.1, 0.7, 1, tolerance=0.0) == 3

    def test_zero_load_wants_zero(self):
        assert desired_replicas(0.0, 6.0, 4) == 0

    def test_tolerance_dead_zone_keeps_planned(self):
        # 4 реплики, цель 6: нагрузка 24 — ровно цель. 26 (+8%) внутри зоны, 27 (+12,5%) снаружи
        assert desired_replicas(26.0, 6.0, 4, tolerance=0.1) == 4
        assert desired_replicas(27.0, 6.0, 4, tolerance=0.1) == 5
        assert desired_replicas(22.0, 6.0, 4, tolerance=0.1) == 4

    def test_tolerance_boundary_is_inclusive(self):
        # ratio ровно 1.1: нагрузка 26.4 при planned=4, цели 6
        assert desired_replicas(26.4, 6.0, 4, tolerance=0.1) == 4

    def test_scale_down_below_dead_zone(self):
        assert desired_replicas(12.0, 6.0, 4, tolerance=0.1) == 2

    def test_planned_zero_has_no_dead_zone(self):
        assert desired_replicas(5.0, 6.0, 0) == 1

    @pytest.mark.parametrize(
        "args",
        [(-1.0, 6.0, 4), (math.inf, 6.0, 4), (1.0, 0.0, 4), (1.0, math.nan, 4), (1.0, 6.0, -1)],
    )
    def test_invalid_args(self, args):
        with pytest.raises(ValueError):
            desired_replicas(*args)

    def test_invalid_tolerance(self):
        with pytest.raises(ValueError):
            desired_replicas(1.0, 6.0, 4, tolerance=1.5)


@pytest.mark.unit
class TestStabilize:
    def test_scale_down_waits_for_the_window(self):
        # были рекомендации 10 и 9, сейчас 6; текущее 10 — держим, пока 10 в окне
        hist = [(0.0, 10), (60.0, 9)]
        assert stabilize(hist, 120.0, 10, 6, 0.0, 300.0) == 10

    def test_scale_down_picks_max_of_window_not_current(self):
        hist = [(0.0, 10), (200.0, 8)]
        # на t=310 рекомендация 10 (возраст 310) уже вне окна 300, остаётся 8
        assert stabilize(hist, 310.0, 12, 6, 0.0, 300.0) == 8

    def test_window_boundary_is_strict(self):
        hist = [(0.0, 10)]
        assert stabilize(hist, 299.0, 10, 6, 0.0, 300.0) == 10
        assert stabilize(hist, 300.0, 10, 6, 0.0, 300.0) == 6

    def test_zero_down_window_follows_desired(self):
        assert stabilize([(0.0, 10)], 5.0, 10, 6, 0.0, 0.0) == 6

    def test_scale_up_is_immediate_with_zero_window(self):
        assert stabilize([(0.0, 6)], 15.0, 6, 12, 0.0, 300.0) == 12

    def test_scale_up_takes_min_of_up_window(self):
        hist = [(0.0, 8), (30.0, 12)]
        # окно вверх 60 с: min(12 сейчас, 8, 12) = 8 — растём только до того, что было стабильно нужно
        assert stabilize(hist, 40.0, 6, 12, 60.0, 0.0) == 8

    def test_never_scales_in_wrong_direction(self):
        # желаемое выше текущего, но в окне вниз были большие рекомендации: вниз не идём
        assert stabilize([(0.0, 20)], 10.0, 8, 9, 0.0, 300.0) == 9
        assert stabilize([], 0.0, 8, 8, 0.0, 300.0) == 8

    def test_empty_history_returns_desired(self):
        assert stabilize([], 0.0, 8, 5, 0.0, 300.0) == 5
        assert stabilize([], 0.0, 8, 12, 0.0, 300.0) == 12


@pytest.mark.unit
class TestLimitStep:
    KW = dict(up_pods=4, down_pods=1, up_period_s=60.0, down_period_s=120.0)

    def test_no_limit_when_none(self):
        kw = dict(up_pods=None, down_pods=None, up_period_s=60.0, down_period_s=60.0)
        assert limit_step(6, 16, [], 0.0, **kw) == 16
        assert limit_step(16, 6, [], 0.0, **kw) == 6

    def test_up_limited_to_pods(self):
        assert limit_step(6, 16, [], 0.0, **self.KW) == 10
        assert limit_step(6, 8, [], 0.0, **self.KW) == 8

    def test_up_budget_is_spent_within_period(self):
        actions = [(0.0, 3)]
        assert limit_step(9, 16, actions, 30.0, **self.KW) == 10
        assert limit_step(9, 16, actions, 59.0, **self.KW) == 10
        # ровно через период бюджет восстановлен
        assert limit_step(9, 16, actions, 60.0, **self.KW) == 13

    def test_up_budget_exhausted_returns_current(self):
        assert limit_step(10, 16, [(5.0, 4)], 10.0, **self.KW) == 10

    def test_down_limited_to_pods(self):
        assert limit_step(10, 6, [], 0.0, **self.KW) == 9

    def test_down_budget_uses_its_own_period_and_sign(self):
        actions = [(0.0, -1), (10.0, 4)]
        assert limit_step(10, 6, actions, 100.0, **self.KW) == 10  # -1 ещё в периоде 120 с
        assert limit_step(10, 6, actions, 120.0, **self.KW) == 9

    def test_equal_returns_same(self):
        assert limit_step(7, 7, [(0.0, 4)], 1.0, **self.KW) == 7


@pytest.mark.unit
class TestSizingHelpers:
    def test_max_target_utilization(self):
        # 6 реплик по 0,4 = 2,4 rps; поток растёт на 0,0032 rps/с, холодный старт 300 с -> +0,96 rps
        assert max_target_utilization(0.0032, 300.0, 6, 0.4) == pytest.approx(0.6)
        assert max_target_utilization(0.0, 300.0, 6, 0.4) == 1.0

    def test_max_target_utilization_floors_at_zero(self):
        assert max_target_utilization(0.05, 840.0, 6, 0.4) == 0.0

    @pytest.mark.parametrize("args", [(-1, 1, 1, 1), (1, -1, 1, 1), (1, 1, 0, 1), (1, 1, 1, 0), (math.inf, 1, 1, 1)])
    def test_max_target_utilization_invalid(self, args):
        with pytest.raises(ValueError):
            max_target_utilization(*args)

    def test_concurrency_target_is_littles_law(self):
        assert concurrency_target(0.6, 0.4, 20.0) == pytest.approx(4.8)
        assert concurrency_target(1.0, 0.4, 20.0) == pytest.approx(8.0)

    @pytest.mark.parametrize("args", [(0.0, 0.4, 20.0), (1.1, 0.4, 20.0), (0.5, 0.0, 20.0), (0.5, 0.4, 0.0)])
    def test_concurrency_target_invalid(self, args):
        with pytest.raises(ValueError):
            concurrency_target(*args)


# ---------------------------------------------------------------------------
# Autoscaler.decide
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestAutoscalerDecide:
    def test_scale_up_is_immediate_by_default(self):
        a = Autoscaler(AutoscalerConfig(6.0, min_replicas=2, max_replicas=20))
        d = a.decide(0.0, 72.0, ready=4)  # 72 / 6 = 12 реплик
        assert (d.current, d.raw_desired, d.target, d.delta, d.reason) == (4, 12, 12, 8, REASON_SCALE_UP)

    def test_max_and_min_clamp_raw(self):
        a = Autoscaler(AutoscalerConfig(6.0, min_replicas=3, max_replicas=10))
        assert a.decide(0.0, 600.0, ready=4).raw_desired == 10
        b = Autoscaler(AutoscalerConfig(6.0, min_replicas=3, max_replicas=10, scale_down_window_s=0.0))
        d = b.decide(0.0, 0.0, ready=8)
        assert d.raw_desired == 3 and d.target == 3 and d.reason == REASON_SCALE_DOWN

    def test_below_min_scales_up_even_without_load(self):
        a = Autoscaler(AutoscalerConfig(6.0, min_replicas=3, max_replicas=10))
        d = a.decide(0.0, 0.0, ready=1)
        assert d.target == 3 and d.reason == REASON_SCALE_UP

    def test_dead_zone_is_steady(self):
        a = Autoscaler(AutoscalerConfig(6.0, min_replicas=1))
        d = a.decide(0.0, 25.0, ready=4)
        assert d.target == 4 and d.reason == REASON_STEADY and d.delta == 0

    def test_no_signal_holds_and_leaves_no_trace(self):
        a = Autoscaler(AutoscalerConfig(6.0, min_replicas=1))
        d = a.decide(0.0, None, ready=5, warming=2)
        assert d.reason == REASON_NO_SIGNAL and d.target == d.current == 7
        assert a.recommendations == () and a.actions == ()

    def test_scale_down_waits_for_stabilization_window(self):
        a = Autoscaler(AutoscalerConfig(6.0, min_replicas=2, max_replicas=20, scale_down_window_s=300.0))
        assert a.decide(0.0, 60.0, ready=10).reason == REASON_STEADY  # цель 10 = текущее
        d = a.decide(60.0, 18.0, ready=10)  # хотим 3, но 10 было рекомендовано минуту назад
        assert d.raw_desired == 3 and d.target == 10 and d.reason == REASON_HELD
        d = a.decide(299.0, 18.0, ready=10)
        assert d.target == 10 and d.reason == REASON_HELD
        d = a.decide(300.0, 18.0, ready=10)  # рекомендация 10 возрастом ровно 300 с вышла из окна
        assert d.target == 3 and d.reason == REASON_SCALE_DOWN

    def test_warming_replicas_count_as_ordered(self):
        cfg = AutoscalerConfig(6.0, min_replicas=1, max_replicas=30)
        a = Autoscaler(cfg)
        d1 = a.decide(0.0, 72.0, ready=4)
        assert d1.delta == 8
        # 15 секунд спустя нагрузка та же, 8 реплик ещё греются: заказывать нечего
        d2 = a.decide(15.0, 72.0, ready=4, warming=8)
        assert d2.current == 12 and d2.delta == 0 and d2.reason == REASON_STEADY

    def test_ignoring_warming_orders_the_same_replicas_again(self):
        cfg = AutoscalerConfig(6.0, min_replicas=1, max_replicas=30, count_warming=False)
        a = Autoscaler(cfg)
        assert a.decide(0.0, 72.0, ready=4).delta == 8
        d2 = a.decide(15.0, 72.0, ready=4, warming=8)
        assert d2.current == 4 and d2.delta == 8  # те же 8 заказаны второй раз

    def test_up_rate_limit_spreads_the_step(self):
        cfg = AutoscalerConfig(6.0, min_replicas=1, max_replicas=30, scale_up_pods=4, scale_up_period_s=60.0)
        a = Autoscaler(cfg)
        d = a.decide(0.0, 120.0, ready=4)  # хотим 20
        assert d.raw_desired == 20 and d.target == 8 and d.reason == REASON_SCALE_UP
        d = a.decide(15.0, 120.0, ready=4, warming=4)
        assert d.target == 8 and d.reason == REASON_HELD  # бюджет минуты исчерпан
        d = a.decide(60.0, 120.0, ready=4, warming=4)
        assert d.target == 12 and d.delta == 4

    def test_down_rate_limit(self):
        cfg = AutoscalerConfig(6.0, min_replicas=1, scale_down_window_s=0.0, scale_down_pods=1, scale_down_period_s=120.0)
        a = Autoscaler(cfg)
        assert a.decide(0.0, 6.0, ready=8).target == 7
        assert a.decide(60.0, 6.0, ready=7).reason == REASON_HELD
        assert a.decide(120.0, 6.0, ready=7).target == 6

    def test_time_must_not_go_backwards(self):
        a = Autoscaler(AutoscalerConfig(6.0))
        a.decide(10.0, 6.0, ready=1)
        with pytest.raises(ValueError):
            a.decide(5.0, 6.0, ready=1)

    def test_negative_counts_rejected(self):
        a = Autoscaler(AutoscalerConfig(6.0))
        with pytest.raises(ValueError):
            a.decide(0.0, 6.0, ready=-1)
        with pytest.raises(ValueError):
            a.decide(0.0, 6.0, ready=1, warming=-1)

    def test_history_is_trimmed(self):
        a = Autoscaler(AutoscalerConfig(6.0, scale_down_window_s=60.0, scale_up_period_s=30.0, scale_down_period_s=30.0))
        for i in range(200):
            a.decide(i * 15.0, 30.0, ready=2 + i % 2)
        assert len(a.recommendations) <= 6
        assert len(a.actions) <= 6

    def test_decide_report_uses_pool_signals(self):
        a = Autoscaler(AutoscalerConfig(6.0, min_replicas=1, max_replicas=30))
        sig = PoolSignals(t_s=42.0, replicas=4, running=48.0, waiting=24.0)
        d = a.decide_report(_report(sig), ready=4, warming=0)
        assert d.t_s == 42.0 and d.raw_desired == 12 and d.target == 12

    def test_decide_report_unknown_state_is_no_signal(self):
        a = Autoscaler(AutoscalerConfig(6.0))
        sig = PoolSignals(t_s=1.0, replicas=4, running=48.0, waiting=24.0)
        d = a.decide_report(_report(sig, state=STATE_UNKNOWN), ready=4)
        assert d.reason == REASON_NO_SIGNAL

    def test_decide_report_kv_metric(self):
        a = Autoscaler(AutoscalerConfig(0.5, min_replicas=1, max_replicas=30))
        sig = PoolSignals(t_s=0.0, replicas=4, kv_mean=0.9)
        d = a.decide_report(_report(sig), ready=4, metric=METRIC_KV)
        assert d.raw_desired == math.ceil(3.6 / 0.5 - 1e-9)


# ---------------------------------------------------------------------------
# Симулятор
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestSimulatorBasics:
    def test_invalid_args(self):
        p = BurstProfile(1.0, 1.0, 0, 0, 0)
        pol = _signal_policy()
        with pytest.raises(ValueError):
            simulate_fleet(p, _fleet(), pol, duration_s=0.0)
        with pytest.raises(ValueError):
            simulate_fleet(p, _fleet(), pol, duration_s=10.0, step_s=0.0)
        with pytest.raises(ValueError):
            simulate_fleet(p, _fleet(), pol, duration_s=math.inf)

    def test_calm_traffic_changes_nothing(self):
        p = BurstProfile(1.8, 1.8, 0, 0, 0)  # 75% ёмкости 2,4 rps
        rep = simulate_fleet(p, _fleet(), _signal_policy(target=8.0), duration_s=600.0)
        assert rep.scale_events == ()
        assert rep.out_of_slo_share == 0.0 and rep.outage_s == 0.0
        assert rep.cold_starts == 0 and rep.replicas_removed == 0 and rep.aborted_streams == 0.0
        assert rep.replica_seconds == pytest.approx(6 * 600.0)
        assert rep.warming_seconds == 0.0
        assert rep.peak_replicas == 6 and rep.final_replicas == 6
        assert rep.arrived == pytest.approx(1.8 * 600.0)
        assert rep.served == pytest.approx(rep.arrived)

    def test_request_conservation_under_overload(self):
        p = BurstProfile(0.7, 6.0, 0, 100.0, 400.0)
        rep = simulate_fleet(p, _fleet(), _signal_policy(), duration_s=900.0)
        assert rep.arrived == pytest.approx(rep.served + rep.rejected + rep.final_backlog)
        assert 0.0 <= rep.out_of_slo_share <= 1.0
        assert rep.name == "signal"

    def test_queue_limit_rejects_and_conserves(self):
        p = BurstProfile(4.0, 4.0, 0, 0, 0)
        rep = simulate_fleet(p, _fleet(queue_limit=50.0), _signal_policy(), duration_s=120.0)
        assert rep.rejected > 0
        assert rep.final_backlog <= 50.0 + 1e-6
        assert rep.arrived == pytest.approx(rep.served + rep.rejected + rep.final_backlog)

    def test_first_decision_at_zero_orders_capacity_with_cold_start(self):
        # 4 rps при ёмкости 2,4: загрузка 100%, в работе 2,4*20 = 48 запросов; 48 / 4,8 = 10 реплик, лимит шага 4
        p = BurstProfile(4.0, 4.0, 0, 0, 0)
        pol = _signal_policy(scale_up_pods=4, scale_up_period_s=60.0)
        rep = simulate_fleet(p, _fleet(), pol, duration_s=100.0)
        first = rep.scale_events[0]
        assert (first.decided_at_s, first.ready_at_s, first.added) == (0.0, 300.0, 4)
        assert rep.cold_starts == sum(e.added for e in rep.scale_events if e.added > 0)

    def test_warming_replicas_are_paid_but_not_serving(self):
        p = BurstProfile(4.0, 4.0, 0, 0, 0)
        rep = simulate_fleet(p, _fleet(), _signal_policy(), duration_s=100.0)  # холодный старт 300 с: никто не успел
        assert rep.warming_seconds > 0
        assert rep.replica_seconds == pytest.approx(6 * 100.0 + rep.warming_seconds)
        assert rep.served == pytest.approx(2.4 * 100.0)  # обслуживают только 6 готовых
        assert rep.peak_replicas > 6

    def test_never_exceeds_quota(self):
        p = BurstProfile(0.7, 20.0, 0, 10.0, 2000.0)
        rep = simulate_fleet(p, _fleet(max_replicas=12), _signal_policy(hi=12), duration_s=1500.0)
        assert rep.peak_replicas <= 12

    def test_never_below_one_ready_replica(self):
        p = BurstProfile(0.1, 0.1, 0, 0, 0)
        pol = _signal_policy(lo=1, hi=16, scale_down_window_s=0.0)
        rep = simulate_fleet(p, _fleet(), pol, duration_s=300.0)
        assert rep.final_replicas >= 1


@pytest.mark.unit
class TestScaleDown:
    @staticmethod
    def _idle(duration=100.0, drain=30.0, **cfg):
        p = BurstProfile(0.7, 0.7, 0, 0, 0)
        pol = _signal_policy(target=4.8, lo=2, hi=16, scale_down_window_s=0.0, **cfg)
        return simulate_fleet(p, _fleet(), pol, service=ServiceModel(20.0, drain), duration_s=duration)

    def test_idle_fleet_shrinks_to_what_load_needs(self):
        rep = self._idle()
        assert [(e.decided_at_s, e.added) for e in rep.scale_events] == [(0.0, -3)]
        assert rep.replicas_removed == 3 and rep.final_replicas == 3
        assert rep.out_of_slo_share == 0.0

    def test_kill_without_drain_aborts_in_flight_streams(self):
        rep = self._idle(drain=0.0)
        # 0,7 rps на 6 репликах: загрузка 0,7/2,4; в работе на реплике (0,7/2,4)*0,4*20 = 2,333; снимаем 3 реплики
        assert rep.aborted_streams == pytest.approx(3 * (0.7 / 2.4) * 0.4 * 20.0)
        assert rep.replica_seconds == pytest.approx(3 * 100.0 + 0.0 + 3 * 0.0)  # убитые реплики не оплачиваются

    def test_full_drain_aborts_nothing_but_pays_while_draining(self):
        rep = self._idle(drain=30.0)
        assert rep.aborted_streams == 0.0
        # реплики дорабатывают min(drain, stream_s) = 20 секунд и всё это время оплачиваются
        assert rep.replica_seconds == pytest.approx(3 * 100.0 + 3 * 20.0)

    def test_short_drain_aborts_the_tail(self):
        rep = self._idle(drain=10.0)
        full = 3 * (0.7 / 2.4) * 0.4 * 20.0
        assert rep.aborted_streams == pytest.approx(full * 0.5)  # 1 - 10/20
        assert rep.replica_seconds == pytest.approx(3 * 100.0 + 3 * 10.0)

    def test_scale_down_cancels_warming_before_ready(self):
        # всплеск заказывает 4 реплики; нагрузка падает раньше, чем они прогрелись: отменяем именно их
        p = BurstProfile(0.7, 4.0, 0, 0, 20.0)  # плато 20 с, дальше 0,7
        pol = _signal_policy(lo=6, hi=16, scale_down_window_s=0.0, scale_up_pods=4)
        rep = simulate_fleet(p, _fleet(), pol, service=ServiceModel(20.0, 30.0), duration_s=200.0)
        assert rep.cold_starts == 4
        downs = [e for e in rep.scale_events if e.added < 0]
        assert [(e.decided_at_s, e.added) for e in downs] == [(45.0, -4)]
        assert rep.aborted_streams == 0.0 and rep.final_replicas == 6
        # отменённые реплики платили только до отмены (шаги 0..44), готовые не трогали
        assert rep.warming_seconds == pytest.approx(4 * 45.0)
        assert rep.replica_seconds == pytest.approx(6 * 200.0 + 4 * 45.0)

    def test_reversals_count_direction_changes(self):
        rep = simulate_fleet(bursty_profile(), scenario_fleet(), standard_policies(scenario_fleet())[0], duration_s=3000.0)
        signs = [1 if e.added > 0 else -1 for e in rep.scale_events]
        expected = sum(1 for a, b in zip(signs, signs[1:]) if a != b)
        assert rep.reversals == expected and expected >= 3


@pytest.mark.unit
class TestPolicies:
    def test_standard_policies_shape(self):
        pols = standard_policies(scenario_fleet())
        assert [p.name for p in pols] == ["cpu", "gpu_util", "signal"]
        assert [p.metric for p in pols] == [METRIC_CPU, METRIC_GPU_UTIL, METRIC_CONCURRENCY]
        assert all(p.config.min_replicas == 6 and p.config.max_replicas == 16 for p in pols)

    def test_compare_policies_keeps_order_and_rejects_duplicates(self):
        fleet = scenario_fleet()
        res = compare_policies(ramp_profile(), fleet, standard_policies(fleet), duration_s=600.0)
        assert list(res) == ["cpu", "gpu_util", "signal"]
        pols = standard_policies(fleet)
        with pytest.raises(ValueError):
            compare_policies(ramp_profile(), fleet, [pols[0], pols[0]], duration_s=60.0)

    def test_invalid_policy_args(self):
        cfg = AutoscalerConfig(1.0)
        with pytest.raises(ValueError):
            ScalingPolicy(" ", METRIC_CPU, cfg)
        with pytest.raises(ValueError):
            ScalingPolicy("x", "bogus", cfg)
        with pytest.raises(ValueError):
            ScalingPolicy("x", METRIC_KV, cfg)
        with pytest.raises(ValueError):
            ScalingPolicy("x", METRIC_CPU, cfg, interval_s=0.0)
        with pytest.raises(ValueError):
            ServiceModel(stream_s=0.0)


@pytest.fixture(scope="module")
def ramp_results():
    fleet = scenario_fleet()
    return compare_policies(
        ramp_profile(), fleet, standard_policies(fleet),
        service=ServiceModel(20.0, 0.0), duration_s=7200.0,
    )


@pytest.fixture(scope="module")
def bursty_results():
    fleet = scenario_fleet()
    return compare_policies(
        bursty_profile(), fleet, standard_policies(fleet),
        service=ServiceModel(20.0, 0.0), duration_s=7500.0,
    )


@pytest.mark.unit
class TestScenarios:
    def test_gpu_utilization_cannot_see_the_size_of_the_surge(self, ramp_results):
        gpu, sig = ramp_results["gpu_util"], ramp_results["signal"]
        assert gpu.out_of_slo_share > 0.3
        assert sig.out_of_slo_share < 0.05
        assert (gpu.outage_s or 0) > 1000.0

    def test_signal_follows_the_ramp(self, ramp_results):
        sig = ramp_results["signal"]
        assert sig.outage_s == 0.0
        assert sig.peak_replicas >= 9  # пик 3,6 rps / 0,4 = 9 реплик

    def test_windows_cut_flapping_on_bursty_traffic(self, bursty_results):
        cpu, gpu, sig = bursty_results["cpu"], bursty_results["gpu_util"], bursty_results["signal"]
        assert sig.out_of_slo_share < 0.5 * min(cpu.out_of_slo_share, gpu.out_of_slo_share)
        assert sig.cold_starts < 0.6 * cpu.cold_starts
        assert sig.aborted_streams < cpu.aborted_streams + 1e-9 or sig.replicas_removed < cpu.replicas_removed
        # устойчивость стоит денег: запас держится дольше
        assert sig.gpu_hours() > gpu.gpu_hours()

    def test_no_window_policy_flaps(self):
        fleet = scenario_fleet()
        base = standard_policies(fleet)[2]
        naive = ScalingPolicy(
            "naive", METRIC_CONCURRENCY,
            dataclasses.replace(base.config, scale_down_window_s=0.0, scale_down_pods=None, scale_up_pods=None),
        )
        both = compare_policies(bursty_profile(), fleet, [base, naive], duration_s=7500.0)
        assert both["naive"].cold_starts > 1.5 * both["signal"].cold_starts
        assert both["naive"].out_of_slo_share > 2 * both["signal"].out_of_slo_share

    def test_drain_removes_aborted_streams(self):
        fleet = scenario_fleet()
        pol = standard_policies(fleet)[2]
        kill = simulate_fleet(ramp_profile(), fleet, pol, service=ServiceModel(20.0, 0.0), duration_s=7200.0)
        drain = simulate_fleet(ramp_profile(), fleet, pol, service=ServiceModel(20.0, 30.0), duration_s=7200.0)
        assert kill.aborted_streams > 5.0
        assert drain.aborted_streams == 0.0
        assert drain.gpu_hours() > kill.gpu_hours()  # drain не бесплатен
        assert drain.out_of_slo_share == pytest.approx(kill.out_of_slo_share, abs=0.02)

    def test_cpu_proxy_breaks_when_cpu_at_saturation_drifts(self):
        fleet = scenario_fleet()
        cpu = standard_policies(fleet)[0]
        drifted = dataclasses.replace(cpu, cpu_at_saturation=0.2)
        res = compare_policies(ramp_profile(), fleet, [cpu, dataclasses.replace(drifted, name="cpu_drift")], duration_s=7200.0)
        assert res["cpu"].out_of_slo_share < 0.05
        assert res["cpu_drift"].out_of_slo_share > 0.2
        # сигнал пула от cpu_at_saturation не зависит
        sig = standard_policies(fleet)[2]
        a = simulate_fleet(ramp_profile(), fleet, sig, duration_s=7200.0)
        b = simulate_fleet(ramp_profile(), fleet, dataclasses.replace(sig, cpu_at_saturation=0.2), duration_s=7200.0)
        assert a.out_of_slo_share == b.out_of_slo_share

    def test_simulation_is_deterministic(self):
        fleet = scenario_fleet()
        pol = standard_policies(fleet)[2]
        a = simulate_fleet(bursty_profile(), fleet, pol, duration_s=3000.0)
        b = simulate_fleet(bursty_profile(), fleet, pol, duration_s=3000.0)
        assert a == b

    def test_cold_start_dominates_monday(self):
        # холодный старт 14 минут: ни одна политика не спасает; нужен прогноз и warm pool (урок 6.2)
        profile = monday_profile()
        if profile.rate_at(0.0) is None:
            pytest.skip("сначала выполните задание урока 1.1: TrafficProfile.rate_at")
        fleet = monday_fleet()
        res = compare_policies(profile, fleet, standard_policies(fleet), duration_s=7200.0)
        for rep in res.values():
            assert rep.out_of_slo_share > 0.5
            assert (rep.outage_s or 0) > fleet.cold_start_s
        # пик 5,6 rps = 14 реплик: все политики дошли до потолка в 16
        assert all(r.peak_replicas >= 14 for r in res.values())

    def test_accepts_surge_model_profile(self):
        profile = TrafficProfile(0.7, 3.6, 300.0, 900.0, 1200.0)
        if profile.rate_at(0.0) is None:
            pytest.skip("сначала выполните задание урока 1.1: TrafficProfile.rate_at")
        fleet = scenario_fleet()
        rep = simulate_fleet(profile, fleet, standard_policies(fleet)[2], duration_s=3000.0)
        assert rep.arrived > 0 and rep.outage_s == 0.0
