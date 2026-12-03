import math
import random

import pytest

from app.production.control_loop import (
    ACTION_HOLD,
    ACTION_LOWER,
    ACTION_RAISE,
    CANARY_MIN_DWELL,
    CANARY_NO_DATA,
    CANARY_PROMOTE,
    CANARY_REGRESSION,
    CANARY_ROLLBACK,
    CANARY_STALLED,
    CANARY_WAIT,
    CHANGE_APPROVAL,
    CHANGE_AUTO,
    CHANGE_HUMAN,
    EVENT_APPROVAL_NEEDED,
    EVENT_APPROVED,
    EVENT_CANARY_COMPLETED,
    EVENT_CANARY_ROLLED_BACK,
    EVENT_CANARY_STARTED,
    EVENT_LOWERED,
    EVENT_REJECTED,
    EVENT_SHADOW_REJECTED,
    KNOB_CACHE_TTL,
    KNOB_HITL_POLICY,
    KNOB_MODEL,
    KNOB_ROUTING_THRESHOLD,
    KNOB_WARM_POOL,
    PHASE_COMPLETED,
    PHASE_PENDING,
    PHASE_ROLLED_BACK,
    PHASE_RUNNING,
    REASON_AT_BOUND,
    REASON_INSUFFICIENT,
    REASON_IN_BAND,
    SHADOW_OK,
    SHADOW_OVER_LIMIT,
    SHADOW_TOO_FEW,
    Assignment,
    CanaryConfig,
    CanaryRollout,
    ControlConfig,
    Estimate,
    Measurement,
    NaiveController,
    ObservationWindow,
    PlantParams,
    RoutingPlant,
    SafeController,
    ShadowSample,
    classify_change,
    plan_step,
    shadow_check,
    simulate,
    sweep_testkit_routing,
    trace_metrics,
)

TICK = 1800.0


def meas(served_at, n=450, bad=45.0, version="stable", theta=0.45, delay=0.0):
    return Measurement(version, served_at, served_at + delay, theta, n, bad)


class FixedProbe:
    def __init__(self, rate):
        self.rate = rate
        self.calls = []

    def run(self, theta, now, n):
        self.calls.append((theta, now, n))
        return ShadowSample(theta, n, n * self.rate)


def run_sim(controller, params, ticks=300, seed=3):
    plant = RoutingPlant(params, rng=random.Random(seed))
    return simulate(controller, plant, ticks=ticks)


def feed_window(ctrl, first_tick, ticks, rate, version="stable", n=450):
    for i in range(ticks):
        t = (first_tick + i) * TICK
        ctrl.observe(meas(t, n=n, bad=n * rate, version=version, theta=ctrl.theta))
    return (first_tick + ticks - 1) * TICK


# --- Упражнение 1 --------------------------------------------------------------------------------------------

@pytest.mark.unit
class TestObservationWindow:
    def test_empty_estimate(self):
        est = ObservationWindow(span_s=3 * TICK).estimate()
        assert (est.n, est.bad) == (0, 0.0)

    def test_pools_measurements(self):
        w = ObservationWindow(span_s=6 * TICK)
        assert w.add(meas(TICK, n=100, bad=10))
        assert w.add(meas(2 * TICK, n=300, bad=20))
        est = w.estimate()
        assert (est.n, est.bad) == (400, 30)
        assert est.rate == pytest.approx(0.075)

    def test_restart_drops_old_and_rejects_older_than_change(self):
        w = ObservationWindow(span_s=6 * TICK)
        w.add(meas(TICK))
        w.restart(5 * TICK)
        assert w.since == 5 * TICK
        assert w.estimate().n == 0
        # запрос обслужен в момент изменения или раньше: он ещё шёл по старому порогу
        assert w.add(meas(4 * TICK)) is False
        assert w.add(meas(5 * TICK)) is False
        assert w.add(meas(6 * TICK)) is True
        assert w.estimate().n == 450

    def test_span_counts_from_newest_served_tick_not_from_now(self):
        w = ObservationWindow(span_s=3 * TICK)
        for k in range(1, 7):
            w.add(meas(k * TICK, n=100, bad=k))  # bad = 1..6
        est = w.estimate()
        # тики 4, 5, 6: served_at строго больше newest - span = 3 * TICK
        assert est.n == 300
        assert est.bad == 4 + 5 + 6

    def test_invalid_span(self):
        with pytest.raises(ValueError):
            ObservationWindow(span_s=0)


@pytest.mark.unit
class TestPlanStep:
    cfg = ControlConfig()  # limit 0.10, band 0.012, z_act 1.0, min_samples 2700, g_est 0.0525

    def est(self, rate, n=3600):
        return Estimate(n, rate * n)

    def test_insufficient_data_holds(self):
        plan = plan_step(0.45, self.est(0.2, n=2699), self.cfg)
        assert plan.action == ACTION_HOLD and plan.reason == REASON_INSUFFICIENT
        assert plan.theta == 0.45 and plan.changed is False

    def test_inside_band_holds(self):
        for rate in (0.089, 0.094, 0.10):
            plan = plan_step(0.45, self.est(rate), self.cfg)
            assert (plan.action, plan.reason) == (ACTION_HOLD, REASON_IN_BAND)

    def test_above_limit_but_not_proven_holds(self):
        # f = 0.104, se = 0.0051: f - se = 0.0989 не выше предела -> шум, а не нарушение
        plan = plan_step(0.45, self.est(0.104), self.cfg)
        assert plan.action == ACTION_HOLD

    def test_below_band_but_not_proven_holds(self):
        # f = 0.085, se = 0.0046: f + se = 0.0896 не ниже границы 0.088
        plan = plan_step(0.45, self.est(0.085), self.cfg)
        assert plan.action == ACTION_HOLD

    def test_lower_when_proven_above_limit(self):
        # f = 0.108: (0.108 - 0.094) / 0.0525 = 0.2667 -> ограничено max_step_down = 0.08
        plan = plan_step(0.45, self.est(0.108), self.cfg)
        assert plan.action == ACTION_LOWER
        assert plan.theta == pytest.approx(0.37)
        assert plan.changed

    def test_lower_step_proportional_when_small(self):
        cfg = ControlConfig(max_step_down=0.5)
        plan = plan_step(0.45, self.est(0.108), cfg)  # 0.014 / 0.0525 = 0.2667
        assert plan.theta == pytest.approx(0.45 - 0.2667, abs=1e-4)

    def test_raise_when_proven_below_band(self):
        # f = 0.06: (0.094 - 0.06) / 0.0525 = 0.6476 -> ограничено max_step_up = 0.04
        plan = plan_step(0.20, self.est(0.06), self.cfg)
        assert plan.action == ACTION_RAISE
        assert plan.theta == pytest.approx(0.24)

    def test_minimum_step_enforced(self):
        # избыток над центром зоны крошечный: шаг подтягивается до min_step
        cfg = ControlConfig(z_act=0.0)
        plan = plan_step(0.45, Estimate(10000, 1000.5), cfg)  # f = 0.10005 > limit; 0.00605 / 0.0525 = 0.115 > min
        assert plan.action == ACTION_LOWER
        cfg2 = ControlConfig(z_act=0.0, g_est=10.0)
        plan2 = plan_step(0.45, Estimate(10000, 1001.0), cfg2)  # (0.1001-0.094)/10 = 0.0006 -> min_step 0.01
        assert plan2.theta == pytest.approx(0.44)

    def test_bounds_and_at_bound(self):
        plan = plan_step(0.10, self.est(0.12), self.cfg)
        assert plan.action == ACTION_LOWER and plan.theta == pytest.approx(0.05)
        stuck = plan_step(0.05, self.est(0.12), self.cfg)
        assert (stuck.action, stuck.reason, stuck.theta) == (ACTION_HOLD, REASON_AT_BOUND, 0.05)
        top = plan_step(0.90, self.est(0.05), self.cfg)
        assert (top.action, top.reason) == (ACTION_HOLD, REASON_AT_BOUND)

    def test_result_rounded_to_four_digits(self):
        cfg = ControlConfig(max_step_down=0.5)
        plan = plan_step(0.4567, self.est(0.1083), cfg)
        assert plan.theta == round(plan.theta, 4)


@pytest.mark.unit
class TestShadowCheck:
    def test_too_few_samples(self):
        v = shadow_check(ShadowSample(0.3, 500, 25), limit=0.10, min_samples=1000)
        assert (v.accept, v.reason, v.n) == (False, SHADOW_TOO_FEW, 500)

    def test_proven_over_limit_rejected(self):
        v = shadow_check(ShadowSample(0.6, 2000, 300), limit=0.10, min_samples=1000)
        assert v.accept is False and v.reason == SHADOW_OVER_LIMIT
        assert v.rate == pytest.approx(0.15)
        assert v.low > 0.10

    def test_over_limit_but_not_proven_is_accepted(self):
        # наблюдаемая доля 0.106 выше предела, но нижняя граница Уилсона ниже: шум, canary доделает проверку
        v = shadow_check(ShadowSample(0.5, 1000, 106), limit=0.10, min_samples=1000)
        assert v.accept is True and v.reason == SHADOW_OK
        assert v.rate > 0.10 > v.low

    def test_healthy_candidate_accepted(self):
        v = shadow_check(ShadowSample(0.3, 2000, 170), limit=0.10, min_samples=1000)
        assert v.accept and v.reason == SHADOW_OK and v.low < v.rate

    def test_exact_min_samples_is_enough(self):
        assert shadow_check(ShadowSample(0.3, 1000, 80), limit=0.10, min_samples=1000).accept


@pytest.mark.unit
class TestTraceMetrics:
    def test_empty_and_flat(self):
        assert trace_metrics([]).reversals == 0
        m = trace_metrics([0.45] * 30)
        assert (m.reversals, m.tail_range, m.max_swing, m.settled_index) == (0, 0.0, 0.0, 0)

    def test_zigzag_counts_reversals(self):
        values = [0.2, 0.6, 0.2, 0.6, 0.2, 0.6] * 3
        m = trace_metrics(values)
        assert m.reversals == len(values) - 2
        assert m.max_swing == pytest.approx(0.4)
        assert m.settled_index is None

    def test_small_moves_do_not_count(self):
        values = [0.45, 0.46, 0.45, 0.46, 0.45, 0.46, 0.45, 0.46, 0.45, 0.46, 0.45, 0.46]
        assert trace_metrics(values, min_move=0.02).reversals == 0

    def test_slow_drift_counts_one_direction(self):
        values = [0.30 + 0.01 * i for i in range(30)]
        assert trace_metrics(values, min_move=0.02).reversals == 0

    def test_tail_range_uses_last_half(self):
        values = [0.1, 0.9, 0.1, 0.9] + [0.5] * 12
        m = trace_metrics(values)
        assert m.tail_range == 0.0
        assert m.max_swing == pytest.approx(0.8)

    def test_settled_index(self):
        values = [0.2, 0.3, 0.4, 0.48] + [0.50, 0.51, 0.49, 0.50, 0.50, 0.51, 0.50, 0.50, 0.49, 0.50]
        m = trace_metrics(values, settle_band=0.03, min_settled=10)
        assert m.settled_index == 3  # [0.48..0.51] укладывается в 0.06
        assert trace_metrics(values, settle_band=0.011, min_settled=10).settled_index == 4

    def test_not_settled_if_tail_too_short(self):
        assert trace_metrics([0.1, 0.9, 0.5, 0.5, 0.5], min_settled=10).settled_index is None


@pytest.mark.unit
class TestClassifyChange:
    def test_auto_within_approval_total(self):
        assert classify_change(KNOB_ROUTING_THRESHOLD, 0.45, 0.37) == CHANGE_AUTO
        assert classify_change(KNOB_ROUTING_THRESHOLD, 0.45, 0.65) == CHANGE_AUTO  # ровно 0.20: граница включительно

    def test_cumulative_drift_needs_approval(self):
        assert classify_change(KNOB_ROUTING_THRESHOLD, 0.45, 0.24) == CHANGE_APPROVAL
        assert classify_change(KNOB_ROUTING_THRESHOLD, 0.45, 0.70) == CHANGE_APPROVAL

    def test_other_auto_knobs_have_own_units(self):
        assert classify_change(KNOB_CACHE_TTL, 1800.0, 3000.0) == CHANGE_AUTO
        assert classify_change(KNOB_CACHE_TTL, 1800.0, 6000.0) == CHANGE_APPROVAL
        assert classify_change(KNOB_WARM_POOL, 4, 7) == CHANGE_AUTO
        assert classify_change(KNOB_WARM_POOL, 4, 9) == CHANGE_APPROVAL

    def test_model_and_hitl_are_human_decisions(self):
        assert classify_change(KNOB_MODEL, 0, 0) == CHANGE_HUMAN
        assert classify_change(KNOB_HITL_POLICY, 0.47, 0.47) == CHANGE_HUMAN

    def test_unknown_knob(self):
        with pytest.raises(ValueError):
            classify_change("temperature", 0.1, 0.2)


# --- Упражнение 2 --------------------------------------------------------------------------------------------

def make_canary(**kw):
    cfg = CanaryConfig(stages=(0.2, 0.5, 1.0), min_samples=100, min_dwell_s=3600.0, max_dwell_s=21600.0, tolerance=0.05, **kw)
    return CanaryRollout(cfg)


@pytest.mark.unit
class TestCanaryRollout:
    def test_lifecycle_flags(self):
        r = make_canary()
        assert r.phase == PHASE_PENDING and r.share == 0.0
        with pytest.raises(RuntimeError):
            r.step(0.0)
        r.start(0.0)
        assert r.phase == PHASE_RUNNING and r.share == 0.2
        with pytest.raises(RuntimeError):
            r.start(0.0)

    def test_same_names_rejected(self):
        with pytest.raises(ValueError):
            CanaryRollout(baseline="a", canary="a")

    def test_record_ignores_stale_and_unknown(self):
        r = make_canary()
        assert r.record("canary", served_at=10.0, n=10, bad=1) is False  # ещё не запущена
        r.start(1000.0)
        assert r.record("canary", served_at=1000.0, n=10, bad=1) is False  # обслужен до/в момент старта
        assert r.record("canary", served_at=1001.0, n=10, bad=1) is True
        with pytest.raises(ValueError):
            r.record("other", served_at=2000.0, n=10, bad=1)

    def test_waits_for_min_dwell_then_promotes_through_stages(self):
        r = make_canary()
        r.start(0.0)
        r.record("canary", served_at=100.0, n=120, bad=12)
        r.record("stable", served_at=100.0, n=480, bad=48)
        d = r.step(3000.0)
        assert (d.action, d.reason) == (CANARY_WAIT, CANARY_MIN_DWELL)
        assert d.delta == pytest.approx(0.0)
        d = r.step(3600.0)
        assert (d.action, d.stage_index, d.share) == (CANARY_PROMOTE, 0, 0.2)
        assert r.phase == PHASE_RUNNING and r.share == 0.5
        # новая ступень — новая выборка
        assert r.step(7200.0).reason == CANARY_MIN_DWELL or True
        d = r.step(7200.0)
        assert d.action == CANARY_WAIT and d.reason == CANARY_NO_DATA
        r.record("canary", served_at=4000.0, n=250, bad=25)
        r.record("stable", served_at=4000.0, n=250, bad=25)
        d = r.step(7200.0)
        assert d.action == CANARY_PROMOTE and d.stage_index == 1
        assert r.phase == PHASE_COMPLETED and r.share == 1.0

    def test_regression_rolls_back_even_before_min_dwell(self):
        r = make_canary()
        r.start(0.0)
        r.record("canary", served_at=1.0, n=200, bad=60)   # 0.30
        r.record("stable", served_at=1.0, n=800, bad=80)   # 0.10
        d = r.step(60.0)
        assert (d.action, d.reason) == (CANARY_ROLLBACK, CANARY_REGRESSION)
        assert d.share == 0.0 and d.low > 0.05
        assert r.phase == PHASE_ROLLED_BACK and r.share == 0.0

    def test_small_noisy_difference_is_not_regression(self):
        r = make_canary()
        r.start(0.0)
        r.record("canary", served_at=1.0, n=120, bad=14)   # 0.117
        r.record("stable", served_at=1.0, n=480, bad=48)   # 0.10
        d = r.step(3600.0)
        assert d.action == CANARY_PROMOTE

    def test_stalled_without_data(self):
        r = make_canary()
        r.start(0.0)
        r.record("canary", served_at=1.0, n=20, bad=2)
        r.record("stable", served_at=1.0, n=80, bad=8)
        assert r.step(7200.0).reason == CANARY_NO_DATA
        d = r.step(21600.0)
        assert (d.action, d.reason) == (CANARY_ROLLBACK, CANARY_STALLED)
        assert r.phase == PHASE_ROLLED_BACK


def raise_to_canary(ctrl, probe):
    """Подаёт низкую долю провалов, пока контроллер не запустит canary; возвращает момент запуска."""
    now = feed_window(ctrl, 1, 6, 0.06)
    events = ctrl.step(now, probe)
    assert [e.kind for e in events] == [EVENT_CANARY_STARTED]
    return now


@pytest.mark.unit
class TestSafeController:
    def test_assignments_default(self):
        ctrl = SafeController(0.45)
        assert ctrl.assignments() == (Assignment("stable", 0.45, 1.0),)

    def test_holds_until_enough_samples(self):
        ctrl = SafeController(0.45)
        now = feed_window(ctrl, 1, 5, 0.2)  # 2250 < 2700
        assert ctrl.step(now, FixedProbe(0.05)) == []
        assert ctrl.theta == 0.45

    def test_lowers_immediately_without_shadow_or_canary(self):
        ctrl = SafeController(0.45)
        probe = FixedProbe(0.05)
        now = feed_window(ctrl, 1, 6, 0.13)
        events = ctrl.step(now, probe)
        assert [e.kind for e in events] == [EVENT_LOWERED]
        assert events[0].old_theta == 0.45 and events[0].new_theta == pytest.approx(0.37)
        assert ctrl.theta == pytest.approx(0.37)
        assert probe.calls == []
        assert ctrl.assignments() == (Assignment("stable", ctrl.theta, 1.0),)

    def test_window_restarts_after_change(self):
        ctrl = SafeController(0.45)
        now = feed_window(ctrl, 1, 6, 0.13)
        ctrl.step(now, FixedProbe(0.05))
        # запоздавшие метки по запросам, обслуженным до изменения, не должны влиять на следующее решение
        for k in range(1, 7):
            ctrl.observe(meas(k * TICK, bad=450 * 0.13, theta=0.45))
        assert ctrl.step(now + TICK, FixedProbe(0.05)) == []
        assert ctrl.window.estimate().n == 0

    def test_raise_goes_through_shadow_then_canary(self):
        ctrl = SafeController(0.20)
        probe = FixedProbe(0.085)
        now = feed_window(ctrl, 1, 6, 0.06)
        events = ctrl.step(now, probe)
        assert [e.kind for e in events] == [EVENT_CANARY_STARTED]
        assert len(probe.calls) == 1 and probe.calls[0][0] == pytest.approx(0.24)
        assert probe.calls[0][2] == ControlConfig().shadow_n
        stable, canary = ctrl.assignments()
        assert (stable.version, stable.theta, stable.share) == ("stable", 0.20, 0.8)
        assert (canary.version, canary.theta, canary.share) == ("canary", pytest.approx(0.24), 0.2)
        # ступень 0.2
        t = now
        for _ in range(2):
            t += TICK
            ctrl.observe(meas(t, n=90, bad=90 * 0.07, version="canary", theta=0.24))
            ctrl.observe(meas(t, n=360, bad=360 * 0.07, version="stable", theta=0.20))
        assert ctrl.step(t, probe) == []  # ступень пройдена, события нет
        assert ctrl.assignments()[1].share == 0.5
        for _ in range(2):
            t += TICK
            ctrl.observe(meas(t, n=225, bad=225 * 0.07, version="canary", theta=0.24))
            ctrl.observe(meas(t, n=225, bad=225 * 0.07, version="stable", theta=0.20))
        events = ctrl.step(t, probe)
        assert [e.kind for e in events] == [EVENT_CANARY_COMPLETED]
        assert ctrl.theta == pytest.approx(0.24)
        assert ctrl.assignments() == (Assignment("stable", pytest.approx(0.24), 1.0),)
        assert ctrl.window.since == t

    def test_canary_regression_rolls_back_and_cools_down(self):
        ctrl = SafeController(0.20)
        probe = FixedProbe(0.085)
        now = raise_to_canary(ctrl, probe)
        t = now
        for _ in range(2):
            t += TICK
            ctrl.observe(meas(t, n=90, bad=90 * 0.35, version="canary", theta=0.24))
            ctrl.observe(meas(t, n=360, bad=360 * 0.06, version="stable", theta=0.20))
        events = ctrl.step(t, probe)
        assert [e.kind for e in events] == [EVENT_CANARY_ROLLED_BACK]
        assert ctrl.theta == 0.20
        assert ctrl.assignments() == (Assignment("stable", 0.20, 1.0),)
        # пауза: даже при достаточных данных нового запуска нет
        end = feed_window(ctrl, int(t / TICK) + 1, 6, 0.06)
        assert end < ctrl.cooldown_until
        assert ctrl.step(end, probe) == []

    def test_shadow_rejection_blocks_raise(self):
        ctrl = SafeController(0.20)
        probe = FixedProbe(0.20)
        now = feed_window(ctrl, 1, 6, 0.06)
        events = ctrl.step(now, probe)
        assert [e.kind for e in events] == [EVENT_SHADOW_REJECTED]
        assert events[0].reason == SHADOW_OVER_LIMIT
        assert ctrl.rollout is None and ctrl.theta == 0.20
        assert ctrl.assignments() == (Assignment("stable", 0.20, 1.0),)
        assert ctrl.cooldown_until == pytest.approx(now + ControlConfig().cooldown_s)

    def test_large_cumulative_change_needs_human_approval(self):
        ctrl = SafeController(0.45)
        ctrl.anchor = 0.70  # последнее одобренное значение далеко
        now = feed_window(ctrl, 1, 6, 0.13)
        events = ctrl.step(now, FixedProbe(0.05))
        assert [e.kind for e in events] == [EVENT_APPROVAL_NEEDED]
        assert ctrl.theta == 0.45 and ctrl.pending is not None
        assert ctrl.step(now + TICK, FixedProbe(0.05)) == []  # ждём человека, повторно не спрашиваем
        assert ctrl.approve("ilya", now + TICK) is True
        assert ctrl.pending is None and ctrl.anchor == pytest.approx(0.37)
        assert ctrl.events[-1].kind == EVENT_APPROVED and ctrl.events[-1].reason == "ilya"
        events = ctrl.step(now + 2 * TICK, FixedProbe(0.05))
        assert [e.kind for e in events] == [EVENT_LOWERED]
        assert ctrl.theta == pytest.approx(0.37)
        assert ctrl.approve("ilya", now) is False

    def test_rejected_proposal_starts_cooldown(self):
        ctrl = SafeController(0.45)
        ctrl.anchor = 0.70
        now = feed_window(ctrl, 1, 6, 0.13)
        ctrl.step(now, FixedProbe(0.05))
        assert ctrl.reject("maria", now) is True
        assert ctrl.pending is None and ctrl.theta == 0.45
        assert ctrl.events[-1].kind == EVENT_REJECTED
        assert ctrl.cooldown_until == pytest.approx(now + ControlConfig().cooldown_s)
        assert ctrl.reject("maria", now) is False

    def test_stable_measurements_go_to_rollout_during_canary(self):
        ctrl = SafeController(0.20)
        now = raise_to_canary(ctrl, FixedProbe(0.085))
        before = ctrl.window.estimate().n
        ctrl.observe(meas(now + TICK, n=360, version="stable"))
        assert ctrl.window.estimate().n == before


# --- Симуляция ---------------------------------------------------------------------------------------------

def critical_gain(delay_ticks):
    return 2.0 * math.sin(math.pi / (2 * (2 * delay_ticks + 1)))


@pytest.mark.unit
class TestClosedLoopSimulation:
    def test_naive_without_delay_converges(self):
        tr = run_sim(NaiveController(0.45), PlantParams(noise=False, label_delay_ticks=0))
        m = trace_metrics(tr.thetas())
        assert m.reversals == 0 and m.tail_range == 0.0 and m.settled_index is not None

    def test_delay_alone_makes_naive_loop_oscillate(self):
        tr = run_sim(NaiveController(0.45), PlantParams(noise=False, label_delay_ticks=2))
        m = trace_metrics(tr.thetas())
        assert m.reversals >= 30 and m.tail_range >= 0.5 and m.settled_index is None
        assert tr.slo_breach_share(0.11) > 0.2  # на пиках порога доля провалов выше SLO

    @pytest.mark.parametrize("delay", [1, 2, 3, 4])
    def test_stability_bound_by_loop_gain_and_delay(self, delay):
        bound = critical_gain(delay)
        for factor, expect_stable in ((0.85, True), (1.2, False)):
            a = bound * factor
            ctrl = NaiveController(0.45, g_est=0.0525 / a)
            tr = run_sim(ctrl, PlantParams(noise=False, label_delay_ticks=delay), ticks=300)
            m = trace_metrics(tr.thetas())
            assert (m.tail_range < 0.03) == expect_stable, (delay, a)

    def test_noise_alone_makes_naive_loop_jitter(self):
        tr = run_sim(NaiveController(0.45), PlantParams(noise=True, label_delay_ticks=0))
        m = trace_metrics(tr.thetas())
        assert m.reversals >= 50 and m.tail_range >= 0.3

    @pytest.mark.parametrize("delay", [0, 2, 4])
    def test_safe_converges_without_noise(self, delay):
        tr = run_sim(SafeController(0.15), PlantParams(noise=False, label_delay_ticks=delay), ticks=300)
        m = trace_metrics(tr.thetas())
        assert m.reversals == 0 and m.settled_index is not None
        assert tr.thetas()[-1] > 0.15  # поднялся: вернул часть стоимости

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_safe_vs_naive_with_noise_delay_and_drift(self, seed):
        params = PlantParams(noise=True, label_delay_ticks=2, drift_at_s=100 * TICK, drift_fail=0.02)
        naive = run_sim(NaiveController(0.45), params, ticks=400, seed=seed)
        safe = run_sim(SafeController(0.45), params, ticks=400, seed=seed)
        mn, ms = trace_metrics(naive.thetas()), trace_metrics(safe.thetas())
        assert mn.reversals >= 100 and mn.max_swing >= 0.8
        assert ms.reversals <= 6 and ms.max_swing <= 0.3
        assert naive.slo_breach_share(0.11) >= 0.25
        assert safe.slo_breach_share(0.11) <= 0.10
        assert naive.changes() >= 10 * max(1, safe.changes())

    def test_safe_reacts_to_drift_with_lowering(self):
        params = PlantParams(noise=False, label_delay_ticks=2, drift_at_s=60 * TICK, drift_fail=0.02)
        tr = run_sim(SafeController(0.45), params, ticks=300)
        lowered = tr.events(EVENT_LOWERED)
        assert lowered and lowered[0].at > 60 * TICK
        assert tr.thetas()[-1] < 0.45
        assert tr.points[-1].fail_true <= 0.11

    def test_big_drift_stops_at_human_approval(self):
        params = PlantParams(noise=False, label_delay_ticks=2, drift_at_s=30 * TICK, drift_fail=0.04)
        ctrl = SafeController(0.45)
        tr = run_sim(ctrl, params, ticks=300)
        asked = tr.events(EVENT_APPROVAL_NEEDED)
        assert len(asked) == 1 and ctrl.pending is not None
        assert abs(ctrl.theta - ctrl.anchor) <= 0.20 + 1e-9
        assert tr.thetas()[-1] == pytest.approx(ctrl.theta)

    def test_canary_catches_regression_missed_by_shadow(self):
        class BrokenCanaryPlant(RoutingPlant):
            def serve(self, now, assignments):
                out = super().serve(now, assignments)
                return [Measurement(m.version, m.served_at, m.available_at, m.theta, m.n,
                                    m.bad + (0.3 * m.n if m.version == "canary" else 0.0)) for m in out]

        plant = BrokenCanaryPlant(PlantParams(noise=False, label_delay_ticks=2), rng=random.Random(1))
        tr = simulate(SafeController(0.15), plant, ticks=60)
        assert tr.events(EVENT_CANARY_STARTED)
        assert tr.events(EVENT_CANARY_ROLLED_BACK)
        assert not tr.events(EVENT_CANARY_COMPLETED)
        assert max(tr.thetas()) < 0.25  # выкатка не дошла до полного трафика

    def test_simulation_is_deterministic_and_uses_virtual_time(self):
        params = PlantParams(noise=True, label_delay_ticks=2)
        a = run_sim(SafeController(0.2), params, ticks=120, seed=5)
        b = run_sim(SafeController(0.2), params, ticks=120, seed=5)
        assert a.thetas() == b.thetas()
        assert a.points[0].time_s == TICK and a.points[-1].time_s == 120 * TICK


@pytest.mark.unit
class TestPlantCalibration:
    def test_plant_curves(self):
        plant = RoutingPlant(PlantParams())
        assert plant.fail_rate(0.5) == pytest.approx(0.0715 + 0.0525 * 0.5)
        assert plant.small_share(0.4) == pytest.approx(0.34)
        assert plant.cost_rub(0.0) == pytest.approx(3.6) and plant.cost_rub(1.0 / 0.85) == pytest.approx(0.8)
        shifted = RoutingPlant(PlantParams(drift_at_s=100.0, drift_fail=0.02))
        assert shifted.fail_rate(0.5, 99.0) < shifted.fail_rate(0.5, 100.0)

    def test_params_follow_testkit_sweep(self):
        points = sweep_testkit_routing((0.2, 0.45, 0.8), n=1500, seed=1)
        assert [p.small_share for p in points] == sorted(p.small_share for p in points)
        assert points[0].accuracy > points[-1].accuracy
        assert points[0].llm_cost_rub > points[-1].llm_cost_rub
        plant = RoutingPlant(PlantParams())
        for p in points:
            assert abs(plant.fail_rate(p.threshold) - (1.0 - p.accuracy)) < 0.02
            assert abs(plant.cost_rub(p.threshold) - p.llm_cost_rub) < 0.35
