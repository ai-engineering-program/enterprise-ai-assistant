import math
import random
import statistics
from dataclasses import dataclass, replace

import pytest

from app.reliability.vtime import ManualClock
from app.scaling.rollout import (
    ACTION_PROMOTE,
    ACTION_ROLLBACK,
    ACTION_WAIT,
    METRIC_CAPACITY,
    METRIC_COST,
    METRIC_ERROR_RATE,
    METRIC_OUTPUT_TOKENS,
    METRIC_QUALITY_FAIL,
    METRIC_SLOW_RATE,
    PHASE_COMPLETED,
    PHASE_PENDING,
    PHASE_ROLLED_BACK,
    PHASE_RUNNING,
    REASON_HEALTHY,
    REASON_INSUFFICIENT_DATA,
    REASON_MANUAL,
    REASON_MIN_DWELL,
    REASON_REGRESSION,
    REASON_STALLED,
    VERDICT_INCONCLUSIVE,
    VERDICT_OK,
    VERDICT_VIOLATION,
    GateRejected,
    GateVerdict,
    MeanStat,
    MetricRule,
    RolloutConfig,
    RolloutController,
    RolloutStateError,
    VersionWindow,
    capacity_regression_scenario,
    check_mean,
    check_rate,
    evaluate_stage,
    healthy_scenario,
    longer_answers_scenario,
    mean_diff_interval,
    min_samples_for_margin,
    quality_regression_scenario,
    rate_diff_interval,
    rollback_time_s,
    simulate_rollout,
    time_to_samples_s,
    wilson_interval,
)

Z_RB, Z_PR = 2.58, 1.64


def make_window(n=0, errors=0, slow=0, *, slo=4.0, tokens=None, quality=None):
    """Окно с n запросами: errors ошибок, slow медленных (остальные быстрые)."""
    w = VersionWindow(slo)
    for i in range(n):
        w.record(
            latency_s=10.0 if i < slow else 1.0,
            error=(i >= n - errors),
            output_tokens=None if tokens is None else tokens[i % len(tokens)],
            quality_passed=None if quality is None else quality[i % len(quality)],
        )
    return w


def stat_of(values):
    s = MeanStat()
    for v in values:
        s.add(v)
    return s


# ---------------------------------------------------------------------------
# Упражнение 1: статистика, окна метрик, проверки
# ---------------------------------------------------------------------------

@pytest.mark.unit
class TestIntervals:
    def test_wilson_known_value(self):
        low, high = wilson_interval(5, 50)
        assert low == pytest.approx(0.0435, abs=1e-3)
        assert high == pytest.approx(0.2136, abs=1e-3)

    def test_wilson_edges_and_empty(self):
        assert wilson_interval(0, 0) == (0.0, 1.0)
        assert wilson_interval(0, 10)[0] == 0.0
        assert wilson_interval(10, 10)[1] == 1.0
        assert wilson_interval(0, 10)[1] > 0.2  # ноль ошибок из десяти — не «ошибок нет»

    def test_wilson_narrows_with_n(self):
        w_small = wilson_interval(5, 50)
        w_big = wilson_interval(50, 500)
        assert (w_big[1] - w_big[0]) < (w_small[1] - w_small[0])

    @pytest.mark.parametrize("args", [(-1, 10), (11, 10), (1, -1)])
    def test_wilson_invalid(self, args):
        with pytest.raises(ValueError):
            wilson_interval(*args)

    def test_wilson_invalid_z(self):
        with pytest.raises(ValueError):
            wilson_interval(1, 10, z=0)

    def test_diff_interval_known_values(self):
        low, high = rate_diff_interval(10, 100, 10, 100)
        assert low == pytest.approx(-0.0868, abs=1e-3)
        assert high == pytest.approx(0.0868, abs=1e-3)
        low, high = rate_diff_interval(50, 100, 10, 100)
        assert low == pytest.approx(0.2784, abs=1e-3)
        assert high == pytest.approx(0.5061, abs=1e-3)

    def test_diff_interval_unequal_sizes(self):
        low, high = rate_diff_interval(30, 200, 10, 400, 2.58)
        assert low == pytest.approx(0.0638, abs=1e-3)
        assert high == pytest.approx(0.2026, abs=1e-3)

    def test_diff_interval_sign_and_swap(self):
        a = rate_diff_interval(30, 200, 10, 400)
        b = rate_diff_interval(10, 400, 30, 200)
        assert a[0] == pytest.approx(-b[1])
        assert a[1] == pytest.approx(-b[0])

    def test_diff_interval_empty_group_is_uninformative(self):
        assert rate_diff_interval(0, 0, 5, 50) == (-1.0, 1.0)
        assert rate_diff_interval(5, 50, 0, 0) == (-1.0, 1.0)

    def test_diff_interval_invalid(self):
        with pytest.raises(ValueError):
            rate_diff_interval(5, 4, 1, 10)
        with pytest.raises(ValueError):
            rate_diff_interval(1, -1, 1, 10)


@pytest.mark.unit
class TestMeanStat:
    def test_mean_and_variance(self):
        s = stat_of([2, 4, 4, 4, 5, 5, 7, 9])
        assert s.n == 8
        assert s.mean == pytest.approx(5.0)
        assert s.variance == pytest.approx(32 / 7)

    def test_empty_and_single(self):
        s = MeanStat()
        assert (s.n, s.mean, s.variance) == (0, 0.0, 0.0)
        s.add(3.0)
        assert (s.n, s.mean, s.variance) == (1, 3.0, 0.0)

    def test_matches_statistics_module(self):
        rng = random.Random(7)
        values = [rng.gauss(180, 60) for _ in range(500)]
        s = stat_of(values)
        assert s.mean == pytest.approx(statistics.fmean(values))
        assert s.variance == pytest.approx(statistics.variance(values))

    def test_diff_interval(self):
        a = stat_of([2, 4, 4, 4, 5, 5, 7, 9])
        b = stat_of([1, 2, 3])
        low, high = mean_diff_interval(a, b, 1.96)
        assert low == pytest.approx(1.1357, abs=1e-3)
        assert high == pytest.approx(4.8643, abs=1e-3)

    def test_diff_interval_invalid(self):
        with pytest.raises(ValueError):
            mean_diff_interval(MeanStat(), stat_of([1, 2]))
        with pytest.raises(ValueError):
            mean_diff_interval(stat_of([1, 2]), stat_of([1, 2]), z=0)


@pytest.mark.unit
class TestSampleSizes:
    def test_min_samples_for_margin(self):
        assert min_samples_for_margin(0.002, 0.01) == 246
        assert min_samples_for_margin(0.05, 0.02) == 1461
        assert min_samples_for_margin(0.012, 0.03) == 163

    def test_smaller_margin_needs_more_samples(self):
        assert min_samples_for_margin(0.03, 0.02) > min_samples_for_margin(0.03, 0.05)

    @pytest.mark.parametrize(
        "args", [(0.0, 0.01), (1.0, 0.01), (0.1, 0.0), (0.1, -0.1)]
    )
    def test_min_samples_invalid(self, args):
        with pytest.raises(ValueError):
            min_samples_for_margin(*args)

    def test_time_to_samples(self):
        assert time_to_samples_s(40.0, 0.01, 1000) == pytest.approx(2500.0)
        assert time_to_samples_s(40.0, 0.05, 250) == pytest.approx(125.0)
        assert time_to_samples_s(40.0, 1.0, 0) == 0.0

    @pytest.mark.parametrize("args", [(0.0, 0.5, 10), (10.0, 0.0, 10), (10.0, 1.5, 10), (10.0, 0.5, -1)])
    def test_time_to_samples_invalid(self, args):
        with pytest.raises(ValueError):
            time_to_samples_s(*args)


@pytest.mark.unit
class TestVersionWindow:
    def test_counts(self):
        w = VersionWindow(4.0)
        w.record(latency_s=1.0)
        w.record(latency_s=4.0)               # ровно на пороге — не медленный
        w.record(latency_s=4.1)               # медленный
        w.record(latency_s=0.05, error=True)
        assert w.counts(METRIC_ERROR_RATE) == (1, 4)
        assert w.counts(METRIC_SLOW_RATE) == (1, 4)

    def test_error_request_has_no_tokens_or_cost(self):
        w = VersionWindow(4.0)
        w.record(latency_s=1.0, output_tokens=100, cost_rub=0.4)
        w.record(latency_s=1.0, output_tokens=200, cost_rub=0.8)
        w.record(latency_s=1.0, error=True, output_tokens=999, cost_rub=9.9)
        w.record(latency_s=1.0)  # без токенов — не учитывается
        assert w.stat(METRIC_OUTPUT_TOKENS).n == 2
        assert w.stat(METRIC_OUTPUT_TOKENS).mean == pytest.approx(150.0)
        assert w.stat(METRIC_COST).mean == pytest.approx(0.6)

    def test_quality_counts(self):
        w = VersionWindow(4.0)
        for ok in (True, True, False, None, None):
            w.record(latency_s=1.0, quality_passed=ok)
        assert w.counts(METRIC_QUALITY_FAIL) == (1, 3)
        assert w.requests == 5

    def test_capacity_samples(self):
        w = VersionWindow(4.0)
        w.record_capacity(1.5)
        w.record_capacity(1.4)
        assert w.stat(METRIC_CAPACITY).n == 2
        assert w.stat(METRIC_CAPACITY).mean == pytest.approx(1.45)
        with pytest.raises(ValueError):
            w.record_capacity(-0.1)

    def test_invalid_input_leaves_state_untouched(self):
        w = VersionWindow(4.0)
        for kwargs in (
            {"latency_s": -1.0},
            {"latency_s": 1.0, "output_tokens": -5},
            {"latency_s": 1.0, "cost_rub": -1.0},
        ):
            with pytest.raises(ValueError):
                w.record(**kwargs)
        assert w.requests == 0 and w.tokens.n == 0

    def test_unknown_metric(self):
        w = VersionWindow(4.0)
        with pytest.raises(ValueError):
            w.counts(METRIC_COST)
        with pytest.raises(ValueError):
            w.stat(METRIC_ERROR_RATE)


@pytest.mark.unit
class TestCheckRate:
    RULE = MetricRule(METRIC_ERROR_RATE, 0.01, 100)

    def check(self, canary, baseline):
        return check_rate(self.RULE, canary, baseline, z_rollback=Z_RB, z_promote=Z_PR)

    def test_small_sample_is_inconclusive_even_if_terrible(self):
        c = self.check(make_window(50, errors=50), make_window(1000, errors=2))
        assert c.verdict == VERDICT_INCONCLUSIVE
        assert (c.n_canary, c.n_baseline) == (50, 1000)
        assert c.delta == pytest.approx(1.0 - 0.002)
        assert c.low is None and c.high is None

    def test_baseline_small_sample_is_also_inconclusive(self):
        c = self.check(make_window(1000, errors=2), make_window(50, errors=0))
        assert c.verdict == VERDICT_INCONCLUSIVE

    def test_no_data_has_no_delta(self):
        c = self.check(make_window(0), make_window(1000))
        assert c.verdict == VERDICT_INCONCLUSIVE and c.delta is None

    def test_clear_violation(self):
        c = self.check(make_window(400, errors=40), make_window(4000, errors=8))
        assert c.verdict == VERDICT_VIOLATION
        assert c.delta == pytest.approx(0.1 - 0.002)
        assert c.low > self.RULE.tolerance
        assert c.tolerance == 0.01

    def test_clear_ok(self):
        c = self.check(make_window(1000, errors=2), make_window(4000, errors=8))
        assert c.verdict == VERDICT_OK
        assert c.high <= self.RULE.tolerance
        assert c.low < c.high

    def test_not_proven_either_way(self):
        # выборка достаточна по min_samples, но интервал шире допуска
        c = self.check(make_window(200, errors=4), make_window(4000, errors=8))
        assert c.verdict == VERDICT_INCONCLUSIVE

    def test_point_estimate_above_tolerance_is_not_enough_for_violation(self):
        # +3 п.п. по точке при допуске 1 п.п., но на 150 запросах это ещё может быть шум
        c = self.check(make_window(150, errors=5), make_window(4000, errors=8))
        assert c.delta > self.RULE.tolerance
        assert c.verdict == VERDICT_INCONCLUSIVE

    def test_improvement_is_ok(self):
        c = self.check(make_window(1000, errors=0), make_window(4000, errors=200))
        assert c.verdict == VERDICT_OK
        assert c.delta < 0

    def test_uses_separate_z_for_each_side(self):
        # строгий z_rollback делает нарушение трудно доказуемым, мягкий — проще
        c1 = check_rate(self.RULE, make_window(300, errors=12), make_window(3000, errors=6),
                        z_rollback=1.0, z_promote=Z_PR)
        c2 = check_rate(self.RULE, make_window(300, errors=12), make_window(3000, errors=6),
                        z_rollback=5.0, z_promote=Z_PR)
        assert c1.verdict == VERDICT_VIOLATION
        assert c2.verdict == VERDICT_INCONCLUSIVE

    def test_slow_rate_metric(self):
        rule = MetricRule(METRIC_SLOW_RATE, 0.03, 100)
        c = check_rate(rule, make_window(300, slow=90), make_window(3000, slow=30), z_rollback=Z_RB, z_promote=Z_PR)
        assert c.metric == METRIC_SLOW_RATE and c.verdict == VERDICT_VIOLATION


@pytest.mark.unit
class TestCheckMean:
    def check(self, rule, canary, baseline):
        return check_mean(rule, canary, baseline, z_rollback=Z_RB, z_promote=Z_PR)

    @staticmethod
    def with_tokens(values, n):
        return make_window(n, tokens=values)

    def test_longer_answers_violate(self):
        rule = MetricRule(METRIC_OUTPUT_TOKENS, 0.2, 100)
        base = self.with_tokens([150, 180, 210], 3000)
        canary = self.with_tokens([220, 252, 284], 300)       # +40%
        c = self.check(rule, canary, base)
        assert c.verdict == VERDICT_VIOLATION
        assert c.delta == pytest.approx(252 - 180)
        assert c.tolerance == pytest.approx(0.2 * 180)        # допуск в токенах, а не в долях

    def test_same_length_is_ok(self):
        rule = MetricRule(METRIC_OUTPUT_TOKENS, 0.2, 100)
        base = self.with_tokens([150, 180, 210], 3000)
        c = self.check(rule, self.with_tokens([150, 180, 210], 300), base)
        assert c.verdict == VERDICT_OK

    def test_small_sample_inconclusive(self):
        rule = MetricRule(METRIC_OUTPUT_TOKENS, 0.2, 100)
        c = self.check(rule, self.with_tokens([400, 420], 40), self.with_tokens([150, 180, 210], 3000))
        assert c.verdict == VERDICT_INCONCLUSIVE
        assert c.delta == pytest.approx(410 - 180)
        assert c.low is None

    def test_capacity_lower_is_worse(self):
        rule = MetricRule(METRIC_CAPACITY, 0.15, 4)
        base, canary = VersionWindow(4.0), VersionWindow(4.0)
        for x in (1.46, 1.50, 1.54, 1.50, 1.48, 1.52):
            base.record_capacity(x)
        for x in (1.02, 1.05, 1.08, 1.05, 1.03, 1.07):        # -30%
            canary.record_capacity(x)
        c = self.check(rule, canary, base)
        assert c.verdict == VERDICT_VIOLATION
        assert c.delta == pytest.approx(0.45, abs=0.01)       # «насколько хуже»: положительное число
        assert c.tolerance == pytest.approx(0.15 * 1.5, abs=0.01)

    def test_capacity_improvement_and_small_drop_are_ok(self):
        rule = MetricRule(METRIC_CAPACITY, 0.15, 4)
        base = VersionWindow(4.0)
        for x in (1.46, 1.50, 1.54, 1.50, 1.48, 1.52):
            base.record_capacity(x)
        better, slightly_worse = VersionWindow(4.0), VersionWindow(4.0)
        for x in (1.60, 1.62, 1.58, 1.61, 1.59, 1.60):
            better.record_capacity(x)
        for x in (1.40, 1.42, 1.44, 1.41, 1.43, 1.42):         # -5%, в допуске
            slightly_worse.record_capacity(x)
        assert self.check(rule, better, base).verdict == VERDICT_OK
        assert self.check(rule, better, base).delta < 0
        assert self.check(rule, slightly_worse, base).verdict == VERDICT_OK

    def test_capacity_needs_min_samples(self):
        rule = MetricRule(METRIC_CAPACITY, 0.15, 4)
        base, canary = VersionWindow(4.0), VersionWindow(4.0)
        for x in (1.5, 1.5, 1.5, 1.5):
            base.record_capacity(x)
        for x in (0.5, 0.5, 0.5):
            canary.record_capacity(x)
        assert self.check(rule, canary, base).verdict == VERDICT_INCONCLUSIVE
        canary.record_capacity(0.5)
        canary.record_capacity(0.5)
        assert self.check(rule, canary, base).verdict == VERDICT_VIOLATION

    def test_cost_metric_name(self):
        rule = MetricRule(METRIC_COST, 0.25, 2)
        base, canary = VersionWindow(4.0), VersionWindow(4.0)
        for x in (1.0, 1.1, 0.9, 1.0):
            base.record(latency_s=1.0, cost_rub=x)
            canary.record(latency_s=1.0, cost_rub=x * 1.6)
        c = self.check(rule, canary, base)
        assert c.metric == METRIC_COST and c.verdict == VERDICT_VIOLATION


# ---------------------------------------------------------------------------
# Упражнение 2: решение, контроллер, симуляция
# ---------------------------------------------------------------------------

def small_config(**kw):
    base = dict(
        stages=(0.1, 0.5, 1.0),
        rules=(
            MetricRule(METRIC_ERROR_RATE, 0.01, 100),
            MetricRule(METRIC_SLOW_RATE, 0.03, 100),
        ),
        min_dwell_s=60.0,
        max_dwell_s=600.0,
    )
    base.update(kw)
    return RolloutConfig(**base)


def decide(config, canary, baseline, *, elapsed_s, stage_index=0):
    return evaluate_stage(config, canary, baseline, stage_index=stage_index, elapsed_s=elapsed_s)


@pytest.mark.unit
class TestEvaluateStage:
    def test_healthy_promotes_after_dwell(self):
        d = decide(small_config(), make_window(400, errors=1), make_window(4000, errors=8), elapsed_s=120)
        assert (d.action, d.reason, d.metric) == (ACTION_PROMOTE, REASON_HEALTHY, None)
        assert d.stage_index == 0 and d.share == 0.1 and d.elapsed_s == 120
        assert [c.metric for c in d.checks] == [METRIC_ERROR_RATE, METRIC_SLOW_RATE]

    def test_waits_for_min_dwell_even_if_healthy(self):
        d = decide(small_config(), make_window(400, errors=1), make_window(4000, errors=8), elapsed_s=30)
        assert (d.action, d.reason) == (ACTION_WAIT, REASON_MIN_DWELL)

    def test_violation_rolls_back_before_min_dwell(self):
        d = decide(small_config(), make_window(300, errors=60), make_window(4000, errors=8), elapsed_s=10)
        assert d.action == ACTION_ROLLBACK
        assert d.reason == REASON_REGRESSION
        assert d.metric == METRIC_ERROR_RATE

    def test_first_violation_in_rule_order_is_reported(self):
        canary = make_window(300, errors=60, slow=100)
        base = make_window(4000, errors=8, slow=40)
        d = decide(small_config(), canary, base, elapsed_s=100)
        assert d.metric == METRIC_ERROR_RATE
        d2 = decide(small_config(rules=tuple(reversed(small_config().rules))), canary, base, elapsed_s=100)
        assert d2.metric == METRIC_SLOW_RATE

    def test_violation_wins_over_inconclusive_in_other_metric(self):
        canary = make_window(300, errors=60)          # error_rate нарушен; по slow_rate канарейка даже лучше
        d = decide(small_config(), canary, make_window(4000, errors=8, slow=200), elapsed_s=100)
        assert d.action == ACTION_ROLLBACK and d.metric == METRIC_ERROR_RATE

    def test_not_enough_data_waits(self):
        d = decide(small_config(), make_window(40), make_window(4000), elapsed_s=200)
        assert (d.action, d.reason) == (ACTION_WAIT, REASON_INSUFFICIENT_DATA)
        assert d.metric == METRIC_ERROR_RATE

    def test_inconclusive_interval_waits_then_stalls(self):
        canary, base = make_window(200, errors=4), make_window(4000, errors=8)
        wait = decide(small_config(), canary, base, elapsed_s=599)
        assert (wait.action, wait.reason, wait.metric) == (ACTION_WAIT, REASON_INSUFFICIENT_DATA, METRIC_ERROR_RATE)
        stalled = decide(small_config(), canary, base, elapsed_s=600)
        assert (stalled.action, stalled.reason, stalled.metric) == (ACTION_ROLLBACK, REASON_STALLED, METRIC_ERROR_RATE)

    def test_stalled_reports_first_inconclusive_metric(self):
        canary = make_window(400, errors=1, slow=0)
        base = make_window(4000, errors=8, slow=0)
        cfg = small_config(rules=(MetricRule(METRIC_ERROR_RATE, 0.01, 100), MetricRule(METRIC_QUALITY_FAIL, 0.05, 100)))
        d = decide(cfg, canary, base, elapsed_s=700)
        assert d.action == ACTION_ROLLBACK and d.reason == REASON_STALLED and d.metric == METRIC_QUALITY_FAIL

    def test_waiting_before_dwell_takes_precedence_over_stall_rules(self):
        d = decide(small_config(min_dwell_s=100, max_dwell_s=100), make_window(10), make_window(10), elapsed_s=50)
        assert d.reason == REASON_MIN_DWELL

    def test_stage_index_selects_share(self):
        d = decide(small_config(), make_window(400), make_window(4000), elapsed_s=100, stage_index=1)
        assert d.share == 0.5 and d.stage_index == 1

    def test_without_rules_only_dwell_matters(self):
        cfg = small_config(rules=())
        assert decide(cfg, make_window(0), make_window(0), elapsed_s=10).reason == REASON_MIN_DWELL
        assert decide(cfg, make_window(0), make_window(0), elapsed_s=60).action == ACTION_PROMOTE

    def test_mixed_rate_and_mean_rules(self):
        cfg = small_config(rules=(MetricRule(METRIC_ERROR_RATE, 0.01, 100), MetricRule(METRIC_OUTPUT_TOKENS, 0.2, 100)))
        base = make_window(4000, errors=8, tokens=[150, 180, 210])
        canary = make_window(400, errors=1, tokens=[220, 252, 284])
        d = decide(cfg, canary, base, elapsed_s=100)
        assert d.action == ACTION_ROLLBACK and d.metric == METRIC_OUTPUT_TOKENS


def feed(ctl, version, n, *, errors=0):
    for i in range(n):
        ctl.record(version, latency_s=1.0, error=(i < errors))


@dataclass(frozen=True)
class FakeQuantReport:
    """Похож на GateReport из app/llm/quant_gate.py: вердикт лежит в decision."""

    decision: str


@dataclass(frozen=True)
class FakeReleaseDecision:
    """Похож на GateDecision из app/evaluation/release_gate.py: есть свойство approved."""

    candidate_id: str
    approved: bool


@pytest.mark.unit
class TestControllerGatesAndRouting:
    def new(self, **kw):
        clock = ManualClock()
        return clock, RolloutController(small_config(), clock=clock, baseline="v1", canary="v2", **kw)

    def test_initial_state(self):
        _, ctl = self.new()
        assert ctl.phase == PHASE_PENDING
        assert ctl.share == 0.0
        assert ctl.history == ()
        assert ctl.route("any-key") == "v1"

    def test_same_names_rejected(self):
        with pytest.raises(ValueError):
            RolloutController(small_config(), baseline="v1", canary="v1")

    def test_start_without_gates(self):
        clock, ctl = self.new()
        clock.advance(100)
        ctl.start()
        assert ctl.phase == PHASE_RUNNING
        assert ctl.stage_index == 0 and ctl.share == 0.1
        assert ctl.elapsed_s == 0.0
        clock.advance(25)
        assert ctl.elapsed_s == 25.0

    def test_start_with_approved_gates(self):
        _, ctl = self.new()
        ctl.start([GateVerdict("eval", True), FakeQuantReport("release"), FakeReleaseDecision("c-1", True)])
        assert ctl.phase == PHASE_RUNNING

    def test_rejected_gate_blocks_start(self):
        _, ctl = self.new()
        with pytest.raises(GateRejected) as exc:
            ctl.start([GateVerdict("eval", True), GateVerdict("load_test", False), FakeQuantReport("block")])
        assert "load_test" in str(exc.value)
        assert "FakeQuantReport" in str(exc.value)
        assert "eval" not in str(exc.value)
        assert ctl.phase == PHASE_PENDING

    def test_restricted_quant_decision_is_not_approval(self):
        _, ctl = self.new()
        with pytest.raises(GateRejected):
            ctl.start([FakeQuantReport("release_with_routing")])

    def test_start_twice_fails(self):
        _, ctl = self.new()
        ctl.start()
        with pytest.raises(RolloutStateError):
            ctl.start()

    def test_route_is_deterministic_and_proportional(self):
        _, ctl = self.new(salt="s1")
        ctl.start()
        keys = [f"user-{i}" for i in range(4000)]
        first = [ctl.route(k) for k in keys]
        assert first == [ctl.route(k) for k in keys]
        share = first.count("v2") / len(keys)
        assert share == pytest.approx(0.1, abs=0.02)

    def test_route_is_sticky_when_share_grows(self):
        clock, ctl = self.new(salt="s1")
        ctl.start()
        keys = [f"user-{i}" for i in range(2000)]
        at_10 = {k for k in keys if ctl.route(k) == "v2"}
        feed(ctl, "v1", 2000)
        feed(ctl, "v2", 400)
        clock.advance(61)
        assert ctl.step().action == ACTION_PROMOTE and ctl.share == 0.5
        at_50 = {k for k in keys if ctl.route(k) == "v2"}
        assert at_10 <= at_50
        assert len(at_50) / len(keys) == pytest.approx(0.5, abs=0.04)

    def test_salt_changes_assignment(self):
        _, a = self.new(salt="s1")
        _, b = self.new(salt="s2")
        a.start()
        b.start()
        keys = [f"user-{i}" for i in range(500)]
        assert [a.route(k) for k in keys] != [b.route(k) for k in keys]

    def test_record_unknown_version(self):
        _, ctl = self.new()
        with pytest.raises(ValueError):
            ctl.record("v3", latency_s=1.0)
        with pytest.raises(ValueError):
            ctl.record_capacity("v3", 1.0)

    def test_record_before_start_is_ignored(self):
        _, ctl = self.new()
        ctl.record("v2", latency_s=1.0)
        assert ctl.canary_window.requests == 0

    def test_records_go_to_version_windows(self):
        _, ctl = self.new()
        ctl.start()
        feed(ctl, "v1", 30)
        feed(ctl, "v2", 10, errors=2)
        ctl.record_capacity("v2", 1.2)
        assert ctl.baseline_window.requests == 30 and ctl.baseline_window.errors == 0
        assert ctl.canary_window.requests == 10 and ctl.canary_window.errors == 2
        assert ctl.canary_window.capacity.n == 1 and ctl.baseline_window.capacity.n == 0


@pytest.mark.unit
class TestControllerStateMachine:
    def new(self, config=None):
        clock = ManualClock()
        ctl = RolloutController(config or small_config(), clock=clock, baseline="v1", canary="v2")
        ctl.start()
        return clock, ctl

    def healthy_batch(self, ctl, canary=400, baseline=2000):
        feed(ctl, "v1", baseline)
        feed(ctl, "v2", canary)

    def test_step_requires_running(self):
        ctl = RolloutController(small_config(), clock=ManualClock())
        with pytest.raises(RolloutStateError):
            ctl.step()

    def test_wait_changes_nothing(self):
        clock, ctl = self.new()
        self.healthy_batch(ctl)
        clock.advance(10)
        d = ctl.step()
        assert d.action == ACTION_WAIT and d.reason == REASON_MIN_DWELL
        assert ctl.phase == PHASE_RUNNING and ctl.stage_index == 0
        assert ctl.history == ()
        assert ctl.canary_window.requests == 400

    def test_full_healthy_rollout(self):
        clock, ctl = self.new()
        shares = [ctl.share]
        for _ in range(2):
            self.healthy_batch(ctl)
            clock.advance(61)
            d = ctl.step()
            assert d.action == ACTION_PROMOTE and d.at_s == clock()
            shares.append(ctl.share)
        assert shares == [0.1, 0.5, 1.0]
        assert ctl.phase == PHASE_COMPLETED
        assert [h.action for h in ctl.history] == [ACTION_PROMOTE, ACTION_PROMOTE]
        assert [h.stage_index for h in ctl.history] == [0, 1]
        with pytest.raises(RolloutStateError):
            ctl.step()

    def test_promotion_resets_windows_and_dwell(self):
        clock, ctl = self.new()
        self.healthy_batch(ctl)
        clock.advance(61)
        ctl.step()
        assert ctl.stage_index == 1
        assert ctl.canary_window.requests == 0 and ctl.baseline_window.requests == 0
        assert ctl.elapsed_s == 0.0
        # выборка предыдущей ступени не засчитывается: на новой доле данных нет, ждём
        clock.advance(61)
        d = ctl.step()
        assert (d.action, d.reason) == (ACTION_WAIT, REASON_INSUFFICIENT_DATA)

    def test_rollback_on_regression(self):
        clock, ctl = self.new()
        feed(ctl, "v1", 2000)
        feed(ctl, "v2", 300, errors=60)
        clock.advance(5)
        d = ctl.step()
        assert d.action == ACTION_ROLLBACK and d.metric == METRIC_ERROR_RATE
        assert ctl.phase == PHASE_ROLLED_BACK
        assert ctl.share == 0.0
        assert ctl.route("anyone") == "v1"
        assert ctl.history[-1] is d
        with pytest.raises(RolloutStateError):
            ctl.step()

    def test_records_after_rollback_are_ignored(self):
        clock, ctl = self.new()
        feed(ctl, "v1", 2000)
        feed(ctl, "v2", 300, errors=60)
        ctl.step()
        before = ctl.canary_window.requests
        feed(ctl, "v2", 50)
        ctl.record_capacity("v2", 1.0)
        assert ctl.canary_window.requests == before
        assert ctl.canary_window.capacity.n == 0

    def test_stalled_rollback(self):
        clock, ctl = self.new()
        feed(ctl, "v1", 2000)
        feed(ctl, "v2", 20)
        clock.advance(601)
        d = ctl.step()
        assert (d.action, d.reason) == (ACTION_ROLLBACK, REASON_STALLED)
        assert ctl.phase == PHASE_ROLLED_BACK

    def test_abort(self):
        clock, ctl = self.new()
        clock.advance(12)
        d = ctl.abort()
        assert d.action == ACTION_ROLLBACK and d.reason == REASON_MANUAL and d.metric is None
        assert d.share == 0.1 and d.elapsed_s == 12 and d.at_s == 12
        assert ctl.phase == PHASE_ROLLED_BACK and ctl.share == 0.0
        assert ctl.history == (d,)
        with pytest.raises(RolloutStateError):
            ctl.abort()

    def test_abort_requires_running(self):
        ctl = RolloutController(small_config(), clock=ManualClock())
        with pytest.raises(RolloutStateError):
            ctl.abort()

    def test_history_is_a_copy(self):
        clock, ctl = self.new()
        feed(ctl, "v1", 2000)
        feed(ctl, "v2", 300, errors=60)
        ctl.step()
        assert isinstance(ctl.history, tuple)


@pytest.mark.unit
class TestConfigAndHelpers:
    def test_config_validation(self):
        for kw in (
            {"stages": ()},
            {"stages": (1.0,)},
            {"stages": (0.1, 0.5)},
            {"stages": (0.5, 0.1, 1.0)},
            {"stages": (0.0, 1.0)},
            {"min_dwell_s": 10.0, "max_dwell_s": 5.0},
            {"z_rollback": 0.0},
        ):
            with pytest.raises(ValueError):
                RolloutConfig(**kw)
        with pytest.raises(ValueError):
            RolloutConfig(rules=(MetricRule(METRIC_COST, 0.1, 5), MetricRule(METRIC_COST, 0.2, 5)))

    def test_rule_validation(self):
        with pytest.raises(ValueError):
            MetricRule("latency", 0.1, 10)
        with pytest.raises(ValueError):
            MetricRule(METRIC_COST, -0.1, 10)
        with pytest.raises(ValueError):
            MetricRule(METRIC_COST, 0.1, 1)

    def test_rollback_time(self):
        assert rollback_time_s(keep_old_warm=True, cold_start_s=840.0) == 5.0
        assert rollback_time_s(keep_old_warm=False, cold_start_s=840.0) == 845.0


@pytest.mark.unit
class TestSimulation:
    CFG = RolloutConfig()

    def test_healthy_version_is_fully_rolled_out(self):
        r = simulate_rollout(healthy_scenario(), self.CFG, seed=1)
        assert r.completed and not r.rolled_back
        assert r.final_share == 1.0 and r.max_share == 1.0
        assert [d.action for d in r.decisions] == [ACTION_PROMOTE] * 3
        assert r.final_decision.reason == REASON_HEALTHY
        assert not r.slo_violated
        assert r.total_requests > r.canary_requests > 0
        assert r.duration_s >= 3 * self.CFG.min_dwell_s

    def test_capacity_regression_is_rolled_back_before_slo_violation(self):
        r = simulate_rollout(capacity_regression_scenario(), self.CFG, seed=3)
        assert r.rolled_back
        assert r.final_decision.reason == REASON_REGRESSION
        assert r.final_decision.metric in (METRIC_CAPACITY, METRIC_SLOW_RATE)
        assert r.final_share == 0.0
        assert r.max_share == self.CFG.stages[0]
        assert r.canary_requests < 300           # пострадали сотни запросов, а не весь поток
        assert not r.slo_violated
        assert r.peak_window_slow_share <= r.slo_budget

    def test_without_the_guard_same_rollout_breaks_slo(self):
        r = simulate_rollout(capacity_regression_scenario(), replace(self.CFG, rules=()), seed=3)
        assert r.completed
        assert r.slo_violated
        assert r.peak_window_slow_share > 3 * r.slo_budget

    def test_capacity_probe_catches_regression_earlier_than_traffic(self):
        with_probes = simulate_rollout(capacity_regression_scenario(probes=True), self.CFG, seed=5)
        without = simulate_rollout(capacity_regression_scenario(probes=False), self.CFG, seed=5)
        assert with_probes.final_decision.metric == METRIC_CAPACITY
        assert without.final_decision.metric == METRIC_SLOW_RATE
        assert with_probes.duration_s < without.duration_s
        assert with_probes.canary_requests < without.canary_requests

    def test_longer_answers_caught_by_length_and_cost_rules(self):
        r = simulate_rollout(longer_answers_scenario(), self.CFG, seed=2)
        assert r.rolled_back and r.final_decision.metric == METRIC_OUTPUT_TOKENS
        assert r.max_share == self.CFG.stages[0]
        # без правила длины заметит стоимость
        cfg = replace(self.CFG, rules=tuple(x for x in self.CFG.rules if x.metric != METRIC_OUTPUT_TOKENS))
        r2 = simulate_rollout(longer_answers_scenario(), cfg, seed=2)
        assert r2.rolled_back and r2.final_decision.metric == METRIC_COST
        # без обоих правил такая версия проходит все ступени: SLO цел, платит бюджет
        cfg3 = replace(cfg, rules=tuple(x for x in cfg.rules if x.metric != METRIC_COST))
        r3 = simulate_rollout(longer_answers_scenario(), cfg3, seed=2)
        assert r3.completed and not r3.slo_violated

    def test_quality_regression_is_caught_by_online_eval_rule(self):
        for seed in (0, 1, 2):
            r = simulate_rollout(quality_regression_scenario(), self.CFG, seed=seed)
            assert r.rolled_back
            assert r.final_decision.metric == METRIC_QUALITY_FAIL
            assert r.max_share <= 0.25

    def test_simulation_is_deterministic(self):
        a = simulate_rollout(capacity_regression_scenario(), self.CFG, seed=11)
        b = simulate_rollout(capacity_regression_scenario(), self.CFG, seed=11)
        assert a == b

    def test_rollback_is_switch_when_old_version_is_warm(self):
        warm = capacity_regression_scenario()
        cold = replace(warm, keep_old_warm=False)
        assert simulate_rollout(warm, self.CFG, seed=0).rollback_time_s == 5.0
        assert simulate_rollout(cold, self.CFG, seed=0).rollback_time_s == 845.0

    def test_duration_cap_stops_a_stuck_rollout(self):
        scenario = replace(healthy_scenario(), duration_cap_s=100.0)
        r = simulate_rollout(scenario, self.CFG, seed=0)
        assert r.final_phase == PHASE_RUNNING
        assert r.duration_s == 100.0
        assert r.decisions == ()

    def test_report_counts_are_consistent(self):
        r = simulate_rollout(capacity_regression_scenario(), self.CFG, seed=3)
        assert 0 < r.slow_requests <= r.total_requests
        expected = 40.0 * r.duration_s
        assert r.total_requests == pytest.approx(expected, rel=0.05)
        assert r.canary_requests == pytest.approx(0.05 * expected, rel=0.2)
