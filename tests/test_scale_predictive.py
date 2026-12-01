import math

import pytest

from app.scaling.autoscaler import Autoscaler, AutoscalerConfig
from app.scaling.predictive import (
    MODE_COMBINED,
    MODE_PREDICTIVE,
    MODE_REACTIVE,
    STAT_MAX,
    STAT_MEAN,
    STAT_MEDIAN,
    WEEK_S,
    KnownEvent,
    LoadSeries,
    SeasonalModel,
    Strategy,
    WeekReport,
    apply_events,
    compare_strategies,
    decision_load,
    extra_cost_per_saved_request_rub,
    fit_seasonal,
    forecast_error,
    lead_time_s,
    margin_for_coverage,
    peak_forecast_rps,
    replica_schedule,
    replicas_for_rps,
    simulate_week,
    slot_of_week,
    standard_strategies,
    target_replicas,
    thursday_campaign,
    warm_pool_size,
    week_fleet,
    weekly_growth,
    weekly_history,
)

HOUR = 3600.0
SLOTS = 168  # часовых слотов в неделе


def _pattern(spike: float = 0.0) -> list[float]:
    """Недельный образец с шагом час: 1,0 + небольшой суточный рост, в понедельник 09:00 прибавка spike."""
    values = [1.0 + 0.1 * (i % 24) / 24 for i in range(SLOTS)]
    values[9] += spike
    return values


def _series(*weeks: list[float]) -> LoadSeries:
    return LoadSeries(HOUR, tuple(v for w in weeks for v in w))


def _scaled(values: list[float], k: float) -> list[float]:
    return [v * k for v in values]


def _model(profile: list[float], growth: float = 1.0, weeks: int = 4) -> SeasonalModel:
    return SeasonalModel(HOUR, tuple(profile), growth, weeks)


def _flat_with(slot: int, base: float, high: float) -> list[float]:
    values = [base] * SLOTS
    values[slot] = high
    return values


# ---------------------------------------------------------------------------
# Задание 1: прогноз
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestSlotOfWeek:
    def test_basic_slots(self):
        assert slot_of_week(0.0, 60.0) == 0
        assert slot_of_week(59.9, 60.0) == 0
        assert slot_of_week(60.0, 60.0) == 1
        assert slot_of_week(3 * 60.0, 60.0) == 3
        assert slot_of_week(86400.0, HOUR) == 24

    def test_wraps_over_week(self):
        assert slot_of_week(WEEK_S, 60.0) == 0
        assert slot_of_week(WEEK_S + 60.0, 60.0) == 1
        assert slot_of_week(3 * WEEK_S + 9 * HOUR, HOUR) == 9

    def test_negative_time_wraps_backwards(self):
        assert slot_of_week(-60.0, 60.0) == 10079
        assert slot_of_week(-HOUR, HOUR) == SLOTS - 1

    def test_last_slot_before_week_end(self):
        assert slot_of_week(WEEK_S - 0.5, 60.0) == 10079

    @pytest.mark.parametrize("step", [0.0, -60.0, 11.0, math.inf])
    def test_bad_step_rejected(self, step):
        with pytest.raises(ValueError):
            slot_of_week(100.0, step)

    def test_non_finite_time_rejected(self):
        with pytest.raises(ValueError):
            slot_of_week(math.nan, 60.0)


@pytest.mark.unit
class TestWeeklyGrowth:
    def test_flat_history_is_one(self):
        p = _pattern()
        assert weekly_growth(_series(p, p, p)) == pytest.approx(1.0)

    def test_geometric_growth(self):
        p = _pattern()
        s = _series(p, _scaled(p, 2.0), _scaled(p, 4.0))
        assert weekly_growth(s) == pytest.approx(2.0)

    def test_decline(self):
        p = _pattern()
        s = _series(_scaled(p, 4.0), _scaled(p, 2.0))
        assert weekly_growth(s) == pytest.approx(0.5)

    def test_one_week_means_no_trend(self):
        assert weekly_growth(_series(_pattern())) == 1.0

    def test_no_full_week_rejected(self):
        with pytest.raises(ValueError):
            weekly_growth(LoadSeries(HOUR, tuple([1.0] * 100)))

    def test_partial_trailing_week_ignored(self):
        p = _pattern()
        full = _series(p, _scaled(p, 2.0))
        tail = LoadSeries(HOUR, full.values + tuple([1000.0] * 50))
        assert tail.full_weeks == 2
        assert weekly_growth(tail) == pytest.approx(2.0)


@pytest.mark.unit
class TestFitSeasonal:
    def test_repeating_weeks_give_same_profile(self):
        p = _pattern(spike=3.0)
        m = fit_seasonal(_series(p, p, p))
        assert m.profile == pytest.approx(tuple(p))
        assert m.growth_per_week == pytest.approx(1.0)
        assert m.weeks_fitted == 3 and m.step_s == HOUR
        assert m.statistic == STAT_MEDIAN

    def test_profile_is_at_level_of_last_week(self):
        p = _pattern(spike=3.0)
        m = fit_seasonal(_series(p, _scaled(p, 2.0), _scaled(p, 4.0)))
        assert m.growth_per_week == pytest.approx(2.0)
        assert m.profile == pytest.approx(tuple(_scaled(p, 4.0)))

    def test_next_week_is_one_growth_step_ahead(self):
        p = _pattern(spike=3.0)
        m = fit_seasonal(_series(p, _scaled(p, 2.0), _scaled(p, 4.0)))
        assert m.predict(9 * HOUR) == pytest.approx(8.0 * p[9])
        assert m.predict(WEEK_S + 9 * HOUR) == pytest.approx(16.0 * p[9])

    def test_trend_off_keeps_plain_profile(self):
        p = _pattern()
        m = fit_seasonal(_series(p, _scaled(p, 2.0), _scaled(p, 4.0)), statistic=STAT_MEAN, trend=False)
        assert m.growth_per_week == 1.0
        assert m.profile[5] == pytest.approx(p[5] * (1 + 2 + 4) / 3)

    def test_statistics_differ_on_outlier_week(self):
        p = _pattern()
        s = _series(p, p, _scaled(p, 10.0))
        kw = dict(trend=False)
        assert fit_seasonal(s, statistic=STAT_MEDIAN, **kw).profile[3] == pytest.approx(p[3])
        assert fit_seasonal(s, statistic=STAT_MEAN, **kw).profile[3] == pytest.approx(p[3] * 4.0)
        assert fit_seasonal(s, statistic=STAT_MAX, **kw).profile[3] == pytest.approx(p[3] * 10.0)

    def test_median_of_even_number_of_weeks_is_midpoint(self):
        p = _pattern()
        s = _series(p, _scaled(p, 2.0), _scaled(p, 3.0), _scaled(p, 10.0))
        m = fit_seasonal(s, trend=False)
        assert m.profile[0] == pytest.approx(p[0] * 2.5)

    def test_single_week_has_no_trend(self):
        m = fit_seasonal(_series(_pattern()))
        assert m.growth_per_week == 1.0 and m.weeks_fitted == 1

    def test_errors(self):
        with pytest.raises(ValueError):
            fit_seasonal(_series(_pattern()), statistic="p99")
        with pytest.raises(ValueError):
            fit_seasonal(LoadSeries(HOUR, tuple([1.0] * 10)))


@pytest.mark.unit
class TestPredictAndEvents:
    def test_predict_applies_growth_per_week(self):
        m = _model(_pattern(), growth=1.1)
        assert m.predict(3 * HOUR) == pytest.approx(_pattern()[3] * 1.1)
        assert m.predict(WEEK_S + 3 * HOUR) == pytest.approx(_pattern()[3] * 1.21)

    def test_predict_rejects_negative_time(self):
        with pytest.raises(ValueError):
            _model(_pattern()).predict(-1.0)

    def test_predict_adds_events(self):
        m = _model(_flat_with(0, 2.0, 2.0))
        ev = KnownEvent("push", 5 * HOUR, HOUR, extra_rps=1.5)
        assert m.predict(5 * HOUR + 10, [ev]) == pytest.approx(3.5)
        assert m.predict(7 * HOUR, [ev]) == pytest.approx(2.0)

    def test_event_boundaries(self):
        ev = KnownEvent("e", 100.0, 50.0, extra_rps=2.0)
        assert apply_events(1.0, [ev], 99.999) == 1.0
        assert apply_events(1.0, [ev], 100.0) == 3.0
        assert apply_events(1.0, [ev], 149.999) == 3.0
        assert apply_events(1.0, [ev], 150.0) == 1.0

    def test_multiplier_first_then_extra(self):
        ev = KnownEvent("e", 0.0, 10.0, extra_rps=1.0, multiplier=2.0)
        assert apply_events(3.0, [ev], 5.0) == pytest.approx(7.0)

    def test_overlapping_events_combine(self):
        a = KnownEvent("a", 0.0, 10.0, extra_rps=1.0, multiplier=2.0)
        b = KnownEvent("b", 5.0, 10.0, extra_rps=0.5, multiplier=1.5)
        assert apply_events(2.0, [a, b], 2.0) == pytest.approx(5.0)
        assert apply_events(2.0, [a, b], 7.0) == pytest.approx(2.0 * 2.0 * 1.5 + 1.5)
        assert apply_events(2.0, [], 7.0) == 2.0


@pytest.mark.unit
class TestPeakForecast:
    def setup_method(self):
        self.m = _model(_flat_with(9, 1.0, 5.0))

    def test_zero_horizon_is_point_forecast(self):
        assert peak_forecast_rps(self.m, 8 * HOUR, 0.0) == pytest.approx(1.0)
        assert peak_forecast_rps(self.m, 9 * HOUR, 0.0) == pytest.approx(5.0)

    def test_horizon_end_is_inclusive(self):
        assert peak_forecast_rps(self.m, 8 * HOUR, HOUR) == pytest.approx(5.0)

    def test_spike_just_beyond_horizon_is_not_seen(self):
        assert peak_forecast_rps(self.m, 8 * HOUR, HOUR - 1.0) == pytest.approx(1.0)

    def test_current_slot_counts(self):
        assert peak_forecast_rps(self.m, 9 * HOUR + 1800.0, 600.0) == pytest.approx(5.0)

    def test_after_the_spike(self):
        assert peak_forecast_rps(self.m, 10 * HOUR, 2 * HOUR) == pytest.approx(1.0)

    def test_window_wraps_into_next_week_with_growth(self):
        m = _model(_flat_with(0, 1.0, 7.0), growth=2.0)
        t = WEEK_S - 1800.0
        assert peak_forecast_rps(m, t, 1800.0) == pytest.approx(7.0 * 4.0)
        assert peak_forecast_rps(m, t, 1799.0) == pytest.approx(1.0 * 2.0)

    def test_event_starting_inside_a_slot_is_seen(self):
        ev = KnownEvent("push", 10.5 * HOUR, 600.0, extra_rps=4.0)
        assert peak_forecast_rps(self.m, 10 * HOUR, HOUR, [ev]) == pytest.approx(5.0)
        assert peak_forecast_rps(self.m, 10 * HOUR, HOUR) == pytest.approx(1.0)

    def test_negative_horizon_rejected(self):
        with pytest.raises(ValueError):
            peak_forecast_rps(self.m, 0.0, -1.0)


@pytest.mark.unit
class TestForecastQuality:
    def _actual(self, model: SeasonalModel, k) -> LoadSeries:
        return LoadSeries(HOUR, tuple(model.predict(i * HOUR) * k(i) for i in range(SLOTS)))

    def test_perfect_forecast(self):
        m = _model(_pattern(spike=3.0))
        e = forecast_error(m, self._actual(m, lambda i: 1.0))
        assert e.wape == pytest.approx(0.0) and e.bias == pytest.approx(0.0)
        assert e.under_share == 0.0 and e.slots == SLOTS

    def test_forecast_too_low(self):
        m = _model(_pattern())
        e = forecast_error(m, self._actual(m, lambda i: 2.0))
        assert e.wape == pytest.approx(0.5) and e.bias == pytest.approx(-0.5)
        assert e.under_share == pytest.approx(1.0)

    def test_forecast_too_high(self):
        m = _model(_pattern())
        e = forecast_error(m, self._actual(m, lambda i: 0.5))
        assert e.wape == pytest.approx(1.0) and e.bias == pytest.approx(1.0)
        assert e.under_share == 0.0

    def test_tolerance_decides_under_share(self):
        m = _model(_pattern())
        actual = self._actual(m, lambda i: 1.05)
        assert forecast_error(m, actual, tolerance=0.1).under_share == 0.0
        assert forecast_error(m, actual, tolerance=0.0).under_share == pytest.approx(1.0)

    def test_under_share_is_weighted_by_requests(self):
        m = _model([1.0] * SLOTS)
        values = tuple([1.0] * SLOTS)
        values = tuple(4.0 if i == 0 else 1.0 for i in range(SLOTS))
        e = forecast_error(m, LoadSeries(HOUR, values))
        assert e.under_share == pytest.approx(4.0 / (4.0 + (SLOTS - 1)))

    def test_events_are_part_of_forecast(self):
        m = _model([1.0] * SLOTS)
        ev = KnownEvent("e", 5 * HOUR, HOUR, extra_rps=2.0)
        values = tuple(3.0 if i == 5 else 1.0 for i in range(SLOTS))
        actual = LoadSeries(HOUR, values)
        assert forecast_error(m, actual).under_share > 0.0
        assert forecast_error(m, actual, [ev]).wape == pytest.approx(0.0)

    def test_step_mismatch_rejected(self):
        m = _model(_pattern())
        with pytest.raises(ValueError):
            forecast_error(m, LoadSeries(60.0, tuple([1.0] * 10080)))

    def test_margin_equals_quantile_of_ratio(self):
        m = _model([2.0] * SLOTS)
        values = tuple(2.0 * (1.2 if i < 5 else 0.9) for i in range(SLOTS))
        actual = LoadSeries(HOUR, values)
        assert margin_for_coverage(m, actual, coverage=1.0) == pytest.approx(1.2)
        assert margin_for_coverage(m, actual, coverage=0.5) == 1.0  # ниже единицы не опускается
        q = margin_for_coverage(m, actual, coverage=0.98)
        assert 1.0 < q <= 1.2

    def test_margin_ignores_low_load_slots(self):
        profile = [0.5 if i < 10 else 2.0 for i in range(SLOTS)]
        m = _model(profile)
        values = tuple(p * (3.0 if i < 10 else 1.0) for i, p in enumerate(profile))
        actual = LoadSeries(HOUR, values)
        assert margin_for_coverage(m, actual, coverage=1.0) == pytest.approx(3.0)
        assert margin_for_coverage(m, actual, coverage=1.0, only_above_rps=1.0) == pytest.approx(1.0)

    def test_margin_validation(self):
        m = _model(_pattern())
        actual = LoadSeries(HOUR, tuple(_pattern()))
        with pytest.raises(ValueError):
            margin_for_coverage(m, actual, coverage=0.0)
        with pytest.raises(ValueError):
            margin_for_coverage(m, LoadSeries(60.0, tuple([1.0] * 10080)))


# ---------------------------------------------------------------------------
# Задание 2: упреждение, реплики, warm pool
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestReplicasAndLead:
    def test_replicas_for_rps(self):
        assert replicas_for_rps(5.6, 0.4, 0.7) == 20
        assert replicas_for_rps(1.0, 0.4) == 3
        assert replicas_for_rps(0.0, 0.4, 0.7) == 0
        assert replicas_for_rps(0.01, 0.4, 0.7) == 1

    def test_float_noise_does_not_add_a_replica(self):
        assert replicas_for_rps(1.1, 0.1) == 11
        assert replicas_for_rps(0.6, 0.4, 0.5) == 3

    @pytest.mark.parametrize(
        "args", [(-1.0, 0.4, 0.7), (1.0, 0.0, 0.7), (1.0, 0.4, 0.0), (1.0, 0.4, 1.2), (math.inf, 0.4, 0.7)]
    )
    def test_replicas_validation(self, args):
        with pytest.raises(ValueError):
            replicas_for_rps(*args)

    def test_lead_time(self):
        assert lead_time_s(480.0, 30.0, 60.0) == pytest.approx(570.0)
        assert lead_time_s(480.0, 30.0) == pytest.approx(510.0)
        with pytest.raises(ValueError):
            lead_time_s(-1.0, 30.0)
        with pytest.raises(ValueError):
            lead_time_s(480.0, math.nan)


@pytest.mark.unit
class TestTargetReplicas:
    def setup_method(self):
        self.m = _model(_flat_with(9, 1.4, 5.6))
        self.kw = dict(replica_rps=0.4, target_utilization=0.7)

    def test_sees_spike_one_lead_ahead(self):
        assert target_replicas(self.m, 8 * HOUR, lead_s=HOUR, **self.kw) == 20
        assert target_replicas(self.m, 8 * HOUR, lead_s=HOUR - 1, **self.kw) == 5

    def test_keeps_capacity_through_the_spike(self):
        assert target_replicas(self.m, 9 * HOUR + 600, lead_s=600.0, **self.kw) == 20
        assert target_replicas(self.m, 10 * HOUR, lead_s=600.0, **self.kw) == 5

    def test_margin_scales_the_forecast(self):
        assert target_replicas(self.m, 8 * HOUR, lead_s=HOUR, margin=1.1, **self.kw) == 22

    def test_bounds(self):
        assert target_replicas(self.m, 8 * HOUR, lead_s=HOUR, max_replicas=16, **self.kw) == 16
        assert target_replicas(self.m, 10 * HOUR, lead_s=0.0, min_replicas=8, **self.kw) == 8

    def test_known_event_raises_target(self):
        ev = KnownEvent("push", 12 * HOUR, 1800.0, extra_rps=2.8)
        base = target_replicas(self.m, 11 * HOUR + 1800, lead_s=1800.0, **self.kw)
        with_event = target_replicas(self.m, 11 * HOUR + 1800, lead_s=1800.0, events=[ev], **self.kw)
        assert (base, with_event) == (5, 15)

    def test_validation(self):
        with pytest.raises(ValueError):
            target_replicas(self.m, 0.0, lead_s=0.0, margin=0.0, **self.kw)
        with pytest.raises(ValueError):
            target_replicas(self.m, 0.0, lead_s=0.0, min_replicas=5, max_replicas=4, **self.kw)


@pytest.mark.unit
class TestReplicaSchedule:
    def test_spike_appears_one_lead_early(self):
        m = _model(_flat_with(9, 1.4, 5.6))
        sched = replica_schedule(
            m, duration_s=24 * HOUR, step_s=HOUR, lead_s=2 * HOUR, replica_rps=0.4, target_utilization=0.7
        )
        assert len(sched) == 24
        assert sched[6] == 5 and sched[7] == 20 and sched[8] == 20 and sched[9] == 20
        assert sched[10] == 5

    def test_length_is_rounded_up(self):
        m = _model([1.0] * SLOTS)
        sched = replica_schedule(m, duration_s=2.5 * HOUR, step_s=HOUR, lead_s=0.0, replica_rps=1.0)
        assert sched == (1, 1, 1)

    def test_bounds_and_validation(self):
        m = _model([1.0] * SLOTS)
        sched = replica_schedule(
            m, duration_s=2 * HOUR, step_s=HOUR, lead_s=0.0, replica_rps=0.25, min_replicas=2, max_replicas=3
        )
        assert sched == (3, 3)
        with pytest.raises(ValueError):
            replica_schedule(m, duration_s=0.0, step_s=HOUR, lead_s=0.0, replica_rps=1.0)


@pytest.mark.unit
class TestWarmPoolSize:
    def test_surge_faster_than_cold_start_needs_whole_rise(self):
        assert warm_pool_size(4.0, 150.0, 480.0, 0.4, 0.7) == 15

    def test_ramp_equal_to_cold_start_needs_whole_rise(self):
        assert warm_pool_size(4.0, 480.0, 480.0, 0.4, 0.7) == 15

    def test_slow_ramp_needs_only_what_arrives_during_cold_start(self):
        # за 480 с из 900 приходит 4,0 * 480 / 900 = 2,13 rps -> 7,6 реплики
        assert warm_pool_size(4.0, 900.0, 480.0, 0.4, 0.7) == 8

    def test_no_rise_no_pool(self):
        assert warm_pool_size(0.0, 150.0, 480.0, 0.4) == 0

    def test_instant_jump(self):
        assert warm_pool_size(2.0, 0.0, 480.0, 0.5) == 4

    def test_shorter_cold_start_needs_smaller_pool(self):
        assert warm_pool_size(4.0, 900.0, 240.0, 0.4, 0.7) < warm_pool_size(4.0, 900.0, 480.0, 0.4, 0.7)

    def test_validation(self):
        with pytest.raises(ValueError):
            warm_pool_size(-1.0, 100.0, 480.0, 0.4)
        with pytest.raises(ValueError):
            warm_pool_size(1.0, 100.0, 480.0, 0.0)


@pytest.mark.unit
class TestDecisionLoad:
    def test_reactive_ignores_forecast(self):
        assert decision_load(MODE_REACTIVE, 10.0, 99.0) == 10.0
        assert decision_load(MODE_REACTIVE, None, 99.0) is None

    def test_predictive_ignores_observation(self):
        assert decision_load(MODE_PREDICTIVE, 99.0, 10.0) == 10.0
        assert decision_load(MODE_PREDICTIVE, 99.0, None) is None

    def test_combined_takes_maximum(self):
        assert decision_load(MODE_COMBINED, 10.0, 99.0) == 99.0
        assert decision_load(MODE_COMBINED, 99.0, 10.0) == 99.0

    def test_combined_survives_a_missing_signal(self):
        assert decision_load(MODE_COMBINED, None, 7.0) == 7.0
        assert decision_load(MODE_COMBINED, 7.0, None) == 7.0
        assert decision_load(MODE_COMBINED, None, None) is None

    def test_zero_is_a_real_value(self):
        assert decision_load(MODE_COMBINED, 0.0, None) == 0.0
        assert decision_load(MODE_PREDICTIVE, 5.0, 0.0) == 0.0

    def test_unknown_mode(self):
        with pytest.raises(ValueError):
            decision_load("scheduled", 1.0, 1.0)


def _report(late: float, replica_hours: float) -> WeekReport:
    return WeekReport(
        name="x", arrived=10_000.0, late=late, final_backlog=0.0, peak_wait_s=0.0, peak_replicas=1,
        replica_seconds=replica_hours * 3600.0, warming_seconds=0.0, cold_starts=0, violations=(),
    )


@pytest.mark.unit
class TestExtraCost:
    def test_price_of_a_saved_request(self):
        base, other = _report(1000.0, 100.0), _report(0.0, 110.0)
        assert extra_cost_per_saved_request_rub(base, other, 300.0) == pytest.approx(3.0)

    def test_partial_saving(self):
        base, other = _report(1000.0, 100.0), _report(750.0, 105.0)
        assert extra_cost_per_saved_request_rub(base, other, 300.0) == pytest.approx(6.0)

    def test_nothing_saved_is_none(self):
        assert extra_cost_per_saved_request_rub(_report(10.0, 1.0), _report(10.0, 2.0), 300.0) is None
        assert extra_cost_per_saved_request_rub(_report(10.0, 1.0), _report(20.0, 0.5), 300.0) is None

    def test_cheaper_and_better_is_negative(self):
        base, other = _report(100.0, 50.0), _report(0.0, 40.0)
        assert extra_cost_per_saved_request_rub(base, other, 300.0) == pytest.approx(-30.0)

    def test_negative_price_rejected(self):
        with pytest.raises(ValueError):
            extra_cost_per_saved_request_rub(_report(1.0, 1.0), _report(0.0, 1.0), -1.0)


# ---------------------------------------------------------------------------
# Сценарий недели (нужен выполненный урок 6.1: Autoscaler.decide)
# ---------------------------------------------------------------------------


def _autoscaler_ready() -> bool:
    try:
        d = Autoscaler(AutoscalerConfig(1.0)).decide(0.0, 1.0, ready=1)
    except Exception:
        return False
    return d is not None


needs_autoscaler = pytest.mark.skipif(
    not _autoscaler_ready(), reason="сначала выполните задание 1 урока 6.1: Autoscaler.decide"
)

MONDAY_9 = 9 * HOUR
THURSDAY_14 = 3 * 86400.0 + 14 * HOUR
STEP = 60.0


@pytest.fixture(scope="module")
def week():
    ev = thursday_campaign()
    history = weekly_history(5, events_by_week={4: (ev,)})
    train, test = history.slice_weeks(0, 4), history.slice_weeks(4, 5)
    return dict(ev=ev, train=train, test=test, model=fit_seasonal(train), fleet=week_fleet())


@pytest.fixture(scope="module")
def unknown_event(week):
    f = week["fleet"]
    return compare_strategies(week["test"], f, standard_strategies(f), model=week["model"], step_s=STEP)


@pytest.fixture(scope="module")
def known_event(week, unknown_event):
    f = week["fleet"]
    modelled = [s for s in standard_strategies(f) if s.mode != MODE_REACTIVE]
    known = compare_strategies(week["test"], f, modelled, model=week["model"], events=(week["ev"],), step_s=STEP)
    # реактивные стратегии не пользуются прогнозом: их результат от календаря не зависит
    return {"reactive": unknown_event["reactive"], "reactive+warm": unknown_event["reactive+warm"], **known}


def _in_window(report, lo, hi):
    return [v for v in report.violations if lo <= v.start_s < hi]


@pytest.mark.unit
class TestHistoryAndForecast:
    def test_history_is_deterministic_and_has_a_trend(self):
        a, b = weekly_history(2, seed=5), weekly_history(2, seed=5)
        assert a.values == b.values and a.full_weeks == 2
        assert weekly_history(1, seed=6).values != a.week(0)
        assert sum(a.week(0)) < sum(a.week(1))

    def test_week_forecast_is_accurate(self, week):
        m, test = week["model"], week["test"]
        assert m.growth_per_week == pytest.approx(1.03, abs=0.01)
        err = forecast_error(m, test, (week["ev"],))
        assert err.wape < 0.07
        assert abs(err.bias) < 0.02
        assert err.under_share < 0.08

    def test_monday_spike_is_in_the_forecast(self, week):
        m = week["model"]
        assert m.predict(MONDAY_9 - 600) < 2.2
        assert m.predict(MONDAY_9 + 300) > 5.0
        assert peak_forecast_rps(m, MONDAY_9 - 420, 570.0) > 4.5

    def test_margin_for_the_spike_is_about_ten_percent(self, week):
        margin = margin_for_coverage(week["model"], week["test"], coverage=0.95, only_above_rps=4.0)
        assert 1.0 <= margin <= 1.2

    def test_mean_fit_is_close_to_median_fit_here(self, week):
        a = fit_seasonal(week["train"], statistic=STAT_MEDIAN)
        b = fit_seasonal(week["train"], statistic=STAT_MEAN)
        assert sum(a.profile) == pytest.approx(sum(b.profile), rel=0.01)


@needs_autoscaler
@pytest.mark.unit
class TestWeekComparison:
    def test_reactive_misses_the_monday_spike(self, week, unknown_event):
        r = unknown_event["reactive"]
        monday = _in_window(r, MONDAY_9, MONDAY_9 + 600)
        assert len(monday) == 1
        v = monday[0]
        assert v.end_s - v.start_s >= 600.0  # пока реплики стартуют (8 минут), SLO нарушен
        arrived = sum(week["test"].values[540:570]) * STEP
        assert v.late / arrived > 0.4

    def test_static_warm_pool_fixes_it_for_a_price(self, unknown_event):
        r, w = unknown_event["reactive"], unknown_event["reactive+warm"]
        assert w.late == 0.0 and not w.violations
        assert w.gpu_hours() > 2.5 * r.gpu_hours()

    def test_predictive_fixes_monday_cheaply(self, unknown_event):
        r, w, p = unknown_event["reactive"], unknown_event["reactive+warm"], unknown_event["predictive"]
        assert not _in_window(p, MONDAY_9 - 600, MONDAY_9 + 3600)
        assert p.gpu_hours() < 1.05 * r.gpu_hours()
        assert p.gpu_hours() < 0.5 * w.gpu_hours()

    def test_unknown_event_breaks_predictive_but_not_combined(self, unknown_event):
        r, p, c = (unknown_event[k] for k in ("reactive", "predictive", "combined"))
        thursday = lambda rep: _in_window(rep, THURSDAY_14, THURSDAY_14 + 3600)
        assert thursday(p) and thursday(c) and thursday(r)
        late = lambda rep: sum(v.late for v in thursday(rep))
        assert late(p) > 2 * late(r)
        assert late(c) <= late(r) * 1.01
        assert not _in_window(c, MONDAY_9 - 600, MONDAY_9 + 3600)
        assert c.late < 0.5 * r.late

    def test_known_event_removes_all_violations(self, known_event):
        assert known_event["predictive"].late == 0.0
        assert known_event["combined"].late == 0.0
        assert known_event["reactive"].late > 5000.0

    def test_combined_costs_a_little_more_than_predictive(self, known_event):
        p, c, r = known_event["predictive"], known_event["combined"], known_event["reactive"]
        assert c.gpu_hours() >= p.gpu_hours() * 0.99
        assert c.gpu_hours() < 1.1 * r.gpu_hours()

    def test_price_of_a_saved_request(self, known_event):
        r, w, c = known_event["reactive"], known_event["reactive+warm"], known_event["combined"]
        warm_price = extra_cost_per_saved_request_rub(r, w, 300.0)
        combined_price = extra_cost_per_saved_request_rub(r, c, 300.0)
        assert warm_price is not None and warm_price > 50.0
        assert combined_price is not None and combined_price < 5.0

    def test_lead_shorter_than_cold_start_misses_the_spike(self, week, known_event):
        f, m = week["fleet"], week["model"]
        short = simulate_week(
            week["test"], f, Strategy("p0", MODE_PREDICTIVE, lead_s=0.0), model=m, events=(week["ev"],), step_s=STEP
        )
        assert _in_window(short, MONDAY_9 - 600, MONDAY_9 + 3600)
        full = known_event["predictive"]  # упреждение lead_time_s(480, 30, 60) = 570 с
        assert not full.violations

    def test_standard_strategies_use_the_lead_and_warm_pool_formulas(self, week):
        f = week["fleet"]
        names = [s.name for s in standard_strategies(f)]
        assert names == ["reactive", "reactive+warm", "predictive", "combined"]
        by = {s.name: s for s in standard_strategies(f)}
        assert by["predictive"].lead_s == pytest.approx(lead_time_s(480.0, 30.0, 60.0))
        assert by["reactive+warm"].warm_pool == 15
