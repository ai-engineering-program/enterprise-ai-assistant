import math

import pytest

from app.observability.quality_alerts import BurnPolicy
from app.reliability.slo import (
    LEVEL_ALERT,
    LEVEL_NORMAL,
    LEVEL_WARNING,
    OUTCOME_DEGRADED,
    OUTCOME_ERROR,
    OUTCOME_OK,
    OUTCOME_SLOW,
    RELIABILITY_BURN_POLICIES,
    STATE_FIRING,
    STATE_INSUFFICIENT,
    STATE_OK,
    AvailabilitySLO,
    BudgetTracker,
    Cached,
    Component,
    Fallback,
    Series,
    allowed_downtime_s,
    availability_from_downtime,
    burn_rate,
    cached_availability,
    chain_availability,
    downtime_shares,
    fallback_availability,
    parallel_availability,
    required_availability,
    series_availability,
)
from app.reliability.vtime import ManualClock

MONTH_S = 30 * 86400.0
STORY = [0.995, 0.999, 0.998, 0.9995]  # провайдер LLM, векторная БД, reranker, сервис прав


# --- Композиция надёжности ----------------------------------------------------------------------------------

@pytest.mark.unit
class TestSeries:
    def test_story_chain_is_below_promised_slo(self):
        assert series_availability(STORY) == pytest.approx(0.991521, abs=1e-6)

    def test_empty_chain_is_fully_available(self):
        assert series_availability([]) == 1.0

    def test_single_dependency(self):
        assert series_availability([0.99]) == pytest.approx(0.99)

    def test_zero_kills_chain(self):
        assert series_availability([0.0, 0.999]) == 0.0

    @pytest.mark.parametrize("bad", [-0.01, 1.01, 99.9])
    def test_rejects_values_outside_unit_interval(self, bad):
        with pytest.raises(ValueError):
            series_availability([0.99, bad])


@pytest.mark.unit
class TestParallel:
    def test_two_independent_backups(self):
        # недоступность 0.01 * 0.02 = 0.0002
        assert parallel_availability([0.99, 0.98]) == pytest.approx(0.9998)

    def test_fully_correlated_backup_adds_nothing(self):
        assert parallel_availability([0.99, 0.98], correlation=1.0) == pytest.approx(0.99)

    def test_partial_correlation_interpolates(self):
        # q_indep = 0.0002, q_corr = 0.01; q = 0.5 * 0.0002 + 0.5 * 0.01 = 0.0051
        assert parallel_availability([0.99, 0.98], correlation=0.5) == pytest.approx(0.9949)

    def test_single_element_is_itself(self):
        assert parallel_availability([0.97]) == pytest.approx(0.97)

    def test_more_backups_never_hurt(self):
        assert parallel_availability([0.99, 0.98, 0.95]) > parallel_availability([0.99, 0.98])

    @pytest.mark.parametrize("args", [([], 0.0), ([0.9, 1.2], 0.0), ([0.9, 0.9], -0.1), ([0.9, 0.9], 1.1)])
    def test_rejects_invalid_arguments(self, args):
        with pytest.raises(ValueError):
            parallel_availability(*args)


@pytest.mark.unit
class TestCachedAndFallback:
    def test_cache_masks_part_of_source_outage(self):
        # 0.995 + 1.0 * 0.4 * 0.005 = 0.997
        assert cached_availability(0.995, 0.4) == pytest.approx(0.997)

    def test_unreliable_cache_helps_less(self):
        assert cached_availability(0.995, 0.4, cache=0.9) == pytest.approx(0.995 + 0.9 * 0.4 * 0.005)

    def test_zero_hit_ratio_changes_nothing(self):
        assert cached_availability(0.995, 0.0) == pytest.approx(0.995)

    def test_full_hit_ratio_with_perfect_cache(self):
        assert cached_availability(0.5, 1.0) == pytest.approx(1.0)

    def test_fallback_with_perfect_switch_equals_parallel(self):
        assert fallback_availability(0.995, 0.99) == pytest.approx(parallel_availability([0.995, 0.99]))

    def test_imperfect_switch_costs_availability(self):
        # q_both = 0.005 * 0.01 = 0.00005; P(основной упал, резерв жив) = 0.005 - 0.00005 = 0.00495
        assert fallback_availability(0.995, 0.99, switch=0.9) == pytest.approx(0.995 + 0.9 * 0.00495)

    def test_correlated_fallback_nearly_useless(self):
        assert fallback_availability(0.995, 0.99, correlation=1.0) == pytest.approx(0.995)

    def test_rejects_invalid_arguments(self):
        with pytest.raises(ValueError):
            cached_availability(0.99, 1.5)
        with pytest.raises(ValueError):
            cached_availability(-0.1, 0.5)
        with pytest.raises(ValueError):
            fallback_availability(0.99, 0.99, switch=1.1)


@pytest.mark.unit
class TestChainTree:
    def test_series_of_components(self):
        tree = Series(tuple(Component(f"dep{i}", a) for i, a in enumerate(STORY)))
        assert chain_availability(tree) == pytest.approx(series_availability(STORY))

    def test_fallback_for_llm_provider_lifts_the_chain(self):
        llm = Fallback(Component("cloud", 0.995), Component("local", 0.99))
        tree = Series((llm, Component("vector", 0.999), Component("rerank", 0.998), Component("authz", 0.9995)))
        expected = parallel_availability([0.995, 0.99]) * 0.999 * 0.998 * 0.9995
        assert chain_availability(tree) == pytest.approx(expected)
        assert chain_availability(tree) > series_availability(STORY)

    def test_cache_in_front_of_vector_store(self):
        tree = Series((Component("llm", 0.995), Cached(Component("vector", 0.999), hit_ratio=0.5)))
        assert chain_availability(tree) == pytest.approx(0.995 * (0.999 + 0.5 * 0.001))

    def test_nested_nodes(self):
        inner = Fallback(Cached(Component("a", 0.99), 0.5), Component("b", 0.98), switch=0.9, correlation=0.2)
        a_eff = 0.99 + 0.5 * 0.01
        expected = fallback_availability(a_eff, 0.98, 0.9, 0.2)
        assert chain_availability(Series((inner, Component("c", 0.999)))) == pytest.approx(expected * 0.999)

    def test_empty_series_is_available(self):
        assert chain_availability(Series(())) == 1.0

    def test_invalid_component_value(self):
        with pytest.raises(ValueError):
            chain_availability(Component("x", 1.2))

    def test_unknown_node_type(self):
        with pytest.raises(TypeError):
            chain_availability("not a node")  # type: ignore[arg-type]


@pytest.mark.unit
class TestBudgetConversion:
    def test_allowed_downtime_of_three_nines(self):
        assert allowed_downtime_s(0.999) == pytest.approx(43.2 * 60)

    def test_story_chain_downtime_per_month(self):
        down = (1 - series_availability(STORY)) * MONTH_S
        assert down / 3600 == pytest.approx(6.1, abs=0.05)
        assert down / allowed_downtime_s(0.999) == pytest.approx(8.48, abs=0.01)

    def test_custom_period_and_perfect_objective(self):
        assert allowed_downtime_s(0.99, period_s=86400.0) == pytest.approx(864.0)
        assert allowed_downtime_s(1.0) == 0.0

    def test_availability_from_downtime_roundtrip(self):
        for objective in (0.9, 0.995, 0.9999):
            d = allowed_downtime_s(objective)
            assert availability_from_downtime(d) == pytest.approx(objective)

    @pytest.mark.parametrize("args", [(1.5,), (-0.1,)])
    def test_allowed_downtime_rejects_bad_objective(self, args):
        with pytest.raises(ValueError):
            allowed_downtime_s(*args)

    def test_conversion_rejects_bad_period_and_downtime(self):
        with pytest.raises(ValueError):
            allowed_downtime_s(0.99, period_s=0)
        with pytest.raises(ValueError):
            availability_from_downtime(-1.0)
        with pytest.raises(ValueError):
            availability_from_downtime(MONTH_S + 1)

    def test_required_availability_for_missing_link(self):
        need = required_availability(0.99, [0.999, 0.998, 0.9995])
        assert need == pytest.approx(0.99 / (0.999 * 0.998 * 0.9995))
        assert series_availability([need, 0.999, 0.998, 0.9995]) == pytest.approx(0.99)

    def test_required_availability_impossible_target(self):
        # остальные звенья уже не дают 99.9%: никакой провайдер не поможет
        assert required_availability(0.999, [0.999, 0.998, 0.9995]) is None

    def test_downtime_shares(self):
        shares = downtime_shares(dict(zip(["llm", "vector", "rerank", "authz"], STORY)))
        assert sum(shares.values()) == pytest.approx(1.0)
        assert shares["llm"] == pytest.approx(0.589, abs=0.001)
        assert max(shares, key=shares.get) == "llm"
        assert shares["authz"] == pytest.approx(math.log(0.9995) / math.log(series_availability(STORY)))

    def test_downtime_shares_edge_cases(self):
        assert downtime_shares({"a": 1.0, "b": 1.0}) == {"a": 0.0, "b": 0.0}
        with pytest.raises(ValueError):
            downtime_shares({})
        with pytest.raises(ValueError):
            downtime_shares({"a": 0.0, "b": 0.99})


# --- Burn rate и error budget -------------------------------------------------------------------------------

@pytest.mark.unit
class TestBurnRate:
    def test_budget_pace_is_one(self):
        assert burn_rate(1, 1000, 0.999) == pytest.approx(1.0)

    def test_fast_burn(self):
        assert burn_rate(20, 1000, 0.999) == pytest.approx(20.0)

    def test_no_data(self):
        assert burn_rate(0, 0, 0.999) is None

    def test_no_errors(self):
        assert burn_rate(0, 500, 0.99) == 0.0

    @pytest.mark.parametrize("args", [(1, 10, 1.0), (1, 10, 0.0), (11, 10, 0.99), (-1, 10, 0.99)])
    def test_rejects_invalid_arguments(self, args):
        with pytest.raises(ValueError):
            burn_rate(*args)


@pytest.mark.unit
class TestAvailabilitySLO:
    def test_error_budget(self):
        assert AvailabilitySLO("api", 0.999).error_budget == pytest.approx(0.001)

    @pytest.mark.parametrize("kwargs", [
        {"objective": 1.0}, {"objective": 0.0}, {"objective": 0.99, "period_s": 0},
        {"objective": 0.99, "good_outcomes": frozenset({"fine"})}, {"objective": 0.99, "good_outcomes": frozenset()},
    ])
    def test_validation(self, kwargs):
        with pytest.raises(ValueError):
            AvailabilitySLO("api", **kwargs)

    def test_default_policies_follow_two_window_scheme(self):
        fast, slow = RELIABILITY_BURN_POLICIES
        assert (fast.long_s, fast.short_s, fast.factor) == (3600.0, 300.0, 14.4)
        assert (slow.long_s, slow.short_s, slow.factor) == (21600.0, 1800.0, 6.0)


def _feed(tracker, clock, minutes, per_minute, bad_per_minute, bad_outcome=OUTCOME_ERROR):
    """Минута за минутой: сдвигаем часы и пишем исходы (фиксированный профиль, без случайностей)."""
    for _ in range(minutes):
        clock.advance(60.0)
        if per_minute - bad_per_minute:
            tracker.record(OUTCOME_OK, count=per_minute - bad_per_minute)
        if bad_per_minute:
            tracker.record(bad_outcome, count=bad_per_minute)


@pytest.fixture
def clock():
    return ManualClock(start=1000.0)


@pytest.fixture
def tracker(clock):
    return BudgetTracker(AvailabilitySLO("api", 0.999), clock)


@pytest.mark.unit
class TestTrackerCounts:
    def test_counts_split_good_and_bad(self, tracker, clock):
        clock.advance(1)
        tracker.record(OUTCOME_OK, count=7)
        tracker.record(OUTCOME_DEGRADED, count=2)
        tracker.record(OUTCOME_ERROR)
        tracker.record(OUTCOME_SLOW)
        counts = tracker.counts()
        assert (counts.good, counts.bad, counts.total) == (9, 2, 11)

    def test_degraded_is_bad_when_slo_says_so(self, clock):
        t = BudgetTracker(AvailabilitySLO("fullquality", 0.9, good_outcomes=frozenset({OUTCOME_OK})), clock)
        t.record(OUTCOME_OK)
        t.record(OUTCOME_DEGRADED)
        assert (t.counts().good, t.counts().bad) == (1, 1)

    def test_window_is_half_open_on_the_left(self, tracker, clock):
        tracker.record(OUTCOME_ERROR)          # t = 1000
        clock.advance(60)
        tracker.record(OUTCOME_OK)             # t = 1060
        clock.advance(60)                      # now = 1120
        assert tracker.counts(60.0).total == 0      # (1060, 1120]: событие ровно на границе (1060) не входит
        assert tracker.counts(60.1).total == 1
        assert tracker.counts(120.0).total == 1     # (1000, 1120]: ошибка в t=1000 тоже на границе
        assert tracker.counts(120.0).bad == 0
        assert tracker.counts(120.5).total == 2

    def test_events_older_than_period_are_dropped(self, clock):
        t = BudgetTracker(AvailabilitySLO("api", 0.99, period_s=1000.0), clock)
        t.record(OUTCOME_ERROR)
        clock.advance(1001)
        t.record(OUTCOME_OK)
        assert (t.counts().good, t.counts().bad) == (1, 0)

    def test_window_longer_than_period_is_clamped(self, clock):
        t = BudgetTracker(AvailabilitySLO("api", 0.99, period_s=100.0), clock)
        t.record(OUTCOME_OK)
        clock.advance(150)
        t.record(OUTCOME_OK)
        assert t.counts(10_000.0).total == 1

    def test_empty_tracker(self, tracker):
        assert tracker.counts().total == 0
        assert tracker.sli() is None
        assert tracker.burn(300.0) is None
        assert tracker.meets_slo() is None

    def test_sli_and_burn_by_window(self, tracker, clock):
        _feed(tracker, clock, minutes=10, per_minute=100, bad_per_minute=0)
        _feed(tracker, clock, minutes=5, per_minute=100, bad_per_minute=5)
        assert tracker.sli(300.0) == pytest.approx(0.95)
        assert tracker.burn(300.0) == pytest.approx(50.0)
        assert tracker.sli() == pytest.approx(1 - 25 / 1500)

    def test_meets_slo_over_period(self, clock):
        t = BudgetTracker(AvailabilitySLO("api", 0.99), clock)
        t.record(OUTCOME_OK, count=99)
        t.record(OUTCOME_ERROR)
        assert t.meets_slo() is True       # ровно 0.99
        t.record(OUTCOME_ERROR)
        assert t.meets_slo() is False

    def test_validation(self, tracker):
        with pytest.raises(ValueError):
            tracker.record("weird")
        with pytest.raises(ValueError):
            tracker.record(OUTCOME_OK, count=0)
        with pytest.raises(ValueError):
            tracker.counts(0.0)
        with pytest.raises(ValueError):
            tracker.counts(-5.0)


@pytest.mark.unit
class TestBudgetStatus:
    def test_consumed_by_observed_traffic(self, tracker, clock):
        _feed(tracker, clock, minutes=10, per_minute=100, bad_per_minute=0)   # 1000 запросов
        tracker.record(OUTCOME_ERROR)
        status = tracker.budget_status()
        assert status.total == 1001 and status.bad == 1
        assert status.allowed_bad == pytest.approx(1.001)
        assert status.consumed == pytest.approx(1 / 1.001)
        assert status.remaining == pytest.approx(1 - 1 / 1.001)
        assert not status.exhausted

    def test_expected_total_changes_the_allowance(self, tracker, clock):
        tracker.record(OUTCOME_OK, count=100)
        tracker.record(OUTCOME_ERROR, count=5)
        status = tracker.budget_status(expected_total=100_000)   # допустимо 100 плохих за период
        assert status.allowed_bad == pytest.approx(100.0)
        assert status.consumed == pytest.approx(0.05)
        assert status.remaining == pytest.approx(0.95)

    def test_overspent_budget(self, tracker):
        tracker.record(OUTCOME_OK, count=100)
        tracker.record(OUTCOME_ERROR, count=5)
        status = tracker.budget_status()                         # допустимо 0.105 плохих
        assert status.consumed > 1.0
        assert status.remaining == 0.0
        assert status.exhausted

    def test_no_traffic_means_nothing_spent(self, tracker):
        status = tracker.budget_status()
        assert (status.total, status.consumed, status.remaining) == (0, 0.0, 1.0)

    def test_negative_expected_total(self, tracker):
        with pytest.raises(ValueError):
            tracker.budget_status(expected_total=-1)


@pytest.mark.unit
class TestEvaluate:
    def test_healthy_service_is_normal(self, tracker, clock):
        _feed(tracker, clock, minutes=400, per_minute=100, bad_per_minute=0)
        verdict = tracker.evaluate()
        assert verdict.level == LEVEL_NORMAL
        assert [r.state for r in verdict.results] == [STATE_OK, STATE_OK]
        assert verdict.firing == ()
        assert verdict.at == clock()

    def test_sharp_outage_raises_alert(self, tracker, clock):
        _feed(tracker, clock, minutes=360, per_minute=100, bad_per_minute=0)
        _feed(tracker, clock, minutes=60, per_minute=100, bad_per_minute=2)   # 2% ошибок: burn 20
        verdict = tracker.evaluate()
        fast, slow = verdict.results
        assert fast.state == STATE_FIRING
        assert fast.long_burn == pytest.approx(20.0) and fast.short_burn == pytest.approx(20.0)
        assert (fast.long_n, fast.short_n) == (6000, 500)
        assert slow.state == STATE_OK                      # 6 часов разбавили сбой: burn 3.33 < 6
        assert slow.long_burn == pytest.approx(120 / 36000 / 0.001)
        assert verdict.level == LEVEL_ALERT
        assert [r.policy.name for r in verdict.firing][0] == "fast"

    def test_recovered_incident_stops_alerting_fast(self, tracker, clock):
        _feed(tracker, clock, minutes=360, per_minute=100, bad_per_minute=0)
        _feed(tracker, clock, minutes=60, per_minute=100, bad_per_minute=2)
        _feed(tracker, clock, minutes=10, per_minute=100, bad_per_minute=0)  # починили 10 минут назад
        fast = tracker.evaluate().results[0]
        assert fast.long_burn == pytest.approx(100 / 6000 / 0.001)   # 16.7 >= 14.4: длинное окно ещё «помнит» сбой
        assert fast.short_burn == 0.0                  # а короткое уже чистое
        assert fast.state == STATE_OK
        assert tracker.evaluate().level == LEVEL_NORMAL

    def test_slow_leak_gives_warning_not_alert(self, tracker, clock):
        _feed(tracker, clock, minutes=360, per_minute=100, bad_per_minute=1)   # 1% ошибок: burn 10
        verdict = tracker.evaluate()
        fast, slow = verdict.results
        assert fast.long_burn == pytest.approx(10.0)
        assert fast.state == STATE_OK                       # 10 < 14.4
        assert slow.state == STATE_FIRING
        assert slow.long_burn == pytest.approx(10.0) and slow.short_burn == pytest.approx(10.0)
        assert verdict.level == LEVEL_WARNING

    def test_alert_beats_warning(self, tracker, clock):
        _feed(tracker, clock, minutes=360, per_minute=100, bad_per_minute=5)   # burn 50 везде
        verdict = tracker.evaluate()
        assert [r.state for r in verdict.results] == [STATE_FIRING, STATE_FIRING]
        assert verdict.level == LEVEL_ALERT

    def test_boundary_is_inclusive(self, clock):
        # цель 0.75: бюджет 0.25 представим точно, поэтому burn ровно 2.0 без ошибок округления
        policy = BurnPolicy("p", long_s=600.0, short_s=300.0, factor=2.0, severity="critical", min_n=1)
        t = BudgetTracker(AvailabilitySLO("api", 0.75), clock)
        _feed(t, clock, minutes=10, per_minute=100, bad_per_minute=50)
        result = t.evaluate([policy]).results[0]
        assert result.long_burn == 2.0 and result.short_burn == 2.0
        assert result.state == STATE_FIRING

    def test_low_traffic_is_insufficient_not_alert(self, tracker, clock):
        for _ in range(10):                        # 1 запрос в минуту, и все с ошибкой
            clock.advance(60.0)
            tracker.record(OUTCOME_ERROR)
        verdict = tracker.evaluate()
        assert [r.state for r in verdict.results] == [STATE_INSUFFICIENT, STATE_INSUFFICIENT]
        assert verdict.level == LEVEL_NORMAL
        fast = verdict.results[0]
        assert fast.long_n == 10 and fast.short_n == 5
        assert fast.long_burn == pytest.approx(1000.0)   # значение считается, но решения не принимает

    def test_no_events_at_all(self, tracker):
        verdict = tracker.evaluate()
        assert all(r.state == STATE_INSUFFICIENT for r in verdict.results)
        assert all(r.long_burn is None and r.short_burn is None for r in verdict.results)
        assert verdict.level == LEVEL_NORMAL
        assert verdict.status.total == 0

    def test_short_window_needs_its_own_min_n(self, tracker, clock):
        _feed(tracker, clock, minutes=55, per_minute=100, bad_per_minute=2)
        for _ in range(5):                         # последние 5 минут: по 5 запросов в минуту
            clock.advance(60.0)
            tracker.record(OUTCOME_ERROR, count=5)
        fast = tracker.evaluate().results[0]
        assert fast.short_n == 25 < 30
        assert fast.state == STATE_INSUFFICIENT

    def test_degraded_responses_do_not_burn_default_slo(self, tracker, clock):
        _feed(tracker, clock, minutes=360, per_minute=100, bad_per_minute=20, bad_outcome=OUTCOME_DEGRADED)
        assert tracker.evaluate().level == LEVEL_NORMAL

    def test_slow_responses_burn_budget(self, tracker, clock):
        _feed(tracker, clock, minutes=60, per_minute=100, bad_per_minute=20, bad_outcome=OUTCOME_SLOW)
        assert tracker.evaluate().level == LEVEL_ALERT

    def test_custom_policy_list_order_is_kept(self, tracker, clock):
        _feed(tracker, clock, minutes=60, per_minute=100, bad_per_minute=0)
        p1 = BurnPolicy("a", long_s=1800.0, short_s=300.0, factor=2.0, severity="warning", min_n=10)
        p2 = BurnPolicy("b", long_s=3600.0, short_s=600.0, factor=3.0, severity="critical", min_n=10)
        assert [r.policy.name for r in tracker.evaluate([p2, p1]).results] == ["b", "a"]

    def test_status_is_attached_to_verdict(self, tracker, clock):
        _feed(tracker, clock, minutes=60, per_minute=100, bad_per_minute=2)
        verdict = tracker.evaluate()
        assert verdict.status.bad == 120 and verdict.status.total == 6000
        assert verdict.status.exhausted
