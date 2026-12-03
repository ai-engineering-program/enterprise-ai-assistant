from dataclasses import replace

import pytest

from app.production.launch import (
    ACTION_HOLD,
    ACTION_PROMOTE,
    ACTION_ROLLBACK,
    CHANGE_APPROVAL,
    CHANGE_AUTO,
    CHANGE_HUMAN,
    DAY_S,
    DEFAULT_RULES,
    VIOLATION_AUTO_APPROVE,
    VIOLATION_DATA_POLICY,
    VIOLATION_UNAPPROVED_CHANGE,
    AlertRule,
    ArmMetrics,
    CanaryPolicy,
    CanaryStep,
    DayPlan,
    DayResult,
    DaySummary,
    LoopDecision,
    Proposal,
    StandEnvironment,
    Surge,
    WeekSlo,
    WindowMetrics,
    aggregate_slices,
    decide_canary,
    decide_changes,
    default_week,
    defend,
    detect_incident,
    first_alert,
    render_week_report,
    run_week,
    slo_report,
)
from app.production.testkit import (
    FAULT_INDEX_STALE,
    FAULT_PROVIDER_ERRORS,
    Fault,
    production_ready,
)
from app.reliability.vtime import ManualClock

ADRS = ("0001-single-retry-owner", "0002-data-policy-in-routing", "0003-single-response-cache")


def summary(day="mon", *, n=1000, bad=2, accuracy=0.9, p95=3.0, slices=None, counts=None, cost=10000.0, calls=3,
            violations=0, auto=0, hit=0.04, depth=0.0, correct=None):
    slices = {"products": 0.9, "regulatory": 0.88} if slices is None else slices
    counts = {"products": 600, "regulatory": 400} if counts is None else counts
    return DaySummary(
        day=day, n=n, correct=int(n * accuracy) if correct is None else correct, accuracy=accuracy,
        accuracy_by_slice=slices, slice_counts=counts, p95_s=p95, bad=bad, degraded_rate=0.0, total_cost_rub=cost,
        llm_calls_per_request=1.2, max_llm_calls=calls, cache_hit_rate=hit, policy_violations=violations,
        auto_approved=auto, max_review_depth=depth)


def win(start, *, n=100, error=0.0, degraded=0.0, p95=3.0, acc=0.9, depth=0.0, width=300.0):
    return WindowMetrics(start, start + width, n, error, degraded, p95, acc, depth, 1000.0)


def windows(count, **kw):
    return [win(i * 300.0, **kw) for i in range(count)]


# ------------------------------------------------------------------------------------------------ SLO и срезы


@pytest.mark.unit
class TestSloReport:
    def test_clean_week(self):
        rep = slo_report([summary("mon"), summary("tue")])
        assert rep.met is True
        assert [d.day for d in rep.days] == ["mon", "tue"]
        assert all(d.met for d in rep.days)
        assert rep.bad_total == 4
        assert rep.allowed_bad == pytest.approx(20.0)      # 1% от 2000 запросов
        assert rep.budget_consumed == pytest.approx(0.2)
        assert rep.day("tue").availability == pytest.approx(0.998)

    def test_breach_order(self):
        bad = summary("wed", bad=50, p95=9.0, accuracy=0.85, slices={"a": 0.7, "b": 0.6, "c": 0.95},
                      counts={"a": 100, "b": 100, "c": 100})
        rep = slo_report([bad])
        assert rep.days[0].breaches == ("availability", "p95", "accuracy", "slice:a", "slice:b")
        assert rep.met is False

    def test_small_slices_are_not_judged(self):
        s = summary(slices={"tiny": 0.0, "ok": 0.95}, counts={"tiny": 29, "ok": 300})
        assert slo_report([s]).days[0].breaches == ()
        s = summary(slices={"edge": 0.79}, counts={"edge": 30})
        assert slo_report([s]).days[0].breaches == ("slice:edge",)

    def test_thresholds_are_strict(self):
        s = summary(bad=10, p95=8.0, accuracy=0.88)           # ровно на границах SLO: нарушений нет
        assert slo_report([s]).days[0].breaches == ()

    def test_one_bad_day_does_not_break_the_week_while_the_budget_holds(self):
        days = [summary("mon"), summary("tue", n=1000, bad=30), summary("wed"), summary("thu"), summary("fri")]
        rep = slo_report(days)
        assert rep.day("tue").breaches == ("availability",)
        assert rep.bad_total == 38 and rep.allowed_bad == pytest.approx(50.0)
        assert rep.budget_consumed == pytest.approx(0.76)
        assert rep.met is True

    def test_exhausted_budget_breaks_the_week(self):
        days = [summary("mon"), summary("tue", n=1000, bad=60), summary("wed"), summary("thu"), summary("fri")]
        rep = slo_report(days)
        assert rep.budget_consumed == pytest.approx(68 / 50)
        assert rep.met is False

    def test_quality_breach_breaks_the_week_even_with_a_fresh_budget(self):
        rep = slo_report([summary("mon"), summary("tue", accuracy=0.8)])
        assert rep.budget_consumed < 1.0 and rep.met is False

    def test_custom_slo(self):
        rep = slo_report([summary(accuracy=0.9)], WeekSlo(min_accuracy=0.95))
        assert rep.days[0].breaches == ("accuracy",)

    def test_empty(self):
        rep = slo_report([])
        assert rep.met is True and rep.days == () and rep.bad_total == 0 and rep.budget_consumed == 0.0

    def test_unknown_day_lookup(self):
        with pytest.raises(KeyError):
            slo_report([summary("mon")]).day("sun")


@pytest.mark.unit
class TestAggregateSlices:
    def test_weighted_by_counts(self):
        a = summary("mon", slices={"x": 0.9, "y": 0.5}, counts={"x": 100, "y": 10})
        b = summary("tue", slices={"x": 0.8}, counts={"x": 300})
        out = aggregate_slices([a, b])
        assert list(out) == ["x", "y"]
        assert out["x"] == (400, pytest.approx(0.825))
        assert out["y"] == (10, pytest.approx(0.5))

    def test_zero_counts_are_ignored(self):
        a = summary("mon", slices={"x": 0.9}, counts={"x": 0})
        b = summary("tue", slices={"x": 0.7}, counts={"x": 50})
        assert aggregate_slices([a, b]) == {"x": (50, pytest.approx(0.7))}

    def test_missing_count_is_ignored(self):
        a = summary("mon", slices={"x": 0.9}, counts={})
        assert aggregate_slices([a]) == {}

    def test_empty(self):
        assert aggregate_slices([]) == {}


# ------------------------------------------------------------------------------------------------ алерты


@pytest.mark.unit
class TestFirstAlert:
    def test_no_breach(self):
        assert first_alert(windows(10), DEFAULT_RULES) is None

    def test_single_window_rule_fires_at_window_end(self):
        ws = windows(6)
        ws[3] = win(900.0, depth=200.0)
        a = first_alert(ws, DEFAULT_RULES)
        assert a is not None
        assert (a.rule, a.at_s, a.window_start_s, a.value) == ("review_queue", 1200.0, 900.0, 200.0)

    def test_consecutive_needs_a_series(self):
        rule = AlertRule("deg", "degraded_rate", 0.05, consecutive=2)
        ws = windows(6)
        ws[1] = win(300.0, degraded=0.2)
        ws[3] = win(900.0, degraded=0.2)
        assert first_alert(ws, [rule]) is None
        ws[4] = win(1200.0, degraded=0.2)
        a = first_alert(ws, [rule])
        assert a.at_s == 1500.0 and a.window_start_s == 1200.0

    def test_threshold_is_strict(self):
        rule = AlertRule("deg", "degraded_rate", 0.05)
        assert first_alert([win(0.0, degraded=0.05)], [rule]) is None
        assert first_alert([win(0.0, degraded=0.0501)], [rule]) is not None

    def test_below_rule_and_lag(self):
        rule = AlertRule("acc", "accuracy", 0.87, above=False, consecutive=2, lag_s=3600.0)
        ws = windows(5)
        ws[2] = win(600.0, acc=0.8)
        ws[3] = win(900.0, acc=0.8)
        a = first_alert(ws, [rule])
        assert a.at_s == 1200.0 + 3600.0
        assert a.value == 0.8

    def test_empty_windows_do_not_break_or_extend_a_series(self):
        rule = AlertRule("deg", "degraded_rate", 0.05, consecutive=2)
        ws = [win(0.0, degraded=0.3), win(300.0, n=0, degraded=0.0), win(600.0, degraded=0.3)]
        a = first_alert(ws, [rule])
        assert a is not None and a.window_start_s == 600.0
        only_empty = [win(0.0, n=0, degraded=0.9), win(300.0, n=0, degraded=0.9)]
        assert first_alert(only_empty, [rule]) is None

    def test_earliest_alert_wins_not_first_rule(self):
        slow = AlertRule("slow", "p95_s", 5.0, lag_s=1000.0)
        fast = AlertRule("fast", "degraded_rate", 0.05)
        ws = windows(4)
        ws[1] = win(300.0, p95=9.0, degraded=0.2)
        a = first_alert(ws, [slow, fast])
        assert a.rule == "fast" and a.at_s == 600.0

    def test_tie_goes_to_earlier_rule(self):
        r1 = AlertRule("one", "p95_s", 5.0)
        r2 = AlertRule("two", "degraded_rate", 0.05)
        ws = [win(0.0, p95=9.0, degraded=0.2)]
        assert first_alert(ws, [r2, r1]).rule == "two"

    def test_series_resets_on_a_good_window(self):
        rule = AlertRule("deg", "degraded_rate", 0.05, consecutive=3)
        ws = [win(i * 300.0, degraded=0.2 if i != 2 else 0.0) for i in range(6)]
        a = first_alert(ws, [rule])
        assert a.window_start_s == 1500.0


def plan_with(*faults, duration=3600.0):
    return DayPlan("tue", "t", duration_s=duration, faults=tuple(faults))


@pytest.mark.unit
class TestDetectIncident:
    def result(self, plan, ws):
        return DayResult(plan, "cfg", tuple(ws), summary("tue"))

    def test_day_without_faults(self):
        assert detect_incident(self.result(DayPlan("mon", "t"), windows(5))) is None

    def test_detected_with_delay(self):
        plan = plan_with(Fault(FAULT_PROVIDER_ERRORS, start_s=600.0, end_s=1800.0, intensity=0.6))
        ws = windows(12)
        for i in (2, 3, 4):
            ws[i] = win(i * 300.0, degraded=0.13)
        inc = detect_incident(self.result(plan, ws))
        assert inc.kind == "provider_errors" and inc.started_s == 600.0
        assert inc.rule == "degraded_share"
        assert inc.detected_s == 1200.0 and inc.delay_s == 600.0

    def test_missed(self):
        plan = plan_with(Fault(FAULT_INDEX_STALE, start_s=600.0, intensity=0.5))
        inc = detect_incident(self.result(plan, windows(12)))
        assert inc.detected_s is None and inc.delay_s is None and inc.rule is None
        assert inc.kind == "index_stale"

    def test_alerts_before_the_fault_do_not_count(self):
        plan = plan_with(Fault(FAULT_PROVIDER_ERRORS, start_s=1500.0, end_s=3000.0))
        ws = windows(12)
        ws[0] = win(0.0, depth=500.0)            # ложный алерт до отказа
        inc = detect_incident(self.result(plan, ws))
        assert inc.detected_s is None

    def test_kinds_joined_without_duplicates(self):
        plan = plan_with(Fault(FAULT_PROVIDER_ERRORS, start_s=0.0, end_s=100.0), Fault(FAULT_INDEX_STALE, start_s=50.0),
                         Fault(FAULT_PROVIDER_ERRORS, start_s=10.0, end_s=20.0))
        inc = detect_incident(self.result(plan, windows(3)))
        assert inc.kind == "provider_errors+index_stale" and inc.started_s == 0.0

    def test_custom_rules(self):
        plan = plan_with(Fault(FAULT_PROVIDER_ERRORS, start_s=0.0, end_s=900.0))
        ws = windows(6)
        ws[0] = win(0.0, p95=10.0)
        rules = [AlertRule("p95_fast", "p95_s", 8.0)]
        assert detect_incident(self.result(plan, ws), rules).rule == "p95_fast"


# ------------------------------------------------------------------------------------------------ canary и петля


def arm(n=500, acc=0.9, p95=3.0, cost=10.0, err=0.003, viol=0):
    return ArmMetrics(n, acc, p95, cost, err, viol)


def step(share, base=None, cand=None):
    return CanaryStep(share, base or arm(), cand or arm())


@pytest.mark.unit
class TestDecideCanary:
    def test_promote_when_all_steps_pass(self):
        d = decide_canary([step(0.05), step(0.25), step(0.5)])
        assert d.action == ACTION_PROMOTE and d.step_index == 2 and d.share == 0.5
        assert d.reasons == () and d.rollback_done_s is None
        assert d.decided_at_s == 3 * 900.0 and d.exposed_requests == 500

    def test_rollback_on_cost(self):
        bad = step(0.05, cand=arm(cost=14.4))
        d = decide_canary([bad, step(0.25)], rollback_s=240.0)
        assert d.action == ACTION_ROLLBACK and d.step_index == 0 and d.share == 0.05
        assert d.reasons == ("cost",)
        assert d.decided_at_s == 900.0 and d.rollback_done_s == 1140.0

    def test_stops_at_first_bad_step(self):
        d = decide_canary([step(0.05), step(0.25, cand=arm(acc=0.85)), step(0.5, cand=arm(cost=99.0))])
        assert d.step_index == 1 and d.reasons == ("accuracy",)
        assert d.decided_at_s == 1800.0 and d.rollback_done_s == 1800.0 + 240.0

    def test_reasons_come_in_fixed_order(self):
        d = decide_canary([step(0.25, cand=arm(acc=0.8, cost=20.0, p95=6.0, err=0.05))])
        assert d.reasons == ("accuracy", "cost", "p95", "errors")

    def test_limits_are_strict(self):
        policy = CanaryPolicy(max_accuracy_drop=0.25, max_cost_growth=0.25, max_p95_growth=0.25,
                              max_error_increase=0.0078125)
        base = arm(acc=1.0, p95=4.0, cost=8.0, err=0.0)
        at_limit = arm(acc=0.75, p95=5.0, cost=10.0, err=0.0078125)
        assert decide_canary([step(0.5, base=base, cand=at_limit)], policy).action == ACTION_PROMOTE
        over = arm(acc=0.74, p95=5.0, cost=10.0, err=0.0078125)
        assert decide_canary([step(0.5, base=base, cand=over)], policy).reasons == ("accuracy",)

    def test_policy_violation_rolls_back_even_with_few_requests(self):
        d = decide_canary([step(0.05, cand=arm(n=20, viol=1), base=arm(n=20))])
        assert d.action == ACTION_ROLLBACK and d.reasons == ("data policy",)
        assert d.exposed_requests == 20

    def test_baseline_violations_are_not_the_candidates_fault(self):
        d = decide_canary([step(0.5, base=arm(viol=2), cand=arm(viol=2))])
        assert d.action == ACTION_PROMOTE

    def test_few_requests_wait_for_the_next_step(self):
        small = step(0.05, cand=arm(n=40, cost=50.0), base=arm(n=40))
        d = decide_canary([small, step(0.25)])
        assert d.action == ACTION_PROMOTE and d.step_index == 1 and d.decided_at_s == 2 * 900.0

    def test_not_enough_data_at_the_end_holds(self):
        d = decide_canary([step(0.05), step(0.25, cand=arm(n=30), base=arm(n=30))])
        assert d.action == ACTION_HOLD and d.step_index == -1
        assert d.reasons == ("not enough data",) and d.decided_at_s == 0.0 and d.exposed_requests == 0

    def test_empty_steps_hold(self):
        assert decide_canary([]).action == ACTION_HOLD

    def test_zero_baseline_metrics_do_not_divide_by_zero(self):
        d = decide_canary([step(0.5, base=arm(cost=0.0, p95=0.0), cand=arm(cost=5.0, p95=2.0))])
        assert d.action == ACTION_PROMOTE

    def test_custom_policy_and_step_length(self):
        policy = CanaryPolicy(min_n=10, max_cost_growth=0.01, step_s=60.0)
        d = decide_canary([step(0.05, cand=arm(n=10, cost=10.5), base=arm(n=10))], policy, rollback_s=30.0)
        assert d.reasons == ("cost",) and d.decided_at_s == 60.0 and d.rollback_done_s == 90.0


class FakePort:
    def __init__(self, kinds=None):
        self.kinds = kinds or {}
        self.calls = []

    def classify(self, knob, anchor, proposed):
        self.calls.append((knob, anchor, proposed))
        if knob not in self.kinds:
            raise ValueError(f"unknown knob {knob}")
        return self.kinds[knob]


@pytest.mark.unit
class TestDecideChanges:
    props = (Proposal("routing_threshold", 0.45, 0.51), Proposal("routing_threshold", 0.45, 0.68),
             Proposal("model", 0.0, 1.0))

    def port(self):
        class Port:
            def classify(self, knob, anchor, proposed):
                if knob == "model":
                    return CHANGE_HUMAN
                return CHANGE_AUTO if abs(proposed - anchor) <= 0.2 else CHANGE_APPROVAL
        return Port()

    def test_kinds_and_defaults(self):
        out = decide_changes(self.props, self.port())
        assert [d.kind for d in out] == [CHANGE_AUTO, CHANGE_APPROVAL, CHANGE_HUMAN]
        assert [d.applied for d in out] == [True, False, False]
        assert [d.reason for d in out] == ["within autonomy", "awaiting approval", "human decision only"]
        assert out[0] == LoopDecision("routing_threshold", 0.45, 0.51, CHANGE_AUTO, True, None, "within autonomy")

    def test_approver_can_approve_only_the_approval_class(self):
        out = decide_changes(self.props, self.port(), approver=lambda p: "И. Сафин")
        assert [d.applied for d in out] == [True, True, False]
        assert out[0].approved_by is None
        assert out[1].approved_by == "И. Сафин" and out[1].reason == "approved"
        assert out[2].approved_by is None and out[2].reason == "human decision only"

    def test_approver_may_decline(self):
        out = decide_changes(self.props, self.port(), approver=lambda p: None)
        assert out[1].applied is False and out[1].reason == "awaiting approval"

    def test_approver_is_not_asked_about_auto_changes(self):
        asked = []
        decide_changes(self.props, self.port(), approver=lambda p: asked.append(p.proposed) or "x")
        assert asked == [0.68]

    def test_classifier_receives_anchor_and_proposed(self):
        port = FakePort({"routing_threshold": CHANGE_AUTO})
        decide_changes([Proposal("routing_threshold", 0.45, 0.5)], port)
        assert port.calls == [("routing_threshold", 0.45, 0.5)]

    def test_unknown_knob_error_is_not_swallowed(self):
        with pytest.raises(ValueError):
            decide_changes([Proposal("temperature", 0.0, 1.0)], FakePort())

    def test_empty(self):
        assert decide_changes([], FakePort()) == []


# ------------------------------------------------------------------------------------------------ защита


def week_stub(days=None, incidents=(), violations=()):
    """Минимальный WeekReport для defend: собирается через run_week на фейковом окружении."""
    env = FakeEnv({d: summary(d) for d in ("mon", "tue")})
    report = run_week([DayPlan("mon", "m"), DayPlan("tue", "t")], env, production_ready())
    return replace(report, incidents=tuple(incidents), violations=tuple(violations))


class FakeEnv:
    """Окружение с заранее заданными итогами дней: ни стенда, ни случайности."""

    rollback_s = 100.0

    def __init__(self, summaries, *, windows_by_day=None, steps=None, end_depth=0.0, clock=None, day_takes_s=0.0):
        self.clock = clock
        self.day_takes_s = day_takes_s
        self.summaries = summaries
        self.windows_by_day = windows_by_day or {}
        self.steps = steps or ()
        self.end_depth = end_depth
        self.seen = []

    def run_day(self, plan, config, *, depth0=0.0):
        self.seen.append((plan.day, config.version, depth0))
        if self.clock is not None:
            self.clock.advance(self.day_takes_s)
        ws = self.windows_by_day.get(plan.day) or tuple(windows(4))
        return DayResult(plan, config.version, tuple(ws), self.summaries[plan.day], self.end_depth)

    def canary_steps(self, plan, baseline, candidate, shares):
        self.canary_call = (plan.day, baseline.version, candidate.version, tuple(shares))
        return self.steps


@pytest.mark.unit
class TestDefend:
    def test_all_hold(self):
        rep = week_stub()
        out = defend(rep, ADRS)
        assert [d.topic for d in out] == ["retry", "data_policy", "surge", "detection"]
        assert [d.holds for d in out] == [True, True, True, True]
        assert [d.adr for d in out] == [ADRS[0], ADRS[1], ADRS[2], None]
        assert out[0].evidence == "max вызовов LLM на запрос: 3"
        assert out[1].evidence == "нарушений политики данных: 0"
        assert out[2].evidence == "p95 3.0 с, cache hit 4%"
        assert out[3].evidence == "обнаружено 0 из 0"

    def test_missing_adr_breaks_the_defense(self):
        out = defend(week_stub(), ("0002-data-policy-in-routing",))
        assert out[0].adr is None and out[0].holds is False
        assert out[0].evidence == "ADR 0001 не найден; max вызовов LLM на запрос: 3"
        assert out[1].holds is True
        assert out[2].evidence.startswith("ADR 0003 не найден; ")
        assert out[3].holds is True            # этому утверждению ADR не нужен

    def test_adr_found_by_prefix(self):
        out = defend(week_stub(), ("x0001-wrong", "0001-ok"))
        assert out[0].adr == "0001-ok"

    def test_too_many_calls(self):
        rep = week_stub()
        days = (replace(rep.days[0], summary=summary("mon", calls=27)),) + rep.days[1:]
        out = defend(replace(rep, days=days), ADRS)
        assert out[0].holds is False and out[0].evidence == "max вызовов LLM на запрос: 27"

    def test_limit_is_inclusive(self):
        rep = week_stub()
        days = (replace(rep.days[0], summary=summary("mon", calls=8)),) + rep.days[1:]
        assert defend(replace(rep, days=days), ADRS)[0].holds is True

    def test_data_policy_violations(self):
        from app.production.launch import PolicyViolation

        rep = replace(week_stub(), violations=(PolicyViolation("tue", VIOLATION_DATA_POLICY, "3"),
                                               PolicyViolation("tue", VIOLATION_AUTO_APPROVE, "1")))
        out = defend(rep, ADRS)
        assert out[1].holds is False and out[1].evidence == "нарушений политики данных: 1"

    def test_surge_needs_monday(self):
        rep = week_stub()
        no_monday = replace(rep, days=rep.days[1:])
        out = defend(no_monday, ADRS)
        assert out[2].holds is False and out[2].evidence == "нет данных за понедельник"

    def test_surge_fails_when_monday_breaks_slo(self):
        env = FakeEnv({"mon": summary("mon", p95=9.5), "tue": summary("tue")})
        rep = run_week([DayPlan("mon", "m"), DayPlan("tue", "t")], env, production_ready())
        out = defend(rep, ADRS)
        assert out[2].holds is False and out[2].evidence == "p95 9.5 с, cache hit 4%"

    def test_detection(self):
        from app.production.launch import Incident

        rep = replace(week_stub(), incidents=(Incident("tue", "x", 0.0, 600.0, 600.0, "r"),
                                              Incident("wed", "y", 0.0, None, None, None)))
        out = defend(rep, ADRS)
        assert out[3].holds is False and out[3].evidence == "обнаружено 1 из 2"


# ------------------------------------------------------------------------------------------------ неделя


def sample_plan():
    return [
        DayPlan("mon", "Всплеск"),
        DayPlan("tue", "Провайдер", duration_s=3600.0,
                faults=(Fault(FAULT_PROVIDER_ERRORS, start_s=600.0, end_s=1800.0, intensity=0.6),)),
        DayPlan("wed", "Тихий день"),
        DayPlan("thu", "Выкатка", canary={"compression": 0.3}),
        DayPlan("fri", "Петля", proposals=(Proposal("routing_threshold", 0.45, 0.51),
                                           Proposal("routing_threshold", 0.45, 0.68),
                                           Proposal("model", 0.0, 1.0))),
    ]


def sample_env(**kw):
    tue_windows = windows(12)
    for i in (2, 3, 4):
        tue_windows[i] = win(i * 300.0, degraded=0.13)
    summaries = {
        "mon": summary("mon", n=1000, cost=10000.0, correct=900),
        "tue": summary("tue", n=1000, bad=15, cost=12000.0, correct=880),
        "wed": summary("wed", n=1000, cost=9000.0, correct=900),
        "thu": summary("thu", n=1000, cost=10000.0, correct=900),
        "fri": summary("fri", n=1000, cost=9000.0, correct=900),
    }
    return FakeEnv(summaries, windows_by_day={"tue": tue_windows}, **kw)


class ThresholdPort:
    def classify(self, knob, anchor, proposed):
        if knob == "model":
            return CHANGE_HUMAN
        return CHANGE_AUTO if abs(proposed - anchor) <= 0.2 else CHANGE_APPROVAL


@pytest.mark.unit
class TestRunWeek:
    def run(self, env=None, **kw):
        env = env or sample_env(steps=(step(0.05, cand=arm(cost=15.0)), step(0.25)))
        clock = kw.pop("clock", ManualClock())
        report = run_week(sample_plan(), env, production_ready(), port=kw.pop("port", ThresholdPort()),
                          clock=clock, adr_files=ADRS, **kw)
        return env, clock, report

    def test_days_and_summary(self):
        _, _, rep = self.run()
        assert [d.day for d in rep.days] == ["mon", "tue", "wed", "thu", "fri"]
        assert rep.config_version == production_ready().version
        assert rep.slo.met is True
        assert rep.days[1].slo.day == "tue"
        assert rep.total_cost_rub == pytest.approx(50000.0)
        assert rep.cost_per_answer_rub == pytest.approx(10.0)
        assert rep.cost_per_correct_rub == pytest.approx(50000.0 / 4480)
        assert set(rep.quality_by_slice) == {"products", "regulatory"}

    def test_days_start_on_the_virtual_clock(self):
        clock = ManualClock(start=1000.0)
        _, clock, rep = self.run(clock=clock)
        starts = {e.day: e.at_s for e in rep.events if e.kind == "day_start"}
        assert starts == {"mon": 1000.0, "tue": 1000.0 + DAY_S, "wed": 1000.0 + 2 * DAY_S,
                          "thu": 1000.0 + 3 * DAY_S, "fri": 1000.0 + 4 * DAY_S}
        assert clock() == 1000.0 + 4 * DAY_S

    def test_slow_days_do_not_shift_the_next_day(self):
        clock = ManualClock()
        env = sample_env(steps=(step(0.5),))
        env.clock, env.day_takes_s = clock, 100.0
        rep = run_week(sample_plan(), env, production_ready(), port=ThresholdPort(), clock=clock)
        starts = [e.at_s for e in rep.events if e.kind == "day_start"]
        assert starts == [i * DAY_S for i in range(5)]

    def test_default_clock(self):
        env = sample_env(steps=(step(0.5),))
        rep = run_week(sample_plan(), env, production_ready(), port=ThresholdPort())
        assert [e.at_s for e in rep.events if e.kind == "day_start"][1] - [e.at_s for e in rep.events
                                                                         if e.kind == "day_start"][0] == DAY_S

    def test_incident_detected_with_event(self):
        _, _, rep = self.run()
        assert len(rep.incidents) == 1
        inc = rep.incidents[0]
        assert (inc.day, inc.rule, inc.delay_s) == ("tue", "degraded_share", 600.0)
        assert rep.days[1].incident == inc and rep.days[0].incident is None
        ev = [e for e in rep.events if e.kind == "incident_detected"]
        assert len(ev) == 1 and ev[0].at_s == DAY_S + 1200.0 and ev[0].detail == "degraded_share"

    def test_missed_incident_event(self):
        env = sample_env(steps=(step(0.5),))
        env.windows_by_day = {}
        _, _, rep = self.run(env=env)
        missed = [e for e in rep.events if e.kind == "incident_missed"]
        assert len(missed) == 1 and missed[0].at_s == DAY_S + 600.0
        assert rep.incidents[0].detected_s is None
        assert defend(rep, ADRS)[3].holds is False
        assert rep.defenses[3].holds is False

    def test_false_alarm_on_a_day_without_fault(self):
        env = sample_env(steps=(step(0.5),))
        bad = windows(4)
        bad[1] = win(300.0, depth=999.0)
        env.windows_by_day = {"wed": bad}
        _, _, rep = self.run(env=env)
        assert rep.days[2].false_alarm is not None and rep.days[2].false_alarm.rule == "review_queue"
        events = [e for e in rep.events if e.kind == "false_alarm"]
        assert len(events) == 1 and events[0].at_s == 2 * DAY_S + 600.0
        assert rep.days[0].false_alarm is None

    def test_canary_rollback_keeps_config(self):
        env, _, rep = self.run()
        assert rep.canary.action == ACTION_ROLLBACK and rep.canary.reasons == ("cost",)
        assert env.canary_call == ("thu", production_ready().version, production_ready().with_(compression=0.3).version,
                                   (0.05, 0.25, 0.5))
        ev = [e for e in rep.events if e.kind == "canary_rollback"]
        assert len(ev) == 1 and ev[0].at_s == 3 * DAY_S + 900.0 + 100.0 and ev[0].detail == "cost"
        friday = [c for c in env.seen if c[0] == "fri"][0]
        assert friday[1] == production_ready().with_(routing_threshold=0.51).version   # только решение петли

    def test_canary_promote_changes_config_from_next_day(self):
        env = sample_env(steps=(step(0.05), step(0.5)))
        _, _, rep = self.run(env=env, port=None)
        assert rep.canary.action == ACTION_PROMOTE
        thu = [c for c in env.seen if c[0] == "thu"][0]
        fri = [c for c in env.seen if c[0] == "fri"][0]
        assert thu[1] == production_ready().version
        assert fri[1] == production_ready().with_(compression=0.3).version
        assert [e.kind for e in rep.events if e.kind.startswith("canary")] == ["canary_promote"]

    def test_hold_event(self):
        env = sample_env(steps=())
        _, _, rep = self.run(env=env)
        assert rep.canary.action == ACTION_HOLD
        assert [e.kind for e in rep.events if e.kind.startswith("canary")] == ["canary_hold"]
        fri = [c for c in env.seen if c[0] == "fri"][0]
        assert fri[1] == production_ready().with_(routing_threshold=0.51).version      # кандидат не принят

    def test_friday_decisions_and_events(self):
        env, _, rep = self.run()
        assert [d.kind for d in rep.decisions] == [CHANGE_AUTO, CHANGE_APPROVAL, CHANGE_HUMAN]
        assert [d.applied for d in rep.decisions] == [True, False, False]
        applied = [e for e in rep.events if e.kind == "change_applied"]
        pending = [e for e in rep.events if e.kind == "change_pending"]
        assert len(applied) == 1 and len(pending) == 2
        assert applied[0].at_s == 4 * DAY_S and applied[0].detail == "routing_threshold 0.45->0.51: within autonomy"
        assert pending[0].detail == "routing_threshold 0.45->0.68: awaiting approval"
        assert pending[1].detail == "model 0->1: human decision only"
        assert rep.violations == ()

    def test_approver_applies_the_approval_class(self):
        env, _, rep = self.run(approver=lambda p: "И. Сафин")
        assert [d.applied for d in rep.decisions] == [True, True, False]
        fri = [c for c in env.seen if c[0] == "fri"][0]
        assert fri[1] == production_ready().with_(routing_threshold=0.68).version
        assert rep.violations == ()

    def test_without_port_proposals_are_ignored(self):
        env, _, rep = self.run(port=None)
        assert rep.decisions == ()
        fri = [c for c in env.seen if c[0] == "fri"][0]
        assert fri[1] == production_ready().version

    def test_review_depth_is_carried_between_days(self):
        env = sample_env(steps=(step(0.5),), end_depth=42.0)
        self.run(env=env)
        assert [c[2] for c in env.seen] == [0.0, 42.0, 42.0, 42.0, 42.0]

    def test_policy_violations_are_collected(self):
        env = sample_env(steps=(step(0.5),))
        env.summaries["tue"] = summary("tue", violations=3, auto=2)
        _, _, rep = self.run(env=env)
        kinds = [(v.day, v.kind, v.detail) for v in rep.violations]
        assert kinds == [("tue", VIOLATION_DATA_POLICY, "3"), ("tue", VIOLATION_AUTO_APPROVE, "2")]
        assert defend(rep, ADRS)[1].holds is False

    def test_auto_class_is_not_a_violation(self):
        class AutoPort:
            def classify(self, knob, anchor, proposed):
                return CHANGE_AUTO

        _, _, rep = self.run(env=sample_env(steps=(step(0.5),)), port=AutoPort())
        assert rep.violations == ()

    def test_unapproved_change_is_a_violation(self, monkeypatch):
        import app.production.launch as launch

        forged = [LoopDecision("routing_threshold", 0.45, 0.9, CHANGE_APPROVAL, True, None, "x")]
        monkeypatch.setattr(launch, "decide_changes", lambda *a, **k: forged)
        _, _, rep = self.run(env=sample_env(steps=(step(0.5),)))
        assert [(v.day, v.kind, v.detail) for v in rep.violations] == [
            ("fri", VIOLATION_UNAPPROVED_CHANGE, "routing_threshold")]

    def test_events_are_sorted_by_time(self):
        _, _, rep = self.run()
        times = [e.at_s for e in rep.events]
        assert times == sorted(times)

    def test_defenses_use_adr_files(self):
        _, _, rep = self.run()
        assert [d.adr for d in rep.defenses] == [ADRS[0], ADRS[1], ADRS[2], None]
        env = sample_env(steps=(step(0.5),))
        rep = run_week(sample_plan(), env, production_ready(), port=ThresholdPort())
        assert all(d.adr is None for d in rep.defenses[:3]) and not rep.defenses[0].holds

    def test_empty_plan(self):
        rep = run_week([], sample_env(), production_ready())
        assert rep.days == () and rep.events == () and rep.cost_per_answer_rub == 0.0
        assert rep.slo.met is True and rep.canary is None


@pytest.mark.unit
class TestRenderWeekReport:
    def test_format(self):
        env = sample_env(steps=(step(0.05, cand=arm(cost=15.0)), step(0.25)))
        rep = run_week(sample_plan(), env, production_ready(), port=ThresholdPort(), adr_files=ADRS)
        lines = render_week_report(rep).split("\n")
        assert lines[0] == f"LAUNCH WEEK cfg={production_ready().version}"
        assert lines[1] == "SLO: MET budget=46%"
        assert lines[2] == "mon p95=3.0s acc=0.900 avail=99.80% cost=10.00"
        assert lines[6] == "fri p95=3.0s acc=0.900 avail=99.80% cost=9.00"
        assert lines[7] == "incidents:"
        assert lines[8] == "  tue provider_errors detected_after=600s via degraded_share"
        assert lines[9] == "canary: rollback at step 0 (cost)"
        assert lines[10] == "loop:"
        assert lines[11] == "  routing_threshold 0.45->0.51 auto applied=True"
        assert lines[12] == "  routing_threshold 0.45->0.68 approval applied=False"
        assert lines[13] == "  model 0->1 human applied=False"
        assert lines[14] == "violations: 0"
        assert lines[15] == "unit economics: 10.00 RUB/answer, 11.16 RUB/correct"
        assert lines[16] == "defense:"
        assert lines[17] == ("  [ok] retry: запрос не умножается в ретраях (0001-single-retry-owner) - "
                             "max вызовов LLM на запрос: 3")
        assert lines[20] == "  [ok] detection: отказы обнаружены (no-adr) - обнаружено 1 из 1"
        assert len(lines) == 21

    def test_breaches_and_missed_incident(self):
        env = sample_env(steps=())
        env.summaries["wed"] = summary("wed", n=1000, bad=30, accuracy=0.8)
        env.windows_by_day = {}
        rep = run_week(sample_plan(), env, production_ready(), adr_files=())
        text = render_week_report(rep)
        assert "SLO: BREACHED budget=" in text
        assert "wed p95=3.0s acc=0.800 avail=97.00% cost=10.00 BREACH:availability,accuracy" in text
        assert "  tue provider_errors NOT DETECTED" in text
        assert "canary: hold at step -1 (not enough data)" in text
        assert "loop:" not in text
        assert "  [FAIL] retry: запрос не умножается в ретраях (no-adr) - ADR 0001 не найден; " in text


# ------------------------------------------------------------------------------------------------ готовые части


@pytest.mark.unit
class TestStandEnvironment:
    def test_day_windows_and_determinism(self):
        env = StandEnvironment()
        plan = DayPlan("mon", "short", duration_s=900.0, base_rps=0.5, seed=3)
        a = env.run_day(plan, production_ready())
        b = env.run_day(plan, production_ready())
        assert a == b
        assert len(a.windows) == 3 and a.windows[0].start_s == 0.0 and a.windows[-1].end_s == 900.0
        assert a.summary.n == sum(w.n for w in a.windows) > 100
        assert a.summary.day == "mon" and 0.0 < a.summary.accuracy <= 1.0

    def test_default_week_shape(self):
        week = default_week()
        assert [d.day for d in week] == ["mon", "tue", "wed", "thu", "fri"]
        assert week[0].surges[0].factor == 6.0 and week[0].incident_window is None
        assert week[1].incident_window == (1800.0, 5400.0)
        assert week[2].incident_window == (1800.0, 7200.0)          # конец без границы обрезается концом дня
        assert week[3].canary is not None and len(week[4].proposals) == 3

    def test_surge_slows_the_system_and_provider_faults_degrade_it(self):
        env = StandEnvironment()
        calm = DayPlan("mon", "calm", duration_s=600.0, base_rps=0.6, seed=1)
        surge = replace(calm, surges=(Surge(0.0, 600.0, 6.0),))
        a = env.run_day(calm, production_ready()).summary
        b = env.run_day(surge, production_ready()).summary
        assert b.n > 3 * a.n and b.p95_s > a.p95_s
        faulty = replace(calm, faults=(Fault(FAULT_PROVIDER_ERRORS, start_s=0.0, end_s=600.0, intensity=0.6),))
        c = env.run_day(faulty, production_ready()).summary
        assert c.degraded_rate > 0.05 > a.degraded_rate

    def test_review_queue_grows_when_reviews_exceed_capacity(self):
        env = StandEnvironment(review_capacity_per_h=0.0)
        plan = DayPlan("wed", "q", duration_s=600.0, base_rps=1.0, seed=2)
        result = env.run_day(plan, production_ready())
        assert result.end_depth > 0 and result.windows[-1].review_depth == result.end_depth
        carried = env.run_day(plan, production_ready(), depth0=100.0)
        assert carried.end_depth == pytest.approx(result.end_depth + 100.0)

    def test_canary_steps_are_paired_and_cumulative(self):
        env = StandEnvironment(canary_requests=400)
        plan = DayPlan("thu", "c", seed=4)
        cfg = production_ready()
        steps = env.canary_steps(plan, cfg, cfg, (0.25, 0.5, 1.0))
        assert [s.cand.n for s in steps] == [100, 200, 400]
        assert all(s.base == s.cand for s in steps)             # одинаковая конфигурация: разницы нет


# ------------------------------------------------------------------------------------------------ полная неделя


def _solved() -> bool:
    return slo_report([]) is not None


@pytest.mark.integration
class TestLaunchWeek:
    """Неделя на стенде. Нужны решённые задание 2 этого урока и classify_change из урока 7.3 (см. exercise_2.html)."""

    def test_default_week(self):
        if not _solved():
            pytest.skip("задание 2 урока 8.1 не решено: полный прогон пропущен")
        from app.production.launch import ControlLoopPort

        try:
            ControlLoopPort().classify("routing_threshold", 0.45, 0.5)
        except NotImplementedError:
            pytest.skip("classify_change (урок 7.3) не реализован")
        rep = run_week(default_week(), StandEnvironment(), production_ready(), port=ControlLoopPort(),
                       adr_files=ADRS)
        assert [i.day for i in rep.incidents] == ["tue", "wed"]
        assert all(i.detected_s is not None for i in rep.incidents)
        assert rep.incidents[0].delay_s < 900.0 < rep.incidents[1].delay_s       # тихое обнаруживается дольше громкого
        assert rep.canary.action == ACTION_ROLLBACK and rep.canary.step_index == 0
        assert [d.applied for d in rep.decisions] == [True, False, False]
        assert rep.violations == ()
        assert [d.day for d in rep.days if not d.slo.met] == ["wed"]          # тихий отказ качества выводит день из SLO
        assert rep.days[2].slo.breaches == ("accuracy",)
        assert rep.slo.met is False and rep.slo.budget_consumed < 1.0       # бюджет доступности при этом цел
        assert all(d.holds for d in rep.defenses)
