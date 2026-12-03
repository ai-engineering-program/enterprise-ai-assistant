import math

import pytest

from app.production import business_case as bc
from app.production.business_case import (
    DEFAULT_VALUE_ASSUMPTIONS,
    OUTCOME_CAUGHT,
    OUTCOME_DELIVERED_ERROR,
    OUTCOME_FAILED,
    OUTCOME_RESOLVED,
    OUTCOME_REVIEWED_OK,
    OUTCOMES,
    REPORT_SECTIONS,
    SCENARIOS,
    CaseInputs,
    Interaction,
    ValueAssumptions,
    break_even_volume,
    case_from_metrics,
    classify_interaction,
    default_ranges,
    expansion_volume,
    format_number,
    format_pct,
    format_rub,
    journal_metrics,
    monthly_economics,
    pilot_journal,
    render_report,
    run_case,
    run_scenarios,
    survey_check,
    tornado,
    units_needed,
)
from app.production.testkit import (
    COST_EMBEDDINGS,
    COST_GPU,
    COST_HUMAN_REVIEW,
    COST_LLM,
    COST_RERANK,
    COST_RETRIES_REPAIR,
    COST_TOOLS,
    REQ_AGENT,
    REQ_RAG,
    REQ_SIMPLE,
    STATUS_OK_,
    STATUS_TIMEOUT,
    staging_as_found,
)


# ---------------------------------------------------------------- помощники


def _layers(**kw):
    base = {COST_LLM: 0.0, COST_EMBEDDINGS: 0.0, COST_RERANK: 0.0, COST_RETRIES_REPAIR: 0.0,
            COST_GPU: 0.0, COST_HUMAN_REVIEW: 0.0, COST_TOOLS: 0.0}
    base.update(kw)
    return base


def _i(rid="r", cls=REQ_RAG, status=STATUS_OK_, correct=True, reviewed=False, high_risk=False, **layers):
    return Interaction(request_id=rid, tenant="support", request_class=cls, status=status, correct=correct,
                       reviewed=reviewed, high_risk=high_risk, layers=_layers(**layers))


def _case(**over):
    kw = dict(saved_minutes=10.0, delivered_errors=0.05, high_risk_delivered=0.02, variable_cost_rub=5.0,
              review_rate=0.04, local_share=0.5, monthly_volume=21000.0, realization=0.5)
    kw.update(over)
    return CaseInputs(**kw)


@pytest.fixture(scope="module")
def journal():
    return pilot_journal(3000)


@pytest.fixture(scope="module")
def metrics(journal):
    return journal_metrics(journal)


@pytest.fixture(scope="module")
def base(metrics):
    return case_from_metrics(metrics, monthly_volume=expansion_volume())


# ---------------------------------------------------------------- задание 1: измерения


@pytest.mark.unit
class TestClassify:
    def test_resolved(self):
        assert classify_interaction(_i(correct=True, reviewed=False)) == OUTCOME_RESOLVED

    def test_reviewed_ok(self):
        assert classify_interaction(_i(correct=True, reviewed=True)) == OUTCOME_REVIEWED_OK

    def test_caught(self):
        assert classify_interaction(_i(correct=False, reviewed=True)) == OUTCOME_CAUGHT

    def test_delivered_error(self):
        assert classify_interaction(_i(correct=False, reviewed=False)) == OUTCOME_DELIVERED_ERROR

    def test_failed_beats_everything(self):
        for correct in (True, False):
            for reviewed in (True, False):
                got = classify_interaction(_i(status=STATUS_TIMEOUT, correct=correct, reviewed=reviewed))
                assert got == OUTCOME_FAILED

    def test_outcomes_are_complete(self):
        assert set(OUTCOMES) == {OUTCOME_RESOLVED, OUTCOME_REVIEWED_OK, OUTCOME_CAUGHT,
                                 OUTCOME_DELIVERED_ERROR, OUTCOME_FAILED}


@pytest.mark.unit
class TestJournalMetrics:
    def _hand(self):
        return [
            _i("a", REQ_RAG, correct=True, reviewed=False, **{COST_LLM: 2.0, COST_GPU: 3.0}),                 # resolved, rag: 15 мин
            _i("b", REQ_SIMPLE, correct=True, reviewed=True, **{COST_LLM: 1.0, COST_HUMAN_REVIEW: 110.0}),     # reviewed_ok, simple: 8 мин
            _i("c", REQ_AGENT, correct=False, reviewed=True, high_risk=True, **{COST_LLM: 4.0, COST_HUMAN_REVIEW: 110.0}),
            _i("d", REQ_RAG, correct=False, reviewed=False, high_risk=True, **{COST_LLM: 2.0}),
            _i("e", REQ_RAG, status=STATUS_TIMEOUT, correct=False, **{COST_LLM: 1.0}),
        ]

    def test_counts_and_shares(self):
        m = journal_metrics(self._hand())
        assert m.n == 5
        assert m.counts == {OUTCOME_RESOLVED: 1, OUTCOME_REVIEWED_OK: 1, OUTCOME_CAUGHT: 1,
                            OUTCOME_DELIVERED_ERROR: 1, OUTCOME_FAILED: 1}
        assert m.resolved_share == pytest.approx(0.2)
        assert m.accuracy == pytest.approx(0.4)

    def test_counts_contain_every_outcome(self):
        m = journal_metrics([_i()])
        assert set(m.counts) == set(OUTCOMES)
        assert m.counts[OUTCOME_FAILED] == 0

    def test_saved_minutes_only_on_correct_answers(self):
        m = journal_metrics(self._hand())
        assert m.saved_minutes_total == pytest.approx(15.0 + 8.0)
        assert m.saved_minutes == pytest.approx(23.0 / 5)

    def test_delivered_errors_include_missed_by_review(self):
        m = journal_metrics(self._hand())
        # 1 дошедшая ошибка + (1 - 0.95) от одной перехваченной
        assert m.delivered_errors == pytest.approx(1.05)
        # обе рискованные ошибки: дошедшая (1) и перехваченная (0.05)
        assert m.high_risk_delivered == pytest.approx(1.05)

    def test_catch_rate_is_an_assumption(self):
        m = journal_metrics(self._hand(), ValueAssumptions(catch_rate=0.8))
        assert m.delivered_errors == pytest.approx(1.2)
        m = journal_metrics(self._hand(), ValueAssumptions(catch_rate=1.0))
        assert m.delivered_errors == pytest.approx(1.0)

    def test_baseline_minutes_come_from_assumptions(self):
        custom = ValueAssumptions(baseline_minutes={**DEFAULT_VALUE_ASSUMPTIONS.baseline_minutes, REQ_RAG: 30.0})
        m = journal_metrics(self._hand(), custom)
        assert m.saved_minutes_total == pytest.approx(30.0 + 8.0)

    def test_variable_cost_excludes_gpu_and_review(self):
        m = journal_metrics(self._hand())
        assert m.variable_cost_total_rub == pytest.approx(2.0 + 1.0 + 4.0 + 2.0 + 1.0)
        assert m.total_cost_total_rub == pytest.approx(10.0 + 3.0 + 220.0)
        assert m.variable_cost_rub == pytest.approx(2.0)
        assert m.mean_cost_rub == pytest.approx(233.0 / 5)

    def test_review_and_local_rates(self):
        m = journal_metrics(self._hand())
        assert m.reviews == 2 and m.review_rate == pytest.approx(0.4)
        assert m.local_requests == 1 and m.local_share == pytest.approx(0.2)

    def test_empty_journal_raises(self):
        with pytest.raises(ValueError):
            journal_metrics([])

    def test_pilot_journal_metrics(self, metrics):
        assert metrics.n == 3000
        assert sum(metrics.counts.values()) == 3000
        assert 0.88 <= metrics.resolved_share <= 0.93
        assert 8.0 <= metrics.mean_cost_rub <= 11.0          # как в unit economics урока 6.1
        assert 0.02 <= metrics.review_rate <= 0.06
        assert metrics.variable_cost_rub < metrics.mean_cost_rub

    def test_staging_has_more_reviews_and_lower_value(self, metrics):
        stg = journal_metrics(pilot_journal(3000, config=staging_as_found()))
        assert stg.review_rate > 4 * metrics.review_rate
        assert stg.resolved_share < metrics.resolved_share - 0.1
        assert stg.saved_minutes < metrics.saved_minutes


@pytest.mark.unit
class TestSurveyCheck:
    def test_implausible_claim(self):
        s = survey_check(2.0, 4300, 1000, 18.0, 60.0)
        assert s.claimed_hours_per_day == pytest.approx(8600.0)
        assert s.measured_hours_per_day == pytest.approx(300.0)
        assert s.implied_minutes_per_request == pytest.approx(516.0)
        assert s.plausible is False
        assert s.overstatement == pytest.approx(8600.0 / 300.0)
        assert s.max_baseline_minutes == 60.0

    def test_plausible_claim(self):
        s = survey_check(0.1, 4300, 1000, 18.0, 60.0)
        assert s.implied_minutes_per_request == pytest.approx(25.8)
        assert s.plausible is True

    def test_boundary_is_plausible(self):
        s = survey_check(1.0, 60, 60, 10.0, 60.0)     # implied = 60 * 60 * 1 / 60 = 60
        assert s.implied_minutes_per_request == pytest.approx(60.0)
        assert s.plausible is True

    def test_nothing_measured_gives_infinite_overstatement(self):
        s = survey_check(1.0, 100, 50, 0.0, 60.0)
        assert math.isinf(s.overstatement)

    @pytest.mark.parametrize("args", [
        (1.0, 0, 100, 10.0, 60.0),
        (1.0, 100, 0, 10.0, 60.0),
        (1.0, 100, 100, 10.0, 0.0),
        (-1.0, 100, 100, 10.0, 60.0),
        (1.0, 100, 100, -1.0, 60.0),
    ])
    def test_invalid_input(self, args):
        with pytest.raises(ValueError):
            survey_check(*args)

    def test_two_hours_a_day_fails_on_pilot_numbers(self, metrics):
        users = sum(d.users for d in bc.DEFAULT_EXPANSION)
        per_day = expansion_volume() / 21
        s = survey_check(2.0, users, per_day, metrics.saved_minutes,
                         max(DEFAULT_VALUE_ASSUMPTIONS.baseline_minutes.values()))
        assert not s.plausible
        assert s.overstatement > 10


@pytest.mark.unit
class TestUnitsNeeded:
    def test_ceil(self):
        assert units_needed(48, 50, 0.8) == 2     # 48 / 40 = 1.2
        assert units_needed(41, 50, 0.8) == 2
        assert units_needed(10, 50, 0.8) == 1

    def test_exact_multiple_does_not_add_a_unit(self):
        assert units_needed(40, 50, 0.8) == 1
        assert units_needed(120, 50, 0.8) == 3
        assert units_needed(0.3, 0.1, 1.0) == 3   # 0.3 / 0.1 = 2.9999999999999996 или 3.0000000000000004

    def test_no_load_no_units(self):
        assert units_needed(0, 50, 0.8) == 0
        assert units_needed(-5, 50, 0.8) == 0

    def test_invalid_parameters(self):
        for cap, util in ((0, 0.8), (-1, 0.8), (50, 0.0), (50, 1.5)):
            with pytest.raises(ValueError):
                units_needed(10, cap, util)

    def test_default_utilization_and_monotonic_steps(self):
        assert units_needed(40, 50) == 1
        values = [units_needed(x, 50, 0.8) for x in range(0, 400, 7)]
        assert values == sorted(values)
        assert len(set(values)) > 5


# ---------------------------------------------------------------- задание 2: модель, сценарии, отчёт


@pytest.mark.unit
class TestMonthlyEconomics:
    def test_hand_computed_month(self):
        e = monthly_economics(_case(), 21000)
        assert e.value_rub == pytest.approx(3_150_000)            # 21000 * 10 мин * 30 ₽/мин * 0.5
        # переделка: 21000 * 0.05 * 30 мин * 30 ₽/мин = 945 000; инциденты: 21000 * 0.02 * 0.01 * 100 000 = 420 000
        assert e.error_rub == pytest.approx(1_365_000)
        assert e.variable_rub == pytest.approx(105_000)
        assert (e.reviewers, e.gpu_nodes, e.support_staff) == (1, 2, 1)
        assert e.review_rub == pytest.approx(140_000)
        assert e.gpu_rub == pytest.approx(600_000)
        assert e.support_rub == pytest.approx(260_000)
        assert e.platform_rub == pytest.approx(350_000)
        assert e.cost_rub == pytest.approx(1_455_000)
        assert e.net_rub == pytest.approx(330_000)

    def test_identities(self, base):
        e = monthly_economics(base, 30000)
        assert e.cost_rub == pytest.approx(e.variable_rub + e.review_rub + e.gpu_rub + e.support_rub + e.platform_rub)
        assert e.net_rub == pytest.approx(e.value_rub - e.error_rub - e.cost_rub)
        assert e.volume == 30000

    def test_reviewers_grow_in_steps(self):
        inp = _case()
        assert monthly_economics(inp, 20000).reviewers == 1       # 38 проверок в день при ёмкости 40
        assert monthly_economics(inp, 22000).reviewers == 2       # 42 проверки в день: нужен ещё один человек
        jump = monthly_economics(inp, 22000).review_rub - monthly_economics(inp, 20000).review_rub
        assert jump == pytest.approx(140_000)

    def test_cost_per_request_falls_with_volume(self):
        inp = _case()
        small = monthly_economics(inp, 2100)
        large = monthly_economics(inp, 21000)
        assert small.cost_rub / 2100 > 4 * (large.cost_rub / 21000)

    def test_gpu_fleet_has_a_floor_and_a_local_share(self):
        inp = _case()
        assert monthly_economics(inp, 2100).gpu_nodes == 2         # минимум для отказоустойчивости
        assert monthly_economics(inp, 21000 * 8).gpu_nodes == 4    # 4000 локальных в день / (2000 * 0.6) = 3,33
        assert monthly_economics(_case(local_share=0.0), 21000).gpu_nodes == 0

    def test_zero_volume_costs_only_the_platform(self):
        e = monthly_economics(_case(), 0)
        assert (e.reviewers, e.gpu_nodes, e.support_staff) == (0, 0, 0)
        assert e.value_rub == 0 and e.error_rub == 0
        assert e.cost_rub == pytest.approx(350_000)
        assert e.net_rub == pytest.approx(-350_000)

    def test_negative_volume_raises(self):
        with pytest.raises(ValueError):
            monthly_economics(_case(), -1)

    def test_assumptions_scale_value_and_errors(self):
        a = monthly_economics(_case(), 21000)
        b = monthly_economics(_case(expert_rate_rub_h=3600.0), 21000)
        assert b.value_rub == pytest.approx(2 * a.value_rub)
        assert b.error_rub > a.error_rub                           # переделка дорожает вместе со ставкой
        c = monthly_economics(_case(realization=0.25), 21000)
        assert c.value_rub == pytest.approx(a.value_rub / 2)
        assert c.error_rub == pytest.approx(a.error_rub)


@pytest.mark.unit
class TestRunCase:
    def _inp(self, **over):
        kw = dict(horizon_months=6, ramp_months=3, one_time_rub=1_000_000.0)
        kw.update(over)
        return _case(**kw)

    def test_shape_and_ramp(self):
        r = run_case(self._inp())
        assert len(r.months) == 6 and len(r.cumulative) == 6
        vols = [m.volume for m in r.months]
        assert vols == pytest.approx([7000, 14000, 21000, 21000, 21000, 21000])
        assert r.steady is r.months[-1]

    def test_cumulative_starts_below_zero_by_one_time_cost(self):
        r = run_case(self._inp())
        assert r.cumulative[0] == pytest.approx(-1_000_000 + r.months[0].net_rub)
        assert r.cumulative[-1] == pytest.approx(-1_000_000 + sum(m.net_rub for m in r.months))

    def test_totals(self):
        r = run_case(self._inp())
        assert r.total_value_rub == pytest.approx(sum(m.value_rub for m in r.months))
        assert r.total_error_rub == pytest.approx(sum(m.error_rub for m in r.months))
        assert r.total_cost_rub == pytest.approx(sum(m.cost_rub for m in r.months) + 1_000_000)
        assert r.net_rub == pytest.approx(r.total_value_rub - r.total_error_rub - r.total_cost_rub)
        assert r.net_rub == pytest.approx(r.cumulative[-1])
        assert r.roi == pytest.approx(r.net_rub / r.total_cost_rub)

    def test_payback_month_is_first_nonnegative(self):
        r = run_case(self._inp(horizon_months=12))
        assert r.payback_month == 9
        k = r.payback_month
        assert r.cumulative[k - 1] >= 0
        assert all(c < 0 for c in r.cumulative[: k - 1])

    def test_no_payback_when_every_month_loses(self):
        r = run_case(self._inp(expert_rate_rub_h=100.0))
        assert r.payback_month is None
        assert r.net_rub < 0 and r.roi < 0

    def test_peak_investment(self):
        r = run_case(self._inp())
        assert r.peak_investment_rub == pytest.approx(-min(r.cumulative) if min(r.cumulative) < 0 else 0.0)
        rich = run_case(self._inp(one_time_rub=0.0, platform_month_rub=0.0, support_month_rub=0.0,
                                  gpu_node_month_rub=0.0, reviewer_month_rub=0.0, expert_rate_rub_h=18000.0))
        assert rich.peak_investment_rub == 0.0
        assert rich.payback_month == 1

    def test_horizon_and_ramp_respected(self):
        r = run_case(self._inp(horizon_months=2, ramp_months=4))
        assert [m.volume for m in r.months] == pytest.approx([21000 / 4, 21000 / 2])

    def test_baseline_pilot_numbers(self, base):
        r = run_case(base)
        assert len(r.months) == 24
        assert r.net_rub > 0 and r.payback_month is not None and r.payback_month <= 6
        assert r.steady.reviewers >= 1


@pytest.mark.unit
class TestBreakEven:
    def _grid(self, inp, step, max_volume):
        return [(k * step, monthly_economics(inp, k * step).net_rub) for k in range(1, int(max_volume // step) + 1)]

    def test_matches_brute_force(self):
        for inp in (_case(), _case(realization=0.9), _case(reviewer_month_rub=900_000.0, review_rate=0.2)):
            grid = self._grid(inp, 500.0, 200_000.0)
            last_neg = max((v for v, net in grid if net < 0), default=0.0)
            expected = None if last_neg == grid[-1][0] else last_neg + 500.0
            assert break_even_volume(inp, step=500.0, max_volume=200_000.0) == expected

    def test_threshold_properties(self):
        inp = _case()
        v = break_even_volume(inp)
        assert v is not None
        assert monthly_economics(inp, v).net_rub >= 0
        assert monthly_economics(inp, v - 500.0).net_rub < 0
        for k in range(1, 30):
            assert monthly_economics(inp, v + k * 500.0).net_rub >= 0

    def test_sawtooth_is_not_the_first_crossing(self):
        # дорогие проверяющие: после первого перехода через ноль очередной ступенью снова уходим в минус
        inp = _case(realization=0.6, reviewer_month_rub=250_000.0, review_rate=0.3)
        v = break_even_volume(inp, step=250.0, max_volume=100_000.0)
        first = next(k * 250.0 for k in range(1, 400) if monthly_economics(inp, k * 250.0).net_rub >= 0)
        assert v is not None and v > first

    def test_never_profitable_returns_none(self):
        assert break_even_volume(_case(expert_rate_rub_h=0.0)) is None

    def test_always_profitable_returns_first_step(self):
        inp = _case(expert_rate_rub_h=180_000.0, platform_month_rub=0.0, support_month_rub=0.0,
                    gpu_node_month_rub=0.0, reviewer_month_rub=0.0)
        assert break_even_volume(inp, step=100.0) == 100.0

    def test_invalid_grid(self):
        with pytest.raises(ValueError):
            break_even_volume(_case(), step=0)
        with pytest.raises(ValueError):
            break_even_volume(_case(), step=1000.0, max_volume=500.0)

    def test_pilot_break_even_is_well_below_the_plan(self, base):
        v = break_even_volume(base)
        assert v is not None and v < base.monthly_volume / 2


@pytest.mark.unit
class TestScenarios:
    def test_order_and_names(self, base):
        res = run_scenarios(base)
        assert list(res) == ["pessimistic", "base", "optimistic"]

    def test_scenarios_are_ordered_by_outcome(self, base):
        res = run_scenarios(base)
        p, b, o = res["pessimistic"], res["base"], res["optimistic"]
        assert p.net_rub < 0 < b.net_rub < o.net_rub
        assert p.payback_month is None
        assert o.payback_month <= b.payback_month
        assert p.inputs.monthly_volume < b.inputs.monthly_volume < o.inputs.monthly_volume
        assert p.roi < b.roi < o.roi

    def test_base_scenario_equals_base_inputs_except_ramp(self, base):
        res = run_scenarios(base)
        assert res["base"].inputs.monthly_volume == base.monthly_volume
        assert res["base"].inputs.saved_minutes == pytest.approx(base.saved_minutes)

    def test_staging_quality_destroys_value(self, base):
        stg = journal_metrics(pilot_journal(3000, config=staging_as_found()))
        stg_base = case_from_metrics(stg, monthly_volume=expansion_volume())
        assert run_case(stg_base).net_rub < 0.8 * run_case(base).net_rub
        assert monthly_economics(stg_base, 30000).reviewers > 3 * monthly_economics(base, 30000).reviewers


@pytest.mark.unit
class TestTornado:
    def test_sorted_by_swing_with_correct_fields(self, base):
        bars = tornado(base, default_ranges(base))
        assert [b.name for b in bars] != []
        assert [b.swing for b in bars] == sorted((b.swing for b in bars), reverse=True)
        for b in bars:
            assert b.swing == pytest.approx(abs(b.net_high - b.net_low))
            assert b.base_value == getattr(base, b.name)

    def test_net_values_come_from_run_case(self, base):
        bars = {b.name: b for b in tornado(base, {"expert_rate_rub_h": (1200.0, 2400.0)})}
        bar = bars["expert_rate_rub_h"]
        assert bar.net_low == pytest.approx(run_case(base.with_(expert_rate_rub_h=1200.0)).net_rub)
        assert bar.net_high == pytest.approx(run_case(base.with_(expert_rate_rub_h=2400.0)).net_rub)
        assert bar.low_value == 1200.0 and bar.high_value == 2400.0

    def test_direction_of_effects(self, base):
        bars = {b.name: b for b in tornado(base, default_ranges(base))}
        assert bars["expert_rate_rub_h"].net_high > bars["expert_rate_rub_h"].net_low
        assert bars["monthly_volume"].net_high > bars["monthly_volume"].net_low
        assert bars["delivered_errors"].net_high < bars["delivered_errors"].net_low   # больше ошибок - хуже
        assert bars["one_time_rub"].net_high < bars["one_time_rub"].net_low

    def test_unmeasured_assumptions_dominate(self, base):
        bars = tornado(base, default_ranges(base))
        assert {b.name for b in bars[:3]} == {"realization", "monthly_volume", "expert_rate_rub_h"}

    def test_custom_metric(self, base):
        bars = tornado(base, {"one_time_rub": (0.0, 10_000_000.0)}, metric=lambda r: r.total_cost_rub)
        assert bars[0].net_high - bars[0].net_low == pytest.approx(10_000_000.0)

    def test_ties_are_sorted_by_name(self, base):
        bars = tornado(base, {"incident_rub": (50_000.0, 150_000.0), "incident_prob": (0.005, 0.015)})
        assert bars[0].swing == pytest.approx(bars[1].swing)
        assert [b.name for b in bars] == ["incident_prob", "incident_rub"]

    def test_unknown_parameter(self, base):
        with pytest.raises(ValueError):
            tornado(base, {"no_such_field": (1.0, 2.0)})

    def test_empty_ranges_and_no_mutation(self, base):
        assert tornado(base, {}) == []
        before = base.expert_rate_rub_h
        tornado(base, default_ranges(base))
        assert base.expert_rate_rub_h == before


@pytest.mark.unit
class TestReport:
    @pytest.fixture(scope="module")
    def parts(self, metrics, base):
        survey = survey_check(2.0, 4300, expansion_volume() / 21, metrics.saved_minutes,
                              max(DEFAULT_VALUE_ASSUMPTIONS.baseline_minutes.values()))
        results = run_scenarios(base)
        bars = tornado(base, default_ranges(base))
        return metrics, survey, base, results, bars, break_even_volume(base)

    def _render(self, parts):
        m, s, b, r, bars, be = parts
        return render_report(m, s, b, r, bars, break_even=be)

    def test_title_and_sections_in_order(self, parts):
        text = self._render(parts)
        lines = text.splitlines()
        assert lines[0].startswith("# ")
        assert [ln[3:] for ln in lines if ln.startswith("## ")] == list(REPORT_SECTIONS)

    def _section(self, text, name):
        chunks = text.split("\n## ")
        for ch in chunks:
            if ch.startswith(name):
                return ch
        raise AssertionError(f"section {name!r} not found")

    def test_summary_names_the_headline_numbers(self, parts):
        m, s, b, r, bars, be = parts
        sec = self._section(self._render(parts), "Резюме")
        assert format_pct(m.resolved_share) in sec
        assert format_rub(r["base"].net_rub) in sec
        assert f"месяце {r['base'].payback_month}" in sec

    def test_measured_section(self, parts):
        m = parts[0]
        sec = self._section(self._render(parts), "Что измерено")
        assert str(m.n) in sec
        assert format_pct(m.resolved_share) in sec
        assert format_pct(m.review_rate) in sec
        assert format_number(m.saved_minutes) in sec
        assert sec.count("|") >= 8

    def test_survey_section_states_the_verdict(self, parts):
        s = parts[1]
        sec = self._section(self._render(parts), "Почему не")
        assert format_number(s.overstatement) in sec
        assert format_number(s.implied_minutes_per_request, 0) in sec
        assert "невозможно" in sec
        plausible = survey_check(0.1, 4300, 1000, 18.0, 60.0)
        m, _, b, r, bars, be = parts
        sec2 = self._section(render_report(m, plausible, b, r, bars, break_even=be), "Почему не")
        assert "правдоподобно" in sec2 and "невозможно" not in sec2

    def test_assumptions_are_explicit(self, parts):
        base = parts[2]
        sec = self._section(self._render(parts), "Допущения")
        for name in ("expert_rate_rub_h", "realization", "rework_minutes", "incident_prob", "incident_rub",
                     "reviewer_month_rub", "gpu_node_month_rub", "platform_month_rub", "one_time_rub"):
            assert name in sec
        assert format_number(base.expert_rate_rub_h, 0) in sec
        assert format_number(base.one_time_rub, 0) in sec

    def test_scenarios_table(self, parts):
        results = parts[3]
        sec = self._section(self._render(parts), "Сценарии")
        rows = [ln for ln in sec.splitlines() if ln.startswith("|")]
        assert len(rows) == 2 + 3
        for spec in SCENARIOS:
            row = next(ln for ln in rows if spec.label in ln)
            assert format_rub(results[spec.name].net_rub) in row
            assert format_pct(results[spec.name].roi, 0) in row
        pess = next(ln for ln in rows if "Пессимистичный" in ln)
        assert "не окупается" in pess
        base_row = next(ln for ln in rows if "Базовый" in ln)
        assert f"месяц {results['base'].payback_month}" in base_row

    def test_sensitivity_lists_bars_in_ranked_order(self, parts):
        bars = parts[4]
        sec = self._section(self._render(parts), "Чувствительность")
        positions = [sec.index(b.name) for b in bars]
        assert positions == sorted(positions)
        assert format_rub(bars[0].net_low) in sec and format_rub(bars[0].net_high) in sec

    def test_break_even_section(self, parts):
        be = parts[5]
        sec = self._section(self._render(parts), "Точка окупаемости")
        assert format_number(be, 0) in sec
        assert "месяце" in sec
        m, s, b, r, bars, _ = parts
        none_sec = self._section(render_report(m, s, b, r, bars, break_even=None), "Точка окупаемости")
        assert format_number(be, 0) not in none_sec

    def test_unpaid_base_scenario_is_reported_honestly(self, parts):
        m, s, b, r, bars, be = parts
        bad = run_scenarios(b.with_(expert_rate_rub_h=100.0))
        text = render_report(m, s, b, bad, bars, break_even=None)
        assert "не окупается за 24 мес." in self._section(text, "Резюме")

    def test_deterministic_and_pure(self, parts):
        assert self._render(parts) == self._render(parts)
        assert "None" not in self._render(parts)
        assert "nan" not in self._render(parts).lower()

    def test_custom_title(self, parts):
        m, s, b, r, bars, be = parts
        assert render_report(m, s, b, r, bars, title="Кейс X").splitlines()[0] == "# Кейс X"


@pytest.mark.unit
class TestFormatHelpers:
    def test_formats(self):
        assert format_rub(1234567.4) == "1 234 567 ₽"
        assert format_pct(0.9083) == "90.8%"
        assert format_number(1234.5) == "1 234.5"
        assert format_number(1800, 0) == "1 800"

    def test_case_inputs_validation(self):
        with pytest.raises(ValueError):
            _case(review_rate=1.5)
        with pytest.raises(ValueError):
            _case(horizon_months=0)
        with pytest.raises(ValueError):
            _case(expert_rate_rub_h=-1.0)
        with pytest.raises(ValueError):
            _case(gpu_utilization=0.0)

    def test_expansion_volume(self):
        assert expansion_volume() == pytest.approx(1400 * 0.55 * 14 + 1100 * 0.5 * 16 + 1800 * 0.6 * 10)
