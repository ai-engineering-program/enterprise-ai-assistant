from __future__ import annotations

import dataclasses
import random

import pytest

from app.evaluation.ab_analysis import (
    ARMS,
    DECISION_CONTINUE,
    DECISION_HOLD,
    DECISION_INVALID,
    DECISION_ROLLBACK,
    DECISION_SHIP,
    GUARD_OK,
    GUARD_UNCERTAIN,
    GUARD_VIOLATED,
    METRIC_COST,
    METRIC_LATENCY,
    METRIC_RESOLVED,
    AbAnalysisError,
    ExperimentPlan,
    GuardrailSpec,
    Interval,
    RatioMetric,
    UnitOutcome,
    bootstrap_effect,
    check_guardrails,
    decide,
    guardrails_from_rule,
    plan_experiment,
    simulate_peeking,
    split_arms,
    srm_check,
)
from app.routing.experiments import ARM_CONTROL, ARM_TREATMENT, StopRule, required_sample_size

N_BOOT = 300


def unit(uid: str, arm: str, requests: int = 5, successes: int = 3, cost: float = 5.0, latency: float = 10.0,
         complaints: int = 0) -> UnitOutcome:
    return UnitOutcome(uid, arm, requests, successes, cost, latency, complaints)


def make_units(rng: random.Random, n: int, arm: str, p: float, *, cost: float = 1.0, latency: float = 2.0,
               complaint_rate: float = 0.005, prefix: str = "") -> list[UnitOutcome]:
    """Пользователи с разной склонностью к успеху и разным числом запросов."""
    out = []
    for i in range(n):
        requests = 1 + int(rng.expovariate(1 / 4))
        p_user = min(0.98, max(0.02, rng.gauss(p, 0.2)))
        successes = sum(rng.random() < p_user for _ in range(requests))
        complaints = sum(rng.random() < complaint_rate for _ in range(requests))
        out.append(UnitOutcome(
            f"{prefix}{arm[0]}{i}", arm, requests, successes,
            requests * cost * rng.uniform(0.8, 1.2), requests * latency * rng.uniform(0.7, 1.3), complaints,
        ))
    return out


def clone(units: list[UnitOutcome], arm: str, *, cost_mult: float = 1.0, latency_mult: float = 1.0,
          success_mult: float = 1.0) -> list[UnitOutcome]:
    """Копия группы с изменённой ценой, задержкой или числом успехов: всё остальное совпадает."""
    return [
        dataclasses.replace(
            u, unit_id=f"{arm[0]}-{u.unit_id}", arm=arm, cost_rub=u.cost_rub * cost_mult,
            latency_s=u.latency_s * latency_mult, successes=min(u.requests, int(u.successes * success_mult)),
        )
        for u in units
    ]


def plan_for(n: int) -> ExperimentPlan:
    return ExperimentPlan(units_per_arm=n, days_needed=7, horizon_days=7)


@pytest.fixture(scope="module")
def base_control() -> list[UnitOutcome]:
    return make_units(random.Random(100), 500, ARM_CONTROL, 0.55)


@pytest.mark.unit
class TestUnitOutcome:
    def test_valid(self):
        u = unit("u1", ARM_CONTROL)
        assert u.requests == 5 and u.complaints == 0
        assert ARMS == (ARM_CONTROL, ARM_TREATMENT)

    @pytest.mark.parametrize("kwargs", [
        {"requests": 0, "successes": 0},
        {"successes": 6},
        {"successes": -1},
        {"complaints": 6},
        {"cost": -0.01},
        {"latency": -1.0},
    ])
    def test_invalid_numbers(self, kwargs):
        with pytest.raises(AbAnalysisError):
            unit("u1", ARM_CONTROL, **kwargs)

    def test_invalid_id_and_arm(self):
        with pytest.raises(AbAnalysisError):
            unit("", ARM_CONTROL)
        with pytest.raises(AbAnalysisError):
            unit("u1", "rejected")

    def test_error_is_value_error(self):
        assert issubclass(AbAnalysisError, ValueError)


@pytest.mark.unit
class TestSplitArms:
    def test_splits_in_order(self):
        units = [unit("a", ARM_CONTROL), unit("b", ARM_TREATMENT), unit("c", ARM_CONTROL)]
        control, treatment = split_arms(units)
        assert [u.unit_id for u in control] == ["a", "c"]
        assert [u.unit_id for u in treatment] == ["b"]

    def test_unit_in_both_arms_is_contamination(self):
        with pytest.raises(AbAnalysisError, match="u1"):
            split_arms([unit("u1", ARM_CONTROL), unit("u1", ARM_TREATMENT)])

    def test_duplicate_in_same_arm_rejected(self):
        with pytest.raises(AbAnalysisError):
            split_arms([unit("u1", ARM_CONTROL), unit("u1", ARM_CONTROL)])

    def test_accepts_generator(self):
        control, treatment = split_arms(unit(f"u{i}", ARM_CONTROL) for i in range(3))
        assert len(control) == 3 and treatment == []


@pytest.mark.unit
class TestSrm:
    def test_balanced_passes(self):
        r = srm_check(5000, 5100)
        assert r.passed is True
        assert r.chi2 == pytest.approx(0.990099, abs=1e-5)
        assert r.p_value == pytest.approx(0.31972, abs=1e-4)
        assert r.expected_control == pytest.approx(5050.0)

    def test_imbalance_detected(self):
        r = srm_check(4800, 5200)
        assert r.passed is False
        assert r.chi2 == pytest.approx(16.0)
        assert r.p_value == pytest.approx(6.334e-5, rel=1e-3)

    def test_threshold_is_strict_001(self):
        # 5000 / 5300: p = 0.0031 — выше порога 0.001, SRM не объявляется
        assert srm_check(5000, 5300).passed is True
        assert srm_check(5000, 5300, alpha=0.01).passed is False

    def test_uneven_design(self):
        # дизайн 10% пробной группы: 900 / 100 — это норма
        r = srm_check(900, 100, expected_treatment_share=0.1)
        assert r.passed is True
        assert r.chi2 == pytest.approx(0.0)
        assert r.expected_treatment == pytest.approx(100.0)
        assert srm_check(500, 500, expected_treatment_share=0.1).passed is False

    def test_symmetric(self):
        assert srm_check(4800, 5200).chi2 == pytest.approx(srm_check(5200, 4800).chi2)

    @pytest.mark.parametrize("args", [(-1, 10), (0, 0), (10, 10, 0.0), (10, 10, 1.0)])
    def test_invalid(self, args):
        with pytest.raises(AbAnalysisError):
            srm_check(*args)


@pytest.mark.unit
class TestPlan:
    def test_uses_required_sample_size(self):
        plan = plan_experiment(0.55, 0.03, daily_units_per_arm=300)
        assert plan.units_per_arm == required_sample_size(0.55, 0.03) == 4279
        assert plan.days_needed == 15

    def test_horizon_is_whole_weeks(self):
        plan = plan_experiment(0.55, 0.03, daily_units_per_arm=300)
        assert plan.horizon_days == 21
        assert plan_experiment(0.55, 0.04, daily_units_per_arm=300).horizon_days == 14

    def test_min_units_floor_and_min_week(self):
        plan = plan_experiment(0.5, 0.3, daily_units_per_arm=1000)
        assert required_sample_size(0.5, 0.3) < 200
        assert plan.units_per_arm == 200
        assert plan.days_needed == 1
        assert plan.horizon_days == 7

    def test_custom_rule_min_units(self):
        plan = plan_experiment(0.5, 0.3, daily_units_per_arm=1000, rule=StopRule(min_units=500))
        assert plan.units_per_arm == 500

    def test_invalid(self):
        with pytest.raises(AbAnalysisError):
            plan_experiment(0.5, 0.05, daily_units_per_arm=0)
        with pytest.raises(ValueError):
            plan_experiment(0.97, 0.05, daily_units_per_arm=10)


@pytest.mark.unit
class TestPeeking:
    def test_single_look_equals_fixed(self):
        r = simulate_peeking(random.Random(1), n_per_arm=400, looks=1, trials=100)
        assert r.peeking_rate == r.fixed_rate
        assert r.trials == 100 and r.looks == 1

    def test_peeking_inflates_false_positives(self):
        r = simulate_peeking(random.Random(7), n_per_arm=600, looks=12, trials=400)
        assert r.fixed_rate < 0.10
        assert r.peeking_rate > r.fixed_rate + 0.07
        assert r.peeking_rate >= r.fixed_rate

    def test_more_looks_never_less_peeking(self):
        few = simulate_peeking(random.Random(3), n_per_arm=600, looks=2, trials=300)
        many = simulate_peeking(random.Random(3), n_per_arm=600, looks=20, trials=300)
        assert many.peeking_rate >= few.peeking_rate

    def test_deterministic_with_seed(self):
        a = simulate_peeking(random.Random(5), n_per_arm=300, looks=5, trials=50)
        b = simulate_peeking(random.Random(5), n_per_arm=300, looks=5, trials=50)
        assert a == b

    def test_huge_critical_value_never_triggers(self):
        r = simulate_peeking(random.Random(5), n_per_arm=300, looks=5, trials=50, z_crit=50.0)
        assert r.peeking_rate == 0.0 and r.fixed_rate == 0.0

    @pytest.mark.parametrize("kwargs", [{"p": 0.0}, {"p": 1.0}, {"n_per_arm": 0}, {"looks": 0}, {"trials": 0},
                                        {"n_per_arm": 10, "looks": 11}])
    def test_invalid(self, kwargs):
        with pytest.raises(AbAnalysisError):
            simulate_peeking(random.Random(1), **kwargs)


@pytest.mark.unit
class TestBootstrap:
    def test_point_estimate_is_ratio_of_sums(self):
        control = [unit("c1", ARM_CONTROL, 1, 1), unit("c2", ARM_CONTROL, 9, 0)]
        treatment = [unit("t1", ARM_TREATMENT, 1, 1), unit("t2", ARM_TREATMENT, 1, 1)]
        iv = bootstrap_effect(control, treatment, METRIC_RESOLVED, random.Random(1), n_boot=50)
        # control: 1/10 = 0.1 (а не среднее долей 0.5), treatment: 2/2 = 1.0
        assert iv.estimate == pytest.approx(0.9)

    def test_deterministic_and_contains_estimate(self, base_control):
        treat = clone(base_control, ARM_TREATMENT, success_mult=1.2)
        a = bootstrap_effect(base_control, treat, METRIC_RESOLVED, random.Random(9), n_boot=N_BOOT)
        b = bootstrap_effect(base_control, treat, METRIC_RESOLVED, random.Random(9), n_boot=N_BOOT)
        assert a == b
        assert isinstance(a, Interval)
        assert a.low <= a.estimate <= a.high

    def test_resamples_units_not_requests(self):
        # внутри пользователя исходы полностью скоррелированы: 10 запросов — «всё или ничего»
        control = [unit(f"c{i}", ARM_CONTROL, 10, 10 if i < 50 else 0) for i in range(100)]
        treatment = [unit(f"t{i}", ARM_TREATMENT, 10, 10 if i < 58 else 0) for i in range(100)]
        iv = bootstrap_effect(control, treatment, METRIC_RESOLVED, random.Random(2), n_boot=500)
        assert iv.estimate == pytest.approx(0.08)
        # при ресемплинге запросов (1000 штук) интервал был бы шириной около 0.09, по пользователям — около 0.28
        assert iv.high - iv.low > 0.2
        assert not iv.excludes_zero

    def test_null_effect_interval_covers_zero(self, base_control):
        treat = clone(base_control, ARM_TREATMENT)
        iv = bootstrap_effect(base_control, treat, METRIC_RESOLVED, random.Random(4), n_boot=N_BOOT)
        assert iv.estimate == pytest.approx(0.0)
        assert iv.low < 0 < iv.high
        assert iv.excludes_zero is False

    def test_clear_effect_excludes_zero(self):
        rng = random.Random(8)
        control = make_units(rng, 500, ARM_CONTROL, 0.50)
        treatment = make_units(rng, 500, ARM_TREATMENT, 0.70)
        iv = bootstrap_effect(control, treatment, METRIC_RESOLVED, random.Random(1), n_boot=N_BOOT)
        assert iv.low > 0 and iv.excludes_zero

    def test_relative_effect(self, base_control):
        treat = clone(base_control, ARM_TREATMENT, cost_mult=1.5)
        iv = bootstrap_effect(base_control, treat, METRIC_COST, random.Random(1), n_boot=N_BOOT, relative=True)
        assert iv.estimate == pytest.approx(0.5)
        assert iv.low > 0.3 and iv.high < 0.7

    def test_alpha_controls_width(self, base_control):
        treat = clone(base_control, ARM_TREATMENT, success_mult=1.1)
        wide = bootstrap_effect(base_control, treat, METRIC_RESOLVED, random.Random(1), n_boot=N_BOOT, alpha=0.01)
        narrow = bootstrap_effect(base_control, treat, METRIC_RESOLVED, random.Random(1), n_boot=N_BOOT, alpha=0.5)
        assert wide.high - wide.low > narrow.high - narrow.low

    def test_percentile_indices(self):
        # 2 единицы в группе, n_boot=1: единственная выборка и есть и нижняя, и верхняя граница
        c = [unit("c1", ARM_CONTROL, 1, 1)]
        t = [unit("t1", ARM_TREATMENT, 1, 0)]
        iv = bootstrap_effect(c, t, METRIC_RESOLVED, random.Random(1), n_boot=1)
        assert iv.low == iv.high == iv.estimate == -1.0

    def test_errors(self, base_control):
        treat = clone(base_control, ARM_TREATMENT)
        with pytest.raises(AbAnalysisError):
            bootstrap_effect([], treat, METRIC_RESOLVED, random.Random(1))
        with pytest.raises(AbAnalysisError):
            bootstrap_effect(base_control, [], METRIC_RESOLVED, random.Random(1))
        with pytest.raises(AbAnalysisError):
            bootstrap_effect(base_control, treat, METRIC_RESOLVED, random.Random(1), n_boot=0)
        with pytest.raises(AbAnalysisError):
            bootstrap_effect(base_control, treat, METRIC_RESOLVED, random.Random(1), alpha=1.0)

    def test_relative_with_zero_control_rejected(self):
        c = [unit("c1", ARM_CONTROL, 5, 0, cost=0.0)]
        t = [unit("t1", ARM_TREATMENT, 5, 1, cost=1.0)]
        with pytest.raises(AbAnalysisError):
            bootstrap_effect(c, t, METRIC_COST, random.Random(1), n_boot=10, relative=True)

    def test_custom_metric(self):
        m = RatioMetric("complaints_per_request", "complaints", higher_is_better=False)
        c = [unit("c1", ARM_CONTROL, 10, 5, complaints=1)]
        t = [unit("t1", ARM_TREATMENT, 10, 5, complaints=3)]
        iv = bootstrap_effect(c, t, m, random.Random(1), n_boot=5)
        assert iv.estimate == pytest.approx(0.2)


def names(results) -> dict[str, str]:
    return {r.name: r.status for r in results}


@pytest.mark.unit
class TestGuardrails:
    def test_from_rule_defaults(self):
        specs = guardrails_from_rule(StopRule())
        assert [s.metric for s in specs] == [METRIC_COST, METRIC_LATENCY]
        assert [s.max_relative_change for s in specs] == [pytest.approx(0.10), pytest.approx(0.25)]

    def test_from_rule_custom(self):
        specs = guardrails_from_rule(StopRule(max_cost_ratio=1.05, max_latency_ratio=1.5))
        assert [s.max_relative_change for s in specs] == [pytest.approx(0.05), pytest.approx(0.5)]

    def test_no_change_is_ok(self, base_control):
        treat = clone(base_control, ARM_TREATMENT)
        res = check_guardrails(base_control, treat, guardrails_from_rule(StopRule()), StopRule(),
                               random.Random(1), n_boot=N_BOOT)
        assert [r.name for r in res] == ["cost_per_request", "latency_per_request", "complaint_rate"]
        assert all(r.status == GUARD_OK for r in res)

    def test_cost_violation(self, base_control):
        treat = clone(base_control, ARM_TREATMENT, cost_mult=1.4)
        res = names(check_guardrails(base_control, treat, guardrails_from_rule(StopRule()), StopRule(),
                                     random.Random(1), n_boot=N_BOOT))
        assert res["cost_per_request"] == GUARD_VIOLATED
        assert res["latency_per_request"] == GUARD_OK

    def test_cost_at_the_limit_is_uncertain(self, base_control):
        treat = clone(base_control, ARM_TREATMENT, cost_mult=1.10)
        res = names(check_guardrails(base_control, treat, guardrails_from_rule(StopRule()), StopRule(),
                                     random.Random(1), n_boot=N_BOOT))
        assert res["cost_per_request"] == GUARD_UNCERTAIN

    def test_cost_saving_is_ok(self, base_control):
        treat = clone(base_control, ARM_TREATMENT, cost_mult=0.9)
        res = names(check_guardrails(base_control, treat, guardrails_from_rule(StopRule()), StopRule(),
                                     random.Random(1), n_boot=N_BOOT))
        assert res["cost_per_request"] == GUARD_OK

    def test_higher_is_better_guardrail_watches_decrease(self, base_control):
        spec = GuardrailSpec(METRIC_RESOLVED, 0.15)
        worse = clone(base_control, ARM_TREATMENT, success_mult=0.5)
        better = clone(base_control, ARM_TREATMENT, success_mult=1.0)
        r_worse = check_guardrails(base_control, worse, [spec], StopRule(), random.Random(1), n_boot=N_BOOT)[0]
        r_same = check_guardrails(base_control, better, [spec], StopRule(), random.Random(1), n_boot=N_BOOT)[0]
        assert r_worse.status == GUARD_VIOLATED
        assert r_worse.observed > 0.3          # ухудшение — положительное число
        assert r_same.status == GUARD_OK

    def test_observed_is_worsening_for_cost(self, base_control):
        treat = clone(base_control, ARM_TREATMENT, cost_mult=1.4)
        r = check_guardrails(base_control, treat, [GuardrailSpec(METRIC_COST, 0.10)], StopRule(),
                             random.Random(1), n_boot=N_BOOT)[0]
        assert r.observed == pytest.approx(0.4)
        assert r.limit == pytest.approx(0.10)
        assert "cost_per_request" in r.reason

    def _complaint_groups(self, bad_c: int, bad_t: int, n: int = 100):
        control = [unit(f"c{i}", ARM_CONTROL, complaints=1 if i < bad_c else 0) for i in range(n)]
        treatment = [unit(f"t{i}", ARM_TREATMENT, complaints=2 if i < bad_t else 0) for i in range(n)]
        return control, treatment

    def test_complaint_ok(self):
        c, t = self._complaint_groups(10, 10)
        r = check_guardrails(c, t, [], StopRule(), random.Random(1), n_boot=10)
        assert len(r) == 1 and r[0].name == "complaint_rate" and r[0].status == GUARD_OK

    def test_complaint_uncertain_when_only_point_estimate_exceeds(self):
        c, t = self._complaint_groups(10, 13)       # 13% > 10% + 2 п.п., но нижняя граница Уилсона ~7,8%
        r = check_guardrails(c, t, [], StopRule(), random.Random(1), n_boot=10)[0]
        assert r.status == GUARD_UNCERTAIN
        assert r.observed == pytest.approx(0.03)

    def test_complaint_violated_by_wilson_lower_bound(self):
        c, t = self._complaint_groups(10, 30)
        r = check_guardrails(c, t, [], StopRule(), random.Random(1), n_boot=10)[0]
        assert r.status == GUARD_VIOLATED

    def test_complaint_counts_units_not_complaints(self):
        # у пользователя 5 жалоб — это всё равно один пользователь с жалобой
        control = [unit(f"c{i}", ARM_CONTROL, complaints=0) for i in range(100)]
        treatment = [unit(f"t{i}", ARM_TREATMENT, complaints=5 if i == 0 else 0) for i in range(100)]
        r = check_guardrails(control, treatment, [], StopRule(), random.Random(1), n_boot=10)[0]
        assert r.observed == pytest.approx(0.01)
        assert r.status == GUARD_OK

    def test_complaint_tolerance_from_rule(self):
        c, t = self._complaint_groups(10, 13)
        r = check_guardrails(c, t, [], StopRule(tolerance=0.05), random.Random(1), n_boot=10)[0]
        assert r.status == GUARD_OK


def scenario(p_c: float, p_t: float, n: int = 500, seed: int = 21, **treat_kw) -> list[UnitOutcome]:
    rng = random.Random(seed)
    return make_units(rng, n, ARM_CONTROL, p_c) + make_units(rng, n, ARM_TREATMENT, p_t, **treat_kw)


@pytest.mark.unit
class TestDecide:
    def run(self, units, n: int = 500, **kw):
        kw.setdefault("n_boot", N_BOOT)
        return decide(units, plan_for(n), StopRule(), random.Random(1), **kw)

    def test_srm_makes_experiment_invalid(self):
        control = [unit(f"c{i}", ARM_CONTROL) for i in range(400)]
        treatment = [unit(f"t{i}", ARM_TREATMENT) for i in range(600)]
        report = decide(control + treatment, plan_for(300), StopRule(), random.Random(1), n_boot=N_BOOT)
        assert report.decision == DECISION_INVALID
        assert report.srm.passed is False
        assert report.effect is None and report.guardrails == ()
        assert "SRM" in report.reason
        assert (report.units_control, report.units_treatment) == (400, 600)

    def test_srm_checked_before_horizon(self):
        control = [unit(f"c{i}", ARM_CONTROL) for i in range(40)]
        treatment = [unit(f"t{i}", ARM_TREATMENT) for i in range(80)]
        report = decide(control + treatment, plan_for(5000), StopRule(), random.Random(1), n_boot=N_BOOT)
        assert report.decision == DECISION_INVALID

    def test_expected_share_respected(self):
        control = [unit(f"c{i}", ARM_CONTROL) for i in range(900)]
        treatment = [unit(f"t{i}", ARM_TREATMENT) for i in range(100)]
        report = decide(control + treatment, plan_for(5000), StopRule(), random.Random(1),
                        expected_treatment_share=0.1, n_boot=N_BOOT)
        assert report.decision == DECISION_CONTINUE

    def test_before_horizon_no_decision_even_for_huge_effect(self):
        units = scenario(0.30, 0.90, n=300)
        report = self.run(units, n=600)
        assert report.decision == DECISION_CONTINUE
        assert report.effect is None and report.guardrails == ()
        assert "300" in report.reason and "600" in report.reason

    def test_rule_min_units_raises_horizon(self):
        units = scenario(0.30, 0.90, n=300)
        report = decide(units, plan_for(100), StopRule(min_units=400), random.Random(1), n_boot=N_BOOT)
        assert report.decision == DECISION_CONTINUE

    def test_ship_on_clear_win(self):
        report = self.run(scenario(0.50, 0.70))
        assert report.decision == DECISION_SHIP
        assert report.effect is not None and report.effect.low > 0
        assert len(report.guardrails) == 3
        assert all(g.status == GUARD_OK for g in report.guardrails)
        assert report.srm.passed

    def test_hold_without_effect(self):
        report = self.run(scenario(0.55, 0.55))
        assert report.decision == DECISION_HOLD
        assert report.effect is not None and report.effect.low < 0 < report.effect.high

    def test_rollback_when_primary_worse(self):
        report = self.run(scenario(0.70, 0.50))
        assert report.decision == DECISION_ROLLBACK
        assert report.effect.high < 0

    def test_rollback_when_guardrail_violated_despite_win(self):
        report = self.run(scenario(0.50, 0.70, cost=1.5))
        assert report.effect.low > 0
        assert report.decision == DECISION_ROLLBACK
        assert "cost_per_request" in report.reason

    def test_hold_when_guardrail_uncertain(self):
        report = self.run(scenario(0.50, 0.70, cost=1.1))
        assert report.effect.low > 0
        assert report.decision == DECISION_HOLD
        assert "cost_per_request" in report.reason

    def test_complaints_guardrail_blocks_win(self):
        report = self.run(scenario(0.50, 0.70, complaint_rate=0.25))
        assert report.decision == DECISION_ROLLBACK
        assert "complaint_rate" in report.reason

    def test_min_effect_is_practical_significance(self):
        report = self.run(scenario(0.50, 0.70), min_effect=0.5)
        assert report.decision == DECISION_HOLD

    def test_lower_is_better_primary_metric(self, base_control):
        faster = clone(base_control, ARM_TREATMENT, latency_mult=0.6)
        report = self.run(base_control + faster, primary=METRIC_LATENCY)
        assert report.decision == DECISION_SHIP
        assert report.effect.high < 0           # в исходных единицах эффект отрицателен
        slower = clone(base_control, ARM_TREATMENT, latency_mult=1.5)
        report = self.run(base_control + slower, primary=METRIC_LATENCY, guardrails=[])
        assert report.decision == DECISION_ROLLBACK
        assert report.effect.low > 0

    def test_custom_guardrails_replace_defaults(self, base_control):
        treat = clone(base_control, ARM_TREATMENT, success_mult=1.3, cost_mult=2.0)
        report = self.run(base_control + treat, guardrails=[])
        assert [g.name for g in report.guardrails] == ["complaint_rate"]
        assert report.decision == DECISION_SHIP

    def test_duplicate_unit_rejected(self):
        units = [unit("u1", ARM_CONTROL), unit("u1", ARM_TREATMENT)]
        with pytest.raises(AbAnalysisError):
            decide(units, plan_for(1), StopRule(min_units=1), random.Random(1), n_boot=10)

    def test_deterministic_with_seed(self):
        units = scenario(0.50, 0.70)
        a = decide(units, plan_for(500), StopRule(), random.Random(3), n_boot=N_BOOT)
        b = decide(units, plan_for(500), StopRule(), random.Random(3), n_boot=N_BOOT)
        assert a == b

    def test_input_not_mutated(self):
        units = scenario(0.50, 0.70, n=250)
        snapshot = list(units)
        self.run(units, n=250)
        assert units == snapshot
