import math

import pytest

from app.agents.autonomy import (
    AUDIT_MAX_LEVEL,
    EXCL_AUDIT,
    EXCL_BUDGET,
    EXCL_SLA,
    LEVEL_AGENT,
    LEVEL_CHAIN,
    LEVEL_HYBRID,
    LEVEL_PATTERN,
    LEVEL_PLANNER,
    LEVEL_WORKFLOW,
    LEVELS,
    MIN_SUCCESS_GAIN,
    REASON_ESCALATED_BY_MEASUREMENT,
    REASON_FIXED_STEPS,
    REASON_KNOWN_BRANCHES,
    REASON_LIMITED_BY_CONSTRAINTS,
    REASON_LOCALIZED_VARIABILITY,
    REASON_MINIMAL_SUFFICIENT,
    REASON_NEEDS_PLANNING,
    REASON_OPEN_SEQUENCE,
    WARN_BELOW_REQUIRED,
    WARN_BELOW_TARGET,
    WARN_NO_FEASIBLE_LEVEL,
    AutonomyAssumptions,
    LevelEstimate,
    TaskProfile,
    estimate_level,
    exclusions,
    format_recommendation,
    level_rank,
    recommend,
    required_level,
    total_expected_cost_rub,
)
from app.agents.reliability import AgentRunModel, StepModel, estimate_agent, estimate_chain
from app.agents.workflows import PATTERN_CHAIN, PATTERN_ROUTING


def profile(**kw) -> TaskProfile:
    base = dict(step_variability=0.0, error_cost_rub=50.0, budget_rub=100.0, latency_sla_s=300.0)
    base.update(kw)
    return TaskProfile(**base)


def est(level=LEVEL_WORKFLOW, success=0.9, cost=5.0, p95=10, steps=5.0, latency=3.0, measured=False) -> LevelEstimate:
    return LevelEstimate(level, success, cost, steps, p95, steps * latency, p95 * latency, measured)


# --------------------------------------------------------------------------
# Готовые части: спектр и отчёт
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestSpectrum:
    def test_levels_ordered_and_ranked(self):
        assert [level_rank(lvl) for lvl in LEVELS] == [0, 1, 2, 3, 4]
        assert LEVELS[0] == LEVEL_CHAIN and LEVELS[-1] == LEVEL_PLANNER
        with pytest.raises(ValueError):
            level_rank("magic")

    def test_levels_reuse_workflow_pattern_names(self):
        assert LEVEL_PATTERN[LEVEL_CHAIN] == PATTERN_CHAIN
        assert LEVEL_PATTERN[LEVEL_WORKFLOW] == PATTERN_ROUTING
        assert LEVEL_PATTERN[LEVEL_HYBRID] == PATTERN_CHAIN
        assert LEVEL_PATTERN[LEVEL_AGENT] is None
        assert AUDIT_MAX_LEVEL == LEVEL_HYBRID


# --------------------------------------------------------------------------
# Упражнение 1: профиль, необходимый уровень, оценка уровня
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestTaskProfile:
    @pytest.mark.parametrize(
        "kw",
        [
            {"step_variability": -0.1},
            {"step_variability": 1.1},
            {"error_cost_rub": -1.0},
            {"budget_rub": 0.0},
            {"latency_sla_s": 0.0},
            {"known_steps": 0},
            {"known_branches": 0},
            {"target_success": 0.0},
            {"target_success": 1.5},
        ],
    )
    def test_invalid_profile_rejected(self, kw):
        with pytest.raises(ValueError):
            profile(**kw)

    def test_boundaries_are_valid(self):
        profile(step_variability=0.0, error_cost_rub=0.0, target_success=1.0)
        profile(step_variability=1.0)


@pytest.mark.unit
class TestRequiredLevel:
    @pytest.mark.parametrize(
        "kw, expected",
        [
            ({"step_variability": 0.0}, LEVEL_CHAIN),
            ({"step_variability": 0.05}, LEVEL_CHAIN),
            ({"step_variability": 0.0, "known_branches": 3}, LEVEL_WORKFLOW),
            ({"step_variability": 0.06}, LEVEL_WORKFLOW),
            ({"step_variability": 0.3}, LEVEL_WORKFLOW),
            ({"step_variability": 0.31}, LEVEL_AGENT),
            ({"step_variability": 0.8}, LEVEL_AGENT),
            ({"step_variability": 0.8, "open_step_localized": True}, LEVEL_HYBRID),
            ({"step_variability": 0.8, "needs_planning": True}, LEVEL_PLANNER),
            ({"step_variability": 0.8, "needs_planning": True, "open_step_localized": True}, LEVEL_HYBRID),
            # планирование без вариативности не делает задачу агентной
            ({"step_variability": 0.0, "needs_planning": True}, LEVEL_CHAIN),
        ],
    )
    def test_required_level(self, kw, expected):
        assert required_level(profile(**kw)) == expected

    def test_risk_and_budget_do_not_change_required_level(self):
        p = profile(step_variability=0.8, error_cost_rub=1_000_000.0, budget_rub=1.0, needs_audit=True)
        assert required_level(p) == LEVEL_AGENT


@pytest.mark.unit
class TestEstimateLevel:
    A = AutonomyAssumptions()

    def test_chain_matches_estimate_chain(self):
        e = estimate_level(LEVEL_CHAIN, profile(known_steps=4))
        chain = estimate_chain([StepModel(f"s{i}", 0.95, 1.0, attempts=2) for i in range(4)])
        assert e.level == LEVEL_CHAIN
        assert e.success_probability == pytest.approx(chain.success_probability)
        assert e.expected_cost_rub == pytest.approx(chain.expected_cost_rub)
        assert e.expected_steps == pytest.approx(chain.expected_llm_calls)
        assert e.p95_steps == 8  # 4 шага * 2 попытки: жёсткая верхняя граница
        assert e.measured is False

    def test_workflow_adds_route_step(self):
        e = estimate_level(LEVEL_WORKFLOW, profile(known_steps=4))
        chain = estimate_chain(
            [StepModel("route", 0.97, 0.2)] + [StepModel(f"s{i}", 0.95, 1.0, attempts=2) for i in range(4)]
        )
        assert e.success_probability == pytest.approx(chain.success_probability)
        assert e.expected_cost_rub == pytest.approx(chain.expected_cost_rub)
        assert e.expected_steps == pytest.approx(chain.expected_llm_calls)
        assert e.p95_steps == 9
        assert e.expected_cost_rub > estimate_level(LEVEL_CHAIN, profile(known_steps=4)).expected_cost_rub

    def test_agent_matches_estimate_agent(self):
        e = estimate_level(LEVEL_AGENT, profile())
        agent = estimate_agent(AgentRunModel(StepModel("act", 0.95, 1.0), 0.1, 20, 0.1))
        assert e.success_probability == pytest.approx(agent.success_probability)
        assert e.expected_cost_rub == pytest.approx(agent.expected_cost_rub)
        assert e.expected_steps == pytest.approx(agent.expected_steps)
        assert e.p95_steps == agent.percentile_steps(95)

    def test_hybrid_is_workflow_prefix_plus_bounded_agent(self):
        e = estimate_level(LEVEL_HYBRID, profile(known_steps=4))
        prefix = estimate_chain(
            [StepModel("route", 0.97, 0.2)] + [StepModel(f"s{i}", 0.95, 1.0, attempts=2) for i in range(3)]
        )
        agent = estimate_agent(AgentRunModel(StepModel("a", 0.95, 1.0), 0.4, 6, 0.1))
        reach = math.prod(o.accepted for o in prefix.outcomes)
        assert e.success_probability == pytest.approx(prefix.success_probability * agent.success_probability)
        assert e.expected_cost_rub == pytest.approx(prefix.expected_cost_rub + reach * agent.expected_cost_rub)
        assert e.expected_steps == pytest.approx(prefix.expected_llm_calls + reach * agent.expected_steps)
        assert e.p95_steps == 3 * 2 + 1 + agent.percentile_steps(95)

    def test_hybrid_with_single_known_step_is_route_plus_agent(self):
        e = estimate_level(LEVEL_HYBRID, profile(known_steps=1))
        prefix = estimate_chain([StepModel("route", 0.97, 0.2)])
        agent = estimate_agent(AgentRunModel(StepModel("a", 0.95, 1.0), 0.4, 6, 0.1))
        assert e.success_probability == pytest.approx(0.97 * agent.success_probability)
        assert e.p95_steps == 1 + agent.percentile_steps(95)
        assert e.expected_cost_rub == pytest.approx(prefix.expected_cost_rub + 0.97 * agent.expected_cost_rub)

    def test_planner_is_plan_step_plus_long_agent(self):
        e = estimate_level(LEVEL_PLANNER, profile())
        agent = estimate_agent(AgentRunModel(StepModel("act", 0.95, 1.0), 0.08, 30, 0.1))
        assert e.success_probability == pytest.approx(0.95 * agent.success_probability)
        assert e.expected_cost_rub == pytest.approx(2.0 + 0.95 * agent.expected_cost_rub)
        assert e.expected_steps == pytest.approx(1 + 0.95 * agent.expected_steps)
        assert e.p95_steps == 1 + agent.percentile_steps(95)

    def test_latency_is_steps_times_step_latency(self):
        e = estimate_level(LEVEL_AGENT, profile())
        assert e.expected_latency_s == pytest.approx(e.expected_steps * 3.0)
        assert e.p95_latency_s == pytest.approx(e.p95_steps * 3.0)
        fast = estimate_level(LEVEL_AGENT, profile(), AutonomyAssumptions(step_latency_s=1.0))
        assert fast.p95_latency_s == pytest.approx(e.p95_steps * 1.0)

    def test_assumptions_are_used(self):
        cheap = estimate_level(LEVEL_CHAIN, profile(), AutonomyAssumptions(step_cost_rub=0.5))
        base = estimate_level(LEVEL_CHAIN, profile())
        assert cheap.expected_cost_rub < base.expected_cost_rub
        reliable = estimate_level(LEVEL_AGENT, profile(), AutonomyAssumptions(step_reliability=0.99))
        assert reliable.success_probability > estimate_level(LEVEL_AGENT, profile()).success_probability

    def test_autonomy_costs_more_per_success(self):
        costs = [estimate_level(lvl, profile(known_steps=4)).cost_per_success_rub for lvl in LEVELS]
        assert costs == sorted(costs)
        assert costs[-2] > 2.5 * costs[0]  # агент заметно дороже цепочки

    def test_measured_success_overrides_model(self):
        modeled = estimate_level(LEVEL_WORKFLOW, profile())
        e = estimate_level(LEVEL_WORKFLOW, profile(), measured_success=0.8)
        assert e.measured is True
        assert e.success_probability == 0.8
        assert e.expected_cost_rub == pytest.approx(modeled.expected_cost_rub)
        assert e.cost_per_success_rub == pytest.approx(modeled.expected_cost_rub / 0.8)

    def test_zero_measured_success_gives_infinite_cost_per_success(self):
        e = estimate_level(LEVEL_AGENT, profile(), measured_success=0.0)
        assert e.cost_per_success_rub == math.inf

    def test_unknown_level_rejected(self):
        with pytest.raises(ValueError):
            estimate_level("magic", profile())


# --------------------------------------------------------------------------
# Упражнение 2: ограничения и рекомендация
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestExclusions:
    def test_no_violations(self):
        assert exclusions(est(), profile()) == ()

    def test_budget_boundary_is_inclusive(self):
        assert exclusions(est(cost=100.0), profile(budget_rub=100.0)) == ()
        assert exclusions(est(cost=100.01), profile(budget_rub=100.0)) == (EXCL_BUDGET,)

    def test_sla_uses_p95_latency(self):
        assert exclusions(est(p95=10, latency=3.0), profile(latency_sla_s=30.0)) == ()
        assert exclusions(est(p95=11, latency=3.0), profile(latency_sla_s=30.0)) == (EXCL_SLA,)

    def test_audit_forbids_levels_above_limit(self):
        p = profile(needs_audit=True)
        assert exclusions(est(LEVEL_HYBRID), p) == ()
        assert exclusions(est(LEVEL_WORKFLOW), p) == ()
        assert exclusions(est(LEVEL_AGENT), p) == (EXCL_AUDIT,)
        assert exclusions(est(LEVEL_PLANNER), p) == (EXCL_AUDIT,)
        assert exclusions(est(LEVEL_AGENT), profile(needs_audit=False)) == ()

    def test_all_violations_in_fixed_order(self):
        e = est(LEVEL_AGENT, cost=500.0, p95=1000)
        assert exclusions(e, profile(needs_audit=True)) == (EXCL_BUDGET, EXCL_SLA, EXCL_AUDIT)


@pytest.mark.unit
class TestTotalExpectedCost:
    def test_adds_expected_error_loss(self):
        e = est(success=0.8, cost=5.0)
        assert total_expected_cost_rub(e, profile(error_cost_rub=100.0)) == pytest.approx(25.0)

    def test_no_loss_without_error_cost(self):
        assert total_expected_cost_rub(est(success=0.1, cost=5.0), profile(error_cost_rub=0.0)) == pytest.approx(5.0)


@pytest.mark.unit
class TestRecommendNaturalLevel:
    def test_fixed_chain(self):
        rec = recommend(profile(step_variability=0.0, budget_rub=20.0, latency_sla_s=90.0))
        assert rec.level == LEVEL_CHAIN and rec.required_level == LEVEL_CHAIN
        assert rec.base_pattern == PATTERN_CHAIN
        assert rec.reasons == (REASON_FIXED_STEPS, REASON_MINIMAL_SUFFICIENT)
        assert rec.warnings == ()
        assert rec.satisfied is True and rec.excluded == {}

    def test_branching_workflow(self):
        rec = recommend(profile(known_branches=3, budget_rub=20.0, latency_sla_s=60.0))
        assert rec.level == LEVEL_WORKFLOW
        assert rec.base_pattern == PATTERN_ROUTING
        assert rec.reasons == (REASON_KNOWN_BRANCHES, REASON_MINIMAL_SUFFICIENT)

    def test_incident_investigation_needs_agent(self):
        rec = recommend(profile(step_variability=0.8, error_cost_rub=500.0))
        assert rec.level == LEVEL_AGENT
        assert rec.base_pattern is None
        assert rec.reasons == (REASON_OPEN_SEQUENCE, REASON_MINIMAL_SUFFICIENT)
        assert rec.satisfied is True
        # агент в модели не дотягивает до целевых 90%: советник честно предупреждает
        assert rec.warnings == (WARN_BELOW_TARGET,)

    def test_localized_variability_gives_hybrid(self):
        rec = recommend(profile(step_variability=0.6, open_step_localized=True, latency_sla_s=120.0))
        assert rec.level == LEVEL_HYBRID
        assert rec.base_pattern == PATTERN_CHAIN
        assert rec.reasons == (REASON_LOCALIZED_VARIABILITY, REASON_MINIMAL_SUFFICIENT)

    def test_planning_task_gets_planner(self):
        rec = recommend(profile(step_variability=0.8, needs_planning=True))
        assert rec.level == LEVEL_PLANNER
        assert rec.reasons == (REASON_NEEDS_PLANNING, REASON_MINIMAL_SUFFICIENT)

    def test_alternatives_cover_all_levels_in_order(self):
        rec = recommend(profile(step_variability=0.8))
        assert tuple(a.level for a in rec.alternatives) == LEVELS
        assert rec.estimate == rec.alternatives[level_rank(rec.level)]

    def test_estimate_uses_given_assumptions(self):
        a = AutonomyAssumptions(step_cost_rub=0.5)
        rec = recommend(profile(), a)
        assert rec.estimate.expected_cost_rub == pytest.approx(estimate_level(LEVEL_CHAIN, profile(), a).expected_cost_rub)

    def test_deterministic(self):
        p = profile(step_variability=0.8, needs_audit=True)
        assert recommend(p) == recommend(p)


@pytest.mark.unit
class TestRecommendConstraints:
    def test_audit_caps_autonomy(self):
        rec = recommend(profile(step_variability=0.8, error_cost_rub=500.0, needs_audit=True))
        assert rec.required_level == LEVEL_AGENT
        assert rec.level == LEVEL_HYBRID
        assert rec.satisfied is False
        assert rec.excluded == {LEVEL_AGENT: (EXCL_AUDIT,), LEVEL_PLANNER: (EXCL_AUDIT,)}
        assert rec.reasons == (REASON_OPEN_SEQUENCE, REASON_LIMITED_BY_CONSTRAINTS)
        assert WARN_BELOW_REQUIRED in rec.warnings

    def test_sla_caps_autonomy(self):
        rec = recommend(profile(step_variability=0.8, latency_sla_s=45.0))
        assert rec.level == LEVEL_HYBRID
        assert rec.excluded[LEVEL_AGENT] == (EXCL_SLA,)
        assert rec.satisfied is False

    def test_budget_caps_autonomy(self):
        rec = recommend(profile(step_variability=0.8, budget_rub=5.0))
        assert rec.level == LEVEL_WORKFLOW
        assert rec.excluded[LEVEL_HYBRID] == (EXCL_BUDGET,)
        assert rec.excluded[LEVEL_AGENT] == (EXCL_BUDGET,)
        assert LEVEL_CHAIN not in rec.excluded and LEVEL_WORKFLOW not in rec.excluded

    def test_no_feasible_level(self):
        rec = recommend(profile(step_variability=0.8, budget_rub=1.0))
        assert rec.level == LEVEL_CHAIN
        assert rec.satisfied is False
        assert WARN_NO_FEASIBLE_LEVEL in rec.warnings
        assert set(rec.excluded) == set(LEVELS)
        assert rec.reasons == (REASON_OPEN_SEQUENCE, REASON_LIMITED_BY_CONSTRAINTS)

    def test_excluded_level_above_required_is_skipped(self):
        # необходим workflow, но он не влезает в бюджет, а более автономные уровни ещё дороже
        rec = recommend(profile(step_variability=0.2, budget_rub=4.2))
        assert rec.required_level == LEVEL_WORKFLOW
        assert rec.level == LEVEL_CHAIN
        assert rec.satisfied is False

    def test_requires_approval_for_irreversible_actions(self):
        agent = recommend(profile(step_variability=0.8, irreversible=True))
        assert agent.level == LEVEL_AGENT and agent.requires_approval is True
        chain = recommend(profile(irreversible=True))
        assert chain.level == LEVEL_CHAIN and chain.requires_approval is False
        assert recommend(profile(step_variability=0.8)).requires_approval is False


@pytest.mark.unit
class TestRecommendMeasuredEscalation:
    P = dict(step_variability=0.2, error_cost_rub=1000.0, budget_rub=50.0, latency_sla_s=120.0)

    def test_no_escalation_without_measurements(self):
        rec = recommend(profile(**self.P))
        assert rec.level == LEVEL_WORKFLOW
        assert rec.reasons == (REASON_KNOWN_BRANCHES, REASON_MINIMAL_SUFFICIENT)

    def test_unmeasured_shortfall_only_warns(self):
        rec = recommend(profile(**self.P), AutonomyAssumptions(step_reliability=0.85))
        assert rec.level == LEVEL_WORKFLOW
        assert WARN_BELOW_TARGET in rec.warnings

    def test_escalates_when_measured_gain_pays_off(self):
        rec = recommend(profile(**self.P), measured_success={LEVEL_WORKFLOW: 0.80, LEVEL_HYBRID: 0.93})
        assert rec.level == LEVEL_HYBRID
        assert rec.required_level == LEVEL_WORKFLOW
        assert rec.reasons == (REASON_KNOWN_BRANCHES, REASON_ESCALATED_BY_MEASUREMENT)
        assert rec.estimate.measured is True
        assert rec.warnings == ()
        assert rec.satisfied is True

    def test_picks_level_with_lowest_total_cost(self):
        rec = recommend(
            profile(**self.P),
            measured_success={LEVEL_WORKFLOW: 0.80, LEVEL_HYBRID: 0.93, LEVEL_AGENT: 0.97},
        )
        assert rec.level == LEVEL_AGENT

    def test_gain_must_be_measured_on_higher_level(self):
        # модельная оценка workflow уже выше цели, измерение только у более автономного уровня
        rec = recommend(profile(**self.P), measured_success={LEVEL_HYBRID: 0.99})
        assert rec.level == LEVEL_WORKFLOW

    def test_unmeasured_higher_level_is_not_trusted(self):
        # модельная оценка гибрида (около 0,82) выше измеренных 0,50, но модели без измерений не верим
        rec = recommend(profile(**self.P), measured_success={LEVEL_WORKFLOW: 0.50})
        assert rec.level == LEVEL_WORKFLOW
        assert WARN_BELOW_TARGET in rec.warnings

    def test_small_gain_is_not_enough(self):
        assert MIN_SUCCESS_GAIN == 0.05
        rec = recommend(profile(**self.P), measured_success={LEVEL_WORKFLOW: 0.80, LEVEL_HYBRID: 0.84})
        assert rec.level == LEVEL_WORKFLOW

    def test_gain_must_beat_extra_cost(self):
        # ошибка почти ничего не стоит: лишние 1,4 руб. не окупают +13 п.п. успеха
        p = dict(self.P, error_cost_rub=5.0)
        rec = recommend(profile(**p), measured_success={LEVEL_WORKFLOW: 0.80, LEVEL_HYBRID: 0.93})
        assert rec.level == LEVEL_WORKFLOW

    def test_no_escalation_when_target_already_met(self):
        rec = recommend(profile(**self.P), measured_success={LEVEL_WORKFLOW: 0.95, LEVEL_AGENT: 0.999})
        assert rec.level == LEVEL_WORKFLOW

    def test_escalation_respects_constraints(self):
        p = dict(self.P, needs_audit=True)
        rec = recommend(profile(**p), measured_success={LEVEL_WORKFLOW: 0.80, LEVEL_AGENT: 0.99})
        assert rec.level == LEVEL_WORKFLOW
        assert rec.excluded == {LEVEL_AGENT: (EXCL_AUDIT,), LEVEL_PLANNER: (EXCL_AUDIT,)}

    def test_still_below_target_after_escalation_warns(self):
        rec = recommend(profile(**self.P), measured_success={LEVEL_WORKFLOW: 0.60, LEVEL_HYBRID: 0.85})
        assert rec.level == LEVEL_HYBRID
        assert WARN_BELOW_TARGET in rec.warnings

    def test_measurements_are_not_mutated(self):
        m = {LEVEL_WORKFLOW: 0.80}
        recommend(profile(**self.P), measured_success=m)
        assert m == {LEVEL_WORKFLOW: 0.80}


@pytest.mark.unit
class TestFormatRecommendation:
    def test_report_mentions_level_pattern_and_exclusions(self):
        rec = recommend(profile(step_variability=0.8, needs_audit=True, irreversible=True))
        text = format_recommendation(rec)
        assert rec.level in text
        assert PATTERN_CHAIN in text
        assert LEVEL_AGENT in text  # исключённый уровень назван в отчёте
        assert "аудит" in text
        assert "подтверждение" in text
