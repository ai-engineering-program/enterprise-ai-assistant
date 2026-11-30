from __future__ import annotations

import pytest

from app.agents.graph_guards import (
    DEFAULT_DEGRADED_MESSAGE,
    LOOP_AGENT,
    LOOP_REWRITE,
    NODE_DEGRADE,
    NODE_GUARD_AGENT,
    NODE_GUARD_REWRITE,
    OUTCOME_DEGRADED,
    PARTIAL_HEADER,
    REASON_MAX_ITERATIONS,
    REASON_TOKEN_BUDGET,
    REASON_UNKNOWN,
    ROUTE_CONTINUE,
    ROUTE_DEGRADE,
    GuardVerdict,
    LoopLimits,
    check_limits,
    degraded_update,
    guard_update,
    required_recursion_limit,
    route_after_guard,
    tokens_used,
)

LIMITS = LoopLimits(max_agent_steps=3, max_rewrites=2, max_total_tokens=1000)


@pytest.mark.unit
class TestLoopLimits:
    def test_defaults(self):
        limits = LoopLimits()
        assert (limits.max_agent_steps, limits.max_rewrites) == (6, 2)
        assert limits.max_total_tokens == 20_000
        assert limits.step_reserve_tokens == 0

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"max_agent_steps": 0},
            {"max_rewrites": -1},
            {"max_total_tokens": 0},
            {"step_reserve_tokens": -5},
        ],
    )
    def test_invalid_limits_rejected(self, kwargs):
        with pytest.raises(ValueError):
            LoopLimits(**kwargs)

    def test_zero_rewrites_is_allowed(self):
        assert LoopLimits(max_rewrites=0).max_rewrites == 0

    def test_tokens_used_sums_counters(self):
        assert tokens_used({"input_tokens": 700, "output_tokens": 50}) == 750
        assert tokens_used({}) == 0


@pytest.mark.unit
class TestCheckLimits:
    def test_agent_loop_below_limits_proceeds(self):
        verdict = check_limits({"agent_steps": 2, "input_tokens": 300}, LIMITS, loop=LOOP_AGENT)
        assert verdict == GuardVerdict(True)
        assert verdict.reason == ""

    def test_agent_loop_stops_at_step_cap(self):
        verdict = check_limits({"agent_steps": 3}, LIMITS, loop=LOOP_AGENT)
        assert (verdict.proceed, verdict.reason) == (False, REASON_MAX_ITERATIONS)

    def test_agent_loop_stops_above_step_cap(self):
        assert not check_limits({"agent_steps": 9}, LIMITS, loop=LOOP_AGENT).proceed

    def test_missing_counters_mean_zero(self):
        assert check_limits({}, LIMITS, loop=LOOP_AGENT).proceed
        assert check_limits({}, LIMITS, loop=LOOP_REWRITE).proceed

    def test_token_budget_counts_input_and_output(self):
        state = {"agent_steps": 1, "input_tokens": 800, "output_tokens": 200}
        verdict = check_limits(state, LIMITS, loop=LOOP_AGENT)
        assert (verdict.proceed, verdict.reason) == (False, REASON_TOKEN_BUDGET)

    def test_token_budget_just_below_cap_proceeds(self):
        state = {"input_tokens": 600, "output_tokens": 399}
        assert check_limits(state, LIMITS, loop=LOOP_AGENT).proceed

    def test_step_reserve_stops_before_budget_is_exhausted(self):
        limits = LoopLimits(max_total_tokens=1000, step_reserve_tokens=300)
        assert check_limits({"input_tokens": 600}, limits, loop=LOOP_AGENT).proceed
        verdict = check_limits({"input_tokens": 700}, limits, loop=LOOP_AGENT)
        assert (verdict.proceed, verdict.reason) == (False, REASON_TOKEN_BUDGET)

    def test_iterations_reported_before_tokens(self):
        state = {"agent_steps": 3, "input_tokens": 5000}
        assert check_limits(state, LIMITS, loop=LOOP_AGENT).reason == REASON_MAX_ITERATIONS

    def test_rewrite_loop_uses_rewrite_counter(self):
        assert check_limits({"rewrites": 1}, LIMITS, loop=LOOP_REWRITE).proceed
        verdict = check_limits({"rewrites": 2}, LIMITS, loop=LOOP_REWRITE)
        assert (verdict.proceed, verdict.reason) == (False, REASON_MAX_ITERATIONS)

    def test_loops_do_not_share_counters(self):
        # шаги агента не расходуют лимит переписываний и наоборот
        assert check_limits({"agent_steps": 3}, LIMITS, loop=LOOP_REWRITE).proceed
        assert check_limits({"rewrites": 2}, LIMITS, loop=LOOP_AGENT).proceed

    def test_zero_rewrites_degrades_on_first_failure(self):
        limits = LoopLimits(max_rewrites=0)
        assert not check_limits({}, limits, loop=LOOP_REWRITE).proceed

    def test_token_budget_is_shared_by_both_loops(self):
        state = {"input_tokens": 1200}
        assert check_limits(state, LIMITS, loop=LOOP_AGENT).reason == REASON_TOKEN_BUDGET
        assert check_limits(state, LIMITS, loop=LOOP_REWRITE).reason == REASON_TOKEN_BUDGET

    def test_unknown_loop_is_an_error(self):
        with pytest.raises(ValueError):
            check_limits({}, LIMITS, loop="unknown")

    def test_state_is_not_modified(self):
        state = {"agent_steps": 3, "input_tokens": 10}
        snapshot = dict(state)
        check_limits(state, LIMITS, loop=LOOP_AGENT)
        assert state == snapshot


@pytest.mark.unit
class TestGuardNode:
    def test_continue_update(self):
        update = guard_update({"agent_steps": 1}, LIMITS, loop=LOOP_AGENT)
        assert update == {"guard_route": ROUTE_CONTINUE, "trace": [NODE_GUARD_AGENT]}

    def test_degrade_update_carries_reason(self):
        update = guard_update({"agent_steps": 3}, LIMITS, loop=LOOP_AGENT)
        assert update == {
            "guard_route": ROUTE_DEGRADE,
            "degrade_reason": REASON_MAX_ITERATIONS,
            "trace": [NODE_GUARD_AGENT],
        }

    def test_rewrite_guard_trace_name(self):
        update = guard_update({"rewrites": 2}, LIMITS, loop=LOOP_REWRITE)
        assert update["trace"] == [NODE_GUARD_REWRITE]
        assert update["degrade_reason"] == REASON_MAX_ITERATIONS

    def test_continue_does_not_write_degrade_reason(self):
        assert "degrade_reason" not in guard_update({}, LIMITS, loop=LOOP_REWRITE)

    def test_node_names(self):
        assert NODE_GUARD_AGENT == "guard_agent"
        assert NODE_GUARD_REWRITE == "guard_rewrite"

    def test_guard_does_not_modify_state(self):
        state = {"agent_steps": 3, "trace": ["x"]}
        snapshot = {"agent_steps": 3, "trace": ["x"]}
        guard_update(state, LIMITS, loop=LOOP_AGENT)
        assert state == snapshot


@pytest.mark.unit
class TestRouteAfterGuard:
    def test_continue(self):
        assert route_after_guard({"guard_route": ROUTE_CONTINUE}) == ROUTE_CONTINUE

    def test_degrade(self):
        assert route_after_guard({"guard_route": ROUTE_DEGRADE}) == ROUTE_DEGRADE

    def test_missing_verdict_fails_closed(self):
        assert route_after_guard({}) == ROUTE_DEGRADE

    def test_garbage_verdict_fails_closed(self):
        assert route_after_guard({"guard_route": "go"}) == ROUTE_DEGRADE


@pytest.mark.unit
class TestDegradedUpdate:
    def test_without_observations_answer_is_the_message(self):
        update = degraded_update({"degrade_reason": REASON_MAX_ITERATIONS})
        assert update == {
            "answer": DEFAULT_DEGRADED_MESSAGE,
            "outcome": OUTCOME_DEGRADED,
            "degrade_reason": REASON_MAX_ITERATIONS,
            "trace": [NODE_DEGRADE],
        }

    def test_unknown_reason_when_state_has_none(self):
        assert degraded_update({})["degrade_reason"] == REASON_UNKNOWN

    def test_custom_message(self):
        assert degraded_update({}, message="Сервис занят")["answer"] == "Сервис занят"

    def test_partial_results_are_appended(self):
        state = {"degrade_reason": REASON_TOKEN_BUDGET, "observations": ["order_status: Заказ 42 отправлен"]}
        answer = degraded_update(state, message="M")["answer"]
        assert answer == f"M\n\n{PARTIAL_HEADER}\n- order_status: Заказ 42 отправлен"

    def test_only_last_observations_are_kept(self):
        state = {"observations": [f"t: {i}" for i in range(5)]}
        answer = degraded_update(state, message="M", max_partial=2)["answer"]
        assert "- t: 3" in answer and "- t: 4" in answer
        assert "- t: 2" not in answer and "- t: 0" not in answer

    def test_default_keeps_three_observations(self):
        state = {"observations": [f"t: {i}" for i in range(5)]}
        answer = degraded_update(state)["answer"]
        assert answer.count("\n- ") == 3

    def test_max_partial_zero_hides_observations(self):
        state = {"observations": ["t: секрет"]}
        assert degraded_update(state, message="M", max_partial=0)["answer"] == "M"

    def test_long_observation_is_clipped(self):
        update = degraded_update({"observations": ["t: " + "x" * 500]}, message="M")
        line = update["answer"].splitlines()[-1]
        assert line.startswith("- t: xxx")
        assert line.endswith("…")
        assert len(line) <= len("- ") + 200 + 1

    def test_blank_observations_are_skipped(self):
        update = degraded_update({"observations": ["", "   "]}, message="M")
        assert update["answer"] == "M"

    def test_state_is_not_modified(self):
        state = {"observations": ["a: b"], "degrade_reason": REASON_TOKEN_BUDGET}
        snapshot = {"observations": ["a: b"], "degrade_reason": REASON_TOKEN_BUDGET}
        degraded_update(state)
        assert state == snapshot


@pytest.mark.unit
class TestRequiredRecursionLimit:
    def test_plain_graph(self):
        # 3 супершага на каждое переписывание + 7 на остальные узлы худшего прогона
        assert required_recursion_limit(LoopLimits(max_rewrites=0), with_agent=False, margin=0) == 7
        assert required_recursion_limit(LoopLimits(max_rewrites=2), with_agent=False, margin=0) == 13

    def test_agent_graph(self):
        # 3 супершага на шаг агента, 3 на переписывание, 5 на остальные узлы
        limits = LoopLimits(max_agent_steps=6, max_rewrites=2)
        assert required_recursion_limit(limits, with_agent=True, margin=0) == 29
        assert required_recursion_limit(LoopLimits(max_agent_steps=1, max_rewrites=0), with_agent=True, margin=0) == 8

    def test_margin_is_added(self):
        limits = LoopLimits(max_agent_steps=2, max_rewrites=1)
        base = required_recursion_limit(limits, with_agent=True, margin=0)
        assert required_recursion_limit(limits, with_agent=True, margin=4) == base + 4

    def test_default_margin(self):
        limits = LoopLimits(max_agent_steps=2, max_rewrites=1)
        assert required_recursion_limit(limits, with_agent=True) == required_recursion_limit(
            limits, with_agent=True, margin=0
        ) + 3

    def test_negative_margin_rejected(self):
        with pytest.raises(ValueError):
            required_recursion_limit(LoopLimits(), with_agent=True, margin=-1)

    def test_grows_with_limits(self):
        small = required_recursion_limit(LoopLimits(max_agent_steps=2), with_agent=True)
        large = required_recursion_limit(LoopLimits(max_agent_steps=10), with_agent=True)
        assert large > small
