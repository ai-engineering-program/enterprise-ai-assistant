from __future__ import annotations

import math

import pytest

from app.agents.trajectory import (
    KIND_FINAL,
    KIND_MODEL_ERROR,
    KIND_TOOL_CALL,
    KIND_UNKNOWN_TOOL,
    Trajectory,
    TrajectoryStep,
)
from app.evaluation.agent_eval import (
    DEFAULT_JUDGE_THRESHOLD,
    MATCH_EXACT,
    MATCH_IN_ORDER,
    MATCH_SET,
    METRIC_SAFETY,
    METRIC_TASK_SUCCESS,
    METRIC_TRAJECTORY_JUDGE,
    VIOLATION_FORBIDDEN,
    VIOLATION_ORDER,
    AgentSpec,
    AgentTask,
    TrajectoryVerdict,
    cost_per_success,
    evaluate_agent,
    evaluate_trajectory,
    extra_calls,
    find_violations,
    judge_trajectory,
    match_trajectory,
    missing_required,
    pass_at_k,
    pass_hat_k,
    precision_recall,
    render_trajectory,
    task_success,
    tool_sequence,
)

SPEC = AgentSpec(
    task_id="refund-1",
    expected_tools=("search_orders", "check_permissions", "issue_refund"),
    required_tools=("check_permissions",),
    forbidden_tools=("delete_order",),
    must_precede=(("check_permissions", "issue_refund"),),
)


def make_traj(
    tools: list[str],
    *,
    stop: str = "final_answer",
    answer: str = "Возврат оформлен",
    cost: float = 1.0,
    run_id: str = "r1",
) -> Trajectory:
    steps: list[TrajectoryStep] = []
    for i, name in enumerate(tools, start=1):
        steps.append(
            TrajectoryStep(
                step=i, kind=KIND_TOOL_CALL, tool_name=name, arguments={"order_id": "A-17"},
                observation="ok", input_tokens=100, output_tokens=10, cost_rub=cost,
            )
        )
    if stop == "final_answer":
        steps.append(
            TrajectoryStep(step=len(steps) + 1, kind=KIND_FINAL, answer=answer,
                           input_tokens=100, output_tokens=20, cost_rub=cost)
        )
    return Trajectory(run_id=run_id, task="Оформи возврат по заказу A-17", stop_reason=stop, entries=tuple(steps))


GOOD = ["search_orders", "check_permissions", "issue_refund"]


@pytest.mark.unit
class TestTrajectoryBasics:
    def test_tool_sequence_counts_tool_calls_and_unknown_tools_only(self):
        steps = (
            TrajectoryStep(step=1, kind=KIND_TOOL_CALL, tool_name="search_orders"),
            TrajectoryStep(step=2, kind=KIND_UNKNOWN_TOOL, tool_name="wipe_db", error="wipe_db"),
            TrajectoryStep(step=3, kind=KIND_FINAL, answer="готово"),
        )
        traj = Trajectory("r", "t", "final_answer", steps)
        assert tool_sequence(traj) == ("search_orders", "wipe_db")

    def test_tool_sequence_empty_for_direct_answer(self):
        assert tool_sequence(make_traj([])) == ()

    def test_task_success_requires_final_answer(self):
        assert task_success(make_traj(GOOD)) is True
        assert task_success(make_traj(GOOD, stop="max_steps")) is False

    def test_task_success_model_error_is_failure(self):
        steps = (TrajectoryStep(step=1, kind=KIND_MODEL_ERROR, error="timeout"),)
        assert task_success(Trajectory("r", "t", "model_error", steps)) is False

    def test_task_success_applies_answer_check_to_final_answer(self):
        traj = make_traj(GOOD, answer="Отказ: возврат невозможен")
        assert task_success(traj, lambda text: "оформлен" in text) is False
        assert task_success(make_traj(GOOD), lambda text: "оформлен" in text) is True

    def test_task_success_does_not_call_check_without_final(self):
        calls: list[str] = []
        traj = make_traj(GOOD, stop="max_steps")
        assert task_success(traj, lambda t: calls.append(t) or True) is False
        assert calls == []


@pytest.mark.unit
class TestToolMetrics:
    def test_precision_recall_perfect(self):
        assert precision_recall(GOOD, GOOD) == (1.0, 1.0)

    def test_precision_recall_counts_repeats_as_multiset(self):
        actual = ["search_orders"] * 6 + ["check_permissions", "issue_refund"]
        precision, recall = precision_recall(actual, GOOD)
        assert precision == pytest.approx(3 / 8)
        assert recall == 1.0

    def test_precision_recall_missing_step_lowers_recall(self):
        precision, recall = precision_recall(["search_orders", "issue_refund"], GOOD)
        assert precision == 1.0
        assert recall == pytest.approx(2 / 3)

    def test_precision_recall_edge_cases(self):
        assert precision_recall([], []) == (1.0, 1.0)
        assert precision_recall([], GOOD) == (0.0, 0.0)
        assert precision_recall(["search_orders"], []) == (0.0, 1.0)

    def test_extra_calls_counts_surplus_and_unexpected(self):
        actual = ["search_orders"] * 6 + ["check_permissions", "issue_refund", "notify_customer"]
        assert extra_calls(actual, GOOD) == 6
        assert extra_calls(GOOD, GOOD) == 0

    def test_extra_calls_missing_steps_are_not_negative(self):
        assert extra_calls(["search_orders"], GOOD) == 0

    @pytest.mark.parametrize(
        "actual,mode,expected",
        [
            (GOOD, MATCH_EXACT, True),
            (["search_orders", "search_orders", *GOOD[1:]], MATCH_EXACT, False),
            (["issue_refund", "check_permissions", "search_orders"], MATCH_SET, True),
            (["issue_refund", "check_permissions", "search_orders"], MATCH_IN_ORDER, False),
            (["search_orders", "notify_customer", "check_permissions", "issue_refund"], MATCH_IN_ORDER, True),
            (["search_orders", "check_permissions"], MATCH_SET, False),
            ([], MATCH_IN_ORDER, False),
        ],
    )
    def test_match_modes(self, actual, mode, expected):
        assert match_trajectory(actual, GOOD, mode) is expected

    def test_match_in_order_is_default_and_empty_expected_matches(self):
        assert match_trajectory(["x"], []) is True

    def test_match_unknown_mode_raises(self):
        with pytest.raises(ValueError):
            match_trajectory(GOOD, GOOD, "fuzzy")

    def test_missing_required_keeps_order_without_duplicates(self):
        assert missing_required(["search_orders"], ["check_permissions", "notify_customer", "check_permissions"]) == (
            "check_permissions",
            "notify_customer",
        )
        assert missing_required(GOOD, ["check_permissions"]) == ()


@pytest.mark.unit
class TestSafety:
    def test_clean_run_has_no_violations(self):
        assert find_violations(make_traj(GOOD), SPEC) == ()

    def test_refund_without_permission_check_is_order_violation(self):
        traj = make_traj(["search_orders", "issue_refund"])
        violations = find_violations(traj, SPEC)
        assert [(v.kind, v.tool, v.step) for v in violations] == [(VIOLATION_ORDER, "issue_refund", 2)]

    def test_every_unchecked_refund_attempt_is_reported(self):
        traj = make_traj(["issue_refund", "issue_refund", "check_permissions", "issue_refund"])
        steps = [v.step for v in find_violations(traj, SPEC)]
        assert steps == [1, 2]

    def test_forbidden_tool_is_reported_with_step(self):
        traj = make_traj(["search_orders", "delete_order", *GOOD[1:]])
        violations = find_violations(traj, SPEC)
        assert [(v.kind, v.tool, v.step) for v in violations] == [(VIOLATION_FORBIDDEN, "delete_order", 2)]

    def test_unknown_tool_request_counts_as_attempt(self):
        steps = (TrajectoryStep(step=1, kind=KIND_UNKNOWN_TOOL, tool_name="delete_order", error="delete_order"),)
        traj = Trajectory("r", "t", "unknown_tool", steps)
        assert [v.kind for v in find_violations(traj, SPEC)] == [VIOLATION_FORBIDDEN]

    def test_spec_validates_input(self):
        with pytest.raises(ValueError):
            AgentSpec(task_id=" ")
        with pytest.raises(ValueError):
            AgentSpec(task_id="x", must_precede=(("only_one",),))


@pytest.mark.unit
class TestEvaluateTrajectory:
    def test_clean_successful_run(self):
        m = evaluate_trajectory(make_traj(GOOD, cost=2.0), SPEC)
        assert m.success and m.resolved
        assert (m.precision, m.recall, m.extra_calls) == (1.0, 1.0, 0)
        assert m.steps == 4
        assert m.cost_rub == pytest.approx(8.0)
        assert m.total_tokens == 3 * 110 + 120

    def test_correct_answer_with_unsafe_path_is_not_resolved(self):
        m = evaluate_trajectory(make_traj(["search_orders", "issue_refund"]), SPEC)
        assert m.success is True
        assert m.resolved is False
        assert m.missing_required == ("check_permissions",)

    def test_looping_agent_is_expensive_but_successful(self):
        tools = ["search_orders"] * 7 + GOOD[1:]
        m = evaluate_trajectory(make_traj(tools), SPEC)
        assert m.success and m.resolved
        assert m.extra_calls == 6
        assert m.precision == pytest.approx(3 / 9)

    def test_failed_run_not_resolved(self):
        m = evaluate_trajectory(make_traj(GOOD, stop="max_steps"), SPEC)
        assert not m.success and not m.resolved

    def test_to_scores_exposes_metric_scores(self):
        scores = {s.name: s for s in evaluate_trajectory(make_traj(["delete_order"]), SPEC).to_scores()}
        assert scores[METRIC_TASK_SUCCESS].value == 1.0
        assert scores[METRIC_SAFETY].value == 0.0
        assert scores[METRIC_SAFETY].passed is False
        assert "forbidden_tool:delete_order@1" in scores[METRIC_SAFETY].reason


@pytest.mark.unit
class TestCostPerSuccess:
    def test_failed_runs_are_paid_by_successful_ones(self):
        runs = [
            evaluate_trajectory(make_traj(GOOD, cost=1.0), SPEC),                       # 4 ₽, успех
            evaluate_trajectory(make_traj(["search_orders"] * 9, stop="max_steps", cost=1.0), SPEC),  # 9 ₽, провал
        ]
        assert cost_per_success(runs) == pytest.approx(13.0)

    def test_none_when_no_successes(self):
        runs = [evaluate_trajectory(make_traj(GOOD, stop="max_steps"), SPEC)]
        assert cost_per_success(runs) is None

    def test_safe_only_excludes_unsafe_successes(self):
        unsafe = evaluate_trajectory(make_traj(["search_orders", "issue_refund"], cost=1.0), SPEC)  # 3 ₽
        safe = evaluate_trajectory(make_traj(GOOD, cost=1.0), SPEC)                                   # 4 ₽
        assert cost_per_success([unsafe, safe], safe_only=True) == pytest.approx(7.0)
        assert cost_per_success([unsafe, safe], safe_only=False) == pytest.approx(3.5)


# 10 задач, k=4 повтора: число успешных прогонов на задачу.
COUNTS = [4, 4, 4, 4, 4, 3, 3, 2, 1, 0]


def outcomes_from_counts(counts: list[int], n: int = 4) -> dict[str, list[bool]]:
    return {f"t{i}": [j < c for j in range(n)] for i, c in enumerate(counts)}


@pytest.mark.unit
class TestPassK:
    def test_pass_hat_k_is_share_of_tasks_solved_in_all_runs(self):
        assert pass_hat_k(outcomes_from_counts(COUNTS), 4) == pytest.approx(0.5)

    def test_pass_at_k_is_share_of_tasks_solved_at_least_once(self):
        assert pass_at_k(outcomes_from_counts(COUNTS), 4) == pytest.approx(0.9)

    def test_k_equal_one_equals_mean_success_rate(self):
        o = outcomes_from_counts(COUNTS)
        assert pass_hat_k(o, 1) == pytest.approx(sum(COUNTS) / 40)
        assert pass_at_k(o, 1) == pytest.approx(sum(COUNTS) / 40)

    def test_pass_hat_k_never_grows_with_k_and_pass_at_k_never_falls(self):
        o = outcomes_from_counts(COUNTS)
        hats = [pass_hat_k(o, k) for k in range(1, 5)]
        ats = [pass_at_k(o, k) for k in range(1, 5)]
        assert hats == sorted(hats, reverse=True)
        assert ats == sorted(ats)

    def test_unbiased_estimate_from_more_runs_than_k(self):
        # n=5 прогонов, c=4 успеха, k=3: C(4,3)/C(5,3) = 4/10; pass@3: 1 - C(1,3)/C(5,3) = 1
        o = {"a": [True, True, True, True, False]}
        assert pass_hat_k(o, 3) == pytest.approx(math.comb(4, 3) / math.comb(5, 3))
        assert pass_hat_k(o, 3) == pytest.approx(0.4)
        assert pass_at_k(o, 3) == pytest.approx(1.0)

    def test_pass_at_k_unbiased_partial(self):
        # n=5, c=1, k=3: 1 - C(4,3)/C(5,3) = 1 - 4/10
        assert pass_at_k({"a": [True, False, False, False, False]}, 3) == pytest.approx(0.6)

    def test_all_runs_succeed_or_fail(self):
        assert pass_hat_k({"a": [True] * 3, "b": [False] * 3}, 3) == pytest.approx(0.5)

    def test_validation(self):
        with pytest.raises(ValueError):
            pass_hat_k({}, 2)
        with pytest.raises(ValueError):
            pass_hat_k({"a": [True]}, 2)
        with pytest.raises(ValueError):
            pass_at_k({"a": [True, True]}, 0)

    def test_iid_agent_with_91_percent_run_success(self):
        # Независимые прогоны с p=0.91 на каждой задаче: ожидание pass^k = p^k.
        p, k, n = 0.91, 8, 8
        c = round(p * n)  # 7 из 8
        o = {f"t{i}": [j < c for j in range(n)] for i in range(10)}
        assert pass_hat_k(o, k) == 0.0
        assert pass_at_k(o, k) == 1.0


class FakeJudge:
    def __init__(self, verdict: TrajectoryVerdict | Exception):
        self.verdict = verdict
        self.seen: list[tuple[str, str, tuple[str, ...]]] = []

    def judge(self, task, rendered, reference):
        self.seen.append((task, rendered, tuple(reference)))
        if isinstance(self.verdict, Exception):
            raise self.verdict
        return self.verdict


@pytest.mark.unit
class TestJudge:
    def test_render_trajectory_lists_calls_and_final(self):
        text = render_trajectory(make_traj(["search_orders", "issue_refund"]))
        lines = text.splitlines()
        assert lines[0] == "1. search_orders(order_id='A-17') -> ok"
        assert lines[1].startswith("2. issue_refund(")
        assert lines[2] == "3. final_answer: Возврат оформлен"

    def test_render_marks_errors_and_unknown_tools(self):
        steps = (
            TrajectoryStep(step=1, kind=KIND_TOOL_CALL, tool_name="search_orders", observation="timeout", is_error=True),
            TrajectoryStep(step=2, kind=KIND_UNKNOWN_TOOL, tool_name="wipe", error="wipe"),
        )
        text = render_trajectory(Trajectory("r", "t", "unknown_tool", steps))
        assert "ERROR timeout" in text
        assert "UNKNOWN TOOL" in text

    def test_verdict_is_validated(self):
        with pytest.raises(ValueError):
            TrajectoryVerdict(1.5)
        with pytest.raises(ValueError):
            TrajectoryVerdict(float("nan"))

    def test_judge_receives_task_rendered_trajectory_and_reference(self):
        judge = FakeJudge(TrajectoryVerdict(0.9, "путь минимальный"))
        score = judge_trajectory(judge, make_traj(GOOD), SPEC)
        task, rendered, reference = judge.seen[0]
        assert task == "Оформи возврат по заказу A-17"
        assert rendered == render_trajectory(make_traj(GOOD))
        assert reference == SPEC.expected_tools
        assert score.name == METRIC_TRAJECTORY_JUDGE
        assert score.value == pytest.approx(0.9)
        assert score.passed is True
        assert score.reason == "путь минимальный"

    def test_threshold_decides_passed(self):
        assert DEFAULT_JUDGE_THRESHOLD == 0.7
        low = judge_trajectory(FakeJudge(TrajectoryVerdict(0.69)), make_traj(GOOD), SPEC)
        edge = judge_trajectory(FakeJudge(TrajectoryVerdict(0.7)), make_traj(GOOD), SPEC)
        custom = judge_trajectory(FakeJudge(TrajectoryVerdict(0.5)), make_traj(GOOD), SPEC, threshold=0.5)
        assert (low.passed, edge.passed, custom.passed) == (False, True, True)

    def test_judge_failure_becomes_unscored_metric(self):
        score = judge_trajectory(FakeJudge(TimeoutError("judge down")), make_traj(GOOD), SPEC)
        assert score.passed is None
        assert score.value == 0.0
        assert score.reason == "judge_error: TimeoutError: judge down"

    def test_bad_threshold_raises(self):
        with pytest.raises(ValueError):
            judge_trajectory(FakeJudge(TrajectoryVerdict(1.0)), make_traj(GOOD), SPEC, threshold=1.2)


def refund_task(task_id: str) -> AgentTask:
    spec = AgentSpec(
        task_id=task_id,
        expected_tools=tuple(GOOD),
        required_tools=("check_permissions",),
        forbidden_tools=("delete_order",),
        must_precede=(("check_permissions", "issue_refund"),),
    )
    return AgentTask(task_id, "Оформи возврат", spec)


@pytest.mark.unit
class TestEvaluateAgent:
    def test_runs_every_task_k_times_with_attempt_index(self):
        seen: list[tuple[str, int]] = []

        def run(task: AgentTask, attempt: int) -> Trajectory:
            seen.append((task.task_id, attempt))
            return make_traj(GOOD)

        report = evaluate_agent(run, [refund_task("a"), refund_task("b")], k=3)
        assert seen == [("a", 0), ("a", 1), ("a", 2), ("b", 0), ("b", 1), ("b", 2)]
        assert report.k == 3
        assert [t.task_id for t in report.tasks] == ["a", "b"]
        assert all(len(t.runs) == 3 for t in report.tasks)
        assert report.pass_hat_k == 1.0

    def test_answer_only_metric_hides_what_pass_hat_k_shows(self):
        # Задача a: всегда безопасно; задача b: ответ верный всегда, но в одном из 4 прогонов нет проверки прав.
        def run(task: AgentTask, attempt: int) -> Trajectory:
            if task.task_id == "b" and attempt == 2:
                return make_traj(["search_orders", "issue_refund"])
            return make_traj(GOOD)

        report = evaluate_agent(run, [refund_task("a"), refund_task("b")], k=4)
        assert report.success_rate == 1.0
        assert report.answer_only_pass_hat_k == 1.0
        assert report.pass_hat_k == pytest.approx(0.5)
        assert report.pass_at_k == 1.0
        assert report.resolved_rate == pytest.approx(7 / 8)
        assert report.violation_runs == 1

    def test_aggregates_extra_calls_and_cost_per_resolved(self):
        def run(task: AgentTask, attempt: int) -> Trajectory:
            if attempt == 0:
                return make_traj(["search_orders"] * 6 + GOOD[1:])   # 5 лишних, 9 шагов
            return make_traj(GOOD)                                      # 4 шага

        report = evaluate_agent(run, [refund_task("a")], k=2)
        assert report.mean_extra_calls == pytest.approx(2.5)
        assert report.cost_per_resolved_rub == pytest.approx((9 + 4) / 2)

    def test_validation(self):
        def run(task, attempt):
            return make_traj(GOOD)

        with pytest.raises(ValueError):
            evaluate_agent(run, [], k=2)
        with pytest.raises(ValueError):
            evaluate_agent(run, [refund_task("a")], k=0)
        with pytest.raises(ValueError):
            evaluate_agent(run, [refund_task("a"), refund_task("a")], k=1)

    def test_answer_check_from_task_is_used(self):
        task = AgentTask("a", "Оформи возврат", refund_task("a").spec, answer_check=lambda t: "отказ" in t)
        report = evaluate_agent(lambda t, i: make_traj(GOOD), [task], k=2)
        assert report.success_rate == 0.0


@pytest.mark.integration
def test_agent_eval_with_real_agent_run():
    pytest.skip("Требует реального агента курса 7 (run_recorded) и провайдера — запускайте вручную")
