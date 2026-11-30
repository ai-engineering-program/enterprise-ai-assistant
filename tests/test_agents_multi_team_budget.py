import pytest

from app.agents.multi.messages import HandoffDepthError, TaskMessage
from app.agents.multi.team_budget import (
    DEFAULT_MAX_CHILDREN,
    DEFAULT_MAX_DEPTH,
    DEFAULT_MAX_SUBAGENTS,
    DIM_COST_RUB,
    DIM_LLM_CALLS,
    DIM_SECONDS,
    DIM_TOKENS,
    DIM_TOOL_CALLS,
    ClosedTaskError,
    DuplicateTaskError,
    InsufficientBudgetError,
    Share,
    SubagentLimitError,
    TeamBudget,
    TeamBudgetError,
    TeamLimits,
    TeamNotAdmittedError,
    UnknownTaskError,
    Usage,
    admit_team,
    fair_shares,
    team_share_from_estimate,
)
from app.agents.multi.topology import TopologyEstimate
from app.routing.budget import BLOCK, DOWNGRADE, NORMAL, SCOPE_TENANT, BudgetStatus


# --- фикстуры и помощники ---------------------------------------------------------------------


class FakeClock:
    """Инъекция часов: время двигается только вручную."""

    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class FakeLedger:
    """Минимальный двойник BudgetLedger курса 5: возвращает заданный статус и запоминает списания."""

    def __init__(self, *, state=NORMAL, spent=0.0, limit=1000.0, quota_exceeded=False) -> None:
        self.status = BudgetStatus(
            scope=SCOPE_TENANT,
            ident="support",
            state=state,
            spent_rub=spent,
            limit_rub=limit,
            hard_stop=True,
            quota_exceeded=quota_exceeded,
        )
        self.recorded: list[tuple[str, str, float]] = []

    def evaluate(self, tenant: str, user: str = "") -> BudgetStatus:
        return self.status

    def record(self, tenant: str, user: str, cost_rub: float) -> None:
        self.recorded.append((tenant, user, cost_rub))


TOTAL = Share(tokens=100_000, llm_calls=40, tool_calls=80, cost_rub=100.0, seconds=60.0)


def make(total: Share = TOTAL, limits: TeamLimits | None = None, clock: FakeClock | None = None):
    clock = clock or FakeClock()
    budget = TeamBudget(total, limits, clock=clock)
    budget.open_root("root")
    return budget, clock


def share(fraction: float, seconds: float = 30.0) -> Share:
    s = TOTAL.scaled(fraction)
    return Share(s.tokens, s.llm_calls, s.tool_calls, s.cost_rub, seconds)


def task(task_id: str, parent: str, depth: int) -> TaskMessage:
    return TaskMessage(
        task_id=task_id,
        parent_task_id=parent,
        sender="supervisor",
        recipient="researcher",
        objective="Найти условия возврата",
        handoff_depth=depth,
    )


# --- Share, Usage, TeamLimits ---------------------------------------------------------------------


@pytest.mark.unit
class TestShare:
    def test_negative_dimension_rejected(self):
        for field in (DIM_TOKENS, DIM_LLM_CALLS, DIM_TOOL_CALLS, DIM_COST_RUB, DIM_SECONDS):
            with pytest.raises(ValueError):
                Share(**{field: -1})

    def test_zero_share_is_valid(self):
        assert Share().tokens == 0

    def test_scaled_applies_to_every_dimension(self):
        half = TOTAL.scaled(0.5)
        assert half == Share(tokens=50_000, llm_calls=20, tool_calls=40, cost_rub=50.0, seconds=30.0)

    def test_scaled_rounds_integers_down(self):
        part = Share(tokens=101, llm_calls=7, tool_calls=3, cost_rub=10.0, seconds=9.0).scaled(0.5)
        assert (part.tokens, part.llm_calls, part.tool_calls) == (50, 3, 1)
        assert part.cost_rub == pytest.approx(5.0)
        assert part.seconds == pytest.approx(4.5)

    def test_scaled_bounds(self):
        assert TOTAL.scaled(1.0) == TOTAL
        assert TOTAL.scaled(0.0) == Share()
        for bad in (-0.1, 1.01):
            with pytest.raises(ValueError):
                TOTAL.scaled(bad)

    def test_pooled_excludes_seconds(self):
        assert TOTAL.pooled() == Usage(100_000, 40, 80, 100.0)


@pytest.mark.unit
class TestUsage:
    def test_plus_and_minus_clamped(self):
        a = Usage(10, 2, 3, 1.5)
        b = Usage(4, 5, 0, 2.0)
        assert a.plus(b) == Usage(14, 7, 3, 3.5)
        assert a.minus(b) == Usage(6, 0, 3, 0.0)

    def test_negative_rejected(self):
        with pytest.raises(ValueError):
            Usage(tokens=-1)


@pytest.mark.unit
class TestTeamLimits:
    def test_defaults(self):
        limits = TeamLimits()
        assert (limits.max_depth, limits.max_subagents, limits.max_children) == (
            DEFAULT_MAX_DEPTH,
            DEFAULT_MAX_SUBAGENTS,
            DEFAULT_MAX_CHILDREN,
        )
        assert limits.max_calls_per_window is None

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"max_depth": -1},
            {"max_subagents": -1},
            {"max_children": -1},
            {"max_calls_per_window": 0},
            {"max_calls_per_window": -5},
            {"window_s": 0},
        ],
    )
    def test_invalid_values_rejected(self, kwargs):
        with pytest.raises(ValueError):
            TeamLimits(**kwargs)

    def test_zero_depth_is_valid(self):
        assert TeamLimits(max_depth=0).max_depth == 0


# --- дерево и выделение долей ---------------------------------------------------------------------


@pytest.mark.unit
class TestRootAndAllocate:
    def test_open_root(self):
        budget, clock = make()
        root = budget.node("root")
        assert root.depth == 0
        assert root.parent_task_id == ""
        assert root.allocated == TOTAL
        assert root.deadline == pytest.approx(clock.now + 60.0)
        assert budget.remaining("root") == TOTAL

    def test_second_root_rejected(self):
        budget, _ = make()
        with pytest.raises(TeamBudgetError):
            budget.open_root("another")

    def test_unknown_task(self):
        budget, _ = make()
        with pytest.raises(UnknownTaskError):
            budget.remaining("nope")
        with pytest.raises(UnknownTaskError):
            budget.allocate("nope", "w1", share(0.1))

    def test_allocate_lends_from_parent(self):
        budget, _ = make()
        child = budget.allocate("root", "w1", share(0.25))
        assert child.parent_task_id == "root"
        assert child.depth == 1
        left = budget.remaining("root")
        assert left.tokens == 75_000
        assert left.llm_calls == 30
        assert left.tool_calls == 60
        assert left.cost_rub == pytest.approx(75.0)
        mine = budget.remaining("w1")
        assert (mine.tokens, mine.llm_calls, mine.tool_calls) == (25_000, 10, 20)
        assert mine.cost_rub == pytest.approx(25.0)
        assert budget.node("root").children == ["w1"]
        assert budget.subagents_launched == 1

    def test_children_cannot_exceed_parent(self):
        budget, _ = make()
        budget.allocate("root", "w1", share(0.4))
        budget.allocate("root", "w2", share(0.4))
        with pytest.raises(InsufficientBudgetError):
            budget.allocate("root", "w3", share(0.4))
        assert budget.allocate("root", "w3", share(0.2)).task_id == "w3"

    @pytest.mark.parametrize(
        "field", [DIM_TOKENS, DIM_LLM_CALLS, DIM_TOOL_CALLS, DIM_COST_RUB]
    )
    def test_each_pooled_dimension_is_checked(self, field):
        budget, _ = make()
        too_much = Share(**{field: getattr(TOTAL, field) + 1, DIM_SECONDS: 10.0})
        with pytest.raises(InsufficientBudgetError, match=field):
            budget.allocate("root", "w1", too_much)

    def test_failed_allocation_changes_nothing(self):
        budget, _ = make()
        before = budget.remaining("root")
        with pytest.raises(InsufficientBudgetError):
            budget.allocate("root", "w1", Share(tokens=10**9, seconds=1.0))
        assert budget.remaining("root") == before
        assert budget.subagents_launched == 0
        assert budget.node("root").children == []
        with pytest.raises(UnknownTaskError):
            budget.node("w1")

    def test_duplicate_task_id(self):
        budget, _ = make()
        budget.allocate("root", "w1", share(0.1))
        with pytest.raises(DuplicateTaskError):
            budget.allocate("root", "w1", share(0.1))

    def test_cannot_allocate_from_closed_parent(self):
        budget, _ = make()
        budget.allocate("root", "w1", share(0.3))
        budget.release("w1")
        with pytest.raises(ClosedTaskError):
            budget.allocate("w1", "w1a", share(0.1))

    def test_zero_share_child_is_allowed(self):
        budget, _ = make()
        budget.allocate("root", "w1", Share(seconds=5.0))
        assert budget.remaining("root") == TOTAL


@pytest.mark.unit
class TestStructuralLimits:
    def test_depth_limit_raises_handoff_depth_error(self):
        budget, _ = make(limits=TeamLimits(max_depth=2))
        budget.allocate("root", "d1", share(0.5))
        budget.allocate("d1", "d2", share(0.2))
        with pytest.raises(HandoffDepthError):
            budget.allocate("d2", "d3", share(0.05))
        with pytest.raises(UnknownTaskError):
            budget.node("d3")
        assert budget.subagents_launched == 2

    def test_depth_zero_forbids_subagents(self):
        budget, _ = make(limits=TeamLimits(max_depth=0))
        with pytest.raises(HandoffDepthError):
            budget.allocate("root", "w1", share(0.1))

    def test_max_children_per_agent(self):
        budget, _ = make(limits=TeamLimits(max_children=3, max_subagents=50))
        for i in range(3):
            budget.allocate("root", f"w{i}", share(0.1))
        with pytest.raises(SubagentLimitError):
            budget.allocate("root", "w3", share(0.1))
        # другой родитель имеет свои 3 места
        budget.allocate("w0", "w0a", share(0.05))

    def test_children_are_counted_even_after_release(self):
        budget, _ = make(limits=TeamLimits(max_children=2, max_subagents=50))
        budget.allocate("root", "w1", share(0.1))
        budget.release("w1")
        budget.allocate("root", "w2", share(0.1))
        budget.release("w2")
        with pytest.raises(SubagentLimitError):
            budget.allocate("root", "w3", share(0.1))

    def test_team_wide_subagent_limit(self):
        budget, _ = make(limits=TeamLimits(max_subagents=3, max_children=10, max_depth=3))
        budget.allocate("root", "a", share(0.2))
        budget.allocate("root", "b", share(0.2))
        budget.allocate("a", "a1", share(0.05))
        with pytest.raises(SubagentLimitError):
            budget.allocate("b", "b1", share(0.05))
        assert budget.subagents_launched == 3

    def test_fan_out_of_fan_out_is_stopped(self):
        """Супервизор с 8 исследователями, каждый из которых хочет ещё по 8, упирается в лимиты."""
        budget, _ = make(limits=TeamLimits(max_depth=2, max_children=4, max_subagents=10))
        launched = 0
        for i in range(8):
            try:
                budget.allocate("root", f"r{i}", share(0.1))
                launched += 1
            except SubagentLimitError:
                break
        assert launched == 4
        for j in range(8):
            try:
                budget.allocate("r0", f"r0_{j}", share(0.01))
            except SubagentLimitError:
                break
        assert budget.subagents_launched <= 10


@pytest.mark.unit
class TestDeadline:
    def test_seconds_are_not_pooled(self):
        budget, _ = make()
        budget.allocate("root", "w1", Share(llm_calls=1, seconds=50.0))
        budget.allocate("root", "w2", Share(llm_calls=1, seconds=50.0))
        assert budget.remaining("w1").seconds == pytest.approx(50.0)
        assert budget.remaining("w2").seconds == pytest.approx(50.0)

    def test_remaining_seconds_follow_clock(self):
        budget, clock = make()
        budget.allocate("root", "w1", Share(llm_calls=1, seconds=20.0))
        clock.advance(15.0)
        assert budget.remaining("w1").seconds == pytest.approx(5.0)
        assert budget.remaining("root").seconds == pytest.approx(45.0)
        clock.advance(100.0)
        assert budget.remaining("w1").seconds == 0.0
        assert budget.remaining("root").seconds == 0.0

    def test_child_deadline_cannot_outlive_parent(self):
        budget, clock = make()
        clock.advance(50.0)
        child = budget.allocate("root", "w1", Share(llm_calls=1, seconds=30.0))
        assert child.deadline == pytest.approx(budget.node("root").deadline)
        assert budget.remaining("w1").seconds == pytest.approx(10.0)

    def test_no_allocation_after_parent_deadline(self):
        budget, clock = make()
        clock.advance(61.0)
        with pytest.raises(InsufficientBudgetError, match="seconds"):
            budget.allocate("root", "w1", Share(llm_calls=1, seconds=5.0))


# --- списания и возврат долей ---------------------------------------------------------------------


@pytest.mark.unit
class TestCharge:
    def test_charge_reduces_remaining_and_is_ok(self):
        budget, _ = make()
        budget.allocate("root", "w1", share(0.25))
        verdict = budget.charge("w1", Usage(tokens=5_000, llm_calls=2, tool_calls=3, cost_rub=4.0))
        assert verdict.ok
        assert verdict.exhausted == ()
        assert verdict.remaining.tokens == 20_000
        assert verdict.remaining.llm_calls == 8
        assert verdict.remaining.tool_calls == 17
        assert verdict.remaining.cost_rub == pytest.approx(21.0)
        assert budget.node("w1").used == Usage(5_000, 2, 3, 4.0)

    def test_charge_does_not_touch_parent_before_release(self):
        budget, _ = make()
        budget.allocate("root", "w1", share(0.25))
        before = budget.remaining("root")
        budget.charge("w1", Usage(llm_calls=3))
        assert budget.remaining("root") == before

    def test_exhausted_dimension_is_reported(self):
        budget, _ = make()
        budget.allocate("root", "w1", Share(tokens=1000, llm_calls=3, tool_calls=5, cost_rub=2.0, seconds=30.0))
        budget.charge("w1", Usage(llm_calls=2))
        verdict = budget.charge("w1", Usage(llm_calls=1))
        assert verdict.exhausted == (DIM_LLM_CALLS,)
        assert not verdict.ok
        assert verdict.remaining.llm_calls == 0
        assert verdict.remaining.tokens == 1000

    def test_overrun_is_recorded_not_hidden(self):
        budget, _ = make()
        budget.allocate("root", "w1", Share(tokens=100, llm_calls=2, tool_calls=1, cost_rub=1.0, seconds=30.0))
        verdict = budget.charge("w1", Usage(tokens=250, llm_calls=2, tool_calls=0, cost_rub=0.5))
        assert DIM_TOKENS in verdict.exhausted
        assert verdict.remaining.tokens == 0
        assert budget.node("w1").used.tokens == 250
        assert budget.team_spent().tokens == 250

    def test_several_dimensions_exhausted_in_dimension_order(self):
        budget, _ = make()
        budget.allocate("root", "w1", Share(tokens=100, llm_calls=2, tool_calls=2, cost_rub=1.0, seconds=30.0))
        verdict = budget.charge("w1", Usage(tokens=100, llm_calls=2, tool_calls=0, cost_rub=0.0))
        assert verdict.exhausted == (DIM_TOKENS, DIM_LLM_CALLS)

    def test_zero_grant_dimension_is_exhausted_only_when_used(self):
        budget, _ = make()
        budget.allocate("root", "w1", Share(tokens=1000, llm_calls=5, tool_calls=0, cost_rub=5.0, seconds=30.0))
        assert budget.charge("w1", Usage(llm_calls=1)).ok
        verdict = budget.charge("w1", Usage(tool_calls=1))
        assert verdict.exhausted == (DIM_TOOL_CALLS,)

    def test_deadline_marks_seconds_exhausted(self):
        budget, clock = make()
        budget.allocate("root", "w1", Share(tokens=1000, llm_calls=5, tool_calls=5, cost_rub=5.0, seconds=10.0))
        clock.advance(11.0)
        verdict = budget.charge("w1", Usage(llm_calls=1))
        assert verdict.exhausted == (DIM_SECONDS,)

    def test_charge_unknown_and_closed(self):
        budget, _ = make()
        with pytest.raises(UnknownTaskError):
            budget.charge("nope", Usage(llm_calls=1))
        budget.allocate("root", "w1", share(0.1))
        budget.release("w1")
        with pytest.raises(ClosedTaskError):
            budget.charge("w1", Usage(llm_calls=1))

    def test_team_spent_is_sum_over_all_agents(self):
        budget, _ = make()
        budget.allocate("root", "w1", share(0.3))
        budget.allocate("root", "w2", share(0.3))
        budget.charge("root", Usage(llm_calls=1, cost_rub=1.0))
        budget.charge("w1", Usage(llm_calls=4, cost_rub=2.0))
        budget.charge("w2", Usage(llm_calls=5, cost_rub=3.0))
        budget.release("w1")
        spent = budget.team_spent()
        assert spent.llm_calls == 10
        assert spent.cost_rub == pytest.approx(6.0)

    def test_negotiation_loop_stops_at_llm_calls_limit(self):
        """Агент и критик спорят: каждый раунд стоит два вызова. Общая доля пары обрывает спор."""
        budget, _ = make()
        budget.allocate("root", "pair", Share(tokens=50_000, llm_calls=6, tool_calls=6, cost_rub=10.0, seconds=30.0))
        rounds = 0
        while True:
            rounds += 1
            verdict = budget.charge("pair", Usage(tokens=1000, llm_calls=2, cost_rub=0.5))
            if not verdict.ok:
                break
        assert rounds == 3
        assert verdict.exhausted == (DIM_LLM_CALLS,)


@pytest.mark.unit
class TestRelease:
    def test_unspent_share_returns_to_parent(self):
        budget, _ = make()
        budget.allocate("root", "w1", share(0.5))
        budget.charge("w1", Usage(tokens=10_000, llm_calls=5, tool_calls=10, cost_rub=12.0))
        returned = budget.release("w1")
        assert returned.tokens == 40_000
        assert returned.llm_calls == 15
        assert returned.tool_calls == 30
        assert returned.cost_rub == pytest.approx(38.0)
        assert returned.seconds == 0.0
        left = budget.remaining("root")
        assert left.tokens == 90_000
        assert left.llm_calls == 35
        assert left.cost_rub == pytest.approx(88.0)

    def test_returned_share_can_be_reallocated(self):
        budget, _ = make()
        budget.allocate("root", "w1", share(0.6))
        with pytest.raises(InsufficientBudgetError):
            budget.allocate("root", "w2", share(0.6))
        budget.release("w1")
        assert budget.allocate("root", "w2", share(0.6)).task_id == "w2"

    def test_spent_rolls_up_to_parent(self):
        budget, _ = make()
        budget.allocate("root", "w1", share(0.3))
        budget.charge("w1", Usage(llm_calls=7, cost_rub=6.0))
        budget.release("w1")
        assert budget.node("root").used == Usage(0, 7, 0, 6.0)
        assert budget.node("root").lent == Usage()
        assert budget.remaining("root").llm_calls == 33

    def test_release_is_idempotent(self):
        budget, _ = make()
        budget.allocate("root", "w1", share(0.5))
        first = budget.release("w1")
        again = budget.release("w1")
        assert first.llm_calls == 20
        assert again == Share()
        assert budget.remaining("root") == TOTAL

    def test_closed_node_has_nothing_left(self):
        budget, _ = make()
        budget.allocate("root", "w1", share(0.5))
        budget.release("w1")
        assert budget.remaining("w1") == Share()
        assert budget.node("w1").closed

    def test_release_closes_descendants_first(self):
        budget, _ = make(limits=TeamLimits(max_depth=3))
        budget.allocate("root", "a", share(0.5))
        budget.allocate("a", "a1", share(0.2))
        budget.charge("a1", Usage(llm_calls=4, cost_rub=3.0))
        budget.charge("a", Usage(llm_calls=1, cost_rub=1.0))
        budget.release("a")
        assert budget.node("a1").closed
        assert budget.node("a").closed
        assert budget.node("root").used == Usage(0, 5, 0, 4.0)
        assert budget.remaining("root").llm_calls == 35
        assert budget.remaining("root").cost_rub == pytest.approx(96.0)

    def test_overrun_reduces_parent_pool(self):
        budget, _ = make()
        budget.allocate("root", "w1", Share(tokens=1000, llm_calls=2, tool_calls=2, cost_rub=1.0, seconds=30.0))
        budget.charge("w1", Usage(llm_calls=5))
        returned = budget.release("w1")
        assert returned.llm_calls == 0
        assert budget.remaining("root").llm_calls == 35

    def test_conservation_of_pooled_budget(self):
        budget, _ = make(limits=TeamLimits(max_depth=3))
        budget.allocate("root", "a", share(0.4))
        budget.allocate("root", "b", share(0.3))
        budget.allocate("a", "a1", share(0.1))
        budget.charge("a1", Usage(tokens=3_000, llm_calls=2, tool_calls=1, cost_rub=2.5))
        budget.charge("b", Usage(tokens=7_000, llm_calls=6, tool_calls=2, cost_rub=4.0))
        budget.release("a1")
        budget.release("a")
        budget.release("b")
        root = budget.node("root")
        left = budget.remaining("root")
        spent = budget.team_spent()
        assert left.tokens + root.used.tokens + root.lent.tokens == TOTAL.tokens
        assert left.llm_calls + root.used.llm_calls + root.lent.llm_calls == TOTAL.llm_calls
        assert left.cost_rub + root.used.cost_rub + root.lent.cost_rub == pytest.approx(TOTAL.cost_rub)
        # то, что списали листья, дошло до корня целиком
        assert root.used.llm_calls == 8 and spent.llm_calls == 8

    def test_release_root_closes_everything(self):
        budget, _ = make(limits=TeamLimits(max_depth=3))
        budget.allocate("root", "a", share(0.4))
        budget.allocate("a", "a1", share(0.1))
        budget.charge("a1", Usage(llm_calls=2))
        returned = budget.release("root")
        assert all(budget.node(t).closed for t in ("root", "a", "a1"))
        assert returned.llm_calls == 38
        assert budget.remaining("root") == Share()


@pytest.mark.unit
class TestAllocateForTask:
    def test_allocates_by_task_message(self):
        budget, _ = make()
        node = budget.allocate_for_task(task("r1", "root", 1), share(0.2))
        assert node.task_id == "r1" and node.parent_task_id == "root" and node.depth == 1

    def test_root_task_has_no_parent(self):
        budget, _ = make()
        with pytest.raises(ValueError):
            budget.allocate_for_task(task("r1", "", 0), share(0.2))

    def test_depth_mismatch_rejected(self):
        budget, _ = make()
        with pytest.raises(ValueError):
            budget.allocate_for_task(task("r1", "root", 2), share(0.2))
        with pytest.raises(UnknownTaskError):
            budget.node("r1")

    def test_depth_over_limit_is_handoff_depth_error(self):
        budget, _ = make(limits=TeamLimits(max_depth=1))
        budget.allocate_for_task(task("r1", "root", 1), share(0.3))
        with pytest.raises(HandoffDepthError):
            budget.allocate_for_task(task("r2", "r1", 2), share(0.1))

    def test_unknown_parent(self):
        budget, _ = make()
        with pytest.raises(UnknownTaskError):
            budget.allocate_for_task(task("r1", "ghost", 1), share(0.2))


# --- лимит провайдера -------------------------------------------------------------------------------


@pytest.mark.unit
class TestProviderWindow:
    def test_unlimited_by_default(self):
        budget, _ = make()
        assert all(budget.try_acquire_call() for _ in range(1000))
        assert budget.retry_after_s() == 0.0

    def test_limit_in_window(self):
        budget, clock = make(limits=TeamLimits(max_calls_per_window=3, window_s=60.0))
        assert [budget.try_acquire_call() for _ in range(5)] == [True, True, True, False, False]

    def test_window_slides(self):
        budget, clock = make(limits=TeamLimits(max_calls_per_window=2, window_s=10.0))
        assert budget.try_acquire_call()
        clock.advance(4.0)
        assert budget.try_acquire_call()
        assert not budget.try_acquire_call()
        clock.advance(5.9)     # с первого вызова прошло 9.9 с
        assert not budget.try_acquire_call()
        clock.advance(0.1)     # ровно 10 с: первый вызов вышел из окна
        assert budget.try_acquire_call()
        assert not budget.try_acquire_call()

    def test_denied_attempts_do_not_extend_the_block(self):
        budget, clock = make(limits=TeamLimits(max_calls_per_window=1, window_s=10.0))
        assert budget.try_acquire_call()
        for _ in range(5):
            clock.advance(1.0)
            assert not budget.try_acquire_call()
        clock.advance(5.0)
        assert budget.try_acquire_call()

    def test_retry_after(self):
        budget, clock = make(limits=TeamLimits(max_calls_per_window=2, window_s=10.0))
        budget.try_acquire_call()
        clock.advance(3.0)
        assert budget.retry_after_s() == 0.0
        budget.try_acquire_call()
        clock.advance(2.0)
        assert budget.retry_after_s() == pytest.approx(5.0)
        clock.advance(5.0)
        assert budget.retry_after_s() == 0.0

    def test_team_share_protects_provider_for_others(self):
        """Команда из 8 исследователей получает не более N вызовов в окно: остальное остаётся другим."""
        budget, _ = make(limits=TeamLimits(max_calls_per_window=10, window_s=60.0))
        granted = sum(budget.try_acquire_call() for _ in range(8 * 5))
        assert granted == 10


# --- доли по оценке, равный делёж и бюджет тенанта --------------------------------------------------------


def topology_estimate(calls=10.0, cost=20.0, latency=12.0) -> TopologyEstimate:
    return TopologyEstimate(
        kind="supervisor_workers",
        name="research",
        agents_count=4,
        messages=6,
        success_probability=0.9,
        expected_llm_calls=calls,
        expected_cost_rub=cost,
        critical_path_latency_s=latency,
        stages=(),
        failure_points=(),
    )


@pytest.mark.unit
class TestFairShares:
    def test_equal_split_with_reserve(self):
        parts = fair_shares(Share(tokens=1000, llm_calls=20, tool_calls=40, cost_rub=100.0, seconds=50.0), 4)
        assert len(parts) == 4
        for part in parts:
            assert part.tokens == 200
            assert part.llm_calls == 4
            assert part.tool_calls == 8
            assert part.cost_rub == pytest.approx(20.0)

    def test_deadline_is_not_divided(self):
        parts = fair_shares(Share(tokens=1000, llm_calls=20, seconds=50.0), 5, reserve_fraction=0.2)
        assert all(p.seconds == pytest.approx(40.0) for p in parts)

    def test_sum_never_exceeds_free_minus_reserve(self):
        free = Share(tokens=1003, llm_calls=17, tool_calls=11, cost_rub=10.0, seconds=30.0)
        parts = fair_shares(free, 3, reserve_fraction=0.25)
        assert sum(p.tokens for p in parts) <= int(free.tokens * 0.75)
        assert sum(p.llm_calls for p in parts) <= int(free.llm_calls * 0.75)
        assert sum(p.tool_calls for p in parts) <= int(free.tool_calls * 0.75)
        assert sum(p.cost_rub for p in parts) <= free.cost_rub * 0.75 + 1e-9

    def test_zero_reserve_uses_whole_pool(self):
        parts = fair_shares(Share(llm_calls=12, seconds=10.0), 3, reserve_fraction=0.0)
        assert [p.llm_calls for p in parts] == [4, 4, 4]

    def test_invalid_arguments(self):
        with pytest.raises(ValueError):
            fair_shares(TOTAL, 0)
        with pytest.raises(ValueError):
            fair_shares(TOTAL, 2, reserve_fraction=1.0)
        with pytest.raises(ValueError):
            fair_shares(TOTAL, 2, reserve_fraction=-0.1)

    def test_shares_are_allocatable_in_one_go(self):
        budget, _ = make(limits=TeamLimits(max_children=8))
        parts = fair_shares(budget.remaining("root"), 8)
        for i, part in enumerate(parts):
            budget.allocate("root", f"r{i}", part)
        left = budget.remaining("root")
        assert left.llm_calls >= int(TOTAL.llm_calls * 0.2)
        assert left.cost_rub >= TOTAL.cost_rub * 0.2 - 1e-9


@pytest.mark.unit
class TestShareFromEstimate:
    def test_headroom_over_expected(self):
        s = team_share_from_estimate(topology_estimate(calls=10.0, cost=20.0, latency=12.0))
        assert s.llm_calls == 15
        assert s.tokens == 15 * 3000
        assert s.tool_calls == 30
        assert s.cost_rub == pytest.approx(30.0)
        assert s.seconds == pytest.approx(18.0)

    def test_custom_parameters(self):
        s = team_share_from_estimate(
            topology_estimate(calls=7.2, cost=10.0, latency=4.0),
            headroom=2.0,
            tokens_per_call=1000,
            tool_calls_per_llm_call=0.5,
        )
        assert s.llm_calls == 15            # ceil(14.4)
        assert s.tokens == 15_000
        assert s.tool_calls == 8            # ceil(7.5)
        assert s.cost_rub == pytest.approx(20.0)
        assert s.seconds == pytest.approx(8.0)

    def test_headroom_below_one_rejected(self):
        with pytest.raises(ValueError):
            team_share_from_estimate(topology_estimate(), headroom=0.9)

    def test_share_is_a_usable_root_budget(self):
        total = team_share_from_estimate(topology_estimate())
        budget = TeamBudget(total, clock=FakeClock())
        budget.open_root("root")
        assert budget.remaining("root").llm_calls == 15


@pytest.mark.unit
class TestAdmitAndSettle:
    def test_admit_passes_wanted_share_when_budget_is_wide(self):
        ledger = FakeLedger(spent=100.0, limit=1000.0)
        assert admit_team(ledger, "support", "u1", TOTAL) == TOTAL

    def test_admit_caps_cost_by_tenant_remainder(self):
        ledger = FakeLedger(state=DOWNGRADE, spent=960.0, limit=1000.0)
        got = admit_team(ledger, "support", "u1", TOTAL)
        assert got.cost_rub == pytest.approx(40.0)
        assert (got.tokens, got.llm_calls, got.tool_calls, got.seconds) == (
            TOTAL.tokens,
            TOTAL.llm_calls,
            TOTAL.tool_calls,
            TOTAL.seconds,
        )

    def test_admit_refuses_blocked_tenant(self):
        with pytest.raises(TeamNotAdmittedError):
            admit_team(FakeLedger(state=BLOCK, spent=1000.0), "support", "u1", TOTAL)

    def test_admit_refuses_when_hourly_quota_exceeded(self):
        with pytest.raises(TeamNotAdmittedError):
            admit_team(FakeLedger(quota_exceeded=True), "support", "u1", TOTAL)

    def test_admit_never_returns_negative_cost(self):
        got = admit_team(FakeLedger(state=DOWNGRADE, spent=1200.0, limit=1000.0), "support", "u1", TOTAL)
        assert got.cost_rub == 0.0

    def test_settle_writes_team_total_once(self):
        budget, _ = make()
        budget.allocate("root", "w1", share(0.3))
        budget.charge("root", Usage(cost_rub=1.5))
        budget.charge("w1", Usage(cost_rub=4.0))
        budget.release("root")
        ledger = FakeLedger()
        assert budget.settle(ledger, "support", "u1") == pytest.approx(5.5)
        assert ledger.recorded == [("support", "u1", pytest.approx(5.5))]
        assert budget.settle(ledger, "support", "u1") == 0.0
        assert len(ledger.recorded) == 1

    def test_settle_requires_closed_root(self):
        budget, _ = make()
        with pytest.raises(TeamBudgetError):
            budget.settle(FakeLedger(), "support", "u1")

    def test_settle_before_open_root(self):
        budget = TeamBudget(TOTAL, clock=FakeClock())
        with pytest.raises(TeamBudgetError):
            budget.settle(FakeLedger(), "support")

    def test_full_run_cost_goes_to_ledger_as_one_record(self):
        ledger = FakeLedger()
        wanted = team_share_from_estimate(topology_estimate())
        total = admit_team(ledger, "support", "u1", wanted)
        budget = TeamBudget(total, TeamLimits(max_children=4), clock=FakeClock())
        budget.open_root("root")
        for i, part in enumerate(fair_shares(budget.remaining("root"), 3)):
            budget.allocate("root", f"r{i}", part)
            budget.charge(f"r{i}", Usage(tokens=2000, llm_calls=2, cost_rub=1.0))
            budget.release(f"r{i}")
        budget.charge("root", Usage(llm_calls=1, cost_rub=0.5))
        budget.release("root")
        assert budget.settle(ledger, "support", "u1") == pytest.approx(3.5)
        assert len(ledger.recorded) == 1


# --- настоящий BudgetLedger курса 5 (нужны выполненные задания курса 5) --------------------------------------


@pytest.mark.integration
class TestWithRealLedger:
    """Запускайте после выполнения задания app/routing/budget.py курса 5: pytest -m integration."""

    def make_ledger(self, limit=100.0):
        from datetime import datetime

        from app.routing.budget import Budget, BudgetLedger, InMemorySpendStore

        return BudgetLedger(
            {"support": Budget(limit_rub=limit)},
            default_tenant_budget=Budget(limit_rub=10.0),
            store=InMemorySpendStore(),
            clock=lambda: datetime(2027, 2, 9, 12, 0),
        )

    def test_team_cost_lands_in_tenant_budget(self):
        ledger = self.make_ledger()
        budget, _ = make()
        budget.charge("root", Usage(llm_calls=3, cost_rub=12.5))
        budget.release("root")
        budget.settle(ledger, "support", "u1")
        assert ledger.spent("tenant", "support") == pytest.approx(12.5)

    def test_admit_uses_real_remainder(self):
        ledger = self.make_ledger(limit=100.0)
        ledger.record("support", "u1", 90.0)
        got = admit_team(ledger, "support", "u1", TOTAL)
        assert got.cost_rub == pytest.approx(10.0)

    def test_blocked_tenant_is_not_admitted(self):
        ledger = self.make_ledger(limit=100.0)
        ledger.record("support", "u1", 100.0)
        with pytest.raises(TeamNotAdmittedError):
            admit_team(ledger, "support", "u1", TOTAL)
