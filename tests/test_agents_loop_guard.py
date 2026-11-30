from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

import pytest

from app.agents.graph_guards import NODE_GUARD_AGENT, PARTIAL_HEADER, ROUTE_CONTINUE, ROUTE_DEGRADE
from app.agents.loop import (
    ROLE_ASSISTANT,
    ROLE_TOOL,
    ROLE_USER,
    Message,
    ModelTurn,
    Observation,
    StepEvent,
    StopReason,
    ToolCall,
)
from app.agents.loop_guard import (
    ACTION_CONTINUE,
    ACTION_HINT,
    ACTION_STOP,
    ACTION_SWITCH,
    GUARD_PREFIX,
    REASON_BUDGET_COST,
    REASON_BUDGET_STEPS,
    REASON_BUDGET_TIME,
    REASON_BUDGET_TOKENS,
    REASON_BUDGET_TOOL_CALLS,
    REASON_NO_PROGRESS,
    REASON_OSCILLATION,
    REASON_REPEAT,
    Directive,
    GuardConfig,
    GuardedModel,
    LoopGuard,
    LoopGuardStop,
    LoopSignal,
    RunBudget,
    RunUsage,
    StepRecord,
    ToolBlockedError,
    blocked_tools,
    call_fingerprint,
    check_budget,
    detect_loop,
    escalate,
    find_oscillation,
    guard_tools,
    loop_guard_update,
    partial_result,
    records_from_messages,
    repeat_count,
    result_fingerprint,
    route_after_loop_guard,
    run_guarded,
    stagnation,
)


# --------------------------------------------------------------------------
# Вспомогательные объекты: fake-модели, fake-инструменты, часы. Сети и реального времени нет.
# --------------------------------------------------------------------------


def make_record(step: int, tool: str, args: dict[str, Any], content: str, error: bool = False) -> StepRecord:
    call = ToolCall(tool, args)
    obs = Observation(tool, content, error)
    return StepRecord(step, tool, call_fingerprint(call), result_fingerprint(obs), error)


def make_records(spec: list[tuple[str, dict[str, Any], str]]) -> list[StepRecord]:
    return [make_record(i + 1, tool, args, content) for i, (tool, args, content) in enumerate(spec)]


class FakeClock:
    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class CyclingModel:
    """Просит инструменты по кругу из заданного списка вызовов; final_after шагов — финальный ответ."""

    def __init__(self, calls: list[ToolCall], *, final_after: int | None = None, in_tokens: int = 100, out_tokens: int = 20) -> None:
        self.calls = calls
        self.final_after = final_after
        self.in_tokens = in_tokens
        self.out_tokens = out_tokens
        self.seen: list[tuple[Message, ...]] = []

    def decide(self, messages):
        self.seen.append(tuple(messages))
        n = len(self.seen)
        if self.final_after is not None and n > self.final_after:
            return ModelTurn(final_answer="готово", input_tokens=self.in_tokens, output_tokens=self.out_tokens)
        return ModelTurn(tool_call=self.calls[(n - 1) % len(self.calls)], input_tokens=self.in_tokens, output_tokens=self.out_tokens)


class FinalModel:
    def decide(self, messages):
        return ModelTurn(final_answer="ответ резервной модели")


def fixed_tools() -> dict[str, Any]:
    return {
        "get_order": lambda args: "статус: в пути",
        "find_order": lambda args: "заказ 1001",
        "check_status": lambda args: "в пути",
    }


GET_ORDER = ToolCall("get_order", {"order_id": 1001})
QUIET = GuardConfig(budget=RunBudget(max_steps=40))


# --------------------------------------------------------------------------
# Задание 1: бюджет, отпечатки, детекторы, лестница реакций
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestRunBudget:
    def test_none_means_unlimited(self):
        b = RunBudget()
        assert b.max_steps is None and b.max_seconds is None

    @pytest.mark.parametrize("field", ["max_steps", "max_tool_calls", "max_tokens", "max_cost_rub", "max_seconds"])
    def test_negative_rejected_with_field_name(self, field):
        with pytest.raises(ValueError, match=field):
            RunBudget(**{field: -1})

    def test_zero_is_allowed(self):
        assert RunBudget(max_steps=0).max_steps == 0

    def test_from_share_maps_dimensions(self):
        from app.agents.multi.team_budget import Share

        b = RunBudget.from_share(Share(tokens=5000, llm_calls=8, tool_calls=12, cost_rub=3.5, seconds=30.0))
        assert (b.max_tokens, b.max_steps, b.max_tool_calls, b.max_cost_rub, b.max_seconds) == (5000, 8, 12, 3.5, 30.0)


@pytest.mark.unit
class TestGuardConfig:
    def test_defaults(self):
        c = GuardConfig()
        assert (c.repeat_threshold, c.no_progress_steps, c.ladder) == (3, 5, (ACTION_HINT, ACTION_SWITCH))
        assert c.budget.max_steps == 25

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"repeat_threshold": 1},
            {"oscillation_cycles": 1},
            {"max_period": 1},
            {"no_progress_steps": 1},
            {"window": 2},
            {"reserve_tokens": -1},
            {"reserve_cost_rub": -0.5},
            {"ladder": ("stop",)},
            {"ladder": (ACTION_HINT, ACTION_HINT)},
        ],
    )
    def test_invalid_rejected(self, kwargs):
        with pytest.raises(ValueError):
            GuardConfig(**kwargs)

    def test_empty_ladder_allowed(self):
        assert GuardConfig(ladder=()).ladder == ()


@pytest.mark.unit
class TestCheckBudget:
    BUDGET = RunBudget(max_steps=10, max_tool_calls=8, max_tokens=1000, max_cost_rub=5.0, max_seconds=60.0)

    def test_within_budget(self):
        assert check_budget(self.BUDGET, RunUsage(9, 7, 999, 4.9, 59.9)) is None

    @pytest.mark.parametrize(
        "usage, reason",
        [
            (RunUsage(steps=10), REASON_BUDGET_STEPS),
            (RunUsage(tool_calls=8), REASON_BUDGET_TOOL_CALLS),
            (RunUsage(tokens=1000), REASON_BUDGET_TOKENS),
            (RunUsage(cost_rub=5.0), REASON_BUDGET_COST),
            (RunUsage(seconds=60.0), REASON_BUDGET_TIME),
        ],
    )
    def test_each_dimension_is_reached_inclusively(self, usage, reason):
        assert check_budget(self.BUDGET, usage) == reason

    def test_order_of_dimensions(self):
        usage = RunUsage(steps=10, tool_calls=8, tokens=2000, cost_rub=9.0, seconds=99.0)
        assert check_budget(self.BUDGET, usage) == REASON_BUDGET_STEPS
        assert check_budget(self.BUDGET, RunUsage(tokens=2000, cost_rub=9.0, seconds=99.0)) == REASON_BUDGET_TOKENS

    def test_reserve_stops_before_overspend(self):
        usage = RunUsage(tokens=700, cost_rub=4.0)
        assert check_budget(self.BUDGET, usage) is None
        assert check_budget(self.BUDGET, usage, reserve_tokens=300) == REASON_BUDGET_TOKENS
        assert check_budget(self.BUDGET, usage, reserve_cost_rub=1.0) == REASON_BUDGET_COST

    def test_unlimited_dimensions_are_skipped(self):
        assert check_budget(RunBudget(), RunUsage(10**6, 10**6, 10**9, 10**6, 10**9)) is None

    def test_zero_limit_means_forbidden(self):
        assert check_budget(RunBudget(max_tool_calls=0), RunUsage()) == REASON_BUDGET_TOOL_CALLS


@pytest.mark.unit
class TestFingerprints:
    def test_call_ignores_key_order_and_float_int(self):
        a = call_fingerprint(ToolCall("refund", {"order_id": 7, "amount": 1500}))
        b = call_fingerprint(ToolCall("refund", {"amount": 1500.0, "order_id": 7}))
        assert a == b

    def test_call_differs_by_tool_and_arguments(self):
        base = call_fingerprint(ToolCall("get_order", {"id": 1}))
        assert base != call_fingerprint(ToolCall("get_order", {"id": 2}))
        assert base != call_fingerprint(ToolCall("find_order", {"id": 1}))

    def test_call_fingerprint_is_short_and_stable(self):
        fp = call_fingerprint(ToolCall("get_order", {"id": 1}))
        assert fp.startswith("get_order:") and len(fp) == len("get_order:") + 16
        assert fp == call_fingerprint(ToolCall("get_order", {"id": 1}))

    def test_result_normalizes_whitespace(self):
        a = result_fingerprint(Observation("t", "статус:  в пути\n"))
        b = result_fingerprint(Observation("t", " статус: в\tпути"))
        assert a == b and len(a) == 16

    def test_result_separates_error_tool_and_text(self):
        base = result_fingerprint(Observation("t", "x"))
        assert base != result_fingerprint(Observation("t", "x", is_error=True))
        assert base != result_fingerprint(Observation("other", "x"))
        assert base != result_fingerprint(Observation("t", "y"))


@pytest.mark.unit
class TestRepeatCount:
    def test_empty(self):
        assert repeat_count([]) == 0

    def test_consecutive_repeats(self):
        recs = make_records([("a", {"x": 1}, "r")] * 3)
        assert repeat_count(recs) == 3

    def test_non_consecutive_repeats_count(self):
        recs = make_records([("a", {}, "r"), ("b", {}, "1"), ("a", {}, "r"), ("c", {}, "2"), ("a", {}, "r")])
        assert repeat_count(recs) == 3

    def test_same_call_with_new_result_is_not_a_repeat(self):
        recs = make_records([("status", {}, "pending"), ("status", {}, "pending"), ("status", {}, "done")])
        assert repeat_count(recs) == 1

    def test_window_limits_the_lookback(self):
        recs = make_records([("a", {}, "r"), ("b", {}, "1"), ("c", {}, "2"), ("a", {}, "r")])
        assert repeat_count(recs, window=4) == 2
        assert repeat_count(recs, window=2) == 1


@pytest.mark.unit
class TestFindOscillation:
    A = ("find_order", {"id": 1}, "заказ 1")
    B = ("check_status", {"id": 1}, "в пути")
    C = ("notify", {"id": 1}, "ok")

    def test_abab(self):
        assert find_oscillation(make_records([self.A, self.B, self.A, self.B])) == (2, 2)

    def test_counts_actual_cycles(self):
        assert find_oscillation(make_records([self.A, self.B] * 3)) == (2, 3)

    def test_prefix_before_cycle_does_not_matter(self):
        assert find_oscillation(make_records([self.C, self.A, self.B, self.A, self.B])) == (2, 2)

    def test_three_step_cycle(self):
        assert find_oscillation(make_records([self.A, self.B, self.C] * 2)) == (3, 2)
        assert find_oscillation(make_records([self.A, self.B, self.C] * 2), max_period=2) is None

    def test_too_short_or_broken_cycle(self):
        assert find_oscillation(make_records([self.A, self.B, self.A])) is None
        assert find_oscillation(make_records([self.A, self.B, self.A, self.C])) is None

    def test_pure_repeat_is_not_oscillation(self):
        assert find_oscillation(make_records([self.A] * 4)) is None

    def test_min_cycles_is_respected(self):
        assert find_oscillation(make_records([self.A, self.B, self.A, self.B]), min_cycles=3) is None

    def test_changing_results_break_the_cycle(self):
        recs = make_records([self.A, self.B, ("find_order", {"id": 1}, "заказ 1 изменён"), self.B])
        assert find_oscillation(recs) is None


@pytest.mark.unit
class TestStagnation:
    def test_new_results_are_progress(self):
        recs = make_records([("a", {}, "1"), ("b", {}, "2"), ("c", {}, "3")])
        assert stagnation(recs) == 0

    def test_repeated_results_stall(self):
        recs = make_records([("a", {"q": 1}, "same"), ("a", {"q": 2}, "same"), ("a", {"q": 3}, "same")])
        assert stagnation(recs) == 2

    def test_progress_resets_the_tail(self):
        recs = make_records([("a", {}, "1"), ("a", {"q": 2}, "1"), ("a", {"q": 3}, "1"), ("b", {}, "new")])
        assert stagnation(recs) == 0

    def test_errors_are_never_progress(self):
        recs = [make_record(1, "a", {}, "ok"), make_record(2, "a", {"q": 1}, "ValidationError: x", True), make_record(3, "a", {"q": 2}, "ValidationError: y", True)]
        assert stagnation(recs) == 2

    def test_since_excludes_old_steps_but_keeps_them_seen(self):
        recs = make_records([("a", {"q": 1}, "same")] * 1 + [("a", {"q": 2}, "same"), ("a", {"q": 3}, "same"), ("a", {"q": 4}, "same")])
        assert stagnation(recs) == 3
        assert stagnation(recs, since=2) == 2
        assert stagnation(recs, since=4) == 0

    def test_empty(self):
        assert stagnation([]) == 0


@pytest.mark.unit
class TestDetectLoop:
    CONFIG = GuardConfig()

    def test_nothing_in_healthy_run(self):
        recs = make_records([("a", {}, "1"), ("b", {}, "2"), ("c", {}, "3"), ("a", {"x": 1}, "4")])
        assert detect_loop(recs, self.CONFIG) is None
        assert detect_loop([], self.CONFIG) is None

    def test_repeat(self):
        recs = make_records([("get_order", {"id": 1}, "r")] * 3)
        signal = detect_loop(recs, self.CONFIG)
        assert isinstance(signal, LoopSignal)
        assert signal.reason == REASON_REPEAT and signal.tools == ("get_order",) and signal.detail

    def test_two_repeats_are_still_fine(self):
        assert detect_loop(make_records([("get_order", {"id": 1}, "r")] * 2), self.CONFIG) is None

    def test_oscillation_between_two_tools(self):
        a, b = ("find_order", {"id": 1}, "заказ"), ("check_status", {"id": 1}, "в пути")
        signal = detect_loop(make_records([a, b, a, b]), self.CONFIG)
        assert signal is not None
        assert signal.reason == REASON_OSCILLATION and signal.tools == ("find_order", "check_status")

    def test_no_progress_with_rephrased_queries(self):
        recs = make_records([("search", {"q": f"заказ {i}"}, "ничего не найдено") for i in range(6)])
        signal = detect_loop(recs, self.CONFIG)
        assert signal is not None and signal.reason == REASON_NO_PROGRESS and signal.tools == ("search",)

    def test_no_progress_needs_k_stale_steps(self):
        recs = make_records([("search", {"q": f"q{i}"}, "пусто") for i in range(5)])   # 1 новый + 4 пустых
        assert detect_loop(recs, self.CONFIG) is None

    def test_repeat_has_priority_over_no_progress(self):
        recs = make_records([("a", {}, "r")] * 6)
        assert detect_loop(recs, self.CONFIG).reason == REASON_REPEAT

    def test_since_starts_a_fresh_window(self):
        recs = make_records([("a", {}, "r")] * 3)
        assert detect_loop(recs, self.CONFIG, since=3) is None
        assert detect_loop(recs, self.CONFIG, since=1) is None   # осталось два шага
        assert detect_loop(recs, self.CONFIG, since=0) is not None

    def test_thresholds_come_from_config(self):
        strict = GuardConfig(repeat_threshold=2)
        assert detect_loop(make_records([("a", {}, "r")] * 2), strict).reason == REASON_REPEAT


@pytest.mark.unit
class TestEscalate:
    def test_ladder_then_stop(self):
        ladder = (ACTION_HINT, ACTION_SWITCH)
        assert [escalate(i, ladder) for i in range(4)] == [ACTION_HINT, ACTION_SWITCH, ACTION_STOP, ACTION_STOP]

    def test_empty_ladder_stops_immediately(self):
        assert escalate(0, ()) == ACTION_STOP

    def test_negative_rejected(self):
        with pytest.raises(ValueError):
            escalate(-1, (ACTION_HINT,))


# --------------------------------------------------------------------------
# Задание 2: LoopGuard, подключение к loop.py и графу
# --------------------------------------------------------------------------


def feed_repeat(guard: LoopGuard, count: int, start: int = 1, tool: str = "get_order") -> None:
    """Скармливает guard count одинаковых шагов через on_step, как это делает run_agent."""
    call = ToolCall(tool, {"order_id": 1001})
    for i in range(count):
        turn = ModelTurn(tool_call=call, input_tokens=100, output_tokens=20)
        guard.on_step(StepEvent(start + i, turn, Observation(tool, "статус: в пути")))


@pytest.mark.unit
class TestPartialResult:
    STOP = Directive(ACTION_STOP, REASON_REPEAT)

    def test_only_title_without_observations(self):
        text = partial_result([], self.STOP)
        assert "Прогон остановлен" in text and PARTIAL_HEADER not in text

    def test_duplicates_collapse_and_errors_are_skipped(self):
        obs = [Observation("get_order", "статус: в пути")] * 5 + [Observation("get_order", "ToolBlockedError: x", True), Observation("find_order", "  ")]
        text = partial_result(obs, self.STOP)
        assert text.count("get_order: статус: в пути") == 1
        assert "ToolBlockedError" not in text and "find_order" not in text
        assert PARTIAL_HEADER in text

    def test_last_items_in_order_of_appearance(self):
        obs = [Observation("t", f"r{i}") for i in range(5)]
        lines = partial_result(obs, self.STOP, max_items=2).splitlines()
        assert lines[-2:] == ["- t: r3", "- t: r4"]

    def test_duplicate_keeps_last_position(self):
        obs = [Observation("t", "a"), Observation("t", "b"), Observation("t", "a")]
        lines = partial_result(obs, self.STOP, max_items=2).splitlines()
        assert lines[-2:] == ["- t: b", "- t: a"]

    def test_long_item_is_clipped(self):
        text = partial_result([Observation("t", "x" * 500)], self.STOP, preview_chars=50)
        assert text.splitlines()[-1].endswith("…") and len(text.splitlines()[-1]) < 70

    def test_max_items_zero_returns_title_only(self):
        assert PARTIAL_HEADER not in partial_result([Observation("t", "r")], self.STOP, max_items=0)

    def test_title_depends_on_reason(self):
        assert partial_result([], Directive(ACTION_STOP, REASON_BUDGET_TIME)) != partial_result([], self.STOP)


@pytest.mark.unit
class TestLoopGuard:
    def test_ladder_hint_switch_stop(self):
        guard = LoopGuard(QUIET)
        feed_repeat(guard, 2)
        assert guard.check().action == ACTION_CONTINUE
        feed_repeat(guard, 1, start=3)
        d = guard.check()
        assert d.action == ACTION_HINT and d.reason == REASON_REPEAT
        assert d.message.startswith(GUARD_PREFIX) and "get_order" in d.message
        assert guard.blocked == frozenset()

        feed_repeat(guard, 3, start=4)
        d = guard.check()
        assert d.action == ACTION_SWITCH and d.blocked == frozenset({"get_order"})
        assert guard.blocked == frozenset({"get_order"}) and guard.switched

        feed_repeat(guard, 3, start=7)
        d = guard.check()
        assert d.stop and d.reason == REASON_REPEAT
        assert guard.stop is d
        assert [x.action for x in guard.directives] == [ACTION_HINT, ACTION_SWITCH, ACTION_STOP]

    def test_window_resets_after_intervention(self):
        guard = LoopGuard(QUIET)
        feed_repeat(guard, 3)
        assert guard.check().action == ACTION_HINT
        feed_repeat(guard, 2, start=4)
        assert guard.check().action == ACTION_CONTINUE   # после подсказки нужен новый полный набор повторов

    def test_check_is_idempotent(self):
        guard = LoopGuard(QUIET)
        feed_repeat(guard, 3)
        first, second = guard.check(), guard.check()
        assert first == second and len(guard.directives) == 1

    def test_stop_is_sticky(self):
        guard = LoopGuard(GuardConfig(budget=RunBudget(max_steps=40), ladder=()))
        feed_repeat(guard, 3)
        stop = guard.check()
        assert stop.stop
        feed_repeat(guard, 2, start=4)
        assert guard.check() is stop
        assert len(guard.directives) == 1

    def test_oscillation_blocks_both_tools(self):
        guard = LoopGuard(GuardConfig(budget=RunBudget(max_steps=40), ladder=(ACTION_SWITCH,)))
        for i, tool in enumerate(["find_order", "check_status"] * 2, start=1):
            call = ToolCall(tool, {"id": 1})
            guard.on_step(StepEvent(i, ModelTurn(tool_call=call), Observation(tool, f"r-{tool}")))
        d = guard.check()
        assert d.action == ACTION_SWITCH and d.reason == REASON_OSCILLATION
        assert guard.blocked == frozenset({"find_order", "check_status"})

    def test_usage_accumulates_from_events(self):
        clock = FakeClock(10.0)
        guard = LoopGuard(QUIET, clock=clock, cost_fn=lambda i, o: (i + o) / 1000)
        feed_repeat(guard, 2)
        guard.on_step(StepEvent(3, ModelTurn(final_answer="готово", input_tokens=50, output_tokens=10), None))
        clock.advance(7.5)
        u = guard.usage
        assert (u.steps, u.tool_calls, u.tokens) == (3, 2, 100 * 2 + 20 * 2 + 60)
        assert u.cost_rub == pytest.approx(0.3)
        assert u.seconds == pytest.approx(7.5)

    def test_failed_model_step_does_not_charge(self):
        guard = LoopGuard(QUIET)
        guard.on_step(StepEvent(1, None, None, error="boom"))
        assert guard.usage.steps == 0 and not guard.records

    def test_unknown_tool_counts_a_call_but_adds_no_record(self):
        guard = LoopGuard(QUIET)
        guard.on_step(StepEvent(1, ModelTurn(tool_call=ToolCall("ghost", {})), None, error="ghost"))
        assert guard.usage.tool_calls == 1 and guard.usage.steps == 1 and not guard.records

    @pytest.mark.parametrize(
        "budget, setup, reason",
        [
            (RunBudget(max_steps=3), lambda g, c: feed_distinct(g, 3), REASON_BUDGET_STEPS),
            (RunBudget(max_tool_calls=2), lambda g, c: feed_distinct(g, 2), REASON_BUDGET_TOOL_CALLS),
            (RunBudget(max_tokens=300), lambda g, c: feed_distinct(g, 3), REASON_BUDGET_TOKENS),
            (RunBudget(max_cost_rub=0.5), lambda g, c: feed_distinct(g, 2), REASON_BUDGET_COST),
            (RunBudget(max_seconds=30.0), lambda g, c: c.advance(31.0), REASON_BUDGET_TIME),
        ],
    )
    def test_every_budget_dimension_stops(self, budget, setup, reason):
        clock = FakeClock()
        guard = LoopGuard(GuardConfig(budget=budget), clock=clock, cost_fn=lambda i, o: 0.3)
        assert guard.check().action == ACTION_CONTINUE
        setup(guard, clock)
        d = guard.check()
        assert d.stop and d.reason == reason
        assert guard.stop is d and guard.directives[-1] is d

    def test_zero_budget_stops_before_first_step(self):
        d = LoopGuard(GuardConfig(budget=RunBudget(max_steps=0))).check()
        assert d.stop and d.reason == REASON_BUDGET_STEPS

    def test_reserve_stops_early(self):
        guard = LoopGuard(GuardConfig(budget=RunBudget(max_tokens=500), reserve_tokens=300))
        feed_distinct(guard, 1)   # 120 токенов + запас 300 < 500
        assert guard.check().action == ACTION_CONTINUE
        feed_distinct(guard, 1, start=2)   # 240 + 300 >= 500
        assert guard.check().reason == REASON_BUDGET_TOKENS

    def test_budget_from_share(self):
        from app.agents.multi.team_budget import Share

        cfg = GuardConfig(budget=RunBudget.from_share(Share(tokens=10_000, llm_calls=2, tool_calls=5, cost_rub=10.0, seconds=60.0)))
        guard = LoopGuard(cfg)
        feed_distinct(guard, 2)
        assert guard.check().reason == REASON_BUDGET_STEPS


def feed_distinct(guard: LoopGuard, count: int, start: int = 1) -> None:
    for i in range(count):
        call = ToolCall("search", {"q": f"q{start + i}"})
        turn = ModelTurn(tool_call=call, input_tokens=100, output_tokens=20)
        guard.on_step(StepEvent(start + i, turn, Observation("search", f"результат {start + i}")))


@pytest.mark.unit
class TestGuardedModel:
    def test_continue_passes_history_as_tuple(self):
        inner = CyclingModel([GET_ORDER])
        model = GuardedModel(inner, LoopGuard(QUIET))
        history = [Message(ROLE_USER, "где заказ?")]
        model.decide(history)
        assert inner.seen[0] == tuple(history) and isinstance(inner.seen[0], tuple)

    def test_stop_raises_before_calling_the_model(self):
        guard = LoopGuard(GuardConfig(budget=RunBudget(max_steps=0)))
        inner = CyclingModel([GET_ORDER])
        with pytest.raises(LoopGuardStop) as exc:
            GuardedModel(inner, guard).decide([Message(ROLE_USER, "q")])
        assert exc.value.directive.reason == REASON_BUDGET_STEPS and not inner.seen

    def test_hint_is_appended_to_input_not_to_history(self):
        guard = LoopGuard(QUIET)
        feed_repeat(guard, 3)
        inner = CyclingModel([GET_ORDER])
        history = [Message(ROLE_USER, "q")]
        GuardedModel(inner, guard).decide(history)
        sent = inner.seen[0]
        assert len(sent) == 2 and sent[-1].role == ROLE_USER and sent[-1].content.startswith(GUARD_PREFIX)
        assert len(history) == 1

    def test_hint_lasts_for_one_step_only(self):
        guard = LoopGuard(QUIET)
        feed_repeat(guard, 3)
        inner = CyclingModel([GET_ORDER])
        model = GuardedModel(inner, guard)
        model.decide([Message(ROLE_USER, "q")])
        feed_distinct(guard, 1, start=4)
        model.decide([Message(ROLE_USER, "q")])
        assert len(inner.seen[1]) == 1

    def test_fallback_takes_over_after_switch(self):
        guard = LoopGuard(QUIET)
        inner, fallback = CyclingModel([GET_ORDER]), FinalModel()
        model = GuardedModel(inner, guard, fallback=fallback)
        feed_repeat(guard, 3)
        model.decide([Message(ROLE_USER, "q")])           # подсказка: ещё inner
        assert len(inner.seen) == 1
        feed_repeat(guard, 3, start=4)
        turn = model.decide([Message(ROLE_USER, "q")])    # смена стратегии: решает fallback
        assert turn.final_answer == "ответ резервной модели" and len(inner.seen) == 1


@pytest.mark.unit
class TestGuardTools:
    def test_blocked_is_checked_at_call_time(self):
        guard = LoopGuard(QUIET)
        calls = []
        tools = guard_tools({"get_order": lambda a: calls.append(a) or "ok", "find_order": lambda a: "найден"}, guard)
        assert tools["get_order"]({"id": 1}) == "ok"
        feed_repeat(guard, 3)
        feed_repeat(guard, 3, start=4)    # смена стратегии закрыла get_order уже после создания обёртки
        with pytest.raises(ToolBlockedError, match="get_order"):
            tools["get_order"]({"id": 1})
        assert len(calls) == 1
        assert tools["find_order"]({}) == "найден"

    def test_all_original_names_are_kept(self):
        tools = guard_tools(fixed_tools(), LoopGuard(QUIET))
        assert set(tools) == set(fixed_tools())


@pytest.mark.unit
class TestRunGuarded:
    def test_healthy_run_is_untouched(self):
        model = CyclingModel([GET_ORDER, ToolCall("find_order", {"id": 2}), ToolCall("check_status", {"id": 3})], final_after=3)
        result = run_guarded(model, fixed_tools(), "где заказ?", config=QUIET)
        assert result.ok and not result.partial and result.stop_reason == StopReason.FINAL_ANSWER.value
        assert result.answer == "готово" and result.directives == ()
        assert result.usage.steps == 4 and result.usage.tool_calls == 3

    def test_repeating_agent_walks_the_ladder_and_stops_with_partial_result(self):
        model = CyclingModel([GET_ORDER])
        result = run_guarded(model, fixed_tools(), "где заказ?", config=QUIET)
        assert not result.ok and result.partial
        assert result.stop_reason == REASON_REPEAT
        assert [d.action for d in result.directives] == [ACTION_HINT, ACTION_SWITCH, ACTION_STOP]
        assert result.usage.steps == 9 and len(model.seen) == 9          # десятого вызова модели нет
        assert "get_order: статус: в пути" in result.answer and result.answer.count("статус: в пути") == 1
        assert "ToolBlockedError" not in result.answer
        assert result.agent.stop_reason is StopReason.MODEL_ERROR and "LoopGuardStop" in result.agent.error

    def test_hint_and_switch_reach_the_model_but_not_the_history(self):
        model = CyclingModel([GET_ORDER])
        result = run_guarded(model, fixed_tools(), "где заказ?", config=QUIET)
        guard_msgs = [[m for m in seen if m.content.startswith(GUARD_PREFIX)] for seen in model.seen]
        assert [len(x) for x in guard_msgs] == [0, 0, 0, 1, 0, 0, 1, 0, 0]
        assert not any(m.content.startswith(GUARD_PREFIX) for m in result.agent.messages)

    def test_blocked_tool_returns_error_observation(self):
        result = run_guarded(CyclingModel([GET_ORDER]), fixed_tools(), "q", config=QUIET)
        errors = [o for o in result.agent.observations if o.is_error]
        assert len(errors) == 3 and "ToolBlockedError" in errors[0].content

    def test_oscillation_between_two_tools(self):
        model = CyclingModel([ToolCall("find_order", {"id": 1}), ToolCall("check_status", {"id": 1})])
        result = run_guarded(model, fixed_tools(), "q", config=GuardConfig(budget=RunBudget(max_steps=40), ladder=()))
        assert result.stop_reason == REASON_OSCILLATION and result.usage.steps == 4

    def test_rephrased_queries_without_new_information(self):
        model = CyclingModel([ToolCall("search", {"q": f"заказ {i}"}) for i in range(20)])
        tools = {"search": lambda a: "ничего не найдено"}
        result = run_guarded(model, tools, "q", config=GuardConfig(budget=RunBudget(max_steps=40), ladder=()))
        assert result.stop_reason == REASON_NO_PROGRESS and result.usage.steps == 6
        assert "ничего не найдено" in result.answer

    def test_step_budget_stops_before_run_agent_limit(self):
        model = CyclingModel([ToolCall("search", {"q": f"q{i}"}) for i in range(50)])
        tools = {"search": lambda a: f"результат {a['q']}"}
        result = run_guarded(model, tools, "q", config=GuardConfig(budget=RunBudget(max_steps=5)))
        assert result.stop_reason == REASON_BUDGET_STEPS and result.partial
        assert result.usage.steps == 5 and len(model.seen) == 5

    def test_token_budget_with_reserve(self):
        model = CyclingModel([ToolCall("search", {"q": f"q{i}"}) for i in range(50)], in_tokens=200, out_tokens=0)
        tools = {"search": lambda a: f"результат {a['q']}"}
        cfg = GuardConfig(budget=RunBudget(max_tokens=1000), reserve_tokens=250)
        result = run_guarded(model, tools, "q", config=cfg)
        assert result.stop_reason == REASON_BUDGET_TOKENS and result.usage.tokens == 800   # 600 + 250 < 1000, а 800 + 250 >= 1000

    def test_time_and_cost_use_injected_clock_and_cost_fn(self):
        clock = FakeClock()

        def slow_search(args):
            clock.advance(10.0)
            return f"результат {args['q']}"

        model = CyclingModel([ToolCall("search", {"q": f"q{i}"}) for i in range(50)])
        cfg = GuardConfig(budget=RunBudget(max_seconds=35.0, max_cost_rub=100.0))
        result = run_guarded(model, {"search": slow_search}, "q", config=cfg, clock=clock, cost_fn=lambda i, o: 0.01)
        assert result.stop_reason == REASON_BUDGET_TIME and result.usage.steps == 4
        assert result.usage.cost_rub == pytest.approx(0.04)

        clock2 = FakeClock()
        model2 = CyclingModel([ToolCall("search", {"q": f"q{i}"}) for i in range(50)])
        cfg2 = GuardConfig(budget=RunBudget(max_cost_rub=0.5))
        result2 = run_guarded(model2, {"search": lambda a: f"r{a['q']}"}, "q", config=cfg2, clock=clock2, cost_fn=lambda i, o: 0.2)
        assert result2.stop_reason == REASON_BUDGET_COST and result2.usage.steps == 3

    def test_user_hook_still_receives_events(self):
        events = []
        model = CyclingModel([ToolCall("search", {"q": "a"}), ToolCall("search", {"q": "b"})], final_after=2)
        run_guarded(model, {"search": lambda a: a["q"]}, "q", config=QUIET, on_step=events.append)
        assert [e.step for e in events] == [1, 2, 3]

    def test_model_error_is_not_confused_with_guard_stop(self):
        class Broken:
            def decide(self, messages):
                raise RuntimeError("провайдер недоступен")

        result = run_guarded(Broken(), fixed_tools(), "q", config=QUIET)
        assert result.stop_reason == StopReason.MODEL_ERROR.value and not result.partial and result.answer is None

    def test_fallback_model_finishes_the_run(self):
        result = run_guarded(CyclingModel([GET_ORDER]), fixed_tools(), "q", config=QUIET, fallback=FinalModel())
        assert result.ok and result.answer == "ответ резервной модели" and not result.partial
        assert [d.action for d in result.directives] == [ACTION_HINT, ACTION_SWITCH]

    def test_ready_guard_can_be_passed_in(self):
        guard = LoopGuard(QUIET)
        run_guarded(CyclingModel([GET_ORDER], final_after=1), fixed_tools(), "q", guard=guard)
        assert guard.usage.steps == 2


def graph_state(*pairs: tuple[ToolCall, str], steps: int | None = None, tokens: tuple[int, int] = (0, 0)) -> dict[str, Any]:
    messages: list[Message] = [Message(ROLE_USER, "где заказ?")]
    for call, content in pairs:
        messages.append(Message(ROLE_ASSISTANT, "", tool_call=call))
        messages.append(Message(ROLE_TOOL, content, tool_name=call.name))
    n = len(pairs) if steps is None else steps
    return {"messages": messages, "agent_steps": n, "tool_calls": len(pairs), "input_tokens": tokens[0], "output_tokens": tokens[1]}


@pytest.mark.unit
class TestRecordsFromMessages:
    def test_pairs_calls_with_results(self):
        state = graph_state((GET_ORDER, "в пути"), (ToolCall("find_order", {"id": 1}), "найден"))
        recs = records_from_messages(state["messages"])
        assert [r.tool for r in recs] == ["get_order", "find_order"] and [r.step for r in recs] == [1, 2]
        assert recs[0] == make_record(1, "get_order", {"order_id": 1001}, "в пути")

    def test_ignores_guard_hints_orphans_and_unpaired(self):
        messages = [
            Message(ROLE_USER, "q"),
            Message(ROLE_TOOL, "сирота", tool_name="x"),
            Message(ROLE_ASSISTANT, "", tool_call=GET_ORDER),
            Message(ROLE_TOOL, "в пути", tool_name="get_order"),
            Message(ROLE_USER, f"{GUARD_PREFIX} подсказка"),
            Message(ROLE_ASSISTANT, "", tool_call=GET_ORDER),
        ]
        assert len(records_from_messages(messages)) == 1

    def test_is_error_hook(self):
        state = graph_state((GET_ORDER, "ValidationError: x"))
        recs = records_from_messages(state["messages"], is_error=lambda m: m.content.startswith("ValidationError"))
        assert recs[0].is_error

    def test_empty(self):
        assert records_from_messages([]) == []


@pytest.mark.unit
class TestLoopGuardNode:
    def test_continue(self):
        state = graph_state((GET_ORDER, "в пути"), (ToolCall("find_order", {}), "найден"))
        assert loop_guard_update(state, QUIET) == {"guard_route": ROUTE_CONTINUE, "trace": [NODE_GUARD_AGENT]}

    def test_empty_state_continues(self):
        assert loop_guard_update({}, QUIET)["guard_route"] == ROUTE_CONTINUE

    def test_hint_adds_message_to_history(self):
        state = graph_state(*[(GET_ORDER, "в пути")] * 3)
        update = loop_guard_update(state, QUIET)
        assert update["guard_route"] == ROUTE_CONTINUE and "degrade_reason" not in update
        (msg,) = update["messages"]
        assert msg.role == ROLE_USER and msg.content.startswith(GUARD_PREFIX)

    def test_switch_is_recovered_from_history(self):
        pairs = [(GET_ORDER, "в пути")] * 6
        state = graph_state(*pairs)
        update = loop_guard_update(state, QUIET)
        assert "закрыты" in update["messages"][0].content
        assert blocked_tools(state, QUIET) == frozenset({"get_order"})
        assert blocked_tools(graph_state(*pairs[:3]), QUIET) == frozenset()

    def test_stop_degrades_with_reason(self):
        update = loop_guard_update(graph_state(*[(GET_ORDER, "в пути")] * 9), QUIET)
        assert update == {"guard_route": ROUTE_DEGRADE, "degrade_reason": REASON_REPEAT, "trace": [NODE_GUARD_AGENT]}

    def test_node_is_pure_and_deterministic(self):
        state = graph_state(*[(GET_ORDER, "в пути")] * 3)
        before = list(state["messages"])
        assert loop_guard_update(state, QUIET) == loop_guard_update(state, QUIET)
        assert state["messages"] == before

    def test_budget_comes_from_state_counters(self):
        cfg = GuardConfig(budget=RunBudget(max_steps=3, max_tokens=900), reserve_tokens=100)
        assert loop_guard_update(graph_state(steps=3), cfg)["degrade_reason"] == REASON_BUDGET_STEPS
        assert loop_guard_update(graph_state(steps=1, tokens=(700, 100)), cfg)["degrade_reason"] == REASON_BUDGET_TOKENS
        assert loop_guard_update(graph_state(steps=1, tokens=(500, 100)), cfg)["guard_route"] == ROUTE_CONTINUE

    def test_time_budget_uses_started_at_and_clock(self):
        cfg = GuardConfig(budget=RunBudget(max_seconds=30.0))
        update = loop_guard_update(graph_state(), cfg, started_at=100.0, clock=lambda: 140.0)
        assert update["degrade_reason"] == REASON_BUDGET_TIME
        assert loop_guard_update(graph_state(), cfg, started_at=100.0, clock=lambda: 120.0)["guard_route"] == ROUTE_CONTINUE

    def test_cost_budget_uses_cost_fn(self):
        cfg = GuardConfig(budget=RunBudget(max_cost_rub=1.0))
        update = loop_guard_update(graph_state(tokens=(5000, 500)), cfg, cost_fn=lambda i, o: (i + o) / 5000)
        assert update["degrade_reason"] == REASON_BUDGET_COST


@pytest.mark.unit
class TestRouteAfterLoopGuard:
    def test_only_explicit_continue_continues(self):
        assert route_after_loop_guard({"guard_route": ROUTE_CONTINUE}) == ROUTE_CONTINUE
        assert route_after_loop_guard({"guard_route": ROUTE_DEGRADE}) == ROUTE_DEGRADE
        assert route_after_loop_guard({}) == ROUTE_DEGRADE
        assert route_after_loop_guard({"guard_route": "что-то"}) == ROUTE_DEGRADE


class MiniState(TypedDict, total=False):
    messages: Annotated[list[Message], operator.add]
    agent_steps: Annotated[int, operator.add]
    tool_calls: Annotated[int, operator.add]
    input_tokens: Annotated[int, operator.add]
    output_tokens: Annotated[int, operator.add]
    trace: Annotated[list[str], operator.add]
    guard_route: str
    degrade_reason: str
    answer: str


def build_mini_graph(script, config: GuardConfig):
    """Мини-граф «guard -> agent -> tools -> guard» с теми же полями, что у support_graph; модель — скрипт."""
    from langgraph.graph import END, START, StateGraph

    def agent(state):
        turn = script(state)
        update: dict[str, Any] = {"agent_steps": 1, "input_tokens": 100, "output_tokens": 20, "trace": ["agent"]}
        if turn is None:
            update["answer"] = "готово"
            update["messages"] = [Message(ROLE_ASSISTANT, "готово")]
        else:
            update["messages"] = [Message(ROLE_ASSISTANT, "", tool_call=turn)]
        return update

    def tools(state):
        call = state["messages"][-1].tool_call
        blocked = blocked_tools(state, config)
        text = f"ToolBlockedError: {call.name}" if call.name in blocked else "статус: в пути"
        return {"messages": [Message(ROLE_TOOL, text, tool_name=call.name)], "tool_calls": 1, "trace": ["tools"]}

    def degrade(state):
        return {"answer": f"degraded:{state['degrade_reason']}", "trace": ["degrade"]}

    def after_agent(state):
        return "tools" if state["messages"][-1].tool_call is not None else "end"

    b = StateGraph(MiniState)
    b.add_node("guard_agent", lambda state: loop_guard_update(state, config))
    b.add_node("agent", agent)
    b.add_node("tools", tools)
    b.add_node("degrade", degrade)
    b.add_edge(START, "guard_agent")
    b.add_conditional_edges("guard_agent", route_after_loop_guard, {ROUTE_CONTINUE: "agent", ROUTE_DEGRADE: "degrade"})
    b.add_conditional_edges("agent", after_agent, {"tools": "tools", "end": END})
    b.add_edge("tools", "guard_agent")
    b.add_edge("degrade", END)
    return b.compile()


@pytest.mark.unit
class TestGraphIntegration:
    def run(self, script, config=QUIET):
        graph = build_mini_graph(script, config)
        return graph.invoke({"messages": [Message(ROLE_USER, "где заказ?")]}, config={"recursion_limit": 100})

    def test_looping_graph_is_stopped_by_guard(self):
        out = self.run(lambda state: GET_ORDER)
        assert out["answer"] == f"degraded:{REASON_REPEAT}"
        assert out["agent_steps"] == 9 and out["tool_calls"] == 9
        hints = [m for m in out["messages"] if m.role == ROLE_USER and m.content.startswith(GUARD_PREFIX)]
        assert len(hints) == 2
        assert out["trace"][-1] == "degrade"

    def test_healthy_graph_reaches_final_answer(self):
        calls = [GET_ORDER, ToolCall("find_order", {"id": 2})]
        out = self.run(lambda state: calls[state.get("tool_calls", 0)] if state.get("tool_calls", 0) < 2 else None)
        assert out["answer"] == "готово" and "degrade" not in out["trace"]
        assert not any(m.content.startswith(GUARD_PREFIX) for m in out["messages"])

    def test_step_budget_degrades_graph(self):
        counter = iter(range(100))
        out = self.run(lambda state: ToolCall("search", {"q": next(counter)}), GuardConfig(budget=RunBudget(max_steps=4)))
        # результат один и тот же, но запросы разные: бюджет шагов срабатывает раньше, чем «нет прогресса» (K=5)
        assert out["answer"] == f"degraded:{REASON_BUDGET_STEPS}" and out["agent_steps"] == 4

    def test_oscillating_graph_degrades(self):
        pair = [ToolCall("find_order", {"id": 1}), ToolCall("check_status", {"id": 1})]
        out = self.run(lambda state: pair[state.get("tool_calls", 0) % 2], GuardConfig(budget=RunBudget(max_steps=40), ladder=()))
        assert out["answer"] == f"degraded:{REASON_OSCILLATION}" and out["agent_steps"] == 4
