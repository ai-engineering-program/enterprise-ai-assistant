from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from app.agents.graph_guards import LoopLimits
from app.agents.graph_testing import (
    COUNTER_KEYS,
    KIND_AGENT,
    KIND_LLM,
    KIND_TOOL,
    RULE_FORBIDDEN_NODE,
    RULE_FORBIDDEN_TOOL,
    RULE_IDENTICAL_CALLS,
    RULE_MODEL_CALLS,
    RULE_NODE_ORDER,
    RULE_NODE_VISITS,
    RULE_OUTCOME,
    RULE_REQUIRED_NODE,
    RULE_TOOL_CALLS,
    CallLog,
    FakeAgentModel,
    FakeLLM,
    FakeTools,
    GraphTrajectory,
    InvariantViolationError,
    RecordedCall,
    RecordedModelError,
    RecordingAgentModel,
    RecordingLLM,
    RecordingTools,
    ReplayDivergenceError,
    ReplayTools,
    ScriptedFake,
    ScriptError,
    ScriptExhaustedError,
    TrajectoryRules,
    assert_invariants,
    build_replay_kit,
    build_trajectory,
    check_invariants,
    checkpoint_history,
    diff_with_trajectory,
    find_checkpoint,
    record,
    replay,
    response_from_call,
    rules_from_dict,
    rules_from_limits,
    thread_config,
    time_travel,
    turn_from_call,
    verify_fakes,
)
from app.agents.loop import ROLE_USER, Message, ModelTurn, Observation, ToolCall
from app.structured.contract import GenerationRequest, LLMResponse

REQUEST = GenerationRequest(prompt="q", contract_name="c", contract_version="1")
ORDER_CALL = ToolCall("order_status", {"order_id": "42"})


def traj(trace=(), calls=(), outcome="answered", answer="", counters=None, question="q") -> GraphTrajectory:
    return GraphTrajectory(question=question, trace=tuple(trace), calls=tuple(calls), outcome=outcome, answer=answer, counters=counters or {})


def tool(name="order_status", **arguments) -> RecordedCall:
    return RecordedCall(KIND_TOOL, name=name, arguments=arguments or {"order_id": "42"}, text="ok")


# --------------------------------------------------------------------------
# Задание 1: fake-объекты
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestFakeAgentModel:
    def test_returns_script_in_order_and_records_history_snapshots(self):
        first = ModelTurn(tool_call=ORDER_CALL)
        second = ModelTurn(final_answer="готово")
        model = FakeAgentModel([first, second])
        history = [Message(ROLE_USER, "u")]
        assert model.decide(history) is first
        history.append(Message(ROLE_USER, "v"))
        assert model.decide(history) is second
        assert [len(h) for h in model.histories] == [1, 2]
        assert all(isinstance(h, tuple) for h in model.histories)
        assert model.calls == 2 and model.remaining == 0 and model.overruns == 0

    def test_exhausted_script_raises_and_does_not_repeat_last_answer(self):
        model = FakeAgentModel([ModelTurn(final_answer="x")])
        model.decide([])
        with pytest.raises(ScriptExhaustedError):
            model.decide([])
        with pytest.raises(ScriptExhaustedError):
            model.decide([])
        assert model.calls == 3 and model.overruns == 2
        assert len(model.histories) == 3

    def test_exception_in_script_is_raised_at_that_call(self):
        model = FakeAgentModel([RuntimeError("gateway timeout"), ModelTurn(final_answer="ok")])
        with pytest.raises(RuntimeError, match="gateway timeout"):
            model.decide([])
        assert model.decide([]).final_answer == "ok"

    def test_wrong_script_items_fail_fast(self):
        with pytest.raises(TypeError, match="str"):
            FakeAgentModel(["не ModelTurn"])  # type: ignore[list-item]

    def test_problems_report_unused_and_extra_calls(self):
        model = FakeAgentModel([ModelTurn(final_answer="a"), ModelTurn(final_answer="b")])
        assert model.problems() == ["FakeAgentModel: не использовано ответов: 2"]
        model.decide([])
        assert model.problems() == ["FakeAgentModel: не использовано ответов: 1"]
        model.decide([])
        assert model.problems() == []
        with pytest.raises(ScriptExhaustedError):
            model.decide([])
        assert model.problems() == ["FakeAgentModel: лишних вызовов: 1"]

    def test_verify_raises_script_error(self):
        model = FakeAgentModel([ModelTurn(final_answer="a")])
        with pytest.raises(ScriptError, match="не использовано ответов: 1"):
            model.verify()
        model.decide([])
        model.verify()


@pytest.mark.unit
class TestFakeLLM:
    def test_string_becomes_response_with_default_tokens(self):
        llm = FakeLLM(["ответ"])
        response = llm.complete(REQUEST)
        assert response == LLMResponse(text="ответ", input_tokens=100, output_tokens=20, model="fake")
        assert llm.requests == [REQUEST]

    def test_custom_tokens_and_model(self):
        response = FakeLLM(["a"], input_tokens=7, output_tokens=3, model="m").complete(REQUEST)
        assert (response.input_tokens, response.output_tokens, response.model) == (7, 3, "m")

    def test_ready_response_is_returned_as_is(self):
        ready = LLMResponse(text="t", input_tokens=1, output_tokens=2, model="x")
        assert FakeLLM([ready]).complete(REQUEST) is ready

    def test_exception_is_raised_and_request_is_still_recorded(self):
        llm = FakeLLM([TimeoutError("provider"), "ok"])
        with pytest.raises(TimeoutError):
            llm.complete(REQUEST)
        assert llm.complete(REQUEST).text == "ok"
        assert len(llm.requests) == 2

    def test_exhausted_script(self):
        llm = FakeLLM(["only"])
        llm.complete(REQUEST)
        with pytest.raises(ScriptExhaustedError):
            llm.complete(REQUEST)
        assert llm.overruns == 1 and len(llm.requests) == 2
        assert llm.problems() == ["FakeLLM: лишних вызовов: 1"]

    def test_wrong_item_types(self):
        with pytest.raises(TypeError):
            FakeLLM([ModelTurn(final_answer="x")])  # type: ignore[list-item]
        with pytest.raises(TypeError):
            FakeLLM([42])  # type: ignore[list-item]

    def test_is_scripted_fake_and_reports_unused_script(self):
        llm = FakeLLM(["a"])
        assert isinstance(llm, ScriptedFake)
        assert llm.problems() == ["FakeLLM: не использовано ответов: 1"]


@pytest.mark.unit
class TestFakeTools:
    def test_string_and_observation_results(self):
        ready = Observation("refund", "отказ", is_error=True)
        tools = FakeTools({"order_status": "Заказ 42: отправлен", "refund": ready})
        assert tools.execute(ORDER_CALL) == Observation("order_status", "Заказ 42: отправлен")
        assert tools.execute(ToolCall("refund", {})) is ready
        assert [c.name for c in tools.calls] == ["order_status", "refund"]

    def test_exception_result_is_raised(self):
        tools = FakeTools({"order_status": ValueError("bad id")})
        with pytest.raises(ValueError, match="bad id"):
            tools.execute(ORDER_CALL)

    def test_unexpected_tool_is_reported(self):
        tools = FakeTools({"order_status": "ok"})
        with pytest.raises(ScriptError):
            tools.execute(ToolCall("delete_account", {}))
        assert tools.problems() == ["FakeTools: неожиданный инструмент delete_account"]
        assert [c.name for c in tools.unexpected] == ["delete_account"]
        assert [c.name for c in tools.calls] == ["delete_account"]

    def test_unused_results_are_not_a_problem(self):
        assert FakeTools({"a": "1", "b": "2"}).problems() == []


@pytest.mark.unit
class TestVerifyFakes:
    def test_all_clean_is_silent(self):
        model = FakeAgentModel([ModelTurn(final_answer="x")])
        model.decide([])
        verify_fakes(model, FakeTools(), FakeLLM([]))

    def test_problems_of_all_objects_in_argument_order(self):
        llm = FakeLLM(["a"])
        model = FakeAgentModel([ModelTurn(final_answer="x"), ModelTurn(final_answer="y")])
        with pytest.raises(ScriptError) as info:
            verify_fakes(model, llm)
        assert str(info.value).splitlines() == [
            "FakeAgentModel: не использовано ответов: 2",
            "FakeLLM: не использовано ответов: 1",
        ]

    def test_exception_swallowed_by_the_code_under_test_is_still_reported(self):
        """Узлы графа ловят исключения модели. Без verify такой тест остался бы зелёным."""
        llm = FakeLLM(["единственный ответ"])
        llm.complete(REQUEST)
        try:
            llm.complete(REQUEST)  # лишний вызов; «граф» проглатывает ошибку
        except Exception:
            pass
        with pytest.raises(ScriptError, match="лишних вызовов: 1"):
            verify_fakes(llm)


# --------------------------------------------------------------------------
# Задание 1: инварианты траектории
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestRulesConstruction:
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"max_node_visits": {"agent": -1}},
            {"max_model_calls": -1},
            {"max_tool_calls": -1},
            {"max_identical_tool_calls": 0},
            {"node_order": (("check", "check"),)},
        ],
    )
    def test_invalid_rules(self, kwargs):
        with pytest.raises(ValueError):
            TrajectoryRules(**kwargs)

    def test_zero_limits_are_valid(self):
        TrajectoryRules(max_node_visits={"rewrite": 0}, max_model_calls=0, max_tool_calls=0)

    def test_rules_from_limits(self):
        rules = rules_from_limits(LoopLimits(max_agent_steps=4, max_rewrites=1), max_tool_calls=3)
        assert dict(rules.max_node_visits) == {"agent": 4, "rewrite": 1}
        assert rules.max_tool_calls == 3
        assert rules_from_limits(LoopLimits()).max_tool_calls is None

    def test_rules_from_dict_and_unknown_key(self):
        rules = rules_from_dict({"forbidden_tools": ["refund"], "node_order": [["classify", "check"]], "required_nodes": ["check"]})
        assert rules.forbidden_tools == frozenset({"refund"})
        assert rules.node_order == (("classify", "check"),)
        with pytest.raises(ValueError):
            rules_from_dict({"max_steps": 3})


@pytest.mark.unit
class TestCheckInvariants:
    def rules_of(self, violations):
        return [v.rule for v in violations]

    def test_clean_trajectory_has_no_violations(self):
        t = traj(["classify", "retrieve_kb", "generate", "check"], [RecordedCall(KIND_LLM, text="x")])
        rules = TrajectoryRules(
            max_node_visits={"generate": 1},
            max_model_calls=1,
            required_nodes=("check",),
            forbidden_tools=frozenset({"refund"}),
            node_order=(("classify", "generate"),),
            allowed_outcomes=frozenset({"answered"}),
        )
        assert check_invariants(t, rules) == []

    def test_empty_rules_accept_anything(self):
        assert check_invariants(traj(["x"] * 50, outcome="что угодно"), TrajectoryRules()) == []

    def test_node_visits(self):
        t = traj(["agent", "tools", "agent", "tools", "agent"])
        assert self.rules_of(check_invariants(t, TrajectoryRules(max_node_visits={"agent": 3}))) == []
        violations = check_invariants(t, TrajectoryRules(max_node_visits={"agent": 2, "tools": 5}))
        assert self.rules_of(violations) == [RULE_NODE_VISITS]
        assert "agent" in violations[0].detail and "3" in violations[0].detail

    def test_model_calls_count_llm_and_agent_together(self):
        calls = [RecordedCall(KIND_LLM, text="a"), RecordedCall(KIND_AGENT, text="b"), tool()]
        assert check_invariants(traj(calls=calls), TrajectoryRules(max_model_calls=2)) == []
        assert self.rules_of(check_invariants(traj(calls=calls), TrajectoryRules(max_model_calls=1))) == [RULE_MODEL_CALLS]

    def test_tool_calls_limit(self):
        t = traj(calls=[tool(), tool(order_id="43")])
        assert check_invariants(t, TrajectoryRules(max_tool_calls=2)) == []
        assert self.rules_of(check_invariants(t, TrajectoryRules(max_tool_calls=1))) == [RULE_TOOL_CALLS]

    def test_identical_calls_ignore_argument_order_and_distinguish_values(self):
        same = traj(calls=[tool(a=1, b=2), tool(b=2, a=1), tool(a=1, b=3)])
        assert check_invariants(same, TrajectoryRules(max_identical_tool_calls=2)) == []
        violations = check_invariants(same, TrajectoryRules(max_identical_tool_calls=1))
        assert self.rules_of(violations) == [RULE_IDENTICAL_CALLS]
        assert "order_status" in violations[0].detail

    def test_required_node(self):
        t = traj(["classify", "escalate"])
        violations = check_invariants(t, TrajectoryRules(required_nodes=("check", "classify", "degrade")))
        assert self.rules_of(violations) == [RULE_REQUIRED_NODE, RULE_REQUIRED_NODE]
        assert "check" in violations[0].detail and "degrade" in violations[1].detail

    def test_forbidden_node_and_tool_are_reported_in_sorted_order(self):
        t = traj(["classify", "tools", "escalate"], calls=[tool("refund"), tool("order_status"), tool("delete")])
        violations = check_invariants(
            t,
            TrajectoryRules(forbidden_nodes=frozenset({"tools", "degrade", "escalate"}), forbidden_tools=frozenset({"refund", "delete", "noop"})),
        )
        assert self.rules_of(violations) == [RULE_FORBIDDEN_NODE, RULE_FORBIDDEN_NODE, RULE_FORBIDDEN_TOOL, RULE_FORBIDDEN_TOOL]
        assert "escalate" in violations[0].detail and "tools" in violations[1].detail
        assert "delete" in violations[2].detail and "refund" in violations[3].detail

    def test_forbidden_tool_looks_only_at_tool_calls(self):
        agent_request = RecordedCall(KIND_AGENT, name="refund", arguments={})
        assert check_invariants(traj(calls=[agent_request]), TrajectoryRules(forbidden_tools=frozenset({"refund"}))) == []

    def test_node_order(self):
        rules = TrajectoryRules(node_order=(("guard_agent", "agent"),))
        assert check_invariants(traj(["guard_agent", "agent", "guard_agent", "agent"]), rules) == []
        assert check_invariants(traj(["classify", "escalate"]), rules) == []  # «позже» нет — порядок не проверяется
        assert self.rules_of(check_invariants(traj(["agent", "guard_agent"]), rules)) == [RULE_NODE_ORDER]
        assert self.rules_of(check_invariants(traj(["classify", "agent"]), rules)) == [RULE_NODE_ORDER]  # «раньше» нет вовсе

    def test_outcome(self):
        rules = TrajectoryRules(allowed_outcomes=frozenset({"answered", "escalated"}))
        assert check_invariants(traj(outcome="escalated"), rules) == []
        assert self.rules_of(check_invariants(traj(outcome="degraded"), rules)) == [RULE_OUTCOME]
        assert self.rules_of(check_invariants(traj(outcome=""), rules)) == [RULE_OUTCOME]

    def test_all_violations_are_collected_in_fixed_order(self):
        t = traj(["rewrite", "rewrite", "rewrite"], calls=[tool("refund")] * 2, outcome="degraded")
        rules = TrajectoryRules(
            max_node_visits={"rewrite": 2},
            max_tool_calls=1,
            max_identical_tool_calls=1,
            required_nodes=("check",),
            forbidden_tools=frozenset({"refund"}),
            allowed_outcomes=frozenset({"answered"}),
        )
        assert self.rules_of(check_invariants(t, rules)) == [
            RULE_NODE_VISITS,
            RULE_TOOL_CALLS,
            RULE_IDENTICAL_CALLS,
            RULE_REQUIRED_NODE,
            RULE_FORBIDDEN_TOOL,
            RULE_OUTCOME,
        ]

    def test_assert_invariants_message_lists_rules(self):
        t = traj(["classify"], outcome="degraded")
        rules = TrajectoryRules(required_nodes=("check",), allowed_outcomes=frozenset({"answered"}))
        assert_invariants(traj(["check"], outcome="answered"), rules)
        with pytest.raises(InvariantViolationError) as info:
            assert_invariants(t, rules)
        lines = str(info.value).splitlines()
        assert lines[0].startswith(f"[{RULE_REQUIRED_NODE}]") and lines[1].startswith(f"[{RULE_OUTCOME}]")
        assert isinstance(info.value, AssertionError)


# --------------------------------------------------------------------------
# Задание 2: запись
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestRecordingWrappers:
    def test_agent_tool_request_and_final_answer(self):
        log = CallLog()
        inner = FakeAgentModel([ModelTurn(tool_call=ORDER_CALL, input_tokens=30, output_tokens=10), ModelTurn(final_answer="готово", input_tokens=40, output_tokens=15)])
        model = RecordingAgentModel(inner, log)
        first = model.decide([Message(ROLE_USER, "q")])
        assert first.tool_call == ORDER_CALL  # обёртка возвращает то же, что внутренняя модель
        model.decide([])
        assert log.calls == [
            RecordedCall(KIND_AGENT, name="order_status", arguments={"order_id": "42"}, input_tokens=30, output_tokens=10),
            RecordedCall(KIND_AGENT, text="готово", input_tokens=40, output_tokens=15),
        ]

    def test_agent_error_is_recorded_and_reraised(self):
        log = CallLog()
        model = RecordingAgentModel(FakeAgentModel([RuntimeError("gateway timeout")]), log)
        with pytest.raises(RuntimeError, match="gateway timeout"):
            model.decide([])
        assert log.calls == [RecordedCall(KIND_AGENT, text="RuntimeError: gateway timeout", is_error=True)]

    def test_arguments_are_copied(self):
        log = CallLog()
        args = {"order_id": "42"}
        RecordingAgentModel(FakeAgentModel([ModelTurn(tool_call=ToolCall("order_status", args))]), log).decide([])
        args["order_id"] = "changed"
        assert log.calls[0].arguments == {"order_id": "42"}

    def test_llm(self):
        log = CallLog()
        llm = RecordingLLM(FakeLLM(["текст", TimeoutError("provider")], input_tokens=11, output_tokens=5), log)
        assert llm.complete(REQUEST).text == "текст"
        with pytest.raises(TimeoutError):
            llm.complete(REQUEST)
        assert log.calls == [
            RecordedCall(KIND_LLM, text="текст", input_tokens=11, output_tokens=5),
            RecordedCall(KIND_LLM, text="TimeoutError: provider", is_error=True),
        ]

    def test_tools(self):
        log = CallLog()
        tools = RecordingTools(
            FakeTools({"order_status": "Заказ 42: отправлен", "refund": Observation("refund", "нельзя", is_error=True), "crm": KeyError("x")}),
            log,
        )
        assert tools.execute(ORDER_CALL).content == "Заказ 42: отправлен"
        assert tools.execute(ToolCall("refund", {"order_id": "1"})).is_error is True
        with pytest.raises(KeyError):
            tools.execute(ToolCall("crm", {}))
        assert log.calls == [
            RecordedCall(KIND_TOOL, name="order_status", arguments={"order_id": "42"}, text="Заказ 42: отправлен"),
            RecordedCall(KIND_TOOL, name="refund", arguments={"order_id": "1"}, text="нельзя", is_error=True),
            RecordedCall(KIND_TOOL, name="crm", arguments={}, text="KeyError: 'x'", is_error=True),
        ]

    def test_wrapper_does_not_change_inner_fake_bookkeeping(self):
        inner = FakeLLM(["a"])
        RecordingLLM(inner, CallLog()).complete(REQUEST)
        inner.verify()


@pytest.mark.unit
class TestBuildTrajectory:
    def test_fields_and_counters(self):
        log = CallLog()
        log.add(RecordedCall(KIND_LLM, text="x"))
        state = {
            "trace": ["classify", "check"],
            "outcome": "answered",
            "answer": "ответ",
            "llm_calls": 2,
            "input_tokens": 200,
            "output_tokens": 40,
            "question": "не копируется из state",
        }
        t = build_trajectory("Где заказ?", state, log)
        assert t.question == "Где заказ?"
        assert t.trace == ("classify", "check")
        assert t.outcome == "answered" and t.answer == "ответ"
        assert dict(t.counters) == {"llm_calls": 2, "input_tokens": 200, "output_tokens": 40, "agent_steps": 0, "tool_calls": 0, "rewrites": 0}
        assert set(t.counters) == set(COUNTER_KEYS)
        assert t.calls == (RecordedCall(KIND_LLM, text="x"),)

    def test_missing_fields_default_and_log_is_copied(self):
        log = CallLog()
        t = build_trajectory("q", {}, log)
        log.add(RecordedCall(KIND_LLM, text="later"))
        assert t.trace == () and t.outcome == "" and t.answer == "" and t.calls == ()

    def test_json_roundtrip(self):
        t = traj(["a", "b"], [RecordedCall(KIND_TOOL, name="t", arguments={"k": "значение"}, text="р")], counters={"llm_calls": 1})
        assert GraphTrajectory.from_json(t.to_json()) == t
        with pytest.raises(ValueError):
            GraphTrajectory.from_dict({**t.to_dict(), "schema_version": 99})


class MiniState(TypedDict, total=False):
    question: str
    trace: Annotated[list[str], operator.add]
    answer: str
    outcome: str
    llm_calls: Annotated[int, operator.add]
    input_tokens: Annotated[int, operator.add]
    output_tokens: Annotated[int, operator.add]
    tool_calls: Annotated[int, operator.add]


def build_mini(llm: Any, tools: Any, *, order_id: str = "42", swallow: bool = False, extra_llm_call: bool = False):
    """Маленький граф plan -> act. Нужен, чтобы тестировать запись и replay без support_graph.py."""

    def plan(state: MiniState) -> dict[str, Any]:
        response = llm.complete(GenerationRequest(prompt=state["question"], contract_name="mini", contract_version="1"))
        if extra_llm_call:
            llm.complete(GenerationRequest(prompt="ещё раз", contract_name="mini", contract_version="1"))
        return {"trace": ["plan"], "answer": response.text, "llm_calls": 1, "input_tokens": response.input_tokens, "output_tokens": response.output_tokens}

    def act(state: MiniState) -> dict[str, Any]:
        try:
            observation = tools.execute(ToolCall("order_status", {"order_id": order_id}))
        except Exception as exc:
            if not swallow:
                raise
            observation = Observation("order_status", f"{type(exc).__name__}: {exc}", is_error=True)
        return {"trace": ["act"], "tool_calls": 1, "outcome": "answered", "answer": f"{state['answer']} | {observation.content}"}

    builder = StateGraph(MiniState)
    builder.add_node("plan", plan)
    builder.add_node("act", act)
    builder.add_edge(START, "plan")
    builder.add_edge("plan", "act")
    builder.add_edge("act", END)
    return builder.compile()


def record_mini(**graph_kwargs) -> GraphTrajectory:
    def run(log: CallLog):
        llm = RecordingLLM(FakeLLM(["черновик"]), log)
        tools = RecordingTools(FakeTools({"order_status": "отправлен"}), log)
        return build_mini(llm, tools, **graph_kwargs).invoke({"question": "Где заказ 42?"})

    return record("Где заказ 42?", run)


@pytest.mark.unit
class TestRecordOnMiniGraph:
    def test_record_collects_trace_calls_and_counters_in_call_order(self):
        t = record_mini()
        assert t.question == "Где заказ 42?"
        assert t.trace == ("plan", "act")
        assert [c.kind for c in t.calls] == [KIND_LLM, KIND_TOOL]
        assert t.outcome == "answered" and t.answer == "черновик | отправлен"
        assert dict(t.counters)["llm_calls"] == 1 and dict(t.counters)["tool_calls"] == 1
        assert dict(t.counters)["input_tokens"] == 100 and dict(t.counters)["output_tokens"] == 20

    def test_each_record_has_its_own_log(self):
        assert record_mini() == record_mini()


# --------------------------------------------------------------------------
# Задание 2: replay
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestReplayPieces:
    def test_turn_from_call(self):
        tool_request = RecordedCall(KIND_AGENT, name="order_status", arguments={"order_id": "42"}, input_tokens=3, output_tokens=2)
        assert turn_from_call(tool_request) == ModelTurn(tool_call=ORDER_CALL, input_tokens=3, output_tokens=2)
        assert turn_from_call(RecordedCall(KIND_AGENT, text="итог", input_tokens=5)) == ModelTurn(final_answer="итог", input_tokens=5)

    def test_turn_from_failed_call_is_an_exception_object(self):
        error = turn_from_call(RecordedCall(KIND_AGENT, text="RuntimeError: gateway timeout", is_error=True))
        assert isinstance(error, RecordedModelError) and "gateway timeout" in str(error)

    def test_turn_from_call_rejects_other_kinds(self):
        with pytest.raises(ValueError):
            turn_from_call(RecordedCall(KIND_LLM, text="x"))
        with pytest.raises(ValueError):
            response_from_call(RecordedCall(KIND_AGENT, text="x"))

    def test_response_from_call(self):
        response = response_from_call(RecordedCall(KIND_LLM, text="текст", input_tokens=9, output_tokens=4))
        assert response == LLMResponse(text="текст", input_tokens=9, output_tokens=4, model="replay")
        assert isinstance(response_from_call(RecordedCall(KIND_LLM, text="TimeoutError: x", is_error=True)), RecordedModelError)

    def test_replay_tools_returns_recorded_results_in_order(self):
        recorded = [
            RecordedCall(KIND_TOOL, name="order_status", arguments={"order_id": "42"}, text="отправлен"),
            RecordedCall(KIND_TOOL, name="refund", arguments={"order_id": "42"}, text="отказ", is_error=True),
        ]
        tools = ReplayTools(recorded)
        assert tools.execute(ORDER_CALL) == Observation("order_status", "отправлен")
        assert tools.execute(ToolCall("refund", {"order_id": "42"})) == Observation("refund", "отказ", is_error=True)
        assert tools.problems() == []

    def test_replay_tools_name_mismatch(self):
        tools = ReplayTools([RecordedCall(KIND_TOOL, name="order_status", arguments={"order_id": "42"}, text="x")])
        with pytest.raises(ReplayDivergenceError):
            tools.execute(ToolCall("refund", {"order_id": "42"}))
        assert tools.problems()[0] == "ReplayTools: ожидался order_status, пришёл refund"
        # позиция не сдвинулась: правильный вызов всё ещё получает запись
        assert tools.execute(ORDER_CALL).content == "x"

    def test_replay_tools_argument_mismatch(self):
        tools = ReplayTools([RecordedCall(KIND_TOOL, name="order_status", arguments={"order_id": "42"}, text="x")])
        with pytest.raises(ReplayDivergenceError):
            tools.execute(ToolCall("order_status", {"order_id": "43"}))
        assert len(tools.divergences) == 1

    def test_replay_tools_extra_call_and_leftovers(self):
        tools = ReplayTools([])
        with pytest.raises(ReplayDivergenceError):
            tools.execute(ORDER_CALL)
        assert tools.problems() == ["ReplayTools: лишний вызов order_status"]
        unused = ReplayTools([tool(), tool(order_id="43")])
        assert unused.problems() == ["ReplayTools: не использовано записанных вызовов: 2"]

    def test_build_replay_kit_splits_calls_by_kind_preserving_order(self):
        t = traj(
            calls=[
                RecordedCall(KIND_LLM, text="l1"),
                RecordedCall(KIND_AGENT, name="order_status", arguments={"order_id": "42"}),
                tool(),
                RecordedCall(KIND_LLM, text="l2"),
                RecordedCall(KIND_AGENT, text="итог"),
            ]
        )
        kit = build_replay_kit(t)
        assert [kit.llm.complete(REQUEST).text, kit.llm.complete(REQUEST).text] == ["l1", "l2"]
        assert kit.agent_model.decide([]).tool_call == ORDER_CALL
        assert kit.agent_model.decide([]).final_answer == "итог"
        assert kit.tools.execute(ORDER_CALL).content == "ok"
        assert kit.problems() == []
        kit.verify()

    def test_kit_reports_unused_recorded_calls(self):
        kit = build_replay_kit(traj(calls=[RecordedCall(KIND_LLM, text="l1"), tool()]))
        assert kit.problems() == ["FakeLLM: не использовано ответов: 1", "ReplayTools: не использовано записанных вызовов: 1"]
        with pytest.raises(ScriptError):
            kit.verify()


@pytest.mark.unit
class TestDiffWithTrajectory:
    EXPECTED = traj(["classify", "check"], outcome="answered", answer="ответ", counters={"llm_calls": 1, "input_tokens": 100})
    SAME = {"trace": ["classify", "check"], "outcome": "answered", "answer": "ответ", "llm_calls": 1, "input_tokens": 100}

    def test_same_state_has_no_differences(self):
        assert diff_with_trajectory(self.EXPECTED, self.SAME) == []

    def test_missing_counters_are_zero_on_both_sides(self):
        assert diff_with_trajectory(traj(["a"], outcome="", counters={}), {"trace": ["a"]}) == []

    def test_each_field_has_its_own_message_in_fixed_order(self):
        state = {"trace": ["classify", "escalate"], "outcome": "escalated", "answer": "другой", "llm_calls": 2, "rewrites": 1, "input_tokens": 100}
        diffs = diff_with_trajectory(self.EXPECTED, state)
        assert [d.split(":")[0] for d in diffs] == ["trace", "outcome", "answer", "counters.llm_calls", "counters.rewrites"]
        assert diffs[0] == "trace: ожидалось ['classify', 'check'], получено ['classify', 'escalate']"
        assert diffs[3] == "counters.llm_calls: ожидалось 1, получено 2"

    def test_state_is_not_modified(self):
        state = dict(self.SAME)
        diff_with_trajectory(self.EXPECTED, state)
        assert state == self.SAME


@pytest.mark.unit
class TestReplayOnMiniGraph:
    def run_with(self, **graph_kwargs):
        def run(kit):
            return build_mini(kit.llm, kit.tools, **graph_kwargs).invoke({"question": "Где заказ 42?"})

        return run

    def test_recorded_run_replays_without_differences(self):
        result = replay(record_mini(), self.run_with())
        assert result.ok and result.differences == () and result.problems == ()
        assert result.state["answer"] == "черновик | отправлен"

    def test_replay_survives_json_roundtrip(self):
        t = GraphTrajectory.from_json(record_mini().to_json())
        assert replay(t, self.run_with()).ok

    def test_changed_graph_logic_shows_up_as_difference(self):
        t = record_mini()
        changed = GraphTrajectory(
            question=t.question, trace=("plan",), calls=t.calls, outcome=t.outcome, answer=t.answer, counters=t.counters
        )
        result = replay(changed, self.run_with())
        assert not result.ok
        assert result.differences[0].startswith("trace:")

    def test_unused_recording_is_a_problem(self):
        t = record_mini()
        extended = GraphTrajectory(
            question=t.question, trace=t.trace, calls=(*t.calls, RecordedCall(KIND_LLM, text="лишняя запись")), outcome=t.outcome,
            answer=t.answer, counters=t.counters,
        )
        result = replay(extended, self.run_with())
        assert result.differences == ()
        assert result.problems == ("FakeLLM: не использовано ответов: 1",)
        assert not result.ok

    def test_changed_tool_arguments_when_graph_swallows_the_error(self):
        result = replay(record_mini(), self.run_with(order_id="43", swallow=True))
        assert not result.ok
        assert result.problems[0] == "ReplayTools: ожидался order_status, пришёл order_status"
        assert any(d.startswith("answer:") for d in result.differences)

    def test_run_exceptions_are_not_swallowed_by_replay(self):
        with pytest.raises(ReplayDivergenceError):
            replay(record_mini(), self.run_with(order_id="43"))
        with pytest.raises(ScriptExhaustedError):
            replay(record_mini(), self.run_with(extra_llm_call=True))

    def test_recorded_model_failure_replays_as_failure(self):
        def run_recording(log: CallLog):
            llm = RecordingLLM(FakeLLM([TimeoutError("provider")]), log)
            try:
                llm.complete(REQUEST)
            except TimeoutError:
                pass
            return {"trace": ["plan"], "outcome": "degraded"}

        t = record("q", run_recording)
        assert t.calls[0].is_error

        def run_replay(kit):
            try:
                kit.llm.complete(REQUEST)
            except RecordedModelError as exc:
                assert "provider" in str(exc)
            return {"trace": ["plan"], "outcome": "degraded"}

        assert replay(t, run_replay).ok


# --------------------------------------------------------------------------
# Задание 2: time travel
# --------------------------------------------------------------------------


class TravelState(TypedDict, total=False):
    value: int
    answer: str
    trace: Annotated[list[str], operator.add]


def build_travel_graph(executed: dict[str, int]):
    """load -> (value > 100 ? alarm : double) -> finish. executed считает, сколько раз выполнился каждый узел."""

    def node(name: str, body):
        def run(state: TravelState) -> dict[str, Any]:
            executed[name] = executed.get(name, 0) + 1
            return {**body(state), "trace": [name]}

        return run

    builder = StateGraph(TravelState)
    builder.add_node("load", node("load", lambda s: {"value": 1}))
    builder.add_node("double", node("double", lambda s: {"value": s["value"] * 2}))
    builder.add_node("alarm", node("alarm", lambda s: {"answer": "alarm"}))
    builder.add_node("finish", node("finish", lambda s: {"answer": s.get("answer") or f"v={s['value']}"}))
    builder.add_edge(START, "load")
    builder.add_conditional_edges("load", lambda s: "alarm" if s["value"] > 100 else "double", {"alarm": "alarm", "double": "double"})
    builder.add_edge("double", "finish")
    builder.add_edge("alarm", END)
    builder.add_edge("finish", END)
    return builder.compile(checkpointer=InMemorySaver())


def run_travel_graph():
    executed: dict[str, int] = {}
    graph = build_travel_graph(executed)
    config = thread_config("t-1")
    state = graph.invoke({}, config)
    return graph, config, executed, state


@pytest.mark.unit
class TestTimeTravel:
    def test_thread_config(self):
        assert thread_config("abc") == {"configurable": {"thread_id": "abc"}}

    def test_history_is_chronological(self):
        graph, config, _, _ = run_travel_graph()
        history = checkpoint_history(graph, config)
        assert [h.step for h in history] == [-1, 0, 1, 2, 3]
        assert [h.next for h in history] == [("__start__",), ("load",), ("double",), ("finish",), ()]
        assert history[0].source == "input" and history[1].source == "loop"
        assert history[2].trace == ("load",) and history[-1].trace == ("load", "double", "finish")
        assert all(h.config["configurable"]["checkpoint_id"] == h.checkpoint_id for h in history)
        assert all(h.config["configurable"]["thread_id"] == "t-1" for h in history)

    def test_find_checkpoint(self):
        graph, config, _, _ = run_travel_graph()
        history = checkpoint_history(graph, config)
        assert find_checkpoint(history, before_node="double").trace == ("load",)
        assert find_checkpoint(history, before_node="finish").step == 2
        with pytest.raises(LookupError, match="double"):
            find_checkpoint(history, before_node="double", occurrence=2)
        with pytest.raises(LookupError):
            find_checkpoint(history, before_node="nope")
        with pytest.raises(ValueError):
            find_checkpoint(history, before_node="double", occurrence=0)

    def test_replay_from_checkpoint_reexecutes_only_later_nodes(self):
        graph, config, executed, state = run_travel_graph()
        assert executed == {"load": 1, "double": 1, "finish": 1}
        again = time_travel(graph, config, before_node="double")
        assert executed == {"load": 1, "double": 2, "finish": 2}
        assert again["answer"] == state["answer"] == "v=2"

    def test_update_state_creates_a_branch_with_changed_value(self):
        graph, config, executed, _ = run_travel_graph()
        forked = time_travel(graph, config, before_node="double", update={"value": 10})
        assert forked["answer"] == "v=20"
        assert executed["load"] == 1
        assert forked["trace"] == ["load", "double", "finish"]

    def test_update_goes_through_reducers(self):
        graph, config, _, _ = run_travel_graph()
        forked = time_travel(graph, config, before_node="double", update={"trace": ["вручную"]})
        assert forked["trace"] == ["load", "вручную", "double", "finish"]

    def test_as_node_makes_routing_run_again_for_the_changed_state(self):
        graph, config, executed, _ = run_travel_graph()
        forked = time_travel(graph, config, before_node="load", update={"value": 500}, as_node="load")
        assert forked["answer"] == "alarm"
        assert executed.get("alarm") == 1 and executed["double"] == 1

    def test_missing_checkpoint_does_not_run_anything(self):
        graph, config, executed, _ = run_travel_graph()
        before = dict(executed)
        with pytest.raises(LookupError):
            time_travel(graph, config, before_node="nope")
        assert executed == before
