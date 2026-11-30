from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any, Sequence

import pytest

from app.agents.graph_guards import (
    DEFAULT_DEGRADED_MESSAGE,
    NODE_DEGRADE,
    NODE_GUARD_AGENT,
    NODE_GUARD_REWRITE,
    OUTCOME_DEGRADED,
    PARTIAL_HEADER,
    REASON_MAX_ITERATIONS,
    REASON_MODEL_ERROR,
    REASON_TOKEN_BUDGET,
    ROUTE_DEGRADE,
    LoopLimits,
    required_recursion_limit,
)
from app.agents.loop import ROLE_ASSISTANT, ROLE_SYSTEM, ROLE_TOOL, ROLE_USER, Message, ModelTurn, Observation, ToolCall
from app.agents.support_graph import (
    NODE_AGENT,
    NODE_CHECK,
    NODE_CLASSIFY,
    NODE_ESCALATE,
    NODE_GENERATE,
    NODE_REWRITE,
    NODE_TOOLS,
    OUTCOME_ANSWERED,
    OUTCOME_ESCALATED,
    ROUTE_DONE,
    ROUTE_FINAL,
    ROUTE_RETRY,
    ROUTE_TOOLS,
    AgentLoopDeps,
    SupportConfig,
    SupportDeps,
    agent_node,
    build_rewrite_prompt,
    build_support_builder,
    build_support_graph,
    degrade_node,
    rewrite_node,
    route_after_agent,
    route_after_check_loop,
    run_support,
    tools_node,
)
from app.rag.retriever import RetrievedChunk
from app.structured.contract import ContractValidationError, GenerationRequest, LLMResponse, ParseError

# --------------------------------------------------------------------------
# Fake-зависимости: без сети, без ключей, без реальных моделей
# --------------------------------------------------------------------------

GOOD_ANSWER = json.dumps({"answer": "Заказ 42 отправлен, возврат оформляется за 5 дней.", "sources": ["kb/refunds.md"]})
BAD_ANSWER = "это не JSON"
ORDER_CALL = ToolCall("order_status", {"order_id": "42"})


class FakeClassifier:
    def __init__(self, intent: str = "refund"):
        self.intent = intent

    def predict(self, text: str) -> Any:
        return SimpleNamespace(intent=self.intent, complexity="simple")


class FakeRetriever:
    def __init__(self, chunks: list[RetrievedChunk] | None = None):
        self.chunks = chunks or []

    def retrieve(self, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        return list(self.chunks)


class ScriptedLLM:
    """LLMClient со скриптом; когда скрипт кончился, повторяет последний ответ."""

    def __init__(self, texts: list[str], input_tokens: int = 100, output_tokens: int = 20):
        self.texts = list(texts)
        self.requests: list[GenerationRequest] = []
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens

    def complete(self, request: GenerationRequest) -> LLMResponse:
        self.requests.append(request)
        text = self.texts.pop(0) if len(self.texts) > 1 else self.texts[0]
        return LLMResponse(text=text, input_tokens=self.input_tokens, output_tokens=self.output_tokens, model="fake")


class MiniContract:
    contract_id = "support_answer@1"

    def parse(self, raw_text: str) -> Any:
        try:
            return json.loads(raw_text.strip())
        except ValueError as exc:
            raise ParseError(f"not json: {exc}") from exc

    def validate(self, data: Any) -> Any:
        errors = []
        if not isinstance(data, dict) or not str(data.get("answer", "")).strip():
            errors.append("answer: required")
        if not isinstance(data, dict) or not isinstance(data.get("sources"), list):
            errors.append("sources: must be a list")
        if errors:
            raise ContractValidationError("invalid answer", errors)
        return data


class ScriptedAgentModel:
    """AgentModel со скриптом ModelTurn; записывает снимки истории. Скрипт кончился -> повторяет последний ход."""

    def __init__(self, turns: Sequence[ModelTurn | Exception]):
        self.turns = list(turns)
        self.histories: list[Any] = []

    @property
    def calls(self) -> int:
        return len(self.histories)

    def decide(self, messages: Sequence[Message]) -> ModelTurn:
        self.histories.append(messages)
        turn = self.turns.pop(0) if len(self.turns) > 1 else self.turns[0]
        if isinstance(turn, Exception):
            raise turn
        return turn


class FakeTools:
    """ToolRunner: ответы по имени инструмента; Exception в значении — исполнитель падает."""

    def __init__(self, results: dict[str, Any] | None = None):
        self.results = results or {}
        self.calls: list[ToolCall] = []

    def execute(self, call: ToolCall) -> Observation:
        self.calls.append(call)
        value = self.results.get(call.name, "ok")
        if isinstance(value, Exception):
            raise value
        if isinstance(value, Observation):
            return value
        return Observation(call.name, str(value))


def tool_turn(call: ToolCall = ORDER_CALL, tokens: tuple[int, int] = (30, 10)) -> ModelTurn:
    return ModelTurn(tool_call=call, input_tokens=tokens[0], output_tokens=tokens[1])


def final_turn(text: str = GOOD_ANSWER, tokens: tuple[int, int] = (40, 15)) -> ModelTurn:
    return ModelTurn(final_answer=text, input_tokens=tokens[0], output_tokens=tokens[1])


def chunk(text: str, source: str, score: float) -> RetrievedChunk:
    return RetrievedChunk(text=text, source=source, score=score)


def make_deps(
    *,
    llm: ScriptedLLM | None = None,
    classifier: FakeClassifier | None = None,
    config: SupportConfig | None = None,
) -> SupportDeps:
    return SupportDeps(
        classifier=classifier or FakeClassifier(),
        retrievers={"kb": FakeRetriever([chunk("Возврат за 5 дней", "kb/refunds.md", 0.9)])},
        llm=llm or ScriptedLLM([GOOD_ANSWER]),
        contract=MiniContract(),
        config=config or SupportConfig(),
    )


def make_agent(turns: Sequence[ModelTurn | Exception], tools: FakeTools | None = None) -> AgentLoopDeps:
    return AgentLoopDeps(model=ScriptedAgentModel(turns), tools=tools or FakeTools({"order_status": "Заказ 42: отправлен"}))


# --------------------------------------------------------------------------
# Узлы циклов и функции маршрутов
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestAgentNode:
    def test_first_call_seeds_history_and_requests_tool(self):
        agent = make_agent([tool_turn(tokens=(30, 10))])
        state = {"question": "Где заказ 42?", "chunks": [chunk("Возврат за 5 дней", "kb/refunds.md", 0.9)]}
        update = agent_node(state, agent)

        messages = update["messages"]
        assert [m.role for m in messages] == [ROLE_SYSTEM, ROLE_USER, ROLE_ASSISTANT]
        assert "Где заказ 42?" in messages[1].content and "Возврат за 5 дней" in messages[1].content
        assert messages[2].tool_call == ORDER_CALL
        assert update["pending_call"] == ORDER_CALL
        assert update["agent_steps"] == 1 and update["llm_calls"] == 1
        assert (update["input_tokens"], update["output_tokens"]) == (30, 10)
        assert update["trace"] == [NODE_AGENT]
        assert "draft" not in update

    def test_model_receives_snapshot_tuple(self):
        agent = make_agent([tool_turn()])
        agent_node({"question": "q"}, agent)
        history = agent.model.histories[0]
        assert isinstance(history, tuple)
        assert [m.role for m in history] == [ROLE_SYSTEM, ROLE_USER]

    def test_later_call_does_not_seed_again(self):
        agent = make_agent([final_turn()])
        history = [
            Message(ROLE_SYSTEM, "s"),
            Message(ROLE_USER, "u"),
            Message(ROLE_ASSISTANT, "", tool_call=ORDER_CALL),
            Message(ROLE_TOOL, "Заказ 42: отправлен", tool_name="order_status"),
        ]
        update = agent_node({"question": "q", "messages": history}, agent)
        assert update["messages"] == [Message(ROLE_ASSISTANT, GOOD_ANSWER)]
        assert tuple(agent.model.histories[0]) == tuple(history)

    def test_final_answer_goes_to_draft(self):
        update = agent_node({"question": "q"}, make_agent([final_turn()]))
        assert update["draft"] == GOOD_ANSWER
        assert update["pending_call"] is None
        assert update["messages"][-1] == Message(ROLE_ASSISTANT, GOOD_ANSWER)

    def test_model_error_requests_degrade_instead_of_raising(self):
        agent = make_agent([RuntimeError("gateway timeout")])
        update = agent_node({"question": "q"}, agent)
        assert update["degrade_reason"] == REASON_MODEL_ERROR
        assert update["pending_call"] is None
        assert update["agent_steps"] == 1
        assert update["errors"] == [f"{NODE_AGENT}: RuntimeError: gateway timeout"]
        assert [m.role for m in update["messages"]] == [ROLE_SYSTEM, ROLE_USER]

    def test_state_is_not_modified(self):
        state = {"question": "q", "messages": [Message(ROLE_USER, "u")], "trace": ["x"]}
        agent_node(state, make_agent([final_turn()]))
        assert state == {"question": "q", "messages": [Message(ROLE_USER, "u")], "trace": ["x"]}


@pytest.mark.unit
class TestToolsNode:
    def test_executes_pending_call(self):
        tools = FakeTools({"order_status": "Заказ 42: отправлен"})
        update = tools_node({"pending_call": ORDER_CALL}, tools)
        assert tools.calls == [ORDER_CALL]
        assert update["messages"] == [Message(ROLE_TOOL, "Заказ 42: отправлен", tool_name="order_status")]
        assert update["tool_calls"] == 1
        assert update["pending_call"] is None
        assert update["observations"] == ["order_status: Заказ 42: отправлен"]
        assert update["errors"] == []
        assert update["trace"] == [NODE_TOOLS]

    def test_error_observation_is_data_for_the_model(self):
        tools = FakeTools({"order_status": Observation("order_status", "TimeoutError: crm", is_error=True)})
        update = tools_node({"pending_call": ORDER_CALL}, tools)
        assert update["observations"] == []
        assert update["errors"] == ["tools: order_status: TimeoutError: crm"]
        assert update["messages"][0].content == "TimeoutError: crm"
        assert update["tool_calls"] == 1

    def test_runner_exception_becomes_error_observation(self):
        tools = FakeTools({"order_status": ValueError("bad id")})
        update = tools_node({"pending_call": ORDER_CALL}, tools)
        assert update["messages"][0].content == "ValueError: bad id"
        assert update["errors"] and update["observations"] == []
        assert update["pending_call"] is None

    def test_no_pending_call_is_a_noop(self):
        tools = FakeTools()
        assert tools_node({}, tools) == {"trace": [NODE_TOOLS]}
        assert tools.calls == []


@pytest.mark.unit
class TestRewriteAndDegradeNodes:
    def test_rewrite_prompt_contains_draft_and_errors(self):
        prompt = build_rewrite_prompt("Как вернуть?", [], BAD_ANSWER, ["not json: x"])
        assert BAD_ANSWER in prompt and "- not json: x" in prompt and "Как вернуть?" in prompt

    def test_rewrite_calls_llm_and_counts(self):
        llm = ScriptedLLM([GOOD_ANSWER], input_tokens=120, output_tokens=30)
        state = {"question": "Как вернуть?", "draft": BAD_ANSWER, "check_errors": ["not json: x"]}
        update = rewrite_node(state, make_deps(llm=llm))
        assert update == {
            "draft": GOOD_ANSWER,
            "rewrites": 1,
            "llm_calls": 1,
            "input_tokens": 120,
            "output_tokens": 30,
            "trace": [NODE_REWRITE],
        }
        assert BAD_ANSWER in llm.requests[0].prompt and "not json: x" in llm.requests[0].prompt

    def test_degrade_node_uses_configured_message(self):
        deps = make_deps(config=SupportConfig(degraded_message="Сервис занят"))
        update = degrade_node({"degrade_reason": REASON_MAX_ITERATIONS}, deps)
        assert update["answer"] == "Сервис занят"
        assert update["outcome"] == OUTCOME_DEGRADED
        assert update["trace"] == [NODE_DEGRADE]


@pytest.mark.unit
class TestLoopRoutes:
    def test_route_after_agent(self):
        assert route_after_agent({"pending_call": ORDER_CALL}) == ROUTE_TOOLS
        assert route_after_agent({"pending_call": None, "draft": "x"}) == ROUTE_FINAL
        assert route_after_agent({}) == ROUTE_FINAL

    def test_model_error_beats_pending_call(self):
        assert route_after_agent({"degrade_reason": REASON_MODEL_ERROR}) == ROUTE_DEGRADE

    def test_route_after_check_loop(self):
        assert route_after_check_loop({"check_ok": True}) == ROUTE_DONE
        assert route_after_check_loop({"check_ok": False}) == ROUTE_RETRY
        assert route_after_check_loop({}) == ROUTE_RETRY


# --------------------------------------------------------------------------
# Граф: цикл агента, цикл переписывания, лимиты
# --------------------------------------------------------------------------


def edges_of(graph: Any) -> set[tuple[str, str]]:
    return {(e.source, e.target) for e in graph.get_graph().edges}


@pytest.mark.unit
class TestGraphStructure:
    def test_without_extensions_graph_is_the_one_from_lesson_3_1(self):
        nodes = set(build_support_graph(make_deps()).get_graph().nodes)
        assert nodes == {"__start__", NODE_CLASSIFY, "retrieve_kb", NODE_GENERATE, NODE_CHECK, NODE_ESCALATE, "__end__"}

    def test_limits_add_rewrite_loop(self):
        graph = build_support_graph(make_deps(), limits=LoopLimits())
        assert set(graph.get_graph().nodes) == {
            "__start__",
            NODE_CLASSIFY,
            "retrieve_kb",
            NODE_GENERATE,
            NODE_CHECK,
            NODE_ESCALATE,
            NODE_GUARD_REWRITE,
            NODE_REWRITE,
            NODE_DEGRADE,
            "__end__",
        }
        edges = edges_of(graph)
        assert (NODE_CHECK, NODE_GUARD_REWRITE) in edges and (NODE_CHECK, "__end__") in edges
        assert (NODE_CHECK, NODE_ESCALATE) not in edges
        assert (NODE_GUARD_REWRITE, NODE_REWRITE) in edges and (NODE_GUARD_REWRITE, NODE_DEGRADE) in edges
        assert (NODE_REWRITE, NODE_CHECK) in edges
        assert (NODE_DEGRADE, "__end__") in edges

    def test_agent_loop_edges(self):
        graph = build_support_graph(make_deps(), agent=make_agent([final_turn()]))
        drawable = graph.get_graph()
        assert NODE_GENERATE not in drawable.nodes
        assert {NODE_GUARD_AGENT, NODE_AGENT, NODE_TOOLS, NODE_GUARD_REWRITE, NODE_REWRITE, NODE_DEGRADE} <= set(drawable.nodes)
        edges = edges_of(graph)
        assert ("retrieve_kb", NODE_GUARD_AGENT) in edges
        assert (NODE_GUARD_AGENT, NODE_AGENT) in edges and (NODE_GUARD_AGENT, NODE_DEGRADE) in edges
        assert (NODE_AGENT, NODE_TOOLS) in edges and (NODE_AGENT, NODE_CHECK) in edges and (NODE_AGENT, NODE_DEGRADE) in edges
        assert (NODE_TOOLS, NODE_GUARD_AGENT) in edges  # сам цикл

    def test_agent_without_limits_gets_default_limits(self):
        graph = build_support_graph(make_deps(), agent=make_agent([final_turn()]))
        assert NODE_GUARD_AGENT in graph.get_graph().nodes

    def test_builder_is_still_not_compiled(self):
        builder = build_support_builder(make_deps(), agent=make_agent([final_turn()]), limits=LoopLimits())
        assert hasattr(builder, "compile") and not hasattr(builder, "invoke")
        builder.add_node("extra", lambda state: {"trace": ["extra"]})
        assert "extra" in builder.nodes

    def test_mermaid_export_contains_guards(self):
        mermaid = build_support_graph(make_deps(), agent=make_agent([final_turn()]), limits=LoopLimits()).get_graph().draw_mermaid()
        for name in (NODE_GUARD_AGENT, NODE_GUARD_REWRITE, NODE_TOOLS, NODE_DEGRADE):
            assert name in mermaid


@pytest.mark.unit
class TestAgentLoopRuns:
    def test_tool_then_final_answer(self):
        tools = FakeTools({"order_status": "Заказ 42: отправлен"})
        agent = make_agent([tool_turn(), final_turn()], tools)
        graph = build_support_graph(make_deps(), agent=agent, limits=LoopLimits())
        result = run_support(graph, "Где заказ 42?")

        assert result["outcome"] == OUTCOME_ANSWERED
        assert result["answer"].startswith("Заказ 42 отправлен")
        assert result["trace"] == [
            NODE_CLASSIFY,
            "retrieve_kb",
            NODE_GUARD_AGENT,
            NODE_AGENT,
            NODE_TOOLS,
            NODE_GUARD_AGENT,
            NODE_AGENT,
            NODE_CHECK,
        ]
        assert tools.calls == [ORDER_CALL]
        assert (result["agent_steps"], result["tool_calls"], result["llm_calls"]) == (2, 1, 2)
        assert result["input_tokens"] == 30 + 40 and result["output_tokens"] == 10 + 15
        # вторая итерация видит результат инструмента
        second_history = agent.model.histories[1]
        assert second_history[-1].role == ROLE_TOOL and second_history[-1].content == "Заказ 42: отправлен"
        assert "degrade_reason" not in result and result["rewrites"] == 0

    def test_endless_tool_calls_end_in_degraded_answer_not_exception(self):
        tools = FakeTools({"order_status": "Заказ 42: отправлен"})
        agent = make_agent([tool_turn()], tools)  # модель всегда просит инструмент
        limits = LoopLimits(max_agent_steps=3)
        graph = build_support_graph(make_deps(), agent=agent, limits=limits)
        result = run_support(graph, "Где заказ 42?", config={"recursion_limit": required_recursion_limit(limits, with_agent=True)})

        assert result["outcome"] == OUTCOME_DEGRADED
        assert result["degrade_reason"] == REASON_MAX_ITERATIONS
        assert agent.model.calls == 3 and result["agent_steps"] == 3
        assert result["trace"][-2:] == [NODE_GUARD_AGENT, NODE_DEGRADE]
        assert result["answer"].startswith(DEFAULT_DEGRADED_MESSAGE)
        assert PARTIAL_HEADER in result["answer"] and "order_status: Заказ 42: отправлен" in result["answer"]

    def test_token_budget_stops_the_loop(self):
        agent = make_agent([tool_turn(tokens=(350, 100))])
        limits = LoopLimits(max_agent_steps=10, max_total_tokens=1000)
        graph = build_support_graph(make_deps(), agent=agent, limits=limits)
        result = run_support(graph, "q", config={"recursion_limit": 60})
        # 450 -> 900 -> 1350: после третьего шага guard видит перерасход
        assert agent.model.calls == 3
        assert result["degrade_reason"] == REASON_TOKEN_BUDGET
        assert result["outcome"] == OUTCOME_DEGRADED

    def test_step_reserve_stops_earlier(self):
        agent = make_agent([tool_turn(tokens=(350, 100))])
        limits = LoopLimits(max_agent_steps=10, max_total_tokens=1000, step_reserve_tokens=200)
        graph = build_support_graph(make_deps(), agent=agent, limits=limits)
        result = run_support(graph, "q", config={"recursion_limit": 60})
        assert agent.model.calls == 2  # 900 + 200 >= 1000
        assert result["degrade_reason"] == REASON_TOKEN_BUDGET

    def test_tool_failure_is_observation_and_loop_continues(self):
        tools = FakeTools({"order_status": Observation("order_status", "TimeoutError: crm", is_error=True)})
        agent = make_agent([tool_turn(), final_turn()], tools)
        result = run_support(build_support_graph(make_deps(), agent=agent, limits=LoopLimits()), "q")
        assert result["outcome"] == OUTCOME_ANSWERED
        assert result["errors"] == ["tools: order_status: TimeoutError: crm"]
        assert agent.model.histories[1][-1].content == "TimeoutError: crm"

    def test_model_error_degrades(self):
        agent = make_agent([RuntimeError("gateway timeout")])
        result = run_support(build_support_graph(make_deps(), agent=agent, limits=LoopLimits()), "q")
        assert result["outcome"] == OUTCOME_DEGRADED
        assert result["degrade_reason"] == REASON_MODEL_ERROR
        assert result["trace"][-2:] == [NODE_AGENT, NODE_DEGRADE]
        assert result["errors"] == [f"{NODE_AGENT}: RuntimeError: gateway timeout"]

    def test_intent_escalation_never_reaches_the_agent(self):
        agent = make_agent([final_turn()])
        deps = make_deps(classifier=FakeClassifier(intent="legal"))
        result = run_support(build_support_graph(deps, agent=agent, limits=LoopLimits()), "Подам в суд")
        assert result["outcome"] == OUTCOME_ESCALATED
        assert agent.model.calls == 0

    def test_bad_final_answer_goes_through_rewrite_loop(self):
        llm = ScriptedLLM([GOOD_ANSWER])
        agent = make_agent([final_turn(BAD_ANSWER)])
        graph = build_support_graph(make_deps(llm=llm), agent=agent, limits=LoopLimits())
        result = run_support(graph, "q")
        assert result["outcome"] == OUTCOME_ANSWERED
        assert result["rewrites"] == 1
        assert result["trace"][-4:] == [NODE_CHECK, NODE_GUARD_REWRITE, NODE_REWRITE, NODE_CHECK]
        assert BAD_ANSWER in llm.requests[0].prompt


@pytest.mark.unit
class TestRewriteLoopRuns:
    def test_second_attempt_passes(self):
        llm = ScriptedLLM([BAD_ANSWER, GOOD_ANSWER])
        result = run_support(build_support_graph(make_deps(llm=llm), limits=LoopLimits()), "Как вернуть?")
        assert result["outcome"] == OUTCOME_ANSWERED
        assert result["rewrites"] == 1 and result["llm_calls"] == 2
        assert result["trace"] == [
            NODE_CLASSIFY,
            "retrieve_kb",
            NODE_GENERATE,
            NODE_CHECK,
            NODE_GUARD_REWRITE,
            NODE_REWRITE,
            NODE_CHECK,
        ]
        assert "Ошибки" in llm.requests[1].prompt and "not json" in llm.requests[1].prompt

    def test_check_that_never_passes_degrades_after_limit(self):
        llm = ScriptedLLM([BAD_ANSWER])  # всегда плохой ответ
        limits = LoopLimits(max_rewrites=2)
        result = run_support(build_support_graph(make_deps(llm=llm), limits=limits), "Как вернуть?")
        assert result["outcome"] == OUTCOME_DEGRADED
        assert result["degrade_reason"] == REASON_MAX_ITERATIONS
        assert result["rewrites"] == 2 and result["llm_calls"] == 3 and len(llm.requests) == 3
        assert result["answer"] == DEFAULT_DEGRADED_MESSAGE
        assert result["trace"][-2:] == [NODE_GUARD_REWRITE, NODE_DEGRADE]
        assert result["check_ok"] is False and result["check_errors"]

    def test_zero_rewrites_degrades_immediately(self):
        llm = ScriptedLLM([BAD_ANSWER])
        result = run_support(build_support_graph(make_deps(llm=llm), limits=LoopLimits(max_rewrites=0)), "q")
        assert result["outcome"] == OUTCOME_DEGRADED
        assert len(llm.requests) == 1

    def test_token_budget_cuts_rewrites(self):
        llm = ScriptedLLM([BAD_ANSWER], input_tokens=400, output_tokens=100)
        limits = LoopLimits(max_rewrites=5, max_total_tokens=1000)
        result = run_support(build_support_graph(make_deps(llm=llm), limits=limits), "q")
        assert result["degrade_reason"] == REASON_TOKEN_BUDGET
        assert len(llm.requests) == 2  # 500 -> 1000: второе переписывание уже не стартует

    def test_without_limits_failed_check_still_escalates(self):
        llm = ScriptedLLM([BAD_ANSWER])
        result = run_support(build_support_graph(make_deps(llm=llm)), "q")
        assert result["outcome"] == OUTCOME_ESCALATED
        assert len(llm.requests) == 1

    def test_runs_do_not_share_counters(self):
        llm = ScriptedLLM([BAD_ANSWER])
        graph = build_support_graph(make_deps(llm=llm), limits=LoopLimits(max_rewrites=1))
        first = run_support(graph, "a")
        second = run_support(graph, "b")
        assert first["rewrites"] == second["rewrites"] == 1
        assert second["outcome"] == OUTCOME_DEGRADED


@pytest.mark.unit
class TestRecursionLimitIsOnlyABackstop:
    def test_guard_stops_the_loop_before_recursion_limit(self):
        agent = make_agent([tool_turn()])
        limits = LoopLimits(max_agent_steps=2)
        graph = build_support_graph(make_deps(), agent=agent, limits=limits)
        result = run_support(graph, "q", config={"recursion_limit": 25})
        assert result["outcome"] == OUTCOME_DEGRADED

    def test_without_effective_guard_recursion_limit_raises(self):
        from langgraph.errors import GraphRecursionError

        agent = make_agent([tool_turn()])
        limits = LoopLimits(max_agent_steps=1000, max_total_tokens=10**9)
        graph = build_support_graph(make_deps(), agent=agent, limits=limits)
        with pytest.raises(GraphRecursionError):
            run_support(graph, "q", config={"recursion_limit": 12})
        assert agent.model.calls < 12

    @pytest.mark.parametrize("steps,rewrites", [(1, 0), (3, 2), (6, 2)])
    def test_required_limit_is_exact_for_worst_agent_run(self, steps, rewrites):
        from langgraph.errors import GraphRecursionError

        limits = LoopLimits(max_agent_steps=steps, max_rewrites=rewrites)
        needed = required_recursion_limit(limits, with_agent=True, margin=0)

        def run(limit: int):
            # худший путь: steps-1 вызовов инструментов, затем плохой ответ, затем исчерпание переписываний
            turns = [tool_turn()] * (steps - 1) + [final_turn(BAD_ANSWER)]
            graph = build_support_graph(make_deps(llm=ScriptedLLM([BAD_ANSWER])), agent=make_agent(turns), limits=limits)
            return run_support(graph, "q", config={"recursion_limit": limit})

        assert run(needed)["outcome"] == OUTCOME_DEGRADED
        with pytest.raises(GraphRecursionError):
            run(needed - 1)

    @pytest.mark.parametrize("rewrites", [0, 2, 4])
    def test_required_limit_is_exact_for_plain_graph(self, rewrites):
        from langgraph.errors import GraphRecursionError

        limits = LoopLimits(max_rewrites=rewrites)
        needed = required_recursion_limit(limits, with_agent=False, margin=0)

        def run(limit: int):
            graph = build_support_graph(make_deps(llm=ScriptedLLM([BAD_ANSWER])), limits=limits)
            return run_support(graph, "q", config={"recursion_limit": limit})

        assert run(needed)["outcome"] == OUTCOME_DEGRADED
        with pytest.raises(GraphRecursionError):
            run(needed - 1)


@pytest.mark.integration
class TestWithCheckpointer:
    """Граф с циклом работает с checkpointer (подробности — урок 3.3). Нужен только langgraph."""

    def test_state_is_available_by_thread_id(self):
        from langgraph.checkpoint.memory import InMemorySaver

        agent = make_agent([tool_turn(), final_turn()])
        graph = build_support_graph(make_deps(), agent=agent, limits=LoopLimits(), checkpointer=InMemorySaver())
        config = {"configurable": {"thread_id": "t-loop"}}
        run_support(graph, "Где заказ 42?", config=config)
        values = graph.get_state(config).values
        assert values["outcome"] == OUTCOME_ANSWERED
        assert values["agent_steps"] == 2 and values["tool_calls"] == 1
