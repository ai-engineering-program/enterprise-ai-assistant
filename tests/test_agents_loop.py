from __future__ import annotations

import json

import pytest

from app.agents.loop import (
    AgentResult,
    LLMClientAgentModel,
    Message,
    ModelTurn,
    Observation,
    StepEvent,
    StopReason,
    UnknownAgentToolError,
    execute_tool,
    run_agent,
)
from app.routing.tool_guard import ToolCall
from app.structured.contract import GenerationRequest, LLMResponse


class ScriptedModel:
    """Отдаёт заранее заданные ответы по очереди. Элемент-исключение выбрасывается."""

    def __init__(self, script):
        self.script = list(script)
        self.seen: list[tuple[Message, ...]] = []

    def decide(self, messages):
        self.seen.append(messages)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class RepeatingModel:
    """Модель из инцидента: каждый раз просит один и тот же инструмент с чуть другим запросом."""

    def __init__(self):
        self.calls = 0

    def decide(self, messages):
        self.calls += 1
        return ModelTurn(tool_call=ToolCall("search_orders", {"query": f"заказ 48-1{self.calls}"}),
                         input_tokens=100, output_tokens=10)


def call(name="search_orders", **arguments):
    return ModelTurn(tool_call=ToolCall(name, arguments), input_tokens=100, output_tokens=10)


def final(text="Заказ в пути", **kw):
    return ModelTurn(final_answer=text, input_tokens=100, output_tokens=10, **kw)


@pytest.mark.unit
class TestTypes:
    def test_model_turn_needs_exactly_one(self):
        with pytest.raises(ValueError):
            ModelTurn()
        with pytest.raises(ValueError):
            ModelTurn(final_answer="x", tool_call=ToolCall("t", {}))

    def test_tool_call_is_the_one_from_course_5(self):
        from app.routing import tool_guard
        from app.agents import loop
        assert loop.ToolCall is tool_guard.ToolCall

    def test_stop_reasons(self):
        assert {r.value for r in StopReason} >= {"final_answer", "max_steps", "model_error", "unknown_tool"}


@pytest.mark.unit
class TestExecuteTool:
    def test_returns_observation(self):
        obs = execute_tool({"search_orders": lambda a: f"найден {a['id']}"}, ToolCall("search_orders", {"id": 7}))
        assert obs == Observation("search_orders", "найден 7", is_error=False)

    def test_non_string_result_is_stringified(self):
        obs = execute_tool({"count": lambda a: 42}, ToolCall("count", {}))
        assert obs.content == "42"

    def test_empty_result_is_kept_as_is(self):
        obs = execute_tool({"search_orders": lambda a: ""}, ToolCall("search_orders", {}))
        assert obs.content == "" and obs.is_error is False

    def test_unknown_tool_raises_and_does_not_call(self):
        with pytest.raises(UnknownAgentToolError):
            execute_tool({}, ToolCall("refund_money", {}))

    def test_tool_exception_becomes_error_observation(self):
        def boom(args):
            raise TimeoutError("сервис заказов не ответил")

        obs = execute_tool({"search_orders": boom}, ToolCall("search_orders", {}))
        assert obs.is_error is True
        assert "TimeoutError" in obs.content and "сервис заказов не ответил" in obs.content


@pytest.mark.unit
class TestRunAgent:
    def test_final_answer_on_first_step(self):
        model = ScriptedModel([final()])
        result = run_agent(model, {}, "Где мой заказ?")
        assert result.ok and result.stop_reason is StopReason.FINAL_ANSWER
        assert result.answer == "Заказ в пути"
        assert result.steps == 1 and result.tool_calls == () and result.observations == ()
        assert result.messages[0] == Message("user", "Где мой заказ?")
        assert result.messages[-1].role == "assistant"

    def test_system_prompt_goes_first(self):
        model = ScriptedModel([final()])
        result = run_agent(model, {}, "вопрос", system_prompt="Ты ассистент поддержки")
        assert result.messages[0].role == "system" and result.messages[1].role == "user"

    def test_tool_then_final_feeds_observation_back(self):
        model = ScriptedModel([call(order="48-117"), final("Заказ 48-117 собран")])
        tools = {"search_orders": lambda a: f"статус {a['order']}: собран"}
        result = run_agent(model, tools, "Статус 48-117?")
        assert result.ok and result.steps == 2
        assert result.tool_calls == (ToolCall("search_orders", {"order": "48-117"}),)
        assert result.observations == (Observation("search_orders", "статус 48-117: собран"),)
        second_call_history = model.seen[1]
        assert second_call_history[-2].tool_call == ToolCall("search_orders", {"order": "48-117"})
        assert second_call_history[-1].role == "tool"
        assert second_call_history[-1].content == "статус 48-117: собран"
        assert second_call_history[-1].tool_name == "search_orders"

    def test_incident_endless_empty_results_stop_at_max_steps(self):
        model = RepeatingModel()
        executed = []

        def search_orders(args):
            executed.append(dict(args))
            return "[]"

        result = run_agent(model, {"search_orders": search_orders}, "Статус заказа 48-117?", max_steps=5)
        assert result.stop_reason is StopReason.MAX_STEPS and not result.ok
        assert result.answer is None
        assert result.steps == 5 == model.calls
        assert len(executed) == 5 == len(result.tool_calls) == len(result.observations)

    def test_hard_ceiling_is_respected_for_huge_scripts(self):
        model = RepeatingModel()
        result = run_agent(model, {"search_orders": lambda a: ""}, "x", max_steps=50)
        assert model.calls == 50 and result.stop_reason is StopReason.MAX_STEPS

    def test_answer_on_last_allowed_step_is_success(self):
        model = ScriptedModel([call(), call(), final()])
        result = run_agent(model, {"search_orders": lambda a: "[]"}, "x", max_steps=3)
        assert result.ok and result.steps == 3

    def test_max_steps_one(self):
        result = run_agent(ScriptedModel([call()]), {"search_orders": lambda a: "x"}, "x", max_steps=1)
        assert result.stop_reason is StopReason.MAX_STEPS and result.steps == 1 and len(result.observations) == 1

    @pytest.mark.parametrize("bad", [0, -3])
    def test_invalid_max_steps(self, bad):
        model = ScriptedModel([final()])
        with pytest.raises(ValueError):
            run_agent(model, {}, "x", max_steps=bad)
        assert model.seen == []

    def test_model_exception_is_a_stop_reason_not_a_crash(self):
        model = ScriptedModel([call(), RuntimeError("provider 503")])
        result = run_agent(model, {"search_orders": lambda a: "x"}, "x")
        assert result.stop_reason is StopReason.MODEL_ERROR
        assert "RuntimeError" in result.error and "provider 503" in result.error
        assert result.steps == 2 and result.answer is None
        assert len(result.observations) == 1

    def test_unknown_tool_stops_without_executing(self):
        model = ScriptedModel([call("refund_money", amount=5000)])
        executed = []
        result = run_agent(model, {"search_orders": lambda a: executed.append(a)}, "верни деньги")
        assert result.stop_reason is StopReason.UNKNOWN_TOOL
        assert result.error == "refund_money"
        assert executed == []
        assert result.tool_calls == (ToolCall("refund_money", {"amount": 5000}),)
        assert result.observations == ()

    def test_tool_failure_is_observation_and_loop_continues(self):
        def flaky(args):
            raise ConnectionError("orders-db down")

        model = ScriptedModel([call(), final("Сервис заказов сейчас недоступен")])
        result = run_agent(model, {"search_orders": flaky}, "x")
        assert result.ok and result.steps == 2
        assert result.observations[0].is_error is True
        assert "ConnectionError" in model.seen[1][-1].content

    def test_tokens_are_summed(self):
        model = ScriptedModel([call(), call(), final()])
        result = run_agent(model, {"search_orders": lambda a: "x"}, "x")
        assert (result.input_tokens, result.output_tokens) == (300, 30)

    def test_model_gets_snapshots_not_live_list(self):
        model = ScriptedModel([call(), final()])
        run_agent(model, {"search_orders": lambda a: "x"}, "x")
        assert isinstance(model.seen[0], tuple)
        assert len(model.seen[0]) == 1 and len(model.seen[1]) == 3

    def test_result_collections_are_tuples(self):
        result = run_agent(ScriptedModel([call(), final()]), {"search_orders": lambda a: "x"}, "x")
        assert isinstance(result.messages, tuple)
        assert isinstance(result.tool_calls, tuple) and isinstance(result.observations, tuple)

    def test_on_step_receives_every_step(self):
        events: list[StepEvent] = []
        model = ScriptedModel([call(), final()])
        run_agent(model, {"search_orders": lambda a: "ok"}, "x", on_step=events.append)
        assert [e.step for e in events] == [1, 2]
        assert events[0].observation == Observation("search_orders", "ok")
        assert events[0].turn.tool_call.name == "search_orders"
        assert events[1].observation is None and events[1].turn.final_answer == "Заказ в пути"

    def test_on_step_sees_failures_too(self):
        events: list[StepEvent] = []
        run_agent(ScriptedModel([RuntimeError("boom")]), {}, "x", on_step=events.append)
        assert len(events) == 1 and events[0].turn is None and "boom" in events[0].error
        events.clear()
        run_agent(ScriptedModel([call("nope")]), {}, "x", on_step=events.append)
        assert len(events) == 1 and events[0].error == "nope" and events[0].observation is None


class FakeClient:
    def __init__(self, texts):
        self.texts = list(texts)
        self.requests: list[GenerationRequest] = []

    def complete(self, request):
        self.requests.append(request)
        return LLMResponse(text=self.texts.pop(0), input_tokens=50, output_tokens=5, model="fake")


@pytest.mark.unit
class TestLLMClientAdapter:
    def test_agent_over_llm_client(self):
        client = FakeClient([
            json.dumps({"tool": "search_orders", "arguments": {"order": "48-117"}}),
            json.dumps({"final": "Заказ собран"}),
        ])
        model = LLMClientAgentModel(client, ["search_orders"], model="small")
        result = run_agent(model, {"search_orders": lambda a: "собран"}, "Статус?")
        assert result.ok and result.answer == "Заказ собран"
        assert (result.input_tokens, result.output_tokens) == (100, 10)
        assert client.requests[0].params["tools"] == ["search_orders"]
        assert client.requests[1].attempt == 2
        assert "tool[search_orders]: собран" in client.requests[1].prompt

    def test_garbage_from_client_is_model_error(self):
        model = LLMClientAgentModel(FakeClient(["Вот ответ: ..."]), [])
        result = run_agent(model, {}, "x")
        assert result.stop_reason is StopReason.MODEL_ERROR


@pytest.mark.integration
class TestLoopIntegration:
    def test_with_real_provider(self):
        pytest.skip("Нужен ключ провайдера — запускайте вручную")
