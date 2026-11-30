from __future__ import annotations

import json

import pytest

from app.agents.loop import AgentResult, Message, ModelTurn, Observation, StepEvent, StopReason, run_agent
from app.agents.trajectory import (
    DEFAULT_PREVIEW_CHARS,
    KIND_FINAL,
    KIND_MODEL_ERROR,
    KIND_TOOL_CALL,
    KIND_UNKNOWN_TOOL,
    SCHEMA_VERSION,
    Trajectory,
    TrajectoryRecorder,
    TrajectoryStep,
    TrajectorySummary,
    clip_text,
    run_recorded,
)
from app.routing.tool_guard import ToolCall


class FakeClock:
    """Часы с заранее заданными показаниями. Считает, сколько раз их спросили."""

    def __init__(self, *ticks: float):
        self._ticks = list(ticks)
        self.calls = 0

    def __call__(self) -> float:
        self.calls += 1
        return self._ticks.pop(0)


class ScriptedModel:
    def __init__(self, script):
        self.script = list(script)

    def decide(self, messages):
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def call_turn(name="search_orders", i=100, o=10, **arguments):
    return ModelTurn(tool_call=ToolCall(name, arguments), input_tokens=i, output_tokens=o)


def final_turn(text="Заказ в пути", i=100, o=10):
    return ModelTurn(final_answer=text, input_tokens=i, output_tokens=o)


def rub(input_tokens: int, output_tokens: int) -> float:
    # 1 ₽ за 1000 входных и 4 ₽ за 1000 выходных токенов: удобные круглые числа
    return input_tokens / 1000 + output_tokens * 4 / 1000


def _loop_ready() -> bool:
    try:
        result = run_agent(ScriptedModel([final_turn()]), {}, "проверка")
    except Exception:
        return False
    return isinstance(result, AgentResult)


needs_loop = pytest.mark.skipif(
    not _loop_ready(), reason="сначала выполните задание урока 1.1: app/agents/loop.py (run_agent)"
)


@pytest.mark.unit
class TestClipText:
    def test_short_text_untouched(self):
        assert clip_text("abc", 5) == ("abc", False)
        assert clip_text("abcde", 5) == ("abcde", False)

    def test_long_text_clipped(self):
        assert clip_text("abcdef", 5) == ("abcde", True)

    def test_zero_limit(self):
        assert clip_text("abc", 0) == ("", True)
        assert clip_text("", 0) == ("", False)

    def test_negative_limit(self):
        with pytest.raises(ValueError):
            clip_text("abc", -1)


@pytest.mark.unit
class TestTrajectoryStep:
    def test_defaults(self):
        step = TrajectoryStep(1, KIND_FINAL)
        assert step.arguments == {} and step.cost_rub == 0.0 and step.truncated is False

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"step": 0, "kind": KIND_FINAL},
            {"step": 1, "kind": "wandering"},
            {"step": 1, "kind": KIND_FINAL, "input_tokens": -1},
            {"step": 1, "kind": KIND_FINAL, "output_tokens": -1},
            {"step": 1, "kind": KIND_FINAL, "latency_s": -0.1},
            {"step": 1, "kind": KIND_FINAL, "cost_rub": -0.01},
        ],
    )
    def test_validation(self, kwargs):
        with pytest.raises(ValueError):
            TrajectoryStep(**kwargs)

    def test_dict_roundtrip(self):
        step = TrajectoryStep(
            2, KIND_TOOL_CALL, tool_name="search_orders", arguments={"query": "48-1I7"},
            observation="[]", truncated=True, is_error=True, input_tokens=5, output_tokens=6,
            latency_s=1.5, cost_rub=0.25,
        )
        raw = step.to_dict()
        assert raw["tool_name"] == "search_orders" and raw["arguments"] == {"query": "48-1I7"}
        assert TrajectoryStep.from_dict(raw) == step

    def test_to_dict_copies_arguments(self):
        step = TrajectoryStep(1, KIND_TOOL_CALL, tool_name="t", arguments={"a": 1})
        step.to_dict()["arguments"]["a"] = 99
        assert step.arguments == {"a": 1}

    def test_from_dict_unknown_key(self):
        raw = TrajectoryStep(1, KIND_FINAL).to_dict()
        raw["colour"] = "red"
        with pytest.raises(ValueError):
            TrajectoryStep.from_dict(raw)


def make_trajectory() -> Trajectory:
    return Trajectory(
        run_id="r-1",
        task="где заказ 48-1I7?",
        stop_reason="final_answer",
        entries=(
            TrajectoryStep(1, KIND_TOOL_CALL, tool_name="search_orders", arguments={"query": "48-1I7"},
                           observation="[]", input_tokens=100, output_tokens=10, latency_s=1.0, cost_rub=0.14),
            TrajectoryStep(2, KIND_TOOL_CALL, tool_name="get_order", arguments={"id": 7},
                           observation="boom", is_error=True, input_tokens=150, output_tokens=10,
                           latency_s=4.0, cost_rub=0.19),
            TrajectoryStep(3, KIND_TOOL_CALL, tool_name="search_orders", arguments={"query": "4817"},
                           observation="[]", input_tokens=200, output_tokens=10, latency_s=2.0, cost_rub=0.24),
            TrajectoryStep(4, KIND_FINAL, answer="Заказ не найден", input_tokens=250, output_tokens=20,
                           latency_s=0.5, cost_rub=0.33),
        ),
    )


@pytest.mark.unit
class TestSummary:
    def test_counts_and_sums(self):
        s = make_trajectory().summary()
        assert isinstance(s, TrajectorySummary)
        assert s.steps == 4 and s.success is True and s.stop_reason == "final_answer"
        assert s.tool_calls == 3 and s.tool_errors == 1
        assert s.tool_counts == {"search_orders": 2, "get_order": 1}
        assert list(s.tool_counts) == ["search_orders", "get_order"]
        assert (s.input_tokens, s.output_tokens, s.total_tokens) == (700, 50, 750)
        assert s.cost_rub == pytest.approx(0.90)
        assert s.latency_s == pytest.approx(7.5)
        assert s.slowest_step == 2 and s.max_step_latency_s == pytest.approx(4.0)

    def test_slowest_step_is_first_on_tie(self):
        t = Trajectory("r", "t", "max_steps", (
            TrajectoryStep(1, KIND_TOOL_CALL, tool_name="a", latency_s=2.0),
            TrajectoryStep(2, KIND_TOOL_CALL, tool_name="a", latency_s=2.0),
        ))
        assert t.summary().slowest_step == 1

    def test_unsuccessful_reasons(self):
        for reason in ("max_steps", "model_error", "unknown_tool"):
            t = Trajectory("r", "t", reason, (TrajectoryStep(1, KIND_MODEL_ERROR),))
            assert t.summary().success is False

    def test_unknown_tool_counts_as_requested_tool(self):
        t = Trajectory("r", "t", "unknown_tool", (
            TrajectoryStep(1, KIND_UNKNOWN_TOOL, tool_name="refund_money", error="refund_money"),
        ))
        s = t.summary()
        assert s.tool_calls == 1 and s.tool_counts == {"refund_money": 1} and s.tool_errors == 0

    def test_empty_trajectory(self):
        s = Trajectory("r", "t", "max_steps", ()).summary()
        assert s.steps == 0 and s.cost_rub == 0.0 and s.slowest_step == 0 and s.max_step_latency_s == 0.0
        assert s.tool_counts == {}

    def test_summary_is_runlike(self):
        # RunLike из reliability.py (урок 1.3): steps: int, cost_rub: float, success: bool — без переходников
        s = make_trajectory().summary()
        assert isinstance(s.steps, int) and not isinstance(s.steps, bool)
        assert isinstance(s.cost_rub, float)
        assert isinstance(s.success, bool)

    def test_summary_to_dict_has_total_tokens(self):
        d = make_trajectory().summary().to_dict()
        assert d["total_tokens"] == 750 and d["steps"] == 4


@pytest.mark.unit
class TestJson:
    def test_roundtrip(self):
        t = make_trajectory()
        assert Trajectory.from_json(t.to_json()) == t
        assert Trajectory.from_dict(t.to_dict()) == t

    def test_cyrillic_is_readable(self):
        text = make_trajectory().to_json()
        assert "Заказ не найден" in text and "\\u" not in text

    def test_json_structure(self):
        raw = json.loads(make_trajectory().to_json())
        assert raw["schema_version"] == SCHEMA_VERSION
        assert raw["run_id"] == "r-1" and len(raw["entries"]) == 4
        assert raw["summary"]["steps"] == 4 and raw["summary"]["cost_rub"] == pytest.approx(0.90)

    def test_default_json_is_single_line(self):
        assert "\n" not in make_trajectory().to_json()
        assert "\n" in make_trajectory().to_json(indent=2)

    def test_schema_version_checked(self):
        raw = make_trajectory().to_dict()
        raw["schema_version"] = SCHEMA_VERSION + 1
        with pytest.raises(ValueError):
            Trajectory.from_dict(raw)
        del raw["schema_version"]
        with pytest.raises(ValueError):
            Trajectory.from_dict(raw)

    def test_summary_is_recomputed_not_trusted(self):
        raw = make_trajectory().to_dict()
        raw["summary"]["steps"] = 999
        assert Trajectory.from_dict(raw).summary().steps == 4

    def test_unserializable_argument_does_not_crash(self):
        t = Trajectory("r", "t", "final_answer", (
            TrajectoryStep(1, KIND_TOOL_CALL, tool_name="x", arguments={"obj": object()}),
        ))
        assert isinstance(t.to_json(), str)


@pytest.mark.unit
class TestRecorderEvents:
    """Рекордер получает StepEvent из цикла: проверяем его без запуска самого цикла."""

    def test_clock_called_once_in_init_and_once_per_event(self):
        clock = FakeClock(0.0, 1.0, 2.0)
        rec = TrajectoryRecorder(clock=clock)
        assert clock.calls == 1
        rec.on_step(StepEvent(1, call_turn(), Observation("search_orders", "[]")))
        rec.on_step(StepEvent(2, final_turn(), None))
        assert clock.calls == 3

    def test_latency_is_time_since_previous_event(self):
        rec = TrajectoryRecorder(clock=FakeClock(10.0, 11.5, 15.0))
        rec.on_step(StepEvent(1, call_turn(), Observation("search_orders", "[]")))
        rec.on_step(StepEvent(2, final_turn(), None))
        t = rec.finish(AgentResult(StopReason.FINAL_ANSWER, "x", 2, (), (), ()))
        assert [e.latency_s for e in t.entries] == [pytest.approx(1.5), pytest.approx(3.5)]

    def test_backwards_clock_gives_zero_latency(self):
        rec = TrajectoryRecorder(clock=FakeClock(10.0, 9.0, 12.0))
        rec.on_step(StepEvent(1, call_turn(), Observation("search_orders", "[]")))
        rec.on_step(StepEvent(2, final_turn(), None))
        t = rec.finish(AgentResult(StopReason.FINAL_ANSWER, "x", 2, (), (), ()))
        # после «прыжка назад» отсчёт идёт от нового показания (9.0)
        assert [e.latency_s for e in t.entries] == [0.0, pytest.approx(3.0)]

    def test_tool_step(self):
        rec = TrajectoryRecorder(clock=FakeClock(0.0, 2.0), cost_fn=rub)
        rec.on_step(StepEvent(1, call_turn(i=1000, o=500, query="48-1I7"), Observation("search_orders", "[]")))
        step = rec.finish(AgentResult(StopReason.MAX_STEPS, None, 1, (), (), ())).entries[0]
        assert step.kind == KIND_TOOL_CALL and step.step == 1
        assert step.tool_name == "search_orders" and step.arguments == {"query": "48-1I7"}
        assert step.observation == "[]" and step.is_error is False and step.truncated is False
        assert (step.input_tokens, step.output_tokens) == (1000, 500)
        assert step.cost_rub == pytest.approx(3.0)

    def test_tool_error_step(self):
        rec = TrajectoryRecorder(clock=FakeClock(0.0, 1.0))
        rec.on_step(StepEvent(1, call_turn(), Observation("search_orders", "TimeoutError: 30s", is_error=True)))
        step = rec.finish(AgentResult(StopReason.MAX_STEPS, None, 1, (), (), ())).entries[0]
        assert step.is_error is True and step.observation == "TimeoutError: 30s"

    def test_final_step(self):
        rec = TrajectoryRecorder(clock=FakeClock(0.0, 1.0), cost_fn=rub)
        rec.on_step(StepEvent(1, final_turn("Заказ в пути", i=2000, o=100), None))
        step = rec.finish(AgentResult(StopReason.FINAL_ANSWER, "Заказ в пути", 1, (), (), ())).entries[0]
        assert step.kind == KIND_FINAL and step.answer == "Заказ в пути"
        assert step.tool_name == "" and step.observation == ""
        assert step.cost_rub == pytest.approx(2.4)

    def test_model_error_step(self):
        calls = []

        def cost(i, o):
            calls.append((i, o))
            return 1.0

        rec = TrajectoryRecorder(clock=FakeClock(0.0, 1.0), cost_fn=cost)
        rec.on_step(StepEvent(1, None, None, error="ValueError: ответ модели не JSON"))
        step = rec.finish(AgentResult(StopReason.MODEL_ERROR, None, 1, (), (), ())).entries[0]
        assert step.kind == KIND_MODEL_ERROR and step.error == "ValueError: ответ модели не JSON"
        assert step.input_tokens == 0 and step.cost_rub == 0.0
        assert calls == []

    def test_unknown_tool_step(self):
        rec = TrajectoryRecorder(clock=FakeClock(0.0, 1.0))
        rec.on_step(StepEvent(1, call_turn("refund_money", amount=500), None, error="refund_money"))
        step = rec.finish(AgentResult(StopReason.UNKNOWN_TOOL, None, 1, (), (), ())).entries[0]
        assert step.kind == KIND_UNKNOWN_TOOL and step.tool_name == "refund_money"
        assert step.arguments == {"amount": 500} and step.error == "refund_money"
        assert step.observation == ""

    def test_no_cost_fn_means_zero_cost(self):
        rec = TrajectoryRecorder(clock=FakeClock(0.0, 1.0))
        rec.on_step(StepEvent(1, final_turn(i=5000, o=5000), None))
        step = rec.finish(AgentResult(StopReason.FINAL_ANSWER, "x", 1, (), (), ())).entries[0]
        assert step.cost_rub == 0.0 and step.input_tokens == 5000

    def test_observation_and_answer_are_clipped(self):
        rec = TrajectoryRecorder(clock=FakeClock(0.0, 1.0, 2.0), preview_chars=10)
        rec.on_step(StepEvent(1, call_turn(), Observation("search_orders", "x" * 50)))
        rec.on_step(StepEvent(2, final_turn("y" * 30), None))
        a, b = rec.finish(AgentResult(StopReason.FINAL_ANSWER, "y", 2, (), (), ())).entries
        assert a.observation == "x" * 10 and a.truncated is True
        assert b.answer == "y" * 10 and b.truncated is True

    def test_short_texts_not_marked_truncated(self):
        rec = TrajectoryRecorder(clock=FakeClock(0.0, 1.0), preview_chars=10)
        rec.on_step(StepEvent(1, call_turn(), Observation("search_orders", "x" * 10)))
        step = rec.finish(AgentResult(StopReason.MAX_STEPS, None, 1, (), (), ())).entries[0]
        assert step.truncated is False and len(step.observation) == 10

    def test_default_preview_size(self):
        rec = TrajectoryRecorder(clock=FakeClock(0.0, 1.0))
        rec.on_step(StepEvent(1, call_turn(), Observation("search_orders", "z" * (DEFAULT_PREVIEW_CHARS + 1))))
        step = rec.finish(AgentResult(StopReason.MAX_STEPS, None, 1, (), (), ())).entries[0]
        assert len(step.observation) == DEFAULT_PREVIEW_CHARS and step.truncated is True

    def test_arguments_are_copied(self):
        arguments = {"query": "48-1I7"}
        turn = ModelTurn(tool_call=ToolCall("search_orders", arguments))
        rec = TrajectoryRecorder(clock=FakeClock(0.0, 1.0))
        rec.on_step(StepEvent(1, turn, Observation("search_orders", "[]")))
        arguments["query"] = "изменено потом"
        step = rec.finish(AgentResult(StopReason.MAX_STEPS, None, 1, (), (), ())).entries[0]
        assert step.arguments == {"query": "48-1I7"}

    def test_finish_carries_identity_and_reason(self):
        rec = TrajectoryRecorder(run_id="req-42", task="где заказ?", clock=FakeClock(0.0, 1.0))
        rec.on_step(StepEvent(1, None, None, error="boom"))
        t = rec.finish(AgentResult(StopReason.MODEL_ERROR, None, 1, (), (), (), error="RuntimeError: boom"))
        assert (t.run_id, t.task) == ("req-42", "где заказ?")
        assert t.stop_reason == "model_error" and t.error == "RuntimeError: boom"
        assert isinstance(t.entries, tuple)

    def test_finish_twice_is_equal(self):
        rec = TrajectoryRecorder(clock=FakeClock(0.0, 1.0))
        rec.on_step(StepEvent(1, final_turn(), None))
        result = AgentResult(StopReason.FINAL_ANSWER, "x", 1, (), (), ())
        assert rec.finish(result) == rec.finish(result)
        assert len(rec.finish(result).entries) == 1

    def test_negative_preview_rejected(self):
        with pytest.raises(ValueError):
            TrajectoryRecorder(preview_chars=-1)


@pytest.mark.unit
@needs_loop
class TestWithLoop:
    """Сквозные тесты: рекордер, подключённый к настоящему run_agent из урока 1.1."""

    def test_incident_trajectory(self):
        class Repeating:
            def decide(self, messages):
                return call_turn(i=100 + 50 * len(messages), o=10, query="48-1I7")

        result, t = run_recorded(
            Repeating(), {"search_orders": lambda a: []}, "где заказ 48-1I7?",
            run_id="inc-1", clock=FakeClock(*[float(n) * 7 for n in range(6)]), cost_fn=rub, max_steps=5,
        )
        assert result.stop_reason is StopReason.MAX_STEPS
        s = t.summary()
        assert t.stop_reason == "max_steps" and s.success is False
        assert s.steps == 5 and result.steps == 5
        assert s.tool_counts == {"search_orders": 5} and s.tool_errors == 0
        assert s.latency_s == pytest.approx(35.0)
        assert s.input_tokens == result.input_tokens and s.output_tokens == result.output_tokens
        assert t.task == "где заказ 48-1I7?" and t.run_id == "inc-1"

    def test_success_run(self):
        model = ScriptedModel([call_turn(query="48-1I7"), call_turn("get_order", id=7), final_turn("Заказ в пути")])
        tools = {"search_orders": lambda a: "[7]", "get_order": lambda a: "в пути"}
        result, t = run_recorded(model, tools, "где заказ?", clock=FakeClock(0.0, 1.0, 3.0, 3.5), cost_fn=rub)
        kinds = [e.kind for e in t.entries]
        assert kinds == [KIND_TOOL_CALL, KIND_TOOL_CALL, KIND_FINAL]
        assert [e.latency_s for e in t.entries] == [pytest.approx(1.0), pytest.approx(2.0), pytest.approx(0.5)]
        s = t.summary()
        assert s.success is True and s.steps == 3 and s.cost_rub == pytest.approx(3 * rub(100, 10))
        assert result.answer == t.entries[-1].answer == "Заказ в пути"

    def test_tool_exception_is_recorded_as_error_step(self):
        def broken(args):
            raise TimeoutError("30s")

        model = ScriptedModel([call_turn(), final_turn("Сервис недоступен")])
        _, t = run_recorded(model, {"search_orders": broken}, "?", clock=FakeClock(0.0, 1.0, 2.0))
        assert t.entries[0].is_error is True and t.entries[0].observation.startswith("TimeoutError")
        assert t.summary().tool_errors == 1 and t.summary().success is True

    def test_model_error_and_unknown_tool(self):
        _, t = run_recorded(ScriptedModel([RuntimeError("boom")]), {}, "?", clock=FakeClock(0.0, 1.0))
        assert [e.kind for e in t.entries] == [KIND_MODEL_ERROR] and t.stop_reason == "model_error"
        assert "boom" in t.error

        _, t = run_recorded(ScriptedModel([call_turn("refund_money", amount=1)]), {}, "?",
                            clock=FakeClock(0.0, 1.0))
        assert [e.kind for e in t.entries] == [KIND_UNKNOWN_TOOL] and t.stop_reason == "unknown_tool"
        assert t.entries[0].tool_name == "refund_money"

    def test_manual_wiring_equals_run_recorded(self):
        script = [call_turn(query="a"), final_turn()]
        tools = {"search_orders": lambda a: "ok"}
        rec = TrajectoryRecorder(task="?", clock=FakeClock(0.0, 1.0, 2.0), cost_fn=rub)
        result = run_agent(ScriptedModel(script), tools, "?", on_step=rec.on_step)
        manual = rec.finish(result)
        _, auto = run_recorded(ScriptedModel(list(script)), tools, "?", clock=FakeClock(0.0, 1.0, 2.0), cost_fn=rub)
        assert manual == auto

    def test_invalid_max_steps_propagates(self):
        with pytest.raises(ValueError):
            run_recorded(ScriptedModel([]), {}, "?", max_steps=0)

    def test_json_roundtrip_of_real_run(self):
        model = ScriptedModel([call_turn(query="48-1I7"), final_turn("Заказ не найден")])
        _, t = run_recorded(model, {"search_orders": lambda a: []}, "где заказ?", clock=FakeClock(0.0, 1.0, 2.0))
        assert Trajectory.from_json(t.to_json()) == t


@pytest.mark.integration
class TestTrajectoryIntegration:
    """Нужен реальный провайдер через LLMClient: по умолчанию пропускается."""

    def test_real_model_trajectory(self):
        pytest.skip("Требуется реальный LLM-провайдер — запускайте вручную")
