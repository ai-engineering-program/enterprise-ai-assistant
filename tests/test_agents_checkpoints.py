from __future__ import annotations

import json
import operator
from types import SimpleNamespace
from typing import Annotated, Any, Sequence, TypedDict

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphBubbleUp, GraphInterrupt
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from app.agents.checkpoints import (
    KIND_TOOL_APPROVAL,
    REASON_APPROVAL_MISMATCH,
    STATE_MSGPACK_TYPES,
    STATUS_FINISHED,
    STATUS_INTERRUPTED,
    STATUS_NEW,
    STATUS_RUNNING,
    GuardedToolRunner,
    NotWaitingError,
    approval_answer,
    approval_request,
    build_checkpointed_graph,
    checkpoint_serde,
    make_checkpointer,
    rejection_message,
    resume_with_decision,
    run_or_resume,
    thread_config,
    thread_status,
)
from app.agents.graph_guards import LoopLimits, required_recursion_limit
from app.agents.loop import Message, ModelTurn, Observation, ToolCall
from app.agents.support_graph import AgentLoopDeps, SupportConfig, SupportDeps, tools_node
from app.agents.tool_registry import SIDE_EFFECT_IRREVERSIBLE, SIDE_EFFECT_READ
from app.agents.tool_safety import (
    DECISION_ALLOW,
    DECISION_DENY,
    DECISION_DUPLICATE,
    DECISION_IN_PROGRESS,
    DECISION_NEEDS_CONFIRMATION,
    ActionPlan,
    CallContext,
    Decision,
    Principal,
    ToolGuard,
    ToolPolicy,
)
from app.rag.retriever import RetrievedChunk
from app.routing.tool_guard import CallVerdict
from app.routing.tools import ToolSelection
from app.structured.contract import ContractValidationError, GenerationRequest, LLMResponse, ParseError


class SimulatedCrash(BaseException):
    """Обрыв процесса (kill pod, OOM). BaseException: код узлов с `except Exception` его не «проглотит»."""


# --------------------------------------------------------------------------
# Мини-граф без LLM: проверяет механику потоков и возобновления отдельно от support_graph
# --------------------------------------------------------------------------


class MiniState(TypedDict, total=False):
    question: str
    log: Annotated[list[str], operator.add]
    decision: Any


class MiniFlow:
    """Граф a -> b -> c. Счётчики запусков узлов; crash_in — узлы, которые упадут один раз."""

    def __init__(self, *, crash_in: Sequence[str] = (), ask_in_b: bool = False) -> None:
        self.runs = {"a": 0, "b": 0, "c": 0}
        self.crash_in = set(crash_in)
        self.ask_in_b = ask_in_b

    def node(self, name: str):
        def run(state: MiniState) -> dict[str, Any]:
            self.runs[name] += 1
            update: dict[str, Any] = {"log": [name]}
            if name == "b" and self.ask_in_b:
                update["decision"] = interrupt({"question": "ok?"})
            if name in self.crash_in:
                self.crash_in.discard(name)
                raise SimulatedCrash(name)
            return update

        return run

    def build(self, saver: Any):
        builder = StateGraph(MiniState)
        for name in ("a", "b", "c"):
            builder.add_node(name, self.node(name))
        builder.add_edge(START, "a")
        builder.add_edge("a", "b")
        builder.add_edge("b", "c")
        builder.add_edge("c", END)
        return builder.compile(checkpointer=saver)


# --------------------------------------------------------------------------
# Упражнение 1: потоки, serde, статус, возобновление
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestThreadConfig:
    def test_shape(self):
        assert thread_config("t-1") == {"configurable": {"thread_id": "t-1"}}

    def test_recursion_limit_is_added_only_when_given(self):
        assert thread_config("t-1", recursion_limit=25) == {"configurable": {"thread_id": "t-1"}, "recursion_limit": 25}
        assert "recursion_limit" not in thread_config("t-1")

    @pytest.mark.parametrize("bad", ["", "   "])
    def test_empty_thread_id_rejected(self, bad: str):
        with pytest.raises(ValueError):
            thread_config(bad)

    def test_bad_recursion_limit_rejected(self):
        with pytest.raises(ValueError):
            thread_config("t-1", recursion_limit=0)


@pytest.mark.unit
class TestCheckpointSerde:
    def test_state_types_round_trip_as_dataclasses(self):
        serde = checkpoint_serde()
        state = {
            "messages": [Message("assistant", "", tool_call=ToolCall("refund", {"order_id": "42"}))],
            "pending_call": ToolCall("refund", {"order_id": "42"}),
            "chunks": [RetrievedChunk(text="Возврат за 5 дней", source="kb/refunds.md", score=0.9)],
        }
        restored = serde.loads_typed(serde.dumps_typed(state))
        assert restored == state
        assert isinstance(restored["messages"][0], Message)
        assert isinstance(restored["messages"][0].tool_call, ToolCall)
        assert isinstance(restored["chunks"][0], RetrievedChunk)

    def test_without_allowlist_strict_mode_degrades_to_dict(self):
        # Показывает, от чего защищает allowlist: незарегистрированный тип возвращается как обычный dict.
        from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

        strict = JsonPlusSerializer(allowed_msgpack_modules=[])
        restored = strict.loads_typed(strict.dumps_typed(Message("user", "привет")))
        assert not isinstance(restored, Message)

    def test_extra_types_are_allowed_and_duplicates_ignored(self):
        serde = checkpoint_serde([("app.agents.loop", "Observation"), STATE_MSGPACK_TYPES[0]])
        restored = serde.loads_typed(serde.dumps_typed(Observation("order_status", "отправлен")))
        assert isinstance(restored, Observation)

    @pytest.mark.parametrize("bad", [("only_module",), ("", "Name"), ("module", ""), ("a", "b", "c")])
    def test_bad_extra_type_rejected(self, bad: tuple[str, ...]):
        with pytest.raises(ValueError):
            checkpoint_serde([bad])  # type: ignore[list-item]

    def test_make_checkpointer_uses_allowlist_serde(self):
        saver = make_checkpointer()
        assert isinstance(saver, InMemorySaver)
        restored = saver.serde.loads_typed(saver.serde.dumps_typed(ToolCall("refund", {"amount": 1500})))
        assert isinstance(restored, ToolCall)

    def test_make_checkpointer_accepts_custom_serde(self):
        serde = checkpoint_serde()
        assert make_checkpointer(serde).serde is serde


@pytest.mark.unit
class TestBuildCheckpointedGraph:
    def test_checkpointer_is_required(self):
        with pytest.raises(ValueError):
            build_checkpointed_graph(None, checkpointer=None)  # type: ignore[arg-type]


@pytest.mark.unit
class TestThreadStatus:
    def test_new_thread(self):
        graph = MiniFlow().build(InMemorySaver())
        status = thread_status(graph, "t-1")
        assert status.status == STATUS_NEW
        assert status.step == -1
        assert status.next_nodes == () and status.interrupts == ()
        assert not status.finished and not status.waiting_for_human

    def test_finished_thread(self):
        graph = MiniFlow().build(InMemorySaver())
        graph.invoke({"question": "q"}, thread_config("t-1"))
        status = thread_status(graph, "t-1")
        assert status.status == STATUS_FINISHED and status.finished
        assert status.next_nodes == ()
        assert status.values["log"] == ["a", "b", "c"]
        assert status.step >= 0

    def test_crashed_thread_is_running_and_points_to_failed_node(self):
        graph = MiniFlow(crash_in=["c"]).build(InMemorySaver())
        with pytest.raises(SimulatedCrash):
            graph.invoke({"question": "q"}, thread_config("t-1"))
        status = thread_status(graph, "t-1")
        assert status.status == STATUS_RUNNING
        assert status.next_nodes == ("c",)
        assert status.values["log"] == ["a", "b"]

    def test_interrupted_thread_exposes_payload(self):
        graph = MiniFlow(ask_in_b=True).build(InMemorySaver())
        graph.invoke({"question": "q"}, thread_config("t-1"))
        status = thread_status(graph, "t-1")
        assert status.status == STATUS_INTERRUPTED and status.waiting_for_human
        assert status.next_nodes == ("b",)
        assert status.interrupts == ({"question": "ok?"},)

    def test_threads_are_isolated(self):
        graph = MiniFlow().build(InMemorySaver())
        graph.invoke({"question": "q"}, thread_config("t-1"))
        assert thread_status(graph, "t-2").status == STATUS_NEW


@pytest.mark.unit
class TestRunOrResume:
    def test_new_thread_runs_to_the_end(self):
        flow = MiniFlow()
        report = run_or_resume(flow.build(InMemorySaver()), "t-1", {"question": "q"})
        assert report.invoked and not report.resumed and report.finished
        assert report.state["log"] == ["a", "b", "c"]
        assert flow.runs == {"a": 1, "b": 1, "c": 1}

    def test_second_call_on_finished_thread_does_nothing(self):
        flow = MiniFlow()
        graph = flow.build(InMemorySaver())
        run_or_resume(graph, "t-1", {"question": "q"})
        report = run_or_resume(graph, "t-1", {"question": "q"})
        assert not report.invoked and not report.resumed and report.finished
        assert flow.runs == {"a": 1, "b": 1, "c": 1}

    def test_crash_then_resume_does_not_repeat_finished_nodes(self):
        flow = MiniFlow(crash_in=["c"])
        saver = InMemorySaver()
        with pytest.raises(SimulatedCrash):
            run_or_resume(flow.build(saver), "t-1", {"question": "q"})
        # «новый процесс»: граф собран заново, checkpointer тот же
        report = run_or_resume(flow.build(saver), "t-1", {"question": "q"})
        assert report.invoked and report.resumed and report.finished
        assert report.state["log"] == ["a", "b", "c"]
        assert flow.runs == {"a": 1, "b": 1, "c": 2}  # a и b не повторялись, упавший c выполнен заново

    @pytest.mark.parametrize("node, expected", [("a", {"a": 2, "b": 1, "c": 1}), ("b", {"a": 1, "b": 2, "c": 1})])
    def test_failed_node_is_the_only_one_repeated(self, node: str, expected: dict[str, int]):
        flow = MiniFlow(crash_in=[node])
        saver = InMemorySaver()
        graph = flow.build(saver)
        with pytest.raises(SimulatedCrash):
            run_or_resume(graph, "t-1", {"question": "q"})
        report = run_or_resume(graph, "t-1", {"question": "q"})
        assert report.finished and report.resumed
        assert flow.runs == expected

    def test_interrupted_thread_is_not_restarted(self):
        flow = MiniFlow(ask_in_b=True)
        graph = flow.build(InMemorySaver())
        first = run_or_resume(graph, "t-1", {"question": "q"})
        assert first.waiting_for_human and first.invoked
        second = run_or_resume(graph, "t-1", {"question": "q"})
        assert second.waiting_for_human and not second.invoked
        assert flow.runs["b"] == 1 and flow.runs["c"] == 0

    def test_recursion_limit_is_passed_to_the_graph(self):
        flow = MiniFlow()
        graph = flow.build(InMemorySaver())
        with pytest.raises(Exception) as info:
            run_or_resume(graph, "t-1", {"question": "q"}, recursion_limit=2)
        assert "recursion" in type(info.value).__name__.lower() or "recursion" in str(info.value).lower()

    def test_threads_do_not_interfere(self):
        flow = MiniFlow()
        graph = flow.build(InMemorySaver())
        run_or_resume(graph, "t-1", {"question": "один"})
        report = run_or_resume(graph, "t-2", {"question": "два"})
        assert report.invoked and report.state["question"] == "два"
        assert thread_status(graph, "t-1").values["question"] == "один"


@pytest.mark.unit
class TestResumeWithDecision:
    def test_approval_continues_from_the_same_node(self):
        flow = MiniFlow(ask_in_b=True)
        graph = flow.build(InMemorySaver())
        run_or_resume(graph, "t-1", {"question": "q"})
        report = resume_with_decision(graph, "t-1", approved=True, approver="lead")
        assert report.finished and report.invoked and report.resumed
        assert report.state["decision"]["approved"] is True
        assert report.state["decision"]["approver"] == "lead"
        assert flow.runs == {"a": 1, "b": 2, "c": 1}  # узел с interrupt выполнился заново, предыдущие — нет

    def test_rejection_is_passed_to_the_node(self):
        graph = MiniFlow(ask_in_b=True).build(InMemorySaver())
        run_or_resume(graph, "t-1", {"question": "q"})
        report = resume_with_decision(graph, "t-1", approved=False, approver="lead", reason="сумма велика")
        assert report.state["decision"]["approved"] is False
        assert report.state["decision"]["reason"] == "сумма велика"

    def test_not_waiting_thread_raises(self):
        graph = MiniFlow().build(InMemorySaver())
        run_or_resume(graph, "t-1", {"question": "q"})
        with pytest.raises(NotWaitingError):
            resume_with_decision(graph, "t-1", approved=True, approver="lead")
        with pytest.raises(NotWaitingError):
            resume_with_decision(graph, "unknown", approved=True, approver="lead")

    def test_approval_needs_approver(self):
        with pytest.raises(ValueError):
            approval_answer(True, "  ")

    def test_rejection_does_not_need_approver(self):
        answer = approval_answer(False, "", "нет")
        assert answer["approved"] is False and answer["reason"] == "нет"

    def test_answer_shape(self):
        assert approval_answer(True, "lead", "ок", "abc") == {
            "approved": True,
            "approver": "lead",
            "reason": "ок",
            "args_hash": "abc",
        }


# --------------------------------------------------------------------------
# Упражнение 2: GuardedToolRunner (interrupt перед необратимыми инструментами)
# --------------------------------------------------------------------------

PLAN = ActionPlan("Вернуть 1500 руб. по заказу ORD-1", ("Деньги уйдут на карту клиента", "Действие необратимо"), False)
REFUND_CALL = ToolCall("payments__refund", {"order_id": "ORD-1", "amount": 1500})


def make_decision(status: str, **over: Any) -> Decision:
    base: dict[str, Any] = {
        "status": status,
        "call": REFUND_CALL,
        "idempotency_key": "idem_abc",
        "store_key": "acme/idem_abc",
        "args_hash": "hash-1",
    }
    base.update(over)
    return Decision(**base)


class FakeGuard:
    """Скриптованный ToolGuard: check отдаёт решения по очереди (последнее повторяется) и запоминает вызовы."""

    def __init__(self, *decisions: Decision, confirm_error: Exception | None = None) -> None:
        self.decisions = list(decisions)
        self.confirm_error = confirm_error
        self.checks: list[dict[str, Any]] = []
        self.confirms: list[ToolCall] = []
        self.completed: list[tuple[Decision, str]] = []
        self.failed: list[tuple[Decision, bool]] = []

    def check(self, call: ToolCall, ctx: CallContext, *, confirmation: str = "", idempotency_key: str = "") -> Decision:
        self.checks.append({"call": call, "confirmation": confirmation, "key": idempotency_key})
        return self.decisions.pop(0) if len(self.decisions) > 1 else self.decisions[0]

    def confirm(self, ctx: CallContext, call: ToolCall, *, idempotency_key: str = "") -> str:
        if self.confirm_error:
            raise self.confirm_error
        self.confirms.append(call)
        return "token-1"

    def complete(self, decision: Decision, result: str) -> None:
        self.completed.append((decision, result))

    def fail(self, decision: Decision, *, outcome_unknown: bool) -> None:
        self.failed.append((decision, outcome_unknown))


class RecordingRunner:
    def __init__(self, result: Any = "возврат оформлен") -> None:
        self.result = result
        self.calls: list[ToolCall] = []

    def execute(self, call: ToolCall) -> Observation:
        self.calls.append(call)
        if isinstance(self.result, BaseException):
            raise self.result
        if isinstance(self.result, Observation):
            return self.result
        return Observation(call.name, str(self.result))


class Asker:
    def __init__(self, answer: Any) -> None:
        self.answer = answer
        self.payloads: list[Any] = []

    def __call__(self, payload: Any) -> Any:
        self.payloads.append(payload)
        return self.answer


def fake_ctx(thread_id: str) -> CallContext:
    selection = ToolSelection(intent="refund", primary=REFUND_CALL.name, allowed=(REFUND_CALL.name,), reason="marker", prompt_tokens=0)
    return CallContext(Principal("acme", "ilya", frozenset({"support_lead"})), thread_id, selection, "mid-domestic")


def make_runner(guard: FakeGuard, inner: RecordingRunner, asker: Asker | None = None, **over: Any) -> GuardedToolRunner:
    kwargs: dict[str, Any] = {"thread_id_fn": lambda: "t-1", "ask": asker or Asker({"approved": True, "approver": "lead"})}
    kwargs.update(over)
    return GuardedToolRunner(inner, guard, fake_ctx, **kwargs)


@pytest.mark.unit
class TestApprovalRequest:
    def test_payload_has_everything_a_human_needs(self):
        payload = approval_request(make_decision(DECISION_NEEDS_CONFIRMATION, plan=PLAN), "t-1")
        assert payload["kind"] == KIND_TOOL_APPROVAL
        assert payload["thread_id"] == "t-1"
        assert payload["tool"] == "payments__refund"
        assert payload["arguments"] == {"order_id": "ORD-1", "amount": 1500}
        assert payload["summary"] == PLAN.summary
        assert payload["consequences"] == list(PLAN.consequences)
        assert payload["reversible"] is False
        assert payload["idempotency_key"] == "idem_abc" and payload["args_hash"] == "hash-1"

    def test_payload_is_plain_json(self):
        payload = approval_request(make_decision(DECISION_NEEDS_CONFIRMATION, plan=PLAN), "t-1")
        assert json.loads(json.dumps(payload)) == payload

    def test_payload_does_not_alias_call_arguments(self):
        decision = make_decision(DECISION_NEEDS_CONFIRMATION, plan=PLAN)
        approval_request(decision, "t-1")["arguments"]["amount"] = 1
        assert decision.call.arguments["amount"] == 1500


@pytest.mark.unit
class TestGuardedToolRunner:
    def test_allowed_call_is_executed_and_completed(self):
        decision = make_decision(DECISION_ALLOW, call=ToolCall("orders__get_order", {"order_id": "ORD-1"}), idempotency_key="")
        guard, inner = FakeGuard(decision), RecordingRunner("Заказ ORD-1: отправлен")
        obs = make_runner(guard, inner).execute(ToolCall("orders__get_order", {"order_id": "ORD-1"}))
        assert obs == Observation("orders__get_order", "Заказ ORD-1: отправлен")
        assert inner.calls == [decision.call]
        assert guard.completed == [(decision, "Заказ ORD-1: отправлен")] and guard.failed == []

    def test_inner_gets_the_call_from_decision_not_the_original(self):
        patched = ToolCall("orders__get_order", {"order_id": "ORD-1", "tenant_id": "acme"})
        guard, inner = FakeGuard(make_decision(DECISION_ALLOW, call=patched)), RecordingRunner()
        make_runner(guard, inner).execute(ToolCall("orders__get_order", {"order_id": "ORD-1"}))
        assert inner.calls == [patched]

    def test_duplicate_returns_stored_result_without_execution(self):
        guard = FakeGuard(make_decision(DECISION_DUPLICATE, stored_result="возврат оформлен ранее"))
        inner, asker = RecordingRunner(), Asker({"approved": True, "approver": "lead"})
        obs = make_runner(guard, inner, asker).execute(REFUND_CALL)
        assert obs == Observation(REFUND_CALL.name, "возврат оформлен ранее")
        assert inner.calls == [] and asker.payloads == [] and guard.completed == []

    @pytest.mark.parametrize("status", [DECISION_DENY, DECISION_IN_PROGRESS])
    def test_denied_and_in_progress_become_error_observations(self, status: str):
        guard = FakeGuard(make_decision(status, reason="role_denied", message="Нет прав на возврат"))
        inner = RecordingRunner()
        obs = make_runner(guard, inner).execute(REFUND_CALL)
        assert obs.is_error and "Нет прав на возврат" in obs.content
        assert inner.calls == [] and guard.completed == []

    def test_error_message_falls_back_to_reason(self):
        guard = FakeGuard(make_decision(DECISION_DENY, reason="role_denied", message=""))
        obs = make_runner(guard, RecordingRunner()).execute(REFUND_CALL)
        assert obs.is_error and "role_denied" in obs.content

    def test_irreversible_call_asks_human_then_confirms_then_executes(self):
        guard = FakeGuard(
            make_decision(DECISION_NEEDS_CONFIRMATION, plan=PLAN),
            make_decision(DECISION_ALLOW),
        )
        inner, asker = RecordingRunner(), Asker({"approved": True, "approver": "lead"})
        obs = make_runner(guard, inner, asker).execute(REFUND_CALL)

        assert len(asker.payloads) == 1 and asker.payloads[0]["kind"] == KIND_TOOL_APPROVAL
        assert asker.payloads[0]["summary"] == PLAN.summary
        assert guard.confirms == [REFUND_CALL]
        assert [c["confirmation"] for c in guard.checks] == ["", "token-1"]
        assert inner.calls == [REFUND_CALL]
        assert obs == Observation(REFUND_CALL.name, "возврат оформлен")
        assert len(guard.completed) == 1 and guard.failed == []

    def test_no_side_effect_before_the_answer(self):
        # interrupt() не возвращается, пока человек не ответил: до этого ни confirm, ни исполнения быть не должно
        class Pause(BaseException):
            pass

        def pause(payload: Any) -> Any:
            raise Pause()

        guard = FakeGuard(make_decision(DECISION_NEEDS_CONFIRMATION, plan=PLAN))
        inner = RecordingRunner()
        with pytest.raises(Pause):
            make_runner(guard, inner, ask=pause).execute(REFUND_CALL)
        assert inner.calls == [] and guard.confirms == [] and len(guard.checks) == 1

    @pytest.mark.parametrize("answer", [{"approved": False, "approver": "lead", "reason": "сумма велика"}, {}, None, "yes", {"approved": "true"}])
    def test_anything_but_explicit_approval_is_a_refusal(self, answer: Any):
        guard = FakeGuard(make_decision(DECISION_NEEDS_CONFIRMATION, plan=PLAN))
        inner = RecordingRunner()
        obs = make_runner(guard, inner, Asker(answer)).execute(REFUND_CALL)
        assert obs.is_error and "отклонено" in obs.content
        assert inner.calls == [] and guard.confirms == [] and guard.completed == []

    def test_rejection_reason_reaches_the_model(self):
        guard = FakeGuard(make_decision(DECISION_NEEDS_CONFIRMATION, plan=PLAN))
        asker = Asker({"approved": False, "approver": "lead", "reason": "сумма велика"})
        obs = make_runner(guard, RecordingRunner(), asker).execute(REFUND_CALL)
        assert obs.content == rejection_message("сумма велика")

    def test_approval_of_another_action_is_refused(self):
        guard = FakeGuard(make_decision(DECISION_NEEDS_CONFIRMATION, plan=PLAN))
        inner = RecordingRunner()
        asker = Asker({"approved": True, "approver": "lead", "args_hash": "hash-OTHER"})
        obs = make_runner(guard, inner, asker).execute(REFUND_CALL)
        assert obs.is_error and rejection_message(REASON_APPROVAL_MISMATCH) == obs.content
        assert inner.calls == [] and guard.confirms == []

    def test_matching_args_hash_is_accepted(self):
        guard = FakeGuard(make_decision(DECISION_NEEDS_CONFIRMATION, plan=PLAN), make_decision(DECISION_ALLOW))
        inner = RecordingRunner()
        asker = Asker({"approved": True, "approver": "lead", "args_hash": "hash-1"})
        assert not make_runner(guard, inner, asker).execute(REFUND_CALL).is_error
        assert len(inner.calls) == 1

    def test_guard_denying_after_confirmation_is_an_error(self):
        guard = FakeGuard(
            make_decision(DECISION_NEEDS_CONFIRMATION, plan=PLAN),
            make_decision(DECISION_DENY, reason="confirmation_expired", message="Подтверждение истекло"),
        )
        inner = RecordingRunner()
        obs = make_runner(guard, inner).execute(REFUND_CALL)
        assert obs.is_error and "Подтверждение истекло" in obs.content and inner.calls == []

    def test_second_needs_confirmation_is_not_looped(self):
        guard = FakeGuard(make_decision(DECISION_NEEDS_CONFIRMATION, plan=PLAN, message="нужно подтверждение"))
        asker = Asker({"approved": True, "approver": "lead"})
        inner = RecordingRunner()
        obs = make_runner(guard, inner, asker).execute(REFUND_CALL)
        assert obs.is_error and inner.calls == [] and len(asker.payloads) == 1

    def test_idempotency_key_is_passed_to_the_tool_when_requested(self):
        guard = FakeGuard(make_decision(DECISION_NEEDS_CONFIRMATION, plan=PLAN), make_decision(DECISION_ALLOW))
        inner = RecordingRunner()
        make_runner(guard, inner, key_argument="idempotency_key").execute(REFUND_CALL)
        assert inner.calls == [ToolCall(REFUND_CALL.name, {**REFUND_CALL.arguments, "idempotency_key": "idem_abc"})]
        assert "idempotency_key" not in REFUND_CALL.arguments  # исходный вызов не изменён

    def test_key_is_not_added_to_reads(self):
        read = make_decision(DECISION_ALLOW, idempotency_key="")
        inner = RecordingRunner()
        make_runner(FakeGuard(read), inner, key_argument="idempotency_key").execute(REFUND_CALL)
        assert inner.calls == [REFUND_CALL]

    def test_exception_in_tool_is_an_error_observation_with_unknown_outcome(self):
        decision = make_decision(DECISION_ALLOW)
        guard, inner = FakeGuard(decision), RecordingRunner(TimeoutError("платёжный шлюз не ответил"))
        obs = make_runner(guard, inner).execute(REFUND_CALL)
        assert obs.is_error and obs.content == "TimeoutError: платёжный шлюз не ответил"
        assert guard.failed == [(decision, True)] and guard.completed == []

    def test_error_observation_marks_outcome_unknown(self):
        decision = make_decision(DECISION_ALLOW)
        guard = FakeGuard(decision)
        inner = RecordingRunner(Observation(REFUND_CALL.name, "timeout", is_error=True))
        obs = make_runner(guard, inner).execute(REFUND_CALL)
        assert obs.is_error and guard.failed == [(decision, True)] and guard.completed == []

    def test_process_crash_is_not_swallowed_and_leaves_the_key_pending(self):
        guard = FakeGuard(make_decision(DECISION_ALLOW))
        inner = RecordingRunner(SimulatedCrash("kill -9"))
        with pytest.raises(SimulatedCrash):
            make_runner(guard, inner).execute(REFUND_CALL)
        assert guard.failed == [] and guard.completed == []

    def test_missing_thread_id_is_an_error(self):
        guard = FakeGuard(make_decision(DECISION_ALLOW))
        with pytest.raises(ValueError):
            make_runner(guard, RecordingRunner(), thread_id_fn=lambda: "").execute(REFUND_CALL)
        assert guard.checks == []

    def test_context_is_built_for_the_current_thread(self):
        seen: list[str] = []

        def ctx_for(thread_id: str) -> CallContext:
            seen.append(thread_id)
            return fake_ctx(thread_id)

        guard = FakeGuard(make_decision(DECISION_ALLOW))
        GuardedToolRunner(RecordingRunner(), guard, ctx_for, thread_id_fn=lambda: "thread-77").execute(REFUND_CALL)
        assert seen == ["thread-77"]


# --------------------------------------------------------------------------
# Сквозные сценарии на support_graph
# Требуют выполненных заданий уроков 3.1 и 3.2 (support_graph.py, graph_guards.py) и 2.3 (tool_safety.py).
# --------------------------------------------------------------------------

GOOD_ANSWER = json.dumps({"answer": "Заказ ORD-1 отправлен, возврат оформлен.", "sources": ["kb/refunds.md"]})
ORDER_CALL = ToolCall("orders__get_order", {"order_id": "ORD-1"})
REFUND = ToolCall("payments__refund", {"order_id": "ORD-1", "amount": 1500})
EFFECTS = {"orders__get_order": SIDE_EFFECT_READ, "payments__refund": SIDE_EFFECT_IRREVERSIBLE}
POLICIES = (ToolPolicy("payments__refund", allowed_roles=frozenset({"support_lead"})),)
START_TIME = 1_000_000.0


class FakeClock:
    def __init__(self) -> None:
        self.now = START_TIME

    def __call__(self) -> float:
        return self.now


def allow_listed(call: ToolCall, selection: ToolSelection, **kwargs: Any) -> CallVerdict:
    return CallVerdict(call.name in selection.allowed, "ok" if call.name in selection.allowed else "not_allowed")


class FakeClassifier:
    def predict(self, text: str) -> Any:
        return SimpleNamespace(intent="refund", complexity="simple")


class CountingRetriever:
    def __init__(self) -> None:
        self.calls = 0

    def retrieve(self, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        self.calls += 1
        return [RetrievedChunk(text="Возврат за 5 дней", source="kb/refunds.md", score=0.9)]


class CountingLLM:
    def __init__(self) -> None:
        self.requests: list[GenerationRequest] = []

    def complete(self, request: GenerationRequest) -> LLMResponse:
        self.requests.append(request)
        return LLMResponse(text=GOOD_ANSWER, input_tokens=100, output_tokens=20, model="fake")


class MiniContract:
    contract_id = "support_answer@1"

    def parse(self, raw_text: str) -> Any:
        try:
            return json.loads(raw_text.strip())
        except ValueError as exc:
            raise ParseError(f"not json: {exc}") from exc

    def validate(self, data: Any) -> Any:
        if not isinstance(data, dict) or not str(data.get("answer", "")).strip():
            raise ContractValidationError("invalid answer", ["answer: required"])
        return data


class CrashingModel:
    """AgentModel со скриптом ходов. crash_on_call — номер вызова (с 1), на котором процесс «умирает» один раз.
    Упавший вызов не двигает скрипт: после возобновления модель получает тот же ход."""

    def __init__(self, turns: Sequence[ModelTurn], *, crash_on_call: int = 0) -> None:
        self.turns = list(turns)
        self.crash_on_call = crash_on_call
        self.calls = 0
        self._next = 0

    def decide(self, messages: Sequence[Message]) -> ModelTurn:
        self.calls += 1
        if self.calls == self.crash_on_call:
            raise SimulatedCrash("pod killed")
        turn = self.turns[min(self._next, len(self.turns) - 1)]
        self._next += 1
        return turn


def tool_turn(call: ToolCall) -> ModelTurn:
    return ModelTurn(tool_call=call, input_tokens=30, output_tokens=10)


def final_turn() -> ModelTurn:
    return ModelTurn(final_answer=GOOD_ANSWER, input_tokens=40, output_tokens=15)


class Backend:
    """Внешний мир: чтение заказа и платёжный шлюз. Шлюз дедуплицирует возвраты по ключу идемпотентности."""

    def __init__(self) -> None:
        self.reads: list[ToolCall] = []
        self.refund_requests: list[ToolCall] = []
        self.refunds: dict[str, str] = {}   # ключ -> результат: сколько денег реально ушло
        self.crash_after_refund = False

    def execute(self, call: ToolCall) -> Observation:
        if call.name != "payments__refund":
            self.reads.append(call)
            return Observation(call.name, "Заказ ORD-1: отправлен")
        self.refund_requests.append(call)
        key = str(call.arguments.get("idempotency_key", ""))
        self.refunds.setdefault(key, f"возврат {call.arguments['amount']} руб. оформлен")
        if self.crash_after_refund:
            self.crash_after_refund = False
            raise SimulatedCrash("pod killed after the payment")
        return Observation(call.name, self.refunds[key])


class CrashAfterNode:
    """Обёртка над runner: исполняет вызов целиком (включая guard.complete) и «умирает» до записи checkpoint-а."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.armed = False

    def execute(self, call: ToolCall) -> Observation:
        observation = self.inner.execute(call)
        if self.armed and call.name == REFUND.name:
            self.armed = False
            raise SimulatedCrash("pod killed before the checkpoint")
        return observation


class World:
    """Всё, что переживает перезапуск: checkpointer, guard с хранилищем ключей, внешний мир, часы."""

    def __init__(self, turns: Sequence[ModelTurn], *, crash_on_call: int = 0) -> None:
        self.clock = FakeClock()
        self.saver = make_checkpointer()
        self.retriever = CountingRetriever()
        self.llm = CountingLLM()
        self.model = CrashingModel(turns, crash_on_call=crash_on_call)
        self.backend = Backend()
        self.guard = ToolGuard(
            effects=EFFECTS, policies=POLICIES, secret=b"unit-test-secret", clock=self.clock, authorize=allow_listed
        )
        self.crash_node = CrashAfterNode(None)
        self.limits = LoopLimits()

    def ctx_for(self, thread_id: str) -> CallContext:
        names = tuple(EFFECTS)
        selection = ToolSelection(intent="refund", primary=names[0], allowed=names, reason="marker", prompt_tokens=0)
        return CallContext(Principal("acme", "ilya", frozenset({"support_lead"})), thread_id, selection, "mid-domestic")

    def graph(self):
        """«Новый процесс»: граф собирается заново, но checkpointer, guard и внешний мир те же."""
        runner = GuardedToolRunner(self.backend, self.guard, self.ctx_for, key_argument="idempotency_key")
        self.crash_node.inner = runner
        deps = SupportDeps(FakeClassifier(), {"kb": self.retriever}, self.llm, MiniContract(), SupportConfig())
        agent = AgentLoopDeps(model=self.model, tools=self.crash_node)
        return build_checkpointed_graph(deps, checkpointer=self.saver, agent=agent, limits=self.limits)

    @property
    def recursion_limit(self) -> int:
        return required_recursion_limit(self.limits, with_agent=True)

    def run(self, thread_id: str = "t-1"):
        return run_or_resume(
            self.graph(), thread_id, {"question": "Верните деньги за заказ ORD-1"}, recursion_limit=self.recursion_limit
        )

    def decide(self, *, approved: bool, thread_id: str = "t-1", reason: str = ""):
        return resume_with_decision(
            self.graph(), thread_id, approved=approved, approver="lead", reason=reason, recursion_limit=self.recursion_limit
        )


@pytest.mark.unit
class TestToolsNodeLetsInterruptThrough:
    """interrupt() — это исключение. Если tools_node перехватит его как ошибку инструмента, пауза превратится в сбой."""

    def test_graph_interrupt_is_not_swallowed(self):
        class Pausing:
            def execute(self, call: ToolCall) -> Observation:
                raise GraphInterrupt()

        with pytest.raises(GraphBubbleUp):
            tools_node({"pending_call": ORDER_CALL}, Pausing())

    def test_ordinary_tool_errors_still_become_observations(self):
        class Broken:
            def execute(self, call: ToolCall) -> Observation:
                raise TimeoutError("нет ответа")

        update = tools_node({"pending_call": ORDER_CALL}, Broken())
        assert update["errors"] and "TimeoutError" in update["errors"][0]


@pytest.mark.unit
class TestCrashAndResumeOnSupportGraph:
    def test_crash_on_model_step_does_not_repeat_retrieval_and_tools(self):
        world = World([tool_turn(ORDER_CALL), final_turn()], crash_on_call=2)
        with pytest.raises(SimulatedCrash):
            world.run()
        assert world.retriever.calls == 1 and len(world.backend.reads) == 1 and world.model.calls == 2

        report = world.run()  # новый процесс продолжает с последнего checkpoint
        assert report.resumed and report.finished
        assert world.retriever.calls == 1                 # поиск не повторён
        assert len(world.backend.reads) == 1              # инструмент не повторён
        assert world.model.calls == 3                     # повторён только упавший вызов модели
        assert report.state["outcome"] == "answered"
        assert report.state["trace"].count("retrieve_kb") == 1
        assert report.state["tool_calls"] == 1 and report.state["agent_steps"] == 2

    def test_crash_on_first_model_call_keeps_retrieval(self):
        world = World([final_turn()], crash_on_call=1)
        with pytest.raises(SimulatedCrash):
            world.run()
        report = world.run()
        assert report.finished and report.resumed
        assert world.retriever.calls == 1 and world.model.calls == 2
        assert report.state["outcome"] == "answered"

    def test_state_types_survive_the_checkpoint(self):
        world = World([tool_turn(ORDER_CALL), final_turn()], crash_on_call=2)
        with pytest.raises(SimulatedCrash):
            world.run()
        report = world.run()
        assert all(isinstance(m, Message) for m in report.state["messages"])
        assert all(isinstance(c, RetrievedChunk) for c in report.state["chunks"])

    def test_finished_thread_is_not_executed_again(self):
        world = World([tool_turn(ORDER_CALL), final_turn()])
        world.run()
        calls = (world.retriever.calls, world.model.calls, len(world.backend.reads))
        report = world.run()
        assert not report.invoked and report.finished
        assert (world.retriever.calls, world.model.calls, len(world.backend.reads)) == calls

    def test_different_threads_do_not_share_progress(self):
        world = World([final_turn()])
        world.run("t-1")
        world.run("t-2")
        assert world.retriever.calls == 2


@pytest.mark.unit
class TestInterruptBeforeIrreversibleTool:
    def test_graph_stops_before_the_refund_and_waits(self):
        world = World([tool_turn(ORDER_CALL), tool_turn(REFUND), final_turn()])
        report = world.run()
        assert report.waiting_for_human and not report.finished
        assert world.backend.refund_requests == []        # деньги не ушли
        assert len(world.backend.reads) == 1              # чтение выполнилось без подтверждения
        request = report.status.interrupts[0]
        assert request["kind"] == KIND_TOOL_APPROVAL
        assert request["tool"] == "payments__refund" and request["arguments"] == REFUND.arguments
        assert request["thread_id"] == "t-1" and request["consequences"]

    def test_wait_survives_a_restart_without_any_new_calls(self):
        world = World([tool_turn(ORDER_CALL), tool_turn(REFUND), final_turn()])
        world.run()
        model_calls = world.model.calls
        report = world.run()                              # новый процесс, поток всё ещё ждёт
        assert report.waiting_for_human and not report.invoked
        assert world.model.calls == model_calls and world.backend.refund_requests == []

    def test_approval_executes_the_refund_exactly_once(self):
        world = World([tool_turn(ORDER_CALL), tool_turn(REFUND), final_turn()])
        world.run()
        report = world.decide(approved=True)
        assert report.finished and report.state["outcome"] == "answered"
        assert len(world.backend.refund_requests) == 1 and len(world.backend.refunds) == 1
        assert world.retriever.calls == 1 and len(world.backend.reads) == 1
        assert world.model.calls == 3                      # агент не вызывался повторно из-за паузы
        assert any("возврат 1500 руб. оформлен" in o for o in report.state["observations"])

    def test_rejection_keeps_the_money_and_tells_the_model(self):
        world = World([tool_turn(ORDER_CALL), tool_turn(REFUND), final_turn()])
        world.run()
        report = world.decide(approved=False, reason="сумма выше лимита")
        assert report.finished
        assert world.backend.refund_requests == []
        tool_messages = [m.content for m in report.state["messages"] if m.role == "tool"]
        assert any("отклонено" in text and "сумма выше лимита" in text for text in tool_messages)
        assert any("отклонено" in e for e in report.state["errors"])

    def test_approval_after_restart_of_the_process(self):
        world = World([tool_turn(REFUND), final_turn()])
        world.run()
        # решение приходит в другом процессе: граф собран заново, состояние берётся из checkpointer
        report = world.decide(approved=True)
        assert report.finished and len(world.backend.refunds) == 1

    def test_thread_without_pause_cannot_be_resumed_with_a_decision(self):
        world = World([final_turn()])
        world.run()
        with pytest.raises(NotWaitingError):
            world.decide(approved=True)


@pytest.mark.unit
class TestExactlyOnceSideEffects:
    def test_crash_after_the_effect_but_before_the_checkpoint_does_not_pay_twice(self):
        world = World([tool_turn(REFUND), final_turn()])
        world.crash_node.armed = True
        world.run()                                        # пауза перед возвратом
        with pytest.raises(SimulatedCrash):
            world.decide(approved=True)                    # возврат выполнен, checkpoint узла не записан
        assert len(world.backend.refund_requests) == 1

        report = world.decide(approved=True)               # то же решение после перезапуска
        assert report.finished
        assert len(world.backend.refund_requests) == 1     # шлюз второй раз не вызывали
        assert len(world.backend.refunds) == 1
        assert any("возврат 1500 руб. оформлен" in o for o in report.state["observations"])

    def test_crash_inside_the_call_retries_with_the_same_key(self):
        world = World([tool_turn(REFUND), final_turn()])
        world.backend.crash_after_refund = True
        world.run()
        with pytest.raises(SimulatedCrash):
            world.decide(approved=True)                    # деньги списаны, исход неизвестен, ключ в статусе pending
        assert len(world.backend.refund_requests) == 1

        world.clock.now += 400                             # аренда ключа истекла: исход считается неизвестным
        status = world.run()
        assert status.waiting_for_human                    # повтор после неопределённости снова просит подтверждение
        report = world.decide(approved=True)
        assert report.finished
        assert len(world.backend.refund_requests) == 2     # запрос повторён ...
        assert len(world.backend.refunds) == 1             # ... но деньги ушли один раз: тот же ключ
        keys = {c.arguments["idempotency_key"] for c in world.backend.refund_requests}
        assert len(keys) == 1
