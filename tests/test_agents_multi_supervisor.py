from __future__ import annotations

import itertools
from typing import Any, Callable

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from app.agents.multi.messages import (
    BASIS_ESTIMATE,
    BASIS_SOURCED,
    STATUS_FAILED,
    STATUS_OK,
    Finding,
    ResultMessage,
    Source,
    TaskMessage,
)
from app.agents.multi.supervisor import (
    ACTION_DISPATCH,
    ACTION_ESCALATE,
    ACTION_FINISH,
    KIND_DENIED,
    KIND_DISPATCH,
    KIND_HANDOFF,
    NODE_SUPERVISOR,
    OUTCOME_DONE,
    OUTCOME_ESCALATED,
    REASON_DEPTH_LIMIT,
    REASON_HANDOFF_LIMIT,
    REASON_PING_PONG,
    REASON_PLANNER_ERROR,
    REASON_REPEAT_WITHOUT_BASIS,
    REASON_SELF_HANDOFF,
    REASON_UNKNOWN_TARGET,
    REASON_UNKNOWN_WORKER,
    VERDICT_ALLOW,
    VERDICT_ESCALATE,
    VERDICT_RETURN,
    Decision,
    HandoffRecord,
    HandoffRequest,
    PlannerView,
    SupervisorConfig,
    SupervisorDeps,
    build_supervisor_graph,
    chain_since_dispatch,
    decide_handoff,
    parse_handoff,
    run_supervisor,
)

# --------------------------------------------------------------------------
# Fake-агенты и fake-planner: без сети и без моделей
# --------------------------------------------------------------------------


def result(
    task: TaskMessage,
    name: str,
    *,
    summary: str = "готово",
    refs: tuple[str, ...] = (),
    handoff: str = "",
    status: str = STATUS_OK,
) -> ResultMessage:
    sources = [Source(id=f"s{i}", kind="database", ref=ref) for i, ref in enumerate(refs)]
    if sources:
        finding = Finding(claim=summary, basis=BASIS_SOURCED, confidence=0.8, source_ids=[s.id for s in sources])
    else:
        finding = Finding(claim=summary, basis=BASIS_ESTIMATE, confidence=0.5)
    questions = [handoff] if handoff else []
    return ResultMessage(
        task_id=task.task_id,
        sender=name,
        status=status,
        summary=summary,
        findings=[finding],
        sources=sources,
        confidence=finding.confidence,
        open_questions=questions,
    )


class FakeAgent:
    """Работник со скриптом: на n-й вызов возвращает n-й сценарий (последний повторяется)."""

    def __init__(self, name: str, *script: dict[str, Any]):
        self.name = name
        self.script = list(script) or [{}]
        self.tasks: list[TaskMessage] = []

    def __call__(self, task: TaskMessage) -> ResultMessage:
        self.tasks.append(task)
        step = self.script[min(len(self.tasks) - 1, len(self.script) - 1)]
        return result(task, self.name, **step)

    @property
    def calls(self) -> int:
        return len(self.tasks)


class ScriptedPlanner:
    def __init__(self, *decisions: Decision):
        self.decisions = list(decisions)
        self.views: list[PlannerView] = []

    def __call__(self, view: PlannerView) -> Decision:
        self.views.append(view)
        index = min(len(self.views) - 1, len(self.decisions) - 1)
        return self.decisions[index]


def dispatch(worker: str, objective: str = "разобрать обращение") -> Decision:
    return Decision(ACTION_DISPATCH, worker=worker, objective=objective, reason="назначение")


def finish(answer: str = "готово") -> Decision:
    return Decision(ACTION_FINISH, answer=answer)


def build(planner: Callable[[PlannerView], Decision], workers: dict[str, Any], **config: Any):
    deps = SupervisorDeps(planner=planner, workers=workers, config=SupervisorConfig(**config))
    return build_supervisor_graph(deps)


def run(planner, workers, *, max_handoffs: int = 6, **config: Any) -> dict[str, Any]:
    graph = build(planner, workers, max_handoffs=max_handoffs, **config)
    return run_supervisor(graph, "Списали за подписку дважды", max_handoffs=max_handoffs)


def req(source: str, target: str, *evidence: str, reason: str = "") -> HandoffRequest:
    return HandoffRequest(source=source, target=target, reason=reason, evidence=tuple(evidence))


def rec(source: str, target: str, kind: str = KIND_HANDOFF) -> HandoffRecord:
    return HandoffRecord(source=source, target=target, kind=kind)


KNOWN = ("first_line", "billing", "crm")
DISPATCH_FIRST = rec("supervisor", "first_line", KIND_DISPATCH)


def decide(request, chain, *, seen=frozenset(), used=1, **config):
    return decide_handoff(
        request,
        chain,
        known_agents=KNOWN,
        seen_refs=frozenset(seen),
        handoffs_used=used,
        config=SupervisorConfig(**config),
    )


# --------------------------------------------------------------------------
# parse_handoff
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestParseHandoff:
    def make(self, **kw) -> ResultMessage:
        task = TaskMessage(task_id="t", sender="supervisor", recipient="billing", objective="x")
        return result(task, "billing", **kw)

    def test_no_request(self):
        assert parse_handoff(self.make()) is None

    def test_target_and_reason(self):
        parsed = parse_handoff(self.make(handoff="handoff:crm: нужен статус подписки"))
        assert parsed == HandoffRequest(source="billing", target="crm", reason="нужен статус подписки", evidence=())

    def test_target_without_reason(self):
        parsed = parse_handoff(self.make(handoff="handoff:crm"))
        assert parsed is not None and parsed.target == "crm" and parsed.reason == ""

    def test_evidence_is_unique_source_refs_in_order(self):
        parsed = parse_handoff(self.make(handoff="handoff:crm: x", refs=("crm:77", "kb:1", "crm:77")))
        assert parsed is not None
        assert parsed.evidence == ("crm:77", "kb:1")

    def test_failed_result_is_never_a_handoff(self):
        failed = ResultMessage(
            task_id="t", sender="billing", status=STATUS_FAILED, error="boom", open_questions=["handoff:crm: x"]
        )
        assert parse_handoff(failed) is None

    def test_blank_target_is_skipped_and_next_valid_line_wins(self):
        parsed = parse_handoff(
            self.make(handoff="handoff:  : ничего")
        )
        assert parsed is None
        task = TaskMessage(task_id="t", sender="supervisor", recipient="billing", objective="x")
        raw = result(task, "billing").model_copy(
            update={"open_questions": ["что с картой?", "handoff:  : пусто", "  handoff:crm: статус  "]}
        )
        parsed = parse_handoff(raw)
        assert parsed is not None and parsed.target == "crm" and parsed.reason == "статус"

    def test_other_open_questions_are_not_handoffs(self):
        task = TaskMessage(task_id="t", sender="supervisor", recipient="billing", objective="x")
        raw = result(task, "billing").model_copy(update={"open_questions": ["Handoff to crm?", "нужна ли выписка"]})
        assert parse_handoff(raw) is None


# --------------------------------------------------------------------------
# decide_handoff
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestDecideHandoff:
    def test_fresh_target_is_allowed(self):
        verdict = decide(req("first_line", "billing"), [DISPATCH_FIRST])
        assert verdict.action == VERDICT_ALLOW and verdict.allowed and verdict.reason == ""

    def test_unknown_target_returns_to_supervisor(self):
        verdict = decide(req("first_line", "legal"), [DISPATCH_FIRST])
        assert (verdict.action, verdict.reason) == (VERDICT_RETURN, REASON_UNKNOWN_TARGET)

    def test_self_handoff_is_denied(self):
        verdict = decide(req("first_line", "first_line"), [DISPATCH_FIRST])
        assert (verdict.action, verdict.reason) == (VERDICT_RETURN, REASON_SELF_HANDOFF)

    def test_limit_escalates_to_human(self):
        verdict = decide(req("first_line", "billing"), [DISPATCH_FIRST], used=6, max_handoffs=6)
        assert (verdict.action, verdict.reason) == (VERDICT_ESCALATE, REASON_HANDOFF_LIMIT)

    def test_last_allowed_handoff_is_still_allowed(self):
        verdict = decide(req("first_line", "billing"), [DISPATCH_FIRST], used=5, max_handoffs=6)
        assert verdict.allowed

    def test_limit_beats_other_rules(self):
        chain = [DISPATCH_FIRST, rec("first_line", "billing")]
        verdict = decide(req("billing", "first_line"), chain, used=6, max_handoffs=6)
        assert verdict.reason == REASON_HANDOFF_LIMIT

    def test_bounce_back_without_new_basis_is_ping_pong(self):
        chain = [DISPATCH_FIRST, rec("first_line", "billing")]
        verdict = decide(req("billing", "first_line"), chain)
        assert (verdict.action, verdict.reason) == (VERDICT_RETURN, REASON_PING_PONG)

    def test_bounce_back_with_empty_evidence_and_seen_refs_is_ping_pong(self):
        chain = [DISPATCH_FIRST, rec("first_line", "billing")]
        verdict = decide(req("billing", "first_line", "crm:77"), chain, seen={"crm:77"})
        assert verdict.reason == REASON_PING_PONG

    def test_bounce_back_with_new_basis_is_allowed(self):
        chain = [DISPATCH_FIRST, rec("first_line", "billing")]
        verdict = decide(req("billing", "first_line", "crm:77", "kb:9"), chain, seen={"crm:77"})
        assert verdict.allowed

    def test_longer_cycle_is_repeat_without_basis(self):
        chain = [DISPATCH_FIRST, rec("first_line", "billing"), rec("billing", "crm")]
        verdict = decide(req("crm", "first_line"), chain, max_depth=5)
        assert (verdict.action, verdict.reason) == (VERDICT_RETURN, REASON_REPEAT_WITHOUT_BASIS)

    def test_longer_cycle_with_new_basis_is_allowed(self):
        chain = [DISPATCH_FIRST, rec("first_line", "billing"), rec("billing", "crm")]
        assert decide(req("crm", "first_line", "kb:new"), chain, max_depth=5).allowed

    def test_new_basis_does_not_excuse_unvisited_check(self):
        # новый агент в цепочке пускается и без основания: основание нужно только для возврата
        chain = [DISPATCH_FIRST, rec("first_line", "billing")]
        assert decide(req("billing", "crm"), chain).allowed

    def test_depth_limit(self):
        chain = [DISPATCH_FIRST, rec("first_line", "billing"), rec("billing", "crm")]
        verdict = decide(req("crm", "first_line", "kb:new"), chain, max_depth=3)
        assert (verdict.action, verdict.reason) == (VERDICT_RETURN, REASON_DEPTH_LIMIT)

    def test_depth_exactly_at_limit_is_allowed(self):
        chain = [DISPATCH_FIRST, rec("first_line", "billing")]
        assert decide(req("billing", "crm"), chain, max_depth=3).allowed

    def test_inputs_are_not_mutated(self):
        chain = [DISPATCH_FIRST, rec("first_line", "billing")]
        seen = frozenset({"a"})
        decide(req("billing", "first_line"), chain, seen=seen)
        assert chain == [DISPATCH_FIRST, rec("first_line", "billing")] and seen == frozenset({"a"})


@pytest.mark.unit
class TestChainAndConfig:
    def test_chain_starts_at_last_dispatch_and_skips_denied(self):
        history = [
            rec("supervisor", "crm", KIND_DISPATCH).to_dict(),
            rec("crm", "billing").to_dict(),
            rec("supervisor", "first_line", KIND_DISPATCH).to_dict(),
            rec("first_line", "billing", KIND_DENIED).to_dict(),
            rec("first_line", "crm").to_dict(),
        ]
        chain = chain_since_dispatch(history)
        assert [(r.source, r.target) for r in chain] == [("supervisor", "first_line"), ("first_line", "crm")]

    def test_config_validation(self):
        with pytest.raises(ValueError):
            SupervisorConfig(max_handoffs=0)
        with pytest.raises(ValueError):
            SupervisorConfig(max_depth=0)

    def test_graph_rejects_reserved_and_empty_workers(self):
        planner = ScriptedPlanner(finish())
        for workers in ({"supervisor": FakeAgent("supervisor")}, {"escalate": FakeAgent("escalate")}, {}):
            with pytest.raises(ValueError):
                build(planner, workers)


# --------------------------------------------------------------------------
# Граф supervisor
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestSupervisorGraph:
    def test_dispatch_then_finish(self):
        billing = FakeAgent("billing", {"summary": "дубль списания подтверждён", "refs": ("billing:tx-42",)})
        planner = ScriptedPlanner(dispatch("billing"), finish("Вернём 499 ₽"))
        state = run(planner, {"billing": billing})

        assert state["outcome"] == OUTCOME_DONE
        assert state["answer"] == "Вернём 499 ₽"
        assert state["handoffs"] == 1
        assert billing.calls == 1
        assert [r["sender"] for r in state["results"]] == ["billing"]
        assert [(h["kind"], h["target"]) for h in state["history"]] == [(KIND_DISPATCH, "billing")]

    def test_worker_receives_task_from_supervisor(self):
        billing = FakeAgent("billing")
        planner = ScriptedPlanner(dispatch("billing", "проверить списание"), finish())
        run(planner, {"billing": billing}, constraints=("не оформлять возврат",))
        task = billing.tasks[0]
        assert (task.sender, task.recipient) == ("supervisor", "billing")
        assert task.objective == "проверить списание"
        assert task.handoff_depth == 1
        assert task.constraints == ["не оформлять возврат"]
        assert task.parent_task_id == "t1"
        assert any(item.key == "task" and "подписк" in item.text for item in task.context)

    def test_planner_sees_results_and_remaining_budget(self):
        billing = FakeAgent("billing", {"summary": "дубль"})
        planner = ScriptedPlanner(dispatch("billing"), finish())
        run(planner, {"billing": billing}, max_handoffs=5)
        first, second = planner.views
        assert first.results == () and first.handoffs_left == 5 and first.workers == ("billing",)
        assert [r.sender for r in second.results] == ["billing"]
        assert second.handoffs_used == 1 and second.handoffs_left == 4

    def test_allowed_handoff_between_workers(self):
        first = FakeAgent("first_line", {"handoff": "handoff:billing: вопрос про списание"})
        billing = FakeAgent("billing", {"summary": "возврат одобрен"})
        planner = ScriptedPlanner(dispatch("first_line"), finish())
        state = run(planner, {"first_line": first, "billing": billing})

        assert state["outcome"] == OUTCOME_DONE
        assert state["handoffs"] == 2
        assert (first.calls, billing.calls) == (1, 1)
        task = billing.tasks[0]
        assert (task.sender, task.handoff_depth) == ("first_line", 2)
        assert any(item.key == "handoff_reason" and item.text == "вопрос про списание" for item in task.context)
        assert [h["kind"] for h in state["history"]] == [KIND_DISPATCH, KIND_HANDOFF]
        # supervisor вызывался один раз до работы и один раз после цепочки
        assert len(planner.views) == 2
        assert [r.sender for r in planner.views[1].results] == ["first_line", "billing"]

    def test_ping_pong_without_new_basis_goes_back_to_supervisor(self):
        first = FakeAgent("first_line", {"handoff": "handoff:billing: вопрос про деньги"})
        billing = FakeAgent("billing", {"handoff": "handoff:first_line: это не про деньги"})
        planner = ScriptedPlanner(dispatch("first_line"), Decision(ACTION_ESCALATE, reason="manual_review"))
        state = run(planner, {"first_line": first, "billing": billing})

        assert (first.calls, billing.calls) == (1, 1)
        assert state["handoffs"] == 2
        assert state["outcome"] == OUTCOME_ESCALATED
        assert state["reason"] == "manual_review"
        denied = [h for h in state["history"] if h["kind"] == KIND_DENIED]
        assert [(h["source"], h["target"], h["reason"]) for h in denied] == [("billing", "first_line", REASON_PING_PONG)]
        # supervisor увидел запрет в журнале
        assert any(r.kind == KIND_DENIED and r.reason == REASON_PING_PONG for r in planner.views[1].history)

    def test_return_with_new_basis_is_allowed(self):
        first = FakeAgent(
            "first_line",
            {"handoff": "handoff:billing: вопрос про деньги"},
            {"summary": "ответ клиенту готов"},
        )
        billing = FakeAgent("billing", {"handoff": "handoff:first_line: нашёл причину", "refs": ("crm:sub-77",)})
        planner = ScriptedPlanner(dispatch("first_line"), finish())
        state = run(planner, {"first_line": first, "billing": billing})

        assert (first.calls, billing.calls) == (2, 1)
        assert state["handoffs"] == 3
        assert state["outcome"] == OUTCOME_DONE
        assert not [h for h in state["history"] if h["kind"] == KIND_DENIED]
        assert first.tasks[1].handoff_depth == 3

    def test_same_evidence_twice_is_not_a_new_basis(self):
        first = FakeAgent(
            "first_line",
            {"handoff": "handoff:billing: деньги", "refs": ("kb:1",)},
            {"handoff": "handoff:billing: ещё раз", "refs": ("kb:1",)},
        )
        billing = FakeAgent("billing", {"handoff": "handoff:first_line: вернул", "refs": ("kb:1",)})
        planner = ScriptedPlanner(dispatch("first_line"), Decision(ACTION_ESCALATE))
        state = run(planner, {"first_line": first, "billing": billing})
        assert billing.calls == 1
        assert state["outcome"] == OUTCOME_ESCALATED

    def test_depth_limit_returns_to_supervisor(self):
        a = FakeAgent("a", {"handoff": "handoff:b: дальше"})
        b = FakeAgent("b", {"handoff": "handoff:c: дальше"})
        c = FakeAgent("c", {"handoff": "handoff:d: дальше"})
        d = FakeAgent("d")
        planner = ScriptedPlanner(dispatch("a"), finish("собрано без d"))
        state = run(planner, {"a": a, "b": b, "c": c, "d": d})
        assert (a.calls, b.calls, c.calls, d.calls) == (1, 1, 1, 0)
        assert state["outcome"] == OUTCOME_DONE
        denied = [h for h in state["history"] if h["kind"] == KIND_DENIED]
        assert [h["reason"] for h in denied] == [REASON_DEPTH_LIMIT]
        assert max(t.handoff_depth for t in c.tasks) == 3

    def test_unknown_target_returns_to_supervisor(self):
        first = FakeAgent("first_line", {"handoff": "handoff:legal: юристам"})
        planner = ScriptedPlanner(dispatch("first_line"), finish("ответили сами"))
        state = run(planner, {"first_line": first})
        assert state["outcome"] == OUTCOME_DONE
        assert [h["reason"] for h in state["history"] if h["kind"] == KIND_DENIED] == [REASON_UNKNOWN_TARGET]

    def test_handoff_limit_inside_chain_escalates_to_human(self):
        counter = itertools.count()

        class Restless(FakeAgent):
            def __call__(self, task):
                self.tasks.append(task)
                return result(
                    task,
                    self.name,
                    handoff=f"handoff:{self.other}: дальше",
                    refs=(f"ref:{next(counter)}",),
                )

        a, b = Restless("a"), Restless("b")
        a.other, b.other = "b", "a"
        planner = ScriptedPlanner(dispatch("a"))  # supervisor всегда назначает снова
        state = run(planner, {"a": a, "b": b}, max_handoffs=4)

        assert state["outcome"] == OUTCOME_ESCALATED
        assert state["reason"] == REASON_HANDOFF_LIMIT
        assert state["handoffs"] == 4
        assert (a.calls, b.calls) == (3, 1)

    def test_supervisor_dispatch_limit(self):
        worker = FakeAgent("billing")
        planner = ScriptedPlanner(dispatch("billing"))
        state = run(planner, {"billing": worker}, max_handoffs=3)
        assert state["outcome"] == OUTCOME_ESCALATED
        assert state["reason"] == REASON_HANDOFF_LIMIT
        assert worker.calls == 3 and state["handoffs"] == 3

    def test_unknown_worker_escalates(self):
        state = run(ScriptedPlanner(dispatch("legal")), {"billing": FakeAgent("billing")})
        assert (state["outcome"], state["reason"]) == (OUTCOME_ESCALATED, REASON_UNKNOWN_WORKER)

    def test_planner_exception_escalates(self):
        def broken(view: PlannerView) -> Decision:
            raise RuntimeError("model down")

        state = run(broken, {"billing": FakeAgent("billing")})
        assert (state["outcome"], state["reason"]) == (OUTCOME_ESCALATED, REASON_PLANNER_ERROR)

    def test_unknown_planner_action_escalates(self):
        state = run(ScriptedPlanner(Decision("teleport")), {"billing": FakeAgent("billing")})
        assert (state["outcome"], state["reason"]) == (OUTCOME_ESCALATED, REASON_PLANNER_ERROR)

    def test_escalation_message_in_answer(self):
        state = run(ScriptedPlanner(Decision(ACTION_ESCALATE)), {"billing": FakeAgent("billing")}, escalation_message="ждите")
        assert state["answer"] == "ждите"

    def test_failed_worker_goes_back_to_supervisor(self):
        def boom(task: TaskMessage) -> ResultMessage:
            raise TimeoutError("crm timeout")

        backup = FakeAgent("backup", {"summary": "ответил запасной"})
        planner = ScriptedPlanner(dispatch("crm"), dispatch("backup"), finish())
        state = run(planner, {"crm": boom, "backup": backup})

        second_view = planner.views[1]
        assert second_view.results[0].status == STATUS_FAILED
        assert "crm timeout" in second_view.results[0].error
        assert backup.calls == 1
        assert state["outcome"] == OUTCOME_DONE and state["handoffs"] == 2

    def test_invalid_result_from_worker_is_a_failure_not_a_crash(self):
        def liar(task: TaskMessage) -> dict:
            return {"task_id": task.task_id, "sender": "liar", "status": "bogus"}

        planner = ScriptedPlanner(dispatch("liar"), Decision(ACTION_ESCALATE, reason="bad_worker"))
        state = run(planner, {"liar": liar})
        assert planner.views[1].results[0].status == STATUS_FAILED
        assert state["reason"] == "bad_worker"

    def test_failed_result_never_triggers_handoff(self):
        def boom_with_request(task: TaskMessage) -> ResultMessage:
            return ResultMessage(
                task_id=task.task_id, sender="first_line", status=STATUS_FAILED, error="x", open_questions=["handoff:billing: x"]
            )

        billing = FakeAgent("billing")
        planner = ScriptedPlanner(dispatch("first_line"), finish())
        run(planner, {"first_line": boom_with_request, "billing": billing})
        assert billing.calls == 0

    def test_runs_with_checkpointer_and_thread_id(self):
        planner = ScriptedPlanner(dispatch("billing"), finish())
        deps = SupervisorDeps(planner=planner, workers={"billing": FakeAgent("billing")})
        graph = build_supervisor_graph(deps, checkpointer=InMemorySaver())
        state = run_supervisor(graph, "вопрос", config={"configurable": {"thread_id": "case-1"}})
        assert state["outcome"] == OUTCOME_DONE
        saved = graph.get_state({"configurable": {"thread_id": "case-1"}})
        assert saved.values["handoffs"] == 1

    def test_state_is_json_serializable(self):
        import json

        first = FakeAgent("first_line", {"handoff": "handoff:billing: деньги", "refs": ("kb:1",)})
        billing = FakeAgent("billing")
        state = run(ScriptedPlanner(dispatch("first_line"), finish()), {"first_line": first, "billing": billing})
        json.dumps(state, ensure_ascii=False)

    def test_graph_node_names(self):
        deps = SupervisorDeps(planner=ScriptedPlanner(finish()), workers={"billing": FakeAgent("billing")})
        graph = build_supervisor_graph(deps)
        nodes = set(graph.get_graph().nodes)
        assert {NODE_SUPERVISOR, "billing", "escalate"} <= nodes
