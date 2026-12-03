from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from typing import Any

import pytest

from app.production.contracts import (
    DATA_PERSONAL,
    RULE_DEADLINE,
    RULE_MISSING_FIELD,
    ContractViolation,
    DeadlineExhausted,
    RequestContext,
)
from app.production.jobs import (
    CANCEL_KEPT,
    CANCEL_NOOP,
    CANCEL_REMOVED,
    CANCEL_SIGNALLED,
    CANCEL_USER_LEFT,
    JOB_CLASS_BATCH,
    JOB_CLASS_INTERACTIVE,
    OUTCOME_BUDGET,
    OUTCOME_CANCELLED,
    OUTCOME_DEADLINE,
    OUTCOME_DONE,
    OUTCOME_FAILED,
    OUTCOME_LEASE_LOST,
    CancelRegistry,
    CheckpointStore,
    Decision,
    EffectLedger,
    JobCancelled,
    ToolCall,
    ToolExecutor,
    UnknownTool,
    ctx_from_payload,
    ctx_to_payload,
    delivery_key,
    effect_key,
    handle_disconnect,
    process_next,
    request_cancel,
    run_agent,
    submit_job,
)
from app.reliability.vtime import now, run_virtual
from app.scaling.job_queue import EnqueueResult, Job, JobQueue, JobStatus, LeaseLost, UnknownJob


# ---- общие помощники ---------------------------------------------------------------------------------------------
def make_ctx(**kw: Any) -> RequestContext:
    base: dict[str, Any] = dict(
        trace_id="tr-1",
        tenant="analytics",
        user="u-7",
        config_version="cfg-42",
        started_at=0.0,
        deadline_at=600.0,
        tokens_budget=100_000,
        money_budget_rub=50.0,
    )
    base.update(kw)
    return RequestContext(**base)


class SimulatedCrash(BaseException):
    """Процесс воркера умер: не Exception, поэтому обычные except его не ловят."""


class FakeQueue:
    """Минимальная очередь с lease для тестов: тот же интерфейс, что у JobQueue курса 10 (стенд урока)."""

    def __init__(self, clock, visibility_timeout_s: float = 30.0, max_attempts: int = 5) -> None:
        self.clock = clock
        self.visibility = visibility_timeout_s
        self.max_attempts = max_attempts
        self.jobs: dict[str, Job] = {}
        self.keys: dict[tuple[str, str], str] = {}

    def _sweep(self) -> None:
        t = self.clock()
        for j in self.jobs.values():
            late = j.deadline_at is not None and j.deadline_at <= t
            if j.status is JobStatus.QUEUED and late:
                j.status, j.reason, j.finished_at = JobStatus.EXPIRED, "deadline_expired", t
            elif j.status is JobStatus.RUNNING and j.lease_expires_at is not None and j.lease_expires_at <= t:
                j.worker_id = j.lease_expires_at = None
                if late:
                    j.status, j.reason = JobStatus.EXPIRED, "deadline_expired"
                elif j.attempts >= self.max_attempts:
                    j.status, j.reason = JobStatus.DEAD, "max_attempts"
                else:
                    j.status = JobStatus.QUEUED

    def enqueue(self, payload, *, tenant="default", job_class="interactive", est_tokens=0,
                idempotency_key=None, ttl_s=None) -> EnqueueResult:
        self._sweep()
        if idempotency_key is not None and (tenant, idempotency_key) in self.keys:
            existing = self.jobs[self.keys[(tenant, idempotency_key)]]
            assert existing.payload == payload, "тот же ключ с другим payload"
            return EnqueueResult(existing, created=False)
        t = self.clock()
        job = Job(job_id=f"job-{len(self.jobs) + 1}", payload=payload, tenant=tenant, job_class=job_class,
                  est_tokens=est_tokens, enqueued_at=t, seq=len(self.jobs),
                  deadline_at=None if ttl_s is None else t + ttl_s, idempotency_key=idempotency_key)
        self.jobs[job.job_id] = job
        if idempotency_key is not None:
            self.keys[(tenant, idempotency_key)] = job.job_id
        return EnqueueResult(job, created=True)

    def dequeue(self, worker_id, *, visibility_timeout_s=None):
        self._sweep()
        queued = sorted((j for j in self.jobs.values() if j.status is JobStatus.QUEUED), key=lambda j: j.seq)
        if not queued:
            return None
        job = queued[0]
        job.status, job.worker_id = JobStatus.RUNNING, worker_id
        job.attempts += 1
        job.lease_expires_at = self.clock() + (visibility_timeout_s or self.visibility)
        return job

    def _own(self, job_id, worker_id) -> Job:
        self._sweep()
        job = self.jobs.get(job_id)
        if job is None:
            raise UnknownJob(job_id)
        if job.status is not JobStatus.RUNNING or job.worker_id != worker_id:
            raise LeaseLost(job_id)
        return job

    def extend_lease(self, job_id, worker_id, extend_s=None):
        job = self._own(job_id, worker_id)
        job.lease_expires_at = self.clock() + (extend_s or self.visibility)
        return job.lease_expires_at

    def ack(self, job_id, worker_id, result=None):
        job = self._own(job_id, worker_id)
        job.status, job.result, job.finished_at, job.lease_expires_at = JobStatus.SUCCEEDED, result, self.clock(), None
        return job

    def nack(self, job_id, worker_id, error, *, retry=True):
        job = self._own(job_id, worker_id)
        job.error, job.lease_expires_at = error, None
        if job.deadline_at is not None and job.deadline_at <= self.clock():
            job.status, job.reason = JobStatus.EXPIRED, "deadline_expired"
        elif not retry or job.attempts >= self.max_attempts:
            job.status, job.reason = JobStatus.DEAD, "non_retryable" if not retry else "max_attempts"
        else:
            job.status, job.worker_id = JobStatus.QUEUED, None
        return job

    def get(self, job_id):
        self._sweep()
        return self.jobs.get(job_id)

    def cancel(self, job_id, reason="cancelled"):
        self._sweep()
        job = self.jobs.get(job_id)
        if job is None or job.status is not JobStatus.QUEUED:
            return None
        job.status, job.reason, job.finished_at = JobStatus.CANCELLED, reason, self.clock()
        return job


class FakeTool:
    """Инструмент со временем работы; считает вызовы и ключи, которые получил."""

    def __init__(self, name: str, *, side_effect: bool = False, duration_s: float = 0.0, result: Any = None) -> None:
        self.name = name
        self.side_effect = side_effect
        self.duration_s = duration_s
        self.result = result if result is not None else {"tool": name}
        self.calls = 0
        self.keys: list[str] = []
        self.cancelled = 0
        self.fail_with: BaseException | None = None

    async def run(self, args, *, idempotency_key: str):
        self.calls += 1
        self.keys.append(idempotency_key)
        try:
            await asyncio.sleep(self.duration_s)
        except asyncio.CancelledError:
            self.cancelled += 1
            raise
        if self.fail_with is not None:
            raise self.fail_with
        return self.result


class FakeJira:
    """Jira: создаёт задачу. dedup=True - как внешняя система, которая сама дедуплицирует по ключу."""

    name = "jira_create"
    side_effect = True

    def __init__(self, *, dedup: bool, duration_s: float = 5.0, crash_after_create_once: bool = False) -> None:
        self.dedup = dedup
        self.duration_s = duration_s
        self.crash_once = crash_after_create_once
        self.issues: list[dict[str, Any]] = []
        self.calls_started = 0
        self._by_key: dict[str, dict[str, Any]] = {}

    async def run(self, args, *, idempotency_key: str):
        self.calls_started += 1
        await asyncio.sleep(self.duration_s)
        if self.dedup and idempotency_key in self._by_key:
            return self._by_key[idempotency_key]
        issue = {"id": f"LEG-{len(self.issues) + 1}", "title": args.get("title")}
        self.issues.append(issue)
        self._by_key[idempotency_key] = issue
        if self.crash_once:
            self.crash_once = False
            raise SimulatedCrash("процесс умер сразу после создания задачи в Jira")
        return issue


class ScriptPolicy:
    """Модель агента, которая идёт по сценарию; считает вызовы decide."""

    def __init__(self, script: list[Decision]) -> None:
        self.script = script
        self.calls = 0

    async def decide(self, ctx, state):
        i = state["step"]
        self.calls += 1
        return self.script[min(i, len(self.script) - 1)]


class CrashingCheckpoints(CheckpointStore):
    """Хранилище, которое «роняет процесс» на N-м сохранении (до записи)."""

    def __init__(self, crash_on_save: int | None) -> None:
        super().__init__()
        self.saves = 0
        self.crash_on_save = crash_on_save

    def save(self, job_id, state):
        self.saves += 1
        if self.crash_on_save == self.saves:
            raise SimulatedCrash("процесс умер при сохранении checkpoint")
        super().save(job_id, state)


def call(name: str, **args: Any) -> Decision:
    return Decision(tool_call=ToolCall(name, args))


def done(answer: Any = "ok") -> Decision:
    return Decision(final=answer)


def make_world(tools: dict[str, Any], *, checkpoints: CheckpointStore | None = None):
    cancels = CancelRegistry()
    ledger = EffectLedger()
    executor = ToolExecutor(tools, ledger, cancels, clock=now)
    return cancels, ledger, executor, checkpoints or CheckpointStore()


# ---- задание 1: контекст, ключи, постановка, отмена ----------------------------------------------------------------
@pytest.mark.unit
class TestContextTransport:
    def test_roundtrip_is_equal_and_json_safe(self):
        ctx = make_ctx(path=("gateway", "agent"), tokens_spent=120, money_spent_rub=0.5, data_class=DATA_PERSONAL,
                       external_allowed=False, stage="agent")
        raw = ctx_to_payload(ctx)
        json.dumps(raw)  # не должно падать
        assert isinstance(raw["path"], list)
        assert ctx_from_payload(json.loads(json.dumps(raw))) == ctx

    def test_deadline_is_absolute(self):
        ctx = make_ctx(started_at=100.0, deadline_at=160.0)
        assert ctx_to_payload(ctx)["deadline_at"] == 160.0

    def test_missing_required_field_is_contract_violation(self):
        raw = ctx_to_payload(make_ctx())
        del raw["trace_id"]
        with pytest.raises(ContractViolation) as err:
            ctx_from_payload(raw)
        assert err.value.rule == RULE_MISSING_FIELD
        assert "trace_id" in err.value.detail

    def test_optional_fields_and_extra_keys(self):
        raw = ctx_to_payload(make_ctx())
        for name in ("tokens_spent", "money_spent_rub", "data_class", "risk", "external_allowed", "stage", "path"):
            raw.pop(name)
        raw["unknown_extra"] = 1
        ctx = ctx_from_payload(raw)
        assert ctx.path == () and ctx.tokens_spent == 0 and ctx.external_allowed is True


@pytest.mark.unit
class TestKeys:
    def test_delivery_key_is_stable_and_order_independent(self):
        ctx = make_ctx()
        a = delivery_key(ctx, {"q": "summary", "docs": 40})
        b = delivery_key(ctx, {"docs": 40, "q": "summary"})
        assert a == b and len(a) == 64

    def test_delivery_key_differs_by_inputs(self):
        ctx = make_ctx()
        base = delivery_key(ctx, {"q": 1})
        assert delivery_key(ctx, {"q": 2}) != base
        assert delivery_key(replace(ctx, tenant="legal"), {"q": 1}) != base
        assert delivery_key(replace(ctx, user="u-8"), {"q": 1}) != base
        assert delivery_key(replace(ctx, trace_id="tr-2"), {"q": 1}) != base

    def test_effect_key_depends_on_step_tool_args(self):
        ctx = make_ctx()
        base = effect_key(ctx, 1, "jira_create", {"title": "A"})
        assert effect_key(ctx, 1, "jira_create", {"title": "A"}) == base
        assert effect_key(ctx, 2, "jira_create", {"title": "A"}) != base
        assert effect_key(ctx, 1, "jira_update", {"title": "A"}) != base
        assert effect_key(ctx, 1, "jira_create", {"title": "B"}) != base

    def test_effect_key_survives_context_changes_between_attempts(self):
        first = make_ctx(deadline_at=600.0, tokens_spent=0)
        second = replace(first, deadline_at=590.0, tokens_spent=900, stage="agent", path=("agent",))
        assert effect_key(first, 3, "jira_create", {"t": 1}) == effect_key(second, 3, "jira_create", {"t": 1})

    def test_effect_key_differs_between_requests(self):
        a = effect_key(make_ctx(trace_id="tr-1"), 0, "jira_create", {})
        b = effect_key(make_ctx(trace_id="tr-2"), 0, "jira_create", {})
        assert a != b

    def test_effect_key_is_independent_from_delivery_key(self):
        ctx = make_ctx()
        assert effect_key(ctx, 0, "t", {}) != delivery_key(ctx, {})


@pytest.mark.unit
class TestSubmit:
    def test_submit_puts_context_and_deadline_into_job(self):
        q = FakeQueue(lambda: 100.0)
        ctx = make_ctx(started_at=100.0, deadline_at=160.0, tokens_budget=10_000, tokens_spent=1_500)
        res = submit_job(q, ctx, {"task": "summary"}, now=100.0)
        assert res.created
        job = res.job
        assert job.tenant == "analytics" and job.job_class == JOB_CLASS_BATCH
        assert job.deadline_at == 160.0
        assert job.est_tokens == 8_500
        assert ctx_from_payload(job.payload["ctx"]) == ctx
        assert job.payload["request"] == {"task": "summary"}
        json.dumps(job.payload)

    def test_job_class_is_passed(self):
        q = FakeQueue(lambda: 0.0)
        res = submit_job(q, make_ctx(), {"a": 1}, now=0.0, job_class=JOB_CLASS_INTERACTIVE)
        assert res.job.job_class == JOB_CLASS_INTERACTIVE

    def test_resubmit_is_idempotent(self):
        q = FakeQueue(lambda: 0.0)
        ctx = make_ctx()
        first = submit_job(q, ctx, {"a": 1}, now=0.0)
        second = submit_job(q, ctx, {"a": 1}, now=0.0)
        assert first.created and not second.created
        assert second.job.job_id == first.job.job_id and len(q.jobs) == 1

    def test_explicit_key_wins(self):
        q = FakeQueue(lambda: 0.0)
        res = submit_job(q, make_ctx(), {"a": 1}, now=0.0, idempotency_key="client-key-1")
        assert res.job.idempotency_key == "client-key-1"

    def test_default_key_is_delivery_key(self):
        q = FakeQueue(lambda: 0.0)
        ctx = make_ctx()
        res = submit_job(q, ctx, {"a": 1}, now=0.0)
        assert res.job.idempotency_key == delivery_key(ctx, {"a": 1})

    def test_negative_tokens_left_is_zero(self):
        q = FakeQueue(lambda: 0.0)
        ctx = make_ctx(tokens_budget=1000, tokens_spent=1000)
        assert submit_job(q, ctx, {}, now=0.0).job.est_tokens == 0

    def test_expired_deadline_is_not_enqueued(self):
        q = FakeQueue(lambda: 100.0)
        ctx = make_ctx(deadline_at=100.0)
        with pytest.raises(DeadlineExhausted) as err:
            submit_job(q, ctx, {"a": 1}, now=100.0)
        assert err.value.rule == RULE_DEADLINE
        assert q.jobs == {}


@pytest.mark.unit
class TestCancelRegistry:
    def test_first_reason_wins(self):
        reg = CancelRegistry()
        assert reg.reason("j1") is None
        assert reg.request("j1", "user_left") is True
        assert reg.request("j1", "deadline") is False
        assert reg.reason("j1") == "user_left"
        assert reg.reason("j2") is None

    def test_wait_wakes_up_on_request(self):
        async def scenario():
            reg = CancelRegistry()
            asyncio.get_running_loop().call_later(7.0, reg.request, "j1", "user_left")
            reason = await reg.wait("j1")
            return reason, now()

        assert run_virtual(scenario()) == ("user_left", 7.0)

    def test_wait_returns_immediately_if_already_cancelled(self):
        async def scenario():
            reg = CancelRegistry()
            reg.request("j1", "user_left")
            return await reg.wait("j1"), now()

        assert run_virtual(scenario()) == ("user_left", 0.0)

    def test_jobs_are_independent(self):
        async def scenario():
            reg = CancelRegistry()
            asyncio.get_running_loop().call_later(1.0, reg.request, "j2", "x")
            waiter = asyncio.ensure_future(reg.wait("j1"))
            await asyncio.sleep(5.0)
            return waiter.done()

        assert run_virtual(scenario()) is False


@pytest.mark.unit
class TestRequestCancel:
    def _queue_with_job(self, job_class=JOB_CLASS_BATCH):
        q = FakeQueue(lambda: 0.0)
        job = submit_job(q, make_ctx(), {"a": 1}, now=0.0, job_class=job_class).job
        return q, job

    def test_queued_job_is_removed(self):
        q, job = self._queue_with_job()
        reg = CancelRegistry()
        assert request_cancel(q, reg, job.job_id) == CANCEL_REMOVED
        assert q.get(job.job_id).status is JobStatus.CANCELLED
        assert reg.reason(job.job_id) == CANCEL_USER_LEFT

    def test_running_job_is_signalled(self):
        q, job = self._queue_with_job()
        q.dequeue("w1")
        reg = CancelRegistry()
        assert request_cancel(q, reg, job.job_id, "deadline") == CANCEL_SIGNALLED
        assert q.get(job.job_id).status is JobStatus.RUNNING
        assert reg.reason(job.job_id) == "deadline"

    def test_finished_or_unknown_job_is_noop(self):
        q, job = self._queue_with_job()
        q.dequeue("w1")
        q.ack(job.job_id, "w1", {"status": "done"})
        reg = CancelRegistry()
        assert request_cancel(q, reg, job.job_id) == CANCEL_NOOP
        assert request_cancel(q, reg, "nope") == CANCEL_NOOP
        assert reg.reason(job.job_id) is None

    def test_disconnect_cancels_interactive_only(self):
        q, interactive = self._queue_with_job(JOB_CLASS_INTERACTIVE)
        reg = CancelRegistry()
        assert handle_disconnect(q, reg, interactive.job_id) == CANCEL_REMOVED
        assert reg.reason(interactive.job_id) == CANCEL_USER_LEFT

    def test_disconnect_keeps_batch_job(self):
        q, batch = self._queue_with_job(JOB_CLASS_BATCH)
        reg = CancelRegistry()
        assert handle_disconnect(q, reg, batch.job_id) == CANCEL_KEPT
        assert reg.reason(batch.job_id) is None
        assert q.get(batch.job_id).status is JobStatus.QUEUED

    def test_disconnect_after_finish_is_noop(self):
        q, job = self._queue_with_job(JOB_CLASS_INTERACTIVE)
        q.dequeue("w1")
        q.ack(job.job_id, "w1")
        assert handle_disconnect(q, CancelRegistry(), job.job_id) == CANCEL_NOOP


# ---- задание 2: исполнитель инструментов, агент, воркер -------------------------------------------------------------
@pytest.mark.unit
class TestToolExecutor:
    def test_read_tool_is_always_executed(self):
        async def scenario():
            read = FakeTool("read", duration_s=2.0)
            _, _, ex, _ = make_world({"read": read})
            ctx = make_ctx()
            r1 = await ex.execute(ctx, "j", 0, ToolCall("read", {"x": 1}))
            r2 = await ex.execute(ctx, "j", 0, ToolCall("read", {"x": 1}))
            return r1, r2, read.calls, now()

        r1, r2, calls, t = run_virtual(scenario())
        assert r1 == r2 == {"tool": "read"} and calls == 2 and t == 4.0

    def test_side_effect_runs_once_per_key(self):
        async def scenario():
            jira = FakeTool("jira", side_effect=True, duration_s=1.0, result={"id": "LEG-1"})
            _, ledger, ex, _ = make_world({"jira": jira})
            ctx = make_ctx()
            a = await ex.execute(ctx, "j", 1, ToolCall("jira", {"title": "A"}))
            b = await ex.execute(ctx, "j", 1, ToolCall("jira", {"title": "A"}))
            c = await ex.execute(ctx, "j", 2, ToolCall("jira", {"title": "A"}))
            return a, b, c, jira.calls, len(ledger), now()

        a, b, c, calls, recorded, t = run_virtual(scenario())
        assert a == b == c == {"id": "LEG-1"}
        assert calls == 2 and recorded == 2 and t == 2.0

    def test_tool_receives_effect_key(self):
        async def scenario():
            jira = FakeTool("jira", side_effect=True)
            _, _, ex, _ = make_world({"jira": jira})
            ctx = make_ctx()
            await ex.execute(ctx, "j", 3, ToolCall("jira", {"title": "A"}))
            return jira.keys, ctx

        keys, ctx = run_virtual(scenario())
        assert keys == [effect_key(ctx, 3, "jira", {"title": "A"})]

    def test_unknown_tool(self):
        async def scenario():
            _, _, ex, _ = make_world({})
            await ex.execute(make_ctx(), "j", 0, ToolCall("nope"))

        with pytest.raises(UnknownTool):
            run_virtual(scenario())

    def test_failed_side_effect_is_not_recorded(self):
        async def scenario():
            jira = FakeTool("jira", side_effect=True)
            jira.fail_with = RuntimeError("503 от Jira")
            _, ledger, ex, _ = make_world({"jira": jira})
            with pytest.raises(RuntimeError):
                await ex.execute(make_ctx(), "j", 1, ToolCall("jira", {}))
            jira.fail_with = None
            await ex.execute(make_ctx(), "j", 1, ToolCall("jira", {}))
            return jira.calls, len(ledger)

        assert run_virtual(scenario()) == (2, 1)

    def test_cancel_reaches_running_tool(self):
        async def scenario():
            slow = FakeTool("slow", side_effect=True, duration_s=100.0)
            cancels, ledger, ex, _ = make_world({"slow": slow})
            asyncio.get_running_loop().call_later(5.0, cancels.request, "j", CANCEL_USER_LEFT)
            with pytest.raises(JobCancelled) as err:
                await ex.execute(make_ctx(), "j", 0, ToolCall("slow"))
            return err.value.reason, slow.cancelled, len(ledger), now()

        assert run_virtual(scenario()) == (CANCEL_USER_LEFT, 1, 0, 5.0)

    def test_cancel_before_start_does_not_call_tool(self):
        async def scenario():
            tool = FakeTool("t")
            cancels, _, ex, _ = make_world({"t": tool})
            cancels.request("j", CANCEL_USER_LEFT)
            with pytest.raises(JobCancelled):
                await ex.execute(make_ctx(), "j", 0, ToolCall("t"))
            return tool.calls

        assert run_virtual(scenario()) == 0

    def test_deadline_reaches_running_tool(self):
        async def scenario():
            slow = FakeTool("slow", duration_s=100.0)
            _, _, ex, _ = make_world({"slow": slow})
            ctx = make_ctx(deadline_at=60.0)
            with pytest.raises(DeadlineExhausted) as err:
                await ex.execute(ctx, "j", 0, ToolCall("slow"))
            return err.value.rule, slow.cancelled, now()

        assert run_virtual(scenario()) == (RULE_DEADLINE, 1, 60.0)

    def test_expired_context_does_not_call_tool(self):
        async def scenario():
            tool = FakeTool("t")
            _, _, ex, _ = make_world({"t": tool})
            with pytest.raises(DeadlineExhausted):
                await ex.execute(make_ctx(deadline_at=0.0), "j", 0, ToolCall("t"))
            return tool.calls

        assert run_virtual(scenario()) == 0

    def test_recorded_effect_is_returned_even_if_cancelled_later(self):
        async def scenario():
            jira = FakeTool("jira", side_effect=True, result={"id": "LEG-9"})
            cancels, ledger, ex, _ = make_world({"jira": jira})
            ctx = make_ctx()
            await ex.execute(ctx, "j", 1, ToolCall("jira"))
            cancels.request("j", CANCEL_USER_LEFT)
            return await ex.execute(ctx, "j", 1, ToolCall("jira")), jira.calls

        assert run_virtual(scenario()) == ({"id": "LEG-9"}, 1)

    def test_all_helper_tasks_are_cleaned_up(self):
        async def scenario():
            tool = FakeTool("t", duration_s=1.0)
            _, _, ex, _ = make_world({"t": tool})
            await ex.execute(make_ctx(), "j", 0, ToolCall("t"))
            await asyncio.sleep(0)
            others = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
            return len(others)

        assert run_virtual(scenario()) == 0


@pytest.mark.unit
class TestRunAgent:
    def test_happy_path_saves_checkpoints(self):
        async def scenario():
            read = FakeTool("read", duration_s=3.0, result={"docs": 40})
            jira = FakeTool("jira", side_effect=True, duration_s=1.0, result={"id": "LEG-1"})
            policy = ScriptPolicy([call("read"), call("jira", title="Review"), done("Готово")])
            cancels, _, ex, cps = make_world({"read": read, "jira": jira})
            res = await run_agent(make_ctx(), "j", policy, ex, cps, cancels, clock=now)
            return res, cps.load("j"), now()

        res, state, t = run_virtual(scenario())
        assert res.status == OUTCOME_DONE and res.answer == "Готово" and res.steps == 2 and not res.resumed
        assert [o["tool"] for o in state["observations"]] == ["read", "jira"]
        assert state["pending"] is None and state["final"] == {"answer": "Готово"}
        assert t == 4.0

    def test_write_ahead_checkpoint_before_tool_call(self):
        async def scenario():
            seen: list[Any] = []

            class Spy(FakeTool):
                async def run(self, args, *, idempotency_key):
                    seen.append(cps.load("j")["pending"])
                    return await super().run(args, idempotency_key=idempotency_key)

            tool = Spy("jira", side_effect=True)
            cancels, _, ex, cps = make_world({"jira": tool})
            policy = ScriptPolicy([call("jira", title="A"), done()])
            await run_agent(make_ctx(), "j", policy, ex, cps, cancels, clock=now)
            return seen

        assert run_virtual(scenario()) == [{"step": 0, "name": "jira", "args": {"title": "A"}}]

    def test_resume_reuses_pending_call_without_asking_model(self):
        async def scenario():
            jira = FakeTool("jira", side_effect=True)
            cancels, _, ex, cps = make_world({"jira": jira})
            state = {"step": 1, "observations": [{"step": 0, "tool": "read", "result": 1}], "tokens": 0,
                     "pending": {"step": 1, "name": "jira", "args": {"title": "A"}}, "final": None}
            cps.save("j", state)
            policy = ScriptPolicy([call("jira", title="ДРУГОЕ"), call("jira", title="ДРУГОЕ"), done()])
            res = await run_agent(make_ctx(), "j", policy, ex, cps, cancels, clock=now)
            return res, jira.calls, policy.calls

        res, jira_calls, policy_calls = run_virtual(scenario())
        assert res.resumed and res.status == OUTCOME_DONE and res.steps == 2
        assert jira_calls == 1
        assert policy_calls == 1      # только финальное решение, повторный вызов модели для pending не нужен

    def test_finished_checkpoint_returns_answer_without_work(self):
        async def scenario():
            cancels, _, ex, cps = make_world({})
            state = dict(step=1, observations=[], tokens=0, pending=None, final={"answer": "A"})
            cps.save("j", state)
            policy = ScriptPolicy([done("B")])
            res = await run_agent(make_ctx(), "j", policy, ex, cps, cancels, clock=now)
            return res, policy.calls

        res, calls = run_virtual(scenario())
        assert res.status == OUTCOME_DONE and res.answer == "A" and res.resumed and calls == 0

    def test_cancel_before_start(self):
        async def scenario():
            tool = FakeTool("t")
            cancels, _, ex, cps = make_world({"t": tool})
            cancels.request("j", CANCEL_USER_LEFT)
            res = await run_agent(make_ctx(), "j", ScriptPolicy([call("t")]), ex, cps, cancels, clock=now)
            return res, tool.calls

        res, calls = run_virtual(scenario())
        assert res.status == OUTCOME_CANCELLED and res.reason == CANCEL_USER_LEFT and calls == 0

    def test_cancel_mid_tool_stops_agent(self):
        async def scenario():
            tool = FakeTool("slow", duration_s=300.0)
            cancels, _, ex, cps = make_world({"slow": tool})
            asyncio.get_running_loop().call_later(12.0, cancels.request, "j", CANCEL_USER_LEFT)
            res = await run_agent(make_ctx(), "j", ScriptPolicy([call("slow"), done()]), ex, cps, cancels, clock=now)
            return res, tool.cancelled, now()

        res, cancelled, t = run_virtual(scenario())
        assert res.status == OUTCOME_CANCELLED and cancelled == 1 and t == 12.0

    def test_deadline_stops_agent_between_steps(self):
        async def scenario():
            tool = FakeTool("t", duration_s=40.0)
            cancels, _, ex, cps = make_world({"t": tool})
            res = await run_agent(make_ctx(deadline_at=60.0), "j", ScriptPolicy([call("t")]), ex, cps, cancels,
                                  clock=now)
            return res, tool.calls, now()

        res, calls, t = run_virtual(scenario())
        assert res.status == OUTCOME_DEADLINE and calls == 2 and t == 60.0

    def test_token_budget_is_checked_and_survives_resume(self):
        async def scenario():
            tool = FakeTool("t")
            cancels, _, ex, cps = make_world({"t": tool})
            ctx = make_ctx(tokens_budget=1000, tokens_spent=100)
            script = [Decision(ToolCall("t"), tokens=500), Decision(ToolCall("t"), tokens=500), done()]
            res = await run_agent(ctx, "j", ScriptPolicy(script), ex, cps, cancels, clock=now)
            return res, cps.load("j")["tokens"]

        res, tokens = run_virtual(scenario())
        # доступно 900: первое решение (500) проходит, второе дало бы 1000
        assert res.status == OUTCOME_BUDGET and res.steps == 1 and tokens == 500

    def test_max_steps(self):
        async def scenario():
            tool = FakeTool("t")
            cancels, _, ex, cps = make_world({"t": tool})
            res = await run_agent(make_ctx(), "j", ScriptPolicy([call("t")]), ex, cps, cancels, clock=now,
                                  max_steps=3)
            return res, tool.calls

        res, calls = run_virtual(scenario())
        assert res.status == OUTCOME_FAILED and res.reason == "max_steps" and calls == 3

    def test_tool_exception_propagates_and_keeps_pending(self):
        async def scenario():
            tool = FakeTool("t")
            tool.fail_with = RuntimeError("boom")
            cancels, _, ex, cps = make_world({"t": tool})
            with pytest.raises(RuntimeError):
                await run_agent(make_ctx(), "j", ScriptPolicy([call("t")]), ex, cps, cancels, clock=now)
            return cps.load("j")

        state = run_virtual(scenario())
        assert state["pending"]["name"] == "t" and state["step"] == 0


def _worker_kwargs(tools, policy, *, checkpoints=None, world=None):
    cancels, ledger, executor, cps = world or make_world(tools, checkpoints=checkpoints)
    return dict(policy_factory=lambda ctx, req: policy, executor=executor, checkpoints=cps, cancels=cancels,
                clock=now), cancels, ledger


@pytest.mark.unit
class TestWorker:
    def test_empty_queue(self):
        async def scenario():
            kw, _, _ = _worker_kwargs({}, ScriptPolicy([done()]))
            return await process_next(FakeQueue(now), "w1", **kw)

        assert run_virtual(scenario()) is None

    def test_success_acks_with_result(self):
        async def scenario():
            q = FakeQueue(now)
            job = submit_job(q, make_ctx(), {"task": "x"}, now=now()).job
            kw, _, _ = _worker_kwargs({"t": FakeTool("t", duration_s=5.0)}, ScriptPolicy([call("t"), done("Сводка")]))
            out = await process_next(q, "w1", **kw)
            return out, q.get(job.job_id)

        out, job = run_virtual(scenario())
        assert out.status == OUTCOME_DONE and out.answer == "Сводка"
        assert job.status is JobStatus.SUCCEEDED
        assert job.result == {"status": "done", "answer": "Сводка", "steps": 1}

    def test_policy_receives_request(self):
        async def scenario():
            q = FakeQueue(now)
            submit_job(q, make_ctx(), {"task": "x"}, now=now())
            seen = {}

            def factory(ctx, req):
                seen["ctx"], seen["req"] = ctx, dict(req)
                return ScriptPolicy([done()])

            cancels, _, ex, cps = make_world({})
            await process_next(q, "w1", policy_factory=factory, executor=ex, checkpoints=cps, cancels=cancels,
                               clock=now)
            return seen

        seen = run_virtual(scenario())
        assert seen["req"] == {"task": "x"} and seen["ctx"] == make_ctx()

    def test_cancelled_job_is_closed_by_worker(self):
        async def scenario():
            q = FakeQueue(now)
            job = submit_job(q, make_ctx(), {}, now=now(), job_class=JOB_CLASS_INTERACTIVE).job
            tool = FakeTool("slow", duration_s=300.0)
            kw, cancels, _ = _worker_kwargs({"slow": tool}, ScriptPolicy([call("slow")]))
            asyncio.get_running_loop().call_later(10.0, handle_disconnect, q, cancels, job.job_id)
            out = await process_next(q, "w1", **kw)
            return out, q.get(job.job_id), tool.cancelled, now()

        out, job, cancelled, t = run_virtual(scenario())
        assert out.status == OUTCOME_CANCELLED and cancelled == 1 and t == 10.0
        assert job.status is JobStatus.SUCCEEDED and job.result["status"] == "cancelled"

    def test_deadline_expires_job(self):
        async def scenario():
            q = FakeQueue(now)
            job = submit_job(q, make_ctx(deadline_at=60.0), {}, now=now()).job
            kw, _, _ = _worker_kwargs({"slow": FakeTool("slow", duration_s=100.0)}, ScriptPolicy([call("slow")]))
            out = await process_next(q, "w1", **kw)
            return out, q.get(job.job_id)

        out, job = run_virtual(scenario())
        assert out.status == OUTCOME_DEADLINE and job.status is JobStatus.EXPIRED

    def test_budget_goes_to_dead_letter(self):
        async def scenario():
            q = FakeQueue(now)
            ctx = make_ctx(tokens_budget=100)
            job = submit_job(q, ctx, {}, now=now()).job
            kw, _, _ = _worker_kwargs({}, ScriptPolicy([Decision(final="x", tokens=500)]))
            out = await process_next(q, "w1", **kw)
            return out, q.get(job.job_id)

        out, job = run_virtual(scenario())
        assert out.status == OUTCOME_BUDGET and job.status is JobStatus.DEAD and job.error == "budget"

    def test_tool_error_requeues_and_next_attempt_resumes(self):
        async def scenario():
            q = FakeQueue(now)
            job = submit_job(q, make_ctx(), {}, now=now()).job
            jira = FakeTool("jira", side_effect=True, duration_s=1.0, result={"id": "LEG-1"})
            jira.fail_with = RuntimeError("503")
            policy = ScriptPolicy([call("jira", title="A"), done("ok")])
            kw, _, ledger = _worker_kwargs({"jira": jira}, policy)
            first = await process_next(q, "w1", **kw)
            status_after_first = q.get(job.job_id).status
            jira.fail_with = None
            second = await process_next(q, "w2", **kw)
            return first, status_after_first, second, q.get(job.job_id), jira.calls, policy.calls

        first, status1, second, job, jira_calls, policy_calls = run_virtual(scenario())
        assert first.status == OUTCOME_FAILED and "503" in first.error and status1 is JobStatus.QUEUED
        assert second.status == OUTCOME_DONE and second.answer == "ok"
        assert job.attempts == 2 and jira_calls == 2
        assert policy_calls == 2     # решение о вызове Jira не принималось заново, спросили только про финал

    def test_heartbeat_keeps_lease_during_long_tool(self):
        async def scenario():
            q = FakeQueue(now, visibility_timeout_s=30.0)
            job = submit_job(q, make_ctx(), {}, now=now()).job
            kw, _, _ = _worker_kwargs({"slow": FakeTool("slow", duration_s=100.0)}, ScriptPolicy([call("slow"), done()]))
            out = await process_next(q, "w1", heartbeat_s=10.0, **kw)
            return out, q.get(job.job_id).attempts

        out, attempts = run_virtual(scenario())
        assert out.status == OUTCOME_DONE and attempts == 1

    def test_stale_worker_cannot_ack(self):
        async def scenario():
            q = FakeQueue(now, visibility_timeout_s=30.0)
            job = submit_job(q, make_ctx(), {}, now=now()).job
            kw, _, _ = _worker_kwargs({"slow": FakeTool("slow", duration_s=45.0)}, ScriptPolicy([call("slow"), done()]))
            out = await process_next(q, "w1", heartbeat_s=1000.0, **kw)   # heartbeat не успевает
            return out, q.get(job.job_id).status

        out, status = run_virtual(scenario())
        assert out.status == OUTCOME_LEASE_LOST and status is JobStatus.QUEUED

    def test_crash_is_not_swallowed_and_lease_is_not_released(self):
        async def scenario():
            q = FakeQueue(now)
            job = submit_job(q, make_ctx(), {}, now=now()).job
            jira = FakeJira(dedup=False, crash_after_create_once=True)
            kw, _, _ = _worker_kwargs({"jira_create": jira}, ScriptPolicy([call("jira_create", title="A"), done()]))
            with pytest.raises(SimulatedCrash):
                await process_next(q, "w1", **kw)
            await asyncio.sleep(0)
            leftovers = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
            return q.get(job.job_id).status, len(leftovers)

        assert run_virtual(scenario()) == (JobStatus.RUNNING, 0)


# ---- сквозные сценарии: пользователь ушёл, воркер перезапустился ----------------------------------------------------
STEPS = [
    call("read_contracts", count=40),
    call("jira_create", title="Юристам: проверить 40 договоров"),
    call("read_contracts", count=1),
    done("Сводка по 40 договорам, задача LEG-1"),
]


async def _restart_scenario(queue_factory, *, jira: FakeJira, crash_on_save: int | None, user_leaves: str,
                            leave_at_s: float = 10.0):
    """Воркер-1 падает, воркер-2 (тот же durable-state) подбирает задачу после истечения lease."""
    q = queue_factory(now)
    cancels = CancelRegistry()
    ledger = EffectLedger()
    cps = CrashingCheckpoints(crash_on_save)
    read = FakeTool("read_contracts", duration_s=20.0, result={"docs": 40})
    tools = {"read_contracts": read, "jira_create": jira}
    executor = ToolExecutor(tools, ledger, cancels, clock=now)
    job_class = JOB_CLASS_BATCH if user_leaves == "batch" else JOB_CLASS_INTERACTIVE
    ctx = make_ctx(started_at=now(), deadline_at=now() + 900.0)
    job = submit_job(q, ctx, {"task": "summary"}, now=now(), job_class=job_class).job
    kwargs = dict(policy_factory=lambda c, r: ScriptPolicy(STEPS), executor=executor, checkpoints=cps,
                  cancels=cancels, clock=now)

    async def worker1():
        return await process_next(q, "worker-1", **kwargs)

    task1 = asyncio.ensure_future(worker1())
    await asyncio.sleep(leave_at_s)                 # воркер работает
    verdict = handle_disconnect(q, cancels, job.job_id)   # пользователь закрыл вкладку
    try:
        await task1
    except SimulatedCrash:
        pass
    crashed_at = now()
    cps.crash_on_save = None
    await asyncio.sleep(31.0)                       # lease воркера-1 истёк
    out2 = await process_next(q, "worker-2", **kwargs)
    return dict(job=q.get(job.job_id), out=out2, verdict=verdict, read=read, jira=jira, ledger=ledger,
                cps=cps, cancels=cancels, crashed_at=crashed_at)


def _fake_queue(clock):
    return FakeQueue(clock, visibility_timeout_s=30.0)


def _real_queue(clock):
    probe = JobQueue(clock=clock)
    if probe.enqueue({"probe": 1}) is None:
        pytest.skip("JobQueue из app/scaling/job_queue.py ещё не реализован (задание 2.2 курса 10)")
    return JobQueue(clock=clock, visibility_timeout_s=30.0, max_attempts=5)


@pytest.mark.unit
class TestRestartScenario:
    """Сюжет урока. Сохранения checkpoint: 1 - pending шага 0; 2 - итог шага 0; 3 - pending шага 1 (Jira);
    4 - итог шага 1. Падение на 4-м сохранении = Jira уже создана, а запомнить это процесс не успел."""

    @pytest.mark.parametrize("queue_factory", [_fake_queue, _real_queue], ids=["fake_queue", "job_queue_course10"])
    def test_batch_job_survives_user_leaving_and_worker_restart(self, queue_factory):
        jira = FakeJira(dedup=False)

        async def scenario():
            return await _restart_scenario(queue_factory, jira=jira, crash_on_save=4, user_leaves="batch")

        r = run_virtual(scenario())
        assert r["verdict"] == CANCEL_KEPT
        assert len(jira.issues) == 1                                    # ровно одна задача в Jira
        assert r["out"].status == OUTCOME_DONE and r["out"].answer.endswith("LEG-1")
        assert r["job"].status is JobStatus.SUCCEEDED and r["job"].attempts == 2
        assert r["read"].calls == 2          # шаг 0 из checkpoint повторно не выполнялся: 1 (шаг 0) + 1 (шаг 2)
        assert r["out"].answer == "Сводка по 40 договорам, задача LEG-1"

    def test_crash_before_ledger_record_relies_on_key_at_the_tool(self):
        jira = FakeJira(dedup=True, crash_after_create_once=True)

        async def scenario():
            return await _restart_scenario(_fake_queue, jira=jira, crash_on_save=None, user_leaves="batch")

        r = run_virtual(scenario())
        assert len(jira.issues) == 1                      # Jira получила тот же ключ и вернула ту же задачу
        assert r["out"].status == OUTCOME_DONE and r["job"].attempts == 2

    def test_without_keys_restart_duplicates_issue(self):
        """Контрольный: инструмент без дедупликации, а падение до записи в журнал. Журнал бессилен."""
        jira = FakeJira(dedup=False, crash_after_create_once=True)

        async def scenario():
            return await _restart_scenario(_fake_queue, jira=jira, crash_on_save=None, user_leaves="batch")

        run_virtual(scenario())
        assert len(jira.issues) == 2     # именно поэтому ключ нужно передавать ВО ВНЕШНЮЮ систему

    def test_interactive_job_stops_when_user_leaves_and_restart_does_not_resume_it(self):
        jira = FakeJira(dedup=False)

        async def scenario():
            # воркер-1 падает на 2-м сохранении (t=20), пользователь уходит позже (t=25) - воркер уже мёртв
            return await _restart_scenario(_fake_queue, jira=jira, crash_on_save=2, user_leaves="interactive",
                                           leave_at_s=25.0)

        r = run_virtual(scenario())
        assert r["verdict"] == CANCEL_SIGNALLED
        assert len(jira.issues) == 0               # ни одной лишней задачи
        assert r["out"].status == OUTCOME_CANCELLED
        assert r["job"].status is JobStatus.SUCCEEDED and r["job"].result["status"] == "cancelled"
        assert r["read"].calls == 1                # после рестарта инструменты не запускались
        assert r["jira"].calls_started == 0

    def test_interactive_job_cancel_reaches_tool_of_live_worker(self):
        jira = FakeJira(dedup=False)

        async def scenario():
            return await _restart_scenario(_fake_queue, jira=jira, crash_on_save=None, user_leaves="interactive",
                                           leave_at_s=10.0)

        r = run_virtual(scenario())
        assert r["read"].cancelled == 1            # отмена дошла до инструмента первого воркера
        assert r["read"].calls == 1 and len(jira.issues) == 0
        assert r["job"].status is JobStatus.SUCCEEDED and r["job"].result["status"] == "cancelled"
        assert r["out"] is None                    # воркер-2 нечего брать: задача закрыта первым воркером


@pytest.mark.integration
class TestIntegration:
    def test_with_real_stores(self):
        pytest.skip("Нужны реальные Redis/PostgreSQL для очереди и журнала: запускать вручную")
