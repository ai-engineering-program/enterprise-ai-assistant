from __future__ import annotations

import asyncio

import pytest

from app.agents.durable import (
    IDEMPOTENCY_KEY_FIELD,
    KIND_ACTIVITY_COMPLETED,
    KIND_ACTIVITY_SCHEDULED,
    KIND_MARKER,
    KIND_SIGNAL_CONSUMED,
    KIND_SIGNAL_RECEIVED,
    KIND_TIMER_FIRED,
    KIND_TIMER_STARTED,
    KIND_WORKFLOW_COMPLETED,
    KIND_WORKFLOW_FAILED,
    KIND_WORKFLOW_STARTED,
    STATUS_COMPLETED,
    STATUS_FAILED,
    STATUS_WAITING,
    ActivityError,
    DurableExecutor,
    EventJournal,
    HistoryConflictError,
    HistoryEvent,
    InMemoryHistoryStore,
    NondeterminismError,
    UnknownWorkflowError,
    WorkflowAlreadyStartedError,
    WorkflowClosedError,
    WorkflowContext,
)


class Clock:
    """Инъецируемые часы: время двигает только тест, реального ожидания нет."""

    def __init__(self, now: float = 1000.0):
        self.now = now
        self.calls = 0

    def __call__(self) -> float:
        self.calls += 1
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class SimulatedCrash(BaseException):
    """Смерть процесса посреди activity: не Exception, поэтому исполнитель её не перехватывает."""


class World:
    """Общие счётчики вызовов: переживают «перезапуск» исполнителя, как внешние системы переживают сервис."""

    def __init__(self):
        self.calls: dict[str, int] = {}
        self.keys: list[str] = []
        self.crash_in: str | None = None

    def count(self, name: str) -> int:
        return self.calls.get(name, 0)

    def _hit(self, name: str) -> None:
        self.calls[name] = self.calls.get(name, 0) + 1
        if self.crash_in == name:
            raise SimulatedCrash(name)

    def activities(self):
        def llm_classify(payload):
            self._hit("llm_classify")
            return {"category": "onboarding", "tags": ("kyc", "docs")}

        async def llm_draft(payload):
            self._hit("llm_draft")
            return {"text": f"Добро пожаловать, {payload['customer']}"}

        def create_account(payload):
            self.keys.append(payload[IDEMPOTENCY_KEY_FIELD])
            self._hit("create_account")
            return {"id": "acc-1"}

        def flaky(payload):
            self._hit("flaky")
            raise ValueError("boom")

        def mutating(payload):
            self._hit("mutating")
            payload["customer"] = "изменено"
            return {"ok": True}

        return {
            "llm_classify": llm_classify,
            "llm_draft": llm_draft,
            "create_account": create_account,
            "flaky": flaky,
            "mutating": mutating,
        }


async def onboarding(ctx, inp):
    kind = await ctx.activity("llm_classify", {"text": inp["request"]})
    signed = await ctx.wait_signal("documents_signed")
    await ctx.timer("security_review", 3600)
    draft = await ctx.activity("llm_draft", {"customer": inp["customer"], "kind": kind["category"]})
    acc = await ctx.activity("create_account", {"customer": inp["customer"]})
    return {"category": kind["category"], "signed_by": signed["by"], "account": acc["id"], "draft": draft["text"]}


ONBOARDING_INPUT = {"request": "Открыть счёт для ООО Ромашка", "customer": "Ромашка"}


def make_executor(store, world, clock, workflows=None):
    return DurableExecutor(store, workflows or {"onboarding": onboarding}, world.activities(), clock=clock)


def run(coro):
    return asyncio.run(coro)


def kinds(executor, workflow_id):
    return [e.kind for e in executor.history(workflow_id)]


# --- Упражнение 1: хранилище и журнал ---------------------------------------------------------------------------


@pytest.mark.unit
class TestHistoryStore:
    def test_append_and_load_roundtrip(self):
        store = InMemoryHistoryStore()
        e1 = HistoryEvent(1, "a", "x", {"v": 1}, 10.0)
        e2 = HistoryEvent(2, "b", "", {}, 11.0)
        store.append("wf", e1)
        store.append("wf", e2)
        assert store.load("wf") == [e1, e2]

    def test_unknown_workflow_is_empty(self):
        assert InMemoryHistoryStore().load("nope") == []

    def test_load_returns_new_list(self):
        store = InMemoryHistoryStore()
        store.append("wf", HistoryEvent(1, "a"))
        loaded = store.load("wf")
        loaded.clear()
        assert len(store.load("wf")) == 1

    def test_wrong_seq_is_conflict_and_writes_nothing(self):
        store = InMemoryHistoryStore()
        store.append("wf", HistoryEvent(1, "a"))
        with pytest.raises(HistoryConflictError):
            store.append("wf", HistoryEvent(1, "dup"))
        with pytest.raises(HistoryConflictError):
            store.append("wf", HistoryEvent(3, "gap"))
        with pytest.raises(HistoryConflictError):
            store.append("other", HistoryEvent(2, "x"))
        assert [e.kind for e in store.load("wf")] == ["a"]
        assert store.load("other") == []

    def test_non_json_data_rejected_without_change(self):
        store = InMemoryHistoryStore()
        with pytest.raises(TypeError):
            store.append("wf", HistoryEvent(1, "a", data={"obj": object()}))
        assert store.load("wf") == []
        store.append("wf", HistoryEvent(1, "a"))

    def test_data_goes_through_json(self):
        store = InMemoryHistoryStore()
        store.append("wf", HistoryEvent(1, "a", data={"pair": (1, 2), "текст": "да"}))
        assert store.load("wf")[0].data == {"pair": [1, 2], "текст": "да"}

    def test_workflow_ids_in_first_write_order(self):
        store = InMemoryHistoryStore()
        store.append("b", HistoryEvent(1, "x"))
        store.append("a", HistoryEvent(1, "x"))
        store.append("b", HistoryEvent(2, "x"))
        assert store.workflow_ids() == ["b", "a"]

    def test_workflows_are_isolated(self):
        store = InMemoryHistoryStore()
        store.append("a", HistoryEvent(1, "x"))
        store.append("b", HistoryEvent(1, "y"))
        assert [e.kind for e in store.load("a")] == ["x"]
        assert [e.kind for e in store.load("b")] == ["y"]


@pytest.mark.unit
class TestEventJournal:
    def test_append_assigns_seq_and_time(self):
        clock = Clock(5.0)
        journal = EventJournal(InMemoryHistoryStore(), "wf", clock=clock)
        e1 = journal.append("saga_step", "book_hotel", {"id": 7})
        clock.advance(2)
        e2 = journal.append("saga_step", "book_taxi")
        assert (e1.seq, e1.at, e1.kind, e1.name, dict(e1.data)) == (1, 5.0, "saga_step", "book_hotel", {"id": 7})
        assert (e2.seq, e2.at, dict(e2.data)) == (2, 7.0, {})
        assert clock.calls == 2

    def test_append_copies_data(self):
        journal = EventJournal(InMemoryHistoryStore(), "wf", clock=Clock())
        data = {"k": 1}
        event = journal.append("x", data=data)
        data["k"] = 2
        assert journal.history()[0].data == {"k": 1}
        assert event.data == {"k": 1}

    @pytest.mark.parametrize("kind", ["", None, 5])
    def test_bad_kind(self, kind):
        journal = EventJournal(InMemoryHistoryStore(), "wf", clock=Clock())
        with pytest.raises(ValueError):
            journal.append(kind)
        assert len(journal) == 0

    def test_history_events_of_and_len(self):
        journal = EventJournal(InMemoryHistoryStore(), "wf", clock=Clock())
        journal.append("comp", "a")
        journal.append("other", "a")
        journal.append("comp", "b")
        assert [e.seq for e in journal.history()] == [1, 2, 3]
        assert [e.name for e in journal.events_of("comp")] == ["a", "b"]
        assert [e.seq for e in journal.events_of("comp", "b")] == [3]
        assert journal.events_of("missing") == []
        assert len(journal) == 3
        assert isinstance(journal.history(), tuple)

    def test_two_journals_share_store(self):
        store = InMemoryHistoryStore()
        EventJournal(store, "wf", clock=Clock()).append("x")
        second = EventJournal(store, "wf", clock=Clock())
        assert second.append("y").seq == 2


# --- Упражнение 2: исполнитель, replay, таймеры, сигналы --------------------------------------------------------


@pytest.mark.unit
class TestStartAndWait:
    def test_runs_until_first_wait(self):
        world, clock, store = World(), Clock(), InMemoryHistoryStore()
        ex = make_executor(store, world, clock)
        out = run(ex.start("wf-1", "onboarding", ONBOARDING_INPUT))
        assert out.status == STATUS_WAITING
        assert out.waiting_for == "signal:documents_signed"
        assert (out.activities_executed, out.activities_replayed) == (1, 0)
        assert world.count("llm_classify") == 1
        assert kinds(ex, "wf-1") == [KIND_WORKFLOW_STARTED, KIND_ACTIVITY_SCHEDULED, KIND_ACTIVITY_COMPLETED]
        started = ex.history("wf-1")[0]
        assert started.name == "onboarding" and started.data["input"] == ONBOARDING_INPUT

    def test_scheduled_event_has_payload_and_key(self):
        world, clock = World(), Clock()
        ex = make_executor(InMemoryHistoryStore(), world, clock)
        run(ex.start("wf-1", "onboarding", ONBOARDING_INPUT))
        scheduled = ex.history("wf-1")[1]
        assert scheduled.name == "llm_classify"
        assert scheduled.data["command"] == 0
        assert scheduled.data["payload"] == {"text": ONBOARDING_INPUT["request"]}
        assert scheduled.data["idempotency_key"] == "wf-1:0"

    def test_start_errors(self):
        world, clock = World(), Clock()
        ex = make_executor(InMemoryHistoryStore(), world, clock)
        with pytest.raises(UnknownWorkflowError):
            run(ex.start("wf-1", "no_such_type"))
        run(ex.start("wf-1", "onboarding", ONBOARDING_INPUT))
        with pytest.raises(WorkflowAlreadyStartedError):
            run(ex.start("wf-1", "onboarding", ONBOARDING_INPUT))
        with pytest.raises(UnknownWorkflowError):
            run(ex.resume("ghost"))
        with pytest.raises(UnknownWorkflowError):
            ex.signal("ghost", "x")

    def test_resume_without_changes_is_pure_replay(self):
        world, clock = World(), Clock()
        ex = make_executor(InMemoryHistoryStore(), world, clock)
        run(ex.start("wf-1", "onboarding", ONBOARDING_INPUT))
        before = ex.history("wf-1")
        for _ in range(3):
            out = run(ex.resume("wf-1"))
            assert out.status == STATUS_WAITING
            assert (out.activities_executed, out.activities_replayed) == (0, 1)
        assert ex.history("wf-1") == before
        assert world.count("llm_classify") == 1


@pytest.mark.unit
class TestRestartWithoutRepeatedLLMCalls:
    def test_full_process_across_restarts(self):
        world, clock, store = World(), Clock(), InMemoryHistoryStore()

        # Процесс 1: стартовали, дошли до ожидания подписи.
        ex1 = make_executor(store, world, clock)
        run(ex1.start("wf-1", "onboarding", ONBOARDING_INPUT))
        ex1.signal("wf-1", "documents_signed", {"by": "Иванов"})

        # Процесс 2 (релиз, перезапуск): новый исполнитель над тем же хранилищем. Дошли до таймера.
        ex2 = make_executor(store, world, clock)
        out = run(ex2.resume("wf-1"))
        assert out.status == STATUS_WAITING and out.waiting_for == "timer:security_review"
        assert out.wake_at == 1000.0 + 3600
        assert world.count("llm_classify") == 1

        # Процесс 3: прошло время проверки службой безопасности (часы сдвинули, никто не ждал).
        clock.advance(3600)
        ex3 = make_executor(store, world, clock)
        out = run(ex3.resume("wf-1"))

        assert out.status == STATUS_COMPLETED
        assert out.result == {
            "category": "onboarding",
            "signed_by": "Иванов",
            "account": "acc-1",
            "draft": "Добро пожаловать, Ромашка",
        }
        assert (out.activities_executed, out.activities_replayed) == (2, 1)
        # Главное: каждая activity выполнена ровно один раз за всё время жизни процесса.
        assert world.calls == {"llm_classify": 1, "llm_draft": 1, "create_account": 1}
        assert kinds(ex3, "wf-1")[-1] == KIND_WORKFLOW_COMPLETED

    def test_replayed_result_equals_live_result(self):
        world, clock = World(), Clock()
        seen = []

        async def wf(ctx, inp):
            seen.append(await ctx.activity("llm_classify", {}))
            await ctx.wait_signal("go")
            return None

        ex = make_executor(InMemoryHistoryStore(), world, clock, {"wf": wf})
        run(ex.start("w", "wf"))
        run(ex.resume("w"))
        assert seen[0] == seen[1] == {"category": "onboarding", "tags": ["kyc", "docs"]}

    def test_completed_workflow_is_not_rerun(self):
        world, clock = World(), Clock()
        invocations = []

        async def wf(ctx, inp):
            invocations.append(1)
            return await ctx.activity("llm_classify", {})

        ex = make_executor(InMemoryHistoryStore(), world, clock, {"wf": wf})
        first = run(ex.start("w", "wf"))
        again = run(ex.resume("w"))
        assert first.status == again.status == STATUS_COMPLETED
        assert again.result == first.result
        assert (again.activities_executed, again.activities_replayed) == (0, 0)
        assert len(invocations) == 1
        with pytest.raises(WorkflowClosedError):
            ex.signal("w", "late")


@pytest.mark.unit
class TestTimers:
    def test_fire_at_is_recorded_once(self):
        world, clock, store = World(), Clock(1000.0), InMemoryHistoryStore()
        ex = make_executor(store, world, clock)
        run(ex.start("wf-1", "onboarding", ONBOARDING_INPUT))
        ex.signal("wf-1", "documents_signed", {"by": "Иванов"})
        first = run(ex.resume("wf-1"))
        clock.advance(3599)
        second = run(ex.resume("wf-1"))
        assert first.status == second.status == STATUS_WAITING
        assert first.wake_at == second.wake_at == 4600.0
        assert kinds(ex, "wf-1").count(KIND_TIMER_STARTED) == 1
        assert KIND_TIMER_FIRED not in kinds(ex, "wf-1")
        clock.advance(1)
        done = run(ex.resume("wf-1"))
        assert done.status == STATUS_COMPLETED
        assert kinds(ex, "wf-1").count(KIND_TIMER_STARTED) == 1
        assert kinds(ex, "wf-1").count(KIND_TIMER_FIRED) == 1

    def test_zero_timer_fires_immediately(self):
        clock = Clock()

        async def wf(ctx, inp):
            await ctx.timer("noop", 0)
            return "ok"

        ex = make_executor(InMemoryHistoryStore(), World(), clock, {"wf": wf})
        assert run(ex.start("w", "wf")).result == "ok"

    def test_negative_timer_rejected(self):
        journal = EventJournal(InMemoryHistoryStore(), "w", clock=Clock())
        ctx = WorkflowContext(journal, {}, (), clock=Clock())
        with pytest.raises(ValueError):
            run(ctx.timer("t", -1))
        assert len(journal) == 0


@pytest.mark.unit
class TestSignals:
    def test_signal_arrives_while_timer_pending_is_buffered(self):
        clock = Clock()

        async def wf(ctx, inp):
            await ctx.timer("cooldown", 60)
            return await ctx.wait_signal("approve")

        ex = make_executor(InMemoryHistoryStore(), World(), clock, {"wf": wf})
        assert run(ex.start("w", "wf")).waiting_for == "timer:cooldown"
        ex.signal("w", "approve", {"by": "boss"})
        assert run(ex.resume("w")).status == STATUS_WAITING  # таймер ещё не сработал
        clock.advance(60)
        out = run(ex.resume("w"))
        assert out.status == STATUS_COMPLETED and out.result == {"by": "boss"}

    def test_fifo_per_name_and_other_names_untouched(self):
        async def wf(ctx, inp):
            a = await ctx.wait_signal("approve")
            b = await ctx.wait_signal("approve")
            return [a, b]

        ex = make_executor(InMemoryHistoryStore(), World(), Clock(), {"wf": wf})
        run(ex.start("w", "wf"))
        ex.signal("w", "approve", 1)
        ex.signal("w", "noise", "x")
        assert run(ex.resume("w")).status == STATUS_WAITING
        ex.signal("w", "approve", 2)
        out = run(ex.resume("w"))
        assert out.result == [1, 2]
        consumed = [e for e in ex.history("w") if e.kind == KIND_SIGNAL_CONSUMED]
        assert len(consumed) == 2 and consumed[0].data["received_seq"] != consumed[1].data["received_seq"]
        received = [e for e in ex.history("w") if e.kind == KIND_SIGNAL_RECEIVED]
        assert [e.name for e in received] == ["approve", "noise", "approve"]

    def test_signal_does_not_run_workflow_code(self):
        invocations = []

        async def wf(ctx, inp):
            invocations.append(1)
            return await ctx.wait_signal("go")

        ex = make_executor(InMemoryHistoryStore(), World(), Clock(), {"wf": wf})
        run(ex.start("w", "wf"))
        event = ex.signal("w", "go", {"t": (1, 2)})
        assert event.kind == KIND_SIGNAL_RECEIVED and event.data["payload"] == {"t": [1, 2]}
        assert len(invocations) == 1

    def test_suspension_is_not_swallowed_by_except_exception(self):
        async def wf(ctx, inp):
            try:
                return await ctx.wait_signal("go")
            except Exception:
                return "swallowed"

        ex = make_executor(InMemoryHistoryStore(), World(), Clock(), {"wf": wf})
        out = run(ex.start("w", "wf"))
        assert out.status == STATUS_WAITING and out.waiting_for == "signal:go"


@pytest.mark.unit
class TestActivities:
    def test_failure_is_recorded_and_replayed(self):
        world, clock, store = World(), Clock(), InMemoryHistoryStore()

        async def wf(ctx, inp):
            try:
                await ctx.activity("flaky", {})
            except ActivityError as exc:
                seen = exc.error
            await ctx.wait_signal("go")
            return seen

        ex1 = make_executor(store, world, clock, {"wf": wf})
        run(ex1.start("w", "wf"))
        ex1.signal("w", "go")
        out = run(make_executor(store, world, clock, {"wf": wf}).resume("w"))
        assert out.status == STATUS_COMPLETED and out.result == "ValueError: boom"
        assert world.count("flaky") == 1

    def test_uncaught_failure_fails_workflow(self):
        world, clock = World(), Clock()

        async def wf(ctx, inp):
            await ctx.activity("flaky", {})

        ex = make_executor(InMemoryHistoryStore(), world, clock, {"wf": wf})
        out = run(ex.start("w", "wf"))
        assert out.status == STATUS_FAILED and "boom" in out.error and out.done
        assert kinds(ex, "w")[-1] == KIND_WORKFLOW_FAILED
        again = run(ex.resume("w"))
        assert again.status == STATUS_FAILED and again.error == out.error
        assert world.count("flaky") == 1

    def test_unknown_activity_is_workflow_failure_without_schedule(self):
        async def wf(ctx, inp):
            await ctx.activity("nope", {})

        ex = make_executor(InMemoryHistoryStore(), World(), Clock(), {"wf": wf})
        out = run(ex.start("w", "wf"))
        assert out.status == STATUS_FAILED
        assert KIND_ACTIVITY_SCHEDULED not in kinds(ex, "w")

    def test_crash_between_schedule_and_result_reexecutes_with_same_key(self):
        world, clock, store = World(), Clock(), InMemoryHistoryStore()

        async def wf(ctx, inp):
            await ctx.activity("llm_classify", {})
            return await ctx.activity("create_account", {"customer": "X"})

        ex1 = make_executor(store, world, clock, {"wf": wf})
        world.crash_in = "create_account"
        with pytest.raises(SimulatedCrash):
            run(ex1.start("w", "wf"))
        assert kinds(ex1, "w")[-1] == KIND_ACTIVITY_SCHEDULED

        world.crash_in = None
        ex2 = make_executor(store, world, clock, {"wf": wf})
        out = run(ex2.resume("w"))
        assert out.status == STATUS_COMPLETED
        # at-least-once: внешний вызов мог состояться дважды, но ключ идемпотентности один и тот же
        assert world.count("create_account") == 2
        assert world.keys == ["w:1", "w:1"]
        assert world.count("llm_classify") == 1
        assert kinds(ex2, "w").count(KIND_ACTIVITY_SCHEDULED) == 2  # classify + create_account, без дубля

    def test_activity_cannot_mutate_recorded_payload(self):
        world, clock = World(), Clock()

        async def wf(ctx, inp):
            payload = {"customer": "Ромашка"}
            await ctx.activity("mutating", payload)
            return payload

        ex = make_executor(InMemoryHistoryStore(), world, clock, {"wf": wf})
        out = run(ex.start("w", "wf"))
        assert out.result == {"customer": "Ромашка"}
        assert ex.history("w")[1].data["payload"] == {"customer": "Ромашка"}


@pytest.mark.unit
class TestDeterminism:
    def test_changed_code_is_detected(self):
        world, clock, store = World(), Clock(), InMemoryHistoryStore()

        async def v1(ctx, inp):
            await ctx.activity("llm_classify", {})
            return await ctx.wait_signal("go")

        async def v2(ctx, inp):
            await ctx.activity("llm_draft", {"customer": "X"})  # другой первый шаг
            return await ctx.wait_signal("go")

        run(make_executor(store, world, clock, {"wf": v1}).start("w", "wf"))
        with pytest.raises(NondeterminismError):
            run(make_executor(store, world, clock, {"wf": v2}).resume("w"))
        assert world.count("llm_draft") == 0

    def test_different_command_kind_is_detected(self):
        world, clock, store = World(), Clock(), InMemoryHistoryStore()

        async def v1(ctx, inp):
            await ctx.timer("pause", 10)

        async def v2(ctx, inp):
            await ctx.wait_signal("pause")

        run(make_executor(store, world, clock, {"wf": v1}).start("w", "wf"))
        with pytest.raises(NondeterminismError):
            run(make_executor(store, world, clock, {"wf": v2}).resume("w"))

    def test_appending_new_steps_at_the_end_is_allowed(self):
        world, clock, store = World(), Clock(), InMemoryHistoryStore()

        async def v1(ctx, inp):
            await ctx.activity("llm_classify", {})
            await ctx.wait_signal("go")

        async def v2(ctx, inp):
            await ctx.activity("llm_classify", {})
            await ctx.wait_signal("go")
            return await ctx.activity("create_account", {"customer": "X"})

        ex1 = make_executor(store, world, clock, {"wf": v1})
        run(ex1.start("w", "wf"))
        ex1.signal("w", "go")
        out = run(make_executor(store, world, clock, {"wf": v2}).resume("w"))
        assert out.status == STATUS_COMPLETED and out.result == {"id": "acc-1"}


@pytest.mark.unit
class TestMarkersAndExtensibility:
    def test_record_is_replayed_not_duplicated(self):
        values = []

        async def wf(ctx, inp):
            values.append(await ctx.record("compensation_registered", {"undo": "cancel_hotel", "ids": (1, 2)}))
            await ctx.wait_signal("go")
            return "done"

        ex = make_executor(InMemoryHistoryStore(), World(), Clock(), {"wf": wf})
        run(ex.start("w", "wf"))
        run(ex.resume("w"))
        assert values[0] == values[1] == {"undo": "cancel_hotel", "ids": [1, 2]}
        markers = [e for e in ex.history("w") if e.kind == KIND_MARKER]
        assert len(markers) == 1 and markers[0].name == "compensation_registered"

    def test_context_exposes_journal(self):
        seen = {}

        async def wf(ctx, inp):
            await ctx.record("note", 1)
            seen["markers"] = [e.name for e in ctx.journal.events_of(KIND_MARKER)]
            seen["id"] = ctx.workflow_id
            return None

        ex = make_executor(InMemoryHistoryStore(), World(), Clock(), {"wf": wf})
        run(ex.start("w", "wf"))
        assert seen == {"markers": ["note"], "id": "w"}

    def test_foreign_events_in_journal_are_ignored_by_replay(self):
        world, clock = World(), Clock()
        ex = make_executor(InMemoryHistoryStore(), world, clock)
        run(ex.start("wf-1", "onboarding", ONBOARDING_INPUT))
        ex.journal("wf-1").append("saga_compensation", "cancel_hotel", {"order": 5})
        ex.signal("wf-1", "documents_signed", {"by": "Иванов"})
        out = run(ex.resume("wf-1"))
        assert out.waiting_for == "timer:security_review"
        assert world.count("llm_classify") == 1


@pytest.mark.integration
class TestRealLLM:
    def test_with_real_provider(self):
        pytest.skip("Требует ключ провайдера и сети — запускайте вручную")
