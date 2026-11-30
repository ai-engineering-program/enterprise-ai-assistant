from __future__ import annotations

import asyncio

import pytest

from app.agents.concurrency import (
    CAUSE_PARENT_FINISHED,
    KIND_PROVIDER,
    KIND_TENANT,
    KIND_TOOL,
    PRIORITIES,
    PRIORITY_BATCH,
    PRIORITY_INTERACTIVE,
    RUN_CANCELLED,
    RUN_COMPLETED,
    RUN_FAILED,
    RUN_QUEUED,
    RUN_RUNNING,
    BackpressureError,
    CancelInfo,
    DuplicateRunError,
    RunCancelledError,
    SagaCancelHook,
    Scheduler,
    SchedulerConfig,
    SlotPool,
    UnknownRunError,
    reserved_slots,
)
from app.agents.durable import DurableExecutor, InMemoryHistoryStore, WorkflowClosedError
from app.agents.saga import EFFECT_IRREVERSIBLE, SagaStep, make_saga_workflow

I, B = PRIORITY_INTERACTIVE, PRIORITY_BATCH


def run(coro):
    return asyncio.run(coro)


async def until(cond, limit: int = 500) -> None:
    """Отдаём управление циклу событий, пока условие не выполнится. Это не ожидание времени: sleep(0) только уступает ход."""
    for _ in range(limit):
        if cond():
            return
        await asyncio.sleep(0)
    raise AssertionError("condition was not reached")


async def spin(times: int = 30) -> None:
    for _ in range(times):
        await asyncio.sleep(0)


def make_scheduler(**kw) -> Scheduler:
    return Scheduler(SchedulerConfig(**kw))


class RecordingHook:
    def __init__(self, log: list, *, fail: bool = False, probe=None):
        self.log = log
        self.fail = fail
        self.probe = probe

    async def on_cancel(self, info: CancelInfo) -> None:
        self.log.append((info.run_id, info.reason, self.probe() if self.probe else None))
        if self.fail:
            raise RuntimeError("boom")


# --- Упражнение 1: пул слотов с приоритетами ---------------------------------------------------------------------


@pytest.mark.unit
class TestReservedSlots:
    def test_fraction_of_capacity(self):
        assert reserved_slots(8, 0.25) == 2
        assert reserved_slots(4, 0.25) == 1
        assert reserved_slots(10, 0.0) == 0

    def test_batch_always_keeps_at_least_one_slot(self):
        assert reserved_slots(1, 0.5) == 0
        assert reserved_slots(2, 0.99) == 1

    def test_invalid_arguments(self):
        with pytest.raises(ValueError):
            reserved_slots(0, 0.25)
        with pytest.raises(ValueError):
            reserved_slots(4, 1.0)
        with pytest.raises(ValueError):
            reserved_slots(4, -0.1)


@pytest.mark.unit
class TestSlotPool:
    def test_constructor_validation(self):
        with pytest.raises(ValueError):
            SlotPool("p", 0)
        with pytest.raises(ValueError):
            SlotPool("p", 2, reserved_for_interactive=2)
        assert PRIORITIES == (I, B)

    def test_acquire_up_to_capacity_then_wait(self):
        async def scenario():
            pool = SlotPool("p", 2)
            await pool.acquire(I)
            await pool.acquire(I)
            assert (pool.in_use, pool.available) == (2, 0)
            waiter = asyncio.create_task(pool.acquire(I))
            await until(lambda: pool.waiting(I) == 1)
            await spin()
            assert not waiter.done()
            pool.release(I)
            await waiter
            assert pool.in_use == 2 and pool.waiting() == 0

        run(scenario())

    def test_waiters_served_fifo_within_priority(self):
        async def scenario():
            pool = SlotPool("p", 1)
            await pool.acquire(B)
            order: list[str] = []

            async def waiter(name):
                await pool.acquire(B)
                order.append(name)

            tasks = []
            for name in ("a", "b", "c"):
                tasks.append(asyncio.create_task(waiter(name)))
                await until(lambda n=len(tasks): pool.waiting(B) == n)
            for _ in range(3):
                pool.release(B)
                await spin()
            await asyncio.gather(*tasks)
            assert order == ["a", "b", "c"]

        run(scenario())

    def test_interactive_overtakes_queued_batch(self):
        async def scenario():
            pool = SlotPool("p", 1)
            await pool.acquire(B)
            order: list[str] = []

            async def waiter(priority, name):
                await pool.acquire(priority)
                order.append(name)
                pool.release(priority)

            first = asyncio.create_task(waiter(B, "batch"))
            await until(lambda: pool.waiting(B) == 1)
            second = asyncio.create_task(waiter(I, "interactive"))
            await until(lambda: pool.waiting(I) == 1)
            pool.release(B)
            await asyncio.gather(first, second)
            assert order == ["interactive", "batch"]

        run(scenario())

    def test_batch_cannot_use_reserved_slots(self):
        async def scenario():
            pool = SlotPool("p", 4, reserved_for_interactive=1)
            for _ in range(3):
                await pool.acquire(B)
            waiter = asyncio.create_task(pool.acquire(B))
            await until(lambda: pool.waiting(B) == 1)
            await spin()
            assert pool.available == 1 and not waiter.done()   # свободный слот есть, но он резерв интерактива
            await asyncio.wait_for(pool.acquire(I), timeout=5)  # интерактивный получает его сразу
            assert pool.in_use_by(I) == 1 and pool.in_use_by(B) == 3
            pool.release(I)
            await spin()
            assert not waiter.done()
            pool.release(B)                                      # освободился пакетный слот: лимит пакета снова не исчерпан
            await waiter
            assert pool.in_use_by(B) == 3

        run(scenario())

    def test_batch_does_not_take_free_slot_while_interactive_waits(self):
        async def scenario():
            pool = SlotPool("p", 2, reserved_for_interactive=0)
            await pool.acquire(I)
            await pool.acquire(I)
            ia = asyncio.create_task(pool.acquire(I))
            await until(lambda: pool.waiting(I) == 1)
            ba = asyncio.create_task(pool.acquire(B))
            await until(lambda: pool.waiting(B) == 1)
            pool.release(I)
            await ia
            assert pool.in_use_by(I) == 2 and not ba.done()
            pool.release(I)
            await ba
            assert pool.in_use_by(B) == 1

        run(scenario())

    def test_pause_batch_blocks_new_batch_but_not_inflight_or_interactive(self):
        async def scenario():
            pool = SlotPool("p", 3)
            await pool.acquire(B)                     # прогон «в полёте»
            pool.pause_batch()
            assert pool.batch_paused
            waiter = asyncio.create_task(pool.acquire(B))
            await until(lambda: pool.waiting(B) == 1)
            await spin()
            assert pool.available == 2 and not waiter.done()
            await asyncio.wait_for(pool.acquire(I), timeout=5)
            assert pool.in_use_by(B) == 1             # уже выданный слот никто не отбирает
            pool.resume_batch()
            await waiter
            assert pool.in_use_by(B) == 2 and not pool.batch_paused

        run(scenario())

    def test_cancelled_waiter_leaves_queue(self):
        async def scenario():
            pool = SlotPool("p", 1)
            await pool.acquire(I)
            waiter = asyncio.create_task(pool.acquire(I))
            await until(lambda: pool.waiting(I) == 1)
            waiter.cancel()
            await asyncio.gather(waiter, return_exceptions=True)
            assert pool.waiting() == 0
            pool.release(I)
            assert pool.in_use == 0

        run(scenario())

    def test_slot_granted_to_cancelled_waiter_is_returned(self):
        async def scenario():
            pool = SlotPool("p", 1)
            await pool.acquire(I)
            waiter = asyncio.create_task(pool.acquire(I))
            await until(lambda: pool.waiting(I) == 1)
            pool.release(I)          # слот выдан ожидающему...
            waiter.cancel()          # ...но задачу отменили до того, как она проснулась
            await asyncio.gather(waiter, return_exceptions=True)
            assert pool.in_use == 0 and pool.waiting() == 0
            await asyncio.wait_for(pool.acquire(B), timeout=5)

        run(scenario())

    def test_cancelling_waiter_unblocks_the_next_one(self):
        async def scenario():
            pool = SlotPool("p", 2, reserved_for_interactive=1)
            await pool.acquire(B)
            first = asyncio.create_task(pool.acquire(B))   # упрётся в лимит пакета (1)
            await until(lambda: pool.waiting(B) == 1)
            pool.release(B)
            await first
            assert pool.in_use_by(B) == 1

        run(scenario())

    def test_release_without_slot_and_unknown_priority(self):
        async def scenario():
            pool = SlotPool("p", 1)
            with pytest.raises(ValueError):
                pool.release(I)
            with pytest.raises(ValueError):
                await pool.acquire("urgent")
            await pool.acquire(B)
            with pytest.raises(ValueError):
                pool.release(I)

        run(scenario())

    def test_slot_context_releases_on_error(self):
        async def scenario():
            pool = SlotPool("p", 1)
            with pytest.raises(KeyError):
                async with pool.slot(I):
                    assert pool.in_use == 1
                    raise KeyError("x")
            assert pool.in_use == 0

        run(scenario())

    def test_stats_snapshot(self):
        async def scenario():
            pool = SlotPool("p", 2, reserved_for_interactive=1)
            await pool.acquire(B)
            waiter = asyncio.create_task(pool.acquire(B))
            await until(lambda: pool.waiting(B) == 1)
            stats = pool.stats()
            assert (stats.capacity, stats.in_use, stats.in_use_batch, stats.waiting_batch) == (2, 1, 1, 1)
            waiter.cancel()
            await asyncio.gather(waiter, return_exceptions=True)

        run(scenario())


# --- Упражнение 2: планировщик, отмена, хуки ----------------------------------------------------------------------


@pytest.mark.unit
class TestLimitsAndAccounting:
    def test_tenant_limit_queues_extra_runs(self):
        async def scenario():
            s = make_scheduler(tenant_limits={"acme": 2})
            gate = asyncio.Event()
            started: list[int] = []

            def make(i):
                async def fn(ctx):
                    started.append(i)
                    await gate.wait()
                    return i

                return fn

            handles = [s.submit(make(i), run_id=f"r{i}", tenant="acme", priority=B) for i in range(3)]
            assert all(h.state == RUN_QUEUED for h in handles)
            await until(lambda: len(started) == 2)
            await spin()
            assert started == [0, 1]
            assert handles[2].state == RUN_QUEUED and handles[0].state == RUN_RUNNING
            assert [r.run_id for r in s.unfinished()] == ["r0", "r1", "r2"]
            assert [r.run_id for r in s.unfinished(tenant="other")] == []
            gate.set()
            assert [await h.result() for h in handles] == [0, 1, 2]
            assert s.unfinished() == []
            assert s.pool(KIND_TENANT, "acme").in_use == 0

        run(scenario())

    def test_provider_limit_caps_parallel_calls(self):
        async def scenario():
            s = make_scheduler(provider_limits={"openai": 2})
            active = 0
            peak = 0

            async def call():
                nonlocal active, peak
                active += 1
                peak = max(peak, active)
                await spin(5)
                active -= 1
                return "ok"

            async def fn(ctx):
                return await ctx.call_model("openai", call)

            handles = [s.submit(fn, run_id=f"r{i}", tenant=f"t{i}") for i in range(6)]
            assert [await h.result() for h in handles] == ["ok"] * 6
            assert peak == 2
            assert s.pool(KIND_PROVIDER, "openai").in_use == 0

        run(scenario())

    def test_tool_limits_are_independent_per_tool(self):
        async def scenario():
            s = make_scheduler(tool_limits={"crm": 1, "jira": 1})
            gate = asyncio.Event()
            inside: list[str] = []

            def make(tool):
                async def fn(ctx):
                    async def body():
                        inside.append(tool)
                        await gate.wait()

                    await ctx.call_tool(tool, body)

                return fn

            hs = [
                s.submit(make("crm"), run_id="a", tenant="t1"),
                s.submit(make("crm"), run_id="b", tenant="t2"),
                s.submit(make("jira"), run_id="c", tenant="t3"),
            ]
            await until(lambda: len(inside) == 2)
            await spin()
            assert sorted(inside) == ["crm", "jira"]       # второй вызов crm ждёт, jira не мешает
            assert s.pool(KIND_TOOL, "crm").waiting(I) == 1
            gate.set()
            for h in hs:
                await h.result()

        run(scenario())

    def test_interactive_call_overtakes_batch_call_in_provider_queue(self):
        async def scenario():
            s = make_scheduler(provider_limits={"openai": 1}, interactive_reserve=0.0)
            hold = asyncio.Event()
            order: list[str] = []

            def make(name, block):
                async def fn(ctx):
                    async def call():
                        order.append(name)
                        if block:
                            await hold.wait()

                    await ctx.call_model("openai", call)

                return fn

            holder = s.submit(make("holder", True), run_id="h", tenant="t1", priority=B)
            await until(lambda: order == ["holder"])
            batch = s.submit(make("batch", False), run_id="b", tenant="t2", priority=B)
            pool = s.pool(KIND_PROVIDER, "openai")
            await until(lambda: pool.waiting(B) == 1)
            inter = s.submit(make("interactive", False), run_id="i", tenant="t3", priority=I)
            await until(lambda: pool.waiting(I) == 1)
            hold.set()
            for h in (holder, batch, inter):
                await h.result()
            assert order == ["holder", "interactive", "batch"]

        run(scenario())

    def test_reserved_capacity_keeps_room_for_interactive(self):
        async def scenario():
            s = make_scheduler(provider_limits={"openai": 4}, interactive_reserve=0.25)
            hold = asyncio.Event()
            inside: list[str] = []

            def make(name):
                async def fn(ctx):
                    async def call():
                        inside.append(name)
                        await hold.wait()

                    await ctx.call_model("openai", call)

                return fn

            batch = [s.submit(make(f"b{i}"), run_id=f"b{i}", tenant=f"t{i}", priority=B) for i in range(4)]
            await until(lambda: len(inside) == 3)
            await spin()
            pool = s.pool(KIND_PROVIDER, "openai")
            assert len(inside) == 3 and pool.waiting(B) == 1 and pool.available == 1
            inter = s.submit(make("operator"), run_id="op", tenant="t9", priority=I)
            await until(lambda: "operator" in inside)             # оператору не пришлось ждать
            hold.set()
            for h in batch + [inter]:
                await h.result()

        run(scenario())

    def test_pause_batch_stops_new_batch_work_but_keeps_inflight_call(self):
        async def scenario():
            s = make_scheduler(provider_limits={"openai": 2}, interactive_reserve=0.0)
            gate = asyncio.Event()
            done: list[str] = []

            async def batch_agent(ctx):
                async def first():
                    await gate.wait()
                    done.append("b1.call1")

                async def second():
                    done.append("b1.call2")

                await ctx.call_model("openai", first)
                await ctx.call_model("openai", second)

            async def quick(ctx):
                async def call():
                    done.append(ctx.run_id)

                await ctx.call_model("openai", call)

            b1 = s.submit(batch_agent, run_id="b1", tenant="t1", priority=B)
            provider = s.pool(KIND_PROVIDER, "openai")
            await until(lambda: provider.in_use_by(B) == 1)
            s.pause_batch()
            b2 = s.submit(quick, run_id="b2", tenant="t2", priority=B)
            await until(lambda: s.pool(KIND_TENANT, "t2").waiting(B) == 1)   # новый пакетный прогон не допущен
            gate.set()                                                        # прогон «в полёте» завершает текущий вызов
            await until(lambda: "b1.call1" in done)
            await until(lambda: provider.waiting(B) == 1)                     # следующий вызов ждёт: пауза на границе шага
            op = s.submit(quick, run_id="op", tenant="t3", priority=I)
            await op.result()
            assert done == ["b1.call1", "op"] and b1.state == RUN_RUNNING and b2.state == RUN_QUEUED
            s.resume_batch()
            await b1.result()
            await b2.result()
            assert sorted(done) == ["b1.call1", "b1.call2", "b2", "op"]

        run(scenario())

    def test_pools_created_after_pause_are_paused(self):
        async def scenario():
            s = make_scheduler()
            s.pause_batch()
            assert s.pool(KIND_PROVIDER, "x").batch_paused
            s.resume_batch()
            assert not s.pool(KIND_PROVIDER, "x").batch_paused

        run(scenario())

    def test_backpressure_rejects_when_queue_is_full(self):
        async def scenario():
            s = make_scheduler(tenant_limits={"acme": 1}, max_queued_batch=2)
            never = asyncio.Event()

            async def fn(ctx):
                await never.wait()

            s.submit(fn, run_id="r1", tenant="acme", priority=B)
            s.submit(fn, run_id="r2", tenant="acme", priority=B)
            with pytest.raises(BackpressureError) as exc:
                s.submit(fn, run_id="r3", tenant="acme", priority=B)
            assert exc.value.priority == B and exc.value.limit == 2
            with pytest.raises(UnknownRunError):
                s.get("r3")                                          # отказанный прогон не зарегистрирован
            s.submit(fn, run_id="op", tenant="acme", priority=I)     # очередь интерактива считается отдельно
            for info in s.unfinished():
                await s.cancel(info.run_id)

        run(scenario())

    def test_submit_validation(self):
        async def scenario():
            s = make_scheduler()
            never = asyncio.Event()

            async def fn(ctx):
                await never.wait()

            s.submit(fn, run_id="r1", tenant="t")
            with pytest.raises(DuplicateRunError):
                s.submit(fn, run_id="r1", tenant="t")
            with pytest.raises(ValueError):
                s.submit(fn, run_id="r2", tenant="t", priority="urgent")
            await s.cancel("r1")

        run(scenario())

    def test_failed_run_is_recorded_and_frees_slots(self):
        async def scenario():
            s = make_scheduler()

            async def fn(ctx):
                async def call():
                    raise ValueError("bad contract")

                await ctx.call_tool("crm", call)

            h = s.submit(fn, run_id="r1", tenant="t")
            with pytest.raises(ValueError):
                await h.result()
            assert h.state == RUN_FAILED and h.error == "ValueError: bad contract"
            assert s.pool(KIND_TOOL, "crm").in_use == 0 and s.pool(KIND_TENANT, "t").in_use == 0
            assert s.unfinished() == []
            assert [r.state for r in s.runs()] == [RUN_FAILED]

        run(scenario())

    def test_child_shares_parent_tenant_slot_and_priority(self):
        async def scenario():
            s = make_scheduler(tenant_limits={"acme": 1})

            async def child(ctx):
                assert (ctx.tenant, ctx.priority) == ("acme", B)
                return await ctx.call_model("openai", _value("sub-result"))

            async def parent(ctx):
                handle = ctx.spawn(child, run_id="p.child")
                return await handle.result()

            h = s.submit(parent, run_id="p", tenant="acme", priority=B)
            assert await asyncio.wait_for(h.result(), timeout=5) == "sub-result"   # без дедлока на лимите тенанта (урок 7.1)
            assert s.get("p.child").parent_id == "p"

        run(scenario())

    def test_child_failure_reaches_parent_via_result(self):
        async def scenario():
            s = make_scheduler()

            async def child(ctx):
                raise ValueError("no data")

            async def parent(ctx):
                try:
                    await ctx.spawn(child, run_id="c").result()
                except ValueError:
                    return "fallback"

            assert await s.submit(parent, run_id="p", tenant="t").result() == "fallback"
            assert s.get("c").state == RUN_FAILED

        run(scenario())


def _value(v):
    async def fn():
        return v

    return fn


@pytest.mark.unit
class TestCancellation:
    def test_cancel_cascades_to_subagents_and_tool_calls_and_frees_slots(self):
        async def scenario():
            s = make_scheduler()
            never = asyncio.Event()
            log: list[str] = []

            async def child(ctx):
                try:
                    await ctx.call_tool("crm", never.wait)
                finally:
                    log.append(ctx.run_id)

            async def parent(ctx):
                ctx.spawn(child, run_id="p.a")
                ctx.spawn(child, run_id="p.b")
                try:
                    await ctx.call_model("openai", never.wait)
                finally:
                    log.append(ctx.run_id)

            h = s.submit(parent, run_id="p", tenant="acme")
            crm, openai, tenant = s.pool(KIND_TOOL, "crm"), s.pool(KIND_PROVIDER, "openai"), s.pool(KIND_TENANT, "acme")
            await until(lambda: crm.in_use == 2 and openai.in_use == 1)
            assert tenant.in_use == 1
            report = await s.cancel("p", "user_cancelled")
            assert report.cancelled == ("p.a", "p.b", "p")        # сначала поддерево, затем корень
            assert not report.already_finished and dict(report.hook_errors) == {}
            assert sorted(log) == ["p", "p.a", "p.b"]
            assert (crm.in_use, openai.in_use, tenant.in_use) == (0, 0, 0)    # все слоты свободны
            for rid in ("p", "p.a", "p.b"):
                assert s.get(rid).state == RUN_CANCELLED and s.get(rid).reason == "user_cancelled"
            with pytest.raises(RunCancelledError) as exc:
                await h.result()
            assert exc.value.reason == "user_cancelled"
            assert s.unfinished() == []

        run(scenario())

    def test_cancel_frees_tenant_slot_for_queued_run(self):
        async def scenario():
            s = make_scheduler(tenant_limits={"acme": 1})
            never = asyncio.Event()

            async def blocked(ctx):
                await never.wait()

            async def quick(ctx):
                return "done"

            s.submit(blocked, run_id="r1", tenant="acme")
            second = s.submit(quick, run_id="r2", tenant="acme")
            await spin()
            assert second.state == RUN_QUEUED
            await s.cancel("r1")
            assert await asyncio.wait_for(second.result(), timeout=5) == "done"

        run(scenario())

    def test_cancelling_queued_run_does_not_start_it_or_call_hook(self):
        async def scenario():
            s = make_scheduler(tenant_limits={"acme": 1})
            never = asyncio.Event()
            ran: list[str] = []
            log: list = []

            async def blocked(ctx):
                await never.wait()

            async def queued(ctx):
                ran.append("queued")

            s.submit(blocked, run_id="r1", tenant="acme")
            q = s.submit(queued, run_id="r2", tenant="acme", on_cancel=RecordingHook(log))
            await spin()
            report = await s.cancel("r2", "changed_mind")
            assert report.cancelled == ("r2",) and q.state == RUN_CANCELLED and not q.started
            assert ran == [] and log == []                          # компенсировать нечего: прогон не стартовал
            assert s.get("r1").state == RUN_RUNNING                 # соседей отмена не трогает
            await s.cancel("r1")

        run(scenario())

    def test_hook_runs_after_slots_are_released_deepest_first(self):
        async def scenario():
            s = make_scheduler()
            never = asyncio.Event()
            log: list = []
            probe = lambda: (  # noqa: E731
                s.pool(KIND_TOOL, "crm").in_use,
                s.pool(KIND_TENANT, "acme").in_use,
                s.get("p").state,
            )

            async def child(ctx):
                await ctx.call_tool("crm", never.wait)

            async def parent(ctx):
                ctx.spawn(child, run_id="p.a", on_cancel=RecordingHook(log, probe=probe))
                await never.wait()

            s.submit(parent, run_id="p", tenant="acme", on_cancel=RecordingHook(log, probe=probe))
            await until(lambda: s.pool(KIND_TOOL, "crm").in_use == 1)
            await s.cancel("p", "timeout")
            assert [(rid, reason) for rid, reason, _ in log] == [("p.a", "timeout"), ("p", "timeout")]
            assert all(p == (0, 0, RUN_CANCELLED) for _, _, p in log)    # к моменту хука слоты уже свободны

        run(scenario())

    def test_hook_failure_is_reported_and_does_not_block_others(self):
        async def scenario():
            s = make_scheduler()
            never = asyncio.Event()
            log: list = []

            async def child(ctx):
                await never.wait()

            async def parent(ctx):
                ctx.spawn(child, run_id="p.a", on_cancel=RecordingHook(log))
                await never.wait()

            s.submit(parent, run_id="p", tenant="t", on_cancel=RecordingHook(log, fail=True))
            await spin()
            report = await s.cancel("p", "x")
            assert [rid for rid, _, _ in log] == ["p.a", "p"]
            assert dict(report.hook_errors) == {"p": "RuntimeError: boom"}
            assert report.cancelled == ("p.a", "p")

        run(scenario())

    def test_cancel_is_idempotent_and_hook_runs_once(self):
        async def scenario():
            s = make_scheduler()
            never = asyncio.Event()
            log: list = []

            async def fn(ctx):
                await never.wait()

            s.submit(fn, run_id="r", tenant="t", on_cancel=RecordingHook(log))
            await spin()
            r1, r2 = await asyncio.gather(s.cancel("r", "a"), s.cancel("r", "b"))
            assert r1 == r2 and len(log) == 1 and log[0][1] == "a"
            again = await s.cancel("r", "c")
            assert again.already_finished and again.cancelled == ()
            assert len(log) == 1
            with pytest.raises(UnknownRunError):
                await s.cancel("nope")

        run(scenario())

    def test_cancel_of_finished_run_changes_nothing(self):
        async def scenario():
            s = make_scheduler()

            async def fn(ctx):
                return 1

            h = s.submit(fn, run_id="r", tenant="t")
            assert await h.result() == 1
            report = await s.cancel("r")
            assert report.already_finished and h.state == RUN_COMPLETED

        run(scenario())

    def test_uninterruptible_tool_call_finishes_before_cancel_completes(self):
        async def scenario():
            s = make_scheduler()
            started, release = asyncio.Event(), asyncio.Event()
            effects: list[str] = []

            async def write():
                started.set()
                await release.wait()
                effects.append("refund_created")

            async def fn(ctx):
                await ctx.call_tool("billing", write, uninterruptible=True)
                effects.append("after_call")        # после отмены код прогона дальше не идёт

            s.submit(fn, run_id="r", tenant="t")
            await until(started.is_set)
            cancel = asyncio.ensure_future(s.cancel("r", "user"))
            await spin()
            billing = s.pool(KIND_TOOL, "billing")
            assert not cancel.done() and billing.in_use == 1      # шаг «в полёте» доводится до конца, слот занят
            release.set()
            report = await cancel
            assert effects == ["refund_created"] and report.cancelled == ("r",)
            assert billing.in_use == 0 and s.get("r").state == RUN_CANCELLED

        run(scenario())

    def test_interruptible_tool_call_is_stopped_immediately(self):
        async def scenario():
            s = make_scheduler()
            started, never = asyncio.Event(), asyncio.Event()
            effects: list[str] = []

            async def read():
                started.set()
                await never.wait()
                effects.append("finished")

            async def fn(ctx):
                await ctx.call_tool("crm", read)

            s.submit(fn, run_id="r", tenant="t")
            await until(started.is_set)
            await s.cancel("r")
            assert effects == [] and s.pool(KIND_TOOL, "crm").in_use == 0

        run(scenario())

    def test_unfinished_children_are_cancelled_when_parent_returns(self):
        async def scenario():
            s = make_scheduler()
            never = asyncio.Event()
            log: list = []

            async def child(ctx):
                await ctx.call_tool("crm", never.wait)

            async def parent(ctx):
                ctx.spawn(child, run_id="p.a", on_cancel=RecordingHook(log))
                await until(lambda: s.pool(KIND_TOOL, "crm").in_use == 1)
                return "early"

            h = s.submit(parent, run_id="p", tenant="t")
            assert await h.result() == "early"
            orphan = s.get("p.a")
            assert orphan.state == RUN_CANCELLED and orphan.reason == CAUSE_PARENT_FINISHED
            assert s.pool(KIND_TOOL, "crm").in_use == 0
            assert [(rid, reason) for rid, reason, _ in log] == [("p.a", CAUSE_PARENT_FINISHED)]
            assert s.unfinished() == []

        run(scenario())

    def test_cancel_one_subagent_leaves_siblings_running(self):
        async def scenario():
            s = make_scheduler()
            never, gate = asyncio.Event(), asyncio.Event()

            async def stuck(ctx):
                await never.wait()

            async def worker(ctx):
                await gate.wait()
                return "ok"

            async def parent(ctx):
                ctx.spawn(stuck, run_id="p.stuck")
                good = ctx.spawn(worker, run_id="p.good")
                await until(lambda: s.get("p.stuck").state == RUN_RUNNING)
                await s.cancel("p.stuck", "dead_end")
                gate.set()
                return await good.result()

            assert await s.submit(parent, run_id="p", tenant="t").result() == "ok"
            assert s.get("p.stuck").state == RUN_CANCELLED

        run(scenario())


@pytest.mark.unit
class TestSagaCancelHook:
    def test_calls_cancel_fn_with_workflow_id_and_reason(self):
        async def scenario():
            calls: list = []

            async def fake(executor, workflow_id, reason=""):
                calls.append((executor, workflow_id, reason))

            marker = object()
            hook = SagaCancelHook(marker, lambda info: f"wf:{info.run_id}", cancel_fn=fake)
            await hook.on_cancel(CancelInfo("r1", "acme", B, "user_cancelled"))
            assert calls == [(marker, "wf:r1", "user_cancelled")]

        run(scenario())

    def test_run_without_workflow_is_skipped(self):
        async def scenario():
            calls: list = []

            async def fake(*args):
                calls.append(args)

            hook = SagaCancelHook(object(), lambda info: None, cancel_fn=fake)
            await hook.on_cancel(CancelInfo("r1", "acme", B, "x"))
            assert calls == []

        run(scenario())

    def test_closed_saga_is_not_an_error_but_other_errors_propagate(self):
        async def scenario():
            async def closed(*args):
                raise WorkflowClosedError("already completed")

            async def broken(*args):
                raise RuntimeError("store unavailable")

            info = CancelInfo("r1", "acme", B, "x")
            await SagaCancelHook(object(), lambda i: "wf", cancel_fn=closed).on_cancel(info)
            with pytest.raises(RuntimeError):
                await SagaCancelHook(object(), lambda i: "wf", cancel_fn=broken).on_cancel(info)

        run(scenario())

    def test_scheduler_cancel_triggers_hook_once(self):
        async def scenario():
            calls: list = []

            async def fake(executor, workflow_id, reason=""):
                calls.append((workflow_id, reason))

            s = make_scheduler()
            never = asyncio.Event()

            async def fn(ctx):
                await never.wait()

            hook = SagaCancelHook(object(), lambda info: f"trip:{info.run_id}", cancel_fn=fake)
            s.submit(fn, run_id="r1", tenant="t", on_cancel=hook)
            await spin()
            await s.cancel("r1", "user_cancelled")
            await s.cancel("r1", "user_cancelled")
            assert calls == [("trip:r1", "user_cancelled")]

        run(scenario())


class _Clock:
    def __call__(self) -> float:
        return 1000.0


@pytest.mark.unit
class TestCancelRunsRealSaga:
    """Сквозной тест с настоящими durable.py и saga.py: требует выполненных заданий уроков 7.2 и 7.3."""

    def test_cancelled_run_rolls_back_saga_and_never_does_irreversible_step(self):
        async def scenario():
            order: list[str] = []

            def act(name):
                def fn(payload):
                    order.append(name)
                    return {"ok": True}

                return fn

            steps = [
                SagaStep("flight", "book_flight", "cancel_flight"),
                SagaStep("hotel", "book_hotel", "cancel_hotel"),
                SagaStep("payment", "pay", None, EFFECT_IRREVERSIBLE),
            ]
            activities = {n: act(n) for n in ("book_flight", "cancel_flight", "book_hotel", "cancel_hotel", "pay")}
            executor = DurableExecutor(
                InMemoryHistoryStore(), {"trip": make_saga_workflow(steps)}, activities, clock=_Clock()
            )
            s = make_scheduler()
            never = asyncio.Event()

            async def agent(ctx):
                outcome = await ctx.call_tool("saga", lambda: executor.start("wf-1", "trip", {"city": "Казань"}))
                assert outcome.status == "waiting"
                await never.wait()

            hook = SagaCancelHook(executor, lambda info: "wf-1")
            s.submit(agent, run_id="r1", tenant="acme", on_cancel=hook)
            await until(lambda: order == ["book_flight", "book_hotel"])
            await spin()
            report = await s.cancel("r1", "user_cancelled")
            assert dict(report.hook_errors) == {}
            assert order == ["book_flight", "book_hotel", "cancel_hotel", "cancel_flight"]
            assert "pay" not in order
            assert s.pool(KIND_TENANT, "acme").in_use == 0

        run(scenario())
