from __future__ import annotations

import pytest

from app.agents.deadlock import (
    DEFAULT_WAIT_TIMEOUT_S,
    EVENT_CYCLE_REJECTED,
    EVENT_DEADLOCK,
    EVENT_POOL_STARVED,
    EVENT_WAIT_TIMEOUT,
    STEP_DEADLOCKED,
    STEP_RUNNING,
    STEP_WAIT_TIMEOUT,
    STEP_WAITING,
    TASK_DONE,
    TASK_PARKED,
    TASK_QUEUED,
    TASK_RUNNING,
    WAIT_ACTIVE,
    WAIT_DEADLOCKED,
    WAIT_RESOLVED,
    WAIT_TIMED_OUT,
    CycleError,
    PoolTask,
    StepFailedError,
    UnknownDependencyError,
    WaitMonitor,
    detect_pool_starvation,
    find_cycle,
    min_pool_size,
    validate_workflow,
)
from app.event_bus.bus import InMemoryEventBus


class FakeClock:
    """Управляемые часы: время идёт только когда тест вызывает advance()."""

    def __init__(self, start: float = 0.0):
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def is_cycle(deps, cycle) -> bool:
    """Каждый шаг цикла действительно ждёт следующий, последний ждёт первый."""
    if not cycle:
        return False
    return all(cycle[(i + 1) % len(cycle)] in deps.get(cycle[i], ()) for i in range(len(cycle)))


def contracts_snapshot(parents: int, *, pool_size_hint: int | None = None):
    """Утро понедельника: каждый из `parents` договоров занял воркер и синхронно ждёт свою дочернюю проверку."""
    tasks = []
    for i in range(parents):
        tasks.append(PoolTask(f"contract-{i}", "workers", TASK_RUNNING, (f"check-{i}",)))
    for i in range(parents):
        tasks.append(PoolTask(f"check-{i}", "workers", TASK_QUEUED))
    return tasks


# ---------------------------------------------------------------------------
# Цикл зависимостей: проверка графа до запуска
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestFindCycle:
    def test_acyclic_graph_has_no_cycle(self):
        deps = {"load": [], "check": ["load"], "report": ["check", "load"]}
        assert find_cycle(deps) == ()

    def test_empty_graph(self):
        assert find_cycle({}) == ()

    def test_self_loop(self):
        assert find_cycle({"a": ["a"]}) == ("a",)

    def test_two_step_cycle_is_canonical(self):
        # «проверка ждёт согласование, согласование ждёт проверку»
        deps = {"review": ["approve"], "approve": ["review"]}
        assert find_cycle(deps) == ("approve", "review")

    def test_cycle_starts_from_smallest_name(self):
        deps = {"c": ["a"], "a": ["b"], "b": ["c"]}
        assert find_cycle(deps) == ("a", "b", "c")

    def test_cycle_is_valid_and_ignores_tail(self):
        deps = {
            "start": ["x"],
            "x": ["y"],
            "y": ["z"],
            "z": ["x"],      # цикл x -> y -> z -> x, а start в него только входит
            "other": [],
        }
        cycle = find_cycle(deps)
        assert set(cycle) == {"x", "y", "z"}
        assert is_cycle(deps, cycle)

    def test_graph_with_two_cycles_returns_a_real_cycle(self):
        deps = {"a": ["b"], "b": ["a"], "c": ["d"], "d": ["c"]}
        cycle = find_cycle(deps)
        assert is_cycle(deps, cycle)

    def test_diamond_is_not_a_cycle(self):
        deps = {"top": [], "left": ["top"], "right": ["top"], "bottom": ["left", "right"]}
        assert find_cycle(deps) == ()

    def test_unknown_dependency_is_just_a_leaf(self):
        assert find_cycle({"a": ["ghost"]}) == ()

    def test_long_chain_does_not_hit_recursion_limit(self):
        n = 5000
        deps = {f"s{i:05d}": [f"s{i + 1:05d}"] for i in range(n)}
        deps[f"s{n:05d}"] = []
        assert find_cycle(deps) == ()
        deps[f"s{n:05d}"] = ["s00000"]
        cycle = find_cycle(deps)
        assert len(cycle) == n + 1

    def test_input_is_not_mutated(self):
        deps = {"a": ["b"], "b": ["a"]}
        find_cycle(deps)
        assert deps == {"a": ["b"], "b": ["a"]}


@pytest.mark.unit
class TestValidateWorkflow:
    def test_returns_deterministic_topological_order(self):
        deps = {"report": ["check", "load"], "check": ["load"], "load": [], "audit": []}
        order = validate_workflow(deps)
        assert order == ("audit", "load", "check", "report")

    def test_dependencies_come_before_dependents(self):
        deps = {"d": ["b", "c"], "c": ["a"], "b": ["a"], "a": []}
        order = validate_workflow(deps)
        for step, step_deps in deps.items():
            for dep in step_deps:
                assert order.index(dep) < order.index(step)

    def test_valid_graph_publishes_nothing(self):
        bus = InMemoryEventBus()
        validate_workflow({"a": [], "b": ["a"]}, bus=bus, workflow_id="wf-1")
        assert bus.get_history() == []

    def test_cycle_is_rejected_before_run_and_published(self):
        bus = InMemoryEventBus()
        deps = {"parse": [], "legal_check": ["risk_check"], "risk_check": ["legal_check"]}
        with pytest.raises(CycleError) as exc:
            validate_workflow(deps, bus=bus, workflow_id="wf-contract-7")
        assert exc.value.cycle == ("legal_check", "risk_check")
        events = bus.get_history(EVENT_CYCLE_REJECTED)
        assert len(events) == 1
        assert events[0]["workflow_id"] == "wf-contract-7"
        assert events[0]["cycle"] == ["legal_check", "risk_check"]

    def test_cycle_without_bus_still_raises(self):
        with pytest.raises(CycleError):
            validate_workflow({"a": ["a"]})

    def test_unknown_dependency(self):
        bus = InMemoryEventBus()
        with pytest.raises(UnknownDependencyError) as exc:
            validate_workflow({"report": ["chekc"], "check": []}, bus=bus)
        assert exc.value.step == "report"
        assert exc.value.dependency == "chekc"
        assert bus.get_history() == []


# ---------------------------------------------------------------------------
# Исчерпание пула: родители ждут детей в том же пуле
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestMinPoolSize:
    def test_formula(self):
        assert min_pool_size(20) == 21
        assert min_pool_size(20, 3) == 23
        assert min_pool_size(0) == 1

    def test_invalid_arguments(self):
        with pytest.raises(ValueError):
            min_pool_size(-1)
        with pytest.raises(ValueError):
            min_pool_size(5, 0)


@pytest.mark.unit
class TestPoolStarvation:
    def test_incident_20_contracts_in_pool_of_20_is_starved(self):
        """Воспроизведение: 20 родителей заняли 20 воркеров, 20 детей стоят в очереди."""
        bus = InMemoryEventBus()
        reports = detect_pool_starvation({"workers": 20}, contracts_snapshot(20), bus=bus, workflow_id="contracts")
        (report,) = reports
        assert report.starved is True
        assert report.pool == "workers"
        assert report.size == 20
        assert report.running == 20
        assert report.queued == 20
        assert len(report.blocked) == 20
        assert report.starving[0] == "check-0"
        assert len(report.starving) == 20
        events = bus.get_history(EVENT_POOL_STARVED)
        assert len(events) == 1
        assert events[0]["pool"] == "workers"
        assert events[0]["size"] == 20
        assert events[0]["workflow_id"] == "contracts"
        assert len(events[0]["blocked"]) == 20
        assert len(events[0]["starving"]) == 20

    def test_fix_pool_with_headroom_is_not_starved(self):
        """Разрыв 1: пул на min_pool_size — один ребёнок получил слот и не блокирован."""
        tasks = contracts_snapshot(20)
        size = min_pool_size(20)
        tasks = [t if t.task_id != "check-0" else PoolTask("check-0", "workers", TASK_RUNNING) for t in tasks]
        (report,) = detect_pool_starvation({"workers": size}, tasks)
        assert report.running == 21
        assert report.starved is False

    def test_fix_separate_pools(self):
        """Разрыв 2: дети в своём пуле. Родительский пул полон, но ждёт задач другого пула — это не голодание."""
        tasks = [PoolTask(f"contract-{i}", "parents", TASK_RUNNING, (f"check-{i}",)) for i in range(20)]
        tasks += [PoolTask(f"check-{i}", "children", TASK_QUEUED if i >= 4 else TASK_RUNNING) for i in range(20)]
        bus = InMemoryEventBus()
        reports = detect_pool_starvation({"parents": 20, "children": 4}, tasks, bus=bus)
        by_pool = {r.pool: r for r in reports}
        assert by_pool["parents"].starved is False
        assert by_pool["parents"].blocked != ()
        assert by_pool["parents"].starving == ()
        assert by_pool["children"].starved is False
        assert bus.get_history() == []

    def test_fix_parked_parents_free_the_workers(self):
        """Разрыв 3: «ожидание — состояние». Родители припаркованы, слоты свободны, дети работают."""
        tasks = [PoolTask(f"contract-{i}", "workers", TASK_PARKED, (f"check-{i}",)) for i in range(20)]
        tasks += [PoolTask(f"check-{i}", "workers", TASK_RUNNING if i < 20 else TASK_QUEUED) for i in range(20)]
        (report,) = detect_pool_starvation({"workers": 20}, tasks)
        assert report.running == 20
        assert report.blocked == ()
        assert report.starved is False

    def test_parked_task_does_not_occupy_a_slot(self):
        tasks = [
            PoolTask("p", "w", TASK_PARKED, ("c",)),
            PoolTask("c", "w", TASK_QUEUED),
        ]
        (report,) = detect_pool_starvation({"w": 1}, tasks)
        assert report.running == 0
        assert report.queued == 1
        assert report.starved is False

    def test_not_full_pool_is_not_starved(self):
        tasks = contracts_snapshot(5)
        (report,) = detect_pool_starvation({"workers": 6}, tasks)
        assert report.running == 5
        assert report.starved is False

    def test_one_free_running_task_means_progress(self):
        tasks = [
            PoolTask("p1", "w", TASK_RUNNING, ("c1",)),
            PoolTask("leaf", "w", TASK_RUNNING),
            PoolTask("c1", "w", TASK_QUEUED),
        ]
        (report,) = detect_pool_starvation({"w": 2}, tasks)
        assert report.starved is False
        assert report.blocked == ("p1",)

    def test_waiting_for_done_task_is_not_blocked(self):
        tasks = [
            PoolTask("p", "w", TASK_RUNNING, ("c",)),
            PoolTask("c", "w", TASK_DONE),
            PoolTask("q", "w", TASK_QUEUED),
        ]
        (report,) = detect_pool_starvation({"w": 1}, tasks)
        assert report.blocked == ()
        assert report.starved is False

    def test_dependency_unknown_to_snapshot_counts_as_finished(self):
        tasks = [PoolTask("p", "w", TASK_RUNNING, ("gone",)), PoolTask("q", "w", TASK_QUEUED)]
        (report,) = detect_pool_starvation({"w": 1}, tasks)
        assert report.blocked == ()
        assert report.starved is False

    def test_blocked_on_running_task_only_is_not_starved_here(self):
        # Взаимное ожидание двух running-задач — это цикл, его ловит WaitMonitor; очереди нет, голодания нет.
        tasks = [
            PoolTask("a", "w", TASK_RUNNING, ("b",)),
            PoolTask("b", "w", TASK_RUNNING, ("a",)),
        ]
        (report,) = detect_pool_starvation({"w": 2}, tasks)
        assert report.blocked == ("a", "b")
        assert report.starving == ()
        assert report.starved is False

    def test_reports_follow_pool_order_and_unknown_pools_are_ignored(self):
        tasks = [PoolTask("x", "other", TASK_RUNNING)]
        reports = detect_pool_starvation({"b": 2, "a": 1}, tasks)
        assert [r.pool for r in reports] == ["b", "a"]

    def test_invalid_pool_size(self):
        with pytest.raises(ValueError):
            detect_pool_starvation({"w": 0}, [])

    def test_only_starved_pool_is_published(self):
        tasks = contracts_snapshot(2) + [PoolTask("ok", "healthy", TASK_RUNNING)]
        bus = InMemoryEventBus()
        reports = detect_pool_starvation({"workers": 2, "healthy": 4}, tasks, bus=bus)
        assert [r.starved for r in reports] == [True, False]
        assert len(bus.get_history(EVENT_POOL_STARVED)) == 1


# ---------------------------------------------------------------------------
# Монитор ожиданий: таймауты и взаимное ожидание агентов
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestWaitMonitorBasics:
    def test_begin_wait_records_and_changes_state(self):
        clock = FakeClock(100.0)
        monitor = WaitMonitor(clock=clock)
        record = monitor.begin_wait("contract-1", "check-1")
        assert record.waiter == "contract-1"
        assert record.target == "check-1"
        assert record.started_at == 100.0
        assert record.timeout_s == DEFAULT_WAIT_TIMEOUT_S
        assert record.state == WAIT_ACTIVE
        assert record.ended_at is None
        assert monitor.step_state("contract-1") == STEP_WAITING
        assert monitor.step_state("check-1") == STEP_RUNNING
        assert monitor.active_waits() == (record,)

    def test_custom_timeout(self):
        monitor = WaitMonitor(clock=FakeClock(), default_timeout_s=60.0)
        assert monitor.begin_wait("a", "b").timeout_s == 60.0
        assert monitor.begin_wait("a", "c", timeout_s=5.0).timeout_s == 5.0

    def test_invalid_timeouts(self):
        with pytest.raises(ValueError):
            WaitMonitor(clock=FakeClock(), default_timeout_s=0)
        monitor = WaitMonitor(clock=FakeClock())
        with pytest.raises(ValueError):
            monitor.begin_wait("a", "b", timeout_s=-1)

    def test_duplicate_active_wait_rejected(self):
        monitor = WaitMonitor(clock=FakeClock())
        monitor.begin_wait("a", "b")
        with pytest.raises(ValueError):
            monitor.begin_wait("a", "b")

    def test_resolve_finishes_waits_on_target(self):
        clock = FakeClock()
        monitor = WaitMonitor(clock=clock)
        monitor.begin_wait("p1", "child")
        monitor.begin_wait("p2", "child")
        monitor.begin_wait("p3", "other")
        clock.advance(7)
        resolved = monitor.resolve("child")
        assert [r.waiter for r in resolved] == ["p1", "p2"]
        assert all(r.state == WAIT_RESOLVED and r.ended_at == 7.0 for r in resolved)
        assert monitor.step_state("p1") == STEP_RUNNING
        assert monitor.step_state("p3") == STEP_WAITING
        assert [r.waiter for r in monitor.active_waits()] == ["p3"]
        assert len(monitor.history()) == 3

    def test_resolved_wait_never_times_out(self):
        clock = FakeClock()
        bus = InMemoryEventBus()
        monitor = WaitMonitor(clock=clock, bus=bus)
        monitor.begin_wait("a", "b", timeout_s=10)
        monitor.resolve("b")
        clock.advance(1000)
        assert monitor.check() == ()
        assert bus.get_history() == []
        assert monitor.failed_steps() == {}

    def test_resolve_unknown_target_returns_empty(self):
        monitor = WaitMonitor(clock=FakeClock())
        assert monitor.resolve("nobody") == ()


@pytest.mark.unit
class TestWaitTimeout:
    def test_hung_wait_becomes_explicit_error_state(self):
        """Воспроизведение «очередь стояла 5 часов»: без монитора ожидание не кончается никогда."""
        clock = FakeClock()
        bus = InMemoryEventBus()
        monitor = WaitMonitor(clock=clock, bus=bus, workflow_id="wf-1")
        monitor.begin_wait("contract-1", "check-1", timeout_s=300)

        clock.advance(5 * 3600)
        assert monitor.step_state("contract-1") == STEP_WAITING   # состояние само не изменится

        failed = monitor.check()
        assert len(failed) == 1
        assert failed[0].state == WAIT_TIMED_OUT
        assert failed[0].ended_at == 5 * 3600
        assert monitor.step_state("contract-1") == STEP_WAIT_TIMEOUT
        assert monitor.failed_steps() == {"contract-1": STEP_WAIT_TIMEOUT}
        assert monitor.active_waits() == ()
        (event,) = bus.get_history(EVENT_WAIT_TIMEOUT)
        assert event["workflow_id"] == "wf-1"
        assert event["step"] == "contract-1"
        assert event["waiting_for"] == "check-1"
        assert event["waited_s"] == 5 * 3600
        assert event["timeout_s"] == 300

    def test_before_timeout_nothing_happens(self):
        clock = FakeClock()
        bus = InMemoryEventBus()
        monitor = WaitMonitor(clock=clock, bus=bus)
        monitor.begin_wait("a", "b", timeout_s=300)
        clock.advance(299.9)
        assert monitor.check() == ()
        assert monitor.step_state("a") == STEP_WAITING
        assert bus.get_history() == []

    def test_boundary_is_inclusive(self):
        clock = FakeClock()
        monitor = WaitMonitor(clock=clock)
        monitor.begin_wait("a", "b", timeout_s=300)
        clock.advance(300)
        assert len(monitor.check()) == 1

    def test_each_wait_has_its_own_timeout(self):
        clock = FakeClock()
        monitor = WaitMonitor(clock=clock)
        monitor.begin_wait("fast", "x", timeout_s=10)
        clock.advance(5)
        monitor.begin_wait("slow", "y", timeout_s=100)
        clock.advance(6)
        failed = monitor.check()
        assert [r.waiter for r in failed] == ["fast"]
        assert monitor.step_state("slow") == STEP_WAITING

    def test_check_is_idempotent(self):
        clock = FakeClock()
        bus = InMemoryEventBus()
        monitor = WaitMonitor(clock=clock, bus=bus)
        monitor.begin_wait("a", "b", timeout_s=1)
        clock.advance(2)
        assert len(monitor.check()) == 1
        assert monitor.check() == ()
        assert len(bus.get_history()) == 1

    def test_failed_step_cannot_start_new_waits(self):
        clock = FakeClock()
        monitor = WaitMonitor(clock=clock)
        monitor.begin_wait("a", "b", timeout_s=1)
        clock.advance(1)
        monitor.check()
        with pytest.raises(StepFailedError):
            monitor.begin_wait("a", "c")

    def test_late_result_does_not_revive_failed_step(self):
        clock = FakeClock()
        monitor = WaitMonitor(clock=clock)
        monitor.begin_wait("a", "b", timeout_s=1)
        clock.advance(1)
        monitor.check()
        assert monitor.resolve("b") == ()
        assert monitor.step_state("a") == STEP_WAIT_TIMEOUT

    def test_works_without_bus(self):
        clock = FakeClock()
        monitor = WaitMonitor(clock=clock)
        monitor.begin_wait("a", "b", timeout_s=1)
        clock.advance(1)
        assert len(monitor.check()) == 1


@pytest.mark.unit
class TestMutualWait:
    def test_two_agents_waiting_for_each_other(self):
        """Воспроизведение: агент A ждёт ответ B, а B ждёт ответ A. Оба ждут вечно."""
        clock = FakeClock()
        bus = InMemoryEventBus()
        monitor = WaitMonitor(clock=clock, bus=bus, workflow_id="wf-agents")
        monitor.begin_wait("agent_a", "agent_b", timeout_s=3600)
        clock.advance(1)
        monitor.begin_wait("agent_b", "agent_a", timeout_s=3600)
        clock.advance(10)

        # Ни один шаг не продвинулся, и сами они не выйдут из состояния waiting
        assert monitor.step_state("agent_a") == STEP_WAITING
        assert monitor.step_state("agent_b") == STEP_WAITING

        failed = monitor.check()

        # Разрыв: цикл найден через 11 секунд, а не через час, оба шага — в явной ошибке
        assert {r.waiter for r in failed} == {"agent_a", "agent_b"}
        assert all(r.state == WAIT_DEADLOCKED for r in failed)
        assert monitor.step_state("agent_a") == STEP_DEADLOCKED
        assert monitor.step_state("agent_b") == STEP_DEADLOCKED
        assert monitor.active_waits() == ()
        (event,) = bus.get_history(EVENT_DEADLOCK)
        assert event["cycle"] == ["agent_a", "agent_b"]
        assert event["workflow_id"] == "wf-agents"
        assert event["waited_s"] == {"agent_a": 11.0, "agent_b": 10.0}
        assert bus.get_history(EVENT_WAIT_TIMEOUT) == []

    def test_three_agent_ring(self):
        clock = FakeClock()
        bus = InMemoryEventBus()
        monitor = WaitMonitor(clock=clock, bus=bus)
        monitor.begin_wait("c", "a")
        monitor.begin_wait("a", "b")
        monitor.begin_wait("b", "c")
        clock.advance(2)
        monitor.check()
        assert monitor.failed_steps() == {"a": STEP_DEADLOCKED, "b": STEP_DEADLOCKED, "c": STEP_DEADLOCKED}
        (event,) = bus.get_history(EVENT_DEADLOCK)
        assert event["cycle"] == ["a", "b", "c"]

    def test_bystander_waiting_on_cycle_member_is_not_failed_as_deadlock(self):
        clock = FakeClock()
        monitor = WaitMonitor(clock=clock)
        monitor.begin_wait("a", "b")
        monitor.begin_wait("b", "a")
        monitor.begin_wait("boss", "a", timeout_s=600)
        clock.advance(5)
        monitor.check()
        assert monitor.step_state("boss") == STEP_WAITING
        assert monitor.failed_steps() == {"a": STEP_DEADLOCKED, "b": STEP_DEADLOCKED}
        # а дальше босс упирается в обычный таймаут
        clock.advance(600)
        failed = monitor.check()
        assert [r.waiter for r in failed] == ["boss"]
        assert monitor.step_state("boss") == STEP_WAIT_TIMEOUT

    def test_two_independent_cycles_both_broken(self):
        clock = FakeClock()
        bus = InMemoryEventBus()
        monitor = WaitMonitor(clock=clock, bus=bus)
        monitor.begin_wait("a", "b")
        monitor.begin_wait("b", "a")
        monitor.begin_wait("x", "y")
        monitor.begin_wait("y", "x")
        monitor.begin_wait("healthy", "somebody")
        clock.advance(1)
        monitor.check()
        assert len(bus.get_history(EVENT_DEADLOCK)) == 2
        assert set(monitor.failed_steps()) == {"a", "b", "x", "y"}
        assert monitor.step_state("healthy") == STEP_WAITING

    def test_cycle_member_with_extra_wait_is_closed_fully(self):
        clock = FakeClock()
        monitor = WaitMonitor(clock=clock)
        monitor.begin_wait("a", "b")
        monitor.begin_wait("b", "a")
        monitor.begin_wait("a", "slow_tool")
        clock.advance(1)
        monitor.check()
        assert monitor.active_waits() == ()
        assert [r.state for r in monitor.history()] == [WAIT_DEADLOCKED] * 3

    def test_waiting_on_a_lock_holder_chain_without_cycle_is_not_deadlock(self):
        clock = FakeClock()
        bus = InMemoryEventBus()
        monitor = WaitMonitor(clock=clock, bus=bus)
        monitor.begin_wait("agent_a", "agent_b")
        monitor.begin_wait("agent_b", "lock:crm_record_42")
        clock.advance(10)
        assert monitor.check() == ()
        assert bus.get_history() == []

    def test_cycle_is_cleared_after_resolve_in_time(self):
        clock = FakeClock()
        monitor = WaitMonitor(clock=clock)
        monitor.begin_wait("a", "b")
        monitor.resolve("b")
        monitor.begin_wait("b", "a")
        clock.advance(1)
        assert monitor.check() == ()

    def test_deadlock_event_then_idempotent(self):
        clock = FakeClock()
        bus = InMemoryEventBus()
        monitor = WaitMonitor(clock=clock, bus=bus)
        monitor.begin_wait("a", "b")
        monitor.begin_wait("b", "a")
        monitor.check()
        monitor.check()
        assert len(bus.get_history(EVENT_DEADLOCK)) == 1


@pytest.mark.unit
class TestWholeIncident:
    def test_static_check_pool_check_and_monitor_work_together(self):
        """Три линии обороны одного инцидента: граф до запуска, детектор пула, монитор ожиданий."""
        bus = InMemoryEventBus()
        seen = []
        bus.subscribe(EVENT_DEADLOCK, seen.append)
        bus.subscribe(EVENT_POOL_STARVED, seen.append)
        bus.subscribe(EVENT_CYCLE_REJECTED, seen.append)
        bus.subscribe(EVENT_WAIT_TIMEOUT, seen.append)

        with pytest.raises(CycleError):
            validate_workflow({"a": ["b"], "b": ["a"]}, bus=bus, workflow_id="w")
        detect_pool_starvation({"workers": 3}, contracts_snapshot(3), bus=bus, workflow_id="w")
        clock = FakeClock()
        monitor = WaitMonitor(clock=clock, bus=bus, workflow_id="w")
        monitor.begin_wait("x", "y", timeout_s=1)
        monitor.begin_wait("y", "x", timeout_s=1)
        clock.advance(1)
        monitor.check()

        assert [e["type"] for e in seen] == [EVENT_CYCLE_REJECTED, EVENT_POOL_STARVED, EVENT_DEADLOCK]
        assert {e["workflow_id"] for e in seen} == {"w"}


@pytest.mark.integration
class TestDeadlockIntegration:
    """Реальный пул воркеров и очередь (Redis/Celery) в тестах не поднимаются."""

    def test_with_real_worker_pool(self):
        pytest.skip("Requires a running task queue — run manually")
