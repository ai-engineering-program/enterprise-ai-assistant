from __future__ import annotations

import asyncio

import pytest

from app.agents.durable import (
    IDEMPOTENCY_KEY_FIELD,
    KIND_ACTIVITY_COMPLETED,
    KIND_ACTIVITY_SCHEDULED,
    KIND_MARKER,
    STATUS_COMPLETED,
    STATUS_FAILED,
    STATUS_WAITING,
    DurableExecutor,
    InMemoryHistoryStore,
    WorkflowClosedError,
)
from app.agents.saga import (
    CAUSE_CANCELLED,
    CAUSE_REJECTED,
    CAUSE_STEP_FAILED,
    EFFECT_IRREVERSIBLE,
    EFFECT_READ,
    EFFECT_REVERSIBLE_WRITE,
    SAGA_CANCEL_SIGNAL,
    SAGA_CANCELLED,
    SAGA_COMPENSATED,
    SAGA_COMPENSATION_FAILED,
    SAGA_COMPLETED,
    SagaDefinitionError,
    SagaOutcome,
    SagaStep,
    approval_signal,
    cancel_saga,
    compensation_plan,
    make_saga_workflow,
    validate_saga,
)


class Clock:
    """Инъецируемые часы: реального времени в тестах нет."""

    def __init__(self, now: float = 1000.0):
        self.now = now

    def __call__(self) -> float:
        return self.now


class SimulatedCrash(BaseException):
    """Смерть оркестратора посреди activity: не Exception, поэтому исполнитель её не перехватывает."""


class World:
    """Внешние системы: счётчики вызовов переживают «перезапуск» исполнителя."""

    def __init__(self):
        self.calls: dict[str, int] = {}
        self.order: list[str] = []
        self.keys: dict[str, list[str]] = {}
        self.payloads: dict[str, list[dict]] = {}
        self.crash_in: str | None = None          # на следующем вызове этой activity «умереть»
        self.fail: dict[str, int] = {}            # имя activity -> сколько ближайших вызовов упадёт (-1 = всегда)
        self.hooks: dict[str, object] = {}

    def count(self, name: str) -> int:
        return self.calls.get(name, 0)

    def _hit(self, name: str, payload) -> None:
        self.calls[name] = self.calls.get(name, 0) + 1
        self.order.append(name)
        self.keys.setdefault(name, []).append(payload[IDEMPOTENCY_KEY_FIELD])
        self.payloads.setdefault(name, []).append(dict(payload))
        if self.crash_in == name:
            self.crash_in = None
            raise SimulatedCrash(name)
        hook = self.hooks.get(name)
        if hook:
            hook()
        left = self.fail.get(name, 0)
        if left != 0:
            if left > 0:
                self.fail[name] = left - 1
            raise RuntimeError(f"{name} unavailable")

    def activities(self):
        def make(name, result):
            def fn(payload):
                self._hit(name, payload)
                return result

            return fn

        return {
            "search_flights": make("search_flights", {"options": 3}),
            "book_flight": make("book_flight", {"id": "FL-1"}),
            "cancel_flight": make("cancel_flight", {"ok": True}),
            "book_hotel": make("book_hotel", {"id": "HT-1"}),
            "cancel_hotel": make("cancel_hotel", {"ok": True}),
            "book_transfer": make("book_transfer", {"id": "TR-1"}),
            "cancel_transfer": make("cancel_transfer", {"ok": True}),
            "pay_invoice": make("pay_invoice", {"id": "PAY-1"}),
        }


TRIP = [
    SagaStep("flight", "book_flight", "cancel_flight"),
    SagaStep("hotel", "book_hotel", "cancel_hotel"),
    SagaStep("transfer", "book_transfer", "cancel_transfer"),
]

TRIP_WITH_PAYMENT = TRIP[:2] + [SagaStep("payment", "pay_invoice", None, EFFECT_IRREVERSIBLE)]

TRIP_INPUT = {"employee": "Сафин И.", "city": "Казань"}


def run(coro):
    return asyncio.run(coro)


def make_executor(store, world, clock, steps=TRIP, **kw):
    return DurableExecutor(store, {"trip": make_saga_workflow(steps, **kw)}, world.activities(), clock=clock)


def start_trip(world=None, steps=TRIP, **kw):
    world = world or World()
    store = InMemoryHistoryStore()
    clock = Clock()
    executor = make_executor(store, world, clock, steps, **kw)
    return world, store, clock, executor


def saga_result(outcome) -> SagaOutcome:
    assert outcome.status == STATUS_COMPLETED, outcome
    return SagaOutcome.from_dict(outcome.result)


# --- Упражнение 1: описание саги и план отката ------------------------------------------------------------------


@pytest.mark.unit
class TestValidateSaga:
    def test_valid_saga_passes(self):
        validate_saga(TRIP)
        validate_saga(TRIP_WITH_PAYMENT)
        validate_saga([SagaStep("lookup", "search_flights", None, EFFECT_READ)] + TRIP)

    def test_empty_saga_rejected(self):
        with pytest.raises(SagaDefinitionError):
            validate_saga([])

    def test_duplicate_names_rejected(self):
        steps = [SagaStep("a", "x", "y"), SagaStep("a", "x2", "y2")]
        with pytest.raises(SagaDefinitionError, match="a"):
            validate_saga(steps)

    def test_reversible_write_requires_compensation(self):
        with pytest.raises(SagaDefinitionError, match="hotel"):
            validate_saga([SagaStep("hotel", "book_hotel", None, EFFECT_REVERSIBLE_WRITE)])

    def test_irreversible_must_not_have_compensation(self):
        with pytest.raises(SagaDefinitionError, match="payment"):
            validate_saga([SagaStep("payment", "pay_invoice", "refund", EFFECT_IRREVERSIBLE)])

    def test_read_must_not_have_compensation(self):
        with pytest.raises(SagaDefinitionError, match="lookup"):
            validate_saga([SagaStep("lookup", "search_flights", "undo", EFFECT_READ)])

    def test_reversible_after_irreversible_rejected(self):
        steps = [SagaStep("payment", "pay_invoice", None, EFFECT_IRREVERSIBLE), SagaStep("hotel", "book_hotel", "cancel_hotel")]
        with pytest.raises(SagaDefinitionError, match="hotel"):
            validate_saga(steps)

    def test_read_and_irreversible_after_irreversible_allowed(self):
        steps = [
            SagaStep("payment", "pay_invoice", None, EFFECT_IRREVERSIBLE),
            SagaStep("lookup", "search_flights", None, EFFECT_READ),
            SagaStep("email", "book_flight", None, EFFECT_IRREVERSIBLE),
        ]
        validate_saga(steps)

    def test_unknown_effect_rejected(self):
        with pytest.raises(SagaDefinitionError, match="x"):
            validate_saga([SagaStep("x", "a", "b", "dangerous")])


@pytest.mark.unit
class TestCompensationPlan:
    def test_reverse_registration_order(self):
        plan = compensation_plan(TRIP, ["flight", "hotel", "transfer"])
        assert [s.name for s in plan] == ["transfer", "hotel", "flight"]

    def test_only_registered_steps(self):
        plan = compensation_plan(TRIP, ["flight", "hotel"])
        assert [s.name for s in plan] == ["hotel", "flight"]

    def test_empty_registration_gives_empty_plan(self):
        assert compensation_plan(TRIP, []) == []

    def test_steps_without_compensation_skipped(self):
        steps = [SagaStep("lookup", "search_flights", None, EFFECT_READ)] + TRIP
        plan = compensation_plan(steps, ["lookup", "flight"])
        assert [s.name for s in plan] == ["flight"]

    def test_unknown_name_raises(self):
        with pytest.raises(ValueError):
            compensation_plan(TRIP, ["flight", "visa"])

    def test_input_not_mutated(self):
        registered = ["flight", "hotel"]
        compensation_plan(TRIP, registered)
        assert registered == ["flight", "hotel"]


# --- Упражнение 2: исполнитель саги ----------------------------------------------------------------------------


@pytest.mark.unit
class TestRunSagaHappyPath:
    def test_all_steps_complete(self):
        world, _, _, executor = start_trip()
        out = saga_result(run(executor.start("t1", "trip", TRIP_INPUT)))
        assert out.status == SAGA_COMPLETED
        assert out.completed == ("flight", "hotel", "transfer")
        assert out.results["hotel"] == {"id": "HT-1"}
        assert out.compensated == ()
        assert out.cause == ""
        assert world.order == ["book_flight", "book_hotel", "book_transfer"]

    def test_later_steps_see_earlier_results(self):
        world, _, _, executor = start_trip()
        run(executor.start("t1", "trip", TRIP_INPUT))
        payload = world.payloads["book_transfer"][0]
        assert payload["input"] == TRIP_INPUT
        assert payload["results"] == {"flight": {"id": "FL-1"}, "hotel": {"id": "HT-1"}}

    def test_compensation_registered_before_action(self):
        _, _, _, executor = start_trip()
        run(executor.start("t1", "trip", TRIP_INPUT))
        history = executor.history("t1")
        for name, action in (("flight", "book_flight"), ("hotel", "book_hotel"), ("transfer", "book_transfer")):
            reg = next(i for i, e in enumerate(history) if e.kind == KIND_MARKER and e.name == f"saga:register:{name}")
            act = next(i for i, e in enumerate(history) if e.kind == KIND_ACTIVITY_SCHEDULED and e.name == action)
            assert reg < act

    def test_read_step_is_not_registered(self):
        steps = [SagaStep("lookup", "search_flights", None, EFFECT_READ)] + TRIP
        _, _, _, executor = start_trip(steps=steps)
        out = saga_result(run(executor.start("t1", "trip", TRIP_INPUT)))
        assert out.completed[0] == "lookup"
        assert not [e for e in executor.history("t1") if e.name == "saga:register:lookup"]

    def test_invalid_saga_fails_workflow(self):
        bad = [SagaStep("a", "book_flight", None)]
        _, _, _, executor = start_trip(steps=bad)
        outcome = run(executor.start("t1", "trip", TRIP_INPUT))
        assert outcome.status == STATUS_FAILED
        assert "SagaDefinitionError" in outcome.error

    def test_invalid_attempt_limit_rejected(self):
        _, _, _, executor = start_trip(max_compensation_attempts=0)
        outcome = run(executor.start("t1", "trip", TRIP_INPUT))
        assert outcome.status == STATUS_FAILED
        assert "ValueError" in outcome.error


@pytest.mark.unit
class TestRollback:
    def test_failed_step_rolls_back_in_reverse_order(self):
        world, _, _, executor = start_trip()
        world.fail["book_transfer"] = -1
        outcome = run(executor.start("t1", "trip", TRIP_INPUT))
        assert outcome.status == STATUS_COMPLETED          # workflow завершился, а сага откатилась
        out = SagaOutcome.from_dict(outcome.result)
        assert out.status == SAGA_COMPENSATED
        assert out.rolled_back and not out.needs_attention
        assert out.cause == CAUSE_STEP_FAILED
        assert out.failed_step == "transfer"
        assert "book_transfer unavailable" in out.error
        assert out.completed == ("flight", "hotel")
        assert out.compensated == ("transfer", "hotel", "flight")
        assert world.order[-3:] == ["cancel_transfer", "cancel_hotel", "cancel_flight"]

    def test_first_step_failure_still_compensates_that_step(self):
        world, _, _, executor = start_trip()
        world.fail["book_flight"] = -1
        out = saga_result(run(executor.start("t1", "trip", TRIP_INPUT)))
        assert out.compensated == ("flight",)
        assert world.count("book_hotel") == 0 and world.count("cancel_hotel") == 0

    def test_compensation_payload_carries_results_and_outcome(self):
        world, _, _, executor = start_trip()
        world.fail["book_transfer"] = -1
        run(executor.start("t1", "trip", TRIP_INPUT))
        hotel = world.payloads["cancel_hotel"][0]
        assert hotel["step"] == "hotel" and hotel["outcome"] == "completed"
        assert hotel["results"]["hotel"] == {"id": "HT-1"}
        assert hotel["input"] == TRIP_INPUT
        transfer = world.payloads["cancel_transfer"][0]
        assert transfer["outcome"] == "failed"
        assert "transfer" not in transfer["results"]

    def test_compensation_retried_then_succeeds(self):
        world, _, _, executor = start_trip()
        world.fail["book_transfer"] = -1
        world.fail["cancel_hotel"] = 2
        out = saga_result(run(executor.start("t1", "trip", TRIP_INPUT)))
        assert out.status == SAGA_COMPENSATED
        assert world.count("cancel_hotel") == 3
        assert out.compensated == ("transfer", "hotel", "flight")

    def test_compensation_attempts_are_bounded(self):
        world, _, _, executor = start_trip(max_compensation_attempts=2)
        world.fail["book_transfer"] = -1
        world.fail["cancel_hotel"] = -1
        run(executor.start("t1", "trip", TRIP_INPUT))
        assert world.count("cancel_hotel") == 2

    def test_failed_compensation_does_not_stop_the_rest(self):
        world, _, _, executor = start_trip()
        world.fail["book_transfer"] = -1
        world.fail["cancel_hotel"] = -1
        out = saga_result(run(executor.start("t1", "trip", TRIP_INPUT)))
        assert out.status == SAGA_COMPENSATION_FAILED
        assert out.needs_attention and not out.rolled_back
        assert out.compensation_failed == ("hotel",)
        assert out.compensated == ("transfer", "flight")
        assert world.count("cancel_flight") == 1

    def test_failed_compensation_is_recorded_in_journal(self):
        world, _, _, executor = start_trip()
        world.fail["book_transfer"] = -1
        world.fail["cancel_hotel"] = -1
        run(executor.start("t1", "trip", TRIP_INPUT))
        marks = [e for e in executor.history("t1") if e.kind == KIND_MARKER and e.name == "saga:compensation_failed:hotel"]
        assert len(marks) == 1
        assert "cancel_hotel unavailable" in marks[0].data["value"]["error"]

    def test_rollback_is_recorded_before_compensations(self):
        world, _, _, executor = start_trip()
        world.fail["book_transfer"] = -1
        run(executor.start("t1", "trip", TRIP_INPUT))
        history = executor.history("t1")
        rb = next(i for i, e in enumerate(history) if e.kind == KIND_MARKER and e.name == "saga:rollback")
        first_comp = next(i for i, e in enumerate(history) if e.kind == KIND_ACTIVITY_SCHEDULED and e.name == "cancel_transfer")
        assert rb < first_comp
        assert history[rb].data["value"]["cause"] == CAUSE_STEP_FAILED


@pytest.mark.unit
class TestOrchestratorCrash:
    """Главное свойство саги в durable execution: откат переживает смерть оркестратора."""

    def test_crash_during_rollback_resumes_without_repeating_done_compensations(self):
        world, store, clock, executor = start_trip()
        world.fail["book_transfer"] = -1
        world.crash_in = "cancel_hotel"
        with pytest.raises(SimulatedCrash):
            run(executor.start("t1", "trip", TRIP_INPUT))
        assert world.count("cancel_transfer") == 1

        executor2 = make_executor(store, world, clock)          # «новый процесс» над тем же хранилищем
        outcome = run(executor2.resume("t1"))
        out = saga_result(outcome)
        assert out.status == SAGA_COMPENSATED
        assert out.compensated == ("transfer", "hotel", "flight")
        assert world.count("book_flight") == 1 and world.count("book_hotel") == 1 and world.count("book_transfer") == 1
        assert world.count("cancel_transfer") == 1                # завершённая компенсация не повторилась
        assert world.count("cancel_hotel") == 2                   # упавшая выполнена заново
        assert world.count("cancel_flight") == 1
        assert outcome.activities_replayed >= 4

    def test_interrupted_compensation_reuses_idempotency_key(self):
        world, store, clock, executor = start_trip()
        world.fail["book_transfer"] = -1
        world.crash_in = "cancel_hotel"
        with pytest.raises(SimulatedCrash):
            run(executor.start("t1", "trip", TRIP_INPUT))
        run(make_executor(store, world, clock).resume("t1"))
        keys = world.keys["cancel_hotel"]
        assert len(keys) == 2 and keys[0] == keys[1]
        scheduled = [e for e in make_executor(store, world, clock).history("t1")
                     if e.kind == KIND_ACTIVITY_SCHEDULED and e.name == "cancel_hotel"]
        assert len(scheduled) == 1

    def test_crash_mid_saga_then_resume_continues_forward(self):
        world, store, clock, executor = start_trip()
        world.crash_in = "book_hotel"
        with pytest.raises(SimulatedCrash):
            run(executor.start("t1", "trip", TRIP_INPUT))
        out = saga_result(run(make_executor(store, world, clock).resume("t1")))
        assert out.status == SAGA_COMPLETED
        assert world.count("book_flight") == 1                    # шаг 1 не выполнялся повторно
        assert world.count("book_hotel") == 2
        regs = [e for e in make_executor(store, world, clock).history("t1") if e.name == "saga:register:hotel"]
        assert len(regs) == 1                                     # регистрация записана один раз

    def test_registration_survives_crash_and_is_compensated_after_restart(self):
        # Оркестратор умер посреди book_hotel; после рестарта book_hotel падает с ошибкой.
        # Компенсация отеля была записана ДО действия, поэтому откат её выполнит.
        world, store, clock, executor = start_trip()
        world.crash_in = "book_hotel"
        with pytest.raises(SimulatedCrash):
            run(executor.start("t1", "trip", TRIP_INPUT))
        world.fail["book_hotel"] = -1
        out = saga_result(run(make_executor(store, world, clock).resume("t1")))
        assert out.status == SAGA_COMPENSATED
        assert out.failed_step == "hotel"
        assert out.compensated == ("hotel", "flight")
        assert world.count("cancel_hotel") == 1

    def test_closed_saga_is_not_rerun(self):
        world, store, clock, executor = start_trip()
        world.fail["book_transfer"] = -1
        run(executor.start("t1", "trip", TRIP_INPUT))
        before = dict(world.calls)
        outcome = run(make_executor(store, world, clock).resume("t1"))
        assert outcome.status == STATUS_COMPLETED
        assert world.calls == before


@pytest.mark.unit
class TestApprovalForIrreversible:
    def test_waits_for_approval_before_irreversible_step(self):
        world, _, _, executor = start_trip(steps=TRIP_WITH_PAYMENT)
        outcome = run(executor.start("t1", "trip", TRIP_INPUT))
        assert outcome.status == STATUS_WAITING
        assert outcome.waiting_for == f"signal:{approval_signal('payment')}"
        assert world.count("pay_invoice") == 0
        assert world.count("book_hotel") == 1

    def test_approval_executes_the_step_once(self):
        world, store, clock, executor = start_trip(steps=TRIP_WITH_PAYMENT)
        run(executor.start("t1", "trip", TRIP_INPUT))
        executor.signal("t1", approval_signal("payment"), {"approved": True})
        out = saga_result(run(make_executor(store, world, clock, TRIP_WITH_PAYMENT).resume("t1")))
        assert out.status == SAGA_COMPLETED
        assert out.completed[-1] == "payment"
        assert world.count("pay_invoice") == 1
        assert world.count("book_flight") == 1

    def test_rejection_rolls_back_without_executing_the_step(self):
        world, _, _, executor = start_trip(steps=TRIP_WITH_PAYMENT)
        run(executor.start("t1", "trip", TRIP_INPUT))
        executor.signal("t1", approval_signal("payment"), {"approved": False, "reason": "бюджет не согласован"})
        out = saga_result(run(executor.resume("t1")))
        assert out.status == SAGA_COMPENSATED
        assert out.cause == CAUSE_REJECTED
        assert out.reason == "бюджет не согласован"
        assert out.compensated == ("hotel", "flight")
        assert world.count("pay_invoice") == 0


@pytest.mark.unit
class TestCancellation:
    def test_cancel_waiting_saga_rolls_back_registered_steps(self):
        world, _, _, executor = start_trip(steps=TRIP_WITH_PAYMENT)
        run(executor.start("t1", "trip", TRIP_INPUT))
        outcome = run(cancel_saga(executor, "t1", "пользователь отменил поездку"))
        out = saga_result(outcome)
        assert out.status == SAGA_CANCELLED
        assert out.cause == CAUSE_CANCELLED
        assert out.reason == "пользователь отменил поездку"
        assert out.rolled_back
        assert out.compensated == ("hotel", "flight")
        assert world.count("pay_invoice") == 0

    def test_cancel_between_steps(self):
        world, _, _, executor = start_trip()
        world.hooks["book_hotel"] = lambda: executor.signal("t1", SAGA_CANCEL_SIGNAL, {"reason": "стоп"})
        out = saga_result(run(executor.start("t1", "trip", TRIP_INPUT)))
        assert out.status == SAGA_CANCELLED
        assert out.completed == ("flight", "hotel")               # шаг в полёте дошёл до конца
        assert world.count("book_transfer") == 0                  # следующий шаг не начат
        assert out.compensated == ("hotel", "flight")

    def test_cancel_arriving_while_orchestrator_is_down(self):
        world, store, clock, executor = start_trip()
        world.crash_in = "book_flight"
        with pytest.raises(SimulatedCrash):
            run(executor.start("t1", "trip", TRIP_INPUT))
        restarted = make_executor(store, world, clock)
        restarted.signal("t1", SAGA_CANCEL_SIGNAL, {"reason": "рано"})
        out = saga_result(run(restarted.resume("t1")))
        # Проверка перед шагом flight уже записана («не отменять»), поэтому flight доводится до конца,
        # а отмена срабатывает перед следующим шагом: откатывается то, что успело зарегистрироваться.
        assert out.status == SAGA_CANCELLED
        assert out.compensated == ("flight",)
        assert world.count("book_hotel") == 0

    def test_recorded_cancel_check_is_not_reevaluated_on_replay(self):
        world, store, clock, executor = start_trip(steps=TRIP_WITH_PAYMENT)
        run(executor.start("t1", "trip", TRIP_INPUT))
        executor.signal("t1", SAGA_CANCEL_SIGNAL, {"reason": "поздно"})
        outcome = run(make_executor(store, world, clock, TRIP_WITH_PAYMENT).resume("t1"))
        assert outcome.status == STATUS_WAITING                   # replay не изменил прошлые решения, ошибки недетерминизма нет
        assert world.count("book_flight") == 1

    def test_cancel_failed_compensation_reports_compensation_failed(self):
        world, _, _, executor = start_trip(steps=TRIP_WITH_PAYMENT)
        run(executor.start("t1", "trip", TRIP_INPUT))
        world.fail["cancel_hotel"] = -1
        out = saga_result(run(cancel_saga(executor, "t1", "отмена")))
        assert out.status == SAGA_COMPENSATION_FAILED
        assert out.cause == CAUSE_CANCELLED
        assert out.compensation_failed == ("hotel",)
        assert out.compensated == ("flight",)

    def test_cancel_closed_saga_raises(self):
        _, _, _, executor = start_trip()
        run(executor.start("t1", "trip", TRIP_INPUT))
        with pytest.raises(WorkflowClosedError):
            run(cancel_saga(executor, "t1", "поздно"))

    def test_cancelled_saga_survives_crash_during_rollback(self):
        world, store, clock, executor = start_trip(steps=TRIP_WITH_PAYMENT)
        run(executor.start("t1", "trip", TRIP_INPUT))
        world.crash_in = "cancel_flight"
        with pytest.raises(SimulatedCrash):
            run(cancel_saga(executor, "t1", "отмена"))
        out = saga_result(run(make_executor(store, world, clock, TRIP_WITH_PAYMENT).resume("t1")))
        assert out.status == SAGA_CANCELLED
        assert world.count("cancel_hotel") == 1
        assert world.count("cancel_flight") == 2


@pytest.mark.unit
class TestOutcome:
    def test_roundtrip(self):
        out = SagaOutcome(
            status=SAGA_COMPENSATED,
            cause=CAUSE_STEP_FAILED,
            failed_step="transfer",
            error="boom",
            completed=("flight",),
            compensated=("transfer", "flight"),
            results={"flight": {"id": "FL-1"}},
        )
        assert SagaOutcome.from_dict(out.to_dict()) == out


@pytest.mark.integration
class TestSagaIntegration:
    """Нужен долговечный HistoryStore (SQLite/Postgres) и реальные внешние API. Запускать вручную."""

    def test_with_persistent_store(self):
        pytest.skip("Requires a persistent HistoryStore implementation — run manually")
