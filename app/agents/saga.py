from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from app.agents.durable import (
    STATUS_WAITING,
    ActivityError,
    DurableExecutor,
    RunOutcome,
    WorkflowContext,
    WorkflowFn,
    KIND_SIGNAL_RECEIVED,
)

__all__ = [
    "EFFECT_READ",
    "EFFECT_REVERSIBLE_WRITE",
    "EFFECT_IRREVERSIBLE",
    "EFFECT_CLASSES",
    "SAGA_COMPLETED",
    "SAGA_COMPENSATED",
    "SAGA_CANCELLED",
    "SAGA_COMPENSATION_FAILED",
    "CAUSE_STEP_FAILED",
    "CAUSE_CANCELLED",
    "CAUSE_REJECTED",
    "SAGA_CANCEL_SIGNAL",
    "APPROVAL_SIGNAL_PREFIX",
    "DEFAULT_COMPENSATION_ATTEMPTS",
    "SagaStep",
    "SagaOutcome",
    "SagaDefinitionError",
    "approval_signal",
    "validate_saga",
    "compensation_plan",
    "run_saga",
    "make_saga_workflow",
    "cancel_saga",
]

# Классы побочных эффектов из урока 2.3 (app/agents/tool_safety.py). Здесь заведены локально
# с теми же строковыми значениями: модуль не зависит от tool_safety.py.
EFFECT_READ = "read"
EFFECT_REVERSIBLE_WRITE = "reversible_write"
EFFECT_IRREVERSIBLE = "irreversible"
EFFECT_CLASSES = (EFFECT_READ, EFFECT_REVERSIBLE_WRITE, EFFECT_IRREVERSIBLE)

# Итоговые статусы саги (это НЕ статусы DurableExecutor: workflow с откатом завершается «успешно»).
SAGA_COMPLETED = "completed"                        # все шаги выполнены
SAGA_COMPENSATED = "compensated"                    # шаг упал или действие отклонено, все компенсации выполнены
SAGA_CANCELLED = "cancelled"                        # отменена снаружи, все компенсации выполнены
SAGA_COMPENSATION_FAILED = "compensation_failed"    # хотя бы одну компенсацию выполнить не удалось: нужен человек

CAUSE_STEP_FAILED = "step_failed"
CAUSE_CANCELLED = "cancelled"
CAUSE_REJECTED = "rejected"

SAGA_CANCEL_SIGNAL = "saga.cancel"
APPROVAL_SIGNAL_PREFIX = "saga.approve:"
DEFAULT_COMPENSATION_ATTEMPTS = 3

_REGISTER = "saga:register:"
_CANCEL_CHECK = "saga:cancel_check:"
_ROLLBACK = "saga:rollback"
_COMP_FAILED = "saga:compensation_failed:"


class SagaDefinitionError(ValueError):
    """Описание саги некорректно: ошибка кода, а не сбой прогона."""


@dataclass(frozen=True)
class SagaStep:
    name: str
    action: str                                     # имя activity, выполняющей действие
    compensation: str | None = None                 # имя activity-компенсации
    effect: str = EFFECT_REVERSIBLE_WRITE


@dataclass(frozen=True)
class SagaOutcome:
    status: str
    cause: str = ""                                 # "" для completed
    reason: str = ""
    failed_step: str = ""
    error: str = ""
    completed: tuple[str, ...] = ()
    compensated: tuple[str, ...] = ()
    compensation_failed: tuple[str, ...] = ()
    results: Mapping[str, Any] = field(default_factory=dict)

    @property
    def rolled_back(self) -> bool:
        return self.status in (SAGA_COMPENSATED, SAGA_CANCELLED)

    @property
    def needs_attention(self) -> bool:
        return self.status == SAGA_COMPENSATION_FAILED

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "cause": self.cause,
            "reason": self.reason,
            "failed_step": self.failed_step,
            "error": self.error,
            "completed": list(self.completed),
            "compensated": list(self.compensated),
            "compensation_failed": list(self.compensation_failed),
            "results": dict(self.results),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> SagaOutcome:
        return cls(
            status=str(raw["status"]),
            cause=str(raw.get("cause", "")),
            reason=str(raw.get("reason", "")),
            failed_step=str(raw.get("failed_step", "")),
            error=str(raw.get("error", "")),
            completed=tuple(raw.get("completed", ())),
            compensated=tuple(raw.get("compensated", ())),
            compensation_failed=tuple(raw.get("compensation_failed", ())),
            results=dict(raw.get("results", {})),
        )


def approval_signal(step_name: str) -> str:
    return f"{APPROVAL_SIGNAL_PREFIX}{step_name}"


def validate_saga(steps: Sequence[SagaStep]) -> None:
    # TODO: проверить описание саги, при нарушении — SagaDefinitionError, в сообщении имя шага:
    #   - пустой список шагов; пустое или повторяющееся имя шага; неизвестный класс эффекта;
    #   - reversible_write без compensation; read или irreversible С compensation;
    #   - reversible_write после irreversible-шага (компенсируемые действия — только до точки невозврата);
    #     read и irreversible после irreversible допустимы
    ...


def compensation_plan(steps: Sequence[SagaStep], registered: Sequence[str]) -> list[SagaStep]:
    # TODO: шаги в порядке, ОБРАТНОМ порядку регистрации (registered — имена в порядке регистрации);
    #       шаги без compensation пропустить; неизвестное имя -> ValueError; входной список не менять
    ...


def _cancel_request(ctx: WorkflowContext) -> dict[str, Any]:
    events = ctx.journal.events_of(KIND_SIGNAL_RECEIVED, SAGA_CANCEL_SIGNAL)
    if not events:
        return {"cancel": False, "reason": ""}
    return {"cancel": True, "reason": str(events[0].data.get("payload", {}).get("reason", ""))}


async def run_saga(
    ctx: WorkflowContext,
    steps: Sequence[SagaStep],
    input: Any = None,
    *,
    max_compensation_attempts: int = DEFAULT_COMPENSATION_ATTEMPTS,
) -> dict[str, Any]:
    # TODO: max_compensation_attempts < 1 -> ValueError; validate_saga(steps).
    #
    # Прямой ход. Для каждого шага по порядку:
    #   1. проверка отмены: check = await ctx.record("saga:cancel_check:<имя>", _cancel_request(ctx));
    #      check["cancel"] -> cause = CAUSE_CANCELLED, reason из check, выйти из цикла
    #      (результат проверки записывается в журнал, поэтому при replay он не пересматривается)
    #   2. irreversible: decision = await ctx.wait_signal(approval_signal(имя)); если decision["approved"] ложно ->
    #      cause = CAUSE_CANCELLED, если decision.get("cancelled"), иначе CAUSE_REJECTED; reason из decision; выйти
    #   3. если у шага есть compensation: ДО действия — await ctx.record("saga:register:<имя>",
    #      {"compensation": ..., "effect": ...}) и добавить имя в список зарегистрированных
    #   4. await ctx.activity(step.action, {"input": input, "results": dict(results)}); результат — в results[имя],
    #      имя — в completed. ActivityError -> cause = CAUSE_STEP_FAILED, failed_step, error = exc.error; выйти
    #
    # Все шаги прошли -> SagaOutcome(status=SAGA_COMPLETED, completed=..., results=...).to_dict()
    #
    # Откат. Сначала await ctx.record("saga:rollback", {"cause", "reason", "failed_step"}).
    # Затем для каждого шага из compensation_plan(steps, registered) (в том числе для упавшего шага):
    #   payload = {"input": input, "results": dict(results), "step": имя,
    #              "outcome": "completed" если шаг в completed, иначе "failed"}
    #   до max_compensation_attempts вызовов ctx.activity(step.compensation, payload); ActivityError -> следующая попытка.
    #   Исчерпали попытки -> имя в compensation_failed, await ctx.record("saga:compensation_failed:<имя>",
    #   {"error": последняя ошибка, "attempts": ...}) и ПРОДОЛЖИТЬ откат остальных шагов.
    # Статус: есть compensation_failed -> SAGA_COMPENSATION_FAILED; иначе cause == CAUSE_CANCELLED -> SAGA_CANCELLED;
    #         иначе SAGA_COMPENSATED. Вернуть SagaOutcome(...).to_dict().
    ...


def make_saga_workflow(
    steps: Sequence[SagaStep], *, max_compensation_attempts: int = DEFAULT_COMPENSATION_ATTEMPTS
) -> WorkflowFn:
    async def workflow(ctx: WorkflowContext, input: Any) -> dict[str, Any]:
        return await run_saga(ctx, steps, input, max_compensation_attempts=max_compensation_attempts)

    return workflow


async def cancel_saga(executor: DurableExecutor, workflow_id: str, reason: str = "") -> RunOutcome:
    # TODO: записать сигнал SAGA_CANCEL_SIGNAL с {"reason": reason} (закрытая сага -> WorkflowClosedError пробрасывается),
    #       выполнить resume. Если сага стоит в ожидании одобрения (outcome.status == STATUS_WAITING и
    #       outcome.waiting_for начинается с "signal:" + APPROVAL_SIGNAL_PREFIX) — отправить на это ожидание сигнал
    #       {"approved": False, "cancelled": True, "reason": reason} и снова resume. Вернуть последний RunOutcome.
    ...
