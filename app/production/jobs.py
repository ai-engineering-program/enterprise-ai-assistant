from __future__ import annotations

import asyncio
import copy
import hashlib
import json
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any, Protocol

from app.production.contracts import (
    LAYER_AGENT,
    LAYER_GATEWAY,
    RULE_DEADLINE,
    RULE_MISSING_FIELD,
    ContractViolation,
    DeadlineExhausted,
    RequestContext,
)
from app.reliability.vtime import ClockFn, SleepFn
from app.scaling.job_queue import DEFAULT_CLASS, EnqueueResult, Job, LeaseLost

__all__ = [
    "JOB_CLASS_INTERACTIVE",
    "JOB_CLASS_BATCH",
    "CANCEL_USER_LEFT",
    "CANCEL_REMOVED",
    "CANCEL_SIGNALLED",
    "CANCEL_NOOP",
    "CANCEL_KEPT",
    "OUTCOME_DONE",
    "OUTCOME_CANCELLED",
    "OUTCOME_DEADLINE",
    "OUTCOME_BUDGET",
    "OUTCOME_FAILED",
    "OUTCOME_LEASE_LOST",
    "DEFAULT_MAX_STEPS",
    "DEFAULT_HEARTBEAT_S",
    "JobCancelled",
    "UnknownTool",
    "ToolCall",
    "Decision",
    "Tool",
    "AgentPolicy",
    "JobQueueLike",
    "EffectLedger",
    "CheckpointStore",
    "CancelRegistry",
    "ToolExecutor",
    "AgentResult",
    "JobOutcome",
    "initial_state",
    "ctx_to_payload",
    "ctx_from_payload",
    "delivery_key",
    "effect_key",
    "submit_job",
    "request_cancel",
    "handle_disconnect",
    "run_agent",
    "process_next",
]

JOB_CLASS_INTERACTIVE = DEFAULT_CLASS     # "interactive": пользователь ждёт ответ на экране
JOB_CLASS_BATCH = "batch"                 # долгая задача: результат заберут позже

# Причина отмены и результаты request_cancel / handle_disconnect.
CANCEL_USER_LEFT = "user_left"
CANCEL_REMOVED = "removed"        # задача ещё стояла в очереди и снята с неё
CANCEL_SIGNALLED = "signalled"    # задача уже выполняется: воркеру и инструментам отправлен сигнал
CANCEL_NOOP = "noop"              # задачи нет или она уже завершена: делать нечего
CANCEL_KEPT = "kept"              # отключение клиента не отменяет эту задачу (batch)

# Чем закончился прогон агента (AgentResult.status) и обработка задачи воркером (JobOutcome.status).
OUTCOME_DONE = "done"
OUTCOME_CANCELLED = "cancelled"
OUTCOME_DEADLINE = "deadline"
OUTCOME_BUDGET = "budget"
OUTCOME_FAILED = "failed"
OUTCOME_LEASE_LOST = "lease_lost"     # только у JobOutcome: lease потерян, результат принимать нельзя

DEFAULT_MAX_STEPS = 20
DEFAULT_HEARTBEAT_S = 10.0


# ---- типы -----------------------------------------------------------------------------------------------------
class JobCancelled(Exception):
    """Работу остановили по просьбе пользователя или системы. Не ошибка инструмента: повторять нельзя."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


class UnknownTool(KeyError):
    """Агент запросил инструмент, которого нет в реестре."""


@dataclass(frozen=True)
class ToolCall:
    name: str
    args: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Decision:
    """Решение агента на шаге: вызвать инструмент (tool_call) или закончить с ответом final."""

    tool_call: ToolCall | None = None
    final: Any = None
    tokens: int = 0       # сколько токенов стоило само решение (вызов модели)


class Tool(Protocol):
    name: str
    side_effect: bool     # True: инструмент меняет внешний мир (создаёт задачу, отправляет письмо)

    async def run(self, args: Mapping[str, Any], *, idempotency_key: str) -> Any: ...


class AgentPolicy(Protocol):
    """Модель агента: по состоянию решает, что делать дальше. Может быть недетерминированной."""

    async def decide(self, ctx: RequestContext, state: dict[str, Any]) -> Decision: ...


class JobQueueLike(Protocol):
    """Подмножество app.scaling.job_queue.JobQueue, нужное этому модулю."""

    def enqueue(
        self,
        payload: dict[str, Any],
        *,
        tenant: str = ...,
        job_class: str = ...,
        est_tokens: int = ...,
        idempotency_key: str | None = ...,
        ttl_s: float | None = ...,
    ) -> EnqueueResult: ...

    def dequeue(self, worker_id: str, *, visibility_timeout_s: float | None = None) -> Job | None: ...

    def extend_lease(self, job_id: str, worker_id: str, extend_s: float | None = None) -> float: ...

    def ack(self, job_id: str, worker_id: str, result: Any = None) -> Job: ...

    def nack(self, job_id: str, worker_id: str, error: str, *, retry: bool = True) -> Job: ...

    def get(self, job_id: str) -> Job | None: ...

    def cancel(self, job_id: str, reason: str = ...) -> Job | None: ...


@dataclass(frozen=True)
class AgentResult:
    status: str                  # OUTCOME_DONE / CANCELLED / DEADLINE / BUDGET / FAILED
    answer: Any = None
    steps: int = 0               # сколько шагов с инструментами выполнено (с учётом прогона до рестарта)
    resumed: bool = False        # прогон продолжен с checkpoint
    reason: str = ""


@dataclass(frozen=True)
class JobOutcome:
    job_id: str
    status: str                  # OUTCOME_*
    answer: Any = None
    error: str = ""


# ---- готовое хранилище (инфраструктура, не задание) --------------------------------------------------------------
class EffectLedger:
    """Журнал выполненных побочных эффектов: ключ идемпотентности -> результат. Переживает рестарт воркера."""

    def __init__(self) -> None:
        self._done: dict[str, Any] = {}

    def lookup(self, key: str) -> tuple[bool, Any]:
        if key in self._done:
            return True, copy.deepcopy(self._done[key])
        return False, None

    def record(self, key: str, result: Any) -> None:
        self._done.setdefault(key, copy.deepcopy(result))

    def __len__(self) -> int:
        return len(self._done)


class CheckpointStore:
    """Durable-хранилище состояния агента. Состояние проходит через JSON, как в настоящей базе."""

    def __init__(self) -> None:
        self._data: dict[str, str] = {}

    def save(self, job_id: str, state: Mapping[str, Any]) -> None:
        self._data[job_id] = json.dumps(state, sort_keys=True, ensure_ascii=False)

    def load(self, job_id: str) -> dict[str, Any] | None:
        raw = self._data.get(job_id)
        return None if raw is None else json.loads(raw)


def initial_state() -> dict[str, Any]:
    """Пустое состояние агента: ни шагов, ни ожидающего вызова, ни финального ответа."""
    return {"step": 0, "observations": [], "tokens": 0, "pending": None, "final": None}


# ---- транспорт контекста и постановка (задание 1) ---------------------------------------------------------------
def ctx_to_payload(ctx: RequestContext) -> dict[str, Any]:
    # TODO: словарь из всех полей RequestContext, пригодный для json.dumps (path - список, а не кортеж).
    # deadline_at остаётся АБСОЛЮТНЫМ: оставшееся время считается на стороне воркера по общим часам.
    ...


def ctx_from_payload(raw: Mapping[str, Any]) -> RequestContext:
    # TODO: восстановить RequestContext (path снова кортеж). Не хватает обязательного поля ->
    # ContractViolation(LAYER_GATEWAY, RULE_MISSING_FIELD, <имя поля>). Лишние ключи игнорируйте.
    # Необязательные поля (с умолчаниями) можно не передавать. validate() не вызывайте.
    ...


def delivery_key(ctx: RequestContext, request: Mapping[str, Any]) -> str:
    # TODO: ключ идемпотентности ДОСТАВКИ задачи: sha256-hex от канонического JSON
    # (sort_keys=True) из trace_id, tenant, user и request. Один и тот же вход -> один ключ.
    ...


def effect_key(ctx: RequestContext, step: int, tool: str, args: Mapping[str, Any]) -> str:
    # TODO: ключ идемпотентности ПОБОЧНОГО ЭФФЕКТА: sha256-hex от канонического JSON из trace_id, step, tool, args.
    # Только trace_id: срок и расход контекста между попытками меняются, а ключ - нет.
    ...


def submit_job(
    queue: JobQueueLike,
    ctx: RequestContext,
    request: Mapping[str, Any],
    *,
    now: float,
    job_class: str = JOB_CLASS_BATCH,
    idempotency_key: str | None = None,
) -> EnqueueResult:
    # TODO:
    # 1. ttl_s = ctx.deadline_at - now; срок вышел (ttl_s <= 0) -> DeadlineExhausted(LAYER_GATEWAY, RULE_DEADLINE, ...),
    #    очередь не трогаем.
    # 2. payload = {"ctx": ctx_to_payload(ctx), "request": dict(request)}.
    # 3. queue.enqueue(payload, tenant=ctx.tenant, job_class=job_class,
    #    est_tokens = остаток токенов контекста (бюджет минус потрачено, не меньше 0),
    #    idempotency_key = переданный или delivery_key(ctx, request), ttl_s=ttl_s).
    ...


class CancelRegistry:
    """Общий для API и воркеров реестр запросов на отмену (в проде - Redis или таблица в БД)."""

    def __init__(self) -> None:
        # TODO: хранилище причин по job_id и по одному asyncio.Event на задачу
        ...

    def request(self, job_id: str, reason: str = CANCEL_USER_LEFT) -> bool:
        # TODO: зафиксировать отмену и разбудить всех, кто ждёт wait(job_id).
        # Первая причина побеждает: повторный вызов ничего не меняет и возвращает False; первый - True.
        ...

    def reason(self, job_id: str) -> str | None:
        # TODO: причина отмены или None
        ...

    async def wait(self, job_id: str) -> str:
        # TODO: дождаться отмены задачи и вернуть причину (если отмена уже запрошена - вернуться сразу)
        ...


def request_cancel(
    queue: JobQueueLike,
    cancels: CancelRegistry,
    job_id: str,
    reason: str = CANCEL_USER_LEFT,
) -> str:
    # TODO:
    # 1. queue.get(job_id): задачи нет или она в терминальном статусе (job.status.is_terminal) -> CANCEL_NOOP,
    #    реестр не трогаем.
    # 2. Сначала cancels.request(job_id, reason): воркер мог взять задачу между проверкой и снятием с очереди.
    # 3. queue.cancel(job_id, reason): вернула задачу -> CANCEL_REMOVED, иначе (уже выполняется) -> CANCEL_SIGNALLED.
    ...


def handle_disconnect(queue: JobQueueLike, cancels: CancelRegistry, job_id: str) -> str:
    # TODO: пользователь закрыл вкладку. Политика по классу задачи:
    #   - задачи нет или она завершена -> CANCEL_NOOP;
    #   - job_class == JOB_CLASS_INTERACTIVE -> request_cancel(..., CANCEL_USER_LEFT): ответ уже никому не нужен;
    #   - любой другой класс (batch) -> CANCEL_KEPT: результат заберут позже, отмены нет.
    ...


# ---- инструменты и агент (задание 2) ----------------------------------------------------------------------------
class ToolExecutor:
    """Выполняет вызовы инструментов: идемпотентность побочных эффектов, отмена и срок доходят до инструмента."""

    def __init__(
        self,
        tools: Mapping[str, Tool],
        ledger: EffectLedger,
        cancels: CancelRegistry,
        *,
        clock: ClockFn,
    ) -> None:
        self._tools = dict(tools)
        self._ledger = ledger
        self._cancels = cancels
        self._clock = clock

    async def execute(self, ctx: RequestContext, job_id: str, step: int, call: ToolCall) -> Any:
        # TODO:
        # 1. Инструмента нет в реестре -> UnknownTool(call.name).
        # 2. key = effect_key(ctx, step, call.name, call.args).
        #    Инструмент с side_effect и ключ уже в журнале -> вернуть записанный результат, инструмент НЕ вызывать.
        # 3. cancels.reason(job_id) задана -> JobCancelled(reason), инструмент не вызывать.
        #    Срок вышел (ctx.deadline_at - clock() <= 0) -> DeadlineExhausted(LAYER_AGENT, RULE_DEADLINE, ...).
        # 4. Запустить tool.run(dict(call.args), idempotency_key=key) отдельной задачей (asyncio.ensure_future)
        #    и ждать её вместе с cancels.wait(job_id) через asyncio.wait(..., timeout=остаток срока,
        #    return_when=FIRST_COMPLETED).
        #    - первой завершился инструмент -> его результат (исключение инструмента пробрасывается как есть);
        #      если одновременно пришла отмена, результат всё равно принимаем: эффект уже случился;
        #    - первой пришла отмена -> JobCancelled(причина); таймаут -> DeadlineExhausted.
        #    В любом случае недоделанные задачи отменить (task.cancel()) и дождаться их завершения.
        # 5. Инструмент с side_effect: записать результат в журнал под key только при успехе.
        ...


async def run_agent(
    ctx: RequestContext,
    job_id: str,
    policy: AgentPolicy,
    executor: ToolExecutor,
    checkpoints: CheckpointStore,
    cancels: CancelRegistry,
    *,
    clock: ClockFn,
    max_steps: int = DEFAULT_MAX_STEPS,
) -> AgentResult:
    # TODO: цикл агента с checkpoint. state = checkpoints.load(job_id); есть - resumed=True, нет - initial_state().
    # На каждой итерации по порядку:
    #  1. state["final"] не None -> вернуть OUTCOME_DONE с ответом state["final"]["answer"] (повторный запуск после рестарта).
    #  2. cancels.reason(job_id) -> OUTCOME_CANCELLED (reason = причина).
    #  3. ctx.deadline_at - clock() <= 0 -> OUTCOME_DEADLINE.
    #  4. Нет state["pending"]:
    #       - state["step"] >= max_steps -> OUTCOME_FAILED, reason "max_steps";
    #       - decision = await policy.decide(ctx, copy.deepcopy(state)); state["tokens"] += decision.tokens;
    #         tokens > ctx.tokens_budget - ctx.tokens_spent -> OUTCOME_BUDGET;
    #       - decision.tool_call is None -> state["final"] = {"answer": decision.final}; сохранить; вернуть OUTCOME_DONE;
    #       - иначе WRITE-AHEAD: state["pending"] = {"step": state["step"], "name": ..., "args": dict(...)}; сохранить
    #         checkpoint ДО вызова инструмента. После рестарта агент не спрашивает модель заново, а повторяет pending.
    #  5. executor.execute(ctx, job_id, pending["step"], ToolCall(...)). JobCancelled -> OUTCOME_CANCELLED,
    #     DeadlineExhausted -> OUTCOME_DEADLINE (checkpoint не трогаем). Другие исключения не ловите.
    #  6. Успех: добавить {"step", "tool", "result"} в state["observations"], state["step"] += 1,
    #     state["pending"] = None, сохранить checkpoint.
    # В AgentResult: steps = state["step"], resumed - см. выше.
    ...


async def _heartbeat(queue: JobQueueLike, job_id: str, worker_id: str, every_s: float, sleep: SleepFn) -> None:
    """Продлевает lease, пока воркер жив. Готовый помощник: умирает вместе с воркером."""
    while True:
        await sleep(every_s)
        try:
            queue.extend_lease(job_id, worker_id)
        except LeaseLost:
            return


async def process_next(
    queue: JobQueueLike,
    worker_id: str,
    *,
    policy_factory: Callable[[RequestContext, Mapping[str, Any]], AgentPolicy],
    executor: ToolExecutor,
    checkpoints: CheckpointStore,
    cancels: CancelRegistry,
    clock: ClockFn,
    sleep: SleepFn = asyncio.sleep,
    heartbeat_s: float = DEFAULT_HEARTBEAT_S,
) -> JobOutcome | None:
    # TODO: обработать одну задачу.
    # 1. job = queue.dequeue(worker_id); None -> вернуть None.
    # 2. ctx = ctx_from_payload(job.payload["ctx"]); request = job.payload["request"];
    #    policy = policy_factory(ctx, request).
    # 3. Запустить _heartbeat отдельной задачей и гарантированно остановить её в finally (даже при падении воркера).
    # 4. result = await run_agent(...). Исключение Exception -> queue.nack(job_id, worker_id, str(exc)) (повтор
    #    разрешён; следующая попытка продолжит с checkpoint) и JobOutcome(OUTCOME_FAILED, error=...).
    #    BaseException (падение процесса, отмена задачи воркера) НЕ ловить: lease не освобождается, ack/nack не вызываются.
    # 5. Результат -> очередь:
    #      DONE      -> queue.ack(job_id, worker_id, {"status": "done", "answer": ..., "steps": ...});
    #      CANCELLED -> queue.ack(job_id, worker_id, {"status": "cancelled", "reason": ...}) - задача закрыта штатно;
    #      DEADLINE  -> queue.nack(job_id, worker_id, "deadline", retry=False);
    #      BUDGET    -> queue.nack(job_id, worker_id, "budget", retry=False) - повтор не поможет, нужен человек;
    #      FAILED (например max_steps) -> queue.nack(job_id, worker_id, reason, retry=False).
    #    LeaseLost при ack/nack (задачу уже отдали другому) -> JobOutcome(job_id, OUTCOME_LEASE_LOST).
    # 6. Вернуть JobOutcome(job_id, result.status, result.answer, result.reason).
    ...
