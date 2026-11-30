from __future__ import annotations

import asyncio
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Awaitable, Callable, Mapping, Protocol, TypeVar

from app.agents.durable import DurableExecutor, WorkflowClosedError
from app.agents.saga import cancel_saga

__all__ = [
    "PRIORITY_INTERACTIVE",
    "PRIORITY_BATCH",
    "PRIORITIES",
    "KIND_PROVIDER",
    "KIND_TOOL",
    "KIND_TENANT",
    "RUN_QUEUED",
    "RUN_RUNNING",
    "RUN_COMPLETED",
    "RUN_FAILED",
    "RUN_CANCELLED",
    "TERMINAL_STATES",
    "CAUSE_PARENT_FINISHED",
    "ConcurrencyError",
    "BackpressureError",
    "DuplicateRunError",
    "UnknownRunError",
    "RunCancelledError",
    "SchedulerConfig",
    "PoolStats",
    "RunInfo",
    "CancelInfo",
    "CancelReport",
    "CancelHook",
    "SagaCancelHook",
    "reserved_slots",
    "SlotPool",
    "RunHandle",
    "RunContext",
    "Scheduler",
]

T = TypeVar("T")

PRIORITY_INTERACTIVE = "interactive"      # оператор или клиент ждёт ответа
PRIORITY_BATCH = "batch"                  # ночные и фоновые прогоны
PRIORITIES = (PRIORITY_INTERACTIVE, PRIORITY_BATCH)

KIND_PROVIDER = "provider"                # слоты вызовов LLM-провайдера
KIND_TOOL = "tool"                        # слоты вызовов инструмента (CRM, Jira, почта)
KIND_TENANT = "tenant"                    # слоты одновременных прогонов тенанта

RUN_QUEUED = "queued"                     # принят, ждёт слот тенанта
RUN_RUNNING = "running"
RUN_COMPLETED = "completed"
RUN_FAILED = "failed"
RUN_CANCELLED = "cancelled"
TERMINAL_STATES = frozenset({RUN_COMPLETED, RUN_FAILED, RUN_CANCELLED})

CAUSE_PARENT_FINISHED = "parent_finished"  # причина отмены субагента, которого родитель не дождался


class ConcurrencyError(Exception):
    """База ошибок планировщика."""


class BackpressureError(ConcurrencyError):
    """Очередь класса приоритета переполнена: отказываем сразу, не копим работу."""

    def __init__(self, priority: str, queued: int, limit: int):
        super().__init__(f"queue for '{priority}' is full: {queued} queued, limit {limit}")
        self.priority = priority
        self.queued = queued
        self.limit = limit


class DuplicateRunError(ConcurrencyError):
    pass


class UnknownRunError(ConcurrencyError, KeyError):
    pass


class RunCancelledError(ConcurrencyError):
    """Результат прогона запросили, а он был отменён."""

    def __init__(self, run_id: str, reason: str = ""):
        super().__init__(f"run '{run_id}' was cancelled" + (f": {reason}" if reason else ""))
        self.run_id = run_id
        self.reason = reason


@dataclass(frozen=True)
class SchedulerConfig:
    provider_limits: Mapping[str, int] = field(default_factory=dict)
    tool_limits: Mapping[str, int] = field(default_factory=dict)
    tenant_limits: Mapping[str, int] = field(default_factory=dict)
    default_provider_limit: int = 8
    default_tool_limit: int = 4
    default_tenant_limit: int = 4
    interactive_reserve: float = 0.25          # доля слотов каждого пула, недоступная пакетной нагрузке
    max_queued_interactive: int | None = None  # None = без ограничения
    max_queued_batch: int | None = None

    def limit_for(self, kind: str, key: str) -> int:
        if kind == KIND_PROVIDER:
            return self.provider_limits.get(key, self.default_provider_limit)
        if kind == KIND_TOOL:
            return self.tool_limits.get(key, self.default_tool_limit)
        if kind == KIND_TENANT:
            return self.tenant_limits.get(key, self.default_tenant_limit)
        raise ValueError(f"unknown resource kind: {kind!r}")

    def max_queued(self, priority: str) -> int | None:
        return self.max_queued_interactive if priority == PRIORITY_INTERACTIVE else self.max_queued_batch


@dataclass(frozen=True)
class PoolStats:
    capacity: int
    in_use: int
    in_use_interactive: int
    in_use_batch: int
    waiting_interactive: int
    waiting_batch: int
    batch_paused: bool


@dataclass(frozen=True)
class RunInfo:
    run_id: str
    tenant: str
    priority: str
    state: str
    parent_id: str = ""
    started: bool = False
    reason: str = ""
    error: str = ""


@dataclass(frozen=True)
class CancelInfo:
    run_id: str
    tenant: str
    priority: str
    reason: str
    parent_id: str = ""


@dataclass(frozen=True)
class CancelReport:
    run_id: str
    already_finished: bool = False
    cancelled: tuple[str, ...] = ()                       # прогоны поддерева в состоянии cancelled, глубокие первыми
    hook_errors: Mapping[str, str] = field(default_factory=dict)  # run_id -> "ТипОшибки: сообщение"


class CancelHook(Protocol):
    async def on_cancel(self, info: CancelInfo) -> None: ...


class SagaCancelHook:
    def __init__(
        self,
        executor: DurableExecutor,
        workflow_id_of: Callable[[CancelInfo], str | None],
        *,
        cancel_fn: Callable[..., Awaitable[Any]] = cancel_saga,
    ):
        self._executor = executor
        self._workflow_id_of = workflow_id_of
        self._cancel_fn = cancel_fn

    async def on_cancel(self, info: CancelInfo) -> None:
        # TODO: workflow_id = self._workflow_id_of(info); пустой/None -> ничего не делать (у прогона нет саги);
        #   иначе await self._cancel_fn(self._executor, workflow_id, info.reason).
        #   WorkflowClosedError (сага уже завершена, откатывать нечего) — не ошибка; остальные исключения пробросить
        ...


def reserved_slots(capacity: int, fraction: float) -> int:
    # TODO: capacity < 1 или fraction вне [0, 1) -> ValueError;
    #       иначе int(capacity * fraction), но не меньше 0 и не больше capacity - 1
    #       (пакетной нагрузке всегда остаётся хотя бы один слот)
    ...


class SlotPool:
    def __init__(self, name: str, capacity: int, *, reserved_for_interactive: int = 0):
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        if not 0 <= reserved_for_interactive < capacity:
            raise ValueError("reserved_for_interactive must be in [0, capacity)")
        self.name = name
        self.capacity = capacity
        self.reserved_for_interactive = reserved_for_interactive
        self._in_use = {PRIORITY_INTERACTIVE: 0, PRIORITY_BATCH: 0}
        self._waiters: dict[str, deque[asyncio.Future]] = {p: deque() for p in PRIORITIES}
        self._batch_paused = False

    @property
    def in_use(self) -> int:
        return sum(self._in_use.values())

    @property
    def available(self) -> int:
        return self.capacity - self.in_use

    @property
    def batch_limit(self) -> int:
        return self.capacity - self.reserved_for_interactive

    @property
    def batch_paused(self) -> bool:
        return self._batch_paused

    def in_use_by(self, priority: str) -> int:
        return self._in_use[priority]

    def waiting(self, priority: str | None = None) -> int:
        if priority is not None:
            return len(self._waiters[priority])
        return sum(len(q) for q in self._waiters.values())

    def stats(self) -> PoolStats:
        return PoolStats(
            capacity=self.capacity,
            in_use=self.in_use,
            in_use_interactive=self._in_use[PRIORITY_INTERACTIVE],
            in_use_batch=self._in_use[PRIORITY_BATCH],
            waiting_interactive=len(self._waiters[PRIORITY_INTERACTIVE]),
            waiting_batch=len(self._waiters[PRIORITY_BATCH]),
            batch_paused=self._batch_paused,
        )

    @asynccontextmanager
    async def slot(self, priority: str) -> AsyncIterator[None]:
        await self.acquire(priority)
        try:
            yield
        finally:
            self.release(priority)

    def _check_priority(self, priority: str) -> None:
        if priority not in PRIORITIES:
            raise ValueError(f"unknown priority: {priority!r}")

    def _can_grant(self, priority: str) -> bool:
        # TODO: можно ли выдать слот прямо сейчас (очереди не учитываем):
        #   - все capacity слотов заняты -> False
        #   - interactive -> True
        #   - batch -> True, только если пауза не включена и пакетных слотов занято меньше batch_limit
        ...

    def _take(self, priority: str) -> None:
        self._in_use[priority] += 1

    async def acquire(self, priority: str) -> None:
        # TODO: _check_priority(priority).
        #   Быстрый путь (слот берётся без ожидания): в очереди своего класса никого нет, для batch ещё и нет
        #   ожидающих interactive, и _can_grant(priority) -> _take(priority) и выйти.
        #   Иначе: создать Future через asyncio.get_running_loop().create_future(), поставить в хвост
        #   self._waiters[priority] и дождаться его (слот ему выдаёт _dispatch, который сам вызывает _take).
        #   Отмена ожидания (asyncio.CancelledError) — два случая:
        #     - Future уже выполнен и не отменён: слот был выдан, а задачу отменили до пробуждения ->
        #       вернуть слот (release);
        #     - иначе убрать Future из очереди и вызвать _dispatch(): уход ожидающего мог освободить дорогу следующему.
        #   Исключение пробросить дальше.
        ...

    def release(self, priority: str) -> None:
        # TODO: _check_priority; если слот этого класса не занят -> ValueError;
        #       уменьшить счётчик и вызвать _dispatch()
        ...

    def pause_batch(self) -> None:
        # TODO: включить паузу: новые пакетные слоты не выдаются; уже выданные остаются у владельцев
        ...

    def resume_batch(self) -> None:
        # TODO: выключить паузу и раздать слоты ожидающим
        ...

    def _dispatch(self) -> None:
        # TODO: раздать свободные слоты ожидающим. Сначала очередь interactive, затем batch; внутри класса — FIFO.
        #   Голова очереди: Future уже выполнен/отменён -> выбросить и идти дальше; нельзя выдать (_can_grant)
        #   -> остановить обработку этого класса; можно -> убрать из очереди, _take(priority), future.set_result(None).
        #   Если после обработки interactive в его очереди остались ожидающие, batch слотов не получает.
        ...


class RunHandle:
    def __init__(
        self, run_id: str, tenant: str, priority: str, *, parent_id: str = "", on_cancel: CancelHook | None = None
    ):
        self.run_id = run_id
        self.tenant = tenant
        self.priority = priority
        self.parent_id = parent_id
        self.on_cancel = on_cancel
        self.state = RUN_QUEUED
        self.started = False
        self.reason = ""
        self.error = ""
        self.children: list[RunHandle] = []
        self._task: asyncio.Task | None = None
        self._cancel_task: asyncio.Task | None = None
        self._done = asyncio.Event()
        self._value: Any = None
        self._exc: BaseException | None = None

    def done(self) -> bool:
        return self.state in TERMINAL_STATES

    def info(self) -> RunInfo:
        return RunInfo(
            self.run_id, self.tenant, self.priority, self.state, self.parent_id, self.started, self.reason, self.error
        )

    def _mark_running(self) -> None:
        if self.state == RUN_QUEUED:
            self.state = RUN_RUNNING
        self.started = True

    def _finish(self, state: str, *, value: Any = None, exc: BaseException | None = None) -> None:
        if self.done():
            return
        self.state = state
        self._value = value
        self._exc = exc
        if exc is not None:
            self.error = f"{type(exc).__name__}: {exc}"
        self._done.set()

    async def wait(self) -> None:
        await self._done.wait()

    async def result(self) -> Any:
        await self._done.wait()
        if self.state == RUN_COMPLETED:
            return self._value
        if self.state == RUN_CANCELLED:
            raise RunCancelledError(self.run_id, self.reason)
        assert self._exc is not None
        raise self._exc


RunFn = Callable[["RunContext"], Awaitable[Any]]


class RunContext:
    def __init__(self, scheduler: Scheduler, handle: RunHandle):
        self._scheduler = scheduler
        self._handle = handle

    @property
    def run_id(self) -> str:
        return self._handle.run_id

    @property
    def tenant(self) -> str:
        return self._handle.tenant

    @property
    def priority(self) -> str:
        return self._handle.priority

    async def call_model(self, provider: str, fn: Callable[[], Awaitable[T]]) -> T:
        # TODO: взять слот пула (KIND_PROVIDER, provider) с приоритетом прогона (self.priority), выполнить await fn(),
        #       вернуть результат; слот освобождается при любом исходе, включая отмену
        ...

    async def call_tool(self, tool: str, fn: Callable[[], Awaitable[T]], *, uninterruptible: bool = False) -> T:
        # TODO: то же для пула (KIND_TOOL, tool). При uninterruptible=True вызов нельзя прерывать отменой:
        #   запустить fn() отдельной задачей (asyncio.ensure_future) и ждать её через asyncio.shield;
        #   если пришла CancelledError — дождаться завершения вызова (asyncio.wait({inner})), не снимая слот,
        #   забрать исключение вызова, чтобы не было «never retrieved», и пробросить CancelledError дальше.
        ...

    def spawn(self, run_fn: RunFn, *, run_id: str, on_cancel: CancelHook | None = None) -> RunHandle:
        return self._scheduler._spawn_child(self._handle, run_fn, run_id, on_cancel)


class Scheduler:
    def __init__(self, config: SchedulerConfig | None = None):
        self.config = config or SchedulerConfig()
        self._pools: dict[tuple[str, str], SlotPool] = {}
        self._runs: dict[str, RunHandle] = {}
        self._batch_paused = False

    def pool(self, kind: str, key: str) -> SlotPool:
        pool = self._pools.get((kind, key))
        if pool is None:
            capacity = self.config.limit_for(kind, key)
            pool = SlotPool(
                f"{kind}:{key}", capacity, reserved_for_interactive=reserved_slots(capacity, self.config.interactive_reserve)
            )
            if self._batch_paused:
                pool.pause_batch()
            self._pools[(kind, key)] = pool
        return pool

    def stats(self) -> dict[str, PoolStats]:
        return {pool.name: pool.stats() for pool in self._pools.values()}

    def pause_batch(self) -> None:
        self._batch_paused = True
        for pool in self._pools.values():
            pool.pause_batch()

    def resume_batch(self) -> None:
        self._batch_paused = False
        for pool in self._pools.values():
            pool.resume_batch()

    def get(self, run_id: str) -> RunHandle:
        try:
            return self._runs[run_id]
        except KeyError:
            raise UnknownRunError(run_id) from None

    def runs(self) -> list[RunInfo]:
        return [h.info() for h in self._runs.values()]

    def unfinished(self, *, tenant: str | None = None, priority: str | None = None) -> list[RunInfo]:
        # TODO: RunInfo всех прогонов (включая субагентов) не в терминальном состоянии, в порядке регистрации;
        #       необязательные фильтры по tenant и priority
        ...

    async def join(self) -> None:
        while True:
            pending = [h for h in self._runs.values() if not h.done()]
            if not pending:
                return
            await asyncio.gather(*(h.wait() for h in pending))

    # --- запуск -------------------------------------------------------------------------------------------------

    def submit(
        self,
        run_fn: RunFn,
        *,
        run_id: str,
        tenant: str,
        priority: str = PRIORITY_INTERACTIVE,
        on_cancel: CancelHook | None = None,
    ) -> RunHandle:
        # TODO: 1) priority вне PRIORITIES -> ValueError; run_id уже есть -> DuplicateRunError.
        #   2) Backpressure: limit = self.config.max_queued(priority); если он задан и прогонов корневого уровня
        #      (без parent_id) этого класса приоритета в состоянии RUN_QUEUED уже не меньше limit ->
        #      BackpressureError(priority, queued, limit); отказанный прогон НЕ регистрируется.
        #   3) Создать RunHandle(run_id, tenant, priority, on_cancel=on_cancel), записать в self._runs,
        #      запустить asyncio.create_task(self._run_root(handle, run_fn)), сохранить задачу в handle._task, вернуть handle.
        ...

    def _spawn_child(self, parent: RunHandle, run_fn: RunFn, run_id: str, on_cancel: CancelHook | None) -> RunHandle:
        # TODO: run_id уже есть -> DuplicateRunError. Субагент наследует tenant и priority родителя и НЕ берёт слот
        #   тенанта (его держит родитель: иначе при лимите 1 родитель ждал бы ребёнка, а ребёнок слот — урок 7.1).
        #   Создать RunHandle с parent_id=parent.run_id, пометить запущенным (_mark_running), записать в self._runs
        #   и в parent.children, запустить задачу self._run_body(child, run_fn) и сохранить её в child._task.
        ...

    async def _run_root(self, handle: RunHandle, run_fn: RunFn) -> None:
        # TODO: взять слот пула (KIND_TENANT, handle.tenant) с приоритетом прогона; внутри слота — handle._mark_running()
        #   и await self._run_body(handle, run_fn). CancelledError: handle._finish(RUN_CANCELLED) и пробросить
        #   (задача могла быть отменена, пока ждала слот тенанта).
        ...

    async def _run_body(self, handle: RunHandle, run_fn: RunFn) -> None:
        # TODO: ctx = RunContext(self, handle); value = await run_fn(ctx).
        #   - CancelledError: отменить задачи ещё не завершённых детей (task.cancel()), завершить их и сам прогон
        #     как RUN_CANCELLED (handle._finish), пробросить CancelledError;
        #   - другое исключение Exception -> исход RUN_FAILED с этим исключением;
        #   - успех -> исход RUN_COMPLETED со значением.
        #   При исходе «успех» или «ошибка» прогон не оставляет сирот: каждого незавершённого ребёнка отменить через
        #   await self.cancel(child.run_id, CAUSE_PARENT_FINISHED) и только затем handle._finish(...) с исходом.
        ...

    # --- отмена -------------------------------------------------------------------------------------------------

    def _subtree(self, handle: RunHandle) -> list[RunHandle]:
        out: list[RunHandle] = []
        for child in handle.children:
            out.extend(self._subtree(child))
        out.append(handle)
        return out

    async def cancel(self, run_id: str, reason: str = "") -> CancelReport:
        # TODO: handle = self.get(run_id) (неизвестный -> UnknownRunError).
        #   - Отмена этого прогона уже идёт (handle._cancel_task есть и не завершена) -> дождаться её и вернуть тот же
        #     отчёт (await asyncio.shield(...): отмена вызывающего не должна прерывать откат).
        #   - Прогон уже в терминальном состоянии -> CancelReport(run_id, already_finished=True).
        #   - Иначе создать handle._cancel_task = asyncio.create_task(self._do_cancel(handle, reason)) и вернуть
        #     результат через shield.
        ...

    async def _do_cancel(self, root: RunHandle, reason: str) -> CancelReport:
        # TODO: 1) subtree = незавершённые прогоны поддерева в порядке self._subtree(root) (дети раньше родителя);
        #      запомнить для каждого, стартовал ли он (handle.started), и записать handle.reason = reason.
        #   2) Отменить задачи (task.cancel()) и дождаться их остановки: asyncio.gather(..., return_exceptions=True).
        #      К этому моменту finally-блоки выполнены, слоты семафоров свободны.
        #   3) Задача, отменённая до первого шага, тело не запускала и сама себя не завершит: для каждого прогона
        #      поддерева вызвать handle._finish(RUN_CANCELLED) (повторный вызов безвреден).
        #   4) Хуки on_cancel — по порядку subtree, только для прогонов в состоянии RUN_CANCELLED, которые стартовали
        #      и у которых хук задан: await handle.on_cancel.on_cancel(CancelInfo(run_id, tenant, priority, reason,
        #      parent_id)). Исключение Exception хука -> errors[run_id] = "ТипОшибки: сообщение", остальные хуки
        #      всё равно выполняются.
        #   5) Вернуть CancelReport(root.run_id, cancelled=<run_id прогонов поддерева в состоянии RUN_CANCELLED>,
        #      hook_errors=errors).
        ...
