from __future__ import annotations

import inspect
import json
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Mapping, Protocol

__all__ = [
    "KIND_WORKFLOW_STARTED",
    "KIND_ACTIVITY_SCHEDULED",
    "KIND_ACTIVITY_COMPLETED",
    "KIND_ACTIVITY_FAILED",
    "KIND_TIMER_STARTED",
    "KIND_TIMER_FIRED",
    "KIND_SIGNAL_RECEIVED",
    "KIND_SIGNAL_CONSUMED",
    "KIND_MARKER",
    "KIND_WORKFLOW_COMPLETED",
    "KIND_WORKFLOW_FAILED",
    "STATUS_COMPLETED",
    "STATUS_WAITING",
    "STATUS_FAILED",
    "IDEMPOTENCY_KEY_FIELD",
    "ClockFn",
    "ActivityFn",
    "WorkflowFn",
    "HistoryEvent",
    "HistoryStore",
    "InMemoryHistoryStore",
    "EventJournal",
    "RunOutcome",
    "WorkflowContext",
    "DurableExecutor",
    "DurableError",
    "HistoryConflictError",
    "NondeterminismError",
    "ActivityError",
    "UnknownWorkflowError",
    "UnknownActivityError",
    "WorkflowAlreadyStartedError",
    "WorkflowClosedError",
    "WorkflowSuspended",
    "normalize",
    "error_text",
]

# Типы событий журнала. Журнал append-only: событие, однажды записанное, не меняется.
KIND_WORKFLOW_STARTED = "workflow_started"          # name = тип workflow, data = {"input": ...}
KIND_ACTIVITY_SCHEDULED = "activity_scheduled"      # перед вызовом: data = {"command", "payload", "idempotency_key"}
KIND_ACTIVITY_COMPLETED = "activity_completed"      # data = {"command", "result"}
KIND_ACTIVITY_FAILED = "activity_failed"            # data = {"command", "error"}
KIND_TIMER_STARTED = "timer_started"                # data = {"command", "seconds", "fire_at"}
KIND_TIMER_FIRED = "timer_fired"                    # data = {"command"}
KIND_SIGNAL_RECEIVED = "signal_received"            # пришёл снаружи: data = {"payload"}
KIND_SIGNAL_CONSUMED = "signal_consumed"            # workflow забрал: data = {"command", "received_seq", "payload"}
KIND_MARKER = "marker"                              # запись кода workflow (компенсации саги и т. п.): data = {"command", "value"}
KIND_WORKFLOW_COMPLETED = "workflow_completed"      # data = {"result"}
KIND_WORKFLOW_FAILED = "workflow_failed"            # data = {"error"}

STATUS_COMPLETED = "completed"
STATUS_WAITING = "waiting"
STATUS_FAILED = "failed"

# Под этим ключом activity получает ключ идемпотентности в копии своего payload.
IDEMPOTENCY_KEY_FIELD = "_idempotency_key"

ClockFn = Callable[[], float]
# Activity получает словарь (как инструменты в loop.py) и возвращает JSON-совместимый результат; может быть async.
ActivityFn = Callable[[Mapping[str, Any]], Any]
# Код workflow: async-функция (контекст, вход) -> результат.
WorkflowFn = Callable[["WorkflowContext", Any], Awaitable[Any]]


class DurableError(Exception):
    pass


class HistoryConflictError(DurableError):
    """Запись с неверным seq: кто-то другой уже дописал в этот журнал."""


class NondeterminismError(DurableError):
    """Код workflow при replay сделал не то, что записано в истории."""


class ActivityError(DurableError):
    def __init__(self, activity: str, error: str) -> None:
        super().__init__(f"{activity}: {error}")
        self.activity = activity
        self.error = error


class UnknownWorkflowError(DurableError, KeyError):
    pass


class UnknownActivityError(DurableError, KeyError):
    pass


class WorkflowAlreadyStartedError(DurableError, ValueError):
    pass


class WorkflowClosedError(DurableError, RuntimeError):
    pass


class WorkflowSuspended(BaseException):
    """Служебный сигнал «процесс ждёт». Наследует BaseException, чтобы `except Exception` в коде workflow его не проглотил."""

    def __init__(self, waiting_for: str, wake_at: float | None = None) -> None:
        super().__init__(waiting_for)
        self.waiting_for = waiting_for
        self.wake_at = wake_at


def normalize(value: Any) -> Any:
    """Приводит значение к тому виду, в каком оно вернётся из журнала (JSON-цикл)."""
    return json.loads(json.dumps(value, ensure_ascii=False))


def error_text(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


@dataclass(frozen=True)
class HistoryEvent:
    seq: int                                   # 1, 2, 3, ... без пропусков внутри одного workflow
    kind: str
    name: str = ""
    data: Mapping[str, Any] = field(default_factory=dict)
    at: float = 0.0                            # показание инъецированных часов

    def to_dict(self) -> dict[str, Any]:
        return {"seq": self.seq, "kind": self.kind, "name": self.name, "data": dict(self.data), "at": self.at}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> HistoryEvent:
        return cls(
            seq=int(raw["seq"]),
            kind=str(raw["kind"]),
            name=str(raw.get("name", "")),
            data=dict(raw.get("data", {})),
            at=float(raw.get("at", 0.0)),
        )


class HistoryStore(Protocol):
    """Хранилище журналов. Реализации: in-memory (ниже), файл, SQLite, Postgres."""

    def append(self, workflow_id: str, event: HistoryEvent) -> None: ...

    def load(self, workflow_id: str) -> list[HistoryEvent]: ...

    def workflow_ids(self) -> list[str]: ...


class InMemoryHistoryStore:
    def __init__(self) -> None:
        # workflow_id -> список JSON-строк. Строки, а не объекты: хранилище ведёт себя как настоящая БД.
        self._rows: dict[str, list[str]] = {}

    def append(self, workflow_id: str, event: HistoryEvent) -> None:
        # TODO: если event.seq != len(уже записанных) + 1 -> HistoryConflictError (ничего не записывать)
        # TODO: сохранить json.dumps(event.to_dict(), ensure_ascii=False) в self._rows[workflow_id]
        #       (недопустимое для JSON значение -> TypeError от json.dumps, журнал при этом не меняется)
        ...

    def load(self, workflow_id: str) -> list[HistoryEvent]:
        # TODO: вернуть НОВЫЙ список событий, разобранных из JSON-строк; неизвестный workflow_id -> []
        ...

    def workflow_ids(self) -> list[str]:
        # TODO: идентификаторы workflow в порядке первой записи
        ...


class EventJournal:
    """Журнал одного workflow. Публичный API: им пользуется исполнитель, а в уроке 7.3 — сага."""

    def __init__(self, store: HistoryStore, workflow_id: str, *, clock: ClockFn = time.time) -> None:
        self._store = store
        self.workflow_id = workflow_id
        self._clock = clock

    def append(self, kind: str, name: str = "", data: Mapping[str, Any] | None = None) -> HistoryEvent:
        # TODO: пустой/нестроковый kind -> ValueError; seq = число уже записанных событий + 1;
        #       at = self._clock() (ровно один вызов); data копируется (None -> {});
        #       записать через store.append и вернуть событие. Произвольные kind разрешены (расширяемость).
        ...

    def history(self) -> tuple[HistoryEvent, ...]:
        # TODO: все события по порядку seq
        ...

    def events_of(self, kind: str, name: str | None = None) -> list[HistoryEvent]:
        # TODO: события данного типа (и, если name не None, с данным именем) в порядке seq
        ...

    def __len__(self) -> int:
        # TODO: число событий
        ...


@dataclass(frozen=True)
class RunOutcome:
    workflow_id: str
    status: str                               # STATUS_COMPLETED / STATUS_WAITING / STATUS_FAILED
    result: Any = None
    error: str = ""
    waiting_for: str = ""                     # "signal:<имя>" или "timer:<имя>"
    wake_at: float | None = None              # для таймера: когда он сработает по часам
    activities_executed: int = 0              # реально вызвано в ЭТОМ прогоне
    activities_replayed: int = 0              # взято из истории в этом прогоне

    @property
    def done(self) -> bool:
        return self.status in (STATUS_COMPLETED, STATUS_FAILED)


class WorkflowContext:
    """Единственный способ для кода workflow взаимодействовать с миром. Всё, что имеет побочный эффект или
    недетерминировано (LLM, инструменты, время, ожидание), проходит через команды контекста."""

    def __init__(
        self,
        journal: EventJournal,
        activities: Mapping[str, ActivityFn],
        history: tuple[HistoryEvent, ...],
        *,
        clock: ClockFn = time.time,
    ) -> None:
        self.journal = journal
        self.workflow_id = journal.workflow_id
        self._activities = activities
        self._history = history                    # снимок на начало прогона
        self._clock = clock
        self._cursor = 0                           # номер следующей команды в порядке кода workflow
        self._consumed: set[int] = {               # seq сигналов, которые workflow уже забрал
            int(e.data["received_seq"]) for e in history if e.kind == KIND_SIGNAL_CONSUMED
        }
        self.executed = 0                          # activity, вызванные вживую
        self.replayed = 0                          # результаты, подставленные из истории

    def idempotency_key(self, command: int) -> str:
        return f"{self.workflow_id}:{command}"

    def _next_command(self, name: str, kinds: tuple[str, ...]) -> tuple[int, list[HistoryEvent]]:
        # TODO: взять номер команды из self._cursor и увеличить курсор;
        #       recorded = события снимка с data["command"] == номер, в порядке seq;
        #       если recorded не пуст и (recorded[0].kind not in kinds или recorded[0].name != name)
        #       -> NondeterminismError (код workflow изменился, а история — нет);
        #       вернуть (номер, recorded)
        ...

    async def activity(self, name: str, payload: Mapping[str, Any] | None = None) -> Any:
        # TODO: см. exercise_2 — replay результата, запись SCHEDULED до вызова, COMPLETED/FAILED после
        ...

    async def timer(self, name: str, seconds: float) -> None:
        # TODO: seconds < 0 -> ValueError; fire_at записывается в историю один раз и при replay НЕ пересчитывается;
        #       сработал (clock() >= fire_at) -> TIMER_FIRED и возврат; иначе raise WorkflowSuspended("timer:<name>", fire_at)
        ...

    async def wait_signal(self, name: str) -> Any:
        # TODO: уже забранный сигнал -> payload из истории; иначе первый непотреблённый SIGNAL_RECEIVED с этим именем
        #       (FIFO) -> записать SIGNAL_CONSUMED и вернуть payload; сигнала нет -> raise WorkflowSuspended("signal:<name>")
        ...

    async def record(self, name: str, value: Any = None) -> Any:
        # TODO: команда-маркер: при replay вернуть записанное value, иначе записать KIND_MARKER и вернуть normalize(value)
        ...


class DurableExecutor:
    def __init__(
        self,
        store: HistoryStore,
        workflows: Mapping[str, WorkflowFn],
        activities: Mapping[str, ActivityFn],
        *,
        clock: ClockFn = time.time,
    ) -> None:
        self._store = store
        self._workflows = workflows
        self._activities = activities
        self._clock = clock

    def journal(self, workflow_id: str) -> EventJournal:
        return EventJournal(self._store, workflow_id, clock=self._clock)

    def history(self, workflow_id: str) -> tuple[HistoryEvent, ...]:
        return self.journal(workflow_id).history()

    async def start(self, workflow_id: str, workflow: str, input: Any = None) -> RunOutcome:
        # TODO: неизвестный тип workflow -> UnknownWorkflowError; история уже есть -> WorkflowAlreadyStartedError;
        #       записать KIND_WORKFLOW_STARTED (name=workflow, data={"input": normalize(input)}) и вернуть await self.resume(...)
        ...

    async def resume(self, workflow_id: str) -> RunOutcome:
        # TODO: пустая история -> UnknownWorkflowError; закрытый workflow -> исход из истории БЕЗ запуска кода;
        #       иначе replay: WorkflowContext + запуск кода workflow, WorkflowSuspended -> STATUS_WAITING,
        #       исключение кода -> KIND_WORKFLOW_FAILED, успех -> KIND_WORKFLOW_COMPLETED; NondeterminismError пробрасывается
        ...

    def signal(self, workflow_id: str, name: str, payload: Any = None) -> HistoryEvent:
        # TODO: нет workflow -> UnknownWorkflowError; workflow закрыт -> WorkflowClosedError;
        #       записать KIND_SIGNAL_RECEIVED (name, data={"payload": normalize(payload)}); код workflow не запускается
        ...
