from __future__ import annotations

import asyncio
import math
from collections import deque
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.reliability.deadline import DEADLINE_HEADER, remaining_s as context_remaining_s
from app.reliability.vtime import ClockFn

__all__ = [
    "DISCIPLINE_FIFO",
    "DISCIPLINE_LIFO",
    "DISCIPLINES",
    "ACTION_ADMIT",
    "ACTION_QUEUE",
    "ACTION_REJECT",
    "REASON_QUEUE_FULL",
    "REASON_DEADLINE",
    "REASON_WAIT_TIMEOUT",
    "REASON_EVICTED",
    "REASONS",
    "EVENT_ADMITTED",
    "EVENT_REJECTED",
    "EVENT_COMPLETED",
    "DEFAULT_RETRY_MIN_S",
    "DEFAULT_RETRY_MAX_S",
    "AdmissionRejected",
    "Verdict",
    "AdmissionEvent",
    "AdmissionStats",
    "ConcurrencyLimit",
    "HoldTimeEstimator",
    "Ticket",
    "AdmissionController",
    "expected_wait_s",
    "retry_after_seconds",
    "decide_admission",
    "parse_deadline_header",
    "rejection_response",
    "make_admission_dependency",
    "install_admission",
]

DISCIPLINE_FIFO = "fifo"
DISCIPLINE_LIFO = "lifo"
DISCIPLINES = (DISCIPLINE_FIFO, DISCIPLINE_LIFO)

ACTION_ADMIT = "admit"
ACTION_QUEUE = "queue"
ACTION_REJECT = "reject"

REASON_QUEUE_FULL = "queue_full"
REASON_DEADLINE = "deadline"
REASON_WAIT_TIMEOUT = "wait_timeout"
REASON_EVICTED = "evicted"
REASONS = (REASON_QUEUE_FULL, REASON_DEADLINE, REASON_WAIT_TIMEOUT, REASON_EVICTED)

EVENT_ADMITTED = "admitted"
EVENT_REJECTED = "rejected"
EVENT_COMPLETED = "completed"

DEFAULT_RETRY_MIN_S = 1
DEFAULT_RETRY_MAX_S = 60

_TOL = 1e-9


class AdmissionRejected(Exception):
    def __init__(
        self, reason: str, retry_after_s: int, *, expected_wait_s: float = 0.0, waited_s: float = 0.0
    ) -> None:
        super().__init__(f"admission: {reason} (retry after {retry_after_s} s)")
        self.reason = reason
        self.retry_after_s = retry_after_s
        self.expected_wait_s = expected_wait_s
        self.waited_s = waited_s


@dataclass(frozen=True)
class Verdict:
    action: str
    reason: str | None = None
    expected_wait_s: float = 0.0
    evict_oldest: bool = False


@dataclass(frozen=True)
class AdmissionEvent:
    kind: str
    at: float
    reason: str | None = None
    waited_s: float = 0.0
    duration_s: float = 0.0
    ok: bool = True
    in_flight: int = 0
    waiting: int = 0
    limit: int = 0


@dataclass(frozen=True)
class AdmissionStats:
    in_flight: int
    waiting: int
    limit: int
    admitted: int
    queued: int
    completed: int
    failed: int
    rejected: dict[str, int]
    wait_total_s: float
    mean_hold_s: float

    @property
    def rejected_total(self) -> int:
        return sum(self.rejected.values())

    @property
    def rejected_share(self) -> float:
        decided = self.admitted + self.rejected_total
        return self.rejected_total / decided if decided else 0.0


def _finite(**values: float) -> None:
    for name, value in values.items():
        if math.isnan(value) or math.isinf(value):
            raise ValueError(f"{name} должен быть конечным числом, получено {value}")


def expected_wait_s(
    *, in_flight: int, waiting: int, limit: int, mean_hold_s: float, discipline: str = DISCIPLINE_FIFO
) -> float:
    # TODO: limit < 1, in_flight < 0, waiting < 0, неизвестная discipline, mean_hold_s <= 0, NaN или бесконечность
    #       -> ValueError (_finite уже готов)
    # TODO: свободный слот и никого в очереди (in_flight < limit и waiting == 0) -> 0.0
    # TODO: иначе закон Литтла: (ahead + 1) * mean_hold_s / limit, где ahead = waiting для FIFO
    #       и 0 для LIFO (новый запрос встаёт в голову очереди)
    ...


def retry_after_seconds(
    wait_s: float,
    *,
    minimum: int = DEFAULT_RETRY_MIN_S,
    maximum: int = DEFAULT_RETRY_MAX_S,
    jitter: float = 0.0,
    rng: Callable[[], float] | None = None,
) -> int:
    # TODO: wait_s < 0, NaN или бесконечность, minimum < 1, maximum < minimum, jitter < 0 -> ValueError
    # TODO: base = wait_s * (1 + jitter * draw), draw = rng() или 0.0, если rng не передан
    # TODO: результат = целое число секунд ceil(round(base, 9)) (округление до 9 знаков убирает шум float),
    #       зажатое в [minimum, maximum]
    ...


def decide_admission(
    *,
    in_flight: int,
    waiting: int,
    limit: int,
    max_waiting: int,
    mean_hold_s: float,
    remaining_s: float | None = None,
    service_s: float = 0.0,
    discipline: str = DISCIPLINE_FIFO,
) -> Verdict:
    # TODO: max_waiting < 0, неизвестная discipline, service_s < 0 или NaN, remaining_s = NaN -> ValueError
    # TODO: wait = expected_wait_s(...) (остальные аргументы проверит она)
    # TODO: 1. remaining_s задан и (remaining_s <= 0 или wait + service_s > remaining_s + 1e-9)
    #          -> Verdict(ACTION_REJECT, REASON_DEADLINE, wait). Срок проверяется ПЕРВЫМ, и при свободном слоте тоже
    # TODO: 2. слот свободен (in_flight < limit и waiting == 0) -> Verdict(ACTION_ADMIT, None, 0.0)
    # TODO: 3. очередь полна (waiting >= max_waiting): для LIFO при waiting > 0 ->
    #          Verdict(ACTION_QUEUE, None, wait, evict_oldest=True); иначе Verdict(ACTION_REJECT, REASON_QUEUE_FULL, wait)
    # TODO: 4. иначе Verdict(ACTION_QUEUE, None, wait)
    ...


class ConcurrencyLimit:
    def __init__(self, limit: int, *, minimum: int = 1, maximum: int | None = None) -> None:
        if minimum < 1 or (maximum is not None and maximum < minimum):
            raise ValueError("bounds")
        self.minimum = minimum
        self.maximum = maximum
        self._listeners: list[Callable[[int], None]] = []
        if limit < minimum or (maximum is not None and limit > maximum):
            raise ValueError("limit вне [minimum, maximum]")
        self._limit = int(limit)

    def _clamp(self, value: int) -> int:
        value = int(value)
        if value < self.minimum:
            value = self.minimum
        if self.maximum is not None and value > self.maximum:
            value = self.maximum
        return value

    @property
    def limit(self) -> int:
        return self._limit

    @limit.setter
    def limit(self, value: int) -> None:
        new = self._clamp(value)
        if new == self._limit:
            return
        self._limit = new
        for callback in list(self._listeners):
            callback(new)

    def subscribe(self, callback: Callable[[int], None]) -> None:
        self._listeners.append(callback)


class HoldTimeEstimator:
    def __init__(self, initial_s: float = 5.0, *, alpha: float = 0.2, floor_s: float = 0.001) -> None:
        _finite(initial_s=initial_s)
        if initial_s <= 0 or not (0 < alpha <= 1) or floor_s <= 0:
            raise ValueError("bad arguments")
        self._mean = float(initial_s)
        self._alpha = alpha
        self._floor = floor_s
        self._count = 0

    @property
    def mean_s(self) -> float:
        return max(self._mean, self._floor)

    @property
    def count(self) -> int:
        return self._count

    def observe(self, seconds: float) -> None:
        # TODO: seconds < 0, NaN или бесконечность -> ValueError (состояние не менять)
        # TODO: первое наблюдение (count == 0) заменяет начальную оценку; дальше EWMA:
        #       mean = alpha * seconds + (1 - alpha) * mean; увеличить счётчик
        ...


@dataclass
class _Waiter:
    future: asyncio.Future
    enqueued_at: float
    granted: bool = False


class Ticket:
    def __init__(self, controller: AdmissionController, started_at: float, waited_s: float, queued: bool) -> None:
        self._controller = controller
        self.started_at = started_at
        self.waited_s = waited_s
        self.queued = queued
        self._released = False

    @property
    def released(self) -> bool:
        return self._released

    def release(self, ok: bool = True) -> None:
        if self._released:
            return
        self._released = True
        self._controller._on_release(self, ok)

    def __enter__(self) -> Ticket:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release(ok=exc_type is None)


class AdmissionController:
    def __init__(
        self,
        limit: ConcurrencyLimit | int,
        *,
        max_waiting: int = 0,
        discipline: str = DISCIPLINE_FIFO,
        estimator: HoldTimeEstimator | None = None,
        min_service_s: float = 0.0,
        max_wait_s: float | None = None,
        retry_min_s: int = DEFAULT_RETRY_MIN_S,
        retry_max_s: int = DEFAULT_RETRY_MAX_S,
        retry_jitter: float = 0.0,
        rng: Callable[[], float] | None = None,
        clock: ClockFn | None = None,
    ) -> None:
        if max_waiting < 0 or discipline not in DISCIPLINES or min_service_s < 0:
            raise ValueError("bad arguments")
        if max_wait_s is not None and max_wait_s < 0:
            raise ValueError("max_wait_s")
        self._limit = limit if isinstance(limit, ConcurrencyLimit) else ConcurrencyLimit(limit)
        self.max_waiting = max_waiting
        self.discipline = discipline
        self.estimator = estimator or HoldTimeEstimator()
        self.min_service_s = min_service_s
        self.max_wait_s = max_wait_s
        self._retry = (retry_min_s, retry_max_s, retry_jitter, rng)
        self._clock = clock
        self._queue: deque[_Waiter] = deque()
        self._in_flight = 0
        self._admitted = 0
        self._queued = 0
        self._completed = 0
        self._failed = 0
        self._wait_total_s = 0.0
        self._rejected = {reason: 0 for reason in REASONS}
        self._listeners: list[Callable[[AdmissionEvent], None]] = []
        self._limit.subscribe(lambda _new: self._dispatch())

    @property
    def limit_object(self) -> ConcurrencyLimit:
        return self._limit

    @property
    def limit(self) -> int:
        return self._limit.limit

    @property
    def in_flight(self) -> int:
        return self._in_flight

    @property
    def waiting(self) -> int:
        return len(self._queue)

    @property
    def utilization(self) -> float:
        return self._in_flight / self._limit.limit

    def add_listener(self, listener: Callable[[AdmissionEvent], None]) -> None:
        self._listeners.append(listener)

    def _now(self) -> float:
        return self._clock() if self._clock is not None else asyncio.get_running_loop().time()

    def _emit(self, kind: str, **fields: Any) -> None:
        event = AdmissionEvent(
            kind, self._now(), in_flight=self._in_flight, waiting=len(self._queue), limit=self._limit.limit, **fields
        )
        for listener in list(self._listeners):
            try:
                listener(event)
            except Exception:
                pass

    def _need(self, service_s: float | None) -> float:
        return self.min_service_s if service_s is None else service_s

    def _effective_remaining(self, remaining_s: float | None, use_context: bool) -> float | None:
        values = [v for v in (remaining_s, context_remaining_s() if use_context else None) if v is not None]
        return min(values) if values else None

    def expected_wait(self) -> float:
        return expected_wait_s(
            in_flight=self._in_flight,
            waiting=len(self._queue),
            limit=self._limit.limit,
            mean_hold_s=self.estimator.mean_s,
            discipline=self.discipline,
        )

    def retry_after(self, wait_s: float | None = None) -> int:
        minimum, maximum, jitter, rng = self._retry
        wait = self.expected_wait() if wait_s is None else wait_s
        return retry_after_seconds(wait, minimum=minimum, maximum=maximum, jitter=jitter, rng=rng)

    def preview(
        self, *, remaining_s: float | None = None, service_s: float | None = None, use_context: bool = True
    ) -> Verdict:
        return decide_admission(
            in_flight=self._in_flight,
            waiting=len(self._queue),
            limit=self._limit.limit,
            max_waiting=self.max_waiting,
            mean_hold_s=self.estimator.mean_s,
            remaining_s=self._effective_remaining(remaining_s, use_context),
            service_s=self._need(service_s),
            discipline=self.discipline,
        )

    def stats(self) -> AdmissionStats:
        return AdmissionStats(
            self._in_flight,
            len(self._queue),
            self._limit.limit,
            self._admitted,
            self._queued,
            self._completed,
            self._failed,
            dict(self._rejected),
            self._wait_total_s,
            self.estimator.mean_s,
        )

    def _reject(self, reason: str, expected_wait: float, waited_s: float = 0.0) -> AdmissionRejected:
        self._rejected[reason] += 1
        exc = AdmissionRejected(
            reason, self.retry_after(expected_wait), expected_wait_s=expected_wait, waited_s=waited_s
        )
        self._emit(EVENT_REJECTED, reason=reason, waited_s=waited_s)
        return exc

    def _make_ticket(self, waited_s: float, queued: bool) -> Ticket:
        self._admitted += 1
        if queued:
            self._queued += 1
        self._wait_total_s += waited_s
        ticket = Ticket(self, self._now(), waited_s, queued)
        self._emit(EVENT_ADMITTED, waited_s=waited_s)
        return ticket

    def _remove(self, waiter: _Waiter) -> None:
        try:
            self._queue.remove(waiter)
        except ValueError:
            pass

    async def admit(
        self, *, remaining_s: float | None = None, service_s: float | None = None, use_context: bool = True
    ) -> Ticket:
        # TODO: remaining = self._effective_remaining(remaining_s, use_context); need = self._need(service_s)
        # TODO: verdict = self.preview(remaining_s=remaining, service_s=service_s, use_context=False)
        # TODO: ACTION_REJECT -> raise self._reject(verdict.reason, verdict.expected_wait_s)
        # TODO: ACTION_ADMIT -> self._in_flight += 1; return self._make_ticket(0.0, queued=False)
        # TODO: ACTION_QUEUE: при verdict.evict_oldest сначала self._evict_oldest(); затем создать _Waiter с future
        #       (asyncio.get_running_loop().create_future()) и временем self._now(), добавить в self._queue
        # TODO: таймаут ожидания: self.max_wait_s и, если срок известен, max(0, remaining - need); берите меньший
        # TODO: ждать waiter.future под asyncio.timeout(timeout). При ЛЮБОМ выходе с исключением (BaseException):
        #       - waiter.granted (слот уже передан, но задача отменена или опоздала): вернуть слот
        #         (self._in_flight -= 1; self._dispatch()), иначе self._remove(waiter);
        #       - TimeoutError -> raise self._reject(REASON_WAIT_TIMEOUT, self.expected_wait(), waited) from None,
        #         где waited = self._now() - waiter.enqueued_at;
        #       - остальное (CancelledError, AdmissionRejected при вытеснении) пробросить как есть
        # TODO: успех -> return self._make_ticket(self._now() - waiter.enqueued_at, queued=True)
        ...

    @asynccontextmanager
    async def slot(
        self, *, remaining_s: float | None = None, service_s: float | None = None, use_context: bool = True
    ) -> AsyncIterator[Ticket]:
        # TODO: ticket = await self.admit(...); yield ticket; в finally ticket.release(ok=...):
        #       ok=True только если тело блока завершилось без исключения
        ...

    def _dispatch(self) -> None:
        # TODO: пока очередь не пуста и in_flight < текущего лимита: достать waiter (LIFO: с конца, FIFO: с начала),
        #       пропустить тех, у кого future уже done(); пометить waiter.granted = True, in_flight += 1
        #       (слот учитывается в момент передачи!) и разбудить: waiter.future.set_result(None)
        ...

    def _on_release(self, ticket: Ticket, ok: bool) -> None:
        # TODO: duration = max(0, self._now() - ticket.started_at); in_flight -= 1; completed += 1; failed += 1, если not ok
        # TODO: self.estimator.observe(duration); self._emit(EVENT_COMPLETED, waited_s=ticket.waited_s,
        #       duration_s=duration, ok=ok); затем self._dispatch()
        ...

    def _evict_oldest(self) -> None:
        # TODO: достать самого старого ожидающего (с начала очереди), пропуская тех, у кого future уже done();
        #       разбудить его исключением: waiter.future.set_exception(self._reject(REASON_EVICTED, self.expected_wait()))
        ...


# --- HTTP ---------------------------------------------------------------


def parse_deadline_header(value: str | None) -> float | None:
    # TODO: None, не число, NaN, бесконечность или отрицательное значение -> None (заголовок игнорируется);
    #       иначе миллисекунды / 1000 (0 допустим: срок уже вышел). Пробелы по краям допустимы
    ...


def rejection_response(exc: AdmissionRejected, *, status_code: int = 503) -> JSONResponse:
    # TODO: JSONResponse(status_code=status_code, content={"error": "Service overloaded", "status": "overloaded",
    #       "reason": exc.reason, "retryable": True, "retry_after_s": exc.retry_after_s},
    #       headers={"Retry-After": str(exc.retry_after_s)})
    ...


def make_admission_dependency(
    controller: AdmissionController,
    *,
    default_deadline_s: float | None = None,
    service_s: float | None = None,
    header: str = DEADLINE_HEADER,
) -> Callable[[Request], AsyncIterator[Ticket]]:
    async def admission(request: Request) -> AsyncIterator[Ticket]:
        # TODO: remaining = меньшее из parse_deadline_header(request.headers.get(header)) и default_deadline_s
        #       (None, если нет ни того, ни другого)
        # TODO: ticket = await controller.admit(remaining_s=remaining, service_s=service_s)
        #       (отказ AdmissionRejected не перехватывать: в ответ его превращает обработчик из install_admission)
        # TODO: yield ticket; в finally ticket.release(ok=...): ok=True, только если обработчик завершился без исключения
        ...

    return admission


def install_admission(app: FastAPI, *, status_code: int = 503) -> None:
    async def handler(request: Request, exc: AdmissionRejected) -> JSONResponse:
        return rejection_response(exc, status_code=status_code)

    app.add_exception_handler(AdmissionRejected, handler)
