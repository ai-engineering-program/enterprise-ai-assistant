from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Iterable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from types import MappingProxyType

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app.reliability.vtime import ClockFn, SleepFn

__all__ = [
    "STATE_STARTING",
    "STATE_WARMING",
    "STATE_READY",
    "STATE_DRAINING",
    "STATE_STOPPED",
    "STATES",
    "TRANSITIONS",
    "PATH_STARTUP",
    "PATH_READY",
    "PATH_LIVE",
    "PATH_DRAIN",
    "DEFAULT_DRAIN_DEADLINE_S",
    "DEFAULT_LIVENESS_STALL_S",
    "DEFAULT_POLL_INTERVAL_S",
    "STARTUP_BUDGET_S",
    "GRACE_MARGIN_S",
    "K8S_DEFAULT_PERIOD_S",
    "K8S_DEFAULT_FAILURE_THRESHOLD",
    "InvalidTransition",
    "StreamRejected",
    "LifecycleConfig",
    "Transition",
    "StreamHandle",
    "DrainReport",
    "ReplicaSnapshot",
    "ReplicaLifecycle",
    "count_by_state",
    "required_grace_period_s",
    "probe_window_s",
    "build_probe_router",
]

# ---------------------------------------------------------------- состояния и константы (готово)

STATE_STARTING = "starting"  # процесс запущен, веса загружаются
STATE_WARMING = "warming"  # веса в GPU, идёт прогрев (первые запросы, compile)
STATE_READY = "ready"  # принимает трафик
STATE_DRAINING = "draining"  # новых не берёт, дорабатывает начатые стримы
STATE_STOPPED = "stopped"  # терминальное состояние

STATES = (STATE_STARTING, STATE_WARMING, STATE_READY, STATE_DRAINING, STATE_STOPPED)

# Разрешённые переходы. starting/warming -> stopped и ready -> stopped — «упали или убили».
TRANSITIONS: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        STATE_STARTING: frozenset({STATE_WARMING, STATE_DRAINING, STATE_STOPPED}),
        STATE_WARMING: frozenset({STATE_READY, STATE_DRAINING, STATE_STOPPED}),
        STATE_READY: frozenset({STATE_DRAINING, STATE_STOPPED}),
        STATE_DRAINING: frozenset({STATE_STOPPED}),
        STATE_STOPPED: frozenset(),
    }
)

PATH_STARTUP = "/health/startup"
PATH_READY = "/health/ready"
PATH_LIVE = "/health/live"
PATH_DRAIN = "/lifecycle/drain"

DEFAULT_DRAIN_DEADLINE_S = 120.0  # сколько ждём незавершённые стримы
DEFAULT_LIVENESS_STALL_S = 30.0  # сколько работа может стоять без прогресса, прежде чем liveness упадёт
DEFAULT_POLL_INTERVAL_S = 0.25  # шаг опроса при drain

STARTUP_BUDGET_S = 600.0  # худший случай «загрузка весов + прогрев»: окно startupProbe не меньше этого
GRACE_MARGIN_S = 10.0  # запас terminationGracePeriodSeconds сверх preStop + drain

K8S_DEFAULT_PERIOD_S = 10  # periodSeconds по умолчанию
K8S_DEFAULT_FAILURE_THRESHOLD = 3  # failureThreshold по умолчанию


# ---------------------------------------------------------------- ошибки и типы данных (готово)


class InvalidTransition(RuntimeError):
    """Переход, которого нет в TRANSITIONS."""


class StreamRejected(RuntimeError):
    """Реплика не принимает новые стримы (не в состоянии ready)."""


@dataclass(frozen=True)
class LifecycleConfig:
    drain_deadline_s: float = DEFAULT_DRAIN_DEADLINE_S
    liveness_stall_s: float = DEFAULT_LIVENESS_STALL_S

    def __post_init__(self) -> None:
        for name in ("drain_deadline_s", "liveness_stall_s"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} должен быть конечным и положительным, получено {value!r}")


@dataclass(frozen=True)
class Transition:
    src: str
    dst: str
    at: float


@dataclass(eq=False)
class StreamHandle:
    """Один активный стрим. Если drain не дождался, он ставит aborted=True: стриминг-код обязан оборваться."""

    stream_id: int
    started_at: float
    aborted: bool = False


@dataclass(frozen=True)
class DrainReport:
    completed: bool  # True, если ни один стрим не пришлось обрывать
    waited_s: float  # сколько drain ждал (по часам реплики)
    aborted_streams: int  # сколько стримов оборвано по дедлайну
    deadline_s: float


@dataclass(frozen=True)
class ReplicaSnapshot:
    """Что нужно autoscaler'у и учёту стоимости: состояние, нагрузка и деньги «на прогрев»."""

    state: str
    active_streams: int
    accepting: bool
    seconds_in_state: float
    paid_not_ready_s: float  # время в starting + warming + draining: GPU занят, трафика нет


# ---------------------------------------------------------------- автомат реплики


class ReplicaLifecycle:
    def __init__(self, config: LifecycleConfig | None = None, clock: ClockFn = time.monotonic) -> None:
        self.config = config or LifecycleConfig()
        self._clock = clock
        now = clock()
        self._state = STATE_STARTING
        self._started = False  # веса загружены хотя бы раз (startupProbe больше не падает)
        self._entered_at = now
        self._accum: dict[str, float] = {s: 0.0 for s in STATES}  # завершённые интервалы по состояниям
        self.history: list[Transition] = []
        self._streams: dict[int, StreamHandle] = {}
        self._next_stream_id = 1
        self._last_progress = now

    # ---- состояние (готово)

    @property
    def state(self) -> str:
        return self._state

    @property
    def active_streams(self) -> int:
        return len(self._streams)

    @property
    def accepting(self) -> bool:
        """Берёт ли реплика новые стримы."""
        return self._state == STATE_READY

    # ---- переходы

    def _transition(self, dst: str) -> Transition:
        # TODO: dst должен входить в TRANSITIONS[self._state], иначе InvalidTransition
        # TODO: добавить длительность текущего интервала (now - self._entered_at) в self._accum[старое состояние]
        # TODO: обновить self._state, self._entered_at, self._last_progress; записать Transition в self.history
        # TODO: если dst == STATE_WARMING, взвести self._started
        # TODO: вернуть запись о переходе
        ...

    def mark_loaded(self) -> None:
        """Веса загружены: starting -> warming."""
        # TODO: self._transition(STATE_WARMING)
        ...

    def mark_warm(self) -> None:
        """Прогрев закончен: warming -> ready."""
        # TODO: self._transition(STATE_READY)
        ...

    def request_drain(self) -> bool:
        """Начать drain. True, если состояние изменилось; повторный вызов и вызов на draining/stopped — False без ошибки."""
        # TODO: из starting, warming, ready перейти в draining и вернуть True; иначе вернуть False
        ...

    def mark_stopped(self) -> None:
        """Процесс завершён: любое нетерминальное состояние -> stopped."""
        # TODO: self._transition(STATE_STOPPED)
        ...

    def seconds_in(self, state: str) -> float:
        """Суммарное время, проведённое в состоянии, включая текущий незакрытый интервал."""
        # TODO: ValueError для неизвестного состояния; накопленное + (now - entered_at), если state текущее
        ...

    # ---- стримы

    def begin_stream(self) -> StreamHandle | None:
        """Занять стрим. None, если реплика не в ready."""
        # TODO: не в ready -> None
        # TODO: если активных не было, зафиксировать self._last_progress = now (простой не считается зависанием)
        # TODO: создать StreamHandle с новым id и временем старта, сохранить в self._streams, вернуть
        ...

    def end_stream(self, handle: StreamHandle) -> None:
        """Освободить стрим. Идемпотентно: повторный вызов и вызов для оборванного drain'ом стрима безопасны."""
        # TODO: убрать handle из self._streams (если он там есть), отметить прогресс
        ...

    @contextmanager
    def stream(self):
        """Контекст для обработчика: отказ -> StreamRejected, выход из блока всегда освобождает стрим (готово)."""
        handle = self.begin_stream()
        if handle is None:
            raise StreamRejected(f"реплика в состоянии {self._state}, новые стримы не принимаются")
        try:
            yield handle
        finally:
            self.end_stream(handle)

    def heartbeat(self) -> None:
        """Сигнал «движок сделал шаг» (вызывается из цикла генерации)."""
        # TODO: self._last_progress = now
        ...

    # ---- пробы

    def startup_ok(self) -> bool:
        """startupProbe: веса загружены (один раз взведённый флаг, не зависит от текущего состояния)."""
        # TODO
        ...

    def ready_ok(self) -> bool:
        """readinessProbe: реплика готова принимать трафик."""
        # TODO
        ...

    def live_ok(self) -> bool:
        """livenessProbe: процесс не завис. Только зависание, никакой «модель не готова»."""
        # TODO: stopped -> False
        # TODO: есть активные стримы и с последнего прогресса прошло СТРОГО больше liveness_stall_s -> False
        # TODO: иначе True (простаивающая реплика жива; starting/warming/draining сами по себе не причина)
        ...

    # ---- drain

    async def drain(
        self,
        deadline_s: float | None = None,
        *,
        sleep: SleepFn = asyncio.sleep,
        poll_interval_s: float = DEFAULT_POLL_INTERVAL_S,
    ) -> DrainReport:
        """Корректное завершение: снять с балансировки, дождаться стримов, оборвать оставшиеся по дедлайну."""
        # TODO: deadline_s по умолчанию из config; deadline_s <= 0 или poll_interval_s <= 0 -> ValueError
        # TODO: если уже stopped — вернуть DrainReport(True, 0.0, 0, deadline) без ожидания
        # TODO: request_drain(); t0 = clock(); пока есть активные стримы и прошло меньше дедлайна —
        #       await sleep(min(poll_interval_s, остаток до дедлайна)); остаток <= 1e-9 считать нулём (шум float)
        # TODO: оставшиеся стримы пометить aborted=True, убрать из self._streams, посчитать
        # TODO: если состояние всё ещё draining — mark_stopped()
        # TODO: вернуть DrainReport(completed=aborted == 0, waited_s=clock() - t0, aborted_streams=aborted, deadline_s=deadline)
        ...

    # ---- срез для autoscaler и учёта стоимости

    def snapshot(self) -> ReplicaSnapshot:
        """Готово: собирает срез из ваших методов."""
        paid = sum(self.seconds_in(s) for s in (STATE_STARTING, STATE_WARMING, STATE_DRAINING))
        return ReplicaSnapshot(
            state=self._state,
            active_streams=self.active_streams,
            accepting=self.accepting,
            seconds_in_state=self._clock() - self._entered_at,
            paid_not_ready_s=paid,
        )


def count_by_state(replicas: Iterable[ReplicaLifecycle]) -> dict[str, int]:
    """Готово: сколько реплик в каждом состоянии (все состояния присутствуют в результате, даже с нулём)."""
    counts = {s: 0 for s in STATES}
    for replica in replicas:
        counts[replica.state] += 1
    return counts


# ---------------------------------------------------------------- расчёты для манифеста


def required_grace_period_s(
    prestop_delay_s: float, drain_deadline_s: float, margin_s: float = GRACE_MARGIN_S
) -> int:
    """Минимальный terminationGracePeriodSeconds: preStop + drain + запас, округлённый вверх."""
    # TODO: любой аргумент отрицательный, NaN или бесконечный -> ValueError
    # TODO: ceil(round(prestop + drain + margin, 9)) — округление вверх с защитой от шума float
    ...


def probe_window_s(probe: Mapping[str, object]) -> float:
    """Сколько секунд проба терпит сбои до перезапуска (или снятия с трафика): initialDelay + period * failureThreshold."""
    # TODO: поля initialDelaySeconds (по умолчанию 0), periodSeconds (K8S_DEFAULT_PERIOD_S),
    #       failureThreshold (K8S_DEFAULT_FAILURE_THRESHOLD); отсутствующие — значения по умолчанию
    # TODO: initialDelaySeconds < 0, periodSeconds < 1, failureThreshold < 1 или нечисловое значение -> ValueError
    ...


# ---------------------------------------------------------------- HTTP-эндпоинты


def build_probe_router(lifecycle: ReplicaLifecycle) -> APIRouter:
    router = APIRouter()

    def reply(name: str, ok: bool) -> JSONResponse:
        # Готово: единый формат ответа пробы
        body = {"probe": name, "ok": ok, "state": lifecycle.state, "active_streams": lifecycle.active_streams}
        return JSONResponse(body, status_code=200 if ok else 503)

    # TODO: GET PATH_STARTUP  -> reply("startup", lifecycle.startup_ok())
    # TODO: GET PATH_READY    -> reply("ready", lifecycle.ready_ok())
    # TODO: GET PATH_LIVE     -> reply("live", lifecycle.live_ok())
    # TODO: POST PATH_DRAIN   -> lifecycle.request_drain(); ответ 202 с телом {"state": ..., "changed": bool, "active_streams": n}
    _ = reply
    return router
