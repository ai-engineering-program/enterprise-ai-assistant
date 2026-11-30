from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Protocol, Sequence

__all__ = [
    "DEFAULT_WAIT_TIMEOUT_S",
    "EVENT_CYCLE_REJECTED",
    "EVENT_POOL_STARVED",
    "EVENT_WAIT_TIMEOUT",
    "EVENT_DEADLOCK",
    "TASK_QUEUED",
    "TASK_RUNNING",
    "TASK_PARKED",
    "TASK_DONE",
    "WAIT_ACTIVE",
    "WAIT_RESOLVED",
    "WAIT_TIMED_OUT",
    "WAIT_DEADLOCKED",
    "STEP_RUNNING",
    "STEP_WAITING",
    "STEP_WAIT_TIMEOUT",
    "STEP_DEADLOCKED",
    "ClockFn",
    "EventPublisher",
    "CycleError",
    "UnknownDependencyError",
    "StepFailedError",
    "PoolTask",
    "StarvationReport",
    "WaitRecord",
    "WaitMonitor",
    "find_cycle",
    "validate_workflow",
    "min_pool_size",
    "detect_pool_starvation",
]

# Сколько секунд шаг может ждать другой шаг или агента, если таймаут не задан явно.
DEFAULT_WAIT_TIMEOUT_S = 300.0

# Типы событий, которые модуль публикует в шину событий курса 1 (app/event_bus/bus.py).
EVENT_CYCLE_REJECTED = "workflow.cycle_rejected"   # граф зависимостей отклонён до запуска
EVENT_POOL_STARVED = "workflow.pool_starved"       # пул воркеров исчерпан ожидающими задачами
EVENT_WAIT_TIMEOUT = "workflow.wait_timeout"       # ожидание превысило таймаут
EVENT_DEADLOCK = "workflow.deadlock"               # найден цикл взаимных ожиданий

# Состояния задачи в пуле. PARKED — шаг ждёт результат, но воркер освободил: слот не занимает.
TASK_QUEUED = "queued"
TASK_RUNNING = "running"
TASK_PARKED = "parked"
TASK_DONE = "done"

# Состояния одного ожидания («waiter ждёт target»).
WAIT_ACTIVE = "active"
WAIT_RESOLVED = "resolved"
WAIT_TIMED_OUT = "timed_out"
WAIT_DEADLOCKED = "deadlocked"

# Состояния шага с точки зрения монитора. Два последних — явные состояния ошибки.
STEP_RUNNING = "running"
STEP_WAITING = "waiting"
STEP_WAIT_TIMEOUT = "wait_timeout"
STEP_DEADLOCKED = "deadlock"

# Часы возвращают секунды (монотонное время). В production — time.monotonic, в тестах — управляемая подделка.
ClockFn = Callable[[], float]


class EventPublisher(Protocol):
    # Всё, что нужно модулю от шины: InMemoryEventBus из app/event_bus/bus.py ей удовлетворяет.
    def publish(self, event: dict) -> int: ...


class CycleError(ValueError):
    """В графе зависимостей есть цикл. cycle — шаги цикла в порядке рёбер, без повтора первого."""

    def __init__(self, cycle: Sequence[str]):
        self.cycle = tuple(cycle)
        super().__init__("dependency cycle: " + " -> ".join((*self.cycle, self.cycle[0])))


class UnknownDependencyError(ValueError):
    """Шаг зависит от шага, которого нет в графе."""

    def __init__(self, step: str, dependency: str):
        self.step = step
        self.dependency = dependency
        super().__init__(f"step {step!r} depends on unknown step {dependency!r}")


class StepFailedError(RuntimeError):
    """Шаг уже переведён монитором в состояние ошибки и не может начинать новые ожидания."""


@dataclass(frozen=True)
class PoolTask:
    # Снимок одной задачи пула. waits_for — задачи, результата которых она ждёт.
    # Для RUNNING-задачи это синхронное ожидание внутри воркера: слот занят и не работает.
    task_id: str
    pool: str = "default"
    state: str = TASK_QUEUED
    waits_for: tuple[str, ...] = ()


@dataclass(frozen=True)
class StarvationReport:
    pool: str
    size: int
    running: int                    # задач в состоянии RUNNING в этом пуле
    queued: int                     # задач в состоянии QUEUED в этом пуле
    blocked: tuple[str, ...]        # RUNNING-задачи, ждущие незавершённых задач (отсортированы)
    starving: tuple[str, ...]       # QUEUED-задачи этого же пула, которых ждут blocked (отсортированы)
    starved: bool


@dataclass(frozen=True)
class WaitRecord:
    waiter: str
    target: str
    started_at: float
    timeout_s: float
    state: str = WAIT_ACTIVE
    ended_at: float | None = None


def find_cycle(deps: Mapping[str, Sequence[str]]) -> tuple[str, ...]:
    # deps: «шаг -> шаги, результата которых он ждёт». Это же — граф ожиданий агентов «кто кого ждёт».
    # TODO: найти любой цикл и вернуть его вершины в порядке рёбер (a ждёт b, b ждёт c, c ждёт a -> (a, b, c)),
    #       без повтора первой вершины. Цикл нет -> пустой кортеж. Самопетля a -> a даёт ("a",).
    # TODO: канонический вид: цикл повёрнут так, чтобы начинаться с наименьшего по имени шага.
    # TODO: порядок обхода детерминирован: корни и соседей перебирать в отсортированном порядке.
    # TODO: зависимость, которой нет среди ключей, — просто лист без своих зависимостей, не ошибка.
    # TODO: обход итеративный (явный стек): граф из тысяч шагов в цепочку не должен давать RecursionError.
    # TODO: входной словарь не изменять.
    ...


def validate_workflow(
    deps: Mapping[str, Sequence[str]],
    *,
    bus: EventPublisher | None = None,
    workflow_id: str = "",
) -> tuple[str, ...]:
    # TODO: каждая зависимость должна быть ключом deps, иначе UnknownDependencyError(step, dependency)
    #       (перебирать шаги и зависимости в отсортированном порядке: ошибка воспроизводима).
    # TODO: цикл (через find_cycle) -> опубликовать в bus событие
    #       {"type": EVENT_CYCLE_REJECTED, "workflow_id": workflow_id, "cycle": [...]} и поднять CycleError(cycle).
    #       bus=None — событие не публикуется, исключение поднимается всё равно.
    # TODO: граф корректен -> вернуть топологический порядок (зависимости раньше зависящих);
    #       из готовых к запуску шагов всегда берётся наименьший по имени (детерминизм); события не публикуются.
    ...


def min_pool_size(parents: int, children_at_once: int = 1) -> int:
    # Сколько воркеров нужно, чтобы синхронное ожидание не привело к deadlock: parents родителей держат
    # по слоту, и должен остаться запас, чтобы хотя бы один родитель дождался детей и освободил слот.
    # TODO: parents < 0 или children_at_once < 1 -> ValueError.
    # TODO: вернуть parents + children_at_once.
    ...


def detect_pool_starvation(
    pool_sizes: Mapping[str, int],
    tasks: Sequence[PoolTask],
    *,
    bus: EventPublisher | None = None,
    workflow_id: str = "",
) -> tuple[StarvationReport, ...]:
    # Один отчёт на каждый пул из pool_sizes, в порядке pool_sizes. Задачи неизвестных пулов игнорируются.
    # TODO: размер пула < 1 -> ValueError.
    # TODO: «блокирована» — RUNNING-задача, у которой есть зависимость (из waits_for), известная в tasks
    #       и не находящаяся в состоянии DONE. Зависимость, которой нет в tasks, считается завершённой.
    # TODO: starving — QUEUED-задачи ТОГО ЖЕ пула, которых ждёт хотя бы одна блокированная RUNNING-задача пула.
    # TODO: starved = RUNNING-задач >= размера пула, RUNNING-задач > 0, ВСЕ они блокированы и starving не пуст.
    #       PARKED-задачи слот не занимают и в running не входят; ожидание задачи другого пула
    #       само по себе голоданием этого пула не является.
    # TODO: для каждого starved-пула, если bus задан, опубликовать
    #       {"type": EVENT_POOL_STARVED, "workflow_id": workflow_id, "pool": ..., "size": ...,
    #        "blocked": [...], "starving": [...]}.
    ...


class WaitMonitor:
    # Монитор ожиданий: шаг регистрирует «я жду X», монитор по инъецированным часам переводит
    # зависшие ожидания в явное состояние ошибки. Реального времени и потоков здесь нет.

    def __init__(
        self,
        *,
        clock: ClockFn,
        bus: EventPublisher | None = None,
        default_timeout_s: float = DEFAULT_WAIT_TIMEOUT_S,
        workflow_id: str = "",
    ):
        # TODO: default_timeout_s <= 0 -> ValueError; сохранить параметры
        # TODO: заготовить хранилище: список всех WaitRecord в порядке начала + словарь «шаг -> состояние ошибки»
        ...

    def begin_wait(self, waiter: str, target: str, *, timeout_s: float | None = None) -> WaitRecord:
        # TODO: waiter уже в состоянии ошибки -> StepFailedError
        # TODO: timeout_s=None -> default_timeout_s; timeout_s <= 0 -> ValueError
        # TODO: активное ожидание той же пары (waiter, target) уже есть -> ValueError
        # TODO: добавить WaitRecord(waiter, target, started_at=clock(), timeout_s) со state=WAIT_ACTIVE и вернуть его
        ...

    def resolve(self, target: str) -> tuple[WaitRecord, ...]:
        # TODO: все активные ожидания target -> WAIT_RESOLVED с ended_at=clock(); вернуть обновлённые записи
        #       в порядке начала. Ожидания, уже завершённые таймаутом или deadlock, не трогать.
        ...

    def active_waits(self) -> tuple[WaitRecord, ...]:
        # TODO: активные ожидания в порядке начала
        ...

    def history(self) -> tuple[WaitRecord, ...]:
        # TODO: все записи (в любом состоянии) в порядке начала
        ...

    def step_state(self, step: str) -> str:
        # TODO: состояние ошибки, если оно есть; иначе STEP_WAITING при активном ожидании шага; иначе STEP_RUNNING
        ...

    def failed_steps(self) -> dict[str, str]:
        # TODO: копия словаря «шаг -> STEP_WAIT_TIMEOUT или STEP_DEADLOCKED»
        ...

    def check(self) -> tuple[WaitRecord, ...]:
        # Вызывается периодически (тик планировщика). Возвращает записи, завершённые этим вызовом, в порядке обработки.
        # TODO: сначала циклы: из активных ожиданий построить граф «waiter -> targets» и пока в нём есть цикл
        #       (find_cycle): все активные ожидания шагов цикла -> WAIT_DEADLOCKED с ended_at=clock(),
        #       шаги цикла -> STEP_DEADLOCKED, одно событие
        #       {"type": EVENT_DEADLOCK, "workflow_id": ..., "cycle": [...], "waited_s": {шаг: секунд}}
        #       на цикл. Цикл ловится сразу, не дожидаясь таймаута.
        # TODO: затем таймауты: активное ожидание, у которого clock() - started_at >= timeout_s (граница включительно),
        #       -> WAIT_TIMED_OUT с ended_at, waiter -> STEP_WAIT_TIMEOUT (если он ещё не в состоянии ошибки),
        #       событие {"type": EVENT_WAIT_TIMEOUT, "workflow_id": ..., "step": waiter, "waiting_for": target,
        #                "waited_s": ..., "timeout_s": ...} на каждое такое ожидание.
        # TODO: часы вызывать один раз за check(); повторный check() без смены времени ничего не меняет
        #       и не публикует повторных событий.
        ...
