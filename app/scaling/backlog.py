from __future__ import annotations

import math
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass

from app.reliability.vtime import ManualClock
from app.scaling.job_queue import FifoSelector, Job, JobQueue, JobSelector, JobStatus, PendingJob


__all__ = [
    "REASON_CODEL",
    "POLICY_FIFO",
    "POLICY_ADAPTIVE_LIFO",
    "POLICY_CODEL",
    "POLICIES",
    "OUTCOME_IN_SLO",
    "OUTCOME_LATE",
    "OUTCOME_DROPPED",
    "OUTCOME_UNFINISHED",
    "SelectorFactory",
    "drain_time_s",
    "time_to_wait_below_s",
    "AdaptiveLifoSelector",
    "CoDelSelector",
    "ClassSpec",
    "ScenarioConfig",
    "Arrival",
    "arrival_schedule",
    "ClassReport",
    "ScenarioReport",
    "classify_job",
    "recovery_time_s",
    "build_class_report",
    "build_report",
    "run_scenario",
    "default_policies",
    "default_scenario",
    "compare_policies",
]


REASON_CODEL = "codel_drop"               # причина отмены, которую CoDel передаёт в queue.cancel

POLICY_FIFO = "fifo"
POLICY_ADAPTIVE_LIFO = "adaptive_lifo"
POLICY_CODEL = "codel"
POLICIES = (POLICY_FIFO, POLICY_ADAPTIVE_LIFO, POLICY_CODEL)

OUTCOME_IN_SLO = "in_slo"                 # выполнена, и задержка в пределах SLO класса (или у класса нет SLO)
OUTCOME_LATE = "late"                     # выполнена, но позже SLO: «мёртвая» работа
OUTCOME_DROPPED = "dropped"               # снята с очереди: срок вышел, отброшена CoDel и т. п.
OUTCOME_UNFINISHED = "unfinished"         # к концу симуляции ещё ждёт или выполняется

SelectorFactory = Callable[[JobQueue], JobSelector]
"""Создаёт политику для конкретной очереди (CoDel нужен ``queue.cancel`` для отбрасывания)."""


# ---- формулы восстановления --------------------------------------------------------------------


def _check_number(value: float, name: str, *, positive: bool) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} должно быть конечным числом")
    if (value <= 0) if positive else (value < 0):
        raise ValueError(f"{name} должно быть {'> 0' if positive else '>= 0'}")


def drain_time_s(backlog: float, capacity_rps: float, arrival_rps: float) -> float:
    # TODO: проверить аргументы через _check_number: backlog >= 0, capacity_rps > 0, arrival_rps >= 0
    # TODO: backlog == 0 -> 0.0; capacity_rps <= arrival_rps -> math.inf (очередь не разбирается никогда)
    # TODO: иначе backlog / (capacity_rps - arrival_rps): новые задачи тоже занимают ёмкость
    ...


def time_to_wait_below_s(backlog: float, capacity_rps: float, arrival_rps: float, target_wait_s: float) -> float:
    # TODO: проверить аргументы (target_wait_s >= 0, остальные как в drain_time_s)
    # TODO: ожидание нового запроса при FIFO сейчас равно backlog / capacity_rps; уже <= target_wait_s -> 0.0
    # TODO: иначе capacity_rps <= arrival_rps -> math.inf
    # TODO: иначе (backlog - target_wait_s * capacity_rps) / (capacity_rps - arrival_rps)
    ...


# ---- политики выдачи ----------------------------------------------------------------------------


class AdaptiveLifoSelector:
    def __init__(self, switch_wait_s: float, *, deferred_classes: Collection[str] = ()) -> None:
        _check_number(switch_wait_s, "switch_wait_s", positive=True)
        self.switch_wait_s = float(switch_wait_s)
        self.deferred_classes = frozenset(deferred_classes)

    def is_overloaded(self, pending: Sequence[PendingJob], now: float) -> bool:
        # TODO: «срочные» задачи — те, чей job_class не входит в self.deferred_classes
        # TODO: перегрузка, если самая долго ждущая срочная задача ждёт >= self.switch_wait_s (waited_s(now));
        #       срочных нет -> False
        ...

    def select(self, pending: Sequence[PendingJob], now: float) -> str | None:
        # TODO: pending пуст -> None. Порядок элементов во входе не гарантирован: ориентируйтесь на seq
        # TODO: срочных задач нет, но есть отложенные -> самая старая отложенная (наименьший seq)
        # TODO: среди срочных: перегрузка -> самая новая (наибольший seq), иначе самая старая (наименьший seq)
        # Отложенные задачи не выдаются, пока есть срочные. Состояния между вызовами нет.
        ...


class CoDelSelector:
    def __init__(
        self,
        target_s: float,
        interval_s: float,
        *,
        shed: Callable[[str, str], object],
        deferred_classes: Collection[str] = (),
    ) -> None:
        _check_number(target_s, "target_s", positive=True)
        _check_number(interval_s, "interval_s", positive=True)
        self.target_s = float(target_s)
        self.interval_s = float(interval_s)
        self.deferred_classes = frozenset(deferred_classes)
        self._shed = shed                          # shed(job_id, reason): обычно queue.cancel
        self.dropping = False                      # режим отбрасывания включён
        self.count = 0                             # сколько задач отброшено в текущем режиме
        self.dropped: list[str] = []               # id всех отброшенных задач за всё время
        self._first_above: float | None = None     # момент, с которого ожидание «стоячей» очереди считается плохим
        self._drop_next = 0.0                      # когда отбрасывать следующую задачу

    def _ok_to_drop(self, head: PendingJob, backlog: int, now: float) -> bool:
        # TODO: ожидание головной задачи (head.waited_s(now)) < self.target_s или backlog <= 1:
        #       self._first_above = None, вернуть False
        # TODO: self._first_above is None -> self._first_above = now + self.interval_s, вернуть False
        # TODO: иначе вернуть now >= self._first_above
        ...

    def _drop(self, head: PendingJob) -> None:
        self._shed(head.job_id, REASON_CODEL)
        self.dropped.append(head.job_id)

    def select(self, pending: Sequence[PendingJob], now: float) -> str | None:
        # TODO: разделить pending на live (job_class не в self.deferred_classes) и deferred, оба по возрастанию seq
        # TODO: цикл, пока есть что решать:
        #   1. live пуст -> сбросить состояние (_first_above = None, dropping = False, count = 0)
        #      и вернуть самую старую отложенную задачу или None
        #   2. head = live[0]; ok = self._ok_to_drop(head, len(live), now)
        #   3. не в режиме dropping:
        #        ok False -> вернуть head.job_id
        #        ok True  -> self._drop(head), убрать из live, dropping = True, count = 1,
        #                    _drop_next = now + interval_s / sqrt(count); если live не пуст, вернуть live[0].job_id
        #                    (следующую задачу в этом вызове не проверяем), иначе продолжить цикл
        #   4. в режиме dropping:
        #        ok False -> dropping = False, вернуть head.job_id
        #        now >= _drop_next -> self._drop(head), убрать из live, count += 1,
        #                    _drop_next += interval_s / sqrt(count), продолжить цикл (проверить следующую голову)
        #        иначе вернуть head.job_id
        # Задачи отбрасываются через self._drop: она вызывает shed и пополняет self.dropped
        ...


# ---- сценарий «сбой и возврат кластера» ---------------------------------------------------------


@dataclass(frozen=True)
class ClassSpec:
    name: str
    rate_rps: float
    service_s: float
    slo_s: float | None = None
    ttl_s: float | None = None


@dataclass(frozen=True)
class ScenarioConfig:
    classes: tuple[ClassSpec, ...]
    workers: int
    outage_s: float
    arrivals_until_s: float

    @property
    def capacity_rps(self) -> float:
        total_rate = sum(c.rate_rps for c in self.classes)
        work_per_s = sum(c.rate_rps * c.service_s for c in self.classes)
        return self.workers * total_rate / work_per_s

    @property
    def arrival_rps(self) -> float:
        return sum(c.rate_rps for c in self.classes)

    @property
    def utilization(self) -> float:
        return sum(c.rate_rps * c.service_s for c in self.classes) / self.workers


@dataclass(frozen=True)
class Arrival:
    at: float
    spec: ClassSpec


def arrival_schedule(config: ScenarioConfig) -> list[Arrival]:
    arrivals: list[tuple[float, int, ClassSpec]] = []
    for index, spec in enumerate(config.classes):
        k = 0
        while True:
            at = (k + 0.5) / spec.rate_rps
            if at >= config.arrivals_until_s:
                break
            arrivals.append((at, index, spec))
            k += 1
    arrivals.sort(key=lambda item: (item[0], item[1]))
    return [Arrival(at, spec) for at, _, spec in arrivals]


@dataclass(frozen=True)
class ClassReport:
    name: str
    submitted: int
    in_slo: int
    late: int
    dropped: int
    unfinished: int
    dropped_by_reason: dict[str, int]
    submitted_after_return: int
    in_slo_after_return: int
    recovery_time_s: float

    @property
    def in_slo_share(self) -> float:
        return self.in_slo / self.submitted if self.submitted else 0.0

    @property
    def dropped_share(self) -> float:
        return self.dropped / self.submitted if self.submitted else 0.0

    @property
    def in_slo_share_after_return(self) -> float:
        return self.in_slo_after_return / self.submitted_after_return if self.submitted_after_return else 0.0


@dataclass(frozen=True)
class ScenarioReport:
    policy: str
    t_back_s: float
    classes: dict[str, ClassReport]
    recovery_time_s: float
    wasted_service_s: float
    busy_service_s: float
    ended_at_s: float

    @property
    def wasted_share(self) -> float:
        return self.wasted_service_s / self.busy_service_s if self.busy_service_s else 0.0


def classify_job(job: Job, spec: ClassSpec) -> str:
    # TODO: SUCCEEDED: у класса нет SLO или (finished_at - enqueued_at) <= slo_s (граница включительна) -> OUTCOME_IN_SLO,
    #       иначе OUTCOME_LATE
    # TODO: EXPIRED, CANCELLED, DEAD -> OUTCOME_DROPPED
    # TODO: QUEUED, RUNNING -> OUTCOME_UNFINISHED
    ...


def recovery_time_s(outcomes: Sequence[tuple[float, str]], t_back_s: float) -> float:
    # outcomes — пары (момент поступления задачи, исход). «Плохая» — любой исход, кроме OUTCOME_IN_SLO.
    # TODO: среди плохих задач, поступивших в момент t_back_s или позже, найти самую позднюю по поступлению;
    #       вернуть её поступление минус t_back_s; плохих нет -> 0.0
    ...


def build_class_report(spec: ClassSpec, jobs: Sequence[Job], t_back_s: float) -> ClassReport:
    # TODO: исходы всех задач через classify_job; submitted/in_slo/late/dropped/unfinished — счётчики исходов
    # TODO: dropped_by_reason — число снятых задач по job.reason (пустую причину учесть как "unknown")
    # TODO: submitted_after_return и in_slo_after_return — только задачи, поступившие в момент t_back_s или позже
    # TODO: recovery_time_s — через recovery_time_s(...) по парам (job.enqueued_at, исход)
    ...


def build_report(
    policy: str, config: ScenarioConfig, jobs_by_class: Mapping[str, Sequence[Job]], ended_at_s: float
) -> ScenarioReport:
    classes: dict[str, ClassReport] = {}
    wasted = 0.0
    busy = 0.0
    for spec in config.classes:
        jobs = jobs_by_class.get(spec.name, ())
        classes[spec.name] = build_class_report(spec, jobs, config.outage_s)
        for job in jobs:
            outcome = classify_job(job, spec)
            if outcome in (OUTCOME_IN_SLO, OUTCOME_LATE):
                busy += spec.service_s
            if outcome == OUTCOME_LATE:
                wasted += spec.service_s
    return ScenarioReport(
        policy=policy,
        t_back_s=config.outage_s,
        classes=classes,
        recovery_time_s=max((c.recovery_time_s for c in classes.values()), default=0.0),
        wasted_service_s=wasted,
        busy_service_s=busy,
        ended_at_s=ended_at_s,
    )


def run_scenario(config: ScenarioConfig, factory: SelectorFactory, *, policy: str = "") -> ScenarioReport:
    # TODO: clock = ManualClock(); queue = JobQueue(clock=clock, visibility_timeout_s=1e9, max_attempts=1);
    #       queue.selector = factory(queue). Расписание — arrival_schedule(config); t_back = config.outage_s.
    # TODO: цикл по событиям. Ближайший момент — минимум из: следующего поступления, окончания работы самого
    #       раннего занятого воркера и t_back (пока он не наступил). Событий нет -> выход.
    #       Часы переводятся в этот момент (clock.advance), назад не идут.
    # TODO: в момент t по порядку: (1) воркеры, закончившие работу (finish <= t), подтверждают задачу через
    #       queue.ack(job_id, worker_id); (2) все поступления с at <= t ставятся в очередь
    #       (queue.enqueue(payload, job_class=spec.name, ttl_s=spec.ttl_s)); id запоминаются по классам;
    #       (3) если t >= t_back: свободные воркеры по возрастанию номера берут задачи queue.dequeue(worker_id);
    #       None — больше задач нет, остальные воркеры простаивают; задача занимает воркера на service_s её класса
    # TODO: после цикла queue.stats() (приводит сроки к текущему моменту), собрать итоговые копии задач через
    #       queue.get(job_id) по классам и вернуть build_report(policy, config, jobs_by_class, clock())
    ...


# ---- готовые настройки сценария ------------------------------------------------------------------


def default_scenario(*, with_ttl: bool = True) -> ScenarioConfig:
    return ScenarioConfig(
        classes=(
            ClassSpec("interactive", rate_rps=2.5, service_s=1.0, slo_s=10.0, ttl_s=20.0 if with_ttl else None),
            ClassSpec("batch", rate_rps=0.35, service_s=2.0, slo_s=None, ttl_s=None),
        ),
        workers=5,
        outage_s=40.0,
        arrivals_until_s=120.0,
    )


def default_policies(
    *,
    switch_wait_s: float = 5.0,
    codel_target_s: float = 3.0,
    codel_interval_s: float = 1.0,
    deferred_classes: Collection[str] = ("batch",),
) -> dict[str, SelectorFactory]:
    return {
        POLICY_FIFO: lambda queue: FifoSelector(),
        POLICY_ADAPTIVE_LIFO: lambda queue: AdaptiveLifoSelector(switch_wait_s, deferred_classes=deferred_classes),
        POLICY_CODEL: lambda queue: CoDelSelector(
            codel_target_s, codel_interval_s, shed=queue.cancel, deferred_classes=deferred_classes
        ),
    }


def compare_policies(
    config: ScenarioConfig, factories: Mapping[str, SelectorFactory] | None = None
) -> dict[str, ScenarioReport]:
    chosen = default_policies() if factories is None else factories
    return {name: run_scenario(config, factory, policy=name) for name, factory in chosen.items()}
