"""Тесты урока 2.4: политики разбора backlog (adaptive LIFO, CoDel) и сценарий «сбой и возврат кластера».

Первое задание: формулы, AdaptiveLifoSelector, CoDelSelector.
Второе задание: classify_job, recovery_time_s, build_class_report, run_scenario.
Сначала нужно выполнить задание урока 2.2 (app/scaling/job_queue.py): политики работают поверх очереди.
"""

from __future__ import annotations

import math

import pytest

from app.reliability.vtime import ManualClock
from app.scaling.backlog import (
    OUTCOME_DROPPED,
    OUTCOME_IN_SLO,
    OUTCOME_LATE,
    OUTCOME_UNFINISHED,
    POLICIES,
    POLICY_ADAPTIVE_LIFO,
    POLICY_CODEL,
    POLICY_FIFO,
    REASON_CODEL,
    AdaptiveLifoSelector,
    ClassSpec,
    CoDelSelector,
    ScenarioConfig,
    arrival_schedule,
    build_class_report,
    classify_job,
    compare_policies,
    default_policies,
    default_scenario,
    drain_time_s,
    recovery_time_s,
    run_scenario,
    time_to_wait_below_s,
)
from app.scaling.job_queue import REASON_DEADLINE, FifoSelector, Job, JobQueue, JobStatus, PendingJob


def pj(index: int, enqueued_at: float, job_class: str = "interactive") -> PendingJob:
    return PendingJob(
        job_id=f"j{index}",
        seq=index,
        tenant="t",
        job_class=job_class,
        est_tokens=0,
        enqueued_at=enqueued_at,
        deadline_at=None,
        attempts=0,
    )


def make_job(
    status: JobStatus,
    *,
    enqueued_at: float = 0.0,
    finished_at: float | None = None,
    job_class: str = "interactive",
    reason: str | None = None,
) -> Job:
    return Job(
        job_id="x",
        payload={},
        tenant="t",
        job_class=job_class,
        est_tokens=0,
        enqueued_at=enqueued_at,
        seq=0,
        status=status,
        finished_at=finished_at,
        reason=reason,
    )


# ======================================= Задание 1: формулы и политики ===========================


@pytest.mark.unit
class TestFormulas:
    def test_drain_time_basic(self):
        assert drain_time_s(100, 10, 5) == pytest.approx(20.0)

    def test_drain_time_zero_backlog(self):
        assert drain_time_s(0, 10, 5) == 0.0
        assert drain_time_s(0, 5, 10) == 0.0

    def test_drain_time_never_when_capacity_not_above_arrival(self):
        assert drain_time_s(100, 5, 5) == math.inf
        assert drain_time_s(100, 4, 5) == math.inf

    def test_drain_time_story_numbers(self):
        # сбой 20 минут при 25000 задач: поток 25000/1200 в секунду; чтобы разобрать за 35 минут, нужна ёмкость
        arrival = 25000 / 1200
        capacity = arrival + 25000 / (35 * 60)
        assert drain_time_s(25000, capacity, arrival) == pytest.approx(35 * 60)
        assert arrival / capacity == pytest.approx(0.636, abs=0.001)

    @pytest.mark.parametrize(
        "args",
        [(-1, 10, 5), (10, 0, 5), (10, -1, 5), (10, 10, -1), (math.nan, 10, 5), (10, math.inf, 5), (10, 10, math.nan)],
    )
    def test_drain_time_validates(self, args):
        with pytest.raises(ValueError):
            drain_time_s(*args)

    def test_time_to_wait_below(self):
        # backlog 100 при ёмкости 10: ожидание нового запроса 10 с; убывает на (10-5)/10 = 0,5 с за секунду
        assert time_to_wait_below_s(100, 10, 5, 2) == pytest.approx(16.0)

    def test_time_to_wait_below_already_below(self):
        assert time_to_wait_below_s(100, 10, 5, 10) == 0.0
        assert time_to_wait_below_s(100, 10, 5, 12) == 0.0
        assert time_to_wait_below_s(100, 5, 5, 25) == 0.0

    def test_time_to_wait_below_never(self):
        assert time_to_wait_below_s(100, 5, 5, 2) == math.inf

    def test_zero_target_equals_drain_time(self):
        assert time_to_wait_below_s(100, 10, 5, 0) == pytest.approx(drain_time_s(100, 10, 5))

    def test_time_to_wait_below_validates(self):
        with pytest.raises(ValueError):
            time_to_wait_below_s(100, 10, 5, -1)
        with pytest.raises(ValueError):
            time_to_wait_below_s(100, 0, 5, 1)
        with pytest.raises(ValueError):
            time_to_wait_below_s(-1, 10, 5, 1)


@pytest.mark.unit
class TestAdaptiveLifo:
    def test_validates(self):
        for bad in (0, -1, math.nan, math.inf, True):
            with pytest.raises(ValueError):
                AdaptiveLifoSelector(bad)

    def test_empty_returns_none(self):
        assert AdaptiveLifoSelector(5.0).select([], 100.0) is None

    def test_calm_queue_is_fifo(self):
        pending = [pj(0, 98.0), pj(1, 99.0), pj(2, 99.5)]
        selector = AdaptiveLifoSelector(5.0)
        assert not selector.is_overloaded(pending, 100.0)
        assert selector.select(pending, 100.0) == "j0"

    def test_overloaded_queue_is_lifo(self):
        pending = [pj(0, 90.0), pj(1, 99.0), pj(2, 99.5)]
        selector = AdaptiveLifoSelector(5.0)
        assert selector.is_overloaded(pending, 100.0)
        assert selector.select(pending, 100.0) == "j2"

    def test_threshold_is_inclusive(self):
        pending = [pj(0, 95.0), pj(1, 99.0)]
        selector = AdaptiveLifoSelector(5.0)
        assert selector.select(pending, 100.0) == "j1"        # ожидание ровно 5 с: уже перегрузка
        assert selector.select(pending, 99.9) == "j0"         # 4,9 с: ещё нет

    def test_does_not_depend_on_input_order(self):
        pending = [pj(2, 99.5), pj(0, 90.0), pj(1, 99.0)]
        assert AdaptiveLifoSelector(5.0).select(pending, 100.0) == "j2"
        calm = [pj(1, 99.5), pj(0, 99.0), pj(2, 99.8)]
        assert AdaptiveLifoSelector(5.0).select(calm, 100.0) == "j0"

    def test_stateless_between_calls(self):
        selector = AdaptiveLifoSelector(5.0)
        assert selector.select([pj(0, 90.0), pj(1, 99.0)], 100.0) == "j1"
        assert selector.select([pj(0, 99.0), pj(1, 99.5)], 100.0) == "j0"

    def test_deferred_class_served_only_when_nothing_else(self):
        selector = AdaptiveLifoSelector(5.0, deferred_classes=("batch",))
        pending = [pj(0, 50.0, "batch"), pj(1, 99.0), pj(2, 99.5)]
        assert selector.select(pending, 100.0) == "j1"        # batch старше, но интерактив идёт первым
        assert selector.select([pj(0, 50.0, "batch"), pj(1, 60.0, "batch")], 100.0) == "j0"   # у batch — FIFO

    def test_deferred_class_does_not_trigger_lifo(self):
        selector = AdaptiveLifoSelector(5.0, deferred_classes=("batch",))
        pending = [pj(0, 10.0, "batch"), pj(1, 98.0), pj(2, 99.0)]
        assert not selector.is_overloaded(pending, 100.0)
        assert selector.select(pending, 100.0) == "j1"

    def test_only_deferred_is_not_overloaded(self):
        selector = AdaptiveLifoSelector(5.0, deferred_classes=("batch",))
        assert not selector.is_overloaded([pj(0, 10.0, "batch")], 100.0)

    def test_on_real_queue_order_changes_with_load(self):
        clock = ManualClock()
        queue = JobQueue(clock=clock)
        queue.selector = AdaptiveLifoSelector(5.0)
        ids = []
        for _ in range(4):
            ids.append(queue.enqueue({"n": len(ids)}).job.job_id)
            clock.advance(1.0)                                  # ожидание старейшей: 4 с
        assert queue.dequeue("w").job_id == ids[0]              # ещё FIFO
        clock.advance(2.0)                                      # теперь старейшая ждёт 6 с, остальные 5, 4, 3
        assert queue.dequeue("w").job_id == ids[3]              # LIFO: самая свежая
        assert queue.dequeue("w").job_id == ids[2]


@pytest.mark.unit
class TestCoDel:
    @staticmethod
    def make(target: float = 2.0, interval: float = 4.0, **kwargs):
        dropped: list[tuple[str, str]] = []
        selector = CoDelSelector(target, interval, shed=lambda job_id, reason: dropped.append((job_id, reason)), **kwargs)
        return selector, dropped

    @staticmethod
    def alive(pending, dropped):
        gone = {job_id for job_id, _ in dropped}
        return [p for p in pending if p.job_id not in gone]

    def test_validates(self):
        for bad in (0, -1, math.nan, math.inf):
            with pytest.raises(ValueError):
                CoDelSelector(bad, 1.0, shed=lambda *_: None)
            with pytest.raises(ValueError):
                CoDelSelector(1.0, bad, shed=lambda *_: None)

    def test_empty_returns_none(self):
        selector, dropped = self.make()
        assert selector.select([], 10.0) is None
        assert dropped == []

    def test_short_queue_is_fifo_without_drops(self):
        selector, dropped = self.make()
        pending = [pj(0, 9.0), pj(1, 9.5)]
        for now in (10.0, 20.0, 30.0):
            assert selector.select(pending, now if now == 10.0 else 10.0) == "j0"
        assert dropped == [] and not selector.dropping

    def test_standing_queue_starts_dropping_only_after_interval(self):
        selector, dropped = self.make(target=2.0, interval=4.0)
        pending = [pj(i, float(i)) for i in range(8)]          # j0 ждёт с t=0
        assert selector.select(pending, 3.0) == "j0"           # 3 с >= target: засекли начало, срока ещё нет
        assert selector.select(pending, 6.0) == "j0"           # прошло 3 с < interval: пока не отбрасываем
        assert dropped == [] and not selector.dropping
        assert selector.select(pending, 7.0) == "j1"           # interval вышел: отбросили j0 и вернули следующую
        assert dropped == [("j0", REASON_CODEL)]
        assert selector.dropping and selector.count == 1

    def test_drop_spacing_shrinks_as_inverse_sqrt_of_count(self):
        selector, dropped = self.make(target=2.0, interval=4.0)
        pending = [pj(i, float(i) * 0.1) for i in range(30)]   # очень старые задачи: все давно выше target
        selector.select(pending, 3.0)                          # засекли
        assert selector.select(self.alive(pending, dropped), 7.0) == "j1"     # drop #1, drop_next = 7 + 4 = 11
        assert selector.select(self.alive(pending, dropped), 10.9) == "j1"    # рано
        assert len(dropped) == 1
        assert selector.select(self.alive(pending, dropped), 11.0) == "j2"    # drop #2, drop_next = 11 + 4/sqrt(2)
        assert [d for d, _ in dropped] == ["j0", "j1"]
        assert selector.select(self.alive(pending, dropped), 13.8) == "j2"    # 13,83 ещё не наступило
        assert selector.select(self.alive(pending, dropped), 13.83) == "j3"   # drop #3, drop_next += 4/sqrt(3)
        assert selector.count == 3
        assert selector.select(self.alive(pending, dropped), 16.13) == "j3"   # 13,83 + 2,31 = 16,14: рано
        assert selector.select(self.alive(pending, dropped), 16.15) == "j4"

    def test_catches_up_with_several_drops_in_one_call(self):
        selector, dropped = self.make(target=2.0, interval=4.0)
        pending = [pj(i, 0.0) for i in range(30)]
        selector.select(pending, 3.0)
        selector.select(self.alive(pending, dropped), 7.0)                    # drop #1
        # долгая пауза: drop_next = 11, 13.83, 16.14, ... -> к t=20 «просрочены» несколько отбрасываний
        chosen = selector.select(self.alive(pending, dropped), 20.0)
        assert len(dropped) >= 4
        assert chosen == f"j{len(dropped)}"

    def test_stops_dropping_when_head_is_fresh(self):
        selector, dropped = self.make(target=2.0, interval=4.0)
        old = [pj(i, 0.0) for i in range(5)]
        selector.select(old, 3.0)
        selector.select(self.alive(old, dropped), 7.0)
        assert selector.dropping
        fresh = [pj(10, 19.0), pj(11, 19.5)]                                  # ждали меньше target
        assert selector.select(fresh, 20.0) == "j10"
        assert not selector.dropping
        assert len(dropped) == 1

    def test_last_job_is_never_dropped(self):
        selector, dropped = self.make(target=2.0, interval=4.0)
        pending = [pj(0, 0.0)]
        for now in (3.0, 10.0, 100.0):
            assert selector.select(pending, now) == "j0"
        assert dropped == []

    def test_deferred_class_is_never_dropped_and_served_last(self):
        selector, dropped = self.make(target=2.0, interval=4.0, deferred_classes=("batch",))
        pending = [pj(0, 0.0, "batch"), pj(1, 0.0, "batch"), pj(2, 9.5), pj(3, 9.8)]
        assert selector.select(pending, 10.0) == "j2"          # интерактив первым, batch не мешает
        assert dropped == []
        assert selector.select([pj(0, 0.0, "batch"), pj(1, 1.0, "batch")], 50.0) == "j0"
        assert dropped == []

    def test_resets_when_queue_empties(self):
        selector, dropped = self.make(target=2.0, interval=4.0)
        pending = [pj(i, 0.0) for i in range(5)]
        selector.select(pending, 3.0)
        selector.select(self.alive(pending, dropped), 7.0)
        assert selector.dropping
        assert selector.select([], 8.0) is None
        assert not selector.dropping and selector.count == 0
        # после опустошения отсчёт начинается заново
        again = [pj(20 + i, 8.0) for i in range(5)]
        assert selector.select(again, 12.0) == "j20"         # засекли
        assert selector.select(again, 15.9) == "j20"
        assert len(dropped) == 1

    def test_cancels_through_queue_with_reason(self):
        clock = ManualClock()
        queue = JobQueue(clock=clock)
        queue.selector = CoDelSelector(2.0, 4.0, shed=queue.cancel)
        ids = []
        for _ in range(8):
            ids.append(queue.enqueue({"n": len(ids)}).job.job_id)
            clock.advance(0.1)
        clock.advance(3.0)
        assert queue.dequeue("w").job_id == ids[0]              # засекли: j0 ждёт 3,8 с
        queue.nack(ids[0], "w", "retry")                        # вернули в очередь, чтобы не мешала
        clock.advance(4.0)
        job = queue.dequeue("w")
        assert job.job_id == ids[1]
        dropped = queue.get(ids[0])
        assert dropped.status is JobStatus.CANCELLED and dropped.reason == REASON_CODEL
        assert queue.stats().by_reason == {REASON_CODEL: 1}


# ======================================= Задание 2: отчёт и сценарий ============================


@pytest.mark.unit
class TestClassification:
    spec = ClassSpec("interactive", rate_rps=1.0, service_s=1.0, slo_s=5.0)

    def test_succeeded_within_slo(self):
        job = make_job(JobStatus.SUCCEEDED, enqueued_at=10.0, finished_at=14.0)
        assert classify_job(job, self.spec) == OUTCOME_IN_SLO

    def test_slo_boundary_is_inclusive(self):
        job = make_job(JobStatus.SUCCEEDED, enqueued_at=10.0, finished_at=15.0)
        assert classify_job(job, self.spec) == OUTCOME_IN_SLO

    def test_succeeded_too_late(self):
        job = make_job(JobStatus.SUCCEEDED, enqueued_at=10.0, finished_at=15.5)
        assert classify_job(job, self.spec) == OUTCOME_LATE

    def test_class_without_slo_is_always_in_slo_if_done(self):
        spec = ClassSpec("batch", rate_rps=1.0, service_s=1.0, slo_s=None)
        job = make_job(JobStatus.SUCCEEDED, enqueued_at=0.0, finished_at=10_000.0, job_class="batch")
        assert classify_job(job, spec) == OUTCOME_IN_SLO

    @pytest.mark.parametrize("status", [JobStatus.EXPIRED, JobStatus.CANCELLED, JobStatus.DEAD])
    def test_removed_jobs_are_dropped(self, status):
        assert classify_job(make_job(status, finished_at=3.0), self.spec) == OUTCOME_DROPPED

    @pytest.mark.parametrize("status", [JobStatus.QUEUED, JobStatus.RUNNING])
    def test_active_jobs_are_unfinished(self, status):
        assert classify_job(make_job(status), self.spec) == OUTCOME_UNFINISHED


@pytest.mark.unit
class TestRecoveryAndClassReport:
    def test_recovery_is_last_bad_arrival_after_return(self):
        outcomes = [(10.0, OUTCOME_LATE), (31.0, OUTCOME_LATE), (35.0, OUTCOME_DROPPED), (40.0, OUTCOME_IN_SLO),
                    (45.0, OUTCOME_IN_SLO)]
        assert recovery_time_s(outcomes, 30.0) == pytest.approx(5.0)

    def test_recovery_ignores_bad_jobs_before_return(self):
        outcomes = [(1.0, OUTCOME_LATE), (29.9, OUTCOME_DROPPED), (30.0, OUTCOME_IN_SLO)]
        assert recovery_time_s(outcomes, 30.0) == 0.0

    def test_arrival_at_return_moment_counts(self):
        assert recovery_time_s([(30.0, OUTCOME_LATE)], 30.0) == 0.0
        assert recovery_time_s([(30.0, OUTCOME_LATE), (31.0, OUTCOME_UNFINISHED)], 30.0) == pytest.approx(1.0)

    def test_recovery_empty(self):
        assert recovery_time_s([], 30.0) == 0.0

    def test_build_class_report_counts(self):
        spec = ClassSpec("interactive", rate_rps=1.0, service_s=1.0, slo_s=5.0)
        jobs = [
            make_job(JobStatus.SUCCEEDED, enqueued_at=1.0, finished_at=3.0),                       # до возврата, в SLO
            make_job(JobStatus.SUCCEEDED, enqueued_at=2.0, finished_at=30.0),                      # до возврата, поздно
            make_job(JobStatus.EXPIRED, enqueued_at=5.0, finished_at=31.0, reason=REASON_DEADLINE),
            make_job(JobStatus.CANCELLED, enqueued_at=40.0, finished_at=41.0, reason=REASON_CODEL),
            make_job(JobStatus.SUCCEEDED, enqueued_at=45.0, finished_at=47.0),                     # после возврата, в SLO
            make_job(JobStatus.SUCCEEDED, enqueued_at=50.0, finished_at=58.0),                     # после возврата, поздно
            make_job(JobStatus.QUEUED, enqueued_at=60.0),
        ]
        report = build_class_report(spec, jobs, 30.0)
        assert (report.submitted, report.in_slo, report.late, report.dropped, report.unfinished) == (7, 2, 2, 2, 1)
        assert report.dropped_by_reason == {REASON_DEADLINE: 1, REASON_CODEL: 1}
        assert report.submitted_after_return == 4
        assert report.in_slo_after_return == 1
        assert report.in_slo_share == pytest.approx(2 / 7)
        assert report.dropped_share == pytest.approx(2 / 7)
        assert report.in_slo_share_after_return == pytest.approx(1 / 4)
        assert report.recovery_time_s == pytest.approx(60.0 - 30.0)       # последняя плохая после возврата: поступила в 60

    def test_build_class_report_empty(self):
        spec = ClassSpec("interactive", rate_rps=1.0, service_s=1.0, slo_s=5.0)
        report = build_class_report(spec, [], 30.0)
        assert report.submitted == 0 and report.in_slo_share == 0.0 and report.recovery_time_s == 0.0
        assert report.dropped_by_reason == {}


TINY = ScenarioConfig(
    classes=(ClassSpec("a", rate_rps=1.0, service_s=0.5, slo_s=2.0),),
    workers=1,
    outage_s=3.0,
    arrivals_until_s=6.0,
)


@pytest.mark.unit
class TestTinyScenario:
    """Крошечный сценарий, который можно проверить на бумаге: 6 задач в моменты 0,5; 1,5; ...; 5,5."""

    def test_arrival_schedule_is_deterministic(self):
        times = [a.at for a in arrival_schedule(TINY)]
        assert times == [0.5, 1.5, 2.5, 3.5, 4.5, 5.5]

    def test_fifo_by_hand(self):
        report = run_scenario(TINY, lambda queue: FifoSelector(), policy=POLICY_FIFO)
        a = report.classes["a"]
        # задержки: 3,0 и 2,5 (поздно), далее 2,0 (граница включительно), 1,5, 1,0, 0,5
        assert (a.submitted, a.in_slo, a.late, a.dropped, a.unfinished) == (6, 4, 2, 0, 0)
        assert a.submitted_after_return == 3 and a.in_slo_after_return == 3
        assert a.recovery_time_s == 0.0
        assert report.wasted_service_s == pytest.approx(1.0)
        assert report.busy_service_s == pytest.approx(3.0)
        assert report.wasted_share == pytest.approx(1 / 3)
        assert report.ended_at_s == pytest.approx(6.0)
        assert report.t_back_s == 3.0 and report.policy == POLICY_FIFO

    def test_ttl_drops_stale_job_before_return(self):
        config = ScenarioConfig(
            classes=(ClassSpec("a", rate_rps=1.0, service_s=0.5, slo_s=2.0, ttl_s=2.0),),
            workers=1,
            outage_s=3.0,
            arrivals_until_s=6.0,
        )
        report = run_scenario(config, lambda queue: FifoSelector())
        a = report.classes["a"]
        assert a.dropped == 1 and a.dropped_by_reason == {REASON_DEADLINE: 1}
        assert (a.in_slo, a.late, a.unfinished) == (5, 0, 0)

    def test_workers_do_not_start_before_return(self):
        config = ScenarioConfig(
            classes=(ClassSpec("a", rate_rps=1.0, service_s=0.5, slo_s=100.0),),
            workers=4,
            outage_s=3.0,
            arrivals_until_s=3.0,
        )
        report = run_scenario(config, lambda queue: FifoSelector())
        # три задачи (0,5; 1,5; 2,5) начнут выполняться только в момент 3,0 и закончатся в 3,5
        assert report.ended_at_s == pytest.approx(3.5)
        assert report.classes["a"].in_slo == 3

    def test_lifo_serves_fresh_first_in_tiny_scenario(self):
        config = ScenarioConfig(
            classes=(ClassSpec("a", rate_rps=2.0, service_s=0.5, slo_s=1.0),),
            workers=1,
            outage_s=4.0,
            arrivals_until_s=8.0,
        )
        fifo = run_scenario(config, lambda queue: FifoSelector())
        lifo = run_scenario(config, lambda queue: AdaptiveLifoSelector(1.0))
        assert lifo.classes["a"].in_slo_after_return >= fifo.classes["a"].in_slo_after_return
        assert lifo.classes["a"].recovery_time_s <= fifo.classes["a"].recovery_time_s
        assert lifo.classes["a"].unfinished == 0 and fifo.classes["a"].unfinished == 0


@pytest.fixture(scope="module")
def story_reports():
    """Сценарий из story в масштабе 1:30: сбой 40 с, поток 2,85 задачи/с, загрузка 0,64. Шесть прогонов — около 2 с."""
    return {
        "no_ttl": compare_policies(default_scenario(with_ttl=False)),
        "ttl": compare_policies(default_scenario(with_ttl=True)),
    }


@pytest.mark.unit
class TestStoryScenario:
    def test_scenario_parameters(self):
        config = default_scenario(with_ttl=False)
        assert config.utilization == pytest.approx(0.64)
        assert config.arrival_rps == pytest.approx(2.85)
        # как в story: разбор backlog занимает ≈1,75 длительности сбоя
        drain = drain_time_s(config.arrival_rps * config.outage_s, config.capacity_rps, config.arrival_rps)
        assert drain / config.outage_s == pytest.approx(1.78, abs=0.03)

    def test_default_policies_and_names(self):
        assert tuple(default_policies()) == POLICIES == (POLICY_FIFO, POLICY_ADAPTIVE_LIFO, POLICY_CODEL)

    def test_every_job_is_accounted_for(self, story_reports):
        for reports in story_reports.values():
            for report in reports.values():
                for name, cls in report.classes.items():
                    assert cls.submitted == cls.in_slo + cls.late + cls.dropped + cls.unfinished
                    assert cls.unfinished == 0
                assert report.classes["interactive"].submitted == 300
                assert report.classes["batch"].submitted == 42

    def test_fifo_without_deadlines_reproduces_the_incident(self, story_reports):
        fifo = story_reports["no_ttl"][POLICY_FIFO].classes["interactive"]
        report = story_reports["no_ttl"][POLICY_FIFO]
        config = default_scenario(with_ttl=False)
        backlog = config.arrival_rps * config.outage_s
        predicted = time_to_wait_below_s(backlog, config.capacity_rps, config.arrival_rps, 9.0)
        assert 40.0 <= fifo.recovery_time_s <= 50.0
        assert fifo.recovery_time_s == pytest.approx(predicted, rel=0.1)
        assert fifo.dropped == 0                                    # без сроков никто не отброшен...
        assert fifo.late > fifo.in_slo                              # ...зато большинство ответов опоздало
        assert report.wasted_share > 0.45                           # половина GPU-времени ушла на «мёртвую» работу

    def test_adaptive_lifo_recovers_immediately_for_fresh_requests(self, story_reports):
        lifo = story_reports["no_ttl"][POLICY_ADAPTIVE_LIFO]
        fifo = story_reports["no_ttl"][POLICY_FIFO]
        assert lifo.classes["interactive"].in_slo_share_after_return == 1.0
        assert lifo.recovery_time_s == 0.0
        assert lifo.wasted_share < fifo.wasted_share
        assert lifo.classes["interactive"].dropped == 0             # старые не отброшены, а обслужены по остаточному принципу

    def test_codel_sheds_stale_work_without_deadlines(self, story_reports):
        codel = story_reports["no_ttl"][POLICY_CODEL]
        fifo = story_reports["no_ttl"][POLICY_FIFO]
        interactive = codel.classes["interactive"]
        assert interactive.dropped > 0
        assert interactive.dropped_by_reason == {REASON_CODEL: interactive.dropped}
        assert 0.0 < codel.recovery_time_s < fifo.recovery_time_s / 2
        assert codel.wasted_share < fifo.wasted_share / 2

    def test_batch_is_never_dropped_and_finishes_later(self, story_reports):
        for reports in story_reports.values():
            for policy in (POLICY_ADAPTIVE_LIFO, POLICY_CODEL):
                batch = reports[policy].classes["batch"]
                assert batch.dropped == 0
                assert batch.in_slo == batch.submitted               # у batch нет SLO: «в SLO» = «выполнена»

    def test_deadlines_bound_fifo_recovery(self, story_reports):
        with_ttl = story_reports["ttl"][POLICY_FIFO]
        without = story_reports["no_ttl"][POLICY_FIFO]
        assert with_ttl.classes["interactive"].dropped_by_reason.get(REASON_DEADLINE, 0) > 0
        assert with_ttl.recovery_time_s < without.recovery_time_s / 2
        assert with_ttl.wasted_share < without.wasted_share
        # но FIFO со сроком всё равно хуже, чем политики, которые берут свежее первым или отбрасывают по времени ожидания
        assert with_ttl.recovery_time_s > story_reports["ttl"][POLICY_CODEL].recovery_time_s
        assert with_ttl.recovery_time_s > story_reports["ttl"][POLICY_ADAPTIVE_LIFO].recovery_time_s

    def test_with_deadlines_lifo_wastes_least(self, story_reports):
        ttl = story_reports["ttl"]
        assert ttl[POLICY_ADAPTIVE_LIFO].wasted_share < 0.1
        assert ttl[POLICY_ADAPTIVE_LIFO].wasted_share < ttl[POLICY_CODEL].wasted_share < ttl[POLICY_FIFO].wasted_share

    def test_codel_reasons_split_between_deadline_and_codel(self, story_reports):
        reasons = story_reports["ttl"][POLICY_CODEL].classes["interactive"].dropped_by_reason
        assert reasons.get(REASON_DEADLINE, 0) > 0 and reasons.get(REASON_CODEL, 0) > 0

    def test_run_is_deterministic(self):
        config = default_scenario(with_ttl=True)
        small = ScenarioConfig(config.classes, config.workers, 10.0, 30.0)
        first = run_scenario(small, default_policies()[POLICY_CODEL], policy=POLICY_CODEL)
        second = run_scenario(small, default_policies()[POLICY_CODEL], policy=POLICY_CODEL)
        assert first == second
