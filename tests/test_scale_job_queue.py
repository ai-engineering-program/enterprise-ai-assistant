import asyncio
import itertools

import pytest
from fastapi.testclient import TestClient

from app.reliability.vtime import ManualClock, run_virtual
from app.scaling.job_queue import (
    REASON_CANCELLED,
    REASON_DEADLINE,
    REASON_MAX_ATTEMPTS,
    REASON_NON_RETRYABLE,
    FifoSelector,
    IdempotencyConflict,
    JobQueue,
    JobStatus,
    LeaseLost,
    PendingJob,
    UnknownJob,
    create_app,
)


def make_queue(clock: ManualClock | None = None, **kwargs):
    clock = clock or ManualClock()
    counter = itertools.count(1)
    kwargs.setdefault("id_factory", lambda: f"j{next(counter)}")
    return JobQueue(clock=clock, **kwargs), clock


def pending(job_id, seq, **kw):
    base = dict(tenant="t", job_class="interactive", est_tokens=0, enqueued_at=0.0, deadline_at=None, attempts=0)
    base.update(kw)
    return PendingJob(job_id=job_id, seq=seq, **base)


class LifoSelector:
    """Политика-заглушка для тестов точки расширения: самая новая задача первой."""

    def __init__(self):
        self.calls = []

    def select(self, pending_jobs, now):
        self.calls.append((list(pending_jobs), now))
        return max(pending_jobs, key=lambda p: p.seq).job_id if pending_jobs else None


@pytest.mark.unit
class TestFifoSelector:
    def test_empty_returns_none(self):
        assert FifoSelector().select([], 0.0) is None

    def test_picks_lowest_seq_regardless_of_input_order(self):
        items = [pending("c", 7), pending("a", 2), pending("b", 5)]
        assert FifoSelector().select(items, 10.0) == "a"

    def test_pending_helpers(self):
        p = pending("a", 0, enqueued_at=10.0, deadline_at=40.0)
        assert p.waited_s(25.0) == 15.0
        assert p.remaining_s(25.0) == 15.0
        assert pending("b", 1).remaining_s(25.0) is None


@pytest.mark.unit
class TestEnqueue:
    def test_new_job_fields(self):
        q, clock = make_queue()
        clock.advance(100.0)
        res = q.enqueue({"doc": "d1"}, tenant="acme", job_class="batch", est_tokens=1200, ttl_s=60)
        job = res.job
        assert res.created is True
        assert job.job_id == "j1"
        assert job.status is JobStatus.QUEUED
        assert (job.tenant, job.job_class, job.est_tokens) == ("acme", "batch", 1200)
        assert job.enqueued_at == 100.0
        assert job.deadline_at == 160.0
        assert job.attempts == 0
        assert job.payload == {"doc": "d1"}

    def test_no_ttl_means_no_deadline(self):
        q, _ = make_queue()
        assert q.enqueue({"a": 1}).job.deadline_at is None

    def test_seq_grows(self):
        q, _ = make_queue()
        seqs = [q.enqueue({"n": i}).job.seq for i in range(3)]
        assert seqs == sorted(set(seqs)) and len(seqs) == 3

    def test_idempotent_repeat_returns_same_job(self):
        q, clock = make_queue()
        first = q.enqueue({"report": 7}, tenant="acme", idempotency_key="k1", ttl_s=300)
        clock.advance(60)
        again = q.enqueue({"report": 7}, tenant="acme", idempotency_key="k1", ttl_s=300)
        assert first.created is True and again.created is False
        assert again.job.job_id == first.job.job_id
        assert again.job.deadline_at == first.job.deadline_at  # срок не продлевается повтором
        assert q.stats().counts["queued"] == 1

    def test_idempotent_repeat_sees_current_status(self):
        q, _ = make_queue()
        q.enqueue({"report": 7}, idempotency_key="k1")
        q.dequeue("w1")
        again = q.enqueue({"report": 7}, idempotency_key="k1")
        assert again.created is False
        assert again.job.status is JobStatus.RUNNING

    def test_key_is_scoped_per_tenant(self):
        q, _ = make_queue()
        a = q.enqueue({"x": 1}, tenant="acme", idempotency_key="same")
        b = q.enqueue({"x": 1}, tenant="globex", idempotency_key="same")
        assert a.created and b.created
        assert a.job.job_id != b.job.job_id

    def test_same_key_other_payload_conflicts(self):
        q, _ = make_queue()
        q.enqueue({"report": 7}, idempotency_key="k1")
        with pytest.raises(IdempotencyConflict):
            q.enqueue({"report": 8}, idempotency_key="k1")
        assert q.stats().counts["queued"] == 1

    def test_without_key_every_call_creates_job(self):
        q, _ = make_queue()
        q.enqueue({"report": 7})
        q.enqueue({"report": 7})
        assert q.stats().counts["queued"] == 2

    def test_returned_job_is_a_copy(self):
        q, _ = make_queue()
        job = q.enqueue({"a": 1}).job
        job.status = JobStatus.SUCCEEDED
        job.attempts = 99
        stored = q.get(job.job_id)
        assert stored.status is JobStatus.QUEUED and stored.attempts == 0

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"tenant": ""},
            {"job_class": ""},
            {"est_tokens": -1},
            {"est_tokens": True},
            {"est_tokens": 1.5},
            {"ttl_s": 0},
            {"ttl_s": -5},
            {"ttl_s": float("nan")},
            {"ttl_s": float("inf")},
            {"ttl_s": True},
            {"idempotency_key": ""},
        ],
    )
    def test_invalid_arguments(self, kwargs):
        q, _ = make_queue()
        with pytest.raises(ValueError):
            q.enqueue({"a": 1}, **kwargs)
        assert q.stats().counts["queued"] == 0

    def test_constructor_validation(self):
        with pytest.raises(ValueError):
            JobQueue(visibility_timeout_s=0)
        with pytest.raises(ValueError):
            JobQueue(max_attempts=0)


@pytest.mark.unit
class TestDequeue:
    def test_empty_queue(self):
        q, _ = make_queue()
        assert q.dequeue("w1") is None

    def test_fifo_by_default(self):
        q, _ = make_queue()
        ids = [q.enqueue({"n": i}).job.job_id for i in range(3)]
        got = [q.dequeue("w1").job_id for _ in range(3)]
        assert got == ids
        assert q.dequeue("w1") is None

    def test_dequeue_sets_lease(self):
        q, clock = make_queue(visibility_timeout_s=30.0)
        q.enqueue({"a": 1})
        clock.advance(5.0)
        job = q.dequeue("w1")
        assert job.status is JobStatus.RUNNING
        assert job.worker_id == "w1"
        assert job.attempts == 1
        assert job.started_at == 5.0
        assert job.lease_expires_at == 35.0

    def test_per_call_visibility_timeout(self):
        q, _ = make_queue(visibility_timeout_s=30.0)
        q.enqueue({"a": 1})
        assert q.dequeue("w1", visibility_timeout_s=300.0).lease_expires_at == 300.0

    def test_invalid_dequeue_arguments(self):
        q, _ = make_queue()
        q.enqueue({"a": 1})
        with pytest.raises(ValueError):
            q.dequeue("")
        with pytest.raises(ValueError):
            q.dequeue("w1", visibility_timeout_s=0)
        assert q.stats().counts["running"] == 0

    def test_running_job_is_not_dequeued_twice(self):
        q, _ = make_queue()
        q.enqueue({"a": 1})
        assert q.dequeue("w1") is not None
        assert q.dequeue("w2") is None

    def test_expired_job_is_never_dispatched(self):
        q, clock = make_queue()
        q.enqueue({"old": 1}, ttl_s=10)
        fresh = q.enqueue({"fresh": 1}, ttl_s=100).job
        clock.advance(10.0)  # ровно момент срока: старая задача уже просрочена
        job = q.dequeue("w1")
        assert job.job_id == fresh.job_id
        assert q.get("j1").status is JobStatus.EXPIRED
        assert q.get("j1").reason == REASON_DEADLINE

    def test_returned_job_is_a_copy(self):
        q, _ = make_queue()
        q.enqueue({"a": 1})
        job = q.dequeue("w1")
        job.status = JobStatus.SUCCEEDED
        assert q.get(job.job_id).status is JobStatus.RUNNING


@pytest.mark.unit
class TestSelectorExtensionPoint:
    def test_default_selector_is_fifo(self):
        q, _ = make_queue()
        assert isinstance(q.selector, FifoSelector)

    def test_custom_selector_decides_order(self):
        q, _ = make_queue(selector=LifoSelector())
        ids = [q.enqueue({"n": i}).job.job_id for i in range(3)]
        assert [q.dequeue("w").job_id for _ in range(3)] == list(reversed(ids))

    def test_selector_can_be_swapped_at_runtime(self):
        q, _ = make_queue()
        ids = [q.enqueue({"n": i}).job.job_id for i in range(3)]
        assert q.dequeue("w").job_id == ids[0]
        q.selector = LifoSelector()
        assert q.dequeue("w").job_id == ids[2]

    def test_selector_sees_metadata_and_only_waiting_jobs(self):
        sel = LifoSelector()
        q, clock = make_queue(selector=sel)
        q.enqueue({"a": 1}, tenant="acme", job_class="batch", est_tokens=25_000, ttl_s=100)
        clock.advance(7.0)
        q.enqueue({"b": 1}, tenant="globex", job_class="interactive", est_tokens=300)
        q.enqueue({"c": 1}, ttl_s=1)
        clock.advance(2.0)  # "c" просрочена
        q.dequeue("w1")     # выдана "b" (LIFO среди живых)
        q.dequeue("w1")     # выдана "a"; running-задач и просроченной селектор не видит
        first_call, now1 = sel.calls[0]
        assert now1 == 9.0
        assert [p.job_id for p in first_call] == ["j1", "j2"]
        a, b = first_call
        assert isinstance(a, PendingJob)
        assert (a.tenant, a.job_class, a.est_tokens, a.enqueued_at, a.deadline_at) == ("acme", "batch", 25_000, 0.0, 100.0)
        assert (b.tenant, b.job_class, b.est_tokens, b.enqueued_at, b.deadline_at) == ("globex", "interactive", 300, 7.0, None)
        second_call, _ = sel.calls[1]
        assert [p.job_id for p in second_call] == ["j1"]

    def test_selector_returning_none_keeps_job_waiting(self):
        class Hold:
            def select(self, pending_jobs, now):
                return None

        q, _ = make_queue(selector=Hold())
        q.enqueue({"a": 1})
        assert q.dequeue("w1") is None
        assert q.get("j1").status is JobStatus.QUEUED
        assert q.get("j1").attempts == 0

    def test_selector_returning_unknown_id_is_an_error(self):
        class Broken:
            def select(self, pending_jobs, now):
                return "nope"

        q, _ = make_queue(selector=Broken())
        q.enqueue({"a": 1})
        with pytest.raises(ValueError):
            q.dequeue("w1")
        assert q.get("j1").status is JobStatus.QUEUED

    def test_pending_exposes_waiting_jobs_for_policies(self):
        q, clock = make_queue()
        q.enqueue({"a": 1}, tenant="acme", est_tokens=10)
        clock.advance(3.0)
        q.enqueue({"b": 1}, tenant="globex", est_tokens=20)
        q.dequeue("w1")  # j1 ушла в работу
        view = q.pending()
        assert [p.job_id for p in view] == ["j2"]
        assert view[0].tenant == "globex" and view[0].est_tokens == 20
        assert view[0].waited_s(clock()) == 0.0


@pytest.mark.unit
class TestAckNackExtend:
    def test_ack_success(self):
        q, clock = make_queue()
        q.enqueue({"a": 1})
        job = q.dequeue("w1")
        clock.advance(4.0)
        done = q.ack(job.job_id, "w1", result={"text": "ok"})
        assert done.status is JobStatus.SUCCEEDED
        assert done.result == {"text": "ok"}
        assert done.finished_at == 4.0
        assert done.lease_expires_at is None
        assert q.get(job.job_id).status is JobStatus.SUCCEEDED

    def test_ack_requires_the_owner(self):
        q, _ = make_queue()
        q.enqueue({"a": 1})
        job = q.dequeue("w1")
        with pytest.raises(LeaseLost):
            q.ack(job.job_id, "w2")
        assert q.get(job.job_id).status is JobStatus.RUNNING

    def test_ack_unknown_job(self):
        q, _ = make_queue()
        with pytest.raises(UnknownJob):
            q.ack("missing", "w1")

    def test_ack_of_queued_or_finished_job_is_rejected(self):
        q, _ = make_queue()
        q.enqueue({"a": 1})
        with pytest.raises(LeaseLost):
            q.ack("j1", "w1")
        job = q.dequeue("w1")
        q.ack(job.job_id, "w1")
        with pytest.raises(LeaseLost):
            q.ack(job.job_id, "w1")

    def test_late_ack_after_lease_expiry_is_rejected(self):
        q, clock = make_queue(visibility_timeout_s=30.0)
        q.enqueue({"a": 1})
        job = q.dequeue("w1")
        clock.advance(30.0)  # ровно граница: lease уже потерян
        with pytest.raises(LeaseLost):
            q.ack(job.job_id, "w1")
        assert q.get(job.job_id).status is JobStatus.QUEUED

    def test_ack_just_before_expiry_is_accepted(self):
        q, clock = make_queue(visibility_timeout_s=30.0)
        q.enqueue({"a": 1})
        job = q.dequeue("w1")
        clock.advance(29.9)
        assert q.ack(job.job_id, "w1").status is JobStatus.SUCCEEDED

    def test_extend_lease_moves_expiry_from_now(self):
        q, clock = make_queue(visibility_timeout_s=30.0)
        q.enqueue({"a": 1})
        job = q.dequeue("w1")
        clock.advance(20.0)
        assert q.extend_lease(job.job_id, "w1") == 50.0
        clock.advance(25.0)  # t=45: без продления lease уже истёк бы
        assert q.get(job.job_id).status is JobStatus.RUNNING
        assert q.extend_lease(job.job_id, "w1", extend_s=100.0) == 145.0

    def test_extend_lease_checks_ownership_and_arguments(self):
        q, clock = make_queue(visibility_timeout_s=30.0)
        q.enqueue({"a": 1})
        job = q.dequeue("w1")
        with pytest.raises(LeaseLost):
            q.extend_lease(job.job_id, "w2")
        with pytest.raises(ValueError):
            q.extend_lease(job.job_id, "w1", extend_s=0)
        clock.advance(31.0)
        with pytest.raises(LeaseLost):
            q.extend_lease(job.job_id, "w1")

    def test_nack_returns_job_to_the_queue(self):
        q, _ = make_queue(max_attempts=3)
        q.enqueue({"a": 1})
        job = q.dequeue("w1")
        back = q.nack(job.job_id, "w1", "provider 503")
        assert back.status is JobStatus.QUEUED
        assert back.error == "provider 503"
        assert back.worker_id is None and back.lease_expires_at is None
        again = q.dequeue("w2")
        assert again.job_id == job.job_id and again.attempts == 2

    def test_redelivered_job_keeps_its_place_in_line(self):
        q, _ = make_queue()
        q.enqueue({"old": 1})
        q.enqueue({"new": 1})
        first = q.dequeue("w1")
        q.nack(first.job_id, "w1", "boom")
        assert q.dequeue("w2").job_id == first.job_id  # старая задача впереди новой

    def test_nack_exhausts_attempts_into_dead_letter(self):
        q, _ = make_queue(max_attempts=2)
        q.enqueue({"a": 1})
        for worker in ("w1", "w2"):
            job = q.dequeue(worker)
            last = q.nack(job.job_id, worker, "crash")
        assert last.status is JobStatus.DEAD
        assert last.reason == REASON_MAX_ATTEMPTS
        assert last.attempts == 2 and last.error == "crash"
        assert q.dequeue("w3") is None
        assert [j.job_id for j in q.dead_letters()] == [last.job_id]

    def test_nack_without_retry_goes_straight_to_dead_letter(self):
        q, _ = make_queue(max_attempts=5)
        q.enqueue({"a": 1})
        job = q.dequeue("w1")
        dead = q.nack(job.job_id, "w1", "bad input", retry=False)
        assert dead.status is JobStatus.DEAD
        assert dead.reason == REASON_NON_RETRYABLE
        assert dead.finished_at is not None

    def test_nack_after_deadline_expires_the_job(self):
        q, clock = make_queue(visibility_timeout_s=100.0)
        q.enqueue({"a": 1}, ttl_s=10)
        job = q.dequeue("w1")
        clock.advance(10.0)
        res = q.nack(job.job_id, "w1", "provider 503")
        assert res.status is JobStatus.EXPIRED
        assert res.reason == REASON_DEADLINE
        assert q.dequeue("w2") is None


@pytest.mark.unit
class TestSweep:
    def test_queued_job_expires_at_deadline(self):
        q, clock = make_queue()
        q.enqueue({"a": 1}, ttl_s=60)
        clock.advance(59.9)
        assert q.sweep().expired == ()
        clock.advance(0.1)
        res = q.sweep()
        assert res.expired == ("j1",)
        job = q.get("j1")
        assert job.status is JobStatus.EXPIRED and job.reason == REASON_DEADLINE
        assert job.finished_at == 60.0

    def test_lost_lease_redelivers_job(self):
        q, clock = make_queue(visibility_timeout_s=30.0)
        q.enqueue({"a": 1})
        q.dequeue("w1")
        clock.advance(29.9)
        assert q.sweep().redelivered == ()
        clock.advance(0.1)
        res = q.sweep()
        assert res.redelivered == ("j1",)
        job = q.get("j1")
        assert job.status is JobStatus.QUEUED
        assert job.worker_id is None and job.lease_expires_at is None
        assert job.attempts == 1
        again = q.dequeue("w2")
        assert again.attempts == 2 and again.worker_id == "w2"

    def test_lost_lease_after_last_attempt_goes_to_dead_letter(self):
        q, clock = make_queue(visibility_timeout_s=10.0, max_attempts=2)
        q.enqueue({"a": 1})
        q.dequeue("w1")
        clock.advance(10.0)
        q.dequeue("w2")
        clock.advance(10.0)
        res = q.sweep()
        assert res.dead == ("j1",)
        job = q.get("j1")
        assert job.status is JobStatus.DEAD
        assert job.reason == REASON_MAX_ATTEMPTS
        assert job.error == "lease expired"

    def test_single_attempt_job_dies_on_first_lost_lease(self):
        q, clock = make_queue(visibility_timeout_s=10.0, max_attempts=1)
        q.enqueue({"a": 1})
        job = q.dequeue("w1")
        clock.advance(10.0)
        dead = q.get(job.job_id)
        assert dead.status is JobStatus.DEAD and dead.error == "lease expired"

    def test_lost_lease_after_deadline_expires_instead_of_redelivery(self):
        q, clock = make_queue(visibility_timeout_s=30.0)
        q.enqueue({"a": 1}, ttl_s=40)
        q.dequeue("w1")
        clock.advance(45.0)  # lease истёк на 30-й секунде, срок задачи — на 40-й
        res = q.sweep()
        assert res.expired == ("j1",) and res.redelivered == ()
        assert q.get("j1").reason == REASON_DEADLINE

    def test_running_job_with_valid_lease_is_not_killed_by_deadline(self):
        q, clock = make_queue(visibility_timeout_s=100.0)
        q.enqueue({"a": 1}, ttl_s=10)
        job = q.dequeue("w1")
        clock.advance(20.0)  # срок прошёл, но воркер держит lease: очередь его не прерывает
        assert q.get(job.job_id).status is JobStatus.RUNNING
        assert q.ack(job.job_id, "w1").status is JobStatus.SUCCEEDED

    def test_sweep_is_idempotent_and_ordered(self):
        q, clock = make_queue(visibility_timeout_s=10.0)
        for i in range(3):
            q.enqueue({"n": i}, ttl_s=5)
        clock.advance(6.0)
        first = q.sweep()
        assert first.expired == ("j1", "j2", "j3")
        second = q.sweep()
        assert second == type(second)()

    def test_operations_sweep_implicitly(self):
        q, clock = make_queue(visibility_timeout_s=10.0)
        q.enqueue({"a": 1})
        q.dequeue("w1")
        clock.advance(10.0)
        # никто не вызывал sweep() явно: следующий dequeue сам возвращает задачу в очередь
        assert q.dequeue("w2").attempts == 2


@pytest.mark.unit
class TestMaintenance:
    def test_cancel_queued_job(self):
        q, clock = make_queue()
        q.enqueue({"a": 1})
        clock.advance(3.0)
        job = q.cancel("j1")
        assert job.status is JobStatus.CANCELLED and job.reason == REASON_CANCELLED
        assert job.finished_at == 3.0
        assert q.dequeue("w1") is None

    def test_cancel_with_custom_reason(self):
        q, _ = make_queue()
        q.enqueue({"a": 1})
        assert q.cancel("j1", reason="codel_drop").reason == "codel_drop"

    def test_cancel_returns_none_when_too_late(self):
        q, _ = make_queue()
        q.enqueue({"a": 1})
        q.dequeue("w1")
        assert q.cancel("j1") is None
        assert q.cancel("missing") is None
        assert q.get("j1").status is JobStatus.RUNNING

    def test_requeue_dead_letter(self):
        q, clock = make_queue(max_attempts=1)
        q.enqueue({"a": 1})
        job = q.dequeue("w1")
        q.nack(job.job_id, "w1", "crash")
        clock.advance(100.0)
        back = q.requeue_dead(job.job_id, ttl_s=50.0)
        assert back.status is JobStatus.QUEUED
        assert back.attempts == 0 and back.error is None and back.reason is None
        assert back.finished_at is None
        assert back.deadline_at == 150.0
        assert q.dead_letters() == []
        assert q.dequeue("w2").job_id == job.job_id

    def test_requeue_dead_ignores_other_states(self):
        q, _ = make_queue()
        q.enqueue({"a": 1})
        assert q.requeue_dead("j1") is None
        assert q.requeue_dead("missing") is None
        with pytest.raises(ValueError):
            q.requeue_dead("j1", ttl_s=-1)

    def test_stats(self):
        q, clock = make_queue(visibility_timeout_s=100.0, max_attempts=1)
        q.enqueue({"a": 1})                     # j1: будет выполнена
        q.enqueue({"b": 1})                     # j2: упадёт в dead letter
        q.enqueue({"c": 1}, ttl_s=5)            # j3: протухнет
        j1 = q.dequeue("w1")
        j2 = q.dequeue("w2")
        q.ack(j1.job_id, "w1")
        q.nack(j2.job_id, "w2", "crash")
        clock.advance(10.0)
        q.enqueue({"d": 1})                     # j4: ждёт
        clock.advance(4.0)
        stats = q.stats()
        assert stats.counts == {
            "queued": 1,
            "running": 0,
            "succeeded": 1,
            "expired": 1,
            "dead": 1,
            "cancelled": 0,
        }
        assert stats.oldest_wait_s == 4.0
        assert stats.by_reason == {REASON_DEADLINE: 1, REASON_MAX_ATTEMPTS: 1}

    def test_stats_of_empty_queue(self):
        q, _ = make_queue()
        stats = q.stats()
        assert stats.oldest_wait_s == 0.0
        assert set(stats.counts) == {s.value for s in JobStatus}
        assert all(v == 0 for v in stats.counts.values())
        assert stats.by_reason == {}


@pytest.mark.unit
class TestScenarios:
    def test_visibility_timeout_shorter_than_work_burns_all_attempts(self):
        # Работа 90 с, visibility timeout 60 с, heartbeat нет: задача никогда не подтверждается.
        q, clock = make_queue(visibility_timeout_s=60.0, max_attempts=3)
        q.enqueue({"report": 1})
        w1 = q.dequeue("w1")                      # t=0, закончит на 90-й секунде
        clock.advance(60.0)
        w2 = q.dequeue("w2")                      # t=60: задача возвращена, дубль
        assert w2.job_id == w1.job_id and w2.attempts == 2
        clock.advance(30.0)                       # t=90: w1 закончил работу
        with pytest.raises(LeaseLost):
            q.ack(w1.job_id, "w1")
        clock.advance(30.0)
        w3 = q.dequeue("w3")                      # t=120: третья попытка
        assert w3.attempts == 3
        clock.advance(30.0)                       # t=150: w2 закончил работу
        with pytest.raises(LeaseLost):
            q.ack(w2.job_id, "w2")
        clock.advance(30.0)                       # t=180: lease третьей попытки истёк
        job = q.get(w1.job_id)
        assert job.status is JobStatus.DEAD and job.reason == REASON_MAX_ATTEMPTS
        assert q.stats().counts["succeeded"] == 0

    def test_heartbeat_keeps_long_job_alive(self):
        async def scenario():
            loop = asyncio.get_running_loop()
            q, _ = make_queue(clock=loop.time, visibility_timeout_s=30.0)  # type: ignore[arg-type]
            q.enqueue({"report": 1})
            job = q.dequeue("w1")
            for _ in range(9):                    # 9 x 10 c = 90 с работы, heartbeat каждые 10 с
                await asyncio.sleep(10)
                q.extend_lease(job.job_id, "w1")
            q.ack(job.job_id, "w1", result="done")
            return q.get(job.job_id), loop.time()

        job, finished = run_virtual(scenario)
        assert job.status is JobStatus.SUCCEEDED
        assert job.attempts == 1
        assert finished == 90.0

    def test_crashed_worker_job_is_picked_up_by_another(self):
        async def scenario():
            loop = asyncio.get_running_loop()
            q, _ = make_queue(clock=loop.time, visibility_timeout_s=30.0)  # type: ignore[arg-type]
            q.enqueue({"report": 1})
            q.dequeue("crashing-worker")          # взял задачу и исчез

            async def healthy_worker():
                while True:
                    job = q.dequeue("healthy-worker")
                    if job is None:
                        await asyncio.sleep(1)
                        continue
                    await asyncio.sleep(5)
                    q.ack(job.job_id, "healthy-worker", result="ok")
                    return loop.time()

            finished = await asyncio.wait_for(healthy_worker(), timeout=100)
            return finished, q.get("j1")

        finished, job = run_virtual(scenario)
        assert finished == 35.0                   # 30 с lease + 5 с работы
        assert job.status is JobStatus.SUCCEEDED and job.attempts == 2

    def test_stale_backlog_after_outage_is_dropped_not_processed(self):
        q, clock = make_queue()
        for i in range(10):
            q.enqueue({"report": i}, ttl_s=3600)
        clock.advance(5 * 3600)                   # ночной сбой: 5 часов без воркеров
        fresh = q.enqueue({"report": "fresh"}, ttl_s=3600).job
        job = q.dequeue("w1")
        assert job.job_id == fresh.job_id
        stats = q.stats()
        assert stats.counts["expired"] == 10
        assert stats.by_reason == {REASON_DEADLINE: 10}


@pytest.mark.unit
class TestJobsApi:
    def make_client(self, **queue_kwargs):
        q, clock = make_queue(**queue_kwargs)
        return TestClient(create_app(q)), q, clock

    def test_submit_returns_202_with_location(self):
        client, q, _ = self.make_client()
        resp = client.post("/jobs", json={"payload": {"doc": "contract-17"}, "tenant": "acme", "est_tokens": 800, "ttl_s": 120})
        assert resp.status_code == 202
        body = resp.json()
        assert body["status"] == "queued" and body["tenant"] == "acme"
        assert body["deadline_at"] == 120.0
        assert resp.headers["location"] == f"/jobs/{body['job_id']}"
        assert q.stats().counts["queued"] == 1

    def test_idempotency_key_header_dedupes(self):
        client, q, _ = self.make_client()
        headers = {"Idempotency-Key": "report-42"}
        first = client.post("/jobs", json={"payload": {"doc": 1}, "tenant": "acme"}, headers=headers)
        second = client.post("/jobs", json={"payload": {"doc": 1}, "tenant": "acme"}, headers=headers)
        assert first.status_code == 202
        assert second.status_code == 200
        assert second.json()["job_id"] == first.json()["job_id"]
        assert second.headers["location"] == first.headers["location"]
        assert q.stats().counts["queued"] == 1

    def test_idempotency_key_with_other_payload_is_409(self):
        client, q, _ = self.make_client()
        headers = {"Idempotency-Key": "report-42"}
        client.post("/jobs", json={"payload": {"doc": 1}}, headers=headers)
        resp = client.post("/jobs", json={"payload": {"doc": 2}}, headers=headers)
        assert resp.status_code == 409
        assert q.stats().counts["queued"] == 1

    def test_empty_idempotency_key_means_no_key(self):
        client, q, _ = self.make_client()
        client.post("/jobs", json={"payload": {"doc": 1}}, headers={"Idempotency-Key": ""})
        client.post("/jobs", json={"payload": {"doc": 1}}, headers={"Idempotency-Key": ""})
        assert q.stats().counts["queued"] == 2

    def test_invalid_body_is_422(self):
        client, q, _ = self.make_client()
        assert client.post("/jobs", json={"payload": {"a": 1}, "ttl_s": -1}).status_code == 422
        assert client.post("/jobs", json={"tenant": "acme"}).status_code == 422
        assert client.post("/jobs", json={"payload": {"a": 1}, "tenant": ""}).status_code == 422
        assert q.stats().counts["queued"] == 0

    def test_poll_follows_job_lifecycle(self):
        client, q, clock = self.make_client()
        job_id = client.post("/jobs", json={"payload": {"doc": 1}}).json()["job_id"]
        assert client.get(f"/jobs/{job_id}").json()["status"] == "queued"
        job = q.dequeue("w1")
        running = client.get(f"/jobs/{job_id}").json()
        assert running["status"] == "running" and running["attempts"] == 1
        clock.advance(2.0)
        q.ack(job.job_id, "w1", result={"answer": "Возврат оформлен"})
        done = client.get(f"/jobs/{job_id}")
        assert done.status_code == 200
        assert done.json()["status"] == "succeeded"
        assert done.json()["result"] == {"answer": "Возврат оформлен"}

    def test_poll_shows_expired_job_with_reason(self):
        client, _, clock = self.make_client()
        job_id = client.post("/jobs", json={"payload": {"doc": 1}, "ttl_s": 30}).json()["job_id"]
        clock.advance(31.0)
        body = client.get(f"/jobs/{job_id}").json()
        assert body["status"] == "expired" and body["reason"] == REASON_DEADLINE

    def test_unknown_job_is_404(self):
        client, _, _ = self.make_client()
        assert client.get("/jobs/missing").status_code == 404


@pytest.mark.integration
class TestJobQueueIntegration:
    """Те же контракты на настоящем Redis — выполняется вручную, когда будет Redis-реализация."""

    def test_same_contract_on_redis(self):
        pytest.skip("Требуется запущенный Redis — не входит в задание")
