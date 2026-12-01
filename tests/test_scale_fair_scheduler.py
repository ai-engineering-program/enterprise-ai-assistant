import itertools
import math

import pytest

from app.reliability.vtime import ManualClock
from app.scaling.fair_scheduler import (
    DEFAULT_CLASS_PRIORITY,
    Arrival,
    FairScheduler,
    JobSample,
    Quota,
    SimReport,
    TokenBucket,
    jain_index,
    noisy_neighbor_arrivals,
    simulate,
    summarize,
)
from app.scaling.job_queue import FifoSelector, JobQueue, PendingJob


def pj(job_id, seq, tenant="a", tokens=100, job_class="interactive", enqueued_at=0.0):
    return PendingJob(
        job_id=job_id,
        seq=seq,
        tenant=tenant,
        job_class=job_class,
        est_tokens=tokens,
        enqueued_at=enqueued_at,
        deadline_at=None,
        attempts=0,
    )


def drain(selector, jobs, n, now=0.0):
    """Выдаёт до n задач подряд из списка ожидающих; возвращает выданные PendingJob в порядке выдачи."""
    pending = list(jobs)
    picked = []
    for _ in range(n):
        job_id = selector.select(list(pending), now)
        if job_id is None:
            break
        job = next(j for j in pending if j.job_id == job_id)
        pending.remove(job)
        picked.append(job)
    return picked


def tokens_by_tenant(picked):
    totals = {}
    for job in picked:
        totals[job.tenant] = totals.get(job.tenant, 0) + job.est_tokens
    return totals


@pytest.mark.unit
class TestQuotaAndBucket:
    def test_quota_validation(self):
        for rate, burst in [(0, 10), (-1, 10), (10, 0), (math.inf, 10), (10, math.nan), (True, 10)]:
            with pytest.raises(ValueError):
                Quota(rate, burst)

    def test_starts_full_and_consumes(self):
        bucket = TokenBucket(Quota(100.0, 500.0), now=0.0)
        assert bucket.available(0.0) == 500.0
        assert bucket.try_consume(300.0, 0.0) is True
        assert bucket.available(0.0) == pytest.approx(200.0)

    def test_refills_with_time_and_caps_at_burst(self):
        bucket = TokenBucket(Quota(100.0, 500.0), now=0.0)
        bucket.try_consume(500.0, 0.0)
        assert bucket.available(2.0) == pytest.approx(200.0)
        assert bucket.available(100.0) == pytest.approx(500.0)

    def test_insufficient_balance_rejects_without_changing_state(self):
        bucket = TokenBucket(Quota(100.0, 500.0), now=0.0)
        bucket.try_consume(400.0, 0.0)
        assert bucket.try_consume(200.0, 0.0) is False
        assert bucket.available(0.0) == pytest.approx(100.0)
        assert bucket.try_consume(100.0, 0.0) is True

    def test_time_going_backwards_does_not_refill_or_break(self):
        bucket = TokenBucket(Quota(100.0, 500.0), now=10.0)
        bucket.try_consume(500.0, 10.0)
        assert bucket.available(5.0) == pytest.approx(0.0)
        assert bucket.available(11.0) == pytest.approx(100.0)

    def test_negative_amount_rejected(self):
        with pytest.raises(ValueError):
            TokenBucket(Quota(1.0, 1.0)).try_consume(-1.0, 0.0)


@pytest.mark.unit
class TestConstruction:
    @pytest.mark.parametrize("weights", [{"a": 0}, {"a": -1}, {"a": math.inf}])
    def test_bad_weights_rejected(self, weights):
        with pytest.raises(ValueError):
            FairScheduler(weights=weights)

    def test_bad_defaults_rejected(self):
        with pytest.raises(ValueError):
            FairScheduler(default_weight=0)
        with pytest.raises(ValueError):
            FairScheduler(aging_s=0)

    def test_default_priority_constant(self):
        assert DEFAULT_CLASS_PRIORITY == {"interactive": 0, "batch": 1}


@pytest.mark.unit
class TestEffectivePriority:
    def test_strict_priorities_without_aging(self):
        s = FairScheduler()
        assert s.effective_priority(pj("x", 0, job_class="interactive"), 1000.0) == 0
        assert s.effective_priority(pj("x", 0, job_class="batch"), 1000.0) == 1

    def test_unknown_class_is_lowest(self):
        s = FairScheduler(class_priority={"vip": 0, "interactive": 1, "batch": 2})
        assert s.effective_priority(pj("x", 0, job_class="mystery"), 0.0) == 2

    def test_aging_promotes_one_level_per_period(self):
        s = FairScheduler(class_priority={"a": 0, "b": 1, "c": 2}, aging_s=10.0)
        job = pj("x", 0, job_class="c", enqueued_at=0.0)
        assert s.effective_priority(job, 9.9) == 2
        assert s.effective_priority(job, 10.0) == 1
        assert s.effective_priority(job, 25.0) == 0
        assert s.effective_priority(job, 500.0) == 0

    def test_aging_does_not_go_below_zero_for_top_class(self):
        s = FairScheduler(aging_s=1.0)
        assert s.effective_priority(pj("x", 0, job_class="interactive", enqueued_at=0.0), 50.0) == 0


@pytest.mark.unit
class TestSelectBasics:
    def test_empty_returns_none(self):
        assert FairScheduler().select([], 0.0) is None

    def test_single_job(self):
        assert FairScheduler().select([pj("x", 0)], 0.0) == "x"

    def test_does_not_mutate_input_and_returns_known_id(self):
        jobs = [pj("a1", 0, "a"), pj("b1", 1, "b")]
        before = list(jobs)
        assert FairScheduler().select(jobs, 0.0) in {"a1", "b1"}
        assert jobs == before

    def test_equal_service_ties_go_to_older_head_job(self):
        jobs = [pj("b1", 5, "b"), pj("a1", 2, "a"), pj("c1", 9, "c")]
        assert FairScheduler().select(jobs, 0.0) == "a1"

    def test_fifo_within_one_tenant(self):
        jobs = [pj("a3", 3, "a"), pj("a1", 1, "a"), pj("a2", 2, "a")]
        picked = drain(FairScheduler(), jobs, 3)
        assert [j.job_id for j in picked] == ["a1", "a2", "a3"]

    def test_same_cost_tenants_alternate(self):
        jobs = [pj(f"a{i}", i, "a") for i in range(4)] + [pj(f"b{i}", 10 + i, "b") for i in range(4)]
        picked = drain(FairScheduler(), jobs, 8)
        assert [j.tenant for j in picked] == ["a", "b"] * 4

    def test_served_tokens_counts_estimated_tokens(self):
        s = FairScheduler()
        drain(s, [pj("a1", 0, "a", tokens=700), pj("b1", 1, "b", tokens=50)], 2)
        assert s.served_tokens() == {"a": 700, "b": 50}

    def test_zero_token_jobs_still_advance_virtual_service(self):
        jobs = [pj(f"a{i}", i, "a", tokens=0) for i in range(3)] + [pj(f"b{i}", 10 + i, "b", tokens=0) for i in range(3)]
        picked = drain(FairScheduler(), jobs, 6)
        assert [j.tenant for j in picked] == ["a", "b"] * 3


@pytest.mark.unit
class TestTokenFairness:
    def test_fairness_is_in_tokens_not_requests(self):
        big = [pj(f"big{i}", i, "big", tokens=10_000) for i in range(40)]
        small = [pj(f"s{i}", 100 + i, "small", tokens=500) for i in range(800)]
        picked = drain(FairScheduler(), big + small, 200)
        totals = tokens_by_tenant(picked)
        assert totals["big"] == pytest.approx(totals["small"], rel=0.15)
        counts = {t: sum(1 for j in picked if j.tenant == t) for t in totals}
        assert counts["small"] > 15 * counts["big"]

    def test_weights_split_tokens_proportionally(self):
        jobs = [pj(f"a{i}", i, "a", tokens=100) for i in range(300)] + [
            pj(f"b{i}", 1000 + i, "b", tokens=100) for i in range(300)
        ]
        picked = drain(FairScheduler(weights={"a": 2.0, "b": 1.0}), jobs, 300)
        totals = tokens_by_tenant(picked)
        assert totals["a"] / totals["b"] == pytest.approx(2.0, rel=0.05)

    def test_default_weight_applies_to_unlisted_tenants(self):
        jobs = [pj(f"a{i}", i, "a") for i in range(100)] + [pj(f"b{i}", 1000 + i, "b") for i in range(100)]
        picked = drain(FairScheduler(weights={"a": 1.0}, default_weight=3.0), jobs, 100)
        totals = tokens_by_tenant(picked)
        assert totals["b"] / totals["a"] == pytest.approx(3.0, rel=0.1)

    def test_new_tenant_gets_no_credit_for_idle_time(self):
        s = FairScheduler()
        a_jobs = [pj(f"a{i}", i, "a") for i in range(200)]
        pending = list(a_jobs)
        for _ in range(50):
            job_id = s.select(list(pending), 0.0)
            pending = [j for j in pending if j.job_id != job_id]
        b_jobs = [pj(f"b{i}", 1000 + i, "b") for i in range(100)]
        picked = drain(s, pending + b_jobs, 20)
        counts = {t: sum(1 for j in picked if j.tenant == t) for t in ("a", "b")}
        assert abs(counts["a"] - counts["b"]) <= 2, counts

    def test_lone_backlogged_tenant_is_work_conserving(self):
        picked = drain(FairScheduler(), [pj(f"a{i}", i, "a") for i in range(10)], 10)
        assert len(picked) == 10

    def test_deterministic(self):
        jobs = [pj(f"{t}{i}", n, t, tokens=100 * (1 + (n % 3))) for n, (t, i) in enumerate(itertools.product("abc", range(10)))]
        first = [j.job_id for j in drain(FairScheduler(), jobs, 30)]
        second = [j.job_id for j in drain(FairScheduler(), jobs, 30)]
        assert first == second


@pytest.mark.unit
class TestPriorityClasses:
    def test_interactive_beats_batch_even_when_batch_tenant_is_owed(self):
        s = FairScheduler()
        warmup = [pj(f"i{k}", k, "chat", tokens=10_000) for k in range(5)]
        drain(s, warmup, 5)
        jobs = [pj("batch1", 10, "etl", tokens=100, job_class="batch"), pj("chat1", 11, "chat", tokens=100)]
        assert s.select(jobs, 0.0) == "chat1"

    def test_batch_runs_when_no_interactive_pending(self):
        s = FairScheduler()
        assert s.select([pj("b1", 0, "etl", job_class="batch")], 0.0) == "b1"

    def test_strict_priority_starves_batch(self):
        s = FairScheduler()
        batch = pj("batch1", 0, "etl", job_class="batch", enqueued_at=0.0)
        seq = itertools.count(1)
        for _ in range(30):
            fresh = [pj(f"i{next(seq)}", next(seq), "chat", enqueued_at=1000.0)]
            assert s.select([batch] + fresh, 1000.0) != "batch1"

    def test_aging_protects_batch_from_starvation(self):
        s = FairScheduler(aging_s=30.0)
        batch = pj("batch1", 0, "etl", job_class="batch", enqueued_at=0.0)
        assert s.select([batch, pj("i1", 1, "chat", enqueued_at=29.0)], 29.0) == "i1"
        fresh = pj("i2", 2, "chat", enqueued_at=31.0)
        assert s.select([batch, fresh], 31.0) == "batch1"

    def test_tenant_serves_its_own_interactive_before_batch(self):
        jobs = [pj("b1", 0, "x", job_class="batch"), pj("i1", 5, "x", job_class="interactive")]
        picked = drain(FairScheduler(), jobs, 2)
        assert [j.job_id for j in picked] == ["i1", "b1"]


@pytest.mark.unit
class TestQuotas:
    def test_quota_blocks_tenant_until_refill(self):
        s = FairScheduler(quotas={"a": Quota(100.0, 500.0)})
        j1, j2 = pj("a1", 0, "a", tokens=300), pj("a2", 1, "a", tokens=300)
        assert s.select([j1, j2], 0.0) == "a1"
        assert s.select([j2], 0.0) is None
        assert s.select([j2], 0.5) is None
        assert s.select([j2], 1.0) == "a2"

    def test_other_tenants_are_served_while_one_is_throttled(self):
        s = FairScheduler(quotas={"a": Quota(10.0, 100.0)})
        jobs = [pj("a1", 0, "a", tokens=100), pj("a2", 1, "a", tokens=100), pj("b1", 2, "b", tokens=100), pj("b2", 3, "b", tokens=100)]
        picked = drain(s, jobs, 4)
        assert [j.job_id for j in picked] == ["a1", "b1", "b2"]

    def test_default_quota_applies_to_every_tenant(self):
        s = FairScheduler(default_quota=Quota(1.0, 100.0))
        assert s.select([pj("a1", 0, "a", tokens=100)], 0.0) == "a1"
        assert s.select([pj("b1", 1, "b", tokens=100)], 0.0) == "b1"
        assert s.select([pj("a2", 2, "a", tokens=100)], 0.0) is None

    def test_explicit_quota_overrides_default(self):
        s = FairScheduler(quotas={"vip": Quota(1000.0, 1000.0)}, default_quota=Quota(1.0, 10.0))
        assert s.select([pj("v1", 0, "vip", tokens=1000)], 0.0) == "v1"

    def test_job_larger_than_burst_needs_a_full_bucket(self):
        s = FairScheduler(quotas={"a": Quota(100.0, 500.0)})
        big, again = pj("big", 0, "a", tokens=5000), pj("again", 1, "a", tokens=5000)
        assert s.select([big, again], 0.0) == "big"
        assert s.select([again], 4.0) is None
        assert s.select([again], 5.0) == "again"

    def test_head_of_line_job_is_not_skipped_inside_a_tenant(self):
        s = FairScheduler(quotas={"a": Quota(10.0, 400.0)})
        s.select([pj("warm", 0, "a", tokens=300)], 0.0)
        big, small = pj("big", 1, "a", tokens=400), pj("small", 2, "a", tokens=50)
        assert s.select([big, small], 0.0) is None

    def test_throttled_selection_does_not_charge_anyone(self):
        s = FairScheduler(quotas={"a": Quota(100.0, 100.0)})
        s.select([pj("a1", 0, "a", tokens=100)], 0.0)
        for _ in range(3):
            assert s.select([pj("a2", 1, "a", tokens=100)], 0.0) is None
        assert s.served_tokens() == {"a": 100}
        assert s.select([pj("a2", 1, "a", tokens=100)], 1.0) == "a2"


@pytest.mark.unit
class TestWithJobQueue:
    def test_selector_plugs_into_queue_and_isolates_tenants(self):
        clock = ManualClock()
        ids = itertools.count(1)
        queue = JobQueue(clock=clock, id_factory=lambda: f"j{next(ids)}", selector=FairScheduler())
        for _ in range(4):
            queue.enqueue({}, tenant="whale", est_tokens=20_000)
        queue.enqueue({}, tenant="small", est_tokens=300)
        first = queue.dequeue("w1")
        second = queue.dequeue("w2")
        assert {first.tenant, second.tenant} == {"whale", "small"}

    def test_fifo_baseline_would_serve_whale_first(self):
        clock = ManualClock()
        queue = JobQueue(clock=clock, selector=FifoSelector())
        for _ in range(3):
            queue.enqueue({}, tenant="whale", est_tokens=20_000)
        queue.enqueue({}, tenant="small", est_tokens=300)
        assert [queue.dequeue("w").tenant for _ in range(4)] == ["whale", "whale", "whale", "small"]

    def test_queue_expiry_removes_jobs_before_selector_sees_them(self):
        clock = ManualClock()
        scheduler = FairScheduler()
        queue = JobQueue(clock=clock, selector=scheduler)
        queue.enqueue({}, tenant="a", est_tokens=10, ttl_s=5.0)
        queue.enqueue({}, tenant="b", est_tokens=10)
        clock.advance(6.0)
        assert queue.dequeue("w").tenant == "b"
        assert scheduler.served_tokens() == {"b": 10}


@pytest.mark.unit
class TestJainIndex:
    def test_equal_values_give_one(self):
        assert jain_index([3.0, 3.0, 3.0]) == pytest.approx(1.0)

    def test_one_tenant_takes_everything(self):
        assert jain_index([1.0, 0.0, 0.0, 0.0]) == pytest.approx(0.25)

    def test_known_value(self):
        assert jain_index([1.0, 2.0, 3.0]) == pytest.approx(36 / 42)

    def test_edge_cases(self):
        assert jain_index([]) == 1.0
        assert jain_index([0.0, 0.0]) == 1.0
        assert jain_index([5.0]) == 1.0
        with pytest.raises(ValueError):
            jain_index([1.0, -1.0])


def sample(tenant, tokens, enq, start, fin, cls="interactive"):
    return JobSample(tenant, cls, tokens, enq, start, fin)


@pytest.mark.unit
class TestSummarize:
    def test_per_tenant_stats(self):
        arrivals = [Arrival(0.0, "a", "interactive", 100), Arrival(1.0, "a", "interactive", 100), Arrival(2.0, "b", "interactive", 50)]
        samples = [sample("a", 100, 0.0, 0.0, 1.0), sample("a", 100, 1.0, 5.0, 6.0)]
        report = summarize(samples, arrivals, makespan_s=6.0, checkpoint_s=3.0)
        a, b = report.by_tenant["a"], report.by_tenant["b"]
        assert (a.submitted, a.completed, a.tokens_served) == (2, 2, 200)
        assert a.mean_wait_s == pytest.approx(2.0)
        assert a.max_wait_s == pytest.approx(4.0)
        assert a.p95_wait_s == pytest.approx(0.0 + 4.0 * 0.95)
        assert a.satisfaction == pytest.approx(0.5)          # к t=3 спрос 200, закончена одна задача на 100
        assert (b.submitted, b.completed, b.mean_wait_s, b.max_wait_s, b.satisfaction) == (1, 0, 0.0, 0.0, 0.0)
        assert report.completed == 2
        assert report.unfinished == 1
        assert report.makespan_s == 6.0
        assert report.jain_index == pytest.approx(jain_index([0.5, 0.0]))

    def test_tenant_without_demand_before_checkpoint_is_not_in_jain(self):
        arrivals = [Arrival(0.0, "a", "interactive", 10), Arrival(100.0, "late", "interactive", 10)]
        samples = [sample("a", 10, 0.0, 0.0, 1.0)]
        report = summarize(samples, arrivals, makespan_s=1.0, checkpoint_s=10.0)
        assert report.by_tenant["late"].satisfaction == 1.0
        assert report.jain_index == pytest.approx(1.0)
        assert list(report.by_tenant) == ["a", "late"]

    def test_empty_inputs(self):
        report = summarize([], [], makespan_s=0.0, checkpoint_s=1.0)
        assert report.by_tenant == {} and report.jain_index == 1.0 and report.unfinished == 0


@pytest.mark.unit
class TestSimulate:
    def test_fifo_single_worker_sequence(self):
        arrivals = [Arrival(0.0, "a", "interactive", 100), Arrival(0.0, "b", "interactive", 100)]
        report = simulate(arrivals, FifoSelector(), workers=1, worker_tokens_per_s=100.0)
        assert report.completed == 2 and report.unfinished == 0
        assert report.by_tenant["a"].max_wait_s == pytest.approx(0.0)
        assert report.by_tenant["b"].max_wait_s == pytest.approx(1.0)
        assert report.makespan_s == pytest.approx(2.0)

    def test_idle_gap_between_arrivals(self):
        arrivals = [Arrival(0.0, "a", "interactive", 100), Arrival(10.0, "a", "interactive", 100)]
        report = simulate(arrivals, FifoSelector(), workers=1, worker_tokens_per_s=100.0)
        assert report.by_tenant["a"].max_wait_s == pytest.approx(0.0)
        assert report.makespan_s == pytest.approx(11.0)

    def test_parallel_workers_take_jobs_at_the_same_time(self):
        arrivals = [Arrival(0.0, "a", "interactive", 100) for _ in range(4)]
        report = simulate(arrivals, FifoSelector(), workers=4, worker_tokens_per_s=100.0)
        assert report.by_tenant["a"].max_wait_s == 0.0
        assert report.makespan_s == pytest.approx(1.0)

    def test_throttled_selector_is_polled(self):
        arrivals = [Arrival(0.0, "a", "interactive", 100), Arrival(0.0, "a", "interactive", 100)]
        scheduler = FairScheduler(quotas={"a": Quota(100.0, 100.0)})
        report = simulate(arrivals, scheduler, workers=1, worker_tokens_per_s=1000.0, poll_s=1.0)
        assert report.completed == 2
        assert report.by_tenant["a"].max_wait_s == pytest.approx(1.1)

    def test_horizon_leaves_unfinished_jobs(self):
        arrivals = [Arrival(0.0, "a", "interactive", 100) for _ in range(10)]
        report = simulate(arrivals, FifoSelector(), workers=1, worker_tokens_per_s=100.0, horizon_s=3.5)
        assert 3 <= report.completed <= 4
        assert report.unfinished == 10 - report.completed

    def test_input_validation(self):
        with pytest.raises(ValueError):
            simulate([], FifoSelector(), workers=0)
        with pytest.raises(ValueError):
            simulate([], FifoSelector(), worker_tokens_per_s=0)
        with pytest.raises(ValueError):
            simulate([], FifoSelector(), poll_s=-1)

    def test_empty_arrivals(self):
        report = simulate([], FifoSelector())
        assert isinstance(report, SimReport) and report.completed == 0 and report.makespan_s == 0.0


@pytest.mark.unit
class TestNoisyNeighbor:
    def test_arrivals_are_deterministic_and_sorted(self):
        first = noisy_neighbor_arrivals(seed=3)
        assert first == noisy_neighbor_arrivals(seed=3)
        assert first != noisy_neighbor_arrivals(seed=4)
        assert [a.at for a in first] == sorted(a.at for a in first)
        noisy = [a for a in first if a.tenant == "acme-batch"]
        assert len(noisy) == 60 and all(a.at == 0.0 and a.est_tokens == 10_000 for a in noisy)
        assert {a.tenant for a in first} == {"acme-batch"} | {f"client-{i}" for i in range(1, 6)}

    def test_fair_scheduler_isolates_victims_from_noisy_neighbor(self):
        arrivals = noisy_neighbor_arrivals(seed=0)
        fifo = simulate(arrivals, FifoSelector())
        fair = simulate(arrivals, FairScheduler())
        victims = [t for t in fifo.by_tenant if t != "acme-batch"]
        for tenant in victims:
            assert fifo.by_tenant[tenant].p95_wait_s > 30.0
            assert fair.by_tenant[tenant].p95_wait_s < 10.0
        assert fifo.jain_index < 0.5
        assert fair.jain_index > 0.9

    def test_fair_scheduler_does_not_waste_capacity(self):
        arrivals = noisy_neighbor_arrivals(seed=0)
        fifo = simulate(arrivals, FifoSelector())
        fair = simulate(arrivals, FairScheduler())
        assert fair.completed == fifo.completed == len(arrivals)
        assert fair.makespan_s == pytest.approx(fifo.makespan_s, abs=1.0)

    def test_noisy_tenant_pays_for_its_own_backlog(self):
        arrivals = noisy_neighbor_arrivals(seed=0)
        fifo = simulate(arrivals, FifoSelector())
        fair = simulate(arrivals, FairScheduler())
        assert fair.by_tenant["acme-batch"].mean_wait_s > fifo.by_tenant["acme-batch"].mean_wait_s

    def test_quota_caps_noisy_tenant_rate(self):
        arrivals = noisy_neighbor_arrivals(seed=0)
        capped = simulate(
            arrivals,
            FairScheduler(quotas={"acme-batch": Quota(tokens_per_s=2000.0, burst_tokens=10_000.0)}),
            checkpoint_s=60.0,
        )
        assert capped.completed == len(arrivals)
        assert capped.makespan_s > 280.0           # 600 000 токенов при 2 000 токенов/с
        assert capped.by_tenant["client-1"].p95_wait_s < 10.0

    def test_priority_classes_protect_interactive_from_a_batch_flood(self):
        arrivals = [Arrival(0.0, "etl", "batch", 10_000) for _ in range(40)]
        arrivals += [Arrival(float(t), "chat", "interactive", 500) for t in range(1, 40)]
        report = simulate(arrivals, FairScheduler(), workers=2, worker_tokens_per_s=2000.0)
        assert report.by_tenant["chat"].max_wait_s < 6.0     # ждёт максимум остаток текущей batch-задачи
