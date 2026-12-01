import hashlib
import math
import random
from collections import Counter

import pytest

from app.scaling.load_balancer import (
    DEFAULT_LOAD_FACTOR,
    DEFAULT_VNODES,
    METRIC_REQUESTS,
    METRIC_TOKENS,
    HashRing,
    LbRequest,
    LeastOutstanding,
    NoReadyReplica,
    PowerOfTwoChoices,
    PrefixAffinity,
    PrefixCacheModel,
    ReplicaConfig,
    ReplicaView,
    RequestRecord,
    RoundRobin,
    WorkloadConfig,
    compare_balancers,
    least_loaded,
    load_imbalance,
    make_workload,
    percentile,
    request_cost,
    simulate_fleet,
    stable_hash,
    summarize_run,
)
from app.scaling.signals import ReplicaSnapshot


def req(key=None, prompt=1000, output=100, prefix=0, rid="q", at=0.0):
    return LbRequest(rid, at, prompt, output, prefix_key=key, prefix_tokens=prefix)


def views(*loads, tokens=None, ready=None):
    result = []
    for i, load in enumerate(loads):
        result.append(
            ReplicaView(
                f"vllm-{i}",
                outstanding=load,
                outstanding_tokens=tokens[i] if tokens else load * 1000,
                ready=True if ready is None else ready[i],
            )
        )
    return result


# ---------------------------------------------------------------- готовые типы


@pytest.mark.unit
class TestTypes:
    def test_request_validation(self):
        with pytest.raises(ValueError):
            LbRequest("q", 0.0, 100, 10, prefix_key="k", prefix_tokens=101)
        assert req(prompt=300, output=50).est_tokens == 350

    def test_view_load_and_cost(self):
        v = ReplicaView("a", outstanding=3, outstanding_tokens=9000)
        assert v.load(METRIC_REQUESTS) == 3
        assert v.load(METRIC_TOKENS) == 9000
        assert request_cost(req(prompt=900, output=100), METRIC_TOKENS) == 1000
        assert request_cost(req(), METRIC_REQUESTS) == 1
        with pytest.raises(ValueError):
            v.load("rps")

    def test_view_from_snapshot(self):
        snap = ReplicaSnapshot("vllm-7", 10.0, running=5, waiting=2, kv_cache_usage=0.4)
        view = ReplicaView.from_snapshot(snap, outstanding_tokens=1234)
        assert (view.replica_id, view.outstanding, view.outstanding_tokens) == ("vllm-7", 7, 1234)
        assert view.snapshot is snap

    def test_stable_hash_is_stable(self):
        assert stable_hash("conv-1") == stable_hash("conv-1")
        assert stable_hash("conv-1") != stable_hash("conv-2")
        assert stable_hash("conv-1") == int.from_bytes(hashlib.sha256(b"conv-1").digest()[:8], "big")


# ---------------------------------------------------------------- упражнение 1: стратегии


@pytest.mark.unit
class TestLeastLoaded:
    def test_picks_minimum(self):
        assert least_loaded(views(5, 2, 7)) == "vllm-1"

    def test_ties_go_to_smallest_id(self):
        assert least_loaded(views(3, 1, 1)) == "vllm-1"

    def test_input_order_does_not_matter(self):
        assert least_loaded(list(reversed(views(0, 0, 0)))) == "vllm-0"

    def test_tokens_metric_sees_heavy_requests(self):
        # у vllm-0 всего 2 запроса, но тяжёлых; у vllm-1 их 5, но коротких
        vs = views(2, 5, tokens=[44_000, 3_500])
        assert least_loaded(vs, METRIC_REQUESTS) == "vllm-0"
        assert least_loaded(vs, METRIC_TOKENS) == "vllm-1"

    def test_skips_not_ready(self):
        assert least_loaded(views(0, 5, 6, ready=[False, True, True])) == "vllm-1"

    def test_no_ready_raises(self):
        with pytest.raises(NoReadyReplica):
            least_loaded(views(0, 1, ready=[False, False]))


@pytest.mark.unit
class TestRoundRobin:
    def test_cycles_by_sorted_ids(self):
        rr = RoundRobin()
        vs = list(reversed(views(0, 0, 0)))
        assert [rr.pick(req(), vs) for _ in range(6)] == ["vllm-0", "vllm-1", "vllm-2"] * 2

    def test_ignores_load(self):
        rr = RoundRobin()
        vs = views(100, 0, 0)
        assert rr.pick(req(), vs) == "vllm-0"

    def test_skips_not_ready(self):
        rr = RoundRobin()
        vs = views(0, 0, 0, ready=[True, False, True])
        picks = {rr.pick(req(), vs) for _ in range(10)}
        assert picks == {"vllm-0", "vllm-2"}

    def test_even_share(self):
        rr = RoundRobin()
        counts = Counter(rr.pick(req(), views(0, 0, 0, 0)) for _ in range(400))
        assert set(counts.values()) == {100}

    def test_no_ready_raises(self):
        with pytest.raises(NoReadyReplica):
            RoundRobin().pick(req(), views(0, ready=[False]))


@pytest.mark.unit
class TestLeastOutstanding:
    def test_requests_metric(self):
        assert LeastOutstanding().pick(req(), views(4, 1, 3)) == "vllm-1"

    def test_tokens_metric(self):
        lb = LeastOutstanding(METRIC_TOKENS)
        assert lb.pick(req(), views(2, 5, tokens=[44_000, 3_500])) == "vllm-1"

    def test_bad_metric(self):
        with pytest.raises(ValueError):
            LeastOutstanding("rps")


@pytest.mark.unit
class TestPowerOfTwo:
    def test_single_replica(self):
        assert PowerOfTwoChoices().pick(req(), views(9)) == "vllm-0"

    def test_two_replicas_equal_least_loaded(self):
        lb = PowerOfTwoChoices(random.Random(3))
        assert all(lb.pick(req(), views(7, 2)) == "vllm-1" for _ in range(50))

    def test_never_picks_the_worst(self):
        lb = PowerOfTwoChoices(random.Random(5))
        vs = views(1, 2, 3, 40)
        assert all(lb.pick(req(), vs) != "vllm-3" for _ in range(300))

    def test_samples_two_not_all(self):
        # один свободный из четырёх: он попадает в пару с вероятностью 1 - C(3,2)/C(4,2) = 0.5
        lb = PowerOfTwoChoices(random.Random(11))
        vs = views(0, 10, 10, 10)
        hits = sum(lb.pick(req(), vs) == "vllm-0" for _ in range(2000))
        assert 0.42 < hits / 2000 < 0.58

    def test_deterministic_with_seed(self):
        vs = views(3, 3, 3, 3, 3)
        lb1, lb2 = PowerOfTwoChoices(random.Random(9)), PowerOfTwoChoices(random.Random(9))
        assert [lb1.pick(req(), vs) for _ in range(20)] == [lb2.pick(req(), vs) for _ in range(20)]

    def test_token_metric_and_ready(self):
        lb = PowerOfTwoChoices(random.Random(1), METRIC_TOKENS)
        vs = views(1, 1, tokens=[50_000, 100])
        assert lb.pick(req(), vs) == "vllm-1"
        with pytest.raises(NoReadyReplica):
            lb.pick(req(), views(0, ready=[False]))


@pytest.mark.unit
class TestHashRing:
    NODES = ["vllm-0", "vllm-1", "vllm-2"]

    def test_deterministic_across_instances(self):
        a, b = HashRing(self.NODES), HashRing(list(reversed(self.NODES)))
        assert all(a.primary(f"conv-{i}") == b.primary(f"conv-{i}") for i in range(200))

    def test_walk_visits_every_node_once(self):
        ring = HashRing(self.NODES)
        for i in range(50):
            order = list(ring.walk(f"conv-{i}"))
            assert sorted(order) == self.NODES
            assert order[0] == ring.primary(f"conv-{i}")

    def test_single_node(self):
        ring = HashRing(["only"])
        assert list(ring.walk("k")) == ["only"]

    def test_shares_are_roughly_even(self):
        ring = HashRing(self.NODES)
        counts = Counter(ring.primary(f"conv-{i}") for i in range(6000))
        assert all(0.22 < c / 6000 < 0.45 for c in counts.values()), counts

    def test_removing_node_moves_only_its_keys(self):
        full, smaller = HashRing(self.NODES), HashRing(self.NODES[:2])
        moved = 0
        for i in range(2000):
            key = f"conv-{i}"
            before, after = full.primary(key), smaller.primary(key)
            if before != "vllm-2":
                assert after == before
            else:
                moved += 1
        assert moved > 0

    def test_adding_node_moves_keys_only_to_new_node(self):
        small, full = HashRing(self.NODES[:2]), HashRing(self.NODES)
        moved = 0
        for i in range(2000):
            key = f"conv-{i}"
            if small.primary(key) != full.primary(key):
                moved += 1
                assert full.primary(key) == "vllm-2"
        assert 0.15 < moved / 2000 < 0.5

    def test_validation(self):
        with pytest.raises(ValueError):
            HashRing([])
        with pytest.raises(ValueError):
            HashRing(["a"], vnodes=0)
        assert HashRing(["a", "b"], vnodes=7).vnodes == 7
        assert DEFAULT_VNODES == 64


@pytest.mark.unit
class TestPrefixAffinity:
    def test_same_key_same_replica_when_idle(self):
        lb = PrefixAffinity()
        vs = views(0, 0, 0)
        for i in range(40):
            key = f"conv-{i}"
            first = lb.pick(req(key), vs)
            assert all(lb.pick(req(key), vs) == first for _ in range(3))

    def test_matches_ring_primary(self):
        lb = PrefixAffinity()
        ring = HashRing(["vllm-0", "vllm-1", "vllm-2"], vnodes=DEFAULT_VNODES)
        assert all(lb.pick(req(f"c{i}"), views(0, 0, 0)) == ring.primary(f"c{i}") for i in range(60))

    def test_keys_spread_over_replicas(self):
        lb = PrefixAffinity()
        picks = Counter(lb.pick(req(f"c{i}"), views(0, 0, 0)) for i in range(300))
        assert len(picks) == 3

    def test_no_key_goes_to_least_loaded(self):
        lb = PrefixAffinity()
        assert lb.pick(req(None), views(5, 0, 3)) == "vllm-1"

    def test_overloaded_primary_overflows_to_next_on_ring(self):
        lb = PrefixAffinity()
        ring = HashRing(["vllm-0", "vllm-1", "vllm-2"])
        key = "conv-42"
        order = list(ring.walk(key))
        loads = {rid: 0 for rid in order}
        loads[order[0]] = 10  # ограничение: ceil(1.25 * 11 / 3) = 5
        vs = [ReplicaView(rid, outstanding=n, outstanding_tokens=n * 1000) for rid, n in loads.items()]
        assert lb.pick(req(key), vs) == order[1]
        assert lb.overflows == 1

    def test_walks_past_two_overloaded(self):
        lb = PrefixAffinity()
        ring = HashRing(["vllm-0", "vllm-1", "vllm-2"])
        order = list(ring.walk("conv-7"))
        loads = {order[0]: 12, order[1]: 12, order[2]: 0}
        vs = [ReplicaView(rid, outstanding=n) for rid, n in loads.items()]
        assert lb.pick(req("conv-7"), vs) == order[2]

    def test_bound_keeps_hot_key_from_melting_one_replica(self):
        # 90% трафика — один «горячий» ключ
        rng = random.Random(4)
        bounded, naive = PrefixAffinity(), PrefixAffinity(load_factor=1000.0)
        for lb in (bounded, naive):
            loads = {f"vllm-{i}": 0 for i in range(3)}
            for _ in range(300):
                key = "hot" if rng.random() < 0.9 else f"conv-{rng.randrange(20)}"
                vs = [ReplicaView(rid, outstanding=n) for rid, n in loads.items()]
                loads[lb.pick(req(key), vs)] += 1
            if lb is bounded:
                assert max(loads.values()) <= math.ceil(DEFAULT_LOAD_FACTOR * 300 / 3)
                assert min(loads.values()) > 40
                assert bounded.overflows > 0
            else:
                assert max(loads.values()) > 230
                assert naive.overflows == 0

    def test_token_metric_falls_back_to_least_loaded(self):
        lb = PrefixAffinity(metric=METRIC_TOKENS)
        vs = views(3, 3, 3, tokens=[30_000, 28_000, 30_000])
        heavy = req("conv-1", prompt=20_000, output=300)
        assert lb.pick(heavy, vs) == "vllm-1"

    def test_not_ready_replica_is_never_chosen(self):
        lb = PrefixAffinity()
        vs = views(0, 0, 0, ready=[True, False, True])
        assert all(lb.pick(req(f"c{i}"), vs) != "vllm-1" for i in range(80))
        with pytest.raises(NoReadyReplica):
            lb.pick(req("c"), views(0, ready=[False]))

    def test_validation(self):
        with pytest.raises(ValueError):
            PrefixAffinity(load_factor=0.9)
        with pytest.raises(ValueError):
            PrefixAffinity(metric="rps")


# ---------------------------------------------------------------- упражнение 2: кэш и отчёт


@pytest.mark.unit
class TestPrefixCacheModel:
    def test_miss_then_hit(self):
        cache = PrefixCacheModel(1000)
        assert cache.lookup("a", 500) == 0
        cache.store("a", 400)
        assert cache.lookup("a", 300) == 300  # не больше запрошенного префикса
        assert cache.lookup("a", 900) == 400  # не больше сохранённого
        assert "a" in cache

    def test_none_key_is_ignored(self):
        cache = PrefixCacheModel(1000)
        cache.store(None, 500)
        assert cache.lookup(None, 500) == 0
        assert cache.used_tokens == 0

    def test_store_never_shrinks_entry(self):
        cache = PrefixCacheModel(1000)
        cache.store("a", 600)
        cache.store("a", 200)
        assert cache.lookup("a", 1000) == 600
        assert cache.used_tokens == 600

    def test_lru_eviction_respects_recent_use(self):
        cache = PrefixCacheModel(100)
        cache.store("a", 60)
        cache.store("b", 40)
        assert cache.lookup("a", 60) == 60  # a стал «свежим», b — самым старым
        cache.store("c", 30)
        assert cache.lookup("b", 40) == 0
        assert cache.lookup("a", 60) == 60
        assert cache.lookup("c", 30) == 30
        assert cache.used_tokens <= 100

    def test_oversized_entry_is_capped(self):
        cache = PrefixCacheModel(100)
        cache.store("big", 500)
        assert cache.lookup("big", 500) == 100
        assert cache.used_tokens == 100

    def test_growing_entry_evicts_others(self):
        cache = PrefixCacheModel(100)
        cache.store("a", 50)
        cache.store("b", 50)
        cache.store("a", 80)
        assert cache.used_tokens <= 100
        assert cache.lookup("a", 80) == 80
        assert cache.lookup("b", 50) == 0

    def test_validation(self):
        with pytest.raises(ValueError):
            PrefixCacheModel(0)


def rec(rid, replica, ttft, service, prompt=1000, cached=0):
    return RequestRecord(rid, replica, 0.0, 0.0, ttft, service, prompt, cached, service)


@pytest.mark.unit
class TestMetrics:
    def test_imbalance(self):
        assert load_imbalance([10, 10, 40]) == pytest.approx(2.0)
        assert load_imbalance([5, 5, 5]) == pytest.approx(1.0)
        assert load_imbalance([]) == 1.0
        assert load_imbalance([0, 0]) == 1.0

    def test_summarize_basic(self):
        records = [
            rec("1", "a", 1.0, 10.0, prompt=1000, cached=500),
            rec("2", "a", 2.0, 10.0, prompt=1000, cached=0),
            rec("3", "b", 3.0, 40.0, prompt=2000, cached=1500),
        ]
        rep = summarize_run("test", records, ["a", "b", "c"])
        assert rep.name == "test"
        assert rep.requests == 3
        assert rep.requests_per_replica == {"a": 2, "b": 1, "c": 0}
        assert rep.busy_s_per_replica == {"a": 20.0, "b": 40.0, "c": 0.0}
        assert rep.imbalance == pytest.approx(40.0 / 20.0)
        assert rep.hit_ratio == pytest.approx(2000 / 4000)
        assert rep.ttft_p50_s == pytest.approx(2.0)
        assert rep.ttft_p95_s == pytest.approx(percentile([1.0, 2.0, 3.0], 95))

    def test_p95_uses_interpolation(self):
        records = [rec(str(i), "a", float(i), 1.0) for i in range(1, 101)]
        rep = summarize_run("x", records, ["a"])
        assert rep.ttft_p95_s == pytest.approx(95.05)
        assert rep.ttft_p50_s == pytest.approx(50.5)

    def test_empty(self):
        rep = summarize_run("empty", [], ["a", "b"])
        assert rep.requests == 0
        assert rep.ttft_p95_s == 0.0
        assert rep.hit_ratio == 0.0
        assert rep.imbalance == 1.0
        assert rep.requests_per_replica == {"a": 0, "b": 0}


# ---------------------------------------------------------------- симулятор (готов) и сравнение стратегий


class First:
    name = "first"

    def pick(self, request, replicas):
        return sorted(v.replica_id for v in replicas if v.ready)[0]


class Recording(First):
    def __init__(self):
        self.seen = []

    def pick(self, request, replicas):
        self.seen.append({v.replica_id: (v.outstanding, v.outstanding_tokens) for v in replicas})
        return super().pick(request, replicas)


@pytest.mark.unit
class TestSimulator:
    CFG = ReplicaConfig(slots=1, prefill_tokens_per_s=1000.0, decode_s_per_token=0.01, cache_capacity_tokens=100_000)

    def test_single_slot_is_fifo(self):
        reqs = [LbRequest("a", 0.0, 1000, 100), LbRequest("b", 0.5, 1000, 100)]
        a, b = simulate_fleet(reqs, First(), replicas=2, config=self.CFG)
        assert (a.start_s, a.ttft_s, a.end_s) == (0.0, 1.0, 2.0)
        assert (b.start_s, b.end_s) == (2.0, 4.0)
        assert b.ttft_s == pytest.approx(1.5 + 1.0)

    def test_balancer_sees_outstanding(self):
        rec_lb = Recording()
        reqs = [LbRequest("a", 0.0, 1000, 100), LbRequest("b", 1.0, 500, 10), LbRequest("c", 5.0, 500, 10)]
        simulate_fleet(reqs, rec_lb, replicas=2, config=self.CFG)
        assert rec_lb.seen[0]["vllm-0"] == (0, 0)
        assert rec_lb.seen[1]["vllm-0"] == (1, 1100)
        assert rec_lb.seen[2]["vllm-0"] == (0, 0)

    def test_prefix_cache_shortens_prefill(self):
        reqs = [
            LbRequest("t1", 0.0, 3000, 100, prefix_key="c", prefix_tokens=1000),
            LbRequest("t2", 100.0, 4200, 100, prefix_key="c", prefix_tokens=3100),
        ]
        first, second = simulate_fleet(reqs, First(), replicas=1, config=self.CFG)
        assert first.cached_tokens == 0
        assert second.cached_tokens == 3100
        assert second.ttft_s == pytest.approx((4200 - 3100) / 1000)

    def test_unknown_replica_is_rejected(self):
        class Bad:
            name = "bad"

            def pick(self, request, replicas):
                return "nope"

        with pytest.raises(ValueError):
            simulate_fleet([req()], Bad(), replicas=2)

    def test_workload_is_deterministic(self):
        a = make_workload(WorkloadConfig(seed=3))
        b = make_workload(WorkloadConfig(seed=3))
        assert a == b and a != make_workload(WorkloadConfig(seed=4))
        assert any(r.prefix_key is None for r in a) and any(r.prefix_key for r in a)


def _strategies():
    heavy_aware = LeastOutstanding(METRIC_TOKENS)
    heavy_aware.name = "least_tokens"
    unbounded = PrefixAffinity(load_factor=1000.0)
    unbounded.name = "affinity_unbounded"
    return [
        RoundRobin(),
        LeastOutstanding(),
        heavy_aware,
        PowerOfTwoChoices(random.Random(1)),
        PrefixAffinity(),
        unbounded,
    ]


@pytest.mark.unit
class TestStrategyComparison:
    def test_mixed_traffic_affinity_wins_on_cache_and_ttft(self):
        reports = compare_balancers(make_workload(), _strategies())
        rr, aff, naive = reports["round_robin"], reports["prefix_affinity"], reports["affinity_unbounded"]
        assert aff.hit_ratio >= rr.hit_ratio + 0.2
        assert aff.ttft_p95_s < rr.ttft_p95_s
        assert aff.ttft_p50_s < rr.ttft_p50_s
        # ограничение нагрузки держит дисбаланс ниже, чем «чистый» affinity
        assert aff.imbalance < naive.imbalance
        assert aff.imbalance <= 1.2
        assert naive.hit_ratio >= aff.hit_ratio

    def test_stateless_strategies_do_not_get_cache_hits(self):
        reports = compare_balancers(make_workload(), _strategies())
        for name in ("round_robin", "least_outstanding", "least_tokens", "power_of_two"):
            assert reports[name].hit_ratio < 0.45, name

    def test_periodic_heavy_requests_break_round_robin(self):
        # каждый третий запрос тяжёлый, реплик три: round-robin отдаёт все тяжёлые одной реплике
        reqs = make_workload(WorkloadConfig(heavy_every=3, rps=1.6))
        reports = compare_balancers(reqs, _strategies())
        rr = reports["round_robin"]
        assert rr.imbalance >= 1.5
        for name in ("least_outstanding", "least_tokens", "power_of_two", "prefix_affinity"):
            assert reports[name].imbalance <= 1.2, name
            assert reports[name].ttft_p95_s * 3 < rr.ttft_p95_s, name

    def test_report_is_deterministic(self):
        first = compare_balancers(make_workload(), _strategies())
        second = compare_balancers(make_workload(), _strategies())
        assert first == second
