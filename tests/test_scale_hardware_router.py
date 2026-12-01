import pytest

from app.scaling.hardware_router import (
    AVAIL_OK,
    AVAIL_SATURATED,
    AVAIL_UNKNOWN,
    DEFAULT_POLICY,
    DEFAULT_SLO_CLASSES,
    KIND_CLOUD,
    KIND_CPU,
    KIND_GPU,
    REASON_BLIND,
    REASON_LEAST_SATURATED,
    REASON_NO_POOL,
    REASON_PREFERRED,
    REASON_SPILLOVER,
    ModelProfile,
    PoolSpec,
    RouteRequest,
    RoutingPolicy,
    SloClass,
    TrafficClass,
    cheapest_meeting_slo,
    compare_configurations,
    evaluate_traffic,
    is_eligible,
    max_utilization,
    pool_availability,
    rank_pools,
    request_cost_rub,
    route,
    service_time_s,
)
from app.scaling.signals import (
    COMPONENT_QUEUE,
    STATE_CONTEXT_SATURATION,
    STATE_NORMAL,
    STATE_REPLICA_DEGRADED,
    STATE_REQUEST_SATURATION,
    STATE_UNKNOWN,
    PoolReport,
    PoolSignals,
    SaturationIndex,
)

MP = ModelProfile


def gpu_pool(replicas: int = 8) -> PoolSpec:
    return PoolSpec(
        "gpu_a100", KIND_GPU, replicas,
        {"intent-classifier": MP(50, 0.02), "embedder-small": MP(30, 0.03, 0.05), "chat-llm": MP(3.0, 0.35, 0.15)},
        max_input_tokens=8000, rub_per_hour_per_replica=190.0,
    )


def cpu_pool(replicas: int = 6) -> PoolSpec:
    return PoolSpec(
        "cpu_nodes", KIND_CPU, replicas,
        {"intent-classifier": MP(40, 0.03), "embedder-small": MP(15, 0.04, 1.0)},
        max_input_tokens=1024, rub_per_hour_per_replica=25.0,
    )


def cloud_pool() -> PoolSpec:
    return PoolSpec(
        "cloud_llm", KIND_CLOUD, 1, {"chat-llm": MP(20, 0.6, 0.15)},
        max_input_tokens=16000, rub_per_1k_tokens=0.2,
    )


def report(state: str, index: float = 0.5) -> PoolReport:
    signals = PoolSignals(t_s=0.0, replicas=2)
    return PoolReport(
        t_s=0.0, state=state, index=SaturationIndex(index, COMPONENT_QUEUE, {}), signals=signals, raw=signals,
    )


CHAT = RouteRequest("chat-llm", 1500, 300, "interactive")
INTENT = RouteRequest("intent-classifier", 80, 0, "interactive")
INTERACTIVE = DEFAULT_SLO_CLASSES["interactive"]
STANDARD = DEFAULT_SLO_CLASSES["standard"]
BATCH = DEFAULT_SLO_CLASSES["batch"]


@pytest.mark.unit
class TestServiceAndCost:
    def test_service_time_adds_prefill_per_thousand_tokens(self):
        assert service_time_s(gpu_pool(), CHAT) == pytest.approx(0.35 + 0.15 * 1.5)
        assert service_time_s(gpu_pool(), INTENT) == pytest.approx(0.02)

    def test_service_time_unknown_model(self):
        with pytest.raises(ValueError):
            service_time_s(cpu_pool(), CHAT)

    def test_own_pool_cost_is_replica_hour_over_throughput(self):
        assert request_cost_rub(gpu_pool(), CHAT) == pytest.approx(190.0 / 3600 / 3.0)

    def test_own_pool_cost_does_not_depend_on_tokens(self):
        longer = RouteRequest("chat-llm", 6000, 900, "interactive")
        assert request_cost_rub(gpu_pool(), longer) == pytest.approx(request_cost_rub(gpu_pool(), CHAT))

    def test_cloud_cost_is_per_token_input_plus_output(self):
        assert request_cost_rub(cloud_pool(), CHAT) == pytest.approx(1.8 * 0.2)
        no_output = RouteRequest("chat-llm", 1000, 0)
        assert request_cost_rub(cloud_pool(), no_output) == pytest.approx(0.2)

    def test_cpu_is_about_six_times_cheaper_for_classifier(self):
        ratio = request_cost_rub(gpu_pool(), INTENT) / request_cost_rub(cpu_pool(), INTENT)
        assert ratio == pytest.approx(6.08, abs=0.01)

    def test_cost_unknown_model(self):
        with pytest.raises(ValueError):
            request_cost_rub(cpu_pool(), CHAT)


@pytest.mark.unit
class TestEligibility:
    def test_pool_must_serve_model(self):
        assert not is_eligible(cpu_pool(), CHAT, INTERACTIVE)
        assert is_eligible(gpu_pool(), CHAT, INTERACTIVE)

    def test_input_limit_is_inclusive(self):
        at_limit = RouteRequest("embedder-small", 1024, 0, "batch")
        over = RouteRequest("embedder-small", 1025, 0, "batch")
        assert is_eligible(cpu_pool(), at_limit, BATCH)
        assert not is_eligible(cpu_pool(), over, BATCH)

    def test_cloud_forbidden_for_class_without_cloud(self):
        batch_chat = RouteRequest("chat-llm", 500, 100, "batch")
        assert not is_eligible(cloud_pool(), batch_chat, BATCH)
        assert is_eligible(cloud_pool(), batch_chat, STANDARD)

    def test_latency_must_fit_slo(self):
        docs = RouteRequest("embedder-small", 1000, 0)   # на CPU 0.04 + 1.0 = 1.04 с
        assert not is_eligible(cpu_pool(), docs, INTERACTIVE)
        assert is_eligible(cpu_pool(), docs, STANDARD)

    def test_latency_equal_to_slo_is_eligible(self):
        pool = PoolSpec("p", KIND_GPU, 1, {"m": MP(10, 1.0)}, 100)
        assert is_eligible(pool, RouteRequest("m", 10), SloClass("x", 1.0))


@pytest.mark.unit
class TestRanking:
    def test_cheaper_own_pool_first(self):
        ranked = rank_pools([gpu_pool(), cpu_pool()], INTENT, INTERACTIVE)
        assert [p.name for p in ranked] == ["cpu_nodes", "gpu_a100"]

    def test_input_order_does_not_matter(self):
        ranked = rank_pools([cpu_pool(), gpu_pool()], INTENT, INTERACTIVE)
        assert [p.name for p in ranked] == ["cpu_nodes", "gpu_a100"]

    def test_ineligible_pools_removed(self):
        ranked = rank_pools([gpu_pool(), cpu_pool(), cloud_pool()], CHAT, INTERACTIVE)
        assert [p.name for p in ranked] == ["gpu_a100", "cloud_llm"]

    def test_cloud_is_last_even_if_cheaper(self):
        cheap_cloud = PoolSpec("cheap_cloud", KIND_CLOUD, 1, {"chat-llm": MP(20, 0.3)}, 16000, rub_per_1k_tokens=0.00001)
        ranked = rank_pools([cheap_cloud, gpu_pool()], CHAT, INTERACTIVE)
        assert [p.name for p in ranked] == ["gpu_a100", "cheap_cloud"]

    def test_long_input_leaves_cpu(self):
        long_embed = RouteRequest("embedder-small", 4000, 0, "batch")
        ranked = rank_pools([cpu_pool(), gpu_pool()], long_embed, BATCH)
        assert [p.name for p in ranked] == ["gpu_a100"]

    def test_tie_broken_by_name(self):
        a = PoolSpec("b_pool", KIND_GPU, 1, {"m": MP(10, 0.1)}, 100, rub_per_hour_per_replica=100.0)
        b = PoolSpec("a_pool", KIND_GPU, 1, {"m": MP(10, 0.1)}, 100, rub_per_hour_per_replica=100.0)
        ranked = rank_pools([a, b], RouteRequest("m", 10), INTERACTIVE)
        assert [p.name for p in ranked] == ["a_pool", "b_pool"]


@pytest.mark.unit
class TestAvailability:
    def test_no_report_for_own_pool_is_unknown(self):
        assert pool_availability(gpu_pool(), None, CHAT) == AVAIL_UNKNOWN

    def test_no_report_for_cloud_is_ok(self):
        assert pool_availability(cloud_pool(), None, CHAT) == AVAIL_OK

    def test_unknown_state_is_unknown(self):
        assert pool_availability(gpu_pool(), report(STATE_UNKNOWN), CHAT) == AVAIL_UNKNOWN

    def test_normal_and_degraded_are_ok(self):
        assert pool_availability(gpu_pool(), report(STATE_NORMAL), CHAT) == AVAIL_OK
        assert pool_availability(gpu_pool(), report(STATE_REPLICA_DEGRADED), CHAT) == AVAIL_OK

    def test_request_saturation_blocks_everything(self):
        rep = report(STATE_REQUEST_SATURATION, 1.2)
        assert pool_availability(gpu_pool(), rep, CHAT) == AVAIL_SATURATED
        assert pool_availability(gpu_pool(), rep, INTENT) == AVAIL_SATURATED

    def test_context_saturation_blocks_only_heavy_inputs(self):
        rep = report(STATE_CONTEXT_SATURATION, 1.1)
        assert pool_availability(gpu_pool(), rep, INTENT) == AVAIL_OK
        assert pool_availability(gpu_pool(), rep, RouteRequest("chat-llm", 1999)) == AVAIL_OK
        assert pool_availability(gpu_pool(), rep, RouteRequest("chat-llm", 2000)) == AVAIL_SATURATED

    def test_heavy_threshold_comes_from_policy(self):
        rep = report(STATE_CONTEXT_SATURATION)
        policy = RoutingPolicy(heavy_input_tokens=100)
        assert pool_availability(gpu_pool(), rep, RouteRequest("chat-llm", 100), policy) == AVAIL_SATURATED


@pytest.mark.unit
class TestRoute:
    pools = [gpu_pool(), cpu_pool(), cloud_pool()]

    def test_healthy_pool_gets_the_preferred_route(self):
        d = route(INTENT, self.pools, {"cpu_nodes": report(STATE_NORMAL), "gpu_a100": report(STATE_NORMAL)})
        assert (d.pool, d.reason, d.preferred, d.spilled) == ("cpu_nodes", REASON_PREFERRED, "cpu_nodes", False)
        assert d.candidates == ("cpu_nodes", "gpu_a100")
        assert d.est_latency_s == pytest.approx(0.03)
        assert d.est_cost_rub == pytest.approx(request_cost_rub(cpu_pool(), INTENT))

    def test_saturated_first_choice_spills_to_next_own_pool(self):
        reports = {"cpu_nodes": report(STATE_REQUEST_SATURATION, 1.4), "gpu_a100": report(STATE_NORMAL)}
        d = route(INTENT, self.pools, reports)
        assert (d.pool, d.reason, d.preferred, d.spilled) == ("gpu_a100", REASON_SPILLOVER, "cpu_nodes", True)
        assert d.availability == {"cpu_nodes": AVAIL_SATURATED, "gpu_a100": AVAIL_OK}

    def test_interactive_chat_spills_to_cloud_when_gpu_saturated(self):
        d = route(CHAT, self.pools, {"gpu_a100": report(STATE_REQUEST_SATURATION, 1.5)})
        assert (d.pool, d.reason) == ("cloud_llm", REASON_SPILLOVER)
        assert d.est_cost_rub == pytest.approx(0.36)

    def test_batch_never_goes_to_cloud(self):
        req = RouteRequest("chat-llm", 500, 100, "batch")
        d = route(req, self.pools, {"gpu_a100": report(STATE_REQUEST_SATURATION, 1.5)})
        assert d.pool == "gpu_a100"
        assert d.reason == REASON_LEAST_SATURATED
        assert d.candidates == ("gpu_a100",)

    def test_all_saturated_picks_least_saturated(self):
        p1 = PoolSpec("g1", KIND_GPU, 1, {"m": MP(10, 0.1)}, 100, rub_per_hour_per_replica=10.0)
        p2 = PoolSpec("g2", KIND_GPU, 1, {"m": MP(10, 0.1)}, 100, rub_per_hour_per_replica=20.0)
        reports = {"g1": report(STATE_REQUEST_SATURATION, 2.0), "g2": report(STATE_REQUEST_SATURATION, 1.2)}
        d = route(RouteRequest("m", 10), [p1, p2], reports)
        assert (d.pool, d.reason) == ("g2", REASON_LEAST_SATURATED)

    def test_all_saturated_tie_goes_to_preferred(self):
        p1 = PoolSpec("g1", KIND_GPU, 1, {"m": MP(10, 0.1)}, 100, rub_per_hour_per_replica=10.0)
        p2 = PoolSpec("g2", KIND_GPU, 1, {"m": MP(10, 0.1)}, 100, rub_per_hour_per_replica=20.0)
        reports = {"g1": report(STATE_REQUEST_SATURATION, 1.5), "g2": report(STATE_REQUEST_SATURATION, 1.5)}
        assert route(RouteRequest("m", 10), [p1, p2], reports).pool == "g1"

    def test_blind_pool_is_fallback_when_nothing_healthy(self):
        reports = {"cpu_nodes": report(STATE_REQUEST_SATURATION, 1.4)}      # у gpu_a100 нет сигналов
        d = route(INTENT, self.pools, reports)
        assert (d.pool, d.reason) == ("gpu_a100", REASON_BLIND)

    def test_healthy_pool_beats_blind_preferred(self):
        # у самого выгодного пула нет свежих сигналов, у следующего — норма
        d = route(INTENT, self.pools, {"gpu_a100": report(STATE_NORMAL)})
        assert (d.pool, d.reason, d.preferred) == ("gpu_a100", REASON_SPILLOVER, "cpu_nodes")

    def test_context_saturation_short_stays_long_spills(self):
        reports = {"gpu_a100": report(STATE_CONTEXT_SATURATION, 1.1)}
        short = route(RouteRequest("chat-llm", 300, 100), self.pools, reports)
        heavy = route(RouteRequest("chat-llm", 6000, 400, "standard"), self.pools, reports)
        assert (short.pool, short.reason) == ("gpu_a100", REASON_PREFERRED)
        assert (heavy.pool, heavy.reason) == ("cloud_llm", REASON_SPILLOVER)

    def test_no_eligible_pool(self):
        d = route(RouteRequest("reranker", 100), self.pools, {})
        assert d.pool is None and d.reason == REASON_NO_POOL
        assert not d.spilled
        assert d.candidates == ()

    def test_unknown_slo_class(self):
        with pytest.raises(ValueError):
            route(RouteRequest("chat-llm", 100, 10, "vip"), self.pools, {})

    def test_custom_slo_classes(self):
        slos = {"fast": SloClass("fast", 0.1)}
        d = route(RouteRequest("chat-llm", 1500, 300, "fast"), self.pools, {}, slo_classes=slos)
        assert d.reason == REASON_NO_POOL


# ---------------------------------------------------------------- задание 2


def simple_pool(replicas: int = 2, price: float = 100.0) -> PoolSpec:
    return PoolSpec("a", KIND_GPU, replicas, {"m": MP(10, 0.1), "m2": MP(5, 0.1)}, 4000, rub_per_hour_per_replica=price)


def simple_cloud() -> PoolSpec:
    return PoolSpec("c", KIND_CLOUD, 1, {"m": MP(100, 0.2)}, 4000, rub_per_1k_tokens=0.5)


M_INTERACTIVE = RouteRequest("m", 1000, 0, "interactive")


@pytest.mark.unit
class TestMaxUtilization:
    def test_limited_by_policy(self):
        assert max_utilization(simple_pool(), M_INTERACTIVE, INTERACTIVE) == pytest.approx(0.8)

    def test_limited_by_slo_headroom(self):
        pool = PoolSpec("p", KIND_GPU, 1, {"m": MP(10, 0.6)}, 4000)
        assert max_utilization(pool, M_INTERACTIVE, INTERACTIVE) == pytest.approx(0.4)

    def test_looser_class_allows_more_load(self):
        pool = PoolSpec("p", KIND_GPU, 1, {"m": MP(10, 0.6)}, 4000)
        assert max_utilization(pool, M_INTERACTIVE, STANDARD) == pytest.approx(0.8)

    def test_never_negative(self):
        pool = PoolSpec("p", KIND_GPU, 1, {"m": MP(10, 2.0)}, 4000)
        assert max_utilization(pool, M_INTERACTIVE, INTERACTIVE) == 0.0

    def test_policy_value_used(self):
        assert max_utilization(simple_pool(), M_INTERACTIVE, INTERACTIVE, RoutingPolicy(max_utilization=0.5)) == pytest.approx(0.5)


@pytest.mark.unit
class TestEvaluateTraffic:
    def test_single_pool_exact_numbers(self):
        ev = evaluate_traffic([simple_pool()], [TrafficClass("t", 10, M_INTERACTIVE)])
        assert ev.slo_share == pytest.approx(1.0)
        assert ev.pool_utilization["a"] == pytest.approx(0.5)
        assert ev.fixed_cost_rub == pytest.approx(200.0)
        assert ev.variable_cost_rub == 0.0
        assert ev.served_requests == pytest.approx(36000.0)
        assert ev.cost_per_1000_rub == pytest.approx(200.0 / 36000 * 1000)
        assert [(p.traffic, p.pool, p.rps) for p in ev.placements] == [("t", "a", pytest.approx(10.0))]
        assert ev.unserved_rps == {"t": 0.0}
        assert ev.spill_share == 0.0

    def test_overflow_without_cloud_is_unserved(self):
        ev = evaluate_traffic([simple_pool()], [TrafficClass("t", 20, M_INTERACTIVE)])
        assert ev.unserved_rps["t"] == pytest.approx(4.0)       # capacity 2 * 0.8 * 10 = 16 rps
        assert ev.slo_share == pytest.approx(0.8)
        assert ev.slo_share_by_class["t"] == pytest.approx(0.8)
        assert ev.pool_utilization["a"] == pytest.approx(0.8)

    def test_overflow_spills_to_cloud_and_pays_per_token(self):
        ev = evaluate_traffic([simple_pool(), simple_cloud()], [TrafficClass("t", 20, M_INTERACTIVE)])
        assert ev.slo_share == pytest.approx(1.0)
        assert ev.spill_share == pytest.approx(0.2)
        assert ev.variable_cost_rub == pytest.approx(4 * 3600 * 0.5)
        assert ev.cost_rub == pytest.approx(200 + 7200)
        assert ev.pool_utilization["c"] == pytest.approx(0.04)
        assert {p.pool for p in ev.placements} == {"a", "c"}

    def test_hours_scale_costs_but_not_shares(self):
        one = evaluate_traffic([simple_pool(), simple_cloud()], [TrafficClass("t", 20, M_INTERACTIVE)], hours=1)
        three = evaluate_traffic([simple_pool(), simple_cloud()], [TrafficClass("t", 20, M_INTERACTIVE)], hours=3)
        assert three.cost_rub == pytest.approx(3 * one.cost_rub)
        assert three.served_requests == pytest.approx(3 * one.served_requests)
        assert three.cost_per_1000_rub == pytest.approx(one.cost_per_1000_rub)
        assert three.slo_share == pytest.approx(one.slo_share)

    def test_strict_slo_class_is_placed_first_regardless_of_input_order(self):
        batch = TrafficClass("nightly", 16, RouteRequest("m", 1000, 0, "batch"))
        live = TrafficClass("live", 16, M_INTERACTIVE)
        ev = evaluate_traffic([simple_pool()], [batch, live])
        assert ev.unserved_rps["live"] == 0.0
        assert ev.unserved_rps["nightly"] == pytest.approx(16.0)
        assert ev.slo_share_by_class == {"nightly": pytest.approx(0.0), "live": pytest.approx(1.0)}
        assert ev.slo_share == pytest.approx(0.5)

    def test_models_share_replicas(self):
        # m: 10 rps -> 1.0 реплика, m2: 4 rps при 5 rps/реплика -> 0.8; ёмкость 2 * 0.8 = 1.6
        traffic = [TrafficClass("a", 10, M_INTERACTIVE), TrafficClass("b", 4, RouteRequest("m2", 1000, 0, "interactive"))]
        ev = evaluate_traffic([simple_pool()], traffic)
        assert ev.unserved_rps["a"] == 0.0
        assert ev.unserved_rps["b"] == pytest.approx(1.0)
        assert ev.pool_utilization["a"] == pytest.approx(0.8)

    def test_class_without_eligible_pool_is_unserved(self):
        ev = evaluate_traffic([simple_pool()], [TrafficClass("x", 5, RouteRequest("reranker", 10))])
        assert ev.unserved_rps["x"] == pytest.approx(5.0)
        assert ev.slo_share == 0.0
        assert ev.cost_per_1000_rub is None
        assert ev.placements == ()

    def test_empty_traffic_pays_only_fixed_cost(self):
        ev = evaluate_traffic([simple_pool()], [])
        assert ev.slo_share == 1.0
        assert ev.cost_rub == pytest.approx(200.0)
        assert ev.cost_per_1000_rub is None

    def test_invalid_input(self):
        t = TrafficClass("t", 1, M_INTERACTIVE)
        with pytest.raises(ValueError):
            evaluate_traffic([simple_pool()], [t, t])
        with pytest.raises(ValueError):
            evaluate_traffic([simple_pool(), simple_pool()], [t])
        with pytest.raises(ValueError):
            evaluate_traffic([simple_pool()], [t], hours=0)
        with pytest.raises(ValueError):
            evaluate_traffic([simple_pool()], [TrafficClass("v", 1, RouteRequest("m", 10, 0, "vip"))])

    def test_without_priority_classes_share_capacity_proportionally(self):
        batch = TrafficClass("nightly", 16, RouteRequest("m", 1000, 0, "batch"))
        live = TrafficClass("live", 16, M_INTERACTIVE)
        ev = evaluate_traffic([simple_pool()], [batch, live], priority=False)
        assert ev.slo_share_by_class["live"] == pytest.approx(0.5)
        assert ev.slo_share_by_class["nightly"] == pytest.approx(0.5)
        assert ev.pool_utilization["a"] == pytest.approx(0.8)

    def test_without_priority_share_follows_flow_not_strictness(self):
        small = TrafficClass("small", 10, M_INTERACTIVE)                       # 1.0 реплики
        big = TrafficClass("big", 16, RouteRequest("m", 1000, 0, "batch"))     # 1.6 реплики
        ev = evaluate_traffic([simple_pool()], [big, small], priority=False)
        assert ev.slo_share_by_class["small"] == pytest.approx(1.6 / 2.6)
        assert ev.slo_share_by_class["big"] == pytest.approx(1.6 / 2.6)

    def test_without_priority_limit_is_strictest_competitor(self):
        pool = PoolSpec("p", KIND_GPU, 2, {"m": MP(10, 0.6)}, 4000, rub_per_hour_per_replica=100.0)
        live = TrafficClass("live", 4, M_INTERACTIVE)                          # предел 0.4 -> 0.8 реплики на пул
        batch = TrafficClass("nightly", 10, RouteRequest("m", 1000, 0, "batch"))
        ev = evaluate_traffic([pool], [live, batch], priority=False)
        assert ev.slo_share_by_class["live"] == pytest.approx(0.8 / 1.4)
        assert ev.pool_utilization["p"] == pytest.approx(0.4)
        with_priority = evaluate_traffic([pool], [live, batch])
        assert with_priority.slo_share_by_class["live"] == pytest.approx(1.0)

    def test_without_priority_remainder_spills_to_next_pool(self):
        ev = evaluate_traffic([simple_pool(), simple_cloud()], [TrafficClass("t", 20, M_INTERACTIVE)], priority=False)
        assert ev.slo_share == pytest.approx(1.0)
        assert ev.spill_share == pytest.approx(0.2)
        assert ev.variable_cost_rub == pytest.approx(4 * 3600 * 0.5)

    def test_priority_flag_does_not_matter_for_single_class(self):
        a = evaluate_traffic([simple_pool()], [TrafficClass("t", 20, M_INTERACTIVE)], priority=True)
        b = evaluate_traffic([simple_pool()], [TrafficClass("t", 20, M_INTERACTIVE)], priority=False)
        assert a.slo_share == pytest.approx(b.slo_share)
        assert a.unserved_rps["t"] == pytest.approx(b.unserved_rps["t"])

    def test_unused_cloud_costs_nothing(self):
        ev = evaluate_traffic([simple_pool(), simple_cloud()], [TrafficClass("t", 5, M_INTERACTIVE)])
        assert ev.variable_cost_rub == 0.0
        assert ev.spill_share == 0.0


STORY_TRAFFIC = [
    TrafficClass("chat", 8, RouteRequest("chat-llm", 1500, 300, "interactive")),
    TrafficClass("long_docs", 1, RouteRequest("chat-llm", 6000, 400, "standard")),
    TrafficClass("intent", 60, RouteRequest("intent-classifier", 80, 0, "interactive")),
    TrafficClass("search_embed", 40, RouteRequest("embedder-small", 40, 0, "interactive")),
    TrafficClass("reindex", 80, RouteRequest("embedder-small", 512, 0, "batch")),
]
STORY_CONFIGS = {
    "gpu_only": [gpu_pool(8)],
    "gpu+cpu": [gpu_pool(8), cpu_pool(6)],
    "gpu6+cpu6": [gpu_pool(6), cpu_pool(6)],
    "gpu6+cpu6+cloud": [gpu_pool(6), cpu_pool(6), cloud_pool()],
}


@pytest.mark.unit
class TestStoryScenario:
    def test_shared_pool_without_priorities_drops_chat_with_everyone(self):
        # «до»: один GPU-пул, общая очередь, ночная переиндексация делит ёмкость с чатом
        ev = evaluate_traffic(STORY_CONFIGS["gpu_only"], STORY_TRAFFIC, priority=False)
        assert ev.slo_share == pytest.approx(0.4146, abs=0.001)
        for name in ("chat", "long_docs", "intent", "search_embed", "reindex"):
            assert ev.slo_share_by_class[name] == pytest.approx(0.4146, abs=0.001)
        assert ev.pool_utilization["gpu_a100"] == pytest.approx(0.425, abs=0.001)

    def test_slo_classes_protect_chat_but_batch_pays(self):
        ev = evaluate_traffic(STORY_CONFIGS["gpu_only"], STORY_TRAFFIC)
        assert ev.slo_share == pytest.approx(0.762, abs=0.001)
        assert ev.slo_share_by_class["reindex"] == pytest.approx(0.45, abs=0.01)
        assert ev.slo_share_by_class["long_docs"] == 0.0
        assert ev.slo_share_by_class["chat"] == 1.0

    def test_cpu_nodes_absorb_small_models(self):
        ev = evaluate_traffic(STORY_CONFIGS["gpu+cpu"], STORY_TRAFFIC)
        assert ev.slo_share == pytest.approx(1.0)
        cpu_load = {p.traffic for p in ev.placements if p.pool == "cpu_nodes"}
        assert {"intent", "search_embed"} <= cpu_load
        assert "chat" not in cpu_load
        assert ev.pool_utilization["gpu_a100"] < 0.7
        assert ev.cost_per_1000_rub == pytest.approx(2.454, abs=0.001)

    def test_cloud_buys_back_chat_but_not_batch(self):
        ev = evaluate_traffic(STORY_CONFIGS["gpu6+cpu6+cloud"], STORY_TRAFFIC)
        no_cloud = evaluate_traffic(STORY_CONFIGS["gpu6+cpu6"], STORY_TRAFFIC)
        assert no_cloud.slo_share_by_class["chat"] < 1.0
        assert ev.slo_share_by_class["chat"] == pytest.approx(1.0)
        assert ev.slo_share_by_class["reindex"] < 1.0
        assert ev.variable_cost_rub > 0
        assert ev.cost_rub > no_cloud.cost_rub


@pytest.mark.unit
class TestCompareAndCheapest:
    def test_compare_configurations_evaluates_each(self):
        res = compare_configurations(STORY_CONFIGS, STORY_TRAFFIC)
        assert set(res) == set(STORY_CONFIGS)
        assert res["gpu_only"].slo_share < res["gpu+cpu"].slo_share

    def test_compare_passes_priority_flag(self):
        res = compare_configurations({"x": STORY_CONFIGS["gpu_only"]}, STORY_TRAFFIC, priority=False)
        assert res["x"].slo_share == pytest.approx(0.4146, abs=0.001)

    def test_cheapest_meeting_slo(self):
        res = compare_configurations(STORY_CONFIGS, STORY_TRAFFIC)
        assert cheapest_meeting_slo(res, 0.99) == "gpu+cpu"

    def test_cheapest_prefers_lower_cost_among_suitable(self):
        res = compare_configurations(STORY_CONFIGS, STORY_TRAFFIC)
        # при мягком требовании подходит и дешёвый gpu_only
        assert cheapest_meeting_slo(res, 0.7) == "gpu6+cpu6"

    def test_none_when_nobody_meets(self):
        res = compare_configurations({"gpu_only": STORY_CONFIGS["gpu_only"]}, STORY_TRAFFIC)
        assert cheapest_meeting_slo(res, 0.99) is None

    def test_requirement_boundary_is_inclusive(self):
        ev = evaluate_traffic([simple_pool()], [TrafficClass("t", 20, M_INTERACTIVE)])
        assert cheapest_meeting_slo({"x": ev}, 0.8) == "x"

    def test_invalid_requirement(self):
        with pytest.raises(ValueError):
            cheapest_meeting_slo({}, 1.5)
