"""Тесты стенда курса 11 (app/production/testkit.py): детерминизм, API и калибровка под истории уроков."""

import math
import time

import pytest

from app.observability.latency import ATTR_STAGE
from app.scaling.autoscaler import BurstProfile
from app.scaling.critical_path import build_tree
from app.production.testkit import (
    ATTR_ATTEMPT,
    ATTR_CONFIG_VERSION,
    ATTR_INDEX_VERSION,
    ATTR_PREFIX_CACHE_HIT,
    ATTR_REQUEST_MODEL,
    ATTR_RETRY_LAYER,
    ATTR_ROUTING_DECISION,
    ATTR_TENANT,
    COST_COMPONENTS,
    COST_EMBEDDINGS,
    COST_GPU,
    COST_HUMAN_REVIEW,
    COST_LLM,
    COST_RERANK,
    DATA_INTERNAL,
    DATA_RESTRICTED,
    ERR_AGENT_BUDGET,
    ERR_AGENT_LOOP_GUARD,
    ERR_AGENT_MAX_STEPS,
    ERR_POLICY_BLOCKED,
    FAULT_EMBEDDING_MISMATCH,
    FAULT_KINDS,
    FAULT_MALFORMED_JSON,
    FAULT_PROMPT_REGRESSION,
    FAULT_SOURCE_WEIGHT_DRIFT,
    FAULT_VECTOR_DB_DOWN,
    GUARD_PROGRESS,
    LAYER_RELIABILITY,
    LAYER_ROUTING,
    LAYER_STRUCTURED,
    LAYOUT_DYNAMIC_FIRST,
    MODEL_LOCAL_LARGE,
    REQ_AGENT,
    REQ_BATCH,
    REQ_RAG,
    RERANKER_LITE,
    RISK_HIGH,
    RISK_MEDIUM,
    ROUTE_CLOUD,
    ROUTE_LOCAL,
    SCENARIOS,
    SILENT_FAULTS,
    SLICE_CONTRACTS,
    SLICE_PRODUCTS,
    SLICE_REGULATORY,
    SLICES,
    SOURCE_SLACK,
    STAGE_API,
    STAGE_LLM,
    STATUS_OK_,
    STATUS_REJECTED,
    STATUS_TIMEOUT,
    TENANT_ANALYTICS,
    TENANT_LEGAL,
    TENANT_SUPPORT,
    TENANTS,
    Fault,
    SimRequest,
    SimSystem,
    baseline,
    default_golden_set,
    percentile,
    production_ready,
    scenario_faults,
    staging_as_found,
    summarize,
    traffic,
)

pytestmark = pytest.mark.unit


def _cloud_request(rid="q-1"):
    return SimRequest(rid, TENANT_SUPPORT, "support-u1", REQ_RAG, SLICE_PRODUCTS, DATA_INTERNAL, RISK_MEDIUM, 100,
                      complexity=0.9)


def _agent_request(rid="a-1"):
    return SimRequest(rid, TENANT_ANALYTICS, "analytics-u1", REQ_AGENT, SLICE_CONTRACTS, DATA_INTERNAL,
                      RISK_MEDIUM, 200)


@pytest.fixture(scope="module")
def golden():
    return default_golden_set()


@pytest.fixture(scope="module")
def stream():
    return traffic(4000, seed=1)


# ------------------------------------------------------------------ данные и конфигурация


def test_golden_set_is_deterministic_and_sliced(golden):
    assert len(golden) == 500
    assert [c.request for c in golden] == [c.request for c in default_golden_set()]
    counts = {s: sum(1 for c in golden if c.slice == s) for s in SLICES}
    assert all(n >= 50 for n in counts.values())
    assert all(c.request_class != REQ_BATCH for c in golden)
    assert len({c.case_id for c in golden}) == 500
    assert all(c.request.question_id == c.case_id for c in golden)


def test_traffic_deterministic_and_profile_compatible():
    a = traffic(500, seed=5)
    assert a == traffic(500, seed=5)
    assert a != traffic(500, seed=6)
    assert all(x.arrival_s < y.arrival_s for x, y in zip(a, a[1:]))
    burst = traffic(duration_s=600.0, profile=BurstProfile(1.0, 6.0, 200.0, 50.0, 200.0), seed=2)
    before = sum(1 for r in burst if r.arrival_s < 200.0)
    plateau = sum(1 for r in burst if 250.0 <= r.arrival_s < 450.0)
    assert plateau > 3 * before
    shares = {t: sum(1 for r in a if r.tenant == t) / len(a) for t in TENANTS}
    assert 0.4 < shares[TENANT_SUPPORT] < 0.6


def test_config_with_diff_and_version():
    p = production_ready()
    assert baseline().version == p.version          # name не входит в версию
    q = p.with_(reranker=RERANKER_LITE, source_weights={**p.weights, SOURCE_SLACK: 1.0})
    assert q.version != p.version
    assert set(p.diff(q)) == {"reranker", "source_weights"}
    assert p.diff(q)["reranker"] == ("full", "lite")
    assert p.with_(feature_flags={"hitl"}).feature_flags == frozenset({"hitl"})
    with pytest.raises(ValueError):
        p.with_(compression=1.5)
    with pytest.raises(TypeError):
        p.with_(no_such_knob=1)
    s = staging_as_found()
    assert (s.routing_attempts, s.structured_attempts, s.reliability_attempts) == (3, 3, 3)
    assert (s.api_deadline_s, s.agent_step_timeout_s, s.llm_timeout_s) == (30.0, 45.0, 60.0)


def test_fault_validation_and_scenarios():
    with pytest.raises(ValueError):
        Fault("no_such_fault")
    with pytest.raises(ValueError):
        Fault(FAULT_VECTOR_DB_DOWN, intensity=2.0)
    f = Fault(FAULT_VECTOR_DB_DOWN, start_s=10.0, end_s=20.0, tenant=TENANT_LEGAL)
    assert f.active(15.0, TENANT_LEGAL) and not f.active(15.0, TENANT_SUPPORT) and not f.active(20.0)
    assert SILENT_FAULTS < set(FAULT_KINDS)
    for name in SCENARIOS:
        assert scenario_faults(name)
    assert scenario_faults("game_day_1", start_s=5.0)[0].start_s == 5.0


def test_percentile_linear():
    assert percentile([1.0, 2.0, 3.0, 4.0], 50) == 2.5
    assert percentile([5.0], 95) == 5.0
    assert percentile([], 95) == 0.0


# ----------------------------------------------------------------------- детерминизм


def test_handle_is_deterministic_and_order_independent(stream):
    sys_a = SimSystem(production_ready(), seed=3)
    sys_b = SimSystem(production_ready(), seed=3)
    reqs = stream[:200]
    run_a = sys_a.run(reqs)
    run_b = sys_b.run(list(reversed(reqs)))[::-1]
    assert run_a == run_b
    assert sys_a.handle(reqs[10]) == run_a[10]
    other_seed = SimSystem(production_ready(), seed=4).run(reqs)
    assert [o.correct for o in other_seed] != [o.correct for o in run_a]


def test_outcome_fields_consistent(stream):
    outs = SimSystem(production_ready()).run(stream[:500])
    for o in outs:
        assert set(o.cost) == set(COST_COMPONENTS)
        assert math.isclose(o.cost_rub, sum(o.cost.values()), abs_tol=1e-9)
        assert o.versions["config"] == production_ready().version
        assert o.status != STATUS_OK_ or o.model is not None
        if o.status != STATUS_OK_:
            assert o.correct is False and o.p_correct == 0.0
    assert any(o.cache_hit for o in outs) and any(o.escalated for o in outs)


# ------------------------------------------------------------------ трейсы


def test_traces_compatible_with_critical_path(stream):
    outs = SimSystem(staging_as_found(), faults=scenario_faults("pagination_loop")).run(stream[:400])
    for o in outs:
        root = build_tree(o.trace)
        assert root is not None
        assert root.span.attributes[ATTR_STAGE] == STAGE_API
        assert root.span.attributes[ATTR_TENANT] == o.tenant
        assert root.span.attributes[ATTR_CONFIG_VERSION] == o.versions["config"]
        assert ATTR_INDEX_VERSION in root.span.attributes
        assert all(ATTR_STAGE in s.attributes for s in o.trace.spans)
        assert len({s.span_id for s in o.trace.spans}) == len(o.trace.spans)
        llm = [s for s in o.trace.spans if s.attributes[ATTR_STAGE] == STAGE_LLM]
        assert len(llm) == o.llm_calls
        assert [s.attributes[ATTR_ATTEMPT] for s in llm] == list(range(1, o.llm_calls + 1))
        for s in llm:
            assert s.attributes[ATTR_REQUEST_MODEL] and ATTR_PREFIX_CACHE_HIT in s.attributes
    assert any(any(s.attributes.get(ATTR_ROUTING_DECISION) for s in o.trace.spans) for o in outs)


# ------------------------------------------------------------- калибровка под истории


def test_story_1_1_retry_multiplication():
    req = _cloud_request()
    faults = scenario_faults("provider_outage")
    staging = SimSystem(staging_as_found(), faults=faults).handle(req)
    assert staging.llm_calls == 27
    assert staging.attempts == {LAYER_ROUTING: 2, LAYER_STRUCTURED: 6, LAYER_RELIABILITY: 18}
    layers = [s.attributes.get(ATTR_RETRY_LAYER) for s in staging.trace.spans
              if s.attributes[ATTR_STAGE] == STAGE_LLM]
    assert layers.count(LAYER_RELIABILITY) == 18
    single = staging_as_found().with_(routing_attempts=1, structured_retry_on_errors=False)
    assert SimSystem(single, faults=faults).handle(req).llm_calls == 3
    prod = SimSystem(production_ready(), faults=faults).handle(req)
    assert prod.status == STATUS_OK_ and prod.degraded and prod.model == MODEL_LOCAL_LARGE
    assert prod.llm_calls == 4   # 3 попытки reliability + 1 fallback на свои GPU


def test_story_1_3_timeout_hierarchy_and_wasted_tokens():
    req = _cloud_request()
    faults = scenario_faults("slow_provider")
    staging = SimSystem(staging_as_found(), faults=faults).handle(req)
    assert staging.status == STATUS_TIMEOUT and staging.latency_s == pytest.approx(30.0)
    assert staging.wasted_tokens > 0
    llm_end = max(s.end_time for s in staging.trace.spans if s.attributes[ATTR_STAGE] == STAGE_LLM)
    assert llm_end > staging.trace.root.end_time          # генерация шла после 504
    prod = SimSystem(production_ready(), faults=faults).handle(req)
    assert prod.wasted_tokens == 0 and prod.status == STATUS_OK_ and prod.latency_s < 30.0
    no_cancel = production_ready().with_(cancel_on_deadline=False, llm_timeout_s=60.0)
    assert SimSystem(no_cancel, faults=faults).handle(req).wasted_tokens > 0


def test_story_2_1_end_to_end_accuracy(golden):
    staging = SimSystem(staging_as_found()).evaluate(golden)
    prod = SimSystem(production_ready()).evaluate(golden)
    assert 0.68 <= staging.accuracy <= 0.75
    assert 0.68 <= staging.expected_accuracy <= 0.75
    assert prod.accuracy >= 0.85 and prod.expected_accuracy >= 0.85


def test_story_3_1_degraded_mode_data_policy(stream):
    faults = scenario_faults("game_day_1")
    reqs = stream[:2000]
    staging = SimSystem(staging_as_found(), faults=faults, record_traces=False).run(reqs)
    legal = [o for o in staging if o.tenant == TENANT_LEGAL and o.data_policy_violation]
    assert len(legal) > 50
    for cfg in (staging_as_found().with_(degraded_route=ROUTE_LOCAL),
                staging_as_found().with_(data_policy_check=True), production_ready()):
        outs = SimSystem(cfg, faults=faults, record_traces=False).run(reqs)
        assert summarize(outs).policy_violations == 0
    assert summarize(SimSystem(staging_as_found(), record_traces=False).run(reqs)).policy_violations == 0


def test_story_3_1_fallback_policy_block():
    req = SimRequest("l-1", TENANT_LEGAL, "legal-u1", REQ_RAG, SLICE_CONTRACTS, DATA_RESTRICTED, RISK_HIGH, 100,
                     complexity=0.9)
    faults = scenario_faults("gpu_oom")
    blocked = SimSystem(production_ready().with_(fallback_route=ROUTE_CLOUD), faults=faults).handle(req)
    assert blocked.status == STATUS_REJECTED and blocked.error_kind == ERR_POLICY_BLOCKED
    assert not blocked.data_policy_violation
    leaked = SimSystem(production_ready().with_(fallback_route=ROUTE_CLOUD, data_policy_check=False),
                       faults=faults).handle(req)
    assert leaked.data_policy_violation and leaked.route == ROUTE_CLOUD


def test_silent_vs_loud_faults(stream):
    reqs = stream[:1500]
    base = summarize(SimSystem(production_ready(), record_traces=False).run(reqs))
    for kind in (FAULT_EMBEDDING_MISMATCH, FAULT_SOURCE_WEIGHT_DRIFT, FAULT_PROMPT_REGRESSION):
        s = summarize(SimSystem(production_ready(), faults=[Fault(kind)], record_traces=False).run(reqs))
        assert s.error_rate <= base.error_rate + 0.005
        assert s.expected_accuracy < base.expected_accuracy - 0.02
    loud = summarize(SimSystem(production_ready(), faults=[Fault(FAULT_MALFORMED_JSON)],
                               record_traces=False).run(reqs))
    assert loud.cost_by_component["retries_repair"] > 1.5 * base.cost_by_component["retries_repair"]
    assert loud.error_rate > base.error_rate


def test_story_4_2_prefix_cache_regression(stream):
    p = production_ready()
    static = summarize(SimSystem(p, record_traces=False).run(stream))
    dynamic = summarize(SimSystem(p.with_(prompt_layout=LAYOUT_DYNAMIC_FIRST), record_traces=False).run(stream))
    assert 0.65 <= static.prefix_cache_hit_rate <= 0.78
    assert dynamic.prefix_cache_hit_rate <= 0.06
    assert 1.8 <= static.latency_p95_s <= 3.0
    assert dynamic.latency_p95_s / static.latency_p95_s >= 2.0
    gpu_ratio = dynamic.cost_by_component[COST_GPU] / static.cost_by_component[COST_GPU]
    assert 1.2 <= gpu_ratio <= 1.5
    assert abs(dynamic.expected_accuracy - static.expected_accuracy) < 0.005   # eval-гейт по качеству молчит


def test_story_4_3_agent_pagination_loop():
    req = _agent_request()
    faults = scenario_faults("pagination_loop")
    staging = SimSystem(staging_as_found(), faults=faults).handle(req)
    assert staging.error_kind == ERR_AGENT_MAX_STEPS and staging.agent_steps == 500
    assert staging.cost_rub > 1000
    prod = SimSystem(production_ready(), faults=faults).handle(req)
    assert prod.error_kind == ERR_AGENT_LOOP_GUARD and prod.agent_steps < 20 and prod.cost_rub < 100
    budget = SimSystem(staging_as_found().with_(agent_budget_rub=150.0), faults=faults).handle(req)
    assert budget.error_kind == ERR_AGENT_BUDGET and budget.cost_rub < 250
    progress = SimSystem(staging_as_found().with_(agent_loop_guard=GUARD_PROGRESS), faults=faults).handle(req)
    assert progress.error_kind == ERR_AGENT_LOOP_GUARD
    normal = SimSystem(staging_as_found()).handle(req)
    assert normal.status == STATUS_OK_ and normal.agent_steps <= 7
    other_tenant = SimSystem(staging_as_found(), faults=faults).handle(
        SimRequest("a-2", TENANT_SUPPORT, "u", REQ_AGENT, SLICE_PRODUCTS, DATA_INTERNAL, RISK_MEDIUM, 200))
    assert other_tenant.agent_steps <= 7


def test_story_5_1_lite_reranker(golden, stream):
    p = production_ready()
    base = SimSystem(p).evaluate(golden)
    lite = SimSystem(p.with_(reranker=RERANKER_LITE)).evaluate(golden)
    assert -0.025 <= lite.expected_accuracy - base.expected_accuracy <= -0.005
    assert lite.expected_by_slice[SLICE_REGULATORY] - base.expected_by_slice[SLICE_REGULATORY] <= -0.07
    assert lite.by_slice[SLICE_REGULATORY] - base.by_slice[SLICE_REGULATORY] <= -0.06
    t_base = summarize(SimSystem(p, record_traces=False).run(stream[:2000]))
    t_lite = summarize(SimSystem(p.with_(reranker=RERANKER_LITE), record_traces=False).run(stream[:2000]))
    assert t_lite.latency_p95_s - t_base.latency_p95_s == pytest.approx(-0.18, abs=0.06)
    assert t_lite.cost_by_component[COST_RERANK] < t_base.cost_by_component[COST_RERANK]


def test_story_5_2_layer_interactions(golden):
    p = production_ready()
    changes = {"routing_threshold": 0.62, "compression": 0.45, "cache_ttl_s": 4 * 3600.0}
    base = SimSystem(p).evaluate(golden).expected_by_class["multi_hop"]
    singles = []
    for key, value in changes.items():
        s = SimSystem(p.with_(**{key: value})).evaluate(golden).expected_by_class["multi_hop"]
        singles.append(s - base)
        assert -0.06 < s - base <= 0.0
    together = SimSystem(p.with_(**changes)).evaluate(golden).expected_by_class["multi_hop"] - base
    assert together <= -0.10
    assert together < sum(singles) - 0.03     # взаимодействие сильнее суммы эффектов


def test_story_6_1_unit_economics(stream):
    s = summarize(SimSystem(baseline(), record_traces=False).run(stream))
    c = s.cost_by_component
    assert 2.2 <= c[COST_LLM] <= 3.2
    assert 0.3 <= c[COST_EMBEDDINGS] + c[COST_RERANK] <= 0.5
    assert 1.8 <= c[COST_GPU] <= 2.6
    assert 0.03 <= s.review_rate <= 0.05
    assert 3.3 <= c[COST_HUMAN_REVIEW] <= 5.5
    assert 8.5 <= s.mean_cost_rub <= 12.0


def test_review_backlog_auto_approve(stream):
    faults = scenario_faults("monday_backlog")
    reqs = stream[:1500]
    staging = summarize(SimSystem(staging_as_found(), faults=faults, record_traces=False).run(reqs))
    prod = summarize(SimSystem(production_ready(), faults=faults, record_traces=False).run(reqs))
    assert staging.auto_approved > 0
    assert prod.auto_approved == 0 and prod.review_rate > 0


def test_speed_10k_requests():
    reqs = traffic(10_000, seed=9)
    started = time.perf_counter()
    outs = SimSystem(production_ready()).run(reqs)
    elapsed = time.perf_counter() - started
    assert len(outs) == 10_000
    assert elapsed < 6.0
