import math

import pytest

from app.observability.tracing import Span, Trace
from app.production import unit_economics as ue
from app.production.testkit import (
    ATTR_COST_RUB,
    ATTR_INPUT_TOKENS,
    ATTR_LLM_PURPOSE,
    ATTR_OUTPUT_TOKENS,
    ATTR_REQUEST_CLASS,
    ATTR_REQUEST_ID,
    ATTR_ROUTE,
    ATTR_STAGE,
    ATTR_STATUS,
    ATTR_TENANT,
    FAULT_AGENT_PAGINATION_LOOP,
    REQ_AGENT,
    SimRequest,
    SimSystem,
    Fault,
    production_ready,
    scenario_faults,
    staging_as_found,
    traffic,
)
from app.production.unit_economics import (
    BASIS_REQUESTS,
    BASIS_REVIEWS,
    BASIS_TOKENS,
    COST_EMBEDDINGS,
    COST_GPU,
    COST_HUMAN_REVIEW,
    COST_LAYERS,
    COST_LLM,
    COST_RERANK,
    COST_RETRIES_REPAIR,
    COST_TOOLS,
    RequestCost,
    SharedCost,
)


# ---------------------------------------------------------------- помощники


def _span(sid, name, stage, start, end, parent="r-s0", **attrs):
    a = {ATTR_STAGE: stage}
    a.update(attrs)
    return Span(name=name, trace_id="trace-r", span_id=sid, parent_id=parent, start_time=start, end_time=end,
                attributes=a)


def _handmade_trace(**root_extra):
    root_attrs = {
        ATTR_STAGE: "api", ATTR_REQUEST_ID: "r", ATTR_TENANT: "legal", ATTR_REQUEST_CLASS: "rag",
        ATTR_STATUS: "ok", ATTR_COST_RUB: 99.0,   # итог на корне: считать его нельзя
    }
    root_attrs.update(root_extra)
    root = Span(name="request", trace_id="trace-r", span_id="r-s0", parent_id=None, start_time=0.0,
                end_time=5.0, attributes=root_attrs)
    spans = [
        root,
        _span("r-s1", "cache.lookup", "cache", 0.0, 0.1),
        _span("r-s2", "routing", "routing", 0.1, 0.2, **{ATTR_ROUTE: "local"}),
        _span("r-s3", "retrieval", "retrieval", 0.2, 0.5, **{ATTR_COST_RUB: 0.24}),
        _span("r-s4", "rerank", "rerank", 0.5, 0.7, **{ATTR_COST_RUB: 0.34}),
        _span("r-s5", "context", "context", 0.7, 0.8, **{ATTR_COST_RUB: 9.9}),   # не слой стоимости
        _span("r-s6", "llm.cloud-large", "llm", 0.8, 2.0,
              **{ATTR_COST_RUB: 2.0, ATTR_ROUTE: "cloud", ATTR_LLM_PURPOSE: "answer",
                 ATTR_INPUT_TOKENS: 1000, ATTR_OUTPUT_TOKENS: 100}),
        _span("r-s7", "decode", "decode", 1.0, 2.0, parent="r-s6", **{ATTR_COST_RUB: 7.7}),
        _span("r-s8", "structured.validate", "structured", 2.0, 2.1),
        _span("r-s9", "llm.local-small-8b", "llm", 2.1, 3.0,
              **{ATTR_COST_RUB: 0.5, ATTR_ROUTE: "local", ATTR_LLM_PURPOSE: "repair",
                 ATTR_INPUT_TOKENS: 500, ATTR_OUTPUT_TOKENS: 50}),
        _span("r-s10", "tool.jira.get_issue", "tool", 3.0, 3.2, **{ATTR_COST_RUB: 0.02}),
    ]
    return Trace(trace_id="trace-r", spans=spans)


def _rc(rid, tenant, cls, *, llm=0.0, emb=0.0, rerank=0.0, retries=0.0, gpu=0.0, review=0.0, tools=0.0,
        reviewed=False, correct=None, tokens=0, path="p"):
    layers = {COST_LLM: llm, COST_EMBEDDINGS: emb, COST_RERANK: rerank, COST_RETRIES_REPAIR: retries,
              COST_GPU: gpu, COST_HUMAN_REVIEW: review, COST_TOOLS: tools}
    return RequestCost(rid, tenant, cls, layers, reviewed=reviewed, correct=correct, tokens=tokens, path=path)


@pytest.fixture(scope="module")
def prod_outcomes():
    return SimSystem(production_ready(), seed=0).run(traffic(6000, seed=0))


@pytest.fixture(scope="module")
def staging_outcomes():
    return SimSystem(staging_as_found(), seed=0).run(traffic(6000, seed=0))


@pytest.fixture(scope="module")
def prod_costs(prod_outcomes):
    return ue.request_costs(prod_outcomes)


@pytest.fixture(scope="module")
def staging_costs(staging_outcomes):
    return ue.request_costs(staging_outcomes)


# ================================================================ Задание 1


@pytest.mark.unit
class TestIdle:
    def test_multiplier(self):
        assert ue.idle_multiplier(0.2) == pytest.approx(4.0)
        assert ue.idle_multiplier(0.5) == pytest.approx(1.0)
        assert ue.idle_multiplier(1.0) == 0.0
        assert ue.idle_multiplier(0.8) == pytest.approx(0.25)

    @pytest.mark.parametrize("bad", [0, 0.0, -0.1, 1.01, True, float("nan"), float("inf")])
    def test_multiplier_rejects_bad_utilization(self, bad):
        with pytest.raises(ValueError):
            ue.idle_multiplier(bad)

    def test_gpu_idle_rub(self):
        assert ue.gpu_idle_rub(0.55, 0.2) == pytest.approx(2.2)
        assert ue.gpu_idle_rub(0.0, 0.2) == 0.0
        assert ue.gpu_idle_rub(3.0, 1.0) == 0.0

    @pytest.mark.parametrize("busy", [-0.01, float("nan"), float("inf")])
    def test_gpu_idle_rejects_bad_busy(self, busy):
        with pytest.raises(ValueError):
            ue.gpu_idle_rub(busy, 0.2)


@pytest.mark.unit
class TestFleet:
    def test_split_paid_money(self):
        f = ue.fleet_cost(100, 300.0, 0.2)
        assert f.paid_rub == pytest.approx(30000.0)
        assert f.busy_rub == pytest.approx(6000.0)
        assert f.idle_rub == pytest.approx(24000.0)
        assert f.busy_rub + f.idle_rub == pytest.approx(f.paid_rub)
        assert (f.gpu_hours, f.rub_per_hour, f.utilization) == (100, 300.0, 0.2)

    def test_idle_matches_per_request_formula(self):
        f = ue.fleet_cost(10, 500.0, 0.25)
        assert f.idle_rub == pytest.approx(ue.gpu_idle_rub(f.busy_rub, 0.25))

    def test_full_utilization_has_no_idle(self):
        assert ue.fleet_cost(10, 100.0, 1.0).idle_rub == pytest.approx(0.0)

    @pytest.mark.parametrize("args", [(-1, 100.0, 0.2), (1, 0.0, 0.2), (1, -5.0, 0.2), (1, 100.0, 0.0),
                                      (1, 100.0, 1.5), (float("nan"), 100.0, 0.2)])
    def test_rejects_bad_arguments(self, args):
        with pytest.raises(ValueError):
            ue.fleet_cost(*args)


@pytest.mark.unit
class TestAllocateProportional:
    def test_proportional(self):
        out = ue.allocate_proportional(100.0, {"a": 1, "b": 3})
        assert out["a"] == pytest.approx(25.0)
        assert out["b"] == pytest.approx(75.0)

    def test_sum_is_exact_after_rounding(self):
        out = ue.allocate_proportional(100.0, {"a": 1, "b": 1, "c": 1})
        assert abs(sum(out.values()) - 100.0) < 1e-12
        out = ue.allocate_proportional(10.0, {str(i): float(i) for i in range(1, 8)})
        assert abs(sum(out.values()) - 10.0) < 1e-12

    def test_zero_total_and_zero_weights_inside(self):
        assert ue.allocate_proportional(0.0, {"a": 0, "b": 0}) == {"a": 0.0, "b": 0.0}
        out = ue.allocate_proportional(10.0, {"a": 0, "b": 2})
        assert out["a"] == 0.0 and out["b"] == pytest.approx(10.0)

    def test_order_of_keys_is_kept(self):
        assert list(ue.allocate_proportional(5.0, {"z": 1, "a": 1, "m": 1})) == ["z", "a", "m"]

    @pytest.mark.parametrize("total,weights", [
        (-1.0, {"a": 1}), (1.0, {}), (1.0, {"a": 0, "b": 0}), (1.0, {"a": -1, "b": 2}),
        (1.0, {"a": float("nan")}), (float("inf"), {"a": 1}),
    ])
    def test_invalid_input(self, total, weights):
        with pytest.raises(ValueError):
            ue.allocate_proportional(total, weights)


@pytest.mark.unit
class TestCostFromTrace:
    def test_layers_on_handmade_trace(self):
        rc = ue.cost_from_trace(_handmade_trace(), reviewed=True, correct=True)
        assert set(rc.layers) == set(COST_LAYERS)
        assert rc.layers[COST_LLM] == pytest.approx(2.0)
        assert rc.layers[COST_RETRIES_REPAIR] == pytest.approx(0.5)          # repair
        assert rc.layers[COST_EMBEDDINGS] == pytest.approx(0.24)
        assert rc.layers[COST_RERANK] == pytest.approx(0.34)
        assert rc.layers[COST_TOOLS] == pytest.approx(0.02)
        assert rc.layers[COST_GPU] == pytest.approx(0.5 * 4.0)               # только локальный вызов, u=0.2
        assert rc.layers[COST_HUMAN_REVIEW] == pytest.approx(110.0)
        assert rc.reviewed is True and rc.correct is True

    def test_root_total_and_foreign_spans_are_not_counted(self):
        rc = ue.cost_from_trace(_handmade_trace())
        # 2.0 + 0.5 + 0.24 + 0.34 + 0.02 + 2.0 (idle): ни 99.0 корня, ни 9.9 context, ни 7.7 decode
        assert rc.total == pytest.approx(5.1)
        assert rc.layers[COST_HUMAN_REVIEW] == 0.0 and rc.reviewed is False

    def test_identity_calls_and_tokens(self):
        rc = ue.cost_from_trace(_handmade_trace())
        assert (rc.request_id, rc.tenant, rc.request_class, rc.status) == ("r", "legal", "rag", "ok")
        assert rc.llm_calls == 2
        assert rc.tokens == 1000 + 100 + 500 + 50
        assert rc.path == ""

    @pytest.mark.parametrize("purpose", ["retry", "repair", "fallback", "escalation"])
    def test_hidden_purposes(self, purpose):
        trace = _handmade_trace()
        for s in trace.spans:
            if s.span_id == "r-s6":
                s.attributes[ATTR_LLM_PURPOSE] = purpose
        rc = ue.cost_from_trace(trace)
        assert rc.layers[COST_LLM] == 0.0
        assert rc.layers[COST_RETRIES_REPAIR] == pytest.approx(2.5)

    def test_agent_step_is_direct_cost(self):
        trace = _handmade_trace()
        for s in trace.spans:
            if s.span_id == "r-s6":
                s.attributes[ATTR_LLM_PURPOSE] = "agent_step"
        assert ue.cost_from_trace(trace).layers[COST_LLM] == pytest.approx(2.0)

    def test_utilization_and_review_price_are_parameters(self):
        rc = ue.cost_from_trace(_handmade_trace(), reviewed=True, gpu_utilization=0.5, review_cost_rub=50.0)
        assert rc.layers[COST_GPU] == pytest.approx(0.5)
        assert rc.layers[COST_HUMAN_REVIEW] == 50.0
        with pytest.raises(ValueError):
            ue.cost_from_trace(_handmade_trace(), gpu_utilization=0.0)

    def test_tenant_from_telemetry_key_and_unknown(self):
        trace = _handmade_trace()
        del trace.root.attributes[ATTR_TENANT]
        assert ue.cost_from_trace(trace).tenant == ue.UNKNOWN_TENANT
        trace.root.attributes[ATTR_TENANT] = "support"
        assert ue.cost_from_trace(trace).tenant == "support"

    def test_empty_trace(self):
        with pytest.raises(ValueError):
            ue.cost_from_trace(Trace(trace_id="t", spans=[]))

    def test_missing_cost_attribute_is_zero(self):
        trace = _handmade_trace()
        del trace.spans[3].attributes[ATTR_COST_RUB]
        assert ue.cost_from_trace(trace).layers[COST_EMBEDDINGS] == 0.0

    def test_matches_testkit_cost_on_every_layer(self, prod_outcomes, staging_outcomes):
        for outcomes in (prod_outcomes[:800], staging_outcomes[:800]):
            for o in outcomes:
                rc = ue.cost_from_trace(o.trace, reviewed=o.needs_review and not o.auto_approved)
                for layer in COST_LAYERS:
                    assert rc.layers[layer] == pytest.approx(o.cost.get(layer, 0.0), abs=1e-5), (o.request_id, layer)
                assert rc.llm_calls == o.llm_calls
                assert rc.tokens == o.tokens_in + o.tokens_out

    def test_auto_approved_review_is_not_paid(self):
        system = SimSystem(staging_as_found(), faults=scenario_faults("monday_backlog"), seed=0)
        outs = system.run(traffic(1500, seed=2))
        auto = [o for o in outs if o.auto_approved][:20]
        assert auto, "при завале очереди ответы одобряются по таймеру"
        for o in auto:
            rc = ue.cost_from_trace(o.trace, reviewed=False)
            assert rc.layers[COST_HUMAN_REVIEW] == 0.0
            assert rc.total == pytest.approx(o.cost_rub, abs=1e-5)


# ================================================================ Задание 2


@pytest.mark.unit
class TestRequestPath:
    def test_handmade_signature(self):
        assert ue.request_path(_handmade_trace()) == (
            "cache.lookup > routing > retrieval > rerank > context > llm.cloud-large:answer"
            " > structured.validate > llm.local-small-8b:repair > tool.jira.get_issue"
        )

    def test_reviewed_adds_segment(self):
        assert ue.request_path(_handmade_trace(), reviewed=True).endswith("> tool.jira.get_issue > review")

    def test_repeats_get_plus_but_counts_do_not_matter(self):
        def agent(steps):
            spans = [Span("request", "t", "a-s0", None, 0.0, 10.0, attributes={ATTR_STAGE: "api"})]
            for i in range(steps):
                spans.append(_span(f"a-l{i}", "llm.cloud-large", "llm", 1.0 + i * 0.1, 1.05 + i * 0.1,
                                   parent="a-s0", **{ATTR_LLM_PURPOSE: "agent_step", ATTR_COST_RUB: 1.0}))
                spans.append(_span(f"a-t{i}", "tool.jira.get_issue", "tool", 1.05 + i * 0.1, 1.1 + i * 0.1,
                                   parent="a-s0"))
                spans.append(_span(f"a-g{i}", "agent.step", "agent_step", 1.0 + i * 0.1, 1.1 + i * 0.1,
                                   parent="a-s0"))
            return Trace("t", spans)
        short, long_ = ue.request_path(agent(3)), ue.request_path(agent(40))
        assert short == long_ == "llm.cloud-large:agent_step+ > tool.jira.get_issue+"
        assert ue.request_path(agent(1)) == "llm.cloud-large:agent_step > tool.jira.get_issue"

    def test_order_is_by_start_time_not_list_order(self):
        trace = _handmade_trace()
        trace.spans.reverse()
        assert ue.request_path(trace).startswith("cache.lookup > routing")

    def test_missing_purpose_defaults_to_answer(self):
        trace = _handmade_trace()
        for s in trace.spans:
            s.attributes.pop(ATTR_LLM_PURPOSE, None)
        assert "llm.cloud-large:answer" in ue.request_path(trace)

    def test_on_stand_cache_hit_and_paths_are_never_empty(self, prod_costs):
        assert all(c.path for c in prod_costs)
        assert "cache.lookup" in {c.path for c in prod_costs}

    def test_pagination_loop_is_one_path_regardless_of_step_count(self):
        system = SimSystem(staging_as_found(), faults=[Fault(FAULT_AGENT_PAGINATION_LOOP)], seed=3)
        reqs = [SimRequest(f"ag-{i}", "analytics", "u", REQ_AGENT, "procedures", "internal", "low", 800)
                for i in range(6)]
        outs = system.run(reqs)
        costs = ue.request_costs(outs)
        assert len({o.agent_steps for o in outs}) >= 1
        assert max(c.total for c in costs) > 1000.0           # 500 шагов стоят тысячи рублей
        assert any("tool.jira.search_issues+" in c.path for c in costs)


@pytest.mark.unit
class TestBreakdownAndClasses:
    def test_layer_breakdown(self):
        costs = [_rc("1", "a", "rag", llm=2.0, gpu=1.0), _rc("2", "a", "rag", llm=4.0, review=110.0)]
        lb = ue.layer_breakdown(costs)
        assert lb.n == 2 and set(lb.by_layer) == set(COST_LAYERS)
        assert lb.by_layer[COST_LLM] == 6.0 and lb.mean(COST_LLM) == 3.0
        assert lb.total_rub == pytest.approx(117.0)
        assert lb.mean_total == pytest.approx(58.5)
        assert lb.share(COST_HUMAN_REVIEW) == pytest.approx(110.0 / 117.0)
        assert lb.group_mean(ue.GROUP_HUMAN) == pytest.approx(55.0)
        assert lb.dominant_layer == COST_HUMAN_REVIEW

    def test_empty_breakdown(self):
        lb = ue.layer_breakdown([])
        assert lb.n == 0 and lb.total_rub == 0.0 and lb.mean_total == 0.0 and lb.dominant_layer is None

    def test_cost_by_class(self):
        costs = [_rc(str(i), "a", "rag", llm=float(i)) for i in range(1, 6)]
        costs += [_rc("x", "a", "simple", llm=1.0), _rc("y", "a", "agent", llm=30.0, tools=1.0)]
        res = ue.cost_by_class(costs)
        assert list(res) == ["agent", "rag", "simple"]                 # по убыванию средней стоимости
        assert res["rag"].n == 5 and res["rag"].mean_rub == pytest.approx(3.0)
        assert res["rag"].p95_rub == pytest.approx(4.8)                # линейная интерполяция как numpy
        assert res["agent"].mean_by_layer[COST_TOOLS] == 1.0
        assert set(res["simple"].mean_by_layer) == set(COST_LAYERS)

    def test_empty_classes(self):
        assert ue.cost_by_class([]) == {}

    def test_cost_per_success(self):
        costs = [_rc("1", "a", "rag", llm=2.0, correct=True), _rc("2", "a", "rag", llm=2.0, correct=False),
                 _rc("3", "a", "rag", llm=4.0, correct=None), _rc("4", "a", "rag", llm=2.0, correct=True)]
        assert ue.cost_per_success(costs) == pytest.approx(5.0)         # 10 ₽ / 2 правильных
        assert ue.cost_per_success([]) == 0.0
        assert ue.cost_per_success([_rc("1", "a", "rag", llm=1.0, correct=False)]) == math.inf


@pytest.mark.unit
class TestSharedAndTenants:
    def _costs(self):
        return [
            _rc("1", "legal", "rag", llm=10.0, tokens=100, reviewed=True, review=110.0, emb=0.2),
            _rc("2", "support", "rag", llm=10.0, tokens=300, emb=0.2),
            _rc("3", "support", "simple", llm=2.0, tokens=100),
            _rc("4", "ops", "rag", llm=5.0, tokens=100, emb=0.2),
        ]

    def test_allocate_by_requests_and_tokens(self):
        a = ue.allocate_shared(self._costs(), [SharedCost("queues", 400.0, BASIS_REQUESTS),
                                                SharedCost("vdb", 500.0, BASIS_TOKENS)])
        assert a["support"]["queues"] == pytest.approx(200.0)
        assert a["legal"]["queues"] == pytest.approx(100.0)
        assert a["support"]["vdb"] == pytest.approx(500.0 * 400 / 600)
        assert sum(sum(v.values()) for v in a.values()) == pytest.approx(900.0, abs=1e-9)

    def test_allocate_by_reviews_and_retrievals(self):
        a = ue.allocate_shared(self._costs(), [SharedCost("labeling", 300.0, ue.BASIS_REVIEWS),
                                                SharedCost("vdb", 90.0, ue.BASIS_RETRIEVALS)])
        assert a["legal"]["labeling"] == pytest.approx(300.0)
        assert a["support"]["labeling"] == 0.0 and a["ops"]["labeling"] == 0.0
        assert a["support"]["vdb"] == pytest.approx(30.0)     # один из трёх запросов с retrieval

    def test_direct_rub_basis(self):
        costs = [_rc("1", "a", "rag", llm=3.0, review=110.0), _rc("2", "b", "rag", llm=1.0)]
        a = ue.allocate_shared(costs, [SharedCost("x", 40.0, ue.BASIS_DIRECT_RUB)])
        assert a["a"]["x"] == pytest.approx(30.0) and a["b"]["x"] == pytest.approx(10.0)

    def test_money_does_not_vanish_when_basis_is_empty(self):
        costs = [_rc("1", "a", "rag", llm=1.0), _rc("2", "b", "rag", llm=1.0), _rc("3", "b", "rag", llm=1.0)]
        a = ue.allocate_shared(costs, [SharedCost("labeling", 90.0, BASIS_REVIEWS)])
        assert a["a"]["labeling"] == pytest.approx(30.0) and a["b"]["labeling"] == pytest.approx(60.0)

    def test_shared_validation(self):
        costs = self._costs()
        with pytest.raises(ValueError):
            ue.allocate_shared(costs, [SharedCost("x", -1.0)])
        with pytest.raises(ValueError):
            ue.allocate_shared(costs, [SharedCost("x", 1.0, "by_mood")])
        with pytest.raises(ValueError):
            ue.allocate_shared(costs, [SharedCost("x", 1.0), SharedCost("x", 2.0)])
        with pytest.raises(ValueError):
            ue.allocate_shared([], [SharedCost("x", 1.0)])
        assert ue.allocate_shared([], []) == {}

    def test_all_tenants_and_names_present(self):
        a = ue.allocate_shared(self._costs(), [SharedCost("labeling", 10.0, BASIS_REVIEWS)])
        assert set(a) == {"legal", "support", "ops"}
        assert all(set(v) == {"labeling"} for v in a.values())

    def test_tenant_report(self):
        report = ue.tenant_report(self._costs(), [SharedCost("queues", 400.0, BASIS_REQUESTS)])
        assert [t.tenant for t in report] == ["legal", "support", "ops"]       # по убыванию total_rub
        legal = report[0]
        assert legal.requests == 1 and legal.review_rate == 1.0
        assert legal.layers_rub == pytest.approx(120.2)
        assert legal.shared_rub == pytest.approx(100.0) and legal.shared_by_name == {"queues": pytest.approx(100.0)}
        assert legal.total_rub == pytest.approx(220.2) and legal.mean_rub == pytest.approx(220.2)
        assert legal.by_layer[COST_HUMAN_REVIEW] == 110.0
        support = report[1]
        assert support.requests == 2 and support.review_rate == 0.0
        assert support.mean_rub == pytest.approx((10.2 + 2.0 + 200.0) / 2)
        assert sum(t.share for t in report) == pytest.approx(1.0)
        assert sum(t.total_rub for t in report) == pytest.approx(120.2 + 10.2 + 2.0 + 5.2 + 400.0)

    def test_tenant_report_without_shared(self):
        report = ue.tenant_report(self._costs())
        assert all(t.shared_rub == 0.0 and t.shared_by_name == {} for t in report)
        assert sum(t.total_rub for t in report) == pytest.approx(sum(c.total for c in self._costs()))

    def test_tenant_order_ties_by_name(self):
        costs = [_rc("1", "b", "rag", llm=1.0), _rc("2", "a", "rag", llm=1.0)]
        assert [t.tenant for t in ue.tenant_report(costs)] == ["a", "b"]


@pytest.mark.unit
class TestExpensivePaths:
    def _costs(self):
        return [
            _rc("1", "a", "rag", llm=1.0, path="cheap"), _rc("2", "a", "rag", llm=1.0, path="cheap"),
            _rc("3", "a", "rag", llm=1.0, path="cheap"), _rc("4", "a", "rag", llm=1.0, path="cheap"),
            _rc("5", "a", "rag", llm=2.0, review=110.0, path="review"),
            _rc("6", "a", "rag", llm=3.0, review=110.0, path="review"),
            _rc("7", "a", "agent", llm=50.0, tools=5.0, path="loop"),
        ]

    def test_ranking_by_total(self):
        res = ue.expensive_paths(self._costs(), top=2)
        assert [p.path for p in res] == ["review", "loop"]
        review = res[0]
        assert review.requests == 2 and review.total_rub == pytest.approx(225.0)
        assert review.mean_rub == pytest.approx(112.5)
        assert review.dominant_layer == COST_HUMAN_REVIEW
        assert review.example_request_id == "6"
        assert review.share == pytest.approx(225.0 / 284.0)
        assert res[1].dominant_layer == COST_LLM and res[1].example_request_id == "7"

    def test_ranking_by_mean_and_min_requests(self):
        res = ue.expensive_paths(self._costs(), rank_by=ue.RANK_MEAN)
        assert [p.path for p in res] == ["review", "loop", "cheap"]
        res = ue.expensive_paths(self._costs(), rank_by=ue.RANK_MEAN, min_requests=2)
        assert [p.path for p in res] == ["review", "cheap"]
        assert res[0].share == pytest.approx(225.0 / 284.0)      # доля считается от всех запросов

    def test_validation(self):
        for kwargs in ({"top": 0}, {"min_requests": 0}, {"rank_by": "median"}):
            with pytest.raises(ValueError):
                ue.expensive_paths(self._costs(), **kwargs)

    def test_ties_break_by_path_and_empty_input(self):
        costs = [_rc("1", "a", "rag", llm=1.0, path="b"), _rc("2", "a", "rag", llm=1.0, path="a")]
        assert [p.path for p in ue.expensive_paths(costs)] == ["a", "b"]
        assert ue.expensive_paths([]) == []


# ================================================================ История урока на стенде


@pytest.mark.unit
class TestRequestCostsOnStand:
    def test_trace_and_outcome_paths_agree(self, prod_outcomes, prod_costs):
        for o, c in zip(prod_outcomes[:500], prod_costs[:500]):
            ref = ue.cost_from_outcome(o)
            assert c.request_id == ref.request_id and c.tenant == ref.tenant
            assert c.total == pytest.approx(ref.total, abs=1e-5)
            assert c.correct == ref.correct

    def test_production_answer_costs_about_ten_rubles(self, prod_costs):
        lb = ue.layer_breakdown(prod_costs)
        assert lb.mean_total == pytest.approx(9.84, abs=0.35)
        assert lb.mean(COST_LLM) == pytest.approx(2.66, abs=0.25)
        assert lb.mean(COST_EMBEDDINGS) + lb.mean(COST_RERANK) == pytest.approx(0.38, abs=0.05)
        assert lb.mean(COST_RETRIES_REPAIR) == pytest.approx(0.29, abs=0.06)
        assert lb.mean(COST_GPU) == pytest.approx(2.20, abs=0.25)
        assert lb.mean(COST_HUMAN_REVIEW) == pytest.approx(4.30, abs=0.4)
        assert lb.mean(COST_TOOLS) < 0.03
        # LLM — лишь около четверти стоимости; человек — самый большой слой
        assert lb.share(COST_LLM) < 0.30
        assert lb.dominant_layer == COST_HUMAN_REVIEW

    def test_staging_is_three_times_more_expensive_because_of_review(self, prod_costs, staging_costs):
        prod, stag = ue.layer_breakdown(prod_costs), ue.layer_breakdown(staging_costs)
        assert stag.mean_total == pytest.approx(34.0, abs=2.0)
        assert stag.mean_total > 3 * prod.mean_total
        delta = ue.layer_delta(prod, stag)
        assert max(delta, key=lambda k: delta[k][2]) == COST_HUMAN_REVIEW
        assert delta[COST_HUMAN_REVIEW][2] > 20.0
        assert abs(delta[COST_LLM][2]) < 1.0
        assert sum(1 for c in staging_costs if c.reviewed) / len(staging_costs) > 0.2

    def test_cost_depends_on_class(self, prod_costs):
        by_class = ue.cost_by_class(prod_costs)
        assert list(by_class)[0] in ("agent", "multi_hop")
        assert by_class["simple"].mean_rub < 3.5
        assert by_class["multi_hop"].mean_rub > 4 * by_class["simple"].mean_rub
        assert by_class["multi_hop"].p95_rub > by_class["multi_hop"].mean_rub

    def test_tenant_report_on_stand_with_shared_costs(self, prod_costs):
        shared = [SharedCost("vector_db", 6000.0, ue.BASIS_RETRIEVALS), SharedCost("labeling", 3000.0, BASIS_REVIEWS)]
        report = ue.tenant_report(prod_costs, shared)
        assert {t.tenant for t in report} == {"legal", "support", "analytics", "operations"}
        assert sum(t.shared_rub for t in report) == pytest.approx(9000.0)
        own = sum(c.total for c in prod_costs)
        assert sum(t.total_rub for t in report) == pytest.approx(own + 9000.0)
        legal = next(t for t in report if t.tenant == "legal")
        support = next(t for t in report if t.tenant == "support")
        assert legal.mean_rub > support.mean_rub          # legal: локальные модели и высокий риск

    def test_expensive_paths_on_stand(self, prod_costs, staging_costs):
        prod_top = ue.expensive_paths(prod_costs, top=5)
        assert sum(p.share for p in prod_top) < 1.0
        review_share = sum(p.share for p in ue.expensive_paths(prod_costs, top=50) if p.path.endswith("review"))
        assert review_share == pytest.approx(0.43, abs=0.06)
        stag_review = sum(p.share for p in ue.expensive_paths(staging_costs, top=50) if p.path.endswith("review"))
        assert stag_review > 0.75
        top_mean = ue.expensive_paths(prod_costs, top=1, rank_by=ue.RANK_MEAN, min_requests=20)[0]
        assert top_mean.path.endswith("review") and top_mean.mean_rub > 100.0

    def test_cost_per_success_is_higher_than_cost_per_answer(self, prod_costs):
        mean = ue.layer_breakdown(prod_costs).mean_total
        per_success = ue.cost_per_success(prod_costs)
        assert mean < per_success < mean * 1.25
