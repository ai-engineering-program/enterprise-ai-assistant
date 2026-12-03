from __future__ import annotations

import dataclasses
import math

import pytest

from app.production.assembly import (
    Assembly,
    Budgets,
    ModelsSettings,
    RetryPolicy,
    Settings,
    Timeouts,
)
from app.production.contracts import (
    DATA_PERSONAL,
    DEFAULT_CONTRACTS,
    LAYER_CONTEXT,
    LAYER_GENERATION,
    LAYER_RETRIEVAL,
    LAYER_ROUTING,
    RISK_HIGH,
    RISK_LOW,
    ContractGuard,
    LayerOutput,
    RequestContext,
)
from app.production.pipeline import (
    DEFAULT_MODELS,
    ENVELOPE_AUTO,
    ENVELOPE_REVIEW,
    ERR_INVALID,
    ERR_PROVIDER,
    KIND_ANSWER,
    KIND_REPAIR,
    LIMIT_BUDGET,
    LIMIT_REQUESTED,
    LIMIT_WINDOW,
    REASON_EXTERNAL,
    REASON_SCHEMA,
    REASON_UNKNOWN,
    REASON_WINDOW,
    REPAIR_ERRORS_ONLY,
    REPAIR_FULL_CONTEXT,
    SEAM_CONTEXT_LLM,
    SEAM_RAG_CONTEXT,
    SEAM_ROUTING_STRUCTURED,
    SEAM_STRUCTURED_RELIABILITY,
    SEAMS,
    STATUS_BUDGET,
    STATUS_ERROR,
    STATUS_INVALID,
    STATUS_NO_MODEL,
    STATUS_OK,
    STATUS_REJECTED,
    STATUS_TIMEOUT,
    BuiltContext,
    Generation,
    ModelCaps,
    NoCompatibleModel,
    OutputSchema,
    Passage,
    PipelineParams,
    ProviderError,
    QueryPipeline,
    QueryRequest,
    RoutingDecision,
    build_envelope,
    estimate_tokens,
    first_call_size,
    incompatibility,
    negotiate_model,
    normalize_passages,
    plan_tokens,
    repair_call_size,
    seam_loss_report,
    single_owner_contracts,
    validate_output,
)
from app.production.testkit import (
    REQ_BATCH,
    default_golden_set,
    production_ready,
    staging_as_found,
    traffic,
)
from app.reliability.vtime import ManualClock

STRONG = DEFAULT_MODELS["strong-default"]
MID = DEFAULT_MODELS["mid-domestic"]
SMALL = DEFAULT_MODELS["small-local"]
MODELS = (STRONG, MID, SMALL)
STRICT = OutputSchema("answer_v1", tokens=150, strict=True)
LOOSE = OutputSchema("answer_v1", tokens=150, strict=False)
PARAMS = PipelineParams()
GOOD = '{"answer": "ok", "confidence": 0.9}'
BAD = '{"answer": "ok"'


def nego(preferred, schema=STRICT, **kw):
    kw.setdefault("external_ok", True)
    kw.setdefault("prompt_tokens", 1000)
    kw.setdefault("answer_tokens", 300)
    return negotiate_model(preferred, MODELS, schema, **kw)


# ============================================================================ упражнение 1: стыки

@pytest.mark.unit
class TestIncompatibility:
    def kw(self, **over):
        base = dict(external_ok=True, prompt_tokens=1000, answer_tokens=300)
        base.update(over)
        return base

    def test_compatible_model_has_no_reasons(self):
        assert incompatibility(MID, STRICT, **self.kw()) == ()

    def test_small_model_cannot_hold_strict_schema(self):
        assert incompatibility(SMALL, STRICT, **self.kw()) == (REASON_SCHEMA,)

    def test_loose_schema_fits_small_model(self):
        assert incompatibility(SMALL, LOOSE, **self.kw()) == ()

    def test_schema_blind_routing_ignores_schema(self):
        assert incompatibility(SMALL, STRICT, **self.kw(schema_aware=False)) == ()

    def test_cloud_model_is_forbidden_without_external(self):
        assert incompatibility(STRONG, STRICT, **self.kw(external_ok=False)) == (REASON_EXTERNAL,)
        assert incompatibility(SMALL, LOOSE, **self.kw(external_ok=False)) == ()

    def test_window_counts_prompt_plus_answer(self):
        assert incompatibility(SMALL, LOOSE, **self.kw(prompt_tokens=7892)) == ()
        assert incompatibility(SMALL, LOOSE, **self.kw(prompt_tokens=7893)) == (REASON_WINDOW,)

    def test_reasons_come_in_fixed_order(self):
        reasons = incompatibility(SMALL, STRICT, **self.kw(prompt_tokens=9000))
        assert reasons == (REASON_SCHEMA, REASON_WINDOW)
        reasons = incompatibility(MID, STRICT, **self.kw(external_ok=False, prompt_tokens=20000))
        assert reasons == (REASON_EXTERNAL, REASON_WINDOW)


@pytest.mark.unit
class TestNegotiateModel:
    def test_compatible_choice_is_kept_even_if_not_cheapest(self):
        n = nego("strong-default")
        assert n.chosen is STRONG
        assert n.changed is False
        assert n.requested == "strong-default"
        assert n.reasons == ()

    def test_small_model_is_replaced_for_strict_schema(self):
        n = nego("small-local")
        assert n.chosen is MID
        assert n.changed is True
        assert n.requested == "small-local"
        assert n.reasons == (REASON_SCHEMA,)

    def test_loose_schema_keeps_small_model(self):
        n = nego("small-local", LOOSE)
        assert n.chosen is SMALL and n.changed is False

    def test_schema_blind_mode_reproduces_staging(self):
        n = nego("small-local", schema_aware=False)
        assert n.chosen is SMALL and n.changed is False

    def test_window_forces_a_bigger_model(self):
        n = nego("small-local", LOOSE, prompt_tokens=12000)
        assert n.chosen is MID
        assert n.reasons == (REASON_WINDOW,)

    def test_unknown_model_falls_back_to_cheapest_compatible(self):
        n = nego("gpt-unknown")
        assert n.chosen is MID
        assert n.changed is True
        assert n.reasons == (REASON_UNKNOWN,)

    def test_tie_is_broken_by_name(self):
        a = ModelCaps("zeta", 16000, True, False, 0.5)
        b = ModelCaps("alpha", 16000, True, False, 0.5)
        n = negotiate_model("small-local", (a, b, SMALL), STRICT, external_ok=True, prompt_tokens=100, answer_tokens=100)
        assert n.chosen is b

    def test_local_only_tenant_with_strict_schema_is_rejected(self):
        with pytest.raises(NoCompatibleModel) as info:
            nego("small-local", external_ok=False)
        assert info.value.layer == LAYER_ROUTING
        assert info.value.rule == "bad_output"
        assert "small-local: no_strict_json" in info.value.detail
        assert "strong-default: external_forbidden" in info.value.detail

    def test_local_only_tenant_with_loose_schema_stays_local(self):
        n = nego("strong-default", LOOSE, external_ok=False)
        assert n.chosen is SMALL
        assert n.changed is True
        assert n.reasons == (REASON_EXTERNAL,)

    def test_detail_lists_models_in_registry_order(self):
        with pytest.raises(NoCompatibleModel) as info:
            nego("small-local", external_ok=False, prompt_tokens=40000)
        parts = [p.split(":")[0] for p in info.value.detail.split("; ")]
        assert parts == ["strong-default", "mid-domestic", "small-local"]
        assert info.value.detail.endswith("small-local: no_strict_json,context_window")


@pytest.mark.unit
class TestNormalizePassages:
    def test_aliases_are_unified(self):
        got = normalize_passages(
            [
                {"id": "a", "content": "alpha text", "score": 0.8, "source": "confluence", "tokens": 12},
                {"doc_id": "b", "text": "beta", "relevance": 0.5, "tokens": 5},
            ]
        )
        assert got == (
            Passage("a", "alpha text", 12, 0.8, "confluence"),
            Passage("b", "beta", 5, 0.5, "unknown"),
        )

    def test_broken_items_are_dropped(self):
        got = normalize_passages(
            [
                {"content": "no id", "score": 1.0},
                {"id": "x", "content": "   ", "score": 1.0},
                {"id": "y"},
                "строка",
                None,
                {"id": "ok", "content": "fine", "score": 0.3},
            ]
        )
        assert [p.doc_id for p in got] == ["ok"]

    def test_missing_tokens_are_estimated(self):
        got = normalize_passages([{"id": "a", "content": "x" * 40, "score": 0.5}])
        assert got[0].tokens == estimate_tokens("x" * 40) == 10
        for bad in (0, -5, 2.5, True, "7", None):
            p = normalize_passages([{"id": "a", "content": "x" * 8, "score": 0.5, "tokens": bad}])[0]
            assert p.tokens == 2

    def test_relevance_is_clamped_and_nan_is_zero(self):
        got = {p.doc_id: p.relevance for p in normalize_passages(
            [
                {"id": "hi", "content": "t", "score": 7},
                {"id": "lo", "content": "t", "score": -1},
                {"id": "nan", "content": "t", "score": math.nan},
                {"id": "str", "content": "t", "score": "0.9"},
                {"id": "none", "content": "t"},
            ]
        )}
        assert got == {"hi": 1.0, "lo": 0.0, "nan": 0.0, "str": 0.0, "none": 0.0}

    def test_source_weights_are_applied_and_unknown_source_is_neutral(self):
        got = normalize_passages(
            [
                {"id": "s", "content": "t", "score": 0.9, "source": "slack"},
                {"id": "c", "content": "t", "score": 0.6, "source": "confluence"},
                {"id": "u", "content": "t", "score": 0.4, "source": "jira"},
            ],
            {"slack": 0.3, "confluence": 1.0},
        )
        assert [(p.doc_id, round(p.relevance, 3)) for p in got] == [("c", 0.6), ("u", 0.4), ("s", 0.27)]

    def test_duplicates_keep_the_best_variant(self):
        got = normalize_passages(
            [
                {"id": "d", "content": "first", "score": 0.5},
                {"id": "d", "content": "second", "score": 0.7},
                {"id": "d", "content": "third", "score": 0.7},
            ]
        )
        assert len(got) == 1 and got[0].text == "second"

    def test_order_is_relevance_then_doc_id(self):
        got = normalize_passages(
            [
                {"id": "b", "content": "t", "score": 0.5},
                {"id": "a", "content": "t", "score": 0.5},
                {"id": "z", "content": "t", "score": 0.9},
            ]
        )
        assert [p.doc_id for p in got] == ["z", "a", "b"]

    def test_passage_objects_pass_through_with_weights(self):
        src = Passage("p", "text", 9, 1.0, "slack")
        got = normalize_passages([src], {"slack": 0.5})
        assert got == (Passage("p", "text", 9, 0.5, "slack"),)
        assert src.relevance == 1.0

    def test_empty_input(self):
        assert normalize_passages([]) == ()


def plan(model=SMALL, *, left=6000, requested=5000, repairs=2, params=PARAMS, schema=STRICT, q=40):
    return plan_tokens(
        model, schema, tokens_left=left, question_tokens=q, requested_context_tokens=requested, repairs=repairs, params=params
    )


@pytest.mark.unit
class TestPlanTokens:
    def test_call_sizes_are_consistent_with_helpers(self):
        assert first_call_size(PARAMS, STRICT, 40, 1000).total == 400 + 150 + 40 + 1000 + 300
        assert repair_call_size(PARAMS, STRICT, 40, 1000).prompt == 400 + 150 + 300 + 80
        full = dataclasses.replace(PARAMS, repair_mode=REPAIR_FULL_CONTEXT)
        assert repair_call_size(full, STRICT, 40, 1000).prompt == 400 + 150 + 300 + 80 + 40 + 1000

    def test_errors_only_repair_leaves_room_for_context(self):
        p = plan()
        assert p.context_tokens == 2650
        assert p.limit_by == LIMIT_BUDGET
        assert p.feasible is True
        assert p.repairs == 2
        assert p.first.total == 890 + 2650
        assert p.repair.total == 1230
        assert p.total_tokens == 6000

    def test_full_context_repair_shrinks_context_threefold(self):
        full = dataclasses.replace(PARAMS, repair_mode=REPAIR_FULL_CONTEXT)
        p = plan(params=full)
        assert p.context_tokens == 856
        assert p.total_tokens == 5998
        assert p.limit_by == LIMIT_BUDGET
        # прежний staging-бюджет контекста 2200 с таким repair не помещается даже один раз
        over = first_call_size(full, STRICT, 40, 2200).total + 2 * repair_call_size(full, STRICT, 40, 2200).total
        assert over > 6000

    def test_requested_context_is_a_limit_too(self):
        p = plan(requested=900)
        assert p.context_tokens == 900
        assert p.limit_by == LIMIT_REQUESTED
        assert p.total_tokens == 890 + 900 + 2 * 1230

    def test_without_repairs_there_is_no_repair_call(self):
        p = plan(repairs=0, requested=5000)
        assert p.repair is None
        assert p.context_tokens == 5000 and p.limit_by == LIMIT_REQUESTED
        assert p.total_tokens == p.first.total == 890 + 5000
        assert plan(repairs=0, requested=9000).context_tokens == 5110

    def test_window_can_be_the_limit(self):
        tiny = ModelCaps("tiny", 4096, True, True, 0.01)
        p = plan(tiny, left=20000, repairs=0)
        assert p.context_tokens == 4096 - 890
        assert p.limit_by == LIMIT_WINDOW

    def test_window_applies_to_repair_calls_in_full_mode(self):
        full = dataclasses.replace(PARAMS, repair_mode=REPAIR_FULL_CONTEXT)
        tiny = ModelCaps("tiny", 3000, True, True, 0.01)
        p = plan(tiny, left=50000, repairs=1, params=full)
        assert p.context_tokens == 3000 - 1270
        assert p.limit_by == LIMIT_WINDOW

    def test_not_feasible_when_even_empty_context_does_not_fit(self):
        p = plan(left=1000)
        assert p.feasible is False
        assert p.context_tokens == 0
        assert p.first.total == 890

    def test_not_feasible_when_context_is_too_small_to_help(self):
        p = plan(left=890 + 100 + 2 * 1230)
        assert p.context_tokens == 100
        assert p.feasible is False

    def test_small_requested_context_is_feasible(self):
        p = plan(requested=50)
        assert p.context_tokens == 50 and p.feasible is True
        p0 = plan(requested=0)
        assert p0.context_tokens == 0 and p0.feasible is True and p0.limit_by == LIMIT_REQUESTED

    @pytest.mark.parametrize("mode", [REPAIR_ERRORS_ONLY, REPAIR_FULL_CONTEXT])
    @pytest.mark.parametrize("repairs", [0, 1, 3])
    @pytest.mark.parametrize("left", [3000, 6000, 12000])
    def test_plan_is_the_largest_context_that_fits(self, mode, repairs, left):
        params = dataclasses.replace(PARAMS, repair_mode=mode)
        p = plan(left=left, repairs=repairs, params=params, requested=20000)
        c = p.context_tokens
        if p.feasible:
            assert p.total_tokens <= left
            assert p.first.total <= SMALL.context_tokens

        def worst(ctx_tokens):
            first = first_call_size(params, STRICT, 40, ctx_tokens).total
            rep = repair_call_size(params, STRICT, 40, ctx_tokens)
            return first + repairs * rep.total, max(first, rep.total if repairs else 0)

        if c > 0 or p.feasible:
            total, widest = worst(c + 1)
            assert total > left or widest > SMALL.context_tokens


# ============================================================================ упражнение 2: конвейер

@pytest.mark.unit
class TestOwnerContractsAndEnvelope:
    def test_single_owner_removes_all_retries(self):
        assert DEFAULT_CONTRACTS[LAYER_GENERATION].max_retries == 2
        owned = single_owner_contracts(DEFAULT_CONTRACTS)
        assert set(owned) == set(DEFAULT_CONTRACTS)
        assert all(c.max_retries == 0 for c in owned.values())
        assert owned[LAYER_GENERATION].needs_tokens is True
        assert DEFAULT_CONTRACTS[LAYER_GENERATION].max_retries == 2   # исходная таблица не тронута

    def ctx(self, risk=RISK_LOW):
        return RequestContext(
            trace_id="t-1", tenant="support", user="u", config_version="cfg", started_at=0.0, deadline_at=30.0,
            tokens_budget=6000, money_budget_rub=8.0, risk=risk,
        )

    def test_envelope_auto(self):
        env = build_envelope(Generation(GOOD, 0.9), self.ctx(), PARAMS)
        assert (env.status, env.reason, env.trace_id, env.answer, env.confidence) == (ENVELOPE_AUTO, "", "t-1", GOOD, 0.9)

    def test_envelope_low_confidence(self):
        env = build_envelope(Generation(GOOD, 0.3), self.ctx(), PARAMS)
        assert (env.status, env.reason) == (ENVELOPE_REVIEW, "low_confidence")
        assert build_envelope(Generation(GOOD, 0.47), self.ctx(), PARAMS).status == ENVELOPE_AUTO

    def test_risk_beats_confidence(self):
        env = build_envelope(Generation(GOOD, 0.99), self.ctx(RISK_HIGH), PARAMS)
        assert (env.status, env.reason) == (ENVELOPE_REVIEW, "risk")
        env = build_envelope(Generation(GOOD, 0.1), self.ctx(RISK_HIGH), PARAMS)
        assert env.reason == "risk"


# --- заглушки слоёв: детерминированные, время двигают сами ----------------------------------------------------------------
class Routing:
    name = LAYER_ROUTING

    def __init__(self, clock, model="strong-default", latency=0.05):
        self.clock, self.model, self.latency = clock, model, latency
        self.calls = 0

    def handle(self, ctx, payload):
        self.calls += 1
        self.clock.advance(self.latency)
        return LayerOutput(RoutingDecision(self.model), config_version=ctx.config_version)


RAW = [
    {"id": "kb-1", "content": "а" * 1200, "score": 0.9, "source": "confluence"},       # 300 токенов
    {"id": "kb-2", "content": "б" * 1200, "score": 0.8, "source": "jira"},             # 300
    {"id": "sl-1", "content": "в" * 1200, "score": 0.95, "source": "slack"},           # 300, вес 0.3 -> 0.285
]


class Retrieval:
    name = LAYER_RETRIEVAL

    def __init__(self, clock, raw=None, latency=0.2):
        self.clock, self.raw, self.latency = clock, RAW if raw is None else raw, latency
        self.seen = None

    def handle(self, ctx, payload):
        self.clock.advance(self.latency)
        self.seen = payload
        return LayerOutput(list(self.raw), config_version=ctx.config_version)


class Context:
    name = LAYER_CONTEXT

    def __init__(self, clock, *, overshoot=0, version=None):
        self.clock, self.overshoot, self.version = clock, overshoot, version
        self.calls = 0
        self.last = None

    def handle(self, ctx, payload):
        self.calls += 1
        self.last = payload
        used, ids, parts = 0, [], []
        for p in payload.passages:
            if used + p.tokens > payload.budget_tokens:
                break
            used += p.tokens
            ids.append(p.doc_id)
            parts.append(p.text[:20])
        self.clock.advance(0.01)
        built = BuiltContext(" | ".join(parts), used + self.overshoot, tuple(ids))
        return LayerOutput(built, config_version=self.version or ctx.config_version)


class Generation_:
    """Скриптованная генерация: элементы сценария - текст ответа или исключение."""

    name = LAYER_GENERATION

    def __init__(self, clock, script=(GOOD,), *, latency=1.0, extra_tokens=0, retries=0, external=None, confidence=0.9):
        self.clock, self.script, self.latency = clock, list(script), latency
        self.extra_tokens, self.retries, self.external, self.confidence = extra_tokens, retries, external, confidence
        self.requests = []

    @property
    def calls(self):
        return len(self.requests)

    def handle(self, ctx, payload):
        self.requests.append(payload)
        step = self.script[min(len(self.requests), len(self.script)) - 1]
        self.clock.advance(self.latency)
        if isinstance(step, Exception):
            raise step
        external = (not DEFAULT_MODELS[payload.model].local) if self.external is None else self.external
        tokens = payload.prompt_tokens + payload.answer_tokens + (self.extra_tokens if len(self.requests) == 1 else 0)
        return LayerOutput(
            Generation(step, self.confidence),
            tokens_used=tokens,
            cost_rub=tokens * 0.0005,
            external_call=external,
            retries=self.retries,
            config_version=ctx.config_version,
        )


def build(
    *,
    model="strong-default",
    script=(GOOD,),
    attempts=3,
    tokens=6000,
    api_s=30.0,
    schema=STRICT,
    params=PARAMS,
    with_retrieval=True,
    external_allowed=True,
    **gen_kw,
):
    clock = ManualClock(100.0)
    layers = {
        LAYER_ROUTING: Routing(clock, model),
        LAYER_CONTEXT: Context(clock, **gen_kw.pop("context_kw", {})),
        LAYER_GENERATION: Generation_(clock, script, **gen_kw),
    }
    if with_retrieval:
        layers[LAYER_RETRIEVAL] = Retrieval(clock)
    settings = Settings(
        profile="prod",
        version="cfg-test",
        external_allowed=external_allowed,
        timeouts=Timeouts(api_s=api_s, routing_s=2.0, retrieval_s=5.0, llm_s=20.0, agent_step_s=25.0),
        budgets=Budgets(tokens=tokens, money_rub=8.0, agent_tokens=3000, agent_money_rub=4.0),
        retries={LAYER_GENERATION: RetryPolicy(attempts, "request")},
        flags={"rag": with_retrieval},
        models=ModelsSettings("strong-default", "mid-domestic", "small-local"),
        max_concurrent=64,
        trace_sample_rate=0.1,
    )
    contracts = {n: DEFAULT_CONTRACTS[n] for n in layers}
    assembly = Assembly("prod", settings, layers, contracts, ContractGuard(clock, contracts))
    pipeline = QueryPipeline(assembly, MODELS, schema, clock=clock, params=params)
    return pipeline, layers


def request(**over):
    base = dict(request_id="req-1", question="Какой лимит по карте?", tenant="support", user="u-7", question_tokens=40)
    base.update(over)
    return QueryRequest(**base)


@pytest.mark.unit
class TestQueryPipeline:
    def test_happy_path(self):
        pipe, layers = build()
        res = pipe.run(request())
        assert res.status == STATUS_OK
        assert res.stages == (LAYER_ROUTING, LAYER_RETRIEVAL, LAYER_CONTEXT, LAYER_GENERATION)
        assert res.model == "strong-default" and res.attempts == 1
        assert res.error_rule == "" and res.answer == GOOD
        assert res.envelope.status == ENVELOPE_AUTO and res.envelope.trace_id == "req-1"
        gen = layers[LAYER_GENERATION]
        (sent,) = gen.requests
        assert sent.kind == KIND_ANSWER and sent.model == "strong-default"
        assert sent.prompt_tokens == 400 + 150 + 40 + 900
        assert res.tokens_spent == sent.prompt_tokens + sent.answer_tokens == 1790
        assert res.cost_rub == pytest.approx(1790 * 0.0005)
        assert pipe.guard.violations == []

    def test_retrieval_output_is_normalized_before_context(self):
        pipe, layers = build()
        pipe.run(request())
        seen = layers[LAYER_CONTEXT].last
        assert [p.doc_id for p in seen.passages] == ["kb-1", "kb-2", "sl-1"]     # Slack с весом 0.3 ушёл вниз
        assert all(isinstance(p, Passage) for p in seen.passages)
        assert seen.budget_tokens >= 900
        assert layers[LAYER_RETRIEVAL].seen.request_id == "req-1"

    def test_without_retrieval_layer_context_is_empty(self):
        pipe, layers = build(with_retrieval=False)
        res = pipe.run(request())
        assert res.status == STATUS_OK
        assert res.stages == (LAYER_ROUTING, LAYER_CONTEXT, LAYER_GENERATION)
        assert layers[LAYER_CONTEXT].last.passages == ()

    def test_routing_choice_is_negotiated_with_the_schema(self):
        pipe, layers = build(model="small-local")
        res = pipe.run(request())
        assert res.status == STATUS_OK
        assert res.model == "mid-domestic"
        assert res.negotiation.changed and res.negotiation.reasons == (REASON_SCHEMA,)
        assert layers[LAYER_GENERATION].requests[0].model == "mid-domestic"

    def test_schema_blind_pipeline_sends_the_request_to_the_small_model(self):
        blind = dataclasses.replace(PARAMS, schema_aware=False)
        pipe, layers = build(model="small-local", params=blind)
        res = pipe.run(request())
        assert res.model == "small-local" and res.negotiation.changed is False

    def test_local_only_tenant_with_strict_schema_is_stopped_before_generation(self):
        pipe, layers = build(model="small-local")
        res = pipe.run(request(tenant="legal", data_class=DATA_PERSONAL, risk=RISK_HIGH))
        assert res.status == STATUS_NO_MODEL
        assert res.error_rule == "bad_output"
        assert "small-local: no_strict_json" in res.error_detail
        assert layers[LAYER_GENERATION].calls == 0 and layers[LAYER_CONTEXT].calls == 0
        assert res.stages == (LAYER_ROUTING, LAYER_RETRIEVAL)

    def test_local_only_tenant_with_loose_schema_gets_the_local_model(self):
        pipe, layers = build(model="strong-default", schema=LOOSE)
        res = pipe.run(request(tenant="legal", data_class=DATA_PERSONAL, risk=RISK_HIGH))
        assert res.status == STATUS_OK and res.model == "small-local"
        assert res.envelope.status == ENVELOPE_REVIEW and res.envelope.reason == "risk"

    def test_external_call_against_policy_is_rejected_by_the_guard(self):
        pipe, layers = build(model="small-local", schema=LOOSE, external=True)
        res = pipe.run(request(tenant="legal", data_class=DATA_PERSONAL))
        assert res.status == STATUS_REJECTED
        assert res.error_rule == "data_policy"
        assert pipe.guard.counts_by_rule() == {"data_policy": 1}

    def test_invalid_json_is_repaired_with_errors_only(self):
        pipe, layers = build(script=(BAD, GOOD))
        res = pipe.run(request())
        assert res.status == STATUS_OK and res.attempts == 2
        first, second = layers[LAYER_GENERATION].requests
        assert (first.kind, second.kind) == (KIND_ANSWER, KIND_REPAIR)
        assert second.previous == BAD and second.errors == ("invalid_json",)
        assert second.prompt_tokens == repair_call_size(PARAMS, STRICT, 40, 900).prompt == 930
        assert res.tokens_spent == (1490 + 300) + (930 + 300)

    def test_missing_field_is_reported_to_repair(self):
        pipe, layers = build(script=('{"confidence": 0.9}', GOOD))
        res = pipe.run(request())
        assert res.status == STATUS_OK
        assert layers[LAYER_GENERATION].requests[1].errors == ("missing:answer",)

    def test_full_context_repair_is_bigger_and_shrinks_the_plan(self):
        full = dataclasses.replace(PARAMS, repair_mode=REPAIR_FULL_CONTEXT)
        pipe, layers = build(script=(BAD, GOOD), params=full, tokens=4100)
        res = pipe.run(request())
        # бюджет 4100: 890 + c + 2 * (1270 + c) <= 4100  =>  c <= 223, а retrieval нашёл 900 токенов
        assert res.plan.context_tokens == 223 and res.plan.limit_by == LIMIT_BUDGET
        assert res.status == STATUS_OK
        assert res.tokens_spent <= 4100
        assert layers[LAYER_CONTEXT].last.budget_tokens == 223
        # документы по 300 токенов в 223 не помещаются: context engine вернул пустой контекст
        assert layers[LAYER_GENERATION].requests[1].prompt_tokens == 400 + 150 + 300 + 80 + 40

    def test_repair_is_skipped_when_the_budget_is_already_spent(self):
        pipe, layers = build(script=(BAD, GOOD), extra_tokens=3500)
        res = pipe.run(request())
        assert res.status == STATUS_INVALID
        assert res.error_rule == ERR_INVALID
        assert res.attempts == 1 and layers[LAYER_GENERATION].calls == 1

    def test_still_invalid_after_all_attempts(self):
        pipe, layers = build(script=(BAD,), attempts=3)
        res = pipe.run(request())
        assert res.status == STATUS_INVALID and res.attempts == 3
        assert [r.kind for r in layers[LAYER_GENERATION].requests] == [KIND_ANSWER, KIND_REPAIR, KIND_REPAIR]

    def test_provider_errors_are_retried_by_the_pipeline_only(self):
        pipe, layers = build(script=(ProviderError("5xx"), ProviderError("5xx"), GOOD))
        res = pipe.run(request())
        assert res.status == STATUS_OK and res.attempts == 3
        assert all(r.kind == KIND_ANSWER for r in layers[LAYER_GENERATION].requests)
        assert res.tokens_spent == 1790                       # неудачные вызовы не списываются

    def test_one_retry_owner_means_at_most_attempts_calls(self):
        pipe, layers = build(script=(ProviderError("5xx"),), attempts=3)
        res = pipe.run(request())
        assert res.status == STATUS_ERROR and res.error_rule == ERR_PROVIDER
        assert layers[LAYER_GENERATION].calls == 3             # а не 27
        assert res.attempts == 3
        pipe1, layers1 = build(script=(ProviderError("5xx"),), attempts=1)
        assert pipe1.run(request()).attempts == 1 and layers1[LAYER_GENERATION].calls == 1

    def test_layer_that_retries_inside_is_a_violation(self):
        pipe, layers = build(retries=1)
        res = pipe.run(request())
        assert res.status == STATUS_ERROR and res.error_rule == "retry_owner"
        assert pipe.guard.counts_by_rule() == {"retry_owner": 1}
        assert layers[LAYER_GENERATION].calls == 1

    def test_slow_generation_exhausts_the_deadline_without_retries(self):
        pipe, layers = build(latency=25.0, script=(GOOD,))
        res = pipe.run(request())
        assert res.status == STATUS_TIMEOUT and res.error_rule == "deadline"
        assert layers[LAYER_GENERATION].calls == 1
        assert res.stages == (LAYER_ROUTING, LAYER_RETRIEVAL, LAYER_CONTEXT)

    def test_exhausted_deadline_before_a_retry_stops_the_loop(self):
        pipe, layers = build(script=(ProviderError("slow"),), latency=16.0, api_s=30.0, attempts=3)
        res = pipe.run(request())
        # две неудачные попытки по 16 с съели срок: третий вызов не доходит до слоя
        assert layers[LAYER_GENERATION].calls == 2
        assert res.status == STATUS_TIMEOUT and res.error_rule == "deadline"

    def test_token_budget_too_small_for_the_whole_path(self):
        pipe, layers = build(tokens=1000)
        res = pipe.run(request())
        assert res.status == STATUS_BUDGET and res.error_rule == "tokens"
        assert res.plan.feasible is False
        assert layers[LAYER_CONTEXT].calls == 0 and layers[LAYER_GENERATION].calls == 0

    def test_context_layer_that_ignores_its_budget_is_caught(self):
        pipe, layers = build(context_kw={"overshoot": 5})
        res = pipe.run(request())
        assert res.status == STATUS_ERROR and res.error_rule == "bad_output"
        assert layers[LAYER_GENERATION].calls == 0

    def test_layer_with_stale_config_is_caught(self):
        pipe, layers = build(context_kw={"version": "cfg-old"})
        res = pipe.run(request())
        assert res.status == STATUS_ERROR and res.error_rule == "config_drift"
        assert pipe.guard.counts_by_rule() == {"config_drift": 1}

    def test_invalid_request_becomes_a_result_not_an_exception(self):
        pipe, layers = build()
        res = pipe.run(request(tenant="  "))
        assert res.status == STATUS_ERROR and res.error_rule == "missing_field"
        assert res.stages == () and layers[LAYER_ROUTING].calls == 0

    def test_run_is_repeatable(self):
        a = build(script=(BAD, GOOD))[0].run(request())
        b = build(script=(BAD, GOOD))[0].run(request())
        assert a == b


# ============================================================================ упражнение 2: отчёт о стыках

@pytest.fixture(scope="module")
def golden_report():
    cases = default_golden_set(500)
    return cases, seam_loss_report(cases, staging_as_found(), production_ready())


@pytest.mark.unit
class TestSeamReport:
    def test_headline_numbers_match_the_story(self, golden_report):
        _, rep = golden_report
        assert rep.broken_accuracy == pytest.approx(0.72, abs=0.002)
        assert rep.fixed_accuracy == pytest.approx(0.918, abs=0.002)
        assert rep.total_gain == pytest.approx(0.198, abs=0.003)
        assert [r.seam for r in rep.rows] == list(SEAMS)
        assert rep.broken_cost_rub > 3 * rep.fixed_cost_rub

    def test_quality_is_lost_at_context_and_source_seams(self, golden_report):
        _, rep = golden_report
        assert rep.row(SEAM_CONTEXT_LLM).gain_alone == pytest.approx(0.07, abs=0.01)
        assert rep.row(SEAM_RAG_CONTEXT).gain_alone == pytest.approx(0.104, abs=0.01)
        assert rep.row(SEAM_RAG_CONTEXT).loss_in_fixed > rep.row(SEAM_CONTEXT_LLM).loss_in_fixed > 0.05
        assert rep.dominant == SEAM_RAG_CONTEXT

    def test_gains_do_not_add_up(self, golden_report):
        _, rep = golden_report
        assert sum(r.gain_alone for r in rep.rows) == pytest.approx(0.174, abs=0.01)
        assert 0.01 < rep.interaction < 0.05

    def test_golden_set_does_not_see_the_schema_and_retry_seams(self, golden_report):
        _, rep = golden_report
        for seam in (SEAM_ROUTING_STRUCTURED, SEAM_STRUCTURED_RELIABILITY):
            row = rep.row(seam)
            assert abs(row.gain_alone) < 0.005
            assert abs(row.loss_in_fixed) < 0.005
        assert rep.row(SEAM_ROUTING_STRUCTURED).calls_delta == 0

    def test_batch_requests_reveal_the_schema_seam(self, golden_report):
        cases, _ = golden_report
        batch = [r for r in traffic(1500, seed=3) if r.request_class == REQ_BATCH]
        rep = seam_loss_report(list(cases) + batch, staging_as_found(), production_ready(), seams=[SEAM_ROUTING_STRUCTURED])
        row = rep.row(SEAM_ROUTING_STRUCTURED)
        assert row.calls_delta < -0.02
        assert row.knobs == ("schema_aware_routing",)

    def test_seams_argument_selects_rows(self, golden_report):
        cases, full = golden_report
        part = seam_loss_report(cases, staging_as_found(), production_ready(), seams=[SEAM_CONTEXT_LLM])
        assert [r.seam for r in part.rows] == [SEAM_CONTEXT_LLM]
        assert part.row(SEAM_CONTEXT_LLM) == full.row(SEAM_CONTEXT_LLM)
        with pytest.raises(KeyError):
            seam_loss_report(cases[:20], staging_as_found(), production_ready(), seams=["nope"])

    def test_report_is_deterministic_and_does_not_mutate_configs(self):
        cases = default_golden_set(60)
        broken, fixed = staging_as_found(), production_ready()
        before = (broken.version, fixed.version)
        a = seam_loss_report(cases, broken, fixed)
        b = seam_loss_report(cases, broken, fixed)
        assert a == b
        assert (broken.version, fixed.version) == before

    def test_identical_configs_give_zero_report(self):
        cases = default_golden_set(60)
        cfg = production_ready()
        rep = seam_loss_report(cases, cfg, cfg)
        assert rep.total_gain == 0 and rep.interaction == 0
        assert all(r.gain_alone == 0 and r.loss_in_fixed == 0 and r.cost_delta_rub == 0 for r in rep.rows)

    def test_cost_is_attributed_to_the_seams(self, golden_report):
        _, rep = golden_report
        assert rep.row(SEAM_RAG_CONTEXT).cost_delta_rub < -5
        assert rep.row(SEAM_CONTEXT_LLM).cost_delta_rub < -3


@pytest.mark.integration
class TestPipelineWithRealAssembly:
    """Сборка через build_system (нужны решения урока 1.3)."""

    def test_pipeline_over_build_system(self):
        pytest.skip("Требуется реализованный assembly.build_system (урок 1.3) — запускать вручную")
