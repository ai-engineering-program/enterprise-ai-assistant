from __future__ import annotations

import random
from statistics import fmean

import pytest

from app.observability import tracing
from app.observability.latency import (
    ALL_VALUE,
    ATTR_CONTEXT_TOKENS,
    ATTR_FIRST_TOKEN_TIME,
    ATTR_STAGE,
    DIM_ALL,
    DIM_CONTEXT,
    DIM_MODEL,
    METRIC_TOTAL,
    METRIC_TTFT,
    SLO_INSUFFICIENT,
    SLO_OK,
    SLO_VIOLATED,
    STAGE_RERANK,
    UNATTRIBUTED,
    WILDCARD,
    LatencyBreakdown,
    LatencySLO,
    LatencyStore,
    attribute_tail,
    context_bucket,
    evaluate_slos,
    extract_breakdown,
    mark_first_token,
    record_to_recorder,
    slo_from_budget,
    stage_baselines,
    stage_metric,
    stage_of,
    tail_rate_by_slice,
    union_length,
)
from app.observability.tracing import (
    ATTR_INPUT_TOKENS,
    ATTR_OUTPUT_TOKENS,
    ATTR_REQUEST_MODEL,
    ATTR_SPAN_KIND,
    KIND_AGENT_STEP,
    KIND_GENERATION,
    KIND_REQUEST,
    KIND_RETRIEVAL,
    KIND_ROUTING,
    KIND_TOOL,
    KIND_VALIDATION,
    InMemorySink,
    ManualClock,
    Span,
    Tracer,
    sequential_ids,
)
from app.routing.latency_budget import LatencyBudget
from app.routing.latency_metrics import UNKNOWN, LatencyHistogram, LatencyKey


@pytest.fixture(autouse=True)
def _reset_current_span():
    tracing._current_span.set(None)
    yield
    tracing._current_span.set(None)


class Env:
    def __init__(self) -> None:
        self.clock = ManualClock(1000.0)
        self.sink = InMemorySink()
        self.tracer = Tracer([self.sink], clock=self.clock, new_id=sequential_ids("t"))

    def last(self):
        return self.sink.traces[-1]


def run_request(
    env: Env,
    *,
    routing=0.05,
    retrieval=0.30,
    rerank=0.10,
    ttft=0.40,
    decode=1.00,
    validation=0.05,
    model="mid-domestic",
    input_tokens=1200,
    output_tokens=101,
    context_tokens=None,
):
    """Один запрос: routing -> retrieval -> rerank -> generation (поток) -> validation."""
    tracer, clock = env.tracer, env.clock
    attrs = {ATTR_CONTEXT_TOKENS: context_tokens} if context_tokens is not None else None
    with tracer.span("request", kind=KIND_REQUEST, attributes=attrs):
        with tracer.span("routing", kind=KIND_ROUTING):
            clock.advance(routing)
        with tracer.span("retrieval", kind=KIND_RETRIEVAL):
            clock.advance(retrieval)
        with tracer.span("rerank", kind=KIND_RETRIEVAL, attributes={ATTR_STAGE: STAGE_RERANK}):
            clock.advance(rerank)
        with tracer.span(
            "llm",
            kind=KIND_GENERATION,
            attributes={
                ATTR_REQUEST_MODEL: model,
                ATTR_INPUT_TOKENS: input_tokens,
                ATTR_OUTPUT_TOKENS: output_tokens,
            },
        ) as gen:
            clock.advance(ttft)
            mark_first_token(gen, clock())
            clock.advance(decode)
        with tracer.span("validate", kind=KIND_VALIDATION):
            clock.advance(validation)
    return env.last()


def bd(trace_id="x", total=1.0, stages=None, **kw) -> LatencyBreakdown:
    return LatencyBreakdown(trace_id=trace_id, total_s=total, stages=dict(stages or {}), **kw)


# ---------------------------------------------------------------- этапы и первый токен


@pytest.mark.unit
class TestStageOf:
    def make(self, **attrs):
        return Span("s", "t", "s1", None, 0.0, attributes=dict(attrs))

    @pytest.mark.parametrize(
        "kind,stage",
        [
            (KIND_ROUTING, "routing"),
            (KIND_RETRIEVAL, "retrieval"),
            (KIND_GENERATION, "generation"),
            (KIND_VALIDATION, "validation"),
            (KIND_TOOL, "tool"),
            ("other", "other"),
        ],
    )
    def test_kind_maps_to_stage(self, kind, stage):
        assert stage_of(self.make(**{ATTR_SPAN_KIND: kind})) == stage

    def test_explicit_stage_wins(self):
        span = self.make(**{ATTR_SPAN_KIND: KIND_RETRIEVAL, ATTR_STAGE: "rerank"})
        assert stage_of(span) == "rerank"

    def test_empty_explicit_stage_is_ignored(self):
        span = self.make(**{ATTR_SPAN_KIND: KIND_RETRIEVAL, ATTR_STAGE: ""})
        assert stage_of(span) == "retrieval"

    @pytest.mark.parametrize("kind", [KIND_REQUEST, KIND_AGENT_STEP, "weird", None])
    def test_containers_and_unknown_are_not_stages(self, kind):
        attrs = {} if kind is None else {ATTR_SPAN_KIND: kind}
        assert stage_of(self.make(**attrs)) is None


@pytest.mark.unit
class TestMarkFirstToken:
    def test_first_moment_wins(self):
        span = Span("llm", "t", "s", None, 10.0)
        mark_first_token(span, 10.5)
        mark_first_token(span, 11.0)
        assert span.attributes[ATTR_FIRST_TOKEN_TIME] == 10.5

    def test_ended_span_is_not_changed(self):
        span = Span("llm", "t", "s", None, 10.0)
        span.end(12.0)
        mark_first_token(span, 11.0)
        assert ATTR_FIRST_TOKEN_TIME not in span.attributes


@pytest.mark.unit
class TestUnionLength:
    def test_disjoint_intervals_are_summed(self):
        assert union_length([(0, 1), (2, 4)]) == pytest.approx(3.0)

    def test_overlap_is_counted_once(self):
        assert union_length([(0, 3), (1, 2), (2.5, 5)]) == pytest.approx(5.0)

    def test_touching_intervals(self):
        assert union_length([(0, 1), (1, 2)]) == pytest.approx(2.0)

    def test_unsorted_input(self):
        assert union_length([(5, 6), (0, 2), (1, 3)]) == pytest.approx(4.0)

    def test_empty_and_degenerate(self):
        assert union_length([]) == 0.0
        assert union_length([(1, 1), (3, 2)]) == 0.0

    def test_accepts_generator(self):
        assert union_length((i, i + 0.5) for i in range(4)) == pytest.approx(2.0)


@pytest.mark.unit
class TestContextBucket:
    @pytest.mark.parametrize(
        "tokens,label",
        [
            (0, "<=1000"),
            (500, "<=1000"),
            (1000, "<=1000"),
            (1001, "<=4000"),
            (4000, "<=4000"),
            (16000, "<=16000"),
            (16001, ">16000"),
            (90000, ">16000"),
        ],
    )
    def test_default_bounds(self, tokens, label):
        assert context_bucket(tokens) == label

    def test_none_is_unknown(self):
        assert context_bucket(None) == UNKNOWN

    def test_custom_bounds(self):
        assert context_bucket(300, (256, 512)) == "<=512"
        assert context_bucket(600, (256, 512)) == ">512"

    def test_negative_tokens_rejected(self):
        with pytest.raises(ValueError):
            context_bucket(-1)

    @pytest.mark.parametrize("bounds", [(), (0, 10), (10, 10), (20, 10)])
    def test_bad_bounds_rejected(self, bounds):
        with pytest.raises(ValueError):
            context_bucket(5, bounds)


# ---------------------------------------------------------------- извлечение из трейса


@pytest.mark.unit
class TestExtractBreakdown:
    def test_basic_request(self):
        env = Env()
        b = extract_breakdown(run_request(env))
        assert b is not None
        assert b.total_s == pytest.approx(1.90)
        assert b.ttft_s == pytest.approx(0.05 + 0.30 + 0.10 + 0.40)
        assert b.model_ttft_s == pytest.approx(0.40)
        assert b.generation_s == pytest.approx(1.00)
        assert b.tokens_per_s == pytest.approx(100.0)  # (101 - 1) / 1.0
        assert b.stages["routing"] == pytest.approx(0.05)
        assert b.stages["retrieval"] == pytest.approx(0.30)
        assert b.stages["rerank"] == pytest.approx(0.10)
        assert b.stages["generation"] == pytest.approx(1.40)
        assert b.stages["validation"] == pytest.approx(0.05)
        assert b.unattributed_s == pytest.approx(0.0)
        assert b.error is False
        assert b.trace_id == env.last().trace_id

    def test_model_and_tokens(self):
        b = extract_breakdown(run_request(Env(), model="small-local", input_tokens=900, output_tokens=40))
        assert b.model == "small-local"
        assert b.input_tokens == 900
        assert b.output_tokens == 40

    def test_container_spans_do_not_create_stages(self):
        b = extract_breakdown(run_request(Env()))
        assert "request" not in b.stages
        assert set(b.stages) == {"routing", "retrieval", "rerank", "generation", "validation"}

    def test_unattributed_time_is_the_gap_between_stages(self):
        env = Env()
        with env.tracer.span("request", kind=KIND_REQUEST):
            env.clock.advance(0.2)  # очередь до первого этапа
            with env.tracer.span("routing", kind=KIND_ROUTING):
                env.clock.advance(0.1)
            env.clock.advance(0.3)
        b = extract_breakdown(env.last())
        assert b.total_s == pytest.approx(0.6)
        assert b.unattributed_s == pytest.approx(0.5)

    def test_parallel_spans_of_one_stage_are_not_double_counted(self):
        env = Env()
        tracer = env.tracer
        with tracer.span("request", kind=KIND_REQUEST) as root:
            a = tracer.start_span("shard-a", kind=KIND_RETRIEVAL, parent=root.context)
            b_ = tracer.start_span("shard-b", kind=KIND_RETRIEVAL, parent=root.context)
            env.clock.advance(0.4)
            tracer.end_span(a)
            env.clock.advance(0.1)
            tracer.end_span(b_)
        b = extract_breakdown(env.last())
        assert b.stages["retrieval"] == pytest.approx(0.5)  # объединение [0, 0.4] и [0, 0.5]
        assert b.total_s == pytest.approx(0.5)

    def test_retry_generations_sum_up(self):
        env = Env()
        tracer, clock = env.tracer, env.clock
        with tracer.span("request", kind=KIND_REQUEST):
            for out in (30, 50):
                attrs = {ATTR_OUTPUT_TOKENS: out, ATTR_INPUT_TOKENS: 500 * out}
                with tracer.span("llm", kind=KIND_GENERATION, attributes=attrs) as gen:
                    clock.advance(0.2)
                    mark_first_token(gen, clock())
                    clock.advance(0.5)
        b = extract_breakdown(env.last())
        assert b.stages["generation"] == pytest.approx(1.4)
        assert b.ttft_s == pytest.approx(0.2)         # первый токен ПЕРВОЙ попытки
        assert b.generation_s == pytest.approx(1.0)   # декодирование обеих
        assert b.output_tokens == 80
        assert b.input_tokens == 500 * 80
        assert b.context_tokens == 25000               # максимум по generation-span
        assert b.tokens_per_s == pytest.approx((29 + 49) / 1.0)

    def test_no_stream_means_no_ttft(self):
        env = Env()
        with env.tracer.span("request", kind=KIND_REQUEST):
            with env.tracer.span("llm", kind=KIND_GENERATION, attributes={ATTR_OUTPUT_TOKENS: 10}):
                env.clock.advance(0.8)
        b = extract_breakdown(env.last())
        assert b.ttft_s is None and b.model_ttft_s is None
        assert b.generation_s is None and b.tokens_per_s is None
        assert b.effective_ttft_s == pytest.approx(0.8)

    def test_first_token_is_clamped_into_the_span(self):
        env = Env()
        with env.tracer.span("request", kind=KIND_REQUEST):
            with env.tracer.span("llm", kind=KIND_GENERATION) as gen:
                env.clock.advance(1.0)
                gen.attributes[ATTR_FIRST_TOKEN_TIME] = 5000.0  # из будущего
        b = extract_breakdown(env.last())
        assert b.ttft_s == pytest.approx(1.0)
        assert b.generation_s == pytest.approx(0.0)
        assert b.tokens_per_s is None

    def test_garbage_first_token_attribute_is_ignored(self):
        env = Env()
        with env.tracer.span("request", kind=KIND_REQUEST):
            with env.tracer.span("llm", kind=KIND_GENERATION) as gen:
                env.clock.advance(1.0)
                gen.attributes[ATTR_FIRST_TOKEN_TIME] = "soon"
        assert extract_breakdown(env.last()).ttft_s is None

    def test_context_from_root_attribute_beats_input_tokens(self):
        b = extract_breakdown(run_request(Env(), input_tokens=900, context_tokens=20000))
        assert b.context_tokens == 20000
        assert b.context_bucket == ">16000"

    def test_context_falls_back_to_input_tokens(self):
        b = extract_breakdown(run_request(Env(), input_tokens=3000))
        assert b.context_tokens == 3000
        assert b.context_bucket == "<=4000"

    def test_unknown_context(self):
        env = Env()
        with env.tracer.span("request", kind=KIND_REQUEST):
            env.clock.advance(0.1)
        b = extract_breakdown(env.last())
        assert b.context_tokens is None
        assert b.context_bucket == UNKNOWN
        assert b.model == UNKNOWN

    def test_custom_context_bounds(self):
        b = extract_breakdown(run_request(Env(), input_tokens=300), context_bounds=(256, 512))
        assert b.context_bucket == "<=512"

    def test_error_trace_is_flagged(self):
        env = Env()
        with pytest.raises(RuntimeError):
            with env.tracer.span("request", kind=KIND_REQUEST):
                with env.tracer.span("llm", kind=KIND_GENERATION):
                    env.clock.advance(0.3)
                    raise RuntimeError("timeout")
        b = extract_breakdown(env.last())
        assert b.error is True
        assert b.total_s == pytest.approx(0.3)

    def test_unfinished_root_gives_none(self):
        root = Span("request", "t", "s", None, 10.0, attributes={ATTR_SPAN_KIND: KIND_REQUEST})
        assert extract_breakdown(tracing.Trace("t", [root])) is None
        assert extract_breakdown(tracing.Trace("t", [])) is None

    def test_unfinished_child_is_ignored(self):
        root = Span("request", "t", "r", None, 10.0, attributes={ATTR_SPAN_KIND: KIND_REQUEST})
        done = Span("routing", "t", "a", "r", 10.0, attributes={ATTR_SPAN_KIND: KIND_ROUTING})
        done.end(10.2)
        running = Span("bg", "t", "b", "r", 10.0, attributes={ATTR_SPAN_KIND: "other"})
        root.end(11.0)
        b = extract_breakdown(tracing.Trace("t", [root, done, running]))
        assert set(b.stages) == {"routing"}
        assert b.unattributed_s == pytest.approx(0.8)

    def test_child_is_clipped_by_root(self):
        root = Span("request", "t", "r", None, 10.0, attributes={ATTR_SPAN_KIND: KIND_REQUEST})
        late = Span("bg", "t", "b", "r", 10.5, attributes={ATTR_SPAN_KIND: "other"})
        late.end(20.0)  # фоновая задача пережила запрос
        root.end(11.0)
        b = extract_breakdown(tracing.Trace("t", [root, late]))
        assert b.stages["other"] == pytest.approx(0.5)


# ---------------------------------------------------------------- хранилище


@pytest.mark.unit
class TestLatencyStore:
    def test_add_fills_total_ttft_and_stage_histograms(self):
        store = LatencyStore()
        assert store.add(extract_breakdown(run_request(Env()))) is True
        assert store.count() == 1
        assert store.histogram(METRIC_TOTAL).count == 1
        assert store.histogram(METRIC_TTFT).count == 1
        assert store.histogram(stage_metric("rerank")).count == 1
        assert isinstance(store.histogram(METRIC_TOTAL), LatencyHistogram)

    def test_slices_by_model_and_context(self):
        env = Env()
        store = LatencyStore()
        store.add(extract_breakdown(run_request(env, model="small-local", input_tokens=500)))
        store.add(extract_breakdown(run_request(env, model="mid-domestic", input_tokens=20000)))
        store.add(extract_breakdown(run_request(env, model="mid-domestic", input_tokens=700)))
        assert store.values(DIM_MODEL) == ["mid-domestic", "small-local"]
        assert store.values(DIM_CONTEXT) == ["<=1000", ">16000"]
        assert store.count(DIM_MODEL, "mid-domestic") == 2
        assert store.count(DIM_CONTEXT, ">16000") == 1
        assert store.count() == 3
        assert store.values(DIM_ALL) == [ALL_VALUE]

    def test_error_requests_are_counted_but_not_observed(self):
        store = LatencyStore()
        assert store.add(bd(total=0.1, error=True)) is False
        assert store.errors == 1
        assert store.count() == 0
        assert store.histogram(METRIC_TOTAL) is None

    def test_no_stream_request_uses_total_as_ttft(self):
        store = LatencyStore()
        store.add(bd(total=0.8, stages={"generation": 0.8}))
        assert store.percentiles(METRIC_TTFT)["mean"] == pytest.approx(0.8)

    def test_stage_histogram_counts_only_requests_with_the_stage(self):
        store = LatencyStore()
        store.add(bd("a", 1.0, {"retrieval": 0.3}))
        store.add(bd("b", 0.5, {}))
        assert store.histogram(stage_metric("retrieval")).count == 1
        assert store.count() == 2

    def test_percentiles_shape(self):
        store = LatencyStore()
        for i in range(10):
            store.add(bd(str(i), 1.0))
        p = store.percentiles(METRIC_TOTAL)
        assert set(p) == {"count", "mean", "p50", "p95", "p99"}
        assert p["count"] == 10 and p["mean"] == pytest.approx(1.0)
        assert store.percentiles(METRIC_TOTAL, DIM_MODEL, "nope") is None
        assert store.percentiles("stage:nope") is None

    def test_unknown_dimension_rejected(self):
        with pytest.raises(ValueError):
            LatencyStore().values("tenant")

    def test_quantiles_come_from_the_histogram(self):
        store = LatencyStore()
        ref = LatencyHistogram()
        for _ in range(95):
            store.add(bd("f", 1.0))
            ref.observe(1.0)
        for _ in range(5):
            store.add(bd("s", 18.0))
            ref.observe(18.0)
        assert store.percentiles(METRIC_TOTAL)["p99"] == pytest.approx(ref.quantile(0.99))
        assert store.percentiles(METRIC_TOTAL)["p50"] == pytest.approx(ref.quantile(0.5))


# ---------------------------------------------------------------- SLO


def filled_store(fast=950, slow=50, fast_s=1.0, slow_s=18.0, slow_ctx=">16000", fast_ctx="<=4000"):
    store = LatencyStore()
    for i in range(fast):
        store.add(bd(f"f{i}", fast_s, context_bucket=fast_ctx, model="mid-domestic"))
    for i in range(slow):
        store.add(bd(f"s{i}", slow_s, context_bucket=slow_ctx, model="mid-domestic"))
    return store


@pytest.mark.unit
class TestSLO:
    def test_validation(self):
        with pytest.raises(ValueError):
            LatencySLO("x", METRIC_TOTAL, "p90", 5.0)
        with pytest.raises(ValueError):
            LatencySLO("x", METRIC_TOTAL, "p95", 0)
        with pytest.raises(ValueError):
            LatencySLO("x", METRIC_TOTAL, "p95", 5.0, dimension="tenant")
        with pytest.raises(ValueError):
            LatencySLO("x", METRIC_TOTAL, "p95", 5.0, min_samples=0)

    def test_violation_with_enough_samples(self):
        store = filled_store(fast=900, slow=100)
        report = evaluate_slos(store, [LatencySLO("total_p95", METRIC_TOTAL, "p95", 5.0)])
        (r,) = report.results
        assert r.status == SLO_VIOLATED
        assert r.count == 1000 and r.required_samples == 200
        assert r.observed_s > 15.0
        assert r.margin_s == pytest.approx(r.observed_s - 5.0)
        assert report.ok is False and report.violations == (r,)

    def test_ok_when_below_threshold(self):
        store = filled_store(slow=0, fast=300)
        report = evaluate_slos(store, [LatencySLO("total_p95", METRIC_TOTAL, "p95", 5.0)])
        assert report.results[0].status == SLO_OK
        assert report.ok is True and report.violations == ()

    def test_equal_to_threshold_is_ok(self):
        store = filled_store(slow=0, fast=300, fast_s=1.0)
        observed = store.percentiles(METRIC_TOTAL)["p95"]
        report = evaluate_slos(store, [LatencySLO("t", METRIC_TOTAL, "p95", observed)])
        assert report.results[0].status == SLO_OK

    def test_insufficient_data_is_not_a_violation(self):
        store = filled_store(fast=40, slow=10)  # 50 запросов < 200 для p95
        report = evaluate_slos(store, [LatencySLO("total_p95", METRIC_TOTAL, "p95", 5.0)])
        (r,) = report.results
        assert r.status == SLO_INSUFFICIENT and r.observed_s is not None
        assert report.ok is True
        assert report.insufficient == (r,)

    def test_p99_needs_more_samples_than_p95(self):
        store = filled_store(fast=250, slow=50)  # 300 >= 200, но < 1000
        slos = [LatencySLO("p95", METRIC_TOTAL, "p95", 5.0), LatencySLO("p99", METRIC_TOTAL, "p99", 5.0)]
        statuses = {r.slo: r.status for r in evaluate_slos(store, slos).results}
        assert statuses == {"p95": SLO_VIOLATED, "p99": SLO_INSUFFICIENT}

    def test_explicit_min_samples(self):
        store = filled_store(fast=40, slow=10)
        slo = LatencySLO("p95", METRIC_TOTAL, "p95", 5.0, min_samples=20)
        assert evaluate_slos(store, [slo]).results[0].status == SLO_VIOLATED

    def test_no_data_at_all(self):
        report = evaluate_slos(LatencyStore(), [LatencySLO("p95", METRIC_TOTAL, "p95", 5.0)])
        (r,) = report.results
        assert r.status == SLO_INSUFFICIENT and r.observed_s is None and r.count == 0 and r.margin_s is None

    def test_wildcard_checks_every_slice_value(self):
        store = filled_store(fast=900, slow=300)
        slo = LatencySLO("ctx_p95", METRIC_TOTAL, "p95", 5.0, DIM_CONTEXT, WILDCARD)
        by_value = {r.value: r for r in evaluate_slos(store, [slo]).results}
        assert list(by_value) == ["<=4000", ">16000"]
        assert by_value["<=4000"].status == SLO_OK
        assert by_value[">16000"].status == SLO_VIOLATED

    def test_overall_percentile_can_hide_a_bad_slice(self):
        store = filled_store(fast=1940, slow=60)  # 3% медленных: общий p95 в норме
        overall = evaluate_slos(store, [LatencySLO("a", METRIC_TOTAL, "p95", 5.0)]).results[0]
        assert overall.status == SLO_OK
        by_ctx = LatencySLO("b", METRIC_TOTAL, "p50", 5.0, DIM_CONTEXT, WILDCARD)
        slow_slice = {r.value: r for r in evaluate_slos(store, [by_ctx]).results}[">16000"]
        assert slow_slice.status == SLO_VIOLATED
        assert slow_slice.observed_s > 15.0

    def test_order_is_preserved_and_to_dict_is_structured(self):
        store = filled_store(fast=900, slow=100)
        slos = [LatencySLO("b", METRIC_TTFT, "p95", 3.0), LatencySLO("a", METRIC_TOTAL, "p95", 5.0)]
        report = evaluate_slos(store, slos)
        assert [r.slo for r in report.results] == ["b", "a"]
        d = report.to_dict()
        assert d["ok"] is False and d["violations"] == 2 and d["insufficient"] == 0
        assert set(d["results"][0]) == {
            "slo", "metric", "quantile", "dimension", "value", "threshold_s",
            "observed_s", "margin_s", "count", "required_samples", "status",
        }

    def test_stage_metric_slo(self):
        store = LatencyStore()
        for i in range(250):
            store.add(bd(str(i), 1.0, {"rerank": 0.1}))
        report = evaluate_slos(store, [LatencySLO("rerank_p95", stage_metric("rerank"), "p95", 0.5)])
        assert report.results[0].status == SLO_OK


@pytest.mark.unit
class TestSloFromBudget:
    def test_streaming_budget_gives_two_slos(self):
        ttft, total = slo_from_budget(LatencyBudget(2.5, 8.0), quantile="p95")
        assert (ttft.metric, ttft.threshold_s, ttft.quantile) == (METRIC_TTFT, 2.5, "p95")
        assert (total.metric, total.threshold_s) == (METRIC_TOTAL, 8.0)
        assert ttft.name != total.name

    def test_budget_without_early_signal_gives_total_only(self):
        slos = slo_from_budget(LatencyBudget(2.0, 2.0, early_signal=False))
        assert [s.metric for s in slos] == [METRIC_TOTAL]

    def test_slice_and_prefix(self):
        budget = LatencyBudget(2.0, 2.0, early_signal=False)
        (slo,) = slo_from_budget(budget, dimension=DIM_CONTEXT, value=WILDCARD, prefix="fast.")
        assert slo.dimension == DIM_CONTEXT and slo.value == WILDCARD and slo.name.startswith("fast.")


# ---------------------------------------------------------------- хвосты


def typical(trace_id, total=1.3, **stages):
    base = {"routing": 0.05, "retrieval": 0.25, "rerank": 0.12, "generation": 0.8, "validation": 0.05}
    base.update(stages)
    return bd(trace_id, total=total, stages=base, unattributed_s=0.03, context_bucket="<=4000")


@pytest.mark.unit
class TestTailAttribution:
    def test_baselines_are_medians_per_stage(self):
        items = [typical("a", rerank=0.1), typical("b", rerank=0.2), typical("c", rerank=9.0)]
        base = stage_baselines(items)
        assert base["rerank"] == pytest.approx(0.2)
        assert base["generation"] == pytest.approx(0.8)
        assert base[UNATTRIBUTED] == pytest.approx(0.03)

    def test_baselines_skip_errors_and_missing_stage(self):
        items = [bd("a", 1, {"tool": 0.4}), bd("b", 1, {}), bd("e", 1, {"tool": 99.0}, error=True)]
        base = stage_baselines(items)
        assert base["tool"] == pytest.approx(0.4)
        assert stage_baselines([]) == {}

    def test_culprit_is_the_stage_with_largest_excess(self):
        normal = [typical(f"n{i}") for i in range(20)]
        slow = typical("slow", total=16.0, rerank=14.0, generation=1.0)
        report = attribute_tail(normal + [slow], threshold_s=15.0)
        assert report.tail_count == 1 and report.total_count == 21
        (item,) = report.items
        assert item.trace_id == "slow" and item.culprit == "rerank"
        assert item.excess_s == pytest.approx(14.0 - 0.12)
        assert 0.9 < item.culprit_share <= 1.0
        assert report.top_culprit == "rerank"
        assert report.culprit_share("rerank") == 1.0
        assert report.tail_share == pytest.approx(1 / 21)

    def test_threshold_is_strict(self):
        report = attribute_tail([typical("a", total=15.0)], threshold_s=15.0)
        assert report.tail_count == 0 and report.top_culprit is None and report.culprit_share("rerank") == 0.0

    def test_unattributed_can_be_the_culprit(self):
        normal = [typical(f"n{i}") for i in range(10)]
        stuck = bd("stuck", 20.0, {"routing": 0.05, "generation": 0.8}, unattributed_s=19.0)
        report = attribute_tail(normal + [stuck], threshold_s=10.0)
        assert report.items[0].culprit == UNATTRIBUTED

    def test_no_stage_above_baseline_gives_no_culprit(self):
        item = bd("a", 20.0, {"generation": 1.0}, unattributed_s=0.0)
        report = attribute_tail([item], threshold_s=10.0, baselines={"generation": 5.0})
        assert report.items[0].culprit is None
        assert report.items[0].excess_s == 0.0 and report.items[0].culprit_share == 0.0
        assert report.top_culprit is None

    def test_explicit_baselines_are_used(self):
        item = bd("a", 20.0, {"search": 3.0, "gen": 9.0})
        by_default = attribute_tail([item], threshold_s=10.0, baselines={})
        assert by_default.items[0].culprit == "gen"
        shifted = attribute_tail([item], threshold_s=10.0, baselines={"gen": 9.0})
        assert shifted.items[0].culprit == "search"

    def test_tie_breaks_by_name(self):
        item = bd("a", 20.0, {"b": 5.0, "a": 5.0})
        assert attribute_tail([item], threshold_s=10.0, baselines={}).items[0].culprit == "a"

    def test_counts_and_ordering(self):
        normal = [typical(f"n{i}") for i in range(30)]
        tail = [
            typical("t1", total=16.0, rerank=14.0),
            typical("t2", total=18.0, rerank=15.5),
            typical("t3", total=17.0, generation=15.0),
        ]
        report = attribute_tail(normal + tail, threshold_s=15.0)
        assert [i.trace_id for i in report.items] == ["t2", "t3", "t1"]
        assert report.culprit_counts == {"rerank": 2, "generation": 1}
        assert report.top_culprit == "rerank"
        assert report.culprit_share("rerank") == pytest.approx(2 / 3)

    def test_errors_are_excluded(self):
        report = attribute_tail([typical("ok"), bd("e", 30.0, {"x": 30.0}, error=True)], threshold_s=10.0)
        assert report.total_count == 1 and report.tail_count == 0

    def test_empty_input_and_bad_threshold(self):
        report = attribute_tail([], threshold_s=1.0)
        assert report.total_count == 0 and report.tail_share == 0.0
        with pytest.raises(ValueError):
            attribute_tail([], threshold_s=0)


@pytest.mark.unit
class TestTailRateBySlice:
    def test_rate_per_context_bucket(self):
        items = [typical(f"n{i}") for i in range(18)]
        items += [bd(f"l{i}", 16.0 if i < 3 else 2.0, {}, context_bucket=">16000") for i in range(4)]
        rates = tail_rate_by_slice(items, threshold_s=15.0, dimension=DIM_CONTEXT)
        assert list(rates) == ["<=4000", ">16000"]
        assert rates["<=4000"].count == 18 and rates["<=4000"].tail_count == 0 and rates["<=4000"].rate == 0.0
        assert rates[">16000"].count == 4 and rates[">16000"].tail_count == 3
        assert rates[">16000"].rate == pytest.approx(0.75)

    def test_model_dimension_and_errors_skipped(self):
        items = [bd("a", 20.0, model="m1"), bd("b", 1.0, model="m1"), bd("c", 50.0, model="m2", error=True)]
        rates = tail_rate_by_slice(items, threshold_s=15.0, dimension=DIM_MODEL)
        assert set(rates) == {"m1"} and rates["m1"].rate == pytest.approx(0.5)

    def test_validation(self):
        with pytest.raises(ValueError):
            tail_rate_by_slice([], threshold_s=1.0, dimension="tenant")
        with pytest.raises(ValueError):
            tail_rate_by_slice([], threshold_s=-1.0)


# ---------------------------------------------------------------- связь с курсом 5


class FakeRecorder:
    def __init__(self):
        self.calls = []

    def observe(self, key, ttft_s, total_s):
        self.calls.append((key, ttft_s, total_s))


@pytest.mark.unit
class TestRecorderBridge:
    def test_breakdown_goes_to_recorder_with_model_label(self):
        rec = FakeRecorder()
        b = extract_breakdown(run_request(Env(), model="mid-domestic"))
        assert record_to_recorder(rec, b, endpoint="/query", path="slow", request_class="complex") is True
        ((key, ttft, total),) = rec.calls
        assert key == LatencyKey("/query", "slow", "mid-domestic", "complex")
        assert ttft == pytest.approx(b.ttft_s) and total == pytest.approx(b.total_s)

    def test_no_stream_uses_total_and_errors_are_skipped(self):
        rec = FakeRecorder()
        record_to_recorder(rec, bd(total=0.8), endpoint="/query")
        assert rec.calls[0][1] == pytest.approx(0.8)
        assert record_to_recorder(rec, bd(total=0.1, error=True), endpoint="/query") is False
        assert len(rec.calls) == 1


# ---------------------------------------------------------------- сценарий из урока


@pytest.mark.unit
class TestLongTailScenario:
    """7% запросов дольше 15 с при средней около 2,4 с: среднее здоровое, p95 и срез по контексту — нет."""

    @staticmethod
    def population():
        rng = random.Random(7)
        long_ids = set(random.Random(1).sample(range(2000), 140))
        out = []
        for i in range(2000):
            long_ctx = i in long_ids
            stages = {
                "routing": rng.uniform(0.04, 0.06),
                "retrieval": rng.uniform(0.4, 0.6) if long_ctx else rng.uniform(0.15, 0.35),
                "rerank": rng.uniform(13.5, 16.5) if long_ctx else rng.uniform(0.08, 0.16),
                "generation": rng.uniform(1.2, 2.2) if long_ctx else rng.uniform(0.5, 1.1),
                "validation": rng.uniform(0.03, 0.07),
            }
            out.append(
                LatencyBreakdown(
                    trace_id=f"t{i}",
                    total_s=sum(stages.values()) + 0.01,
                    stages=stages,
                    unattributed_s=0.01,
                    model="mid-domestic",
                    context_bucket=">16000" if long_ctx else "<=4000",
                )
            )
        return out

    def test_mean_looks_fine_but_p95_does_not(self):
        pop = self.population()
        store = LatencyStore()
        for b in pop:
            store.add(b)
        p = store.percentiles(METRIC_TOTAL)
        assert fmean(b.total_s for b in pop) == pytest.approx(2.4, abs=0.05)
        assert sum(b.total_s > 15.0 for b in pop) / len(pop) == pytest.approx(0.07)
        assert p["mean"] < 3.0 < 15.0 < p["p95"]
        assert p["p50"] < 2.0

    def test_attribution_finds_rerank_and_the_long_context_slice(self):
        pop = self.population()
        report = attribute_tail(pop, threshold_s=15.0)
        assert report.tail_count == 140
        assert report.top_culprit == "rerank" and report.culprit_share("rerank") == 1.0
        rates = tail_rate_by_slice(pop, threshold_s=15.0, dimension=DIM_CONTEXT)
        assert rates["<=4000"].tail_count == 0 and rates[">16000"].rate == 1.0

    def test_slo_report_is_actionable(self):
        store = LatencyStore()
        for b in self.population():
            store.add(b)
        slos = [
            LatencySLO("total_p95", METRIC_TOTAL, "p95", 5.0),
            LatencySLO("total_p50_by_context", METRIC_TOTAL, "p50", 5.0, DIM_CONTEXT, WILDCARD),
        ]
        report = evaluate_slos(store, slos)
        assert not report.ok
        bad = {(r.slo, r.value) for r in report.violations}
        assert ("total_p95", ALL_VALUE) in bad and ("total_p50_by_context", ">16000") in bad
        assert ("total_p50_by_context", "<=4000") not in bad


@pytest.mark.integration
class TestWithRealStack:
    def test_trace_from_a_running_service(self):
        pytest.skip("Требуется запущенный сервис с Tracer и JsonlSink — запустите вручную")
