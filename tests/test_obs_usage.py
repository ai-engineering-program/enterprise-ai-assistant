from __future__ import annotations

import json

import pytest

from app.economics.token_ledger import STAGE_GENERATION, STAGE_REPAIR, TokenEntry
from app.observability import usage
from app.observability.tracing import (
    ATTR_COST_RUB,
    ATTR_INPUT_TOKENS,
    ATTR_OUTPUT_TOKENS,
    ATTR_PROMPT_NAME,
    ATTR_PROMPT_VERSION,
    ATTR_REQUEST_MODEL,
    ATTR_RESPONSE_MODEL,
    ATTR_SPAN_KIND,
    KIND_GENERATION,
    KIND_REQUEST,
    KIND_RETRIEVAL,
    STATUS_ERROR,
    STATUS_OK,
    Span,
    Trace,
)
from app.observability.usage import (
    ANOMALY_DROP,
    ANOMALY_NEW_SERIES,
    ANOMALY_SPIKE,
    ATTR_CACHED_INPUT_TOKENS,
    ATTR_FEATURE,
    ATTR_LEDGER_STAGE,
    ATTR_TENANT,
    ATTR_USER,
    ATTR_WORKLOAD,
    COST_ESTIMATED,
    COST_MISSING,
    COST_SPAN,
    DIM_FEATURE,
    DIM_MODEL,
    DIM_PROMPT_VERSION,
    DIM_STAGE,
    DIM_TENANT,
    DIM_USER,
    DIM_WORKLOAD,
    SEVERITY_CRITICAL,
    SEVERITY_WARNING,
    STATUS_NOT_BILLED,
    STATUS_OVERCOUNT,
    STATUS_RECON_OK,
    STATUS_UNDERCOUNT,
    STATUS_UNTRACKED,
    UNKNOWN,
    WORKLOAD_EVAL,
    WORKLOAD_USER,
    DetectorConfig,
    ProviderUsage,
    UsageCollector,
    UsageRecord,
    aggregate,
    baseline_windows,
    bucket_costs,
    detect_anomalies,
    drill_down,
    fill_ledger,
    median_mad,
    reconcile,
    scan_windows,
    usage_from_trace,
    usage_from_traces,
)


# --- Помощники: spans строим конструктором, Tracer (урок 5.1) не нужен ---------------------------------


def llm_span(
    span_id: str,
    *,
    trace_id: str = "t1",
    parent: str | None = "root",
    start: float = 1000.0,
    attrs: dict | None = None,
    status: str = STATUS_OK,
    ended: bool = True,
) -> Span:
    return Span(
        name="llm.call",
        trace_id=trace_id,
        span_id=span_id,
        parent_id=parent,
        start_time=start,
        end_time=start + 1.0 if ended else None,
        status=status,
        attributes=dict(attrs or {}),
    )


def root_span(trace_id: str = "t1", *, start: float = 1000.0, **attrs) -> Span:
    return Span(
        name="request",
        trace_id=trace_id,
        span_id="root",
        parent_id=None,
        start_time=start,
        end_time=start + 2.0,
        status=STATUS_OK,
        attributes={ATTR_SPAN_KIND: KIND_REQUEST, **attrs},
    )


def llm_attrs(model="mid-domestic", inp=1000, out=200, cost=None, **extra) -> dict:
    attrs = {
        ATTR_SPAN_KIND: KIND_GENERATION,
        ATTR_REQUEST_MODEL: model,
        ATTR_INPUT_TOKENS: inp,
        ATTR_OUTPUT_TOKENS: out,
        ATTR_PROMPT_NAME: "answer",
        ATTR_PROMPT_VERSION: "v3",
    }
    if cost is not None:
        attrs[ATTR_COST_RUB] = cost
    attrs.update(extra)
    return attrs


def simple_trace(trace_id="t1", *, start=1000.0, tenant="acme", user="u1", feature="support_chat", workload=WORKLOAD_USER, **llm) -> Trace:
    root = root_span(trace_id, start=start, **{ATTR_TENANT: tenant, ATTR_USER: user, ATTR_FEATURE: feature, ATTR_WORKLOAD: workload})
    call = llm_span("s1", trace_id=trace_id, start=start, attrs=llm_attrs(**llm))
    return Trace(trace_id, [root, call])


def rec(time=1000.0, *, tenant="acme", feature="support_chat", user="u1", model="mid-domestic", stage="generation",
        workload=WORKLOAD_USER, cost=1.0, inp=100, out=20, cached=0, trace=None, span="s1", source=COST_SPAN) -> UsageRecord:
    return UsageRecord(
        trace_id=trace or f"t-{time}-{tenant}-{feature}-{user}",
        span_id=span,
        time=time,
        tenant=tenant,
        user=user,
        feature=feature,
        workload=workload,
        model=model,
        stage=stage,
        prompt_name="answer",
        prompt_version="v3",
        input_tokens=inp,
        output_tokens=out,
        cached_input_tokens=cached,
        cost_rub=cost,
        cost_source=source,
    )


# --- Часть 1: учёт из spans -----------------------------------------------------------------------------


@pytest.mark.unit
class TestUsageFromTrace:
    def test_basic_record(self):
        records = usage_from_trace(simple_trace(inp=1200, out=300, cost=2.5))
        assert len(records) == 1
        r = records[0]
        assert (r.trace_id, r.span_id, r.time) == ("t1", "s1", 1000.0)
        assert (r.input_tokens, r.output_tokens, r.total_tokens) == (1200, 300, 1500)
        assert r.cost_rub == 2.5 and r.cost_source == COST_SPAN
        assert r.model == "mid-domestic" and r.stage == KIND_GENERATION
        assert (r.prompt_name, r.prompt_version) == ("answer", "v3")
        assert r.complete and not r.failed

    def test_attribution_inherited_from_root(self):
        r = usage_from_trace(simple_trace(tenant="legal", user="u7", feature="contract_qa", workload=WORKLOAD_EVAL))[0]
        assert (r.tenant, r.user, r.feature, r.workload) == ("legal", "u7", "contract_qa", WORKLOAD_EVAL)

    def test_own_attribute_beats_ancestor(self):
        root = root_span(**{ATTR_TENANT: "acme", ATTR_FEATURE: "support_chat"})
        call = llm_span("s1", attrs=llm_attrs(**{ATTR_FEATURE: "reranker"}))
        r = usage_from_trace(Trace("t1", [root, call]))[0]
        assert r.feature == "reranker"
        assert r.tenant == "acme"

    def test_inherited_through_grandparent(self):
        root = root_span(**{ATTR_TENANT: "acme"})
        mid = llm_span("mid", parent="root", attrs={ATTR_SPAN_KIND: KIND_RETRIEVAL})
        call = llm_span("s1", parent="mid", attrs=llm_attrs())
        r = usage_from_trace(Trace("t1", [root, mid, call]))[0]
        assert r.tenant == "acme"

    def test_missing_attribution_is_unknown_not_dropped(self):
        call = llm_span("s1", parent=None, attrs=llm_attrs(cost=1.0))
        r = usage_from_trace(Trace("t1", [call]))[0]
        assert (r.tenant, r.user, r.feature, r.workload) == (UNKNOWN,) * 4

    def test_empty_string_counts_as_missing(self):
        root = root_span(**{ATTR_TENANT: "acme"})
        call = llm_span("s1", attrs=llm_attrs(**{ATTR_TENANT: ""}))
        assert usage_from_trace(Trace("t1", [root, call]))[0].tenant == "acme"

    def test_parent_cycle_does_not_hang(self):
        a = llm_span("a", parent="b", attrs=llm_attrs())
        b = llm_span("b", parent="a", attrs={ATTR_SPAN_KIND: KIND_RETRIEVAL})
        r = usage_from_trace(Trace("t1", [a, b]))
        assert len(r) == 1 and r[0].tenant == UNKNOWN

    def test_spans_without_tokens_skipped(self):
        trace = simple_trace()
        trace.spans.append(llm_span("retr", attrs={ATTR_SPAN_KIND: KIND_RETRIEVAL}))
        assert [r.span_id for r in usage_from_trace(trace)] == ["s1"]

    def test_unfinished_span_skipped(self):
        trace = simple_trace()
        trace.spans.append(llm_span("running", attrs=llm_attrs(), ended=False))
        assert [r.span_id for r in usage_from_trace(trace)] == ["s1"]

    def test_zero_output_is_kept(self):
        r = usage_from_trace(simple_trace(inp=500, out=0, cost=0.3))[0]
        assert r.output_tokens == 0 and r.complete

    def test_only_output_missing_is_incomplete(self):
        root = root_span()
        call = llm_span("s1", attrs={ATTR_INPUT_TOKENS: 700, ATTR_REQUEST_MODEL: "mid-domestic"})
        r = usage_from_trace(Trace("t1", [root, call]))[0]
        assert (r.input_tokens, r.output_tokens) == (700, 0)
        assert r.complete is False

    def test_response_model_preferred(self):
        call = llm_span("s1", attrs=llm_attrs(model="mid-domestic", **{ATTR_RESPONSE_MODEL: "mid-domestic-2025-06"}))
        assert usage_from_trace(Trace("t1", [root_span(), call]))[0].model == "mid-domestic-2025-06"

    def test_unknown_model_when_absent(self):
        call = llm_span("s1", attrs={ATTR_INPUT_TOKENS: 10, ATTR_OUTPUT_TOKENS: 5})
        assert usage_from_trace(Trace("t1", [root_span(), call]))[0].model == UNKNOWN

    def test_zero_cost_in_span_is_not_estimated(self):
        calls = []

        def price(model, i, o, c):
            calls.append(model)
            return 99.0

        r = usage_from_trace(simple_trace(cost=0.0), price_fn=price)[0]
        assert r.cost_rub == 0.0 and r.cost_source == COST_SPAN
        assert calls == []

    def test_cost_estimated_from_price_fn(self):
        seen = []

        def price(model, i, o, c):
            seen.append((model, i, o, c))
            return (i * 540 + o * 1080) / 1e6

        trace = simple_trace(inp=1000, out=200, **{ATTR_CACHED_INPUT_TOKENS: 400})
        r = usage_from_trace(trace, price_fn=price)[0]
        assert seen == [("mid-domestic", 1000, 200, 400)]
        assert r.cost_source == COST_ESTIMATED
        assert r.cost_rub == pytest.approx(0.756)

    def test_cost_missing_without_price(self):
        r = usage_from_trace(simple_trace())[0]
        assert r.cost_rub == 0.0 and r.cost_source == COST_MISSING

    def test_no_estimate_for_unknown_model(self):
        call = llm_span("s1", attrs={ATTR_INPUT_TOKENS: 10, ATTR_OUTPUT_TOKENS: 5})
        r = usage_from_trace(Trace("t1", [root_span(), call]), price_fn=lambda *a: 1.0)[0]
        assert r.cost_source == COST_MISSING

    @pytest.mark.parametrize(
        "attrs",
        [
            llm_attrs(inp=-1),
            llm_attrs(out=-5),
            llm_attrs(cost=-0.1),
            llm_attrs(inp=100, **{ATTR_CACHED_INPUT_TOKENS: 101}),
        ],
    )
    def test_invalid_values_raise(self, attrs):
        trace = Trace("t1", [root_span(), llm_span("s1", attrs=attrs)])
        with pytest.raises(ValueError):
            usage_from_trace(trace)

    def test_failed_span_flag(self):
        trace = Trace("t1", [root_span(), llm_span("s1", attrs=llm_attrs(cost=1.0), status=STATUS_ERROR)])
        assert usage_from_trace(trace)[0].failed is True

    def test_ledger_stage_attribute(self):
        good = usage_from_trace(simple_trace(**{ATTR_LEDGER_STAGE: STAGE_REPAIR}))[0]
        bad = usage_from_trace(simple_trace(**{ATTR_LEDGER_STAGE: "nonsense"}))[0]
        assert good.ledger_stage == STAGE_REPAIR
        assert bad.ledger_stage == STAGE_GENERATION

    def test_several_llm_spans_in_one_trace(self):
        root = root_span(**{ATTR_TENANT: "acme"})
        spans = [root, llm_span("a", attrs=llm_attrs(cost=1.0)), llm_span("b", attrs=llm_attrs(cost=2.0))]
        assert [r.span_id for r in usage_from_trace(Trace("t1", spans))] == ["a", "b"]

    def test_dedupe_by_trace_and_span(self):
        t = simple_trace(cost=1.0)
        records = usage_from_traces([t, t, simple_trace("t2", cost=1.0)])
        assert [(r.trace_id, r.span_id) for r in records] == [("t1", "s1"), ("t2", "s1")]


@pytest.mark.unit
class TestAggregate:
    def test_group_by_tenant(self):
        records = [rec(cost=1.0, tenant="a"), rec(cost=2.0, tenant="a", trace="x"), rec(cost=4.0, tenant="b")]
        report = aggregate(records, (DIM_TENANT,))
        assert report.groups[("a",)].cost_rub == 3.0
        assert report.groups[("a",)].calls == 2
        assert report.groups[("b",)].cost_rub == 4.0
        assert report.total.cost_rub == 7.0 and report.total.calls == 3

    def test_requests_are_distinct_trace_ids(self):
        records = [rec(trace="t1", span="a"), rec(trace="t1", span="b"), rec(trace="t2", span="a")]
        totals = aggregate(records, (DIM_TENANT,)).total
        assert totals.calls == 3 and totals.requests == 2
        assert aggregate(records, (DIM_TENANT,)).groups[("acme",)].requests == 2
        assert totals.cost_per_request == pytest.approx(1.5)

    def test_tokens_and_cached_share(self):
        records = [rec(inp=1000, out=100, cached=500, trace="a"), rec(inp=1000, out=300, cached=0, trace="b")]
        t = aggregate(records, (DIM_MODEL,)).groups[("mid-domestic",)]
        assert (t.input_tokens, t.output_tokens, t.cached_input_tokens, t.total_tokens) == (2000, 400, 500, 2400)
        assert t.cached_share == pytest.approx(0.25)

    def test_two_dimensions(self):
        records = [rec(tenant="a", feature="chat"), rec(tenant="a", feature="qa", trace="x"), rec(tenant="b", feature="chat", trace="y")]
        report = aggregate(records, (DIM_TENANT, DIM_FEATURE))
        assert set(report.groups) == {("a", "chat"), ("a", "qa"), ("b", "chat")}
        assert report.by == (DIM_TENANT, DIM_FEATURE)

    def test_where_filters_workload(self):
        records = [rec(cost=5.0, workload=WORKLOAD_USER), rec(cost=7.0, workload=WORKLOAD_EVAL, trace="e")]
        user_only = aggregate(records, (DIM_TENANT,), where={DIM_WORKLOAD: WORKLOAD_USER})
        eval_only = aggregate(records, (DIM_TENANT,), where={DIM_WORKLOAD: WORKLOAD_EVAL})
        assert user_only.total.cost_rub == 5.0
        assert eval_only.total.cost_rub == 7.0

    def test_prompt_version_dimension(self):
        report = aggregate([rec()], (DIM_PROMPT_VERSION,))
        assert list(report.groups) == [("answer@v3",)]

    def test_estimated_calls_counted(self):
        records = [rec(source=COST_SPAN), rec(source=COST_ESTIMATED, trace="b"), rec(source=COST_MISSING, trace="c")]
        assert aggregate(records, (DIM_TENANT,)).total.estimated_calls == 2

    def test_cost_rounded_to_six_digits(self):
        records = [rec(cost=0.1, trace=str(i)) for i in range(3)]
        assert aggregate(records, (DIM_TENANT,)).total.cost_rub == 0.3

    def test_empty_records(self):
        report = aggregate([], (DIM_TENANT,))
        assert report.groups == {} and report.total.cost_rub == 0.0 and report.total.calls == 0
        assert report.total.cost_per_request == 0.0 and report.total.cached_share == 0.0

    def test_invalid_dimensions(self):
        with pytest.raises(ValueError):
            aggregate([rec()], ("color",))
        with pytest.raises(ValueError):
            aggregate([rec()], ())
        with pytest.raises(ValueError):
            aggregate([rec()], (DIM_TENANT,), where={"color": "red"})

    def test_top_sorted_by_cost_then_key(self):
        records = [rec(tenant="b", cost=5.0), rec(tenant="a", cost=5.0, trace="x"), rec(tenant="c", cost=9.0, trace="y")]
        report = aggregate(records, (DIM_TENANT,))
        assert [k for k, _ in report.top(2)] == [("c",), ("a",)]
        assert report.top(0) == []

    def test_share(self):
        report = aggregate([rec(tenant="a", cost=1.0), rec(tenant="b", cost=3.0, trace="x")], (DIM_TENANT,))
        assert report.share(("b",)) == pytest.approx(0.75)
        assert report.share(("nobody",)) == 0.0
        assert aggregate([], (DIM_TENANT,)).share(("a",)) == 0.0

    def test_stage_and_user_dimensions(self):
        records = [rec(stage="retrieval", user="u1"), rec(stage="generation", user="u2", trace="x")]
        assert set(aggregate(records, (DIM_STAGE,)).groups) == {("retrieval",), ("generation",)}
        assert set(aggregate(records, (DIM_USER,)).groups) == {("u1",), ("u2",)}


class _ListLedger:
    def __init__(self) -> None:
        self.entries: list[TokenEntry] = []

    def add(self, entry: TokenEntry) -> TokenEntry:
        self.entries.append(entry)
        return entry


@pytest.mark.unit
class TestLedgerBridge:
    def test_to_entry_mapping(self):
        r = UsageRecord(
            trace_id="t9", span_id="s", time=1.0, tenant="acme", user="u1", model="strong-default",
            prompt_name="answer", prompt_version="v3", input_tokens=900, output_tokens=100,
            cached_input_tokens=300, cost_rub=4.2, ledger_stage=STAGE_REPAIR,
        )
        e = r.to_entry()
        assert isinstance(e, TokenEntry)
        assert e.contract_id == "answer@v3"
        assert e.stage == STAGE_REPAIR and e.model == "strong-default"
        assert (e.input_tokens, e.output_tokens, e.cached_input_tokens, e.cost_rub) == (900, 100, 300, 4.2)
        assert (e.request_id, e.tenant, e.user) == ("t9", "acme", "u1")
        assert e.outcome == "ok"

    def test_failed_record_gives_failed_outcome(self):
        r = UsageRecord(trace_id="t", span_id="s", time=0.0, failed=True)
        assert r.to_entry().outcome == "failed"

    def test_fill_ledger_counts_and_preserves_order(self):
        ledger = _ListLedger()
        records = [rec(trace="a", cost=1.0), rec(trace="b", cost=2.0)]
        assert fill_ledger(ledger, records) == 2
        assert [e.request_id for e in ledger.entries] == ["a", "b"]
        assert fill_ledger(ledger, []) == 0

    def test_collector_accumulates_and_feeds_ledger(self):
        ledger = _ListLedger()
        collector = UsageCollector(ledger=ledger)
        collector.export(simple_trace("t1", cost=1.0))
        collector.export(simple_trace("t2", cost=2.0))
        assert [r.trace_id for r in collector.records] == ["t1", "t2"]
        assert [e.request_id for e in ledger.entries] == ["t1", "t2"]

    def test_collector_uses_price_fn(self):
        collector = UsageCollector(price_fn=lambda m, i, o, c: 3.0)
        collector.export(simple_trace())
        assert collector.records[0].cost_rub == 3.0 and collector.records[0].cost_source == COST_ESTIMATED

    def test_real_token_ledger(self):
        from app.economics.token_ledger import TokenLedger

        probe = TokenLedger()
        try:
            probe.add(TokenEntry(contract_id="x@1", stage=STAGE_GENERATION, model="m"))
            ready = len(probe) == 1
        except Exception:
            ready = False
        if not ready:
            pytest.skip("TokenLedger — задание 5.4 курса 6 — ещё не реализован")
        ledger = TokenLedger()
        assert fill_ledger(ledger, [rec(cost=2.0, trace="a"), rec(cost=3.0, trace="b")]) == 2
        assert len(ledger) == 2
        assert {e.tenant for e in ledger.entries} == {"acme"}


@pytest.mark.unit
class TestReconcile:
    def _records(self):
        return [rec(model="strong-default", cost=100.0, inp=1000, out=100, trace="a"),
                rec(model="mid-domestic", cost=50.0, inp=500, out=50, trace="b")]

    def test_ok_within_tolerance(self):
        provider = {"strong-default": ProviderUsage(1000, 100, 103.0), "mid-domestic": ProviderUsage(500, 50, 50.0)}
        result = reconcile(self._records(), provider)
        assert result.ok and result.problems == ()
        assert all(line.status == STATUS_RECON_OK for line in result.lines)

    def test_undercount_and_overcount(self):
        provider = {"strong-default": ProviderUsage(1000, 100, 150.0), "mid-domestic": ProviderUsage(500, 50, 40.0)}
        lines = {l.model: l for l in reconcile(self._records(), provider).lines}
        assert lines["strong-default"].status == STATUS_UNDERCOUNT
        assert lines["strong-default"].gap_rub == -50.0
        assert lines["strong-default"].gap_share == pytest.approx(-1 / 3)
        assert lines["mid-domestic"].status == STATUS_OVERCOUNT
        assert lines["mid-domestic"].gap_share == pytest.approx(0.25)

    def test_boundary_is_ok(self):
        # ровно на границе допуска (95 против 100 при допуске 5%) — ещё норма
        edge = reconcile([rec(model="m", cost=95.0)], {"m": ProviderUsage(0, 0, 100.0)}, tolerance=0.05)
        assert edge.lines[0].gap_share == -0.05 and edge.lines[0].status == STATUS_RECON_OK
        over = reconcile([rec(model="m", cost=105.0)], {"m": ProviderUsage(0, 0, 100.0)}, tolerance=0.05)
        assert over.lines[0].status == STATUS_RECON_OK
        beyond = reconcile([rec(model="m", cost=94.0)], {"m": ProviderUsage(0, 0, 100.0)}, tolerance=0.05)
        assert beyond.lines[0].status == STATUS_UNDERCOUNT

    def test_not_billed_and_untracked(self):
        provider = {"strong-default": ProviderUsage(1000, 100, 100.0), "legacy-model": ProviderUsage(10, 10, 70.0)}
        lines = {l.model: l for l in reconcile(self._records(), provider).lines}
        assert lines["mid-domestic"].status == STATUS_NOT_BILLED
        assert lines["legacy-model"].status == STATUS_UNTRACKED
        assert lines["legacy-model"].our_rub == 0.0 and lines["legacy-model"].provider_tokens == 20

    def test_coverage_and_unattributed(self):
        provider = {"strong-default": ProviderUsage(0, 0, 200.0), "mid-domestic": ProviderUsage(0, 0, 100.0)}
        result = reconcile(self._records(), provider)
        assert result.total_our_rub == 150.0 and result.total_provider_rub == 300.0
        assert result.coverage == pytest.approx(0.5)
        assert result.unattributed_rub == 150.0
        assert not result.ok

    def test_provider_zero_rub(self):
        provider = {"strong-default": ProviderUsage(0, 0, 0.0)}
        lines = {l.model: l for l in reconcile([rec(model="strong-default", cost=5.0)], provider).lines}
        assert lines["strong-default"].gap_share is None
        assert lines["strong-default"].status == STATUS_OVERCOUNT
        zero = reconcile([rec(model="strong-default", cost=0.0)], provider)
        assert zero.lines[0].status == STATUS_RECON_OK
        assert zero.coverage is None

    def test_lines_sorted_by_model_and_tokens_summed(self):
        provider = {"b": ProviderUsage(3, 4, 1.0), "a": ProviderUsage(1, 1, 1.0)}
        result = reconcile([rec(model="b", inp=3, out=4, cost=1.0)], provider)
        assert [l.model for l in result.lines] == ["a", "b"]
        assert result.lines[1].our_tokens == 7 and result.lines[1].provider_tokens == 7

    def test_negative_tolerance_rejected(self):
        with pytest.raises(ValueError):
            reconcile([], {}, tolerance=-0.1)

    def test_empty_everything(self):
        result = reconcile([], {})
        assert result.lines == () and result.ok and result.coverage is None


# --- Часть 3: детектор -----------------------------------------------------------------------------------

KEY = ("acme", "support_chat")


def series_of(values: list[float], key=KEY, start: int = 0) -> dict:
    return {key: {start + i: v for i, v in enumerate(values)}}


@pytest.mark.unit
class TestDetectorBasics:
    def test_median_mad(self):
        assert median_mad([]) == (0.0, 0.0)
        assert median_mad([5.0]) == (5.0, 0.0)
        med, mad = median_mad([1, 2, 3, 4, 100])
        assert med == 3.0 and mad == 1.0
        assert median_mad([10, 10, 10, 10]) == (10.0, 0.0)

    def test_baseline_windows(self):
        cfg = DetectorConfig(baseline_samples=3, season=1, min_history=1)
        assert baseline_windows(10, cfg) == [9, 8, 7]
        cfg24 = DetectorConfig(baseline_samples=3, season=24, min_history=1)
        assert baseline_windows(100, cfg24) == [76, 52, 28]

    def test_bucket_costs(self):
        records = [rec(time=10.0, cost=1.0), rec(time=3599.0, cost=2.0, trace="a"), rec(time=3600.0, cost=4.0, trace="b"),
                   rec(time=100.0, cost=8.0, tenant="other", trace="c")]
        series = bucket_costs(records, (DIM_TENANT, DIM_FEATURE), 3600.0)
        assert series[("acme", "support_chat")] == {0: 3.0, 1: 4.0}
        assert series[("other", "support_chat")] == {0: 8.0}

    def test_bucket_costs_custom_window_where_and_errors(self):
        records = [rec(time=50.0, cost=1.0), rec(time=70.0, cost=2.0, workload=WORKLOAD_EVAL, trace="e")]
        series = bucket_costs(records, (DIM_TENANT,), 60.0, where={DIM_WORKLOAD: WORKLOAD_USER})
        assert series == {("acme",): {0: 1.0}}
        with pytest.raises(ValueError):
            bucket_costs(records, (DIM_TENANT,), 0)
        with pytest.raises(ValueError):
            bucket_costs(records, ("color",), 60.0)
        with pytest.raises(ValueError):
            bucket_costs(records, (), 60.0)

    def test_bucket_costs_rounds(self):
        records = [rec(time=1.0, cost=0.1, trace=str(i)) for i in range(3)]
        assert bucket_costs(records, (DIM_TENANT,), 60.0)[("acme",)][0] == 0.3

    @pytest.mark.parametrize(
        "kwargs",
        [dict(window_s=0), dict(baseline_samples=0), dict(season=0), dict(min_history=0),
         dict(min_history=30), dict(k=0), dict(critical_factor=0.5), dict(rel_floor=-1)],
    )
    def test_config_validation(self, kwargs):
        with pytest.raises(ValueError):
            DetectorConfig(**kwargs)


NOISE = [100, 104, 97, 101, 99, 103, 98, 102, 100, 96, 105, 101, 99, 100, 103, 97, 102, 98, 101, 100, 99, 104, 97, 102]


@pytest.mark.unit
class TestDetectAnomalies:
    def test_spike_detected_with_structured_fields(self):
        series = series_of(NOISE + [900.0])
        found = detect_anomalies(series, 24)
        assert len(found) == 1
        a = found[0]
        assert a.kind == ANOMALY_SPIKE and a.key == KEY and a.window == 24
        assert a.labels == {"tenant": "acme", "feature": "support_chat"}
        assert a.value == 900.0 and a.baseline == 100.0
        assert a.history == 24 and a.score > 6
        assert a.scale == pytest.approx(1.4826 * 2.0, rel=1e-3) or a.scale >= 10.0
        assert a.excess_rub == 800.0
        assert a.window_start == 24 * 3600.0
        assert a.severity == SEVERITY_CRITICAL
        assert a.projected_monthly_rub == round(800.0 * 30 * 86400 / 3600.0, 2)

    def test_to_dict_is_json_serializable(self):
        a = detect_anomalies(series_of(NOISE + [900.0]), 24)[0]
        payload = json.loads(json.dumps(a.to_dict()))
        assert payload["kind"] == "spike" and payload["labels"]["tenant"] == "acme"
        assert payload["excess_rub"] == 800.0 and "projected_monthly_rub" in payload

    def test_normal_value_not_flagged(self):
        assert detect_anomalies(series_of(NOISE + [106.0]), 24) == []

    def test_warning_vs_critical(self):
        cfg = DetectorConfig()
        warning = detect_anomalies(series_of(NOISE + [200.0]), 24, cfg)
        assert warning and warning[0].severity == SEVERITY_WARNING
        critical = detect_anomalies(series_of(NOISE + [2000.0]), 24, cfg)
        assert critical[0].severity == SEVERITY_CRITICAL

    def test_constant_series_does_not_divide_by_zero(self):
        flat = series_of([100.0] * 24 + [104.0])
        assert detect_anomalies(flat, 24) == []
        jump = series_of([100.0] * 24 + [400.0])
        found = detect_anomalies(jump, 24)
        assert len(found) == 1 and found[0].scale == pytest.approx(10.0)

    def test_small_absolute_excess_ignored(self):
        tiny = series_of([1.0] * 24 + [20.0])
        assert detect_anomalies(tiny, 24) == []
        assert detect_anomalies(tiny, 24, DetectorConfig(min_excess_rub=10.0))

    def test_old_spike_in_baseline_does_not_poison_median(self):
        values = NOISE[:]
        values[5] = 5000.0
        values[6] = 5000.0
        assert detect_anomalies(series_of(values + [900.0]), 24)[0].baseline == pytest.approx(100.0, abs=1.0)

    def test_drop_detected(self):
        found = detect_anomalies(series_of(NOISE + [0.0]), 24)
        assert len(found) == 1 and found[0].kind == ANOMALY_DROP
        assert found[0].severity == SEVERITY_WARNING and found[0].projected_monthly_rub == 0.0

    def test_missing_window_counts_as_zero_spend(self):
        points = {i: 100.0 for i in range(0, 24, 2)}
        points[24] = 100.0
        assert detect_anomalies({KEY: points}, 24) == []

    def test_mostly_empty_history_gives_zero_baseline(self):
        points = {0: 100.0, 5: 100.0, 9: 100.0}
        points.update({i: 0.0 for i in (1, 2, 3, 4, 6, 7, 8)})
        points[24] = 300.0
        found = detect_anomalies({KEY: {k: v for k, v in points.items() if v}}, 24)
        assert found and found[0].baseline == 0.0 and found[0].history == 24

    def test_new_series_flagged_when_expensive(self):
        series = {("acme", "integration_api"): {10: 1134.0}}
        found = detect_anomalies(series, 10)
        assert len(found) == 1
        a = found[0]
        assert a.kind == ANOMALY_NEW_SERIES and a.severity == SEVERITY_CRITICAL
        assert a.score is None and a.scale is None and a.history == 0 and a.baseline == 0.0

    def test_new_series_cheap_is_ignored(self):
        assert detect_anomalies({("acme", "new"): {10: 150.0}}, 10) == []

    def test_new_series_warning_between_thresholds(self):
        found = detect_anomalies({("a", "b"): {10: 250.0}}, 10)
        assert found[0].severity == SEVERITY_WARNING

    def test_short_history_uses_absolute_threshold(self):
        series = series_of([10.0, 10.0, 10.0], start=21)
        series[KEY][24] = 300.0
        found = detect_anomalies(series, 24)
        assert found and found[0].kind == ANOMALY_NEW_SERIES and found[0].history == 3

    def test_history_starts_at_first_observation(self):
        series = series_of([100.0] * 8, start=20)
        series[KEY][28] = 900.0
        found = detect_anomalies(series, 28, DetectorConfig(min_history=6))
        assert found and found[0].kind == ANOMALY_SPIKE and found[0].history == 8

    def test_series_not_started_yet_is_ignored(self):
        assert detect_anomalies(series_of([500.0], start=50), 10) == []

    def test_results_sorted_by_excess_then_key(self):
        series = {
            ("a", "x"): {**{i: 100.0 for i in range(24)}, 24: 700.0},
            ("b", "y"): {**{i: 100.0 for i in range(24)}, 24: 1500.0},
        }
        found = detect_anomalies(series, 24)
        assert [a.key for a in found] == [("b", "y"), ("a", "x")]

    def test_flagged_windows_excluded_from_baseline(self):
        cfg = DetectorConfig(baseline_samples=4, min_history=2)
        points = {0: 100.0, 1: 100.0, 2: 900.0, 3: 900.0, 4: 900.0}
        assert detect_anomalies({KEY: points}, 4, cfg) == []
        found = detect_anomalies({KEY: points}, 4, cfg, flagged={KEY: {2, 3}})
        assert len(found) == 1 and found[0].history == 2 and found[0].baseline == 100.0

    def test_seasonal_baseline(self):
        pattern = [10.0] * 8 + [100.0] * 16
        points = {}
        for day in range(10):
            for hour in range(24):
                points[day * 24 + hour] = pattern[hour] + (day % 3)
        window = 10 * 24 + 12
        cfg = DetectorConfig(season=24, baseline_samples=7, min_history=5)
        points[window] = 101.0
        assert detect_anomalies({KEY: points}, window, cfg) == []
        points[window] = 450.0
        found = detect_anomalies({KEY: points}, window, cfg)
        assert found and found[0].baseline == pytest.approx(101.0, abs=1.5)

    def test_dims_label_the_anomaly(self):
        series = {("legal",): {**{i: 100.0 for i in range(24)}, 24: 900.0}}
        a = detect_anomalies(series, 24, dims=(DIM_TENANT,))[0]
        assert a.labels == {"tenant": "legal"}


@pytest.mark.unit
class TestScanWindows:
    def _sustained(self):
        values = [10.0 + (i % 3) for i in range(30)] + [500.0] * 20
        return series_of(values)

    def test_sustained_anomaly_stays_flagged(self):
        cfg = DetectorConfig(baseline_samples=24, min_history=4)
        series = self._sustained()
        found = scan_windows(series, range(24, 50), cfg)
        assert sorted({a.window for a in found}) == list(range(30, 50))
        assert all(a.kind == ANOMALY_SPIKE for a in found)

    def test_without_freezing_the_baseline_adapts(self):
        cfg = DetectorConfig(baseline_samples=24, min_history=4)
        series = self._sustained()
        naive = [w for w in range(24, 50) if detect_anomalies(series, w, cfg)]
        assert 49 not in naive
        assert 30 in naive

    def test_scan_accepts_unsorted_duplicate_windows(self):
        cfg = DetectorConfig(baseline_samples=24, min_history=4)
        found = scan_windows(self._sustained(), [31, 30, 30, 29], cfg)
        assert [a.window for a in found] == [30, 31]

    def test_scan_tracks_each_key_separately(self):
        values_a = [100.0] * 24 + [900.0] * 3
        values_b = [100.0] * 27
        series = {**series_of(values_a), **series_of(values_b, key=("acme", "other"))}
        found = scan_windows(series, range(24, 27), DetectorConfig(baseline_samples=24, min_history=4))
        assert {a.key for a in found} == {KEY} and len(found) == 3


@pytest.mark.unit
class TestDrillDown:
    def _records(self):
        out = []
        for i in range(10):
            out.append(rec(time=7200.0 + i, user="svc-integration", model="strong-default", stage="generation", cost=90.0, trace=f"i{i}"))
        out.append(rec(time=7300.0, user="ivan", model="mid-domestic", stage="generation", cost=10.0, trace="u1"))
        out.append(rec(time=7300.0, user="ivan", model="mid-domestic", stage="retrieval", cost=5.0, trace="u1", span="s2"))
        out.append(rec(time=7300.0, user="other-tenant-user", tenant="beta", cost=999.0, trace="b1"))
        out.append(rec(time=100.0, user="svc-integration", cost=999.0, trace="old"))
        out.append(rec(time=7200.0 + 3600.0, user="late", cost=999.0, trace="late"))
        return out

    def _anomaly(self):
        series = {KEY: {**{i: 100.0 for i in range(2)}, 2: 915.0}}
        return detect_anomalies(series, 2, DetectorConfig(baseline_samples=2, min_history=2))[0]

    def test_contributors_ranked_and_scoped(self):
        a = self._anomaly()
        top = drill_down(self._records(), a)
        assert top[0].key == ("svc-integration", "strong-default", "generation")
        assert top[0].cost_rub == 900.0
        assert top[0].share == pytest.approx(900.0 / 915.0)
        assert [c.key[0] for c in top] == ["svc-integration", "ivan", "ivan"]
        assert sum(c.share for c in top) == pytest.approx(1.0)

    def test_top_limit_and_custom_dimensions(self):
        a = self._anomaly()
        assert len(drill_down(self._records(), a, top=1)) == 1
        by_user = drill_down(self._records(), a, by=(DIM_USER,))
        assert [c.key for c in by_user] == [("svc-integration",), ("ivan",)]
        assert by_user[1].cost_rub == 15.0

    def test_empty_window_gives_empty_list(self):
        assert drill_down([], self._anomaly()) == []


@pytest.mark.unit
class TestStoryScenario:
    """Интеграция клиента включилась в 10-й день: алерт приходит в тот же час, а не по счёту."""

    def test_integration_traffic_flagged_in_first_hour(self):
        records = []
        for hour in range(10 * 24):
            for n in range(5):
                records.append(rec(time=hour * 3600.0 + n * 600, tenant="acme", feature="support_chat", cost=6.0 + (hour % 3),
                                   user=f"emp{n}", trace=f"c{hour}-{n}"))
            records.append(rec(time=hour * 3600.0 + 5, tenant="beta", feature="contract_qa", cost=20.0, user="legal", trace=f"b{hour}"))
        start = 10 * 24 * 3600.0
        for minute in range(60):
            records.append(rec(time=start + minute * 60, tenant="acme", feature="integration_api", cost=18.9,
                               user="svc-integration", model="strong-default", trace=f"i{minute}"))
        series = bucket_costs(records, (DIM_TENANT, DIM_FEATURE), 3600.0)
        window = 10 * 24
        found = detect_anomalies(series, window)
        assert [a.key for a in found] == [("acme", "integration_api")]
        a = found[0]
        assert a.kind == ANOMALY_NEW_SERIES and a.severity == SEVERITY_CRITICAL
        assert a.value == pytest.approx(60 * 18.9)
        assert a.projected_monthly_rub == pytest.approx(round(60 * 18.9 * 720, 2))
        who = drill_down(records, a, by=(DIM_USER, DIM_MODEL))
        assert who[0].key == ("svc-integration", "strong-default") and who[0].share == pytest.approx(1.0)
