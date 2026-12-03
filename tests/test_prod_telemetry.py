import asyncio

import pytest

from app.observability.tracing import (
    ATTR_COST_RUB,
    ATTR_INPUT_TOKENS,
    ATTR_OPERATION,
    ATTR_OUTPUT_TOKENS,
    ATTR_REQUEST_MODEL,
    ATTR_SPAN_KIND,
    KIND_AGENT_STEP,
    KIND_GENERATION,
    KIND_REQUEST,
    KIND_RETRIEVAL,
    KIND_TOOL,
    STATUS_ERROR,
    Span,
    SpanContext,
    Trace,
)
from app.production.contracts import RequestContext
from app.production.telemetry import (
    ATTR_ASYNC,
    ATTR_CONFIG_VERSION,
    ATTR_PREFIX_CACHE_HIT,
    ATTR_REPLICA,
    ATTR_REQUEST_ID,
    ATTR_RETRIES,
    ATTR_STAGE,
    ATTR_TENANT,
    ATTR_USER,
    ATTR_WAIT_S,
    ATTR_WORKLOAD,
    CARRIER_KEY,
    ENQUEUED_AT_KEY,
    ISSUE_ASYNC_ORPHAN,
    ISSUE_ASYNC_SPLIT,
    ISSUE_LLM_WITHOUT_PARENT,
    ISSUE_MISSING_PARENT,
    ISSUE_MULTIPLE_ROOTS,
    ISSUE_NO_ROOT,
    ISSUE_NO_TENANT,
    ISSUE_NO_TRACE,
    ISSUE_TRACE_ID_MISMATCH,
    ISSUE_UNENDED,
    ISSUES,
    REQUEST_ID_KEY,
    UNKNOWN_TENANT,
    SpanRecorder,
    Usage,
    attribute_usage,
    check_request,
    check_trace,
    context_attributes,
    extract_carrier,
    inject_carrier,
    inherited_attribute,
    is_llm_span,
    llm_attributes,
    start_linked_span,
)
from app.reliability.vtime import ManualClock, now, run_virtual


def make_ctx(trace_id="req-1", tenant="analytics"):
    # напрямую, без RequestContext.new: логика контрактов (урок 1.2) для этого задания не нужна
    return RequestContext(
        trace_id=trace_id, tenant=tenant, user="u-7", config_version="cfg-42",
        started_at=100.0, deadline_at=160.0, tokens_budget=50_000, money_budget_rub=50.0,
    )


def llm(**kw):
    base = dict(model="big", input_tokens=1000, output_tokens=200, cost_rub=1.5)
    base.update(kw)
    return llm_attributes(**base)


def sync_request(clock, rec, ctx):
    """Синхронный путь: request -> retrieval, generation."""
    with rec.span("request", kind=KIND_REQUEST, attributes=context_attributes(ctx), trace_id=ctx.trace_id) as root:
        clock.advance(0.1)
        with rec.span("retrieval", kind=KIND_RETRIEVAL, parent=root.context):
            clock.advance(0.2)
        with rec.span("generation", kind=KIND_GENERATION, attributes=llm(), parent=root.context):
            clock.advance(1.0)
    return root


def agent_request(clock, rec, ctx, *, link=True):
    """Запрос агента через очередь: API кладёт сообщение, воркер продолжает трейс."""
    with rec.span("request", kind=KIND_REQUEST, attributes=context_attributes(ctx), trace_id=ctx.trace_id) as root:
        with rec.span("job.enqueue", parent=root.context) as enq:
            clock.advance(0.05)
            message = inject_carrier({"job": "analyze"}, enq.context if link else None,
                                     request_id=ctx.trace_id, enqueued_at=clock())
    clock.advance(4.0)  # время в очереди
    agent = start_linked_span(rec, "agent.run", message, kind=KIND_AGENT_STEP)
    for i, (tin, tout, cost) in enumerate([(2000, 300, 2.0), (2500, 400, 2.5)]):
        with rec.span(f"agent.llm.{i}", kind=KIND_GENERATION, parent=agent.context,
                      attributes=llm(input_tokens=tin, output_tokens=tout, cost_rub=cost)):
            clock.advance(1.0)
        with rec.span("tool.search", kind=KIND_TOOL, parent=agent.context):
            clock.advance(0.5)
    rec.end(agent)
    return message, agent


# ---------------------------------------------------------------------------------------------------


@pytest.mark.unit
class TestAttributes:
    def test_vocabulary_is_shared_with_earlier_courses(self):
        assert ATTR_STAGE == "app.stage"
        assert ATTR_WAIT_S == "app.wait_s"
        assert ATTR_TENANT == "app.tenant.id"
        assert ATTR_USER == "app.user.id"
        assert ATTR_WORKLOAD == "app.workload"
        assert len(set(ISSUES)) == len(ISSUES) == 10

    def test_context_attributes(self):
        attrs = context_attributes(make_ctx(), workload="agent")
        assert attrs == {
            ATTR_REQUEST_ID: "req-1",
            ATTR_TENANT: "analytics",
            ATTR_USER: "u-7",
            ATTR_CONFIG_VERSION: "cfg-42",
            ATTR_WORKLOAD: "agent",
        }
        assert context_attributes(make_ctx())[ATTR_WORKLOAD] == "user"

    def test_context_attributes_rejects_unknown_workload(self):
        with pytest.raises(ValueError):
            context_attributes(make_ctx(), workload="cron")

    def test_llm_attributes_required_and_optional(self):
        attrs = llm_attributes(model="m", input_tokens=10, output_tokens=0, cost_rub=0.0)
        assert attrs[ATTR_OPERATION] == "chat"
        assert attrs[ATTR_REQUEST_MODEL] == "m"
        assert attrs[ATTR_INPUT_TOKENS] == 10
        assert attrs[ATTR_OUTPUT_TOKENS] == 0      # ноль — это значение
        assert attrs[ATTR_COST_RUB] == 0.0
        assert attrs[ATTR_RETRIES] == 0
        for key in (ATTR_STAGE, ATTR_REPLICA, ATTR_PREFIX_CACHE_HIT, ATTR_WAIT_S):
            assert key not in attrs

    def test_llm_attributes_optional_values_including_falsy(self):
        attrs = llm(stage="generation", retries=2, replica="r-3", prefix_cache_hit=False, wait_s=0.0)
        assert attrs[ATTR_STAGE] == "generation"
        assert attrs[ATTR_RETRIES] == 2
        assert attrs[ATTR_REPLICA] == "r-3"
        assert attrs[ATTR_PREFIX_CACHE_HIT] is False
        assert attrs[ATTR_WAIT_S] == 0.0

    @pytest.mark.parametrize("bad", [
        dict(model=""),
        dict(input_tokens=-1),
        dict(output_tokens=-1),
        dict(retries=-1),
        dict(cost_rub=-0.01),
        dict(cost_rub=float("nan")),
        dict(wait_s=-1.0),
        dict(wait_s=float("inf")),
    ])
    def test_llm_attributes_validation(self, bad):
        with pytest.raises(ValueError):
            llm(**bad)


@pytest.mark.unit
class TestRecorder:
    def test_recorder_builds_tree_with_request_trace_id(self):
        clock = ManualClock(0.0)
        rec = SpanRecorder(clock)
        root = sync_request(clock, rec, make_ctx())
        trace = rec.trace("req-1")
        assert [s.name for s in trace.spans] == ["request", "retrieval", "generation"]
        assert trace.root is root
        assert all(s.is_ended for s in trace.spans)
        assert is_llm_span(trace.spans[2]) and not is_llm_span(trace.spans[1])

    def test_error_in_span_is_recorded_and_reraised(self):
        rec = SpanRecorder(ManualClock(0.0))
        with pytest.raises(RuntimeError):
            with rec.span("boom"):
                raise RuntimeError("x")
        span = rec.traces()[0].spans[0]
        assert span.status == STATUS_ERROR and span.error == "RuntimeError: x"


@pytest.mark.unit
class TestCarrier:
    def test_inject_returns_copy(self):
        original = {"job": "x"}
        ctx = SpanContext("t-1", "s-1")
        out = inject_carrier(original, ctx, request_id="req-1", enqueued_at=5.0)
        assert original == {"job": "x"}
        assert out["job"] == "x"
        assert out[CARRIER_KEY] == {"trace_id": "t-1", "span_id": "s-1"}
        assert out[REQUEST_ID_KEY] == "req-1"
        assert out[ENQUEUED_AT_KEY] == 5.0

    def test_inject_without_context_does_not_invent_carrier(self):
        out = inject_carrier({"a": 1}, None)
        assert CARRIER_KEY not in out and out == {"a": 1}
        assert REQUEST_ID_KEY not in inject_carrier({}, None, request_id="")

    def test_inject_overwrites_old_carrier_at_next_hop(self):
        first = inject_carrier({}, SpanContext("t", "s-1"))
        second = inject_carrier(first, SpanContext("t", "s-2"))
        assert extract_carrier(second) == SpanContext("t", "s-2")
        assert extract_carrier(first) == SpanContext("t", "s-1")

    def test_extract_roundtrip(self):
        msg = inject_carrier({}, SpanContext("t-1", "s-9"))
        assert extract_carrier(msg) == SpanContext("t-1", "s-9")

    @pytest.mark.parametrize("message", [
        None, {}, "text", 42, {CARRIER_KEY: None}, {CARRIER_KEY: "t-1"}, {CARRIER_KEY: {}},
        {CARRIER_KEY: {"trace_id": "t"}}, {CARRIER_KEY: {"trace_id": "", "span_id": "s"}},
    ])
    def test_extract_never_raises(self, message):
        assert extract_carrier(message) is None

    def test_linked_span_continues_the_same_trace(self):
        clock = ManualClock(0.0)
        rec = SpanRecorder(clock)
        with rec.span("enqueue", trace_id="req-1") as enq:
            message = inject_carrier({}, enq.context, request_id="req-1", enqueued_at=clock())
        clock.advance(7.5)
        worker = start_linked_span(rec, "agent.run", message, kind=KIND_AGENT_STEP,
                                   attributes={"custom": 1})
        assert worker.trace_id == "req-1"
        assert worker.parent_id == enq.span_id
        assert worker.attributes[ATTR_ASYNC] is True
        assert worker.attributes[ATTR_REQUEST_ID] == "req-1"
        assert worker.attributes[ATTR_WAIT_S] == 7.5
        assert worker.attributes[ATTR_SPAN_KIND] == KIND_AGENT_STEP
        assert worker.attributes["custom"] == 1

    def test_linked_span_keeps_explicit_attributes(self):
        clock = ManualClock(10.0)
        rec = SpanRecorder(clock)
        message = inject_carrier({}, SpanContext("t", "s"), request_id="req-1", enqueued_at=1.0)
        worker = start_linked_span(rec, "w", message,
                                   attributes={ATTR_REQUEST_ID: "other", ATTR_WAIT_S: 0.5})
        assert worker.attributes[ATTR_REQUEST_ID] == "other"
        assert worker.attributes[ATTR_WAIT_S] == 0.5

    def test_wait_never_negative_and_ignores_bad_timestamp(self):
        clock = ManualClock(10.0)
        rec = SpanRecorder(clock)
        future = start_linked_span(rec, "a", inject_carrier({}, SpanContext("t", "s"), enqueued_at=99.0))
        assert future.attributes[ATTR_WAIT_S] == 0.0
        bad = start_linked_span(rec, "b", {CARRIER_KEY: {"trace_id": "t", "span_id": "s"}, ENQUEUED_AT_KEY: "x"})
        assert ATTR_WAIT_S not in bad.attributes

    def test_lost_carrier_starts_new_trace_but_stays_marked_async(self):
        rec = SpanRecorder(ManualClock(0.0))
        worker = start_linked_span(rec, "agent.run", {REQUEST_ID_KEY: "req-1"})
        assert worker.parent_id is None
        assert worker.trace_id != "req-1"
        assert worker.attributes[ATTR_ASYNC] is True
        assert worker.attributes[ATTR_REQUEST_ID] == "req-1"

    def test_start_linked_span_accepts_none_message(self):
        rec = SpanRecorder(ManualClock(0.0))
        worker = start_linked_span(rec, "w", None)
        assert worker.parent_id is None and ATTR_REQUEST_ID not in worker.attributes


@pytest.mark.unit
class TestAttribution:
    def test_sync_request_usage(self):
        clock = ManualClock(0.0)
        rec = SpanRecorder(clock)
        sync_request(clock, rec, make_ctx())
        usage = attribute_usage(rec.traces())
        assert usage.request("req-1") == Usage(1000, 200, 1.5, 1)
        assert usage.tenant("analytics") == Usage(1000, 200, 1.5, 1)
        assert usage.request_tenant == {"req-1": "analytics"}
        assert usage.unknown_tenant_spans == usage.missing_cost_spans == usage.skipped_spans == 0
        assert usage.request("req-1").total_tokens == 1200

    def test_agent_request_collects_async_spend_into_same_request(self):
        clock = ManualClock(0.0)
        rec = SpanRecorder(clock)
        agent_request(clock, rec, make_ctx())
        usage = attribute_usage(rec.traces())
        assert usage.request("req-1") == Usage(4500, 700, 4.5, 2)
        assert usage.tenant("analytics").cost_rub == 4.5
        assert usage.total == usage.request("req-1")
        assert list(usage.by_request) == ["req-1"]

    def test_two_tenants_do_not_mix(self):
        clock = ManualClock(0.0)
        rec = SpanRecorder(clock)
        sync_request(clock, rec, make_ctx("req-1", "legal"))
        agent_request(clock, rec, make_ctx("req-2", "analytics"))
        sync_request(clock, rec, make_ctx("req-3", "legal"))
        usage = attribute_usage(rec.traces())
        assert usage.tenant("legal") == Usage(2000, 400, 3.0, 2)
        assert usage.tenant("analytics") == Usage(4500, 700, 4.5, 2)
        assert usage.request_tenant == {"req-1": "legal", "req-2": "analytics", "req-3": "legal"}
        assert usage.total == Usage(6500, 1100, 7.5, 4)
        assert usage.tenant("nobody") == Usage()

    def test_broken_link_loses_tenant_but_not_the_money(self):
        clock = ManualClock(0.0)
        rec = SpanRecorder(clock)
        agent_request(clock, rec, make_ctx(), link=False)
        usage = attribute_usage(rec.traces())
        assert usage.request("req-1") == Usage(4500, 700, 4.5, 2)   # request id пришёл из сообщения
        assert usage.tenant(UNKNOWN_TENANT) == Usage(4500, 700, 4.5, 2)
        assert usage.unknown_tenant_spans == 2
        assert usage.request_tenant == {"req-1": UNKNOWN_TENANT}

    def test_request_id_falls_back_to_trace_id(self):
        rec = SpanRecorder(ManualClock(0.0))
        with rec.span("root", attributes={ATTR_TENANT: "ops"}) as root:
            with rec.span("g", kind=KIND_GENERATION, parent=root.context, attributes=llm()):
                pass
        usage = attribute_usage(rec.traces())
        assert list(usage.by_request) == [root.trace_id]

    def test_missing_cost_and_bad_tokens(self):
        rec = SpanRecorder(ManualClock(0.0))
        with rec.span("root", attributes={ATTR_TENANT: "ops"}) as root:
            attrs = {ATTR_OPERATION: "chat", ATTR_INPUT_TOKENS: 100, ATTR_OUTPUT_TOKENS: True}
            with rec.span("g1", parent=root.context, attributes=attrs):
                pass
            attrs2 = {ATTR_OPERATION: "chat", ATTR_INPUT_TOKENS: -5, ATTR_OUTPUT_TOKENS: 50, ATTR_COST_RUB: 0.0}
            with rec.span("g2", parent=root.context, attributes=attrs2):
                pass
        usage = attribute_usage(rec.traces())
        assert usage.tenant("ops") == Usage(100, 50, 0.0, 2)
        assert usage.missing_cost_spans == 1       # ноль — это значение, не пропуск

    def test_unended_llm_span_is_skipped_failed_is_counted(self):
        rec = SpanRecorder(ManualClock(0.0))
        root = rec.start("root", attributes={ATTR_TENANT: "ops"})
        rec.start("g-open", kind=KIND_GENERATION, parent=root.context, attributes=llm())
        failed = rec.start("g-failed", kind=KIND_GENERATION, parent=root.context, attributes=llm(cost_rub=2.0))
        rec.end(failed, error="Timeout")
        usage = attribute_usage(rec.traces())
        assert usage.skipped_spans == 1
        assert usage.tenant("ops") == Usage(1000, 200, 2.0, 1)

    def test_non_llm_spans_and_duplicates_are_ignored(self):
        clock = ManualClock(0.0)
        rec = SpanRecorder(clock)
        sync_request(clock, rec, make_ctx())
        traces = rec.traces()
        usage = attribute_usage(traces + traces)
        assert usage.total == Usage(1000, 200, 1.5, 1)

    def test_cost_is_rounded_and_accepts_any_iterable(self):
        rec = SpanRecorder(ManualClock(0.0))
        with rec.span("root", attributes={ATTR_TENANT: "ops"}) as root:
            for _ in range(3):
                with rec.span("g", kind=KIND_GENERATION, parent=root.context, attributes=llm(cost_rub=0.1)):
                    pass
        usage = attribute_usage(t for t in rec.traces())
        assert usage.total.cost_rub == 0.3

    def test_inherited_attribute_walks_up_and_survives_cycles(self):
        a = Span("a", "t", "s1", "s2", 0.0, attributes={})
        b = Span("b", "t", "s2", "s1", 0.0, attributes={})
        assert inherited_attribute(Trace("t", [a, b]), a, ATTR_TENANT) is None
        root = Span("r", "t", "s1", None, 0.0, attributes={ATTR_TENANT: "legal"})
        leaf = Span("l", "t", "s2", "s1", 0.0, attributes={ATTR_TENANT: ""})
        assert inherited_attribute(Trace("t", [root, leaf]), leaf, ATTR_TENANT) == "legal"


@pytest.mark.unit
class TestTraceCompleteness:
    def test_healthy_sync_and_async_traces(self):
        clock = ManualClock(0.0)
        rec = SpanRecorder(clock)
        sync_request(clock, rec, make_ctx("req-1"))
        agent_request(clock, rec, make_ctx("req-2"))
        for trace in rec.traces():
            check = check_trace(trace)
            assert check.ok, check.issues
        agent_trace = rec.trace("req-2")
        check = check_trace(agent_trace)
        assert (check.spans, check.llm_spans, check.async_spans) == (7, 2, 1)
        assert check.trace_ids == ("req-2",) and check.scope == "req-2"
        assert check.counts() == {}

    def test_llm_span_without_parent_is_reported(self):
        rec = SpanRecorder(ManualClock(0.0))
        with rec.span("g", kind=KIND_GENERATION, attributes={**llm(), ATTR_TENANT: "legal"}) as g:
            pass
        check = check_trace(rec.trace(g.trace_id))
        assert [(i.rule, i.span_id) for i in check.issues] == [(ISSUE_LLM_WITHOUT_PARENT, g.span_id)]

    def test_dangling_parent_llm_vs_tool(self):
        rec = SpanRecorder(ManualClock(0.0))
        root = rec.start("root", trace_id="t-1", attributes={ATTR_TENANT: "legal"})
        ghost = SpanContext("t-1", "ghost")
        llm_span = rec.start("g", kind=KIND_GENERATION, parent=ghost, attributes=llm())
        tool = rec.start("tool", kind=KIND_TOOL, parent=ghost)
        for s in (root, llm_span, tool):
            rec.end(s)
        issues = check_trace(rec.trace("t-1"), require_tenant=False).issues
        assert [(i.rule, i.span_id) for i in issues] == [
            (ISSUE_LLM_WITHOUT_PARENT, llm_span.span_id),
            (ISSUE_MISSING_PARENT, tool.span_id),
        ]
        assert issues[0].detail == "ghost"

    def test_lost_carrier_gives_orphan_trace(self):
        clock = ManualClock(0.0)
        rec = SpanRecorder(clock)
        agent_request(clock, rec, make_ctx(), link=False)
        orphan = next(t for t in rec.traces() if t.trace_id != "req-1")
        rules = [(i.rule) for i in check_trace(orphan).issues]
        assert ISSUE_ASYNC_ORPHAN in rules
        assert rules.count(ISSUE_NO_TENANT) == 2
        assert ISSUE_LLM_WITHOUT_PARENT not in rules   # у LLM-spans родитель есть — агент
        assert check_trace(rec.trace("req-1")).ok

    def test_unended_mismatch_and_roots(self):
        s1 = Span("a", "t", "s1", None, 0.0, end_time=1.0)
        s2 = Span("b", "t", "s2", None, 0.0, end_time=None)
        s3 = Span("c", "OTHER", "s3", "s1", 0.0, end_time=1.0)
        check = check_trace(Trace("t", [s1, s2, s3]))
        assert [(i.rule, i.span_id) for i in check.issues] == [
            (ISSUE_UNENDED, "s2"),
            (ISSUE_TRACE_ID_MISMATCH, "s3"),
            (ISSUE_MULTIPLE_ROOTS, "s2"),
        ]
        assert check.issues[1].detail == "OTHER"

    def test_empty_trace_and_rootless_trace(self):
        assert [i.rule for i in check_trace(Trace("t")).issues] == [ISSUE_NO_ROOT]
        a = Span("a", "t", "s1", "s2", 0.0, end_time=1.0)
        b = Span("b", "t", "s2", "s1", 0.0, end_time=1.0)
        assert [i.rule for i in check_trace(Trace("t", [a, b])).issues] == [ISSUE_NO_ROOT]

    def test_require_tenant_flag(self):
        rec = SpanRecorder(ManualClock(0.0))
        with rec.span("root", trace_id="t-9") as root:
            with rec.span("g", kind=KIND_GENERATION, parent=root.context, attributes=llm()):
                pass
        trace = rec.trace("t-9")
        assert [i.rule for i in check_trace(trace).issues] == [ISSUE_NO_TENANT]
        assert check_trace(trace, require_tenant=False).ok


@pytest.mark.unit
class TestRequestCheck:
    def test_request_across_sync_and_async_is_complete(self):
        clock = ManualClock(0.0)
        rec = SpanRecorder(clock)
        agent_request(clock, rec, make_ctx("req-1"))
        agent_request(clock, rec, make_ctx("req-2"))
        check = check_request(rec.traces(), "req-1")
        assert check.ok and check.trace_ids == ("req-1",) and check.spans == 7

    def test_unknown_request(self):
        check = check_request([], "req-404")
        assert [i.rule for i in check.issues] == [ISSUE_NO_TRACE]
        assert check.trace_ids == () and check.spans == 0

    def test_split_request_is_detected(self):
        clock = ManualClock(0.0)
        rec = SpanRecorder(clock)
        agent_request(clock, rec, make_ctx("req-1"), link=False)
        orphan = next(t for t in rec.traces() if t.trace_id != "req-1")
        check = check_request(rec.traces(), "req-1")
        assert check.trace_ids == ("req-1", orphan.trace_id)
        counts = check.counts()
        assert counts[ISSUE_ASYNC_SPLIT] == 1
        assert counts[ISSUE_ASYNC_ORPHAN] == 1
        assert counts[ISSUE_NO_TENANT] == 2
        split = next(i for i in check.issues if i.rule == ISSUE_ASYNC_SPLIT)
        assert split.trace_id == orphan.trace_id and split.span_id == orphan.spans[0].span_id
        # ASYNC_SPLIT идёт сразу после issues основной трассировки
        assert [i.rule for i in check.issues][0] == ISSUE_ASYNC_SPLIT
        assert check.spans == 7 and check.llm_spans == 2 and check.async_spans == 1

    def test_main_trace_is_the_one_with_request_id(self):
        clock = ManualClock(0.0)
        rec = SpanRecorder(clock)
        # воркер первым в списке, основной трейс вторым
        worker = start_linked_span(rec, "agent.run", {REQUEST_ID_KEY: "req-1"})
        rec.end(worker)
        sync_request(clock, rec, make_ctx("req-1"))
        check = check_request(rec.traces(), "req-1")
        assert check.trace_ids[0] == "req-1"
        # без совпадающего trace_id основной — первая найденная
        assert check_request([rec.trace(worker.trace_id)], "req-1").trace_ids == (worker.trace_id,)

    def test_duplicates_of_trace_are_ignored(self):
        clock = ManualClock(0.0)
        rec = SpanRecorder(clock)
        sync_request(clock, rec, make_ctx("req-1"))
        traces = rec.traces()
        check = check_request(traces + traces, "req-1")
        assert check.ok and check.spans == 3


@pytest.mark.unit
class TestJobApiEndToEnd:
    """Запрос агента через очередь и воркер на виртуальном времени: трейс непрерывен, расход сходится."""

    def run_scenario(self, *, propagate: bool):
        rec = SpanRecorder(lambda: now())
        queue: asyncio.Queue = asyncio.Queue()
        ctx = make_ctx("req-77", "analytics")

        async def api():
            with rec.span("POST /jobs", kind=KIND_REQUEST, attributes=context_attributes(ctx, workload="agent"),
                          trace_id=ctx.trace_id) as root:
                with rec.span("job.enqueue", parent=root.context) as enq:
                    msg = inject_carrier({"task": "report"}, enq.context if propagate else None,
                                         request_id=ctx.trace_id, enqueued_at=now())
                    await queue.put(msg)
                    await asyncio.sleep(0.05)

        async def worker():
            await asyncio.sleep(3.0)        # воркер занят другой задачей: сообщение ждёт в очереди
            msg = await queue.get()
            agent = start_linked_span(rec, "agent.run", msg, kind=KIND_AGENT_STEP)
            for _ in range(3):
                with rec.span("agent.llm", kind=KIND_GENERATION, parent=agent.context,
                              attributes=llm(input_tokens=1000, output_tokens=100, cost_rub=1.0)):
                    await asyncio.sleep(2.0)
            rec.end(agent)

        async def main():
            consumer = asyncio.create_task(worker())
            await api()
            await consumer

        run_virtual(main)
        return rec, ctx

    def test_trace_is_continuous_through_queue(self):
        rec, ctx = self.run_scenario(propagate=True)
        check = check_request(rec.traces(), ctx.trace_id)
        assert check.ok, check.issues
        assert check.trace_ids == (ctx.trace_id,) and check.llm_spans == 3 and check.async_spans == 1
        agent = rec.trace(ctx.trace_id).find("agent.run")[0]
        assert agent.attributes[ATTR_WAIT_S] == pytest.approx(3.0)   # поставлено в 0, воркер взял в 3.0
        usage = attribute_usage(rec.traces())
        assert usage.request(ctx.trace_id) == Usage(3000, 300, 3.0, 3)
        assert usage.request_tenant[ctx.trace_id] == "analytics"

    def test_missing_propagation_is_caught(self):
        rec, ctx = self.run_scenario(propagate=False)
        check = check_request(rec.traces(), ctx.trace_id)
        assert not check.ok
        assert check.counts()[ISSUE_ASYNC_SPLIT] == 1
        assert len(rec.traces()) == 2
        usage = attribute_usage(rec.traces())
        assert usage.tenant(UNKNOWN_TENANT).cost_rub == 3.0
        assert usage.tenant("analytics").cost_rub == 0.0
