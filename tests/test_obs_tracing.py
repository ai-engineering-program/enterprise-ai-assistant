from __future__ import annotations

import asyncio
import json
import logging
import threading

import pytest

from app.observability import tracing
from app.observability.tracing import (
    ATTR_COMPLETION_TEXT,
    ATTR_CONTENT_TRUNCATED,
    ATTR_COST_RUB,
    ATTR_EXCEPTION_TYPE,
    ATTR_INPUT_TOKENS,
    ATTR_MAX_TOKENS,
    ATTR_OPERATION,
    ATTR_OUTPUT_TOKENS,
    ATTR_PROMPT_NAME,
    ATTR_PROMPT_TEXT,
    ATTR_PROMPT_VERSION,
    ATTR_REQUEST_MODEL,
    ATTR_RESPONSE_MODEL,
    ATTR_SPAN_KIND,
    ATTR_TEMPERATURE,
    KIND_GENERATION,
    KIND_OTHER,
    KIND_REQUEST,
    KIND_RETRIEVAL,
    OPERATION_CHAT,
    STATUS_ERROR,
    STATUS_OK,
    STATUS_UNSET,
    InMemorySink,
    JsonlSink,
    ManualClock,
    RAGTracerAdapter,
    Span,
    SpanContext,
    TraceContextFilter,
    Tracer,
    attach_trace_id,
    current_context,
    current_span,
    current_trace_id,
    sequential_ids,
    set_llm_attributes,
    should_sample,
    summarize_payload,
)


@pytest.fixture(autouse=True)
def _reset_current_span():
    tracing._current_span.set(None)
    yield
    tracing._current_span.set(None)


def make_tracer(**kwargs):
    clock = ManualClock(100.0)
    sink = InMemorySink()
    tracer = Tracer([sink], clock=clock, new_id=sequential_ids("x"), **kwargs)
    return tracer, sink, clock


def make_span(clock_start: float = 10.0) -> Span:
    return Span(name="s", trace_id="t", span_id="s1", parent_id=None, start_time=clock_start)


# ---------------------------------------------------------------- Задание 1


@pytest.mark.unit
class TestSpan:
    def test_set_attribute_skips_none(self):
        span = make_span()
        span.set_attribute("a", 1)
        span.set_attribute("b", None)
        span.set_attributes({"c": "x", "d": None})
        assert span.attributes == {"a": 1, "c": "x"}

    def test_end_sets_time_and_ok_status(self):
        span = make_span(10.0)
        assert span.duration_ms is None
        span.end(10.25)
        assert span.end_time == 10.25
        assert span.status == STATUS_OK
        assert span.duration_ms == pytest.approx(250.0)

    def test_end_keeps_error_status(self):
        span = make_span()
        span.set_status(STATUS_ERROR, "boom")
        span.end(11.0)
        assert span.status == STATUS_ERROR
        assert span.error == "boom"

    def test_end_is_idempotent_first_wins(self):
        span = make_span(10.0)
        span.end(11.0)
        span.end(99.0)
        assert span.end_time == 11.0

    def test_clock_going_backwards_gives_zero_duration(self):
        span = make_span(10.0)
        span.end(9.0)
        assert span.end_time == 10.0
        assert span.duration_ms == 0.0

    def test_record_exception(self):
        span = make_span()
        span.record_exception(ValueError("плохой лимит"))
        assert span.status == STATUS_ERROR
        assert span.error == "ValueError: плохой лимит"
        assert span.attributes[ATTR_EXCEPTION_TYPE] == "ValueError"

    def test_set_status_validates_and_clears_error(self):
        span = make_span()
        with pytest.raises(ValueError):
            span.set_status("broken")
        span.set_status(STATUS_ERROR, "boom")
        span.set_status(STATUS_OK, "ignored")
        assert span.status == STATUS_OK
        assert span.error is None
        assert STATUS_UNSET == "unset"

    def test_ended_span_is_frozen(self):
        span = make_span()
        span.set_attribute("a", 1)
        span.end(11.0)
        span.set_attribute("a", 2)
        span.set_attribute("b", 3)
        span.set_status(STATUS_ERROR, "late")
        span.record_exception(RuntimeError("late"))
        assert span.attributes == {"a": 1}
        assert span.status == STATUS_OK
        assert span.error is None


@pytest.mark.unit
class TestShouldSample:
    def test_bounds(self):
        assert should_sample("any", 1.0) is True
        assert should_sample("any", 0.0) is False

    def test_deterministic(self):
        assert should_sample("trace-42", 0.5) == should_sample("trace-42", 0.5)

    def test_monotonic_in_rate(self):
        for i in range(200):
            tid = f"t-{i}"
            if should_sample(tid, 0.2):
                assert should_sample(tid, 0.6)

    def test_rate_roughly_respected(self):
        hits = sum(should_sample(f"t-{i}", 0.25) for i in range(4000))
        assert 800 <= hits <= 1200


@pytest.mark.unit
class TestTracerBasics:
    def test_nested_spans_form_one_trace(self):
        tracer, sink, clock = make_tracer()
        with tracer.span("request", kind=KIND_REQUEST) as root:
            clock.advance(0.1)
            with tracer.span("retrieve", kind=KIND_RETRIEVAL) as child:
                clock.advance(0.2)
            with tracer.span("generate", kind=KIND_GENERATION):
                clock.advance(0.5)
        assert len(sink.traces) == 1
        trace = sink.traces[0]
        assert trace.trace_id == root.trace_id == child.trace_id
        assert [s.name for s in trace.spans] == ["request", "retrieve", "generate"]
        assert trace.root is root
        assert root.parent_id is None
        assert child.parent_id == root.span_id
        assert [s.name for s in trace.children_of(root.span_id)] == ["retrieve", "generate"]
        assert root.duration_ms == pytest.approx(800.0)
        assert child.duration_ms == pytest.approx(200.0)
        assert trace.spans[2].attributes[ATTR_SPAN_KIND] == KIND_GENERATION

    def test_ids_come_from_injected_generator(self):
        tracer, sink, _ = make_tracer()
        with tracer.span("a") as a:
            with tracer.span("b") as b:
                pass
        assert a.trace_id == "x-1"
        assert a.span_id == "x-2"
        assert b.span_id == "x-3"

    def test_default_kind_and_attributes(self):
        tracer, _, _ = make_tracer()
        with tracer.span("a", attributes={"k": "v", "skip": None}) as span:
            pass
        assert span.attributes == {ATTR_SPAN_KIND: KIND_OTHER, "k": "v"}

    def test_current_span_restored_after_exit(self):
        tracer, _, _ = make_tracer()
        assert current_span() is None
        assert current_trace_id() is None
        with tracer.span("a") as a:
            assert current_span() is a
            assert current_trace_id() == a.trace_id
            with tracer.span("b") as b:
                assert current_span() is b
            assert current_span() is a
        assert current_span() is None

    def test_exception_marks_span_and_propagates(self):
        tracer, sink, _ = make_tracer()
        with pytest.raises(RuntimeError):
            with tracer.span("request"):
                with tracer.span("generate"):
                    raise RuntimeError("model timeout")
        trace = sink.traces[0]
        by_name = {s.name: s for s in trace.spans}
        assert by_name["generate"].status == STATUS_ERROR
        assert by_name["generate"].error == "RuntimeError: model timeout"
        assert by_name["request"].status == STATUS_ERROR
        assert trace.has_error
        assert current_span() is None

    def test_two_requests_two_traces(self):
        tracer, sink, _ = make_tracer()
        with tracer.span("r1"):
            pass
        with tracer.span("r2"):
            pass
        assert len(sink.traces) == 2
        assert sink.traces[0].trace_id != sink.traces[1].trace_id
        assert tracer.open_traces == 0

    def test_end_span_returns_trace_only_for_last_span(self):
        tracer, sink, _ = make_tracer()
        root = tracer.start_span("root")
        child = tracer.start_span("child")
        assert child.parent_id == root.span_id
        assert tracer.end_span(child) is None
        assert tracer.open_traces == 1
        trace = tracer.end_span(root)
        assert trace is sink.traces[0]
        assert tracer.open_traces == 0

    def test_end_span_twice_is_harmless(self):
        tracer, sink, _ = make_tracer()
        root = tracer.start_span("root")
        assert tracer.end_span(root) is not None
        assert tracer.end_span(root) is None
        assert len(sink.traces) == 1

    def test_out_of_order_end_keeps_current_span(self):
        tracer, _, _ = make_tracer()
        root = tracer.start_span("root")
        child = tracer.start_span("child")
        tracer.end_span(root)
        assert current_span() is child
        tracer.end_span(child)

    def test_failing_sink_does_not_break_request(self):
        class BrokenSink:
            def export(self, trace):
                raise OSError("disk full")

        good = InMemorySink()
        tracer = Tracer([BrokenSink(), good], clock=ManualClock(), new_id=sequential_ids("x"))
        with tracer.span("request"):
            pass
        assert len(good.traces) == 1
        assert tracer.export_errors == 1

    def test_invalid_config(self):
        with pytest.raises(ValueError):
            Tracer(sample_rate=1.5)
        with pytest.raises(ValueError):
            Tracer(sample_rate=-0.1)
        with pytest.raises(ValueError):
            Tracer(content_max_chars=0)

    def test_threads_have_independent_traces(self):
        sink = InMemorySink()
        tracer = Tracer([sink])

        def work():
            for _ in range(50):
                with tracer.span("request"):
                    with tracer.span("child"):
                        pass

        threads = [threading.Thread(target=work) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len(sink.traces) == 400
        assert all(len(t.spans) == 2 for t in sink.traces)
        assert tracer.open_traces == 0


@pytest.mark.unit
class TestAsyncPropagation:
    def test_context_flows_through_await_and_gather(self):
        tracer, sink, _ = make_tracer()

        async def step(name: str) -> str:
            with tracer.span(name):
                await asyncio.sleep(0)
                return name

        async def handler() -> None:
            with tracer.span("request"):
                await asyncio.gather(step("a"), step("b"))
                assert current_span().name == "request"

        asyncio.run(handler())
        trace = sink.traces[0]
        root = trace.root
        assert {s.name for s in trace.children_of(root.span_id)} == {"a", "b"}

    def test_task_outliving_parent_still_lands_in_same_trace(self):
        tracer, sink, _ = make_tracer()

        async def background(started: asyncio.Event, release: asyncio.Event) -> None:
            with tracer.span("background"):
                started.set()
                await release.wait()

        async def handler(started: asyncio.Event, release: asyncio.Event) -> asyncio.Task:
            with tracer.span("request"):
                task = asyncio.create_task(background(started, release))
                await started.wait()
                return task

        async def main() -> None:
            started, release = asyncio.Event(), asyncio.Event()
            task = await handler(started, release)
            assert sink.traces == []
            release.set()
            await task

        asyncio.run(main())
        assert len(sink.traces) == 1
        assert [s.name for s in sink.traces[0].spans] == ["request", "background"]
        assert sink.traces[0].spans[1].parent_id == sink.traces[0].spans[0].span_id

    def test_separate_tasks_do_not_see_each_other(self):
        tracer, sink, _ = make_tracer()

        async def request(name: str) -> None:
            with tracer.span(name):
                await asyncio.sleep(0)
                with tracer.span(name + ".child"):
                    await asyncio.sleep(0)

        async def main() -> None:
            await asyncio.gather(request("r1"), request("r2"))

        asyncio.run(main())
        assert len(sink.traces) == 2
        for trace in sink.traces:
            assert len(trace.spans) == 2
            assert trace.spans[1].name == trace.spans[0].name + ".child"


@pytest.mark.unit
class TestRemoteContext:
    def test_carrier_roundtrip(self):
        ctx = SpanContext("t1", "s1")
        assert SpanContext.from_carrier(ctx.to_carrier()) == ctx
        assert SpanContext.from_carrier({}) is None
        assert SpanContext.from_carrier({"trace_id": "t"}) is None
        assert SpanContext.from_carrier(None) is None

    def test_worker_continues_trace_from_queue_message(self):
        producer, producer_sink, _ = make_tracer()
        with producer.span("api.request") as api:
            message = {"payload": "x", "trace": current_context().to_carrier()}
        worker_sink = InMemorySink()
        worker = Tracer([worker_sink], clock=ManualClock(), new_id=sequential_ids("w"))
        parent = SpanContext.from_carrier(message["trace"])
        with worker.span("worker.job", parent=parent) as job:
            with worker.span("worker.step") as step:
                pass
        assert job.trace_id == api.trace_id
        assert job.parent_id == api.span_id
        assert step.parent_id == job.span_id
        assert len(worker_sink.traces) == 1
        assert worker_sink.traces[0].trace_id == api.trace_id
        assert len(producer_sink.traces) == 1

    def test_explicit_parent_overrides_current_span(self):
        tracer, sink, _ = make_tracer()
        with tracer.span("local"):
            with tracer.span("remote_child", parent=SpanContext("other", "o1")) as span:
                pass
        assert span.trace_id == "other"
        assert span.parent_id == "o1"


@pytest.mark.unit
class TestSampling:
    def test_rate_zero_drops_ok_traces(self):
        tracer, sink, _ = make_tracer(sample_rate=0.0)
        with tracer.span("request"):
            pass
        assert sink.traces == []

    def test_error_trace_kept_even_if_not_sampled(self):
        tracer, sink, _ = make_tracer(sample_rate=0.0)
        with pytest.raises(ValueError):
            with tracer.span("request"):
                raise ValueError("boom")
        assert len(sink.traces) == 1

    def test_error_trace_dropped_when_disabled(self):
        tracer, sink, _ = make_tracer(sample_rate=0.0, always_sample_errors=False)
        with pytest.raises(ValueError):
            with tracer.span("request"):
                raise ValueError("boom")
        assert sink.traces == []

    def test_sampling_is_per_trace_not_per_span(self):
        tracer = Tracer([], clock=ManualClock(), sample_rate=0.5)
        sink = InMemorySink()
        tracer.add_sink(sink)
        for _ in range(300):
            with tracer.span("request"):
                with tracer.span("child"):
                    pass
        assert 90 <= len(sink.traces) <= 210
        assert all(len(t.spans) == 2 for t in sink.traces)

    def test_unsampled_spans_still_propagate_context(self):
        tracer, sink, _ = make_tracer(sample_rate=0.0)
        with tracer.span("request") as root:
            with tracer.span("child") as child:
                assert current_span() is child
            assert child.parent_id == root.span_id


# ---------------------------------------------------------------- Задание 2


@pytest.mark.unit
class TestLLMAttributes:
    def test_sets_genai_attributes(self):
        span = make_span()
        set_llm_attributes(
            span,
            request_model="gpt-4o-mini",
            response_model="gpt-4o-mini-2024-07-18",
            input_tokens=1200,
            output_tokens=300,
            temperature=0.2,
            max_tokens=512,
            prompt_name="support_answer",
            prompt_version="v14",
            cost_rub=0.42,
        )
        assert span.attributes == {
            ATTR_OPERATION: OPERATION_CHAT,
            ATTR_REQUEST_MODEL: "gpt-4o-mini",
            ATTR_RESPONSE_MODEL: "gpt-4o-mini-2024-07-18",
            ATTR_INPUT_TOKENS: 1200,
            ATTR_OUTPUT_TOKENS: 300,
            ATTR_TEMPERATURE: 0.2,
            ATTR_MAX_TOKENS: 512,
            ATTR_PROMPT_NAME: "support_answer",
            ATTR_PROMPT_VERSION: "v14",
            ATTR_COST_RUB: 0.42,
        }

    def test_attribute_names_follow_genai_conventions(self):
        assert ATTR_REQUEST_MODEL == "gen_ai.request.model"
        assert ATTR_INPUT_TOKENS == "gen_ai.usage.input_tokens"
        assert ATTR_OUTPUT_TOKENS == "gen_ai.usage.output_tokens"
        assert ATTR_OPERATION == "gen_ai.operation.name"

    def test_none_values_are_not_written(self):
        span = make_span()
        set_llm_attributes(span, request_model="m")
        assert set(span.attributes) == {ATTR_OPERATION, ATTR_REQUEST_MODEL}

    def test_zero_is_a_value_not_missing(self):
        span = make_span()
        set_llm_attributes(span, request_model="m", output_tokens=0, cost_rub=0.0, temperature=0.0)
        assert span.attributes[ATTR_OUTPUT_TOKENS] == 0
        assert span.attributes[ATTR_COST_RUB] == 0.0
        assert span.attributes[ATTR_TEMPERATURE] == 0.0

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"request_model": ""},
            {"request_model": "m", "input_tokens": -1},
            {"request_model": "m", "output_tokens": -5},
            {"request_model": "m", "cost_rub": -0.01},
        ],
    )
    def test_invalid_values_raise_and_change_nothing(self, kwargs):
        span = make_span()
        with pytest.raises(ValueError):
            set_llm_attributes(span, **kwargs)
        assert span.attributes == {}


@pytest.mark.unit
class TestContentCapture:
    def test_disabled_by_default(self):
        tracer, _, _ = make_tracer()
        with tracer.span("generate") as span:
            assert tracer.record_content(span, prompt="Мой телефон +7 900 123-45-67") is False
        assert ATTR_PROMPT_TEXT not in span.attributes

    def test_enabled_with_redactor_and_none_skipped(self):
        tracer, _, _ = make_tracer(
            capture_content=True, redactor=lambda t: t.replace("+7 900 123-45-67", "[PHONE]")
        )
        with tracer.span("generate") as span:
            assert tracer.record_content(span, prompt="Звоните +7 900 123-45-67") is True
        assert span.attributes[ATTR_PROMPT_TEXT] == "Звоните [PHONE]"
        assert ATTR_COMPLETION_TEXT not in span.attributes
        assert ATTR_CONTENT_TRUNCATED not in span.attributes

    def test_truncation_after_redaction(self):
        tracer, _, _ = make_tracer(
            capture_content=True,
            redactor=lambda t: t.replace("SECRET", ""),
            content_max_chars=5,
        )
        with tracer.span("generate") as span:
            tracer.record_content(span, prompt="SECRETabcdefgh", completion="ok")
        assert span.attributes[ATTR_PROMPT_TEXT] == "abcde"
        assert span.attributes[ATTR_COMPLETION_TEXT] == "ok"
        assert span.attributes[ATTR_CONTENT_TRUNCATED] is True


@pytest.mark.unit
class TestTracedDecorator:
    def test_sync_function(self):
        tracer, sink, _ = make_tracer()

        @tracer.traced(kind=KIND_RETRIEVAL)
        def retrieve(query: str) -> list[str]:
            """doc"""
            return [query]

        assert retrieve("тариф") == ["тариф"]
        assert retrieve.__name__ == "retrieve"
        assert retrieve.__doc__ == "doc"
        span = sink.traces[0].spans[0]
        assert span.name.endswith("retrieve")
        assert span.attributes[ATTR_SPAN_KIND] == KIND_RETRIEVAL

    def test_async_function_and_nesting(self):
        tracer, sink, _ = make_tracer()

        @tracer.traced("llm.call", kind=KIND_GENERATION)
        async def call_llm() -> str:
            await asyncio.sleep(0)
            return "ответ"

        @tracer.traced("handle")
        async def handle() -> str:
            return await call_llm()

        assert asyncio.run(handle()) == "ответ"
        assert asyncio.iscoroutinefunction(handle)
        trace = sink.traces[0]
        assert [s.name for s in trace.spans] == ["handle", "llm.call"]
        assert trace.spans[1].parent_id == trace.spans[0].span_id

    def test_exceptions_propagate_and_mark_span(self):
        tracer, sink, _ = make_tracer()

        @tracer.traced("sync")
        def bad():
            raise KeyError("x")

        @tracer.traced("async")
        async def abad():
            raise ValueError("y")

        with pytest.raises(KeyError):
            bad()
        with pytest.raises(ValueError):
            asyncio.run(abad())
        assert [t.spans[0].status for t in sink.traces] == [STATUS_ERROR, STATUS_ERROR]

    def test_default_name_is_function_name(self):
        tracer, sink, _ = make_tracer()

        @tracer.traced()
        def classify():
            return 1

        classify()
        assert sink.traces[0].spans[0].name.endswith("classify")


@pytest.mark.unit
class TestLogCorrelation:
    def test_attach_trace_id(self):
        tracer, _, _ = make_tracer()
        payload = {"score": 0.8}
        assert attach_trace_id(payload) == {"score": 0.8}
        with tracer.span("request") as span:
            result = attach_trace_id(payload)
            assert result == {"score": 0.8, "trace_id": span.trace_id}
            assert payload == {"score": 0.8}
            assert attach_trace_id({"trace_id": "old"})["trace_id"] == "old"
            assert attach_trace_id({"trace_id": None})["trace_id"] == span.trace_id

    def test_log_filter_adds_ids(self):
        tracer, _, _ = make_tracer()
        record = logging.LogRecord("n", logging.INFO, "f", 1, "msg", None, None)
        flt = TraceContextFilter()
        assert flt.filter(record) is True
        assert record.trace_id == "-"
        with tracer.span("request") as span:
            record2 = logging.LogRecord("n", logging.INFO, "f", 1, "msg", None, None)
            assert flt.filter(record2) is True
            assert record2.trace_id == span.trace_id
            assert record2.span_id == span.span_id

    def test_filter_works_with_real_logger(self):
        tracer, _, _ = make_tracer()
        stream = []

        class ListHandler(logging.Handler):
            def emit(self, record):
                stream.append(self.format(record))

        handler = ListHandler()
        handler.setFormatter(logging.Formatter("%(trace_id)s|%(message)s"))
        handler.addFilter(TraceContextFilter())
        log = logging.getLogger("obs_test_logger")
        log.setLevel(logging.INFO)
        log.addHandler(handler)
        try:
            with tracer.span("request") as span:
                log.info("hello")
            log.info("outside")
        finally:
            log.removeHandler(handler)
        assert stream == [f"{span.trace_id}|hello", "-|outside"]


@pytest.mark.unit
class TestJsonlSink:
    def test_appends_one_line_per_trace(self, tmp_path):
        path = tmp_path / "traces.jsonl"
        tracer = Tracer([JsonlSink(str(path))], clock=ManualClock(), new_id=sequential_ids("x"))
        with tracer.span("запрос"):
            with tracer.span("child"):
                pass
        with tracer.span("second"):
            pass
        lines = path.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 2
        first = json.loads(lines[0])
        assert first["trace_id"] == "x-1"
        assert [s["name"] for s in first["spans"]] == ["запрос", "child"]
        assert "запрос" in lines[0]  # ensure_ascii=False


@pytest.mark.unit
class TestSummarizePayload:
    def test_rules(self):
        result = summarize_payload(
            "rag.input.",
            {
                "top_k": 5,
                "rerank": True,
                "score": 0.5,
                "query": "лимит по карте",
                "chunks": ["a", "b", "c"],
                "filters": {"a": 1},
                "obj": object(),
                "none": None,
            },
        )
        assert result == {
            "rag.input.top_k": 5,
            "rag.input.rerank": True,
            "rag.input.score": 0.5,
            "rag.input.query_chars": 14,
            "rag.input.chunks_count": 3,
            "rag.input.filters_count": 1,
        }

    def test_none_payload(self):
        assert summarize_payload("p.", None) == {}


@pytest.mark.unit
class TestRAGTracerAdapter:
    def test_same_calls_as_rag_tracer_build_one_trace(self):
        tracer, sink, clock = make_tracer()
        rag = RAGTracerAdapter(tracer)
        root = rag.start_trace("Какой лимит по карте?")
        s1 = rag.start_span("retrieve", inputs={"query": "лимит", "top_k": 5})
        clock.advance(0.2)
        rag.finish_span(s1, outputs={"chunks": ["a", "b"]}, metadata={"index": "faq_v3"})
        s2 = rag.start_span("generate", inputs={"n_chunks": 2})
        clock.advance(0.5)
        rag.finish_span(s2, outputs={"answer": "Лимит 50 000 ₽"})
        trace = rag.finish_trace(answer="Лимит 50 000 ₽")

        assert trace is sink.traces[0]
        assert [s.name for s in trace.spans] == ["rag.request", "retrieve", "generate"]
        assert trace.root is root
        assert root.attributes[ATTR_SPAN_KIND] == KIND_REQUEST
        assert root.attributes["rag.query_chars"] == len("Какой лимит по карте?")
        assert root.attributes["rag.answer_chars"] == len("Лимит 50 000 ₽")
        assert s1.parent_id == root.span_id
        assert s1.attributes["rag.input.query_chars"] == 5
        assert s1.attributes["rag.input.top_k"] == 5
        assert s1.attributes["rag.output.chunks_count"] == 2
        assert "rag.meta.index_chars" in s1.attributes
        assert s1.duration_ms == pytest.approx(200.0)
        assert root.duration_ms == pytest.approx(700.0)

    def test_adapter_nests_under_current_request_span(self):
        tracer, sink, _ = make_tracer()
        rag = RAGTracerAdapter(tracer)
        with tracer.span("api.request") as api:
            rag.start_trace("q")
            rag.finish_trace(answer="a")
        trace = sink.traces[0]
        assert [s.name for s in trace.spans] == ["api.request", "rag.request"]
        assert trace.spans[1].parent_id == api.span_id

    def test_error_and_unfinished_spans(self):
        tracer, sink, _ = make_tracer()
        rag = RAGTracerAdapter(tracer)
        rag.start_trace("q")
        dangling = rag.start_span("retrieve")
        trace = rag.finish_trace(error="vector db unavailable")
        assert trace.root.status == STATUS_ERROR
        assert trace.root.error == "vector db unavailable"
        assert dangling.status == STATUS_ERROR
        assert dangling.is_ended
        assert tracer.open_traces == 0
        assert current_span() is None

    def test_content_goes_through_privacy_settings(self):
        tracer, _, _ = make_tracer(capture_content=True, redactor=lambda t: "[X]")
        rag = RAGTracerAdapter(tracer)
        root = rag.start_trace("секретный запрос")
        rag.finish_trace(answer="секретный ответ")
        assert root.attributes[ATTR_PROMPT_TEXT] == "[X]"
        assert root.attributes[ATTR_COMPLETION_TEXT] == "[X]"

    def test_finish_without_start_returns_none(self):
        tracer, _, _ = make_tracer()
        assert RAGTracerAdapter(tracer).finish_trace(answer="a") is None


@pytest.mark.integration
class TestWithRealRAGTracer:
    def test_same_pipeline_code_with_both_tracers(self):
        pytest.skip("Сравнение с настоящим app.rag.tracer.RAGTracer — только после задания курса 2")
