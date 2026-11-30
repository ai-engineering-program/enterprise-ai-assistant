from __future__ import annotations

import json
import re
import threading

import pytest

from app.evaluation.cases import CaseResult, EvalRun, MetricScore, SystemVersion
from app.observability import tracing
from app.observability.langfuse_export import (
    ATTR_SESSION_ID,
    ATTR_USER_ID,
    EVENT_GENERATION,
    EVENT_SCORE,
    EVENT_SPAN,
    EVENT_TRACE,
    LEVEL_DEFAULT,
    LEVEL_ERROR,
    REDACTION_FAILED,
    SCORE_BOOLEAN,
    SCORE_NUMERIC,
    SOURCE_EVAL,
    BufferedExporter,
    ExportConfig,
    LangfuseSink,
    Score,
    build_events,
    make_score_id,
    pseudonymize_user,
    redact_value,
    safe_redact,
    score_to_event,
    scores_from_case_result,
    scores_from_run,
    span_to_event,
)
from app.observability.tracing import (
    KIND_GENERATION,
    KIND_REQUEST,
    KIND_RETRIEVAL,
    InMemorySink,
    ManualClock,
    Span,
    Tracer,
    sequential_ids,
    set_llm_attributes,
)

PHONE_RE = re.compile(r"\+7(?:[ -]?\d){10}")
PHONE = "+7 900 123 45 67"


def mask(text: str) -> str:
    return PHONE_RE.sub("[PHONE]", text)


@pytest.fixture(autouse=True)
def _reset_current_span():
    token = tracing._current_span.set(None)
    yield
    tracing._current_span.reset(token)


class FakeClient:
    """Записывает пачки; умеет «падать» заданное число раз или всегда."""

    def __init__(self, fail_times: int = 0, always_fail: bool = False) -> None:
        self.batches: list[list[dict]] = []
        self.calls = 0
        self.fail_times = fail_times
        self.always_fail = always_fail

    def send_batch(self, events):
        self.calls += 1
        if self.always_fail or self.fail_times > 0:
            if self.fail_times > 0:
                self.fail_times -= 1
            raise ConnectionError("langfuse is down")
        self.batches.append(list(events))

    @property
    def events(self) -> list[dict]:
        return [e for b in self.batches for e in b]


def make_trace(*, with_error: bool = False):
    """Трассировка: request -> retrieval, generation. Тексты записаны в spans БЕЗ маскирования."""
    clock = ManualClock(1000.0)
    sink = InMemorySink()
    tracer = Tracer([sink], clock=clock, new_id=sequential_ids("t"), capture_content=True)
    with tracer.span("api.request", kind=KIND_REQUEST,
                     attributes={ATTR_SESSION_ID: "sess-77", ATTR_USER_ID: "client-42", "app.channel": "chat"}) as root:
        clock.advance(0.1)
        with tracer.span("retrieval", kind=KIND_RETRIEVAL, attributes={"app.retrieval.count": 5}):
            clock.advance(0.2)
        with tracer.span("llm.generate", kind=KIND_GENERATION) as gen:
            set_llm_attributes(gen, request_model="model-a", response_model="model-a-2025",
                               input_tokens=1200, output_tokens=300, temperature=0.2, max_tokens=512,
                               prompt_name="support_answer", prompt_version="7", cost_rub=1.5)
            tracer.record_content(gen, prompt=f"Позвоните клиенту {PHONE} по заказу 42", completion="Заказ 42 доставлен")
            clock.advance(1.0)
            if with_error:
                gen.set_status("error", "RuntimeError: model timeout")
        tracer.record_content(root, prompt=f"Где мой заказ? Телефон {PHONE}", completion="Заказ 42 доставлен")
    return sink.traces[0]


def by_name(events, name):
    return next(e for e in events if e["body"].get("name") == name)


CFG = ExportConfig()
CFG_CONTENT = ExportConfig(export_content=True, release="2025.11", user_salt="s3cret")


@pytest.mark.unit
class TestSafeRedact:
    def test_redacts_then_truncates(self):
        out = safe_redact(f"abc {PHONE}", mask, 8)
        assert out == "abc [PHO"
        assert "+7" not in out and "900" not in out

    def test_truncation_after_redaction_keeps_phone_out(self):
        # если сначала обрезать, в хвосте остался бы фрагмент телефона
        out = safe_redact(f"x {PHONE}", mask, 100)
        assert out == "x [PHONE]"

    def test_redactor_exception_fails_closed(self):
        def boom(_: str) -> str:
            raise RuntimeError("ner is down")
        assert safe_redact(f"secret {PHONE}", boom, 100) == REDACTION_FAILED

    def test_redactor_non_string_fails_closed(self):
        assert safe_redact("text", lambda t: None, 100) == REDACTION_FAILED  # type: ignore[arg-type,return-value]


@pytest.mark.unit
class TestRedactValue:
    def test_scalars_pass_through(self):
        for v in (None, True, 0, 3, 1.5):
            assert redact_value(v, mask, 100) is v

    def test_string_is_redacted(self):
        assert redact_value(f"tel {PHONE}", mask, 100) == "tel [PHONE]"

    def test_other_types_stringified_and_redacted(self):
        assert redact_value((PHONE,), mask, 100) == "('[PHONE]',)"


@pytest.mark.unit
class TestSpanToEvent:
    def test_generation_event_fields(self):
        trace = make_trace()
        gen = trace.find("llm.generate")[0]
        event = span_to_event(gen, config=CFG, redactor=mask)
        assert event["type"] == EVENT_GENERATION
        assert event["id"] == f"{gen.trace_id}:{gen.span_id}"
        assert event["timestamp"] == gen.start_time
        body = event["body"]
        assert body["id"] == gen.span_id and body["traceId"] == gen.trace_id
        assert body["parentObservationId"] == gen.parent_id
        assert body["name"] == "llm.generate"
        assert body["model"] == "model-a-2025"
        assert body["modelParameters"] == {"temperature": 0.2, "max_tokens": 512}
        assert body["usage"] == {"input": 1200, "output": 300}
        assert body["promptName"] == "support_answer" and body["promptVersion"] == "7"
        assert body["level"] == LEVEL_DEFAULT
        assert body["startTime"] == gen.start_time and body["endTime"] == gen.end_time

    def test_model_falls_back_to_request_model(self):
        span = Span("llm", "tr", "sp", None, 1.0, attributes={tracing.ATTR_REQUEST_MODEL: "model-a"})
        span.end(2.0)
        body = span_to_event(span, config=CFG, redactor=mask)["body"]
        assert body["model"] == "model-a"
        assert "usage" not in body and "modelParameters" not in body
        assert "promptName" not in body

    def test_plain_span_event(self):
        trace = make_trace()
        sp = trace.find("retrieval")[0]
        event = span_to_event(sp, config=CFG, redactor=mask)
        assert event["type"] == EVENT_SPAN
        assert "model" not in event["body"] and "usage" not in event["body"]
        assert event["body"]["metadata"]["app.retrieval.count"] == 5

    def test_root_has_no_parent_and_unended_span_has_no_end_time(self):
        span = Span("api.request", "tr", "sp", None, 5.0)
        body = span_to_event(span, config=CFG, redactor=mask)["body"]
        assert "parentObservationId" not in body
        assert "endTime" not in body
        assert body["startTime"] == 5.0

    def test_generation_metadata_keeps_cost_and_kind_but_not_mapped_fields(self):
        trace = make_trace()
        gen = trace.find("llm.generate")[0]
        meta = span_to_event(gen, config=CFG_CONTENT, redactor=mask)["body"]["metadata"]
        assert meta["app.cost_rub"] == 1.5
        assert meta[tracing.ATTR_SPAN_KIND] == KIND_GENERATION
        for key in (tracing.ATTR_REQUEST_MODEL, tracing.ATTR_INPUT_TOKENS, tracing.ATTR_PROMPT_NAME,
                    tracing.ATTR_TEMPERATURE, tracing.ATTR_PROMPT_TEXT, tracing.ATTR_COMPLETION_TEXT):
            assert key not in meta

    def test_content_not_exported_by_default(self):
        trace = make_trace()
        gen = trace.find("llm.generate")[0]
        body = span_to_event(gen, config=CFG, redactor=mask)["body"]
        assert "input" not in body and "output" not in body
        assert PHONE not in json.dumps(body, ensure_ascii=False)

    def test_content_exported_redacted_when_enabled(self):
        trace = make_trace()
        gen = trace.find("llm.generate")[0]
        body = span_to_event(gen, config=CFG_CONTENT, redactor=mask)["body"]
        assert body["input"] == "Позвоните клиенту [PHONE] по заказу 42"
        assert body["output"] == "Заказ 42 доставлен"
        assert PHONE not in json.dumps(body, ensure_ascii=False)

    def test_content_truncated_to_limit(self):
        trace = make_trace()
        gen = trace.find("llm.generate")[0]
        cfg = ExportConfig(export_content=True, max_text_chars=10)
        body = span_to_event(gen, config=cfg, redactor=mask)["body"]
        assert len(body["input"]) == 10 and len(body["output"]) <= 10

    def test_error_span_level_and_message(self):
        trace = make_trace(with_error=True)
        gen = trace.find("llm.generate")[0]
        body = span_to_event(gen, config=CFG, redactor=mask)["body"]
        assert body["level"] == LEVEL_ERROR
        assert body["statusMessage"] == "RuntimeError: model timeout"

    def test_error_message_is_redacted(self):
        span = Span("tool", "tr", "sp", None, 1.0)
        span.record_exception(RuntimeError(f"no client for {PHONE}"))
        span.end(2.0)
        body = span_to_event(span, config=CFG, redactor=mask)["body"]
        assert PHONE not in body["statusMessage"] and "[PHONE]" in body["statusMessage"]

    def test_metadata_strings_are_redacted(self):
        span = Span("step", "tr", "sp", None, 1.0, attributes={"note": f"call {PHONE}", "n": 3})
        span.end(2.0)
        meta = span_to_event(span, config=CFG, redactor=mask)["body"]["metadata"]
        assert meta["note"] == "call [PHONE]" and meta["n"] == 3

    def test_redactor_failure_never_leaks_text(self):
        def boom(_: str) -> str:
            raise RuntimeError("down")
        span = Span("step", "tr", "sp", None, 1.0, attributes={"note": f"call {PHONE}"})
        span.end(2.0)
        event = span_to_event(span, config=CFG, redactor=boom)
        assert event["body"]["metadata"]["note"] == REDACTION_FAILED
        assert PHONE not in json.dumps(event, ensure_ascii=False)


@pytest.mark.unit
class TestBuildEvents:
    def test_order_and_types(self):
        trace = make_trace()
        events = build_events(trace, config=CFG, redactor=mask)
        assert [e["type"] for e in events] == [EVENT_TRACE, EVENT_SPAN, EVENT_SPAN, EVENT_GENERATION]
        assert events[0]["id"] == f"{trace.trace_id}:trace"
        assert [e["body"]["name"] for e in events[1:]] == ["api.request", "retrieval", "llm.generate"]

    def test_trace_body(self):
        trace = make_trace()
        body = build_events(trace, config=CFG_CONTENT, redactor=mask)[0]["body"]
        assert body["id"] == trace.trace_id
        assert body["name"] == "api.request"
        assert body["timestamp"] == trace.root.start_time
        assert body["release"] == "2025.11"
        assert body["sessionId"] == "sess-77"
        assert body["metadata"] == {"has_error": False, "span_count": 3}

    def test_user_is_pseudonymized(self):
        trace = make_trace()
        body = build_events(trace, config=CFG_CONTENT, redactor=mask)[0]["body"]
        assert body["userId"] == pseudonymize_user("client-42", "s3cret")
        assert "client-42" not in json.dumps(build_events(trace, config=CFG_CONTENT, redactor=mask))

    def test_user_not_exported_without_salt(self):
        trace = make_trace()
        events = build_events(trace, config=ExportConfig(), redactor=mask)
        assert "userId" not in events[0]["body"]
        assert "release" not in events[0]["body"]
        assert "client-42" not in json.dumps(events)

    def test_session_and_user_never_in_span_metadata(self):
        trace = make_trace()
        events = build_events(trace, config=CFG_CONTENT, redactor=mask)
        meta = events[1]["body"]["metadata"]
        assert ATTR_SESSION_ID not in meta and ATTR_USER_ID not in meta
        assert meta["app.channel"] == "chat"

    def test_trace_has_error_flag(self):
        trace = make_trace(with_error=True)
        assert build_events(trace, config=CFG, redactor=mask)[0]["body"]["metadata"]["has_error"] is True

    def test_trace_io_only_when_content_enabled_and_masked(self):
        trace = make_trace()
        off = build_events(trace, config=CFG, redactor=mask)[0]["body"]
        assert "input" not in off and "output" not in off
        on = build_events(trace, config=CFG_CONTENT, redactor=mask)[0]["body"]
        assert on["input"] == "Где мой заказ? Телефон [PHONE]"
        assert on["output"] == "Заказ 42 доставлен"

    def test_no_phone_anywhere_in_payload(self):
        trace = make_trace(with_error=True)
        payload = json.dumps(build_events(trace, config=CFG_CONTENT, redactor=mask), ensure_ascii=False)
        assert PHONE not in payload and "900 123" not in payload

    def test_empty_trace(self):
        assert build_events(tracing.Trace("x"), config=CFG, redactor=mask) == []

    def test_events_are_json_serializable_and_deterministic(self):
        trace = make_trace()
        a = build_events(trace, config=CFG_CONTENT, redactor=mask)
        b = build_events(trace, config=CFG_CONTENT, redactor=mask)
        assert a == b
        json.dumps(a)
        assert len({e["id"] for e in a}) == len(a)


def make_run():
    ok = CaseResult(case_id="c1", scores=(MetricScore("faithfulness", 0.9, True, "ok"),
                                          MetricScore("relevance", 0.4, False, f"не по теме, клиент {PHONE}")),
                    metadata={"trace_id": "tr-1"})
    bad = CaseResult(case_id="c2", error="TimeoutError: model", metadata={})
    plain = CaseResult(case_id="c3", scores=(MetricScore("faithfulness", 1.0),))
    return EvalRun(run_id="run-9", system=SystemVersion("p7", "model-a"), dataset_version="v3",
                   results=(ok, bad, plain))


@pytest.mark.unit
class TestScores:
    def test_score_id_deterministic_and_distinct(self):
        a = make_score_id("tr", "faithfulness", run_id="r1")
        assert a == make_score_id("tr", "faithfulness", run_id="r1")
        assert a != make_score_id("tr", "faithfulness", run_id="r2")
        assert a != make_score_id("tr", "relevance", run_id="r1")
        assert a != make_score_id("tr", "faithfulness", observation_id="sp", run_id="r1")

    def test_score_to_event(self):
        score = Score("tr-1", "eval.relevance", 0.4, comment=f"клиент {PHONE}", observation_id="sp-2",
                      source=SOURCE_EVAL, score_id="abc")
        event = score_to_event(score, redactor=mask)
        assert event["type"] == EVENT_SCORE and event["id"] == "score:abc"
        body = event["body"]
        assert body["id"] == "abc" and body["traceId"] == "tr-1" and body["name"] == "eval.relevance"
        assert body["value"] == 0.4 and body["dataType"] == SCORE_NUMERIC and body["source"] == SOURCE_EVAL
        assert body["observationId"] == "sp-2"
        assert body["comment"] == "клиент [PHONE]"

    def test_score_to_event_generates_id_and_omits_empty_fields(self):
        event = score_to_event(Score("tr-1", "user.feedback", 1.0), redactor=mask)
        body = event["body"]
        assert body["id"] == make_score_id("tr-1", "user.feedback")
        assert event["id"] == f"score:{body['id']}"
        assert "comment" not in body and "observationId" not in body

    def test_case_result_to_scores(self):
        run = make_run()
        scores = scores_from_case_result(run.results[0], run_id="run-9")
        assert [s.name for s in scores] == ["eval.faithfulness", "eval.relevance"]
        assert [s.value for s in scores] == [0.9, 0.4]
        assert all(s.trace_id == "tr-1" and s.data_type == SCORE_NUMERIC and s.source == SOURCE_EVAL for s in scores)
        assert scores[0].comment == "ok"
        assert scores[0].score_id == make_score_id("tr-1", "eval.faithfulness", run_id="run-9")

    def test_explicit_trace_id_wins_over_metadata(self):
        run = make_run()
        scores = scores_from_case_result(run.results[0], trace_id="tr-explicit")
        assert {s.trace_id for s in scores} == {"tr-explicit"}

    def test_no_trace_id_means_no_scores(self):
        run = make_run()
        assert scores_from_case_result(run.results[2]) == []

    def test_error_becomes_boolean_score(self):
        run = make_run()
        scores = scores_from_case_result(run.results[1], trace_id="tr-2", run_id="run-9")
        assert len(scores) == 1
        s = scores[0]
        assert s.name == "eval.error" and s.value == 1.0 and s.data_type == SCORE_BOOLEAN
        assert s.comment == "TimeoutError: model"

    def test_custom_prefix(self):
        run = make_run()
        scores = scores_from_case_result(run.results[0], prefix="judge.")
        assert scores[0].name == "judge.faithfulness"

    def test_scores_from_run_uses_mapping_then_metadata(self):
        run = make_run()
        scores = scores_from_run(run, {"c2": "tr-2", "c3": "tr-3"})
        assert [(s.trace_id, s.name) for s in scores] == [
            ("tr-1", "eval.faithfulness"), ("tr-1", "eval.relevance"),
            ("tr-2", "eval.error"), ("tr-3", "eval.faithfulness"),
        ]
        assert all(s.score_id == make_score_id(s.trace_id, s.name, run_id="run-9") for s in scores)

    def test_scores_from_run_without_mapping_skips_unlinked_cases(self):
        run = make_run()
        scores = scores_from_run(run)
        assert {s.trace_id for s in scores} == {"tr-1"} and len(scores) == 2

    def test_mapping_overrides_metadata_trace_id(self):
        run = make_run()
        scores = scores_from_run(run, {"c1": "tr-new"})
        assert {s.trace_id for s in scores} == {"tr-new"}


def ev(n: int, tag: str = "e") -> list[dict]:
    return [{"id": f"{tag}-{i}"} for i in range(n)]


def make_exporter(client=None, clock=None, **kw):
    client = client or FakeClient()
    clock = clock or ManualClock(0.0)
    return BufferedExporter(client, clock=clock, **kw), client, clock


@pytest.mark.unit
class TestBufferedExporter:
    def test_validation(self):
        c = FakeClient()
        for bad in ({"max_events": 0}, {"batch_size": 0}, {"max_age_s": 0}, {"backoff_base_s": 0},
                    {"backoff_base_s": 5, "backoff_max_s": 1}):
            with pytest.raises(ValueError):
                BufferedExporter(c, **bad)

    def test_enqueue_does_not_touch_client(self):
        exp, client, _ = make_exporter()
        assert exp.enqueue(ev(3)) is True
        assert exp.pending_events == 3 and client.calls == 0

    def test_empty_enqueue_is_noop(self):
        exp, _, _ = make_exporter()
        assert exp.enqueue([]) is True and exp.pending_events == 0

    def test_flush_sends_everything_in_order(self):
        exp, client, _ = make_exporter(batch_size=100)
        exp.enqueue(ev(2, "a"))
        exp.enqueue(ev(3, "b"))
        assert exp.flush() == 5
        assert [e["id"] for e in client.events] == ["a-0", "a-1", "b-0", "b-1", "b-2"]
        assert exp.pending_events == 0 and exp.sent_events == 5

    def test_batches_respect_size_and_keep_traces_whole(self):
        exp, client, _ = make_exporter(batch_size=5)
        for tag in "abc":
            exp.enqueue(ev(3, tag))
        exp.flush()
        assert [len(b) for b in client.batches] == [3, 3, 3]  # 3+3 > 5: единицы не режутся

    def test_batch_packs_small_items_together(self):
        exp, client, _ = make_exporter(batch_size=6)
        for tag in "abc":
            exp.enqueue(ev(3, tag))
        exp.flush()
        assert [len(b) for b in client.batches] == [6, 3]

    def test_oversized_item_goes_alone(self):
        exp, client, _ = make_exporter(batch_size=2)
        exp.enqueue(ev(5, "big"))
        exp.enqueue(ev(1, "small"))
        exp.flush()
        assert [len(b) for b in client.batches] == [5, 1]

    def test_failure_keeps_data_and_does_not_raise(self):
        exp, client, _ = make_exporter(client=FakeClient(always_fail=True))
        exp.enqueue(ev(4))
        assert exp.flush() == 0
        assert exp.pending_events == 4 and exp.send_errors == 1 and exp.consecutive_failures == 1

    def test_backoff_skips_client_until_time_passes(self):
        exp, client, clock = make_exporter(client=FakeClient(fail_times=1), backoff_base_s=2.0)
        exp.enqueue(ev(2))
        exp.flush()
        assert client.calls == 1 and exp.next_attempt_at == 2.0
        clock.advance(1.0)
        assert exp.flush() == 0 and client.calls == 1       # ещё рано: клиент не вызывается
        clock.advance(1.0)
        assert exp.flush() == 2 and client.calls == 2
        assert exp.consecutive_failures == 0 and exp.next_attempt_at == 0.0

    def test_backoff_grows_exponentially_and_is_capped(self):
        exp, client, clock = make_exporter(client=FakeClient(always_fail=True), backoff_base_s=1.0, backoff_max_s=5.0,
                                           max_age_s=10_000.0)
        exp.enqueue(ev(1))
        delays = []
        for _ in range(5):
            clock.advance(100)
            before = clock()
            exp.flush()
            delays.append(exp.next_attempt_at - before)
        assert delays == [1.0, 2.0, 4.0, 5.0, 5.0]

    def test_failed_batch_returns_in_original_order(self):
        exp, client, clock = make_exporter(client=FakeClient(fail_times=1), batch_size=3, max_age_s=10_000.0)
        exp.enqueue(ev(2, "a"))
        exp.enqueue(ev(2, "b"))
        exp.enqueue(ev(2, "c"))
        exp.flush()
        clock.advance(1000)
        exp.flush()
        assert [e["id"] for e in client.events] == ["a-0", "a-1", "b-0", "b-1", "c-0", "c-1"]

    def test_force_ignores_backoff(self):
        exp, client, _ = make_exporter(client=FakeClient(fail_times=1), backoff_base_s=60.0)
        exp.enqueue(ev(2))
        exp.flush()
        assert exp.flush() == 0
        assert exp.flush(force=True) == 2

    def test_close_flushes_despite_backoff(self):
        exp, client, _ = make_exporter(client=FakeClient(fail_times=1), backoff_base_s=60.0)
        exp.enqueue(ev(2))
        exp.flush()
        assert exp.close() == 2

    def test_overflow_drops_oldest_whole_items(self):
        exp, client, _ = make_exporter(max_events=7)
        exp.enqueue(ev(3, "a"))
        exp.enqueue(ev(3, "b"))
        assert exp.enqueue(ev(3, "c")) is True
        assert exp.dropped_overflow == 3 and exp.pending_events == 6
        exp.flush()
        assert [e["id"][0] for e in client.events] == ["b", "b", "b", "c", "c", "c"]

    def test_item_larger_than_buffer_is_rejected(self):
        exp, _, _ = make_exporter(max_events=4)
        exp.enqueue(ev(2, "a"))
        assert exp.enqueue(ev(5, "big")) is False
        assert exp.dropped_overflow == 5 and exp.pending_events == 2

    def test_buffer_is_bounded_while_platform_is_down(self):
        exp, client, clock = make_exporter(client=FakeClient(always_fail=True), max_events=20)
        for i in range(100):
            exp.enqueue(ev(4, f"t{i}"))
            clock.advance(0.01)
            exp.flush()
        assert exp.pending_events <= 20
        assert exp.dropped_overflow + exp.pending_events == 400

    def test_expired_items_are_dropped_on_flush(self):
        exp, client, clock = make_exporter(max_age_s=60.0)
        exp.enqueue(ev(2, "old"))
        clock.advance(61.0)
        exp.enqueue(ev(1, "new"))
        assert exp.flush() == 1
        assert [e["id"] for e in client.events] == ["new-0"]
        assert exp.dropped_expired == 2

    def test_item_exactly_at_max_age_is_kept(self):
        exp, client, clock = make_exporter(max_age_s=60.0)
        exp.enqueue(ev(2))
        clock.advance(60.0)
        assert exp.flush() == 2 and exp.dropped_expired == 0

    def test_recovery_after_outage_sends_pending_and_new(self):
        exp, client, clock = make_exporter(client=FakeClient(fail_times=2), backoff_base_s=1.0)
        exp.enqueue(ev(2, "a"))
        exp.flush()
        clock.advance(10)
        exp.enqueue(ev(2, "b"))
        exp.flush()
        clock.advance(10)
        exp.flush()
        assert [e["id"] for e in client.events] == ["a-0", "a-1", "b-0", "b-1"]

    def test_enqueue_from_inside_send_is_not_blocked(self):
        holder = {}

        class Reentrant(FakeClient):
            def send_batch(self, events):
                if "accepted" not in holder:   # только при первой отправке
                    holder["accepted"] = holder["exp"].enqueue(ev(1, "late"))   # зависнет, если буфер заблокирован
                super().send_batch(events)

        exp, client, _ = make_exporter(client=Reentrant())
        holder["exp"] = exp
        exp.enqueue(ev(2))
        exp.flush()
        assert holder["accepted"] is True
        assert exp.pending_events == 0 and exp.sent_events == 3   # поздняя единица ушла в том же вызове flush

    def test_concurrent_flush_is_rejected(self):
        holder = {}

        class Nested(FakeClient):
            def send_batch(self, events):
                holder["inner"] = holder["exp"].flush()
                super().send_batch(events)

        exp, client, _ = make_exporter(client=Nested())
        holder["exp"] = exp
        exp.enqueue(ev(2))
        assert exp.flush() == 2
        assert holder["inner"] == 0

    def test_threads_do_not_lose_events(self):
        exp, client, _ = make_exporter(max_events=100_000)

        def worker(k: int) -> None:
            for i in range(200):
                exp.enqueue(ev(2, f"{k}-{i}"))

        threads = [threading.Thread(target=worker, args=(k,)) for k in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert exp.pending_events == 3200
        assert exp.flush() == 3200 and len(client.events) == 3200


@pytest.mark.unit
class TestLangfuseSink:
    def make(self, client=None, **kw):
        exp, client, clock = make_exporter(client=client)
        sink = LangfuseSink(exp, redactor=mask, config=kw.get("config", CFG_CONTENT))
        return sink, exp, client, clock

    def test_export_buffers_without_network(self):
        sink, exp, client, _ = self.make()
        sink.export(make_trace())
        assert client.calls == 0 and exp.pending_events == 4 and sink.exported_traces == 1

    def test_export_then_flush_delivers_masked_events(self):
        sink, exp, client, _ = self.make()
        sink.export(make_trace())
        exp.flush()
        payload = json.dumps(client.events, ensure_ascii=False)
        assert PHONE not in payload and "[PHONE]" in payload
        assert [e["type"] for e in client.events][0] == EVENT_TRACE

    def test_build_failure_is_swallowed(self):
        class Broken:
            trace_id = "x"

            @property
            def spans(self):
                raise RuntimeError("corrupted")

        sink, exp, _, _ = self.make()
        sink.export(Broken())  # type: ignore[arg-type]
        assert sink.build_errors == 1 and sink.exported_traces == 0 and exp.pending_events == 0

    def test_empty_trace_is_not_counted(self):
        sink, exp, _, _ = self.make()
        sink.export(tracing.Trace("x"))
        assert sink.exported_traces == 0 and exp.pending_events == 0

    def test_rejected_by_buffer_is_not_counted(self):
        exp, _, _ = make_exporter(max_events=2)
        sink = LangfuseSink(exp, redactor=mask, config=CFG)
        sink.export(make_trace())
        assert sink.exported_traces == 0 and exp.dropped_overflow == 4

    def test_submit_scores(self):
        sink, exp, client, _ = self.make()
        run = make_run()
        scores = scores_from_run(run, {"c2": "tr-2"})
        assert sink.submit_scores(scores) == len(scores) == 3
        exp.flush()
        assert [e["type"] for e in client.events] == [EVENT_SCORE] * 3
        assert PHONE not in json.dumps(client.events, ensure_ascii=False)

    def test_submit_scores_empty(self):
        sink, exp, _, _ = self.make()
        assert sink.submit_scores([]) == 0 and exp.pending_events == 0

    def test_broken_score_is_skipped(self):
        sink, exp, client, _ = self.make()
        good = Score("tr-1", "user.feedback", 1.0)
        assert sink.submit_scores([object(), good]) == 1  # type: ignore[list-item]
        assert exp.pending_events == 1


@pytest.mark.unit
class TestWithTracer:
    def test_request_is_unaffected_by_platform_outage(self):
        client = FakeClient(always_fail=True)
        exp = BufferedExporter(client, clock=ManualClock(0.0))
        sink = LangfuseSink(exp, redactor=mask, config=CFG)
        tracer = Tracer([sink], clock=ManualClock(1000.0), new_id=sequential_ids("t"))
        with tracer.span("api.request", kind=KIND_REQUEST):
            with tracer.span("llm.generate", kind=KIND_GENERATION) as gen:
                set_llm_attributes(gen, request_model="model-a", input_tokens=10, output_tokens=5)
        assert tracer.export_errors == 0
        assert exp.flush() == 0          # платформа недоступна — данные остаются в буфере
        assert exp.pending_events == 3 and client.calls == 1

    def test_end_to_end_delivery(self):
        client = FakeClient()
        exp = BufferedExporter(client, clock=ManualClock(0.0))
        sink = LangfuseSink(exp, redactor=mask, config=CFG)
        tracer = Tracer([sink], clock=ManualClock(1000.0), new_id=sequential_ids("t"))
        with tracer.span("api.request", kind=KIND_REQUEST):
            pass
        exp.flush()
        assert [e["type"] for e in client.events] == [EVENT_TRACE, EVENT_SPAN]

    def test_unsampled_trace_never_reaches_buffer(self):
        client = FakeClient()
        exp = BufferedExporter(client, clock=ManualClock(0.0))
        sink = LangfuseSink(exp, redactor=mask, config=CFG)
        tracer = Tracer([sink], clock=ManualClock(1000.0), new_id=sequential_ids("t"), sample_rate=0.0)
        with tracer.span("api.request"):
            pass
        assert exp.pending_events == 0


@pytest.mark.integration
class TestLangfuseIntegration:
    def test_with_real_langfuse(self):
        pytest.skip("Требует развёрнутый Langfuse и адаптер SDK под вашу версию — запускать вручную")
