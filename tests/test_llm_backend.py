import asyncio
import json

import httpx
import pytest

from app.llm.backend import (
    HEALTH_DEGRADED,
    HEALTH_DOWN,
    HEALTH_OK,
    STREAM_DONE,
    BackendConnectionError,
    BackendError,
    BackendProtocolError,
    BackendTimeoutError,
    ChatMessage,
    Completion,
    GenerationParams,
    HealthStatus,
    InferenceBackend,
    ModelInfo,
    OpenAICompatBackend,
    StreamChunk,
    Usage,
    as_messages,
    collect_stream,
    map_http_error,
    parse_retry_after,
)
from app.reliability.deadline import (
    DEADLINE_HEADER,
    RequestDeadlineExceeded,
    request_deadline,
)
from app.reliability.vtime import now, run_virtual
from app.routing.fallback import (
    KIND_CONNECTION,
    KIND_CONTENT_POLICY,
    KIND_CONTEXT_LENGTH,
    KIND_TIMEOUT,
    ProviderError,
)

MODEL = "qwen2.5-7b-instruct"


# ---------------------------------------------------------------------------
# Помощники: записанные ответы сервера и MockTransport
# ---------------------------------------------------------------------------


def chat_body(text="Возврат оформлен", finish="stop", prompt=12, completion=5):
    return {
        "id": "chatcmpl-1",
        "model": MODEL,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish}],
        "usage": {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion},
    }


def sse_event(delta=None, finish=None, usage=None):
    event = {"id": "c1", "choices": []}
    if delta is not None or finish is not None:
        event["choices"] = [{"index": 0, "delta": ({"content": delta} if delta is not None else {}),
                             "finish_reason": finish}]
    if usage is not None:
        event["usage"] = usage
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n".encode()


DONE = b"data: [DONE]\n\n"


class TimedStream(httpx.AsyncByteStream):
    """Тело ответа, части которого приходят в заданные моменты виртуального времени."""

    def __init__(self, parts):
        self.parts = parts  # [(пауза_перед_частью_с, bytes)]

    async def __aiter__(self):
        for pause, data in self.parts:
            if pause:
                await asyncio.sleep(pause)
            yield data


class Recorder:
    def __init__(self, respond):
        self.respond = respond
        self.requests = []

    async def __call__(self, request):
        self.requests.append(request)
        result = self.respond(request)
        if asyncio.iscoroutine(result):
            result = await result
        return result

    @property
    def last_json(self):
        return json.loads(self.requests[-1].content)


def make(handler, **kwargs):
    rec = handler if isinstance(handler, Recorder) else Recorder(handler)
    backend = OpenAICompatBackend(
        MODEL, base_url="http://llm.local:8000", transport=httpx.MockTransport(rec), **kwargs
    )
    return backend, rec


def ok_handler(text="Возврат оформлен", **kw):
    return lambda request: httpx.Response(200, json=chat_body(text, **kw))


# ---------------------------------------------------------------------------
# Типы
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestTypes:
    def test_chat_message(self):
        m = ChatMessage("user", "привет")
        assert m.to_dict() == {"role": "user", "content": "привет"}
        with pytest.raises(ValueError):
            ChatMessage("robot", "x")
        with pytest.raises(TypeError):
            ChatMessage("user", 5)  # type: ignore[arg-type]

    def test_as_messages(self):
        assert as_messages("вопрос") == (ChatMessage("user", "вопрос"),)
        msgs = [ChatMessage("system", "s"), ChatMessage("user", "u")]
        assert as_messages(msgs) == tuple(msgs)
        for bad in ("", "   ", []):
            with pytest.raises(ValueError):
                as_messages(bad)
        with pytest.raises(TypeError):
            as_messages(["строка"])  # type: ignore[list-item]

    def test_params_fields(self):
        assert GenerationParams().to_fields() == {}
        p = GenerationParams(max_tokens=64, temperature=0.0, top_p=0.9, stop=["\n\n"], seed=7, extra={"top_k": 40})
        assert p.to_fields() == {
            "max_tokens": 64, "temperature": 0.0, "top_p": 0.9, "stop": ["\n\n"], "seed": 7, "top_k": 40,
        }
        assert p.stop == ("\n\n",)

    def test_params_zero_temperature_is_kept(self):
        assert GenerationParams(temperature=0.0).to_fields() == {"temperature": 0.0}

    def test_params_validation(self):
        for kwargs in ({"max_tokens": 0}, {"max_tokens": -5}, {"temperature": -0.1}, {"max_tokens": True}):
            with pytest.raises(ValueError):
                GenerationParams(**kwargs)
        with pytest.raises(TypeError):
            GenerationParams(stop="END")  # type: ignore[arg-type]

    def test_params_extra_is_copied_and_readonly(self):
        raw = {"top_k": 40}
        p = GenerationParams(extra=raw)
        raw["top_k"] = 1
        assert p.extra["top_k"] == 40
        with pytest.raises(TypeError):
            p.extra["x"] = 1  # type: ignore[index]

    def test_usage_and_completion(self):
        assert Usage(10, 5).total_tokens == 15
        assert Completion("a", finish_reason="length").truncated is True
        assert Completion("a").truncated is False

    def test_model_info_fits(self):
        info = ModelInfo(MODEL, context_tokens=8192)
        assert info.max_prompt_tokens(1024) == 7168
        assert info.fits(7168, 1024) is True
        assert info.fits(7169, 1024) is False
        assert info.max_prompt_tokens(10_000) == 0
        unknown = ModelInfo(MODEL)
        assert unknown.max_prompt_tokens(100) is None
        assert unknown.fits(10**9) is True

    def test_model_info_validation(self):
        with pytest.raises(ValueError):
            ModelInfo(" ")
        with pytest.raises(ValueError):
            ModelInfo(MODEL, context_tokens=0)
        info = ModelInfo(MODEL, extra={"a": 1})
        with pytest.raises(TypeError):
            info.extra["b"] = 2  # type: ignore[index]

    def test_health_status(self):
        assert HealthStatus(HEALTH_OK).ready is True
        assert HealthStatus(HEALTH_OK, model_loaded=True).ready is True
        assert HealthStatus(HEALTH_OK, model_loaded=False).ready is False
        assert HealthStatus(HEALTH_DEGRADED).ready is False
        assert HealthStatus(HEALTH_DOWN).ready is False
        with pytest.raises(ValueError):
            HealthStatus("maybe")


# ---------------------------------------------------------------------------
# Ошибки и маппинг HTTP
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestErrors:
    def test_backend_error_is_provider_error(self):
        err = BackendError("x", status=503, retry_after_s=2.0, backend="vllm")
        assert isinstance(err, ProviderError)
        assert (err.status, err.kind, err.retry_after_s, err.backend) == (503, None, 2.0, "vllm")
        assert str(err) == "x"

    def test_default_messages(self):
        assert str(BackendError(status=500)) == "HTTP 500"
        assert str(BackendError(kind="weird")) == "weird"
        assert str(BackendError()) == "backend error"

    def test_subclasses_have_kinds(self):
        t = BackendTimeoutError(budget_s=3.0, deadline_limited=True, partial_text="ab", tokens_emitted=2)
        assert t.kind == KIND_TIMEOUT and t.status is None
        assert (t.budget_s, t.deadline_limited, t.partial_text, t.tokens_emitted) == (3.0, True, "ab", 2)
        c = BackendConnectionError(partial_text="x")
        assert c.kind == KIND_CONNECTION and c.status is None and c.partial_text == "x"
        p = BackendProtocolError()
        assert p.status == 502 and p.kind is None

    def test_parse_retry_after(self):
        assert parse_retry_after("2") == 2.0
        assert parse_retry_after(" 0.5 ") == 0.5
        assert parse_retry_after("0") == 0.0
        for bad in (None, "", "soon", "-1", "nan", "inf", "Wed, 21 Oct 2026 07:28:00 GMT"):
            assert parse_retry_after(bad) is None

    def test_429_with_retry_after(self):
        err = map_http_error(429, '{"error": {"message": "slow down"}}', {"Retry-After": "2"}, backend="b")
        assert (err.status, err.retry_after_s, err.kind, err.backend) == (429, 2.0, None, "b")
        assert "slow down" in str(err)

    def test_retry_after_header_is_case_insensitive_and_only_for_429_503(self):
        assert map_http_error(503, "", {"retry-after": "5"}).retry_after_s == 5.0
        assert map_http_error(500, "", {"Retry-After": "5"}).retry_after_s is None
        assert map_http_error(429, "").retry_after_s is None

    def test_context_length(self):
        body = json.dumps({"error": {"message": "This model's maximum context length is 4096 tokens. "
                                                "However, you requested 5000 tokens", "type": "BadRequestError"}})
        assert map_http_error(400, body).kind == KIND_CONTEXT_LENGTH
        body = json.dumps({"error": {"message": "x", "code": "context_length_exceeded"}})
        assert map_http_error(400, body).kind == KIND_CONTEXT_LENGTH
        assert map_http_error(400, json.dumps({"error": {"message": "bad field"}})).kind is None

    def test_content_policy(self):
        body = json.dumps({"error": {"message": "blocked", "code": "content_filter"}})
        err = map_http_error(400, body)
        assert err.kind == KIND_CONTENT_POLICY and err.status == 400

    def test_plain_statuses_keep_status_only(self):
        for status in (401, 403, 404, 422, 500, 502, 503, 529):
            err = map_http_error(status, "boom")
            assert err.status == status and err.kind is None

    def test_body_formats(self):
        assert "oops" in str(map_http_error(500, '{"detail": "oops"}'))
        assert "plain text" in str(map_http_error(500, "plain text"))
        assert str(map_http_error(500, "")) == "HTTP 500"

    def test_long_body_is_truncated(self):
        assert len(str(map_http_error(500, "x" * 5000))) < 300


# ---------------------------------------------------------------------------
# generate
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestGenerate:
    def test_success_and_request_shape(self):
        async def scenario():
            backend, rec = make(ok_handler("Возврат оформлен"), api_key="sk-local")
            result = await backend.generate("Верни деньги", params=GenerationParams(max_tokens=32, temperature=0.0))
            return result, rec

        result, rec = run_virtual(scenario())
        assert result.text == "Возврат оформлен"
        assert result.usage == Usage(12, 5)
        assert result.model == MODEL and result.finish_reason == "stop"
        assert result.backend == f"openai_compat:{MODEL}"
        req = rec.requests[0]
        assert req.method == "POST" and req.url.path == "/v1/chat/completions"
        assert req.headers["authorization"] == "Bearer sk-local"
        assert DEADLINE_HEADER.lower() not in req.headers
        assert rec.last_json == {
            "model": MODEL,
            "messages": [{"role": "user", "content": "Верни деньги"}],
            "max_tokens": 32,
            "temperature": 0.0,
            "stream": False,
        }

    def test_messages_and_payload_defaults(self):
        async def scenario():
            backend, rec = make(ok_handler(), payload_defaults={"top_k": 20, "temperature": 0.7})
            await backend.generate(
                [ChatMessage("system", "Ты оператор"), ChatMessage("user", "Привет")],
                params=GenerationParams(temperature=0.1),
            )
            return rec.last_json

        body = run_virtual(scenario())
        assert body["messages"][0] == {"role": "system", "content": "Ты оператор"}
        assert body["top_k"] == 20
        assert body["temperature"] == 0.1  # параметры вызова сильнее значений по умолчанию

    def test_null_content_and_length(self):
        async def scenario():
            data = chat_body(None, finish="length")
            backend, _ = make(lambda r: httpx.Response(200, json=data))
            return await backend.generate("q")

        result = run_virtual(scenario())
        assert result.text == "" and result.truncated

    def test_latency_measured_on_loop_clock(self):
        async def slow(request):
            await asyncio.sleep(1.5)
            return httpx.Response(200, json=chat_body())

        async def scenario():
            backend, _ = make(slow)
            return await backend.generate("q")

        assert run_virtual(scenario()).latency_s == pytest.approx(1.5)

    def test_http_errors_are_mapped(self):
        async def scenario(status, headers=None, body=None):
            backend, _ = make(lambda r: httpx.Response(status, headers=headers or {}, json=body or {}))
            try:
                await backend.generate("q")
            except BackendError as exc:
                return exc

        err = run_virtual(scenario(429, {"Retry-After": "3"}, {"error": {"message": "limit"}}))
        assert (err.status, err.retry_after_s) == (429, 3.0)
        err = run_virtual(scenario(503))
        assert err.status == 503
        err = run_virtual(scenario(400, None, {"error": {"message": "maximum context length is 8192 tokens"}}))
        assert err.status == 400 and err.kind == KIND_CONTEXT_LENGTH

    def test_connection_error(self):
        def refuse(request):
            raise httpx.ConnectError("refused", request=request)

        async def scenario():
            backend, _ = make(refuse)
            try:
                await backend.generate("q")
            except BackendError as exc:
                return exc

        err = run_virtual(scenario())
        assert isinstance(err, BackendConnectionError) and err.kind == KIND_CONNECTION

    def test_httpx_timeout_is_timeout_error(self):
        def late(request):
            raise httpx.ReadTimeout("read", request=request)

        async def scenario():
            backend, _ = make(late)
            try:
                await backend.generate("q")
            except BackendError as exc:
                return exc

        err = run_virtual(scenario())
        assert isinstance(err, BackendTimeoutError) and err.kind == KIND_TIMEOUT

    def test_broken_bodies_are_protocol_errors(self):
        async def scenario(handler):
            backend, _ = make(handler)
            try:
                await backend.generate("q")
            except BackendError as exc:
                return exc

        for handler in (
            lambda r: httpx.Response(200, content=b"<html>proxy</html>"),
            lambda r: httpx.Response(200, json={"choices": []}),
            lambda r: httpx.Response(200, json={"result": "no choices"}),
        ):
            err = run_virtual(scenario(handler))
            assert isinstance(err, BackendProtocolError) and err.status == 502

    def test_hang_times_out_at_default_timeout(self):
        async def hang(request):
            await asyncio.sleep(10_000)

        async def scenario():
            backend, _ = make(hang, default_timeout_s=12.0)
            try:
                await backend.generate("q")
            except BackendTimeoutError as exc:
                return exc, now()

        err, at = run_virtual(scenario())
        assert at == pytest.approx(12.0)
        assert err.budget_s == 12.0 and err.deadline_limited is False

    def test_timeout_follows_remaining_deadline(self):
        async def hang(request):
            await asyncio.sleep(10_000)

        async def scenario():
            backend, rec = make(hang, default_timeout_s=30.0)
            with request_deadline(5.0):
                await asyncio.sleep(1.0)
                try:
                    await backend.generate("q")
                except BackendTimeoutError as exc:
                    return exc, now(), rec

        err, at, rec = run_virtual(scenario())
        assert at == pytest.approx(5.0)  # остаток 4 с к моменту вызова, а не 30
        assert err.budget_s == pytest.approx(4.0) and err.deadline_limited is True

    def test_stage_share_and_reserve(self):
        async def hang(request):
            await asyncio.sleep(10_000)

        async def scenario():
            backend, _ = make(hang, default_timeout_s=30.0, stage_share=0.5, reserve_s=2.0)
            with request_deadline(10.0):
                try:
                    await backend.generate("q")
                except BackendTimeoutError as exc:
                    return exc

        err = run_virtual(scenario())
        assert err.budget_s == pytest.approx(4.0)  # (10 - 2) * 0.5

    def test_deadline_header_is_sent(self):
        async def scenario():
            backend, rec = make(ok_handler())
            with request_deadline(8.0):
                await asyncio.sleep(2.0)
                await backend.generate("q")
            return rec.requests[0].headers[DEADLINE_HEADER.lower()]

        value = run_virtual(scenario())
        assert 5500 <= int(value) <= 6000  # около 6000 мс остатка

    def test_no_time_left_means_no_http_call(self):
        async def scenario():
            backend, rec = make(ok_handler())
            with request_deadline(1.0):
                await asyncio.sleep(0.8)
                with pytest.raises(RequestDeadlineExceeded):
                    await backend.generate("q")
            return rec

        assert run_virtual(scenario()).requests == []

    def test_empty_prompt_rejected_before_network(self):
        async def scenario():
            backend, rec = make(ok_handler())
            with pytest.raises(ValueError):
                await backend.generate("  ")
            return rec

        assert run_virtual(scenario()).requests == []

    def test_cancellation_is_not_swallowed(self):
        async def hang(request):
            await asyncio.sleep(10_000)

        async def scenario():
            backend, _ = make(hang)
            task = asyncio.ensure_future(backend.generate("q"))
            await asyncio.sleep(1.0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        run_virtual(scenario())


# ---------------------------------------------------------------------------
# stream
# ---------------------------------------------------------------------------


def sse_response(parts, status=200):
    return httpx.Response(status, headers={"content-type": "text/event-stream"}, stream=TimedStream(parts))


async def drain(backend, prompt="q", **kw):
    chunks = []
    async for chunk in backend.stream(prompt, **kw):
        chunks.append(chunk)
    return chunks


@pytest.mark.unit
class TestStream:
    def full_stream(self):
        return [
            (0, sse_event("")),
            (0, sse_event("Возврат ")),
            (0, sse_event("оформлен")),
            (0, sse_event(finish="stop")),
            (0, sse_event(usage={"prompt_tokens": 12, "completion_tokens": 2})),
            (0, DONE),
        ]

    def test_chunks_and_payload(self):
        async def scenario():
            backend, rec = make(lambda r: sse_response(self.full_stream()))
            chunks = await drain(backend, params=GenerationParams(max_tokens=16))
            return chunks, rec

        chunks, rec = run_virtual(scenario())
        assert "".join(c.delta for c in chunks) == "Возврат оформлен"
        assert chunks[-2].finish_reason == "stop"
        assert chunks[-1].usage == Usage(12, 2)
        body = rec.last_json
        assert body["stream"] is True
        assert body["stream_options"] == {"include_usage": True}
        assert body["max_tokens"] == 16

    def test_comments_blank_lines_and_crlf(self):
        parts = [(0, b": keep-alive\r\n\r\n"), (0, sse_event("a").replace(b"\n", b"\r\n")), (0, sse_event("b")),
                 (0, b"event: ping\n\n"), (0, sse_event(finish="stop")), (0, DONE)]

        async def scenario():
            backend, _ = make(lambda r: sse_response(parts))
            return await drain(backend)

        assert "".join(c.delta for c in run_virtual(scenario())) == "ab"

    def test_event_split_across_network_chunks(self):
        raw = sse_event("раз") + sse_event(finish="stop") + DONE
        parts = [(0, raw[:7]), (0, raw[7:30]), (0, raw[30:])]

        async def scenario():
            backend, _ = make(lambda r: sse_response(parts))
            return await drain(backend)

        assert "".join(c.delta for c in run_virtual(scenario())) == "раз"

    def test_collect_stream(self):
        async def scenario():
            backend, _ = make(lambda r: sse_response(self.full_stream()))
            return await collect_stream(backend.stream("q"), model=MODEL, backend=backend.name)

        result = run_virtual(scenario())
        assert result.text == "Возврат оформлен"
        assert result.finish_reason == "stop" and result.usage == Usage(12, 2)
        assert result.model == MODEL

    def test_http_error_on_open(self):
        async def scenario():
            backend, _ = make(lambda r: httpx.Response(429, headers={"Retry-After": "1"}, json={"error": {"message": "x"}}))
            try:
                await drain(backend)
            except BackendError as exc:
                return exc

        err = run_virtual(scenario())
        assert err.status == 429 and err.retry_after_s == 1.0

    def test_cut_stream_without_done(self):
        parts = [(0, sse_event("Возврат ")), (0, sse_event("оформ"))]

        async def scenario():
            backend, _ = make(lambda r: sse_response(parts))
            got = []
            try:
                async for chunk in backend.stream("q"):
                    got.append(chunk.delta)
            except BackendError as exc:
                return exc, got

        err, got = run_virtual(scenario())
        assert isinstance(err, BackendConnectionError) and err.kind == KIND_CONNECTION
        assert err.partial_text == "Возврат оформ" and err.tokens_emitted == 2
        assert got == ["Возврат ", "оформ"]

    def test_transport_error_mid_stream_keeps_partial_text(self):
        class Breaking(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield sse_event("part")
                raise httpx.ReadError("connection reset")

        async def scenario():
            backend, _ = make(lambda r: httpx.Response(200, stream=Breaking()))
            try:
                await drain(backend)
            except BackendError as exc:
                return exc

        err = run_virtual(scenario())
        assert isinstance(err, BackendConnectionError) and err.partial_text == "part"

    def test_stalled_stream_times_out_with_partial_text(self):
        parts = [(0, sse_event("Один ")), (1.0, sse_event("два ")), (500.0, sse_event("три")), (0, DONE)]

        async def scenario():
            backend, _ = make(lambda r: sse_response(parts), default_timeout_s=20.0)
            try:
                await drain(backend)
            except BackendTimeoutError as exc:
                return exc, now()

        err, at = run_virtual(scenario())
        assert at == pytest.approx(20.0)  # срок на ВЕСЬ поток, а не на паузу между токенами
        assert err.partial_text == "Один два " and err.tokens_emitted == 2

    def test_slow_but_steady_stream_hits_total_budget(self):
        parts = [(4.0, sse_event(f"{i} ")) for i in range(10)] + [(0, DONE)]

        async def scenario():
            backend, _ = make(lambda r: sse_response(parts), default_timeout_s=30.0)
            try:
                await drain(backend)
            except BackendTimeoutError as exc:
                return exc, now()

        err, at = run_virtual(scenario())
        assert at == pytest.approx(30.0)
        assert err.tokens_emitted == 7  # 4, 8, ..., 28 с

    def test_stream_budget_follows_deadline(self):
        parts = [(0, sse_event("a")), (100.0, sse_event("b")), (0, DONE)]

        async def scenario():
            backend, rec = make(lambda r: sse_response(parts), default_timeout_s=60.0)
            with request_deadline(6.0):
                try:
                    await drain(backend)
                except BackendTimeoutError as exc:
                    return exc, now(), rec

        err, at, rec = run_virtual(scenario())
        assert at == pytest.approx(6.0) and err.deadline_limited is True
        assert rec.requests[0].headers[DEADLINE_HEADER.lower()] == "6000"

    def test_hang_before_headers(self):
        async def hang(request):
            await asyncio.sleep(10_000)

        async def scenario():
            backend, _ = make(hang, default_timeout_s=7.0)
            try:
                await drain(backend)
            except BackendTimeoutError as exc:
                return exc, now()

        err, at = run_virtual(scenario())
        assert at == pytest.approx(7.0) and err.partial_text == "" and err.tokens_emitted == 0

    def test_early_exit_closes_response(self):
        closed = []

        class Tracked(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield sse_event("a")
                yield sse_event("b")
                yield DONE

            async def aclose(self):
                closed.append(True)

        async def scenario():
            backend, _ = make(lambda r: httpx.Response(200, stream=Tracked()))
            gen = backend.stream("q")
            first = await gen.__anext__()
            await gen.aclose()
            return first

        assert run_virtual(scenario()).delta == "a"
        assert closed == [True]

    def test_finish_reason_without_done_is_enough(self):
        parts = [(0, sse_event("ok")), (0, sse_event(finish="stop"))]

        async def scenario():
            backend, _ = make(lambda r: sse_response(parts))
            return await drain(backend)

        assert [c.delta for c in run_virtual(scenario())] == ["ok", ""]

    def test_bad_event_is_protocol_error(self):
        async def scenario():
            backend, _ = make(lambda r: sse_response([(0, b"data: {not json}\n\n")]))
            with pytest.raises(BackendProtocolError):
                await drain(backend)

        run_virtual(scenario())


# ---------------------------------------------------------------------------
# health и describe
# ---------------------------------------------------------------------------


def models_body(*ids, **extra):
    return {"object": "list", "data": [{"id": i, "object": "model", **extra} for i in ids]}


@pytest.mark.unit
class TestHealthAndDescribe:
    def test_health_ok(self):
        async def slow(request):
            await asyncio.sleep(0.2)
            return httpx.Response(200, json=models_body(MODEL))

        async def scenario():
            backend, rec = make(slow)
            return await backend.health(), rec

        status, rec = run_virtual(scenario())
        assert status.state == HEALTH_OK and status.ready and status.model_loaded is True
        assert status.latency_s == pytest.approx(0.2)
        assert rec.requests[0].method == "GET" and rec.requests[0].url.path == "/v1/models"

    def test_health_model_missing_is_degraded(self):
        async def scenario():
            backend, _ = make(lambda r: httpx.Response(200, json=models_body("other-model")))
            return await backend.health()

        status = run_virtual(scenario())
        assert status.state == HEALTH_DEGRADED and status.model_loaded is False and not status.ready
        assert MODEL in status.detail

    def test_health_http_error_is_down(self):
        async def scenario():
            backend, _ = make(lambda r: httpx.Response(503))
            return await backend.health()

        status = run_virtual(scenario())
        assert status.state == HEALTH_DOWN and "503" in status.detail

    def test_health_connection_error_is_down_not_exception(self):
        def refuse(request):
            raise httpx.ConnectError("refused", request=request)

        async def scenario():
            backend, _ = make(refuse)
            return await backend.health()

        assert run_virtual(scenario()).state == HEALTH_DOWN

    def test_health_hang_is_down_after_health_timeout(self):
        async def hang(request):
            await asyncio.sleep(10_000)

        async def scenario():
            backend, _ = make(hang, health_timeout_s=2.0)
            status = await backend.health()
            return status, now()

        status, at = run_virtual(scenario())
        assert status.state == HEALTH_DOWN
        assert at == pytest.approx(2.0)

    def test_health_ignores_request_deadline(self):
        async def scenario():
            backend, rec = make(lambda r: httpx.Response(200, json=models_body(MODEL)))
            with request_deadline(1.0):
                await asyncio.sleep(0.9)  # на запрос времени нет, а проверка здоровья всё равно выполняется
                status = await backend.health()
            return status, rec

        status, rec = run_virtual(scenario())
        assert status.ready and DEADLINE_HEADER.lower() not in rec.requests[0].headers

    def test_health_non_json_body(self):
        async def scenario():
            backend, _ = make(lambda r: httpx.Response(200, content=b"OK"))
            return await backend.health()

        assert run_virtual(scenario()).state == HEALTH_DEGRADED

    def test_describe_reads_context_from_models(self):
        async def scenario():
            backend, rec = make(
                lambda r: httpx.Response(200, json=models_body("a", MODEL, max_model_len=32768)),
                max_output_tokens=2048,
            )
            return await backend.describe()

        info = run_virtual(scenario())
        assert info.name == MODEL and info.context_tokens == 32768 and info.max_output_tokens == 2048
        assert info.backend == f"openai_compat:{MODEL}"

    def test_describe_falls_back_to_configured_context(self):
        async def scenario():
            backend, _ = make(lambda r: httpx.Response(200, json=models_body(MODEL)), context_tokens=16000)
            return await backend.describe()

        assert run_virtual(scenario()).context_tokens == 16000

    def test_describe_is_cached_until_refresh(self):
        async def scenario():
            backend, rec = make(lambda r: httpx.Response(200, json=models_body(MODEL, max_model_len=4096)))
            first = await backend.describe()
            second = await backend.describe()
            await backend.describe(refresh=True)
            return first, second, len(rec.requests)

        first, second, calls = run_virtual(scenario())
        assert first is second and calls == 2

    def test_describe_error_is_raised_and_not_cached(self):
        state = {"status": 500}

        def respond(request):
            if state["status"] == 500:
                return httpx.Response(500)
            return httpx.Response(200, json=models_body(MODEL))

        async def scenario():
            backend, _ = make(respond)
            with pytest.raises(BackendError) as info:
                await backend.describe()
            state["status"] = 200
            return info.value, await backend.describe()

        err, info = run_virtual(scenario())
        assert err.status == 500 and info.name == MODEL


# ---------------------------------------------------------------------------
# Протокол, жизненный цикл, расширяемость
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestProtocolAndHooks:
    def test_backend_satisfies_protocol(self):
        async def scenario():
            backend, _ = make(ok_handler())
            return isinstance(backend, InferenceBackend)

        assert run_virtual(scenario()) is True

    def test_constructor_validation(self):
        with pytest.raises(ValueError):
            OpenAICompatBackend(" ")
        with pytest.raises(ValueError):
            OpenAICompatBackend(MODEL, default_timeout_s=0)
        with pytest.raises(ValueError):
            OpenAICompatBackend(MODEL, health_timeout_s=-1)

    def test_custom_name(self):
        backend = OpenAICompatBackend(MODEL, name="vllm-a100", transport=httpx.MockTransport(ok_handler()))
        assert backend.name == "vllm-a100"

    def test_injected_client_is_not_closed(self):
        async def scenario():
            client = httpx.AsyncClient(transport=httpx.MockTransport(ok_handler()), base_url="http://x")
            backend = OpenAICompatBackend(MODEL, client=client)
            await backend.aclose()
            owned_closed = client.is_closed
            await client.aclose()
            return owned_closed

        assert run_virtual(scenario()) is False

    def test_owned_client_is_closed(self):
        async def scenario():
            backend, _ = make(ok_handler())
            async with backend:
                pass
            return backend._client.is_closed

        assert run_virtual(scenario()) is True

    def test_hooks_allow_other_wire_formats(self):
        """Адаптер Ollama-подобного сервера: другой путь, payload и NDJSON-поток, без копирования логики."""

        class NdjsonBackend(OpenAICompatBackend):
            kind = "ndjson"
            chat_path = "/api/chat"
            health_path = "/api/tags"
            include_stream_usage = False

            def build_payload(self, messages, params, *, stream):
                options = {"num_predict": params.max_tokens} if params.max_tokens else {}
                return {"model": self.model, "messages": [m.to_dict() for m in messages],
                        "stream": stream, "options": options}

            def parse_completion(self, data):
                return Completion(data["message"]["content"], Usage(data["prompt_eval_count"], data["eval_count"]),
                                  self.model, "stop", self.name)

            def decode_stream_line(self, line):
                line = line.strip()
                if not line:
                    return None
                event = json.loads(line)
                return STREAM_DONE if event.get("done") else event

            def parse_stream_event(self, event):
                return StreamChunk(event["message"]["content"])

            def parse_health(self, data):
                names = [m["name"] for m in data.get("models", [])]
                return (HEALTH_OK, True, "") if self.model in names else (HEALTH_DEGRADED, False, "не загружена")

        def respond(request):
            if request.url.path == "/api/chat":
                body = json.loads(request.content)
                if body["stream"]:
                    lines = [{"message": {"content": "до"}}, {"message": {"content": "бро"}}, {"done": True}]
                    return httpx.Response(200, content="\n".join(json.dumps(x) for x in lines).encode())
                return httpx.Response(200, json={"message": {"content": "добро"}, "prompt_eval_count": 7,
                                                 "eval_count": 3})
            return httpx.Response(200, json={"models": [{"name": MODEL}]})

        async def scenario():
            backend = NdjsonBackend(MODEL, transport=httpx.MockTransport(respond))
            result = await backend.generate("q", params=GenerationParams(max_tokens=9))
            streamed = await collect_stream(backend.stream("q"))
            return backend.name, result, streamed, await backend.health()

        name, result, streamed, status = run_virtual(scenario())
        assert name == f"ndjson:{MODEL}"
        assert result.text == "добро" and result.usage == Usage(7, 3)
        assert streamed.text == "добро"
        assert status.ready

    def test_map_error_hook(self):
        class Custom(OpenAICompatBackend):
            def map_error(self, status, body, headers):
                return BackendError("custom", status=status, backend=self.name)

        async def scenario():
            backend = Custom(MODEL, transport=httpx.MockTransport(lambda r: httpx.Response(500)))
            try:
                await backend.generate("q")
            except BackendError as exc:
                return str(exc)

        assert run_virtual(scenario()) == "custom"

    def test_extra_headers_hook(self):
        class Custom(OpenAICompatBackend):
            def extra_headers(self):
                return {"X-Tenant": "support"}

        async def scenario():
            rec = Recorder(ok_handler())
            backend = Custom(MODEL, transport=httpx.MockTransport(rec))
            await backend.generate("q")
            return rec.requests[0].headers["x-tenant"]

        assert run_virtual(scenario()) == "support"
