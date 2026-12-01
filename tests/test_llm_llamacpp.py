import asyncio
import json

import httpx
import pytest

from app.llm.backend import (
    HEALTH_DEGRADED,
    HEALTH_DOWN,
    HEALTH_OK,
    BackendConnectionError,
    BackendError,
    BackendProtocolError,
    BackendTimeoutError,
    GenerationParams,
    InferenceBackend,
    OpenAICompatBackend,
    collect_stream,
)
from app.llm.llamacpp import (
    LlamaCppBackend,
    StructuredResult,
    json_schema_response_format,
    slot_context_tokens,
    with_json_schema,
)
from app.reliability.deadline import DEADLINE_HEADER, request_deadline
from app.reliability.vtime import now, run_virtual
from app.routing.fallback import KIND_CONTEXT_LENGTH

MODEL = "qwen2.5-7b-instruct-q4_k_m.gguf"

REFUND_SCHEMA = {
    "type": "object",
    "properties": {
        "intent": {"type": "string", "enum": ["refund", "status", "other"]},
        "order_id": {"type": "string"},
    },
    "required": ["intent", "order_id"],
}


# ---------------------------------------------------------------------------
# Записанные ответы llama-server (формат уточняйте по версии своей сборки)
# ---------------------------------------------------------------------------


def chat_body(text="Возврат оформлен", finish="stop", prompt=21, completion=6):
    return {
        "id": "chatcmpl-abc",
        "object": "chat.completion",
        "model": MODEL,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish}],
        "usage": {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion},
    }


def models_body(ids=(MODEL,), n_ctx_train=32768):
    return {
        "object": "list",
        "data": [
            {
                "id": i,
                "object": "model",
                "owned_by": "llamacpp",
                "meta": {"n_ctx_train": n_ctx_train, "n_params": 7_615_616_512, "size": 4_680_000_000, "vocab_type": 2},
            }
            for i in ids
        ],
    }


def sse(delta=None, finish=None):
    choice = {"index": 0, "delta": ({"content": delta} if delta is not None else {}), "finish_reason": finish}
    return f"data: {json.dumps({'choices': [choice]}, ensure_ascii=False)}\n\n".encode()


DONE = b"data: [DONE]\n\n"


class TimedStream(httpx.AsyncByteStream):
    def __init__(self, parts):
        self.parts = parts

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
    backend = LlamaCppBackend(MODEL, base_url="http://llama.local:8080", transport=httpx.MockTransport(rec), **kwargs)
    return backend, rec


def router(**routes):
    """path -> ответ или функция(request) -> ответ."""

    def handler(request):
        target = routes[request.url.path]
        return target(request) if callable(target) else target

    return handler


# ---------------------------------------------------------------------------
# Чистые функции
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestPureHelpers:
    def test_slot_context_is_shared_pool_divided_by_slots(self):
        assert slot_context_tokens(8192, 1) == 8192
        assert slot_context_tokens(8192, 4) == 2048
        assert slot_context_tokens(10000, 3) == 3333  # остаток не используется

    def test_slot_context_validation(self):
        for n_ctx, n_par in ((0, 1), (4096, 0), (-1, 1), (3, 4)):
            with pytest.raises(ValueError):
                slot_context_tokens(n_ctx, n_par)
        with pytest.raises(ValueError):
            slot_context_tokens(True, 1)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            slot_context_tokens(4096, 1.5)  # type: ignore[arg-type]

    def test_response_format_shape(self):
        rf = json_schema_response_format(REFUND_SCHEMA, name="refund_intent")
        assert rf == {
            "type": "json_schema",
            "json_schema": {"name": "refund_intent", "strict": True, "schema": REFUND_SCHEMA},
        }
        assert json_schema_response_format(REFUND_SCHEMA, strict=False)["json_schema"]["strict"] is False

    def test_response_format_validation(self):
        with pytest.raises(ValueError):
            json_schema_response_format({})
        with pytest.raises(ValueError):
            json_schema_response_format(REFUND_SCHEMA, name="  ")

    def test_with_json_schema_keeps_other_fields_and_does_not_mutate(self):
        base = GenerationParams(max_tokens=64, temperature=0.0, stop=("###",), extra={"cache_prompt": True})
        out = with_json_schema(base, REFUND_SCHEMA, name="refund")
        assert out is not base
        assert out.max_tokens == 64 and out.temperature == 0.0 and out.stop == ("###",)
        assert out.extra["cache_prompt"] is True
        assert out.extra["response_format"]["json_schema"]["schema"] == REFUND_SCHEMA
        assert "response_format" not in base.extra
        fields = out.to_fields()
        assert fields["temperature"] == 0.0 and "response_format" in fields

    def test_with_json_schema_rejects_double_format(self):
        base = GenerationParams(extra={"response_format": {"type": "json_object"}})
        with pytest.raises(ValueError):
            with_json_schema(base, REFUND_SCHEMA)


# ---------------------------------------------------------------------------
# Конструктор и протокол
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestConstruction:
    def test_is_openai_compat_adapter_with_protocol(self):
        backend, _ = make(lambda r: httpx.Response(200, json=chat_body()))
        assert isinstance(backend, OpenAICompatBackend)
        assert isinstance(backend, InferenceBackend)
        assert backend.kind == "llamacpp"
        assert backend.name == f"llamacpp:{MODEL}"
        assert backend.health_path == "/health"
        assert backend.chat_path == "/v1/chat/completions"

    def test_context_is_per_slot(self):
        backend, _ = make(lambda r: None, n_ctx=8192, n_parallel=4, quantization="Q4_K_M")
        assert backend.context_tokens == 2048
        assert (backend.n_ctx, backend.n_parallel, backend.quantization) == (8192, 4, "Q4_K_M")

    def test_explicit_context_tokens_still_possible(self):
        backend, _ = make(lambda r: None, context_tokens=4096)
        assert backend.context_tokens == 4096
        assert backend.n_parallel == 1

    def test_validation(self):
        with pytest.raises(ValueError):
            LlamaCppBackend(MODEL, n_ctx=4096, n_parallel=0)
        with pytest.raises(ValueError):
            LlamaCppBackend(MODEL, n_parallel=0)
        with pytest.raises(ValueError):
            LlamaCppBackend(MODEL, n_ctx=4096, context_tokens=2048)
        with pytest.raises(ValueError):
            LlamaCppBackend("   ")

    def test_stream_usage_option_is_not_sent(self):
        def respond(request):
            return httpx.Response(200, stream=TimedStream([(0, sse("Да")), (0, sse(None, "stop")), (0, DONE)]))

        async def scenario():
            backend, rec = make(respond)
            async for _ in backend.stream("q"):
                pass
            return rec.last_json

        body = run_virtual(scenario())
        assert body["stream"] is True
        assert "stream_options" not in body


# ---------------------------------------------------------------------------
# Генерация и стриминг
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestGenerateAndStream:
    def test_generate(self):
        async def scenario():
            backend, rec = make(lambda r: httpx.Response(200, json=chat_body()))
            result = await backend.generate("Верните деньги", params=GenerationParams(max_tokens=32, temperature=0.0))
            return result, rec

        result, rec = run_virtual(scenario())
        assert rec.requests[0].url.path == "/v1/chat/completions"
        body = rec.last_json
        assert body["model"] == MODEL and body["stream"] is False
        assert body["max_tokens"] == 32 and body["temperature"] == 0.0
        assert result.text == "Возврат оформлен"
        assert result.usage.total_tokens == 27
        assert result.backend == f"llamacpp:{MODEL}"

    def test_stream_collects_text(self):
        parts = [(0, sse("Воз")), (0.05, sse("врат")), (0.05, sse(" готов")), (0, sse(None, "stop")), (0, DONE)]

        async def scenario():
            backend, _ = make(lambda r: httpx.Response(200, stream=TimedStream(parts)))
            return await collect_stream(backend.stream("q"), model=MODEL, backend=backend.name), now()

        completion, elapsed = run_virtual(scenario())
        assert completion.text == "Возврат готов"
        assert completion.finish_reason == "stop"
        assert elapsed == pytest.approx(0.1)

    def test_cut_stream_is_connection_error_with_partial_text(self):
        parts = [(0, sse("Воз")), (0, sse("врат"))]

        async def scenario():
            backend, _ = make(lambda r: httpx.Response(200, stream=TimedStream(parts)))
            async for _ in backend.stream("q"):
                pass

        with pytest.raises(BackendConnectionError) as info:
            run_virtual(scenario())
        assert info.value.partial_text == "Возврат"

    def test_hang_is_bounded_by_request_deadline(self):
        async def hang(request):
            await asyncio.sleep(1000)

        async def scenario():
            backend, _ = make(hang)
            with request_deadline(4.0):
                try:
                    await backend.generate("q")
                except BackendTimeoutError as exc:
                    return exc, now()

        exc, at = run_virtual(scenario())
        assert at == pytest.approx(4.0)
        assert exc.deadline_limited is True

    def test_deadline_header_is_sent(self):
        async def scenario():
            backend, rec = make(lambda r: httpx.Response(200, json=chat_body()))
            with request_deadline(10.0):
                await backend.generate("q")
            return rec.requests[0].headers

        assert DEADLINE_HEADER.lower() in {k.lower() for k in run_virtual(scenario()).keys()}


# ---------------------------------------------------------------------------
# Ошибки сервера
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestErrors:
    def test_context_overflow_by_error_type(self):
        body = {
            "error": {
                "code": 400,
                "message": "request (5200 tokens) exceeds the available context size (4096 tokens), try increasing it",
                "type": "exceed_context_size_error",
            }
        }
        backend, _ = make(lambda r: None)
        err = backend.map_error(400, json.dumps(body), {})
        assert isinstance(err, BackendError)
        assert err.kind == KIND_CONTEXT_LENGTH
        assert err.status == 400
        assert err.backend == backend.name
        assert "5200" in str(err)

    def test_context_overflow_by_message_only(self):
        body = {"error": {"message": "the prompt is longer than the context size", "type": "invalid_request_error"}}
        backend, _ = make(lambda r: None)
        assert backend.map_error(400, json.dumps(body), {}).kind == KIND_CONTEXT_LENGTH

    def test_other_400_is_not_context_overflow(self):
        body = {"error": {"code": 400, "message": "Failed to parse grammar", "type": "invalid_request_error"}}
        backend, _ = make(lambda r: None)
        err = backend.map_error(400, json.dumps(body), {})
        assert err.kind is None and err.status == 400

    def test_context_type_on_wrong_status_is_ignored(self):
        body = {"error": {"message": "exceeds the available context size", "type": "exceed_context_size_error"}}
        backend, _ = make(lambda r: None)
        assert backend.map_error(500, json.dumps(body), {}).kind is None

    def test_non_json_body_does_not_break_mapping(self):
        backend, _ = make(lambda r: None)
        err = backend.map_error(400, "context size exceeded", {})
        assert err.kind == KIND_CONTEXT_LENGTH
        err = backend.map_error(502, "bad gateway", {})
        assert err.status == 502 and err.kind is None

    def test_overflow_is_raised_from_generate(self):
        body = {"error": {"code": 400, "message": "exceeds the available context size", "type": "exceed_context_size_error"}}

        async def scenario():
            backend, _ = make(lambda r: httpx.Response(400, json=body))
            await backend.generate("очень длинный промпт")

        with pytest.raises(BackendError) as info:
            run_virtual(scenario())
        assert info.value.kind == KIND_CONTEXT_LENGTH

    def test_503_while_loading_keeps_retry_after(self):
        body = {"error": {"code": 503, "message": "Loading model", "type": "unavailable_error"}}
        backend, _ = make(lambda r: None)
        err = backend.map_error(503, json.dumps(body), {"Retry-After": "5"})
        assert err.status == 503 and err.kind is None
        assert err.retry_after_s == 5.0


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestHealth:
    def test_ok(self):
        async def scenario():
            async def slow(request):
                await asyncio.sleep(0.25)
                return httpx.Response(200, json={"status": "ok"})

            backend, rec = make(slow)
            return await backend.health(), rec

        status, rec = run_virtual(scenario())
        assert rec.requests[0].url.path == "/health"
        assert status.state == HEALTH_OK
        assert status.model_loaded is True
        assert status.ready
        assert status.latency_s == pytest.approx(0.25)

    def test_loading_model_is_degraded_not_down(self):
        body = {"error": {"code": 503, "message": "Loading model", "type": "unavailable_error"}}

        async def scenario():
            backend, _ = make(lambda r: httpx.Response(503, json=body))
            return await backend.health()

        status = run_virtual(scenario())
        assert status.state == HEALTH_DEGRADED
        assert status.model_loaded is False
        assert not status.ready
        assert "Loading model" in status.detail

    def test_503_without_body(self):
        async def scenario():
            backend, _ = make(lambda r: httpx.Response(503, text="busy"))
            return await backend.health()

        status = run_virtual(scenario())
        assert status.state == HEALTH_DEGRADED and status.model_loaded is False and status.detail

    def test_other_http_errors_are_down(self):
        async def scenario():
            backend, _ = make(lambda r: httpx.Response(500, text="boom"))
            return await backend.health()

        status = run_virtual(scenario())
        assert status.state == HEALTH_DOWN
        assert "500" in status.detail

    def test_unexpected_status_value_is_degraded(self):
        async def scenario():
            backend, _ = make(lambda r: httpx.Response(200, json={"status": "error"}))
            return await backend.health()

        status = run_virtual(scenario())
        assert status.state == HEALTH_DEGRADED and not status.ready
        assert status.detail == "error"

    def test_garbage_body_is_down(self):
        async def scenario():
            backend, _ = make(lambda r: httpx.Response(200, text="<html>proxy</html>"))
            return await backend.health()

        assert run_virtual(scenario()).state == HEALTH_DOWN

    def test_connection_error_is_down_not_exception(self):
        def refuse(request):
            raise httpx.ConnectError("connection refused")

        async def scenario():
            backend, _ = make(refuse)
            return await backend.health()

        status = run_virtual(scenario())
        assert status.state == HEALTH_DOWN
        assert "refused" in status.detail

    def test_hang_is_down_after_health_timeout(self):
        async def hang(request):
            await asyncio.sleep(1000)

        async def scenario():
            backend, _ = make(hang, health_timeout_s=2.0)
            status = await backend.health()
            return status, now()

        status, at = run_virtual(scenario())
        assert status.state == HEALTH_DOWN
        assert at == pytest.approx(2.0)

    def test_health_ignores_request_deadline_and_sends_api_key(self):
        async def scenario():
            backend, rec = make(lambda r: httpx.Response(200, json={"status": "ok"}), api_key="secret")
            with request_deadline(5.0):
                await backend.health()
            return rec.requests[0].headers

        headers = run_virtual(scenario())
        assert DEADLINE_HEADER.lower() not in {k.lower() for k in headers.keys()}
        assert headers["authorization"] == "Bearer secret"


# ---------------------------------------------------------------------------
# describe()
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestDescribe:
    def test_runtime_context_not_training_context(self):
        async def scenario():
            backend, _ = make(
                lambda r: httpx.Response(200, json=models_body(n_ctx_train=32768)),
                n_ctx=8192, n_parallel=4, quantization="Q4_K_M",
            )
            return await backend.describe()

        info = run_virtual(scenario())
        assert info.context_tokens == 2048  # n_ctx / n_parallel, а не n_ctx_train
        assert info.extra["n_ctx_train"] == 32768
        assert info.extra["n_params"] == 7_615_616_512
        assert info.extra["size"] == 4_680_000_000
        assert info.quantization == "Q4_K_M"
        assert info.local is True and info.supports_json_schema is True and info.supports_streaming is True
        assert info.name == MODEL and info.backend == f"llamacpp:{MODEL}"
        assert not info.fits(2000, max_tokens=500)
        assert info.fits(1500, max_tokens=500)

    def test_unknown_context_is_none_not_training_context(self):
        async def scenario():
            backend, _ = make(lambda r: httpx.Response(200, json=models_body(n_ctx_train=131072)))
            return await backend.describe()

        info = run_virtual(scenario())
        assert info.context_tokens is None
        assert info.fits(10**6)  # неизвестный контекст не запрещает

    def test_single_model_is_taken_even_with_another_alias(self):
        async def scenario():
            backend, _ = make(lambda r: httpx.Response(200, json=models_body(ids=("/models/qwen.gguf",))))
            return await backend.describe()

        info = run_virtual(scenario())
        assert info.extra["n_params"] == 7_615_616_512
        assert info.name == MODEL

    def test_several_models_without_match_give_no_meta(self):
        async def scenario():
            backend, _ = make(lambda r: httpx.Response(200, json=models_body(ids=("a", "b"))))
            return await backend.describe()

        assert dict(run_virtual(scenario()).extra) == {}

    def test_meta_is_optional(self):
        body = {"object": "list", "data": [{"id": MODEL, "object": "model"}]}

        async def scenario():
            backend, _ = make(lambda r: httpx.Response(200, json=body), context_tokens=4096)
            return await backend.describe()

        info = run_virtual(scenario())
        assert info.context_tokens == 4096 and dict(info.extra) == {}

    def test_describe_is_cached(self):
        async def scenario():
            backend, rec = make(lambda r: httpx.Response(200, json=models_body()))
            await backend.describe()
            await backend.describe()
            return len(rec.requests)

        assert run_virtual(scenario()) == 1


# ---------------------------------------------------------------------------
# Структурированный вывод
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestStructured:
    def test_request_carries_json_schema_and_result_is_parsed(self):
        text = json.dumps({"intent": "refund", "order_id": "A-1042"})

        async def scenario():
            backend, rec = make(lambda r: httpx.Response(200, json=chat_body(text)))
            result = await backend.generate_structured(
                "Верните деньги за заказ A-1042", REFUND_SCHEMA, params=GenerationParams(max_tokens=64, temperature=0.0),
                name="refund_intent",
            )
            return result, rec.last_json

        result, body = run_virtual(scenario())
        assert isinstance(result, StructuredResult)
        assert result.data == {"intent": "refund", "order_id": "A-1042"}
        assert result.completion.text == text
        assert body["response_format"] == {
            "type": "json_schema",
            "json_schema": {"name": "refund_intent", "strict": True, "schema": REFUND_SCHEMA},
        }
        assert body["max_tokens"] == 64 and body["temperature"] == 0.0
        assert body["stream"] is False

    def test_default_params(self):
        async def scenario():
            backend, rec = make(lambda r: httpx.Response(200, json=chat_body('{"intent": "other", "order_id": ""}')))
            await backend.generate_structured("q", REFUND_SCHEMA)
            return rec.last_json

        assert run_virtual(scenario())["response_format"]["json_schema"]["name"] == "response"

    def test_truncated_json_is_protocol_error(self):
        async def scenario():
            backend, _ = make(lambda r: httpx.Response(200, json=chat_body('{"intent": "ref', finish="length")))
            await backend.generate_structured("q", REFUND_SCHEMA, params=GenerationParams(max_tokens=8))

        with pytest.raises(BackendProtocolError) as info:
            run_virtual(scenario())
        assert info.value.status == 502
        assert "max_tokens" in str(info.value)

    def test_broken_json_is_protocol_error(self):
        async def scenario():
            backend, _ = make(lambda r: httpx.Response(200, json=chat_body("Конечно! Вот JSON: {}")))
            await backend.generate_structured("q", REFUND_SCHEMA)

        with pytest.raises(BackendProtocolError):
            run_virtual(scenario())

    def test_conflicting_response_format_fails_before_network(self):
        calls = []

        async def scenario():
            backend, _ = make(lambda r: calls.append(r) or httpx.Response(200, json=chat_body("{}")))
            await backend.generate_structured(
                "q", REFUND_SCHEMA, params=GenerationParams(extra={"response_format": {"type": "json_object"}})
            )

        with pytest.raises(ValueError):
            run_virtual(scenario())
        assert calls == []

    def test_server_error_is_propagated(self):
        async def scenario():
            backend, _ = make(lambda r: httpx.Response(400, json={"error": {"code": 400, "message": "Failed to parse grammar"}}))
            await backend.generate_structured("q", REFUND_SCHEMA)

        with pytest.raises(BackendError) as info:
            run_virtual(scenario())
        assert info.value.status == 400


@pytest.mark.integration
class TestRealLlamaServer:
    """Нужен запущенный llama-server; по умолчанию пропускается: pytest -m 'not integration'."""

    def test_health_against_real_server(self):
        pytest.skip("Требуется запущенный llama-server — запускайте вручную")
