import asyncio
import json
import math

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
    ChatMessage,
    GenerationParams,
    InferenceBackend,
    Usage,
    collect_stream,
)
from app.llm.ollama import (
    DEFAULT_NUM_CTX,
    ContextCheck,
    OllamaBackend,
    PromptTooLongError,
    WarmupResult,
    check_context,
    estimate_messages_tokens,
    estimate_tokens,
    kv_reserved_bytes,
    normalize_model_name,
    parse_keep_alive,
    same_model,
    truncation_suspected,
)
from app.reliability.deadline import request_deadline
from app.reliability.vtime import now, run_virtual
from app.routing.fallback import KIND_CONTEXT_LENGTH

MODEL = "qwen2.5:7b-instruct"
GIB = 2**30

# ---------------------------------------------------------------------------
# Записанные ответы API Ollama (сокращённые, но с реальной структурой полей)
# ---------------------------------------------------------------------------

CHAT_DONE = {
    "model": MODEL,
    "created_at": "2025-01-15T10:21:03.115Z",
    "message": {"role": "assistant", "content": "Возврат оформлен, деньги придут за 3 дня."},
    "done": True,
    "done_reason": "stop",
    "total_duration": 2152000000,
    "load_duration": 4500000,
    "prompt_eval_count": 26,
    "prompt_eval_duration": 120000000,
    "eval_count": 18,
    "eval_duration": 1900000000,
}

CHAT_COLD = dict(CHAT_DONE, load_duration=12_300_000_000)

LOAD_DONE = {
    "model": MODEL,
    "created_at": "2025-01-15T10:20:00.000Z",
    "message": {"role": "assistant", "content": ""},
    "done_reason": "load",
    "done": True,
    "load_duration": 12_300_000_000,
}

PS_LOADED = {
    "models": [
        {
            "name": MODEL,
            "model": MODEL,
            "size": 5_333_540_864,
            "digest": "845dbda0ea48",
            "details": {"family": "qwen2", "parameter_size": "7.6B", "quantization_level": "Q4_K_M"},
            "expires_at": "2025-01-15T10:25:00.000Z",
            "size_vram": 5_333_540_864,
        }
    ]
}
PS_PARTIAL = {"models": [dict(PS_LOADED["models"][0], size_vram=2_000_000_000)]}
PS_EMPTY = {"models": []}
PS_OTHER = {"models": [dict(PS_LOADED["models"][0], name="llama3.2:3b", model="llama3.2:3b")]}

TAGS = {
    "models": [
        {
            "name": MODEL,
            "model": MODEL,
            "modified_at": "2025-01-10T08:00:00Z",
            "size": 4_683_087_332,
            "digest": "845dbda0ea48",
            "details": {"family": "qwen2", "parameter_size": "7.6B", "quantization_level": "Q4_K_M"},
        },
        {"name": "llama3.2:latest", "model": "llama3.2:latest", "size": 2_019_393_189,
         "details": {"family": "llama", "parameter_size": "3.2B", "quantization_level": "Q4_K_M"}},
    ]
}


def ndjson(*events):
    return ("\n".join(json.dumps(e, ensure_ascii=False) for e in events) + "\n").encode()


def token(text):
    return {"model": MODEL, "created_at": "t", "message": {"role": "assistant", "content": text}, "done": False}


STREAM_DONE_EVENT = {
    "model": MODEL, "created_at": "t", "message": {"role": "assistant", "content": ""},
    "done": True, "done_reason": "stop", "load_duration": 3_000_000, "prompt_eval_count": 26, "eval_count": 3,
}
STREAM_BODY = ndjson(token("Воз"), token("врат"), token(" ок"), STREAM_DONE_EVENT)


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
    backend = OllamaBackend(MODEL, base_url="http://ollama.local:11434", transport=httpx.MockTransport(rec), **kwargs)
    return backend, rec


def chat_ok(data=None):
    return lambda request: httpx.Response(200, json=data or CHAT_DONE)


def server(*, chat=None, ps=None, tags=None):
    """Мини-сервер из записанных ответов: маршрутизация по пути."""

    def respond(request):
        path = request.url.path
        if path == "/api/chat":
            return chat(request) if callable(chat) else httpx.Response(200, json=chat or CHAT_DONE)
        if path == "/api/ps":
            return httpx.Response(200, json=ps if ps is not None else PS_LOADED)
        if path == "/api/tags":
            return httpx.Response(200, json=tags if tags is not None else TAGS)
        return httpx.Response(404, json={"error": "not found"})

    return respond


def user(text):
    return [ChatMessage("user", text)]


# ===========================================================================
# Упражнение 1: оценка токенов, keep_alive, формат запроса и ответа
# ===========================================================================


@pytest.mark.unit
class TestTokenEstimate:
    def test_estimate_tokens(self):
        assert estimate_tokens("") == 0
        assert estimate_tokens("a" * 25, 2.5) == 10
        assert estimate_tokens("a" * 26, 2.5) == 11  # округление вверх
        assert estimate_tokens("привет") == math.ceil(6 / 2.5)

    def test_estimate_tokens_validation(self):
        for bad in (0, -1.0):
            with pytest.raises(ValueError):
                estimate_tokens("abc", bad)

    def test_estimate_messages_adds_overhead(self):
        messages = [ChatMessage("system", "a" * 4), ChatMessage("user", "b" * 10)]
        # 2 + 5 токена текста, по 4 на сообщение и 3 на начало ответа
        assert estimate_messages_tokens(messages, chars_per_token=2.0) == 2 + 5 + 2 * 4 + 3
        assert estimate_messages_tokens([], chars_per_token=2.0) == 3

    def test_check_context_margin_and_boundary(self):
        messages = user("x" * 100)  # при 1 символе на токен: 100 + 4 + 3 = 107
        ok = check_context(messages, num_ctx=318, max_tokens=200, chars_per_token=1.0, safety_margin=0.1)
        assert isinstance(ok, ContextCheck)
        assert ok.raw_estimate == 107
        assert ok.estimated_tokens == 118  # ceil(107 * 1.1)
        assert ok.limit == 118 and ok.fits and ok.overflow == 0
        over = check_context(messages, num_ctx=317, max_tokens=200, chars_per_token=1.0, safety_margin=0.1)
        assert not over.fits and over.overflow == 1

    def test_check_context_exact_float_edge(self):
        # 100 * 1.1 в float равно 110.00000000000001: наивный ceil дал бы 111, ответ должен быть 110
        messages = [ChatMessage("user", "x" * 93)]  # 93 + 4 + 3 = 100 при 1 символе на токен
        check = check_context(messages, num_ctx=1000, max_tokens=10, chars_per_token=1.0, safety_margin=0.1)
        assert check.raw_estimate == 100 and check.estimated_tokens == 110

    def test_check_context_reply_reserve_when_max_tokens_missing(self):
        check = check_context(user("hi"), num_ctx=1000, reply_reserve=300)
        assert check.reserved_output == 300 and check.limit == 700
        assert check_context(user("hi"), num_ctx=1000, max_tokens=50, reply_reserve=300).reserved_output == 50

    def test_check_context_validation(self):
        with pytest.raises(ValueError):
            check_context(user("a"), num_ctx=0)
        with pytest.raises(ValueError):
            check_context(user("a"), num_ctx=100, safety_margin=-0.1)

    def test_truncation_suspected(self):
        assert truncation_suspected(Usage(4096, 10), 4096) is True
        assert truncation_suspected(Usage(4050, 10), 4096) is True  # в пределах допуска 2%
        assert truncation_suspected(Usage(2000, 10), 4096) is False
        assert truncation_suspected(Usage(100, 10), 0) is False


@pytest.mark.unit
class TestKeepAlive:
    @pytest.mark.parametrize(
        "value, seconds",
        [("5m", 300.0), ("90s", 90.0), ("1h30m", 5400.0), ("1.5h", 5400.0), ("500ms", 0.5), ("0", 0.0), (0, 0.0),
         (120, 120.0), ("45", 45.0), (2.5, 2.5)],
    )
    def test_durations(self, value, seconds):
        assert parse_keep_alive(value) == pytest.approx(seconds)

    @pytest.mark.parametrize("value", [-1, "-1", "-1m", -0.5])
    def test_negative_means_forever(self, value):
        assert parse_keep_alive(value) == math.inf

    @pytest.mark.parametrize("value", ["", "abc", "5 minutes", "m5", "5d", "1h-30m"])
    def test_garbage_is_rejected(self, value):
        with pytest.raises(ValueError):
            parse_keep_alive(value)

    def test_wrong_types(self):
        for bad in (True, None, [5]):
            with pytest.raises(TypeError):
                parse_keep_alive(bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            parse_keep_alive(float("nan"))


@pytest.mark.unit
class TestPayload:
    def test_native_chat_request(self):
        async def scenario():
            backend, rec = make(chat_ok(), num_ctx=8192, keep_alive="10m")
            await backend.generate(
                [ChatMessage("system", "Ты ассистент поддержки"), ChatMessage("user", "Где мой возврат?")],
                params=GenerationParams(max_tokens=128, temperature=0.0, top_p=0.9, stop=["###"], seed=7),
            )
            return rec

        rec = run_virtual(scenario())
        request = rec.requests[0]
        assert request.method == "POST" and request.url.path == "/api/chat"
        body = rec.last_json
        assert body["model"] == MODEL and body["stream"] is False
        assert body["messages"] == [
            {"role": "system", "content": "Ты ассистент поддержки"},
            {"role": "user", "content": "Где мой возврат?"},
        ]
        assert body["keep_alive"] == "10m"
        assert body["options"] == {
            "num_ctx": 8192, "num_predict": 128, "temperature": 0.0, "top_p": 0.9, "stop": ["###"], "seed": 7,
        }
        assert "max_tokens" not in body and "stream_options" not in body

    def test_num_ctx_is_always_explicit(self):
        async def scenario():
            backend, rec = make(chat_ok())
            await backend.generate("привет")
            return rec.last_json

        body = run_virtual(scenario())
        assert body["options"] == {"num_ctx": DEFAULT_NUM_CTX}
        assert body["keep_alive"] == "5m"

    def test_extra_goes_to_options_or_top_level(self):
        async def scenario():
            backend, rec = make(chat_ok())
            await backend.generate(
                "привет", params=GenerationParams(extra={"top_k": 20, "keep_alive": 0, "format": "json"})
            )
            return rec.last_json

        body = run_virtual(scenario())
        assert body["options"]["top_k"] == 20
        assert body["keep_alive"] == 0 and body["format"] == "json"
        assert "top_k" not in body and "keep_alive" not in body["options"]

    def test_num_ctx_in_extra_is_rejected(self):
        async def scenario():
            backend, rec = make(chat_ok())
            with pytest.raises(ValueError):
                await backend.generate("привет", params=GenerationParams(extra={"num_ctx": 100000}))
            return rec.requests

        assert run_virtual(scenario()) == []

    def test_invalid_keep_alive_is_rejected_before_network(self):
        async def scenario():
            backend, rec = make(chat_ok())
            with pytest.raises(ValueError):
                await backend.generate("привет", params=GenerationParams(extra={"keep_alive": "навсегда"}))
            return rec.requests

        assert run_virtual(scenario()) == []

    def test_payload_defaults_merge_and_call_wins(self):
        async def scenario():
            backend, rec = make(
                chat_ok(), payload_defaults={"options": {"top_k": 20, "temperature": 0.7}, "think": False}
            )
            await backend.generate("привет", params=GenerationParams(temperature=0.1))
            return rec.last_json

        body = run_virtual(scenario())
        assert body["options"]["top_k"] == 20
        assert body["options"]["temperature"] == 0.1
        assert body["think"] is False and body["model"] == MODEL

    def test_stream_request_flag(self):
        async def scenario():
            backend, rec = make(lambda r: httpx.Response(200, content=STREAM_BODY))
            await collect_stream(backend.stream("привет"))
            return rec.last_json

        body = run_virtual(scenario())
        assert body["stream"] is True and "stream_options" not in body

    def test_prompt_that_does_not_fit_fails_before_network(self):
        async def scenario():
            backend, rec = make(chat_ok(), num_ctx=512, reply_reserve=100)
            with pytest.raises(PromptTooLongError) as info:
                await backend.generate("договор " * 400)
            return info.value, rec.requests

        error, requests = run_virtual(scenario())
        assert requests == []
        assert isinstance(error, BackendError)
        assert error.kind == KIND_CONTEXT_LENGTH and error.status is None
        assert error.check.num_ctx == 512 and error.check.overflow > 0
        assert "512" in str(error)

    def test_stream_also_checks_context(self):
        async def scenario():
            backend, rec = make(lambda r: httpx.Response(200, content=STREAM_BODY), num_ctx=512)
            with pytest.raises(PromptTooLongError):
                async for _ in backend.stream("договор " * 400):
                    pass
            return rec.requests

        assert run_virtual(scenario()) == []

    def test_max_tokens_counts_against_context(self):
        async def scenario():
            backend, rec = make(chat_ok(), num_ctx=600, chars_per_token=2.5)
            text = "а" * 600  # ~240 токенов с запасом ~280
            await backend.generate(text, params=GenerationParams(max_tokens=100))  # помещается
            with pytest.raises(PromptTooLongError):
                await backend.generate(text, params=GenerationParams(max_tokens=400))
            return len(rec.requests)

        assert run_virtual(scenario()) == 1

    def test_enforce_context_can_be_disabled(self):
        async def scenario():
            backend, rec = make(chat_ok(), num_ctx=512, enforce_context=False)
            await backend.generate("договор " * 400)
            return len(rec.requests)

        assert run_virtual(scenario()) == 1


@pytest.mark.unit
class TestParsing:
    def test_completion(self):
        async def scenario():
            backend, _ = make(chat_ok())
            return backend.name, await backend.generate("Где возврат?")

        name, completion = run_virtual(scenario())
        assert name == f"ollama:{MODEL}"
        assert completion.text == "Возврат оформлен, деньги придут за 3 дня."
        assert completion.usage == Usage(26, 18)
        assert completion.finish_reason == "stop" and not completion.truncated
        assert completion.model == MODEL and completion.backend == name

    def test_done_reason_length_is_truncation(self):
        async def scenario():
            backend, _ = make(chat_ok(dict(CHAT_DONE, done_reason="length")))
            return await backend.generate("q")

        assert run_virtual(scenario()).truncated is True

    def test_missing_done_reason_means_stop(self):
        data = {k: v for k, v in CHAT_DONE.items() if k != "done_reason"}

        async def scenario():
            backend, _ = make(chat_ok(data))
            return await backend.generate("q")

        assert run_virtual(scenario()).finish_reason == "stop"

    def test_empty_content_and_missing_counters(self):
        data = {"model": MODEL, "message": {"role": "assistant", "content": None}, "done": True}

        async def scenario():
            backend, _ = make(chat_ok(data))
            return await backend.generate("q")

        completion = run_virtual(scenario())
        assert completion.text == "" and completion.usage == Usage(0, 0)

    @pytest.mark.parametrize("body", [{"done": True}, {"message": "строка"}, {"message": {"role": "assistant"}}])
    def test_body_without_message_is_protocol_error(self, body):
        async def scenario():
            backend, _ = make(chat_ok(body))
            with pytest.raises(BackendProtocolError) as info:
                await backend.generate("q")
            return info.value

        assert run_virtual(scenario()).status == 502

    def test_load_duration_is_observed(self):
        async def scenario():
            backend, _ = make(chat_ok(CHAT_COLD))
            await backend.generate("q")
            first = (backend.last_load_s, backend.cold_starts)
            return first

        load_s, cold_starts = run_virtual(scenario())
        assert load_s == pytest.approx(12.3) and cold_starts == 1

    def test_warm_request_is_not_a_cold_start(self):
        async def scenario():
            backend, _ = make(chat_ok())
            await backend.generate("q")
            return backend.last_load_s, backend.cold_starts

        load_s, cold_starts = run_virtual(scenario())
        assert load_s == pytest.approx(0.0045) and cold_starts == 0


@pytest.mark.unit
class TestStreaming:
    def test_ndjson_stream(self):
        async def scenario():
            backend, _ = make(lambda r: httpx.Response(200, content=STREAM_BODY))
            chunks = [c async for c in backend.stream("q")]
            return chunks

        chunks = run_virtual(scenario())
        assert [c.delta for c in chunks] == ["Воз", "врат", " ок", ""]
        assert chunks[-1].finish_reason == "stop"
        assert chunks[-1].usage == Usage(26, 3)
        assert all(c.finish_reason is None and c.usage is None for c in chunks[:-1])

    def test_collect_stream(self):
        async def scenario():
            backend, _ = make(lambda r: httpx.Response(200, content=STREAM_BODY))
            return await collect_stream(backend.stream("q"), model=MODEL, backend=backend.name)

        result = run_virtual(scenario())
        assert result.text == "Возврат ок" and result.usage == Usage(26, 3) and result.finish_reason == "stop"

    def test_length_finish_in_stream(self):
        body = ndjson(token("а"), dict(STREAM_DONE_EVENT, done_reason="length"))

        async def scenario():
            backend, _ = make(lambda r: httpx.Response(200, content=body))
            return await collect_stream(backend.stream("q"))

        assert run_virtual(scenario()).truncated is True

    def test_blank_lines_are_ignored(self):
        body = b"\n" + ndjson(token("а"), {"message": {"content": ""}, "done": False}, STREAM_DONE_EVENT) + b"\n\n"

        async def scenario():
            backend, _ = make(lambda r: httpx.Response(200, content=body))
            return await collect_stream(backend.stream("q"))

        assert run_virtual(scenario()).text == "а"

    def test_cut_stream_is_not_a_normal_finish(self):
        body = ndjson(token("Воз"), token("вра"))  # нет строки done

        async def scenario():
            backend, _ = make(lambda r: httpx.Response(200, content=body))
            with pytest.raises(BackendConnectionError) as info:
                await collect_stream(backend.stream("q"))
            return info.value

        error = run_virtual(scenario())
        assert error.partial_text == "Возвра" and error.tokens_emitted == 2

    def test_error_line_inside_stream(self):
        body = ndjson(token("Воз"), {"error": "llama runner process has terminated: signal: killed"})

        async def scenario():
            backend, _ = make(lambda r: httpx.Response(200, content=body))
            with pytest.raises(BackendError) as info:
                await collect_stream(backend.stream("q"))
            return info.value

        error = run_virtual(scenario())
        assert error.status == 500 and "terminated" in str(error)

    def test_broken_json_line(self):
        async def scenario():
            backend, _ = make(lambda r: httpx.Response(200, content=b'{"message": {"cont\n'))
            with pytest.raises(BackendProtocolError):
                await collect_stream(backend.stream("q"))

        run_virtual(scenario())

    def test_stream_deadline_covers_the_whole_stream(self):
        parts = [(0, ndjson(token("а"))), (4, ndjson(token("б"))), (4, ndjson(token("в"))), (4, ndjson(STREAM_DONE_EVENT))]

        async def scenario():
            backend, _ = make(
                lambda r: httpx.Response(200, stream=TimedStream(parts)), default_timeout_s=10.0, cold_start_s=0.0
            )
            started = now()
            with pytest.raises(BackendTimeoutError) as info:
                await collect_stream(backend.stream("q"))
            return now() - started, info.value

        elapsed, error = run_virtual(scenario())
        assert elapsed == pytest.approx(10.0)
        assert error.partial_text == "абв" and error.tokens_emitted == 3


@pytest.mark.unit
class TestErrors:
    def _error(self, response, **kwargs):
        async def scenario():
            backend, _ = make(lambda r: response, **kwargs)
            with pytest.raises(BackendError) as info:
                await backend.generate("q")
            return backend.name, info.value

        return run_virtual(scenario())

    def test_model_not_found_hints_pull(self):
        name, error = self._error(httpx.Response(404, json={"error": f"model '{MODEL}' not found"}))
        assert error.status == 404 and error.backend == name
        assert "not found" in str(error) and f"ollama pull {MODEL}" in str(error)

    def test_server_error_keeps_status_and_message(self):
        _, error = self._error(httpx.Response(500, json={"error": "llama runner process has terminated"}))
        assert error.status == 500 and "terminated" in str(error)
        assert "ollama pull" not in str(error)

    def test_busy_server_keeps_retry_after(self):
        _, error = self._error(httpx.Response(503, json={"error": "server busy, please try again"},
                                              headers={"Retry-After": "2"}))
        assert error.status == 503 and error.retry_after_s == 2.0

    def test_plain_text_body(self):
        _, error = self._error(httpx.Response(502, text="bad gateway"))
        assert error.status == 502 and "bad gateway" in str(error)

    def test_connection_refused(self):
        def refuse(request):
            raise httpx.ConnectError("connection refused")

        async def scenario():
            backend, _ = make(refuse)
            with pytest.raises(BackendConnectionError):
                await backend.generate("q")

        run_virtual(scenario())


# ===========================================================================
# Упражнение 2: холодный старт, прогрев, health, описание модели, память
# ===========================================================================


@pytest.mark.unit
class TestModelNames:
    def test_normalize(self):
        assert normalize_model_name("llama3.2") == "llama3.2:latest"
        assert normalize_model_name(" qwen2.5:7b ") == "qwen2.5:7b"

    def test_same_model(self):
        assert same_model("llama3.2", "llama3.2:latest")
        assert same_model("qwen2.5:7b", "qwen2.5:7b")
        assert not same_model("qwen2.5:7b", "qwen2.5:7b-instruct")
        assert not same_model("qwen2.5:7b", "qwen2.5:3b")
        assert not same_model(None, "llama3.2") and not same_model("llama3.2", "")


@pytest.mark.unit
class TestHealth:
    def _health(self, ps=None, **kwargs):
        async def scenario():
            backend, rec = make(server(ps=ps), **kwargs)
            return await backend.health(), backend, rec

        return run_virtual(scenario())

    def test_loaded_model_is_ready(self):
        status, backend, rec = self._health(PS_LOADED)
        assert status.state == HEALTH_OK and status.model_loaded is True and status.ready
        assert rec.requests[0].url.path == "/api/ps"

    def test_not_loaded_is_degraded_and_not_ready(self):
        status, _, _ = self._health(PS_EMPTY)
        assert status.state == HEALTH_DEGRADED and status.model_loaded is False and not status.ready
        assert "ничего" in status.detail and "warm_up" in status.detail

    def test_other_model_loaded_is_not_ours(self):
        status, _, _ = self._health(PS_OTHER)
        assert status.model_loaded is False and "llama3.2:3b" in status.detail

    def test_model_name_without_tag_matches_latest(self):
        ps = {"models": [dict(PS_LOADED["models"][0], name="llama3.2:latest", model="llama3.2:latest")]}

        async def scenario():
            backend = OllamaBackend("llama3.2", transport=httpx.MockTransport(server(ps=ps)))
            return await backend.health()

        assert run_virtual(scenario()).ready

    def test_partial_offload_is_degraded_only_when_gpu_required(self):
        strict, _, _ = self._health(PS_PARTIAL, require_gpu=True)
        assert strict.state == HEALTH_DEGRADED and strict.model_loaded is True and not strict.ready
        assert "37%" in strict.detail
        relaxed, _, _ = self._health(PS_PARTIAL)
        assert relaxed.ready

    def test_server_down_does_not_raise(self):
        def refuse(request):
            raise httpx.ConnectError("connection refused")

        async def scenario():
            backend, _ = make(refuse)
            return await backend.health()

        status = run_virtual(scenario())
        assert status.state == HEALTH_DOWN and not status.ready

    def test_health_hang_is_down_after_timeout(self):
        async def hang(request):
            await asyncio.sleep(3600)

        async def scenario():
            backend, _ = make(hang, health_timeout_s=2.0)
            started = now()
            return await backend.health(), now() - started

        status, elapsed = run_virtual(scenario())
        assert status.state == HEALTH_DOWN and elapsed == pytest.approx(2.0)

    def test_health_updates_cold_state(self):
        async def scenario():
            backend, rec = make(server(ps=PS_EMPTY))
            assert backend.is_cold()
            await backend.generate("q")
            assert not backend.is_cold()
            await backend.health()  # сервер сообщает: модели в памяти нет
            return backend.is_cold()

        assert run_virtual(scenario()) is True


@pytest.mark.unit
class TestColdStartBudget:
    def test_cold_request_gets_extra_time_warm_request_does_not(self):
        async def slow_chat(request):
            await asyncio.sleep(40)
            return httpx.Response(200, json=CHAT_COLD)

        async def scenario():
            backend, rec = make(server(chat=slow_chat), default_timeout_s=30.0, cold_start_s=30.0)
            t0 = now()
            first = await backend.generate("q")  # 40 с < 30 + 30: холодный старт уложился
            t1 = now()
            with pytest.raises(BackendTimeoutError) as info:
                await backend.generate("q")  # модель тёплая, потолок 30 с
            return first, t1 - t0, now() - t1, info.value

        first, first_s, second_s, error = run_virtual(scenario())
        assert first.text and first_s == pytest.approx(40.0)
        assert second_s == pytest.approx(30.0) and error.budget_s == pytest.approx(30.0)
        assert error.deadline_limited is False

    def test_cold_request_times_out_at_the_extended_ceiling(self):
        async def never(request):
            await asyncio.sleep(1000)

        async def scenario():
            backend, _ = make(never, default_timeout_s=30.0, cold_start_s=25.0)
            started = now()
            with pytest.raises(BackendTimeoutError) as info:
                await backend.generate("q")
            return now() - started, info.value

        elapsed, error = run_virtual(scenario())
        assert elapsed == pytest.approx(55.0) and error.budget_s == pytest.approx(55.0)

    def test_request_deadline_still_wins(self):
        async def never(request):
            await asyncio.sleep(1000)

        async def scenario():
            backend, _ = make(never, default_timeout_s=30.0, cold_start_s=30.0)
            started = now()
            with request_deadline(10.0):
                with pytest.raises(BackendTimeoutError) as info:
                    await backend.generate("q")
            return now() - started, info.value

        elapsed, error = run_virtual(scenario())
        assert elapsed == pytest.approx(10.0)
        assert error.deadline_limited is True and error.budget_s == pytest.approx(10.0)

    def test_model_becomes_cold_after_keep_alive(self):
        async def scenario():
            backend, _ = make(chat_ok(), keep_alive="5m")
            assert backend.is_cold()
            await backend.generate("q")
            states = [backend.is_cold()]
            await asyncio.sleep(299)
            states.append(backend.is_cold())
            await asyncio.sleep(2)
            states.append(backend.is_cold())
            return states

        assert run_virtual(scenario()) == [False, False, True]

    def test_forever_and_zero_keep_alive(self):
        async def scenario():
            forever, _ = make(chat_ok(), keep_alive=-1)
            await forever.generate("q")
            await asyncio.sleep(100_000)
            zero, _ = make(chat_ok(), keep_alive=0)
            await zero.generate("q")
            return forever.is_cold(), zero.is_cold()

        assert run_virtual(scenario()) == (False, True)

    def test_no_extra_time_when_cold_start_is_zero(self):
        async def never(request):
            await asyncio.sleep(1000)

        async def scenario():
            backend, _ = make(never, default_timeout_s=30.0, cold_start_s=0.0)
            started = now()
            with pytest.raises(BackendTimeoutError):
                await backend.generate("q")
            return now() - started

        assert run_virtual(scenario()) == pytest.approx(30.0)

    def test_constructor_validation(self):
        for kwargs in ({"num_ctx": 0}, {"num_ctx": True}, {"cold_start_s": -1.0}, {"keep_alive": "навсегда"}):
            with pytest.raises((ValueError, TypeError)):
                OllamaBackend(MODEL, **kwargs)


@pytest.mark.unit
class TestWarmup:
    def test_warm_up_loads_model_with_explicit_context(self):
        async def scenario():
            backend, rec = make(server(chat=LOAD_DONE), num_ctx=8192, keep_alive="10m")
            result = await backend.warm_up()
            return result, backend, rec, backend.is_cold()

        result, backend, rec, cold = run_virtual(scenario())
        body = rec.last_json
        assert rec.requests[0].url.path == "/api/chat"
        assert body["messages"] == [] and body["stream"] is False
        assert body["keep_alive"] == "10m" and body["options"] == {"num_ctx": 8192}
        assert isinstance(result, WarmupResult)
        assert result.loaded and not result.already_warm
        assert result.load_s == pytest.approx(12.3)
        assert result.keep_alive == "10m"
        assert cold is False
        assert backend.cold_starts == 1

    def test_warm_up_reports_elapsed_virtual_time(self):
        async def slow(request):
            await asyncio.sleep(20)
            return httpx.Response(200, json=LOAD_DONE)

        async def scenario():
            backend, _ = make(slow)
            return await backend.warm_up()

        assert run_virtual(scenario()).elapsed_s == pytest.approx(20.0)

    def test_second_warm_up_refreshes_keep_alive(self):
        async def scenario():
            backend, rec = make(server(chat=LOAD_DONE), keep_alive="5m")
            first = await backend.warm_up()
            await asyncio.sleep(200)
            second = await backend.warm_up()
            await asyncio.sleep(200)  # с первого прогрева прошло бы 400 с, со второго — 200
            return first, second, backend.is_cold(), len(rec.requests)

        first, second, cold, calls = run_virtual(scenario())
        assert not first.already_warm and second.already_warm
        assert cold is False and calls == 2

    def test_warm_up_with_other_keep_alive(self):
        async def scenario():
            backend, rec = make(server(chat=LOAD_DONE), keep_alive="5m")
            await backend.warm_up(keep_alive="1h")
            await asyncio.sleep(1800)
            return rec.last_json["keep_alive"], backend.is_cold()

        assert run_virtual(scenario()) == ("1h", False)

    def test_warm_up_invalid_keep_alive_does_not_touch_network(self):
        async def scenario():
            backend, rec = make(server(chat=LOAD_DONE))
            with pytest.raises(ValueError):
                await backend.warm_up(keep_alive="навсегда")
            return rec.requests

        assert run_virtual(scenario()) == []

    def test_warm_up_unknown_model(self):
        def chat(request):
            return httpx.Response(404, json={"error": f"model '{MODEL}' not found"})

        async def scenario():
            backend, _ = make(server(chat=chat))
            with pytest.raises(BackendError) as info:
                await backend.warm_up()
            return info.value, backend.is_cold()

        error, cold = run_virtual(scenario())
        assert error.status == 404 and "ollama pull" in str(error) and cold is True

    def test_warm_up_timeout_uses_cold_budget(self):
        async def never(request):
            await asyncio.sleep(1000)

        async def scenario():
            backend, _ = make(never, default_timeout_s=30.0, cold_start_s=30.0)
            started = now()
            with pytest.raises(BackendTimeoutError) as info:
                await backend.warm_up()
            return now() - started, info.value

        elapsed, error = run_virtual(scenario())
        assert elapsed == pytest.approx(60.0) and error.budget_s == pytest.approx(60.0)

    def test_warm_up_connection_error(self):
        def refuse(request):
            raise httpx.ConnectError("connection refused")

        async def scenario():
            backend, _ = make(refuse)
            with pytest.raises(BackendConnectionError):
                await backend.warm_up()

        run_virtual(scenario())

    def test_after_warm_up_first_request_has_normal_ceiling(self):
        async def slow_chat(request):
            await asyncio.sleep(40)
            return httpx.Response(200, json=CHAT_DONE)

        async def scenario():
            backend, _ = make(server(chat=slow_chat), default_timeout_s=30.0, cold_start_s=30.0)
            # прогрев тоже идёт через slow_chat: даём ему холодный бюджет 60 с
            await backend.warm_up()
            with pytest.raises(BackendTimeoutError):
                await backend.generate("q")

        run_virtual(scenario())


@pytest.mark.unit
class TestDescribe:
    def test_model_info(self):
        async def scenario():
            backend, rec = make(server(), num_ctx=8192)
            return await backend.describe(), rec

        info, rec = run_virtual(scenario())
        assert rec.requests[0].url.path == "/api/tags"
        assert info.name == MODEL and info.backend == f"ollama:{MODEL}" and info.local
        assert info.context_tokens == 8192
        assert info.quantization == "Q4_K_M"
        assert info.extra["parameter_size"] == "7.6B" and info.extra["family"] == "qwen2"
        assert info.extra["size_bytes"] == 4_683_087_332
        assert info.fits(7000, max_tokens=1000) and not info.fits(7500, max_tokens=1000)

    def test_context_is_the_configured_num_ctx(self):
        async def scenario():
            small, _ = make(server(), num_ctx=2048)
            large, _ = make(server(), num_ctx=32768)
            return (await small.describe()).context_tokens, (await large.describe()).context_tokens

        assert run_virtual(scenario()) == (2048, 32768)

    def test_describe_is_cached(self):
        async def scenario():
            backend, rec = make(server())
            await backend.describe()
            await backend.describe()
            return len(rec.requests)

        assert run_virtual(scenario()) == 1

    def test_missing_model_is_error_and_is_not_cached(self):
        pulled = {"models": []}

        async def scenario():
            state = {"tags": pulled}

            def respond(request):
                return httpx.Response(200, json=state["tags"])

            backend, rec = make(respond)
            with pytest.raises(BackendError) as info:
                await backend.describe()
            state["tags"] = TAGS  # администратор выполнил ollama pull
            return info.value, (await backend.describe()).name

        error, name = run_virtual(scenario())
        assert error.status == 404 and "ollama pull" in str(error)
        assert name == MODEL

    def test_latest_tag_is_matched(self):
        async def scenario():
            backend = OllamaBackend("llama3.2", transport=httpx.MockTransport(server()))
            return await backend.describe()

        assert run_virtual(scenario()).extra["parameter_size"] == "3.2B"


@pytest.mark.unit
class TestKvReserved:
    def test_context_is_multiplied_by_parallel(self):
        per_token = 131072  # Llama 3 8B, fp16: 128 КиБ на токен
        assert kv_reserved_bytes(8192, 1, per_token) == 1 * GIB
        assert kv_reserved_bytes(8192, 4, per_token) == 4 * GIB
        assert kv_reserved_bytes(2048, 4, per_token) == GIB

    def test_validation(self):
        for args in ((0, 1, 10), (10, 0, 10), (10, 1, 0), (-1, 1, 10)):
            with pytest.raises(ValueError):
                kv_reserved_bytes(*args)


@pytest.mark.unit
class TestLifecycle:
    def test_matches_inference_backend_protocol(self):
        backend, _ = make(chat_ok())
        assert isinstance(backend, InferenceBackend)

    def test_close_only_own_client(self):
        async def scenario():
            external = httpx.AsyncClient(base_url="http://x", transport=httpx.MockTransport(chat_ok()))
            borrowed = OllamaBackend(MODEL, client=external)
            await borrowed.aclose()
            kept_open = not external.is_closed
            async with OllamaBackend(MODEL, transport=httpx.MockTransport(chat_ok())) as owned:
                client = owned._client
            await external.aclose()
            return kept_open, client.is_closed

        assert run_virtual(scenario()) == (True, True)


@pytest.mark.integration
class TestOllamaIntegration:
    """Нужен локальный Ollama с загруженной моделью: pytest -m integration."""

    def test_real_server(self):
        pytest.skip("Требуется запущенный Ollama с моделью — запускайте вручную")
