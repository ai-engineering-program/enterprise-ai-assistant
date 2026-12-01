import asyncio
import json
import math
import os

import httpx
import pytest

from app.llm.backend import (
    HEALTH_DEGRADED,
    HEALTH_DOWN,
    HEALTH_OK,
    BackendError,
    BackendTimeoutError,
    InferenceBackend,
    OpenAICompatBackend,
)
from app.llm.vllm import (
    DEFAULT_LOAD_POLICY,
    DEFAULT_METRIC_NAMES,
    GIB,
    LOAD_BUSY,
    LOAD_OK,
    LOAD_OVERLOADED,
    LOAD_UNKNOWN,
    REASON_KV_FULL,
    REASON_KV_HIGH,
    REASON_NO_METRICS,
    REASON_QUEUE_FULL,
    REASON_QUEUE_GROWING,
    LoadPolicy,
    MetricNames,
    Sample,
    VllmBackend,
    VllmLoad,
    assess_load,
    extract_load,
    parse_prometheus_text,
    queue_wait_estimate_s,
    safe_gpu_memory_utilization,
    vllm_options,
)
from app.reliability.deadline import DEADLINE_HEADER, request_deadline
from app.reliability.vtime import now, run_virtual

MODEL = "qwen2.5-7b-instruct"

# Типичный фрагмент ответа GET /metrics у vLLM (формат текстовый, Prometheus exposition).
# Имена метрик зависят от версии сервера: здесь «старое» имя доли KV cache.
METRICS_TEXT = """\
# HELP python_gc_objects_collected_total Objects collected during gc
# TYPE python_gc_objects_collected_total counter
python_gc_objects_collected_total{generation="0"} 12345.0
# HELP vllm:num_requests_running Number of requests in model execution batches.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0",model_name="qwen2.5-7b-instruct"} 24.0
# HELP vllm:num_requests_waiting Number of requests waiting to be processed.
# TYPE vllm:num_requests_waiting gauge
vllm:num_requests_waiting{engine="0",model_name="qwen2.5-7b-instruct"} 3.0
# HELP vllm:gpu_cache_usage_perc GPU KV-cache usage. 1 means 100 percent usage.
# TYPE vllm:gpu_cache_usage_perc gauge
vllm:gpu_cache_usage_perc{engine="0",model_name="qwen2.5-7b-instruct"} 0.4375
# HELP vllm:num_preemptions_total Cumulative number of preemption from the engine.
# TYPE vllm:num_preemptions_total counter
vllm:num_preemptions_total{engine="0",model_name="qwen2.5-7b-instruct"} 2.0
# HELP vllm:time_to_first_token_seconds Histogram of time to first token in seconds.
# TYPE vllm:time_to_first_token_seconds histogram
vllm:time_to_first_token_seconds_bucket{le="0.1",model_name="qwen2.5-7b-instruct"} 10.0
vllm:time_to_first_token_seconds_bucket{le="+Inf",model_name="qwen2.5-7b-instruct"} 40.0
vllm:time_to_first_token_seconds_sum{model_name="qwen2.5-7b-instruct"} 21.5
vllm:time_to_first_token_seconds_count{model_name="qwen2.5-7b-instruct"} 40.0
"""


def metrics_text(running=0, waiting=0, kv=0.1, kv_name="vllm:gpu_cache_usage_perc", model=MODEL, extra=""):
    lab = f'{{model_name="{model}"}}'
    return (
        f"vllm:num_requests_running{lab} {running}\n"
        f"vllm:num_requests_waiting{lab} {waiting}\n"
        f"{kv_name}{lab} {kv}\n" + extra
    )


class Recorder:
    def __init__(self, routes):
        self.routes = routes  # путь -> callable(request) | httpx.Response
        self.requests = []

    async def __call__(self, request):
        self.requests.append(request)
        route = self.routes.get(request.url.path)
        if route is None:
            return httpx.Response(404, json={"error": {"message": "not found"}})
        result = route(request) if callable(route) else route
        if asyncio.iscoroutine(result):
            result = await result
        return result

    def paths(self):
        return [r.url.path for r in self.requests]


MODELS_BODY = {"object": "list", "data": [{"id": MODEL, "object": "model", "max_model_len": 32768}]}
CHAT_BODY = {
    "model": MODEL,
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "Возврат оформлен"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 12, "completion_tokens": 5},
}


def healthy_routes(metrics=None, **extra):
    routes = {
        "/v1/models": httpx.Response(200, json=MODELS_BODY),
        "/v1/chat/completions": httpx.Response(200, json=CHAT_BODY),
        "/metrics": httpx.Response(200, text=metrics if metrics is not None else metrics_text()),
    }
    routes.update(extra)
    return routes


def make(routes, **kwargs):
    rec = routes if isinstance(routes, Recorder) else Recorder(routes)
    backend = VllmBackend(MODEL, base_url="http://gpu-01:8000", transport=httpx.MockTransport(rec), **kwargs)
    return backend, rec


# ---------------------------------------------------------------------------
# Разбор текстового формата Prometheus
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestParsePrometheus:
    def test_skips_comments_and_blank_lines(self):
        assert parse_prometheus_text("# HELP a b\n# TYPE a gauge\n\n   \n") == []

    def test_sample_without_labels(self):
        [s] = parse_prometheus_text("process_cpu_seconds_total 12.5\n")
        assert s.name == "process_cpu_seconds_total"
        assert dict(s.labels) == {}
        assert s.value == 12.5

    def test_sample_with_labels(self):
        [s] = parse_prometheus_text('vllm:num_requests_waiting{engine="0",model_name="m"} 3.0')
        assert s.name == "vllm:num_requests_waiting"
        assert dict(s.labels) == {"engine": "0", "model_name": "m"}
        assert s.value == 3.0

    def test_real_fragment(self):
        samples = parse_prometheus_text(METRICS_TEXT)
        by_name = {}
        for s in samples:
            by_name.setdefault(s.name, []).append(s)
        assert by_name["vllm:num_requests_running"][0].value == 24.0
        assert by_name["vllm:gpu_cache_usage_perc"][0].value == pytest.approx(0.4375)
        buckets = by_name["vllm:time_to_first_token_seconds_bucket"]
        assert [s.labels["le"] for s in buckets] == ["0.1", "+Inf"]
        assert len(samples) == 9

    def test_label_value_with_brace_comma_and_space(self):
        [s] = parse_prometheus_text('m{path="/a}b,c d",x="1"} 7')
        assert s.labels["path"] == "/a}b,c d"
        assert s.labels["x"] == "1"
        assert s.value == 7.0

    def test_label_escapes(self):
        [s] = parse_prometheus_text(r'm{a="say \"hi\"",b="line\nbreak",c="back\\slash"} 1')
        assert s.labels["a"] == 'say "hi"'
        assert s.labels["b"] == "line\nbreak"
        assert s.labels["c"] == "back\\slash"

    def test_trailing_comma_and_empty_braces(self):
        a, b = parse_prometheus_text('m{a="1",} 1\nn{} 2\n')
        assert dict(a.labels) == {"a": "1"}
        assert dict(b.labels) == {}
        assert b.value == 2.0

    def test_special_values(self):
        samples = parse_prometheus_text("a NaN\nb +Inf\nc -Inf\nd 1e3\ne 7\n")
        assert math.isnan(samples[0].value)
        assert samples[1].value == math.inf
        assert samples[2].value == -math.inf
        assert samples[3].value == 1000.0
        assert samples[4].value == 7.0

    def test_optional_timestamp_is_ignored(self):
        [s] = parse_prometheus_text('m{a="1"} 5 1712345678000')
        assert s.value == 5.0

    def test_crlf_line_endings(self):
        samples = parse_prometheus_text("a 1\r\nb 2\r\n")
        assert [(s.name, s.value) for s in samples] == [("a", 1.0), ("b", 2.0)]

    def test_malformed_lines_are_skipped_not_fatal(self):
        text = 'good_one 1\nbroken{a="1" 5\nno_value\nbad_value abc\nunterminated{a="x} 3\nalso_good{k="v"} 2\n'
        assert [s.name for s in parse_prometheus_text(text)] == ["good_one", "also_good"]

    def test_labels_are_read_only(self):
        [s] = parse_prometheus_text('m{a="1"} 1')
        with pytest.raises(TypeError):
            s.labels["a"] = "2"


# ---------------------------------------------------------------------------
# Извлечение нагрузки
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestExtractLoad:
    def test_reads_queue_and_kv_cache(self):
        load = extract_load(parse_prometheus_text(METRICS_TEXT))
        assert load.running == 24.0
        assert load.waiting == 3.0
        assert load.kv_cache_usage == pytest.approx(0.4375)
        assert load.preemptions_total == 2.0
        assert load.known is True

    def test_missing_metrics_are_none_not_zero(self):
        load = extract_load([])
        assert load.running is None and load.waiting is None and load.kv_cache_usage is None
        assert load.known is False

    def test_only_one_metric_present(self):
        load = extract_load([Sample("vllm:num_requests_waiting", {}, 5.0)])
        assert load.waiting == 5.0
        assert load.running is None
        assert load.known is True

    def test_renamed_kv_metric_is_found_by_candidate_name(self):
        samples = parse_prometheus_text('vllm:kv_cache_usage_perc{model_name="m"} 0.9')
        assert extract_load(samples).kv_cache_usage == pytest.approx(0.9)

    def test_first_candidate_with_data_wins(self):
        samples = [Sample("vllm:gpu_cache_usage_perc", {}, 0.2), Sample("vllm:kv_cache_usage_perc", {}, 0.9)]
        assert extract_load(samples).kv_cache_usage == pytest.approx(0.2)

    def test_names_are_configurable(self):
        names = MetricNames(running=("my:running",), waiting=("my:waiting",), kv_cache_usage=("my:kv",))
        samples = [Sample("my:running", {}, 2.0), Sample("my:waiting", {}, 4.0), Sample("my:kv", {}, 0.5),
                   Sample("vllm:num_requests_waiting", {}, 99.0)]
        load = extract_load(samples, names)
        assert (load.running, load.waiting, load.kv_cache_usage) == (2.0, 4.0, 0.5)

    def test_percent_scale(self):
        names = MetricNames(kv_cache_usage=("srv:kv_percent",), kv_cache_scale=0.01)
        load = extract_load([Sample("srv:kv_percent", {}, 87.0)], names)
        assert load.kv_cache_usage == pytest.approx(0.87)

    def test_several_series_queues_sum_and_kv_takes_worst(self):
        samples = [
            Sample("vllm:num_requests_waiting", {"engine": "0"}, 3.0),
            Sample("vllm:num_requests_waiting", {"engine": "1"}, 4.0),
            Sample("vllm:gpu_cache_usage_perc", {"engine": "0"}, 0.3),
            Sample("vllm:gpu_cache_usage_perc", {"engine": "1"}, 0.8),
        ]
        load = extract_load(samples)
        assert load.waiting == 7.0
        assert load.kv_cache_usage == pytest.approx(0.8)

    def test_model_name_filter(self):
        samples = [
            Sample("vllm:num_requests_waiting", {"model_name": "a"}, 3.0),
            Sample("vllm:num_requests_waiting", {"model_name": "b"}, 10.0),
            Sample("vllm:num_requests_running", {}, 1.0),
        ]
        load = extract_load(samples, model_name="a")
        assert load.waiting == 3.0
        assert load.running == 1.0  # серия без метки model_name не отбрасывается

    def test_nan_and_inf_are_ignored(self):
        samples = [Sample("vllm:num_requests_waiting", {}, math.nan), Sample("vllm:num_requests_running", {}, math.inf)]
        load = extract_load(samples)
        assert load.waiting is None and load.running is None

    def test_histogram_series_are_not_confused_with_gauges(self):
        samples = parse_prometheus_text(METRICS_TEXT)
        assert extract_load(samples).waiting == 3.0  # а не сумма всех серий с похожим префиксом


# ---------------------------------------------------------------------------
# Политика допуска
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestAssessLoad:
    def test_unknown_load_fails_open(self):
        a = assess_load(VllmLoad(error="boom"))
        assert a.level == LOAD_UNKNOWN
        assert a.accept is True
        assert REASON_NO_METRICS in a.reasons

    def test_ok(self):
        a = assess_load(VllmLoad(running=10, waiting=0, kv_cache_usage=0.4))
        assert (a.level, a.accept, a.reasons) == (LOAD_OK, True, ())

    def test_queue_thresholds(self):
        policy = LoadPolicy(busy_waiting=4, max_waiting=16)
        assert assess_load(VllmLoad(waiting=3), policy).level == LOAD_OK
        busy = assess_load(VllmLoad(waiting=4), policy)
        assert busy.level == LOAD_BUSY and busy.accept and busy.reasons == (REASON_QUEUE_GROWING,)
        assert assess_load(VllmLoad(waiting=16), policy).level == LOAD_BUSY
        over = assess_load(VllmLoad(waiting=17), policy)
        assert over.level == LOAD_OVERLOADED and not over.accept and over.reasons == (REASON_QUEUE_FULL,)

    def test_kv_thresholds(self):
        policy = LoadPolicy(kv_busy=0.85, kv_critical=0.95)
        assert assess_load(VllmLoad(kv_cache_usage=0.84), policy).level == LOAD_OK
        busy = assess_load(VllmLoad(kv_cache_usage=0.85), policy)
        assert busy.level == LOAD_BUSY and busy.reasons == (REASON_KV_HIGH,)
        over = assess_load(VllmLoad(kv_cache_usage=0.95), policy)
        assert over.level == LOAD_OVERLOADED and over.reasons == (REASON_KV_FULL,) and not over.accept

    def test_worst_signal_wins_and_reasons_are_listed(self):
        policy = LoadPolicy(busy_waiting=2, max_waiting=8, kv_busy=0.8, kv_critical=0.95)
        a = assess_load(VllmLoad(waiting=3, kv_cache_usage=0.97), policy)
        assert a.level == LOAD_OVERLOADED
        assert a.reasons == (REASON_QUEUE_GROWING, REASON_KV_FULL)
        b = assess_load(VllmLoad(waiting=9, kv_cache_usage=0.5), policy)
        assert b.reasons == (REASON_QUEUE_FULL,)

    def test_missing_signal_does_not_trigger(self):
        assert assess_load(VllmLoad(running=5)).level == LOAD_OK

    def test_default_policy_is_used(self):
        assert assess_load(VllmLoad(waiting=DEFAULT_LOAD_POLICY.max_waiting + 1)).level == LOAD_OVERLOADED

    def test_wait_estimate_is_attached(self):
        a = assess_load(VllmLoad(running=20, waiting=10, kv_cache_usage=0.5), avg_service_s=4.0)
        assert a.estimated_wait_s == pytest.approx(2.0)
        assert assess_load(VllmLoad(running=20, waiting=10), avg_service_s=None).estimated_wait_s is None
        assert assess_load(VllmLoad(waiting=10), avg_service_s=4.0).estimated_wait_s is None

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"busy_waiting": 0},
            {"busy_waiting": 5, "max_waiting": 4},
            {"busy_waiting": True},
            {"kv_busy": 0.0},
            {"kv_busy": 0.9, "kv_critical": 0.8},
            {"kv_critical": 1.2},
        ],
    )
    def test_policy_validation(self, kwargs):
        with pytest.raises(ValueError):
            LoadPolicy(**kwargs)


@pytest.mark.unit
class TestQueueWaitEstimate:
    def test_littles_law(self):
        # 24 выполняются, каждый занимает 3 с: освобождается 8 мест в секунду; 16 ждущих -> 2 с
        assert queue_wait_estimate_s(16, 24, 3.0) == pytest.approx(2.0)

    def test_empty_queue_is_zero_even_when_idle(self):
        assert queue_wait_estimate_s(0, 0, 3.0) == 0.0

    def test_stalled_server_is_unknown(self):
        assert queue_wait_estimate_s(5, 0, 3.0) is None

    @pytest.mark.parametrize("args", [(-1, 1, 1.0), (1, -1, 1.0), (1, 1, 0.0), (1, 1, -2.0)])
    def test_invalid_arguments(self, args):
        with pytest.raises(ValueError):
            queue_wait_estimate_s(*args)


@pytest.mark.unit
class TestSafeUtilization:
    def test_story_numbers(self):
        # A100 80 ГБ, сосед (embedding-модель) занял 12 ГБ, запас 2 ГиБ: (80 - 12 - 2.15) / 80 = 0,8231 -> 0,82
        assert safe_gpu_memory_utilization(80 * 10**9, 12 * 10**9) == pytest.approx(0.82)

    def test_without_neighbors_is_capped(self):
        assert safe_gpu_memory_utilization(80 * 10**9, 0) == pytest.approx(0.95)

    def test_custom_margin_and_cap(self):
        assert safe_gpu_memory_utilization(80 * 10**9, 10 * 10**9, margin_bytes=0, max_utilization=0.85) == pytest.approx(0.85)
        assert safe_gpu_memory_utilization(80 * 10**9, 10 * 10**9, margin_bytes=0) == pytest.approx(0.87)

    def test_rounds_down_never_up(self):
        # свободно ровно 0,8999 -> 0,89
        total = 10_000
        assert safe_gpu_memory_utilization(total, 1_001, margin_bytes=0) == pytest.approx(0.89)

    def test_exact_value_is_not_lost_to_float_error(self):
        assert safe_gpu_memory_utilization(100 * GIB, 18 * GIB, margin_bytes=2 * GIB) == pytest.approx(0.80)

    @pytest.mark.parametrize(
        "args, kwargs",
        [
            ((80 * 10**9, 80 * 10**9), {}),
            ((80 * 10**9, 79 * 10**9), {"margin_bytes": 2 * GIB}),
            ((0, 0), {}),
            ((80 * 10**9, -1), {}),
        ],
    )
    def test_does_not_fit_raises(self, args, kwargs):
        with pytest.raises(ValueError):
            safe_gpu_memory_utilization(*args, **kwargs)


@pytest.mark.unit
class TestVllmOptions:
    def test_passthrough(self):
        assert vllm_options({"default_timeout_s": 20.0, "quantization": "awq"}) == {"default_timeout_s": 20.0, "quantization": "awq"}

    def test_load_policy_dict_becomes_dataclass(self):
        opts = vllm_options({"load_policy": {"busy_waiting": 2, "max_waiting": 6}})
        assert opts["load_policy"] == LoadPolicy(busy_waiting=2, max_waiting=6)

    def test_metric_names_dict_becomes_dataclass(self):
        opts = vllm_options({"metric_names": {"kv_cache_usage": "srv:kv", "waiting": ["a", "b"], "kv_cache_scale": 0.01}})
        names = opts["metric_names"]
        assert names.kv_cache_usage == ("srv:kv",)
        assert names.waiting == ("a", "b")
        assert names.kv_cache_scale == 0.01
        assert names.running == DEFAULT_METRIC_NAMES.running

    def test_unknown_field_is_a_config_error(self):
        with pytest.raises(ValueError):
            vllm_options({"load_policy": {"max_waitng": 6}})
        with pytest.raises(ValueError):
            vllm_options({"metric_names": {"kv": "x"}})

    def test_input_is_not_mutated(self):
        original = {"load_policy": {"max_waiting": 6}}
        vllm_options(original)
        assert original == {"load_policy": {"max_waiting": 6}}


# ---------------------------------------------------------------------------
# Адаптер
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestVllmBackend:
    def test_is_an_inference_backend_built_on_openai_compat(self):
        backend, _ = make(healthy_routes())
        assert isinstance(backend, OpenAICompatBackend)
        assert isinstance(backend, InferenceBackend)
        assert backend.kind == "vllm"
        assert backend.name == f"vllm:{MODEL}"

    def test_generate_goes_through_chat_completions(self):
        async def scenario():
            backend, rec = make(healthy_routes())
            completion = await backend.generate("Статус заказа 4411?")
            return completion, rec

        completion, rec = run_virtual(scenario())
        assert completion.text == "Возврат оформлен"
        assert rec.paths() == ["/v1/chat/completions"]
        assert json.loads(rec.requests[0].content)["model"] == MODEL

    def test_describe_reports_context_quantization_and_schema_support(self):
        async def scenario():
            backend, _ = make(healthy_routes(), quantization="awq")
            return await backend.describe()

        info = run_virtual(scenario())
        assert info.context_tokens == 32768
        assert info.quantization == "awq"
        assert info.supports_json_schema is True
        assert info.backend == f"vllm:{MODEL}"

    def test_describe_without_quantization(self):
        async def scenario():
            backend, _ = make(healthy_routes())
            return await backend.describe()

        assert run_virtual(scenario()).quantization is None

    def test_metrics_returns_samples_and_sends_no_deadline_header(self):
        async def scenario():
            backend, rec = make(healthy_routes(), api_key="secret")
            with request_deadline(10.0):
                samples = await backend.metrics()
            return samples, rec

        samples, rec = run_virtual(scenario())
        assert any(s.name == "vllm:num_requests_waiting" for s in samples)
        assert DEADLINE_HEADER.lower() not in {k.lower() for k in rec.requests[0].headers}
        assert rec.requests[0].headers["authorization"] == "Bearer secret"

    def test_metrics_http_error_is_backend_error(self):
        async def scenario():
            backend, _ = make({"/metrics": httpx.Response(503, text="starting")})
            with pytest.raises(BackendError) as info:
                await backend.metrics()
            return info.value

        assert run_virtual(scenario()).status == 503

    def test_metrics_timeout_uses_health_timeout(self):
        async def slow(request):
            await asyncio.sleep(30)
            return httpx.Response(200, text="")

        async def scenario():
            backend, _ = make({"/metrics": slow}, health_timeout_s=2.0)
            started = now()
            with pytest.raises(BackendTimeoutError):
                await backend.metrics()
            return now() - started

        assert run_virtual(scenario()) == pytest.approx(2.0)

    def test_load_reads_only_own_model(self):
        text = metrics_text(running=5, waiting=1) + metrics_text(running=50, waiting=40, model="other-model")

        async def scenario():
            backend, _ = make(healthy_routes(metrics=text))
            return await backend.load()

        load = run_virtual(scenario())
        assert (load.running, load.waiting) == (5.0, 1.0)

    def test_load_never_raises(self):
        async def boom(request):
            raise httpx.ConnectError("connection refused")

        async def scenario():
            backend, _ = make({"/metrics": boom})
            return await backend.load()

        load = run_virtual(scenario())
        assert load.known is False
        assert load.error

    def test_load_timeout_is_an_unknown_load(self):
        async def slow(request):
            await asyncio.sleep(60)
            return httpx.Response(200, text="")

        async def scenario():
            backend, _ = make({"/metrics": slow}, health_timeout_s=1.0)
            return await backend.load(), now()

        load, elapsed = run_virtual(scenario())
        assert not load.known and load.error
        assert elapsed == pytest.approx(1.0)

    def test_custom_metric_names_from_constructor(self):
        names = MetricNames(kv_cache_usage=("vllm:kv_cache_usage_perc",))
        text = metrics_text(waiting=2, kv=0.91, kv_name="vllm:kv_cache_usage_perc")

        async def scenario():
            backend, _ = make(healthy_routes(metrics=text), metric_names=names)
            return await backend.load()

        assert run_virtual(scenario()).kv_cache_usage == pytest.approx(0.91)

    def test_admit_uses_policy_and_wait_estimate(self):
        text = metrics_text(running=10, waiting=20, kv=0.5)

        async def scenario():
            backend, _ = make(healthy_routes(metrics=text), load_policy=LoadPolicy(busy_waiting=4, max_waiting=16))
            return await backend.admit(avg_service_s=2.0)

        a = run_virtual(scenario())
        assert a.level == LOAD_OVERLOADED and a.accept is False
        assert a.estimated_wait_s == pytest.approx(4.0)

    def test_admit_with_dead_metrics_endpoint_accepts(self):
        async def scenario():
            backend, _ = make({"/metrics": httpx.Response(500, text="oops")})
            return await backend.admit()

        a = run_virtual(scenario())
        assert a.level == LOAD_UNKNOWN and a.accept is True


@pytest.mark.unit
class TestVllmHealth:
    def test_healthy_server(self):
        async def scenario():
            backend, _ = make(healthy_routes())
            return await backend.health()

        status = run_virtual(scenario())
        assert status.state == HEALTH_OK and status.ready is True

    def test_overloaded_server_is_degraded_and_says_why(self):
        text = metrics_text(running=64, waiting=40, kv=0.99)

        async def scenario():
            backend, _ = make(healthy_routes(metrics=text))
            return await backend.health()

        status = run_virtual(scenario())
        assert status.state == HEALTH_DEGRADED
        assert status.ready is False
        assert REASON_QUEUE_FULL in status.detail and REASON_KV_FULL in status.detail
        assert status.model_loaded is True

    def test_busy_server_is_still_ok(self):
        async def scenario():
            backend, _ = make(healthy_routes(metrics=metrics_text(running=64, waiting=6, kv=0.9)))
            return await backend.health()

        assert run_virtual(scenario()).state == HEALTH_OK

    def test_broken_metrics_do_not_break_health(self):
        async def scenario():
            backend, _ = make(healthy_routes(**{"/metrics": httpx.Response(500, text="oops")}))
            return await backend.health()

        assert run_virtual(scenario()).state == HEALTH_OK

    def test_server_down(self):
        async def refuse(request):
            raise httpx.ConnectError("refused")

        async def scenario():
            backend, rec = make({"/v1/models": refuse, "/metrics": refuse})
            return await backend.health(), rec

        status, rec = run_virtual(scenario())
        assert status.state == HEALTH_DOWN
        assert "/metrics" not in rec.paths()  # у мёртвого сервера метрики не спрашиваем

    def test_model_missing_is_degraded_without_metrics_call(self):
        async def scenario():
            routes = healthy_routes(**{"/v1/models": httpx.Response(200, json={"data": [{"id": "other"}]})})
            backend, rec = make(routes)
            return await backend.health(), rec

        status, rec = run_virtual(scenario())
        assert status.state == HEALTH_DEGRADED and status.model_loaded is False
        assert "/metrics" not in rec.paths()

    def test_policy_none_disables_load_check(self):
        async def scenario():
            backend, rec = make(healthy_routes(metrics=metrics_text(waiting=500, kv=1.0)), load_policy=None)
            return await backend.health(), rec

        status, rec = run_virtual(scenario())
        assert status.state == HEALTH_OK
        assert "/metrics" not in rec.paths()

    def test_health_does_not_send_request_deadline(self):
        async def scenario():
            backend, rec = make(healthy_routes())
            with request_deadline(5.0):
                await backend.health()
            return rec

        rec = run_virtual(scenario())
        for request in rec.requests:
            assert DEADLINE_HEADER.lower() not in {k.lower() for k in request.headers}

    def test_health_never_raises_on_hang(self):
        async def hang(request):
            await asyncio.sleep(1e6)

        async def scenario():
            backend, _ = make({"/v1/models": hang}, health_timeout_s=1.5)
            return await backend.health(), now()

        status, elapsed = run_virtual(scenario())
        assert status.state == HEALTH_DOWN
        assert elapsed == pytest.approx(1.5)


@pytest.mark.integration
class TestVllmIntegration:
    """Нужен запущенный vLLM: VLLM_BASE_URL=http://localhost:8000 VLLM_MODEL=<имя модели>."""

    def test_real_server(self):
        base_url = os.environ.get("VLLM_BASE_URL")
        model = os.environ.get("VLLM_MODEL")
        if not base_url or not model:
            pytest.skip("задайте VLLM_BASE_URL и VLLM_MODEL, чтобы проверить реальный сервер")

        async def scenario():
            async with VllmBackend(model, base_url=base_url) as backend:
                return await backend.health(), await backend.load()

        status, load = asyncio.run(scenario())
        assert status.state in (HEALTH_OK, HEALTH_DEGRADED)
        assert load.known, f"метрики не разобраны: {load.error!r}; сверьте имена с вашей версией vLLM"
