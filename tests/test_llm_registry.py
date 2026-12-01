import asyncio
from types import SimpleNamespace

import httpx
import pytest

from app.llm.backend import (
    HEALTH_DEGRADED,
    HEALTH_DOWN,
    HEALTH_OK,
    BackendConnectionError,
    HealthStatus,
    InferenceBackend,
    OpenAICompatBackend,
)
from app.llm.registry import (
    DEFAULT_LOCAL_NOTICE,
    SKIP_BACKEND_UNHEALTHY,
    BackendSpec,
    BackendTextProvider,
    ConfigError,
    InferenceRegistry,
    NoHealthyBackendError,
    UnknownBackendError,
    UnknownModelError,
    parse_config,
    vllm_factory,
)
from app.llm.vllm import LoadPolicy, VllmBackend
from app.reliability.circuit_breaker import BreakerConfig, BreakerRegistry, breaker_key
from app.reliability.degradation import (
    ATTEMPT_ANSWERED,
    ATTEMPT_ERROR,
    ATTEMPT_SKIPPED,
    KIND_MODEL,
    LEVEL_LOCAL,
    LEVEL_NAMES,
    LEVEL_PRIMARY,
    LEVEL_TEMPLATE,
    SKIP_CIRCUIT_OPEN,
    DegradationLadder,
    LadderRequest,
    Step,
    StepOutput,
    model_step,
    template_step,
)
from app.reliability.vtime import ManualClock, now, run_virtual

MODEL = "qwen2.5-7b-instruct"

CONFIG = {
    "backends": {
        "vllm-a100": {
            "kind": "vllm",
            "model": MODEL,
            "base_url": "http://gpu-01:8000",
            "profile": "small-local",
            "aliases": ["support-llm"],
            "priority": 10,
            "personal_data_ok": True,
            "classes": ["simple", "medium"],
            "options": {"default_timeout_s": 20.0, "load_policy": {"busy_waiting": 2, "max_waiting": 6}},
        },
        "vllm-spare": {
            "kind": "vllm",
            "model": MODEL,
            "base_url": "http://gpu-02:8000",
            "profile": "small-local",
            "priority": 20,
            "personal_data_ok": True,
            "classes": ["simple", "medium"],
        },
        "embed": {"kind": "openai_compat", "model": "bge-m3", "base_url": "http://gpu-01:8001", "enabled": False},
    }
}

CONFIG_YAML = """\
backends:
  vllm-a100:
    kind: vllm
    model: qwen2.5-7b-instruct
    base_url: http://gpu-01:8000
    profile: small-local
    aliases: [support-llm]
    priority: 10
    personal_data_ok: true
    classes: [simple, medium]
    options:
      default_timeout_s: 20.0
      load_policy: {busy_waiting: 2, max_waiting: 6}
"""


# ---------------------------------------------------------------------------
# Помощники: «серверы» на MockTransport, привязанные к хосту
# ---------------------------------------------------------------------------


class Cluster:
    """Набор фейковых серверов: host -> состояние. Один MockTransport на весь реестр."""

    def __init__(self):
        self.hosts = {
            "gpu-01": {"models": 200, "chat": 200, "metrics": "ok"},
            "gpu-02": {"models": 200, "chat": 200, "metrics": "ok"},
        }
        self.requests = []

    def set(self, host, **state):
        self.hosts[host].update(state)

    def calls(self, host, path):
        return [r for r in self.requests if r.url.host == host and r.url.path == path]

    async def __call__(self, request):
        self.requests.append(request)
        st = self.hosts.get(request.url.host)
        if st is None:
            raise httpx.ConnectError("no route to host")
        path = request.url.path
        if path == "/v1/models":
            if st["models"] != 200:
                return httpx.Response(st["models"], text="down")
            return httpx.Response(200, json={"data": [{"id": MODEL, "max_model_len": 32768}]})
        if path == "/metrics":
            if st["metrics"] == "overloaded":
                lab = f'{{model_name="{MODEL}"}}'
                return httpx.Response(
                    200, text=f"vllm:num_requests_running{lab} 64\nvllm:num_requests_waiting{lab} 50\n"
                              f"vllm:gpu_cache_usage_perc{lab} 0.99\n")
            return httpx.Response(200, text="")
        if path == "/v1/chat/completions":
            if st["chat"] != 200:
                return httpx.Response(st["chat"], json={"error": {"message": "server error"}})
            reply = f"ответ от {request.url.host}"
            return httpx.Response(200, json={
                "model": MODEL,
                "choices": [{"message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3},
            })
        return httpx.Response(404)


def make_registry(config=CONFIG, cluster=None, clock=None, **kwargs):
    cluster = cluster or Cluster()
    registry = InferenceRegistry.from_config(
        config, transport=httpx.MockTransport(cluster), clock=clock or ManualClock(), **kwargs
    )
    return registry, cluster


class StubProvider:
    def __init__(self, text="ответ облака", error=None):
        self.text, self.error, self.calls = text, error, 0

    async def generate(self, prompt, *, max_tokens=None):
        self.calls += 1
        if self.error:
            raise self.error
        return SimpleNamespace(text=self.text)


def cache_miss_step():
    async def run(request, timeout_s):
        return None

    return Step("cache", "cache", 3, run, classes=None, personal_data_ok=True, min_s=0.0)


def base_ladder(primary, breakers=None, **kwargs):
    steps = [
        model_step(primary, name="cloud", level=LEVEL_PRIMARY, breaker_key=breaker_key("cloud", "big"),
                   personal_data_ok=False),
        cache_miss_step(),
        template_step({}, "Сервис временно недоступен, оператор свяжется с вами."),
    ]
    return DegradationLadder(steps, breakers=breakers, **kwargs)


# ---------------------------------------------------------------------------
# Конфигурация
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestParseConfig:
    def test_mapping_form(self):
        specs = {s.name: s for s in parse_config(CONFIG)}
        assert list(specs) == ["vllm-a100", "vllm-spare", "embed"]
        a = specs["vllm-a100"]
        assert (a.kind, a.model, a.base_url, a.priority) == ("vllm", MODEL, "http://gpu-01:8000", 10)
        assert a.profile == "small-local" and a.aliases == ("support-llm",)
        assert a.personal_data_ok is True and a.classes == ("simple", "medium")
        assert a.options["default_timeout_s"] == 20.0
        assert specs["embed"].enabled is False

    def test_defaults(self):
        [spec] = parse_config({"backends": {"x": {"kind": "vllm", "model": "m"}}})
        assert spec.enabled is True and spec.priority == 100
        assert spec.personal_data_ok is False  # по умолчанию ПДн не отдаём
        assert spec.classes is None and spec.aliases == () and spec.profile is None
        assert dict(spec.options) == {}

    def test_list_form(self):
        specs = parse_config({"backends": [{"name": "a", "kind": "vllm", "model": "m"}, {"name": "b", "kind": "vllm", "model": "m"}]})
        assert [s.name for s in specs] == ["a", "b"]

    def test_yaml_text_and_file(self, tmp_path):
        from_text = parse_config(CONFIG_YAML)
        path = tmp_path / "inference.yaml"
        path.write_text(CONFIG_YAML, encoding="utf-8")
        from_file = parse_config(path)
        assert from_text == from_file
        assert from_text[0].options["load_policy"] == {"busy_waiting": 2, "max_waiting": 6}

    def test_single_alias_string(self):
        [spec] = parse_config({"backends": {"x": {"kind": "vllm", "model": "m", "aliases": "support-llm"}}})
        assert spec.aliases == ("support-llm",)

    @pytest.mark.parametrize(
        "config",
        [
            {},
            None,
            [],
            {"backends": 5},
            {"backends": {"x": "vllm"}},
            {"backends": {"x": {"model": "m"}}},
            {"backends": {"x": {"kind": "vllm"}}},
            {"backends": {"x": {"kind": "vllm", "model": "m", "base_ulr": "http://typo"}}},
            {"backends": {"bad:name": {"kind": "vllm", "model": "m"}}},
            {"backends": {"x": {"kind": "vllm", "model": "has space"}}},
            {"backends": {"x": {"kind": "vllm", "model": "m", "priority": "high"}}},
            {"backends": {"x": {"kind": "vllm", "model": "m", "options": [1]}}},
            {"backends": [{"kind": "vllm", "model": "m"}]},
            {"backends": [{"name": "a", "kind": "vllm", "model": "m"}, {"name": "a", "kind": "vllm", "model": "m"}]},
        ],
    )
    def test_invalid_config_is_config_error(self, config):
        with pytest.raises(ConfigError):
            parse_config(config)

    def test_config_error_is_value_error(self):
        assert issubclass(ConfigError, ValueError)

    def test_spec_models_and_keys(self):
        spec = parse_config(CONFIG)[0]
        assert spec.models == (MODEL, "small-local", "support-llm")
        assert spec.serves("small-local") and spec.serves(MODEL) and not spec.serves("gpt")
        assert spec.breaker_key == breaker_key("vllm-a100", MODEL) == f"vllm-a100:{MODEL}"

    def test_options_are_read_only_copy(self):
        raw = {"default_timeout_s": 5.0}
        spec = BackendSpec("a", "vllm", "m", options=raw)
        raw["default_timeout_s"] = 99.0
        assert spec.options["default_timeout_s"] == 5.0
        with pytest.raises(TypeError):
            spec.options["x"] = 1


# ---------------------------------------------------------------------------
# Фабрики и состав
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestFactories:
    def test_builtin_kinds(self):
        registry, _ = make_registry()
        assert {"vllm", "openai_compat"} <= set(registry.kinds)
        assert isinstance(registry.backend("vllm-a100"), VllmBackend)
        embed = registry.backend("embed")
        assert type(embed) is OpenAICompatBackend
        assert embed.name == "embed"

    def test_factory_converts_options(self):
        registry, _ = make_registry()
        backend = registry.backend("vllm-a100")
        assert backend.name == "vllm-a100"
        assert backend.default_timeout_s == 20.0
        assert backend.load_policy == LoadPolicy(busy_waiting=2, max_waiting=6)
        assert backend.model == MODEL

    def test_backend_is_created_once(self):
        registry, _ = make_registry()
        assert registry.backend("vllm-a100") is registry.backend("vllm-a100")

    def test_unknown_kind_is_rejected_at_add(self):
        with pytest.raises(ConfigError):
            InferenceRegistry.from_config({"backends": {"x": {"kind": "ollama", "model": "m"}}})

    def test_factories_for_later_lessons_plug_in(self):
        built = []

        class FakeOllama:
            name = "local-ollama"

            def __init__(self, spec, transport):
                self.spec, self.transport = spec, transport

            async def health(self):
                return HealthStatus(HEALTH_OK, 0.01, "", True)

            async def aclose(self):
                built.append("closed")

        def ollama_factory(spec, *, transport=None):
            return FakeOllama(spec, transport)

        transport = httpx.MockTransport(Cluster())
        registry = InferenceRegistry.from_config(
            {"backends": {"dev": {"kind": "ollama", "model": "llama3.2:3b", "priority": 5}}},
            factories={"ollama": ollama_factory}, transport=transport,
        )
        backend = registry.backend("dev")
        assert isinstance(backend, FakeOllama) and backend.transport is transport
        assert "ollama" in registry.kinds

    def test_register_factory_after_creation(self):
        registry, _ = make_registry()
        registry.register_factory("llamacpp", lambda spec, *, transport=None: OpenAICompatBackend(spec.model, name=spec.name, transport=transport))
        registry.add(BackendSpec("edge", "llamacpp", "gguf-model", base_url="http://edge:8080"))
        assert registry.backend("edge").name == "edge"

    def test_register_factory_duplicate_needs_replace(self):
        registry, _ = make_registry()
        with pytest.raises(ConfigError):
            registry.register_factory("vllm", vllm_factory)
        registry.register_factory("vllm", vllm_factory, replace=True)

    def test_duplicate_backend_name(self):
        registry, _ = make_registry()
        with pytest.raises(ConfigError):
            registry.add(BackendSpec("vllm-a100", "vllm", "m"))

    def test_unknown_backend_name(self):
        registry, _ = make_registry()
        with pytest.raises(UnknownBackendError):
            registry.backend("nope")
        with pytest.raises(UnknownBackendError):
            registry.spec("nope")

    def test_text_provider_adapts_backend_to_ladder_contract(self):
        async def scenario():
            registry, cluster = make_registry()
            provider = BackendTextProvider(registry.backend("vllm-a100"))
            completion = await provider.generate("Привет", max_tokens=64)
            return completion, cluster

        completion, cluster = run_virtual(scenario())
        assert completion.text == "ответ от gpu-01"
        sent = cluster.calls("gpu-01", "/v1/chat/completions")[0]
        assert b'"max_tokens":64' in sent.content.replace(b" ", b"")

    def test_text_provider_without_max_tokens_omits_it(self):
        async def scenario():
            registry, cluster = make_registry()
            await BackendTextProvider(registry.backend("vllm-a100")).generate("Привет")
            return cluster

        cluster = run_virtual(scenario())
        assert b"max_tokens" not in cluster.calls("gpu-01", "/v1/chat/completions")[0].content


# ---------------------------------------------------------------------------
# Выбор бэкенда по модели
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestSelection:
    def test_candidates_by_priority_and_names(self):
        registry, _ = make_registry()
        assert [s.name for s in registry.candidates("small-local")] == ["vllm-a100", "vllm-spare"]
        assert [s.name for s in registry.candidates(MODEL)] == ["vllm-a100", "vllm-spare"]
        assert [s.name for s in registry.candidates("support-llm")] == ["vllm-a100"]

    def test_priority_beats_declaration_order(self):
        config = {"backends": {
            "late": {"kind": "vllm", "model": "m", "priority": 50},
            "early": {"kind": "vllm", "model": "m", "priority": 1},
        }}
        registry, _ = make_registry(config)
        assert [s.name for s in registry.candidates("m")] == ["early", "late"]

    def test_disabled_backend_is_not_a_candidate(self):
        registry, _ = make_registry()
        assert registry.candidates("bge-m3") == []
        with pytest.raises(NoHealthyBackendError):
            registry.select_spec("bge-m3")

    def test_unknown_model(self):
        registry, _ = make_registry()
        with pytest.raises(UnknownModelError):
            registry.select("gpt-5-ultra")

    def test_select_returns_backend_object(self):
        registry, _ = make_registry()
        backend = registry.select("small-local")
        assert backend is registry.backend("vllm-a100")
        assert isinstance(backend, InferenceBackend)

    def test_no_health_data_means_usable(self):
        registry, _ = make_registry()
        assert registry.is_usable("vllm-a100") is True
        assert registry.health_of("vllm-a100") is None

    def test_unhealthy_primary_is_skipped_in_favour_of_spare(self):
        async def scenario():
            registry, cluster = make_registry()
            cluster.set("gpu-01", models=503)
            statuses = await registry.check_health()
            return registry, statuses

        registry, statuses = run_virtual(scenario())
        assert statuses["vllm-a100"].state == HEALTH_DOWN
        assert statuses["vllm-spare"].state == HEALTH_OK
        assert "embed" not in statuses  # отключённый бэкенд не проверяем
        assert registry.select_spec("small-local").name == "vllm-spare"

    def test_overloaded_primary_is_degraded_and_skipped(self):
        async def scenario():
            registry, cluster = make_registry()
            cluster.set("gpu-01", metrics="overloaded")
            await registry.check_health()
            return registry

        registry = run_virtual(scenario())
        assert registry.health_of("vllm-a100").status.state == HEALTH_DEGRADED
        assert registry.select_spec("small-local").name == "vllm-spare"

    def test_all_unhealthy_raises_with_tried_names(self):
        async def scenario():
            registry, cluster = make_registry()
            cluster.set("gpu-01", models=503)
            cluster.set("gpu-02", models=500)
            await registry.check_health()
            return registry

        registry = run_virtual(scenario())
        with pytest.raises(NoHealthyBackendError) as info:
            registry.select("small-local")
        assert info.value.tried == ("vllm-a100", "vllm-spare")
        assert info.value.model == "small-local"

    def test_stale_health_is_ignored(self):
        clock = ManualClock()

        async def scenario():
            registry, cluster = make_registry(clock=clock, health_ttl_s=30.0)
            cluster.set("gpu-01", models=503)
            await registry.check_health()
            return registry

        registry = run_virtual(scenario())
        assert registry.select_spec("small-local").name == "vllm-spare"
        clock.advance(31.0)
        assert registry.select_spec("small-local").name == "vllm-a100"  # данные устарели — снова допускаем

    def test_recovery_after_new_check(self):
        async def scenario():
            registry, cluster = make_registry()
            cluster.set("gpu-01", models=503)
            await registry.check_health()
            first = registry.select_spec("small-local").name
            cluster.set("gpu-01", models=200)
            await registry.check_health(["vllm-a100"])
            return first, registry.select_spec("small-local").name

        assert run_virtual(scenario()) == ("vllm-spare", "vllm-a100")

    def test_check_health_selected_names_only(self):
        async def scenario():
            registry, cluster = make_registry()
            statuses = await registry.check_health(["vllm-spare"])
            return statuses, cluster

        statuses, cluster = run_virtual(scenario())
        assert list(statuses) == ["vllm-spare"]
        assert cluster.calls("gpu-01", "/v1/models") == []

    def test_check_health_unknown_name(self):
        async def scenario():
            registry, _ = make_registry()
            await registry.check_health(["nope"])

        with pytest.raises(UnknownBackendError):
            run_virtual(scenario())

    def test_checks_run_concurrently(self):
        async def slow(request):
            if request.url.path == "/v1/models":
                await asyncio.sleep(1.0)
                return httpx.Response(200, json={"data": [{"id": MODEL}]})
            return httpx.Response(200, text="")

        async def scenario():
            registry = InferenceRegistry.from_config(CONFIG, transport=httpx.MockTransport(slow), clock=now)
            started = now()
            await registry.check_health()
            return now() - started

        assert run_virtual(scenario()) == pytest.approx(1.0)  # а не 2.0

    def test_health_method_that_raises_counts_as_down(self):
        class Broken:
            name = "broken"

            async def health(self):
                raise RuntimeError("bug in adapter")

            async def aclose(self):
                pass

        async def scenario():
            registry = InferenceRegistry.from_config(
                {"backends": {"b": {"kind": "weird", "model": "m"}}},
                factories={"weird": lambda spec, *, transport=None: Broken()},
            )
            statuses = await registry.check_health()
            return registry, statuses

        registry, statuses = run_virtual(scenario())
        assert statuses["b"].state == HEALTH_DOWN and "bug in adapter" in statuses["b"].detail
        assert registry.is_usable("b") is False

    def test_snapshot_for_dashboard(self):
        async def scenario():
            registry, cluster = make_registry()
            cluster.set("gpu-02", models=503)
            await registry.check_health()
            return registry.snapshot()

        snap = run_virtual(scenario())
        assert snap["vllm-a100"]["state"] == HEALTH_OK and snap["vllm-a100"]["ready"] is True
        assert snap["vllm-spare"]["state"] == HEALTH_DOWN and snap["vllm-spare"]["ready"] is False
        assert snap["embed"]["state"] is None and snap["embed"]["enabled"] is False
        assert snap["vllm-a100"]["breaker_key"] == f"vllm-a100:{MODEL}"

    def test_aclose_closes_created_backends(self):
        closed = []

        class Tracked:
            name = "t"

            async def aclose(self):
                closed.append(1)

        async def scenario():
            async with InferenceRegistry.from_config(
                {"backends": {"t": {"kind": "tracked", "model": "m"}}},
                factories={"tracked": lambda spec, *, transport=None: Tracked()},
            ) as registry:
                registry.backend("t")
            return closed

        assert run_virtual(scenario()) == [1]


# ---------------------------------------------------------------------------
# Лестница деградации и circuit breaker
# ---------------------------------------------------------------------------


def breaker_registry():
    return BreakerRegistry(BreakerConfig(min_calls=2, failure_rate_threshold=0.5, open_for_s=30.0), clock=now)


@pytest.mark.unit
class TestLadderIntegration:
    def test_local_step_properties(self):
        registry, _ = make_registry()
        step = registry.local_step("small-local")
        assert step.name == "local:vllm-a100"
        assert step.kind == KIND_MODEL and step.level == LEVEL_LOCAL
        assert step.breaker_key == f"vllm-a100:{MODEL}"
        assert step.classes == frozenset({"simple", "medium"})
        assert step.personal_data_ok is True
        assert step.notice == DEFAULT_LOCAL_NOTICE

    def test_step_follows_spec_not_defaults(self):
        config = {"backends": {"edge": {"kind": "vllm", "model": "m", "notice": "Работает резервная модель"}}}
        registry, _ = make_registry(config)
        step = registry.local_step("m", name="edge-fallback", level=2, min_s=1.5, cap_s=8.0)
        assert step.name == "edge-fallback" and step.notice == "Работает резервная модель"
        assert step.personal_data_ok is False and step.classes is None
        assert step.min_s == 1.5 and step.cap_s == 8.0

    def test_step_uses_the_highest_priority_backend(self):
        registry, _ = make_registry()
        assert registry.local_step("small-local").breaker_key.startswith("vllm-a100:")

    def test_local_step_unknown_model(self):
        registry, _ = make_registry()
        with pytest.raises(UnknownModelError):
            registry.local_step("nope")

    def test_inserted_before_cache(self):
        registry, _ = make_registry()
        ladder = registry.ladder_with_local(base_ladder(StubProvider()), "small-local")
        assert [s.name for s in ladder.steps] == ["cloud", "local:vllm-a100", "cache", "template"]
        assert [s.level for s in ladder.steps] == [LEVEL_PRIMARY, LEVEL_LOCAL, 3, LEVEL_TEMPLATE]

    def test_original_ladder_is_unchanged(self):
        registry, _ = make_registry()
        original = base_ladder(StubProvider())
        registry.ladder_with_local(original, "small-local")
        assert [s.name for s in original.steps] == ["cloud", "cache", "template"]

    def test_missing_anchor_step_is_an_error(self):
        registry, _ = make_registry()
        with pytest.raises(ValueError):
            registry.ladder_with_local(base_ladder(StubProvider()), "small-local", before="vector-cache")

    def test_cloud_down_local_model_answers(self):
        async def scenario():
            registry, cluster = make_registry()
            cloud = StubProvider(error=BackendConnectionError("cloud is down"))
            ladder = registry.ladder_with_local(base_ladder(cloud), "small-local")
            return await ladder.answer(LadderRequest("Где мой заказ 4411?")), cluster

        answer, cluster = run_virtual(scenario())
        assert answer.text == "ответ от gpu-01"
        assert answer.step == "local:vllm-a100" and answer.level == LEVEL_LOCAL
        assert answer.level_name == LEVEL_NAMES[LEVEL_LOCAL] and answer.degraded is True
        assert answer.notice == DEFAULT_LOCAL_NOTICE
        assert [a.outcome for a in answer.attempts] == [ATTEMPT_ERROR, ATTEMPT_ANSWERED]

    def test_personal_data_goes_only_to_the_local_model(self):
        async def scenario():
            registry, _ = make_registry()
            cloud = StubProvider()
            ladder = registry.ladder_with_local(base_ladder(cloud), "small-local")
            answer = await ladder.answer(LadderRequest("Паспорт 4510 123456, статус возврата?", personal_data=True))
            return answer, cloud

        answer, cloud = run_virtual(scenario())
        assert answer.step == "local:vllm-a100"
        assert cloud.calls == 0

    def test_complex_requests_do_not_reach_the_weak_local_model(self):
        async def scenario():
            registry, cluster = make_registry()
            ladder = registry.ladder_with_local(base_ladder(StubProvider(error=BackendConnectionError("down"))), "small-local")
            answer = await ladder.answer(LadderRequest("Сравни условия трёх договоров", request_class="complex"))
            return answer, cluster

        answer, cluster = run_virtual(scenario())
        assert answer.level == LEVEL_TEMPLATE
        assert cluster.calls("gpu-01", "/v1/chat/completions") == []

    def test_breaker_opens_on_local_failures_and_ladder_stops_calling_server(self):
        async def scenario():
            registry, cluster = make_registry()
            cluster.set("gpu-01", chat=500)
            breakers = breaker_registry()
            cloud = StubProvider(error=BackendConnectionError("down"))
            ladder = registry.ladder_with_local(base_ladder(cloud, breakers=breakers), "small-local")
            for _ in range(2):
                await ladder.answer(LadderRequest("вопрос"))
            calls_before = len(cluster.calls("gpu-01", "/v1/chat/completions"))
            third = await ladder.answer(LadderRequest("вопрос"))
            calls_after = len(cluster.calls("gpu-01", "/v1/chat/completions"))
            return breakers.open_keys(), third, calls_before, calls_after

        open_keys, third, before, after = run_virtual(scenario())
        assert f"vllm-a100:{MODEL}" in open_keys
        local_attempt = [a for a in third.attempts if a.step == "local:vllm-a100"][0]
        assert (local_attempt.outcome, local_attempt.code) == (ATTEMPT_SKIPPED, SKIP_CIRCUIT_OPEN)
        assert before == after == 2
        assert third.level == LEVEL_TEMPLATE

    def test_breaker_key_is_per_server_not_per_model(self):
        async def scenario():
            registry, cluster = make_registry()
            cluster.set("gpu-01", chat=500)
            breakers = breaker_registry()
            ladder = registry.ladder_with_local(base_ladder(StubProvider(error=BackendConnectionError("x")), breakers=breakers), "small-local")
            for _ in range(2):
                await ladder.answer(LadderRequest("вопрос"))
            return breakers.open_keys(), sorted(breakers.snapshot())

        open_keys, known_keys = run_virtual(scenario())
        assert f"vllm-a100:{MODEL}" in open_keys
        assert f"vllm-spare:{MODEL}" not in known_keys

    def test_unhealthy_backend_is_skipped_by_health_filter(self):
        async def scenario():
            registry, cluster = make_registry()
            ladder = registry.ladder_with_local(base_ladder(StubProvider(error=BackendConnectionError("down"))), "small-local")
            cluster.set("gpu-01", models=503)
            await registry.check_health()
            answer = await ladder.answer(LadderRequest("вопрос"))
            return answer, cluster

        answer, cluster = run_virtual(scenario())
        local_attempt = [a for a in answer.attempts if a.step == "local:vllm-a100"][0]
        assert (local_attempt.outcome, local_attempt.code) == (ATTEMPT_SKIPPED, SKIP_BACKEND_UNHEALTHY)
        assert cluster.calls("gpu-01", "/v1/chat/completions") == []
        assert answer.level == LEVEL_TEMPLATE

    def test_overloaded_backend_is_skipped_too(self):
        async def scenario():
            registry, cluster = make_registry()
            ladder = registry.ladder_with_local(base_ladder(StubProvider(error=BackendConnectionError("down"))), "small-local")
            cluster.set("gpu-01", metrics="overloaded")
            await registry.check_health()
            return await ladder.answer(LadderRequest("вопрос")), cluster

        answer, cluster = run_virtual(scenario())
        assert [a.code for a in answer.attempts if a.step == "local:vllm-a100"] == [SKIP_BACKEND_UNHEALTHY]
        assert cluster.calls("gpu-01", "/v1/chat/completions") == []

    def test_stale_or_missing_health_does_not_block(self):
        clock = ManualClock()

        async def scenario():
            registry, cluster = make_registry(clock=clock, health_ttl_s=30.0)
            ladder = registry.ladder_with_local(base_ladder(StubProvider(error=BackendConnectionError("down"))), "small-local")
            first = await ladder.answer(LadderRequest("вопрос"))  # проверок ещё не было
            cluster.set("gpu-01", models=503)
            await registry.check_health()
            clock.advance(60.0)
            second = await ladder.answer(LadderRequest("вопрос"))  # снимок устарел
            return first, second

        first, second = run_virtual(scenario())
        assert first.step == second.step == "local:vllm-a100"

    def test_health_filter_ignores_foreign_steps(self):
        async def scenario():
            registry, cluster = make_registry()
            cluster.set("gpu-01", models=503)
            await registry.check_health()
            flt = registry.health_filter()
            registry.local_step("small-local")
            foreign = Step("cloud", KIND_MODEL, 0, lambda r, t: None)
            return flt(foreign, LadderRequest("x")), flt(registry.local_step("small-local"), LadderRequest("x"))

        assert run_virtual(scenario()) == (None, SKIP_BACKEND_UNHEALTHY)

    def test_filter_can_be_disabled(self):
        async def scenario():
            registry, cluster = make_registry()
            ladder = registry.ladder_with_local(
                base_ladder(StubProvider(error=BackendConnectionError("down"))), "small-local", health_filter=False
            )
            cluster.set("gpu-01", models=503)
            await registry.check_health()
            return await ladder.answer(LadderRequest("вопрос"))

        answer = run_virtual(scenario())
        assert answer.step == "local:vllm-a100"  # без фильтра ступень пробуется (модели в списке нет, но чат отвечает)


@pytest.mark.integration
class TestRegistryIntegration:
    """Нужен запущенный vLLM: VLLM_BASE_URL и VLLM_MODEL (см. test_llm_vllm.py)."""

    def test_real_server(self):
        import os

        base_url, model = os.environ.get("VLLM_BASE_URL"), os.environ.get("VLLM_MODEL")
        if not base_url or not model:
            pytest.skip("задайте VLLM_BASE_URL и VLLM_MODEL, чтобы проверить реальный сервер")

        async def scenario():
            registry = InferenceRegistry.from_config(
                {"backends": {"local": {"kind": "vllm", "model": model, "base_url": base_url}}}
            )
            async with registry:
                return await registry.check_health()

        assert asyncio.run(scenario())["local"].state in (HEALTH_OK, HEALTH_DEGRADED)
