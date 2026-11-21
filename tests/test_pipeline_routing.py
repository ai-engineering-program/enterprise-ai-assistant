"""Сквозная проверка слоя маршрутизации (c05 lesson 7.4).

Тесты не ходят в сеть: уровни каскада, детекторы и клиент модели — заглушки. Всё остальное — ваши реализации
уроков 1.4-7.3, поэтому файл проходит только после решённых заданий предыдущих уроков.
"""
from __future__ import annotations

import dataclasses
import re
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.routing import pipeline as pipeline_module
from app.routing.budget import BLOCKED_MODEL
from app.routing.capabilities import NO_MODEL, load_matrix
from app.routing.cascade import LEVEL_CLASSIFIER, CascadeLevel, LevelOutcome
from app.routing.cascade_guard import STATE_CLOSED, FallbackCapacity, RouteBreaker
from app.routing.experiments import load_experiments
from app.routing.fallback import ProviderError, load_fallbacks
from app.routing.modes import Mode
from app.routing.objectives import load_policies, load_profiles
from app.routing.pipeline import (
    STATUS_OK,
    STATUS_QUEUED,
    STATUS_REFUSED,
    STATUS_TEMPLATE,
    BudgetGuardRouter,
    PipelineStack,
    RoutingConfig,
    RuntimeState,
    build_pipeline,
    build_stack,
    make_needs_of,
    make_runtime,
    serve,
)
from app.routing.router import SAFE_MODEL, RouteDecision, RouteRequest, Router

ROUTING_DIR = Path(pipeline_module.__file__).parent
MODELS = ("small-local", "mid-domestic", "strong-default")

CLASS_MODELS = {"simple": "small-local", "medium": "mid-domestic", "complex": "strong-default"}


# ----------------------------------------------------------------------------------------------------------------------
# Заглушки
# ----------------------------------------------------------------------------------------------------------------------

def intent_of(text: str) -> str | None:
    low = text.lower()
    if "спасибо" in low:
        return "smalltalk"
    if "проанализ" in low:
        return "analysis"
    return "procedure"


def class_of(text: str) -> str:
    low = text.lower()
    if "проанализ" in low:
        return "complex"
    if "регламент" in low or "порядок" in low:
        return "medium"
    return "simple"


def personal_data_of(text: str) -> bool:
    low = text.lower()
    return any(marker in low for marker in ("инн", "снилс", "паспорт"))


def classifier_stub() -> CascadeLevel:
    """Уровень вместо настоящего классификатора: класс по ключевым словам, уверенность 1.0."""

    def decide(request: RouteRequest) -> LevelOutcome:
        cls = class_of(request.text)
        decision = RouteDecision(
            model=CLASS_MODELS[cls],
            request_class=cls,
            reason=f"class:{cls}",
            fallback_model=CLASS_MODELS["complex"] if cls != "complex" else None,
        )
        return LevelOutcome(decision, confidence=1.0, intent=intent_of(request.text))

    return CascadeLevel(LEVEL_CLASSIFIER, decide, threshold=0.75, cost_rub=0.004, latency_s=0.025)


class FakeProvider:
    """Клиент моделей: счётчик вызовов и список «упавших» моделей."""

    def __init__(self, down: tuple[str, ...] = ()) -> None:
        self.down = set(down)
        self.calls: Counter[str] = Counter()

    def __call__(self, model: str, timeout_s: float | None = None) -> str:
        self.calls[model] += 1
        if model in self.down:
            raise ProviderError("шлюз вернул ошибку", status=503)
        return f"ответ {model}"


def make_config(**overrides) -> RoutingConfig:
    values = dict(
        levels=[classifier_stub()],
        intent_of=intent_of,
        personal_data_of=personal_data_of,
        matrix=load_matrix(),
        book=load_policies(),
        profiles=load_profiles(),
        fallbacks=load_fallbacks(),
        user_tiers={"u-exec-1": "executive"},
    )
    values.update(overrides)
    return RoutingConfig(**values)


def make_capacities() -> dict[str, FallbackCapacity]:
    return {
        "small-local": FallbackCapacity(10, reserved=3, redirect_quota=4),
        "mid-domestic": FallbackCapacity(6, reserved=1, redirect_quota=3),
        "strong-default": FallbackCapacity(8, redirect_quota=3),
    }


def make_state(**breaker_kwargs) -> RuntimeState:
    breakers = {name: RouteBreaker(name, **breaker_kwargs) for name in MODELS}
    return make_runtime(MODELS, capacities=make_capacities(), breakers=breakers)


def segments(reason: str) -> list[str]:
    return [part.strip() for part in reason.split(";") if part.strip()]


def assert_in_order(reason: str, prefixes: list[str]) -> None:
    """Сегменты с данными началами встречаются в reason в указанном порядке."""
    parts = segments(reason)
    position = -1
    for prefix in prefixes:
        found = next((i for i, part in enumerate(parts) if i > position and part.startswith(prefix)), None)
        assert found is not None, f"нет сегмента {prefix!r} после позиции {position} в {reason!r}"
        position = found


# Запросы по одному на уровень обслуживания (подразделения привязаны к уровням в policies.yaml).
REQUESTS = {
    "frontline": RouteRequest("Как сдать кассу в конце смены", request_id="r-front", department="stores", user_id="u-1"),
    "standard": RouteRequest("Какой порядок согласования командировки по регламенту", request_id="r-std", department="hr", user_id="u-2"),
    "executive": RouteRequest("Какой порядок согласования командировки по регламенту", request_id="r-exec", department="hr", user_id="u-exec-1"),
    "legal": RouteRequest("Проанализируй риски по договору поставки", request_id="r-legal", department="legal", user_id="u-3"),
    "batch": RouteRequest("Порядок расчёта показателя по регламенту отчёта", request_id="r-batch", department="bi-reports", user_id="svc-bi"),
}


# ----------------------------------------------------------------------------------------------------------------------
# Новые части слоя: проверяются без остального конвейера
# ----------------------------------------------------------------------------------------------------------------------

@pytest.mark.unit
class TestRuntimeState:
    def test_open_models_are_all_but_closed(self):
        state = RuntimeState(
            budgets={},
            capacities={},
            breakers={
                "a": SimpleNamespace(state="open"),
                "b": SimpleNamespace(state=STATE_CLOSED),
                "c": SimpleNamespace(state="half_open"),
            },
        )
        assert state.open_models() == frozenset({"a", "c"})

    def test_make_runtime_has_budget_and_breaker_for_every_model(self):
        state = make_runtime(MODELS, capacities=make_capacities())
        assert set(state.budgets) == set(MODELS)
        assert set(state.breakers) == set(MODELS)
        assert all(model in state.capacities for model in MODELS)

    def test_breakers_are_independent_per_model(self):
        state = make_runtime(MODELS, capacities=make_capacities())
        assert len({id(b) for b in state.breakers.values()}) == len(MODELS)


@pytest.mark.unit
class TestMakeNeedsOf:
    def request(self, **kwargs) -> RouteRequest:
        return RouteRequest(kwargs.pop("text", "Какой порядок по регламенту"), **kwargs)

    def decision(self, **kwargs) -> RouteDecision:
        return RouteDecision(model="mid-domestic", request_class=kwargs.pop("request_class", "medium"), **kwargs)

    def test_personal_data_from_detector(self):
        needs_of = make_needs_of(intent_of, lambda text: True)
        assert needs_of(self.request(), self.decision()).personal_data is True

    def test_personal_data_from_reason_of_rules(self):
        needs_of = make_needs_of(intent_of, lambda text: False)
        assert needs_of(self.request(), self.decision(reason="personal_data:inn")).personal_data is True

    def test_no_personal_data_when_nothing_found(self):
        needs_of = make_needs_of(intent_of, lambda text: False)
        needs = needs_of(self.request(), self.decision(reason="class:medium"))
        assert needs.personal_data is False
        assert needs.image is False
        assert needs.tokens > 0

    def test_detector_failure_means_personal_data_present(self):
        def broken(text: str) -> bool:
            raise RuntimeError("детектор недоступен")

        needs_of = make_needs_of(intent_of, broken)
        assert needs_of(self.request(), self.decision()).personal_data is True

    def test_intent_failure_does_not_break_request(self):
        def broken(text: str) -> str | None:
            raise RuntimeError("классификатор недоступен")

        needs_of = make_needs_of(broken, lambda text: False)
        assert needs_of(self.request(), self.decision()).personal_data is False

    def test_attachments_mean_image(self):
        needs_of = make_needs_of(intent_of, lambda text: False)
        assert needs_of(self.request(attachments=1), self.decision()).image is True

    def test_request_and_decision_are_not_changed(self):
        needs_of = make_needs_of(intent_of, lambda text: True)
        request, decision = self.request(), self.decision()
        needs_of(request, decision)
        assert request == self.request()
        assert decision == self.decision()


class _FakeBudget(Router):
    """Бюджетный слой-заглушка: понижает модель, если задано, и дописывает причину слева, как BudgetRouter."""

    def __init__(self, inner: Router, new_model: str | None, tag: str = "budget_downgrade:tenant:hr") -> None:
        self.inner = inner
        self.new_model = new_model
        self.tag = tag

    def route(self, request: RouteRequest) -> RouteDecision:
        decision = self.inner.route(request)
        if self.new_model is None:
            return decision
        return dataclasses.replace(decision, model=self.new_model, reason=f"{self.tag}; {decision.reason}")


class _FixedRouter(Router):
    def __init__(self, decision: RouteDecision) -> None:
        self.decision = decision
        self.default_model = decision.model

    def route(self, request: RouteRequest) -> RouteDecision:
        return self.decision


class _FakePolicy:
    """Как PolicyRouter.substitute: принимает замену или возвращает прежнее решение с substitution_rejected."""

    def __init__(self, violations: tuple[str, ...] = ()) -> None:
        self.violations = violations
        self.calls: list[tuple[str, str]] = []

    def substitute(self, request, decision, new_model, source):
        self.calls.append((new_model, source))
        if self.violations:
            codes = ",".join(self.violations)
            return dataclasses.replace(decision, reason=f"{decision.reason};substitution_rejected:{source}:{new_model}:{codes}")
        return dataclasses.replace(decision, model=new_model, fallback_model=None, reason=f"{decision.reason};substituted:{source}:{new_model}")


def _guard(new_model, policy, before=None):
    before = before or RouteDecision(
        model="strong-default", request_class="complex", fallback_model="mid-domestic", reason="level:classifier;class:complex"
    )
    inner = _FixedRouter(before)
    router = BudgetGuardRouter(
        inner, ledger=object(), policy=policy, budget_factory=lambda inner_, ledger, downgrade: _FakeBudget(inner_, new_model)
    )
    return router, before


@pytest.mark.unit
class TestBudgetGuardRouter:
    request = RouteRequest("Проанализируй риски", department="hr", user_id="u-1")

    def test_unchanged_decision_is_returned_as_is(self):
        router, before = _guard(None, _FakePolicy())
        assert router.route(self.request) is before

    def test_accepted_downgrade_goes_through_substitute(self):
        policy = _FakePolicy()
        router, _ = _guard("mid-domestic", policy)
        result = router.route(self.request)
        assert policy.calls == [("mid-domestic", "budget")]
        assert result.model == "mid-domestic"
        assert result.reason.startswith("budget_downgrade:tenant:hr")
        assert result.reason.endswith("substituted:budget:mid-domestic")
        assert result.request_class == "complex"

    def test_rejected_downgrade_keeps_previous_model(self):
        policy = _FakePolicy(violations=("personal_data",))
        router, before = _guard("mid-domestic", policy)
        result = router.route(self.request)
        assert result.model == before.model == "strong-default"
        assert "substitution_rejected:budget:mid-domestic:personal_data" in result.reason
        assert result.reason.startswith("budget_downgrade:tenant:hr")

    def test_block_is_passed_through_without_substitute(self):
        policy = _FakePolicy()
        router, _ = _guard(BLOCKED_MODEL, policy)
        result = router.route(self.request)
        assert result.model == BLOCKED_MODEL
        assert policy.calls == []

    def test_substitute_failure_keeps_previous_decision(self):
        class Broken:
            def substitute(self, *args, **kwargs):
                raise RuntimeError("сбой проверки")

        router, before = _guard("mid-domestic", Broken())
        result = router.route(self.request)
        assert result.model == before.model

    def test_inputs_are_not_mutated(self):
        router, before = _guard("mid-domestic", _FakePolicy())
        snapshot = dataclasses.replace(before)
        router.route(self.request)
        assert before == snapshot

    def test_concurrent_requests_do_not_mix_decisions(self):
        class PerRequest(Router):
            default_model = "strong-default"

            def route(self, request: RouteRequest) -> RouteDecision:
                return RouteDecision(model="strong-default", request_class="complex", reason=f"id:{request.request_id}")

        policy = _FakePolicy(violations=("quality",))
        router = BudgetGuardRouter(
            PerRequest(),
            ledger=object(),
            policy=policy,
            budget_factory=lambda inner_, ledger, downgrade: _FakeBudget(inner_, "mid-domestic"),
        )
        barrier = threading.Barrier(8)

        def run(i: int) -> RouteDecision:
            barrier.wait()
            return router.route(RouteRequest("x", request_id=f"r{i}"))

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(run, range(8)))
        for i, result in enumerate(results):
            assert f"id:r{i}" in result.reason
            assert result.model == "strong-default"


# ----------------------------------------------------------------------------------------------------------------------
# Сквозной проход по уровням обслуживания
# ----------------------------------------------------------------------------------------------------------------------

@pytest.mark.unit
class TestPipelineRouting:
    """Один запрос на уровень проходит все слои; проверяем модель и сегменты reason в порядке слоёв."""

    @pytest.fixture(scope="class")
    def router(self):
        return build_pipeline(make_config())

    def test_frontline_simple_goes_to_small_local(self, router):
        decision = router.route(REQUESTS["frontline"])
        assert decision.model == "small-local"
        assert decision.request_class == "simple"
        assert_in_order(decision.reason, ["level:classifier", "class:simple", "tool:", "capability:qa:small-local", "policy:frontline:small-local"])

    def test_standard_medium_goes_to_mid_domestic(self, router):
        decision = router.route(REQUESTS["standard"])
        assert decision.model == "mid-domestic"
        assert_in_order(decision.reason, ["level:classifier", "tool:", "capability:qa:", "policy:standard:mid-domestic"])

    def test_executive_medium_goes_to_strong(self, router):
        decision = router.route(REQUESTS["executive"])
        assert decision.model == "strong-default"
        assert_in_order(decision.reason, ["level:classifier", "tool:", "capability:", "policy:executive:strong-default"])

    def test_legal_complex_goes_to_strong_only(self, router):
        decision = router.route(REQUESTS["legal"])
        assert decision.model == "strong-default"
        assert decision.request_class == "complex"
        assert "policy:legal:strong-default" in decision.reason

    def test_batch_medium_goes_to_mid_domestic(self, router):
        decision = router.route(REQUESTS["batch"])
        assert decision.model == "mid-domestic"
        assert "policy:batch:mid-domestic" in decision.reason

    def test_same_text_different_tier_different_policy_segment(self, router):
        standard = router.route(REQUESTS["standard"])
        executive = router.route(REQUESTS["executive"])
        assert "policy:standard:" in standard.reason
        assert "policy:executive:" in executive.reason
        assert standard.model != executive.model

    def test_fallback_model_is_set_for_main_models(self, router):
        decision = router.route(REQUESTS["standard"])
        assert decision.fallback_model in (None, "strong-default", "small-local")

    def test_request_is_not_mutated(self, router):
        request = REQUESTS["standard"]
        before = dataclasses.replace(request)
        router.route(request)
        assert request == before

    def test_stack_exposes_layers(self):
        stack = build_stack(make_config())
        assert isinstance(stack, PipelineStack)
        assert stack.router is not None
        assert stack.policy is not None
        assert stack.tier_of(REQUESTS["executive"]) == "executive"
        assert stack.tier_of(REQUESTS["frontline"]) == "frontline"
        assert stack.canary is None and stack.budget is None

    def test_empty_cascade_is_a_configuration_error(self):
        with pytest.raises(ValueError):
            build_pipeline(make_config(levels=[]))


@pytest.mark.unit
class TestPersonalDataNeverGoesAbroad:
    """Инвариант 152-ФЗ: ни при каком уровне и классе запрос с ПДн не уходит на strong-default."""

    TEXTS = [
        "Как сдать кассу, паспорт 4510 123456",
        "Какой порядок по регламенту для клиента, ИНН 7707083893",
        "Проанализируй риски клиента, СНИЛС 123-456-789 01",
    ]
    PLACES = [("stores", "u-1"), ("hr", "u-2"), ("legal", "u-3"), ("bi-reports", "svc-bi"), ("hr", "u-exec-1")]

    @pytest.mark.parametrize("text", TEXTS)
    @pytest.mark.parametrize("department,user_id", PLACES)
    def test_decision_has_no_foreign_model(self, text, department, user_id):
        router = build_pipeline(make_config())
        decision = router.route(RouteRequest(text, request_id="pd", department=department, user_id=user_id))
        assert decision.model != "strong-default"
        assert decision.fallback_model != "strong-default"

    @pytest.mark.parametrize("text", TEXTS)
    @pytest.mark.parametrize("department,user_id", PLACES)
    def test_foreign_provider_is_never_called(self, text, department, user_id):
        config = make_config()
        stack = build_stack(config)
        provider = FakeProvider(down=("small-local", "mid-domestic"))   # даже когда свои модели лежат
        request = RouteRequest(text, request_id="pd", department=department, user_id=user_id)
        result = serve(stack, config, make_state(), request, provider)
        assert provider.calls["strong-default"] == 0
        assert result.status in (STATUS_OK, STATUS_QUEUED, STATUS_REFUSED)


@pytest.mark.unit
class TestExperimentsInPipeline:
    def test_regular_tier_gets_experiment_segment(self):
        router = build_pipeline(make_config(experiments=load_experiments()))
        request = dataclasses.replace(REQUESTS["standard"], dialog_id="d-42")
        decision = router.route(request)
        assert "experiment:regulation_cell_small:" in decision.reason
        assert decision.model in ("mid-domestic", "small-local")

    def test_executive_is_never_in_experiment(self):
        router = build_pipeline(make_config(experiments=load_experiments()))
        request = dataclasses.replace(REQUESTS["executive"], dialog_id="d-42")
        decision = router.route(request)
        assert "experiment:" not in decision.reason
        assert decision.model == "strong-default"

    def test_same_dialog_same_assignment(self):
        router = build_pipeline(make_config(experiments=load_experiments()))
        request = dataclasses.replace(REQUESTS["standard"], dialog_id="d-77")
        first = router.route(request)
        second = router.route(request)
        assert first.reason == second.reason
        assert first.model == second.model


# ----------------------------------------------------------------------------------------------------------------------
# Вызов модели: пути, режимы, сбои
# ----------------------------------------------------------------------------------------------------------------------

@pytest.mark.unit
class TestServe:
    def setup_method(self):
        self.config = make_config()
        self.stack = build_stack(self.config)
        self.state = make_state()

    def serve(self, request, provider, **kwargs):
        return serve(self.stack, self.config, self.state, request, provider, **kwargs)

    def test_normal_answer_has_headers_and_no_failure_segments(self):
        provider = FakeProvider()
        result = self.serve(REQUESTS["standard"], provider)
        assert result.status == STATUS_OK
        assert result.model == "mid-domestic"
        assert result.text == "ответ mid-domestic"
        assert result.headers["X-Model"] == "mid-domestic"
        assert result.headers["X-Mode"] == "normal"
        assert result.headers["X-Request-Class"] == "medium"
        assert result.headers["X-Path"] == "slow"
        assert "X-Fallback-From" not in result.headers
        assert "failed:" not in result.reason

    def test_template_does_not_call_model(self):
        provider = FakeProvider()
        request = RouteRequest("Спасибо!", request_id="r-thanks", department="stores", user_id="u-1")
        result = self.serve(request, provider)
        assert result.status == STATUS_TEMPLATE
        assert result.text
        assert sum(provider.calls.values()) == 0
        assert result.headers["X-Path"] == "fast"

    def test_no_capable_model_is_honest_refusal(self):
        provider = FakeProvider()
        request = RouteRequest("Проанализируй риски клиента, ИНН 7707083893", request_id="r-pd", department="legal", user_id="u-3")
        result = self.serve(request, provider)
        assert result.status == STATUS_REFUSED
        assert sum(provider.calls.values()) == 0
        assert result.model is None

    def test_router_failure_falls_back_to_safe_model(self):
        class Broken(Router):
            default_model = "strong-default"

            def route(self, request):
                raise RuntimeError("сбой маршрутизатора")

        class PassPolicy:
            def substitute(self, request, decision, new_model, source):
                return decision

        stack = PipelineStack(router=Broken(), cascade=None, policy=PassPolicy(), tier_of=lambda request: "standard")
        provider = FakeProvider()
        result = serve(stack, self.config, self.state, REQUESTS["standard"], provider)
        assert result.status == STATUS_OK
        assert result.model == SAFE_MODEL
        assert provider.calls["strong-default"] == 0
        assert "router_error" in result.reason

    def test_batch_is_queued_in_degraded_mode(self):
        provider = FakeProvider()
        result = self.serve(REQUESTS["batch"], provider, mode=Mode.DEGRADED)
        assert result.status == STATUS_QUEUED
        assert result.path == "async"
        assert result.notice
        assert "mode:degraded" in result.reason
        assert "mode_action:queue:tier:batch" in result.reason
        assert sum(provider.calls.values()) == 0

    def test_executive_is_queued_in_emergency_not_silently_degraded(self):
        provider = FakeProvider()
        result = self.serve(REQUESTS["executive"], provider, mode=Mode.EMERGENCY)
        assert result.status == STATUS_QUEUED
        assert sum(provider.calls.values()) == 0


@pytest.mark.unit
class TestForeignProviderOutage:
    """Отказ зарубежной модели (ответ 503 от посредника) — сценарий из текста 5 урока 7.4."""

    def setup_method(self):
        self.config = make_config()
        self.stack = build_stack(self.config)
        self.state = make_state(min_requests=5, failure_share=0.5)
        self.provider = FakeProvider(down=("strong-default",))
        self.complex_request = RouteRequest(
            "Проанализируй показатели отделения за квартал", request_id="r-cx", department="hr", user_id="u-2"
        )

    def serve(self, request):
        return serve(self.stack, self.config, self.state, request, self.provider)

    def test_regular_complex_request_is_served_by_mid_with_notice(self):
        result = self.serve(self.complex_request)
        assert result.status == STATUS_OK
        assert result.model == "mid-domestic"
        assert result.headers["X-Model"] == "mid-domestic"
        assert result.headers["X-Fallback-From"] == "strong-default"
        assert "failed:strong-default:server_error" in result.reason
        assert "served_by:mid-domestic" in result.reason
        assert "relaxed:mid-domestic:quality" in result.reason

    def test_failure_segments_are_to_the_left_of_routing_segments(self):
        result = self.serve(self.complex_request)
        assert result.reason.index("failed:strong-default") < result.reason.index("level:classifier")
        assert_in_order(result.reason, ["failed:strong-default", "served_by:mid-domestic", "relaxed:mid-domestic", "level:classifier"])

    def test_executive_request_is_queued_not_degraded(self):
        request = RouteRequest(
            "Проанализируй показатели отделения за квартал", request_id="r-ex", department="hr", user_id="u-exec-1"
        )
        result = self.serve(request)
        assert result.status == STATUS_QUEUED
        assert result.model is None
        assert "skipped:mid-domestic:quality" in result.reason
        assert "exhausted" in result.reason
        assert self.provider.calls["mid-domestic"] == 0   # мидл для руководства даже не вызывали

    def test_breaker_stops_calls_to_failed_provider(self):
        for _ in range(12):
            result = self.serve(self.complex_request)
            assert result.status == STATUS_OK
        assert self.provider.calls["strong-default"] <= 5
        assert "guard:strong-default:breaker_open" in result.reason
        assert self.provider.calls["mid-domestic"] == 12

    def test_other_models_are_not_affected(self):
        result = self.serve(REQUESTS["frontline"])
        assert result.status == STATUS_OK
        assert result.model == "small-local"
        assert "failed:" not in result.reason
        assert self.provider.calls["strong-default"] == 0

    def test_redirect_quota_limits_concurrent_redirected_calls(self):
        capacity = self.state.capacities["mid-domestic"]
        taken = [capacity.try_acquire(redirected=True) for _ in range(5)]
        assert taken.count(True) == 3   # квота перенаправления mid-domestic = 3
        result = self.serve(self.complex_request)
        # слотов для перебрасываемого трафика нет: честная цепочка исчерпана, а не перегрузка соседей
        assert result.status in (STATUS_REFUSED, STATUS_QUEUED)
        assert "guard:mid-domestic:capacity" in result.reason


# ----------------------------------------------------------------------------------------------------------------------
# Согласованность файлов и карта модулей
# ----------------------------------------------------------------------------------------------------------------------

@pytest.mark.unit
class TestFilesAreConsistent:
    def test_code_local_is_the_only_known_exception(self):
        import yaml

        from app.routing.fallback import check_consistency, facts_from_raw

        def raw(name: str) -> dict:
            return yaml.safe_load((ROUTING_DIR / name).read_text(encoding="utf-8"))

        facts = {
            "registry": facts_from_raw("registry", raw("models.yaml")),
            "capabilities": facts_from_raw("capabilities", raw("capabilities.yaml")),
            "profiles": facts_from_raw("profiles", raw("model_profiles.yaml")),
        }
        issues = check_consistency(facts, load_fallbacks())
        errors = [issue for issue in issues if issue.severity == "error"]
        assert errors == [], errors
        exceptions = {(issue.code, issue.model) for issue in issues if issue.severity == "warning"}
        assert exceptions == {("not_in_registry", "code-local")}

    def test_registry_has_exactly_three_models(self):
        import yaml

        raw = yaml.safe_load((ROUTING_DIR / "models.yaml").read_text(encoding="utf-8"))
        assert sorted(raw["models"]) == sorted(MODELS)

    def test_code_local_is_not_a_fallback_target(self):
        book = load_fallbacks()
        for primary in ("small-local", "mid-domestic", "strong-default"):
            assert "code-local" not in book.chain_for(primary).models()

    def test_readme_maps_every_module(self):
        readme = (ROUTING_DIR / "README.md").read_text(encoding="utf-8")
        modules = sorted(p.name for p in ROUTING_DIR.glob("*.py") if p.name != "__init__.py")
        missing = [name for name in modules if name not in readme]
        assert missing == [], f"в app/routing/README.md нет модулей: {missing}"

    def test_readme_documents_code_local_exception(self):
        readme = (ROUTING_DIR / "README.md").read_text(encoding="utf-8")
        assert "code-local" in readme
        assert re.search(r"исключени", readme)

    def test_pipeline_order_is_documented(self):
        readme = (ROUTING_DIR / "README.md").read_text(encoding="utf-8")
        order = ["CascadeRouter", "ToolRouter", "ModelRouter", "PolicyRouter", "CanaryRouter", "BudgetGuardRouter"]
        positions = [readme.find(name) for name in order]
        assert all(p >= 0 for p in positions), positions
        assert positions == sorted(positions)


@pytest.mark.integration
class TestWithRealProviders:
    """Нужны ключи и сеть: запускайте вручную, не в CI."""

    def test_end_to_end_with_real_clients(self):
        pytest.skip("Требуются реальные клиенты моделей и сеть: запускать вручную")
