from __future__ import annotations

import asyncio
import functools
import random
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Mapping

import pytest

from app.llm.quant_gate import (
    DECISION_BLOCK,
    DECISION_RELEASE,
    DECISION_RESTRICT,
    CriticalSlice,
    GatePolicy,
    compare_eval_runs,
    evaluate_gate,
)
from app.reliability.chaos import (
    BACKUP,
    PRIMARY,
    PROT_ADMISSION,
    PROT_BREAKER,
    PROT_DEADLINE,
    PROT_FALLBACK,
    PROT_RETRY,
    VERDICT_CONFIRMED,
    ChaosRun,
    ChaosScenario,
    Criteria,
    Evidence,
    Hypothesis,
    StackEnv,
    run_chaos,
    standard_scenarios,
    steady_arrivals,
)
from app.reliability.circuit_breaker import BreakerRegistry, CircuitOpenError
from app.reliability.degradation import (
    KIND_CACHE,
    KIND_MODEL,
    KIND_TEMPLATE,
    LEVEL_LOCAL,
    LEVEL_PRIMARY,
    LEVEL_TEMPLATE,
    LadderRequest,
    Step,
    StepAttempt,
)
from app.reliability.degraded_mode import (
    KILL_PROVIDER,
    MODE_CACHE_ONLY,
    MODE_FULL,
    MODE_NO_AGENTS,
    DegradedModeController,
)
from app.reliability.fallback_quality import AdmissibilityMatrix, Cell, QualityPolicy
from app.reliability.faults import Always, ByCall, ByTime, Delay, FakeProvider, Hang, rate_limited, unavailable
from app.reliability.admission import AdmissionRejected
from app.reliability.bulkhead import BulkheadRejected
from app.reliability.retry_policy import classify_for_retry
from app.reliability.slo import OUTCOME_DEGRADED, OUTCOME_ERROR, OUTCOME_OK
from app.reliability.stack import (
    ATTR_DEGRADED,
    ATTR_MODE,
    ATTR_OUTCOME,
    ATTR_REJECTED,
    ATTR_RETRY_AFTER_S,
    ATTR_SKIPPED,
    ATTR_SLICE_PREFIX,
    ATTR_STEP,
    ATTR_WORKLOAD,
    PROT_BULKHEAD,
    PROT_MODE,
    PROT_QUANT_GATE,
    REJECT_ADMISSION,
    REJECT_BULKHEAD,
    REJECT_CAPABILITY,
    SKIP_KILL_SWITCH,
    SKIP_MODE,
    SKIP_QUANT_GATE,
    SPAN_NAME,
    GAME_DAY_INTENTS,
    ReliabilityStack,
    StackConfigError,
    StackDeps,
    StackRequest,
    StackResponse,
    fake_local_registry,
    fired_protections,
    game_day_deps,
    gate_violations,
    intent_by_question_number,
    make_breaker_peek_filter,
    make_capability_filter,
    make_quant_gate_filter,
    parse_stack_config,
    render_game_day,
    response_attributes,
    run_game_day,
    stack_classify,
    stack_factory,
    summarize_scenario,
)
from app.reliability.fallback_quality import make_slice_mapper
from app.reliability.vtime import ManualClock, now, run_virtual


def vnow() -> float:
    """Виртуальное время внутри run_virtual и 0.0 до запуска цикла: стек можно собирать вне корутины."""
    try:
        return now()
    except RuntimeError:
        return 0.0


CONFIG = {
    "deadline_s": 10,
    "admission": {"concurrency": 8, "max_waiting": 8, "expected_service_s": 1.0},
    "bulkheads": {
        "chat": {"limit": 8, "max_waiting": 8, "wait_timeout_s": 2.0},
        "batch": {"limit": 1},
        "agents": {"limit": 2, "max_waiting": 2, "wait_timeout_s": 1.0},
    },
    "retry": {"max_attempts": 3, "ratio": 0.1, "burst": 3, "attempt_timeout_s": 2.0},
    "breaker": {"min_calls": 8, "failure_rate_threshold": 0.5, "slow_call_s": 1.5, "open_for_s": 15, "half_open_probes": 2},
    "ladder": {"share": 0.5},
    "local": {"model": "small-local"},
    "slo": {"objective": 0.95, "period_s": 3600},
}


def cfg(**changes):
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in CONFIG.items()}
    for key, value in changes.items():
        if value is None:
            out.pop(key, None)
        else:
            out[key] = value
    return out


# --- вспомогательное: отчёт eval-гейта квантованной модели ---------------------------------------------------------


@dataclass(frozen=True)
class FakeResult:
    case_id: str
    passed: bool


@dataclass(frozen=True)
class FakeRun:
    results: tuple[FakeResult, ...]


@dataclass(frozen=True)
class FakeCase:
    case_id: str
    slices: Mapping[str, str] = field(default_factory=dict)


@functools.lru_cache(maxsize=None)
def make_gate_report(decision: str = DECISION_RESTRICT):
    """Квантованная модель: общая просадка мала, но на счетах и договорах — 30 и 25 п.п."""
    spec = {"faq": (400, 400), "order_status": (400, 400), "invoice_amounts": (40, 28), "contract_terms": (40, 30)}
    cases, base, cand = [], [], []
    for value, (n, cand_pass) in spec.items():
        for i in range(n):
            cid = f"{value}-{i}"
            cases.append(FakeCase(cid, {"intent": value}))
            base.append(FakeResult(cid, True))
            cand.append(FakeResult(cid, i < cand_pass))
    comparison = compare_eval_runs(FakeRun(tuple(base)), FakeRun(tuple(cand)), cases)
    policy = GatePolicy(critical=(CriticalSlice("intent", "invoice_amounts"), CriticalSlice("intent", "contract_terms")))
    report = evaluate_gate(comparison, policy)
    assert report.decision == DECISION_RESTRICT
    if decision == DECISION_RESTRICT:
        return report
    return type(report)(decision, report.comparison, report.violations, report.routing, report.routed_share)


RESTRICTED = {"invoice_amounts", "contract_terms"}


def prompt_for(intent_index: int, n: int = 0) -> str:
    return f"тест: вопрос клиента {intent_index + 4 * n}"


def make_env(primary=None, backup=None, seed=0):
    providers = {
        PRIMARY: FakeProvider(primary, name=PRIMARY, clock=vnow),
        BACKUP: FakeProvider(backup, name=BACKUP, clock=vnow),
    }
    return StackEnv(providers, vnow, random.Random(seed), seed)


class SpyTracer:
    def __init__(self, fail: bool = False) -> None:
        self.spans: list[tuple[str, dict]] = []
        self.fail = fail

    @contextmanager
    def span(self, name, *, kind="other", attributes=None):
        if self.fail:
            raise RuntimeError("трейсинг недоступен")
        self.spans.append((name, dict(attributes or {})))
        yield None


def make_stack(env, config=None, *, gate=None, tracer=None, controller=None, matrix=None, slice_of=None, local=True):
    settings = parse_stack_config(config or cfg(**({} if local else {"local": None})))
    gate = gate if gate is not None else make_gate_report()
    deps = StackDeps(
        registry=fake_local_registry(env) if local else None,
        gate_report=gate if local else None,
        matrix=matrix,
        slice_of=slice_of or make_slice_mapper(intent_by_question_number),
        controller=controller,
        tracer=tracer,
    )
    return ReliabilityStack(settings, env.providers, deps, clock=vnow, rng=env.rng)


def drive(coro):
    return run_virtual(coro)


# =====================================================================================================================
# Конфигурация
# =====================================================================================================================


@pytest.mark.unit
class TestParseConfig:
    def test_full_config(self):
        s = parse_stack_config(CONFIG)
        assert s.deadline_s == 10.0
        assert s.admission.concurrency == 8 and s.admission.max_waiting == 8
        assert s.admission.adaptive is None
        assert [c.name for c in s.bulkheads] == ["chat", "batch", "agents"]
        assert s.bulkheads[0].limit == 8 and s.bulkheads[0].wait_timeout_s == 2.0
        assert s.retry.max_attempts == 3 and s.retry.attempt_timeout_s == 2.0
        assert s.breaker.min_calls == 8 and s.breaker.slow_call_s == 1.5 and s.breaker.half_open_probes == 2
        assert s.providers == (PRIMARY, BACKUP)
        assert s.local is not None and s.local.model == "small-local" and s.local.quantized is True
        assert s.slo.objective == 0.95 and s.slo.period_s == 3600

    def test_empty_config_gives_defaults(self):
        s = parse_stack_config({})
        assert s.deadline_s == 10.0
        assert s.bulkheads == () and s.local is None
        assert s.providers == (PRIMARY, BACKUP)
        assert s.retry.ratio == 0.1 and s.ladder.share == 0.5

    def test_yaml_text(self):
        s = parse_stack_config(
            """
deadline_s: 6
admission: {concurrency: 4}
providers: [cloud-a, cloud-b, cloud-c]
local: {model: small-local, quantized: false}
"""
        )
        assert s.deadline_s == 6.0 and s.admission.concurrency == 4
        assert s.providers == ("cloud-a", "cloud-b", "cloud-c")
        assert s.local is not None and s.local.quantized is False

    def test_adaptive_limit_defaults_initial_to_concurrency(self):
        s = parse_stack_config({"admission": {"concurrency": 6, "adaptive": {"maximum": 20, "latency_target_s": 2.0}}})
        assert s.admission.adaptive is not None
        assert s.admission.adaptive.initial == 6 and s.admission.adaptive.maximum == 20

    @pytest.mark.parametrize(
        "bad,fragment",
        [
            ({"deadlin_s": 5}, "deadlin_s"),
            ({"admission": {"concurency": 2}}, "concurency"),
            ({"retry": {"max_attempt": 2}}, "max_attempt"),
            ({"breaker": {"window": 3}}, "window"),
            ({"bulkheads": {"vip": {"limit": 1}}}, "vip"),
            ({"bulkheads": {"chat": {"limit": 1, "queue": 3}}}, "queue"),
            ({"deadline_s": 0}, "deadline_s"),
            ({"deadline_s": "10"}, "deadline_s"),
            ({"retry": {"ratio": 1.5}}, "retry"),
            ({"retry": {"max_attempts": 0}}, "retry"),
            ({"deadline_s": 5, "retry": {"attempt_timeout_s": 5}}, "attempt_timeout_s"),
            ({"ladder": {"share": 0}}, "ladder"),
            ({"providers": []}, "providers"),
            ({"providers": ["a", "a"]}, "providers"),
            ({"local": {"model": ""}}, "local"),
            ({"bulkheads": {"chat": {"limit": 0}}}, "bulkheads.chat"),
        ],
    )
    def test_invalid_config_names_the_problem(self, bad, fragment):
        with pytest.raises(StackConfigError) as info:
            parse_stack_config(bad)
        assert fragment in str(info.value)

    def test_config_must_be_mapping(self):
        with pytest.raises(StackConfigError):
            parse_stack_config([1, 2, 3])
        with pytest.raises(StackConfigError):
            parse_stack_config("- just\n- a list")

    def test_config_error_is_value_error(self):
        assert issubclass(StackConfigError, ValueError)

    def test_input_is_not_mutated(self):
        raw = cfg()
        before = repr(raw)
        parse_stack_config(raw)
        assert repr(raw) == before


# =====================================================================================================================
# Кирпичи: классификация, фильтры, атрибуты
# =====================================================================================================================


def model_step_stub(name: str, kind: str = KIND_MODEL, level: int = LEVEL_PRIMARY) -> Step:
    async def run(request, timeout_s):
        return None

    return Step(name, kind, level, run, min_s=0.5 if kind == KIND_MODEL else 0.0)


@pytest.mark.unit
class TestClassify:
    def test_open_breaker_is_not_retried(self):
        verdict = stack_classify(CircuitOpenError("primary", 5.0))
        assert verdict.retryable is False
        # без этого повтор стучался бы в закрытую дверь, а бюджет повторов тратился впустую
        assert classify_for_retry(CircuitOpenError("primary", 5.0)).retryable is True

    def test_own_rejections_are_not_retried(self):
        assert stack_classify(AdmissionRejected("queue_full", 3)).retryable is False
        assert stack_classify(BulkheadRejected("batch", "queue_full")).retryable is False

    def test_other_errors_use_course_policy(self):
        error = TimeoutError("slow")
        assert stack_classify(error) == classify_for_retry(error)


@pytest.mark.unit
class TestQuantGateFilter:
    def request(self, i: int) -> LadderRequest:
        return LadderRequest(prompt_for(i))

    def test_blocks_only_gated_step_on_denied_slices(self):
        flt = make_quant_gate_filter(make_gate_report(), make_slice_mapper(intent_by_question_number), {"local:small"})
        local = model_step_stub("local:small", level=LEVEL_LOCAL)
        cloud = model_step_stub("backup")
        for i, intent in enumerate(GAME_DAY_INTENTS):
            expected = SKIP_QUANT_GATE if intent in RESTRICTED else None
            assert flt(local, self.request(i)) == expected, intent
            assert flt(cloud, self.request(i)) is None

    def test_release_and_block_decisions(self):
        mapper = make_slice_mapper(intent_by_question_number)
        local = model_step_stub("local:small", level=LEVEL_LOCAL)
        release = make_quant_gate_filter(make_gate_report(DECISION_RELEASE), mapper, {"local:small"})
        block = make_quant_gate_filter(make_gate_report(DECISION_BLOCK), mapper, {"local:small"})
        assert [release(local, self.request(i)) for i in range(4)] == [None] * 4
        assert [block(local, self.request(i)) for i in range(4)] == [SKIP_QUANT_GATE] * 4

    def test_slice_errors_are_not_swallowed(self):
        def broken(request):
            raise RuntimeError("классификатор упал")

        flt = make_quant_gate_filter(make_gate_report(), broken, {"local:small"})
        with pytest.raises(RuntimeError):
            flt(model_step_stub("local:small", level=LEVEL_LOCAL), self.request(0))


@pytest.mark.unit
class TestCapabilityFilter:
    def setup_method(self):
        self.clock = ManualClock()
        self.controller = DegradedModeController(clock=self.clock)
        self.targets = {"primary": ("primary", None), "local:gpu": ("gpu", "small-local")}
        self.flt = make_capability_filter(self.controller, self.targets)
        self.request = LadderRequest("вопрос")

    def test_full_mode_allows_everything(self):
        assert self.flt(model_step_stub("primary"), self.request) is None
        assert self.flt(model_step_stub("cache", KIND_CACHE), self.request) is None

    def test_mode_disables_generation_but_not_cache(self):
        self.controller.override(MODE_CACHE_ONLY, by="ilya", reason="инцидент у провайдера")
        assert self.flt(model_step_stub("primary"), self.request) == SKIP_MODE
        assert self.flt(model_step_stub("local:gpu", level=LEVEL_LOCAL), self.request) == SKIP_MODE
        assert self.flt(model_step_stub("cache", KIND_CACHE), self.request) is None

    def test_kill_switch_on_provider_hits_only_that_provider(self):
        self.controller.switches.engage(KILL_PROVIDER, "primary", by="ilya", reason="отключаем")
        assert self.flt(model_step_stub("primary"), self.request) == SKIP_KILL_SWITCH
        assert self.flt(model_step_stub("backup"), self.request) is None
        # шаг, которого нет в targets, проверяется по возможности без провайдера и модели
        assert self.flt(model_step_stub("backup"), self.request) is None

    def test_kill_switch_on_model_hits_local_step(self):
        from app.reliability.degraded_mode import KILL_MODEL

        self.controller.switches.engage(KILL_MODEL, "small-local", by="ilya", reason="регрессия качества")
        assert self.flt(model_step_stub("local:gpu", level=LEVEL_LOCAL), self.request) == SKIP_KILL_SWITCH
        assert self.flt(model_step_stub("primary"), self.request) is None

    def test_template_step_is_never_filtered(self):
        self.controller.override(MODE_CACHE_ONLY, by="ilya", reason="тест")
        assert self.flt(model_step_stub("template", KIND_TEMPLATE, LEVEL_TEMPLATE), self.request) is None

    def test_tenant_kill_switch(self):
        from app.reliability.degraded_mode import KILL_TENANT

        self.controller.switches.engage(KILL_TENANT, "acme", by="ilya", reason="жалоба")
        assert self.flt(model_step_stub("primary"), LadderRequest("q", tenant="acme")) == SKIP_KILL_SWITCH
        assert self.flt(model_step_stub("primary"), LadderRequest("q", tenant="other")) is None


@pytest.mark.unit
class TestBreakerPeekFilter:
    def test_skips_only_open_breakers(self):
        clock = ManualClock()
        registry = BreakerRegistry(clock=clock)
        flt = make_breaker_peek_filter(registry, {"primary": "primary", "backup": "backup"})
        registry.get("primary").force_open()
        request = LadderRequest("q")
        assert flt(model_step_stub("primary"), request) == "circuit_open"
        assert flt(model_step_stub("backup"), request) is None
        assert flt(model_step_stub("unknown"), request) is None


@pytest.mark.unit
class TestResponseAttributes:
    def test_answered_response(self):
        response = StackResponse(
            text="ok",
            outcome=OUTCOME_DEGRADED,
            workload="chat",
            step="backup",
            level=1,
            level_name="alt_model",
            degraded=True,
            mode=MODE_FULL,
            elapsed_s=1.23456789,
            attempts=(
                StepAttempt("primary", "skipped", "circuit_open"),
                StepAttempt("local:gpu", "skipped", SKIP_QUANT_GATE),
                StepAttempt("backup", "answered"),
            ),
            slices={"intent": "invoice_amounts", "risk": "high"},
        )
        attrs = response_attributes(response)
        assert attrs[ATTR_OUTCOME] == OUTCOME_DEGRADED
        assert attrs[ATTR_WORKLOAD] == "chat" and attrs[ATTR_STEP] == "backup"
        assert attrs[ATTR_DEGRADED] is True and attrs[ATTR_MODE] == MODE_FULL
        assert attrs[ATTR_REJECTED] == ""
        assert attrs[ATTR_SKIPPED] == "primary:circuit_open,local:gpu:quant_gate"
        assert attrs["reliability.stack.attempts"] == 3
        assert attrs["reliability.stack.elapsed_s"] == 1.2346
        assert attrs[ATTR_SLICE_PREFIX + "intent"] == "invoice_amounts"
        assert attrs[ATTR_SLICE_PREFIX + "risk"] == "high"
        assert ATTR_RETRY_AFTER_S not in attrs

    def test_rejected_response_carries_retry_after(self):
        response = StackResponse(rejected=REJECT_ADMISSION, retry_after_s=7.0)
        attrs = response_attributes(response)
        assert attrs[ATTR_REJECTED] == REJECT_ADMISSION
        assert attrs[ATTR_RETRY_AFTER_S] == 7.0
        assert attrs[ATTR_OUTCOME] == OUTCOME_ERROR
        assert response.shed is True and response.served is False

    def test_all_values_are_plain_types(self):
        attrs = response_attributes(StackResponse(text="x", outcome=OUTCOME_OK, level=0, level_name="primary"))
        assert all(isinstance(v, (str, int, float, bool)) for v in attrs.values())


# =====================================================================================================================
# Сборка стека
# =====================================================================================================================


@pytest.mark.unit
class TestBuild:
    def test_local_needs_registry_and_gate(self):
        env = make_env()
        settings = parse_stack_config(cfg())
        with pytest.raises(StackConfigError):
            ReliabilityStack(settings, env.providers, StackDeps(gate_report=make_gate_report()), clock=vnow)
        with pytest.raises(StackConfigError):
            ReliabilityStack(settings, env.providers, StackDeps(registry=fake_local_registry(env)), clock=vnow)

    def test_unquantized_local_does_not_need_gate(self):
        env = make_env()
        config = cfg(local={"model": "small-local", "quantized": False})
        stack = ReliabilityStack(parse_stack_config(config), env.providers, StackDeps(registry=fake_local_registry(env)), clock=vnow)
        assert [s.name for s in stack.ladder.steps] == ["primary", "backup", "local:local-gpu", "template"]

    def test_unknown_provider_name(self):
        env = make_env()
        settings = parse_stack_config({"providers": ["primary", "ghost"]})
        with pytest.raises(StackConfigError):
            ReliabilityStack(settings, env.providers, clock=vnow)

    def test_unknown_model_in_registry(self):
        env = make_env()
        settings = parse_stack_config(cfg(local={"model": "nope"}))
        with pytest.raises(StackConfigError):
            ReliabilityStack(settings, env.providers, StackDeps(registry=fake_local_registry(env), gate_report=make_gate_report()), clock=vnow)

    def test_ladder_order_and_levels(self):
        stack = make_stack(make_env())
        steps = stack.ladder.steps
        assert [s.name for s in steps] == ["primary", "backup", "local:local-gpu", "template"]
        assert [s.level for s in steps] == [0, 1, LEVEL_LOCAL, LEVEL_TEMPLATE]

    def test_minimal_stack_without_optional_layers(self):
        env = make_env()
        stack = ReliabilityStack(parse_stack_config({}), env.providers, clock=vnow)
        assert stack.bulkhead is None and stack.limiter is None
        assert [s.name for s in stack.ladder.steps] == ["primary", "backup", "template"]
        response = drive(stack.generate(StackRequest("вопрос")))
        assert response.outcome == OUTCOME_OK and response.step == "primary"

    def test_adaptive_limit_is_wired_to_admission(self):
        env = make_env(primary=Always(Delay(2.0)))
        config = cfg(
            admission={"concurrency": 4, "max_waiting": 4, "adaptive": {"minimum": 1, "maximum": 8, "latency_target_s": 0.5, "cooldown_s": 0.0}},
            local=None,
            retry={"max_attempts": 1, "ratio": 0.1, "burst": 3},
            bulkheads=None,
        )
        stack = make_stack(env, config, local=False)
        assert stack.limiter is not None
        assert stack.admission.stats().limit == 4

        async def go():
            for i in range(12):
                await stack.generate(StackRequest(f"вопрос {i}"))

        drive(go())
        assert stack.admission.stats().limit < 4


# =====================================================================================================================
# Запрос через стек
# =====================================================================================================================


@pytest.mark.unit
class TestGenerate:
    def test_healthy_path(self):
        env = make_env()
        stack = make_stack(env)
        response = drive(stack.generate(StackRequest(prompt_for(0))))
        assert response.outcome == OUTCOME_OK and response.served
        assert response.step == PRIMARY and response.level == LEVEL_PRIMARY and response.level_name == "primary"
        assert response.degraded is False and response.rejected == ""
        assert response.text
        assert response.mode == MODE_FULL
        assert response.slices["intent"] == GAME_DAY_INTENTS[0]
        assert env.providers[PRIMARY].call_count == 1 and env.providers[BACKUP].call_count == 0
        assert stack.tracker.counts().total == 1

    def test_unknown_workload_is_a_programming_error(self):
        stack = make_stack(make_env())
        with pytest.raises(ValueError):
            drive(stack.generate(StackRequest("q", workload="vip")))

    def test_workload_without_compartment(self):
        config = cfg(bulkheads={"chat": {"limit": 2}})
        stack = make_stack(make_env(), config)
        with pytest.raises(StackConfigError):
            drive(stack.generate(StackRequest("q", workload="batch")))

    def test_primary_down_falls_back_to_backup_with_retries(self):
        env = make_env(primary=Always(unavailable()))
        stack = make_stack(env)
        response = drive(stack.generate(StackRequest(prompt_for(0))))
        assert response.step == BACKUP and response.degraded is True
        assert response.outcome == OUTCOME_DEGRADED and response.served
        assert env.providers[PRIMARY].call_count == 3  # одна попытка и два повтора из max_attempts
        assert env.providers[BACKUP].call_count == 1

    def test_breaker_opens_and_primary_is_skipped_without_calls(self):
        env = make_env(primary=Always(unavailable()))
        stack = make_stack(env)

        async def go():
            return [await stack.generate(StackRequest(prompt_for(i))) for i in range(25)]

        responses = drive(go())
        assert all(r.served for r in responses)
        assert stack.evidence().breaker_opens[PRIMARY] >= 1
        assert responses[-1].skipped.get(PRIMARY) == "circuit_open"
        # до размыкания primary получил максимум 8 запросов по 3 попытки; после — ни одного вызова
        assert env.providers[PRIMARY].call_count < 25 * 3 / 2
        assert env.providers[BACKUP].call_count == 25

    def test_open_breaker_does_not_burn_retry_budget(self):
        env = make_env(primary=Always(unavailable()))
        stack = make_stack(env)

        async def go():
            for i in range(30):
                await stack.generate(StackRequest(prompt_for(i)))

        drive(go())
        evidence = stack.evidence()
        assert evidence.retry_attempts < 3 * evidence.retry_calls
        assert evidence.retries_denied > 0  # бюджет 10% остановил часть повторов

    def test_slow_primary_is_cut_by_deadline_share(self):
        env = make_env(primary=Always(Hang()))
        config = cfg(deadline_s=3, retry={"max_attempts": 1, "ratio": 0.1, "burst": 3}, local=None, bulkheads=None)
        stack = make_stack(env, config, local=False)
        response = drive(stack.generate(StackRequest("вопрос")))
        assert response.step == BACKUP
        assert response.elapsed_s == pytest.approx(1.5)  # share=0.5 от остатка срока 3 с
        assert response.attempts[0].outcome == "timeout"

    def test_both_cloud_providers_down_local_serves_allowed_slices(self):
        env = make_env(primary=Always(unavailable()), backup=Always(unavailable()))
        stack = make_stack(env)

        async def go():
            return [await stack.generate(StackRequest(prompt_for(i))) for i in range(4)]

        faq, order, invoice, contract = drive(go())
        assert faq.step == "local:local-gpu" and faq.level == LEVEL_LOCAL and faq.outcome == OUTCOME_DEGRADED
        assert order.step == "local:local-gpu"
        assert invoice.step == "template" and invoice.skipped["local:local-gpu"] == SKIP_QUANT_GATE
        assert contract.step == "template" and contract.outcome == OUTCOME_ERROR
        assert gate_violations(stack.responses, make_gate_report()) == 0

    def test_local_never_serves_restricted_slice(self):
        env = make_env(primary=Always(unavailable()), backup=Always(unavailable()))
        stack = make_stack(env, cfg(breaker={"min_calls": 100}))

        async def go():
            for i in range(60):
                await stack.generate(StackRequest(f"x: вопрос клиента {i}"))

        drive(go())
        local = [r for r in stack.responses if r.level == LEVEL_LOCAL]
        assert local, "локальная модель должна обслуживать разрешённые срезы"
        assert {r.slices["intent"] for r in local} == {"faq", "order_status"}
        assert gate_violations(stack.responses, make_gate_report()) == 0

    def test_failing_slice_mapper_fails_closed(self):
        def explode(request):
            raise RuntimeError("срезы недоступны")

        env2 = make_env(primary=Always(unavailable()), backup=Always(unavailable()))
        stack2 = make_stack(env2, slice_of=explode)
        response2 = drive(stack2.generate(StackRequest("вопрос")))
        assert response2.step == "template"
        assert response2.skipped["local:local-gpu"] == "filter_error"
        assert response2.slices == {}

    def test_block_decision_keeps_local_model_out_completely(self):
        env = make_env(primary=Always(unavailable()), backup=Always(unavailable()))
        stack = make_stack(env, gate=make_gate_report(DECISION_BLOCK))
        responses = drive(_many(stack, 8))
        assert all(r.step == "template" for r in responses)

    def test_release_decision_allows_local_everywhere(self):
        env = make_env(primary=Always(unavailable()), backup=Always(unavailable()))
        stack = make_stack(env, gate=make_gate_report(DECISION_RELEASE))
        responses = drive(_many(stack, 8))
        assert all(r.step == "local:local-gpu" for r in responses)

    def test_matrix_blocks_alt_model_on_denied_slice(self):
        policy = QualityPolicy()
        cells = [
            Cell("backup", "intent", value, "allowed" if value != "invoice_amounts" else "denied", 100, 90, 0.9, 0.85, 0.95, 0.8, 0.85)
            for value in GAME_DAY_INTENTS
        ]
        matrix = AdmissibilityMatrix(cells, policy, ("backup", "local:local-gpu"))
        env = make_env(primary=Always(unavailable()))
        stack = make_stack(env, matrix=matrix, gate=make_gate_report(DECISION_RELEASE))

        async def go():
            return await stack.generate(StackRequest(prompt_for(2))), await stack.generate(StackRequest(prompt_for(1)))

        invoice, order = drive(go())
        assert invoice.skipped["backup"] == "quality_below_threshold"
        assert order.step == BACKUP

    def test_slo_accounting_counts_every_request_once(self):
        env = make_env(primary=ByCall.sequence([unavailable()] * 3, then=None))
        stack = make_stack(env)
        drive(_many(stack, 5))
        counts = stack.tracker.counts()
        assert counts.total == 5
        assert counts.good == 5  # degraded тоже «хороший» исход SLO
        assert stack.refresh_mode() == MODE_FULL

    def test_unexpected_error_becomes_error_response(self):
        class Boom:
            async def generate(self, prompt, *, max_tokens=None):
                raise ZeroDivisionError("баг в адаптере")

        env = make_env()
        providers = {PRIMARY: Boom(), BACKUP: env.providers[BACKUP]}
        settings = parse_stack_config({"retry": {"max_attempts": 1}})
        stack = ReliabilityStack(settings, providers, clock=vnow)
        response = drive(stack.generate(StackRequest("вопрос")))
        # ошибка адаптера — обычная ошибка шага: лестница идёт дальше, запрос не падает
        assert response.step == BACKUP and response.served


async def _many(stack, n: int):
    return [await stack.generate(StackRequest(prompt_for(i % 4, i // 4))) for i in range(n)]


@pytest.mark.unit
class TestIsolationAndShedding:
    def test_admission_sheds_with_retry_after(self):
        env = make_env(primary=Always(Delay(2.0)))
        config = cfg(admission={"concurrency": 1, "max_waiting": 0}, bulkheads=None, local=None)
        stack = make_stack(env, config, local=False)

        async def go():
            return await asyncio.gather(*(stack.generate(StackRequest(f"q {i}")) for i in range(3)))

        responses = drive(go())
        shed = [r for r in responses if r.rejected == REJECT_ADMISSION]
        assert len(shed) == 2 and len([r for r in responses if r.served]) == 1
        assert all(r.shed and r.outcome == OUTCOME_ERROR and r.retry_after_s and r.retry_after_s > 0 for r in shed)
        assert stack.admission.stats().rejected_total == 2
        assert stack.tracker.counts().total == 3

    def test_bulkhead_isolates_batch_from_chat(self):
        env = make_env(primary=Always(Delay(3.0)))
        config = cfg(
            admission={"concurrency": 10, "max_waiting": 10},
            bulkheads={"chat": {"limit": 5, "max_waiting": 5, "wait_timeout_s": 2.0}, "batch": {"limit": 1}},
            local=None,
            retry={"max_attempts": 1},
            deadline_s=20,
        )
        stack = make_stack(env, config, local=False)

        async def go():
            batch = [stack.generate(StackRequest(f"b {i}", workload="batch")) for i in range(4)]
            chat = [stack.generate(StackRequest(f"c {i}", workload="chat")) for i in range(3)]
            return await asyncio.gather(*batch), await asyncio.gather(*chat)

        batch, chat = drive(go())
        assert sum(1 for r in batch if r.rejected == REJECT_BULKHEAD) == 3
        assert all(r.served for r in chat)
        assert stack.bulkhead.stats()["batch"].rejected_queue_full == 3

    def test_bulkhead_wait_is_limited_by_deadline(self):
        env = make_env(primary=Always(Delay(5.0)))
        config = cfg(
            admission={"concurrency": 10, "max_waiting": 10},
            bulkheads={"chat": {"limit": 1, "max_waiting": 5, "wait_timeout_s": 100.0}},
            local=None,
            retry={"max_attempts": 1},
            deadline_s=2,
            ladder={"share": 1.0},
        )
        stack = make_stack(env, config, local=False)

        async def go():
            return await asyncio.gather(*(stack.generate(StackRequest(f"c {i}")) for i in range(2)))

        first, second = drive(go())
        # второй запрос ждал отсек не 100 секунд, а остаток своего дедлайна — и получил отказ вовремя
        assert second.rejected == REJECT_BULKHEAD
        assert second.elapsed_s <= 2.0 + 1e-6


@pytest.mark.unit
class TestModesAndKillSwitches:
    def test_cache_only_mode_skips_all_model_steps(self):
        env = make_env()
        controller = DegradedModeController(clock=vnow)
        stack = make_stack(env, controller=controller)
        controller.override(MODE_CACHE_ONLY, by="ilya", reason="провайдер недоступен")
        response = drive(stack.generate(StackRequest(prompt_for(0))))
        assert response.step == "template" and response.mode == MODE_CACHE_ONLY
        assert set(response.skipped.values()) == {SKIP_MODE}
        assert env.providers[PRIMARY].call_count == 0 and env.providers[BACKUP].call_count == 0

    def test_kill_switch_removes_provider_from_ladder(self):
        env = make_env()
        controller = DegradedModeController(clock=vnow)
        stack = make_stack(env, controller=controller)
        controller.switches.engage(KILL_PROVIDER, PRIMARY, by="ilya", reason="утечка ключа")
        response = drive(stack.generate(StackRequest(prompt_for(0))))
        assert response.step == BACKUP and response.skipped[PRIMARY] == SKIP_KILL_SWITCH
        assert env.providers[PRIMARY].call_count == 0

    def test_mode_without_agents_rejects_agent_workload_but_not_chat(self):
        env = make_env()
        controller = DegradedModeController(clock=vnow)
        stack = make_stack(env, controller=controller)
        controller.override(MODE_NO_AGENTS, by="ilya", reason="нагрузка")

        async def go():
            agent = await stack.generate(StackRequest("шаг агента", workload="agents"))
            chat = await stack.generate(StackRequest(prompt_for(0)))
            return agent, chat

        agent, chat = drive(go())
        assert agent.rejected == REJECT_CAPABILITY and agent.shed and agent.notice
        assert chat.served
        assert env.providers[PRIMARY].call_count == 1  # агент до провайдера не дошёл


@pytest.mark.unit
class TestTracing:
    def test_one_span_per_request_with_attributes(self):
        tracer = SpyTracer()
        stack = make_stack(make_env(), tracer=tracer)
        drive(stack.generate(StackRequest(prompt_for(1))))
        spans = [a for name, a in tracer.spans if name == SPAN_NAME]
        assert len(spans) == 1
        assert spans[0][ATTR_OUTCOME] == OUTCOME_OK and spans[0][ATTR_STEP] == PRIMARY
        assert spans[0][ATTR_SLICE_PREFIX + "intent"] == "order_status"

    def test_breaker_transitions_reach_tracer(self):
        tracer = SpyTracer()
        env = make_env(primary=Always(unavailable()))
        stack = make_stack(env, tracer=tracer)
        drive(_many(stack, 12))
        assert any(name != SPAN_NAME for name, _ in tracer.spans)

    def test_tracer_failure_does_not_break_request(self):
        tracer = SpyTracer(fail=True)
        stack = make_stack(make_env(), tracer=tracer)
        response = drive(stack.generate(StackRequest(prompt_for(0))))
        assert response.served
        assert stack.observability_errors == 1

    def test_works_without_tracer(self):
        stack = make_stack(make_env())
        assert drive(stack.generate(StackRequest("q"))).served


# =====================================================================================================================
# Контракт chaos и game day
# =====================================================================================================================


@pytest.mark.unit
class TestChaosContract:
    def test_handle_maps_response_to_handler_result(self):
        env = make_env()
        stack = make_stack(env)
        result = drive(stack.handle(prompt_for(0)))
        assert result.outcome == OUTCOME_OK and result.detail == PRIMARY and result.shed is False

    def test_shed_result_is_marked(self):
        env = make_env(primary=Always(Delay(2.0)))
        stack = make_stack(env, cfg(admission={"concurrency": 1, "max_waiting": 0}, bulkheads=None), local=True)

        async def go():
            return await asyncio.gather(stack.handle("a"), stack.handle("b"))

        results = drive(go())
        shed = [r for r in results if r.shed]
        assert len(shed) == 1 and shed[0].detail == "shed:admission" and shed[0].outcome == OUTCOME_ERROR

    def test_factory_builds_target_per_env_and_collects_stacks(self):
        sink = []
        factory = stack_factory(parse_stack_config({}), sink=sink)
        target = factory(make_env())
        assert callable(target.handle) and callable(target.evidence)
        assert len(sink) == 1 and isinstance(sink[0], ReliabilityStack)
        assert isinstance(target.evidence(), Evidence)

    def test_single_chaos_scenario_through_stack_factory(self):
        scenario = standard_scenarios()["slow_provider"]
        factory = stack_factory(parse_stack_config(CONFIG), game_day_deps(make_gate_report()))
        report = drive(run_chaos(scenario, factory, slo=parse_stack_config(CONFIG).slo))
        assert report.verdict == VERDICT_CONFIRMED, report.failed_checks


@pytest.fixture(scope="module")
def game_day():
    settings = parse_stack_config(CONFIG)
    return run_virtual(run_game_day(settings, game_day_deps(make_gate_report())))


@pytest.mark.unit
class TestGameDay:
    def test_all_standard_scenarios_are_run(self, game_day):
        assert [s.scenario for s in game_day.scenarios] == list(standard_scenarios())

    def test_stack_passes_its_game_day(self, game_day):
        failed = [(s.scenario, s.failed_checks, s.findings) for s in game_day.scenarios if s.verdict != VERDICT_CONFIRMED]
        assert not failed, failed
        assert game_day.confirmed and game_day.passed

    def test_no_critical_slice_reaches_ungated_model(self, game_day):
        assert game_day.gate_violations == 0
        for s in game_day.scenarios:
            for intent in RESTRICTED:
                assert s.by_slice.get(intent, {}).get("local", 0) == 0, (s.scenario, intent)

    def test_slow_provider_is_survived_by_breaker_and_fallback(self, game_day):
        s = game_day.get("slow_provider")
        assert PROT_BREAKER in s.protections and PROT_FALLBACK in s.protections and PROT_DEADLINE in s.protections
        assert s.served_share >= 0.85 and s.slo_met is True
        assert s.degraded_share > 0
        assert s.by_step.get(BACKUP, 0) > 0

    def test_traffic_spike_is_absorbed_by_admission(self, game_day):
        s = game_day.get("traffic_spike")
        assert PROT_ADMISSION in s.protections
        assert s.shed_share > 0
        assert any(key.startswith("shed:") for key in s.by_step)

    def test_double_failure_uses_local_model_only_where_allowed(self, game_day):
        s = game_day.get("double_failure")
        assert PROT_QUANT_GATE in s.protections and PROT_BREAKER in s.protections
        assert s.by_slice["faq"].get("local", 0) > 0 and s.by_slice["order_status"].get("local", 0) > 0
        assert s.by_slice["invoice_amounts"].get("local", 0) == 0
        assert s.by_slice["contract_terms"].get("local", 0) == 0
        assert s.by_slice["invoice_amounts"].get("template", 0) > 0

    def test_double_failure_costs_availability_honestly(self, game_day):
        s = game_day.get("double_failure")
        # половина трафика приходится на закрытые срезы: они получают шаблон, и SLO 95% в этом сценарии не держится
        assert s.slo_met is False
        assert 0.4 <= s.served_share <= 0.7
        assert s.budget_consumed > 1.0
        assert game_day.passed  # но гипотеза про вызовы и p95 подтверждена, а гейт не нарушен

    def test_story_scenario_local_model_carries_allowed_slices(self):
        # сценарий из истории урока: основной отвечает 40 с, резервный даёт 429, трафик в 5 раз выше обычного
        scenario = ChaosScenario(
            "story",
            "40 секунд, 429 и пятикратный трафик",
            Hypothesis("Деградация предсказуема", Criteria(max_p95_s=5.0)),
            {PRIMARY: ByTime([(4.0, 40.0, Delay(40.0))]), BACKUP: ByTime([(4.0, 40.0, rate_limited(retry_after_s=1.0))])},
            steady_arrivals(10.0, 30.0),
        )
        with_local = run_virtual(run_game_day(parse_stack_config(CONFIG), game_day_deps(make_gate_report()), scenarios={"story": scenario})).get("story")
        no_local = run_virtual(run_game_day(parse_stack_config(cfg(local=None)), game_day_deps(make_gate_report()), scenarios={"story": scenario})).get("story")
        assert with_local.verdict == VERDICT_CONFIRMED and with_local.p95_s <= 5.0
        assert with_local.served_share > no_local.served_share + 0.2
        assert with_local.gate_violations == 0
        assert with_local.by_slice["faq"].get("local", 0) > 0
        assert with_local.by_slice["invoice_amounts"].get("local", 0) == 0
        assert with_local.slo_met is False  # пропускной способности и закрытых срезов не хватает: SLO честно нарушен

    def test_partial_failure_is_hidden_by_retries(self, game_day):
        s = game_day.get("partial_failure_30")
        assert PROT_RETRY in s.protections
        assert s.amplification <= 1.3

    def test_summary_slices_cover_all_intents(self, game_day):
        for s in game_day.scenarios:
            assert set(s.by_slice) == set(GAME_DAY_INTENTS), s.scenario

    def test_render_mentions_every_scenario(self, game_day):
        text = render_game_day(game_day)
        assert "ПРОЙДЕН" in text
        for s in game_day.scenarios:
            assert s.scenario in text
        assert "защиты:" in text

    def test_naive_settings_fail_the_game_day(self):
        naive = parse_stack_config(
            {
                "deadline_s": 10,
                "admission": {"concurrency": 8, "max_waiting": 10000, "deadline_aware": False},
                "retry": {"max_attempts": 3, "ratio": 1.0, "burst": 1000},
                "breaker": {"min_calls": 20, "slow_call_s": None, "open_for_s": 30},
                "ladder": {"share": 1.0},
            }
        )
        report = run_virtual(run_game_day(naive, None, scenarios={k: v for k, v in standard_scenarios().items() if k in ("slow_provider", "traffic_spike")}))
        assert report.passed is False
        assert any(s.verdict != VERDICT_CONFIRMED for s in report.scenarios)
        assert "НЕ ПРОЙДЕН" in render_game_day(report)

    def test_report_detects_gate_violation(self):
        # стек собран с «разрешающим» отчётом, а проверяем по настоящему: так выглядит ошибка конфигурации гейта
        permissive = make_gate_report(DECISION_RELEASE)
        settings = parse_stack_config(CONFIG)
        sink = []
        factory = stack_factory(settings, game_day_deps(permissive), sink=sink)
        scenario = standard_scenarios()["double_failure"]
        run = run_virtual(_run(scenario, factory, settings))
        stack = sink[-1]
        assert gate_violations(stack.responses, make_gate_report()) > 0
        assert gate_violations(stack.responses, permissive) == 0
        assert run is not None


async def _run(scenario, factory, settings):
    from app.reliability.chaos import run_scenario

    return await run_scenario(scenario, factory, slo=settings.slo)


@pytest.mark.unit
class TestFiredProtections:
    def served(self, step="primary", level=0, **kw):
        return StackResponse(text="x", outcome=OUTCOME_OK if level == 0 else OUTCOME_DEGRADED, step=step, level=level, level_name="n", **kw)

    def test_quiet_run(self):
        assert fired_protections(Evidence(), [self.served()]) == ()

    def test_each_protection_is_detected(self):
        shed = StackResponse(rejected=REJECT_ADMISSION)
        bulk = StackResponse(rejected=REJECT_BULKHEAD)
        cap = StackResponse(rejected=REJECT_CAPABILITY)
        timeout = self.served("backup", 1, attempts=(StepAttempt("primary", "timeout", "TimeoutError"), StepAttempt("backup", "answered")))
        gate = self.served("template", 4, attempts=(StepAttempt("local", "skipped", SKIP_QUANT_GATE),))
        evidence = Evidence(breaker_opens={"primary": 1}, retry_calls=10, retry_attempts=14)
        got = fired_protections(evidence, [shed, bulk, cap, timeout, gate])
        assert got == (PROT_ADMISSION, PROT_BULKHEAD, PROT_MODE, PROT_DEADLINE, PROT_RETRY, PROT_BREAKER, PROT_QUANT_GATE, PROT_FALLBACK)

    def test_order_is_canonical_and_no_duplicates(self):
        got = fired_protections(Evidence(breaker_opens={"a": 3, "b": 2}), [self.served("backup", 1)])
        assert got == (PROT_BREAKER, PROT_FALLBACK)

    def test_retry_needs_extra_attempts(self):
        assert PROT_RETRY not in fired_protections(Evidence(retry_calls=5, retry_attempts=5), [])
        assert PROT_RETRY in fired_protections(Evidence(retry_calls=5, retry_attempts=6), [])

    def test_breaker_skip_counts_even_if_opens_unknown(self):
        r = self.served("backup", 1, attempts=(StepAttempt("primary", "skipped", "circuit_open"),))
        assert PROT_BREAKER in fired_protections(Evidence(), [r])

    def test_rejected_responses_are_not_fallback(self):
        assert PROT_FALLBACK not in fired_protections(Evidence(), [StackResponse(rejected=REJECT_ADMISSION)])


@pytest.mark.unit
class TestGateViolationsCount:
    def local(self, intent):
        return StackResponse(text="x", outcome=OUTCOME_DEGRADED, step="local", level=LEVEL_LOCAL, level_name="local", slices={"intent": intent})

    def test_counts_only_local_answers_on_denied_slices(self):
        responses = [
            self.local("faq"),
            self.local("invoice_amounts"),
            self.local("contract_terms"),
            StackResponse(text="x", step="backup", level=1, level_name="alt_model", slices={"intent": "invoice_amounts"}),
            StackResponse(rejected=REJECT_ADMISSION, slices={"intent": "invoice_amounts"}),
        ]
        assert gate_violations(responses, make_gate_report()) == 2

    def test_no_report_no_violations(self):
        assert gate_violations([self.local("invoice_amounts")], None) == 0

    def test_block_decision_makes_every_local_answer_a_violation(self):
        assert gate_violations([self.local("faq"), self.local("order_status")], make_gate_report(DECISION_BLOCK)) == 2


@pytest.mark.unit
class TestSummarizeScenario:
    def test_summary_from_real_run(self):
        settings = parse_stack_config(CONFIG)
        sink = []
        scenario = standard_scenarios()["double_failure"]
        factory = stack_factory(settings, game_day_deps(make_gate_report()), sink=sink)
        run = run_virtual(_run(scenario, factory, settings))
        from app.reliability.chaos import report_for_run

        report = report_for_run(run, slo=settings.slo)
        summary = summarize_scenario(report, run, sink[-1].responses, gate_report=make_gate_report(), slo=settings.slo)
        assert summary.scenario == "double_failure" and summary.verdict == report.verdict
        assert summary.served_share == report.metrics.served_share
        assert summary.p95_s == report.metrics.p95_s
        assert sum(summary.by_step.values()) == len(run.outcomes)
        assert sum(sum(v.values()) for v in summary.by_slice.values()) == len(run.outcomes)
        assert summary.gate_violations == 0
        assert summary.slo_met == (report.metrics.served_share >= settings.slo.objective)
        assert PROT_QUANT_GATE in summary.protections

    def test_refuted_report_lists_failed_checks(self):
        settings = parse_stack_config({"deadline_s": 10, "admission": {"concurrency": 8, "max_waiting": 10000, "deadline_aware": False}, "ladder": {"share": 1.0}, "retry": {"ratio": 1.0, "burst": 1000}})
        sink = []
        scenario = standard_scenarios()["traffic_spike"]
        factory = stack_factory(settings, None, sink=sink)
        run = run_virtual(_run(scenario, factory, settings))
        from app.reliability.chaos import report_for_run

        report = report_for_run(run, slo=settings.slo)
        summary = summarize_scenario(report, run, sink[-1].responses, slo=settings.slo)
        assert summary.verdict == report.verdict
        assert summary.failed_checks == tuple(c.name for c in report.failed_checks)
        assert summary.gate_violations == 0
