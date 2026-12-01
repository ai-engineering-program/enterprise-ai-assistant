from __future__ import annotations

import asyncio
import logging
import random
import time
from collections import Counter
from collections.abc import Awaitable, Callable, Collection, Iterable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol

from app.llm.backend import (
    HEALTH_OK,
    Completion as BackendCompletion,
    GenerationParams,
    HealthStatus,
    ModelInfo,
    StreamChunk,
    Usage as BackendUsage,
)
from app.llm.quant_gate import GateReport, needs_fallback
from app.llm.registry import BackendFactory, BackendSpec, BackendTextProvider, InferenceRegistry
from app.reliability.adaptive_limit import AimdConfig, AimdLimiter
from app.reliability.admission import AdmissionController, AdmissionRejected, ConcurrencyLimit, HoldTimeEstimator
from app.reliability.bulkhead import Bulkhead, BulkheadRejected, CompartmentConfig
from app.reliability.chaos import (
    BACKUP,
    DEFAULT_SLO,
    PRIMARY,
    PROT_ADMISSION,
    PROT_BREAKER,
    PROT_DEADLINE,
    PROT_FALLBACK,
    PROT_RETRY,
    ChaosReport,
    ChaosRun,
    ChaosScenario,
    ChaosTarget,
    Evidence,
    HandlerResult,
    StackEnv,
    StackFactory,
    VERDICT_CONFIRMED,
    report_for_run,
    run_scenario,
    standard_scenarios,
)
from app.reliability.circuit_breaker import (
    BreakerConfig,
    BreakerRegistry,
    CircuitOpenError,
    tracing_listener,
)
from app.reliability.deadline import remaining_s, request_deadline
from app.reliability.degradation import (
    ATTEMPT_SKIPPED,
    ATTEMPT_TIMEOUT,
    KIND_CACHE,
    KIND_MODEL,
    LEVEL_ALT_MODEL,
    LEVEL_LOCAL,
    LEVEL_PRIMARY,
    SKIP_CIRCUIT_OPEN,
    SKIP_NO_TIME,
    DegradationLadder,
    LadderRequest,
    Step,
    StepAttempt,
    cache_step,
    model_step,
    slo_outcome,
    template_step,
)
from app.reliability.degraded_mode import (
    CAP_AGENTS,
    CAP_BATCH,
    CAP_CACHE,
    CAP_LLM,
    MODE_FULL,
    REASON_KILL,
    DegradedModeController,
    signals_from_health,
)
from app.reliability.fallback_quality import AdmissibilityMatrix, make_quality_filter, make_slice_mapper
from app.reliability.faults import Always, Delay, FakeProvider
from app.reliability.retry_policy import (
    CODE_NOT_RETRYABLE,
    ErrorClass,
    GlobalRetryBudget,
    RetryExecutor,
    classify_for_retry,
)
from app.reliability.slo import (
    OUTCOME_DEGRADED,
    OUTCOME_ERROR,
    OUTCOME_OK,
    AvailabilitySLO,
    BudgetTracker,
)
from app.reliability.vtime import ClockFn
from app.routing.retry import RetryPolicy

__all__ = [
    "WORKLOAD_CHAT",
    "WORKLOAD_BATCH",
    "WORKLOAD_AGENTS",
    "WORKLOADS",
    "REJECT_ADMISSION",
    "REJECT_BULKHEAD",
    "REJECT_CAPABILITY",
    "REJECT_INTERNAL",
    "SHED_REASONS",
    "SKIP_QUANT_GATE",
    "SKIP_MODE",
    "SKIP_KILL_SWITCH",
    "PROT_BULKHEAD",
    "PROT_QUANT_GATE",
    "PROT_MODE",
    "PROTECTION_ORDER",
    "SPAN_NAME",
    "ATTR_OUTCOME",
    "ATTR_WORKLOAD",
    "ATTR_STEP",
    "ATTR_LEVEL",
    "ATTR_DEGRADED",
    "ATTR_REJECTED",
    "ATTR_MODE",
    "ATTR_SKIPPED",
    "ATTR_ATTEMPTS",
    "ATTR_ELAPSED_S",
    "ATTR_RETRY_AFTER_S",
    "ATTR_SLICE_PREFIX",
    "DEFAULT_TEMPLATE",
    "GAME_DAY_INTENTS",
    "StackConfigError",
    "AdmissionSettings",
    "RetrySettings",
    "LadderSettings",
    "LocalSettings",
    "StackSettings",
    "StackRequest",
    "StackResponse",
    "StackDeps",
    "TracerLike",
    "parse_stack_config",
    "stack_classify",
    "make_quant_gate_filter",
    "make_capability_filter",
    "make_breaker_peek_filter",
    "response_attributes",
    "GuardedBackend",
    "ReliabilityStack",
    "DepsFactory",
    "stack_factory",
    "FakeInferenceBackend",
    "fake_local_registry",
    "game_day_deps",
    "intent_by_question_number",
    "gate_violations",
    "fired_protections",
    "ScenarioSummary",
    "GameDayReport",
    "summarize_scenario",
    "run_game_day",
    "render_game_day",
]

logger = logging.getLogger(__name__)

WORKLOAD_CHAT = "chat"
WORKLOAD_BATCH = "batch"
WORKLOAD_AGENTS = "agents"
WORKLOADS = (WORKLOAD_CHAT, WORKLOAD_BATCH, WORKLOAD_AGENTS)

# Почему запрос отклонён до ответа (StackResponse.rejected). Первые три — быстрый честный отказ (shed),
# последний — неожиданное исключение внутри стека: пользователь получил ошибку, а не зависший запрос.
REJECT_ADMISSION = "admission"
REJECT_BULKHEAD = "bulkhead"
REJECT_CAPABILITY = "capability"
REJECT_INTERNAL = "internal_error"
SHED_REASONS = frozenset({REJECT_ADMISSION, REJECT_BULKHEAD, REJECT_CAPABILITY})

# Коды пропуска ступени лестницы, которые добавляет стек (остальные — из degradation.py и fallback_quality.py).
SKIP_QUANT_GATE = "quant_gate"
SKIP_MODE = "degraded_mode"
SKIP_KILL_SWITCH = "kill_switch"

# Защиты для отчёта game day (первые пять — из chaos.py).
PROT_BULKHEAD = "bulkhead"
PROT_QUANT_GATE = "quant_gate"
PROT_MODE = "degraded_mode"
PROTECTION_ORDER = (
    PROT_ADMISSION,
    PROT_BULKHEAD,
    PROT_MODE,
    PROT_DEADLINE,
    PROT_RETRY,
    PROT_BREAKER,
    PROT_QUANT_GATE,
    PROT_FALLBACK,
)

# Имена для tracing курса 8 (без жёсткой зависимости: достаточно объекта с методом span).
SPAN_NAME = "reliability.stack.generate"
ATTR_OUTCOME = "reliability.stack.outcome"
ATTR_WORKLOAD = "reliability.stack.workload"
ATTR_STEP = "reliability.stack.step"
ATTR_LEVEL = "reliability.stack.level"
ATTR_DEGRADED = "reliability.stack.degraded"
ATTR_REJECTED = "reliability.stack.rejected"
ATTR_MODE = "reliability.stack.mode"
ATTR_SKIPPED = "reliability.stack.skipped"
ATTR_ATTEMPTS = "reliability.stack.attempts"
ATTR_ELAPSED_S = "reliability.stack.elapsed_s"
ATTR_RETRY_AFTER_S = "reliability.stack.retry_after_s"
ATTR_SLICE_PREFIX = "reliability.stack.slice."

DEFAULT_TEMPLATE = "Сейчас не удаётся ответить автоматически: оператор свяжется с вами."
GAME_DAY_INTENTS = ("faq", "order_status", "invoice_amounts", "contract_terms")

_CAPABILITY_OF_WORKLOAD = {WORKLOAD_BATCH: CAP_BATCH, WORKLOAD_AGENTS: CAP_AGENTS}
_EPS = 1e-9


class StackConfigError(ValueError):
    """Конфигурация стека неверна или стек нельзя собрать из переданных зависимостей."""


# ---------------------------------------------------------------------------
# Настройки и данные (готово)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AdmissionSettings:
    concurrency: int = 8
    max_waiting: int = 0
    expected_service_s: float = 1.0
    deadline_aware: bool = True
    adaptive: AimdConfig | None = None


@dataclass(frozen=True)
class RetrySettings:
    max_attempts: int = 3
    ratio: float = 0.1
    burst: float = 3.0
    attempt_timeout_s: float | None = None


@dataclass(frozen=True)
class LadderSettings:
    share: float = 0.5
    reserve_s: float = 0.0
    template: str = DEFAULT_TEMPLATE


@dataclass(frozen=True)
class LocalSettings:
    model: str
    quantized: bool = True
    max_tokens: int | None = None
    cap_s: float | None = None


@dataclass(frozen=True)
class StackSettings:
    deadline_s: float = 10.0
    admission: AdmissionSettings = field(default_factory=AdmissionSettings)
    bulkheads: tuple[CompartmentConfig, ...] = ()
    retry: RetrySettings = field(default_factory=RetrySettings)
    breaker: BreakerConfig = field(default_factory=BreakerConfig)
    ladder: LadderSettings = field(default_factory=LadderSettings)
    providers: tuple[str, ...] = (PRIMARY, BACKUP)
    local: LocalSettings | None = None
    slo: AvailabilitySLO = field(default_factory=lambda: AvailabilitySLO("stack", 0.95, period_s=3600.0))


@dataclass(frozen=True)
class StackRequest:
    prompt: str
    workload: str = WORKLOAD_CHAT
    request_class: str = "simple"
    personal_data: bool = False
    tenant: str = ""
    acl_scopes: tuple[str, ...] = ()


@dataclass(frozen=True)
class StackResponse:
    text: str = ""
    outcome: str = OUTCOME_ERROR
    workload: str = WORKLOAD_CHAT
    step: str = ""
    level: int | None = None
    level_name: str = ""
    degraded: bool = False
    notice: str = ""
    rejected: str = ""
    retry_after_s: float | None = None
    mode: str = MODE_FULL
    elapsed_s: float = 0.0
    attempts: tuple[StepAttempt, ...] = ()
    slices: Mapping[str, str] = field(default_factory=dict)

    @property
    def shed(self) -> bool:
        return self.rejected in SHED_REASONS

    @property
    def served(self) -> bool:
        return not self.rejected and self.outcome in (OUTCOME_OK, OUTCOME_DEGRADED)

    @property
    def skipped(self) -> dict[str, str]:
        return {a.step: a.code for a in self.attempts if a.outcome == ATTEMPT_SKIPPED}


class TracerLike(Protocol):
    """Минимум от Tracer курса 8 (app/observability/tracing.py): контекстный менеджер span с атрибутами."""

    def span(self, name: str, *, kind: str = ..., attributes: Mapping[str, Any] | None = ...) -> AbstractContextManager[Any]: ...


SliceMapper = Callable[[LadderRequest], Mapping[str, str]]


@dataclass
class StackDeps:
    registry: InferenceRegistry | None = None
    gate_report: GateReport | None = None
    matrix: AdmissibilityMatrix | None = None
    slice_of: SliceMapper | None = None
    controller: DegradedModeController | None = None
    cache: Any = None
    cache_context: Callable[[LadderRequest], Any] | None = None
    tracer: TracerLike | None = None
    templates: Mapping[str, str] = field(default_factory=dict)


class GuardedBackend:
    """Вызов бэкенда под защитой: повторы снаружи, circuit breaker и таймаут попытки внутри."""

    def __init__(
        self,
        provider: Any,
        breaker: Any,
        executor: RetryExecutor,
        *,
        attempt_timeout_s: float | None = None,
    ) -> None:
        self._provider = provider
        self._breaker = breaker
        self._executor = executor
        self._attempt_timeout_s = attempt_timeout_s

    async def generate(self, prompt: str, *, max_tokens: int | None = None) -> Any:
        async def attempt() -> Any:
            return await self._breaker.acall(
                lambda: self._provider.generate(prompt, max_tokens=max_tokens),
                timeout_s=self._attempt_timeout_s,
            )

        return await self._executor.call(attempt)


# ---------------------------------------------------------------------------
# Задание 1: конфигурация и «кирпичи» стека
# ---------------------------------------------------------------------------

_TOP_KEYS = frozenset({"deadline_s", "admission", "bulkheads", "retry", "breaker", "ladder", "providers", "local", "slo"})


def _section(raw: Mapping[str, Any], key: str, allowed: Collection[str]) -> dict[str, Any]:
    value = raw.get(key)
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise StackConfigError(f"{key}: ожидался словарь")
    unknown = sorted(set(value) - set(allowed))
    if unknown:
        raise StackConfigError(f"{key}: неизвестные ключи {unknown}")
    return dict(value)


def _build(section: str, factory: Callable[..., Any], values: Mapping[str, Any]) -> Any:
    try:
        return factory(**values)
    except StackConfigError:
        raise
    except (TypeError, ValueError) as exc:
        raise StackConfigError(f"{section}: {exc}") from exc


def parse_stack_config(raw: Mapping[str, Any] | str | Path) -> StackSettings:
    # TODO: raw — словарь, строка YAML (yaml.safe_load) или Path к YAML-файлу; всё остальное (и результат разбора,
    #       если это не словарь) -> StackConfigError
    # TODO: неизвестные ключи -> StackConfigError с именем ключа (для вложенных — с именем секции; готовые _section и _build помогут).
    #       Верхний уровень: deadline_s, admission, bulkheads, retry, breaker, ladder, providers, local, slo.
    #       admission: concurrency, max_waiting, expected_service_s, deadline_aware, adaptive (словарь для AimdConfig;
    #       его initial по умолчанию равен admission.concurrency). retry: max_attempts, ratio, burst, attempt_timeout_s.
    #       breaker: поля BreakerConfig. ladder: share, reserve_s, template. local: model, quantized, max_tokens, cap_s.
    #       slo: objective (по умолчанию 0.95), period_s (3600). bulkheads: {класс нагрузки из WORKLOADS: {limit,
    #       max_waiting, wait_timeout_s}} -> по одному CompartmentConfig(name=класс, ...) на класс
    # TODO: отсутствующие секции и ключи берутся из значений по умолчанию датаклассов настроек; входной словарь не менять
    # TODO: проверки (всё -> StackConfigError): deadline_s — положительное конечное число (не bool, не строка);
    #       admission.concurrency >= 1, max_waiting >= 0, expected_service_s > 0; retry.max_attempts >= 1,
    #       ratio в [0, 1], burst >= 1, attempt_timeout_s (если задан) в (0, deadline_s): попытка не может быть дольше запроса;
    #       ladder.share в (0, 1], reserve_s >= 0, template непустой; providers — непустой список уникальных непустых строк
    #       (по умолчанию (PRIMARY, BACKUP)); local.model — непустая строка
    # TODO: ValueError/TypeError из конструкторов секций (BreakerConfig, AimdConfig, CompartmentConfig, AvailabilitySLO)
    #       превращать в StackConfigError с названием секции, например "bulkheads.chat: ..."
    # TODO: SLO — AvailabilitySLO("stack", objective, period_s=...); вернуть StackSettings(...)
    ...


def stack_classify(error: BaseException) -> ErrorClass:
    # TODO: CircuitOpenError, AdmissionRejected и BulkheadRejected — не повторять: ErrorClass(False, CODE_NOT_RETRYABLE)
    #       (разомкнутый breaker ответит так же через миллисекунду, а попытка спишет бюджет повторов)
    # TODO: всё остальное — classify_for_retry(error)
    ...


def make_quant_gate_filter(
    report: GateReport, slice_of: SliceMapper, gated_steps: Collection[str]
) -> Callable[[Step, LadderRequest], str | None]:
    # TODO: вернуть фильтр check(step, request) для DegradationLadder (параметр filters или add_filter):
    #       ступень не из gated_steps -> None; иначе SKIP_QUANT_GATE, если needs_fallback(report, slice_of(request)), и None в
    #       остальных случаях. Исключение slice_of НЕ ловить: лестница превратит сбой фильтра в пропуск ступени
    #       (код filter_error) — так при неизвестных срезах локальная модель остаётся закрытой (fail closed)
    ...


def make_capability_filter(
    controller: DegradedModeController,
    targets: Mapping[str, tuple[str | None, str | None]],
) -> Callable[[Step, LadderRequest], str | None]:
    # TODO: вернуть фильтр check(step, request): KIND_MODEL проверяется возможностью CAP_LLM, KIND_CACHE — CAP_CACHE,
    #       остальные виды (шаблон) не фильтруются -> None
    # TODO: controller.check(capability, tenant=request.tenant or None, model=..., provider=...): provider и model берутся
    #       из targets[step.name] (нет записи — (None, None))
    # TODO: allowed -> None; запрет kill switch (decision.reason == REASON_KILL) -> SKIP_KILL_SWITCH; запрет режимом -> SKIP_MODE
    ...


def make_breaker_peek_filter(
    breakers: BreakerRegistry, keys: Mapping[str, str]
) -> Callable[[Step, LadderRequest], str | None]:
    def check(step: Step, request: LadderRequest) -> str | None:
        key = keys.get(step.name)
        if key is not None and breakers.get(key).peek() is False:
            return SKIP_CIRCUIT_OPEN
        return None

    return check


def response_attributes(response: StackResponse) -> dict[str, Any]:
    # TODO: словарь атрибутов span (только str / int / float / bool):
    #       ATTR_OUTCOME, ATTR_WORKLOAD, ATTR_MODE, ATTR_STEP, ATTR_LEVEL (имя уровня), ATTR_DEGRADED, ATTR_REJECTED ("" если нет),
    #       ATTR_ATTEMPTS (число попыток ступеней), ATTR_SKIPPED — "ступень:код" через запятую в порядке попыток,
    #       ATTR_ELAPSED_S — round(..., 4)
    # TODO: ATTR_RETRY_AFTER_S — только если retry_after_s задан
    # TODO: по атрибуту на каждый срез запроса: ATTR_SLICE_PREFIX + имя измерения -> значение
    ...


# ---------------------------------------------------------------------------
# Задание 2: сборка стека, фабрика для chaos и game day
# ---------------------------------------------------------------------------


class ReliabilityStack:
    def __init__(
        self,
        settings: StackSettings,
        providers: Mapping[str, Any],
        deps: StackDeps | None = None,
        *,
        clock: ClockFn = time.monotonic,
        rng: random.Random | None = None,
    ) -> None:
        # TODO: собрать слои по settings; провайдеры — providers[имя] для имён из settings.providers (нет -> StackConfigError).
        # Атрибуты, на которые опираются готовые методы и тесты (имена обязательны):
        #   settings, deps, gate_report (= deps.gate_report), responses: list[StackResponse], observability_errors: int = 0,
        #   _clock, _rng (по умолчанию random.Random(0)), _tracer (= deps.tracer), _slice_of (= deps.slice_of или
        #   make_slice_mapper()), _skips: Counter[str] — счётчик кодов пропуска ступеней и таймаутов,
        #   breakers: BreakerRegistry (clock, rng=self._rng.random; есть tracer -> add_listener(tracing_listener(tracer))),
        #   budgets и executors: dict по имени (их наполняет готовый _guard), ladder, admission, limiter (AimdLimiter | None),
        #   bulkhead (Bulkhead | None), tracker (BudgetTracker(settings.slo, clock)), controller (deps.controller или
        #   DegradedModeController(clock=clock)).
        # TODO: облачные ступени: для каждого имени guarded = self._guard(имя, имя, providers[имя]) и
        #       model_step(guarded, name=имя, level=LEVEL_PRIMARY у первого и LEVEL_ALT_MODEL у остальных);
        #       targets[имя] = (имя, None) для фильтра возможностей, ключ breaker = имя провайдера
        # TODO: settings.local: нужен deps.registry (иначе StackConfigError), а для quantized — ещё и deps.gate_report
        #       (иначе StackConfigError: квантованная модель без eval-гейта не допускается); реестр не знает модели -> StackConfigError.
        #       Ступень: spec = registry.candidates(model)[0]; base = registry.local_step(model, max_tokens=..., cap_s=...);
        #       провайдер = BackendTextProvider(registry.backend(spec.name)); guarded = self._guard(base.name, spec.breaker_key, провайдер);
        #       ступень с тем же именем и уровнем, но run из model_step(guarded, ...): dataclasses.replace(base, run=...);
        #       targets[base.name] = (spec.name, spec.model); для quantized имя ступени попадает в gated
        # TODO: deps.cache -> cache_step(deps.cache, deps.cache_context) (нет cache_context -> StackConfigError); в конце
        #       template_step(dict(deps.templates), settings.ladder.template). Порядок: облако, локальная, кэш, шаблон
        # TODO: фильтры лестницы по порядку: make_capability_filter(controller, targets); make_quant_gate_filter(...) для gated;
        #       make_quality_filter(deps.matrix, self._slice_of), если есть матрица; registry.health_filter(), если есть реестр;
        #       make_breaker_peek_filter(self.breakers, ключи breaker по именам ступеней)
        # TODO: DegradationLadder(steps, filters=..., clock=clock, share=settings.ladder.share, reserve_s=settings.ladder.reserve_s)
        # TODO: admission: AdmissionController(limit, max_waiting=..., estimator=HoldTimeEstimator(initial_s=expected_service_s),
        #       min_service_s=expected_service_s, clock=clock); при admission.adaptive — ConcurrencyLimit(initial, minimum, maximum),
        #       AimdLimiter(cfg, limit=limit) и limiter.attach(admission)
        # TODO: bulkhead = Bulkhead(settings.bulkheads, clock=clock), если отсеки заданы
        ...

    def _guard(self, name: str, key: str, provider: Any) -> GuardedBackend:
        retry = self.settings.retry
        budget = GlobalRetryBudget(retry.ratio, retry.burst, clock=self._clock, initial=retry.burst)
        executor = RetryExecutor(
            budget,
            policy=RetryPolicy(max_attempts=retry.max_attempts),
            owner=f"retry:{name}",
            rng=self._rng.random,
            classify=stack_classify,
        )
        self.budgets[name] = budget
        self.executors[name] = executor
        return GuardedBackend(provider, self.breakers.get(key), executor, attempt_timeout_s=retry.attempt_timeout_s)

    # --- запрос ---------------------------------------------------------------

    async def generate(self, request: StackRequest) -> StackResponse:
        # TODO: неизвестный класс нагрузки (не из WORKLOADS) -> ValueError; есть bulkhead, но нет отсека для класса -> StackConfigError
        #       (оба — до любой работы: это ошибка программиста, а не отказ пользователю)
        # TODO: started = self._clock(); LadderRequest(prompt, request_class, personal_data, tenant, acl_scopes)
        # TODO: response = await self._run(...); любое Exception внутри -> залогировать и вернуть
        #       StackResponse(rejected=REJECT_INTERNAL, notice=имя типа исключения): запрос не падает, SLO его считает
        # TODO: дополнить ответ dataclasses.replace: workload, mode=self.controller.mode, elapsed_s, slices=self._slices(ladder_request)
        # TODO: self._record(response) (SLO, счётчики, tracing) и вернуть ответ
        ...

    async def _run(self, request: StackRequest, ladder_request: LadderRequest) -> StackResponse:
        # TODO: класс нагрузки batch / agents требует возможность CAP_BATCH / CAP_AGENTS (_CAPABILITY_OF_WORKLOAD):
        #       controller.check(capability, tenant=request.tenant or None); запрещено -> StackResponse(rejected=REJECT_CAPABILITY,
        #       notice=decision.notice), до очереди и провайдеров дело не доходит
        # TODO: with request_deadline(settings.deadline_s, clock=self._clock): сначала срок, потом допуск (очередь тоже тратит срок):
        #       async with self.admission.slot(use_context=settings.admission.deadline_aware): _generate_in_compartment(...)
        # TODO: AdmissionRejected -> StackResponse(rejected=REJECT_ADMISSION, retry_after_s=float(rejected.retry_after_s));
        #       BulkheadRejected -> StackResponse(rejected=REJECT_BULKHEAD, notice=rejected.reason). Исход отказа по умолчанию — ошибка
        ...

    async def _generate_in_compartment(self, request: StackRequest, ladder_request: LadderRequest) -> StackResponse:
        # TODO: call() вызывает self.ladder.answer(ladder_request) и собирает StackResponse: text, outcome=slo_outcome(answer),
        #       step, level, level_name, degraded, notice, attempts
        # TODO: нет bulkhead -> await call(); иначе await self.bulkhead.run(request.workload, call, max_wait_s=remaining_s()):
        #       ожидание отсека не должно быть длиннее остатка срока запроса
        ...

    def _slices(self, request: LadderRequest) -> dict[str, str]:
        try:
            return dict(self._slice_of(request))
        except Exception:
            logger.exception("не удалось определить срезы запроса")
            return {}

    def _record(self, response: StackResponse) -> None:
        self.responses.append(response)
        self.tracker.record(response.outcome)
        for attempt in response.attempts:
            if attempt.outcome == ATTEMPT_SKIPPED:
                self._skips[attempt.code] += 1
            elif attempt.outcome == ATTEMPT_TIMEOUT:
                self._skips[ATTEMPT_TIMEOUT] += 1
        if self._tracer is None:
            return
        try:
            with self._tracer.span(SPAN_NAME, kind="other", attributes=response_attributes(response)):
                pass
        except Exception:
            self.observability_errors += 1
            logger.exception("не удалось записать span стека")

    # --- режим, учёт, интеграция с chaos -----------------------------------------

    def refresh_mode(self) -> str:
        # TODO: verdict = self.tracker.evaluate(); signals_from_health(self.breakers, verdict) -> self.controller.evaluate(...);
        #       вернуть имя режима
        ...

    async def handle(self, prompt: str) -> HandlerResult:
        response = await self.generate(StackRequest(prompt))
        return HandlerResult(response.outcome, response.step or f"shed:{response.rejected}", shed=response.shed)

    def evidence(self) -> Evidence:
        # TODO: Evidence для chaos: breaker_opens = {ключ: snap["opened_total"]} из self.breakers.snapshot();
        #       no_time_skips — self._skips[SKIP_NO_TIME]; retry_calls / retry_attempts — суммы executor.stats.calls / .attempts;
        #       retries_denied — сумма budget.denied; saturated — admission.stats(): queued > 0 или rejected_total > 0
        ...

    def as_target(self) -> ChaosTarget:
        return ChaosTarget(self.handle, self.evidence)


DepsFactory = Callable[[StackEnv], StackDeps]


def stack_factory(
    settings: StackSettings,
    deps_for: DepsFactory | None = None,
    *,
    sink: list[ReliabilityStack] | None = None,
) -> StackFactory:
    # TODO: вернуть factory(env) -> ChaosTarget: deps = deps_for(env) (или пустой StackDeps()), стек
    #       ReliabilityStack(settings, env.providers, deps, clock=env.clock, rng=env.rng), добавить его в sink (если передан),
    #       вернуть stack.as_target(). Часы и случайность берутся только из env: тогда прогон детерминирован
    ...


# --- локальный бэкенд-заглушка и зависимости для game day (готово) ---------------


class FakeInferenceBackend:
    """Адаптер FakeProvider к протоколу InferenceBackend из app/llm/backend.py (урок 6.1)."""

    def __init__(self, provider: FakeProvider, *, name: str = "local-gpu", quantization: str | None = "q4_k_m") -> None:
        self._provider = provider
        self.name = name
        self.model = provider.model
        self._quantization = quantization

    async def generate(self, prompt: Any, *, params: GenerationParams | None = None) -> BackendCompletion:
        max_tokens = params.max_tokens if params is not None else None
        text_prompt = prompt if isinstance(prompt, str) else " ".join(m.content for m in prompt)
        done = await self._provider.generate(text_prompt, max_tokens=max_tokens)
        usage = BackendUsage(done.usage.prompt_tokens, done.usage.completion_tokens)
        return BackendCompletion(done.text, usage, self.model, done.finish_reason, self.name)

    async def stream(self, prompt: Any, *, params: GenerationParams | None = None):
        completion = await self.generate(prompt, params=params)
        yield StreamChunk(completion.text, "stop", completion.usage)

    async def health(self) -> HealthStatus:
        return HealthStatus(HEALTH_OK, model_loaded=True)

    async def describe(self) -> ModelInfo:
        return ModelInfo(self.model, backend=self.name, local=True, quantization=self._quantization)

    async def aclose(self) -> None:
        return None


def fake_local_registry(
    env: StackEnv,
    *,
    model: str = "small-local",
    name: str = "local-gpu",
    latency_s: float = 0.4,
    classes: Sequence[str] | None = None,
    personal_data_ok: bool = True,
    response: str = "Ответ локальной модели: уточните номер заказа",
) -> InferenceRegistry:
    provider = FakeProvider(Always(Delay(latency_s)), name=name, model=model, clock=env.clock, response=response)

    def factory(spec: BackendSpec, *, transport: Any = None) -> FakeInferenceBackend:
        return FakeInferenceBackend(provider, name=spec.name)

    entry: dict[str, Any] = {"kind": "fake", "model": model, "personal_data_ok": personal_data_ok}
    if classes is not None:
        entry["classes"] = list(classes)
    return InferenceRegistry.from_config(
        {"backends": {name: entry}}, factories={"fake": factory}, clock=env.clock
    )


def intent_by_question_number(prompt: str) -> str | None:
    tail = prompt.rsplit(" ", 1)[-1]
    return GAME_DAY_INTENTS[int(tail) % len(GAME_DAY_INTENTS)] if tail.isdigit() else None


def game_day_deps(
    gate_report: GateReport,
    *,
    matrix: AdmissibilityMatrix | None = None,
    tracer: TracerLike | None = None,
    local_latency_s: float = 0.4,
) -> DepsFactory:
    slice_of = make_slice_mapper(intent_by_question_number, risk_by_intent={"invoice_amounts": "high"})

    def deps_for(env: StackEnv) -> StackDeps:
        return StackDeps(
            registry=fake_local_registry(env, latency_s=local_latency_s),
            gate_report=gate_report,
            matrix=matrix,
            slice_of=slice_of,
            tracer=tracer,
        )

    return deps_for


# --- отчёт game day -----------------------------------------------------------


@dataclass(frozen=True)
class ScenarioSummary:
    scenario: str
    verdict: str
    served_share: float
    ok_share: float
    degraded_share: float
    shed_share: float
    p95_s: float
    amplification: float
    budget_consumed: float
    slo_met: bool
    protections: tuple[str, ...]
    by_step: Mapping[str, int]
    by_slice: Mapping[str, Mapping[str, int]]
    gate_violations: int
    failed_checks: tuple[str, ...]
    findings: tuple[str, ...]


@dataclass(frozen=True)
class GameDayReport:
    slo: AvailabilitySLO
    scenarios: tuple[ScenarioSummary, ...]

    @property
    def confirmed(self) -> bool:
        return all(s.verdict == VERDICT_CONFIRMED for s in self.scenarios)

    @property
    def gate_violations(self) -> int:
        return sum(s.gate_violations for s in self.scenarios)

    @property
    def passed(self) -> bool:
        return bool(self.scenarios) and self.confirmed and self.gate_violations == 0

    def get(self, scenario: str) -> ScenarioSummary:
        for item in self.scenarios:
            if item.scenario == scenario:
                return item
        raise KeyError(scenario)


def gate_violations(responses: Sequence[StackResponse], gate_report: GateReport | None) -> int:
    # TODO: report is None -> 0
    # TODO: считать ответы, которые не были отказами, обслужены локальной ступенью (level == LEVEL_LOCAL) и для срезов
    #       которых needs_fallback(report, ответ.slices) — True. Это число должно быть нулём: стек не пускает локальную модель на закрытые срезы
    ...


def fired_protections(evidence: Evidence, responses: Sequence[StackResponse]) -> tuple[str, ...]:
    # TODO: вернуть кортеж имён сработавших защит в порядке PROTECTION_ORDER, без повторов:
    #       PROT_ADMISSION — были отказы REJECT_ADMISSION; PROT_BULKHEAD — REJECT_BULKHEAD;
    #       PROT_MODE — REJECT_CAPABILITY или пропуск ступени с кодом SKIP_MODE / SKIP_KILL_SWITCH;
    #       PROT_DEADLINE — попытка ступени с исходом ATTEMPT_TIMEOUT или пропуск SKIP_NO_TIME;
    #       PROT_RETRY — evidence.retry_attempts > evidence.retry_calls; PROT_BREAKER — какой-то breaker размыкался
    #       (evidence.breaker_opens) или была ступень, пропущенная с кодом SKIP_CIRCUIT_OPEN;
    #       PROT_QUANT_GATE — пропуск с кодом SKIP_QUANT_GATE; PROT_FALLBACK — был не отказ-ответ с level > 0
    # Коды пропусков бери из StackResponse.skipped (ступень -> код)
    ...


def summarize_scenario(
    report: ChaosReport,
    run: ChaosRun,
    responses: Sequence[StackResponse],
    *,
    gate_report: GateReport | None = None,
    slo: AvailabilitySLO = DEFAULT_SLO,
    dimension: str = "intent",
) -> ScenarioSummary:
    # TODO: собрать ScenarioSummary из report.metrics (доли, p95_s, amplification, budget_consumed), verdict и report.scenario
    # TODO: slo_met = served_share >= slo.objective (с допуском _EPS); protections = fired_protections(run.evidence, responses)
    # TODO: by_step — Counter по r.step, а у отказов "shed:<причина>"; by_slice — по значению среза dimension (нет -> "unknown")
    #       счётчики r.level_name, у отказов "shed"; словари отсортировать по ключу среза
    # TODO: gate_violations(responses, gate_report); failed_checks — имена report.failed_checks;
    #       findings — "защита:причина" для report.findings
    ...


async def run_game_day(
    settings: StackSettings,
    deps_for: DepsFactory | None = None,
    *,
    scenarios: Mapping[str, ChaosScenario] | None = None,
    seed: int = 0,
    dimension: str = "intent",
) -> GameDayReport:
    # TODO: сценарии — scenarios или standard_scenarios(); для каждого, по порядку: новый sink и stack_factory(settings, deps_for, sink=sink),
    #       run = await run_scenario(scenario, factory, slo=settings.slo, seed=seed), report = report_for_run(run, slo=settings.slo);
    #       стек этого прогона — sink[-1]; summarize_scenario(report, run, stack.responses, gate_report=stack.gate_report,
    #       slo=settings.slo, dimension=dimension)
    # TODO: вернуть GameDayReport(settings.slo, tuple(сводок)). Сценарии идут по очереди, не параллельно: у каждого свои часы
    ...


def render_game_day(report: GameDayReport) -> str:
    head = "ПРОЙДЕН" if report.passed else "НЕ ПРОЙДЕН"
    lines = [f"Game day [{head}]: SLO {report.slo.objective:.1%}, сценариев {len(report.scenarios)}"]
    for s in report.scenarios:
        word = "OK" if s.verdict == "confirmed" else "FAIL"
        slo_mark = "SLO ok" if s.slo_met else "SLO нарушен"
        lines.append(
            f"  {word} {s.scenario}: served {s.served_share:.1%}, degraded {s.degraded_share:.1%}, "
            f"shed {s.shed_share:.1%}, p95 {s.p95_s:.2f} с, x{s.amplification:.2f} вызовов, {slo_mark}"
        )
        lines.append(f"     защиты: {', '.join(s.protections) or 'не срабатывали'}")
        if s.gate_violations:
            lines.append(f"     НАРУШЕНИЕ eval-гейта: {s.gate_violations} ответов локальной модели на закрытых срезах")
        for check in s.failed_checks:
            lines.append(f"     не выполнен критерий: {check}")
    return "\n".join(lines)
