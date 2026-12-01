from __future__ import annotations

import asyncio
import math
import random
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from app.reliability.admission import AdmissionController, AdmissionRejected, HoldTimeEstimator
from app.reliability.circuit_breaker import BreakerConfig, BreakerRegistry, CircuitOpenError
from app.reliability.deadline import request_deadline
from app.reliability.degradation import (
    ATTEMPT_SKIPPED,
    SKIP_NO_TIME,
    DegradationLadder,
    LadderRequest,
    model_step,
    slo_outcome,
    template_step,
    LEVEL_ALT_MODEL,
    LEVEL_PRIMARY,
)
from app.reliability.faults import (
    OUTCOME_CANCELLED,
    OUTCOME_CUT,
    OUTCOME_ERROR as CALL_ERROR,
    OUTCOME_OK as CALL_OK,
    ByProbability,
    ByTime,
    Delay,
    FakeProvider,
    StreamCut,
    rate_limited,
    unavailable,
)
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
from app.reliability.vtime import ClockFn, ManualClock, now
from app.routing.retry import RetryPolicy

__all__ = [
    "VERDICT_CONFIRMED",
    "VERDICT_REFUTED",
    "CHECK_SERVED",
    "CHECK_ADMITTED_SERVED",
    "CHECK_OK",
    "CHECK_DEGRADED",
    "CHECK_SHED",
    "CHECK_P95",
    "CHECK_AMPLIFICATION",
    "CHECK_CALLS",
    "CHECK_BUDGET",
    "PROT_DEADLINE",
    "PROT_RETRY",
    "PROT_BREAKER",
    "PROT_FALLBACK",
    "PROT_ADMISSION",
    "CAUSE_NO_TIME",
    "CAUSE_NOT_OPENED",
    "CAUSE_AMPLIFICATION",
    "CAUSE_NO_SHEDDING",
    "CAUSE_OVER_SHEDDING",
    "PRIMARY",
    "BACKUP",
    "MIN_DIAGNOSE_CALLS",
    "BAD_SHARE_THRESHOLD",
    "DEFAULT_SLO",
    "Criteria",
    "Hypothesis",
    "BlastRadius",
    "ChaosScenario",
    "HandlerResult",
    "ProviderEvidence",
    "Evidence",
    "StackEnv",
    "ChaosTarget",
    "StackFactory",
    "RequestOutcome",
    "Metrics",
    "CheckResult",
    "Finding",
    "ChaosReport",
    "ChaosRun",
    "StackConfig",
    "NAIVE_CONFIG",
    "HARDENED_CONFIG",
    "steady_arrivals",
    "burst_arrivals",
    "merge_arrivals",
    "percentile",
    "summarize",
    "evaluate",
    "diagnose",
    "build_report",
    "render_report",
    "abort_reason",
    "GuardedProvider",
    "build_reference_stack",
    "reference_factory",
    "run_scenario",
    "report_for_run",
    "run_chaos",
    "standard_scenarios",
]

VERDICT_CONFIRMED = "confirmed"
VERDICT_REFUTED = "refuted"

CHECK_SERVED = "served_share"
CHECK_ADMITTED_SERVED = "admitted_served_share"
CHECK_OK = "ok_share"
CHECK_DEGRADED = "degraded_share"
CHECK_SHED = "shed_share"
CHECK_P95 = "p95_s"
CHECK_AMPLIFICATION = "amplification"
CHECK_CALLS = "provider_calls"
CHECK_BUDGET = "budget_consumed"

PROT_DEADLINE = "deadline"
PROT_RETRY = "retry"
PROT_BREAKER = "breaker"
PROT_FALLBACK = "fallback"
PROT_ADMISSION = "admission"

CAUSE_NO_TIME = "fallback_no_time"
CAUSE_NOT_OPENED = "breaker_not_opened"
CAUSE_AMPLIFICATION = "retry_amplification"
CAUSE_NO_SHEDDING = "no_shedding"
CAUSE_OVER_SHEDDING = "over_shedding"

PRIMARY = "primary"
BACKUP = "backup"

MIN_DIAGNOSE_CALLS = 20
BAD_SHARE_THRESHOLD = 0.5

DEFAULT_SLO = AvailabilitySLO("chaos", 0.95, period_s=3600.0)

_EPS = 1e-9


# ---------------------------------------------------------------------------
# Описание эксперимента (готово)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Criteria:
    min_served_share: float | None = None
    min_admitted_served_share: float | None = None
    min_ok_share: float | None = None
    max_degraded_share: float | None = None
    max_shed_share: float | None = None
    max_p95_s: float | None = None
    max_amplification: float | None = None
    max_provider_calls: int | None = None
    max_budget_consumed: float | None = None

    def __post_init__(self) -> None:
        values = [v for v in self.__dict__.values() if v is not None]
        if not values:
            raise ValueError("критерии не заданы: гипотеза без проверяемого условия")
        for name in (
            "min_served_share",
            "min_admitted_served_share",
            "min_ok_share",
            "max_degraded_share",
            "max_shed_share",
        ):
            value = getattr(self, name)
            if value is not None and not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} должна быть долей в [0, 1]")
        for name in ("max_p95_s", "max_amplification", "max_provider_calls", "max_budget_consumed"):
            value = getattr(self, name)
            if value is not None and (math.isnan(value) or value < 0):
                raise ValueError(f"{name} не может быть отрицательным")


@dataclass(frozen=True)
class Hypothesis:
    statement: str
    criteria: Criteria
    expects: tuple[str, ...] = ()


@dataclass(frozen=True)
class BlastRadius:
    max_requests: int | None = None
    abort_error_share: float | None = None
    min_samples: int = 20

    def __post_init__(self) -> None:
        if self.max_requests is not None and self.max_requests < 1:
            raise ValueError("max_requests")
        if self.abort_error_share is not None and not 0.0 < self.abort_error_share <= 1.0:
            raise ValueError("abort_error_share")
        if self.min_samples < 1:
            raise ValueError("min_samples")


@dataclass(frozen=True)
class ChaosScenario:
    name: str
    title: str
    hypothesis: Hypothesis
    faults: Mapping[str, Any]
    arrivals: tuple[float, ...]
    providers: tuple[str, ...] = (PRIMARY, BACKUP)
    blast_radius: BlastRadius = field(default_factory=BlastRadius)
    slow_call_s: float = 2.0

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("name")
        if not self.arrivals:
            raise ValueError("нет запросов")
        if any(b < a for a, b in zip(self.arrivals, self.arrivals[1:])) or self.arrivals[0] < 0:
            raise ValueError("arrivals должны быть неубывающими и неотрицательными")
        unknown = set(self.faults) - set(self.providers)
        if unknown:
            raise ValueError(f"неизвестные провайдеры в faults: {sorted(unknown)}")


def steady_arrivals(rate_rps: float, duration_s: float, start_s: float = 0.0) -> tuple[float, ...]:
    if rate_rps <= 0 or duration_s <= 0 or start_s < 0:
        raise ValueError("rate_rps, duration_s > 0 и start_s >= 0")
    count = int(round(rate_rps * duration_s))
    return tuple(start_s + i / rate_rps for i in range(count))


def burst_arrivals(count: int, at_s: float, spread_s: float = 0.0) -> tuple[float, ...]:
    if count < 1 or at_s < 0 or spread_s < 0:
        raise ValueError("count >= 1, at_s >= 0, spread_s >= 0")
    if count == 1:
        return (at_s,)
    return tuple(at_s + spread_s * i / (count - 1) for i in range(count))


def merge_arrivals(*parts: Sequence[float]) -> tuple[float, ...]:
    return tuple(sorted(t for part in parts for t in part))


# ---------------------------------------------------------------------------
# Контракт между сценарием и стеком (готово)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HandlerResult:
    outcome: str
    detail: str = ""
    shed: bool = False


@dataclass(frozen=True)
class ProviderEvidence:
    calls: int = 0
    errors: int = 0
    cancelled: int = 0
    slow: int = 0
    rate_limited: int = 0

    @property
    def bad_calls(self) -> int:
        return self.errors + self.cancelled + self.slow

    @property
    def bad_share(self) -> float:
        return self.bad_calls / self.calls if self.calls else 0.0


@dataclass(frozen=True)
class Evidence:
    providers: Mapping[str, ProviderEvidence] = field(default_factory=dict)
    breaker_opens: Mapping[str, int] = field(default_factory=dict)
    no_time_skips: int = 0
    retry_calls: int = 0
    retry_attempts: int = 0
    retries_denied: int = 0
    saturated: bool = False
    shed: int = 0


@dataclass(frozen=True)
class StackEnv:
    providers: Mapping[str, FakeProvider]
    clock: ClockFn
    rng: random.Random
    seed: int = 0


Handler = Callable[[str], Awaitable[HandlerResult]]


def _no_evidence() -> Evidence:
    return Evidence()


@dataclass(frozen=True)
class ChaosTarget:
    handle: Handler
    evidence: Callable[[], Evidence] = _no_evidence


StackFactory = Callable[[StackEnv], ChaosTarget]


@dataclass(frozen=True)
class RequestOutcome:
    index: int
    arrival_s: float
    latency_s: float
    outcome: str
    detail: str = ""
    shed: bool = False


@dataclass(frozen=True)
class Metrics:
    total: int
    admitted: int
    served: int
    ok: int
    degraded: int
    shed: int
    served_share: float
    admitted_served_share: float
    ok_share: float
    degraded_share: float
    shed_share: float
    p95_s: float
    max_latency_s: float
    provider_calls: int
    amplification: float
    budget_consumed: float


@dataclass(frozen=True)
class CheckResult:
    name: str
    op: str
    limit: float
    actual: float
    passed: bool


@dataclass(frozen=True)
class Finding:
    protection: str
    cause: str
    subject: str
    message: str


@dataclass(frozen=True)
class ChaosReport:
    scenario: str
    statement: str
    verdict: str
    metrics: Metrics
    checks: tuple[CheckResult, ...]
    findings: tuple[Finding, ...] = ()
    aborted: bool = False

    @property
    def confirmed(self) -> bool:
        return self.verdict == VERDICT_CONFIRMED

    @property
    def failed_checks(self) -> tuple[CheckResult, ...]:
        return tuple(c for c in self.checks if not c.passed)


@dataclass(frozen=True)
class ChaosRun:
    scenario: ChaosScenario
    outcomes: tuple[RequestOutcome, ...]
    provider_calls: int
    evidence: Evidence
    aborted: bool = False
    abort_cause: str = ""
    duration_s: float = 0.0


# ---------------------------------------------------------------------------
# Задание 1: измерения, проверка критериев, диагноз, отчёт
# ---------------------------------------------------------------------------


def percentile(values: Sequence[float], q: float) -> float:
    # TODO: q вне [0, 1] -> ValueError
    # TODO: пустой список -> 0.0
    # TODO: метод ближайшего ранга: сортировка, rank = max(1, ceil(round(q * n, 9))), значение ordered[rank - 1]
    #       (round(..., 9) убирает шум float: 0.55 * 100 даёт 55.00000000000001, а ранг должен быть 55, не 56)
    ...


def summarize(outcomes: Sequence[RequestOutcome], *, provider_calls: int, slo: AvailabilitySLO) -> Metrics:
    # TODO: provider_calls < 0 -> ValueError
    # TODO: завести BudgetTracker(slo, ManualClock()) и записать в него outcome каждого запроса (это ваш учёт SLO)
    # TODO: served = tracker.counts().good (исходы из slo.good_outcomes); ok и degraded — по точному исходу
    #       (OUTCOME_OK и OUTCOME_DEGRADED); shed — число запросов с флагом shed; admitted = total - shed
    # TODO: доли считать как part / whole, а при whole == 0 — 0.0:
    #       served_share, ok_share, degraded_share, shed_share — от total; admitted_served_share — от admitted
    # TODO: p95_s = percentile(задержки всех запросов, 0.95), max_latency_s = максимум (0.0 без запросов)
    # TODO: amplification = provider_calls / admitted (0.0, если admitted == 0)
    # TODO: budget_consumed = tracker.budget_status().consumed
    ...


def evaluate(criteria: Criteria, metrics: Metrics) -> tuple[CheckResult, ...]:
    # TODO: для каждого заданного (не None) критерия вернуть CheckResult(name, op, limit, actual, passed)
    #       в порядке: CHECK_SERVED, CHECK_ADMITTED_SERVED, CHECK_OK, CHECK_DEGRADED, CHECK_SHED, CHECK_P95,
    #       CHECK_AMPLIFICATION, CHECK_CALLS, CHECK_BUDGET (поля Criteria и Metrics сопоставляются по смыслу имён;
    #       для CHECK_CALLS actual = float(metrics.provider_calls))
    # TODO: min_* -> op "min": passed = actual >= limit - 1e-9; max_* -> op "max": passed = actual <= limit + 1e-9;
    #       limit и actual приводить к float
    ...


def diagnose(checks: Sequence[CheckResult], evidence: Evidence) -> tuple[Finding, ...]:
    # TODO: failed = имена проваленных проверок; нет проваленных -> ()
    # TODO: user_visible = failed & {CHECK_SERVED, CHECK_ADMITTED_SERVED, CHECK_P95}
    # TODO: правило 1 (fallback): user_visible и evidence.no_time_skips > 0
    #       -> Finding(PROT_FALLBACK, CAUSE_NO_TIME, "ladder", сообщение)
    # TODO: правило 2 (breaker): при user_visible — для каждого провайдера из evidence.providers (по возрастанию имени),
    #       у которого calls >= MIN_DIAGNOSE_CALLS, bad_share >= BAD_SHARE_THRESHOLD и
    #       evidence.breaker_opens.get(имя, 0) == 0 -> Finding(PROT_BREAKER, CAUSE_NOT_OPENED, имя, сообщение)
    # TODO: правило 3 (retry): failed содержит CHECK_AMPLIFICATION или CHECK_CALLS
    #       -> Finding(PROT_RETRY, CAUSE_AMPLIFICATION, "", сообщение с evidence.retry_attempts,
    #       evidence.retry_calls и evidence.retries_denied)
    # TODO: правило 4 (admission): CHECK_P95 провален, evidence.shed == 0 и evidence.saturated
    #       -> Finding(PROT_ADMISSION, CAUSE_NO_SHEDDING, "", сообщение)
    # TODO: правило 5 (admission): CHECK_SHED провален -> Finding(PROT_ADMISSION, CAUSE_OVER_SHEDDING, "", сообщение)
    # TODO: порядок находок — как порядок правил; message каждой находки — непустая русская строка с числами
    ...


def build_report(
    scenario: str,
    hypothesis: Hypothesis,
    metrics: Metrics,
    evidence: Evidence,
    *,
    aborted: bool = False,
) -> ChaosReport:
    # TODO: checks = evaluate(hypothesis.criteria, metrics)
    # TODO: гипотеза подтверждена, только если все проверки пройдены и эксперимент не прерван (aborted)
    # TODO: verdict = VERDICT_CONFIRMED или VERDICT_REFUTED; findings = () для подтверждённой гипотезы,
    #       иначе diagnose(checks, evidence)
    # TODO: вернуть ChaosReport(scenario, hypothesis.statement, verdict, metrics, checks, findings, aborted)
    ...


def render_report(report: ChaosReport) -> str:
    # TODO: первая строка: "[ПОДТВЕРЖДЕНА] <scenario>: <statement>" или "[ОПРОВЕРГНУТА] <scenario>: <statement>"
    # TODO: если aborted — строка "  эксперимент прерван по радиусу поражения"
    # TODO: по строке на проверку: "  OK <name>: <actual:.3f> (нужно >= <limit:.3f>)" или "  FAIL ...";
    #       для op == "max" знак "<=" вместо ">="
    # TODO: по строке на находку: "  -> <protection>: <message>", а если у находки есть subject —
    #       "  -> <protection> [<subject>]: <message>"
    # TODO: строки соединить через перевод строки (без завершающего)
    ...


def abort_reason(
    radius: BlastRadius,
    outcomes: Sequence[RequestOutcome],
    *,
    launched: int,
    good_outcomes: frozenset[str],
) -> str | None:
    # TODO: radius.max_requests задан и launched >= max_requests -> "max_requests"
    # TODO: radius.abort_error_share задан, завершённых запросов не меньше radius.min_samples и доля плохих
    #       (outcome не из good_outcomes) >= abort_error_share (с допуском 1e-9) -> "error_share"
    # TODO: иначе None
    ...


# ---------------------------------------------------------------------------
# Задание 2: сборка стека защит и прогон сценария
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StackConfig:
    deadline_s: float = 10.0
    concurrency: int = 8
    max_waiting: int = 0
    deadline_aware_admission: bool = True
    expected_service_s: float = 1.0
    attempt_timeout_s: float | None = None
    max_attempts: int = 3
    retry_ratio: float = 0.1
    retry_burst: float = 3.0
    breaker: BreakerConfig = field(default_factory=BreakerConfig)
    ladder_share: float = 0.5
    ladder_reserve_s: float = 0.0
    template_text: str = "Сейчас не удаётся ответить: оператор свяжется с вами"


NAIVE_CONFIG = StackConfig(
    deadline_s=10.0,
    concurrency=8,
    max_waiting=10_000,
    deadline_aware_admission=False,
    attempt_timeout_s=None,
    max_attempts=3,
    retry_ratio=1.0,
    retry_burst=1000.0,
    breaker=BreakerConfig(min_calls=20, failure_rate_threshold=0.5, slow_call_s=None, open_for_s=30.0),
    ladder_share=1.0,
)

HARDENED_CONFIG = StackConfig(
    deadline_s=10.0,
    concurrency=8,
    max_waiting=8,
    deadline_aware_admission=True,
    expected_service_s=1.0,
    attempt_timeout_s=2.0,
    max_attempts=3,
    retry_ratio=0.1,
    retry_burst=3.0,
    breaker=BreakerConfig(
        min_calls=8, failure_rate_threshold=0.5, slow_call_s=1.5, open_for_s=15.0, half_open_probes=2
    ),
    ladder_share=0.5,
)


def _classify(error: BaseException) -> ErrorClass:
    if isinstance(error, CircuitOpenError):
        return ErrorClass(False, CODE_NOT_RETRYABLE)
    return classify_for_retry(error)


class GuardedProvider:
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
        # TODO: одна попытка — self._breaker.acall(lambda: self._provider.generate(prompt, max_tokens=max_tokens),
        #       timeout_s=self._attempt_timeout_s); все попытки — внутри self._executor.call(attempt)
        #       (breaker считает КАЖДУЮ попытку, а повтор не обходит breaker)
        ...


def build_reference_stack(config: StackConfig, env: StackEnv) -> ChaosTarget:
    # TODO: registry = BreakerRegistry(config.breaker, clock=env.clock, rng=env.rng.random)
    # TODO: для каждого провайдера из env.providers (ключ breaker = имя провайдера):
    #       GlobalRetryBudget(config.retry_ratio, config.retry_burst, clock=env.clock, initial=config.retry_burst);
    #       RetryExecutor(budget, policy=RetryPolicy(max_attempts=config.max_attempts), owner=f"retry:{name}",
    #       rng=env.rng.random, classify=_classify); GuardedProvider(provider, registry.get(name), executor,
    #       attempt_timeout_s=config.attempt_timeout_s)
    # TODO: лестница: model_step(guarded[PRIMARY], name=PRIMARY, level=LEVEL_PRIMARY),
    #       model_step(guarded[BACKUP], name=BACKUP, level=LEVEL_ALT_MODEL), template_step({}, config.template_text);
    #       DegradationLadder(steps, clock=env.clock, share=config.ladder_share, reserve_s=config.ladder_reserve_s);
    #       breakers в лестницу НЕ передавать: breaker уже внутри GuardedProvider
    # TODO: AdmissionController(config.concurrency, max_waiting=config.max_waiting,
    #       estimator=HoldTimeEstimator(initial_s=config.expected_service_s),
    #       min_service_s=config.expected_service_s, clock=env.clock)
    # TODO: handle(prompt): with request_deadline(config.deadline_s, clock=env.clock): async with
    #       admission.slot(use_context=config.deadline_aware_admission): answer = await ladder.answer(LadderRequest(prompt));
    #       AdmissionRejected -> HandlerResult(OUTCOME_ERROR, f"shed:{reason}", shed=True);
    #       успех -> HandlerResult(slo_outcome(answer), answer.step); ступени answer.attempts с
    #       outcome == ATTEMPT_SKIPPED и code == SKIP_NO_TIME прибавлять к счётчику no_time
    # TODO: evidence(): Evidence(breaker_opens={ключ: snapshot["opened_total"] для registry.snapshot()}, no_time_skips,
    #       retry_calls / retry_attempts — суммы executor.stats.calls / .attempts, retries_denied — сумма budget.denied,
    #       saturated = admission.stats().queued > 0 или admission.stats().rejected_total > 0)
    # TODO: вернуть ChaosTarget(handle, evidence)
    ...


def reference_factory(config: StackConfig) -> StackFactory:
    def factory(env: StackEnv) -> ChaosTarget:
        return build_reference_stack(config, env)

    return factory


def _provider_evidence(provider: FakeProvider, slow_call_s: float) -> ProviderEvidence:
    errors = cancelled = slow = limited = 0
    for record in provider.calls:
        if record.status == 429:
            limited += 1
        elif record.outcome in (CALL_ERROR, OUTCOME_CUT):
            errors += 1
        elif record.outcome == OUTCOME_CANCELLED:
            cancelled += 1
        elif record.outcome == CALL_OK and (record.duration_s or 0.0) >= slow_call_s:
            slow += 1
    return ProviderEvidence(provider.call_count, errors, cancelled, slow, limited)


async def run_scenario(
    scenario: ChaosScenario,
    factory: StackFactory,
    *,
    slo: AvailabilitySLO = DEFAULT_SLO,
    seed: int = 0,
) -> ChaosRun:
    # TODO: t0 = now(); clock() = now() - t0 (все времена сценария отсчитываются от его начала)
    # TODO: провайдеры: FakeProvider(scenario.faults.get(name), name=name, clock=clock) для name из scenario.providers
    # TODO: env = StackEnv(providers, clock, random.Random(seed), seed); target = factory(env)
    # TODO: для каждого запроса по порядку arrivals: дождаться момента прихода (asyncio.sleep; если момент уже
    #       прошёл — sleep(0), чтобы запущенные задачи продвинулись), затем abort_reason(scenario.blast_radius,
    #       завершённые_исходы, launched=индекс, good_outcomes=slo.good_outcomes); причина есть — прекратить запуск;
    #       иначе запустить задачу asyncio.create_task
    # TODO: задача: started = clock(); result = await target.handle(f"{scenario.name}: вопрос клиента {index}");
    #       исключение Exception -> HandlerResult(OUTCOME_ERROR, "exception:<ИмяКласса>");
    #       добавить RequestOutcome(index, arrival, clock() - started, result.outcome, result.detail, result.shed)
    # TODO: дождаться всех запущенных задач (asyncio.gather), отсортировать исходы по index
    # TODO: evidence = replace(target.evidence(), providers={имя: _provider_evidence(p, scenario.slow_call_s)},
    #       shed=число исходов с shed=True); provider_calls = сумма p.call_count
    # TODO: вернуть ChaosRun(scenario, исходы, provider_calls, evidence, aborted, причина или "", clock())
    ...


def report_for_run(run: ChaosRun, *, slo: AvailabilitySLO = DEFAULT_SLO) -> ChaosReport:
    metrics = summarize(run.outcomes, provider_calls=run.provider_calls, slo=slo)
    return build_report(
        run.scenario.name, run.scenario.hypothesis, metrics, run.evidence, aborted=run.aborted
    )


async def run_chaos(
    scenario: ChaosScenario,
    factory: StackFactory,
    *,
    slo: AvailabilitySLO = DEFAULT_SLO,
    seed: int = 0,
) -> ChaosReport:
    run = await run_scenario(scenario, factory, slo=slo, seed=seed)
    return report_for_run(run, slo=slo)


# ---------------------------------------------------------------------------
# Каталог обязательных сценариев (готово)
# ---------------------------------------------------------------------------


def standard_scenarios() -> dict[str, ChaosScenario]:
    base = steady_arrivals(2.0, 30.0)
    scenarios = (
        ChaosScenario(
            "slow_provider",
            "Основной провайдер отвечает за 20 секунд",
            Hypothesis(
                "Пока основной провайдер медленный, клиенты получают ответ резервного за разумное время",
                Criteria(min_served_share=0.85, max_p95_s=3.0),
                expects=(PROT_DEADLINE, PROT_BREAKER, PROT_FALLBACK),
            ),
            {PRIMARY: ByTime([(4.0, 40.0, Delay(20.0))])},
            base,
            blast_radius=BlastRadius(abort_error_share=0.5, min_samples=20),
        ),
        ChaosScenario(
            "partial_failure_30",
            "Основной провайдер отвечает 500 в 30% вызовов",
            Hypothesis(
                "Повторы и fallback скрывают 30% ошибок от клиентов без лавины запросов к провайдерам",
                Criteria(min_served_share=0.97, max_amplification=1.3, max_p95_s=4.0),
                expects=(PROT_RETRY, PROT_FALLBACK),
            ),
            {PRIMARY: ByProbability([(unavailable(), 0.3)], seed=7)},
            base,
        ),
        ChaosScenario(
            "account_rate_limit_429",
            "429 на весь аккаунт: оба провайдера отвечают Too Many Requests",
            Hypothesis(
                "При 429 на аккаунт стек не умножает нагрузку и быстро отдаёт шаблон",
                Criteria(max_amplification=2.5, max_p95_s=3.0),
                expects=(PROT_RETRY, PROT_FALLBACK),
            ),
            {
                PRIMARY: ByTime([(4.0, 24.0, rate_limited(retry_after_s=1.0))]),
                BACKUP: ByTime([(4.0, 24.0, rate_limited(retry_after_s=1.0))]),
            },
            base,
        ),
        ChaosScenario(
            "stream_cut",
            "Обрыв соединения посреди ответа основного провайдера",
            Hypothesis(
                "Оборванные ответы не повторяются слепо: клиент получает ответ резервного провайдера",
                Criteria(min_served_share=0.97, max_amplification=1.5, max_p95_s=4.0),
                expects=(PROT_RETRY, PROT_FALLBACK),
            ),
            {PRIMARY: ByTime([(4.0, 24.0, StreamCut(after_tokens=4))])},
            base,
        ),
        ChaosScenario(
            "traffic_spike",
            "Всплеск: 100 запросов за две секунды при ёмкости 8 запросов в секунду",
            Hypothesis(
                "Принятые запросы обслуживаются вовремя, лишние получают быстрый отказ",
                Criteria(min_admitted_served_share=0.95, max_p95_s=6.0, max_shed_share=0.85),
                expects=(PROT_ADMISSION, PROT_DEADLINE),
            ),
            {PRIMARY: Delay(1.0), BACKUP: Delay(1.0)},
            merge_arrivals(steady_arrivals(1.0, 20.0), burst_arrivals(100, 5.0, spread_s=2.0)),
        ),
        ChaosScenario(
            "double_failure",
            "Одновременный отказ двух провайдеров",
            Hypothesis(
                "Когда недоступны оба провайдера, клиент быстро получает шаблон, а провайдеров не добивают повторами",
                Criteria(max_provider_calls=30, max_p95_s=3.0),
                expects=(PROT_BREAKER, PROT_RETRY, PROT_FALLBACK),
            ),
            {
                PRIMARY: ByTime([(4.0, 24.0, unavailable())]),
                BACKUP: ByTime([(4.0, 24.0, unavailable())]),
            },
            base,
        ),
    )
    return {s.name: s for s in scenarios}
