from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Protocol, Sequence

from app.agents.trajectory import Trajectory
from app.evaluation.cases import SystemVersion
from app.evaluation.online_eval import (
    OnlineAggregator,
    OnlineResult,
    OnlineSampler,
    SamplingDecision,
    TrafficRecord,
    find_problem_results,
)
from app.evaluation.release_gate import trace_attributes
from app.evaluation.slices import INTENT, RISK
from app.flywheel.feedback import SUPPORT_TAXONOMY, FeedbackEvent, ReasonTaxonomy, build_event
from app.flywheel.implicit_signals import Session, SessionOutcome, evaluate_session
from app.flywheel.loop import Backlog, BacklogItem, Problem, SyncReport, collect_problems
from app.hitl.confidence import ConfidenceResult, ConfidenceScorer
from app.hitl.escalation import (
    DEFAULT_POLICY,
    DeliveryReport,
    EscalationDesk,
    EscalationPolicy,
    EscalationSignals,
    EscalationTicket,
    HumanResolution,
    build_packet,
    classify_resolution,
    deliver_resolution,
    evaluate_escalation,
    route_escalation,
    waiting_message,
)
from app.hitl.response_envelope import ResponseEnvelope, Source, build_envelope
from app.hitl.review_queue import ReviewItem, ReviewQueue, ReviewResult
from app.hitl.uncertainty import AnswerAction, collect_uncertainty, decide_answerability
from app.observability.quality_alerts import (
    Alert,
    AlertManager,
    Dashboard,
    Notification,
    QualityRule,
    RuleResult,
    alerts_from_quality,
    build_dashboard,
    enrich,
    evaluate_quality,
    render_dashboard,
)
from app.observability.tracing import KIND_GENERATION, KIND_REQUEST, Tracer, set_llm_attributes

__all__ = [
    "DISP_ANSWERED",
    "DISP_PENDING_REVIEW",
    "DISP_CLARIFY",
    "DISP_REFUSED",
    "DISP_ESCALATED",
    "DISPOSITIONS",
    "ATTR_DISPOSITION",
    "ATTR_CONFIDENCE_LEVEL",
    "UnknownTraceError",
    "ModelOutput",
    "AssistantModel",
    "SupportQuery",
    "PlatformConfig",
    "PlatformDeps",
    "ResultCollector",
    "RequestResult",
    "FeedbackReceipt",
    "EscalationOutcome",
    "RequestStats",
    "PeriodReport",
    "choose_disposition",
    "QualityPlatform",
]

# Что платформа сделала с запросом. Это одно значение на запрос: по нему считаются доли в отчёте за период.
DISP_ANSWERED = "answered"                # ответ показан клиенту
DISP_PENDING_REVIEW = "pending_review"    # ответ показан с пометкой, копия ушла в очередь проверки
DISP_CLARIFY = "clarify"                  # задан уточняющий вопрос
DISP_REFUSED = "refused"                  # честный отказ (вне области, нет данных)
DISP_ESCALATED = "escalated"              # обращение передано оператору
DISPOSITIONS = (DISP_ANSWERED, DISP_PENDING_REVIEW, DISP_CLARIFY, DISP_REFUSED, DISP_ESCALATED)

# Атрибуты корневого span: по ним трассу находят в мониторинге.
ATTR_DISPOSITION = "app.quality.disposition"
ATTR_CONFIDENCE_LEVEL = "app.quality.confidence_level"

ClockFn = Callable[[], float]
IdFn = Callable[[], str]


class UnknownTraceError(KeyError):
    """Обратная связь пришла на trace_id, которого платформа не обслуживала (или он уже вытеснен из памяти)."""


# --------------------------------------------------------------------------
# Входы и выходы (готово, не менять)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelOutput:
    """Что вернула модель ассистента: ответ и всё, что нужно слою качества, чтобы оценить уверенность."""

    text: str
    retrieval_scores: tuple[float, ...] = ()
    sources: tuple[Source, ...] = ()
    contexts: tuple[str, ...] = ()
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cost_rub: float = 0.0
    system: SystemVersion | None = None  # версия, которая реально обслужила запрос (стабильная или канарейка)


class AssistantModel(Protocol):
    def answer(self, query: str) -> ModelOutput: ...


@dataclass(frozen=True)
class SupportQuery:
    request_id: str
    user_id: str
    text: str
    slices: Mapping[str, str] = field(default_factory=dict)  # intent, risk, ...
    vip: bool = False


@dataclass(frozen=True)
class PlatformConfig:
    system: SystemVersion                              # версия по умолчанию, если модель не сообщила свою
    rules: tuple[QualityRule, ...] = ()
    escalation_policy: EscalationPolicy = DEFAULT_POLICY
    default_risk: str = "medium"
    risk_values: Mapping[str, float] = field(default_factory=lambda: {"low": 0.2, "medium": 0.5, "high": 0.9})
    problem_thresholds: Mapping[str, float] = field(default_factory=dict)  # метрика -> порог для online-находок
    only_complete_windows: bool = True
    lookback_s: float = 86400.0                        # окно «что менялось перед алертом»
    min_frequency: float = 2.0                         # меньше происшествий — проблема в бэклог не попадает
    top_backlog: int = 5
    user_salt: str = ""
    max_tracked: int = 10_000                          # сколько последних запросов помнить для обратной связи

    def __post_init__(self) -> None:
        if self.default_risk not in self.risk_values:
            raise ValueError("default_risk должен быть ключом risk_values")
        if any(not 0.0 <= v <= 1.0 for v in self.risk_values.values()):
            raise ValueError("risk_values должны быть в [0, 1]")
        if self.max_tracked < 1 or self.top_backlog < 0 or self.lookback_s < 0 or self.min_frequency < 0:
            raise ValueError("некорректные max_tracked, top_backlog, lookback_s или min_frequency")


class OnlineSubmitter(Protocol):
    """OnlineEvaluator из урока 4.4 (submit не блокирует и ничего не ждёт)."""

    def submit(self, record: TrafficRecord, decision: SamplingDecision) -> bool: ...


class FeedbackStoreLike(Protocol):
    """FeedbackStore из урока 8.1."""

    def add(self, event: FeedbackEvent) -> str: ...

    def events(self, *, rating: str | None = None, since: float | None = None,
               until: float | None = None) -> list[FeedbackEvent]: ...


class LabelSinkLike(Protocol):
    """LabelStore из урока 8.3."""

    def add(self, record: Any, *, replace: bool = False) -> None: ...


class FlywheelLoopLike(Protocol):
    """FlywheelLoop из урока 9.3: платформа вызывает только triage и читает бэклог."""

    backlog: Backlog

    def triage(self, problems: Iterable[Problem], *, min_frequency: float = 2.0) -> SyncReport: ...


class ReleaseLogLike(Protocol):
    def active_at(self, t: float) -> Any: ...

    def changes_between(self, t0: float, t1: float) -> Sequence[Any]: ...


class ResultCollector:
    """Приёмник результатов online-оценки: запоминает их и кормит агрегатор. Передаётся OnlineEvaluator как sink."""

    def __init__(self, aggregator: OnlineAggregator) -> None:
        self.aggregator = aggregator
        self.results: list[OnlineResult] = []

    def add(self, result: OnlineResult) -> None:
        self.results.append(result)
        self.aggregator.add(result)


@dataclass(frozen=True)
class PlatformDeps:
    """Все зависимости платформы. Ничего не создаётся внутри: в тестах стоят fake-объекты, в production — реальные."""

    model: AssistantModel
    tracer: Tracer
    scorer: ConfidenceScorer
    desk: EscalationDesk
    review_queue: ReviewQueue
    sampler: OnlineSampler
    results: ResultCollector
    feedback: FeedbackStoreLike
    alerts: AlertManager
    loop: FlywheelLoopLike
    clock: ClockFn
    new_id: IdFn
    evaluator: OnlineSubmitter | None = None
    labels: LabelSinkLike | None = None
    release_log: ReleaseLogLike | None = None
    taxonomy: ReasonTaxonomy = SUPPORT_TAXONOMY
    # Необязательные источники сигналов неопределённости (урок 6.1). Нет источника — сигнал «недоступен».
    answer_sampler: Any = None
    classifier: Any = None
    conflict_analyzer: Any = None
    # Необязательные звенья: траектория для пакета оператору (курс 7), маскирование ПДн, возврат решения в граф.
    trajectory_fn: Callable[[SupportQuery, str], Trajectory] | None = None
    redact: Callable[[str], str] | None = None
    resume: Callable[[str, Mapping[str, Any]], Any] | None = None
    # Необязательные звенья неявных сигналов (урок 8.2).
    signal_extractor: Any = None
    outcome_scorer: Any = None


@dataclass(frozen=True)
class RequestResult:
    request_id: str
    trace_id: str
    disposition: str
    text: str
    system_fingerprint: str
    level: str = ""
    confidence: float | None = None
    triggers: tuple[str, ...] = ()
    envelope: Mapping[str, Any] | None = None  # клиентское представление (без числа confidence)
    ticket_id: str = ""                        # эскалация к оператору
    review_reason: str = ""                    # причина постановки в очередь проверки
    sampled: bool = False
    sampling_basis: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id, "trace_id": self.trace_id, "disposition": self.disposition,
            "text": self.text, "system_fingerprint": self.system_fingerprint, "level": self.level,
            "confidence": self.confidence, "triggers": list(self.triggers),
            "envelope": dict(self.envelope) if self.envelope is not None else None,
            "ticket_id": self.ticket_id, "review_reason": self.review_reason, "sampled": self.sampled,
            "sampling_basis": self.sampling_basis,
        }


@dataclass(frozen=True)
class FeedbackReceipt:
    event_id: str
    trace_id: str
    status: str  # ADD_ADDED / ADD_REPLACED / ADD_DUPLICATE / ADD_STALE из feedback.py


@dataclass(frozen=True)
class EscalationOutcome:
    ticket_id: str
    action: str       # accepted / edited / rewritten: что оператор сделал с черновиком
    delivered: bool
    labeled: bool
    error: str = ""


@dataclass(frozen=True)
class RequestStats:
    total: int = 0
    by_disposition: Mapping[str, int] = field(default_factory=dict)
    sampled: int = 0
    mean_confidence: float | None = None

    @property
    def escalation_rate(self) -> float:
        return self.by_disposition.get(DISP_ESCALATED, 0) / self.total if self.total else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total, "by_disposition": dict(self.by_disposition), "sampled": self.sampled,
            "mean_confidence": self.mean_confidence, "escalation_rate": self.escalation_rate,
        }


def _alert_dict(alert: Alert) -> dict[str, Any]:
    ctx = alert.context
    context: dict[str, Any] | None = None
    if ctx is not None:
        context = {
            "scope": ctx.scope,
            "stable_version": ctx.stable_version,
            "canaries": list(ctx.canaries),
            "affected": [{"dimension": s.dimension, "value": s.value, "estimate": s.estimate} for s in ctx.affected],
            "recent_changes": [
                {"at": c.at, "event": c.event, "candidate_id": c.candidate_id, "changes": list(c.changes),
                 "author": c.author, "share": c.share, "before_onset": c.before_onset}
                for c in ctx.recent_changes
            ],
        }
    return {
        "key": alert.key, "rule": alert.rule, "category": alert.category, "severity": alert.severity,
        "summary": alert.summary, "slice": list(alert.slice), "observed": alert.observed,
        "expected": alert.expected, "context": context,
    }


@dataclass(frozen=True)
class PeriodReport:
    start: float
    end: float
    requests: RequestStats
    quality: tuple[RuleResult, ...]
    alerts: tuple[Alert, ...]
    notifications: tuple[Notification, ...]
    dashboard: Dashboard
    dashboard_text: str
    problems: int
    sync: SyncReport
    backlog_top: tuple[BacklogItem, ...]
    summary: str

    @property
    def firing(self) -> tuple[RuleResult, ...]:
        return tuple(r for r in self.quality if r.firing)

    def to_dict(self) -> dict[str, Any]:
        return {
            "start": self.start, "end": self.end, "requests": self.requests.to_dict(),
            "firing": [
                {"rule": r.rule.name, "slice": [r.dimension, r.value], "n": r.n, "estimate": r.estimate,
                 "ci": [r.ci_low, r.ci_high], "severity": r.severity}
                for r in self.firing
            ],
            "alerts": [_alert_dict(a) for a in self.alerts],
            "notifications": [
                {"group": n.group, "severity": n.severity, "route": n.route, "reason": n.reason,
                 "alerts": [a.key for a in n.alerts], "suppressed": n.suppressed}
                for n in self.notifications
            ],
            "problems": self.problems,
            "sync": {"created": list(self.sync.created), "updated": list(self.sync.updated),
                     "reopened": list(self.sync.reopened)},
            "backlog_top": [i.to_dict() for i in self.backlog_top],
            "summary": self.summary,
        }


@dataclass(frozen=True)
class _Tracked:
    """Что платформа помнит о запросе: этого достаточно, чтобы привязать отзыв, сессию и находку к версии и срезам."""

    trace_id: str
    request_id: str
    query: str
    slices: Mapping[str, str]
    system: SystemVersion
    created_at: float
    disposition: str
    confidence: float | None
    sampled: bool


# --------------------------------------------------------------------------
# Чистые функции
# --------------------------------------------------------------------------


def choose_disposition(*, escalate: bool, action: AnswerAction | None, under_review: bool) -> str:
    # Что делать с запросом. Порядок важен: эскалация сильнее отказа, отказ сильнее проверки.
    # TODO: escalate -> DISP_ESCALATED
    # TODO: action == REFUSE -> DISP_REFUSED; action == CLARIFY -> DISP_CLARIFY
    # TODO: иначе under_review -> DISP_PENDING_REVIEW, иначе DISP_ANSWERED
    ...


def minimal_trajectory(query: SupportQuery, answer: str) -> Trajectory:
    """Траектория без шагов: годится, когда у модели нет агентного цикла (готово)."""
    return Trajectory(run_id=query.request_id, task=query.text, stop_reason="final_answer", entries=())


def summarize_period(
    start: float, end: float, stats: RequestStats, firing: Sequence[RuleResult], alerts: Sequence[Alert],
    problems: int, sync: SyncReport, top: Sequence[BacklogItem],
) -> str:
    # Короткая сводка для руководителя: строки через "\n", без пустых.
    # TODO: "Период: <start:.0f> – <end:.0f>"
    # TODO: "Запросов: <total>, эскалаций: <доля в процентах с одним знаком>%, на проверке: <число pending_review>"
    # TODO: "Качество: <число сработавших правил> правил в алерте" либо "Качество: в норме", если firing пуст
    # TODO: для каждого алерта — строка "  [<severity>] <key>" и, если у алерта есть context.canaries, " канарейки: <через запятую>"
    # TODO: "Проблем в бэклоге: новых <len(created)>, обновлено <len(updated)>, возвращено <len(reopened)>" (используй sync)
    # TODO: для каждого элемента top — строка "  <item_id> [<status>] приоритет <priority:.0f>"
    ...


# --------------------------------------------------------------------------
# Платформа
# --------------------------------------------------------------------------


class QualityPlatform:
    """Точка входа слоя качества. Сама ничего не оценивает и не хранит правил: вызывает модули курса и связывает их."""

    def __init__(self, deps: PlatformDeps, config: PlatformConfig) -> None:
        self.deps = deps
        self.config = config
        self.observability_errors = 0  # сбои сбора сигналов: запрос из-за них не падает
        self._tracked: OrderedDict[str, _Tracked] = OrderedDict()
        self._outcomes: list[tuple[float, SessionOutcome]] = []

    # --- помощники (готово) ------------------------------------------------------------------------------

    def _risk_value(self, query: SupportQuery) -> float:
        label = query.slices.get(RISK, self.config.default_risk)
        return self.config.risk_values.get(label, self.config.risk_values[self.config.default_risk])

    def _remember(self, tracked: _Tracked) -> None:
        self._tracked[tracked.trace_id] = tracked
        while len(self._tracked) > self.config.max_tracked:
            self._tracked.popitem(last=False)

    def tracked(self, trace_id: str) -> _Tracked:
        try:
            return self._tracked[trace_id]
        except KeyError:
            raise UnknownTraceError(trace_id) from None

    # --- сценарий 1: один запрос -------------------------------------------------------------------------

    def handle(self, query: SupportQuery) -> RequestResult:
        # Порядок шагов фиксирован. Все шаги внутри корневого span "assistant.request" (KIND_REQUEST).
        # TODO: 1. трасса: корневой span, атрибуты срезов "app.slice.<имя>"; trace_id = root.trace_id.
        #          Дочерний span "assistant.generate" (KIND_GENERATION) вокруг self.deps.model.answer(query.text).
        #          Исключение модели -> span.record_exception, failed=True, ответа нет (запрос НЕ падает)
        # TODO: 2. версия: output.system или config.system; root.set_attributes(trace_attributes(system));
        #          при успехе set_llm_attributes(generate_span, request_model=output.model or system.model, токены, cost_rub)
        # TODO: 3. уверенность: профиль = collect_uncertainty(query.text, retrieval_scores=..., conflict_analyzer, sampler, classifier);
        #          conf = scorer.score(профиль); answerability = decide_answerability(профиль). При сбое модели профиля и conf нет
        # TODO: 4. эскалация: EscalationSignals(message=query.text, confidence=conf, risk=_risk_value, failures=
        #          escalation_policy.max_failures при сбое модели, иначе 0) -> evaluate_escalation. Если escalate: route_escalation
        #          (intent из slices, vip), build_packet(trajectory_fn или minimal_trajectory, ..., ticket_id=f"esc-{request_id}",
        #          thread_id=request_id, draft=текст модели или "", confidence=conf, redact), desk.open(packet)
        # TODO: 5. проверка: если НЕ escalate и answerability.action == ANSWER — ReviewItem(item_id=request_id, payload=ответ,
        #          confidence, risk, skill из slices intent) -> review_queue.submit; билет -> under_review
        # TODO: 6. disposition = choose_disposition(...). Конверт (response_envelope): эскалация -> build_envelope(waiting_message,
        #          conf, handed_off=True) (при сбое модели conf нет — конверта нет); отказ/уточнение -> build_envelope(text, conf,
        #          decision=answerability); проверка -> тот же вызов с review=ReviewResult-заглушкой «ждёт» (consensus=None);
        #          иначе обычный. Текст клиенту: эскалация — waiting_message, иначе envelope.text
        # TODO: 7. атрибуты корня: ATTR_DISPOSITION, ATTR_CONFIDENCE_LEVEL
        # TODO: 8. online-оценка (только DISP_ANSWERED и DISP_PENDING_REVIEW): TrafficRecord(trace_id, query, answer, created_at=clock(),
        #          slices, contexts, cost_rub) -> sampler.consider -> evaluator.submit (если есть). aggregator.add_traffic — для ВСЕХ
        #          запросов. Сбой на этом шаге -> observability_errors += 1, запрос не падает
        # TODO: 9. _remember(_Tracked(...)); вернуть RequestResult
        ...

    # --- обратная связь и решения людей ------------------------------------------------------------------

    def submit_feedback(
        self, trace_id: str, *, user_id: str, rating: str, reasons: Sequence[str] = (), comment: str = "",
        correction: str = "",
    ) -> FeedbackReceipt:
        # Отзыв всегда привязан к trace_id и к версии, которая отвечала.
        # TODO: tracked = self.tracked(trace_id) — неизвестная трасса -> UnknownTraceError (отзыв без данных не принимаем)
        # TODO: build_event(taxonomy, trace_id=trace_id, request_id=tracked.request_id, user_id, rating, system=tracked.system,
        #       clock, new_id, reasons, comment, correction, slices=tracked.slices, salt=config.user_salt,
        #       trace_resolver=lambda: "") и deps.feedback.add(event)
        # TODO: вернуть FeedbackReceipt(event.event_id, trace_id, статус добавления)
        ...

    def record_session(self, session: Session) -> SessionOutcome:
        # TODO: нет signal_extractor или outcome_scorer -> RuntimeError("неявные сигналы не настроены")
        # TODO: outcome = evaluate_session(session, extractor, scorer, feedback=deps.feedback) — явные оценки подтягиваются по trace_id
        # TODO: запомнить (clock(), outcome) для отчёта за период и вернуть исход
        ...

    def claim_escalation(self, operator_id: str, skills: Iterable[str]) -> EscalationTicket | None:
        return self.deps.desk.claim(operator_id, tuple(skills))

    def resolve_escalation(self, operator_id: str, ticket_id: str, answer: str, note: str = "") -> EscalationOutcome:
        # Решение оператора возвращается клиенту и становится меткой эксперта: одним действием, идемпотентно.
        # TODO: ticket = desk.resolve(HumanResolution(ticket_id, operator_id, answer, note))
        # TODO: report = deliver_resolution(desk, ticket_id, resume или функция-заглушка, deps.labels) — доставка и метка
        # TODO: action = classify_resolution(ticket.packet.draft, answer); вернуть EscalationOutcome(ticket_id, action, ...)
        ...

    # --- сценарий 2: отчёт за период ---------------------------------------------------------------------

    def request_stats(self, start: float, end: float) -> RequestStats:
        # TODO: запросы из памяти с start <= created_at < end: всего, по disposition (все ключи DISPOSITIONS, в том числе нулевые),
        #       сколько попало в online-оценку, средняя уверенность по запросам, у которых она есть (нет таких — None)
        ...

    def report_period(self, start: float, end: float) -> PeriodReport:
        # Агрегаты online-оценки -> алерты с версиями -> дашборд -> flywheel -> сводка.
        # TODO: end <= start -> ValueError
        # TODO: агрегаты окон с start <= window_start < end из deps.results.aggregator.report(only_complete=...)
        # TODO: quality = evaluate_quality(config.rules, aggregates, only_complete=...); alerts = enrich(alerts_from_quality(quality),
        #       release_log=deps.release_log, results=quality, lookback_s=config.lookback_s)
        # TODO: notifications = deps.alerts.process(alerts); dashboard = build_dashboard(now=clock(), quality=quality, alerts=alerts);
        #       текст — render_dashboard
        # TODO: flywheel: отзывы периода (feedback.events(since, until)); негативные trace_id -> find_problem_results(результаты online-оценки
        #       периода по observed_at, thresholds=config.problem_thresholds, negative_trace_ids=...); исходы сессий периода;
        #       queries и slices_by_id — из памяти по trace_id; collect_problems(events=..., outcomes=..., findings=..., queries=...,
        #       slices_by_id=..., traffic_requests=число запросов периода) -> deps.loop.triage(problems, min_frequency=config.min_frequency)
        # TODO: top = deps.loop.backlog.next_items(config.top_backlog); stats = request_stats; summary = summarize_period(...)
        ...
