from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterable, Mapping, Protocol, Sequence

from app.evaluation.online_eval import DIM_ALL, KIND_PROPORTION, WindowAggregate
from app.evaluation.release_gate import ActiveState, ReleaseRecord
from app.evaluation.slices import wilson_interval
from app.observability.latency import SLOReport
from app.observability.usage import (
    ANOMALY_DROP,
    SEVERITY_CRITICAL,
    SEVERITY_WARNING,
    Anomaly,
)

__all__ = [
    "SEVERITY_INFO", "SEVERITIES", "ROUTE_DASHBOARD", "ROUTE_TICKET", "ROUTE_PAGE", "ROUTES",
    "STATE_OK", "STATE_FIRING", "STATE_INSUFFICIENT",
    "CAT_QUALITY", "CAT_BURN", "CAT_LATENCY", "CAT_COST", "CAT_PIPELINE", "CAT_SHIFT",
    "NOTIFY_NEW", "NOTIFY_ESCALATED", "NOTIFY_REMINDER",
    "CHECK_EVAL_FAILURES", "CHECK_EVAL_COVERAGE", "CHECK_EXPORT_LOSS", "CHECK_EXPORT_DOWN",
    "STATUS_OK", "STATUS_ALERT", "STATUS_NO_DATA",
    "PSI_MODERATE", "PSI_SIGNIFICANT",
    "QualityRule", "RuleResult", "evaluate_quality", "estimate_baseline",
    "QualitySLO", "BurnPolicy", "DEFAULT_BURN_POLICIES", "BurnResult",
    "pool_window", "burn_rate", "budget_exhaustion_s", "evaluate_burn",
    "Alert", "AlertContext", "SliceImpact", "ChangeNote", "alert_key",
    "alerts_from_quality", "alerts_from_burn", "alerts_from_slo", "alerts_from_anomalies",
    "ExporterHealth", "exporter_health", "PipelineRule", "PipelineResult",
    "evaluate_pipeline", "alerts_from_pipeline",
    "MixShift", "slice_counts", "mix_shift", "alert_from_shift",
    "ReleaseLogLike", "describe_version", "build_context", "enrich",
    "RoutingPolicy", "DEFAULT_ROUTING", "route_for",
    "Notification", "AlertManager", "default_group",
    "SECTION_QUALITY", "SECTION_LATENCY", "SECTION_COST", "SECTION_PIPELINE",
    "DashboardRow", "DashboardSection", "Dashboard", "build_dashboard", "render_dashboard",
]

ClockFn = Callable[[], float]

# --- Константы ------------------------------------------------------------------------------------------------

SEVERITY_INFO = "info"
SEVERITIES = (SEVERITY_INFO, SEVERITY_WARNING, SEVERITY_CRITICAL)  # по возрастанию важности

ROUTE_DASHBOARD = "dashboard"
ROUTE_TICKET = "ticket"
ROUTE_PAGE = "page"
ROUTES = (ROUTE_DASHBOARD, ROUTE_TICKET, ROUTE_PAGE)  # по возрастанию срочности

STATE_OK = "ok"
STATE_FIRING = "firing"
STATE_INSUFFICIENT = "insufficient"

CAT_QUALITY = "quality"
CAT_BURN = "burn"
CAT_LATENCY = "latency"
CAT_COST = "cost"
CAT_PIPELINE = "pipeline"
CAT_SHIFT = "shift"

NOTIFY_NEW = "new"
NOTIFY_ESCALATED = "escalated"
NOTIFY_REMINDER = "reminder"

CHECK_EVAL_FAILURES = "eval_failures"
CHECK_EVAL_COVERAGE = "eval_coverage"
CHECK_EXPORT_LOSS = "export_loss"
CHECK_EXPORT_DOWN = "export_down"

STATUS_OK = "ok"
STATUS_ALERT = "alert"
STATUS_NO_DATA = "no_data"

PSI_MODERATE = 0.1
PSI_SIGNIFICANT = 0.25

_ROUND = 6


def _severity_rank(severity: str) -> int:
    if severity not in SEVERITIES:
        raise ValueError(f"unknown severity: {severity!r}")
    return SEVERITIES.index(severity)


def _fmt_rub(value: float) -> str:
    return f"{value:,.0f}".replace(",", " ")


# --- Алерты: общая модель -------------------------------------------------------------------------------------

@dataclass(frozen=True)
class SliceImpact:
    dimension: str
    value: str
    n: int
    estimate: float
    ci_low: float
    ci_high: float


@dataclass(frozen=True)
class ChangeNote:
    at: float
    event: str
    candidate_id: str
    changes: tuple[str, ...]
    author: str
    share: float
    before_onset: bool  # изменение произошло не позже начала окна алерта


@dataclass(frozen=True)
class AlertContext:
    scope: str = "unknown"  # "global" — просело всё, "local" — только срезы, "unknown" — срезов нет
    affected: tuple[SliceImpact, ...] = ()
    stable_version: str = ""
    canaries: tuple[str, ...] = ()
    recent_changes: tuple[ChangeNote, ...] = ()


@dataclass(frozen=True)
class Alert:
    key: str
    rule: str
    category: str
    severity: str
    summary: str
    window_start: float
    window_end: float
    slice: tuple[str, str] = (DIM_ALL, DIM_ALL)
    observed: float | None = None
    expected: float | None = None
    context: AlertContext | None = None
    details: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.key or not self.rule:
            raise ValueError("key and rule must be non-empty")
        _severity_rank(self.severity)
        if self.window_end < self.window_start:
            raise ValueError("window_end must be >= window_start")


def alert_key(category: str, rule: str, dimension: str = DIM_ALL, value: str = DIM_ALL) -> str:
    return f"{category}:{rule}:{dimension}={value}"


# --- Правила качества: граница интервала относительно baseline ------------------------------------------------

@dataclass(frozen=True)
class QualityRule:
    """Метрика качества плохо, если ВЕСЬ доверительный интервал окна лежит за допустимой границей baseline."""

    name: str
    metric: str
    baseline: float
    tolerance: float = 0.03
    min_n: int = 30
    higher_is_better: bool = True
    critical_margin: float = 0.10
    dimensions: tuple[str, ...] = (DIM_ALL,)

    def __post_init__(self) -> None:
        if not self.name or not self.metric:
            raise ValueError("name and metric must be non-empty")
        if not 0.0 <= self.baseline <= 1.0:
            raise ValueError("baseline must be within [0, 1]")
        if self.tolerance < 0 or self.critical_margin < 0:
            raise ValueError("tolerance and critical_margin must be >= 0")
        if self.min_n < 1:
            raise ValueError("min_n must be >= 1")
        if not self.dimensions:
            raise ValueError("dimensions must not be empty")

    @property
    def threshold(self) -> float:
        """Граница алерта: baseline минус допуск (для метрик «чем меньше, тем лучше» — плюс)."""
        sign = -1.0 if self.higher_is_better else 1.0
        return self.baseline + sign * self.tolerance

    @property
    def critical_threshold(self) -> float:
        sign = -1.0 if self.higher_is_better else 1.0
        return self.threshold + sign * self.critical_margin


@dataclass(frozen=True)
class RuleResult:
    rule: QualityRule
    window_start: float
    window_end: float
    dimension: str
    value: str
    n: int
    estimate: float
    ci_low: float
    ci_high: float
    state: str
    severity: str = ""
    reason: str = ""

    @property
    def firing(self) -> bool:
        return self.state == STATE_FIRING


def evaluate_quality(
    rules: Sequence[QualityRule],
    aggregates: Iterable[WindowAggregate],
    *,
    only_complete: bool = True,
) -> list[RuleResult]:
    # Для каждой строки агрегата и каждого правила с тем же metric, если dimension строки входит в rule.dimensions.
    # TODO: only_complete=True и строка не complete -> строку пропустить (окно ещё наполняется)
    # TODO: n < rule.min_n -> STATE_INSUFFICIENT, severity "", reason вида "n=15 < min_n=30"; сравнение интервала НЕ делать
    # TODO: higher_is_better: firing, если ci_high СТРОГО меньше rule.threshold; critical, если ci_high строго меньше
    #       rule.critical_threshold, иначе warning
    # TODO: не higher_is_better — зеркально: firing, если ci_low строго больше rule.threshold; critical, если ci_low
    #       строго больше rule.critical_threshold
    # TODO: иначе STATE_OK. Порядок результата: по строкам агрегата, внутри строки — по правилам
    ...


def estimate_baseline(
    history: Iterable[WindowAggregate],
    metric: str,
    *,
    dimension: str = DIM_ALL,
    value: str = DIM_ALL,
    min_total_n: int = 200,
) -> float | None:
    # Baseline по истории: средневзвешенная оценка по n.
    # TODO: берём только завершённые строки (complete) с этим metric, dimension и value
    # TODO: нет строк или суммарное n < min_total_n -> None (истории мало, baseline задавать рано)
    # TODO: иначе sum(estimate * n) / sum(n)
    ...


# --- Quality SLO и burn rate ----------------------------------------------------------------------------------

@dataclass(frozen=True)
class QualitySLO:
    """Цель по доле «хороших» ответов (прошли проверку) за период; бюджет ошибок — 1 - objective."""

    name: str
    metric: str
    objective: float
    period_s: float = 28 * 86400.0

    def __post_init__(self) -> None:
        if not self.name or not self.metric:
            raise ValueError("name and metric must be non-empty")
        if not 0.0 < self.objective < 1.0:
            raise ValueError("objective must be within (0, 1)")
        if self.period_s <= 0:
            raise ValueError("period_s must be > 0")

    @property
    def error_budget(self) -> float:
        return 1.0 - self.objective


@dataclass(frozen=True)
class BurnPolicy:
    """Пара окон: длинное (устойчивость) и короткое (проблема ещё идёт). Алерт — когда burn rate в обоих не ниже factor."""

    name: str
    long_s: float
    short_s: float
    factor: float
    severity: str
    min_n: int = 30  # минимум оценок в КАЖДОМ из окон

    def __post_init__(self) -> None:
        if not 0 < self.short_s < self.long_s:
            raise ValueError("need 0 < short_s < long_s")
        if self.factor <= 0 or self.min_n < 1:
            raise ValueError("factor must be > 0 and min_n >= 1")
        _severity_rank(self.severity)


# Числа иллюстративные: подбираются под трафик и бюджет, а не берутся из учебника.
DEFAULT_BURN_POLICIES = (
    BurnPolicy("fast", long_s=3600.0, short_s=900.0, factor=10.0, severity=SEVERITY_CRITICAL),
    BurnPolicy("slow", long_s=21600.0, short_s=3600.0, factor=3.0, severity=SEVERITY_WARNING),
)


@dataclass(frozen=True)
class BurnResult:
    slo: QualitySLO
    policy: BurnPolicy
    at: float
    state: str
    severity: str
    long_burn: float | None
    short_burn: float | None
    long_n: int
    short_n: int
    reason: str


def pool_window(
    aggregates: Iterable[WindowAggregate],
    metric: str,
    *,
    start: float,
    end: float,
    dimension: str = DIM_ALL,
    value: str = DIM_ALL,
) -> tuple[int, int]:
    """(good, n) по всем окнам, целиком лежащим в [start, end]."""
    # TODO: строки с этим metric, dimension, value, kind == KIND_PROPORTION и complete=True,
    #       у которых window_start >= start и window_end <= end (границы включены)
    # TODO: n = сумма n; good = сумма round(estimate * n) по строкам (число «хороших» ответов в окне)
    ...


def burn_rate(good: int, n: int, objective: float) -> float | None:
    """Во сколько раз быстрее бюджета ошибок расходуется текущая доля плохих ответов."""
    # TODO: objective вне (0, 1) или good вне [0, n] -> ValueError
    # TODO: n == 0 -> None (нет данных)
    # TODO: (n - good) / n / (1 - objective)
    ...


def budget_exhaustion_s(burn: float, period_s: float, consumed: float = 0.0) -> float | None:
    """Через сколько секунд при таком темпе закончится оставшийся бюджет периода."""
    # TODO: period_s <= 0 или consumed вне [0, 1] -> ValueError
    # TODO: burn <= 0 -> None (бюджет не тратится)
    # TODO: (1 - consumed) * period_s / burn
    ...


def evaluate_burn(
    slo: QualitySLO,
    aggregates: Sequence[WindowAggregate],
    now: float,
    policies: Sequence[BurnPolicy] = DEFAULT_BURN_POLICIES,
    *,
    dimension: str = DIM_ALL,
    value: str = DIM_ALL,
) -> list[BurnResult]:
    # По одному BurnResult на политику, в порядке policies.
    # TODO: длинное окно [now - long_s, now], короткое [now - short_s, now]; pool_window по slo.metric и ячейке
    # TODO: n в длинном ИЛИ коротком окне < policy.min_n -> STATE_INSUFFICIENT (burn оба None, если n == 0, иначе значения)
    # TODO: оба burn >= policy.factor -> STATE_FIRING, severity = policy.severity; иначе STATE_OK
    #       (длинное высокое, короткое низкое = проблема уже закончилась: не алертим)
    # TODO: в reason для firing — оба burn и оценка budget_exhaustion_s(long_burn, slo.period_s) в часах
    ...


# --- Из результатов правил — в алерты -------------------------------------------------------------------------

def alerts_from_quality(results: Iterable[RuleResult]) -> list[Alert]:
    alerts = []
    for r in results:
        if not r.firing:
            continue
        rule = r.rule
        alerts.append(Alert(
            key=alert_key(CAT_QUALITY, rule.name, r.dimension, r.value),
            rule=rule.name,
            category=CAT_QUALITY,
            severity=r.severity,
            summary=(f"{rule.metric}: {r.estimate:.2f} [{r.ci_low:.2f}; {r.ci_high:.2f}] при допустимой границе "
                     f"{rule.threshold:.2f} (n={r.n})"),
            window_start=r.window_start,
            window_end=r.window_end,
            slice=(r.dimension, r.value),
            observed=r.estimate,
            expected=rule.threshold,
        ))
    return alerts


def alerts_from_burn(results: Iterable[BurnResult], *, window_s: float | None = None) -> list[Alert]:
    alerts = []
    for r in results:
        if r.state != STATE_FIRING:
            continue
        width = r.policy.long_s if window_s is None else window_s
        alerts.append(Alert(
            key=alert_key(CAT_BURN, f"{r.slo.name}/{r.policy.name}"),
            rule=f"{r.slo.name}/{r.policy.name}",
            category=CAT_BURN,
            severity=r.severity,
            summary=f"{r.slo.name}: {r.reason}",
            window_start=r.at - width,
            window_end=r.at,
            observed=r.long_burn,
            expected=r.policy.factor,
        ))
    return alerts


def alerts_from_slo(
    report: SLOReport,
    *,
    now: float,
    window_s: float = 900.0,
    critical_factor: float = 1.5,
) -> list[Alert]:
    # TODO: critical_factor < 1 или window_s <= 0 -> ValueError
    # TODO: только report.violations (insufficient_data — не нарушение и не алерт)
    # TODO: severity: critical, если observed_s >= critical_factor * threshold_s, иначе warning
    # TODO: key = alert_key(CAT_LATENCY, r.slo, r.dimension, r.value); rule = r.slo; slice = (dimension, value)
    # TODO: окно [now - window_s, now]; observed = observed_s, expected = threshold_s; summary с p-квантилем, значением, целью и n
    ...


def alerts_from_anomalies(anomalies: Iterable[Anomaly]) -> list[Alert]:
    # TODO: по алерту на аномалию; rule = "usage"; slice = (",".join(dims), ",".join(key));
    #       key = alert_key(CAT_COST, "usage", *slice) — kind в ключ НЕ входит, чтобы рост severity был эскалацией
    # TODO: severity = anomaly.severity, но для ANOMALY_DROP не выше warning (падение расхода — вопрос к учёту, не к бюджету)
    # TODO: окно [window_start, window_start + window_s]; observed = value, expected = baseline
    # TODO: summary: расход, baseline, excess_rub и projected_monthly_rub в рублях
    ...


# --- Здоровье конвейера оценки --------------------------------------------------------------------------------

@dataclass(frozen=True)
class ExporterHealth:
    sent: int = 0
    dropped: int = 0
    send_errors: int = 0
    consecutive_failures: int = 0
    pending: int = 0

    def since(self, previous: ExporterHealth | None) -> ExporterHealth:
        """Прирост счётчиков с прошлого снимка; счётчик уменьшился — процесс перезапускался, берём как есть."""
        if previous is None:
            return self
        if self.sent < previous.sent or self.dropped < previous.dropped or self.send_errors < previous.send_errors:
            return self
        return ExporterHealth(
            sent=self.sent - previous.sent,
            dropped=self.dropped - previous.dropped,
            send_errors=self.send_errors - previous.send_errors,
            consecutive_failures=self.consecutive_failures,
            pending=self.pending,
        )


def exporter_health(exporter: Any) -> ExporterHealth:
    """Снимок счётчиков BufferedExporter (урок 5.2): sent_events, dropped_overflow + dropped_expired, send_errors."""
    return ExporterHealth(
        sent=int(exporter.sent_events),
        dropped=int(exporter.dropped_overflow) + int(exporter.dropped_expired),
        send_errors=int(exporter.send_errors),
        consecutive_failures=int(exporter.consecutive_failures),
        pending=int(exporter.pending_events),
    )


@dataclass(frozen=True)
class PipelineRule:
    max_failed_share: float = 0.10
    min_evaluated_share: float = 0.80
    min_n: int = 30
    max_drop_share: float = 0.01
    min_events: int = 100
    max_consecutive_failures: int = 5


@dataclass(frozen=True)
class PipelineResult:
    check: str
    state: str
    severity: str
    observed: float | None
    limit: float
    n: int
    window_start: float
    window_end: float
    reason: str

    @property
    def firing(self) -> bool:
        return self.state == STATE_FIRING


def evaluate_pipeline(
    aggregates: Iterable[WindowAggregate],
    rule: PipelineRule = PipelineRule(),
    *,
    sampled: Mapping[float, int] | None = None,
    exporter: ExporterHealth | None = None,
    previous: ExporterHealth | None = None,
    at: float = 0.0,
    only_complete: bool = True,
) -> list[PipelineResult]:
    # Оценка здоровья конвейера: качество метрик бессмысленно, если сама оценка сломана или телеметрия теряется.
    # Окна: по одной ячейке (dimension == DIM_ALL, value == DIM_ALL) на window_start (в агрегате она повторяется
    # по метрикам — берите первую); only_complete пропускает незавершённые. Порядок — по возрастанию window_start.
    # TODO: CHECK_EVAL_FAILURES по окну: n_results < rule.min_n -> insufficient; иначе НИЖНЯЯ граница Уилсона доли
    #       n_failed / n_results (wilson_interval) > rule.max_failed_share -> firing; critical, если доля n_failed/n_results
    #       >= 0.5, иначе warning; observed = n_failed / n_results, limit = max_failed_share, n = n_results
    # TODO: CHECK_EVAL_COVERAGE — только если окно есть в sampled: sampled < rule.min_n -> insufficient;
    #       доля n_results / sampled < rule.min_evaluated_share -> firing (warning), observed = эта доля
    # TODO: CHECK_EXPORT_LOSS по delta = exporter.since(previous): total = delta.sent + delta.dropped;
    #       total < rule.min_events -> insufficient; dropped / total > rule.max_drop_share -> firing (warning)
    # TODO: CHECK_EXPORT_DOWN по exporter.consecutive_failures >= rule.max_consecutive_failures -> firing, critical
    #       (экспорт не идёт — алерты по трассам слепы); иначе ok; n = consecutive_failures
    # TODO: exporter is None — проверки экспорта пропускаются; окно для проверок экспорта — (at, at)
    ...


def alerts_from_pipeline(results: Iterable[PipelineResult]) -> list[Alert]:
    alerts = []
    for r in results:
        if not r.firing:
            continue
        alerts.append(Alert(
            key=alert_key(CAT_PIPELINE, r.check),
            rule=r.check,
            category=CAT_PIPELINE,
            severity=r.severity,
            summary=r.reason,
            window_start=r.window_start,
            window_end=r.window_end,
            observed=r.observed,
            expected=r.limit,
        ))
    return alerts


# --- Сдвиг распределения запросов -----------------------------------------------------------------------------

@dataclass(frozen=True)
class MixShift:
    psi: float | None
    state: str
    severity: str
    top_mover: str
    shares: Mapping[str, tuple[float, float]]  # значение среза -> (доля в baseline, доля сейчас)


def slice_counts(
    aggregates: Iterable[WindowAggregate],
    dimension: str,
    *,
    start: float,
    end: float,
) -> dict[str, int]:
    """Сколько оценённых запросов пришлось на значения среза в окнах, целиком лежащих в [start, end]."""
    cells: dict[tuple[float, str], int] = {}
    for row in aggregates:
        if row.dimension == dimension and row.window_start >= start and row.window_end <= end:
            cells[(row.window_start, row.value)] = row.n_results  # ячейка повторяется по метрикам
    counts: dict[str, int] = defaultdict(int)
    for (_, value), n in cells.items():
        counts[value] += n
    return dict(counts)


def mix_shift(
    baseline: Mapping[str, int],
    current: Mapping[str, int],
    *,
    min_total: int = 100,
    smoothing: float = 0.5,
) -> MixShift:
    """PSI между долями срезов. Это сигнал «изменился трафик», а не «стало хуже»: сам по себе он не будит дежурного."""
    if sum(baseline.values()) < min_total or sum(current.values()) < min_total:
        return MixShift(None, STATE_INSUFFICIENT, "", "", {})
    values = sorted(set(baseline) | set(current))
    k = len(values)
    tb = sum(baseline.values()) + smoothing * k
    tc = sum(current.values()) + smoothing * k
    psi = 0.0
    shares: dict[str, tuple[float, float]] = {}
    contributions: dict[str, float] = {}
    for v in values:
        e = (baseline.get(v, 0) + smoothing) / tb
        a = (current.get(v, 0) + smoothing) / tc
        part = (a - e) * math.log(a / e)
        psi += part
        shares[v] = (e, a)
        contributions[v] = part
    top = max(values, key=lambda v: (contributions[v], v))
    if psi >= PSI_SIGNIFICANT:
        return MixShift(psi, STATE_FIRING, SEVERITY_WARNING, top, shares)
    if psi >= PSI_MODERATE:
        return MixShift(psi, STATE_FIRING, SEVERITY_INFO, top, shares)
    return MixShift(psi, STATE_OK, "", top, shares)


def alert_from_shift(shift: MixShift, *, dimension: str, window_start: float, window_end: float) -> Alert | None:
    if shift.state != STATE_FIRING:
        return None
    before, now = shift.shares[shift.top_mover]
    return Alert(
        key=alert_key(CAT_SHIFT, "mix", dimension),
        rule="mix",
        category=CAT_SHIFT,
        severity=shift.severity,
        summary=(f"состав трафика по «{dimension}» изменился: PSI={shift.psi:.2f}; "
                 f"больше всего сдвинулось «{shift.top_mover}» ({before:.0%} → {now:.0%})"),
        window_start=window_start,
        window_end=window_end,
        slice=(dimension, DIM_ALL),
        observed=shift.psi,
        expected=PSI_MODERATE,
    )


# --- Контекст алерта: срезы и версии --------------------------------------------------------------------------

class ReleaseLogLike(Protocol):
    """ReleaseLog из app/evaluation/release_gate.py (урок 4.2)."""

    def active_at(self, t: float) -> ActiveState: ...

    def changes_between(self, t0: float, t1: float) -> Sequence[ReleaseRecord]: ...


def describe_version(version: Any) -> str:
    """SystemVersion -> «промпт / модель[ / индекс]»."""
    text = f"{version.prompt_version} / {version.model}"
    if version.index_version:
        text += f" / index {version.index_version}"
    return text


def build_context(
    alert: Alert,
    *,
    release_log: ReleaseLogLike | None = None,
    results: Sequence[RuleResult] = (),
    lookback_s: float = 86400.0,
) -> AlertContext:
    # TODO: lookback_s < 0 -> ValueError
    # TODO: срезы — из results: те же rule (r.rule.name == alert.rule), то же window_start, firing; ячейки с
    #       dimension != DIM_ALL превращаются в SliceImpact, порядок — по возрастанию estimate (худшие первыми), затем по (dimension, value)
    # TODO: scope: есть firing-результат с dimension == DIM_ALL -> "global"; иначе есть срезы -> "local"; иначе "unknown"
    # TODO: release_log не None: state = active_at(alert.window_start): stable_version = describe_version(state.stable)
    #       (stable None -> ""), canaries = "candidate_id@доля в процентах" (например "cand-7@25%")
    # TODO: recent_changes = changes_between(window_start - lookback_s, window_end) -> ChangeNote; before_onset = at <= alert.window_start;
    #       порядок — последние изменения первыми
    ...


def enrich(
    alerts: Iterable[Alert],
    *,
    release_log: ReleaseLogLike | None = None,
    results: Sequence[RuleResult] = (),
    lookback_s: float = 86400.0,
) -> list[Alert]:
    return [
        replace(a, context=build_context(a, release_log=release_log, results=results, lookback_s=lookback_s))
        for a in alerts
    ]


# --- Маршрутизация и подавление повторов ----------------------------------------------------------------------

def _default_by_severity() -> dict[str, str]:
    return {SEVERITY_CRITICAL: ROUTE_PAGE, SEVERITY_WARNING: ROUTE_TICKET, SEVERITY_INFO: ROUTE_DASHBOARD}


@dataclass(frozen=True)
class RoutingPolicy:
    by_severity: Mapping[str, str] = field(default_factory=_default_by_severity)
    max_route_by_category: Mapping[str, str] = field(default_factory=lambda: {CAT_SHIFT: ROUTE_TICKET})


DEFAULT_ROUTING = RoutingPolicy()


def route_for(severity: str, category: str, policy: RoutingPolicy = DEFAULT_ROUTING) -> str:
    # TODO: severity не из policy.by_severity -> ValueError
    # TODO: маршрут = policy.by_severity[severity]
    # TODO: у категории есть потолок в policy.max_route_by_category и маршрут срочнее потолка (по порядку ROUTES) -> потолок
    ...


@dataclass(frozen=True)
class Notification:
    group: str
    severity: str
    route: str
    reason: str
    alerts: tuple[Alert, ...]
    suppressed: int = 0


@dataclass
class _KeyState:
    first_seen: float
    last_seen: float
    last_notified: float
    severity: str
    count: int = 1
    suppressed: int = 0


def default_group(alert: Alert) -> str:
    return f"{alert.category}:{alert.rule}"


class AlertManager:
    """Дедупликация по ключу, cooldown, эскалация по severity и группировка срезов в одно уведомление."""

    def __init__(
        self,
        clock: ClockFn,
        *,
        cooldown_s: float = 3600.0,
        resolve_after_s: float = 7200.0,
        group_by: Callable[[Alert], str] = default_group,
        policy: RoutingPolicy = DEFAULT_ROUTING,
    ) -> None:
        if cooldown_s < 0 or resolve_after_s < 0:
            raise ValueError("cooldown_s and resolve_after_s must be >= 0")
        self._clock = clock
        self.cooldown_s = cooldown_s
        self.resolve_after_s = resolve_after_s
        self._group_by = group_by
        self._policy = policy
        self._states: dict[str, _KeyState] = {}

    def active(self) -> list[str]:
        return sorted(self._states)

    @property
    def suppressed_total(self) -> int:
        return sum(s.suppressed for s in self._states.values())

    def process(self, alerts: Iterable[Alert]) -> list[Notification]:
        # Один вызов — один проход проверки правил. Возвращает уведомления, которые нужно отправить.
        # TODO: now = clock(); состояния ключей, не виденных дольше resolve_after_s (now - last_seen > resolve_after_s), забыть
        #       (алерт «закрылся»: следующий — снова новый)
        # TODO: повторы ключа внутри вызова схлопнуть: остаётся алерт с наибольшей severity
        # TODO: ключа нет в состоянии -> NOTIFY_NEW, отправить; ключ есть: обновить last_seen и count; severity выше
        #       отправленной -> NOTIFY_ESCALATED (cooldown игнорируется); иначе now - last_notified >= cooldown_s ->
        #       NOTIFY_REMINDER; иначе подавить (suppressed += 1)
        # TODO: при отправке: last_notified = now; severity в состоянии = severity алерта (при REMINDER — текущая)
        # TODO: отправляемые алерты сгруппировать по self._group_by(alert) в ОДНО Notification на группу: severity — максимум,
        #       route — самый срочный из route_for(severity, category, policy), reason — самая важная (escalated > new > reminder),
        #       alerts — по возрастанию key, suppressed — сколько алертов этой группы подавлено в этом вызове
        # TODO: группа, где все алерты подавлены, уведомления не даёт; результат — по убыванию срочности route, затем по group
        ...


# --- Единый дашборд -------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class DashboardRow:
    name: str
    value: str
    status: str  # STATUS_OK / STATUS_ALERT / STATUS_NO_DATA
    note: str = ""


@dataclass(frozen=True)
class DashboardSection:
    title: str
    rows: tuple[DashboardRow, ...]


@dataclass(frozen=True)
class Dashboard:
    generated_at: float
    sections: tuple[DashboardSection, ...]
    alerts: tuple[Alert, ...] = ()

    def section(self, title: str) -> DashboardSection | None:
        return next((s for s in self.sections if s.title == title), None)


SECTION_QUALITY = "Качество"
SECTION_LATENCY = "Задержка"
SECTION_COST = "Стоимость"
SECTION_PIPELINE = "Конвейер оценки"


def build_dashboard(
    *,
    now: float,
    quality: Sequence[RuleResult] = (),
    burns: Sequence[BurnResult] = (),
    slo: SLOReport | None = None,
    anomalies: Sequence[Anomaly] = (),
    pipeline: Sequence[PipelineResult] = (),
    alerts: Sequence[Alert] = (),
) -> Dashboard:
    # Четыре секции в порядке SECTION_QUALITY, SECTION_LATENCY, SECTION_COST, SECTION_PIPELINE.
    # TODO: качество — по правилу (rule.name) берём результаты ячейки DIM_ALL и из них последний по window_start; строка:
    #       name = rule.metric, value = "0.84 [0.78; 0.89] n=60"; firing -> STATUS_ALERT, ok -> STATUS_OK,
    #       insufficient -> STATUS_NO_DATA, value "n=15 < 30", note = reason
    # TODO: burn-результаты — строки той же секции: name = "<slo.name> burn <policy.name>", value = "2.0x / 1.0x" (long / short;
    #       None -> "-"), статус по state
    # TODO: задержка — по SLOResult из slo.results: name = slo (+ " [dimension=value]", если не all), value = "1.20 с / 2.00 с"
    #       (observed / threshold), violated -> ALERT, ok -> OK, insufficient_data -> NO_DATA с value "n=5 < 20"
    # TODO: стоимость — по аномалии строка со статусом ALERT: name = "tenant=a,feature=b" (labels), value = "1 200 ₽ (baseline 300 ₽)";
    #       аномалий нет -> одна строка "аномалий расхода" / "нет" / STATUS_OK
    # TODO: конвейер — по PipelineResult: name = check, value = reason, статус по state
    # TODO: секция без строк получает одну строку ("—", "нет данных", STATUS_NO_DATA)
    ...


_TAGS = {STATUS_OK: "OK", STATUS_ALERT: "ALERT", STATUS_NO_DATA: "NO DATA"}


def render_dashboard(dashboard: Dashboard) -> str:
    # Текстовый рендер. Формат (строки через "\n", без пустых строк):
    #   Дашборд: качество, задержка, стоимость @ <generated_at:.0f>
    #   [<заголовок секции>]
    #     [<ТЕГ>] <name>: <value>[ — <note>]       (ТЕГ: OK / ALERT / NO DATA)
    #   ...
    #   Активные алерты: <число>
    #     [<severity>] <key>: <summary>             (алертов нет — одна строка "  нет")
    # TODO: собрать строки по формату выше
    ...
