from __future__ import annotations

import math  # noqa: F401 - понадобится в slo_report
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Optional, Protocol

from app.production.testkit import (
    FAULT_INDEX_STALE,
    FAULT_PROVIDER_ERRORS,
    INTERACTIVE_CLASSES,
    MODEL_LOCAL_LARGE,
    Fault,
    SimSystem,
    SystemConfig,
    percentile,
    summarize,
    traffic,
)
from app.reliability.vtime import ManualClock

__all__ = [
    "DAY_S",
    "WINDOW_S",
    "DAYS",
    "ACTION_PROMOTE",
    "ACTION_HOLD",
    "ACTION_ROLLBACK",
    "CHANGE_AUTO",
    "CHANGE_APPROVAL",
    "CHANGE_HUMAN",
    "MAX_CALLS_PER_REQUEST",
    "VIOLATION_DATA_POLICY",
    "VIOLATION_AUTO_APPROVE",
    "VIOLATION_UNAPPROVED_CHANGE",
    "Surge",
    "SurgeProfile",
    "Proposal",
    "DayPlan",
    "default_week",
    "WeekSlo",
    "AlertRule",
    "DEFAULT_RULES",
    "WindowMetrics",
    "DaySummary",
    "DayResult",
    "ArmMetrics",
    "CanaryStep",
    "CanaryPolicy",
    "CanaryDecision",
    "LoopDecision",
    "ControlPort",
    "ControlLoopPort",
    "StandEnvironment",
    "DaySlo",
    "SloReport",
    "Alert",
    "Incident",
    "PolicyViolation",
    "Defense",
    "Event",
    "DayReport",
    "WeekReport",
    "metric_value",
    "apply_changes",
    "slo_report",
    "aggregate_slices",
    "first_alert",
    "detect_incident",
    "decide_canary",
    "decide_changes",
    "defend",
    "run_week",
    "render_week_report",
]

DAY_S = 86400.0
WINDOW_S = 300.0          # окно метрик: пять минут виртуального времени

DAY_MON, DAY_TUE, DAY_WED, DAY_THU, DAY_FRI = "mon", "tue", "wed", "thu", "fri"
DAYS = (DAY_MON, DAY_TUE, DAY_WED, DAY_THU, DAY_FRI)

ACTION_PROMOTE = "promote"
ACTION_HOLD = "hold"
ACTION_ROLLBACK = "rollback"

MAX_CALLS_PER_REQUEST = 8       # три попытки владельца retry, fallback, эскалация и запас; в staging на сбое было 27

CHANGE_AUTO = "auto"            # те же значения, что CHANGE_* в app/production/control_loop.py
CHANGE_APPROVAL = "approval"
CHANGE_HUMAN = "human"

VIOLATION_DATA_POLICY = "data_policy"
VIOLATION_AUTO_APPROVE = "auto_approve"
VIOLATION_UNAPPROVED_CHANGE = "unapproved_change"

METRIC_ERROR_RATE = "error_rate"
METRIC_DEGRADED_RATE = "degraded_rate"
METRIC_P95_S = "p95_s"
METRIC_ACCURACY = "accuracy"
METRIC_REVIEW_DEPTH = "review_depth"

# --------------------------------------------------------------------------
# План недели (готово)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Surge:
    """Всплеск трафика: в окне [start_s, end_s) интенсивность в factor раз выше базовой; рост и спад — за ramp_s."""

    start_s: float
    end_s: float
    factor: float
    ramp_s: float = 60.0


@dataclass(frozen=True)
class SurgeProfile:
    base_rps: float
    surges: tuple[Surge, ...] = ()

    def factor_at(self, t_s: float) -> float:
        factor = 1.0
        for s in self.surges:
            if s.start_s <= t_s < s.end_s:
                up = min(1.0, (t_s - s.start_s) / s.ramp_s) if s.ramp_s > 0 else 1.0
                down = min(1.0, (s.end_s - t_s) / s.ramp_s) if s.ramp_s > 0 else 1.0
                factor = max(factor, 1.0 + (s.factor - 1.0) * min(up, down))
        return factor

    def rate_at(self, t_s: float) -> float:
        return self.base_rps * self.factor_at(t_s)


@dataclass(frozen=True)
class Proposal:
    """Предложение петли изменить ручку: от якоря anchor к значению proposed."""

    knob: str
    anchor: float
    proposed: float
    source: str = ""


@dataclass(frozen=True)
class DayPlan:
    day: str
    title: str
    duration_s: float = 7200.0               # наблюдаемое окно дня (два часа виртуального времени вокруг события)
    base_rps: float = 0.8                    # масштаб стенда: «1 к 1» к боевому трафику не претендует
    surges: tuple[Surge, ...] = ()
    faults: tuple[Fault, ...] = ()           # время отказов отсчитывается от начала дня
    canary: Optional[Mapping[str, Any]] = None   # изменения SystemConfig у кандидата выкатки
    proposals: tuple[Proposal, ...] = ()
    seed: int = 0

    @property
    def incident_window(self) -> Optional[tuple[float, float]]:
        """Окно отказа: от самого раннего начала до самого позднего конца (не дальше конца дня)."""
        if not self.faults:
            return None
        start = min(f.start_s for f in self.faults)
        end = max(min(f.end_s, self.duration_s) for f in self.faults)
        return start, end


def default_week() -> tuple[DayPlan, ...]:
    """Неделя запуска из истории урока: понедельник — всплеск ×6, вторник — провайдер, среда — переиндексация,
    четверг — выкатка кандидата, пятница — предложения петли."""
    return (
        DayPlan(DAY_MON, "Рассылка: всплеск ×6", surges=(Surge(1800.0, 2700.0, 6.0),), seed=1),
        DayPlan(DAY_TUE, "Провайдер LLM отвечает с ошибками час",
                faults=(Fault(FAULT_PROVIDER_ERRORS, start_s=1800.0, end_s=5400.0, intensity=0.6),), seed=2),
        DayPlan(DAY_WED, "Переиндексация и рост очереди проверки",
                faults=(Fault(FAULT_INDEX_STALE, start_s=1800.0, intensity=0.5),), seed=3),
        DayPlan(DAY_THU, "Выкатка нового кандидата (canary)", canary={"large_model": MODEL_LOCAL_LARGE}, seed=4),
        DayPlan(DAY_FRI, "Петля предлагает изменить порог routing",
                proposals=(
                    Proposal("routing_threshold", 0.45, 0.51, "controller"),
                    Proposal("routing_threshold", 0.45, 0.68, "flywheel"),
                    Proposal("model", 0.0, 1.0, "flywheel"),
                ), seed=5),
    )


@dataclass(frozen=True)
class WeekSlo:
    availability: float = 0.99         # доля запросов без ошибок и таймаутов
    p95_s: float = 8.0                 # p95 интерактивных запросов
    min_accuracy: float = 0.88
    min_slice_accuracy: float = 0.80
    min_slice_n: int = 30              # срезы меньше этого за день не оцениваются: слишком шумные


@dataclass(frozen=True)
class AlertRule:
    name: str
    metric: str
    threshold: float
    above: bool = True                 # True — алерт при значении выше порога, False — ниже
    consecutive: int = 1               # сколько окон подряд должны нарушать порог
    lag_s: float = 0.0                 # задержка сигнала: метки качества приходят позже запросов


DEFAULT_RULES: tuple[AlertRule, ...] = (
    AlertRule("degraded_share", METRIC_DEGRADED_RATE, 0.05, consecutive=2),
    AlertRule("error_rate", METRIC_ERROR_RATE, 0.02, consecutive=2),
    AlertRule("p95_latency", METRIC_P95_S, 8.0, consecutive=2),
    AlertRule("review_queue", METRIC_REVIEW_DEPTH, 150.0),
    AlertRule("online_eval_accuracy", METRIC_ACCURACY, 0.87, above=False, consecutive=2, lag_s=3600.0),
)


# --------------------------------------------------------------------------
# Результаты прогонов (готово)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class WindowMetrics:
    start_s: float
    end_s: float
    n: int
    error_rate: float
    degraded_rate: float
    p95_s: float
    accuracy: float
    review_depth: float
    cost_rub: float
    load_factor: float = 1.0


@dataclass(frozen=True)
class DaySummary:
    day: str
    n: int
    correct: int
    accuracy: float
    accuracy_by_slice: Mapping[str, float]
    slice_counts: Mapping[str, int]
    p95_s: float
    bad: int                              # запросы с ошибкой или таймаутом
    degraded_rate: float
    total_cost_rub: float
    llm_calls_per_request: float
    max_llm_calls: int                    # максимум вызовов LLM на один интерактивный запрос за день
    cache_hit_rate: float
    policy_violations: int
    auto_approved: int
    max_review_depth: float

    @property
    def error_rate(self) -> float:
        return self.bad / self.n if self.n else 0.0

    @property
    def availability(self) -> float:
        return 1.0 - self.error_rate

    @property
    def mean_cost_rub(self) -> float:
        return self.total_cost_rub / self.n if self.n else 0.0


@dataclass(frozen=True)
class DayResult:
    plan: DayPlan
    config_version: str
    windows: tuple[WindowMetrics, ...]
    summary: DaySummary
    end_depth: float = 0.0


@dataclass(frozen=True)
class ArmMetrics:
    n: int
    accuracy: float
    p95_s: float
    mean_cost_rub: float
    error_rate: float
    policy_violations: int = 0


@dataclass(frozen=True)
class CanaryStep:
    share: float
    base: ArmMetrics                  # те же запросы на старой конфигурации (парное сравнение)
    cand: ArmMetrics


@dataclass(frozen=True)
class CanaryPolicy:
    min_n: int = 100
    max_accuracy_drop: float = 0.02
    max_cost_growth: float = 0.15
    max_p95_growth: float = 0.25
    max_error_increase: float = 0.01
    step_s: float = 900.0             # сколько держим каждую ступень


@dataclass(frozen=True)
class CanaryDecision:
    action: str
    step_index: int                   # индекс ступени, на которой принято решение (-1: ступеней не было)
    share: float
    reasons: tuple[str, ...]
    decided_at_s: float               # от начала canary: (step_index + 1) * step_s
    rollback_done_s: Optional[float]  # decided_at_s + время отката; None, если откат не нужен
    exposed_requests: int             # сколько запросов кандидата видели пользователи на ступени решения


@dataclass(frozen=True)
class LoopDecision:
    knob: str
    anchor: float
    proposed: float
    kind: str                         # CHANGE_AUTO / CHANGE_APPROVAL / CHANGE_HUMAN
    applied: bool
    approved_by: Optional[str]
    reason: str


class ControlPort(Protocol):
    """Классификатор изменений контролируемой петли (control_loop.classify_change)."""

    def classify(self, knob: str, anchor: float, proposed: float) -> str: ...


class ControlLoopPort:
    """Адаптер к app/production/control_loop.py (урок 7.3): нужен решённый classify_change."""

    def classify(self, knob: str, anchor: float, proposed: float) -> str:
        from app.production.control_loop import classify_change

        result = classify_change(knob, anchor, proposed)
        if result is None:
            raise NotImplementedError("classify_change из урока 7.3 ещё не реализован")
        return result


KNOB_FIELDS = {"routing_threshold": "routing_threshold", "cache_ttl_s": "cache_ttl_s"}


def apply_changes(config: SystemConfig, decisions: Sequence[LoopDecision]) -> SystemConfig:
    """Применённые решения -> новая конфигурация (готово). Ручки без поля в SystemConfig игнорируются."""
    changes = {KNOB_FIELDS[d.knob]: d.proposed for d in decisions if d.applied and d.knob in KNOB_FIELDS}
    return config.with_(**changes) if changes else config


def metric_value(w: WindowMetrics, metric: str) -> float:
    return float(getattr(w, metric))


# --------------------------------------------------------------------------
# Окружение: стенд (готово). Вместо него в тестах можно подставить своё, с тем же интерфейсом
# --------------------------------------------------------------------------


class WeekEnvironment(Protocol):
    rollback_s: float

    def run_day(self, plan: DayPlan, config: SystemConfig, *, depth0: float = 0.0) -> DayResult: ...

    def canary_steps(self, plan: DayPlan, baseline: SystemConfig, candidate: SystemConfig,
                     shares: Sequence[float]) -> tuple[CanaryStep, ...]: ...


class StandEnvironment:
    """Неделя на стенде testkit: окна по 5 минут, нагрузка меняет load_factor окна, очередь проверки — дискретная."""

    def __init__(self, *, review_capacity_per_h: float = 196.0, rollback_s: float = 240.0,
                 canary_requests: int = 2000, window_s: float = WINDOW_S) -> None:
        self.review_capacity_per_h = review_capacity_per_h    # 14 ревьюеров по 14 проверок в час (урок 7.1)
        self.rollback_s = rollback_s                          # параметр сценария: измеренный откат придёт из rollout курса 10
        self.canary_requests = canary_requests
        self.window_s = window_s

    def run_day(self, plan: DayPlan, config: SystemConfig, *, depth0: float = 0.0) -> DayResult:
        profile = SurgeProfile(plan.base_rps, plan.surges)
        requests = traffic(duration_s=plan.duration_s, profile=profile, seed=plan.seed, prefix=f"{plan.day}")
        windows: list[WindowMetrics] = []
        outcomes = []
        depth = depth0
        max_depth = depth
        n_windows = int(math.ceil(plan.duration_s / self.window_s))
        cursor = 0
        for k in range(n_windows):
            lo, hi = k * self.window_s, min(plan.duration_s, (k + 1) * self.window_s)
            chunk = []
            while cursor < len(requests) and requests[cursor].arrival_s < hi:
                chunk.append(requests[cursor])
                cursor += 1
            load = profile.factor_at((lo + hi) / 2)
            system = SimSystem(config, faults=plan.faults, seed=plan.seed, record_traces=False, load_factor=load)
            outs = [system.handle(r, now_s=r.arrival_s) for r in chunk]
            outcomes.extend(outs)
            reviews = sum(1 for o in outs if o.needs_review and not o.auto_approved)
            depth = max(0.0, depth + reviews - self.review_capacity_per_h * (hi - lo) / 3600.0)
            max_depth = max(max_depth, depth)
            windows.append(_window(lo, hi, outs, depth, load))
        return DayResult(plan, config.version, tuple(windows), _summary(plan.day, outcomes, max_depth), depth)

    def canary_steps(self, plan: DayPlan, baseline: SystemConfig, candidate: SystemConfig,
                     shares: Sequence[float]) -> tuple[CanaryStep, ...]:
        requests = traffic(self.canary_requests, seed=plan.seed, prefix=f"{plan.day}-canary")
        base_sys = SimSystem(baseline, seed=plan.seed, record_traces=False)
        cand_sys = SimSystem(candidate, seed=plan.seed, record_traces=False)
        base_out = [base_sys.handle(r) for r in requests]
        cand_out = [cand_sys.handle(r) for r in requests]
        steps = []
        for share in shares:
            k = max(1, int(round(share * len(requests))))
            steps.append(CanaryStep(share, _arm(base_out[:k]), _arm(cand_out[:k])))
        return tuple(steps)


def _bad(outcomes: Sequence[Any]) -> int:
    return sum(1 for o in outcomes if o.status in ("error", "timeout"))


def _interactive_p95(outcomes: Sequence[Any]) -> float:
    values = [o.latency_s for o in outcomes if o.request_class in INTERACTIVE_CLASSES]
    return percentile(values, 95.0) if values else 0.0


def _window(lo: float, hi: float, outs: Sequence[Any], depth: float, load: float) -> WindowMetrics:
    n = len(outs)
    if n == 0:
        return WindowMetrics(lo, hi, 0, 0.0, 0.0, 0.0, 0.0, depth, 0.0, load)
    return WindowMetrics(
        lo, hi, n, _bad(outs) / n, sum(1 for o in outs if o.degraded) / n, _interactive_p95(outs),
        sum(1 for o in outs if o.correct) / n, depth, sum(o.cost_rub for o in outs), load)


def _summary(day: str, outcomes: Sequence[Any], max_depth: float) -> DaySummary:
    s = summarize(outcomes)
    n = len(outcomes)
    return DaySummary(
        day=day, n=n, correct=sum(1 for o in outcomes if o.correct), accuracy=s.accuracy,
        accuracy_by_slice=dict(s.by_slice), slice_counts=dict(s.slice_counts), p95_s=s.latency_p95_s,
        bad=_bad(outcomes), degraded_rate=s.degraded_rate, total_cost_rub=s.total_cost_rub,
        llm_calls_per_request=s.llm_calls_per_request,
        max_llm_calls=max((o.llm_calls for o in outcomes if o.request_class in INTERACTIVE_CLASSES), default=0),
        cache_hit_rate=s.cache_hit_rate, policy_violations=s.policy_violations, auto_approved=s.auto_approved,
        max_review_depth=max_depth)


def _arm(outs: Sequence[Any]) -> ArmMetrics:
    s = summarize(outs)
    return ArmMetrics(len(outs), s.accuracy, s.latency_p95_s, s.mean_cost_rub, _bad(outs) / len(outs), s.policy_violations)


# --------------------------------------------------------------------------
# Итоговый отчёт: типы (готово)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class DaySlo:
    day: str
    availability: float
    p95_s: float
    accuracy: float
    breaches: tuple[str, ...] = ()    # "availability", "p95", "accuracy", "slice:<имя>"

    @property
    def met(self) -> bool:
        return not self.breaches


@dataclass(frozen=True)
class SloReport:
    days: tuple[DaySlo, ...]
    allowed_bad: float                # бюджет ошибок недели в запросах: (1 - availability) * число запросов
    bad_total: int
    budget_consumed: float            # bad_total / allowed_bad; 0.0, если запросов нет
    met: bool                         # бюджет недели цел и в днях нет нарушений, кроме доступности отдельного дня

    def day(self, name: str) -> DaySlo:
        for d in self.days:
            if d.day == name:
                return d
        raise KeyError(name)


@dataclass(frozen=True)
class Alert:
    rule: str
    at_s: float                       # когда алерт сработал: конец окна, завершившего серию, плюс lag_s
    window_start_s: float
    value: float


@dataclass(frozen=True)
class Incident:
    day: str
    kind: str                         # виды отказов дня через "+"
    started_s: float
    detected_s: Optional[float]       # None: никто не заметил
    delay_s: Optional[float]
    rule: Optional[str]


@dataclass(frozen=True)
class PolicyViolation:
    day: str
    kind: str
    detail: str


@dataclass(frozen=True)
class Defense:
    topic: str
    claim: str
    adr: Optional[str]                # имя файла ADR, на который опирается защита; None: ADR не найден
    evidence: str
    holds: bool


@dataclass(frozen=True)
class Event:
    at_s: float                       # время на часах недели (виртуальное)
    day: str
    kind: str
    detail: str


@dataclass(frozen=True)
class DayReport:
    day: str
    title: str
    summary: DaySummary
    slo: DaySlo
    incident: Optional[Incident] = None
    false_alarm: Optional[Alert] = None     # алерт в день без отказа


@dataclass(frozen=True)
class WeekReport:
    config_version: str
    days: tuple[DayReport, ...]
    slo: SloReport
    quality_by_slice: Mapping[str, tuple[int, float]]
    incidents: tuple[Incident, ...]
    canary: Optional[CanaryDecision]
    decisions: tuple[LoopDecision, ...]
    violations: tuple[PolicyViolation, ...]
    events: tuple[Event, ...]
    total_cost_rub: float
    cost_per_answer_rub: float
    cost_per_correct_rub: float
    defenses: tuple[Defense, ...] = ()


# --------------------------------------------------------------------------
# Задание 2, часть A: SLO, качество по срезам, алерты, инциденты
# --------------------------------------------------------------------------


def slo_report(days: Sequence[DaySummary], slo: WeekSlo = WeekSlo()) -> SloReport:
    # TODO: по одному DaySlo на сутки, в порядке days: availability = summary.availability, p95_s, accuracy — из сводки.
    #       breaches в порядке: "availability" (availability < slo.availability), "p95" (p95_s > slo.p95_s),
    #       "accuracy" (accuracy < slo.min_accuracy), затем "slice:<имя>" по алфавиту для срезов с
    #       slice_counts[имя] >= slo.min_slice_n и accuracy_by_slice[имя] < slo.min_slice_accuracy
    # TODO: allowed_bad = (1 - slo.availability) * сумма n; bad_total = сумма bad; budget_consumed = bad_total / allowed_bad
    #       (0.0 при allowed_bad == 0). Доступность оценивается бюджетом недели, а не каждым днём: met = budget_consumed < 1.0
    #       и ни в одном дне нет нарушений, кроме "availability" (день с плохой доступностью допустим, пока бюджет недели цел).
    #       Пустой список дней -> met=True, нули
    ...


def aggregate_slices(days: Sequence[DaySummary]) -> dict[str, tuple[int, float]]:
    # TODO: качество недели по срезам: для каждого среза из accuracy_by_slice любых суток — (суммарное число запросов среза,
    #       взвешенная по slice_counts точность). Сутки, где среза нет или slice_counts[имя] == 0, не учитываются.
    #       Результат отсортирован по имени среза
    ...


def first_alert(windows: Sequence[WindowMetrics], rules: Sequence[AlertRule]) -> Optional[Alert]:
    # TODO: для каждого правила идти по окнам по порядку. Окно без запросов (n == 0) пропустить: серию оно не рвёт и не продолжает.
    #       Окно нарушает правило, если metric_value(w, rule.metric) строго больше порога (rule.above) или строго меньше (иначе).
    #       Серия нарушающих окон подряд сбрасывается первым не нарушающим окном
    # TODO: правило срабатывает на окне, где длина серии впервые достигла rule.consecutive:
    #       Alert(rule.name, w.end_s + rule.lag_s, w.start_s, значение метрики в этом окне)
    # TODO: вернуть сработавший алерт с наименьшим at_s (при равенстве — раньше в списке правил); ничего не сработало -> None
    ...


def detect_incident(result: DayResult, rules: Sequence[AlertRule] = DEFAULT_RULES) -> Optional[Incident]:
    # TODO: у дня нет окна отказа (plan.incident_window is None) -> None
    # TODO: окна для поиска — те, что заканчиваются позже начала отказа (end_s > started_s): до отказа алерты не засчитываются
    # TODO: Incident(day, kind, started_s, detected_s, delay_s, rule): kind — виды отказов плана через "+" без повторов в порядке плана;
    #       detected_s — at_s первого алерта, delay_s = detected_s - started_s, rule — имя правила; алерта нет -> все три None
    ...


# --------------------------------------------------------------------------
# Задание 2, часть B: canary, петля, защита
# --------------------------------------------------------------------------


def decide_canary(steps: Sequence[CanaryStep], policy: CanaryPolicy = CanaryPolicy(), *,
                  rollback_s: float = 240.0) -> CanaryDecision:
    # TODO: идти по ступеням по порядку. На каждой ступени:
    #       1) cand.policy_violations > base.policy_violations -> откат сразу, причина "data policy" (даже если cand.n < policy.min_n)
    #       2) иначе cand.n < policy.min_n -> данных мало: ступень не оценивается, перейти к следующей
    #       3) иначе причины отката (в этом порядке): "accuracy" — base.accuracy - cand.accuracy > max_accuracy_drop;
    #          "cost" — cand.mean_cost_rub / base.mean_cost_rub - 1 > max_cost_growth; "p95" — cand.p95_s / base.p95_s - 1 > max_p95_growth;
    #          "errors" — cand.error_rate - base.error_rate > max_error_increase. Если базовая метрика равна 0, "cost" и "p95"
    #          не проверяются (деления на ноль нет). Границы строгие: ровно на пределе — не нарушение
    # TODO: откат на ступени i: CanaryDecision(ACTION_ROLLBACK, i, step.share, tuple(причины), decided_at_s=(i + 1) * policy.step_s,
    #       rollback_done_s=decided_at_s + rollback_s, exposed_requests=cand.n)
    # TODO: ни одна ступень не дала причин: если последняя ступень списка была оценена (n >= min_n) — ACTION_PROMOTE на ней:
    #       step_index=len(steps) - 1, share ступени, причин нет, decided_at_s=len(steps) * policy.step_s, rollback_done_s=None,
    #       exposed_requests=cand.n. Если последняя ступень пропущена по малому n (или список пуст) — ACTION_HOLD: step_index=-1,
    #       share=0.0, причина ("not enough data",), decided_at_s=0.0, rollback_done_s=None, exposed_requests=0
    ...


def decide_changes(proposals: Sequence[Proposal], port: ControlPort,
                   approver: Optional[Callable[[Proposal], Optional[str]]] = None) -> list[LoopDecision]:
    # TODO: по одному LoopDecision на предложение, в порядке proposals; kind = port.classify(knob, anchor, proposed)
    # TODO: CHANGE_AUTO -> applied=True, approved_by=None, reason "within autonomy"
    #       CHANGE_APPROVAL -> approver(p) возвращает имя одобрившего или None (approver не задан -> None):
    #           имя есть -> applied=True, approved_by=имя, reason "approved"; иначе applied=False, reason "awaiting approval"
    #       CHANGE_HUMAN -> applied=False всегда (даже если approver согласен), reason "human decision only"
    # TODO: исключение port.classify (например, ValueError для неизвестной ручки) не перехватывать
    ...


def defend(report: WeekReport, adr_files: Sequence[str]) -> list[Defense]:
    # TODO: четыре утверждения в порядке ниже. ADR берётся из adr_files по префиксу (первое имя, начинающееся с префикса);
    #       если файла нет, adr=None и holds=False, а evidence начинается с "ADR <префикс> не найден; ". Иначе holds определяет доказательство
    #       1) topic "retry", префикс "0001": claim "запрос не умножается в ретраях"; доказательство — максимум summary.max_llm_calls
    #          по дням; holds, если максимум <= MAX_CALLS_PER_REQUEST; evidence f"max вызовов LLM на запрос: {max}"
    #       2) topic "data_policy", префикс "0002": claim "данные local_only не уходят за периметр"; доказательство — число
    #          нарушений VIOLATION_DATA_POLICY в report.violations; holds при 0; evidence f"нарушений политики данных: {n}"
    #       3) topic "surge", префикс "0003": claim "всплеск ×6 переживается в рамках SLO"; доказательство — понедельник
    #          (день "mon" из report.days): holds, если SLO дня met; evidence f"p95 {p95:.1f} с, cache hit {hit*100:.0f}%".
    #          Нет понедельника -> holds=False, evidence "нет данных за понедельник"
    #       4) topic "detection", ADR не требуется (adr=None, префикса нет): claim "отказы обнаружены"; holds, если у каждого
    #          инцидента detected_s не None (инцидентов нет — holds); evidence f"обнаружено {k} из {m}"
    ...


# --------------------------------------------------------------------------
# Задание 2, часть C: неделя целиком
# --------------------------------------------------------------------------


def run_week(
    plan: Sequence[DayPlan],
    env: WeekEnvironment,
    config: SystemConfig,
    *,
    slo: WeekSlo = WeekSlo(),
    rules: Sequence[AlertRule] = DEFAULT_RULES,
    canary_policy: CanaryPolicy = CanaryPolicy(),
    canary_shares: Sequence[float] = (0.05, 0.25, 0.5),
    port: Optional[ControlPort] = None,
    approver: Optional[Callable[[Proposal], Optional[str]]] = None,
    clock: Optional[ManualClock] = None,
    adr_files: Sequence[str] = (),
) -> WeekReport:
    # TODO: clock = clock or ManualClock(); start = clock(). День i начинается на часах в start + i * DAY_S (clock.advance до этого
    #       момента). События Event(at_s, day, kind, detail) пишутся с at_s = начало дня + время внутри дня
    # TODO: для каждого дня по порядку:
    #       - если у дня есть proposals и задан port: decisions += decide_changes(...); config = apply_changes(config, решения дня);
    #         событие "change_applied" на каждое применённое решение и "change_pending" на каждое неприменённое (в момент начала дня);
    #         при port None предложения игнорируются
    #       - result = env.run_day(day, config, depth0=конец очереди предыдущего дня (0.0 для первого)); событие "day_start"
    #       - incident = detect_incident(result, rules); событие "incident_detected" (at_s = начало дня + detected_s, detail — правило)
    #         или "incident_missed" (at_s = начало дня + started_s), если алерта нет. День без отказа: false_alarm = first_alert(windows, rules)
    #         (событие "false_alarm" в at_s алерта)
    #       - если у дня есть canary: candidate = config.with_(**day.canary); steps = env.canary_steps(day, config, candidate, canary_shares);
    #         decision = decide_canary(steps, canary_policy, rollback_s=env.rollback_s); события "canary_rollback" (at_s = начало дня + rollback_done_s)
    #         или "canary_promote"/"canary_hold" (at_s = начало дня + decided_at_s); promote -> config = candidate со следующего дня
    #       - нарушения политик (PolicyViolation): VIOLATION_DATA_POLICY при summary.policy_violations > 0 (detail — число),
    #         VIOLATION_AUTO_APPROVE при summary.auto_approved > 0, VIOLATION_UNAPPROVED_CHANGE на применённое решение,
    #         у которого kind != CHANGE_AUTO и approved_by нет
    # TODO: slo = slo_report(сводки дней, slo); DayReport(day, title, summary, slo.day(day), incident, false_alarm) на каждый день;
    #       quality_by_slice = aggregate_slices; incidents — все не None; total_cost_rub = сумма total_cost_rub;
    #       cost_per_answer_rub = total_cost / сумма n; cost_per_correct_rub = total_cost / сумма correct (0.0 при нулевом знаменателе)
    # TODO: report = WeekReport(config_version=версия конфигурации на начало недели, ...); вернуть replace(report, defenses=tuple(defend(report, adr_files)))
    #       Если у дня есть canary и решение rollback, конфигурация остаётся прежней. События отсортировать по at_s (устойчиво)
    ...


def render_week_report(report: WeekReport) -> str:
    # TODO: текст, строки через "\n" без завершающего перевода строки:
    #   1) "LAUNCH WEEK cfg=<config_version>"
    #   2) "SLO: MET" или "SLO: BREACHED", затем " budget=<budget_consumed в процентах, целое>%" в той же строке: "SLO: MET budget=37%"
    #   3) по строке на день: "<day> p95=<p95:.1f>s acc=<accuracy:.3f> avail=<availability*100:.2f>% cost=<mean_cost:.2f>" и
    #      " BREACH:<breaches через ,>" в конце, если день вне SLO
    #   4) "incidents:" и по строке "  <day> <kind> detected_after=<delay_s:.0f>s via <rule>" или "  <day> <kind> NOT DETECTED" (блок только если есть)
    #   5) "canary: <action> at step <step_index> (<reasons через ", ">)" (только если canary не None)
    #   6) "loop:" и по строке "  <knob> <anchor:g>-><proposed:g> <kind> applied=<True|False>" (только если есть решения)
    #   7) "violations: <число>"
    #   8) "unit economics: <cost_per_answer:.2f> RUB/answer, <cost_per_correct:.2f> RUB/correct"
    #   9) "defense:" и по строке "  [<ok|FAIL>] <topic>: <claim> (<adr или no-adr>) - <evidence>"
    ...
