from __future__ import annotations

import math
import re
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

from app.observability.tracing import ATTR_COST_RUB, ATTR_INPUT_TOKENS, ATTR_OUTPUT_TOKENS, Trace
from app.production import telemetry
from app.production import testkit as tk
from app.production.contracts import RULE_MONEY, RULE_TOKENS, BudgetExhausted

__all__ = [
    # константы
    "SOURCE_TRACE",
    "SOURCE_ALERT",
    "KIND_LOOP_STARTED",
    "KIND_COST_MILESTONE",
    "KIND_ALERT_FIRED",
    "KIND_ALERT_RESOLVED",
    "KIND_SPEND_STOPPED",
    "ALERT_FIRED",
    "ALERT_RESOLVED",
    "DEFAULT_MIN_STUCK_STEPS",
    "DEFAULT_MILESTONES_RUB",
    "TEMPLATE_PATH",
    "PLACEHOLDERS",
    "TODO_MARK",
    "BLAME_MARKERS",
    "ISSUE_PLACEHOLDER",
    "ISSUE_UNFILLED",
    "ISSUE_BLAME",
    "STOP_STEPS",
    "STOP_STUCK",
    "STOP_TOKENS",
    "STOP_MONEY",
    # данные
    "AgentStep",
    "ToolRun",
    "SpendEvent",
    "AlertEvent",
    "TimelineEvent",
    "Timeline",
    "Impact",
    "IncidentAnalysis",
    "ActionItem",
    "PostmortemInput",
    "CostAlertRule",
    "AgentLimits",
    "GuardVerdict",
    # готовые помощники
    "trace_tenant",
    "trace_request_id",
    "agent_steps",
    "spend_events",
    "detection_delay",
    "analyze_incident",
    "load_template",
    "format_rub",
    "format_duration",
    # задание: анализ инцидента и документ
    "group_runs",
    "find_stuck_run",
    "first_alert",
    "compute_impact",
    "build_timeline",
    "render_postmortem",
    "validate_postmortem",
    # задание: guard бюджета и алерт стоимости
    "CostAlertMonitor",
    "replay_alerts",
    "AgentBudgetGuard",
]

# --- константы (готово, не менять; задание - функции и методы с TODO ниже) ----------------------------------------
SOURCE_TRACE = "trace"
SOURCE_ALERT = "alert"

KIND_LOOP_STARTED = "loop_started"          # первый шаг серии одинаковых вызовов инструмента
KIND_COST_MILESTONE = "cost_milestone"      # накопленный расход цикла пересёк порог
KIND_ALERT_FIRED = "alert_fired"
KIND_ALERT_RESOLVED = "alert_resolved"
KIND_SPEND_STOPPED = "spend_stopped"        # последний расход цикла

ALERT_FIRED = "fired"
ALERT_RESOLVED = "resolved"

DEFAULT_MIN_STUCK_STEPS = 6                 # серия из 6+ подряд одинаковых инструментов считается циклом
DEFAULT_MILESTONES_RUB = (1_000.0, 10_000.0, 100_000.0)

TEMPLATE_PATH = Path(__file__).resolve().parents[2] / "docs" / "postmortems" / "TEMPLATE.md"
PLACEHOLDERS = (
    "title", "severity", "tenant", "summary", "impact", "detection", "timeline",
    "contributing", "worked", "failed", "actions",
)
TODO_MARK = "TODO(команда)"                 # так черновик помечает то, что может написать только команда
BLAME_MARKERS = ("по вине", "виноват", "ошибся", "недосмотрел", "забыл")
ISSUE_PLACEHOLDER = "placeholder"           # в тексте остался {{...}}
ISSUE_UNFILLED = "unfilled"                 # остался TODO_MARK
ISSUE_BLAME = "blame"                       # в тексте поиск виноватого

STOP_STEPS = "steps"
STOP_STUCK = "stuck"
STOP_TOKENS = "tokens"
STOP_MONEY = "money"

_EPS = 1e-9
_TENANT_KEYS = (telemetry.ATTR_TENANT, tk.ATTR_TENANT)    # оба ключа: сегодня равны, но читаем оба на случай старых трейсов
_REQUEST_KEYS = (telemetry.ATTR_REQUEST_ID, tk.ATTR_REQUEST_ID)


# --- данные (готово) ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class AgentStep:
    """Один шаг агента, собранный из трейса: инструмент, время, токены и деньги шага (LLM + инструмент)."""

    step: int
    tool: str
    start_s: float
    end_s: float
    tokens: int
    cost_rub: float


@dataclass(frozen=True)
class ToolRun:
    """Серия подряд идущих шагов с одним и тем же инструментом."""

    tool: str
    steps: tuple[AgentStep, ...]

    @property
    def n(self) -> int:
        return len(self.steps)

    @property
    def start_s(self) -> float:
        return self.steps[0].start_s

    @property
    def end_s(self) -> float:
        return self.steps[-1].end_s

    @property
    def cost_rub(self) -> float:
        return sum(s.cost_rub for s in self.steps)


@dataclass(frozen=True)
class SpendEvent:
    """Расход денег: когда (конец span-а), у какого тенанта, в каком запросе."""

    at_s: float
    tenant: str
    request_id: str
    cost_rub: float


@dataclass(frozen=True)
class AlertEvent:
    """Событие алерта: сработал (fired) или снялся (resolved). tenant=None - алерт на весь счёт."""

    at_s: float
    name: str
    state: str
    tenant: Optional[str] = None
    value_rub: float = 0.0


@dataclass(frozen=True)
class TimelineEvent:
    at_s: float
    source: str
    kind: str
    summary: str


@dataclass(frozen=True)
class Timeline:
    tenant: str
    events: tuple[TimelineEvent, ...]
    started_at: Optional[float]      # начало цикла; None - цикла нет
    ended_at: Optional[float]        # последний расход цикла

    def of_kind(self, kind: str) -> tuple[TimelineEvent, ...]:
        return tuple(e for e in self.events if e.kind == kind)


@dataclass(frozen=True)
class Impact:
    tasks: int                       # задач с циклом
    steps: int                       # шагов в циклах
    wasted_rub: float                # стоимость шагов в циклах
    before_detection_rub: float      # из них потрачено до обнаружения (включительно)
    after_detection_rub: float       # из них потрачено после обнаружения
    detected: bool


@dataclass(frozen=True)
class IncidentAnalysis:
    tenant: str
    timeline: Timeline
    impact: Impact
    detected_by: Optional[AlertEvent]
    detection_delay_s: Optional[float]


@dataclass(frozen=True)
class ActionItem:
    title: str
    owner: str                       # роль или команда, не человек
    check: str                       # чем проверяем, что пункт выполнен
    due: str = ""

    def __post_init__(self) -> None:
        if not self.title.strip() or not self.owner.strip() or not self.check.strip():
            raise ValueError("action item без названия, владельца или проверки не принимается")


@dataclass(frozen=True)
class PostmortemInput:
    """То, что пишет команда: машина не придумает причины и action items."""

    title: str
    severity: str = "SEV2"
    contributing: tuple[str, ...] = ()
    worked: tuple[str, ...] = ()
    failed: tuple[str, ...] = ()
    actions: tuple[ActionItem, ...] = ()


@dataclass(frozen=True)
class CostAlertRule:
    """Алерт стоимости: расход в скользящем окне window_s достиг threshold_rub. tenant=None - весь счёт."""

    name: str
    threshold_rub: float
    window_s: float
    tenant: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("name")
        if not (math.isfinite(self.threshold_rub) and self.threshold_rub > 0):
            raise ValueError("threshold_rub должен быть положительным")
        if not (math.isfinite(self.window_s) and self.window_s > 0):
            raise ValueError("window_s должен быть положительным")


@dataclass(frozen=True)
class AgentLimits:
    """Лимиты одного прогона агента. None - измерение не ограничено (кроме шагов)."""

    max_steps: int
    max_tokens: Optional[int] = None
    max_money_rub: Optional[float] = None
    max_same_tool: Optional[int] = None      # подряд идущих шагов с одним инструментом

    def __post_init__(self) -> None:
        if self.max_steps < 1:
            raise ValueError("max_steps >= 1")
        if self.max_tokens is not None and self.max_tokens < 1:
            raise ValueError("max_tokens >= 1")
        if self.max_money_rub is not None and not self.max_money_rub > 0:
            raise ValueError("max_money_rub > 0")
        if self.max_same_tool is not None and self.max_same_tool < 2:
            raise ValueError("max_same_tool >= 2")


@dataclass(frozen=True)
class GuardVerdict:
    allowed: bool
    reason: Optional[str] = None             # STOP_*; None, если allowed
    detail: str = ""


# --- готовые помощники: атрибуция и форматирование --------------------------------------------------------------
def _number(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return 0.0
    return float(value)


def trace_tenant(trace: Trace) -> str:
    """Тенант запроса: атрибут корня под ключом курса (app.tenant.id) или стенда (app.tenant); "" - не указан."""
    root = trace.root
    spans = [root] if root is not None else []
    spans += [s for s in trace.spans if s is not root]
    for span in spans:
        for key in _TENANT_KEYS:
            value = span.attributes.get(key)
            if isinstance(value, str) and value:
                return value
    return ""


def trace_request_id(trace: Trace) -> str:
    root = trace.root
    if root is not None:
        for key in _REQUEST_KEYS:
            value = root.attributes.get(key)
            if isinstance(value, str) and value:
                return value
    return trace.trace_id


def agent_steps(trace: Trace) -> list[AgentStep]:
    """Шаги агента по порядку: span `agent.step` + стоимость и токены его детей (llm.*, tool.*)."""
    children: dict[str, list] = {}
    for span in trace.spans:
        if span.parent_id:
            children.setdefault(span.parent_id, []).append(span)
    steps = [s for s in trace.spans if s.name == "agent.step"]
    steps.sort(key=lambda s: (_number(s.attributes.get(tk.ATTR_AGENT_STEP)), s.start_time))
    result: list[AgentStep] = []
    for span in steps:
        kids = children.get(span.span_id, [])
        tool = ""
        for kid in kids:
            name = kid.attributes.get(tk.ATTR_TOOL_NAME)
            if isinstance(name, str) and name:
                tool = name
        cost = sum(_number(k.attributes.get(ATTR_COST_RUB)) for k in kids)
        tokens = sum(
            int(_number(k.attributes.get(ATTR_INPUT_TOKENS)) + _number(k.attributes.get(ATTR_OUTPUT_TOKENS)))
            for k in kids
        )
        end = span.end_time if span.end_time is not None else span.start_time
        result.append(AgentStep(int(_number(span.attributes.get(tk.ATTR_AGENT_STEP))), tool, span.start_time,
                                end, tokens, cost))
    return result


def spend_events(traces: Sequence[Trace], tenant: Optional[str] = None) -> list[SpendEvent]:
    """Расходы по времени (конец span-а). Корень не считается, если у запроса есть расходы в дочерних span-ах."""
    events: list[SpendEvent] = []
    for trace in traces:
        owner = trace_tenant(trace)
        if tenant is not None and owner != tenant:
            continue
        rid = trace_request_id(trace)
        root = trace.root
        costed = [s for s in trace.spans if s is not root and _number(s.attributes.get(ATTR_COST_RUB)) > 0]
        if not costed and root is not None and _number(root.attributes.get(ATTR_COST_RUB)) > 0:
            costed = [root]
        for span in costed:
            end = span.end_time if span.end_time is not None else span.start_time
            events.append(SpendEvent(end, owner, rid, _number(span.attributes.get(ATTR_COST_RUB))))
    events.sort(key=lambda e: e.at_s)
    return events


def detection_delay(started_at: Optional[float], alerts: Sequence[AlertEvent], *, tenant: str) -> Optional[float]:
    """Сколько секунд прошло от начала цикла до первого сработавшего алерта; None - не обнаружено."""
    if started_at is None:
        return None
    alert = first_alert(started_at, alerts, tenant=tenant)
    return None if alert is None else alert.at_s - started_at


def format_rub(value: float) -> str:
    """6117.6 -> '6 118 ₽' (округление до рубля, пробел как разделитель тысяч)."""
    return f"{round(value):,}".replace(",", " ") + " ₽"


def format_duration(seconds: float) -> str:
    """623 -> '0:10:23' (часы:минуты:секунды, секунды округляются)."""
    total = max(0, int(round(seconds)))
    return f"{total // 3600}:{total % 3600 // 60:02d}:{total % 60:02d}"


def load_template(path: Optional[Path] = None) -> str:
    return Path(path or TEMPLATE_PATH).read_text(encoding="utf-8")


# --- часть 1. Анализ инцидента по трейсам -------------------------------------------------------------------------
def group_runs(steps: Sequence[AgentStep]) -> list[ToolRun]:
    # TODO: сгруппировать шаги в серии подряд идущих шагов с одним и тем же tool (порядок как во входе)
    # TODO: пустой вход -> []; шаг с пустым tool ("") - серия из одного шага, с соседями не склеивается
    ...


def find_stuck_run(steps: Sequence[AgentStep], min_steps: int = DEFAULT_MIN_STUCK_STEPS) -> Optional[ToolRun]:
    # TODO: min_steps < 2 -> ValueError
    # TODO: первая (по порядку) серия из group_runs, в которой не меньше min_steps шагов (>=); нет такой -> None
    # TODO: серию с пустым tool циклом не считаем
    ...


def first_alert(started_at: float, alerts: Sequence[AlertEvent], *, tenant: str) -> Optional[AlertEvent]:
    # TODO: самый ранний алерт со state == ALERT_FIRED, at_s >= started_at, у которого tenant равен заданному
    #       или None (алерт на весь счёт); нет такого -> None. Порядок входа не гарантирован
    ...


def compute_impact(
    traces: Sequence[Trace],
    *,
    tenant: str,
    detected_at: Optional[float] = None,
    min_stuck_steps: int = DEFAULT_MIN_STUCK_STEPS,
) -> Impact:
    # TODO: для каждого трейса тенанта (trace_tenant) взять find_stuck_run(agent_steps(trace), min_stuck_steps)
    # TODO: tasks = число трейсов с циклом; steps = сумма шагов всех таких серий; wasted_rub = сумма cost_rub серий
    # TODO: detected_at is None -> detected=False, before_detection_rub = wasted_rub, after_detection_rub = 0
    # TODO: иначе detected=True; деньги шага идут в "до", если step.end_s <= detected_at, иначе в "после"
    ...


def build_timeline(
    traces: Sequence[Trace],
    alerts: Sequence[AlertEvent],
    *,
    tenant: str,
    milestones_rub: Sequence[float] = DEFAULT_MILESTONES_RUB,
    min_stuck_steps: int = DEFAULT_MIN_STUCK_STEPS,
) -> Timeline:
    # TODO: серии-циклы: как в compute_impact (трейсы тенанта, find_stuck_run). Нет циклов -> started_at и ended_at None,
    #       событий от трейсов нет
    # TODO: KIND_LOOP_STARTED (SOURCE_TRACE) в момент начала самой ранней серии; summary содержит request_id и tool
    # TODO: расходы цикла = шаги всех серий (время step.end_s, деньги step.cost_rub), по возрастанию времени.
    #       Для каждого порога из milestones_rub (по возрастанию): первый момент, когда накопленный расход >= порога,
    #       -> KIND_COST_MILESTONE (SOURCE_TRACE); порог, которого расход не достиг, события не даёт
    # TODO: каждый алерт с tenant None или равным заданному -> KIND_ALERT_FIRED / KIND_ALERT_RESOLVED (SOURCE_ALERT)
    #       в момент alert.at_s; summary содержит имя алерта
    # TODO: KIND_SPEND_STOPPED (SOURCE_TRACE) в момент последнего расхода цикла; ended_at = этот момент
    # TODO: события отсортировать по at_s (при равенстве порядок добавления: старт цикла, пороги, алерты, конец)
    ...


def analyze_incident(
    traces: Sequence[Trace],
    alerts: Sequence[AlertEvent],
    *,
    tenant: str,
    milestones_rub: Sequence[float] = DEFAULT_MILESTONES_RUB,
    min_stuck_steps: int = DEFAULT_MIN_STUCK_STEPS,
) -> IncidentAnalysis:
    """Склейка частей 1: таймлайн, время обнаружения, ущерб до и после обнаружения (готово)."""
    timeline = build_timeline(traces, alerts, tenant=tenant, milestones_rub=milestones_rub,
                              min_stuck_steps=min_stuck_steps)
    alert = None if timeline.started_at is None else first_alert(timeline.started_at, alerts, tenant=tenant)
    impact = compute_impact(traces, tenant=tenant, detected_at=None if alert is None else alert.at_s,
                            min_stuck_steps=min_stuck_steps)
    delay = None if alert is None or timeline.started_at is None else alert.at_s - timeline.started_at
    return IncidentAnalysis(tenant, timeline, impact, alert, delay)


def render_postmortem(analysis: IncidentAnalysis, notes: PostmortemInput, template: str) -> str:
    # TODO: подставить в template каждый плейсхолдер {{имя}} (имена - PLACEHOLDERS); неизвестное имя -> ValueError(имя)
    # TODO: title, severity - из notes; tenant - analysis.tenant
    # TODO: summary: "Тенант {tenant}: затронуто задач - {N}, впустую потрачено {format_rub(wasted)}. " и затем
    #       "Алерт сработал через {format_duration(delay)} после начала цикла." либо "Ни один алерт не сработал."
    # TODO: impact: пять строк "- ..." через \n: "Затронуто задач: N", "Шагов в цикле: N", "Потрачено впустую: X",
    #       "Из них до обнаружения: X", "Из них после обнаружения: X" (деньги через format_rub)
    # TODO: detection: "Обнаружено через {format_duration(delay)} алертом `{имя}`." либо
    #       "Не обнаружено: ни один алерт не сработал."
    # TODO: timeline: markdown-таблица "| Время | Источник | Событие |" + строка-разделитель "|---|---|---|"; строка события:
    #       "| T+{format_duration(at_s - первое событие)} | {source} | {summary} |"; событий нет -> одна строка с TODO_MARK
    # TODO: contributing, worked, failed: строки "- текст"; пустой кортеж -> одна строка "- " + TODO_MARK
    # TODO: actions: таблица "| # | Действие | Владелец | Срок | Проверка |", разделитель "|---|---|---|---|---|",
    #       строки "| {i} | {title} | {owner} | {due или —} | {check} |" (i с 1); нет пунктов -> одна строка с TODO_MARK
    ...


def validate_postmortem(markdown: str) -> list[str]:
    # TODO: вернуть список кодов проблем без повторов, в таком порядке:
    #       ISSUE_PLACEHOLDER - в тексте остался "{{";
    #       ISSUE_UNFILLED - остался TODO_MARK;
    #       ISSUE_BLAME - есть любой из BLAME_MARKERS (без учёта регистра)
    ...


# --- часть 2. Алерт стоимости по тенанту и guard агента в реальном времени ------------------------------------------
class CostAlertMonitor:
    """Скользящее окно расхода по каждому правилу. Алерт по тенанту видит то, что общий счёт размывает."""

    def __init__(self, rules: Sequence[CostAlertRule]) -> None:
        names = [r.name for r in rules]
        if len(set(names)) != len(names):
            raise ValueError("имена правил должны быть уникальны")
        self._rules = tuple(rules)
        self._window: dict[str, deque[tuple[float, float]]] = {r.name: deque() for r in self._rules}
        self._sum: dict[str, float] = {r.name: 0.0 for r in self._rules}
        self._firing: dict[str, bool] = {r.name: False for r in self._rules}
        self._now = -math.inf

    def window_rub(self, name: str) -> float:
        """Расход в окне правила на последний момент времени (готово)."""
        return self._sum[name]

    def is_firing(self, name: str) -> bool:
        return self._firing[name]

    def advance(self, now_s: float) -> list[AlertEvent]:
        # TODO: now_s меньше последнего виденного времени -> ValueError (время не идёт назад)
        # TODO: из окна каждого правила убрать записи, которые не моложе окна: now_s - at_s >= window_s
        #       (сумму поддерживайте инкрементально; пустое окно -> сумма ровно 0.0)
        # TODO: правило сейчас firing, а сумма стала < threshold_rub -> AlertEvent(now_s, name, ALERT_RESOLVED,
        #       rule.tenant, сумма) и сбросить firing. События - в порядке правил
        ...

    def observe(self, spend: SpendEvent) -> list[AlertEvent]:
        # TODO: сначала advance(spend.at_s); его события идут первыми
        # TODO: расход добавляется в окно правил, у которых tenant None или равен spend.tenant
        # TODO: правило не firing и сумма >= threshold_rub -> AlertEvent(spend.at_s, name, ALERT_FIRED, rule.tenant,
        #       сумма) и firing = True. Пока правило firing, повторных fired нет
        ...


def replay_alerts(spends: Sequence[SpendEvent], rules: Sequence[CostAlertRule]) -> list[AlertEvent]:
    # TODO: прогнать расходы (отсортировав по at_s, порядок равных сохранить) через CostAlertMonitor(rules).observe
    # TODO: вернуть все события в порядке появления
    ...


class AgentBudgetGuard:
    """Guard одного прогона агента: шаги, токены, деньги и застревание, поверх RequestContext.charge."""

    def __init__(self, ctx: Any, limits: AgentLimits) -> None:
        self._ctx = ctx
        self._limits = limits
        self._steps = 0
        self._tokens = 0
        self._money = 0.0
        self._last_tool: Optional[str] = None
        self._same_tool = 0
        self._stopped: Optional[GuardVerdict] = None

    @property
    def ctx(self) -> Any:
        return self._ctx

    @property
    def steps(self) -> int:
        return self._steps

    @property
    def tokens_spent(self) -> int:
        return self._tokens

    @property
    def money_spent_rub(self) -> float:
        return self._money

    @property
    def stopped(self) -> Optional[GuardVerdict]:
        return self._stopped

    def check(self, *, est_tokens: int = 0, est_money_rub: float = 0.0) -> GuardVerdict:
        # TODO: est_* < 0 -> ValueError
        # TODO: уже остановлен -> вернуть тот же вердикт (остановка «липкая»)
        # TODO: порядок проверок: STOP_STEPS (steps >= max_steps); STOP_STUCK (max_same_tool задан и серия подряд
        #       одинаковых инструментов >= max_same_tool); STOP_TOKENS; STOP_MONEY
        # TODO: токены: left = min(остаток по лимиту guard-а (если задан), self._ctx.tokens_left); стоп, если
        #       left < max(est_tokens, 1)
        # TODO: деньги: left = min(остаток по лимиту guard-а (если задан), self._ctx.money_left_rub); стоп, если
        #       left <= 1e-9 или est_money_rub > left + 1e-9
        # TODO: стоп -> GuardVerdict(False, STOP_*, detail), запомнить в _stopped; иначе GuardVerdict(True)
        ...

    def record(self, *, tokens: int, money_rub: float, tool: Optional[str] = None) -> GuardVerdict:
        # TODO: tokens или money_rub < 0 -> ValueError
        # TODO: учесть шаг в собственных счётчиках: steps + 1, tokens, money; серия одного инструмента: tool совпал с
        #       предыдущим -> +1, иначе 1; tool None -> серия обнуляется
        # TODO: списать у контекста: self._ctx = self._ctx.charge(tokens, money_rub). BudgetExhausted: контекст
        #       остаётся прежним, а guard остановлен (STOP_TOKENS при exc.rule == RULE_TOKENS, иначе STOP_MONEY;
        #       если уже был остановлен по другой причине - прежний вердикт сохраняется)
        # TODO: вернуть вердикт для СЛЕДУЮЩЕГО шага: self.check() (нулевые оценки)
        ...
