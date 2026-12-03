from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from typing import Optional

from app.production.testkit import (
    COST_GPU,
    COST_HUMAN_REVIEW,
    REQ_AGENT,
    REQ_BATCH,
    REQ_MULTI_HOP,
    REQ_RAG,
    REQ_SIMPLE,
    REQUEST_CLASSES,
    RISK_HIGH,
    SLICE_REGULATORY,
    STATUS_OK_,
    Outcome,
    SimRequest,
    SimSystem,
    production_ready,
    traffic,
)
from app.production.unit_economics import cost_from_outcome

__all__ = [
    "OUTCOME_RESOLVED",
    "OUTCOME_REVIEWED_OK",
    "OUTCOME_CAUGHT",
    "OUTCOME_DELIVERED_ERROR",
    "OUTCOME_FAILED",
    "OUTCOMES",
    "DEFAULT_BASELINE_MINUTES",
    "ValueAssumptions",
    "DEFAULT_VALUE_ASSUMPTIONS",
    "Interaction",
    "JournalMetrics",
    "SurveyCheck",
    "CaseInputs",
    "MonthEconomics",
    "CaseResult",
    "TornadoBar",
    "DepartmentPlan",
    "DEFAULT_EXPANSION",
    "ScenarioSpec",
    "SCENARIOS",
    "SCENARIO_PESSIMISTIC",
    "SCENARIO_BASE",
    "SCENARIO_OPTIMISTIC",
    "TORNADO_FIELDS",
    "TORNADO_SPREAD",
    "format_rub",
    "format_number",
    "format_pct",
    "ramp_factor",
    "build_journal",
    "pilot_journal",
    "expansion_volume",
    "case_from_metrics",
    "apply_scenario",
    "scenario_cases",
    "run_scenarios",
    "default_ranges",
    "classify_interaction",
    "journal_metrics",
    "survey_check",
    "units_needed",
    "monthly_economics",
    "run_case",
    "break_even_volume",
    "tornado",
    "render_report",
    "REPORT_SECTIONS",
]

# ---------------------------------------------------------------- исходы обращения (готово)

OUTCOME_RESOLVED = "resolved"                  # ответ верный, эксперт не участвовал
OUTCOME_REVIEWED_OK = "reviewed_ok"            # ответ верный, эксперт его проверил
OUTCOME_CAUGHT = "caught"                      # ответ неверный, проверка его перехватила
OUTCOME_DELIVERED_ERROR = "delivered_error"    # неверный ответ дошёл до пользователя без проверки
OUTCOME_FAILED = "failed"                      # система не ответила (ошибка, таймаут, отказ): человек делает всё сам
OUTCOMES = (
    OUTCOME_RESOLVED,
    OUTCOME_REVIEWED_OK,
    OUTCOME_CAUGHT,
    OUTCOME_DELIVERED_ERROR,
    OUTCOME_FAILED,
)

# Условные допущения о ценности. Это НЕ измерения: сколько минут эксперт тратил бы на вопрос такого класса
# без ассистента. Заказчик подтверждает их на выборке из 30-50 обращений каждого класса.
DEFAULT_BASELINE_MINUTES = {
    REQ_SIMPLE: 8.0,
    REQ_RAG: 15.0,
    REQ_MULTI_HOP: 35.0,
    REQ_AGENT: 45.0,
    REQ_BATCH: 60.0,
}


@dataclass(frozen=True)
class ValueAssumptions:
    baseline_minutes: Mapping[str, float] = field(default_factory=lambda: dict(DEFAULT_BASELINE_MINUTES))
    catch_rate: float = 0.95   # доля неверных ответов, которую ручная проверка действительно перехватывает

    def __post_init__(self) -> None:
        missing = [c for c in REQUEST_CLASSES if c not in self.baseline_minutes]
        if missing:
            raise ValueError(f"baseline_minutes: no value for {missing}")
        if any(not (v > 0) for v in self.baseline_minutes.values()):
            raise ValueError("baseline_minutes must be positive")
        if not (0.0 <= self.catch_rate <= 1.0):
            raise ValueError("catch_rate must be in [0, 1]")


DEFAULT_VALUE_ASSUMPTIONS = ValueAssumptions()


# ---------------------------------------------------------------- журнал обращений (готово)


@dataclass(frozen=True)
class Interaction:
    """Одна строка журнала: запрос, его стоимость по слоям и судьба ответа (журнал запросов + журнал HITL)."""

    request_id: str
    tenant: str
    request_class: str
    status: str
    correct: bool
    reviewed: bool                # ручная проверка состоялась (ответ, одобренный по таймеру, сюда не входит)
    high_risk: bool               # регуляторный срез или высокий риск запроса
    layers: Mapping[str, float]   # стоимость по слоям COST_LAYERS (из unit_economics)

    @property
    def total_rub(self) -> float:
        return sum(self.layers.values())

    @property
    def variable_rub(self) -> float:
        """Переменная стоимость: всё, кроме простоя GPU и ручной проверки. Их в масштабе считают ступенями ёмкости."""
        return sum(v for k, v in self.layers.items() if k not in (COST_GPU, COST_HUMAN_REVIEW))

    @property
    def on_local_gpu(self) -> bool:
        return self.layers.get(COST_GPU, 0.0) > 0


def build_journal(requests: Sequence[SimRequest], outcomes: Sequence[Outcome]) -> list[Interaction]:
    """Склеивает запросы и результаты в журнал. Стоимость по слоям берётся из cost_from_outcome (урок 6.1)."""
    by_id = {r.request_id: r for r in requests}
    journal: list[Interaction] = []
    for o in outcomes:
        req = by_id.get(o.request_id)
        if req is None:
            raise ValueError(f"no request for outcome {o.request_id!r}")
        rc = cost_from_outcome(o)
        journal.append(
            Interaction(
                request_id=o.request_id,
                tenant=o.tenant,
                request_class=o.request_class,
                status=o.status,
                correct=bool(o.correct),
                reviewed=rc.reviewed,
                high_risk=(req.risk == RISK_HIGH or req.slice == SLICE_REGULATORY),
                layers=dict(rc.layers),
            )
        )
    return journal


def pilot_journal(n: int = 3000, *, config=None, seed: int = 0, traffic_seed: int = 0) -> list[Interaction]:
    """Журнал «пилота» на стенде: n запросов через SimSystem (по умолчанию конфигурация production)."""
    cfg = config if config is not None else production_ready()
    reqs = traffic(n, seed=traffic_seed)
    system = SimSystem(cfg, seed=seed, record_traces=False)
    return build_journal(reqs, [system.handle(r) for r in reqs])


# ---------------------------------------------------------------- форматирование (готово)


def format_number(x: float, digits: int = 1) -> str:
    return f"{x:,.{digits}f}".replace(",", " ")


def format_rub(x: float) -> str:
    return f"{x:,.0f}".replace(",", " ") + " ₽"


def format_pct(x: float, digits: int = 1) -> str:
    return f"{x * 100:.{digits}f}%"


def ramp_factor(month: int, ramp_months: int) -> float:
    """Доля целевого объёма в месяце month (1-based): линейный разгон за ramp_months месяцев."""
    return min(1.0, month / ramp_months)


# ---------------------------------------------------------------- метрики журнала


# ---------------------------------------------------------------- Задание 1: измерения по журналам


def classify_interaction(i: Interaction) -> str:
    # TODO: статус не ok -> OUTCOME_FAILED (раньше любых других проверок)
    # TODO: верный и без проверки -> OUTCOME_RESOLVED; верный и проверен -> OUTCOME_REVIEWED_OK
    # TODO: неверный и проверен -> OUTCOME_CAUGHT; неверный и не проверен -> OUTCOME_DELIVERED_ERROR
    ...

@dataclass(frozen=True)
class JournalMetrics:
    """Измеренные метрики ценности. Все *_total — суммы по журналу, свойства — средние на один запрос."""

    n: int
    counts: Mapping[str, int]       # ключи OUTCOMES (все присутствуют)
    saved_minutes_total: float      # минуты экспертного времени, сэкономленные на верных ответах
    delivered_errors: float         # ожидаемое число неверных ответов, дошедших до пользователя
    high_risk_delivered: float      # из них в регуляторных/высокорисковых запросах
    variable_cost_total_rub: float  # сумма Interaction.variable_rub
    total_cost_total_rub: float     # сумма Interaction.total_rub (как в unit economics урока 6.1)
    reviews: int                    # число состоявшихся ручных проверок
    local_requests: int             # запросов, обслуженных локальными GPU

    def share(self, outcome: str) -> float:
        return self.counts.get(outcome, 0) / self.n if self.n else 0.0

    @property
    def resolved_share(self) -> float:
        """Доля обращений, решённых без эскалации на эксперта."""
        return self.share(OUTCOME_RESOLVED)

    @property
    def accuracy(self) -> float:
        return (self.counts.get(OUTCOME_RESOLVED, 0) + self.counts.get(OUTCOME_REVIEWED_OK, 0)) / self.n

    @property
    def saved_minutes(self) -> float:
        return self.saved_minutes_total / self.n

    @property
    def delivered_errors_per_request(self) -> float:
        return self.delivered_errors / self.n

    @property
    def high_risk_delivered_per_request(self) -> float:
        return self.high_risk_delivered / self.n

    @property
    def variable_cost_rub(self) -> float:
        return self.variable_cost_total_rub / self.n

    @property
    def mean_cost_rub(self) -> float:
        return self.total_cost_total_rub / self.n

    @property
    def review_rate(self) -> float:
        return self.reviews / self.n

    @property
    def local_share(self) -> float:
        return self.local_requests / self.n


def journal_metrics(
    journal: Sequence[Interaction],
    assumptions: ValueAssumptions = DEFAULT_VALUE_ASSUMPTIONS,
) -> JournalMetrics:
    # TODO: пустой журнал -> ValueError
    # TODO: counts — Counter по classify_interaction, ключи всех OUTCOMES присутствуют (с нулями)
    # TODO: saved_minutes_total: для RESOLVED и REVIEWED_OK прибавить assumptions.baseline_minutes[класс запроса]
    # TODO: delivered_errors: DELIVERED_ERROR весит 1, CAUGHT весит (1 - assumptions.catch_rate), остальные 0
    # TODO: high_risk_delivered — та же сумма, но только по строкам с high_risk
    # TODO: variable_cost_total_rub / total_cost_total_rub — суммы Interaction.variable_rub / total_rub
    # TODO: reviews — число строк с reviewed; local_requests — число строк с on_local_gpu
    ...

@dataclass(frozen=True)
class SurveyCheck:
    claimed_hours_per_day: float            # заявлено опросом: часы в день по всем пользователям
    measured_hours_per_day: float           # измерено по журналу: сэкономленные часы в день
    implied_minutes_per_request: float      # сколько минут должен был бы экономить КАЖДЫЙ запрос, чтобы опрос был верен
    max_baseline_minutes: float             # физический потолок: самый «долгий» вопрос без ассистента
    plausible: bool                         # implied <= max_baseline_minutes
    overstatement: float                    # claimed / measured (inf, если измеренное равно нулю)


def survey_check(
    claim_hours_per_user_day: float,
    users: float,
    requests_per_day: float,
    saved_minutes_per_request: float,
    max_baseline_minutes: float,
) -> SurveyCheck:
    # TODO: users, requests_per_day, max_baseline_minutes <= 0 или claim/saved < 0 -> ValueError
    # TODO: claimed = claim * users (часов в день); measured = requests_per_day * saved_minutes_per_request / 60
    # TODO: implied = claimed * 60 / requests_per_day (минут «экономии» на каждый запрос, чтобы опрос был верен)
    # TODO: plausible = implied <= max_baseline_minutes; overstatement = claimed / measured (math.inf при measured == 0)
    ...

def units_needed(load_per_day: float, capacity_per_unit_day: float, utilization: float = 0.8) -> int:
    # TODO: capacity_per_unit_day <= 0 или utilization вне (0, 1] -> ValueError; load_per_day <= 0 -> 0
    # TODO: ceil(load / (capacity * utilization)); перед ceil вычтите 1e-9 (шум float не должен добавлять лишнюю единицу)
    ...

# ---------------------------------------------------------------- входы модели (готово)


@dataclass(frozen=True)
class CaseInputs:
    """Все числа модели в одном плоском объекте: tornado подставляет значения по имени поля."""

    # --- измерено по журналу (на один запрос)
    saved_minutes: float
    delivered_errors: float
    high_risk_delivered: float
    variable_cost_rub: float
    review_rate: float
    local_share: float
    # --- объём расширения при полном разгоне, запросов в месяц
    monthly_volume: float
    # --- условные допущения о ценности и цене ошибки (рубли)
    expert_rate_rub_h: float = 1800.0
    realization: float = 0.4               # какая доля сэкономленного времени превращается в деньги
    rework_minutes: float = 30.0           # сколько эксперт чинит одну дошедшую до пользователя ошибку
    incident_prob: float = 0.01            # доля дошедших рискованных ошибок, ставших инцидентом
    incident_rub: float = 100_000.0        # цена инцидента (штраф, пересмотр решения)
    # --- ёмкость и цена ступенчатых ресурсов
    reviews_per_reviewer_day: float = 50.0
    reviewer_utilization: float = 0.8
    reviewer_month_rub: float = 140_000.0
    gpu_node_requests_day: float = 2000.0
    gpu_utilization: float = 0.6
    gpu_node_month_rub: float = 300_000.0
    min_gpu_nodes: int = 2
    support_requests_day: float = 3000.0
    support_month_rub: float = 260_000.0
    # --- постоянные и разовые затраты
    platform_month_rub: float = 350_000.0
    one_time_rub: float = 5_000_000.0
    # --- календарь
    ramp_months: int = 3
    horizon_months: int = 24
    workdays_per_month: float = 21.0

    def __post_init__(self) -> None:
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
                raise ValueError(f"{f.name} must be a finite non-negative number")
        for name in ("review_rate", "local_share", "realization", "incident_prob"):
            if getattr(self, name) > 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        for name in ("reviewer_utilization", "gpu_utilization"):
            if not (0.0 < getattr(self, name) <= 1.0):
                raise ValueError(f"{name} must be in (0, 1]")
        for name in ("ramp_months", "horizon_months"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1")
        for name in ("reviews_per_reviewer_day", "gpu_node_requests_day", "support_requests_day", "workdays_per_month"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")

    def with_(self, **changes) -> "CaseInputs":
        return replace(self, **changes)


def case_from_metrics(metrics: JournalMetrics, *, monthly_volume: float, **overrides) -> CaseInputs:
    """Переносит измеренные на пилоте величины в CaseInputs; условные допущения можно переопределить."""
    return CaseInputs(
        saved_minutes=metrics.saved_minutes,
        delivered_errors=metrics.delivered_errors_per_request,
        high_risk_delivered=metrics.high_risk_delivered_per_request,
        variable_cost_rub=metrics.variable_cost_rub,
        review_rate=metrics.review_rate,
        local_share=metrics.local_share,
        monthly_volume=monthly_volume,
        **overrides,
    )


@dataclass(frozen=True)
class DepartmentPlan:
    name: str
    users: int
    adoption: float                  # доля сотрудников, которые реально пользуются ассистентом
    requests_per_user_month: float


DEFAULT_EXPANSION = (
    DepartmentPlan("Налоги и бухгалтерский учёт", users=1400, adoption=0.55, requests_per_user_month=14.0),
    DepartmentPlan("Кредитный риск", users=1100, adoption=0.50, requests_per_user_month=16.0),
    DepartmentPlan("HR и административный блок", users=1800, adoption=0.60, requests_per_user_month=10.0),
)


def expansion_volume(plan: Sequence[DepartmentPlan] = DEFAULT_EXPANSION) -> float:
    """Целевой объём расширения: запросов в месяц при полном разгоне."""
    return sum(d.users * d.adoption * d.requests_per_user_month for d in plan)


# ---------------------------------------------------------------- сценарии (готово)

SCENARIO_PESSIMISTIC = "pessimistic"
SCENARIO_BASE = "base"
SCENARIO_OPTIMISTIC = "optimistic"


@dataclass(frozen=True)
class ScenarioSpec:
    name: str
    label: str
    volume_mult: float        # насколько реальный объём отличается от плана
    saved_mult: float         # качество на новых документах: доля верных ответов -> сэкономленное время
    errors_mult: float        # частота дошедших до пользователя ошибок
    review_mult: float        # доля ответов, уходящих на проверку
    rate_mult: float          # ставка эксперта относительно базовой
    realization: float
    ramp_months: int


SCENARIOS = (
    ScenarioSpec(SCENARIO_PESSIMISTIC, "Пессимистичный", 0.70, 0.85, 1.3, 1.3, 0.90, 0.35, 6),
    ScenarioSpec(SCENARIO_BASE, "Базовый", 1.00, 1.00, 1.0, 1.0, 1.00, 0.40, 3),
    ScenarioSpec(SCENARIO_OPTIMISTIC, "Оптимистичный", 1.30, 1.05, 0.7, 0.8, 1.10, 0.55, 2),
)


def apply_scenario(base: CaseInputs, spec: ScenarioSpec) -> CaseInputs:
    return base.with_(
        monthly_volume=base.monthly_volume * spec.volume_mult,
        saved_minutes=base.saved_minutes * spec.saved_mult,
        delivered_errors=base.delivered_errors * spec.errors_mult,
        high_risk_delivered=base.high_risk_delivered * spec.errors_mult,
        review_rate=min(1.0, base.review_rate * spec.review_mult),
        expert_rate_rub_h=base.expert_rate_rub_h * spec.rate_mult,
        realization=spec.realization,
        ramp_months=spec.ramp_months,
    )


def scenario_cases(base: CaseInputs, specs: Sequence[ScenarioSpec] = SCENARIOS) -> dict[str, CaseInputs]:
    return {s.name: apply_scenario(base, s) for s in specs}


def run_scenarios(base: CaseInputs, specs: Sequence[ScenarioSpec] = SCENARIOS) -> dict[str, "CaseResult"]:
    return {name: run_case(inp) for name, inp in scenario_cases(base, specs).items()}




# Относительный разброс каждого параметра: у измеренных (saved_minutes) он уже, у условных допущений шире.
TORNADO_SPREAD = {
    "expert_rate_rub_h": 0.30,
    "realization": 0.40,
    "saved_minutes": 0.20,
    "monthly_volume": 0.40,
    "delivered_errors": 0.25,
    "incident_rub": 0.50,
    "incident_prob": 0.50,
    "review_rate": 0.30,
    "reviewer_month_rub": 0.20,
    "gpu_node_month_rub": 0.25,
    "platform_month_rub": 0.20,
    "one_time_rub": 0.30,
}
TORNADO_FIELDS = tuple(TORNADO_SPREAD)


def default_ranges(base: CaseInputs) -> dict[str, tuple[float, float]]:
    """Диапазон (низкое, высокое) для каждого параметра TORNADO_FIELDS: base * (1 -/+ TORNADO_SPREAD)."""
    ranges: dict[str, tuple[float, float]] = {}
    for name, spread in TORNADO_SPREAD.items():
        v = getattr(base, name)
        ranges[name] = (v * (1 - spread), min(1.0, v * (1 + spread)) if name in _SHARES else v * (1 + spread))
    return ranges


_SHARES = ("realization", "incident_prob", "review_rate")


# ---------------------------------------------------------------- Задание 2: модель по месяцам


@dataclass(frozen=True)
class MonthEconomics:
    volume: float
    value_rub: float       # ценность: сэкономленное время экспертов в деньгах
    error_rub: float       # стоимость ошибок, дошедших до пользователя
    variable_rub: float    # переменная стоимость запросов
    reviewers: int
    review_rub: float
    gpu_nodes: int
    gpu_rub: float
    support_staff: int
    support_rub: float
    platform_rub: float
    cost_rub: float        # variable + review + gpu + support + platform
    net_rub: float         # value - error - cost


def monthly_economics(inp: CaseInputs, volume: float) -> MonthEconomics:
    # TODO: volume < 0 -> ValueError; per_day = volume / inp.workdays_per_month; минута эксперта стоит expert_rate_rub_h / 60
    # TODO: value = volume * saved_minutes * ставка_минуты * realization
    # TODO: error = переделка (volume * delivered_errors * rework_minutes * ставка_минуты)
    #       + инциденты (volume * high_risk_delivered * incident_prob * incident_rub)
    # TODO: variable = volume * variable_cost_rub
    # TODO: reviewers = units_needed(per_day * review_rate, reviews_per_reviewer_day, reviewer_utilization)
    # TODO: при volume > 0 и local_share > 0: gpu_nodes = max(min_gpu_nodes, units_needed(per_day * local_share,
    #       gpu_node_requests_day, gpu_utilization)); support_staff = max(1, units_needed(per_day, support_requests_day, 1.0))
    # TODO: при volume == 0 ступенчатые ресурсы равны нулю (остаётся только platform_month_rub)
    # TODO: cost = variable + review_rub + gpu_rub + support_rub + platform_rub; net = value - error - cost
    ...

@dataclass(frozen=True)
class CaseResult:
    inputs: CaseInputs
    months: tuple[MonthEconomics, ...]
    cumulative: tuple[float, ...]       # накопленный итог после каждого месяца, с учётом разовых затрат
    payback_month: Optional[int]        # первый месяц (1-based) с неотрицательным накопленным итогом
    total_value_rub: float
    total_error_rub: float
    total_cost_rub: float               # эксплуатация за горизонт + разовые затраты
    net_rub: float                      # value - error - cost за горизонт
    roi: float                          # net / total_cost
    peak_investment_rub: float          # максимальная глубина «ямы» накопленного итога (>= 0)

    @property
    def steady(self) -> MonthEconomics:
        return self.months[-1]


def run_case(inp: CaseInputs) -> CaseResult:
    # TODO: для месяца m = 1..horizon_months: econ = monthly_economics(inp, monthly_volume * ramp_factor(m, ramp_months))
    # TODO: накопленный итог начинается с -one_time_rub; payback_month — первый месяц (с 1), где он >= 0, иначе None
    # TODO: total_cost_rub = сумма cost_rub по месяцам + one_time_rub; net = value - error - total_cost
    # TODO: roi = net / total_cost_rub (0.0, если затрат нет); peak_investment_rub = max(0, -min(cumulative))
    ...

def break_even_volume(inp: CaseInputs, *, step: float = 500.0, max_volume: float = 1_000_000.0) -> Optional[float]:
    # TODO: step <= 0 или max_volume < step -> ValueError
    # TODO: сетка объёмов step, 2*step, ... до max_volume; нужен наименьший объём, начиная с которого net >= 0 на ВСЕХ
    #       следующих точках сетки (ступени ёмкости дают «пилу», первое пересечение нуля не годится)
    # TODO: net отрицателен даже на максимальном объёме -> None; иначе (последняя отрицательная точка + step)
    ...

@dataclass(frozen=True)
class TornadoBar:
    name: str
    base_value: float
    low_value: float
    high_value: float
    net_low: float
    net_high: float
    swing: float


def tornado(
    inp: CaseInputs,
    ranges: Mapping[str, tuple[float, float]],
    *,
    metric: Callable[[CaseResult], float] = lambda r: r.net_rub,
) -> list[TornadoBar]:
    # TODO: имя поля не из CaseInputs -> ValueError
    # TODO: для каждого параметра: net_low / net_high = metric(run_case(inp.with_(**{name: значение})))
    # TODO: TornadoBar(name, base_value, low, high, net_low, net_high, swing=|net_high - net_low|)
    # TODO: сортировка по swing по убыванию, при равенстве — по имени
    ...

# ---------------------------------------------------------------- отчёт для руководства

REPORT_SECTIONS = (
    "Резюме",
    "Что измерено",
    "Почему не «2 часа в день»",
    "Допущения (условные)",
    "Сценарии",
    "Чувствительность",
    "Точка окупаемости",
    "Оговорки",
)

_ASSUMPTION_FIELDS = (
    ("expert_rate_rub_h", "₽/час"),
    ("realization", "доля"),
    ("rework_minutes", "мин"),
    ("incident_prob", "доля"),
    ("incident_rub", "₽"),
    ("reviewer_month_rub", "₽/мес"),
    ("gpu_node_month_rub", "₽/мес"),
    ("platform_month_rub", "₽/мес"),
    ("one_time_rub", "₽"),
)


def render_report(
    metrics: JournalMetrics,
    survey: SurveyCheck,
    base: CaseInputs,
    results: Mapping[str, CaseResult],
    bars: Sequence[TornadoBar],
    *,
    break_even: Optional[float] = None,
    title: str = "Бизнес-кейс: расширение AI-ассистента на три департамента",
) -> str:
    # TODO: собрать Markdown (список строк, соединённый через "\n"). Первая строка — "# " + title.
    # TODO: секции "## " + REPORT_SECTIONS[i] строго в этом порядке (формат — в описании задания)
    # TODO: все числа форматировать функциями format_rub / format_pct / format_number
    # TODO: "месяце N" в резюме и в точке окупаемости; если payback_month is None — "не окупается за N мес."
    ...

