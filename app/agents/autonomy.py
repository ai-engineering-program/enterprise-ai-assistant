from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

from app.agents.reliability import (
    AgentRunModel,
    StepModel,
    estimate_agent,
    estimate_chain,
)
from app.agents.workflows import (
    PATTERN_CHAIN,
    PATTERN_INFO,
    PATTERN_ROUTING,
)

__all__ = [
    "LEVEL_CHAIN",
    "LEVEL_WORKFLOW",
    "LEVEL_HYBRID",
    "LEVEL_AGENT",
    "LEVEL_PLANNER",
    "LEVELS",
    "LEVEL_PATTERN",
    "AUDIT_MAX_LEVEL",
    "VARIABILITY_FIXED",
    "VARIABILITY_BRANCHING",
    "MIN_SUCCESS_GAIN",
    "LATENCY_PERCENTILE",
    "EXCL_BUDGET",
    "EXCL_SLA",
    "EXCL_AUDIT",
    "REASON_FIXED_STEPS",
    "REASON_KNOWN_BRANCHES",
    "REASON_LOCALIZED_VARIABILITY",
    "REASON_OPEN_SEQUENCE",
    "REASON_NEEDS_PLANNING",
    "REASON_MINIMAL_SUFFICIENT",
    "REASON_ESCALATED_BY_MEASUREMENT",
    "REASON_LIMITED_BY_CONSTRAINTS",
    "WARN_BELOW_REQUIRED",
    "WARN_NO_FEASIBLE_LEVEL",
    "WARN_BELOW_TARGET",
    "REQUIRED_REASON",
    "level_rank",
    "TaskProfile",
    "AutonomyAssumptions",
    "LevelEstimate",
    "Recommendation",
    "required_level",
    "estimate_level",
    "exclusions",
    "total_expected_cost_rub",
    "recommend",
    "format_recommendation",
]

# --------------------------------------------------------------------------
# Спектр автономии (готово, не менять). Уровни упорядочены от меньшей автономии к большей.
# --------------------------------------------------------------------------

LEVEL_CHAIN = "fixed_chain"             # порядок шагов зашит в коде, без ветвления
LEVEL_WORKFLOW = "branching_workflow"   # код + классификатор выбирает ветку из известных
LEVEL_HYBRID = "hybrid_agent_step"      # workflow, внутри одного шага — агент с малым лимитом
LEVEL_AGENT = "tool_agent"              # агент сам выбирает инструменты и порядок шагов
LEVEL_PLANNER = "planning_agent"        # агент сначала строит план, затем исполняет его

LEVELS = (LEVEL_CHAIN, LEVEL_WORKFLOW, LEVEL_HYBRID, LEVEL_AGENT, LEVEL_PLANNER)

# Workflow-паттерн из урока 1.4, на котором строится уровень (None — каркаса workflow нет).
LEVEL_PATTERN: Mapping[str, str | None] = {
    LEVEL_CHAIN: PATTERN_CHAIN,
    LEVEL_WORKFLOW: PATTERN_ROUTING,
    LEVEL_HYBRID: PATTERN_CHAIN,
    LEVEL_AGENT: None,
    LEVEL_PLANNER: None,
}

# Выше этого уровня автономию запрещают требования аудита и воспроизводимости.
AUDIT_MAX_LEVEL = LEVEL_HYBRID

VARIABILITY_FIXED = 0.05       # вариативность не выше: последовательность шагов считаем фиксированной
VARIABILITY_BRANCHING = 0.30   # не выше: хватает ветвления по известным веткам
MIN_SUCCESS_GAIN = 0.05        # минимальный измеренный прирост успеха, ради которого повышают автономию
LATENCY_PERCENTILE = 95.0

# Причины исключения уровня.
EXCL_BUDGET = "over_budget"
EXCL_SLA = "over_sla"
EXCL_AUDIT = "audit_forbids"

# Коды обоснования.
REASON_FIXED_STEPS = "fixed_steps"
REASON_KNOWN_BRANCHES = "known_branches"
REASON_LOCALIZED_VARIABILITY = "localized_variability"
REASON_OPEN_SEQUENCE = "open_sequence"
REASON_NEEDS_PLANNING = "needs_planning"
REASON_MINIMAL_SUFFICIENT = "minimal_sufficient"
REASON_ESCALATED_BY_MEASUREMENT = "escalated_by_measurement"
REASON_LIMITED_BY_CONSTRAINTS = "limited_by_constraints"

# Коды предупреждений.
WARN_BELOW_REQUIRED = "below_required_autonomy"
WARN_NO_FEASIBLE_LEVEL = "no_feasible_level"
WARN_BELOW_TARGET = "below_target_success"

REQUIRED_REASON: Mapping[str, str] = {
    LEVEL_CHAIN: REASON_FIXED_STEPS,
    LEVEL_WORKFLOW: REASON_KNOWN_BRANCHES,
    LEVEL_HYBRID: REASON_LOCALIZED_VARIABILITY,
    LEVEL_AGENT: REASON_OPEN_SEQUENCE,
    LEVEL_PLANNER: REASON_NEEDS_PLANNING,
}


def level_rank(level: str) -> int:
    """Позиция уровня в спектре автономии (0 — фиксированная цепочка). Неизвестный уровень — ValueError."""
    try:
        return LEVELS.index(level)
    except ValueError:
        raise ValueError(f"unknown autonomy level: {level!r}") from None


# --------------------------------------------------------------------------
# Типы
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class TaskProfile:
    """Профиль задачи: что известно о ней до выбора архитектуры."""

    step_variability: float            # доля запусков, где последовательность шагов нельзя записать заранее, [0, 1]
    error_cost_rub: float              # во сколько обходится одна ошибка, >= 0
    budget_rub: float                  # потолок ожидаемой стоимости одного запуска, > 0
    latency_sla_s: float               # потолок p95-задержки, > 0
    needs_audit: bool = False          # нужен воспроизводимый, объяснимый маршрут (аудит, регуляторика)
    irreversible: bool = False         # есть необратимые действия: платёж, отправка письма, удаление
    needs_planning: bool = False       # подзадачи выясняются по ходу и зависят от промежуточных результатов
    open_step_localized: bool = False  # вариативность сосредоточена в одном шаге, остальное известно
    known_steps: int = 4               # число шагов процесса, >= 1
    known_branches: int = 1            # число заранее известных маршрутов, >= 1
    target_success: float = 0.9        # желаемая доля успешных запусков, (0, 1]

    def __post_init__(self) -> None:
        # TODO: ValueError, если step_variability вне [0, 1], error_cost_rub < 0, budget_rub <= 0,
        #       latency_sla_s <= 0, known_steps < 1, known_branches < 1 или target_success вне (0, 1]
        ...


@dataclass(frozen=True)
class AutonomyAssumptions:
    """Допущения расчёта: надёжность и цена шагов. Замените своими измерениями из логов (готово)."""

    step_reliability: float = 0.95
    step_cost_rub: float = 1.0
    workflow_attempts: int = 2             # попытки на шаг workflow (повтор после отказа gate)
    route_reliability: float = 0.97        # надёжность классификатора ветки
    route_cost_rub: float = 0.2
    agent_finish_probability: float = 0.1  # P(агент завершает именно на этой итерации)
    agent_max_steps: int = 20
    context_growth_rub: float = 0.1        # прирост цены итерации из-за растущей истории
    hybrid_finish_probability: float = 0.4
    hybrid_max_steps: int = 6              # лимит агента внутри шага workflow
    plan_reliability: float = 0.95
    plan_cost_rub: float = 2.0
    planner_finish_probability: float = 0.08
    planner_max_steps: int = 30
    step_latency_s: float = 3.0            # задержка одного вызова модели


@dataclass(frozen=True)
class LevelEstimate:
    level: str
    success_probability: float
    expected_cost_rub: float
    expected_steps: float       # ожидаемое число вызовов модели
    p95_steps: int              # для агента — p95 по распределению, для workflow — верхняя граница вызовов
    expected_latency_s: float
    p95_latency_s: float
    measured: bool = False      # success_probability взята из измерений, а не из модели

    @property
    def cost_per_success_rub(self) -> float:
        if self.success_probability <= 0:
            return math.inf
        return self.expected_cost_rub / self.success_probability


@dataclass(frozen=True)
class Recommendation:
    level: str
    required_level: str                       # минимум автономии, нужный по природе задачи
    base_pattern: str | None                  # workflow-паттерн из workflows.py (None у агентных уровней)
    estimate: LevelEstimate
    alternatives: tuple[LevelEstimate, ...]   # оценки всех уровней в порядке LEVELS
    excluded: Mapping[str, tuple[str, ...]]   # уровень -> коды EXCL_*; только исключённые
    reasons: tuple[str, ...]
    warnings: tuple[str, ...]
    satisfied: bool                           # нужный уровень достигнут и укладывается в ограничения
    requires_approval: bool                   # необратимые действия при автономии от HYBRID и выше


# --------------------------------------------------------------------------
# Упражнение 1: уровень по природе задачи и оценка уровня через reliability.py
# --------------------------------------------------------------------------


def required_level(profile: TaskProfile) -> str:
    # TODO: минимальный уровень автономии, который нужен по природе задачи (ограничения здесь не учитываются).
    #       v = step_variability
    #       v <= VARIABILITY_FIXED       -> LEVEL_CHAIN, а при known_branches > 1 -> LEVEL_WORKFLOW
    #       v <= VARIABILITY_BRANCHING   -> LEVEL_WORKFLOW
    #       иначе: open_step_localized -> LEVEL_HYBRID; затем needs_planning -> LEVEL_PLANNER; иначе LEVEL_AGENT
    ...


def estimate_level(
    level: str,
    profile: TaskProfile,
    assumptions: AutonomyAssumptions | None = None,
    *,
    measured_success: float | None = None,
) -> LevelEstimate:
    # TODO: assumptions is None -> AutonomyAssumptions(); неизвестный level -> ValueError (подойдёт level_rank).
    #       n = profile.known_steps. Все расчёты — через estimate_chain / estimate_agent из reliability.py:
    #       шаг workflow = StepModel(имя, step_reliability, step_cost_rub, attempts=workflow_attempts)
    #       шаг маршрутизации = StepModel("route", route_reliability, route_cost_rub), одна попытка
    # TODO: LEVEL_CHAIN: цепочка из n шагов workflow. success, cost, steps = success_probability,
    #       expected_cost_rub, expected_llm_calls; p95_steps = n * workflow_attempts (верхняя граница вызовов)
    # TODO: LEVEL_WORKFLOW: то же, но первым идёт шаг route; p95_steps = n * workflow_attempts + 1
    # TODO: LEVEL_AGENT: AgentRunModel(StepModel("act", step_reliability, step_cost_rub), agent_finish_probability,
    #       agent_max_steps, context_growth_rub); success, cost, steps — из estimate_agent;
    #       p95_steps = percentile_steps(LATENCY_PERCENTILE) оценки агента
    # TODO: LEVEL_HYBRID: префикс — цепочка из шага route и (n - 1) шагов workflow; затем агент в одном шаге:
    #       AgentRunModel(StepModel("agent_step", ...), hybrid_finish_probability, hybrid_max_steps, context_growth_rub).
    #       reach = произведение outcome.accepted по prefix.outcomes (агент запускается только после префикса)
    #       success = prefix.success_probability * agent.success_probability
    #       cost = prefix.expected_cost_rub + reach * agent.expected_cost_rub
    #       steps = prefix.expected_llm_calls + reach * agent.expected_steps
    #       p95_steps = (n - 1) * workflow_attempts + 1 + agent.percentile_steps(LATENCY_PERCENTILE)
    # TODO: LEVEL_PLANNER: префикс — один шаг StepModel("plan", plan_reliability, plan_cost_rub);
    #       агент: StepModel("act", ...), planner_finish_probability, planner_max_steps, context_growth_rub;
    #       success, cost, steps, reach — по тем же формулам, что у гибрида; p95_steps = 1 + agent.percentile_steps(...)
    # TODO: measured_success is not None -> success_probability = measured_success, measured = True
    #       (стоимость и шаги остаются модельными)
    # TODO: expected_latency_s = steps * step_latency_s; p95_latency_s = p95_steps * step_latency_s
    ...


# --------------------------------------------------------------------------
# Упражнение 2: ограничения и рекомендация
# --------------------------------------------------------------------------


def exclusions(estimate: LevelEstimate, profile: TaskProfile) -> tuple[str, ...]:
    # TODO: коды нарушенных ограничений в порядке EXCL_BUDGET, EXCL_SLA, EXCL_AUDIT (пустой кортеж — нарушений нет)
    #       EXCL_BUDGET: expected_cost_rub > budget_rub (равенство допустимо)
    #       EXCL_SLA: p95_latency_s > latency_sla_s
    #       EXCL_AUDIT: profile.needs_audit и уровень выше AUDIT_MAX_LEVEL (сравнивайте через level_rank)
    ...


def total_expected_cost_rub(estimate: LevelEstimate, profile: TaskProfile) -> float:
    # TODO: expected_cost_rub + (1 - success_probability) * error_cost_rub
    ...


def recommend(
    profile: TaskProfile,
    assumptions: AutonomyAssumptions | None = None,
    *,
    measured_success: Mapping[str, float] | None = None,
) -> Recommendation:
    # TODO: required = required_level(profile); estimates — estimate_level для каждого уровня из LEVELS
    #       (measured_success.get(level) передавайте как измеренную долю успеха; словарь не изменяйте)
    # TODO: excluded = {уровень: коды} только для уровней, где exclusions не пуст; feasible — остальные, в порядке LEVELS
    # TODO: выбор уровня («минимально достаточная автономия»):
    #       1) есть допустимые уровни не ниже required -> самый НИЗКИЙ из них; satisfied=True;
    #          reasons = (REQUIRED_REASON[required], REASON_MINIMAL_SUFFICIENT)
    #       2) иначе есть допустимые ниже required -> самый ВЫСОКИЙ из них; satisfied=False;
    #          reasons = (REQUIRED_REASON[required], REASON_LIMITED_BY_CONSTRAINTS), warnings += WARN_BELOW_REQUIRED
    #       3) иначе (допустимых нет) -> LEVEL_CHAIN; satisfied=False; reasons как в п. 2, warnings += WARN_NO_FEASIBLE_LEVEL
    # TODO: повышение по измерениям — только при satisfied и success_probability выбранного уровня < target_success.
    #       Кандидат: допустимый уровень выше выбранного, у которого estimate.measured is True, прирост успеха
    #       >= MIN_SUCCESS_GAIN и total_expected_cost_rub строго меньше, чем у выбранного.
    #       Из кандидатов берите с наименьшим total_expected_cost_rub (при равенстве — с меньшей автономией).
    #       Повышение заменяет REASON_MINIMAL_SUFFICIENT на REASON_ESCALATED_BY_MEASUREMENT
    # TODO: если у итогового уровня success_probability < target_success -> warnings += WARN_BELOW_TARGET (последним)
    # TODO: base_pattern = LEVEL_PATTERN[level]; alternatives — оценки всех уровней в порядке LEVELS;
    #       requires_approval = profile.irreversible и уровень не ниже LEVEL_HYBRID
    ...


# --------------------------------------------------------------------------
# Текстовый отчёт (готово, не менять)
# --------------------------------------------------------------------------

_TEXTS: Mapping[str, str] = {
    REASON_FIXED_STEPS: "последовательность шагов известна заранее и не меняется",
    REASON_KNOWN_BRANCHES: "маршруты известны заранее, достаточно выбрать ветку",
    REASON_LOCALIZED_VARIABILITY: "вариативность сосредоточена в одном шаге: агент нужен только в нём",
    REASON_OPEN_SEQUENCE: "порядок шагов зависит от промежуточных результатов",
    REASON_NEEDS_PLANNING: "подзадачи выясняются по ходу, нужен явный план",
    REASON_MINIMAL_SUFFICIENT: "выбран минимальный из достаточных уровней, лишняя автономия не покупается",
    REASON_ESCALATED_BY_MEASUREMENT: "автономия повышена: измерения показывают выигрыш, который окупает рост стоимости",
    REASON_LIMITED_BY_CONSTRAINTS: "нужный уровень не проходит по ограничениям",
    WARN_BELOW_REQUIRED: "рекомендованный уровень ниже необходимого: ставьте человека в контур и сократите охват задачи",
    WARN_NO_FEASIBLE_LEVEL: "ни один уровень не укладывается в бюджет, SLA и требования аудита",
    WARN_BELOW_TARGET: "ожидаемая доля успеха ниже цели: измерьте качество на размеченных примерах",
    EXCL_BUDGET: "бюджет",
    EXCL_SLA: "SLA по задержке",
    EXCL_AUDIT: "требования аудита",
}


def format_recommendation(rec: Recommendation) -> str:
    est = rec.estimate
    lines = [
        f"Уровень: {rec.level} (необходимый минимум: {rec.required_level})",
        f"Успех {est.success_probability:.1%}, цена запуска {est.expected_cost_rub:.2f} руб., "
        f"цена успеха {est.cost_per_success_rub:.2f} руб., p95 задержки {est.p95_latency_s:.0f} с",
    ]
    if rec.base_pattern is not None:
        lines.append(f"Каркас: {rec.base_pattern}, вызовы ограничены: {PATTERN_INFO[rec.base_pattern].bounded_by}")
    lines.extend(f"+ {_TEXTS.get(code, code)}" for code in rec.reasons)
    lines.extend(f"! {_TEXTS.get(code, code)}" for code in rec.warnings)
    for lvl, codes in rec.excluded.items():
        lines.append(f"- {lvl}: " + ", ".join(_TEXTS.get(c, c) for c in codes))
    if rec.requires_approval:
        lines.append("! необратимые действия: подтверждение человеком обязательно")
    return "\n".join(lines)
