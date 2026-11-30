from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Iterable, Sequence

from app.routing.experiments import ARM_CONTROL, ARM_TREATMENT, StopRule, required_sample_size
from app.routing.shadow import wilson_lower_bound


__all__ = [
    "ARMS",
    "DECISION_CONTINUE",
    "DECISION_SHIP",
    "DECISION_HOLD",
    "DECISION_ROLLBACK",
    "DECISION_INVALID",
    "GUARD_OK",
    "GUARD_UNCERTAIN",
    "GUARD_VIOLATED",
    "SRM_ALPHA",
    "DEFAULT_BOOTSTRAP",
    "AbAnalysisError",
    "UnitOutcome",
    "RatioMetric",
    "METRIC_RESOLVED",
    "METRIC_COST",
    "METRIC_LATENCY",
    "split_arms",
    "SrmResult",
    "srm_check",
    "ExperimentPlan",
    "plan_experiment",
    "PeekingResult",
    "simulate_peeking",
    "Interval",
    "bootstrap_effect",
    "GuardrailSpec",
    "GuardrailResult",
    "guardrails_from_rule",
    "check_guardrails",
    "AbReport",
    "decide",
]

ARMS = (ARM_CONTROL, ARM_TREATMENT)

DECISION_CONTINUE = "continue"   # горизонт не достигнут: решения нет, эксперимент идёт
DECISION_SHIP = "ship"           # основная метрика выросла, guardrail-метрики в норме
DECISION_HOLD = "hold"           # эффекта нет или вывод неопределён: не выкатываем
DECISION_ROLLBACK = "rollback"   # основная метрика ухудшилась или нарушен guardrail
DECISION_INVALID = "invalid"     # эксперимент сломан (SRM): эффект не читаем

GUARD_OK = "ok"
GUARD_UNCERTAIN = "uncertain"
GUARD_VIOLATED = "violated"

SRM_ALPHA = 0.001
DEFAULT_BOOTSTRAP = 1000
COMPLAINT_GUARDRAIL = "complaint_rate"


class AbAnalysisError(ValueError):
    """Данные эксперимента или параметры анализа заданы неверно."""


# --- Данные ---------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class UnitOutcome:
    """Итог по одной единице рандомизации (например, по пользователю) за весь эксперимент."""

    unit_id: str
    arm: str
    requests: int
    successes: int
    cost_rub: float
    latency_s: float
    complaints: int = 0

    def __post_init__(self) -> None:
        # TODO: AbAnalysisError (текст называет unit_id), если: unit_id пуст; arm не из ARMS; requests < 1;
        #       successes или complaints вне 0..requests; cost_rub или latency_s отрицательны
        ...


@dataclass(frozen=True)
class RatioMetric:
    """Метрика-отношение: сумма поля numerator по группе, делённая на сумму поля denominator."""

    name: str
    numerator: str
    denominator: str = "requests"
    higher_is_better: bool = True


METRIC_RESOLVED = RatioMetric("resolved_rate", "successes")
METRIC_COST = RatioMetric("cost_per_request", "cost_rub", higher_is_better=False)
METRIC_LATENCY = RatioMetric("latency_per_request", "latency_s", higher_is_better=False)


def split_arms(units: Iterable[UnitOutcome]) -> tuple[list[UnitOutcome], list[UnitOutcome]]:
    # TODO: разложить единицы по группам (control, treatment) в порядке появления
    # TODO: повторный unit_id (в той же или в другой группе) -> AbAnalysisError с этим unit_id:
    #       единица в двух группах — загрязнение эксперимента
    ...


# --- SRM --------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class SrmResult:
    chi2: float
    p_value: float
    passed: bool
    expected_control: float
    expected_treatment: float


def srm_check(
    n_control: int,
    n_treatment: int,
    expected_treatment_share: float = 0.5,
    alpha: float = SRM_ALPHA,
) -> SrmResult:
    # TODO: AbAnalysisError: отрицательные числа, нулевая сумма, доля вне (0, 1)
    # TODO: ожидаемые числа: treatment = total * share, control = total - treatment
    # TODO: chi2 = сумма (наблюдаемое - ожидаемое)^2 / ожидаемое по двум группам
    # TODO: p_value для одной степени свободы: math.erfc(math.sqrt(chi2 / 2)); passed = p_value >= alpha
    ...


# --- План ---------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class ExperimentPlan:
    units_per_arm: int
    days_needed: int
    horizon_days: int


def plan_experiment(
    p_baseline: float,
    min_detectable_diff: float,
    *,
    daily_units_per_arm: float,
    rule: StopRule | None = None,
) -> ExperimentPlan:
    # TODO: daily_units_per_arm <= 0 -> AbAnalysisError; rule по умолчанию StopRule()
    # TODO: units_per_arm = max(required_sample_size(p_baseline, min_detectable_diff), rule.min_units)
    # TODO: days_needed = ceil(units_per_arm / daily_units_per_arm)
    # TODO: horizon_days = days_needed, округлённое ВВЕРХ до целых недель, но не меньше 7 (недельная сезонность)
    ...


# --- Подглядывание ------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class PeekingResult:
    trials: int
    looks: int
    fixed_rate: float     # доля ложных побед, если смотреть один раз в конце
    peeking_rate: float   # доля ложных побед, если остановиться на первом значимом взгляде


def simulate_peeking(
    rng: random.Random,
    *,
    p: float = 0.5,
    n_per_arm: int = 1000,
    looks: int = 10,
    trials: int = 200,
    z_crit: float = 1.96,
) -> PeekingResult:
    # A/A-симуляция: обе группы с одной и той же вероятностью успеха p, настоящего эффекта нет.
    # TODO: AbAnalysisError, если p вне (0, 1), n_per_arm < 1, trials < 1 или looks вне 1..n_per_arm
    # TODO: контрольные точки: n_per_arm * (k + 1) // looks для k = 0..looks-1
    # TODO: в каждом испытании сначала n_per_arm исходов группы A, затем n_per_arm группы B (rng.random() < p)
    # TODO: в каждой контрольной точке — z-статистика двух долей с объединённой долей
    #       (pooled = (xa + xb) / (2n); z = (xb - xa) / n / sqrt(pooled * (1 - pooled) * 2 / n); дисперсия 0 -> z = 0)
    # TODO: fixed_rate — доля испытаний, где |z| >= z_crit в ПОСЛЕДНЕЙ точке; peeking_rate — где это случилось
    #       хотя бы в одной точке
    ...


# --- Bootstrap ----------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float

    @property
    def excludes_zero(self) -> bool:
        return self.low > 0 or self.high < 0


def bootstrap_effect(
    control: Sequence[UnitOutcome],
    treatment: Sequence[UnitOutcome],
    metric: RatioMetric,
    rng: random.Random,
    *,
    n_boot: int = DEFAULT_BOOTSTRAP,
    alpha: float = 0.05,
    relative: bool = False,
) -> Interval:
    # TODO: AbAnalysisError: пустая группа; n_boot < 1; alpha вне (0, 1)
    # TODO: метрика группы = sum(поле numerator) / sum(поле denominator) по единицам (отношение сумм, не среднее долей)
    # TODO: эффект = treatment - control; при relative=True — treatment / control - 1
    #       (контрольная метрика 0 -> AbAnalysisError для точечной оценки; такую bootstrap-выборку пропустить)
    # TODO: replicate: ic = rng.choices(range(len(control)), k=len(control)), затем it так же для treatment —
    #       ресемплируются ЕДИНИЦЫ РАНДОМИЗАЦИИ целиком, а не отдельные запросы
    # TODO: отсортировать эффекты; low = samples[int(m * alpha / 2)], high = samples[min(m - 1, int(m * (1 - alpha / 2)))]
    ...


# --- Guardrail-метрики --------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class GuardrailSpec:
    metric: RatioMetric
    max_relative_change: float   # допустимое ухудшение, например 0.10 = на 10%


@dataclass(frozen=True)
class GuardrailResult:
    name: str
    status: str
    observed: float   # наблюдаемое ухудшение (для complaint_rate — разность долей)
    limit: float
    reason: str


def guardrails_from_rule(rule: StopRule) -> list[GuardrailSpec]:
    # TODO: [GuardrailSpec(METRIC_COST, rule.max_cost_ratio - 1), GuardrailSpec(METRIC_LATENCY, rule.max_latency_ratio - 1)],
    #       допуски округлить round(x, 6)
    ...


def _ratio_guardrail(
    control: Sequence[UnitOutcome],
    treatment: Sequence[UnitOutcome],
    spec: GuardrailSpec,
    rng: random.Random,
    n_boot: int,
    alpha: float,
) -> GuardrailResult:
    # TODO: интервал ОТНОСИТЕЛЬНОГО эффекта (relative=True)
    # TODO: «ухудшение» — рост для метрики, где меньше лучше, и падение (знак и границы переворачиваются), если higher_is_better
    # TODO: low > допуск -> GUARD_VIOLATED; high <= допуск -> GUARD_OK; иначе GUARD_UNCERTAIN
    # TODO: observed — точечное ухудшение, limit — допуск; reason начинается с имени метрики
    ...


def _complaint_guardrail(
    control: Sequence[UnitOutcome],
    treatment: Sequence[UnitOutcome],
    tolerance: float,
) -> GuardrailResult:
    # TODO: доля единиц с complaints > 0 в каждой группе (считаются единицы, а не жалобы); порог = доля control + tolerance
    # TODO: нижняя граница Уилсона доли treatment (wilson_lower_bound) > порога -> GUARD_VIOLATED;
    #       иначе доля treatment > порога -> GUARD_UNCERTAIN; иначе GUARD_OK
    # TODO: name = COMPLAINT_GUARDRAIL, observed = разность долей, limit = tolerance
    ...


def check_guardrails(
    control: Sequence[UnitOutcome],
    treatment: Sequence[UnitOutcome],
    specs: Sequence[GuardrailSpec],
    rule: StopRule,
    rng: random.Random,
    *,
    n_boot: int = DEFAULT_BOOTSTRAP,
    alpha: float = 0.05,
) -> list[GuardrailResult]:
    # TODO: по результату на каждую спецификацию (по порядку specs), затем последним — жалобы с допуском rule.tolerance
    ...


# --- Решение ------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class AbReport:
    decision: str
    reason: str
    units_control: int
    units_treatment: int
    srm: SrmResult
    effect: Interval | None = None
    guardrails: tuple[GuardrailResult, ...] = field(default_factory=tuple)


def decide(
    units: Iterable[UnitOutcome],
    plan: ExperimentPlan,
    rule: StopRule,
    rng: random.Random,
    *,
    primary: RatioMetric = METRIC_RESOLVED,
    guardrails: Sequence[GuardrailSpec] | None = None,
    expected_treatment_share: float = 0.5,
    min_effect: float = 0.0,
    n_boot: int = DEFAULT_BOOTSTRAP,
    alpha: float = 0.05,
    srm_alpha: float = SRM_ALPHA,
) -> AbReport:
    # TODO: split_arms; srm_check на числах единиц с expected_treatment_share и srm_alpha
    # TODO: SRM не пройден -> AbReport(DECISION_INVALID, причина со словом "SRM"), без effect и guardrails
    # TODO: min(units_control, units_treatment) < max(plan.units_per_arm, rule.min_units) -> DECISION_CONTINUE
    #       (причина называет числа), без effect и guardrails: до горизонта решений нет
    # TODO: guardrails=None -> guardrails_from_rule(rule); effect = bootstrap_effect(primary); результаты check_guardrails
    # TODO: «хорошая» сторона эффекта: для higher_is_better как есть, иначе границы меняются местами и знак переворачивается
    # TODO: порядок решений: нарушен guardrail -> ROLLBACK (в причине имя метрики); хорошая верхняя граница < 0 -> ROLLBACK;
    #       хорошая нижняя граница > min_effect и нет uncertain -> SHIP; > min_effect, но есть uncertain -> HOLD
    #       (в причине имя метрики); иначе HOLD
    ...
