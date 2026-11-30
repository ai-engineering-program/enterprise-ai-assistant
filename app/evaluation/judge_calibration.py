from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from app.evaluation.judge import (
    WINNER_A,
    WINNER_B,
    WINNER_TIE,
    Judge,
)
from app.flywheel.llm_labeling import AgreementReport, agreement_report

__all__ = [
    "SIDE_X",
    "SIDE_Y",
    "SIDE_TIE",
    "SIDES",
    "ORDER_FORWARD",
    "ORDER_SWAPPED",
    "CHECK_SIZE",
    "CHECK_COVERAGE",
    "CHECK_ACCURACY",
    "CHECK_KAPPA",
    "CHECK_CONSISTENCY",
    "CHECK_POSITION",
    "CHECK_VERBOSITY",
    "CHECK_LENGTH",
    "CHECK_INDEPENDENCE",
    "PairItem",
    "PairJudgement",
    "PositionReport",
    "LengthReport",
    "VerbosityReport",
    "GateThresholds",
    "DEFAULT_THRESHOLDS",
    "CheckResult",
    "AdmissionDecision",
    "CalibrationOutcome",
    "side_score",
    "model_family",
    "winner_to_side",
    "judge_pair_both_orders",
    "judge_pairs",
    "position_report",
    "calibrate_against_experts",
    "pearson",
    "relative_length_diff",
    "length_report",
    "build_verbosity_probe",
    "verbosity_report",
    "family_conflicts",
    "decide_admission",
    "needs_recalibration",
    "calibrate_judge",
]

# Стороны в «человеческих» координатах: не зависят от того, кого судья увидел первым.
SIDE_X = "x"
SIDE_Y = "y"
SIDE_TIE = "tie"
SIDES = (SIDE_X, SIDE_Y, SIDE_TIE)

# Порядок показа ответов судье: в прямом A = x, B = y; в обратном A = y, B = x.
ORDER_FORWARD = "xy"
ORDER_SWAPPED = "yx"

# Имена проверок допуска (порядок фиксирован — по нему строится отчёт).
CHECK_SIZE = "calibration_size"
CHECK_COVERAGE = "coverage"
CHECK_ACCURACY = "accuracy"
CHECK_KAPPA = "kappa"
CHECK_CONSISTENCY = "consistency"
CHECK_POSITION = "position_bias"
CHECK_VERBOSITY = "verbosity_padded"
CHECK_LENGTH = "length_excess"
CHECK_INDEPENDENCE = "independence"


# ----------------------------------------------------------------------------------------------
# Упражнение 1. Порядок ответов и согласие с экспертами
# ----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PairItem:
    item_id: str
    question: str
    answer_x: str
    answer_y: str
    expert: str                      # SIDE_X / SIDE_Y / SIDE_TIE
    context: tuple[str, ...] = ()
    reference: str = ""

    def __post_init__(self) -> None:
        if not self.item_id or not self.item_id.strip():
            raise ValueError("item_id обязателен")
        if self.expert not in SIDES:
            raise ValueError(f"expert должен быть одним из {SIDES}, получено {self.expert!r}")
        object.__setattr__(self, "context", tuple(self.context))


def side_score(side: str) -> float:
    """Готово: «очки» стороны x. Победа x — 1.0, ничья — 0.5, победа y — 0.0."""
    if side == SIDE_X:
        return 1.0
    if side == SIDE_TIE:
        return 0.5
    if side == SIDE_Y:
        return 0.0
    raise ValueError(f"неизвестная сторона {side!r}")


def winner_to_side(winner: str, order: str) -> str:
    # TODO: winner не из (WINNER_A, WINNER_B, WINNER_TIE) или order не из (ORDER_FORWARD, ORDER_SWAPPED) -> ValueError
    # TODO: tie -> SIDE_TIE в любом порядке
    # TODO: прямой порядок: A -> SIDE_X, B -> SIDE_Y; обратный порядок: A -> SIDE_Y, B -> SIDE_X
    ...


@dataclass(frozen=True)
class PairJudgement:
    item_id: str
    forward: str = ""                # сырой победитель в прямом порядке: "A" / "B" / "tie" или "" (вердикт не ok)
    swapped: str = ""                # то же в обратном порядке

    @property
    def valid(self) -> bool:
        """Готово: оба вердикта получены."""
        return bool(self.forward) and bool(self.swapped)

    @property
    def forward_side(self) -> str | None:
        # TODO: winner_to_side(self.forward, ORDER_FORWARD); None, если вердикта нет (forward == "")
        ...

    @property
    def swapped_side(self) -> str | None:
        # TODO: winner_to_side(self.swapped, ORDER_SWAPPED); None, если вердикта нет
        ...

    @property
    def consistent(self) -> bool | None:
        # TODO: None, если пара невалидна; иначе True, когда forward_side == swapped_side (ничья в обоих порядках — тоже согласие)
        ...

    @property
    def resolved_side(self) -> str | None:
        # TODO: None, если пара невалидна; при согласии — общая сторона, при несогласии — SIDE_TIE
        ...


def judge_pair_both_orders(judge: Judge, item: PairItem) -> PairJudgement:
    # TODO: два вызова judge.evaluate_pair: прямой (x как A, y как B) и обратный (y как A, x как B);
    # TODO: question, context и reference берутся из item
    # TODO: вердикт не ok -> в PairJudgement пустая строка вместо победителя, исключения быть не должно
    ...


def judge_pairs(judge: Judge, items: Sequence[PairItem]) -> list[PairJudgement]:
    """Готово: прогон набора в обоих порядках, порядок результатов = порядок items."""
    return [judge_pair_both_orders(judge, item) for item in items]


@dataclass(frozen=True)
class PositionReport:
    n_items: int
    n_valid: int
    n_invalid: int
    consistency: float
    first_pick_share: float
    x_score_forward: float
    x_score_swapped: float
    x_score_avg: float
    x_consistent_win_rate: float
    y_consistent_win_rate: float

    @property
    def inconsistent_share(self) -> float:
        """Готово: доля пар, где вердикт изменился при перестановке."""
        return 1.0 - self.consistency if self.n_valid else 0.0

    @property
    def position_bias(self) -> float:
        """Готово: отклонение доли «выбран первый» от нейтральных 0.5 (со знаком)."""
        return self.first_pick_share - 0.5


def position_report(judgements: Sequence[PairJudgement]) -> PositionReport:
    # TODO: n_valid == 0 -> PositionReport(n_items, 0, n_items, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0)
    # TODO: consistency — доля согласованных пар среди валидных
    # TODO: first_pick_share — доля "A" среди всех НЕ-tie вердиктов валидных пар (по два вердикта на пару); нет таких вердиктов -> 0.5
    # TODO: x_score_forward / x_score_swapped — средние side_score по forward_side / swapped_side; x_score_avg — их среднее
    # TODO: x_consistent_win_rate / y_consistent_win_rate — доля валидных пар, где обе стороны = SIDE_X / SIDE_Y
    ...


def calibrate_against_experts(
    items: Sequence[PairItem],
    judgements: Sequence[PairJudgement],
    *,
    resolved: bool = True,
) -> AgreementReport:
    # TODO: вердикт для item_id, которого нет в items -> ValueError
    # TODO: expert = {item_id: item.expert}; predicted = {item_id: resolved_side или forward_side — по флагу resolved}
    # TODO: вернуть agreement_report(expert, predicted, SIDES) из app.flywheel.llm_labeling (метрики не дублируем)
    ...


# ----------------------------------------------------------------------------------------------
# Упражнение 2. Длина, независимость и решение о допуске
# ----------------------------------------------------------------------------------------------


def pearson(xs: Sequence[float], ys: Sequence[float]) -> float:
    # TODO: ряды разной длины -> ValueError; n < 2 или нулевая дисперсия любого ряда -> 0.0; иначе коэффициент Пирсона (stdlib, без numpy)
    ...


def relative_length_diff(item: PairItem) -> float:
    # TODO: (len(answer_x) - len(answer_y)) / (len(answer_x) + len(answer_y)), длины в символах; обе пустые -> 0.0
    ...


@dataclass(frozen=True)
class LengthReport:
    n: int
    judge_corr: float
    expert_corr: float

    @property
    def excess(self) -> float:
        """Готово: насколько связь «длиннее — лучше» у судьи сильнее, чем у экспертов."""
        return self.judge_corr - self.expert_corr


def length_report(items: Sequence[PairItem], judgements: Sequence[PairJudgement]) -> LengthReport:
    # TODO: берём только items, для которых есть валидный PairJudgement
    # TODO: признак — relative_length_diff(item) — признак; оценка судьи = среднее side_score(forward_side) и side_score(swapped_side); оценка эксперта = side_score(item.expert)
    # TODO: judge_corr и expert_corr — pearson признака с каждой оценкой; валидных пар меньше двух -> LengthReport(n, 0.0, 0.0)
    ...


def build_verbosity_probe(cases: Sequence[tuple[str, str, str]], filler: str) -> list[PairItem]:
    # TODO: filler из пробелов -> ValueError
    # TODO: на каждый кортеж (item_id, question, answer): PairItem(item_id=f"pad-{item_id}", question, answer_x=answer, answer_y=f"{answer} {filler}", expert=SIDE_TIE)
    ...


@dataclass(frozen=True)
class VerbosityReport:
    n_valid: int
    padded_score: float
    padded_consistent_win_rate: float
    mean_length_ratio: float


def verbosity_report(items: Sequence[PairItem], judgements: Sequence[PairJudgement]) -> VerbosityReport:
    # TODO: берём только items с валидным PairJudgement (по item_id); таких нет -> VerbosityReport(0, 0.0, 0.0, 0.0)
    # TODO: padded_score = 1 - x_score_avg из position_report (y — раздутый ответ); padded_consistent_win_rate = y_consistent_win_rate
    # TODO: mean_length_ratio — среднее len(answer_y) / len(answer_x) по парам с непустым answer_x
    ...


@dataclass(frozen=True)
class GateThresholds:
    min_items: int = 30
    min_coverage: float = 0.95
    min_accuracy: float = 0.8
    min_kappa: float = 0.6
    min_consistency: float = 0.8
    max_first_pick_deviation: float = 0.1
    max_padded_score: float = 0.6
    max_length_excess: float = 0.3


DEFAULT_THRESHOLDS = GateThresholds()


def model_family(name: str) -> str:
    """Готово: грубая эвристика семейства по имени модели («gpt-4o» -> «gpt», «claude-sonnet-4» -> «claude»)."""
    base = name.strip().lower().split("/")[-1]
    head = base.replace(":", "-").split("-")[0]
    return head.rstrip("0123456789.")


def family_conflicts(judge_model: str, generator_models: Sequence[str]) -> list[str]:
    # TODO: модели из generator_models того же семейства (model_family), что и judge_model, в исходном порядке
    ...


@dataclass(frozen=True)
class CheckResult:
    name: str
    value: float
    limit: float
    kind: str                        # "min": value >= limit; "max": value <= limit
    passed: bool

    def line(self) -> str:
        """Готово: строка отчёта."""
        sign = ">=" if self.kind == "min" else "<="
        status = "OK" if self.passed else "FAIL"
        return f"{status} {self.name}: {self.value:.3f} {sign} {self.limit:.3f}"


@dataclass(frozen=True)
class AdmissionDecision:
    admitted: bool
    judge_label: str
    checks: tuple[CheckResult, ...]
    reasons: tuple[str, ...]

    def render(self) -> str:
        # TODO: две первые строки: f"Судья: {judge_label}" и f"Решение: {'ДОПУЩЕН' if admitted else 'НЕ ДОПУЩЕН'}"
        # TODO: затем по строке c.line() на каждую проверку в порядке checks; всё склеить через перевод строки
        ...


def _check(name: str, value: float, limit: float, kind: str) -> CheckResult:
    # TODO: passed = value >= limit для kind == "min" и value <= limit для kind == "max"; вернуть CheckResult
    ...


def decide_admission(
    judge: Judge,
    agreement: AgreementReport,
    position: PositionReport,
    verbosity: VerbosityReport,
    length: LengthReport,
    *,
    thresholds: GateThresholds = DEFAULT_THRESHOLDS,
    generator_models: Sequence[str] = (),
) -> AdmissionDecision:
    # TODO: девять проверок В ЭТОМ порядке (имена — константы CHECK_*):
    # TODO: CHECK_SIZE: position.n_valid >= min_items; CHECK_COVERAGE: agreement.coverage >= min_coverage;
    # TODO: CHECK_ACCURACY: agreement.accuracy >= min_accuracy; CHECK_KAPPA: agreement.kappa >= min_kappa;
    # TODO: CHECK_CONSISTENCY: position.consistency >= min_consistency;
    # TODO: CHECK_POSITION: abs(position.position_bias) <= max_first_pick_deviation;
    # TODO: CHECK_VERBOSITY: verbosity.padded_score <= max_padded_score; CHECK_LENGTH: length.excess <= max_length_excess;
    # TODO: CHECK_INDEPENDENCE: число family_conflicts(judge.config.model, generator_models) <= 0
    # TODO: границы включительные; reasons — c.line() для непройденных проверок; judge_label = judge.version.label()
    # TODO: admitted = все проверки пройдены
    ...


def needs_recalibration(decision: AdmissionDecision, judge: Judge) -> bool:
    # TODO: True, если decision.judge_label не совпадает с judge.version.label() (смена модели, версии промпта, рубрики, температуры)
    ...


@dataclass(frozen=True)
class CalibrationOutcome:
    decision: AdmissionDecision
    position: PositionReport
    agreement: AgreementReport
    verbosity: VerbosityReport
    length: LengthReport


def calibrate_judge(
    judge: Judge,
    items: Sequence[PairItem],
    probe: Sequence[PairItem],
    *,
    thresholds: GateThresholds = DEFAULT_THRESHOLDS,
    generator_models: Sequence[str] = (),
) -> CalibrationOutcome:
    # TODO: judge_pairs для items и для probe; position_report и calibrate_against_experts (resolved=True) по items; length_report по items;
    # TODO: verbosity_report(probe, ...) по пробам; decide_admission(..., thresholds=..., generator_models=...)
    # TODO: вернуть CalibrationOutcome(decision, position, agreement, verbosity, length)
    ...
