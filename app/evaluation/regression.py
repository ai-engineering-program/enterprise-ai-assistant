from __future__ import annotations

import dataclasses
import math
import statistics
from dataclasses import dataclass, field
from typing import Any, Collection, Iterable, Mapping, Sequence

from app.evaluation.cases import CaseResult, EvalCase, EvalRun
from app.evaluation.slices import (
    DEFAULT_MIN_CASES,
    INTENT,
    RISK,
    UNKNOWN_SLICE,
    wilson_interval,
    slice_report,
)

__all__ = [
    "DECISION_PASS",
    "DECISION_FAIL",
    "EXIT_PASS",
    "EXIT_FAIL",
    "STATUS_REGRESSED",
    "STATUS_IMPROVED",
    "STATUS_UNCHANGED",
    "VERDICT_OK",
    "VERDICT_REGRESSED",
    "VERDICT_UNDERPOWERED",
    "VERDICT_INFO",
    "REASON_DATASET_MISMATCH",
    "REASON_NO_PAIRS",
    "REASON_MISSING_CASES",
    "REASON_NEW_ERRORS",
    "REASON_METRIC",
    "REASON_SLICE",
    "REASON_UNDERPOWERED",
    "REASON_REGRESSED_CASES",
    "PASS_RATE",
    "DEFAULT_CRITICAL_SLICES",
    "RegressionConfig",
    "PairedRuns",
    "CaseDelta",
    "MetricDelta",
    "SliceDelta",
    "Reason",
    "RegressionReport",
    "noise_floor",
    "paired_diff_interval",
    "pair_runs",
    "classify_case",
    "compare_metrics",
    "compare_slices",
    "compare_runs",
    "render_report",
]

DECISION_PASS = "pass"
DECISION_FAIL = "fail"
EXIT_PASS = 0
EXIT_FAIL = 1

STATUS_REGRESSED = "regressed"
STATUS_IMPROVED = "improved"
STATUS_UNCHANGED = "unchanged"

VERDICT_OK = "ok"
VERDICT_REGRESSED = "regressed"
VERDICT_UNDERPOWERED = "underpowered"
VERDICT_INFO = "info"

REASON_DATASET_MISMATCH = "dataset_mismatch"
REASON_NO_PAIRS = "no_paired_cases"
REASON_MISSING_CASES = "missing_cases"
REASON_NEW_ERRORS = "new_errors"
REASON_METRIC = "metric_regression"
REASON_SLICE = "slice_regression"
REASON_UNDERPOWERED = "slice_underpowered"
REASON_REGRESSED_CASES = "too_many_regressed_cases"

PASS_RATE = "pass_rate"
_EPS = 1e-9

DEFAULT_CRITICAL_SLICES: Mapping[str, tuple[str, ...]] = {RISK: ("high",)}


@dataclass(frozen=True)
class RegressionConfig:
    metric_tolerances: Mapping[str, float] = field(default_factory=dict)
    default_tolerance: float = 0.02
    pass_rate_tolerance: float = 0.02
    case_score_tolerance: float = 0.1
    lower_is_better: tuple[str, ...] = ()
    critical_slices: Mapping[str, tuple[str, ...]] = field(default_factory=lambda: dict(DEFAULT_CRITICAL_SLICES))
    report_dimensions: tuple[str, ...] = (INTENT, RISK)
    non_inferiority_margin: float = 0.10
    min_slice_cases: int = DEFAULT_MIN_CASES
    fail_on_underpowered: bool = True
    max_new_errors: int = 0
    max_regressed_cases: int | None = None
    allow_missing_cases: bool = False
    z: float = 1.96

    def __post_init__(self) -> None:
        # TODO: default_tolerance, pass_rate_tolerance, case_score_tolerance — конечные числа >= 0, иначе ValueError
        # TODO: metric_tolerances: непустое имя метрики и конечный допуск >= 0, иначе ValueError; сохранить копией dict
        # TODO: non_inferiority_margin в (0, 1); min_slice_cases >= 1; max_new_errors >= 0;
        #       max_regressed_cases None или >= 0; z > 0 — иначе ValueError
        # TODO: critical_slices: значение может прийти строкой или списком -> привести к tuple[str, ...];
        #       пустое измерение или пустое значение -> ValueError
        # TODO: через object.__setattr__ записать нормализованные metric_tolerances, critical_slices (dict),
        #       lower_is_better и report_dimensions (tuple)
        ...

    def tolerance_for(self, metric: str) -> float:
        # TODO: явный допуск из metric_tolerances выигрывает; иначе для PASS_RATE — pass_rate_tolerance,
        #       для остальных — default_tolerance
        ...

    def is_critical(self, dimension: str, value: str) -> bool:
        # TODO: True, если value входит в critical_slices[dimension]
        ...

    @property
    def dimensions(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys((*self.critical_slices, *self.report_dimensions)))


@dataclass(frozen=True)
class PairedRuns:
    pairs: tuple[tuple[CaseResult, CaseResult], ...]
    only_baseline: tuple[str, ...] = ()
    only_candidate: tuple[str, ...] = ()

    @property
    def case_ids(self) -> tuple[str, ...]:
        return tuple(b.case_id for b, _ in self.pairs)


@dataclass(frozen=True)
class CaseDelta:
    case_id: str
    status: str
    baseline_passed: bool
    candidate_passed: bool
    score_deltas: Mapping[str, float] = field(default_factory=dict)
    reason: str = ""
    slices: Mapping[str, str] = field(default_factory=dict)

    @property
    def flipped(self) -> bool:
        return self.baseline_passed and not self.candidate_passed

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id, "status": self.status,
            "baseline_passed": self.baseline_passed, "candidate_passed": self.candidate_passed,
            "score_deltas": dict(self.score_deltas), "reason": self.reason, "slices": dict(self.slices),
        }


@dataclass(frozen=True)
class MetricDelta:
    name: str
    baseline: float
    candidate: float
    delta: float
    tolerance: float
    n: int
    higher_is_better: bool = True

    @property
    def worsening(self) -> float:
        # TODO: насколько метрика стала хуже: -delta, если выше значит лучше, и +delta, если ниже значит лучше
        ...

    @property
    def regressed(self) -> bool:
        # TODO: True, если ухудшение строго больше допуска (с запасом _EPS на ошибки float)
        ...

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name, "baseline": self.baseline, "candidate": self.candidate, "delta": self.delta,
            "tolerance": self.tolerance, "n": self.n, "higher_is_better": self.higher_is_better,
            "regressed": self.regressed,
        }


@dataclass(frozen=True)
class SliceDelta:
    dimension: str
    value: str
    n: int
    baseline_pass_rate: float
    candidate_pass_rate: float
    delta: float
    diff_low: float
    diff_high: float
    critical: bool
    verdict: str
    margin: float

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class Reason:
    code: str
    message: str
    subject: str = ""

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "message": self.message, "subject": self.subject}


@dataclass(frozen=True)
class RegressionReport:
    decision: str
    reasons: tuple[Reason, ...]
    metric_deltas: tuple[MetricDelta, ...]
    slice_deltas: tuple[SliceDelta, ...]
    regressed_cases: tuple[CaseDelta, ...]
    n_paired: int
    n_improved: int
    n_unchanged: int
    only_baseline: tuple[str, ...] = ()
    only_candidate: tuple[str, ...] = ()
    baseline_id: str = ""
    candidate_id: str = ""

    @property
    def passed(self) -> bool:
        return self.decision == DECISION_PASS

    @property
    def exit_code(self) -> int:
        return EXIT_PASS if self.passed else EXIT_FAIL

    @property
    def reason_codes(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(r.code for r in self.reasons))

    def metric(self, name: str) -> MetricDelta | None:
        return next((m for m in self.metric_deltas if m.name == name), None)

    def slice(self, dimension: str, value: str) -> SliceDelta | None:
        return next((s for s in self.slice_deltas if s.dimension == dimension and s.value == value), None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision, "exit_code": self.exit_code,
            "reasons": [r.to_dict() for r in self.reasons],
            "metric_deltas": [m.to_dict() for m in self.metric_deltas],
            "slice_deltas": [s.to_dict() for s in self.slice_deltas],
            "regressed_cases": [c.to_dict() for c in self.regressed_cases],
            "n_paired": self.n_paired, "n_improved": self.n_improved, "n_unchanged": self.n_unchanged,
            "only_baseline": list(self.only_baseline), "only_candidate": list(self.only_candidate),
            "baseline_id": self.baseline_id, "candidate_id": self.candidate_id,
        }


def noise_floor(deltas: Sequence[float], *, k: float = 2.0) -> float:
    # TODO: k <= 0 -> ValueError; меньше 2 значений или нечисловое/бесконечное значение -> ValueError
    # TODO: вернуть k * выборочное стандартное отклонение (statistics.stdev) дельт A/A-прогонов
    ...


def paired_diff_interval(
    both_passed: int, only_baseline_passed: int, only_candidate_passed: int, both_failed: int, z: float = 1.96
) -> tuple[float, float, float]:
    # Парный доверительный интервал разности долей (метод Ньюкомба с интервалами Уилсона).
    # TODO: отрицательное число в счётчиках -> ValueError; n = сумма четырёх счётчиков; n == 0 -> (0.0, -1.0, 1.0)
    # TODO: p1 = доля прошедших у baseline, p2 = у кандидата; (l1, u1), (l2, u2) = wilson_interval(...) для каждой
    # TODO: phi = (both_passed * both_failed - only_baseline_passed * only_candidate_passed) / sqrt(P),
    #       где P = (a + b)(c + d)(a + c)(b + d) для a=both_passed, b=only_baseline_passed, c=only_candidate_passed,
    #       d=both_failed; при P == 0 phi = 0.0
    # TODO: diff = p2 - p1;
    #       low  = diff - sqrt((p1 - l1)^2 + (u2 - p2)^2 - 2 * phi * (p1 - l1) * (u2 - p2))
    #       high = diff + sqrt((u1 - p1)^2 + (p2 - l2)^2 - 2 * phi * (u1 - p1) * (p2 - l2))
    #       (подкоренное выражение обрежьте снизу нулём; границы low/high — до [-1, 1])
    ...


def pair_runs(baseline: EvalRun, candidate: EvalRun) -> PairedRuns:
    # TODO: сопоставить результаты по case_id; пары — в порядке baseline
    # TODO: only_baseline — id, которых нет у кандидата (порядок baseline); only_candidate — наоборот (порядок кандидата)
    ...


def _worsening(delta: float, name: str, lower_is_better: Collection[str]) -> float:
    # Готово: насколько ухудшилась метрика name при изменении delta (знак учитывает направление)
    return delta if name in lower_is_better else -delta


def classify_case(
    baseline: CaseResult,
    candidate: CaseResult,
    *,
    score_tolerance: float = 0.1,
    lower_is_better: Collection[str] = (),
) -> CaseDelta:
    # TODO: разные case_id или score_tolerance < 0 -> ValueError
    # TODO: score_deltas (candidate - baseline) — по метрикам, которые есть в обоих результатах, ключи по алфавиту;
    #       если хотя бы у одного из результатов есть error — score_deltas пуст
    # TODO: baseline_passed / candidate_passed берутся из CaseResult.passed. Правила по порядку, первое сработавшее:
    #       1. ошибка только у кандидата -> REGRESSED, reason "new error: " + первые 80 символов ошибки
    #       2. ошибка только у baseline -> IMPROVED, reason "error fixed"
    #       3. ошибка у обоих -> UNCHANGED, reason "error in both runs"
    #       4. baseline прошёл, кандидат нет -> REGRESSED, reason "passed -> failed"
    #          (+ ": " + имена метрик кандидата с passed is False через ", ", если они есть)
    #       5. baseline не прошёл, кандидат прошёл -> IMPROVED, reason "failed -> passed"
    #       6. иначе по дельтам: ухудшение метрики СТРОГО больше score_tolerance (с запасом _EPS) -> REGRESSED,
    #          reason "score drop: " + "имя дельта" через ", " (формат f"{name} {delta:+.2f}");
    #          иначе улучшение больше допуска -> IMPROVED, reason "score gain: " + имена через ", ";
    #          иначе UNCHANGED, reason ""
    ...


def compare_metrics(paired: PairedRuns, config: RegressionConfig) -> list[MetricDelta]:
    # TODO: нет пар -> []
    # TODO: первым — PASS_RATE: доля CaseResult.passed по всем парам (ошибки — непройденные кейсы), n = число пар,
    #       допуск config.tolerance_for(PASS_RATE)
    # TODO: далее по каждой метрике (имена по алфавиту): среднее по парам, где у ОБОИХ результатов нет error и
    #       метрика есть; нет таких пар -> метрику пропустить; n = число таких пар;
    #       higher_is_better = имя не входит в config.lower_is_better
    ...


def _restrict(run: EvalRun, ids: Collection[str]) -> EvalRun:
    # Готово: прогон только с результатами из ids
    return dataclasses.replace(run, results=tuple(r for r in run.results if r.case_id in ids))


def compare_slices(
    baseline: EvalRun, candidate: EvalRun, cases: Iterable[EvalCase], config: RegressionConfig
) -> list[SliceDelta]:
    # TODO: pair_runs; рабочий набор — пары, для которых есть EvalCase; оба прогона сузить через _restrict
    #       и построить slice_report(..., config.dimensions, min_cases=config.min_slice_cases) для baseline и кандидата
    # TODO: для каждого среза baseline-отчёта (измерения в порядке config.dimensions, значения как в отчёте):
    #       счётчики по парам кейсов среза (оба прошли / только baseline / только кандидат / оба нет)
    #       -> paired_diff_interval(..., config.z); pass rate берите из SliceStats обоих отчётов
    # TODO: verdict: срез не критичный -> VERDICT_INFO; критичный и n < min_slice_cases -> VERDICT_UNDERPOWERED;
    #       критичный и diff_low < -non_inferiority_margin -> VERDICT_REGRESSED; иначе VERDICT_OK
    # TODO: критичный срез из config.critical_slices, которого нет в данных, добавить как SliceDelta
    #       с n=0, нулевыми долями, diff_low=-1.0, diff_high=1.0, critical=True, VERDICT_UNDERPOWERED
    # TODO: результат отсортировать по (позиция измерения в config.dimensions, значение)
    ...


def compare_runs(
    baseline: EvalRun,
    candidate: EvalRun,
    cases: Iterable[EvalCase],
    config: RegressionConfig | None = None,
) -> RegressionReport:
    # TODO: config по умолчанию RegressionConfig(); pair_runs; reasons собираются в таком порядке (все, не только первая):
    #       1. dataset_version отличается -> REASON_DATASET_MISMATCH
    #       2. нет общих кейсов -> REASON_NO_PAIRS
    #       3. есть кейсы только в одном прогоне и allow_missing_cases=False -> REASON_MISSING_CASES
    #          (message: "<N> cases only in baseline, <M> only in candidate")
    #       4. новые ошибки (у кандидата error, у baseline нет) больше max_new_errors -> REASON_NEW_ERRORS
    #       5. каждая MetricDelta.regressed -> REASON_METRIC, subject = имя метрики, message
    #          f"{name}: {baseline:.3f} -> {candidate:.3f} ({delta:+.3f}), tolerance {tolerance:.3f}"
    #       6. каждый срез с VERDICT_REGRESSED -> REASON_SLICE, subject "dim=value"
    #       7. срез с VERDICT_UNDERPOWERED и fail_on_underpowered -> REASON_UNDERPOWERED, subject "dim=value"
    #       8. max_regressed_cases задан и ухудшившихся кейсов больше -> REASON_REGRESSED_CASES
    # TODO: CaseDelta для каждой пары через classify_case (допуск config.case_score_tolerance, lower_is_better),
    #       в CaseDelta.slices положить срезы кейса из cases (нет кейса — пустой dict)
    # TODO: regressed_cases — только REGRESSED, порядок: сначала перевёрнутые (CaseDelta.flipped), затем по
    #       наименьшей дельте метрики (min по score_deltas, 0.0 если пусто), затем по case_id
    # TODO: срезы считать, только если есть пары (compare_slices); n_improved / n_unchanged — счётчики статусов
    # TODO: decision = DECISION_FAIL, если есть хоть одна причина, иначе DECISION_PASS; baseline_id/candidate_id = run_id
    ...


def render_report(report: RegressionReport, *, max_cases: int = 10) -> str:
    # Формат (строки соединяются "\n", без завершающего перевода строки):
    #   "## Regression check: PASS|FAIL"
    #   "baseline: <id> | candidate: <id> | paired cases: <N>"
    #   ""
    #   если есть причины: "### Reasons", затем "- [<code>] <message>" по причине, затем ""
    #   "### Metrics", "| metric | baseline | candidate | delta | tolerance | status |", "|---|---|---|---|---|---|",
    #   строка на метрику: "| name | 0.900 | 0.850 | -0.050 | 0.020 | REGRESSED |" (status "REGRESSED" или "ok";
    #   числа .3f, дельта со знаком +.3f)
    #   если есть критичные срезы: "", "### Critical slices",
    #   "| slice | n | baseline | candidate | delta | lower bound | verdict |", "|---|---|---|---|---|---|---|",
    #   строка "| risk=high | 60 | 1.000 | 1.000 | +0.000 | -0.030 | ok |"
    #   "" и затем либо "### Regressed cases: none", либо "### Regressed cases (showing K of N)"
    #   и по строке "- <case_id> [k=v, k=v]: <reason>" (срезы по ключам, скобки опускаются, если срезов нет);
    #   если показаны не все — последняя строка "- ... and <N-K> more"
    # TODO: max_cases < 0 -> ValueError; показывать первые max_cases ухудшившихся кейсов
    ...
