from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterable, Mapping, Protocol, Sequence

from app.evaluation.release_gate import (
    DECISION_APPROVED,
    DECISION_PENDING,
    DECISION_REJECTED,
    GateCheck,
    GateDecision,
)
from app.production.testkit import (
    COST_COMPONENTS,
    RERANKER_LITE,
    SLICE_CONTRACTS,
    SLICE_REGULATORY,
    EvalCase,
    Fault,
    Outcome,
    SimRequest,
    SimSystem,
    SystemConfig,
    percentile,
)

__all__ = [
    "BASIS_OBSERVED",
    "BASIS_EXPECTED",
    "BASES",
    "STATUS_OK",
    "STATUS_WARN",
    "STATUS_FAIL",
    "DIRECTION_DECREASE",
    "DIRECTION_INCREASE",
    "METRIC_ACCURACY",
    "METRIC_P95_S",
    "METRIC_MEAN_COST",
    "CHECK_QUALITY_OVERALL",
    "CHECK_QUALITY_SLICE_PREFIX",
    "CHECK_LATENCY",
    "CHECK_COST",
    "CHECK_EFFECT",
    "OVERALL_SLICE",
    "Z95",
    "DECISION_APPROVED",
    "DECISION_PENDING",
    "DECISION_REJECTED",
    "PairedEstimate",
    "ExpectedEffect",
    "Experiment",
    "RunRecord",
    "SystemLike",
    "Evaluator",
    "SliceDelta",
    "ExperimentReport",
    "GatePolicy",
    "Finding",
    "GateVerdict",
    "ExperimentResult",
    "ExperimentJournal",
    "slice_metric",
    "reranker_lite_experiment",
    "paired_proportion",
    "paired_mean",
    "build_report",
    "classify_drop",
    "decide",
    "compare_configs",
    "run_experiment",
]

# --- Константы ---------------------------------------------------------------------------------------------------

# На какой оценке качества принимается решение: на реализованных ответах (correct) или на p_correct стенда.
BASIS_OBSERVED = "observed"
BASIS_EXPECTED = "expected"
BASES = (BASIS_OBSERVED, BASIS_EXPECTED)

STATUS_OK = "ok"
STATUS_WARN = "warn"   # нельзя ни подтвердить, ни отвергнуть: нужен человек или больше данных
STATUS_FAIL = "fail"   # изменение блокируется

DIRECTION_DECREASE = "decrease"
DIRECTION_INCREASE = "increase"

# Метрики, на которые можно ссылаться в ожидаемом эффекте. Срез качества — slice_metric("regulatory").
METRIC_ACCURACY = "accuracy"
METRIC_P95_S = "latency_p95_s"
METRIC_MEAN_COST = "mean_cost_rub"

CHECK_QUALITY_OVERALL = "quality:overall"
CHECK_QUALITY_SLICE_PREFIX = "quality:slice:"
CHECK_LATENCY = "latency"
CHECK_COST = "cost"
CHECK_EFFECT = "expected_effect"

OVERALL_SLICE = "*"
Z95 = 1.96
_EPS = 1e-9


def slice_metric(slice_name: str) -> str:
    return f"{METRIC_ACCURACY}:{slice_name}"


# --- Парная оценка разности --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class PairedEstimate:
    """Разность «кандидат минус baseline» на одних и тех же кейсах с доверительным интервалом."""

    n: int
    delta: float       # кандидат - baseline (для качества положительная разность = улучшение)
    se: float          # стандартная ошибка разности; inf, если n < 2
    ci_low: float
    ci_high: float
    p_value: float     # двусторонний; 1.0, если различий нет или n < 2
    wins: int = 0      # кейсов, где кандидат лучше (для долей: baseline неверно, кандидат верно)
    losses: int = 0    # кейсов, где кандидат хуже


def paired_proportion(base: Sequence[bool], cand: Sequence[bool], *, z: float = Z95) -> PairedEstimate:
    # TODO: длины разные, пусто или z <= 0 -> ValueError
    # TODO: b = число кейсов «baseline верно, кандидат неверно» (losses), c = наоборот (wins), n = len;
    #       delta = (c - b) / n
    # TODO: n >= 2: se = sqrt(max(0, b + c - (c - b)^2 / n)) / n; n < 2: se = inf
    # TODO: ci = delta -/+ z * se (при se = inf границы -inf и +inf)
    # TODO: p_value — точный двусторонний тест знаков по дискордантным парам: m = b + c; m == 0 -> 1.0;
    #       иначе min(1, 2 * P(X <= min(b, c))), X ~ Binomial(m, 1/2); n < 2 -> 1.0
    ...


def paired_mean(base: Sequence[float], cand: Sequence[float], *, z: float = Z95) -> PairedEstimate:
    # TODO: длины разные, пусто или z <= 0 -> ValueError
    # TODO: d_i = cand_i - base_i; delta = среднее d_i; wins/losses — число d_i > 0 и d_i < 0
    #       (сравнивать с допуском _EPS, а не с нулём точно)
    # TODO: n >= 2: se = sqrt(выборочная дисперсия d_i (n - 1) / n); n < 2: se = inf
    # TODO: ci = delta -/+ z * se
    # TODO: p_value = erfc(|delta / se| / sqrt(2)); se == 0 -> 1.0, если delta == 0 (по _EPS), иначе 0.0;
    #       se = inf -> 1.0
    ...


# --- Эксперимент: гипотеза, изменение, ожидаемый эффект -----------------------------------------------------------

@dataclass(frozen=True)
class ExpectedEffect:
    """Что автор обещает: метрика должна измениться в нужную сторону не меньше, чем на min_change (в её единицах)."""

    metric: str          # METRIC_P95_S, METRIC_MEAN_COST, METRIC_ACCURACY или slice_metric(...)
    direction: str       # DIRECTION_DECREASE | DIRECTION_INCREASE
    min_change: float    # >= 0, абсолютная величина (секунды, рубли, доля)

    def __post_init__(self) -> None:
        if self.direction not in (DIRECTION_DECREASE, DIRECTION_INCREASE):
            raise ValueError(f"unknown direction: {self.direction!r}")
        if not math.isfinite(self.min_change) or self.min_change < 0:
            raise ValueError("min_change must be a finite number >= 0")
        if not self.metric:
            raise ValueError("metric must not be empty")

    def confirmed_by(self, change: float) -> bool:
        if self.direction == DIRECTION_DECREASE:
            return change <= -self.min_change + _EPS
        return change >= self.min_change - _EPS


@dataclass(frozen=True)
class Experiment:
    experiment_id: str
    hypothesis: str
    change: Mapping[str, Any]                  # поля SystemConfig -> новые значения
    expected: tuple[ExpectedEffect, ...]
    guard_slices: tuple[str, ...] = ()         # срезы под особым наблюдением: для них действует строгий допуск
    author: str = ""

    def apply(self, config: SystemConfig) -> SystemConfig:
        # TODO: experiment_id и hypothesis (после strip()), change и expected не пустые, иначе ValueError
        # TODO: candidate = config.with_(**change); неизвестное поле -> TypeError пробрасывается как есть
        # TODO: candidate.version == config.version (изменение ничего не меняет, например только name) -> ValueError
        # TODO: вернуть candidate
        ...


def reranker_lite_experiment() -> Experiment:
    """Эксперимент из истории урока: заменить реранкер на lite ради задержки."""
    return Experiment(
        experiment_id="exp-reranker-lite",
        hypothesis="Реранкер lite снизит p95 примерно на 150 мс и почти не повлияет на качество",
        change={"reranker": RERANKER_LITE},
        expected=(ExpectedEffect(METRIC_P95_S, DIRECTION_DECREASE, 0.15),),
        author="ilya.safin",
    )


# --- Прогон на стенде --------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class RunRecord:
    """Результат прогона конфигурации на eval-наборе: колонки по кейсам в порядке набора."""

    config_version: str
    seed: int
    case_ids: tuple[str, ...]
    slices: tuple[str, ...]
    correct: tuple[bool, ...]
    p_correct: tuple[float, ...]
    cost_rub: tuple[float, ...]
    latency_s: tuple[float, ...]
    interactive: tuple[bool, ...]
    cost_components: Mapping[str, float] = field(default_factory=dict)   # средние ₽ на запрос по COST_*
    config_name: str = ""

    def __post_init__(self) -> None:
        n = len(self.case_ids)
        for name in ("slices", "correct", "p_correct", "cost_rub", "latency_s", "interactive"):
            if len(getattr(self, name)) != n:
                raise ValueError(f"column {name} has wrong length")

    @property
    def n(self) -> int:
        return len(self.case_ids)

    def indices(self, slice_name: str | None = None) -> list[int]:
        if slice_name is None or slice_name == OVERALL_SLICE:
            return list(range(self.n))
        return [i for i, s in enumerate(self.slices) if s == slice_name]

    def slice_names(self) -> tuple[str, ...]:
        return tuple(sorted(set(self.slices)))

    def accuracy(self, slice_name: str | None = None) -> float:
        idx = self.indices(slice_name)
        return sum(1 for i in idx if self.correct[i]) / len(idx) if idx else 0.0

    def expected_accuracy(self, slice_name: str | None = None) -> float:
        idx = self.indices(slice_name)
        return sum(self.p_correct[i] for i in idx) / len(idx) if idx else 0.0

    def mean_cost(self) -> float:
        return sum(self.cost_rub) / self.n if self.n else 0.0

    def p95_latency_s(self) -> float:
        values = [lat for lat, inter in zip(self.latency_s, self.interactive) if inter]
        return percentile(values, 95) if values else 0.0


class SystemLike(Protocol):
    def handle(self, request: SimRequest, now_s: float | None = None) -> Outcome: ...


SystemFactory = Callable[[SystemConfig], SystemLike]


class Evaluator:
    """Прогоняет конфигурации на одном eval-наборе с одним seed: тогда сравнение парное.

    Результаты запоминаются по config.version: baseline считается один раз, даже если кандидатов сотня.
    """

    def __init__(
        self,
        cases: Sequence[EvalCase],
        *,
        seed: int = 0,
        faults: Iterable[Fault] = (),
        load_factor: float = 1.0,
        system_factory: SystemFactory | None = None,
    ) -> None:
        self.cases = tuple(cases)
        if not self.cases:
            raise ValueError("eval set must not be empty")
        if len({c.case_id for c in self.cases}) != len(self.cases):
            raise ValueError("duplicate case_id in eval set")
        self.seed = seed
        self._faults = tuple(faults)
        self._load_factor = load_factor
        self._factory = system_factory or self._default_factory
        self._cache: dict[str, RunRecord] = {}

    def _default_factory(self, config: SystemConfig) -> SystemLike:
        return SimSystem(config, faults=self._faults, seed=self.seed, record_traces=False,
                         load_factor=self._load_factor)

    @property
    def runs_done(self) -> int:
        """Сколько прогонов реально выполнено (без попаданий в кэш)."""
        return len(self._cache)

    def run(self, config: SystemConfig) -> RunRecord:
        # TODO: результат уже есть в self._cache[config.version] -> вернуть его, систему не создавать
        # TODO: system = self._factory(config); для каждого кейса по порядку outcome = system.handle(case.request)
        # TODO: колонки RunRecord: case_id, slice (case.slice), correct (bool(outcome.correct): None -> False),
        #       p_correct, cost_rub, latency_s, interactive (outcome.interactive)
        # TODO: cost_components[c] = среднее outcome.cost.get(c, 0.0) по кейсам для каждого c из COST_COMPONENTS
        # TODO: сохранить в кэш и вернуть (seed = self.seed, config_name = config.name)
        ...


# --- Отчёт: качество по срезам, стоимость, задержка ---------------------------------------------------------------

@dataclass(frozen=True)
class SliceDelta:
    slice: str                 # имя среза или OVERALL_SLICE
    n: int
    base_accuracy: float
    cand_accuracy: float
    base_expected: float
    cand_expected: float
    observed: PairedEstimate   # по реализованным ответам (парный тест знаков)
    expected: PairedEstimate   # по p_correct стенда (без шума выборки)

    def estimate(self, basis: str) -> PairedEstimate:
        if basis not in BASES:
            raise ValueError(f"unknown basis: {basis!r}")
        return self.observed if basis == BASIS_OBSERVED else self.expected


@dataclass(frozen=True)
class ExperimentReport:
    baseline_version: str
    candidate_version: str
    n: int
    overall: SliceDelta
    slices: tuple[SliceDelta, ...]          # по возрастанию имени среза
    p95_base_s: float
    p95_cand_s: float
    latency_mean: PairedEstimate | None     # средняя задержка interactive-запросов; None, если их нет
    cost_base_rub: float
    cost_cand_rub: float
    cost: PairedEstimate                    # парная разность стоимости запроса, ₽
    cost_components_delta: Mapping[str, float] = field(default_factory=dict)   # cand - base, ₽ на запрос

    def slice(self, name: str) -> SliceDelta:
        if name == OVERALL_SLICE:
            return self.overall
        for item in self.slices:
            if item.slice == name:
                return item
        raise KeyError(name)

    @property
    def p95_delta_s(self) -> float:
        return self.p95_cand_s - self.p95_base_s

    @property
    def cost_delta_rub(self) -> float:
        return self.cost_cand_rub - self.cost_base_rub

    def metric_change(self, metric: str) -> float:
        """Изменение метрики «кандидат минус baseline» в её единицах. Качество — по реализованным ответам."""
        if metric == METRIC_P95_S:
            return self.p95_delta_s
        if metric == METRIC_MEAN_COST:
            return self.cost_delta_rub
        if metric == METRIC_ACCURACY:
            return self.overall.cand_accuracy - self.overall.base_accuracy
        prefix = METRIC_ACCURACY + ":"
        if metric.startswith(prefix):
            item = self.slice(metric[len(prefix):])
            return item.cand_accuracy - item.base_accuracy
        raise KeyError(f"unknown metric: {metric!r}")

    def worst_slice(self, basis: str = BASIS_OBSERVED) -> SliceDelta:
        """Срез с самой отрицательной разностью (при равенстве — первый по имени)."""
        return min(self.slices, key=lambda s: s.estimate(basis).delta)


def build_report(base: RunRecord, cand: RunRecord, *, z: float = Z95) -> ExperimentReport:
    # TODO: case_ids или slices у прогонов не совпадают -> ValueError (сравнивать можно только на одном наборе)
    # TODO: SliceDelta для OVERALL_SLICE и для каждого среза из base.slice_names():
    #       observed = paired_proportion(correct base/cand по индексам среза),
    #       expected = paired_mean(p_correct base/cand); accuracy и expected_accuracy берутся из RunRecord
    # TODO: p95_base_s / p95_cand_s = RunRecord.p95_latency_s(); latency_mean = paired_mean по interactive-кейсам
    #       (нет interactive-кейсов -> None)
    # TODO: cost = paired_mean(base.cost_rub, cand.cost_rub); cost_base_rub/cost_cand_rub = mean_cost()
    # TODO: cost_components_delta[c] = cand.cost_components.get(c, 0) - base.cost_components.get(c, 0)
    #       по объединению ключей, по возрастанию имени
    # TODO: baseline_version = base.config_version, candidate_version = cand.config_version, n = base.n
    ...


# --- Eval-гейт ---------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class GatePolicy:
    max_overall_drop: float = 0.02        # допустимое падение общей точности (доля, 0.02 = 2 п.п.)
    max_slice_drop: float = 0.03          # допуск для обычного среза
    critical_max_drop: float = 0.01       # допуск для критичных срезов
    critical_slices: tuple[str, ...] = (SLICE_REGULATORY, SLICE_CONTRACTS)
    non_inferiority_margin: float = 0.05  # для критичных: нижняя граница ДИ не должна уходить глубже
    min_slice_cases: int = 30             # меньше кейсов в срезе -> вывод о срезе ненадёжен
    max_p95_regress_s: float = 0.0        # p95 не должен вырасти больше, чем на это
    p95_slo_s: float | None = None        # абсолютный SLO по p95 interactive; None = не проверять
    max_cost_increase_share: float = 0.05 # допустимый относительный рост средней стоимости запроса
    require_expected_effect: bool = True  # не подтверждённый ожидаемый эффект блокирует изменение
    basis: str = BASIS_OBSERVED
    z: float = Z95

    def __post_init__(self) -> None:
        for name in ("max_overall_drop", "max_slice_drop", "critical_max_drop", "non_inferiority_margin",
                     "max_p95_regress_s", "max_cost_increase_share"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a finite number >= 0")
        if self.min_slice_cases < 1:
            raise ValueError("min_slice_cases must be >= 1")
        if self.basis not in BASES:
            raise ValueError(f"unknown basis: {self.basis!r}")
        if self.z <= 0:
            raise ValueError("z must be > 0")
        object.__setattr__(self, "critical_slices", tuple(self.critical_slices))

    def limit_for(self, slice_name: str, extra_critical: Iterable[str] = ()) -> float:
        critical = slice_name in self.critical_slices or slice_name in tuple(extra_critical)
        return self.critical_max_drop if critical else self.max_slice_drop


@dataclass(frozen=True)
class Finding:
    check: str
    status: str
    detail: str
    slice: str = ""


@dataclass(frozen=True)
class GateVerdict:
    decision: str                       # DECISION_APPROVED | DECISION_PENDING | DECISION_REJECTED
    findings: tuple[Finding, ...]
    reasons: tuple[str, ...] = ()       # rejected: detail всех fail; pending: detail всех warn; approved: ()

    @property
    def approved(self) -> bool:
        return self.decision == DECISION_APPROVED

    @property
    def rejected(self) -> bool:
        return self.decision == DECISION_REJECTED

    def failed(self) -> tuple[Finding, ...]:
        return tuple(f for f in self.findings if f.status == STATUS_FAIL)

    def warnings(self) -> tuple[Finding, ...]:
        return tuple(f for f in self.findings if f.status == STATUS_WARN)

    def finding(self, check: str, slice_name: str = "") -> Finding | None:
        return next((f for f in self.findings if f.check == check and f.slice == slice_name), None)

    def render(self) -> str:
        lines = [f"Решение: {self.decision}"]
        for f in self.findings:
            label = f.check if not f.slice or f.check.endswith(f":{f.slice}") else f"{f.check} ({f.slice})"
            lines.append(f"  [{f.status.upper():4}] {label}: {f.detail}")
        return "\n".join(lines)

    def to_gate_decision(self, candidate_id: str) -> GateDecision:
        """Мост к типам курса 8: те же статусы и GateCheck, предупреждения помечены в detail."""
        checks = tuple(
            GateCheck(
                name=f.check if not f.slice or f.check.endswith(f":{f.slice}") else f"{f.check}:{f.slice}",
                passed=f.status != STATUS_FAIL,
                detail=("предупреждение: " if f.status == STATUS_WARN else "") + f.detail,
            )
            for f in self.findings
        )
        return GateDecision(candidate_id=candidate_id, status=self.decision, checks=checks, reasons=self.reasons)


def classify_drop(
    estimate: PairedEstimate,
    *,
    n: int,
    limit: float,
    critical: bool,
    margin: float,
    min_cases: int,
) -> str:
    # TODO: limit < 0, margin < 0 или min_cases < 1 -> ValueError
    # TODO: падение в пределах допуска (estimate.delta >= -limit):
    #         critical и estimate.ci_low < -margin -> STATUS_WARN (нельзя исключить падение глубже margin);
    #         n < min_cases -> STATUS_WARN (мало кейсов); иначе STATUS_OK
    # TODO: падение за пределами допуска:
    #         estimate.ci_high < 0 (падение значимо) -> STATUS_FAIL;
    #         не значимо: STATUS_FAIL для critical, STATUS_WARN для обычного среза
    ...


def decide(report: ExperimentReport, policy: GatePolicy | None = None, experiment: Experiment | None = None) -> GateVerdict:
    # TODO: policy None -> GatePolicy(). guard = experiment.guard_slices (или ()), эксперимент нужен для ожидаемого эффекта
    # TODO: оценка качества = item.estimate(policy.basis)
    # TODO: Finding на общее качество (check=CHECK_QUALITY_OVERALL, limit=max_overall_drop, critical=True),
    #       затем по Finding на каждый срез report.slices (check=CHECK_QUALITY_SLICE_PREFIX + имя, slice=имя;
    #       limit = policy.limit_for(имя, guard); critical = имя в critical_slices или guard).
    #       detail содержит имя среза, разность в п.п. (delta * 100), ДИ, n и допуск
    # TODO: Finding CHECK_LATENCY: FAIL, если p95 кандидата выше p95_slo_s (когда задан) или вырос больше
    #       max_p95_regress_s; иначе OK. detail — p95 до и после в миллисекундах
    # TODO: Finding CHECK_COST: относительный рост = cost_delta_rub / cost_base_rub (база 0 и рост > 0 -> inf);
    #       рост больше max_cost_increase_share: FAIL, если ДИ роста целиком выше нуля (cost.ci_low > 0), иначе WARN;
    #       иначе OK. detail — стоимость до и после и вклад компонентов с наибольшим ростом
    # TODO: для каждого ExpectedEffect эксперимента Finding CHECK_EFFECT (slice = метрика): подтверждён ->
    #       OK, иначе FAIL при policy.require_expected_effect, иначе WARN. Без эксперимента такие Finding не нужны
    # TODO: решение: есть FAIL -> DECISION_REJECTED (reasons = detail всех FAIL); иначе есть WARN ->
    #       DECISION_PENDING (reasons = detail всех WARN); иначе DECISION_APPROVED (reasons = ())
    ...


# --- Эксперимент целиком и журнал --------------------------------------------------------------------------------

def compare_configs(
    evaluator: Evaluator,
    baseline: SystemConfig,
    candidate: SystemConfig,
    *,
    policy: GatePolicy | None = None,
    experiment: Experiment | None = None,
) -> tuple[ExperimentReport, GateVerdict]:
    # TODO: прогнать оба конфига через evaluator.run (baseline берётся из кэша, если уже считался),
    #       report = build_report(..., z=policy.z), verdict = decide(report, policy, experiment)
    ...


@dataclass(frozen=True)
class ExperimentResult:
    experiment: Experiment
    baseline_version: str
    candidate_version: str
    config_diff: Mapping[str, tuple[Any, Any]]    # {поле: (baseline, кандидат)}
    report: ExperimentReport
    verdict: GateVerdict
    seq: int = 0                                  # номер в журнале, с 1; 0 = в журнал не записан


def run_experiment(
    experiment: Experiment,
    evaluator: Evaluator,
    baseline: SystemConfig,
    *,
    policy: GatePolicy | None = None,
    journal: "ExperimentJournal | None" = None,
) -> ExperimentResult:
    # TODO: candidate = experiment.apply(baseline); report, verdict = compare_configs(..., experiment=experiment)
    # TODO: ExperimentResult с config_diff = baseline.diff(candidate), версиями baseline и кандидата
    # TODO: journal задан -> вернуть journal.record(result) (с проставленным seq), иначе result как есть
    ...


class ExperimentJournal:
    """Журнал экспериментов: что пробовали, что решил гейт и почему. Отклонённые попытки хранятся наравне с принятыми."""

    def __init__(self) -> None:
        self._results: list[ExperimentResult] = []

    def __len__(self) -> int:
        return len(self._results)

    @property
    def results(self) -> tuple[ExperimentResult, ...]:
        return tuple(self._results)

    def record(self, result: ExperimentResult) -> ExperimentResult:
        # TODO: experiment_id уже есть в журнале -> ValueError
        # TODO: сохранить копию результата с seq = len(журнал) + 1 (dataclasses.replace) и вернуть её
        ...

    def get(self, experiment_id: str) -> ExperimentResult:
        # TODO: результат по experiment_id; нет такого -> KeyError
        ...

    def approved(self) -> tuple[ExperimentResult, ...]:
        # TODO: результаты с verdict.decision == DECISION_APPROVED в порядке записи
        ...

    def rejected(self) -> tuple[ExperimentResult, ...]:
        # TODO: результаты с verdict.decision == DECISION_REJECTED в порядке записи
        ...

    def to_records(self) -> list[dict[str, Any]]:
        # TODO: по записи на результат, только JSON-совместимые типы (dict, list, str, float, int, bool):
        #       seq, experiment_id, hypothesis, author, change (dict), baseline_version, candidate_version,
        #       decision, reasons (list[str]), overall_delta (observed.delta общего качества),
        #       slice_deltas ({срез: observed.delta}), p95_delta_s, cost_delta_rub
        ...

    def render(self) -> str:
        lines = ["seq  experiment                 decision    p95, мс   cost, ₽   worst slice"]
        for r in self.to_records():
            worst = min(r["slice_deltas"].items(), key=lambda kv: (kv[1], kv[0]), default=("-", 0.0))
            lines.append(
                f"{r['seq']:>3}  {r['experiment_id']:<25}  {r['decision']:<10}  {r['p95_delta_s'] * 1000:+8.0f}"
                f"  {r['cost_delta_rub']:+8.2f}   {worst[0]} {worst[1] * 100:+.1f} п.п."
            )
        return "\n".join(lines)
