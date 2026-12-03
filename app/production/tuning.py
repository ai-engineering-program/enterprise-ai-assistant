from __future__ import annotations

import itertools
import math
import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from app.production.testkit import (
    FLAG_RESPONSE_CACHE,
    EvalCase,
    Fault,
    SimSystem,
    SystemConfig,
    percentile,
)

__all__ = [
    "BASIS_EXPECTED",
    "BASIS_OBSERVED",
    "BASES",
    "MAXIMIZE",
    "MINIMIZE",
    "M_QUALITY",
    "M_COST",
    "M_LLM_COST",
    "M_P95",
    "M_STALENESS",
    "V_QUALITY",
    "V_P95",
    "V_QUALITY_DROP",
    "V_COST_RATIO",
    "V_BUDGET",
    "V_STALENESS",
    "DEFAULT_OBJECTIVES",
    "MAX_FACTORS",
    "MAX_OVERLAP",
    "REASON_IMPROVED",
    "REASON_BASELINE_BEST",
    "REASON_NO_FEASIBLE",
    "REASON_NO_HOLDOUT",
    "Measurement",
    "Bench",
    "Knob",
    "SearchSpace",
    "DEFAULT_SPACE",
    "Constraints",
    "Candidate",
    "Rejected",
    "SearchResult",
    "Factor",
    "Effect",
    "InteractionReport",
    "HoldoutCheck",
    "Recommendation",
    "class_metric",
    "violation_class_metric",
    "metric_direction",
    "case_key",
    "enumerate_grid",
    "sample_random",
    "violations",
    "dominates",
    "pareto_front",
    "search",
    "factorial_design",
    "factor_effects",
    "analyze_interactions",
    "holdout_check",
    "recommend",
    "render_report",
]

# --- Константы ---------------------------------------------------------------------------------------------------

BASIS_EXPECTED = "expected"   # качество = средняя p_correct стенда (без шума выборки)
BASIS_OBSERVED = "observed"   # качество = доля реально правильных ответов (с шумом выборки)
BASES = (BASIS_EXPECTED, BASIS_OBSERVED)

MAXIMIZE = "max"
MINIMIZE = "min"

M_QUALITY = "quality"
M_COST = "cost_rub"          # средняя полная стоимость ответа, включая ревью и GPU
M_LLM_COST = "llm_cost_rub"  # только компонента LLM
M_P95 = "p95_s"              # p95 задержки интерактивных запросов
M_STALENESS = "staleness_s"  # худший возраст ответа из кэша = cache_ttl_s (0, если кэш выключен)

V_QUALITY = "quality"
V_QUALITY_DROP = "quality_drop"
V_COST_RATIO = "cost_ratio"
V_P95 = "p95_s"
V_BUDGET = "monthly_budget_rub"
V_STALENESS = "staleness_s"

DEFAULT_OBJECTIVES = (
    (M_QUALITY, MAXIMIZE),
    (M_COST, MINIMIZE),
    (M_P95, MINIMIZE),
    (M_STALENESS, MINIMIZE),
)

MAX_FACTORS = 6
MAX_OVERLAP = 0.2

REASON_IMPROVED = "improved"
REASON_BASELINE_BEST = "baseline_best"
REASON_NO_FEASIBLE = "no_feasible"
REASON_NO_HOLDOUT = "no_candidate_passed_holdout"

_EPS = 1e-9


def class_metric(request_class: str) -> str:
    return f"{M_QUALITY}:{request_class}"


def violation_class_metric(request_class: str) -> str:
    return f"{V_QUALITY}:{request_class}"


def metric_direction(metric: str) -> str:
    if metric == M_QUALITY or metric.startswith(M_QUALITY + ":"):
        return MAXIMIZE
    return MINIMIZE


def case_key(case: EvalCase) -> tuple:
    """Содержательный ключ кейса: case_id у наборов с разным seed совпадают, поэтому сравниваем содержимое."""
    r = case.request
    return (r.tenant, r.user_id, r.request_class, r.topic, r.prompt_tokens)


# --- Измерение конфигурации на стенде -----------------------------------------------------------------------------

@dataclass(frozen=True)
class Measurement:
    config_version: str
    n: int
    quality: float            # на basis бенча
    quality_expected: float
    quality_observed: float
    cost_rub: float
    llm_cost_rub: float
    p95_s: float
    staleness_s: float
    class_quality: Mapping[str, float] = field(default_factory=dict)

    def value(self, metric: str) -> float:
        if metric == M_QUALITY:
            return self.quality
        if metric == M_COST:
            return self.cost_rub
        if metric == M_LLM_COST:
            return self.llm_cost_rub
        if metric == M_P95:
            return self.p95_s
        if metric == M_STALENESS:
            return self.staleness_s
        if metric.startswith(M_QUALITY + ":"):
            cls = metric.split(":", 1)[1]
            if cls in self.class_quality:
                return self.class_quality[cls]
        raise ValueError(f"unknown metric: {metric!r}")


class Bench:
    """Прогоняет конфигурации на одном eval-наборе с одним seed; результаты кэшируются по config.version.

    Упрощённый аналог Evaluator урока 5.1: нам нужны не колонки для парных тестов, а агрегаты.
    """

    def __init__(
        self,
        cases: Sequence[EvalCase],
        *,
        seed: int = 0,
        basis: str = BASIS_EXPECTED,
        faults: Iterable[Fault] = (),
        load_factor: float = 1.0,
        name: str = "",
    ) -> None:
        self.cases = tuple(cases)
        if not self.cases:
            raise ValueError("eval set must not be empty")
        if basis not in BASES:
            raise ValueError(f"unknown basis: {basis!r}")
        self.seed = seed
        self.basis = basis
        self.name = name
        self._faults = tuple(faults)
        self._load_factor = load_factor
        self._cache: dict[str, Measurement] = {}

    @property
    def runs_done(self) -> int:
        return len(self._cache)

    @property
    def case_keys(self) -> frozenset:
        return frozenset(case_key(c) for c in self.cases)

    def measure(self, config: SystemConfig) -> Measurement:
        cached = self._cache.get(config.version)
        if cached is not None:
            return cached
        system = SimSystem(config, faults=self._faults, seed=self.seed, record_traces=False,
                           load_factor=self._load_factor)
        outcomes = [system.handle(c.request) for c in self.cases]
        n = len(outcomes)
        exp = sum(o.p_correct for o in outcomes) / n
        obs = sum(1 for o in outcomes if o.correct) / n
        by_cls_sum: dict[str, float] = {}
        by_cls_n: dict[str, int] = {}
        for o in outcomes:
            v = o.p_correct if self.basis == BASIS_EXPECTED else (1.0 if o.correct else 0.0)
            by_cls_sum[o.request_class] = by_cls_sum.get(o.request_class, 0.0) + v
            by_cls_n[o.request_class] = by_cls_n.get(o.request_class, 0) + 1
        latencies = [o.latency_s for o in outcomes if o.interactive]
        cache_on = FLAG_RESPONSE_CACHE in config.feature_flags and config.cache_ttl_s > 0
        m = Measurement(
            config_version=config.version,
            n=n,
            quality=exp if self.basis == BASIS_EXPECTED else obs,
            quality_expected=exp,
            quality_observed=obs,
            cost_rub=sum(o.cost_rub for o in outcomes) / n,
            llm_cost_rub=sum(o.cost.get("llm", 0.0) for o in outcomes) / n,
            p95_s=percentile(latencies, 95),
            staleness_s=float(config.cache_ttl_s) if cache_on else 0.0,
            class_quality={c: by_cls_sum[c] / by_cls_n[c] for c in by_cls_sum},
        )
        self._cache[config.version] = m
        return m


# --- Пространство поиска ------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Knob:
    name: str
    values: tuple

    def __post_init__(self) -> None:
        object.__setattr__(self, "values", tuple(self.values))
        if not self.name:
            raise ValueError("knob name must not be empty")
        if not self.values:
            raise ValueError(f"knob {self.name!r} has no values")
        if len(set(self.values)) != len(self.values):
            raise ValueError(f"knob {self.name!r} has duplicate values")


@dataclass(frozen=True)
class SearchSpace:
    knobs: tuple[Knob, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "knobs", tuple(self.knobs))
        if not self.knobs:
            raise ValueError("search space must have at least one knob")
        names = [k.name for k in self.knobs]
        if len(set(names)) != len(names):
            raise ValueError("duplicate knob names")
        probe = SystemConfig()
        for name in names:
            if not hasattr(probe, name):
                raise ValueError(f"unknown SystemConfig field: {name!r}")

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(k.name for k in self.knobs)

    @property
    def size(self) -> int:
        return math.prod(len(k.values) for k in self.knobs)


DEFAULT_SPACE = SearchSpace((
    Knob("routing_threshold", (0.45, 0.55, 0.62)),
    Knob("compression", (0.2, 0.3, 0.45)),
    Knob("cache_ttl_s", (1800.0, 7200.0, 14400.0)),
    Knob("context_budget_tokens", (4000, 6000)),
    Knob("reranker", ("full", "lite")),
))


def _make(base: SystemConfig, space: SearchSpace, point: Sequence[Any]) -> SystemConfig | None:
    try:
        return base.with_(**dict(zip(space.names, point)))
    except ValueError:
        return None


def enumerate_grid(space: SearchSpace, base: SystemConfig, *, limit: int | None = None) -> list[SystemConfig]:
    # TODO: limit задан и space.size > limit -> ValueError (подсказка в тексте: «use sample_random»)
    # TODO: перебрать полный декартов продукт значений ручек в порядке space.knobs (первая ручка меняется медленнее всех):
    #       конфигурация = base.with_(**{имя ручки: значение}); SystemConfig.with_ может бросить ValueError
    #       (недопустимое значение) — такую точку пропустить
    # TODO: конфигурации с одинаковым version оставить один раз (первую); вернуть list[SystemConfig]
    ...


def sample_random(space: SearchSpace, base: SystemConfig, n: int, *, rng: random.Random) -> list[SystemConfig]:
    # TODO: n < 1 -> ValueError; n >= space.size -> вернуть enumerate_grid(space, base)
    # TODO: выбрать n РАЗНЫХ точек пространства без повторов, источник случайности — только rng
    #       (подсказка: rng.sample(range(space.size), n) и разложение индекса в «смешанной системе счисления»
    #       по числу значений каждой ручки)
    # TODO: каждая точка -> base.with_(...); недопустимые (ValueError) и дубликаты по version пропустить;
    #       результат детерминирован при одинаковом seed у rng
    ...


# --- Ограничения и Парето-фронт -----------------------------------------------------------------------------------

@dataclass(frozen=True)
class Constraints:
    min_quality: float | None = None
    max_quality_drop: float | None = None    # относительно reference (baseline на том же наборе)
    max_p95_s: float | None = None
    max_cost_ratio: float | None = None      # cost_rub / cost_rub(reference)
    max_staleness_s: float | None = None
    min_class_quality: Mapping[str, float] = field(default_factory=dict)
    monthly_requests: int = 0
    max_monthly_budget_rub: float | None = None

    def __post_init__(self) -> None:
        if self.max_monthly_budget_rub is not None and self.monthly_requests <= 0:
            raise ValueError("monthly_requests must be > 0 when max_monthly_budget_rub is set")
        for name in ("min_quality", "max_quality_drop", "max_p95_s", "max_cost_ratio", "max_staleness_s",
                     "max_monthly_budget_rub"):
            v = getattr(self, name)
            if v is not None and (not math.isfinite(v) or v < 0):
                raise ValueError(f"{name} must be a finite number >= 0")
        for cls, v in self.min_class_quality.items():
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"min_class_quality[{cls!r}] must be in [0, 1]")


def violations(m: Measurement, constraints: Constraints, reference: Measurement | None = None,
               *, check_budget: bool = True) -> list[str]:
    # TODO: относительные ограничения (max_quality_drop, max_cost_ratio) без reference -> ValueError
    # TODO: вернуть список нарушенных ограничений в порядке: V_QUALITY, V_QUALITY_DROP, затем
    #       violation_class_metric(класс) для классов из min_class_quality по возрастанию имени,
    #       V_P95, V_COST_RATIO, V_BUDGET, V_STALENESS; ограничение None не проверяется
    # TODO: min_* нарушено, если значение < порога - _EPS; max_* — если значение > порога + _EPS
    #       quality_drop: reference.quality - m.quality > max_quality_drop; cost_ratio: m.cost_rub > reference.cost_rub * max
    #       budget: m.cost_rub * monthly_requests > max_monthly_budget_rub, проверяется только при check_budget=True
    # TODO: класс из min_class_quality, которого нет в m.class_quality, считается нарушением
    ...


def _check_objectives(objectives: Sequence[tuple[str, str]]) -> None:
    if not objectives:
        raise ValueError("objectives must not be empty")
    for _, direction in objectives:
        if direction not in (MAXIMIZE, MINIMIZE):
            raise ValueError(f"unknown direction: {direction!r}")


def dominates(a: Measurement, b: Measurement, objectives: Sequence[tuple[str, str]] = DEFAULT_OBJECTIVES,
              *, eps: float = _EPS) -> bool:
    # TODO: _check_objectives(objectives)
    # TODO: a доминирует b, если a не хуже b ни по одной цели (хуже — на величину больше eps) и строго лучше
    #       хотя бы по одной (лучше — на величину больше eps); направление берётся из пары (metric, direction),
    #       значения — Measurement.value(metric)
    ...


@dataclass(frozen=True)
class Candidate:
    config: SystemConfig
    measurement: Measurement

    @property
    def version(self) -> str:
        return self.config.version


@dataclass(frozen=True)
class Rejected:
    candidate: Candidate
    reasons: tuple[str, ...]


def pareto_front(candidates: Sequence[Candidate],
                 objectives: Sequence[tuple[str, str]] = DEFAULT_OBJECTIVES) -> list[Candidate]:
    # TODO: _check_objectives(objectives)
    # TODO: вернуть кандидатов, которых не доминирует ни один другой, в исходном порядке
    #       (одинаковые по целям кандидаты друг друга не доминируют — остаются оба)
    ...


@dataclass(frozen=True)
class SearchResult:
    candidates: tuple[Candidate, ...]
    feasible: tuple[Candidate, ...]
    rejected: tuple[Rejected, ...]
    front: tuple[Candidate, ...]

    def rejection_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for r in self.rejected:
            for reason in r.reasons:
                counts[reason] = counts.get(reason, 0) + 1
        return dict(sorted(counts.items()))


def search(bench: Bench, base: SystemConfig, configs: Iterable[SystemConfig], constraints: Constraints,
           objectives: Sequence[tuple[str, str]] = DEFAULT_OBJECTIVES) -> SearchResult:
    reference = bench.measure(base)
    seen: set[str] = set()
    candidates: list[Candidate] = []
    for cfg in configs:
        if cfg.version in seen:
            continue
        seen.add(cfg.version)
        candidates.append(Candidate(cfg, bench.measure(cfg)))
    feasible: list[Candidate] = []
    rejected: list[Rejected] = []
    for cand in candidates:
        bad = violations(cand.measurement, constraints, reference)
        if bad:
            rejected.append(Rejected(cand, tuple(bad)))
        else:
            feasible.append(cand)
    return SearchResult(tuple(candidates), tuple(feasible), tuple(rejected),
                        tuple(pareto_front(feasible, objectives)))


# --- Факторный эксперимент: взаимодействия ------------------------------------------------------------------------

@dataclass(frozen=True)
class Factor:
    name: str
    low: Any    # значение в baseline
    high: Any   # значение «после оптимизации»

    def __post_init__(self) -> None:
        if self.low == self.high:
            raise ValueError(f"factor {self.name!r}: low == high")


def factorial_design(factors: Sequence[Factor]) -> list[frozenset[str]]:
    # TODO: факторов 0 или больше MAX_FACTORS -> ValueError; повторяющиеся имена -> ValueError
    # TODO: вернуть все 2^k подмножеств имён «поднятых» факторов (frozenset) в порядке:
    #       по возрастанию размера, внутри размера — в порядке факторов (itertools.combinations)
    #       первым идёт frozenset() — baseline
    ...


def factor_effects(responses: Mapping[frozenset[str], float]) -> dict[frozenset[str], float]:
    # TODO: responses должен содержать все 2^k подмножеств k факторов (k = число различных имён во всех ключах),
    #       включая frozenset(); иначе ValueError
    # TODO: для каждого непустого подмножества S вычислить эффект (обращение Мёбиуса):
    #       effect(S) = сумма по T ⊆ S от (-1)^(|S| - |T|) * responses[T]
    #       Для одного фактора это y({a}) - y(∅), для пары — y({a,b}) - y({a}) - y({b}) + y(∅)
    # TODO: вернуть dict {S: effect(S)}
    ...


@dataclass(frozen=True)
class Effect:
    names: tuple[str, ...]
    value: float

    @property
    def order(self) -> int:
        return len(self.names)


@dataclass(frozen=True)
class InteractionReport:
    metric: str
    factors: tuple[str, ...]
    base_value: float
    responses: Mapping[frozenset[str], float]
    effects: Mapping[frozenset[str], float]

    def main(self, name: str) -> float:
        return self.effects[frozenset([name])]

    def pair(self, a: str, b: str) -> float:
        key = frozenset([a, b])
        if key not in self.effects:
            raise ValueError(f"no pair effect for {a!r}, {b!r}")
        return self.effects[key]

    @property
    def joint(self) -> float:
        """Изменение метрики, когда подняты все факторы разом."""
        return self.responses[frozenset(self.factors)] - self.base_value

    @property
    def additive(self) -> float:
        """Что предсказывает сложение отдельных эффектов."""
        return sum(self.main(n) for n in self.factors)

    @property
    def gap(self) -> float:
        """Вклад взаимодействий: совместный эффект минус сумма эффектов по отдельности."""
        return self.joint - self.additive

    def interactions(self, min_abs: float = 0.0) -> list[Effect]:
        out = []
        for s, v in self.effects.items():
            if len(s) >= 2 and abs(v) >= min_abs:
                out.append(Effect(tuple(n for n in self.factors if n in s), v))
        out.sort(key=lambda e: (-abs(e.value), e.names))
        return out


def analyze_interactions(bench: Bench, base: SystemConfig, factors: Sequence[Factor],
                         metric: str = M_QUALITY) -> InteractionReport:
    design = factorial_design(factors)
    responses: dict[frozenset[str], float] = {}
    for raised in design:
        change = {f.name: (f.high if f.name in raised else f.low) for f in factors}
        responses[raised] = bench.measure(base.with_(**change)).value(metric)
    effects = factor_effects(responses)
    return InteractionReport(metric, tuple(f.name for f in factors), responses[frozenset()], responses, effects)


# --- Защита от переобучения на eval-наборе ------------------------------------------------------------------------

@dataclass(frozen=True)
class HoldoutCheck:
    version: str
    tuned: Measurement
    holdout: Measurement
    gap: float                   # заявленный на tune-наборе сдвиг качества минус подтверждённый на holdout
    violations: tuple[str, ...]  # нарушения ограничений на holdout
    overfit: bool
    passed: bool


def holdout_check(config: SystemConfig, base: SystemConfig, tune_bench: Bench, holdout_bench: Bench,
                  constraints: Constraints, *, max_gap: float = 0.02,
                  max_overlap: float = MAX_OVERLAP) -> HoldoutCheck:
    # TODO: max_gap < 0 -> ValueError
    # TODO: доля ключей holdout_bench.case_keys, которые есть и в tune_bench.case_keys, больше max_overlap
    #       -> ValueError("holdout overlaps the tuning set: ...")
    # TODO: измерить config и base на обоих наборах; claimed = сдвиг качества config относительно base на tune-наборе,
    #       confirmed = то же на holdout; gap = claimed - confirmed
    # TODO: violations на holdout считать относительно base на holdout и с check_budget=False
    #       (абсолютные рубли на малом наборе шумят на ±1 ₽, бюджет проверяется на tune-наборе)
    # TODO: overfit = gap > max_gap + _EPS; passed = не overfit и нет нарушений
    # TODO: вернуть HoldoutCheck(config.version, tuned, held, gap, tuple(нарушений), overfit, passed)
    ...


@dataclass(frozen=True)
class Recommendation:
    baseline: SystemConfig
    config: SystemConfig
    reason: str
    base_tuned: Measurement
    base_holdout: Measurement
    tuned: Measurement
    holdout: Measurement
    result: SearchResult
    checks: tuple[HoldoutCheck, ...]     # проверенные на holdout кандидаты в порядке проверки

    @property
    def changed(self) -> bool:
        return self.config.version != self.baseline.version

    def diff(self) -> dict[str, tuple[Any, Any]]:
        return self.baseline.diff(self.config)


def recommend(
    tune_bench: Bench,
    holdout_bench: Bench,
    base: SystemConfig,
    configs: Iterable[SystemConfig],
    constraints: Constraints,
    *,
    objectives: Sequence[tuple[str, str]] = DEFAULT_OBJECTIVES,
    rank_by: str = M_COST,
    max_gap: float = 0.02,
) -> Recommendation:
    # TODO: result = search(tune_bench, base, [base, *configs], constraints, objectives)
    # TODO: упорядочить result.front по rank_by (направление — metric_direction; ничья — по version)
    # TODO: идти по порядку, для каждого кандидата holdout_check(...); первый с passed=True выбирается, остальные
    #       проверки сохраняются в checks (в порядке проверки, включая выбранную)
    # TODO: причина: front пуст -> REASON_NO_FEASIBLE, front есть, но на holdout никто не прошёл -> REASON_NO_HOLDOUT
    #       (в обоих случаях config = base); выбран сам base -> REASON_BASELINE_BEST; иначе REASON_IMPROVED
    # TODO: собрать Recommendation (измерения base и выбранной конфигурации — на tune- и holdout-наборах)
    ...


def render_report(rec: Recommendation) -> str:
    # TODO: вернуть многострочный текст (строки через "\n") в формате из задания:
    #       "Recommended: <version> (changed|unchanged) - <reason>"
    #       "Changes vs baseline:" и по строке "  <ручка>: <было> -> <стало>" (по имени), либо "  (none)"
    #       "Metrics (baseline | recommended on tuning set | recommended on holdout):" и строки
    #       "  <метрика>: <b> | <t> | <h>" для quality, cost_rub, p95_s, staleness_s (значения f"{x:.4f}")
    #       "Rejected by constraints: <сколько> of <сколько всего кандидатов>" и "  <нарушение>: <число>"
    #       "Pareto front: <размер фронта> of <допустимых> feasible"
    #       "Holdout checks:" и по строке "  <version>: passed|rejected gap=<±0.0000>" (+ " (причины)"), либо "  (none)"
    ...

