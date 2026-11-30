from __future__ import annotations

import dataclasses
import logging
import math
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Callable, Iterable, Mapping, Protocol, Sequence

from app.evaluation.cases import EvalCase, EvalRun

__all__ = [
    "INTENT",
    "RISK",
    "COMPLEXITY",
    "UNKNOWN_SLICE",
    "DEFAULT_RISK",
    "DEFAULT_MIN_CASES",
    "DEFAULT_MIN_CASES_BY_RISK",
    "DEFAULT_RISK_BY_INTENT",
    "IntentPredictor",
    "wilson_interval",
    "min_cases_for_halfwidth",
    "label_cases",
    "traffic_from_texts",
    "CoverageCell",
    "CoverageMatrix",
    "build_coverage_matrix",
    "SliceStats",
    "SliceReport",
    "slice_report",
    "ReweightedScore",
    "reweighted_score",
]

logger = logging.getLogger(__name__)

# Имена измерений среза (ключи EvalCase.slices) и значение «не удалось определить».
INTENT = "intent"
RISK = "risk"
COMPLEXITY = "complexity"
UNKNOWN_SLICE = "unknown"
DEFAULT_RISK = "medium"

# Минимум кейсов в срезе, чтобы доверять его pass rate; и в ячейке «intent x риск» по уровню риска.
DEFAULT_MIN_CASES = 30
DEFAULT_MIN_CASES_BY_RISK: Mapping[str, int] = MappingProxyType({"high": 60, "medium": 30, "low": 15})

# Пример разметки риска по намерению: ошибка в возврате или договоре дороже, чем в справке.
DEFAULT_RISK_BY_INTENT: Mapping[str, str] = MappingProxyType(
    {"refund": "high", "contract": "high", "tariff": "medium", "order_status": "low", "faq": "low"}
)

# Ячейка матрицы покрытия: (intent, risk).
Cell = tuple[str, str]


class IntentPredictor(Protocol):
    """Всё, что нужно от классификатора: predict(text) -> объект с полем .intent (str | None).

    EmbeddingClassifier из app/routing/classifier.py (курс 5) подходит структурно: его Prediction
    содержит intent и complexity. Если у объекта есть непустое строковое .complexity — оно станет срезом.
    """

    def predict(self, text: str) -> Any: ...


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    # TODO: n < 0, successes < 0 или successes > n -> ValueError; z <= 0 -> ValueError
    # TODO: n == 0 -> (0.0, 1.0): про пустой срез ничего не известно
    # TODO: p = successes / n; denom = 1 + z^2 / n; center = (p + z^2 / (2n)) / denom;
    #       half = z * sqrt(p(1-p)/n + z^2 / (4 n^2)) / denom; вернуть (center - half, center + half),
    #       обрезав границы до [0, 1]
    ...


def min_cases_for_halfwidth(half_width: float, *, p: float = 0.8, z: float = 1.96) -> int:
    # TODO: half_width вне (0, 1), p вне (0, 1), z <= 0 -> ValueError
    # TODO: n = ceil(z^2 * p * (1 - p) / half_width^2), не меньше 1. Это размер выборки, при котором
    #       доверительный интервал доли p имеет полуширину half_width (нормальное приближение).
    #       Осторожно с плавающей точкой: перед ceil округлите результат до 9 знаков (round(x, 9)),
    #       иначе 61.0000000001 даст 62 там, где нужно 61
    ...


def label_cases(
    cases: Iterable[EvalCase],
    classifier: IntentPredictor,
    *,
    risk_by_intent: Mapping[str, str] | None = None,
    default_risk: str = DEFAULT_RISK,
    overwrite: bool = False,
    extra: Callable[[EvalCase], Mapping[str, str]] | None = None,
) -> list[EvalCase]:
    # TODO: default_risk и все ключи/значения risk_by_intent — непустые строки, иначе ValueError (проверить до обработки)
    # TODO: классификатор вызывать (classifier.predict(case.input)) только если overwrite=True или в case.slices
    #       нет "intent"; иначе ручная разметка остаётся и классификатор не дёргается
    # TODO: intent = prediction.intent (getattr); не непустая строка (None, "") -> UNKNOWN_SLICE;
    #       исключение классификатора -> logger.warning(..., exc_info=True) и UNKNOWN_SLICE, кейс не теряется
    # TODO: complexity = prediction.complexity, если это непустая строка -> срез "complexity"
    # TODO: risk = risk_by_intent.get(итоговый intent кейса, default_risk) -> срез "risk"
    # TODO: extra(case) — словарь дополнительных срезов (язык, тенант); применять по тому же правилу
    # TODO: правило записи для каждого ключа: ключ, уже стоящий в срезах кейса (в том числе только что записанный
    #       классификатором, поэтому extra не затирает intent), НЕ перезаписывать, если overwrite=False;
    #       при overwrite=True новые значения заменяют старые; прочие срезы кейса сохраняются
    # TODO: вернуть НОВЫЕ кейсы в исходном порядке (dataclasses.replace(case, slices=...)); исходные не менять
    ...


def traffic_from_texts(
    texts: Iterable[str],
    classifier: IntentPredictor,
    *,
    risk_by_intent: Mapping[str, str] | None = None,
    default_risk: str = DEFAULT_RISK,
) -> dict[Cell, float]:
    # TODO: те же проверки risk_by_intent/default_risk, что в label_cases
    # TODO: для каждого текста определить (intent, risk) тем же способом, что в label_cases
    #       (сбой классификатора -> intent "unknown"); посчитать долю текстов в каждой ячейке
    # TODO: вернуть {(intent, risk): доля}, ключи по возрастанию, доли в сумме 1.0; пустой набор текстов -> {}
    ...


@dataclass(frozen=True)
class CoverageCell:
    intent: str
    risk: str
    cases: int            # сколько кейсов набора попало в ячейку
    traffic_share: float  # доля production-трафика в ячейке (нормированная, сумма по матрице = 1)
    case_share: float     # доля набора в ячейке
    required: int         # минимум кейсов, который требует политика (0 — ячейка не важна)

    @property
    def deficit(self) -> int:
        # TODO: сколько кейсов не хватает до required; не меньше 0
        ...

    @property
    def undercovered(self) -> bool:
        # TODO: True, если deficit > 0
        ...


@dataclass(frozen=True)
class CoverageMatrix:
    cells: tuple[CoverageCell, ...]
    total_cases: int

    def get(self, intent: str, risk: str) -> CoverageCell | None:
        # TODO: ячейка по паре (intent, risk) или None
        ...

    def undercovered(self) -> list[CoverageCell]:
        # TODO: недопокрытые ячейки; порядок: сначала самые «трафиковые» (traffic_share по убыванию),
        #       при равенстве — по intent, затем по risk
        ...

    @property
    def uncovered_traffic_share(self) -> float:
        # TODO: суммарная доля трафика в недопокрытых ячейках
        ...

    @property
    def empty_traffic_share(self) -> float:
        # TODO: суммарная доля трафика в ячейках, где в наборе вообще нет кейсов (cases == 0)
        ...


def build_coverage_matrix(
    cases: Iterable[EvalCase],
    traffic: Mapping[Cell, float],
    *,
    min_cases_by_risk: Mapping[str, int] | None = None,
    min_traffic_share: float = 0.0,
) -> CoverageMatrix:
    # TODO: min_cases_by_risk=None -> DEFAULT_MIN_CASES_BY_RISK; пустой словарь или значение не int / < 1 -> ValueError
    # TODO: min_traffic_share вне [0, 1) -> ValueError
    # TODO: traffic: ключи — кортежи (intent, risk) из двух непустых строк, веса — конечные числа >= 0
    #       (нарушение -> ValueError); непустой traffic с нулевой суммой -> ValueError;
    #       веса нормировать на сумму (на вход можно подавать и доли, и счётчики); пустой traffic допустим
    # TODO: ячейка кейса — (slices.get("intent", "unknown"), slices.get("risk", "unknown"))
    # TODO: ячейки матрицы — объединение ячеек трафика и ячеек кейсов, по возрастанию (intent, risk)
    # TODO: required = min_cases_by_risk[risk] (риска нет в словаре -> максимум по словарю: неизвестное считаем
    #       строго), НО 0, если traffic_share == 0 или traffic_share < min_traffic_share
    # TODO: case_share = cases / total_cases (набор пуст -> 0.0)
    ...


@dataclass(frozen=True)
class SliceStats:
    dimension: str
    value: str
    n: int                 # результатов прогона в срезе
    n_errors: int
    n_passed: int
    pass_rate: float       # n_passed / n, для пустого среза 0.0; ошибочный кейс — непройденный
    ci_low: float          # 95% интервал Уилсона для pass rate
    ci_high: float
    metric_means: Mapping[str, float] = field(default_factory=dict)
    min_cases: int = DEFAULT_MIN_CASES

    def __post_init__(self) -> None:
        # TODO: metric_means -> MappingProxyType(копия словаря) через object.__setattr__
        ...

    @property
    def reliable(self) -> bool:
        # TODO: n >= min_cases
        ...


@dataclass(frozen=True)
class SliceReport:
    overall: SliceStats
    slices: Mapping[str, tuple[SliceStats, ...]]
    min_cases: int = DEFAULT_MIN_CASES
    missing_case_ids: tuple[str, ...] = ()

    def get(self, dimension: str, value: str) -> SliceStats | None:
        # TODO: статистика среза (dimension, value) или None
        ...

    def undercovered(self) -> list[SliceStats]:
        # TODO: срезы всех измерений, где reliable == False (в том числе с n == 0);
        #       порядок: по возрастанию n, затем dimension, затем value
        ...


def slice_report(
    run: EvalRun,
    cases: Iterable[EvalCase],
    dimensions: Sequence[str] = (INTENT, RISK),
    *,
    min_cases: int = DEFAULT_MIN_CASES,
) -> SliceReport:
    # TODO: min_cases < 1 -> ValueError; dimensions пустой или с пустым именем -> ValueError
    # TODO: повторяющийся case_id в cases -> ValueError; результат прогона с case_id, которого нет в cases -> ValueError
    # TODO: кейсы без результата в прогоне не считаются в n, но их case_id идут в missing_case_ids
    #       (в порядке cases); срез, в котором есть только такие кейсы, всё равно попадает в отчёт с n == 0
    # TODO: значение среза кейса — case.slices.get(dimension, "unknown"); срезы измерения — по возрастанию value
    # TODO: SliceStats на срез: n; n_errors (результаты с error); n_passed (result.passed);
    #       pass_rate; ci_low/ci_high = wilson_interval(n_passed, n);
    #       metric_means — среднее каждой метрики по результатам БЕЗ ошибки, где метрика есть
    #       (ключи по возрастанию); min_cases
    # TODO: overall — те же расчёты по всем результатам прогона, dimension="all", value="*"
    # TODO: slices хранить как MappingProxyType
    ...


@dataclass(frozen=True)
class ReweightedScore:
    value: float                    # метрика, пересчитанная на распределение трафика
    covered_share: float            # какая доля трафика попала в срезы, где метрика известна
    used_slices: tuple[str, ...]    # значения срезов, вошедшие в расчёт (по возрастанию)


def reweighted_score(
    report: SliceReport,
    dimension: str,
    traffic: Mapping[str, float],
    *,
    metric: str | None = None,
) -> ReweightedScore:
    # TODO: dimension нет в report.slices -> ValueError; веса не конечные или < 0 -> ValueError;
    #       сумма весов 0 (в том числе пустой traffic) -> ValueError
    # TODO: веса нормировать на сумму; метрика среза: metric=None -> pass_rate, иначе metric_means[metric]
    # TODO: срез пропускается (не входит в used_slices и covered_share), если его нет в отчёте,
    #       в нём n == 0 или в нём нет значения этой метрики
    # TODO: value = sum(доля * метрика) / covered_share по учтённым срезам; covered_share == 0 -> value 0.0
    # TODO: это пост-стратификация: оценка «как если бы набор повторял трафик»; веса берём из трафика,
    #       а не из состава набора
    ...
