from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Callable, Mapping, Sequence

import numpy as np

from app.hitl.uncertainty import SIGNAL_NAMES, UncertaintyProfile
from app.routing.shadow import wilson_lower_bound


__all__ = [
    "DEFAULT_BINS",
    "DEFAULT_WEIGHTS",
    "LEVEL_HIGH",
    "LEVEL_MEDIUM",
    "LEVEL_LOW",
    "STATUS_OK",
    "STATUS_RECALIBRATE",
    "STATUS_INSUFFICIENT",
    "REASON_OK",
    "REASON_UNREACHABLE",
    "REASON_TOO_FEW",
    "LowerBound",
    "sigmoid",
    "ConfidenceModel",
    "DEFAULT_MODEL",
    "missing_signals",
    "fit_logistic",
    "brier_score",
    "ReliabilityBin",
    "reliability_bins",
    "expected_calibration_error",
    "CalibrationReport",
    "calibration_report",
    "pav",
    "IsotonicCalibrator",
    "CurvePoint",
    "automation_curve",
    "ThresholdChoice",
    "choose_threshold",
    "ConfidenceLevels",
    "DEFAULT_LEVELS",
    "ConfidenceResult",
    "ConfidenceScorer",
    "calibration_status",
]

DEFAULT_BINS = 10

# Дискретные уровни уверенности для конверта ответа (урок 7.3) и правил эскалации (урок 6.3).
LEVEL_HIGH = "high"
LEVEL_MEDIUM = "medium"
LEVEL_LOW = "low"

# Вердикты calibration_status.
STATUS_OK = "ok"
STATUS_RECALIBRATE = "recalibrate"
STATUS_INSUFFICIENT = "insufficient_data"

# Причины результата choose_threshold.
REASON_OK = "ok"
REASON_UNREACHABLE = "target_unreachable"
REASON_TOO_FEW = "too_few_samples"

# Стартовые веса штрафов за неопределённость (эвристика до появления размеченных исходов).
DEFAULT_WEIGHTS: Mapping[str, float] = MappingProxyType(
    {
        "retrieval_quality": 2.0,
        "retrieval_gap": 0.5,
        "source_conflict": 1.5,
        "self_consistency": 2.0,
        "out_of_domain": 1.5,
        "ambiguity": 1.0,
    }
)

# Нижняя граница доли успехов: (успехов, всего) -> число. По умолчанию — Уилсон из курса 5 (app/routing/shadow.py).
LowerBound = Callable[[int, int], float]


def sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _prepare(scores: Sequence[float], correct: Sequence[bool]) -> tuple[np.ndarray, np.ndarray]:
    """Общая проверка входа метрик: одинаковая длина, не пусто, оценки конечны и лежат в [0, 1]."""
    if len(scores) != len(correct):
        raise ValueError("scores и correct должны быть одной длины")
    if len(scores) == 0:
        raise ValueError("нужна хотя бы одна запись")
    p = np.asarray(scores, dtype=float)
    if not np.all(np.isfinite(p)) or p.min() < 0.0 or p.max() > 1.0:
        raise ValueError("оценки уверенности должны быть конечными числами в [0, 1]")
    y = np.asarray([1.0 if c else 0.0 for c in correct], dtype=float)
    return p, y


# ---------------------------------------------------------------------------
# Задание 1: confidence scorer и метрики калибровки
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConfidenceModel:
    """Логистическая модель: raw = sigmoid(bias - sum(weights[имя] * неопределённость[имя]))."""

    weights: Mapping[str, float]
    bias: float = 0.0
    missing_value: float = 0.5   # чем заменить недоступный или отсутствующий сигнал

    def __post_init__(self) -> None:
        # TODO: имена в weights не из SIGNAL_NAMES -> ValueError
        # TODO: вес, bias не конечные числа (NaN, inf) -> ValueError; missing_value вне [0, 1] -> ValueError
        # TODO: сохранить КОПИЮ весов как MappingProxyType (object.__setattr__: датакласс замороженный)
        ...

    def features(self, profile: UncertaintyProfile) -> tuple[float, ...]:
        # TODO: по одному числу на имя из SIGNAL_NAMES (в этом порядке):
        #       value сигнала, если он есть в профиле и available; иначе self.missing_value
        #       (профиль без сигнала вообще — KeyError из profile.signal — тоже считается отсутствием)
        ...

    def raw_score(self, profile: UncertaintyProfile) -> float:
        # TODO: sigmoid(bias - sum(weights.get(имя, 0.0) * x)) по признакам из features()
        ...


# Эвристический старт: веса подобраны «на глаз», уверенность завышена — именно её и нужно калибровать.
DEFAULT_MODEL = ConfidenceModel(DEFAULT_WEIGHTS, bias=4.0)


def missing_signals(profile: UncertaintyProfile) -> tuple[str, ...]:
    # TODO: имена из SIGNAL_NAMES (в их порядке), которых нет в профиле или которые available=False
    ...


def fit_logistic(
    profiles: Sequence[UncertaintyProfile],
    correct: Sequence[bool],
    *,
    missing_value: float = 0.5,
    l2: float = 0.01,
    lr: float = 0.5,
    epochs: int = 500,
) -> ConfidenceModel:
    # TODO: разная длина, пустой вход или все исходы одинаковы (нужны и верные, и неверные) -> ValueError
    # TODO: X — матрица признаков (ConfidenceModel({}, missing_value=...).features для каждого профиля), y — 0/1
    # TODO: вероятность верного ответа p = sigmoid(X @ theta + b); начать с theta = 0, b = 0
    # TODO: ровно `epochs` шагов полного градиентного спуска по средней log-loss с L2 только на theta:
    #       theta -= lr * (X.T @ (p - y) / n + l2 * theta);  b -= lr * mean(p - y)
    #       (аргумент экспоненты в p ограничьте [-30, 30], чтобы не было переполнения)
    # TODO: вернуть ConfidenceModel с weights[имя] = -theta[i] (штраф за неопределённость), bias = b
    ...


def brier_score(scores: Sequence[float], correct: Sequence[bool]) -> float:
    # TODO: проверить вход через _prepare; вернуть средний квадрат разности (p - y)^2
    ...


@dataclass(frozen=True)
class ReliabilityBin:
    lower: float
    upper: float
    count: int
    mean_confidence: float   # средняя оценка уверенности в корзине
    accuracy: float          # доля верных ответов в корзине


def reliability_bins(
    scores: Sequence[float], correct: Sequence[bool], n_bins: int = DEFAULT_BINS
) -> list[ReliabilityBin]:
    # TODO: n_bins < 1 -> ValueError; вход проверить через _prepare
    # TODO: ровно n_bins корзин равной ширины; корзина оценки p = min(int(p * n_bins), n_bins - 1)
    #       (так 1.0 попадает в последнюю корзину, 0.0 — в первую)
    # TODO: lower = i / n_bins, upper = (i + 1) / n_bins; пустая корзина: count 0, mean_confidence 0.0, accuracy 0.0
    ...


def expected_calibration_error(
    scores: Sequence[float], correct: Sequence[bool], n_bins: int = DEFAULT_BINS
) -> float:
    # TODO: сумма по корзинам: (count / n) * |accuracy - mean_confidence|
    ...


@dataclass(frozen=True)
class CalibrationReport:
    n: int
    accuracy: float
    mean_confidence: float
    ece: float
    brier: float
    bins: tuple[ReliabilityBin, ...]


def calibration_report(
    scores: Sequence[float], correct: Sequence[bool], n_bins: int = DEFAULT_BINS
) -> CalibrationReport:
    # TODO: собрать отчёт из уже реализованных функций; accuracy — доля верных, mean_confidence — среднее оценок
    ...


# ---------------------------------------------------------------------------
# Задание 2: калибровка, порог автоматизации, уровни, обслуживание калибровки
# ---------------------------------------------------------------------------


def pav(values: Sequence[float], weights: Sequence[float] | None = None) -> list[float]:
    """Pool Adjacent Violators: неубывающая аппроксимация values в смысле взвешенных наименьших квадратов."""
    # TODO: weights=None -> все веса 1.0; разная длина или вес <= 0 -> ValueError
    # TODO: идти слева направо, кладя значение в стек блоков (сумма w*v, сумма w, число элементов);
    #       пока среднее предпоследнего блока СТРОГО больше среднего последнего — слить два блока
    # TODO: развернуть блоки обратно: каждый элемент блока получает среднее блока; пустой вход -> []
    ...


class IsotonicCalibrator:
    """Монотонное отображение сырой оценки в вероятность верного ответа."""

    def __init__(self, min_samples: int = 1) -> None:
        # TODO: min_samples < 1 -> ValueError; сохранить min_samples; пока не обучен
        #       (self._xs, self._ys — кортежи узлов: сырые оценки и откалиброванные значения)
        self.min_samples = min_samples
        self._xs: tuple[float, ...] = ()
        self._ys: tuple[float, ...] = ()

    @property
    def fitted(self) -> bool:
        # TODO: True, если есть узлы
        ...

    @property
    def knots(self) -> tuple[tuple[float, float], ...]:
        # TODO: пары (сырая оценка, откалиброванное значение) по возрастанию оценки
        ...

    def fit(self, scores: Sequence[float], correct: Sequence[bool]) -> "IsotonicCalibrator":
        # TODO: вход через _prepare; записей меньше min_samples -> ValueError
        # TODO: ОДИНАКОВЫЕ оценки склеить в один узел: значение — доля верных, вес — число записей
        #       (np.unique(..., return_inverse=True, return_counts=True) + np.bincount)
        # TODO: значения узлов пропустить через pav(значения, веса); сохранить узлы; вернуть self
        ...

    def predict(self, score: float) -> float:
        # TODO: не обучен -> RuntimeError; score не число в [0, 1] (в т.ч. NaN) -> ValueError
        # TODO: линейная интерполяция между узлами (np.interp); за пределами обучающего диапазона — значение крайнего узла
        ...

    def predict_many(self, scores: Sequence[float]) -> list[float]:
        # TODO: predict для каждого значения
        ...


@dataclass(frozen=True)
class CurvePoint:
    threshold: float
    automated: int           # сколько ответов имеют confidence >= threshold
    automation_rate: float   # automated / n
    accuracy: float          # доля верных среди автоматизированных (0.0, если их нет)
    accuracy_lower: float    # нижняя граница доли верных (lower_bound), 0.0, если автоматизированных нет


def automation_curve(
    confidences: Sequence[float],
    correct: Sequence[bool],
    thresholds: Sequence[float] | None = None,
    *,
    lower_bound: LowerBound = wilson_lower_bound,
) -> list[CurvePoint]:
    # TODO: вход через _prepare
    # TODO: thresholds=None -> все различные наблюдаемые confidence; иначе уникальные заданные;
    #       порог вне [0, 1] -> ValueError; результат — по возрастанию порога
    # TODO: на каждый порог: автоматизируются ответы с confidence >= порога (включительно);
    #       accuracy_lower = lower_bound(верных, автоматизировано); при automated == 0 lower_bound не вызывать
    ...


@dataclass(frozen=True)
class ThresholdChoice:
    threshold: float | None   # None — подходящего порога нет
    point: CurvePoint | None
    reason: str               # REASON_OK / REASON_UNREACHABLE / REASON_TOO_FEW


def choose_threshold(
    points: Sequence[CurvePoint],
    target_accuracy: float,
    *,
    min_automated: int = 50,
    use_lower_bound: bool = True,
) -> ThresholdChoice:
    # TODO: target_accuracy вне (0, 1] или min_automated < 1 -> ValueError
    # TODO: кандидаты — точки с automated >= min_automated; их нет (в т.ч. points пуст) -> REASON_TOO_FEW
    # TODO: годные — те, у кого accuracy_lower (при use_lower_bound=False — accuracy) >= target_accuracy;
    #       годных нет -> REASON_UNREACHABLE
    # TODO: из годных взять с наибольшей automation_rate; при равенстве — с БОЛЬШИМ порогом; REASON_OK
    ...


@dataclass(frozen=True)
class ConfidenceLevels:
    """Перевод числа в дискретный уровень: high — порог автоматизации, low — нижняя граница «стоит проверить»."""

    high: float = 0.85
    low: float = 0.5

    def __post_init__(self) -> None:
        # TODO: должно быть 0 < low <= high <= 1, иначе ValueError
        ...

    def level_for(self, confidence: float) -> str:
        # TODO: не число в [0, 1] (в т.ч. NaN) -> ValueError
        # TODO: confidence >= high -> LEVEL_HIGH; >= low -> LEVEL_MEDIUM; иначе LEVEL_LOW
        ...


DEFAULT_LEVELS = ConfidenceLevels()


@dataclass(frozen=True)
class ConfidenceResult:
    raw: float               # оценка модели до калибровки
    confidence: float        # то, чем пользуется система: калиброванная, если калибратор обучен
    level: str               # уровень по confidence (не по raw)
    calibrated: bool
    missing: tuple[str, ...]  # недоступные сигналы профиля

    def to_dict(self) -> dict:
        # TODO: JSON-совместимый словарь с ключами raw, confidence, level, calibrated, missing (missing — список)
        ...


class ConfidenceScorer:
    def __init__(
        self,
        model: ConfidenceModel = DEFAULT_MODEL,
        calibrator: IsotonicCalibrator | None = None,
        levels: ConfidenceLevels = DEFAULT_LEVELS,
    ) -> None:
        self.model = model
        self.calibrator = calibrator
        self.levels = levels

    @property
    def is_calibrated(self) -> bool:
        # TODO: калибратор задан и обучен
        ...

    def score(self, profile: UncertaintyProfile) -> ConfidenceResult:
        # TODO: raw = model.raw_score; confidence = calibrator.predict(raw), если is_calibrated, иначе raw
        # TODO: level — по confidence; calibrated — is_calibrated; missing — missing_signals(profile)
        ...

    def calibrate(
        self,
        profiles: Sequence[UncertaintyProfile],
        correct: Sequence[bool],
        *,
        min_samples: int = 1,
    ) -> "ConfidenceScorer":
        # TODO: обучить IsotonicCalibrator(min_samples) на (raw_score профиля, исход) и вернуть НОВЫЙ ConfidenceScorer
        #       с той же моделью и теми же уровнями; self не менять
        ...


def calibration_status(
    report: CalibrationReport, *, max_ece: float = 0.05, min_samples: int = 200
) -> str:
    # TODO: report.n < min_samples -> STATUS_INSUFFICIENT (проверяется первым);
    #       report.ece > max_ece (строго) -> STATUS_RECALIBRATE; иначе STATUS_OK
    ...
