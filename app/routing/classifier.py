from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Sequence

from app.routing.router import RouteDecision, RouteRequest, Router
from app.routing.rules import REASON_ATTACHMENTS, REASON_PERSONAL_DATA, find_personal_data


__all__ = [
    "CLASSES",
    "DEFAULT_CLASS_MODELS",
    "DEFAULT_K",
    "DEFAULT_THRESHOLD",
    "DEFAULT_MIN_SIMILARITY",
    "UNKNOWN_INTENT",
    "REASON_CLASS",
    "REASON_UNSURE",
    "REASON_CLASSIFIER_ERROR",
    "Embedder",
    "LabeledExample",
    "Prediction",
    "cosine",
    "resolve_class",
    "EmbeddingClassifier",
    "ClassifierReport",
    "ThresholdPoint",
    "evaluate_classifier",
    "sweep_thresholds",
    "ClassifierRouter",
]

logger = logging.getLogger(__name__)

# Классы сложности по возрастанию: индекс в кортеже — «ранг» класса. Последний — самый высокий.
CLASSES = ("simple", "medium", "complex")
TOP_CLASS = CLASSES[-1]

# Класс -> модель из реестра (models.yaml), как в полной маршрутизации по классам (урок 3.2).
DEFAULT_CLASS_MODELS: Mapping[str, str] = {
    "simple": "small-local",
    "medium": "mid-domestic",
    "complex": "strong-default",
}

DEFAULT_K = 5                    # сколько ближайших соседей голосуют
DEFAULT_THRESHOLD = 0.75         # порог уверенности: доля голосов за лидирующий класс
DEFAULT_MIN_SIMILARITY = 0.35    # ближайший сосед дальше этого — запрос «ни на что не похож»
UNKNOWN_INTENT = "unknown"       # намерение, в котором соседи не уверены

# Основания решения (reason): «class:<класс>», «unsure:<было>-><стало>», «classifier_error».
REASON_CLASS = "class"
REASON_UNSURE = "unsure"
REASON_CLASSIFIER_ERROR = "classifier_error"

# Векторное представление текста: та же сигнатура, что у get_embedding из app/rag/embedding_utils.py.
Embedder = Callable[[str], Sequence[float]]


@dataclass(frozen=True)
class LabeledExample:
    """Размеченный запрос: текст, класс сложности (из CLASSES) и, если размечено, намерение."""

    text: str
    complexity: str
    intent: str | None = None


@dataclass(frozen=True)
class Prediction:
    """Результат классификации одного запроса."""

    complexity: str            # итоговый класс ПОСЛЕ правила «неуверенно — выше»
    top_class: str             # класс, за который проголосовали соседи (до правила)
    confidence: float          # доля голосов за top_class, 0..1
    highest_class: str         # самый высокий класс среди k ближайших соседей
    best_similarity: float     # косинусное сходство с самым близким соседом
    escalated: bool            # итоговый класс выше top_class
    intent: str | None = None  # намерение; None — в обучающих примерах нет намерений
    intent_confidence: float = 0.0


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    # TODO: косинусное сходство двух векторов: (a · b) / (|a| · |b|)
    # TODO: если любой из векторов нулевой — вернуть 0.0 (без деления на ноль)
    # TODO: свой код, не get_embedding/cosine_similarity из app/rag: задание Курса 2 может быть ещё не сделано
    ...


def resolve_class(
    top_class: str,
    confidence: float,
    highest_class: str,
    best_similarity: float,
    threshold: float,
    min_similarity: float,
) -> tuple[str, bool]:
    # Чистая функция: правило «неуверенно — выше». Возвращает (итоговый класс, было ли повышение).
    # TODO: best_similarity < min_similarity -> (самый высокий класс, TOP_CLASS != top_class):
    #       запрос ни на что из обученного не похож
    # TODO: confidence >= threshold (порог включительно) -> (top_class, False)
    # TODO: иначе -> (highest_class, highest_class != top_class): берём самый высокий класс среди соседей
    ...


class EmbeddingClassifier:
    """Классификатор на ближайших соседях в пространстве векторных представлений."""

    def __init__(
        self,
        embed: Embedder | None = None,
        k: int = DEFAULT_K,
        threshold: float = DEFAULT_THRESHOLD,
        min_similarity: float = DEFAULT_MIN_SIMILARITY,
        preprocess: Callable[[str], str] | None = None,
    ) -> None:
        # TODO: k < 1, threshold вне (0, 1], min_similarity вне [0, 1] -> ValueError
        # TODO: embed=None -> взять get_embedding из app/rag/embedding_utils.py (импорт внутри метода,
        #       а не на уровне модуля: тяжёлая модель не должна грузиться при импорте).
        #       Берите локальную модель: запросы содержат данные сотрудников, наружу они не уходят (152-ФЗ)
        # TODO: сохранить embed, k, threshold, min_similarity, preprocess (None -> без предобработки)
        # TODO: подготовить хранилище обученных векторов и примеров (self._vectors, self._examples)
        ...

    @property
    def is_fitted(self) -> bool:
        # TODO: True, если fit() уже вызывали с непустым набором примеров
        ...

    def fit(self, examples: Iterable[LabeledExample]) -> "EmbeddingClassifier":
        # TODO: пустой набор -> ValueError; класс не из CLASSES -> ValueError;
        #       текст, пустой после предобработки -> ValueError
        # TODO: для каждого примера: предобработка -> embed -> нормализация вектора до длины 1
        #       (нулевой вектор оставить как есть); сохранить векторы и примеры
        # TODO: вернуть self, чтобы можно было писать EmbeddingClassifier(...).fit(examples)
        ...

    def predict(self, text: str) -> Prediction:
        # TODO: не обучен -> RuntimeError
        # TODO: текст пуст после предобработки -> Prediction самого высокого класса
        #       (top_class = highest_class = TOP_CLASS, confidence = 0.0, best_similarity = 0.0,
        #       escalated = False): неясное — выше
        # TODO: вектор запроса (предобработка -> embed -> нормализация), сходство со всеми примерами,
        #       k ближайших (при равенстве сходства — тот, что раньше в обучающем наборе)
        # TODO: голос каждого соседа = max(сходство, 0.0) за его класс; top_class — класс с наибольшим
        #       суммарным голосом (при равенстве — более высокий); confidence — его доля в сумме голосов
        #       (сумма 0 -> confidence 0.0, top_class = highest_class)
        # TODO: highest_class — самый высокий класс среди k соседей; best_similarity — у самого близкого
        # TODO: итоговый класс и escalated — через resolve_class(..., self.threshold, self.min_similarity)
        # TODO: намерение — тот же взвешенный голос, но только по соседям с intent is not None;
        #       нет таких соседей -> intent None, intent_confidence 0.0;
        #       доля лидера < self.threshold -> intent = UNKNOWN_INTENT (доля всё равно возвращается)
        # TODO: не изменять обученные данные; результат детерминирован
        ...


@dataclass(frozen=True)
class ClassifierReport:
    """Матрица ошибок классификатора: истинный класс -> итоговый класс -> число запросов."""

    total: int
    confusion: Mapping[str, Mapping[str, int]]
    escalated: int = 0   # у скольких запросов итоговый класс выше «голоса соседей»

    @property
    def accuracy(self) -> float:
        # TODO: доля запросов, у которых итоговый класс совпал с истинным; нет запросов -> 0.0
        ...

    @property
    def under_routed(self) -> int:
        # TODO: опасные ошибки: итоговый класс НИЖЕ истинного (ранг по порядку CLASSES)
        ...

    @property
    def over_routed(self) -> int:
        # TODO: дорогие ошибки: итоговый класс ВЫШЕ истинного
        ...

    @property
    def under_rate(self) -> float:
        # TODO: under_routed / total; нет запросов -> 0.0
        ...

    @property
    def over_rate(self) -> float:
        # TODO: over_routed / total; нет запросов -> 0.0
        ...

    @property
    def escalated_share(self) -> float:
        # TODO: escalated / total; нет запросов -> 0.0
        ...

    def under_rate_for(self, cls: str) -> float:
        # TODO: какая доля запросов истинного класса cls получила класс НИЖЕ; нет таких запросов -> 0.0
        ...


def evaluate_classifier(
    classifier: EmbeddingClassifier,
    examples: Iterable[LabeledExample],
) -> ClassifierReport:
    # TODO: класс примера не из CLASSES -> ValueError (проверить до прогона)
    # TODO: для каждого примера classifier.predict(text); собрать confusion (в обоих уровнях ровно
    #       три ключа из CLASSES, нули тоже), total и escalated (число prediction.escalated)
    # TODO: пустой набор -> отчёт с total=0
    ...


@dataclass(frozen=True)
class ThresholdPoint:
    threshold: float
    report: ClassifierReport


def sweep_thresholds(
    classifier: EmbeddingClassifier,
    examples: Iterable[LabeledExample],
    thresholds: Iterable[float],
) -> list[ThresholdPoint]:
    # TODO: получить prediction каждого примера ОДИН раз (векторное представление — самая дорогая часть)
    # TODO: для каждого порога заново применить resolve_class к сырым полям prediction
    #       (top_class, confidence, highest_class, best_similarity) и classifier.min_similarity
    # TODO: вернуть ThresholdPoint в порядке thresholds; classifier.threshold не менять; пустой список -> []
    # TODO: класс примера не из CLASSES -> ValueError
    ...


class ClassifierRouter(Router):
    """Маршрутизатор по классам: простой -> small-local, средний -> mid-domestic, сложный -> strong-default.

    Вторая реализация того же контракта Router, что и RuleBasedRouter (урок 3.1): route(request) -> RouteDecision.
    """

    def __init__(
        self,
        registry: Any,
        classifier: EmbeddingClassifier,
        class_models: Mapping[str, str] | None = None,
        pd_detector: Callable[[str], list[str]] | None = None,
    ) -> None:
        # TODO: class_models=None -> DEFAULT_CLASS_MODELS; ключи должны быть ровно CLASSES, иначе ValueError
        # TODO: super().__init__(default_model=модель самого высокого класса)
        # TODO: классификатор не обучен (is_fitted False) -> ValueError
        # TODO: все модели должны быть в реестре: registry.get(имя) бросает исключение для неизвестной —
        #       не перехватывать, ошибка конфигурации падает при запуске
        # TODO: ни одна из моделей не принимает персональные данные (personal_data_allowed) -> ValueError
        # TODO: pd_detector=None -> find_personal_data из rules.py (вызывается при каждом запросе)
        # TODO: сохранить registry, classifier, class_models, pd_detector
        ...

    def route(self, request: RouteRequest) -> RouteDecision:
        # 1. kinds = pd_detector(request.text) — найденные виды персональных данных
        # 2. класс: classifier.predict(request.text).complexity;
        #    reason = "class:<класс>", а если prediction.escalated — "unsure:<top_class>-><класс>"
        #    любое исключение классификатора: logger.exception(...), класс = самый высокий,
        #    reason = REASON_CLASSIFIER_ERROR (сломанный классификатор не должен ронять запрос)
        # 3. request.attachments > 0 -> класс самый высокий, reason = "attachments:<число>"
        # 4. модель = class_models[класс]. Если kinds не пусты, а у модели personal_data_allowed=False:
        #    спуститься по классам вниз до ближайшей модели, которой персональные данные можно;
        #    reason = "personal_data:<виды через запятую>" (request_class остаётся прежним — это
        #    то, что думает классификатор о сложности, а не то, куда запрос ушёл)
        # 5. fallback_model = модель самого высокого класса, если она не равна выбранной и ей можно
        #    принять запрос (при наличии персональных данных — только если personal_data_allowed);
        #    иначе None
        # 6. вернуть RouteDecision(model, request_class=класс, fallback_model, reason)
        # TODO: реализовать; не обращаться к сети и не изменять request
        ...
