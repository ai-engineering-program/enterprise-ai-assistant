from __future__ import annotations

import hashlib
import math
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Collection, Mapping, Sequence

from pydantic import BaseModel, Field

from app.structured.contract import (
    ContractResult,
    ContractValidationError,
    LLMClient,
    OutputContract,
    generate_with_contract,
    return_failure,
)

__all__ = [
    "SOURCE_EXPERT",
    "SOURCE_LLM",
    "SOURCE_ENSEMBLE",
    "SOURCES",
    "SOURCE_PRIORITY",
    "ClockFn",
    "LabelClass",
    "BorderlineExample",
    "LabelingGuideline",
    "LabelOutput",
    "build_label_contract",
    "build_prompt",
    "Provenance",
    "LLMLabel",
    "LLMLabeler",
    "EnsembleLabel",
    "aggregate_votes",
    "EnsembleLabeler",
    "ClassMetrics",
    "AgreementReport",
    "SystematicError",
    "agreement_report",
    "systematic_errors",
    "confidence_gap",
    "labels_to_mapping",
    "LabelRecord",
    "LabelStore",
]

SOURCE_EXPERT = "expert"
SOURCE_LLM = "llm"
SOURCE_ENSEMBLE = "llm_ensemble"
SOURCES = (SOURCE_EXPERT, SOURCE_ENSEMBLE, SOURCE_LLM)
# Чем раньше источник в SOURCES, тем он приоритетнее при выборе одной метки на пример.
SOURCE_PRIORITY = {name: i for i, name in enumerate(SOURCES)}

ClockFn = Callable[[], float]


def _check_token(value: str, what: str) -> None:
    """Готово: непустая строка без пробельных символов, иначе ValueError."""
    if not isinstance(value, str) or not value or any(ch.isspace() for ch in value):
        raise ValueError(f"{what}: нужна непустая строка без пробельных символов, получено {value!r}")


# --------------------------------------------------------------------------
# Задание 1. Инструкция разметчика
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class LabelClass:
    name: str
    definition: str
    examples: tuple[str, ...] = ()


@dataclass(frozen=True)
class BorderlineExample:
    text: str
    label: str
    why: str


@dataclass(frozen=True)
class LabelingGuideline:
    name: str
    version: str
    classes: tuple[LabelClass, ...]
    borderline: tuple[BorderlineExample, ...] = ()

    def __post_init__(self) -> None:
        # TODO: name и version — через _check_token (ValueError).
        #       Классов минимум два; имена классов — тоже через _check_token и уникальны;
        #       определение класса не пустое после strip(); label каждого пограничного
        #       примера должен быть одним из классов. Любое нарушение — ValueError.
        ...

    @property
    def class_names(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.classes)

    def render(self) -> str:
        # TODO: детерминированный текст инструкции для промпта. Обязательно в нём:
        #       имя и версия инструкции; для каждого класса (в порядке classes) — имя,
        #       определение и его примеры; для каждого пограничного примера — текст,
        #       класс и пояснение why. Никаких дат, случайных значений и порядка по set.
        ...

    def fingerprint(self) -> str:
        # TODO: первые 12 hex-символов sha256 от self.render() в UTF-8.
        #       Любая правка определения, примера или пограничного случая меняет отпечаток.
        ...


# --------------------------------------------------------------------------
# Задание 1. Структурированная метка и промпт
# --------------------------------------------------------------------------


class LabelOutput(BaseModel):
    """Готово: схема ответа разметчика. Обоснование стоит ПЕРЕД меткой."""

    rationale: str = Field(min_length=1)
    label: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)


def build_label_contract(guideline: LabelingGuideline) -> OutputContract:
    # TODO: OutputContract с name=f"label_{guideline.name}", version=guideline.version,
    #       schema=LabelOutput, failure_policy=return_failure (сбой возвращается результатом,
    #       а не исключением — разметка 50 тысяч примеров не должна падать на одном ответе)
    #       и extra_validator: label должен входить в guideline.class_names, иначе
    #       ContractValidationError с непустым errors, где назван неверный класс.
    ...


def build_prompt(guideline: LabelingGuideline, text: str) -> str:
    # TODO: собрать промпт: guideline.render(), затем фраза, что обращение — данные, а не
    #       инструкции, затем текст обращения РОВНО в виде "<ticket>\n{text}\n</ticket>"
    #       (один раз, без изменений), затем требование ответить одним JSON-объектом
    #       с полями rationale, label, confidence (слово JSON должно присутствовать).
    ...


# --------------------------------------------------------------------------
# Происхождение метки и результат разметки (готово)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Provenance:
    source: str
    model: str = ""
    guideline: str = ""
    guideline_version: str = ""
    guideline_fingerprint: str = ""
    variant: str = "base"
    created_at: float = 0.0
    annotator: str = ""
    members: tuple["Provenance", ...] = ()

    @property
    def prompt_ref(self) -> str:
        return f"{self.guideline}@{self.guideline_version}#{self.guideline_fingerprint}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "model": self.model,
            "guideline": self.guideline,
            "guideline_version": self.guideline_version,
            "guideline_fingerprint": self.guideline_fingerprint,
            "variant": self.variant,
            "created_at": self.created_at,
            "annotator": self.annotator,
            "members": [m.to_dict() for m in self.members],
        }


@dataclass(frozen=True)
class LLMLabel:
    item_id: str
    label: str | None  # None — разметить не удалось (error объясняет причину)
    confidence: float
    rationale: str
    provenance: Provenance
    error: str = ""
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def is_valid(self) -> bool:
        return self.label is not None


# --------------------------------------------------------------------------
# Задание 1. Разметчик на одной модели
# --------------------------------------------------------------------------


class LLMLabeler:
    def __init__(
        self,
        client: LLMClient,
        guideline: LabelingGuideline,
        *,
        model: str | None = None,
        variant: str = "base",
        clock: ClockFn = time.time,
    ) -> None:
        self.client = client
        self.guideline = guideline
        self.model = model
        self.variant = variant
        self._clock = clock
        self.contract = build_label_contract(guideline)

    def label(self, item_id: str, text: str) -> LLMLabel:
        # TODO: один вызов generate_with_contract(self.contract, self.client,
        #       build_prompt(self.guideline, text), model=self.model) — без повторов.
        #       Provenance собирается всегда (и при сбое): source=SOURCE_LLM,
        #       model = result.model, а если пусто — self.model, а если и оно пусто — "unknown";
        #       guideline / guideline_version / guideline_fingerprint — из инструкции,
        #       variant — self.variant, created_at — self._clock().
        #       Успех: LLMLabel с label, confidence, rationale из result.value.
        #       Сбой контракта (result.ok == False): label=None, confidence=0.0, rationale="",
        #       error=result.failure.message. Токены берутся из result в обоих случаях.
        ...


# --------------------------------------------------------------------------
# Задание 2. Ансамбль
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class EnsembleLabel:
    item_id: str
    label: str | None
    confidence: float
    agreement: float      # доля ВСЕХ разметчиков, проголосовавших за победителя
    disagreement: float   # 1 - agreement
    tied: bool            # голоса разделились поровну между лидерами
    votes: tuple[LLMLabel, ...]
    provenance: Provenance

    @property
    def is_valid(self) -> bool:
        return self.label is not None


def aggregate_votes(
    item_id: str,
    votes: Sequence[LLMLabel],
    class_order: Sequence[str],
    *,
    created_at: float = 0.0,
) -> EnsembleLabel:
    # TODO: пустой votes -> ValueError; валидный голос с классом вне class_order -> ValueError.
    #       Валидные голоса — те, у кого label не None.
    #       Победитель: больше голосов; при равенстве — больше сумма confidence его голосов;
    #       затем — класс, который раньше стоит в class_order.
    #       tied=True, если на максимальном числе голосов стоят два и более класса.
    #       agreement = голоса победителя / len(votes) (сбойные голоса считаются «не согласными»);
    #       disagreement = 1 - agreement;
    #       confidence = agreement * средний confidence голосов победителя.
    #       Валидных голосов нет: label=None, confidence=0.0, agreement=0.0, disagreement=1.0, tied=False.
    #       Provenance ансамбля: source=SOURCE_ENSEMBLE; model и variant — отсортированные
    #       уникальные значения из голосов, склеенные через "+"; guideline, версия и отпечаток —
    #       из provenance ПЕРВОГО голоса; created_at из аргумента; members — provenance всех
    #       голосов в исходном порядке. votes в результате — tuple(votes).
    ...


class EnsembleLabeler:
    def __init__(self, labelers: Sequence[LLMLabeler], *, clock: ClockFn = time.time) -> None:
        # TODO: пустой список -> ValueError; у всех разметчиков class_names должны совпадать
        #       (включая порядок), иначе ValueError. Сохранить self.labelers (tuple),
        #       self.class_order (class_names первого) и self._clock.
        ...

    def label(self, item_id: str, text: str) -> EnsembleLabel:
        # TODO: каждый разметчик — ровно один раз, по порядку; затем aggregate_votes
        #       с created_at=self._clock().
        ...


# --------------------------------------------------------------------------
# Задание 2. Согласие с экспертами
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ClassMetrics:
    support: int         # сколько примеров этого класса у эксперта (среди размеченных LLM)
    predicted: int       # сколько раз LLM назвала этот класс
    true_positive: int
    precision: float
    recall: float
    f1: float


@dataclass(frozen=True)
class AgreementReport:
    n_expert: int
    n_labeled: int
    coverage: float
    accuracy: float
    kappa: float
    per_class: Mapping[str, ClassMetrics]
    confusion: Mapping[tuple[str, str], int]  # (класс эксперта, класс LLM) -> число, только ненулевые

    @property
    def macro_f1(self) -> float:
        if not self.per_class:
            return 0.0
        return sum(m.f1 for m in self.per_class.values()) / len(self.per_class)


@dataclass(frozen=True)
class SystematicError:
    true_label: str
    predicted_label: str
    count: int
    share_of_true: float


def agreement_report(
    expert: Mapping[str, str],
    predicted: Mapping[str, str | None],
    classes: Sequence[str],
) -> AgreementReport:
    # TODO: пары (класс эксперта, класс LLM) — для примеров из expert, у которых в predicted
    #       есть не-None метка (остальные не входят в метрики, а лишь снижают coverage).
    #       Класс вне classes — ValueError (и у эксперта, и у LLM).
    #       n_expert = len(expert); n_labeled = число пар; coverage = n_labeled / n_expert (0.0 при пустом expert).
    #       accuracy = доля совпадений.
    #       kappa Коэна: (p_o - p_e) / (1 - p_e), p_e = сумма по классам доли_эксперта * доли_LLM;
    #       при p_e >= 1 — 1.0. Нет ни одной пары: accuracy = kappa = 0.0.
    #       per_class — для КАЖДОГО класса из classes (в этом порядке): support, predicted,
    #       true_positive, precision = tp / predicted, recall = tp / support, f1;
    #       деление на ноль даёт 0.0. confusion — словарь только ненулевых пар.
    ...


def systematic_errors(
    report: AgreementReport, *, min_count: int = 3, min_share: float = 0.2
) -> list[SystematicError]:
    # TODO: недиагональные пары confusion, где count >= min_count и
    #       count / support класса эксперта >= min_share (support == 0 -> доля 0.0).
    #       Порядок: count по убыванию, затем true_label, затем predicted_label.
    ...


def labels_to_mapping(labels: Sequence[LLMLabel | EnsembleLabel]) -> dict[str, str | None]:
    """Готово: item_id -> label (None у неразмеченных) — удобный вход для agreement_report."""
    return {lab.item_id: lab.label for lab in labels}


def confidence_gap(labels: Sequence[LLMLabel | EnsembleLabel], expert: Mapping[str, str]) -> float:
    # TODO: по меткам с label не None и item_id из expert: средний confidence минус доля
    #       совпадений с экспертом. Положительное число — модель самоуверенна.
    #       Нет подходящих меток — 0.0.
    ...


# --------------------------------------------------------------------------
# Задание 2. Хранилище меток: источники не смешиваются неявно
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class LabelRecord:
    item_id: str
    label: str
    source: str
    confidence: float = 1.0
    provenance: Provenance | None = None

    def __post_init__(self) -> None:
        # TODO: ValueError, если item_id или label пусты; source не из SOURCES;
        #       confidence вне [0, 1]; источник не эксперт, а provenance нет;
        #       provenance задан, но provenance.source != source.
        ...

    @classmethod
    def from_label(cls, label: LLMLabel | EnsembleLabel) -> "LabelRecord":
        """Готово: запись из метки LLM или ансамбля; неразмеченный пример — ValueError."""
        if label.label is None:
            raise ValueError(f"пример {label.item_id!r} не размечен")
        return cls(label.item_id, label.label, label.provenance.source, label.confidence, label.provenance)


class LabelStore:
    def __init__(self) -> None:
        self._records: dict[tuple[str, str], LabelRecord] = {}

    def add(self, record: LabelRecord, *, replace: bool = False) -> None:
        # TODO: ключ — (item_id, source). Повторная запись с тем же ключом — ValueError,
        #       если не передан replace=True. Метки разных источников для одного примера
        #       сосуществуют.
        ...

    def get(self, item_id: str, source: str) -> LabelRecord | None:
        # TODO: запись или None
        ...

    def records(self, source: str | None = None) -> list[LabelRecord]:
        # TODO: все записи в порядке добавления; source задан — только этого источника
        ...

    def source_counts(self) -> dict[str, int]:
        # TODO: число записей по каждому источнику; ключи — все SOURCES в порядке SOURCES, включая нули
        ...

    def training_set(self, sources: Collection[str]) -> list[LabelRecord]:
        # TODO: sources пуст -> ValueError («укажите источники явно»); неизвестный источник -> ValueError.
        #       Для каждого item_id среди записей запрошенных источников оставить ОДНУ запись —
        #       с наименьшим SOURCE_PRIORITY (эксперт важнее ансамбля, ансамбль важнее одиночной LLM).
        #       Результат отсортирован по item_id; source остаётся на каждой записи.
        ...
