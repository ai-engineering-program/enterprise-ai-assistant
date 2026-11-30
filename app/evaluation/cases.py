from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Iterable, Mapping

from app.evaluation.ragas_eval import GoldenRecord

__all__ = [
    "SCHEMA_VERSION",
    "Criterion",
    "EvalCase",
    "MetricScore",
    "CaseResult",
    "SystemVersion",
    "RunSummary",
    "EvalRun",
    "from_golden_record",
]

# Версия формата JSON прогона. Меняется при несовместимых изменениях полей.
SCHEMA_VERSION = 1


@dataclass(frozen=True)
class Criterion:
    """Критерий приёмки: что должно быть верно в ответе, чтобы кейс считался пройденным."""

    name: str                       # короткий идентификатор: "cites_source", "no_invented_articles"
    description: str = ""           # человекочитаемое условие
    required: bool = True           # False — желательный критерий, на пройденность кейса не влияет


@dataclass(frozen=True)
class EvalCase:
    """Один eval-кейс: вход, эталон, критерии приёмки, теги и срезы."""

    case_id: str
    input: str
    reference_answer: str = ""
    reference_contexts: tuple[str, ...] = ()
    criteria: tuple[Criterion, ...] = ()
    tags: tuple[str, ...] = ()
    slices: Mapping[str, str] = field(default_factory=dict)     # например {"intent": "refund", "risk": "high"}
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # TODO: case_id и input не пустые и не состоят из пробелов -> иначе ValueError
        # TODO: reference_contexts и tags — не строка (строку tuple() развалит на символы) -> иначе TypeError;
        #       приведи к tuple[str, ...]; в tags убери дубликаты, сохранив порядок; пустой тег -> ValueError
        # TODO: criteria -> tuple[Criterion, ...]; имена критериев уникальны -> иначе ValueError
        # TODO: slices -> копия dict, ключи и значения — непустые строки (иначе ValueError);
        #       metadata -> копия dict. Оба поля храни как MappingProxyType, чтобы внешняя мутация не влияла
        # Подсказка: у frozen dataclass поля меняются через object.__setattr__(self, "поле", значение)
        ...

    def input_hash(self) -> str:
        # TODO: первые 16 hex-символов sha256 от input в UTF-8. Ключ кэша ответов для раннера (урок 1.2)
        ...

    def to_dict(self) -> dict[str, Any]:
        # TODO: обычный JSON-совместимый dict: tuple -> list, Mapping -> dict, Criterion -> dict
        # Ключи: case_id, input, reference_answer, reference_contexts, criteria, tags, slices, metadata
        # Критерий: {"name", "description", "required"}
        ...

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "EvalCase":
        # TODO: обратная операция к to_dict. Обязательны case_id и input (нет ключа -> KeyError),
        #       остальные поля необязательны и получают значения по умолчанию. Лишние ключи игнорируй
        ...


@dataclass(frozen=True)
class MetricScore:
    """Оценка одной метрики для одного ответа."""

    name: str
    value: float
    passed: bool | None = None      # None — метрика информационная, порога нет
    reason: str = ""                # пояснение: причина провала, вердикт судьи

    def __post_init__(self) -> None:
        # TODO: name не пустое -> иначе ValueError; value конечное число (не NaN и не inf) -> иначе ValueError
        # TODO: приведи value к float
        ...

    def to_dict(self) -> dict[str, Any]:
        # TODO: ключи name, value, passed, reason
        ...

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "MetricScore":
        # TODO: обратная операция; обязательны name и value
        ...


@dataclass(frozen=True)
class CaseResult:
    """Результат прогона системы на одном кейсе."""

    case_id: str
    output: str = ""
    scores: tuple[MetricScore, ...] = ()
    error: str = ""                 # непустая строка — система или метрика упала на этом кейсе
    latency_s: float = 0.0
    cost_rub: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # TODO: case_id не пустой -> ValueError
        # TODO: latency_s, cost_rub, input_tokens, output_tokens не отрицательные -> иначе ValueError
        # TODO: scores -> tuple[MetricScore, ...]; имена метрик уникальны -> иначе ValueError
        # TODO: metadata -> MappingProxyType от копии
        ...

    @property
    def passed(self) -> bool:
        # TODO: True, только если error пустая и ни у одной оценки passed не равно False.
        #       passed=None (информационная метрика) провалом не считается; результат без оценок и без ошибки — True
        ...

    def score(self, name: str) -> float | None:
        # TODO: значение метрики по имени или None, если такой оценки нет
        ...

    def to_dict(self) -> dict[str, Any]:
        # TODO: JSON-совместимый dict со всеми полями; scores — список dict
        ...

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "CaseResult":
        # TODO: обратная операция; обязателен case_id
        ...


@dataclass(frozen=True)
class SystemVersion:
    """Что именно оценивали: версия промпта, модель, версия индекса, конфигурация генерации."""

    prompt_version: str
    model: str
    index_version: str = ""
    config: Mapping[str, Any] = field(default_factory=dict)    # temperature, top_k, схема ответа и т.п.

    def __post_init__(self) -> None:
        # TODO: prompt_version и model не пустые -> иначе ValueError
        # TODO: config -> MappingProxyType от копии
        ...

    def fingerprint(self) -> str:
        # TODO: первые 12 hex-символов sha256 от канонического JSON to_dict():
        #       json.dumps(..., sort_keys=True, ensure_ascii=False, separators=(",", ":")).
        #       Порядок ключей в config на отпечаток влиять не должен
        ...

    def to_dict(self) -> dict[str, Any]:
        # TODO: ключи prompt_version, model, index_version, config
        ...

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "SystemVersion":
        # TODO: обратная операция; обязательны prompt_version и model
        ...


@dataclass(frozen=True)
class RunSummary:
    """Сводка прогона: из неё строятся отчёты и сравнения «было — стало»."""

    num_cases: int
    num_errors: int
    pass_rate: float                            # доля пройденных кейсов; ошибки считаются непройденными
    metric_means: Mapping[str, float]           # среднее по кейсам, у которых метрика есть
    total_cost_rub: float
    total_tokens: int                           # input_tokens + output_tokens по всем кейсам

    def to_dict(self) -> dict[str, Any]:
        # TODO: JSON-совместимый dict; metric_means — обычный dict
        ...


@dataclass(frozen=True)
class EvalRun:
    """Eval-прогон: версия системы + версия датасета + результаты по кейсам."""

    run_id: str
    system: SystemVersion
    dataset_version: str
    results: tuple[CaseResult, ...] = ()
    created_at: str = ""            # ISO-строка, подставляет вызывающий код (в тестах — фиксированная)

    def __post_init__(self) -> None:
        # TODO: run_id и dataset_version не пустые -> иначе ValueError
        # TODO: results -> tuple[CaseResult, ...]; case_id уникальны -> иначе ValueError
        ...

    def summary(self) -> RunSummary:
        # TODO: собрать RunSummary:
        #   num_cases = число результатов; num_errors = число результатов с непустой error;
        #   pass_rate = доля result.passed (при num_cases == 0 -> 0.0);
        #   metric_means = среднее value по каждой метрике среди результатов, где она есть
        #                  (ключи в алфавитном порядке); total_cost_rub; total_tokens
        ...

    def to_dict(self) -> dict[str, Any]:
        # TODO: ключи schema_version (SCHEMA_VERSION), run_id, system, dataset_version, created_at, results
        ...

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "EvalRun":
        # TODO: обратная операция. schema_version отсутствует или не равна SCHEMA_VERSION -> ValueError
        ...

    def to_json(self) -> str:
        # TODO: json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True)
        ...

    @classmethod
    def from_json(cls, text: str) -> "EvalRun":
        # TODO: json.loads + from_dict
        ...


def from_golden_record(
    record: GoldenRecord,
    *,
    case_id: str | None = None,
    criteria: Iterable[Criterion] = (),
) -> EvalCase:
    # TODO: конвертация GoldenRecord курса 2 в EvalCase:
    #   input = record.question, reference_answer, reference_contexts переносятся как есть;
    #   case_id по умолчанию "golden-" + первые 12 hex-символов sha256 от question (один вопрос -> один id);
    #   из record.metadata забери "tags" (список -> tags) и "slices" (dict -> slices), остальное -> metadata;
    #   в metadata добавь "source": "golden_record", если ключа "source" там ещё нет;
    #   record.metadata изменять нельзя
    ...
