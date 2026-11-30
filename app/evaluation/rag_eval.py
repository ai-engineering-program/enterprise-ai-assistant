from __future__ import annotations

import dataclasses
import hashlib
import math
from collections import Counter
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Callable, Mapping, Protocol, Sequence

from app.evaluation.cases import CaseResult, EvalCase, EvalRun, MetricScore
from app.evaluation.metrics import (
    COST_FREE,
    COST_MEDIUM,
    KIND_REFERENCE_BASED,
    KIND_REFERENCE_FREE,
    Metric,
    MetricRegistry,
    MetricSpec,
    normalize_text,
)
from app.evaluation.ragas_eval import GoldenRecord
from app.evaluation.slices import DEFAULT_MIN_CASES, INTENT, RISK, slice_report

__all__ = [
    "METRIC_FAITHFULNESS",
    "METRIC_ANSWER_RELEVANCY",
    "METRIC_CONTEXT_PRECISION",
    "METRIC_CONTEXT_RECALL",
    "METRIC_CHUNK_RECALL",
    "METRIC_CHUNK_PRECISION",
    "LLM_METRICS",
    "CHUNK_METRICS",
    "CHUNKS_KEY",
    "META_VERSION",
    "META_COST_RUB",
    "META_INPUT_TOKENS",
    "META_OUTPUT_TOKENS",
    "MATCH_EXACT",
    "MATCH_CONTAINS",
    "MATCH_MODES",
    "DEFAULT_THRESHOLDS",
    "RAG_SPECS",
    "SIGNAL_RECALL",
    "SIGNAL_PRECISION",
    "SIGNAL_FAITHFULNESS",
    "SIGNAL_RELEVANCY",
    "VERDICT_HEALTHY",
    "VERDICT_RETRIEVAL_MISS",
    "VERDICT_RETRIEVAL_NOISE",
    "VERDICT_UNFAITHFUL",
    "VERDICT_OFFTOPIC",
    "VERDICT_MIXED",
    "VERDICT_INSUFFICIENT",
    "COMPONENT_RETRIEVAL",
    "COMPONENT_GENERATION",
    "COMPONENT_BOTH",
    "COMPONENT_NONE",
    "COMPONENT_UNKNOWN",
    "ACTIONS",
    "COMPONENT_BY_VERDICT",
    "Chunk",
    "ChunkMatch",
    "Signal",
    "Diagnosis",
    "RagSample",
    "BackendResult",
    "RagMetricsVersion",
    "RagBackend",
    "RagBackendError",
    "IncomparableRunsError",
    "ReplayRetriever",
    "ReplayGenerator",
    "RagasBackend",
    "JudgeBackend",
    "CaseCost",
    "RagCostSummary",
    "RagMetricSet",
    "SliceDiagnosis",
    "RagSliceReport",
    "estimate_calls",
    "chunks_from_result",
    "retrieval_observed",
    "chunk_matches",
    "match_chunks",
    "chunk_metrics",
    "signals_from_scores",
    "diagnose",
    "diagnose_run",
    "diagnosis_breakdown",
    "build_sample",
    "register_rag_metrics",
    "run_metrics_versions",
    "run_cost_rub",
    "stamp_run",
    "assert_comparable",
    "rag_slice_report",
]

# --------------------------------------------------------------------------
# Имена метрик, ключи metadata, пороги (готово, не менять)
# --------------------------------------------------------------------------

METRIC_FAITHFULNESS = "faithfulness"
METRIC_ANSWER_RELEVANCY = "answer_relevancy"
METRIC_CONTEXT_PRECISION = "context_precision"
METRIC_CONTEXT_RECALL = "context_recall"
# Детерминированные метрики по эталонным фрагментам (reference_contexts), без LLM.
METRIC_CHUNK_RECALL = "chunk_recall"
METRIC_CHUNK_PRECISION = "chunk_precision"

LLM_METRICS = (METRIC_FAITHFULNESS, METRIC_ANSWER_RELEVANCY, METRIC_CONTEXT_PRECISION, METRIC_CONTEXT_RECALL)
CHUNK_METRICS = (METRIC_CHUNK_RECALL, METRIC_CHUNK_PRECISION)

# Где система кладёт найденные фрагменты: SystemOutput.metadata[CHUNKS_KEY] -> CaseResult.metadata[CHUNKS_KEY].
# Элемент списка: строка, словарь {"id": ..., "text": ...} (формат retriever.retrieve курса 2) или Chunk.
CHUNKS_KEY = "retrieved_chunks"

# Что записывается в CaseResult.metadata после stamp_run.
META_VERSION = "rag_metrics_version"
META_COST_RUB = "rag_eval_cost_rub"
META_INPUT_TOKENS = "rag_eval_input_tokens"
META_OUTPUT_TOKENS = "rag_eval_output_tokens"

# Как сопоставлять эталонный фрагмент с найденным.
MATCH_EXACT = "exact"        # совпал id, либо нормализованный текст целиком
MATCH_CONTAINS = "contains"  # совпал id, либо нормализованный эталон — подстрока нормализованного текста фрагмента
MATCH_MODES = (MATCH_EXACT, MATCH_CONTAINS)

# Порог «метрика низкая»: строго меньше порога. Он же — passed для MetricScore.
DEFAULT_THRESHOLDS: Mapping[str, float] = MappingProxyType(
    {
        METRIC_FAITHFULNESS: 0.85,
        METRIC_ANSWER_RELEVANCY: 0.8,
        METRIC_CONTEXT_PRECISION: 0.5,
        METRIC_CONTEXT_RECALL: 0.7,
        METRIC_CHUNK_RECALL: 0.7,
        METRIC_CHUNK_PRECISION: 0.3,
    }
)

# Паспорта метрик для MetricRegistry (урок 1.3).
RAG_SPECS: Mapping[str, MetricSpec] = MappingProxyType(
    {
        METRIC_FAITHFULNESS: MetricSpec(
            METRIC_FAITHFULNESS, KIND_REFERENCE_FREE, COST_MEDIUM, stage="generation",
            description="Доля утверждений ответа, подтверждённых найденным контекстом",
        ),
        METRIC_ANSWER_RELEVANCY: MetricSpec(
            METRIC_ANSWER_RELEVANCY, KIND_REFERENCE_FREE, COST_MEDIUM, stage="generation",
            description="Насколько ответ относится к вопросу (не проверяет истинность)",
        ),
        METRIC_CONTEXT_PRECISION: MetricSpec(
            METRIC_CONTEXT_PRECISION, KIND_REFERENCE_BASED, COST_MEDIUM, needs_reference=True, stage="retrieval",
            description="Релевантные фрагменты стоят в выдаче выше нерелевантных",
        ),
        METRIC_CONTEXT_RECALL: MetricSpec(
            METRIC_CONTEXT_RECALL, KIND_REFERENCE_BASED, COST_MEDIUM, needs_reference=True, stage="retrieval",
            description="Какая доля фактов эталонного ответа подтверждается найденным контекстом",
        ),
        METRIC_CHUNK_RECALL: MetricSpec(
            METRIC_CHUNK_RECALL, KIND_REFERENCE_BASED, COST_FREE, needs_reference=True, stage="retrieval",
            description="Доля эталонных фрагментов среди найденных (без LLM)",
        ),
        METRIC_CHUNK_PRECISION: MetricSpec(
            METRIC_CHUNK_PRECISION, KIND_REFERENCE_BASED, COST_FREE, needs_reference=True, stage="retrieval",
            description="Доля найденных фрагментов, совпавших с эталонными (без LLM)",
        ),
    }
)

# Сигналы диагноза и их источники: детерминированная метрика приоритетнее LLM-метрики.
SIGNAL_RECALL = "recall"
SIGNAL_PRECISION = "precision"
SIGNAL_FAITHFULNESS = "faithfulness"
SIGNAL_RELEVANCY = "relevancy"
_SIGNAL_SOURCES: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        SIGNAL_RECALL: (METRIC_CHUNK_RECALL, METRIC_CONTEXT_RECALL),
        SIGNAL_PRECISION: (METRIC_CHUNK_PRECISION, METRIC_CONTEXT_PRECISION),
        SIGNAL_FAITHFULNESS: (METRIC_FAITHFULNESS,),
        SIGNAL_RELEVANCY: (METRIC_ANSWER_RELEVANCY,),
    }
)

VERDICT_HEALTHY = "healthy"
VERDICT_RETRIEVAL_MISS = "retrieval_miss"      # нужные факты не найдены
VERDICT_RETRIEVAL_NOISE = "retrieval_noise"    # факты найдены, но тонут в шуме
VERDICT_UNFAITHFUL = "generation_unfaithful"   # факты найдены, ответ их не держится
VERDICT_OFFTOPIC = "generation_offtopic"       # ответ не про заданный вопрос
VERDICT_MIXED = "mixed"                        # шум в контексте и выдумки в ответе одновременно
VERDICT_INSUFFICIENT = "insufficient_data"     # не хватает метрик, чтобы развести слои

COMPONENT_RETRIEVAL = "retrieval"
COMPONENT_GENERATION = "generation"
COMPONENT_BOTH = "both"
COMPONENT_NONE = "none"
COMPONENT_UNKNOWN = "unknown"

COMPONENT_BY_VERDICT: Mapping[str, str] = MappingProxyType(
    {
        VERDICT_HEALTHY: COMPONENT_NONE,
        VERDICT_RETRIEVAL_MISS: COMPONENT_RETRIEVAL,
        VERDICT_RETRIEVAL_NOISE: COMPONENT_RETRIEVAL,
        VERDICT_UNFAITHFUL: COMPONENT_GENERATION,
        VERDICT_OFFTOPIC: COMPONENT_GENERATION,
        VERDICT_MIXED: COMPONENT_BOTH,
        VERDICT_INSUFFICIENT: COMPONENT_UNKNOWN,
    }
)

ACTIONS: Mapping[str, str] = MappingProxyType(
    {
        VERDICT_HEALTHY: "Изменений не требуется; следите за срезами.",
        VERDICT_RETRIEVAL_MISS: "Чинить retrieval: chunking, эмбеддинги, top_k, hybrid. Промпт генерации не трогать.",
        VERDICT_RETRIEVAL_NOISE: "Чинить ранжирование: reranker, порог схожести, меньший top_k.",
        VERDICT_UNFAITHFUL: "Чинить генерацию: промпт с опорой на контекст, ссылки на источники, отказ при нехватке данных.",
        VERDICT_OFFTOPIC: "Чинить промпт и постановку вопроса: ответ уходит от темы при хорошем контексте.",
        VERDICT_MIXED: "Сначала очистить контекст (reranker, top_k), затем перемерить faithfulness.",
        VERDICT_INSUFFICIENT: "Добавьте reference_contexts в кейсы или включите недостающие метрики.",
    }
)


# --------------------------------------------------------------------------
# Типы данных (готово, не менять)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str


@dataclass(frozen=True)
class ChunkMatch:
    recall: float
    precision: float
    matched: tuple[str, ...]          # эталонные фрагменты, найденные в выдаче (в порядке эталона)
    missed: tuple[str, ...]           # эталонные фрагменты, которых в выдаче нет
    relevant_ranks: tuple[int, ...]   # ранги (с 1) найденных фрагментов, совпавших хотя бы с одним эталоном
    considered: int                   # сколько найденных фрагментов учтено (после обрезки по k)

    @property
    def first_hit_rank(self) -> int | None:
        return self.relevant_ranks[0] if self.relevant_ranks else None


@dataclass(frozen=True)
class Signal:
    key: str                # SIGNAL_*
    metric: str | None      # из какой метрики взято значение
    value: float | None
    low: bool               # value строго меньше порога; None -> False


@dataclass(frozen=True)
class Diagnosis:
    verdict: str
    component: str
    low: tuple[str, ...]      # имена метрик с низким значением, в порядке recall, precision, faithfulness, relevancy
    missing: tuple[str, ...]  # ключи сигналов (SIGNAL_*), для которых нет значения
    action: str


@dataclass(frozen=True)
class RagSample:
    question: str
    answer: str
    contexts: tuple[str, ...]
    reference: str = ""
    reference_contexts: tuple[str, ...] = ()


@dataclass(frozen=True)
class BackendResult:
    scores: Mapping[str, float] = field(default_factory=dict)
    cost_rub: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    errors: Mapping[str, str] = field(default_factory=dict)  # метрика -> причина сбоя

    def __post_init__(self) -> None:
        object.__setattr__(self, "scores", MappingProxyType(dict(self.scores)))
        object.__setattr__(self, "errors", MappingProxyType(dict(self.errors)))


@dataclass(frozen=True)
class RagMetricsVersion:
    """Всё, от чего зависят значения метрик: прогоны с разными метками сравнивать нельзя."""

    backend: str                 # "ragas" | "judge" | ...
    backend_version: str         # версия библиотеки или рубрики судьи
    judge_model: str = ""
    embedding_model: str = ""    # нужна answer relevancy
    prompt_version: str = ""

    def label(self) -> str:
        parts = [f"{self.backend}@{self.backend_version}"]
        for key, value in (("judge", self.judge_model), ("emb", self.embedding_model), ("prompt", self.prompt_version)):
            if value:
                parts.append(f"{key}={value}")
        return "|".join(parts)

    def fingerprint(self) -> str:
        return hashlib.sha256(self.label().encode("utf-8")).hexdigest()[:12]


class RagBackend(Protocol):
    """Подменяемый бэкенд LLM-метрик: RAGAS, собственный судья, fake в тестах."""

    @property
    def version(self) -> RagMetricsVersion: ...

    def score(self, sample: RagSample, metrics: Sequence[str]) -> BackendResult: ...


class RagBackendError(RuntimeError):
    """Бэкенд не смог посчитать метрику; раннер запишет это в error кейса."""


class IncomparableRunsError(ValueError):
    """Прогоны посчитаны разными версиями метрик (или версия не записана)."""


# --------------------------------------------------------------------------
# Адаптеры бэкендов (готово, не менять)
# --------------------------------------------------------------------------


def estimate_calls(metrics: Sequence[str], n_contexts: int) -> int:
    """Грубая оценка числа вызовов LLM на один кейс. Порядок величины, не точный счётчик:
    реальное число зависит от версии библиотеки и длины ответа."""
    per_metric = {
        METRIC_FAITHFULNESS: 2,                 # выделить утверждения + проверить каждое
        METRIC_ANSWER_RELEVANCY: 1,             # сгенерировать вопросы по ответу (плюс эмбеддинги)
        METRIC_CONTEXT_PRECISION: max(n_contexts, 1),  # вердикт по каждому фрагменту
        METRIC_CONTEXT_RECALL: 1,               # сопоставить утверждения эталона с контекстом
    }
    return sum(per_metric.get(m, 0) for m in metrics)


class ReplayRetriever:
    """Отдаёт уже найденные фрагменты кейса: RagasEvaluator.run получает retriever с методом retrieve."""

    def __init__(self, sample: RagSample) -> None:
        self._sample = sample

    def retrieve(self, question: str, top_k: int = 5) -> list[dict[str, str]]:
        # top_k игнорируется: оценивается ровно то, что система нашла в прогоне
        return [{"id": f"ctx-{i}", "text": text} for i, text in enumerate(self._sample.contexts, start=1)]


class ReplayGenerator:
    """Отдаёт уже полученный ответ: генерация повторно не запускается."""

    def __init__(self, sample: RagSample) -> None:
        self._sample = sample

    def generate(self, question: str, contexts: Sequence[str]) -> str:
        return self._sample.answer


class RagasBackend:
    """Обёртка над RagasEvaluator курса 2 (app/evaluation/ragas_eval.py).

    evaluator_factory(records) -> объект с методом run(retriever, generator), возвращающий
    EvaluationReport. Курсовой RagasEvaluator считает все четыре метрики сразу, поэтому стоимость
    оценивается по четырём. Фактическую стоимость возьмите из счёта провайдера судьи.
    """

    def __init__(
        self,
        evaluator_factory: Callable[[list[GoldenRecord]], Any],
        *,
        version: RagMetricsVersion,
        price_per_call_rub: float = 0.0,
    ) -> None:
        if price_per_call_rub < 0:
            raise ValueError("price_per_call_rub must be >= 0")
        self._factory = evaluator_factory
        self._version = version
        self._price = price_per_call_rub

    @property
    def version(self) -> RagMetricsVersion:
        return self._version

    def score(self, sample: RagSample, metrics: Sequence[str]) -> BackendResult:
        metrics = tuple(metrics)
        record = GoldenRecord(
            question=sample.question,
            reference_answer=sample.reference,
            reference_contexts=list(sample.reference_contexts),
        )
        try:
            report = self._factory([record]).run(ReplayRetriever(sample), ReplayGenerator(sample))
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            return BackendResult(errors={m: message for m in metrics})
        scores: dict[str, float] = {}
        errors: dict[str, str] = {}
        for name in metrics:
            raw = getattr(report, name, None)
            try:
                value = float(raw)
            except (TypeError, ValueError):
                errors[name] = "metric missing in report"
                continue
            if not math.isfinite(value):
                errors[name] = "metric is NaN: judge returned no parsable answer"
                continue
            scores[name] = value
        cost = self._price * estimate_calls(LLM_METRICS, len(sample.contexts))
        return BackendResult(scores=scores, cost_rub=cost, errors=errors)


class JudgeBackend:
    """Адаптер к Judge из app/evaluation/judge.py (урок 3.2) и любому объекту с тем же интерфейсом.

    Критерии рубрики сопоставляются с метриками по имени: criteria_map {"имя критерия": "имя метрики"};
    по умолчанию критерий называется так же, как метрика. Метрика без критерия получает errors.
    """

    def __init__(
        self,
        judge: Any,
        *,
        criteria_map: Mapping[str, str] | None = None,
        price_fn: Callable[[int, int], float] | None = None,
    ) -> None:
        self._judge = judge
        self._map = dict(criteria_map or {})
        self._price_fn = price_fn

    @property
    def version(self) -> RagMetricsVersion:
        return RagMetricsVersion(backend="judge", backend_version=self._judge.version.label())

    def score(self, sample: RagSample, metrics: Sequence[str]) -> BackendResult:
        metrics = tuple(metrics)
        try:
            verdict = self._judge.evaluate(sample.question, sample.answer, sample.contexts, sample.reference)
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            return BackendResult(errors={m: message for m in metrics})
        cost = self._price_fn(verdict.input_tokens, verdict.output_tokens) if self._price_fn else 0.0
        if not verdict.ok:
            message = verdict.error_message()
            return BackendResult(
                cost_rub=cost, input_tokens=verdict.input_tokens, output_tokens=verdict.output_tokens,
                errors={m: message for m in metrics},
            )
        by_metric = {self._map.get(s.criterion, s.criterion): float(s.normalized) for s in verdict.scores}
        scores = {m: by_metric[m] for m in metrics if m in by_metric}
        errors = {m: "criterion is not in the judge rubric" for m in metrics if m not in by_metric}
        return BackendResult(
            scores=scores, cost_rub=cost, input_tokens=verdict.input_tokens,
            output_tokens=verdict.output_tokens, errors=errors,
        )


# --------------------------------------------------------------------------
# Фрагменты из результата прогона (готово, не менять)
# --------------------------------------------------------------------------


def chunks_from_result(result: CaseResult, key: str = CHUNKS_KEY) -> tuple[Chunk, ...]:
    out: list[Chunk] = []
    for item in result.metadata.get(key, ()):
        if isinstance(item, Chunk):
            out.append(item)
        elif isinstance(item, str):
            out.append(Chunk("", item))
        elif isinstance(item, Mapping):
            out.append(Chunk(str(item.get("id", "")), str(item.get("text", ""))))
        else:
            raise TypeError(f"unsupported chunk type: {type(item).__name__}")
    return tuple(out)


def retrieval_observed(result: CaseResult, key: str = CHUNKS_KEY) -> bool:
    """Система вообще сообщила, что нашла (пусть и пустой список). Нет ключа — retrieval не измерить."""
    return key in result.metadata


def build_sample(case: EvalCase, result: CaseResult, *, k: int | None = None) -> RagSample:
    if k is not None and k < 1:
        raise ValueError("k must be >= 1")
    chunks = chunks_from_result(result)
    if k is not None:
        chunks = chunks[:k]
    return RagSample(
        question=case.input,
        answer=result.output,
        contexts=tuple(c.text for c in chunks),
        reference=case.reference_answer,
        reference_contexts=tuple(case.reference_contexts),
    )


# ==========================================================================
# Упражнение 1: детерминированный recall/precision по эталонным фрагментам и диагноз
# ==========================================================================


def chunk_matches(reference: str, chunk: Chunk, *, mode: str = MATCH_EXACT) -> bool:
    # TODO: mode не из MATCH_MODES -> ValueError (проверять первым, даже для пустого reference)
    # TODO: пустой (после strip) reference -> False
    # TODO: непустой chunk.id (после strip) равен reference.strip() -> True в любом режиме
    # TODO: MATCH_EXACT: normalize_text(reference) == normalize_text(chunk.text)
    # TODO: MATCH_CONTAINS: normalize_text(reference) является подстрокой normalize_text(chunk.text)
    ...


def match_chunks(
    references: Sequence[str],
    chunks: Sequence[Chunk],
    *,
    k: int | None = None,
    mode: str = MATCH_EXACT,
) -> ChunkMatch | None:
    # TODO: mode не из MATCH_MODES -> ValueError; k не None и < 1 -> ValueError (даже если эталонов нет)
    # TODO: эталоны: strip, пустые выбросить, дубликаты (по normalize_text) убрать, порядок сохранить;
    #       эталонов не осталось -> вернуть None (recall не измерить, это не ноль)
    # TODO: considered = первые k найденных фрагментов (k=None -> все)
    # TODO: matched — эталоны, совпавшие (chunk_matches с mode) хотя бы с одним из considered;
    #       missed — остальные; оба кортежа в порядке эталонов
    # TODO: relevant_ranks — ранги с 1 тех фрагментов considered, что совпали хотя бы с одним эталоном
    # TODO: recall = len(matched) / число эталонов;
    #       precision = len(relevant_ranks) / len(considered), а если considered пуст — 0.0
    ...


def chunk_metrics(
    *,
    k: int | None = None,
    mode: str = MATCH_EXACT,
    thresholds: Mapping[str, float] = DEFAULT_THRESHOLDS,
) -> tuple[Metric, Metric]:
    # TODO: mode не из MATCH_MODES или k < 1 -> ValueError сразу при создании (а не на первом кейсе)
    # TODO: вернуть (recall_metric, precision_metric): Metric(RAG_SPECS[имя], fn)
    # TODO: fn(case, result): retrieval_observed(result) == False -> () (система не сообщила фрагменты);
    #       match = match_chunks(case.reference_contexts, chunks_from_result(result), k=k, mode=mode);
    #       match is None -> ()
    # TODO: recall: MetricScore(METRIC_CHUNK_RECALL, match.recall, passed, reason);
    #       passed = value >= thresholds[имя], а если порога для имени нет — None;
    #       reason = "missed {пропущено}/{всего эталонов}" при наличии пропусков, иначе ""
    # TODO: precision: MetricScore(METRIC_CHUNK_PRECISION, match.precision, passed)
    ...


def signals_from_scores(
    scores: Mapping[str, float | None], thresholds: Mapping[str, float] = DEFAULT_THRESHOLDS
) -> dict[str, Signal]:
    """Готово: из словаря метрик выбирает значение для каждого сигнала (детерминированное приоритетнее)."""
    out: dict[str, Signal] = {}
    for key, sources in _SIGNAL_SOURCES.items():
        chosen: Signal | None = None
        for metric in sources:
            value = scores.get(metric)
            if value is None or not math.isfinite(value):
                continue
            limit = thresholds.get(metric)
            chosen = Signal(key, metric, float(value), limit is not None and value < limit)
            break
        out[key] = chosen or Signal(key, None, None, False)
    return out


def diagnose(
    scores: Mapping[str, float | None], thresholds: Mapping[str, float] = DEFAULT_THRESHOLDS
) -> Diagnosis:
    # TODO: sig = signals_from_scores(scores, thresholds); recall, precision, faith, relevancy = сигналы
    # TODO: правила по порядку, срабатывает первое подходящее:
    #   1. recall.low                              -> VERDICT_RETRIEVAL_MISS
    #   2. recall.value или faith.value is None    -> VERDICT_INSUFFICIENT
    #   3. faith.low и precision.low               -> VERDICT_MIXED
    #   4. faith.low                               -> VERDICT_UNFAITHFUL
    #   5. precision.low                           -> VERDICT_RETRIEVAL_NOISE
    #   6. relevancy.low                           -> VERDICT_OFFTOPIC
    #   7. иначе                                   -> VERDICT_HEALTHY
    # TODO: Diagnosis(verdict, COMPONENT_BY_VERDICT[verdict],
    #       low = имена метрик (Signal.metric) сигналов с low=True в порядке recall, precision, faithfulness, relevancy,
    #       missing = ключи сигналов (Signal.key) без значения в том же порядке, action = ACTIONS[verdict])
    ...


def diagnose_run(run: EvalRun, thresholds: Mapping[str, float] = DEFAULT_THRESHOLDS) -> Diagnosis:
    # TODO: diagnose по средним метрикам прогона: run.summary().metric_means
    ...


def diagnosis_breakdown(
    run: EvalRun, thresholds: Mapping[str, float] = DEFAULT_THRESHOLDS
) -> dict[str, int]:
    # TODO: для каждого результата без error: diagnose({имя оценки: значение}, thresholds).verdict
    # TODO: вернуть словарь {вердикт: число кейсов}; порядок ключей: по убыванию числа, при равенстве — по имени вердикта
    # TODO: кейсы с error пропустить; пустой прогон -> {}
    ...


# ==========================================================================
# Упражнение 2: бэкенд -> метрики раннера, версия и стоимость, отчёт по срезам
# ==========================================================================

_CONTEXT_METRICS = (METRIC_FAITHFULNESS, METRIC_CONTEXT_PRECISION, METRIC_CONTEXT_RECALL)
_REFERENCE_METRICS = (METRIC_CONTEXT_PRECISION, METRIC_CONTEXT_RECALL)


@dataclass(frozen=True)
class CaseCost:
    cost_rub: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass(frozen=True)
class RagCostSummary:
    total_rub: float
    input_tokens: int
    output_tokens: int
    backend_calls: int          # сколько раз реально вызывали бэкенд (повторы из memo не считаются)
    per_case: Mapping[str, CaseCost]


class RagMetricSet:
    """Четыре LLM-метрики поверх одного бэкенда. Один вызов бэкенда на кейс, а не по вызову на метрику.

    Используйте новый экземпляр на каждый прогон: он запоминает ответы бэкенда и расходы.
    """

    def __init__(
        self,
        backend: RagBackend,
        *,
        metrics: Sequence[str] = LLM_METRICS,
        k: int | None = None,
        thresholds: Mapping[str, float] = DEFAULT_THRESHOLDS,
    ) -> None:
        names = tuple(metrics)
        if not names:
            raise ValueError("metrics must not be empty")
        if len(set(names)) != len(names):
            raise ValueError("metrics must be unique")
        unknown = [n for n in names if n not in LLM_METRICS]
        if unknown:
            raise ValueError(f"unknown metrics: {unknown}")
        if k is not None and k < 1:
            raise ValueError("k must be >= 1")
        self.backend = backend
        self.names = names
        self.k = k
        self.thresholds: Mapping[str, float] = MappingProxyType(dict(thresholds))
        self._memo: dict[tuple[RagSample, tuple[str, ...]], BackendResult] = {}
        self._records: list[tuple[str, BackendResult]] = []

    @property
    def version(self) -> RagMetricsVersion:
        return self.backend.version

    def requested(self, sample: RagSample) -> tuple[str, ...]:
        # TODO: из self.names оставить метрики, которые можно посчитать на этом sample (порядок self.names):
        #       метрики из _CONTEXT_METRICS — только если есть sample.contexts;
        #       метрики из _REFERENCE_METRICS — только если sample.reference не пуст (после strip)
        ...

    def evaluate(self, case: EvalCase, result: CaseResult) -> BackendResult | None:
        # TODO: sample = build_sample(case, result, k=self.k); requested = self.requested(sample);
        #       requested пуст -> None (бэкенд не вызывается)
        # TODO: ключ memo = (sample, requested); есть в self._memo -> вернуть сохранённое, не вызывая бэкенд
        # TODO: outcome = self.backend.score(sample, requested); исключение бэкенда не пробрасывать:
        #       BackendResult(errors={метрика: "<Тип>: <текст>"} для всех requested)
        # TODO: сохранить в self._memo и дописать (case.case_id, outcome) в self._records — в том числе при сбое
        ...

    def _passed(self, name: str, value: float) -> bool | None:
        return value >= self.thresholds[name] if name in self.thresholds else None

    def _score(self, name: str, case: EvalCase, result: CaseResult) -> "MetricScore | tuple[()]":
        # TODO: sample = build_sample(case, result, k=self.k)
        # TODO: метрика из _REFERENCE_METRICS, а эталонного ответа нет -> ()
        # TODO: метрика из _CONTEXT_METRICS, а sample.contexts пуст:
        #       context_recall при retrieval_observed(result) -> MetricScore(name, 0.0, self._passed(name, 0.0), "no contexts retrieved")
        #       без вызова бэкенда; остальные случаи -> ()
        # TODO: outcome = self.evaluate(case, result); None -> ()
        # TODO: name в outcome.errors -> RagBackendError(f"{name}: {причина}")
        # TODO: name нет в outcome.scores -> RagBackendError(f"{name}: backend returned no score")
        # TODO: значение не конечное или вне [0, 1] -> RagBackendError(f"{name}: score out of range: {value}")
        # TODO: MetricScore(name, value, self._passed(name, value))
        ...

    def metrics(self) -> list[Metric]:
        # TODO: по Metric на каждое имя из self.names в этом порядке: Metric(RAG_SPECS[name], fn),
        #       где fn(case, result) вызывает self._score(name, case, result). Осторожно с замыканием в цикле
        ...

    def cost_summary(self) -> RagCostSummary:
        # TODO: свернуть self._records в RagCostSummary: total_rub, input_tokens, output_tokens,
        #       backend_calls = число записей, per_case = {case_id: CaseCost(суммы по записям кейса)}
        ...


def register_rag_metrics(
    registry: MetricRegistry,
    metric_set: RagMetricSet | None = None,
    *,
    chunk_k: int | None = None,
    chunk_mode: str = MATCH_EXACT,
) -> list[str]:
    """Готово: регистрирует детерминированные метрики и (если передан) LLM-метрики; возвращает имена."""
    metrics = list(chunk_metrics(k=chunk_k, mode=chunk_mode))
    if metric_set is not None:
        metrics += metric_set.metrics()
    for metric in metrics:
        registry.register(metric)
    return [m.name for m in metrics]


def run_metrics_versions(run: EvalRun) -> frozenset[str]:
    """Готово: все метки версии метрик, записанные в результатах прогона."""
    return frozenset(
        str(r.metadata[META_VERSION]) for r in run.results if META_VERSION in r.metadata
    )


def run_cost_rub(run: EvalRun) -> float:
    """Готово: сколько стоила оценка прогона (сумма META_COST_RUB), без стоимости самой системы."""
    return sum(float(r.metadata.get(META_COST_RUB, 0.0)) for r in run.results)


def stamp_run(run: EvalRun, metric_set: RagMetricSet) -> EvalRun:
    # TODO: метка = metric_set.version.label(); расходы по кейсам — из metric_set.cost_summary().per_case
    # TODO: для результата, у которого есть расходы (кейс оценивался через бэкенд), вернуть копию
    #       (dataclasses.replace) с metadata = прежняя metadata + META_VERSION (метка), META_COST_RUB,
    #       META_INPUT_TOKENS, META_OUTPUT_TOKENS; остальные результаты вернуть как есть
    # TODO: вернуть новый EvalRun (dataclasses.replace(run, results=...)), порядок результатов сохранить; исходный run не менять
    ...


def assert_comparable(base: EvalRun, candidate: EvalRun) -> str:
    # TODO: для каждого из двух прогонов взять run_metrics_versions(run):
    #       пусто -> IncomparableRunsError (версия не записана; назовите прогон в сообщении: "base" / "candidate");
    #       больше одной метки -> IncomparableRunsError (прогон посчитан смешанными версиями)
    # TODO: метки прогонов различаются -> IncomparableRunsError (в тексте обе метки)
    # TODO: иначе вернуть общую метку
    ...


@dataclass(frozen=True)
class SliceDiagnosis:
    dimension: str
    value: str
    n: int
    reliable: bool
    metric_means: Mapping[str, float]
    diagnosis: Diagnosis


@dataclass(frozen=True)
class RagSliceReport:
    overall: SliceDiagnosis
    slices: tuple[SliceDiagnosis, ...]
    metrics_versions: tuple[str, ...] = ()
    cost_rub: float = 0.0
    min_cases: int = DEFAULT_MIN_CASES

    def get(self, dimension: str, value: str) -> SliceDiagnosis | None:
        for item in self.slices:
            if item.dimension == dimension and item.value == value:
                return item
        return None

    def problem_slices(self, *, include_unreliable: bool = False) -> list[SliceDiagnosis]:
        """Готово: срезы с диагнозом-проблемой; по умолчанию только те, где кейсов достаточно."""
        bad = [
            s for s in self.slices
            if s.diagnosis.verdict not in (VERDICT_HEALTHY, VERDICT_INSUFFICIENT)
            and (include_unreliable or s.reliable)
        ]
        return sorted(bad, key=lambda s: (-s.n, s.dimension, s.value))


def rag_slice_report(
    run: EvalRun,
    cases: Sequence[EvalCase],
    dimensions: Sequence[str] = (INTENT, RISK),
    *,
    min_cases: int = DEFAULT_MIN_CASES,
    thresholds: Mapping[str, float] = DEFAULT_THRESHOLDS,
) -> RagSliceReport:
    # TODO: report = slice_report(run, cases, dimensions, min_cases=min_cases)  # ошибки слайсера не гасить
    # TODO: для report.overall и каждого SliceStats каждого измерения (в порядке dimensions) собрать SliceDiagnosis:
    #       dimension, value, n, reliable (= stats.reliable), metric_means (= stats.metric_means),
    #       diagnosis = diagnose(stats.metric_means, thresholds)
    # TODO: RagSliceReport(overall, slices, metrics_versions=tuple(sorted(run_metrics_versions(run))),
    #       cost_rub=run_cost_rub(run), min_cases=min_cases)
    ...
