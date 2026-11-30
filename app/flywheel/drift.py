from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime, time
from typing import Any, Collection, Iterable, Mapping, Protocol, Sequence

import numpy as np

from app.evaluation.cases import EvalCase
from app.evaluation.datasets import EvalDataset, find_stale
from app.evaluation.slices import (
    INTENT,
    UNKNOWN_SLICE,
    CoverageMatrix,
    IntentPredictor,
    build_coverage_matrix,
    traffic_from_texts,
)
from app.flywheel.auto_labeling import Embedder

__all__ = [
    "PSI_STABLE",
    "PSI_SIGNIFICANT",
    "DEFAULT_EPSILON",
    "STATUS_STABLE",
    "STATUS_MODERATE",
    "STATUS_SIGNIFICANT",
    "COVER_OK",
    "COVER_THIN",
    "COVER_EMPTY",
    "REASON_SOURCE_CHANGED",
    "REASON_REVIEW_EXPIRED",
    "TASK_ADD_CASES",
    "TASK_REVIEW_REFERENCE",
    "TASK_REVIEW_LABELS",
    "LEVEL_OK",
    "LEVEL_WARNING",
    "LEVEL_CRITICAL",
    "normalize",
    "distribution",
    "PsiContribution",
    "PsiResult",
    "classify_psi",
    "psi",
    "jensen_shannon",
    "LabelDrift",
    "label_drift",
    "KMeansResult",
    "kmeans_cosine",
    "assign_to_centroids",
    "ClusterConfig",
    "ClusterCoverage",
    "cluster_coverage",
    "StalenessLike",
    "StaleReference",
    "stale_references",
    "DriftTask",
    "DriftConfig",
    "DEFAULT_CONFIG",
    "build_tasks",
    "overall_level",
    "DriftReport",
    "case_intents",
    "traffic_intents",
    "build_drift_report",
]

# Эмпирическое правило для PSI (не закон природы): < 0.1 — стабильно, 0.1–0.25 — умеренный сдвиг, > 0.25 — сильный.
PSI_STABLE = 0.1
PSI_SIGNIFICANT = 0.25
# Нижняя граница доли категории: пустая корзина иначе даёт ln(0).
DEFAULT_EPSILON = 1e-4

STATUS_STABLE = "stable"
STATUS_MODERATE = "moderate"
STATUS_SIGNIFICANT = "significant"

COVER_OK = "covered"
COVER_THIN = "thin"
COVER_EMPTY = "empty"

REASON_SOURCE_CHANGED = "source_changed"
REASON_REVIEW_EXPIRED = "review_expired"

TASK_ADD_CASES = "add_cases"
TASK_REVIEW_REFERENCE = "review_reference"
TASK_REVIEW_LABELS = "review_labels"
_TASK_ORDER = {TASK_ADD_CASES: 0, TASK_REVIEW_LABELS: 1, TASK_REVIEW_REFERENCE: 2}

LEVEL_OK = "ok"
LEVEL_WARNING = "warning"
LEVEL_CRITICAL = "critical"


# --------------------------------------------------------------------------
# Задание 1. PSI, расстояния между распределениями, дрейф меток, k-means
# --------------------------------------------------------------------------


def normalize(weights: Mapping[str, float]) -> dict[str, float]:
    # TODO: пустой словарь -> ValueError; ключи — непустые строки; вес — конечное число >= 0 (иначе ValueError);
    #       сумма весов <= 0 -> ValueError
    # TODO: вернуть НОВЫЙ словарь долей (вес / сумма) с теми же ключами; на вход можно подавать и доли, и счётчики
    ...


def distribution(labels: Iterable[str]) -> dict[str, float]:
    # TODO: посчитать доли каждой метки среди labels; пустой вход -> {}
    # TODO: ключи в порядке возрастания (sorted), доли в сумме 1.0
    ...


@dataclass(frozen=True)
class PsiContribution:
    category: str
    expected: float  # доля в базе после нижней границы epsilon
    actual: float    # доля в текущих данных после нижней границы epsilon
    value: float     # (actual - expected) * ln(actual / expected), всегда >= 0


@dataclass(frozen=True)
class PsiResult:
    value: float
    status: str
    contributions: tuple[PsiContribution, ...]  # по убыванию вклада, затем по названию

    def top(self, n: int = 3) -> tuple[PsiContribution, ...]:
        return self.contributions[:n]


def classify_psi(value: float, *, stable: float = PSI_STABLE, significant: float = PSI_SIGNIFICANT) -> str:
    # TODO: не (0 < stable < significant) -> ValueError; value < 0 или NaN -> ValueError
    # TODO: value < stable -> STATUS_STABLE; stable <= value <= significant -> STATUS_MODERATE; больше -> STATUS_SIGNIFICANT
    #       (граница 0.25 включается в «умеренный»)
    ...


def psi(
    expected: Mapping[str, float],
    actual: Mapping[str, float],
    *,
    epsilon: float = DEFAULT_EPSILON,
    stable: float = PSI_STABLE,
    significant: float = PSI_SIGNIFICANT,
) -> PsiResult:
    # TODO: epsilon вне (0, 1) -> ValueError; expected и actual привести через normalize (пустые -> ValueError)
    # TODO: категории — объединение ключей обоих распределений; отсутствующая категория = доля 0
    # TODO: нижняя граница: pe = max(доля_в_expected, epsilon), pa = max(доля_в_actual, epsilon)
    #       (после этого доли НЕ нормировать заново)
    # TODO: вклад категории = (pa - pe) * ln(pa / pe) — он всегда >= 0; PsiContribution(category, pe, pa, вклад)
    # TODO: contributions отсортировать по убыванию вклада, при равенстве — по названию; value = сумма вкладов;
    #       status = classify_psi(value, stable=stable, significant=significant); вернуть PsiResult
    ...


def jensen_shannon(p: Mapping[str, float], q: Mapping[str, float]) -> float:
    # TODO: p и q через normalize; m = (p + q) / 2 по каждой категории из объединения
    # TODO: JSD = 0.5 * KL(p || m) + 0.5 * KL(q || m) с логарифмом по основанию 2 (значение в [0, 1]);
    #       слагаемые с нулевой долей пропускать; результат обрезать до [0, 1] (ошибки округления)
    ...


@dataclass(frozen=True)
class LabelDrift:
    n_compared: int
    n_flipped: int
    flip_rate: float
    pass_rate_before: float
    pass_rate_after: float
    flipped_ids: tuple[str, ...]
    missing_ids: tuple[str, ...]
    drifted: bool


def label_drift(
    before: Mapping[str, str],
    after: Mapping[str, str],
    *,
    max_flip_rate: float = 0.1,
    pass_verdict: str = "pass",
) -> LabelDrift:
    # TODO: max_flip_rate вне [0, 1) -> ValueError
    # TODO: сравнивать только case_id, которые есть в обоих словарях; таких нет -> ValueError
    # TODO: flipped_ids — case_id (по возрастанию), чей вердикт изменился; flip_rate = n_flipped / n_compared
    # TODO: pass_rate_before/after — доля вердиктов == pass_verdict среди общих case_id
    # TODO: missing_ids — отсортированная симметрическая разность ключей; drifted = flip_rate > max_flip_rate (строго)
    ...


@dataclass(frozen=True, eq=False)
class KMeansResult:
    centroids: np.ndarray  # (k, d), строки единичной длины
    labels: np.ndarray     # (n,), номер кластера каждой точки


def _unit_rows(vectors: np.ndarray) -> np.ndarray:
    x = np.asarray(vectors, dtype=float)
    if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] == 0:
        raise ValueError("vectors должен быть непустой матрицей (n, d)")
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.all(np.isfinite(x)) or np.any(norms == 0):
        raise ValueError("векторы должны быть конечными и ненулевыми")
    return x / norms


def assign_to_centroids(vectors: np.ndarray, centroids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # TODO: привести векторы и центроиды к единичной длине (_unit_rows); размерности не совпадают -> ValueError
    # TODO: косинус = x @ c.T; для каждой точки вернуть (индекс ближайшего центроида, косинус с ним);
    #       при равенстве выигрывает меньший индекс (np.argmax)
    ...


def kmeans_cosine(vectors: np.ndarray, k: int, *, max_iter: int = 50) -> KMeansResult:
    # TODO: k < 1 или max_iter < 1 -> ValueError; векторы привести к единичной длине (_unit_rows); k = min(k, n)
    # TODO: детерминированная инициализация farthest-first: первый центр — строка 0; каждый следующий — точка с
    #       наименьшим максимальным косинусом к уже выбранным центрам (np.argmin, при равенстве — меньший индекс)
    # TODO: цикл до max_iter: назначить точки ближайшему центроиду (argmax косинуса); пересчитать центроид как
    #       нормированное среднее его точек (пустой кластер сохраняет прежний центроид); стоп, когда метки не меняются
    # TODO: вернуть KMeansResult(centroids (k, d) единичной длины, labels (n,))
    ...


# --------------------------------------------------------------------------
# Задание 2. Кластеры без покрытия, устаревшие эталоны, задачи и отчёт
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ClusterConfig:
    k: int = 8
    min_similarity: float = 0.6   # кейс «закрывает» кластер, только если косинус с центроидом не ниже
    thin_ratio: float = 0.25      # доля кейсов / доля трафика ниже этого — кластер «тонкий»
    min_traffic_share: float = 0.02  # меньшие кластеры не считаются проблемой
    n_examples: int = 3
    max_iter: int = 50

    def __post_init__(self) -> None:
        if self.k < 1 or self.n_examples < 0 or self.max_iter < 1:
            raise ValueError("k >= 1, n_examples >= 0, max_iter >= 1")
        if not -1.0 <= self.min_similarity <= 1.0:
            raise ValueError("min_similarity должен быть в [-1, 1]")
        if not 0 < self.thin_ratio <= 1:
            raise ValueError("thin_ratio должен быть в (0, 1]")
        if not 0 <= self.min_traffic_share < 1:
            raise ValueError("min_traffic_share должен быть в [0, 1)")


@dataclass(frozen=True)
class ClusterCoverage:
    cluster_id: int
    size: int                 # запросов трафика в кластере
    traffic_share: float
    cases: int                # кейсов набора, закрывающих кластер
    case_share: float         # cases / все кейсы набора
    status: str               # COVER_OK / COVER_THIN / COVER_EMPTY
    examples: tuple[str, ...]  # самые «центральные» запросы кластера

    @property
    def uncovered(self) -> bool:
        return self.status != COVER_OK


def _embed(embedder: Embedder, texts: Sequence[str]) -> np.ndarray:
    vectors = np.asarray(embedder.embed(list(texts)), dtype=float)
    if vectors.ndim != 2 or vectors.shape[0] != len(texts):
        raise ValueError("embedder должен вернуть матрицу (len(texts), d)")
    return vectors


def cluster_coverage(
    traffic_texts: Sequence[str],
    case_texts: Sequence[str],
    embedder: Embedder,
    config: ClusterConfig | None = None,
) -> tuple[ClusterCoverage, ...]:
    # TODO: cfg = config or ClusterConfig(); пустой traffic_texts -> ()
    # TODO: эмбеддинги трафика (_embed) -> kmeans_cosine(vectors, cfg.k, max_iter=cfg.max_iter)
    # TODO: эмбеддинги case_texts (если они есть) отнести к ближайшему центроиду (assign_to_centroids); кейс «закрывает»
    #       кластер, только если косинус >= cfg.min_similarity — иначе он не считается ни в одном кластере
    # TODO: для каждого непустого кластера: traffic_share = size / len(traffic_texts); cases — закрывающие кейсы;
    #       case_share = cases / len(case_texts) (все кейсы набора; нет кейсов -> 0.0)
    # TODO: status: traffic_share < cfg.min_traffic_share -> COVER_OK (малый кластер не проблема); иначе cases == 0 ->
    #       COVER_EMPTY; иначе case_share / traffic_share < cfg.thin_ratio -> COVER_THIN; иначе COVER_OK
    # TODO: examples — до cfg.n_examples запросов трафика с наибольшим косинусом к центроиду (стабильная сортировка)
    # TODO: вернуть кластеры по возрастанию cluster_id; пустые кластеры (без запросов) пропустить
    ...


class StalenessLike(Protocol):
    """StalenessDetector курса 2 подходит структурно: get_stale_documents(documents, index_last_updated)
    -> список объектов с .doc_id и .staleness_seconds."""

    def get_stale_documents(self, documents: list[dict], index_last_updated: datetime) -> Sequence[Any]: ...


@dataclass(frozen=True)
class StaleReference:
    case_id: str
    reasons: tuple[str, ...]            # REASON_SOURCE_CHANGED и/или REASON_REVIEW_EXPIRED
    doc_ids: tuple[str, ...] = ()       # документы, изменившиеся после пересмотра кейса
    staleness_seconds: float = 0.0      # максимальное отставание среди этих документов
    reviewed_at: str = ""


def _reviewed_at(case: EvalCase) -> datetime | None:
    raw = case.metadata.get("reviewed_at")
    if not isinstance(raw, str):
        return None
    try:
        return datetime.combine(date.fromisoformat(raw[:10]), time.min)
    except ValueError:
        return None


def stale_references(
    dataset: EvalDataset,
    doc_modified: Mapping[str, datetime] | None,
    detector: StalenessLike | None,
    *,
    today: date,
    max_age_days: int | None = None,
) -> list[StaleReference]:
    # TODO: max_age_days is not None -> истёкшие по возрасту = set(find_stale(dataset, today=today, max_age_days=max_age_days))
    # TODO: для каждого кейса: reviewed = _reviewed_at(case); doc_ids = metadata["doc_ids"] (список/кортеж строк),
    #       оставить только те, что есть в doc_modified (неизвестные документы не проверяются)
    # TODO: если есть reviewed, документы, detector и doc_modified — вызвать ОДИН раз на кейс
    #       detector.get_stale_documents([{"id": d, "last_modified": doc_modified[d]}, ...], reviewed);
    #       непустой ответ -> причина REASON_SOURCE_CHANGED, doc_ids (по возрастанию) и максимальный staleness_seconds
    # TODO: кейс из «истёкших» -> причина REASON_REVIEW_EXPIRED (после REASON_SOURCE_CHANGED, если причин две)
    # TODO: StaleReference(case_id, reasons, doc_ids, staleness_seconds, reviewed_at[:10] или "") для кейсов хотя бы
    #       с одной причиной; результат по возрастанию case_id; detector=None или doc_modified=None — только возраст
    ...


@dataclass(frozen=True)
class DriftTask:
    task_id: str
    kind: str
    target: str            # "cluster:3", "cell:refund/high", "case:inc-77", "labels"
    priority: float        # доля трафика, которую затрагивает задача (для остальных — 0.0)
    needed: int = 0        # сколько кейсов добавить / пересмотреть
    examples: tuple[str, ...] = ()
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "kind": self.kind,
            "target": self.target,
            "priority": round(self.priority, 6),
            "needed": self.needed,
            "examples": list(self.examples),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class DriftConfig:
    epsilon: float = DEFAULT_EPSILON
    psi_stable: float = PSI_STABLE
    psi_significant: float = PSI_SIGNIFICANT
    cluster: ClusterConfig = ClusterConfig()
    min_cases_per_cluster: int = 20
    max_age_days: int | None = 180
    max_flip_rate: float = 0.1
    uncovered_warning: float = 0.10
    uncovered_critical: float = 0.25

    def __post_init__(self) -> None:
        if self.min_cases_per_cluster < 1:
            raise ValueError("min_cases_per_cluster должен быть >= 1")
        if not 0 < self.uncovered_warning <= self.uncovered_critical <= 1:
            raise ValueError("нужно 0 < uncovered_warning <= uncovered_critical <= 1")


DEFAULT_CONFIG = DriftConfig()


def build_tasks(
    clusters: Sequence[ClusterCoverage],
    matrix: CoverageMatrix,
    stale: Sequence[StaleReference],
    labels: LabelDrift | None,
    *,
    min_cases_per_cluster: int = 20,
    existing_task_ids: Collection[str] = (),
) -> list[DriftTask]:
    # TODO: min_cases_per_cluster < 1 -> ValueError
    # TODO: для каждого непокрытого кластера (c.uncovered): DriftTask(f"drift-cluster-{id}", TASK_ADD_CASES,
    #       f"cluster:{id}", priority=traffic_share, needed=max(min_cases_per_cluster - cases, 1),
    #       examples=c.examples, reason=...)
    # TODO: для каждой ячейки matrix.undercovered(): task_id f"drift-cell-{intent}-{risk}", target f"cell:{intent}/{risk}",
    #       priority=traffic_share, needed=deficit
    # TODO: для каждого StaleReference: task_id f"drift-reference-{case_id}", TASK_REVIEW_REFERENCE, target f"case:{case_id}",
    #       priority=0.0, needed=1, examples=doc_ids, reason=", ".join(reasons)
    # TODO: если labels не None и labels.drifted: task_id "drift-labels", TASK_REVIEW_LABELS, target "labels",
    #       priority=flip_rate, needed=n_flipped, examples=первые 5 flipped_ids
    # TODO: пропустить задачи, чей task_id есть в existing_task_ids (недельный запуск не должен плодить дубли)
    # TODO: сортировка: priority по убыванию, затем порядок видов (_TASK_ORDER), затем task_id
    ...


def overall_level(
    intent_psi: PsiResult,
    uncovered_cluster_share: float,
    *,
    has_stale: bool = False,
    labels_drifted: bool = False,
    config: DriftConfig = DEFAULT_CONFIG,
) -> str:
    # TODO: LEVEL_CRITICAL, если intent_psi.status == STATUS_SIGNIFICANT или uncovered_cluster_share >= config.uncovered_critical
    # TODO: иначе LEVEL_WARNING, если PSI «умеренный», или доля >= config.uncovered_warning, или has_stale, или labels_drifted
    # TODO: иначе LEVEL_OK
    ...


def case_intents(dataset: EvalDataset) -> dict[str, float]:
    return distribution(c.slices.get(INTENT, UNKNOWN_SLICE) for c in dataset)


def traffic_intents(traffic: Mapping[tuple[str, str], float]) -> dict[str, float]:
    out: dict[str, float] = {}
    for (intent, _risk), share in traffic.items():
        out[intent] = out.get(intent, 0.0) + share
    return dict(sorted(out.items()))


@dataclass(frozen=True)
class DriftReport:
    as_of: str
    window_days: int
    n_traffic: int
    dataset_version: str
    n_cases: int
    intent_psi: PsiResult
    js_divergence: float
    new_intents: tuple[tuple[str, float], ...]   # intent из трафика без единого кейса, доля трафика
    coverage: CoverageMatrix
    clusters: tuple[ClusterCoverage, ...]
    stale: tuple[StaleReference, ...]
    label_drift: LabelDrift | None
    tasks: tuple[DriftTask, ...]
    level: str

    @property
    def uncovered_clusters(self) -> tuple[ClusterCoverage, ...]:
        return tuple(c for c in self.clusters if c.uncovered)

    @property
    def uncovered_cluster_share(self) -> float:
        return sum(c.traffic_share for c in self.clusters if c.uncovered)

    def to_dict(self) -> dict[str, Any]:
        ld = self.label_drift
        return {
            "as_of": self.as_of,
            "window_days": self.window_days,
            "n_traffic": self.n_traffic,
            "dataset_version": self.dataset_version,
            "n_cases": self.n_cases,
            "level": self.level,
            "query_drift": {
                "psi": round(self.intent_psi.value, 6),
                "status": self.intent_psi.status,
                "js_divergence": round(self.js_divergence, 6),
                "top_contributors": [
                    {"intent": c.category, "expected": c.expected, "actual": c.actual, "value": round(c.value, 6)}
                    for c in self.intent_psi.top()
                ],
                "new_intents": [{"intent": i, "traffic_share": round(s, 6)} for i, s in self.new_intents],
            },
            "coverage": {
                "uncovered_traffic_share": round(self.coverage.uncovered_traffic_share, 6),
                "empty_traffic_share": round(self.coverage.empty_traffic_share, 6),
                "undercovered_cells": [
                    {
                        "intent": c.intent,
                        "risk": c.risk,
                        "cases": c.cases,
                        "required": c.required,
                        "traffic_share": round(c.traffic_share, 6),
                    }
                    for c in self.coverage.undercovered()
                ],
            },
            "clusters": [
                {
                    "cluster_id": c.cluster_id,
                    "status": c.status,
                    "size": c.size,
                    "traffic_share": round(c.traffic_share, 6),
                    "cases": c.cases,
                    "examples": list(c.examples),
                }
                for c in self.clusters
            ],
            "uncovered_cluster_share": round(self.uncovered_cluster_share, 6),
            "stale_references": [
                {
                    "case_id": s.case_id,
                    "reasons": list(s.reasons),
                    "doc_ids": list(s.doc_ids),
                    "staleness_seconds": s.staleness_seconds,
                    "reviewed_at": s.reviewed_at,
                }
                for s in self.stale
            ],
            "label_drift": None
            if ld is None
            else {
                "drifted": ld.drifted,
                "flip_rate": round(ld.flip_rate, 6),
                "n_compared": ld.n_compared,
                "pass_rate_before": round(ld.pass_rate_before, 6),
                "pass_rate_after": round(ld.pass_rate_after, 6),
                "flipped_ids": list(ld.flipped_ids),
            },
            "tasks": [t.to_dict() for t in self.tasks],
        }


def build_drift_report(
    dataset: EvalDataset,
    traffic_texts: Sequence[str],
    *,
    classifier: IntentPredictor,
    embedder: Embedder,
    today: date,
    window_days: int,
    config: DriftConfig = DEFAULT_CONFIG,
    risk_by_intent: Mapping[str, str] | None = None,
    doc_modified: Mapping[str, datetime] | None = None,
    detector: StalenessLike | None = None,
    verdicts_before: Mapping[str, str] | None = None,
    verdicts_after: Mapping[str, str] | None = None,
    existing_task_ids: Collection[str] = (),
) -> DriftReport:
    # TODO: window_days < 1, пустой traffic_texts или пустой dataset -> ValueError
    # TODO: traffic = traffic_from_texts(traffic_texts, classifier, risk_by_intent=risk_by_intent)
    # TODO: PSI: psi(case_intents(dataset), traffic_intents(traffic), epsilon=config.epsilon,
    #       stable=config.psi_stable, significant=config.psi_significant); js_divergence = jensen_shannon(тех же двух)
    # TODO: new_intents — intent-ы трафика, которых нет среди intent-ов набора: пары (intent, доля),
    #       по убыванию доли, затем по названию
    # TODO: matrix = build_coverage_matrix(list(dataset), traffic) — матрица покрытия из урока 2.2 (НЕ пересчитывать самим)
    # TODO: clusters = cluster_coverage(traffic_texts, [case.input для кейсов], embedder, config.cluster)
    # TODO: stale = stale_references(dataset, doc_modified, detector, today=today, max_age_days=config.max_age_days)
    # TODO: если переданы оба словаря вердиктов — label_drift(before, after, max_flip_rate=config.max_flip_rate), иначе None
    # TODO: tasks = build_tasks(clusters, matrix, stale, drift, min_cases_per_cluster=config.min_cases_per_cluster,
    #       existing_task_ids=existing_task_ids)
    # TODO: level = overall_level(psi, доля трафика в непокрытых кластерах, has_stale=bool(stale),
    #       labels_drifted=..., config=config)
    # TODO: собрать DriftReport: as_of = today.isoformat(), n_traffic = len(traffic_texts), dataset_version = dataset.version,
    #       n_cases = len(dataset), tasks и stale — кортежами
    ...
