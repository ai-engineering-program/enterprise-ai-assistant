from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass
from typing import Mapping, Protocol, Sequence

import numpy as np

from app.flywheel.llm_labeling import SOURCE_EXPERT, EnsembleLabel, LabelRecord, LabelStore
from app.hitl.review_queue import DuplicateItemError, ReviewItem, ReviewQueue, ReviewResult

__all__ = [
    "ROUTE_RULE",
    "ROUTE_AUTO",
    "ROUTE_EXPERT",
    "ROUTES",
    "REASON_NO_LABEL",
    "REASON_TIED",
    "REASON_LOW_CONFIDENCE",
    "REASON_DISAGREEMENT",
    "ORIGIN_SELECTION",
    "ORIGIN_AUDIT",
    "AUDIT_PASS",
    "AUDIT_FAIL",
    "AUDIT_INCONCLUSIVE",
    "LabelRule",
    "RuleHit",
    "apply_rules",
    "CascadeConfig",
    "uncertainty_score",
    "route_ensemble",
    "EnsembleLike",
    "CascadeDecision",
    "Cascade",
    "RouteSummary",
    "route_summary",
    "budget_weeks",
    "Embedder",
    "Candidate",
    "candidates_from_decisions",
    "Selected",
    "Selection",
    "select_for_experts",
    "split_budget",
    "audit_sample_size",
    "wilson_interval",
    "sample_for_audit",
    "AuditEstimate",
    "estimate_auto_accuracy",
    "audit_verdict",
    "to_review_item",
    "SubmitReport",
    "submit_to_experts",
    "expert_records",
    "store_expert_records",
]

ROUTE_RULE = "rule"        # метку дало правило, LLM не вызывалась
ROUTE_AUTO = "auto"        # метку принял каскад по ансамблю LLM
ROUTE_EXPERT = "expert"    # пример нужно показать эксперту
ROUTES = (ROUTE_RULE, ROUTE_AUTO, ROUTE_EXPERT)

REASON_NO_LABEL = "no_label"
REASON_TIED = "tied"
REASON_LOW_CONFIDENCE = "low_confidence"
REASON_DISAGREEMENT = "disagreement"

ORIGIN_SELECTION = "selection"  # пример отобран active learning
ORIGIN_AUDIT = "audit"          # пример взят в выборочный аудит авто-меток

AUDIT_PASS = "pass"
AUDIT_FAIL = "fail"
AUDIT_INCONCLUSIVE = "inconclusive"


# --------------------------------------------------------------------------
# Задание 1. Правила и каскад
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class LabelRule:
    """Готово: правило «регулярное выражение -> класс»."""

    name: str
    pattern: str
    label: str
    confidence: float = 0.95

    def __post_init__(self) -> None:
        if not self.name or not self.label:
            raise ValueError("LabelRule: name и label не могут быть пустыми")
        if not 0.0 < self.confidence <= 1.0:
            raise ValueError("LabelRule.confidence должна быть в диапазоне (0, 1]")
        try:
            re.compile(self.pattern)
        except re.error as exc:
            raise ValueError(f"LabelRule {self.name!r}: некорректный шаблон: {exc}") from exc

    def matches(self, text: str) -> bool:
        return re.search(self.pattern, text, re.IGNORECASE) is not None


@dataclass(frozen=True)
class RuleHit:
    rule: str
    label: str
    confidence: float


def apply_rules(rules: Sequence[LabelRule], text: str) -> RuleHit | None:
    # TODO: найти все правила, которые сработали на text (LabelRule.matches).
    #       Никто не сработал -> None.
    #       Сработавшие правила дают РАЗНЫЕ классы -> None (конфликт: правило не угадывает,
    #       пример пойдёт в LLM).
    #       Иначе -> RuleHit по ПЕРВОМУ сработавшему правилу (в порядке rules):
    #       его name, label и confidence.
    ...


@dataclass(frozen=True)
class CascadeConfig:
    """Готово: пороги маршрутизации."""

    auto_confidence: float = 0.75  # ниже — к эксперту
    min_agreement: float = 0.6     # доля разметчиков ансамбля за победителя; ниже — к эксперту
    confidence_weight: float = 0.5  # вес (1 - confidence) в оценке неопределённости

    def __post_init__(self) -> None:
        for name in ("auto_confidence", "min_agreement", "confidence_weight"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"CascadeConfig.{name} должен быть в диапазоне [0, 1]")


def uncertainty_score(label: EnsembleLabel, *, confidence_weight: float = 0.5) -> float:
    # TODO: confidence_weight вне [0, 1] -> ValueError.
    #       label.label is None -> 1.0 (максимальная неопределённость).
    #       Иначе w * (1 - confidence) + (1 - w) * disagreement, где w = confidence_weight;
    #       результат ограничить диапазоном [0, 1].
    ...


def route_ensemble(label: EnsembleLabel, config: CascadeConfig) -> tuple[str, tuple[str, ...]]:
    # TODO: вернуть (маршрут, причины).
    #       label.label is None -> (ROUTE_EXPERT, (REASON_NO_LABEL,)) и больше причин нет.
    #       Иначе причины собираются в таком порядке:
    #         REASON_TIED            — label.tied;
    #         REASON_LOW_CONFIDENCE  — label.confidence < config.auto_confidence;
    #         REASON_DISAGREEMENT    — label.agreement < config.min_agreement.
    #       Причин нет -> (ROUTE_AUTO, ()), иначе (ROUTE_EXPERT, причины).
    #       Значение РОВНО на пороге проходит (порог — «не ниже»).
    ...


class EnsembleLike(Protocol):
    """Готово: подходит EnsembleLabeler из llm_labeling.py и любой fake в тестах."""

    def label(self, item_id: str, text: str) -> EnsembleLabel: ...


@dataclass(frozen=True)
class CascadeDecision:
    """Готово: итог каскада по одному примеру.

    label — метка правила или ансамбля; для маршрута expert это только предложение
    (None, если ансамбль не смог разметить), а не результат.
    """

    item_id: str
    text: str
    route: str
    label: str | None
    confidence: float
    uncertainty: float
    reasons: tuple[str, ...] = ()
    rule: str = ""
    ensemble: EnsembleLabel | None = None


class Cascade:
    def __init__(
        self,
        rules: Sequence[LabelRule],
        labeler: EnsembleLike,
        config: CascadeConfig | None = None,
    ) -> None:
        self.rules = tuple(rules)
        self.labeler = labeler
        self.config = config or CascadeConfig()

    def decide(self, item_id: str, text: str) -> CascadeDecision:
        # TODO: 1) apply_rules(self.rules, text); есть RuleHit -> CascadeDecision с
        #          route=ROUTE_RULE, label и confidence из правила, uncertainty = 1 - confidence,
        #          rule = имя правила, ensemble=None. Ансамбль при этом НЕ вызывается (экономия).
        #       2) иначе ровно один вызов self.labeler.label(item_id, text);
        #          route и reasons — из route_ensemble(ensemble, self.config);
        #          label и confidence — из ансамбля; uncertainty — uncertainty_score с
        #          confidence_weight из конфигурации; ensemble сохраняется в решении.
        ...

    def run(self, items: Sequence[tuple[str, str]]) -> list[CascadeDecision]:
        """Готово: items — пары (item_id, text); порядок результата совпадает с порядком входа."""
        return [self.decide(item_id, text) for item_id, text in items]


@dataclass(frozen=True)
class RouteSummary:
    total: int
    by_route: Mapping[str, int]

    @property
    def expert_share(self) -> float:
        return self.by_route.get(ROUTE_EXPERT, 0) / self.total if self.total else 0.0

    @property
    def llm_calls(self) -> int:
        """Сколько примеров дошло до ансамбля (правила LLM не вызывают)."""
        return self.total - self.by_route.get(ROUTE_RULE, 0)


def route_summary(decisions: Sequence[CascadeDecision]) -> RouteSummary:
    """Готово: сколько примеров ушло по каждому маршруту."""
    counts = {route: 0 for route in ROUTES}
    for decision in decisions:
        counts[decision.route] += 1
    return RouteSummary(len(decisions), counts)


def budget_weeks(budget: int, experts_per_week: int) -> float:
    """Готово: на сколько недель хватит бюджета при заданной нагрузке на экспертов."""
    if experts_per_week <= 0:
        return math.inf
    return budget / experts_per_week


# --------------------------------------------------------------------------
# Задание 1. Отбор для экспертов: неопределённость + разнообразие
# --------------------------------------------------------------------------


class Embedder(Protocol):
    """Готово: эмбеддер инъектируется; в тестах — словарь «текст -> вектор»."""

    def embed(self, texts: Sequence[str]) -> np.ndarray: ...


@dataclass(frozen=True, eq=False)
class Candidate:
    """Готово: кандидат на экспертную разметку."""

    item_id: str
    uncertainty: float
    vector: np.ndarray

    def __post_init__(self) -> None:
        if not self.item_id:
            raise ValueError("Candidate.item_id не может быть пустым")
        if not 0.0 <= self.uncertainty <= 1.0:
            raise ValueError("Candidate.uncertainty должна быть в диапазоне [0, 1]")
        if self.vector.ndim != 1 or self.vector.size == 0:
            raise ValueError("Candidate.vector должен быть непустым одномерным массивом")


def candidates_from_decisions(decisions: Sequence[CascadeDecision], embedder: Embedder) -> list[Candidate]:
    """Готово: кандидаты — решения с маршрутом expert; тексты эмбеддятся одним пакетом."""
    pool = [d for d in decisions if d.route == ROUTE_EXPERT]
    if not pool:
        return []
    vectors = np.asarray(embedder.embed([d.text for d in pool]), dtype=float)
    if vectors.ndim != 2 or vectors.shape[0] != len(pool):
        raise ValueError("embedder.embed вернул массив неверной формы: ожидается (число текстов, размерность)")
    return [Candidate(d.item_id, d.uncertainty, vectors[i]) for i, d in enumerate(pool)]


@dataclass(frozen=True)
class Selected:
    item_id: str
    uncertainty: float
    novelty: float                # расстояние до ближайшего уже выбранного на момент выбора (первый — 1.0)
    score: float
    represents: tuple[str, ...] = ()  # почти дубликаты, отброшенные в его пользу


@dataclass(frozen=True)
class Selection:
    selected: tuple[Selected, ...]
    duplicates: Mapping[str, str]  # id почти дубликата -> id выбранного примера
    leftover: tuple[str, ...]      # не выбраны из-за бюджета (отсортированы)

    @property
    def selected_ids(self) -> tuple[str, ...]:
        return tuple(s.item_id for s in self.selected)


def select_for_experts(
    candidates: Sequence[Candidate],
    budget: int,
    *,
    diversity_weight: float = 0.5,
    duplicate_distance: float = 0.05,
) -> Selection:
    # TODO: жадный отбор «неопределённость + разнообразие» (вариант k-center greedy).
    #       Проверки (ValueError): budget < 0; diversity_weight вне [0, 1]; duplicate_distance < 0;
    #       повторяющийся item_id; нулевой вектор.  Пустой список или budget == 0 ->
    #       Selection((), {}, все id отсортированы).
    #       Векторы нормируются (L2); расстояние — косинусное: d = 1 - cos.
    #       Цикл, пока выбрано меньше budget и остались кандидаты:
    #         novelty кандидата = min(1, расстояние до ближайшего уже выбранного),
    #                 для самого первого выбора novelty = 1.0 у всех;
    #         score = (1 - w) * uncertainty + w * novelty, где w = diversity_weight;
    #         выбрать кандидата с максимальным score (score сравнивать после round(..., 12));
    #         при равенстве — большая uncertainty, затем меньший item_id;
    #         после выбора каждый оставшийся кандидат с расстоянием до выбранного
    #         СТРОГО меньше duplicate_distance — почти дубликат: исключается из дальнейшего отбора
    #         и записывается в duplicates[id] = id выбранного.
    #       Selected: item_id, uncertainty, novelty и score на момент выбора,
    #       represents — отсортированные id его дубликатов.
    #       leftover — отсортированные id тех, кто не выбран и не дубликат (бюджет закончился).
    #       Обратите внимание: бюджет НЕ тратится на дубликаты — если уникальных примеров
    #       меньше budget, выбрано будет меньше.
    ...


def split_budget(total: int, audit_fraction: float) -> tuple[int, int]:
    # TODO: total < 0 или audit_fraction вне [0, 1] -> ValueError.
    #       audit = floor(total * audit_fraction + 0.5) (округление «half up»);
    #       вернуть (total - audit, audit): сколько на отбор active learning и сколько на аудит.
    ...


# --------------------------------------------------------------------------
# Задание 2. Аудит авто-меток
# --------------------------------------------------------------------------


def audit_sample_size(margin: float, *, z: float = 1.96, expected: float = 0.5) -> int:
    # TODO: margin вне (0, 1) или expected вне [0, 1] -> ValueError.
    #       Размер выборки для оценки доли с полушириной интервала margin:
    #       ceil(z^2 * expected * (1 - expected) / margin^2).
    ...


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    # TODO: n < 0, successes < 0 или successes > n -> ValueError; n == 0 -> (0.0, 1.0).
    #       Иначе интервал Уилсона: p = successes / n,
    #       центр = (p + z^2 / (2n)) / (1 + z^2 / n),
    #       полуширина = z * sqrt(p(1-p)/n + z^2 / (4n^2)) / (1 + z^2 / n);
    #       границы центр -/+ полуширина, обрезанные до [0, 1].
    ...


def sample_for_audit(decisions: Sequence[CascadeDecision], n: int, rng: random.Random) -> list[str]:
    # TODO: n < 0 -> ValueError.
    #       Аудируются авто-метки: решения с маршрутом ROUTE_AUTO или ROUTE_RULE и label не None.
    #       n >= размера пула -> все id пула, отсортированные.
    #       Иначе стратифицированная выборка по классу метки, пропорциональная размеру страты:
    #       квота класса = n * размер_страты // размер_пула (целочисленно), остаток (n - сумма квот)
    #       раздаётся по одному классам с наибольшим остатком n * размер % размер_пула
    #       (при равенстве — по алфавиту).
    #       Внутри страты: rng.sample(sorted(ids), квота); страты обходятся по алфавиту класса.
    #       Результат — отсортированный список id. Один и тот же seed даёт ту же выборку.
    ...


@dataclass(frozen=True)
class AuditEstimate:
    n: int
    correct: int
    accuracy: float
    low: float
    high: float
    z: float = 1.96


def estimate_auto_accuracy(
    auto_labels: Mapping[str, str],
    expert_labels: Mapping[str, str],
    *,
    z: float = 1.96,
) -> AuditEstimate:
    # TODO: учитываются только item_id, которые есть в обоих словарях.
    #       n — их число, correct — сколько раз метки совпали, accuracy = correct / n (0.0 при n == 0),
    #       low и high — wilson_interval(correct, n, z). Эксперт здесь — эталон.
    ...


def audit_verdict(estimate: AuditEstimate, target_accuracy: float) -> str:
    # TODO: target_accuracy вне [0, 1] -> ValueError.
    #       n == 0 -> AUDIT_INCONCLUSIVE.
    #       Нижняя граница интервала >= target -> AUDIT_PASS (даже в худшем случае цель достигнута);
    #       верхняя граница < target -> AUDIT_FAIL (даже в лучшем случае цель не достигнута);
    #       иначе AUDIT_INCONCLUSIVE (нужна выборка больше).
    ...


# --------------------------------------------------------------------------
# Задание 2. Очередь экспертов
# --------------------------------------------------------------------------


def to_review_item(
    decision: CascadeDecision,
    *,
    origin: str,
    skill: str = "",
    reviews_required: int = 1,
) -> ReviewItem:
    # TODO: origin не из (ORIGIN_SELECTION, ORIGIN_AUDIT) -> ValueError.
    #       ReviewItem(item_id=decision.item_id, payload=decision.text, kind="label",
    #       confidence=decision.confidence, skill=skill, reviews_required=reviews_required,
    #       metadata={"origin": origin, "suggested": decision.label or "",
    #                 "route": decision.route, "reasons": ",".join(decision.reasons)}).
    #       Предложенная метка ТОЛЬКО в metadata: payload — это ровно текст обращения, эксперт
    #       не должен видеть подсказку (эффект якоря и «слепой» аудит).
    ...


@dataclass(frozen=True)
class SubmitReport:
    submitted: tuple[str, ...]
    already_queued: tuple[str, ...]


def submit_to_experts(queue: ReviewQueue, items: Sequence[ReviewItem]) -> SubmitReport:
    # TODO: для каждого item по порядку — queue.submit(item, force=True) (разметка идёт мимо
    #       политики очереди: решение об отправке уже принял каскад).
    #       DuplicateItemError — пример уже в очереди: id попадает в already_queued, остальные
    #       продолжают отправляться (повторный запуск пакета безопасен).
    #       Остальные исключения не глотать.
    ...


def expert_records(
    results: Sequence[ReviewResult], classes: Sequence[str]
) -> tuple[list[LabelRecord], list[str]]:
    # TODO: вернуть (записи, id неразрешённых).
    #       Результаты, у которых item.kind != "label", пропускаются (очередь общая с проверкой ответов).
    #       consensus is None (ничья) -> item_id попадает в неразрешённые, записи нет.
    #       consensus не из classes -> ValueError.
    #       Иначе LabelRecord(item_id, consensus, SOURCE_EXPERT, 1.0) без provenance.
    #       Порядок и записей, и неразрешённых — как в results.
    ...


def store_expert_records(store: LabelStore, records: Sequence[LabelRecord]) -> int:
    """Готово: экспертная метка заменяет прежнюю экспертную (replace=True); возвращает число записей."""
    for record in records:
        store.add(record, replace=True)
    return len(records)
