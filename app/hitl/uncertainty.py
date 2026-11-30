from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Mapping, Protocol, Sequence

from app.context.conflict_analyzer import ConflictFinding, ContextFragment
from app.routing.classifier import UNKNOWN_INTENT, Prediction


__all__ = [
    "SIGNAL_RETRIEVAL_QUALITY",
    "SIGNAL_RETRIEVAL_GAP",
    "SIGNAL_SOURCE_CONFLICT",
    "SIGNAL_SELF_CONSISTENCY",
    "SIGNAL_OUT_OF_DOMAIN",
    "SIGNAL_AMBIGUITY",
    "SIGNAL_NAMES",
    "DEFAULT_SAMPLES",
    "NEXT_NONE",
    "NEXT_CLARIFY",
    "NEXT_OUT_OF_SCOPE",
    "NEXT_HANDOFF",
    "REFUSAL_TEMPLATES",
    "DECISION_RULES",
    "AnswerAction",
    "AnswerSampler",
    "ConflictAnalyzerLike",
    "DomainClassifierLike",
    "UncertaintyConfig",
    "DEFAULT_CONFIG",
    "UncertaintySignal",
    "UncertaintyProfile",
    "AnswerDecision",
    "unavailable",
    "normalize_answer",
    "draw_samples",
    "retrieval_quality_signal",
    "retrieval_gap_signal",
    "conflict_signal",
    "self_consistency_signal",
    "domain_signals",
    "collect_uncertainty",
    "decide_answerability",
    "render_refusal",
]

# Имена сигналов — часть стабильного контракта: на них опирается confidence scorer (урок 6.2).
SIGNAL_RETRIEVAL_QUALITY = "retrieval_quality"
SIGNAL_RETRIEVAL_GAP = "retrieval_gap"
SIGNAL_SOURCE_CONFLICT = "source_conflict"
SIGNAL_SELF_CONSISTENCY = "self_consistency"
SIGNAL_OUT_OF_DOMAIN = "out_of_domain"
SIGNAL_AMBIGUITY = "ambiguity"

# Порядок сигналов в профиле, собранном collect_uncertainty, всегда именно такой.
SIGNAL_NAMES = (
    SIGNAL_RETRIEVAL_QUALITY,
    SIGNAL_RETRIEVAL_GAP,
    SIGNAL_SOURCE_CONFLICT,
    SIGNAL_SELF_CONSISTENCY,
    SIGNAL_OUT_OF_DOMAIN,
    SIGNAL_AMBIGUITY,
)

DEFAULT_SAMPLES = 5

# Следующий шаг для клиента, когда система не отвечает по существу.
NEXT_NONE = "none"
NEXT_CLARIFY = "ask_clarification"
NEXT_OUT_OF_SCOPE = "out_of_scope"
NEXT_HANDOFF = "handoff_to_operator"

REFUSAL_TEMPLATES: Mapping[str, str] = {
    NEXT_CLARIFY: (
        "Уточните, пожалуйста, о чём именно вопрос: из формулировки я не могу "
        "однозначно понять, какой продукт или документ вы имеете в виду."
    ),
    NEXT_OUT_OF_SCOPE: (
        "Этот вопрос выходит за рамки того, с чем я помогаю: я отвечаю по тарифам, "
        "заказам, договорам и регламентам компании. Обратитесь, пожалуйста, "
        "в профильную службу."
    ),
    NEXT_HANDOFF: (
        "В доступных мне документах нет надёжного ответа на этот вопрос, поэтому "
        "я не буду гадать. Передаю обращение оператору: он ответит вам по существу."
    ),
}


class AnswerAction(str, Enum):
    ANSWER = "answer"
    CLARIFY = "clarify"
    REFUSE = "refuse"


# Правила решения «отвечать или нет»: проверяются сверху вниз, срабатывает первое.
# (имя сигнала, действие, следующий шаг). retrieval_gap в правилах нет: слабый сигнал сам отказ не вызывает.
DECISION_RULES = (
    (SIGNAL_OUT_OF_DOMAIN, AnswerAction.REFUSE, NEXT_OUT_OF_SCOPE),
    (SIGNAL_RETRIEVAL_QUALITY, AnswerAction.REFUSE, NEXT_HANDOFF),
    (SIGNAL_SOURCE_CONFLICT, AnswerAction.REFUSE, NEXT_HANDOFF),
    (SIGNAL_AMBIGUITY, AnswerAction.CLARIFY, NEXT_CLARIFY),
    (SIGNAL_SELF_CONSISTENCY, AnswerAction.REFUSE, NEXT_HANDOFF),
)


class AnswerSampler(Protocol):
    """Модель, которую можно спросить несколько раз с ненулевой температурой."""

    def sample(self, query: str, seed: int) -> str: ...


class ConflictAnalyzerLike(Protocol):
    """Сигнатура ContextConflictAnalyzer.analyze из app/context/conflict_analyzer.py (курс 4)."""

    def analyze(self, fragments: list[ContextFragment]) -> list[ConflictFinding]: ...


class DomainClassifierLike(Protocol):
    """Сигнатура EmbeddingClassifier.predict из app/routing/classifier.py (курс 5)."""

    def predict(self, text: str) -> Prediction: ...


@dataclass(frozen=True)
class UncertaintyConfig:
    min_top_score: float = 0.5            # лучший retrieval-скор ниже этого — «опоры в данных нет»
    min_gap: float = 0.05                 # разрыв top1-top2 меньше этого — retriever не отличает кандидатов
    gap_scale: float = 0.2                # разрыв, при котором неопределённость по gap падает до 0
    min_agreement: float = 0.6            # доля самого частого ответа ниже этого — модель «плывёт»
    ood_min_similarity: float = 0.35      # сходство с ближайшим обучающим примером ниже — вне домена
    min_intent_confidence: float = 0.6    # доля лидирующего намерения ниже этого — запрос неоднозначен
    resolved_conflict_value: float = 0.3  # неопределённость от конфликта, у которого есть рекомендованный источник

    def __post_init__(self) -> None:
        # TODO: min_top_score, min_gap, min_agreement, ood_min_similarity, min_intent_confidence,
        #       resolved_conflict_value должны лежать в [0, 1], иначе ValueError
        # TODO: gap_scale должен быть > 0, иначе ValueError
        ...


DEFAULT_CONFIG = UncertaintyConfig()


@dataclass(frozen=True)
class UncertaintySignal:
    """Один нормированный сигнал: value в [0, 1], где 0 — «уверены», 1 — «максимально не уверены»."""

    name: str
    value: float
    available: bool = True   # False — сигнал не удалось получить (не настроен, компонент упал)
    flagged: bool = False    # True — сигнал перешёл порог из UncertaintyConfig
    detail: str = ""         # короткая причина для логов и трейсов

    def __post_init__(self) -> None:
        # TODO: пустое имя -> ValueError
        # TODO: value не число в [0, 1] (включая NaN) -> ValueError
        # TODO: недоступный сигнал (available=False) обязан быть нейтральным: value == 0.0 и flagged=False,
        #       иначе ValueError
        ...


def unavailable(name: str, detail: str) -> UncertaintySignal:
    return UncertaintySignal(name=name, value=0.0, available=False, flagged=False, detail=detail)


@dataclass(frozen=True)
class UncertaintyProfile:
    """Профиль неопределённости одного запроса — стабильный контракт для confidence scorer (урок 6.2)."""

    query: str
    signals: tuple[UncertaintySignal, ...]

    def __post_init__(self) -> None:
        # TODO: привести signals к tuple (frozen-датакласс: object.__setattr__)
        # TODO: повторяющиеся имена сигналов -> ValueError
        ...

    def signal(self, name: str) -> UncertaintySignal:
        # TODO: сигнал по имени; нет такого -> KeyError
        ...

    @property
    def flagged(self) -> tuple[str, ...]:
        # TODO: имена сигналов, которые available и flagged, в порядке профиля
        ...

    @property
    def max_value(self) -> float:
        # TODO: максимум value среди available-сигналов; таких нет -> 0.0
        ...

    def to_dict(self) -> dict[str, Any]:
        # TODO: словарь для JSON-лога и трейса:
        #       {"query": ..., "signals": [{"name", "value", "available", "flagged", "detail"}, ...],
        #        "flagged": [имена], "max_value": ...}
        ...


@dataclass(frozen=True)
class AnswerDecision:
    action: AnswerAction
    next_step: str              # NEXT_NONE / NEXT_CLARIFY / NEXT_OUT_OF_SCOPE / NEXT_HANDOFF
    reasons: tuple[str, ...]    # имена поднятых сигналов профиля

    @property
    def answers(self) -> bool:
        return self.action is AnswerAction.ANSWER


def _clamp01(x: float) -> float:
    if math.isnan(x):
        raise ValueError("NaN вместо числа")
    return min(1.0, max(0.0, float(x)))


def normalize_answer(text: str) -> str:
    # TODO: casefold, схлопнуть любые пробельные последовательности в один пробел,
    #       убрать с обоих концов символы пробела и ".,;:!?"
    ...


def draw_samples(sampler: AnswerSampler, query: str, n: int) -> list[str]:
    # TODO: n < 1 -> ValueError
    # TODO: n раз вызвать sampler.sample(query, i) для i = 0..n-1 (seed — номер семпла)
    # TODO: упавший семпл (любое Exception) пропустить, не-строку пропустить; вернуть успешные ответы по порядку
    ...


def retrieval_quality_signal(scores: Sequence[float], config: UncertaintyConfig = DEFAULT_CONFIG) -> UncertaintySignal:
    # TODO: пустой список скоров -> value 1.0, available, flagged, detail "no_context"
    # TODO: скоры обрезать до [0, 1] через _clamp01 (NaN -> ValueError); top = максимум
    # TODO: value = 1 - top; flagged = top < config.min_top_score; detail f"top1={top:.2f}"
    ...


def retrieval_gap_signal(scores: Sequence[float], config: UncertaintyConfig = DEFAULT_CONFIG) -> UncertaintySignal:
    # TODO: скоры обрезать до [0, 1] и отсортировать по убыванию;
    #       меньше двух -> unavailable(SIGNAL_RETRIEVAL_GAP, "need_2_scores")
    # TODO: gap = top1 - top2; value = 1 - min(gap / config.gap_scale, 1.0)
    # TODO: flagged = gap < config.min_gap; detail f"gap={gap:.2f}"
    ...


def conflict_signal(findings: Sequence[ConflictFinding], config: UncertaintyConfig = DEFAULT_CONFIG) -> UncertaintySignal:
    # TODO: unresolved — число находок с recommended_source_name is None
    # TODO: detail f"total={len(findings)} unresolved={unresolved}"
    # TODO: есть unresolved -> value 1.0, flagged True
    # TODO: находки есть, но все разрешены -> value config.resolved_conflict_value, flagged False
    # TODO: находок нет -> value 0.0, flagged False (сигнал при этом available)
    ...


def self_consistency_signal(
    answers: Sequence[str],
    config: UncertaintyConfig = DEFAULT_CONFIG,
    normalize: Callable[[str], str] = normalize_answer,
) -> UncertaintySignal:
    # TODO: нормализовать ответы функцией normalize, пустые после нормализации отбросить
    # TODO: валидных меньше двух -> unavailable(SIGNAL_SELF_CONSISTENCY, f"valid_samples={число}")
    # TODO: agreement = доля самого частого ответа среди валидных (collections.Counter)
    # TODO: value = 1 - agreement; flagged = agreement < config.min_agreement
    #       detail f"agreement={agreement:.2f} n={число валидных}"
    ...


def domain_signals(
    prediction: Prediction, config: UncertaintyConfig = DEFAULT_CONFIG
) -> tuple[UncertaintySignal, UncertaintySignal]:
    # TODO: out_of_domain: similarity = _clamp01(prediction.best_similarity);
    #       value = 1 - similarity; flagged = similarity < config.ood_min_similarity;
    #       detail f"best_similarity={similarity:.2f}"
    # TODO: ambiguity: prediction.intent is None -> unavailable(SIGNAL_AMBIGUITY, "no_intent_labels");
    #       иначе confidence = _clamp01(prediction.intent_confidence); value = 1 - confidence;
    #       flagged = intent == UNKNOWN_INTENT или confidence < config.min_intent_confidence;
    #       detail f"intent={intent} confidence={confidence:.2f}"
    # TODO: вернуть (out_of_domain, ambiguity)
    ...


def collect_uncertainty(
    query: str,
    *,
    retrieval_scores: Sequence[float] | None = None,
    fragments: Sequence[ContextFragment] | None = None,
    conflict_analyzer: ConflictAnalyzerLike | None = None,
    sampler: AnswerSampler | None = None,
    classifier: DomainClassifierLike | None = None,
    config: UncertaintyConfig = DEFAULT_CONFIG,
    n_samples: int = DEFAULT_SAMPLES,
) -> UncertaintyProfile:
    # TODO: пустой (после strip) запрос -> ValueError; n_samples < 2 -> ValueError (ошибки конфигурации не глотать)
    # TODO: профиль всегда содержит все шесть сигналов в порядке SIGNAL_NAMES:
    #       retrieval_quality, retrieval_gap, source_conflict, self_consistency, out_of_domain, ambiguity
    # TODO: retrieval: retrieval_scores is None -> оба сигнала unavailable(..., "not_configured");
    #       иначе retrieval_quality_signal и retrieval_gap_signal; исключение -> оба unavailable с detail
    #       f"error:{type(exc).__name__}"
    # TODO: конфликты: fragments или conflict_analyzer не заданы -> unavailable("not_configured");
    #       фрагментов меньше двух -> conflict_signal([]) БЕЗ вызова анализатора;
    #       иначе conflict_signal(conflict_analyzer.analyze(list(fragments))); исключение -> unavailable "error:<тип>"
    # TODO: self-consistency: sampler не задан -> unavailable("not_configured");
    #       иначе self_consistency_signal(draw_samples(sampler, query, n_samples), config); исключение -> "error:<тип>"
    # TODO: домен: classifier не задан -> оба сигнала unavailable("not_configured");
    #       иначе domain_signals(classifier.predict(query), config); исключение -> оба unavailable "error:<тип>"
    # TODO: упавший компонент не должен ронять сбор: остальные сигналы вычисляются как обычно
    ...


def decide_answerability(profile: UncertaintyProfile) -> AnswerDecision:
    # TODO: flagged = profile.flagged
    # TODO: пройти DECISION_RULES сверху вниз; первое правило, чей сигнал есть в flagged, даёт
    #       AnswerDecision(action, next_step, flagged)
    # TODO: ни одно правило не сработало -> AnswerDecision(AnswerAction.ANSWER, NEXT_NONE, flagged)
    #       (retrieval_gap в DECISION_RULES нет: сам по себе он отказ не вызывает, но попадает в reasons)
    ...


def render_refusal(decision: AnswerDecision) -> str:
    # TODO: action == ANSWER -> ValueError (текст отказа для ответа по существу не нужен)
    # TODO: иначе вернуть REFUSAL_TEMPLATES[decision.next_step]
    ...
