from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass, field
from typing import Callable, Iterable, Mapping, Sequence

from app.routing.classifier import (
    CLASSES,
    DEFAULT_MIN_SIMILARITY,
    DEFAULT_THRESHOLD,
    resolve_class,
)


__all__ = [
    "CHEAP_MODELS",
    "CONFIDENCE_GRID",
    "SIMILARITY_GRID",
    "OVERPAY_RUB",
    "STATUS_PENDING",
    "STATUS_NO_CHANGE",
    "STATUS_BLOCKED",
    "STATUS_APPROVED",
    "STATUS_REJECTED",
    "Thresholds",
    "DEFAULT_THRESHOLDS",
    "LabeledPrediction",
    "Metrics",
    "Guardrails",
    "Proposal",
    "ThresholdStore",
    "evaluate_thresholds",
    "violations",
    "clip_step",
    "search_thresholds",
    "propose_thresholds",
    "load_samples",
    "main",
]

logger = logging.getLogger(__name__)

# Дешёвые маршруты: ослабление порогов допускаем, только если для них есть свежий теневой прогон (урок 3.2).
CHEAP_MODELS = ("small-local", "mid-domestic")

# Сетки кандидатов: порог уверенности 0,50…0,95 и «ни на что не похоже» 0,25…0,50 с шагом 0,05.
CONFIDENCE_GRID = tuple(round(0.50 + 0.05 * i, 2) for i in range(10))
SIMILARITY_GRID = tuple(round(0.25 + 0.05 * i, 2) for i in range(6))

# Лишние расходы, ₽ на запрос, если запрос ИСТИННОГО класса отправлен на маршрут ВЫШЕ (цены урока 2.3:
# сильная 2,00 / 3,62 / 10,26, средняя 0,40 / 0,72 / 2,05, малая 0,10 / 0,18 / 0,51 по классам запроса).
# Ошибки вниз сюда не входят: они стоят не рублей, а качества, и ловятся ограничителями.
OVERPAY_RUB: Mapping[tuple[str, str], float] = {
    ("simple", "medium"): 0.62,    # 0,72 - 0,10
    ("simple", "complex"): 1.90,   # 2,00 - 0,10
    ("medium", "complex"): 2.90,   # 3,62 - 0,72
}

STATUS_PENDING = "pending_approval"
STATUS_NO_CHANGE = "no_change"
STATUS_BLOCKED = "blocked"
STATUS_APPROVED = "approved"
STATUS_REJECTED = "rejected"

# Сигнатура resolve_class из classifier.py: (top, confidence, highest, best_similarity, threshold, min_similarity)
Resolver = Callable[[str, float, str, float, float, float], "tuple[str, bool]"]


@dataclass(frozen=True)
class Thresholds:
    """Два порога классификатора: уверенность (урок 3.3) и «ни на что не похоже»."""

    confidence: float
    min_similarity: float

    def __post_init__(self) -> None:
        # TODO: confidence вне (0, 1] или min_similarity вне [0, 1] -> ValueError
        ...


DEFAULT_THRESHOLDS = Thresholds(DEFAULT_THRESHOLD, DEFAULT_MIN_SIMILARITY)


@dataclass(frozen=True)
class LabeledPrediction:
    """Ответ классификатора на размеченный запрос. Текста здесь нет, только числа."""

    true_class: str
    top_class: str
    confidence: float
    highest_class: str
    best_similarity: float
    human_confirmed: bool = True   # метка проверена человеком; метки модели-судьи сюда не годятся (правило 5.3)


@dataclass(frozen=True)
class Metrics:
    """Итоги прогона порогов по выборке."""

    n: int                                   # учтённых записей (без непроверенных человеком)
    excluded: int                            # записей без подтверждения человеком (не учтены)
    n_by_class: Mapping[str, int] = field(default_factory=dict)
    under: int = 0                           # итоговый класс НИЖЕ истинного
    under_complex: int = 0                   # из них сложные запросы
    over: int = 0                            # итоговый класс ВЫШЕ истинного
    overpay_rub: float = 0.0                 # сумма лишних расходов по OVERPAY_RUB

    @property
    def under_rate(self) -> float:
        # TODO: under / n; n == 0 -> 0.0
        ...

    @property
    def over_rate(self) -> float:
        # TODO: over / n; n == 0 -> 0.0
        ...

    @property
    def overpay_per_request(self) -> float:
        # TODO: overpay_rub / n; n == 0 -> 0.0
        ...


@dataclass(frozen=True)
class Guardrails:
    """Ограничители перекалибровки (решения Марии Воронцовой, урок 7.1)."""

    max_under_complex: int = 0         # ошибок вниз по сложным: ни одной
    max_under_rate: float = 0.02       # ошибок вниз по всем классам не больше 2%
    min_samples: int = 500             # меньше размеченных записей — решения нет
    min_complex: int = 40              # и меньше сложных запросов — тоже
    max_step_down: float = 0.05        # ослабление (меньше повышений, дешевле): не больше 0,05 за раз
    max_step_up: float = 0.10          # ужесточение (безопаснее): не больше 0,10 за раз
    min_gain_rub: float = 0.01         # выигрыш меньше 0,01 ₽ на запрос (≈18 тыс. ₽/мес) не стоит перемены


def evaluate_thresholds(
    samples: Iterable[LabeledPrediction],
    thresholds: Thresholds,
    *,
    resolver: Resolver = resolve_class,
) -> Metrics:
    # TODO: true_class не из CLASSES -> ValueError (проверить до подсчёта, даже у непроверенных записей)
    # TODO: записи с human_confirmed=False считаем в excluded и в остальном не учитываем
    # TODO: итоговый класс = resolver(top_class, confidence, highest_class, best_similarity,
    #       thresholds.confidence, thresholds.min_similarity)[0]
    # TODO: ранг класса — индекс в CLASSES. Ниже истинного -> under (и under_complex для сложных);
    #       выше -> over и overpay_rub += OVERPAY_RUB[(истинный, итоговый)]
    # TODO: n_by_class содержит все три класса (нули тоже)
    ...


def violations(metrics: Metrics, guardrails: Guardrails) -> list[str]:
    # TODO: коды нарушений в этом порядке (повторов нет):
    #       "too_few_samples"  — metrics.n < guardrails.min_samples
    #       "too_few_complex"  — число сложных < guardrails.min_complex
    #       "under_complex"    — under_complex > guardrails.max_under_complex
    #       "under_rate"       — under_rate > guardrails.max_under_rate
    ...


def clip_step(current: float, target: float, *, max_down: float, max_up: float) -> float:
    # TODO: сдвинуть current к target, но не дальше max_up вверх и max_down вниз
    # TODO: результат округлить до 4 знаков (без хвостов float); target == current -> current
    ...


def search_thresholds(
    samples: Sequence[LabeledPrediction],
    current: Thresholds,
    guardrails: Guardrails,
    *,
    resolver: Resolver = resolve_class,
    confidence_grid: Iterable[float] = CONFIDENCE_GRID,
    similarity_grid: Iterable[float] = SIMILARITY_GRID,
) -> Thresholds | None:
    # TODO: перебрать все пары сеток; для каждой посчитать evaluate_thresholds
    # TODO: допустимая пара — без нарушений "under_complex" и "under_rate" (размер выборки здесь не проверяем:
    #       это дело propose_thresholds)
    # TODO: среди допустимых взять с наименьшим overpay_rub; при равенстве — ближайшую к current
    #       (сумма модулей разностей по двум порогам), при равенстве и этого — с большей уверенностью,
    #       затем с большим min_similarity (безопаснее)
    # TODO: допустимых нет -> None
    ...


@dataclass(frozen=True)
class Proposal:
    """Предложение новых порогов. Само ничего не меняет: применить может только решение человека."""

    created_at: float
    current: Thresholds
    target: Thresholds | None        # оптимум без ограничения шага (None — безопасных порогов нет)
    proposed: Thresholds             # после ограничения шага; у blocked / no_change равен current
    before: Metrics
    after: Metrics
    status: str
    reasons: tuple[str, ...] = ()
    decided_by: str | None = None
    decided_at: float | None = None

    @property
    def gain_per_request(self) -> float:
        # TODO: before.overpay_per_request - after.overpay_per_request
        ...

    def approve(self, by: str, at: float) -> "Proposal":
        # TODO: статус не STATUS_PENDING -> ValueError; пустой by (после strip) -> ValueError
        # TODO: вернуть новый Proposal (dataclasses.replace) со статусом STATUS_APPROVED, decided_by, decided_at
        ...

    def reject(self, by: str, at: float, reason: str = "") -> "Proposal":
        # TODO: те же проверки; статус STATUS_REJECTED; непустую reason добавить в конец reasons
        #       в виде "rejected:<reason>"
        ...


def propose_thresholds(
    samples: Sequence[LabeledPrediction],
    current: Thresholds = DEFAULT_THRESHOLDS,
    *,
    guardrails: Guardrails = Guardrails(),
    resolver: Resolver = resolve_class,
    shadow_actions: Mapping[str, str] | None = None,
    degraded_models: Iterable[str] = (),
    now: float = 0.0,
    confidence_grid: Iterable[float] = CONFIDENCE_GRID,
    similarity_grid: Iterable[float] = SIMILARITY_GRID,
) -> Proposal:
    # TODO: 1. before = evaluate_thresholds(current). Размер выборки: по violations(before) только коды
    #       "too_few_samples" / "too_few_complex" -> STATUS_BLOCKED, reasons = эти коды, proposed = current, after = before
    # TODO: 2. target = search_thresholds(...); None -> STATUS_BLOCKED, reasons ("no_safe_thresholds",)
    # TODO: 3. proposed = Thresholds(clip_step(...) для confidence и для min_similarity: шаг вниз/вверх по Guardrails);
    #       after = evaluate_thresholds(proposed). Есть нарушения "under_complex"/"under_rate" у after ->
    #       STATUS_BLOCKED, reasons ("unsafe_after_step:<код>", ...), proposed = current, after = before
    # TODO: 4. proposed == current -> STATUS_NO_CHANGE, reasons ("already_optimal",)
    # TODO: 5. «Ослабление» = confidence или min_similarity стали МЕНЬШЕ. Для ослабления:
    #       a) выигрыш before - after меньше guardrails.min_gain_rub -> STATUS_NO_CHANGE, ("gain_below_min",)
    #       b) любая модель из degraded_models, входящая в CHEAP_MODELS -> блок ("signals_degraded:<модель>")
    #       c) для каждой модели из CHEAP_MODELS shadow_actions.get(модель) должно быть "keep" (вердикт
    #          check_guardrails из shadow.py), иначе блок ("shadow_not_confirmed:<модель>:<действие или missing>")
    #       Блоков может быть несколько — собрать все; при блоке status = STATUS_BLOCKED, proposed = current, after = before
    #       Ужесточение (оба порога не меньше прежних) этих проверок не требует: безопасная сторона.
    # TODO: 6. иначе STATUS_PENDING; если proposed != target, добавить в reasons "step_limited"
    # TODO: created_at = now; решение принимает человек: approve()/reject()
    ...


class ThresholdStore:
    """Действующие пороги и история изменений. Применяются только утверждённые предложения."""

    def __init__(self, initial: Thresholds = DEFAULT_THRESHOLDS) -> None:
        # TODO: история — список записей (версия, пороги, кто, когда, откуда); первая запись — initial, by="initial"
        ...

    @property
    def active(self) -> Thresholds:
        # TODO: пороги последней записи истории
        ...

    @property
    def history(self) -> list[dict]:
        # TODO: копия истории (изменение результата не должно портить внутреннее состояние)
        ...

    def apply(self, proposal: Proposal, at: float) -> Thresholds:
        # TODO: статус не STATUS_APPROVED -> ValueError
        # TODO: proposal.current != active (предложение построено на устаревших порогах) -> ValueError
        # TODO: добавить запись (by = proposal.decided_by), залогировать "threshold_change " + JSON, вернуть active
        ...

    def rollback(self, by: str, at: float) -> Thresholds:
        # TODO: пустой by -> ValueError; в истории одна запись -> ValueError
        # TODO: вернуть пороги ПРЕДЫДУЩЕЙ записи: новая запись истории с её порогами и пометкой отката
        #       (история не стирается); откат не ограничен шагом и не требует теневого прогона
        ...


def load_samples(path: str) -> list[LabeledPrediction]:
    # TODO: прочитать JSONL (UTF-8): по записи в строке, поля как у LabeledPrediction; пустые строки пропустить
    # TODO: нет обязательного поля -> ValueError с номером строки
    ...


def main(argv: Sequence[str] | None = None, *, resolver: Resolver = resolve_class) -> int:
    # TODO: argparse: --samples <jsonl> (обязателен), --confidence и --min-similarity (текущие пороги,
    #       по умолчанию как DEFAULT_THRESHOLDS), --shadow МОДЕЛЬ=ДЕЙСТВИЕ (можно повторять),
    #       --degraded МОДЕЛЬ (можно повторять)
    # TODO: propose_thresholds(...) и печать JSON (ensure_ascii=False) с полями status, reasons, current, target,
    #       proposed, gain_per_request, before/after (n, excluded, under, under_complex, over)
    # TODO: код возврата: 0 — pending_approval или no_change; 2 — blocked. Ничего не применять и не утверждать
    ...


if __name__ == "__main__":
    raise SystemExit(main())
