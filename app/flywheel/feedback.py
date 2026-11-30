from __future__ import annotations

import hashlib
import logging
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Optional, Protocol, Sequence

from app.evaluation.cases import SystemVersion
from app.observability.tracing import current_trace_id
from app.routing.feedback import SIGNAL_THUMBS_DOWN, SIGNAL_THUMBS_UP

__all__ = [
    "SCHEMA_VERSION",
    "RATING_UP",
    "RATING_DOWN",
    "RATINGS",
    "TARGET_ANSWER",
    "TARGET_FACT",
    "TARGET_OTHER",
    "TARGET_UNKNOWN",
    "TARGETS",
    "MAX_REASONS",
    "MAX_TEXT_CHARS",
    "UNKNOWN_SLICE",
    "ADD_ADDED",
    "ADD_REPLACED",
    "ADD_DUPLICATE",
    "ADD_STALE",
    "FWD_SENT",
    "FWD_SKIPPED_FACT",
    "FWD_REJECTED",
    "FWD_ALREADY",
    "FWD_ERROR",
    "FeedbackError",
    "Reason",
    "ReasonTaxonomy",
    "SUPPORT_TAXONOMY",
    "FeedbackEvent",
    "pseudonymize",
    "build_event",
    "FeedbackStore",
    "classify_event",
    "TargetSplit",
    "target_split",
    "reason_breakdown",
    "quality_negatives",
    "SliceBias",
    "slice_bias",
    "skewed_slices",
    "ReweightedRate",
    "reweighted_down_rate",
    "SignalSink",
    "routing_signal",
    "RoutingBridge",
]

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1

# Оценка: только два значения. Шкала 1-5 в чате не нужна: см. текст урока.
RATING_UP = "up"
RATING_DOWN = "down"
RATINGS = (RATING_UP, RATING_DOWN)

# На что жалуется пользователь. Это главное различие для всех дальнейших расчётов.
TARGET_ANSWER = "answer"    # проблема в ответе: ошибка, устарело, мимо вопроса, непонятно
TARGET_FACT = "fact"        # ответ верный, но содержание неприятно: «кредит не одобрен»
TARGET_OTHER = "other"      # причина не названа или не относится ни к ответу, ни к факту
TARGET_UNKNOWN = "unknown"  # код причины не из таксономии (например, из старой версии формы)
TARGETS = (TARGET_ANSWER, TARGET_FACT, TARGET_OTHER)

MAX_REASONS = 3           # больше трёх причин на один отзыв форма не принимает
MAX_TEXT_CHARS = 1000     # предел длины комментария и исправления после редактирования ПДн
UNKNOWN_SLICE = "unknown"  # значение среза, если у отзыва срез не указан

# Результаты FeedbackStore.add
ADD_ADDED = "added"
ADD_REPLACED = "replaced"
ADD_DUPLICATE = "duplicate"
ADD_STALE = "stale"

# Результаты RoutingBridge.forward
FWD_SENT = "sent"
FWD_SKIPPED_FACT = "skipped_fact"
FWD_REJECTED = "rejected"
FWD_ALREADY = "already"
FWD_ERROR = "error"

Clock = Callable[[], float]
IdFn = Callable[[], str]
Redactor = Callable[[str], str]
TraceResolver = Callable[[], Optional[str]]


class FeedbackError(ValueError):
    """Отзыв не соответствует контракту: его нельзя принять и использовать как данные."""


# ----------------------------------------------------------------------------------------
# Таксономия причин
# ----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Reason:
    code: str      # стабильный машинный код: wrong_fact, outdated, ...
    label: str     # подпись в форме для пользователя
    target: str    # TARGET_ANSWER / TARGET_FACT / TARGET_OTHER


@dataclass(frozen=True)
class ReasonTaxonomy:
    """Список причин для ОДНОЙ функции продукта. У каждой функции своя таксономия и своя версия."""

    feature: str
    version: str
    reasons: tuple[Reason, ...]

    def __post_init__(self) -> None:
        # TODO: feature и version не пустые (после strip), reasons не пуст -> иначе ValueError
        # TODO: коды причин уникальны, непустые; target каждой причины из TARGETS -> иначе ValueError
        ...

    @property
    def codes(self) -> tuple[str, ...]:
        # TODO: коды причин в порядке объявления
        ...

    def get(self, code: str) -> Optional[Reason]:
        # TODO: причина по коду или None
        ...

    def target_of(self, code: str) -> str:
        # TODO: target причины; кода нет в таксономии -> TARGET_UNKNOWN (не исключение:
        #       старые события могут содержать коды ушедшей версии формы)
        ...


SUPPORT_TAXONOMY = ReasonTaxonomy(
    feature="support_chat",
    version="v1",
    reasons=(
        Reason("factual_error", "Неверная информация", TARGET_ANSWER),
        Reason("outdated", "Информация устарела", TARGET_ANSWER),
        Reason("irrelevant", "Ответ не по вопросу", TARGET_ANSWER),
        Reason("incomplete", "Ответ неполный", TARGET_ANSWER),
        Reason("unclear", "Непонятно написано", TARGET_ANSWER),
        Reason("bad_source", "Не тот документ или без ссылки", TARGET_ANSWER),
        Reason("unwelcome_outcome", "Ответ верный, но решение мне не подходит", TARGET_FACT),
        Reason("disagree_policy", "Не согласен с правилами или тарифом", TARGET_FACT),
        Reason("other", "Другое", TARGET_OTHER),
    ),
)


# ----------------------------------------------------------------------------------------
# Событие обратной связи
# ----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class FeedbackEvent:
    """Один отзыв, привязанный к ответу, версиям системы и найденным документам.

    Готово: структура, свойства и (де)сериализация. Валидацию делает build_event.
    """

    event_id: str
    trace_id: str            # ключ к трассировке ответа (урок 5.1)
    request_id: str          # ключ запроса в журнале маршрутизации курса 5
    user_hash: str           # псевдоним пользователя, не user_id
    rating: str
    created_at: float
    reasons: tuple[str, ...] = ()
    comment: str = ""
    correction: str = ""     # «как правильно» от пользователя; подтверждения не имеет
    system: SystemVersion = field(default_factory=lambda: SystemVersion("unknown", "unknown"))
    feature: str = ""
    taxonomy_version: str = ""
    doc_ids: tuple[str, ...] = ()
    slices: Mapping[str, str] = field(default_factory=dict)

    @property
    def dedup_key(self) -> tuple[str, str]:
        return (self.trace_id, self.user_hash)

    @property
    def is_negative(self) -> bool:
        return self.rating == RATING_DOWN

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "event_id": self.event_id,
            "trace_id": self.trace_id,
            "request_id": self.request_id,
            "user_hash": self.user_hash,
            "rating": self.rating,
            "created_at": self.created_at,
            "reasons": list(self.reasons),
            "comment": self.comment,
            "correction": self.correction,
            "system": {
                "prompt_version": self.system.prompt_version,
                "model": self.system.model,
                "index_version": self.system.index_version,
                "config": dict(self.system.config),
            },
            "feature": self.feature,
            "taxonomy_version": self.taxonomy_version,
            "doc_ids": list(self.doc_ids),
            "slices": dict(self.slices),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "FeedbackEvent":
        system = raw.get("system", {})
        return cls(
            event_id=str(raw["event_id"]),
            trace_id=str(raw["trace_id"]),
            request_id=str(raw["request_id"]),
            user_hash=str(raw["user_hash"]),
            rating=str(raw["rating"]),
            created_at=float(raw["created_at"]),
            reasons=tuple(raw.get("reasons", ())),
            comment=str(raw.get("comment", "")),
            correction=str(raw.get("correction", "")),
            system=SystemVersion(
                prompt_version=str(system.get("prompt_version") or "unknown"),
                model=str(system.get("model") or "unknown"),
                index_version=str(system.get("index_version", "")),
                config=dict(system.get("config", {})),
            ),
            feature=str(raw.get("feature", "")),
            taxonomy_version=str(raw.get("taxonomy_version", "")),
            doc_ids=tuple(raw.get("doc_ids", ())),
            slices=dict(raw.get("slices", {})),
        )


def pseudonymize(user_id: str, salt: str = "") -> str:
    """Готово: стабильный псевдоним пользователя (16 hex sha256 от salt:user_id)."""
    return hashlib.sha256(f"{salt}:{user_id}".encode("utf-8")).hexdigest()[:16]


def build_event(
    taxonomy: ReasonTaxonomy,
    *,
    trace_id: Optional[str],
    request_id: str,
    user_id: str,
    rating: str,
    system: SystemVersion,
    clock: Clock,
    new_id: IdFn,
    reasons: Sequence[str] = (),
    comment: str = "",
    correction: str = "",
    doc_ids: Sequence[str] = (),
    slices: Optional[Mapping[str, str]] = None,
    salt: str = "",
    redactor: Optional[Redactor] = None,
    trace_resolver: TraceResolver = current_trace_id,
) -> FeedbackEvent:
    # TODO: rating не из RATINGS -> FeedbackError
    # TODO: trace_id None или пустой после strip -> взять trace_resolver(); всё ещё пусто -> FeedbackError
    #       (отзыв без trace_id — это мнение, а не данные). request_id и user_id пустые -> FeedbackError
    # TODO: reasons: убрать повторы, сохранив порядок.
    #       rating == down: от 1 до MAX_REASONS причин, все из taxonomy.codes -> иначе FeedbackError
    #       rating == up: причин быть не должно -> иначе FeedbackError
    # TODO: comment и correction: strip, затем redactor (если задан), затем обрезка до MAX_TEXT_CHARS.
    #       correction при rating == up -> FeedbackError
    # TODO: doc_ids: без пустых и повторов, порядок сохранить; slices: копия словаря (None -> {})
    # TODO: собрать FeedbackEvent: event_id = new_id(), created_at = clock(), user_hash = pseudonymize(user_id, salt),
    #       feature и taxonomy_version берутся из taxonomy
    ...


# ----------------------------------------------------------------------------------------
# Хранилище и дедупликация
# ----------------------------------------------------------------------------------------


class FeedbackStore:
    """Хранилище отзывов в памяти. Правило дедупликации: один отзыв на пару (trace_id, user_hash)."""

    def __init__(self) -> None:
        # TODO: события по event_id; индекс dedup_key -> event_id;
        #       счётчики-атрибуты added, replaced, duplicates, stale (целые, с нуля)
        ...

    def __len__(self) -> int:
        # TODO: число сохранённых событий
        ...

    def add(self, event: FeedbackEvent) -> str:
        # TODO: event_id уже есть -> duplicates += 1, вернуть ADD_DUPLICATE (повторная доставка того же отзыва)
        # TODO: ключа (trace_id, user_hash) ещё нет -> сохранить, added += 1, вернуть ADD_ADDED
        # TODO: ключ есть и event.created_at СТРОГО больше, чем у сохранённого -> пользователь передумал:
        #       заменить событие (старое удалить), replaced += 1, вернуть ADD_REPLACED
        # TODO: иначе (то же или более раннее время) -> stale += 1, ничего не менять, вернуть ADD_STALE
        ...

    def get(self, event_id: str) -> Optional[FeedbackEvent]:
        # TODO: событие или None
        ...

    def for_trace(self, trace_id: str) -> list[FeedbackEvent]:
        # TODO: все отзывы на трассировку, по (created_at, event_id)
        ...

    def events(
        self,
        *,
        rating: Optional[str] = None,
        since: Optional[float] = None,
        until: Optional[float] = None,
    ) -> list[FeedbackEvent]:
        # TODO: фильтр по оценке; since включительно, until исключительно (None — без границы);
        #       порядок по (created_at, event_id)
        ...


# ----------------------------------------------------------------------------------------
# Недовольство ответом и недовольство фактом
# ----------------------------------------------------------------------------------------


def classify_event(event: FeedbackEvent, taxonomy: ReasonTaxonomy) -> str:
    # TODO: rating == up -> ValueError (классифицируем только отрицательные отзывы)
    # TODO: по причинам события, в порядке приоритета:
    #       есть причина с target answer -> TARGET_ANSWER;
    #       иначе есть код вне таксономии -> TARGET_UNKNOWN;
    #       иначе есть причина с target fact -> TARGET_FACT;
    #       иначе (только other или причин нет) -> TARGET_OTHER
    ...


@dataclass(frozen=True)
class TargetSplit:
    answer: int
    fact: int
    other: int
    unknown: int

    @property
    def total(self) -> int:
        return self.answer + self.fact + self.other + self.unknown

    @property
    def fact_share(self) -> float:
        # TODO: доля отзывов «недовольство фактом» среди всех отрицательных; total == 0 -> 0.0
        ...

    @property
    def answer_share(self) -> float:
        # TODO: доля «недовольство ответом»; total == 0 -> 0.0
        ...


def target_split(events: Iterable[FeedbackEvent], taxonomy: ReasonTaxonomy) -> TargetSplit:
    # TODO: посчитать отрицательные отзывы по classify_event; положительные пропустить
    ...


def reason_breakdown(events: Iterable[FeedbackEvent]) -> dict[str, int]:
    # TODO: сколько отрицательных отзывов упоминает каждую причину (отзыв с тремя причинами
    #       увеличивает три счётчика); положительные пропустить;
    #       порядок: по убыванию счётчика, при равенстве по коду
    ...


def quality_negatives(events: Iterable[FeedbackEvent], taxonomy: ReasonTaxonomy) -> list[FeedbackEvent]:
    # TODO: отрицательные отзывы, которые говорят о качестве ответа: класс answer или unknown.
    #       Класс fact и other исключаются: это не ошибки системы и не обучающие примеры.
    #       Порядок исходный
    ...


# ----------------------------------------------------------------------------------------
# Смещение выборки отзывов
# ----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SliceBias:
    slice: str
    traffic: int
    traffic_share: float
    feedback: int
    feedback_share: float
    ratio: float          # feedback_share / traffic_share: > 1 — срез представлен в отзывах избыточно
    feedback_rate: float  # feedback / traffic
    down_rate: float      # доля отрицательных среди отзывов среза; отзывов нет -> 0.0


def slice_bias(
    events: Iterable[FeedbackEvent],
    traffic: Mapping[str, int],
    slice_name: str,
) -> list[SliceBias]:
    # TODO: сумма traffic <= 0 или отрицательные значения -> ValueError
    # TODO: срез события = event.slices.get(slice_name, UNKNOWN_SLICE); учитываются отзывы обеих оценок
    # TODO: набор срезов = ключи traffic + срезы событий; результат отсортирован по имени среза
    # TODO: доли — от общего трафика и общего числа отзывов (отзывов нет -> feedback_share = 0.0)
    # TODO: ratio: traffic_share > 0 -> feedback_share / traffic_share;
    #       traffic_share == 0 и есть отзывы -> math.inf; traffic_share == 0 и отзывов нет -> 0.0
    # TODO: feedback_rate: traffic == 0 -> 0.0
    ...


def skewed_slices(
    biases: Sequence[SliceBias],
    *,
    over: float = 1.5,
    under: float = 0.5,
) -> dict[str, str]:
    # TODO: over <= 1 или under >= 1 или under < 0 -> ValueError
    # TODO: срез с ratio >= over -> "over", со traffic_share > 0 и ratio <= under -> "under"; остальные не включать
    ...


@dataclass(frozen=True)
class ReweightedRate:
    raw_down_rate: float                  # доля отрицательных среди всех отзывов как есть
    adjusted_down_rate: Optional[float]   # оценка с весами по доле трафика; нет покрытых срезов -> None
    covered_share: float                  # доля трафика в срезах, по которым оценка построена
    uncovered: tuple[str, ...]            # срезы трафика, где отзывов слишком мало


def reweighted_down_rate(
    events: Iterable[FeedbackEvent],
    traffic: Mapping[str, int],
    slice_name: str,
    *,
    min_feedback_per_slice: int = 5,
) -> ReweightedRate:
    # TODO: raw_down_rate = down / все отзывы (отзывов нет -> 0.0)
    # TODO: покрытый срез: traffic > 0 и отзывов в нём >= min_feedback_per_slice
    # TODO: adjusted = sum(traffic_share_s * down_rate_s) / sum(traffic_share_s) по покрытым срезам
    #       (веса — доли трафика, поэтому нормируем на покрытую часть)
    # TODO: covered_share = сумма долей трафика покрытых срезов; uncovered — отсортированные имена
    #       срезов с трафиком > 0, не попавших в покрытые
    ...


# ----------------------------------------------------------------------------------------
# Передача в журнал маршрутизации курса 5
# ----------------------------------------------------------------------------------------


class SignalSink(Protocol):
    """Совместим с FeedbackCollector.on_signal из app/routing/feedback.py."""

    def on_signal(self, request_id: str, signal: str) -> bool: ...


def routing_signal(event: FeedbackEvent, taxonomy: ReasonTaxonomy) -> Optional[str]:
    # TODO: up -> SIGNAL_THUMBS_UP
    # TODO: down: класс fact -> None (верный ответ с неприятным содержанием не должен
    #       ухудшать оценку маршрута); остальные классы -> SIGNAL_THUMBS_DOWN
    ...


class RoutingBridge:
    """Пересылает отзывы в журнал курса 5. Маршрутизация видит только 👍/👎, без текстов и причин."""

    def __init__(self, sink: SignalSink, taxonomy: ReasonTaxonomy) -> None:
        # TODO: сохранить sink и taxonomy; множество уже обработанных event_id;
        #       счётчики по результатам: атрибут counts — словарь с ключами FWD_SENT, FWD_SKIPPED_FACT,
        #       FWD_REJECTED, FWD_ALREADY, FWD_ERROR, все со значением 0
        ...

    def forward(self, event: FeedbackEvent) -> str:
        # TODO: event_id уже обработан -> FWD_ALREADY
        # TODO: routing_signal is None -> запомнить event_id, вернуть FWD_SKIPPED_FACT
        # TODO: sink.on_signal(event.request_id, signal): True -> FWD_SENT; False (сирота, поздний, дубль
        #       в журнале) -> FWD_REJECTED; в обоих случаях event_id запоминается
        # TODO: sink бросил исключение -> logger.exception, FWD_ERROR, event_id НЕ запоминается
        #       (повторная попытка разрешена); наружу исключение не выпускать
        # TODO: каждый результат (включая FWD_ALREADY) увеличивает свой счётчик в counts
        ...
