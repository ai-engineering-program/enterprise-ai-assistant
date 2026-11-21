from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Callable, Mapping, NamedTuple, Sequence

from app.routing.classifier import cosine


__all__ = [
    "SIGNAL_THUMBS_UP",
    "SIGNAL_THUMBS_DOWN",
    "SIGNAL_REFORMULATION",
    "SIGNAL_ESCALATION",
    "SIGNAL_HUMAN_HANDOFF",
    "SIGNAL_ABANDONED",
    "SIGNAL_COPIED",
    "SIGNALS",
    "EXPLICIT_SIGNALS",
    "NEGATIVE_SIGNALS",
    "POSITIVE_SIGNALS",
    "UNKNOWN_INTENT_KEY",
    "DEFAULT_ATTRIBUTION_WINDOW_S",
    "DEFAULT_REFORMULATION_WINDOW_S",
    "DEFAULT_REFORMULATION_SIMILARITY",
    "RouteKey",
    "FeedbackEvent",
    "RouteStats",
    "FeedbackLedger",
    "ReformulationDetector",
    "FeedbackCollector",
]

logger = logging.getLogger(__name__)

# Виды сигналов качества (урок 7.1). Явные — человек сам оценил ответ; остальные получаем из поведения.
SIGNAL_THUMBS_UP = "thumbs_up"                # 👍 в интерфейсе
SIGNAL_THUMBS_DOWN = "thumbs_down"            # 👎 в интерфейсе
SIGNAL_REFORMULATION = "reformulation"        # тот же вопрос другими словами в течение нескольких минут
SIGNAL_ESCALATION = "escalation"              # кнопка «Ответить точнее» (повтор на сильной модели)
SIGNAL_HUMAN_HANDOFF = "human_handoff"        # обращение к человеку / в поддержку после ответа
SIGNAL_ABANDONED = "abandoned"                # чат закрыт до ответа (урок 4.3)
SIGNAL_COPIED = "copied"                      # пользователь скопировал ответ

SIGNALS = (
    SIGNAL_THUMBS_UP,
    SIGNAL_THUMBS_DOWN,
    SIGNAL_REFORMULATION,
    SIGNAL_ESCALATION,
    SIGNAL_HUMAN_HANDOFF,
    SIGNAL_ABANDONED,
    SIGNAL_COPIED,
)
EXPLICIT_SIGNALS = (SIGNAL_THUMBS_UP, SIGNAL_THUMBS_DOWN)
NEGATIVE_SIGNALS = (
    SIGNAL_THUMBS_DOWN,
    SIGNAL_REFORMULATION,
    SIGNAL_ESCALATION,
    SIGNAL_HUMAN_HANDOFF,
    SIGNAL_ABANDONED,
)
POSITIVE_SIGNALS = (SIGNAL_THUMBS_UP, SIGNAL_COPIED)

UNKNOWN_INTENT_KEY = "unknown"             # намерение не определено — ключ маршрута всё равно нужен
DEFAULT_ATTRIBUTION_WINDOW_S = 24 * 3600.0  # сигнал позже суток после ответа к ответу не относим
DEFAULT_REFORMULATION_WINDOW_S = 300.0      # переформулировка: повторный вопрос не позже 5 минут
DEFAULT_REFORMULATION_SIMILARITY = 0.82     # порог косинусного сходства двух вопросов

# Векторное представление текста: та же сигнатура, что у Embedder в classifier.py.
Embedder = Callable[[str], Sequence[float]]
Clock = Callable[[], float]


class RouteKey(NamedTuple):
    """Маршрут для учёта обратной связи: какая модель ответила на какой класс и намерение."""

    model: str
    request_class: str
    intent: str


@dataclass(frozen=True)
class FeedbackEvent:
    """Один сигнал о ранее выданном ответе. Текста запроса здесь нет (152-ФЗ, минимизация данных)."""

    request_id: str
    signal: str
    at: float          # время сигнала, секунды (те же часы, что и у регистрации запроса)


@dataclass(frozen=True)
class RouteStats:
    """Итоги по одному маршруту (или по сумме маршрутов)."""

    key: RouteKey
    served: int                       # сколько ответов выдано
    counts: Mapping[str, int] = field(default_factory=dict)   # сигнал -> число запросов с таким сигналом
    unhappy: int = 0                  # число РАЗНЫХ запросов хотя бы с одним негативным сигналом

    def rate(self, signal: str) -> float:
        # TODO: signal не из SIGNALS -> ValueError
        # TODO: доля запросов с этим сигналом среди выданных ответов; served == 0 -> 0.0
        ...

    @property
    def bad_rate(self) -> float:
        # TODO: unhappy / served; served == 0 -> 0.0
        # Запрос с 👎 и переформулировкой одновременно считается ОДИН раз: иначе доля завышена.
        ...

    @property
    def explicit_share(self) -> float:
        # TODO: охват явной обратной связи: (👍 + 👎) / served; served == 0 -> 0.0
        ...


class FeedbackLedger:
    """Журнал обратной связи по маршрутам (модель, класс, намерение).

    Хранит только счётчики и идентификаторы запросов, без текстов.
    """

    def __init__(self, attribution_window_s: float = DEFAULT_ATTRIBUTION_WINDOW_S) -> None:
        # TODO: attribution_window_s <= 0 -> ValueError
        # TODO: подготовить хранилища: запросы (request_id -> ключ маршрута и время), множество
        #       уже учтённых пар (request_id, signal), множество «недовольных» запросов по маршруту,
        #       счётчики выданных ответов и сигналов по маршруту
        # TODO: счётчики orphan_events и late_events начинаются с нуля (атрибуты с такими именами)
        ...

    def register(
        self,
        request_id: str,
        model: str,
        request_class: str,
        intent: str | None,
        at: float,
    ) -> RouteKey:
        # TODO: пустой request_id -> ValueError
        # TODO: intent None или пустая строка -> UNKNOWN_INTENT_KEY
        # TODO: повторная регистрация того же request_id — вернуть прежний ключ и ничего не считать
        #       (запрос не должен попасть в знаменатель дважды)
        # TODO: иначе запомнить запрос, увеличить число выданных ответов по ключу, вернуть RouteKey
        ...

    def record(self, event: FeedbackEvent) -> bool:
        # TODO: event.signal не из SIGNALS -> ValueError
        # TODO: request_id не зарегистрирован -> orphan_events += 1, вернуть False
        # TODO: event.at - время регистрации > attribution_window_s -> late_events += 1, вернуть False
        #       (ровно на границе окна — ещё учитываем)
        # TODO: пара (request_id, signal) уже учтена -> вернуть False (двойной клик на 👎 — один сигнал)
        # TODO: иначе увеличить счётчик сигнала по маршруту; если сигнал негативный — добавить запрос
        #       в множество «недовольных» этого маршрута (один раз); вернуть True
        ...

    def keys(self) -> list[RouteKey]:
        # TODO: все маршруты, по которым выдан хотя бы один ответ, отсортированные по (model, class, intent)
        ...

    def stats(self, key: RouteKey) -> RouteStats:
        # TODO: итоги по маршруту; неизвестный маршрут -> RouteStats с served = 0 и пустыми счётчиками
        # TODO: counts содержит ВСЕ сигналы из SIGNALS (нули тоже); вернуть копию, а не внутренний словарь
        ...

    def aggregate(self, *, model: str | None = None, request_class: str | None = None) -> RouteStats:
        # TODO: сложить итоги по всем маршрутам, подходящим под фильтр (None — «любой»);
        #       key итога: RouteKey(model or "*", request_class or "*", "*")
        # TODO: unhappy суммируется по маршрутам: один запрос принадлежит ровно одному маршруту
        ...

    def degraded_keys(
        self,
        baseline: Mapping[RouteKey, float],
        *,
        min_served: int = 200,
        margin: float = 0.02,
    ) -> list[RouteKey]:
        # TODO: маршруты, у которых served >= min_served и bad_rate > baseline[key] + margin (строго больше)
        # TODO: маршруты без базовой линии пропускаем (сравнивать не с чем); результат отсортирован
        ...


class ReformulationDetector:
    """Находит переформулировки: тот же пользователь задал похожий вопрос в течение окна."""

    def __init__(
        self,
        embed: Embedder,
        *,
        window_s: float = DEFAULT_REFORMULATION_WINDOW_S,
        similarity: float = DEFAULT_REFORMULATION_SIMILARITY,
        clock: Clock = time.monotonic,
    ) -> None:
        # TODO: window_s <= 0 или similarity вне (0, 1] -> ValueError
        # TODO: сохранить embed, window_s, similarity, clock; подготовить хранилище «последний запрос
        #       пользователя»: user_id -> (время, вектор, request_id). Тексты не храним, только вектор.
        ...

    def observe(self, user_id: str, request_id: str, text: str) -> str | None:
        # TODO: текст пуст после strip() -> None, состояние не менять
        # TODO: вектор = embed(text), один вызов embed на запрос; now = clock()
        # TODO: если у пользователя есть предыдущий запрос, now - его время <= window_s (граница включительно)
        #       и cosine(вектор, прежний вектор) >= similarity (граница включительно) -> результат — request_id
        #       ПРЕДЫДУЩЕГО запроса (его ответ не устроил); иначе None
        # TODO: в любом случае запомнить текущий запрос как «последний» пользователя (вектор, время, id)
        # TODO: не читать и не менять состояние других пользователей
        ...

    def prune(self) -> int:
        # TODO: удалить записи старше window_s по часам clock (граница включительно остаётся);
        #       вернуть число удалённых. Память не должна расти вместе с числом пользователей.
        ...


class FeedbackCollector:
    """Склейка: регистрирует ответ в журнале и ищет переформулировку предыдущего."""

    def __init__(self, ledger: FeedbackLedger, detector: ReformulationDetector, clock: Clock = time.monotonic) -> None:
        # TODO: сохранить ledger, detector, clock
        ...

    def on_request(
        self,
        user_id: str,
        request_id: str,
        text: str,
        *,
        model: str,
        request_class: str,
        intent: str | None = None,
    ) -> str | None:
        # TODO: at = clock(); ledger.register(request_id, model, request_class, intent, at)
        # TODO: previous = detector.observe(user_id, request_id, text)
        # TODO: previous не None -> ledger.record(FeedbackEvent(previous, SIGNAL_REFORMULATION, at))
        # TODO: вернуть previous (или None). Ошибка детектора не должна ронять запрос:
        #       logger.exception(...) и вернуть None
        ...

    def on_signal(self, request_id: str, signal: str) -> bool:
        # TODO: ledger.record(FeedbackEvent(request_id, signal, clock())) и вернуть его результат
        ...
