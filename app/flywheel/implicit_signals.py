from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable, Mapping, Optional, Protocol, Sequence

import numpy as np

from app.flywheel.feedback import RATING_DOWN, RATING_UP, FeedbackEvent

__all__ = [
    "EVT_USER_MESSAGE",
    "EVT_ASSISTANT_ANSWER",
    "EVT_COPY",
    "EVT_SOURCE_CLICK",
    "EVT_HANDOFF",
    "EVT_OPERATOR_SENT",
    "EVT_SESSION_END",
    "EVENT_KINDS",
    "SIG_REFORMULATION",
    "SIG_COPY",
    "SIG_SOURCE_CLICK",
    "SIG_ABANDONED",
    "SIG_ESCALATION",
    "SIG_DRAFT_EDIT",
    "SIG_DRAFT_ACCEPTED",
    "SIG_REPEAT_CONTACT",
    "SIG_EXPLICIT_UP",
    "SIG_EXPLICIT_DOWN",
    "SIGNAL_NAMES",
    "LABEL_RESOLVED",
    "LABEL_UNRESOLVED",
    "LABEL_UNCERTAIN",
    "DEFAULT_CAP",
    "SessionEvent",
    "Session",
    "ImplicitSignal",
    "EventClock",
    "ReformulationLike",
    "DetectorFactory",
    "ExtractorConfig",
    "normalize_text",
    "normalized_edit_distance",
    "draft_edit_signals",
    "SignalExtractor",
    "find_repeat_contacts",
    "FeedbackLookup",
    "collect_explicit",
    "SignalWeights",
    "DEFAULT_WEIGHTS",
    "OutcomeConfig",
    "Contribution",
    "SessionOutcome",
    "sigmoid",
    "aggregate_features",
    "OutcomeScorer",
    "evaluate_session",
    "signal_rates",
    "LabeledSession",
    "regularized_loss",
    "fit_weights",
    "brier_score",
]

logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------------------------
# Контракт события сессии
# ----------------------------------------------------------------------------------------

# Виды событий, которые продукт пишет в журнал сессии.
EVT_USER_MESSAGE = "user_message"          # пользователь написал вопрос (trace_id — трассировка ответа на него)
EVT_ASSISTANT_ANSWER = "assistant_answer"  # ассистент выдал ответ или черновик (trace_id — его трассировка)
EVT_COPY = "copy"                          # пользователь скопировал ответ
EVT_SOURCE_CLICK = "source_click"          # пользователь перешёл по ссылке на источник
EVT_HANDOFF = "handoff"                    # переключение на оператора или звонок в колл-центр
EVT_OPERATOR_SENT = "operator_sent"        # оператор отправил клиенту итоговый текст (text — что ушло клиенту)
EVT_SESSION_END = "session_end"            # сессия закрыта явно
EVENT_KINDS = (
    EVT_USER_MESSAGE,
    EVT_ASSISTANT_ANSWER,
    EVT_COPY,
    EVT_SOURCE_CLICK,
    EVT_HANDOFF,
    EVT_OPERATOR_SENT,
    EVT_SESSION_END,
)

# Имена сигналов. Порядок в SIGNAL_NAMES стабилен: по нему строятся признаки и вектора весов.
SIG_REFORMULATION = "reformulation"
SIG_COPY = "copy"
SIG_SOURCE_CLICK = "source_click"
SIG_ABANDONED = "abandoned"
SIG_ESCALATION = "escalation"
SIG_DRAFT_EDIT = "draft_edit"
SIG_DRAFT_ACCEPTED = "draft_accepted"
SIG_REPEAT_CONTACT = "repeat_contact"
SIG_EXPLICIT_UP = "explicit_up"
SIG_EXPLICIT_DOWN = "explicit_down"
SIGNAL_NAMES = (
    SIG_REFORMULATION,
    SIG_COPY,
    SIG_SOURCE_CLICK,
    SIG_ABANDONED,
    SIG_ESCALATION,
    SIG_DRAFT_EDIT,
    SIG_DRAFT_ACCEPTED,
    SIG_REPEAT_CONTACT,
    SIG_EXPLICIT_UP,
    SIG_EXPLICIT_DOWN,
)

# Метки исхода сессии.
LABEL_RESOLVED = "resolved"
LABEL_UNRESOLVED = "unresolved"
LABEL_UNCERTAIN = "uncertain"

DEFAULT_CAP = 1.0  # максимальное значение признака, если для сигнала не задан свой предел

Clock = Callable[[], float]


@dataclass(frozen=True)
class SessionEvent:
    """Готово: одно событие сессии. Время приходит из журнала, а не из datetime.now()."""

    kind: str
    at: float
    trace_id: str = ""
    text: str = ""

    def __post_init__(self) -> None:
        if self.kind not in EVENT_KINDS:
            raise ValueError(f"неизвестный вид события: {self.kind!r}")
        if not math.isfinite(self.at):
            raise ValueError("время события должно быть конечным числом")


@dataclass(frozen=True)
class Session:
    """Готово: сессия одного пользователя. События сортируются по времени (устойчиво)."""

    session_id: str
    user_id: str
    events: tuple[SessionEvent, ...]
    topic: str = ""  # намерение или тема обращения; пусто — тема неизвестна

    def __post_init__(self) -> None:
        if not self.session_id or not self.user_id:
            raise ValueError("session_id и user_id обязательны")
        if not self.events:
            raise ValueError("сессия без событий")
        object.__setattr__(self, "events", tuple(sorted(self.events, key=lambda e: e.at)))

    @property
    def started_at(self) -> float:
        return self.events[0].at

    @property
    def ended_at(self) -> float:
        return self.events[-1].at

    @property
    def trace_ids(self) -> tuple[str, ...]:
        seen: list[str] = []
        for e in self.events:
            if e.trace_id and e.trace_id not in seen:
                seen.append(e.trace_id)
        return tuple(seen)


@dataclass(frozen=True)
class ImplicitSignal:
    """Готово: один неявный сигнал о качестве ответа с идентификатором трассировки."""

    name: str
    at: float
    trace_id: str = ""
    strength: float = 1.0  # сила в [0, 1]; для draft_edit — расстояние правки
    detail: str = ""

    def __post_init__(self) -> None:
        if self.name not in SIGNAL_NAMES:
            raise ValueError(f"неизвестный сигнал: {self.name!r}")
        if not 0.0 <= self.strength <= 1.0:
            raise ValueError("strength должна быть в [0, 1]")

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "at": self.at,
            "trace_id": self.trace_id,
            "strength": self.strength,
            "detail": self.detail,
        }


class EventClock:
    """Готово: часы, которыми управляет код извлечения. Детектору нужны «текущие» часы,
    а в журнале время каждого события своё: перед вызовом детектора мы ставим now = event.at."""

    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


class ReformulationLike(Protocol):
    """Интерфейс, которому соответствует ReformulationDetector курса 5 (app/routing/feedback.py).

    observe возвращает request_id ПРЕДЫДУЩЕГО вопроса пользователя, если новый — его переформулировка.
    """

    def observe(self, user_id: str, request_id: str, text: str) -> str | None: ...


# Фабрика детектора: принимает часы и возвращает детектор, использующий их.
# Для курса 5: lambda clock: ReformulationDetector(embed, clock=clock)
DetectorFactory = Callable[[Callable[[], float]], ReformulationLike]


@dataclass(frozen=True)
class ExtractorConfig:
    idle_timeout_s: float = 1800.0   # сессия без событий дольше этого времени считается закрытой
    draft_accept_below: float = 0.05  # расстояние правки не больше порога — «отправлено как есть»

    def __post_init__(self) -> None:
        if self.idle_timeout_s <= 0:
            raise ValueError("idle_timeout_s должен быть > 0")
        if not 0.0 <= self.draft_accept_below < 1.0:
            raise ValueError("draft_accept_below должен быть в [0, 1)")


# ----------------------------------------------------------------------------------------
# Расстояние правки черновика
# ----------------------------------------------------------------------------------------


def normalize_text(text: str) -> str:
    """Готово: схлопывает пробелы и переводы строк, срезает края. Регистр сохраняется."""
    return " ".join(text.split())


def normalized_edit_distance(draft: str, final: str) -> float:
    """Нормированное расстояние Левенштейна между черновиком и итоговым текстом, в [0, 1]."""
    # TODO: оба текста пропустить через normalize_text
    # TODO: тексты равны -> 0.0; ровно один из них пуст -> 1.0
    # TODO: расстояние Левенштейна (вставка, удаление, замена символа — по 1) на двух строках
    #       динамического программирования, без сторонних библиотек
    # TODO: результат = расстояние / max(len(draft), len(final))
    ...


def draft_edit_signals(
    draft: str,
    final: str,
    *,
    trace_id: str,
    at: float,
    accept_below: float = 0.05,
) -> list[ImplicitSignal]:
    """Сигнал по итогам правки: отправлен ли черновик как есть или его переписали."""
    # TODO: черновик пуст после normalize_text -> [] (сравнивать не с чем)
    # TODO: d = normalized_edit_distance(draft, final)
    # TODO: d <= accept_below (граница включительно) -> один сигнал SIG_DRAFT_ACCEPTED, strength=1.0
    # TODO: иначе один сигнал SIG_DRAFT_EDIT со strength=d; в detail записать d с тремя знаками,
    #       например "distance=0.412". trace_id и at — из аргументов
    ...


# ----------------------------------------------------------------------------------------
# Извлечение сигналов из сессии
# ----------------------------------------------------------------------------------------


class SignalExtractor:
    """Превращает события одной сессии в неявные сигналы."""

    def __init__(
        self,
        detector_factory: DetectorFactory,
        config: ExtractorConfig | None = None,
        clock: Clock = time.time,
    ) -> None:
        # TODO: сохранить фабрику, config (по умолчанию ExtractorConfig()) и clock
        ...

    def extract(self, session: Session) -> tuple[ImplicitSignal, ...]:
        """Сигналы сессии, отсортированные по (at, name)."""
        # TODO: свежие EventClock и детектор на КАЖДУЮ сессию: detector = factory(event_clock);
        #       состояние детектора не должно переходить между сессиями
        # TODO: идти по session.events (они уже отсортированы по времени) и помнить:
        #       последний ответ ассистента (last_answer), последнее «диалоговое» событие среди
        #       user_message / assistant_answer / handoff / operator_sent (last_dialog),
        #       есть ли явный session_end, множества трасс с уже учтёнными copy и source_click,
        #       был ли уже учтён escalation
        # TODO: user_message: event_clock.now = event.at; request_id = event.trace_id или
        #       f"{session_id}#{индекс события}"; previous = detector.observe(user_id, request_id, text).
        #       previous не None -> SIG_REFORMULATION с trace_id=previous (плохим был ПРЕДЫДУЩИЙ ответ),
        #       at=event.at, detail=request_id. Исключение детектора: logger.exception и идти дальше
        #       (сбой детектора не ломает остальные сигналы)
        # TODO: copy и source_click — только если уже был ответ ассистента; trace_id = event.trace_id
        #       или trace_id последнего ответа; не больше одного сигнала каждого вида на трассу
        # TODO: handoff — SIG_ESCALATION только если до него был ответ ассистента (пользователь,
        #       сразу попросивший оператора, о качестве ответа ничего не сказал); trace_id последнего
        #       ответа; не больше одного escalation на сессию
        # TODO: operator_sent — если был ответ ассистента (черновик), добавить draft_edit_signals(
        #       черновик.text, event.text, trace_id=черновик.trace_id, at=event.at,
        #       accept_below=config.draft_accept_below)
        # TODO: abandoned: сессия закрыта (есть session_end ИЛИ clock() - session.ended_at >=
        #       config.idle_timeout_s) и последнее диалоговое событие — user_message (вопрос остался
        #       без ответа). Сигнал SIG_ABANDONED: at=session.ended_at, trace_id этого вопроса
        # TODO: вернуть tuple, отсортированный по (at, name)
        ...


def find_repeat_contacts(
    sessions: Iterable[Session],
    *,
    window_s: float = 7 * 24 * 3600.0,
) -> dict[str, tuple[ImplicitSignal, ...]]:
    """Повторное обращение по той же теме: сигнал вешается на ПРЕДЫДУЩУЮ сессию."""
    # TODO: window_s <= 0 -> ValueError
    # TODO: сессии без темы (topic пуст) пропустить; сгруппировать по (user_id, topic)
    # TODO: внутри группы отсортировать по (started_at, session_id) и взять соседние пары (prev, nxt)
    # TODO: пара — повтор, если 0 <= nxt.started_at - prev.ended_at <= window_s (обе границы включены);
    #       перекрывающиеся по времени сессии (разность < 0) повтором не считаются
    # TODO: сигнал SIG_REPEAT_CONTACT: at=nxt.started_at, trace_id=последняя трасса prev ("" если нет),
    #       detail=nxt.session_id. Ключ результата — prev.session_id
    # TODO: возвращать только сессии, у которых есть сигнал
    ...


# ----------------------------------------------------------------------------------------
# Явные оценки из урока 8.1
# ----------------------------------------------------------------------------------------


class FeedbackLookup(Protocol):
    """FeedbackStore урока 8.1 этому интерфейсу соответствует."""

    def for_trace(self, trace_id: str) -> Sequence[FeedbackEvent]: ...


def collect_explicit(feedback: FeedbackLookup, trace_ids: Iterable[str]) -> list[ImplicitSignal]:
    """Явные 👍/👎 по трассам сессии, приведённые к формату сигналов."""
    # TODO: для каждой ОТЛИЧНОЙ трассы (порядок первого появления) взять feedback.for_trace(trace_id)
    # TODO: RATING_UP -> SIG_EXPLICIT_UP, RATING_DOWN -> SIG_EXPLICIT_DOWN, другие оценки пропустить
    # TODO: ImplicitSignal(name, at=event.created_at, trace_id=trace_id, strength=1.0, detail=event.event_id)
    ...


# ----------------------------------------------------------------------------------------
# Оценка исхода сессии
# ----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SignalWeights:
    """Готово: вес каждого сигнала в логарифмических шансах «вопрос решён» и поправка на сдвиг.

    bias — логит исхода при отсутствии сигналов. caps — предел значения признака (по умолчанию 1).
    """

    bias: float
    weights: Mapping[str, float]
    caps: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in (*self.weights, *self.caps):
            if name not in SIGNAL_NAMES:
                raise ValueError(f"неизвестный сигнал: {name!r}")
        values = [self.bias, *self.weights.values(), *self.caps.values()]
        if not all(math.isfinite(v) for v in values):
            raise ValueError("веса должны быть конечными числами")
        if any(c <= 0 for c in self.caps.values()):
            raise ValueError("пределы признаков должны быть > 0")


# Стартовые веса «из головы». Это гипотеза, а не измерение: в production их заменяют результатом
# fit_weights по размеченным сессиям.
DEFAULT_WEIGHTS = SignalWeights(
    bias=0.6,
    weights={
        SIG_REFORMULATION: -0.9,
        SIG_COPY: 1.3,
        SIG_SOURCE_CLICK: 0.2,
        SIG_ABANDONED: -1.4,
        SIG_ESCALATION: -2.2,
        SIG_DRAFT_EDIT: -2.4,
        SIG_DRAFT_ACCEPTED: 1.6,
        SIG_REPEAT_CONTACT: -1.6,
        SIG_EXPLICIT_UP: 2.5,
        SIG_EXPLICIT_DOWN: -2.8,
    },
    caps={SIG_REFORMULATION: 3.0},
)


@dataclass(frozen=True)
class OutcomeConfig:
    resolved_at: float = 0.7        # p >= порога -> resolved
    unresolved_below: float = 0.35  # p < порога -> unresolved
    min_signals: int = 1            # сигналов меньше -> uncertain (тишина не равна успеху)

    def __post_init__(self) -> None:
        if not 0.0 < self.unresolved_below <= self.resolved_at < 1.0:
            raise ValueError("нужно 0 < unresolved_below <= resolved_at < 1")
        if self.min_signals < 0:
            raise ValueError("min_signals не может быть отрицательным")


@dataclass(frozen=True)
class Contribution:
    """Готово: вклад одного сигнала в логит исхода: value * weight."""

    name: str
    value: float
    weight: float

    @property
    def logit(self) -> float:
        return self.value * self.weight


@dataclass(frozen=True)
class SessionOutcome:
    """Готово: структурированная оценка исхода сессии — вход для замкнутого контура (урок 9.3)."""

    session_id: str
    trace_ids: tuple[str, ...]
    signals: tuple[ImplicitSignal, ...]
    contributions: tuple[Contribution, ...]
    p_resolved: float
    label: str

    @property
    def explanation(self) -> tuple[str, ...]:
        """Вклады по убыванию модуля: «escalation:-2.20»."""
        ranked = sorted(self.contributions, key=lambda c: (-abs(c.logit), c.name))
        return tuple(f"{c.name}:{c.logit:+.2f}" for c in ranked)

    def to_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "trace_ids": list(self.trace_ids),
            "signals": [s.to_dict() for s in self.signals],
            "contributions": [
                {"name": c.name, "value": c.value, "weight": c.weight, "logit": c.logit}
                for c in self.contributions
            ],
            "p_resolved": self.p_resolved,
            "label": self.label,
        }


def sigmoid(x: float) -> float:
    """Готово: численно устойчивая логистическая функция."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def aggregate_features(
    signals: Iterable[ImplicitSignal],
    caps: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """Признаки сессии: для каждого присутствующего сигнала — сумма сил, ограниченная пределом."""
    # TODO: суммировать strength по имени сигнала
    # TODO: значение = min(сумма, caps.get(name, DEFAULT_CAP))
    # TODO: в словаре только присутствующие сигналы, ключи в порядке SIGNAL_NAMES
    ...


class OutcomeScorer:
    """Взвешенная сумма сигналов -> вероятность, что вопрос решён, и метка."""

    def __init__(
        self,
        weights: SignalWeights = DEFAULT_WEIGHTS,
        config: OutcomeConfig | None = None,
    ) -> None:
        # TODO: сохранить weights и config (по умолчанию OutcomeConfig())
        ...

    def score(
        self,
        session_id: str,
        trace_ids: Sequence[str],
        signals: Iterable[ImplicitSignal],
    ) -> SessionOutcome:
        # TODO: signals превратить в tuple и отсортировать по (at, name)
        # TODO: features = aggregate_features(signals, weights.caps)
        # TODO: contributions — по одному Contribution на присутствующий признак, в порядке SIGNAL_NAMES;
        #       weight = weights.weights.get(name, 0.0)
        # TODO: logit = weights.bias + сумма вкладов; p_resolved = sigmoid(logit)
        # TODO: метка: число сигналов (не имён, а штук) < config.min_signals -> LABEL_UNCERTAIN;
        #       иначе p >= resolved_at -> LABEL_RESOLVED; p < unresolved_below -> LABEL_UNRESOLVED;
        #       иначе LABEL_UNCERTAIN
        # TODO: trace_ids сохранить как tuple
        ...


def evaluate_session(
    session: Session,
    extractor: SignalExtractor,
    scorer: OutcomeScorer,
    *,
    feedback: FeedbackLookup | None = None,
    extra_signals: Iterable[ImplicitSignal] = (),
) -> SessionOutcome:
    """Полный путь одной сессии: события -> сигналы -> явные оценки -> исход."""
    # TODO: signals = extractor.extract(session) + extra_signals (например, повторные обращения)
    # TODO: feedback не None -> добавить collect_explicit(feedback, session.trace_ids).
    #       Сбой хранилища отзывов не должен ронять оценку: logger.exception и идти дальше
    # TODO: вернуть scorer.score(session.session_id, session.trace_ids, signals)
    ...


def signal_rates(outcomes: Sequence[SessionOutcome]) -> dict[str, float]:
    """Доля сессий, в которых есть хотя бы один сигнал каждого вида (для сравнения до и после релиза)."""
    # TODO: словарь со ВСЕМИ именами из SIGNAL_NAMES; пустой список -> все нули
    # TODO: сессия с тремя переформулированиями считается один раз
    ...


# ----------------------------------------------------------------------------------------
# Калибровка весов по размеченным сессиям
# ----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class LabeledSession:
    """Готово: сигналы сессии и человеческая разметка исхода (resolved=True — вопрос решён)."""

    signals: tuple[ImplicitSignal, ...]
    resolved: bool


def _design_matrix(
    samples: Sequence[LabeledSession],
    names: Sequence[str],
    caps: Mapping[str, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Готово: матрица признаков (n x k) и вектор меток (n)."""
    x = np.zeros((len(samples), len(names)), dtype=float)
    y = np.zeros(len(samples), dtype=float)
    for i, sample in enumerate(samples):
        feats = aggregate_features(sample.signals, caps)
        for j, name in enumerate(names):
            x[i, j] = feats.get(name, 0.0)
        y[i] = 1.0 if sample.resolved else 0.0
    return x, y


def regularized_loss(samples: Sequence[LabeledSession], weights: SignalWeights, l2: float = 1.0) -> float:
    """Готово: средний log-loss + l2 / (2n) * сумма квадратов весов (смещение bias не штрафуется)."""
    names = list(weights.weights)
    x, y = _design_matrix(samples, names, weights.caps)
    w = np.array([weights.weights[n] for n in names], dtype=float)
    z = x @ w + weights.bias
    p = np.clip(1.0 / (1.0 + np.exp(-z)), 1e-12, 1.0 - 1e-12)
    n = len(samples)
    ll = -np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
    return float(ll + l2 / (2.0 * n) * float(w @ w))


def fit_weights(
    samples: Sequence[LabeledSession],
    *,
    names: Sequence[str] | None = None,
    caps: Mapping[str, float] | None = None,
    l2: float = 1.0,
    lr: float = 0.5,
    epochs: int = 3000,
) -> SignalWeights:
    """Логистическая регрессия на размеченных сессиях: полный градиентный спуск, numpy."""
    # TODO: samples пуст -> ValueError; в разметке только один класс (все решены или все нет) -> ValueError
    # TODO: l2 < 0, lr <= 0 или epochs <= 0 -> ValueError
    # TODO: caps по умолчанию {}; names по умолчанию — имена сигналов, встречающиеся хотя бы в одной
    #       сессии, в порядке SIGNAL_NAMES; x, y = _design_matrix(samples, names, caps)
    # TODO: начать с нулевых w и b = 0; на каждой из epochs итераций:
    #       p = sigmoid(x @ w + b); grad_w = x.T @ (p - y) / n + l2 * w / n; grad_b = mean(p - y);
    #       w -= lr * grad_w; b -= lr * grad_b   (bias НЕ регуляризуется)
    # TODO: вернуть SignalWeights(bias=b, weights={имя: вес}, caps=dict(caps))
    # Подсказка: сигмоиду для массива считайте через np.exp; функция sigmoid выше работает с числом.
    ...


def brier_score(probs: Sequence[float], outcomes: Sequence[bool]) -> float:
    """Готово: средний квадрат ошибки вероятности (меньше — лучше)."""
    if len(probs) != len(outcomes) or not probs:
        raise ValueError("нужны непустые списки одинаковой длины")
    return sum((p - (1.0 if o else 0.0)) ** 2 for p, o in zip(probs, outcomes)) / len(probs)
