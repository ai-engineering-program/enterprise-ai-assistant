from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Mapping, Optional, Sequence

__all__ = [
    "ClockFn",
    "DAY_SECONDS",
    "DEFAULT_CONFIDENCE_THRESHOLD",
    "DEFAULT_RISK_THRESHOLD",
    "DEFAULT_SPOT_CHECK_RATE",
    "DEFAULT_SLA_SECONDS",
    "MIN_TIME_LEFT_SECONDS",
    "MIN_VALUE_RUB",
    "REASON_LOW_CONFIDENCE",
    "REASON_HIGH_RISK",
    "REASON_SPOT_CHECK",
    "REASON_FORCED",
    "REASONS",
    "VERDICT_APPROVE",
    "VERDICT_REJECT",
    "FLAG_LOW_GOLDEN_ACCURACY",
    "FLAG_RUBBER_STAMP",
    "UnknownReviewerError",
    "UnknownAssignmentError",
    "DuplicateItemError",
    "ReviewItem",
    "ReviewPolicy",
    "Reviewer",
    "ReviewTicket",
    "Assignment",
    "ReviewResult",
    "ReviewerStats",
    "ReviewerFlag",
    "QueueStats",
    "priority_score",
    "fit_confidence_threshold",
    "expected_wait_seconds",
    "cohens_kappa",
    "ReviewQueue",
]

ClockFn = Callable[[], float]

DAY_SECONDS = 86_400.0

DEFAULT_CONFIDENCE_THRESHOLD = 0.7    # уверенность ниже порога -> на проверку
DEFAULT_RISK_THRESHOLD = 0.8          # риск не ниже порога -> на проверку, какой бы ни была уверенность
DEFAULT_SPOT_CHECK_RATE = 0.05        # доля контрольной выборки среди «уверенных» ответов
DEFAULT_SLA_SECONDS = 4 * 3600.0      # срок проверки по умолчанию

MIN_TIME_LEFT_SECONDS = 60.0          # нижняя граница «времени до дедлайна» в формуле приоритета
MIN_VALUE_RUB = 1.0                   # базовая «ценность» элемента: задачи без цены ошибки упорядочиваются по SLA

# Почему элемент попал в очередь.
REASON_LOW_CONFIDENCE = "low_confidence"
REASON_HIGH_RISK = "high_risk"
REASON_SPOT_CHECK = "spot_check"
REASON_FORCED = "forced"              # поставлен вызывающим кодом напрямую (например, задача разметки)
REASONS = (REASON_LOW_CONFIDENCE, REASON_HIGH_RISK, REASON_SPOT_CHECK, REASON_FORCED)

VERDICT_APPROVE = "approve"
VERDICT_REJECT = "reject"

# Подозрения в адрес ревьюера.
FLAG_LOW_GOLDEN_ACCURACY = "low_golden_accuracy"
FLAG_RUBBER_STAMP = "rubber_stamp"


class UnknownReviewerError(KeyError):
    """Ревьюер не зарегистрирован в очереди."""


class UnknownAssignmentError(KeyError):
    """Выдачи с таким id нет или она уже завершена/возвращена в очередь."""


class DuplicateItemError(ValueError):
    """Элемент с таким item_id уже стоит в очереди."""


# --------------------------------------------------------------------------
# Типы (готово, не менять)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ReviewItem:
    """Что угодно, что должен проверить человек: ответ ассистента или пример для разметки."""

    item_id: str
    payload: str                              # текст, который увидит ревьюер
    confidence: float = 1.0                   # уверенность системы в своём ответе, 0..1
    risk: float = 0.0                         # риск ошибки для бизнеса, 0..1
    error_cost_rub: float = 0.0               # во сколько обойдётся пропущенная ошибка
    skill: str = ""                           # нужная компетенция («legal», «billing»); пусто = подойдёт любой
    sla_seconds: float = DEFAULT_SLA_SECONDS  # срок проверки с момента постановки в очередь
    kind: str = "answer"                      # «answer», «label» и т.п. — очередь на это не смотрит
    reviews_required: int = 1                 # сколько независимых проверок нужно
    metadata: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.item_id:
            raise ValueError("ReviewItem.item_id не может быть пустым")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("ReviewItem.confidence должна быть в диапазоне [0, 1]")
        if not 0.0 <= self.risk <= 1.0:
            raise ValueError("ReviewItem.risk должен быть в диапазоне [0, 1]")
        if self.error_cost_rub < 0:
            raise ValueError("ReviewItem.error_cost_rub не может быть отрицательной")
        if self.sla_seconds <= 0:
            raise ValueError("ReviewItem.sla_seconds должен быть положительным")
        if self.reviews_required < 1:
            raise ValueError("ReviewItem.reviews_required должен быть не меньше 1")


@dataclass(frozen=True)
class Reviewer:
    reviewer_id: str
    skills: frozenset[str] = frozenset()
    daily_capacity: int = 50                  # сколько выдач в сутки (включая золотые задания)

    def __post_init__(self) -> None:
        if not self.reviewer_id:
            raise ValueError("Reviewer.reviewer_id не может быть пустым")
        if self.daily_capacity < 0:
            raise ValueError("Reviewer.daily_capacity не может быть отрицательной")

    def can_review(self, item: ReviewItem) -> bool:
        return not item.skill or item.skill in self.skills


@dataclass(frozen=True)
class ReviewPolicy:
    """Правило отбора: что отправлять на проверку человеку."""

    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD
    risk_threshold: float = DEFAULT_RISK_THRESHOLD
    spot_check_rate: float = DEFAULT_SPOT_CHECK_RATE

    def __post_init__(self) -> None:
        for name in ("confidence_threshold", "risk_threshold", "spot_check_rate"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"ReviewPolicy.{name} должен быть в диапазоне [0, 1]")

    def decide(self, item: ReviewItem, rng: random.Random) -> Optional[str]:
        """Вернуть REASON_* или None, если элемент можно выдать клиенту без проверки.

        Порядок: риск, затем низкая уверенность, затем контрольная выборка.
        rng.random() вызывается ровно один раз и только если по риску и уверенности
        элемент отбирать не нужно.
        """
        # TODO: вернуть REASON_HIGH_RISK, REASON_LOW_CONFIDENCE, REASON_SPOT_CHECK или None.
        # Порядок проверок: риск (>= порога), уверенность (< порога), контрольная выборка.
        # rng.random() вызывать ровно один раз и только если элемент не отобран по риску и уверенности.
        raise NotImplementedError


@dataclass(frozen=True)
class ReviewTicket:
    """Снимок поставленного в очередь элемента."""

    item: ReviewItem
    reason: str
    enqueued_at: float
    deadline: float


@dataclass(frozen=True)
class Assignment:
    """Что видит ревьюер: золотое задание неотличимо от обычного."""

    assignment_id: str
    reviewer_id: str
    item: ReviewItem
    assigned_at: float
    deadline: float


@dataclass(frozen=True)
class ReviewResult:
    item: ReviewItem
    reason: str
    verdicts: tuple[tuple[str, str], ...]     # (reviewer_id, вердикт), отсортировано по reviewer_id
    consensus: Optional[str]                  # вердикт большинства; None при ничьей
    unanimous: bool
    enqueued_at: float
    completed_at: float
    sla_met: bool

    @property
    def wait_seconds(self) -> float:
        return self.completed_at - self.enqueued_at


@dataclass(frozen=True)
class ReviewerStats:
    reviewer_id: str
    reviews: int                              # обычные проверки (без золотых заданий)
    approvals: int                            # из них с вердиктом approve_verdict
    approval_rate: Optional[float]            # None, если обычных проверок нет
    golden_total: int
    golden_correct: int
    golden_accuracy: Optional[float]          # None, если золотых заданий не было
    mean_seconds: Optional[float]             # среднее время от выдачи до вердикта, по всем выдачам


@dataclass(frozen=True)
class ReviewerFlag:
    reviewer_id: str
    flag: str                                 # FLAG_*


@dataclass(frozen=True)
class QueueStats:
    waiting: int                              # элементы, которым ещё нужна выдача
    in_progress: int                          # выдано и не завершено
    sla_breached: int                         # из ожидающих: срок уже истёк
    oldest_wait_seconds: float                # самая долгая очередь среди ожидающих
    remaining_capacity_today: int             # сколько выдач ещё осталось у всех ревьюеров


# --------------------------------------------------------------------------
# Чистые функции
# --------------------------------------------------------------------------


def priority_score(item: ReviewItem, deadline: float, now: float) -> float:
    """Чем больше, тем раньше выдавать.

    value = (1 + risk) * (MIN_VALUE_RUB + error_cost_rub * (1 - confidence))
    time_left = max(deadline - now, MIN_TIME_LEFT_SECONDS)
    score = value / time_left
    """
    # TODO: value = (1 + risk) * (MIN_VALUE_RUB + error_cost_rub * (1 - confidence))
    #       time_left = max(deadline - now, MIN_TIME_LEFT_SECONDS)
    #       вернуть value / time_left
    raise NotImplementedError


def fit_confidence_threshold(
    confidences: Sequence[float],
    capacity: int,
    *,
    spot_check_rate: float = DEFAULT_SPOT_CHECK_RATE,
    max_threshold: float = 1.0,
) -> float:
    """Порог уверенности, при котором за период на проверку уйдёт не больше `capacity` элементов.

    Контрольная выборка резервируется первой: round(spot_check_rate * N) мест.
    На элементы с уверенностью ниже порога остаётся budget = capacity - reserved.
    """
    # TODO: reserved = round(spot_check_rate * N) мест отдать контрольной выборке;
    #       budget = capacity - reserved; budget <= 0 -> 0.0; budget >= N -> max_threshold;
    #       иначе (budget+1)-я по возрастанию уверенность, но не больше max_threshold.
    #       capacity < 0 -> ValueError.
    raise NotImplementedError


def expected_wait_seconds(backlog: int, capacity_per_day: float) -> float:
    """Сколько ждёт новый элемент при FIFO: backlog / пропускная способность."""
    # TODO: backlog <= 0 -> 0.0; capacity_per_day <= 0 -> math.inf;
    #       иначе backlog / capacity_per_day * DAY_SECONDS.
    raise NotImplementedError


def cohens_kappa(labels_a: Sequence[str], labels_b: Sequence[str]) -> float:
    """Согласие двух ревьюеров с поправкой на случайное совпадение."""
    # TODO: p_o — доля совпадений, p_e = sum_k (n_a[k] * n_b[k]) / n^2, kappa = (p_o - p_e) / (1 - p_e).
    #       Разная длина или пустые входы -> ValueError. Если p_e == 1: 1.0 при p_o == 1, иначе 0.0.
    raise NotImplementedError


# --------------------------------------------------------------------------
# Очередь
# --------------------------------------------------------------------------


@dataclass
class _TicketState:
    item: ReviewItem
    reason: str
    enqueued_at: float
    deadline: float
    verdicts: dict[str, str] = field(default_factory=dict)
    active: set[str] = field(default_factory=set)

    def open_slots(self) -> int:
        return self.item.reviews_required - len(self.verdicts) - len(self.active)


@dataclass
class _ActiveAssignment:
    assignment: Assignment
    golden_label: Optional[str] = None        # None -> обычная выдача

    @property
    def is_golden(self) -> bool:
        return self.golden_label is not None


@dataclass
class _ReviewerState:
    reviewer: Reviewer
    day: int = -1
    used_today: int = 0
    normal_since_golden: int = 0
    seen_golden: set[str] = field(default_factory=set)
    reviews: int = 0
    approvals: int = 0
    golden_total: int = 0
    golden_correct: int = 0
    seconds_total: float = 0.0
    completions: int = 0


class ReviewQueue:
    def __init__(
        self,
        clock: ClockFn,
        policy: Optional[ReviewPolicy] = None,
        rng: Optional[random.Random] = None,
        *,
        golden_every: int = 0,
    ) -> None:
        if golden_every < 0:
            raise ValueError("golden_every не может быть отрицательным")
        self._clock = clock
        self.policy = policy or ReviewPolicy()
        self._rng = rng or random.Random(0)
        self._golden_every = golden_every
        self._tickets: dict[str, _TicketState] = {}
        self._reviewers: dict[str, _ReviewerState] = {}
        self._active: dict[str, _ActiveAssignment] = {}
        self._golden: list[tuple[ReviewItem, str]] = []
        self._history: dict[str, dict[str, str]] = {}   # item_id -> {reviewer_id: verdict}
        self._counter = 0

    # --- регистрация ----------------------------------------------------

    def add_reviewer(self, reviewer: Reviewer) -> None:
        # TODO: зарегистрировать ревьюера (повторная регистрация сбрасывает его состояние).
        raise NotImplementedError

    def register_golden(self, item: ReviewItem, correct_verdict: str) -> None:
        """Золотое задание: известный правильный вердикт, ревьюер о нём не знает."""
        # TODO: пустой correct_verdict -> ValueError; иначе запомнить пару (item, correct_verdict).
        raise NotImplementedError

    # --- постановка -----------------------------------------------------

    def submit(self, item: ReviewItem, *, force: bool = False) -> Optional[ReviewTicket]:
        """Решить по политике (или принудительно) и поставить в очередь.

        None — проверка не нужна. DuplicateItemError — item_id уже в очереди
        (проверяется до обращения к rng).
        """
        # TODO: 1) item_id уже в очереди -> DuplicateItemError (до обращения к rng);
        #       2) причина: REASON_FORCED при force, иначе self.policy.decide(item, self._rng);
        #       3) причина None -> вернуть None; иначе создать _TicketState (deadline = now + sla_seconds),
        #          положить в self._tickets и вернуть ReviewTicket.
        raise NotImplementedError

    # --- выдача ---------------------------------------------------------

    def next_for(self, reviewer_id: str) -> Optional[Assignment]:
        # TODO: 1) неизвестный ревьюер -> UnknownReviewerError (self._reviewer_state);
        #       2) self._roll_day; ёмкость исчерпана -> None;
        #       3) если golden_every > 0 и normal_since_golden >= golden_every: первое подходящее по навыку
        #          золотое задание, которое ревьюер ещё не видел -> выдать через self._issue(golden_label=...),
        #          добавить в seen_golden, обнулить normal_since_golden;
        #       4) иначе среди тикетов со свободными местами (open_slots() > 0), которые этот ревьюер
        #          ещё не проверял и не держит, и подходящих по навыку — максимум по ключу
        #          (-priority_score, deadline, item_id); выдать, добавить в state.active,
        #          увеличить normal_since_golden; ничего нет -> None.
        raise NotImplementedError

    def complete(self, assignment_id: str, verdict: str) -> Optional[ReviewResult]:
        """Принять вердикт. Результат — когда набрано нужное число проверок, иначе None.

        Для золотых заданий всегда None: они влияют только на статистику ревьюера.
        """
        # TODO: пустой verdict -> ValueError; неизвестная выдача -> UnknownAssignmentError;
        #       обновить время и completions ревьюера; золотая выдача: golden_total/golden_correct, вернуть None;
        #       обычная: записать вердикт в тикет и в self._history, обновить reviews/approvals;
        #       набрано reviews_required вердиктов -> удалить тикет и вернуть ReviewResult
        #       (consensus — большинство, при ничьей None; sla_met = now <= deadline), иначе None.
        raise NotImplementedError

    def reclaim_stale(self, max_hold_seconds: float) -> tuple[str, ...]:
        """Вернуть в очередь выдачи, которые держат дольше max_hold_seconds. Ёмкость не возвращается."""
        # TODO: выдачи старше max_hold_seconds (строго) вернуть в очередь: убрать из self._active,
        #       обычную — из state.active тикета, золотую — из seen_golden ревьюера.
        #       Вернуть отсортированный кортеж assignment_id. Ёмкость не возвращать.
        raise NotImplementedError

    # --- наблюдаемость ----------------------------------------------------

    def stats(self) -> QueueStats:
        # TODO: waiting — тикеты с open_slots() > 0; in_progress — len(self._active);
        #       sla_breached — из ожидающих те, у кого now > deadline;
        #       oldest_wait_seconds — максимум now - enqueued_at по ожидающим (или 0.0);
        #       remaining_capacity_today — сумма остатков суточной ёмкости (после self._roll_day).
        raise NotImplementedError

    def reviewer_stats(self, reviewer_id: str) -> ReviewerStats:
        # TODO: собрать ReviewerStats из _ReviewerState; доли и среднее — None, если знаменатель 0.
        raise NotImplementedError

    def flag_reviewers(
        self,
        *,
        min_golden: int = 5,
        min_golden_accuracy: float = 0.8,
        min_reviews: int = 20,
        max_approval_rate: float = 0.95,
    ) -> tuple[ReviewerFlag, ...]:
        # TODO: по ревьюерам в порядке reviewer_id:
        #       FLAG_LOW_GOLDEN_ACCURACY — golden_total >= min_golden и golden_accuracy < min_golden_accuracy;
        #       FLAG_RUBBER_STAMP — reviews >= min_reviews и approval_rate >= max_approval_rate.
        #       Сначала флаг точности, потом флаг одобрения.
        raise NotImplementedError

    def agreement(self, reviewer_a: str, reviewer_b: str) -> Optional[float]:
        """Каппа Коэна по элементам, которые проверили оба; None, если общих нет."""
        # TODO: каппа Коэна по элементам из self._history, которые проверили оба ревьюера
        #       (порядок — по item_id); общих элементов нет -> None.
        raise NotImplementedError

    # --- внутреннее -------------------------------------------------------

    def _reviewer_state(self, reviewer_id: str) -> _ReviewerState:
        try:
            return self._reviewers[reviewer_id]
        except KeyError:
            raise UnknownReviewerError(reviewer_id) from None

    @staticmethod
    def _roll_day(rs: _ReviewerState, now: float) -> None:
        day = int(now // DAY_SECONDS)
        if rs.day != day:
            rs.day = day
            rs.used_today = 0

    def _issue(
        self,
        rs: _ReviewerState,
        item: ReviewItem,
        deadline: float,
        now: float,
        *,
        golden_label: Optional[str],
    ) -> Assignment:
        self._counter += 1
        assignment = Assignment(
            assignment_id=f"A{self._counter}",
            reviewer_id=rs.reviewer.reviewer_id,
            item=item,
            assigned_at=now,
            deadline=deadline,
        )
        self._active[assignment.assignment_id] = _ActiveAssignment(assignment, golden_label)
        rs.used_today += 1
        return assignment
