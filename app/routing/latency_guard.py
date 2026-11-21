from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from app.routing.latency_metrics import DEFAULT_BUCKETS, LatencyHistogram


__all__ = [
    "ACTION_KEEP",
    "ACTION_REROUTE",
    "ACTION_SHED",
    "PRIORITY_NORMAL",
    "PRIORITY_LOW",
    "DEADLINE_HEADER",
    "DeadlineExceeded",
    "Deadline",
    "SlidingWindowLatency",
    "ConcurrencyLimiter",
    "GuardConfig",
    "GuardDecision",
    "LatencyGuard",
    "HedgeBudget",
]

# Решение защиты по задержке для одного запроса (урок 4.4).
ACTION_KEEP = "keep"          # идти к выбранной маршрутизатором модели
ACTION_REROUTE = "reroute"    # идти к другой модели из списка замен
ACTION_SHED = "shed"          # не обслуживать: отказать сразу, не занимая слот и не тратя токены

PRIORITY_NORMAL = "normal"
PRIORITY_LOW = "low"          # пакетные выгрузки, повторы, фоновые запросы: отсекаются первыми

# Заголовок, которым оставшееся время передаётся между сервисами (миллисекунды, целое число).
DEADLINE_HEADER = "X-Deadline-Ms"


class DeadlineExceeded(Exception):
    """Крайний срок уже наступил (или не оставляет времени на следующую стадию)."""


class Deadline:
    """Крайний срок запроса: один момент времени, который передаётся по всем стадиям.

    Хранит абсолютный момент окончания по внедряемым часам, а не «оставшиеся секунды»: тогда любая стадия
    видит актуальный остаток, не пересчитывая время предыдущих стадий.
    """

    def __init__(self, expires_at: float, clock: Callable[[], float]) -> None:
        # TODO: сохранить expires_at и clock
        ...

    @classmethod
    def from_budget(cls, total_s: float, clock: Callable[[], float], elapsed_s: float = 0.0) -> Deadline:
        # TODO: крайний срок = clock() + total_s - elapsed_s (elapsed_s — сколько уже прошло с начала запроса).
        #       total_s <= 0, elapsed_s < 0 или NaN -> ValueError
        ...

    def remaining(self) -> float:
        # TODO: сколько секунд осталось, не меньше 0.0
        ...

    def expired(self) -> bool:
        # TODO: True, если remaining() == 0 (остаток, равный нулю, — срок наступил)
        ...

    def timeout_for(self, reserve_s: float = 0.0, cap_s: float | None = None) -> float:
        # TODO: таймаут для вызова стадии: remaining() - reserve_s (reserve_s — время на стадии ПОСЛЕ вызова,
        #       например полную проверку), но не больше cap_s, если он задан.
        #       Результат <= 0 -> DeadlineExceeded. Отрицательные reserve_s или cap_s <= 0 -> ValueError
        ...

    def to_header(self) -> str:
        # TODO: остаток в миллисекундах, целое число в виде строки, округлить вниз (int(remaining * 1000))
        ...

    @classmethod
    def from_header(cls, value: str, clock: Callable[[], float]) -> Deadline:
        # TODO: разобрать значение заголовка DEADLINE_HEADER; не число, NaN, бесконечность или отрицательное -> ValueError.
        #       Крайний срок = clock() + миллисекунды / 1000. Ноль допустим: срок уже наступил
        ...


class SlidingWindowLatency:
    """Задержки по провайдерам в скользящем окне.

    Окно состоит из подокон длиной slot_s; в каждом подокне — гистограмма из урока 4.2 (LatencyHistogram).
    Перцентиль окна считается слиянием гистограмм подокон, а устаревшие подокна отбрасываются целиком.
    """

    def __init__(
        self,
        clock: Callable[[], float],
        window_s: float = 120.0,
        slot_s: float = 10.0,
        min_samples: int = 20,
        bounds: Sequence[float] = DEFAULT_BUCKETS,
    ) -> None:
        # TODO: window_s <= 0, slot_s <= 0, slot_s > window_s или min_samples < 1 -> ValueError
        # TODO: число подокон n_slots = ceil(window_s / slot_s); хранить для каждого провайдера словарь
        #       «номер подокна -> (гистограмма, число таймаутов)», номер подокна = floor(clock() / slot_s)
        ...

    def observe(self, provider: str, seconds: float, timed_out: bool = False) -> None:
        # TODO: записать задержку в подокно текущего момента. seconds < 0, NaN или бесконечность -> ValueError.
        #       Если вызов оборвали по таймауту, записывайте то время, которое ждали (timed_out=True): иначе самые
        #       медленные запросы выпадут из статистики и p95 покажет «всё хорошо» (ошибка выжившего, урок 4.2)
        # TODO: заодно удалить подокна, вышедшие за окно
        ...

    def count(self, provider: str) -> int:
        # TODO: число наблюдений провайдера в окне. В окно входят подокна с номерами > текущий - n_slots
        #       (подокно с наблюдением в момент t выпадает, когда с начала его подокна прошло n_slots * slot_s)
        #       Неизвестный провайдер -> 0
        ...

    def quantile(self, provider: str, q: float) -> float | None:
        # TODO: перцентиль q окна (слияние гистограмм подокон через LatencyHistogram.merge и .quantile).
        #       Наблюдений меньше min_samples (или провайдер неизвестен) -> None: «данных мало, судить рано»
        ...

    def timeout_share(self, provider: str) -> float | None:
        # TODO: доля вызовов, оборванных по таймауту, среди наблюдений окна; None, если наблюдений меньше min_samples
        ...


class ConcurrencyLimiter:
    """Ограничение параллелизма к одному провайдеру. Только учёт: сами ожидания и вызовы делает вызывающий код."""

    def __init__(self, limit: int, max_waiting: int = 0) -> None:
        # TODO: limit < 1 или max_waiting < 0 -> ValueError; счётчики занятых слотов и ожидающих — с нуля
        ...

    @property
    def in_flight(self) -> int:
        # TODO: сколько слотов занято сейчас
        ...

    @property
    def waiting(self) -> int:
        # TODO: сколько запросов стоит в нашей очереди перед слотом
        ...

    @property
    def utilization(self) -> float:
        # TODO: in_flight / limit
        ...

    def try_acquire(self) -> bool:
        # TODO: если есть свободный слот — занять и вернуть True, иначе False (не ждать!)
        ...

    def release(self) -> None:
        # TODO: освободить слот; если занятых нет -> ValueError
        ...

    def enter_queue(self) -> bool:
        # TODO: встать в очередь, если waiting < max_waiting (вернуть True), иначе False
        ...

    def leave_queue(self) -> None:
        # TODO: выйти из очереди (получили слот или отказались ждать); если очередь пуста -> ValueError
        ...

    def expected_wait(self, mean_hold_s: float) -> float:
        # TODO: ожидаемое ожидание слота новым запросом по закону Литтла.
        #       Есть свободный слот и никого в очереди -> 0.0.
        #       Иначе (waiting + 1) * mean_hold_s / limit: слоты освобождаются со скоростью limit / mean_hold_s в секунду,
        #       а перед нами waiting запросов. mean_hold_s <= 0 -> ValueError
        ...

    def can_wait(self, remaining_s: float, service_s: float, mean_hold_s: float) -> bool:
        # TODO: допуск с учётом крайнего срока: можно ли принять запрос?
        #       Слот свободен сразу (expected_wait == 0): достаточно service_s <= remaining_s.
        #       Иначе нужно ещё место в очереди (waiting < max_waiting) и expected_wait + service_s <= remaining_s.
        #       Равенство — «успеваем»
        ...


@dataclass(frozen=True)
class GuardConfig:
    reroute_quantile: float = 0.5            # по какому перцентилю окна судим о замедлении (медиана: см. урок)
    exit_ratio: float = 0.7                  # вернуться к провайдеру, когда перцентиль <= exit_ratio * остаток
    low_priority_max_utilization: float = 0.75   # низкоприоритетные не допускаются, если занято больше этой доли слотов
    probe_every: int = 0                     # каждый N-й запрос при замедлении идёт к провайдеру как проба; 0 — выключено
    default_service_s: dict[str, float] = field(
        default_factory=lambda: {"small-local": 1.0, "mid-domestic": 3.0, "strong-default": 4.0}
    )  # оценка времени вызова, пока в окне мало данных


@dataclass(frozen=True)
class GuardDecision:
    action: str          # ACTION_KEEP / ACTION_REROUTE / ACTION_SHED
    model: str           # куда идти (при ACTION_SHED — исходная модель)
    reason: str          # "ok", "probe", "slow_provider", "no_capacity", "low_priority_busy", "deadline_expired", "no_route_fits"
    wait_s: float = 0.0  # сколько ждать слот перед вызовом (0.0, если слот свободен)


class LatencyGuard:
    """Решает по каждому запросу: оставить маршрут, заменить модель или отсечь запрос."""

    def __init__(
        self,
        window: SlidingWindowLatency,
        limiters: dict[str, ConcurrencyLimiter],
        alternatives: dict[str, Sequence[str]],
        config: GuardConfig | None = None,
    ) -> None:
        # TODO: сохранить аргументы (config по умолчанию — GuardConfig()), множество «замедленных» моделей
        #       и счётчик для проб
        ...

    def decide(
        self,
        model: str,
        deadline: Deadline,
        reserve_s: float = 0.0,
        priority: str = PRIORITY_NORMAL,
    ) -> GuardDecision:
        # TODO: model не из limiters -> ValueError
        # TODO: остаток = deadline.remaining() - reserve_s; остаток <= 0 -> отсечь: ACTION_SHED, причина "deadline_expired"
        # TODO: если model помечена замедленной и probe_every > 0: каждый probe_every-й вызов (считать только такие
        #       вызовы) -> ACTION_KEEP, причина "probe". Без проб замедленная модель не получит новых данных
        #       и окно никогда не покажет, что провайдер выздоровел
        # TODO: кандидаты по порядку: model, затем alternatives.get(model, ()). Для каждого проверить _unfit_reason;
        #       первый подходящий: ACTION_KEEP (если это model, причина "ok") или ACTION_REROUTE
        #       (причина — почему не подошла model). wait_s — limiter.expected_wait(оценка времени вызова)
        # TODO: ни один кандидат не подходит -> ACTION_SHED, причина "no_route_fits"
        ...

    def _service_estimate(self, model: str) -> float:
        # TODO: перцентиль reroute_quantile окна для model, а если данных мало — default_service_s[model]
        #       (модели нет и там -> 1.0)
        ...

    def _unfit_reason(self, model: str, remaining_s: float, priority: str) -> str | None:
        # TODO: вернуть None, если модель подходит, иначе причину отказа:
        #   1. Перцентиль окна (reroute_quantile) известен и > remaining_s: пометить модель замедленной,
        #      причина "slow_provider".
        #   2. Модель помечена замедленной (гистерезис): если перцентиль известен и <= exit_ratio * remaining_s —
        #      снять пометку; иначе (выше или данных нет) причина "slow_provider".
        #   3. priority == PRIORITY_LOW и limiter.utilization > low_priority_max_utilization -> "low_priority_busy".
        #   4. Не limiter.can_wait(remaining_s, оценка, оценка) -> "no_capacity".
        ...


class HedgeBudget:
    """Бюджет страхующих запросов: не больше max_share от числа запросов (дубль стоит денег и нагружает вторую очередь)."""

    def __init__(self, max_share: float = 0.05) -> None:
        # TODO: max_share вне (0, 1] -> ValueError; счётчики запросов и выданных разрешений — с нуля
        ...

    def register_request(self) -> None:
        # TODO: учесть ещё один запрос
        ...

    def allow_hedge(self) -> bool:
        # TODO: разрешить страховку, если (выдано + 1) <= max_share * число_запросов (с допуском 1e-9 на float);
        #       при разрешении увеличить счётчик выданных. Иначе False, счётчик не менять
        ...

    @property
    def share(self) -> float:
        # TODO: выдано / запросов (0.0, если запросов нет)
        ...
