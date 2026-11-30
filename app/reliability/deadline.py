from __future__ import annotations

import asyncio
import contextvars
import functools
import math
import time
from collections.abc import Awaitable, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, TypeVar

from app.reliability.vtime import ClockFn
from app.routing.latency_guard import DEADLINE_HEADER, DeadlineExceeded


__all__ = [
    "DEADLINE_HEADER",
    "MIN_STAGE_S",
    "OUTCOME_OK",
    "OUTCOME_NO_TIME",
    "OUTCOME_TIMEOUT",
    "OUTCOME_ERROR",
    "OUTCOME_CANCELLED",
    "OUTCOMES",
    "RequestDeadlineExceeded",
    "RequestDeadline",
    "StageStats",
    "DeadlineLedger",
    "StageScope",
    "request_deadline",
    "current_deadline",
    "remaining_s",
    "stage_budget",
    "outbound_headers",
    "stage",
    "with_stage",
]

T = TypeVar("T")

MIN_STAGE_S = 0.5          # меньше этого остатка новый этап не начинаем: не успеет сделать ничего полезного

# Чем закончился этап (попадает в DeadlineLedger).
OUTCOME_OK = "ok"                # этап завершился в срок
OUTCOME_NO_TIME = "no_time"      # отказ сразу, до начала работы: остатка не хватило
OUTCOME_TIMEOUT = "timeout"      # срок кончился во время этапа, этап оборван
OUTCOME_ERROR = "error"          # этап упал по другой причине (не из-за срока)
OUTCOME_CANCELLED = "cancelled"  # этап отменили снаружи (клиент ушёл, отменили родительскую задачу)
OUTCOMES = (OUTCOME_OK, OUTCOME_NO_TIME, OUTCOME_TIMEOUT, OUTCOME_ERROR, OUTCOME_CANCELLED)


class RequestDeadlineExceeded(DeadlineExceeded):
    """Срок запроса не оставил времени на этап (outcome ``no_time``) или кончился внутри него (``timeout``).

    Подкласс ``DeadlineExceeded`` курса 5: старый код ``except DeadlineExceeded`` ловит и это исключение.
    Намеренно НЕ наследует ``TimeoutError``: это не сетевой таймаут, и ретраить его нельзя.
    """

    def __init__(self, stage: str, outcome: str, remaining_s: float, needed_s: float = 0.0) -> None:
        self.stage = stage
        self.outcome = outcome            # OUTCOME_NO_TIME или OUTCOME_TIMEOUT
        self.remaining_s = remaining_s    # остаток срока в момент решения
        self.needed_s = needed_s          # минимум, который требовался этапу
        super().__init__(f"deadline: stage={stage} outcome={outcome} remaining={remaining_s:.3f}s needed={needed_s:.3f}s")


@dataclass(frozen=True)
class StageStats:
    stage: str
    entered: int = 0
    ok: int = 0
    no_time: int = 0
    timeout: int = 0
    error: int = 0
    cancelled: int = 0
    spent_s: float = 0.0            # суммарное время в этапе (все исходы)
    timeout_spent_s: float = 0.0    # время, потраченное впустую: этапы, оборванные по сроку

    @property
    def hits(self) -> int:
        # TODO: сколько раз запрос упёрся в срок на этом этапе: no_time + timeout
        ...

    @property
    def hit_rate(self) -> float:
        # TODO: hits / entered; 0.0, если этап ни разу не начинали
        ...


class DeadlineLedger:
    """Учёт исходов этапов: на каком этапе запросы чаще всего упираются в срок."""

    def __init__(self) -> None:
        # TODO: подготовить хранилище счётчиков по именам этапов
        ...

    def record(self, stage: str, outcome: str, spent_s: float = 0.0) -> None:
        # TODO: исход не из OUTCOMES, пустое имя этапа, spent_s < 0 или NaN -> ValueError
        # TODO: учесть вход в этап (entered += 1), исход и потраченное время; для OUTCOME_TIMEOUT
        #       добавить spent_s ещё и в timeout_spent_s
        ...

    def stats(self, stage: str) -> StageStats:
        # TODO: сводка по этапу; неизвестный этап -> StageStats(stage) с нулями
        ...

    def snapshot(self) -> list[StageStats]:
        # TODO: сводки по всем известным этапам, отсортированные по имени
        ...

    def top_offenders(self, limit: int = 3, min_entered: int = 1) -> list[StageStats]:
        # TODO: этапы, где запросы упирались в срок: hits > 0 и entered >= min_entered.
        #       Порядок: hit_rate по убыванию, затем hits по убыванию, затем имя по возрастанию. Не больше limit штук.
        #       limit < 1 или min_entered < 1 -> ValueError
        ...


@dataclass(frozen=True)
class RequestDeadline:
    """Сквозной срок запроса: абсолютный момент окончания по внедряемым часам (не «оставшиеся секунды»)."""

    expires_at: float
    clock: ClockFn = field(compare=False, repr=False)
    total_s: float = 0.0                                            # исходный бюджет запроса (для метрик и логов)
    ledger: DeadlineLedger | None = field(default=None, compare=False, repr=False)

    def remaining(self) -> float:
        # TODO: сколько секунд осталось, не меньше 0.0
        ...

    def elapsed(self) -> float:
        # TODO: сколько секунд прошло с начала запроса: total_s - (expires_at - clock()); не меньше 0.0.
        #       Для суженного срока (narrow) total_s равен длине суженного окна
        ...

    def expired(self) -> bool:
        # TODO: True, если remaining() == 0.0 (остаток, равный нулю, — срок наступил)
        ...

    def narrow(self, budget_s: float) -> RequestDeadline:
        # TODO: новый срок для вложенной работы: наступает через budget_s секунд от сейчас, но НЕ позже текущего
        #       (срок можно только сужать). total_s нового срока — фактическое окно: min(budget_s, remaining()).
        #       clock и ledger сохраняются. budget_s <= 0 или NaN -> ValueError
        ...

    def to_header(self) -> str:
        # TODO: остаток в миллисекундах, целое число строкой, округлить вниз (int(remaining() * 1000))
        ...


@dataclass(frozen=True)
class StageScope:
    """Что получает тело ``async with stage(...)``: имя этапа и выданный ему бюджет."""

    stage: str
    budget_s: float | None      # None — срока в контексте нет, этап не ограничен


def _default_clock() -> ClockFn:
    # TODO: внутри работающего event loop — его метод time (виртуальное время в run_virtual работает само);
    #       вне цикла — time.monotonic. Подсказка: asyncio.get_running_loop() бросает RuntimeError вне цикла
    ...


_CURRENT: contextvars.ContextVar[RequestDeadline | None] = contextvars.ContextVar("request_deadline", default=None)


@contextmanager
def request_deadline(
    total_s: float,
    *,
    clock: ClockFn | None = None,
    elapsed_s: float = 0.0,
    ledger: DeadlineLedger | None = None,
) -> Iterator[RequestDeadline]:
    # TODO: total_s <= 0, elapsed_s < 0 или NaN/бесконечность -> ValueError
    # TODO: часы: clock или _default_clock(). Срок = clock() + total_s - elapsed_s (elapsed_s — сколько уже
    #       прошло до входа в приложение, например в очереди балансировщика). total_s у объекта — исходный total_s
    # TODO: если в контексте уже есть срок (вложенный вызов), новый НЕ может его продлить:
    #       expires_at = min(родительский, новый); ledger по умолчанию наследуется от родителя
    # TODO: установить срок в contextvar (_CURRENT.set), отдать RequestDeadline, а на выходе — в том числе при
    #       исключении — вернуть прежнее значение через токен (_CURRENT.reset)
    ...
    yield  # TODO: убрать; наличие yield делает функцию контекстным менеджером


def current_deadline() -> RequestDeadline | None:
    # TODO: срок текущего запроса из contextvar или None
    ...


def remaining_s() -> float | None:
    # TODO: остаток срока текущего запроса; None, если срока в контексте нет
    ...


def stage_budget(
    stage: str,
    *,
    share: float = 1.0,
    reserve_s: float = 0.0,
    min_s: float = MIN_STAGE_S,
    cap_s: float | None = None,
) -> float | None:
    # TODO: share вне (0, 1], reserve_s < 0, min_s < 0 или cap_s <= 0 -> ValueError (проверять до обращения к контексту)
    # TODO: срока в контексте нет -> вернуть cap_s (None, если он не задан): без срока этап ограничивает только свой cap
    # TODO: бюджет = (остаток - reserve_s) * share; если задан cap_s — не больше cap_s.
    #       reserve_s — время, которое нужно оставить ЭТАПАМ ПОСЛЕ этого (например, на сборку ответа);
    #       share — какая доля того, что осталось после резерва, может уйти на этот этап
    # TODO: бюджет <= 0 или бюджет < min_s -> мгновенный отказ: записать в ledger срока (если он есть)
    #       record(stage, OUTCOME_NO_TIME) и бросить RequestDeadlineExceeded(stage, OUTCOME_NO_TIME, остаток, min_s).
    #       Порог min_s сравнивается с бюджетом ПОСЛЕ share, reserve_s и cap_s
    ...


def outbound_headers() -> dict[str, str]:
    # TODO: заголовки для исходящего вызова другому сервису: {DEADLINE_HEADER: deadline.to_header()};
    #       срока в контексте нет -> пустой словарь
    ...


@asynccontextmanager
async def stage(
    name: str,
    *,
    share: float = 1.0,
    reserve_s: float = 0.0,
    min_s: float = MIN_STAGE_S,
    cap_s: float | None = None,
) -> AsyncIterator[StageScope]:
    # TODO: бюджет = stage_budget(name, ...) — при нехватке времени исключение вылетает ДО входа в тело
    # TODO: срока нет и cap_s нет (бюджет None) -> просто выполнить тело, записав исход в ledger, если он есть (его нет —
    #       ничего не записывать). Иначе тело работает под asyncio.timeout(бюджет)
    # TODO: на время тела сузить срок: _CURRENT = deadline.narrow(бюджет), чтобы вложенные этапы видели потолок
    #       этапа, а не всего запроса; вернуть прежний срок на выходе (reset по токену)
    # TODO: время этапа измерять часами срока (deadline.clock). Исходы и запись в ledger:
    #       - тело завершилось -> OUTCOME_OK
    #       - сработал НАШ asyncio.timeout (cm.expired() is True) -> OUTCOME_TIMEOUT, бросить
    #         RequestDeadlineExceeded(name, OUTCOME_TIMEOUT, 0.0, бюджет) из исходного TimeoutError (raise ... from)
    #       - TimeoutError, который бросило само тело (наш таймер не сработал) — это ошибка вызова: OUTCOME_ERROR,
    #         исключение пробросить как есть
    #       - asyncio.CancelledError -> OUTCOME_CANCELLED, пробросить как есть (не глотать, не подменять)
    #       - любое другое исключение -> OUTCOME_ERROR, пробросить как есть
    # TODO: yield StageScope(name, бюджет)
    ...
    yield  # TODO: убрать


def with_stage(
    name: str,
    *,
    share: float = 1.0,
    reserve_s: float = 0.0,
    min_s: float = MIN_STAGE_S,
    cap_s: float | None = None,
) -> Callable[[Callable[..., Awaitable[T]]], Callable[..., Awaitable[T]]]:
    # TODO: декоратор для async-функции: каждый вызов выполняется внутри async with stage(name, ...).
    #       Сохранить имя и docstring функции (functools.wraps); обычную (не async) функцию -> TypeError при декорировании
    ...
