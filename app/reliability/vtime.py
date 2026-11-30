"""Виртуальное время для тестов слоя надёжности (курс 9, общая инфраструктура).

Таймауты, дедлайны, backoff и circuit breaker нельзя честно проверить на реальном
времени: тест на «провайдер отвечает 40 секунд» шёл бы 40 секунд и был бы flaky.
Здесь — event loop, у которого часы виртуальные: когда в цикле нет готовых к
выполнению задач, время мгновенно перескакивает к ближайшему таймеру.
``asyncio.sleep(40)``, ``asyncio.timeout(10)`` и ``loop.call_later`` работают как
обычно, но без реального ожидания, а результат полностью детерминирован.

Использование в тестах::

    from app.reliability.vtime import run_virtual, now

    async def scenario():
        await asyncio.sleep(40)          # мгновенно
        return now()                     # 40.0

    assert run_virtual(scenario()) == 40.0

Для синхронного кода (circuit breaker, SLO, лимиты) используйте ``ManualClock``.

Модуль готовый (не задание): им пользуются тесты всех уроков курса 9.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Coroutine
from typing import Any, TypeVar

__all__ = [
    "ClockFn",
    "SleepFn",
    "ManualClock",
    "VirtualTimeLoop",
    "run_virtual",
    "now",
]

T = TypeVar("T")

ClockFn = Callable[[], float]
"""Монотонные часы в секундах (``time.monotonic``, ``loop.time`` или ``ManualClock``)."""

SleepFn = Callable[[float], Awaitable[None]]
"""Асинхронное ожидание в секундах (по умолчанию ``asyncio.sleep``)."""


class ManualClock:
    """Ручные часы для синхронного кода: время двигает только тест.

    >>> clock = ManualClock()
    >>> clock.advance(1.5)
    1.5
    >>> clock()
    1.5
    """

    def __init__(self, start: float = 0.0) -> None:
        self._now = float(start)

    def __call__(self) -> float:
        return self._now

    def advance(self, seconds: float) -> float:
        if seconds < 0:
            raise ValueError("время не может идти назад")
        self._now += seconds
        return self._now

    def set(self, value: float) -> None:
        if value < self._now:
            raise ValueError("время не может идти назад")
        self._now = float(value)


class VirtualTimeLoop(asyncio.SelectorEventLoop):
    """Event loop с виртуальными часами.

    Перед каждой итерацией: если готовых callback-ов нет, а таймеры есть, часы
    переводятся на момент ближайшего таймера, поэтому select() не ждёт реально.
    Опирается на внутренние поля ``BaseEventLoop`` (``_ready``, ``_scheduled``),
    стабильные в CPython 3.8–3.13. Реальный сетевой I/O в таком цикле не нужен:
    HTTP в тестах — через ``httpx.MockTransport``.
    """

    def __init__(self, start: float = 0.0) -> None:
        super().__init__()
        self._virtual_now = float(start)

    def time(self) -> float:  # noqa: D401 - переопределение API asyncio
        return self._virtual_now

    def advance(self, seconds: float) -> None:
        """Сдвинуть часы вручную (например, «прошло 5 минут без запросов»)."""
        if seconds < 0:
            raise ValueError("время не может идти назад")
        self._virtual_now += seconds

    def _run_once(self) -> None:  # type: ignore[override]
        if not self._ready:  # type: ignore[attr-defined]
            scheduled = self._scheduled  # type: ignore[attr-defined]
            while scheduled and scheduled[0]._cancelled:
                # отменённые таймеры не должны двигать время
                import heapq

                handle = heapq.heappop(scheduled)
                handle._scheduled = False
                self._timer_cancelled_count = max(0, self._timer_cancelled_count - 1)
            if scheduled:
                when = scheduled[0]._when
                if when > self._virtual_now:
                    self._virtual_now = when
        super()._run_once()  # type: ignore[misc]


def run_virtual(
    main: Coroutine[Any, Any, T] | Callable[[], Coroutine[Any, Any, T]],
    *,
    start: float = 0.0,
) -> T:
    """Выполнить корутину на ``VirtualTimeLoop`` и вернуть результат.

    Принимает корутину или фабрику корутины. Незавершённые задачи по окончании
    отменяются, цикл закрывается — как в ``asyncio.run``.
    """

    loop = VirtualTimeLoop(start=start)
    try:
        asyncio.set_event_loop(loop)
        coro = main() if callable(main) else main
        return loop.run_until_complete(coro)
    finally:
        try:
            pending = [t for t in asyncio.all_tasks(loop) if not t.done()]
            for task in pending:
                task.cancel()
            if pending:
                loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            loop.run_until_complete(loop.shutdown_asyncgens())
        finally:
            asyncio.set_event_loop(None)
            loop.close()


def now() -> float:
    """Текущее время работающего event loop (виртуальное внутри ``run_virtual``)."""

    return asyncio.get_running_loop().time()
