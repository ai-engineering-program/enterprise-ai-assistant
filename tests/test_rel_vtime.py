"""Тесты общей инфраструктуры виртуального времени курса 9 (готовый модуль)."""

import asyncio
import time

import pytest

from app.reliability.vtime import ManualClock, VirtualTimeLoop, now, run_virtual


@pytest.mark.unit
def test_sleep_is_instant_and_advances_virtual_time():
    async def scenario():
        await asyncio.sleep(40)
        return now()

    started = time.perf_counter()
    assert run_virtual(scenario()) == 40.0
    assert time.perf_counter() - started < 1.0


@pytest.mark.unit
def test_timeout_fires_at_virtual_deadline():
    async def slow():
        await asyncio.sleep(600)

    async def scenario():
        try:
            async with asyncio.timeout(10):
                await slow()
        except TimeoutError:
            return now()
        return None

    assert run_virtual(scenario) == 10.0


@pytest.mark.unit
def test_concurrent_tasks_interleave_deterministically():
    order = []

    async def worker(name, delay):
        await asyncio.sleep(delay)
        order.append((name, now()))

    async def scenario():
        await asyncio.gather(worker("a", 3), worker("b", 1), worker("c", 2))

    run_virtual(scenario())
    assert order == [("b", 1.0), ("c", 2.0), ("a", 3.0)]


@pytest.mark.unit
def test_cancelled_timer_does_not_move_time():
    async def scenario():
        loop = asyncio.get_running_loop()
        handle = loop.call_later(100, lambda: None)
        handle.cancel()
        await asyncio.sleep(1)
        return now()

    assert run_virtual(scenario()) == 1.0


@pytest.mark.unit
def test_start_and_manual_advance():
    async def scenario():
        loop = asyncio.get_running_loop()
        assert isinstance(loop, VirtualTimeLoop)
        loop.advance(5)
        return now()

    assert run_virtual(scenario(), start=100.0) == 105.0


@pytest.mark.unit
def test_manual_clock():
    clock = ManualClock(10)
    assert clock() == 10
    clock.advance(2.5)
    assert clock() == 12.5
    with pytest.raises(ValueError):
        clock.advance(-1)
