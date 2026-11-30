import asyncio
import math

import pytest

from app.reliability.bulkhead import (
    QUOTA_NO_BORROW,
    QUOTA_OK,
    QUOTA_OVER_CEILING,
    QUOTA_POOL_EXHAUSTED,
    QUOTA_TOO_LARGE,
    REASON_QUEUE_FULL,
    REASON_WAIT_TIMEOUT,
    Bulkhead,
    BulkheadRejected,
    Compartment,
    CompartmentConfig,
    QuotaShare,
    TpmAllocator,
    capacity_rps,
    compartment_size,
    fair_guarantees,
    littles_law_in_flight,
    queue_size_for_wait,
)
from app.reliability.vtime import ManualClock, now, run_virtual


# --------------------------------------------------------------------------
# Расчёт размеров (задание 1)
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestSizing:
    def test_littles_law(self):
        assert littles_law_in_flight(2.0, 6.0) == 12.0
        assert littles_law_in_flight(0.0, 6.0) == 0.0

    @pytest.mark.parametrize(
        "rate, hold",
        [(-1.0, 5.0), (1.0, 0.0), (1.0, -2.0), (float("nan"), 1.0), (1.0, float("inf"))],
    )
    def test_littles_law_rejects_bad_input(self, rate, hold):
        with pytest.raises(ValueError):
            littles_law_in_flight(rate, hold)

    def test_compartment_size_rounds_up_with_headroom(self):
        # 2 * 6 * 1.3 = 15.6 -> 16
        assert compartment_size(2.0, 6.0) == 16
        assert compartment_size(2.0, 6.0, headroom=1.0) == 12
        assert compartment_size(5.0, 4.0, headroom=1.25) == 25

    def test_float_noise_does_not_add_a_slot(self):
        # 5 * 2 * 1.3 = 13.000000000000002 в float: нужно ровно 13, а не 14
        assert compartment_size(5.0, 2.0, headroom=1.3) == 13

    def test_compartment_size_has_floor(self):
        assert compartment_size(0.0, 6.0) == 1
        assert compartment_size(0.0, 6.0, minimum=3) == 3
        assert compartment_size(0.1, 1.0) == 1

    def test_compartment_size_rejects_bad_headroom(self):
        with pytest.raises(ValueError):
            compartment_size(2.0, 6.0, headroom=0.9)
        with pytest.raises(ValueError):
            compartment_size(2.0, 6.0, minimum=0)

    def test_capacity_rps(self):
        assert capacity_rps(16, 6.0) == pytest.approx(16 / 6)
        with pytest.raises(ValueError):
            capacity_rps(0, 6.0)
        with pytest.raises(ValueError):
            capacity_rps(4, 0.0)

    def test_queue_size_matches_expected_wait_formula(self):
        # (q + 1) * hold / limit <= max_wait  ->  q = floor(max_wait * limit / hold) - 1
        assert queue_size_for_wait(16, 6.0, 3.0) == 7
        assert queue_size_for_wait(10, 4.0, 2.0) == 4
        # при q = 4 ожидание ровно 2 с (равенство допустимо), при q = 5 уже больше
        assert (4 + 1) * 4.0 / 10 <= 2.0 < (5 + 1) * 4.0 / 10

    def test_queue_size_never_negative(self):
        assert queue_size_for_wait(16, 6.0, 0.5) == 0
        assert queue_size_for_wait(4, 10.0, 1.0) == 0
        assert queue_size_for_wait(4, 10.0, 0.0) == 0

    def test_queue_size_rejects_bad_input(self):
        with pytest.raises(ValueError):
            queue_size_for_wait(0, 1.0, 1.0)
        with pytest.raises(ValueError):
            queue_size_for_wait(4, 0.0, 1.0)
        with pytest.raises(ValueError):
            queue_size_for_wait(4, 1.0, -1.0)

    def test_fair_guarantees_by_weight(self):
        weights = {"chat": 4.0, "batch": 1.0, "agents": 1.0}
        assert fair_guarantees(600_000, weights) == {"chat": 400_000, "batch": 100_000, "agents": 100_000}

    def test_fair_guarantees_with_reserve_and_floor(self):
        weights = {"chat": 4.0, "batch": 1.0, "agents": 1.0}
        assert fair_guarantees(600_000, weights, reserve_fraction=0.1) == {
            "chat": 360_000,
            "batch": 90_000,
            "agents": 90_000,
        }
        shares = fair_guarantees(100, {"a": 1.0, "b": 1.0, "c": 1.0})
        assert shares == {"a": 33, "b": 33, "c": 33}
        assert sum(shares.values()) <= 100

    def test_fair_guarantees_rejects_bad_input(self):
        with pytest.raises(ValueError):
            fair_guarantees(0, {"a": 1.0})
        with pytest.raises(ValueError):
            fair_guarantees(100, {})
        with pytest.raises(ValueError):
            fair_guarantees(100, {"a": 0.0})
        with pytest.raises(ValueError):
            fair_guarantees(100, {"a": 1.0}, reserve_fraction=1.0)


# --------------------------------------------------------------------------
# Отсеки конкурентности (задание 1)
# --------------------------------------------------------------------------


def _cfg(name="chat", limit=1, max_waiting=0, wait_timeout_s=0.0):
    return CompartmentConfig(name, limit, max_waiting, wait_timeout_s)


@pytest.mark.unit
class TestCompartmentConfig:
    def test_valid_config(self):
        cfg = _cfg(limit=4, max_waiting=2, wait_timeout_s=1.5)
        assert (cfg.name, cfg.limit, cfg.max_waiting, cfg.wait_timeout_s) == ("chat", 4, 2, 1.5)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"name": ""},
            {"limit": 0},
            {"max_waiting": -1},
            {"wait_timeout_s": -0.1},
            {"wait_timeout_s": float("nan")},
        ],
    )
    def test_invalid_config(self, kwargs):
        with pytest.raises(ValueError):
            _cfg(**kwargs)


@pytest.mark.unit
class TestCompartment:
    def test_free_slots_are_taken_without_wait(self):
        async def scenario():
            comp = Compartment(_cfg(limit=2))
            assert await comp.acquire() == 0.0
            assert await comp.acquire() == 0.0
            assert (comp.in_flight, comp.waiting) == (2, 0)
            assert now() == 0.0

        run_virtual(scenario())

    def test_queue_full_rejects_immediately(self):
        async def scenario():
            comp = Compartment(_cfg(limit=1, max_waiting=1, wait_timeout_s=10.0))
            await comp.acquire()  # занял единственный слот
            waiter = asyncio.create_task(comp.acquire())
            await asyncio.sleep(0)
            assert comp.waiting == 1
            with pytest.raises(BulkheadRejected) as info:
                await comp.acquire()
            assert info.value.reason == REASON_QUEUE_FULL
            assert info.value.compartment == "chat"
            assert now() == 0.0  # отказ не тратит время
            assert comp.waiting == 1
            waiter.cancel()
            await asyncio.gather(waiter, return_exceptions=True)

        run_virtual(scenario())

    def test_no_queue_means_reject_when_busy(self):
        async def scenario():
            comp = Compartment(_cfg(limit=1, max_waiting=0, wait_timeout_s=10.0))
            await comp.acquire()
            with pytest.raises(BulkheadRejected) as info:
                await comp.acquire()
            assert info.value.reason == REASON_QUEUE_FULL

        run_virtual(scenario())

    def test_wait_timeout_rejects_and_cleans_up(self):
        async def scenario():
            comp = Compartment(_cfg(limit=1, max_waiting=2, wait_timeout_s=5.0))
            await comp.acquire()  # слот не освободится
            with pytest.raises(BulkheadRejected) as info:
                await comp.acquire()
            assert info.value.reason == REASON_WAIT_TIMEOUT
            assert info.value.waited_s == pytest.approx(5.0)
            assert now() == pytest.approx(5.0)
            assert comp.waiting == 0
            assert comp.stats().rejected_wait_timeout == 1
            # опоздавший не «забрал» слот: после release отсек свободен ровно один раз
            comp.release()
            assert comp.in_flight == 0
            assert await comp.acquire() == 0.0

        run_virtual(scenario())

    def test_waiter_gets_slot_after_release_and_reports_wait(self):
        async def scenario():
            comp = Compartment(_cfg(limit=1, max_waiting=2, wait_timeout_s=10.0))
            await comp.acquire()

            async def holder():
                await asyncio.sleep(3.0)
                comp.release()

            asyncio.create_task(holder())
            waited = await comp.acquire()
            assert waited == pytest.approx(3.0)
            assert comp.in_flight == 1
            stats = comp.stats()
            assert stats.admitted == 2
            assert stats.mean_wait_s == pytest.approx(1.5)

        run_virtual(scenario())

    def test_waiters_are_served_in_order(self):
        async def scenario():
            comp = Compartment(_cfg(limit=1, max_waiting=5, wait_timeout_s=100.0))
            order: list[int] = []

            async def worker(i: int):
                async with comp.slot():
                    order.append(i)
                    await asyncio.sleep(1.0)

            tasks = []
            for i in range(4):
                tasks.append(asyncio.create_task(worker(i)))
                await asyncio.sleep(0)
            await asyncio.gather(*tasks)
            assert order == [0, 1, 2, 3]
            assert now() == pytest.approx(4.0)

        run_virtual(scenario())

    def test_release_without_acquire_fails(self):
        async def scenario():
            comp = Compartment(_cfg())
            with pytest.raises(ValueError):
                comp.release()

        run_virtual(scenario())

    def test_cancelled_waiter_does_not_leak_queue_place(self):
        async def scenario():
            comp = Compartment(_cfg(limit=1, max_waiting=1, wait_timeout_s=50.0))
            await comp.acquire()
            waiter = asyncio.create_task(comp.acquire())
            await asyncio.sleep(1.0)
            assert comp.waiting == 1
            waiter.cancel()
            await asyncio.gather(waiter, return_exceptions=True)
            assert comp.waiting == 0
            comp.release()
            assert await comp.acquire() == 0.0  # слот не потерян
            assert comp.in_flight == 1

        run_virtual(scenario())

    def test_max_wait_s_caps_the_wait_by_deadline(self):
        async def scenario():
            comp = Compartment(_cfg(limit=1, max_waiting=2, wait_timeout_s=10.0))
            await comp.acquire()
            with pytest.raises(BulkheadRejected) as info:
                await comp.acquire(max_wait_s=1.0)
            assert info.value.reason == REASON_WAIT_TIMEOUT
            assert now() == pytest.approx(1.0)
            # остатка дедлайна нет: не встаём в очередь вообще
            before = now()
            with pytest.raises(BulkheadRejected) as info:
                await comp.acquire(max_wait_s=0.0)
            assert info.value.reason == REASON_WAIT_TIMEOUT
            assert now() == before
            assert comp.waiting == 0

        run_virtual(scenario())

    def test_max_wait_s_does_not_extend_config_timeout(self):
        async def scenario():
            comp = Compartment(_cfg(limit=1, max_waiting=1, wait_timeout_s=2.0))
            await comp.acquire()
            with pytest.raises(BulkheadRejected):
                await comp.acquire(max_wait_s=100.0)
            assert now() == pytest.approx(2.0)

        run_virtual(scenario())

    def test_free_slot_ignores_max_wait(self):
        async def scenario():
            comp = Compartment(_cfg(limit=1))
            assert await comp.acquire(max_wait_s=0.0) == 0.0

        run_virtual(scenario())

    def test_slot_releases_on_exception(self):
        async def scenario():
            comp = Compartment(_cfg(limit=1))
            with pytest.raises(RuntimeError):
                async with comp.slot():
                    assert comp.in_flight == 1
                    raise RuntimeError("provider failed")
            assert comp.in_flight == 0
            assert comp.stats().completed == 1

        run_virtual(scenario())

    def test_stats_snapshot(self):
        async def scenario():
            comp = Compartment(_cfg(limit=2, max_waiting=0))
            await comp.acquire()
            await comp.acquire()
            with pytest.raises(BulkheadRejected):
                await comp.acquire()
            stats = comp.stats()
            assert (stats.in_flight, stats.waiting, stats.limit) == (2, 0, 2)
            assert stats.utilization == 1.0
            assert stats.admitted == 2
            assert stats.rejected_queue_full == 1
            assert stats.rejection_rate == pytest.approx(1 / 3)

        run_virtual(scenario())


@pytest.mark.unit
class TestBulkhead:
    def test_requires_unique_non_empty_compartments(self):
        with pytest.raises(ValueError):
            Bulkhead([])
        with pytest.raises(ValueError):
            Bulkhead([_cfg("a"), _cfg("a")])

    def test_unknown_compartment(self):
        bulkhead = Bulkhead([_cfg("chat")])
        with pytest.raises(KeyError):
            bulkhead.compartment("batch")
        assert bulkhead.names == ("chat",)

    def test_saturated_batch_does_not_touch_chat(self):
        """Сюжет урока: пакетная нагрузка занимает свой отсек целиком, чат продолжает работать."""

        async def scenario():
            bulkhead = Bulkhead(
                [
                    CompartmentConfig("batch", limit=2, max_waiting=0),
                    CompartmentConfig("chat", limit=3, max_waiting=2, wait_timeout_s=1.0),
                ]
            )
            await bulkhead.compartment("batch").acquire()
            await bulkhead.compartment("batch").acquire()
            with pytest.raises(BulkheadRejected) as info:
                async with bulkhead.slot("batch"):
                    pass
            assert info.value.compartment == "batch"
            # чат при этом не замечает перегрузки
            for _ in range(3):
                assert await bulkhead.compartment("chat").acquire() == 0.0
            stats = bulkhead.stats()
            assert stats["batch"].rejected == 1
            assert stats["chat"].rejected == 0
            assert stats["chat"].utilization == 1.0

        run_virtual(scenario())

    def test_run_returns_result_and_releases(self):
        async def scenario():
            bulkhead = Bulkhead([_cfg("chat", limit=1)])

            async def call():
                await asyncio.sleep(2.0)
                return "ответ"

            assert await bulkhead.run("chat", call) == "ответ"
            assert bulkhead.compartment("chat").in_flight == 0
            with pytest.raises(ZeroDivisionError):
                await bulkhead.run("chat", lambda: _boom())
            assert bulkhead.compartment("chat").in_flight == 0

        async def _boom():
            return 1 / 0

        run_virtual(scenario())

    def test_concurrency_never_exceeds_limit(self):
        async def scenario():
            bulkhead = Bulkhead([CompartmentConfig("chat", limit=2, max_waiting=10, wait_timeout_s=100.0)])
            current = peak = 0

            async def call():
                nonlocal current, peak
                current += 1
                peak = max(peak, current)
                await asyncio.sleep(1.0)
                current -= 1

            await asyncio.gather(*(bulkhead.run("chat", call) for _ in range(10)))
            assert peak == 2
            assert now() == pytest.approx(5.0)
            stats = bulkhead.stats()["chat"]
            assert stats.admitted == 10 and stats.completed == 10
            assert stats.rejected == 0

        run_virtual(scenario())

    def test_overload_sheds_excess(self):
        async def scenario():
            bulkhead = Bulkhead([CompartmentConfig("chat", limit=2, max_waiting=2, wait_timeout_s=1.5)])

            async def call():
                await asyncio.sleep(10.0)

            results = await asyncio.gather(
                *(bulkhead.run("chat", call) for _ in range(8)), return_exceptions=True
            )
            rejected = [r for r in results if isinstance(r, BulkheadRejected)]
            # 2 в работе, 2 в очереди (они не дождутся за 1.5 с), 4 отсечены сразу
            assert len(rejected) == 6
            assert sorted(r.reason for r in rejected) == [REASON_QUEUE_FULL] * 4 + [REASON_WAIT_TIMEOUT] * 2
            assert bulkhead.stats()["chat"].completed == 2

        run_virtual(scenario())


# --------------------------------------------------------------------------
# Распределение TPM-квоты (задание 2)
# --------------------------------------------------------------------------

TOTAL = 600_000


def _allocator(clock, **overrides):
    shares = [
        QuotaShare("chat", guaranteed_tpm=400_000),
        QuotaShare("agents", guaranteed_tpm=50_000),
        QuotaShare("batch", guaranteed_tpm=100_000),
    ]
    shares = overrides.pop("shares", shares)
    return TpmAllocator(TOTAL, shares, clock=clock, **overrides)


@pytest.mark.unit
class TestQuotaShare:
    def test_validation(self):
        with pytest.raises(ValueError):
            QuotaShare("")
        with pytest.raises(ValueError):
            QuotaShare("a", guaranteed_tpm=-1)
        with pytest.raises(ValueError):
            QuotaShare("a", guaranteed_tpm=100, max_tpm=50)
        assert QuotaShare("a", guaranteed_tpm=100, max_tpm=100).max_tpm == 100


@pytest.mark.unit
class TestTpmAllocatorSetup:
    def test_guarantees_must_fit_into_total(self):
        clock = ManualClock()
        with pytest.raises(ValueError):
            TpmAllocator(
                1000, [QuotaShare("a", 600), QuotaShare("b", 500)], clock=clock
            )
        TpmAllocator(1000, [QuotaShare("a", 600), QuotaShare("b", 400)], clock=clock)

    def test_rejects_bad_setup(self):
        clock = ManualClock()
        with pytest.raises(ValueError):
            TpmAllocator(0, [QuotaShare("a")], clock=clock)
        with pytest.raises(ValueError):
            TpmAllocator(100, [], clock=clock)
        with pytest.raises(ValueError):
            TpmAllocator(100, [QuotaShare("a"), QuotaShare("a")], clock=clock)
        with pytest.raises(ValueError):
            TpmAllocator(100, [QuotaShare("a")], window_s=0, clock=clock)

    def test_unknown_name_and_bad_tokens(self):
        alloc = _allocator(ManualClock())
        with pytest.raises(KeyError):
            alloc.try_consume("nope", 10)
        with pytest.raises(ValueError):
            alloc.try_consume("chat", 0)
        with pytest.raises(ValueError):
            alloc.try_consume("chat", -5)


@pytest.mark.unit
class TestTpmAllocator:
    def test_within_guarantee_never_borrows(self):
        alloc = _allocator(ManualClock())
        decision = alloc.try_consume("batch", 100_000)
        assert decision.allowed and decision.reason == QUOTA_OK
        assert decision.borrowed == 0 and decision.retry_after_s == 0.0

    def test_borrowing_stops_at_other_guarantees(self):
        """Чужие неиспользованные гарантии (400k + 50k) неприкосновенны: batch получает не больше 150k."""
        alloc = _allocator(ManualClock())
        first = alloc.try_consume("batch", 100_000)
        second = alloc.try_consume("batch", 50_000)
        assert first.allowed and first.borrowed == 0
        assert second.allowed and second.borrowed == 50_000
        third = alloc.try_consume("batch", 1)
        assert not third.allowed and third.reason == QUOTA_POOL_EXHAUSTED
        assert alloc.used("batch") == 150_000

    def test_batch_cannot_starve_chat(self):
        """Сюжет урока: пакетная задача хватает всё, что можно, а чат всё равно получает свою гарантию."""
        alloc = _allocator(ManualClock())
        assert not alloc.try_consume("batch", 600_000).allowed
        assert alloc.try_consume("batch", 150_000).allowed
        chat = alloc.try_consume("chat", 400_000)
        assert chat.allowed and chat.borrowed == 0
        assert alloc.try_consume("agents", 50_000).allowed
        assert alloc.free_pool() == 0

    def test_borrowed_is_reported_once_per_token(self):
        alloc = _allocator(ManualClock())
        alloc.try_consume("batch", 90_000)
        mixed = alloc.try_consume("batch", 30_000)  # 10k внутри гарантии, 20k заимствованы
        assert mixed.allowed and mixed.borrowed == 20_000
        more = alloc.try_consume("batch", 10_000)  # гарантия уже перейдена: всё заимствовано
        assert more.borrowed == 10_000

    def test_idle_neighbours_with_zero_guarantee_free_whole_pool(self):
        alloc = _allocator(
            ManualClock(), shares=[QuotaShare("chat", 0), QuotaShare("batch", 0)]
        )
        assert alloc.try_consume("batch", 600_000).allowed
        assert not alloc.try_consume("chat", 1).allowed

    def test_can_borrow_false(self):
        alloc = _allocator(
            ManualClock(),
            shares=[QuotaShare("chat", 400_000), QuotaShare("batch", 100_000, can_borrow=False)],
        )
        assert alloc.try_consume("batch", 100_000).allowed
        denied = alloc.try_consume("batch", 1)
        assert not denied.allowed and denied.reason == QUOTA_NO_BORROW

    def test_ceiling(self):
        clock = ManualClock()
        alloc = _allocator(
            clock, shares=[QuotaShare("chat", 100_000), QuotaShare("batch", 0, max_tpm=100_000)]
        )
        assert alloc.try_consume("batch", 60_000).allowed
        clock.advance(20)
        assert alloc.try_consume("batch", 40_000).allowed
        clock.advance(10)
        denied = alloc.try_consume("batch", 10_000)
        assert not denied.allowed and denied.reason == QUOTA_OVER_CEILING
        # ближайшее освобождение: запись момента 0 истечёт в момент 60
        assert denied.retry_after_s == pytest.approx(30.0)

    def test_request_larger_than_ceiling_never_passes(self):
        alloc = _allocator(ManualClock())
        decision = alloc.try_consume("chat", TOTAL + 1)
        assert not decision.allowed and decision.reason == QUOTA_TOO_LARGE
        assert math.isinf(decision.retry_after_s)
        capped = _allocator(
            ManualClock(), shares=[QuotaShare("batch", 0, max_tpm=1000), QuotaShare("chat", 0)]
        )
        assert capped.try_consume("batch", 1001).reason == QUOTA_TOO_LARGE

    def test_denied_call_records_nothing(self):
        alloc = _allocator(ManualClock())
        alloc.try_consume("batch", 150_000)
        before = alloc.used("batch")
        assert not alloc.try_consume("batch", 10).allowed
        assert alloc.used("batch") == before
        assert alloc.stats()["batch"].denied_calls == 1

    def test_window_slides(self):
        clock = ManualClock()
        alloc = _allocator(clock)
        alloc.try_consume("batch", 150_000)
        clock.advance(59.9)
        assert alloc.used("batch") == 150_000
        clock.advance(0.1)  # ровно 60 с: запись уже вне окна
        assert alloc.used("batch") == 0
        assert alloc.try_consume("batch", 150_000).allowed

    def test_retry_after_for_pool_exhaustion(self):
        clock = ManualClock()
        alloc = _allocator(clock)
        alloc.try_consume("batch", 150_000)
        clock.advance(10)
        denied = alloc.try_consume("batch", 1)
        assert denied.reason == QUOTA_POOL_EXHAUSTED
        assert denied.retry_after_s == pytest.approx(50.0)
        clock.advance(50)
        assert alloc.try_consume("batch", 1).allowed

    def test_available(self):
        alloc = _allocator(ManualClock())
        assert alloc.available("chat") == 600_000 - 50_000 - 100_000
        assert alloc.available("batch") == 150_000
        alloc.try_consume("batch", 120_000)
        assert alloc.available("batch") == 30_000
        no_borrow = _allocator(
            ManualClock(),
            shares=[QuotaShare("chat", 400_000), QuotaShare("batch", 100_000, can_borrow=False)],
        )
        assert no_borrow.available("batch") == 100_000

    def test_available_respects_ceiling(self):
        alloc = _allocator(
            ManualClock(), shares=[QuotaShare("chat", 100_000), QuotaShare("batch", 0, max_tpm=70_000)]
        )
        assert alloc.available("batch") == 70_000
        alloc.try_consume("batch", 50_000)
        assert alloc.available("batch") == 20_000

    def test_set_guaranteed_rebalances_for_night(self):
        alloc = _allocator(ManualClock())
        assert alloc.available("batch") == 150_000
        alloc.set_guaranteed("chat", 100_000)
        assert alloc.share("chat").guaranteed_tpm == 100_000
        assert alloc.available("batch") == 450_000
        alloc.set_guaranteed("batch", 450_000)
        assert alloc.try_consume("batch", 450_000).borrowed == 0

    def test_set_guaranteed_validation_keeps_state(self):
        alloc = _allocator(ManualClock())
        with pytest.raises(ValueError):
            alloc.set_guaranteed("batch", 200_000)  # 400k + 50k + 200k > 600k
        assert alloc.share("batch").guaranteed_tpm == 100_000
        with pytest.raises(ValueError):
            alloc.set_guaranteed("chat", -1)
        with pytest.raises(KeyError):
            alloc.set_guaranteed("nope", 1)

    def test_stats(self):
        clock = ManualClock()
        alloc = _allocator(clock)
        alloc.try_consume("batch", 120_000)
        alloc.try_consume("batch", 100_000)  # отказ
        alloc.try_consume("chat", 1000)
        stats = alloc.stats()
        assert stats["batch"].used_tpm == 120_000
        assert stats["batch"].borrowed_tpm == 20_000
        assert (stats["batch"].allowed_calls, stats["batch"].denied_calls) == (1, 1)
        assert stats["chat"].borrowed_tpm == 0
        assert stats["chat"].used_tpm == 1000
        assert set(stats) == {"chat", "agents", "batch"}


@pytest.mark.integration
class TestBulkheadIntegration:
    def test_with_real_provider(self):
        pytest.skip("Требует реального провайдера: запускать вручную")
