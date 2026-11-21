import math

import pytest

from app.routing.latency_guard import (
    ACTION_KEEP,
    ACTION_REROUTE,
    ACTION_SHED,
    DEADLINE_HEADER,
    PRIORITY_LOW,
    PRIORITY_NORMAL,
    ConcurrencyLimiter,
    Deadline,
    DeadlineExceeded,
    GuardConfig,
    GuardDecision,
    HedgeBudget,
    LatencyGuard,
    SlidingWindowLatency,
)

MID = "mid-domestic"
STRONG = "strong-default"
SMALL = "small-local"


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def feed(window: SlidingWindowLatency, provider: str, value: float, n: int, timed_out: bool = False) -> None:
    for _ in range(n):
        window.observe(provider, value, timed_out=timed_out)


def make_guard(clock: FakeClock, **config) -> tuple[LatencyGuard, SlidingWindowLatency, dict[str, ConcurrencyLimiter]]:
    window = SlidingWindowLatency(clock, window_s=120.0, slot_s=10.0, min_samples=20)
    limiters = {
        SMALL: ConcurrencyLimiter(16, max_waiting=16),
        MID: ConcurrencyLimiter(6, max_waiting=6),
        STRONG: ConcurrencyLimiter(8, max_waiting=8),
    }
    alternatives = {MID: [STRONG], STRONG: [MID], SMALL: [MID]}
    return LatencyGuard(window, limiters, alternatives, GuardConfig(**config) if config else None), window, limiters


# ---------------------------------------------------------------- упражнение 1: крайний срок


@pytest.mark.unit
class TestDeadline:
    def test_remaining_shrinks_with_the_clock(self):
        clock = FakeClock()
        deadline = Deadline.from_budget(8.0, clock)
        assert deadline.remaining() == pytest.approx(8.0)
        clock.advance(0.74)
        assert deadline.remaining() == pytest.approx(7.26)
        assert not deadline.expired()

    def test_elapsed_is_subtracted(self):
        clock = FakeClock()
        deadline = Deadline.from_budget(8.0, clock, elapsed_s=0.74)
        assert deadline.remaining() == pytest.approx(7.26)

    def test_expires_exactly_at_the_limit_and_never_goes_negative(self):
        clock = FakeClock()
        deadline = Deadline.from_budget(8.0, clock)
        clock.advance(8.0)
        assert deadline.remaining() == 0.0
        assert deadline.expired()
        clock.advance(5.0)
        assert deadline.remaining() == 0.0

    def test_timeout_for_leaves_reserve_for_later_stages(self):
        clock = FakeClock()
        deadline = Deadline.from_budget(8.0, clock)
        clock.advance(0.74)
        # 8 - 0,74 - 0,5 (полная проверка после ответа) = 6,76 с вместо константы 30 с
        assert deadline.timeout_for(reserve_s=0.5) == pytest.approx(6.76)

    def test_timeout_for_respects_cap(self):
        deadline = Deadline.from_budget(15.0, FakeClock())
        assert deadline.timeout_for(cap_s=10.0) == pytest.approx(10.0)
        assert deadline.timeout_for(cap_s=20.0) == pytest.approx(15.0)

    def test_timeout_for_raises_when_nothing_left(self):
        clock = FakeClock()
        deadline = Deadline.from_budget(2.0, clock)
        clock.advance(1.6)
        with pytest.raises(DeadlineExceeded):
            deadline.timeout_for(reserve_s=0.4)   # остаток 0,4 минус резерв 0,4 = 0
        clock.advance(1.0)
        with pytest.raises(DeadlineExceeded):
            deadline.timeout_for()

    def test_invalid_arguments(self):
        clock = FakeClock()
        for total in (0, -1.0, math.nan):
            with pytest.raises(ValueError):
                Deadline.from_budget(total, clock)
        with pytest.raises(ValueError):
            Deadline.from_budget(5.0, clock, elapsed_s=-1.0)
        deadline = Deadline.from_budget(5.0, clock)
        with pytest.raises(ValueError):
            deadline.timeout_for(reserve_s=-0.1)
        with pytest.raises(ValueError):
            deadline.timeout_for(cap_s=0)

    def test_header_roundtrip_between_services(self):
        clock_a, clock_b = FakeClock(1000.0), FakeClock(50.0)   # у сервисов часы расходятся: передаём остаток, а не момент
        deadline = Deadline.from_budget(8.0, clock_a)
        clock_a.advance(1.2345)
        value = deadline.to_header()
        assert value == "6765"
        assert DEADLINE_HEADER == "X-Deadline-Ms"
        restored = Deadline.from_header(value, clock_b)
        assert restored.remaining() == pytest.approx(6.765)

    def test_header_zero_is_already_expired(self):
        assert Deadline.from_header("0", FakeClock()).expired()

    @pytest.mark.parametrize("value", ["abc", "", "-5", "nan", "inf"])
    def test_invalid_header(self, value):
        with pytest.raises(ValueError):
            Deadline.from_header(value, FakeClock())


@pytest.mark.unit
class TestSlidingWindowLatency:
    def test_too_few_samples_means_no_verdict(self):
        clock = FakeClock()
        window = SlidingWindowLatency(clock, min_samples=20)
        feed(window, MID, 9.0, 19)
        assert window.count(MID) == 19
        assert window.quantile(MID, 0.5) is None
        window.observe(MID, 9.0)
        assert window.quantile(MID, 0.5) is not None

    def test_unknown_provider(self):
        window = SlidingWindowLatency(FakeClock())
        assert window.count("nobody") == 0
        assert window.quantile("nobody", 0.95) is None
        assert window.timeout_share("nobody") is None

    def test_quantile_is_taken_from_the_merged_histogram(self):
        clock = FakeClock()
        window = SlidingWindowLatency(clock, min_samples=20)
        feed(window, MID, 3.0, 20)       # интервал (2; 3]
        clock.advance(10.0)               # следующее подокно
        feed(window, MID, 9.0, 20)       # интервал (7,5; 10]
        assert window.count(MID) == 40
        assert 2.0 < window.quantile(MID, 0.25) <= 3.0
        assert 7.5 < window.quantile(MID, 0.95) <= 10.0

    def test_old_slots_leave_the_window(self):
        clock = FakeClock(1000.0)         # подокно 100
        window = SlidingWindowLatency(clock, window_s=30.0, slot_s=10.0, min_samples=1)
        feed(window, MID, 9.0, 5)
        clock.advance(19.9)               # подокно 101: наблюдения живы
        assert window.count(MID) == 5
        clock.advance(10.0)               # подокно 102: окно из трёх подокон (100, 101, 102) ещё включает подокно 100
        assert window.count(MID) == 5
        clock.advance(10.0)               # подокно 103: подокно 100 вышло за окно
        assert window.count(MID) == 0
        assert window.quantile(MID, 0.5) is None

    def test_slowdown_shows_up_after_the_normal_period_expires(self):
        clock = FakeClock()
        window = SlidingWindowLatency(clock, window_s=60.0, slot_s=10.0, min_samples=10)
        feed(window, MID, 3.0, 30)
        assert window.quantile(MID, 0.5) <= 3.0
        clock.advance(70.0)
        feed(window, MID, 9.0, 30)
        assert window.quantile(MID, 0.5) > 7.5

    def test_timeouts_are_counted_and_stay_in_the_distribution(self):
        window = SlidingWindowLatency(FakeClock(), min_samples=10)
        feed(window, MID, 2.0, 15)
        feed(window, MID, 30.0, 5, timed_out=True)
        assert window.timeout_share(MID) == pytest.approx(0.25)
        assert window.quantile(MID, 0.95) > 20.0   # оборванные ждали 30 с и не должны пропасть из p95

    def test_providers_are_independent(self):
        window = SlidingWindowLatency(FakeClock(), min_samples=5)
        feed(window, MID, 9.0, 10)
        feed(window, STRONG, 1.0, 10)
        assert window.quantile(MID, 0.5) > 7.5
        assert window.quantile(STRONG, 0.5) <= 1.0

    def test_invalid_arguments(self):
        clock = FakeClock()
        for kwargs in ({"window_s": 0}, {"slot_s": 0}, {"window_s": 10.0, "slot_s": 20.0}, {"min_samples": 0}):
            with pytest.raises(ValueError):
                SlidingWindowLatency(clock, **kwargs)
        window = SlidingWindowLatency(clock)
        for bad in (-1.0, math.nan, math.inf):
            with pytest.raises(ValueError):
                window.observe(MID, bad)
        assert window.count(MID) == 0


@pytest.mark.unit
class TestConcurrencyLimiter:
    def test_acquire_until_the_limit_then_refuse(self):
        limiter = ConcurrencyLimiter(2)
        assert limiter.try_acquire() and limiter.try_acquire()
        assert limiter.in_flight == 2
        assert limiter.try_acquire() is False
        assert limiter.in_flight == 2
        limiter.release()
        assert limiter.try_acquire() is True

    def test_release_without_acquire(self):
        with pytest.raises(ValueError):
            ConcurrencyLimiter(2).release()

    def test_utilization(self):
        limiter = ConcurrencyLimiter(8)
        for _ in range(6):
            limiter.try_acquire()
        assert limiter.utilization == pytest.approx(0.75)

    def test_queue_has_a_cap(self):
        limiter = ConcurrencyLimiter(1, max_waiting=2)
        assert limiter.enter_queue() and limiter.enter_queue()
        assert limiter.enter_queue() is False
        assert limiter.waiting == 2
        limiter.leave_queue()
        assert limiter.waiting == 1
        limiter.leave_queue()
        with pytest.raises(ValueError):
            limiter.leave_queue()

    def test_expected_wait_follows_littles_law(self):
        limiter = ConcurrencyLimiter(6, max_waiting=6)
        assert limiter.expected_wait(3.0) == 0.0          # слот свободен
        for _ in range(6):
            limiter.try_acquire()
        assert limiter.expected_wait(3.0) == pytest.approx(0.5)   # (0 + 1) * 3 / 6
        limiter.enter_queue()
        limiter.enter_queue()
        assert limiter.expected_wait(9.0) == pytest.approx(4.5)   # (2 + 1) * 9 / 6

    def test_expected_wait_rejects_non_positive_hold(self):
        with pytest.raises(ValueError):
            ConcurrencyLimiter(2).expected_wait(0.0)

    def test_can_wait_with_a_free_slot_checks_only_service_time(self):
        limiter = ConcurrencyLimiter(2)
        assert limiter.can_wait(remaining_s=3.0, service_s=3.0, mean_hold_s=3.0) is True   # равенство — успеваем
        assert limiter.can_wait(remaining_s=2.9, service_s=3.0, mean_hold_s=3.0) is False

    def test_can_wait_is_deadline_aware_when_full(self):
        limiter = ConcurrencyLimiter(6, max_waiting=6)
        for _ in range(6):
            limiter.try_acquire()
        # ожидание 0,5 с + вызов 3 с = 3,5 с
        assert limiter.can_wait(remaining_s=3.5, service_s=3.0, mean_hold_s=3.0) is True
        assert limiter.can_wait(remaining_s=3.4, service_s=3.0, mean_hold_s=3.0) is False

    def test_can_wait_refuses_when_queue_is_full(self):
        limiter = ConcurrencyLimiter(6, max_waiting=1)
        for _ in range(6):
            limiter.try_acquire()
        assert limiter.enter_queue()
        assert limiter.can_wait(remaining_s=100.0, service_s=3.0, mean_hold_s=3.0) is False

    def test_invalid_arguments(self):
        with pytest.raises(ValueError):
            ConcurrencyLimiter(0)
        with pytest.raises(ValueError):
            ConcurrencyLimiter(2, max_waiting=-1)


# ---------------------------------------------------------------- упражнение 2: решение защиты


@pytest.mark.unit
class TestLatencyGuard:
    def test_keep_when_there_is_no_data_yet(self):
        clock = FakeClock()
        guard, _, _ = make_guard(clock)
        deadline = Deadline.from_budget(8.0, clock)
        decision = guard.decide(MID, deadline, reserve_s=0.5)
        assert decision == GuardDecision(ACTION_KEEP, MID, "ok", 0.0)

    def test_keep_when_provider_is_fast_enough(self):
        clock = FakeClock()
        guard, window, _ = make_guard(clock)
        feed(window, MID, 3.0, 30)
        decision = guard.decide(MID, Deadline.from_budget(8.0, clock), reserve_s=0.5)
        assert decision.action == ACTION_KEEP and decision.model == MID

    def test_normal_lunch_tail_does_not_trigger_reroute(self):
        # хвост (6% вызовов по 15 с) не меняет медиану: перенаправлять всё из-за хвоста слишком дорого
        clock = FakeClock()
        guard, window, _ = make_guard(clock)
        feed(window, MID, 3.0, 94)
        feed(window, MID, 15.0, 6)
        assert window.quantile(MID, 0.95) > 6.76
        decision = guard.decide(MID, Deadline.from_budget(8.0, clock), reserve_s=0.5)
        assert decision.action == ACTION_KEEP

    def test_reroute_when_typical_call_no_longer_fits_the_deadline(self):
        clock = FakeClock()
        guard, window, _ = make_guard(clock)
        feed(window, MID, 9.0, 30)              # провайдер замедлился втрое
        feed(window, STRONG, 4.0, 30)
        deadline = Deadline.from_budget(8.0, clock, elapsed_s=0.74)   # остаток 7,26, резерв 0,5 -> 6,76
        decision = guard.decide(MID, deadline, reserve_s=0.5)
        assert decision.action == ACTION_REROUTE
        assert decision.model == STRONG
        assert decision.reason == "slow_provider"

    def test_shed_when_no_route_fits(self):
        clock = FakeClock()
        guard, window, _ = make_guard(clock)
        feed(window, MID, 9.0, 30)
        feed(window, STRONG, 9.0, 30)
        decision = guard.decide(MID, Deadline.from_budget(8.0, clock))
        assert decision.action == ACTION_SHED
        assert decision.reason == "no_route_fits"
        assert decision.model == MID

    def test_shed_when_deadline_is_already_gone(self):
        clock = FakeClock()
        guard, _, _ = make_guard(clock)
        deadline = Deadline.from_budget(2.0, clock)
        clock.advance(1.8)
        decision = guard.decide(MID, deadline, reserve_s=0.3)   # остаток 0,2 - резерв 0,3 < 0
        assert decision.action == ACTION_SHED
        assert decision.reason == "deadline_expired"

    def test_default_estimate_is_used_while_data_is_scarce(self):
        clock = FakeClock()
        guard, _, _ = make_guard(clock)
        # осталось 2 с, а по умолчанию средняя модель отвечает 3 с: не успеть даже без очереди
        # (и сильная по умолчанию отвечает 4 с), поэтому остаётся отсечь запрос сразу
        decision = guard.decide(MID, Deadline.from_budget(2.0, clock))
        assert decision.action == ACTION_SHED
        assert decision.reason == "no_route_fits"

    def test_reroute_when_there_is_no_capacity(self):
        clock = FakeClock()
        guard, _, limiters = make_guard(clock)
        for _ in range(6):
            limiters[MID].try_acquire()
        for _ in range(6):
            limiters[MID].enter_queue()          # очередь заполнена
        decision = guard.decide(MID, Deadline.from_budget(8.0, clock))
        assert decision.action == ACTION_REROUTE
        assert decision.model == STRONG
        assert decision.reason == "no_capacity"

    def test_keep_with_wait_when_deadline_allows_it(self):
        clock = FakeClock()
        guard, _, limiters = make_guard(clock)
        for _ in range(6):
            limiters[MID].try_acquire()
        decision = guard.decide(MID, Deadline.from_budget(8.0, clock))
        assert decision.action == ACTION_KEEP
        assert decision.wait_s == pytest.approx(0.5)   # (0 + 1) * 3 с / 6 слотов

    def test_low_priority_is_pushed_away_from_a_busy_provider(self):
        clock = FakeClock()
        guard, _, limiters = make_guard(clock)
        for _ in range(7):
            limiters[STRONG].try_acquire()             # занято 7 из 8 > 75%
        deadline = Deadline.from_budget(15.0, clock)
        low = guard.decide(STRONG, deadline, priority=PRIORITY_LOW)
        normal = guard.decide(STRONG, deadline, priority=PRIORITY_NORMAL)
        assert low.action == ACTION_REROUTE and low.model == MID and low.reason == "low_priority_busy"
        assert normal.action == ACTION_KEEP and normal.model == STRONG

    def test_low_priority_is_shed_when_alternative_is_busy_too(self):
        clock = FakeClock()
        guard, _, limiters = make_guard(clock)
        for _ in range(7):
            limiters[STRONG].try_acquire()
        for _ in range(5):
            limiters[MID].try_acquire()                # занято 5 из 6 > 75%
        decision = guard.decide(STRONG, Deadline.from_budget(15.0, clock), priority=PRIORITY_LOW)
        assert decision.action == ACTION_SHED

    def test_hysteresis_keeps_provider_marked_until_it_really_recovers(self):
        clock = FakeClock()
        guard, window, _ = make_guard(clock)
        feed(window, MID, 9.0, 30)
        assert guard.decide(MID, Deadline.from_budget(8.0, clock)).action == ACTION_REROUTE
        # через 3 минуты окно пустое, данных нет: доверять провайдеру рано
        clock.advance(180.0)
        assert guard.decide(MID, Deadline.from_budget(8.0, clock)).action == ACTION_REROUTE
        # провайдер отвечает за ≈3,5 с: при остатке 4 с вызов ещё успевает, но порог выхода 0,7 * 4 = 2,8 с не пройден
        feed(window, MID, 4.0, 30)
        assert guard.decide(MID, Deadline.from_budget(4.0, clock)).action == ACTION_REROUTE
        # при остатке 8 с порог выхода 5,6 с, медиана 3,5 с проходит: возвращаемся
        assert guard.decide(MID, Deadline.from_budget(8.0, clock)).action == ACTION_KEEP

    def test_probe_lets_every_nth_request_reach_the_slow_provider(self):
        clock = FakeClock()
        guard, window, _ = make_guard(clock, probe_every=3)
        feed(window, MID, 9.0, 30)
        feed(window, STRONG, 4.0, 30)
        first = guard.decide(MID, Deadline.from_budget(8.0, clock))        # помечает замедление, замена
        actions = [first] + [guard.decide(MID, Deadline.from_budget(8.0, clock)) for _ in range(5)]
        probes = [d for d in actions if d.reason == "probe"]
        assert first.action == ACTION_REROUTE
        assert len(probes) == 1 and probes[0].action == ACTION_KEEP and probes[0].model == MID
        assert all(d.action == ACTION_REROUTE for d in actions if d.reason != "probe")

    def test_no_probes_by_default(self):
        clock = FakeClock()
        guard, window, _ = make_guard(clock)
        feed(window, MID, 9.0, 30)
        feed(window, STRONG, 4.0, 30)
        decisions = [guard.decide(MID, Deadline.from_budget(8.0, clock)) for _ in range(10)]
        assert all(d.action == ACTION_REROUTE for d in decisions)

    def test_unknown_model(self):
        clock = FakeClock()
        guard, _, _ = make_guard(clock)
        with pytest.raises(ValueError):
            guard.decide("budget-blocked", Deadline.from_budget(8.0, clock))

    def test_replay_of_the_lunch_incident(self):
        """19 ноября, 11:54: медиана вызова mid-domestic растёт с 3 до 9 с, защита переключает средний класс на сильную."""
        clock = FakeClock()
        guard, window, _ = make_guard(clock)
        decisions = []
        for service_s in (3.0, 3.0, 9.0, 9.0, 9.0):          # по одному подокну на значение
            feed(window, MID, service_s, 8)
            feed(window, STRONG, 4.0, 8)
            deadline = Deadline.from_budget(8.0, clock, elapsed_s=0.74)
            decisions.append(guard.decide(MID, deadline, reserve_s=0.5).action)
            clock.advance(10.0)
        assert decisions[0] == ACTION_KEEP
        assert decisions[-1] == ACTION_REROUTE


@pytest.mark.unit
class TestHedgeBudget:
    def test_allows_at_most_max_share(self):
        budget = HedgeBudget(max_share=0.05)
        allowed = 0
        for _ in range(100):
            budget.register_request()
            if budget.allow_hedge():
                allowed += 1
        assert allowed == 5
        assert budget.share == pytest.approx(0.05)

    def test_first_hedge_waits_for_enough_requests(self):
        budget = HedgeBudget(max_share=0.05)
        for _ in range(19):
            budget.register_request()
        assert budget.allow_hedge() is False
        budget.register_request()
        assert budget.allow_hedge() is True
        assert budget.allow_hedge() is False        # отказ не меняет счётчик
        assert budget.share == pytest.approx(0.05)

    def test_share_without_requests(self):
        assert HedgeBudget().share == 0.0

    @pytest.mark.parametrize("value", [0.0, -0.1, 1.5])
    def test_invalid_share(self, value):
        with pytest.raises(ValueError):
            HedgeBudget(max_share=value)


@pytest.mark.integration
class TestLatencyGuardIntegration:
    """Требует запущенного сервиса с подключением из упражнения 2 (/query и /metrics/guard)."""

    def test_guard_wired_into_query(self):
        pytest.skip("Запускать вручную после подключения к API")
