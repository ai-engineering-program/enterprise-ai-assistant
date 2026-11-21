import threading

import pytest

from app.routing.cascade_guard import (
    DEFAULT_CAPACITY_PLAN,
    DEFAULT_RAMP_STEPS,
    DEFAULT_SHED_UTILIZATION,
    POOL_ANSWERS,
    POOL_OCR,
    POOL_ROUTER_LLM,
    RAMP_DONE,
    RAMP_IDLE,
    RAMP_ROLLED_BACK,
    RAMP_RUNNING,
    SMALL_LOCAL_SLOTS,
    STATE_CLOSED,
    STATE_HALF_OPEN,
    STATE_OPEN,
    TIER_ORDER,
    CapacityPlan,
    FallbackCapacity,
    RampController,
    RouteBreaker,
    RouteRejected,
    allocate_by_priority,
    call_with_cascade_guard,
    counts_as_failure,
    littles_slots,
    make_capacities,
    plan_redirect_quota,
    reserve_is_safe,
    shed_order,
    shed_tiers,
    wait_probability,
)
from app.routing.fallback import FallbackChain, ProviderError

STRONG = "strong-default"
MID = "mid-domestic"
SMALL = "small-local"


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def seq(*values):
    """Детерминированный «генератор случайных чисел»: выдаёт значения по кругу."""
    state = {"i": 0}

    def rng() -> float:
        value = values[state["i"] % len(values)]
        state["i"] += 1
        return value

    return rng


# ───────────────────────── Задание 1: ёмкость и постепенное переключение ─────────────────────────


@pytest.mark.unit
class TestCapacityMath:
    def test_littles_law(self):
        assert littles_slots(0.78, 4.0) == pytest.approx(3.12)
        assert littles_slots(0.0, 11.6) == 0.0

    @pytest.mark.parametrize("rate,hold", [(-0.1, 1.0), (1.0, -1.0), (float("nan"), 1.0)])
    def test_littles_rejects_bad_input(self, rate, hold):
        with pytest.raises(ValueError):
            littles_slots(rate, hold)

    def test_wait_probability_known_values(self):
        assert wait_probability(8, 4.7) == pytest.approx(0.127, abs=0.002)
        assert wait_probability(7, 4.7) == pytest.approx(0.257, abs=0.002)
        assert wait_probability(6, 4.7) == pytest.approx(0.485, abs=0.002)
        assert wait_probability(8, 7.8) == pytest.approx(0.92, abs=0.005)

    def test_wait_probability_single_server_is_utilization(self):
        assert wait_probability(1, 0.5) == pytest.approx(0.5)

    def test_wait_probability_overload_and_idle(self):
        assert wait_probability(8, 8.0) == 1.0
        assert wait_probability(8, 12.0) == 1.0
        assert wait_probability(8, 0.0) == 0.0

    def test_wait_probability_rejects_bad_input(self):
        with pytest.raises(ValueError):
            wait_probability(0, 1.0)
        with pytest.raises(ValueError):
            wait_probability(4, -1.0)

    def test_redirect_quota_is_headroom_rounded_down(self):
        assert plan_redirect_quota(8, 4.7) == 3
        assert plan_redirect_quota(6, 2.3) == 3
        assert plan_redirect_quota(8, 8.0) == 0
        assert plan_redirect_quota(8, 9.5) == 0

    def test_redirect_quota_margin(self):
        assert plan_redirect_quota(8, 4.7, margin_slots=1.0) == 2

    def test_redirect_quota_exact_integer_headroom(self):
        assert plan_redirect_quota(8, 5.0) == 3

    def test_redirect_quota_rejects_bad_input(self):
        with pytest.raises(ValueError):
            plan_redirect_quota(0, 1.0)
        with pytest.raises(ValueError):
            plan_redirect_quota(8, -1.0)

    def test_reserve_is_not_free_on_strong(self):
        assert reserve_is_safe(8, 0, 4.7) is True
        assert reserve_is_safe(8, 1, 4.7) is False
        assert reserve_is_safe(8, 2, 4.7) is False

    def test_reserve_on_mid_and_small(self):
        assert reserve_is_safe(6, 1, 2.3) is True
        assert reserve_is_safe(6, 2, 2.3) is False
        assert reserve_is_safe(10, 3, 1.3) is True

    def test_reserve_threshold_is_configurable(self):
        assert reserve_is_safe(8, 1, 4.7, max_wait_probability=0.30) is True

    def test_reserve_rejects_impossible_reserve(self):
        with pytest.raises(ValueError):
            reserve_is_safe(8, 8, 1.0)
        with pytest.raises(ValueError):
            reserve_is_safe(8, -1, 1.0)


@pytest.mark.unit
class TestFallbackCapacity:
    def test_primary_traffic_uses_all_slots_without_reserve(self):
        cap = FallbackCapacity(3)
        assert [cap.try_acquire() for _ in range(4)] == [True, True, True, False]
        assert cap.in_flight == 3
        assert cap.utilization == pytest.approx(1.0)

    def test_reserved_slots_are_closed_to_primary_traffic(self):
        cap = FallbackCapacity(5, reserved=2)
        assert [cap.try_acquire() for _ in range(4)] == [True, True, True, False]
        assert cap.try_acquire(redirected=True) is True      # резерв доступен только перебрасываемым
        assert cap.try_acquire(redirected=True) is True
        assert cap.try_acquire(redirected=True) is False     # слоты кончились

    def test_redirect_quota_caps_redirected_traffic(self):
        cap = FallbackCapacity(8, redirect_quota=3)
        assert [cap.try_acquire(redirected=True) for _ in range(4)] == [True, True, True, False]
        assert cap.redirected_in_flight == 3
        assert cap.in_flight == 3
        assert cap.try_acquire() is True                     # своему трафику квота не мешает

    def test_redirected_cannot_exceed_total_limit(self):
        cap = FallbackCapacity(4, redirect_quota=4)
        for _ in range(3):
            assert cap.try_acquire() is True
        assert cap.try_acquire(redirected=True) is True
        assert cap.try_acquire(redirected=True) is False

    def test_zero_quota_means_no_redirected_traffic(self):
        cap = FallbackCapacity(4, redirect_quota=0)
        assert cap.try_acquire(redirected=True) is False
        assert cap.try_acquire() is True

    def test_release_frees_slot(self):
        cap = FallbackCapacity(1)
        assert cap.try_acquire()
        assert not cap.try_acquire()
        cap.release()
        assert cap.try_acquire()

    def test_release_of_redirected_restores_quota(self):
        cap = FallbackCapacity(4, redirect_quota=1)
        assert cap.try_acquire(redirected=True)
        assert not cap.try_acquire(redirected=True)
        cap.release(redirected=True)
        assert cap.redirected_in_flight == 0
        assert cap.try_acquire(redirected=True)

    def test_release_without_acquire_raises(self):
        cap = FallbackCapacity(2)
        with pytest.raises(ValueError):
            cap.release()
        cap.try_acquire()
        with pytest.raises(ValueError):
            cap.release(redirected=True)

    def test_zombie_slot_stays_busy_until_provider_finishes(self):
        clock = FakeClock()
        cap = FallbackCapacity(2, clock=clock)
        assert cap.try_acquire()
        cap.release(linger_s=4.0)                            # клиент ушёл, провайдер продолжает считать
        assert cap.in_flight == 1
        assert cap.lingering == 1
        clock.advance(3.9)
        assert cap.in_flight == 1
        clock.advance(0.2)
        assert cap.in_flight == 0
        assert cap.lingering == 0

    def test_zombie_blocks_new_calls(self):
        clock = FakeClock()
        cap = FallbackCapacity(1, clock=clock)
        cap.try_acquire()
        cap.release(linger_s=2.0)
        assert cap.try_acquire() is False
        clock.advance(2.0)
        assert cap.try_acquire() is True

    def test_lingering_redirected_counts_against_quota(self):
        clock = FakeClock()
        cap = FallbackCapacity(8, redirect_quota=1, clock=clock)
        cap.try_acquire(redirected=True)
        cap.release(redirected=True, linger_s=5.0)
        assert cap.redirected_in_flight == 1
        assert cap.try_acquire(redirected=True) is False
        clock.advance(5.0)
        assert cap.try_acquire(redirected=True) is True

    def test_negative_linger_is_rejected(self):
        cap = FallbackCapacity(2)
        cap.try_acquire()
        with pytest.raises(ValueError):
            cap.release(linger_s=-1.0)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"limit": 0},
            {"limit": 4, "reserved": -1},
            {"limit": 4, "reserved": 4},
            {"limit": 4, "redirect_quota": -1},
            {"limit": 4, "redirect_quota": 5},
        ],
    )
    def test_bad_parameters_raise(self, kwargs):
        with pytest.raises(ValueError):
            FallbackCapacity(**kwargs)

    def test_snapshot_counts_rejections(self):
        cap = FallbackCapacity(1, redirect_quota=1)
        cap.try_acquire()
        cap.try_acquire()
        cap.try_acquire(redirected=True)
        snap = cap.snapshot()
        assert snap["limit"] == 1
        assert snap["in_flight"] == 1
        assert snap["rejected_primary"] == 1
        assert snap["rejected_redirected"] == 1

    def test_threads_never_exceed_limit(self):
        cap = FallbackCapacity(5)
        granted = []
        barrier = threading.Barrier(20)

        def worker():
            barrier.wait()
            granted.append(cap.try_acquire())

        threads = [threading.Thread(target=worker) for _ in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert sum(granted) == 5
        assert cap.in_flight == 5


@pytest.mark.unit
class TestCapacityPlan:
    def test_small_local_pools_sum_to_16(self):
        pools = [DEFAULT_CAPACITY_PLAN[name].limit for name in (POOL_ANSWERS, POOL_ROUTER_LLM, POOL_OCR)]
        assert sum(pools) == SMALL_LOCAL_SLOTS == 16
        assert DEFAULT_CAPACITY_PLAN[POOL_ROUTER_LLM].limit == 4

    def test_models_keep_limits_from_lesson_4_4(self):
        assert DEFAULT_CAPACITY_PLAN[STRONG].limit == 8
        assert DEFAULT_CAPACITY_PLAN[MID].limit == 6

    def test_quotas_follow_planning_formula(self):
        assert DEFAULT_CAPACITY_PLAN[STRONG].redirect_quota == plan_redirect_quota(8, 4.7) == 3
        assert DEFAULT_CAPACITY_PLAN[MID].redirect_quota == plan_redirect_quota(6, 2.3) == 3

    def test_default_plan_reserves_are_safe(self):
        own_peak = {STRONG: 4.7, MID: 2.3, POOL_ANSWERS: 1.3}
        for name, peak in own_peak.items():
            plan = DEFAULT_CAPACITY_PLAN[name]
            assert reserve_is_safe(plan.limit, plan.reserved, peak), name

    def test_router_and_ocr_pools_take_no_redirected_traffic(self):
        assert DEFAULT_CAPACITY_PLAN[POOL_ROUTER_LLM].redirect_quota == 0
        assert DEFAULT_CAPACITY_PLAN[POOL_OCR].redirect_quota == 0

    def test_make_capacities_builds_objects_from_plan(self):
        caps = make_capacities()
        assert set(caps) == set(DEFAULT_CAPACITY_PLAN)
        strong = caps[STRONG]
        assert [strong.try_acquire(redirected=True) for _ in range(4)] == [True, True, True, False]
        assert caps[POOL_ROUTER_LLM].try_acquire(redirected=True) is False
        assert all(caps[POOL_ROUTER_LLM].try_acquire() for _ in range(4))
        assert caps[POOL_ROUTER_LLM].try_acquire() is False

    def test_make_capacities_custom_plan_and_clock(self):
        clock = FakeClock()
        caps = make_capacities({"x": CapacityPlan(limit=2)}, clock=clock)
        caps["x"].try_acquire()
        caps["x"].release(linger_s=1.0)
        assert caps["x"].in_flight == 1
        clock.advance(1.0)
        assert caps["x"].in_flight == 0


@pytest.mark.unit
class TestRampController:
    def make(self, **kwargs):
        clock = FakeClock()
        kwargs.setdefault("rng", lambda: 0.0)
        kwargs.setdefault("min_samples", 5)
        return clock, RampController(clock=clock, step_s=100.0, jitter_s=20.0, **kwargs)

    def feed(self, ramp, n, ok=True):
        for _ in range(n):
            ramp.report(ok)

    def test_default_steps(self):
        assert DEFAULT_RAMP_STEPS == (0.10, 0.25, 0.50, 1.0)

    def test_idle_before_start_sends_nothing(self):
        _, ramp = self.make()
        assert ramp.state == RAMP_IDLE
        assert ramp.share == 0.0
        assert ramp.allow() is False

    def test_start_begins_with_first_step(self):
        _, ramp = self.make()
        ramp.start()
        assert ramp.state == RAMP_RUNNING
        assert ramp.share == 0.10
        assert ramp.stage == 0

    def test_does_not_advance_before_step_time(self):
        clock, ramp = self.make()
        ramp.start()
        self.feed(ramp, 10)
        clock.advance(99.0)
        assert ramp.advance() == RAMP_RUNNING
        assert ramp.share == 0.10

    def test_advances_after_time_with_healthy_samples(self):
        clock, ramp = self.make()
        ramp.start()
        self.feed(ramp, 10)
        clock.advance(100.0)
        ramp.advance()
        assert ramp.share == 0.25
        assert ramp.stage == 1

    def test_full_ramp_reaches_done(self):
        clock, ramp = self.make()
        ramp.start()
        seen = [ramp.share]
        for _ in range(3):
            self.feed(ramp, 10)
            clock.advance(100.0)
            ramp.advance()
            seen.append(ramp.share)
        assert seen == [0.10, 0.25, 0.50, 1.0]
        assert ramp.state == RAMP_DONE
        assert ramp.allow() is True

    def test_waits_for_enough_samples(self):
        clock, ramp = self.make()
        ramp.start()
        self.feed(ramp, 4)                      # меньше min_samples = 5
        clock.advance(500.0)
        assert ramp.advance() == RAMP_RUNNING
        assert ramp.share == 0.10
        ramp.report(True)
        ramp.advance()
        assert ramp.share == 0.25

    def test_samples_reset_on_each_step(self):
        clock, ramp = self.make()
        ramp.start()
        self.feed(ramp, 10)
        clock.advance(100.0)
        ramp.advance()
        clock.advance(100.0)
        assert ramp.advance() == RAMP_RUNNING   # на новой ступени ещё нет ни одного наблюдения
        assert ramp.share == 0.25

    def test_rolls_back_on_errors(self):
        clock, ramp = self.make(max_error_share=0.10)
        ramp.start()
        self.feed(ramp, 8)
        self.feed(ramp, 2, ok=False)            # 20% ошибок > 10%
        clock.advance(100.0)
        assert ramp.advance() == RAMP_ROLLED_BACK
        assert ramp.share == 0.0
        assert ramp.allow() is False
        assert ramp.rollbacks == 1

    def test_error_share_at_limit_is_allowed(self):
        clock, ramp = self.make(max_error_share=0.20)
        ramp.start()
        self.feed(ramp, 8)
        self.feed(ramp, 2, ok=False)            # ровно 20%
        clock.advance(100.0)
        ramp.advance()
        assert ramp.share == 0.25

    def test_restart_after_rollback(self):
        clock, ramp = self.make(max_error_share=0.0)
        ramp.start()
        self.feed(ramp, 5, ok=False)
        clock.advance(100.0)
        ramp.advance()
        ramp.start()
        assert ramp.state == RAMP_RUNNING
        assert ramp.share == 0.10
        assert ramp.rollbacks == 1

    def test_reports_outside_running_state_are_ignored(self):
        _, ramp = self.make()
        ramp.report(False)
        ramp.start()
        clock = ramp._clock
        clock.advance(100.0)
        self.feed(ramp, 5)
        ramp.advance()
        assert ramp.share == 0.25               # старая ошибка до start() не засчитана

    def test_jitter_shifts_step_time_per_instance(self):
        clock_a, early = self.make(rng=lambda: 0.0)
        clock_b, late = self.make(rng=lambda: 1.0)
        for ramp in (early, late):
            ramp.start()
            self.feed(ramp, 10)
        clock_a.advance(100.0)
        clock_b.advance(100.0)
        early.advance()
        late.advance()
        assert early.share == 0.25
        assert late.share == 0.10               # удержание 100 + 1,0 * 20 = 120 с
        clock_b.advance(20.0)
        late.advance()
        assert late.share == 0.25

    def test_allow_follows_share(self):
        _, ramp = self.make(rng=seq(0.0, 0.09, 0.10, 0.5, 0.99))
        ramp.start()                            # первое значение rng ушло на разброс времени ступени
        assert [ramp.allow() for _ in range(4)] == [True, False, False, False]

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"steps": ()},
            {"steps": (0.1, 0.5)},              # последняя ступень должна быть 1,0
            {"steps": (0.5, 0.25, 1.0)},        # не по возрастанию
            {"steps": (0.0, 1.0)},
            {"steps": (0.5, 0.5, 1.0)},
            {"step_s": 0},
            {"jitter_s": -1},
            {"max_error_share": 1.0},
            {"min_samples": 0},
        ],
    )
    def test_bad_parameters_raise(self, kwargs):
        with pytest.raises(ValueError):
            RampController(**kwargs)


# ───────────────────────── Задание 2: предохранитель, приоритеты, подключение к цепочке ─────────────────────────


@pytest.mark.unit
class TestRouteBreaker:
    def make(self, **kwargs):
        clock = FakeClock()
        kwargs.setdefault("rng", lambda: 0.0)
        kwargs.setdefault("min_requests", 4)
        kwargs.setdefault("failure_share", 0.5)
        kwargs.setdefault("window_s", 30.0)
        kwargs.setdefault("open_s", 30.0)
        kwargs.setdefault("half_open_probes", 2)
        return clock, RouteBreaker(MID, clock=clock, **kwargs)

    def trip(self, breaker):
        for _ in range(4):
            breaker.record(False)

    def test_starts_closed_and_allows(self):
        _, b = self.make()
        assert b.state == STATE_CLOSED
        assert b.allow() is True

    def test_does_not_open_on_small_sample(self):
        _, b = self.make()
        for _ in range(3):
            b.record(False)
        assert b.state == STATE_CLOSED

    def test_opens_when_failure_share_reached(self):
        _, b = self.make()
        b.record(True)
        b.record(True)
        b.record(False)
        assert b.state == STATE_CLOSED
        b.record(False)                          # 2 из 4 = 50%
        assert b.state == STATE_OPEN
        assert b.allow() is False

    def test_stays_closed_below_threshold(self):
        _, b = self.make()
        for ok in (True, True, True, False, True, True):
            b.record(ok)
        assert b.state == STATE_CLOSED

    def test_old_failures_leave_the_window(self):
        clock, b = self.make()
        b.record(False)
        b.record(False)
        b.record(False)
        clock.advance(31.0)
        b.record(False)                          # три старых ошибки уже не в окне: наблюдений меньше 4
        assert b.state == STATE_CLOSED

    def test_open_until_timeout_then_half_open(self):
        clock, b = self.make()
        self.trip(b)
        clock.advance(29.9)
        assert b.state == STATE_OPEN
        clock.advance(0.2)
        assert b.state == STATE_HALF_OPEN

    def test_half_open_allows_only_limited_probes(self):
        clock, b = self.make()
        self.trip(b)
        clock.advance(30.0)
        assert [b.allow() for _ in range(3)] == [True, True, False]

    def test_successful_probes_close_breaker(self):
        clock, b = self.make()
        self.trip(b)
        clock.advance(30.0)
        b.allow()
        b.record(True)
        assert b.state == STATE_HALF_OPEN
        b.allow()
        b.record(True)
        assert b.state == STATE_CLOSED
        assert b.allow() is True

    def test_failed_probe_reopens_for_full_period(self):
        clock, b = self.make()
        self.trip(b)
        clock.advance(30.0)
        b.allow()
        b.record(False)
        assert b.state == STATE_OPEN
        assert b.snapshot()["opened"] == 2
        clock.advance(29.0)
        assert b.state == STATE_OPEN
        clock.advance(1.0)
        assert b.state == STATE_HALF_OPEN

    def test_history_is_cleared_after_closing(self):
        clock, b = self.make()
        self.trip(b)
        clock.advance(30.0)
        for _ in range(2):
            b.allow()
            b.record(True)
        b.record(False)                          # одна ошибка не должна сразу открыть: старые ошибки забыты
        assert b.state == STATE_CLOSED

    def test_late_results_do_not_matter_while_open(self):
        _, b = self.make()
        self.trip(b)
        b.record(True)
        b.record(True)
        assert b.state == STATE_OPEN

    def test_open_period_has_per_instance_jitter(self):
        clock_a, early = self.make(rng=lambda: 0.0, jitter=0.5)
        clock_b, late = self.make(rng=lambda: 1.0, jitter=0.5)
        self.trip(early)
        self.trip(late)
        clock_a.advance(30.0)
        clock_b.advance(30.0)
        assert early.state == STATE_HALF_OPEN
        assert late.state == STATE_OPEN          # 30 * (1 + 0,5 * 1,0) = 45 с
        clock_b.advance(15.0)
        assert late.state == STATE_HALF_OPEN

    def test_rejected_calls_are_counted(self):
        _, b = self.make()
        self.trip(b)
        b.allow()
        b.allow()
        assert b.snapshot()["rejected"] == 2
        assert b.snapshot()["state"] == STATE_OPEN

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"failure_share": 0.0},
            {"failure_share": 1.5},
            {"min_requests": 0},
            {"window_s": 0},
            {"open_s": 0},
            {"jitter": -0.1},
            {"half_open_probes": 0},
        ],
    )
    def test_bad_parameters_raise(self, kwargs):
        with pytest.raises(ValueError):
            RouteBreaker(MID, **kwargs)

    def test_empty_name_raises(self):
        with pytest.raises(ValueError):
            RouteBreaker("")


@pytest.mark.unit
class TestCountsAsFailure:
    @pytest.mark.parametrize(
        "error",
        [
            ProviderError("x", status=503),
            ProviderError("x", status=429, retry_after_s=2.0),
            ProviderError("x", status=429, retry_after_s=0.5),
            ProviderError("x", kind="connection"),
            ProviderError("x", kind="timeout"),
            TimeoutError(),
            ConnectionResetError(),
        ],
    )
    def test_provider_trouble_counts(self, error):
        assert counts_as_failure(error) is True

    @pytest.mark.parametrize(
        "error",
        [
            ProviderError("x", status=400),
            ProviderError("x", status=401),
            ProviderError("x", kind="content_policy"),
            ProviderError("x", kind="context_length"),
            KeyError("bug"),
        ],
    )
    def test_our_own_errors_do_not_count(self, error):
        assert counts_as_failure(error) is False


@pytest.mark.unit
class TestShedding:
    def test_default_tier_order(self):
        assert TIER_ORDER == ("frontline", "executive", "legal", "standard", "batch")

    def test_shed_order_starts_with_batch(self):
        assert shed_order(["executive", "batch", "frontline", "standard", "legal"]) == [
            "batch", "standard", "legal", "executive", "frontline",
        ]

    def test_shed_order_of_subset_and_empty(self):
        assert shed_order(["frontline", "batch"]) == ["batch", "frontline"]
        assert shed_order([]) == []

    def test_unknown_tier_is_treated_as_standard(self):
        assert shed_order(["frontline", "service", "batch"]) == ["batch", "service", "frontline"]

    def test_shed_order_does_not_mutate_input(self):
        tiers = ["frontline", "batch"]
        shed_order(tiers)
        assert tiers == ["frontline", "batch"]

    def test_default_thresholds_match_lesson_4_4(self):
        assert DEFAULT_SHED_UTILIZATION["batch"] == 0.75

    def test_shed_tiers_by_utilization(self):
        assert shed_tiers(0.50) == []
        assert shed_tiers(0.75) == []                 # граница не включается: «занято БОЛЬШЕ 75%»
        assert shed_tiers(0.875) == ["batch"]         # 7 слотов из 8
        assert shed_tiers(1.0) == ["batch", "standard"]

    def test_protected_tiers_are_never_shed_by_utilization(self):
        assert "frontline" not in shed_tiers(5.0)
        assert "executive" not in shed_tiers(5.0)
        assert "legal" not in shed_tiers(5.0)

    def test_custom_thresholds_sorted_in_shed_order(self):
        assert shed_tiers(0.95, {"frontline": 0.9, "batch": 0.1, "standard": 0.5}) == ["batch", "standard", "frontline"]

    def test_allocate_serves_protected_tiers_first(self):
        admitted, shed = allocate_by_priority(5, {"batch": 10, "executive": 2, "frontline": 2, "standard": 4})
        assert admitted == {"frontline": 2, "executive": 2, "standard": 1, "batch": 0}
        assert shed == {"frontline": 0, "executive": 0, "standard": 3, "batch": 10}

    def test_allocate_with_enough_slots_sheds_nothing(self):
        admitted, shed = allocate_by_priority(100, {"batch": 10, "standard": 4})
        assert admitted == {"batch": 10, "standard": 4}
        assert shed == {"batch": 0, "standard": 0}

    def test_allocate_zero_slots_sheds_everything(self):
        admitted, shed = allocate_by_priority(0, {"frontline": 3, "batch": 1})
        assert admitted == {"frontline": 0, "batch": 0}
        assert shed == {"frontline": 3, "batch": 1}

    def test_allocate_conserves_demand(self):
        demand = {"frontline": 7, "executive": 3, "legal": 1, "standard": 9, "batch": 20}
        admitted, shed = allocate_by_priority(12, demand)
        assert sum(admitted.values()) == 12
        assert all(admitted[t] + shed[t] == demand[t] for t in demand)

    def test_allocate_rejects_negative_input(self):
        with pytest.raises(ValueError):
            allocate_by_priority(-1, {"batch": 1})
        with pytest.raises(ValueError):
            allocate_by_priority(1, {"batch": -1})


@pytest.mark.unit
class TestCallWithCascadeGuard:
    """Нужны call_with_fallback и classify_error из урока 6.1."""

    CHAIN = FallbackChain(MID, (STRONG, SMALL))

    def setup_objects(self, clock=None):
        clock = clock or FakeClock()
        caps = {
            MID: FallbackCapacity(6, clock=clock),
            STRONG: FallbackCapacity(8, redirect_quota=1, clock=clock),
            SMALL: FallbackCapacity(10, redirect_quota=4, clock=clock),
        }
        breakers = {m: RouteBreaker(m, clock=clock, rng=lambda: 0.0, min_requests=2, half_open_probes=1)
                    for m in (MID, STRONG, SMALL)}
        return clock, caps, breakers

    @staticmethod
    def make_call(failing=(), error=None, log=None):
        error = error or ProviderError("down", status=503)

        def call(model, timeout_s):
            if log is not None:
                log.append(model)
            if model in failing:
                raise error
            return f"answer from {model}"

        return call

    def test_healthy_primary_answers_without_trace(self):
        _, caps, breakers = self.setup_objects()
        result = call_with_cascade_guard(self.CHAIN, self.make_call(), capacities=caps, breakers=breakers)
        assert result.ok and result.model == MID
        assert result.reason == ""
        assert caps[MID].in_flight == 0              # слот освобождён

    def test_failure_switches_and_redirected_slot_is_released(self):
        _, caps, breakers = self.setup_objects()
        result = call_with_cascade_guard(self.CHAIN, self.make_call(failing={MID}), capacities=caps, breakers=breakers)
        assert result.ok and result.model == STRONG
        assert "served_by:strong-default" in result.reason
        assert caps[STRONG].in_flight == 0
        assert caps[MID].in_flight == 0

    def test_redirect_quota_sends_excess_to_next_link(self):
        _, caps, breakers = self.setup_objects()
        assert caps[STRONG].try_acquire(redirected=True)   # квота на strong уже занята другим запросом
        log = []
        result = call_with_cascade_guard(self.CHAIN, self.make_call(failing={MID}, log=log),
                                         capacities=caps, breakers=breakers)
        assert result.ok and result.model == SMALL
        assert STRONG not in log                          # до провайдера этот вызов не дошёл
        assert "guard:strong-default:capacity" in result.reason

    def test_primary_traffic_is_not_limited_by_redirect_quota(self):
        _, caps, breakers = self.setup_objects()
        strong_chain = FallbackChain(STRONG, (MID,))
        assert caps[STRONG].try_acquire(redirected=True)
        result = call_with_cascade_guard(strong_chain, self.make_call(), capacities=caps, breakers=breakers)
        assert result.ok and result.model == STRONG

    def test_open_breaker_skips_provider_without_a_call(self):
        _, caps, breakers = self.setup_objects()
        for _ in range(2):
            breakers[MID].record(False)
        assert breakers[MID].state == STATE_OPEN
        log = []
        result = call_with_cascade_guard(self.CHAIN, self.make_call(log=log), capacities=caps, breakers=breakers)
        assert result.ok and result.model == STRONG
        assert MID not in log
        assert "guard:mid-domestic:breaker_open" in result.reason
        assert caps[MID].in_flight == 0                   # слот, взятый перед проверкой предохранителя, возвращён

    def test_provider_failures_open_breaker(self):
        _, caps, breakers = self.setup_objects()
        for _ in range(2):
            call_with_cascade_guard(self.CHAIN, self.make_call(failing={MID}), capacities=caps, breakers=breakers)
        assert breakers[MID].state == STATE_OPEN

    def test_our_own_errors_do_not_open_breaker(self):
        _, caps, breakers = self.setup_objects()
        for _ in range(5):
            call_with_cascade_guard(self.CHAIN, self.make_call(failing={MID}, error=ProviderError("bad", status=400)),
                                    capacities=caps, breakers=breakers)
        assert breakers[MID].state == STATE_CLOSED

    def test_success_is_recorded_for_breaker(self):
        _, caps, breakers = self.setup_objects()
        call_with_cascade_guard(self.CHAIN, self.make_call(), capacities=caps, breakers=breakers)
        assert breakers[MID].snapshot()["window_requests"] == 1
        assert breakers[MID].snapshot()["window_failures"] == 0

    def test_guard_rejections_are_not_counted_as_provider_failures(self):
        _, caps, breakers = self.setup_objects()
        assert caps[STRONG].try_acquire(redirected=True)
        call_with_cascade_guard(self.CHAIN, self.make_call(failing={MID}), capacities=caps, breakers=breakers)
        assert breakers[STRONG].snapshot()["window_requests"] == 0

    def test_timeout_leaves_zombie_slot_when_cancel_does_not_reach_provider(self):
        clock, caps, breakers = self.setup_objects()
        chain = FallbackChain(STRONG, (MID,))
        result = call_with_cascade_guard(chain, self.make_call(failing={STRONG}, error=TimeoutError()),
                                         capacities=caps, breakers=breakers, linger_s={STRONG: 4.0})
        assert result.model == MID
        assert caps[STRONG].lingering == 1
        clock.advance(4.0)
        assert caps[STRONG].lingering == 0

    def test_timeout_without_linger_frees_slot_at_once(self):
        _, caps, breakers = self.setup_objects()
        chain = FallbackChain(STRONG, (MID,))
        call_with_cascade_guard(chain, self.make_call(failing={STRONG}, error=TimeoutError()),
                                capacities=caps, breakers=breakers)
        assert caps[STRONG].in_flight == 0

    def test_non_timeout_error_never_lingers(self):
        _, caps, breakers = self.setup_objects()
        call_with_cascade_guard(self.CHAIN, self.make_call(failing={MID}), capacities=caps, breakers=breakers,
                                linger_s={MID: 10.0})
        assert caps[MID].lingering == 0

    def test_models_without_capacity_or_breaker_still_work(self):
        result = call_with_cascade_guard(self.CHAIN, self.make_call(failing={MID}), capacities={}, breakers={})
        assert result.ok and result.model == STRONG

    def test_chain_exhausted_when_every_route_is_rejected(self):
        _, caps, breakers = self.setup_objects()
        for model in (MID, STRONG, SMALL):
            for _ in range(2):
                breakers[model].record(False)
        log = []
        result = call_with_cascade_guard(self.CHAIN, self.make_call(log=log), capacities=caps, breakers=breakers)
        assert result.ok is False
        assert log == []
        assert "guard:mid-domestic:breaker_open" in result.reason
        assert result.reason.endswith("exhausted")

    def test_fallback_options_are_passed_through(self):
        _, caps, breakers = self.setup_objects()
        result = call_with_cascade_guard(
            self.CHAIN, self.make_call(failing={MID}), capacities=caps, breakers=breakers,
            admit=lambda model: ("personal_data",) if model == STRONG else (),
        )
        assert result.model == SMALL
        assert "skipped:strong-default:personal_data" in result.reason

    def test_route_rejected_is_a_provider_error(self):
        error = RouteRejected(STRONG, "capacity")
        assert isinstance(error, ProviderError)
        assert error.model == STRONG
        assert error.reason == "capacity"


@pytest.mark.integration
class TestCascadeGuardIntegration:
    """Нужен запущенный сервис «Навигатор» и стенд с имитацией отказа провайдера. Запуск вручную: pytest -m integration."""

    def test_metrics_endpoint_reports_capacity_and_breakers(self):
        pytest.skip("Требуется запущенный сервис: GET /metrics/cascade (снимки ёмкости и предохранителей)")

    def test_provider_failure_does_not_exhaust_fallback(self):
        pytest.skip("Требуется стенд: отключить mid-domestic, дать пиковую нагрузку, проверить потери собственного трафика strong")
