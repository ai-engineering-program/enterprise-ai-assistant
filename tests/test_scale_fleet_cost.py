import math
import random
from dataclasses import dataclass

import pytest

from app.scaling.fleet_cost import (
    REPLACE_NONE,
    REPLACE_ON_DEMAND,
    REPLACE_SPOT,
    AvailabilityLimits,
    MixPolicy,
    PriceBook,
    SpotConfig,
    allocate_hour,
    best_reserved,
    day_report,
    effective_price_rub_h,
    exponential_notice,
    hourly_to_rate,
    job_loss_probability,
    optimal_reserved_percentile,
    paid_not_ready_cost_rub,
    percentile_reserved,
    profile_from_rps,
    required_replicas,
    simulate_spot,
    spot_breakeven_loss_share,
)

PRICES = PriceBook()  # reserved 180, on-demand 300, spot 105 (условные)
NEVER = math.inf

# суточный профиль примера урока: rps -> реплики (goodput 7.5 rps, загрузка 0.7)
DAY_RPS = [6, 5, 5, 5, 6, 8, 14, 22, 30, 38, 42, 44, 40, 43, 45, 41, 36, 28, 20, 15, 12, 10, 8, 7]
DAY = [2, 1, 1, 1, 2, 2, 3, 5, 6, 8, 8, 9, 8, 9, 9, 8, 7, 6, 4, 3, 3, 2, 2, 2]
NIGHT_BATCH = [0, 4, 4, 4, 4] + [0] * 19


def sampler(*values: float):
    """Источник «через сколько секунд придёт уведомление»: значения по очереди, дальше — никогда."""
    it = iter(values)
    calls = []

    def draw() -> float:
        calls.append(1)
        return next(it, NEVER)

    draw.calls = calls  # type: ignore[attr-defined]
    return draw


# ---------------------------------------------------------------- часть 1: слои и стоимость


@pytest.mark.unit
class TestReplicasAndPercentile:
    def test_required_replicas(self):
        assert required_replicas(24.0, 7.5, 0.7) == 5  # 24 / 5.25 = 4.57
        assert required_replicas(5.25, 7.5, 0.7) == 1
        assert required_replicas(0.0, 7.5) == 0

    def test_required_replicas_rounds_up_without_float_noise(self):
        assert required_replicas(10.5, 7.5, 0.7) == 2  # 10.5 / 5.25 ровно 2
        assert required_replicas(0.7 * 3, 1.0, 0.7) == 3  # шум float не добавляет реплику

    @pytest.mark.parametrize(
        "args",
        [(-1, 7.5, 0.7), (1, 0, 0.7), (1, 7.5, 0), (1, 7.5, 1.5), (float("nan"), 7.5, 0.7), (True, 7.5, 0.7)],
    )
    def test_required_replicas_rejects_garbage(self, args):
        with pytest.raises(ValueError):
            required_replicas(*args)

    def test_profile_from_rps_matches_lesson_example(self):
        assert profile_from_rps(DAY_RPS, 7.5, 0.7) == DAY

    def test_percentile_nearest_rank(self):
        values = [5, 1, 4, 2, 3]
        assert percentile_reserved(values, 0) == 1
        assert percentile_reserved(values, 20) == 1
        assert percentile_reserved(values, 21) == 2
        assert percentile_reserved(values, 50) == 3
        assert percentile_reserved(values, 100) == 5

    def test_percentile_day_profile(self):
        assert percentile_reserved(DAY, 40) == 3
        assert percentile_reserved(DAY, 95) == 9
        assert percentile_reserved(DAY, 50) == 3  # 12-е из 24 по возрастанию
        assert percentile_reserved(DAY, 51) == 4  # 13-е

    def test_percentile_does_not_mutate_input(self):
        values = [3, 1, 2]
        percentile_reserved(values, 50)
        assert values == [3, 1, 2]

    @pytest.mark.parametrize("pct", [-1, 101, float("nan"), True])
    def test_percentile_rejects_bad_pct(self, pct):
        with pytest.raises(ValueError):
            percentile_reserved([1, 2, 3], pct)

    def test_percentile_rejects_bad_profile(self):
        for bad in ([], [1, -1], [1.5], [True]):
            with pytest.raises(ValueError):
                percentile_reserved(bad, 50)

    def test_optimal_percentile_from_prices(self):
        assert optimal_reserved_percentile(PRICES) == pytest.approx(40.0)
        assert optimal_reserved_percentile(PriceBook(reserved_rub_h=150, on_demand_rub_h=300)) == pytest.approx(50.0)
        assert optimal_reserved_percentile(PriceBook(reserved_rub_h=300, on_demand_rub_h=300)) == pytest.approx(0.0)


@pytest.mark.unit
class TestAllocateHour:
    def test_reserved_fills_interactive_first(self):
        a = allocate_hour(5, 3, MixPolicy(reserved=4, batch_on_spot=True))
        assert (a.reserved_interactive, a.reserved_batch, a.reserved_idle) == (4, 0, 0)
        assert (a.on_demand_interactive, a.spot_batch) == (1, 3)
        assert a.interactive_unmet == 0 and a.batch_unmet == 0

    def test_idle_reserved_absorbs_batch_before_spot(self):
        a = allocate_hour(1, 3, MixPolicy(reserved=3, batch_on_spot=True))
        assert (a.reserved_interactive, a.reserved_batch, a.reserved_idle) == (1, 2, 0)
        assert a.spot_batch == 1 and a.on_demand == 0

    def test_idle_reserved_is_counted(self):
        a = allocate_hour(1, 0, MixPolicy(reserved=3))
        assert a.reserved_idle == 2

    def test_batch_on_demand_when_not_on_spot(self):
        a = allocate_hour(2, 4, MixPolicy(reserved=2, batch_on_spot=False))
        assert (a.on_demand_batch, a.spot_batch) == (4, 0)

    def test_interactive_spot_share_uses_floor(self):
        a = allocate_hour(4, 0, MixPolicy(reserved=1, interactive_spot_share=0.5))  # сверх reserved 3
        assert (a.spot_interactive, a.on_demand_interactive) == (1, 2)
        full = allocate_hour(4, 0, MixPolicy(reserved=0, interactive_spot_share=1.0))
        assert (full.spot_interactive, full.on_demand_interactive) == (4, 0)

    def test_spot_shortage_falls_back_to_on_demand_for_interactive(self):
        a = allocate_hour(4, 0, MixPolicy(reserved=0, interactive_spot_share=1.0), AvailabilityLimits(spot_max=1))
        assert (a.spot_interactive, a.on_demand_interactive, a.interactive_unmet) == (1, 3, 0)

    def test_no_capacity_means_unmet_interactive(self):
        a = allocate_hour(
            4, 0, MixPolicy(reserved=1, interactive_spot_share=1.0), AvailabilityLimits(on_demand_max=1, spot_max=1)
        )
        assert (a.reserved_interactive, a.spot_interactive, a.on_demand_interactive) == (1, 1, 1)
        assert a.interactive_unmet == 1

    def test_batch_is_deferred_not_moved_to_on_demand_when_spot_is_short(self):
        a = allocate_hour(0, 5, MixPolicy(batch_on_spot=True), AvailabilityLimits(spot_max=2))
        assert (a.spot_batch, a.on_demand_batch, a.batch_unmet) == (2, 0, 3)

    def test_interactive_takes_spot_before_batch(self):
        a = allocate_hour(2, 3, MixPolicy(interactive_spot_share=1.0), AvailabilityLimits(spot_max=3))
        assert (a.spot_interactive, a.spot_batch, a.batch_unmet) == (2, 1, 2)

    def test_rejects_bad_input(self):
        for args in ((-1, 0), (0, -1), (1.5, 0), (True, 0)):
            with pytest.raises(ValueError):
                allocate_hour(*args, MixPolicy())


@pytest.mark.unit
class TestDayReport:
    def test_small_day_exact_numbers(self):
        rep = day_report([2, 4], [1, 0], MixPolicy(reserved=2), PRICES)
        assert rep.hours == 2
        assert rep.reserved_rub == pytest.approx(2 * 2 * 180)
        assert rep.on_demand_rub == pytest.approx(2 * 300)
        assert rep.spot_rub == pytest.approx(105)
        assert rep.total_rub == pytest.approx(1425)
        assert rep.paid_replica_hours == pytest.approx(7)
        assert rep.idle_reserved_hours == 0 and rep.idle_share == 0
        assert rep.paid_utilization == pytest.approx(1.0)
        assert rep.in_slo_share == pytest.approx(1.0)
        assert rep.requests_in_slo == pytest.approx(7000)
        assert rep.cost_per_1000_rub == pytest.approx(1425 / 7)

    def test_idle_reserved_metrics(self):
        rep = day_report([1, 1], [2, 0], MixPolicy(reserved=2), PRICES)
        assert rep.idle_reserved_hours == pytest.approx(1)
        assert rep.paid_replica_hours == pytest.approx(5)
        assert rep.idle_share == pytest.approx(0.2)
        assert rep.paid_utilization == pytest.approx(0.8)
        assert rep.total_rub == pytest.approx(2 * 2 * 180 + 105)

    def test_all_on_demand_costs_demand_times_price(self):
        rep = day_report(DAY, [0] * 24, MixPolicy(batch_on_spot=False), PRICES)
        assert rep.total_rub == pytest.approx(sum(DAY) * 300)
        assert rep.cost_per_1000_rub == pytest.approx(300.0)
        assert rep.idle_share == 0

    def test_all_reserved_at_peak_wastes_idle_hours(self):
        rep = day_report(DAY, [0] * 24, MixPolicy(reserved=max(DAY)), PRICES)
        assert rep.total_rub == pytest.approx(9 * 24 * 180)
        assert rep.idle_reserved_hours == pytest.approx(9 * 24 - sum(DAY))
        assert rep.idle_share == pytest.approx(1 - sum(DAY) / (9 * 24))
        assert rep.cost_per_1000_rub > 300  # дороже on-demand: reserved под пик не окупился

    def test_mix_is_cheaper_than_both_extremes(self):
        zeros = [0] * 24
        all_od = day_report(DAY, zeros, MixPolicy(), PRICES).total_rub
        peak = day_report(DAY, zeros, MixPolicy(reserved=max(DAY)), PRICES).total_rub
        mix = day_report(DAY, zeros, MixPolicy(reserved=3), PRICES).total_rub
        assert mix < all_od and mix < peak
        assert (all_od, peak, mix) == pytest.approx((33300, 38880, 28260))

    def test_lesson_numbers(self):
        rep = day_report(DAY, NIGHT_BATCH, MixPolicy(reserved=3), PRICES)
        assert rep.total_rub == pytest.approx(29205)
        assert rep.idle_share == pytest.approx(0.0385, abs=1e-3)
        assert rep.cost_per_1000_rub == pytest.approx(229.96, abs=0.01)
        spot = day_report(DAY, NIGHT_BATCH, MixPolicy(interactive_spot_share=1.0), PRICES)
        assert spot.total_rub == pytest.approx(13335)

    def test_revocation_shock_hits_all_spot_hardest(self):
        shock = AvailabilityLimits(on_demand_max=0, spot_max=4)
        all_spot = day_report(DAY, NIGHT_BATCH, MixPolicy(interactive_spot_share=1.0), PRICES, shock)
        mixed = day_report(DAY, NIGHT_BATCH, MixPolicy(reserved=6), PRICES, shock)
        peak = day_report(DAY, NIGHT_BATCH, MixPolicy(reserved=9), PRICES, shock)
        assert all_spot.in_slo_share == pytest.approx(0.6486, abs=1e-3)
        assert all_spot.interactive_unmet_hours == pytest.approx(39)
        assert mixed.in_slo_share == pytest.approx(0.8378, abs=1e-3)
        assert peak.in_slo_share == pytest.approx(1.0)
        assert all_spot.total_rub < mixed.total_rub < peak.total_rub

    def test_batch_unmet_reported(self):
        rep = day_report([0, 0], [3, 3], MixPolicy(), PRICES, AvailabilityLimits(spot_max=1))
        assert rep.batch_unmet_hours == pytest.approx(4)
        assert rep.in_slo_share == 1.0  # нет интерактивной нагрузки

    def test_spot_loss_share_reduces_served_not_cost(self):
        base = day_report([4], [0], MixPolicy(interactive_spot_share=1.0), PRICES)
        lossy = day_report([4], [0], MixPolicy(interactive_spot_share=1.0), PRICES, spot_loss_share=0.25)
        assert lossy.total_rub == pytest.approx(base.total_rub)
        assert lossy.in_slo_share == pytest.approx(0.75)
        assert lossy.cost_per_1000_rub == pytest.approx(base.cost_per_1000_rub / 0.75)

    def test_zero_demand_day(self):
        rep = day_report([0, 0], [0, 0], MixPolicy(), PRICES)
        assert rep.total_rub == 0 and rep.cost_per_1000_rub == math.inf
        assert rep.idle_share == 0 and rep.paid_utilization == 0 and rep.in_slo_share == 1.0

    def test_validation(self):
        with pytest.raises(ValueError):
            day_report([1, 2], [0], MixPolicy(), PRICES)
        with pytest.raises(ValueError):
            day_report([], [], MixPolicy(), PRICES)
        with pytest.raises(ValueError):
            day_report([1], [0], MixPolicy(), PRICES, requests_per_replica_hour=0)
        with pytest.raises(ValueError):
            day_report([1], [0], MixPolicy(), PRICES, spot_loss_share=1.0)


@pytest.mark.unit
class TestBestReserved:
    def test_matches_percentile_rule_on_day_profile(self):
        zeros = [0] * 24
        assert best_reserved(DAY, zeros, PRICES, policy=MixPolicy(batch_on_spot=False)) == 3
        assert percentile_reserved(DAY, optimal_reserved_percentile(PRICES)) == 3

    @pytest.mark.parametrize("seed", range(8))
    def test_newsvendor_property_on_random_profiles(self, seed):
        rng = random.Random(seed)
        profile = [rng.randint(0, 12) for _ in range(24)]
        zeros = [0] * 24
        got = best_reserved(profile, zeros, PRICES)
        assert got == percentile_reserved(profile, optimal_reserved_percentile(PRICES))
        costs = {
            r: day_report(profile, zeros, MixPolicy(reserved=r), PRICES).total_rub for r in range(0, max(profile) + 1)
        }
        assert costs[got] == pytest.approx(min(costs.values()))

    def test_other_prices_shift_the_optimum(self):
        cheap = PriceBook(reserved_rub_h=90, on_demand_rub_h=300, spot_rub_h=100)
        zeros = [0] * 24
        assert best_reserved(DAY, zeros, cheap) > best_reserved(DAY, zeros, PRICES)
        assert best_reserved(DAY, zeros, PriceBook(reserved_rub_h=300, on_demand_rub_h=300)) in range(0, 10)

    def test_batch_on_demand_makes_reserved_worth_more(self):
        profile = [1] * 24
        batch = [2] * 24
        assert best_reserved(profile, batch, PRICES, policy=MixPolicy(batch_on_spot=False)) == 3
        assert best_reserved(profile, batch, PRICES, policy=MixPolicy(batch_on_spot=True)) == 1

    def test_respects_slo_floor_under_limits(self):
        tight = AvailabilityLimits(on_demand_max=0, spot_max=0)
        assert best_reserved([3, 3], [0, 0], PRICES, limits=tight) == 3
        assert best_reserved([3, 3], [0, 0], PRICES, limits=tight, min_in_slo_share=0.0) == 0
        assert best_reserved([3, 1], [0, 0], PRICES, limits=tight, min_in_slo_share=0.75) == 2
        assert best_reserved([3, 1], [0, 0], PRICES, limits=tight, min_in_slo_share=0.5) == 1

    def test_validation(self):
        with pytest.raises(ValueError):
            best_reserved([1], [0], PRICES, min_in_slo_share=1.5)
        with pytest.raises(ValueError):
            best_reserved([1, 2], [0], PRICES)


@pytest.mark.unit
class TestSpotEconomics:
    def test_breakeven_loss_share(self):
        assert spot_breakeven_loss_share(PRICES) == pytest.approx(0.65)
        assert spot_breakeven_loss_share(PriceBook(on_demand_rub_h=300, spot_rub_h=300)) == pytest.approx(0.0)

    def test_effective_price(self):
        assert effective_price_rub_h(105.0, 0.0) == pytest.approx(105.0)
        assert effective_price_rub_h(105.0, 0.5) == pytest.approx(210.0)
        assert effective_price_rub_h(105.0, spot_breakeven_loss_share(PRICES)) == pytest.approx(300.0)

    def test_effective_price_validation(self):
        for args in ((105.0, 1.0), (105.0, -0.1), (-1.0, 0.1), (float("inf"), 0.1)):
            with pytest.raises(ValueError):
                effective_price_rub_h(*args)

    def test_hourly_to_rate(self):
        assert hourly_to_rate(0.0) == 0.0
        assert hourly_to_rate(0.5) == pytest.approx(math.log(2))
        with pytest.raises(ValueError):
            hourly_to_rate(1.0)

    def test_job_loss_probability(self):
        assert job_loss_probability(0.05, 60, 120) == 0.0
        assert job_loss_probability(0.05, 120, 120) == 0.0
        assert job_loss_probability(0.05, 1800, 120) == pytest.approx(0.023653, abs=1e-6)
        assert job_loss_probability(0.2, 900, 120) == pytest.approx(0.047198, abs=1e-6)
        assert job_loss_probability(0.0, 1800, 0) == 0.0
        # без окна дорабатывания доля потерь растёт с длиной задачи
        assert job_loss_probability(0.05, 1800, 0) > job_loss_probability(0.05, 600, 0)
        # окно дорабатывания уменьшает потери
        assert job_loss_probability(0.05, 1800, 600) < job_loss_probability(0.05, 1800, 0)

    def test_job_loss_probability_validation(self):
        for args in ((0.05, 0, 10), (0.05, 100, -1), (1.0, 100, 10), (0.05, float("inf"), 10)):
            with pytest.raises(ValueError):
                job_loss_probability(*args)

    def test_paid_not_ready_cost(self):
        @dataclass
        class Snap:
            paid_not_ready_s: float

        snaps = [Snap(1800.0), Snap(5400.0), Snap(0.0)]
        assert paid_not_ready_cost_rub(snaps, 300.0) == pytest.approx(2.0 * 300.0)
        assert paid_not_ready_cost_rub([], 300.0) == 0.0
        with pytest.raises(ValueError):
            paid_not_ready_cost_rub(snaps, -1.0)
        with pytest.raises(ValueError):
            paid_not_ready_cost_rub([Snap(-1.0)], 300.0)

    def test_price_book_validation(self):
        with pytest.raises(ValueError):
            PriceBook(reserved_rub_h=400.0)
        with pytest.raises(ValueError):
            PriceBook(spot_rub_h=0.0)
        with pytest.raises(ValueError):
            MixPolicy(reserved=-1)
        with pytest.raises(ValueError):
            MixPolicy(interactive_spot_share=1.5)
        with pytest.raises(ValueError):
            AvailabilityLimits(spot_max=-1)


# ---------------------------------------------------------------- часть 2: симуляция отзывов


def _cfg(**kw):
    base = dict(instances=1, notice_s=10.0, drain_deadline_s=120.0, startup_s=30.0, horizon_s=3600.0)
    base.update(kw)
    return SpotConfig(**base)


@pytest.mark.unit
class TestSimulateSpot:
    def test_no_revocations(self):
        rep = simulate_spot([100.0, 100.0, 100.0], _cfg(instances=2), PRICES, notice_in_s=sampler())
        assert rep.completed == 3 and rep.unfinished == 0 and rep.in_slo_share == 1.0
        assert rep.revocations == 0 and rep.lost_attempts == 0 and rep.wasted_s == 0
        assert rep.makespan_s == pytest.approx(200.0)
        # обе реплики оплачены до последнего завершения, вторая 100 с простояла
        assert rep.spot_hours == pytest.approx(2 * 200 / 3600)
        assert rep.on_demand_hours == 0
        assert rep.cost_rub == pytest.approx(2 * 200 / 3600 * 105)
        assert rep.cost_per_1000_jobs_rub == pytest.approx(rep.cost_rub / 3 * 1000)

    def test_revocation_kills_job_without_enough_notice(self):
        rep = simulate_spot([100.0], _cfg(), PRICES, notice_in_s=sampler(40.0))
        # уведомление в 40, остановка в 50: задача (0..100) оборвана, потеряно 50 с
        assert rep.revocations == 1 and rep.lost_attempts == 1
        assert rep.wasted_s == pytest.approx(50.0)
        # замена заказана в 40 и платная с 40, готова в 70, задача идёт заново 70..170
        assert rep.completed == 1 and rep.makespan_s == pytest.approx(170.0)
        assert rep.spot_hours == pytest.approx((50 + 130) / 3600)
        assert rep.cost_rub == pytest.approx((50 + 130) / 3600 * 105)

    def test_graceful_drain_saves_the_job(self):
        rep = simulate_spot([100.0], _cfg(notice_s=120.0), PRICES, notice_in_s=sampler(40.0))
        assert rep.completed == 1 and rep.lost_attempts == 0 and rep.wasted_s == 0
        assert rep.revocations == 1
        assert rep.makespan_s == pytest.approx(100.0)
        # замена заказана в 40, до конца работы платная: 40..100
        assert rep.spot_hours == pytest.approx((100 + 60) / 3600)

    def test_job_finishing_exactly_at_stop_survives(self):
        rep = simulate_spot([50.0], _cfg(), PRICES, notice_in_s=sampler(40.0))
        assert rep.lost_attempts == 0 and rep.completed == 1
        assert rep.makespan_s == pytest.approx(50.0)

    def test_drain_budget_is_capped_by_drain_deadline(self):
        cfg = _cfg(notice_s=120.0, drain_deadline_s=30.0)
        assert cfg.drain_budget_s == 30.0
        rep = simulate_spot([100.0], cfg, PRICES, notice_in_s=sampler(40.0))
        assert rep.lost_attempts == 1 and rep.wasted_s == pytest.approx(70.0)  # остановка на 40 + 30

    def test_no_replacement_loses_capacity(self):
        cfg = _cfg(replacement=REPLACE_NONE)
        rep = simulate_spot([100.0, 100.0], cfg, PRICES, notice_in_s=sampler(40.0))
        assert rep.completed == 0 and rep.unfinished == 2
        assert rep.in_slo_share == 0.0 and rep.cost_per_1000_jobs_rub == math.inf
        assert rep.makespan_s == pytest.approx(3600.0)  # горизонт
        assert rep.spot_hours == pytest.approx(50 / 3600)  # реплику остановили на 50-й секунде

    def test_on_demand_replacement_is_billed_at_on_demand_price(self):
        draw = sampler(40.0)
        rep = simulate_spot([100.0], _cfg(replacement=REPLACE_ON_DEMAND), PRICES, notice_in_s=draw)
        assert len(draw.calls) == 1  # у on-demand отзыва нет, источник уведомлений не опрашивается
        assert rep.completed == 1 and rep.makespan_s == pytest.approx(170.0)
        assert rep.spot_hours == pytest.approx(50 / 3600)
        assert rep.on_demand_hours == pytest.approx(130 / 3600)
        assert rep.cost_rub == pytest.approx(50 / 3600 * 105 + 130 / 3600 * 300)

    def test_replacement_spot_can_be_revoked_again(self):
        draw = sampler(40.0, 20.0)  # замена получает уведомление через 20 с после своего заказа (в 60)
        rep = simulate_spot([100.0], _cfg(), PRICES, notice_in_s=draw)
        # замена: заказ 40, готова 70, уведомление 60 -> пока грузилась, её отозвали; третья заказана в 60
        assert rep.revocations == 2
        assert rep.completed == 1
        assert len(draw.calls) == 3

    def test_requeued_job_goes_to_the_front(self):
        rep = simulate_spot([100.0, 10.0], _cfg(), PRICES, notice_in_s=sampler(40.0))
        # после обрыва первой задачи замена (готова в 70) берёт её первой: 70..170, затем вторую 170..180
        assert rep.completed == 2 and rep.makespan_s == pytest.approx(180.0)
        assert rep.wasted_s == pytest.approx(50.0)
        # к моменту 120 готова была бы только короткая задача, если бы потерянная встала в хвост очереди
        early = simulate_spot([100.0, 10.0], _cfg(horizon_s=120.0), PRICES, notice_in_s=sampler(40.0))
        assert early.completed == 0

    def test_idle_replica_is_woken_by_requeued_job(self):
        # две реплики: первая дорабатывает короткую, вторая теряет длинную; потерянная уходит свободной
        rep = simulate_spot([100.0, 10.0], _cfg(instances=2, replacement=REPLACE_NONE), PRICES, notice_in_s=sampler(40.0, NEVER))
        # реплика 0: задача 0 (0..100) оборвана на 50; реплика 1: задача 1 (0..10), потом простаивает
        assert rep.lost_attempts == 1
        assert rep.completed == 2
        assert rep.makespan_s == pytest.approx(150.0)  # реплика 1 берёт потерянную задачу в 50: 50..150

    def test_avoid_doomed_skips_jobs_that_cannot_finish(self):
        kw = dict(notice_in_s=sampler(40.0))
        plain = simulate_spot([100.0, 20.0], _cfg(), PRICES, **kw)
        smart = simulate_spot([100.0, 20.0], _cfg(avoid_doomed=True), PRICES, notice_in_s=sampler(40.0))
        assert plain.wasted_s == pytest.approx(50.0) and plain.lost_attempts == 1
        assert smart.wasted_s == 0 and smart.lost_attempts == 0
        assert smart.completed == 2 and plain.completed == 2
        assert smart.makespan_s == pytest.approx(170.0)  # длинная задача ждёт замену: 70..170

    def test_horizon_cuts_the_batch(self):
        rep = simulate_spot([100.0] * 3, _cfg(horizon_s=250.0), PRICES, notice_in_s=sampler())
        assert rep.completed == 2 and rep.unfinished == 1
        assert rep.in_slo_share == pytest.approx(2 / 3)
        assert rep.makespan_s == pytest.approx(250.0)
        assert rep.spot_hours == pytest.approx(250 / 3600)

    def test_job_finishing_exactly_at_horizon_counts(self):
        rep = simulate_spot([100.0, 100.0], _cfg(horizon_s=100.0, instances=2), PRICES, notice_in_s=sampler())
        assert rep.completed == 2 and rep.makespan_s == pytest.approx(100.0)

    def test_validation(self):
        with pytest.raises(ValueError):
            simulate_spot([], _cfg(), PRICES, notice_in_s=sampler())
        with pytest.raises(ValueError):
            simulate_spot([10.0, 0.0], _cfg(), PRICES, notice_in_s=sampler())
        with pytest.raises(ValueError):
            simulate_spot([float("inf")], _cfg(), PRICES, notice_in_s=sampler())
        with pytest.raises(ValueError):
            SpotConfig(instances=0)
        with pytest.raises(ValueError):
            SpotConfig(instances=1, replacement="reserved")

    def test_does_not_mutate_jobs(self):
        jobs = [100.0, 20.0]
        simulate_spot(jobs, _cfg(), PRICES, notice_in_s=sampler(40.0))
        assert jobs == [100.0, 20.0]


@pytest.mark.unit
class TestSimulateSpotRandom:
    @staticmethod
    def _jobs(n=60, lo=200.0, hi=600.0, seed=11):
        rng = random.Random(seed)
        return [rng.uniform(lo, hi) for _ in range(n)]

    def test_is_deterministic_for_a_seed(self):
        def run():
            return simulate_spot(
                self._jobs(), _cfg(instances=4, notice_s=20.0, horizon_s=20000.0), PRICES,
                notice_in_s=exponential_notice(0.9, random.Random(3)),
            )

        assert run() == run()

    def test_long_notice_means_no_lost_jobs(self):
        rep = simulate_spot(
            self._jobs(hi=300.0), _cfg(instances=4, notice_s=300.0, drain_deadline_s=300.0, horizon_s=50000.0), PRICES,
            notice_in_s=exponential_notice(0.95, random.Random(1)),
        )
        assert rep.revocations > 0  # отзывы были
        assert rep.lost_attempts == 0 and rep.wasted_s == 0 and rep.completed == 60

    def test_short_notice_loses_work_and_avoid_doomed_removes_it(self):
        cfg = dict(instances=4, notice_s=20.0, startup_s=60.0, horizon_s=100000.0)
        plain = simulate_spot(
            self._jobs(), _cfg(**cfg), PRICES, notice_in_s=exponential_notice(0.95, random.Random(2))
        )
        smart = simulate_spot(
            self._jobs(), _cfg(avoid_doomed=True, **cfg), PRICES, notice_in_s=exponential_notice(0.95, random.Random(2))
        )
        assert plain.lost_attempts > 0 and plain.wasted_s > 0
        assert smart.lost_attempts == 0 and smart.wasted_s == 0
        assert plain.completed == smart.completed == 60

    def test_cost_accounts_for_all_paid_time(self):
        rep = simulate_spot(
            self._jobs(), _cfg(instances=4, notice_s=20.0, horizon_s=100000.0, replacement=REPLACE_ON_DEMAND), PRICES,
            notice_in_s=exponential_notice(0.95, random.Random(2)),
        )
        assert rep.cost_rub == pytest.approx(rep.spot_hours * 105 + rep.on_demand_hours * 300)
        assert rep.completed + rep.unfinished == rep.total_jobs
        assert rep.on_demand_hours > 0


@pytest.mark.unit
class TestExponentialNotice:
    def test_zero_probability_never_notifies(self):
        assert exponential_notice(0.0, random.Random(0))() == math.inf

    def test_mean_matches_probability(self):
        draw = exponential_notice(0.5, random.Random(7))
        samples = [draw() for _ in range(4000)]
        within_hour = sum(1 for s in samples if s <= 3600) / len(samples)
        assert within_hour == pytest.approx(0.5, abs=0.03)
