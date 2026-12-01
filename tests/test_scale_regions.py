import math

import pytest

from app.scaling.regions import (
    DEFAULT_DEGRADED_COST,
    PlacementError,
    PlacementPlan,
    Pool,
    PoolPlacement,
    TenantTraffic,
    Zone,
    base_replicas,
    degrade_split,
    eligible_zones,
    loss_margins,
    plan_placement,
    simulate_zone_failure,
    survival_matrix,
    survives_any_zone_loss,
    tenant_zones,
    worst_failure,
    zone_capacity_rps,
)

ASSETS = frozenset({"weights:chat", "vector_index"})


def zone(name, region, quota=20, assets=ASSETS, gpu="a100"):
    return Zone(name, region, {gpu: quota}, assets)


def chat_pool(**kw):
    params = dict(name="chat", gpu_type="a100", peak_rps=14.0, replica_goodput_rps=2.0,
                  requires=ASSETS)
    params.update(kw)
    return Pool(**params)


def three_zones(**kw):
    return [zone("ru-1a", "ru", **kw), zone("ru-1b", "ru", **kw), zone("kz-1a", "kz", **kw)]


TENANTS = [
    TenantTraffic("retail", 0.5),
    TenantTraffic("bank_ru", 0.3, frozenset({"ru"})),
    TenantTraffic("kz_telco", 0.2, frozenset({"kz"})),
]


def manual_plan(pool, replicas):
    return PlacementPlan({pool.name: PoolPlacement(pool.name, 0, sum(replicas.values()), replicas)}, {})


# ---------------------------------------------------------------- задание 1


@pytest.mark.unit
class TestBaseAndEligible:
    def test_base_replicas_exact_division(self):
        # 14 / (2.0 * 0.7) = 10 ровно; шум float не должен давать 11
        assert base_replicas(chat_pool()) == 10

    def test_base_replicas_ignores_float_noise(self):
        # 2.1 / 0.7 в float даёт 3.0000000000000004, но нужно ровно 3 реплики
        assert base_replicas(chat_pool(peak_rps=2.1, replica_goodput_rps=1.0)) == 3

    def test_base_replicas_rounds_up(self):
        assert base_replicas(chat_pool(peak_rps=15.0)) == 11

    def test_base_replicas_zero_peak(self):
        assert base_replicas(chat_pool(peak_rps=0.0)) == 0

    def test_eligible_filters_by_gpu_type(self):
        zones = [zone("a", "ru"), zone("b", "ru", gpu="l4")]
        assert [z.name for z in eligible_zones(chat_pool(), zones)] == ["a"]

    def test_eligible_filters_by_quota_for_whole_replica(self):
        zones = [zone("a", "ru", quota=1), zone("b", "ru", quota=2)]
        pool = chat_pool(gpus_per_replica=2)
        assert [z.name for z in eligible_zones(pool, zones)] == ["b"]

    def test_eligible_requires_assets(self):
        zones = [zone("a", "ru"), zone("b", "ru", assets=frozenset({"weights:chat"}))]
        assert [z.name for z in eligible_zones(chat_pool(), zones)] == ["a"]

    def test_eligible_keeps_input_order(self):
        zones = [zone("z", "ru"), zone("a", "ru")]
        assert [z.name for z in eligible_zones(chat_pool(), zones)] == ["z", "a"]


@pytest.mark.unit
class TestPlanPlacement:
    def test_three_zones_survive_loss_of_any(self):
        pool = chat_pool()
        plan = plan_placement([pool], three_zones())
        p = plan.placements["chat"]
        assert (p.base, p.wanted, p.total) == (10, 15, 15)
        assert dict(p.replicas) == {"ru-1a": 5, "ru-1b": 5, "kz-1a": 5}
        assert plan.complete and plan.shortfalls() == {}
        assert plan.free_gpus[("ru-1a", "a100")] == 15

    def test_two_zones_need_double(self):
        plan = plan_placement([chat_pool()], three_zones()[:2])
        p = plan.placements["chat"]
        assert p.wanted == 20
        assert dict(p.replicas) == {"ru-1a": 10, "ru-1b": 10}

    def test_uneven_quota_fills_what_fits_and_balances_rest(self):
        zones = [zone("ru-1a", "ru", quota=3), zone("ru-1b", "ru"), zone("kz-1a", "kz")]
        p = plan_placement([chat_pool()], zones).placements["chat"]
        assert dict(p.replicas) == {"ru-1a": 3, "ru-1b": 6, "kz-1a": 6}
        assert p.shortfall == 0

    def test_not_enough_quota_reports_shortfall(self):
        zones = three_zones(quota=4)
        plan = plan_placement([chat_pool()], zones)
        assert plan.placements["chat"].total == 12
        assert plan.shortfalls() == {"chat": 3}
        assert not plan.complete
        assert all(v == 0 for v in plan.free_gpus.values())

    def test_assets_only_in_one_zone_cannot_survive(self):
        # история из урока: индекс и кэш весов лежат только в первой зоне
        zones = [zone("ru-1a", "ru"),
                 zone("ru-1b", "ru", assets=frozenset()),
                 zone("kz-1a", "kz", assets=frozenset())]
        pool = chat_pool()
        plan = plan_placement([pool], zones)
        p = plan.placements["chat"]
        assert dict(p.replicas) == {"ru-1a": 11}      # base + N+1 при одной зоне
        assert not survives_any_zone_loss(pool, p)

    def test_no_eligible_zone_all_shortfall(self):
        zones = [zone("a", "ru", gpu="l4")]
        p = plan_placement([chat_pool()], zones).placements["chat"]
        assert p.total == 0 and p.wanted == 11 and p.shortfall == 11

    def test_pools_compete_for_quota_in_input_order(self):
        zones = three_zones(quota=6)
        first = chat_pool(name="chat")
        second = chat_pool(name="rag", peak_rps=7.0, requires=frozenset())
        plan = plan_placement([first, second], zones)
        assert plan.placements["chat"].total == 15
        # 18 GPU - 15 = 3 осталось, пулу rag нужно 5 + 1 по 3 зонам: base 5, wanted 8
        assert plan.placements["rag"].wanted == 8
        assert plan.placements["rag"].total == 3
        assert plan.shortfalls() == {"rag": 5}

    def test_gpus_per_replica_consumes_quota(self):
        pool = chat_pool(gpus_per_replica=2, peak_rps=2.8)   # base 2, wanted 3 (3 зоны)
        plan = plan_placement([pool], three_zones(quota=4))
        assert plan.placements["chat"].total == 3
        assert plan.free_gpus[("ru-1a", "a100")] == 2

    def test_other_gpu_types_untouched(self):
        zones = [Zone("a", "ru", {"a100": 20, "l4": 8}, ASSETS)]
        plan = plan_placement([chat_pool()], zones)
        assert plan.free_gpus[("a", "l4")] == 8

    def test_duplicate_names_rejected(self):
        with pytest.raises(PlacementError):
            plan_placement([chat_pool()], [zone("a", "ru"), zone("a", "kz")])
        with pytest.raises(PlacementError):
            plan_placement([chat_pool(), chat_pool()], three_zones())

    def test_zero_peak_places_nothing(self):
        p = plan_placement([chat_pool(peak_rps=0.0)], three_zones()).placements["chat"]
        assert p.total == 0 and p.wanted == 0 and p.shortfall == 0


@pytest.mark.unit
class TestSurvival:
    def test_zone_capacity(self):
        pool = chat_pool()
        placement = PoolPlacement("chat", 10, 15, {"a": 5})
        assert zone_capacity_rps(pool, placement, "a") == pytest.approx(7.0)
        assert zone_capacity_rps(pool, placement, "missing") == 0.0

    def test_margins_of_planned_placement_are_zero_or_more(self):
        pool = chat_pool()
        p = plan_placement([pool], three_zones()).placements["chat"]
        margins = loss_margins(pool, p)
        assert set(margins) == {"ru-1a", "ru-1b", "kz-1a"}
        assert all(m == pytest.approx(0.0, abs=1e-9) for m in margins.values())
        assert survives_any_zone_loss(pool, p)

    def test_naive_n_plus_one_across_zones_does_not_survive(self):
        pool = chat_pool()
        naive = PoolPlacement("chat", 10, 11, {"ru-1a": 4, "ru-1b": 4, "kz-1a": 3})
        margins = loss_margins(pool, naive)
        assert margins["ru-1a"] == pytest.approx(7 * 1.4 / 14 - 1)     # -0.3
        assert margins["kz-1a"] == pytest.approx(8 * 1.4 / 14 - 1)     # -0.2
        assert not survives_any_zone_loss(pool, naive)

    def test_single_zone_never_survives(self):
        pool = chat_pool()
        assert not survives_any_zone_loss(pool, PoolPlacement("chat", 10, 11, {"a": 11}))

    def test_empty_placement_with_load_does_not_survive(self):
        assert not survives_any_zone_loss(chat_pool(), PoolPlacement("chat", 10, 11, {}))

    def test_zero_peak_always_survives(self):
        pool = chat_pool(peak_rps=0.0)
        assert survives_any_zone_loss(pool, PoolPlacement("chat", 0, 0, {}))
        assert loss_margins(pool, PoolPlacement("chat", 0, 0, {"a": 1}))["a"] == math.inf


# ---------------------------------------------------------------- задание 2


@pytest.mark.unit
class TestDegradeSplit:
    def test_enough_capacity(self):
        assert degrade_split(10, 20) == (10, 0.0, 0.0)
        assert degrade_split(10, 10) == (10, 0.0, 0.0)

    def test_partial_degradation_uses_all_capacity(self):
        full, deg, drop = degrade_split(10, 5, 0.25)
        assert drop == 0.0
        assert deg == pytest.approx(5 / 0.75)
        assert full == pytest.approx(10 - 5 / 0.75)
        assert full + 0.25 * deg == pytest.approx(5.0)

    def test_everything_degraded_then_drop(self):
        full, deg, drop = degrade_split(10, 1.0, 0.25)
        assert full == 0.0 and deg == pytest.approx(4.0) and drop == pytest.approx(6.0)

    def test_boundary_all_degraded_no_drop(self):
        full, deg, drop = degrade_split(10, 2.5, 0.25)
        assert (full, drop) == (pytest.approx(0.0), pytest.approx(0.0))
        assert deg == pytest.approx(10.0)

    def test_no_capacity(self):
        assert degrade_split(10, 0.0) == (0.0, 0.0, 10)

    def test_zero_demand(self):
        assert degrade_split(0, 0) == (0, 0.0, 0.0)

    def test_invalid_arguments(self):
        with pytest.raises(ValueError):
            degrade_split(-1, 1)
        with pytest.raises(ValueError):
            degrade_split(1, -1)
        for bad in (0.0, 1.0, 1.5, -0.1):
            with pytest.raises(ValueError):
                degrade_split(1, 1, bad)

    def test_default_cost_constant(self):
        assert DEFAULT_DEGRADED_COST == 0.25


@pytest.mark.unit
class TestTenantZones:
    def test_unrestricted_tenant_gets_all(self):
        allowed, others = tenant_zones(TENANTS[0], three_zones())
        assert [z.name for z in allowed] == ["ru-1a", "ru-1b", "kz-1a"] and others == []

    def test_restricted_enforced(self):
        allowed, others = tenant_zones(TENANTS[1], three_zones())
        assert [z.name for z in allowed] == ["ru-1a", "ru-1b"] and others == []

    def test_restricted_not_enforced_lists_others_separately(self):
        allowed, others = tenant_zones(TENANTS[2], three_zones(), enforce_residency=False)
        assert [z.name for z in allowed] == ["kz-1a"]
        assert [z.name for z in others] == ["ru-1a", "ru-1b"]


@pytest.mark.unit
class TestSimulation:
    def setup_method(self):
        self.pool = chat_pool()
        self.zones = three_zones()
        self.plan = plan_placement([self.pool], self.zones)

    def sim(self, failed=None, **kw):
        return simulate_zone_failure(self.plan, [self.pool], self.zones, TENANTS, failed, **kw)

    def test_no_failure_serves_everything_fully(self):
        r = self.sim()
        assert r.failed_zone is None
        assert r.demand_rps == pytest.approx(14.0)
        assert r.full_rps == pytest.approx(14.0)
        assert r.served_share == pytest.approx(1.0)
        assert r.dropped_rps == 0 and r.violation_rps == 0

    def test_loss_of_ru_zone_is_absorbed(self):
        r = self.sim("ru-1a")
        assert r.served_share == pytest.approx(1.0)
        assert r.degraded_share == pytest.approx(0.0, abs=1e-9)
        assert r.dropped_rps == pytest.approx(0.0, abs=1e-9)
        assert r.violation_rps == 0

    def test_loss_of_only_kz_zone_drops_kz_tenant_when_residency_enforced(self):
        r = self.sim("kz-1a")
        by = {t.tenant: t for t in r.pools[0].tenants}
        assert by["kz_telco"].dropped_rps == pytest.approx(2.8)
        assert by["bank_ru"].full_rps == pytest.approx(4.2)
        assert by["retail"].full_rps == pytest.approx(7.0)
        assert r.served_share == pytest.approx(0.8)
        assert r.violation_rps == 0

    def test_naive_routing_trades_violation_for_availability(self):
        r = self.sim("kz-1a", enforce_residency=False)
        by = {t.tenant: t for t in r.pools[0].tenants}
        assert by["kz_telco"].violation_rps == pytest.approx(2.8)
        assert by["kz_telco"].dropped_rps == pytest.approx(0.0, abs=1e-9)
        assert r.violation_rps == pytest.approx(2.8)
        assert r.served_share == pytest.approx(1.0)

    def test_no_violation_while_allowed_zones_have_room(self):
        r = self.sim("ru-1a", enforce_residency=False)
        assert r.violation_rps == pytest.approx(0.0, abs=1e-9)

    def test_constrained_tenants_are_served_first(self):
        pool = chat_pool()
        zones = [zone("z1", "ru"), zone("z2", "kz")]
        plan = manual_plan(pool, {"z1": 5, "z2": 5})           # по 7 rps в каждой зоне
        tenants = [TenantTraffic("retail", 0.5), TenantTraffic("ru_only", 0.5, frozenset({"ru"}))]
        r = simulate_zone_failure(plan, [pool], zones, tenants)
        assert r.dropped_rps == pytest.approx(0.0, abs=1e-9)
        assert r.full_rps == pytest.approx(14.0)

    def test_overload_degrades_before_dropping(self):
        pool = chat_pool()
        zones = three_zones()
        plan = manual_plan(pool, {"ru-1a": 4, "ru-1b": 3, "kz-1a": 3})     # всего 10 реплик = 14 rps
        tenants = [TenantTraffic("all", 1.0)]
        r = simulate_zone_failure(plan, [pool], zones, tenants, "ru-1a")  # осталось 6 реплик = 8.4 rps
        assert r.served_share == pytest.approx(1.0)
        assert r.degraded_rps == pytest.approx((14 - 8.4) / 0.75)
        assert r.full_rps == pytest.approx(14 - (14 - 8.4) / 0.75)
        assert r.dropped_rps == 0

    def test_custom_degraded_cost(self):
        pool = chat_pool()
        plan = manual_plan(pool, {"ru-1a": 3, "ru-1b": 3})
        r = simulate_zone_failure(plan, [pool], three_zones(), [TenantTraffic("all", 1.0)],
                                  "ru-1a", degraded_cost=0.5)
        # осталось 3 реплики = 4.2 rps < 0.5 * 14: всё деградировано, остальное отброшено
        assert r.full_rps == pytest.approx(0.0)
        assert r.degraded_rps == pytest.approx(4.2 / 0.5)
        assert r.dropped_rps == pytest.approx(14 - 4.2 / 0.5)

    def test_violation_counts_degraded_answers_served_outside_region(self):
        pool = chat_pool()
        zones = three_zones()
        plan = manual_plan(pool, {"ru-1a": 2})                      # 2.8 rps ёмкости
        tenants = [TenantTraffic("kz_only", 1.0, frozenset({"kz"}))]
        r = simulate_zone_failure(plan, [pool], zones, tenants, None, enforce_residency=False)
        assert r.degraded_rps == pytest.approx(2.8 / 0.25)
        assert r.dropped_rps == pytest.approx(14 - 2.8 / 0.25)
        assert r.violation_rps == pytest.approx(2.8 / 0.25)        # весь обслуженный объём вне региона

    def test_unfulfilled_plan_drops_when_capacity_is_tiny(self):
        pool = chat_pool()
        plan = manual_plan(pool, {"ru-1a": 1})
        r = simulate_zone_failure(plan, [pool], three_zones(), [TenantTraffic("all", 1.0)], "ru-1a")
        assert r.served_share == 0.0 and r.dropped_rps == pytest.approx(14.0)

    def test_pools_are_independent(self):
        chat = chat_pool()
        rag = chat_pool(name="rag", peak_rps=7.0, requires=frozenset())
        zones = three_zones()
        plan = plan_placement([chat, rag], zones)
        r = simulate_zone_failure(plan, [chat, rag], zones, TENANTS, "ru-1b")
        assert [p.pool for p in r.pools] == ["chat", "rag"]
        assert r.demand_rps == pytest.approx(21.0)
        assert r.pools[1].demand_rps == pytest.approx(7.0)

    def test_tenant_rows_sorted_by_name(self):
        r = self.sim()
        assert [t.tenant for t in r.pools[0].tenants] == ["bank_ru", "kz_telco", "retail"]

    def test_empty_demand_report(self):
        pool = chat_pool(peak_rps=0.0)
        plan = plan_placement([pool], self.zones)
        r = simulate_zone_failure(plan, [pool], self.zones, TENANTS, "ru-1a")
        assert r.served_share == 1.0 and r.degraded_share == 0.0 and r.dropped_share == 0.0

    def test_validation(self):
        with pytest.raises(ValueError):
            self.sim("nowhere")
        with pytest.raises(PlacementError):
            simulate_zone_failure(self.plan, [self.pool], self.zones, [TenantTraffic("a", 0.5)])
        with pytest.raises(ValueError):
            simulate_zone_failure(self.plan, [chat_pool(name="other")], self.zones, TENANTS)


@pytest.mark.unit
class TestSurvivalMatrix:
    def test_matrix_has_report_per_zone(self):
        pool = chat_pool()
        zones = three_zones()
        plan = plan_placement([pool], zones)
        matrix = survival_matrix(plan, [pool], zones, TENANTS)
        assert list(matrix) == ["ru-1a", "ru-1b", "kz-1a"]
        assert all(r.failed_zone == name for name, r in matrix.items())

    def test_kwargs_are_passed_through(self):
        pool = chat_pool()
        zones = three_zones()
        plan = plan_placement([pool], zones)
        matrix = survival_matrix(plan, [pool], zones, TENANTS, enforce_residency=False)
        assert matrix["kz-1a"].violation_rps == pytest.approx(2.8)

    def test_worst_failure_is_the_zone_that_hurts_most(self):
        pool = chat_pool()
        zones = three_zones()
        plan = plan_placement([pool], zones)
        matrix = survival_matrix(plan, [pool], zones, TENANTS)
        worst = worst_failure(matrix)
        assert worst.failed_zone == "kz-1a"
        assert worst.dropped_share == pytest.approx(0.2)

    def test_worst_failure_ties_by_zone_name(self):
        pool = chat_pool()
        zones = three_zones()
        plan = plan_placement([pool], zones)
        matrix = survival_matrix(plan, [pool], zones, [TenantTraffic("all", 1.0)])
        # все отказы равнозначны: побеждает меньшее имя зоны
        assert worst_failure(matrix).failed_zone == "kz-1a"

    def test_worst_failure_empty(self):
        with pytest.raises(ValueError):
            worst_failure({})
