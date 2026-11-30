import math

import pytest

from app.llm.tco import (
    HOURS_PER_MONTH,
    SECONDS_PER_MONTH,
    BreakEven,
    CloudPrice,
    CostBreakdown,
    Hardware,
    Workload,
    average_utilization,
    break_even,
    cloud_cost_rub,
    compare,
    cost_per_million_tokens,
    energy_cost_rub,
    hybrid_monthly_cost_rub,
    load_profile_cost_rub,
    local_cost_per_million,
    local_monthly_cost_rub,
    monthly_capacity_tokens,
    monthly_capex_rub,
    payback_months,
    profile_gap,
    request_cost_rub,
    servers_needed,
    utilization,
)

# Допущения story урока 6.1 (числа story: 2,3 млн запросов, 1,1 млн руб/мес, сервер 4 млн руб;
# остальное — явные допущения, они же в тексте урока).
SERVER = Hardware(
    capex_rub=4_000_000,
    throughput_tok_s=1400,
    amortization_months=36,
    power_idle_kw=0.35,
    power_load_kw=1.4,
    tariff_rub_kwh=8.0,
    ops_rub_month=100_000,
)
CLOUD = CloudPrice(input_rub_per_m=450, output_rub_per_m=2100)
STORY = Workload(requests_per_month=2_300_000, input_tokens=600, output_tokens=100)

# Простой сервер для расчётов «в уме»: 1 токен/с, 1 000 000 руб, 10 месяцев, без электричества и эксплуатации.
SIMPLE = Hardware(capex_rub=1_000_000, throughput_tok_s=1.0, amortization_months=10)


@pytest.mark.unit
class TestValidation:
    def test_hardware_rejects_bad_values(self):
        bad = [
            {"capex_rub": -1},
            {"throughput_tok_s": 0},
            {"amortization_months": 0},
            {"amortization_months": 1.5},
            {"residual_share": 1.0},
            {"residual_share": -0.1},
            {"power_idle_kw": 2.0, "power_load_kw": 1.0},
            {"tariff_rub_kwh": math.nan},
            {"ops_rub_month": math.inf},
            {"capex_rub": True},
        ]
        for override in bad:
            kwargs = {"capex_rub": 1.0, "throughput_tok_s": 1.0, **override}
            with pytest.raises(ValueError):
                Hardware(**kwargs)

    def test_cloud_and_workload_reject_negatives(self):
        with pytest.raises(ValueError):
            CloudPrice(-1, 1)
        with pytest.raises(ValueError):
            Workload(-1, 1, 1)
        with pytest.raises(ValueError):
            Workload(1, math.nan, 1)

    def test_constants(self):
        assert HOURS_PER_MONTH == 730.0
        assert SECONDS_PER_MONTH == 2_628_000.0


@pytest.mark.unit
class TestHardwareCost:
    def test_monthly_capex(self):
        assert monthly_capex_rub(SIMPLE) == pytest.approx(100_000)
        assert monthly_capex_rub(SIMPLE, servers=3) == pytest.approx(300_000)
        assert monthly_capex_rub(SIMPLE, servers=0) == 0.0

    def test_residual_value_reduces_amortization(self):
        hw = Hardware(capex_rub=1_000_000, throughput_tok_s=1.0, amortization_months=10, residual_share=0.2)
        assert monthly_capex_rub(hw) == pytest.approx(80_000)

    def test_capacity_and_utilization(self):
        assert monthly_capacity_tokens(SIMPLE) == pytest.approx(2_628_000)
        assert monthly_capacity_tokens(SIMPLE, servers=2) == pytest.approx(5_256_000)
        assert utilization(1_314_000, SIMPLE) == pytest.approx(0.5)
        assert utilization(1_314_000, SIMPLE, servers=2) == pytest.approx(0.25)
        assert utilization(5_256_000, SIMPLE) == pytest.approx(2.0)  # больше 1 — признак «не помещается»

    def test_story_utilization(self):
        assert utilization(STORY.tokens_per_month, SERVER) == pytest.approx(0.43760, abs=1e-4)

    def test_average_utilization_of_day_profile(self):
        assert average_utilization([0.85] * 12 + [0.026] * 12) == pytest.approx(0.438)
        assert average_utilization([1.0]) == 1.0
        for bad in ([], [1.2], [-0.1], [0.5, math.nan]):
            with pytest.raises(ValueError):
                average_utilization(bad)

    def test_energy_depends_on_utilization(self):
        assert energy_cost_rub(SERVER, 0.0) == pytest.approx(0.35 * 730 * 8)
        assert energy_cost_rub(SERVER, 1.0) == pytest.approx(1.4 * 730 * 8)
        assert energy_cost_rub(SERVER, 0.5) == pytest.approx((0.35 + 0.525) * 730 * 8)
        assert energy_cost_rub(SERVER, 3.0) == energy_cost_rub(SERVER, 1.0)  # выше 100% не растёт
        assert energy_cost_rub(SERVER, 0.5, servers=2) == pytest.approx(2 * energy_cost_rub(SERVER, 0.5))

    def test_local_monthly_cost_breakdown(self):
        cost = local_monthly_cost_rub(SERVER, STORY.tokens_per_month)
        assert isinstance(cost, CostBreakdown)
        assert cost.capex_rub == pytest.approx(111_111.11, abs=0.01)
        assert cost.energy_rub == pytest.approx(4_727.33, abs=0.01)
        assert cost.ops_rub == 100_000 and cost.other_rub == 0 and cost.servers == 1
        assert cost.total_rub == pytest.approx(215_838.44, abs=0.01)

    def test_ops_is_per_cluster_but_other_is_per_server(self):
        hw = Hardware(capex_rub=0, throughput_tok_s=1.0, ops_rub_month=1000, other_rub_month=50)
        cost = local_monthly_cost_rub(hw, 0.0, servers=3)
        assert cost.ops_rub == 1000 and cost.other_rub == 150

    def test_needs_at_least_one_server(self):
        with pytest.raises(ValueError):
            local_monthly_cost_rub(SERVER, 1.0, servers=0)

    def test_overload_does_not_make_energy_cheaper_or_dearer(self):
        full = local_monthly_cost_rub(SERVER, monthly_capacity_tokens(SERVER))
        over = local_monthly_cost_rub(SERVER, monthly_capacity_tokens(SERVER) * 3)
        assert over.energy_rub == pytest.approx(full.energy_rub)


@pytest.mark.unit
class TestPerMillion:
    def test_cost_per_million(self):
        assert cost_per_million_tokens(200_000, 1_000_000_000) == pytest.approx(200.0)
        assert cost_per_million_tokens(100.0, 0) == math.inf
        with pytest.raises(ValueError):
            cost_per_million_tokens(-1, 10)

    def test_idle_server_cost_per_million_falls_with_utilization(self):
        costs = [local_cost_per_million(SERVER, u) for u in (0.05, 0.1, 0.25, 0.44, 0.7, 1.0)]
        assert costs == sorted(costs, reverse=True)
        assert costs[0] == pytest.approx(1160.4, abs=0.5)
        assert costs[2] == pytest.approx(233.4, abs=0.5)
        assert costs[-1] == pytest.approx(59.6, abs=0.1)

    def test_local_cost_per_million_zero_and_over_one(self):
        assert local_cost_per_million(SERVER, 0.0) == math.inf
        with pytest.raises(ValueError):
            local_cost_per_million(SERVER, 1.2)

    def test_cloud_price(self):
        assert CLOUD.request_cost_rub(600, 100) == pytest.approx(0.48)
        assert CLOUD.blended_per_million(600, 100) == pytest.approx(685.714, abs=1e-3)
        assert cloud_cost_rub(STORY, CLOUD) == pytest.approx(1_104_000)
        with pytest.raises(ValueError):
            CLOUD.blended_per_million(0, 0)

    def test_workload_tokens(self):
        assert STORY.tokens_per_request == 700
        assert STORY.tokens_per_month == 1_610_000_000


@pytest.mark.unit
class TestSizing:
    def test_servers_needed(self):
        assert servers_needed(0, SERVER) == 1
        assert servers_needed(975, SERVER) == 1  # меньше 70% от 1400
        assert servers_needed(981, SERVER) == 2
        assert servers_needed(1190, SERVER) == 2  # дневной пик story: 85% одного сервера
        assert servers_needed(1190, SERVER, max_utilization=1.0) == 1
        assert servers_needed(1190, SERVER, redundancy=1) == 3

    def test_servers_needed_validation(self):
        for bad in (0, -0.1, 1.5):
            with pytest.raises(ValueError):
                servers_needed(100, SERVER, max_utilization=bad)
        with pytest.raises(ValueError):
            servers_needed(-1, SERVER)


@pytest.mark.unit
class TestBreakEven:
    def test_simple_case_by_hand(self):
        # затраты 100 000 руб/мес; облако 1 руб за токен; электричества нет -> безубыточность 100 000 токенов
        hw = Hardware(capex_rub=1_000_000, throughput_tok_s=1000.0, amortization_months=10)
        price = CloudPrice(1_000_000, 1_000_000)
        be = break_even(hw, price, Workload(1, 50, 50))
        assert isinstance(be, BreakEven)
        assert be.tokens_per_month == pytest.approx(100_000)
        assert be.requests_per_month == pytest.approx(1000)
        assert be.utilization == pytest.approx(100_000 / (1000 * 2_628_000))
        assert be.feasible is True

    def test_story_break_even(self):
        be = break_even(SERVER, CLOUD, STORY)
        assert be.requests_per_month == pytest.approx(445_155, abs=5)
        assert be.tokens_per_month == pytest.approx(311_608_586, abs=5000)
        assert be.utilization == pytest.approx(0.0847, abs=1e-3)
        assert be.requests_per_month < STORY.requests_per_month

    def test_variable_energy_shifts_break_even(self):
        no_energy = Hardware(capex_rub=4_000_000, throughput_tok_s=1400, ops_rub_month=100_000)
        with_energy = SERVER
        a = break_even(no_energy, CLOUD, STORY).requests_per_month
        b = break_even(with_energy, CLOUD, STORY).requests_per_month
        assert b > a

    def test_never_breaks_even_when_cloud_is_cheaper_than_electricity(self):
        free_cloud = CloudPrice(0.0, 0.0)
        be = break_even(SERVER, free_cloud, STORY)
        assert be.feasible is False and be.tokens_per_month == math.inf

    def test_infeasible_when_needs_more_than_capacity(self):
        tiny = Hardware(capex_rub=1_000_000_000, throughput_tok_s=1.0, amortization_months=12)
        be = break_even(tiny, CLOUD, STORY)
        assert be.utilization > 1 and be.feasible is False

    def test_more_servers_move_break_even_up(self):
        one = break_even(SERVER, CLOUD, STORY, servers=1).requests_per_month
        two = break_even(SERVER, CLOUD, STORY, servers=2).requests_per_month
        assert two == pytest.approx(681_469, abs=5)
        assert two > one

    def test_payback(self):
        assert payback_months(4_000_000, 1_000_000) == pytest.approx(4.0)
        assert payback_months(4_000_000, 0) == math.inf
        assert payback_months(4_000_000, -5) == math.inf
        assert payback_months(0, 10) == 0.0


@pytest.mark.unit
class TestHybridAndCompare:
    def test_full_local_equals_local_cost(self):
        assert hybrid_monthly_cost_rub(STORY, SERVER, CLOUD, local_share=1.0) == pytest.approx(215_838.44, abs=0.01)

    def test_full_cloud_pays_hardware_anyway(self):
        total = hybrid_monthly_cost_rub(STORY, SERVER, CLOUD, local_share=0.0)
        assert total == pytest.approx(1_104_000 + 111_111.11 + 100_000 + 0.35 * 730 * 8, abs=0.01)

    def test_hybrid_three_quarters_local(self):
        assert hybrid_monthly_cost_rub(STORY, SERVER, CLOUD, local_share=0.75) == pytest.approx(491_167.61, abs=0.01)

    def test_escalation_costs_both_sides(self):
        base = hybrid_monthly_cost_rub(STORY, SERVER, CLOUD, local_share=0.75)
        esc = hybrid_monthly_cost_rub(STORY, SERVER, CLOUD, local_share=0.75, escalation_share=0.1)
        # 10% локальных запросов уходят в облако ещё и после попытки локально
        assert esc - base == pytest.approx(2_300_000 * 0.75 * 0.1 * 0.48, abs=0.01)
        assert esc == pytest.approx(573_967.61, abs=0.01)

    def test_hybrid_validation(self):
        for kwargs in ({"local_share": 1.1}, {"local_share": -0.1}, {"local_share": 0.5, "escalation_share": 2}):
            with pytest.raises(ValueError):
                hybrid_monthly_cost_rub(STORY, SERVER, CLOUD, **kwargs)

    def test_local_share_must_fit_capacity(self):
        big = Workload(10_000_000, 600, 100)
        with pytest.raises(ValueError):
            hybrid_monthly_cost_rub(big, SERVER, CLOUD, local_share=1.0)
        assert hybrid_monthly_cost_rub(big, SERVER, CLOUD, local_share=1.0, servers=3) > 0

    def test_compare_story(self):
        r = compare(STORY, SERVER, CLOUD)
        assert r.utilization == pytest.approx(0.4376, abs=1e-4)
        assert r.cloud_monthly_rub == pytest.approx(1_104_000)
        assert r.local_monthly_rub == pytest.approx(215_838.44, abs=0.01)
        assert r.cloud_per_million_rub == pytest.approx(685.71, abs=0.01)
        assert r.local_per_million_rub == pytest.approx(134.06, abs=0.01)
        assert r.savings_monthly_rub == pytest.approx(888_161.56, abs=0.01)
        assert r.payback_months == pytest.approx(4.50, abs=0.01)
        assert r.break_even.requests_per_month == pytest.approx(445_155, abs=5)
        assert r.cheaper == "local"

    def test_compare_two_servers_for_peak_headroom(self):
        r = compare(STORY, SERVER, CLOUD, servers=2)
        assert r.utilization == pytest.approx(0.2188, abs=1e-4)
        assert r.local_monthly_rub == pytest.approx(328_993.56, abs=0.01)
        assert r.payback_months == pytest.approx(10.32, abs=0.01)

    def test_compare_low_volume_prefers_cloud(self):
        r = compare(Workload(100_000, 600, 100), SERVER, CLOUD)
        assert r.cheaper == "cloud" and r.savings_monthly_rub < 0
        assert r.payback_months == math.inf
        assert r.local_per_million_rub > r.cloud_per_million_rub

    def test_compare_expensive_operations_flip_the_answer(self):
        pricey = Hardware(capex_rub=4_000_000, throughput_tok_s=1400, ops_rub_month=2_000_000)
        assert compare(STORY, pricey, CLOUD).cheaper == "cloud"


@pytest.mark.unit
class TestRoutingLink:
    def test_request_cost(self):
        assert request_cost_rub(134.06, 700) == pytest.approx(0.09384, abs=1e-4)
        with pytest.raises(ValueError):
            request_cost_rub(-1, 700)

    def test_small_local_profile_is_read_from_yaml(self):
        assert load_profile_cost_rub() == pytest.approx(0.10)
        assert load_profile_cost_rub("small-local", "complex") == pytest.approx(0.51)
        assert load_profile_cost_rub("mid-domestic", "simple") == pytest.approx(0.40)

    def test_unknown_profile(self):
        with pytest.raises(KeyError):
            load_profile_cost_rub("no-such-model")
        with pytest.raises(KeyError):
            load_profile_cost_rub("small-local", "no-such-class")

    def test_tco_is_close_to_the_profile_price(self):
        r = compare(STORY, SERVER, CLOUD)
        per_request = request_cost_rub(r.local_per_million_rub, STORY.tokens_per_request)
        gap = profile_gap(per_request, load_profile_cost_rub())
        assert gap == pytest.approx(0.938, abs=0.001)
        assert 0.8 < gap < 1.25  # профиль small-local из курса 5 согласован с TCO

    def test_profile_gap_validation(self):
        with pytest.raises(ValueError):
            profile_gap(0.1, 0)
        with pytest.raises(ValueError):
            profile_gap(-0.1, 0.1)
