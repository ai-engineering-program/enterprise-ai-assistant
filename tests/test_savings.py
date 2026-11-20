import math

import pytest

from app.routing.savings import (
    ControlCosts,
    break_even_complex_share,
    break_even_requests,
    monthly_net_saving,
    saving_per_request,
    saving_share,
    shares_with_complex,
)

# Распределение и цены «Ладоги Ритейл» (уроки 1.2, 2.2, 2.3).
SHARES = {"simple": 0.70, "medium": 0.22, "complex": 0.08}
STRONG = {"simple": 2.00, "medium": 3.62, "complex": 10.26}
TARGET = {"simple": 0.10, "medium": 0.72, "complex": 10.26}   # small-local / mid-domestic / strong-default
PERFECT = {"simple": 1.0, "medium": 1.0, "complex": 1.0}
REAL = {"simple": 0.97, "medium": 0.92, "complex": 1.0}       # доля запросов, ушедших на целевую модель

# Расходы на контроль (текст 5): классификатор, теневой прогон 0,5%, постоянные расходы.
CONTROL = ControlCosts(
    classifier_per_request=0.004,
    shadow_rate=0.005,
    shadow_cost_per_sample=2.90,
    fixed_per_month=30_000,
)


@pytest.mark.unit
class TestSavingPerRequest:
    def test_perfect_routing(self):
        # 0,70·1,90 + 0,22·2,90 = 1,33 + 0,638
        assert saving_per_request(SHARES, STRONG, TARGET, PERFECT) == pytest.approx(1.968)

    def test_real_routing(self):
        assert saving_per_request(SHARES, STRONG, TARGET, REAL) == pytest.approx(1.87706)

    def test_nothing_routed_down(self):
        zero = {"simple": 0.0, "medium": 0.0, "complex": 0.0}
        assert saving_per_request(SHARES, STRONG, TARGET, zero) == 0.0

    def test_shares_must_sum_to_one(self):
        with pytest.raises(ValueError):
            saving_per_request({"simple": 0.5, "medium": 0.2, "complex": 0.2}, STRONG, TARGET, PERFECT)

    def test_accuracy_out_of_range(self):
        with pytest.raises(ValueError):
            saving_per_request(SHARES, STRONG, TARGET, {**PERFECT, "simple": 1.2})

    def test_missing_class(self):
        with pytest.raises(KeyError):
            saving_per_request(SHARES, STRONG, {"simple": 0.1, "medium": 0.7}, PERFECT)


@pytest.mark.unit
class TestSavingShare:
    def test_share_of_baseline_bill(self):
        saving = saving_per_request(SHARES, STRONG, TARGET, PERFECT)
        # база: 0,7·2 + 0,22·3,62 + 0,08·10,26 = 3,0172
        assert saving_share(saving, SHARES, STRONG) == pytest.approx(1.968 / 3.0172)

    def test_real_share_about_62_percent(self):
        saving = saving_per_request(SHARES, STRONG, TARGET, REAL)
        assert 0.61 < saving_share(saving, SHARES, STRONG) < 0.63

    def test_zero_baseline(self):
        zero_cost = {"simple": 0.0, "medium": 0.0, "complex": 0.0}
        with pytest.raises(ValueError):
            saving_share(1.0, SHARES, zero_cost)


@pytest.mark.unit
class TestControlCosts:
    def test_variable_part(self):
        assert CONTROL.variable_per_request == pytest.approx(0.004 + 0.005 * 2.90)

    def test_defaults_are_zero(self):
        assert ControlCosts().variable_per_request == 0.0


@pytest.mark.unit
class TestMonthlyNetSaving:
    def test_ladoga_month(self):
        saving = saving_per_request(SHARES, STRONG, TARGET, REAL)
        net = monthly_net_saving(1_200_000, saving, CONTROL)
        # 1,2 млн · (1,8771 − 0,0185) − 30 000
        assert net == pytest.approx(1_200_000 * (1.87706 - 0.0185) - 30_000)
        assert 26_000_000 < net * 12 < 27_000_000

    def test_gross_above_net(self):
        saving = 1.8771
        gross = monthly_net_saving(1_200_000, saving, ControlCosts())
        assert gross == pytest.approx(1_200_000 * saving)
        assert gross > monthly_net_saving(1_200_000, saving, CONTROL)

    def test_small_company_loses(self):
        # 10 тыс. запросов в месяц: постоянные расходы съедают выгоду
        assert monthly_net_saving(10_000, 1.8771, CONTROL) < 0

    def test_negative_requests(self):
        with pytest.raises(ValueError):
            monthly_net_saving(-1, 1.0, CONTROL)


@pytest.mark.unit
class TestBreakEvenRequests:
    def test_ladoga_break_even(self):
        saving = 1.8771
        expected = 30_000 / (saving - CONTROL.variable_per_request)
        assert break_even_requests(saving, CONTROL) == pytest.approx(expected)
        assert 15_000 < break_even_requests(saving, CONTROL) < 17_000

    def test_net_saving_zero_at_break_even(self):
        n = break_even_requests(1.8771, CONTROL)
        assert monthly_net_saving(round(n), 1.8771, CONTROL) == pytest.approx(0.0, abs=50)

    def test_never_pays_off(self):
        assert break_even_requests(0.01, CONTROL) == math.inf

    def test_no_fixed_costs(self):
        assert break_even_requests(1.0, ControlCosts(classifier_per_request=0.1)) == 0.0


@pytest.mark.unit
class TestSharesWithComplex:
    def test_proportions_kept(self):
        result = shares_with_complex(SHARES, 0.5)
        assert result["complex"] == pytest.approx(0.5)
        assert sum(result.values()) == pytest.approx(1.0)
        assert result["simple"] / result["medium"] == pytest.approx(0.70 / 0.22)

    def test_zero_complex(self):
        result = shares_with_complex(SHARES, 0.0)
        assert result["complex"] == 0.0
        assert result["simple"] == pytest.approx(0.70 / 0.92)

    def test_all_complex(self):
        result = shares_with_complex(SHARES, 1.0)
        assert result == {"simple": 0.0, "medium": 0.0, "complex": 1.0}

    def test_out_of_range(self):
        with pytest.raises(ValueError):
            shares_with_complex(SHARES, 1.5)


@pytest.mark.unit
class TestBreakEvenComplexShare:
    def test_ladoga_break_even_share(self):
        c = break_even_complex_share(SHARES, STRONG, TARGET, REAL, CONTROL, 1_200_000)
        # k0 = 1,8771 / 0,92 ≈ 2,0403; need = 0,0185 + 0,025 = 0,0435; c = 1 − need / k0 ≈ 0,979
        assert 0.97 < c < 0.99

    def test_net_saving_zero_at_that_share(self):
        c = break_even_complex_share(SHARES, STRONG, TARGET, REAL, CONTROL, 1_200_000)
        shares = shares_with_complex(SHARES, c)
        saving = saving_per_request(shares, STRONG, TARGET, REAL)
        assert monthly_net_saving(1_200_000, saving, CONTROL) == pytest.approx(0.0, abs=1.0)

    def test_small_traffic_lowers_the_limit(self):
        big = break_even_complex_share(SHARES, STRONG, TARGET, REAL, CONTROL, 1_200_000)
        small = break_even_complex_share(SHARES, STRONG, TARGET, REAL, CONTROL, 50_000)
        assert small < big

    def test_expensive_control_lowers_the_limit(self):
        heavy = ControlCosts(classifier_per_request=0.9, shadow_rate=0.05, shadow_cost_per_sample=2.9)
        light = break_even_complex_share(SHARES, STRONG, TARGET, REAL, CONTROL, 1_200_000)
        assert break_even_complex_share(SHARES, STRONG, TARGET, REAL, heavy, 1_200_000) < light

    def test_never_pays_off(self):
        heavy = ControlCosts(classifier_per_request=5.0)
        assert break_even_complex_share(SHARES, STRONG, TARGET, REAL, heavy, 1_200_000) == 0.0

    def test_invalid_requests(self):
        with pytest.raises(ValueError):
            break_even_complex_share(SHARES, STRONG, TARGET, REAL, CONTROL, 0)


@pytest.mark.integration
class TestSavingsIntegration:
    def test_against_real_billing_export(self):
        pytest.skip("Нужна выгрузка счёта провайдера за месяц — запускать вручную")
