from dataclasses import dataclass, replace

import pytest

from app.routing.cost import DEFAULT_PRICES, CostCalculator, UnknownModelError
from app.routing.cost_forecast import LADOGA_CLASSES, ScaleScenario
from app.routing.scale_load import (
    GROWTH_STEPS,
    PEAK_HOUR_SHARE,
    SCENARIO_Q1,
    SCENARIO_TODAY,
    CostForecast,
    attribute_growth,
    find_breakpoint,
    forecast,
    monthly_retry_rate,
    peak_concurrency,
    quotas_from_registry,
    retry_rate_under_load,
    route_classes,
    single_model,
    utilization,
)

ALL_STRONG = single_model()
ROUTED = {"simple": "small-local", "medium": "mid-domestic", "complex": "strong-default"}
QUOTAS = {"strong-default": 8, "mid-domestic": 10, "small-local": 16}


@pytest.fixture
def calc() -> CostCalculator:
    return CostCalculator(DEFAULT_PRICES)


# Облегчённый двойник реестра: тестам этого урока нужны только candidates() и перебор моделей.
@dataclass(frozen=True)
class FakeSpec:
    name: str
    capability: int
    input_per_mtok: float
    max_concurrent: int


class FakeRegistry:
    def __init__(self, specs):
        self._specs = list(specs)

    def __iter__(self):
        return iter(self._specs)

    def candidates(self, *, min_capability=1, **_):
        ok = [s for s in self._specs if s.capability >= min_capability]
        return sorted(ok, key=lambda s: (s.capability, s.input_per_mtok, s.name))


@pytest.fixture
def fake_registry():
    # Порядок в файле намеренно «неудобный»: сильная модель первой
    return FakeRegistry(
        [
            FakeSpec("strong-default", 3, 2700, 8),
            FakeSpec("small-local", 1, 135, 16),
            FakeSpec("mid-domestic", 2, 540, 10),
        ]
    )


@pytest.mark.unit
class TestRoutingHelpers:
    def test_single_model(self):
        assert single_model() == {"simple": "strong-default", "medium": "strong-default", "complex": "strong-default"}
        assert single_model(model="mid-domestic")["simple"] == "mid-domestic"

    def test_route_classes_picks_weakest_sufficient_model(self, fake_registry):
        assert route_classes(fake_registry) == ROUTED

    def test_route_classes_without_candidates(self):
        weak_only = FakeRegistry([FakeSpec("small-local", 1, 135, 16)])
        with pytest.raises(ValueError, match="medium"):
            route_classes(weak_only)

    def test_quotas_from_registry(self, fake_registry):
        assert quotas_from_registry(fake_registry) == QUOTAS


@pytest.mark.unit
class TestPeakLoad:
    def test_today_peak_is_one_point_six_requests_per_second(self):
        assert SCENARIO_TODAY.requests_per_month * PEAK_HOUR_SHARE / 3600 == pytest.approx(1.611, abs=0.001)

    def test_today_on_one_strong_model_uses_three_quarters_of_quota(self):
        peak = peak_concurrency(SCENARIO_TODAY, ALL_STRONG)
        assert list(peak) == ["strong-default"]
        assert peak["strong-default"] == pytest.approx(5.96, abs=0.01)
        assert utilization(peak, QUOTAS) == pytest.approx(0.745, abs=0.001)

    def test_routing_moves_load_off_the_strong_model(self):
        peak = peak_concurrency(SCENARIO_TODAY, ROUTED)
        assert set(peak) == {"small-local", "mid-domestic", "strong-default"}
        assert peak["strong-default"] == pytest.approx(1.611 * 0.08 * 11.6, abs=0.01)
        assert utilization(peak, QUOTAS) == pytest.approx(0.19, abs=0.005)

    def test_every_call_of_loop_and_every_fanout_copy_holds_a_slot(self):
        base = peak_concurrency(SCENARIO_TODAY, ALL_STRONG)["strong-default"]
        s = replace(SCENARIO_TODAY, tool_loop_share=0.10, tool_loop_calls=3, fanout_share=0.5, fanout_copies=2)
        assert peak_concurrency(s, ALL_STRONG)["strong-default"] == pytest.approx(base * 1.2 * 1.5)

    def test_load_is_proportional_to_users(self):
        a = peak_concurrency(SCENARIO_TODAY, ALL_STRONG)["strong-default"]
        b = peak_concurrency(replace(SCENARIO_TODAY, users=16_000), ALL_STRONG)["strong-default"]
        assert b == pytest.approx(2 * a)

    def test_utilization_takes_the_busiest_model(self):
        assert utilization({"a": 4.0, "b": 9.0}, {"a": 8, "b": 10}) == pytest.approx(0.9)

    def test_utilization_edge_cases(self):
        assert utilization({}, QUOTAS) == 0.0
        with pytest.raises(UnknownModelError):
            utilization({"ghost": 1.0}, QUOTAS)


@pytest.mark.unit
class TestRetryStorm:
    def test_below_quota_retries_are_normal(self):
        assert retry_rate_under_load(0.9, 0.0025, 0.35) == pytest.approx(0.0025)
        assert retry_rate_under_load(1.0, 0.0025, 0.35) == pytest.approx(0.0025)

    def test_ramp_is_linear(self):
        assert retry_rate_under_load(1.25, 0.0, 0.4) == pytest.approx(0.2)

    def test_full_storm_does_not_grow_further(self):
        assert retry_rate_under_load(1.5, 0.0025, 0.35) == pytest.approx(0.35)
        assert retry_rate_under_load(3.0, 0.0025, 0.35) == pytest.approx(0.35)

    @pytest.mark.parametrize(
        "kwargs", [{"ramp_start": 1.5, "ramp_end": 1.0}, {"ramp_start": 1.0, "ramp_end": 1.0}]
    )
    def test_bad_ramp(self, kwargs):
        with pytest.raises(ValueError):
            retry_rate_under_load(1.2, 0.0, 0.3, **kwargs)

    def test_storm_below_base_is_error(self):
        with pytest.raises(ValueError):
            retry_rate_under_load(1.2, 0.1, 0.05)

    def test_monthly_rate_mixes_peak_window_and_calm_hours(self):
        # 70% месяца спокойно (0,0025), 30% — полная лавина (0,35)
        assert monthly_retry_rate(2.0, 0.0025, 0.35) == pytest.approx(0.7 * 0.0025 + 0.3 * 0.35)
        assert monthly_retry_rate(0.5, 0.0025, 0.35) == pytest.approx(0.0025)

    def test_monthly_rate_bad_window(self):
        with pytest.raises(ValueError):
            monthly_retry_rate(1.2, 0.0, 0.3, peak_window_share=1.5)


@pytest.mark.unit
class TestForecast:
    def test_today_is_calm(self, calc):
        f = forecast(calc, SCENARIO_TODAY, ALL_STRONG, QUOTAS)
        assert isinstance(f, CostForecast)
        assert f.requests == pytest.approx(1_200_000)
        assert f.utilization == pytest.approx(0.745, abs=0.001)
        assert f.retry_rate == pytest.approx(0.0025)
        assert f.cost_per_request == pytest.approx(3.023, abs=0.002)
        assert f.monthly_total == pytest.approx(3.63e6, rel=0.003)

    def test_users_plus_fifty_percent_alone_cross_the_quota(self, calc):
        f = forecast(calc, replace(SCENARIO_TODAY, users=12_000), ALL_STRONG, QUOTAS)
        assert f.utilization == pytest.approx(1.117, abs=0.002)
        assert f.retry_rate == pytest.approx(0.0269, abs=0.0005)
        # Линейный прогноз дал бы 5,44 млн ₽; лавина повторов добавляет ещё около 0,13 млн ₽
        assert f.monthly_total == pytest.approx(5.57e6, rel=0.005)
        assert f.monthly_total > 1.5 * forecast(calc, SCENARIO_TODAY, ALL_STRONG, QUOTAS).monthly_total

    def test_next_quarter_bill_is_three_times_larger(self, calc):
        today = forecast(calc, SCENARIO_TODAY, ALL_STRONG, QUOTAS)
        q1 = forecast(calc, SCENARIO_Q1, ALL_STRONG, QUOTAS)
        assert q1.utilization == pytest.approx(1.348, abs=0.003)
        assert q1.retry_rate == pytest.approx(0.075, abs=0.001)
        assert q1.monthly_total == pytest.approx(11.2e6, rel=0.005)
        assert q1.monthly_total / today.monthly_total == pytest.approx(3.09, abs=0.03)    # +210% при трафике +50%
        assert q1.cost_per_request / today.cost_per_request == pytest.approx(2.06, abs=0.02)

    def test_routing_removes_the_storm_but_not_the_growth(self, calc):
        today = forecast(calc, SCENARIO_TODAY, ROUTED, QUOTAS)
        q1 = forecast(calc, SCENARIO_Q1, ROUTED, QUOTAS)
        assert q1.utilization < 0.5
        assert q1.retry_rate == pytest.approx(0.0025)
        assert q1.monthly_total == pytest.approx(2.77e6, rel=0.01)
        assert q1.monthly_total / today.monthly_total == pytest.approx(2.34, abs=0.03)    # всё равно быстрее трафика (×1,5)
        assert q1.monthly_total < 0.3 * forecast(calc, SCENARIO_Q1, ALL_STRONG, QUOTAS).monthly_total

    def test_does_not_mutate_scenario(self, calc):
        before = replace(SCENARIO_Q1)
        forecast(calc, SCENARIO_Q1, ALL_STRONG, QUOTAS)
        assert SCENARIO_Q1 == before
        assert SCENARIO_Q1.retry_rate == 0.0025

    def test_storm_rate_equal_to_base_switches_storm_off(self, calc):
        f = forecast(calc, SCENARIO_Q1, ALL_STRONG, QUOTAS, storm_rate=SCENARIO_Q1.retry_rate)
        assert f.monthly_total == pytest.approx(10.65e6, rel=0.005)


@pytest.mark.unit
class TestFindBreakpoint:
    def test_finds_smallest_x(self):
        assert find_breakpoint(lambda x: x * x, 50, 0, 100) == 8

    def test_exact_hit(self):
        assert find_breakpoint(lambda x: x, 37, 0, 100) == 37

    def test_already_reached_at_lo(self):
        assert find_breakpoint(lambda x: x, 5, 10, 100) == 10

    def test_never_reached(self):
        assert find_breakpoint(lambda x: x, 500, 0, 100) is None

    def test_lo_greater_than_hi(self):
        with pytest.raises(ValueError):
            find_breakpoint(lambda x: x, 1, 10, 0)

    def test_number_of_calls_is_logarithmic(self):
        calls = []

        def f(x):
            calls.append(x)
            return x

        find_breakpoint(f, 777_777, 0, 1_000_000)
        assert len(calls) <= 25

    def test_quota_breakpoint_today_mix(self, calc):
        def util(users: int) -> float:
            return forecast(calc, replace(SCENARIO_TODAY, users=users), ALL_STRONG, QUOTAS).utilization

        # Квота сильной модели кончается на 10 743 пользователях: это +34% к сегодняшним 8 000
        assert find_breakpoint(util, 1.0, 8_000, 40_000) == pytest.approx(10_743, abs=2)

    def test_new_features_move_breakpoint_closer(self, calc):
        def util(users: int) -> float:
            return forecast(calc, replace(SCENARIO_Q1, users=users), ALL_STRONG, QUOTAS).utilization

        assert find_breakpoint(util, 1.0, 1_000, 40_000) == pytest.approx(8_905, abs=2)

    def test_routing_pushes_breakpoint_beyond_the_company(self, calc):
        def util(users: int) -> float:
            return forecast(calc, replace(SCENARIO_Q1, users=users), ROUTED, QUOTAS).utilization

        users = find_breakpoint(util, 1.0, 1_000, 200_000)
        assert users is not None and users > 14_000   # больше, чем всех сотрудников «Ладоги Ритейл»
        assert users == pytest.approx(34_845, abs=5)


@pytest.mark.unit
class TestAttributeGrowth:
    def test_waterfall_without_storm_sums_to_total(self, calc):
        rows = attribute_growth(calc, SCENARIO_TODAY, GROWTH_STEPS, ALL_STRONG, QUOTAS, storm_rate=0.0025)
        assert [label for label, _ in rows][0] == "Сегодня"
        assert len(rows) == len(GROWTH_STEPS) + 1
        totals = [t for _, t in rows]
        assert totals == sorted(totals)   # каждый шаг только добавляет
        # Вклады без лавины, млн ₽: пользователи +1,81; диалоги +1,88; поиск +0,38; цикл +2,55; веер +0,41
        deltas = [round((b - a) / 1e6, 2) for a, b in zip(totals, totals[1:])]
        assert deltas == pytest.approx([1.81, 1.88, 0.38, 2.55, 0.41], abs=0.02)
        assert totals[-1] == pytest.approx(10.65e6, rel=0.005)

    def test_storm_is_the_difference_between_the_two_waterfalls(self, calc):
        calm = attribute_growth(calc, SCENARIO_TODAY, GROWTH_STEPS, ALL_STRONG, QUOTAS, storm_rate=0.0025)
        storm = attribute_growth(calc, SCENARIO_TODAY, GROWTH_STEPS, ALL_STRONG, QUOTAS)
        assert storm[0][1] == pytest.approx(calm[0][1])
        assert storm[-1][1] - calm[-1][1] == pytest.approx(0.56e6, abs=0.02e6)

    def test_final_state_equals_forecast_of_q1(self, calc):
        rows = attribute_growth(calc, SCENARIO_TODAY, GROWTH_STEPS, ALL_STRONG, QUOTAS)
        assert rows[-1][1] == pytest.approx(forecast(calc, SCENARIO_Q1, ALL_STRONG, QUOTAS).monthly_total)

    def test_base_is_not_mutated_and_empty_steps_work(self, calc):
        base = ScaleScenario(users=8_000)
        rows = attribute_growth(calc, base, [], ALL_STRONG, QUOTAS)
        assert len(rows) == 1
        assert base.users == 8_000


@pytest.mark.integration
class TestWithRegistry:
    """Нужны реализованные registry.py и заполненный models.yaml (урок 2.3)."""

    def test_routing_map_and_quotas_from_models_yaml(self):
        from app.routing.registry import load_registry

        registry = load_registry()
        assert route_classes(registry) == ROUTED
        assert quotas_from_registry(registry) == QUOTAS
