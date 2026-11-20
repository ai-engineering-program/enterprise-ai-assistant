import dataclasses
import math

import pytest

from app.routing.cost import CostCalculator, DEFAULT_PRICES
from app.routing.model_economics import (
    HOURS_PER_MONTH,
    LADOGA_SMALL_SERVER,
    OnPremCosts,
    attempt_cost,
    cost_per_correct_answer,
    pick_cheapest_correct,
)
from app.routing.registry import registry_from_dict
from tests.test_registry import valid_raw


@pytest.fixture
def registry():
    return registry_from_dict(valid_raw())


@pytest.fixture
def calc(registry) -> CostCalculator:
    return CostCalculator(registry.prices())


# Простой запрос «Навигатора»: 500 / 120 токенов у сильной модели = 1 200 / 288 символов.
SIMPLE_IN_CHARS, SIMPLE_OUT_CHARS = 1200, 288


@pytest.mark.unit
class TestAttemptCost:
    def test_strong_model_matches_lesson_2_1(self, registry, calc):
        assert attempt_cost(registry, calc, "strong-default", SIMPLE_IN_CHARS, SIMPLE_OUT_CHARS) == pytest.approx(1.998)

    def test_domestic_tokenizer_gives_7_9x_not_5x(self, registry, calc):
        strong = attempt_cost(registry, calc, "strong-default", SIMPLE_IN_CHARS, SIMPLE_OUT_CHARS)
        mid = attempt_cost(registry, calc, "mid-domestic", SIMPLE_IN_CHARS, SIMPLE_OUT_CHARS)
        assert mid == pytest.approx(0.25272, abs=1e-5)       # 316 вх. + 76 вых. токенов
        assert strong / mid == pytest.approx(7.9, abs=0.05)  # а не 5 по прайсу

    def test_local_model(self, registry, calc):
        local = attempt_cost(registry, calc, "small-local", SIMPLE_IN_CHARS, SIMPLE_OUT_CHARS)
        assert local == pytest.approx((429 * 135 + 103 * 270) / 1e6)  # 429 вх. + 103 вых. токенов

    def test_longer_instruction_adds_input_tokens(self, registry, calc):
        base = attempt_cost(registry, calc, "mid-domestic", SIMPLE_IN_CHARS, SIMPLE_OUT_CHARS)
        longer = attempt_cost(registry, calc, "mid-domestic", SIMPLE_IN_CHARS, SIMPLE_OUT_CHARS,
                              extra_input_tokens=100)
        assert longer - base == pytest.approx(100 * 540 / 1e6)

    def test_wordier_output_rounds_up(self, registry, calc):
        wordy = attempt_cost(registry, calc, "mid-domestic", SIMPLE_IN_CHARS, SIMPLE_OUT_CHARS, output_factor=1.3)
        out_tokens = math.ceil(76 * 1.3)  # 99
        assert wordy == pytest.approx((316 * 540 + out_tokens * 1080) / 1e6)

    def test_cheap_per_token_model_can_cost_more_per_request(self):
        """Урок 2.3: «Вектор-Нейро» 500/1000 ₽ дешевле mid-domestic по прайсу, но не по запросу."""
        raw = valid_raw()
        cheap = dict(raw["models"]["mid-domestic"])
        cheap.update(chars_per_token=2.2, price={"input_per_mtok": 500, "output_per_mtok": 1000})
        raw["models"]["vector-lite"] = cheap
        reg = registry_from_dict(raw)
        calc = CostCalculator(reg.prices())
        mid = attempt_cost(reg, calc, "mid-domestic", SIMPLE_IN_CHARS, SIMPLE_OUT_CHARS)
        vec = attempt_cost(reg, calc, "vector-lite", SIMPLE_IN_CHARS, SIMPLE_OUT_CHARS,
                           extra_input_tokens=764, output_factor=1.3)
        assert vec == pytest.approx(0.826, abs=0.001)
        assert vec / mid == pytest.approx(3.27, abs=0.02)

    def test_zero_text_costs_nothing(self, registry, calc):
        assert attempt_cost(registry, calc, "mid-domestic", 0, 0) == 0

    def test_unknown_model(self, registry, calc):
        with pytest.raises(KeyError):
            attempt_cost(registry, calc, "no-such-model", 100, 100)

    @pytest.mark.parametrize("kwargs", [{"extra_input_tokens": -1}, {"output_factor": 0}, {"output_factor": -1.0}])
    def test_bad_arguments(self, registry, calc, kwargs):
        with pytest.raises(ValueError):
            attempt_cost(registry, calc, "mid-domestic", 100, 100, **kwargs)


@pytest.mark.unit
class TestCostPerCorrectAnswer:
    def test_formula(self):
        assert cost_per_correct_answer(0.6, 0.75) == pytest.approx(0.8)

    def test_perfect_model_pays_one_attempt(self):
        assert cost_per_correct_answer(1.5, 1.0) == pytest.approx(1.5)

    def test_lesson_numbers(self):
        # простые запросы: цена попытки и доля верных ответов из таблицы урока
        assert cost_per_correct_answer(1.998, 0.97) == pytest.approx(2.06, abs=0.005)
        assert cost_per_correct_answer(0.826, 0.86) == pytest.approx(0.96, abs=0.005)

    @pytest.mark.parametrize("rate", [0, -0.1, 1.01, 2])
    def test_bad_success_rate(self, rate):
        with pytest.raises(ValueError):
            cost_per_correct_answer(1.0, rate)

    def test_negative_cost(self):
        with pytest.raises(ValueError):
            cost_per_correct_answer(-0.1, 0.5)


@pytest.mark.unit
class TestPickCheapestCorrect:
    """Таблицы из урока: доли верных ответов и цены попытки по классам запросов."""

    SIMPLE_Q = {"strong-default": 0.97, "mid-domestic": 0.96, "small-local": 0.92}
    SIMPLE_C = {"strong-default": 1.998, "mid-domestic": 0.2527, "small-local": 0.0857}
    MEDIUM_Q = {"strong-default": 0.95, "mid-domestic": 0.86, "small-local": 0.70}
    MEDIUM_C = {"strong-default": 3.618, "mid-domestic": 0.4574, "small-local": 0.1552}
    COMPLEX_Q = {"strong-default": 0.90, "mid-domestic": 0.55, "small-local": 0.30}
    COMPLEX_C = {"strong-default": 10.26, "mid-domestic": 1.2971, "small-local": 0.4398}

    def test_simple_goes_to_local(self):
        assert pick_cheapest_correct(self.SIMPLE_Q, self.SIMPLE_C, 0.90) == "small-local"

    def test_medium_goes_to_mid(self):
        assert pick_cheapest_correct(self.MEDIUM_Q, self.MEDIUM_C, 0.85) == "mid-domestic"

    def test_complex_goes_to_strong(self):
        assert pick_cheapest_correct(self.COMPLEX_Q, self.COMPLEX_C, 0.90) == "strong-default"

    def test_threshold_is_inclusive(self):
        assert pick_cheapest_correct({"a": 0.9}, {"a": 1.0}, 0.9) == "a"

    def test_stricter_threshold_moves_up(self):
        assert pick_cheapest_correct(self.SIMPLE_Q, self.SIMPLE_C, 0.95) == "mid-domestic"
        assert pick_cheapest_correct(self.SIMPLE_Q, self.SIMPLE_C, 0.97) == "strong-default"

    def test_nobody_passes(self):
        assert pick_cheapest_correct(self.SIMPLE_Q, self.SIMPLE_C, 0.99) is None

    def test_compares_cost_per_correct_not_price_per_attempt(self):
        # у «b» попытка дешевле, но верных ответов так мало, что правильный ответ дороже
        success = {"a": 0.95, "b": 0.45}
        costs = {"a": 1.0, "b": 0.6}
        assert pick_cheapest_correct(success, costs, 0.4) == "a"

    def test_ignores_models_without_data(self):
        assert pick_cheapest_correct({"a": 0.9, "b": 0.99}, {"a": 1.0}, 0.5) == "a"

    def test_ties_resolved_by_name(self):
        assert pick_cheapest_correct({"b": 0.9, "a": 0.9}, {"b": 1.0, "a": 1.0}, 0.5) == "a"

    def test_empty(self):
        assert pick_cheapest_correct({}, {}, 0.5) is None

    def test_mix_savings_from_lesson(self):
        """Маршрутизация по порогам даёт ≈ 1,09 ₽ на правильный ответ против ≈ 3,19 ₽ на сильной модели."""
        weights = {"simple": 0.70, "medium": 0.22, "complex": 0.08}
        picks = {
            "simple": (self.SIMPLE_Q, self.SIMPLE_C, 0.90),
            "medium": (self.MEDIUM_Q, self.MEDIUM_C, 0.85),
            "complex": (self.COMPLEX_Q, self.COMPLEX_C, 0.90),
        }
        routed = all_strong = 0.0
        for cls, (q, c, threshold) in picks.items():
            model = pick_cheapest_correct(q, c, threshold)
            routed += weights[cls] * cost_per_correct_answer(c[model], q[model])
            all_strong += weights[cls] * cost_per_correct_answer(c["strong-default"], q["strong-default"])
        assert all_strong == pytest.approx(3.19, abs=0.01)
        assert routed == pytest.approx(1.09, abs=0.01)


@pytest.mark.unit
class TestOnPremCosts:
    def test_constants(self):
        assert HOURS_PER_MONTH == 720

    def test_parts_of_ladoga_server(self):
        s = LADOGA_SMALL_SERVER
        assert s.hardware_per_month() == pytest.approx(40_000)
        assert s.electricity_per_month() == pytest.approx(0.9 * 720 * 1.4 * 7.5)   # 6 804 ₽
        assert s.monthly_total() == pytest.approx(74_304)

    def test_per_request_at_target_load(self):
        # 70% от 1,2 млн запросов в месяц — простые
        assert LADOGA_SMALL_SERVER.per_request(840_000) == pytest.approx(0.0885, abs=0.0001)

    def test_per_request_grows_when_load_is_small(self):
        assert LADOGA_SMALL_SERVER.per_request(100_000) == pytest.approx(0.743, abs=0.001)

    def test_break_even_against_domestic_provider(self):
        mid_simple = 0.25272  # одна попытка простого запроса на mid-domestic
        n = LADOGA_SMALL_SERVER.break_even_requests(mid_simple)
        assert n == pytest.approx(294_000, rel=0.001)
        assert LADOGA_SMALL_SERVER.per_request(round(n)) == pytest.approx(mid_simple, rel=0.001)

    def test_more_staff_time_moves_break_even(self):
        pricey = dataclasses.replace(LADOGA_SMALL_SERVER, staff_rub_per_month=97_500)  # 0,25 ставки
        assert pricey.monthly_total() == pytest.approx(152_304)
        assert pricey.break_even_requests(0.25272) == pytest.approx(602_700, rel=0.001)

    def test_default_cooling_overhead(self):
        costs = OnPremCosts(
            hardware_rub=36_000, amortization_months=36, power_kw=1.0,
            tariff_rub_per_kwh=10.0, hosting_rub_per_month=0, staff_rub_per_month=0,
        )
        assert costs.cooling_overhead == 1.4
        assert costs.electricity_per_month() == pytest.approx(1.0 * 720 * 1.4 * 10.0)

    def test_local_price_in_cost_py_is_consistent_with_real_cost(self, registry, calc):
        """135/270 ₽ за млн — расчётная внутренняя цена при целевой загрузке: расхождение в пределах 5%."""
        by_price = attempt_cost(registry, calc, "small-local", SIMPLE_IN_CHARS, SIMPLE_OUT_CHARS)
        real = LADOGA_SMALL_SERVER.per_request(840_000)
        assert real == pytest.approx(by_price, rel=0.05)
        assert DEFAULT_PRICES["small-local"].input_per_mtok == 135

    @pytest.mark.parametrize(
        "field, value",
        [
            ("hardware_rub", -1),
            ("amortization_months", 0),
            ("power_kw", -0.1),
            ("tariff_rub_per_kwh", -1),
            ("hosting_rub_per_month", -1),
            ("staff_rub_per_month", -1),
            ("cooling_overhead", 0.9),
        ],
    )
    def test_invalid_costs(self, field, value):
        with pytest.raises(ValueError):
            dataclasses.replace(LADOGA_SMALL_SERVER, **{field: value})

    @pytest.mark.parametrize("n", [0, -5])
    def test_per_request_needs_positive_volume(self, n):
        with pytest.raises(ValueError):
            LADOGA_SMALL_SERVER.per_request(n)

    @pytest.mark.parametrize("alt", [0, -0.1])
    def test_break_even_needs_positive_alternative(self, alt):
        with pytest.raises(ValueError):
            LADOGA_SMALL_SERVER.break_even_requests(alt)

    def test_is_frozen(self):
        with pytest.raises(dataclasses.FrozenInstanceError):
            LADOGA_SMALL_SERVER.hardware_rub = 1  # type: ignore[misc]


@pytest.mark.integration
class TestEconomicsWithRealMeasurements:
    """Реальные замеры качества и цен требуют доступа к провайдерам и размеченной выборке."""

    def test_success_rates_from_labeled_sample(self):
        pytest.skip("Требует размеченной выборки из урока 1.2 и доступа к моделям — выполните вручную")
