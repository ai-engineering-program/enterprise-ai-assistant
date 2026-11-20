from pathlib import Path

import pytest

from app.routing.cost import (
    DEFAULT_PRICES,
    CostBreakdown,
    CostCalculator,
    ModelPrice,
    TokenUsage,
    UnknownModelError,
    prices_from_dict,
)
from app.routing.router import DEFAULT_MODEL


@pytest.fixture
def calc() -> CostCalculator:
    return CostCalculator(DEFAULT_PRICES)


@pytest.mark.unit
class TestFormula:
    """Числа совпадают с таблицей урока 1.1 («Навигатор», сильная модель 2 700 / 5 400 ₽ за млн)."""

    @pytest.mark.parametrize(
        "tokens_in, tokens_out, expected",
        [
            (500, 120, 1.998),     # простой запрос, ≈ 2,0 ₽
            (900, 220, 3.618),     # средний, ≈ 3,6 ₽
            (2200, 800, 10.26),    # сложный, ≈ 10,3 ₽
        ],
    )
    def test_navigator_request_classes(self, calc, tokens_in, tokens_out, expected):
        assert calc.cost("strong-default", tokens_in, tokens_out) == pytest.approx(expected)

    def test_weighted_average_is_about_three_rubles(self, calc):
        mix = [(0.70, 500, 120), (0.22, 900, 220), (0.08, 2200, 800)]
        avg = sum(w * calc.cost("strong-default", i, o) for w, i, o in mix)
        assert avg == pytest.approx(3.016, abs=0.001)

    def test_breakdown_parts_and_total(self, calc):
        b = calc.calculate("strong-default", TokenUsage(500, 120))
        assert isinstance(b, CostBreakdown)
        assert b.input_cost == pytest.approx(1.35)
        assert b.cached_input_cost == 0
        assert b.output_cost == pytest.approx(0.648)
        assert b.total == pytest.approx(b.input_cost + b.cached_input_cost + b.output_cost)

    def test_zero_tokens_cost_nothing(self, calc):
        assert calc.cost("strong-default", 0, 0) == 0

    def test_cheaper_models_are_cheaper(self, calc):
        strong = calc.cost("strong-default", 500, 120)
        assert calc.cost("small-local", 500, 120) == pytest.approx(strong / 20)
        assert calc.cost("mid-domestic", 500, 120) == pytest.approx(strong / 5)

    def test_input_only_estimate_misses_output(self, calc):
        # Ошибка плана из урока: считали только вход (410 токенов) -> 1,107 ₽ на запрос
        planned = calc.cost("strong-default", 410, 0)
        actual = calc.cost("strong-default", 724, 196)
        assert planned == pytest.approx(1.107, abs=0.001)
        assert actual / planned == pytest.approx(2.72, abs=0.02)


@pytest.mark.unit
class TestCachedAndBatch:
    def test_cached_tokens_use_cached_price(self, calc):
        # 300 из 500 входных токенов — из кеша
        b = calc.calculate("strong-default", TokenUsage(500, 120, cached_input_tokens=300))
        assert b.input_cost == pytest.approx(200 * 2700 / 1e6)
        assert b.cached_input_cost == pytest.approx(300 * 1350 / 1e6)
        assert b.total == pytest.approx(1.593)

    def test_cached_tokens_are_not_double_counted(self, calc):
        full = calc.cost("strong-default", 500, 0)
        cached = calc.cost("strong-default", 500, 0, cached_input_tokens=500)
        assert cached == pytest.approx(full / 2)

    def test_no_cache_price_means_input_price(self, calc):
        plain = calc.cost("small-local", 500, 120)
        with_cached = calc.cost("small-local", 500, 120, cached_input_tokens=300)
        assert with_cached == pytest.approx(plain)

    def test_batch_discount_applies_to_all_parts(self, calc):
        online = calc.calculate("strong-default", TokenUsage(500, 120, 300))
        batch = calc.calculate("strong-default", TokenUsage(500, 120, 300), batch=True)
        assert batch.input_cost == pytest.approx(online.input_cost / 2)
        assert batch.cached_input_cost == pytest.approx(online.cached_input_cost / 2)
        assert batch.output_cost == pytest.approx(online.output_cost / 2)

    def test_batch_without_discount_changes_nothing(self, calc):
        assert calc.cost("small-local", 500, 120, batch=True) == pytest.approx(
            calc.cost("small-local", 500, 120)
        )


@pytest.mark.unit
class TestValidation:
    def test_unknown_model(self, calc):
        with pytest.raises(UnknownModelError):
            calc.cost("no-such-model", 10, 10)

    def test_unknown_model_error_is_key_error(self):
        assert issubclass(UnknownModelError, KeyError)

    def test_negative_tokens_rejected(self):
        with pytest.raises(ValueError):
            TokenUsage(-1, 10)
        with pytest.raises(ValueError):
            TokenUsage(10, -1)

    def test_cached_more_than_input_rejected(self):
        with pytest.raises(ValueError):
            TokenUsage(100, 10, cached_input_tokens=101)

    def test_negative_price_rejected(self):
        with pytest.raises(ValueError):
            ModelPrice(-1, 10)

    @pytest.mark.parametrize("multiplier", [0, -0.5, 1.5])
    def test_bad_batch_multiplier_rejected(self, multiplier):
        with pytest.raises(ValueError):
            ModelPrice(10, 10, batch_multiplier=multiplier)

    def test_calculator_keeps_a_copy_of_prices(self):
        prices = {"m": ModelPrice(1000, 2000)}
        calc = CostCalculator(prices)
        prices["m"] = ModelPrice(1, 1)
        assert calc.cost("m", 1000, 0) == pytest.approx(1.0)


@pytest.mark.unit
class TestConfigLoading:
    RAW = {
        "strong-default": {
            "input_per_mtok": 2700,
            "output_per_mtok": 5400,
            "cached_input_per_mtok": 1350,
            "batch_multiplier": 0.5,
        },
        "small-local": {"input_per_mtok": 135, "output_per_mtok": 270},
    }

    def test_builds_model_prices(self):
        prices = prices_from_dict(self.RAW)
        assert prices["strong-default"] == DEFAULT_PRICES["strong-default"]
        assert prices["small-local"].cached_input_per_mtok is None
        assert prices["small-local"].batch_multiplier == 1.0

    def test_calculator_works_with_loaded_prices(self):
        calc = CostCalculator(prices_from_dict(self.RAW))
        assert calc.cost("strong-default", 500, 120) == pytest.approx(1.998)

    @pytest.mark.parametrize("missing", ["input_per_mtok", "output_per_mtok"])
    def test_required_fields(self, missing):
        entry = {"input_per_mtok": 1, "output_per_mtok": 2}
        del entry[missing]
        with pytest.raises(ValueError, match="broken-model"):
            prices_from_dict({"broken-model": entry})

    def test_typo_in_key_is_an_error(self):
        with pytest.raises(ValueError):
            prices_from_dict({"m": {"imput_per_mtok": 1, "output_per_mtok": 2}})

    def test_default_model_of_router_has_a_price(self):
        assert DEFAULT_MODEL in DEFAULT_PRICES


@pytest.mark.integration
class TestRegistryFile:
    """Файл models.yaml появился в уроке 2.3: цены в нём должны совпадать с теми, что считает калькулятор."""

    def test_yaml_registry_matches_calculator(self):
        path = Path(__file__).resolve().parents[1] / "app" / "routing" / "models.yaml"
        if not path.exists():
            pytest.skip("app/routing/models.yaml появится в уроке 2.3")
        pytest.importorskip("yaml")
        from app.routing.registry import load_registry

        registry = load_registry(path)
        assert DEFAULT_MODEL in registry
        assert registry.prices() == DEFAULT_PRICES
        calc = CostCalculator(registry.prices())
        assert calc.cost(DEFAULT_MODEL, 500, 120) == pytest.approx(1.998)
