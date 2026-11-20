import copy
import datetime
from pathlib import Path

import pytest

from app.routing.cost import DEFAULT_PRICES, ModelPrice, UnknownModelError
from app.routing.cost_breakdown import CHARS_PER_TOKEN
from app.routing.registry import (
    DEFAULT_REGISTRY_PATH,
    LatencyParams,
    ModelRegistry,
    ModelSpec,
    RegistryError,
    load_registry,
    registry_from_dict,
)
from app.routing.router import DEFAULT_MODEL


def valid_raw() -> dict:
    """Реестр «Ладоги Ритейл» в виде словаря — то же, что должно лежать в models.yaml."""
    return copy.deepcopy(
        {
            "version": 1,
            "prices_as_of": "2026-11-01",
            "models": {
                "strong-default": {
                    "tier": "frontier",
                    "capability": 3,
                    "hosting": "foreign_cloud",
                    "data_residency": "foreign",
                    "personal_data_allowed": False,
                    "currency_exposure": "USD",
                    "context_window": 128000,
                    "max_output_tokens": 8192,
                    "chars_per_token": 2.4,
                    "max_concurrent": 8,
                    "price": {
                        "input_per_mtok": 2700,
                        "output_per_mtok": 5400,
                        "cached_input_per_mtok": 1350,
                        "batch_multiplier": 0.5,
                    },
                    "latency": {
                        "network_s": 0.25,
                        "queue_s": 0.3,
                        "ttft_base_s": 0.8,
                        "ttft_per_1k_input_s": 0.25,
                        "tokens_per_s": 80,
                    },
                },
                "mid-domestic": {
                    "tier": "mid",
                    "capability": 2,
                    "hosting": "domestic_cloud",
                    "data_residency": "russia",
                    "personal_data_allowed": True,
                    "context_window": 32000,
                    "max_output_tokens": 4096,
                    "chars_per_token": 3.8,
                    "max_concurrent": 10,
                    "price": {"input_per_mtok": 540, "output_per_mtok": 1080},
                    "latency": {
                        "network_s": 0.1,
                        "queue_s": 0.1,
                        "ttft_base_s": 0.4,
                        "ttft_per_1k_input_s": 0.1,
                        "tokens_per_s": 100,
                    },
                },
                "small-local": {
                    "tier": "small",
                    "capability": 1,
                    "hosting": "on_premises",
                    "data_residency": "russia",
                    "personal_data_allowed": True,
                    "context_window": 16000,
                    "max_output_tokens": 2048,
                    "chars_per_token": 2.8,
                    "max_concurrent": 16,
                    "price": {"input_per_mtok": 135, "output_per_mtok": 270},
                    "latency": {
                        "network_s": 0.03,
                        "queue_s": 0.05,
                        "ttft_base_s": 0.25,
                        "ttft_per_1k_input_s": 0.05,
                        "tokens_per_s": 150,
                    },
                },
            },
        }
    )


@pytest.fixture
def registry() -> ModelRegistry:
    return registry_from_dict(valid_raw())


@pytest.mark.unit
class TestBuildRegistry:
    def test_builds_models_in_file_order(self, registry):
        assert isinstance(registry, ModelRegistry)
        assert registry.names() == ["strong-default", "mid-domestic", "small-local"]
        assert len(registry) == 3
        assert [m.name for m in registry] == registry.names()
        assert registry.prices_as_of == "2026-11-01"

    def test_get_returns_spec(self, registry):
        spec = registry.get("mid-domestic")
        assert isinstance(spec, ModelSpec)
        assert spec.tier == "mid"
        assert spec.capability == 2
        assert spec.max_concurrent == 10
        assert spec.currency_exposure is None
        assert isinstance(spec.latency, LatencyParams)
        assert isinstance(spec.price, ModelPrice)

    def test_contains(self, registry):
        assert "small-local" in registry
        assert "no-such-model" not in registry

    def test_unknown_model(self, registry):
        with pytest.raises(UnknownModelError):
            registry.get("no-such-model")

    def test_date_object_is_stored_as_iso_string(self):
        raw = valid_raw()
        raw["prices_as_of"] = datetime.date(2026, 11, 1)
        assert registry_from_dict(raw).prices_as_of == "2026-11-01"

    def test_version_is_optional(self):
        raw = valid_raw()
        del raw["version"]
        assert len(registry_from_dict(raw)) == 3

    def test_registry_keeps_a_copy(self):
        source = {s.name: s for s in registry_from_dict(valid_raw())}
        reg = ModelRegistry(source, "2026-11-01")
        source.clear()
        assert len(reg) == 3


@pytest.mark.unit
class TestCompatibilityWithCost:
    """Реестр — единый источник цен и символов на токен для cost.py и cost_breakdown.py."""

    def test_prices_equal_default_prices(self, registry):
        assert registry.prices() == DEFAULT_PRICES

    def test_prices_returns_new_dict_each_time(self, registry):
        prices = registry.prices()
        prices.clear()
        assert len(registry.prices()) == 3

    def test_chars_per_token_equal_cost_breakdown_table(self, registry):
        assert registry.chars_per_token() == CHARS_PER_TOKEN

    def test_default_model_is_registered(self, registry):
        assert DEFAULT_MODEL in registry


@pytest.mark.unit
class TestLatencyAndTokens:
    @pytest.mark.parametrize(
        "model, expected",
        [
            ("strong-default", 2.975),  # 0,25 + 0,3 + (0,8 + 0,25 * 0,5) + 120 / 80
            ("mid-domestic", 1.85),     # 0,1 + 0,1 + (0,4 + 0,1 * 0,5) + 120 / 100
            ("small-local", 1.155),     # 0,03 + 0,05 + (0,25 + 0,05 * 0,5) + 120 / 150
        ],
    )
    def test_simple_request_latency(self, registry, model, expected):
        assert registry.get(model).latency.expected_seconds(500, 120) == pytest.approx(expected)

    def test_latency_grows_with_input_and_output(self, registry):
        lat = registry.get("strong-default").latency
        assert lat.expected_seconds(2200, 800) > lat.expected_seconds(500, 120)

    @pytest.mark.parametrize(
        "model, chars, expected",
        [
            ("strong-default", 1200, 500),
            ("mid-domestic", 1200, 316),   # 315,8 -> вверх
            ("small-local", 1200, 429),    # 428,6 -> вверх
        ],
    )
    def test_estimate_tokens_rounds_up(self, registry, model, chars, expected):
        assert registry.get(model).estimate_tokens(chars) == expected

    def test_estimate_tokens_edges(self, registry):
        spec = registry.get("mid-domestic")
        assert spec.estimate_tokens(0) == 0
        assert spec.estimate_tokens(1) == 1
        with pytest.raises(ValueError):
            spec.estimate_tokens(-1)

    def test_same_text_costs_more_tokens_on_foreign_tokenizer(self, registry):
        text_chars = 5000
        foreign = registry.get("strong-default").estimate_tokens(text_chars)
        domestic = registry.get("mid-domestic").estimate_tokens(text_chars)
        assert foreign / domestic == pytest.approx(3.8 / 2.4, rel=0.01)

    def test_fits_context_and_output_limit(self, registry):
        small = registry.get("small-local")
        assert small.fits(2200, 800)
        assert small.fits(14000, 2000)
        assert not small.fits(15000, 2000)   # вход + выход больше окна 16 000
        assert not small.fits(1000, 3000)    # выход больше max_output_tokens 2 048
        assert registry.get("strong-default").fits(100000, 8000)


@pytest.mark.unit
class TestCandidates:
    def test_all_models_weakest_first(self, registry):
        names = [m.name for m in registry.candidates()]
        assert names == ["small-local", "mid-domestic", "strong-default"]

    def test_min_capability(self, registry):
        assert [m.name for m in registry.candidates(min_capability=2)] == ["mid-domestic", "strong-default"]
        assert [m.name for m in registry.candidates(min_capability=3)] == ["strong-default"]

    def test_personal_data_excludes_foreign_model(self, registry):
        names = [m.name for m in registry.candidates(personal_data=True)]
        assert "strong-default" not in names
        assert names == ["small-local", "mid-domestic"]

    def test_complex_request_with_personal_data_has_no_candidate(self, registry):
        assert registry.candidates(min_capability=3, personal_data=True) == []

    def test_context_limit_filters(self, registry):
        names = [m.name for m in registry.candidates(input_tokens=20000, output_tokens=1000)]
        assert names == ["mid-domestic", "strong-default"]
        assert [m.name for m in registry.candidates(input_tokens=60000)] == ["strong-default"]

    def test_order_is_capability_then_price_then_name(self):
        raw = valid_raw()
        twin = copy.deepcopy(raw["models"]["mid-domestic"])
        twin["price"] = {"input_per_mtok": 300, "output_per_mtok": 600}
        raw["models"]["mid-cheap"] = twin
        twin2 = copy.deepcopy(twin)
        raw["models"]["mid-aaa"] = twin2
        names = [m.name for m in registry_from_dict(raw).candidates(min_capability=2)]
        assert names == ["mid-aaa", "mid-cheap", "mid-domestic", "strong-default"]


@pytest.mark.unit
class TestValidation:
    def _break(self, mutate) -> dict:
        raw = valid_raw()
        mutate(raw)
        return raw

    @pytest.mark.parametrize(
        "field",
        [
            "tier", "capability", "hosting", "data_residency", "personal_data_allowed",
            "context_window", "max_output_tokens", "chars_per_token", "max_concurrent",
            "price", "latency",
        ],
    )
    def test_required_fields(self, field):
        raw = self._break(lambda r: r["models"]["mid-domestic"].pop(field))
        with pytest.raises(RegistryError, match="mid-domestic"):
            registry_from_dict(raw)

    def test_unknown_model_key_is_error(self):
        raw = self._break(lambda r: r["models"]["mid-domestic"].update({"contex_window": 1}))
        with pytest.raises(RegistryError, match="mid-domestic"):
            registry_from_dict(raw)

    def test_typo_in_price_key_is_error_with_model_name(self):
        raw = self._break(
            lambda r: r["models"]["small-local"].update(
                {"price": {"imput_per_mtok": 135, "output_per_mtok": 270}}
            )
        )
        with pytest.raises(RegistryError, match="small-local"):
            registry_from_dict(raw)

    def test_unknown_or_missing_latency_key(self):
        raw = self._break(lambda r: r["models"]["mid-domestic"]["latency"].pop("queue_s"))
        with pytest.raises(RegistryError, match="mid-domestic"):
            registry_from_dict(raw)
        raw = self._break(lambda r: r["models"]["mid-domestic"]["latency"].update({"ttft": 1}))
        with pytest.raises(RegistryError, match="mid-domestic"):
            registry_from_dict(raw)

    @pytest.mark.parametrize("field, value", [
        ("tier", "huge"),
        ("hosting", "cloud"),
        ("data_residency", "eu"),
        ("capability", 0),
        ("capability", 4),
        ("capability", 2.5),
        ("capability", True),
        ("context_window", 0),
        ("context_window", -1),
        ("max_output_tokens", 0),
        ("chars_per_token", 0),
        ("chars_per_token", -2.4),
        ("max_concurrent", 0),
        ("personal_data_allowed", "yes"),
        ("personal_data_allowed", 1),
    ])
    def test_bad_values(self, field, value):
        raw = self._break(lambda r: r["models"]["mid-domestic"].update({field: value}))
        with pytest.raises(RegistryError, match="mid-domestic"):
            registry_from_dict(raw)

    def test_max_output_cannot_exceed_context(self):
        raw = self._break(lambda r: r["models"]["small-local"].update({"max_output_tokens": 20000}))
        with pytest.raises(RegistryError, match="small-local"):
            registry_from_dict(raw)

    @pytest.mark.parametrize("key, value", [
        ("network_s", -0.1), ("queue_s", -1), ("ttft_base_s", -0.4),
        ("ttft_per_1k_input_s", -0.1), ("tokens_per_s", 0), ("tokens_per_s", -5),
    ])
    def test_bad_latency_values(self, key, value):
        raw = self._break(lambda r: r["models"]["mid-domestic"]["latency"].update({key: value}))
        with pytest.raises(RegistryError, match="mid-domestic"):
            registry_from_dict(raw)

    def test_personal_data_not_allowed_for_foreign_processing(self):
        """152-ФЗ: модель, обрабатывающая данные за рубежом, не может иметь флаг personal_data_allowed."""
        raw = self._break(lambda r: r["models"]["strong-default"].update({"personal_data_allowed": True}))
        with pytest.raises(RegistryError, match="strong-default"):
            registry_from_dict(raw)

    def test_on_premises_must_be_in_russia(self):
        raw = self._break(lambda r: r["models"]["small-local"].update({"data_residency": "foreign",
                                                                       "personal_data_allowed": False}))
        with pytest.raises(RegistryError, match="small-local"):
            registry_from_dict(raw)

    def test_currency_exposure_only_for_foreign(self):
        raw = self._break(lambda r: r["models"]["mid-domestic"].update({"currency_exposure": "USD"}))
        with pytest.raises(RegistryError, match="mid-domestic"):
            registry_from_dict(raw)

    def test_price_errors_are_wrapped(self):
        raw = self._break(lambda r: r["models"]["mid-domestic"]["price"].update({"input_per_mtok": -1}))
        with pytest.raises(RegistryError, match="mid-domestic"):
            registry_from_dict(raw)

    def test_prices_as_of_required(self):
        raw = self._break(lambda r: r.pop("prices_as_of"))
        with pytest.raises(RegistryError, match="prices_as_of"):
            registry_from_dict(raw)

    def test_prices_as_of_must_be_a_date_string(self):
        raw = self._break(lambda r: r.update({"prices_as_of": 20261101}))
        with pytest.raises(RegistryError):
            registry_from_dict(raw)

    @pytest.mark.parametrize("models", [None, {}, [], "x"])
    def test_models_must_be_non_empty_mapping(self, models):
        raw = self._break(lambda r: r.update({"models": models}))
        with pytest.raises(RegistryError):
            registry_from_dict(raw)

    def test_unknown_top_level_key(self):
        raw = self._break(lambda r: r.update({"modles": {}}))
        with pytest.raises(RegistryError):
            registry_from_dict(raw)

    def test_model_entry_must_be_mapping(self):
        raw = self._break(lambda r: r["models"].update({"broken": "oops"}))
        with pytest.raises(RegistryError, match="broken"):
            registry_from_dict(raw)

    def test_registry_error_is_value_error(self):
        assert issubclass(RegistryError, ValueError)


@pytest.mark.unit
class TestLoadRegistry:
    def test_loads_yaml_file_with_russian_comments(self, tmp_path):
        yaml = pytest.importorskip("yaml")
        path = tmp_path / "models.yaml"
        text = "# Реестр моделей «Навигатора»\n" + yaml.safe_dump(valid_raw(), allow_unicode=True, sort_keys=False)
        path.write_text(text, encoding="utf-8")
        reg = load_registry(path)
        assert reg.names() == ["strong-default", "mid-domestic", "small-local"]

    def test_accepts_str_path(self, tmp_path):
        yaml = pytest.importorskip("yaml")
        path = tmp_path / "models.yaml"
        path.write_text(yaml.safe_dump(valid_raw(), sort_keys=False), encoding="utf-8")
        assert len(load_registry(str(path))) == 3

    def test_empty_file(self, tmp_path):
        pytest.importorskip("yaml")
        path = tmp_path / "models.yaml"
        path.write_text("", encoding="utf-8")
        with pytest.raises(RegistryError):
            load_registry(path)

    def test_top_level_list(self, tmp_path):
        pytest.importorskip("yaml")
        path = tmp_path / "models.yaml"
        path.write_text("- a\n- b\n", encoding="utf-8")
        with pytest.raises(RegistryError):
            load_registry(path)

    def test_unquoted_date_in_yaml(self, tmp_path):
        yaml = pytest.importorskip("yaml")
        text = yaml.safe_dump(valid_raw(), sort_keys=False).replace("'2026-11-01'", "2026-11-01")
        assert "'2026-11-01'" not in text
        path = tmp_path / "models.yaml"
        path.write_text(text, encoding="utf-8")
        assert load_registry(path).prices_as_of == "2026-11-01"


@pytest.mark.unit
class TestShippedRegistryFile:
    """Реальный app/routing/models.yaml: его заполняете вы. Числа — из уроков 1.3, 1.4, 2.1 и 2.3."""

    @pytest.fixture
    def shipped(self) -> ModelRegistry:
        pytest.importorskip("yaml")
        return load_registry(DEFAULT_REGISTRY_PATH)

    def test_path_points_to_file_next_to_module(self):
        assert DEFAULT_REGISTRY_PATH == Path(__file__).resolve().parents[1] / "app" / "routing" / "models.yaml"

    def test_has_three_navigator_models(self, shipped):
        assert shipped.names() == ["strong-default", "mid-domestic", "small-local"]

    def test_prices_match_cost_py(self, shipped):
        assert shipped.prices() == DEFAULT_PRICES

    def test_chars_per_token_match_cost_breakdown(self, shipped):
        assert shipped.chars_per_token() == CHARS_PER_TOKEN

    def test_quotas(self, shipped):
        assert {m.name: m.max_concurrent for m in shipped} == {
            "strong-default": 8, "mid-domestic": 10, "small-local": 16,
        }

    def test_latency_params_from_lesson_1_3(self, shipped):
        assert shipped.get("strong-default").latency == LatencyParams(0.25, 0.3, 0.8, 0.25, 80)
        assert shipped.get("mid-domestic").latency == LatencyParams(0.1, 0.1, 0.4, 0.1, 100)
        assert shipped.get("small-local").latency == LatencyParams(0.03, 0.05, 0.25, 0.05, 150)

    def test_context_limits_and_capability(self, shipped):
        got = {m.name: (m.tier, m.capability, m.context_window, m.max_output_tokens) for m in shipped}
        assert got == {
            "strong-default": ("frontier", 3, 128000, 8192),
            "mid-domestic": ("mid", 2, 32000, 4096),
            "small-local": ("small", 1, 16000, 2048),
        }

    def test_data_policy(self, shipped):
        got = {m.name: (m.hosting, m.data_residency, m.personal_data_allowed) for m in shipped}
        assert got == {
            "strong-default": ("foreign_cloud", "foreign", False),
            "mid-domestic": ("domestic_cloud", "russia", True),
            "small-local": ("on_premises", "russia", True),
        }

    def test_currency_risk_only_for_foreign_model(self, shipped):
        assert shipped.get("strong-default").currency_exposure == "USD"
        assert shipped.get("mid-domestic").currency_exposure is None
        assert shipped.get("small-local").currency_exposure is None

    def test_prices_have_a_date(self, shipped):
        assert shipped.prices_as_of == "2026-11-01"

    def test_default_model_of_router_is_in_registry(self, shipped):
        assert DEFAULT_MODEL in shipped


@pytest.mark.integration
class TestRegistryWithServices:
    """Сверка с настоящими лимитами провайдеров делается вручную: тест пропущен по умолчанию."""

    def test_limits_match_provider_console(self):
        pytest.skip("Требует доступа к кабинетам провайдеров — выполните сверку вручную")
