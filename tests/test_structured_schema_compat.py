from __future__ import annotations

import copy
from dataclasses import replace

import pytest

from app.routing.cost import ModelPrice
from app.routing.registry import LatencyParams, ModelSpec
from app.structured.schema_compat import (
    DEFAULT_PROFILES,
    GRAMMAR_ENGINE_PROFILE,
    STRICT_API_PROFILE,
    CompatProfile,
    CompatReport,
    Issue,
    Severity,
    check_against_profiles,
    check_schema_compat,
    profile_from_dict,
    select_compatible_models,
)


def clean_schema() -> dict:
    """Схема реквизитов счёта, которая проходит оба профиля без замечаний."""
    return {
        "type": "object",
        "properties": {
            "number": {"type": "string"},
            "amount": {"type": "number"},
            "vat": {"type": ["number", "null"]},
            "status": {"type": "string", "enum": ["draft", "paid", "cancelled"]},
        },
        "required": ["number", "amount", "vat", "status"],
        "additionalProperties": False,
    }


def codes_at(report: CompatReport, path: str) -> set[str]:
    return {i.code for i in report.issues if i.path == path}


# ---------------------------------------------------------------- профили


@pytest.mark.unit
class TestProfiles:
    def test_default_profiles_registry(self):
        assert set(DEFAULT_PROFILES) == {"strict_api", "grammar_engine"}
        assert DEFAULT_PROFILES["strict_api"] is STRICT_API_PROFILE

    def test_profile_from_dict_minimal(self):
        p = profile_from_dict({"name": "my", "unsupported_keywords": ["pattern", "format"], "max_depth": 4})
        assert p.name == "my"
        assert p.unsupported_keywords == frozenset({"pattern", "format"})
        assert p.max_depth == 4
        assert p.require_closed_objects is False

    def test_profile_from_dict_with_base(self):
        p = profile_from_dict({"name": "strict_no_depth", "max_depth": None}, base=STRICT_API_PROFILE)
        assert p.max_depth is None
        assert p.require_closed_objects is True
        assert p.unsupported_keywords == STRICT_API_PROFILE.unsupported_keywords

    def test_profile_from_dict_unknown_key(self):
        with pytest.raises(ValueError, match="typo_key"):
            profile_from_dict({"name": "x", "typo_key": 1})

    @pytest.mark.parametrize(
        "raw",
        [
            {},
            {"name": ""},
            {"name": "x", "max_depth": 0},
            {"name": "x", "max_properties": -3},
            {"name": "x", "require_closed_objects": "yes"},
        ],
    )
    def test_profile_from_dict_invalid(self, raw):
        with pytest.raises(ValueError):
            profile_from_dict(raw)


# ---------------------------------------------------------------- отчёт


@pytest.mark.unit
class TestReport:
    def test_properties(self):
        e = Issue("$", "root_not_object", Severity.ERROR, "корень не объект", "оберните массив в объект")
        w = Issue("$.properties.a", "ignored_keyword", Severity.WARNING, "minimum игнорируется")
        report = CompatReport("p", (e, w))
        assert report.errors == (e,)
        assert report.warnings == (w,)
        assert report.compatible is False
        assert report.codes() == {"root_not_object", "ignored_keyword"}

    def test_warnings_do_not_break_compatibility(self):
        w = Issue("$", "ignored_keyword", Severity.WARNING, "m")
        assert CompatReport("p", (w,)).compatible is True

    def test_format_compatible(self):
        assert CompatReport("grammar_engine").format() == "Профиль grammar_engine: совместима"

    def test_format_incompatible(self):
        e = Issue("$.properties.a", "unsupported_keyword", Severity.ERROR, "ключевое слово pattern", "уберите pattern")
        w = Issue("$", "ignored_keyword", Severity.WARNING, "format игнорируется")
        lines = CompatReport("strict_api", (e, w)).format().split("\n")
        assert lines[0] == "Профиль strict_api: несовместима (ошибок: 1, предупреждений: 1)"
        assert lines[1] == "[ERROR] $.properties.a: ключевое слово pattern -> уберите pattern"
        assert lines[2] == "[WARNING] $: format игнорируется"

    def test_format_compatible_with_warnings(self):
        w = Issue("$", "ignored_keyword", Severity.WARNING, "m")
        first = CompatReport("p", (w,)).format().split("\n")[0]
        assert first == "Профиль p: совместима (предупреждений: 1)"


# ---------------------------------------------------------------- основная проверка


@pytest.mark.unit
class TestCheckSchemaCompat:
    def test_clean_schema_passes_both_profiles(self):
        for profile in DEFAULT_PROFILES.values():
            report = check_schema_compat(clean_schema(), profile)
            assert report.compatible, report.format()
            assert report.issues == ()

    def test_not_a_mapping(self):
        with pytest.raises(TypeError):
            check_schema_compat(["not", "a", "schema"], STRICT_API_PROFILE)  # type: ignore[arg-type]

    def test_schema_not_mutated(self):
        schema = clean_schema()
        schema["properties"]["amount"]["minimum"] = 0
        before = copy.deepcopy(schema)
        check_schema_compat(schema, STRICT_API_PROFILE)
        assert schema == before

    def test_report_carries_profile_name(self):
        assert check_schema_compat(clean_schema(), GRAMMAR_ENGINE_PROFILE).profile == "grammar_engine"

    def test_root_not_object(self):
        schema = {"type": "array", "items": {"type": "string"}}
        report = check_schema_compat(schema, STRICT_API_PROFILE)
        assert "root_not_object" in codes_at(report, "$")
        assert check_schema_compat(schema, GRAMMAR_ENGINE_PROFILE).compatible

    def test_unsupported_keyword_in_nested_property(self):
        schema = clean_schema()
        schema["properties"]["number"]["pattern"] = "^\\d+$"
        report = check_schema_compat(schema, STRICT_API_PROFILE)
        assert report.compatible is False
        assert "unsupported_keyword" in codes_at(report, "$.properties.number")
        issue = next(i for i in report.issues if i.code == "unsupported_keyword")
        assert "pattern" in issue.message
        assert issue.severity is Severity.ERROR

    def test_same_keyword_is_fine_for_other_profile(self):
        schema = clean_schema()
        schema["properties"]["number"]["pattern"] = "^\\d+$"
        assert check_schema_compat(schema, GRAMMAR_ENGINE_PROFILE).issues == ()

    def test_ignored_keyword_is_warning_not_error(self):
        schema = clean_schema()
        schema["properties"]["amount"]["minimum"] = 0
        report = check_schema_compat(schema, GRAMMAR_ENGINE_PROFILE)
        assert report.compatible is True
        assert [i.code for i in report.warnings] == ["ignored_keyword"]
        assert report.warnings[0].path == "$.properties.amount"
        assert "minimum" in report.warnings[0].message

    def test_property_named_like_keyword_is_not_flagged(self):
        schema = clean_schema()
        schema["properties"]["pattern"] = {"type": "string"}
        schema["properties"]["format"] = {"type": "string"}
        schema["required"] += ["pattern", "format"]
        report = check_schema_compat(schema, STRICT_API_PROFILE)
        assert report.issues == ()

    def test_open_object_and_optional_property(self):
        schema = {
            "type": "object",
            "properties": {"number": {"type": "string"}, "vat": {"type": "number"}},
            "required": ["number"],
        }
        report = check_schema_compat(schema, STRICT_API_PROFILE)
        assert "open_object" in codes_at(report, "$")
        assert codes_at(report, "$.properties.vat") == {"optional_property"}
        assert codes_at(report, "$.properties.number") == set()

    def test_nested_open_object_in_array_items(self):
        schema = {
            "type": "object",
            "properties": {
                "lines": {
                    "type": "array",
                    "items": {"type": "object", "properties": {"sku": {"type": "string"}}, "required": ["sku"]},
                }
            },
            "required": ["lines"],
            "additionalProperties": False,
        }
        report = check_schema_compat(schema, STRICT_API_PROFILE)
        assert codes_at(report, "$.properties.lines.items") == {"open_object"}

    def test_combinators_are_traversed(self):
        schema = clean_schema()
        schema["properties"]["party"] = {
            "anyOf": [{"type": "string", "format": "email"}, {"type": "null"}],
        }
        schema["required"].append("party")
        report = check_schema_compat(schema, STRICT_API_PROFILE)
        assert codes_at(report, "$.properties.party.anyOf[0]") == {"unsupported_keyword"}

    def test_enum_too_large(self):
        profile = replace(GRAMMAR_ENGINE_PROFILE, name="small_enum", max_enum_values=3)
        schema = clean_schema()
        schema["properties"]["status"]["enum"] = ["a", "b", "c", "d"]
        report = check_schema_compat(schema, profile)
        assert codes_at(report, "$.properties.status") == {"enum_too_large"}

    def test_too_many_properties(self):
        profile = replace(GRAMMAR_ENGINE_PROFILE, name="tiny", max_properties=3)
        report = check_schema_compat(clean_schema(), profile)  # 4 свойства
        assert codes_at(report, "$") == {"too_many_properties"}

    def test_max_depth_reported_once(self):
        profile = replace(GRAMMAR_ENGINE_PROFILE, name="shallow", max_depth=2)
        schema = {
            "type": "object",
            "properties": {
                "a": {"type": "object", "properties": {"b": {"type": "object", "properties": {"c": {"type": "string"}}}}},
                "x": {"type": "object", "properties": {"y": {"type": "object", "properties": {"z": {"type": "string"}}}}},
            },
        }
        report = check_schema_compat(schema, profile)
        depth_issues = [i for i in report.issues if i.code == "max_depth"]
        assert len(depth_issues) == 1
        assert depth_issues[0].path == "$.properties.a.properties.b"

    def test_depth_exactly_at_limit_is_ok(self):
        profile = replace(GRAMMAR_ENGINE_PROFILE, name="d2", max_depth=2)
        schema = {"type": "object", "properties": {"a": {"type": "string"}}}
        assert check_schema_compat(schema, profile).compatible


@pytest.mark.unit
class TestRefs:
    def schema_with_ref(self) -> dict:
        return {
            "type": "object",
            "properties": {"seller": {"$ref": "#/$defs/Party"}, "buyer": {"$ref": "#/$defs/Party"}},
            "required": ["seller", "buyer"],
            "additionalProperties": False,
            "$defs": {
                "Party": {
                    "type": "object",
                    "properties": {"inn": {"type": "string", "pattern": "^\\d{10}$"}},
                    "required": ["inn"],
                    "additionalProperties": False,
                },
                "Unused": {"type": "string", "format": "uuid"},
            },
        }

    def test_target_checked_once_at_canonical_path(self):
        report = check_schema_compat(self.schema_with_ref(), STRICT_API_PROFILE)
        flagged = [i for i in report.issues if i.code == "unsupported_keyword"]
        assert [i.path for i in flagged] == ["$.$defs.Party.properties.inn"]

    def test_unused_defs_not_checked(self):
        report = check_schema_compat(self.schema_with_ref(), STRICT_API_PROFILE)
        assert not any("Unused" in i.path for i in report.issues)

    def test_refs_forbidden(self):
        profile = replace(GRAMMAR_ENGINE_PROFILE, name="no_refs", allow_refs=False)
        report = check_schema_compat(self.schema_with_ref(), profile)
        assert codes_at(report, "$.properties.seller") == {"ref_not_allowed"}
        assert codes_at(report, "$.properties.buyer") == {"ref_not_allowed"}

    def test_unresolved_ref(self):
        schema = {"type": "object", "properties": {"x": {"$ref": "#/$defs/Missing"}}}
        assert codes_at(check_schema_compat(schema, GRAMMAR_ENGINE_PROFILE), "$.properties.x") == {"unresolved_ref"}
        schema = {"type": "object", "properties": {"x": {"$ref": "https://example.com/schema.json"}}}
        assert codes_at(check_schema_compat(schema, GRAMMAR_ENGINE_PROFILE), "$.properties.x") == {"unresolved_ref"}

    def test_definitions_keyword_supported(self):
        schema = {
            "type": "object",
            "properties": {"x": {"$ref": "#/definitions/T"}},
            "definitions": {"T": {"type": "string", "minimum": 1}},
        }
        report = check_schema_compat(schema, GRAMMAR_ENGINE_PROFILE)
        assert codes_at(report, "$.definitions.T") == {"ignored_keyword"}

    def test_recursive_ref_forbidden(self):
        schema = {
            "type": "object",
            "properties": {"tree": {"$ref": "#/$defs/Node"}},
            "$defs": {
                "Node": {
                    "type": "object",
                    "properties": {"child": {"$ref": "#/$defs/Node"}},
                }
            },
        }
        report = check_schema_compat(schema, GRAMMAR_ENGINE_PROFILE)  # allow_recursion=False
        assert "recursive_ref" in report.codes()
        assert report.compatible is False

    def test_recursive_ref_allowed_terminates(self):
        schema = {
            "type": "object",
            "properties": {"tree": {"$ref": "#/$defs/Node"}},
            "$defs": {"Node": {"type": "object", "properties": {"child": {"$ref": "#/$defs/Node"}}}},
        }
        profile = replace(GRAMMAR_ENGINE_PROFILE, name="rec_ok", allow_recursion=True)
        assert check_schema_compat(schema, profile).compatible


# ---------------------------------------------------------------- несколько профилей


@pytest.mark.unit
class TestCheckAgainstProfiles:
    def test_default_profiles(self):
        schema = clean_schema()
        schema["properties"]["amount"]["minimum"] = 0
        reports = check_against_profiles(schema)
        assert list(reports) == ["strict_api", "grammar_engine"]
        assert reports["strict_api"].compatible is False
        assert reports["grammar_engine"].compatible is True

    def test_custom_profiles_as_list_and_dict(self):
        p1 = CompatProfile(name="a")
        p2 = CompatProfile(name="b", unsupported_keywords=frozenset({"type"}))
        assert list(check_against_profiles(clean_schema(), [p1, p2])) == ["a", "b"]
        reports = check_against_profiles(clean_schema(), {"x": p1, "y": p2})
        assert reports["x"].compatible and not reports["y"].compatible


# ---------------------------------------------------------------- связь с реестром курса 5


def make_spec(name: str, *, personal_data_allowed: bool, hosting: str, capability: int = 2) -> ModelSpec:
    return ModelSpec(
        name=name,
        tier="mid",
        capability=capability,
        hosting=hosting,
        data_residency="russia" if hosting != "foreign_cloud" else "foreign",
        personal_data_allowed=personal_data_allowed,
        context_window=32000,
        max_output_tokens=4096,
        chars_per_token=2.4,
        price=ModelPrice(input_per_mtok=100, output_per_mtok=200),
        latency=LatencyParams(0.1, 0.1, 0.5, 0.1, 50),
        max_concurrent=4,
    )


class FakeRegistry:
    """Подменяет ModelRegistry.candidates: фильтр по personal_data и capability, порядок фиксирован."""

    def __init__(self, specs: list[ModelSpec]) -> None:
        self.specs = specs
        self.calls: list[dict] = []

    def candidates(self, *, min_capability=1, personal_data=False, input_tokens=0, output_tokens=0):
        self.calls.append({"min_capability": min_capability, "personal_data": personal_data})
        return [
            s
            for s in self.specs
            if s.capability >= min_capability and (s.personal_data_allowed or not personal_data)
        ]


@pytest.mark.unit
class TestSelectCompatibleModels:
    def registry(self) -> FakeRegistry:
        return FakeRegistry(
            [
                make_spec("local-grammar", personal_data_allowed=True, hosting="on_premises"),
                make_spec("cloud-strict", personal_data_allowed=False, hosting="foreign_cloud"),
                make_spec("domestic-strict", personal_data_allowed=True, hosting="domestic_cloud"),
                make_spec("no-profile", personal_data_allowed=True, hosting="on_premises"),
            ]
        )

    def profiles(self) -> dict:
        return {
            "local-grammar": GRAMMAR_ENGINE_PROFILE,
            "cloud-strict": STRICT_API_PROFILE,
            "domestic-strict": STRICT_API_PROFILE,
        }

    def test_schema_with_pattern_excludes_strict_models(self):
        schema = clean_schema()
        schema["properties"]["number"]["pattern"] = "^\\d+$"
        names = [m.name for m in select_compatible_models(schema, self.registry(), self.profiles())]
        assert names == ["local-grammar"]

    def test_clean_schema_all_profiled_models_in_registry_order(self):
        names = [m.name for m in select_compatible_models(clean_schema(), self.registry(), self.profiles())]
        assert names == ["local-grammar", "cloud-strict", "domestic-strict"]

    def test_personal_data_filter_comes_from_registry(self):
        reg = self.registry()
        names = [m.name for m in select_compatible_models(clean_schema(), reg, self.profiles(), personal_data=True)]
        assert names == ["local-grammar", "domestic-strict"]
        assert reg.calls[0]["personal_data"] is True

    def test_min_capability_is_forwarded(self):
        reg = self.registry()
        select_compatible_models(clean_schema(), reg, self.profiles(), min_capability=3)
        assert reg.calls[0]["min_capability"] == 3

    def test_no_compatible_models_returns_empty_list(self):
        schema = {"type": "array", "items": {"type": "string"}}
        profiles = {"cloud-strict": STRICT_API_PROFILE}
        assert select_compatible_models(schema, self.registry(), profiles) == []


# ---------------------------------------------------------------- интеграция


@pytest.mark.integration
class TestWithRealEngines:
    """Нужны локальный сервер (vLLM / llama.cpp) и модель. Запуск вручную: pytest -m integration"""

    def test_schema_accepted_by_local_engine(self):
        pytest.skip("Requires a running local inference server — run manually")
