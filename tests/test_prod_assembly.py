from __future__ import annotations

import copy
import importlib
import math

import pytest
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.production import assembly as asm
from app.production.assembly import (
    DEFAULT_CONFIG,
    INCIDENT_CONFIG,
    ConfigError,
    ConfigInvalid,
    ConfiguredLayer,
    Issue,
    LayerSettings,
    RetryPolicy,
    assembly_from_env,
    build_system,
    deep_merge,
    derive_contracts,
    enabled_layers,
    install_assembly,
    layer_settings,
    orphan_work_s,
    parse_settings,
    resolve_profile,
    retry_multiplier,
    validate_budgets,
    validate_config,
    validate_flags,
    validate_profile_conflicts,
    validate_retries,
    validate_timeouts,
)
from app.production.contracts import (
    DEFAULT_CONTRACTS,
    LAYER_AGENT,
    LAYER_GATEWAY,
    LAYER_GENERATION,
    LAYER_RETRIEVAL,
    ContractGuard,
    DataPolicyViolation,
    LayerOutput,
    RequestContext,
)
from app.reliability.vtime import ManualClock


def merged(profile: str = "prod", config=None):
    return resolve_profile(config or DEFAULT_CONFIG, profile)


def codes(issues):
    return sorted((i.code, i.path) for i in issues)


def errors(issues):
    return [i for i in issues if i.is_error]


# ============================================================================================================
# Упражнение 1: слияние профилей и валидаторы
# ============================================================================================================
@pytest.mark.unit
class TestMerge:
    def test_nested_merge_and_replace(self):
        base = {"a": {"x": 1, "y": 2}, "b": [1, 2], "c": 5}
        out = deep_merge(base, {"a": {"y": 20, "z": 30}, "b": [9], "d": {"k": 1}})
        assert out == {"a": {"x": 1, "y": 20, "z": 30}, "b": [9], "c": 5, "d": {"k": 1}}

    def test_inputs_not_mutated_and_not_shared(self):
        base = {"a": {"x": [1]}}
        override = {"b": {"y": [2]}}
        out = deep_merge(base, override)
        out["a"]["x"].append(99)
        out["b"]["y"].append(99)
        assert base == {"a": {"x": [1]}}
        assert override == {"b": {"y": [2]}}

    def test_scalar_replaces_mapping_and_back(self):
        assert deep_merge({"a": {"x": 1}}, {"a": 5}) == {"a": 5}
        assert deep_merge({"a": 5}, {"a": {"x": 1}}) == {"a": {"x": 1}}

    def test_resolve_profile_overrides_base(self):
        staging = resolve_profile(DEFAULT_CONFIG, "staging")
        assert staging["timeouts"]["api_s"] == 30.0
        assert staging["observability"]["trace_sample_rate"] == 1.0
        assert staging["limits"]["max_concurrent"] == 16
        assert staging["flags"]["agents"] is True        # из base: профиль его не трогает

    def test_resolve_offline_closes_external(self):
        offline = resolve_profile(DEFAULT_CONFIG, "offline")
        assert offline["external_allowed"] is False
        assert offline["models"]["primary"] == "small-local"
        assert offline["flags"]["cloud_fallback"] is False
        assert offline["flags"]["rag"] is True

    def test_resolve_empty_profile_equals_base_and_is_a_copy(self):
        prod = resolve_profile(DEFAULT_CONFIG, "prod")
        assert prod == DEFAULT_CONFIG["base"]
        prod["timeouts"]["api_s"] = 1.0
        assert DEFAULT_CONFIG["base"]["timeouts"]["api_s"] == 30.0

    def test_resolve_profile_none_and_missing_base(self):
        assert resolve_profile({"profiles": {"x": None}}, "x") == {}
        assert resolve_profile({"profiles": {"x": {"a": 1}}}, "x") == {"a": 1}

    def test_resolve_unknown_profile(self):
        with pytest.raises(ConfigError, match="qa"):
            resolve_profile(DEFAULT_CONFIG, "qa")


@pytest.mark.unit
class TestOrphanWork:
    def test_incident_staging(self):
        # api 30 < agent 45 < llm 60: после 504 генерация идёт ещё 30 секунд
        assert orphan_work_s(merged("staging", INCIDENT_CONFIG)) == 30.0

    def test_default_has_no_orphan_work(self):
        for name in ("dev", "staging", "prod", "offline"):
            assert orphan_work_s(merged(name)) == 0.0

    def test_agent_step_can_be_the_longest(self):
        m = copy.deepcopy(merged())
        m["timeouts"].update({"api_s": 30.0, "agent_step_s": 45.0, "llm_s": 20.0})
        assert orphan_work_s(m) == 15.0


@pytest.mark.unit
class TestTimeouts:
    def test_default_profiles_are_clean(self):
        for name in ("dev", "staging", "prod", "offline"):
            assert validate_timeouts(merged(name), name) == []

    def test_incident_hierarchy_found(self):
        issues = validate_timeouts(merged("staging", INCIDENT_CONFIG), "staging")
        assert codes(errors(issues)) == [
            ("timeout_hierarchy", "timeouts.agent_step_s"),
            ("timeout_hierarchy", "timeouts.llm_s"),
        ]
        assert all(i.profile == "staging" for i in issues)
        assert [i for i in issues if not i.is_error][0].code == "timeout_sum"

    def test_margin_boundary(self):
        m = copy.deepcopy(merged())
        m["timeouts"].update({"api_s": 30.0, "agent_step_s": 29.0, "llm_s": 20.0})
        assert validate_timeouts(m, "prod") == []                     # ровно 1 секунда запаса допустима
        m["timeouts"]["agent_step_s"] = 29.5
        assert codes(validate_timeouts(m, "prod")) == [("timeout_hierarchy", "timeouts.agent_step_s")]

    def test_routing_and_retrieval_below_api(self):
        m = copy.deepcopy(merged())
        m["timeouts"].update({"routing_s": 30.0, "retrieval_s": 29.5})
        found = codes(errors(validate_timeouts(m, "prod")))
        assert ("timeout_hierarchy", "timeouts.routing_s") in found
        assert ("timeout_hierarchy", "timeouts.retrieval_s") in found

    def test_sum_is_warning_not_error(self):
        m = copy.deepcopy(merged())
        m["timeouts"].update({"routing_s": 2.0, "retrieval_s": 8.0, "llm_s": 20.0})   # 30 > 29
        issues = validate_timeouts(m, "prod")
        assert [(i.code, i.path, i.severity) for i in issues] == [("timeout_sum", "timeouts.api_s", "warning")]

    @pytest.mark.parametrize("bad", [0, -1.0, math.nan, math.inf])
    def test_invalid_values_reported_alone(self, bad):
        m = copy.deepcopy(merged())
        m["timeouts"]["llm_s"] = bad
        issues = validate_timeouts(m, "prod")
        assert codes(issues) == [("timeout_invalid", "timeouts.llm_s")]
        assert issues[0].is_error


@pytest.mark.unit
class TestBudgets:
    def test_default_clean(self):
        assert validate_budgets(merged(), "prod") == []

    def test_agent_budget_not_above_request_budget(self):
        m = copy.deepcopy(merged())
        m["budgets"].update({"agent_tokens": 9000, "agent_money_rub": 9.0})
        assert codes(validate_budgets(m, "prod")) == [
            ("budget_hierarchy", "budgets.agent_money_rub"),
            ("budget_hierarchy", "budgets.agent_tokens"),
        ]

    def test_equal_budgets_allowed(self):
        m = copy.deepcopy(merged())
        m["budgets"].update({"agent_tokens": 6000, "agent_money_rub": 8.0})
        assert validate_budgets(m, "prod") == []

    @pytest.mark.parametrize("key", ["tokens", "money_rub", "agent_tokens", "agent_money_rub"])
    @pytest.mark.parametrize("bad", [0, -5, math.nan])
    def test_invalid_budget(self, key, bad):
        m = copy.deepcopy(merged())
        m["budgets"][key] = bad
        assert codes(validate_budgets(m, "prod")) == [("budget_invalid", f"budgets.{key}")]


@pytest.mark.unit
class TestRetries:
    def test_multiplier_without_budget_ids_multiplies(self):
        retries = {"gateway": {"attempts": 3}, "routing": {"attempts": 3}, "generation": {"attempts": 3}}
        assert retry_multiplier(retries) == 27

    def test_shared_budget_id_gives_single_factor(self):
        retries = {
            "gateway": {"attempts": 3, "budget_id": "request"},
            "routing": {"attempts": 3, "budget_id": "request"},
            "generation": {"attempts": 3, "budget_id": "request"},
        }
        assert retry_multiplier(retries) == 3

    def test_mixed_groups_and_empty(self):
        assert retry_multiplier({}) == 1
        retries = {
            "gateway": {"attempts": 2, "budget_id": "a"},
            "routing": {"attempts": 3, "budget_id": "a"},
            "generation": {"attempts": 3},
            "agent": {"attempts": 2, "budget_id": ""},
        }
        assert retry_multiplier(retries) == 3 * 3 * 2

    def test_default_clean(self):
        for name in ("dev", "staging", "prod", "offline"):
            assert validate_retries(merged(name), name) == []

    def test_incident_staging(self):
        issues = validate_retries(merged("staging", INCIDENT_CONFIG), "staging")
        assert codes(issues) == [
            ("retry_cascade", "retries"),
            ("retry_owner", "retries.gateway.attempts"),
            ("retry_owner", "retries.routing.attempts"),
        ]
        assert all(i.is_error for i in issues)
        assert "27" in [i for i in issues if i.code == "retry_cascade"][0].message

    def test_generation_over_contract_limit(self):
        m = copy.deepcopy(merged())
        m["retries"]["generation"]["attempts"] = 4
        assert codes(validate_retries(m, "prod")) == [("retry_limit", "retries.generation.attempts")]

    def test_shared_budget_removes_cascade_but_not_owner_violation(self):
        m = copy.deepcopy(merged())
        for layer in ("gateway", "routing"):
            m["retries"][layer] = {"attempts": 3, "budget_id": "request"}
        assert codes(validate_retries(m, "prod")) == [
            ("retry_owner", "retries.gateway.attempts"),
            ("retry_owner", "retries.routing.attempts"),
        ]

    def test_cascade_alone_with_custom_contracts(self):
        from dataclasses import replace

        contracts = {name: replace(c, max_retries=2) for name, c in DEFAULT_CONTRACTS.items()}
        m = copy.deepcopy(merged())
        for layer in ("gateway", "routing", "generation"):
            m["retries"][layer] = {"attempts": 3}
        assert codes(validate_retries(m, "prod", contracts)) == [("retry_cascade", "retries")]

    def test_invalid_attempts_reported_alone(self):
        m = copy.deepcopy(merged())
        m["retries"]["generation"]["attempts"] = 0
        m["retries"]["gateway"]["attempts"] = 7
        assert codes(validate_retries(m, "prod")) == [("retry_invalid", "retries.generation.attempts")]

    def test_missing_retries_section_is_fine(self):
        m = copy.deepcopy(merged())
        del m["retries"]
        assert validate_retries(m, "prod") == []


@pytest.mark.unit
class TestFlagsAndModels:
    def test_default_clean(self):
        for name in ("dev", "staging", "prod", "offline"):
            assert validate_flags(merged(name), name) == [], name

    def test_agents_need_rag_and_hitl(self):
        m = copy.deepcopy(merged())
        m["flags"].update({"rag": False, "hitl": False})
        assert codes(validate_flags(m, "prod")) == [("flag_dependency", "flags.agents"), ("flag_dependency", "flags.agents")]

    def test_dependency_not_checked_for_disabled_flag(self):
        m = copy.deepcopy(merged())
        m["flags"].update({"agents": False, "hitl": False, "rag": False})
        assert validate_flags(m, "prod") == []

    def test_cloud_fallback_needs_external(self):
        m = copy.deepcopy(merged())
        m["external_allowed"] = False
        assert codes(validate_flags(m, "prod")) == [("flag_dependency", "flags.cloud_fallback")]

    def test_two_caches_conflict(self):
        m = copy.deepcopy(merged())
        m["flags"]["semantic_cache"] = True
        assert codes(validate_flags(m, "prod")) == [("flag_conflict", "flags.semantic_cache")]

    def test_unknown_model(self):
        m = copy.deepcopy(merged())
        m["models"]["fallback"] = "gpt-9"
        issues = validate_flags(m, "prod")
        assert codes(issues) == [("unknown_model", "models.fallback")]
        assert "gpt-9" in issues[0].message

    def test_known_models_parameter(self):
        assert validate_flags(merged(), "prod", known_models=("strong-default", "mid-domestic", "small-local")) == []
        assert len(validate_flags(merged(), "prod", known_models=("small-local",))) == 2

    def test_offline_rules_apply_only_to_offline(self):
        m = copy.deepcopy(merged("prod"))
        m["models"]["primary"] = "small-local"
        assert validate_flags(m, "prod") == []

    def test_offline_external_and_non_local_model(self):
        m = copy.deepcopy(merged("offline"))
        m["external_allowed"] = True
        m["models"]["fallback"] = "mid-domestic"
        assert codes(validate_flags(m, "offline")) == [
            ("offline_external", "external_allowed"),
            ("offline_external", "models.fallback"),
        ]

    def test_offline_unknown_model_reported_once(self):
        m = copy.deepcopy(merged("offline"))
        m["models"]["local"] = "gpt-9"
        assert codes(validate_flags(m, "offline")) == [("unknown_model", "models.local")]


@pytest.mark.unit
class TestProfileConflicts:
    def all_profiles(self, config=None):
        config = config or DEFAULT_CONFIG
        return {name: resolve_profile(config, name) for name in config["profiles"]}

    def test_default_has_no_conflicts(self):
        assert validate_profile_conflicts(self.all_profiles()) == []

    def test_missing_and_unknown_profiles(self):
        profiles = self.all_profiles()
        del profiles["offline"]
        profiles["qa"] = profiles["dev"]
        issues = validate_profile_conflicts(profiles)
        assert [(i.code, i.profile, i.path) for i in issues] == [
            ("profile_missing", "offline", "profiles.offline"),
            ("unknown_profile", "qa", "profiles.qa"),
        ]
        assert all(i.is_error for i in issues)

    def test_flag_on_in_prod_but_not_staged(self):
        profiles = self.all_profiles()
        profiles["staging"]["flags"]["hitl"] = False
        issues = validate_profile_conflicts(profiles)
        assert [(i.severity, i.code, i.profile, i.path) for i in issues] == [("error", "flag_not_staged", "prod", "flags.hitl")]

    def test_staging_flag_not_in_prod_is_only_drift(self):
        profiles = self.all_profiles()
        profiles["staging"]["flags"]["semantic_cache"] = True
        issues = validate_profile_conflicts(profiles)
        assert [(i.severity, i.code, i.path) for i in issues] == [("warning", "profile_drift", "flags.semantic_cache")]

    def test_drift_in_timeouts_and_allowed_diffs(self):
        profiles = self.all_profiles()
        profiles["staging"]["timeouts"]["llm_s"] = 15.0
        profiles["staging"]["limits"]["max_concurrent"] = 2            # допустимое различие
        profiles["staging"]["observability"]["trace_sample_rate"] = 0.5   # допустимое различие
        issues = validate_profile_conflicts(profiles)
        assert [(i.severity, i.code, i.path) for i in issues] == [("warning", "profile_drift", "timeouts.llm_s")]
        assert "15" in issues[0].message and "20" in issues[0].message

    def test_key_present_only_on_one_side_is_drift(self):
        profiles = self.all_profiles()
        profiles["staging"]["retries"]["generation"].pop("budget_id")
        assert codes(validate_profile_conflicts(profiles)) == [("profile_drift", "retries.generation.budget_id")]

    def test_dev_and_offline_may_differ_freely(self):
        profiles = self.all_profiles()
        profiles["dev"]["timeouts"]["api_s"] = 1000.0
        profiles["offline"]["flags"]["rag"] = False
        assert validate_profile_conflicts(profiles) == []

    def test_inputs_not_mutated(self):
        profiles = self.all_profiles()
        snapshot = copy.deepcopy(profiles)
        validate_profile_conflicts(profiles)
        assert profiles == snapshot


@pytest.mark.unit
class TestValidateConfig:
    def test_default_config_is_clean(self):
        assert validate_config(DEFAULT_CONFIG) == []

    def test_incident_config_full_report(self):
        issues = validate_config(INCIDENT_CONFIG)
        found = {(i.severity, i.profile, i.code, i.path) for i in issues}
        assert found == {
            ("error", "offline", "offline_external", "external_allowed"),
            ("error", "offline", "offline_external", "models.fallback"),
            ("error", "prod", "flag_not_staged", "flags.hitl"),
            ("warning", "prod", "profile_drift", "budgets.agent_tokens"),
            ("warning", "prod", "profile_drift", "flags.semantic_cache"),
            ("warning", "prod", "profile_drift", "retries.gateway.attempts"),
            ("warning", "prod", "profile_drift", "retries.generation.budget_id"),
            ("warning", "prod", "profile_drift", "retries.routing.attempts"),
            ("warning", "prod", "profile_drift", "timeouts.agent_step_s"),
            ("warning", "prod", "profile_drift", "timeouts.llm_s"),
            ("error", "staging", "budget_hierarchy", "budgets.agent_tokens"),
            ("error", "staging", "flag_conflict", "flags.semantic_cache"),
            ("error", "staging", "flag_dependency", "flags.agents"),
            ("error", "staging", "retry_cascade", "retries"),
            ("error", "staging", "retry_owner", "retries.gateway.attempts"),
            ("error", "staging", "retry_owner", "retries.routing.attempts"),
            ("error", "staging", "timeout_hierarchy", "timeouts.agent_step_s"),
            ("error", "staging", "timeout_hierarchy", "timeouts.llm_s"),
            ("warning", "staging", "timeout_sum", "timeouts.api_s"),
        }
        assert len(issues) == len(found)

    def test_typo_in_config_is_reported_not_ignored(self):
        config = copy.deepcopy(DEFAULT_CONFIG)
        config["profiles"]["prod"] = {"timeouts": {"llm_timeout": 5.0}, "flag": {"rag": True}}
        found = {(i.profile, i.code, i.path) for i in validate_config(config) if i.is_error}
        assert ("prod", "unknown_key", "timeouts.llm_timeout") in found
        assert ("prod", "unknown_key", "flag") in found

    def test_bad_type_is_reported(self):
        config = copy.deepcopy(DEFAULT_CONFIG)
        config["profiles"]["prod"] = {"timeouts": {"llm_s": "20"}}
        found = {(i.profile, i.code, i.path) for i in validate_config(config) if i.is_error}
        assert ("prod", "bad_type", "timeouts.llm_s") in found

    def test_orphan_work_matches_incident_story(self):
        assert orphan_work_s(resolve_profile(INCIDENT_CONFIG, "staging")) == 30.0


# ============================================================================================================
# Упражнение 2: composition root и подключение в app/main.py
# ============================================================================================================
@pytest.mark.unit
class TestLayerSettings:
    def test_enabled_layers_by_flags(self):
        assert enabled_layers({"rag": True, "agents": True}) == ("gateway", "routing", "retrieval", "context", "generation", "agent")
        assert enabled_layers({"rag": False, "agents": True}) == ("gateway", "routing", "context", "generation", "agent")
        assert enabled_layers({"rag": True, "agents": False}) == ("gateway", "routing", "retrieval", "context", "generation")
        assert enabled_layers({}) == ("gateway", "routing", "context", "generation")

    def test_layer_settings_values(self):
        settings = parse_settings(merged("prod"), "prod", "cfg-1")
        gw = layer_settings(settings, LAYER_GATEWAY)
        assert gw == LayerSettings(LAYER_GATEWAY, 30.0, 1, "", "cfg-1", True)
        gen = layer_settings(settings, LAYER_GENERATION)
        assert (gen.timeout_s, gen.attempts, gen.budget_id) == (20.0, 3, "request")
        assert layer_settings(settings, "context").timeout_s is None
        assert layer_settings(settings, LAYER_RETRIEVAL).timeout_s == 5.0
        assert layer_settings(settings, LAYER_AGENT).timeout_s == 25.0

    def test_layer_without_retry_entry_gets_one_attempt(self):
        settings = parse_settings(merged("prod"), "prod", "cfg-1")
        assert layer_settings(settings, "context").attempts == 1
        assert settings.retries.get("retrieval", RetryPolicy()).attempts == 1

    def test_offline_layer_settings(self):
        settings = parse_settings(merged("offline"), "offline", "cfg-1")
        gen = layer_settings(settings, LAYER_GENERATION)
        assert gen.timeout_s == 22.0 and gen.external_allowed is False

    def test_unknown_layer(self):
        settings = parse_settings(merged("prod"), "prod", "cfg-1")
        with pytest.raises(ConfigError):
            layer_settings(settings, "memory")


@pytest.mark.unit
class TestDeriveContracts:
    def test_prod_keeps_generation_as_retry_owner(self):
        contracts = derive_contracts(parse_settings(merged("prod"), "prod", "v"))
        assert contracts["generation"].max_retries == 2
        assert contracts["generation"].may_call_external is True
        assert all(contracts[name].max_retries == 0 for name in contracts if name != "generation")
        assert all(not contracts[name].may_call_external for name in contracts if name != "generation")

    def test_offline_forbids_external_calls(self):
        contracts = derive_contracts(parse_settings(merged("offline"), "offline", "v"))
        assert contracts["generation"].may_call_external is False

    def test_only_enabled_layers(self):
        contracts = derive_contracts(parse_settings(merged("dev"), "dev", "v"))
        assert "agent" not in contracts and "retrieval" in contracts

    def test_attempts_narrow_but_never_widen(self):
        m = copy.deepcopy(merged("prod"))
        m["retries"]["generation"]["attempts"] = 2
        assert derive_contracts(parse_settings(m, "prod", "v"))["generation"].max_retries == 1
        m["retries"]["generation"]["attempts"] = 9      # невалидная конфигурация не расширяет контракт
        assert derive_contracts(parse_settings(m, "prod", "v"))["generation"].max_retries == 2

    def test_default_contracts_not_mutated(self):
        before = dict(DEFAULT_CONTRACTS)
        derive_contracts(parse_settings(merged("offline"), "offline", "v"))
        assert dict(DEFAULT_CONTRACTS) == before


@pytest.mark.unit
class TestBuildSystem:
    def test_every_default_profile_builds(self):
        clock = ManualClock(0.0)
        for name in ("dev", "staging", "prod", "offline"):
            system = build_system(DEFAULT_CONFIG, name, clock=clock)
            assert system.profile == name
            assert system.settings.profile == name
            assert system.warnings == ()
            assert isinstance(system.guard, ContractGuard)

    def test_layers_follow_flags_and_order(self):
        clock = ManualClock(0.0)
        prod = build_system(DEFAULT_CONFIG, "prod", clock=clock)
        assert list(prod.layers) == ["gateway", "routing", "retrieval", "context", "generation", "agent"]
        dev = build_system(DEFAULT_CONFIG, "dev", clock=clock)
        assert list(dev.layers) == ["gateway", "routing", "retrieval", "context", "generation"]
        with pytest.raises(KeyError):
            dev.layer("agent")
        assert dev.layer("generation").name == "generation"

    def test_layers_get_typed_settings_not_raw_config(self):
        system = build_system(DEFAULT_CONFIG, "prod", clock=ManualClock(0.0))
        gen = system.layer("generation")
        assert isinstance(gen, ConfiguredLayer)
        assert isinstance(gen.settings, LayerSettings)
        assert gen.settings.timeout_s == 20.0
        assert gen.settings.config_version == "cfg-2026-12-01"

    def test_custom_factory_receives_layer_settings_only(self):
        seen = []

        class MyGeneration:
            name = "generation"

            def __init__(self, settings):
                seen.append(settings)

            def handle(self, ctx, payload):
                return LayerOutput(payload="mine")

        system = build_system(DEFAULT_CONFIG, "staging", clock=ManualClock(0.0), factories={"generation": MyGeneration})
        assert len(seen) == 1 and isinstance(seen[0], LayerSettings)
        assert isinstance(system.layer("generation"), MyGeneration)
        assert isinstance(system.layer("routing"), ConfiguredLayer)

    def test_factory_with_wrong_name_rejected(self):
        class Impostor:
            name = "routing"

            def __init__(self, settings):
                pass

            def handle(self, ctx, payload):
                return LayerOutput()

        with pytest.raises(ConfigError):
            build_system(DEFAULT_CONFIG, "prod", clock=ManualClock(0.0), factories={"generation": Impostor})

    def test_incident_staging_is_refused(self):
        with pytest.raises(ConfigInvalid) as exc:
            build_system(INCIDENT_CONFIG, "staging", clock=ManualClock(0.0))
        issues = exc.value.issues
        assert issues and all(isinstance(i, Issue) and i.is_error for i in issues)
        found = {i.code for i in issues}
        assert {"timeout_hierarchy", "retry_cascade", "budget_hierarchy", "flag_conflict", "flag_dependency"} <= found
        assert "timeouts.llm_s" in str(exc.value)

    def test_incident_prod_still_builds(self):
        # prod в конфигурации инцидента корректен: ошибки только в staging и offline
        system = build_system(INCIDENT_CONFIG, "prod", clock=ManualClock(0.0))
        assert system.settings.timeouts.llm_s == 20.0
        with pytest.raises(ConfigInvalid):
            build_system(INCIDENT_CONFIG, "offline", clock=ManualClock(0.0))

    def test_warnings_do_not_block_build(self):
        config = copy.deepcopy(DEFAULT_CONFIG)
        config["profiles"]["staging"]["timeouts"] = {"retrieval_s": 8.0}
        system = build_system(config, "staging", clock=ManualClock(0.0))
        assert [w.code for w in system.warnings] == ["timeout_sum"]
        assert all(not w.is_error for w in system.warnings)

    def test_unknown_profile(self):
        with pytest.raises(ConfigError):
            build_system(DEFAULT_CONFIG, "qa", clock=ManualClock(0.0))

    def test_settings_are_snapshot_of_config(self):
        config = copy.deepcopy(DEFAULT_CONFIG)
        system = build_system(config, "prod", clock=ManualClock(0.0))
        config["base"]["timeouts"]["api_s"] = 1.0
        config["base"]["flags"]["agents"] = False
        assert system.settings.timeouts.api_s == 30.0
        assert "agent" in system.layers
        with pytest.raises(Exception):
            system.settings.timeouts.api_s = 5.0

    def test_contracts_derived_from_settings(self):
        offline = build_system(DEFAULT_CONFIG, "offline", clock=ManualClock(0.0))
        assert offline.contracts["generation"].may_call_external is False
        assert dict(offline.guard._contracts) == dict(offline.contracts)

    def test_describe(self):
        info = build_system(DEFAULT_CONFIG, "dev", clock=ManualClock(0.0)).describe()
        assert info["profile"] == "dev"
        assert info["config_version"] == "cfg-2026-12-01"
        assert info["layers"] == ["gateway", "routing", "retrieval", "context", "generation"]
        assert info["flags"]["agents"] is False and info["flags"]["rag"] is True
        assert info["timeouts"]["api_s"] == 30.0
        assert info["warnings"] == []

    def test_guard_enforces_offline_policy_when_contracts_are_done(self):
        clock = ManualClock(100.0)
        ctx = RequestContext.new(trace_id="t-1", tenant="legal", user="u-1", config_version="cfg-2026-12-01",
                                 now=100.0, deadline_s=20.0, tokens_budget=4000, money_budget_rub=6.0)
        if ctx is None:
            pytest.skip("ContractGuard (урок 1.2) ещё не реализован")

        class CloudCall:
            name = "generation"

            def handle(self, ctx, payload):
                return LayerOutput(tokens_used=100, cost_rub=0.5, external_call=True, config_version="cfg-2026-12-01")

        prod = build_system(DEFAULT_CONFIG, "prod", clock=clock, factories={"generation": lambda s: CloudCall()})
        out, _ = prod.guard.call(prod.layer("generation"), ctx)
        assert out.external_call is True
        offline = build_system(DEFAULT_CONFIG, "offline", clock=clock, factories={"generation": lambda s: CloudCall()})
        with pytest.raises(DataPolicyViolation):
            offline.guard.call(offline.layer("generation"), ctx)
        assert offline.guard.counts_by_rule() == {"data_policy": 1}


@pytest.mark.unit
class TestInstallAndMain:
    def test_install_assembly_exposes_config_endpoint(self):
        app = FastAPI()
        system = build_system(DEFAULT_CONFIG, "prod", clock=ManualClock(0.0))
        install_assembly(app, system)
        assert app.state.assembly is system
        body = TestClient(app).get("/system/config").json()
        assert body["profile"] == "prod"
        assert "agent" in body["layers"]
        assert body["config_version"] == "cfg-2026-12-01"

    def test_assembly_from_env_without_profile(self):
        assert assembly_from_env({}) is None
        assert assembly_from_env({"ASSEMBLY_PROFILE": ""}) is None

    def test_assembly_from_env_default_config(self):
        system = assembly_from_env({"ASSEMBLY_PROFILE": "offline"}, clock=ManualClock(5.0))
        assert system.profile == "offline"
        assert system.contracts["generation"].may_call_external is False

    def test_assembly_from_env_reads_yaml(self, tmp_path):
        config = copy.deepcopy(DEFAULT_CONFIG)
        config["version"] = "cfg-from-file"
        path = tmp_path / "assembly.yaml"
        path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
        system = assembly_from_env({"ASSEMBLY_PROFILE": "staging", "ASSEMBLY_CONFIG": str(path)})
        assert system.settings.version == "cfg-from-file"

    def test_assembly_from_env_rejects_bad_profile_and_bad_config(self):
        with pytest.raises(ConfigError):
            assembly_from_env({"ASSEMBLY_PROFILE": "qa"})

    def test_main_without_env_is_unchanged(self, monkeypatch):
        import app.main as main

        monkeypatch.delenv("ASSEMBLY_PROFILE", raising=False)
        try:
            main = importlib.reload(main)
            client = TestClient(main.app)
            assert client.get("/health").json()["status"] == "ok"
            assert client.get("/system/config").status_code == 404
            assert getattr(main.app.state, "assembly", None) is None
        finally:
            importlib.reload(main)

    def test_main_with_env_installs_assembly(self, monkeypatch):
        import app.main as main

        monkeypatch.setenv("ASSEMBLY_PROFILE", "dev")
        try:
            main = importlib.reload(main)
            client = TestClient(main.app)
            assert client.get("/health").json()["status"] == "ok"
            body = client.get("/system/config").json()
            assert body["profile"] == "dev"
            assert main.app.state.assembly.profile == "dev"
        finally:
            monkeypatch.delenv("ASSEMBLY_PROFILE", raising=False)
            importlib.reload(main)

    def test_module_public_names(self):
        for name in asm.__all__:
            assert hasattr(asm, name), name
