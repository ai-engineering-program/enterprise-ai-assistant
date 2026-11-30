from __future__ import annotations

from dataclasses import dataclass

import pytest

from app.reliability.degraded_mode import (
    ACTION_KILL_EXPIRED,
    ACTION_KILL_OFF,
    ACTION_KILL_ON,
    ACTION_MODE_AUTO,
    ACTION_OVERRIDE,
    ACTION_OVERRIDE_CLEARED,
    ACTION_OVERRIDE_EXPIRED,
    ACTOR_AUTO,
    ACTOR_SYSTEM,
    CAP_AGENTS,
    CAP_BATCH,
    CAP_CACHE,
    CAP_LLM,
    CAP_RERANKER,
    CAP_RETRIEVAL,
    CAP_TEMPLATES,
    CAP_WRITES,
    CAPABILITIES,
    DEFAULT_MODES,
    DEFAULT_RULES,
    KILL_FEATURE,
    KILL_MODEL,
    KILL_PROVIDER,
    KILL_TENANT,
    MODE_CACHE_ONLY,
    MODE_FULL,
    MODE_LIGHT,
    MODE_NO_AGENTS,
    MODE_READ_ONLY,
    REASON_ALLOWED,
    REASON_KILL,
    REASON_MODE,
    ROUTING_DEGRADED,
    AuditLog,
    CapabilityDisabled,
    DegradedMode,
    DegradedModeController,
    HysteresisConfig,
    KillSwitches,
    ModeRegistry,
    ModeSelector,
    Signals,
    TriggerRule,
    default_registry,
    evaluate_access,
    required_mode,
    rule_entered,
    rule_held,
    signals_from_health,
    validate_rules,
)
from app.reliability.vtime import ManualClock

CALM = Signals()
BAD = Signals(open_breaker_share=0.3)          # >= 0.25: режим no_agents
WORSE = Signals(open_breaker_share=0.6)        # >= 0.5: режим light


def mode(name="m", level=0, caps=(CAP_LLM,), routing="normal", notice=""):
    return DegradedMode(name, level, frozenset(caps), routing, notice)


# ----------------------------------------------------------------------------------------------------------------------
# Задание 1
# ----------------------------------------------------------------------------------------------------------------------

@pytest.mark.unit
class TestDegradedMode:
    def test_valid_mode(self):
        m = mode(caps=(CAP_LLM, CAP_CACHE))
        assert m.allows(CAP_LLM) and not m.allows(CAP_AGENTS)

    def test_rejects_bad_fields(self):
        with pytest.raises(ValueError):
            mode(name="")
        with pytest.raises(ValueError):
            mode(level=-1)
        with pytest.raises(ValueError):
            mode(caps=("teleport",))
        with pytest.raises(ValueError):
            mode(routing="panic")


@pytest.mark.unit
class TestModeRegistry:
    def test_default_ladder_order_and_navigation(self):
        reg = default_registry()
        assert reg.names == (MODE_FULL, MODE_NO_AGENTS, MODE_LIGHT, MODE_CACHE_ONLY, MODE_READ_ONLY)
        assert reg.base == MODE_FULL
        assert len(reg) == 5 and MODE_LIGHT in reg and "x" not in reg
        assert reg.heavier(MODE_FULL) == MODE_NO_AGENTS
        assert reg.heavier(MODE_READ_ONLY) is None
        assert reg.lighter(MODE_LIGHT) == MODE_NO_AGENTS
        assert reg.lighter(MODE_FULL) is None
        assert reg.level_of(MODE_CACHE_ONLY) == 3

    def test_input_order_does_not_matter(self):
        reg = ModeRegistry(reversed(DEFAULT_MODES))
        assert reg.names[0] == MODE_FULL and reg.names[-1] == MODE_READ_ONLY

    def test_unknown_mode_raises_value_error(self):
        reg = default_registry()
        with pytest.raises(ValueError):
            reg.get("panic")
        with pytest.raises(ValueError):
            reg.heavier("panic")

    def test_default_ladder_matches_the_lesson(self):
        reg = default_registry()
        assert reg.get(MODE_FULL).capabilities == frozenset(CAPABILITIES)
        no_agents = reg.get(MODE_NO_AGENTS)
        assert not no_agents.allows(CAP_AGENTS) and not no_agents.allows(CAP_BATCH)
        assert no_agents.allows(CAP_RERANKER) and no_agents.allows(CAP_LLM)
        light = reg.get(MODE_LIGHT)
        assert not light.allows(CAP_RERANKER) and light.allows(CAP_RETRIEVAL) and light.allows(CAP_LLM)
        cache_only = reg.get(MODE_CACHE_ONLY)
        assert not cache_only.allows(CAP_LLM) and cache_only.allows(CAP_CACHE) and cache_only.allows(CAP_WRITES)
        read_only = reg.get(MODE_READ_ONLY)
        assert not read_only.allows(CAP_WRITES) and read_only.allows(CAP_TEMPLATES)
        assert reg.get(MODE_LIGHT).routing_mode == ROUTING_DEGRADED

    @pytest.mark.parametrize(
        "modes",
        [
            [],
            [mode("a", 0), mode("a", 1)],                                   # одинаковые имена
            [mode("a", 0), mode("b", 0)],                                   # одинаковые уровни
            [mode("a", 1), mode("b", 2)],                                   # нет level 0
            [mode("a", 0, (CAP_LLM,)), mode("b", 1, (CAP_LLM, CAP_CACHE))],  # тяжёлый режим добавил возможность
        ],
    )
    def test_invalid_registry(self, modes):
        with pytest.raises(ValueError):
            ModeRegistry(modes)


def make_switches():
    clock = ManualClock()
    audit = AuditLog(clock)
    return KillSwitches(audit, clock), audit, clock


@pytest.mark.unit
class TestKillSwitches:
    def test_engage_and_release_are_audited(self):
        switches, audit, clock = make_switches()
        clock.advance(5)
        sw = switches.engage(KILL_TENANT, "acme", by="ilya", reason="тенант сжёг бюджет")
        assert (sw.kind, sw.target, sw.by, sw.reason, sw.since) == (KILL_TENANT, "acme", "ilya", "тенант сжёг бюджет", 5)
        assert sw.expires_at is None and sw.key == "tenant:acme"
        assert switches.is_engaged(KILL_TENANT, "acme")
        assert not switches.is_engaged(KILL_TENANT, "other")
        clock.advance(10)
        assert switches.release(KILL_TENANT, "acme", by="maria", reason="бюджет пополнен") is True
        assert not switches.is_engaged(KILL_TENANT, "acme")
        on, off = audit.records
        assert (on.actor, on.action, on.target, on.reason, on.at) == ("ilya", ACTION_KILL_ON, "tenant:acme", "тенант сжёг бюджет", 5)
        assert (on.before, on.after) == ("off", "on")
        assert (off.actor, off.action, off.at, off.before, off.after) == ("maria", ACTION_KILL_OFF, 15, "on", "off")

    def test_release_of_missing_switch_returns_false_and_is_not_audited(self):
        switches, audit, _ = make_switches()
        assert switches.release(KILL_MODEL, "gpt-x", by="ilya") is False
        assert len(audit) == 0

    @pytest.mark.parametrize(
        "kwargs",
        [
            dict(kind="nope", target="x", by="a", reason="r"),
            dict(kind=KILL_TENANT, target="", by="a", reason="r"),
            dict(kind=KILL_TENANT, target="x", by="", reason="r"),
            dict(kind=KILL_TENANT, target="x", by="a", reason=""),
            dict(kind=KILL_TENANT, target="x", by="a", reason="r", ttl_s=0),
            dict(kind=KILL_FEATURE, target="teleport", by="a", reason="r"),
        ],
    )
    def test_engage_validation_leaves_no_trace(self, kwargs):
        switches, audit, _ = make_switches()
        with pytest.raises(ValueError):
            switches.engage(**kwargs)
        assert switches.active() == [] and len(audit) == 0

    def test_release_requires_actor(self):
        switches, _, _ = make_switches()
        switches.engage(KILL_MODEL, "m", by="a", reason="r")
        with pytest.raises(ValueError):
            switches.release(KILL_MODEL, "m", by="")
        assert switches.is_engaged(KILL_MODEL, "m")

    def test_ttl_expiry_is_audited_once_by_system(self):
        switches, audit, clock = make_switches()
        switches.engage(KILL_PROVIDER, "cloud-a", by="ilya", reason="инцидент", ttl_s=60)
        clock.advance(59.9)
        assert switches.is_engaged(KILL_PROVIDER, "cloud-a")
        clock.advance(0.1)
        assert not switches.is_engaged(KILL_PROVIDER, "cloud-a")
        assert not switches.is_engaged(KILL_PROVIDER, "cloud-a")
        assert switches.active() == []
        expired = audit.where(action=ACTION_KILL_EXPIRED)
        assert len(expired) == 1
        assert expired[0].actor == ACTOR_SYSTEM and expired[0].target == "provider:cloud-a"
        assert "ilya" in expired[0].reason

    def test_reengage_replaces_and_records_previous_state(self):
        switches, audit, clock = make_switches()
        switches.engage(KILL_MODEL, "m", by="a", reason="r1", ttl_s=10)
        clock.advance(5)
        sw = switches.engage(KILL_MODEL, "m", by="b", reason="r2", ttl_s=100)
        assert sw.by == "b" and sw.expires_at == 105
        assert len(switches.active()) == 1
        assert [r.before for r in audit.where(action=ACTION_KILL_ON)] == ["off", "on"]
        clock.advance(20)
        assert switches.is_engaged(KILL_MODEL, "m")

    def test_none_target_is_never_engaged(self):
        switches, _, _ = make_switches()
        switches.engage(KILL_TENANT, "acme", by="a", reason="r")
        assert switches.is_engaged(KILL_TENANT, None) is False
        assert switches.get(KILL_TENANT, None) is None

    def test_active_sorted_by_kind_and_target(self):
        switches, _, _ = make_switches()
        switches.engage(KILL_TENANT, "b", by="a", reason="r")
        switches.engage(KILL_MODEL, "z", by="a", reason="r")
        switches.engage(KILL_TENANT, "a", by="a", reason="r")
        assert [s.key for s in switches.active()] == ["model:z", "tenant:a", "tenant:b"]


@pytest.mark.unit
class TestEvaluateAccess:
    def setup_method(self):
        self.reg = default_registry()
        self.switches, self.audit, self.clock = make_switches()

    def access(self, cap, mode_name=MODE_FULL, **kw):
        return evaluate_access(self.reg, mode_name, self.switches, cap, **kw)

    def test_allowed_in_full_mode_has_no_notice(self):
        d = self.access(CAP_AGENTS)
        assert d.allowed and d.reason == REASON_ALLOWED and d.switch is None
        assert d.mode == MODE_FULL and d.notice == ""

    def test_denied_by_mode(self):
        d = self.access(CAP_AGENTS, MODE_NO_AGENTS)
        assert not d.allowed and d.reason == REASON_MODE and d.switch is None
        assert d.notice == self.reg.get(MODE_NO_AGENTS).notice != ""

    def test_allowed_capability_in_degraded_mode_still_carries_notice(self):
        d = self.access(CAP_LLM, MODE_LIGHT)
        assert d.allowed and d.notice == self.reg.get(MODE_LIGHT).notice

    def test_kill_switch_beats_mode(self):
        self.switches.engage(KILL_FEATURE, CAP_RERANKER, by="ilya", reason="reranker падает")
        d = self.access(CAP_RERANKER, MODE_FULL)
        assert not d.allowed and d.reason == REASON_KILL and d.switch == "feature:reranker"
        assert d.notice != ""
        assert self.access(CAP_LLM).allowed

    def test_tenant_model_provider_switches(self):
        self.switches.engage(KILL_TENANT, "acme", by="a", reason="r")
        self.switches.engage(KILL_MODEL, "gpt-big", by="a", reason="r")
        self.switches.engage(KILL_PROVIDER, "cloud-a", by="a", reason="r")
        assert self.access(CAP_LLM, tenant="acme").switch == "tenant:acme"
        assert self.access(CAP_LLM, model="gpt-big").switch == "model:gpt-big"
        assert self.access(CAP_LLM, provider="cloud-a").switch == "provider:cloud-a"
        assert self.access(CAP_LLM, tenant="other", model="small", provider="local").allowed
        assert self.access(CAP_LLM).allowed

    def test_first_matching_switch_wins_in_fixed_order(self):
        self.switches.engage(KILL_PROVIDER, "cloud-a", by="a", reason="r")
        self.switches.engage(KILL_TENANT, "acme", by="a", reason="r")
        self.switches.engage(KILL_FEATURE, CAP_LLM, by="a", reason="r")
        d = self.access(CAP_LLM, tenant="acme", provider="cloud-a")
        assert d.switch == "feature:llm_generation"

    def test_mode_denial_is_reported_when_no_switch_matches(self):
        self.switches.engage(KILL_TENANT, "acme", by="a", reason="r")
        d = self.access(CAP_AGENTS, MODE_CACHE_ONLY, tenant="other")
        assert d.reason == REASON_MODE

    def test_unknown_capability_or_mode(self):
        with pytest.raises(ValueError):
            self.access("teleport")
        with pytest.raises(ValueError):
            self.access(CAP_LLM, "panic")

    def test_expired_switch_no_longer_denies(self):
        self.switches.engage(KILL_TENANT, "acme", by="a", reason="r", ttl_s=30)
        assert not self.access(CAP_LLM, tenant="acme").allowed
        self.clock.advance(30)
        assert self.access(CAP_LLM, tenant="acme").allowed


# ----------------------------------------------------------------------------------------------------------------------
# Задание 2
# ----------------------------------------------------------------------------------------------------------------------

@pytest.mark.unit
class TestSignals:
    def test_defaults(self):
        s = Signals()
        assert (s.open_breaker_share, s.burn_rate, s.slo_level) == (0.0, 0.0, "normal")

    @pytest.mark.parametrize(
        "kwargs",
        [dict(open_breaker_share=-0.1), dict(open_breaker_share=1.1), dict(burn_rate=-1), dict(slo_level="panic")],
    )
    def test_invalid(self, kwargs):
        with pytest.raises(ValueError):
            Signals(**kwargs)


@pytest.mark.unit
class TestRules:
    def setup_method(self):
        self.reg = default_registry()
        self.rule = TriggerRule(MODE_NO_AGENTS, breaker_share=0.25, burn_rate=6.0, slo_alert=True)

    def test_rule_validation_is_given(self):
        with pytest.raises(ValueError):
            TriggerRule(MODE_LIGHT)

    def test_validate_rules(self):
        validate_rules(DEFAULT_RULES, self.reg)
        with pytest.raises(ValueError):
            validate_rules([TriggerRule("panic", breaker_share=0.5)], self.reg)
        with pytest.raises(ValueError):
            validate_rules([TriggerRule(MODE_FULL, breaker_share=0.5)], self.reg)
        with pytest.raises(ValueError):
            validate_rules(
                [TriggerRule(MODE_LIGHT, breaker_share=0.5), TriggerRule(MODE_LIGHT, burn_rate=9)], self.reg
            )

    def test_entered_by_each_signal(self):
        assert not rule_entered(CALM, self.rule)
        assert rule_entered(Signals(open_breaker_share=0.25), self.rule)       # граница включена
        assert not rule_entered(Signals(open_breaker_share=0.24), self.rule)
        assert rule_entered(Signals(burn_rate=6.0), self.rule)
        assert rule_entered(Signals(slo_level="alert"), self.rule)
        assert not rule_entered(Signals(slo_level="warning"), self.rule)

    def test_unused_signals_do_not_trigger(self):
        only_share = TriggerRule(MODE_LIGHT, breaker_share=0.5)
        assert not rule_entered(Signals(burn_rate=1000, slo_level="alert"), only_share)

    def test_held_uses_lower_threshold(self):
        # порог удержания = 0.25 * 0.7 = 0.175; строго больше
        assert rule_held(Signals(open_breaker_share=0.2), self.rule, 0.7)
        assert not rule_held(Signals(open_breaker_share=0.175), self.rule, 0.7)
        assert rule_held(Signals(burn_rate=4.5), self.rule, 0.7)         # порог удержания 6 * 0.7 = 4.2
        assert not rule_held(Signals(burn_rate=4.0), self.rule, 0.7)
        assert rule_held(Signals(slo_level="warning"), self.rule, 0.7)    # alert держится, пока не normal
        assert not rule_held(CALM, self.rule, 0.7)

    def test_required_mode_picks_heaviest_entered_rule(self):
        assert required_mode(CALM, DEFAULT_RULES, self.reg) == MODE_FULL
        assert required_mode(BAD, DEFAULT_RULES, self.reg) == MODE_NO_AGENTS
        assert required_mode(WORSE, DEFAULT_RULES, self.reg) == MODE_LIGHT
        assert required_mode(Signals(open_breaker_share=0.9), DEFAULT_RULES, self.reg) == MODE_CACHE_ONLY
        # автоматика никогда не заходит в read_only
        assert required_mode(Signals(open_breaker_share=1.0, burn_rate=1000, slo_level="alert"), DEFAULT_RULES, self.reg) == MODE_CACHE_ONLY

    def test_rule_order_does_not_matter(self):
        sig = Signals(open_breaker_share=0.6)
        assert required_mode(sig, tuple(reversed(DEFAULT_RULES)), self.reg) == MODE_LIGHT

    def test_hysteresis_holds_current_but_not_above_it(self):
        mid = Signals(open_breaker_share=0.4)       # ниже входа в light (0.5), выше удержания (0.35)
        assert required_mode(mid, DEFAULT_RULES, self.reg, MODE_FULL) == MODE_NO_AGENTS
        assert required_mode(mid, DEFAULT_RULES, self.reg, MODE_LIGHT) == MODE_LIGHT
        assert required_mode(mid, DEFAULT_RULES, self.reg, MODE_CACHE_ONLY) == MODE_LIGHT   # удержание не поднимает выше
        low = Signals(open_breaker_share=0.3)       # ниже удержания light, выше входа в no_agents
        assert required_mode(low, DEFAULT_RULES, self.reg, MODE_LIGHT) == MODE_NO_AGENTS

    def test_exit_factor_is_used(self):
        mid = Signals(open_breaker_share=0.4)
        assert required_mode(mid, DEFAULT_RULES, self.reg, MODE_LIGHT, exit_factor=0.9) == MODE_NO_AGENTS
        assert required_mode(mid, DEFAULT_RULES, self.reg, MODE_LIGHT, exit_factor=0.5) == MODE_LIGHT


@dataclass
class FakeBreakers:
    states: dict

    def open_keys(self):
        return sorted(k for k, v in self.states.items() if v == "open")

    def snapshot(self):
        return {k: {"state": v} for k, v in self.states.items()}


@dataclass
class FakeResult:
    short_burn: float | None


@dataclass
class FakeVerdict:
    level: str
    results: tuple


@pytest.mark.unit
class TestSignalsFromHealth:
    def test_nothing_given_is_calm(self):
        assert signals_from_health() == CALM

    def test_breaker_share(self):
        b = FakeBreakers({"a": "open", "b": "closed", "c": "half_open", "d": "closed"})
        assert signals_from_health(b).open_breaker_share == 0.25

    def test_no_breakers_registered_is_zero(self):
        assert signals_from_health(FakeBreakers({})).open_breaker_share == 0.0

    def test_verdict_level_and_max_short_burn(self):
        v = FakeVerdict("alert", (FakeResult(3.0), FakeResult(None), FakeResult(15.5)))
        s = signals_from_health(verdict=v)
        assert s.slo_level == "alert" and s.burn_rate == 15.5

    def test_verdict_without_burns(self):
        assert signals_from_health(verdict=FakeVerdict("normal", (FakeResult(None),))).burn_rate == 0.0

    def test_explicit_burn_rate_wins(self):
        v = FakeVerdict("warning", (FakeResult(3.0),))
        assert signals_from_health(verdict=v, burn_rate=9.0).burn_rate == 9.0


def make_selector(**cfg):
    clock = ManualClock()
    config = HysteresisConfig(enter_hold_s=30, exit_hold_s=300, **cfg)
    return ModeSelector(default_registry(), DEFAULT_RULES, config, clock=clock), clock


@pytest.mark.unit
class TestModeSelector:
    def test_starts_in_base_mode(self):
        sel, _ = make_selector()
        assert sel.mode == MODE_FULL and sel.history == []

    def test_degrades_only_after_enter_hold(self):
        sel, clock = make_selector()
        assert sel.evaluate(BAD) == MODE_FULL
        clock.advance(29)
        assert sel.evaluate(BAD) == MODE_FULL
        clock.advance(1)
        assert sel.evaluate(BAD) == MODE_NO_AGENTS
        change = sel.history[-1]
        assert (change.from_mode, change.to_mode, change.at) == (MODE_FULL, MODE_NO_AGENTS, 30)
        assert "open_breaker_share=0.30" in change.reason

    def test_short_spike_does_not_accumulate(self):
        sel, clock = make_selector()
        sel.evaluate(BAD)
        clock.advance(20)
        sel.evaluate(CALM)                    # всплеск закончился: отсчёт сброшен
        clock.advance(20)
        sel.evaluate(BAD)
        clock.advance(20)
        assert sel.evaluate(BAD) == MODE_FULL
        clock.advance(10)
        assert sel.evaluate(BAD) == MODE_NO_AGENTS

    def test_jumps_straight_to_heavy_mode(self):
        sel, clock = make_selector()
        sel.evaluate(Signals(open_breaker_share=0.9))
        clock.advance(30)
        assert sel.evaluate(Signals(open_breaker_share=0.9)) == MODE_CACHE_ONLY

    def test_recovers_one_step_at_a_time_after_exit_hold(self):
        sel, clock = make_selector()
        sel.evaluate(Signals(open_breaker_share=0.9))
        clock.advance(30)
        sel.evaluate(Signals(open_breaker_share=0.9))
        assert sel.mode == MODE_CACHE_ONLY
        sel.evaluate(CALM)
        clock.advance(299)
        assert sel.evaluate(CALM) == MODE_CACHE_ONLY
        clock.advance(1)
        assert sel.evaluate(CALM) == MODE_LIGHT          # одна ступень, а не сразу full
        sel.evaluate(CALM)                                # после смены отсчёт выдержки начинается заново
        clock.advance(300)
        assert sel.evaluate(CALM) == MODE_NO_AGENTS
        sel.evaluate(CALM)
        clock.advance(300)
        assert sel.evaluate(CALM) == MODE_FULL
        assert [c.to_mode for c in sel.history] == [MODE_CACHE_ONLY, MODE_LIGHT, MODE_NO_AGENTS, MODE_FULL]

    def test_recovery_does_not_go_below_target(self):
        sel, clock = make_selector()
        sel.evaluate(Signals(open_breaker_share=0.9))
        clock.advance(30)
        sel.evaluate(Signals(open_breaker_share=0.9))
        # сигнал упал до уровня no_agents (0.3 >= 0.25), light уже не держится
        sel.evaluate(BAD)
        clock.advance(300)
        assert sel.evaluate(BAD) == MODE_LIGHT
        sel.evaluate(BAD)
        clock.advance(300)
        assert sel.evaluate(BAD) == MODE_NO_AGENTS
        clock.advance(1000)
        assert sel.evaluate(BAD) == MODE_NO_AGENTS       # цель достигнута: дальше не уходим

    def test_no_flapping_around_the_threshold(self):
        sel, clock = make_selector()
        sel.evaluate(WORSE)
        clock.advance(30)
        sel.evaluate(WORSE)
        assert sel.mode == MODE_LIGHT
        # сигнал дрожит около порога входа 0.5, но не опускается ниже порога удержания 0.35
        for share in (0.45, 0.52, 0.41, 0.49, 0.38, 0.5) * 5:
            clock.advance(10)
            sel.evaluate(Signals(open_breaker_share=share))
        assert sel.mode == MODE_LIGHT
        assert len(sel.history) == 1

    def test_since_s(self):
        sel, clock = make_selector()
        clock.advance(7)
        assert sel.since_s == 7


def make_controller(**cfg):
    clock = ManualClock()
    config = HysteresisConfig(enter_hold_s=30, exit_hold_s=300, **cfg)
    return DegradedModeController(config=config, clock=clock), clock


def degrade(ctrl, clock, signals=BAD):
    ctrl.evaluate(signals)
    clock.advance(30)
    return ctrl.evaluate(signals)


@pytest.mark.unit
class TestController:
    def test_check_delegates_to_current_mode_and_kill_switches(self):
        ctrl, clock = make_controller()
        assert ctrl.check(CAP_AGENTS).allowed
        degrade(ctrl, clock)
        assert ctrl.mode == MODE_NO_AGENTS and ctrl.current.name == MODE_NO_AGENTS
        assert not ctrl.check(CAP_AGENTS).allowed
        ctrl.switches.engage(KILL_TENANT, "acme", by="ilya", reason="бюджет")
        assert ctrl.check(CAP_LLM, tenant="acme").reason == REASON_KILL
        assert CAP_AGENTS not in ctrl.available() and CAP_LLM in ctrl.available()
        assert CAP_LLM not in ctrl.available(tenant="acme")

    def test_require_raises_with_decision(self):
        ctrl, clock = make_controller()
        degrade(ctrl, clock)
        with pytest.raises(CapabilityDisabled) as err:
            ctrl.require(CAP_BATCH)
        assert err.value.decision.reason == REASON_MODE
        assert ctrl.require(CAP_LLM).allowed

    def test_unknown_rule_mode_is_rejected(self):
        with pytest.raises(ValueError):
            DegradedModeController(rules=[TriggerRule("panic", breaker_share=0.5)])

    def test_auto_change_is_audited_with_signals(self):
        ctrl, clock = make_controller()
        degrade(ctrl, clock)
        (rec,) = ctrl.audit.where(action=ACTION_MODE_AUTO)
        assert rec.actor == ACTOR_AUTO and (rec.before, rec.after) == (MODE_FULL, MODE_NO_AGENTS)
        assert "open_breaker_share" in rec.reason and rec.at == 30

    def test_evaluate_returns_effective_mode(self):
        ctrl, clock = make_controller()
        ctrl.override(MODE_READ_ONLY, by="ilya", reason="миграция")
        assert ctrl.evaluate(CALM) == MODE_READ_ONLY

    def test_override_wins_over_automation_in_both_directions(self):
        ctrl, clock = make_controller()
        degrade(ctrl, clock)
        assert ctrl.override(MODE_FULL, by="ilya", reason="ложное срабатывание") == MODE_FULL
        assert ctrl.mode == MODE_FULL and ctrl.automatic_mode == MODE_NO_AGENTS
        ctrl.evaluate(BAD)
        assert ctrl.mode == MODE_FULL
        assert ctrl.override(MODE_CACHE_ONLY, by="ilya", reason="инцидент у провайдера") == MODE_CACHE_ONLY
        assert ctrl.evaluate(CALM) == MODE_CACHE_ONLY

    def test_automation_keeps_working_under_override(self):
        ctrl, clock = make_controller()
        ctrl.override(MODE_FULL, by="ilya", reason="проверка")
        degrade(ctrl, clock, Signals(open_breaker_share=0.9))
        assert ctrl.automatic_mode == MODE_CACHE_ONLY and ctrl.mode == MODE_FULL
        ctrl.clear_override(by="ilya")
        assert ctrl.mode == MODE_CACHE_ONLY

    def test_override_is_audited(self):
        ctrl, clock = make_controller()
        clock.advance(3)
        ctrl.override(MODE_LIGHT, by="ilya", reason="reranker падает", ttl_s=600)
        (rec,) = ctrl.audit.where(action=ACTION_OVERRIDE)
        assert (rec.actor, rec.target, rec.reason, rec.before, rec.after, rec.at) == (
            "ilya", "mode", "reranker падает", MODE_FULL, MODE_LIGHT, 3,
        )

    def test_override_validation(self):
        ctrl, _ = make_controller()
        for kwargs in (
            dict(mode=MODE_LIGHT, by="", reason="r"),
            dict(mode=MODE_LIGHT, by="a", reason=""),
            dict(mode=MODE_LIGHT, by="a", reason="r", ttl_s=0),
            dict(mode="panic", by="a", reason="r"),
        ):
            with pytest.raises(ValueError):
                ctrl.override(**kwargs)
        assert ctrl.mode == MODE_FULL and len(ctrl.audit) == 0

    def test_override_expires_by_default_ttl_and_is_audited(self):
        ctrl, clock = make_controller()
        ctrl.override(MODE_LIGHT, by="ilya", reason="r")
        clock.advance(7199)
        assert ctrl.mode == MODE_LIGHT
        clock.advance(1)
        assert ctrl.mode == MODE_FULL
        assert ctrl.mode == MODE_FULL
        (rec,) = ctrl.audit.where(action=ACTION_OVERRIDE_EXPIRED)
        assert rec.actor == ACTOR_SYSTEM and "ilya" in rec.reason and (rec.before, rec.after) == (MODE_LIGHT, MODE_FULL)

    def test_custom_ttl(self):
        ctrl, clock = make_controller()
        ctrl.override(MODE_LIGHT, by="ilya", reason="r", ttl_s=60)
        clock.advance(60)
        assert ctrl.mode == MODE_FULL

    def test_clear_override(self):
        ctrl, clock = make_controller()
        ctrl.override(MODE_LIGHT, by="ilya", reason="r")
        assert ctrl.clear_override(by="maria", reason="инцидент закрыт") == MODE_FULL
        (rec,) = ctrl.audit.where(action=ACTION_OVERRIDE_CLEARED)
        assert (rec.actor, rec.reason, rec.before, rec.after) == ("maria", "инцидент закрыт", MODE_LIGHT, MODE_FULL)

    def test_clear_without_override_is_noop(self):
        ctrl, _ = make_controller()
        assert ctrl.clear_override(by="maria") == MODE_FULL
        assert len(ctrl.audit) == 0
        with pytest.raises(ValueError):
            ctrl.clear_override(by="")

    def test_override_replaces_previous_override(self):
        ctrl, _ = make_controller()
        ctrl.override(MODE_LIGHT, by="a", reason="r1")
        ctrl.override(MODE_READ_ONLY, by="b", reason="r2")
        assert ctrl.mode == MODE_READ_ONLY
        assert [r.before for r in ctrl.audit.where(action=ACTION_OVERRIDE)] == [MODE_FULL, MODE_LIGHT]

    def test_snapshot(self):
        ctrl, clock = make_controller()
        snap = ctrl.snapshot()
        assert snap == {
            "mode": MODE_FULL,
            "automatic_mode": MODE_FULL,
            "routing_mode": "normal",
            "override": None,
            "since_s": 0.0,
            "changes": 0,
            "kill_switches": [],
        }
        degrade(ctrl, clock)
        clock.advance(5)
        ctrl.override(MODE_CACHE_ONLY, by="ilya", reason="r", ttl_s=100)
        ctrl.switches.engage(KILL_MODEL, "big", by="ilya", reason="r")
        snap = ctrl.snapshot()
        assert snap["mode"] == MODE_CACHE_ONLY and snap["automatic_mode"] == MODE_NO_AGENTS
        assert snap["routing_mode"] == "emergency"
        assert snap["override"] == {"mode": MODE_CACHE_ONLY, "by": "ilya", "reason": "r", "expires_in_s": 100.0}
        assert snap["since_s"] == 5.0 and snap["changes"] == 1
        assert snap["kill_switches"] == ["model:big"]

    def test_expired_override_disappears_from_snapshot(self):
        ctrl, clock = make_controller()
        ctrl.override(MODE_LIGHT, by="ilya", reason="r", ttl_s=10)
        clock.advance(10)
        snap = ctrl.snapshot()
        assert snap["override"] is None and snap["mode"] == MODE_FULL

    def test_full_incident_scenario(self):
        """Сбой провайдера: breaker'ы разомкнулись, дежурный отключил агентов тенанта, потом всё восстановилось."""
        ctrl, clock = make_controller()
        breakers = FakeBreakers({"cloud:a": "closed", "cloud:b": "closed", "local:c": "closed", "local:d": "closed"})
        assert ctrl.evaluate(signals_from_health(breakers)) == MODE_FULL
        breakers.states["cloud:a"] = breakers.states["cloud:b"] = "open"       # 0.5 -> light
        ctrl.evaluate(signals_from_health(breakers))
        clock.advance(30)
        assert ctrl.evaluate(signals_from_health(breakers)) == MODE_LIGHT
        ctrl.switches.engage(KILL_TENANT, "acme", by="ilya", reason="тенант в цикле ретраев", ttl_s=3600)
        assert not ctrl.check(CAP_LLM, tenant="acme").allowed
        assert ctrl.check(CAP_LLM, tenant="beta").allowed
        breakers.states["cloud:a"] = breakers.states["cloud:b"] = "closed"
        ctrl.evaluate(signals_from_health(breakers))
        clock.advance(300)
        assert ctrl.evaluate(signals_from_health(breakers)) == MODE_NO_AGENTS
        ctrl.evaluate(signals_from_health(breakers))
        clock.advance(300)
        assert ctrl.evaluate(signals_from_health(breakers)) == MODE_FULL
        actions = [r.action for r in ctrl.audit.records]
        assert actions == [ACTION_MODE_AUTO, ACTION_KILL_ON, ACTION_MODE_AUTO, ACTION_MODE_AUTO]
