import json
import logging
from datetime import datetime, timedelta

import pytest

from app.routing.budget import BLOCK, DOWNGRADE, NORMAL
from app.routing.modes import (
    ACTION_QUEUE,
    ACTION_REFUSE,
    ACTION_SERVE,
    FEATURE_ASYNC_REPORT,
    FEATURE_PHOTO,
    MODE_NOTICES,
    MODE_PLANS,
    RETRIEVAL_FULL,
    RETRIEVAL_LEXICAL,
    RETRIEVAL_LIGHT,
    STALE_MAX_AGE_S,
    Mode,
    ModeConfig,
    ModeController,
    ModeDecision,
    ModeSignals,
    apply_mode,
    is_tool_allowed,
    signal_levels,
    source_unavailable,
    target_mode,
)
from app.routing.paths import ASYNC_PATH, FAST_PATH, SLOW_PATH
from app.routing.router import RouteDecision
from app.routing.tool_guard import ACTION_FALLBACK_SEARCH, ACTION_UNAVAILABLE
from app.routing.tools import Tool

STRONG = "strong-default"
MID = "mid-domestic"
SMALL = "small-local"


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def sig(**kwargs) -> ModeSignals:
    kwargs.setdefault("observations", 200)
    return ModeSignals(**kwargs)


GOOD = sig()
BAD = sig(fallback_share=0.12)            # выше порога degraded (0,10), ниже emergency (0,40)
VERY_BAD = sig(fallback_share=0.55)       # выше порога emergency
SEARCH_DOWN = sig(dependencies_down=frozenset({"vector_search"}))


def hold(controller, clock, signals, seconds, step=10.0):
    """Подаёт одни и те же сигналы каждые step секунд; возвращает последний режим."""
    mode = controller.mode
    elapsed = 0.0
    while elapsed <= seconds:
        mode = controller.evaluate(signals)
        clock.advance(step)
        elapsed += step
    return mode


def decision(model=MID, request_class="medium", tool=None, fallback=STRONG, reason="level:classifier;policy:standard:mid-domestic"):
    return RouteDecision(model=model, request_class=request_class, tool=tool, fallback_model=fallback, reason=reason)


def make_tool(**kwargs) -> Tool:
    base = dict(name="sales_report", kind="sql", description="Сводка продаж", backend="витрина «Аналитики и отчётности»",
                sensitivity="internal", latency_s=3.5, description_tokens=200, stale_ok=True)
    base.update(kwargs)
    return Tool(**base)


# ----------------------------------------------------------------------------------------------------------------------
# Задание 1: режимы, сигналы, гистерезис, контроллер
# ----------------------------------------------------------------------------------------------------------------------

@pytest.mark.unit
class TestModeAndSignalsUnit:
    def test_mode_values_and_levels(self):
        assert [m.value for m in Mode] == ["normal", "degraded", "emergency"]
        assert [m.level for m in Mode] == [0, 1, 2]
        assert Mode.EMERGENCY.level > Mode.DEGRADED.level > Mode.NORMAL.level

    def test_mode_is_string_comparable(self):
        assert Mode.DEGRADED == "degraded"

    def test_signals_defaults_are_calm(self):
        s = ModeSignals()
        assert (s.observations, s.fallback_share, s.error_share, s.latency_ratio) == (0, 0.0, 0.0, 1.0)
        assert s.retry_denied is False
        assert s.budget_state == NORMAL
        assert s.dependencies_down == frozenset()

    @pytest.mark.parametrize("kwargs", [
        {"observations": -1}, {"fallback_share": 1.2}, {"error_share": -0.1},
        {"latency_ratio": -1.0}, {"budget_state": "unknown"},
    ])
    def test_signals_validation(self, kwargs):
        with pytest.raises(ValueError):
            ModeSignals(**kwargs)

    def test_config_defaults_are_the_agreed_thresholds(self):
        c = ModeConfig()
        assert c.fallback_share == (0.10, 0.40)
        assert c.error_share == (0.05, 0.20)
        assert c.latency_ratio == (2.0, 4.0)
        assert c.exit_factor == 0.7
        assert c.min_observations == 20
        assert c.enter_hold_s == 30.0
        assert c.exit_hold_s == 300.0
        assert c.critical_dependencies == frozenset({"vector_search"})
        assert c.override_ttl_s == 7200.0

    @pytest.mark.parametrize("kwargs", [
        {"fallback_share": (0.4, 0.1)}, {"latency_ratio": (0.0, 3.0)}, {"exit_factor": 1.0},
        {"exit_factor": 0.0}, {"enter_hold_s": -1.0}, {"override_ttl_s": 0.0},
    ])
    def test_config_validation(self, kwargs):
        with pytest.raises(ValueError):
            ModeConfig(**kwargs)


@pytest.mark.unit
class TestSignalLevelsUnit:
    def test_calm_signals_give_no_levels(self):
        assert signal_levels(GOOD) == {}
        assert target_mode(GOOD) == Mode.NORMAL

    @pytest.mark.parametrize("name,value,expected", [
        ("fallback_share", 0.09, Mode.NORMAL), ("fallback_share", 0.10, Mode.DEGRADED),
        ("fallback_share", 0.39, Mode.DEGRADED), ("fallback_share", 0.40, Mode.EMERGENCY),
        ("error_share", 0.049, Mode.NORMAL), ("error_share", 0.05, Mode.DEGRADED), ("error_share", 0.20, Mode.EMERGENCY),
        ("latency_ratio", 1.9, Mode.NORMAL), ("latency_ratio", 3.0, Mode.DEGRADED), ("latency_ratio", 4.0, Mode.EMERGENCY),
    ])
    def test_entry_thresholds(self, name, value, expected):
        assert target_mode(sig(**{name: value})) == expected

    def test_slowdown_x3_of_incident_4_4_is_degraded_not_emergency(self):
        # замедление «Тензорлайна» в 3 раза: ухудшение, но не авария
        assert target_mode(sig(latency_ratio=3.0)) == Mode.DEGRADED

    def test_shares_ignored_on_small_sample(self):
        s = ModeSignals(observations=19, fallback_share=0.9, error_share=0.9, latency_ratio=9.0)
        assert signal_levels(s) == {}
        assert target_mode(s) == Mode.NORMAL

    def test_sample_threshold_is_inclusive(self):
        s = ModeSignals(observations=20, fallback_share=0.9)
        assert target_mode(s) == Mode.EMERGENCY

    def test_retry_denied_means_degraded_even_on_small_sample(self):
        assert target_mode(ModeSignals(observations=0, retry_denied=True)) == Mode.DEGRADED

    def test_budget_block_means_degraded_downgrade_does_not(self):
        assert target_mode(sig(budget_state=BLOCK)) == Mode.DEGRADED
        assert target_mode(sig(budget_state=DOWNGRADE)) == Mode.NORMAL

    def test_critical_dependency_means_emergency_even_on_small_sample(self):
        assert target_mode(ModeSignals(dependencies_down=frozenset({"vector_search"}))) == Mode.EMERGENCY

    def test_non_critical_dependency_does_not_switch_global_mode(self):
        # недоступна кадровая система: это вопрос одного инструмента, а не режима всего сервиса
        assert target_mode(sig(dependencies_down=frozenset({"hr_system"}))) == Mode.NORMAL

    def test_target_is_maximum_over_signals(self):
        s = sig(fallback_share=0.12, latency_ratio=4.5, retry_denied=True)
        assert target_mode(s) == Mode.EMERGENCY

    def test_levels_name_the_reasons(self):
        levels = signal_levels(sig(fallback_share=0.12, retry_denied=True, dependencies_down=frozenset({"vector_search"})))
        assert levels == {"fallback_share": 1, "retry_denied": 1, "dependencies_down": 2}

    def test_custom_config_is_respected(self):
        config = ModeConfig(fallback_share=(0.02, 0.05))
        assert target_mode(sig(fallback_share=0.03), config) == Mode.DEGRADED
        assert target_mode(sig(fallback_share=0.06), config) == Mode.EMERGENCY


@pytest.mark.unit
class TestHysteresisUnit:
    def test_emergency_holds_above_exit_threshold(self):
        # вход в emergency при 0,40, выход ниже 0,28 (= 0,40 · 0,7)
        assert target_mode(sig(fallback_share=0.30), current=Mode.EMERGENCY) == Mode.EMERGENCY
        assert target_mode(sig(fallback_share=0.30), current=Mode.NORMAL) == Mode.DEGRADED

    def test_emergency_relaxes_to_degraded_below_exit_threshold(self):
        assert target_mode(sig(fallback_share=0.25), current=Mode.EMERGENCY) == Mode.DEGRADED

    def test_degraded_holds_between_exit_and_entry(self):
        assert target_mode(sig(fallback_share=0.08), current=Mode.DEGRADED) == Mode.DEGRADED
        assert target_mode(sig(fallback_share=0.08), current=Mode.NORMAL) == Mode.NORMAL

    def test_degraded_released_below_exit_threshold(self):
        assert target_mode(sig(fallback_share=0.06), current=Mode.DEGRADED) == Mode.NORMAL

    def test_hold_never_lifts_above_current_level(self):
        # удержание не может поднять режим выше текущего
        assert target_mode(sig(latency_ratio=3.0), current=Mode.DEGRADED) == Mode.DEGRADED

    def test_latency_ratio_hysteresis(self):
        assert target_mode(sig(latency_ratio=1.5), current=Mode.DEGRADED) == Mode.DEGRADED   # 1,5 > 2,0 · 0,7
        assert target_mode(sig(latency_ratio=1.3), current=Mode.DEGRADED) == Mode.NORMAL
        assert target_mode(sig(latency_ratio=3.0), current=Mode.EMERGENCY) == Mode.EMERGENCY  # 3,0 > 4,0 · 0,7
        assert target_mode(sig(latency_ratio=2.7), current=Mode.EMERGENCY) == Mode.DEGRADED

    def test_dependency_has_no_numeric_hysteresis(self):
        assert target_mode(GOOD, current=Mode.EMERGENCY) == Mode.NORMAL


@pytest.mark.unit
class TestModeControllerUnit:
    def make(self, **kwargs):
        clock = FakeClock()
        return ModeController(ModeConfig(**kwargs), clock=clock), clock

    def test_starts_normal(self):
        controller, _ = self.make()
        assert controller.mode == Mode.NORMAL
        assert controller.automatic_mode == Mode.NORMAL
        assert controller.history == []

    def test_default_clock_works(self):
        controller = ModeController()
        assert controller.evaluate(GOOD) == Mode.NORMAL

    def test_escalation_waits_for_enter_hold(self):
        controller, clock = self.make()
        assert controller.evaluate(BAD) == Mode.NORMAL
        clock.advance(20)
        assert controller.evaluate(BAD) == Mode.NORMAL
        clock.advance(10)
        assert controller.evaluate(BAD) == Mode.DEGRADED

    def test_short_spike_is_ignored(self):
        controller, clock = self.make()
        controller.evaluate(BAD)
        clock.advance(20)
        controller.evaluate(GOOD)            # всплеск кончился раньше 30 секунд
        clock.advance(20)
        assert controller.evaluate(BAD) == Mode.NORMAL     # отсчёт начался заново
        assert controller.history == []

    def test_alternating_signals_do_not_switch_into_degraded(self):
        controller, clock = self.make()
        for i in range(30):
            controller.evaluate(BAD if i % 2 == 0 else GOOD)
            clock.advance(10)
        assert controller.mode == Mode.NORMAL
        assert controller.history == []

    def test_jump_straight_to_emergency(self):
        controller, clock = self.make()
        assert hold(controller, clock, VERY_BAD, 40) == Mode.EMERGENCY
        assert [c.to_mode for c in controller.history] == [Mode.EMERGENCY]

    def test_critical_dependency_gives_emergency(self):
        controller, clock = self.make()
        assert hold(controller, clock, SEARCH_DOWN, 40) == Mode.EMERGENCY

    def test_deescalation_waits_for_exit_hold(self):
        controller, clock = self.make()
        hold(controller, clock, BAD, 40)
        assert controller.mode == Mode.DEGRADED
        assert hold(controller, clock, GOOD, 250) == Mode.DEGRADED    # 5 минут ещё не прошло
        assert hold(controller, clock, GOOD, 80) == Mode.NORMAL

    def test_deescalation_goes_one_step_at_a_time(self):
        controller, clock = self.make()
        hold(controller, clock, VERY_BAD, 40)
        assert controller.mode == Mode.EMERGENCY
        hold(controller, clock, GOOD, 310)
        assert controller.mode == Mode.DEGRADED          # не сразу normal
        hold(controller, clock, GOOD, 310)
        assert controller.mode == Mode.NORMAL
        assert [(c.from_mode, c.to_mode) for c in controller.history] == [
            (Mode.NORMAL, Mode.EMERGENCY), (Mode.EMERGENCY, Mode.DEGRADED), (Mode.DEGRADED, Mode.NORMAL)]

    def test_relapse_resets_exit_timer(self):
        controller, clock = self.make()
        hold(controller, clock, BAD, 40)
        hold(controller, clock, GOOD, 200)
        hold(controller, clock, BAD, 10)                  # сигналы вернулись
        hold(controller, clock, GOOD, 200)
        assert controller.mode == Mode.DEGRADED          # отсчёт выхода пошёл заново

    def test_no_flapping_near_threshold(self):
        # доля запасных колеблется возле порога 0,10: вошли один раз и не выходим
        controller, clock = self.make()
        hold(controller, clock, sig(fallback_share=0.12), 40)
        for i in range(60):
            controller.evaluate(sig(fallback_share=0.12 if i % 2 == 0 else 0.08))
            clock.advance(10)
        assert controller.mode == Mode.DEGRADED
        assert len(controller.history) == 1

    def test_escalation_from_degraded_to_emergency(self):
        controller, clock = self.make()
        hold(controller, clock, BAD, 40)
        hold(controller, clock, VERY_BAD, 40)
        assert controller.mode == Mode.EMERGENCY

    def test_history_records_reason(self):
        controller, clock = self.make()
        hold(controller, clock, sig(fallback_share=0.12, retry_denied=True), 40)
        change = controller.history[0]
        assert change.source == "auto"
        assert "fallback_share" in change.reason and "retry_denied" in change.reason
        assert (change.from_mode, change.to_mode) == (Mode.NORMAL, Mode.DEGRADED)

    def test_mode_change_is_logged(self, caplog):
        controller, clock = self.make()
        with caplog.at_level(logging.WARNING):
            hold(controller, clock, BAD, 40)
        lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("mode_change ")]
        assert len(lines) == 1
        payload = json.loads(lines[0][len("mode_change "):])
        assert payload["from"] == "normal" and payload["to"] == "degraded" and payload["source"] == "auto"


@pytest.mark.unit
class TestManualOverrideUnit:
    def make(self):
        clock = FakeClock()
        return ModeController(clock=clock), clock

    def test_override_takes_effect_immediately(self):
        controller, _ = self.make()
        assert controller.override(Mode.EMERGENCY, by="duty-ilya") == Mode.EMERGENCY
        assert controller.mode == Mode.EMERGENCY
        assert controller.automatic_mode == Mode.NORMAL

    def test_override_wins_over_automatic_decisions(self):
        controller, clock = self.make()
        controller.override(Mode.NORMAL, by="duty-ilya")
        hold(controller, clock, VERY_BAD, 60)
        assert controller.mode == Mode.NORMAL                    # дежурный сказал «нормально»
        assert controller.automatic_mode == Mode.EMERGENCY       # а автоматика всё это время считала

    def test_override_expires_after_default_ttl(self):
        controller, clock = self.make()
        controller.override(Mode.DEGRADED, by="duty-ilya")
        clock.advance(7199)
        assert controller.mode == Mode.DEGRADED
        clock.advance(2)
        assert controller.mode == Mode.NORMAL

    def test_override_custom_ttl(self):
        controller, clock = self.make()
        controller.override(Mode.DEGRADED, by="duty-ilya", ttl_s=600)
        clock.advance(601)
        assert controller.mode == Mode.NORMAL

    def test_after_expiry_automatic_mode_returns(self):
        controller, clock = self.make()
        controller.override(Mode.NORMAL, by="duty-ilya", ttl_s=100)
        hold(controller, clock, VERY_BAD, 150)
        assert controller.mode == Mode.EMERGENCY

    def test_clear_override(self):
        controller, _ = self.make()
        controller.override(Mode.EMERGENCY, by="duty-ilya")
        assert controller.clear_override(by="duty-ilya") == Mode.NORMAL
        assert controller.mode == Mode.NORMAL

    def test_override_requires_author(self):
        controller, _ = self.make()
        with pytest.raises(ValueError):
            controller.override(Mode.EMERGENCY, by="")

    def test_override_ttl_must_be_positive(self):
        controller, _ = self.make()
        with pytest.raises(ValueError):
            controller.override(Mode.EMERGENCY, by="duty-ilya", ttl_s=0)

    def test_manual_changes_are_in_history_with_author(self):
        controller, _ = self.make()
        controller.override(Mode.DEGRADED, by="duty-ilya")
        change = controller.history[-1]
        assert change.source == "manual" and change.by == "duty-ilya"
        assert (change.from_mode, change.to_mode) == (Mode.NORMAL, Mode.DEGRADED)

    def test_manual_change_is_logged(self, caplog):
        controller, _ = self.make()
        with caplog.at_level(logging.WARNING):
            controller.override(Mode.EMERGENCY, by="duty-ilya")
        lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("mode_change ")]
        assert len(lines) == 1
        assert json.loads(lines[0][len("mode_change "):])["by"] == "duty-ilya"

    def test_snapshot(self):
        controller, clock = self.make()
        snap = controller.snapshot()
        assert snap["mode"] == "normal" and snap["automatic_mode"] == "normal"
        assert snap["override"] is None and snap["changes"] == 0
        controller.override(Mode.DEGRADED, by="duty-ilya", ttl_s=600)
        clock.advance(100)
        snap = controller.snapshot()
        assert snap["mode"] == "degraded" and snap["automatic_mode"] == "normal"
        assert snap["override"]["by"] == "duty-ilya" and snap["override"]["mode"] == "degraded"
        assert snap["override"]["expires_in_s"] == pytest.approx(500)
        assert snap["since_s"] == pytest.approx(100)
        assert snap["changes"] == 1


# ----------------------------------------------------------------------------------------------------------------------
# Задание 2: apply_mode и честные ответы при недоступной системе
# ----------------------------------------------------------------------------------------------------------------------

@pytest.mark.unit
class TestModePlansUnit:
    def test_normal_plan_changes_nothing(self):
        plan = MODE_PLANS[Mode.NORMAL]
        assert plan.retrieval == RETRIEVAL_FULL
        assert plan.max_top_k is None and plan.max_output_tokens is None
        assert not plan.use_cache and not plan.read_only_tools and plan.features_off == frozenset()

    def test_plans_get_stricter(self):
        d, e = MODE_PLANS[Mode.DEGRADED], MODE_PLANS[Mode.EMERGENCY]
        assert d.retrieval == RETRIEVAL_LIGHT and e.retrieval == RETRIEVAL_LEXICAL
        assert d.features_off < e.features_off
        assert FEATURE_ASYNC_REPORT in d.features_off and FEATURE_PHOTO in e.features_off
        assert not d.read_only_tools and e.read_only_tools

    def test_every_degraded_mode_has_a_notice(self):
        assert set(MODE_NOTICES) == {Mode.DEGRADED, Mode.EMERGENCY}
        assert all(text.strip() for text in MODE_NOTICES.values())


@pytest.mark.unit
class TestApplyModeUnit:
    def test_normal_mode_returns_decision_unchanged(self):
        d = decision()
        result = apply_mode(d, Mode.NORMAL, "standard", path=FAST_PATH)
        assert isinstance(result, ModeDecision)
        assert result.decision is d
        assert (result.mode, result.action, result.path, result.retrieval) == (Mode.NORMAL, ACTION_SERVE, FAST_PATH, RETRIEVAL_FULL)
        assert result.notice is None and not result.use_cache and not result.read_only_tools

    def test_degraded_standard_serves_with_light_retrieval(self):
        d = decision()
        result = apply_mode(d, Mode.DEGRADED, "standard")
        assert result.action == ACTION_SERVE
        assert result.retrieval == RETRIEVAL_LIGHT and result.max_top_k == 3 and result.use_cache is True
        assert result.notice == MODE_NOTICES[Mode.DEGRADED]
        assert result.decision.model == MID                       # модель не менялась: она здорова
        assert result.decision.reason == d.reason + ";mode:degraded"
        assert result.path == SLOW_PATH

    def test_original_decision_is_not_mutated(self):
        d = decision()
        apply_mode(d, Mode.EMERGENCY, "standard")
        assert d.model == MID and d.reason == "level:classifier;policy:standard:mid-domestic"

    def test_emergency_standard_short_answer_lexical(self):
        result = apply_mode(decision(model=STRONG, request_class="complex", fallback=MID), Mode.EMERGENCY, "standard")
        assert result.action == ACTION_SERVE
        assert result.retrieval == RETRIEVAL_LEXICAL and result.max_top_k == 3 and result.max_output_tokens == 300
        assert result.read_only_tools is True and result.use_cache is True
        assert result.notice == MODE_NOTICES[Mode.EMERGENCY]

    def test_frontline_is_served_in_emergency(self):
        assert apply_mode(decision(), Mode.EMERGENCY, "frontline").action == ACTION_SERVE

    def test_empty_reason_has_no_leading_separator(self):
        result = apply_mode(decision(reason=""), Mode.DEGRADED, "standard")
        assert result.decision.reason == "mode:degraded"

    def test_unknown_or_missing_tier_is_treated_as_standard(self):
        for tier in (None, "", "something-new"):
            result = apply_mode(decision(), Mode.EMERGENCY, tier)
            assert result.action == ACTION_SERVE and result.notice == MODE_NOTICES[Mode.EMERGENCY]

    def test_unhealthy_model_is_replaced_by_fallback(self):
        d = decision(model=MID, fallback=SMALL)
        result = apply_mode(d, Mode.DEGRADED, "standard", unhealthy_models={MID})
        assert result.decision.model == SMALL
        assert result.decision.fallback_model is None
        assert "mode_substituted:mid-domestic:small-local" in result.decision.reason
        assert result.decision.reason.startswith(d.reason)

    def test_healthy_model_is_kept(self):
        result = apply_mode(decision(), Mode.DEGRADED, "standard", unhealthy_models={STRONG})
        assert result.decision.model == MID
        assert "mode_substituted" not in result.decision.reason

    def test_unhealthy_model_without_fallback_stays(self):
        result = apply_mode(decision(fallback=None), Mode.DEGRADED, "standard", unhealthy_models={MID})
        assert result.decision.model == MID and result.action == ACTION_SERVE

    def test_batch_is_queued_in_degraded_and_emergency(self):
        for mode in (Mode.DEGRADED, Mode.EMERGENCY):
            result = apply_mode(decision(), mode, "batch")
            assert result.action == ACTION_QUEUE and result.path == ASYNC_PATH
            assert "mode_action:queue:tier:batch" in result.decision.reason

    def test_batch_is_untouched_in_normal(self):
        assert apply_mode(decision(), Mode.NORMAL, "batch").action == ACTION_SERVE

    @pytest.mark.parametrize("tier", ["executive", "legal"])
    def test_protected_tier_never_silently_degrades(self, tier):
        result = apply_mode(decision(), Mode.DEGRADED, tier)
        assert result.action == ACTION_SERVE
        assert result.retrieval == RETRIEVAL_FULL and result.max_top_k is None and result.use_cache is False
        assert result.notice is None
        assert result.decision.model == MID

    @pytest.mark.parametrize("tier", ["executive", "legal"])
    def test_protected_tier_is_queued_in_emergency(self, tier):
        result = apply_mode(decision(), Mode.EMERGENCY, tier)
        assert result.action == ACTION_QUEUE and result.path == ASYNC_PATH
        assert f"mode_action:queue:tier:{tier}" in result.decision.reason
        assert result.notice and "уведомлением" in result.notice

    @pytest.mark.parametrize("tier", ["executive", "legal"])
    def test_protected_tier_unhealthy_model_is_queued_not_replaced(self, tier):
        result = apply_mode(decision(model=STRONG, fallback=MID), Mode.DEGRADED, tier, unhealthy_models={STRONG})
        assert result.action == ACTION_QUEUE
        assert result.decision.model == STRONG                 # тихой замены нет

    def test_async_report_is_postponed_in_degraded(self):
        result = apply_mode(decision(), Mode.DEGRADED, "standard", path=ASYNC_PATH, feature=FEATURE_ASYNC_REPORT)
        assert result.action == ACTION_QUEUE and result.path == ASYNC_PATH
        assert "mode_action:queue:feature:async_report" in result.decision.reason

    def test_async_report_is_not_touched_in_normal(self):
        assert apply_mode(decision(), Mode.NORMAL, "standard", path=ASYNC_PATH, feature=FEATURE_ASYNC_REPORT).action == ACTION_SERVE

    def test_photo_is_served_in_degraded_but_refused_in_emergency(self):
        assert apply_mode(decision(model=STRONG), Mode.DEGRADED, "standard", feature=FEATURE_PHOTO).action == ACTION_SERVE
        result = apply_mode(decision(model=STRONG), Mode.EMERGENCY, "standard", feature=FEATURE_PHOTO)
        assert result.action == ACTION_REFUSE and result.notice
        assert "mode_action:refuse:feature:photo_recognition" in result.decision.reason

    def test_write_tool_is_refused_in_emergency(self):
        result = apply_mode(decision(tool="ticket_create"), Mode.EMERGENCY, "standard")
        assert result.action == ACTION_REFUSE
        assert "mode_action:refuse:read_only:ticket_create" in result.decision.reason

    def test_read_tool_is_allowed_in_emergency(self):
        result = apply_mode(decision(tool="stock_balance"), Mode.EMERGENCY, "standard")
        assert result.action == ACTION_SERVE and result.read_only_tools is True

    def test_write_tool_is_allowed_in_degraded(self):
        assert apply_mode(decision(tool="ticket_create"), Mode.DEGRADED, "standard").action == ACTION_SERVE

    def test_is_tool_allowed(self):
        assert is_tool_allowed(None, Mode.EMERGENCY)
        assert is_tool_allowed("ticket_create", Mode.NORMAL)
        assert is_tool_allowed("ticket_create", Mode.DEGRADED)
        assert not is_tool_allowed("ticket_create", Mode.EMERGENCY)
        assert is_tool_allowed("leave_balance", Mode.EMERGENCY)
        assert not is_tool_allowed("kassa_write", Mode.EMERGENCY, write_tools={"kassa_write"})


@pytest.mark.unit
class TestSourceUnavailableUnit:
    NOW = datetime(2026, 12, 30, 18, 30)

    def test_personal_tool_without_stale_ok_is_honestly_unavailable(self):
        tool = make_tool(name="leave_balance", backend="кадровая система (1С:ЗУП)", sensitivity="personal", stale_ok=False)
        result = source_unavailable(tool, last_success=self.NOW - timedelta(hours=1), now=self.NOW)
        assert result.action == ACTION_UNAVAILABLE
        assert "1С:ЗУП" in result.message and "недоступны" in result.message
        assert "30.12.2026" not in result.message            # даты старых данных тут нет: данных нет вообще

    def test_message_has_no_invented_numbers(self):
        tool = make_tool(name="leave_balance", backend="кадровая система", stale_ok=False)
        result = source_unavailable(tool, last_success=None, now=self.NOW)
        assert not any(ch.isdigit() for ch in result.message)

    def test_stale_ok_tool_gives_stale_data_with_explicit_date(self):
        last = datetime(2026, 12, 30, 7, 0)
        result = source_unavailable(make_tool(), last_success=last, now=self.NOW)
        assert result.action == ACTION_FALLBACK_SEARCH
        assert "30.12.2026 07:00" in result.message
        assert "витрина «Аналитики и отчётности»" in result.message
        assert "устаревш" in result.message

    def test_stale_ok_without_any_successful_read_is_unavailable(self):
        assert source_unavailable(make_tool(), last_success=None, now=self.NOW).action == ACTION_UNAVAILABLE

    def test_too_old_data_is_not_offered(self):
        last = self.NOW - timedelta(seconds=STALE_MAX_AGE_S + 60)
        assert source_unavailable(make_tool(), last_success=last, now=self.NOW).action == ACTION_UNAVAILABLE

    def test_data_exactly_at_max_age_is_offered(self):
        last = self.NOW - timedelta(seconds=STALE_MAX_AGE_S)
        assert source_unavailable(make_tool(), last_success=last, now=self.NOW).action == ACTION_FALLBACK_SEARCH

    def test_custom_max_age(self):
        last = self.NOW - timedelta(hours=3)
        assert source_unavailable(make_tool(), last_success=last, now=self.NOW, max_age_s=7200).action == ACTION_UNAVAILABLE

    def test_timestamp_from_the_future_is_not_trusted(self):
        last = self.NOW + timedelta(minutes=5)
        assert source_unavailable(make_tool(), last_success=last, now=self.NOW).action == ACTION_UNAVAILABLE

    def test_direct_tool_has_no_source(self):
        tool = make_tool(name="direct_answer", kind="direct", backend="модель", sensitivity="public",
                         latency_s=0.0, description_tokens=0, stale_ok=False)
        with pytest.raises(ValueError):
            source_unavailable(tool, last_success=None, now=self.NOW)


@pytest.mark.integration
class TestModesIntegration:
    """Нужен запущенный сервис «Навигатор» (docker compose up). Запуск вручную: pytest -m integration."""

    def test_mode_endpoint_reports_current_mode(self):
        pytest.skip("Требуется запущенный сервис: GET /metrics/mode и заголовок X-Mode")

    def test_manual_override_endpoint(self):
        pytest.skip("Требуется запущенный сервис: POST /admin/mode с ручным включением режима")
