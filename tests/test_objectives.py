import json
import logging
from dataclasses import replace
from types import SimpleNamespace

import pytest

from app.routing.budget import BLOCKED_MODEL, DOWNGRADE, NORMAL
from app.routing.capabilities import NO_MODEL
from app.routing.objectives import (
    DEFAULT_POLICIES_PATH,
    DEFAULT_PROFILES_PATH,
    OBJECTIVES,
    REQUEST_CLASSES,
    Objective,
    ModelProfile,
    Policy,
    PolicyBook,
    PolicyError,
    PolicyRouter,
    RequestNeeds,
    Scoring,
    Signals,
    check_constraints,
    dominated_by,
    implied_prices,
    load_policies,
    load_profiles,
    make_tier_of,
    needs_from_requirements,
    normalize,
    pareto_front,
    policies_from_dict,
    score_models,
    winner_stability,
)
from app.routing.router import RouteDecision, RouteRequest

# Профили для простого запроса из урока 5.4 (цены и задержки — как в model_profiles.yaml).
STRONG = ModelProfile("strong-default", 0.97, 2.00, 2.98, personal_data_allowed=False, images=True,
                      max_context=128000, batch_multiplier=0.5)
MID = ModelProfile("mid-domestic", 0.96, 0.40, 1.85, max_context=32000)
SMALL = ModelProfile("small-local", 0.92, 0.10, 1.16, max_context=16000)
LITE = ModelProfile("vector-lite", 0.86, 0.83, 2.40, max_context=32000)
SIMPLE_TABLE = [STRONG, MID, SMALL, LITE]


def make_policy(weights=(0.5, 0.3, 0.2), tier="test", **kwargs):
    """Политика с общими шкалами курса: качество 0,70..1,0; цена 0..2 ₽; задержка 0..2 с (для простого класса)."""
    scales = {
        "quality": (1.0, 0.70),
        "cost": (0.0, {"simple": 2.00, "medium": 3.62, "complex": 10.26}),
        "latency": (0.0, {"simple": 2.0, "medium": 5.0, "complex": 15.0}),
    }
    objectives = tuple(
        Objective(name, w, scales[name][0], scales[name][1]) for name, w in zip(OBJECTIVES, weights)
    )
    return Policy(tier=tier, objectives=objectives, **kwargs)


# ======================================================================================================
# Задание 1. Нормировка, фронт Парето, политика, жёсткие ограничения и оценка
# ======================================================================================================

@pytest.mark.unit
class TestNormalize:
    def test_endpoints_and_middle(self):
        assert normalize(0.7, worst=0.7, best=1.0) == pytest.approx(0.0)
        assert normalize(1.0, worst=0.7, best=1.0) == pytest.approx(1.0)
        assert normalize(0.85, worst=0.7, best=1.0) == pytest.approx(0.5)

    def test_cost_direction_worst_above_best(self):
        assert normalize(0.0, worst=2.0, best=0.0) == pytest.approx(1.0)
        assert normalize(0.5, worst=2.0, best=0.0) == pytest.approx(0.75)
        assert normalize(2.0, worst=2.0, best=0.0) == pytest.approx(0.0)

    def test_clipped_outside_range(self):
        assert normalize(11.9, worst=2.0, best=0.0) == 0.0
        assert normalize(0.2, worst=0.7, best=1.0) == 0.0
        assert normalize(-1.0, worst=2.0, best=0.0) == 1.0

    def test_degenerate_scale_rejected(self):
        with pytest.raises(ValueError):
            normalize(1.0, worst=1.0, best=1.0)

    def test_bad_numbers_rejected(self):
        with pytest.raises(ValueError):
            normalize(float("nan"), worst=2.0, best=0.0)
        with pytest.raises(ValueError):
            normalize(True, worst=2.0, best=0.0)


@pytest.mark.unit
class TestModelProfile:
    def test_valid_profile(self):
        p = ModelProfile("m", 0.9, 1.0, 2.0)
        assert p.personal_data_allowed is True and p.images is False and p.batch_multiplier == 1.0

    @pytest.mark.parametrize(
        "changes",
        [
            {"name": ""},
            {"quality": 1.2},
            {"quality": -0.1},
            {"cost_rub": -1.0},
            {"latency_s": 0.0},
            {"max_context": 0},
            {"max_context": 1.5},
            {"batch_multiplier": 0.0},
            {"batch_multiplier": 1.5},
            {"images": "да"},
            {"quality": True},
        ],
    )
    def test_invalid_profile_rejected(self, changes):
        values = dict(name="m", quality=0.9, cost_rub=1.0, latency_s=2.0)
        values.update(changes)
        with pytest.raises(PolicyError):
            ModelProfile(**values)


@pytest.mark.unit
class TestPareto:
    def test_vector_lite_is_dominated(self):
        assert pareto_front(SIMPLE_TABLE) == ["strong-default", "mid-domestic", "small-local"]
        assert dominated_by(SIMPLE_TABLE) == {"vector-lite": ["mid-domestic", "small-local"]}

    def test_all_non_dominated_trade_offs(self):
        assert dominated_by([STRONG, MID, SMALL]) == {}

    def test_front_keeps_input_order(self):
        assert pareto_front([SMALL, STRONG, MID]) == ["small-local", "strong-default", "mid-domestic"]

    def test_identical_profiles_do_not_dominate_each_other(self):
        twin = replace(MID, name="mid-twin")
        assert pareto_front([MID, twin]) == ["mid-domestic", "mid-twin"]

    def test_strictly_better_in_one_criterion_is_enough(self):
        slightly_slower = replace(MID, name="mid-slow", latency_s=1.86)
        assert pareto_front([MID, slightly_slower]) == ["mid-domestic"]
        assert dominated_by([MID, slightly_slower]) == {"mid-slow": ["mid-domestic"]}

    def test_duplicate_names_rejected(self):
        with pytest.raises(ValueError):
            pareto_front([MID, MID])

    def test_empty_input(self):
        assert pareto_front([]) == []
        assert dominated_by([]) == {}

    def test_dominated_model_never_wins_for_any_weights(self):
        # Свойство, ради которого фронт Парето вообще нужен: при неотрицательных весах выигрывает модель фронта.
        step = 0.1
        for i in range(11):
            for j in range(11 - i):
                w = (i * step, j * step, (10 - i - j) * step)
                best = score_models(SIMPLE_TABLE, make_policy(w), "simple").best
                assert best.name != "vector-lite"


@pytest.mark.unit
class TestObjectiveAndPolicy:
    def test_objective_validation(self):
        with pytest.raises(PolicyError):
            Objective("speed", 1.0, 0.0, 2.0)
        with pytest.raises(PolicyError):
            Objective("cost", -1.0, 0.0, 2.0)
        with pytest.raises(PolicyError):
            Objective("cost", 1.0, 2.0, 2.0)

    def test_worst_for_scalar_and_mapping(self):
        assert Objective("quality", 1.0, 1.0, 0.7).worst_for("complex") == 0.7
        o = Objective("cost", 1.0, 0.0, {"simple": 2.0, "complex": 10.0})
        assert o.worst_for("complex") == 10.0
        with pytest.raises(PolicyError):
            o.worst_for("medium")

    def test_worst_wildcard(self):
        o = Objective("cost", 1.0, 0.0, {"simple": 2.0, "*": 5.0})
        assert o.worst_for("medium") == 5.0

    def test_weights_are_normalized(self):
        policy = make_policy((5, 3, 2))
        assert policy.weights() == pytest.approx({"quality": 0.5, "cost": 0.3, "latency": 0.2})

    def test_pressure_boosts_cost_weight_before_normalization(self):
        policy = make_policy((0.5, 0.3, 0.2), budget_boost=2.0)
        w = policy.weights(pressure=True)
        assert sum(w.values()) == pytest.approx(1.0)
        assert w["cost"] == pytest.approx(0.6 / 1.3)
        assert w["quality"] == pytest.approx(0.5 / 1.3)

    def test_with_weights_does_not_touch_original(self):
        policy = make_policy((0.5, 0.3, 0.2), min_quality=0.9)
        other = policy.with_weights({"quality": 0.1, "cost": 0.1, "latency": 0.8})
        assert other.weights()["latency"] == pytest.approx(0.8)
        assert other.min_quality == 0.9
        assert policy.weights()["latency"] == pytest.approx(0.2)

    def test_per_class_limits(self):
        policy = make_policy(
            min_quality={"simple": 0.9, "complex": 0.95},
            max_latency_s={"simple": 2.0, "*": 20.0},
            max_cost_rub=6.0,
        )
        assert policy.min_quality_for("simple") == 0.9
        assert policy.min_quality_for("medium") == 0.0
        assert policy.max_latency_for("medium") == 20.0
        assert policy.max_cost_for("complex") == 6.0
        assert make_policy().max_cost_for("simple") is None

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"min_quality": 1.5},
            {"max_latency_s": 0},
            {"max_cost_rub": -1.0},
            {"allowed_models": frozenset()},
            {"budget_boost": 0.5},
            {"tier": ""},
        ],
    )
    def test_invalid_policy_rejected(self, kwargs):
        with pytest.raises(PolicyError):
            make_policy(**kwargs)

    def test_weights_must_cover_all_objectives_with_positive_sum(self):
        base = make_policy()
        with pytest.raises(PolicyError):
            Policy(tier="t", objectives=base.objectives[:2])
        with pytest.raises(PolicyError):
            make_policy((0, 0, 0))


@pytest.mark.unit
class TestCheckConstraints:
    def test_clean_request_has_no_violations(self):
        assert check_constraints(MID, make_policy(), "simple") == []

    def test_personal_data_blocks_strong(self):
        codes = check_constraints(STRONG, make_policy(), "simple", RequestNeeds(personal_data=True))
        assert codes == ["personal_data"]

    def test_image_blocks_text_models(self):
        needs = RequestNeeds(image=True)
        assert check_constraints(SMALL, make_policy(), "simple", needs) == ["modality:image"]
        assert check_constraints(STRONG, make_policy(), "simple", needs) == []

    def test_context(self):
        assert check_constraints(SMALL, make_policy(), "simple", RequestNeeds(tokens=16001)) == ["context"]
        assert check_constraints(SMALL, make_policy(), "simple", RequestNeeds(tokens=16000)) == []

    def test_quality_floor_is_inclusive(self):
        policy = make_policy(min_quality=0.92)
        assert check_constraints(SMALL, policy, "simple") == []
        assert check_constraints(LITE, policy, "simple") == ["quality"]

    def test_latency_and_cost_ceilings_are_inclusive(self):
        policy = make_policy(max_latency_s=1.85, max_cost_rub=0.40)
        assert check_constraints(MID, policy, "simple") == []
        assert check_constraints(STRONG, policy, "simple") == ["latency", "cost"]

    def test_live_latency_replaces_profile_latency(self):
        policy = make_policy(max_latency_s=2.0)
        assert check_constraints(MID, policy, "simple") == []
        assert check_constraints(MID, policy, "simple", latency_s=5.5) == ["latency"]

    def test_batch_discount_counts_toward_cost_ceiling(self):
        strong_complex = replace(STRONG, cost_rub=10.26)
        assert check_constraints(strong_complex, make_policy(max_cost_rub=6.0), "complex") == ["cost"]
        assert check_constraints(strong_complex, make_policy(max_cost_rub=6.0, batch=True), "complex") == []

    def test_allowed_models(self):
        policy = make_policy(allowed_models=frozenset({"small-local", "mid-domestic"}))
        assert check_constraints(STRONG, policy, "simple") == ["allowed_models"]
        assert check_constraints(MID, policy, "simple") == []

    def test_order_of_codes(self):
        policy = make_policy(min_quality=0.99, max_latency_s=1.0, max_cost_rub=0.01,
                             allowed_models=frozenset({"x"}))
        needs = RequestNeeds(personal_data=True, image=True, tokens=999999)
        assert check_constraints(STRONG, policy, "simple", needs) == [
            "allowed_models", "personal_data", "context", "quality", "latency", "cost",
        ]
        assert check_constraints(SMALL, policy, "simple", needs) == [
            "allowed_models", "modality:image", "context", "quality", "latency", "cost",
        ]

    def test_ignore_quality_only(self):
        policy = make_policy(min_quality=0.99)
        assert check_constraints(MID, policy, "simple", ignore={"quality"}) == []
        with pytest.raises(ValueError):
            check_constraints(MID, policy, "simple", ignore={"personal_data"})


@pytest.mark.unit
class TestScoreModels:
    def test_utility_of_each_model_matches_hand_calculation(self):
        # Веса 0,5 / 0,3 / 0,2; шкалы: качество 0,70..1,0; цена 0..2,00 ₽; задержка 0..2 с.
        scoring = score_models([STRONG, MID, SMALL], make_policy(), "simple")
        by_name = {s.name: s for s in scoring.ranked}
        assert by_name["small-local"].utility == pytest.approx(0.5 * (0.22 / 0.30) + 0.3 * 0.95 + 0.2 * 0.42)
        assert by_name["mid-domestic"].utility == pytest.approx(0.5 * (0.26 / 0.30) + 0.3 * 0.80 + 0.2 * 0.075)
        assert by_name["strong-default"].utility == pytest.approx(0.5 * (0.27 / 0.30) + 0.0 + 0.0)

    def test_parts_sum_to_utility(self):
        best = score_models([MID, SMALL], make_policy(), "simple").best
        assert set(best.parts) == set(OBJECTIVES)
        assert sum(best.parts.values()) == pytest.approx(best.utility)
        assert best.cost_rub == pytest.approx(0.10) and best.latency_s == pytest.approx(1.16)
        assert best.quality == pytest.approx(0.92)

    def test_ranking_and_margin(self):
        scoring = score_models([STRONG, MID, SMALL], make_policy(), "simple")
        assert [s.name for s in scoring.ranked] == ["small-local", "mid-domestic", "strong-default"]
        assert scoring.best.name == "small-local"
        assert scoring.margin == pytest.approx(scoring.ranked[0].utility - scoring.ranked[1].utility)

    def test_weights_change_the_winner(self):
        quality_first = make_policy((0.9, 0.05, 0.05))
        speed_first = make_policy((0.1, 0.1, 0.8))
        assert score_models([STRONG, MID, SMALL], quality_first, "simple").best.name == "mid-domestic"
        assert score_models([STRONG, MID, SMALL], speed_first, "simple").best.name == "small-local"

    def test_constraints_are_a_filter_not_a_weight(self):
        # Без порога качества «быстрый и дешёвый» выигрывает у сложного запроса, хотя верно отвечает в 30% случаев.
        small_complex = ModelProfile("small-local", 0.30, 0.51, 5.77, max_context=16000)
        strong_complex = ModelProfile("strong-default", 0.90, 10.26, 11.9, personal_data_allowed=False,
                                      images=True, max_context=128000)
        no_floor = make_policy((0.4, 0.3, 0.3))
        assert score_models([small_complex, strong_complex], no_floor, "complex").best.name == "small-local"
        with_floor = make_policy((0.4, 0.3, 0.3), min_quality=0.90)
        scoring = score_models([small_complex, strong_complex], with_floor, "complex")
        assert scoring.best.name == "strong-default"
        assert scoring.rejected == {"small-local": ("quality",)}

    def test_rejected_models_are_reported_with_codes(self):
        scoring = score_models(SIMPLE_TABLE, make_policy(), "simple", RequestNeeds(personal_data=True))
        assert scoring.rejected == {"strong-default": ("personal_data",)}
        assert "strong-default" not in [s.name for s in scoring.ranked]

    def test_no_admissible_models(self):
        scoring = score_models([STRONG], make_policy(), "simple", RequestNeeds(personal_data=True))
        assert isinstance(scoring, Scoring)
        assert scoring.ranked == () and scoring.best is None and scoring.margin is None

    def test_single_model_has_no_margin(self):
        assert score_models([MID], make_policy(), "simple").margin is None

    def test_budget_pressure_shifts_weights_without_breaking_floors(self):
        policy = make_policy((0.5, 0.3, 0.2), budget_boost=3.0, min_quality=0.90)
        normal = score_models([STRONG, MID, SMALL], policy, "simple", signals=Signals(budget_state=NORMAL))
        pressed = score_models([STRONG, MID, SMALL], policy, "simple", signals=Signals(budget_state=DOWNGRADE))
        assert pressed.margin > normal.margin          # дешёвая модель выигрывает увереннее
        assert {s.name for s in pressed.ranked} == {s.name for s in normal.ranked}   # пороги те же

    def test_pressure_flips_close_call(self):
        # Качество важнее цены: на простом запросе выигрывает mid-domestic (отрыв около 0,005).
        policy = make_policy((0.65, 0.20, 0.15), budget_boost=3.0)
        assert score_models([MID, SMALL], policy, "simple").best.name == "mid-domestic"
        pressed = score_models([MID, SMALL], policy, "simple", signals=Signals(budget_state=DOWNGRADE))
        assert pressed.best.name == "small-local"

    def test_live_latency_changes_score_and_filter(self):
        slow_mid = Signals(live_latency_s={"mid-domestic": 8.7})
        policy = make_policy((0.5, 0.3, 0.2), max_latency_s=5.0)
        scoring = score_models([MID, SMALL], policy, "medium", signals=slow_mid)
        assert scoring.rejected == {"mid-domestic": ("latency",)}
        assert scoring.best.name == "small-local"
        soft = score_models([MID, SMALL], make_policy((0.5, 0.3, 0.2)), "medium", signals=slow_mid)
        mid_row = [s for s in soft.ranked if s.name == "mid-domestic"][0]
        assert mid_row.latency_s == 8.7 and mid_row.parts["latency"] == 0.0

    def test_batch_halves_effective_cost(self):
        policy = make_policy((0.0, 1.0, 0.0), batch=True)
        scored = score_models([STRONG, MID], policy, "simple").ranked
        strong_row = [s for s in scored if s.name == "strong-default"][0]
        assert strong_row.cost_rub == pytest.approx(1.0)
        assert strong_row.parts["cost"] == pytest.approx(0.5)

    def test_tie_break_by_cost_then_name(self):
        a = ModelProfile("b-model", 0.9, 1.0, 1.0)
        b = ModelProfile("a-model", 0.9, 1.0, 1.0)
        c = ModelProfile("c-cheap", 0.9, 0.5, 1.0)
        policy = make_policy((1.0, 0.0, 0.0))
        assert [s.name for s in score_models([a, b, c], policy, "simple").ranked] == ["c-cheap", "a-model", "b-model"]

    def test_relax_picks_best_quality_among_weak(self):
        policy = make_policy((0.2, 0.6, 0.2), min_quality=0.99)
        assert score_models([MID, SMALL], policy, "simple").best is None
        relaxed = score_models([MID, SMALL], policy, "simple", relax=True)
        assert relaxed.best.name == "mid-domestic"      # лучшая из слабых, а не самая дешёвая
        assert relaxed.rejected == {}

    def test_relax_does_not_waive_other_constraints(self):
        policy = make_policy(min_quality=0.99)
        relaxed = score_models([STRONG, MID], policy, "simple", RequestNeeds(personal_data=True), relax=True)
        assert relaxed.best.name == "mid-domestic"
        assert relaxed.rejected == {"strong-default": ("personal_data",)}

    def test_duplicate_names_rejected(self):
        with pytest.raises(ValueError):
            score_models([MID, MID], make_policy(), "simple")

    def test_arguments_are_not_mutated(self):
        profiles = [STRONG, MID, SMALL]
        policy = make_policy()
        score_models(profiles, policy, "simple")
        assert profiles == [STRONG, MID, SMALL]
        assert policy.weights() == pytest.approx({"quality": 0.5, "cost": 0.3, "latency": 0.2})


@pytest.mark.unit
class TestImpliedPrices:
    def test_exchange_rate_from_weights_and_scales(self):
        # Вес на единицу шкалы: качество 0,5/0,30 на 1,0 доли, цена 0,3/2,00 на ₽, задержка 0,2/2 на секунду.
        prices = implied_prices(make_policy((0.5, 0.3, 0.2)), "simple")
        assert prices["rub_per_pp"] == pytest.approx((0.5 / 0.30 / 100) / (0.3 / 2.0))
        assert prices["rub_per_second"] == pytest.approx((0.2 / 2.0) / (0.3 / 2.0))

    def test_same_weights_mean_different_money_in_different_classes(self):
        policy = make_policy((0.5, 0.3, 0.2))
        simple = implied_prices(policy, "simple")["rub_per_pp"]
        complex_ = implied_prices(policy, "complex")["rub_per_pp"]
        assert complex_ == pytest.approx(simple * 10.26 / 2.00)

    def test_zero_cost_weight_has_no_exchange_rate(self):
        with pytest.raises(ValueError):
            implied_prices(make_policy((0.5, 0.0, 0.5)), "simple")


@pytest.mark.unit
class TestWinnerStability:
    def test_single_admissible_model_is_fully_stable(self):
        assert winner_stability([SMALL], make_policy(), "simple") == 1.0

    def test_stability_in_unit_interval_and_grid_size(self):
        value = winner_stability([STRONG, MID, SMALL], make_policy(), "simple", step=0.5)
        # Сетка шага 0,5: 6 троек весов; победитель исходной политики (small-local) выигрывает на части из них.
        assert value in {k / 6 for k in range(7)}

    def test_close_call_is_less_stable_than_clear_win(self):
        clear = make_policy((0.5, 0.3, 0.2), min_quality=0.95)   # остаются только strong и mid
        fragile = make_policy((0.65, 0.20, 0.15))                # mid и small почти равны
        s_clear = winner_stability([STRONG, MID], clear, "simple")
        s_fragile = winner_stability([MID, SMALL], fragile, "simple")
        assert 0.0 < s_fragile < 1.0
        assert s_fragile < 1.0 and s_clear >= 0.0

    def test_no_admissible_models_counts_as_stable(self):
        assert winner_stability([STRONG], make_policy(), "simple", RequestNeeds(personal_data=True)) == 1.0

    def test_bad_step_rejected(self):
        for step in (0, -0.1, 1.5, 0.3):
            with pytest.raises(ValueError):
                winner_stability([MID, SMALL], make_policy(), "simple", step=step)


# ======================================================================================================
# Задание 2. Политики из YAML, уровни обслуживания и PolicyRouter
# ======================================================================================================

def policy_dict():
    return {
        "version": 1,
        "default_tier": "standard",
        "scales": {
            "quality": {"worst": 0.70, "best": 1.0},
            "cost": {"worst": {"simple": 2.0, "medium": 3.62, "complex": 10.26}, "best": 0.0},
            "latency": {"worst": {"simple": 2.0, "medium": 5.0, "complex": 15.0}, "best": 0.0},
        },
        "tiers": {
            "standard": {"weights": {"quality": 0.5, "cost": 0.3, "latency": 0.2},
                         "min_quality": {"simple": 0.90, "medium": 0.85, "complex": 0.90}},
            "legal": {"weights": {"quality": 0.8, "cost": 0.05, "latency": 0.15}, "min_quality": 0.97,
                      "allowed_models": ["strong-default"], "budget_boost": 1.0, "title": "Юристы"},
        },
        "assignments": {"departments": {"legal": "legal"}},
    }


@pytest.mark.unit
class TestLoadProfiles:
    def test_default_file_enabled_models(self):
        profiles = load_profiles()
        assert list(profiles) == list(REQUEST_CLASSES)
        assert list(profiles["simple"]) == ["strong-default", "mid-domestic", "small-local"]
        mid = profiles["medium"]["mid-domestic"]
        assert (mid.quality, mid.cost_rub, mid.latency_s) == (0.86, 0.72, 2.89)
        assert mid.personal_data_allowed is True and mid.images is False and mid.max_context == 32000
        strong = profiles["complex"]["strong-default"]
        assert strong.personal_data_allowed is False and strong.images is True and strong.batch_multiplier == 0.5

    def test_disabled_model_is_included_on_request(self):
        profiles = load_profiles(include_disabled=True)
        assert "vector-lite" in profiles["simple"]
        assert pareto_front(profiles["simple"].values()) == ["strong-default", "mid-domestic", "small-local"]

    def test_quality_grows_with_model_level_in_every_class(self):
        for table in load_profiles().values():
            assert table["strong-default"].quality >= table["mid-domestic"].quality >= table["small-local"].quality

    def test_broken_files(self, tmp_path):
        empty = tmp_path / "empty.yaml"
        empty.write_text("", encoding="utf-8")
        with pytest.raises(PolicyError):
            load_profiles(empty)
        broken = tmp_path / "broken.yaml"
        broken.write_text("models:\n  m:\n    personal_data_allowed: true\n", encoding="utf-8")
        with pytest.raises(PolicyError):
            load_profiles(broken)


@pytest.mark.unit
class TestPolicyLoading:
    def test_from_dict(self):
        book = policies_from_dict(policy_dict())
        assert isinstance(book, PolicyBook)
        assert set(book.tiers) == {"standard", "legal"} and book.default_tier == "standard"
        legal = book.tiers["legal"]
        assert legal.title == "Юристы" and legal.allowed_models == frozenset({"strong-default"})
        assert legal.min_quality_for("simple") == 0.97
        assert legal.objective("cost").worst_for("medium") == 3.62       # шкала общая для всех уровней
        assert book.tiers["standard"].weights() == pytest.approx({"quality": 0.5, "cost": 0.3, "latency": 0.2})
        assert book.departments == {"legal": "legal"}

    @pytest.mark.parametrize(
        "mutate",
        [
            lambda d: d["tiers"]["standard"].pop("weights"),
            lambda d: d["tiers"]["standard"]["weights"].pop("latency"),
            lambda d: d["tiers"]["standard"].update(colour="red"),
            lambda d: d["scales"].pop("cost"),
            lambda d: d["scales"]["quality"].pop("best"),
            lambda d: d.update(default_tier="vip"),
            lambda d: d["assignments"]["departments"].update(hr="vip"),
            lambda d: d.update(extra=1),
            lambda d: d["tiers"]["standard"].update(min_quality=7),
            lambda d: d["tiers"]["standard"]["weights"].update(cost="много"),
        ],
    )
    def test_broken_config_raises_policy_error(self, mutate):
        raw = policy_dict()
        mutate(raw)
        with pytest.raises(PolicyError):
            policies_from_dict(raw)

    def test_assignments_are_optional(self):
        raw = policy_dict()
        del raw["assignments"]
        assert policies_from_dict(raw).departments == {}

    def test_default_file(self):
        book = load_policies()
        assert list(book.tiers) == ["standard", "executive", "frontline", "batch", "legal"]
        assert book.default_tier == "standard"
        assert book.departments["bi-reports"] == "batch" and book.departments["legal"] == "legal"
        assert book.tiers["batch"].batch is True and book.tiers["batch"].max_cost_rub == 6.0
        assert book.tiers["frontline"].max_latency_for("simple") == 2.0
        assert book.tiers["executive"].allow_relax is False and book.tiers["standard"].allow_relax is True

    def test_empty_file(self, tmp_path):
        path = tmp_path / "p.yaml"
        path.write_text("", encoding="utf-8")
        with pytest.raises(PolicyError):
            load_policies(path)

    def test_policy_lookup_falls_back_to_default(self, caplog):
        book = policies_from_dict(policy_dict())
        assert book.policy("legal").tier == "legal"
        assert book.policy(None).tier == "standard"
        with caplog.at_level(logging.WARNING):
            assert book.policy("vip").tier == "standard"
        assert any("vip" in record.getMessage() for record in caplog.records)

    def test_the_default_policies_reproduce_class_routing_for_standard_tier(self):
        # Проверка на регрессию: уровень по умолчанию даёт ту же схему, что и маршрутизация по классам из курса.
        book, profiles = load_policies(), load_profiles()
        expected = {"simple": "small-local", "medium": "mid-domestic", "complex": "strong-default"}
        for request_class, model in expected.items():
            best = score_models(profiles[request_class].values(), book.tiers["standard"], request_class).best
            assert best.name == model

    def test_tiers_differ_where_requirements_differ(self):
        book, profiles = load_policies(), load_profiles()

        def choose(tier, request_class, **kwargs):
            return score_models(profiles[request_class].values(), book.tiers[tier], request_class, **kwargs).best.name

        assert choose("executive", "simple") == "mid-domestic"
        assert choose("executive", "medium") == "strong-default"
        assert choose("legal", "simple") == "strong-default"
        assert choose("frontline", "simple") == "small-local"
        slow_mid = {"signals": Signals(live_latency_s={"mid-domestic": 8.67})}
        assert choose("frontline", "medium") == "mid-domestic"
        assert choose("frontline", "medium", **slow_mid) == "strong-default"    # крайний срок 5 с — ограничение
        assert choose("standard", "medium", **slow_mid) == "mid-domestic"       # потолок 10 с ещё не нарушен
        assert choose("batch", "medium", **slow_mid) == "mid-domestic"


@pytest.mark.unit
class TestTierOf:
    def test_priority_user_then_department_then_default(self):
        book = policies_from_dict(policy_dict())
        tier_of = make_tier_of(book, user_overrides={"u-17": "legal"})
        assert tier_of(RouteRequest(text="?", user_id="u-17", department="stores")) == "legal"
        assert tier_of(RouteRequest(text="?", user_id="u-1", department="legal")) == "legal"
        assert tier_of(RouteRequest(text="?", user_id="u-1", department="stores")) == "standard"
        assert tier_of(RouteRequest(text="?")) == "standard"

    def test_unknown_tier_in_overrides_fails_at_creation(self):
        book = policies_from_dict(policy_dict())
        with pytest.raises(PolicyError):
            make_tier_of(book, user_overrides={"u-17": "vip"})


@pytest.mark.unit
class TestNeedsAdapter:
    def test_from_requirements(self):
        req = SimpleNamespace(personal_data=True, modalities=frozenset({"text", "image"}),
                              input_chars=2400, max_output_tokens=800)
        needs = needs_from_requirements(req)
        assert needs.personal_data is True and needs.image is True
        assert needs.tokens == 1100 + 800          # ceil(2400 * 1,1 / 2,4) = 1100

    def test_empty_input(self):
        req = SimpleNamespace(personal_data=False, modalities=frozenset({"text"}), input_chars=0, max_output_tokens=120)
        assert needs_from_requirements(req) == RequestNeeds(personal_data=False, image=False, tokens=120)


class FakeBase:
    def __init__(self, decision):
        self.decision = decision
        self.calls = 0

    def route(self, request):
        self.calls += 1
        return self.decision


def decision_for(model, request_class, fallback=None, reason="class:x"):
    return RouteDecision(model=model, request_class=request_class, fallback_model=fallback, reason=reason)


def make_router(decision, **kwargs):
    book = kwargs.pop("book", None) or load_policies()
    profiles = kwargs.pop("profiles", None) or load_profiles()
    return PolicyRouter(FakeBase(decision), book, profiles, **kwargs)


ALL_MODELS = lambda request, decision: ["strong-default", "mid-domestic", "small-local"]   # noqa: E731


@pytest.mark.unit
class TestPolicyRouter:
    def test_chooses_by_policy_among_admissible_models(self):
        base = decision_for("strong-default", "simple", fallback="mid-domestic", reason="class:simple")
        router = make_router(base, admissible_of=ALL_MODELS)
        result = router.route(RouteRequest(text="Сколько дней отпуска?", request_id="r1", department="stores"))
        assert result.model == "small-local"
        assert result.fallback_model == "mid-domestic"
        assert result.request_class == "simple"
        assert result.reason == "class:simple;policy:frontline:small-local"

    def test_default_candidates_are_models_of_base_decision(self):
        base = decision_for("strong-default", "simple", fallback="mid-domestic", reason="")
        router = make_router(base)
        result = router.route(RouteRequest(text="?", department=""))
        assert result.model == "mid-domestic" and result.fallback_model == "strong-default"
        assert result.reason == "policy:standard:mid-domestic"       # без ведущей «;»

    def test_tier_from_user_override(self):
        book = load_policies()
        router = make_router(decision_for("small-local", "medium", reason="class:medium"), book=book,
                             admissible_of=ALL_MODELS, tier_of=make_tier_of(book, {"u-ceo": "executive"}))
        result = router.route(RouteRequest(text="?", user_id="u-ceo", department="stores"))
        assert result.model == "strong-default"
        assert result.reason.endswith("policy:executive:strong-default")

    def test_personal_data_never_goes_to_strong(self):
        router = make_router(decision_for("small-local", "simple", reason="class:simple"),
                             admissible_of=ALL_MODELS,
                             needs_of=lambda request, decision: RequestNeeds(personal_data=True),
                             tier_of=lambda request: "executive")
        result = router.route(RouteRequest(text="?"))
        assert result.model == "mid-domestic"
        assert "strong-default" not in (result.model, result.fallback_model)

    def test_image_goes_only_to_strong(self):
        router = make_router(decision_for("small-local", "simple"), admissible_of=ALL_MODELS,
                             needs_of=lambda request, decision: RequestNeeds(image=True),
                             tier_of=lambda request: "standard")
        assert router.route(RouteRequest(text="фото ценника")).model == "strong-default"

    def test_nothing_admissible_is_an_honest_refusal(self):
        router = make_router(decision_for("small-local", "complex", reason="class:complex"),
                             admissible_of=ALL_MODELS,
                             needs_of=lambda request, decision: RequestNeeds(personal_data=True),
                             tier_of=lambda request: "executive")
        result = router.route(RouteRequest(text="?"))
        assert result.model == NO_MODEL and result.fallback_model is None
        assert result.reason == "class:complex;policy:executive:none:personal_data,quality"
        assert result.request_class == "complex"

    def test_relaxation_only_where_policy_allows_it(self):
        needs_of = lambda request, decision: RequestNeeds(personal_data=True)   # noqa: E731
        standard = make_router(decision_for("small-local", "complex", reason="class:complex"),
                               admissible_of=ALL_MODELS, needs_of=needs_of, tier_of=lambda request: "standard")
        result = standard.route(RouteRequest(text="?"))
        assert result.model == "mid-domestic"        # лучшая из слабых: 55%, а не дешёвая small-local с 30%
        assert result.fallback_model == "small-local"
        assert result.reason == "class:complex;policy:standard:mid-domestic:relaxed"
        legal = make_router(decision_for("small-local", "complex"), admissible_of=ALL_MODELS, needs_of=needs_of,
                            tier_of=lambda request: "legal")
        assert legal.route(RouteRequest(text="?")).model == NO_MODEL

    def test_budget_pressure_is_marked_and_uses_boosted_weights(self):
        router = make_router(decision_for("small-local", "medium", reason="class:medium"),
                             admissible_of=ALL_MODELS, signals_of=lambda r: Signals(budget_state=DOWNGRADE),
                             tier_of=lambda request: "standard")
        result = router.route(RouteRequest(text="?", department="category"))
        assert result.model == "mid-domestic"
        assert result.reason == "class:medium;policy:standard:mid-domestic:budget"

    def test_live_latency_moves_frontline_to_strong(self):
        slow = Signals(live_latency_s={"mid-domestic": 8.67})
        router = make_router(decision_for("mid-domestic", "medium", reason="class:medium"),
                             admissible_of=ALL_MODELS, signals_of=lambda r: slow,
                             tier_of=lambda request: "frontline")
        assert router.route(RouteRequest(text="?")).model == "strong-default"

    def test_unclear_class_is_treated_as_complex(self):
        router = make_router(decision_for("strong-default", None), admissible_of=ALL_MODELS,
                             tier_of=lambda request: "standard")
        assert router.route(RouteRequest(text="?")).model == "strong-default"

    def test_refusals_pass_through_unchanged(self):
        for model in (NO_MODEL, BLOCKED_MODEL):
            decision = decision_for(model, "simple")
            router = make_router(decision, admissible_of=ALL_MODELS)
            assert router.route(RouteRequest(text="?")) is decision

    def test_candidate_without_profile_is_skipped(self):
        router = make_router(decision_for("small-local", "simple"),
                             admissible_of=lambda request, decision: ["code-local", "small-local"])
        assert router.route(RouteRequest(text="?")).model == "small-local"

    def test_no_profiles_at_all_leaves_decision_with_a_note(self):
        base = decision_for("code-local", "simple", reason="class:simple")
        router = make_router(base)
        result = router.route(RouteRequest(text="?"))
        assert result.model == "code-local"
        assert result.reason == "class:simple;policy:standard:no_profile"

    def test_failing_tier_and_signals_fall_back_to_defaults(self):
        def boom(*args):
            raise RuntimeError("недоступно")

        router = make_router(decision_for("small-local", "simple"), admissible_of=ALL_MODELS,
                             tier_of=boom, signals_of=boom)
        result = router.route(RouteRequest(text="?"))
        assert result.model == "small-local"                 # уровень по умолчанию, сигналы нейтральные
        assert result.reason.endswith("policy:standard:small-local")

    def test_failing_needs_means_personal_data_present(self):
        def boom(*args):
            raise RuntimeError("детектор недоступен")

        decision = decision_for("strong-default", "complex")
        healthy = make_router(decision, admissible_of=ALL_MODELS, tier_of=lambda r: "executive",
                              needs_of=lambda r, d: RequestNeeds())
        assert healthy.route(RouteRequest(text="?")).model == "strong-default"
        broken = make_router(decision, admissible_of=ALL_MODELS, tier_of=lambda r: "executive", needs_of=boom)
        assert broken.route(RouteRequest(text="?")).model == NO_MODEL    # ломаемся в безопасную сторону

    def test_admissible_of_failure_falls_back_to_base_model(self):
        def boom(*args):
            raise RuntimeError("матрица недоступна")

        router = make_router(decision_for("small-local", "simple"), admissible_of=boom)
        assert router.route(RouteRequest(text="?")).model == "small-local"

    def test_base_exceptions_propagate(self):
        class Broken:
            def route(self, request):
                raise RuntimeError("база")

        router = PolicyRouter(Broken(), load_policies(), load_profiles())
        with pytest.raises(RuntimeError):
            router.route(RouteRequest(text="?"))

    def test_request_and_base_decision_are_not_mutated(self):
        base = decision_for("strong-default", "simple", fallback="mid-domestic", reason="class:simple")
        router = make_router(base, admissible_of=ALL_MODELS)
        request = RouteRequest(text="?", department="stores")
        assert router.route(request).model == "small-local"
        assert base == decision_for("strong-default", "simple", fallback="mid-domestic", reason="class:simple")
        assert request == RouteRequest(text="?", department="stores")

    def test_default_model_attribute(self):
        base = FakeBase(decision_for("small-local", "simple"))
        base.default_model = "mid-domestic"
        assert PolicyRouter(base, load_policies(), load_profiles()).default_model == "mid-domestic"
        assert PolicyRouter(FakeBase(decision_for("small-local", "simple")), load_policies(),
                            load_profiles()).default_model == "strong-default"

    def test_profiles_must_cover_all_classes(self):
        profiles = load_profiles()
        del profiles["medium"]
        with pytest.raises(PolicyError):
            PolicyRouter(FakeBase(decision_for("small-local", "simple")), load_policies(), profiles)

    def test_log_line_has_no_request_text(self, caplog):
        router = make_router(decision_for("small-local", "simple", reason="class:simple"),
                             admissible_of=ALL_MODELS, tier_of=lambda request: "frontline")
        with caplog.at_level(logging.INFO):
            router.route(RouteRequest(text="Паспорт 4510 123456, остаток отпуска", request_id="r-42"))
        lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("policy_decision ")]
        assert len(lines) == 1
        payload = json.loads(lines[0][len("policy_decision "):])
        assert payload["request_id"] == "r-42" and payload["tier"] == "frontline"
        assert payload["model"] == "small-local" and payload["request_class"] == "simple"
        assert payload["pressure"] is False
        assert set(payload) == {"request_id", "tier", "request_class", "model", "utility", "margin", "pressure"}
        assert "4510" not in lines[0] and "отпуска" not in lines[0]


@pytest.mark.unit
class TestSubstitute:
    """Закрытие долга урока 5.3: жёсткие ограничения проверяются после ЛЮБОЙ замены модели."""

    def route_and_context(self, model, request_class, needs, tier="standard", fallback=None):
        base = decision_for(model, request_class, fallback=fallback, reason="class:x")
        router = make_router(base, admissible_of=ALL_MODELS, needs_of=lambda r, d: needs,
                             tier_of=lambda r: tier)
        return router, base

    def test_ladder_cannot_lower_photo_request(self):
        router, base = self.route_and_context("strong-default", "medium", RequestNeeds(image=True))
        result = router.substitute(RouteRequest(text="фото"), base, "mid-domestic", source="budget")
        assert result.model == "strong-default"
        assert result.reason == "class:x;substitution_rejected:budget:mid-domestic:modality:image"

    def test_latency_guard_cannot_send_personal_data_to_strong(self):
        router, base = self.route_and_context("mid-domestic", "medium", RequestNeeds(personal_data=True))
        result = router.substitute(RouteRequest(text="?"), base, "strong-default", source="latency_guard")
        assert result.model == "mid-domestic"
        assert result.reason == "class:x;substitution_rejected:latency_guard:strong-default:personal_data"

    def test_quality_floor_blocks_downgrade_of_complex_request(self):
        # Лестница из урока 3.4 переводила сложные запросы на mid-domestic (55% вместо 90%): пороги это запрещают.
        router, base = self.route_and_context("strong-default", "complex", RequestNeeds())
        result = router.substitute(RouteRequest(text="?"), base, "mid-domestic", source="budget")
        assert result.model == "strong-default" and result.reason.endswith(":mid-domestic:quality")

    def test_allowed_substitution_is_applied(self):
        router, base = self.route_and_context("mid-domestic", "medium", RequestNeeds(), fallback="strong-default")
        result = router.substitute(RouteRequest(text="?"), base, "strong-default", source="latency_guard")
        assert result.model == "strong-default"
        assert result.fallback_model is None          # запасная совпала с новой моделью
        assert result.reason == "class:x;substituted:latency_guard:strong-default"

    def test_fallback_is_kept_when_different(self):
        router, base = self.route_and_context("strong-default", "simple", RequestNeeds(), fallback="small-local")
        result = router.substitute(RouteRequest(text="?"), base, "mid-domestic", source="budget")
        assert result.model == "mid-domestic" and result.fallback_model == "small-local"

    def test_same_model_returns_same_decision(self):
        router, base = self.route_and_context("mid-domestic", "medium", RequestNeeds())
        assert router.substitute(RouteRequest(text="?"), base, "mid-domestic", source="budget") is base

    def test_unknown_model_is_rejected_as_no_profile(self):
        router, base = self.route_and_context("mid-domestic", "medium", RequestNeeds())
        result = router.substitute(RouteRequest(text="?"), base, "code-local", source="budget")
        assert result.model == "mid-domestic" and result.reason.endswith(":code-local:no_profile")

    def test_live_latency_of_target_is_checked(self):
        slow = Signals(live_latency_s={"small-local": 6.0})
        base = decision_for("mid-domestic", "simple", reason="class:x")
        router = make_router(base, admissible_of=ALL_MODELS, signals_of=lambda r: slow,
                             tier_of=lambda r: "frontline")
        result = router.substitute(RouteRequest(text="?"), base, "small-local", source="budget")
        assert result.model == "mid-domestic" and result.reason.endswith(":small-local:latency")

    def test_empty_source_rejected(self):
        router, base = self.route_and_context("mid-domestic", "medium", RequestNeeds())
        with pytest.raises(ValueError):
            router.substitute(RouteRequest(text="?"), base, "strong-default", source="")

    def test_original_decision_is_not_mutated(self):
        router, base = self.route_and_context("mid-domestic", "medium", RequestNeeds())
        result = router.substitute(RouteRequest(text="?"), base, "strong-default", source="budget")
        assert result.model == "strong-default"
        assert base.model == "mid-domestic" and base.reason == "class:x"


@pytest.mark.integration
class TestConsistencyWithEarlierFiles:
    """Нужны реализованные уроки 2.3 и 5.2: профили согласованы с реестром и матрицей возможностей."""

    def test_profiles_match_capability_matrix(self):
        from app.routing.capabilities import load_matrix

        matrix = load_matrix()
        if matrix is None:
            pytest.skip("урок 5.2 ещё не реализован: load_matrix() возвращает None")
        for table in load_profiles().values():
            for name, profile in table.items():
                spec = matrix.get(name)
                assert profile.personal_data_allowed == spec.personal_data_allowed
                assert profile.images == ("image" in spec.modalities)
                assert profile.max_context == spec.max_context

    def test_profile_prices_match_registry(self):
        from app.routing.registry import load_registry

        registry = load_registry()
        if registry is None:
            pytest.skip("урок 2.3 ещё не реализован: load_registry() возвращает None")
        assert set(load_profiles()["simple"]) <= set(registry.names())

    def test_default_files_exist(self):
        assert DEFAULT_POLICIES_PATH.exists() and DEFAULT_PROFILES_PATH.exists()
