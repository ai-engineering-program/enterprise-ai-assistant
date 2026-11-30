from __future__ import annotations

import pytest

from app.economics.token_budget import (
    CONTEXT_WINDOW_EXCEEDED,
    COST_EXCEEDED,
    MAX_OUTPUT_EXCEEDED,
    PART_NAMES,
    BudgetPlan,
    CallableCounter,
    HeuristicCounter,
    PromptParts,
    TokenBudgetPlanner,
    reasoning_ratio,
    suggest_reasoning_budget,
)
from app.routing.cost import ModelPrice
from app.routing.registry import LatencyParams, ModelSpec


class CharCounter:
    """1 символ = 1 токен: числа в тестах считаются в уме."""

    def count(self, text: str) -> int:
        return len(text)


class FakeCalculator:
    """Тот же интерфейс, что у CostCalculator.cost, но без зависимости от скелета курса 5."""

    def __init__(self, price: ModelPrice) -> None:
        self.price = price
        self.calls: list[tuple[int, int]] = []

    def cost(self, model, input_tokens, output_tokens, cached_input_tokens=0, batch=False) -> float:
        self.calls.append((input_tokens, output_tokens))
        plain = input_tokens - cached_input_tokens
        cached_price = self.price.cached_input_per_mtok
        if cached_price is None:
            cached_price = self.price.input_per_mtok
        total = (
            plain * self.price.input_per_mtok
            + cached_input_tokens * cached_price
            + output_tokens * self.price.output_per_mtok
        ) / 1_000_000
        return total * (self.price.batch_multiplier if batch else 1.0)


STRONG_PRICE = ModelPrice(2700, 5400, cached_input_per_mtok=1350, batch_multiplier=0.5)


def make_spec(window: int = 128_000, max_output: int = 8192, chars_per_token: float = 2.0) -> ModelSpec:
    return ModelSpec(
        name="strong-default",
        tier="frontier",
        capability=3,
        hosting="foreign_cloud",
        data_residency="foreign",
        personal_data_allowed=False,
        context_window=window,
        max_output_tokens=max_output,
        chars_per_token=chars_per_token,
        price=STRONG_PRICE,
        latency=LatencyParams(0.1, 0.0, 0.5, 0.05, 60.0),
        max_concurrent=8,
    )


def make_planner(spec: ModelSpec | None = None, *, margin: int = 0, with_calc: bool = True) -> TokenBudgetPlanner:
    spec = spec or make_spec()
    calc = FakeCalculator(STRONG_PRICE) if with_calc else None
    return TokenBudgetPlanner(spec, CharCounter(), calc, safety_margin_pct=margin)


def parts_1200() -> PromptParts:
    # 1200 входных токенов при счётчике «1 символ = 1 токен»
    return PromptParts(system="s" * 300, schema="x" * 400, context="c" * 200, history="h" * 100, user="u" * 200)


@pytest.mark.unit
class TestReadyTypes:
    """Готовые типы: проверяют, что скелет собирается, и фиксируют договорённости об именах."""

    def test_plan_properties(self):
        plan = BudgetPlan("m", {"system": 100, "user": 50}, 40, 60, 1000, 500)
        assert plan.input_tokens == 150
        assert plan.completion_tokens == 100
        assert plan.total_tokens == 250
        assert plan.headroom == 750

    def test_parts_as_dict_has_all_names(self):
        assert tuple(PromptParts(user="x").as_dict()) == PART_NAMES

    def test_callable_counter(self):
        assert CallableCounter(len).count("abc") == 3
        with pytest.raises(ValueError):
            CallableCounter(lambda _t: -1).count("abc")


@pytest.mark.unit
class TestHeuristicCounter:
    def test_rounds_up(self):
        assert HeuristicCounter(2.0).count("abcde") == 3

    def test_empty_is_zero_nonempty_at_least_one(self):
        counter = HeuristicCounter(4.0)
        assert counter.count("") == 0
        assert counter.count("a") == 1

    def test_invalid_chars_per_token(self):
        with pytest.raises(ValueError):
            HeuristicCounter(0)


@pytest.mark.unit
class TestPlan:
    def test_count_parts_with_margin_is_integer_exact(self):
        planner = make_planner(margin=10)
        counted = planner.count_parts(PromptParts(system="s" * 1000))
        assert counted["system"] == 1100  # не 1101 из-за float
        assert set(counted) == set(PART_NAMES)
        assert counted["user"] == 0

    def test_plan_collects_everything(self):
        plan = make_planner().plan(parts_1200(), output_tokens=400, reasoning_tokens=2000)
        assert plan.model == "strong-default"
        assert plan.input_tokens == 1200
        assert plan.completion_tokens == 2400
        assert plan.context_window == 128_000
        assert plan.max_output_tokens == 8192

    def test_negative_budget_rejected(self):
        with pytest.raises(ValueError):
            make_planner().plan(parts_1200(), output_tokens=-1)
        with pytest.raises(ValueError):
            make_planner().plan(parts_1200(), output_tokens=10, reasoning_tokens=-5)

    def test_default_counter_comes_from_spec(self):
        planner = TokenBudgetPlanner(make_spec(chars_per_token=4.0))
        assert planner.count_parts(PromptParts(user="a" * 400))["user"] == 110  # 100 токенов + запас 10% по умолчанию


@pytest.mark.unit
class TestCheck:
    def test_fits(self):
        planner = make_planner()
        plan = planner.plan(parts_1200(), output_tokens=400, reasoning_tokens=2000)
        assert planner.check(plan) == ()

    def test_reasoning_eats_max_output(self):
        # ответ на акт со спецификацией: 2000 токенов, reasoning ≈ 5x = 10000 -> 12000 > 8192
        planner = make_planner()
        plan = planner.plan(parts_1200(), output_tokens=2000, reasoning_tokens=10_000)
        codes = [i.code for i in planner.check(plan)]
        assert codes == [MAX_OUTPUT_EXCEEDED]

    def test_output_alone_fits_but_with_reasoning_does_not(self):
        planner = make_planner()
        ok = planner.plan(parts_1200(), output_tokens=2000)
        assert planner.check(ok) == ()
        bad = planner.plan(parts_1200(), output_tokens=2000, reasoning_tokens=6200)
        assert [i.code for i in planner.check(bad)] == [MAX_OUTPUT_EXCEEDED]

    def test_window_exceeded(self):
        planner = make_planner(make_spec(window=2000, max_output=4000))
        plan = planner.plan(parts_1200(), output_tokens=500, reasoning_tokens=500)
        assert [i.code for i in planner.check(plan)] == [CONTEXT_WINDOW_EXCEEDED]

    def test_both_violations_in_order(self):
        planner = make_planner(make_spec(window=2000, max_output=1000))
        plan = planner.plan(parts_1200(), output_tokens=600, reasoning_tokens=600)
        assert [i.code for i in planner.check(plan)] == [CONTEXT_WINDOW_EXCEEDED, MAX_OUTPUT_EXCEEDED]


@pytest.mark.unit
class TestFlexibleLimit:
    def test_limit_for_context_and_history(self):
        planner = make_planner(make_spec(window=10_000, max_output=4096), margin=10)
        parts = PromptParts(system="s" * 400, schema="x" * 400, user="u" * 200,
                            context="c" * 99_999, history="h" * 99_999)  # context/history не учитываются
        # фиксированные 1000 -> 1100 с запасом; completion 1500; доступно 7400 -> 7400 * 100 // 110
        assert planner.flexible_limit(parts, output_tokens=500, reasoning_tokens=1000) == 6727

    def test_never_negative(self):
        planner = make_planner(make_spec(window=1000, max_output=1000))
        parts = PromptParts(system="s" * 900, user="u" * 200)
        assert planner.flexible_limit(parts, output_tokens=500) == 0

    def test_reasoning_shrinks_context_limit(self):
        planner = make_planner(make_spec(window=10_000, max_output=4096))
        parts = PromptParts(system="s" * 500, user="u" * 500)
        base = planner.flexible_limit(parts, output_tokens=500)
        with_reasoning = planner.flexible_limit(parts, output_tokens=500, reasoning_tokens=1500)
        assert base - with_reasoning == 1500


@pytest.mark.unit
class TestForecast:
    def test_story_numbers(self):
        # input 1200, output 400: 3.24 + 2.16 = 5.40 ₽; с reasoning 2000 (x5 от ответа): 16.20 ₽ — это x3
        planner = make_planner()
        plan = planner.plan(parts_1200(), output_tokens=400, reasoning_tokens=2000)
        f = planner.forecast(plan)
        assert f.expected_rub == pytest.approx(16.20)
        assert f.worst_case_rub == pytest.approx(16.20)
        assert f.reasoning_rub == pytest.approx(10.80)
        plain = planner.forecast(planner.plan(parts_1200(), output_tokens=400))
        assert plain.expected_rub == pytest.approx(5.40)
        assert f.expected_rub / plain.expected_rub == pytest.approx(3.0)

    def test_expected_below_worst_case(self):
        planner = make_planner()
        plan = planner.plan(parts_1200(), output_tokens=600, reasoning_tokens=800)
        f = planner.forecast(plan, expected_output=400, expected_reasoning=600)
        assert f.worst_case_rub == pytest.approx(10.80)
        assert f.expected_rub == pytest.approx(8.64)
        assert f.reasoning_rub == pytest.approx(600 * 5400 / 1e6)

    def test_reasoning_billed_as_single_output_call(self):
        calc = FakeCalculator(STRONG_PRICE)
        planner = TokenBudgetPlanner(make_spec(), CharCounter(), calc, safety_margin_pct=0)
        plan = planner.plan(parts_1200(), output_tokens=400, reasoning_tokens=2000)
        planner.forecast(plan)
        assert (1200, 2400) in calc.calls

    def test_cached_and_batch_are_passed_through(self):
        planner = make_planner()
        plan = planner.plan(parts_1200(), output_tokens=400, reasoning_tokens=0)
        base = planner.forecast(plan).expected_rub
        assert planner.forecast(plan, batch=True).expected_rub == pytest.approx(base * 0.5)
        assert planner.forecast(plan, cached_input_tokens=1000).expected_rub < base

    def test_requires_calculator(self):
        planner = make_planner(with_calc=False)
        plan = planner.plan(parts_1200(), output_tokens=400)
        with pytest.raises(ValueError):
            planner.forecast(plan)


@pytest.mark.unit
class TestMaxReasoning:
    def test_fits_cost_cap(self):
        planner = make_planner()
        # 12 - 3.24 - 2.16 = 6.6 ₽ на reasoning -> 1222 токена
        assert planner.max_reasoning_tokens(1200, 400, 12.0) == 1222

    def test_bounded_by_max_output(self):
        planner = make_planner()
        assert planner.max_reasoning_tokens(1200, 400, 1000.0) == 8192 - 400

    def test_bounded_by_context_window(self):
        planner = make_planner(make_spec(window=3000, max_output=8192))
        assert planner.max_reasoning_tokens(1200, 400, 1000.0) == 3000 - 1200 - 400

    def test_cap_below_base_cost_gives_zero(self):
        assert make_planner().max_reasoning_tokens(1200, 400, 1.0) == 0

    def test_requires_calculator(self):
        with pytest.raises(ValueError):
            make_planner(with_calc=False).max_reasoning_tokens(1200, 400, 12.0)


@pytest.mark.unit
class TestPreflight:
    def test_allowed_request(self):
        planner = make_planner()
        result = planner.preflight(parts_1200(), output_tokens=400, reasoning_tokens=800, max_cost_rub=10.0)
        assert result.allowed
        assert result.issues == ()
        assert result.forecast is not None
        assert result.forecast.worst_case_rub == pytest.approx(9.72)

    def test_cost_cap_blocks_request(self):
        planner = make_planner()
        result = planner.preflight(parts_1200(), output_tokens=400, reasoning_tokens=2000, max_cost_rub=10.0)
        assert not result.allowed
        assert [i.code for i in result.issues] == [COST_EXCEEDED]

    def test_limits_and_cost_reported_together(self):
        planner = make_planner()
        result = planner.preflight(parts_1200(), output_tokens=2000, reasoning_tokens=10_000, max_cost_rub=5.0)
        assert [i.code for i in result.issues] == [MAX_OUTPUT_EXCEEDED, COST_EXCEEDED]

    def test_without_cap_only_limits_checked(self):
        result = make_planner().preflight(parts_1200(), output_tokens=400, reasoning_tokens=2000)
        assert result.allowed

    def test_without_calculator_no_forecast(self):
        result = make_planner(with_calc=False).preflight(parts_1200(), output_tokens=400)
        assert result.forecast is None
        assert result.allowed

    def test_cap_without_calculator_is_error(self):
        with pytest.raises(ValueError):
            make_planner(with_calc=False).preflight(parts_1200(), output_tokens=400, max_cost_rub=5.0)


@pytest.mark.unit
class TestReasoningStats:
    def test_ratio_from_story(self):
        assert reasoning_ratio([(400, 2000), (200, 1000)]) == pytest.approx(5.0)

    def test_ratio_is_weighted_by_tokens(self):
        assert reasoning_ratio([(100, 100), (900, 1800)]) == pytest.approx(1.9)

    def test_ratio_invalid(self):
        with pytest.raises(ValueError):
            reasoning_ratio([])
        with pytest.raises(ValueError):
            reasoning_ratio([(0, 10)])

    def test_percentile_nearest_rank(self):
        samples = [100 * i for i in range(10, 0, -1)]  # 100..1000, в обратном порядке
        assert suggest_reasoning_budget(samples, percentile=0.5) == 500
        assert suggest_reasoning_budget(samples) == 1000
        assert suggest_reasoning_budget(samples, percentile=1.0) == 1000

    def test_percentile_invalid(self):
        with pytest.raises(ValueError):
            suggest_reasoning_budget([])
        with pytest.raises(ValueError):
            suggest_reasoning_budget([1, 2], percentile=0)
        with pytest.raises(ValueError):
            suggest_reasoning_budget([1, 2], percentile=1.5)


@pytest.mark.integration
class TestWithRealRegistry:
    """Нужны выполненные задания курса 5 (registry, cost) и заполненный models.yaml. Выключено по умолчанию."""

    def test_real_calculator_matches_fake(self):
        pytest.skip("Требует реализованных load_registry и CostCalculator из курса 5 — запускать вручную")
