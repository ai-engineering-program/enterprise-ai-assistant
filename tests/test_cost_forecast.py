import copy
from dataclasses import replace

import pytest

from app.routing.cost import DEFAULT_PRICES, CostCalculator, UnknownModelError
from app.routing.cost_forecast import (
    DIALOGS_TODAY,
    LADOGA_CLASSES,
    HISTORY_TOKENS_PER_EXCHANGE,
    RequestClass,
    ScaleScenario,
    cost_per_request,
    loop_cost,
    lost_attempt_cost,
    monthly_cost,
    position_weights,
    request_cost,
)

STRONG = "strong-default"
ALL_STRONG = {c.name: STRONG for c in LADOGA_CLASSES}
ROUTED = {"simple": "small-local", "medium": "mid-domestic", "complex": "strong-default"}
SIMPLE, MEDIUM, COMPLEX = LADOGA_CLASSES
Q1_DIALOGS = {1: 0.65, 2: 0.12, 4: 0.10, 8: 0.08, 12: 0.05}


@pytest.fixture
def calc() -> CostCalculator:
    return CostCalculator(DEFAULT_PRICES)


def scenario(**kwargs) -> ScaleScenario:
    """Сценарий без повторов, чтобы проверять одну составляющую за раз."""
    kwargs.setdefault("users", 8_000)
    kwargs.setdefault("retry_rate", 0.0)
    return ScaleScenario(**kwargs)


@pytest.mark.unit
class TestScenarioValidation:
    def test_defaults_describe_today(self):
        s = ScaleScenario(users=8_000)
        assert s.requests_per_month == pytest.approx(1_200_000)
        assert dict(s.dialog_lengths) == dict(DIALOGS_TODAY)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"users": -1},
            {"requests_per_user": -5},
            {"dialog_lengths": {}},
            {"dialog_lengths": {0: 1.0}},
            {"dialog_lengths": {1: 0.0}},
            {"rag_factor": 0},
            {"tool_loop_share": 1.2},
            {"retry_rate": -0.1},
            {"fanout_share": 2},
            {"tool_loop_calls": 0},
            {"fanout_copies": 0},
            {"history_cap_exchanges": -1},
        ],
    )
    def test_invalid_values_rejected(self, kwargs):
        with pytest.raises(ValueError):
            ScaleScenario(**{"users": 100, **kwargs})


@pytest.mark.unit
class TestPositionWeights:
    def test_single_turn_dialogs_have_no_history(self):
        assert position_weights({1: 1.0}) == {0: pytest.approx(1.0)}

    def test_one_long_dialog_is_uniform_over_positions(self):
        w = position_weights({3: 1.0})
        assert w == {0: pytest.approx(1 / 3), 1: pytest.approx(1 / 3), 2: pytest.approx(1 / 3)}

    def test_weights_are_shares_of_requests_not_dialogs(self):
        # Половина диалогов из 1 хода и половина из 3: запросов 0.5 * 1 + 0.5 * 3 = 2 на диалог.
        w = position_weights({1: 0.5, 3: 0.5})
        assert w[0] == pytest.approx(0.5)
        assert w[1] == pytest.approx(0.25)
        assert w[2] == pytest.approx(0.25)

    def test_today_mix_matches_lesson(self):
        w = position_weights(DIALOGS_TODAY)
        assert sum(w.values()) == pytest.approx(1.0)
        assert list(w) == sorted(w)
        assert max(w) == 7
        # Среднее число обменов в истории запроса — 0,336, как и в таблице из урока 2.2
        assert sum(k * p for k, p in w.items()) == pytest.approx(0.3362, abs=1e-4)

    def test_does_not_mutate_input(self):
        raw = {1: 0.5, 3: 0.5}
        snapshot = copy.deepcopy(raw)
        position_weights(raw)
        assert raw == snapshot

    @pytest.mark.parametrize("raw", [{}, {0: 1.0}, {2: 0.0}, {2: -1.0}])
    def test_invalid_input(self, raw):
        with pytest.raises(ValueError):
            position_weights(raw)


@pytest.mark.unit
class TestLoopAndRetryCost:
    def test_one_call_is_plain_request(self, calc):
        assert loop_cost(calc, STRONG, 2200, 800, 1) == pytest.approx(calc.cost(STRONG, 2200, 800))

    def test_three_call_loop_is_close_to_lesson_2_2(self, calc):
        # В уроке 2.2: 27,62 ₽ (×2,7). Здесь шаг усреднён (510 токенов), поэтому допуск 1%.
        assert loop_cost(calc, STRONG, 2200, 800, 3) == pytest.approx(27.62, rel=0.01)

    def test_loop_exact_value(self, calc):
        # входы 2200, 2710, 3220; выходы 110, 110, 800
        expected = (8130 * 2700 + 1020 * 5400) / 1_000_000
        assert loop_cost(calc, STRONG, 2200, 800, 3) == pytest.approx(expected)

    def test_extra_input_is_paid_on_every_call(self, calc):
        with_extra = loop_cost(calc, STRONG, 500, 120, 3, extra_input_tokens=800)
        without = loop_cost(calc, STRONG, 500, 120, 3)
        assert with_extra - without == pytest.approx(3 * 800 * 2700 / 1_000_000)

    @pytest.mark.parametrize("kwargs", [{"calls": 0}, {"calls": 2, "extra_input_tokens": -1}])
    def test_loop_invalid(self, calc, kwargs):
        with pytest.raises(ValueError):
            loop_cost(calc, STRONG, 500, 120, **kwargs)

    def test_lost_attempt_matches_lesson_2_2(self, calc):
        # Вход 2200 токенов + 500 токенов выхода из 800: 5,94 + 2,70 = 8,64 ₽
        assert lost_attempt_cost(calc, STRONG, 2200, 800) == pytest.approx(8.64)

    def test_short_answer_is_lost_completely(self, calc):
        # Ответ короче 500 токенов успевает сгенерироваться целиком
        assert lost_attempt_cost(calc, STRONG, 500, 120) == pytest.approx(calc.cost(STRONG, 500, 120))


@pytest.mark.unit
class TestRequestCost:
    def test_plain_classes_match_lesson_2_1(self, calc):
        assert request_cost(calc, STRONG, SIMPLE, scenario(), 0) == pytest.approx(1.998)
        assert request_cost(calc, STRONG, MEDIUM, scenario(), 0) == pytest.approx(3.213)
        assert request_cost(calc, STRONG, COMPLEX, scenario(), 0) == pytest.approx(9.342)

    def test_each_exchange_in_history_adds_180_tokens(self, calc):
        base = request_cost(calc, STRONG, MEDIUM, scenario(), 0)
        three = request_cost(calc, STRONG, MEDIUM, scenario(), 3)
        assert HISTORY_TOKENS_PER_EXCHANGE == 180
        assert three - base == pytest.approx(3 * 180 * 2700 / 1_000_000)

    def test_history_cap(self, calc):
        capped = scenario(history_cap_exchanges=2)
        assert request_cost(calc, STRONG, MEDIUM, capped, 9) == pytest.approx(request_cost(calc, STRONG, MEDIUM, capped, 2))
        assert request_cost(calc, STRONG, MEDIUM, capped, 1) < request_cost(calc, STRONG, MEDIUM, capped, 2)

    def test_rag_growth_scales_only_rag_part(self, calc):
        # 60 токенов поиска -> 120: вход 560 токенов
        grown = request_cost(calc, STRONG, SIMPLE, scenario(rag_factor=2.0), 0)
        assert grown == pytest.approx((560 * 2700 + 120 * 5400) / 1_000_000)

    def test_rag_growth_rounds_up(self, calc):
        # 60 * 1.01 = 60,6 -> 61 токен
        got = request_cost(calc, STRONG, SIMPLE, scenario(rag_factor=1.01), 0)
        assert got == pytest.approx((501 * 2700 + 120 * 5400) / 1_000_000)

    def test_full_loop_adds_tool_descriptions_for_classes_without_tools(self, calc):
        got = request_cost(calc, STRONG, SIMPLE, scenario(tool_loop_share=1.0), 0)
        # входы 1300, 1810, 2320; выходы 110, 110, 120
        assert got == pytest.approx((5430 * 2700 + 340 * 5400) / 1_000_000)

    def test_loop_of_class_with_tools_has_no_extra_descriptions(self, calc):
        got = request_cost(calc, STRONG, COMPLEX, scenario(tool_loop_share=1.0), 0)
        assert got == pytest.approx(loop_cost(calc, STRONG, 1860, 800, 3))

    def test_loop_share_is_a_weighted_mix(self, calc):
        plain = request_cost(calc, STRONG, MEDIUM, scenario(), 0)
        loop = request_cost(calc, STRONG, MEDIUM, scenario(tool_loop_share=1.0), 0)
        mixed = request_cost(calc, STRONG, MEDIUM, scenario(tool_loop_share=0.25), 0)
        assert mixed == pytest.approx(0.75 * plain + 0.25 * loop)

    def test_retry_adds_lost_attempt(self, calc):
        got = request_cost(calc, STRONG, COMPLEX, scenario(retry_rate=0.1), 0)
        assert got == pytest.approx(9.342 + 0.1 * (1860 * 2700 + 500 * 5400) / 1_000_000)

    def test_fanout_multiplies_everything(self, calc):
        base = request_cost(calc, STRONG, MEDIUM, scenario(retry_rate=0.1), 2)
        fan = request_cost(calc, STRONG, MEDIUM, scenario(retry_rate=0.1, fanout_share=0.5, fanout_copies=2), 2)
        assert fan == pytest.approx(1.5 * base)

    def test_routed_model_is_cheaper_by_price_ratio(self, calc):
        strong = request_cost(calc, STRONG, SIMPLE, scenario(), 4)
        small = request_cost(calc, "small-local", SIMPLE, scenario(), 4)
        assert small == pytest.approx(strong / 20)

    def test_negative_prior_and_unknown_model(self, calc):
        with pytest.raises(ValueError):
            request_cost(calc, STRONG, SIMPLE, scenario(), -1)
        with pytest.raises(UnknownModelError):
            request_cost(calc, "no-such-model", SIMPLE, scenario(), 0)


@pytest.mark.unit
class TestMonthlyCost:
    def test_today_matches_lessons_2_2_and_2_3(self, calc):
        s = scenario()
        assert cost_per_request(calc, s, ALL_STRONG) == pytest.approx(3.0164, abs=0.0005)
        assert monthly_cost(calc, s, ALL_STRONG) == pytest.approx(3.62e6, rel=0.002)
        # Маршрутизация по классам: стоимость запроса падает на две трети (урок 2.3)
        routed = cost_per_request(calc, s, ROUTED)
        assert routed == pytest.approx(0.9846, abs=0.001)
        assert 1 - routed / cost_per_request(calc, s, ALL_STRONG) == pytest.approx(0.673, abs=0.005)

    def test_default_retry_rate_adds_under_one_percent(self, calc):
        with_retry = monthly_cost(calc, ScaleScenario(users=8_000), ALL_STRONG)
        without = monthly_cost(calc, scenario(), ALL_STRONG)
        assert 0 < with_retry / without - 1 < 0.01

    def test_users_alone_scale_linearly(self, calc):
        today = monthly_cost(calc, scenario(users=8_000), ALL_STRONG)
        more = monthly_cost(calc, scenario(users=12_000), ALL_STRONG)
        assert more == pytest.approx(1.5 * today)

    def test_dialog_cost_grows_quadratically(self, calc):
        # Средний запрос, диалог из n ходов: n * 3,213 + 0,486 * n * (n - 1) / 2
        def dialog_cost(n: int) -> float:
            return sum(request_cost(calc, STRONG, MEDIUM, scenario(), k) for k in range(n))

        assert dialog_cost(1) == pytest.approx(3.213)
        assert dialog_cost(10) == pytest.approx(54.0, rel=0.001)
        assert dialog_cost(20) == pytest.approx(156.6, rel=0.001)
        # Диалог в 20 раз длиннее обходится почти в 49 раз дороже, а не в 20
        assert dialog_cost(20) / dialog_cost(1) == pytest.approx(48.7, abs=0.1)

    def test_longer_dialogs_raise_cost_per_request_not_traffic(self, calc):
        today = scenario()
        longer = scenario(dialog_lengths=Q1_DIALOGS)
        assert longer.requests_per_month == today.requests_per_month
        assert cost_per_request(calc, longer, ALL_STRONG) > 1.3 * cost_per_request(calc, today, ALL_STRONG)

    def test_history_cap_removes_most_of_the_dialog_growth(self, calc):
        longer = scenario(dialog_lengths=Q1_DIALOGS)
        capped = replace(longer, history_cap_exchanges=2)
        assert cost_per_request(calc, capped, ALL_STRONG) < cost_per_request(calc, longer, ALL_STRONG)

    def test_next_quarter_without_storms_is_about_ten_and_a_half_million(self, calc):
        # Лавины повторов здесь нет: она появится в scale_load.forecast. Счёт растёт втрое при росте трафика в 1,5 раза.
        q1 = ScaleScenario(
            users=12_000,
            dialog_lengths=Q1_DIALOGS,
            rag_factor=1.5,
            tool_loop_share=0.08,
            fanout_share=0.04,
        )
        total = monthly_cost(calc, q1, ALL_STRONG)
        assert total == pytest.approx(10.65e6, rel=0.005)
        assert total / monthly_cost(calc, ScaleScenario(users=8_000), ALL_STRONG) == pytest.approx(2.94, abs=0.02)

    def test_routing_keeps_a_cheaper_curve_but_not_a_flat_one(self, calc):
        q1 = ScaleScenario(users=12_000, dialog_lengths=Q1_DIALOGS, rag_factor=1.5, tool_loop_share=0.08, fanout_share=0.04)
        today = ScaleScenario(users=8_000)
        ratio_routed = cost_per_request(calc, q1, ROUTED) / cost_per_request(calc, today, ROUTED)
        assert ratio_routed == pytest.approx(1.55, abs=0.02)   # стоимость запроса всё равно выросла в полтора раза

    def test_classes_must_sum_to_one(self, calc):
        broken = (RequestClass("a", 0.5, 1, 500, 100), RequestClass("b", 0.4, 1, 500, 100))
        with pytest.raises(ValueError):
            cost_per_request(calc, scenario(), {"a": STRONG, "b": STRONG}, broken)

    def test_class_without_model_is_an_error(self, calc):
        with pytest.raises(KeyError):
            cost_per_request(calc, scenario(), {"simple": STRONG, "medium": STRONG})


@pytest.mark.integration
class TestWithRegistry:
    """Нужны реализованные registry.py (урок 2.3) и заполненный models.yaml."""

    def test_prices_come_from_registry(self):
        from app.routing.registry import load_registry

        registry = load_registry()
        calc = CostCalculator(registry.prices())
        assert cost_per_request(calc, scenario(), ALL_STRONG) == pytest.approx(3.0164, abs=0.0005)
