import math

import pytest

from app.economics.roi import (
    FeatureModel,
    Segment,
    UnitCosts,
    analyze_segments,
    breakdown_from_ledger,
    break_even_documents,
    evaluate,
    margin_per_document,
    payback_months,
    portfolio_net,
    rank_variants,
    roi_ratio,
    sensitivity,
    sensitivity_grid,
    unprofitable_segments,
    value_per_success,
)
from app.economics.token_ledger import (
    STAGE_CACHE_HIT,
    STAGE_ESCALATION,
    STAGE_GENERATION,
    STAGE_LOCAL_REPAIR,
    STAGE_REPAIR,
    STAGE_RETRY,
    LedgerReport,
    StageTotals,
)

# Допущения урока (не рыночные данные): стоимость документа в ₽ и ставка оператора.
# LLM-часть 11,1 ₽ на документ складывается из первой генерации, ретраев, repair и эскалаций,
# ещё 1,5 ₽ — инфраструктура (OCR, хранилище). Оператор стоит 900 ₽/час (15 ₽/мин).
UNIT = UnitCosts(llm_rub=8.9, retry_rub=0.9, repair_rub=0.6, escalation_rub=0.7, infra_rub=1.5)
FIXED_PER_CLIENT = 18_000.0  # интеграция, поддержка, мониторинг, customer success, ₽ в месяц


def story_model(**overrides) -> FeatureModel:
    params = dict(
        unit_costs=UNIT,
        success_rate=0.95,
        manual_review_rub=30.0,
        minutes_saved=3.5,
        hourly_rate_rub=900.0,
        fixed_rub_month=FIXED_PER_CLIENT,
    )
    params.update(overrides)
    return FeatureModel(**params)


STORY_SEGMENTS = [
    Segment("small", clients=30, documents_per_client=100),
    Segment("mid", clients=20, documents_per_client=300),
    Segment("upper", clients=14, documents_per_client=700),
    Segment("large", clients=8, documents_per_client=2150),
]


@pytest.mark.unit
class TestModels:
    def test_per_document_sums_all_components(self):
        assert UNIT.per_document == pytest.approx(12.6)

    def test_negative_cost_rejected(self):
        with pytest.raises(ValueError):
            UnitCosts(llm_rub=-1.0)

    @pytest.mark.parametrize("rate", [-0.1, 1.1])
    def test_success_rate_out_of_range_rejected(self, rate):
        with pytest.raises(ValueError):
            story_model(success_rate=rate)

    def test_negative_fixed_rejected(self):
        with pytest.raises(ValueError):
            story_model(fixed_rub_month=-1.0)

    def test_negative_segment_rejected(self):
        with pytest.raises(ValueError):
            Segment("x", clients=-1, documents_per_client=10)


@pytest.mark.unit
class TestBreakdownFromLedger:
    def make_report(self) -> LedgerReport:
        return LedgerReport(
            total_rub=1120.0,
            by_stage={
                STAGE_GENERATION: StageTotals(calls=100, rub=900.0),
                STAGE_RETRY: StageTotals(calls=10, rub=90.0),
                STAGE_REPAIR: StageTotals(calls=8, rub=60.0),
                STAGE_ESCALATION: StageTotals(calls=3, rub=70.0),
                STAGE_CACHE_HIT: StageTotals(calls=20, rub=0.0),
                STAGE_LOCAL_REPAIR: StageTotals(calls=5, rub=0.0),
            },
        )

    def test_stages_are_mapped_to_cost_lines(self):
        costs = breakdown_from_ledger(self.make_report(), documents=100, infra_rub_per_document=1.5)
        assert costs.llm_rub == pytest.approx(9.0)
        assert costs.retry_rub == pytest.approx(0.9)
        assert costs.repair_rub == pytest.approx(0.6)
        assert costs.escalation_rub == pytest.approx(0.7)
        assert costs.infra_rub == pytest.approx(1.5)

    def test_ledger_total_is_preserved(self):
        report = self.make_report()
        costs = breakdown_from_ledger(report, documents=100)
        assert costs.per_document * 100 == pytest.approx(report.total_rub)

    def test_missing_stages_are_zero(self):
        costs = breakdown_from_ledger(LedgerReport(by_stage={STAGE_GENERATION: StageTotals(rub=50.0)}), documents=10)
        assert costs.llm_rub == pytest.approx(5.0)
        assert costs.retry_rub == 0.0 and costs.repair_rub == 0.0 and costs.escalation_rub == 0.0

    @pytest.mark.parametrize("documents", [0, -5])
    def test_bad_documents_rejected(self, documents):
        with pytest.raises(ValueError):
            breakdown_from_ledger(self.make_report(), documents=documents)


@pytest.mark.unit
class TestValueAndMargin:
    def test_value_from_saved_minutes(self):
        assert value_per_success(story_model()) == pytest.approx(52.5)

    def test_value_includes_prevented_errors(self):
        model = story_model(prevented_errors_per_success=0.02, error_cost_rub=1500.0)
        assert value_per_success(model) == pytest.approx(52.5 + 30.0)

    def test_margin_per_document(self):
        # 0.95 * 52.5 - 12.6 - 0.05 * 30
        assert margin_per_document(story_model()) == pytest.approx(35.775)


@pytest.mark.unit
class TestEvaluate:
    def test_mid_client_numbers(self):
        r = evaluate(story_model(), 300)
        assert r.successes == pytest.approx(285.0)
        assert r.failures == pytest.approx(15.0)
        assert r.llm_side_rub == pytest.approx(3780.0)
        assert r.manual_review_rub == pytest.approx(450.0)
        assert r.fixed_rub == pytest.approx(18_000.0)
        assert r.total_cost_rub == pytest.approx(22_230.0)
        assert r.value_rub == pytest.approx(14_962.5)
        assert r.net_rub == pytest.approx(-7_267.5)
        assert r.roi == pytest.approx(-7_267.5 / 22_230.0)
        assert r.hours_saved == pytest.approx(16.625)

    def test_cost_per_success_is_higher_than_cost_per_request(self):
        r = evaluate(story_model(), 300)
        assert r.cost_per_request_rub == pytest.approx(12.6)
        assert r.variable_cost_per_success_rub == pytest.approx((3780.0 + 450.0) / 285.0)
        assert r.cost_per_success_rub == pytest.approx(22_230.0 / 285.0)
        assert r.variable_cost_per_success_rub > r.cost_per_request_rub

    def test_fixed_cost_is_diluted_by_volume(self):
        small = evaluate(story_model(), 300).cost_per_success_rub
        large = evaluate(story_model(), 2150).cost_per_success_rub
        assert large < small / 2

    def test_zero_documents(self):
        r = evaluate(story_model(), 0)
        assert r.successes == 0.0
        assert r.net_rub == pytest.approx(-18_000.0)
        assert r.roi == pytest.approx(-1.0)
        assert r.cost_per_request_rub == 0.0
        assert math.isinf(r.cost_per_success_rub)

    def test_all_failures_make_cost_per_success_infinite(self):
        r = evaluate(story_model(success_rate=0.0), 100)
        assert r.successes == 0.0
        assert math.isinf(r.cost_per_success_rub)
        assert r.value_rub == 0.0

    def test_negative_documents_rejected(self):
        with pytest.raises(ValueError):
            evaluate(story_model(), -1)


@pytest.mark.unit
class TestRoiAndPayback:
    def test_roi_ratio(self):
        assert roi_ratio(150.0, 100.0) == pytest.approx(0.5)
        assert roi_ratio(50.0, 100.0) == pytest.approx(-0.5)

    def test_roi_zero_cost(self):
        assert roi_ratio(0.0, 0.0) == 0.0
        assert math.isinf(roi_ratio(10.0, 0.0))

    def test_roi_negative_inputs_rejected(self):
        with pytest.raises(ValueError):
            roi_ratio(-1.0, 10.0)

    def test_payback_months(self):
        assert payback_months(600_000.0, 2_400_000.0) == pytest.approx(4.0)

    def test_payback_without_one_time_cost(self):
        assert payback_months(-5.0, 0.0) == 0.0

    @pytest.mark.parametrize("net", [0.0, -100.0])
    def test_payback_never_when_not_profitable(self, net):
        assert math.isinf(payback_months(net, 1_000.0))

    def test_negative_one_time_rejected(self):
        with pytest.raises(ValueError):
            payback_months(100.0, -1.0)


@pytest.mark.unit
class TestBreakEven:
    def test_story_threshold_is_about_500_documents(self):
        assert break_even_documents(story_model()) == pytest.approx(18_000.0 / 35.775)

    def test_net_changes_sign_around_threshold(self):
        model = story_model()
        threshold = break_even_documents(model)
        assert evaluate(model, math.floor(threshold)).net_rub < 0
        assert evaluate(model, math.ceil(threshold)).net_rub > 0

    def test_one_time_cost_raises_threshold(self):
        model = story_model()
        base = break_even_documents(model)
        with_onboarding = break_even_documents(model, one_time_rub=36_000.0, horizon_months=12)
        assert with_onboarding == pytest.approx((18_000.0 + 3_000.0) / 35.775)
        assert with_onboarding > base

    def test_no_fixed_costs_break_even_is_zero(self):
        assert break_even_documents(story_model(fixed_rub_month=0.0)) == 0.0

    def test_negative_margin_never_pays_off(self):
        # ценность документа ниже его стоимости
        model = story_model(minutes_saved=0.5)
        assert margin_per_document(model) < 0
        assert math.isinf(break_even_documents(model))

    def test_one_time_without_horizon_rejected(self):
        with pytest.raises(ValueError):
            break_even_documents(story_model(), one_time_rub=1_000.0)

    def test_bad_horizon_rejected(self):
        with pytest.raises(ValueError):
            break_even_documents(story_model(), one_time_rub=1_000.0, horizon_months=0)

    def test_lower_success_rate_raises_threshold(self):
        assert break_even_documents(story_model(success_rate=0.85)) > break_even_documents(story_model())


@pytest.mark.unit
class TestSegments:
    def test_per_segment_results(self):
        results = analyze_segments(story_model(), STORY_SEGMENTS)
        assert [r.segment.name for r in results] == ["small", "mid", "upper", "large"]
        small, mid, upper, large = results
        assert small.per_client.net_rub == pytest.approx(100 * 35.775 - 18_000.0)
        assert small.net_rub == pytest.approx(30 * (100 * 35.775 - 18_000.0))
        assert mid.profitable is False
        assert upper.profitable is True
        assert large.net_rub == pytest.approx(8 * (2150 * 35.775 - 18_000.0))

    def test_unprofitable_segments_are_below_threshold(self):
        results = analyze_segments(story_model(), STORY_SEGMENTS)
        assert unprofitable_segments(results) == ["small", "mid"]

    def test_portfolio_is_flat_but_filtered_portfolio_is_positive(self):
        results = analyze_segments(story_model(), STORY_SEGMENTS)
        assert portfolio_net(results) == pytest.approx(-8_100.0)
        assert portfolio_net(results, only_profitable=True) == pytest.approx(569_925.0)

    def test_portfolio_hours_match_story(self):
        results = analyze_segments(story_model(), STORY_SEGMENTS)
        assert sum(r.hours_saved for r in results) == pytest.approx(1_995.0)

    def test_segment_exactly_at_threshold_is_not_profitable(self):
        model = story_model(fixed_rub_month=3_577.5)  # 100 * 35.775
        results = analyze_segments(model, [Segment("edge", clients=1, documents_per_client=100)])
        assert results[0].per_client.net_rub == pytest.approx(0.0)
        assert results[0].profitable is False

    def test_empty_segments(self):
        assert analyze_segments(story_model(), []) == []
        assert portfolio_net([]) == 0.0


@pytest.mark.unit
class TestSensitivity:
    def test_roi_grows_with_success_rate(self):
        rows = sensitivity(story_model(), 1000, "success_rate", [0.85, 0.90, 0.95, 0.98])
        assert [v for v, _ in rows] == [0.85, 0.90, 0.95, 0.98]
        rois = [roi for _, roi in rows]
        assert rois == sorted(rois)
        assert rois[2] == pytest.approx(evaluate(story_model(), 1000).roi)

    def test_roi_falls_with_manual_review_cost(self):
        rois = [roi for _, roi in sensitivity(story_model(), 1000, "manual_review_rub", [30.0, 60.0, 120.0])]
        assert rois == sorted(rois, reverse=True)

    def test_roi_grows_with_volume(self):
        rows = sensitivity(story_model(), 0, "documents", [100, 500, 2150])
        rois = [roi for _, roi in rows]
        assert rois == sorted(rois)
        assert rois[0] < 0 < rois[2]
        assert rois[2] == pytest.approx(evaluate(story_model(), 2150).roi)

    def test_does_not_mutate_model(self):
        model = story_model()
        sensitivity(model, 500, "success_rate", [0.5])
        assert model.success_rate == 0.95

    def test_unknown_axis_rejected(self):
        with pytest.raises(ValueError):
            sensitivity(story_model(), 500, "temperature", [0.1])

    def test_grid(self):
        grid = sensitivity_grid(story_model(), success_rates=[0.9, 0.95], volumes=[300, 1000])
        assert set(grid) == {(0.9, 300), (0.9, 1000), (0.95, 300), (0.95, 1000)}
        assert grid[(0.95, 1000)] == pytest.approx(evaluate(story_model(), 1000).roi)
        assert grid[(0.95, 1000)] > grid[(0.9, 1000)]
        assert grid[(0.95, 1000)] > grid[(0.95, 300)]


@pytest.mark.unit
class TestRankVariants:
    def test_cheaper_model_with_lower_accuracy_can_lose_or_win(self):
        strong = story_model()
        cheap = story_model(
            unit_costs=UnitCosts(llm_rub=2.0, retry_rub=0.6, repair_rub=0.8, escalation_rub=1.2, infra_rub=1.5),
            success_rate=0.80,
        )
        ranked = rank_variants({"strong": strong, "cheap": cheap}, 1000)
        assert [name for name, _ in ranked] == ["strong", "cheap"]
        assert ranked[0][1].net_rub > ranked[1][1].net_rub

    def test_ranking_flips_with_manual_review_cost(self):
        strong = story_model(manual_review_rub=2.0)
        cheap = story_model(
            unit_costs=UnitCosts(llm_rub=1.5, infra_rub=1.5),
            success_rate=0.93,
            manual_review_rub=2.0,
        )
        ranked = rank_variants({"strong": strong, "cheap": cheap}, 1000)
        assert ranked[0][0] == "cheap"

    def test_ties_are_sorted_by_name(self):
        ranked = rank_variants({"b": story_model(), "a": story_model()}, 500)
        assert [name for name, _ in ranked] == ["a", "b"]


@pytest.mark.integration
class TestWithRealLedger:
    """Расчёт по реальному журналу токенов за месяц и числу обработанных документов."""

    def test_roi_from_production_ledger(self):
        pytest.skip("Требуется выгрузка TokenLedger из production — запустите вручную")
