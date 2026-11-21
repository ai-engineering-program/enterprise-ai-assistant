import math

import pytest

from app.routing.latency_budget import (
    DEFAULT_BUDGETS,
    STATUS_ABANDONED,
    STATUS_COMPLETED,
    VERDICT_LATE_BOTH,
    VERDICT_LATE_FINISH,
    VERDICT_LATE_START,
    VERDICT_OK,
    AbandonmentLedger,
    BudgetVerdict,
    LatencyBudget,
    budget_for,
    check_budget,
    compliance,
    expected_latency,
    min_total_budget,
)
from app.routing.paths import ASYNC_PATH, FAST_PATH, SLOW_PATH


@pytest.mark.unit
class TestLatencyBudget:
    def test_valid_budget(self):
        budget = LatencyBudget(ttft_s=1.0, total_s=3.0)
        assert budget.early_signal is True

    @pytest.mark.parametrize("ttft, total", [(0, 3.0), (1.0, 0), (-1.0, 3.0), (4.0, 3.0)])
    def test_invalid_values(self, ttft, total):
        with pytest.raises(ValueError):
            LatencyBudget(ttft_s=ttft, total_s=total)

    def test_without_early_signal_ttft_must_equal_total(self):
        LatencyBudget(ttft_s=2.0, total_s=2.0, early_signal=False)
        with pytest.raises(ValueError):
            LatencyBudget(ttft_s=1.0, total_s=2.0, early_signal=False)

    def test_default_budgets_table(self):
        expected = {
            (FAST_PATH, "simple"): (2.0, 2.0, False),
            (SLOW_PATH, "simple"): (1.5, 3.0, True),
            (SLOW_PATH, "medium"): (2.5, 8.0, True),
            (SLOW_PATH, "complex"): (3.0, 15.0, True),
            (ASYNC_PATH, "complex"): (0.3, 180.0, True),
        }
        assert set(DEFAULT_BUDGETS) == set(expected)
        for key, (ttft, total, early) in expected.items():
            budget = DEFAULT_BUDGETS[key]
            assert (budget.ttft_s, budget.total_s, budget.early_signal) == (ttft, total, early)


@pytest.mark.unit
class TestBudgetFor:
    def test_exact_match(self):
        assert budget_for(SLOW_PATH, "medium") == DEFAULT_BUDGETS[(SLOW_PATH, "medium")]
        assert budget_for(FAST_PATH, "simple") == DEFAULT_BUDGETS[(FAST_PATH, "simple")]

    @pytest.mark.parametrize("cls", [None, "unknown", "weird"])
    def test_unclear_class_gets_most_lenient_budget_of_path(self, cls):
        assert budget_for(SLOW_PATH, cls).total_s == 15.0
        assert budget_for(ASYNC_PATH, cls).total_s == 180.0
        assert budget_for(FAST_PATH, cls).total_s == 2.0

    def test_missing_class_for_path_falls_back(self):
        # на быстром пути нет бюджета для complex — берём самый щадящий бюджет пути
        assert budget_for(FAST_PATH, "complex") == DEFAULT_BUDGETS[(FAST_PATH, "simple")]

    def test_unknown_path(self):
        with pytest.raises(ValueError):
            budget_for("turbo", "simple")


@pytest.mark.unit
class TestCheckBudget:
    budget = LatencyBudget(ttft_s=2.5, total_s=8.0)

    def test_ok(self):
        verdict = check_budget(self.budget, 1.0, 5.0)
        assert isinstance(verdict, BudgetVerdict)
        assert verdict.verdict == VERDICT_OK
        assert verdict.ttft_ok and verdict.total_ok
        assert verdict.ttft_over_s == 0 and verdict.total_over_s == 0

    def test_equal_to_budget_is_ok(self):
        assert check_budget(self.budget, 2.5, 8.0).verdict == VERDICT_OK

    def test_late_start(self):
        verdict = check_budget(self.budget, 4.0, 7.0)
        assert verdict.verdict == VERDICT_LATE_START
        assert verdict.ttft_ok is False and verdict.total_ok is True
        assert verdict.ttft_over_s == pytest.approx(1.5)
        assert verdict.total_over_s == 0

    def test_late_finish(self):
        verdict = check_budget(self.budget, 1.0, 12.0)
        assert verdict.verdict == VERDICT_LATE_FINISH
        assert verdict.ttft_ok is True and verdict.total_ok is False
        assert verdict.total_over_s == pytest.approx(4.0)

    def test_late_both(self):
        verdict = check_budget(self.budget, 6.0, 14.0)
        assert verdict.verdict == VERDICT_LATE_BOTH
        assert verdict.ttft_over_s == pytest.approx(3.5)
        assert verdict.total_over_s == pytest.approx(6.0)

    def test_without_early_signal_only_total_matters(self):
        budget = LatencyBudget(ttft_s=2.0, total_s=2.0, early_signal=False)
        ok = check_budget(budget, 2.0, 2.0)
        assert ok.verdict == VERDICT_OK
        late = check_budget(budget, 2.6, 2.6)
        assert late.verdict == VERDICT_LATE_FINISH
        assert late.ttft_ok is False and late.total_ok is False
        assert late.ttft_over_s == pytest.approx(0.6) and late.total_over_s == pytest.approx(0.6)

    @pytest.mark.parametrize("ttft, total", [(-0.1, 1.0), (1.0, -1.0), (math.nan, 1.0), (1.0, math.nan), (5.0, 3.0)])
    def test_invalid_input(self, ttft, total):
        with pytest.raises(ValueError):
            check_budget(self.budget, ttft, total)


@pytest.mark.unit
class TestCompliance:
    def test_shares(self):
        budget = LatencyBudget(ttft_s=2.0, total_s=6.0)
        samples = [(1.0, 4.0), (1.5, 6.0), (3.0, 5.0), (1.0, 9.0), (4.0, 10.0)]
        result = compliance(budget, samples)
        assert result["count"] == 5
        assert result["ttft_within"] == pytest.approx(3 / 5)
        assert result["total_within"] == pytest.approx(3 / 5)
        assert result["both_within"] == pytest.approx(2 / 5)

    def test_accepts_generator(self):
        budget = LatencyBudget(ttft_s=1.0, total_s=2.0)
        result = compliance(budget, ((0.5, 1.0) for _ in range(4)))
        assert result["count"] == 4 and result["both_within"] == 1.0

    def test_empty_is_none(self):
        assert compliance(LatencyBudget(1.0, 2.0), []) is None


@pytest.mark.unit
class TestMinTotalBudget:
    @pytest.mark.parametrize(
        "ttft, tokens, speed, post, expected",
        [
            (1.5, 150, 150.0, 0.0, 2.5),      # простой на медленном пути: 1,5 + 1,0
            (2.5, 500, 100.0, 0.0, 7.5),      # средний: 2,5 + 5,0
            (3.0, 800, 80.0, 0.5, 13.5),      # сложный с полной проверкой: 3 + 10 + 0,5
        ],
    )
    def test_formula(self, ttft, tokens, speed, post, expected):
        assert min_total_budget(ttft, tokens, speed, post) == pytest.approx(expected)

    def test_default_budgets_are_feasible(self):
        assert DEFAULT_BUDGETS[(SLOW_PATH, "simple")].total_s >= min_total_budget(1.5, 150, 150.0)
        assert DEFAULT_BUDGETS[(SLOW_PATH, "medium")].total_s >= min_total_budget(2.5, 500, 100.0)
        assert DEFAULT_BUDGETS[(SLOW_PATH, "complex")].total_s >= min_total_budget(3.0, 800, 80.0, 0.5)

    @pytest.mark.parametrize("args", [(1.0, 100, 0.0), (1.0, 100, -5.0), (-1.0, 100, 50.0), (1.0, -1, 50.0)])
    def test_invalid(self, args):
        with pytest.raises(ValueError):
            min_total_budget(*args)


@pytest.mark.unit
class TestExpectedLatency:
    PRE = ("router", "embed", "search", "rerank", "assemble")

    def test_old_slow_simple_pipeline(self):
        # урок 4.1: 0,04 + 0,60 + 0,10 + модель 1,20 + проверка 0,50 = 2,44 с
        ttft, total = expected_latency(self.PRE, 0.40, 0.80, post_stages=("validate_full",))
        assert ttft == pytest.approx(1.14)
        assert total == pytest.approx(2.44)

    def test_new_slow_simple_pipeline(self):
        ttft, total = expected_latency(
            self.PRE, 0.40, 0.80, post_stages=("validate_light",), skip={"rerank"},
        )
        assert ttft == pytest.approx(0.74)
        assert total == pytest.approx(1.55)

    def test_skip_of_unused_stage_is_harmless(self):
        assert expected_latency(("router",), 0.1, 0.2, skip={"rerank"}) == pytest.approx((0.14, 0.34))

    def test_unknown_stage(self):
        with pytest.raises(ValueError):
            expected_latency(("router", "magic"), 0.1, 0.2)
        with pytest.raises(ValueError):
            expected_latency(("router",), 0.1, 0.2, skip={"magic"})

    def test_negative_numbers(self):
        with pytest.raises(ValueError):
            expected_latency(("router",), -0.1, 0.2)
        with pytest.raises(ValueError):
            expected_latency(("router",), 0.1, -0.2)


@pytest.mark.unit
class TestAbandonmentLedger:
    @staticmethod
    def filled() -> AbandonmentLedger:
        ledger = AbandonmentLedger()
        for _ in range(8):
            ledger.record(SLOW_PATH, "medium", STATUS_COMPLETED, 6.0, first_token_seen=True)
        ledger.record(SLOW_PATH, "medium", STATUS_ABANDONED, 3.0, first_token_seen=False)
        ledger.record(SLOW_PATH, "medium", STATUS_ABANDONED, 9.0, first_token_seen=True)
        for _ in range(19):
            ledger.record(FAST_PATH, "simple", STATUS_COMPLETED, 0.7)
        ledger.record(FAST_PATH, "simple", STATUS_ABANDONED, 1.1)
        return ledger

    def test_rate_by_filter(self):
        ledger = self.filled()
        assert ledger.rate(SLOW_PATH, "medium") == pytest.approx(0.2)
        assert ledger.rate(FAST_PATH, "simple") == pytest.approx(0.05)
        assert ledger.rate(path=SLOW_PATH) == pytest.approx(0.2)
        assert ledger.rate(request_class="simple") == pytest.approx(0.05)
        assert ledger.rate() == pytest.approx(3 / 30)

    def test_rate_without_records(self):
        assert AbandonmentLedger().rate() is None
        assert self.filled().rate(ASYNC_PATH, "complex") is None

    def test_seen_nothing_share(self):
        ledger = self.filled()
        assert ledger.seen_nothing_share(SLOW_PATH, "medium") == pytest.approx(0.5)
        assert ledger.seen_nothing_share() == pytest.approx(2 / 3)
        assert ledger.seen_nothing_share(ASYNC_PATH) is None

    def test_median_wait_at_abandon_ignores_completed(self):
        ledger = self.filled()
        assert ledger.median_wait_at_abandon(SLOW_PATH, "medium") == pytest.approx(6.0)
        assert ledger.median_wait_at_abandon() == pytest.approx(3.0)
        assert AbandonmentLedger().median_wait_at_abandon() is None

    def test_summary(self):
        summary = self.filled().summary()
        assert set(summary) == {(SLOW_PATH, "medium"), (FAST_PATH, "simple")}
        medium = summary[(SLOW_PATH, "medium")]
        assert medium["count"] == 10 and medium["abandoned"] == 2
        assert medium["rate"] == pytest.approx(0.2)
        assert medium["seen_nothing_share"] == pytest.approx(0.5)
        simple = summary[(FAST_PATH, "simple")]
        assert simple["count"] == 20 and simple["abandoned"] == 1

    def test_summary_without_abandoned_has_none_share(self):
        ledger = AbandonmentLedger()
        ledger.record(FAST_PATH, "simple", STATUS_COMPLETED, 0.5)
        assert ledger.summary()[(FAST_PATH, "simple")]["seen_nothing_share"] is None
        assert ledger.summary()[(FAST_PATH, "simple")]["rate"] == 0

    def test_invalid_records(self):
        ledger = AbandonmentLedger()
        with pytest.raises(ValueError):
            ledger.record(SLOW_PATH, "medium", "gone", 1.0)
        with pytest.raises(ValueError):
            ledger.record(SLOW_PATH, "medium", STATUS_ABANDONED, -1.0)
        with pytest.raises(ValueError):
            ledger.record(SLOW_PATH, "medium", STATUS_ABANDONED, math.nan)
        assert ledger.rate() is None   # некорректные записи не сохраняются


@pytest.mark.integration
class TestLatencyBudgetIntegration:
    """Требует запущенного сервиса с подключением из задания 2 (/query и /metrics/latency)."""

    def test_budget_headers_on_query(self):
        pytest.skip("Запускать вручную после подключения к API")
