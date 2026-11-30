from __future__ import annotations

import random
from types import SimpleNamespace

import pytest

from app.evaluation.cases import SystemVersion
from app.evaluation.online_eval import DIM_ALL, KIND_MEAN, KIND_PROPORTION, WindowAggregate
from app.evaluation.release_gate import ActiveCanary, ActiveState, ReleaseRecord
from app.evaluation.slices import wilson_interval
from app.observability import quality_alerts as qa
from app.observability.latency import SLO_INSUFFICIENT, SLO_OK, SLO_VIOLATED, SLOReport, SLOResult
from app.observability.quality_alerts import (
    CAT_COST,
    CAT_LATENCY,
    CAT_PIPELINE,
    CAT_QUALITY,
    CAT_SHIFT,
    CHECK_EVAL_COVERAGE,
    CHECK_EVAL_FAILURES,
    CHECK_EXPORT_DOWN,
    CHECK_EXPORT_LOSS,
    NOTIFY_ESCALATED,
    NOTIFY_NEW,
    NOTIFY_REMINDER,
    ROUTE_DASHBOARD,
    ROUTE_PAGE,
    ROUTE_TICKET,
    SEVERITY_INFO,
    STATE_FIRING,
    STATE_INSUFFICIENT,
    STATE_OK,
    STATUS_ALERT,
    STATUS_NO_DATA,
    STATUS_OK,
    Alert,
    AlertManager,
    BurnPolicy,
    ExporterHealth,
    PipelineRule,
    QualityRule,
    QualitySLO,
    RoutingPolicy,
    alert_key,
)
from app.observability.usage import (
    ANOMALY_DROP,
    ANOMALY_NEW_SERIES,
    ANOMALY_SPIKE,
    SEVERITY_CRITICAL,
    SEVERITY_WARNING,
    Anomaly,
)


@pytest.fixture
def needs_wilson():
    if wilson_interval(1, 2) is None:
        pytest.skip("нужен wilson_interval из задания 2.2 (app/evaluation/slices.py)")


class Clock:
    def __init__(self, start: float = 1000.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


def row(
    *,
    metric: str = "faithfulness",
    start: float = 0.0,
    width: float = 900.0,
    n: int = 60,
    est: float = 0.8,
    low: float | None = None,
    high: float | None = None,
    dim: str = DIM_ALL,
    value: str = DIM_ALL,
    complete: bool = True,
    n_results: int | None = None,
    n_failed: int = 0,
    kind: str = KIND_PROPORTION,
) -> WindowAggregate:
    return WindowAggregate(
        window_start=start, window_end=start + width, dimension=dim, value=value, metric=metric, kind=kind, n=n,
        estimate=est, ci_low=est - 0.05 if low is None else low, ci_high=est + 0.05 if high is None else high,
        n_results=n if n_results is None else n_results, n_failed=n_failed, spent_rub=0.0, budget_used=None,
        complete=complete,
    )


RULE = QualityRule("faithfulness_low", "faithfulness", baseline=0.8, tolerance=0.05, min_n=30)  # граница 0.75


def alert(key_rule: str = "r", *, severity: str = SEVERITY_WARNING, category: str = CAT_QUALITY,
          dim: str = DIM_ALL, value: str = DIM_ALL, start: float = 0.0) -> Alert:
    return Alert(
        key=alert_key(category, key_rule, dim, value), rule=key_rule, category=category, severity=severity,
        summary="s", window_start=start, window_end=start + 900.0, slice=(dim, value),
    )


# --------------------------------------------------------------------------------------------------------------
# Правила качества
# --------------------------------------------------------------------------------------------------------------

@pytest.mark.unit
class TestQualityRule:
    def test_threshold_and_critical_threshold(self):
        assert RULE.threshold == pytest.approx(0.75)
        assert RULE.critical_threshold == pytest.approx(0.65)
        inverse = QualityRule("h", "hallucination", baseline=0.02, tolerance=0.01, higher_is_better=False)
        assert inverse.threshold == pytest.approx(0.03)
        assert inverse.critical_threshold == pytest.approx(0.13)

    @pytest.mark.parametrize("kwargs", [
        {"baseline": 1.2}, {"tolerance": -0.1}, {"min_n": 0}, {"dimensions": ()}, {"critical_margin": -1},
    ])
    def test_validation(self, kwargs):
        base = dict(name="r", metric="m", baseline=0.8)
        with pytest.raises(ValueError):
            QualityRule(**{**base, **kwargs})


@pytest.mark.unit
class TestEvaluateQuality:
    def test_ok_when_interval_touches_the_allowed_range(self):
        [r] = qa.evaluate_quality([RULE], [row(est=0.78, low=0.70, high=0.86)])
        assert r.state == STATE_OK and r.severity == ""

    def test_firing_warning_when_whole_interval_below_threshold(self):
        [r] = qa.evaluate_quality([RULE], [row(est=0.70, low=0.64, high=0.74)])
        assert r.state == STATE_FIRING and r.severity == SEVERITY_WARNING
        assert r.firing and r.n == 60 and r.rule is RULE

    def test_critical_when_even_optimistic_bound_is_far_below(self):
        [r] = qa.evaluate_quality([RULE], [row(est=0.55, low=0.48, high=0.62)])
        assert r.state == STATE_FIRING and r.severity == SEVERITY_CRITICAL

    def test_boundary_is_strict(self):
        [at_threshold] = qa.evaluate_quality([RULE], [row(low=0.65, high=0.75)])
        [below] = qa.evaluate_quality([RULE], [row(low=0.65, high=0.7499)])
        assert at_threshold.state == STATE_OK
        assert below.state == STATE_FIRING
        [at_critical] = qa.evaluate_quality([RULE], [row(low=0.5, high=0.65)])
        assert at_critical.severity == SEVERITY_WARNING

    def test_small_sample_is_insufficient_not_a_false_alarm(self):
        [r] = qa.evaluate_quality([RULE], [row(n=15, est=0.3, low=0.1, high=0.4)])
        assert r.state == STATE_INSUFFICIENT and r.severity == ""
        assert "15" in r.reason and "30" in r.reason

    def test_min_n_boundary_is_inclusive(self):
        [r] = qa.evaluate_quality([RULE], [row(n=30, est=0.3, low=0.1, high=0.4)])
        assert r.state == STATE_FIRING

    def test_lower_is_better_uses_lower_bound(self):
        rule = QualityRule("halluc", "hallucination", baseline=0.02, tolerance=0.01, higher_is_better=False)
        [ok, bad, crit] = qa.evaluate_quality([rule], [
            row(metric="hallucination", est=0.04, low=0.02, high=0.07),
            row(metric="hallucination", est=0.08, low=0.05, high=0.12),
            row(metric="hallucination", est=0.30, low=0.2, high=0.4),
        ])
        assert ok.state == STATE_OK
        assert bad.state == STATE_FIRING and bad.severity == SEVERITY_WARNING
        assert crit.severity == SEVERITY_CRITICAL

    def test_incomplete_windows_are_skipped_by_default(self):
        rows = [row(est=0.5, low=0.4, high=0.6, complete=False)]
        assert qa.evaluate_quality([RULE], rows) == []
        [r] = qa.evaluate_quality([RULE], rows, only_complete=False)
        assert r.state == STATE_FIRING

    def test_metric_and_dimension_filters(self):
        rows = [
            row(metric="other", est=0.1, low=0.0, high=0.2),
            row(dim="intent", value="refund", est=0.1, low=0.0, high=0.2),
            row(est=0.9, low=0.85, high=0.95),
        ]
        results = qa.evaluate_quality([RULE], rows)
        assert [(r.dimension, r.value) for r in results] == [(DIM_ALL, DIM_ALL)]
        sliced = QualityRule("f", "faithfulness", baseline=0.8, tolerance=0.05, dimensions=(DIM_ALL, "intent"))
        both = qa.evaluate_quality([sliced], rows)
        assert {r.dimension for r in both} == {DIM_ALL, "intent"}

    def test_mean_kind_is_evaluated_the_same_way(self):
        [r] = qa.evaluate_quality([RULE], [row(kind=KIND_MEAN, est=0.6, low=0.55, high=0.65)])
        assert r.state == STATE_FIRING

    def test_result_order_follows_rows_then_rules(self):
        r2 = QualityRule("second", "faithfulness", baseline=0.8, tolerance=0.05)
        rows = [row(start=0.0, est=0.9, low=0.85, high=0.95), row(start=900.0, est=0.9, low=0.85, high=0.95)]
        results = qa.evaluate_quality([RULE, r2], rows)
        assert [(r.window_start, r.rule.name) for r in results] == [
            (0.0, "faithfulness_low"), (0.0, "second"), (900.0, "faithfulness_low"), (900.0, "second"),
        ]

    def test_constant_threshold_story_vs_interval_rule(self, needs_wilson):
        """Истинная faithfulness 0.85, окна по 15 запросов: константа 0.8 шумит, правило по интервалу молчит."""
        rng = random.Random(42)
        const_hits = 0
        rule = QualityRule("f", "faithfulness", baseline=0.85, tolerance=0.03, min_n=30)
        aggregates = []
        for i in range(300):
            good = sum(rng.random() < 0.85 for _ in range(15))
            const_hits += (good / 15) < 0.8
            low, high = wilson_interval(good, 15)
            aggregates.append(row(start=i * 900.0, n=15, est=good / 15, low=low, high=high))
        assert const_hits > 30  # ожидание около 18% окон, то есть около 53 из 300
        results = qa.evaluate_quality([rule], aggregates)
        assert len(results) == 300
        assert all(r.state == STATE_INSUFFICIENT for r in results)
        assert not qa.alerts_from_quality(results)

    def test_pooled_windows_keep_false_alarms_rare(self, needs_wilson):
        rng = random.Random(7)
        rule = QualityRule("f", "faithfulness", baseline=0.85, tolerance=0.03, min_n=30)
        aggregates = []
        for i in range(400):
            good = sum(rng.random() < 0.85 for _ in range(60))
            low, high = wilson_interval(good, 60)
            aggregates.append(row(start=i * 900.0, n=60, est=good / 60, low=low, high=high))
        firing = [r for r in qa.evaluate_quality([rule], aggregates) if r.firing]
        assert len(firing) <= 8  # ожидание около 0.6% окон, то есть 2-3 из 400


@pytest.mark.unit
class TestEstimateBaseline:
    def test_weighted_mean(self):
        rows = [row(start=0, n=100, est=0.9), row(start=900, n=300, est=0.82)]
        assert qa.estimate_baseline(rows, "faithfulness") == pytest.approx((90 + 246) / 400)

    def test_too_little_history_returns_none(self):
        assert qa.estimate_baseline([row(n=100, est=0.9)], "faithfulness", min_total_n=200) is None
        assert qa.estimate_baseline([], "faithfulness") is None

    def test_filters_metric_cell_and_incomplete(self):
        rows = [
            row(n=300, est=0.9),
            row(n=300, est=0.1, metric="other"),
            row(n=300, est=0.2, dim="intent", value="refund"),
            row(n=300, est=0.3, complete=False),
        ]
        assert qa.estimate_baseline(rows, "faithfulness") == pytest.approx(0.9)
        assert qa.estimate_baseline(rows, "faithfulness", dimension="intent", value="refund") == pytest.approx(0.2)


# --------------------------------------------------------------------------------------------------------------
# Quality SLO и burn rate
# --------------------------------------------------------------------------------------------------------------

@pytest.mark.unit
class TestBurnPrimitives:
    def test_burn_rate(self):
        assert qa.burn_rate(80, 100, 0.95) == pytest.approx(4.0)
        assert qa.burn_rate(95, 100, 0.95) == pytest.approx(1.0)
        assert qa.burn_rate(100, 100, 0.95) == pytest.approx(0.0)
        assert qa.burn_rate(0, 0, 0.95) is None

    @pytest.mark.parametrize("args", [(5, 10, 1.0), (5, 10, 0.0), (11, 10, 0.9), (-1, 10, 0.9)])
    def test_burn_rate_validation(self, args):
        with pytest.raises(ValueError):
            qa.burn_rate(*args)

    def test_budget_exhaustion(self):
        month = 28 * 86400.0
        assert qa.budget_exhaustion_s(10.0, month) == pytest.approx(month / 10)
        assert qa.budget_exhaustion_s(10.0, month, consumed=0.5) == pytest.approx(month / 20)
        assert qa.budget_exhaustion_s(1.0, month, consumed=1.0) == pytest.approx(0.0)
        assert qa.budget_exhaustion_s(0.0, month) is None
        with pytest.raises(ValueError):
            qa.budget_exhaustion_s(1.0, month, consumed=1.5)
        with pytest.raises(ValueError):
            qa.budget_exhaustion_s(1.0, 0.0)

    def test_pool_window_sums_only_windows_inside(self):
        rows = [
            row(start=0, n=50, est=0.8),         # вне окна [900, 2700]
            row(start=900, n=40, est=0.75),      # 30 хороших
            row(start=1800, n=60, est=0.5),      # 30 хороших
            row(start=2700, n=10, est=1.0),      # выходит за правую границу
            row(start=450, n=20, est=1.0),       # окно торчит за левую границу [900, 2700]
            row(start=2250, n=20, est=1.0),      # окно торчит за правую границу
        ]
        assert qa.pool_window(rows, "faithfulness", start=900, end=2700) == (60, 100)
        assert qa.pool_window(rows, "faithfulness", start=0, end=3600) == (150, 200)

    def test_pool_window_ignores_foreign_rows(self):
        rows = [
            row(n=40, est=0.5, metric="other"),
            row(n=40, est=0.5, dim="intent", value="x"),
            row(n=40, est=0.5, kind=KIND_MEAN),
            row(n=40, est=0.5, complete=False),
            row(n=40, est=0.5),
        ]
        assert qa.pool_window(rows, "faithfulness", start=0, end=900) == (20, 40)


def _stream(n_windows: int, *, n: int, est: float, start: float = 0.0, width: float = 900.0):
    return [row(start=start + i * width, width=width, n=n, est=est) for i in range(n_windows)]


SLO = QualitySLO("answer_quality", "faithfulness", objective=0.95)


@pytest.mark.unit
class TestEvaluateBurn:
    def test_fast_burn_fires_when_both_windows_burn(self):
        rows = _stream(4, n=30, est=0.4, start=3600.0)  # плохих 60%: burn 12x
        by_name = {r.policy.name: r for r in qa.evaluate_burn(SLO, rows, 7200.0)}
        fast = by_name["fast"]
        assert fast.state == STATE_FIRING and fast.severity == SEVERITY_CRITICAL
        assert fast.long_burn == pytest.approx(12.0) and fast.short_burn == pytest.approx(12.0)
        assert fast.long_n == 120 and fast.short_n == 30
        assert "12.0x" in fast.reason
        # те же данные укладываются и в медленное окно: оба окна горят, но это только тикет
        assert by_name["slow"].state == STATE_FIRING and by_name["slow"].severity == SEVERITY_WARNING

    def test_recovered_problem_does_not_alert(self):
        rows = _stream(3, n=30, est=0.3, start=3600.0) + [row(start=6300.0, n=30, est=0.97)]
        fast = qa.evaluate_burn(SLO, rows, 7200.0)[0]
        assert fast.state == STATE_OK
        assert fast.long_burn >= 10.0 > fast.short_burn

    def test_short_spike_without_long_window_does_not_alert(self):
        rows = _stream(3, n=30, est=0.97, start=3600.0) + [row(start=6300.0, n=30, est=0.2)]
        fast = qa.evaluate_burn(SLO, rows, 7200.0)[0]
        assert fast.short_burn >= 10.0 > fast.long_burn
        assert fast.state == STATE_OK

    def test_insufficient_sample_in_either_window(self):
        rows = _stream(4, n=7, est=0.2, start=3600.0)  # 28 в длинном, 7 в коротком
        fast = qa.evaluate_burn(SLO, rows, 7200.0)[0]
        assert fast.state == STATE_INSUFFICIENT and fast.severity == ""
        assert fast.long_n == 28 and fast.short_n == 7
        empty = qa.evaluate_burn(SLO, [], 7200.0)[0]
        assert empty.state == STATE_INSUFFICIENT and empty.long_burn is None and empty.short_burn is None

    def test_slow_policy_is_a_ticket_not_a_page(self):
        rows = _stream(24, n=30, est=0.8, start=0.0)  # плохих 20%: burn 4x, ниже fast (10x), выше slow (3x)
        results = {r.policy.name: r for r in qa.evaluate_burn(SLO, rows, 21600.0)}
        assert results["fast"].state == STATE_OK
        assert results["slow"].state == STATE_FIRING and results["slow"].severity == SEVERITY_WARNING

    def test_custom_policies_and_cell(self):
        policy = BurnPolicy("p", long_s=1800.0, short_s=900.0, factor=2.0, severity=SEVERITY_WARNING, min_n=10)
        rows = [row(start=0.0, n=20, est=0.7, dim="risk", value="high"), row(start=900.0, n=20, est=0.7, dim="risk", value="high")]
        [res] = qa.evaluate_burn(SLO, rows, 1800.0, [policy], dimension="risk", value="high")
        assert res.state == STATE_FIRING and res.long_n == 40
        [none] = qa.evaluate_burn(SLO, rows, 1800.0, [policy])
        assert none.state == STATE_INSUFFICIENT

    def test_policy_and_slo_validation(self):
        with pytest.raises(ValueError):
            BurnPolicy("x", long_s=60.0, short_s=120.0, factor=2.0, severity=SEVERITY_WARNING)
        with pytest.raises(ValueError):
            QualitySLO("x", "m", objective=1.0)

    def test_alerts_from_burn(self):
        rows = _stream(4, n=30, est=0.4, start=3600.0)
        alerts = qa.alerts_from_burn(qa.evaluate_burn(SLO, rows, 7200.0))
        assert [a.key for a in alerts] == ["burn:answer_quality/fast:all=all", "burn:answer_quality/slow:all=all"]
        assert [a.severity for a in alerts] == [SEVERITY_CRITICAL, SEVERITY_WARNING]
        assert alerts[0].window_end == 7200.0 and alerts[0].window_start == 3600.0


# --------------------------------------------------------------------------------------------------------------
# Задержка, стоимость, конвейер
# --------------------------------------------------------------------------------------------------------------

def slo_result(*, status: str, observed: float | None, threshold: float = 2.0, count: int = 100, slo: str = "p95_total",
               dim: str = DIM_ALL, value: str = DIM_ALL) -> SLOResult:
    return SLOResult(slo=slo, metric="total", quantile="p95", dimension=dim, value=value, threshold_s=threshold,
                     observed_s=observed, count=count, required_samples=20, status=status)


@pytest.mark.unit
class TestAlertsFromSlo:
    def test_only_violations_become_alerts(self):
        report = SLOReport(results=(
            slo_result(status=SLO_OK, observed=1.2),
            slo_result(status=SLO_INSUFFICIENT, observed=None, count=5, slo="p95_ttft"),
            slo_result(status=SLO_VIOLATED, observed=2.5, dim="model", value="mid", slo="p95_by_model"),
        ))
        alerts = qa.alerts_from_slo(report, now=10_000.0)
        assert len(alerts) == 1
        a = alerts[0]
        assert a.key == "latency:p95_by_model:model=mid" and a.category == CAT_LATENCY
        assert a.severity == SEVERITY_WARNING and a.slice == ("model", "mid")
        assert (a.observed, a.expected) == (2.5, 2.0)
        assert (a.window_start, a.window_end) == (9100.0, 10_000.0)
        assert "2.50" in a.summary and "2.00" in a.summary

    def test_critical_when_far_over_target(self):
        report = SLOReport(results=(slo_result(status=SLO_VIOLATED, observed=3.0),))
        [a] = qa.alerts_from_slo(report, now=1000.0)
        assert a.severity == SEVERITY_CRITICAL
        [b] = qa.alerts_from_slo(report, now=1000.0, critical_factor=2.0)
        assert b.severity == SEVERITY_WARNING

    def test_validation(self):
        report = SLOReport(results=())
        with pytest.raises(ValueError):
            qa.alerts_from_slo(report, now=1.0, critical_factor=0.5)
        with pytest.raises(ValueError):
            qa.alerts_from_slo(report, now=1.0, window_s=0)
        assert qa.alerts_from_slo(report, now=1.0) == []


def anomaly(*, kind: str = ANOMALY_SPIKE, severity: str = SEVERITY_CRITICAL, value: float = 5000.0,
            baseline: float = 1000.0, key: tuple[str, ...] = ("acme", "faq")) -> Anomaly:
    return Anomaly(
        key=key, dims=("tenant", "feature"), window=10, window_start=36_000.0, window_s=3600.0, kind=kind,
        severity=severity, value=value, baseline=baseline, scale=100.0, score=40.0, history=10, reason="r",
    )


@pytest.mark.unit
class TestAlertsFromAnomalies:
    def test_spike_alert(self):
        [a] = qa.alerts_from_anomalies([anomaly()])
        assert a.category == CAT_COST and a.rule == "usage" and a.severity == SEVERITY_CRITICAL
        assert a.key == "cost:usage:tenant,feature=acme,faq"
        assert a.slice == ("tenant,feature", "acme,faq")
        assert (a.window_start, a.window_end) == (36_000.0, 39_600.0)
        assert (a.observed, a.expected) == (5000.0, 1000.0)
        assert "5 000" in a.summary and "1 000" in a.summary

    def test_drop_is_capped_at_warning(self):
        [a] = qa.alerts_from_anomalies([anomaly(kind=ANOMALY_DROP, severity=SEVERITY_CRITICAL, value=0.0)])
        assert a.severity == SEVERITY_WARNING

    def test_kind_is_not_part_of_the_key(self):
        [spike] = qa.alerts_from_anomalies([anomaly(kind=ANOMALY_SPIKE, severity=SEVERITY_WARNING)])
        [new] = qa.alerts_from_anomalies([anomaly(kind=ANOMALY_NEW_SERIES, severity=SEVERITY_CRITICAL)])
        assert spike.key == new.key

    def test_empty(self):
        assert qa.alerts_from_anomalies([]) == []


def agg_cell(*, start: float, n_results: int, n_failed: int, complete: bool = True) -> WindowAggregate:
    return row(start=start, n=n_results - n_failed, est=0.9, n_results=n_results, n_failed=n_failed, complete=complete)


@pytest.mark.unit
class TestEvaluatePipeline:
    def test_failures_use_lower_wilson_bound_and_min_n(self, needs_wilson):
        rows = [
            agg_cell(start=0.0, n_results=20, n_failed=10),      # мало данных
            agg_cell(start=900.0, n_results=100, n_failed=14),   # 14%: нижняя граница около 8.5% — ещё не уверены
            agg_cell(start=1800.0, n_results=100, n_failed=30),  # 30%: нижняя граница около 22%
            agg_cell(start=2700.0, n_results=100, n_failed=60),  # половина и больше — критично
        ]
        res = [r for r in qa.evaluate_pipeline(rows) if r.check == CHECK_EVAL_FAILURES]
        assert [r.state for r in res] == [STATE_INSUFFICIENT, STATE_OK, STATE_FIRING, STATE_FIRING]
        assert [r.severity for r in res] == ["", "", SEVERITY_WARNING, SEVERITY_CRITICAL]
        assert res[2].observed == pytest.approx(0.3) and res[2].limit == 0.10 and res[2].n == 100
        assert res[0].window_start == 0.0 and res[0].window_end == 900.0

    def test_window_is_taken_once_from_the_all_cell(self, needs_wilson):
        rows = [
            row(metric="a", start=0.0, n=100, n_results=100, n_failed=30),
            row(metric="b", start=0.0, n=100, n_results=100, n_failed=30),
            row(metric="a", start=0.0, n=40, n_results=40, n_failed=30, dim="intent", value="x"),
            row(metric="a", start=900.0, n=100, n_results=100, n_failed=0, complete=False),
        ]
        res = qa.evaluate_pipeline(rows)
        assert len(res) == 1 and res[0].firing
        both = qa.evaluate_pipeline(rows, only_complete=False)
        assert [r.window_start for r in both] == [0.0, 900.0]

    def test_coverage_needs_sampled(self, needs_wilson):
        rows = [agg_cell(start=0.0, n_results=60, n_failed=0), agg_cell(start=900.0, n_results=90, n_failed=0),
                agg_cell(start=1800.0, n_results=10, n_failed=0)]
        res = [r for r in qa.evaluate_pipeline(rows, sampled={0.0: 100, 900.0: 100, 1800.0: 12})
               if r.check == CHECK_EVAL_COVERAGE]
        assert [r.state for r in res] == [STATE_FIRING, STATE_OK, STATE_INSUFFICIENT]
        assert res[0].observed == pytest.approx(0.6) and res[0].severity == SEVERITY_WARNING
        assert not [r for r in qa.evaluate_pipeline(rows) if r.check == CHECK_EVAL_COVERAGE]

    def test_exporter_loss_uses_delta_and_min_events(self):
        prev = ExporterHealth(sent=1000, dropped=10)
        now = ExporterHealth(sent=1900, dropped=110)
        res = {r.check: r for r in qa.evaluate_pipeline([], exporter=now, previous=prev, at=5000.0)}
        loss = res[CHECK_EXPORT_LOSS]
        assert loss.state == STATE_FIRING and loss.observed == pytest.approx(0.1)
        assert loss.n == 1000 and (loss.window_start, loss.window_end) == (5000.0, 5000.0)
        small = {r.check: r for r in qa.evaluate_pipeline([], exporter=ExporterHealth(sent=40, dropped=20))}
        assert small[CHECK_EXPORT_LOSS].state == STATE_INSUFFICIENT

    def test_exporter_counter_reset_means_restart(self):
        prev = ExporterHealth(sent=10_000, dropped=500)
        now = ExporterHealth(sent=300, dropped=0)
        loss = {r.check: r for r in qa.evaluate_pipeline([], exporter=now, previous=prev)}[CHECK_EXPORT_LOSS]
        assert loss.state == STATE_OK and loss.n == 300

    def test_exporter_down(self):
        res = {r.check: r for r in qa.evaluate_pipeline([], exporter=ExporterHealth(sent=500, consecutive_failures=5))}
        assert res[CHECK_EXPORT_DOWN].state == STATE_FIRING and res[CHECK_EXPORT_DOWN].severity == SEVERITY_CRITICAL
        ok = {r.check: r for r in qa.evaluate_pipeline([], exporter=ExporterHealth(sent=500, consecutive_failures=4))}
        assert ok[CHECK_EXPORT_DOWN].state == STATE_OK

    def test_no_exporter_no_export_checks(self):
        assert qa.evaluate_pipeline([]) == []

    def test_custom_rule_and_alerts(self, needs_wilson):
        rule = PipelineRule(max_failed_share=0.5, min_n=10)
        res = qa.evaluate_pipeline([agg_cell(start=0.0, n_results=20, n_failed=8)], rule)
        assert res[0].state == STATE_OK
        bad = qa.evaluate_pipeline([], exporter=ExporterHealth(sent=500, consecutive_failures=9))
        [a] = qa.alerts_from_pipeline(bad)
        assert a.key == "pipeline:export_down:all=all" and a.category == CAT_PIPELINE and a.severity == SEVERITY_CRITICAL

    def test_exporter_health_reads_counters(self):
        fake = SimpleNamespace(sent_events=10, dropped_overflow=2, dropped_expired=3, send_errors=4,
                               consecutive_failures=1, pending_events=7)
        assert qa.exporter_health(fake) == ExporterHealth(sent=10, dropped=5, send_errors=4, consecutive_failures=1, pending=7)


@pytest.mark.unit
class TestMixShift:
    def test_same_mix_is_ok(self):
        s = qa.mix_shift({"a": 500, "b": 500}, {"a": 480, "b": 520})
        assert s.state == STATE_OK and s.psi < 0.01

    def test_big_shift_fires_and_names_the_mover(self):
        s = qa.mix_shift({"faq": 700, "refund": 200, "contract": 100}, {"faq": 400, "refund": 200, "contract": 400})
        assert s.state == STATE_FIRING and s.severity == SEVERITY_WARNING and s.top_mover == "contract"
        a = qa.alert_from_shift(s, dimension="intent", window_start=0.0, window_end=900.0)
        assert a is not None and a.category == CAT_SHIFT and a.key == "shift:mix:intent=all"

    def test_moderate_shift_is_info(self):
        s = qa.mix_shift({"a": 500, "b": 500}, {"a": 700, "b": 300})
        assert s.state == STATE_FIRING and s.severity == SEVERITY_INFO
        assert qa.route_for(s.severity, CAT_SHIFT) == ROUTE_DASHBOARD

    def test_insufficient_and_no_alert(self):
        s = qa.mix_shift({"a": 10}, {"b": 10})
        assert s.state == STATE_INSUFFICIENT and s.psi is None
        assert qa.alert_from_shift(s, dimension="intent", window_start=0.0, window_end=1.0) is None

    def test_new_value_in_current_traffic(self):
        s = qa.mix_shift({"a": 1000}, {"a": 700, "new": 300})
        assert s.state == STATE_FIRING and s.top_mover == "new"

    def test_slice_counts_dedupes_metric_rows(self):
        rows = [
            row(metric="m1", start=0.0, dim="intent", value="a", n=10, n_results=10),
            row(metric="m2", start=0.0, dim="intent", value="a", n=10, n_results=10),
            row(metric="m1", start=900.0, dim="intent", value="a", n=5, n_results=5),
            row(metric="m1", start=0.0, dim="intent", value="b", n=7, n_results=7),
            row(metric="m1", start=0.0, dim="risk", value="high", n=99, n_results=99),
            row(metric="m1", start=1800.0, dim="intent", value="a", n=50, n_results=50),
        ]
        assert qa.slice_counts(rows, "intent", start=0.0, end=1800.0) == {"a": 15, "b": 7}


# --------------------------------------------------------------------------------------------------------------
# Контекст алерта
# --------------------------------------------------------------------------------------------------------------

V1 = SystemVersion(prompt_version="support@v1#aaa", model="mid-domestic", index_version="idx-1")
V2 = SystemVersion(prompt_version="support@v2#bbb", model="mid-domestic", index_version="idx-1")
V3 = SystemVersion(prompt_version="support@v2#bbb", model="mid-domestic", index_version="idx-2")


def record(seq: int, at: float, event: str, cand: str, before: SystemVersion, after: SystemVersion, share: float = 1.0,
           author: str = "ilya") -> ReleaseRecord:
    changes = tuple(
        name for name, a, b in (("prompt", before.prompt_version, after.prompt_version),
                                ("index", before.index_version, after.index_version)) if a != b
    )
    return ReleaseRecord(seq=seq, at=at, event=event, candidate_id=cand, share=share, before=before, after=after,
                         changes=changes, author=author)


class FakeLog:
    def __init__(self, records, *, stable=V1, canaries=()):
        self.records = list(records)
        self.stable = stable
        self.canaries = tuple(canaries)
        self.calls = []

    def active_at(self, t):
        self.calls.append(("active_at", t))
        return ActiveState(at=t, stable=self.stable, canaries=self.canaries)

    def changes_between(self, t0, t1):
        self.calls.append(("changes_between", t0, t1))
        return tuple(r for r in self.records if t0 <= r.at <= t1)


def fired(rule: QualityRule, *, dim: str, value: str, est: float, n: int = 60, start: float = 10_000.0):
    return qa.evaluate_quality([rule], [row(start=start, dim=dim, value=value, n=n, est=est, low=est - 0.05, high=est - 0.01)]
                               )[0]


@pytest.mark.unit
class TestBuildContext:
    RULE = QualityRule("f", "faithfulness", baseline=0.9, tolerance=0.05, dimensions=(DIM_ALL, "intent", "risk"))

    def _alert(self, start: float = 10_000.0) -> Alert:
        return alert("f", start=start)

    def test_local_scope_lists_worst_slices_first(self):
        results = [
            fired(self.RULE, dim="intent", value="refund", est=0.70),
            fired(self.RULE, dim="intent", value="contract", est=0.60),
            fired(self.RULE, dim="risk", value="high", est=0.60),
            qa.evaluate_quality([self.RULE], [row(start=10_000.0, dim="intent", value="faq", n=60, est=0.9, low=0.85, high=0.95)])[0],
            fired(self.RULE, dim="intent", value="other_window", est=0.1, start=0.0),
        ]
        ctx = qa.build_context(self._alert(), results=results)
        assert ctx.scope == "local"
        assert [(s.dimension, s.value) for s in ctx.affected] == [("intent", "contract"), ("risk", "high"), ("intent", "refund")]
        assert ctx.affected[0].estimate == pytest.approx(0.60) and ctx.affected[0].n == 60
        assert ctx.stable_version == "" and ctx.recent_changes == ()

    def test_global_scope(self):
        results = [fired(self.RULE, dim=DIM_ALL, value=DIM_ALL, est=0.6), fired(self.RULE, dim="intent", value="refund", est=0.5)]
        ctx = qa.build_context(self._alert(), results=results)
        assert ctx.scope == "global" and len(ctx.affected) == 1

    def test_unknown_scope_without_results(self):
        ctx = qa.build_context(self._alert())
        assert ctx.scope == "unknown" and ctx.affected == ()

    def test_other_rule_is_ignored(self):
        other = QualityRule("g", "faithfulness", baseline=0.9, tolerance=0.05, dimensions=("intent",))
        ctx = qa.build_context(self._alert(), results=[fired(other, dim="intent", value="refund", est=0.5)])
        assert ctx.affected == ()

    def test_versions_and_changes(self):
        canary = ActiveCanary("cand-7", 0.25, V2, V3, ("index",))
        log = FakeLog(
            [
                record(1, 1_000.0, "full", "old", V1, V1),               # вне lookback
                record(2, 9_000.0, "canary_start", "cand-7", V2, V3, share=0.25),
                record(3, 9_900.0, "full", "cand-6", V1, V2, author="olga"),
                record(4, 10_400.0, "promote", "cand-7", V2, V3, share=0.5),
            ],
            stable=V2, canaries=(canary,),
        )
        ctx = qa.build_context(self._alert(), release_log=log, lookback_s=3600.0)
        assert ctx.stable_version == "support@v2#bbb / mid-domestic / index idx-1"
        assert ctx.canaries == ("cand-7@25%",)
        assert [c.candidate_id for c in ctx.recent_changes] == ["cand-7", "cand-6", "cand-7"]
        assert [c.at for c in ctx.recent_changes] == [10_400.0, 9_900.0, 9_000.0]
        assert [c.before_onset for c in ctx.recent_changes] == [False, True, True]
        assert ctx.recent_changes[1].author == "olga" and ctx.recent_changes[1].changes == ("prompt",)
        assert ctx.recent_changes[0].share == 0.5 and ctx.recent_changes[0].event == "promote"
        assert ("active_at", 10_000.0) in log.calls
        assert ("changes_between", 6400.0, 10_900.0) in log.calls

    def test_no_stable_version(self):
        log = FakeLog([], stable=None)
        ctx = qa.build_context(self._alert(), release_log=log)
        assert ctx.stable_version == "" and ctx.canaries == ()

    def test_negative_lookback(self):
        with pytest.raises(ValueError):
            qa.build_context(self._alert(), lookback_s=-1.0)

    def test_enrich_attaches_context_without_mutation(self):
        original = self._alert()
        [enriched] = qa.enrich([original], release_log=FakeLog([]))
        assert original.context is None and enriched.context is not None and enriched.key == original.key

    def test_real_release_log(self):
        from app.evaluation.release_gate import ReleaseCandidate, ReleaseLog

        clock = Clock(500.0)
        log = ReleaseLog(V1, clock=clock)
        cand = ReleaseCandidate("cand-1", V1, V2, author="ilya")
        try:
            rec = log.append("canary_start", cand, share=0.1)
        except (NotImplementedError, ValueError):
            rec = None
        if rec is None:
            pytest.skip("нужны ReleaseLog.append/changes_between/active_at из задания 4.2")
        clock.advance(400.0)
        ctx = qa.build_context(alert("f", start=800.0), release_log=log, lookback_s=600.0)
        assert ctx.stable_version.startswith("support@v1#aaa")
        assert ctx.canaries == ("cand-1@10%",)
        assert [c.candidate_id for c in ctx.recent_changes] == ["cand-1"]


# --------------------------------------------------------------------------------------------------------------
# Маршрутизация и AlertManager
# --------------------------------------------------------------------------------------------------------------

@pytest.mark.unit
class TestRouting:
    def test_default_mapping(self):
        assert qa.route_for(SEVERITY_CRITICAL, CAT_QUALITY) == ROUTE_PAGE
        assert qa.route_for(SEVERITY_WARNING, CAT_COST) == ROUTE_TICKET
        assert qa.route_for(SEVERITY_INFO, CAT_PIPELINE) == ROUTE_DASHBOARD

    def test_category_cap(self):
        assert qa.route_for(SEVERITY_CRITICAL, CAT_SHIFT) == ROUTE_TICKET
        assert qa.route_for(SEVERITY_INFO, CAT_SHIFT) == ROUTE_DASHBOARD  # потолок не повышает

    def test_custom_policy(self):
        policy = RoutingPolicy(by_severity={SEVERITY_CRITICAL: ROUTE_PAGE, SEVERITY_WARNING: ROUTE_PAGE,
                                            SEVERITY_INFO: ROUTE_TICKET},
                               max_route_by_category={CAT_COST: ROUTE_TICKET})
        assert qa.route_for(SEVERITY_WARNING, CAT_QUALITY, policy) == ROUTE_PAGE
        assert qa.route_for(SEVERITY_WARNING, CAT_COST, policy) == ROUTE_TICKET

    def test_unknown_severity(self):
        with pytest.raises(ValueError):
            qa.route_for("fatal", CAT_QUALITY)


@pytest.mark.unit
class TestAlertManager:
    def test_new_alert_is_sent_once_and_repeats_are_suppressed(self):
        clock = Clock()
        mgr = AlertManager(clock, cooldown_s=3600.0)
        [n] = mgr.process([alert("f")])
        assert n.reason == NOTIFY_NEW and n.route == ROUTE_TICKET and n.severity == SEVERITY_WARNING
        for _ in range(3):
            clock.advance(600.0)
            assert mgr.process([alert("f")]) == []
        assert mgr.suppressed_total == 3
        assert mgr.active() == ["quality:f:all=all"]

    def test_reminder_after_cooldown(self):
        clock = Clock()
        mgr = AlertManager(clock, cooldown_s=3600.0, resolve_after_s=10_000.0)
        mgr.process([alert("f")])
        clock.advance(3599.0)
        assert mgr.process([alert("f")]) == []
        clock.advance(1.0)
        [n] = mgr.process([alert("f")])
        assert n.reason == NOTIFY_REMINDER
        clock.advance(100.0)
        assert mgr.process([alert("f")]) == []  # cooldown отсчитывается от последней отправки

    def test_escalation_ignores_cooldown(self):
        clock = Clock()
        mgr = AlertManager(clock, cooldown_s=3600.0)
        mgr.process([alert("f", severity=SEVERITY_WARNING)])
        clock.advance(60.0)
        [n] = mgr.process([alert("f", severity=SEVERITY_CRITICAL)])
        assert n.reason == NOTIFY_ESCALATED and n.route == ROUTE_PAGE
        clock.advance(60.0)
        assert mgr.process([alert("f", severity=SEVERITY_CRITICAL)]) == []
        clock.advance(60.0)
        assert mgr.process([alert("f", severity=SEVERITY_WARNING)]) == []  # понижение молча

    def test_resolved_alert_is_new_again(self):
        clock = Clock()
        mgr = AlertManager(clock, cooldown_s=3600.0, resolve_after_s=1800.0)
        mgr.process([alert("f")])
        clock.advance(1800.0)
        assert mgr.process([]) == [] and mgr.active() == ["quality:f:all=all"]  # граница включительно
        clock.advance(1.0)
        assert mgr.process([]) == [] and mgr.active() == []
        [n] = mgr.process([alert("f")])
        assert n.reason == NOTIFY_NEW

    def test_continuing_alert_is_never_resolved(self):
        clock = Clock()
        mgr = AlertManager(clock, cooldown_s=100_000.0, resolve_after_s=1000.0)
        mgr.process([alert("f")])
        for _ in range(5):
            clock.advance(900.0)
            assert mgr.process([alert("f")]) == []
        assert mgr.suppressed_total == 5

    def test_slices_of_one_rule_are_grouped(self):
        mgr = AlertManager(Clock())
        alerts = [alert("f", dim="intent", value=v) for v in ("refund", "contract", "faq")]
        [n] = mgr.process(alerts)
        assert n.group == "quality:f" and len(n.alerts) == 3
        assert [a.slice[1] for a in n.alerts] == ["contract", "faq", "refund"]

    def test_group_notifies_only_about_unsent_alerts(self):
        clock = Clock()
        mgr = AlertManager(clock, cooldown_s=3600.0)
        mgr.process([alert("f", dim="intent", value="refund")])
        clock.advance(60.0)
        [n] = mgr.process([alert("f", dim="intent", value="refund"), alert("f", dim="intent", value="contract")])
        assert [a.slice[1] for a in n.alerts] == ["contract"]
        assert n.reason == NOTIFY_NEW and n.suppressed == 1

    def test_different_rules_are_separate_and_sorted_by_urgency(self):
        mgr = AlertManager(Clock())
        out = mgr.process([
            alert("b", severity=SEVERITY_WARNING),
            alert("a", severity=SEVERITY_CRITICAL, category=CAT_COST),
            alert("c", severity=SEVERITY_INFO, category=CAT_SHIFT),
        ])
        assert [(n.group, n.route) for n in out] == [("cost:a", ROUTE_PAGE), ("quality:b", ROUTE_TICKET), ("shift:c", ROUTE_DASHBOARD)]

    def test_group_severity_route_and_reason_take_the_maximum(self):
        clock = Clock()
        mgr = AlertManager(clock)
        mgr.process([alert("f", dim="intent", value="a", severity=SEVERITY_WARNING)])
        clock.advance(10.0)
        [n] = mgr.process([
            alert("f", dim="intent", value="a", severity=SEVERITY_CRITICAL),
            alert("f", dim="intent", value="b", severity=SEVERITY_WARNING),
        ])
        assert n.severity == SEVERITY_CRITICAL and n.route == ROUTE_PAGE and n.reason == NOTIFY_ESCALATED
        assert len(n.alerts) == 2

    def test_duplicates_in_one_call_keep_highest_severity(self):
        mgr = AlertManager(Clock())
        [n] = mgr.process([alert("f", severity=SEVERITY_WARNING), alert("f", severity=SEVERITY_CRITICAL),
                           alert("f", severity=SEVERITY_INFO)])
        assert len(n.alerts) == 1 and n.alerts[0].severity == SEVERITY_CRITICAL

    def test_category_cap_applies_to_notification_route(self):
        mgr = AlertManager(Clock())
        [n] = mgr.process([alert("mix", severity=SEVERITY_CRITICAL, category=CAT_SHIFT)])
        assert n.route == ROUTE_TICKET

    def test_custom_group_by(self):
        mgr = AlertManager(Clock(), group_by=lambda a: a.slice[1])
        out = mgr.process([alert("f", dim="intent", value="refund"), alert("g", dim="intent", value="refund"),
                           alert("f", dim="intent", value="faq")])
        assert sorted((n.group, len(n.alerts)) for n in out) == [("faq", 1), ("refund", 2)]

    def test_empty_input_and_validation(self):
        assert AlertManager(Clock()).process([]) == []
        with pytest.raises(ValueError):
            AlertManager(Clock(), cooldown_s=-1.0)


# --------------------------------------------------------------------------------------------------------------
# Дашборд
# --------------------------------------------------------------------------------------------------------------

@pytest.mark.unit
class TestDashboard:
    def _full(self):
        rule2 = QualityRule("halluc", "groundedness", baseline=0.9, tolerance=0.05, min_n=30)
        quality = qa.evaluate_quality([RULE, rule2], [
            row(start=0.0, est=0.9, low=0.85, high=0.95),
            row(start=900.0, est=0.6, low=0.55, high=0.65),          # последнее окно по faithfulness: firing
            row(start=900.0, metric="groundedness", n=12, est=0.9),   # мало данных
            row(start=900.0, est=0.1, low=0.0, high=0.2, dim="intent", value="x"),  # срез в дашборд не попадает
        ], only_complete=True)
        burns = qa.evaluate_burn(SLO, _stream(4, n=30, est=0.4, start=3600.0), 7200.0)
        slo = SLOReport(results=(
            slo_result(status=SLO_VIOLATED, observed=2.5),
            slo_result(status=SLO_OK, observed=1.0, slo="ttft", dim="model", value="mid"),
            slo_result(status=SLO_INSUFFICIENT, observed=None, count=5, slo="stage"),
        ))
        pipeline = qa.evaluate_pipeline([], exporter=ExporterHealth(sent=500, consecutive_failures=6))
        alerts = qa.alerts_from_quality(quality)
        return qa.build_dashboard(now=7200.0, quality=quality, burns=burns, slo=slo, anomalies=[anomaly()],
                                  pipeline=pipeline, alerts=alerts)

    def test_sections_in_fixed_order(self):
        d = self._full()
        assert [s.title for s in d.sections] == ["Качество", "Задержка", "Стоимость", "Конвейер оценки"]
        assert d.generated_at == 7200.0

    def test_quality_rows_use_latest_all_cell_and_burn(self):
        rows = self._full().section("Качество").rows
        by_name = {r.name: r for r in rows}
        assert by_name["faithfulness"].status == STATUS_ALERT
        assert by_name["faithfulness"].value == "0.60 [0.55; 0.65] n=60"
        assert by_name["groundedness"].status == STATUS_NO_DATA and by_name["groundedness"].value == "n=12 < 30"
        assert by_name["answer_quality burn fast"].status == STATUS_ALERT
        assert by_name["answer_quality burn fast"].value == "12.0x / 12.0x"
        assert by_name["answer_quality burn slow"].status == STATUS_ALERT
        assert len(rows) == 4

    def test_latency_rows(self):
        rows = self._full().section("Задержка").rows
        assert [(r.name, r.status) for r in rows] == [
            ("p95_total", STATUS_ALERT), ("ttft [model=mid]", STATUS_OK), ("stage", STATUS_NO_DATA)]
        assert rows[0].value == "2.50 с / 2.00 с" and rows[2].value == "n=5 < 20"

    def test_cost_rows(self):
        [r] = self._full().section("Стоимость").rows
        assert r.name == "tenant=acme,feature=faq" and r.status == STATUS_ALERT
        assert r.value == "5 000 ₽ (baseline 1 000 ₽)"

    def test_pipeline_rows(self):
        rows = self._full().section("Конвейер оценки").rows
        assert {(r.name, r.status) for r in rows} == {(CHECK_EXPORT_LOSS, STATUS_OK), (CHECK_EXPORT_DOWN, STATUS_ALERT)}

    def test_empty_dashboard(self):
        d = qa.build_dashboard(now=1.0)
        for title in ("Качество", "Задержка", "Конвейер оценки"):
            assert d.section(title).rows == (qa.DashboardRow("—", "нет данных", STATUS_NO_DATA),)
        [cost] = d.section("Стоимость").rows
        assert (cost.name, cost.value, cost.status) == ("аномалий расхода", "нет", STATUS_OK)
        assert d.alerts == ()

    def test_render(self):
        text = qa.render_dashboard(self._full())
        lines = text.split("\n")
        assert lines[0] == "Дашборд: качество, задержка, стоимость @ 7200"
        assert "[Качество]" in lines and "[Задержка]" in lines and "[Стоимость]" in lines and "[Конвейер оценки]" in lines
        assert any(l.startswith("  [ALERT] faithfulness: 0.60 [0.55; 0.65] n=60 — ") for l in lines)
        assert "  [NO DATA] groundedness: n=12 < 30 — n=12 < min_n=30" in lines
        assert "  [OK] ttft [model=mid]: 1.00 с / 2.00 с" in lines
        assert "" not in lines
        assert lines[-2].startswith("Активные алерты: 1")
        assert lines[-1].startswith("  [warning] quality:faithfulness_low:all=all: ")

    def test_render_without_alerts(self):
        text = qa.render_dashboard(qa.build_dashboard(now=5.0))
        assert text.split("\n")[-2:] == ["Активные алерты: 0", "  нет"]
        assert "  [NO DATA] —: нет данных" in text
        assert "  [OK] аномалий расхода: нет" in text


# --------------------------------------------------------------------------------------------------------------
# Сквозной сценарий
# --------------------------------------------------------------------------------------------------------------

@pytest.mark.unit
class TestEndToEnd:
    def test_regression_is_caught_with_context(self):
        rule = QualityRule("faithfulness_low", "faithfulness", baseline=0.9, tolerance=0.05, min_n=30,
                           dimensions=(DIM_ALL, "intent"))
        rows = [
            row(start=0.0, n=60, est=0.91, low=0.85, high=0.95),
            row(start=900.0, n=60, est=0.62, low=0.55, high=0.69),
            row(start=900.0, n=20, est=0.4, low=0.2, high=0.64, dim="intent", value="refund"),   # мало данных
            row(start=900.0, n=40, est=0.55, low=0.45, high=0.67, dim="intent", value="contract"),
            row(start=900.0, n=40, est=0.92, low=0.85, high=0.96, dim="intent", value="faq"),
        ]
        results = qa.evaluate_quality([rule], rows)
        alerts = qa.alerts_from_quality(results)
        assert {a.slice for a in alerts} == {(DIM_ALL, DIM_ALL), ("intent", "contract")}
        log = FakeLog([record(1, 700.0, "full", "cand-9", V1, V2)], stable=V2)
        enriched = qa.enrich(alerts, release_log=log, results=results, lookback_s=3600.0)
        mgr = AlertManager(Clock())
        [n] = mgr.process(enriched)
        assert n.group == "quality:faithfulness_low" and n.route == ROUTE_PAGE  # интервал далеко за границей: critical
        ctx = n.alerts[0].context
        assert ctx is not None and ctx.scope == "global"
        assert [(s.dimension, s.value) for s in ctx.affected] == [("intent", "contract")]
        assert ctx.recent_changes[0].candidate_id == "cand-9" and ctx.recent_changes[0].before_onset
        dash = qa.build_dashboard(now=1800.0, quality=results, alerts=enriched)
        assert dash.section("Качество").rows[0].status == STATUS_ALERT
