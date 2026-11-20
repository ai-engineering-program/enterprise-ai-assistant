import pytest

from app.routing.shadow import (
    Guardrail,
    ShadowRecord,
    ShadowReport,
    ShadowSampler,
    build_report,
    check_guardrails,
    wilson_lower_bound,
)


def records(route, worse, tie, better):
    out = []
    for i in range(worse):
        out.append(ShadowRecord(f"{route}-w{i}", route, "cheap_worse"))
    for i in range(tie):
        out.append(ShadowRecord(f"{route}-t{i}", route, "tie"))
    for i in range(better):
        out.append(ShadowRecord(f"{route}-b{i}", route, "cheap_better"))
    return out


@pytest.mark.unit
class TestShadowSampler:
    def test_bucket_is_deterministic_and_in_range(self):
        s = ShadowSampler(0.01)
        value = s.bucket("req-1")
        assert 0.0 <= value < 1.0
        assert value == ShadowSampler(0.5).bucket("req-1")

    def test_salt_changes_bucket(self):
        assert ShadowSampler(0.1, salt="a").bucket("req-1") != ShadowSampler(0.1, salt="b").bucket("req-1")

    def test_rate_zero_and_one(self):
        ids = [f"r{i}" for i in range(200)]
        none = ShadowSampler(0.0)
        every = ShadowSampler(1.0)
        assert not any(none.should_sample(i, routed_cheap=True, personal_data=False) for i in ids)
        assert all(every.should_sample(i, routed_cheap=True, personal_data=False) for i in ids)

    def test_rate_close_to_target(self):
        s = ShadowSampler(0.05)
        hits = sum(s.should_sample(f"req-{i}", routed_cheap=True, personal_data=False) for i in range(20_000))
        assert 800 < hits < 1200   # 5% от 20 000 = 1000

    def test_personal_data_never_sampled(self):
        s = ShadowSampler(1.0)
        assert s.should_sample("req-1", routed_cheap=True, personal_data=True) is False

    def test_strong_routed_never_sampled(self):
        s = ShadowSampler(1.0)
        assert s.should_sample("req-1", routed_cheap=False, personal_data=False) is False

    def test_same_request_same_decision(self):
        s = ShadowSampler(0.3)
        first = s.should_sample("req-42", routed_cheap=True, personal_data=False)
        assert all(s.should_sample("req-42", routed_cheap=True, personal_data=False) == first for _ in range(5))

    @pytest.mark.parametrize("rate", [-0.1, 1.1])
    def test_invalid_rate(self, rate):
        with pytest.raises(ValueError):
            ShadowSampler(rate)


@pytest.mark.unit
class TestReport:
    def test_counts_and_rates(self):
        report = build_report(records("small-local", 8, 85, 7))
        assert report.n("small-local") == 100
        assert report.worse_rate("small-local") == pytest.approx(0.08)
        assert report.better_rate("small-local") == pytest.approx(0.07)

    def test_all_verdicts_present(self):
        report = build_report(records("mid-domestic", 3, 0, 0))
        assert dict(report.counts["mid-domestic"]) == {"cheap_better": 0, "tie": 0, "cheap_worse": 3}

    def test_routes_are_separate(self):
        report = build_report(records("small-local", 1, 9, 0) + records("mid-domestic", 5, 5, 0))
        assert report.worse_rate("small-local") == pytest.approx(0.1)
        assert report.worse_rate("mid-domestic") == pytest.approx(0.5)

    def test_unknown_route_is_empty(self):
        report = ShadowReport()
        assert report.n("x") == 0
        assert report.worse_rate("x") == 0.0
        assert report.better_rate("x") == 0.0

    def test_unknown_verdict(self):
        with pytest.raises(ValueError):
            build_report([ShadowRecord("1", "small-local", "great")])


@pytest.mark.unit
class TestWilson:
    def test_known_value(self):
        assert wilson_lower_bound(50, 100) == pytest.approx(0.4038, abs=1e-3)

    def test_zero_successes(self):
        assert wilson_lower_bound(0, 100) == pytest.approx(0.0, abs=1e-9)

    def test_empty(self):
        assert wilson_lower_bound(0, 0) == 0.0

    def test_below_observed_rate_and_grows_with_n(self):
        small = wilson_lower_bound(8, 100)
        large = wilson_lower_bound(80, 1000)
        assert small < 0.08 and large < 0.08
        assert large > small

    def test_invalid(self):
        with pytest.raises(ValueError):
            wilson_lower_bound(11, 10)


@pytest.mark.unit
class TestGuardrails:
    SMALL = Guardrail("small-local", max_worse_rate=0.08, min_samples=200)
    MID = Guardrail("mid-domestic", max_worse_rate=0.12, min_samples=200)

    def check(self, recs, *guards):
        return check_guardrails(build_report(recs), guards)

    def test_collect_when_few_samples(self):
        (v,) = self.check(records("small-local", 30, 20, 0), self.SMALL)
        assert v.action == "collect"
        assert v.n == 50

    def test_keep_within_limit(self):
        (v,) = self.check(records("small-local", 14, 230, 6), self.SMALL)   # 5,6%
        assert v.action == "keep"
        assert v.route == "small-local"
        assert v.worse_rate == pytest.approx(14 / 250)

    def test_watch_when_over_limit_but_noisy(self):
        # 10% при n=200: нижняя граница Уилсона ≈ 6,6% < 8%, это может быть шум
        (v,) = self.check(records("small-local", 20, 170, 10), self.SMALL)
        assert v.action == "watch"

    def test_rollback_when_clearly_over(self):
        # 16% при n=300: нижняя граница ≈ 12,3% > 8%
        (v,) = self.check(records("small-local", 48, 240, 12), self.SMALL)
        assert v.action == "rollback"
        assert v.reason

    def test_routes_decided_independently_and_in_order(self):
        recs = records("small-local", 10, 285, 5) + records("mid-domestic", 90, 200, 10)
        verdicts = self.check(recs, self.MID, self.SMALL)
        assert [v.route for v in verdicts] == ["mid-domestic", "small-local"]
        assert [v.action for v in verdicts] == ["rollback", "keep"]

    def test_route_without_records_collects(self):
        (v,) = self.check([], self.SMALL)
        assert v.action == "collect"
        assert v.n == 0

    def test_exactly_at_limit_is_not_rollback(self):
        (v,) = self.check(records("small-local", 24, 276, 0), self.SMALL)   # ровно 8%
        assert v.action == "keep"


@pytest.mark.integration
class TestShadowIntegration:
    def test_with_real_provider(self):
        pytest.skip("Нужны ключи провайдера и разрешённая выборка без ПДн — запускать вручную")
