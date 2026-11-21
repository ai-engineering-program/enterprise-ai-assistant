import os
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

from app.routing.budget import (
    BLOCK,
    BLOCKED_MODEL,
    DOWNGRADE,
    NORMAL,
    SCOPE_TENANT,
    SCOPE_USER,
    UNKNOWN_TENANT,
    AnomalyDetector,
    Budget,
    BudgetLedger,
    BudgetRouter,
    DowngradePolicy,
    InMemorySpendStore,
    count_key,
    hour_key,
    is_blocked,
    period_key,
    spend_key,
)
from app.routing.router import RouteDecision, RouteRequest

# Цены из курса: сложный запрос на сильной модели стоит 10,26 ₽, на средней — 2,05 ₽.
STRONG_COST = 10.26
MID_COST = 2.05


class FakeClock:
    def __init__(self, now: datetime):
        self.now = now

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **kwargs) -> None:
        self.now += timedelta(**kwargs)


class FakeInner:
    """Внутренний маршрутизатор: отдаёт заранее заданное решение и считает вызовы."""

    def __init__(self, decision: RouteDecision):
        self.decision = decision
        self.calls = 0

    def route(self, request: RouteRequest) -> RouteDecision:
        self.calls += 1
        return self.decision


COMPLEX = RouteDecision(
    model="strong-default", request_class="complex", fallback_model=None, reason="class:complex"
)
MEDIUM = RouteDecision(
    model="mid-domestic", request_class="medium", fallback_model="strong-default", reason="class:medium"
)
SIMPLE = RouteDecision(model="small-local", request_class="simple", reason="class:simple")


@pytest.fixture
def clock():
    return FakeClock(datetime(2027, 1, 15, 3, 10))


@pytest.fixture
def store():
    return InMemorySpendStore()


def make_ledger(clock, store, *, tenants=None, default=None, user=None, period="month"):
    return BudgetLedger(
        tenants if tenants is not None else {"bi-reports": Budget(1000.0)},
        default_tenant_budget=default or Budget(100.0),
        user_budget=user,
        store=store,
        clock=clock,
        period=period,
    )


def req(department="bi-reports", user_id="", text="Проанализируй отклонения по магазину"):
    return RouteRequest(text=text, request_id="r1", department=department, user_id=user_id)


@pytest.mark.unit
class TestKeysUnit:
    def test_period_keys(self):
        now = datetime(2027, 2, 9, 14, 30)
        assert period_key(now, "day") == "2027-02-09"
        assert period_key(now, "month") == "2027-02"
        assert period_key(now, "quarter") == "2027-Q1"
        assert period_key(datetime(2027, 4, 1), "quarter") == "2027-Q2"
        assert period_key(datetime(2027, 12, 31), "quarter") == "2027-Q4"

    def test_default_period_is_month(self):
        assert period_key(datetime(2027, 2, 9)) == "2027-02"

    def test_unknown_period_rejected(self):
        with pytest.raises(ValueError):
            period_key(datetime(2027, 2, 9), "week")

    def test_hour_key(self):
        assert hour_key(datetime(2027, 1, 15, 3, 59)) == "2027-01-15T03"

    def test_spend_and_count_keys_differ(self):
        assert spend_key("tenant", "bi", "2027-01") != count_key("tenant", "bi", "2027-01")
        assert spend_key("tenant", "bi", "2027-01") != spend_key("user", "bi", "2027-01")


@pytest.mark.unit
class TestBudgetUnit:
    def test_state_thresholds(self):
        b = Budget(1000.0)
        assert b.state_for(0) == NORMAL
        assert b.state_for(799.99) == NORMAL
        assert b.state_for(800.0) == DOWNGRADE
        assert b.state_for(999.99) == DOWNGRADE
        assert b.state_for(1000.0) == BLOCK
        assert b.state_for(5000.0) == BLOCK

    def test_share(self):
        assert Budget(200.0).share(50.0) == pytest.approx(0.25)

    def test_custom_thresholds(self):
        b = Budget(1000.0, downgrade_at=0.5, block_at=0.9)
        assert b.state_for(500.0) == DOWNGRADE
        assert b.state_for(900.0) == BLOCK

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"limit_rub": 0},
            {"limit_rub": -5},
            {"limit_rub": 100, "downgrade_at": 0},
            {"limit_rub": 100, "downgrade_at": 0.9, "block_at": 0.8},
            {"limit_rub": 100, "hourly_request_limit": 0},
        ],
    )
    def test_invalid_budget_rejected(self, kwargs):
        with pytest.raises(ValueError):
            Budget(**kwargs)


@pytest.mark.unit
class TestStoreUnit:
    def test_add_accumulates_and_returns_total(self, store):
        assert store.add("k", 1.5) == pytest.approx(1.5)
        assert store.add("k", 2.0) == pytest.approx(3.5)
        assert store.get("k") == pytest.approx(3.5)

    def test_missing_key_is_zero(self, store):
        assert store.get("nothing") == 0.0

    def test_negative_amount_rejected(self, store):
        with pytest.raises(ValueError):
            store.add("k", -1.0)

    def test_keys_are_independent(self, store):
        store.add("a", 1.0)
        assert store.get("b") == 0.0


@pytest.mark.unit
class TestLedgerUnit:
    def test_record_accumulates_for_tenant_and_user(self, clock, store):
        ledger = make_ledger(clock, store, user=Budget(600.0))
        ledger.record("bi-reports", "u-17", STRONG_COST)
        ledger.record("bi-reports", "u-17", STRONG_COST)
        assert ledger.spent(SCOPE_TENANT, "bi-reports") == pytest.approx(2 * STRONG_COST)
        assert ledger.spent(SCOPE_USER, "u-17") == pytest.approx(2 * STRONG_COST)

    def test_record_without_user_does_not_touch_users(self, clock, store):
        ledger = make_ledger(clock, store, user=Budget(600.0))
        ledger.record("bi-reports", "", 5.0)
        assert ledger.spent(SCOPE_USER, "") == 0.0
        assert ledger.spent(SCOPE_TENANT, "bi-reports") == pytest.approx(5.0)

    def test_negative_cost_rejected(self, clock, store):
        with pytest.raises(ValueError):
            make_ledger(clock, store).record("bi-reports", "", -1.0)

    def test_record_breakdown_uses_total_cost(self, clock, store):
        ledger = make_ledger(clock, store)
        breakdown = SimpleNamespace(total_cost=10.26)
        assert ledger.record_breakdown("bi-reports", "", breakdown) == pytest.approx(10.26)
        assert ledger.spent(SCOPE_TENANT, "bi-reports") == pytest.approx(10.26)

    def test_new_month_starts_from_zero(self, clock, store):
        ledger = make_ledger(clock, store)
        ledger.record("bi-reports", "", 900.0)
        assert ledger.status(SCOPE_TENANT, "bi-reports").state == DOWNGRADE
        clock.now = datetime(2027, 2, 1, 0, 5)
        assert ledger.spent(SCOPE_TENANT, "bi-reports") == 0.0
        assert ledger.status(SCOPE_TENANT, "bi-reports").state == NORMAL

    def test_quarter_period_spans_months(self, clock, store):
        ledger = make_ledger(clock, store, period="quarter")
        ledger.record("bi-reports", "", 100.0)
        clock.now = datetime(2027, 3, 20, 10, 0)
        ledger.record("bi-reports", "", 50.0)
        assert ledger.spent(SCOPE_TENANT, "bi-reports") == pytest.approx(150.0)
        clock.now = datetime(2027, 4, 1, 0, 0)
        assert ledger.spent(SCOPE_TENANT, "bi-reports") == 0.0

    def test_invalid_period_rejected(self, clock, store):
        with pytest.raises(ValueError):
            make_ledger(clock, store, period="week")

    def test_status_follows_budget(self, clock, store):
        ledger = make_ledger(clock, store)
        ledger.record("bi-reports", "", 799.0)
        assert ledger.status(SCOPE_TENANT, "bi-reports").state == NORMAL
        ledger.record("bi-reports", "", 1.0)
        status = ledger.status(SCOPE_TENANT, "bi-reports")
        assert status.state == DOWNGRADE
        assert status.spent_rub == pytest.approx(800.0)
        assert status.limit_rub == 1000.0
        assert status.share == pytest.approx(0.8)
        ledger.record("bi-reports", "", 200.0)
        assert ledger.status(SCOPE_TENANT, "bi-reports").state == BLOCK

    def test_unknown_tenant_uses_default_budget(self, clock, store):
        ledger = make_ledger(clock, store, default=Budget(100.0))
        ledger.record("new-integration", "", 95.0)
        assert ledger.status(SCOPE_TENANT, "new-integration").state == DOWNGRADE
        assert ledger.status(SCOPE_TENANT, "new-integration").limit_rub == 100.0

    def test_empty_tenant_accounted_as_unknown(self, clock, store):
        ledger = make_ledger(clock, store, default=Budget(100.0))
        ledger.record("", "", 100.0)
        assert ledger.spent(SCOPE_TENANT, UNKNOWN_TENANT) == pytest.approx(100.0)
        assert ledger.evaluate("").state == BLOCK
        assert ledger.evaluate("").ident == UNKNOWN_TENANT

    def test_evaluate_returns_worst_of_tenant_and_user(self, clock, store):
        ledger = make_ledger(clock, store, user=Budget(600.0))
        ledger.record("bi-reports", "u-17", 650.0)  # пользователь превысил, подразделение в норме
        status = ledger.evaluate("bi-reports", "u-17")
        assert status.state == BLOCK
        assert status.scope == SCOPE_USER
        assert status.ident == "u-17"

    def test_evaluate_prefers_tenant_on_tie(self, clock, store):
        ledger = make_ledger(clock, store, tenants={"bi": Budget(100.0)}, user=Budget(100.0))
        ledger.record("bi", "u-1", 90.0)
        status = ledger.evaluate("bi", "u-1")
        assert status.state == DOWNGRADE
        assert status.scope == SCOPE_TENANT

    def test_evaluate_ignores_user_without_user_budget(self, clock, store):
        ledger = make_ledger(clock, store, user=None)
        ledger.record("bi-reports", "u-1", 10.0)
        assert ledger.evaluate("bi-reports", "u-1").scope == SCOPE_TENANT

    def test_hourly_quota(self, clock, store):
        ledger = make_ledger(clock, store, tenants={"bi": Budget(10_000.0, hourly_request_limit=3)})
        for _ in range(2):
            ledger.record("bi", "", 1.0)
        assert ledger.evaluate("bi").quota_exceeded is False
        ledger.record("bi", "", 1.0)
        status = ledger.evaluate("bi")
        assert status.quota_exceeded is True
        assert status.state == NORMAL  # рубли в порядке, квота исчерпана
        clock.advance(hours=1)
        assert ledger.evaluate("bi").quota_exceeded is False

    def test_quota_is_per_scope(self, clock, store):
        ledger = make_ledger(clock, store, user=Budget(600.0, hourly_request_limit=2))
        ledger.record("bi-reports", "u-1", 1.0)
        ledger.record("bi-reports", "u-1", 1.0)
        assert ledger.evaluate("bi-reports", "u-1").quota_exceeded is True
        assert ledger.evaluate("bi-reports", "u-2").quota_exceeded is False

    def test_ledger_uses_injected_store(self, clock, store):
        ledger = make_ledger(clock, store)
        ledger.record("bi-reports", "", 7.0)
        assert store.get(spend_key(SCOPE_TENANT, "bi-reports", "2027-01")) == pytest.approx(7.0)
        assert store.get(spend_key(SCOPE_TENANT, "bi-reports", "2027-01-15T03")) == pytest.approx(7.0)
        assert store.get(count_key(SCOPE_TENANT, "bi-reports", "2027-01-15T03")) == 1


@pytest.mark.unit
class TestAnomalyUnit:
    def fill_history(self, store, clock, tenant, per_hour, days=7):
        """Один и тот же расход в тот же час суток за предыдущие дни."""
        for d in range(1, days + 1):
            store.add(spend_key(SCOPE_TENANT, tenant, hour_key(clock.now - timedelta(days=d))), per_hour)

    def test_night_burst_after_silent_nights(self, clock, store):
        # интеграция ночью обычно молчит; 27 700 ₽ за час — «скрипт на сильной модели»
        store.add(spend_key(SCOPE_TENANT, "bi-reports", hour_key(clock.now)), 27_700.0)
        anomaly = AnomalyDetector(store, clock).check("bi-reports")
        assert anomaly is not None
        assert anomaly.tenant == "bi-reports"
        assert anomaly.hour == "2027-01-15T03"
        assert anomaly.spent_rub == pytest.approx(27_700.0)
        assert anomaly.baseline_rub == 0.0
        assert anomaly.ratio is None

    def test_ratio_against_baseline(self, clock, store):
        self.fill_history(store, clock, "finance", 400.0)
        store.add(spend_key(SCOPE_TENANT, "finance", hour_key(clock.now)), 2400.0)
        anomaly = AnomalyDetector(store, clock).check("finance")
        assert anomaly is not None
        assert anomaly.baseline_rub == pytest.approx(400.0)
        assert anomaly.ratio == pytest.approx(6.0)

    def test_normal_hour_is_not_anomaly(self, clock, store):
        self.fill_history(store, clock, "finance", 400.0)
        store.add(spend_key(SCOPE_TENANT, "finance", hour_key(clock.now)), 1900.0)  # < 5 x 400
        assert AnomalyDetector(store, clock).check("finance") is None

    def test_small_absolute_spend_is_ignored(self, clock, store):
        store.add(spend_key(SCOPE_TENANT, "hr", hour_key(clock.now)), 120.0)  # база 0, но < 300 ₽
        assert AnomalyDetector(store, clock).check("hr") is None

    def test_baseline_is_median_not_mean(self, clock, store):
        # один прошлый всплеск не должен «приучить» детектор к всплескам
        values = [100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 50_000.0]
        for d, v in enumerate(values, start=1):
            store.add(spend_key(SCOPE_TENANT, "it", hour_key(clock.now - timedelta(days=d))), v)
        store.add(spend_key(SCOPE_TENANT, "it", hour_key(clock.now)), 1500.0)
        anomaly = AnomalyDetector(store, clock).check("it")
        assert anomaly is not None
        assert anomaly.baseline_rub == pytest.approx(100.0)

    def test_same_hour_of_day_not_neighbour_hours(self, clock, store):
        # днём расход высокий, ночью (тот же час, что сейчас) — нулевой
        for d in range(1, 8):
            store.add(spend_key(SCOPE_TENANT, "bi", hour_key(clock.now - timedelta(days=d, hours=-8))), 5000.0)
        store.add(spend_key(SCOPE_TENANT, "bi", hour_key(clock.now)), 1000.0)
        anomaly = AnomalyDetector(store, clock).check("bi")
        assert anomaly is not None and anomaly.baseline_rub == 0.0

    def test_lookback_days_limits_history(self, clock, store):
        store.add(spend_key(SCOPE_TENANT, "x", hour_key(clock.now - timedelta(days=10))), 9999.0)
        store.add(spend_key(SCOPE_TENANT, "x", hour_key(clock.now)), 1000.0)
        assert AnomalyDetector(store, clock, lookback_days=7).check("x").baseline_rub == 0.0

    def test_custom_factor_and_min(self, clock, store):
        self.fill_history(store, clock, "x", 100.0)
        store.add(spend_key(SCOPE_TENANT, "x", hour_key(clock.now)), 250.0)
        assert AnomalyDetector(store, clock).check("x") is None
        assert AnomalyDetector(store, clock, factor=2.0, min_rub=200.0).check("x") is not None

    def test_scan_returns_only_anomalous_tenants_in_order(self, clock, store):
        store.add(spend_key(SCOPE_TENANT, "a", hour_key(clock.now)), 10.0)
        store.add(spend_key(SCOPE_TENANT, "b", hour_key(clock.now)), 5000.0)
        store.add(spend_key(SCOPE_TENANT, "c", hour_key(clock.now)), 9000.0)
        found = AnomalyDetector(store, clock).scan(["a", "b", "c"])
        assert [x.tenant for x in found] == ["b", "c"]

    def test_detector_sees_ledger_spend(self, clock, store):
        ledger = make_ledger(clock, store)
        for _ in range(40):
            ledger.record("bi-reports", "", STRONG_COST)  # 410,4 ₽ за час
        assert AnomalyDetector(store, clock).check("bi-reports") is not None

    def test_invalid_params_rejected(self, clock, store):
        with pytest.raises(ValueError):
            AnomalyDetector(store, clock, factor=1.0)
        with pytest.raises(ValueError):
            AnomalyDetector(store, clock, lookback_days=0)
        with pytest.raises(ValueError):
            AnomalyDetector(store, clock, min_rub=-1)


@pytest.mark.unit
class TestDowngradePolicyUnit:
    def test_default_ladder_downgrades_only_strong(self):
        policy = DowngradePolicy()
        assert policy.lower("strong-default") == "mid-domestic"
        assert policy.lower("mid-domestic") is None
        assert policy.lower("small-local") is None

    def test_default_protected_includes_legal(self):
        assert "legal" in DowngradePolicy().protected_departments

    def test_self_mapping_rejected(self):
        with pytest.raises(ValueError):
            DowngradePolicy(ladder={"strong-default": "strong-default"})

    def test_cycle_rejected(self):
        with pytest.raises(ValueError):
            DowngradePolicy(ladder={"a": "b", "b": "c", "c": "a"})


@pytest.mark.unit
class TestBudgetRouterUnit:
    def router(self, clock, store, inner, *, tenants=None, user=None, policy=None, default=None):
        ledger = make_ledger(clock, store, tenants=tenants, user=user, default=default)
        return BudgetRouter(inner, ledger, policy), ledger

    def test_normal_returns_inner_decision_unchanged(self, clock, store):
        router, _ = self.router(clock, store, FakeInner(COMPLEX))
        assert router.route(req()) == COMPLEX

    def test_inner_called_once(self, clock, store):
        inner = FakeInner(COMPLEX)
        router, _ = self.router(clock, store, inner)
        router.route(req())
        assert inner.calls == 1

    def test_downgrade_complex_to_mid(self, clock, store):
        router, ledger = self.router(clock, store, FakeInner(COMPLEX))
        ledger.record("bi-reports", "", 850.0)
        decision = router.route(req())
        assert decision.model == "mid-domestic"
        assert decision.request_class == "complex"          # класс запроса не меняется
        assert decision.reason.startswith("budget_downgrade:tenant:bi-reports")
        assert "class:complex" in decision.reason            # исходная причина не теряется
        assert not is_blocked(decision)

    def test_downgrade_does_not_change_mid_or_small(self, clock, store):
        router, ledger = self.router(clock, store, FakeInner(MEDIUM))
        ledger.record("bi-reports", "", 850.0)
        assert router.route(req()).model == "mid-domestic"
        router2, ledger2 = self.router(clock, InMemorySpendStore(), FakeInner(SIMPLE))
        ledger2.record("bi-reports", "", 850.0)
        assert router2.route(req()) == SIMPLE

    def test_downgrade_replaces_expensive_fallback(self, clock, store):
        router, ledger = self.router(clock, store, FakeInner(MEDIUM))
        ledger.record("bi-reports", "", 850.0)
        decision = router.route(req())
        assert decision.model == "mid-domestic"
        assert decision.fallback_model is None   # запасная strong-default не должна возвращать расходы

    def test_downgrade_fallback_that_stays_valid_is_kept(self, clock, store):
        inner = FakeInner(RouteDecision(model="strong-default", fallback_model="small-local", reason="x"))
        router, ledger = self.router(clock, store, inner)
        ledger.record("bi-reports", "", 850.0)
        assert router.route(req()).fallback_model == "small-local"

    def test_protected_department_is_not_downgraded(self, clock, store):
        router, ledger = self.router(clock, store, FakeInner(COMPLEX), tenants={"legal": Budget(1000.0)})
        ledger.record("legal", "", 850.0)
        assert router.route(req(department="legal")) == COMPLEX

    def test_custom_protected_department(self, clock, store):
        policy = DowngradePolicy(protected_departments=frozenset({"it-ops"}))
        router, ledger = self.router(clock, store, FakeInner(COMPLEX), tenants={"it-ops": Budget(1000.0)}, policy=policy)
        ledger.record("it-ops", "", 850.0)
        assert router.route(req(department="it-ops")) == COMPLEX

    def test_block_hard_stop(self, clock, store):
        router, ledger = self.router(clock, store, FakeInner(COMPLEX))
        ledger.record("bi-reports", "", 1000.0)
        decision = router.route(req())
        assert is_blocked(decision)
        assert decision.model == BLOCKED_MODEL
        assert decision.fallback_model is None
        assert decision.reason.startswith("budget_block:tenant:bi-reports")

    def test_block_applies_to_any_class(self, clock, store):
        router, ledger = self.router(clock, store, FakeInner(SIMPLE))
        ledger.record("bi-reports", "", 1000.0)
        assert is_blocked(router.route(req()))

    def test_soft_budget_falls_to_floor_model(self, clock, store):
        router, ledger = self.router(
            clock, store, FakeInner(COMPLEX), tenants={"stores": Budget(1000.0, hard_stop=False)}
        )
        ledger.record("stores", "", 1200.0)
        decision = router.route(req(department="stores"))
        assert decision.model == "small-local"
        assert decision.fallback_model is None
        assert decision.reason.startswith("budget_floor:tenant:stores")
        assert not is_blocked(decision)

    def test_soft_budget_keeps_decision_already_on_floor(self, clock, store):
        router, ledger = self.router(
            clock, store, FakeInner(SIMPLE), tenants={"stores": Budget(1000.0, hard_stop=False)}
        )
        ledger.record("stores", "", 1200.0)
        assert router.route(req(department="stores")) == SIMPLE

    def test_quota_exceeded_blocks_even_with_money_left(self, clock, store):
        router, ledger = self.router(
            clock, store, FakeInner(COMPLEX), tenants={"bi": Budget(100_000.0, hourly_request_limit=2)}
        )
        ledger.record("bi", "", 1.0)
        ledger.record("bi", "", 1.0)
        decision = router.route(req(department="bi"))
        assert is_blocked(decision)
        assert decision.reason.startswith("quota_exceeded:tenant:bi")

    def test_quota_exceeded_blocks_even_soft_budget(self, clock, store):
        router, ledger = self.router(
            clock, store, FakeInner(COMPLEX), tenants={"bi": Budget(100_000.0, hard_stop=False, hourly_request_limit=1)}
        )
        ledger.record("bi", "", 1.0)
        assert is_blocked(router.route(req(department="bi")))

    def test_user_budget_limits_one_user_not_department(self, clock, store):
        router, ledger = self.router(clock, store, FakeInner(COMPLEX), user=Budget(600.0))
        ledger.record("bi-reports", "u-17", 650.0)
        assert is_blocked(router.route(req(user_id="u-17")))
        assert router.route(req(user_id="u-18")) == COMPLEX

    def test_unknown_department_gets_default_budget(self, clock, store):
        router, ledger = self.router(clock, store, FakeInner(COMPLEX), default=Budget(100.0))
        ledger.record("", "", 100.0)
        decision = router.route(req(department=""))
        assert is_blocked(decision)
        assert "unknown" in decision.reason

    def test_ledger_failure_downgrades_instead_of_failing_open_or_raising(self, clock, store):
        class BrokenLedger:
            def evaluate(self, tenant, user=""):
                raise ConnectionError("redis is down")

        router = BudgetRouter(FakeInner(COMPLEX), BrokenLedger())
        decision = router.route(req())
        assert decision.model == "mid-domestic"
        assert decision.reason.startswith("budget_unavailable")

    def test_ledger_failure_protected_department_unchanged(self, clock, store):
        class BrokenLedger:
            def evaluate(self, tenant, user=""):
                raise ConnectionError("redis is down")

        router = BudgetRouter(FakeInner(COMPLEX), BrokenLedger())
        assert router.route(req(department="legal")) == COMPLEX

    def test_does_not_mutate_inner_decision_or_request(self, clock, store):
        router, ledger = self.router(clock, store, FakeInner(COMPLEX))
        ledger.record("bi-reports", "", 850.0)
        request = req()
        router.route(request)
        assert COMPLEX.model == "strong-default"
        assert request == req()

    def test_router_is_a_router(self, clock, store):
        from app.routing.router import Router

        router, _ = self.router(clock, store, FakeInner(COMPLEX))
        assert isinstance(router, Router)

    def test_script_scenario_cost_is_capped(self, clock, store):
        """Сценарий «пятничный скрипт» из урока: 200 000 тяжёлых запросов против бюджета 120 000 ₽."""
        ledger = make_ledger(clock, store, tenants={"bi-reports": Budget(120_000.0)})
        router = BudgetRouter(FakeInner(COMPLEX), ledger)
        served = 0
        for _ in range(200_000):
            decision = router.route(req())
            if is_blocked(decision):
                break
            served += 1
            ledger.record("bi-reports", "", STRONG_COST if decision.model == "strong-default" else MID_COST)
        spent = ledger.spent(SCOPE_TENANT, "bi-reports")
        assert 120_000.0 <= spent <= 120_000.0 + STRONG_COST   # перерасход — не больше одного запроса
        assert served < 25_000                                  # из 200 000 обслужено около 21 000


@pytest.mark.integration
class TestBudgetIntegration:
    """Нужен запущенный Redis. Запуск: BUDGET_REDIS_URL=redis://localhost:6379/0 pytest -m integration"""

    def test_redis_store_is_atomic(self):
        if not os.environ.get("BUDGET_REDIS_URL"):
            pytest.skip("Requires running Redis — set BUDGET_REDIS_URL")
        pytest.skip("Реализация хранилища на Redis (INCRBYFLOAT) — необязательное расширение задания")
