import itertools
import math
from dataclasses import replace

import pytest

from app.scaling.signals import (
    COMPONENT_QUEUE,
    STATE_NORMAL,
    STATE_REPLICA_DEGRADED,
    STATE_REQUEST_SATURATION,
    STATE_UNKNOWN,
    PoolReport,
    PoolSignals,
    SaturationIndex,
)
from app.scaling.spillover import (
    ACTION_DEGRADE,
    ACTION_LOCAL,
    ACTION_QUEUE,
    ACTION_SPILL,
    CLASS_BATCH,
    CLASS_INTERACTIVE,
    CLASS_STANDARD,
    DATA_CLASSES,
    DATA_INTERNAL,
    DATA_PERSONAL,
    DATA_PUBLIC,
    DATA_RESTRICTED,
    REASON_BUDGET,
    REASON_CLASS_POLICY,
    REASON_DATA_POLICY,
    REASON_LOCAL_ROOM,
    REASON_NOT_SATURATED,
    REASON_SPILL,
    REASON_TENANT_POLICY,
    ClassRule,
    SpillBudget,
    SpillGate,
    SpillPolicy,
    SpillRequest,
    SpillRouter,
    build_arrivals,
    data_block_reason,
    default_day_config,
    default_policy,
    pool_report_from_backlog,
    request_cost_rub,
    simulate_day,
)


def report(t: float, value: float, *, state: str | None = None, replicas: int = 2) -> PoolReport:
    if state is None:
        state = STATE_REQUEST_SATURATION if value >= 1.0 else STATE_NORMAL
    signals = PoolSignals(t_s=t, replicas=replicas)
    index = SaturationIndex(value=value, dominant=COMPONENT_QUEUE, components={COMPONENT_QUEUE: value})
    return PoolReport(t_s=t, state=state, index=index, signals=signals, raw=signals)


def req(cls: str = CLASS_INTERACTIVE, data: str = DATA_INTERNAL, tenant: str = "retail",
        tokens: int = 2000, rid: str = "r1") -> SpillRequest:
    return SpillRequest(rid, tenant, cls, data, tokens)


def hot_router(**policy_kwargs) -> SpillRouter:
    """Роутер с уже включённым переливом."""
    router = SpillRouter(default_policy(**policy_kwargs))
    router.gate.update(report(0.0, 1.5))
    assert router.gate.active
    return router


# ---------------------------------------------------------------- стоимость и политика


@pytest.mark.unit
class TestCostAndPolicy:
    def test_request_cost(self):
        assert request_cost_rub(2000, 1.5) == pytest.approx(3.0)
        assert request_cost_rub(0, 1.5) == 0.0
        assert request_cost_rub(500, 0.0) == 0.0

    def test_request_cost_rejects_negative(self):
        with pytest.raises(ValueError):
            request_cost_rub(-1, 1.5)
        with pytest.raises(ValueError):
            request_cost_rub(100, -0.1)

    def test_default_policy_is_valid(self):
        policy = SpillPolicy()
        assert policy.exit_index < policy.enter_index
        assert DATA_PERSONAL not in policy.spillable_data
        assert DATA_RESTRICTED not in policy.spillable_data

    @pytest.mark.parametrize("kwargs", [
        {"enter_index": 0.0},
        {"enter_index": math.inf},
        {"exit_index": 1.2},                 # выше входа: гистерезис наоборот
        {"exit_index": 0.0},
        {"min_active_s": -1.0},
        {"daily_budget_rub": -10.0},
        {"daily_budget_rub": math.nan},
        {"rub_per_1k_tokens": -1.0},
        {"rules": {}},
        {"spillable_data": frozenset({"public", "persnal"})},   # опечатка в классе данных
    ])
    def test_policy_rejects_invalid(self, kwargs):
        with pytest.raises(ValueError):
            SpillPolicy(**kwargs)

    def test_policy_allows_equal_thresholds(self):
        SpillPolicy(enter_index=1.0, exit_index=1.0, min_active_s=0.0)

    def test_class_rule_validation_is_ready(self):
        with pytest.raises(ValueError):
            ClassRule(priority=0, fallback=ACTION_SPILL)


@pytest.mark.unit
class TestDataBlockReason:
    def test_allowed_data_passes(self):
        policy = default_policy()
        for data in (DATA_PUBLIC, DATA_INTERNAL):
            assert data_block_reason(policy, req(data=data)) is None

    @pytest.mark.parametrize("data", [DATA_PERSONAL, DATA_RESTRICTED])
    def test_regulated_data_is_blocked(self, data):
        assert data_block_reason(default_policy(), req(data=data)) == REASON_DATA_POLICY

    def test_unknown_data_class_is_blocked(self):
        """Белый список: всё, что не названо явно, остаётся внутри периметра."""
        for label in ("", "unclassified", "PUBLIC", "unknown"):
            assert data_block_reason(default_policy(), req(data=label)) == REASON_DATA_POLICY

    def test_tenant_policy(self):
        policy = default_policy()
        assert data_block_reason(policy, req(tenant="bank")) == REASON_TENANT_POLICY
        assert data_block_reason(policy, req(tenant="retail")) is None

    def test_data_reason_comes_first(self):
        assert data_block_reason(default_policy(), req(tenant="bank", data=DATA_PERSONAL)) == REASON_DATA_POLICY

    def test_whitelist_can_be_widened_explicitly(self):
        policy = default_policy(spillable_data=frozenset({DATA_PUBLIC}))
        assert data_block_reason(policy, req(data=DATA_INTERNAL)) == REASON_DATA_POLICY


# ---------------------------------------------------------------- гистерезис


@pytest.mark.unit
class TestGate:
    def test_starts_inactive(self):
        gate = SpillGate(default_policy())
        assert gate.active is False
        assert gate.since_s is None
        assert gate.transitions == []

    def test_enters_at_threshold_inclusive(self):
        gate = SpillGate(default_policy())
        assert gate.update(report(0.0, 0.99)) is False
        assert gate.update(report(10.0, 1.0)) is True
        assert gate.since_s == 10.0
        assert gate.transitions == [(10.0, True)]

    def test_hysteresis_stays_active_between_thresholds(self):
        gate = SpillGate(default_policy(min_active_s=0.0))
        gate.update(report(0.0, 1.3))
        assert gate.update(report(10.0, 0.9)) is True      # ниже входа, выше выхода
        assert gate.update(report(20.0, 0.8)) is True      # ровно exit_index: выход строго ниже
        assert gate.update(report(30.0, 0.79)) is False

    def test_min_active_time_holds_the_gate(self):
        gate = SpillGate(default_policy(min_active_s=120.0))
        gate.update(report(100.0, 1.4))
        assert gate.update(report(150.0, 0.3)) is True      # индекс упал, но прошло только 50 с
        assert gate.update(report(219.0, 0.3)) is True
        assert gate.update(report(220.0, 0.3)) is False     # ровно 120 с: граница включительна
        assert gate.transitions == [(100.0, True), (220.0, False)]

    def test_flapping_signal_without_and_with_hysteresis(self):
        noisy = [0.95, 1.05, 0.97, 1.04, 0.96, 1.06, 0.98, 1.03, 0.95, 1.05, 0.9, 1.02]
        naive = SpillGate(default_policy(exit_index=1.0, min_active_s=0.0))
        robust = SpillGate(default_policy())
        for i, value in enumerate(noisy):
            naive.update(report(i * 15.0, value))
            robust.update(report(i * 15.0, value))
        assert len(naive.transitions) >= 8
        assert robust.transitions == [(15.0, True)]
        assert robust.active is True

    def test_unknown_state_keeps_current_mode(self):
        gate = SpillGate(default_policy(min_active_s=0.0))
        assert gate.update(report(0.0, 0.0, state=STATE_UNKNOWN, replicas=0)) is False
        gate.update(report(10.0, 1.5))
        assert gate.update(report(20.0, 0.0, state=STATE_UNKNOWN, replicas=0)) is True
        assert gate.transitions == [(10.0, True)]

    def test_no_healthy_replicas_means_spill(self):
        """Все реплики больны: локальной ёмкости нет, индекс по пустому пулу равен 0, но перелив нужен."""
        gate = SpillGate(default_policy())
        assert gate.update(report(0.0, 0.0, state=STATE_REPLICA_DEGRADED, replicas=0)) is True

    def test_degraded_replica_in_healthy_pool_is_not_a_reason(self):
        gate = SpillGate(default_policy())
        assert gate.update(report(0.0, 0.2, state=STATE_REPLICA_DEGRADED, replicas=3)) is False

    def test_late_report_is_ignored(self):
        gate = SpillGate(default_policy(min_active_s=0.0))
        gate.update(report(100.0, 1.5))
        gate.update(report(200.0, 1.5))
        assert gate.update(report(150.0, 0.1)) is True      # запоздавший отчёт не выключает перелив
        assert gate.update(report(200.0, 0.1)) is False     # равное время обрабатывается

    def test_active_time(self):
        gate = SpillGate(default_policy(min_active_s=0.0))
        gate.update(report(100.0, 1.5))
        gate.update(report(200.0, 0.1))
        gate.update(report(500.0, 1.5))
        assert gate.active_time_s(300.0) == pytest.approx(100.0)
        assert gate.active_time_s(800.0) == pytest.approx(400.0)


# ---------------------------------------------------------------- бюджет


@pytest.mark.unit
class TestBudget:
    def test_charge_within_limit(self):
        budget = SpillBudget(100.0)
        assert budget.try_charge(10.0, CLASS_STANDARD, 60.0) is True
        assert budget.spent_rub(10.0) == pytest.approx(60.0)
        assert budget.remaining_rub(10.0) == pytest.approx(40.0)

    def test_refusal_does_not_spend(self):
        budget = SpillBudget(100.0)
        budget.try_charge(0.0, CLASS_STANDARD, 90.0)
        assert budget.try_charge(1.0, CLASS_STANDARD, 20.0) is False
        assert budget.spent_rub(1.0) == pytest.approx(90.0)
        assert budget.try_charge(2.0, CLASS_STANDARD, 10.0) is True     # ровно до лимита
        assert budget.remaining_rub(2.0) == 0.0
        assert budget.try_charge(3.0, CLASS_STANDARD, 0.0) is True      # нулевая цена не мешает

    def test_class_share_caps_class_only(self):
        budget = SpillBudget(100.0, {CLASS_STANDARD: 0.3, CLASS_INTERACTIVE: 1.0})
        assert budget.try_charge(0.0, CLASS_STANDARD, 30.0) is True
        assert budget.try_charge(0.0, CLASS_STANDARD, 1.0) is False
        assert budget.remaining_rub(0.0, CLASS_STANDARD) == 0.0
        assert budget.remaining_rub(0.0, CLASS_INTERACTIVE) == pytest.approx(70.0)
        assert budget.try_charge(0.0, CLASS_INTERACTIVE, 70.0) is True
        assert budget.try_charge(0.0, CLASS_INTERACTIVE, 1.0) is False   # общий лимит

    def test_zero_share_blocks_class(self):
        budget = SpillBudget(100.0, {CLASS_BATCH: 0.0})
        assert budget.try_charge(0.0, CLASS_BATCH, 0.5) is False

    def test_class_without_share_uses_total_limit(self):
        budget = SpillBudget(100.0, {CLASS_STANDARD: 0.1})
        assert budget.try_charge(0.0, "unlisted", 100.0) is True

    def test_class_spent_is_tracked_separately(self):
        budget = SpillBudget(100.0)
        budget.try_charge(0.0, CLASS_STANDARD, 10.0)
        budget.try_charge(0.0, CLASS_INTERACTIVE, 25.0)
        assert budget.spent_rub(0.0, CLASS_STANDARD) == pytest.approx(10.0)
        assert budget.spent_rub(0.0, CLASS_INTERACTIVE) == pytest.approx(25.0)
        assert budget.spent_rub(0.0) == pytest.approx(35.0)

    def test_day_rollover_resets_budget(self):
        budget = SpillBudget(100.0, day_s=1000.0)
        assert budget.day_of(999.9) == 0
        assert budget.day_of(1000.0) == 1
        budget.try_charge(999.0, CLASS_STANDARD, 100.0)
        assert budget.try_charge(999.5, CLASS_STANDARD, 1.0) is False
        assert budget.try_charge(1000.0, CLASS_STANDARD, 100.0) is True
        assert budget.spent_rub(500.0) == pytest.approx(100.0)
        assert budget.spent_rub(1500.0) == pytest.approx(100.0)

    def test_invalid_arguments(self):
        with pytest.raises(ValueError):
            SpillBudget(-1.0)
        with pytest.raises(ValueError):
            SpillBudget(10.0, {CLASS_BATCH: 1.5})
        with pytest.raises(ValueError):
            SpillBudget(10.0, day_s=0)
        with pytest.raises(ValueError):
            SpillBudget(10.0).try_charge(0.0, CLASS_BATCH, -1.0)


# ---------------------------------------------------------------- роутер


@pytest.mark.unit
class TestRouter:
    def test_not_saturated_stays_local(self):
        router = SpillRouter(default_policy())
        d = router.decide(req(), report(0.0, 0.4))
        assert (d.action, d.reason, d.cost_rub, d.gate_active) == (ACTION_LOCAL, REASON_NOT_SATURATED, 0.0, False)
        assert d.request_id == "r1"

    def test_local_room_wins_even_when_saturated(self):
        router = hot_router()
        d = router.decide(req(), report(1.0, 2.0), local_has_room=True)
        assert d.action == ACTION_LOCAL
        assert d.reason == REASON_LOCAL_ROOM
        assert router.budget.spent_rub(1.0) == 0.0

    def test_decide_updates_the_gate(self):
        router = SpillRouter(default_policy())
        d = router.decide(req(), report(0.0, 1.2))
        assert d.gate_active is True
        assert router.gate.active is True
        assert d.action == ACTION_SPILL

    def test_spill_charges_budget_and_returns_cost(self):
        router = hot_router(rub_per_1k_tokens=2.0)
        d = router.decide(req(tokens=1500), report(5.0, 1.5))
        assert (d.action, d.reason) == (ACTION_SPILL, REASON_SPILL)
        assert d.cost_rub == pytest.approx(3.0)
        assert router.budget.spent_rub(5.0) == pytest.approx(3.0)
        assert router.budget.spent_rub(5.0, CLASS_INTERACTIVE) == pytest.approx(3.0)

    @pytest.mark.parametrize("data", [DATA_PERSONAL, DATA_RESTRICTED, "unclassified"])
    def test_regulated_data_never_spills(self, data):
        router = hot_router()
        d = router.decide(req(data=data), report(1.0, 3.0))
        assert d.action == ACTION_DEGRADE                   # у interactive запасной вариант — облегчённый режим
        assert d.reason == REASON_DATA_POLICY
        assert d.cost_rub == 0.0
        assert router.budget.spent_rub(1.0) == 0.0

    def test_legal_tenant_data_goes_to_queue(self):
        router = hot_router()
        d = router.decide(req(CLASS_STANDARD, DATA_RESTRICTED, "legal"), report(1.0, 3.0))
        assert (d.action, d.reason) == (ACTION_QUEUE, REASON_DATA_POLICY)

    def test_local_only_tenant(self):
        router = hot_router()
        d = router.decide(req(tenant="bank"), report(1.0, 3.0))
        assert (d.action, d.reason) == (ACTION_DEGRADE, REASON_TENANT_POLICY)

    def test_batch_is_not_spilled(self):
        router = hot_router()
        d = router.decide(req(CLASS_BATCH, DATA_PUBLIC, "marketing"), report(1.0, 3.0))
        assert (d.action, d.reason) == (ACTION_QUEUE, REASON_CLASS_POLICY)
        assert router.budget.spent_rub(1.0) == 0.0

    def test_unknown_class_fails_closed(self):
        router = hot_router()
        d = router.decide(req("cron", DATA_PUBLIC), report(1.0, 3.0))
        assert (d.action, d.reason) == (ACTION_QUEUE, REASON_CLASS_POLICY)

    def test_data_policy_has_precedence_over_class_policy(self):
        router = hot_router()
        d = router.decide(req(CLASS_BATCH, DATA_RESTRICTED, "legal"), report(1.0, 3.0))
        assert d.reason == REASON_DATA_POLICY

    def test_budget_exhaustion_uses_class_fallback(self):
        router = hot_router(daily_budget_rub=5.0, rub_per_1k_tokens=1.0)
        first = router.decide(req(CLASS_STANDARD, tokens=3000, rid="a"), report(1.0, 2.0))
        assert first.action == ACTION_SPILL                 # 3 руб из доли standard (0,6 × 5 = 3)
        second = router.decide(req(CLASS_STANDARD, tokens=1000, rid="b"), report(2.0, 2.0))
        assert (second.action, second.reason) == (ACTION_QUEUE, REASON_BUDGET)
        third = router.decide(req(CLASS_INTERACTIVE, tokens=1500, rid="c"), report(3.0, 2.0))
        assert third.action == ACTION_SPILL                 # у interactive своя доля, бюджет ещё есть
        fourth = router.decide(req(CLASS_INTERACTIVE, tokens=1500, rid="d"), report(4.0, 2.0))
        assert (fourth.action, fourth.reason) == (ACTION_DEGRADE, REASON_BUDGET)
        assert router.budget.spent_rub(4.0) == pytest.approx(4.5)

    def test_zero_budget_never_spills(self):
        router = hot_router(daily_budget_rub=0.0)
        d = router.decide(req(), report(1.0, 3.0))
        assert d.reason == REASON_BUDGET

    def test_next_day_budget_is_fresh(self):
        router = hot_router(daily_budget_rub=3.0, rub_per_1k_tokens=1.0)
        assert router.decide(req(tokens=3000, rid="a"), report(10.0, 2.0)).action == ACTION_SPILL
        assert router.decide(req(tokens=1000, rid="b"), report(20.0, 2.0)).reason == REASON_BUDGET
        assert router.decide(req(tokens=3000, rid="c"), report(86400.0 + 10.0, 2.0)).action == ACTION_SPILL

    def test_zero_violations_over_all_combinations(self):
        """Перебор: ни при каких сочетаниях тенанта, класса и данных запрещённое не уходит в облако."""
        tenants = ("retail", "bank", "legal", "staff", "marketing", "newcomer")
        classes = (CLASS_INTERACTIVE, CLASS_STANDARD, CLASS_BATCH, "cron")
        datas = (*DATA_CLASSES, "", "unclassified")
        router = hot_router(daily_budget_rub=1e9)
        spilled = 0
        for i, (tenant, cls, data) in enumerate(itertools.product(tenants, classes, datas)):
            d = router.decide(req(cls, data, tenant, rid=f"x{i}"), report(1.0, 5.0))
            if d.action == ACTION_SPILL:
                spilled += 1
                assert data in (DATA_PUBLIC, DATA_INTERNAL), (tenant, cls, data)
                assert tenant != "bank"
                assert cls in (CLASS_INTERACTIVE, CLASS_STANDARD)
            else:
                assert d.cost_rub == 0.0
        assert spilled > 0


# ---------------------------------------------------------------- симуляция дня


class RecordingRouter(SpillRouter):
    def __init__(self, policy):
        super().__init__(policy)
        self.spilled: list = []
        self.decisions = 0

    def decide(self, request, report, *, local_has_room=False):
        d = super().decide(request, report, local_has_room=local_has_room)
        self.decisions += 1
        if d.action == ACTION_SPILL:
            self.spilled.append((request, d))
        return d


FORBIDDEN_DATA = {DATA_PERSONAL, DATA_RESTRICTED}
FORBIDDEN_TENANTS = {"bank"}


def count_violations(spilled) -> int:
    return sum(1 for r, _ in spilled if r.data_class in FORBIDDEN_DATA or r.tenant in FORBIDDEN_TENANTS)


def no_spill_policy():
    base = default_policy()
    return default_policy(rules={name: replace(rule, spill=False) for name, rule in base.rules.items()})


@pytest.fixture(scope="module")
def cfg():
    return default_day_config()


@pytest.fixture(scope="module")
def main_run(cfg):
    router = RecordingRouter(default_policy())
    return simulate_day(cfg, router.policy, router=router), router


@pytest.fixture(scope="module")
def baseline(cfg):
    return simulate_day(cfg, no_spill_policy())


@pytest.fixture(scope="module")
def naive_run(cfg):
    policy = default_policy(
        spillable_data=frozenset(DATA_CLASSES), local_only_tenants=frozenset(), daily_budget_rub=1e9,
        rules={name: ClassRule(rule.priority, True, rule.fallback, 1.0, rule.slo_wait_s)
               for name, rule in default_policy().rules.items()},
    )
    router = RecordingRouter(policy)
    return simulate_day(cfg, policy, router=router), router


@pytest.mark.unit
class TestSimulationHelpers:
    def test_arrivals_are_deterministic_and_have_peaks(self, cfg):
        a = build_arrivals(cfg)
        b = build_arrivals(cfg)
        assert a == b
        assert len(a) == cfg.steps
        per_hour = cfg.steps // 24
        night = sum(len(x) for x in a[: per_hour * 6])
        peak = sum(len(x) for x in a[per_hour * 9: per_hour * 10])
        assert peak > 3 * night / 6                       # час пика намного плотнее среднего ночного часа

    def test_pool_report_from_backlog(self):
        r = pool_report_from_backlog(30.0, 16, 4, 4.0)
        assert r.signals.waiting_per_replica == pytest.approx(4.0)
        assert r.index.value == pytest.approx(1.0)
        assert r.saturated is True
        assert pool_report_from_backlog(30.0, 0, 4, 4.0).saturated is False


@pytest.mark.unit
class TestSimulateDay:
    def test_all_requests_are_accounted(self, cfg, main_run):
        report_, _ = main_run
        assert report_.total == sum(len(x) for x in build_arrivals(cfg))
        assert report_.total == report_.served_local + report_.spilled + report_.degraded + report_.final_backlog
        assert sum(s.total for s in report_.by_class.values()) == report_.total
        assert sum(s.spilled for s in report_.by_class.values()) == report_.spilled
        assert report_.in_slo <= report_.total

    def test_zero_policy_violations(self, main_run):
        report_, router = main_run
        assert report_.spilled > 0, "перелив должен сработать на пиках"
        assert report_.violations == 0
        assert count_violations(router.spilled) == 0     # независимая проверка по самим запросам

    def test_naive_policy_violates_and_counter_sees_it(self, naive_run):
        report_, router = naive_run
        assert report_.violations > 0
        assert report_.violations == count_violations(router.spilled)

    def test_batch_and_regulated_never_leave(self, main_run):
        report_, router = main_run
        assert report_.by_class[CLASS_BATCH].spilled == 0
        assert all(r.request_class != CLASS_BATCH for r, _ in router.spilled)
        assert all(r.data_class in (DATA_PUBLIC, DATA_INTERNAL) for r, _ in router.spilled)

    def test_spill_only_while_gate_is_active(self, main_run):
        report_, router = main_run
        assert all(d.gate_active for _, d in router.spilled)
        assert 2 <= report_.transitions <= 8
        assert 0 < report_.active_s < 0.5 * default_day_config().duration_s

    def test_cost_is_within_budget_and_consistent(self, main_run):
        report_, router = main_run
        assert 0 < report_.cost_rub <= router.policy.daily_budget_rub + 1e-6
        assert report_.cost_rub == pytest.approx(sum(d.cost_rub for _, d in router.spilled))
        assert report_.cost_rub == pytest.approx(router.budget.spent_rub(0.0))
        for cls, share in ((CLASS_STANDARD, 0.6), (CLASS_BATCH, 0.0)):
            assert router.budget.spent_rub(0.0, cls) <= share * router.policy.daily_budget_rub + 1e-6

    def test_spillover_improves_slo_over_baseline(self, main_run, baseline):
        report_, _ = main_run
        assert baseline.spilled == 0
        assert baseline.cost_rub == 0.0
        assert report_.in_slo_share > baseline.in_slo_share + 0.01
        assert report_.by_class[CLASS_STANDARD].in_slo_share > baseline.by_class[CLASS_STANDARD].in_slo_share + 0.03

    def test_priority_protects_interactive(self, main_run):
        report_, _ = main_run
        interactive = report_.by_class[CLASS_INTERACTIVE]
        standard = report_.by_class[CLASS_STANDARD]
        assert interactive.in_slo_share >= standard.in_slo_share
        assert interactive.in_slo_share > 0.95

    def test_small_budget_runs_out_and_reports_it(self, cfg):
        router = RecordingRouter(default_policy(daily_budget_rub=150.0))
        report_ = simulate_day(cfg, router.policy, router=router)
        assert report_.cost_rub <= 150.0 + 1e-6
        assert report_.budget_denied > 0
        assert report_.first_budget_denied_s is not None
        assert 0 < report_.first_budget_denied_s < cfg.duration_s
        assert report_.violations == 0
        assert report_.reasons.get(REASON_BUDGET, 0) == report_.budget_denied

    def test_zero_budget_means_no_spill(self, cfg):
        report_ = simulate_day(cfg, default_policy(daily_budget_rub=0.0))
        assert report_.spilled == 0
        assert report_.cost_rub == 0.0
        assert report_.budget_denied > 0

    def test_reasons_cover_policy_blocks(self, main_run):
        report_, _ = main_run
        assert report_.reasons.get(REASON_DATA_POLICY, 0) > 0
        assert report_.reasons.get(REASON_TENANT_POLICY, 0) > 0
        assert report_.reasons.get(REASON_CLASS_POLICY, 0) > 0
        assert report_.reasons.get(REASON_LOCAL_ROOM, 0) > 0
        assert report_.reasons.get(REASON_SPILL, 0) == report_.spilled

    def test_deterministic(self, cfg, main_run):
        again = simulate_day(cfg, default_policy())
        assert again == main_run[0]

    def test_budget_is_per_day_in_multi_day_run(self):
        cfg2 = replace(default_day_config(), duration_s=2 * 86400.0)
        router = RecordingRouter(default_policy(daily_budget_rub=500.0))
        report_ = simulate_day(cfg2, router.policy, router=router)
        day0, day1 = router.budget.spent_rub(0.0), router.budget.spent_rub(86400.0)
        assert 0 < day0 <= 500.0 + 1e-6
        assert 0 < day1 <= 500.0 + 1e-6
        assert report_.cost_rub == pytest.approx(day0 + day1)
        assert report_.violations == 0


@pytest.mark.integration
class TestSpilloverIntegration:
    def test_with_real_cloud_provider(self):
        pytest.skip("Нужен реальный облачный провайдер и живой флот — запускается вручную")
