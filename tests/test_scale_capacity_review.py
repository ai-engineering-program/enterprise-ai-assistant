import math

import pytest

from app.observability.quality_alerts import (
    ROUTE_PAGE,
    ROUTE_TICKET,
    SEVERITY_INFO,
    BurnPolicy,
)
from app.observability.usage import SEVERITY_CRITICAL, SEVERITY_WARNING
from app.scaling.capacity_plan import (
    CapacityPlan,
    ClassPlan,
    PlanCost,
    PlanPolicy,
    ReplicaCapacity,
)
from app.scaling.capacity_review import (
    ACTION_ADD_REPLICAS,
    ACTION_DEFER_BATCH,
    ACTION_ENABLE_SPILLOVER,
    ACTION_PREWARM,
    ACTION_RAISE_QUOTA,
    ACTION_RERUN_LOAD_TEST,
    ACTION_TIGHTEN_ADMISSION,
    CAT_CAPACITY,
    KIND_BURN,
    KIND_THRESHOLD,
    RISK_LOW_HEADROOM,
    RISK_NO_HEADROOM,
    RISK_NO_LOSS_MARGIN,
    RISK_PLAN_GAP,
    RISK_QUOTA_CEILING,
    RISK_SCALE_UP_DEPENDENCY,
    RISK_TEST_BREACH,
    RISK_TEST_SHORT,
    RUNBOOK_BACKLOG,
    RUNBOOK_SURGE,
    SIGNAL_INDEX,
    SIGNAL_KV,
    SIGNAL_SATURATED,
    SIGNAL_WAITING,
    SIGNAL_WARMING_AGE,
    VERDICT_CONDITIONAL,
    VERDICT_GO,
    VERDICT_NO_GO,
    AlertRule,
    PoolConfig,
    PoolForecast,
    ReviewPolicy,
    assess_pool,
    build_alert_rules,
    build_review,
    capacity_headroom,
    effective_replicas,
    evaluate_saturation_burn,
    evaluate_threshold_rule,
    exhaustion_eta_s,
    headroom_after_loss,
    load_test_risks,
    pool_risks,
    recommend_actions,
    render_review,
    replicas_for_headroom,
    replicas_for_loss_margin,
    replicas_lost,
    saturation_burn_rate,
    proven_rps,
    to_alert,
)
from app.scaling.load_test import Breach, GroupStats, LoadReport, LoadStepReport
from app.scaling.signals import SignalThresholds

# ----------------------------------------------------------------------------------------------
# Вспомогательные построители входных структур (без вызова заданий других уроков)
# ----------------------------------------------------------------------------------------------


def class_plan(name: str, goodput: float, replicas: int) -> ClassPlan:
    cost = PlanCost(gpus=replicas, gpu_hours_month=0.0, cost_rub_month=0.0, requests_month=0.0, cost_per_1000_rub=None)
    capacity = ReplicaCapacity(
        operating_concurrency=16,
        bench_goodput_rps=goodput,
        work_ratio=1.0,
        compute_goodput_rps=goodput,
        kv_max_sequences=32,
        kv_factor=1.0,
        goodput_rps=goodput,
        limited_by="compute",
    )
    return ClassPlan(
        name=name, peak_rps=0.0, capacity=capacity, base_replicas=0, replicas=replicas, gpus=replicas,
        headroom=None, headroom_after_loss=None, cost=cost,
    )


def capacity_plan(*items: ClassPlan) -> CapacityPlan:
    cost = PlanCost(gpus=0, gpu_hours_month=0.0, cost_rub_month=0.0, requests_month=0.0, cost_per_1000_rub=None)
    return CapacityPlan(
        operating_concurrency=16,
        classes=tuple(items),
        total_replicas=sum(i.replicas for i in items),
        total_gpus=sum(i.gpus for i in items),
        cost=cost,
        policy=PlanPolicy(),
    )


def stats(good_share: float = 1.0) -> GroupStats:
    return GroupStats(requests=100, ok=100, good=int(100 * good_share), p50_s=1.0, p95_s=2.0, p99_s=3.0,
                      good_share=good_share, error_share=0.0)


def load_report(rates: list[float], step_s: float = 60.0) -> LoadReport:
    steps = tuple(
        LoadStepReport(index=i, start_s=i * step_s, duration_s=step_s, planned_rps=r, offered_rps=r,
                       goodput_rps=r, total=stats(), by_class={})
        for i, r in enumerate(rates)
    )
    return LoadReport(steps=steps, total=stats(), by_class={}, duration_s=step_s * len(rates))


def breach(class_name: str, step: int, planned: float, sustainable: float | None) -> Breach:
    return Breach(step=step, planned_rps=planned, class_name=class_name, good_share=0.8, p95_s=9.0,
                  sustainable_rps=sustainable)


def codes(items) -> list[str]:
    return [i.code for i in items]


def pool_set(chat=(6, 10), rag=(6, 8), batch=(6, 8)) -> list[PoolConfig]:
    return [
        PoolConfig("chat", replicas=chat[0], max_replicas=chat[1], cold_start_s=330, spill_available=True,
                   replica_hour_rub=300.0),
        PoolConfig("rag", replicas=rag[0], max_replicas=rag[1], cold_start_s=330, replica_hour_rub=300.0),
        PoolConfig("batch", replicas=batch[0], max_replicas=batch[1], cold_start_s=330, interactive=False,
                   replica_hour_rub=300.0),
    ]


FORECASTS = [
    PoolForecast("chat", 18.0, (4, 6, 9, 6)),
    PoolForecast("rag", 6.0),
    PoolForecast("batch", 2.0),
]


def plan(chat=11, rag=7, batch=6) -> CapacityPlan:
    return capacity_plan(class_plan("chat", 2.5, chat), class_plan("rag", 1.1, rag), class_plan("batch", 0.5, batch))


# ----------------------------------------------------------------------------------------------
# Задание 1, часть A: арифметика запаса
# ----------------------------------------------------------------------------------------------


@pytest.mark.unit
class TestHeadroomMath:
    def test_replicas_lost(self):
        assert replicas_lost(0, 1) == 0
        assert replicas_lost(8, 1) == 1
        assert replicas_lost(9, 3) == 3
        assert replicas_lost(10, 3) == 4          # потеря самой крупной зоны: ceil(10/3)
        with pytest.raises(ValueError):
            replicas_lost(-1, 1)
        with pytest.raises(ValueError):
            replicas_lost(5, 0)

    def test_capacity_headroom(self):
        assert capacity_headroom(9, 2.5, 18.0) == pytest.approx(0.25)
        assert capacity_headroom(6, 2.5, 18.0) == pytest.approx(-1 / 6)
        assert capacity_headroom(0, 2.5, 18.0) == pytest.approx(-1.0)
        assert capacity_headroom(5, 1.0, 0.0) is None
        with pytest.raises(ValueError):
            capacity_headroom(-1, 1.0, 1.0)
        with pytest.raises(ValueError):
            capacity_headroom(1, -1.0, 1.0)
        with pytest.raises(ValueError):
            capacity_headroom(1, 1.0, -1.0)

    def test_headroom_uses_full_goodput_not_utilization(self):
        # 10 реплик по 1 rps при пике 10 rps: запас ровно ноль, а не -30%
        assert capacity_headroom(10, 1.0, 10.0) == pytest.approx(0.0)

    def test_headroom_after_loss(self):
        assert headroom_after_loss(9, 1, 2.5, 18.0) == pytest.approx(8 * 2.5 / 18 - 1)
        # две зоны: из 10 реплик теряем 5
        assert headroom_after_loss(10, 2, 2.0, 10.0) == pytest.approx(0.0)
        assert headroom_after_loss(1, 1, 2.0, 1.0) == pytest.approx(-1.0)
        assert headroom_after_loss(5, 1, 1.0, 0.0) is None

    def test_effective_replicas(self):
        pool = PoolConfig("chat", replicas=6, max_replicas=10, cold_start_s=300)
        assert effective_replicas(pool, 0) == 6      # расписания нет: то, что установлено
        assert effective_replicas(pool, 9) == 9      # расписание поднимает выше установленного
        assert effective_replicas(pool, 14) == 10    # но не выше потолка
        assert effective_replicas(pool, 3) == 6      # и не опускает ниже установленного
        with pytest.raises(ValueError):
            effective_replicas(pool, -1)

    def test_replicas_for_headroom(self):
        assert replicas_for_headroom(18.0, 2.5, 0.2) == 9
        assert replicas_for_headroom(6.0, 1.1, 0.2) == 7
        assert replicas_for_headroom(0.0, 2.5, 0.2) == 0
        assert replicas_for_headroom(2.1, 0.7, 0.0) == 3      # шум float не даёт лишнюю реплику
        with pytest.raises(ValueError):
            replicas_for_headroom(5.0, 0.0, 0.2)
        with pytest.raises(ValueError):
            replicas_for_headroom(-1.0, 1.0, 0.2)
        with pytest.raises(ValueError):
            replicas_for_headroom(1.0, 1.0, -0.1)

    def test_replicas_for_loss_margin(self):
        assert replicas_for_loss_margin(6.0, 1.1, 1, 0.0) == 7
        assert replicas_for_loss_margin(10.0, 2.0, 2, 0.0) == 10        # 5 уцелевших * 2.0 = 10 rps
        assert replicas_for_loss_margin(10.0, 2.0, 2, 0.2) == 12        # 6 * 2.0 = 12 rps
        assert replicas_for_loss_margin(0.0, 1.0, 3) == 0
        with pytest.raises(ValueError):
            replicas_for_loss_margin(1.0, 0.0, 1)
        with pytest.raises(ValueError):
            replicas_for_loss_margin(100.0, 1.0, 1, limit=10)

    def test_loss_margin_result_is_minimal(self):
        for zones in (1, 2, 3):
            n = replicas_for_loss_margin(14.0, 1.7, zones, 0.1)
            assert headroom_after_loss(n, zones, 1.7, 14.0) >= 0.1 - 1e-9
            assert headroom_after_loss(n - 1, zones, 1.7, 14.0) < 0.1 - 1e-9


# ----------------------------------------------------------------------------------------------
# Задание 1, часть B: тест, оценка пула, риски
# ----------------------------------------------------------------------------------------------


@pytest.mark.unit
class TestProvenRps:
    def test_minimum_sustainable_among_breaches(self):
        report = load_report([10, 20, 30, 40])
        found = {"chat": breach("chat", 2, 30, 20.0), "rag": breach("rag", 3, 40, 30.0), "batch": None}
        assert proven_rps(report, found) == 20.0

    def test_first_step_breach_gives_zero(self):
        found = {"chat": breach("chat", 0, 10, None), "rag": breach("rag", 2, 30, 20.0)}
        assert proven_rps(load_report([10, 20, 30]), found) == 0.0

    def test_no_breach_uses_max_planned_rate(self):
        assert proven_rps(load_report([10, 20, 40, 30]), {"chat": None}) == 40.0
        assert proven_rps(load_report([10, 20]), None) == 20.0

    def test_nothing_known(self):
        assert proven_rps(None, None) is None
        assert proven_rps(None, {"chat": None}) is None
        assert proven_rps(load_report([]), {}) is None

    def test_breach_without_report(self):
        assert proven_rps(None, {"chat": breach("chat", 1, 20, 10.0)}) == 10.0


@pytest.mark.unit
class TestAssessPool:
    def test_chat_review(self):
        pool = pool_set()[0]
        review = assess_pool(pool, FORECASTS[0], class_plan("chat", 2.5, 11))
        assert review.name == "chat"
        assert review.goodput_rps == 2.5
        assert review.planned_replicas == 11
        assert review.installed_replicas == 6
        assert review.scheduled_peak_replicas == 9
        assert review.peak_replicas == 9
        assert review.capacity_rps == pytest.approx(22.5)
        assert review.headroom == pytest.approx(0.25)
        assert review.headroom_after_loss == pytest.approx(8 * 2.5 / 18 - 1)
        assert review.installed_headroom == pytest.approx(6 * 2.5 / 18 - 1)
        assert review.cost_rub_per_hour == pytest.approx(9 * 300.0)

    def test_without_schedule_capacity_is_installed(self):
        pool = pool_set()[1]
        review = assess_pool(pool, FORECASTS[1], class_plan("rag", 1.1, 7))
        assert review.scheduled_peak_replicas == 0
        assert review.peak_replicas == 6
        assert review.headroom == pytest.approx(6 * 1.1 / 6 - 1)

    def test_zones_change_loss_headroom(self):
        pool = PoolConfig("chat", replicas=10, max_replicas=10, cold_start_s=300, zones=2)
        review = assess_pool(pool, PoolForecast("chat", 10.0), class_plan("chat", 2.0, 10))
        assert review.headroom == pytest.approx(1.0)
        assert review.headroom_after_loss == pytest.approx(0.0)

    def test_zero_peak_has_no_headroom(self):
        pool = PoolConfig("batch", replicas=2, max_replicas=4, cold_start_s=300)
        review = assess_pool(pool, PoolForecast("batch", 0.0), class_plan("batch", 1.0, 2))
        assert review.headroom is None and review.headroom_after_loss is None and review.installed_headroom is None

    def test_name_mismatch(self):
        with pytest.raises(ValueError):
            assess_pool(pool_set()[0], FORECASTS[1], class_plan("chat", 2.5, 11))
        with pytest.raises(ValueError):
            assess_pool(pool_set()[0], FORECASTS[0], class_plan("rag", 2.5, 11))


def review_of(pool: PoolConfig, forecast: PoolForecast, goodput: float, planned: int):
    return assess_pool(pool, forecast, class_plan(pool.name, goodput, planned))


@pytest.mark.unit
class TestPoolRisks:
    policy = ReviewPolicy()

    def risks(self, pool, forecast, goodput, planned):
        review = review_of(pool, forecast, goodput, planned)
        return pool_risks(review, pool, self.policy)

    def test_healthy_pool_has_no_risks(self):
        pool = PoolConfig("chat", replicas=11, max_replicas=12, cold_start_s=300)
        assert self.risks(pool, PoolForecast("chat", 18.0), 2.5, 11) == []

    def test_chat_scale_up_and_plan_gap_in_order(self):
        found = self.risks(pool_set()[0], FORECASTS[0], 2.5, 11)
        assert codes(found) == [RISK_SCALE_UP_DEPENDENCY, RISK_PLAN_GAP]
        assert all(r.severity == SEVERITY_WARNING and r.pool == "chat" and r.detail for r in found)
        assert found[0].value == 330
        assert found[1].value == 2

    def test_rag_low_headroom_and_loss_margin(self):
        found = self.risks(pool_set()[1], FORECASTS[1], 1.1, 7)
        assert codes(found) == [RISK_LOW_HEADROOM, RISK_NO_LOSS_MARGIN, RISK_PLAN_GAP]
        assert found[0].value == pytest.approx(0.1)
        assert found[1].value == pytest.approx(5 * 1.1 / 6 - 1)

    def test_no_headroom_is_critical_and_hides_loss_margin(self):
        pool = PoolConfig("chat", replicas=4, max_replicas=4, cold_start_s=300)
        found = self.risks(pool, PoolForecast("chat", 10.0), 2.0, 5)
        assert codes(found) == [RISK_NO_HEADROOM, RISK_PLAN_GAP]
        assert found[0].severity == SEVERITY_CRITICAL
        assert found[0].value == pytest.approx(-0.2)

    def test_quota_ceiling_comes_first(self):
        pool = PoolConfig("chat", replicas=4, max_replicas=6, cold_start_s=300)
        found = self.risks(pool, PoolForecast("chat", 10.0, (4, 8)), 1.0, 12)
        assert codes(found) == [RISK_QUOTA_CEILING, RISK_NO_HEADROOM, RISK_SCALE_UP_DEPENDENCY, RISK_PLAN_GAP]
        assert found[0].severity == SEVERITY_CRITICAL and found[0].value == 8

    def test_headroom_exactly_at_policy_is_ok(self):
        # 6 реплик по 1,2 rps при пике 6 rps: запас ровно 20% (с шумом float)
        pool = PoolConfig("rag", replicas=6, max_replicas=6, cold_start_s=300)
        found = self.risks(pool, PoolForecast("rag", 6.0), 1.2, 6)
        assert RISK_LOW_HEADROOM not in codes(found)

    def test_scale_up_dependency_needs_scale_up(self):
        # установленных мало, но расписания нет: это не «зависимость от масштабирования», а нехватка (NO_HEADROOM)
        pool = PoolConfig("chat", replicas=4, max_replicas=8, cold_start_s=300)
        found = self.risks(pool, PoolForecast("chat", 10.0), 2.0, 4)
        assert RISK_SCALE_UP_DEPENDENCY not in codes(found)
        assert RISK_NO_HEADROOM in codes(found)

    def test_policy_changes_thresholds(self):
        pool = PoolConfig("chat", replicas=9, max_replicas=9, cold_start_s=300)
        review = review_of(pool, PoolForecast("chat", 18.0), 2.5, 9)      # запас 25%
        strict = ReviewPolicy(min_headroom=0.3, min_headroom_after_loss=0.2)
        assert codes(pool_risks(review, pool, strict)) == [RISK_LOW_HEADROOM, RISK_NO_LOSS_MARGIN]
        assert pool_risks(review, pool, ReviewPolicy(min_headroom=0.2, min_headroom_after_loss=0.0)) == []


@pytest.mark.unit
class TestLoadTestRisks:
    policy = ReviewPolicy()

    def test_no_test_is_critical(self):
        found = load_test_risks(26.0, None, None, self.policy)
        assert codes(found) == [RISK_TEST_SHORT]
        assert found[0].severity == SEVERITY_CRITICAL and found[0].pool == ""

    def test_breach_below_peak_is_critical_and_points_at_weakest_class(self):
        found = load_test_risks(26.0, 20.0, {"chat": breach("chat", 2, 30, 20.0), "rag": breach("rag", 3, 40, 30.0)},
                                self.policy)
        assert codes(found) == [RISK_TEST_BREACH]
        assert found[0].severity == SEVERITY_CRITICAL and found[0].pool == "chat" and found[0].value == 20.0

    def test_breach_between_peak_and_margin_is_warning(self):
        found = load_test_risks(26.0, 30.0, {"rag": breach("rag", 3, 40, 30.0)}, self.policy)
        assert [(r.code, r.severity, r.pool) for r in found] == [(RISK_TEST_BREACH, SEVERITY_WARNING, "rag")]

    def test_breach_far_above_peak_is_fine(self):
        assert load_test_risks(26.0, 40.0, {"rag": breach("rag", 5, 50, 40.0)}, self.policy) == []

    def test_breach_ties_broken_by_name(self):
        found = load_test_risks(
            26.0, 10.0, {"rag": breach("rag", 1, 20, 10.0), "chat": breach("chat", 1, 20, 10.0)}, self.policy)
        assert found[0].pool == "chat"

    def test_first_step_breach_has_zero_sustainable(self):
        found = load_test_risks(26.0, 0.0, {"chat": breach("chat", 0, 10, None)}, self.policy)
        assert found[0].severity == SEVERITY_CRITICAL and found[0].pool == "chat"

    def test_short_test_is_warning(self):
        found = load_test_risks(26.0, 30.0, {"chat": None}, self.policy)
        assert [(r.code, r.severity, r.pool) for r in found] == [(RISK_TEST_SHORT, SEVERITY_WARNING, "")]

    def test_long_enough_test_is_fine(self):
        assert load_test_risks(26.0, 32.5, {}, self.policy) == []         # ровно 26 * 1.25
        assert load_test_risks(26.0, 40.0, None, self.policy) == []

    def test_zero_peak(self):
        assert load_test_risks(0.0, None, None, self.policy) == []


# ----------------------------------------------------------------------------------------------
# Задание 1, часть C: рекомендации и сборка отчёта
# ----------------------------------------------------------------------------------------------


@pytest.mark.unit
class TestRecommendActions:
    def test_scenario_actions_are_ordered_by_priority(self):
        review = build_review(plan(), FORECASTS, pool_set(), load_report=load_report([10, 20, 30, 40]),
                              breaches={"chat": breach("chat", 2, 30, 20.0), "rag": None, "batch": None})
        got = [(a.code, a.pool, a.priority, a.amount) for a in review.actions]
        assert got == [
            (ACTION_RERUN_LOAD_TEST, "chat", 1, None),
            (ACTION_RAISE_QUOTA, "chat", 2, 1),
            (ACTION_ADD_REPLICAS, "chat", 2, 1),
            (ACTION_PREWARM, "chat", 2, 3),
            (ACTION_ADD_REPLICAS, "rag", 2, 1),
        ]
        assert all(a.detail for a in review.actions)

    def test_test_risk_does_not_make_pool_actions_urgent(self):
        review = build_review(plan(), FORECASTS, pool_set(), load_report=load_report([10, 20, 30, 40]),
                              breaches={"chat": breach("chat", 2, 30, 20.0)})
        chat_actions = [a for a in review.actions if a.pool == "chat" and a.code != ACTION_RERUN_LOAD_TEST]
        assert chat_actions and all(a.priority == 2 for a in chat_actions)

    def test_add_replicas_within_ceiling_needs_no_quota(self):
        pools = pool_set(chat=(6, 12))
        review = build_review(plan(chat=11), FORECASTS, pools, load_report=load_report([40]), breaches={})
        got = [(a.code, a.pool, a.amount) for a in review.actions]
        assert (ACTION_ADD_REPLICAS, "chat", 2) in got               # 9 -> 11 по плану
        assert not any(a.code == ACTION_RAISE_QUOTA and a.pool == "chat" for a in review.actions)

    def test_target_is_maximum_of_all_needs(self):
        pool = PoolConfig("rag", replicas=6, max_replicas=20, cold_start_s=300)
        review = build_review(capacity_plan(class_plan("rag", 1.1, 9)), [PoolForecast("rag", 6.0)], [pool],
                              load_report=load_report([40]), breaches={})
        add = [a for a in review.actions if a.code == ACTION_ADD_REPLICAS]
        assert [a.amount for a in add] == [3]                         # цель 9 из плана: 6 -> 9

    def test_critical_pool_gets_priority_one_and_knobs(self):
        pool = PoolConfig("chat", replicas=4, max_replicas=6, cold_start_s=300, spill_available=True)
        batch = PoolConfig("batch", replicas=2, max_replicas=2, cold_start_s=300, interactive=False)
        review = build_review(
            capacity_plan(class_plan("chat", 1.0, 12), class_plan("batch", 1.0, 2)),
            [PoolForecast("chat", 10.0, (4, 8)), PoolForecast("batch", 1.0)], [pool, batch],
            load_report=load_report([50]), breaches={})
        got = [(a.code, a.pool, a.priority, a.amount) for a in review.actions]
        assert got == [
            (ACTION_RAISE_QUOTA, "chat", 1, 6),          # цель 12 (запас 20% и план), потолок 6
            (ACTION_ENABLE_SPILLOVER, "chat", 1, None),
            (ACTION_DEFER_BATCH, "batch", 1, None),
            (ACTION_PREWARM, "chat", 2, 2),
        ]

    def test_without_spillover_admission_is_tightened(self):
        pool = PoolConfig("chat", replicas=4, max_replicas=6, cold_start_s=300, spill_available=False)
        review = build_review(capacity_plan(class_plan("chat", 1.0, 12)), [PoolForecast("chat", 10.0, (4, 8))], [pool],
                              load_report=load_report([50]), breaches={})
        got = codes(review.actions)
        assert ACTION_TIGHTEN_ADMISSION in got and ACTION_ENABLE_SPILLOVER not in got
        assert ACTION_DEFER_BATCH not in got                          # откладывать нечего

    def test_batch_pool_short_does_not_defer_batch(self):
        pool = PoolConfig("batch", replicas=1, max_replicas=1, cold_start_s=300, interactive=False)
        review = build_review(capacity_plan(class_plan("batch", 1.0, 1)), [PoolForecast("batch", 3.0)], [pool],
                              load_report=load_report([50]), breaches={})
        assert ACTION_TIGHTEN_ADMISSION in codes(review.actions)
        assert ACTION_DEFER_BATCH not in codes(review.actions)

    def test_loss_margin_with_spillover_is_priority_two(self):
        pool = PoolConfig("chat", replicas=5, max_replicas=5, cold_start_s=300, spill_available=True)
        review = build_review(capacity_plan(class_plan("chat", 2.0, 5)), [PoolForecast("chat", 8.0)], [pool],
                              load_report=load_report([50]), breaches={})
        # 5 * 2,0 = 10 rps при пике 8 (запас 25%), после потери реплики 8 rps: ровно пик, риска нет
        assert review.risks == ()
        pool2 = PoolConfig("chat", replicas=5, max_replicas=5, cold_start_s=300, spill_available=True)
        review2 = build_review(capacity_plan(class_plan("chat", 2.0, 5)), [PoolForecast("chat", 9.0)], [pool2],
                               load_report=load_report([50]), breaches={})
        assert RISK_NO_LOSS_MARGIN in codes(review2.risks)
        got = [(a.code, a.priority) for a in review2.actions]
        assert (ACTION_RAISE_QUOTA, 2) in got
        assert (ACTION_ENABLE_SPILLOVER, 2) in got

    def test_breach_warning_is_priority_three(self):
        pools = pool_set(chat=(11, 12), rag=(7, 8))
        review = build_review(plan(), FORECASTS, pools, load_report=load_report([10, 20, 30]), breaches={"chat": None})
        assert [(a.code, a.pool, a.priority) for a in review.actions] == [(ACTION_RERUN_LOAD_TEST, "", 3)]

    def test_no_risks_no_actions(self):
        assert recommend_actions([], [], [], ReviewPolicy()) == []


@pytest.mark.unit
class TestBuildReview:
    def healthy(self):
        pools = pool_set(chat=(11, 12), rag=(7, 8), batch=(6, 8))
        return build_review(plan(), FORECASTS, pools, load_report=load_report([10, 20, 30, 40]), breaches={})

    def test_healthy_fleet_goes(self):
        review = self.healthy()
        assert review.verdict == VERDICT_GO
        assert review.risks == () and review.actions == ()
        assert review.total_peak_rps == pytest.approx(26.0)
        assert review.tested_rps == 40.0
        assert review.test_headroom == pytest.approx(40.0 / 26.0 - 1)
        assert review.cost_rub_per_hour == pytest.approx((11 + 7 + 6) * 300.0)
        assert [p.name for p in review.pools] == ["chat", "rag", "batch"]

    def test_scenario_before_fixes_is_no_go(self):
        review = build_review(plan(), FORECASTS, pool_set(), load_report=load_report([10, 20, 30, 40]),
                              breaches={"chat": breach("chat", 2, 30, 20.0)})
        assert review.verdict == VERDICT_NO_GO
        assert codes(review.risks) == [
            RISK_SCALE_UP_DEPENDENCY, RISK_PLAN_GAP,                       # chat
            RISK_LOW_HEADROOM, RISK_NO_LOSS_MARGIN, RISK_PLAN_GAP,         # rag
            RISK_TEST_BREACH,                                              # флот
        ]
        assert review.risks_for("chat")[0].code == RISK_SCALE_UP_DEPENDENCY
        assert review.risks_for("batch") == ()
        assert review.has(RISK_TEST_BREACH) and review.has(RISK_PLAN_GAP, "rag") and not review.has(RISK_PLAN_GAP, "batch")
        assert review.tested_rps == 20.0
        assert review.test_headroom == pytest.approx(20.0 / 26.0 - 1)
        assert review.pool("rag").headroom == pytest.approx(0.1)

    def test_only_warnings_give_conditional(self):
        pools = pool_set(chat=(11, 12), rag=(6, 8))
        review = build_review(plan(), FORECASTS, pools, load_report=load_report([10, 20, 30, 40]), breaches={})
        assert review.verdict == VERDICT_CONDITIONAL
        assert all(r.severity == SEVERITY_WARNING for r in review.risks)

    def test_missing_load_test_is_no_go(self):
        pools = pool_set(chat=(11, 12), rag=(7, 8))
        review = build_review(plan(), FORECASTS, pools)
        assert review.verdict == VERDICT_NO_GO
        assert review.tested_rps is None and review.test_headroom is None
        assert codes(review.risks) == [RISK_TEST_SHORT]
        assert [a.code for a in review.actions] == [ACTION_RERUN_LOAD_TEST]

    def test_custom_policy(self):
        pools = pool_set(chat=(11, 12), rag=(7, 8))
        policy = ReviewPolicy(min_headroom=0.6)
        review = build_review(plan(), FORECASTS, pools, load_report=load_report([40]), breaches={}, policy=policy)
        assert RISK_LOW_HEADROOM in codes(review.risks)

    def test_validation(self):
        with pytest.raises(ValueError):
            build_review(plan(), FORECASTS, [])
        with pytest.raises(ValueError):                       # дубликат имени пула
            build_review(plan(), FORECASTS, pool_set()[:1] * 2)
        with pytest.raises(ValueError):                       # нет прогноза для пула
            build_review(plan(), FORECASTS[:2], pool_set())
        with pytest.raises(ValueError):                       # прогноз для лишнего пула
            build_review(plan(), FORECASTS, pool_set()[:2])
        with pytest.raises(ValueError):                       # пула нет в плане ёмкости
            build_review(capacity_plan(class_plan("chat", 2.5, 11), class_plan("rag", 1.1, 7)),
                         FORECASTS, pool_set())

    def test_render_review(self):
        review = build_review(plan(), FORECASTS, pool_set(), load_report=load_report([10, 20, 30, 40]),
                              breaches={"chat": breach("chat", 2, 30, 20.0)})
        text = render_review(review)
        assert text.startswith("Capacity review: NO_GO")
        for needle in ("chat", "rag", "batch", RISK_TEST_BREACH, ACTION_PREWARM):
            assert needle in text


# ----------------------------------------------------------------------------------------------
# Задание 2: прогноз исчерпания и алерты на насыщение
# ----------------------------------------------------------------------------------------------


@pytest.mark.unit
class TestExhaustion:
    def test_linear_growth(self):
        assert exhaustion_eta_s(22.5, 12.5, 0.05) == pytest.approx(200.0)

    def test_already_exhausted(self):
        assert exhaustion_eta_s(10.0, 10.0, 0.0) == 0.0
        assert exhaustion_eta_s(10.0, 12.0, 1.0) == 0.0

    def test_no_growth(self):
        assert exhaustion_eta_s(10.0, 5.0, 0.0) is None
        assert exhaustion_eta_s(10.0, 5.0, -0.1) is None

    def test_validation(self):
        with pytest.raises(ValueError):
            exhaustion_eta_s(-1.0, 1.0, 1.0)
        with pytest.raises(ValueError):
            exhaustion_eta_s(1.0, -1.0, 1.0)


@pytest.mark.unit
class TestBuildAlertRules:
    def rules(self, **kwargs):
        return build_alert_rules(pool_set(), **kwargs)

    def test_names_and_order(self):
        rules = self.rules()
        assert len(rules) == 21                                         # 3 пула * (5 пороговых + 2 burn)
        assert [r.name for r in rules[:7]] == [
            "chat/saturation_early", "chat/saturation", "chat/queue_growth", "chat/kv_cache",
            "chat/warming_stuck", "chat/saturation_burn/fast", "chat/saturation_burn/slow",
        ]
        assert [r.pool for r in rules] == ["chat"] * 7 + ["rag"] * 7 + ["batch"] * 7
        assert len({r.name for r in rules}) == len(rules)

    def test_threshold_rules_follow_signals(self):
        by_name = {r.name: r for r in self.rules()}
        early = by_name["chat/saturation_early"]
        assert (early.kind, early.signal, early.threshold, early.for_s) == (KIND_THRESHOLD, SIGNAL_INDEX, 0.8, 120.0)
        assert early.severity == SEVERITY_WARNING and early.route == ROUTE_TICKET
        sat = by_name["chat/saturation"]
        assert (sat.signal, sat.threshold, sat.for_s) == (SIGNAL_INDEX, 1.0, 60.0)
        assert sat.severity == SEVERITY_CRITICAL and sat.route == ROUTE_PAGE
        queue = by_name["chat/queue_growth"]
        assert (queue.signal, queue.threshold, queue.for_s) == (SIGNAL_WAITING, 2.0, 120.0)
        kv = by_name["chat/kv_cache"]
        assert (kv.signal, kv.threshold, kv.for_s) == (SIGNAL_KV, pytest.approx(0.75), 180.0)
        warming = by_name["rag/warming_stuck"]
        assert (warming.signal, warming.threshold, warming.for_s) == (SIGNAL_WARMING_AGE, pytest.approx(495.0), 0.0)

    def test_batch_pool_does_not_page_on_saturation(self):
        by_name = {r.name: r for r in self.rules()}
        assert by_name["batch/saturation"].severity == SEVERITY_WARNING
        assert by_name["batch/saturation"].route == ROUTE_TICKET

    def test_runbooks_by_pool_kind(self):
        rules = self.rules()
        assert {r.runbook for r in rules if r.pool in ("chat", "rag")} == {RUNBOOK_SURGE}
        assert {r.runbook for r in rules if r.pool == "batch"} == {RUNBOOK_BACKLOG}

    def test_burn_rules_reuse_course8_policies(self):
        rules = {r.name: r for r in self.rules(objective=0.995)}
        fast = rules["chat/saturation_burn/fast"]
        assert fast.kind == KIND_BURN and fast.signal == SIGNAL_SATURATED
        assert fast.burn is not None and fast.burn.name == "fast" and fast.burn.long_s == 3600.0
        assert fast.threshold == fast.burn.factor == 10.0
        assert fast.severity == SEVERITY_CRITICAL and fast.route == ROUTE_PAGE
        assert fast.objective == 0.995 and fast.for_s == 0.0
        slow = rules["rag/saturation_burn/slow"]
        assert slow.severity == SEVERITY_WARNING and slow.threshold == 3.0

    def test_custom_thresholds_and_policies(self):
        thresholds = SignalThresholds(target_waiting_per_replica=8.0, kv_high=0.9, exit_index=0.7)
        policy = BurnPolicy("only", long_s=600.0, short_s=60.0, factor=5.0, severity=SEVERITY_WARNING)
        rules = {r.name: r for r in build_alert_rules(pool_set()[:1], thresholds, burn_policies=(policy,))}
        assert len(rules) == 6
        assert rules["chat/saturation_early"].threshold == 0.7
        assert rules["chat/queue_growth"].threshold == 4.0
        assert rules["chat/kv_cache"].threshold == pytest.approx(0.8)
        assert rules["chat/saturation_burn/only"].burn is policy

    def test_validation(self):
        with pytest.raises(ValueError):
            build_alert_rules([])
        with pytest.raises(ValueError):
            build_alert_rules(pool_set()[:1] * 2)
        with pytest.raises(ValueError):
            build_alert_rules(pool_set(), objective=1.0)
        with pytest.raises(ValueError):
            build_alert_rules(pool_set(), objective=0.0)


def threshold_rule(threshold=1.0, for_s=60.0) -> AlertRule:
    return AlertRule("chat/saturation", "chat", KIND_THRESHOLD, SIGNAL_INDEX, threshold, for_s,
                     SEVERITY_CRITICAL, ROUTE_PAGE, RUNBOOK_SURGE)


@pytest.mark.unit
class TestThresholdRule:
    def test_fires_after_for_s(self):
        series = [(0, 0.5), (30, 1.1), (60, 1.2), (90, 1.3)]
        state = evaluate_threshold_rule(threshold_rule(), series)
        assert state.firing and state.since_s == 30 and state.value == 1.3 and state.rule == "chat/saturation"

    def test_boundary_inclusive(self):
        series = [(0, 1.0), (60, 1.0)]
        state = evaluate_threshold_rule(threshold_rule(), series)
        assert state.firing and state.since_s == 0                # значение == порогу и ровно for_s

    def test_pending_not_firing(self):
        series = [(0, 0.5), (30, 1.1), (80, 1.2)]
        state = evaluate_threshold_rule(threshold_rule(), series)
        assert not state.firing and state.since_s == 30 and state.value == 1.2

    def test_dip_resets_the_run(self):
        series = [(0, 1.5), (30, 1.5), (60, 0.9), (90, 1.5), (120, 1.5)]
        state = evaluate_threshold_rule(threshold_rule(), series)
        assert not state.firing and state.since_s == 90

    def test_last_sample_below_threshold(self):
        state = evaluate_threshold_rule(threshold_rule(), [(0, 1.5), (60, 1.5), (120, 0.7)])
        assert not state.firing and state.since_s is None and state.value == 0.7

    def test_zero_for_fires_immediately(self):
        rule = threshold_rule(threshold=495.0, for_s=0.0)
        state = evaluate_threshold_rule(rule, [(0, 100.0), (15, 500.0)])
        assert state.firing and state.since_s == 15

    def test_empty_series(self):
        state = evaluate_threshold_rule(threshold_rule(), [])
        assert (state.firing, state.since_s, state.value) == (False, None, None)

    def test_validation(self):
        with pytest.raises(ValueError):
            evaluate_threshold_rule(threshold_rule(), [(0, 1.0), (0, 1.0)])
        with pytest.raises(ValueError):
            evaluate_threshold_rule(threshold_rule(), [(10, 1.0), (5, 1.0)])
        burn_rule = AlertRule("chat/b", "chat", KIND_BURN, SIGNAL_SATURATED, 10.0, 0.0, SEVERITY_CRITICAL,
                              ROUTE_PAGE, RUNBOOK_SURGE)
        with pytest.raises(ValueError):
            evaluate_threshold_rule(burn_rule, [(0, 1.0)])


@pytest.mark.unit
class TestSaturationBurn:
    policy = BurnPolicy("fast", long_s=3600.0, short_s=900.0, factor=10.0, severity=SEVERITY_CRITICAL, min_n=5)

    def test_burn_rate(self):
        assert saturation_burn_rate(6, 60, 0.99) == pytest.approx(10.0)
        assert saturation_burn_rate(0, 60, 0.99) == 0.0
        assert saturation_burn_rate(60, 60, 0.9) == pytest.approx(10.0)
        assert saturation_burn_rate(0, 0, 0.99) is None
        for bad in ((5, 4, 0.99), (-1, 4, 0.99), (1, 4, 1.0), (1, 4, 0.0)):
            with pytest.raises(ValueError):
                saturation_burn_rate(*bad)

    def minute_samples(self, flags):
        return [(i * 60.0, flag) for i, flag in enumerate(flags)]

    def test_fires_when_both_windows_burn(self):
        # 60 минут: последние 15 всегда насыщены, а до них каждая 5-я
        flags = [(i % 5 == 0) for i in range(45)] + [True] * 15
        state = evaluate_saturation_burn(self.minute_samples(flags), now_s=59 * 60.0, policy=self.policy, objective=0.99)
        assert state.firing
        assert state.long_n == 60 and state.short_n == 16
        assert state.long_burn == pytest.approx((9 + 15) / 60 / 0.01)
        assert state.short_burn == pytest.approx(15 / 16 / 0.01)

    def test_long_window_alone_is_not_enough(self):
        flags = [True] * 30 + [False] * 30                 # проблема была, но закончилась
        state = evaluate_saturation_burn(self.minute_samples(flags), now_s=59 * 60.0, policy=self.policy, objective=0.99)
        assert not state.firing
        assert state.long_burn == pytest.approx(50.0) and state.short_burn == 0.0

    def test_short_window_alone_is_not_enough(self):
        flags = [False] * 55 + [True] * 5                  # короткий всплеск
        state = evaluate_saturation_burn(self.minute_samples(flags), now_s=59 * 60.0, policy=self.policy, objective=0.99)
        assert not state.firing
        assert state.short_burn >= 10.0 > state.long_burn

    def test_not_enough_samples(self):
        state = evaluate_saturation_burn([(0.0, True), (60.0, True)], now_s=60.0, policy=self.policy, objective=0.99)
        assert not state.firing and state.long_n == 2 and state.long_burn == pytest.approx(100.0)

    def test_windows_are_inclusive_and_old_samples_ignored(self):
        on_edge = [(300.0, True), (3900.0, True)]               # now - long_s = 300: отсчёт на границе входит в окно
        assert evaluate_saturation_burn(on_edge, 3900.0, self.policy, 0.99).long_n == 2
        too_old = [(299.0, True), (3900.0, True)]
        assert evaluate_saturation_burn(too_old, 3900.0, self.policy, 0.99).long_n == 1
        short_edge = [(3000.0, True), (3900.0, True)]           # now - short_s = 3000
        assert evaluate_saturation_burn(short_edge, 3900.0, self.policy, 0.99).short_n == 2
        assert evaluate_saturation_burn([(2999.0, True), (3900.0, True)], 3900.0, self.policy, 0.99).short_n == 1

    def test_no_samples(self):
        state = evaluate_saturation_burn([], now_s=100.0, policy=self.policy, objective=0.99)
        assert (state.firing, state.long_burn, state.short_burn, state.long_n, state.short_n) == (False, None, None, 0, 0)


@pytest.mark.unit
class TestToAlert:
    def test_alert_fields(self):
        rule = threshold_rule()
        alert = to_alert(rule, now_s=500.0, observed=1.25, since_s=420.0)
        assert alert.key == f"{CAT_CAPACITY}:chat/saturation:all=all"
        assert alert.rule == "chat/saturation" and alert.category == CAT_CAPACITY
        assert alert.severity == SEVERITY_CRITICAL
        assert (alert.window_start, alert.window_end) == (420.0, 500.0)
        assert alert.observed == 1.25 and alert.expected == 1.0
        assert "saturation_index" in alert.summary and "chat" in alert.summary
        assert alert.details["runbook"] == RUNBOOK_SURGE
        assert alert.details["pool"] == "chat" and alert.details["route"] == ROUTE_PAGE
        assert alert.details["kind"] == KIND_THRESHOLD

    def test_window_defaults_and_clamps(self):
        rule = threshold_rule()
        assert to_alert(rule, now_s=500.0, observed=None).window_start == 500.0
        assert to_alert(rule, now_s=500.0, observed=1.1, since_s=600.0).window_start == 500.0

    def test_alert_is_valid_for_course8_machinery(self):
        rule = AlertRule("batch/queue_growth", "batch", KIND_THRESHOLD, SIGNAL_WAITING, 2.0, 120.0,
                         SEVERITY_WARNING, ROUTE_TICKET, RUNBOOK_BACKLOG)
        alert = to_alert(rule, now_s=10.0, observed=3.0, since_s=0.0)
        assert alert.severity in (SEVERITY_WARNING, SEVERITY_CRITICAL, SEVERITY_INFO)
        assert alert.details["runbook"] == RUNBOOK_BACKLOG
        assert math.isfinite(alert.window_end - alert.window_start)
