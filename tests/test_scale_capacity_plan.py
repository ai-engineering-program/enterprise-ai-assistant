import math

import pytest

from app.llm.benchmark import BenchReport, StepReport
from app.scaling.capacity_plan import (
    LIMIT_COMPUTE,
    LIMIT_KV_CACHE,
    CapacityError,
    LengthProfile,
    LoadClass,
    PlanPolicy,
    ReplicaSpec,
    apply_redundancy,
    kv_sequence_limit,
    max_prompt_factor,
    plan_capacity,
    plan_cost,
    prompt_sensitivity,
    replica_capacity,
    replicas_for_peak,
    request_work_units,
    select_operating_step,
    worst_case_loss,
)

# Записанный бенчмарк (как отчёт run_benchmark из курса 9): ступени по concurrency с goodput в пределах SLO.
BENCH_PROFILE = LengthProfile(prompt_tokens=200, output_tokens=100)


def step(concurrency: int, goodput: float, good_share: float) -> StepReport:
    return StepReport(
        concurrency=concurrency, requests=100, ok=100, failed=0, duration_s=10.0,
        ttft_p50_s=0.1, ttft_p95_s=0.2, itl_p50_s=0.02, itl_p95_s=0.03,
        throughput_tok_s=1000.0, per_request_tok_s=50.0, request_rate_rps=goodput,
        good=int(good_share * 100), goodput_rps=goodput, good_share=good_share, error_share=0.0,
    )


STEPS = (
    step(1, 0.9, 1.00),
    step(2, 1.7, 1.00),
    step(4, 3.2, 1.00),
    step(8, 5.5, 0.99),
    step(16, 7.5, 0.96),
    step(32, 6.0, 0.62),   # за точкой насыщения: goodput падает, SLO нарушен
)
REPORT = BenchReport(steps=STEPS, warmup_requests=2)
SPEC = ReplicaSpec(name="gpu-80g", kv_tokens=400_000, gpu_hour_rub=300.0)
RAG = LoadClass("rag", avg_rps=8.0, profile=LengthProfile(3500, 100), peak_to_average=3.0)


@pytest.mark.unit
class TestSelectOperatingStep:
    def test_takes_best_goodput_before_first_violation(self):
        assert select_operating_step(STEPS).concurrency == 16

    def test_stops_at_first_violation_even_if_later_steps_look_better(self):
        steps = (step(1, 1.0, 1.0), step(2, 1.8, 1.0), step(4, 2.0, 0.5), step(8, 9.0, 1.0))
        assert select_operating_step(steps).concurrency == 2

    def test_boundary_share_is_good(self):
        steps = (step(1, 1.0, 1.0), step(2, 2.0, 0.95), step(4, 3.0, 0.949))
        assert select_operating_step(steps, min_good_share=0.95).concurrency == 2

    def test_tie_prefers_lower_concurrency(self):
        steps = (step(1, 1.0, 1.0), step(2, 2.0, 1.0), step(4, 2.0, 1.0))
        assert select_operating_step(steps).concurrency == 2

    def test_first_step_failing_raises(self):
        with pytest.raises(CapacityError):
            select_operating_step((step(1, 1.0, 0.5), step(2, 2.0, 1.0)))

    @pytest.mark.parametrize("bad", [0.0, -0.1, 1.5])
    def test_invalid_share(self, bad):
        with pytest.raises(ValueError):
            select_operating_step(STEPS, min_good_share=bad)

    def test_empty_and_unordered(self):
        with pytest.raises(ValueError):
            select_operating_step(())
        with pytest.raises(ValueError):
            select_operating_step((step(4, 1.0, 1.0), step(2, 2.0, 1.0)))


@pytest.mark.unit
class TestWorkUnits:
    def test_prefill_is_cheaper_than_decode(self):
        assert request_work_units(LengthProfile(600, 100), 6.0) == pytest.approx(200.0)

    def test_default_speedup(self):
        assert request_work_units(BENCH_PROFILE) == pytest.approx(200 / 6 + 100)

    def test_longer_prompt_costs_more(self):
        assert request_work_units(LengthProfile(3500, 100)) > request_work_units(LengthProfile(300, 100))

    @pytest.mark.parametrize("bad", [0.0, -1.0, math.inf, math.nan])
    def test_invalid_speedup(self, bad):
        with pytest.raises(ValueError):
            request_work_units(BENCH_PROFILE, bad)


@pytest.mark.unit
class TestKvSequenceLimit:
    def test_floor_of_budget_over_sequence(self):
        # 400000 * 0.9 / 3600 = 100
        assert kv_sequence_limit(400_000, LengthProfile(3500, 100), 0.9) == 100
        # 100000 * 0.9 / 3600 = 25.0 -> 25; 99999 -> 24 (округление вниз)
        assert kv_sequence_limit(100_000, LengthProfile(3500, 100), 0.9) == 25
        assert kv_sequence_limit(99_990, LengthProfile(3500, 100), 0.9) == 24

    def test_float_noise_does_not_lose_a_sequence(self):
        # 0.7 * 3000 / 700 = 3.0000000000000004 или 2.9999999999999996 в зависимости от порядка операций
        assert kv_sequence_limit(3000, LengthProfile(600, 100), 0.7) == 3

    def test_zero_budget_means_zero_sequences(self):
        assert kv_sequence_limit(0, LengthProfile(100, 10), 0.9) == 0

    def test_invalid(self):
        with pytest.raises(ValueError):
            kv_sequence_limit(-1, BENCH_PROFILE)
        with pytest.raises(ValueError):
            kv_sequence_limit(1000, BENCH_PROFILE, 0.0)
        with pytest.raises(ValueError):
            kv_sequence_limit(1000, BENCH_PROFILE, 1.1)


@pytest.mark.unit
class TestReplicaCapacity:
    def test_same_profile_keeps_bench_goodput(self):
        cap = replica_capacity(STEPS[4], BENCH_PROFILE, BENCH_PROFILE, kv_tokens=400_000)
        assert cap.work_ratio == pytest.approx(1.0)
        assert cap.goodput_rps == pytest.approx(7.5)
        assert cap.limited_by == LIMIT_COMPUTE

    def test_rag_profile_is_about_five_times_heavier(self):
        cap = replica_capacity(STEPS[4], BENCH_PROFILE, LengthProfile(3500, 100), kv_tokens=400_000)
        assert cap.work_ratio == pytest.approx(5.125)
        assert cap.compute_goodput_rps == pytest.approx(7.5 / 5.125)
        assert cap.kv_max_sequences == 100
        assert cap.kv_factor == 1.0
        assert cap.goodput_rps == pytest.approx(1.4634146, rel=1e-6)
        assert cap.operating_concurrency == 16
        assert cap.bench_goodput_rps == 7.5

    def test_kv_cache_caps_concurrency(self):
        # 40000 * 0.9 / 3600 = 10 последовательностей против рабочей ступени с concurrency 16
        cap = replica_capacity(STEPS[4], BENCH_PROFILE, LengthProfile(3500, 100), kv_tokens=40_000)
        assert cap.kv_max_sequences == 10
        assert cap.kv_factor == pytest.approx(10 / 16)
        assert cap.goodput_rps == pytest.approx(7.5 / 5.125 * 10 / 16)
        assert cap.limited_by == LIMIT_KV_CACHE

    def test_kv_exactly_equal_to_concurrency_is_not_a_limit(self):
        cap = replica_capacity(STEPS[4], BENCH_PROFILE, LengthProfile(3500, 100), kv_tokens=64_000)
        assert cap.kv_max_sequences == 16
        assert cap.limited_by == LIMIT_COMPUTE

    def test_no_sequence_fits(self):
        cap = replica_capacity(STEPS[4], BENCH_PROFILE, LengthProfile(3500, 100), kv_tokens=1000)
        assert cap.goodput_rps == 0.0
        assert cap.limited_by == LIMIT_KV_CACHE

    def test_prefill_speedup_changes_ratio(self):
        cap = replica_capacity(
            STEPS[4], BENCH_PROFILE, LengthProfile(3500, 100), kv_tokens=400_000, prefill_speedup=1.0,
        )
        assert cap.work_ratio == pytest.approx(3600 / 300)

    def test_invalid_step(self):
        bad = step(0, 1.0, 1.0)
        with pytest.raises(ValueError):
            replica_capacity(bad, BENCH_PROFILE, BENCH_PROFILE, kv_tokens=1000)


@pytest.mark.unit
class TestReplicasForPeak:
    def test_ceil_by_target_utilization(self):
        # 24 / (1.4634146 * 0.7) = 23.43 -> 24
        assert replicas_for_peak(24.0, 7.5 / 5.125, 0.7) == 24

    def test_exact_division_does_not_add_replica(self):
        # 4.2 / (1.0 * 0.6) = 7 (в float: 7.000000000000001)
        assert replicas_for_peak(4.2, 1.0, 0.6) == 7

    def test_full_utilization(self):
        assert replicas_for_peak(10.0, 2.5, 1.0) == 4

    def test_zero_peak(self):
        assert replicas_for_peak(0.0, 0.0) == 0

    def test_zero_goodput_with_load_is_error(self):
        with pytest.raises(CapacityError):
            replicas_for_peak(1.0, 0.0)

    def test_invalid(self):
        with pytest.raises(ValueError):
            replicas_for_peak(-1.0, 1.0)
        with pytest.raises(ValueError):
            replicas_for_peak(1.0, 1.0, 0.0)
        with pytest.raises(ValueError):
            replicas_for_peak(1.0, 1.0, 1.2)


@pytest.mark.unit
class TestRedundancy:
    def test_worst_case_loss(self):
        assert worst_case_loss(0, 1) == 0
        assert worst_case_loss(7, 1) == 1
        assert worst_case_loss(7, 3) == 3     # зоны 3 + 2 + 2: теряем крупнейшую
        assert worst_case_loss(6, 3) == 2
        assert worst_case_loss(5, 2) == 3

    def test_worst_case_loss_invalid(self):
        with pytest.raises(ValueError):
            worst_case_loss(-1, 1)
        with pytest.raises(ValueError):
            worst_case_loss(5, 0)

    def test_n_plus_one(self):
        assert apply_redundancy(24, 1, 1) == 25
        assert apply_redundancy(24, 2, 1) == 26
        assert apply_redundancy(24, 0, 1) == 24

    def test_zero_base_needs_nothing(self):
        assert apply_redundancy(0, 2, 3) == 0

    def test_zone_loss_dominates_spare(self):
        # две зоны: после потери одной должно остаться >= base, значит нужно 2 * base
        assert apply_redundancy(24, 1, 2) == 48
        # три зоны: total - ceil(total / 3) >= 24 -> 36
        assert apply_redundancy(24, 1, 3) == 36

    def test_spare_wins_when_larger_than_zone_requirement(self):
        assert apply_redundancy(24, 20, 3) == 44

    def test_result_survives_loss(self):
        for base in range(1, 30):
            for zones in (2, 3, 4):
                total = apply_redundancy(base, 1, zones)
                assert total - worst_case_loss(total, zones) >= base
                assert total - 1 - worst_case_loss(total - 1, zones) < base or total == base + 1

    def test_invalid(self):
        with pytest.raises(ValueError):
            apply_redundancy(-1, 1, 1)
        with pytest.raises(ValueError):
            apply_redundancy(1, -1, 1)
        with pytest.raises(ValueError):
            apply_redundancy(1, 1, 0)


@pytest.mark.unit
class TestPlanCost:
    def test_monthly_cost_and_cost_per_1000(self):
        cost = plan_cost(25, SPEC, avg_rps=8.0)
        assert cost.gpus == 25
        assert cost.gpu_hours_month == 25 * 730
        assert cost.cost_rub_month == pytest.approx(25 * 730 * 300.0)
        assert cost.requests_month == pytest.approx(8.0 * 3600 * 730)
        assert cost.cost_per_1000_rub == pytest.approx(5_475_000 / 21_024.0)

    def test_multi_gpu_replica(self):
        spec = ReplicaSpec("tp4", 800_000, 300.0, gpus=4)
        cost = plan_cost(3, spec, avg_rps=1.0, hours=100)
        assert cost.gpus == 12
        assert cost.gpu_hours_month == 1200
        assert cost.cost_rub_month == pytest.approx(360_000.0)

    def test_no_traffic_has_no_unit_cost(self):
        cost = plan_cost(2, SPEC, avg_rps=0.0)
        assert cost.cost_per_1000_rub is None
        assert cost.cost_rub_month > 0

    def test_invalid(self):
        with pytest.raises(ValueError):
            plan_cost(-1, SPEC, 1.0)
        with pytest.raises(ValueError):
            plan_cost(1, SPEC, -1.0)
        with pytest.raises(ValueError):
            plan_cost(1, SPEC, 1.0, hours=0)


@pytest.mark.unit
class TestPlanCapacity:
    def test_incident_scenario(self):
        plan = plan_capacity(REPORT, BENCH_PROFILE, [RAG], SPEC)
        item = plan.class_plan("rag")
        assert plan.operating_concurrency == 16
        assert item.peak_rps == pytest.approx(24.0)
        assert item.base_replicas == 24
        assert item.replicas == 25
        assert item.gpus == 25
        assert item.headroom == pytest.approx(25 * 7.5 / 5.125 / 24 - 1)
        assert item.headroom_after_loss == pytest.approx(24 * (7.5 / 5.125) * 0.7 / 24 - 1)
        assert plan.total_replicas == 25
        assert plan.total_gpus == 25
        assert plan.cost.cost_rub_month == pytest.approx(5_475_000.0)

    def test_naive_formula_underestimates(self):
        naive = math.ceil(RAG.peak_rps / max(s.goodput_rps for s in STEPS))
        assert naive == 4
        plan = plan_capacity(REPORT, BENCH_PROFILE, [RAG], SPEC)
        assert plan.total_replicas > 5 * naive

    def test_classes_are_separate_pools(self):
        chat = LoadClass("chat", avg_rps=6.0, profile=LengthProfile(300, 150), peak_to_average=3.0)
        agents = LoadClass("agents", avg_rps=0.5, profile=LengthProfile(6000, 400), peak_to_average=4.0)
        plan = plan_capacity(REPORT, BENCH_PROFILE, [chat, RAG, agents], SPEC)
        assert [c.name for c in plan.classes] == ["chat", "rag", "agents"]
        assert [c.base_replicas for c in plan.classes] == [6, 24, 4]  # 18/3.5, 24/1.0244, 2/0.5
        assert [c.replicas for c in plan.classes] == [7, 25, 5]
        assert plan.total_replicas == 37
        assert plan.total_gpus == sum(c.gpus for c in plan.classes)
        total_cost = sum(c.cost.cost_rub_month for c in plan.classes)
        assert plan.cost.cost_rub_month == pytest.approx(total_cost)
        assert plan.cost.requests_month == pytest.approx(14.5 * 3600 * 730)

    def test_policy_changes_target_and_spares(self):
        policy = PlanPolicy(target_utilization=0.5, spare_replicas=2)
        plan = plan_capacity(REPORT, BENCH_PROFILE, [RAG], SPEC, policy)
        item = plan.class_plan("rag")
        assert item.base_replicas == 33    # 24 / (1.4634 * 0.5) = 32.8
        assert item.replicas == 35
        assert plan.policy is policy

    def test_two_zones_survive_loss_of_one(self):
        plan = plan_capacity(REPORT, BENCH_PROFILE, [RAG], SPEC, PlanPolicy(zones=2))
        item = plan.class_plan("rag")
        assert item.replicas == 48
        assert item.headroom_after_loss is not None and item.headroom_after_loss >= 0

    def test_kv_bound_class_needs_more_replicas(self):
        small = ReplicaSpec("small", kv_tokens=40_000, gpu_hour_rub=300.0)
        plan = plan_capacity(REPORT, BENCH_PROFILE, [RAG], small)
        item = plan.class_plan("rag")
        assert item.capacity.limited_by == LIMIT_KV_CACHE
        assert item.base_replicas == 38      # 24 / (0.9146 * 0.7)
        assert item.replicas == 39

    def test_zero_peak_class(self):
        idle = LoadClass("batch", avg_rps=0.0, profile=LengthProfile(1000, 200))
        plan = plan_capacity(REPORT, BENCH_PROFILE, [idle], SPEC)
        item = plan.class_plan("batch")
        assert item.replicas == 0
        assert item.headroom is None and item.headroom_after_loss is None
        assert plan.total_replicas == 0

    def test_no_sustainable_step(self):
        report = BenchReport(steps=(step(1, 1.0, 0.5), step(2, 2.0, 0.4)), warmup_requests=0)
        with pytest.raises(CapacityError):
            plan_capacity(report, BENCH_PROFILE, [RAG], SPEC)

    def test_stricter_good_share_picks_lower_operating_point(self):
        plan = plan_capacity(REPORT, BENCH_PROFILE, [RAG], SPEC, PlanPolicy(min_good_share=0.99))
        assert plan.operating_concurrency == 8     # на 16 good_share 0.96 < 0.99; goodput 5.5 вместо 7.5
        assert plan.class_plan("rag").base_replicas == 32    # 24 / (5.5 / 5.125 * 0.7)

    def test_invalid_input(self):
        with pytest.raises(ValueError):
            plan_capacity(REPORT, BENCH_PROFILE, [], SPEC)
        with pytest.raises(ValueError):
            plan_capacity(REPORT, BENCH_PROFILE, [RAG, RAG], SPEC)

    def test_class_plan_unknown_name(self):
        plan = plan_capacity(REPORT, BENCH_PROFILE, [RAG], SPEC)
        with pytest.raises(KeyError):
            plan.class_plan("nope")


@pytest.mark.unit
class TestPromptSensitivity:
    def test_replicas_grow_with_prompt_length(self):
        points = prompt_sensitivity(REPORT, BENCH_PROFILE, [RAG], SPEC)
        assert [p.prompt_factor for p in points] == [1.0, 1.25, 1.5, 2.0]
        assert [p.total_replicas for p in points] == [25, 30, 35, 45]
        assert [p.extra_replicas for p in points] == [0, 5, 10, 20]
        assert [p.total_gpus for p in points] == [25, 30, 35, 45]
        assert points[-1].cost_rub_month == pytest.approx(45 * 730 * 300.0)
        assert all(p.kv_bound_classes == () for p in points)

    def test_baseline_is_computed_even_without_factor_one(self):
        points = prompt_sensitivity(REPORT, BENCH_PROFILE, [RAG], SPEC, factors=(2.0,))
        assert len(points) == 1
        assert points[0].extra_replicas == 20

    def test_shorter_prompts_save_replicas(self):
        point = prompt_sensitivity(REPORT, BENCH_PROFILE, [RAG], SPEC, factors=(0.5,))[0]
        assert point.extra_replicas < 0

    def test_kv_bound_classes_reported(self):
        small = ReplicaSpec("small", kv_tokens=40_000, gpu_hour_rub=300.0)
        chat = LoadClass("chat", avg_rps=6.0, profile=LengthProfile(300, 150), peak_to_average=3.0)
        points = prompt_sensitivity(REPORT, BENCH_PROFILE, [chat, RAG], small, factors=(1.0, 3.0))
        assert points[0].kv_bound_classes == ("rag",)
        # при промптах втрое длиннее: чат 1050 + 150 токенов -> 40000 * 0.9 / 1200 = 30 > 16, остаётся compute
        assert points[1].kv_bound_classes == ("rag",)

    def test_does_not_mutate_inputs(self):
        before = RAG.profile
        prompt_sensitivity(REPORT, BENCH_PROFILE, [RAG], SPEC)
        assert RAG.profile == before

    def test_invalid_factors(self):
        with pytest.raises(ValueError):
            prompt_sensitivity(REPORT, BENCH_PROFILE, [RAG], SPEC, factors=())
        with pytest.raises(ValueError):
            prompt_sensitivity(REPORT, BENCH_PROFILE, [RAG], SPEC, factors=(1.0, 0.0))


@pytest.mark.unit
class TestMaxPromptFactor:
    def test_plan_with_n_plus_one_has_no_slack_at_target_utilization(self):
        plan = plan_capacity(REPORT, BENCH_PROFILE, [RAG], SPEC)
        assert max_prompt_factor(plan, REPORT, BENCH_PROFILE, [RAG], SPEC) == 1.0

    def test_spare_replica_absorbs_a_little_growth(self):
        plan = plan_capacity(REPORT, BENCH_PROFILE, [RAG], SPEC)
        factor = max_prompt_factor(plan, REPORT, BENCH_PROFILE, [RAG], SPEC, keep_redundancy=False)
        assert factor == pytest.approx(1.05)

    def test_more_spares_more_room(self):
        policy = PlanPolicy(spare_replicas=5)
        plan = plan_capacity(REPORT, BENCH_PROFILE, [RAG], SPEC, policy)
        factor = max_prompt_factor(plan, REPORT, BENCH_PROFILE, [RAG], SPEC, keep_redundancy=False)
        assert factor == pytest.approx(1.25)

    def test_capped_by_max_factor(self):
        policy = PlanPolicy(spare_replicas=200)
        plan = plan_capacity(REPORT, BENCH_PROFILE, [RAG], SPEC, policy)
        factor = max_prompt_factor(plan, REPORT, BENCH_PROFILE, [RAG], SPEC, max_factor=1.5, keep_redundancy=False)
        assert factor == pytest.approx(1.5)

    def test_class_names_must_match_plan(self):
        plan = plan_capacity(REPORT, BENCH_PROFILE, [RAG], SPEC)
        other = LoadClass("chat", avg_rps=1.0, profile=LengthProfile(300, 100))
        with pytest.raises(ValueError):
            max_prompt_factor(plan, REPORT, BENCH_PROFILE, [other], SPEC)

    def test_invalid_args(self):
        plan = plan_capacity(REPORT, BENCH_PROFILE, [RAG], SPEC)
        with pytest.raises(ValueError):
            max_prompt_factor(plan, REPORT, BENCH_PROFILE, [RAG], SPEC, step=0.0)
        with pytest.raises(ValueError):
            max_prompt_factor(plan, REPORT, BENCH_PROFILE, [RAG], SPEC, max_factor=0.9)
