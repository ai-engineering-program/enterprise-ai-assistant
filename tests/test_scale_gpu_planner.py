import math
from dataclasses import replace

import pytest

from app.llm.kv_cache import GIB, LLAMA2_7B_MHA, LLAMA3_8B, LLAMA3_70B, ModelConfig
from app.scaling.gpu_planner import (
    GPUS,
    SERVING_FORMATS,
    GpuSpec,
    PlanConfig,
    PlanResult,
    Workload,
    allreduce_time_s,
    check_format,
    cheapest,
    compare_tp_vs_replicas,
    decode_step_s,
    enumerate_plans,
    evaluate,
    hidden_size,
    kv_bytes_per_token_per_gpu,
    memory_fit,
    pareto_front,
    prefill_s,
    replicas_needed,
    validate_parallelism,
    weights_bytes_per_gpu,
)

A100 = GPUS["a100_80g_nvlink"]
A100_PCIE = GPUS["a100_80g_pcie"]
H100_PCIE = GPUS["h100_80g_pcie"]
H100_NV = GPUS["h100_80g_nvlink"]
L4 = GPUS["l4_24g"]

WORKLOAD = Workload(target_rps=6.0, prompt_tokens=1500, output_tokens=300, ttft_slo_s=2.0, latency_slo_s=20.0)
SMALL = Workload(target_rps=4.0, prompt_tokens=1200, output_tokens=200, ttft_slo_s=1.5, latency_slo_s=15.0)


def make_result(gpu="g", tp=1, replicas=1, fmt="fp16", *, cost_hour=100.0, cost_1000=10.0, lat=5.0, feasible=True):
    return PlanResult(
        config=PlanConfig(gpu, tp, replicas, fmt),
        fits=feasible,
        max_batch=8,
        replica_rps=1.0,
        fleet_rps=1.0,
        ttft_s=0.5,
        idle_latency_s=lat,
        full_batch_latency_s=lat,
        cost_per_hour_rub=cost_hour,
        cost_per_1000_rub=cost_1000,
        meets_load=feasible,
        meets_slo=feasible,
    )


# ---------------------------------------------------------------- задание 1


@pytest.mark.unit
class TestWeightsAndKv:
    def test_weights_split_by_tp(self):
        assert weights_bytes_per_gpu(LLAMA3_70B, "fp16", 1) == math.ceil(70_600_000_000 * 2)
        assert weights_bytes_per_gpu(LLAMA3_70B, "fp16", 2) == math.ceil(70_600_000_000 * 2 / 2)
        assert weights_bytes_per_gpu(LLAMA3_70B, "fp16", 8) == math.ceil(70_600_000_000 * 2 / 8)

    def test_weights_by_format(self):
        assert weights_bytes_per_gpu(LLAMA3_70B, "fp8", 1) == 70_600_000_000
        assert weights_bytes_per_gpu(LLAMA3_70B, "awq_int4", 1) == math.ceil(70_600_000_000 * 4.16 / 8)

    def test_weights_errors(self):
        with pytest.raises(ValueError):
            weights_bytes_per_gpu(LLAMA3_70B, "no_such_format", 1)
        with pytest.raises(ValueError):
            weights_bytes_per_gpu(LLAMA3_70B, "fp16", 0)

    def test_kv_per_token_per_gpu(self):
        assert kv_bytes_per_token_per_gpu(LLAMA3_70B, 1) == 327_680
        assert kv_bytes_per_token_per_gpu(LLAMA3_70B, 2) == 163_840
        assert kv_bytes_per_token_per_gpu(LLAMA3_70B, 8) == 40_960
        assert kv_bytes_per_token_per_gpu(LLAMA3_70B, 8, kv_bytes_per_elem=1.0) == 20_480

    def test_kv_heads_are_replicated_beyond_kv_head_count(self):
        # у модели 8 KV-голов: сверх tp=8 шардировать нечего, на карту всё равно приходится 1 голова
        assert kv_bytes_per_token_per_gpu(LLAMA3_70B, 16) == kv_bytes_per_token_per_gpu(LLAMA3_70B, 8)
        few = ModelConfig("few-kv", 8_000_000_000, 32, 32, 2, 128)
        assert kv_bytes_per_token_per_gpu(few, 4) == kv_bytes_per_token_per_gpu(few, 2)

    def test_kv_errors(self):
        with pytest.raises(ValueError):
            kv_bytes_per_token_per_gpu(LLAMA3_70B, 0)
        with pytest.raises(ValueError):
            kv_bytes_per_token_per_gpu(LLAMA3_70B, 2, kv_bytes_per_elem=0)


@pytest.mark.unit
class TestValidation:
    def test_valid_tp(self):
        for tp in (1, 2, 4, 8):
            validate_parallelism(LLAMA3_70B, A100, tp)

    @pytest.mark.parametrize("tp", [0, -1, 3, 16])
    def test_invalid_tp(self, tp):
        with pytest.raises(ValueError):
            validate_parallelism(LLAMA3_70B, A100, tp)

    def test_fp8_needs_hardware_support(self):
        check_format(H100_NV, "fp8")
        check_format(A100, "fp16")
        with pytest.raises(ValueError):
            check_format(A100, "fp8")

    def test_format_outside_serving_list(self):
        with pytest.raises(ValueError):
            check_format(H100_NV, "gguf_q4_k_m")
        with pytest.raises(ValueError):
            check_format(H100_NV, "nope")

    def test_serving_formats_exist_in_quantization(self):
        assert set(SERVING_FORMATS) == {"fp16", "fp8", "awq_int4"}


@pytest.mark.unit
class TestMemoryFit:
    def test_70b_fp16_does_not_fit_one_card(self):
        fit = memory_fit(LLAMA3_70B, A100, 1, "fp16", context_tokens=1800)
        assert fit.fits is False
        assert fit.kv_budget_gib_per_gpu == 0.0
        assert fit.kv_tokens == 0 and fit.max_seqs == 0

    def test_70b_fp16_on_two_a100(self):
        fit = memory_fit(LLAMA3_70B, A100, 2, "fp16", context_tokens=1800)
        weights = math.ceil(70_600_000_000 * 2 / 2)
        budget = int(80 * GIB * 0.9) - weights - 2 * GIB
        tokens = budget // 163_840
        assert fit.weights_gib_per_gpu == pytest.approx(weights / GIB)
        assert fit.kv_budget_gib_per_gpu == pytest.approx(budget / GIB)
        assert fit.kv_tokens == tokens
        assert fit.max_seqs == tokens // 1800
        assert fit.fits is True

    def test_small_model_on_l4(self):
        fit = memory_fit(LLAMA3_8B, L4, 1, "fp16", context_tokens=1800)
        budget = int(24 * GIB * 0.9) - math.ceil(8_030_000_000 * 2) - 2 * GIB
        assert fit.kv_tokens == budget // 131_072
        assert fit.max_seqs == fit.kv_tokens // 1800
        assert fit.max_seqs >= 1

    def test_utilization_and_overhead_shrink_budget(self):
        base = memory_fit(LLAMA3_70B, A100, 4, "fp16", context_tokens=2000)
        tight = memory_fit(LLAMA3_70B, A100, 4, "fp16", context_tokens=2000, gpu_memory_utilization=0.8)
        heavy = memory_fit(LLAMA3_70B, A100, 4, "fp16", context_tokens=2000, overhead_gib=6.0)
        assert tight.kv_tokens < base.kv_tokens
        assert heavy.kv_tokens < base.kv_tokens

    def test_quantization_frees_kv_room(self):
        fp16 = memory_fit(LLAMA3_70B, H100_NV, 2, "fp16", context_tokens=1800)
        fp8 = memory_fit(LLAMA3_70B, H100_NV, 2, "fp8", context_tokens=1800)
        assert fp8.kv_tokens > fp16.kv_tokens

    def test_one_seq_does_not_fit_if_context_too_long(self):
        fit = memory_fit(LLAMA3_70B, A100, 2, "fp16", context_tokens=10_000_000)
        assert fit.fits is False and fit.max_seqs == 0

    def test_errors(self):
        with pytest.raises(ValueError):
            memory_fit(LLAMA3_70B, A100, 3, "fp16", context_tokens=1000)
        with pytest.raises(ValueError):
            memory_fit(LLAMA3_70B, A100, 2, "fp16", context_tokens=0)
        with pytest.raises(ValueError):
            memory_fit(LLAMA3_70B, A100, 2, "fp16", context_tokens=1000, gpu_memory_utilization=1.5)
        with pytest.raises(ValueError):
            memory_fit(LLAMA3_70B, A100, 2, "fp16", context_tokens=1000, overhead_gib=-1)


@pytest.mark.unit
class TestAllReduce:
    def test_hidden_size(self):
        assert hidden_size(LLAMA3_70B) == 8192
        assert hidden_size(LLAMA3_8B) == 4096

    def test_no_cost_without_parallelism(self):
        assert allreduce_time_s(LLAMA3_70B, A100, 1, 64) == 0.0

    def test_formula(self):
        # 2 all-reduce на слой, кольцо: 2*(tp-1)/tp * сообщение / скорость + задержка
        message = 16 * 8192 * 2
        per_call = 2 * 3 / 4 * message / (A100.link_gb_s * 1e9) + A100.link_latency_us * 1e-6
        assert allreduce_time_s(LLAMA3_70B, A100, 4, 16) == pytest.approx(2 * 80 * per_call)

    def test_pcie_is_slower_than_nvlink(self):
        nv = allreduce_time_s(LLAMA3_70B, A100, 8, 64)
        pcie = allreduce_time_s(LLAMA3_70B, A100_PCIE, 8, 64)
        assert pcie > 2 * nv

    def test_grows_with_tp_and_tokens(self):
        assert allreduce_time_s(LLAMA3_70B, A100, 8, 32) > allreduce_time_s(LLAMA3_70B, A100, 2, 32)
        assert allreduce_time_s(LLAMA3_70B, A100, 4, 64) > allreduce_time_s(LLAMA3_70B, A100, 4, 8)

    def test_errors(self):
        with pytest.raises(ValueError):
            allreduce_time_s(LLAMA3_70B, A100, 0, 1)
        with pytest.raises(ValueError):
            allreduce_time_s(LLAMA3_70B, A100, 2, 0)


@pytest.mark.unit
class TestStepTimes:
    def test_decode_batch_one_is_memory_bound(self):
        step = decode_step_s(LLAMA3_8B, A100, 1, "fp16", batch=1, context_tokens=1000)
        read = math.ceil(8_030_000_000 * 2) + 1000 * 131_072
        assert step == pytest.approx(read / (2039e9 * 0.7))

    def test_decode_compute_bound_on_slow_card(self):
        slow = GpuSpec("slow", 80, 3000, 1.0, 10, 100, 5, True)
        step = decode_step_s(LLAMA3_8B, slow, 1, "fp16", batch=16, context_tokens=100)
        assert step == pytest.approx(2 * 8_030_000_000 * 16 / (1e12 * 0.5))

    def test_decode_includes_allreduce(self):
        no_comm = max(
            (weights_bytes_per_gpu(LLAMA3_70B, "fp16", 4) + 8 * 1000 * kv_bytes_per_token_per_gpu(LLAMA3_70B, 4))
            / A100.effective_bandwidth_bytes_s,
            2 * 70_600_000_000 * 8 / 4 / A100.effective_flops,
        )
        step = decode_step_s(LLAMA3_70B, A100, 4, "fp16", batch=8, context_tokens=1000)
        assert step == pytest.approx(no_comm + allreduce_time_s(LLAMA3_70B, A100, 4, 8))

    def test_quantized_weights_speed_up_decode(self):
        fp16 = decode_step_s(LLAMA3_70B, H100_NV, 2, "fp16", batch=1, context_tokens=1000)
        fp8 = decode_step_s(LLAMA3_70B, H100_NV, 2, "fp8", batch=1, context_tokens=1000)
        assert fp8 < fp16

    def test_prefill_is_compute_bound_for_long_prompts(self):
        t = prefill_s(LLAMA3_70B, A100, 2, "fp16", prompt_tokens=1500)
        compute = 2 * 70_600_000_000 * 1500 / 2 / A100.effective_flops
        assert t == pytest.approx(compute + allreduce_time_s(LLAMA3_70B, A100, 2, 1500))

    def test_prefill_short_prompt_is_memory_bound(self):
        t = prefill_s(LLAMA3_8B, A100, 1, "fp16", prompt_tokens=8)
        assert t == pytest.approx(math.ceil(8_030_000_000 * 2) / A100.effective_bandwidth_bytes_s)

    def test_errors(self):
        with pytest.raises(ValueError):
            decode_step_s(LLAMA3_70B, A100, 2, "fp16", batch=0, context_tokens=100)
        with pytest.raises(ValueError):
            decode_step_s(LLAMA3_70B, A100, 2, "fp16", batch=1, context_tokens=0)
        with pytest.raises(ValueError):
            prefill_s(LLAMA3_70B, A100, 2, "fp16", prompt_tokens=0)


# ---------------------------------------------------------------- задание 2


@pytest.mark.unit
class TestEvaluate:
    def test_not_fitting_config(self):
        r = evaluate(LLAMA3_70B, PlanConfig("a100_80g_nvlink", 1, 4, "fp16"), WORKLOAD)
        assert r.fits is False and r.feasible is False
        assert r.max_batch == 0 and r.fleet_rps == 0.0
        assert math.isinf(r.ttft_s) and math.isinf(r.full_batch_latency_s) and math.isinf(r.cost_per_1000_rub)
        assert r.meets_load is False and r.meets_slo is False
        assert r.cost_per_hour_rub == pytest.approx(4 * 190)

    def test_numbers_follow_the_model(self):
        cfg = PlanConfig("h100_80g_nvlink", 4, 2, "fp8")
        r = evaluate(LLAMA3_70B, cfg, WORKLOAD)
        mem = memory_fit(LLAMA3_70B, H100_NV, 4, "fp8", context_tokens=1800)
        batch = min(mem.max_seqs, 64)
        ttft = prefill_s(LLAMA3_70B, H100_NV, 4, "fp8", prompt_tokens=1500)
        step_b = decode_step_s(LLAMA3_70B, H100_NV, 4, "fp8", batch=batch, context_tokens=1800)
        step_1 = decode_step_s(LLAMA3_70B, H100_NV, 4, "fp8", batch=1, context_tokens=1800)
        assert r.max_batch == batch == 64
        assert r.ttft_s == pytest.approx(ttft)
        assert r.replica_rps == pytest.approx(batch / (batch * ttft + 300 * step_b))
        assert r.fleet_rps == pytest.approx(2 * r.replica_rps)
        assert r.idle_latency_s == pytest.approx(ttft + 299 * step_1)
        assert r.full_batch_latency_s == pytest.approx(ttft + 299 * step_b)
        assert r.idle_latency_s < r.full_batch_latency_s

    def test_cost(self):
        r = evaluate(LLAMA3_70B, PlanConfig("a100_80g_nvlink", 4, 3, "fp16"), WORKLOAD)
        assert r.cost_per_hour_rub == pytest.approx(12 * 190)
        assert r.cost_per_1000_rub == pytest.approx(12 * 190 / (6.0 * 3600) * 1000)
        assert r.config.total_gpus == 12

    def test_max_batch_caps_the_batch(self):
        r = evaluate(LLAMA3_70B, PlanConfig("h100_80g_nvlink", 4, 1, "fp8"), WORKLOAD, max_batch=8)
        assert r.max_batch == 8

    def test_kv_limits_the_batch(self):
        r = evaluate(LLAMA3_70B, PlanConfig("h100_80g_nvlink", 2, 1, "fp16"), WORKLOAD)
        mem = memory_fit(LLAMA3_70B, H100_NV, 2, "fp16", context_tokens=1800)
        assert r.max_batch == mem.max_seqs < 64

    def test_load_and_slo_flags(self):
        cfg = PlanConfig("h100_80g_nvlink", 4, 1, "fp8")
        base = evaluate(LLAMA3_70B, cfg, WORKLOAD)
        capacity = base.fleet_rps
        busy = replace(WORKLOAD, target_rps=capacity * 0.7 + 0.01)
        calm = replace(WORKLOAD, target_rps=capacity * 0.7 - 0.01)
        assert evaluate(LLAMA3_70B, cfg, busy).meets_load is False
        assert evaluate(LLAMA3_70B, cfg, calm).meets_load is True
        strict = replace(WORKLOAD, latency_slo_s=base.full_batch_latency_s - 0.01)
        loose = replace(WORKLOAD, latency_slo_s=base.full_batch_latency_s + 0.01)
        assert evaluate(LLAMA3_70B, cfg, strict).meets_slo is False
        assert evaluate(LLAMA3_70B, cfg, loose).meets_slo is True
        tight_ttft = replace(WORKLOAD, ttft_slo_s=base.ttft_s - 0.001)
        assert evaluate(LLAMA3_70B, cfg, tight_ttft).meets_slo is False

    def test_rps_per_gpu(self):
        r = evaluate(LLAMA3_70B, PlanConfig("h100_80g_nvlink", 2, 4, "fp8"), WORKLOAD)
        assert r.rps_per_gpu == pytest.approx(r.fleet_rps / 8)

    def test_errors(self):
        with pytest.raises(ValueError):
            evaluate(LLAMA3_70B, PlanConfig("no_such_gpu", 2, 1, "fp16"), WORKLOAD)
        with pytest.raises(ValueError):
            evaluate(LLAMA3_70B, PlanConfig("a100_80g_nvlink", 2, 1, "fp8"), WORKLOAD)
        with pytest.raises(ValueError):
            evaluate(LLAMA3_70B, PlanConfig("a100_80g_nvlink", 3, 1, "fp16"), WORKLOAD)
        with pytest.raises(ValueError):
            evaluate(LLAMA3_70B, PlanConfig("a100_80g_nvlink", 2, 1, "fp16"), WORKLOAD, max_batch=0)
        with pytest.raises(ValueError):
            evaluate(LLAMA3_70B, PlanConfig("a100_80g_nvlink", 2, 1, "fp16"), WORKLOAD, target_utilization=0)


@pytest.mark.unit
class TestReplicasNeeded:
    def test_minimal_replicas_meet_load(self):
        n = replicas_needed(LLAMA3_70B, "h100_80g_nvlink", 4, "fp8", WORKLOAD)
        assert n is not None and n >= 1
        assert evaluate(LLAMA3_70B, PlanConfig("h100_80g_nvlink", 4, n, "fp8"), WORKLOAD).meets_load
        if n > 1:
            assert not evaluate(LLAMA3_70B, PlanConfig("h100_80g_nvlink", 4, n - 1, "fp8"), WORKLOAD).meets_load

    def test_scales_with_load(self):
        low = replicas_needed(LLAMA3_70B, "a100_80g_nvlink", 4, "fp16", replace(WORKLOAD, target_rps=1.0))
        high = replicas_needed(LLAMA3_70B, "a100_80g_nvlink", 4, "fp16", replace(WORKLOAD, target_rps=20.0))
        assert low is not None and high is not None and high > low

    def test_at_least_one_replica(self):
        assert replicas_needed(LLAMA3_8B, "h100_80g_nvlink", 1, "fp16", replace(SMALL, target_rps=0.01)) == 1

    def test_none_when_model_does_not_fit(self):
        assert replicas_needed(LLAMA3_70B, "l4_24g", 1, "fp16", WORKLOAD) is None

    def test_invalid_combination_raises(self):
        with pytest.raises(ValueError):
            replicas_needed(LLAMA3_70B, "a100_80g_nvlink", 3, "fp16", WORKLOAD)


@pytest.mark.unit
class TestEnumerate:
    def test_skips_impossible_combinations(self):
        plans = enumerate_plans(LLAMA3_70B, WORKLOAD)
        assert plans
        keys = {(p.config.gpu, p.config.tp, p.config.fmt) for p in plans}
        assert ("a100_80g_nvlink", 4, "fp8") not in keys  # нет fp8
        assert ("l4_24g", 1, "fp16") not in keys  # не помещается
        assert all(p.fits for p in plans)
        assert all(p.config.tp in (1, 2, 4, 8) for p in plans)

    def test_each_plan_has_minimal_replicas(self):
        for p in enumerate_plans(LLAMA3_70B, WORKLOAD):
            assert p.meets_load
            if p.config.replicas > 1:
                fewer = evaluate(LLAMA3_70B, replace(p.config, replicas=p.config.replicas - 1), WORKLOAD)
                assert not fewer.meets_load

    def test_sorted_by_cost_then_latency(self):
        plans = enumerate_plans(LLAMA3_70B, WORKLOAD)
        keys = [(p.cost_per_1000_rub, p.full_batch_latency_s) for p in plans]
        assert keys == sorted(keys)

    def test_is_deterministic(self):
        a = enumerate_plans(LLAMA3_70B, WORKLOAD)
        b = enumerate_plans(LLAMA3_70B, WORKLOAD)
        assert [p.config for p in a] == [p.config for p in b]

    def test_restricting_the_search_space(self):
        plans = enumerate_plans(
            LLAMA3_70B, WORKLOAD, gpus={"a100_80g_nvlink": A100}, tps=(2, 4), fmts=("fp16",)
        )
        assert {(p.config.tp, p.config.fmt) for p in plans} == {(2, "fp16"), (4, "fp16")}

    def test_small_model_fits_cheap_cards(self):
        plans = enumerate_plans(LLAMA3_8B, SMALL)
        assert any(p.config.gpu == "l4_24g" and p.config.tp == 1 for p in plans)
        assert cheapest(plans) is not None

    def test_custom_gpu_table(self):
        tiny = {"x": GpuSpec("x", 4, 500, 50, 10, 20, 10, False)}
        assert enumerate_plans(LLAMA3_70B, WORKLOAD, gpus=tiny) == []


@pytest.mark.unit
class TestPareto:
    def test_dominated_option_is_dropped(self):
        a = make_result("a", cost_1000=10, lat=5)
        b = make_result("b", cost_1000=12, lat=6)  # дороже и медленнее
        c = make_result("c", cost_1000=15, lat=3)  # дороже, но быстрее
        front = pareto_front([b, c, a])
        assert [r.config.gpu for r in front] == ["a", "c"]

    def test_infeasible_are_ignored(self):
        good = make_result("good", cost_1000=20, lat=9)
        fake = make_result("fake", cost_1000=1, lat=1, feasible=False)
        assert [r.config.gpu for r in pareto_front([fake, good])] == ["good"]

    def test_equal_points_are_kept_and_empty_input(self):
        a = make_result("a", cost_1000=10, lat=5)
        b = make_result("b", cost_1000=10, lat=5)
        assert len(pareto_front([a, b])) == 2
        assert pareto_front([]) == []

    def test_same_cost_lower_latency_wins(self):
        a = make_result("a", cost_1000=10, lat=5)
        b = make_result("b", cost_1000=10, lat=4)
        assert [r.config.gpu for r in pareto_front([a, b])] == ["b"]

    def test_front_is_sorted_by_cost(self):
        rs = [make_result(str(i), cost_1000=c, lat=l) for i, (c, l) in enumerate([(30, 1), (10, 9), (20, 4)])]
        costs = [r.cost_per_1000_rub for r in pareto_front(rs)]
        assert costs == [10, 20, 30]

    def test_real_plans_front_properties(self):
        plans = enumerate_plans(LLAMA3_70B, WORKLOAD)
        front = pareto_front(plans)
        feasible = [p for p in plans if p.feasible]
        assert front and set(map(id, front)) <= set(map(id, feasible))
        for f in front:
            for o in feasible:
                assert not (
                    o.cost_per_1000_rub <= f.cost_per_1000_rub
                    and o.full_batch_latency_s <= f.full_batch_latency_s
                    and (o.cost_per_1000_rub < f.cost_per_1000_rub or o.full_batch_latency_s < f.full_batch_latency_s)
                )
        lats = [f.full_batch_latency_s for f in front]
        assert lats == sorted(lats, reverse=True)  # дороже -> быстрее


@pytest.mark.unit
class TestCheapest:
    def test_picks_lowest_hourly_cost_among_feasible(self):
        a = make_result("a", cost_hour=500, lat=5)
        b = make_result("b", cost_hour=300, lat=9)
        c = make_result("c", cost_hour=100, lat=1, feasible=False)
        assert cheapest([a, b, c]).config.gpu == "b"

    def test_tie_goes_to_lower_latency(self):
        a = make_result("a", cost_hour=300, lat=9)
        b = make_result("b", cost_hour=300, lat=5)
        assert cheapest([a, b]).config.gpu == "b"

    def test_none_without_feasible(self):
        assert cheapest([make_result(feasible=False)]) is None
        assert cheapest([]) is None


@pytest.mark.unit
class TestTpVsReplicas:
    def test_enumerates_divisors(self):
        rs = compare_tp_vs_replicas(LLAMA3_70B, "h100_80g_pcie", "fp8", 8, WORKLOAD)
        assert [(r.config.tp, r.config.replicas) for r in rs] == [(1, 8), (2, 4), (4, 2), (8, 1)]
        assert all(r.config.total_gpus == 8 for r in rs)

    def test_skips_tp_invalid_for_model(self):
        rs = compare_tp_vs_replicas(LLAMA3_70B, "h100_80g_pcie", "fp8", 6, WORKLOAD)
        assert [r.config.tp for r in rs] == [1, 2]  # 3 и 6 не делят 64 головы

    def test_tp_over_node_limit_is_skipped(self):
        rs = compare_tp_vs_replicas(LLAMA3_8B, "h100_80g_nvlink", "fp16", 16, SMALL)
        assert [r.config.tp for r in rs] == [1, 2, 4, 8]

    def test_story_pcie_tp8_loses_per_gpu_throughput(self):
        rs = {r.config.tp: r for r in compare_tp_vs_replicas(LLAMA3_70B, "h100_80g_pcie", "fp8", 8, WORKLOAD)}
        assert rs[8].rps_per_gpu * 1.8 < rs[2].rps_per_gpu
        # зато задержка одного запроса у TP=8 самая низкая
        assert rs[8].idle_latency_s < rs[2].idle_latency_s < rs[1].idle_latency_s

    def test_nvlink_softens_the_penalty(self):
        pcie = {r.config.tp: r for r in compare_tp_vs_replicas(LLAMA3_70B, "h100_80g_pcie", "fp8", 8, WORKLOAD)}
        nvl = {r.config.tp: r for r in compare_tp_vs_replicas(LLAMA3_70B, "h100_80g_nvlink", "fp8", 8, WORKLOAD)}
        assert nvl[8].rps_per_gpu / nvl[2].rps_per_gpu > pcie[8].rps_per_gpu / pcie[2].rps_per_gpu
        assert nvl[8].rps_per_gpu > pcie[8].rps_per_gpu

    def test_errors(self):
        with pytest.raises(ValueError):
            compare_tp_vs_replicas(LLAMA3_70B, "h100_80g_pcie", "fp8", 0, WORKLOAD)
        with pytest.raises(ValueError):
            compare_tp_vs_replicas(LLAMA3_70B, "nope", "fp8", 8, WORKLOAD)
        with pytest.raises(ValueError):
            compare_tp_vs_replicas(LLAMA3_70B, "a100_80g_pcie", "fp8", 8, WORKLOAD)


@pytest.mark.unit
class TestMhaModel:
    def test_mha_kv_is_four_times_larger_than_gqa(self):
        gqa = kv_bytes_per_token_per_gpu(LLAMA3_8B, 1)
        mha = kv_bytes_per_token_per_gpu(LLAMA2_7B_MHA, 1)
        assert mha == 4 * gqa
