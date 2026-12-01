import dataclasses

import pytest

from app.llm.hardware import (
    BOUND_COMPUTE,
    BOUND_MEMORY,
    DEVICES,
    KIND_CPU,
    KIND_GPU,
    DecodeEstimate,
    Device,
    PrefillEstimate,
    calibrate_bandwidth_efficiency,
    decode_estimate,
    fit_report,
    implied_bandwidth_gb_s,
    max_gpu_layers,
    offload_decode_tokens_per_s,
    prefill_estimate,
    request_latency,
)
from app.llm.kv_cache import LLAMA2_7B_MHA, LLAMA3_8B, LLAMA3_70B, kv_bytes_per_token
from app.llm.quantization import decode_tokens_per_s_upper_bound, weights_bytes

GIB = 2**30

# Учебное устройство с круглыми числами: 1000 ГБ/с, 100 TFLOPS, без потерь.
IDEAL = Device("ideal", KIND_GPU, 24.0, 1000.0, 100.0, bandwidth_efficiency=1.0, compute_efficiency=1.0)
CPU = DEVICES["cpu_64c_ddr4_8ch"]
GPU = DEVICES["rtx_4090"]

W16 = weights_bytes(LLAMA3_8B.n_params, "fp16")  # 16 060 000 000
W4 = weights_bytes(LLAMA3_8B.n_params, "gguf_q4_k_m")


@pytest.mark.unit
class TestDevice:
    def test_presets_are_valid(self):
        assert {"cpu_64c_ddr4_8ch", "rtx_4090", "a100_80g", "m2_ultra"} <= set(DEVICES)
        assert DEVICES["cpu_64c_ddr4_8ch"].kind == KIND_CPU
        # GPU по пропускной способности памяти на порядок быстрее CPU-сервера
        assert GPU.bandwidth_gb_s > 4 * CPU.bandwidth_gb_s

    def test_effective_values(self):
        d = Device("d", KIND_CPU, 64, 200.0, 4.0, bandwidth_efficiency=0.5, compute_efficiency=0.25)
        assert d.effective_bandwidth_bytes_s == pytest.approx(100e9)
        assert d.effective_flops == pytest.approx(1e12)

    def test_validation(self):
        with pytest.raises(ValueError):
            Device("d", "tpu", 1, 1, 1)
        with pytest.raises(ValueError):
            Device("d", KIND_CPU, 0, 1, 1)
        with pytest.raises(ValueError):
            Device("d", KIND_CPU, 1, 1, 1, bandwidth_efficiency=1.5)


@pytest.mark.unit
class TestDecode:
    def test_memory_bound_formula(self):
        est = decode_estimate(IDEAL, LLAMA3_8B, "fp16")
        assert isinstance(est, DecodeEstimate)
        assert est.bound == BOUND_MEMORY
        assert est.bytes_per_step == W16
        assert est.step_s == pytest.approx(W16 / 1e12)
        assert est.tokens_per_s_per_stream == pytest.approx(1e12 / W16)
        assert est.tokens_per_s_total == pytest.approx(est.tokens_per_s_per_stream)

    def test_matches_upper_bound_from_quantization_lesson(self):
        est = decode_estimate(IDEAL, LLAMA3_8B, "gguf_q4_k_m")
        assert est.tokens_per_s_per_stream == pytest.approx(decode_tokens_per_s_upper_bound(W4, 1000.0))

    def test_quantization_speeds_up_by_size_ratio(self):
        fp16 = decode_estimate(CPU, LLAMA3_8B, "fp16").tokens_per_s_per_stream
        q4 = decode_estimate(CPU, LLAMA3_8B, "gguf_q4_k_m").tokens_per_s_per_stream
        assert q4 / fp16 == pytest.approx(W16 / W4)
        # урок: одной пропускной способностью объясняется ускорение в ~3,3 раза, а не в 9
        assert 3.2 < q4 / fp16 < 3.3

    def test_efficiency_scales_speed(self):
        half = dataclasses.replace(IDEAL, bandwidth_efficiency=0.5)
        full = decode_estimate(IDEAL, LLAMA3_8B, "fp16").tokens_per_s_per_stream
        assert decode_estimate(half, LLAMA3_8B, "fp16").tokens_per_s_per_stream == pytest.approx(full / 2)

    def test_context_adds_kv_reads(self):
        base = decode_estimate(IDEAL, LLAMA3_8B, "gguf_q4_k_m")
        long = decode_estimate(IDEAL, LLAMA3_8B, "gguf_q4_k_m", context_tokens=4000)
        assert long.bytes_per_step == W4 + 4000 * kv_bytes_per_token(LLAMA3_8B)
        assert long.tokens_per_s_per_stream < base.tokens_per_s_per_stream

    def test_kv_dtype_matters(self):
        fp16 = decode_estimate(IDEAL, LLAMA3_8B, "gguf_q4_k_m", context_tokens=4000, kv_bytes_per_elem=2.0)
        fp8 = decode_estimate(IDEAL, LLAMA3_8B, "gguf_q4_k_m", context_tokens=4000, kv_bytes_per_elem=1.0)
        assert fp8.bytes_per_step == W4 + 4000 * kv_bytes_per_token(LLAMA3_8B, 1.0)
        assert fp8.step_s < fp16.step_s

    def test_mha_reads_more_kv_than_gqa(self):
        gqa = decode_estimate(IDEAL, LLAMA3_8B, "gguf_q4_k_m", context_tokens=8000)
        mha = decode_estimate(IDEAL, LLAMA2_7B_MHA, "gguf_q4_k_m", context_tokens=8000)
        extra_gqa = gqa.bytes_per_step - weights_bytes(LLAMA3_8B.n_params, "gguf_q4_k_m")
        extra_mha = mha.bytes_per_step - weights_bytes(LLAMA2_7B_MHA.n_params, "gguf_q4_k_m")
        assert extra_mha == 4 * extra_gqa

    def test_batch_shares_weight_reads(self):
        one = decode_estimate(IDEAL, LLAMA3_8B, "fp16", batch=1)
        eight = decode_estimate(IDEAL, LLAMA3_8B, "fp16", batch=8)
        assert eight.step_s == pytest.approx(one.step_s)  # без KV веса читаются один раз
        assert eight.tokens_per_s_total == pytest.approx(8 * one.tokens_per_s_total)
        assert eight.tokens_per_s_per_stream == pytest.approx(one.tokens_per_s_per_stream)

    def test_batch_with_context_pays_for_kv_of_every_sequence(self):
        one = decode_estimate(IDEAL, LLAMA3_8B, "gguf_q4_k_m", context_tokens=2000, batch=1)
        four = decode_estimate(IDEAL, LLAMA3_8B, "gguf_q4_k_m", context_tokens=2000, batch=4)
        assert four.bytes_per_step == W4 + 4 * 2000 * kv_bytes_per_token(LLAMA3_8B)
        assert four.tokens_per_s_per_stream < one.tokens_per_s_per_stream
        assert four.tokens_per_s_total > one.tokens_per_s_total

    def test_compute_bound_roofline(self):
        weak = dataclasses.replace(IDEAL, compute_tflops=0.5)  # 2*8.03e9 / 0.5e12 = 0.03212 с > 0.01606 с
        est = decode_estimate(weak, LLAMA3_8B, "fp16")
        assert est.bound == BOUND_COMPUTE
        assert est.step_s == pytest.approx(2 * LLAMA3_8B.n_params / 0.5e12)
        big_batch = decode_estimate(weak, LLAMA3_8B, "fp16", batch=4)
        assert big_batch.step_s == pytest.approx(4 * est.step_s)

    def test_validation(self):
        with pytest.raises(ValueError):
            decode_estimate(IDEAL, LLAMA3_8B, "fp32")
        with pytest.raises(ValueError):
            decode_estimate(IDEAL, LLAMA3_8B, "fp16", batch=0)
        with pytest.raises(ValueError):
            decode_estimate(IDEAL, LLAMA3_8B, "fp16", context_tokens=-1)


@pytest.mark.unit
class TestPrefill:
    def test_compute_bound_formula(self):
        est = prefill_estimate(IDEAL, LLAMA3_8B, "fp16", 1000)
        assert isinstance(est, PrefillEstimate)
        assert est.bound == BOUND_COMPUTE
        assert est.time_s == pytest.approx(2 * LLAMA3_8B.n_params * 1000 / 100e12)
        assert est.tokens_per_s == pytest.approx(1000 / est.time_s)

    def test_prefill_much_faster_than_decode_per_token(self):
        pre = prefill_estimate(GPU, LLAMA3_8B, "gguf_q4_k_m", 1000).tokens_per_s
        dec = decode_estimate(GPU, LLAMA3_8B, "gguf_q4_k_m").tokens_per_s_per_stream
        assert pre > 10 * dec

    def test_quantization_does_not_speed_up_compute_bound_prefill(self):
        fp16 = prefill_estimate(CPU, LLAMA3_8B, "fp16", 1000)
        q4 = prefill_estimate(CPU, LLAMA3_8B, "gguf_q4_k_m", 1000)
        assert fp16.bound == q4.bound == BOUND_COMPUTE
        assert q4.time_s == pytest.approx(fp16.time_s)

    def test_cpu_prefill_is_the_ttft_problem(self):
        est = prefill_estimate(CPU, LLAMA3_8B, "gguf_q4_k_m", 1000)
        assert est.time_s == pytest.approx(8.03, rel=0.01)
        assert prefill_estimate(GPU, LLAMA3_8B, "gguf_q4_k_m", 1000).time_s < 0.3

    def test_weights_are_read_once_per_batch_of_tokens(self):
        fast = dataclasses.replace(IDEAL, compute_tflops=1e9)  # вычисления бесплатны
        one = prefill_estimate(fast, LLAMA3_8B, "fp16", 500, batch_tokens=512)
        three = prefill_estimate(fast, LLAMA3_8B, "fp16", 1025, batch_tokens=512)
        assert one.bound == three.bound == BOUND_MEMORY
        assert one.time_s == pytest.approx(W16 / 1e12)
        assert three.time_s == pytest.approx(3 * W16 / 1e12)

    def test_validation(self):
        with pytest.raises(ValueError):
            prefill_estimate(IDEAL, LLAMA3_8B, "fp16", 0)
        with pytest.raises(ValueError):
            prefill_estimate(IDEAL, LLAMA3_8B, "fp16", 10, batch_tokens=0)
        with pytest.raises(ValueError):
            prefill_estimate(IDEAL, LLAMA3_8B, "nope", 10)


@pytest.mark.unit
class TestRequestLatency:
    def test_ttft_is_prefill_and_first_token_is_free(self):
        pre = PrefillEstimate(time_s=2.0, tokens_per_s=500.0, bound=BOUND_COMPUTE)
        dec = DecodeEstimate(step_s=0.1, tokens_per_s_per_stream=10.0, tokens_per_s_total=10.0,
                             bytes_per_step=1, bound=BOUND_MEMORY)
        lat = request_latency(pre, dec, 1)
        assert lat.ttft_s == 2.0
        assert lat.total_s == 2.0
        lat = request_latency(pre, dec, 101)
        assert lat.ttft_s == 2.0
        assert lat.total_s == pytest.approx(2.0 + 100 * 0.1)

    def test_story_answer_of_300_tokens(self):
        pre = PrefillEstimate(time_s=0.0, tokens_per_s=1.0, bound=BOUND_COMPUTE)
        slow = DecodeEstimate(1 / 1.5, 1.5, 1.5, 1, BOUND_MEMORY)
        fast = DecodeEstimate(1 / 14, 14.0, 14.0, 1, BOUND_MEMORY)
        assert request_latency(pre, slow, 300).total_s == pytest.approx(299 / 1.5)  # больше 3 минут
        assert request_latency(pre, fast, 300).total_s == pytest.approx(299 / 14)  # около 21 с

    def test_validation(self):
        pre = PrefillEstimate(1.0, 1.0, BOUND_COMPUTE)
        dec = DecodeEstimate(0.1, 10.0, 10.0, 1, BOUND_MEMORY)
        with pytest.raises(ValueError):
            request_latency(pre, dec, 0)


@pytest.mark.unit
class TestFit:
    def test_llama3_8b_fp16_four_slots_on_4090(self):
        r = fit_report(GPU, LLAMA3_8B, "fp16", context_tokens=8192, n_slots=4)
        assert r.fits
        assert r.kv_gib == pytest.approx(4.0)  # 4 слота x 8192 токена x 128 КиБ
        assert r.weights_gib == pytest.approx(14.957, abs=0.001)
        assert r.required_gib == pytest.approx((14.957 + 4.0) * 1.1, abs=0.01)
        assert r.available_gib == 24.0

    def test_mha_model_does_not_fit_where_gqa_does(self):
        gqa = fit_report(GPU, LLAMA3_8B, "fp16", context_tokens=8192, n_slots=4)
        mha = fit_report(GPU, LLAMA2_7B_MHA, "fp16", context_tokens=8192, n_slots=4)
        assert gqa.fits and not mha.fits
        assert mha.kv_gib == pytest.approx(16.0)
        # квантование весов возвращает MHA-модель в память, но KV остаётся 16 ГиБ
        q4 = fit_report(GPU, LLAMA2_7B_MHA, "gguf_q4_k_m", context_tokens=8192, n_slots=4)
        assert q4.fits and q4.kv_gib == pytest.approx(16.0)

    def test_slots_multiply_kv(self):
        one = fit_report(GPU, LLAMA3_8B, "gguf_q4_k_m", context_tokens=8192, n_slots=1)
        four = fit_report(GPU, LLAMA3_8B, "gguf_q4_k_m", context_tokens=8192, n_slots=4)
        assert one.kv_gib == pytest.approx(1.0)
        assert four.kv_gib == pytest.approx(4.0)

    def test_reserve_reduces_available_memory(self):
        free = fit_report(GPU, LLAMA3_8B, "fp16", context_tokens=8192, n_slots=4)
        shared = fit_report(GPU, LLAMA3_8B, "fp16", context_tokens=8192, n_slots=4, reserve_gib=4.0)
        assert shared.available_gib == 20.0
        assert free.fits and not shared.fits  # требуется около 20,85 ГиБ
        assert shared.max_total_context_tokens < free.max_total_context_tokens

    def test_overhead_ratio(self):
        r0 = fit_report(GPU, LLAMA3_8B, "gguf_q4_k_m", context_tokens=1000, overhead_ratio=0.0)
        assert r0.required_gib == pytest.approx(r0.weights_gib + r0.kv_gib)

    def test_max_context_is_consistent_with_fits(self):
        base = fit_report(GPU, LLAMA3_8B, "fp16", context_tokens=1)
        assert base.max_total_context_tokens == pytest.approx(56206, abs=2)
        n = base.max_total_context_tokens
        assert fit_report(GPU, LLAMA3_8B, "fp16", context_tokens=n - 1000).fits
        assert not fit_report(GPU, LLAMA3_8B, "fp16", context_tokens=n + 1000).fits

    def test_max_context_per_slot_splits_the_pool(self):
        r = fit_report(GPU, LLAMA3_8B, "fp16", context_tokens=4096, n_slots=4)
        assert r.max_total_context_tokens == pytest.approx(56206, abs=2)  # не зависит от слотов
        assert r.max_context_per_slot == r.max_total_context_tokens // 4

    def test_weights_do_not_fit(self):
        r = fit_report(GPU, LLAMA3_70B, "gguf_q4_k_m", context_tokens=8192)
        assert not r.fits
        assert r.max_total_context_tokens == 0 and r.max_context_per_slot == 0

    def test_validation(self):
        with pytest.raises(ValueError):
            fit_report(GPU, LLAMA3_8B, "fp16", context_tokens=0)
        with pytest.raises(ValueError):
            fit_report(GPU, LLAMA3_8B, "fp16", context_tokens=10, n_slots=0)
        with pytest.raises(ValueError):
            fit_report(GPU, LLAMA3_8B, "fp16", context_tokens=10, reserve_gib=24.0)
        with pytest.raises(ValueError):
            fit_report(GPU, LLAMA3_8B, "bad", context_tokens=10)


@pytest.mark.unit
class TestOffload:
    def test_everything_fits_all_layers_on_gpu(self):
        n = max_gpu_layers(GPU, LLAMA3_8B, "gguf_q4_k_m", context_tokens=8192, n_slots=4)
        assert n == LLAMA3_8B.n_layers == 32

    def test_70b_on_24_gib_takes_half_of_layers(self):
        n = max_gpu_layers(GPU, LLAMA3_70B, "gguf_q4_k_m", context_tokens=8192)
        assert n == 40  # 46,96 ГиБ на 80 слоёв = 0,587 ГиБ на слой, 24 / 0,587 = 40,9

    def test_context_and_reserve_take_layers_away(self):
        base = max_gpu_layers(GPU, LLAMA3_70B, "gguf_q4_k_m", context_tokens=8192)
        longer = max_gpu_layers(GPU, LLAMA3_70B, "gguf_q4_k_m", context_tokens=32768)
        reserved = max_gpu_layers(GPU, LLAMA3_70B, "gguf_q4_k_m", context_tokens=8192, reserve_gib=6.0)
        assert longer < base
        assert reserved < base

    def test_no_room_for_a_single_layer(self):
        tiny = Device("tiny", KIND_GPU, 0.1, 100.0, 1.0)
        assert max_gpu_layers(tiny, LLAMA3_8B, "gguf_q4_k_m", context_tokens=4096) == 0

    def test_offload_endpoints_match_pure_devices(self):
        cpu_only = offload_decode_tokens_per_s(GPU, CPU, LLAMA3_70B, "gguf_q4_k_m", 0)
        gpu_only = offload_decode_tokens_per_s(GPU, CPU, LLAMA3_70B, "gguf_q4_k_m", 80)
        assert cpu_only == pytest.approx(decode_estimate(CPU, LLAMA3_70B, "gguf_q4_k_m").tokens_per_s_per_stream)
        assert gpu_only == pytest.approx(decode_estimate(GPU, LLAMA3_70B, "gguf_q4_k_m").tokens_per_s_per_stream)

    def test_offload_is_harmonic_not_linear(self):
        sg = decode_estimate(GPU, LLAMA3_70B, "gguf_q4_k_m").step_s
        sc = decode_estimate(CPU, LLAMA3_70B, "gguf_q4_k_m").step_s
        half = offload_decode_tokens_per_s(GPU, CPU, LLAMA3_70B, "gguf_q4_k_m", 40)
        assert half == pytest.approx(1 / (0.5 * sg + 0.5 * sc))
        cpu_only = offload_decode_tokens_per_s(GPU, CPU, LLAMA3_70B, "gguf_q4_k_m", 0)
        assert half / cpu_only < 2.0  # половина слоёв на GPU даёт меньше чем двукратный выигрыш

    def test_more_layers_on_gpu_is_never_slower(self):
        speeds = [offload_decode_tokens_per_s(GPU, CPU, LLAMA3_70B, "gguf_q4_k_m", k) for k in range(0, 81, 10)]
        assert speeds == sorted(speeds)

    def test_context_slows_offload(self):
        short = offload_decode_tokens_per_s(GPU, CPU, LLAMA3_70B, "gguf_q4_k_m", 40)
        long = offload_decode_tokens_per_s(GPU, CPU, LLAMA3_70B, "gguf_q4_k_m", 40, context_tokens=8000)
        assert long < short

    def test_validation(self):
        with pytest.raises(ValueError):
            offload_decode_tokens_per_s(GPU, CPU, LLAMA3_8B, "fp16", 33)
        with pytest.raises(ValueError):
            offload_decode_tokens_per_s(GPU, CPU, LLAMA3_8B, "fp16", -1)


@pytest.mark.unit
class TestCalibration:
    def test_implied_bandwidth_from_story_numbers(self):
        assert implied_bandwidth_gb_s(1.5, W16) == pytest.approx(24.09)
        assert implied_bandwidth_gb_s(14, W4) == pytest.approx(68.72, abs=0.01)
        assert implied_bandwidth_gb_s(10, W4, kv_read_bytes=1e9) == pytest.approx(10 * (W4 + 1e9) / 1e9)

    def test_story_fp16_and_q4_use_different_share_of_peak(self):
        fp16 = calibrate_bandwidth_efficiency(CPU, 1.5, LLAMA3_8B, "fp16")
        q4 = calibrate_bandwidth_efficiency(CPU, 14.0, LLAMA3_8B, "gguf_q4_k_m")
        assert fp16.bandwidth_efficiency == pytest.approx(24.09 / 204.8)
        assert q4.bandwidth_efficiency == pytest.approx(68.7167 / 204.8, abs=1e-4)
        # одной пропускной способностью памяти ускорение в 9 раз не объяснить
        assert q4.bandwidth_efficiency > 2.5 * fp16.bandwidth_efficiency

    def test_calibrated_device_reproduces_measurement(self):
        cal = calibrate_bandwidth_efficiency(CPU, 14.0, LLAMA3_8B, "gguf_q4_k_m", context_tokens=2000)
        est = decode_estimate(cal, LLAMA3_8B, "gguf_q4_k_m", context_tokens=2000)
        assert est.tokens_per_s_per_stream == pytest.approx(14.0)

    def test_returns_new_device_and_keeps_other_fields(self):
        cal = calibrate_bandwidth_efficiency(CPU, 14.0, LLAMA3_8B, "gguf_q4_k_m")
        assert cal is not CPU
        assert CPU.bandwidth_efficiency == 0.6
        assert (cal.name, cal.memory_gib, cal.bandwidth_gb_s, cal.compute_tflops, cal.compute_efficiency) == (
            CPU.name, CPU.memory_gib, CPU.bandwidth_gb_s, CPU.compute_tflops, CPU.compute_efficiency)

    def test_measurement_above_peak_is_rejected(self):
        with pytest.raises(ValueError):
            calibrate_bandwidth_efficiency(CPU, 100.0, LLAMA3_8B, "gguf_q4_k_m")  # 491 ГБ/с при пике 204,8

    def test_validation(self):
        with pytest.raises(ValueError):
            implied_bandwidth_gb_s(0, W4)
        with pytest.raises(ValueError):
            implied_bandwidth_gb_s(10, 0)
        with pytest.raises(ValueError):
            calibrate_bandwidth_efficiency(CPU, 10.0, LLAMA3_8B, "bad")
