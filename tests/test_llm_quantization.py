import math

import numpy as np
import pytest

from app.llm.quantization import (
    EXPERIMENTAL,
    FORMATS,
    GIB,
    HARDWARE,
    NATIVE,
    RUNTIMES,
    UNSUPPORTED,
    WEIGHT_ONLY,
    NoFeasibleFormat,
    QuantError,
    bits_per_weight,
    choose_format,
    decode_tokens_per_s_upper_bound,
    dequantize,
    effective_bits_per_weight,
    error_by_block_size,
    error_metrics,
    make_outlier_weights,
    memory_required,
    qrange,
    quantize,
    support,
    weights_bytes,
)

B70 = 70_000_000_000


@pytest.mark.unit
class TestQrangeAndBits:
    def test_symmetric_ranges(self):
        assert qrange(8, True) == (-127, 127)
        assert qrange(4, True) == (-7, 7)

    def test_asymmetric_ranges(self):
        assert qrange(8, False) == (0, 255)
        assert qrange(4, False) == (0, 15)

    def test_unsupported_bits(self):
        with pytest.raises(ValueError):
            qrange(5, True)

    def test_effective_bits_match_real_formats(self):
        # Q8_0: 32 весов, int8 + fp16-масштаб; Q4_0: int4 + fp16-масштаб
        assert effective_bits_per_weight(8, 32, True) == pytest.approx(8.5)
        assert effective_bits_per_weight(4, 32, True) == pytest.approx(4.5)

    def test_effective_bits_asymmetric_adds_zero_point(self):
        assert effective_bits_per_weight(4, 128, False) == pytest.approx(4 + 20 / 128)
        assert effective_bits_per_weight(4, 128, True) == pytest.approx(4 + 16 / 128)

    def test_effective_bits_bad_block(self):
        with pytest.raises(ValueError):
            effective_bits_per_weight(4, 0, True)


@pytest.mark.unit
class TestQuantize:
    def test_symmetric_int8_known_codes(self):
        w = np.array([1.27, -1.27, 0.635, 0.0], dtype=np.float32)
        qt = quantize(w, bits=8, block_size=4, symmetric=True)
        assert qt.codes.tolist() == [127, -127, 64, 0]  # 0.635 / 0.01 = 63.5 -> 64 (к чётному)
        assert qt.scales.shape == (1,)
        assert float(qt.scales[0]) == pytest.approx(0.01, rel=1e-5)
        assert qt.zero_points.tolist() == [0]

    def test_symmetric_int4_uses_only_minus7_to_7(self):
        w = make_outlier_weights(512, seed=3)
        qt = quantize(w, bits=4, block_size=32, symmetric=True)
        assert qt.codes.min() >= -7 and qt.codes.max() <= 7
        assert qt.codes.min() == -7 or qt.codes.max() == 7

    def test_asymmetric_int8_known_codes(self):
        w = np.array([0.0, 1.0, 2.0, 2.55], dtype=np.float32)
        qt = quantize(w, bits=8, block_size=4, symmetric=False)
        # диапазон [0, 2.55] -> scale 0.01, zero_point 0
        assert qt.zero_points.tolist() == [0]
        assert qt.codes.tolist() == [0, 100, 200, 255]

    def test_asymmetric_negative_range_has_zero_point(self):
        w = np.array([-1.0, -0.5, 0.0, 0.5], dtype=np.float32)
        qt = quantize(w, bits=8, block_size=4, symmetric=False)
        assert qt.codes.min() >= 0 and qt.codes.max() <= 255
        assert int(qt.zero_points[0]) == 170  # round(0 - (-1.0) / (1.5/255)) = 170
        restored = dequantize(qt)
        assert restored[2] == 0.0  # ноль представим точно

    def test_asymmetric_range_always_includes_zero(self):
        w = np.array([5.0, 6.0, 7.0, 8.0], dtype=np.float32)
        qt = quantize(w, bits=4, block_size=4, symmetric=False)
        assert int(qt.zero_points[0]) == 0
        assert float(qt.scales[0]) == pytest.approx(8.0 / 15, rel=1e-5)

    def test_all_zero_block_is_safe(self):
        w = np.zeros(10, dtype=np.float32)
        for sym in (True, False):
            qt = quantize(w, bits=4, block_size=4, symmetric=sym)
            assert np.all(np.isfinite(qt.scales))
            assert np.array_equal(dequantize(qt), w)

    def test_ragged_last_block(self):
        w = make_outlier_weights(70, seed=2)
        qt = quantize(w, bits=8, block_size=32)
        assert qt.n_blocks == 3
        assert qt.scales.shape == (3,)
        assert qt.codes.shape == (70,)
        assert dequantize(qt).shape == (70,)
        # масштаб последнего блока определяется только его 6 элементами
        assert float(qt.scales[2]) == pytest.approx(float(np.abs(w[64:]).max()) / 127, rel=1e-5)

    def test_scale_is_per_block(self):
        w = np.concatenate([np.full(32, 0.01), np.full(32, 10.0)]).astype(np.float32)
        qt = quantize(w, bits=8, block_size=32)
        assert float(qt.scales[1]) / float(qt.scales[0]) == pytest.approx(1000, rel=1e-4)

    @pytest.mark.parametrize("bits", [4, 8])
    @pytest.mark.parametrize("symmetric", [True, False])
    def test_roundtrip_error_bounded_by_half_step(self, bits, symmetric):
        w = make_outlier_weights(1000, seed=5, outlier_every=50)
        qt = quantize(w, bits=bits, block_size=64, symmetric=symmetric)
        restored = dequantize(qt)
        idx = np.arange(len(w)) // 64
        step = qt.scales[idx].astype(np.float64)
        assert np.all(np.abs(restored.astype(np.float64) - w) <= step / 2 * (1 + 1e-4) + 1e-9)
        assert restored.dtype == np.float32

    def test_codes_stay_in_range(self):
        w = make_outlier_weights(1000, seed=6, outlier_every=7)
        for bits in (4, 8):
            for sym in (True, False):
                lo, hi = qrange(bits, sym)
                qt = quantize(w, bits=bits, block_size=16, symmetric=sym)
                assert qt.codes.min() >= lo and qt.codes.max() <= hi

    def test_int8_far_better_than_int4(self):
        w = make_outlier_weights(2048, seed=7)
        e8 = error_metrics(w, dequantize(quantize(w, bits=8)))
        e4 = error_metrics(w, dequantize(quantize(w, bits=4)))
        assert e8.sqnr_db > e4.sqnr_db + 20

    def test_rounding_is_half_to_even(self):
        # 2.5 -> 2, 3.5 -> 4 при scale = 1 (max|x| = 7 при qmax = 7)
        w = np.array([7.0, 2.5, 3.5, -2.5], dtype=np.float32)
        qt = quantize(w, bits=4, block_size=4, symmetric=True)
        assert qt.codes.tolist() == [7, 2, 4, -2]

    @pytest.mark.parametrize(
        "kwargs",
        [{"bits": 5}, {"bits": 3}, {"block_size": 0}, {"block_size": -4}],
    )
    def test_bad_params(self, kwargs):
        with pytest.raises(ValueError):
            quantize(np.ones(8, dtype=np.float32), **kwargs)

    @pytest.mark.parametrize(
        "bad",
        [np.array([]), np.ones((2, 2)), np.array([1.0, np.nan]), np.array([1.0, np.inf])],
    )
    def test_bad_weights(self, bad):
        with pytest.raises(ValueError):
            quantize(bad)

    def test_input_not_mutated(self):
        w = make_outlier_weights(100, seed=8)
        before = w.copy()
        quantize(w)
        assert np.array_equal(w, before)


@pytest.mark.unit
class TestErrorMetrics:
    def test_known_values(self):
        a = np.array([1.0, 2.0, 3.0, 4.0])
        b = np.array([1.0, 2.0, 3.0, 5.0])
        m = error_metrics(a, b)
        assert isinstance(m, QuantError)
        assert m.mse == pytest.approx(0.25)
        assert m.rmse == pytest.approx(0.5)
        assert m.max_abs == pytest.approx(1.0)
        assert m.mean_abs == pytest.approx(0.25)
        assert m.sqnr_db == pytest.approx(10 * math.log10((30 / 4) / 0.25))
        assert m.cosine == pytest.approx(34 / (math.sqrt(30) * math.sqrt(39)))

    def test_identical(self):
        a = np.array([0.1, -0.2, 0.3])
        m = error_metrics(a, a.copy())
        assert m.mse == 0 and m.max_abs == 0
        assert m.sqnr_db == math.inf
        assert m.cosine == pytest.approx(1.0)

    def test_zero_vectors(self):
        z = np.zeros(4)
        assert error_metrics(z, z).cosine == 1.0
        m = error_metrics(z, np.ones(4))
        assert m.cosine == 0.0
        assert m.sqnr_db == -math.inf

    def test_shape_mismatch(self):
        with pytest.raises(ValueError):
            error_metrics(np.ones(3), np.ones(4))

    def test_float32_inputs_do_not_lose_precision(self):
        a = np.full(1000, 1e-4, dtype=np.float32)
        b = a + np.float32(1e-6)
        assert error_metrics(a, b).mse == pytest.approx(1e-12, rel=1e-3)


@pytest.mark.unit
class TestBlockSizeSweep:
    def test_smaller_blocks_are_more_accurate_with_outliers(self):
        w = make_outlier_weights(4096, seed=1, outlier_every=64)
        res = error_by_block_size(w, [32, 64, 256, 4096], bits=4)
        assert list(res) == [32, 64, 256, 4096]
        sq = [res[b].sqnr_db for b in (32, 64, 256, 4096)]
        assert sq == sorted(sq, reverse=True)
        assert sq[0] - sq[-1] > 5

    def test_asymmetric_flag_is_passed(self):
        w = make_outlier_weights(2048, seed=4)
        w = np.abs(w) + 0.5  # смещённое распределение: асимметричный режим точнее
        sym = error_by_block_size(w, [64], bits=4, symmetric=True)[64]
        asym = error_by_block_size(w, [64], bits=4, symmetric=False)[64]
        assert asym.mse < sym.mse

    def test_matches_manual_pipeline(self):
        w = make_outlier_weights(300, seed=9)
        got = error_by_block_size(w, [32], bits=8)[32]
        want = error_metrics(w, dequantize(quantize(w, bits=8, block_size=32)))
        assert got == want


@pytest.mark.unit
class TestSizing:
    def test_bits_per_weight_lookup(self):
        assert bits_per_weight("fp16") == 16.0
        assert bits_per_weight("gguf_q8_0") == 8.5
        assert bits_per_weight("gguf_q6_k") == pytest.approx(6.5625)
        assert 4.5 < bits_per_weight("gguf_q4_k_m") < 5.2

    def test_unknown_format(self):
        with pytest.raises(ValueError):
            bits_per_weight("gguf_q1_zzz")
        with pytest.raises(ValueError):
            weights_bytes(10, "nope")

    def test_weights_bytes(self):
        assert weights_bytes(B70, "fp16") == 140_000_000_000
        assert weights_bytes(B70, "gguf_q8_0") == 74_375_000_000
        assert weights_bytes(7, "gguf_q3_k_m") == math.ceil(7 * 3.91 / 8)  # округление вверх
        with pytest.raises(ValueError):
            weights_bytes(0, "fp16")

    def test_memory_required_70b_fp16(self):
        m = memory_required(B70, "fp16")
        assert m.weights_gib == pytest.approx(140e9 / GIB)
        assert m.kv_cache_gib == 0.0
        assert m.overhead_gib == pytest.approx(0.1 * 140e9 / GIB)
        assert m.total_gib == pytest.approx(1.1 * 140e9 / GIB)

    def test_memory_required_with_kv_cache(self):
        kv = 20 * GIB
        m = memory_required(B70, "fp8", kv_cache_bytes=kv, overhead_ratio=0.2)
        assert m.weights_gib == pytest.approx(70e9 / GIB)
        assert m.kv_cache_gib == pytest.approx(20.0)
        assert m.overhead_gib == pytest.approx(0.2 * (70e9 / GIB + 20))
        assert m.total_gib == pytest.approx(m.weights_gib + m.kv_cache_gib + m.overhead_gib)

    def test_fits(self):
        m = memory_required(B70, "fp16")
        assert not m.fits(96)
        assert m.fits(m.total_gib)

    @pytest.mark.parametrize("kwargs", [{"kv_cache_bytes": -1}, {"overhead_ratio": -0.1}, {"overhead_ratio": 1.5}])
    def test_memory_bad_args(self, kwargs):
        with pytest.raises(ValueError):
            memory_required(B70, "fp16", **kwargs)

    def test_decode_upper_bound(self):
        # 8B в fp16 = 16 ГБ при 960 ГБ/с -> 60 токенов/с
        assert decode_tokens_per_s_upper_bound(16_000_000_000, 960) == pytest.approx(60.0)
        # вдвое меньше веса -> вдвое выше потолок
        assert decode_tokens_per_s_upper_bound(8_000_000_000, 960) == pytest.approx(120.0)
        with pytest.raises(ValueError):
            decode_tokens_per_s_upper_bound(0, 960)
        with pytest.raises(ValueError):
            decode_tokens_per_s_upper_bound(1, 0)


@pytest.mark.unit
class TestSupportMatrix:
    @pytest.mark.parametrize("fmt", [f for f, q in FORMATS.items() if q.family in ("none", "gguf")])
    @pytest.mark.parametrize("runtime", ["ollama", "llamacpp"])
    @pytest.mark.parametrize("hw", HARDWARE)
    def test_gguf_native_everywhere_in_llamacpp_family(self, fmt, runtime, hw):
        assert support(fmt, runtime, hw) == NATIVE

    @pytest.mark.parametrize("fmt", ["gptq_int4", "awq_int4", "fp8", "int8_w8a8", "bnb_nf4"])
    @pytest.mark.parametrize("runtime", ["ollama", "llamacpp"])
    def test_non_gguf_unsupported_in_ollama_llamacpp(self, fmt, runtime):
        for hw in HARDWARE:
            assert support(fmt, runtime, hw) == UNSUPPORTED

    def test_vllm_needs_nvidia_gpu(self):
        for fmt in FORMATS:
            for hw in ("cpu", "apple_silicon"):
                assert support(fmt, "vllm", hw) == UNSUPPORTED

    def test_fp8_hardware_support(self):
        assert support("fp8", "vllm", "nvidia_hopper") == NATIVE
        assert support("fp8", "vllm", "nvidia_ada") == NATIVE
        assert support("fp8", "vllm", "nvidia_ampere") == WEIGHT_ONLY

    @pytest.mark.parametrize("fmt", ["fp16", "gptq_int4", "awq_int4", "int8_w8a8"])
    def test_vllm_native_formats(self, fmt):
        for hw in ("nvidia_ampere", "nvidia_ada", "nvidia_hopper"):
            assert support(fmt, "vllm", hw) == NATIVE

    def test_vllm_gguf_experimental_and_bnb_weight_only(self):
        assert support("gguf_q4_k_m", "vllm", "nvidia_ada") == EXPERIMENTAL
        assert support("bnb_nf4", "vllm", "nvidia_ada") == WEIGHT_ONLY

    def test_unknown_names(self):
        with pytest.raises(ValueError):
            support("nope", "vllm", "nvidia_ada")
        with pytest.raises(ValueError):
            support("fp16", "tgi", "nvidia_ada")
        with pytest.raises(ValueError):
            support("fp16", "vllm", "tpu")

    def test_every_triple_returns_known_level(self):
        levels = {NATIVE, WEIGHT_ONLY, EXPERIMENTAL, UNSUPPORTED}
        for f in FORMATS:
            for r in RUNTIMES:
                for h in HARDWARE:
                    assert support(f, r, h) in levels


@pytest.mark.unit
class TestChooseFormat:
    def test_story_two_48gb_gpus_ampere_vllm(self):
        # 2 x 48 ГБ = 96 ГиБ в упрощённой модели, KV cache 20 ГиБ
        c = choose_format(B70, memory_gib=96, runtime="vllm", hardware="nvidia_ampere", kv_cache_bytes=20 * GIB)
        assert c.format.name == "int8_w8a8"  # fp8 на Ampere только weight_only, int8 - native
        assert c.support == NATIVE
        assert c.memory.total_gib <= 96

    def test_hopper_prefers_native_fp8_by_order(self):
        c = choose_format(B70, memory_gib=96, runtime="vllm", hardware="nvidia_hopper", kv_cache_bytes=20 * GIB)
        assert c.format.name == "fp8"  # равные 8 бит и NATIVE -> раньше в FORMATS

    def test_fp16_when_it_fits(self):
        c = choose_format(8_000_000_000, memory_gib=48, runtime="vllm", hardware="nvidia_ada")
        assert c.format.name == "fp16"

    def test_tighter_budget_picks_lower_bits(self):
        # при 48 ГиБ ещё помещается bnb_nf4 (4.5 бит, weight_only): правило смотрит только на биты
        c = choose_format(B70, memory_gib=48, runtime="vllm", hardware="nvidia_ada", kv_cache_bytes=4 * GIB)
        assert c.format.name == "bnb_nf4"
        assert c.support == WEIGHT_ONLY
        # при 42 ГиБ остаются 4-битные GPTQ/AWQ; при равенстве выигрывает более ранний в FORMATS
        c = choose_format(B70, memory_gib=42, runtime="vllm", hardware="nvidia_ada", kv_cache_bytes=4 * GIB)
        assert c.format.name == "gptq_int4"
        assert c.memory.total_gib <= 42

    def test_llamacpp_picks_gguf(self):
        c = choose_format(B70, memory_gib=48, runtime="llamacpp", hardware="nvidia_ada")
        assert c.format.family == "gguf"
        assert c.format.name == "gguf_q4_k_m"

    def test_min_bits_floor(self):
        with pytest.raises(NoFeasibleFormat):
            choose_format(B70, memory_gib=36, runtime="llamacpp", hardware="cpu", min_bits_per_weight=4.5)

    def test_experimental_gguf_in_vllm_only_when_allowed(self):
        with pytest.raises(NoFeasibleFormat):
            # в vLLM влезает только q3_k_m (31.9 ГиБ весов), а он experimental
            choose_format(B70, memory_gib=36, runtime="vllm", hardware="nvidia_ada", min_bits_per_weight=3.9, overhead_ratio=0.1)
        c = choose_format(
            B70, memory_gib=36, runtime="vllm", hardware="nvidia_ada", min_bits_per_weight=3.9, allow_experimental=True
        )
        assert c.format.name == "gguf_q3_k_m"
        assert c.support == EXPERIMENTAL

    def test_nothing_fits(self):
        with pytest.raises(NoFeasibleFormat):
            choose_format(B70, memory_gib=16, runtime="ollama", hardware="apple_silicon")

    def test_unsupported_hardware_for_vllm(self):
        with pytest.raises(NoFeasibleFormat):
            choose_format(1_000_000_000, memory_gib=64, runtime="vllm", hardware="apple_silicon")

    def test_result_memory_matches_memory_required(self):
        c = choose_format(B70, memory_gib=96, runtime="llamacpp", hardware="nvidia_hopper", kv_cache_bytes=8 * GIB)
        assert c.memory == memory_required(B70, c.format.name, kv_cache_bytes=8 * GIB)


@pytest.mark.integration
class TestWithRealRuntimes:
    def test_ollama_pull_quantized_tag(self):
        pytest.skip("Требует запущенный Ollama - запускать вручную")
