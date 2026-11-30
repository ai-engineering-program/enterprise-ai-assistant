import math

import pytest

from app.llm.kv_cache import (
    BYTES_FP8,
    GIB,
    LLAMA2_7B_MHA,
    LLAMA3_70B,
    LLAMA3_8B,
    BlockAllocator,
    ModelConfig,
    OutOfBlocksError,
    blocks_for_tokens,
    compare_allocation,
    fragmentation,
    kv_budget_bytes,
    kv_bytes_per_token,
    max_concurrent_sequences,
    max_context_len,
    naive_reserved_tokens,
    paged_reserved_tokens,
    plan_memory,
    weights_bytes,
)

KV_8B = 131072  # 2 * 32 * 8 * 128 * 2 байта
MIB = 2**20


@pytest.mark.unit
class TestWeightsBytes:
    def test_bf16_and_int4(self):
        assert weights_bytes(8_030_000_000, 2.0) == 16_060_000_000
        assert weights_bytes(8_030_000_000, 0.5) == 4_015_000_000

    def test_rounds_up(self):
        assert weights_bytes(3, 0.5) == 2

    @pytest.mark.parametrize("params,bpp", [(0, 2.0), (-5, 2.0), (10, 0), (10, -1.0)])
    def test_invalid(self, params, bpp):
        with pytest.raises(ValueError):
            weights_bytes(params, bpp)


@pytest.mark.unit
class TestKvBytesPerToken:
    def test_known_models(self):
        assert kv_bytes_per_token(LLAMA3_8B) == KV_8B
        assert kv_bytes_per_token(LLAMA3_70B) == 327_680
        assert kv_bytes_per_token(LLAMA2_7B_MHA) == 524_288

    def test_fp8_halves_cache(self):
        assert kv_bytes_per_token(LLAMA3_8B, BYTES_FP8) == KV_8B // 2

    def test_gqa_saves_by_head_ratio(self):
        ratio = kv_bytes_per_token(LLAMA2_7B_MHA) / kv_bytes_per_token(LLAMA3_8B)
        assert ratio == LLAMA3_8B.n_attention_heads / LLAMA3_8B.n_kv_heads == 4

    def test_rounds_up(self):
        tiny = ModelConfig("tiny", 1, 1, 1, 1, 3)
        assert kv_bytes_per_token(tiny, 0.5) == 3
        assert kv_bytes_per_token(tiny, 0.25) == 2

    def test_invalid_elem_size(self):
        with pytest.raises(ValueError):
            kv_bytes_per_token(LLAMA3_8B, 0)

    def test_attention_kind(self):
        assert LLAMA2_7B_MHA.attention_kind == "MHA"
        assert LLAMA3_8B.attention_kind == "GQA"
        assert ModelConfig("mqa", 1, 1, 8, 1, 64).attention_kind == "MQA"


@pytest.mark.unit
class TestKvBudget:
    def test_subtracts_weights_and_overhead(self):
        assert kv_budget_bytes(80 * GIB, 0.5, 10 * GIB, 2 * GIB) == 28 * GIB

    def test_default_overhead_is_zero(self):
        assert kv_budget_bytes(80 * GIB, 0.5, 10 * GIB) == 30 * GIB

    def test_never_negative(self):
        assert kv_budget_bytes(24 * GIB, 0.5, 20 * GIB) == 0

    def test_full_utilization_allowed(self):
        assert kv_budget_bytes(10 * GIB, 1.0, 0) == 10 * GIB

    def test_floors_fractional_bytes(self):
        assert kv_budget_bytes(80_000_000_000, 0.9, 0) == int(80_000_000_000 * 0.9)

    @pytest.mark.parametrize("util", [0, -0.1, 1.01])
    def test_invalid_utilization(self, util):
        with pytest.raises(ValueError):
            kv_budget_bytes(80 * GIB, util, 0)

    def test_negative_bytes(self):
        with pytest.raises(ValueError):
            kv_budget_bytes(80 * GIB, 0.9, -1)


@pytest.mark.unit
class TestBlocksForTokens:
    @pytest.mark.parametrize(
        "tokens,expected", [(0, 0), (1, 1), (15, 1), (16, 1), (17, 2), (8192, 512)]
    )
    def test_default_block(self, tokens, expected):
        assert blocks_for_tokens(tokens) == expected

    def test_custom_block(self):
        assert blocks_for_tokens(9, 4) == 3

    def test_invalid(self):
        with pytest.raises(ValueError):
            blocks_for_tokens(-1)
        with pytest.raises(ValueError):
            blocks_for_tokens(5, 0)


@pytest.mark.unit
class TestMaxConcurrentSequences:
    def test_context_scales_inversely(self):
        budget = 48 * GIB
        assert max_concurrent_sequences(budget, KV_8B, 8192) == 48
        assert max_concurrent_sequences(budget, KV_8B, 32768) == 12

    def test_block_rounding_counts(self):
        # 8200 токенов = 513 блоков по 16, а не 512.5
        assert max_concurrent_sequences(48 * GIB, KV_8B, 8200) == 47

    def test_each_sequence_takes_whole_blocks(self):
        # бюджет ровно 10 блоков по 16 токенов; 17 токенов = 2 блока -> 5 последовательностей
        assert max_concurrent_sequences(10 * 16 * KV_8B, KV_8B, 17) == 5
        assert max_concurrent_sequences(10 * 16 * KV_8B, KV_8B, 16, block_size=16) == 10

    def test_cap_by_max_num_seqs(self):
        assert max_concurrent_sequences(48 * GIB, KV_8B, 8192, max_num_seqs=32) == 32
        assert max_concurrent_sequences(48 * GIB, KV_8B, 8192, max_num_seqs=100) == 48

    def test_budget_too_small(self):
        assert max_concurrent_sequences(GIB // 2, KV_8B, 8192) == 0

    def test_story_budget_just_below_48_gib(self):
        # чуть меньше 48 ГиБ на 32K: 12 -> 11 последовательностей
        assert max_concurrent_sequences(48 * GIB - 1, KV_8B, 32768) == 11

    def test_gqa_gives_four_times_more_sequences(self):
        budget = 48 * GIB
        mha = max_concurrent_sequences(budget, kv_bytes_per_token(LLAMA2_7B_MHA), 8192)
        gqa = max_concurrent_sequences(budget, kv_bytes_per_token(LLAMA3_8B), 8192)
        assert gqa == 4 * mha

    def test_invalid(self):
        with pytest.raises(ValueError):
            max_concurrent_sequences(GIB, KV_8B, 0)
        with pytest.raises(ValueError):
            max_concurrent_sequences(GIB, 0, 128)
        with pytest.raises(ValueError):
            max_concurrent_sequences(GIB, KV_8B, 128, max_num_seqs=0)


@pytest.mark.unit
class TestMaxContextLen:
    def test_basic(self):
        assert max_context_len(48 * GIB, KV_8B, 48) == 8192
        assert max_context_len(48 * GIB, KV_8B, 12) == 32768

    def test_multiple_of_block_size(self):
        assert max_context_len(48 * GIB, KV_8B, 11) == 35744
        assert max_context_len(48 * GIB, KV_8B, 11) % 16 == 0

    def test_too_many_sequences(self):
        assert max_context_len(MIB, KV_8B, 5) == 0

    def test_invalid(self):
        with pytest.raises(ValueError):
            max_context_len(GIB, KV_8B, 0)

    def test_inverse_of_max_concurrent(self):
        ctx = max_context_len(30 * GIB, KV_8B, 20)
        assert max_concurrent_sequences(30 * GIB, KV_8B, ctx) >= 20
        assert max_concurrent_sequences(30 * GIB, KV_8B, ctx + 16) < 20


@pytest.mark.unit
class TestPlanMemory:
    GPU = 80_000_000_000

    def _plan(self, config=LLAMA3_8B, **kw):
        args = dict(
            gpu_memory_utilization=0.9,
            weight_bytes_per_param=2.0,
            context_len=8192,
            overhead_bytes=4 * GIB,
        )
        args.update(kw)
        return plan_memory(config, self.GPU, **args)

    def test_story_scenario_8k_vs_32k(self):
        p8 = self._plan(context_len=8192)
        p32 = self._plan(context_len=32768)
        assert p8.weights_bytes == 16_060_000_000
        assert p8.kv_bytes_per_token == KV_8B
        assert p8.max_sequences == 48
        assert p32.max_sequences == 12
        assert p8.kv_budget_bytes == p32.kv_budget_bytes
        assert p8.fits and p32.fits

    def test_kv_budget_matches_components(self):
        p = self._plan()
        assert p.kv_budget_bytes == int(self.GPU * 0.9) - 16_060_000_000 - 4 * GIB
        assert p.overhead_bytes == 4 * GIB

    def test_max_kv_tokens_is_whole_blocks(self):
        p = self._plan()
        assert p.max_kv_tokens == (p.kv_budget_bytes // (16 * KV_8B)) * 16

    def test_fp8_kv_doubles_sequences(self):
        base = self._plan()
        fp8 = self._plan(kv_bytes_per_elem=BYTES_FP8)
        assert fp8.kv_bytes_per_token == KV_8B // 2
        assert fp8.max_sequences >= 2 * base.max_sequences

    def test_max_num_seqs_cap(self):
        assert self._plan(max_num_seqs=16).max_sequences == 16

    def test_weights_do_not_fit(self):
        p = self._plan(config=LLAMA3_70B)
        assert p.kv_budget_bytes == 0
        assert p.max_sequences == 0
        assert p.max_kv_tokens == 0
        assert p.fits is False

    def test_quantized_weights_make_model_fit(self):
        p = self._plan(config=LLAMA3_70B, weight_bytes_per_param=0.5, context_len=4096)
        assert p.fits
        assert p.weights_bytes == 35_300_000_000


@pytest.mark.unit
class TestFragmentationMetrics:
    def test_fragmentation_values(self):
        assert fragmentation(50, 100) == pytest.approx(0.5)
        assert fragmentation(100, 100) == 0.0
        assert fragmentation(0, 0) == 0.0

    def test_fragmentation_invalid(self):
        with pytest.raises(ValueError):
            fragmentation(101, 100)
        with pytest.raises(ValueError):
            fragmentation(-1, 100)

    def test_naive_reserved(self):
        assert naive_reserved_tokens([10, 20, 30], 1000) == 3000
        assert naive_reserved_tokens([], 1000) == 0
        with pytest.raises(ValueError):
            naive_reserved_tokens([2000], 1000)

    def test_paged_reserved(self):
        assert paged_reserved_tokens([1, 16, 17], 16) == 16 + 16 + 32
        assert paged_reserved_tokens([], 16) == 0

    def test_compare_allocation(self):
        lens = [600, 1500, 2300, 900, 4100, 350, 1800, 1200]
        c = compare_allocation(lens, 32768, 16)
        assert c.used_tokens == 12750
        assert c.naive_reserved_tokens == 8 * 32768
        assert c.paged_reserved_tokens == 12800
        assert c.naive_fragmentation == pytest.approx(1 - 12750 / (8 * 32768))
        assert c.paged_fragmentation == pytest.approx(1 - 12750 / 12800)
        assert c.naive_fragmentation > 0.95
        assert c.paged_fragmentation < 0.01

    def test_paged_waste_below_one_block_per_sequence(self):
        lens = [5, 31, 100, 257]
        c = compare_allocation(lens, 4096, 16)
        assert c.paged_reserved_tokens - c.used_tokens < 16 * len(lens)


@pytest.mark.unit
class TestBlockAllocator:
    def test_add_sequence_takes_blocks_in_order(self):
        a = BlockAllocator(8, 4)
        assert a.add_sequence("a", 6) is True
        assert a.add_sequence("b", 4) is True
        assert a.block_table("a") == (0, 1)
        assert a.block_table("b") == (2,)
        assert a.free_blocks == 5
        assert a.used_blocks == 3
        assert a.num_tokens("a") == 6

    def test_add_failure_keeps_state(self):
        a = BlockAllocator(2, 4)
        assert a.add_sequence("big", 9) is False
        assert a.free_blocks == 2
        assert a.sequences == ()

    def test_add_validation(self):
        a = BlockAllocator(4, 4)
        a.add_sequence("a", 1)
        with pytest.raises(ValueError):
            a.add_sequence("a", 1)
        with pytest.raises(ValueError):
            a.add_sequence("b", 0)

    def test_append_allocates_only_on_block_boundary(self):
        a = BlockAllocator(8, 4)
        a.add_sequence("a", 6)
        assert a.append_tokens("a", 2) is True  # 8 токенов, всё ещё 2 блока
        assert a.block_table("a") == (0, 1)
        assert a.append_tokens("a") is True  # 9-й токен -> третий блок
        assert a.block_table("a") == (0, 1, 2)
        assert a.num_tokens("a") == 9

    def test_append_multiple_blocks_at_once(self):
        a = BlockAllocator(8, 4)
        a.add_sequence("a", 4)
        assert a.append_tokens("a", 9) is True
        assert len(a.block_table("a")) == 4

    def test_append_failure_keeps_state(self):
        a = BlockAllocator(2, 4)
        a.add_sequence("a", 8)
        assert a.append_tokens("a") is False
        assert a.num_tokens("a") == 8
        assert a.block_table("a") == (0, 1)

    def test_append_validation(self):
        a = BlockAllocator(2, 4)
        with pytest.raises(KeyError):
            a.append_tokens("nope")
        a.add_sequence("a", 1)
        with pytest.raises(ValueError):
            a.append_tokens("a", 0)

    def test_free_returns_blocks_to_queue_tail(self):
        a = BlockAllocator(8, 4)
        a.add_sequence("a", 6)
        a.add_sequence("b", 4)
        a.append_tokens("a", 3)  # a: блоки 0, 1, 3
        assert a.block_table("a") == (0, 1, 3)
        assert a.free("a") == 3
        assert a.free_blocks == 7
        assert a.sequences == ("b",)
        a.add_sequence("c", 8)
        assert a.block_table("c") == (4, 5)  # освобождённые блоки ушли в хвост очереди
        a.add_sequence("d", 16)
        assert a.block_table("d") == (6, 7, 0, 1)

    def test_free_unknown(self):
        with pytest.raises(KeyError):
            BlockAllocator(2, 4).free("nope")

    def test_no_block_shared_between_sequences(self):
        a = BlockAllocator(16, 4)
        for i in range(4):
            a.add_sequence(f"s{i}", 7)
        seen = [b for s in a.sequences for b in a.block_table(s)]
        assert len(seen) == len(set(seen)) == 8

    def test_blocks_conserved_after_churn(self):
        a = BlockAllocator(10, 4)
        a.add_sequence("a", 9)
        a.add_sequence("b", 5)
        a.free("a")
        a.add_sequence("c", 12)
        a.append_tokens("b", 4)
        assert a.free_blocks + a.used_blocks == 10
        held = sum(len(a.block_table(s)) for s in a.sequences)
        assert held == a.used_blocks

    def test_internal_fragmentation(self):
        a = BlockAllocator(8, 4)
        assert a.internal_fragmentation() == 0.0
        a.add_sequence("a", 9)
        a.add_sequence("b", 4)
        assert a.internal_fragmentation() == pytest.approx(1 - 13 / 16)


@pytest.mark.unit
class TestPreemption:
    def _full(self):
        a = BlockAllocator(4, 4)
        for sid in "abcd":
            assert a.add_sequence(sid, 4)
        return a

    def test_no_eviction_when_blocks_free(self):
        a = BlockAllocator(4, 4)
        a.add_sequence("a", 4)
        assert a.append_with_preemption("a") == []
        assert a.preemptions == 0
        assert a.recompute_tokens == 0

    def test_evicts_newest_other_sequence(self):
        a = self._full()
        assert a.append_with_preemption("a") == ["d"]
        assert a.sequences == ("a", "b", "c")
        assert a.num_tokens("a") == 5
        assert a.preemptions == 1
        assert a.recompute_tokens == 4

    def test_evicts_several_until_fits(self):
        a = self._full()
        assert a.append_with_preemption("a", 5) == ["d", "c"]
        assert a.sequences == ("a", "b")
        assert a.preemptions == 2
        assert a.recompute_tokens == 8
        assert len(a.block_table("a")) == 3

    def test_never_evicts_itself(self):
        a = self._full()
        evicted = a.append_with_preemption("d")
        assert "d" not in evicted
        assert evicted == ["c"]

    def test_readded_sequence_becomes_newest(self):
        a = self._full()
        a.append_with_preemption("a")
        assert a.add_sequence("d", 4) is False  # свободных блоков нет, d ждёт
        a.free("b")
        assert a.add_sequence("d", 4) is True
        assert a.sequences[-1] == "d"
        assert a.append_with_preemption("a", 4) == ["d"]

    def test_impossible_request_evicts_nothing(self):
        a = self._full()
        with pytest.raises(OutOfBlocksError):
            a.append_with_preemption("a", 100)
        assert a.sequences == ("a", "b", "c", "d")
        assert a.preemptions == 0
        assert a.free_blocks == 0

    def test_unknown_sequence(self):
        with pytest.raises(KeyError):
            BlockAllocator(2, 4).append_with_preemption("nope")


@pytest.mark.unit
def test_story_numbers_end_to_end():
    """48 -> 12 по формуле при том же бюджете; 11 появляется, когда бюджет чуть меньше 48 ГиБ."""
    kv = kv_bytes_per_token(LLAMA3_8B)
    assert kv == 131072
    per_seq_8k = math.ceil(8192 / 16) * 16 * kv
    assert per_seq_8k == GIB
    assert max_concurrent_sequences(48 * GIB, kv, 8192) == 48
    assert max_concurrent_sequences(48 * GIB, kv, 32768) == 12
