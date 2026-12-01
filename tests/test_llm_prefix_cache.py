import pytest

from app.llm.kv_cache import blocks_for_tokens
from app.llm.prefix_cache import (
    DEFAULT_PLACEHOLDER,
    PrefixCache,
    VolatileSpan,
    block_keys,
    estimate_ttft_s,
    find_poisoners,
    find_volatile_spans,
    mask_volatile,
    shared_prefix_len,
    simple_tokenize,
    simulate_prefix_cache,
)

BS = 16


def words(prefix: str, n: int) -> list[str]:
    return [f"{prefix}{i}" for i in range(n)]


def text(prefix: str, n: int) -> str:
    return " ".join(words(prefix, n))


@pytest.mark.unit
class TestSharedPrefixLen:
    def test_empty_and_single(self):
        assert shared_prefix_len([]) == 0
        assert shared_prefix_len([["a", "b", "c"]]) == 3

    def test_identical_and_different_lengths(self):
        assert shared_prefix_len([["a", "b"], ["a", "b"]]) == 2
        assert shared_prefix_len([["a", "b", "c"], ["a", "b"]]) == 2

    def test_stops_at_first_mismatch_of_any_sequence(self):
        seqs = [list("abcdef"), list("abcxef"), list("abcdxf")]
        assert shared_prefix_len(seqs) == 3

    def test_mismatch_at_start(self):
        assert shared_prefix_len([["a"], ["b"]]) == 0


@pytest.mark.unit
class TestBlockKeys:
    def test_only_full_blocks(self):
        assert len(block_keys(words("t", 35), BS)) == 2
        assert len(block_keys(words("t", 32), BS)) == 2
        assert block_keys(words("t", 15), BS) == []
        assert block_keys([], BS) == []

    def test_same_prefix_same_keys(self):
        a = block_keys(words("t", 32) + ["x"] * 16, BS)
        b = block_keys(words("t", 32) + ["y"] * 16, BS)
        assert a[:2] == b[:2]
        assert a[2] != b[2]

    def test_change_in_first_block_changes_every_later_key(self):
        base = words("t", 64)
        changed = ["ZZZ"] + base[1:]
        a, b = block_keys(base, BS), block_keys(changed, BS)
        assert all(x != y for x, y in zip(a, b))

    def test_key_depends_on_position_in_chain(self):
        block = words("same", BS)
        a = block_keys(words("a", BS) + block, BS)
        b = block_keys(words("b", BS) + block, BS)
        assert a[1] != b[1]

    def test_deterministic_and_default_block_size(self):
        tokens = words("t", 40)
        assert block_keys(tokens, BS) == block_keys(list(tokens), BS)
        assert block_keys(tokens) == block_keys(tokens, 16)

    def test_token_boundaries_are_not_ambiguous(self):
        assert block_keys(["ab", "c"] + ["x"] * 14, BS) != block_keys(["a", "bc"] + ["x"] * 14, BS)

    def test_bad_block_size(self):
        with pytest.raises(ValueError):
            block_keys(["a"], 0)


@pytest.mark.unit
class TestPrefixCache:
    def test_cold_then_warm(self):
        cache = PrefixCache(block_size=BS)
        tokens = words("t", 64)
        first = cache.process(tokens)
        assert (first.hit_blocks, first.cached_tokens, first.new_blocks) == (0, 0, 4)
        second = cache.process(tokens)
        assert (second.hit_blocks, second.cached_tokens, second.new_blocks) == (4, 64, 0)
        assert second.hit_ratio == 1.0
        assert len(cache) == 4

    def test_partial_tail_is_never_cached(self):
        cache = PrefixCache(block_size=BS)
        tokens = words("t", 40)  # 2 полных блока + 8 токенов
        cache.process(tokens)
        again = cache.process(tokens)
        assert again.cached_tokens == 32
        assert again.computed_tokens == 8
        assert again.compute_blocks == blocks_for_tokens(40, BS) - 2 == 1
        assert again.hit_ratio == pytest.approx(32 / 40)

    def test_shared_prefix_different_tails(self):
        cache = PrefixCache(block_size=BS)
        shared = words("sys", 48)
        cache.process(shared + words("a", 20))
        result = cache.process(shared + words("b", 20))
        assert result.hit_blocks == 3
        assert result.new_blocks == 1
        assert result.cached_tokens == 48

    def test_only_leading_blocks_count(self):
        cache = PrefixCache(block_size=BS)
        a = words("t", 64)
        cache.process(a)
        b = list(a)
        b[20] = "CHANGED"  # блок 1
        result = cache.process(b)
        assert result.hit_blocks == 1  # блоки 2 и 3 «совпадают по тексту», но цепочка оборвана

    def test_matched_blocks_does_not_modify_cache(self):
        cache = PrefixCache(block_size=BS)
        tokens = words("t", 64)
        assert cache.matched_blocks(tokens) == 0
        assert len(cache) == 0
        cache.process(tokens)
        assert cache.matched_blocks(tokens) == 4
        assert len(cache) == 4

    def test_empty_and_short_prompts(self):
        cache = PrefixCache(block_size=BS)
        r = cache.process([])
        assert (r.total_tokens, r.cached_tokens, r.hit_ratio, r.compute_blocks) == (0, 0, 0.0, 0)
        r = cache.process(words("t", 5))
        assert (r.hit_blocks, r.new_blocks, r.compute_blocks) == (0, 0, 1)
        assert len(cache) == 0

    def test_eviction_removes_chain_tail_first(self):
        cache = PrefixCache(block_size=BS, capacity_blocks=3)
        tokens = words("t", 64)  # 4 блока при ёмкости 3
        result = cache.process(tokens)
        assert result.new_blocks == 4
        assert result.evicted_blocks == 1
        assert len(cache) == 3
        # вытеснен хвост цепочки, а не её начало: три первых блока остались
        assert cache.matched_blocks(tokens) == 3

    def test_lru_between_prompts(self):
        cache = PrefixCache(block_size=BS, capacity_blocks=4)
        a, b, c = words("a", 32), words("b", 32), words("c", 32)
        cache.process(a)
        cache.process(b)
        cache.process(a)  # A использовали недавно
        result = cache.process(c)
        assert result.evicted_blocks == 2
        assert cache.matched_blocks(a) == 2
        assert cache.matched_blocks(b) == 0
        assert cache.matched_blocks(c) == 2

    def test_capacity_never_exceeded(self):
        cache = PrefixCache(block_size=BS, capacity_blocks=5)
        for i in range(10):
            cache.process(words(f"p{i}_", 48))
            assert len(cache) <= 5

    def test_bad_parameters(self):
        with pytest.raises(ValueError):
            PrefixCache(block_size=0)
        with pytest.raises(ValueError):
            PrefixCache(capacity_blocks=0)


STORY_PREFIX_TOKENS = 3200


def story_prompts(n: int, *, head: str = "", tail_after_prefix: str = "") -> list[str]:
    """Системный префикс 3200 «токенов» + уникальный вопрос (40 токенов)."""
    prefix = text("sys", STORY_PREFIX_TOKENS)
    return [f"{head}{prefix}{tail_after_prefix} {text(f'q{i}_', 40)}" for i in range(n)]


@pytest.mark.unit
class TestSimulate:
    def test_story_stable_prefix(self):
        report = simulate_prefix_cache(story_prompts(10), block_size=BS)
        assert [h.cached_tokens for h in report.hits] == [0] + [3200] * 9
        assert report.total_tokens == 10 * 3240
        assert report.hit_ratio == pytest.approx(9 * 3200 / (10 * 3240))
        assert report.evicted_blocks == 0

    def test_hit_ratio_per_prompt(self):
        report = simulate_prefix_cache(story_prompts(3), block_size=BS)
        assert report.hits[0].hit_ratio == 0.0
        assert report.hits[2].hit_ratio == pytest.approx(3200 / 3240)

    def test_poison_at_start_kills_every_hit(self):
        prompts = [f"Сегодня 2026-11-30 14:0{i}. {p}" for i, p in enumerate(story_prompts(5))]
        report = simulate_prefix_cache(prompts, block_size=BS)
        assert report.cached_tokens == 0
        assert report.hit_ratio == 0.0

    def test_poison_late_keeps_most_of_the_prefix(self):
        # дата после 3190 токенов префикса: целых блоков до неё 3184 // 16
        prefix = text("sys", 3190)
        prompts = [f"{prefix} Дата 2026-11-30 14:0{i}. {text(f'q{i}_', 40)}" for i in range(4)]
        report = simulate_prefix_cache(prompts, block_size=BS)
        assert [h.cached_tokens for h in report.hits[1:]] == [3184] * 3

    def test_small_capacity_causes_misses(self):
        prompts = story_prompts(3)
        report = simulate_prefix_cache(prompts, block_size=BS, capacity_blocks=100)
        assert report.evicted_blocks > 0
        assert report.hits[2].cached_tokens < 3200

    def test_custom_tokenizer(self):
        report = simulate_prefix_cache(["a b c d", "a b c d"], block_size=2, tokenize=str.split)
        assert report.hits[1].cached_tokens == 4

    def test_empty_input(self):
        report = simulate_prefix_cache([], block_size=BS)
        assert report.hits == ()
        assert report.hit_ratio == 0.0


@pytest.mark.unit
class TestEstimateTtft:
    def test_story_numbers(self):
        # 1,8 с = 0,36 с «остальное» + 1,44 с prefill префикса из 3200 токенов (80 %)
        per_token = 1.44 / 3200
        cold = estimate_ttft_s(3200, 0, prefill_s_per_token=per_token, base_s=0.36)
        warm = estimate_ttft_s(3200, 3200, prefill_s_per_token=per_token, base_s=0.36)
        assert cold == pytest.approx(1.8)
        assert warm == pytest.approx(0.36)

    def test_validation(self):
        with pytest.raises(ValueError):
            estimate_ttft_s(10, 11, prefill_s_per_token=0.1)
        with pytest.raises(ValueError):
            estimate_ttft_s(10, -1, prefill_s_per_token=0.1)
        with pytest.raises(ValueError):
            estimate_ttft_s(10, 0, prefill_s_per_token=-0.1)


@pytest.mark.unit
class TestVolatileSpans:
    def test_date_and_request_id(self):
        s = "Дата 2026-11-30, request_id: abc-123 и текст"
        spans = find_volatile_spans(s)
        assert [sp.kind for sp in spans] == ["date", "request_id"]
        assert spans[0] == VolatileSpan("date", 5, 15, "2026-11-30")
        assert s[spans[1].start : spans[1].end] == spans[1].text == "request_id: abc-123"

    def test_timestamp_wins_over_date(self):
        spans = find_volatile_spans("Сейчас 2026-11-30 14:05:07 по Москве")
        assert len(spans) == 1
        assert spans[0].kind == "timestamp"
        assert spans[0].text == "2026-11-30 14:05:07"

    def test_sorted_and_non_overlapping(self):
        spans = find_volatile_spans("b 01.02.2025 a 2026-11-30T10:00 c 2024-01-01")
        assert [sp.start for sp in spans] == sorted(sp.start for sp in spans)
        for left, right in zip(spans, spans[1:]):
            assert left.end <= right.start
        assert [sp.kind for sp in spans] == ["date", "timestamp", "date"]

    def test_nothing_found(self):
        assert find_volatile_spans("Ты помощник поддержки. Отвечай кратко.") == []

    def test_custom_patterns(self):
        spans = find_volatile_spans("Заказ №12345 и №777", [("order", r"№\d+")])
        assert [sp.text for sp in spans] == ["№12345", "№777"]


@pytest.mark.unit
class TestMaskVolatile:
    def test_replaces_every_span(self):
        masked = mask_volatile("Дата 2026-11-30, и ещё 01.02.2025.")
        assert masked == f"Дата {DEFAULT_PLACEHOLDER}, и ещё {DEFAULT_PLACEHOLDER}."

    def test_no_spans_returns_same_text(self):
        assert mask_volatile("обычный текст") == "обычный текст"

    def test_custom_placeholder(self):
        assert mask_volatile("a 2026-11-30 b", placeholder="#") == "a # b"

    def test_masking_makes_prompts_equal(self):
        a = mask_volatile("Дата 2026-11-30 14:05. Правила")
        b = mask_volatile("Дата 2027-01-02 09:59. Правила")
        assert a == b


RULES = text("rule", 300)


def poisoned_prompts(n: int = 5, *, head: str = "Ты ассистент поддержки.") -> list[str]:
    return [f"{head} Дата: 2026-11-{10 + i} 14:0{i}. {RULES} Вопрос: {text(f'q{i}_', 10)}" for i in range(n)]


@pytest.mark.unit
class TestFindPoisoners:
    def test_date_in_the_head(self):
        found = find_poisoners(poisoned_prompts(), block_size=BS)
        assert len(found) == 1
        p = found[0]
        assert p.kind == "timestamp"
        assert p.token_index == len(simple_tokenize("Ты ассистент поддержки. Дата:"))
        assert p.distinct_values == 5
        assert p.example == "2026-11-10 14:00"
        assert p.lost_tokens > 250  # почти вся «стабильная» часть

    def test_lost_tokens_is_block_aligned(self):
        found = find_poisoners(poisoned_prompts(), block_size=BS)
        assert found[0].lost_tokens % BS == 0

    def test_smaller_blocks_lose_more_precisely(self):
        big = find_poisoners(poisoned_prompts(), block_size=64)[0].lost_tokens
        small = find_poisoners(poisoned_prompts(), block_size=4)[0].lost_tokens
        assert small >= big

    def test_same_value_in_all_prompts_is_not_a_poisoner(self):
        prompts = [f"Дата: 2026-11-30. {RULES} Вопрос: {text(f'q{i}_', 10)}" for i in range(4)]
        assert find_poisoners(prompts, block_size=BS) == []

    def test_clean_prompts(self):
        prompts = [f"Ты ассистент. {RULES} Вопрос: {text(f'q{i}_', 10)}" for i in range(4)]
        assert find_poisoners(prompts, block_size=BS) == []

    def test_needs_two_prompts(self):
        assert find_poisoners([], block_size=BS) == []
        assert find_poisoners(poisoned_prompts(1), block_size=BS) == []

    def test_two_poisoners_sorted_by_position(self):
        prompts = [
            f"Дата: 2026-11-{10 + i}. {text('a', 100)} request_id: r-{i} {text('b', 100)} Вопрос {text(f'q{i}_', 10)}"
            for i in range(4)
        ]
        found = find_poisoners(prompts, block_size=BS)
        assert [p.kind for p in found] == ["date", "request_id"]
        assert found[0].token_index < found[1].token_index
        assert found[0].lost_tokens > found[1].lost_tokens

    def test_volatile_inside_the_question_is_ignored(self):
        prompts = [f"Правила {RULES} Вопрос: {text(f'q{i}_', 20)} дата 2026-11-{10 + i}" for i in range(4)]
        assert find_poisoners(prompts, block_size=BS) == []

    def test_length_shift_by_other_values_does_not_split_slot(self):
        # у разных значений разное число токенов: слот определяется по «маскированному» тексту
        prompts = [
            f"Начало {RULES} сотрудник: {name}\nДата 2026-11-{10 + i}. Вопрос {text(f'q{i}_', 10)}"
            for i, name in enumerate(["Иван", "Мария Петрова", "Ли"])
        ]
        found = find_poisoners(prompts, block_size=BS)
        assert {p.kind for p in found} >= {"user_name"}
        user = next(p for p in found if p.kind == "user_name")
        assert user.distinct_values == 3

    def test_fixing_the_layout_restores_hits(self):
        raw = poisoned_prompts(6)
        fixed = [f"Ты ассистент поддержки. {RULES} Дата: 2026-11-{10 + i} 14:0{i}. Вопрос: {text(f'q{i}_', 10)}" for i in range(6)]
        before = simulate_prefix_cache(raw, block_size=BS)
        after = simulate_prefix_cache(fixed, block_size=BS)
        assert before.hit_ratio == 0.0
        assert after.hit_ratio > 0.6
        assert find_poisoners(fixed, block_size=BS)[0].lost_tokens < 16
