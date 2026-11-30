from __future__ import annotations

import pytest

from app.economics.output_limits import (
    FINISH_REASON_MAP,
    ContextOverflowError,
    FinishReason,
    JsonlResult,
    LimitPolicy,
    clamp_to_context,
    compute_max_tokens,
    detect_truncation,
    estimate_object_count,
    evaluate_limit_change,
    is_structurally_incomplete,
    max_tokens_for_input,
    max_tokens_for_objects,
    normalize_finish_reason,
    parse_jsonl,
    percentile,
    share_above,
    summarize_lengths,
)
from app.structured.parsing import ParseErrorKind

MODEL_CAP = 8192


@pytest.mark.unit
class TestFinishReason:
    def test_map_is_ready_and_lowercase(self):
        assert all(key == key.lower() for key in FINISH_REASON_MAP)
        assert FINISH_REASON_MAP["length"] is FinishReason.LENGTH

    @pytest.mark.parametrize("raw", ["length", "LENGTH", "max_tokens", "MAX_TOKENS", " Max_Tokens "])
    def test_length_variants(self, raw):
        assert normalize_finish_reason(raw) is FinishReason.LENGTH

    @pytest.mark.parametrize("raw", ["stop", "STOP", "end_turn"])
    def test_stop_variants(self, raw):
        assert normalize_finish_reason(raw) is FinishReason.STOP

    @pytest.mark.parametrize("raw", [None, "", "   ", "something_new"])
    def test_unknown_is_not_stop(self, raw):
        assert normalize_finish_reason(raw) is FinishReason.UNKNOWN

    def test_filter_and_tools(self):
        assert normalize_finish_reason("content_filter") is FinishReason.FILTERED
        assert normalize_finish_reason("tool_use") is FinishReason.TOOL_CALLS


@pytest.mark.unit
class TestPercentile:
    def test_nearest_rank(self):
        values = list(range(1, 101))
        assert percentile(values, 50) == 50
        assert percentile(values, 95) == 95
        assert percentile(values, 100) == 100

    def test_unsorted_input(self):
        assert percentile([30, 10, 20], 100) == 30
        assert percentile([30, 10, 20], 50) == 20

    def test_single_value(self):
        assert percentile([7], 99) == 7

    @pytest.mark.parametrize("q", [0, -1, 100.5])
    def test_bad_q(self, q):
        with pytest.raises(ValueError):
            percentile([1, 2, 3], q)

    def test_empty(self):
        with pytest.raises(ValueError):
            percentile([], 50)


@pytest.mark.unit
class TestLengthStats:
    def test_summary(self):
        stats = summarize_lengths(list(range(1, 101)))
        assert stats.count == 100
        assert stats.mean == pytest.approx(50.5)
        assert stats.p50 == 50
        assert stats.p95 == 95
        assert stats.p99 == 99
        assert stats.maximum == 100

    def test_empty(self):
        with pytest.raises(ValueError):
            summarize_lengths([])

    def test_share_above_is_strict(self):
        samples = [100, 200, 300, 400]
        assert share_above(samples, 300) == pytest.approx(0.25)
        assert share_above(samples, 400) == 0.0
        assert share_above([], 10) == 0.0


@pytest.mark.unit
class TestComputeMaxTokens:
    def test_percentile_with_headroom(self):
        samples = [400] * 99 + [800]
        rec = compute_max_tokens(samples, LimitPolicy(percentile=99, headroom=1.5), model_max_output_tokens=MODEL_CAP)
        assert rec.base_tokens == 400
        assert rec.max_tokens == 600
        assert rec.capped is False

    def test_tail_percentile_sees_long_answers(self):
        samples = [400] * 90 + [1200] * 10
        rec = compute_max_tokens(samples, LimitPolicy(percentile=99, headroom=1.0), model_max_output_tokens=MODEL_CAP)
        assert rec.max_tokens == 1200

    def test_floor(self):
        rec = compute_max_tokens([10, 12, 15], LimitPolicy(percentile=99, headroom=1.0, floor=128), model_max_output_tokens=MODEL_CAP)
        assert rec.max_tokens == 128

    def test_capped_by_model(self):
        rec = compute_max_tokens([7000] * 10, LimitPolicy(percentile=99, headroom=1.5), model_max_output_tokens=MODEL_CAP)
        assert rec.max_tokens == MODEL_CAP
        assert rec.capped is True
        assert rec.needs_split is True
        assert rec.cap == MODEL_CAP

    def test_rounds_up(self):
        rec = compute_max_tokens([333] * 5, LimitPolicy(percentile=99, headroom=1.25, floor=1), model_max_output_tokens=MODEL_CAP)
        assert rec.max_tokens == 417  # ceil(333 * 1.25) = ceil(416.25)

    def test_empty_samples(self):
        with pytest.raises(ValueError):
            compute_max_tokens([], LimitPolicy(), model_max_output_tokens=MODEL_CAP)


@pytest.mark.unit
class TestObjectEstimate:
    def test_estimate_object_count(self):
        assert estimate_object_count(600, input_tokens_per_object=60) == 10
        assert estimate_object_count(601, input_tokens_per_object=60) == 11

    def test_min_objects(self):
        assert estimate_object_count(5, input_tokens_per_object=60) == 1
        assert estimate_object_count(0, input_tokens_per_object=60, min_objects=2) == 2

    def test_bad_arguments(self):
        with pytest.raises(ValueError):
            estimate_object_count(100, input_tokens_per_object=0)
        with pytest.raises(ValueError):
            estimate_object_count(-1, input_tokens_per_object=60)

    def test_max_tokens_for_objects(self):
        policy = LimitPolicy(headroom=1.2, floor=64)
        rec = max_tokens_for_objects(10, tokens_per_object=50, overhead_tokens=100, policy=policy, model_max_output_tokens=MODEL_CAP)
        assert rec.base_tokens == 600
        assert rec.max_tokens == 720
        assert rec.capped is False

    def test_limit_grows_with_object_count(self):
        policy = LimitPolicy()
        small = max_tokens_for_objects(2, tokens_per_object=50, overhead_tokens=100, policy=policy, model_max_output_tokens=MODEL_CAP)
        large = max_tokens_for_objects(40, tokens_per_object=50, overhead_tokens=100, policy=policy, model_max_output_tokens=MODEL_CAP)
        assert large.max_tokens > small.max_tokens

    def test_cap_requests_split(self):
        rec = max_tokens_for_objects(500, tokens_per_object=50, overhead_tokens=100, policy=LimitPolicy(), model_max_output_tokens=MODEL_CAP)
        assert rec.max_tokens == MODEL_CAP
        assert rec.needs_split is True

    def test_negative_objects(self):
        with pytest.raises(ValueError):
            max_tokens_for_objects(-1, tokens_per_object=50, overhead_tokens=0, policy=LimitPolicy(), model_max_output_tokens=MODEL_CAP)

    def test_for_input_combines_both_steps(self):
        policy = LimitPolicy(headroom=1.0, floor=1)
        rec = max_tokens_for_input(
            600,
            input_tokens_per_object=60,
            tokens_per_object=50,
            overhead_tokens=100,
            policy=policy,
            model_max_output_tokens=MODEL_CAP,
        )
        assert rec.max_tokens == 10 * 50 + 100

    def test_clamp_to_context(self):
        assert clamp_to_context(4000, input_tokens=100_000, context_window=128_000) == 4000
        assert clamp_to_context(4000, input_tokens=126_000, context_window=128_000) == 2000

    def test_clamp_overflow(self):
        with pytest.raises(ContextOverflowError):
            clamp_to_context(4000, input_tokens=128_000, context_window=128_000)


@pytest.mark.unit
class TestStructure:
    @pytest.mark.parametrize(
        "text",
        [
            '{"number": "A-17", "amount_net": 1000',
            '{"number": "A-17", "currency": "RU',
            '[{"a": 1}, {"a": 2',
            '{"items": [1, 2,',
            '{"a": {"b": [1, 2]}',
        ],
    )
    def test_incomplete(self, text):
        assert is_structurally_incomplete(text) is True

    @pytest.mark.parametrize(
        "text",
        [
            '{"a": 1}',
            '[1, 2, 3]',
            '{"a": "скобка { внутри строки"}',
            '{"a": "кавычка \\" и скобка ["}',
            '{"a": 1}\n{"a": 2}\n',
            "",
            "   ",
        ],
    )
    def test_complete_or_empty(self, text):
        assert is_structurally_incomplete(text) is False

    def test_mismatch_is_syntax_not_truncation(self):
        assert is_structurally_incomplete('{"a": 1]') is False
        assert is_structurally_incomplete('}') is False

    def test_escaped_backslash_before_quote(self):
        # строка заканчивается обратной косой чертой и закрывается кавычкой
        assert is_structurally_incomplete('{"path": "C:\\\\"}') is False
        assert is_structurally_incomplete('{"path": "C:\\\\') is True


@pytest.mark.unit
class TestDetectTruncation:
    def test_finish_reason_only(self):
        report = detect_truncation("length", '{"a": 1}')
        assert report.by_finish_reason is True
        assert report.by_structure is False
        assert report.truncated is True
        assert report.signals == ("finish_reason",)

    def test_provider_names_differ(self):
        assert detect_truncation("max_tokens", "{}").truncated is True
        assert detect_truncation("MAX_TOKENS", "{}").truncated is True
        assert detect_truncation("stop", "{}").truncated is False

    def test_structure_without_finish_reason(self):
        report = detect_truncation(None, '{"a": [1, 2')
        assert report.by_structure is True
        assert report.truncated is True
        assert report.signals == ("structure",)

    def test_usage_fallback(self):
        report = detect_truncation(None, '{"a": 1}', output_tokens=800, max_tokens=800)
        assert report.by_usage is True
        assert report.truncated is True

    def test_usage_needs_both_numbers(self):
        assert detect_truncation(None, '{"a": 1}', output_tokens=800).by_usage is False
        assert detect_truncation(None, '{"a": 1}', max_tokens=800).by_usage is False

    def test_clean_answer(self):
        report = detect_truncation("stop", '{"a": 1}', output_tokens=120, max_tokens=800)
        assert report.truncated is False
        assert report.signals == ()
        assert report.error_kind is None

    def test_all_signals_and_error_kind(self):
        report = detect_truncation("length", '{"a": [1', output_tokens=800, max_tokens=800)
        assert report.signals == ("finish_reason", "structure", "usage")
        assert report.error_kind is ParseErrorKind.TRUNCATED


@pytest.mark.unit
class TestJsonl:
    def test_complete(self):
        text = '{"n": 1}\n{"n": 2}\n{"n": 3}\n'
        result = parse_jsonl(text, truncated=False)
        assert [item["n"] for item in result.items] == [1, 2, 3]
        assert result.complete is True

    def test_truncated_tail_is_dropped_full_items_kept(self):
        text = '{"n": 1}\n{"n": 2}\n{"n": 3, "name": "ООО Ром'
        result = parse_jsonl(text, truncated=True)
        assert [item["n"] for item in result.items] == [1, 2]
        assert result.tail_dropped is True
        assert result.bad_lines == ()
        assert result.complete is False

    def test_truncated_flag_with_complete_last_line(self):
        text = '{"n": 1}\n{"n": 2}'
        result = parse_jsonl(text, truncated=True)
        assert len(result.items) == 2
        assert result.tail_dropped is False

    def test_bad_line_in_the_middle_is_not_a_truncation(self):
        text = '{"n": 1}\n{oops}\n{"n": 3}\n'
        result = parse_jsonl(text, truncated=True)
        assert [item["n"] for item in result.items] == [1, 3]
        assert result.bad_lines == (2,)
        assert result.tail_dropped is False

    def test_bad_last_line_without_truncation_flag(self):
        result = parse_jsonl('{"n": 1}\n{"n": 2', truncated=False)
        assert len(result.items) == 1
        assert result.bad_lines == (2,)
        assert result.tail_dropped is False

    def test_blank_lines_keep_numbering(self):
        result = parse_jsonl('{"n": 1}\n\n{bad}\n', truncated=False)
        assert result.bad_lines == (3,)

    def test_non_object_line_is_bad(self):
        result = parse_jsonl('{"n": 1}\n42\n', truncated=False)
        assert result.bad_lines == (2,)

    def test_empty_text(self):
        result = parse_jsonl("", truncated=False)
        assert result == JsonlResult(items=(), bad_lines=(), tail_dropped=False)


class FakeCalculator:
    """Подставка вместо CostCalculator из курса 5: тот же метод cost(), цены 0.001 и 0.002 ₽ за токен.

    Так тест не зависит от того, выполнено ли задание курса 5 про cost.py."""

    def cost(self, model, input_tokens, output_tokens, cached_input_tokens=0, batch=False):
        return input_tokens * 0.001 + output_tokens * 0.002


CALC = FakeCalculator()


@pytest.mark.unit
class TestLimitEconomics:
    # 90 коротких ответов, 6 длинных (в старый лимит влезали), 4 «болтливых» (обрывались и раньше)
    LENGTHS = [300] * 90 + [1000] * 6 + [3000] * 4

    def evaluate(self, new_limit=800):
        return evaluate_limit_change(
            self.LENGTHS, input_tokens=1000, old_limit=2000, new_limit=new_limit, model="m", calculator=CALC
        )

    def test_baseline_and_saving(self):
        result = self.evaluate()
        assert result.requests == 100
        assert result.baseline_rub == pytest.approx(182.0)  # 100 * 1.0 + 41000 * 0.002
        assert result.saving_rub == pytest.approx(12.0)     # 6000 токенов * 0.002

    def test_newly_truncated_excludes_old_truncations(self):
        result = self.evaluate()
        assert result.newly_truncated == 6
        assert result.newly_truncated_share == pytest.approx(0.06)

    def test_retries_eat_the_saving(self):
        result = self.evaluate()
        assert result.retry_cost_rub == pytest.approx(18.0)  # 6 * (1.0 + 1000 * 0.002)
        assert result.net_rub == pytest.approx(-6.0)
        assert result.net_share == pytest.approx(-6.0 / 182.0)

    def test_safe_cut_of_the_tail_only(self):
        # лимит 1000: 1000-токенные ответы ещё целые, срезаются только «болтливые»
        result = self.evaluate(new_limit=1000)
        assert result.newly_truncated == 0
        assert result.retry_cost_rub == 0.0
        assert result.saving_rub == pytest.approx(4 * 1000 * 0.002)
        assert result.net_rub > 0

    def test_same_limit_changes_nothing(self):
        result = self.evaluate(new_limit=2000)
        assert result.saving_rub == 0.0
        assert result.net_rub == 0.0

    @pytest.mark.parametrize("new_limit", [0, -5, 2500])
    def test_bad_limits(self, new_limit):
        with pytest.raises(ValueError):
            self.evaluate(new_limit=new_limit)

    def test_empty_sample(self):
        with pytest.raises(ValueError):
            evaluate_limit_change([], input_tokens=100, old_limit=2000, new_limit=800, model="m", calculator=CALC)


@pytest.mark.integration
class TestOutputLimitsWithRegistry:
    """Нужны models.yaml с заполненными моделями (задание курса 5) — запускать вручную."""

    def test_cap_from_registry(self):
        from app.routing.registry import load_registry

        registry = load_registry()
        spec = registry.get("strong-default")
        rec = compute_max_tokens([100_000], LimitPolicy(), model_max_output_tokens=spec.max_output_tokens)
        assert rec.max_tokens == spec.max_output_tokens
