import json
import math

import pytest

from app.cache.prompt_layout import (
    BLOCK_ORDER,
    ISSUE_ORDER_VIOLATION,
    ISSUE_PREFIX_CHANGED,
    ISSUE_PREFIX_TOO_SHORT,
    ISSUE_UNSTABLE_SERIALIZATION,
    ISSUE_VOLATILE_IN_PREFIX,
    CacheProfile,
    PromptBlock,
    analyze_prefix,
    blocks_from_built_prompt,
    breakeven_hit_rate,
    canonical_json,
    check_cacheability,
    detect_unstable_serialization,
    diff_requests,
    estimate_savings,
    estimate_wave_cost,
    find_volatile,
    plan_warmup,
    prefix_fingerprint,
    render_blocks,
    required_read_multiplier,
    serialize_tools,
)
from app.routing.cost import ModelPrice
from app.structured.prompting import BuiltPrompt, PromptMessage

# strong-default из app/routing/models.yaml, ₽ за млн токенов
STRONG = ModelPrice(2700, 5400, cached_input_per_mtok=1350)
# Параметры «провайдера» в тестах выдуманы: реальные значения смотрите в документации.
PROFILE = CacheProfile(name="test", min_prefix_tokens=100, write_multiplier=1.0)
PROFILE_ANY = CacheProfile(name="test-any", min_prefix_tokens=0)


class CharsCounter:
    """Счётчик для тестов: 1 токен на 4 символа, вверх."""

    def count(self, text: str) -> int:
        return math.ceil(len(text) / 4) if text else 0


COUNTER = CharsCounter()

TOOL_A = {"name": "extract_document", "description": "Извлечь реквизиты", "parameters": {"type": "object", "properties": {"number": {"type": "string"}, "amount": {"type": "number"}}}}
TOOL_B = {"name": "lookup_counterparty", "description": "Найти контрагента", "parameters": {"type": "object", "properties": {"inn": {"type": "string"}}}}


def make_blocks(*, system: str = "Ты извлекаешь реквизиты из договоров. " * 12, tools_text: str | None = None, doc: str = "Договор № 17", question: str = "Какая сумма?"):
    blocks = []
    if tools_text is not None:
        blocks.append(PromptBlock("tools", tools_text))
    blocks.append(PromptBlock("system", system))
    blocks.append(PromptBlock("documents", doc, stable=False))
    blocks.append(PromptBlock("question", question, stable=False))
    return blocks


# --------------------------------------------------------------------------
# Сериализация и сборка блоков
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestSerialization:
    def test_canonical_json_ignores_key_order(self):
        a = {"b": 1, "a": {"y": 2, "x": 3}}
        b = {"a": {"x": 3, "y": 2}, "b": 1}
        assert canonical_json(a) == canonical_json(b)

    def test_canonical_json_is_compact_and_keeps_cyrillic(self):
        out = canonical_json({"имя": "Ладога", "n": [1, 2]})
        assert out == '{"n":[1,2],"имя":"Ладога"}'

    def test_serialize_tools_order_independent(self):
        assert serialize_tools([TOOL_A, TOOL_B]) == serialize_tools([TOOL_B, TOOL_A])

    def test_serialize_tools_key_order_independent(self):
        shuffled = {k: TOOL_A[k] for k in reversed(list(TOOL_A))}
        assert serialize_tools([shuffled]) == serialize_tools([TOOL_A])

    def test_serialize_tools_is_valid_json_sorted_by_name(self):
        data = json.loads(serialize_tools([TOOL_B, TOOL_A]))
        assert [t["name"] for t in data] == ["extract_document", "lookup_counterparty"]

    def test_serialize_tools_supports_function_wrapper(self):
        wrapped = {"type": "function", "function": {"name": "a_tool", "parameters": {}}}
        data = json.loads(serialize_tools([TOOL_A, wrapped]))
        assert len(data) == 2
        assert data[0] == wrapped  # "a_tool" < "extract_document"

    def test_serialize_tools_requires_name(self):
        with pytest.raises(ValueError):
            serialize_tools([{"description": "без имени"}])

    def test_blocks_from_built_prompt_order(self):
        prompt = BuiltPrompt(messages=(
            PromptMessage("system", "SYS"),
            PromptMessage("user", "Q1"),
            PromptMessage("assistant", "A1"),
            PromptMessage("user", "Q2"),
        ))
        blocks = blocks_from_built_prompt(prompt, tools=[TOOL_B, TOOL_A], documents=["DOC1", "DOC2"])
        assert [b.kind for b in blocks] == ["tools", "system", "documents", "documents", "history", "history", "question"]
        assert blocks[0].text == serialize_tools([TOOL_A, TOOL_B])
        assert blocks[0].stable and blocks[1].stable
        assert not any(b.stable for b in blocks[2:])
        assert blocks[-1].text == "Q2"
        kinds = [b.kind for b in blocks]
        assert kinds == sorted(kinds, key=BLOCK_ORDER.index)

    def test_blocks_skip_empty_parts(self):
        prompt = BuiltPrompt(messages=(PromptMessage("user", "Q"),))
        blocks = blocks_from_built_prompt(prompt)
        assert [b.kind for b in blocks] == ["question"]

    def test_render_blocks_joins_with_separator(self):
        assert render_blocks([PromptBlock("system", "A"), PromptBlock("question", "B", stable=False)]) == "A\n\nB"

    def test_prefix_fingerprint_is_stable(self):
        assert prefix_fingerprint("abc") == prefix_fingerprint("abc")
        assert prefix_fingerprint("abc") != prefix_fingerprint("abd")


# --------------------------------------------------------------------------
# Изменчивые вставки и префикс
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestVolatile:
    @pytest.mark.parametrize(
        "text,kind",
        [
            ("Сегодня 2025-11-29, ответь кратко", "date"),
            ("Сегодня 29.11.2025, ответь кратко", "date"),
            ("Время запроса: 2025-11-29T10:15:30", "timestamp"),
            ("request_id: 8f3a-77", "request_id"),
            ("trace-id=abc123", "request_id"),
            ("Пользователь: Иван Петров", "user_name"),
            ("id 123e4567-e89b-12d3-a456-426614174000", "uuid"),
        ],
    )
    def test_detects_kinds(self, text, kind):
        assert kind in {m.kind for m in find_volatile(text)}

    def test_clean_text_has_no_matches(self):
        assert find_volatile("Извлеки номер, дату и сумму. Верни JSON строго по схеме.") == []

    def test_timestamp_not_duplicated_as_date(self):
        matches = find_volatile("at 2025-11-29 10:15:00 done")
        assert len(matches) == 1
        assert matches[0].kind == "timestamp"
        assert matches[0].text == "2025-11-29 10:15:00"

    def test_matches_sorted_by_position(self):
        matches = find_volatile("Пользователь: Анна\nДата 2025-01-02")
        assert [m.start for m in matches] == sorted(m.start for m in matches)
        assert matches[0].kind == "user_name"

    def test_custom_patterns(self):
        matches = find_volatile("tenant=ladoga-42", patterns=[("tenant", r"tenant=\S+")])
        assert [m.kind for m in matches] == ["tenant"]


@pytest.mark.unit
class TestAnalyzePrefix:
    def test_stable_prefix_ends_before_variable_blocks(self):
        blocks = make_blocks()
        analysis = analyze_prefix(blocks, COUNTER)
        assert analysis.prefix_text == blocks[0].text
        assert analysis.prefix_tokens == COUNTER.count(blocks[0].text)
        assert analysis.breaker is None
        assert analysis.breaker_block == 1
        assert analysis.total_tokens == COUNTER.count(render_blocks(blocks))
        assert 0 < analysis.stable_ratio < 1

    def test_date_in_system_cuts_prefix(self):
        system = "Ты ассистент. " * 10 + "Сегодня 2025-11-29. " + "Отвечай по схеме. " * 20
        blocks = [PromptBlock("system", system), PromptBlock("question", "Q", stable=False)]
        analysis = analyze_prefix(blocks, COUNTER)
        cut = system.index("2025-11-29")
        assert analysis.prefix_text == system[:cut]
        assert analysis.breaker is not None and analysis.breaker.kind == "date"
        assert analysis.breaker_block == 0

    def test_volatile_in_second_stable_block_keeps_first(self):
        blocks = [
            PromptBlock("tools", serialize_tools([TOOL_A])),
            PromptBlock("system", "Пользователь: Иван\nОтвечай по схеме."),
            PromptBlock("question", "Q", stable=False),
        ]
        analysis = analyze_prefix(blocks, COUNTER)
        assert analysis.prefix_text.startswith(blocks[0].text)
        assert "Иван" not in analysis.prefix_text
        assert analysis.breaker_block == 1

    def test_volatile_inside_variable_block_is_fine(self):
        blocks = make_blocks(doc="Договор от 2025-11-29", question="request_id: 5")
        analysis = analyze_prefix(blocks, COUNTER)
        assert analysis.breaker is None

    def test_fully_stable_request(self):
        blocks = [PromptBlock("system", "Только система. " * 5)]
        analysis = analyze_prefix(blocks, COUNTER)
        assert analysis.prefix_tokens == analysis.total_tokens
        assert analysis.breaker_block is None
        assert analysis.stable_ratio == 1.0

    def test_volatile_at_start_gives_empty_prefix(self):
        blocks = [PromptBlock("system", "2025-11-29 текущая дата. Остальной текст."), PromptBlock("question", "Q", stable=False)]
        analysis = analyze_prefix(blocks, COUNTER)
        assert analysis.prefix_tokens == 0
        assert analysis.prefix_text == ""


# --------------------------------------------------------------------------
# Сравнение запросов
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestDiffRequests:
    def test_identical(self):
        diff = diff_requests(make_blocks(), make_blocks())
        assert diff.identical
        assert diff.first_diff_byte is None
        assert diff.first_diff_block is None

    def test_difference_in_question_is_normal(self):
        diff = diff_requests(make_blocks(question="Какая сумма?"), make_blocks(question="Какой НДС?"))
        assert not diff.identical
        assert diff.first_diff_kind == "question"
        assert diff.first_diff_block == 2
        assert not diff.in_stable_block

    def test_difference_in_system_breaks_cache(self):
        diff = diff_requests(make_blocks(system="Система A"), make_blocks(system="Система B"))
        assert diff.first_diff_kind == "system"
        assert diff.first_diff_block == 0
        assert diff.in_stable_block
        assert diff.common_prefix_text == "Система "

    def test_offset_is_in_bytes_not_chars(self):
        a = [PromptBlock("system", "Привет")]
        b = [PromptBlock("system", "Приказ")]
        diff = diff_requests(a, b)
        # «При» = 6 байт; «в» (d0 b2) и «к» (d0 ba) делят первый байт
        assert diff.first_diff_byte == 7
        assert diff.common_prefix_text == "При"

    def test_one_request_is_prefix_of_other(self):
        a = [PromptBlock("system", "abc")]
        b = [PromptBlock("system", "abcdef")]
        diff = diff_requests(a, b)
        assert not diff.identical
        assert diff.first_diff_byte == 3
        assert diff.first_diff_block == 0


@pytest.mark.unit
class TestUnstableSerialization:
    def test_key_order_is_unstable(self):
        a = json.dumps({"a": 1, "b": 2})
        b = json.dumps({"b": 2, "a": 1})
        assert detect_unstable_serialization(a, b)

    def test_whitespace_is_unstable(self):
        assert detect_unstable_serialization('{"a":1}', '{"a": 1}')

    def test_tools_list_reordered_is_unstable(self):
        # список упорядочен: другой порядок tools — другие байты при том же смысле набора
        a = json.dumps([TOOL_A, TOOL_B], sort_keys=True)
        b = json.dumps([TOOL_B, TOOL_A], sort_keys=True)
        assert detect_unstable_serialization(a, b)

    def test_same_string_is_stable(self):
        assert not detect_unstable_serialization('{"a":1}', '{"a":1}')

    def test_changed_meaning_is_not_serialization_problem(self):
        assert not detect_unstable_serialization('{"a":1}', '{"a":2}')

    def test_invalid_json_is_false(self):
        assert not detect_unstable_serialization("{oops", '{"a":1}')


# --------------------------------------------------------------------------
# Проверка кешируемости
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestCheckCacheability:
    def test_clean_prompt_is_cacheable(self):
        report = check_cacheability(make_blocks(tools_text=serialize_tools([TOOL_A])), COUNTER, PROFILE)
        assert report.cacheable
        assert report.issues == ()
        assert report.prefix_tokens >= PROFILE.min_prefix_tokens

    def test_date_in_system_is_reported(self):
        system = "Сегодня 2025-11-29. " + "Отвечай по схеме. " * 30
        report = check_cacheability(make_blocks(system=system), COUNTER, PROFILE)
        assert not report.cacheable
        assert ISSUE_VOLATILE_IN_PREFIX in report.codes
        volatile = next(i for i in report.issues if i.code == ISSUE_VOLATILE_IN_PREFIX)
        assert volatile.block_index == 0

    def test_short_prefix_is_reported(self):
        report = check_cacheability(make_blocks(system="Коротко."), COUNTER, PROFILE)
        assert not report.cacheable
        assert ISSUE_PREFIX_TOO_SHORT in report.codes

    def test_order_violation_is_warning_only(self):
        blocks = [
            PromptBlock("system", "Система. " * 20),
            PromptBlock("tools", serialize_tools([TOOL_A])),
            PromptBlock("question", "Q", stable=False),
        ]
        report = check_cacheability(blocks, COUNTER, PROFILE_ANY)
        assert ISSUE_ORDER_VIOLATION in report.codes
        assert report.cacheable

    def test_unknown_block_kind(self):
        with pytest.raises(ValueError):
            check_cacheability([PromptBlock("sidebar", "x")], COUNTER, PROFILE_ANY)

    def test_unstable_tools_serialization_between_requests(self):
        first = make_blocks(tools_text=json.dumps([TOOL_A, TOOL_B]))
        second = make_blocks(tools_text=json.dumps([TOOL_B, TOOL_A]))
        report = check_cacheability(second, COUNTER, PROFILE, previous=first)
        assert not report.cacheable
        assert ISSUE_UNSTABLE_SERIALIZATION in report.codes
        assert ISSUE_PREFIX_CHANGED not in report.codes

    def test_canonical_serialization_passes_between_requests(self):
        first = make_blocks(tools_text=serialize_tools([TOOL_A, TOOL_B]))
        second = make_blocks(tools_text=serialize_tools([TOOL_B, TOOL_A]), question="Другой вопрос")
        report = check_cacheability(second, COUNTER, PROFILE, previous=first)
        assert report.cacheable

    def test_changed_system_between_requests(self):
        first = make_blocks(system="Система версии 1. " * 12)
        second = make_blocks(system="Система версии 2. " * 12)
        report = check_cacheability(second, COUNTER, PROFILE, previous=first)
        assert not report.cacheable
        assert ISSUE_PREFIX_CHANGED in report.codes
        assert ISSUE_UNSTABLE_SERIALIZATION not in report.codes


# --------------------------------------------------------------------------
# Экономика
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestSavings:
    def test_story_numbers_without_write_premium(self):
        est = estimate_savings(prefix_tokens=4000, variable_tokens=0, output_tokens=0, price=STRONG, hit_rate=0.8)
        assert est.cost_without_cache_rub == pytest.approx(10.8)
        assert est.cost_with_cache_rub == pytest.approx(6.48)
        assert est.prefix_cost_ratio == pytest.approx(0.6)
        assert est.reduction_factor == pytest.approx(10.8 / 6.48)  # около 1,67, а не 4
        assert est.saved_ratio == pytest.approx(0.4)

    def test_write_premium_reduces_savings(self):
        est = estimate_savings(prefix_tokens=4000, variable_tokens=0, output_tokens=0, price=STRONG, hit_rate=0.8, write_multiplier=1.25)
        assert est.cost_with_cache_rub == pytest.approx(7.02)
        assert est.prefix_cost_ratio == pytest.approx(0.65)

    def test_variable_and_output_are_not_discounted(self):
        est = estimate_savings(prefix_tokens=4000, variable_tokens=1000, output_tokens=200, price=STRONG, hit_rate=0.8, requests=10)
        assert est.saved_rub == pytest.approx(10 * 4000 * (2700 - 1620) / 1e6)
        full = 10 * (5000 * 2700 + 200 * 5400) / 1e6
        assert est.cost_without_cache_rub == pytest.approx(full)
        assert est.saved_ratio == pytest.approx(est.saved_rub / full)

    def test_zero_hit_rate_with_premium_is_loss(self):
        est = estimate_savings(prefix_tokens=4000, variable_tokens=0, output_tokens=0, price=STRONG, hit_rate=0.0, write_multiplier=1.25)
        assert est.saved_rub < 0

    def test_no_cached_price_means_no_savings(self):
        est = estimate_savings(prefix_tokens=4000, variable_tokens=0, output_tokens=0, price=ModelPrice(540, 1080), hit_rate=0.9)
        assert est.saved_rub == pytest.approx(0.0)
        assert est.reduction_factor == pytest.approx(1.0)

    @pytest.mark.parametrize("kwargs", [{"hit_rate": 1.5}, {"hit_rate": -0.1}, {"hit_rate": 0.5, "write_multiplier": 0}, {"hit_rate": 0.5, "requests": -1}])
    def test_validation(self, kwargs):
        with pytest.raises(ValueError):
            estimate_savings(prefix_tokens=100, variable_tokens=0, output_tokens=0, price=STRONG, **kwargs)

    def test_breakeven_hit_rate(self):
        assert breakeven_hit_rate(STRONG, 1.0) == 0.0
        assert breakeven_hit_rate(STRONG, 1.25) == pytest.approx(1 / 3)

    def test_breakeven_without_discount_is_error(self):
        with pytest.raises(ValueError):
            breakeven_hit_rate(ModelPrice(100, 200, cached_input_per_mtok=130), 1.25)

    def test_four_times_needs_unrealistic_discount(self):
        # при hit rate 80% чтение кеша должно стоить 1/16 от обычной цены, а не 1/2
        assert required_read_multiplier(4, 0.8) == pytest.approx(0.0625)
        assert required_read_multiplier(2, 0.8) == pytest.approx(0.375)

    def test_four_times_unreachable_with_write_premium(self):
        assert required_read_multiplier(4, 0.75, write_multiplier=1.25) is None

    def test_required_multiplier_validation(self):
        with pytest.raises(ValueError):
            required_read_multiplier(0, 0.5)
        with pytest.raises(ValueError):
            required_read_multiplier(2, 0.0)


# --------------------------------------------------------------------------
# Прогрев
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestWarmup:
    def test_one_prefix_warmup_then_wave(self):
        keys = {f"r{i}": "A" for i in range(1, 6)}
        plan = plan_warmup(keys, max_parallel=2)
        assert plan.warmup_ids == ("r1",)
        assert plan.waves == (("r1",), ("r2", "r3"), ("r4", "r5"))

    def test_warmup_per_unique_prefix(self):
        keys = {"a1": "A", "a2": "A", "b1": "B", "a3": "A", "b2": "B"}
        plan = plan_warmup(keys, max_parallel=4)
        assert plan.warmup_ids == ("a1", "b1")
        assert plan.waves == (("a1", "b1"), ("a2", "a3", "b2"))

    def test_warmups_are_chunked_by_max_parallel(self):
        keys = {"a1": "A", "b1": "B", "c1": "C", "a2": "A"}
        plan = plan_warmup(keys, max_parallel=2)
        assert plan.waves == (("a1", "b1"), ("c1",), ("a2",))

    def test_every_request_exactly_once(self):
        keys = {f"r{i}": "AB"[i % 2] for i in range(11)}
        plan = plan_warmup(keys, max_parallel=3)
        flat = [r for wave in plan.waves for r in wave]
        assert sorted(flat) == sorted(keys)
        assert all(len(w) <= 3 for w in plan.waves)

    def test_empty_and_invalid(self):
        plan = plan_warmup({}, max_parallel=2)
        assert plan.waves == () and plan.warmup_ids == ()
        with pytest.raises(ValueError):
            plan_warmup({"r1": "A"}, max_parallel=0)

    def test_cold_wave_pays_write_for_everyone(self):
        cold = estimate_wave_cost(requests=8, prefix_tokens=4000, price=STRONG, write_multiplier=1.25, warmed=False)
        warm = estimate_wave_cost(requests=8, prefix_tokens=4000, price=STRONG, write_multiplier=1.25, warmed=True)
        assert cold == pytest.approx(8 * 4000 * 3375 / 1e6)
        assert warm == pytest.approx(4000 * 3375 / 1e6 + 7 * 4000 * 1350 / 1e6)
        assert warm < cold

    def test_zero_requests_cost_nothing(self):
        assert estimate_wave_cost(requests=0, prefix_tokens=4000, price=STRONG, warmed=True) == 0.0


@pytest.mark.integration
class TestProviderIntegration:
    """Реальный вызов провайдера с замером cached-токенов в usage. Нужен ключ API."""

    def test_second_request_reports_cached_tokens(self):
        pytest.skip("Requires provider API key — run manually")
