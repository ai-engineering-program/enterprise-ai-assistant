import json
from collections import Counter

import pytest

from app.structured.parsing import (
    ParseError,
    ParseErrorKind,
    ParseResult,
    classify_failure,
    parse_model_output,
)

VALID = '{"contract_no": "ДГ-2024/118", "amount": 1250000.5, "vat_included": true}'
EXPECTED = json.loads(VALID)


@pytest.mark.unit
class TestParseSuccess:
    def test_plain_json_object(self):
        result = parse_model_output(VALID)
        assert isinstance(result, ParseResult)
        assert result.ok is True
        assert result.error is None
        assert result.value == EXPECTED
        assert result.raw == VALID

    def test_whitespace_around_json_is_fine(self):
        result = parse_model_output("\n  " + VALID + "  \n")
        assert result.ok
        assert result.value == EXPECTED

    def test_json_array(self):
        result = parse_model_output('[{"inn": "7707083893"}, {"inn": "7728168971"}]')
        assert result.ok
        assert result.value == [{"inn": "7707083893"}, {"inn": "7728168971"}]

    def test_json_null_is_success(self):
        result = parse_model_output("null")
        assert result.ok is True
        assert result.value is None

    def test_valid_json_with_backticks_inside_string_is_success(self):
        raw = '{"note": "см. ```приложение```"}'
        assert parse_model_output(raw).ok


@pytest.mark.unit
class TestParseFailureKinds:
    @pytest.mark.parametrize("raw", ["", "   ", "\n\n\t"])
    def test_empty(self, raw):
        result = parse_model_output(raw)
        assert not result.ok
        assert result.error.kind is ParseErrorKind.EMPTY

    @pytest.mark.parametrize(
        "raw",
        [
            "```json\n" + VALID + "\n```",
            "```\n" + VALID + "\n```",
            "Вот результат:\n```json\n" + VALID + "\n```\nНадеюсь, помог!",
        ],
    )
    def test_markdown_fence(self, raw):
        result = parse_model_output(raw)
        assert not result.ok
        assert result.error.kind is ParseErrorKind.MARKDOWN_FENCE

    @pytest.mark.parametrize(
        "raw",
        [
            "Вот результат: " + VALID,
            VALID + "\n\nЕсли нужны уточнения, напишите.",
            "Конечно!\n" + VALID + "\nГотово.",
        ],
    )
    def test_surrounding_text(self, raw):
        result = parse_model_output(raw)
        assert not result.ok
        assert result.error.kind is ParseErrorKind.SURROUNDING_TEXT

    @pytest.mark.parametrize(
        "raw",
        [
            '{"contract_no": "ДГ-2024/118", "amount": 1250000.5',
            '{"contract_no": "ДГ-2024/118", "parties": [{"inn": "7707083893"',
            '{"contract_no": "ДГ-2024/118", "note": "Договор поставки обору',
            '{"contract_no": ',
            '[{"inn": "7707083893"},',
        ],
    )
    def test_truncated(self, raw):
        result = parse_model_output(raw)
        assert not result.ok
        assert result.error.kind is ParseErrorKind.TRUNCATED

    @pytest.mark.parametrize(
        "raw",
        [
            '{"amount": 100,}',
            "{'amount': 100}",
            '{"amount": 100 "inn": "7707083893"}',
            '{amount: 100}',
            "Извините, я не могу извлечь реквизиты из этого документа.",
        ],
    )
    def test_syntax(self, raw):
        result = parse_model_output(raw)
        assert not result.ok
        assert result.error.kind is ParseErrorKind.SYNTAX

    def test_fence_wins_over_surrounding_text(self):
        raw = "Вот результат:\n```json\n" + VALID + "\n```"
        assert classify_failure(raw).kind is ParseErrorKind.MARKDOWN_FENCE


@pytest.mark.unit
class TestParserContract:
    def test_strict_parser_does_not_repair(self):
        raw = "```json\n" + VALID + "\n```"
        result = parse_model_output(raw)
        assert result.value is None
        assert result.raw == raw

    def test_error_is_typed_and_has_message(self):
        error = parse_model_output('{"a": 1,}').error
        assert isinstance(error, ParseError)
        assert isinstance(error.kind, ParseErrorKind)
        assert error.message

    def test_message_does_not_leak_raw_text(self):
        secret = "7707083893-СЕКРЕТНЫЙ-ИНН"
        error = parse_model_output("Вот результат: " + secret + " {").error
        assert secret not in error.message

    @pytest.mark.parametrize(
        "raw",
        ["{", "}", "[", "]", '"', "```", "```json", "{{{{", '{"a":', "\x00", "🙂", "{\"a\": \"\\u12", "NaN" * 100],
    )
    def test_never_raises_on_garbage(self, raw):
        result = parse_model_output(raw)
        assert isinstance(result, ParseResult)

    def test_poison_batch_does_not_stop_processing(self):
        """Урок 1.1: один «ядовитый» ответ не должен останавливать остальные."""
        responses = (
            [VALID] * 10
            + ["```json\n" + VALID + "\n```"]
            + ["Вот результат: " + VALID]
            + ['{"contract_no": "ДГ-1", "amount": 12']
            + ['{"amount": 1,}']
        )
        results = [parse_model_output(r) for r in responses]
        assert len(results) == 14
        assert sum(r.ok for r in results) == 10
        kinds = Counter(r.error.kind for r in results if not r.ok)
        assert kinds == {
            ParseErrorKind.MARKDOWN_FENCE: 1,
            ParseErrorKind.SURROUNDING_TEXT: 1,
            ParseErrorKind.TRUNCATED: 1,
            ParseErrorKind.SYNTAX: 1,
        }


@pytest.mark.integration
class TestParsingWithRealModel:
    """Требует ключ провайдера. Запуск вручную: pytest -m integration"""

    def test_real_model_output_is_classified(self):
        pytest.skip("Requires LLM provider credentials — run manually")
