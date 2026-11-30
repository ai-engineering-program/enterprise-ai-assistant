from __future__ import annotations

import json
from typing import Literal, Optional

import pytest
from pydantic import BaseModel, Field

from app.structured.schema_lint import (
    RULE_DEEP_NESTING,
    RULE_ENUM_WITHOUT_ESCAPE,
    RULE_FREE_STRING,
    RULE_MISSING_DESCRIPTION,
    RULE_SCHEMA_TOO_LARGE,
    RULE_SCORE_BEFORE_REASONING,
    LintConfig,
    Severity,
    check_descriptions,
    check_enum_escape,
    check_field_order,
    check_free_strings,
    check_nesting,
    estimate_schema_tokens,
    lint_schema,
    make_token_counter,
)


def paths(issues) -> set[str]:
    return {i.path for i in issues}


def obj(props: dict, **extra) -> dict:
    return {"type": "object", "properties": props, **extra}


def s(description: str = "поле", **extra) -> dict:
    return {"type": "string", "description": description, **extra}


# Схема со всеми антипаттернами сразу: оценка до обоснования, свободные строки,
# enum без запасного значения, глубокая вложенность, поля без описаний.
BAD_SCHEMA = obj(
    {
        "confidence": {"type": "number"},
        "reasoning": s("Почему выбран такой тип"),
        "doc_type": {"type": "string", "description": "Тип документа"},
        "status": {"type": "string", "enum": ["draft", "signed", "paid"], "description": "Статус"},
        "counterparty": obj(
            {
                "name": s("Название"),
                "bank": obj(
                    {"account": obj({"number": {"type": "string"}}, description="Счёт")},
                    description="Банк",
                ),
            },
            description="Контрагент",
        ),
    }
)

GOOD_SCHEMA = obj(
    {
        "reasoning": s("Кратко: по каким признакам определён тип документа"),
        "doc_type": {
            "type": "string",
            "enum": ["contract", "invoice", "act", "other"],
            "description": "Тип документа; other, если не подходит ни один вариант",
        },
        "number": s("Номер документа как в тексте"),
        "confidence": {"type": "number", "description": "Уверенность 0..1, после reasoning"},
    }
)


class Vendor(BaseModel):
    name: str = Field(description="Название")
    inn: str = Field(description="ИНН")


class InvoiceModel(BaseModel):
    reasoning: str = Field(description="Обоснование")
    doc_kind: Literal["invoice", "act", "other"] = Field(description="Вид документа")
    vendor: Vendor = Field(description="Поставщик")
    note: Optional[str] = Field(default=None, description="Примечание")


# --------------------------------------------------------------------------
# Размер схемы в токенах
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestTokenCounter:
    def test_rounds_up(self):
        counter = make_token_counter(3.0)
        assert counter("a" * 9) == 3
        assert counter("a" * 10) == 4

    def test_empty_is_zero_and_nonempty_at_least_one(self):
        counter = make_token_counter(3.0)
        assert counter("") == 0
        assert counter("a") == 1

    def test_invalid_chars_per_token(self):
        with pytest.raises(ValueError):
            make_token_counter(0)
        with pytest.raises(ValueError):
            make_token_counter(-1.5)


@pytest.mark.unit
class TestEstimateSchemaTokens:
    def test_uses_compact_json_and_injected_counter(self):
        schema = obj({"a": {"type": "string"}})
        expected = len(json.dumps(schema, ensure_ascii=False, separators=(",", ":")))
        assert estimate_schema_tokens(schema, counter=len) == expected

    def test_cyrillic_not_escaped(self):
        schema = obj({"a": s("Номер")})
        text_len = len(json.dumps(schema, ensure_ascii=False, separators=(",", ":")))
        assert estimate_schema_tokens(schema, counter=len) == text_len

    def test_default_heuristic_positive_and_monotonic(self):
        tiny = estimate_schema_tokens(obj({"a": {"type": "string"}}))
        bigger = estimate_schema_tokens(GOOD_SCHEMA)
        assert 0 < tiny < bigger

    def test_default_matches_explicit_counter(self):
        assert estimate_schema_tokens(GOOD_SCHEMA) == estimate_schema_tokens(GOOD_SCHEMA, make_token_counter())

    def test_accepts_pydantic_model(self):
        assert estimate_schema_tokens(InvoiceModel, counter=len) == estimate_schema_tokens(
            InvoiceModel.model_json_schema(), counter=len
        )


# --------------------------------------------------------------------------
# Правила
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestFieldOrder:
    def test_confidence_before_reasoning(self):
        issues = check_field_order(BAD_SCHEMA)
        assert paths(issues) == {"$.confidence"}
        assert issues[0].rule == RULE_SCORE_BEFORE_REASONING
        assert issues[0].severity is Severity.ERROR

    def test_reasoning_first_is_fine(self):
        assert check_field_order(GOOD_SCHEMA) == []

    def test_no_reasoning_field_no_issue(self):
        assert check_field_order(obj({"confidence": {"type": "number"}, "x": s()})) == []

    def test_nested_object_checked_with_path(self):
        schema = obj({"result": obj({"label": s(), "explanation": s()})})
        assert paths(check_field_order(schema)) == {"$.result.label"}

    def test_case_insensitive_and_custom_config(self):
        schema = obj({"Score": {"type": "number"}, "Reasoning": s()})
        assert paths(check_field_order(schema)) == {"$.Score"}
        cfg = LintConfig(verdict_fields=frozenset({"risk"}))
        schema2 = obj({"risk": s(), "reasoning": s()})
        assert paths(check_field_order(schema2, cfg)) == {"$.risk"}
        assert check_field_order(schema, cfg) == []


@pytest.mark.unit
class TestFreeStrings:
    def test_flags_categorical_names(self):
        issues = check_free_strings(BAD_SCHEMA)
        assert paths(issues) == {"$.doc_type"}
        assert issues[0].rule == RULE_FREE_STRING
        assert issues[0].severity is Severity.WARNING

    def test_suffix_match(self):
        schema = obj({"payment_status": {"type": "string"}, "contract_kind": {"type": "string"}})
        assert paths(check_free_strings(schema)) == {"$.payment_status", "$.contract_kind"}

    def test_enum_const_pattern_format_are_not_free(self):
        schema = obj(
            {
                "currency": {"type": "string", "pattern": "^[A-Z]{3}$"},
                "status": {"type": "string", "enum": ["a", "other"]},
                "kind": {"type": "string", "const": "invoice"},
                "label": {"type": "string", "format": "uri"},
            }
        )
        assert check_free_strings(schema) == []

    def test_ordinary_strings_not_flagged(self):
        schema = obj({"number": {"type": "string"}, "inn": {"type": "string"}, "name": {"type": "string"}})
        assert check_free_strings(schema) == []

    def test_literal_from_pydantic_not_flagged(self):
        assert check_free_strings(InvoiceModel) == []

    def test_nullable_free_string_is_flagged(self):
        class M(BaseModel):
            category: Optional[str] = None

        assert paths(check_free_strings(M)) == {"$.category"}


@pytest.mark.unit
class TestEnumEscape:
    def test_enum_without_escape(self):
        issues = check_enum_escape(BAD_SCHEMA)
        assert paths(issues) == {"$.status"}
        assert issues[0].rule == RULE_ENUM_WITHOUT_ESCAPE
        assert issues[0].severity is Severity.ERROR

    def test_other_or_unknown_is_enough_any_case(self):
        schema = obj(
            {
                "a": {"type": "string", "enum": ["x", "y", "other"]},
                "b": {"type": "string", "enum": ["x", "Unknown"]},
            }
        )
        assert check_enum_escape(schema) == []

    def test_array_of_enum(self):
        schema = obj({"tags": {"type": "array", "items": {"type": "string", "enum": ["a", "b"]}}})
        assert paths(check_enum_escape(schema)) == {"$.tags"}

    def test_pydantic_literal_and_optional_literal(self):
        class M(BaseModel):
            kind: Literal["a", "b"]
            level: Optional[Literal["low", "high"]] = None
            fine: Literal["a", "other"] = "other"

        assert paths(check_enum_escape(M)) == {"$.kind", "$.level"}

    def test_single_value_and_non_string_enums_skipped(self):
        schema = obj(
            {
                "one": {"type": "string", "enum": ["only"]},
                "num": {"type": "integer", "enum": [1, 2, 3]},
            }
        )
        assert check_enum_escape(schema) == []


@pytest.mark.unit
class TestNesting:
    def test_depth_three_is_allowed_by_default(self):
        schema = obj({"a": obj({"b": obj({"c": s()})})})
        assert check_nesting(schema) == []

    def test_depth_four_flagged_once_at_first_exceeding_node(self):
        issues = check_nesting(BAD_SCHEMA)
        assert paths(issues) == {"$.counterparty.bank.account"}
        assert issues[0].rule == RULE_DEEP_NESTING

    def test_deeper_levels_not_reported_again(self):
        schema = obj({"a": obj({"b": obj({"c": obj({"d": obj({"e": s()})})})})})
        assert paths(check_nesting(schema)) == {"$.a.b.c"}

    def test_custom_max_depth(self):
        schema = obj({"vendor": obj({"name": s()})})
        assert paths(check_nesting(schema, LintConfig(max_depth=1))) == {"$.vendor"}

    def test_array_of_objects_adds_one_level(self):
        schema = obj({"items": {"type": "array", "items": obj({"sub": obj({"x": s()})})}})
        assert paths(check_nesting(schema, LintConfig(max_depth=2))) == {"$.items[].sub"}

    def test_flat_schema_ok_and_ref_resolution(self):
        assert check_nesting(GOOD_SCHEMA) == []
        assert paths(check_nesting(InvoiceModel, LintConfig(max_depth=1))) == {"$.vendor"}


@pytest.mark.unit
class TestDescriptions:
    def test_missing_description(self):
        issues = check_descriptions(BAD_SCHEMA)
        assert paths(issues) == {"$.confidence", "$.counterparty.bank.account.number"}
        assert all(i.rule == RULE_MISSING_DESCRIPTION for i in issues)

    def test_blank_description_counts_as_missing(self):
        schema = obj({"a": {"type": "string", "description": "   "}})
        assert paths(check_descriptions(schema)) == {"$.a"}

    def test_all_described_is_clean(self):
        assert check_descriptions(GOOD_SCHEMA) == []
        assert check_descriptions(InvoiceModel) == []

    def test_description_taken_from_ref_target(self):
        schema = {
            "type": "object",
            "properties": {"vendor": {"$ref": "#/$defs/V"}},
            "$defs": {"V": {"type": "object", "description": "Поставщик", "properties": {"n": s()}}},
        }
        assert check_descriptions(schema) == []

    def test_missing_description_inside_array_items(self):
        schema = obj({"lines": {"type": "array", "description": "Позиции", "items": obj({"qty": {"type": "integer"}})}})
        assert paths(check_descriptions(schema)) == {"$.lines[].qty"}


# --------------------------------------------------------------------------
# lint_schema
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestLintSchema:
    def test_bad_schema_triggers_all_structural_rules(self):
        report = lint_schema(BAD_SCHEMA, counter=len)
        assert report.rules() == {
            RULE_SCORE_BEFORE_REASONING,
            RULE_FREE_STRING,
            RULE_ENUM_WITHOUT_ESCAPE,
            RULE_DEEP_NESTING,
            RULE_MISSING_DESCRIPTION,
        }
        assert report.ok is False

    def test_good_schema_is_clean(self):
        report = lint_schema(GOOD_SCHEMA)
        assert report.issues == ()
        assert report.ok is True
        assert report.estimated_tokens > 0

    def test_warnings_do_not_break_ok(self):
        schema = obj({"doc_type": {"type": "string", "description": "Тип"}})
        report = lint_schema(schema)
        assert report.rules() == {RULE_FREE_STRING}
        assert report.ok is True

    def test_size_rule_uses_injected_counter_and_threshold(self):
        report = lint_schema(GOOD_SCHEMA, LintConfig(max_schema_tokens=5), counter=len)
        too_large = report.by_rule(RULE_SCHEMA_TOO_LARGE)
        assert len(too_large) == 1
        assert too_large[0].path == "$"
        assert report.estimated_tokens == estimate_schema_tokens(GOOD_SCHEMA, counter=len)
        assert report.issues[-1].rule == RULE_SCHEMA_TOO_LARGE

    def test_size_exactly_at_threshold_is_ok(self):
        size = estimate_schema_tokens(GOOD_SCHEMA, counter=len)
        report = lint_schema(GOOD_SCHEMA, LintConfig(max_schema_tokens=size), counter=len)
        assert RULE_SCHEMA_TOO_LARGE not in report.rules()

    def test_accepts_pydantic_model(self):
        report = lint_schema(InvoiceModel)
        assert RULE_ENUM_WITHOUT_ESCAPE not in report.rules()
        assert report.estimated_tokens == estimate_schema_tokens(InvoiceModel.model_json_schema())

    def test_pydantic_model_with_bad_order_is_error(self):
        class Bad(BaseModel):
            confidence: float = Field(description="Уверенность")
            reasoning: str = Field(description="Обоснование")

        report = lint_schema(Bad)
        assert report.rules() == {RULE_SCORE_BEFORE_REASONING}
        assert report.ok is False

    def test_issue_carries_message(self):
        report = lint_schema(BAD_SCHEMA)
        assert all(i.message for i in report.issues)


@pytest.mark.integration
class TestLintContractSchema:
    """Требует готового OutputContract из урока 1.4."""

    def test_lint_contract_json_schema(self):
        from app.structured.contract import OutputContract

        contract = OutputContract(name="invoice_extraction", version="1.0", schema=InvoiceModel)
        schema = contract.json_schema()
        if not isinstance(schema, dict):
            pytest.skip("Сначала выполните задание урока 1.4 (OutputContract.json_schema)")
        report = lint_schema(schema)
        assert report.ok
