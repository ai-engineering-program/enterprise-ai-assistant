from __future__ import annotations

import copy
import json

import pytest
from pydantic import BaseModel, ConfigDict, ValidationError

from app.structured.contract import ContractValidationError
from app.structured.failures import (
    EMPTY_RESPONSE,
    INVALID_JSON,
    LEVEL_OK,
    LEVEL_SCHEMA,
    LEVEL_SYNTAX,
    MISSING_FIELD,
    NOT_AN_OBJECT,
    NOT_IN_ENUM,
    NULL_NOT_ALLOWED,
    UNEXPECTED_FIELD,
    WRONG_TYPE,
)
from app.structured.schemas import DocumentExtraction
from app.structured.validation import (
    FieldError,
    ValidationOutcome,
    collect_errors,
    find_open_objects,
    format_errors,
    loc_to_path,
    map_error_type,
    to_classification,
    validate_or_raise,
    validate_response,
)

VALID = {
    "rationale": "В заголовке «Счёт № 45 от 15.03.2025», итого к оплате 120 000 с НДС 20 000",
    "doc_type": "invoice",
    "number": "45",
    "doc_date": "2025-03-15",
    "counterparty_inn": "7707083893",
    "counterparty_name": "ООО «Ромашка»",
    "amount_net": 100000.0,
    "vat_amount": 20000.0,
    "amount_gross": 120000.0,
    "currency": "RUB",
    "status": "unknown",
}


def make(**overrides):
    data = copy.deepcopy(VALID)
    for key, value in overrides.items():
        if value is ...:
            data.pop(key)
        else:
            data[key] = value
    return data


def by_path(outcome: ValidationOutcome) -> dict[str, FieldError]:
    return {e.path: e for e in outcome.errors}


class Nested(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str


class Outer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    items: list[Nested]


@pytest.mark.unit
class TestPaths:
    def test_root(self):
        assert loc_to_path(()) == "$"

    def test_field(self):
        assert loc_to_path(("amount_net",)) == "$.amount_net"

    def test_nested_with_index(self):
        assert loc_to_path(("items", 0, "name")) == "$.items[0].name"

    def test_index_only(self):
        assert loc_to_path(("items", 2)) == "$.items[2]"

    def test_nested_models_real_error(self):
        outcome = validate_response(Outer, {"items": [{"name": "a"}, {"name": 5}]})
        assert outcome.paths == ("$.items[1].name",)


@pytest.mark.unit
class TestMapErrorType:
    @pytest.mark.parametrize(
        "error_type, input_value, expected",
        [
            ("missing", {"a": 1}, MISSING_FIELD),
            ("extra_forbidden", 1, UNEXPECTED_FIELD),
            ("enum", "zzz", NOT_IN_ENUM),
            ("literal_error", "GBP", NOT_IN_ENUM),
            ("model_type", [], NOT_AN_OBJECT),
            ("dict_type", "text", NOT_AN_OBJECT),
            ("string_type", None, NULL_NOT_ALLOWED),
            ("enum", None, NULL_NOT_ALLOWED),
            ("float_parsing", "1 200", WRONG_TYPE),
            ("string_type", 123, WRONG_TYPE),
            ("date_from_datetime_parsing", "15.03.2025", WRONG_TYPE),
        ],
    )
    def test_mapping(self, error_type, input_value, expected):
        assert map_error_type(error_type, input_value) == expected


@pytest.mark.unit
class TestValidateResponse:
    def test_valid_dict_gives_typed_object(self):
        outcome = validate_response(DocumentExtraction, VALID)
        assert outcome.ok
        assert isinstance(outcome.value, DocumentExtraction)
        assert outcome.value.amount_gross == 120000.0
        assert outcome.value.doc_date.isoformat() == "2025-03-15"
        assert outcome.errors == ()
        assert outcome.level == LEVEL_OK

    def test_valid_json_text_and_bytes(self):
        text = json.dumps(VALID, ensure_ascii=False)
        assert validate_response(DocumentExtraction, text).ok
        outcome = validate_response(DocumentExtraction, text.encode("utf-8"))
        assert outcome.ok

    def test_text_keeps_raw_text(self):
        text = json.dumps(VALID)
        assert validate_response(DocumentExtraction, text).raw_text == text

    def test_does_not_mutate_input(self):
        data = make(amount_net="100000")
        snapshot = copy.deepcopy(data)
        validate_response(DocumentExtraction, data)
        assert data == snapshot

    @pytest.mark.parametrize("response", [None, "", "   \n", b""])
    def test_empty_is_syntax_error(self, response):
        outcome = validate_response(DocumentExtraction, response)
        assert not outcome.ok
        assert outcome.level == LEVEL_SYNTAX
        assert outcome.paths == ("$",)
        assert outcome.errors[0].failure_type == EMPTY_RESPONSE

    def test_invalid_json_is_syntax_error(self):
        outcome = validate_response(DocumentExtraction, '{"rationale": "x", ')
        assert outcome.level == LEVEL_SYNTAX
        assert outcome.errors[0].failure_type == INVALID_JSON
        assert outcome.errors[0].path == "$"
        assert outcome.value is None

    def test_json_array_is_not_an_object(self):
        outcome = validate_response(DocumentExtraction, "[1, 2]")
        assert outcome.level == LEVEL_SCHEMA
        assert outcome.errors[0].failure_type == NOT_AN_OBJECT
        assert outcome.errors[0].path == "$"

    def test_missing_field(self):
        outcome = validate_response(DocumentExtraction, make(vat_amount=...))
        errors = by_path(outcome)
        assert set(errors) == {"$.vat_amount"}
        assert errors["$.vat_amount"].failure_type == MISSING_FIELD
        assert outcome.level == LEVEL_SCHEMA

    def test_extra_field_is_rejected(self):
        outcome = validate_response(DocumentExtraction, make(confidence=0.9))
        errors = by_path(outcome)
        assert errors["$.confidence"].failure_type == UNEXPECTED_FIELD

    def test_value_outside_enum(self):
        outcome = validate_response(DocumentExtraction, make(doc_type="receipt", currency="GBP"))
        errors = by_path(outcome)
        assert errors["$.doc_type"].failure_type == NOT_IN_ENUM
        assert errors["$.currency"].failure_type == NOT_IN_ENUM

    def test_null_in_required_non_nullable(self):
        outcome = validate_response(DocumentExtraction, make(rationale=None, status=None))
        errors = by_path(outcome)
        assert errors["$.rationale"].failure_type == NULL_NOT_ALLOWED
        assert errors["$.status"].failure_type == NULL_NOT_ALLOWED

    def test_nullable_field_accepts_null(self):
        outcome = validate_response(DocumentExtraction, make(number=None, amount_net=None))
        assert outcome.ok
        assert outcome.value.number is None

    def test_wrong_type_and_input_repr(self):
        outcome = validate_response(DocumentExtraction, make(amount_net="1 200,50 ₽"))
        error = by_path(outcome)["$.amount_net"]
        assert error.failure_type == WRONG_TYPE
        assert "1 200,50" in error.input_repr

    def test_input_repr_is_truncated(self):
        outcome = validate_response(DocumentExtraction, make(amount_net="9" * 500 + "x"))
        assert 0 < len(by_path(outcome)["$.amount_net"].input_repr) <= 80

    def test_missing_field_has_no_input_repr(self):
        outcome = validate_response(DocumentExtraction, make(number=...))
        assert by_path(outcome)["$.number"].input_repr == ""

    def test_collects_all_errors_not_only_first(self):
        data = make(doc_type="receipt", amount_net="x", currency="GBP", number=...)
        outcome = validate_response(DocumentExtraction, data)
        assert set(outcome.paths) == {"$.doc_type", "$.amount_net", "$.currency", "$.number"}

    def test_bad_date_is_wrong_type(self):
        outcome = validate_response(DocumentExtraction, make(doc_date="15.03.2025"))
        assert by_path(outcome)["$.doc_date"].failure_type == WRONG_TYPE

    def test_lax_mode_coerces_numeric_string(self):
        outcome = validate_response(DocumentExtraction, make(amount_net="100000"))
        assert outcome.ok
        assert outcome.value.amount_net == 100000.0

    def test_strict_mode_rejects_numeric_string(self):
        outcome = validate_response(DocumentExtraction, make(amount_net="100000"), strict=True)
        assert not outcome.ok
        assert by_path(outcome)["$.amount_net"].failure_type == WRONG_TYPE

    def test_strict_mode_accepts_valid_payload(self):
        outcome = validate_response(DocumentExtraction, VALID, strict=True)
        assert outcome.ok
        assert outcome.value.doc_type.value == "invoice"

    def test_strict_mode_with_json_text(self):
        outcome = validate_response(DocumentExtraction, json.dumps(VALID), strict=True)
        assert outcome.ok

    def test_never_raises_on_garbage(self):
        for response in (0, [], "null", "123", '"text"', "{}"):
            outcome = validate_response(DocumentExtraction, response)  # type: ignore[arg-type]
            assert isinstance(outcome, ValidationOutcome)
            assert not outcome.ok


@pytest.mark.unit
class TestCollectErrors:
    def test_from_validation_error(self):
        with pytest.raises(ValidationError) as info:
            DocumentExtraction.model_validate(make(status=None, extra_field=1))
        errors = collect_errors(info.value)
        assert {(e.path, e.failure_type) for e in errors} == {
            ("$.status", NULL_NOT_ALLOWED),
            ("$.extra_field", UNEXPECTED_FIELD),
        }
        assert all(e.error_type for e in errors)
        assert all(e.level == LEVEL_SCHEMA for e in errors)


@pytest.mark.unit
class TestValidateOrRaise:
    def test_returns_instance(self):
        assert isinstance(validate_or_raise(DocumentExtraction, VALID), DocumentExtraction)

    def test_raises_contract_validation_error_with_paths(self):
        with pytest.raises(ContractValidationError) as info:
            validate_or_raise(DocumentExtraction, make(amount_net="abc", doc_type="receipt"))
        lines = info.value.errors
        assert len(lines) == 2
        assert any(line.startswith("$.amount_net:") for line in lines)
        assert any(line.startswith("$.doc_type:") and line.endswith("[not_in_enum]") for line in lines)

    def test_syntax_error_also_raises(self):
        with pytest.raises(ContractValidationError) as info:
            validate_or_raise(DocumentExtraction, "not json")
        assert info.value.errors[0].startswith("$:")


@pytest.mark.unit
class TestFormatAndClassification:
    def test_format_errors(self):
        errors = [FieldError(path="$.amount_net", failure_type=WRONG_TYPE, message="Input should be a valid number")]
        assert format_errors(errors) == ["$.amount_net: Input should be a valid number [wrong_type]"]

    def test_format_empty(self):
        assert format_errors([]) == []

    def test_classification_ok(self):
        classification = to_classification(validate_response(DocumentExtraction, VALID))
        assert classification.level == LEVEL_OK
        assert classification.failures == ()

    def test_classification_schema(self):
        outcome = validate_response(DocumentExtraction, make(doc_type="receipt", vat_amount=...))
        classification = to_classification(outcome)
        assert classification.level == LEVEL_SCHEMA
        pairs = {(f.field, f.type, f.level) for f in classification.failures}
        assert pairs == {
            ("$.doc_type", NOT_IN_ENUM, LEVEL_SCHEMA),
            ("$.vat_amount", MISSING_FIELD, LEVEL_SCHEMA),
        }

    def test_classification_syntax(self):
        classification = to_classification(validate_response(DocumentExtraction, "{oops"))
        assert classification.level == LEVEL_SYNTAX
        assert classification.failures[0].type == INVALID_JSON
        assert classification.failures[0].field == "$"


@pytest.mark.unit
class TestFindOpenObjects:
    def test_forbid_model_is_closed(self):
        assert find_open_objects(DocumentExtraction.model_json_schema()) == []

    def test_default_model_is_open(self):
        class Loose(BaseModel):
            a: int

        assert find_open_objects(Loose.model_json_schema()) == ["#"]

    def test_nested_open_object_in_defs(self):
        class Inner(BaseModel):
            x: int

        class Outer2(BaseModel):
            model_config = ConfigDict(extra="forbid")
            inner: Inner

        assert find_open_objects(Outer2.model_json_schema()) == ["#/$defs/Inner"]

    def test_open_object_inside_array_items(self):
        schema = {
            "type": "object",
            "additionalProperties": False,
            "properties": {"rows": {"type": "array", "items": {"type": "object", "properties": {}}}},
        }
        assert find_open_objects(schema) == ["#/properties/rows/items"]

    def test_additional_properties_true_is_open(self):
        assert find_open_objects({"type": "object", "properties": {}, "additionalProperties": True}) == ["#"]


@pytest.mark.integration
class TestWithContract:
    """Требует выполненных заданий уроков 1.4 (OutputContract) и 3.1."""

    def test_contract_validate_reports_paths(self):
        from app.structured.contract import OutputContract

        contract = OutputContract(name="doc_extraction", version="1.0", schema=DocumentExtraction)
        with pytest.raises(ContractValidationError) as info:
            contract.validate(make(amount_net="abc"))
        assert any("amount_net" in line for line in info.value.errors)
