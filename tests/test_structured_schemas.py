from __future__ import annotations

import pytest

from app.structured.schemas import (
    EXTRACTION_FIELD_ORDER,
    DocumentExtraction,
    DocumentStatus,
    DocumentType,
)


def schema() -> dict:
    return DocumentExtraction.model_json_schema()


def resolve_enum(prop: dict, root: dict) -> list[str] | None:
    if "$ref" in prop:
        name = prop["$ref"].split("/")[-1]
        return root["$defs"][name].get("enum")
    return prop.get("enum")


@pytest.mark.unit
class TestDocumentExtractionSchema:
    def test_additional_properties_false(self):
        assert schema()["additionalProperties"] is False

    def test_all_fields_required(self):
        # В strict-режимах провайдеров все поля обязаны быть в required;
        # «может отсутствовать» выражается через null, а не через пропуск поля
        assert set(schema()["required"]) == set(schema()["properties"])

    def test_rationale_goes_before_verdicts(self):
        order = list(schema()["properties"])
        assert order == list(EXTRACTION_FIELD_ORDER)
        assert order.index("rationale") < order.index("doc_type")
        assert order.index("rationale") < order.index("status")

    @pytest.mark.parametrize("field", ["doc_type", "status", "currency"])
    def test_closed_enums_have_escape_value(self, field):
        root = schema()
        values = resolve_enum(root["properties"][field], root)
        assert values is not None and len(values) >= 2
        assert {"other", "unknown"} & set(values)

    def test_enum_classes_have_escape_values(self):
        assert DocumentType.OTHER.value == "other"
        assert DocumentStatus.UNKNOWN.value == "unknown"

    def test_every_field_has_description(self):
        for name, prop in schema()["properties"].items():
            assert prop.get("description", "").strip(), name

    def test_extra_field_is_rejected_by_validator(self):
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            DocumentExtraction.model_validate({"unknown_field": 1})

    def test_expected_public_fields(self):
        assert EXTRACTION_FIELD_ORDER == (
            "rationale", "doc_type", "number", "doc_date", "counterparty_inn", "counterparty_name",
            "amount_net", "vat_amount", "amount_gross", "currency", "status",
        )


@pytest.mark.unit
def test_schema_passes_lint():
    """Зависит от задания урока 2.4 (schema_lint): без него тест пропускается."""
    from app.structured.schema_lint import Severity, lint_schema

    try:
        report = lint_schema(DocumentExtraction)
    except NotImplementedError:
        pytest.skip("schema_lint.py ещё не реализован (урок 2.4)")
    errors = [i for i in report.issues if i.severity == Severity.ERROR]
    assert errors == []
