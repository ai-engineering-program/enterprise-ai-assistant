from __future__ import annotations

import json
from typing import Literal, Optional

import pytest
from pydantic import BaseModel, Field

from app.structured.contract import OutputContract
from app.structured.prompting import (
    DEFAULT_STOP_SEQUENCES,
    BuiltPrompt,
    assemble_prefilled,
    build_prompt,
    compact_schema,
    example_from_schema,
    extract_xml_fields,
    make_prefill,
    merge_xml_fields,
    render_example,
)


class Buyer(BaseModel):
    inn: str
    name: Optional[str] = None


class Invoice(BaseModel):
    document_type: Literal["invoice", "contract"] = Field(description="тип документа")
    number: str
    issue_date: str = Field(json_schema_extra={"format": "date"})
    amount: float
    vat: float = 0.0
    tags: list[str] = []
    buyer: Buyer
    note: Optional[str] = None


CONTRACT = OutputContract(name="invoice_extraction", version="1.0", schema=Invoice)


@pytest.mark.unit
class TestCompactSchema:
    def test_required_and_optional_markers(self):
        text = compact_schema(CONTRACT.json_schema())
        assert "number: string" in text
        assert "vat?: number" in text

    def test_enum_array_and_nested(self):
        text = compact_schema(CONTRACT.json_schema())
        assert '"invoice" | "contract"' in text
        assert "tags?: string[]" in text
        assert "inn: string" in text and "name?:" in text

    def test_nullable_and_description(self):
        text = compact_schema(CONTRACT.json_schema())
        assert "null" in text.split("note?:")[1].splitlines()[0]
        assert "// тип документа" in text

    def test_shorter_than_full_schema(self):
        full = json.dumps(CONTRACT.json_schema(), ensure_ascii=False)
        assert len(compact_schema(CONTRACT.json_schema())) < len(full)


@pytest.mark.unit
class TestExample:
    def test_example_validates_against_model(self):
        example = example_from_schema(CONTRACT.json_schema())
        Invoice.model_validate(example)

    def test_example_is_deterministic(self):
        schema = CONTRACT.json_schema()
        assert example_from_schema(schema) == example_from_schema(schema)

    def test_enum_and_date_format(self):
        example = example_from_schema(CONTRACT.json_schema())
        assert example["document_type"] == "invoice"
        assert example["issue_date"] == "2024-01-31"

    def test_examples_and_default_take_priority(self):
        schema = {
            "type": "object",
            "properties": {
                "inn": {"type": "string", "examples": ["7707083893"]},
                "vat": {"type": "number", "default": 20.0},
            },
        }
        assert example_from_schema(schema) == {"inn": "7707083893", "vat": 20.0}

    def test_render_example_is_valid_json_and_supports_exclude(self):
        text = render_example(CONTRACT, exclude=["note"])
        data = json.loads(text)
        assert "note" not in data and "number" in data


@pytest.mark.unit
class TestPrefill:
    def test_make_prefill(self):
        assert make_prefill() == "{"
        assert make_prefill("") == "{"
        assert make_prefill("document_type") == '{"document_type":'

    def test_bad_field_name(self):
        with pytest.raises(ValueError):
            make_prefill('bad"name')

    def test_assemble_plain(self):
        assert assemble_prefilled("{", '"a": 1}') == '{"a": 1}'

    def test_assemble_with_first_field(self):
        full = assemble_prefilled('{"document_type":', ' "invoice", "number": "42"}')
        assert json.loads(full) == {"document_type": "invoice", "number": "42"}

    def test_assemble_does_not_duplicate_repeated_prefix(self):
        assert assemble_prefilled("{", '{"a": 1}') == '{"a": 1}'

    def test_assemble_empty_prefix(self):
        assert assemble_prefilled("", '{"a": 1}') == '{"a": 1}'


@pytest.mark.unit
class TestBuildPrompt:
    def test_without_prefill(self):
        built = build_prompt(CONTRACT, "Счёт № 42 от 31.01.2024")
        assert isinstance(built, BuiltPrompt)
        assert built.prefill == ""
        assert built.stop_sequences == ()
        assert [m.role for m in built.messages] == ["system", "user"]
        assert built.contract_id == "invoice_extraction@1.0"

    def test_document_in_delimiters(self):
        built = build_prompt(CONTRACT, "Счёт № 42")
        assert "<document>" in built.user and "Счёт № 42" in built.user
        assert "</document>" in built.user

    def test_system_contains_schema_example_and_rules(self):
        built = build_prompt(CONTRACT, "x", instructions="Ты извлекаешь реквизиты.")
        system = built.system
        assert system.startswith("Ты извлекаешь реквизиты.")
        assert "<schema>" in system and "number: string" in system
        assert "<example>" in system and '"document_type": "invoice"' in system
        assert "null" in system

    def test_include_example_false(self):
        built = build_prompt(CONTRACT, "x", include_example=False)
        assert "<example>" not in built.system

    def test_with_prefill(self):
        built = build_prompt(CONTRACT, "x", prefill="{")
        assert built.prefill == "{"
        assert built.messages[-1].role == "assistant"
        assert built.messages[-1].content == "{"
        assert built.stop_sequences == DEFAULT_STOP_SEQUENCES

    def test_custom_stop_sequences(self):
        built = build_prompt(CONTRACT, "x", prefill="{", stop_sequences=["\n```"])
        assert built.stop_sequences == ("\n```",)

    def test_empty_prefill_means_no_prefill(self):
        built = build_prompt(CONTRACT, "x", prefill="")
        assert built.prefill == "" and built.stop_sequences == ()
        assert all(m.role != "assistant" for m in built.messages)

    def test_xml_fields_removed_from_schema_and_example(self):
        built = build_prompt(CONTRACT, "x", xml_fields=["note"])
        assert "note" not in built.system.split("</schema>")[0].split("<schema>")[1]
        assert "<note>" in built.system

    def test_xml_fields_with_prefill_rejected(self):
        with pytest.raises(ValueError):
            build_prompt(CONTRACT, "x", prefill="{", xml_fields=["note"])

    def test_as_dicts(self):
        built = build_prompt(CONTRACT, "x", prefill="{")
        assert built.as_dicts()[-1] == {"role": "assistant", "content": "{"}


@pytest.mark.unit
class TestXmlFields:
    def test_extract_multiline_with_quotes(self):
        text = '{"number": "42"}\n<note>Он сказал: "оплатить\nдо пятницы"</note>'
        assert extract_xml_fields(text, ["note"]) == {"note": 'Он сказал: "оплатить\nдо пятницы"'}

    def test_missing_tag_skipped(self):
        assert extract_xml_fields("{}", ["note"]) == {}

    def test_first_occurrence_only(self):
        text = "<a> one </a> <a>two</a>"
        assert extract_xml_fields(text, ["a"]) == {"a": "one"}

    def test_merge_does_not_mutate_and_overrides(self):
        data = {"number": "42", "note": None}
        merged = merge_xml_fields(data, {"note": "текст"})
        assert merged == {"number": "42", "note": "текст"}
        assert data["note"] is None


@pytest.mark.unit
def test_prefilled_response_roundtrip_through_contract():
    built = build_prompt(CONTRACT, "x", prefill=make_prefill("document_type"))
    continuation = (
        ' "invoice", "number": "42", "issue_date": "2024-01-31", "amount": 1200.0,'
        ' "buyer": {"inn": "7707083893"}}'
    )
    raw = assemble_prefilled(built.prefill, continuation)
    result = CONTRACT.validate(CONTRACT.parse(raw))
    assert result.number == "42"


@pytest.mark.integration
def test_real_provider_prefill():
    pytest.skip("Требует ключей провайдера — адаптеры появятся в уроке 2.2")
