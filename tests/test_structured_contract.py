from __future__ import annotations

import pytest
from pydantic import BaseModel

from app.structured.contract import (
    STAGE_GENERATION,
    STAGE_PARSE,
    STAGE_VALIDATE,
    ContractError,
    ContractFailure,
    ContractValidationError,
    FailureAction,
    GenerationRequest,
    LLMResponse,
    OutputContract,
    ParseError,
    fallback_to,
    generate_with_contract,
    return_failure,
)


class Invoice(BaseModel):
    number: str
    amount: float
    vat: float = 0.0


class FakeClient:
    def __init__(self, text: str = "", exc: Exception | None = None):
        self.text = text
        self.exc = exc
        self.requests: list[GenerationRequest] = []

    def complete(self, request: GenerationRequest) -> LLMResponse:
        self.requests.append(request)
        if self.exc:
            raise self.exc
        return LLMResponse(text=self.text, input_tokens=120, output_tokens=30, model="fake-small")


GOOD = '{"number": "СЧ-17", "amount": 1200.5, "vat": 200.08}'


def make(**kw) -> OutputContract:
    return OutputContract(name="invoice_extraction", version="1.0", schema=Invoice, **kw)


@pytest.mark.unit
class TestContractBasics:
    def test_contract_id(self):
        assert make().contract_id == "invoice_extraction@1.0"

    @pytest.mark.parametrize("name,version", [("", "1"), ("a b", "1"), ("x", ""), ("x", " 1")])
    def test_name_and_version_required(self, name, version):
        with pytest.raises(ValueError):
            OutputContract(name=name, version=version, schema=Invoice)

    def test_schema_type_checked(self):
        with pytest.raises(TypeError):
            OutputContract(name="x", version="1", schema=42)

    def test_json_schema_from_pydantic(self):
        js = make().json_schema()
        assert "number" in js["properties"] and "amount" in js["properties"]

    def test_json_schema_from_dict_is_deep_copy(self):
        raw = {"type": "object", "properties": {"a": {"type": "string"}}}
        c = OutputContract(name="x", version="1", schema=raw)
        js = c.json_schema()
        assert js == raw
        js["properties"]["b"] = {}
        assert "b" not in raw["properties"]


@pytest.mark.unit
class TestParseValidate:
    def test_default_parse_json_with_spaces(self):
        assert make().parse('  {"a": 1}\n') == {"a": 1}

    def test_default_parse_failure_is_parse_error(self):
        with pytest.raises(ParseError):
            make().parse("Конечно! Вот JSON: {")

    def test_custom_parser_used(self):
        c = make(parser=lambda text: {"number": text, "amount": 1})
        assert c.parse("A-1") == {"number": "A-1", "amount": 1}

    def test_custom_parser_foreign_exception_becomes_parse_error(self):
        def bad(_text):
            raise KeyError("boom")

        with pytest.raises(ParseError):
            make(parser=bad).parse("x")

    def test_validate_returns_model(self):
        value = make().validate({"number": "A", "amount": 10})
        assert isinstance(value, Invoice) and value.amount == 10

    def test_validate_error_lists_fields(self):
        with pytest.raises(ContractValidationError) as exc:
            make().validate({"number": "A", "amount": "много"})
        assert exc.value.errors
        assert any("amount" in e for e in exc.value.errors)

    def test_extra_validator_applied_after_schema(self):
        def positive(inv):
            if inv.amount <= 0:
                raise ContractValidationError("amount<=0", ["amount: должна быть > 0"])
            return inv

        c = make(extra_validator=positive)
        with pytest.raises(ContractValidationError):
            c.validate({"number": "A", "amount": 0})

    def test_dict_schema_passthrough(self):
        c = OutputContract(name="x", version="1", schema={"type": "object"})
        assert c.validate({"a": 1}) == {"a": 1}

    def test_on_failure_delegates_to_policy(self):
        failure = ContractFailure(stage=STAGE_PARSE, message="m")
        assert make().on_failure(failure).action is FailureAction.RAISE
        assert make(failure_policy=return_failure).on_failure(failure).action is FailureAction.RETURN


@pytest.mark.unit
class TestGenerate:
    def test_happy_path(self):
        client = FakeClient(GOOD)
        res = generate_with_contract(make(), client, "Извлеки реквизиты", model="fake-small")
        assert res.ok and isinstance(res.value, Invoice)
        assert res.contract_id == "invoice_extraction@1.0"
        assert res.input_tokens == 120 and res.output_tokens == 30
        assert res.model == "fake-small" and res.attempts == 1 and not res.fallback_used
        assert res.raw_text == GOOD

    def test_request_carries_contract_metadata(self):
        client = FakeClient(GOOD)
        c = make(generation_params={"temperature": 0})
        generate_with_contract(c, client, "промпт", model="m1")
        req = client.requests[0]
        assert req.prompt == "промпт" and req.model == "m1" and req.attempt == 1
        assert req.contract_name == "invoice_extraction" and req.contract_version == "1.0"
        assert "amount" in req.response_schema["properties"]
        assert req.params["temperature"] == 0

    def test_policy_not_called_on_success(self):
        calls = []

        def spy(failure):
            calls.append(failure)
            return return_failure(failure)

        generate_with_contract(make(failure_policy=spy), FakeClient(GOOD), "p")
        assert calls == []

    def test_parse_failure_raises_by_default(self):
        with pytest.raises(ContractError) as exc:
            generate_with_contract(make(), FakeClient("не json"), "p")
        f = exc.value.failure
        assert f.stage == STAGE_PARSE and f.raw_text == "не json"
        assert f.contract_id == "invoice_extraction@1.0"

    def test_validation_failure_return_policy(self):
        c = make(failure_policy=return_failure)
        res = generate_with_contract(c, FakeClient('{"number": "A", "amount": "x"}'), "p")
        assert res.ok is False and res.value is None
        assert res.failure.stage == STAGE_VALIDATE and res.failure.errors
        assert res.raw_text

    def test_fallback_policy(self):
        c = make(failure_policy=fallback_to({"status": "manual_review"}))
        res = generate_with_contract(c, FakeClient("мусор"), "p")
        assert res.ok and res.fallback_used
        assert res.value == {"status": "manual_review"}
        assert res.failure.stage == STAGE_PARSE

    def test_client_exception_becomes_generation_failure(self):
        c = make(failure_policy=return_failure)
        res = generate_with_contract(c, FakeClient(exc=TimeoutError("timeout")), "p")
        assert res.ok is False and res.failure.stage == STAGE_GENERATION
        assert "timeout" in res.failure.message
        assert res.raw_text == ""

    def test_two_contract_versions_same_client(self):
        client = FakeClient(GOOD)
        a = make()
        b = OutputContract(name="invoice_extraction", version="2.0", schema=Invoice)
        ra = generate_with_contract(a, client, "p")
        rb = generate_with_contract(b, client, "p")
        assert ra.contract_id != rb.contract_id
        assert client.requests[1].contract_version == "2.0"


@pytest.mark.integration
class TestContractIntegration:
    def test_real_provider(self):
        pytest.skip("Нужен реальный LLM-клиент — адаптеры провайдеров появятся в уроке 2.2")
