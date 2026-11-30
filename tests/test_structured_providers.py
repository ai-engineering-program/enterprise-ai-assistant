from __future__ import annotations

import copy

import pytest
from pydantic import BaseModel

from app.structured.contract import GenerationRequest, LLMResponse
from app.structured.providers import (
    MODE_PRIORITY,
    PARAM_MODE,
    PARAM_PREFILL,
    PARAM_RESPONSE_FORMAT,
    PARAM_STRUCTURED,
    PARAM_TOOL_CHOICE,
    PARAM_TOOLS,
    CapabilitiesError,
    NoStructuredModeError,
    StructuredCapabilities,
    StructuredLLMClient,
    StructuredMode,
    UnknownModelError,
    build_provider_request,
    capabilities_from_dict,
    load_capabilities,
    select_mode,
    strictify_schema,
)

SCHEMA = {
    "type": "object",
    "properties": {
        "number": {"type": "string"},
        "amount": {"type": "number"},
        "vat": {"type": "number", "default": 0},
    },
    "required": ["number", "amount"],
}

ALL = StructuredCapabilities(strict_schema=True, tool_use=True, json_mode=True, prefill=True)
NONE = StructuredCapabilities()


def make_request(**kw) -> GenerationRequest:
    base = dict(
        prompt="Извлеки реквизиты счёта",
        contract_name="invoice_extraction",
        contract_version="1.0",
        model="strong-default",
        response_schema=SCHEMA,
        params={"temperature": 0},
    )
    base.update(kw)
    return GenerationRequest(**base)


class FakeClient:
    def __init__(self, text: str = '{"number": "A-1", "amount": 100.0}'):
        self.text = text
        self.requests: list[GenerationRequest] = []

    def complete(self, request: GenerationRequest) -> LLMResponse:
        self.requests.append(request)
        return LLMResponse(text=self.text, input_tokens=50, output_tokens=10, model=request.model or "")


def marker_builder(prompt: str, schema: dict) -> str:
    return f"BUILT[{prompt}|{sorted(schema['properties'])}]"


# --------------------------------------------------------------------------
# Типы, уже написанные в заготовке
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestCapabilitiesType:
    def test_modes_follow_priority(self):
        assert ALL.modes() == list(MODE_PRIORITY)
        assert StructuredCapabilities(json_mode=True, prefill=True).modes() == [
            StructuredMode.JSON_MODE,
            StructuredMode.PROMPT_PREFILL,
        ]

    def test_supports(self):
        caps = StructuredCapabilities(tool_use=True)
        assert caps.supports(StructuredMode.TOOL_USE)
        assert not caps.supports(StructuredMode.STRICT_SCHEMA)


# --------------------------------------------------------------------------
# Реестр возможностей
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestCapabilitiesRegistry:
    def test_from_dict(self):
        caps = capabilities_from_dict(
            {"models": {"a": {"strict_schema": True, "json_mode": True}, "b": {}}}
        )
        assert caps["a"] == StructuredCapabilities(strict_schema=True, json_mode=True)
        assert caps["b"] == NONE

    @pytest.mark.parametrize("raw", [{}, {"models": {}}, {"models": []}, {"models": None}])
    def test_models_must_be_nonempty_mapping(self, raw):
        with pytest.raises(CapabilitiesError):
            capabilities_from_dict(raw)

    def test_unknown_flag_is_error(self):
        with pytest.raises(CapabilitiesError):
            capabilities_from_dict({"models": {"a": {"strict_scheme": True}}})  # опечатка

    def test_non_bool_flag_is_error(self):
        with pytest.raises(CapabilitiesError):
            capabilities_from_dict({"models": {"a": {"strict_schema": "yes"}}})

    def test_known_models_check(self):
        raw = {"models": {"strong-default": {}, "ghost-model": {}}}
        with pytest.raises(CapabilitiesError, match="ghost-model"):
            capabilities_from_dict(raw, known_models=["strong-default"])
        assert set(capabilities_from_dict(raw, known_models=["strong-default", "ghost-model"])) == {
            "strong-default",
            "ghost-model",
        }

    def test_load_default_yaml(self):
        caps = load_capabilities()
        assert caps["strong-default"].strict_schema is True
        assert caps["small-local"].modes() == [StructuredMode.PROMPT_PREFILL]

    def test_load_from_file(self, tmp_path):
        p = tmp_path / "caps.yaml"
        p.write_text("models:\n  m1:\n    tool_use: true\n", encoding="utf-8")
        assert load_capabilities(p) == {"m1": StructuredCapabilities(tool_use=True)}


# --------------------------------------------------------------------------
# Выбор режима
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestSelectMode:
    def test_picks_strongest(self):
        assert select_mode(ALL) is StructuredMode.STRICT_SCHEMA
        assert select_mode(StructuredCapabilities(tool_use=True, json_mode=True)) is StructuredMode.TOOL_USE
        assert select_mode(StructuredCapabilities(json_mode=True, prefill=True)) is StructuredMode.JSON_MODE
        assert select_mode(StructuredCapabilities(prefill=True)) is StructuredMode.PROMPT_PREFILL

    def test_nothing_supported(self):
        with pytest.raises(NoStructuredModeError):
            select_mode(NONE)

    def test_preferred_supported(self):
        assert select_mode(ALL, preferred=StructuredMode.JSON_MODE) is StructuredMode.JSON_MODE

    def test_preferred_unsupported_is_not_replaced_silently(self):
        caps = StructuredCapabilities(json_mode=True)
        with pytest.raises(NoStructuredModeError):
            select_mode(caps, preferred=StructuredMode.STRICT_SCHEMA)


# --------------------------------------------------------------------------
# strictify_schema
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestStrictifySchema:
    def test_object_rules(self):
        original = copy.deepcopy(SCHEMA)
        out = strictify_schema(SCHEMA)
        assert SCHEMA == original  # исходная схема не изменена
        assert out["additionalProperties"] is False
        assert out["required"] == ["number", "amount", "vat"]
        assert out["properties"]["number"] == {"type": "string"}
        assert out["properties"]["vat"] == {"anyOf": [{"type": "number"}, {"type": "null"}]}

    def test_already_nullable_not_wrapped_twice(self):
        schema = {
            "type": "object",
            "properties": {"note": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None}},
        }
        out = strictify_schema(schema)
        assert out["required"] == ["note"]
        assert out["properties"]["note"] == {"anyOf": [{"type": "string"}, {"type": "null"}]}

    def test_type_list_with_null_not_wrapped(self):
        schema = {"type": "object", "properties": {"x": {"type": ["string", "null"]}}}
        assert strictify_schema(schema)["properties"]["x"] == {"type": ["string", "null"]}

    def test_nested_objects_and_arrays(self):
        schema = {
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"name": {"type": "string"}, "qty": {"type": "integer"}},
                        "required": ["name"],
                    },
                }
            },
            "required": ["items"],
        }
        item = strictify_schema(schema)["properties"]["items"]["items"]
        assert item["additionalProperties"] is False
        assert item["required"] == ["name", "qty"]
        assert item["properties"]["qty"]["anyOf"][-1] == {"type": "null"}

    def test_defs_are_processed_and_defaults_removed(self):
        schema = {
            "type": "object",
            "properties": {"party": {"$ref": "#/$defs/Party"}},
            "required": ["party"],
            "$defs": {
                "Party": {
                    "type": "object",
                    "properties": {"inn": {"type": "string", "default": ""}},
                }
            },
        }
        out = strictify_schema(schema)
        party = out["$defs"]["Party"]
        assert party["additionalProperties"] is False
        assert party["required"] == ["inn"]
        assert "default" not in str(out)

    def test_pydantic_schema(self):
        class Invoice(BaseModel):
            number: str
            vat: float | None = None

        out = strictify_schema(Invoice.model_json_schema())
        assert out["required"] == ["number", "vat"]
        assert out["additionalProperties"] is False


# --------------------------------------------------------------------------
# build_provider_request
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestBuildProviderRequest:
    def test_strict(self):
        req = make_request()
        out = build_provider_request(req, StructuredMode.STRICT_SCHEMA)
        assert out.prompt == req.prompt
        assert out.params["temperature"] == 0
        assert out.params[PARAM_MODE] == "strict_schema"
        payload = out.params[PARAM_STRUCTURED]
        assert payload["name"] == "invoice_extraction"
        assert payload["strict"] is True
        assert payload["schema"]["additionalProperties"] is False
        assert out.response_schema == SCHEMA

    def test_tool_use(self):
        out = build_provider_request(make_request(), StructuredMode.TOOL_USE)
        tools = out.params[PARAM_TOOLS]
        assert len(tools) == 1
        assert tools[0]["name"] == "invoice_extraction"
        assert tools[0]["parameters"] == SCHEMA
        assert out.params[PARAM_TOOL_CHOICE] == {"type": "tool", "name": "invoice_extraction"}
        assert out.prompt == "Извлеки реквизиты счёта"

    def test_json_mode_puts_schema_into_prompt(self):
        out = build_provider_request(
            make_request(), StructuredMode.JSON_MODE, prompt_builder=marker_builder
        )
        assert out.params[PARAM_RESPONSE_FORMAT] == {"type": "json_object"}
        assert out.prompt == "BUILT[Извлеки реквизиты счёта|['amount', 'number', 'vat']]"

    def test_prefill(self):
        out = build_provider_request(
            make_request(), StructuredMode.PROMPT_PREFILL, prompt_builder=marker_builder, prefill='{"number":'
        )
        assert out.params[PARAM_PREFILL] == '{"number":'
        assert out.prompt.startswith("BUILT[")

    def test_default_builder_mentions_schema(self):
        out = build_provider_request(make_request(), StructuredMode.JSON_MODE)
        assert "number" in out.prompt and out.prompt.startswith("Извлеки реквизиты счёта")

    def test_original_request_not_mutated(self):
        req = make_request()
        build_provider_request(req, StructuredMode.TOOL_USE)
        assert dict(req.params) == {"temperature": 0}

    def test_schema_required(self):
        with pytest.raises(ValueError):
            build_provider_request(make_request(response_schema=None), StructuredMode.JSON_MODE)

    @pytest.mark.parametrize("mode", [StructuredMode.STRICT_SCHEMA, StructuredMode.TOOL_USE])
    def test_root_must_be_object(self, mode):
        with pytest.raises(ValueError):
            build_provider_request(make_request(response_schema={"type": "array", "items": {}}), mode)


# --------------------------------------------------------------------------
# StructuredLLMClient
# --------------------------------------------------------------------------


CAPS = {
    "strong-default": StructuredCapabilities(strict_schema=True, tool_use=True, json_mode=True),
    "mid-domestic": StructuredCapabilities(tool_use=True, json_mode=True),
    "small-local": StructuredCapabilities(prefill=True),
    "legacy": NONE,
}


@pytest.mark.unit
class TestStructuredLLMClient:
    def test_mode_for_each_model(self):
        client = StructuredLLMClient(FakeClient(), CAPS)
        assert client.mode_for("strong-default") is StructuredMode.STRICT_SCHEMA
        assert client.mode_for("mid-domestic") is StructuredMode.TOOL_USE
        assert client.mode_for("small-local") is StructuredMode.PROMPT_PREFILL

    def test_unknown_model(self):
        client = StructuredLLMClient(FakeClient(), CAPS)
        with pytest.raises(UnknownModelError):
            client.mode_for("no-such-model")

    def test_model_required(self):
        client = StructuredLLMClient(FakeClient(), CAPS)
        with pytest.raises(ValueError):
            client.mode_for(None)

    def test_default_model(self):
        client = StructuredLLMClient(FakeClient(), CAPS, default_model="mid-domestic")
        assert client.mode_for(None) is StructuredMode.TOOL_USE

    def test_no_mode_for_model(self):
        client = StructuredLLMClient(FakeClient(), CAPS)
        with pytest.raises(NoStructuredModeError):
            client.complete(make_request(model="legacy"))

    def test_complete_strict_passes_to_inner(self):
        inner = FakeClient()
        client = StructuredLLMClient(inner, CAPS)
        resp = client.complete(make_request(model="strong-default"))
        sent = inner.requests[0]
        assert sent.params[PARAM_MODE] == "strict_schema"
        assert resp.text == '{"number": "A-1", "amount": 100.0}'
        assert resp.input_tokens == 50

    def test_default_model_is_fixed_in_request(self):
        inner = FakeClient()
        client = StructuredLLMClient(inner, CAPS, default_model="mid-domestic")
        client.complete(make_request(model=None))
        assert inner.requests[0].model == "mid-domestic"
        assert inner.requests[0].params[PARAM_MODE] == "tool_use"

    def test_prefill_is_prepended_to_response(self):
        inner = FakeClient(text='"number": "A-1", "amount": 100.0}')
        client = StructuredLLMClient(inner, CAPS, prompt_builder=marker_builder, prefill="{")
        resp = client.complete(make_request(model="small-local"))
        assert resp.text == '{"number": "A-1", "amount": 100.0}'
        assert inner.requests[0].prompt.startswith("BUILT[")

    def test_preferred_mode_override(self):
        inner = FakeClient()
        client = StructuredLLMClient(inner, CAPS, preferred_mode=StructuredMode.JSON_MODE)
        client.complete(make_request(model="strong-default"))
        assert inner.requests[0].params[PARAM_MODE] == "json_mode"
        with pytest.raises(NoStructuredModeError):
            client.complete(make_request(model="small-local"))

    def test_text_unchanged_for_non_prefill_modes(self):
        inner = FakeClient(text='{"a": 1}')
        client = StructuredLLMClient(inner, CAPS)
        assert client.complete(make_request(model="mid-domestic")).text == '{"a": 1}'


@pytest.mark.unit
class TestWithContract:
    """Требует выполненного задания урока 1.4 (generate_with_contract)."""

    def test_adapter_works_as_llm_client(self):
        from app.structured.contract import OutputContract, generate_with_contract

        class Invoice(BaseModel):
            number: str
            amount: float

        inner = FakeClient(text='"number": "A-1", "amount": 100.0}')
        client = StructuredLLMClient(inner, CAPS)
        contract = OutputContract(name="invoice_extraction", version="1.0", schema=Invoice)
        result = generate_with_contract(contract, client, "Извлеки реквизиты", model="small-local")
        assert result.ok
        assert result.value.number == "A-1"
        assert inner.requests[0].params[PARAM_MODE] == "prompt_prefill"


@pytest.mark.integration
class TestProvidersIntegration:
    """Нужны ключи провайдера и SDK-клиент. Запускать вручную."""

    def test_real_provider_roundtrip(self):
        pytest.skip("Requires provider API key — run manually")
