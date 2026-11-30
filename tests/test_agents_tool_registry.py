from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict, Field

from app.agents.loop import ModelTurn, UnknownAgentToolError
from app.agents.tool_registry import (
    FORMAT_ANTHROPIC,
    FORMAT_OPENAI,
    MAX_NAME_LENGTH,
    PARAM_TOOL_DESCRIPTIONS,
    SIDE_EFFECT_IRREVERSIBLE,
    SIDE_EFFECT_READ,
    SIDE_EFFECT_REVERSIBLE_WRITE,
    AgentToolRegistry,
    CreateTicketArgs,
    ExecutableTool,
    TicketResult,
    ToolArgumentsError,
    ToolBinding,
    ToolCallFormatError,
    ToolResultError,
    ToolSpec,
    build_agent_model,
    clean_schema,
    serialize_result,
    tool_call_from_provider,
    validate_arguments,
)
from app.routing.tools import DEFAULT_TOOLS, Tool
from app.structured.contract import GenerationRequest, LLMResponse


# --------------------------------------------------------------------------
# Вспомогательные модели и фабрики
# --------------------------------------------------------------------------


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class OrderArgs(Strict):
    order_id: str = Field(pattern=r"^ORD-\d+$", description="Номер заказа, например ORD-1042")


class OrderResult(Strict):
    status: str
    eta_days: int


class Item(Strict):
    sku: str = Field(description="Артикул")
    qty: int = Field(ge=1, description="Количество")


class CartArgs(Strict):
    items: list[Item] = Field(description="Позиции корзины")


class TitleArgs(Strict):
    """Поле с именем title: ключ в properties, а не ключевое слово схемы."""

    title: str = Field(description="Заголовок тикета")
    note: str = ""


def create_ticket_spec(**kw: Any) -> ToolSpec:
    return ToolSpec(
        name=kw.pop("name", "create_ticket"),
        description=kw.pop("description", "Создаёт тикет в Jira. Вызывайте после согласия клиента; для поиска тикетов не годится."),
        args_model=kw.pop("args_model", CreateTicketArgs),
        result_model=kw.pop("result_model", TicketResult),
        side_effect=kw.pop("side_effect", SIDE_EFFECT_REVERSIBLE_WRITE),
        namespace=kw.pop("namespace", ""),
    )


class Recorder:
    """fn инструмента: запоминает, что получил."""

    def __init__(self, result: Any = None) -> None:
        self.calls: list[Any] = []
        self.result = result

    def __call__(self, args: Any) -> Any:
        self.calls.append(args)
        return self.result


def order_tool(result: Any = None) -> tuple[ExecutableTool, Recorder]:
    rec = Recorder(result if result is not None else {"status": "в пути", "eta_days": 2})
    spec = ToolSpec("order_status", "Статус заказа по номеру", OrderArgs, OrderResult)
    return ExecutableTool(spec, rec), rec


def ticket_tool() -> tuple[ExecutableTool, Recorder]:
    rec = Recorder(TicketResult(key="SUP-1", url="https://jira.example/SUP-1"))
    return ExecutableTool(create_ticket_spec(), rec), rec


class CharCounter:
    def count(self, text: str) -> int:
        return len(text)


def walk_nodes(node: Any):
    """Все словари-схемы; ключи внутри properties/$defs не считаем узлами-ключевыми словами."""
    if isinstance(node, dict):
        yield node
        for key, val in node.items():
            if key in ("properties", "$defs"):
                for sub in val.values():
                    yield from walk_nodes(sub)
            elif key not in ("enum", "const", "default", "examples"):
                yield from walk_nodes(val)
    elif isinstance(node, list):
        for x in node:
            yield from walk_nodes(x)


# --------------------------------------------------------------------------
# ToolSpec
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestToolSpec:
    def test_valid_spec_defaults(self):
        spec = ToolSpec("order_status", "Статус заказа", OrderArgs)
        assert spec.qualified_name == "order_status"
        assert spec.side_effect == SIDE_EFFECT_READ
        assert spec.namespace == ""
        assert spec.result_model is None

    def test_namespace_goes_into_qualified_name(self):
        spec = ToolSpec("create_ticket", "Создаёт тикет", CreateTicketArgs, namespace="jira")
        assert spec.name == "create_ticket"
        assert spec.qualified_name == "jira__create_ticket"

    @pytest.mark.parametrize("name", ["", "Create", "create-ticket", "1ticket", "create ticket", "тикет", "a__b", "_x"])
    def test_bad_names_rejected(self, name):
        with pytest.raises(ValueError):
            ToolSpec(name, "Описание", OrderArgs)

    @pytest.mark.parametrize("namespace", ["Jira", "ji ra", "a__b", "1x", "jira-prod"])
    def test_bad_namespace_rejected(self, namespace):
        with pytest.raises(ValueError):
            ToolSpec("order_status", "Описание", OrderArgs, namespace=namespace)

    def test_qualified_name_length_limit(self):
        ToolSpec("a" * MAX_NAME_LENGTH, "Описание", OrderArgs)
        with pytest.raises(ValueError):
            ToolSpec("a" * (MAX_NAME_LENGTH + 1), "Описание", OrderArgs)
        with pytest.raises(ValueError):
            ToolSpec("a" * (MAX_NAME_LENGTH - 3), "Описание", OrderArgs, namespace="ns")

    @pytest.mark.parametrize("description", ["", "   ", "\n\t"])
    def test_blank_description_rejected(self, description):
        with pytest.raises(ValueError):
            ToolSpec("order_status", description, OrderArgs)

    def test_unknown_side_effect_rejected(self):
        with pytest.raises(ValueError):
            ToolSpec("order_status", "Описание", OrderArgs, side_effect="write")

    def test_all_side_effect_classes_accepted(self):
        for effect in (SIDE_EFFECT_READ, SIDE_EFFECT_REVERSIBLE_WRITE, SIDE_EFFECT_IRREVERSIBLE):
            assert ToolSpec("order_status", "Описание", OrderArgs, side_effect=effect).side_effect == effect

    def test_args_model_must_be_pydantic_class(self):
        with pytest.raises(TypeError):
            ToolSpec("order_status", "Описание", dict)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            ToolSpec("order_status", "Описание", OrderArgs(order_id="ORD-1"))  # type: ignore[arg-type]

    def test_result_model_must_be_pydantic_class(self):
        with pytest.raises(TypeError):
            ToolSpec("order_status", "Описание", OrderArgs, result_model=dict)  # type: ignore[arg-type]

    def test_args_model_must_forbid_extra(self):
        class Loose(BaseModel):
            x: int = 0

        with pytest.raises(ValueError):
            ToolSpec("order_status", "Описание", Loose)

    def test_from_passport_takes_name_and_description(self):
        passport = next(t for t in DEFAULT_TOOLS if t.name == "ticket_stats")
        spec = ToolSpec.from_passport(passport, OrderArgs, side_effect=SIDE_EFFECT_READ, namespace="jira")
        assert spec.name == "ticket_stats"
        assert spec.description == passport.description
        assert spec.qualified_name == "jira__ticket_stats"


# --------------------------------------------------------------------------
# Схема
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestSchema:
    def test_clean_schema_removes_titles(self):
        raw = {"title": "Root", "type": "object", "properties": {"a": {"title": "A", "type": "string"}}}
        cleaned = clean_schema(raw)
        assert cleaned == {"type": "object", "properties": {"a": {"type": "string"}}}

    def test_clean_schema_does_not_mutate_input(self):
        raw = {"title": "Root", "type": "object", "properties": {"a": {"title": "A", "type": "string"}}}
        snapshot = json.loads(json.dumps(raw))
        clean_schema(raw)
        assert raw == snapshot

    def test_clean_schema_keeps_property_named_title(self):
        raw = {
            "title": "Root",
            "type": "object",
            "properties": {"title": {"title": "Title", "type": "string"}},
            "required": ["title"],
        }
        cleaned = clean_schema(raw)
        assert "title" in cleaned["properties"]
        assert cleaned["properties"]["title"] == {"type": "string"}
        assert cleaned["required"] == ["title"]

    def test_clean_schema_does_not_touch_literal_values(self):
        raw = {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "enum": ["title", "body"]},
                "meta": {"type": "object", "default": {"title": "x"}},
                "kind": {"const": "title"},
            },
        }
        cleaned = clean_schema(raw)
        assert cleaned["properties"]["mode"]["enum"] == ["title", "body"]
        assert cleaned["properties"]["meta"]["default"] == {"title": "x"}
        assert cleaned["properties"]["kind"] == {"const": "title"}

    def test_clean_schema_walks_defs_and_lists(self):
        raw = {
            "title": "Root",
            "$defs": {"Item": {"title": "Item", "type": "object", "properties": {"sku": {"title": "Sku", "type": "string"}}}},
            "properties": {"x": {"anyOf": [{"title": "A", "type": "integer"}, {"type": "null"}]}},
        }
        cleaned = clean_schema(raw)
        assert cleaned["$defs"]["Item"] == {"type": "object", "properties": {"sku": {"type": "string"}}}
        assert cleaned["properties"]["x"]["anyOf"] == [{"type": "integer"}, {"type": "null"}]

    def test_parameters_schema_of_create_ticket(self):
        schema = create_ticket_spec().parameters_schema()
        assert schema["type"] == "object"
        assert list(schema["properties"]) == ["summary", "priority", "component"]
        assert schema["properties"]["priority"]["minimum"] == 1
        assert schema["properties"]["priority"]["maximum"] == 4
        assert schema["properties"]["priority"]["description"].startswith("Приоритет Jira")
        assert schema["additionalProperties"] is False
        assert set(schema["required"]) == {"summary", "priority", "component"}

    def test_component_is_enum_in_schema(self):
        schema = create_ticket_spec().parameters_schema()
        assert schema["properties"]["component"]["enum"] == ["billing", "delivery", "account"]

    def test_unknown_component_lists_allowed_values(self):
        with pytest.raises(ToolArgumentsError) as info:
            validate_arguments(create_ticket_spec(), {"summary": "Не пришёл заказ", "priority": 2, "component": "shipping"})
        assert info.value.errors[0].startswith("component: ")
        assert "delivery" in info.value.errors[0]

    def test_parameters_schema_has_no_title_keywords(self):
        for node in walk_nodes(create_ticket_spec().parameters_schema()):
            assert "title" not in node

    def test_parameters_schema_keeps_title_field(self):
        spec = ToolSpec("create_ticket", "Создаёт тикет", TitleArgs)
        schema = spec.parameters_schema()
        assert list(schema["properties"]) == ["title", "note"]

    def test_parameters_schema_nested_model(self):
        schema = ToolSpec("make_cart", "Корзина", CartArgs).parameters_schema()
        assert "$defs" in schema
        assert "Item" in schema["$defs"]
        for node in walk_nodes(schema):
            assert "title" not in node

    def test_parameters_schema_is_fresh_each_call(self):
        spec = create_ticket_spec()
        first = spec.parameters_schema()
        first["properties"].clear()
        assert spec.parameters_schema()["properties"]

    def test_undocumented_fields(self):
        class Args(Strict):
            a: int = Field(description="есть")
            b: int
            c: str = Field(default="", description="  ")
            d: int = Field(default=0, description="тоже есть")

        spec = ToolSpec("probe", "Описание", Args)
        assert spec.undocumented_fields() == ("b", "c")
        assert create_ticket_spec().undocumented_fields() == ()


# --------------------------------------------------------------------------
# Описания для провайдеров
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestProviderFormats:
    def test_openai_shape(self):
        spec = create_ticket_spec()
        payload = spec.to_openai()
        assert set(payload) == {"type", "function"}
        assert payload["type"] == "function"
        fn = payload["function"]
        assert set(fn) == {"name", "description", "parameters"}
        assert fn["name"] == "create_ticket"
        assert fn["description"] == spec.description
        assert fn["parameters"] == spec.parameters_schema()

    def test_anthropic_shape(self):
        spec = create_ticket_spec()
        payload = spec.to_anthropic()
        assert set(payload) == {"name", "description", "input_schema"}
        assert payload["name"] == "create_ticket"
        assert payload["description"] == spec.description
        assert payload["input_schema"] == spec.parameters_schema()

    def test_both_formats_share_one_schema(self):
        spec = create_ticket_spec()
        assert spec.to_openai()["function"]["parameters"] == spec.to_anthropic()["input_schema"]

    def test_namespace_in_provider_name(self):
        spec = create_ticket_spec(namespace="jira")
        assert spec.to_openai()["function"]["name"] == "jira__create_ticket"
        assert spec.to_anthropic()["name"] == "jira__create_ticket"

    def test_internal_fields_do_not_leak(self):
        spec = create_ticket_spec(side_effect=SIDE_EFFECT_IRREVERSIBLE)
        text = json.dumps([spec.to_openai(), spec.to_anthropic()], ensure_ascii=False)
        assert "side_effect" not in text
        assert SIDE_EFFECT_IRREVERSIBLE not in text

    def test_payload_is_json_serializable(self):
        spec = create_ticket_spec()
        json.dumps(spec.to_openai())
        json.dumps(spec.to_anthropic())

    def test_payload_does_not_alias_spec_schema(self):
        spec = create_ticket_spec()
        spec.to_openai()["function"]["parameters"]["properties"].clear()
        assert spec.to_openai()["function"]["parameters"]["properties"]


# --------------------------------------------------------------------------
# Проверка аргументов
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestValidateArguments:
    GOOD = {"summary": "Не пришёл заказ", "priority": 2, "component": "delivery"}

    def test_valid_arguments_return_model(self):
        args = validate_arguments(create_ticket_spec(), self.GOOD)
        assert isinstance(args, CreateTicketArgs)
        assert args.priority == 2

    def test_story_incident_priority_word(self):
        # «срочно» вместо числа: модель получает понятную ошибку с именем поля
        with pytest.raises(ToolArgumentsError) as info:
            validate_arguments(create_ticket_spec(), {**self.GOOD, "priority": "срочно"})
        assert info.value.tool == "create_ticket"
        assert len(info.value.errors) == 1
        assert info.value.errors[0].startswith("priority: ")

    def test_out_of_range_priority(self):
        with pytest.raises(ToolArgumentsError) as info:
            validate_arguments(create_ticket_spec(), {**self.GOOD, "priority": 7})
        assert info.value.errors[0].startswith("priority: ")

    def test_missing_field_message(self):
        bad = {k: v for k, v in self.GOOD.items() if k != "component"}
        with pytest.raises(ToolArgumentsError) as info:
            validate_arguments(create_ticket_spec(), bad)
        assert info.value.errors == ("component: обязательное поле отсутствует",)

    def test_extra_field_lists_allowed(self):
        with pytest.raises(ToolArgumentsError) as info:
            validate_arguments(create_ticket_spec(), {**self.GOOD, "urgent": True})
        assert info.value.errors == ("urgent: неизвестное поле; допустимые: summary, priority, component",)

    def test_all_errors_reported_in_order(self):
        with pytest.raises(ToolArgumentsError) as info:
            validate_arguments(create_ticket_spec(), {"summary": "abc", "priority": "high"})
        paths = [e.split(":")[0] for e in info.value.errors]
        assert paths == ["summary", "priority", "component"]

    def test_nested_path(self):
        spec = ToolSpec("make_cart", "Корзина", CartArgs)
        with pytest.raises(ToolArgumentsError) as info:
            validate_arguments(spec, {"items": [{"sku": "A", "qty": 1}, {"sku": "B", "qty": 0}]})
        assert info.value.errors[0].startswith("items[1].qty: ")

    def test_non_mapping_arguments(self):
        for bad in ("priority=1", [1, 2], None, 5):
            with pytest.raises(ToolArgumentsError) as info:
                validate_arguments(create_ticket_spec(), bad)  # type: ignore[arg-type]
            assert info.value.errors == ("$: аргументы должны быть объектом",)

    def test_error_text_is_readable_for_model(self):
        with pytest.raises(ToolArgumentsError) as info:
            validate_arguments(create_ticket_spec(), {**self.GOOD, "priority": "срочно"})
        text = str(info.value)
        assert "create_ticket" in text
        assert "- priority: " in text
        assert "повторите вызов" in text

    def test_does_not_mutate_arguments(self):
        arguments = dict(self.GOOD)
        validate_arguments(create_ticket_spec(), arguments)
        assert arguments == self.GOOD

    def test_namespaced_tool_error_uses_qualified_name(self):
        with pytest.raises(ToolArgumentsError) as info:
            validate_arguments(create_ticket_spec(namespace="jira"), {})
        assert info.value.tool == "jira__create_ticket"


# --------------------------------------------------------------------------
# Результат
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestSerializeResult:
    def test_without_result_model_uses_str(self):
        spec = ToolSpec("order_status", "Описание", OrderArgs)
        assert serialize_result(spec, "в пути") == "в пути"
        assert serialize_result(spec, 42) == "42"

    def test_dict_is_validated_and_dumped(self):
        spec = ToolSpec("order_status", "Описание", OrderArgs, OrderResult)
        text = serialize_result(spec, {"status": "в пути", "eta_days": 2})
        assert json.loads(text) == {"status": "в пути", "eta_days": 2}
        assert "в пути" in text          # кириллица не превращается в \uXXXX
        assert " " not in text.replace("в пути", "")  # компактный JSON

    def test_model_instance_accepted(self):
        spec = ToolSpec("order_status", "Описание", OrderArgs, OrderResult)
        text = serialize_result(spec, OrderResult(status="доставлен", eta_days=0))
        assert json.loads(text)["status"] == "доставлен"

    def test_invalid_dict_raises_result_error(self):
        spec = ToolSpec("order_status", "Описание", OrderArgs, OrderResult)
        with pytest.raises(ToolResultError) as info:
            serialize_result(spec, {"status": "в пути"})
        assert info.value.tool == "order_status"
        assert info.value.errors

    def test_wrong_type_raises_result_error(self):
        spec = ToolSpec("order_status", "Описание", OrderArgs, OrderResult)
        with pytest.raises(ToolResultError):
            serialize_result(spec, "в пути")
        with pytest.raises(ToolResultError):
            serialize_result(spec, TicketResult(key="A-1", url="u"))


# --------------------------------------------------------------------------
# Вызов от провайдера -> ToolCall
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestToolCallFromProvider:
    def test_openai_arguments_string(self):
        payload = {
            "id": "call_1",
            "type": "function",
            "function": {"name": "create_ticket", "arguments": '{"priority": 2, "summary": "Не пришёл заказ"}'},
        }
        call = tool_call_from_provider(payload, FORMAT_OPENAI)
        assert call.name == "create_ticket"
        assert dict(call.arguments) == {"priority": 2, "summary": "Не пришёл заказ"}

    def test_openai_empty_arguments(self):
        payload = {"type": "function", "function": {"name": "ping", "arguments": ""}}
        assert dict(tool_call_from_provider(payload, FORMAT_OPENAI).arguments) == {}

    def test_openai_dict_arguments_accepted(self):
        payload = {"type": "function", "function": {"name": "ping", "arguments": {"a": 1}}}
        assert dict(tool_call_from_provider(payload, FORMAT_OPENAI).arguments) == {"a": 1}

    @pytest.mark.parametrize("arguments", ["{bad json", "[1, 2]", "42", '"text"'])
    def test_openai_bad_arguments(self, arguments):
        payload = {"type": "function", "function": {"name": "ping", "arguments": arguments}}
        with pytest.raises(ToolCallFormatError):
            tool_call_from_provider(payload, FORMAT_OPENAI)

    def test_anthropic_input_dict(self):
        payload = {"type": "tool_use", "id": "toolu_1", "name": "create_ticket", "input": {"priority": 1}}
        call = tool_call_from_provider(payload, FORMAT_ANTHROPIC)
        assert call.name == "create_ticket"
        assert dict(call.arguments) == {"priority": 1}

    def test_anthropic_missing_input_is_empty(self):
        assert dict(tool_call_from_provider({"type": "tool_use", "name": "ping"}, FORMAT_ANTHROPIC).arguments) == {}

    def test_anthropic_input_must_be_object(self):
        with pytest.raises(ToolCallFormatError):
            tool_call_from_provider({"type": "tool_use", "name": "ping", "input": "text"}, FORMAT_ANTHROPIC)

    @pytest.mark.parametrize(
        "payload",
        [
            {},
            {"type": "function"},
            {"type": "function", "function": {}},
            {"type": "function", "function": {"name": "", "arguments": "{}"}},
            {"type": "function", "function": {"name": 5, "arguments": "{}"}},
            "create_ticket",
            None,
        ],
    )
    def test_openai_malformed_payload(self, payload):
        with pytest.raises(ToolCallFormatError):
            tool_call_from_provider(payload, FORMAT_OPENAI)  # type: ignore[arg-type]

    @pytest.mark.parametrize("payload", [{}, {"type": "tool_use"}, {"name": ""}, {"name": None}, "x", None])
    def test_anthropic_malformed_payload(self, payload):
        with pytest.raises(ToolCallFormatError):
            tool_call_from_provider(payload, FORMAT_ANTHROPIC)  # type: ignore[arg-type]

    def test_unknown_format(self):
        with pytest.raises(ValueError):
            tool_call_from_provider({"name": "x"}, "gemini")


# --------------------------------------------------------------------------
# Реестр
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestRegistry:
    def test_registration_order_and_membership(self):
        order, _ = order_tool()
        ticket, _ = ticket_tool()
        reg = AgentToolRegistry([order, ticket])
        assert reg.names() == ("order_status", "create_ticket")
        assert len(reg) == 2
        assert "create_ticket" in reg
        assert "nope" not in reg
        assert 5 not in reg

    def test_empty_registry_is_allowed(self):
        reg = AgentToolRegistry()
        assert len(reg) == 0
        assert reg.names() == ()
        assert reg.as_tools() == {}
        assert reg.describe(FORMAT_OPENAI) == []

    def test_duplicate_rejected(self):
        order, _ = order_tool()
        reg = AgentToolRegistry([order])
        with pytest.raises(ValueError):
            reg.register(order)

    def test_same_name_in_different_namespaces_is_not_duplicate(self):
        a = ExecutableTool(create_ticket_spec(namespace="jira"), Recorder())
        b = ExecutableTool(create_ticket_spec(namespace="servicedesk"), Recorder())
        assert AgentToolRegistry([a, b]).names() == ("jira__create_ticket", "servicedesk__create_ticket")

    def test_non_callable_rejected(self):
        spec = ToolSpec("order_status", "Описание", OrderArgs)
        with pytest.raises(TypeError):
            AgentToolRegistry([ExecutableTool(spec, "not callable")])  # type: ignore[arg-type]

    def test_require_field_docs(self):
        class Args(Strict):
            x: int

        tool = ExecutableTool(ToolSpec("probe", "Описание", Args), Recorder())
        AgentToolRegistry([tool])  # по умолчанию разрешено
        with pytest.raises(ValueError) as info:
            AgentToolRegistry([tool], require_field_docs=True)
        assert "x" in str(info.value)

    def test_spec_lookup(self):
        order, _ = order_tool()
        reg = AgentToolRegistry([order])
        assert reg.spec("order_status") is order.spec
        with pytest.raises(UnknownAgentToolError):
            reg.spec("nope")

    def test_call_passes_validated_model_and_serializes(self):
        order, rec = order_tool()
        reg = AgentToolRegistry([order])
        text = reg.call("order_status", {"order_id": "ORD-1042"})
        assert json.loads(text) == {"status": "в пути", "eta_days": 2}
        assert len(rec.calls) == 1
        assert isinstance(rec.calls[0], OrderArgs)
        assert rec.calls[0].order_id == "ORD-1042"

    def test_invalid_arguments_never_reach_the_tool(self):
        order, rec = order_tool()
        reg = AgentToolRegistry([order])
        with pytest.raises(ToolArgumentsError):
            reg.call("order_status", {"order_id": "1042"})
        with pytest.raises(ToolArgumentsError):
            reg.call("order_status", {"order_id": "ORD-1", "extra": 1})
        assert rec.calls == []

    def test_unknown_tool(self):
        reg = AgentToolRegistry()
        with pytest.raises(UnknownAgentToolError):
            reg.call("nope", {})
        with pytest.raises(UnknownAgentToolError):
            reg.validate("nope", {})

    def test_validate_returns_model_without_calling(self):
        order, rec = order_tool()
        reg = AgentToolRegistry([order])
        args = reg.validate("order_status", {"order_id": "ORD-7"})
        assert isinstance(args, OrderArgs)
        assert rec.calls == []

    def test_tool_exception_is_not_swallowed(self):
        def boom(args: Any) -> Any:
            raise TimeoutError("jira")

        spec = ToolSpec("order_status", "Описание", OrderArgs)
        reg = AgentToolRegistry([ExecutableTool(spec, boom)])
        with pytest.raises(TimeoutError):
            reg.call("order_status", {"order_id": "ORD-1"})

    def test_bad_tool_result_raises_result_error(self):
        order, _ = order_tool(result="просто строка")
        reg = AgentToolRegistry([order])
        with pytest.raises(ToolResultError):
            reg.call("order_status", {"order_id": "ORD-1"})

    def test_describe_formats_and_order(self):
        order, _ = order_tool()
        ticket, _ = ticket_tool()
        reg = AgentToolRegistry([order, ticket])
        openai = reg.describe(FORMAT_OPENAI)
        assert [d["function"]["name"] for d in openai] == ["order_status", "create_ticket"]
        anthropic = reg.describe(FORMAT_ANTHROPIC)
        assert [d["name"] for d in anthropic] == ["order_status", "create_ticket"]
        # фильтр сохраняет порядок реестра, а не порядок аргумента
        subset = reg.describe(FORMAT_ANTHROPIC, ["create_ticket", "order_status"])
        assert [d["name"] for d in subset] == ["order_status", "create_ticket"]
        assert [d["name"] for d in reg.describe(FORMAT_ANTHROPIC, ["create_ticket"])] == ["create_ticket"]
        assert reg.describe(FORMAT_ANTHROPIC, []) == []

    def test_describe_errors(self):
        order, _ = order_tool()
        reg = AgentToolRegistry([order])
        with pytest.raises(ValueError):
            reg.describe("gemini")
        with pytest.raises(UnknownAgentToolError):
            reg.describe(FORMAT_OPENAI, ["order_status", "nope"])

    def test_as_tools_builds_loop_mapping(self):
        order, rec = order_tool()
        ticket, _ = ticket_tool()
        reg = AgentToolRegistry([order, ticket])
        tools = reg.as_tools()
        assert list(tools) == ["order_status", "create_ticket"]
        out = tools["order_status"]({"order_id": "ORD-5"})
        assert json.loads(out)["eta_days"] == 2
        assert rec.calls[0].order_id == "ORD-5"

    def test_as_tools_filter_and_unknown(self):
        order, _ = order_tool()
        ticket, _ = ticket_tool()
        reg = AgentToolRegistry([order, ticket])
        assert list(reg.as_tools(["create_ticket"])) == ["create_ticket"]
        with pytest.raises(UnknownAgentToolError):
            reg.as_tools(["nope"])

    def test_as_tools_functions_are_bound_to_their_own_names(self):
        order, order_rec = order_tool()
        ticket, ticket_rec = ticket_tool()
        tools = AgentToolRegistry([order, ticket]).as_tools()
        tools["create_ticket"]({"summary": "Не пришёл заказ", "priority": 3, "component": "delivery"})
        assert order_rec.calls == []
        assert len(ticket_rec.calls) == 1

    def test_as_tools_raises_friendly_error_for_loop(self):
        # loop.execute_tool превратит это исключение в Observation(is_error=True) с текстом ошибки
        ticket, _ = ticket_tool()
        tools = AgentToolRegistry([ticket]).as_tools()
        with pytest.raises(ToolArgumentsError) as info:
            tools["create_ticket"]({"summary": "Не пришёл заказ", "priority": "срочно", "component": "delivery"})
        assert "priority" in str(info.value)

    def test_prompt_tokens(self):
        order, _ = order_tool()
        ticket, _ = ticket_tool()
        reg = AgentToolRegistry([order, ticket])
        counter = CharCounter()
        both = reg.prompt_tokens(counter)
        one = reg.prompt_tokens(counter, ["order_status"])
        assert both > one > 0
        expected = len(json.dumps(reg.describe(FORMAT_OPENAI), ensure_ascii=False, separators=(",", ":")))
        assert both == expected
        assert reg.prompt_tokens(counter, fmt=FORMAT_ANTHROPIC) != both

    def test_prompt_tokens_empty_does_not_call_counter(self):
        class Boom:
            def count(self, text: str) -> int:
                raise AssertionError("не должен вызываться")

        assert AgentToolRegistry().prompt_tokens(Boom()) == 0

    def test_from_passports_takes_description_from_passport(self):
        passports = [t for t in DEFAULT_TOOLS if t.name in ("direct_answer", "knowledge_search", "ticket_stats", "leave_balance")]
        rec = Recorder("ok")
        bindings = {
            "ticket_stats": ToolBinding(OrderArgs, rec),
            "leave_balance": ToolBinding(OrderArgs, rec, side_effect=SIDE_EFFECT_READ, namespace="hr"),
        }
        reg = AgentToolRegistry.from_passports(passports, bindings)
        assert reg.names() == ("ticket_stats", "hr__leave_balance")
        stats = next(t for t in passports if t.name == "ticket_stats")
        assert reg.spec("ticket_stats").description == stats.description
        assert reg.spec("hr__leave_balance").namespace == "hr"

    def test_from_passports_unbound_passports_are_skipped(self):
        passports = [Tool("direct_answer", "direct", "Ответ без поиска", "модель", "public", 0.0, 0)]
        assert len(AgentToolRegistry.from_passports(passports, {})) == 0

    def test_from_passports_unknown_binding_rejected(self):
        passports = [t for t in DEFAULT_TOOLS if t.name == "ticket_stats"]
        with pytest.raises(ValueError) as info:
            AgentToolRegistry.from_passports(passports, {"ticket_stat": ToolBinding(OrderArgs, Recorder())})
        assert "ticket_stat" in str(info.value)

    def test_from_passports_follows_passport_order(self):
        passports = [t for t in DEFAULT_TOOLS if t.name in ("ticket_stats", "stock_balance", "calculator")]
        bindings = {t.name: ToolBinding(OrderArgs, Recorder()) for t in reversed(passports)}
        assert AgentToolRegistry.from_passports(passports, bindings).names() == tuple(t.name for t in passports)


# --------------------------------------------------------------------------
# Подключение к модели из loop.py
# --------------------------------------------------------------------------


class CapturingClient:
    def __init__(self, text: str) -> None:
        self.text = text
        self.requests: list[GenerationRequest] = []

    def complete(self, request: GenerationRequest) -> LLMResponse:
        self.requests.append(request)
        return LLMResponse(self.text, input_tokens=10, output_tokens=5)


@pytest.mark.unit
class TestAgentModelWiring:
    def test_descriptions_travel_in_params(self):
        order, _ = order_tool()
        ticket, _ = ticket_tool()
        reg = AgentToolRegistry([order, ticket])
        client = CapturingClient(json.dumps({"final": "готово"}))
        model = build_agent_model(client, reg, fmt=FORMAT_ANTHROPIC)
        from app.agents.loop import Message, ROLE_USER

        turn = model.decide([Message(ROLE_USER, "статус заказа ORD-1")])
        assert isinstance(turn, ModelTurn)
        assert turn.final_answer == "готово"
        params = client.requests[0].params
        assert params["tools"] == ["order_status", "create_ticket"]
        assert [d["name"] for d in params[PARAM_TOOL_DESCRIPTIONS]] == ["order_status", "create_ticket"]

    def test_names_filter_applies_to_names_and_descriptions(self):
        order, _ = order_tool()
        ticket, _ = ticket_tool()
        reg = AgentToolRegistry([order, ticket])
        client = CapturingClient(json.dumps({"final": "ok"}))
        model = build_agent_model(client, reg, names=["create_ticket"])
        from app.agents.loop import Message, ROLE_USER

        model.decide([Message(ROLE_USER, "x")])
        params = client.requests[0].params
        assert params["tools"] == ["create_ticket"]
        assert [d["function"]["name"] for d in params[PARAM_TOOL_DESCRIPTIONS]] == ["create_ticket"]


# --------------------------------------------------------------------------
# Интеграция с заданиями других уроков (нужны выполненные задания, сеть не нужна)
# --------------------------------------------------------------------------


@pytest.mark.integration
class TestWithOtherLessons:
    def test_agent_loop_turns_bad_arguments_into_observation(self):
        """Нужно задание урока 1.1 (app/agents/loop.py): execute_tool и run_agent."""
        from app.agents.loop import ToolCall, run_agent

        class Scripted:
            def __init__(self, script):
                self.script = list(script)

            def decide(self, messages):
                return self.script.pop(0)

        ticket, rec = ticket_tool()
        reg = AgentToolRegistry([ticket])
        good = {"summary": "Не пришёл заказ", "priority": 2, "component": "delivery"}
        model = Scripted(
            [
                ModelTurn(tool_call=ToolCall("create_ticket", {**good, "priority": "срочно"})),
                ModelTurn(tool_call=ToolCall("create_ticket", good)),
                ModelTurn(final_answer="Тикет SUP-1 создан"),
            ]
        )
        result = run_agent(model, reg.as_tools(), "заведи тикет")
        assert result.ok
        assert result.observations[0].is_error
        assert "priority" in result.observations[0].content
        assert not result.observations[1].is_error
        assert len(rec.calls) == 1

    def test_from_course5_registry(self):
        """Нужны задания курса 5 (ToolRegistry и default_registry из app/routing/tools.py)."""
        from app.routing.tools import default_registry

        catalog = default_registry()
        if catalog is None:
            pytest.skip("default_registry() из курса 5 ещё не реализован")
        reg = AgentToolRegistry.from_passports(catalog, {"ticket_stats": ToolBinding(OrderArgs, Recorder("ok"))})
        assert reg.names() == ("ticket_stats",)
