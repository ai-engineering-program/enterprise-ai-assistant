from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Any, Callable, Iterable, Literal, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field

from app.agents.loop import ToolCall, ToolFn, UnknownAgentToolError
from app.economics.token_budget import TokenCounter
from app.routing.tools import Tool
from app.structured.contract import GenerationRequest, LLMClient, LLMResponse

__all__ = [
    "SIDE_EFFECT_READ",
    "SIDE_EFFECT_REVERSIBLE_WRITE",
    "SIDE_EFFECT_IRREVERSIBLE",
    "SIDE_EFFECTS",
    "FORMAT_OPENAI",
    "FORMAT_ANTHROPIC",
    "FORMATS",
    "NAMESPACE_SEPARATOR",
    "MAX_NAME_LENGTH",
    "PARAM_TOOL_DESCRIPTIONS",
    "ToolArgumentsError",
    "ToolResultError",
    "ToolCallFormatError",
    "ToolSpec",
    "ExecutableTool",
    "ToolBinding",
    "AgentToolRegistry",
    "DescribedClient",
    "CreateTicketArgs",
    "TicketResult",
    "clean_schema",
    "validate_arguments",
    "serialize_result",
    "tool_call_from_provider",
    "build_agent_model",
]

# Класс побочного эффекта инструмента. Урок 2.3 (tool_safety.py) решает по нему, что подтверждать и что можно повторять.
SIDE_EFFECT_READ = "read"                          # только читает: повторять безопасно
SIDE_EFFECT_REVERSIBLE_WRITE = "reversible_write"  # пишет, но запись можно отменить или откатить
SIDE_EFFECT_IRREVERSIBLE = "irreversible"          # письмо, платёж, удаление: назад не вернуть
SIDE_EFFECTS = (SIDE_EFFECT_READ, SIDE_EFFECT_REVERSIBLE_WRITE, SIDE_EFFECT_IRREVERSIBLE)

# Форматы описаний инструментов для провайдеров. Это два распространённых вида; точные поля у вашего SDK
# и версии API сверяйте с документацией провайдера.
FORMAT_OPENAI = "openai"        # {"type": "function", "function": {"name", "description", "parameters"}}
FORMAT_ANTHROPIC = "anthropic"  # {"name", "description", "input_schema"}
FORMATS = (FORMAT_OPENAI, FORMAT_ANTHROPIC)

# Пространство имён: «<namespace>__<name>». Точку и дефис провайдеры в именах принимают не все, поэтому — "__".
# Урок 2.4 (tool_catalog.py) будет собирать имена MCP-серверов именно так.
NAMESPACE_SEPARATOR = "__"
# Консервативный потолок длины полного имени: у провайдеров он свой (обычно порядка 64 символов).
MAX_NAME_LENGTH = 64
_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")

# Ключ GenerationRequest.params, в котором DescribedClient передаёт клиенту описания инструментов.
PARAM_TOOL_DESCRIPTIONS = "tool_descriptions"


# --------------------------------------------------------------------------
# Ошибки (готово, не менять). Текст ошибки читает модель: он попадёт в Observation (loop.execute_tool).
# --------------------------------------------------------------------------


class ToolArgumentsError(ValueError):
    """Аргументы вызова не прошли схему. errors — по одной строке «<путь>: <что не так>»."""

    def __init__(self, tool: str, errors: Sequence[str]) -> None:
        self.tool = tool
        self.errors = tuple(errors)
        lines = "\n".join(f"- {e}" for e in self.errors)
        super().__init__(f"Неверные аргументы инструмента {tool}:\n{lines}\nИсправьте аргументы и повторите вызов.")


class ToolResultError(ValueError):
    """Инструмент вернул результат, который не соответствует его схеме результата: это ошибка кода, а не модели."""

    def __init__(self, tool: str, errors: Sequence[str]) -> None:
        self.tool = tool
        self.errors = tuple(errors)
        super().__init__(f"Результат инструмента {tool} не соответствует схеме: " + "; ".join(self.errors))


class ToolCallFormatError(ValueError):
    """Сырой вызов от провайдера нельзя превратить в ToolCall (нет имени, аргументы не JSON-объект)."""


# --------------------------------------------------------------------------
# Пример предметной области (готово, не менять): аргументы и результат create_ticket.
# Модель с extra="forbid" — обязательное условие: лишнее поле должно быть ошибкой, а не молча отброшенным.
# --------------------------------------------------------------------------


class CreateTicketArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary: str = Field(min_length=5, max_length=200, description="Краткое описание проблемы одной фразой")
    priority: int = Field(
        ge=1,
        le=4,
        description="Приоритет Jira числом: 1 — блокер, 2 — высокий, 3 — обычный, 4 — низкий",
    )
    component: Literal["billing", "delivery", "account"] = Field(description="Компонент Jira, к которому относится проблема")


class TicketResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: str
    url: str


# --------------------------------------------------------------------------
# Схема и описание инструмента
# --------------------------------------------------------------------------


def clean_schema(schema: Mapping[str, Any]) -> dict[str, Any]:
    # Убирает из JSON Schema служебные "title": Pydantic добавляет их к модели и к каждому полю,
    # а в запросе к модели каждый такой ключ — лишние токены. Возвращает НОВЫЙ словарь, входной не меняется.
    # TODO: рекурсивно обойти схему и удалить ключ "title", значение которого — строка
    # TODO: ловушка: в "properties" (а также "$defs", "definitions", "patternProperties") ключи — ИМЕНА полей/типов,
    #       а не ключевые слова. Поле с именем "title" (у create_ticket оно может быть) удалять нельзя:
    #       сами значения этих словарей — схемы, их обходим, ключи не трогаем
    # TODO: значения "enum", "const", "default", "examples" — данные пользователя, внутрь не заходим и не меняем
    #       (в default может лежать словарь с ключом "title")
    # TODO: списки ("anyOf", "allOf", "oneOf", "prefixItems") — обработать каждый элемент-словарь
    ...


@dataclass(frozen=True)
class ToolSpec:
    """Контракт инструмента: то, что видит модель (имя, описание, схема) и то, что проверяет код (модели Pydantic).
    Один источник истины: JSON Schema для провайдера генерируется из args_model, а не пишется второй раз руками."""

    name: str                                   # локальное имя: snake_case, латиница
    description: str                            # часть промпта: что делает, когда вызывать и когда НЕ вызывать
    args_model: type[BaseModel]                 # схема аргументов; extra="forbid"
    result_model: type[BaseModel] | None = None  # схема результата; None — результат свободный текст
    side_effect: str = SIDE_EFFECT_READ         # из SIDE_EFFECTS; решения по нему принимает урок 2.3
    namespace: str = ""                         # "" — без пространства имён; иначе, например, "jira" (урок 2.4)

    def __post_init__(self) -> None:
        # TODO: name и namespace (если задан) — по шаблону ^[a-z][a-z0-9_]*$ и без NAMESPACE_SEPARATOR внутри,
        #       иначе ValueError (двойное подчёркивание зарезервировано под разделитель)
        # TODO: len(qualified_name) > MAX_NAME_LENGTH -> ValueError
        # TODO: description после strip() пуст -> ValueError
        # TODO: side_effect не из SIDE_EFFECTS -> ValueError
        # TODO: args_model не класс-наследник BaseModel -> TypeError; result_model не None и не наследник -> TypeError
        # TODO: у args_model model_config.get("extra") != "forbid" -> ValueError: иначе лишние аргументы,
        #       которые придумала модель, молча пропадут
        ...

    @property
    def qualified_name(self) -> str:
        # TODO: имя, которое видит модель и по которому инструмент ищут в реестре:
        #       "<namespace>__<name>" или просто name, если пространства имён нет
        ...

    @classmethod
    def from_passport(
        cls,
        tool: Tool,
        args_model: type[BaseModel],
        *,
        result_model: type[BaseModel] | None = None,
        side_effect: str = SIDE_EFFECT_READ,
        namespace: str = "",
    ) -> ToolSpec:
        # Готово: имя и описание берутся из паспорта курса 5 (app/routing/tools.py), а не пишутся второй раз.
        return cls(
            name=tool.name,
            description=tool.description,
            args_model=args_model,
            result_model=result_model,
            side_effect=side_effect,
            namespace=namespace,
        )

    def parameters_schema(self) -> dict[str, Any]:
        # TODO: clean_schema(self.args_model.model_json_schema()) — тот же JSON Schema, что и в курсе 6
        ...

    def undocumented_fields(self) -> tuple[str, ...]:
        # TODO: имена полей args_model (в порядке объявления), у которых нет description или оно пустое.
        #       Подсказка: args_model.model_fields[...].description
        ...

    def to_openai(self) -> dict[str, Any]:
        # TODO: {"type": "function", "function": {"name": qualified_name, "description": description,
        #        "parameters": parameters_schema()}} — ровно эти ключи, без своих полей (side_effect и т.п.):
        #       провайдер может отклонить запрос с неизвестными ключами
        ...

    def to_anthropic(self) -> dict[str, Any]:
        # TODO: {"name": qualified_name, "description": description, "input_schema": parameters_schema()} — ровно эти ключи
        ...


# --------------------------------------------------------------------------
# Проверка аргументов и результата
# --------------------------------------------------------------------------


def validate_arguments(spec: ToolSpec, arguments: Mapping[str, Any]) -> BaseModel:
    # Превращает сырые аргументы модели в проверенный объект args_model. Эту функцию вызовет tool_executor (урок 2.2).
    # TODO: arguments не Mapping -> ToolArgumentsError(spec.qualified_name, ("$: аргументы должны быть объектом",))
    # TODO: spec.args_model.model_validate(dict(arguments)); pydantic.ValidationError -> ToolArgumentsError
    #       со списком строк «<путь>: <сообщение>», по одной на ошибку Pydantic (в порядке exc.errors()):
    #       - путь из loc: имена через точку, индексы в скобках: ("items", 0, "name") -> "items[0].name";
    #         пустой loc (ошибка корня) -> "$"
    #       - тип ошибки "missing" -> «<путь>: обязательное поле отсутствует»
    #       - тип ошибки "extra_forbidden" -> «<путь>: неизвестное поле; допустимые: a, b, c»
    #         (допустимые — поля args_model в порядке объявления)
    #       - иначе -> «<путь>: <msg>» (сообщение Pydantic уже перечисляет допустимые значения enum/Literal)
    ...


def serialize_result(spec: ToolSpec, value: Any) -> str:
    # Превращает результат инструмента в текст для Observation.
    # TODO: result_model is None -> str(value) (строка остаётся как есть)
    # TODO: result_model задан: value — экземпляр result_model или Mapping -> result_model.model_validate(value)
    #       и вернуть .model_dump_json() (компактный JSON). Ошибка валидации Pydantic или value другого типа
    #       (например, строка) -> ToolResultError(spec.qualified_name, ошибки)
    ...


def tool_call_from_provider(payload: Mapping[str, Any], fmt: str) -> ToolCall:
    # Обратное направление: сырой вызов инструмента из ответа провайдера -> ToolCall цикла.
    # Формы условны: сверяйте поля со своим SDK. Здесь:
    #   FORMAT_OPENAI:    {"type": "function", "function": {"name": ..., "arguments": "<строка JSON>"}}
    #   FORMAT_ANTHROPIC: {"type": "tool_use", "name": ..., "input": {...}}
    # TODO: fmt не из FORMATS -> ValueError; payload не Mapping, нет имени или оно не непустая строка -> ToolCallFormatError
    # TODO: OpenAI: arguments — строка JSON (пустая строка = {}); допускается и уже готовый словарь.
    #       Не JSON или не объект -> ToolCallFormatError
    # TODO: Anthropic: input — словарь (нет ключа = {}); не словарь -> ToolCallFormatError
    ...


# --------------------------------------------------------------------------
# Исполняемый инструмент и реестр
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ExecutableTool:
    spec: ToolSpec
    fn: Callable[[Any], Any]    # получает УЖЕ проверенный объект spec.args_model, а не сырой словарь


@dataclass(frozen=True)
class ToolBinding:
    """Что нужно добавить к паспорту курса 5, чтобы получился исполняемый инструмент."""

    args_model: type[BaseModel]
    fn: Callable[[Any], Any]
    result_model: type[BaseModel] | None = None
    side_effect: str = SIDE_EFFECT_READ
    namespace: str = ""


class AgentToolRegistry:
    """Реестр исполняемых инструментов агента. Паспорта (вид, чувствительность, доступ) остаются в ToolRegistry курса 5;
    здесь к ним добавляются схемы и код."""

    def __init__(self, tools: Iterable[ExecutableTool] = (), *, require_field_docs: bool = False) -> None:
        # TODO: self._tools: dict[str, ExecutableTool] (ключ — qualified_name, порядок регистрации сохраняется),
        #       self._require_field_docs; затем зарегистрировать переданные инструменты через register
        ...

    def register(self, tool: ExecutableTool) -> None:
        # TODO: tool.fn не вызываемый -> TypeError
        # TODO: qualified_name уже занят -> ValueError (молча перезаписать инструмент нельзя)
        # TODO: require_field_docs=True и spec.undocumented_fields() не пуст -> ValueError с именами полей
        ...

    @classmethod
    def from_passports(
        cls,
        passports: Iterable[Tool],
        bindings: Mapping[str, ToolBinding],
        *,
        require_field_docs: bool = False,
    ) -> AgentToolRegistry:
        # Расширение ToolRegistry курса 5: passports — это сам ToolRegistry (он итерируется паспортами) или любой набор Tool.
        # TODO: для каждого паспорта, имя которого есть в bindings (в порядке паспортов), собрать
        #       ExecutableTool(ToolSpec.from_passport(...), binding.fn). Паспорта без привязки (direct_answer,
        #       инструменты без кода) пропускаются
        # TODO: имя из bindings, которого нет среди паспортов -> ValueError (опечатка в привязке не должна пройти тихо)
        ...

    def __contains__(self, name: object) -> bool:
        # TODO: есть ли инструмент с таким qualified_name
        ...

    def __len__(self) -> int:
        # TODO: число инструментов
        ...

    def names(self) -> tuple[str, ...]:
        # TODO: qualified_name всех инструментов в порядке регистрации
        ...

    def spec(self, name: str) -> ToolSpec:
        # TODO: контракт по имени; нет такого -> UnknownAgentToolError(name) (тип из loop.py)
        ...

    def validate(self, name: str, arguments: Mapping[str, Any]) -> BaseModel:
        # TODO: validate_arguments(self.spec(name), arguments)
        ...

    def call(self, name: str, arguments: Mapping[str, Any]) -> str:
        # TODO: проверить аргументы (ToolArgumentsError не перехватывать), вызвать fn с ПРОВЕРЕННЫМ объектом,
        #       результат превратить в текст через serialize_result. Нет инструмента -> UnknownAgentToolError.
        #       Исключения самого инструмента не перехватывать: ими занимается tool_executor (урок 2.2)
        ...

    def _select(self, names: Iterable[str] | None) -> list[ExecutableTool]:
        # TODO: names=None -> все инструменты; иначе только перечисленные, но В ПОРЯДКЕ РЕГИСТРАЦИИ (а не порядке names):
        #       стабильный порядок описаний нужен кешу промпта. Неизвестное имя -> UnknownAgentToolError
        ...

    def describe(self, fmt: str, names: Iterable[str] | None = None) -> list[dict[str, Any]]:
        # TODO: fmt не из FORMATS -> ValueError; иначе список to_openai()/to_anthropic() выбранных инструментов
        ...

    def as_tools(self, names: Iterable[str] | None = None) -> dict[str, ToolFn]:
        # TODO: Mapping[str, ToolFn] для run_agent из loop.py: ключ — qualified_name, значение — функция
        #       arguments -> self.call(name, arguments). Порядок и фильтр names — как у _select.
        #       Именно сюда передают ToolSelection.allowed из курса 5: агент получает только разрешённые инструменты
        ...

    def prompt_tokens(self, counter: TokenCounter, names: Iterable[str] | None = None, fmt: str = FORMAT_OPENAI) -> int:
        # TODO: сколько токенов займут описания в запросе: counter.count от компактного JSON
        #       (json.dumps(describe(...), ensure_ascii=False, separators=(",", ":"))). Нет инструментов -> 0 без вызова counter
        ...


# --------------------------------------------------------------------------
# Подключение к циклу из loop.py (готово, не менять)
# --------------------------------------------------------------------------


class DescribedClient:
    """LLMClient-обёртка: добавляет описания инструментов в params запроса и передаёт запрос дальше.
    Настоящий SDK-адаптер возьмёт их из params и положит в параметр tools своего провайдера."""

    def __init__(self, client: LLMClient, descriptions: Sequence[Mapping[str, Any]]) -> None:
        self._client = client
        self._descriptions = [dict(d) for d in descriptions]

    def complete(self, request: GenerationRequest) -> LLMResponse:
        params = {**request.params, PARAM_TOOL_DESCRIPTIONS: self._descriptions}
        return self._client.complete(replace(request, params=params))


def build_agent_model(
    client: LLMClient,
    registry: AgentToolRegistry,
    *,
    fmt: str = FORMAT_OPENAI,
    names: Iterable[str] | None = None,
    model: str | None = None,
):
    # Готово: модель агента из loop.py, которой известны имена и описания инструментов реестра.
    from app.agents.loop import LLMClientAgentModel

    selected = [t for t in registry.names() if names is None or t in set(names)]
    return LLMClientAgentModel(
        DescribedClient(client, registry.describe(fmt, names)),
        selected,
        model=model,
    )
