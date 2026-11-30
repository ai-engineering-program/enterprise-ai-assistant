from __future__ import annotations

import json
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Mapping, Protocol

from app.structured.contract import GenerationRequest, LLMClient, LLMResponse

__all__ = [
    "DEFAULT_CAPABILITIES_PATH",
    "MODE_PRIORITY",
    "PARAM_MODE",
    "PARAM_STRUCTURED",
    "PARAM_TOOLS",
    "PARAM_TOOL_CHOICE",
    "PARAM_RESPONSE_FORMAT",
    "PARAM_PREFILL",
    "ProviderError",
    "CapabilitiesError",
    "UnknownModelError",
    "NoStructuredModeError",
    "StructuredMode",
    "StructuredCapabilities",
    "PromptBuilder",
    "default_prompt_builder",
    "capabilities_from_dict",
    "load_capabilities",
    "select_mode",
    "strictify_schema",
    "build_provider_request",
    "StructuredLLMClient",
]

DEFAULT_CAPABILITIES_PATH = Path(__file__).with_name("structured_capabilities.yaml")

# Нейтральные ключи GenerationRequest.params. Настоящий SDK-клиент (за пределами этого урока)
# переводит их в параметры конкретного провайдера; названия параметров API у провайдеров
# различаются и меняются, поэтому здесь они намеренно свои.
PARAM_MODE = "structured_mode"
PARAM_STRUCTURED = "structured_output"
PARAM_TOOLS = "tools"
PARAM_TOOL_CHOICE = "tool_choice"
PARAM_RESPONSE_FORMAT = "response_format"
PARAM_PREFILL = "prefill"


# --------------------------------------------------------------------------
# Ошибки (готово, не менять)
# --------------------------------------------------------------------------


class ProviderError(Exception):
    """Базовая ошибка слоя адаптеров. В generate_with_contract такая ошибка клиента
    станет сбоем на стадии generation."""


class CapabilitiesError(ValueError):
    """Файл или словарь возможностей некорректен."""


class UnknownModelError(ProviderError):
    """Для модели нет записи в реестре возможностей."""


class NoStructuredModeError(ProviderError):
    """У модели нет ни одного подходящего режима structured output."""


# --------------------------------------------------------------------------
# Режимы и возможности (готово, не менять)
# --------------------------------------------------------------------------


class StructuredMode(str, Enum):
    STRICT_SCHEMA = "strict_schema"    # провайдер ограничивает генерацию схемой
    TOOL_USE = "tool_use"              # схема — единственный инструмент, tool_choice его навязывает
    JSON_MODE = "json_mode"            # гарантия синтаксиса JSON, схема — в промпте
    PROMPT_PREFILL = "prompt_prefill"  # промпт со схемой + начало ответа «{»


# Порядок предпочтения: от самой сильной гарантии к самой слабой.
MODE_PRIORITY: tuple[StructuredMode, ...] = (
    StructuredMode.STRICT_SCHEMA,
    StructuredMode.TOOL_USE,
    StructuredMode.JSON_MODE,
    StructuredMode.PROMPT_PREFILL,
)

_FLAG_BY_MODE: dict[StructuredMode, str] = {
    StructuredMode.STRICT_SCHEMA: "strict_schema",
    StructuredMode.TOOL_USE: "tool_use",
    StructuredMode.JSON_MODE: "json_mode",
    StructuredMode.PROMPT_PREFILL: "prefill",
}


@dataclass(frozen=True)
class StructuredCapabilities:
    strict_schema: bool = False
    tool_use: bool = False
    json_mode: bool = False
    prefill: bool = False

    def supports(self, mode: StructuredMode) -> bool:
        return bool(getattr(self, _FLAG_BY_MODE[mode]))

    def modes(self) -> list[StructuredMode]:
        """Поддерживаемые режимы в порядке MODE_PRIORITY."""
        return [m for m in MODE_PRIORITY if self.supports(m)]


class PromptBuilder(Protocol):
    """Сборщик промпта: (задача, JSON Schema) -> итоговый текст промпта.
    Настоящий сборщик появится в уроке 2.1 и будет подключён в итоговом pipeline (урок 7.4)."""

    def __call__(self, prompt: str, schema: dict[str, Any]) -> str: ...


def default_prompt_builder(prompt: str, schema: dict[str, Any]) -> str:
    """Минимальный сборщик по умолчанию (готово, не менять)."""
    schema_text = json.dumps(schema, ensure_ascii=False)
    return f"{prompt}\n\nВерни только JSON-объект по схеме:\n{schema_text}"


# --------------------------------------------------------------------------
# Реестр возможностей — ВАШЕ ЗАДАНИЕ
# --------------------------------------------------------------------------


def capabilities_from_dict(
    raw: Mapping[str, Any],
    known_models: Iterable[str] | None = None,
) -> dict[str, StructuredCapabilities]:
    # TODO: raw["models"] — непустой словарь «имя модели -> флаги», иначе CapabilitiesError.
    #       Допустимые флаги: strict_schema, tool_use, json_mode, prefill; значения — bool.
    #       Неизвестный флаг или не-bool -> CapabilitiesError (опечатка не должна молча
    #       превращаться в False). Пропущенный флаг = False.
    #       Если передан known_models (например, имена из app/routing/models.yaml) и в raw есть
    #       модель, которой там нет, -> CapabilitiesError с её именем.
    ...


def load_capabilities(
    path: str | Path = DEFAULT_CAPABILITIES_PATH,
    *,
    known_models: Iterable[str] | None = None,
) -> dict[str, StructuredCapabilities]:
    # TODO: прочитать YAML (import yaml внутри функции; yaml.safe_load, файл в UTF-8)
    #       и вернуть capabilities_from_dict(...)
    ...


def select_mode(
    capabilities: StructuredCapabilities,
    *,
    preferred: StructuredMode | None = None,
) -> StructuredMode:
    # TODO: без preferred — первый поддерживаемый режим по MODE_PRIORITY.
    #       С preferred — он, если поддерживается; иначе NoStructuredModeError
    #       (молча подменять явный выбор на другой режим нельзя).
    #       Если не поддерживается ничего — NoStructuredModeError.
    ...


# --------------------------------------------------------------------------
# Строгая схема — ВАШЕ ЗАДАНИЕ
# --------------------------------------------------------------------------


def strictify_schema(schema: dict[str, Any]) -> dict[str, Any]:
    # TODO: вернуть НОВУЮ схему (исходная не меняется), приведённую к виду, который
    #       требуют strict-режимы большинства провайдеров. Рекурсивно — по properties,
    #       items, $defs и элементам anyOf:
    #       - у каждого объекта (есть properties или type == "object"):
    #         additionalProperties = False, required = ВСЕ ключи properties (в их порядке);
    #       - свойство, которого не было в исходном required, становится допускающим null:
    #         {"anyOf": [<схема свойства>, {"type": "null"}]} — кроме случая, когда схема
    #         свойства уже допускает null (type "null", type-список с "null" или anyOf
    #         с {"type": "null"});
    #       - ключ "default" удаляется везде.
    ...


# --------------------------------------------------------------------------
# Запрос под режим — ВАШЕ ЗАДАНИЕ
# --------------------------------------------------------------------------


def build_provider_request(
    request: GenerationRequest,
    mode: StructuredMode,
    *,
    prompt_builder: PromptBuilder = default_prompt_builder,
    prefill: str = "{",
) -> GenerationRequest:
    # TODO: вернуть новый GenerationRequest (исходный не меняется; response_schema сохраняется).
    #       Без request.response_schema -> ValueError. Для STRICT_SCHEMA и TOOL_USE корневая
    #       схема должна иметь type == "object", иначе ValueError.
    #       params = dict(request.params) + ключи режима (они перекрывают одноимённые):
    #         всегда:         PARAM_MODE = mode.value
    #         STRICT_SCHEMA:  PARAM_STRUCTURED = {"name": request.contract_name,
    #                         "schema": strictify_schema(schema), "strict": True};
    #                         промпт не меняется
    #         TOOL_USE:       PARAM_TOOLS = [{"name": contract_name, "description": <любой текст>,
    #                         "parameters": schema}];
    #                         PARAM_TOOL_CHOICE = {"type": "tool", "name": contract_name};
    #                         промпт не меняется
    #         JSON_MODE:      PARAM_RESPONSE_FORMAT = {"type": "json_object"};
    #                         prompt = prompt_builder(request.prompt, schema)
    #         PROMPT_PREFILL: PARAM_PREFILL = prefill; prompt = prompt_builder(request.prompt, schema)
    ...


# --------------------------------------------------------------------------
# Адаптер — ВАШЕ ЗАДАНИЕ
# --------------------------------------------------------------------------


class StructuredLLMClient:
    """Реализует LLMClient поверх другого LLMClient: выбирает режим по возможностям
    модели и приводит запрос к нему."""

    def __init__(
        self,
        inner: LLMClient,
        capabilities: Mapping[str, StructuredCapabilities],
        *,
        prompt_builder: PromptBuilder = default_prompt_builder,
        prefill: str = "{",
        preferred_mode: StructuredMode | None = None,
        default_model: str | None = None,
    ) -> None:
        self._inner = inner
        self._capabilities = dict(capabilities)
        self._prompt_builder = prompt_builder
        self._prefill = prefill
        self._preferred_mode = preferred_mode
        self._default_model = default_model

    def mode_for(self, model: str | None) -> StructuredMode:
        # TODO: model = model or default_model; нет ни того ни другого -> ValueError.
        #       Модели нет в реестре -> UnknownModelError. Иначе select_mode(...)
        #       с preferred_mode адаптера.
        ...

    def complete(self, request: GenerationRequest) -> LLMResponse:
        # TODO: 1. mode = self.mode_for(request.model); модель в запросе зафиксировать
        #          (replace(request, model=<разрешённая модель>))
        #       2. provider_request = build_provider_request(..., prompt_builder, prefill)
        #       3. response = self._inner.complete(provider_request)
        #       4. для PROMPT_PREFILL модель продолжает текст ПОСЛЕ префикса, поэтому вернуть
        #          replace(response, text=self._prefill + response.text);
        #          для остальных режимов ответ возвращается без изменений
        ...
