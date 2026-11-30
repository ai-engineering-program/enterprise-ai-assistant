from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from app.structured.contract import OutputContract

__all__ = [
    "DEFAULT_STOP_SEQUENCES",
    "PromptMessage",
    "BuiltPrompt",
    "compact_schema",
    "example_from_schema",
    "render_example",
    "make_prefill",
    "build_prompt",
    "assemble_prefilled",
    "extract_xml_fields",
    "merge_xml_fields",
]

# Что останавливает генерацию после закрытия JSON: пустая строка или начало
# markdown-блока. Сама stop-последовательность в ответ не попадает.
DEFAULT_STOP_SEQUENCES: tuple[str, ...] = ("\n\n", "```")


# --------------------------------------------------------------------------
# Типы результата (готово, не менять)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class PromptMessage:
    role: str      # "system" | "user" | "assistant"
    content: str


@dataclass(frozen=True)
class BuiltPrompt:
    """Провайдер-независимое описание запроса.

    prefill — префикс ответа ассистента ("" если prefill не используется).
    Если prefill непустой, последним в messages стоит сообщение assistant
    с этим префиксом: провайдер, поддерживающий prefill, продолжит его.
    """

    messages: tuple[PromptMessage, ...]
    prefill: str = ""
    stop_sequences: tuple[str, ...] = ()
    contract_id: str = ""

    @property
    def system(self) -> str:
        return "\n\n".join(m.content for m in self.messages if m.role == "system")

    @property
    def user(self) -> str:
        return "\n\n".join(m.content for m in self.messages if m.role == "user")

    def as_dicts(self) -> list[dict[str, str]]:
        return [{"role": m.role, "content": m.content} for m in self.messages]


# --------------------------------------------------------------------------
# Схема и пример — ВАШЕ ЗАДАНИЕ
# --------------------------------------------------------------------------


def compact_schema(schema: Mapping[str, Any]) -> str:
    """Компактное описание JSON Schema для промпта (вместо полного JSON Schema).

    Формат: одна строка на верхнеуровневое поле, без обрамляющих скобок:
        number: string
        vat?: number            <- "?" у необязательных полей (нет в required)
        status: "paid" | "unpaid"
        tags: string[]
        buyer: {inn: string, name?: string}    <- вложенный объект в одну строку
        note: string | null     <- Optional / anyOf с null
    Если у поля есть description, добавить в конец строки "  // <description>".
    """
    # TODO: 1. раскрывать "$ref" ("#/$defs/Name") через schema["$defs"]
    #       2. enum -> перечисление литералов через " | " (строки в двойных кавычках)
    #       3. anyOf/oneOf -> варианты через " | " ("null" оставлять)
    #       4. array -> "<тип элементов>[]"; object -> "{a: t, b?: t}"
    #       5. integer/number/string/boolean/null — имя типа как есть
    ...


def example_from_schema(schema: Mapping[str, Any]) -> Any:
    """Пример значения по JSON Schema. Детерминированный, без случайности."""
    # TODO: приоритет источников значения для узла:
    #       examples[0] -> const -> enum[0] -> default (если не None) -> по типу.
    #       "$ref" раскрывать через $defs; anyOf/oneOf -> первый вариант, не равный null.
    #       По типу: object -> dict по ВСЕМ properties; array -> список из одного элемента;
    #       string -> "string", format date -> "2024-01-31",
    #       format date-time -> "2024-01-31T12:00:00"; integer -> 0; number -> 0.0;
    #       boolean -> False; null -> None.
    ...


def render_example(contract: OutputContract, *, exclude: Sequence[str] = ()) -> str:
    """Пример ответа для контракта: JSON-текст, сгенерированный из схемы."""
    # TODO: example_from_schema(contract.json_schema()), убрать верхнеуровневые
    #       поля из exclude, вернуть json.dumps(..., ensure_ascii=False, indent=2)
    ...


# --------------------------------------------------------------------------
# Prefill — ВАШЕ ЗАДАНИЕ
# --------------------------------------------------------------------------


def make_prefill(first_field: str | None = None) -> str:
    """Префикс ассистента: "{" или '{"<first_field>":' (без пробела после двоеточия)."""
    # TODO: пустое/None имя -> "{"; иначе '{"имя":'. Имя с кавычкой или
    #       обратной косой чертой — ValueError.
    ...


def assemble_prefilled(prefix: str, continuation: str) -> str:
    """Полный текст ответа = prefill + продолжение модели. Склейка перед парсингом.

    Правила:
      - обычный случай: prefix + continuation без изменений;
      - если continuation уже начинается с prefix (модель повторила префикс —
        так делают некоторые провайдеры/локальные шаблоны), второй раз его не добавлять;
      - пустой prefix -> вернуть continuation как есть.
    Функция не чистит и не чинит JSON: этим занимается парсер (урок 1.1).
    """
    # TODO
    ...


# --------------------------------------------------------------------------
# Сборщик промпта — ВАШЕ ЗАДАНИЕ
# --------------------------------------------------------------------------


def build_prompt(
    contract: OutputContract,
    document: str,
    *,
    instructions: str = "",
    prefill: str | None = None,
    stop_sequences: Sequence[str] = DEFAULT_STOP_SEQUENCES,
    include_example: bool = True,
    xml_fields: Sequence[str] = (),
) -> BuiltPrompt:
    """Собрать промпт по контракту.

    prefill=None — провайдер prefill не поддерживает (или не нужен):
    ассистентского сообщения и stop sequences нет.
    prefill="{" / '{"document_type":' — режим «prompt + prefill».
    """
    # TODO: system-сообщение (одно) содержит по порядку:
    #         1) instructions (если не пусто);
    #         2) блок <schema>...</schema> с compact_schema(contract.json_schema())
    #            (без полей xml_fields);
    #         3) правила: ответ — один JSON-объект без пояснений и markdown;
    #            неизвестное значение — null, а не выдумка; лишних полей не добавлять;
    #         4) если include_example — блок <example>...</example> с render_example(...).
    #       user-сообщение: документ в разделителях <document>...</document>.
    #       Если prefill задан и непуст — добавить третье сообщение role="assistant"
    #       с prefill, вернуть BuiltPrompt(prefill=prefill, stop_sequences=tuple(stop_sequences)).
    #       Если prefill не задан — stop_sequences в результате пустой кортеж.
    #       xml_fields: в system добавить правило «поля из xml_fields верни ПОСЛЕ JSON
    #       в тегах <поле>...</поле>». Вместе с prefill это несовместимо
    #       (stop sequences обрезали бы теги) -> ValueError.
    ...


# --------------------------------------------------------------------------
# Длинные текстовые поля в XML-тегах — ВАШЕ ЗАДАНИЕ
# --------------------------------------------------------------------------


def extract_xml_fields(text: str, tags: Sequence[str]) -> dict[str, str]:
    """Достать содержимое тегов <tag>...</tag> из ответа модели."""
    # TODO: для каждого тега из tags найти первое вхождение (re.DOTALL, нежадно),
    #       содержимое вернуть как есть, но без пробелов/переносов по краям.
    #       Теги, которых нет в тексте, в результат не включать.
    ...


def merge_xml_fields(data: Mapping[str, Any], fields: Mapping[str, str]) -> dict[str, Any]:
    """Собрать итоговый объект: поля из JSON + текстовые поля из XML-тегов."""
    # TODO: вернуть новый dict (data не менять); значения из fields добавляются
    #       и перекрывают одноимённые ключи data.
    ...
