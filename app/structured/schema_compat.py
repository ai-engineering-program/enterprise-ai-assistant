from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Iterable, Mapping, Protocol

from app.routing.registry import ModelSpec


__all__ = [
    "Severity",
    "Issue",
    "CompatReport",
    "CompatProfile",
    "STRICT_API_PROFILE",
    "GRAMMAR_ENGINE_PROFILE",
    "DEFAULT_PROFILES",
    "profile_from_dict",
    "check_schema_compat",
    "check_against_profiles",
    "CandidateSource",
    "select_compatible_models",
]


class Severity(str, Enum):
    ERROR = "error"      # движок схему не примет или поведение будет другим
    WARNING = "warning"  # ключевое слово, скорее всего, будет проигнорировано: проверяйте после генерации


@dataclass(frozen=True)
class Issue:
    path: str         # место в схеме: "$", "$.properties.amount", "$.items", "$.anyOf[0]", "$.$defs.Party"
    code: str         # короткий код проблемы: см. CODES ниже
    severity: Severity
    message: str      # что именно не так, по-русски
    suggestion: str = ""   # как переписать схему; может быть пустой


# Коды проблем. Тесты и отчёты опираются именно на них.
CODES = (
    "root_not_object",
    "unsupported_keyword",
    "ignored_keyword",
    "open_object",
    "optional_property",
    "ref_not_allowed",
    "unresolved_ref",
    "recursive_ref",
    "max_depth",
    "too_many_properties",
    "enum_too_large",
)


@dataclass(frozen=True)
class CompatReport:
    profile: str
    issues: tuple[Issue, ...] = ()

    @property
    def errors(self) -> tuple[Issue, ...]:
        return tuple(i for i in self.issues if i.severity is Severity.ERROR)

    @property
    def warnings(self) -> tuple[Issue, ...]:
        return tuple(i for i in self.issues if i.severity is Severity.WARNING)

    @property
    def compatible(self) -> bool:
        """Совместима, если нет ни одной ошибки. Предупреждения совместимость не отменяют."""
        return not self.errors

    def codes(self) -> set[str]:
        return {i.code for i in self.issues}

    def format(self) -> str:
        # TODO: человекочитаемый отчёт для лога и CI. Формат:
        #   первая строка — "Профиль <name>: совместима" или
        #       "Профиль <name>: несовместима (ошибок: N, предупреждений: M)";
        #       для совместимой схемы с предупреждениями добавьте " (предупреждений: M)" в конец первой строки
        #   дальше по строке на проблему: "[ERROR] <path>: <message>" / "[WARNING] <path>: <message>";
        #       если есть suggestion — добавить " -> <suggestion>"
        #   порядок проблем — как в self.issues; строки склеить через "\n"
        ...


@dataclass(frozen=True)
class CompatProfile:
    """Набор ограничений движка. Это конфигурация, а не «истина о библиотеке»:
    поддержка ключевых слов различается между движками и версиями — подстраивайте профиль под свой стек."""

    name: str
    unsupported_keywords: frozenset[str] = frozenset()  # встретили -> ERROR unsupported_keyword
    ignored_keywords: frozenset[str] = frozenset()      # встретили -> WARNING ignored_keyword
    root_must_be_object: bool = False                   # корень схемы должен иметь type == "object"
    require_closed_objects: bool = False                # у каждого объекта additionalProperties: false
    require_all_required: bool = False                  # все properties перечислены в required
    allow_refs: bool = True                             # допускаются локальные $ref
    allow_recursion: bool = True                        # допускаются циклические $ref
    max_depth: int | None = None                        # максимальная вложенность; None — без лимита
    max_properties: int | None = None                   # всего свойств во всей схеме; None — без лимита
    max_enum_values: int | None = None                  # значений в одном enum; None — без лимита


# Профиль «strict API»: типичные требования strict-режимов облачных провайдеров (урок 2.2).
# Числа лимитов — ПРИМЕРНЫЕ значения для демонстрации; сверяйте с документацией своего провайдера и версии API.
STRICT_API_PROFILE = CompatProfile(
    name="strict_api",
    unsupported_keywords=frozenset(
        {
            "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
            "minLength", "maxLength", "pattern", "format",
            "minItems", "maxItems", "uniqueItems",
            "patternProperties", "not", "if", "then", "else", "allOf",
            "dependentRequired", "dependentSchemas", "unevaluatedProperties",
        }
    ),
    root_must_be_object=True,
    require_closed_objects=True,
    require_all_required=True,
    allow_refs=True,
    allow_recursion=True,
    max_depth=5,
    max_properties=100,
    max_enum_values=500,
)

# Профиль «grammar engine»: схема превращается в грамматику (GBNF, regex/FSM, CFG) и маскирует токены.
# Структуру (типы, enum, required, вложенность) такие движки держат хорошо; числовые границы и format
# часто не выражаются грамматикой и остаются только проверкой после генерации. Состав — пример, не факт.
GRAMMAR_ENGINE_PROFILE = CompatProfile(
    name="grammar_engine",
    unsupported_keywords=frozenset({"not", "if", "then", "else", "dependentSchemas", "dependentRequired", "unevaluatedProperties"}),
    ignored_keywords=frozenset(
        {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf", "uniqueItems", "format", "contains"}
    ),
    root_must_be_object=False,
    require_closed_objects=False,
    require_all_required=False,
    allow_refs=True,
    allow_recursion=False,
    max_depth=None,
    max_properties=None,
    max_enum_values=None,
)

DEFAULT_PROFILES: dict[str, CompatProfile] = {
    STRICT_API_PROFILE.name: STRICT_API_PROFILE,
    GRAMMAR_ENGINE_PROFILE.name: GRAMMAR_ENGINE_PROFILE,
}

_PROFILE_KEYS = {
    "name", "unsupported_keywords", "ignored_keywords", "root_must_be_object", "require_closed_objects",
    "require_all_required", "allow_refs", "allow_recursion", "max_depth", "max_properties", "max_enum_values",
}


def profile_from_dict(raw: Mapping[str, Any], base: CompatProfile | None = None) -> CompatProfile:
    # TODO: собрать профиль из словаря (например, из YAML-конфига): ключи — поля CompatProfile
    # TODO: name обязателен (непустая строка); неизвестный ключ -> ValueError с именем ключа
    # TODO: unsupported_keywords / ignored_keywords принимают список или множество строк -> frozenset
    # TODO: если задан base — взять его значения для ненаписанных ключей (dataclasses.replace),
    #       иначе — значения по умолчанию CompatProfile
    # TODO: max_* — None или целое >= 1, иначе ValueError; bool-поля — только bool
    ...


def check_schema_compat(schema: Mapping[str, Any], profile: CompatProfile) -> CompatReport:
    """Чистая функция: JSON Schema (dict) + профиль -> отчёт. Модель не вызывается, схема не изменяется.

    Что нужно проверить (подробности и пути — в описании задания):
      * schema не Mapping -> TypeError;
      * root_must_be_object: корень без type == "object" -> ERROR root_not_object, путь "$";
      * ключевые слова узла из unsupported_keywords -> ERROR unsupported_keyword (путь узла, в message — слово),
        из ignored_keywords -> WARNING ignored_keyword. Имена СВОЙСТВ в properties ключевыми словами не считаются;
      * require_closed_objects: узел-объект (type == "object" или есть properties) без additionalProperties: false
        -> ERROR open_object;
      * require_all_required: каждое свойство из properties, которого нет в required -> ERROR optional_property,
        путь "$.properties.<имя>" (в suggestion — nullable-тип вместо необязательности);
      * $ref: allow_refs=False -> ERROR ref_not_allowed; ссылка не вида "#/$defs/X" или "#/definitions/X",
        или X нет -> ERROR unresolved_ref; цикл по ссылкам при allow_recursion=False -> ERROR recursive_ref;
        цель ссылки проверяется один раз, путь её проблем — "$.$defs.X" (или "$.definitions.X");
        определения, на которые никто не ссылается, не проверяются;
      * max_depth: глубина вложенности > лимита -> ERROR max_depth (один раз, на первом превысившем узле);
        корень имеет глубину 1; +1 при переходе в properties/items/anyOf/oneOf/allOf/... и по $ref;
      * max_properties: общее число свойств в проверенных узлах > лимита -> ERROR too_many_properties, путь "$";
      * max_enum_values: enum длиннее лимита -> ERROR enum_too_large в пути узла.
    Порядок issues — порядок обхода (корень, затем вложенные узлы). Один и тот же узел не проверяется дважды.
    """
    # TODO: обойти схему рекурсивно (см. _SUBSCHEMA_MAPS / _SUBSCHEMA_LISTS / _SUBSCHEMA_SINGLE)
    # TODO: собрать Issue и вернуть CompatReport(profile=profile.name, issues=tuple(...))
    ...


# Где у узла лежат вложенные схемы. $defs/definitions сюда НЕ входят: их обходят только по $ref.
_SUBSCHEMA_MAPS = ("properties", "patternProperties")        # {имя: схема}
_SUBSCHEMA_LISTS = ("anyOf", "oneOf", "allOf", "prefixItems")  # [схема, ...]
_SUBSCHEMA_SINGLE = ("items", "additionalProperties", "not", "if", "then", "else", "contains")  # схема (если dict)


def check_against_profiles(
    schema: Mapping[str, Any],
    profiles: Mapping[str, CompatProfile] | Iterable[CompatProfile] | None = None,
) -> dict[str, CompatReport]:
    # TODO: profiles=None -> DEFAULT_PROFILES; можно передать словарь {имя: профиль} или список профилей
    # TODO: вернуть {ключ: check_schema_compat(schema, профиль)} в порядке профилей;
    #       ключ — ключ словаря, а для списка — profile.name
    ...


class CandidateSource(Protocol):
    """Часть интерфейса app.routing.registry.ModelRegistry, нужная этому модулю."""

    def candidates(
        self,
        *,
        min_capability: int = ...,
        personal_data: bool = ...,
        input_tokens: int = ...,
        output_tokens: int = ...,
    ) -> list[ModelSpec]: ...


def select_compatible_models(
    schema: Mapping[str, Any],
    registry: CandidateSource,
    model_profiles: Mapping[str, CompatProfile],
    *,
    personal_data: bool = False,
    min_capability: int = 1,
) -> list[ModelSpec]:
    # TODO: взять кандидатов из registry.candidates(min_capability=..., personal_data=...) —
    #       при personal_data=True реестр оставит только модели с personal_data_allowed (152-ФЗ)
    # TODO: оставить модели, для которых в model_profiles есть профиль (по ModelSpec.name)
    #       и check_schema_compat(schema, профиль).compatible; модели без профиля пропускать
    # TODO: порядок результата — как у registry.candidates; каждый профиль проверять один раз
    ...
