from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Iterator

__all__ = [
    "RULE_SCORE_BEFORE_REASONING",
    "RULE_FREE_STRING",
    "RULE_ENUM_WITHOUT_ESCAPE",
    "RULE_DEEP_NESTING",
    "RULE_MISSING_DESCRIPTION",
    "RULE_SCHEMA_TOO_LARGE",
    "Severity",
    "LintIssue",
    "LintReport",
    "LintConfig",
    "TokenCounter",
    "normalize_schema",
    "resolve_ref",
    "effective_schema",
    "walk_objects",
    "make_token_counter",
    "estimate_schema_tokens",
    "check_field_order",
    "check_free_strings",
    "check_enum_escape",
    "check_nesting",
    "check_descriptions",
    "lint_schema",
]

# Идентификаторы правил (стабильные строки: по ним строятся метрики и CI-отчёты).
RULE_SCORE_BEFORE_REASONING = "score_before_reasoning"
RULE_FREE_STRING = "free_string_instead_of_enum"
RULE_ENUM_WITHOUT_ESCAPE = "enum_without_escape"
RULE_DEEP_NESTING = "deep_nesting"
RULE_MISSING_DESCRIPTION = "missing_description"
RULE_SCHEMA_TOO_LARGE = "schema_too_large"

# Функция подсчёта токенов: текст -> число токенов. Подставляется снаружи
# (tiktoken, счётчик провайдера, fake в тестах); внешних зависимостей здесь нет.
TokenCounter = Callable[[str], int]

DEFAULT_CHARS_PER_TOKEN = 3.0  # консервативно для JSON с кириллицей в описаниях

MAX_WALK_DEPTH = 32  # защита от рекурсивных схем


# --------------------------------------------------------------------------
# Типы результата (готово, не менять)
# --------------------------------------------------------------------------


class Severity(str, Enum):
    ERROR = "error"      # ломает качество или надёжность: чинить до релиза
    WARNING = "warning"  # ухудшает качество или стоимость: чинить по возможности


# Важность правил зафиксирована здесь, чтобы отчёты были сопоставимы между схемами.
RULE_SEVERITY: dict[str, Severity] = {
    RULE_SCORE_BEFORE_REASONING: Severity.ERROR,
    RULE_ENUM_WITHOUT_ESCAPE: Severity.ERROR,
    RULE_FREE_STRING: Severity.WARNING,
    RULE_DEEP_NESTING: Severity.WARNING,
    RULE_MISSING_DESCRIPTION: Severity.WARNING,
    RULE_SCHEMA_TOO_LARGE: Severity.WARNING,
}


@dataclass(frozen=True)
class LintIssue:
    rule: str
    path: str        # "$.confidence", "$.vendor.name", "$.items[].name"
    message: str
    severity: Severity


@dataclass(frozen=True)
class LintReport:
    issues: tuple[LintIssue, ...]
    estimated_tokens: int

    @property
    def ok(self) -> bool:
        """Нет ни одной проблемы уровня ERROR (предупреждения не мешают)."""
        return not any(i.severity is Severity.ERROR for i in self.issues)

    def rules(self) -> set[str]:
        return {i.rule for i in self.issues}

    def by_rule(self, rule: str) -> list[LintIssue]:
        return [i for i in self.issues if i.rule == rule]


@dataclass(frozen=True)
class LintConfig:
    max_depth: int = 3             # глубина объектов; корневой объект = 1
    max_schema_tokens: int = 1500  # порог для schema_too_large
    reasoning_fields: frozenset[str] = frozenset(
        {"reasoning", "rationale", "explanation", "analysis", "thoughts", "justification", "evidence"}
    )
    verdict_fields: frozenset[str] = frozenset(
        {"confidence", "score", "label", "verdict", "decision", "category", "status",
         "answer", "rating", "probability"}
    )
    categorical_names: frozenset[str] = frozenset(
        {"status", "type", "category", "kind", "currency", "label", "priority",
         "state", "severity", "doc_type", "document_type", "department"}
    )
    categorical_suffixes: tuple[str, ...] = ("_type", "_status", "_category", "_kind", "_class")
    escape_values: frozenset[str] = frozenset({"other", "unknown", "none", "n/a", "unclear"})


def make_issue(rule: str, path: str, message: str) -> LintIssue:
    """Собрать LintIssue с важностью из RULE_SEVERITY (готово)."""
    return LintIssue(rule=rule, path=path, message=message, severity=RULE_SEVERITY[rule])


# --------------------------------------------------------------------------
# Обход схемы (готово, не менять)
# --------------------------------------------------------------------------


def normalize_schema(schema: Any) -> dict[str, Any]:
    """dict (JSON Schema) или Pydantic-модель -> dict. Порядок ключей сохраняется."""
    if isinstance(schema, dict):
        return schema
    if isinstance(schema, type) and hasattr(schema, "model_json_schema"):
        return schema.model_json_schema()
    raise TypeError(f"Ожидался dict или Pydantic-модель, получено {type(schema).__name__}")


def resolve_ref(ref: str, root: dict[str, Any]) -> dict[str, Any]:
    """Ссылка вида #/$defs/Vendor -> словарь определения. Поддержаны $defs и definitions."""
    if not ref.startswith("#/"):
        raise ValueError(f"Поддерживаются только локальные $ref: {ref}")
    node: Any = root
    for part in ref[2:].split("/"):
        node = node[part]
    return node


def effective_schema(schema: dict[str, Any], root: dict[str, Any]) -> dict[str, Any]:
    """Схема поля «как её видит модель»: раскрывает $ref, одиночный allOf и
    nullable-обёртку anyOf [X, null]. Соседние ключи (description) имеют приоритет."""
    current = dict(schema)
    for _ in range(8):
        if "$ref" in current:
            ref = current.pop("$ref")
            current = {**resolve_ref(ref, root), **current}
        elif isinstance(current.get("allOf"), list) and len(current["allOf"]) == 1:
            inner = current.pop("allOf")[0]
            current = {**inner, **current}
        elif isinstance(current.get("anyOf"), list):
            non_null = [b for b in current["anyOf"] if b.get("type") != "null"]
            if len(non_null) != 1:
                break
            current.pop("anyOf")
            current = {**non_null[0], **current}
        else:
            break
    return current


def _nested_objects(prop: dict[str, Any], root: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    eff = effective_schema(prop, root)
    if "properties" in eff:
        return [("", eff)]
    items = eff.get("items")
    if eff.get("type") == "array" and isinstance(items, dict):
        inner = effective_schema(items, root)
        if "properties" in inner:
            return [("[]", inner)]
    return []


def walk_objects(
    schema: dict[str, Any],
    root: dict[str, Any] | None = None,
    path: str = "$",
    depth: int = 1,
) -> Iterator[tuple[str, int, dict[str, Any]]]:
    """Обойти все объекты-узлы схемы: (путь, глубина, раскрытый узел со 'properties').
    Корень имеет глубину 1; массив объектов глубину не добавляет, сам вложенный объект — добавляет."""
    root = root if root is not None else schema
    if depth > MAX_WALK_DEPTH:
        return
    node = effective_schema(schema, root)
    if "properties" not in node:
        return
    yield path, depth, node
    for name, prop in node["properties"].items():
        for suffix, child in _nested_objects(prop, root):
            yield from walk_objects(child, root, f"{path}.{name}{suffix}", depth + 1)


# --------------------------------------------------------------------------
# Размер схемы в токенах
# --------------------------------------------------------------------------


def make_token_counter(chars_per_token: float = DEFAULT_CHARS_PER_TOKEN) -> TokenCounter:
    # TODO: вернуть функцию text -> число токенов по эвристике «символы / chars_per_token»
    #       (как ModelSpec.estimate_tokens в app/routing/registry.py):
    #       округление ВВЕРХ; пустой текст -> 0; любой непустой текст -> не меньше 1.
    # TODO: chars_per_token <= 0 -> ValueError (проверять сразу при создании счётчика)
    raise NotImplementedError


def estimate_schema_tokens(schema: Any, counter: TokenCounter | None = None) -> int:
    # TODO: привести схему через normalize_schema и сериализовать КОМПАКТНО:
    #       json.dumps(..., ensure_ascii=False, separators=(",", ":")) — именно такой текст
    #       провайдер добавляет в промпт/запрос; кириллица не должна раздуваться до \uXXXX.
    # TODO: counter не задан -> make_token_counter(); вернуть counter(текст)
    raise NotImplementedError


# --------------------------------------------------------------------------
# Правила линтера. Каждое возвращает список LintIssue (пустой — всё хорошо).
# Обход делайте через walk_objects, описание поля — через effective_schema.
# --------------------------------------------------------------------------


def check_field_order(schema: Any, config: LintConfig | None = None) -> list[LintIssue]:
    # TODO: для каждого объекта-узла взять имена свойств В ПОРЯДКЕ объявления (регистр не важен).
    #       Если в узле есть хотя бы одно поле из config.reasoning_fields, то каждое поле
    #       из config.verdict_fields, стоящее РАНЬШЕ первого reasoning-поля, — проблема
    #       RULE_SCORE_BEFORE_REASONING с путём f"{путь_узла}.{имя}".
    #       Нет reasoning-полей в узле -> проблем нет.
    raise NotImplementedError


def check_free_strings(schema: Any, config: LintConfig | None = None) -> list[LintIssue]:
    # TODO: поле — «свободная строка вместо enum», если его effective_schema:
    #       type == "string" (или "string" входит в список type), НЕТ enum/const/pattern/format,
    #       а имя (в нижнем регистре) входит в config.categorical_names или оканчивается на
    #       один из config.categorical_suffixes. Правило: RULE_FREE_STRING.
    raise NotImplementedError


def check_enum_escape(schema: Any, config: LintConfig | None = None) -> list[LintIssue]:
    # TODO: для поля с enum из строк (и для поля-массива, у которого enum в items),
    #       если значений >= 2 и НИ ОДНО (в нижнем регистре) не входит в config.escape_values —
    #       проблема RULE_ENUM_WITHOUT_ESCAPE. Значения null игнорировать;
    #       если в enum есть другие не-строки — поле пропустить.
    raise NotImplementedError


def check_nesting(schema: Any, config: LintConfig | None = None) -> list[LintIssue]:
    # TODO: объекты-узлы с глубиной СТРОГО больше config.max_depth. Чтобы не засыпать
    #       отчёт, сообщать только об узлах с глубиной ровно max_depth + 1 (путь — путь узла).
    #       Правило: RULE_DEEP_NESTING.
    raise NotImplementedError


def check_descriptions(schema: Any, config: LintConfig | None = None) -> list[LintIssue]:
    # TODO: каждое свойство каждого объекта-узла, у которого в effective_schema нет
    #       непустого (после strip) description — RULE_MISSING_DESCRIPTION, путь f"{узел}.{имя}".
    raise NotImplementedError


def lint_schema(
    schema: Any,
    config: LintConfig | None = None,
    counter: TokenCounter | None = None,
) -> LintReport:
    # TODO: выполнить правила в порядке: check_field_order, check_free_strings,
    #       check_enum_escape, check_nesting, check_descriptions.
    # TODO: tokens = estimate_schema_tokens(schema, counter); если tokens > config.max_schema_tokens —
    #       добавить проблему RULE_SCHEMA_TOO_LARGE с путём "$" (в конец списка).
    # TODO: вернуть LintReport(issues=tuple(...), estimated_tokens=tokens)
    raise NotImplementedError
