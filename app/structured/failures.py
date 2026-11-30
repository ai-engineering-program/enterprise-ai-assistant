from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

__all__ = [
    "LEVEL_OK",
    "LEVEL_SYNTAX",
    "LEVEL_SCHEMA",
    "LEVEL_SEMANTIC",
    "LEVELS",
    "INVALID_JSON",
    "EMPTY_RESPONSE",
    "NOT_AN_OBJECT",
    "MISSING_FIELD",
    "UNEXPECTED_FIELD",
    "WRONG_TYPE",
    "NULL_NOT_ALLOWED",
    "NOT_IN_ENUM",
    "RULE_VIOLATION",
    "FieldSpec",
    "SemanticRule",
    "Failure",
    "Classification",
    "FailureClassifier",
    "FailureStats",
]

# Уровни сбоя: чем дальше по списку, тем «глубже» прошёл ответ
LEVEL_OK = "ok"
LEVEL_SYNTAX = "syntax"
LEVEL_SCHEMA = "schema"
LEVEL_SEMANTIC = "semantic"
LEVELS = (LEVEL_OK, LEVEL_SYNTAX, LEVEL_SCHEMA, LEVEL_SEMANTIC)

# Типы ошибок
INVALID_JSON = "invalid_json"            # syntax: текст не разбирается как JSON
EMPTY_RESPONSE = "empty_response"        # syntax: None, пустая строка, одни пробелы
NOT_AN_OBJECT = "not_an_object"          # schema: JSON валиден, но это не объект (список, число...)
MISSING_FIELD = "missing_field"          # schema: обязательного поля нет
UNEXPECTED_FIELD = "unexpected_field"    # schema: лишнее поле, которого нет в схеме
WRONG_TYPE = "wrong_type"                # schema: тип значения не тот («1 200,50 ₽» вместо числа)
NULL_NOT_ALLOWED = "null_not_allowed"    # schema: null в поле без nullable
NOT_IN_ENUM = "not_in_enum"              # schema: значение вне списка допустимых
RULE_VIOLATION = "rule_violation"        # semantic: нарушено бизнес-правило

# Допустимые имена типов в FieldSpec.type
FIELD_TYPES = ("str", "int", "float", "bool", "list", "object")


@dataclass(frozen=True)
class FieldSpec:
    """Минимальное описание поля. Полноценные схемы на Pydantic — урок 3.1."""

    type: str
    required: bool = True
    nullable: bool = False
    enum: tuple[Any, ...] | None = None

    def __post_init__(self) -> None:
        # TODO: бросить ValueError, если type не из FIELD_TYPES
        ...


@dataclass(frozen=True)
class SemanticRule:
    """Бизнес-правило над УЖЕ валидным по схеме объектом.

    check(data) возвращает True, если данные в порядке.
    """

    name: str
    check: Callable[[Mapping[str, Any]], bool]


@dataclass(frozen=True)
class Failure:
    level: str          # LEVEL_SYNTAX | LEVEL_SCHEMA | LEVEL_SEMANTIC
    type: str           # одна из констант выше
    field: str | None   # имя поля или имя правила; None для сбоев всего ответа
    message: str = ""


@dataclass(frozen=True)
class Classification:
    level: str                                   # LEVEL_OK, если сбоев нет
    failures: tuple[Failure, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        # TODO: True, если level == LEVEL_OK
        ...


class FailureClassifier:
    """Классифицирует ответ модели по уровню сбоя.

    Ответ — сырой текст (str / bytes), уже разобранный объект (dict) или None.
    """

    def __init__(
        self,
        schema: Mapping[str, FieldSpec],
        rules: Sequence[SemanticRule] = (),
        allow_extra: bool = False,
    ) -> None:
        # TODO: сохранить schema, rules, allow_extra
        ...

    def classify(self, response: str | bytes | Mapping[str, Any] | None) -> Classification:
        # TODO: 1) синтаксис -> 2) схема -> 3) семантика, останавливаясь на первом
        #   уровне, где нашлись сбои (см. задание). Входной dict не изменять.
        ...

    def _check_syntax(self, response: Any) -> tuple[Any, list[Failure]]:
        # TODO: вернуть (распарсенный объект, сбои). None / пустая строка -> EMPTY_RESPONSE,
        #   неразбираемый текст -> INVALID_JSON. dict принимается как есть.
        ...

    def _check_schema(self, data: Any) -> list[Failure]:
        # TODO: собрать ВСЕ схемные сбои, а не только первый:
        #   NOT_AN_OBJECT, MISSING_FIELD, UNEXPECTED_FIELD (если не allow_extra),
        #   NULL_NOT_ALLOWED, WRONG_TYPE, NOT_IN_ENUM
        # Без приведения типов: «1200» вместо числа — это WRONG_TYPE.
        # bool не считается int/float; int годится для float.
        ...

    def _check_semantics(self, data: Mapping[str, Any]) -> list[Failure]:
        # TODO: прогнать rules; сбой — check вернул False или бросил исключение
        ...


class FailureStats:
    """Счётчики сбоев по уровням, типам ошибок и полям."""

    def __init__(self) -> None:
        # TODO: завести счётчики (collections.Counter) и общее число ответов
        ...

    def record(self, classification: Classification) -> None:
        # TODO: +1 к общему числу ответов и к by_level[classification.level];
        #   по каждому Failure: +1 к by_type[failure.type] и, если есть field, к by_field[failure.field]
        ...

    @property
    def total(self) -> int:
        # TODO
        ...

    @property
    def ok_count(self) -> int:
        # TODO
        ...

    def by_level(self) -> dict[str, int]:
        # TODO: словарь по всем LEVELS (нули тоже присутствуют)
        ...

    def by_type(self) -> dict[str, int]:
        # TODO
        ...

    def by_field(self) -> dict[str, int]:
        # TODO
        ...

    def failure_rate(self, level: str | None = None) -> float:
        # TODO: доля ответов со сбоем (level=None — любой уровень, иначе только этот);
        #   0.0 при пустой статистике; неизвестный level -> ValueError
        ...

    def top_types(self, n: int = 3) -> list[tuple[str, int]]:
        # TODO: n самых частых типов ошибок; при равенстве — по имени типа
        ...

    def reset(self) -> None:
        # TODO
        ...
