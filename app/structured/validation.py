from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from pydantic import BaseModel, ValidationError

from app.structured.contract import ContractValidationError
from app.structured.failures import (
    EMPTY_RESPONSE,
    INVALID_JSON,
    LEVEL_OK,
    LEVEL_SCHEMA,
    LEVEL_SYNTAX,
    MISSING_FIELD,
    NOT_AN_OBJECT,
    NOT_IN_ENUM,
    NULL_NOT_ALLOWED,
    UNEXPECTED_FIELD,
    WRONG_TYPE,
    Classification,
    Failure,
)

__all__ = [
    "FieldError",
    "ValidationOutcome",
    "loc_to_path",
    "map_error_type",
    "collect_errors",
    "validate_response",
    "validate_or_raise",
    "format_errors",
    "to_classification",
    "find_open_objects",
]

MAX_INPUT_REPR = 80  # длина фрагмента входного значения в ошибке


# --------------------------------------------------------------------------
# Типы результата (готово, не менять)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class FieldError:
    path: str             # "$", "$.amount_net", "$.items[0].name"
    failure_type: str     # константа из failures.py: MISSING_FIELD, WRONG_TYPE, ...
    message: str          # сообщение Pydantic или наше (для syntax-ошибок)
    error_type: str = ""  # исходный тип ошибки Pydantic: "missing", "extra_forbidden", ...
    input_repr: str = ""  # усечённое repr входного значения (может быть пустым)
    level: str = LEVEL_SCHEMA


@dataclass(frozen=True)
class ValidationOutcome:
    value: BaseModel | None = None
    errors: tuple[FieldError, ...] = field(default_factory=tuple)
    raw_text: str = ""  # исходный текст, если на входе был текст

    @property
    def ok(self) -> bool:
        return self.value is not None and not self.errors

    @property
    def level(self) -> str:
        """LEVEL_OK / LEVEL_SYNTAX / LEVEL_SCHEMA — самый «глубокий» провал среди ошибок."""
        if not self.errors:
            return LEVEL_OK
        return LEVEL_SYNTAX if any(e.level == LEVEL_SYNTAX for e in self.errors) else LEVEL_SCHEMA

    @property
    def paths(self) -> tuple[str, ...]:
        return tuple(e.path for e in self.errors)


# --------------------------------------------------------------------------
# Ваше задание
# --------------------------------------------------------------------------


def loc_to_path(loc: tuple[int | str, ...]) -> str:
    # TODO: превратить loc Pydantic в путь в стиле JSONPath:
    #   ()                         -> "$"
    #   ("amount_net",)            -> "$.amount_net"
    #   ("items", 0, "name")       -> "$.items[0].name"
    #   ("items", 2)               -> "$.items[2]"
    # Строковые элементы добавляются через ".", int — как "[i]".
    raise NotImplementedError


def map_error_type(error_type: str, input_value: Any = None) -> str:
    # TODO: тип ошибки Pydantic -> тип сбоя из failures.py:
    #   "missing"                          -> MISSING_FIELD
    #   "extra_forbidden"                  -> UNEXPECTED_FIELD
    #   "model_type", "dict_type",
    #   "model_attributes_type"            -> NOT_AN_OBJECT
    #   input_value is None                -> NULL_NOT_ALLOWED (Pydantic даёт для None в enum-поле тип "enum")
    #   "enum", "literal_error"            -> NOT_IN_ENUM
    #   всё остальное (типы, формат даты, парсинг числа) -> WRONG_TYPE
    # Порядок проверки важен: missing/extra/NOT_AN_OBJECT, затем None, затем enum.
    raise NotImplementedError


def collect_errors(exc: ValidationError) -> tuple[FieldError, ...]:
    # TODO: пройти по exc.errors() и собрать FieldError:
    #   path = loc_to_path(err["loc"]); failure_type = map_error_type(err["type"], err.get("input"));
    #   message = err["msg"]; error_type = err["type"];
    #   input_repr = repr(err["input"]), обрезанный до MAX_INPUT_REPR символов
    #   (для "missing" и "extra_forbidden" input_repr оставьте пустым — для missing это весь объект).
    # Дубликаты (одинаковые path + failure_type) не повторять; порядок — как в exc.errors().
    raise NotImplementedError


def validate_response(
    model: type[BaseModel],
    response: str | bytes | Mapping[str, Any] | None,
    *,
    strict: bool = False,
) -> ValidationOutcome:
    # TODO: никогда не бросать исключений наружу; всегда вернуть ValidationOutcome.
    #   1. None, пустая или пробельная строка/bytes -> одна ошибка path "$", EMPTY_RESPONSE, level SYNTAX
    #   2. текст/bytes -> json.loads; сбой -> одна ошибка path "$", INVALID_JSON, level SYNTAX
    #      (bytes декодировать как utf-8; raw_text заполнить текстом)
    #   3. Mapping или результат json.loads -> валидация моделью.
    #      strict=False: model.model_validate(data)
    #      strict=True — без приведения типов: «1200» вместо числа должно стать WRONG_TYPE.
    #      Подсказка: model.model_validate_json(json.dumps(data), strict=True) принимает строки-даты
    #      и enum-значения, но не превращает "1200" в число.
    #   4. ValidationError -> ValidationOutcome(errors=collect_errors(exc)); успех -> value=экземпляр.
    #   Входной dict не изменять.
    raise NotImplementedError


def validate_or_raise(
    model: type[BaseModel],
    response: str | bytes | Mapping[str, Any] | None,
    *,
    strict: bool = False,
) -> BaseModel:
    # TODO: вызвать validate_response; при успехе вернуть value, иначе бросить
    #   ContractValidationError(сообщение, errors=format_errors(outcome.errors)).
    #   Это то, что делает OutputContract.validate (урок 1.4), только со структурированными путями.
    raise NotImplementedError


def format_errors(errors: tuple[FieldError, ...] | list[FieldError]) -> list[str]:
    # TODO: по строке на ошибку: "<path>: <message> [<failure_type>]",
    #   например "$.amount_net: Input should be a valid number [wrong_type]".
    #   Эти строки уходят в ContractFailure.errors и (в модуле 4) в repair-промпт.
    raise NotImplementedError


def to_classification(outcome: ValidationOutcome) -> Classification:
    # TODO: связать с failures.py (урок 1.2):
    #   успех -> Classification(level=LEVEL_OK)
    #   иначе -> Classification(level=outcome.level, failures=...), где на каждую ошибку
    #   Failure(level=error.level, type=error.failure_type, field=error.path, message=error.message)
    raise NotImplementedError


def find_open_objects(json_schema: Mapping[str, Any]) -> list[str]:
    # TODO: найти в сгенерированной JSON Schema «открытые» объекты — те, где нет
    #   "additionalProperties": false. Объектом считается узел с "type": "object" или с "properties".
    #   Обойти корень и все вложенные узлы (в том числе "$defs"). Вернуть указатели вида
    #   "#" (корень), "#/$defs/Vendor", "#/properties/items/items"; список отсортировать.
    #   Пустой список — схема закрыта целиком; именно её можно отдавать strict-режиму провайдера.
    raise NotImplementedError
