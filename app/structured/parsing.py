from dataclasses import dataclass
from enum import Enum
from typing import Any

__all__ = [
    "ParseErrorKind",
    "ParseError",
    "ParseResult",
    "parse_model_output",
    "classify_failure",
]


class ParseErrorKind(str, Enum):
    EMPTY = "empty"                          # пустой ответ или одни пробелы
    MARKDOWN_FENCE = "markdown_fence"        # JSON обёрнут в ```json ... ```
    SURROUNDING_TEXT = "surrounding_text"    # корректный JSON, но вокруг него есть текст
    TRUNCATED = "truncated"                  # ответ оборвался: не закрыта скобка или строка
    SYNTAX = "syntax"                        # всё остальное: лишние запятые, одинарные кавычки, не JSON


@dataclass(frozen=True)
class ParseError:
    kind: ParseErrorKind
    message: str
    position: int | None = None  # индекс символа в исходной строке, если известен


@dataclass(frozen=True)
class ParseResult:
    value: Any = None
    error: ParseError | None = None
    raw: str = ""

    @property
    def ok(self) -> bool:
        return self.error is None


def parse_model_output(raw: str) -> ParseResult:
    """Строгий разбор ответа модели. Никогда не бросает исключение из-за содержимого raw."""
    # TODO: 1. Пустая строка / одни пробелы -> ParseResult с ошибкой EMPTY.
    # TODO: 2. Попробовать json.loads(raw). Пробелы по краям допустимы, это штатный JSON.
    #          Успех -> ParseResult(value=..., raw=raw), error=None. Значение null тоже успех
    #          (поэтому успех определяется по error, а не по value).
    # TODO: 3. Иначе вызвать classify_failure(raw) и вернуть ParseResult(error=..., raw=raw).
    # ВАЖНО: парсер строгий — он НЕ чинит ответ (не вырезает ```json и не ищет скобки).
    #        Починка — отдельное решение, оно появится в уроках про repair (модуль 4).
    raise NotImplementedError


def classify_failure(raw: str) -> ParseError:
    """Определить класс ошибки для строки, которую не принял json.loads."""
    # TODO: проверять в таком порядке приоритета (первое сработавшее правило выигрывает):
    #   1. EMPTY: после strip() строка пуста.
    #   2. MARKDOWN_FENCE: в строке есть "```".
    #   3. SURROUNDING_TEXT: найти ПЕРВЫЙ символ "{" или "[" и вызвать от него
    #      json.JSONDecoder().raw_decode. Если полный JSON разобран, а до него или после него
    #      остался непустой текст -> SURROUNDING_TEXT. Пробуйте только первую скобку:
    #      вложенный объект внутри оборванного массива JSON-ом "вокруг текста" не считается.
    #   4. TRUNCATED: текст (после strip) начинается с "{" или "[", json.loads падает с
    #      JSONDecodeError, у которого позиция ошибки в конце текста ИЛИ сообщение про
    #      "Unterminated string" — то есть данные просто кончились.
    #   5. SYNTAX: всё остальное (ошибка в середине, одинарные кавычки, текст без JSON).
    # В message положите короткое описание для логов. Сам ответ модели в message НЕ кладите:
    # в нём могут быть персональные данные из договора.
    raise NotImplementedError
