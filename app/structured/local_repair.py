from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import Enum
from typing import Any

from app.structured.parsing import ParseErrorKind

__all__ = [
    "STEP_STRIP_FENCE",
    "STEP_EXTRACT_SPAN",
    "STEP_SINGLE_QUOTES",
    "STEP_TRAILING_COMMAS",
    "STEP_CLOSE_BRACKETS",
    "REASON_EMPTY",
    "REASON_UNRECOVERABLE",
    "REASON_TRUNCATED_IN_STRING",
    "REASON_TRUNCATED_IN_NUMBER",
    "REASON_TRUNCATED_UNCLOSABLE",
    "REASON_RISKY_DISABLED",
    "REASON_VALIDATION_REQUIRED",
    "REASON_VALIDATION_FAILED",
    "RepairStep",
    "LocalRepairResult",
    "strip_markdown_fence",
    "extract_json_span",
    "single_to_double_quotes",
    "remove_trailing_commas",
    "close_open_brackets",
    "local_repair",
    "pydantic_validator",
    "FieldEvent",
    "StreamError",
    "StreamOutcome",
    "PartialJsonStream",
    "consume_stream",
]

# Имена исправлений в журнале (RepairStep.name)
STEP_STRIP_FENCE = "strip_markdown_fence"
STEP_EXTRACT_SPAN = "extract_json_span"
STEP_SINGLE_QUOTES = "single_to_double_quotes"
STEP_TRAILING_COMMAS = "remove_trailing_commas"
STEP_CLOSE_BRACKETS = "close_open_brackets"

# Причины, по которым локальный repair не дал результата (LocalRepairResult.reason)
REASON_EMPTY = "empty"
REASON_UNRECOVERABLE = "unrecoverable"                  # после всех исправлений json.loads по-прежнему падает
REASON_TRUNCATED_IN_STRING = "truncated_in_string"      # оборвано внутри строки: дописывать нельзя
REASON_TRUNCATED_IN_NUMBER = "truncated_in_number"      # оборвано на цифре: число могло быть длиннее
REASON_TRUNCATED_UNCLOSABLE = "truncated_unclosable"    # после закрытия скобок JSON всё равно невалиден
REASON_RISKY_DISABLED = "risky_disabled"                # нужен рискованный шаг, а allow_risky=False
REASON_VALIDATION_REQUIRED = "validation_required"      # рискованный шаг есть, а validator не передан
REASON_VALIDATION_FAILED = "validation_failed"          # validator отверг результат рискованного шага


@dataclass(frozen=True)
class RepairStep:
    """Одна запись журнала: какое исправление применено и к какому классу ошибки оно привязано."""

    name: str                 # одна из констант STEP_*
    kind: ParseErrorKind      # класс ошибки из урока 1.1, который это исправление лечит
    risky: bool               # True: исправление могло исказить смысл (см. close_open_brackets)
    detail: str = ""          # короткое описание для логов, например "removed 2 trailing commas"
    # ВАЖНО: в detail нельзя класть содержимое ответа модели (там бывают персональные данные)


@dataclass(frozen=True)
class LocalRepairResult:
    ok: bool                                  # True: value можно отдавать дальше (на валидацию схемой)
    value: Any = None                         # разобранное значение; при ok=False всегда None
    repaired_text: str = ""                   # текст после всех применённых исправлений
    steps: tuple[RepairStep, ...] = ()        # журнал исправлений в порядке применения
    reason: str | None = None                 # при ok=False — одна из констант REASON_*

    @property
    def risky(self) -> bool:
        # TODO: True, если среди steps есть хотя бы один рискованный шаг
        raise NotImplementedError

    @property
    def step_names(self) -> tuple[str, ...]:
        # TODO: имена шагов в порядке применения
        raise NotImplementedError


Validator = Callable[[Any], bool]  # True: значение прошло проверку по схеме; не должен бросать исключения


# ----------------------------------------------------------------------------------------------
# Часть 1. Отдельные исправления. Каждая функция возвращает None, если ей нечего чинить.
# ----------------------------------------------------------------------------------------------

def strip_markdown_fence(text: str) -> str | None:
    """Достать содержимое первого блока ```...``` (класс MARKDOWN_FENCE)."""
    # TODO: если "```" в тексте нет -> None.
    # TODO: содержимое начинается после первой строки с открывающим ограждением (``` или ```json)
    #       и заканчивается перед следующим "```". Если закрывающего ограждения нет
    #       (ответ оборвался) — взять всё до конца текста.
    # TODO: вернуть содержимое с убранными пробелами по краям.
    raise NotImplementedError


def extract_json_span(text: str) -> str | None:
    """Вырезать JSON из окружающего текста (класс SURROUNDING_TEXT)."""
    # TODO: найти первую "{" или "[". Нет скобки -> None.
    # TODO: от неё пройти по тексту, считая глубину скобок. Строки в двойных кавычках пропускать
    #       целиком (учитывайте экранирование \" внутри строки): скобки в строках не считаются.
    # TODO: на глубине 0 закончить: вернуть text[start:end+1]. Если скобки так и не сбалансировались
    #       (ответ оборван) — вернуть text[start:] без пробелов справа.
    # TODO: если результат совпадает с text.strip() — чинить нечего, вернуть None.
    raise NotImplementedError


def single_to_double_quotes(text: str) -> str | None:
    """Заменить строки в одинарных кавычках на строки в двойных (класс SYNTAX)."""
    # TODO: консервативное правило: если в тексте нет символа " вообще, а символ ' есть —
    #       пройти по тексту; ' вне строки открывает строку, ' внутри строки закрывает её.
    # TODO: внутри строки: \' -> ', символ " -> \" (экранировать), остальные escape-последовательности
    #       оставить как есть.
    # TODO: если в тексте есть и ' и " (непонятно, что апостроф, а что кавычка) — вернуть None,
    #       не угадывать. Незакрытая строка -> None.
    raise NotImplementedError


def remove_trailing_commas(text: str) -> str | None:
    """Убрать запятые перед закрывающей скобкой: {"a": 1,} и [1, 2,] (класс SYNTAX)."""
    # TODO: пройти по тексту, пропуская строки в двойных кавычках: запятая внутри строки
    #       (например "x,}") — это данные, её трогать нельзя.
    # TODO: запятая вне строки, за которой (после пробелов) идёт } или ], удаляется.
    # TODO: ничего не удалено -> None.
    raise NotImplementedError


def close_open_brackets(text: str) -> tuple[str | None, str]:
    """Закрыть скобки обрезанного ответа (класс TRUNCATED). РИСКОВАННОЕ исправление.

    Возвращает (закрытый_текст, детали) при успехе и (None, REASON_*) при отказе.
    """
    # TODO: пройти по тексту со стеком открытых скобок, пропуская строки в двойных кавычках.
    # TODO: ответ оборван ВНУТРИ строки -> (None, REASON_TRUNCATED_IN_STRING). Строки не дописываем:
    #       "ООО «Рома" нельзя превращать в "ООО «Рома»".
    # TODO: открытых скобок нет -> (None, REASON_UNRECOVERABLE): закрывать нечего.
    # TODO: текст (после rstrip) заканчивается цифрой -> (None, REASON_TRUNCATED_IN_NUMBER):
    #       "amount_net": 1000 могло быть "amount_net": 100000.
    # TODO: убрать висячую запятую в конце, дописать закрывающие скобки в обратном порядке стека.
    # TODO: если json.loads(кандидат) падает (оборвано на ключе или после двоеточия) ->
    #       (None, REASON_TRUNCATED_UNCLOSABLE). Ключи без значений не достраиваем.
    # TODO: успех -> (кандидат, "appended <закрывающие скобки>").
    raise NotImplementedError


# ----------------------------------------------------------------------------------------------
# Часть 1. Конвейер.
# ----------------------------------------------------------------------------------------------

def local_repair(
    raw: str,
    *,
    validator: Validator | None = None,
    allow_risky: bool = True,
) -> LocalRepairResult:
    """Детерминированный repair без LLM. Запускается ДО repair loop из урока 4.2. Не бросает исключений."""
    # TODO: 1. Пустой ответ -> LocalRepairResult(ok=False, reason=REASON_EMPTY).
    # TODO: 2. json.loads(raw) прошёл -> ok=True, steps=() (исправлять нечего), repaired_text=raw.
    # TODO: 3. Применять исправления в таком порядке, после каждого пробуя json.loads:
    #          strip_markdown_fence -> extract_json_span -> single_to_double_quotes
    #          -> remove_trailing_commas -> close_open_brackets.
    #          Каждое сработавшее исправление добавляет RepairStep в журнал:
    #          fence -> MARKDOWN_FENCE, extract -> SURROUNDING_TEXT, кавычки и запятые -> SYNTAX,
    #          закрытие скобок -> TRUNCATED с risky=True. Как только json.loads прошёл — остановиться.
    # TODO: 4. Если close_open_brackets вернул отказ -> ok=False, reason из него, steps — то, что успели применить.
    #          Если после всех шагов json.loads падает -> ok=False, REASON_UNRECOVERABLE.
    # TODO: 5. Политика рискованных шагов: в журнале есть risky-шаг, затем
    #          - allow_risky=False -> ok=False, REASON_RISKY_DISABLED;
    #          - validator is None -> ok=False, REASON_VALIDATION_REQUIRED (без схемы проверить нечем);
    #          - validator(value) is False -> ok=False, REASON_VALIDATION_FAILED.
    #          Для безрисковых шагов validator не вызывается: проверка схемой — следующий этап пайплайна.
    # TODO: 6. При ok=False value=None, но steps и repaired_text сохраните: они нужны для логов.
    raise NotImplementedError


def pydantic_validator(model: type) -> Validator:
    """Готовый адаптер: проверка значения pydantic-моделью (например, DocumentExtraction)."""
    from pydantic import ValidationError

    def check(value: Any) -> bool:
        try:
            model.model_validate(value)
        except ValidationError:
            return False
        return True

    return check


# ----------------------------------------------------------------------------------------------
# Часть 2 (необязательная). Потоковый разбор частичного JSON.
# ----------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class FieldEvent:
    """Поле верхнего уровня, значение которого полностью получено."""

    key: str
    value: Any
    index: int  # порядковый номер поля в потоке, с нуля


@dataclass(frozen=True)
class StreamError:
    kind: ParseErrorKind
    message: str          # без содержимого ответа
    position: int         # смещение символа в потоке с начала (сквозное по всем чанкам)


@dataclass(frozen=True)
class StreamOutcome:
    fields: dict[str, Any]
    done: bool                       # True: корневой объект закрыт и после него нет мусора
    error: StreamError | None
    chunks_consumed: int             # сколько чанков прочитано из источника


class PartialJsonStream:
    """Инкрементальный разбор одного JSON-объекта: поля отдаются по мере поступления."""

    def __init__(self) -> None:
        # TODO: состояние автомата: буфер/позиция, стадия (ждём "{", ключ, двоеточие, значение, после значения),
        #       глубина вложенности и признак строки/экранирования для текущего значения,
        #       накопленные поля, ошибка, признак завершения.
        self._fields: dict[str, Any] = {}
        self._error: StreamError | None = None
        self._done = False

    @property
    def fields(self) -> dict[str, Any]:
        return dict(self._fields)

    @property
    def done(self) -> bool:
        return self._done

    @property
    def error(self) -> StreamError | None:
        return self._error

    def feed(self, chunk: str) -> list[FieldEvent]:
        """Принять очередной чанк; вернуть поля, завершённые именно в этом чанке."""
        # TODO: разбирать посимвольно; граница чанка может проходить где угодно — внутри ключа,
        #       строки, числа или escape-последовательности: состояние хранится между вызовами.
        # TODO: значение поля считается завершённым так: строка — на закрывающей кавычке; объект/массив —
        #       когда глубина вернулась к 0; число/true/false/null — на первом разделителе (, } или пробел).
        #       Завершённое значение разбирайте json.loads от накопленного фрагмента.
        # TODO: ошибки (после ошибки feed возвращает [] и ничего не меняет). Позиция — смещение символа:
        #       - первый непробельный символ не "{": "`" -> MARKDOWN_FENCE, буква -> SURROUNDING_TEXT, иначе SYNTAX
        #       - ключ не в двойных кавычках, "}" сразу после запятой (висячая запятая), пустое значение
        #         (",", "}" вместо значения), не-JSON значение (одинарные кавычки, True) -> SYNTAX
        #       - непробельный символ ПОСЛЕ закрытия корневого объекта -> SURROUNDING_TEXT
        #         (уже полученные поля остаются доступными)
        raise NotImplementedError

    def finish(self) -> StreamError | None:
        """Источник закончился. Объект не закрыт и ошибки нет -> ошибка TRUNCATED (и вернуть её)."""
        # TODO: вернуть self._error (существующую или только что созданную), либо None, если всё закрыто
        raise NotImplementedError


def consume_stream(
    chunks: Iterable[str],
    *,
    on_field: Callable[[FieldEvent], None] | None = None,
) -> StreamOutcome:
    """Прочитать поток чанков, вызывая on_field на каждое готовое поле. На первой ошибке ПРЕКРАТИТЬ чтение."""
    # TODO: создать PartialJsonStream, для каждого чанка вызвать feed и on_field по событиям.
    # TODO: как только stream.error не None — выйти из цикла, НЕ дочитывая источник
    #       (так вы экономите токены генерации: поток можно оборвать на стороне клиента).
    # TODO: если цикл закончился сам — вызвать finish(). chunks_consumed — число прочитанных чанков.
    raise NotImplementedError
