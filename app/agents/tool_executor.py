from __future__ import annotations

import logging
import threading
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Iterable, Mapping, Protocol, Sequence

from app.agents.loop import Observation, ToolCall, ToolFn, UnknownAgentToolError
from app.agents.tool_registry import ToolArgumentsError, ToolResultError, ToolSpec
from app.agents.trajectory import ClockFn
from app.economics.token_budget import HeuristicCounter, TokenCounter

__all__ = [
    "DEFAULT_TIMEOUT_S",
    "DEFAULT_MAX_RESULT_TOKENS",
    "DEFAULT_MAX_CONCURRENCY",
    "DEFAULT_CHARS_PER_TOKEN",
    "DEFAULT_TRUNCATION_HINT",
    "TRUNCATION_MARKER",
    "SEVERITY_FIXABLE",
    "SEVERITY_FATAL",
    "SEVERITIES",
    "ERROR_INVALID_ARGUMENTS",
    "ERROR_UNKNOWN_TOOL",
    "ERROR_REJECTED",
    "ERROR_BLOCKED",
    "ERROR_TIMEOUT",
    "ERROR_UNAVAILABLE",
    "ERROR_BAD_RESULT",
    "ERROR_CRASHED",
    "ERROR_KINDS",
    "ToolInputError",
    "ToolUnavailableError",
    "ToolCallFailed",
    "FatalToolError",
    "ErrorInfo",
    "GuardVerdict",
    "CallGuard",
    "ToolCatalog",
    "TimeoutRunner",
    "ToolCallRecord",
    "RecordHook",
    "ToolOutcome",
    "ClipResult",
    "run_with_timeout",
    "classify_error",
    "format_error",
    "normalize_text",
    "truncation_note",
    "clip_to_tokens",
    "ToolExecutor",
]

logger = logging.getLogger(__name__)

# Значения по умолчанию. В production их задают на инструмент (tool_timeouts) и на шаг (бюджет токенов).
DEFAULT_TIMEOUT_S = 10.0
DEFAULT_MAX_RESULT_TOKENS = 1000
DEFAULT_MAX_CONCURRENCY = 4
# Счётчик по умолчанию — HeuristicCounter курса 6; для русского текста берём консервативное число символов на токен.
DEFAULT_CHARS_PER_TOKEN = 3.0

# Подсказка модели, как уточнить запрос, если результат пришлось сократить. Для инструмента можно задать свою.
DEFAULT_TRUNCATION_HINT = "Уточните запрос: сузьте период, добавьте фильтр или запросите конкретное поле."
# Начало пометки о сокращении: по нему модель, тесты и логи узнают обрезанный результат.
TRUNCATION_MARKER = "[результат сокращён"

# Тяжесть ошибки. fixable: модель может изменить вызов, и он получится. fatal: менять вызов бессмысленно,
# нужен сценарий приложения (эскалация, ответ «данных нет», повтор по правилам урока 2.3).
SEVERITY_FIXABLE = "fixable"
SEVERITY_FATAL = "fatal"
SEVERITIES = (SEVERITY_FIXABLE, SEVERITY_FATAL)

# Виды ошибок: по ним строятся метрики и алерты (не по тексту сообщения).
ERROR_INVALID_ARGUMENTS = "invalid_arguments"   # аргументы не прошли схему
ERROR_UNKNOWN_TOOL = "unknown_tool"             # такого инструмента нет
ERROR_REJECTED = "rejected"                     # инструмент сам отклонил вход модели (ToolInputError)
ERROR_BLOCKED = "blocked"                       # вызов не пропустил guard «до вызова»
ERROR_TIMEOUT = "timeout"                       # инструмент не ответил вовремя
ERROR_UNAVAILABLE = "unavailable"               # система-источник недоступна
ERROR_BAD_RESULT = "bad_result"                 # результат не соответствует схеме: баг кода инструмента
ERROR_CRASHED = "crashed"                       # любое другое исключение
ERROR_KINDS = (
    ERROR_INVALID_ARGUMENTS,
    ERROR_UNKNOWN_TOOL,
    ERROR_REJECTED,
    ERROR_BLOCKED,
    ERROR_TIMEOUT,
    ERROR_UNAVAILABLE,
    ERROR_BAD_RESULT,
    ERROR_CRASHED,
)


# --------------------------------------------------------------------------
# Исключения и типы (готово, не менять)
# --------------------------------------------------------------------------


class ToolInputError(ValueError):
    """Инструмент сообщает: вход модели неверен по смыслу («заказ ORD-9 не найден»). Текст читает модель, поэтому
    он должен говорить, что исправить. Это единственное исключение инструмента, которое считается исправимым."""


class ToolUnavailableError(RuntimeError):
    """Система-источник недоступна или отвечает ошибкой сервера. Менять аргументы бессмысленно."""


class ToolCallFailed(RuntimeError):
    """Исключение адаптера as_tools: цикл из loop.py превратит его в Observation(is_error=True).
    str(exc) — готовый текст для модели."""


class FatalToolError(ToolCallFailed):
    """Фатальная ошибка вызова: сигнал оркестратору эскалировать, а не просить модель повторить."""


@dataclass(frozen=True)
class ErrorInfo:
    kind: str           # ERROR_*
    severity: str       # SEVERITY_*
    message: str        # текст для модели: без стек-трейсов, адресов и секретов
    detail: str = ""    # полный текст для логов (может содержать то, чего модели видеть нельзя)

    @property
    def fatal(self) -> bool:
        return self.severity == SEVERITY_FATAL


@dataclass(frozen=True)
class GuardVerdict:
    """Решение guard «до вызова». Точка расширения: урок 2.3 подключит сюда права, идемпотентность и подтверждение."""

    allowed: bool = True
    reason: str = ""        # текст для модели, если вызов не разрешён
    fatal: bool = False     # True: отказ нельзя обойти изменением вызова

    @classmethod
    def allow(cls) -> GuardVerdict:
        return cls(True)

    @classmethod
    def deny(cls, reason: str, *, fatal: bool = False) -> GuardVerdict:
        return cls(False, reason, fatal)


# Guard получает вызов и контракт инструмента. Вызывается после проверки аргументов и до выполнения инструмента.
CallGuard = Callable[[ToolCall, ToolSpec], GuardVerdict]

# Исполнитель по таймауту: (функция без аргументов, секунды) -> результат; при превышении — TimeoutError.
TimeoutRunner = Callable[[Callable[[], Any], float], Any]


class ToolCatalog(Protocol):
    """Что исполнителю нужно от реестра. AgentToolRegistry из урока 2.1 этому Protocol удовлетворяет."""

    def names(self) -> tuple[str, ...]: ...

    def spec(self, name: str) -> ToolSpec: ...

    def validate(self, name: str, arguments: Mapping[str, Any]) -> Any: ...

    def call(self, name: str, arguments: Mapping[str, Any]) -> str: ...


@dataclass(frozen=True)
class ToolCallRecord:
    """Запись об одном вызове. Дополняет шаг траектории (урок 1.2): вид и тяжесть ошибки, токены до и после сокращения."""

    tool: str
    arguments: Mapping[str, Any]
    ok: bool
    error_kind: str = ""
    severity: str = ""
    latency_s: float = 0.0
    original_tokens: int = 0     # размер результата до сокращения (0 для ошибок)
    returned_tokens: int = 0     # размер результата, который увидела модель (0 для ошибок)
    truncated: bool = False
    detail: str = ""             # подробности ошибки для логов

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "arguments": dict(self.arguments)}


RecordHook = Callable[[ToolCallRecord], None]


@dataclass(frozen=True)
class ToolOutcome:
    """Итог вызова: что получит модель и что записано в журнал."""

    call: ToolCall
    observation: Observation
    record: ToolCallRecord

    @property
    def ok(self) -> bool:
        return self.record.ok

    @property
    def fatal(self) -> bool:
        return self.record.severity == SEVERITY_FATAL

    def raise_if_fatal(self) -> None:
        if self.fatal:
            raise FatalToolError(self.observation.content)


@dataclass(frozen=True)
class ClipResult:
    text: str
    truncated: bool
    original_tokens: int
    returned_tokens: int


# --------------------------------------------------------------------------
# Готовые части (не менять)
# --------------------------------------------------------------------------


def run_with_timeout(fn: Callable[[], Any], timeout_s: float) -> Any:
    # Выполняет fn в отдельном потоке и ждёт не дольше timeout_s. Не ответил вовремя -> TimeoutError.
    # ВАЖНО: поток нельзя убить. Инструмент, на который мы перестали ждать, продолжает работать и может
    # дописать побочный эффект позже. Для инструментов с записью это решается идемпотентностью (урок 2.3).
    box: dict[str, Any] = {}
    done = threading.Event()

    def target() -> None:
        try:
            box["value"] = fn()
        except BaseException as exc:  # noqa: BLE001 - передаём исключение вызвавшему потоку
            box["error"] = exc
        finally:
            done.set()

    threading.Thread(target=target, daemon=True, name="tool-call").start()
    if not done.wait(timeout_s):
        raise TimeoutError(f"нет ответа за {timeout_s:g} с")
    if "error" in box:
        raise box["error"]
    return box["value"]


def format_error(tool: str, info: ErrorInfo) -> str:
    # Текст ошибки для модели. Исправимая ошибка просит поправить вызов; фатальная запрещает повторять.
    if info.severity == SEVERITY_FATAL:
        return (
            f"Инструмент {tool} не удалось выполнить [{info.kind}]: {info.message}\n"
            "Не повторяйте этот вызов: сообщите пользователю, что получить данные не удалось."
        )
    return f"Ошибка вызова {tool} [{info.kind}]: {info.message}"


def truncation_note(original_tokens: int, hint: str = DEFAULT_TRUNCATION_HINT) -> str:
    # Пометка в конце сокращённого результата: модель должна знать, что видит не всё, и что делать дальше.
    return f"\n\n{TRUNCATION_MARKER}: исходно {original_tokens} токенов, показано начало. {hint}]"


# --------------------------------------------------------------------------
# Задание урока 2.2, часть 1: классификация, нормализация, сокращение
# --------------------------------------------------------------------------


def classify_error(exc: BaseException) -> ErrorInfo:
    # Превращает исключение вызова в ErrorInfo. Порядок проверок важен: TimeoutError и ConnectionError —
    # подклассы OSError, а нужно различать их до общих случаев.
    # TODO: ToolArgumentsError -> ERROR_INVALID_ARGUMENTS, SEVERITY_FIXABLE, message = str(exc), detail = str(exc)
    # TODO: UnknownAgentToolError -> ERROR_UNKNOWN_TOOL, FIXABLE; в message назвать инструмент (exc.args[0]):
    #       «Инструмента «<имя>» нет в наборе. Выберите инструмент из доступных.»
    # TODO: ToolInputError -> ERROR_REJECTED, FIXABLE, message = str(exc)
    # TODO: TimeoutError (в Python 3.11+ это же asyncio.TimeoutError) -> ERROR_TIMEOUT, FATAL,
    #       message «Инструмент не ответил за отведённое время.», detail = str(exc)
    # TODO: ToolUnavailableError или ConnectionError -> ERROR_UNAVAILABLE, FATAL, message «Система-источник недоступна.»,
    #       detail = «<ТипИсключения>: <текст>»
    # TODO: ToolResultError -> ERROR_BAD_RESULT, FATAL, message «Инструмент вернул результат в неожиданном формате.»
    #       (это баг кода инструмента, а не ошибка модели), detail = str(exc)
    # TODO: любое другое исключение -> ERROR_CRASHED, FATAL; message «Внутренняя ошибка инструмента (<ТипИсключения>).»
    #       БЕЗ текста исключения: в нём бывают адреса, пароли, SQL. Полный текст «<Тип>: <текст>» — только в detail
    ...


def normalize_text(text: str) -> str:
    # Приводит результат инструмента к компактному виду до подсчёта токенов.
    # TODO: «\r\n» и одиночный «\r» -> «\n»
    # TODO: убрать пробелы и табуляции в конце каждой строки
    # TODO: три и более перевода строки подряд -> ровно два
    # TODO: убрать пустое пространство в начале и в конце всего текста (strip)
    ...


def clip_to_tokens(
    text: str,
    counter: TokenCounter,
    max_tokens: int,
    *,
    hint: str = DEFAULT_TRUNCATION_HINT,
) -> ClipResult:
    # Сокращает text так, чтобы результат (вместе с пометкой) занимал НЕ БОЛЬШЕ max_tokens по counter.
    # TODO: max_tokens < 1 -> ValueError
    # TODO: original = counter.count(text); original <= max_tokens -> ClipResult(text, False, original, original):
    #       текст возвращается без изменений, даже если бюджет меньше пометки
    # TODO: иначе note = truncation_note(original, hint); counter.count(note) > max_tokens -> ValueError
    #       (в бюджет не помещается даже пометка)
    # TODO: найти бинарным поиском НАИБОЛЬШЕЕ k (0..len(text)), для которого
    #       counter.count(text[:k].rstrip() + note) <= max_tokens. Счётчик монотонен: чем длиннее начало, тем не меньше токенов.
    #       Не режьте «по пропорции длины»: она ошибается в обе стороны, а нужно заполнить бюджет и не превысить его
    # TODO: итоговый текст = text[:k].rstrip() + note; truncated=True; returned_tokens = counter.count(итоговый текст)
    ...


# --------------------------------------------------------------------------
# Задание урока 2.2, часть 2: исполнитель
# --------------------------------------------------------------------------


class ToolExecutor:
    """Исполнитель вызовов инструментов. Модель только просит вызов; здесь он проверяется, ограничивается по времени
    и размеру, а любая ошибка превращается в Observation, а не в исключение цикла.

    Совместим с Protocol ToolRunner урока 3.2: метод execute(call: ToolCall) -> Observation."""

    def __init__(
        self,
        catalog: ToolCatalog,
        *,
        counter: TokenCounter | None = None,
        max_result_tokens: int = DEFAULT_MAX_RESULT_TOKENS,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        tool_timeouts: Mapping[str, float] | None = None,
        truncation_hints: Mapping[str, str] | None = None,
        guards: Sequence[CallGuard] = (),
        max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
        clock: ClockFn = time.monotonic,
        timeout_runner: TimeoutRunner = run_with_timeout,
        on_record: RecordHook | None = None,
    ) -> None:
        # TODO: max_result_tokens < 1, timeout_s <= 0, max_concurrency < 1 или любой таймаут в tool_timeouts <= 0 -> ValueError
        # TODO: counter не задан -> HeuristicCounter(DEFAULT_CHARS_PER_TOKEN)
        # TODO: сохранить параметры; копии tool_timeouts, truncation_hints (словари) и guards (список);
        #       пустой журнал записей (список ToolCallRecord)
        ...

    def add_guard(self, guard: CallGuard) -> None:
        # Точка расширения для урока 2.3: guard добавляется в конец списка и применяется ко всем следующим вызовам.
        # TODO: добавить guard в список guards
        ...

    @property
    def records(self) -> tuple[ToolCallRecord, ...]:
        # TODO: копия журнала записей в порядке завершения вызовов (tuple)
        ...

    @property
    def has_fatal(self) -> bool:
        # TODO: есть ли в журнале запись с severity == SEVERITY_FATAL
        ...

    def execute_detailed(self, call: ToolCall) -> ToolOutcome:
        # Выполняет ОДИН вызов и никогда не бросает исключения инструмента наружу (BaseException вроде KeyboardInterrupt — бросает).
        # TODO: start = clock() — РОВНО ДВА вызова clock() на вызов: в начале и в конце, в том числе на путях ошибок
        # Порядок шагов (первая сработавшая ошибка заканчивает вызов, инструмент при ошибке НЕ выполняется):
        # 1. call.name нет в catalog.names() -> ErrorInfo(ERROR_UNKNOWN_TOOL, FIXABLE) с message вида
        #    «Инструмента «<имя>» нет. Доступные инструменты: a, b, c.» (список — из catalog.names())
        # 2. catalog.validate(call.name, call.arguments); исключение -> classify_error (ToolArgumentsError — исправимая)
        # 3. спец = catalog.spec(call.name); для каждого guard по порядку: verdict = guard(call, spec).
        #    verdict.allowed == False -> ErrorInfo(ERROR_BLOCKED, FATAL если verdict.fatal иначе FIXABLE, message = verdict.reason);
        #    следующие guard не вызываются. Исключение внутри guard -> ErrorInfo(ERROR_BLOCKED, FATAL,
        #    message «Не удалось проверить допустимость вызова; вызов не выполнен.», detail = «<Тип>: <текст>»): fail closed
        # 4. raw = timeout_runner(lambda: catalog.call(...), таймаут инструмента); таймаут инструмента — tool_timeouts.get(имя, timeout_s).
        #    Исключение (Exception) -> classify_error
        # 5. успех: text = normalize_text(str(raw)); clip_to_tokens(text, counter, max_result_tokens,
        #    hint=truncation_hints.get(имя, DEFAULT_TRUNCATION_HINT)); пустой результат остаётся пустым и не считается ошибкой
        #    ValueError из clip_to_tokens (бюджет шага меньше пометки) -> classify_error(exc): исполнитель не бросает исключений,
        #    это фатальная ошибка конфигурации, подробности — в detail записи
        # Итог: Observation(call.name, content, is_error) и ToolCallRecord:
        #    успех: ok=True, original_tokens/returned_tokens/truncated из ClipResult, error_kind="" и severity=""
        #    ошибка: ok=False, error_kind и severity из ErrorInfo, detail = info.detail, токены 0, truncated=False;
        #            content ошибки = format_error(call.name, info), is_error=True
        #    latency_s = max(0.0, конец - начало); arguments записи — копия dict(call.arguments)
        # TODO: добавить запись в журнал, затем вызвать on_record(запись), если он задан. Исключение из on_record
        #       не должно ломать вызов: перехватить Exception и записать logger.exception
        ...

    def execute(self, call: ToolCall) -> Observation:
        # TODO: Observation из execute_detailed(call)
        ...

    def as_tools(self, names: Iterable[str] | None = None) -> dict[str, ToolFn]:
        # Адаптер к run_agent из loop.py: Mapping[str, ToolFn]. Ключ — имя из catalog.names() (в порядке каталога),
        # значение — функция arguments -> текст.
        # TODO: names=None -> все имена каталога; иначе только перечисленные в ПОРЯДКЕ КАТАЛОГА; неизвестное имя -> UnknownAgentToolError
        # TODO: функция вызывает execute_detailed(ToolCall(name, arguments)); успех -> вернуть observation.content;
        #       фатальная ошибка -> raise FatalToolError(content); исправимая -> raise ToolCallFailed(content).
        #       Цикл из loop.py превратит исключение в Observation(is_error=True), а текст сохранится в сообщении.
        #       Имя в замыкании нужно привязать (ловушка с переменной цикла)
        ...

    async def execute_many(
        self,
        calls: Sequence[ToolCall],
        *,
        max_concurrency: int | None = None,
    ) -> list[ToolOutcome]:
        # Параллельные вызовы одного шага: модель попросила несколько независимых инструментов.
        # TODO: limit = max_concurrency или значение конструктора; limit < 1 -> ValueError
        # TODO: asyncio.Semaphore(limit) + asyncio.gather; каждый вызов — await asyncio.to_thread(self.execute_detailed, call)
        # TODO: результаты в ПОРЯДКЕ calls (а не в порядке завершения); пустой список -> []
        # TODO: ошибка одного вызова не отменяет остальные (execute_detailed не бросает)
        ...
