from __future__ import annotations

import asyncio
import math
import random
import re
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import ClassVar, Protocol, runtime_checkable

from app.reliability.vtime import ClockFn, SleepFn
from app.routing.fallback import ProviderError

__all__ = [
    "HANG_S",
    "DEFAULT_RESPONSE",
    "OUTCOME_PENDING",
    "OUTCOME_OK",
    "OUTCOME_EMPTY",
    "OUTCOME_ERROR",
    "OUTCOME_CUT",
    "OUTCOME_CANCELLED",
    "OUTCOME_CLOSED",
    "Usage",
    "Completion",
    "CallRecord",
    "ProviderFault",
    "Fault",
    "Ok",
    "Delay",
    "Error",
    "Hang",
    "StreamCut",
    "StreamStall",
    "Empty",
    "rate_limited",
    "overloaded",
    "unavailable",
    "server_error",
    "bad_request",
    "unauthorized",
    "context_length_exceeded",
    "connection_dropped",
    "split_tokens",
    "count_tokens",
    "Schedule",
    "Always",
    "ByCall",
    "ByProbability",
    "ByTime",
    "as_schedule",
    "FakeProvider",
]

# «Зависание»: сон на это число секунд. На реальных часах это «никогда», на виртуальных
# (run_virtual) — мгновенный прыжок, поэтому тест без таймаута не повиснет навсегда.
HANG_S = 1.0e9
DEFAULT_RESPONSE = "Возврат оформлен в течение пяти рабочих дней после получения заявления"

# Исходы вызова в журнале (CallRecord.outcome).
OUTCOME_PENDING = "pending"      # вызов начался и ещё не закончился
OUTCOME_OK = "ok"                # ответ получен целиком
OUTCOME_EMPTY = "empty"          # «успешный» ответ без текста
OUTCOME_ERROR = "error"          # провайдер вернул ошибку
OUTCOME_CUT = "cut"              # поток или соединение оборваны посреди ответа
OUTCOME_CANCELLED = "cancelled"  # клиент отменил вызов (таймаут, отмена задачи)
OUTCOME_CLOSED = "closed"        # клиент сам закрыл стрим, не дочитав его


# ---------------------------------------------------------------- готовые типы (не задание)


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass(frozen=True)
class Completion:
    text: str
    usage: Usage
    model: str = "fake-model"
    finish_reason: str = "stop"      # "stop" или "length" (ответ обрезан max_tokens)
    call_no: int = 0


@dataclass
class CallRecord:
    """Запись журнала: создаётся в начале вызова (pending) и дополняется по его окончании."""

    call_no: int
    method: str                      # "generate" или "stream"
    prompt: str
    started_at: float
    fault: str = "ok"                # имя сценария (Fault.name), применённого к вызову
    outcome: str = OUTCOME_PENDING
    finished_at: float | None = None
    status: int | None = None        # HTTP-статус ошибки, если она была
    tokens_emitted: int = 0          # сколько токенов ответа ушло клиенту
    error: str = ""

    @property
    def duration_s(self) -> float | None:
        if self.finished_at is None:
            return None
        return self.finished_at - self.started_at


# ---------------------------------------------------------------- ошибка провайдера


class ProviderFault(ProviderError):
    """Ошибка фейкового провайдера: совместима с ProviderError/classify_error курса 5."""

    def __init__(
        self,
        message: str = "",
        *,
        status: int | None = None,
        kind: str | None = None,
        retry_after_s: float | None = None,
        provider: str = "fake",
        call_no: int = 0,
        fault: str = "",
        partial_text: str = "",
        tokens_emitted: int = 0,
    ) -> None:
        # TODO: пустое сообщение заменить на "HTTP <status>" (если status задан), иначе на kind, иначе на
        #       "provider error"
        # TODO: вызвать super().__init__(message, status=..., kind=..., retry_after_s=...)
        # TODO: сохранить в атрибуты и сами status, kind, retry_after_s (не полагаясь на базовый класс: он
        #       может быть ещё не реализован), а также provider, call_no, fault, partial_text, tokens_emitted
        ...

    @property
    def headers(self) -> dict[str, str]:
        # TODO: retry_after_s не задан -> {}; иначе {"retry-after": ...}: целое значение без дробной части
        #       ("2" для 2.0), дробное — через repr(float) ("0.5")
        ...


# ---------------------------------------------------------------- сценарии отказов


def _check_non_negative(**values: float) -> None:
    # TODO: для каждого значения: bool, не число, NaN или отрицательное -> ValueError с именем параметра
    ...


@dataclass(frozen=True)
class Fault:
    """База сценариев. Сценарий описывает, что случится с ОДНИМ вызовом."""

    name: ClassVar[str] = "fault"


@dataclass(frozen=True)
class Ok(Fault):
    """Нормальный ответ без задержки."""

    name: ClassVar[str] = "ok"


@dataclass(frozen=True)
class Delay(Fault):
    """Ответ приходит, но через seconds секунд (для стрима — задержка до первого токена, TTFT)."""

    name: ClassVar[str] = "delay"
    seconds: float = 0.0

    def __post_init__(self) -> None:
        _check_non_negative(seconds=self.seconds)


@dataclass(frozen=True)
class Error(Fault):
    """Провайдер отвечает ошибкой (через after_s секунд). status=None — ошибка соединения без HTTP."""

    name: ClassVar[str] = "error"
    status: int | None = 500
    message: str = ""
    retry_after_s: float | None = None
    kind: str | None = None
    after_s: float = 0.0

    def __post_init__(self) -> None:
        # TODO: after_s и (если задан) retry_after_s неотрицательны (_check_non_negative)
        # TODO: status не None, bool или вне диапазона 100..599 -> ValueError
        ...


@dataclass(frozen=True)
class Hang(Fault):
    """Провайдер принял запрос и молчит: ни ответа, ни ошибки, ни первого токена."""

    name: ClassVar[str] = "hang"


@dataclass(frozen=True)
class StreamCut(Fault):
    """Стрим обрывается после after_tokens токенов. Ответ короче after_tokens токенов не обрывается."""

    name: ClassVar[str] = "stream_cut"
    after_tokens: int = 0

    def __post_init__(self) -> None:
        _check_non_negative(after_tokens=self.after_tokens)


@dataclass(frozen=True)
class StreamStall(Fault):
    """Пауза pause_s секунд после after_tokens токенов, затем стрим продолжается.

    По умолчанию пауза равна HANG_S — это «стрим завис посреди ответа».
    """

    name: ClassVar[str] = "stream_stall"
    after_tokens: int = 0
    pause_s: float = HANG_S

    def __post_init__(self) -> None:
        _check_non_negative(after_tokens=self.after_tokens, pause_s=self.pause_s)


@dataclass(frozen=True)
class Empty(Fault):
    """HTTP 200 с пустым текстом (после after_s секунд): «успех», который успехом не является."""

    name: ClassVar[str] = "empty"
    after_s: float = 0.0

    def __post_init__(self) -> None:
        _check_non_negative(after_s=self.after_s)


# Готовые заготовки типовых ошибок (не задание).
def rate_limited(retry_after_s: float | None = 1.0, *, after_s: float = 0.0) -> Error:
    return Error(status=429, message="rate limit exceeded", retry_after_s=retry_after_s, after_s=after_s)


def overloaded(*, after_s: float = 0.0) -> Error:
    return Error(status=529, message="provider overloaded", after_s=after_s)


def unavailable(retry_after_s: float | None = None, *, after_s: float = 0.0) -> Error:
    return Error(status=503, message="service unavailable", retry_after_s=retry_after_s, after_s=after_s)


def server_error(*, after_s: float = 0.0) -> Error:
    return Error(status=500, message="internal server error", after_s=after_s)


def bad_request() -> Error:
    return Error(status=400, message="bad request")


def unauthorized() -> Error:
    return Error(status=401, message="invalid api key")


def context_length_exceeded() -> Error:
    return Error(status=400, message="context length exceeded", kind="context_length")


def connection_dropped(*, after_s: float = 0.0) -> Error:
    return Error(status=None, message="connection reset by peer", kind="connection", after_s=after_s)


# ---------------------------------------------------------------- токены


def split_tokens(text: str) -> list[str]:
    # «Токен» фейкового провайдера — слово вместе с пробелами после него: "".join(split_tokens(t)) == t.
    # TODO: разбить text регулярным выражением \S+\s*; пустой текст или одни пробелы -> []
    ...


def count_tokens(text: str) -> int:
    # TODO: число токенов из split_tokens
    ...


# ---------------------------------------------------------------- расписания


@runtime_checkable
class Schedule(Protocol):
    """Расписание отвечает на вопрос «какой сценарий у вызова номер call_no (с 1) в момент now»."""

    def fault_for(self, call_no: int, now: float) -> Fault: ...


class Always:
    """Один и тот же сценарий для каждого вызова (по умолчанию Ok())."""

    def __init__(self, fault: Fault | None = None) -> None:
        # TODO: None -> Ok(); не Fault -> TypeError
        ...

    def fault_for(self, call_no: int, now: float) -> Fault:
        # TODO
        ...


class ByCall:
    """Сценарии по номеру вызова (нумерация с 1): точный номер или диапазон range, иначе default."""

    def __init__(self, faults: Mapping[int | range, Fault], default: Fault | None = None) -> None:
        # TODO: default None -> Ok(); ключ-число меньше 1 -> ValueError; ключ не int (и не bool) и не range ->
        #       TypeError; точные номера и диапазоны хранить отдельно
        ...

    @classmethod
    def sequence(cls, faults: Sequence[Fault], then: Fault | None = None) -> "ByCall":
        # TODO: i-й вызов (с 1) получает faults[i-1]; после конца списка — then (по умолчанию Ok())
        ...

    def fault_for(self, call_no: int, now: float) -> Fault:
        # TODO: точный номер -> диапазоны (по порядку) -> default
        ...


class ByProbability:
    """Сценарии по вероятности с фиксированным seed. Результат зависит ТОЛЬКО от (seed, call_no)."""

    def __init__(
        self,
        rules: Sequence[tuple[Fault, float]],
        seed: int = 0,
        default: Fault | None = None,
    ) -> None:
        # TODO: вероятность вне [0, 1] (в том числе NaN, bool) -> ValueError; сумма вероятностей > 1 (+1e-9) ->
        #       ValueError; default None -> Ok()
        ...

    def fault_for(self, call_no: int, now: float) -> Fault:
        # TODO: u = random.Random(f"{seed}:{call_no}").random() — отдельный генератор на КАЖДЫЙ вызов, а не один
        #       общий: тогда результат не зависит от порядка и параллельности вызовов
        # TODO: идти по правилам, копя сумму вероятностей: первое правило, для которого u < накопленной суммы,
        #       даёт сценарий; иначе default
        ...


class ByTime:
    """Сценарии по времени: окна [start, end) на часах провайдера, вне окон — default (авария и восстановление)."""

    def __init__(self, windows: Sequence[tuple[float, float, Fault]], default: Fault | None = None) -> None:
        # TODO: end <= start -> ValueError; default None -> Ok()
        ...

    def fault_for(self, call_no: int, now: float) -> Fault:
        # TODO: первое окно, где start <= now < end; иначе default
        ...


def as_schedule(spec: Schedule | Fault | Sequence[Fault] | None) -> Schedule:
    # TODO: None -> Always(Ok()); Fault -> Always(fault); последовательность Fault (не строка) -> ByCall.sequence;
    #       объект с методом fault_for -> он сам (тот же объект); иначе TypeError
    ...


# ---------------------------------------------------------------- фейковый провайдер


class FakeProvider:
    """Фейковый LLM-провайдер: async generate() и stream(), сценарии отказов по расписанию, журнал вызовов.

    Используется в тестах всего курса 9. Все ожидания — только через ``sleep`` (по умолчанию
    asyncio.sleep), поэтому тесты идут на виртуальном времени ``run_virtual``.
    """

    def __init__(
        self,
        schedule: Schedule | Fault | Sequence[Fault] | None = None,
        *,
        name: str = "fake",
        model: str = "fake-model",
        response: str | Callable[[str], str] = DEFAULT_RESPONSE,
        token_interval_s: float = 0.0,
        clock: ClockFn | None = None,
        sleep: SleepFn = asyncio.sleep,
    ) -> None:
        # TODO: token_interval_s неотрицателен (_check_non_negative); сохранить name и model (публичные атрибуты),
        #       расписание через as_schedule, response, token_interval_s, clock, sleep; пустой журнал (список)
        ...

    # ---- журнал ----
    @property
    def calls(self) -> tuple[CallRecord, ...]:
        # TODO: снимок журнала (кортеж) в порядке вызовов
        ...

    @property
    def call_count(self) -> int:
        # TODO
        ...

    @property
    def in_flight(self) -> int:
        # TODO: сколько вызовов сейчас в состоянии OUTCOME_PENDING
        ...

    def calls_where(self, *, fault: str | None = None, outcome: str | None = None) -> list[CallRecord]:
        # TODO: записи, у которых совпадают все заданные условия (None — условие не задано)
        ...

    def set_schedule(self, schedule: Schedule | Fault | Sequence[Fault] | None) -> None:
        # TODO: заменить расписание (номера вызовов и журнал не сбрасываются)
        ...

    def reset(self) -> None:
        # TODO: очистить журнал (следующий вызов снова получит номер 1)
        ...

    # ---- вызовы ----
    async def generate(self, prompt: str, *, max_tokens: int | None = None) -> Completion:
        # TODO: в начале (до первого await): номер вызова = len(журнал) + 1; запись CallRecord со временем из
        #       clock (clock=None -> asyncio.get_running_loop().time()); сценарий = schedule.fault_for(номер, время);
        #       записать fault.name. Номера выдаются в порядке ВЫЗОВА, а не завершения
        # TODO: текст ответа = response(prompt) для callable, иначе response; токены = split_tokens(текст);
        #       max_tokens меньше числа токенов -> первые max_tokens токенов и finish_reason "length"
        # TODO: Ok — ответ сразу. Delay — await sleep(seconds), затем ответ. Hang — await sleep(HANG_S)
        # TODO: Error — await sleep(after_s) (если > 0), затем ProviderFault(message, status, kind, retry_after_s,
        #       provider=name, call_no, fault="error"); исход OUTCOME_ERROR, status записи = status ошибки
        # TODO: Empty — await sleep(after_s) (если > 0), Completion("", Usage(prompt_tokens, 0), finish "stop"),
        #       исход OUTCOME_EMPTY
        # TODO: StreamCut(after_tokens), если токенов в ответе БОЛЬШЕ after_tokens: сразу ProviderFault с
        #       kind="connection", status=None, partial_text = первые after_tokens токенов, tokens_emitted =
        #       after_tokens (не-стриминговый клиент ответа не получит), исход OUTCOME_CUT; иначе ответ целиком
        # TODO: StreamStall, если токенов больше after_tokens: await sleep(pause_s), затем ответ целиком
        # TODO: успех: Completion(текст, Usage(count_tokens(prompt), число токенов ответа), model, finish_reason,
        #       call_no); исход OUTCOME_OK, tokens_emitted = число токенов ответа
        # TODO: asyncio.CancelledError -> исход OUTCOME_CANCELLED и raise дальше. Любое завершение проставляет
        #       finished_at (время из clock), error = текст ошибки
        ...

    async def stream(self, prompt: str, *, max_tokens: int | None = None) -> AsyncIterator[str]:
        # Асинхронный генератор: номер вызова выдаётся при ПЕРВОМ __anext__ (тело генератора стартует лениво).
        # TODO: журнал, сценарий и токены — как в generate()
        # TODO: Error — как в generate (ошибка до первого токена). Delay — sleep(seconds) до первого токена.
        #       Hang — sleep(HANG_S) до первого токена. Empty — sleep(after_s), ни одного токена, OUTCOME_EMPTY
        # TODO: токены отдаются по одному (yield). Перед каждым токеном, кроме первого, — sleep(token_interval_s),
        #       если он не 0. После каждого отданного токена tokens_emitted в записи увеличивается
        # TODO: StreamStall: перед токеном с индексом after_tokens (с 0) один раз sleep(pause_s)
        # TODO: StreamCut: когда очередь доходит до токена с индексом after_tokens, вместо него ProviderFault
        #       (kind="connection", status=None, fault="stream_cut", partial_text = уже отданный текст,
        #       tokens_emitted = after_tokens), исход OUTCOME_CUT
        # TODO: стрим дочитан -> OUTCOME_OK. CancelledError -> OUTCOME_CANCELLED и raise дальше.
        #       GeneratorExit (клиент вызвал aclose() раньше конца) -> OUTCOME_CLOSED, если вызов ещё pending, и raise
        ...
        yield ""  # noqa: этот yield делает функцию асинхронным генератором; уберите его, когда реализуете
