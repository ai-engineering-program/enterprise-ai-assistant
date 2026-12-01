from __future__ import annotations

import asyncio
import json
import math
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.llm.backend import ChatMessage, GenerationParams, InferenceBackend
from app.reliability.vtime import ClockFn

__all__ = [
    "SSE_MEDIA_TYPE",
    "EVENT_TOKEN",
    "EVENT_DONE",
    "EVENT_ERROR",
    "HEARTBEAT_FRAME",
    "DEFAULT_HEARTBEAT_INTERVAL_S",
    "OUTCOME_COMPLETED",
    "OUTCOME_DISCONNECTED",
    "OUTCOME_CANCELLED",
    "OUTCOME_ERROR",
    "OUTCOMES",
    "format_sse",
    "sse_headers",
    "saved_tokens",
    "StreamReport",
    "GatewayStats",
    "sse_events",
    "make_sse_response",
    "StreamRequest",
    "create_gateway_router",
]

SSE_MEDIA_TYPE = "text/event-stream"

# Типы событий SSE, которые шлёт шлюз.
EVENT_TOKEN = "token"   # {"text": "<фрагмент ответа>"}
EVENT_DONE = "done"     # {"tokens": N, "finish_reason": "stop"}
EVENT_ERROR = "error"   # {"error": "backend_error", "tokens": N}

# Комментарий SSE: клиент (EventSource) его игнорирует, а прокси и балансировщик видят трафик на соединении.
HEARTBEAT_FRAME = ": heartbeat\n\n"

# Пауза без данных, после которой шлём heartbeat. Должна быть заметно меньше idle timeout самого строгого
# звена на пути (у прокси и балансировщиков он нередко около минуты).
DEFAULT_HEARTBEAT_INTERVAL_S = 15.0

# Как закончился поток (StreamReport.outcome).
OUTCOME_COMPLETED = "completed"              # бэкенд дописал ответ, клиент получил done
OUTCOME_DISCONNECTED = "client_disconnected"  # клиент ушёл, шлюз заметил это сам (опрос is_disconnected)
OUTCOME_CANCELLED = "cancelled"              # фреймворк отменил обработчик или закрыл генератор
OUTCOME_ERROR = "backend_error"              # бэкенд упал посреди потока
OUTCOMES = (OUTCOME_COMPLETED, OUTCOME_DISCONNECTED, OUTCOME_CANCELLED, OUTCOME_ERROR)


# ---------------------------------------------------------------- формат и учёт (задание 1)


def format_sse(event: str, data: Mapping[str, object]) -> str:
    # TODO: одно событие SSE: f"event: {event}\ndata: {JSON}\n\n".
    #       JSON — json.dumps(data, ensure_ascii=False, separators=(",", ":")): русский текст не экранируется,
    #       а перевод строки внутри значения json.dumps превращает в \n (иначе событие «развалится» на несколько строк).
    #       event пустой или содержит \n / \r -> ValueError
    ...


def sse_headers() -> dict[str, str]:
    # TODO: НОВЫЙ словарь заголовков против буферизации и кэширования потока (изменение результата не должно
    #       влиять на следующий вызов):
    #         "Cache-Control": "no-cache, no-transform"   (no-transform: не сжимать и не перепаковывать поток)
    #         "X-Accel-Buffering": "no"                   (nginx: не буферизовать именно этот ответ)
    ...


def saved_tokens(planned: int | None, generated: int, outcome: str) -> int:
    # TODO: сколько токенов не сгенерировано благодаря отмене.
    #       outcome не из OUTCOMES, generated < 0 или planned < 0 (если задан) -> ValueError.
    #       Экономия есть только у OUTCOME_DISCONNECTED и OUTCOME_CANCELLED и только если planned известен:
    #       max(0, planned - generated). Во всех остальных случаях — 0
    ...


@dataclass(frozen=True)
class StreamReport:
    outcome: str
    tokens_generated: int          # непустые delta, полученные от бэкенда
    tokens_planned: int | None     # сколько токенов ждали (expected_tokens или params.max_tokens)
    heartbeats: int = 0            # сколько heartbeat-кадров отправлено
    ttft_s: float | None = None    # время до первого токена; None — токенов не было
    duration_s: float = 0.0
    error: str | None = None       # имя класса исключения при OUTCOME_ERROR

    @property
    def tokens_saved(self) -> int:
        # TODO: saved_tokens(self.tokens_planned, self.tokens_generated, self.outcome)
        ...


class GatewayStats:
    def __init__(self) -> None:
        # TODO: счётчики: число потоков, по исходам, сумма tokens_generated, сумма tokens_saved, сумма heartbeats
        ...

    def record(self, report: StreamReport) -> None:
        # TODO: учесть отчёт одного потока
        ...

    @property
    def streams(self) -> int:
        # TODO: сколько потоков учтено
        ...

    @property
    def tokens_generated(self) -> int:
        # TODO: сумма tokens_generated по всем отчётам
        ...

    @property
    def tokens_saved(self) -> int:
        # TODO: сумма tokens_saved по всем отчётам
        ...

    @property
    def heartbeats(self) -> int:
        # TODO: сумма heartbeats по всем отчётам
        ...

    def count(self, outcome: str) -> int:
        # TODO: сколько потоков закончилось этим исходом; неизвестный исход -> ValueError
        ...

    @property
    def saved_share(self) -> float:
        # TODO: tokens_saved / (tokens_generated + tokens_saved) — какую долю работы GPU сняла отмена;
        #       пока знаменатель 0 — 0.0
        ...


# ---------------------------------------------------------------- поток событий (задание 2)


async def sse_events(
    backend: InferenceBackend,
    prompt: str | Sequence[ChatMessage],
    *,
    params: GenerationParams | None = None,
    is_disconnected: Callable[[], Awaitable[bool]] | None = None,
    heartbeat_interval_s: float = DEFAULT_HEARTBEAT_INTERVAL_S,
    expected_tokens: int | None = None,
    on_finish: Callable[[StreamReport], None] | None = None,
    clock: ClockFn | None = None,
) -> AsyncIterator[str]:
    # TODO: проверки (ValueError при первом обращении к генератору): heartbeat_interval_s — конечное число > 0
    #       (не bool); expected_tokens, если задан, >= 0.
    # TODO: planned = expected_tokens, а если он не задан — params.max_tokens (если params есть); иначе None.
    #       clock по умолчанию — asyncio.get_running_loop().time; started = clock().
    # TODO: iterator = backend.stream(prompt, params=params).__aiter__(); pending — задача на следующий кусок:
    #       asyncio.ensure_future(iterator.__anext__()). Ждать её нужно через asyncio.wait({pending}, timeout=интервал),
    #       а НЕ через wait_for: по таймауту задачу нельзя отменять, ведь мы просто ждём дальше.
    # TODO: цикл:
    #         1) перед каждым ожиданием: is_disconnected задан и вернул True -> OUTCOME_DISCONNECTED, выйти из цикла;
    #         2) если pending нет — создать; ждать с timeout=heartbeat_interval_s;
    #         3) задача не завершилась (тишина) -> снова проверить is_disconnected (True -> OUTCOME_DISCONNECTED),
    #            иначе yield HEARTBEAT_FRAME, heartbeats += 1, ждать ту же pending дальше;
    #         4) StopAsyncIteration -> поток кончился: OUTCOME_COMPLETED, yield done-событие, выйти;
    #            любое другое Exception -> OUTCOME_ERROR, yield error-событие
    #            {"error": "backend_error", "tokens": N} (текст исключения клиенту не отдаём), запомнить имя класса;
    #         5) кусок с непустой delta: tokens += 1, первый — зафиксировать ttft_s, yield token-событие {"text": delta};
    #            кусок с finish_reason — запомнить его; кусок без delta (например, только usage) событий не даёт.
    #            После куска с finish_reason НЕ ждать StopAsyncIteration: сразу OUTCOME_COMPLETED и done-событие
    #            {"tokens": N, "finish_reason": причина} (по умолчанию "stop").
    # TODO: ВАЖНО — отмена снаружи. asyncio.CancelledError (обработчик отменён) и GeneratorExit (потребитель закрыл
    #       генератор через aclose) -> исход OUTCOME_CANCELLED, и исключение пробрасывается дальше.
    # TODO: finally (выполняется при любом выходе): если pending не завершена — отменить и дождаться
    #       (asyncio.gather(pending, return_exceptions=True)); затем await iterator.aclose(), если он есть
    #       (ошибки закрытия глушить): именно закрытие потока бэкенда приводит к abort на GPU.
    #       Собрать StreamReport (duration_s = clock() - started) и вызвать on_finish ровно один раз;
    #       исключение из on_finish глушить (учёт не должен ломать ответ клиенту).
    raise NotImplementedError
    yield ""  # noqa: unreachable — делает функцию асинхронным генератором


def make_sse_response(events: AsyncIterator[str]) -> StreamingResponse:
    # TODO: StreamingResponse(events, media_type=SSE_MEDIA_TYPE, headers=sse_headers())
    ...


class StreamRequest(BaseModel):
    prompt: str = Field(min_length=1)
    max_tokens: int | None = Field(default=None, gt=0)


def create_gateway_router(
    backend: InferenceBackend,
    *,
    stats: GatewayStats | None = None,
    heartbeat_interval_s: float = DEFAULT_HEARTBEAT_INTERVAL_S,
    expected_tokens: int | None = None,
) -> APIRouter:
    router = APIRouter()

    @router.post("/stream")
    async def stream(body: StreamRequest, request: Request) -> StreamingResponse:
        # TODO: params = GenerationParams(max_tokens=body.max_tokens)
        # TODO: events = sse_events(backend, body.prompt, params=params, is_disconnected=request.is_disconnected,
        #       heartbeat_interval_s=..., expected_tokens=..., on_finish=stats.record, если stats передан)
        # TODO: вернуть make_sse_response(events)
        ...

    return router
