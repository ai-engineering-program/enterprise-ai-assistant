from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Protocol, Union, runtime_checkable

import httpx

from app.reliability.deadline import outbound_headers, stage_budget
from app.routing.fallback import (
    KIND_CONNECTION,
    KIND_CONTENT_POLICY,
    KIND_CONTEXT_LENGTH,
    KIND_TIMEOUT,
    ProviderError,
)

__all__ = [
    "HEALTH_OK",
    "HEALTH_DEGRADED",
    "HEALTH_DOWN",
    "HEALTH_STATES",
    "DEFAULT_TIMEOUT_S",
    "DEFAULT_HEALTH_TIMEOUT_S",
    "STREAM_DONE",
    "ChatMessage",
    "Prompt",
    "GenerationParams",
    "Usage",
    "Completion",
    "StreamChunk",
    "ModelInfo",
    "HealthStatus",
    "BackendError",
    "BackendTimeoutError",
    "BackendConnectionError",
    "BackendProtocolError",
    "InferenceBackend",
    "OpenAICompatBackend",
    "as_messages",
    "parse_retry_after",
    "map_http_error",
    "collect_stream",
]

HEALTH_OK = "ok"
HEALTH_DEGRADED = "degraded"
HEALTH_DOWN = "down"
HEALTH_STATES = (HEALTH_OK, HEALTH_DEGRADED, HEALTH_DOWN)

DEFAULT_TIMEOUT_S = 30.0
DEFAULT_HEALTH_TIMEOUT_S = 2.0

STREAM_DONE = object()  # «поток закончился штатно» (data: [DONE]) — результат decode_stream_line

_ERROR_BODY_LIMIT = 200
_CONTEXT_RE = re.compile(
    r"context[ _-]?(length|window)|maximum context|too many tokens|context_length_exceeded", re.IGNORECASE
)
_POLICY_CODES = {"content_policy_violation", "content_filter", "content_policy"}
_VALID_ROLES = ("system", "user", "assistant", "tool")


# ---------------------------------------------------------------- типы


@dataclass(frozen=True)
class ChatMessage:
    role: str
    content: str

    def __post_init__(self) -> None:
        # TODO: роль не из _VALID_ROLES -> ValueError; content не строка -> TypeError
        ...

    def to_dict(self) -> dict[str, str]:
        # TODO: {"role": ..., "content": ...}
        ...


Prompt = Union[str, Sequence[ChatMessage]]


def as_messages(prompt: str | Sequence[ChatMessage]) -> tuple[ChatMessage, ...]:
    # TODO: строка -> (ChatMessage("user", prompt),); пустая или из одних пробелов -> ValueError
    # TODO: последовательность -> tuple; пустая -> ValueError; элемент не ChatMessage -> TypeError
    ...


@dataclass(frozen=True)
class GenerationParams:
    max_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    stop: tuple[str, ...] = ()
    seed: int | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # TODO: max_tokens задан и (bool или <= 0) -> ValueError; temperature < 0 -> ValueError
        # TODO: stop — строка -> TypeError (иначе она превратится в кортеж символов)
        # TODO: через object.__setattr__: stop -> tuple, extra -> MappingProxyType(копия словаря)
        ...

    def to_fields(self) -> dict[str, Any]:
        # TODO: словарь только из заданных полей (None пропускаем, но temperature=0.0 — значение!),
        #       stop — список и только если непустой; в конце добавить поля из extra
        ...


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        # TODO: сумма
        ...


@dataclass(frozen=True)
class Completion:
    text: str
    usage: Usage = field(default_factory=Usage)
    model: str = ""
    finish_reason: str = "stop"
    backend: str = ""
    latency_s: float = 0.0

    @property
    def truncated(self) -> bool:
        # TODO: ответ оборван по длине (finish_reason == "length")
        ...


@dataclass(frozen=True)
class StreamChunk:
    delta: str = ""
    finish_reason: str | None = None
    usage: Usage | None = None


@dataclass(frozen=True)
class ModelInfo:
    name: str
    backend: str = ""
    context_tokens: int | None = None
    max_output_tokens: int | None = None
    supports_streaming: bool = True
    supports_json_schema: bool = False
    local: bool = True
    quantization: str | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # TODO: пустое имя -> ValueError; context_tokens / max_output_tokens заданы и (bool или <= 0) -> ValueError
        # TODO: extra -> MappingProxyType(копия)
        ...

    def max_prompt_tokens(self, max_tokens: int = 0) -> int | None:
        # TODO: контекст неизвестен -> None; иначе max(0, context_tokens - max(0, max_tokens))
        ...

    def fits(self, prompt_tokens: int, max_tokens: int = 0) -> bool:
        # TODO: контекст неизвестен -> True; иначе prompt_tokens <= max_prompt_tokens(max_tokens)
        ...


@dataclass(frozen=True)
class HealthStatus:
    state: str
    latency_s: float | None = None
    detail: str = ""
    model_loaded: bool | None = None

    def __post_init__(self) -> None:
        # TODO: state не из HEALTH_STATES -> ValueError
        ...

    @property
    def ready(self) -> bool:
        # TODO: state == HEALTH_OK и model_loaded не равно False (None — «не знаем», не мешает)
        ...


# ---------------------------------------------------------------- ошибки


class BackendError(ProviderError):
    def __init__(
        self,
        message: str = "",
        *,
        status: int | None = None,
        kind: str | None = None,
        retry_after_s: float | None = None,
        backend: str = "",
        partial_text: str = "",
        tokens_emitted: int = 0,
    ) -> None:
        # TODO: пустое сообщение -> "HTTP <status>" (если status задан), иначе kind, иначе "backend error"
        # TODO: вызвать super().__init__(message, status=..., kind=..., retry_after_s=...)
        # TODO: выставить self.args = (message,): str(exc) не должен зависеть от реализации ProviderError
        # TODO: сохранить в атрибуты status, kind, retry_after_s (сами, не полагаясь на базовый класс),
        #       backend, partial_text, tokens_emitted
        ...


class BackendTimeoutError(BackendError):
    def __init__(
        self,
        message: str = "",
        *,
        backend: str = "",
        budget_s: float | None = None,
        deadline_limited: bool = False,
        partial_text: str = "",
        tokens_emitted: int = 0,
    ) -> None:
        # TODO: super().__init__ с kind=KIND_TIMEOUT, status=None; сообщение по умолчанию — любой понятный текст
        # TODO: сохранить budget_s и deadline_limited
        ...


class BackendConnectionError(BackendError):
    def __init__(
        self,
        message: str = "",
        *,
        backend: str = "",
        partial_text: str = "",
        tokens_emitted: int = 0,
    ) -> None:
        # TODO: super().__init__ с kind=KIND_CONNECTION, status=None
        ...


class BackendProtocolError(BackendError):
    def __init__(self, message: str = "", *, backend: str = "") -> None:
        # TODO: сервер ответил 200, но тело не по контракту -> status=502, kind=None
        ...


def parse_retry_after(value: str | None) -> float | None:
    # TODO: число секунд из заголовка Retry-After; None, пустую строку, не число, NaN, бесконечность,
    #       отрицательное значение и HTTP-дату -> None. "0" -> 0.0
    ...


def _error_fields(body: str) -> tuple[str, str, str]:
    # TODO: (message, code, type) из тела ошибки. Форматы: {"error": {"message", "code", "type"}},
    #       {"detail": "текст"}, {"error": "текст"}; не JSON -> (усечённый до _ERROR_BODY_LIMIT текст, "", "")
    ...


def map_http_error(
    status: int,
    body: str = "",
    headers: Mapping[str, str] | None = None,
    *,
    backend: str = "",
) -> BackendError:
    # TODO: имена заголовков регистронезависимо; retry_after_s — только для статусов 429 и 503
    # TODO: kind только для статусов 400, 413, 422: code из _POLICY_CODES -> KIND_CONTENT_POLICY;
    #       code == "context_length_exceeded" или _CONTEXT_RE находит совпадение в message -> KIND_CONTEXT_LENGTH
    # TODO: текст "HTTP <status>: <message>" (без message — "HTTP <status>"), status всегда сохраняется
    ...


# ---------------------------------------------------------------- протокол


@runtime_checkable
class InferenceBackend(Protocol):
    name: str

    async def generate(self, prompt: str | Sequence[ChatMessage], *, params: GenerationParams | None = None) -> Completion:
        ...

    def stream(
        self, prompt: str | Sequence[ChatMessage], *, params: GenerationParams | None = None
    ) -> AsyncIterator[StreamChunk]:
        ...

    async def health(self) -> HealthStatus:
        ...

    async def describe(self) -> ModelInfo:
        ...

    async def aclose(self) -> None:
        ...


async def collect_stream(chunks: AsyncIterator[StreamChunk], *, model: str = "", backend: str = "") -> Completion:
    # TODO: склеить delta; finish_reason — последний непустой (по умолчанию "stop"); usage — последний не None
    ...


# ---------------------------------------------------------------- клиент


def _usage_from(raw: Any) -> Usage | None:
    # TODO: не словарь -> None; иначе Usage из prompt_tokens / completion_tokens (None считать нулём)
    ...


class OpenAICompatBackend:
    kind = "openai_compat"
    chat_path = "/v1/chat/completions"
    models_path = "/v1/models"
    health_path = "/v1/models"
    include_stream_usage = True
    require_stream_terminator = True
    context_keys = ("max_model_len", "context_length", "context_window", "n_ctx")

    def __init__(
        self,
        model: str,
        *,
        base_url: str = "http://localhost:8000",
        client: httpx.AsyncClient | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        api_key: str | None = None,
        name: str | None = None,
        default_timeout_s: float = DEFAULT_TIMEOUT_S,
        health_timeout_s: float = DEFAULT_HEALTH_TIMEOUT_S,
        stage_share: float = 1.0,
        reserve_s: float = 0.0,
        context_tokens: int | None = None,
        max_output_tokens: int | None = None,
        payload_defaults: Mapping[str, Any] | None = None,
    ) -> None:
        # TODO: пустое имя модели или нечисловой/неположительный таймаут -> ValueError
        # TODO: сохранить параметры; name по умолчанию f"{self.kind}:{model}"; payload_defaults — копия словаря
        # TODO: клиент: переданный `client` используем как есть и НЕ закрываем (self._owns_client = False);
        #       иначе создаём httpx.AsyncClient(base_url=base_url, transport=transport) и закрываем сами
        # TODO: self._info = None — кэш описания модели для describe()
        ...

    # --- хуки для адаптеров (6.2-6.4 переопределяют именно их) ----------------

    def build_payload(self, messages: Sequence[ChatMessage], params: GenerationParams, *, stream: bool) -> dict[str, Any]:
        # TODO: начать с копии payload_defaults; затем "model", "messages" (to_dict), поля params.to_fields()
        #       (вызов сильнее значений по умолчанию) и "stream"
        # TODO: при stream и include_stream_usage — setdefault("stream_options", {"include_usage": True})
        ...

    def parse_completion(self, data: Mapping[str, Any]) -> Completion:
        # TODO: choices[0].message.content (None -> ""), finish_reason (None -> "stop"), usage через _usage_from,
        #       model из ответа (иначе self.model), backend=self.name
        # TODO: нет choices / пустой список / нет message -> BackendProtocolError (backend=self.name)
        ...

    def decode_stream_line(self, line: str) -> Any:
        # TODO: SSE: без пробелов по краям; строка не начинается с "data:" (пустая, ":" комментарий, "event:") -> None;
        #       "data: [DONE]" -> STREAM_DONE; иначе json.loads(...) -> dict;
        #       битый JSON -> BackendProtocolError
        ...

    def parse_stream_event(self, event: Mapping[str, Any]) -> StreamChunk | None:
        # TODO: delta = choices[0].delta.content, finish_reason = choices[0].finish_reason, usage = event["usage"]
        # TODO: событие без choices, но с usage (include_usage) -> StreamChunk(usage=usage); совсем пустое -> None
        ...

    def parse_model_info(self, data: Mapping[str, Any]) -> ModelInfo:
        # TODO: найти в data["data"] запись с id == self.model; контекст — первое положительное целое по ключам
        #       context_keys, иначе self.context_tokens; max_output_tokens из конструктора; backend=self.name
        ...

    def parse_health(self, data: Mapping[str, Any]) -> tuple[str, bool | None, str]:
        # TODO: модель есть в списке -> (HEALTH_OK, True, ""); иначе (HEALTH_DEGRADED, False, пояснение с именем модели)
        ...

    def map_error(self, status: int, body: str, headers: Mapping[str, str]) -> BackendError:
        # TODO: map_http_error(..., backend=self.name)
        ...

    def extra_headers(self) -> dict[str, str]:
        # TODO: по умолчанию пусто (адаптер добавит свои)
        ...

    # --- общая часть --------------------------------------------------------------

    def _headers(self) -> dict[str, str]:
        # TODO: extra_headers(); Authorization: Bearer <api_key>, если ключ задан; затем outbound_headers() (срок запроса)
        ...

    def _budget(self) -> tuple[float, bool]:
        # TODO: stage_budget(f"llm:{self.name}", share=stage_share, reserve_s=reserve_s, cap_s=default_timeout_s);
        #       None (срока нет) -> (default_timeout_s, False); иначе (budget, budget < default_timeout_s) —
        #       второе значение «вызов ограничен сроком запроса, а не нашим потолком»
        # Нет времени — RequestDeadlineExceeded из stage_budget пропускаем наружу, до HTTP-вызова
        ...

    @staticmethod
    def _clock() -> float:
        # TODO: время цикла: asyncio.get_running_loop().time()
        ...

    def _transport_error(self, exc: Exception, *, partial: str = "", tokens: int = 0) -> BackendError:
        # TODO: httpx.TimeoutException -> BackendTimeoutError; любая другая httpx-ошибка -> BackendConnectionError
        #       (partial_text и tokens_emitted передать)
        ...

    async def generate(
        self, prompt: str | Sequence[ChatMessage], *, params: GenerationParams | None = None
    ) -> Completion:
        # TODO: as_messages -> build_payload(stream=False) -> _budget() -> POST chat_path с headers=_headers()
        #       и timeout=httpx.Timeout(budget); весь вызов под asyncio.timeout(budget)
        #       (таймаут httpx — на каждую фазу, а не на весь вызов)
        # TODO: asyncio.timeout сработал (cm.expired()) -> BackendTimeoutError(budget_s=..., deadline_limited=...);
        #       httpx.HTTPError -> _transport_error; CancelledError не перехватывать
        # TODO: status >= 400 -> raise map_error(...); тело не JSON -> BackendProtocolError;
        #       иначе parse_completion и latency_s по часам цикла
        ...

    async def stream(
        self, prompt: str | Sequence[ChatMessage], *, params: GenerationParams | None = None
    ) -> AsyncIterator[StreamChunk]:
        # TODO: тот же бюджет, но ОДИН срок на весь поток: end = _clock() + budget
        # TODO: открыть ответ (client.build_request + client.send(stream=True)) под asyncio.timeout(budget);
        #       status >= 400 -> прочитать тело, raise map_error
        # TODO: читать response.aiter_lines(); каждый __anext__ — под asyncio.timeout(остаток до end).
        #       НЕ держите asyncio.timeout открытым через yield
        # TODO: decode_stream_line -> None пропустить, STREAM_DONE завершает, иначе parse_stream_event -> yield
        #       Копить parts (текст) и tokens (число непустых delta); finish_reason не None тоже завершает поток
        # TODO: срок вышел -> BackendTimeoutError с partial_text и tokens_emitted; httpx.HTTPError -> _transport_error
        #       с partial; поток кончился без [DONE] и без finish_reason при require_stream_terminator ->
        #       BackendConnectionError (обрыв) с partial
        # TODO: response.aclose() в finally (в том числе при досрочном выходе потребителя)
        ...

    async def health(self) -> HealthStatus:
        # TODO: GET health_path под asyncio.timeout(health_timeout_s), БЕЗ срока запроса (фоновая проверка:
        #       без outbound_headers и без stage_budget); метод НИКОГДА не бросает исключений
        # TODO: таймаут -> HEALTH_DOWN; httpx.HTTPError -> HEALTH_DOWN с текстом; status >= 400 -> HEALTH_DOWN "HTTP <код>"
        # TODO: иначе parse_health(json или {}) -> HealthStatus(state, latency_s, detail, model_loaded)
        ...

    async def describe(self, *, refresh: bool = False) -> ModelInfo:
        # TODO: кэш self._info (пока не refresh); GET models_path с бюджетом как в generate;
        #       ошибки — те же BackendError, а результат при ошибке не кэшируется
        ...

    async def aclose(self) -> None:
        # TODO: закрыть клиент только если он создан внутри (self._owns_client)
        ...

    async def __aenter__(self) -> "OpenAICompatBackend":
        # TODO: вернуть self
        ...

    async def __aexit__(self, *exc_info: object) -> None:
        # TODO: await self.aclose()
        ...
