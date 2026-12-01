from __future__ import annotations

import asyncio
import dataclasses
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import httpx

from app.llm.backend import (
    HEALTH_DEGRADED,
    HEALTH_DOWN,
    HEALTH_OK,
    BackendError,
    BackendProtocolError,
    ChatMessage,
    Completion,
    GenerationParams,
    HealthStatus,
    ModelInfo,
    OpenAICompatBackend,
)
from app.routing.fallback import KIND_CONTEXT_LENGTH

__all__ = [
    "HEALTH_PATH",
    "StructuredResult",
    "LlamaCppBackend",
    "slot_context_tokens",
    "json_schema_response_format",
    "with_json_schema",
]

HEALTH_PATH = "/health"


@dataclass(frozen=True)
class StructuredResult:
    completion: Completion
    data: Any


def slot_context_tokens(n_ctx: int, n_parallel: int = 1) -> int:
    # TODO: n_ctx и n_parallel — целые >= 1 (bool не годится), иначе ValueError
    # TODO: n_ctx < n_parallel -> ValueError (на слот не остаётся ни одного токена)
    # TODO: контекст llama-server делится между слотами: n_ctx // n_parallel
    ...


def json_schema_response_format(schema: Mapping[str, Any], *, name: str = "response", strict: bool = True) -> dict[str, Any]:
    # TODO: пустая схема или пустое имя -> ValueError
    # TODO: {"type": "json_schema", "json_schema": {"name": name, "strict": strict, "schema": dict(schema)}}
    ...


def with_json_schema(params: GenerationParams, schema: Mapping[str, Any], *, name: str = "response") -> GenerationParams:
    # TODO: "response_format" уже есть в params.extra -> ValueError (молча перезаписывать нельзя)
    # TODO: НОВЫЕ параметры (dataclasses.replace) с extra + {"response_format": json_schema_response_format(...)};
    #       остальные поля (max_tokens, temperature=0.0, stop...) сохраняются, params не мутируется
    ...


class LlamaCppBackend(OpenAICompatBackend):
    # TODO: атрибуты класса адаптера:
    #       kind = "llamacpp"; health_path = HEALTH_PATH;
    #       include_stream_usage = False (не отправлять stream_options);
    #       context_keys = () — размер контекста берётся из флагов запуска, а не из ответа /v1/models

    def __init__(
        self,
        model: str,
        *,
        n_ctx: int | None = None,
        n_parallel: int = 1,
        quantization: str | None = None,
        **kwargs: Any,
    ) -> None:
        # TODO: n_ctx задан: вместе с явным context_tokens в kwargs -> ValueError;
        #       иначе kwargs["context_tokens"] = slot_context_tokens(n_ctx, n_parallel)
        # TODO: n_ctx не задан, а n_parallel не целое >= 1 -> ValueError
        # TODO: super().__init__(model, **kwargs); сохранить n_ctx, n_parallel, quantization
        ...

    def parse_model_info(self, data: Mapping[str, Any]) -> ModelInfo:
        # TODO: запись модели: id == self.model; если не нашли и в списке ровно одна запись — берём её
        #       (llama-server обслуживает одну модель, id может быть путём к файлу)
        # TODO: из entry["meta"] в extra положить целые n_ctx_train, n_params, size (если есть)
        # TODO: ModelInfo(name=self.model, backend=self.name, context_tokens=self.context_tokens (контекст СЛОТА, а НЕ
        #       n_ctx_train), max_output_tokens=self.max_output_tokens, supports_json_schema=True, local=True,
        #       quantization=self.quantization, extra=...)
        ...

    def map_error(self, status: int, body: str, headers: Mapping[str, str]) -> BackendError:
        # TODO: начать с super().map_error(...)
        # TODO: статус 400/413/422 и kind ещё не определён: тело — JSON с error.type == "exceed_context_size_error"
        #       или текст (в JSON-ошибке error.message, иначе всё тело) содержит "context size" без учёта регистра ->
        #       вернуть BackendError с тем же текстом, status, retry_after_s, backend и kind=KIND_CONTEXT_LENGTH
        # TODO: тело не JSON не должно ломать разбор
        ...

    async def health(self) -> HealthStatus:
        # TODO: GET health_path под asyncio.timeout(health_timeout_s), без срока запроса; заголовки: extra_headers()
        #       и Authorization: Bearer при заданном api_key; метод НИКОГДА не бросает исключений
        # TODO: таймаут -> HEALTH_DOWN; httpx.HTTPError -> HEALTH_DOWN с текстом ошибки
        # TODO: 503 (модель загружается) -> HEALTH_DEGRADED, model_loaded=False, detail из error.message (если есть)
        # TODO: другой статус >= 400 -> HEALTH_DOWN "HTTP <код>"
        # TODO: 200: тело не JSON-словарь или без "status" -> HEALTH_DOWN; status == "ok" -> HEALTH_OK и model_loaded=True;
        #       иначе HEALTH_DEGRADED, detail = значение status, model_loaded=None
        # TODO: latency_s — по часам цикла (self._clock())
        ...

    async def generate_structured(
        self,
        prompt: str | Sequence[ChatMessage],
        schema: Mapping[str, Any],
        *,
        params: GenerationParams | None = None,
        name: str = "response",
    ) -> StructuredResult:
        # TODO: with_json_schema(params или GenerationParams(), schema, name=name) ДО обращения к сети, затем generate
        # TODO: ответ обрезан (completion.truncated) -> BackendProtocolError с текстом про max_tokens
        # TODO: текст не JSON -> BackendProtocolError; иначе StructuredResult(completion, data)
        ...
