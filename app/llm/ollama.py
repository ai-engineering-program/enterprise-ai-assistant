from __future__ import annotations

import asyncio
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import httpx

from app.llm.backend import (
    HEALTH_DEGRADED,
    HEALTH_OK,
    BackendError,
    BackendProtocolError,
    BackendTimeoutError,
    ChatMessage,
    Completion,
    GenerationParams,
    ModelInfo,
    OpenAICompatBackend,
    StreamChunk,
    Usage,
    map_http_error,
)
from app.reliability.deadline import stage_budget
from app.routing.fallback import KIND_CONTEXT_LENGTH

__all__ = [
    "DEFAULT_NUM_CTX",
    "DEFAULT_KEEP_ALIVE",
    "DEFAULT_COLD_START_S",
    "DEFAULT_CHARS_PER_TOKEN",
    "MESSAGE_OVERHEAD_TOKENS",
    "REPLY_PRIMING_TOKENS",
    "DEFAULT_SAFETY_MARGIN",
    "DEFAULT_REPLY_RESERVE",
    "COLD_LOAD_THRESHOLD_S",
    "ContextCheck",
    "PromptTooLongError",
    "WarmupResult",
    "OllamaBackend",
    "estimate_tokens",
    "estimate_messages_tokens",
    "check_context",
    "truncation_suspected",
    "parse_keep_alive",
    "normalize_model_name",
    "same_model",
    "kv_reserved_bytes",
]

DEFAULT_NUM_CTX = 4096
DEFAULT_KEEP_ALIVE = "5m"
DEFAULT_COLD_START_S = 30.0
DEFAULT_CHARS_PER_TOKEN = 2.5
MESSAGE_OVERHEAD_TOKENS = 4
REPLY_PRIMING_TOKENS = 3
DEFAULT_SAFETY_MARGIN = 0.15
DEFAULT_REPLY_RESERVE = 256
COLD_LOAD_THRESHOLD_S = 1.0

_TOP_LEVEL_KEYS = ("keep_alive", "format")
_DURATION = re.compile(r"(?:\d+(?:\.\d+)?(?:ns|us|µs|ms|s|m|h))+")
_DURATION_PART = re.compile(r"(\d+(?:\.\d+)?)(ns|us|µs|ms|s|m|h)")
_UNIT_SECONDS = {"ns": 1e-9, "us": 1e-6, "µs": 1e-6, "ms": 1e-3, "s": 1.0, "m": 60.0, "h": 3600.0}


# ---------------------------------------------------------------- оценка токенов и контекст


def estimate_tokens(text: str, chars_per_token: float = DEFAULT_CHARS_PER_TOKEN) -> int:
    # TODO: chars_per_token <= 0 -> ValueError; пустой текст -> 0; иначе ceil(len(text) / chars_per_token)
    ...


def estimate_messages_tokens(
    messages: Sequence[ChatMessage],
    chars_per_token: float = DEFAULT_CHARS_PER_TOKEN,
    per_message_tokens: int = MESSAGE_OVERHEAD_TOKENS,
) -> int:
    # TODO: REPLY_PRIMING_TOKENS + для каждого сообщения (estimate_tokens(content) + per_message_tokens)
    ...


@dataclass(frozen=True)
class ContextCheck:
    estimated_tokens: int  # оценка с запасом на погрешность
    raw_estimate: int  # оценка без запаса
    reserved_output: int
    num_ctx: int

    @property
    def limit(self) -> int:
        return max(0, self.num_ctx - self.reserved_output)

    @property
    def fits(self) -> bool:
        return self.estimated_tokens <= self.limit

    @property
    def overflow(self) -> int:
        return max(0, self.estimated_tokens - self.limit)


def check_context(
    messages: Sequence[ChatMessage],
    *,
    num_ctx: int,
    max_tokens: int | None = None,
    chars_per_token: float = DEFAULT_CHARS_PER_TOKEN,
    safety_margin: float = DEFAULT_SAFETY_MARGIN,
    reply_reserve: int = DEFAULT_REPLY_RESERVE,
) -> ContextCheck:
    # TODO: num_ctx <= 0 или safety_margin < 0 -> ValueError
    # TODO: raw = estimate_messages_tokens(...); estimated = ceil(raw * (1 + safety_margin))
    #       осторожно с float: 100 * 1.1 == 110.00000000000001, и наивный ceil даст 111 (округлите перед ceil)
    # TODO: reserved = max_tokens, если он задан, иначе reply_reserve
    # TODO: вернуть ContextCheck(estimated, raw, reserved, num_ctx)
    ...


class PromptTooLongError(BackendError):
    def __init__(self, check: ContextCheck, *, backend: str = "") -> None:
        super().__init__(
            f"промпт (оценка ~{check.estimated_tokens} ток.) не помещается в num_ctx={check.num_ctx}: "
            f"на промпт доступно {check.limit} ток., превышение {check.overflow}",
            kind=KIND_CONTEXT_LENGTH,
            backend=backend,
        )
        self.check = check


def truncation_suspected(usage: Usage, num_ctx: int, *, tolerance: float = 0.02) -> bool:
    # TODO: num_ctx <= 0 -> False; иначе usage.prompt_tokens >= num_ctx * (1 - tolerance)
    ...


# ---------------------------------------------------------------- keep_alive, имена, память


def parse_keep_alive(value: str | int | float) -> float:
    # TODO: bool -> TypeError; не число и не строка -> TypeError
    # TODO: число: nan/inf -> ValueError, отрицательное -> math.inf, иначе float(value)
    # TODO: строка: необязательный минус; затем либо число секунд ("45"), либо длительность из
    #       составных частей "1h30m", "500ms" (единицы ns, us, µs, ms, s, m, h; _DURATION, _UNIT_SECONDS);
    #       иначе ValueError. Отрицательное ненулевое значение -> math.inf
    ...


def normalize_model_name(name: str) -> str:
    # TODO: убрать пробелы по краям; если в имени нет ":", дописать ":latest"
    ...


def same_model(a: str | None, b: str | None) -> bool:
    # TODO: пустое или None -> False; иначе сравнить normalize_model_name(a) и normalize_model_name(b)
    ...


def kv_reserved_bytes(num_ctx: int, num_parallel: int, kv_bytes_per_token: int) -> int:
    # TODO: любой аргумент <= 0 -> ValueError
    # TODO: Ollama резервирует контекст под каждый параллельный слот: num_ctx * num_parallel * kv_bytes_per_token
    ...


def _finish_reason(raw: Any) -> str:
    return "length" if raw == "length" else "stop"


def _usage_of(data: Mapping[str, Any]) -> Usage:
    return Usage(int(data.get("prompt_eval_count") or 0), int(data.get("eval_count") or 0))


# ---------------------------------------------------------------- адаптер


@dataclass(frozen=True)
class WarmupResult:
    loaded: bool
    already_warm: bool
    elapsed_s: float
    load_s: float | None
    keep_alive: str | int | float


class OllamaBackend(OpenAICompatBackend):
    kind = "ollama"
    chat_path = "/api/chat"
    models_path = "/api/tags"
    health_path = "/api/ps"
    include_stream_usage = False
    require_stream_terminator = True
    context_keys = ()

    def __init__(
        self,
        model: str,
        *,
        base_url: str = "http://localhost:11434",
        num_ctx: int = DEFAULT_NUM_CTX,
        keep_alive: str | int | float = DEFAULT_KEEP_ALIVE,
        cold_start_s: float = DEFAULT_COLD_START_S,
        enforce_context: bool = True,
        chars_per_token: float = DEFAULT_CHARS_PER_TOKEN,
        safety_margin: float = DEFAULT_SAFETY_MARGIN,
        reply_reserve: int = DEFAULT_REPLY_RESERVE,
        require_gpu: bool = False,
        **kwargs: Any,
    ) -> None:
        if isinstance(num_ctx, bool) or num_ctx <= 0:
            raise ValueError("num_ctx должно быть положительным")
        if cold_start_s < 0:
            raise ValueError("cold_start_s не может быть отрицательным")
        super().__init__(model, base_url=base_url, context_tokens=num_ctx, **kwargs)
        self.num_ctx = num_ctx
        self.keep_alive = keep_alive
        self.keep_alive_s = parse_keep_alive(keep_alive)
        self.cold_start_s = cold_start_s
        self.enforce_context = enforce_context
        self.chars_per_token = chars_per_token
        self.safety_margin = safety_margin
        self.reply_reserve = reply_reserve
        self.require_gpu = require_gpu
        self._warm_until = -math.inf
        self.last_load_s: float | None = None
        self.cold_starts = 0

    # --- состояние «модель в памяти»: оценка клиента, а не факт сервера (готово) ---

    def is_cold(self) -> bool:
        return self._clock() >= self._warm_until

    def _mark_warm(self, keep_alive_s: float | None = None) -> None:
        self._warm_until = self._clock() + (self.keep_alive_s if keep_alive_s is None else keep_alive_s)

    def _observe(self, data: Mapping[str, Any], keep_alive_s: float | None = None) -> None:
        load_ns = data.get("load_duration")
        if isinstance(load_ns, (int, float)) and not isinstance(load_ns, bool):
            self.last_load_s = load_ns / 1e9
            if self.last_load_s >= COLD_LOAD_THRESHOLD_S:
                self.cold_starts += 1
        self._mark_warm(keep_alive_s)

    # --- упражнение 1: формат запроса и ответа ----------------------------

    def build_payload(self, messages: Sequence[ChatMessage], params: GenerationParams, *, stream: bool) -> dict[str, Any]:
        # TODO: "num_ctx" в params.extra -> ValueError (контекст задаётся только в конструкторе)
        # TODO: если self.enforce_context: check_context(...) с параметрами адаптера; не помещается ->
        #       raise PromptTooLongError(check, backend=self.name) (до любого сетевого вызова)
        # TODO: из extra вынуть top-level ключи _TOP_LEVEL_KEYS (keep_alive, format); keep_alive по умолчанию
        #       self.keep_alive, и проверить его через parse_keep_alive
        # TODO: options = {"num_ctx": self.num_ctx} + num_predict (из max_tokens), temperature, top_p, seed,
        #       stop (списком) — только заданные; оставшийся extra добавить в options
        # TODO: payload = копия self.payload_defaults; его "options" слить с нашими (наши важнее);
        #       затем model, messages (to_dict), stream, options, keep_alive и top-level ключи
        ...

    def parse_completion(self, data: Mapping[str, Any]) -> Completion:
        # TODO: нет message или в нём нет "content" -> BackendProtocolError
        # TODO: вызвать self._observe(data) (load_duration и «модель тёплая»)
        # TODO: Completion(text=content или "", usage=_usage_of(data), model=data["model"] или self.model,
        #       finish_reason=_finish_reason(data.get("done_reason")), backend=self.name)
        ...

    def decode_stream_line(self, line: str) -> Any:
        # TODO: пустая строка -> None; json.loads, ошибка или не dict -> BackendProtocolError
        # TODO: событие с ключом "error" -> BackendError(f"Ollama: {текст до 200 символов}", status=500, backend=self.name)
        # TODO: иначе вернуть dict (строку с done=true НЕ превращайте в STREAM_DONE: в ней итоговые счётчики)
        ...

    def parse_stream_event(self, event: Mapping[str, Any]) -> StreamChunk | None:
        # TODO: content = message.content; для события done=true: self._observe(event) и
        #       StreamChunk(content, _finish_reason(done_reason), _usage_of(event))
        # TODO: для остальных: пустой content -> None, иначе StreamChunk(content)
        ...

    def map_error(self, status: int, body: str, headers: Mapping[str, str]) -> BackendError:
        # TODO: error = map_http_error(status, body, headers, backend=self.name)
        # TODO: для 404 вернуть BackendError(f"{error} (модель не скачана? выполните: ollama pull {self.model})",
        #       status=404, backend=self.name); остальное вернуть как есть
        ...

    # --- упражнение 2: холодный старт и прогрев ---------------------------

    def _budget(self) -> tuple[float, bool]:
        # TODO: cap = default_timeout_s + (cold_start_s, если self.is_cold(), иначе 0)
        # TODO: budget = stage_budget(f"llm:{self.name}", share=self.stage_share, reserve_s=self.reserve_s, cap_s=cap)
        #       None (срока запроса нет) -> (cap, False); иначе (budget, budget < cap)
        return super()._budget()

    async def warm_up(self, *, keep_alive: str | int | float | None = None) -> WarmupResult:
        # TODO: keep_alive по умолчанию self.keep_alive; проверить parse_keep_alive до сети; was_cold = self.is_cold()
        # TODO: POST chat_path с телом {"model", "messages": [], "stream": False, "keep_alive", "options": {"num_ctx"}}
        # TODO: бюджет — self._budget(); asyncio.timeout(budget) + httpx.Timeout(budget); сработал внешний таймер ->
        #       BackendTimeoutError(budget_s=..., deadline_limited=...); httpx.HTTPError -> self._transport_error(exc)
        # TODO: статус >= 400 -> self.map_error(...); тело не JSON-объект -> BackendProtocolError
        # TODO: self._observe(data, keep_alive_s) и WarmupResult(loaded=True, already_warm=not was_cold,
        #       elapsed_s=..., load_s=self.last_load_s, keep_alive=...)
        ...

    # --- упражнение 2: health и описание модели ---------------------------

    def parse_health(self, data: Mapping[str, Any]) -> tuple[str, bool | None, str]:
        # TODO: data — ответ /api/ps: {"models": [{"name", "model", "size", "size_vram", ...}]}
        # TODO: наша модель в списке (same_model по "model" или "name"): self._mark_warm(); если self.require_gpu
        #       и size > 0, а size_vram < size -> (HEALTH_DEGRADED, True, "в VRAM N% модели, остальное на CPU ...")
        #       иначе (HEALTH_OK, True, "")
        # TODO: нашей модели нет: self._warm_until = -math.inf и (HEALTH_DEGRADED, False, пояснение), где в тексте
        #       перечислены загруженные модели (или слово "ничего") и упомянут warm_up()
        ...

    def parse_model_info(self, data: Mapping[str, Any]) -> ModelInfo:
        # TODO: data — ответ /api/tags; найти запись нашей модели (same_model)
        # TODO: ModelInfo(name=self.model, backend=self.name, context_tokens=self.num_ctx (эффективный контекст,
        #       а не максимум модели), max_output_tokens=self.max_output_tokens, local=True,
        #       quantization=details.quantization_level, extra: family, parameter_size, size_bytes)
        # TODO: модели нет -> BackendError(... "ollama pull ...", status=404, backend=self.name)
        ...
