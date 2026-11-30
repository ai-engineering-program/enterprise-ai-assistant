from __future__ import annotations

import hashlib
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, Protocol, Sequence

from app.observability.tracing import (
    ATTR_COMPLETION_TEXT,
    ATTR_MAX_TOKENS,
    ATTR_INPUT_TOKENS,
    ATTR_OUTPUT_TOKENS,
    ATTR_PROMPT_NAME,
    ATTR_PROMPT_TEXT,
    ATTR_PROMPT_VERSION,
    ATTR_REQUEST_MODEL,
    ATTR_RESPONSE_MODEL,
    ATTR_SPAN_KIND,
    ATTR_TEMPERATURE,
    KIND_GENERATION,
    STATUS_ERROR,
    ClockFn,
    Redactor,
    Span,
    Trace,
)

logger = logging.getLogger(__name__)

# --- Типы событий (наш промежуточный формат, смоделированный по batch-ingestion API Langfuse) ---
EVENT_TRACE = "trace-create"
EVENT_SPAN = "span-create"
EVENT_GENERATION = "generation-create"
EVENT_SCORE = "score-create"

LEVEL_DEFAULT = "DEFAULT"
LEVEL_ERROR = "ERROR"

# --- Типы и источники scores ---
SCORE_NUMERIC = "NUMERIC"
SCORE_BOOLEAN = "BOOLEAN"
SCORE_CATEGORICAL = "CATEGORICAL"
SOURCE_EVAL = "EVAL"
SOURCE_API = "API"
SOURCE_ANNOTATION = "ANNOTATION"

# --- Атрибуты span-а, которыми приложение размечает сессию и пользователя ---
ATTR_SESSION_ID = "app.session.id"
ATTR_USER_ID = "app.user.id"

REDACTION_FAILED = "[REDACTION_FAILED]"

# Атрибуты, которые никогда не попадают в metadata «как есть»
_NEVER_IN_METADATA = frozenset({ATTR_PROMPT_TEXT, ATTR_COMPLETION_TEXT, ATTR_SESSION_ID, ATTR_USER_ID})
# Атрибуты, которые generation переносит в собственные поля события
_GENERATION_FIELDS = frozenset({
    ATTR_REQUEST_MODEL, ATTR_RESPONSE_MODEL, ATTR_INPUT_TOKENS, ATTR_OUTPUT_TOKENS,
    ATTR_TEMPERATURE, ATTR_MAX_TOKENS, ATTR_PROMPT_NAME, ATTR_PROMPT_VERSION,
})


class LangfuseClient(Protocol):
    """Минимальный клиент платформы: отправляет пачку событий или бросает исключение."""

    def send_batch(self, events: Sequence[Mapping[str, Any]]) -> None: ...


@dataclass(frozen=True)
class ExportConfig:
    export_content: bool = False   # тексты промптов и ответов уходят в платформу только по явному решению
    release: str = ""              # версия приложения: попадает в trace
    user_salt: str = ""            # пустая соль — идентификатор пользователя не экспортируется вообще
    max_text_chars: int = 2000     # предел длины любого текстового значения после маскирования

    def __post_init__(self) -> None:
        if self.max_text_chars < 1:
            raise ValueError("max_text_chars must be >= 1")


@dataclass(frozen=True)
class Score:
    trace_id: str
    name: str
    value: float | str
    data_type: str = SCORE_NUMERIC
    source: str = SOURCE_API
    comment: str = ""
    observation_id: Optional[str] = None
    score_id: str = ""


def make_score_id(trace_id: str, name: str, *, observation_id: Optional[str] = None, run_id: str = "") -> str:
    """Детерминированный идентификатор: повторная отправка той же оценки не создаёт дубль."""
    raw = f"{trace_id}|{observation_id or ''}|{name}|{run_id}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def pseudonymize_user(user_id: str, salt: str) -> str:
    """Стабильный псевдоним пользователя: по нему можно группировать, но нельзя прочитать исходный id."""
    digest = hashlib.sha256(f"{salt}:{user_id}".encode("utf-8")).hexdigest()
    return "u_" + digest[:16]


def is_generation(span: Span) -> bool:
    return span.attributes.get(ATTR_SPAN_KIND) == KIND_GENERATION or ATTR_REQUEST_MODEL in span.attributes


# ---------------------------------------------------------------------------
# Задание 1: маскирование и преобразование spans в события
# ---------------------------------------------------------------------------

def safe_redact(text: str, redactor: Redactor, max_chars: int) -> str:
    # TODO: применить redactor(text); затем обрезать результат до max_chars символов
    #       (порядок важен: сначала маскирование, потом обрезка)
    # TODO: redactor бросил исключение или вернул не str -> вернуть REDACTION_FAILED
    #       (fail closed: сырой текст при сбое маскирования не отправляется никогда)
    ...


def redact_value(value: Any, redactor: Redactor, max_chars: int) -> Any:
    # TODO: None, bool, int, float возвращаются как есть
    # TODO: str -> safe_redact
    # TODO: любой другой тип -> safe_redact(str(value), ...)
    ...


def span_to_event(span: Span, *, config: ExportConfig, redactor: Redactor) -> dict[str, Any]:
    # TODO: вернуть словарь {"id": f"{trace_id}:{span_id}", "type": ..., "timestamp": span.start_time, "body": {...}}
    #       type = EVENT_GENERATION, если is_generation(span), иначе EVENT_SPAN
    # TODO: body для любого span: id = span_id, traceId, name, startTime, level
    #       parentObservationId — только если parent_id не None; endTime — только если span завершён
    #       level = LEVEL_ERROR при статусе STATUS_ERROR, иначе LEVEL_DEFAULT
    #       statusMessage — только при непустом span.error: safe_redact(error, ...)
    #       metadata: все атрибуты, кроме _NEVER_IN_METADATA (и, для generation, ещё и _GENERATION_FIELDS),
    #       значения через redact_value
    # TODO: дополнительно для generation (только то, что есть в атрибутах; отсутствующее не пишется):
    #       model = response_model, а если его нет — request_model
    #       modelParameters = {"temperature": ..., "max_tokens": ...} (только присутствующие ключи; пустой — не писать)
    #       usage = {"input": input_tokens, "output": output_tokens} (только присутствующие; пустой — не писать)
    #       promptName, promptVersion из app.prompt.name / app.prompt.version
    # TODO: тексты: при config.export_content и наличии ATTR_PROMPT_TEXT -> body["input"],
    #       ATTR_COMPLETION_TEXT -> body["output"], оба через safe_redact. При export_content=False — не писать
    ...


def build_events(trace: Trace, *, config: ExportConfig, redactor: Redactor) -> list[dict[str, Any]]:
    # TODO: пустая трассировка (нет spans) -> []
    # TODO: первым идёт событие EVENT_TRACE: {"id": f"{trace_id}:trace", "type": EVENT_TRACE,
    #       "timestamp": root.start_time, "body": {...}}; root = trace.root
    #       body: id = trace_id, name = root.name, timestamp = root.start_time,
    #       release — только если config.release непустой
    #       sessionId — только если у корня есть ATTR_SESSION_ID: str(значение), обрезанное до 200 символов (НЕ маскируется)
    #       userId — только если у корня есть ATTR_USER_ID И config.user_salt непустая: pseudonymize_user(str(id), salt)
    #       metadata: {"has_error": trace.has_error, "span_count": len(trace.spans)}
    #       input / output — только при export_content: тексты корневого span-а (через safe_redact), если они есть
    # TODO: затем по событию span_to_event на каждый span трассировки в порядке trace.spans
    ...


# ---------------------------------------------------------------------------
# Задание 2: scores, буфер и sink
# ---------------------------------------------------------------------------

def score_to_event(score: Score, *, redactor: Redactor, max_chars: int = 2000) -> dict[str, Any]:
    # TODO: {"id": f"score:{score_id}", "type": EVENT_SCORE, "body": {...}}
    #       score_id = score.score_id, а если пуст — make_score_id(trace_id, name, observation_id=...)
    #       body: id = score_id, traceId, name, value, dataType = score.data_type, source = score.source
    #       observationId — только если не None; comment — только если не пуст: safe_redact(comment, ...)
    ...


def scores_from_case_result(
    result: Any,
    *,
    trace_id: Optional[str] = None,
    run_id: str = "",
    prefix: str = "eval.",
) -> list[Score]:
    # result — CaseResult из app/evaluation/cases.py (нужны только поля case_id, scores, error, metadata)
    # TODO: trace_id — аргумент, а если он пуст, то result.metadata.get("trace_id"); нет ни там ни там -> []
    # TODO: по одному Score на каждую оценку result.scores:
    #       name = prefix + оценка.name, value = оценка.value, data_type = SCORE_NUMERIC,
    #       source = SOURCE_EVAL, comment = оценка.reason, score_id = make_score_id(trace_id, name, run_id=run_id)
    # TODO: непустой result.error -> ещё один Score: name = prefix + "error", value = 1.0,
    #       data_type = SCORE_BOOLEAN, source = SOURCE_EVAL, comment = result.error, score_id по тому же правилу
    ...


def scores_from_run(
    run: Any,
    trace_ids: Optional[Mapping[str, str]] = None,
    *,
    prefix: str = "eval.",
) -> list[Score]:
    # run — EvalRun из app/evaluation/cases.py (нужны run.run_id и run.results)
    # TODO: для каждого результата trace_id = trace_ids.get(case_id) (если trace_ids задан), иначе из metadata результата
    # TODO: объединить scores_from_case_result всех результатов, передав run_id = run.run_id; порядок сохранить
    ...


class BufferedExporter:
    """Ограниченный буфер событий и пакетная отправка. Единица буфера — события одной трассировки."""

    def __init__(
        self,
        client: LangfuseClient,
        *,
        max_events: int = 10_000,
        batch_size: int = 100,
        max_age_s: float = 300.0,
        backoff_base_s: float = 1.0,
        backoff_max_s: float = 60.0,
        clock: ClockFn = time.time,
    ) -> None:
        # TODO: max_events < 1, batch_size < 1, max_age_s <= 0, backoff_base_s <= 0
        #       или backoff_max_s < backoff_base_s -> ValueError
        self._client = client
        self._max_events = max_events
        self._batch_size = batch_size
        self._max_age_s = max_age_s
        self._backoff_base_s = backoff_base_s
        self._backoff_max_s = backoff_max_s
        self._clock = clock
        self._lock = threading.Lock()
        self._flush_lock = threading.Lock()
        self._items: deque[tuple[float, list[dict[str, Any]]]] = deque()   # (время постановки, события)
        self._pending = 0
        self.sent_events = 0
        self.dropped_overflow = 0
        self.dropped_expired = 0
        self.send_errors = 0
        self.consecutive_failures = 0
        self.next_attempt_at = 0.0

    @property
    def pending_events(self) -> int:
        return self._pending

    def enqueue(self, events: Sequence[Mapping[str, Any]]) -> bool:
        # TODO: пустой список -> True, ничего не делая
        # TODO: len(events) > max_events -> dropped_overflow += len(events), вернуть False
        # TODO: под self._lock: пока pending + len(events) > max_events — выбросить САМУЮ СТАРУЮ единицу
        #       (dropped_overflow += её размер); затем добавить (self._clock(), list(events)) и обновить _pending
        # TODO: вернуть True. Метод не делает сетевых вызовов и не бросает исключений из-за заполнения буфера
        ...

    def flush(self, *, force: bool = False) -> int:
        # TODO: self._flush_lock.acquire(blocking=False) не удался (другой flush уже идёт) -> 0; освободить в finally
        # TODO: цикл:
        #   1) под self._lock выбросить протухшие единицы с головы очереди: now - время_постановки > max_age_s
        #      (dropped_expired += размер)
        #   2) очередь пуста -> выйти; не force и now < next_attempt_at -> выйти (клиент не вызывается)
        #   3) собрать пачку: брать единицы с головы, пока сумма событий не превысит batch_size,
        #      но минимум одну единицу (единица больше batch_size уходит одна)
        #   4) ВНЕ self._lock вызвать client.send_batch(плоский список событий пачки)
        #   5) успех: sent_events += n, consecutive_failures = 0, next_attempt_at = 0.0, продолжить цикл
        #      сбой (любое Exception): send_errors += 1, consecutive_failures += 1,
        #      next_attempt_at = now + min(backoff_base_s * 2 ** (consecutive_failures - 1), backoff_max_s),
        #      вернуть единицы на голову очереди В ПРЕЖНЕМ ПОРЯДКЕ, выйти из цикла
        #   Пока пачка отправляется, enqueue из других потоков не блокируется
        # TODO: вернуть число событий, отправленных за этот вызов
        ...

    def close(self) -> int:
        # TODO: одна попытка отправить всё накопленное, игнорируя backoff; вернуть число отправленных событий
        ...


class LangfuseSink:
    """TraceSink для Tracer из tracing.py: преобразует трассировку в события и кладёт в буфер."""

    def __init__(
        self,
        exporter: BufferedExporter,
        *,
        redactor: Redactor,
        config: ExportConfig = ExportConfig(),
    ) -> None:
        self._exporter = exporter
        self._redactor = redactor
        self._config = config
        self.build_errors = 0
        self.exported_traces = 0

    def export(self, trace: Trace) -> None:
        # TODO: build_events(...) -> exporter.enqueue(...). Сеть здесь не вызывается
        # TODO: любое исключение при построении событий: build_errors += 1, logger.exception, наружу НЕ пробрасывать
        # TODO: exported_traces += 1 только если события были построены, непусты и приняты буфером
        ...

    def submit_scores(self, scores: Sequence[Score]) -> int:
        # TODO: преобразовать каждый score через score_to_event (маскирование — redactor sink-а),
        #       положить ВСЕ события одним enqueue; вернуть число событий (0 — если scores пуст)
        # TODO: ошибка преобразования одного score не должна ронять остальные: такой score пропускается
        ...


__all__ = [
    "EVENT_TRACE", "EVENT_SPAN", "EVENT_GENERATION", "EVENT_SCORE",
    "LEVEL_DEFAULT", "LEVEL_ERROR",
    "SCORE_NUMERIC", "SCORE_BOOLEAN", "SCORE_CATEGORICAL",
    "SOURCE_EVAL", "SOURCE_API", "SOURCE_ANNOTATION",
    "ATTR_SESSION_ID", "ATTR_USER_ID", "REDACTION_FAILED",
    "LangfuseClient", "ExportConfig", "Score", "make_score_id", "pseudonymize_user", "is_generation",
    "safe_redact", "redact_value", "span_to_event", "build_events",
    "score_to_event", "scores_from_case_result", "scores_from_run",
    "BufferedExporter", "LangfuseSink",
]
