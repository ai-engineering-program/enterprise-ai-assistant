from __future__ import annotations

import functools
import hashlib
import inspect
import json
import logging
import threading
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Mapping, Optional, Protocol

ClockFn = Callable[[], float]
IdFn = Callable[[], str]
Redactor = Callable[[str], str]

# --- Статусы span ---
STATUS_UNSET = "unset"
STATUS_OK = "ok"
STATUS_ERROR = "error"
VALID_STATUSES = (STATUS_UNSET, STATUS_OK, STATUS_ERROR)

# --- Виды span (этапы запроса); хранятся в атрибуте app.span.kind ---
KIND_REQUEST = "request"
KIND_ROUTING = "routing"
KIND_RETRIEVAL = "retrieval"
KIND_GENERATION = "generation"
KIND_VALIDATION = "validation"
KIND_AGENT_STEP = "agent_step"
KIND_TOOL = "tool"
KIND_OTHER = "other"

# --- Имена атрибутов ---
ATTR_SPAN_KIND = "app.span.kind"
ATTR_OPERATION = "gen_ai.operation.name"
ATTR_REQUEST_MODEL = "gen_ai.request.model"
ATTR_RESPONSE_MODEL = "gen_ai.response.model"
ATTR_INPUT_TOKENS = "gen_ai.usage.input_tokens"
ATTR_OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
ATTR_TEMPERATURE = "gen_ai.request.temperature"
ATTR_MAX_TOKENS = "gen_ai.request.max_tokens"
ATTR_PROMPT_NAME = "app.prompt.name"
ATTR_PROMPT_VERSION = "app.prompt.version"
ATTR_COST_RUB = "app.cost_rub"
ATTR_PROMPT_TEXT = "app.prompt.text"
ATTR_COMPLETION_TEXT = "app.completion.text"
ATTR_CONTENT_TRUNCATED = "app.content.truncated"
ATTR_EXCEPTION_TYPE = "exception.type"

OPERATION_CHAT = "chat"
OPERATION_EMBEDDINGS = "embeddings"

DEFAULT_CONTENT_MAX_CHARS = 2000

logger = logging.getLogger(__name__)


class ManualClock:
    """Управляемые часы для тестов: время двигается только через advance()."""

    def __init__(self, start: float = 1_000.0) -> None:
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += seconds
        return self.now


def sequential_ids(prefix: str = "id") -> IdFn:
    """Детерминированный генератор идентификаторов: id-1, id-2, ..."""
    counter = {"n": 0}

    def next_id() -> str:
        counter["n"] += 1
        return f"{prefix}-{counter['n']}"

    return next_id


def default_id() -> str:
    return uuid.uuid4().hex


@dataclass(frozen=True)
class SpanContext:
    """Минимум, который нужно передать через границу процесса или очередь."""

    trace_id: str
    span_id: str

    def to_carrier(self) -> dict[str, str]:
        return {"trace_id": self.trace_id, "span_id": self.span_id}

    @classmethod
    def from_carrier(cls, carrier: Optional[Mapping[str, Any]]) -> Optional["SpanContext"]:
        if not carrier:
            return None
        trace_id = carrier.get("trace_id")
        span_id = carrier.get("span_id")
        if not trace_id or not span_id:
            return None
        return cls(str(trace_id), str(span_id))


@dataclass
class Span:
    name: str
    trace_id: str
    span_id: str
    parent_id: Optional[str]
    start_time: float
    end_time: Optional[float] = None
    status: str = STATUS_UNSET
    error: Optional[str] = None
    attributes: dict[str, Any] = field(default_factory=dict)

    @property
    def is_ended(self) -> bool:
        return self.end_time is not None

    @property
    def context(self) -> SpanContext:
        return SpanContext(self.trace_id, self.span_id)

    @property
    def duration_ms(self) -> Optional[float]:
        # TODO: None, пока span не завершён; иначе (end_time - start_time) * 1000
        ...

    def set_attribute(self, key: str, value: Any) -> None:
        # TODO: завершённый span не меняется (просто return)
        # TODO: value is None — атрибут не пишется. Ноль и пустая строка — это значения
        ...

    def set_attributes(self, attributes: Mapping[str, Any]) -> None:
        # TODO: вызвать set_attribute для каждой пары
        ...

    def set_status(self, status: str, error: Optional[str] = None) -> None:
        # TODO: статус не из VALID_STATUSES -> ValueError
        # TODO: завершённый span не меняется
        # TODO: записать status; текст error хранить только для STATUS_ERROR, иначе error = None
        ...

    def record_exception(self, exc: BaseException) -> None:
        # TODO: завершённый span не меняется
        # TODO: статус ERROR, error = "ИмяТипа: текст", атрибут ATTR_EXCEPTION_TYPE = имя типа
        ...

    def end(self, end_time: float) -> None:
        # TODO: повторный вызов ничего не меняет (побеждает первый)
        # TODO: end_time = max(end_time, start_time): wall-clock может пойти назад
        # TODO: статус UNSET становится OK, ERROR остаётся ERROR
        ...

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_id": self.parent_id,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration_ms": self.duration_ms,
            "status": self.status,
            "error": self.error,
            "attributes": dict(self.attributes),
        }


@dataclass
class Trace:
    trace_id: str
    spans: list[Span] = field(default_factory=list)

    @property
    def root(self) -> Optional[Span]:
        return self.spans[0] if self.spans else None

    @property
    def has_error(self) -> bool:
        return any(s.status == STATUS_ERROR for s in self.spans)

    @property
    def duration_ms(self) -> Optional[float]:
        root = self.root
        return root.duration_ms if root is not None else None

    def children_of(self, span_id: str) -> list[Span]:
        return [s for s in self.spans if s.parent_id == span_id]

    def find(self, name: str) -> list[Span]:
        return [s for s in self.spans if s.name == name]

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "duration_ms": self.duration_ms,
            "has_error": self.has_error,
            "spans": [s.to_dict() for s in self.spans],
        }


class TraceSink(Protocol):
    def export(self, trace: Trace) -> None: ...


class InMemorySink:
    def __init__(self) -> None:
        self.traces: list[Trace] = []

    def export(self, trace: Trace) -> None:
        self.traces.append(trace)


class JsonlSink:
    """Одна завершённая трассировка — одна строка JSON."""

    def __init__(self, path: str) -> None:
        self._path = path

    def export(self, trace: Trace) -> None:
        # TODO: дописать в файл (режим "a", utf-8) одну строку JSON: trace.to_dict(),
        #       ensure_ascii=False, default=str, символ "\n" в конце
        ...


_current_span: ContextVar[Optional[Span]] = ContextVar("obs_current_span", default=None)


def current_span() -> Optional[Span]:
    return _current_span.get()


def current_context() -> Optional[SpanContext]:
    span = _current_span.get()
    return span.context if span is not None else None


def current_trace_id() -> Optional[str]:
    span = _current_span.get()
    return span.trace_id if span is not None else None


def should_sample(trace_id: str, rate: float) -> bool:
    # TODO: rate >= 1 -> True, rate <= 0 -> False
    # TODO: иначе детерминированное решение по хешу: sha256(trace_id) -> первые 8 байт как целое
    #       (big-endian) -> делим на 2**64 -> сравниваем с rate (строго меньше)
    #       Не random: решение должно совпадать во всех сервисах, видящих этот trace_id,
    #       а при росте rate множество выбранных трассировок только расширяется
    ...


@dataclass
class _TraceState:
    trace: Trace
    sampled: bool
    open_spans: int = 0


class Tracer:
    def __init__(
        self,
        sinks: Optional[list[TraceSink]] = None,
        *,
        clock: ClockFn = time.time,
        new_id: IdFn = default_id,
        sample_rate: float = 1.0,
        always_sample_errors: bool = True,
        capture_content: bool = False,
        redactor: Optional[Redactor] = None,
        content_max_chars: int = DEFAULT_CONTENT_MAX_CHARS,
    ) -> None:
        # TODO: sample_rate вне [0, 1] или content_max_chars < 1 -> ValueError
        self._sinks: list[TraceSink] = list(sinks or [])
        self._clock = clock
        self._new_id = new_id
        self._sample_rate = sample_rate
        self._always_sample_errors = always_sample_errors
        self._capture_content = capture_content
        self._redactor = redactor
        self._content_max_chars = content_max_chars
        self._lock = threading.RLock()
        self._traces: dict[str, _TraceState] = {}
        self._previous: dict[str, Optional[Span]] = {}
        self.export_errors = 0

    @property
    def open_traces(self) -> int:
        return len(self._traces)

    def add_sink(self, sink: TraceSink) -> None:
        self._sinks.append(sink)

    def start_span(
        self,
        name: str,
        *,
        kind: str = KIND_OTHER,
        attributes: Optional[Mapping[str, Any]] = None,
        parent: Optional[SpanContext] = None,
    ) -> Span:
        # TODO (всё под self._lock):
        # 1. Родитель: явный parent, иначе current_context(). Есть родитель -> trace_id и parent_id
        #    берутся из него; нет -> trace_id = self._new_id(), parent_id = None
        # 2. Создать Span: span_id = self._new_id() (СНАЧАЛА id трассировки, потом id span),
        #    start_time = self._clock(). Атрибуты: ATTR_SPAN_KIND = kind, затем attributes
        # 3. Состояние трассировки: записи в self._traces нет -> создать _TraceState
        #    (Trace(trace_id), sampled = should_sample(trace_id, self._sample_rate))
        # 4. Добавить span в state.trace.spans, state.open_spans += 1
        # 5. self._previous[span.span_id] = текущий span; затем сделать новый span текущим
        ...

    def end_span(self, span: Span, exc: Optional[BaseException] = None) -> Optional[Trace]:
        # TODO: span уже завершён -> вернуть None
        # TODO: exc не None -> span.record_exception(exc); затем span.end(self._clock())
        # TODO: вернуть текущим предыдущий span (self._previous), но только если текущим сейчас
        #       является именно этот span; завершённые «предыдущие» пропускать по цепочке
        # TODO: state.open_spans -= 1; пока есть открытые spans — вернуть None
        # TODO: последний span: убрать трассировку из self._traces и записи self._previous её spans;
        #       экспортировать (self._export), если trace sampled ИЛИ
        #       (always_sample_errors и trace.has_error). Экспорт — вне блокировки
        #       Вернуть Trace независимо от того, был ли экспорт
        ...

    @contextmanager
    def span(
        self,
        name: str,
        *,
        kind: str = KIND_OTHER,
        attributes: Optional[Mapping[str, Any]] = None,
        parent: Optional[SpanContext] = None,
    ) -> Iterator[Span]:
        # TODO: start_span -> yield span -> end_span. При любом исключении (в т.ч. CancelledError)
        #       передать его в end_span и пробросить дальше
        yield ...  # TODO: заменить на yield span

    def traced(self, name: Optional[str] = None, *, kind: str = KIND_OTHER) -> Callable:
        # TODO: вернуть декоратор. Имя span — name или fn.__qualname__
        #       Для async def (inspect.iscoroutinefunction) — async-обёртка с await, для sync — обычная
        #       functools.wraps обязателен: имя и docstring функции сохраняются
        #       Исключения не глотать
        ...

    def record_content(
        self,
        span: Span,
        *,
        prompt: Optional[str] = None,
        completion: Optional[str] = None,
    ) -> bool:
        # TODO: capture_content выключен -> вернуть False, ничего не записывая
        # TODO: prompt -> ATTR_PROMPT_TEXT, completion -> ATTR_COMPLETION_TEXT (None пропускать)
        # TODO: сначала redactor (если задан), потом обрезка до content_max_chars
        # TODO: хотя бы одно значение обрезано -> ATTR_CONTENT_TRUNCATED = True
        # TODO: вернуть True
        ...

    def _export(self, trace: Trace) -> None:
        for sink in list(self._sinks):
            try:
                sink.export(trace)
            except Exception:
                self.export_errors += 1
                logger.exception("trace sink failed")


def set_llm_attributes(
    span: Span,
    *,
    request_model: str,
    response_model: Optional[str] = None,
    input_tokens: Optional[int] = None,
    output_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    prompt_name: Optional[str] = None,
    prompt_version: Optional[str] = None,
    cost_rub: Optional[float] = None,
    operation: str = OPERATION_CHAT,
) -> None:
    # TODO: request_model пустой, input_tokens / output_tokens / cost_rub < 0 -> ValueError
    #       Проверка ДО записи: при ошибке в span не должно появиться ни одного атрибута
    # TODO: записать ATTR_OPERATION, ATTR_REQUEST_MODEL, ATTR_RESPONSE_MODEL, ATTR_INPUT_TOKENS,
    #       ATTR_OUTPUT_TOKENS, ATTR_TEMPERATURE, ATTR_MAX_TOKENS, ATTR_PROMPT_NAME,
    #       ATTR_PROMPT_VERSION, ATTR_COST_RUB (None не пишется, ноль пишется)
    ...


def attach_trace_id(payload: Mapping[str, Any]) -> dict[str, Any]:
    # TODO: вернуть НОВЫЙ словарь (исходный не менять)
    # TODO: если trace_id в нём отсутствует или None и есть текущая трассировка — добавить trace_id
    #       Уже заполненный trace_id не перезаписывать
    ...


class TraceContextFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        # TODO: записать в record атрибуты trace_id и span_id текущего span ("-", если span нет)
        # TODO: вернуть True: фильтр только обогащает записи, но не отбрасывает их
        ...


def summarize_payload(prefix: str, payload: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    # TODO: для каждой пары payload (payload может быть None) имя name = prefix + key:
    #       bool / int / float                    -> name: значение
    #       str                                   -> name + "_chars": длина (сам текст не сохраняется)
    #       list / tuple / set / frozenset / dict -> name + "_count": длина
    #       остальное пропустить
    ...


class RAGTracerAdapter:
    """Интерфейс RAGTracer (start_trace/start_span/finish_span/finish_trace) поверх Tracer."""

    ROOT_NAME = "rag.request"

    def __init__(self, tracer: Tracer) -> None:
        self._tracer = tracer
        self._root: Optional[Span] = None
        self._open: list[Span] = []

    def start_trace(self, query: str) -> Span:
        # TODO: открыть корневой span ROOT_NAME (kind=KIND_REQUEST), атрибут rag.query_chars = len(query)
        # TODO: текст запроса — только через tracer.record_content(root, prompt=query)
        # TODO: сохранить корень в self._root, сбросить self._open, вернуть корневой span
        ...

    def start_span(self, name: str, inputs: Optional[dict] = None) -> Span:
        # TODO: открыть span через tracer.start_span; атрибуты — summarize_payload("rag.input.", inputs)
        # TODO: запомнить span в self._open и вернуть его
        ...

    def finish_span(self, span: Span, outputs: Optional[dict] = None,
                    metadata: Optional[dict] = None) -> None:
        # TODO: атрибуты summarize_payload("rag.output.", outputs) и summarize_payload("rag.meta.", metadata)
        # TODO: завершить span через tracer.end_span и убрать его из self._open
        ...

    def finish_trace(self, answer: Optional[str] = None,
                     error: Optional[str] = None) -> Optional[Trace]:
        # TODO: корня нет (start_trace не вызывали) -> None
        # TODO: ещё открытые spans адаптера завершить с конца: статус ERROR, текст "span was not finished"
        # TODO: answer: атрибут rag.answer_chars = len(answer) и tracer.record_content(root, completion=answer)
        # TODO: error: корень получает статус ERROR с этим текстом
        # TODO: сбросить self._root, завершить корень и вернуть Trace, который вернул end_span
        ...


__all__ = [
    "ClockFn", "IdFn", "Redactor",
    "STATUS_UNSET", "STATUS_OK", "STATUS_ERROR",
    "KIND_REQUEST", "KIND_ROUTING", "KIND_RETRIEVAL", "KIND_GENERATION",
    "KIND_VALIDATION", "KIND_AGENT_STEP", "KIND_TOOL", "KIND_OTHER",
    "ATTR_SPAN_KIND", "ATTR_OPERATION", "ATTR_REQUEST_MODEL", "ATTR_RESPONSE_MODEL",
    "ATTR_INPUT_TOKENS", "ATTR_OUTPUT_TOKENS", "ATTR_TEMPERATURE", "ATTR_MAX_TOKENS",
    "ATTR_PROMPT_NAME", "ATTR_PROMPT_VERSION", "ATTR_COST_RUB",
    "ATTR_PROMPT_TEXT", "ATTR_COMPLETION_TEXT", "ATTR_CONTENT_TRUNCATED",
    "ATTR_EXCEPTION_TYPE", "OPERATION_CHAT", "OPERATION_EMBEDDINGS",
    "ManualClock", "sequential_ids", "default_id",
    "SpanContext", "Span", "Trace", "TraceSink", "InMemorySink", "JsonlSink",
    "current_span", "current_context", "current_trace_id", "should_sample",
    "Tracer", "set_llm_attributes", "attach_trace_id", "TraceContextFilter",
    "summarize_payload", "RAGTracerAdapter",
]
