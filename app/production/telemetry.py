from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Optional

from app.observability.latency import ATTR_STAGE
from app.observability.tracing import (
    ATTR_COST_RUB,
    ATTR_INPUT_TOKENS,
    ATTR_OPERATION,
    ATTR_OUTPUT_TOKENS,
    ATTR_REQUEST_MODEL,
    ATTR_SPAN_KIND,
    KIND_GENERATION,
    KIND_OTHER,
    OPERATION_CHAT,
    STATUS_ERROR,
    STATUS_OK,
    STATUS_UNSET,
    ClockFn,
    Span,
    SpanContext,
    Trace,
)
from app.observability.usage import ATTR_TENANT, ATTR_USER, ATTR_WORKLOAD, WORKLOAD_USER, WORKLOADS
from app.production.contracts import RequestContext
from app.scaling.bottleneck import ATTR_WAIT_S

__all__ = [
    "ATTR_TENANT",
    "ATTR_USER",
    "ATTR_WORKLOAD",
    "ATTR_STAGE",
    "ATTR_WAIT_S",
    "ATTR_REQUEST_ID",
    "ATTR_CONFIG_VERSION",
    "ATTR_RETRIES",
    "ATTR_REPLICA",
    "ATTR_PREFIX_CACHE_HIT",
    "ATTR_ASYNC",
    "CARRIER_KEY",
    "REQUEST_ID_KEY",
    "ENQUEUED_AT_KEY",
    "UNKNOWN_TENANT",
    "ISSUE_NO_TRACE",
    "ISSUE_NO_ROOT",
    "ISSUE_MULTIPLE_ROOTS",
    "ISSUE_MISSING_PARENT",
    "ISSUE_LLM_WITHOUT_PARENT",
    "ISSUE_TRACE_ID_MISMATCH",
    "ISSUE_UNENDED",
    "ISSUE_ASYNC_ORPHAN",
    "ISSUE_ASYNC_SPLIT",
    "ISSUE_NO_TENANT",
    "ISSUES",
    "SpanRecorder",
    "is_llm_span",
    "inherited_attribute",
    "context_attributes",
    "llm_attributes",
    "inject_carrier",
    "extract_carrier",
    "start_linked_span",
    "Usage",
    "UsageAttribution",
    "attribute_usage",
    "TraceIssue",
    "TraceCheck",
    "check_trace",
    "check_request",
]

# --- Имена атрибутов спанов (общий словарь системы) ---
# Уже определены в курсах 6-10 и только реэкспортируются: ATTR_TENANT, ATTR_USER, ATTR_WORKLOAD
# (app.observability.usage), ATTR_STAGE (app.observability.latency), ATTR_WAIT_S (app.scaling.bottleneck).
ATTR_REQUEST_ID = "app.request.id"                  # идентификатор запроса = RequestContext.trace_id
ATTR_CONFIG_VERSION = "app.config.version"          # версия конфигурации слоёв на момент запроса
ATTR_RETRIES = "app.retries"                        # сколько повторов сделал вызов
ATTR_REPLICA = "app.replica"                        # реплика inference-бэкенда
ATTR_PREFIX_CACHE_HIT = "app.prefix_cache_hit"      # попал ли промпт в prefix cache
ATTR_ASYNC = "app.async"                            # True у спанов асинхронной части (воркер, джоба)

# --- Ключи сообщения очереди ---
CARRIER_KEY = "_trace"            # контекст трассировки (SpanContext.to_carrier())
REQUEST_ID_KEY = "request_id"     # идентификатор запроса
ENQUEUED_AT_KEY = "enqueued_at"   # момент постановки в очередь (часы рекордера)

UNKNOWN_TENANT = "unknown"

# --- Нарушения полноты трейса ---
ISSUE_NO_TRACE = "no_trace"                        # по запросу нет ни одной трассировки
ISSUE_NO_ROOT = "no_root"                          # в трассировке нет корня
ISSUE_MULTIPLE_ROOTS = "multiple_roots"            # больше одного корня
ISSUE_MISSING_PARENT = "missing_parent"            # родитель (не LLM-span) отсутствует в трассировке
ISSUE_LLM_WITHOUT_PARENT = "llm_without_parent"    # у LLM-span нет родителя или родителя нет в трассировке
ISSUE_TRACE_ID_MISMATCH = "trace_id_mismatch"      # trace_id span-а не совпадает с trace_id трассировки
ISSUE_UNENDED = "unended"                          # span не завершён
ISSUE_ASYNC_ORPHAN = "async_orphan"                # span асинхронной части начал трассировку (нет родителя)
ISSUE_ASYNC_SPLIT = "async_split"                  # запрос разорван на несколько trace_id
ISSUE_NO_TENANT = "no_tenant"                      # у LLM-span нет тенанта ни в нём, ни у предков
ISSUES = (
    ISSUE_NO_TRACE,
    ISSUE_NO_ROOT,
    ISSUE_MULTIPLE_ROOTS,
    ISSUE_MISSING_PARENT,
    ISSUE_LLM_WITHOUT_PARENT,
    ISSUE_TRACE_ID_MISMATCH,
    ISSUE_UNENDED,
    ISSUE_ASYNC_ORPHAN,
    ISSUE_ASYNC_SPLIT,
    ISSUE_NO_TENANT,
)


# ---------------------------------------------------------------------------------------------------
# Готовая инфраструктура (менять не нужно)


class SpanRecorder:
    """Минимальный in-memory рекордер: хранит spans по trace_id; родитель передаётся явно.

    Не использует TODO-методы Span/Tracer из курса 8: поля Span заполняются напрямую.
    """

    def __init__(self, clock: ClockFn) -> None:
        self.clock = clock
        self._traces: dict[str, Trace] = {}
        self._trace_n = 0
        self._span_n = 0

    def start(
        self,
        name: str,
        *,
        kind: str = KIND_OTHER,
        attributes: Optional[Mapping[str, Any]] = None,
        parent: Optional[SpanContext] = None,
        trace_id: Optional[str] = None,
    ) -> Span:
        """Есть parent — span продолжает его трассировку. Нет — открывается корень с trace_id
        (если он не задан, рекордер выдаёт «tr-N»)."""
        if parent is not None:
            tid, parent_id = parent.trace_id, parent.span_id
        else:
            if trace_id:
                tid = trace_id
            else:
                self._trace_n += 1
                tid = f"tr-{self._trace_n}"
            parent_id = None
        self._span_n += 1
        attrs: dict[str, Any] = {ATTR_SPAN_KIND: kind}
        for key, value in (attributes or {}).items():
            if value is not None:
                attrs[key] = value
        span = Span(
            name=name,
            trace_id=tid,
            span_id=f"sp-{self._span_n}",
            parent_id=parent_id,
            start_time=self.clock(),
            attributes=attrs,
        )
        self._traces.setdefault(tid, Trace(tid)).spans.append(span)
        return span

    def end(self, span: Span, *, error: Optional[str] = None) -> None:
        if span.end_time is not None:
            return
        span.end_time = max(self.clock(), span.start_time)
        if error:
            span.status, span.error = STATUS_ERROR, error
        elif span.status == STATUS_UNSET:
            span.status = STATUS_OK

    @contextmanager
    def span(
        self,
        name: str,
        *,
        kind: str = KIND_OTHER,
        attributes: Optional[Mapping[str, Any]] = None,
        parent: Optional[SpanContext] = None,
        trace_id: Optional[str] = None,
    ) -> Iterator[Span]:
        span = self.start(name, kind=kind, attributes=attributes, parent=parent, trace_id=trace_id)
        try:
            yield span
        except BaseException as exc:
            self.end(span, error=f"{type(exc).__name__}: {exc}")
            raise
        else:
            self.end(span)

    def trace(self, trace_id: str) -> Optional[Trace]:
        return self._traces.get(trace_id)

    def traces(self) -> list[Trace]:
        return list(self._traces.values())


def is_llm_span(span: Span) -> bool:
    """LLM-вызов: kind generation или заполнен gen_ai.operation.name."""
    return span.attributes.get(ATTR_SPAN_KIND) == KIND_GENERATION or ATTR_OPERATION in span.attributes


def inherited_attribute(trace: Trace, span: Span, key: str) -> Optional[str]:
    """Непустое строковое значение атрибута у span-а или у ближайшего предка (по parent_id в трассировке)."""
    by_id = {s.span_id: s for s in trace.spans}
    seen: set[str] = set()
    current: Optional[Span] = span
    while current is not None and current.span_id not in seen:
        seen.add(current.span_id)
        value = current.attributes.get(key)
        if isinstance(value, str) and value:
            return value
        current = by_id.get(current.parent_id) if current.parent_id else None
    return None


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


# ---------------------------------------------------------------------------------------------------
# Часть 1. Атрибуты спанов и перенос контекста через очередь


def context_attributes(ctx: RequestContext, *, workload: str = WORKLOAD_USER) -> dict[str, Any]:
    # TODO: workload не из WORKLOADS -> ValueError
    # TODO: вернуть словарь атрибутов корневого span-а запроса:
    #       ATTR_REQUEST_ID = ctx.trace_id, ATTR_TENANT = ctx.tenant, ATTR_USER = ctx.user,
    #       ATTR_CONFIG_VERSION = ctx.config_version, ATTR_WORKLOAD = workload
    ...


def llm_attributes(
    *,
    model: str,
    input_tokens: int,
    output_tokens: int,
    cost_rub: float,
    stage: Optional[str] = None,
    retries: int = 0,
    replica: Optional[str] = None,
    prefix_cache_hit: Optional[bool] = None,
    wait_s: Optional[float] = None,
) -> dict[str, Any]:
    # TODO: model пустой; input_tokens, output_tokens, retries < 0; cost_rub, wait_s < 0 или не конечные -> ValueError
    # TODO: вернуть словарь: ATTR_OPERATION = OPERATION_CHAT, ATTR_REQUEST_MODEL, ATTR_INPUT_TOKENS,
    #       ATTR_OUTPUT_TOKENS, ATTR_COST_RUB, ATTR_RETRIES всегда (ноль — значение);
    #       ATTR_STAGE, ATTR_REPLICA, ATTR_PREFIX_CACHE_HIT, ATTR_WAIT_S — только если не None
    ...


def inject_carrier(
    message: Mapping[str, Any],
    context: Optional[SpanContext],
    *,
    request_id: Optional[str] = None,
    enqueued_at: Optional[float] = None,
) -> dict[str, Any]:
    # TODO: вернуть НОВЫЙ словарь — копию message (исходный не менять)
    # TODO: context не None -> CARRIER_KEY = context.to_carrier() (уже стоящий ключ перезаписать);
    #       context None -> ключ не добавлять и не удалять
    # TODO: request_id (непустой) -> REQUEST_ID_KEY; enqueued_at (не None) -> ENQUEUED_AT_KEY
    ...


def extract_carrier(message: Optional[Mapping[str, Any]]) -> Optional[SpanContext]:
    # TODO: message None, не Mapping или без CARRIER_KEY -> None; значение под ключом не Mapping -> None
    # TODO: иначе SpanContext.from_carrier(...). Никогда не бросать исключений
    ...


def start_linked_span(
    recorder: SpanRecorder,
    name: str,
    message: Optional[Mapping[str, Any]],
    *,
    kind: str = KIND_OTHER,
    attributes: Optional[Mapping[str, Any]] = None,
) -> Span:
    # TODO: родитель = extract_carrier(message); span открыть через recorder.start
    #       (carrier нет -> recorder начнёт новую трассировку: это разрыв, он ловится в check_trace)
    # TODO: атрибуты: переданные attributes; ATTR_ASYNC = True всегда;
    #       ATTR_REQUEST_ID из message[REQUEST_ID_KEY] (непустая строка), если вызывающий не задал свой;
    #       ATTR_WAIT_S = max(0, recorder.clock() - message[ENQUEUED_AT_KEY]), если там конечное число
    #       и вызывающий не задал ATTR_WAIT_S сам
    ...


# ---------------------------------------------------------------------------------------------------
# Часть 2. Атрибуция токенов и стоимости, проверка полноты трейса


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cost_rub: float = 0.0
    llm_calls: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            round(self.cost_rub + other.cost_rub, 6),
            self.llm_calls + other.llm_calls,
        )


@dataclass(frozen=True)
class UsageAttribution:
    by_request: Mapping[str, Usage]
    by_tenant: Mapping[str, Usage]
    request_tenant: Mapping[str, str]
    unknown_tenant_spans: int = 0
    missing_cost_spans: int = 0
    skipped_spans: int = 0

    @property
    def total(self) -> Usage:
        total = Usage()
        for usage in self.by_tenant.values():
            total = total + usage
        return total

    def request(self, request_id: str) -> Usage:
        return self.by_request.get(request_id, Usage())

    def tenant(self, tenant: str) -> Usage:
        return self.by_tenant.get(tenant, Usage())


def _count(value: Any) -> int:
    return int(value) if _is_number(value) and value >= 0 else 0


def attribute_usage(traces: Iterable[Trace]) -> UsageAttribution:
    # TODO: пройти по traces и spans в порядке следования; повтор пары (trace_id, span_id) пропустить
    # TODO: учитывать только LLM-spans (is_llm_span). Не завершённый (end_time is None) LLM-span не учитывать,
    #       skipped_spans += 1. Завершённый с ошибкой учитывается: токены потрачены
    # TODO: токены — ATTR_INPUT_TOKENS / ATTR_OUTPUT_TOKENS: конечное неотрицательное число (не bool) -> int,
    #       иначе 0. Стоимость — ATTR_COST_RUB: конечное неотрицательное число (ноль — значение),
    #       иначе 0.0 и missing_cost_spans += 1
    # TODO: запрос — inherited_attribute(trace, span, ATTR_REQUEST_ID), иначе trace.trace_id.
    #       Тенант — inherited_attribute(trace, span, ATTR_TENANT), иначе UNKNOWN_TENANT и unknown_tenant_spans += 1
    # TODO: Usage.llm_calls = число LLM-spans; request_tenant[запрос] — первый известный тенант запроса
    #       (если известного нет — UNKNOWN_TENANT); стоимость округлять до 6 знаков
    ...


@dataclass(frozen=True)
class TraceIssue:
    rule: str
    trace_id: str
    span_id: str = ""
    detail: str = ""


@dataclass(frozen=True)
class TraceCheck:
    scope: str
    trace_ids: tuple[str, ...]
    issues: tuple[TraceIssue, ...] = ()
    spans: int = 0
    llm_spans: int = 0
    async_spans: int = 0

    @property
    def ok(self) -> bool:
        return not self.issues

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for issue in self.issues:
            out[issue.rule] = out.get(issue.rule, 0) + 1
        return out


def check_trace(trace: Trace, *, require_tenant: bool = True) -> TraceCheck:
    # TODO: обойти trace.spans по порядку; для каждого span правила в таком порядке (каждое — отдельный TraceIssue
    #       с trace_id трассировки и span_id span-а):
    #       1. span.trace_id != trace.trace_id -> ISSUE_TRACE_ID_MISMATCH
    #       2. end_time is None -> ISSUE_UNENDED
    #       3. parent_id задан, но такого span_id нет в трассировке: LLM-span -> ISSUE_LLM_WITHOUT_PARENT,
    #          остальные -> ISSUE_MISSING_PARENT
    #       4. LLM-span без parent_id -> ISSUE_LLM_WITHOUT_PARENT
    #       5. span с ATTR_ASYNC True и без parent_id -> ISSUE_ASYNC_ORPHAN
    #       6. require_tenant и LLM-span без тенанта (inherited_attribute) -> ISSUE_NO_TENANT
    # TODO: после обхода: пустая трассировка или нет ни одного span-а без parent_id -> ISSUE_NO_ROOT (span_id "");
    #       корней больше одного -> ISSUE_MULTIPLE_ROOTS на каждый корень, кроме первого
    # TODO: TraceCheck(scope=trace.trace_id, trace_ids=(trace.trace_id,), issues, spans, llm_spans, async_spans);
    #       async_spans — число span-ов с ATTR_ASYNC True
    ...


def check_request(traces: Iterable[Trace], request_id: str, *, require_tenant: bool = True) -> TraceCheck:
    # TODO: трассировки запроса: trace_id == request_id ИЛИ хотя бы у одного span-а собственный атрибут
    #       ATTR_REQUEST_ID == request_id. Повтор trace_id пропустить (первая побеждает); порядок сохранить
    # TODO: таких трассировок нет -> TraceCheck(request_id, (), (TraceIssue(ISSUE_NO_TRACE, request_id),))
    # TODO: основная — трассировка с trace_id == request_id, иначе первая; каждая другая -> ISSUE_ASYNC_SPLIT
    #       (trace_id другой трассировки, span_id её первого span-а), эти issues идут сразу после основной
    # TODO: итог: issues основной check_trace, затем ISSUE_ASYNC_SPLIT, затем check_trace остальных (в порядке);
    #       spans / llm_spans / async_spans — суммы, trace_ids — основная первой
    ...