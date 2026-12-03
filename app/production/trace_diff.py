from __future__ import annotations

import dataclasses
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Optional

from app.evaluation.release_gate import DECISION_REJECTED, GateCheck, GateDecision
from app.observability.tracing import ATTR_INPUT_TOKENS, Trace
from app.production.telemetry import is_llm_span
from app.scaling.critical_path import EPS, Node, build_tree

__all__ = [
    "STAGE_QUEUE",
    "STAGE_PREFILL",
    "PREFIX_HIT_KEYS",
    "KEY_LLM_PURPOSE",
    "RETRY_PURPOSES",
    "CAUSE_PREFIX_CACHE",
    "CAUSE_PREFILL",
    "CAUSE_QUEUE",
    "CAUSE_RETRIES",
    "CAUSES",
    "CHECK_LATENCY",
    "REASON_INSUFFICIENT",
    "REASON_P95_RATIO",
    "REASON_PREFIX_DROP",
    "TraceSignals",
    "TraceProfile",
    "StageDelta",
    "Cause",
    "Diagnosis",
    "DiagnosisConfig",
    "LatencyGatePolicy",
    "stage_self_times",
    "extract_signals",
    "profile_traces",
    "stage_deltas",
    "diagnose",
    "compare_traces",
    "latency_gate_check",
    "apply_latency_check",
    "collect_release_traces",
    "render_diagnosis",
]

STAGE_QUEUE = "queue"
STAGE_PREFILL = "prefill"
# Ключ первого варианта — атрибут стенда testkit.py, второй — telemetry.py (урок 2.3): принимаем оба.
PREFIX_HIT_KEYS = ("app.prefix_cache.hit", "app.prefix_cache_hit")
KEY_LLM_PURPOSE = "app.llm.purpose"
KEY_LLM_ATTEMPT = "app.llm.attempt"
# Вызовы LLM, которые система сделала сверх первого ответа.
RETRY_PURPOSES = ("retry", "repair", "fallback", "escalation")

CAUSE_PREFIX_CACHE = "prefix_cache"
CAUSE_PREFILL = "prefill_length"
CAUSE_QUEUE = "queue_wait"
CAUSE_RETRIES = "retries"
CAUSES = (CAUSE_PREFIX_CACHE, CAUSE_PREFILL, CAUSE_QUEUE, CAUSE_RETRIES)

CHECK_LATENCY = "latency"
REASON_INSUFFICIENT = "insufficient_traces"
REASON_P95_RATIO = "p95_ratio"
REASON_PREFIX_DROP = "prefix_hit_drop"


@dataclass(frozen=True)
class TraceSignals:
    trace_id: str
    total_s: float
    stage_s: dict
    llm_calls: int
    retry_calls: int
    retry_s: float
    queue_s: float
    prefill_s: float
    input_tokens: int
    prefix_hit: Optional[bool]


@dataclass(frozen=True)
class TraceProfile:
    label: str
    n: int
    skipped: int
    p50_total_s: float
    p95_total_s: float
    mean_total_s: float
    stage_mean_s: dict
    llm_traces: int
    prefix_hit_rate: float
    queue_mean_s: float
    prefill_mean_s: float
    retry_mean_s: float
    retry_rate: float


@dataclass(frozen=True)
class StageDelta:
    stage: str
    before_s: float
    after_s: float

    @property
    def delta_s(self) -> float:
        return self.after_s - self.before_s


@dataclass(frozen=True)
class Cause:
    kind: str
    delta_s: float
    share: float
    before: float
    after: float
    explained_by: Optional[str] = None
    detail: str = ""


@dataclass(frozen=True)
class DiagnosisConfig:
    min_hit_drop: float = 0.10
    min_delta_s: float = 0.05
    max_retry_rate_shift: float = 0.02


@dataclass(frozen=True)
class Diagnosis:
    before: TraceProfile
    after: TraceProfile
    mean_delta_s: float
    p95_ratio: float
    causes: tuple[Cause, ...]
    unexplained_s: float

    @property
    def top(self) -> Optional[Cause]:
        return self.causes[0] if self.causes else None

    def cause(self, kind: str) -> Optional[Cause]:
        return next((c for c in self.causes if c.kind == kind), None)


@dataclass(frozen=True)
class LatencyGatePolicy:
    max_p95_ratio: float = 1.25
    max_prefix_hit_drop: float = 0.10
    min_traces: int = 50


def percentile(values: Sequence[float], q: float) -> float:
    xs = sorted(values)
    rank = q * (len(xs) - 1) / 100.0
    lo, hi = math.floor(rank), math.ceil(rank)
    if lo == hi:
        return xs[lo]
    return xs[lo] + (xs[hi] - xs[lo]) * (rank - lo)


def _walk(node: Node):
    yield node
    for child in node.children:
        yield from _walk(child)


def stage_self_times(trace: Trace) -> dict[str, float]:
    # TODO: корень — build_tree(trace); None (корня нет или он не завершён) -> {}
    # TODO: обойти все узлы дерева (_walk); собственное время узла = его длительность минус длина ОБЪЕДИНЕНИЯ
    #       интервалов дочерних узлов (дети могут перекрываться — не считать перекрытие дважды), не меньше 0.
    #       Дочерние интервалы build_tree уже обрезал по границам родителя
    # TODO: сложить собственные времена по node.stage; этапы с временем <= EPS не включать.
    #       Порядок ключей: по убыванию секунд, при равенстве по имени этапа
    ...


def _is_retry(node: Node) -> bool:
    purpose = node.span.attributes.get(KEY_LLM_PURPOSE)
    if isinstance(purpose, str) and purpose:
        return purpose in RETRY_PURPOSES
    attempt = node.span.attributes.get(KEY_LLM_ATTEMPT)
    return isinstance(attempt, int) and not isinstance(attempt, bool) and attempt > 1


def _prefix_value(node: Node) -> Optional[bool]:
    for key in PREFIX_HIT_KEYS:
        value = node.span.attributes.get(key)
        if isinstance(value, bool):
            return value
    return None


def extract_signals(trace: Trace) -> Optional[TraceSignals]:
    # TODO: build_tree(trace) is None -> None
    # TODO: LLM-узлы — узлы дерева с is_llm_span(node.span), по порядку (start, index)
    # TODO: повторный вызов (_is_retry) целиком идёт в retry_calls / retry_s (его длительность node.duration);
    #       его очередь и prefill в queue_s / prefill_s НЕ попадают. Для остальных вызовов queue_s и prefill_s —
    #       собственное время потомков с этапами STAGE_QUEUE / STAGE_PREFILL
    # TODO: input_tokens — сумма ATTR_INPUT_TOKENS по всем LLM-спанам (только числа, не bool);
    #       prefix_hit — значение _prefix_value первого вызова (None, если вызовов нет или атрибута нет);
    #       stage_s — stage_self_times(trace); total_s — длительность корня
    ...


def profile_traces(traces: Iterable[Trace], label: str = "") -> TraceProfile:
    # TODO: материализовать traces (могут быть итератором); сигналы — extract_signals; None считаются в skipped.
    #       Нет ни одного завершённого трейса -> ValueError
    # TODO: p50 / p95 — percentile(totals, 50 / 95); mean_total_s — среднее; stage_mean_s — среднее собственное время
    #       этапа по ВСЕМ трейсам (если этапа в трейсе нет — 0), порядок: по убыванию, затем по имени
    # TODO: llm_traces — трейсы, где prefix_hit известен (не None); prefix_hit_rate — доля True среди них (нет таких — 0.0)
    # TODO: queue_mean_s, prefill_mean_s, retry_mean_s — средние по всем трейсам; retry_rate — доля трейсов с retry_calls > 0
    ...


def stage_deltas(before: TraceProfile, after: TraceProfile) -> list[StageDelta]:
    # TODO: по объединению этапов обоих профилей (нет в профиле — 0 с); сортировка: по убыванию delta_s, затем по имени
    ...


def diagnose(before: TraceProfile, after: TraceProfile, config: DiagnosisConfig = DiagnosisConfig()) -> Diagnosis:
    # TODO: total_delta = Δ mean_total_s; d_queue / d_prefill / d_retry — Δ queue_mean_s / prefill_mean_s / retry_mean_s
    # TODO: prefix cache — причина, если у обоих профилей llm_traces > 0, доля попаданий упала не меньше чем на
    #       config.min_hit_drop, а cache_s = max(d_prefill, 0) + max(d_queue, 0) >= config.min_delta_s.
    #       Если при этом d_retry > 0 и частота ретраев почти не изменилась (|Δ retry_rate| <= config.max_retry_rate_shift),
    #       время ретраев «унаследовано» — прибавьте d_retry к cache_s
    # TODO: причины-симптомы queue_wait, prefill_length, retries: включаются при росте >= config.min_delta_s;
    #       при включённой причине prefix_cache у queue_wait и prefill_length explained_by = CAUSE_PREFIX_CACHE,
    #       у retries — только если время ретраев унаследовано
    # TODO: Cause(kind, delta_s, share = delta_s / total_delta (0.0, если total_delta <= 0), before, after, explained_by, detail);
    #       before/after у prefix_cache — доли попаданий, у остальных — секунды сигнала
    # TODO: сортировка: сначала причины без explained_by, затем по убыванию delta_s, затем по kind
    # TODO: p95_ratio = after.p95 / before.p95 (math.inf, если before.p95 <= 0);
    #       unexplained_s = total_delta - (d_queue + d_prefill + d_retry) (со знаком)
    ...


def compare_traces(before: Iterable[Trace], after: Iterable[Trace],
                   config: DiagnosisConfig = DiagnosisConfig()) -> Diagnosis:
    return diagnose(profile_traces(before, "before"), profile_traces(after, "after"), config)


def latency_gate_check(before: TraceProfile, after: TraceProfile,
                       policy: LatencyGatePolicy = LatencyGatePolicy()) -> GateCheck:
    # TODO: GateCheck(CHECK_LATENCY, passed, detail). Нарушения (все проверяются, а не первое найденное), в этом порядке:
    #       - min(before.n, after.n) < policy.min_traces -> строка, начинающаяся с REASON_INSUFFICIENT
    #       - before.p95_total_s > 0 и after.p95 / before.p95 > policy.max_p95_ratio (строго больше) -> REASON_P95_RATIO
    #       - обе llm_traces > 0 и падение prefix_hit_rate > policy.max_prefix_hit_drop (строго больше) -> REASON_PREFIX_DROP
    # TODO: detail при отказе — нарушения через "; " (каждое начинается с кода причины, затем ":" и числа);
    #       при успехе — любая краткая сводка. skipped всегда False
    ...


def apply_latency_check(decision: GateDecision, check: GateCheck) -> GateDecision:
    # TODO: проверка с таким именем уже есть в decision.checks -> ValueError
    # TODO: вернуть НОВЫЙ GateDecision (dataclasses.replace): checks + (check,). Пройденная проверка статус не меняет.
    #       Непройденная: status = DECISION_REJECTED, reasons += (f"{check.name}: {check.detail}",)
    ...


def collect_release_traces(*, n: int = 3000, seed: int = 1, traffic_seed: int = 11, load_factor: float = 1.0,
                           before_layout: str = "static_first",
                           after_layout: str = "dynamic_first") -> tuple[list[Trace], list[Trace]]:
    from app.production.testkit import INTERACTIVE_CLASSES, SimSystem, baseline, traffic

    requests = traffic(n=n, seed=traffic_seed)
    result = []
    for layout in (before_layout, after_layout):
        system = SimSystem(baseline().with_(prompt_layout=layout), seed=seed, load_factor=load_factor)
        outcomes = system.run(requests)
        result.append([o.trace for o in outcomes if o.request_class in INTERACTIVE_CLASSES and o.trace is not None])
    return result[0], result[1]


def render_diagnosis(diagnosis: Diagnosis) -> str:
    b, a = diagnosis.before, diagnosis.after
    lines = [f"p95: {b.p95_total_s:.2f} s -> {a.p95_total_s:.2f} s (x{diagnosis.p95_ratio:.2f}), "
             f"mean: {b.mean_total_s:.2f} s -> {a.mean_total_s:.2f} s"]
    for i, cause in enumerate(diagnosis.causes, 1):
        tag = f" (<- {cause.explained_by})" if cause.explained_by else ""
        lines.append(f"{i}. {cause.kind}{tag}: +{cause.delta_s:.2f} s ({cause.share:.0%}) {cause.detail}")
    lines.append(f"unexplained: {diagnosis.unexplained_s:+.2f} s")
    return "\n".join(lines)
