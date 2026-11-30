from __future__ import annotations

import math
from dataclasses import dataclass, field
from statistics import median
from typing import Any, Iterable, Mapping, Optional, Protocol, Sequence

from app.observability.tracing import (
    ATTR_INPUT_TOKENS,
    ATTR_OUTPUT_TOKENS,
    ATTR_REQUEST_MODEL,
    ATTR_SPAN_KIND,
    KIND_GENERATION,
    KIND_RETRIEVAL,
    KIND_ROUTING,
    KIND_TOOL,
    KIND_VALIDATION,
    KIND_OTHER,
    Span,
    Trace,
)
from app.routing.latency_budget import LatencyBudget
from app.routing.latency_metrics import (
    DEFAULT_BUCKETS,
    QUANTILES,
    UNKNOWN,
    LatencyHistogram,
    LatencyKey,
    min_samples_for_quantile,
)


__all__ = [
    "ATTR_STAGE",
    "ATTR_FIRST_TOKEN_TIME",
    "ATTR_CONTEXT_TOKENS",
    "STAGE_ROUTING",
    "STAGE_RETRIEVAL",
    "STAGE_RERANK",
    "STAGE_GENERATION",
    "STAGE_VALIDATION",
    "STAGE_TOOL",
    "STAGE_OTHER",
    "UNATTRIBUTED",
    "DEFAULT_CONTEXT_BOUNDS",
    "METRIC_TOTAL",
    "METRIC_TTFT",
    "DIM_ALL",
    "DIM_MODEL",
    "DIM_CONTEXT",
    "ALL_VALUE",
    "WILDCARD",
    "SLO_OK",
    "SLO_VIOLATED",
    "SLO_INSUFFICIENT",
    "mark_first_token",
    "stage_of",
    "union_length",
    "context_bucket",
    "stage_metric",
    "LatencyBreakdown",
    "extract_breakdown",
    "LatencyStore",
    "LatencySLO",
    "SLOResult",
    "SLOReport",
    "evaluate_slos",
    "slo_from_budget",
    "stage_baselines",
    "TailItem",
    "TailReport",
    "attribute_tail",
    "TailRate",
    "tail_rate_by_slice",
    "LatencyRecorderLike",
    "record_to_recorder",
]

# --- Атрибуты span, которые вводит этот модуль (tracing.py не меняется) ---
ATTR_STAGE = "app.stage"                          # явное имя этапа; перекрывает вывод из app.span.kind
ATTR_FIRST_TOKEN_TIME = "app.llm.first_token_time"  # момент первого токена, секунды epoch (часы трассировщика)
ATTR_CONTEXT_TOKENS = "app.context.tokens"        # размер контекста запроса (токены), ставится на корневой span

# --- Этапы ---
STAGE_ROUTING = "routing"
STAGE_RETRIEVAL = "retrieval"
STAGE_RERANK = "rerank"
STAGE_GENERATION = "generation"
STAGE_VALIDATION = "validation"
STAGE_TOOL = "tool"
STAGE_OTHER = "other"
UNATTRIBUTED = "unattributed"   # время запроса, не покрытое ни одним этапом

# Границы срезов по размеру контекста, токены: <=1000, <=4000, <=16000, >16000.
DEFAULT_CONTEXT_BOUNDS: tuple[int, ...] = (1000, 4000, 16000)

# --- Метрики и измерения ---
METRIC_TOTAL = "total"
METRIC_TTFT = "ttft"
DIM_ALL = "all"
DIM_MODEL = "model"
DIM_CONTEXT = "context"
DIMENSIONS = (DIM_ALL, DIM_MODEL, DIM_CONTEXT)
ALL_VALUE = "all"      # значение единственного «среза» измерения all
WILDCARD = "*"         # в SLO: проверить каждое значение измерения

# --- Статусы проверки SLO ---
SLO_OK = "ok"
SLO_VIOLATED = "violated"
SLO_INSUFFICIENT = "insufficient_data"

_KIND_TO_STAGE: dict[str, Optional[str]] = {
    KIND_ROUTING: STAGE_ROUTING,
    KIND_RETRIEVAL: STAGE_RETRIEVAL,
    KIND_GENERATION: STAGE_GENERATION,
    KIND_VALIDATION: STAGE_VALIDATION,
    KIND_TOOL: STAGE_TOOL,
    KIND_OTHER: STAGE_OTHER,
}


def stage_metric(stage: str) -> str:
    return f"stage:{stage}"


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def mark_first_token(span: Span, at: float) -> None:
    # TODO: записать момент первого токена в атрибут ATTR_FIRST_TOKEN_TIME.
    #       Повторный вызов ничего не меняет (побеждает первый момент), как и для завершённого span
    #       (set_attribute и так игнорирует завершённый)
    ...


def stage_of(span: Span) -> Optional[str]:
    # TODO: имя этапа span-а. Явный атрибут ATTR_STAGE (непустая строка) главнее; иначе по app.span.kind
    #       (ATTR_SPAN_KIND): routing/retrieval/generation/validation/tool/other -> одноимённый этап.
    #       Контейнеры request и agent_step, неизвестный и отсутствующий kind -> None (этап не учитывается:
    #       их время состоит из времени дочерних span-ов)
    ...


def union_length(intervals: Iterable[tuple[float, float]]) -> float:
    # TODO: суммарная длина ОБЪЕДИНЕНИЯ отрезков (start, end): перекрывающиеся части считаются один раз.
    #       Отрезки с end <= start игнорируются; пустой набор -> 0.0
    ...


def context_bucket(tokens: Optional[float], bounds: Sequence[int] = DEFAULT_CONTEXT_BOUNDS) -> str:
    # TODO: bounds — непустая строго возрастающая последовательность положительных чисел, иначе ValueError.
    #       tokens=None -> UNKNOWN; tokens < 0 -> ValueError.
    #       Метка: "<=B" для первой границы B >= tokens, иначе ">последняя_граница". Для (1000, 4000, 16000):
    #       500 -> "<=1000", 1000 -> "<=1000", 1001 -> "<=4000", 20000 -> ">16000"
    ...


@dataclass(frozen=True)
class LatencyBreakdown:
    """Задержка одного запроса, извлечённая из трассировки. Все времена — секунды."""

    trace_id: str
    total_s: float
    ttft_s: Optional[float] = None          # от начала запроса до первого токена; None — потока не было
    model_ttft_s: Optional[float] = None    # от начала generation-span до первого токена
    generation_s: Optional[float] = None    # от первого токена до конца generation (декодирование)
    tokens_per_s: Optional[float] = None    # (выходные токены - 1) / generation_s
    stages: dict[str, float] = field(default_factory=dict)
    unattributed_s: float = 0.0
    model: str = UNKNOWN
    input_tokens: int = 0
    output_tokens: int = 0
    context_tokens: Optional[int] = None
    context_bucket: str = UNKNOWN
    error: bool = False

    @property
    def effective_ttft_s(self) -> float:
        # Как у RequestTimer курса 5: ответ без потока — «первый токен» это конец ответа
        return self.ttft_s if self.ttft_s is not None else self.total_s

    def stage(self, name: str) -> float:
        return self.stages.get(name, 0.0)

    def slice_value(self, dimension: str) -> str:
        if dimension == DIM_ALL:
            return ALL_VALUE
        if dimension == DIM_MODEL:
            return self.model
        if dimension == DIM_CONTEXT:
            return self.context_bucket
        raise ValueError(f"unknown dimension: {dimension!r}")


def extract_breakdown(
    trace: Trace,
    *,
    context_bounds: Sequence[int] = DEFAULT_CONTEXT_BOUNDS,
) -> Optional[LatencyBreakdown]:
    # TODO: корень — trace.root. Нет корня или он не завершён -> None.
    #       total_s = end - start корня (не меньше 0).
    #       ЭТАПЫ: для каждого завершённого span-а, кроме корня, у которого stage_of(span) не None:
    #         интервал (start, end) обрезается по границам корня; время этапа = union_length интервалов
    #         этого этапа (параллельные span-ы и повторы не должны давать больше реального времени этапа).
    #         Этап с нулевой длиной всё равно попадает в stages со значением 0.0.
    #       unattributed_s = total_s - union_length ВСЕХ интервалов этапов (не меньше 0).
    #       GENERATION: берутся span-ы этапа generation (по возрастанию start_time).
    #         model — ATTR_REQUEST_MODEL первого из них, у которого он непустая строка, иначе UNKNOWN.
    #         input_tokens/output_tokens — суммы ATTR_INPUT_TOKENS/ATTR_OUTPUT_TOKENS (нечисловые значения
    #         и bool пропускаются, результат int).
    #         Первый токен: ATTR_FIRST_TOKEN_TIME (число), момент ограничивается отрезком span-а [start, end].
    #         Для ПЕРВОГО по времени span-а с таким атрибутом: ttft_s = max(0, момент - start корня),
    #         model_ttft_s = момент - start этого span-а.
    #         generation_s = сумма (end span-а - момент) по всем span-ам с первым токеном (None, если таких нет).
    #         tokens_per_s = сумма max(output_tokens - 1, 0) этих span-ов / generation_s, если оба > 0, иначе None.
    #       context_tokens — число из ATTR_CONTEXT_TOKENS корня, иначе максимум input_tokens generation-span-ов
    #       (если хотя бы у одного он есть), иначе None. context_bucket = context_bucket(context_tokens, context_bounds)
    #       error = trace.has_error
    ...


class LatencyStore:
    """Гистограммы задержек по метрикам и срезам: (метрика, измерение, значение) -> LatencyHistogram."""

    def __init__(self, bounds: Sequence[float] = DEFAULT_BUCKETS) -> None:
        self._bounds = tuple(bounds)
        self._hist: dict[tuple[str, str, str], LatencyHistogram] = {}
        self._errors = 0

    @property
    def errors(self) -> int:
        return self._errors

    def add(self, breakdown: LatencyBreakdown) -> bool:
        # TODO: запрос с ошибкой (breakdown.error) в гистограммы НЕ попадает (быстрый отказ занизил бы
        #       перцентили): увеличить счётчик errors и вернуть False.
        #       Иначе для срезов (all, "all"), (model, breakdown.model), (context, breakdown.context_bucket)
        #       записать в гистограммы: METRIC_TOTAL <- total_s; METRIC_TTFT <- effective_ttft_s;
        #       для каждого этапа из stages — stage_metric(этап) <- время этапа. Вернуть True
        ...

    def _observe(self, metric: str, dim: str, value: str, seconds: float) -> None:
        key = (metric, dim, value)
        hist = self._hist.get(key)
        if hist is None:
            hist = self._hist[key] = LatencyHistogram(self._bounds)
        hist.observe(seconds)

    def histogram(self, metric: str, dimension: str = DIM_ALL, value: str = ALL_VALUE) -> Optional[LatencyHistogram]:
        # TODO: гистограмма или None, если наблюдений не было
        ...

    def values(self, dimension: str) -> list[str]:
        # TODO: отсортированные значения измерения, по которым есть наблюдения METRIC_TOTAL;
        #       неизвестное измерение -> ValueError
        ...

    def count(self, dimension: str = DIM_ALL, value: str = ALL_VALUE) -> int:
        # TODO: число запросов в срезе (счётчик гистограммы METRIC_TOTAL); нет данных -> 0
        ...

    def percentiles(self, metric: str, dimension: str = DIM_ALL, value: str = ALL_VALUE) -> Optional[dict[str, Any]]:
        # TODO: None, если гистограммы нет. Иначе {"count": N, "mean": среднее, "p50": .., "p95": .., "p99": ..}
        #       (перцентили — LatencyHistogram.quantile, имена и доли — QUANTILES из latency_metrics)
        ...


@dataclass(frozen=True)
class LatencySLO:
    """Цель по задержке: перцентиль метрики не выше порога. value=WILDCARD — проверить каждое значение измерения."""

    name: str
    metric: str                      # METRIC_TOTAL, METRIC_TTFT или stage_metric(...)
    quantile: str                    # ключ QUANTILES: "p50" / "p95" / "p99"
    threshold_s: float
    dimension: str = DIM_ALL
    value: str = ALL_VALUE
    min_samples: Optional[int] = None  # None — min_samples_for_quantile(q)

    def __post_init__(self) -> None:
        if self.quantile not in QUANTILES:
            raise ValueError(f"unknown quantile: {self.quantile!r}")
        if not (self.threshold_s > 0) or not math.isfinite(self.threshold_s):
            raise ValueError("threshold_s must be > 0")
        if self.dimension not in DIMENSIONS:
            raise ValueError(f"unknown dimension: {self.dimension!r}")
        if self.min_samples is not None and self.min_samples < 1:
            raise ValueError("min_samples must be >= 1")


@dataclass(frozen=True)
class SLOResult:
    slo: str
    metric: str
    quantile: str
    dimension: str
    value: str
    threshold_s: float
    observed_s: Optional[float]
    count: int
    required_samples: int
    status: str

    @property
    def margin_s(self) -> Optional[float]:
        """Насколько наблюдение превышает порог (отрицательное — запас)."""
        return None if self.observed_s is None else self.observed_s - self.threshold_s

    def to_dict(self) -> dict[str, Any]:
        return {
            "slo": self.slo,
            "metric": self.metric,
            "quantile": self.quantile,
            "dimension": self.dimension,
            "value": self.value,
            "threshold_s": self.threshold_s,
            "observed_s": self.observed_s,
            "margin_s": self.margin_s,
            "count": self.count,
            "required_samples": self.required_samples,
            "status": self.status,
        }


@dataclass(frozen=True)
class SLOReport:
    results: tuple[SLOResult, ...] = ()

    @property
    def violations(self) -> tuple[SLOResult, ...]:
        return tuple(r for r in self.results if r.status == SLO_VIOLATED)

    @property
    def insufficient(self) -> tuple[SLOResult, ...]:
        return tuple(r for r in self.results if r.status == SLO_INSUFFICIENT)

    @property
    def ok(self) -> bool:
        """Нет нарушений. Срезы с недостатком данных — не нарушение, но и не «зелёный»: смотрите .insufficient."""
        return not self.violations

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "violations": len(self.violations),
            "insufficient": len(self.insufficient),
            "results": [r.to_dict() for r in self.results],
        }


def evaluate_slos(store: LatencyStore, slos: Iterable[LatencySLO]) -> SLOReport:
    # TODO: для каждого SLO (в порядке подачи) получить результаты по срезам:
    #         value == WILDCARD -> по одному результату на каждое store.values(dimension) (по возрастанию значения);
    #         иначе — один результат для (dimension, value).
    #       Для среза: required = slo.min_samples или min_samples_for_quantile(QUANTILES[slo.quantile]);
    #       p = store.percentiles(slo.metric, dimension, value); count = p["count"] или 0; observed = p[quantile] или None.
    #       Статус: count < required (в том числе нет данных) -> SLO_INSUFFICIENT;
    #               иначе observed > threshold_s -> SLO_VIOLATED (равенство — в норме); иначе SLO_OK.
    #       Данных нет -> observed_s=None, count=0
    ...


def slo_from_budget(
    budget: LatencyBudget,
    *,
    quantile: str = "p95",
    dimension: str = DIM_ALL,
    value: str = ALL_VALUE,
    prefix: str = "",
) -> tuple[LatencySLO, ...]:
    """SLO из бюджета задержки курса 5. Без раннего сигнала (ответ целиком) — только полное время."""
    name = f"{prefix}{{}}_{quantile}"
    total = LatencySLO(name.format("total"), METRIC_TOTAL, quantile, budget.total_s, dimension, value)
    if not budget.early_signal:
        return (total,)
    ttft = LatencySLO(name.format("ttft"), METRIC_TTFT, quantile, budget.ttft_s, dimension, value)
    return (ttft, total)


def stage_baselines(breakdowns: Iterable[LatencyBreakdown]) -> dict[str, float]:
    # TODO: «нормальное» время каждого этапа — МЕДИАНА (statistics.median) по запросам без ошибки,
    #       в которых этап есть. Псевдо-этап UNATTRIBUTED — медиана unattributed_s по всем таким запросам.
    #       Нет запросов -> {}
    ...


@dataclass(frozen=True)
class TailItem:
    trace_id: str
    total_s: float
    culprit: Optional[str]        # этап-виновник; None — ни один этап не превысил своей нормы
    excess_s: float               # на сколько секунд этап виновника выше нормы
    culprit_share: float          # доля превышения виновника среди всех превышений запроса, 0..1


@dataclass(frozen=True)
class TailReport:
    threshold_s: float
    total_count: int
    items: tuple[TailItem, ...] = ()   # хвостовые запросы, самые медленные первыми

    @property
    def tail_count(self) -> int:
        return len(self.items)

    @property
    def tail_share(self) -> float:
        return self.tail_count / self.total_count if self.total_count else 0.0

    @property
    def culprit_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for item in self.items:
            if item.culprit is not None:
                counts[item.culprit] = counts.get(item.culprit, 0) + 1
        return counts

    @property
    def top_culprit(self) -> Optional[str]:
        counts = self.culprit_counts
        if not counts:
            return None
        return min(counts, key=lambda stage: (-counts[stage], stage))

    def culprit_share(self, stage: str) -> float:
        """Доля хвостовых запросов, виновником которых назван этап."""
        return self.culprit_counts.get(stage, 0) / self.tail_count if self.tail_count else 0.0


def attribute_tail(
    breakdowns: Iterable[LatencyBreakdown],
    *,
    threshold_s: float,
    baselines: Optional[Mapping[str, float]] = None,
) -> TailReport:
    # TODO: учитываются только запросы без ошибки. threshold_s <= 0 -> ValueError.
    #       baselines по умолчанию — stage_baselines по всем учитываемым запросам.
    #       Хвост — запросы с total_s СТРОГО больше threshold_s.
    #       Для хвостового запроса превышение этапа = время этапа - baselines.get(этап, 0.0); рассматриваются
    #       этапы из stages и UNATTRIBUTED (unattributed_s). Положительные превышения суммируются;
    #       виновник — этап с наибольшим превышением (при равенстве — меньшее имя по алфавиту);
    #       culprit_share = превышение виновника / сумма положительных превышений.
    #       Нет положительных превышений -> culprit=None, excess_s=0.0, culprit_share=0.0.
    #       items отсортированы по total_s по убыванию (при равенстве — по trace_id)
    ...


@dataclass(frozen=True)
class TailRate:
    count: int
    tail_count: int

    @property
    def rate(self) -> float:
        return self.tail_count / self.count if self.count else 0.0


def tail_rate_by_slice(
    breakdowns: Iterable[LatencyBreakdown],
    *,
    threshold_s: float,
    dimension: str = DIM_CONTEXT,
) -> dict[str, TailRate]:
    # TODO: по запросам без ошибки: для каждого значения измерения — сколько запросов и сколько из них
    #       с total_s строго больше threshold_s. Неизвестное измерение -> ValueError; threshold_s <= 0 -> ValueError.
    #       Ключи словаря — по возрастанию значения
    ...


class LatencyRecorderLike(Protocol):
    def observe(self, key: LatencyKey, ttft_s: float, total_s: float) -> None: ...


def record_to_recorder(
    recorder: LatencyRecorderLike,
    breakdown: LatencyBreakdown,
    *,
    endpoint: str,
    path: str = UNKNOWN,
    request_class: str = UNKNOWN,
) -> bool:
    """Передаёт задержку запроса в LatencyRecorder курса 5, чтобы дашборды курса 5 и трейсы видели одни цифры."""
    if breakdown.error:
        return False
    key = LatencyKey(endpoint=endpoint, path=path, model=breakdown.model, request_class=request_class)
    recorder.observe(key, breakdown.effective_ttft_s, breakdown.total_s)
    return True
