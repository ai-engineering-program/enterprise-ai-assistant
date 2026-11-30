from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from typing import Any, Callable, Collection, Iterable, Mapping, Optional, Protocol, Sequence

from app.economics.token_ledger import STAGE_GENERATION, STAGES, TokenEntry
from app.observability.tracing import (
    ATTR_COST_RUB,
    ATTR_INPUT_TOKENS,
    ATTR_OUTPUT_TOKENS,
    ATTR_PROMPT_NAME,
    ATTR_PROMPT_VERSION,
    ATTR_REQUEST_MODEL,
    ATTR_RESPONSE_MODEL,
    ATTR_SPAN_KIND,
    KIND_OTHER,
    STATUS_ERROR,
    Span,
    Trace,
)
from app.structured.retry import OUTCOME_FAILED, OUTCOME_OK


__all__ = [
    "ATTR_TENANT",
    "ATTR_USER",
    "ATTR_FEATURE",
    "ATTR_WORKLOAD",
    "ATTR_CACHED_INPUT_TOKENS",
    "ATTR_LEDGER_STAGE",
    "WORKLOAD_USER",
    "WORKLOAD_EVAL",
    "WORKLOAD_AGENT",
    "WORKLOAD_BATCH",
    "WORKLOADS",
    "UNKNOWN",
    "DIM_TENANT",
    "DIM_USER",
    "DIM_FEATURE",
    "DIM_MODEL",
    "DIM_STAGE",
    "DIM_PROMPT_VERSION",
    "DIM_WORKLOAD",
    "DIMENSIONS",
    "COST_SPAN",
    "COST_ESTIMATED",
    "COST_MISSING",
    "PriceFn",
    "UsageRecord",
    "UsageTotals",
    "UsageReport",
    "usage_from_trace",
    "usage_from_traces",
    "aggregate",
    "LedgerLike",
    "fill_ledger",
    "UsageCollector",
    "STATUS_RECON_OK",
    "STATUS_UNDERCOUNT",
    "STATUS_OVERCOUNT",
    "STATUS_NOT_BILLED",
    "STATUS_UNTRACKED",
    "ProviderUsage",
    "ReconciliationLine",
    "Reconciliation",
    "reconcile",
    "ANOMALY_SPIKE",
    "ANOMALY_DROP",
    "ANOMALY_NEW_SERIES",
    "SEVERITY_WARNING",
    "SEVERITY_CRITICAL",
    "DetectorConfig",
    "DEFAULT_DETECTOR",
    "Anomaly",
    "CostSeries",
    "bucket_costs",
    "median_mad",
    "baseline_windows",
    "detect_anomalies",
    "scan_windows",
    "Contributor",
    "drill_down",
]

# --- Атрибуты атрибуции (наши, в пространстве app.*; tracing.py не меняем) ---
ATTR_TENANT = "app.tenant.id"                          # подразделение / корпоративный клиент
ATTR_USER = "app.user.id"                              # ПСЕВДОНИМ пользователя, не имя и не e-mail
ATTR_FEATURE = "app.feature"                           # фича продукта: "support_chat", "contract_qa", ...
ATTR_WORKLOAD = "app.workload"                         # вид нагрузки: WORKLOADS
ATTR_CACHED_INPUT_TOKENS = "app.usage.cached_input_tokens"
ATTR_LEDGER_STAGE = "app.usage.ledger_stage"           # этап для TokenLedger (STAGES); нет — generation

WORKLOAD_USER = "user"      # живой пользовательский трафик
WORKLOAD_EVAL = "eval"      # прогоны оценки (golden set, LLM-as-judge)
WORKLOAD_AGENT = "agent"    # фоновые агентные прогоны
WORKLOAD_BATCH = "batch"    # пакетная обработка
WORKLOADS = (WORKLOAD_USER, WORKLOAD_EVAL, WORKLOAD_AGENT, WORKLOAD_BATCH)

UNKNOWN = "unknown"  # значение измерения, которого нет ни в span, ни у его предков

# --- Измерения агрегации ---
DIM_TENANT = "tenant"
DIM_USER = "user"
DIM_FEATURE = "feature"
DIM_MODEL = "model"
DIM_STAGE = "stage"                  # вид span (app.span.kind): retrieval, generation, agent_step, ...
DIM_PROMPT_VERSION = "prompt_version"  # name@version
DIM_WORKLOAD = "workload"
DIMENSIONS = (
    DIM_TENANT,
    DIM_USER,
    DIM_FEATURE,
    DIM_MODEL,
    DIM_STAGE,
    DIM_PROMPT_VERSION,
    DIM_WORKLOAD,
)

# --- Откуда взята стоимость записи ---
COST_SPAN = "span"            # атрибут app.cost_rub самого span
COST_ESTIMATED = "estimated"  # посчитана по прайсу (price_fn) из токенов
COST_MISSING = "missing"      # цены нет: стоимость 0.0, запись нужно доделать

_INHERITED_ATTRS = (ATTR_TENANT, ATTR_USER, ATTR_FEATURE, ATTR_WORKLOAD)

# (модель, входные токены, выходные токены, кешированные входные) -> рубли.
# Сигнатуре соответствует CostCalculator.cost из app/routing/cost.py (курс 5).
PriceFn = Callable[[str, int, int, int], float]

_ROUND = 6


@dataclass(frozen=True)
class UsageRecord:
    """Один LLM-вызов с атрибуцией. Строится из span-а; один span — одна запись."""

    trace_id: str
    span_id: str
    time: float                          # start_time span-а (секунды epoch)
    tenant: str = UNKNOWN
    user: str = UNKNOWN
    feature: str = UNKNOWN
    workload: str = UNKNOWN
    model: str = UNKNOWN
    stage: str = KIND_OTHER              # вид span-а
    prompt_name: str = UNKNOWN
    prompt_version: str = UNKNOWN
    input_tokens: int = 0                # ВСЕ входные токены, включая кешированные
    output_tokens: int = 0
    cached_input_tokens: int = 0
    cost_rub: float = 0.0
    cost_source: str = COST_SPAN
    failed: bool = False                 # span закрыт со статусом error
    complete: bool = True                # False: у span-а не хватило одного из полей токенов
    ledger_stage: str = STAGE_GENERATION

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def dimension(self, name: str) -> str:
        if name == DIM_TENANT:
            return self.tenant
        if name == DIM_USER:
            return self.user
        if name == DIM_FEATURE:
            return self.feature
        if name == DIM_MODEL:
            return self.model
        if name == DIM_STAGE:
            return self.stage
        if name == DIM_PROMPT_VERSION:
            return f"{self.prompt_name}@{self.prompt_version}"
        if name == DIM_WORKLOAD:
            return self.workload
        raise ValueError(f"unknown dimension: {name!r}")

    def to_entry(self) -> TokenEntry:
        # TODO: собрать TokenEntry (app/economics/token_ledger.py): contract_id = "prompt_name@prompt_version",
        # TODO: stage = ledger_stage, model, input/output/cached_input_tokens, cost_rub как в записи
        # TODO: outcome = OUTCOME_FAILED, если запись failed, иначе OUTCOME_OK
        # TODO: request_id = trace_id; tenant и user — как в записи
        ...


@dataclass
class UsageTotals:
    calls: int = 0
    requests: int = 0                    # число различных trace_id
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    cost_rub: float = 0.0
    estimated_calls: int = 0             # вызовов, чья стоимость не из span (estimated или missing)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def cost_per_request(self) -> float:
        return self.cost_rub / self.requests if self.requests else 0.0

    @property
    def cached_share(self) -> float:
        return self.cached_input_tokens / self.input_tokens if self.input_tokens else 0.0


@dataclass
class UsageReport:
    by: tuple[str, ...]
    groups: dict[tuple[str, ...], UsageTotals] = field(default_factory=dict)
    total: UsageTotals = field(default_factory=UsageTotals)

    def top(self, n: int = 5) -> list[tuple[tuple[str, ...], UsageTotals]]:
        ranked = sorted(self.groups.items(), key=lambda kv: (-kv[1].cost_rub, kv[0]))
        return ranked[: max(n, 0)]

    def share(self, key: tuple[str, ...]) -> float:
        group = self.groups.get(key)
        if group is None or not self.total.cost_rub:
            return 0.0
        return group.cost_rub / self.total.cost_rub


# ---------------------------------------------------------------------------------------------------
# Часть 1. Учёт из spans


def usage_from_trace(trace: Trace, *, price_fn: Optional[PriceFn] = None) -> list[UsageRecord]:
    # TODO: по trace.spans (порядок сохранить); завершённые span-ы (is_ended) с токенами -> UsageRecord
    # TODO: пропускать span, если он не завершён ИЛИ у него нет ни ATTR_INPUT_TOKENS, ни ATTR_OUTPUT_TOKENS
    # TODO: один из двух атрибутов токенов отсутствует -> он считается 0, запись complete=False;
    #       ноль (output_tokens=0) — это значение, а не отсутствие
    # TODO: отрицательные токены, отрицательная стоимость, cached_input_tokens > input_tokens -> ValueError
    # TODO: tenant/user/feature/workload: своё значение span-а, иначе ближайший предок по parent_id внутри трассировки
    #       (до корня), иначе UNKNOWN; пустая строка = отсутствие; цикл по parent_id не должен зависать
    # TODO: model = response_model, иначе request_model, иначе UNKNOWN; stage = app.span.kind или KIND_OTHER;
    #       prompt_name/prompt_version из атрибутов или UNKNOWN; time = start_time
    # TODO: стоимость: есть app.cost_rub (даже 0.0) -> COST_SPAN; иначе price_fn и известная модель ->
    #       price_fn(model, input, output, cached), COST_ESTIMATED; иначе 0.0 и COST_MISSING; рубли округлять до 6 знаков
    # TODO: failed = статус span-а STATUS_ERROR; ledger_stage = атрибут ATTR_LEDGER_STAGE, если он входит в STAGES,
    #       иначе STAGE_GENERATION
    ...


def usage_from_traces(traces: Iterable[Trace], *, price_fn: Optional[PriceFn] = None) -> list[UsageRecord]:
    # TODO: usage_from_trace по каждой трассировке; повторы одной пары (trace_id, span_id) отбросить (побеждает первая)
    ...


def aggregate(
    records: Iterable[UsageRecord],
    by: Sequence[str] = (DIM_TENANT,),
    *,
    where: Optional[Mapping[str, str]] = None,
) -> UsageReport:
    # TODO: by пустой, измерение (в by или в where) не из DIMENSIONS -> ValueError
    # TODO: where — {измерение: значение}: в отчёт попадают только записи, у которых ВСЕ условия совпали
    # TODO: ключ группы — кортеж значений record.dimension(name) по by; для каждой группы и для total:
    #       calls, input/output/cached токены, cost_rub, estimated_calls (cost_source != COST_SPAN)
    # TODO: requests = число РАЗНЫХ trace_id (а не вызовов) — отдельно для каждой группы и для total
    # TODO: cost_rub группы и total округлить до 6 знаков
    ...


class LedgerLike(Protocol):
    """TokenLedger из app/economics/token_ledger.py (курс 6) удовлетворяет этому протоколу."""

    def add(self, entry: TokenEntry) -> TokenEntry: ...


def fill_ledger(ledger: LedgerLike, records: Iterable[UsageRecord]) -> int:
    # TODO: для каждой записи ledger.add(record.to_entry()); вернуть число добавленных записей
    ...


class UsageCollector:
    """TraceSink (метод export): складывает записи об использовании из каждой выгруженной трассировки.

    Помните: Tracer выгружает только семплированные трассировки. Для точного учёта collector нужно
    кормить ВСЕМИ трассировками (отдельный путь вне семплирования), а не только sink-ом выгрузки.
    """

    def __init__(self, *, price_fn: Optional[PriceFn] = None, ledger: Optional[LedgerLike] = None) -> None:
        self._price_fn = price_fn
        self._ledger = ledger
        self._records: list[UsageRecord] = []

    @property
    def records(self) -> tuple[UsageRecord, ...]:
        return tuple(self._records)

    def export(self, trace: Trace) -> None:
        new = usage_from_trace(trace, price_fn=self._price_fn)
        self._records.extend(new)
        if self._ledger is not None:
            fill_ledger(self._ledger, new)


# ---------------------------------------------------------------------------------------------------
# Часть 2. Сверка со счётом провайдера

STATUS_RECON_OK = "ok"
STATUS_UNDERCOUNT = "undercount"   # мы насчитали меньше счёта: часть вызовов не попала в учёт
STATUS_OVERCOUNT = "overcount"     # мы насчитали больше счёта: неверный прайс или дубли
STATUS_NOT_BILLED = "not_billed"   # у нас есть модель, провайдер её не выставил (алиас, другая модель)
STATUS_UNTRACKED = "untracked"     # провайдер выставил модель, у нас по ней ничего нет


@dataclass(frozen=True)
class ProviderUsage:
    """Строка выгрузки провайдера по одной модели за период."""

    input_tokens: int
    output_tokens: int
    cost_rub: float


@dataclass(frozen=True)
class ReconciliationLine:
    model: str
    our_tokens: int
    provider_tokens: int
    our_rub: float
    provider_rub: float
    gap_rub: float                 # our_rub - provider_rub (отрицательный — недоучёт)
    gap_share: Optional[float]     # gap_rub / provider_rub; None, если provider_rub == 0
    status: str


@dataclass(frozen=True)
class Reconciliation:
    lines: tuple[ReconciliationLine, ...]
    tolerance: float

    @property
    def total_our_rub(self) -> float:
        return round(sum(line.our_rub for line in self.lines), _ROUND)

    @property
    def total_provider_rub(self) -> float:
        return round(sum(line.provider_rub for line in self.lines), _ROUND)

    @property
    def coverage(self) -> Optional[float]:
        provider = self.total_provider_rub
        return self.total_our_rub / provider if provider else None

    @property
    def unattributed_rub(self) -> float:
        return round(self.total_provider_rub - self.total_our_rub, _ROUND)

    @property
    def problems(self) -> tuple[ReconciliationLine, ...]:
        return tuple(line for line in self.lines if line.status != STATUS_RECON_OK)

    @property
    def ok(self) -> bool:
        return not self.problems


def reconcile(
    records: Iterable[UsageRecord],
    provider: Mapping[str, ProviderUsage],
    *,
    tolerance: float = 0.05,
) -> Reconciliation:
    # TODO: tolerance < 0 -> ValueError
    # TODO: наш расход по моделям — aggregate(records, (DIM_MODEL,)); строки для объединения моделей наших и провайдера,
    #       отсортированные по имени модели
    # TODO: our_tokens = input+output; provider_tokens = input+output провайдера; рубли округлять до 6 знаков
    # TODO: gap_rub = our_rub - provider_rub; gap_share = gap_rub / provider_rub (None, если provider_rub == 0)
    # TODO: статус: модели нет у провайдера -> STATUS_NOT_BILLED; нет у нас -> STATUS_UNTRACKED;
    #       gap_share is None -> OK при our_rub == 0, иначе STATUS_OVERCOUNT;
    #       |gap_share| <= tolerance -> STATUS_RECON_OK (граница включительно);
    #       gap_share < 0 -> STATUS_UNDERCOUNT; иначе STATUS_OVERCOUNT
    ...


# ---------------------------------------------------------------------------------------------------
# Часть 3. Детектор аномалий расхода

ANOMALY_SPIKE = "spike"
ANOMALY_DROP = "drop"
ANOMALY_NEW_SERIES = "new_series"
SEVERITY_WARNING = "warning"
SEVERITY_CRITICAL = "critical"

_MAD_TO_SIGMA = 1.4826  # для нормального распределения sigma ~ 1.4826 * MAD
_SECONDS_IN_MONTH = 30 * 86400


@dataclass(frozen=True)
class DetectorConfig:
    window_s: float = 3600.0        # размер окна агрегации
    baseline_samples: int = 24      # сколько прошлых окон берём в baseline
    season: int = 1                 # шаг между окнами baseline: 1 — подряд; 24 при часовых окнах — «тот же час вчера»
    min_history: int = 6            # меньше окон истории — серия считается новой
    k: float = 6.0                  # порог в «робастных сигмах»
    rel_floor: float = 0.1          # минимальный масштаб: доля от median (защита от MAD = 0)
    abs_floor_rub: float = 1.0      # минимальный масштаб в рублях
    min_excess_rub: float = 50.0    # отклонение меньше этой суммы не интересно, каким бы ни был score
    new_series_rub: float = 200.0   # у серии без истории алерт — только за окно дороже этой суммы
    critical_factor: float = 2.0    # critical: score >= k * factor (spike) или value >= new_series_rub * factor

    def __post_init__(self) -> None:
        if self.window_s <= 0:
            raise ValueError("window_s must be > 0")
        if self.baseline_samples < 1 or self.season < 1:
            raise ValueError("baseline_samples and season must be >= 1")
        if not 1 <= self.min_history <= self.baseline_samples:
            raise ValueError("min_history must be in [1, baseline_samples]")
        if self.k <= 0 or self.critical_factor < 1:
            raise ValueError("k must be > 0 and critical_factor >= 1")
        if min(self.rel_floor, self.abs_floor_rub, self.min_excess_rub, self.new_series_rub) < 0:
            raise ValueError("floors and thresholds must be >= 0")


DEFAULT_DETECTOR = DetectorConfig()


@dataclass(frozen=True)
class Anomaly:
    """Структурированный результат детектора: его же читает quality_alerts.py (урок 5.5)."""

    key: tuple[str, ...]
    dims: tuple[str, ...]
    window: int
    window_start: float
    window_s: float
    kind: str                      # ANOMALY_*
    severity: str                  # SEVERITY_*
    value: float                   # расход окна, рубли
    baseline: float                # median baseline, рубли
    scale: Optional[float]         # масштаб (робастная сигма); None для new_series
    score: Optional[float]         # (value - baseline) / scale; None для new_series
    history: int                   # сколько окон истории участвовало
    reason: str

    @property
    def labels(self) -> dict[str, str]:
        return dict(zip(self.dims, self.key))

    @property
    def excess_rub(self) -> float:
        return round(self.value - self.baseline, _ROUND)

    @property
    def projected_monthly_rub(self) -> float:
        """Сколько за 30 суток добавит такой темп расхода сверх baseline (для drop — 0)."""
        if self.excess_rub <= 0:
            return 0.0
        return round(self.excess_rub * _SECONDS_IN_MONTH / self.window_s, 2)

    def to_dict(self) -> dict[str, Any]:
        return {
            "labels": self.labels,
            "window": self.window,
            "window_start": self.window_start,
            "window_s": self.window_s,
            "kind": self.kind,
            "severity": self.severity,
            "value": self.value,
            "baseline": self.baseline,
            "scale": self.scale,
            "score": self.score,
            "history": self.history,
            "excess_rub": self.excess_rub,
            "projected_monthly_rub": self.projected_monthly_rub,
            "reason": self.reason,
        }


CostSeries = dict[tuple[str, ...], dict[int, float]]


def bucket_costs(
    records: Iterable[UsageRecord],
    by: Sequence[str] = (DIM_TENANT, DIM_FEATURE),
    window_s: float = 3600.0,
    *,
    where: Optional[Mapping[str, str]] = None,
) -> CostSeries:
    # TODO: window_s <= 0, by пустой или с неизвестным измерением (в by или в where) -> ValueError
    # TODO: окно = math.floor(record.time / window_s); where — как в aggregate
    # TODO: series[key][window] = сумма cost_rub, округлённая до 6 знаков
    ...


def median_mad(values: Sequence[float]) -> tuple[float, float]:
    # TODO: пустой список -> (0.0, 0.0); иначе медиана и MAD = медиана |x - медиана| (statistics.median)
    ...


def baseline_windows(window: int, config: DetectorConfig = DEFAULT_DETECTOR) -> list[int]:
    return [window - config.season * j for j in range(1, config.baseline_samples + 1)]


def detect_anomalies(
    series: Mapping[tuple[str, ...], Mapping[int, float]],
    window: int,
    config: DetectorConfig = DEFAULT_DETECTOR,
    *,
    flagged: Optional[Mapping[tuple[str, ...], Collection[int]]] = None,
    dims: Sequence[str] = (DIM_TENANT, DIM_FEATURE),
) -> list[Anomaly]:
    # TODO: для каждого ключа series (в отсортированном порядке); пустые серии пропускать
    # TODO: first = номер первого окна серии; окна истории = baseline_windows(window, config), у которых
    #       w >= first и w не входит в flagged[key]; значение отсутствующего окна = 0.0 (нет данных = нет расхода)
    # TODO: value = расход текущего окна (нет — 0.0); history = число окон истории
    # TODO: history < config.min_history: если value < new_series_rub — пропустить; иначе ANOMALY_NEW_SERIES
    #       (baseline = медиана истории или 0.0, scale=None, score=None); severity CRITICAL при
    #       value >= new_series_rub * critical_factor, иначе WARNING
    # TODO: иначе med, mad = median_mad(history); scale = max(1.4826 * mad, rel_floor * med, abs_floor_rub);
    #       score = (value - med) / scale
    # TODO: score > k и value - med >= min_excess_rub -> ANOMALY_SPIKE (CRITICAL при score >= k * critical_factor);
    #       score < -k и med - value >= min_excess_rub -> ANOMALY_DROP (WARNING); иначе аномалии нет
    # TODO: window_start = window * window_s; value/baseline/scale округлять до 6 знаков, score — до 4; reason — по-русски
    # TODO: результат отсортировать по (-abs(excess_rub), key)
    ...


def scan_windows(
    series: Mapping[tuple[str, ...], Mapping[int, float]],
    windows: Iterable[int],
    config: DetectorConfig = DEFAULT_DETECTOR,
    *,
    dims: Sequence[str] = (DIM_TENANT, DIM_FEATURE),
) -> list[Anomaly]:
    # TODO: окна — уникальные, по возрастанию; для каждого вызвать detect_anomalies с накопленным flagged
    # TODO: окно, в котором ключ дал аномалию, добавить в flagged[key] — оно не должно «растворить» baseline
    # TODO: вернуть все аномалии в порядке окон
    ...


@dataclass(frozen=True)
class Contributor:
    key: tuple[str, ...]
    cost_rub: float
    share: float          # доля от расхода окна по ключу аномалии


def drill_down(
    records: Iterable[UsageRecord],
    anomaly: Anomaly,
    *,
    by: Sequence[str] = (DIM_USER, DIM_MODEL, DIM_STAGE),
    top: int = 3,
) -> list[Contributor]:
    # TODO: взять записи окна аномалии: window_start <= time < window_start + window_s
    # TODO: оставить записи ключа аномалии (dims -> key), агрегировать по by (aggregate с where)
    # TODO: top групп по стоимости (UsageReport.top); share = cost_rub / расход всего окна по ключу (0.0 при нуле)
    ...
