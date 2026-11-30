from __future__ import annotations

import asyncio
import hashlib
import inspect
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Callable, Iterable, Mapping, Protocol, Sequence

from app.evaluation.cases import CaseResult, EvalCase, MetricScore
from app.evaluation.datasets import TextSanitizer
from app.evaluation.metrics import KIND_HUMAN, Metric, MetricRegistry, in_sample, normalize_text
from app.evaluation.runner import Scorer
from app.evaluation.slices import INTENT, RISK, UNKNOWN_SLICE, min_cases_for_halfwidth, wilson_interval

__all__ = [
    "ClockFn",
    "BASIS_UNIFORM",
    "BASIS_RISK",
    "BASIS_SLICE",
    "BASIS_NEW_SLICE",
    "BASIS_PRIORITY",
    "SKIP_NOT_SELECTED",
    "SKIP_BUDGET",
    "DIM_ALL",
    "KIND_PROPORTION",
    "KIND_MEAN",
    "TrafficRecord",
    "SamplingPolicy",
    "SamplingDecision",
    "SliceTracker",
    "known_slices_from_cases",
    "OnlineBudget",
    "OnlineSampler",
    "SamplerStats",
    "expected_evaluated",
    "rate_for_halfwidth",
    "online_metrics",
    "to_thread_scorer",
    "OnlineResult",
    "ResultSink",
    "InMemoryResultSink",
    "EvaluatorStats",
    "OnlineEvaluator",
    "WindowAggregate",
    "OnlineAggregator",
    "ProblemFinding",
    "find_problem_results",
    "CandidateBatch",
    "export_candidates",
]

ClockFn = Callable[[], float]

# Почему у запроса именно такая доля семплирования.
BASIS_UNIFORM = "uniform"
BASIS_RISK = "risk"
BASIS_SLICE = "slice"
BASIS_NEW_SLICE = "new_slice"
BASIS_PRIORITY = (BASIS_RISK, BASIS_SLICE, BASIS_NEW_SLICE)

# Почему запрос не попал в оценку.
SKIP_NOT_SELECTED = "not_selected"
SKIP_BUDGET = "budget_exceeded"

DIM_ALL = "all"
KIND_PROPORTION = "proportion"  # доля оценок с passed=True, интервал Уилсона
KIND_MEAN = "mean"              # среднее value, нормальное приближение, интервал обрезан до [0, 1]

DAY_S = 86400.0


def _need_text(value: Any, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{what} must be a non-empty string")
    return value


def _need_rate(value: float, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{what} must be within [0, 1]")
    return float(value)


# --------------------------------------------------------------------------
# Production-запрос и политика семплирования
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class TrafficRecord:
    """Один обслуженный запрос: то, что система уже ответила, плюс срезы и стоимость обслуживания."""

    trace_id: str
    query: str
    answer: str
    created_at: float
    slices: Mapping[str, str] = field(default_factory=dict)
    contexts: tuple[str, ...] = ()
    cost_rub: float = 0.0

    def __post_init__(self) -> None:
        _need_text(self.trace_id, "trace_id")
        _need_text(self.query, "query")
        if not isinstance(self.answer, str):
            raise TypeError("answer must be a string")
        if isinstance(self.contexts, str):
            raise TypeError("contexts must be a sequence of strings, not a string")
        if not isinstance(self.cost_rub, (int, float)) or not math.isfinite(self.cost_rub) or self.cost_rub < 0:
            raise ValueError("cost_rub must be a finite number >= 0")
        if not isinstance(self.created_at, (int, float)) or not math.isfinite(self.created_at):
            raise ValueError("created_at must be a finite number")
        for key, value in self.slices.items():
            _need_text(key, "slice name")
            _need_text(value, "slice value")
        object.__setattr__(self, "contexts", tuple(self.contexts))
        object.__setattr__(self, "slices", MappingProxyType(dict(self.slices)))


@dataclass(frozen=True)
class SamplingPolicy:
    base_rate: float = 0.02
    risk_rates: Mapping[str, float] = field(default_factory=lambda: {"high": 0.25, "medium": 0.05})
    slice_rates: Mapping[str, float] = field(default_factory=dict)  # значение среза -> доля
    new_slice_rate: float = 0.2
    new_slice_dimensions: tuple[str, ...] = (INTENT,)
    salt: str = "online-eval"

    def __post_init__(self) -> None:
        _need_rate(self.base_rate, "base_rate")
        _need_rate(self.new_slice_rate, "new_slice_rate")
        for name, rate in {**self.risk_rates, **self.slice_rates}.items():
            _need_rate(rate, f"rate for {name!r}")
        object.__setattr__(self, "risk_rates", MappingProxyType(dict(self.risk_rates)))
        object.__setattr__(self, "slice_rates", MappingProxyType(dict(self.slice_rates)))
        object.__setattr__(self, "new_slice_dimensions", tuple(self.new_slice_dimensions))

    def rate_for(self, record: TrafficRecord, tracker: "SliceTracker | None" = None) -> tuple[float, str]:
        """Доля семплирования запроса и её основание (BASIS_*)."""
        # TODO: начать с (base_rate, BASIS_UNIFORM)
        # TODO: кандидаты: risk_rates по record.slices[RISK] (BASIS_RISK); slice_rates по каждому
        #       значению среза запроса (BASIS_SLICE); new_slice_rate (BASIS_NEW_SLICE) для каждого
        #       среза из new_slice_dimensions, который tracker считает новым (tracker может быть None)
        # TODO: победитель — строго максимальная доля (ничья остаётся за прежним лучшим, то есть
        #       ничья с базовой долей — BASIS_UNIFORM); низкая доля никогда не опускает базовую
        ...


@dataclass(frozen=True)
class SamplingDecision:
    trace_id: str
    sampled: bool
    rate: float
    basis: str
    skipped: str = ""  # SKIP_NOT_SELECTED / SKIP_BUDGET, пусто если sampled
    reserved_rub: float = 0.0


class SliceTracker:
    """Помнит, когда впервые увидел значение среза. «Новый» срез — виден недавно и не известен оффлайн-набору."""

    def __init__(
        self,
        clock: ClockFn,
        *,
        new_for_s: float = 7 * DAY_S,
        known: Iterable[tuple[str, str]] = (),
    ) -> None:
        if new_for_s <= 0:
            raise ValueError("new_for_s must be > 0")
        self._clock = clock
        self._new_for_s = float(new_for_s)
        self._known = frozenset(known)
        self._first_seen: dict[tuple[str, str], float] = {}

    def observe(self, dimension: str, value: str) -> None:
        # TODO: запомнить время первого наблюдения (self._clock()); повторное наблюдение его не меняет
        ...

    def is_new(self, dimension: str, value: str) -> bool:
        # TODO: True, только если срез не входит в self._known, уже наблюдался
        #       и с первого наблюдения прошло строго меньше self._new_for_s секунд
        ...


def known_slices_from_cases(
    cases: Iterable[EvalCase], dimensions: Sequence[str] = (INTENT,)
) -> set[tuple[str, str]]:
    """Срезы, которые оффлайн-набор уже покрывает (готово)."""
    return {(dim, case.slices[dim]) for case in cases for dim in dimensions if dim in case.slices}


class OnlineBudget:
    """Бюджет online-оценки как доля стоимости трафика: за каждый рубль трафика можно потратить share рублей."""

    def __init__(self, share: float, estimate_rub: float, *, reserve_share: float = 0.5) -> None:
        if not 0.0 < share <= 1.0:
            raise ValueError("share must be within (0, 1]")
        if estimate_rub <= 0 or not math.isfinite(estimate_rub):
            raise ValueError("estimate_rub must be > 0")
        if not 0.0 <= reserve_share < 1.0:
            raise ValueError("reserve_share must be within [0, 1)")
        self.share = float(share)
        self.estimate_rub = float(estimate_rub)
        self.reserve_share = float(reserve_share)
        self.traffic_rub = 0.0
        self.spent_rub = 0.0

    @property
    def allowance_rub(self) -> float:
        return self.share * self.traffic_rub

    def observe_traffic(self, cost_rub: float) -> None:
        # TODO: cost_rub < 0 -> ValueError; иначе увеличить self.traffic_rub
        ...

    def can_spend(self, *, priority: bool) -> bool:
        # TODO: потолок = весь allowance_rub для priority и allowance_rub * (1 - reserve_share) для обычных
        #       (uniform) запросов; True, если spent_rub + estimate_rub укладывается в потолок
        #       (допуск на ошибку float: 1e-9)
        ...

    def spend(self) -> float:
        # TODO: записать трату одной оценки в spent_rub и вернуть estimate_rub
        ...

    @property
    def utilization(self) -> float:
        return self.spent_rub / self.allowance_rub if self.allowance_rub > 0 else 0.0


@dataclass
class SamplerStats:
    seen: int = 0
    sampled: int = 0
    skipped_budget: int = 0
    by_basis: Counter = field(default_factory=Counter)  # основание -> число отобранных


class OnlineSampler:
    def __init__(self, policy: SamplingPolicy, budget: OnlineBudget, tracker: SliceTracker) -> None:
        self.policy = policy
        self.budget = budget
        self.tracker = tracker
        self.stats = SamplerStats()

    def consider(self, record: TrafficRecord) -> SamplingDecision:
        # TODO: 1) stats.seen += 1; учесть стоимость запроса в бюджете (observe_traffic)
        # TODO: 2) показать tracker-у значения срезов из policy.new_slice_dimensions (observe) —
        #          и у тех запросов, которые потом не будут отобраны
        # TODO: 3) rate, basis = policy.rate_for(record, tracker)
        # TODO: 4) не отобран хэшем: in_sample(record.trace_id, rate, salt=policy.salt) == False ->
        #          SamplingDecision(..., sampled=False, skipped=SKIP_NOT_SELECTED)
        # TODO: 5) отобран, но бюджет не позволяет (can_spend(priority = basis != BASIS_UNIFORM)) ->
        #          skipped=SKIP_BUDGET, stats.skipped_budget += 1
        # TODO: 6) иначе spend(): sampled=True, reserved_rub=<трата>, stats.sampled += 1, stats.by_basis[basis] += 1
        ...


# --------------------------------------------------------------------------
# Планирование: сколько оценённых запросов даст срез
# --------------------------------------------------------------------------


def expected_evaluated(daily_requests: float, slice_share: float, rate: float, days: float) -> float:
    # TODO: daily_requests < 0 или days < 0 -> ValueError; slice_share и rate вне [0, 1] -> ValueError
    # TODO: ожидаемое число оценённых запросов среза: daily_requests * slice_share * rate * days
    ...


def rate_for_halfwidth(
    daily_requests: float,
    slice_share: float,
    days: float,
    half_width: float,
    *,
    p: float = 0.8,
    z: float = 1.96,
) -> float:
    """Доля семплирования среза, чтобы за days дней получить интервал с полушириной half_width."""
    # TODO: пул запросов среза = daily_requests * slice_share * days; пул <= 0 -> ValueError
    # TODO: нужное число оценок — min_cases_for_halfwidth(half_width, p=p, z=z) из slices.py
    # TODO: доля = нужно / пул, но не больше 1.0
    ...


# --------------------------------------------------------------------------
# Метрики и scorers
# --------------------------------------------------------------------------


def online_metrics(
    registry: MetricRegistry, *, max_cost: str | None = None, kinds: Iterable[str] | None = None
) -> list[Metric]:
    """Метрики, пригодные для живого трафика: без эталона и без человека."""
    # TODO: registry.select(kinds=..., max_cost=...), затем оставить метрики с spec.online_capable
    #       и без spec.kind == KIND_HUMAN; порядок регистрации сохраняется
    ...


def to_thread_scorer(scorer: Callable[[EvalCase, CaseResult], Any], *, name: str = "") -> Scorer:
    """Синхронный scorer (например, вызов судьи через sync-клиент) -> корутина в потоке, чтобы не блокировать event loop (готово)."""

    async def run(case: EvalCase, result: CaseResult) -> Any:
        return await asyncio.to_thread(scorer, case, result)

    run.__name__ = name or getattr(scorer, "name", None) or getattr(scorer, "__name__", "scorer")
    return run  # type: ignore[return-value]


# --------------------------------------------------------------------------
# Асинхронная оценка через очередь
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class OnlineResult:
    trace_id: str
    observed_at: float   # время запроса: по нему определяется окно
    evaluated_at: float  # время завершения оценки: позже, чем observed_at
    slices: Mapping[str, str]
    scores: tuple[MetricScore, ...]
    query: str
    answer: str
    contexts: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    cost_rub: float = 0.0
    basis: str = ""

    @property
    def ok(self) -> bool:
        return not self.errors

    def score(self, name: str) -> MetricScore | None:
        for item in self.scores:
            if item.name == name:
                return item
        return None

    def to_case_result(self) -> CaseResult:
        """Для экспорта оценок через общие инструменты (урок 5.2): case_id = trace_id (готово)."""
        return CaseResult(
            case_id=self.trace_id,
            output=self.answer,
            scores=self.scores,
            error="; ".join(self.errors),
            cost_rub=self.cost_rub,
            metadata={"contexts": list(self.contexts), "trace_id": self.trace_id},
        )


class ResultSink(Protocol):
    def add(self, result: OnlineResult) -> None: ...


class InMemoryResultSink:
    def __init__(self) -> None:
        self.results: list[OnlineResult] = []

    def add(self, result: OnlineResult) -> None:
        self.results.append(result)

    def for_trace(self, trace_id: str) -> OnlineResult | None:
        for result in self.results:
            if result.trace_id == trace_id:
                return result
        return None


@dataclass
class EvaluatorStats:
    submitted: int = 0
    evaluated: int = 0
    with_errors: int = 0
    dropped_full: int = 0
    sink_errors: int = 0


def _scorer_name(scorer: Any) -> str:
    return str(getattr(scorer, "name", None) or getattr(scorer, "__name__", type(scorer).__name__))


class OnlineEvaluator:
    """submit() не блокирует и не ждёт: запрос кладётся в ограниченную очередь, оценивают фоновые воркеры."""

    def __init__(
        self,
        scorers: Sequence[Scorer],
        sink: ResultSink,
        *,
        clock: ClockFn,
        concurrency: int = 4,
        max_queue: int = 1000,
        timeout_s: float | None = None,
        eval_cost_rub: float = 0.0,
    ) -> None:
        if concurrency < 1 or max_queue < 1:
            raise ValueError("concurrency and max_queue must be >= 1")
        if timeout_s is not None and timeout_s <= 0:
            raise ValueError("timeout_s must be > 0")
        self.scorers = tuple(scorers)
        self.sink = sink
        self.stats = EvaluatorStats()
        self._clock = clock
        self._concurrency = concurrency
        self._timeout_s = timeout_s
        self._eval_cost_rub = eval_cost_rub
        self._queue: asyncio.Queue[tuple[TrafficRecord, SamplingDecision]] = asyncio.Queue(maxsize=max_queue)
        self._workers: list[asyncio.Task[None]] = []

    @property
    def pending(self) -> int:
        return self._queue.qsize()

    def submit(self, record: TrafficRecord, decision: SamplingDecision) -> bool:
        # TODO: НЕ блокировать и не ждать: decision.sampled == False -> False; иначе put_nowait в очередь;
        #       очередь полна (asyncio.QueueFull) -> stats.dropped_full += 1 и False; успех -> stats.submitted += 1, True
        ...

    async def start(self) -> None:
        # TODO: запустить self._concurrency фоновых задач self._worker() (asyncio.create_task) и сохранить в
        #       self._workers; повторный start ничего не делает
        ...

    async def stop(self, *, drain: bool = True) -> None:
        # TODO: drain=True — дождаться опустошения очереди (self._queue.join()); затем отменить воркеры
        #       и дождаться их завершения (gather с return_exceptions=True); self._workers = []
        ...

    async def _worker(self) -> None:
        # TODO: бесконечный цикл: взять (record, decision) из очереди, await self._evaluate(...), передать
        #       результат в self.sink.add. Сбой sink -> stats.sink_errors += 1 (результат не считается оценённым);
        #       успех -> stats.evaluated += 1, а при result.errors ещё stats.with_errors += 1.
        #       Любое неожиданное исключение не убивает воркер (stats.with_errors += 1).
        #       task_done() вызывается для каждого элемента — в finally.
        ...

    async def _evaluate(self, record: TrafficRecord, decision: SamplingDecision) -> OnlineResult:
        # TODO: case = EvalCase(case_id=trace_id, input=query, tags=("online",), slices=dict(record.slices));
        #       produced = CaseResult(case_id=trace_id, output=answer,
        #                             metadata={"contexts": list(record.contexts), "trace_id": trace_id})
        # TODO: для каждого scorer: value = scorer(case, produced); awaitable -> await (при timeout_s —
        #       через asyncio.wait_for); MetricScore -> одна оценка, иначе последовательность оценок
        # TODO: asyncio.TimeoutError -> ошибка "scorer <имя>: timeout"; любое другое исключение ->
        #       "scorer <имя>: <Тип>: <сообщение>" (имя — _scorer_name(scorer)); остальные scorers продолжают работу
        # TODO: OnlineResult: observed_at = record.created_at, evaluated_at = self._clock(), slices, scores, query,
        #       answer, contexts, errors, cost_rub = self._eval_cost_rub, basis = decision.basis
        ...


# --------------------------------------------------------------------------
# Агрегаты по окнам времени
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class WindowAggregate:
    window_start: float
    window_end: float
    dimension: str  # DIM_ALL или имя среза
    value: str      # DIM_ALL или значение среза
    metric: str
    kind: str       # KIND_PROPORTION / KIND_MEAN
    n: int
    estimate: float
    ci_low: float
    ci_high: float
    n_results: int  # оценённых запросов в ячейке (окно × срез)
    n_failed: int   # из них с ошибкой оценщика
    spent_rub: float
    budget_used: float | None
    complete: bool

    def reliable(self, min_n: int = 30) -> bool:
        return self.n >= min_n

    def to_dict(self) -> dict[str, Any]:
        return {
            "window": [self.window_start, self.window_end],
            "slice": [self.dimension, self.value],
            "metric": self.metric,
            "kind": self.kind,
            "n": self.n,
            "estimate": self.estimate,
            "ci": [self.ci_low, self.ci_high],
            "n_results": self.n_results,
            "n_failed": self.n_failed,
            "spent_rub": self.spent_rub,
            "budget_used": self.budget_used,
            "complete": self.complete,
        }


def _mean_interval(values: Sequence[float], z: float) -> tuple[float, float, float]:
    n = len(values)
    mean = sum(values) / n
    if n < 2:
        return mean, 0.0, 1.0
    variance = sum((v - mean) ** 2 for v in values) / (n - 1)
    half = z * math.sqrt(variance / n)
    return mean, max(0.0, mean - half), min(1.0, mean + half)


class OnlineAggregator:
    def __init__(
        self,
        window_s: float,
        *,
        clock: ClockFn,
        dimensions: Sequence[str] = (INTENT, RISK),
        grace_s: float = 0.0,
        budget_share: float | None = None,
        z: float = 1.96,
    ) -> None:
        if window_s <= 0:
            raise ValueError("window_s must be > 0")
        if grace_s < 0:
            raise ValueError("grace_s must be >= 0")
        self.window_s = float(window_s)
        self.grace_s = float(grace_s)
        self.budget_share = budget_share
        self._clock = clock
        self._dimensions = tuple(dimensions)
        self._z = z
        self._results: list[OnlineResult] = []
        self._traffic_rub: dict[float, float] = defaultdict(float)

    def window_start(self, t: float) -> float:
        return math.floor(t / self.window_s) * self.window_s

    def add(self, result: OnlineResult) -> None:
        # TODO: сохранить результат в self._results
        ...

    def add_traffic(self, record: TrafficRecord) -> None:
        # TODO: прибавить record.cost_rub к стоимости трафика окна, в которое попал record.created_at
        ...

    def report(self, *, only_complete: bool = False) -> list[WindowAggregate]:
        # TODO: now = self._clock(). Результаты — в окна по observed_at (а не evaluated_at: оценка приходит позже)
        # TODO: окно завершено (complete), если end + grace_s <= now; only_complete=True оставляет только их
        # TODO: ячейки окна: (DIM_ALL, DIM_ALL) и по каждому dimension из self._dimensions значение среза
        #       результата (нет в slices -> UNKNOWN_SLICE)
        # TODO: в ячейке по каждой метрике (имя MetricScore): если у ВСЕХ оценок passed не None — доля passed,
        #       KIND_PROPORTION, интервал wilson_interval(успехи, n, self._z); иначе среднее value,
        #       KIND_MEAN, интервал _mean_interval(values, self._z). n — число оценок метрики
        # TODO: n_results — число оценённых запросов ячейки, n_failed — из них с errors; spent_rub — сумма
        #       cost_rub результатов ОКНА; budget_used = spent_rub / (budget_share * стоимость трафика окна),
        #       None, если budget_share не задан или трафик окна неизвестен/нулевой
        # TODO: порядок строк: окна по возрастанию, внутри окна (DIM_ALL, DIM_ALL) первой, затем срезы по
        #       (dimension, value), метрики по имени
        ...


# --------------------------------------------------------------------------
# Проблемные запросы -> кандидаты в eval-датасет
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ProblemFinding:
    result: OnlineResult
    failed_metrics: tuple[str, ...]
    user_negative: bool

    @property
    def severity(self) -> int:
        return len(self.failed_metrics) + (1 if self.user_negative else 0)


def find_problem_results(
    results: Iterable[OnlineResult],
    *,
    thresholds: Mapping[str, float] | None = None,
    negative_trace_ids: Iterable[str] = (),
) -> list[ProblemFinding]:
    """Результаты с проваленной метрикой или негативной реакцией пользователя, самые тяжёлые первыми."""
    # TODO: проблемная оценка — passed is False; либо passed is None, для метрики задан порог в thresholds
    #       и value < порога. Ошибки оценщика (result.errors) сами по себе проблемой качества не считаются
    # TODO: user_negative — trace_id в negative_trace_ids; результат попадает в выдачу, если есть
    #       проваленные метрики или user_negative
    # TODO: ProblemFinding(result, failed_metrics (уникальные, отсортированные), user_negative)
    # TODO: сортировка: severity по убыванию, затем observed_at, затем trace_id по возрастанию
    ...


@dataclass(frozen=True)
class CandidateBatch:
    candidates: tuple[EvalCase, ...]
    skipped_duplicate: int = 0
    skipped_sanitizer: int = 0
    skipped_slice_cap: int = 0


def _sanitize(text: str, sanitizer: TextSanitizer, mode: str, counts: Counter) -> str:
    if not text:
        return text
    cleaned, matches = sanitizer.sanitize(text, mode)
    counts.update(str(getattr(m, "pii_type", "unknown")) for m in matches)
    return cleaned


def export_candidates(
    findings: Iterable[ProblemFinding],
    *,
    sanitizer: TextSanitizer,
    existing_cases: Iterable[EvalCase] = (),
    mode: str = "mask",
    limit: int | None = None,
    max_per_slice: int | None = None,
    slice_dimension: str = INTENT,
) -> CandidateBatch:
    # TODO: для каждой находки по порядку; если задан limit и кандидатов уже limit — остановиться
    # TODO: обезличить query и answer через _sanitize(...); любое исключение санитайзера — пропуск
    #       (skipped_sanitizer += 1): без обезличивания в набор не попадает ничего (fail closed);
    #       пустой после обезличивания запрос — тоже skipped_sanitizer
    # TODO: дубликат — normalize_text(обезличенный query) уже есть среди existing_cases или среди ранее
    #       принятых кандидатов -> skipped_duplicate
    # TODO: лимит max_per_slice на значение result.slices[slice_dimension] (нет -> UNKNOWN_SLICE) -> skipped_slice_cap
    # TODO: EvalCase: case_id = "online-" + первые 12 hex sha256(trace_id), input = обезличенный запрос,
    #       reference_answer пуст, tags = ("online", "candidate") + "failed:<метрика>" для каждой проваленной
    #       (+ "user_negative"), slices = dict(result.slices);
    #       metadata: source="online", trace_id, observed_at, failed_metrics (list), scores ({имя: value}),
    #       known_bad_answer (обезличенный ответ), needs_reference=True, user_negative=True (если есть),
    #       pii_redacted ({тип: число}, если что-то найдено)
    # TODO: CandidateBatch(tuple(кандидаты), skipped_duplicate, skipped_sanitizer, skipped_slice_cap)
    ...
