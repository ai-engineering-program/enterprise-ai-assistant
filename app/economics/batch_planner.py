from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Protocol, Sequence


__all__ = [
    "MODE_SYNC", "MODE_BATCH", "DEST_BATCH", "DEST_SYNC", "DEST_DEAD_LETTER",
    "REASON_BATCH_CHEAPER", "REASON_NO_PROFILE", "REASON_PII_BLOCKED", "REASON_DEADLINE_PASSED",
    "REASON_DEADLINE_TIGHT", "REASON_SAVING_TOO_SMALL", "REASON_ATTEMPTS_EXHAUSTED",
    "STATUS_SUCCEEDED", "STATUS_ERRORED", "STATUS_EXPIRED", "STATUS_CANCELED",
    "FAILURE_MISSING", "FAILURE_INVALID",
    "CostFn", "Validator", "BatchTask", "BatchProfile", "PlannerConfig", "TaskDecision", "Batch", "BatchSplit",
    "BatchItemResult", "RetryDecision", "BatchOutcome", "SavingsReport",
    "batch_lead_time_s", "expected_cached_tokens", "task_costs", "decide", "plan_tasks",
    "sync_duration_s", "split_into_batches", "process_results", "build_report",
]

MODE_SYNC = "sync"
MODE_BATCH = "batch"
DEST_BATCH = "batch"
DEST_SYNC = "sync"
DEST_DEAD_LETTER = "dead_letter"

REASON_BATCH_CHEAPER = "batch_cheaper"
REASON_NO_PROFILE = "no_batch_profile"
REASON_PII_BLOCKED = "pii_not_allowed"
REASON_DEADLINE_PASSED = "deadline_passed"
REASON_DEADLINE_TIGHT = "deadline_too_tight"
REASON_SAVING_TOO_SMALL = "saving_too_small"
REASON_ATTEMPTS_EXHAUSTED = "attempts_exhausted"

STATUS_SUCCEEDED = "succeeded"
STATUS_ERRORED = "errored"
STATUS_EXPIRED = "expired"
STATUS_CANCELED = "canceled"

FAILURE_MISSING = "missing"
FAILURE_INVALID = "invalid"


class CostFn(Protocol):
    def __call__(
        self, model: str, input_tokens: int, output_tokens: int, cached_input_tokens: int = 0, batch: bool = False
    ) -> float: ...


Validator = Callable[["BatchTask", str], Sequence[str]]


@dataclass(frozen=True)
class BatchTask:
    id: str
    model: str
    deadline_s: float
    est_input_tokens: int
    est_output_tokens: int
    priority: int = 0
    contains_pii: bool = False
    prefix_tokens: int = 0

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("id must not be empty")
        if self.est_input_tokens < 0 or self.est_output_tokens < 0 or self.prefix_tokens < 0:
            raise ValueError("token estimates must be >= 0")
        if self.prefix_tokens > self.est_input_tokens:
            raise ValueError("prefix_tokens must not exceed est_input_tokens")


@dataclass(frozen=True)
class BatchProfile:
    model: str
    window_s: float = 24 * 3600.0
    overhead_s: float = 0.0
    max_requests: int = 10_000
    max_input_tokens: int | None = None
    pii_allowed: bool = False

    def __post_init__(self) -> None:
        if self.window_s <= 0 or self.overhead_s < 0:
            raise ValueError("window_s must be > 0 and overhead_s >= 0")
        if self.max_requests < 1:
            raise ValueError("max_requests must be >= 1")
        if self.max_input_tokens is not None and self.max_input_tokens < 1:
            raise ValueError("max_input_tokens must be >= 1")


@dataclass(frozen=True)
class PlannerConfig:
    profiles: Mapping[str, BatchProfile]
    deadline_safety: float = 1.25
    min_saving_rub: float = 0.0
    cache_hit_rate: float = 0.0
    stack_cache_with_batch: bool = True
    max_attempts: int = 2


@dataclass(frozen=True)
class TaskDecision:
    task_id: str
    mode: str
    reason: str
    sync_cost_rub: float
    batch_cost_rub: float | None = None

    @property
    def saving_rub(self) -> float:
        if self.mode != MODE_BATCH or self.batch_cost_rub is None:
            return 0.0
        return self.sync_cost_rub - self.batch_cost_rub


@dataclass(frozen=True)
class Batch:
    batch_id: str
    model: str
    task_ids: tuple[str, ...]
    input_tokens: int


@dataclass(frozen=True)
class BatchSplit:
    batches: tuple[Batch, ...]
    oversized: tuple[str, ...] = ()


@dataclass(frozen=True)
class BatchItemResult:
    task_id: str
    status: str
    text: str | None = None
    error: str | None = None


@dataclass(frozen=True)
class RetryDecision:
    task_id: str
    destination: str
    reason: str
    failure: str
    cost_rub: float = 0.0


@dataclass(frozen=True)
class BatchOutcome:
    accepted: tuple[str, ...]
    retries: tuple[RetryDecision, ...]
    wasted_rub: float
    unbilled_rub: float

    def ids_for(self, destination: str) -> tuple[str, ...]:
        return tuple(r.task_id for r in self.retries if r.destination == destination)


@dataclass(frozen=True)
class SavingsReport:
    total_tasks: int
    batch_tasks: int
    sync_tasks: int
    baseline_sync_cost_rub: float
    actual_cost_rub: float
    wasted_rub: float
    retried: int
    dead_lettered: int
    sync_reasons: Mapping[str, int]

    @property
    def saved_rub(self) -> float:
        return self.baseline_sync_cost_rub - self.actual_cost_rub

    @property
    def saved_ratio(self) -> float:
        if self.baseline_sync_cost_rub <= 0:
            return 0.0
        return self.saved_rub / self.baseline_sync_cost_rub


def batch_lead_time_s(profile: BatchProfile, safety: float) -> float:
    # TODO: время, которое задача должна иметь в запасе, чтобы её можно было отдать в batch:
    #       window_s * safety + overhead_s. safety < 1 -> ValueError
    ...


def expected_cached_tokens(task: BatchTask, hit_rate: float) -> int:
    # TODO: сколько входных токенов задачи ожидаем прочитать из кеша: int(prefix_tokens * hit_rate),
    #       но не больше est_input_tokens. hit_rate вне [0, 1] -> ValueError
    ...


def task_costs(task: BatchTask, config: PlannerConfig, cost_fn: CostFn) -> tuple[float, float]:
    # TODO: вернуть (стоимость_sync, стоимость_batch) в рублях через cost_fn (не считайте цены сами)
    #       cached = expected_cached_tokens(task, config.cache_hit_rate)
    #       sync:  cost_fn(model, input, output, cached, False)
    #       batch: cost_fn(model, input, output, cached или 0, True); 0, если stack_cache_with_batch=False
    ...


def decide(task: BatchTask, config: PlannerConfig, cost_fn: CostFn, *, now_s: float = 0.0) -> TaskDecision:
    # TODO: решить, куда отправить задачу. Сначала посчитайте task_costs, потом проверки по порядку
    #       (первая сработавшая определяет ответ; везде mode=MODE_SYNC, sync_cost_rub — всегда заполнен):
    #       1. у модели задачи нет профиля в config.profiles -> REASON_NO_PROFILE, batch_cost_rub=None
    #       2. task.contains_pii и не profile.pii_allowed -> REASON_PII_BLOCKED, batch_cost_rub=None
    #       3. time_left = deadline_s - now_s <= 0 -> REASON_DEADLINE_PASSED, batch_cost_rub=None
    #       4. time_left < batch_lead_time_s(profile, config.deadline_safety) -> REASON_DEADLINE_TIGHT, batch_cost_rub=None
    #          (ровно равно — ещё укладывается)
    #       5. saving = sync - batch; saving <= 0 или saving < config.min_saving_rub
    #          -> REASON_SAVING_TOO_SMALL, batch_cost_rub заполнен
    #       6. иначе mode=MODE_BATCH, reason=REASON_BATCH_CHEAPER, batch_cost_rub заполнен
    ...


def plan_tasks(
    tasks: Sequence[BatchTask], config: PlannerConfig, cost_fn: CostFn, *, now_s: float = 0.0
) -> list[TaskDecision]:
    # TODO: решения для всех задач в порядке входа; повторяющиеся id -> ValueError
    ...


def sync_duration_s(
    task_count: int, mean_latency_s: float, max_concurrent: int, quota_share: float = 1.0
) -> float:
    # TODO: время sync-обработки под квоту: task_count * mean_latency_s / (max_concurrent * quota_share)
    #       task_count < 0 или mean_latency_s < 0 -> ValueError; max_concurrent < 1 или quota_share не в (0, 1] -> ValueError
    ...


def split_into_batches(tasks: Sequence[BatchTask], profile: BatchProfile) -> BatchSplit:
    # TODO: разбить задачи на пакеты по лимитам профиля. Порядок: priority по убыванию, затем deadline_s
    #       по возрастанию, затем id. Жадно, без возврата назад: новый пакет начинается, когда следующая задача
    #       не помещается по max_requests или по сумме est_input_tokens (max_input_tokens, None — без лимита).
    #       Задача, которая одна больше max_input_tokens, не теряется: её id идёт в BatchSplit.oversized.
    #       Идентификаторы пакетов: f"{profile.model}#{n}", n с 1. Пустой вход -> пустой результат.
    ...


def process_results(
    tasks: Sequence[BatchTask],
    results: Mapping[str, BatchItemResult],
    validator: Validator,
    config: PlannerConfig,
    cost_fn: CostFn,
    *,
    now_s: float,
    attempts: Mapping[str, int] | None = None,
) -> BatchOutcome:
    # TODO: разобрать результаты пакета. Для каждой задачи из tasks (в порядке tasks):
    #       - результата нет, либо status != succeeded, либо text is None -> сбой; failure = status результата
    #         ("errored", "expired", "canceled") или FAILURE_MISSING (нет результата / нет текста).
    #         Такой сбой не оплачивается: его batch-стоимость идёт в unbilled_rub
    #       - validator(task, text) вернул непустой список ошибок -> failure = FAILURE_INVALID;
    #         ответ оплачен: batch-стоимость идёт в wasted_rub
    #       - validator вернул пустой список -> id в accepted, дальше ничего
    #       Для каждого сбоя — RetryDecision:
    #       - attempts.get(id, 1) >= config.max_attempts -> DEST_DEAD_LETTER, REASON_ATTEMPTS_EXHAUSTED, cost_rub=0
    #       - иначе d = decide(task, config, cost_fn, now_s=now_s):
    #         MODE_BATCH -> DEST_BATCH, cost_rub = d.batch_cost_rub; иначе DEST_SYNC, cost_rub = d.sync_cost_rub;
    #         reason берётся из d.reason
    #       Стоимость пакетной отправки задачи — второе значение task_costs.
    ...


def build_report(decisions: Sequence[TaskDecision], outcomes: Sequence[BatchOutcome] = ()) -> SavingsReport:
    # TODO: собрать SavingsReport из решений планировщика и итогов пакетов.
    #       baseline_sync_cost_rub — сумма sync_cost_rub всех решений (всё через sync);
    #       planned — для batch-решений batch_cost_rub, для sync — sync_cost_rub;
    #       actual_cost_rub = planned - sum(unbilled_rub) + sum(cost_rub всех retries);
    #       wasted_rub = sum(wasted_rub) (это часть actual, а не добавка к нему);
    #       retried — повторы не в dead_letter, dead_lettered — повторы в dead_letter;
    #       sync_reasons — {reason: сколько} только по sync-решениям
    ...
