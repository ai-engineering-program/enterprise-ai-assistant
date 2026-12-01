from __future__ import annotations

import dataclasses
import math
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol

from fastapi import APIRouter, FastAPI, Header, HTTPException, Response
from pydantic import BaseModel, Field

from app.reliability.vtime import ClockFn


__all__ = [
    "DEFAULT_TENANT",
    "DEFAULT_CLASS",
    "DEFAULT_VISIBILITY_TIMEOUT_S",
    "DEFAULT_MAX_ATTEMPTS",
    "REASON_DEADLINE",
    "REASON_MAX_ATTEMPTS",
    "REASON_NON_RETRYABLE",
    "REASON_CANCELLED",
    "JobStatus",
    "Job",
    "PendingJob",
    "EnqueueResult",
    "SweepResult",
    "QueueStats",
    "UnknownJob",
    "LeaseLost",
    "IdempotencyConflict",
    "JobSelector",
    "FifoSelector",
    "JobQueue",
    "JobCreate",
    "JobView",
    "job_to_view",
    "create_jobs_router",
    "create_app",
]


DEFAULT_TENANT = "default"
DEFAULT_CLASS = "interactive"
DEFAULT_VISIBILITY_TIMEOUT_S = 30.0
DEFAULT_MAX_ATTEMPTS = 3

# Почему задача закончилась не успехом (поле Job.reason).
REASON_DEADLINE = "deadline_expired"      # срок задачи вышел: выполнять её уже не нужно
REASON_MAX_ATTEMPTS = "max_attempts"      # попытки исчерпаны: задача в dead letter
REASON_NON_RETRYABLE = "non_retryable"    # воркер сообщил, что повтор бесполезен: сразу в dead letter
REASON_CANCELLED = "cancelled"            # задачу сняли с очереди (по умолчанию; политики могут передать свою причину)


class JobStatus(str, Enum):
    QUEUED = "queued"          # ждёт в очереди (в том числе после повторной выдачи)
    RUNNING = "running"        # выдана воркеру, действует lease
    SUCCEEDED = "succeeded"    # воркер подтвердил результат
    EXPIRED = "expired"        # срок вышел до успешного завершения
    DEAD = "dead"              # dead letter: ждёт разбора человеком
    CANCELLED = "cancelled"    # снята с очереди

    @property
    def is_terminal(self) -> bool:
        return self in (JobStatus.SUCCEEDED, JobStatus.EXPIRED, JobStatus.DEAD, JobStatus.CANCELLED)


@dataclass
class Job:
    """Полная запись о задаче. Снаружи очереди всегда копия: правка копии не меняет очередь."""

    job_id: str
    payload: dict[str, Any]
    tenant: str
    job_class: str
    est_tokens: int
    enqueued_at: float
    seq: int                                   # порядковый номер постановки; не меняется при повторной выдаче
    deadline_at: float | None = None           # абсолютный момент на часах очереди; None — без срока
    idempotency_key: str | None = None
    status: JobStatus = JobStatus.QUEUED
    attempts: int = 0                          # сколько раз задача выдавалась воркерам
    worker_id: str | None = None
    lease_expires_at: float | None = None
    started_at: float | None = None            # момент последней выдачи
    finished_at: float | None = None
    result: Any = None
    error: str | None = None
    reason: str | None = None

    def as_pending(self) -> PendingJob:
        return PendingJob(
            job_id=self.job_id,
            seq=self.seq,
            tenant=self.tenant,
            job_class=self.job_class,
            est_tokens=self.est_tokens,
            enqueued_at=self.enqueued_at,
            deadline_at=self.deadline_at,
            attempts=self.attempts,
        )


@dataclass(frozen=True)
class PendingJob:
    """Ожидающая задача: ровно то, что видит политика выбора (селектор). Ни payload, ни результата."""

    job_id: str
    seq: int
    tenant: str
    job_class: str
    est_tokens: int
    enqueued_at: float
    deadline_at: float | None
    attempts: int

    def waited_s(self, now: float) -> float:
        return max(0.0, now - self.enqueued_at)

    def remaining_s(self, now: float) -> float | None:
        return None if self.deadline_at is None else self.deadline_at - now


@dataclass(frozen=True)
class EnqueueResult:
    job: Job
    created: bool            # False: сработала идемпотентность, вернулась уже существующая задача


@dataclass(frozen=True)
class SweepResult:
    expired: tuple[str, ...] = ()        # id задач, снятых по сроку
    redelivered: tuple[str, ...] = ()    # id задач, вернувшихся в очередь после потери lease
    dead: tuple[str, ...] = ()           # id задач, ушедших в dead letter после потери lease


@dataclass(frozen=True)
class QueueStats:
    counts: dict[str, int]               # по каждому значению JobStatus.value (нули тоже присутствуют)
    oldest_wait_s: float                 # сколько ждёт самая старая задача в статусе QUEUED; 0.0, если очередь пуста
    by_reason: dict[str, int] = field(default_factory=dict)   # терминальные задачи с причиной


class UnknownJob(KeyError):
    """Задачи с таким id нет."""


class LeaseLost(RuntimeError):
    """Воркер больше не владеет задачей: lease истёк и задача выдана другому, либо уже закончена."""


class IdempotencyConflict(ValueError):
    """Тот же ключ идемпотентности использован с другим payload."""


class JobSelector(Protocol):
    """Политика выбора следующей задачи — точка расширения для fair_scheduler (2.3) и backlog (2.4).

    ``pending`` — все ожидающие задачи (статус QUEUED, срок не вышел) по возрастанию ``seq``.
    Верните ``job_id`` одной из них или ``None``, если сейчас ни одну выдавать не нужно.
    Состояние (долги тенантов, виртуальное время) селектор хранит у себя.
    """

    def select(self, pending: Sequence[PendingJob], now: float) -> str | None: ...


class FifoSelector:
    """Политика по умолчанию: самая старая задача (наименьший ``seq``)."""

    def select(self, pending: Sequence[PendingJob], now: float) -> str | None:
        # TODO: пусто -> None; иначе job_id задачи с минимальным seq
        # (не полагайтесь на порядок во входной последовательности)
        ...


class JobQueue:
    """Очередь заданий в памяти с интерфейсом «как у Redis/SQS»: lease вместо удаления при выдаче."""

    def __init__(
        self,
        *,
        clock: ClockFn = time.monotonic,
        visibility_timeout_s: float = DEFAULT_VISIBILITY_TIMEOUT_S,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        selector: JobSelector | None = None,
        id_factory: Callable[[], str] | None = None,
    ) -> None:
        _require_positive(visibility_timeout_s, "visibility_timeout_s")
        if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or max_attempts < 1:
            raise ValueError("max_attempts должно быть целым числом >= 1")
        self._clock = clock
        self._visibility_timeout_s = float(visibility_timeout_s)
        self._max_attempts = max_attempts
        self.selector: JobSelector = selector if selector is not None else FifoSelector()
        self._id_factory = id_factory if id_factory is not None else (lambda: uuid.uuid4().hex)
        self._jobs: dict[str, Job] = {}                       # все задачи, в том числе завершённые
        self._by_key: dict[tuple[str, str], str] = {}         # (tenant, idempotency_key) -> job_id
        self._seq = 0

    # ---- постановка --------------------------------------------------------------------------

    def enqueue(
        self,
        payload: dict[str, Any],
        *,
        tenant: str = DEFAULT_TENANT,
        job_class: str = DEFAULT_CLASS,
        est_tokens: int = 0,
        idempotency_key: str | None = None,
        ttl_s: float | None = None,
    ) -> EnqueueResult:
        # TODO:
        # 1. Проверить аргументы (ValueError): tenant и job_class — непустые строки; est_tokens — int >= 0 (не bool);
        #    ttl_s — None или конечное число > 0 (не bool); idempotency_key — None или непустая строка.
        # 2. now = self._clock(); self.sweep()
        # 3. Если ключ задан и пара (tenant, ключ) уже есть в self._by_key:
        #    - payload отличается от payload существующей задачи -> IdempotencyConflict;
        #    - иначе вернуть EnqueueResult(копия существующей задачи, created=False). Новая задача не создаётся.
        # 4. Иначе создать Job: job_id = self._id_factory(), seq = self._seq (затем увеличить), enqueued_at = now,
        #    deadline_at = now + ttl_s (или None), статус QUEUED; сохранить в self._jobs, ключ — в self._by_key.
        # 5. Вернуть EnqueueResult(копия, created=True). Копию делайте через self._snapshot().
        ...

    # ---- выдача и подтверждение ---------------------------------------------------------------

    def dequeue(self, worker_id: str, *, visibility_timeout_s: float | None = None) -> Job | None:
        # TODO:
        # 1. Проверить worker_id (непустая строка) и visibility_timeout_s (None или число > 0): ValueError.
        # 2. now = self._clock(); self.sweep(); pending = self.pending()
        # 3. Спросить политику: job_id = self.selector.select(pending, now). None -> вернуть None.
        #    job_id не из списка pending -> ValueError (ошибка политики, а не очереди).
        # 4. Перевести задачу в RUNNING: attempts += 1, worker_id, started_at = now,
        #    lease_expires_at = now + (visibility_timeout_s или значение очереди).
        # 5. Вернуть копию задачи.
        ...

    def extend_lease(self, job_id: str, worker_id: str, extend_s: float | None = None) -> float:
        # TODO: heartbeat. self.sweep(); проверить владение (см. _require_lease);
        # новый срок lease = now + (extend_s или значение очереди) — от текущего момента, а не прибавкой к старому.
        # extend_s задан и не > 0 -> ValueError. Вернуть новый lease_expires_at.
        ...

    def ack(self, job_id: str, worker_id: str, result: Any = None) -> Job:
        # TODO: self.sweep(); проверить владение; статус SUCCEEDED, result, finished_at = now,
        # lease_expires_at = None (worker_id оставить для аудита). Вернуть копию.
        ...

    def nack(self, job_id: str, worker_id: str, error: str, *, retry: bool = True) -> Job:
        # TODO: воркер сообщает об ошибке. self.sweep(); проверить владение; error записать в задачу,
        # lease_expires_at = None. Затем, по порядку:
        #   1. срок вышел (deadline_at <= now)  -> EXPIRED, reason REASON_DEADLINE, finished_at = now;
        #   2. retry=False                      -> DEAD, reason REASON_NON_RETRYABLE, finished_at = now;
        #   3. attempts >= max_attempts          -> DEAD, reason REASON_MAX_ATTEMPTS, finished_at = now;
        #   4. иначе                             -> снова QUEUED, worker_id = None.
        # Вернуть копию.
        ...

    # ---- сопровождение: сроки, lease, dead letter ---------------------------------------------

    def sweep(self) -> SweepResult:
        # TODO: привести состояние к текущему времени. Обходите задачи по возрастанию seq, now = self._clock().
        # 1. QUEUED и deadline_at <= now -> EXPIRED, reason REASON_DEADLINE, finished_at = now.
        # 2. RUNNING и lease_expires_at <= now (lease потерян), lease_expires_at и worker_id очистить:
        #      - deadline_at <= now        -> EXPIRED (REASON_DEADLINE);
        #      - attempts >= max_attempts  -> DEAD (REASON_MAX_ATTEMPTS); если error пуст, error = "lease expired";
        #      - иначе                     -> QUEUED (повторная выдача; seq и attempts сохраняются).
        # Вернуть SweepResult с id задач по трём группам (в порядке seq).
        # Метод идемпотентен: повторный вызов в тот же момент ничего не меняет.
        ...

    def pending(self) -> list[PendingJob]:
        # TODO: self.sweep(); ожидающие задачи (QUEUED) по возрастанию seq в виде PendingJob (Job.as_pending()).
        ...

    def get(self, job_id: str) -> Job | None:
        # TODO: self.sweep(); копия задачи или None, если такого id нет.
        ...

    def cancel(self, job_id: str, reason: str = REASON_CANCELLED) -> Job | None:
        # TODO: self.sweep(); снять с очереди можно только задачу в статусе QUEUED:
        # статус CANCELLED, reason, finished_at = now, вернуть копию.
        # Иначе (нет такой задачи, уже выдана или закончена) вернуть None: кто-то успел раньше.
        ...

    def dead_letters(self) -> list[Job]:
        # TODO: self.sweep(); копии задач в статусе DEAD по возрастанию seq.
        ...

    def requeue_dead(self, job_id: str, ttl_s: float | None = None) -> Job | None:
        # TODO: ttl_s задан и не конечное число > 0 -> ValueError (проверка в самом начале, даже если задачи нет).
        # Затем self.sweep(); если задача в статусе DEAD: attempts = 0, статус QUEUED, error/reason/finished_at/worker_id
        # очистить; если ttl_s задан — deadline_at = now + ttl_s, иначе срок не меняется.
        # Вернуть копию. Если задачи нет или она не DEAD — None.
        ...

    def stats(self) -> QueueStats:
        # TODO: self.sweep(); counts — по всем значениям JobStatus (включая нулевые); oldest_wait_s — now минус
        # enqueued_at самой старой QUEUED-задачи (0.0, если таких нет); by_reason — число терминальных задач
        # по каждому непустому reason.
        ...

    # ---- служебное ---------------------------------------------------------------------------

    @staticmethod
    def _snapshot(job: Job) -> Job:
        return dataclasses.replace(job)

    def _require_lease(self, job_id: str, worker_id: str) -> Job:
        """Задача существует, выдана именно этому воркеру и lease действует (вызывать после sweep)."""
        job = self._jobs.get(job_id)
        if job is None:
            raise UnknownJob(job_id)
        if job.status is not JobStatus.RUNNING or job.worker_id != worker_id:
            raise LeaseLost(f"{worker_id} не владеет задачей {job_id}")
        return job


def _require_positive(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} должно быть конечным числом > 0")


# ---- HTTP: async job API ------------------------------------------------------------------------


class JobCreate(BaseModel):
    payload: dict[str, Any]
    tenant: str = DEFAULT_TENANT
    job_class: str = DEFAULT_CLASS
    est_tokens: int = Field(default=0, ge=0)
    ttl_s: float | None = Field(default=None, gt=0)


class JobView(BaseModel):
    job_id: str
    status: str
    tenant: str
    job_class: str
    attempts: int
    enqueued_at: float
    deadline_at: float | None = None
    result: Any = None
    error: str | None = None
    reason: str | None = None


def job_to_view(job: Job) -> JobView:
    return JobView(
        job_id=job.job_id,
        status=job.status.value,
        tenant=job.tenant,
        job_class=job.job_class,
        attempts=job.attempts,
        enqueued_at=job.enqueued_at,
        deadline_at=job.deadline_at,
        result=job.result,
        error=job.error,
        reason=job.reason,
    )


def create_jobs_router(queue: JobQueue) -> APIRouter:
    router = APIRouter()

    @router.post("/jobs", status_code=202, response_model=JobView)
    def submit_job(
        body: JobCreate,
        response: Response,
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ) -> JobView:
        # TODO:
        # 1. queue.enqueue(...) с полями body и ключом из заголовка Idempotency-Key (пустая строка = ключа нет).
        # 2. IdempotencyConflict -> HTTPException(409); ValueError -> HTTPException(422).
        # 3. Новая задача: 202 (уже указан в декораторе) и заголовок Location: /jobs/{job_id}.
        #    Повтор (created=False): статус 200 (response.status_code = 200), тот же Location.
        # 4. Тело ответа — job_to_view(result.job).
        ...

    @router.get("/jobs/{job_id}", response_model=JobView)
    def get_job(job_id: str) -> JobView:
        # TODO: queue.get(job_id); нет такой задачи -> HTTPException(404); иначе job_to_view(job).
        ...

    return router


def create_app(queue: JobQueue) -> FastAPI:
    app = FastAPI(title="enterprise-ai-assistant: job API")
    app.include_router(create_jobs_router(queue))
    return app
