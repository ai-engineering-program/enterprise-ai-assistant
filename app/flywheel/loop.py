from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterable, Mapping, Protocol, Sequence

import numpy as np

from app.evaluation.ab_analysis import DECISION_HOLD, DECISION_ROLLBACK, DECISION_SHIP
from app.evaluation.cases import EvalCase, EvalRun, SystemVersion
from app.evaluation.datasets import EvalDataset
from app.evaluation.online_eval import ProblemFinding
from app.evaluation.release_gate import (
    CHANGE_INDEX,
    CHANGE_MODEL,
    CHANGE_PARAMS,
    CHANGE_PROMPT,
    DECISION_APPROVED,
    DECISION_PENDING,
    DECISION_REJECTED,
    Evidence,
    GateDecision,
    ReleaseCandidate,
)
from app.evaluation.slices import INTENT, RISK, UNKNOWN_SLICE
from app.flywheel.auto_labeling import Embedder
from app.flywheel.drift import TASK_ADD_CASES, DriftTask
from app.flywheel.feedback import FeedbackEvent
from app.flywheel.implicit_signals import LABEL_UNRESOLVED, SessionOutcome

__all__ = [
    "SOURCES", "KINDS", "Problem", "ProblemCluster", "RankedCluster", "CostTable", "DEFAULT_COSTS",
    "problems_from_feedback", "problems_from_outcomes", "problems_from_findings", "problems_from_drift",
    "collect_problems", "count_occurrences", "cluster_problems", "prioritize",
    "Owners", "LoopConfig", "BacklogItem", "Backlog", "SyncReport", "ChangeProposal", "CandidateOutcome",
    "FixCheck", "fix_check", "EffectReport", "rate_change", "percentile", "FlywheelMetrics",
    "flywheel_metrics", "FlywheelLoop",
]

ClockFn = Callable[[], float]
RunEvalFn = Callable[[SystemVersion, EvalDataset], EvalRun]
TrafficFn = Callable[[Sequence[str], float, float], int]

# --- Источники сигналов и типы изменений ----------------------------------------------------------------------

SOURCE_FEEDBACK = "feedback"
SOURCE_IMPLICIT = "implicit"
SOURCE_ONLINE = "online"
SOURCE_DRIFT = "drift"
SOURCES = (SOURCE_FEEDBACK, SOURCE_IMPLICIT, SOURCE_ONLINE, SOURCE_DRIFT)

RISK_LEVELS = ("low", "medium", "high")
DEFAULT_RISK = "medium"
UNKNOWN_TOPIC = UNKNOWN_SLICE

KIND_PROMPT = "prompt"
KIND_DATA = "data"
KIND_RETRIEVAL = "retrieval"
KIND_ROUTING = "routing"
KIND_MODEL = "model"
KINDS = (KIND_PROMPT, KIND_DATA, KIND_RETRIEVAL, KIND_ROUTING, KIND_MODEL)

# Какие компоненты SystemVersion (changed_components из урока 4.2) может менять изменение заявленного типа.
KIND_COMPONENTS: dict[str, tuple[str, ...]] = {
    KIND_PROMPT: (CHANGE_PROMPT,),
    KIND_DATA: (CHANGE_PROMPT, CHANGE_MODEL, CHANGE_INDEX),
    KIND_RETRIEVAL: (CHANGE_INDEX, CHANGE_PARAMS),
    KIND_ROUTING: (CHANGE_MODEL, CHANGE_PARAMS),
    KIND_MODEL: (CHANGE_MODEL,),
}

# --- Статусы и этапы бэклога -----------------------------------------------------------------------------------

STATUS_OPEN = "open"
STATUS_CANDIDATE = "candidate"
STATUS_REJECTED = "rejected"
STATUS_APPROVED = "approved"
STATUS_RELEASED = "released"
STATUS_CLOSED = "closed"
STATUS_INEFFECTIVE = "ineffective"
STATUS_DISMISSED = "dismissed"

STAGE_TRIAGE = "triage"
STAGE_FIX = "fix"
STAGE_GATE = "gate"
STAGE_RELEASE = "release"
STAGE_MEASURE = "measure"

STATUS_STAGE = {
    STATUS_OPEN: STAGE_TRIAGE,
    STATUS_REJECTED: STAGE_FIX,
    STATUS_INEFFECTIVE: STAGE_FIX,
    STATUS_CANDIDATE: STAGE_GATE,
    STATUS_APPROVED: STAGE_RELEASE,
    STATUS_RELEASED: STAGE_MEASURE,
}
TERMINAL_STATUSES = (STATUS_CLOSED, STATUS_DISMISSED)
WORKABLE_STATUSES = (STATUS_OPEN, STATUS_REJECTED, STATUS_INEFFECTIVE)

ALLOWED_TRANSITIONS: dict[str, tuple[str, ...]] = {
    STATUS_OPEN: (STATUS_CANDIDATE, STATUS_DISMISSED),
    STATUS_REJECTED: (STATUS_CANDIDATE, STATUS_DISMISSED),
    STATUS_INEFFECTIVE: (STATUS_CANDIDATE, STATUS_DISMISSED),
    STATUS_CANDIDATE: (STATUS_CANDIDATE, STATUS_APPROVED, STATUS_REJECTED, STATUS_DISMISSED),
    STATUS_APPROVED: (STATUS_RELEASED, STATUS_DISMISSED),
    STATUS_RELEASED: (STATUS_CLOSED, STATUS_INEFFECTIVE),
    STATUS_CLOSED: (),
    STATUS_DISMISSED: (),
}

VERDICT_IMPROVED = "improved"
VERDICT_UNCHANGED = "unchanged"
VERDICT_WORSE = "worse"
VERDICT_INSUFFICIENT = "insufficient"

SCHEMA_VERSION = 1


# --- Нормализация (готово) -------------------------------------------------------------------------------------

def normalize_topic(raw: Any) -> str:
    """Тема сравнивается без регистра и пробелов по краям; пустая — «unknown»."""
    text = str(raw or "").strip().lower()
    return text or UNKNOWN_TOPIC


def normalize_risk(raw: Any, default: str = DEFAULT_RISK) -> str:
    text = str(raw or "").strip().lower()
    return text if text in RISK_LEVELS else default


def risk_rank(risk: str) -> int:
    return RISK_LEVELS.index(risk) if risk in RISK_LEVELS else RISK_LEVELS.index(DEFAULT_RISK)


def topic_slug(topic: str) -> str:
    slug = re.sub(r"[\W_]+", "-", topic.lower()).strip("-")
    return slug or UNKNOWN_TOPIC


# --- Проблема --------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Problem:
    """Единица «что-то пошло не так» в общем формате; не зависит от того, каким сигналом она найдена."""

    problem_id: str                  # "<источник>:<идентификатор>", стабилен между запусками
    source: str
    topic: str                       # нормализованная тема (intent или кластер)
    risk: str
    observed_at: float
    trace_ids: tuple[str, ...] = ()
    weight: float = 1.0              # для drift: оценка числа затронутых запросов
    text: str = ""                   # пример запроса пользователя (для эмбеддингов и задач)
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "problem_id": self.problem_id, "source": self.source, "topic": self.topic, "risk": self.risk,
            "observed_at": self.observed_at, "trace_ids": list(self.trace_ids), "weight": self.weight,
            "text": self.text, "detail": self.detail,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "Problem":
        return cls(
            problem_id=raw["problem_id"], source=raw["source"], topic=raw["topic"], risk=raw["risk"],
            observed_at=float(raw["observed_at"]), trace_ids=tuple(raw.get("trace_ids", ())),
            weight=float(raw.get("weight", 1.0)), text=raw.get("text", ""), detail=raw.get("detail", ""),
        )


def _first_text(queries: Mapping[str, str] | None, trace_ids: Iterable[str]) -> str:
    if not queries:
        return ""
    for tid in trace_ids:
        if queries.get(tid):
            return queries[tid]
    return ""


def problems_from_feedback(
    events: Iterable[FeedbackEvent],
    *,
    queries: Mapping[str, str] | None = None,
    topic_key: str = INTENT,
    default_risk: str = DEFAULT_RISK,
) -> list[Problem]:
    # TODO: по одной проблеме на каждый отрицательный отзыв (event.is_negative); положительные пропустить, порядок входа сохранить
    # TODO: problem_id = "feedback:" + event_id; source = SOURCE_FEEDBACK
    # TODO: topic = normalize_topic(event.slices.get(topic_key)); risk = normalize_risk(event.slices.get(RISK), default_risk)
    # TODO: observed_at = created_at; trace_ids = (trace_id,) или () при пустом trace_id; weight = 1.0
    # TODO: text — запрос пользователя из queries по trace_id (нет — ""); detail — коды причин через запятую
    ...


def problems_from_outcomes(
    outcomes: Iterable[SessionOutcome],
    *,
    slices_by_id: Mapping[str, Mapping[str, str]] | None = None,
    queries: Mapping[str, str] | None = None,
    topic_key: str = INTENT,
    default_risk: str = DEFAULT_RISK,
) -> list[Problem]:
    # TODO: проблема только для исходов с label == LABEL_UNRESOLVED (resolved и uncertain пропустить)
    # TODO: problem_id = "implicit:" + session_id; source = SOURCE_IMPLICIT; trace_ids = outcome.trace_ids; weight = 1.0
    # TODO: срезы ищутся в slices_by_id сначала по session_id, затем по trace_ids по порядку; берётся первое найденное
    #       (нет срезов — topic unknown, risk default_risk)
    # TODO: observed_at = максимум signal.at по сигналам исхода (сигналов нет — 0.0)
    # TODO: text — первый найденный запрос из queries по trace_ids; detail — первые три элемента outcome.explanation через "; "
    ...


def problems_from_findings(
    findings: Iterable[ProblemFinding],
    *,
    topic_key: str = INTENT,
    default_risk: str = DEFAULT_RISK,
) -> list[Problem]:
    # TODO: по одной проблеме на находку; problem_id = "online:" + result.trace_id; source = SOURCE_ONLINE
    # TODO: topic/risk — из result.slices (как в отзывах); observed_at = result.observed_at; trace_ids = (trace_id,)
    # TODO: text = result.query; detail — названия проваленных метрик через запятую, а если пользователь недоволен — добавить «user_negative»
    ...


def problems_from_drift(
    tasks: Iterable[DriftTask],
    *,
    traffic_requests: int,
    error_rate: float = 0.1,
    cluster_topics: Mapping[str, str] | None = None,
    default_risk: str = DEFAULT_RISK,
    observed_at: float = 0.0,
) -> list[Problem]:
    # TODO: traffic_requests < 0 или error_rate вне (0, 1] -> ValueError
    # TODO: берутся только задачи вида TASK_ADD_CASES (проверки эталонов и меток — не проблемы пользователей)
    # TODO: target "cell:<intent>/<risk>" -> topic = normalize_topic(intent), risk = normalize_risk(risk);
    #       target "cluster:<n>" -> topic = normalize_topic(cluster_topics.get(target, target)), risk = default_risk;
    #       другой формат target -> topic = normalize_topic(target), risk = default_risk
    # TODO: weight = task.priority * traffic_requests * error_rate — ОЦЕНКА числа проблемных запросов, а не измерение;
    #       задачи с weight <= 0 пропустить
    # TODO: problem_id = "drift:" + task_id; source = SOURCE_DRIFT; trace_ids = (); text = первый пример (нет — ""); detail = task.reason
    ...


def collect_problems(
    *,
    events: Iterable[FeedbackEvent] = (),
    outcomes: Iterable[SessionOutcome] = (),
    findings: Iterable[ProblemFinding] = (),
    tasks: Iterable[DriftTask] = (),
    slices_by_id: Mapping[str, Mapping[str, str]] | None = None,
    queries: Mapping[str, str] | None = None,
    traffic_requests: int = 0,
    error_rate: float = 0.1,
    cluster_topics: Mapping[str, str] | None = None,
    topic_key: str = INTENT,
    default_risk: str = DEFAULT_RISK,
    observed_at: float = 0.0,
) -> list[Problem]:
    # TODO: собрать проблемы из всех четырёх источников функциями выше (параметры передать дальше)
    # TODO: убрать дубликаты по problem_id (остаётся первая встреченная), повторный приём тех же сигналов не должен ничего менять
    # TODO: порядок результата: (observed_at, problem_id)
    ...


# --- Кластеры проблем ------------------------------------------------------------------------------------------

def count_occurrences(problems: Iterable[Problem]) -> float:
    # Сколько РАЗНЫХ происшествий стоит за проблемами. Один и тот же запрос может прийти как дизлайк, как «неразрешённая» сессия
    # и как находка online-оценки — это одно происшествие, а не три.
    # TODO: проблемы источника SOURCE_DRIFT не считать (это оценка экспозиции, см. drift_exposure)
    # TODO: проблемы с trace_ids, которые пересекаются (прямо или через цепочку других проблем), образуют одно происшествие:
    #       считать число компонент связности (union-find по trace_id)
    # TODO: проблема без trace_ids — отдельное происшествие весом problem.weight; результат — сумма: компоненты + эти веса
    ...


def drift_exposure(problems: Iterable[Problem]) -> float:
    """Готово: задачи дрейфа по ячейке и по кластеру описывают один и тот же трафик — берём максимум, а не сумму."""
    return max((p.weight for p in problems if p.source == SOURCE_DRIFT), default=0.0)


@dataclass(frozen=True)
class ProblemCluster:
    cluster_id: str                  # "prob-<тема>", стабилен: по нему бэклог узнаёт ту же проблему в следующем цикле
    topic: str
    topics: tuple[str, ...]          # какие темы слиты (одна, если эмбеддингов нет)
    risk: str                        # максимальный риск среди проблем
    problems: tuple[Problem, ...]
    frequency: float                 # max(наблюдённые происшествия, экспозиция дрейфа)
    sources: tuple[str, ...]
    trace_ids: tuple[str, ...]
    first_seen: float
    last_seen: float
    examples: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "cluster_id": self.cluster_id, "topic": self.topic, "topics": list(self.topics), "risk": self.risk,
            "frequency": self.frequency, "sources": list(self.sources), "trace_ids": list(self.trace_ids),
            "first_seen": self.first_seen, "last_seen": self.last_seen, "examples": list(self.examples),
            "n_problems": len(self.problems),
        }


def make_cluster(topic: str, topics: Sequence[str], problems: Sequence[Problem]) -> ProblemCluster:
    """Готово: собирает кластер из уже сгруппированных проблем (использует count_occurrences)."""
    ordered = sorted(problems, key=lambda p: (p.observed_at, p.problem_id))
    risk = max((p.risk for p in ordered), key=risk_rank)
    examples: list[str] = []
    for p in ordered:
        if p.text and p.text not in examples:
            examples.append(p.text)
    return ProblemCluster(
        cluster_id="prob-" + topic_slug(topic), topic=topic, topics=tuple(sorted(set(topics))), risk=risk,
        problems=tuple(ordered), frequency=max(count_occurrences(ordered), drift_exposure(ordered)),
        sources=tuple(sorted({p.source for p in ordered})),
        trace_ids=tuple(sorted({t for p in ordered for t in p.trace_ids})),
        first_seen=min(p.observed_at for p in ordered), last_seen=max(p.observed_at for p in ordered),
        examples=tuple(examples[:3]),
    )


def cluster_problems(
    problems: Iterable[Problem],
    *,
    embedder: Embedder | None = None,
    merge_threshold: float = 0.9,
) -> list[ProblemCluster]:
    # TODO: дубликаты по problem_id отбросить (первая остаётся); сгруппировать проблемы по p.topic; на группу — make_cluster
    # TODO: без embedder результат — по одному кластеру на тему, отсортированы по cluster_id
    # TODO: с embedder — дополнительно слить похожие темы: для каждой темы (в порядке сортировки) embedder.embed(непустые тексты проблем)
    #       -> нормировать строки -> усреднить -> нормировать центроид; тема без текстов (или с нулевым центроидом) не сливается;
    #       пары тем с косинусом центроидов >= merge_threshold объединяются транзитивно (union-find)
    # TODO: имя объединённого кластера — тема с наибольшим числом проблем (ничья — по алфавиту); topics содержит все слитые темы
    # TODO: merge_threshold вне (0, 1] -> ValueError
    ...


# --- Приоритет -------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class CostTable:
    """Цена одной ошибки в рублях: по теме (если задана), иначе по риску, иначе default. Цифры задаёт бизнес, не инженер."""

    by_risk: Mapping[str, float]
    by_topic: Mapping[str, float] = field(default_factory=dict)
    default: float = 100.0

    def __post_init__(self) -> None:
        values = [*self.by_risk.values(), *self.by_topic.values(), self.default]
        if any((not math.isfinite(v)) or v < 0 for v in values):
            raise ValueError("цена ошибки должна быть конечной и неотрицательной")

    def cost_for(self, topic: str, risk: str) -> float:
        # TODO: сначала by_topic[topic]; затем by_risk[risk]; иначе default
        ...


# Иллюстративные значения для учебных примеров; в production их согласуют с владельцем процесса и финансами.
DEFAULT_COSTS = CostTable({"low": 50.0, "medium": 300.0, "high": 2000.0})


@dataclass(frozen=True)
class RankedCluster:
    cluster: ProblemCluster
    cost_per_error: float
    priority: float                  # ожидаемые потери за окно, ₽: частота × цена ошибки

    @property
    def item_id(self) -> str:
        return self.cluster.cluster_id


def prioritize(
    clusters: Iterable[ProblemCluster],
    costs: CostTable,
    *,
    min_frequency: float = 2.0,
    escalate_risks: Sequence[str] = ("high",),
) -> list[RankedCluster]:
    # TODO: min_frequency < 0 -> ValueError
    # TODO: кластер с frequency < min_frequency отбросить, если его риск не входит в escalate_risks (редкая ошибка в дорогой теме остаётся)
    # TODO: cost_per_error = costs.cost_for(cluster.topic, cluster.risk); priority = frequency * cost_per_error
    # TODO: сортировка: priority по убыванию, затем cluster_id по возрастанию
    ...


# --- Бэклог ----------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Owners:
    """Кто отвечает за этап. Пустой владелец — признак «никто не отвечает» (Backlog.unowned)."""

    stages: Mapping[str, str]
    by_kind: Mapping[str, str] = field(default_factory=dict)   # владелец этапа fix для типа изменения

    def owner_for(self, stage: str, kind: str = "") -> str:
        # TODO: этап fix и тип изменения есть в by_kind -> владелец из by_kind; иначе stages.get(stage, "")
        ...


DAY = 86400.0
DEFAULT_SLA_S: dict[str, float] = {
    STAGE_TRIAGE: 2 * DAY, STAGE_FIX: 7 * DAY, STAGE_GATE: 2 * DAY, STAGE_RELEASE: 3 * DAY, STAGE_MEASURE: 14 * DAY,
}


@dataclass(frozen=True)
class LoopConfig:
    min_fix_rate: float = 0.8            # доля воспроизведённых новых кейсов, которые кандидат обязан исправить
    return_min_signals: float = 3.0      # сколько новых происшествий после закрытия считается возвратом
    window_s: float = 7 * DAY            # окно измерения эффекта до и после выкатки
    grace_s: float = DAY                 # пауза после выкатки перед окном «после» (канарейка, прогрев кэшей)
    min_requests: int = 200              # меньше запросов в окне — вывода нет
    alpha: float = 0.05
    sla_s: Mapping[str, float] = field(default_factory=lambda: dict(DEFAULT_SLA_S))

    def __post_init__(self) -> None:
        if not 0 < self.min_fix_rate <= 1:
            raise ValueError("min_fix_rate must be in (0, 1]")
        if self.window_s <= 0 or self.grace_s < 0 or self.min_requests < 1 or not 0 < self.alpha < 1:
            raise ValueError("некорректные окна или пороги")


@dataclass(frozen=True)
class Episode:
    """Завершённая история одной проблемы: от первого сигнала до выкатки и закрытия."""

    signal_at: float
    released_at: float | None = None
    closed_at: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"signal_at": self.signal_at, "released_at": self.released_at, "closed_at": self.closed_at}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "Episode":
        return cls(float(raw["signal_at"]), raw.get("released_at"), raw.get("closed_at"))


@dataclass(frozen=True)
class CandidateRecord:
    candidate_id: str
    kind: str
    status: str                      # approved / rejected / pending
    at: float
    reasons: tuple[str, ...] = ()
    fix_rate: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"candidate_id": self.candidate_id, "kind": self.kind, "status": self.status, "at": self.at,
                "reasons": list(self.reasons), "fix_rate": self.fix_rate}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "CandidateRecord":
        return cls(raw["candidate_id"], raw["kind"], raw["status"], float(raw["at"]),
                   tuple(raw.get("reasons", ())), raw.get("fix_rate"))


@dataclass(frozen=True)
class BacklogItem:
    item_id: str
    topic: str
    topics: tuple[str, ...]
    risk: str
    status: str
    priority: float
    frequency: float
    trace_ids: tuple[str, ...]
    signal_at: float                 # первый сигнал текущего эпизода
    updated_at: float                # последняя смена статуса
    owner: str = ""
    kind: str = ""
    candidate_id: str = ""
    case_ids: tuple[str, ...] = ()
    released_at: float | None = None
    closed_at: float | None = None
    returns: int = 0
    candidates: tuple[CandidateRecord, ...] = ()
    past: tuple[Episode, ...] = ()
    note: str = ""

    @property
    def stage(self) -> str:
        return STATUS_STAGE.get(self.status, "")

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id, "topic": self.topic, "topics": list(self.topics), "risk": self.risk,
            "status": self.status, "priority": self.priority, "frequency": self.frequency,
            "trace_ids": list(self.trace_ids), "signal_at": self.signal_at, "updated_at": self.updated_at,
            "owner": self.owner, "kind": self.kind, "candidate_id": self.candidate_id,
            "case_ids": list(self.case_ids), "released_at": self.released_at, "closed_at": self.closed_at,
            "returns": self.returns, "candidates": [c.to_dict() for c in self.candidates],
            "past": [e.to_dict() for e in self.past], "note": self.note,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "BacklogItem":
        return cls(
            item_id=raw["item_id"], topic=raw["topic"], topics=tuple(raw["topics"]), risk=raw["risk"],
            status=raw["status"], priority=float(raw["priority"]), frequency=float(raw["frequency"]),
            trace_ids=tuple(raw.get("trace_ids", ())), signal_at=float(raw["signal_at"]),
            updated_at=float(raw["updated_at"]), owner=raw.get("owner", ""), kind=raw.get("kind", ""),
            candidate_id=raw.get("candidate_id", ""), case_ids=tuple(raw.get("case_ids", ())),
            released_at=raw.get("released_at"), closed_at=raw.get("closed_at"), returns=int(raw.get("returns", 0)),
            candidates=tuple(CandidateRecord.from_dict(c) for c in raw.get("candidates", ())),
            past=tuple(Episode.from_dict(e) for e in raw.get("past", ())), note=raw.get("note", ""),
        )


@dataclass(frozen=True)
class SyncReport:
    created: tuple[str, ...]
    updated: tuple[str, ...]
    reopened: tuple[str, ...]


class Backlog:
    """Бэклог проблем: единственное место, где хранится состояние цикла. Сериализуется целиком."""

    def __init__(self, items: Iterable[BacklogItem] = ()) -> None:
        self._items: dict[str, BacklogItem] = {i.item_id: i for i in items}

    def __len__(self) -> int:
        return len(self._items)

    def get(self, item_id: str) -> BacklogItem:
        if item_id not in self._items:
            raise KeyError(item_id)
        return self._items[item_id]

    def items(self) -> list[BacklogItem]:
        return [self._items[k] for k in sorted(self._items)]

    def sync(self, ranked: Iterable[RankedCluster], *, now: float, owners: Owners,
             config: LoopConfig | None = None) -> SyncReport:
        # TODO: для каждого кластера item_id = cluster_id; результат — три списка id (в порядке обработки ranked)
        # TODO: элемента нет -> создать: status open, signal_at = first_seen, updated_at = now,
        #       owner = owners.owner_for(STAGE_TRIAGE), topics/trace_ids/priority/frequency/risk из кластера -> created
        # TODO: элемент dismissed -> не трогать
        # TODO: элемент closed: «возврат», если происшествий после closed_at (проблемы кластера с observed_at > closed_at,
        #       считать через count_occurrences) не меньше config.return_min_signals. Тогда: past += Episode(signal_at,
        #       released_at, closed_at); signal_at = самый ранний observed_at среди этих проблем; status open;
        #       released_at/closed_at/kind/candidate_id/case_ids/note сбросить; returns += 1; updated_at = now;
        #       owner триажа; priority/frequency/risk/trace_ids обновить -> reopened. Меньше порога — элемент не менять
        # TODO: остальные статусы: обновить priority, frequency, risk (максимальный из старого и нового), topics и trace_ids
        #       (объединение), статус и владельца не менять -> updated
        ...

    def transition(self, item_id: str, status: str, *, now: float, owners: Owners, **changes: Any) -> BacklogItem:
        # TODO: элемента нет -> KeyError; статуса нет в ALLOWED_TRANSITIONS[текущий] -> ValueError с обоими статусами
        # TODO: применить changes (поля BacklogItem) и status; updated_at = now;
        #       owner = owners.owner_for(STATUS_STAGE[status] (у closed/dismissed этапа нет — ""), kind элемента после изменений)
        # TODO: сохранить и вернуть новый элемент
        ...

    def next_items(self, limit: int = 5) -> list[BacklogItem]:
        # TODO: элементы в статусах WORKABLE_STATUSES, priority по убыванию, затем item_id; не больше limit (limit < 0 -> ValueError)
        ...

    def unowned(self) -> list[BacklogItem]:
        # TODO: элементы не в TERMINAL_STATUSES с пустым owner, по item_id
        ...

    def stuck(self, now: float, sla_s: Mapping[str, float] | None = None) -> list[BacklogItem]:
        # TODO: элементы не в TERMINAL_STATUSES, у которых now - updated_at строго больше срока sla_s[их этап]
        #       (sla_s по умолчанию DEFAULT_SLA_S; этапа нет в sla_s — срока нет), по item_id
        ...

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": SCHEMA_VERSION, "items": [i.to_dict() for i in self.items()]}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "Backlog":
        if raw.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("неизвестная версия схемы бэклога")
        return cls(BacklogItem.from_dict(i) for i in raw.get("items", ()))


# --- Кандидат изменения ----------------------------------------------------------------------------------------

@dataclass(frozen=True)
class ChangeProposal:
    kind: str
    after: SystemVersion
    author: str
    new_cases: tuple[EvalCase, ...]
    description: str = ""


class GateLike(Protocol):
    def evaluate(self, candidate: ReleaseCandidate, evidence: Evidence) -> GateDecision: ...


@dataclass(frozen=True)
class FixCheck:
    n_cases: int
    baseline_failed: int
    fixed: int
    fix_rate: float
    reproduced: bool                 # хотя бы один новый кейс падает на baseline

    def to_dict(self) -> dict[str, Any]:
        return {"n_cases": self.n_cases, "baseline_failed": self.baseline_failed, "fixed": self.fixed,
                "fix_rate": self.fix_rate, "reproduced": self.reproduced}


def fix_check(baseline: EvalRun, candidate: EvalRun, case_ids: Sequence[str]) -> FixCheck:
    # TODO: кейс, которого нет в прогоне, считается непройденным; проходит ли кейс — CaseResult.passed
    # TODO: baseline_failed — сколько из case_ids упало на baseline; fixed — сколько из них прошло на кандидате
    # TODO: fix_rate = fixed / baseline_failed (baseline_failed == 0 -> 0.0); reproduced = baseline_failed > 0; n_cases = len(case_ids)
    ...


@dataclass(frozen=True)
class CandidateOutcome:
    item_id: str
    candidate_id: str
    status: str                      # approved / rejected / pending
    decision: GateDecision
    fix: FixCheck
    reasons: tuple[str, ...]
    added_case_ids: tuple[str, ...]


# --- Эффект ----------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class RateChange:
    rate_before: float
    rate_after: float
    relative_change: float | None    # (after - before) / before; before == 0 -> None
    z: float
    p_value: float


def rate_change(x_before: int, n_before: int, x_after: int, n_after: int) -> RateChange:
    # Две доли: проблемные запросы / все запросы по теме до и после. Критерий — z-тест двух долей с объединённой дисперсией.
    # TODO: n_before или n_after <= 0, x < 0 или x > n -> ValueError
    # TODO: rate = x / n для каждой стороны; pooled = (x_before + x_after) / (n_before + n_after);
    #       se = sqrt(pooled * (1 - pooled) * (1/n_before + 1/n_after)); z = (rate_after - rate_before) / se (se == 0 -> z = 0.0)
    # TODO: p_value двусторонний = erfc(|z| / sqrt(2)); relative_change = (after - before) / before, при before == 0 -> None
    ...


class AbReportLike(Protocol):
    decision: str


@dataclass(frozen=True)
class EffectReport:
    item_id: str
    verdict: str
    basis: str                       # "rates" или "ab"
    rate_before: float
    rate_after: float
    n_before: int
    n_after: int
    requests_before: int
    requests_after: int
    relative_change: float | None
    p_value: float | None


# --- Метрики самого flywheel -----------------------------------------------------------------------------------

def percentile(values: Sequence[float], q: float) -> float | None:
    # TODO: q вне [0, 100] -> ValueError; пустой список -> None
    # TODO: линейная интерполяция между соседними значениями отсортированного списка (как numpy.percentile):
    #       позиция k = (n - 1) * q / 100; результат = v[floor(k)] + (k - floor(k)) * (v[ceil(k)] - v[floor(k)])
    ...


@dataclass(frozen=True)
class FlywheelMetrics:
    n_items: int
    n_closed: int
    n_dismissed: int
    n_in_work: int
    closed_share: float              # закрыты изменением / все проблемы
    dismissed_share: float
    time_to_fix_median_s: float | None
    time_to_fix_p90_s: float | None
    n_fixed_episodes: int
    candidates_decided: int
    candidates_rejected: int
    rejection_share: float
    returns: int
    return_share: float              # проблемы с возвратами / проблемы, закрывавшиеся хотя бы раз
    unowned: int
    stuck: int

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def flywheel_metrics(items: Iterable[BacklogItem], *, now: float,
                     sla_s: Mapping[str, float] | None = None) -> FlywheelMetrics:
    # TODO: время до исправления — по ВСЕМ эпизодам (past + текущий), у которых есть released_at: released_at - signal_at;
    #       median = percentile(…, 50), p90 = percentile(…, 90); нет эпизодов -> None; n_fixed_episodes — их число
    # TODO: n_closed / n_dismissed — элементы в этих статусах; n_in_work — остальные; closed_share и dismissed_share — доли от n_items (0 при пустом)
    # TODO: решения по кандидатам: записи со статусом approved или rejected (pending не считать); rejection_share = rejected / decided (0.0 при decided == 0)
    # TODO: returns — сумма item.returns; «закрывалась хотя бы раз» — closed_at есть у текущего или у любого прошлого эпизода;
    #       return_share = (элементы с returns > 0) / (элементы, закрывавшиеся хотя бы раз), 0.0 при пустом знаменателе
    # TODO: unowned и stuck — число элементов по тем же правилам, что Backlog.unowned и Backlog.stuck(now, sla_s)
    ...


# --- Оркестратор -----------------------------------------------------------------------------------------------

class FlywheelLoop:
    """Замыкает цикл: сигналы -> бэклог -> кандидат -> gate -> выкатка -> эффект. Сам ничего не запускает:
    прогоны оценки приходят через run_eval, выкатку делает вызывающий код (урок 4.2), а сюда сообщает об этом."""

    def __init__(
        self,
        *,
        gate: GateLike,
        run_eval: RunEvalFn,
        dataset: EvalDataset,
        owners: Owners,
        costs: CostTable = DEFAULT_COSTS,
        config: LoopConfig | None = None,
        clock: ClockFn = time.time,
        embedder: Embedder | None = None,
        backlog: Backlog | None = None,
    ) -> None:
        self.gate = gate
        self.run_eval = run_eval
        self.dataset = dataset
        self.owners = owners
        self.costs = costs
        self.config = config or LoopConfig()
        self.clock = clock
        self.embedder = embedder
        self.backlog = backlog if backlog is not None else Backlog()
        self._baselines: dict[tuple[str, str], EvalRun] = {}

    def triage(self, problems: Iterable[Problem], *, min_frequency: float = 2.0) -> SyncReport:
        # TODO: кластеры (с self.embedder) -> prioritize(self.costs, min_frequency=...) -> self.backlog.sync(now=self.clock(), owners, config)
        ...

    def _baseline(self, system: SystemVersion, dataset: EvalDataset) -> EvalRun:
        key = (system.fingerprint(), dataset.version)
        if key not in self._baselines:
            self._baselines[key] = self.run_eval(system, dataset)
        return self._baselines[key]

    def propose(self, item_id: str, proposal: ChangeProposal, *, current: SystemVersion) -> CandidateOutcome:
        # TODO: элемента нет -> KeyError; статус не из WORKABLE_STATUSES и не candidate -> ValueError;
        #       proposal.kind не из KINDS, new_cases пуст -> ValueError (изменение без воспроизведения не принимается)
        # TODO: candidate_id = item.candidate_id, если элемент уже в статусе candidate (повторная проверка после одобрения человеком),
        #       иначе f"cand-{item_id}-{len(item.candidates) + 1}"; candidate = ReleaseCandidate(candidate_id, current, proposal.after, proposal.author, description)
        # TODO: заявленный тип должен совпадать с реальной разницей версий: candidate.changes и KIND_COMPONENTS[kind] должны пересекаться,
        #       иначе ValueError («заявлен retrieval, изменилась модель»). Все эти проверки — ДО любых изменений состояния
        # TODO: кейсы пометить тегами "flywheel" и f"flywheel:{item_id}" (без дублей); кейсы, чьи case_id уже в self.dataset, не добавлять;
        #       self.dataset = self.dataset.evolve(add=новые); added_case_ids — id добавленных
        # TODO: baseline_run = baseline для current (кэш по отпечатку версии и версии набора), candidate_run = self.run_eval(after, dataset);
        #       fix = fix_check(baseline_run, candidate_run, id-ы кейсов предложения); decision = self.gate.evaluate(candidate, Evidence(...cases=dataset.cases))
        # TODO: итог: gate rejected -> rejected; иначе нет воспроизведения (fix.reproduced == False) -> rejected, причина про воспроизведение;
        #       иначе fix_rate < config.min_fix_rate -> rejected, причина с числами; иначе gate approved -> approved; gate pending -> pending.
        #       reasons = причины gate + причины loop
        # TODO: бэклог: в candidate (если ещё не там; kind, candidate_id, case_ids — объединение), затем в approved/rejected (pending — остаётся candidate);
        #       в candidates добавить CandidateRecord (при повторной проверке pending-кандидата заменить последнюю запись); вернуть CandidateOutcome
        ...

    def record_release(self, item_id: str, *, at: float | None = None) -> BacklogItem:
        # TODO: только из статуса approved (иначе ValueError); перевести в released с released_at = at или self.clock()
        ...

    def dismiss(self, item_id: str, reason: str) -> BacklogItem:
        # TODO: reason пустой -> ValueError; перевести в dismissed с note = reason (решение «не чиним» должно быть записано)
        ...

    def measure(self, item_id: str, problems: Iterable[Problem], traffic: TrafficFn, *,
                ab_report: AbReportLike | None = None) -> EffectReport:
        # TODO: только из статуса released (иначе ValueError); t0 = released_at; окно «до» [t0 - window_s, t0);
        #       окно «после» [t0 + grace_s, min(t0 + grace_s + window_s, now))
        # TODO: происшествия = count_occurrences по проблемам, чья тема входит в item.topics, источник не drift, observed_at в окне
        #       (округлить до int); запросы = traffic(item.topics, начало, конец)
        # TODO: любое из окон: запросов меньше config.min_requests -> verdict insufficient (скорость по данным всё равно посчитать, если запросы > 0)
        # TODO: иначе rate_change; verdict: p < alpha и rate_after < rate_before -> improved; p < alpha и rate_after > rate_before -> worse; иначе unchanged
        # TODO: ab_report задан -> basis "ab", вердикт по его decision: ship -> improved, rollback -> worse, hold -> unchanged, остальное -> insufficient
        # TODO: improved -> перевести в closed (closed_at = now); worse и unchanged -> в ineffective; insufficient -> без изменений
        ...

    def metrics(self) -> FlywheelMetrics:
        # TODO: flywheel_metrics по элементам бэклога на момент self.clock() и со сроками из config.sla_s
        ...
