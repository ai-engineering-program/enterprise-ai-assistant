from __future__ import annotations

import hashlib
import json
import math
import random
import threading
from collections import Counter
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, Mapping, Protocol, Sequence

import yaml

from app.hitl.approval import GENESIS_HASH, AuditEvent, _event_payload, compute_event_hash
from app.hitl.escalation import (
    DEFAULT_SLA_BY_PRIORITY,
    PRIORITY_BY_TRIGGER,
    PRIORITY_HIGH,
    PRIORITY_NORMAL,
    PRIORITY_URGENT,
    TRIGGER_HIGH_RISK,
)
from app.hitl.review_queue import (
    DEFAULT_SLA_SECONDS,
    VERDICT_APPROVE,
    VERDICT_REJECT,
    DuplicateItemError,
    ReviewItem,
)
from app.production.contracts import RISK_CRITICAL, RISK_HIGH, RISK_LOW, RISK_MEDIUM, RISKS
from app.reliability.vtime import ClockFn, ManualClock

__all__ = [
    "TIMEOUT_REFUSE",
    "TIMEOUT_ESCALATE",
    "TIMEOUT_AUTO_APPROVE",
    "TIMEOUTS",
    "RISKY_TIERS",
    "TIER_SCORE",
    "ACTION_RELEASE",
    "ACTION_QUEUE",
    "ACTION_REFUSE",
    "REASON_CONFIDENT",
    "REASON_LOW_CONFIDENCE",
    "REASON_ALWAYS_REVIEW",
    "REASON_FORCED_CATEGORY",
    "REASON_QUEUE_FULL",
    "REASON_REVIEWER_APPROVED",
    "REASON_REVIEWER_REJECTED",
    "REASON_SLA_ESCALATED",
    "REASON_SLA_REFUSED",
    "REASON_SLA_AUTO_APPROVED",
    "REASON_ESCALATION_EXPIRED",
    "EV_RELEASED_AUTO",
    "EV_QUEUED",
    "EV_REFUSED_OVERFLOW",
    "EV_REVIEW_APPROVED",
    "EV_REVIEW_REJECTED",
    "EV_ESCALATED",
    "EV_TIMEOUT_REFUSED",
    "EV_TIMEOUT_AUTO_APPROVED",
    "EV_POLICY_PUBLISHED",
    "OUTCOME_RELEASED",
    "OUTCOME_REFUSED",
    "OUTCOME_QUEUED",
    "ACTOR_SYSTEM",
    "ACTOR_TIMEOUT",
    "is_human",
    "PolicyError",
    "PolicyRejected",
    "PolicyVersionError",
    "UnknownPolicyError",
    "UnknownItemError",
    "TierRule",
    "HitlPolicy",
    "validate_policy",
    "policy_from_dict",
    "policy_from_yaml",
    "policy_to_dict",
    "policy_digest",
    "default_policy",
    "legacy_policy",
    "PolicySource",
    "StaticPolicySource",
    "PolicyRegistry",
    "AuditTrail",
    "find_tampering",
    "verify_trail",
    "Provenance",
    "release_provenance",
    "timeout_releases",
    "Candidate",
    "Decision",
    "PendingItem",
    "GovernanceEngine",
    "reviewers_needed",
    "Wave",
    "MondayScenario",
    "MondayReport",
    "monday_scenario",
    "simulate_monday",
]

# --------------------------------------------------------------------------
# Константы (готово, не менять)
# --------------------------------------------------------------------------

# Что делать с элементом очереди, которого не проверили за срок.
TIMEOUT_REFUSE = "refuse"              # безопасный отказ: пользователь ответа не получает
TIMEOUT_ESCALATE = "escalate"          # повышаем внимание и даём второй срок; не уложились — отказ
TIMEOUT_AUTO_APPROVE = "auto_approve"  # отдать как есть: допустимо только для низкого риска
TIMEOUTS = (TIMEOUT_REFUSE, TIMEOUT_ESCALATE, TIMEOUT_AUTO_APPROVE)

RISKY_TIERS = (RISK_HIGH, RISK_CRITICAL)
TIER_SCORE: Mapping[str, float] = MappingProxyType(
    {RISK_LOW: 0.1, RISK_MEDIUM: 0.4, RISK_HIGH: 0.8, RISK_CRITICAL: 1.0}
)  # числовой риск для ReviewItem из app.hitl.review_queue

ACTION_RELEASE = "release"  # ответ уходит пользователю
ACTION_QUEUE = "queue"      # ответ ждёт человека
ACTION_REFUSE = "refuse"    # безопасный отказ: ответ не уходит

REASON_CONFIDENT = "confident"
REASON_LOW_CONFIDENCE = "low_confidence"
REASON_ALWAYS_REVIEW = "always_review"
REASON_FORCED_CATEGORY = "forced_category"
REASON_QUEUE_FULL = "queue_full"
REASON_REVIEWER_APPROVED = "reviewer_approved"
REASON_REVIEWER_REJECTED = "reviewer_rejected"
REASON_SLA_ESCALATED = "sla_escalated"
REASON_SLA_REFUSED = "sla_refused"
REASON_SLA_AUTO_APPROVED = "sla_auto_approved"
REASON_ESCALATION_EXPIRED = "escalation_expired"

EV_RELEASED_AUTO = "released_auto"
EV_QUEUED = "queued"
EV_REFUSED_OVERFLOW = "refused_overflow"
EV_REVIEW_APPROVED = "review_approved"
EV_REVIEW_REJECTED = "review_rejected"
EV_ESCALATED = "escalated"
EV_TIMEOUT_REFUSED = "timeout_refused"
EV_TIMEOUT_AUTO_APPROVED = "timeout_auto_approved"
EV_POLICY_PUBLISHED = "policy_published"

OUTCOME_RELEASED = "released"
OUTCOME_REFUSED = "refused"
OUTCOME_QUEUED = "queued"

ACTOR_SYSTEM = "system"
ACTOR_TIMEOUT = "system:timeout"


def is_human(actor: str) -> bool:
    return bool(actor) and not actor.startswith("system")


class PolicyError(ValueError):
    """Политика описана неверно (структура, типы, неизвестные значения)."""


class PolicyRejected(PolicyError):
    """Политика структурно верна, но нарушает правила governance. Коды проблем — в .problems."""

    def __init__(self, problems: Sequence[str]) -> None:
        self.problems = tuple(problems)
        super().__init__("; ".join(self.problems))


class PolicyVersionError(PolicyError):
    """Версия новой политики не следует сразу за последней опубликованной."""


class UnknownPolicyError(KeyError):
    """Политики с таким именем (или версией) нет в реестре."""


class UnknownItemError(KeyError):
    """Элемента с таким id нет в очереди проверки."""


# --------------------------------------------------------------------------
# Политика как данные
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class TierRule:
    risk: str
    review_below: float            # уверенность строго ниже порога -> на проверку
    sla_s: float                   # срок проверки с момента постановки в очередь
    on_timeout: str                # TIMEOUT_*
    always_review: bool = False    # на проверку независимо от уверенности
    escalation_sla_s: float = 0.0  # второй срок после эскалации (нужен при on_timeout=escalate)

    def __post_init__(self) -> None:
        if self.risk not in RISKS:
            raise PolicyError(f"неизвестный класс риска: {self.risk!r}")
        if self.on_timeout not in TIMEOUTS:
            raise PolicyError(f"неизвестное действие по таймауту: {self.on_timeout!r}")
        if not 0.0 <= self.review_below <= 1.0:
            raise PolicyError("review_below должен быть в диапазоне [0, 1]")
        if not self.sla_s > 0 or not math.isfinite(self.sla_s):
            raise PolicyError("sla_s должен быть положительным конечным числом")
        if self.escalation_sla_s < 0:
            raise PolicyError("escalation_sla_s не может быть отрицательным")


@dataclass(frozen=True)
class HitlPolicy:
    name: str
    version: int
    tiers: tuple[TierRule, ...]
    forced_categories: frozenset[str] = frozenset()  # категории, которые проверяет человек при любом риске
    queue_limit: int = 500                           # максимум элементов в очереди проверки
    reserve_for_risky: int = 0                       # места, доступные только high/critical
    prioritize_by_risk: bool = True                  # ревьюеры берут сначала высокий риск; False — по порядку поступления

    def __post_init__(self) -> None:
        if not self.name:
            raise PolicyError("name не может быть пустым")
        if self.version < 1:
            raise PolicyError("version должна быть не меньше 1")
        risks = [t.risk for t in self.tiers]
        if len(set(risks)) != len(risks):
            raise PolicyError("класс риска описан в политике больше одного раза")

    def rule_for(self, risk: str) -> TierRule:
        for tier in self.tiers:
            if tier.risk == risk:
                return tier
        raise PolicyError(f"в политике {self.name} v{self.version} нет правила для риска {risk!r}")


def validate_policy(policy: HitlPolicy) -> list[str]:
    # TODO: собрать коды проблем (строки) и вернуть sorted(set(problems)); пустой список — политика допустима
    # TODO: f"missing_tier:{risk}" — для класса из RISKS нет правила
    # TODO: f"auto_approve_risky:{risk}" — on_timeout=auto_approve у любого класса, кроме RISK_LOW
    # TODO: f"escalation_sla_missing:{risk}" — on_timeout=escalate, а escalation_sla_s <= 0
    # TODO: "critical_not_always_review" — у RISK_CRITICAL always_review=False (если правило есть)
    # TODO: обход RISKS от низкого к высокому, сравнение с предыдущим ЗАДАННЫМ классом:
    #       f"non_monotonic_threshold:{risk}" — review_below меньше, чем у предыдущего;
    #       f"sla_inverted:{risk}" — sla_s больше, чем у предыдущего
    # TODO: "queue_limit_invalid" (queue_limit < 1); "reserve_invalid" (reserve_for_risky < 0 или >= queue_limit)
    raise NotImplementedError


def policy_to_dict(policy: HitlPolicy) -> dict[str, Any]:
    # TODO: name, version, queue_limit, reserve_for_risky, prioritize_by_risk, forced_categories (отсортированный список),
    #       tiers: {risk: {review_below, sla_s, on_timeout, always_review, escalation_sla_s}} в порядке policy.tiers
    raise NotImplementedError


def policy_from_dict(data: Mapping[str, Any]) -> HitlPolicy:
    # TODO: обратное преобразование. Необязательные поля: always_review=False, escalation_sla_s=0.0, forced_categories=(),
    #       queue_limit=500, reserve_for_risky=0, prioritize_by_risk=True
    # TODO: KeyError/TypeError/ValueError/AttributeError при разборе -> PolicyError (raise ... from exc);
    #       PolicyError из TierRule/HitlPolicy пропускайте как есть
    raise NotImplementedError


def policy_from_yaml(text: str) -> HitlPolicy:
    data = yaml.safe_load(text)
    if not isinstance(data, Mapping):
        raise PolicyError("ожидался YAML-словарь")
    return policy_from_dict(data)


def policy_digest(policy: HitlPolicy) -> str:
    # TODO: sha256 (hex) от json.dumps(policy_to_dict(policy), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    #       в UTF-8; порядок tiers на хэш влиять не должен
    raise NotImplementedError


def default_policy(*, name: str = "assistant-hitl", version: int = 2) -> HitlPolicy:
    """Политика после разбора инцидента: никакого auto-approve выше низкого риска."""
    return HitlPolicy(
        name=name,
        version=version,
        tiers=(
            TierRule(RISK_LOW, 0.5, 4 * 3600.0, TIMEOUT_AUTO_APPROVE),
            TierRule(RISK_MEDIUM, 0.7, DEFAULT_SLA_BY_PRIORITY[PRIORITY_NORMAL], TIMEOUT_ESCALATE,
                     escalation_sla_s=3600.0),
            TierRule(RISK_HIGH, 0.9, DEFAULT_SLA_BY_PRIORITY[PRIORITY_HIGH], TIMEOUT_ESCALATE,
                     escalation_sla_s=1800.0),
            TierRule(RISK_CRITICAL, 1.0, DEFAULT_SLA_BY_PRIORITY[PRIORITY_URGENT], TIMEOUT_REFUSE,
                     always_review=True),
        ),
        forced_categories=frozenset({"regulatory"}),
        queue_limit=600,
        reserve_for_risky=150,
    )


def legacy_policy(*, name: str = "assistant-hitl", version: int = 1) -> HitlPolicy:
    """Политика «ради SLA»: через 4 часа без проверки ответ одобряется автоматически, при любом риске."""
    return HitlPolicy(
        name=name,
        version=version,
        tiers=(
            TierRule(RISK_LOW, 0.5, DEFAULT_SLA_SECONDS, TIMEOUT_AUTO_APPROVE),
            TierRule(RISK_MEDIUM, 0.7, DEFAULT_SLA_SECONDS, TIMEOUT_AUTO_APPROVE),
            TierRule(RISK_HIGH, 0.9, DEFAULT_SLA_SECONDS, TIMEOUT_AUTO_APPROVE),
            TierRule(RISK_CRITICAL, 1.0, DEFAULT_SLA_SECONDS, TIMEOUT_AUTO_APPROVE, always_review=True),
        ),
        queue_limit=1_000_000,
        prioritize_by_risk=False,
    )


# --------------------------------------------------------------------------
# Источник политик и реестр версий
# --------------------------------------------------------------------------


class PolicySource(Protocol):
    def active(self, name: str) -> HitlPolicy: ...

    def get(self, name: str, version: int) -> HitlPolicy: ...

    def digest(self, name: str, version: int) -> str: ...


class StaticPolicySource:
    """Одна политика без проверок: нужна симулятору, чтобы прогнать и опасную политику тоже."""

    def __init__(self, policy: HitlPolicy) -> None:
        self._policy = policy
        self._digest = policy_digest(policy)

    def active(self, name: str) -> HitlPolicy:
        return self._policy

    def get(self, name: str, version: int) -> HitlPolicy:
        if version != self._policy.version:
            raise UnknownPolicyError((name, version))
        return self._policy

    def digest(self, name: str, version: int) -> str:
        self.get(name, version)
        return self._digest


class AuditTrail:
    """Журнал только для добавления; события — AuditEvent из app.hitl.approval, цепочка хэшей."""

    def __init__(self, clock: ClockFn) -> None:
        # TODO: сохранить clock; self._events: list[AuditEvent] = []; self._lock = threading.Lock()
        raise NotImplementedError

    def append(
        self,
        event: str,
        item_id: str,
        *,
        actor: str = "",
        reason: str = "",
        details: Mapping[str, Any] | None = None,
    ) -> AuditEvent:
        # TODO: под self._lock: prev_hash = hash последнего события или GENESIS_HASH; seq = число событий + 1; ts = float(clock())
        # TODO: AuditEvent(seq, ts, request_id=item_id, event, actor, reason, action_hash="", details=MappingProxyType(dict(details or {})),
        #       prev_hash, hash="") -> hash = compute_event_hash(prev_hash, _event_payload(черновик)); вернуть и сохранить итоговое событие
        raise NotImplementedError

    def events(self, item_id: str | None = None) -> tuple[AuditEvent, ...]:
        # TODO: tuple всех событий по порядку; item_id задан — только события этого элемента
        raise NotImplementedError

    def __len__(self) -> int:
        # TODO: число событий
        raise NotImplementedError


def find_tampering(events: Sequence[AuditEvent]) -> int | None:
    # TODO: идти по событиям, держа prev_hash (начало — GENESIS_HASH); вернуть индекс (с нуля) первого события, у которого:
    #       seq != index + 1, или event.prev_hash != prev_hash, или event.hash != compute_event_hash(prev_hash, _event_payload(event))
    # TODO: пустая последовательность и целая цепочка -> None
    raise NotImplementedError


def verify_trail(events: Sequence[AuditEvent]) -> bool:
    return find_tampering(events) is None


@dataclass(frozen=True)
class Provenance:
    item_id: str
    actor: str
    ts: float
    event: str
    reason: str
    policy: str
    policy_version: int
    policy_digest: str
    rule: str
    tier: str
    human: bool


def release_provenance(events: Sequence[AuditEvent], item_id: str) -> Provenance | None:
    # TODO: найти ПОСЛЕДНЕЕ событие item_id с details["outcome"] == OUTCOME_RELEASED; нет такого — None
    # TODO: собрать Provenance: actor, ts, event, reason из события; policy, policy_version, policy_digest, rule, tier — из details;
    #       human = is_human(actor)
    raise NotImplementedError


def timeout_releases(events: Sequence[AuditEvent], tiers: Sequence[str] = RISKY_TIERS) -> list[str]:
    # TODO: id элементов (в порядке журнала) из событий EV_TIMEOUT_AUTO_APPROVED, у которых details["tier"] in tiers
    raise NotImplementedError


class PolicyRegistry:
    def __init__(self, clock: ClockFn, trail: AuditTrail | None = None) -> None:
        self._clock = clock
        self._trail = trail
        self._versions: dict[str, list[HitlPolicy]] = {}

    def publish(self, policy: HitlPolicy, *, actor: str) -> str:
        # TODO: problems = validate_policy(policy); есть -> raise PolicyRejected(problems) (состояние и журнал не меняются)
        # TODO: версии идут подряд с 1: ожидается len(история) + 1, иначе PolicyVersionError
        # TODO: сохранить в self._versions[policy.name]; digest = policy_digest(policy)
        # TODO: есть self._trail — append(EV_POLICY_PUBLISHED, f"policy:{name}", actor=actor, reason="published",
        #       details={"policy": name, "policy_version": версия, "policy_digest": digest}); вернуть digest
        raise NotImplementedError

    def active(self, name: str) -> HitlPolicy:
        # TODO: последняя опубликованная версия; политики с таким именем нет — UnknownPolicyError(name)
        raise NotImplementedError

    def get(self, name: str, version: int) -> HitlPolicy:
        # TODO: версия N (с 1); нет имени или версии — UnknownPolicyError((name, version))
        raise NotImplementedError

    def digest(self, name: str, version: int) -> str:
        # TODO: policy_digest(self.get(name, version))
        raise NotImplementedError

    def versions(self, name: str) -> tuple[int, ...]:
        # TODO: tuple номеров версий по порядку; неизвестное имя — ()
        raise NotImplementedError


# --------------------------------------------------------------------------
# Движок решений
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Candidate:
    item_id: str
    tenant: str
    risk: str
    confidence: float
    category: str = ""
    payload: str = ""

    def __post_init__(self) -> None:
        if not self.item_id:
            raise ValueError("Candidate.item_id не может быть пустым")
        if self.risk not in RISKS:
            raise ValueError(f"неизвестный класс риска: {self.risk!r}")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("Candidate.confidence должна быть в диапазоне [0, 1]")


@dataclass(frozen=True)
class Decision:
    item_id: str
    action: str
    reason: str
    policy: str
    policy_version: int
    rule: str
    event_seq: int


@dataclass(frozen=True)
class PendingItem:
    candidate: Candidate
    review_item: ReviewItem
    policy: str
    policy_version: int
    policy_digest: str
    enqueued_at: float
    deadline: float
    seq: int
    prioritized: bool = True
    escalated: bool = False


class GovernanceEngine:
    def __init__(self, source: PolicySource, policy_name: str, trail: AuditTrail, clock: ClockFn) -> None:
        self._source = source
        self._name = policy_name
        self._trail = trail
        self._clock = clock
        self._pending: dict[str, PendingItem] = {}
        self._seq = 0

    # --- готовые помощники ------------------------------------------------

    def _record(
        self,
        event: str,
        cand: Candidate,
        *,
        actor: str,
        reason: str,
        rule: str,
        outcome: str,
        policy: str,
        version: int,
        digest: str,
        extra: Mapping[str, Any] | None = None,
    ):
        details: dict[str, Any] = {
            "policy": policy,
            "policy_version": version,
            "policy_digest": digest,
            "tier": cand.risk,
            "rule": rule,
            "outcome": outcome,
            "tenant": cand.tenant,
            "confidence": cand.confidence,
        }
        if extra:
            details.update(extra)
        return self._trail.append(event, cand.item_id, actor=actor, reason=reason, details=details)

    def _decision(self, cand: Candidate, action: str, reason: str, rule: str, version: int, ev: AuditEvent) -> Decision:
        return Decision(cand.item_id, action, reason, self._name, version, rule, ev.seq)

    @staticmethod
    def _order_key(p: PendingItem) -> tuple:
        if not p.prioritized:
            return (0, False, 0.0, p.seq)  # по порядку поступления
        return (-RISKS.index(p.candidate.risk), not p.escalated, p.deadline, p.seq)

    def depth(self) -> int:
        return len(self._pending)

    def depth_by_tier(self) -> dict[str, int]:
        counts = Counter(p.candidate.risk for p in self._pending.values())
        return {risk: counts.get(risk, 0) for risk in RISKS}

    # --- задание ----------------------------------------------------------

    def pending(self) -> tuple[PendingItem, ...]:
        # TODO: tuple элементов очереди, отсортированных по self._order_key
        raise NotImplementedError

    def submit(self, cand: Candidate) -> Decision:
        # TODO: дубликат item_id в очереди -> DuplicateItemError; now = float(clock()); policy = source.active(name); digest = source.digest(...)
        # TODO: нужна ли проверка человеком, причина и rule (в таком порядке приоритета):
        #       cand.category in policy.forced_categories -> REASON_FORCED_CATEGORY, rule f"forced_category:{category}"
        #       rule.always_review -> REASON_ALWAYS_REVIEW, f"tier:{risk}:always_review"
        #       cand.confidence < rule.review_below (строго) -> REASON_LOW_CONFIDENCE, f"tier:{risk}:review_below"
        # TODO: проверка не нужна -> self._record(EV_RELEASED_AUTO, ..., actor=ACTOR_SYSTEM, reason=REASON_CONFIDENT,
        #       rule=f"tier:{risk}:confidence_ok", outcome=OUTCOME_RELEASED) и Decision с ACTION_RELEASE
        # TODO: переполнение: depth = len(self._pending); limit = queue_limit для RISKY_TIERS, иначе queue_limit - reserve_for_risky;
        #       depth >= limit -> EV_REFUSED_OVERFLOW (outcome refused, rule "queue_limit", extra={"depth": depth, "limit": limit}),
        #       ACTION_REFUSE, REASON_QUEUE_FULL; в очередь НЕ ставить и НЕ выпускать
        # TODO: иначе поставить в очередь: self._seq += 1; ReviewItem(item_id, payload, confidence, risk=TIER_SCORE[риск],
        #       skill=category, sla_seconds=rule.sla_s, kind="answer"); PendingItem(... enqueued_at=now, deadline=now + rule.sla_s,
        #       seq, prioritized=policy.prioritize_by_risk); EV_QUEUED (outcome queued, extra={"deadline": ...}), ACTION_QUEUE
        raise NotImplementedError

    def review(self, item_id: str, reviewer: str, verdict: str, note: str = "") -> Decision:
        # TODO: reviewer пустой -> ValueError; verdict не VERDICT_APPROVE/VERDICT_REJECT -> ValueError (элемент при ошибке остаётся в очереди)
        # TODO: элемента нет в очереди -> UnknownItemError(item_id); иначе убрать его из self._pending
        # TODO: extra={"note": note, "waited_s": clock() - enqueued_at}; контекст политики — из PendingItem (версия при поступлении!)
        # TODO: approve -> EV_REVIEW_APPROVED, actor=reviewer, reason=REASON_REVIEWER_APPROVED, rule="human_review", outcome released, ACTION_RELEASE
        #       reject  -> EV_REVIEW_REJECTED, reason=REASON_REVIEWER_REJECTED, outcome refused, ACTION_REFUSE
        raise NotImplementedError

    def expire(self) -> list[Decision]:
        # TODO: due = элементы с deadline <= now, в порядке self._order_key; для каждого политика берётся ПО ВЕРСИИ ЭЛЕМЕНТА:
        #       rule = self._source.get(item.policy, item.policy_version).rule_for(риск); rule_id = f"tier:{risk}:on_timeout:{rule.on_timeout}"
        # TODO: escalate и ещё не эскалирован -> заменить элемент (dataclasses.replace) на escalated=True, deadline=now + rule.escalation_sla_s;
        #       EV_ESCALATED, actor=ACTOR_TIMEOUT, reason=REASON_SLA_ESCALATED, outcome queued; Decision(ACTION_QUEUE)
        # TODO: иначе элемент убирается из очереди: auto_approve -> EV_TIMEOUT_AUTO_APPROVED, REASON_SLA_AUTO_APPROVED, outcome released, ACTION_RELEASE;
        #       refuse (и повторный срок эскалированного) -> EV_TIMEOUT_REFUSED, reason REASON_SLA_REFUSED (для эскалированного
        #       REASON_ESCALATION_EXPIRED), outcome refused, ACTION_REFUSE; во всех событиях extra={"waited_s": now - enqueued_at}
        # TODO: вернуть список Decision в порядке обработки
        raise NotImplementedError


def reviewers_needed(items_per_day: float, items_per_reviewer_day: float, utilization: float = 0.8) -> int:
    # TODO: items_per_reviewer_day <= 0 или utilization вне (0, 1] -> ValueError; items_per_day <= 0 -> 0
    # TODO: иначе ceil(items_per_day / (items_per_reviewer_day * utilization)) с поправкой на шум float (вычтите 1e-9 перед ceil)
    raise NotImplementedError


# --------------------------------------------------------------------------
# Симуляция «понедельник после загрузки документов»
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Wave:
    start_s: float
    end_s: float
    count: int
    confidence_mean: float


@dataclass(frozen=True)
class MondayScenario:
    duration_s: float
    waves: tuple[Wave, ...]
    tier_weights: Mapping[str, float]
    regulatory_share: float
    defect_base: Mapping[str, float]
    reviewers: int
    reviews_per_reviewer_hour: float
    shift_start_s: float
    shift_end_s: float
    catch_rate: float = 0.95
    false_reject_rate: float = 0.02
    step_s: float = 60.0
    seed: int = 7


@dataclass(frozen=True)
class MondayReport:
    policy: str
    policy_version: int
    arrived: int
    released_auto: int
    queued: int
    refused_overflow: int
    reviewed: int
    escalations: int
    timeout_auto_approved: int
    timeout_refused: int
    risky_auto_approved: int
    defective_delivered: int
    defective_unreviewed: int
    max_depth: int
    max_depth_at_s: float
    end_depth: int
    wait_p95_s: float
    sla_breaches: int
    refused_total: int
    audit_events: int
    audit_ok: bool
    audit_timeout_risky: int


def monday_scenario(*, seed: int = 7) -> MondayScenario:
    """t=0 — понедельник 06:00. В выходные загрузили регуляторный пакет, уверенность упала.

    Параметры подобраны так, чтобы при политике v1 очередь доходила примерно до 1 400, а правило
    «4 часа» выпускало порядка 200-250 рискованных ответов (масштаб из истории урока). Это калибровка
    сценария под известный итог, а не измерение: числа показывают механику, а не прогноз.
    """
    return MondayScenario(
        duration_s=12 * 3600.0,
        waves=(
            Wave(0.0, 3 * 3600.0, 300, 0.70),            # 06:00-09:00: ранние пользователи, ревьюеров ещё нет
            Wave(3 * 3600.0, 4.5 * 3600.0, 2500, 0.58),  # 09:00-10:30: утренний пик, пакет документов ещё сырой
            Wave(4.5 * 3600.0, 12 * 3600.0, 2400, 0.78), # остаток дня: нагрузка спадает
        ),
        tier_weights={RISK_LOW: 0.45, RISK_MEDIUM: 0.30, RISK_HIGH: 0.20, RISK_CRITICAL: 0.05},
        regulatory_share=0.15,
        defect_base={RISK_LOW: 0.02, RISK_MEDIUM: 0.04, RISK_HIGH: 0.08, RISK_CRITICAL: 0.10},
        reviewers=14,
        reviews_per_reviewer_hour=14.0,
        shift_start_s=3 * 3600.0,
        shift_end_s=11 * 3600.0,
        seed=seed,
    )


def _arrivals(scenario: MondayScenario) -> list[tuple[float, Candidate, bool]]:
    """Готово: (время, кандидат, скрытый дефект). Дефект знает только симулятор, движок его не видит."""
    rng = random.Random(scenario.seed)
    tiers = list(scenario.tier_weights)
    weights = [scenario.tier_weights[t] for t in tiers]
    out: list[tuple[float, Candidate, bool]] = []
    n = 0
    for wave in scenario.waves:
        span = wave.end_s - wave.start_s
        for i in range(wave.count):
            n += 1
            t = wave.start_s + (i + 0.5) / wave.count * span
            risk = rng.choices(tiers, weights)[0]
            conf = min(1.0, max(0.0, rng.gauss(wave.confidence_mean, 0.15)))
            category = "regulatory" if rng.random() < scenario.regulatory_share else "general"
            p_defect = min(1.0, scenario.defect_base[risk] * 2.0 * (1.0 - conf))
            defective = rng.random() < p_defect
            cand = Candidate(f"a{n:05d}", "tenant", risk, conf, category)
            out.append((t, cand, defective))
    return out


def simulate_monday(policy: HitlPolicy, scenario: MondayScenario | None = None) -> MondayReport:
    # TODO: scenario = scenario or monday_scenario(); clock = ManualClock(0.0); trail = AuditTrail(clock);
    #       engine = GovernanceEngine(StaticPolicySource(policy), policy.name, trail, clock); arrivals = _arrivals(scenario)
    #       rng = random.Random(scenario.seed + 1) — ровно по одному rng.random() на каждую проверку человеком
    # TODO: steps = ceil(duration_s / step_s) шагов; на каждом: clock.advance(step_s); now = clock();
    #       1) все поступления с t <= now -> engine.submit (считать arrived/released_auto/queued/refused_overflow);
    #       2) engine.expire(): эскалация -> escalations и sla_breaches; auto-approve -> timeout_auto_approved, sla_breaches,
    #          risky_auto_approved (если класс в RISKY_TIERS); refuse -> timeout_refused (и sla_breaches, только если reason == REASON_SLA_REFUSED);
    #       3) смена ревьюеров (shift_start_s <= now < shift_end_s): credit += reviewers * reviews_per_reviewer_hour * step_s / 3600;
    #          take = int(credit); credit -= take; для первых take элементов engine.pending() (снимок): defective = скрытый дефект;
    #          reject = rng.random() < (catch_rate если defective иначе false_reject_rate); wait = now - enqueued_at -> в список ожиданий;
    #          engine.review(...) от f"reviewer-{n}"; считать reviewed; отказ -> review_rejected;
    #       4) max_depth и момент, когда он достигнут (первый максимум)
    # TODO: итоги: wait_p95_s — 95-й перцентиль по ближайшему рангу (ceil(0.95 * n)-е по возрастанию; нет проверок — 0.0);
    #       defective_delivered — выпущенные пользователю скрытые дефекты; defective_unreviewed — из них без проверки человеком;
    #       refused_total = refused_overflow + timeout_refused + отказы ревьюеров; audit_ok = verify_trail(...);
    #       audit_timeout_risky = len(timeout_releases(events)); остальные поля MondayReport — счётчики прогона
    raise NotImplementedError
