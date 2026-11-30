from __future__ import annotations

import hashlib
import hmac
import json
import math
import threading
import time
from dataclasses import dataclass, replace
from typing import Any, Iterable, Mapping, Protocol

from app.agents.tool_safety import ConfirmationError
from app.agents.trajectory import ClockFn
from app.routing.tool_guard import ToolCall

__all__ = [
    "RISK_LOW",
    "RISK_MEDIUM",
    "RISK_HIGH",
    "RISK_CRITICAL",
    "RISKS",
    "LEVEL_AUTO",
    "LEVEL_SINGLE",
    "LEVEL_DUAL",
    "LEVEL_BOARD",
    "LEVELS",
    "STATUS_PENDING",
    "STATUS_APPROVED",
    "STATUS_REJECTED",
    "STATUS_INVALIDATED",
    "STATUS_CONSUMED",
    "STATUS_EXPIRED",
    "DECISION_APPROVE",
    "DECISION_REJECT",
    "EVENT_SUBMITTED",
    "EVENT_AUTO_APPROVED",
    "EVENT_APPROVED",
    "EVENT_REJECTED",
    "EVENT_REFUSED",
    "EVENT_INVALIDATED",
    "EVENT_TOKEN_ISSUED",
    "GENESIS_HASH",
    "REASON_NOT_FOUND",
    "REASON_REASON_REQUIRED",
    "REASON_HASH_MISMATCH",
    "REASON_SELF_APPROVAL",
    "REASON_DUPLICATE_APPROVER",
    "REASON_ROLE_DENIED",
    "REASON_TOO_FAST",
    "REASON_ALREADY_APPROVED",
    "REASON_REJECTED",
    "REASON_INVALIDATED",
    "REASON_EXPIRED",
    "REASON_NOT_APPROVED",
    "REASON_ALREADY_USED",
    "REASON_BAD_SIGNATURE",
    "REASON_TENANT_MISMATCH",
    "REASON_GUARD_REFUSED",
    "ApprovalError",
    "ActionProposal",
    "Approver",
    "Stage",
    "ApprovalPolicy",
    "LevelDecision",
    "ApprovalRecord",
    "ApprovalRequest",
    "Explanation",
    "AuditEvent",
    "AuditLog",
    "ApprovalStore",
    "InMemoryApprovalStore",
    "ConfirmationIssuer",
    "ApprovalPipeline",
    "default_policy",
    "action_hash",
    "sign_record",
    "verify_record",
    "compute_event_hash",
]

# Риск действия, который указывает тот, кто его предлагает (классификатор или владелец процесса).
RISK_LOW = "low"
RISK_MEDIUM = "medium"
RISK_HIGH = "high"
RISK_CRITICAL = "critical"
RISKS = (RISK_LOW, RISK_MEDIUM, RISK_HIGH, RISK_CRITICAL)  # от меньшего к большему

# Уровень одобрения: сколько этапов нужно пройти. Порядок в кортеже — порядок строгости.
LEVEL_AUTO = "auto"      # одобрение человека не требуется (запись в журнале остаётся)
LEVEL_SINGLE = "single"  # один этап
LEVEL_DUAL = "dual"      # два этапа, два разных человека
LEVEL_BOARD = "board"    # три этапа
LEVELS = (LEVEL_AUTO, LEVEL_SINGLE, LEVEL_DUAL, LEVEL_BOARD)

# Статусы запроса. STATUS_EXPIRED не хранится: он вычисляется по часам.
STATUS_PENDING = "pending"
STATUS_APPROVED = "approved"
STATUS_REJECTED = "rejected"
STATUS_INVALIDATED = "invalidated"  # действие изменилось или подпись не сошлась
STATUS_CONSUMED = "consumed"        # токен подтверждения уже выдан: одобрение использовано
STATUS_EXPIRED = "expired"

DECISION_APPROVE = "approve"
DECISION_REJECT = "reject"

# Типы событий аудит-журнала.
EVENT_SUBMITTED = "submitted"
EVENT_AUTO_APPROVED = "auto_approved"
EVENT_APPROVED = "approved"
EVENT_REJECTED = "rejected"
EVENT_REFUSED = "refused"          # попытка решения отклонена; код причины в details["code"]
EVENT_INVALIDATED = "invalidated"
EVENT_TOKEN_ISSUED = "token_issued"

# prev_hash первого события журнала.
GENESIS_HASH = "0" * 64

# Коды причин ApprovalError.code.
REASON_NOT_FOUND = "not_found"
REASON_REASON_REQUIRED = "reason_required"
REASON_HASH_MISMATCH = "hash_mismatch"
REASON_SELF_APPROVAL = "self_approval"
REASON_DUPLICATE_APPROVER = "duplicate_approver"
REASON_ROLE_DENIED = "role_denied"
REASON_TOO_FAST = "too_fast"
REASON_ALREADY_APPROVED = "already_approved"
REASON_REJECTED = "rejected"
REASON_INVALIDATED = "invalidated"
REASON_EXPIRED = "expired"
REASON_NOT_APPROVED = "not_approved"
REASON_ALREADY_USED = "already_used"
REASON_BAD_SIGNATURE = "bad_signature"
REASON_TENANT_MISMATCH = "tenant_mismatch"
REASON_GUARD_REFUSED = "guard_refused"


class ApprovalError(Exception):
    """Решение или использование одобрения отклонено. code — одно из REASON_*."""

    def __init__(self, code: str, message: str = "") -> None:
        super().__init__(f"{code}: {message}" if message else code)
        self.code = code
        self.message = message


# --------------------------------------------------------------------------
# Типы данных (готово, не менять)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ActionProposal:
    """Действие, которое AI-система предлагает выполнить. Именно его видит и одобряет человек."""

    tool: str
    arguments: Mapping[str, Any]
    requester_id: str            # кто запросил: пользователь, от чьего имени работает ассистент
    tenant_id: str
    risk: str                    # одно из RISKS
    amount_rub: float = 0.0      # денежный масштаб действия; 0 — не денежное
    summary: str = ""            # текст для человека; в хэш НЕ входит


@dataclass(frozen=True)
class Approver:
    user_id: str
    roles: frozenset[str] = frozenset()


@dataclass(frozen=True)
class Stage:
    """Этап одобрения: кто вправе его пройти."""

    name: str
    roles: frozenset[str]


@dataclass(frozen=True)
class LevelDecision:
    level: str      # итоговый уровень
    by_risk: str    # уровень, который требует риск
    by_amount: str  # уровень, который требует сумма
    basis: str      # "risk", если строже риск; "amount", если строже сумма; "both", если поровну


@dataclass(frozen=True)
class ApprovalPolicy:
    """Политика: как из риска и суммы получается уровень и какие этапы на каждом уровне."""

    risk_levels: Mapping[str, str]                    # риск -> минимальный уровень
    amount_tiers: tuple[tuple[float, str], ...]       # (порог в рублях, уровень): сумма >= порога требует уровень не ниже
    stages: Mapping[str, tuple[Stage, ...]]           # уровень -> этапы (у LEVEL_AUTO пусто)
    approval_ttl_s: float = 900.0                     # сколько живёт полностью одобренный запрос
    request_ttl_s: float = 86_400.0                   # сколько запрос может ждать решения
    min_review_s: float = 10.0                        # минимальное время между открытием этапа и решением

    def __post_init__(self) -> None:
        for risk in RISKS:
            if self.risk_levels.get(risk) not in LEVELS:
                raise ValueError(f"нет корректного уровня для риска {risk!r}")
        for threshold, level in self.amount_tiers:
            if threshold <= 0 or level not in LEVELS:
                raise ValueError(f"некорректная ступень суммы: {(threshold, level)!r}")
        for level in LEVELS:
            level_stages = self.stages.get(level, ())
            if level == LEVEL_AUTO and level_stages:
                raise ValueError("у уровня auto не бывает этапов")
            if level != LEVEL_AUTO and (not level_stages or any(not s.roles for s in level_stages)):
                raise ValueError(f"у уровня {level!r} нужны этапы с непустыми ролями")
        if self.approval_ttl_s <= 0 or self.request_ttl_s <= 0 or self.min_review_s < 0:
            raise ValueError("сроки должны быть положительными, min_review_s — неотрицательным")

    def level_for(self, proposal: ActionProposal) -> LevelDecision:
        # Уровень = максимум из «уровень по риску» и «уровень по сумме». Чистая функция.
        # TODO: proposal.risk не из RISKS -> ValueError (неизвестный риск нельзя считать низким: «fail closed»)
        # TODO: proposal.amount_rub < 0 или не конечное число (NaN, inf) -> ValueError
        # TODO: by_risk = self.risk_levels[risk]
        # TODO: by_amount = самый строгий уровень среди ступеней, у которых amount_rub >= порога; нет подходящих -> LEVEL_AUTO
        # TODO: level = более строгий из двух (сравнивайте по LEVELS.index);
        #       basis: "risk" если by_risk строже, "amount" если by_amount строже, "both" если равны
        ...


def default_policy() -> ApprovalPolicy:
    """Готово: политика примера. Менеджер -> финансовый контролёр -> финансовый директор."""
    manager = Stage("manager", frozenset({"manager"}))
    finance = Stage("finance", frozenset({"finance_controller"}))
    cfo = Stage("cfo", frozenset({"cfo"}))
    return ApprovalPolicy(
        risk_levels={RISK_LOW: LEVEL_AUTO, RISK_MEDIUM: LEVEL_SINGLE, RISK_HIGH: LEVEL_DUAL, RISK_CRITICAL: LEVEL_BOARD},
        amount_tiers=((100_000.0, LEVEL_SINGLE), (1_000_000.0, LEVEL_DUAL), (10_000_000.0, LEVEL_BOARD)),
        stages={
            LEVEL_AUTO: (),
            LEVEL_SINGLE: (manager,),
            LEVEL_DUAL: (manager, finance),
            LEVEL_BOARD: (manager, finance, cfo),
        },
    )


@dataclass(frozen=True)
class ApprovalRecord:
    """Подписанная запись решения одного этапа. Подпись покрывает и хэш действия, и причину."""

    request_id: str
    stage: str
    approver_id: str
    decision: str            # DECISION_APPROVE / DECISION_REJECT
    reason: str
    action_hash: str
    decided_at: float
    signature: str


@dataclass(frozen=True)
class ApprovalRequest:
    request_id: str
    proposal: ActionProposal
    action_hash: str
    level: str
    basis: str
    stages: tuple[Stage, ...]
    created_at: float
    records: tuple[ApprovalRecord, ...] = ()
    status: str = STATUS_PENDING          # хранимый статус; просроченность считает pipeline.status()
    approved_at: float | None = None      # момент последнего необходимого одобрения


@dataclass(frozen=True)
class Explanation:
    """Объяснение для аудитора: почему такой уровень и что решили люди."""

    request_id: str
    requester_id: str
    action_hash: str
    level: str
    basis: str
    stages: tuple[str, ...]           # имена всех этапов уровня
    decisions: tuple[ApprovalRecord, ...]
    missing_stages: tuple[str, ...]   # этапы, которые ещё не пройдены (пусто у одобренного или отклонённого)
    status: str                       # эффективный статус, с учётом сроков


@dataclass(frozen=True)
class AuditEvent:
    seq: int
    ts: float
    request_id: str
    event: str
    actor: str
    reason: str
    action_hash: str
    details: Mapping[str, Any]
    prev_hash: str
    hash: str


class ApprovalStore(Protocol):
    """Хранилище запросов. В production — таблица с версионированием строк; здесь — память."""

    def get(self, request_id: str) -> ApprovalRequest | None: ...

    def put(self, request: ApprovalRequest) -> None: ...


class InMemoryApprovalStore:
    def __init__(self) -> None:
        self._items: dict[str, ApprovalRequest] = {}
        self._lock = threading.Lock()

    def get(self, request_id: str) -> ApprovalRequest | None:
        with self._lock:
            return self._items.get(request_id)

    def put(self, request: ApprovalRequest) -> None:
        with self._lock:
            self._items[request.request_id] = request


class ConfirmationIssuer(Protocol):
    """Часть ToolGuard курса 7, нужная пайплайну: выдача токена подтверждения для вызова."""

    def confirm(self, ctx: Any, call: ToolCall, *, idempotency_key: str = "") -> str: ...


# --------------------------------------------------------------------------
# Канонизация, хэш действия, подпись, цепочка хэшей (канонизация готова)
# --------------------------------------------------------------------------


def _canonical(value: Any) -> str:
    # Готово: детерминированная запись значения. Целые float (1500.0) пишутся как int; NaN и inf -> ValueError.
    # Свой вариант канонизации намеренно: задание не зависит от того, выполнено ли задание курса 7 по tool_safety.
    def norm(v: Any) -> Any:
        if isinstance(v, bool) or v is None or isinstance(v, (str, int)):
            return v
        if isinstance(v, float):
            if not math.isfinite(v):
                raise ValueError("NaN и бесконечность нельзя записать в JSON")
            return int(v) if v.is_integer() else v
        if isinstance(v, Mapping):
            return {str(k): norm(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [norm(x) for x in v]
        raise TypeError(f"тип {type(v).__name__} не поддерживается")

    return json.dumps(norm(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def action_hash(proposal: ActionProposal) -> str:
    # Хэш того, что видит и одобряет человек: изменилось что-то из этого — одобрение больше не про это действие.
    # TODO: sha256 (hex, 64 символа) от _canonical({...}) в UTF-8, где словарь содержит ровно поля
    #       tool, arguments, tenant_id, requester_id, risk, amount_rub (summary НЕ входит: это текст для человека)
    # TODO: порядок ключей в arguments и 1500 против 1500.0 на результат не влияют (это уже делает _canonical)
    ...


def sign_record(secret: bytes, record: ApprovalRecord) -> str:
    # TODO: HMAC-SHA256 (hex) с секретом secret от _canonical([record.request_id, record.stage, record.approver_id,
    #       record.decision, record.action_hash, record.reason, round(record.decided_at * 1000)]) в UTF-8.
    #       Поле record.signature в подпись не входит
    ...


def verify_record(secret: bytes, record: ApprovalRecord) -> bool:
    # TODO: пересчитать подпись и сравнить с record.signature через hmac.compare_digest; исключений не бросать
    ...


def compute_event_hash(prev_hash: str, payload: Mapping[str, Any]) -> str:
    # Готово: хэш события цепочки. Подмена любого поля или перестановка событий ломает цепочку.
    return hashlib.sha256((prev_hash + "\n" + _canonical(payload)).encode("utf-8")).hexdigest()


def _event_payload(event: AuditEvent) -> dict[str, Any]:
    # Готово: поля события, которые входят в хэш (без самого hash).
    return {
        "seq": event.seq,
        "ts": event.ts,
        "request_id": event.request_id,
        "event": event.event,
        "actor": event.actor,
        "reason": event.reason,
        "action_hash": event.action_hash,
        "details": dict(event.details),
    }


# --------------------------------------------------------------------------
# Аудит-журнал
# --------------------------------------------------------------------------


class AuditLog:
    """Журнал событий только для добавления. Каждое событие хранит хэш предыдущего."""

    def __init__(self, *, clock: ClockFn = time.time) -> None:
        # TODO: сохранить clock; self._events: list[AuditEvent] = []; self._lock = threading.Lock()
        ...

    def append(
        self,
        event: str,
        request_id: str,
        *,
        actor: str = "",
        reason: str = "",
        action_hash: str = "",
        details: Mapping[str, Any] | None = None,
    ) -> AuditEvent:
        # TODO: под self._lock: seq = число событий + 1; ts = clock(); prev_hash = hash последнего события или GENESIS_HASH
        # TODO: details скопировать в новый dict (внешний словарь потом могут изменить)
        # TODO: собрать AuditEvent без hash (hash="" временно), посчитать compute_event_hash(prev_hash, _event_payload(...)),
        #       вернуть и сохранить событие с настоящим hash
        ...

    def events(self, request_id: str | None = None) -> tuple[AuditEvent, ...]:
        # TODO: копия всех событий в порядке добавления; request_id задан — только события этого запроса
        ...

    @staticmethod
    def verify_chain(events: Iterable[AuditEvent]) -> bool:
        # Проверка любой последовательности событий (например, выгрузки из хранилища). Исключений не бросает.
        # TODO: seq идут 1, 2, 3, ... без пропусков; prev_hash первого — GENESIS_HASH, остальных — hash предыдущего;
        #       hash каждого равен compute_event_hash(prev_hash, _event_payload(event)); пустая последовательность — True
        ...


# --------------------------------------------------------------------------
# Approval pipeline
# --------------------------------------------------------------------------


class ApprovalPipeline:
    """Запрос -> этапы одобрения -> проверка перед исполнением -> токен подтверждения ToolGuard.
    Каждый шаг и каждый отказ пишется в аудит-журнал. Все изменения запроса — под self._lock."""

    def __init__(
        self,
        policy: ApprovalPolicy,
        *,
        secret: bytes,
        clock: ClockFn = time.time,
        store: ApprovalStore | None = None,
        audit: AuditLog | None = None,
    ) -> None:
        # TODO: пустой secret -> ValueError
        # TODO: сохранить policy, secret, clock; self.store = store or InMemoryApprovalStore();
        #       self.audit = audit or AuditLog(clock=clock); self._lock = threading.RLock(); self._counter = 0
        ...

    def submit(self, proposal: ActionProposal) -> ApprovalRequest:
        # TODO: пустой requester_id или tenant_id -> ValueError; уровень — через self._policy.level_for (его ValueError пробросить)
        # TODO: request_id = f"apr_{n:06d}", n — счётчик с 1 (под замком); action_hash(proposal); этапы = policy.stages[level]
        # TODO: уровень LEVEL_AUTO -> статус STATUS_APPROVED, approved_at = now, событие EVENT_AUTO_APPROVED;
        #       иначе STATUS_PENDING и событие EVENT_SUBMITTED. actor = requester_id, action_hash в событии,
        #       в details: level, basis, risk, amount_rub, tool
        # TODO: сохранить в store и вернуть запрос
        ...

    def status(self, request_id: str) -> str:
        # TODO: запроса нет -> ApprovalError(REASON_NOT_FOUND)
        # TODO: STATUS_PENDING и now >= created_at + request_ttl_s -> STATUS_EXPIRED
        # TODO: STATUS_APPROVED и now >= approved_at + approval_ttl_s -> STATUS_EXPIRED
        # TODO: иначе хранимый статус
        ...

    def approve(self, request_id: str, approver: Approver, reason: str, *, seen_hash: str) -> ApprovalRequest:
        # seen_hash — хэш действия, который человек видел на экране в момент нажатия «одобрить».
        # Любой отказ: событие EVENT_REFUSED (actor = approver.user_id, reason = переданная причина,
        # details["code"] = код) и ApprovalError(код). Порядок проверок — первая сработавшая определяет код:
        # 1. запроса нет -> REASON_NOT_FOUND (событие писать не нужно: request_id неизвестен)
        # 2. эффективный статус не STATUS_PENDING: APPROVED -> REASON_ALREADY_APPROVED, REJECTED -> REASON_REJECTED,
        #    INVALIDATED -> REASON_INVALIDATED, CONSUMED -> REASON_ALREADY_USED, EXPIRED -> REASON_EXPIRED
        # 3. reason пуст после strip() -> REASON_REASON_REQUIRED
        # 4. seen_hash != request.action_hash -> REASON_HASH_MISMATCH (человек видел другое действие; запрос не инвалидируется)
        # 5. approver.user_id == proposal.requester_id -> REASON_SELF_APPROVAL
        # 6. этот человек уже подписал один из прошлых этапов этого запроса -> REASON_DUPLICATE_APPROVER
        # 7. текущий этап = stages[len(records)]; у approver нет ни одной из stage.roles -> REASON_ROLE_DENIED
        # 8. этап открыт с момента последнего одобрения (или created_at); now - opened < min_review_s -> REASON_TOO_FAST
        # Успех: ApprovalRecord(decision=DECISION_APPROVE, reason=reason.strip(), action_hash запроса, decided_at=now),
        # подписанная через sign_record (замените signature через dataclasses.replace). Запись добавляется в request.records.
        # Если пройден последний этап: status = STATUS_APPROVED, approved_at = now. Событие EVENT_APPROVED
        # (details: stage, stages_done, stages_total). Сохранить и вернуть обновлённый запрос.
        ...

    def reject(self, request_id: str, approver: Approver, reason: str) -> ApprovalRequest:
        # Отказ человека. Проверки 1-3 как у approve, затем роль на ТЕКУЩЕМ этапе (REASON_ROLE_DENIED).
        # Проверки self-approval и времени не применяются: отказать быстро и отказать по своему запросу безопасно.
        # Успех: подписанная запись с decision=DECISION_REJECT, status = STATUS_REJECTED, событие EVENT_REJECTED
        # (причина обязательна: без неё отказ не принимается). Отказы пишутся в журнал так же, как в approve.
        ...

    def authorize(self, request_id: str, proposal: ActionProposal) -> ApprovalRequest:
        # Проверка ПЕРЕД исполнением: годно ли одобрение для именно этого действия сейчас.
        # Отказ пишется как EVENT_REFUSED; порядок проверок:
        # 1. запроса нет -> REASON_NOT_FOUND
        # 2. хранимый статус: CONSUMED -> REASON_ALREADY_USED, REJECTED -> REASON_REJECTED, INVALIDATED -> REASON_INVALIDATED
        # 3. все записи: verify_record верна, record.action_hash == request.action_hash, записи идут по этапам
        #    (len(records) <= len(stages), stage записи i == stages[i].name) и для APPROVED их ровно len(stages).
        #    Нарушение -> статус STATUS_INVALIDATED, событие EVENT_INVALIDATED (details["code"] = REASON_BAD_SIGNATURE),
        #    ApprovalError(REASON_BAD_SIGNATURE)
        # 4. action_hash(proposal) != request.action_hash -> статус STATUS_INVALIDATED, событие EVENT_INVALIDATED
        #    (details: approved_hash, current_hash, code=REASON_HASH_MISMATCH), ApprovalError(REASON_HASH_MISMATCH)
        # 5. эффективный статус (self.status) EXPIRED -> REASON_EXPIRED; PENDING -> REASON_NOT_APPROVED
        # Успех: вернуть запрос. Состояние не меняется (токен ещё не выдан).
        ...

    def issue_confirmation(
        self,
        request_id: str,
        proposal: ActionProposal,
        guard: ConfirmationIssuer,
        ctx: Any,
        *,
        idempotency_key: str = "",
    ) -> str:
        # Одобрение -> токен подтверждения ToolGuard (курс 7). Выполняется под self._lock: двойной выдачи быть не должно.
        # TODO: request = self.authorize(request_id, proposal) (его ApprovalError пробросить как есть)
        # TODO: ctx.principal.tenant_id != proposal.tenant_id -> REASON_TENANT_MISMATCH (отказ с событием EVENT_REFUSED)
        # TODO: call = ToolCall(proposal.tool, dict(proposal.arguments)); token = guard.confirm(ctx, call, idempotency_key=...)
        # TODO: guard.confirm бросил ConfirmationError -> ApprovalError(REASON_GUARD_REFUSED, str(ошибка)) с событием
        #       EVENT_REFUSED; статус запроса остаётся STATUS_APPROVED (одобрение не потрачено)
        # TODO: успех: статус STATUS_CONSUMED, событие EVENT_TOKEN_ISSUED (токен в журнал НЕ писать), вернуть токен
        ...

    def explain(self, request_id: str) -> Explanation:
        # TODO: запроса нет -> ApprovalError(REASON_NOT_FOUND)
        # TODO: собрать Explanation: level/basis/action_hash/requester_id из запроса, stages — имена этапов,
        #       decisions = records, missing_stages = имена этапов после len(records) (пусто при REJECTED/INVALIDATED),
        #       status = self.status(request_id)
        ...
