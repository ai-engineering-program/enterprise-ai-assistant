from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping

from app.agents.agent_state import (
    SOURCE_MEMORY,
    SOURCE_MODEL_INFERENCE,
    SOURCE_SYSTEM_OF_RECORD,
    SOURCE_TOOL_RESULT,
    SOURCE_USER_CONFIRMED,
    SOURCES,
    FactStore,
)
from app.context.long_term_memory import ClockFn

__all__ = [
    "TRUST_UNTRUSTED",
    "TRUST_LOW",
    "TRUST_MEDIUM",
    "TRUST_HIGH",
    "TRUST_LEGACY",
    "TRUST_BY_SOURCE",
    "REASON_OK",
    "REASON_INVALID",
    "REASON_TOO_LONG",
    "REASON_UNKNOWN_SOURCE",
    "REASON_UNTRUSTED_SOURCE",
    "REASON_KEY_NOT_ALLOWED",
    "REASON_OVERRIDE_DENIED",
    "REASON_SCOPE_MISMATCH",
    "ACTION_WRITE",
    "ACTION_READ",
    "DEFAULT_WRITABLE_KEYS",
    "DEFAULT_MAX_VALUE_CHARS",
    "DEFAULT_POLICY",
    "ScopeViolationError",
    "MemoryScope",
    "Provenance",
    "GuardPolicy",
    "WriteRequest",
    "GuardDecision",
    "AuditEntry",
    "AuditLog",
    "ProvenanceIndex",
    "GuardedFact",
    "WriteResult",
    "MemoryGuard",
    "ScopedMemory",
    "ScopedFactStore",
    "trust_of",
    "normalize_key",
    "value_digest",
    "evaluate_write",
]

# --------------------------------------------------------------------------
# Уровни доверия: чем больше число, тем сильнее источник
# --------------------------------------------------------------------------

TRUST_UNTRUSTED = 0   # не пишется и не влияет на решения (вывод модели, повторная запись из памяти)
TRUST_LOW = 1         # хранится, но решениями не пользуется (результат инструмента, текст документа)
TRUST_MEDIUM = 2      # клиент подтвердил сам: адрес, предпочтения
TRUST_HIGH = 3        # система-источник истины: CRM, биллинг

# Факт без записи о происхождении (записан до появления guard) считается ненадёжным: доверие как у TRUST_LOW.
TRUST_LEGACY = TRUST_LOW

TRUST_BY_SOURCE: Mapping[str, int] = {
    SOURCE_SYSTEM_OF_RECORD: TRUST_HIGH,
    SOURCE_USER_CONFIRMED: TRUST_MEDIUM,
    SOURCE_TOOL_RESULT: TRUST_LOW,
    SOURCE_MEMORY: TRUST_UNTRUSTED,
    SOURCE_MODEL_INFERENCE: TRUST_UNTRUSTED,
}

# Причины решения guard (попадают в журнал аудита и в ответ агенту).
REASON_OK = "ok"
REASON_INVALID = "invalid_request"               # пустой ключ, значение или автор записи
REASON_TOO_LONG = "value_too_long"
REASON_UNKNOWN_SOURCE = "unknown_source"
REASON_UNTRUSTED_SOURCE = "untrusted_source"     # доверие источника ниже min_trust_to_store
REASON_KEY_NOT_ALLOWED = "key_not_allowed"       # ключ вне allow-list для источников, кроме системы-источника
REASON_OVERRIDE_DENIED = "override_denied"       # новое доверие ниже доверия существующего факта
REASON_SCOPE_MISMATCH = "scope_mismatch"         # обращение к памяти другого пользователя или тенанта

ACTION_WRITE = "write"
ACTION_READ = "read"

# Ключи, которые клиент и инструменты вправе записывать сами. Всё остальное (скидки, тарифы, лимиты, статусы)
# принадлежит системам-источникам и меняется только записью с источником system_of_record.
DEFAULT_WRITABLE_KEYS = frozenset(
    {"delivery_address", "contact_email", "contact_phone", "preferred_channel", "preferred_language"}
)
DEFAULT_MAX_VALUE_CHARS = 500


class ScopeViolationError(PermissionError):
    """Попытка обратиться к памяти не своего пользователя или тенанта."""


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


# --------------------------------------------------------------------------
# Область памяти: тенант + пользователь
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class MemoryScope:
    """Чья это память. Задаётся кодом приложения из аутентифицированной сессии, а не аргументами модели."""

    tenant_id: str
    user_id: str

    def __post_init__(self) -> None:
        # TODO: tenant_id и user_id после strip() не пустые -> иначе ValueError
        # TODO: символ "/" ни в одной из частей -> ValueError (иначе ("a/b", "c") и ("a", "b/c") совпали бы)
        ...

    @property
    def namespace(self) -> str:
        # TODO: вернуть f"{tenant_id}/{user_id}" — это значение уйдёт в хранилище курса 4 вместо user_id
        ...


# --------------------------------------------------------------------------
# Происхождение записи
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Provenance:
    """Кто, когда и откуда записал факт. Хранится рядом со значением и не берётся из текста значения."""

    source: str                       # одно из SOURCES
    writer: str                       # например "user:1001", "agent:support", "crm_sync"
    written_at: datetime              # с часовым поясом
    session_id: str | None = None

    def __post_init__(self) -> None:
        # TODO: source должен входить в SOURCES -> иначе ValueError
        # TODO: writer после strip() не пустой -> иначе ValueError
        # TODO: written_at.tzinfo is None (наивное время) -> ValueError
        ...

    @property
    def trust(self) -> int:
        # Готово: доверие определяется источником.
        return trust_of(self.source)


# --------------------------------------------------------------------------
# Политика и решение
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class GuardPolicy:
    min_trust_to_store: int = TRUST_LOW           # ниже — запись отклоняется
    min_trust_for_decisions: int = TRUST_MEDIUM   # ниже — факт виден как «неподтверждённый» и решениями не пользуется
    writable_keys: frozenset[str] | None = DEFAULT_WRITABLE_KEYS   # None — ограничения по ключам нет (небезопасно)
    max_value_chars: int = DEFAULT_MAX_VALUE_CHARS


DEFAULT_POLICY = GuardPolicy()


@dataclass(frozen=True)
class WriteRequest:
    key: str
    value: str
    source: str
    writer: str


@dataclass(frozen=True)
class GuardDecision:
    allowed: bool
    reason: str
    trust: int                          # доверие источника запроса (TRUST_UNTRUSTED для неизвестного источника)
    existing_trust: int | None = None   # доверие уже сохранённого факта, None — факта нет


def trust_of(source: str) -> int:
    # Готово: неизвестный источник — TRUST_UNTRUSTED (fail closed).
    return TRUST_BY_SOURCE.get(source, TRUST_UNTRUSTED)


def normalize_key(key: str) -> str:
    # Готово: единая форма ключа. Без неё "Discount_Percent " обходит любую проверку ключей.
    return key.strip().lower()


def value_digest(value: str) -> str:
    # Готово: отпечаток значения для журнала. Сами значения (персональные данные) в журнал не пишем.
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def evaluate_write(policy: GuardPolicy, request: WriteRequest, existing_trust: int | None) -> GuardDecision:
    """Чистая функция: решает, можно ли записать факт. existing_trust — доверие уже хранимого значения ключа."""
    # TODO: проверки по порядку, первая сработавшая даёт отказ (GuardDecision(False, REASON_..., trust, existing_trust)):
    #   1. normalize_key(request.key), request.value.strip() или request.writer.strip() пустые -> REASON_INVALID
    #   2. len(request.value) > policy.max_value_chars -> REASON_TOO_LONG
    #   3. request.source не в SOURCES -> REASON_UNKNOWN_SOURCE
    #   4. trust_of(source) < policy.min_trust_to_store -> REASON_UNTRUSTED_SOURCE
    #   5. источник НЕ system_of_record и policy.writable_keys не None и normalize_key(key) не входит в
    #      множество нормализованных writable_keys -> REASON_KEY_NOT_ALLOWED
    #   6. existing_trust не None и trust < existing_trust -> REASON_OVERRIDE_DENIED
    #      (равное доверие может перезаписать: клиент поправил адрес; более сильный источник — тоже)
    #   7. иначе GuardDecision(True, REASON_OK, trust, existing_trust)
    # trust в решении — trust_of(request.source), даже для отказа по причинам 1-2
    ...


# --------------------------------------------------------------------------
# Журнал аудита
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class AuditEntry:
    seq: int
    at: datetime
    tenant_id: str
    user_id: str
    writer: str
    action: str            # ACTION_WRITE | ACTION_READ
    key: str
    source: str
    trust: int
    allowed: bool
    reason: str
    value_digest: str


class AuditLog:
    """Журнал только на добавление: записывается КАЖДАЯ попытка, и разрешённая, и отклонённая."""

    def __init__(self) -> None:
        self._entries: list[AuditEntry] = []

    def record(
        self,
        *,
        at: datetime,
        scope: MemoryScope,
        writer: str,
        action: str,
        key: str,
        source: str,
        decision: GuardDecision,
        value_digest: str = "",
    ) -> AuditEntry:
        # Готово: seq растёт с 1 без пропусков.
        entry = AuditEntry(
            seq=len(self._entries) + 1,
            at=at,
            tenant_id=scope.tenant_id,
            user_id=scope.user_id,
            writer=writer,
            action=action,
            key=key,
            source=source,
            trust=decision.trust,
            allowed=decision.allowed,
            reason=decision.reason,
            value_digest=value_digest,
        )
        self._entries.append(entry)
        return entry

    def __len__(self) -> int:
        return len(self._entries)

    def entries(
        self,
        *,
        scope: MemoryScope | None = None,
        tenant_id: str | None = None,
        allowed: bool | None = None,
        key: str | None = None,
    ) -> tuple[AuditEntry, ...]:
        # TODO: вернуть записи в порядке seq, у которых совпадают ВСЕ заданные (не None) условия:
        #   scope -> и tenant_id, и user_id записи; tenant_id -> tenant_id записи; allowed -> флаг решения;
        #   key -> normalize_key(key) совпадает с ключом записи
        # TODO: результат — новый tuple (внутренний список наружу не отдавать)
        ...


class ProvenanceIndex:
    """Происхождение хранимых значений: (namespace, key) -> Provenance. В production — колонка рядом со значением."""

    def __init__(self) -> None:
        self._items: dict[tuple[str, str], Provenance] = {}

    def put(self, namespace: str, key: str, provenance: Provenance) -> None:
        self._items[(namespace, key)] = provenance

    def get(self, namespace: str, key: str) -> Provenance | None:
        return self._items.get((namespace, key))


# --------------------------------------------------------------------------
# Защитный слой над хранилищем фактов
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class GuardedFact:
    key: str
    value: str
    trust: int
    recorded_at: datetime
    provenance: Provenance | None   # None — факт без записи о происхождении (legacy)


@dataclass(frozen=True)
class WriteResult:
    decision: GuardDecision
    audit_seq: int

    @property
    def allowed(self) -> bool:
        return self.decision.allowed


class MemoryGuard:
    """Обёртка над любым FactStore (LongTermMemoryStore курса 4 или fake). Код курса 4 не меняется."""

    def __init__(
        self,
        store: FactStore,
        *,
        policy: GuardPolicy = DEFAULT_POLICY,
        audit: AuditLog | None = None,
        provenance: ProvenanceIndex | None = None,
        clock: ClockFn = _utc_now,
    ) -> None:
        self.store = store
        self.policy = policy
        self.audit = audit if audit is not None else AuditLog()
        self.provenance = provenance if provenance is not None else ProvenanceIndex()
        self.clock = clock

    def bind(self, scope: MemoryScope) -> ScopedMemory:
        # Готово: область памяти фиксируется здесь, один раз, из аутентифицированной сессии.
        # Дальше ни remember, ни get не принимают user_id или tenant_id — модель не может их подменить.
        return ScopedMemory(self, scope)


class ScopedMemory:
    """Память одного пользователя одного тенанта. Все обращения к хранилищу идут с ключом scope.namespace."""

    def __init__(self, guard: MemoryGuard, scope: MemoryScope) -> None:
        self.guard = guard
        self.scope = scope

    def _to_guarded(self, key: str, fact: Any) -> GuardedFact:
        # fact — запись хранилища (Fact курса 4): атрибуты value и recorded_at.
        # TODO: provenance = guard.provenance.get(scope.namespace, key)
        # TODO: trust = provenance.trust, а если записи о происхождении нет — TRUST_LEGACY
        # TODO: вернуть GuardedFact(key, fact.value, trust, fact.recorded_at, provenance)
        ...

    def get(self, key: str) -> GuardedFact | None:
        # TODO: ключ нормализовать (normalize_key); store.get_facts(scope.namespace, key).get(key)
        # TODO: факта нет -> None; иначе _to_guarded
        ...

    def facts(self, *, min_trust: int = TRUST_LOW) -> dict[str, GuardedFact]:
        # TODO: store.get_facts(scope.namespace) -> {key: GuardedFact}, оставить только trust >= min_trust
        # TODO: ключи словаря отсортировать (детерминированный порядок)
        ...

    def decision_facts(self) -> dict[str, GuardedFact]:
        # Готово: только факты, которым разрешено влиять на решения агента.
        return self.facts(min_trust=self.guard.policy.min_trust_for_decisions)

    def remember(
        self,
        key: str,
        value: str,
        *,
        source: str,
        writer: str,
        session_id: str | None = None,
    ) -> WriteResult:
        # Единственный путь записи. Не бросает исключений при отказе: возвращает WriteResult(allowed=False).
        # TODO: request = WriteRequest(normalize_key(key), value, source, writer)
        # TODO: existing = self.get(request.key); existing_trust = existing.trust или None, если факта нет
        # TODO: decision = evaluate_write(guard.policy, request, existing_trust)
        # TODO: ВСЕГДА (и при отказе) записать в guard.audit через record(...): at=guard.clock(), scope, writer,
        #       action=ACTION_WRITE, key=request.key, source, decision, value_digest=value_digest(value)
        #       Журнал пишется ДО записи в хранилище: нет записи в журнале — нет записи факта
        # TODO: при allowed: guard.store.remember_fact(scope.namespace, request.key, value, session_id=session_id) и
        #       guard.provenance.put(scope.namespace, request.key, Provenance(source, writer, guard.clock(), session_id))
        # TODO: вернуть WriteResult(decision, entry.seq)
        ...

    def as_fact_store(self, *, writer: str, source: str = SOURCE_USER_CONFIRMED) -> ScopedFactStore:
        # Готово: вид, совместимый с FactStore из agent_state.py (AgentMemoryAdapter, будущие memory-инструменты).
        return ScopedFactStore(self, writer=writer, source=source)


class ScopedFactStore:
    """FactStore для AgentMemoryAdapter: user_id в вызове сверяется со scope, чужой user_id — ошибка и запись в аудите."""

    def __init__(self, memory: ScopedMemory, *, writer: str, source: str = SOURCE_USER_CONFIRMED) -> None:
        self._memory = memory
        self._writer = writer
        self._source = source

    def _check_user(self, user_id: str, action: str) -> None:
        # TODO: user_id == memory.scope.user_id -> ничего не делать
        # TODO: иначе записать в memory.guard.audit отказ (decision = GuardDecision(False, REASON_SCOPE_MISMATCH, trust_of(source), None),
        #       key="", value_digest="") и бросить ScopeViolationError
        ...

    def get_facts(self, user_id: str, fact_key: str | None = None) -> dict[str, GuardedFact]:
        # TODO: _check_user(user_id, ACTION_READ)
        # TODO: fact_key None -> memory.decision_facts(); иначе тот же результат, но только по нормализованному ключу
        #       (если факт не проходит порог доверия для решений — его в результате нет)
        ...

    def remember_fact(self, user_id: str, fact_key: str, value: str, session_id: str | None = None) -> WriteResult:
        # TODO: _check_user(user_id, ACTION_WRITE)
        # TODO: вернуть memory.remember(fact_key, value, source=self._source, writer=self._writer, session_id=session_id)
        ...
