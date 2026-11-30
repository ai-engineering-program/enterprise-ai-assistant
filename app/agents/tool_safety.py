from __future__ import annotations

import hashlib
import hmac
import json
import math
import threading
import time
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterable, Mapping, Protocol

from app.agents.tool_registry import (
    NAMESPACE_SEPARATOR,
    SIDE_EFFECT_IRREVERSIBLE,
    SIDE_EFFECT_READ,
    SIDE_EFFECT_REVERSIBLE_WRITE,
    SIDE_EFFECTS,
    ToolSpec,
)
from app.agents.trajectory import ClockFn
from app.routing.tool_guard import (
    MAX_CALLS_PER_REQUEST,
    VERDICT_IDENTITY_MISSING,
    VERDICT_OK,
    VERDICT_UNKNOWN_TOOL,
    CallVerdict,
    ToolCall,
    authorize_call,
)
from app.routing.tools import ToolRegistry, ToolSelection

__all__ = [
    "DEFAULT_IDEMPOTENCY_TTL_S",
    "DEFAULT_PENDING_LEASE_S",
    "DEFAULT_CONFIRMATION_TTL_S",
    "DECISION_ALLOW",
    "DECISION_DENY",
    "DECISION_NEEDS_CONFIRMATION",
    "DECISION_DUPLICATE",
    "DECISION_IN_PROGRESS",
    "DECISIONS",
    "REASON_TOOL_BLOCKED",
    "REASON_NO_POLICY",
    "REASON_ROLE_DENIED",
    "REASON_TENANT_MISMATCH",
    "REASON_USER_MISMATCH",
    "REASON_KEY_CONFLICT",
    "REASON_CONFIRMATION_REQUIRED",
    "REASON_CONFIRMATION_INVALID",
    "REASON_CONFIRMATION_EXPIRED",
    "REASON_PLAN_FAILED",
    "REASON_DUPLICATE",
    "REASON_IN_PROGRESS",
    "RECORD_PENDING",
    "RECORD_DONE",
    "RECORD_UNKNOWN",
    "ConfirmationError",
    "Principal",
    "ToolPolicy",
    "ActionPlan",
    "Planner",
    "CallContext",
    "Decision",
    "IdempotencyRecord",
    "IdempotencyStore",
    "InMemoryIdempotencyStore",
    "ToolGuard",
    "canonical_json",
    "arguments_hash",
    "idempotency_key",
    "effects_from_specs",
]

# Сколько живёт запись об уже выполненном действии: повтор в этом окне получит сохранённый результат.
DEFAULT_IDEMPOTENCY_TTL_S = 24 * 3600.0
# Сколько исполнитель «владеет» ключом, пока вызов выполняется. Потом исход считается неизвестным (процесс мог упасть).
DEFAULT_PENDING_LEASE_S = 300.0
# Сколько живёт подтверждение человека.
DEFAULT_CONFIRMATION_TTL_S = 600.0

# Решения guard.check.
DECISION_ALLOW = "allow"                            # исполнять
DECISION_DENY = "deny"                              # отказ, причина в Decision.reason
DECISION_NEEDS_CONFIRMATION = "needs_confirmation"  # необратимое действие: нужен план и подтверждение человека
DECISION_DUPLICATE = "duplicate"                    # уже выполнено: не исполнять, вернуть сохранённый результат
DECISION_IN_PROGRESS = "in_progress"                # то же действие выполняется прямо сейчас
DECISIONS = (
    DECISION_ALLOW,
    DECISION_DENY,
    DECISION_NEEDS_CONFIRMATION,
    DECISION_DUPLICATE,
    DECISION_IN_PROGRESS,
)

# Причины отказа, которых нет в VERDICT_* курса 5 (причины курса 5 пробрасываются как есть).
REASON_TOOL_BLOCKED = "tool_blocked"                  # инструмент отключён на лету (например, защитой от injection)
REASON_NO_POLICY = "no_policy"                        # у записывающего инструмента нет политики прав: запрещено по умолчанию
REASON_ROLE_DENIED = "role_denied"                    # у пользователя нет нужной роли
REASON_TENANT_MISMATCH = "tenant_mismatch"            # аргумент называет чужого тенанта
REASON_USER_MISMATCH = "user_mismatch"                # аргумент называет чужого пользователя
REASON_KEY_CONFLICT = "key_conflict"                  # ключ идемпотентности уже использован для другого запроса
REASON_CONFIRMATION_REQUIRED = "confirmation_required"
REASON_CONFIRMATION_INVALID = "confirmation_invalid"  # токен подделан, чужой или не от этих аргументов
REASON_CONFIRMATION_EXPIRED = "confirmation_expired"
REASON_PLAN_FAILED = "plan_failed"                    # dry-run не смог построить план: подтверждать нечего
REASON_DUPLICATE = "duplicate"
REASON_IN_PROGRESS = "in_progress"

# Состояния записи идемпотентности.
RECORD_PENDING = "pending"   # исполнитель взял ключ и выполняет действие
RECORD_DONE = "done"         # действие выполнено, результат сохранён
RECORD_UNKNOWN = "unknown"   # исход неизвестен (таймаут, потерянная аренда): повтор допустим, но только с ТЕМ ЖЕ ключом


class ConfirmationError(ValueError):
    """Подтвердить нельзя: вызов не требует подтверждения, запрещён или уже выполнен."""


# --------------------------------------------------------------------------
# Типы данных (готово, не менять)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Principal:
    """От чьего имени действует агент: тенант и пользователь, а не сервисный аккаунт."""

    tenant_id: str
    user_id: str
    roles: frozenset[str] = frozenset()


@dataclass(frozen=True)
class ToolPolicy:
    """Права на инструмент. Пустое allowed_roles — роль не проверяется."""

    tool: str
    allowed_roles: frozenset[str] = frozenset()
    tenant_argument: str = ""   # имя аргумента с тенантом; "" — у инструмента такого аргумента нет
    user_argument: str = ""     # имя аргумента с пользователем, от чьего имени действие; "" — нет


@dataclass(frozen=True)
class ActionPlan:
    """Результат dry-run: что будет сделано и к чему это приведёт. Без исполнения."""

    summary: str
    consequences: tuple[str, ...] = ()
    reversible: bool = False


# Планировщик dry-run: только читает, ничего не меняет. Получает ПРОВЕРЕННЫЕ и дополненные аргументы.
Planner = Callable[[Principal, Mapping[str, Any]], ActionPlan]


@dataclass(frozen=True)
class CallContext:
    """Контекст вызова: кто, в рамках какой операции и что разрешено этому запросу."""

    principal: Principal
    run_id: str                   # область ключа идемпотентности: операция/запуск агента
    selection: ToolSelection      # набор инструментов запроса из select_tools (курс 5)
    model: str = ""               # имя модели: authorize_call проверяет, можно ли ей персональные данные
    calls_made: int = 0           # сколько вызовов инструментов уже сделано в этом запросе

    def __post_init__(self) -> None:
        if not self.run_id:
            raise ValueError("run_id обязателен: он задаёт область ключа идемпотентности")


@dataclass(frozen=True)
class Decision:
    """Решение guard. Исполнять можно только при status == DECISION_ALLOW."""

    status: str
    reason: str = ""
    call: ToolCall | None = None         # вызов с подставленными тенантом/пользователем: исполнять нужно ЕГО
    side_effect: str = ""
    idempotency_key: str = ""            # ключ для передачи системе-источнику; "" у чтения
    store_key: str = ""                  # ключ в хранилище (с префиксом тенанта): для complete/fail
    args_hash: str = ""
    plan: ActionPlan | None = None       # при DECISION_NEEDS_CONFIRMATION
    stored_result: str = ""              # при DECISION_DUPLICATE
    message: str = ""                    # текст для модели: что произошло и что делать дальше
    retry_of_unknown: bool = False       # повтор после неизвестного исхода: система-источник дедуплицирует по ключу

    @property
    def allowed(self) -> bool:
        return self.status == DECISION_ALLOW


@dataclass(frozen=True)
class IdempotencyRecord:
    key: str
    fingerprint: str
    status: str                  # RECORD_*
    result: str = ""
    attempts: int = 1
    expires_at: float = 0.0
    lease_until: float = 0.0


class IdempotencyStore(Protocol):
    """Хранилище ключей идемпотентности. В production — Redis (SET NX с TTL) или таблица с уникальным ключом."""

    def get(self, key: str) -> IdempotencyRecord | None: ...

    def reserve(self, key: str, fingerprint: str) -> tuple[IdempotencyRecord, bool]: ...

    def complete(self, key: str, result: str) -> IdempotencyRecord: ...

    def mark_unknown(self, key: str) -> IdempotencyRecord: ...

    def release(self, key: str) -> bool: ...


# --------------------------------------------------------------------------
# Канонизация и ключи идемпотентности
# --------------------------------------------------------------------------


def canonical_json(value: Any) -> str:
    # Детерминированная запись значения: одинаковые по смыслу аргументы дают одинаковую строку.
    # TODO: json.dumps с sort_keys=True, separators=(",", ":"), ensure_ascii=False
    # TODO: перед этим рекурсивно привести числа: float с целым значением (1500.0) -> int (1500):
    #       модель может написать 1500 и 1500.0, а это один и тот же возврат
    # TODO: bool оставить bool (в Python True — это int, не превращать); порядок элементов списка сохранять
    # TODO: NaN и бесконечность -> ValueError (у них нет записи в JSON); значения, которые json не умеет, — TypeError как есть
    # TODO: входной объект не изменять
    ...


def arguments_hash(arguments: Mapping[str, Any]) -> str:
    # TODO: sha256 (hex, 64 символа) от canonical_json(arguments) в UTF-8; порядок ключей не влияет на результат
    ...


def idempotency_key(scope: str, tool: str, arguments: Mapping[str, Any]) -> str:
    # Детерминированный ключ: тот же повтор той же операции даёт тот же ключ, другая операция — другой.
    # TODO: пустой scope или пустой tool -> ValueError
    # TODO: "idem_" + первые 32 hex-символа sha256 от canonical_json([scope, tool, arguments])
    ...


def effects_from_specs(specs: Iterable[ToolSpec]) -> dict[str, str]:
    # Готово: класс побочного эффекта по полному имени инструмента. Не вызывает методы ToolSpec из задания урока 2.1.
    result: dict[str, str] = {}
    for spec in specs:
        name = f"{spec.namespace}{NAMESPACE_SEPARATOR}{spec.name}" if spec.namespace else spec.name
        result[name] = spec.side_effect
    return result


def _fingerprint(tool: str, arguments: Mapping[str, Any]) -> str:
    # Готово: отпечаток запроса. Один ключ с разным отпечатком — конфликт.
    return arguments_hash({"tool": tool, "arguments": dict(arguments)})


# --------------------------------------------------------------------------
# Хранилище ключей в памяти
# --------------------------------------------------------------------------


class InMemoryIdempotencyStore:
    """Хранилище с TTL и инъекцией часов. Потокобезопасно: все операции под self._lock."""

    def __init__(
        self,
        *,
        clock: ClockFn = time.time,
        ttl_s: float = DEFAULT_IDEMPOTENCY_TTL_S,
        pending_lease_s: float = DEFAULT_PENDING_LEASE_S,
    ) -> None:
        # TODO: ttl_s <= 0 или pending_lease_s <= 0 -> ValueError
        # TODO: сохранить параметры; self._records: dict[str, IdempotencyRecord] = {}; self._lock = threading.Lock()
        ...

    def get(self, key: str) -> IdempotencyRecord | None:
        # TODO: записи нет или now >= expires_at -> None (просроченную запись удалить)
        # TODO: запись RECORD_PENDING с now >= lease_until -> сохранить и вернуть её с status RECORD_UNKNOWN
        #       (исполнитель не отчитался вовремя: исход неизвестен)
        ...

    def reserve(self, key: str, fingerprint: str) -> tuple[IdempotencyRecord, bool]:
        # Атомарно: проверка и запись под одним захватом self._lock (без вызова self.get внутри блокировки,
        # если он тоже берёт замок: используйте внутренний метод без замка).
        # TODO: записи нет -> создать RECORD_PENDING (attempts=1, expires_at=now+ttl, lease_until=now+lease), вернуть (запись, True)
        # TODO: запись RECORD_UNKNOWN (с учётом истёкшей аренды) -> перевести в RECORD_PENDING, attempts+1,
        #       expires_at и lease_until обновить, fingerprint и result оставить; вернуть (запись, True)
        # TODO: иначе (PENDING с действующей арендой или DONE) -> (существующая запись без изменений, False)
        ...

    def complete(self, key: str, result: str) -> IdempotencyRecord:
        # TODO: записи нет (или просрочена) -> KeyError(key)
        # TODO: RECORD_PENDING или RECORD_UNKNOWN -> RECORD_DONE с result, expires_at = now + ttl (результат живёт полный TTL)
        #       (UNKNOWN допустим: исполнитель мог закончить уже после потери аренды)
        # TODO: уже RECORD_DONE -> вернуть без изменений (первый результат не перезаписывается)
        ...

    def mark_unknown(self, key: str) -> IdempotencyRecord:
        # TODO: записи нет -> KeyError(key); RECORD_PENDING -> RECORD_UNKNOWN; иначе вернуть запись как есть
        ...

    def release(self, key: str) -> bool:
        # Действие точно НЕ выполнялось (ошибка до отправки): ключ можно освободить для нового запуска.
        # TODO: удалить запись и вернуть True, если она есть и не RECORD_DONE; иначе False (выполненное не освобождается)
        ...


# --------------------------------------------------------------------------
# Guard опасных действий
# --------------------------------------------------------------------------


class ToolGuard:
    """Проверяет вызов инструмента ДО исполнения. Исполнитель (урок 2.2, оркестратор 7.5) делает так:
    decision = guard.check(call, ctx); если decision.allowed — исполнить decision.call с ключом
    decision.idempotency_key, затем guard.complete(decision, result) или guard.fail(decision, ...).
    Подтверждение выдаёт ЧЕЛОВЕК через guard.confirm(...); модель токена не видит."""

    def __init__(
        self,
        *,
        effects: Mapping[str, str],
        policies: Iterable[ToolPolicy] = (),
        secret: bytes,
        clock: ClockFn = time.time,
        store: IdempotencyStore | None = None,
        planners: Mapping[str, Planner] | None = None,
        registry: ToolRegistry | None = None,
        authorize: Callable[..., CallVerdict] = authorize_call,
        confirmation_ttl_s: float = DEFAULT_CONFIRMATION_TTL_S,
        max_calls: int = MAX_CALLS_PER_REQUEST,
    ) -> None:
        # TODO: effects — имя -> класс побочного эффекта; значение не из SIDE_EFFECTS -> ValueError
        # TODO: политика для инструмента, которого нет в effects, или две политики на один инструмент -> ValueError
        # TODO: planners: ключ должен быть в effects, иначе ValueError
        # TODO: пустой secret -> ValueError; confirmation_ttl_s <= 0 или max_calls < 1 -> ValueError
        # TODO: store=None -> InMemoryIdempotencyStore(clock=clock)
        # TODO: сохранить всё; self._blocked: set[str] = set()
        ...

    def block(self, tool: str) -> None:
        # TODO: инструмент не из effects -> ValueError; добавить в self._blocked (хук для injection_guard, урок 6.4)
        ...

    def unblock(self, tool: str) -> None:
        # TODO: убрать из self._blocked (если его там нет — ничего не делать)
        ...

    def is_blocked(self, tool: str) -> bool:
        # TODO: заблокирован ли инструмент
        ...

    def check(
        self,
        call: ToolCall,
        ctx: CallContext,
        *,
        confirmation: str = "",
        idempotency_key: str = "",
    ) -> Decision:
        # Чистая проверка и резервирование ключа: сам инструмент не вызывается. Порядок шагов важен —
        # первое сработавшее правило определяет решение. Везде, где отказ: Decision(status=DECISION_DENY, reason=...,
        # call=call, side_effect=<класс, если известен>, message=<понятный текст для модели>).
        # 1. tenant_id или user_id пусты -> reason VERDICT_IDENTITY_MISSING
        # 2. инструмент заблокирован -> REASON_TOOL_BLOCKED
        # 3. инструмента нет в effects -> VERDICT_UNKNOWN_TOOL (нераспознанное запрещено: «fail closed»)
        # 4. verdict = self._authorize(call, ctx.selection, user_id=principal.user_id, model=ctx.model,
        #    registry=self._registry, calls_made=ctx.calls_made, max_calls=self._max_calls) — проверка курса 5;
        #    not verdict.allowed -> отказ с reason=verdict.reason
        # 5. политика прав:
        #    - у записывающего инструмента (не read) политики нет -> REASON_NO_POLICY
        #    - allowed_roles не пуст и не пересекается с principal.roles -> REASON_ROLE_DENIED
        #    - tenant_argument задан: аргумент есть и != principal.tenant_id -> REASON_TENANT_MISMATCH; аргумента нет -> подставить
        #    - user_argument задан: то же с principal.user_id и REASON_USER_MISMATCH
        #    Подстановка создаёт НОВЫЙ ToolCall (call и его arguments не изменять): дальше работаем с ним
        # 6. чтение (SIDE_EFFECT_READ) -> DECISION_ALLOW без ключа (reason VERDICT_OK): повтор чтения безопасен
        # 7. ключ: явный idempotency_key (непустая строка, иначе используйте производный) или
        #    idempotency_key(ctx.run_id, имя, аргументы после подстановки); store_key = f"{tenant_id}/{ключ}"
        #    (иначе тенант, угадавший чужой ключ, получил бы чужой результат); args_hash = arguments_hash(аргументы)
        #    Ловушка: параметр idempotency_key затеняет одноимённую функцию модуля — сохраните ссылку на функцию заранее
        #    (например, derive_key = idempotency_key на уровне модуля)
        # 8. record = store.get(store_key): отпечаток отличается от _fingerprint(...) -> REASON_KEY_CONFLICT;
        #    RECORD_DONE -> DECISION_DUPLICATE (stored_result, message с сохранённым результатом);
        #    RECORD_PENDING -> DECISION_IN_PROGRESS; RECORD_UNKNOWN -> идём дальше с retry_of_unknown=True
        # 9. необратимое действие (SIDE_EFFECT_IRREVERSIBLE) требует подтверждения:
        #    - confirmation пуст -> построить план через планировщик инструмента (нет планировщика — план по умолчанию:
        #      summary с именем инструмента и канонизированными аргументами, consequences=("Действие необратимо",));
        #      исключение планировщика -> отказ REASON_PLAN_FAILED; иначе DECISION_NEEDS_CONFIRMATION с plan,
        #      reason REASON_CONFIRMATION_REQUIRED, message с summary и всеми последствиями. Токена в message НЕТ.
        #      В решении заполнены call, side_effect, idempotency_key, store_key и args_hash (они нужны интерфейсу подтверждения);
        #      ключ в хранилище НЕ резервируется
        #    - confirmation есть -> self._verify(...): REASON_CONFIRMATION_INVALID или REASON_CONFIRMATION_EXPIRED
        # 10. record, acquired = store.reserve(store_key, отпечаток); если acquired False — кто-то успел раньше:
        #     RECORD_DONE -> DECISION_DUPLICATE, иначе DECISION_IN_PROGRESS
        # 11. DECISION_ALLOW: call — вызов после подстановки, ключ, store_key, args_hash, retry_of_unknown
        ...

    def confirm(
        self,
        ctx: CallContext,
        call: ToolCall,
        *,
        idempotency_key: str = "",
    ) -> str:
        # Вызывается ПРИЛОЖЕНИЕМ после того, как человек увидел план и нажал «подтвердить» (или при возобновлении
        # графа после interrupt, урок 3.3). Модель эту функцию не получает.
        # TODO: decision = self.check(call, ctx, idempotency_key=idempotency_key) — без подтверждения
        # TODO: decision.status != DECISION_NEEDS_CONFIRMATION -> ConfirmationError(reason): подтверждать нечего
        #       (чтение, запрещённый, уже выполненный вызов)
        # TODO: expires_at = int(now + confirmation_ttl_s); вернуть self._sign(...)
        ...

    def complete(self, decision: Decision, result: str) -> None:
        # TODO: decision.status != DECISION_ALLOW -> ValueError
        # TODO: у чтения ключа нет (store_key пуст) -> ничего не делать
        # TODO: иначе store.complete(decision.store_key, result)
        ...

    def fail(self, decision: Decision, *, outcome_unknown: bool) -> None:
        # outcome_unknown=True — таймаут или обрыв: действие могло выполниться. Ключ сохраняется, повтор пойдёт с ТЕМ ЖЕ ключом.
        # outcome_unknown=False — отказ ДО отправки (аргументы, права, сеть недоступна): ключ освобождается.
        # TODO: decision.status != DECISION_ALLOW -> ValueError; у чтения ключа нет -> ничего не делать
        # TODO: outcome_unknown -> store.mark_unknown(store_key), иначе store.release(store_key)
        ...

    # ---- внутреннее ----

    def _sign(self, call: ToolCall, principal: Principal, key: str, expires_at: int) -> str:
        # TODO: HMAC-SHA256 с секретом по сообщению "\n".join([call.name, arguments_hash(call.arguments),
        #       principal.tenant_id, principal.user_id, key, str(expires_at)]);
        #       токен — f"{expires_at}.{hexdigest}"
        ...

    def _verify(self, token: str, call: ToolCall, principal: Principal, key: str) -> str:
        # TODO: вернуть "" если токен годен, иначе REASON_CONFIRMATION_INVALID или REASON_CONFIRMATION_EXPIRED
        # TODO: формат "<целое>.<hex>"; не разобрался -> INVALID
        # TODO: пересчитать подпись для заявленного expires_at и сравнить через hmac.compare_digest; не совпала -> INVALID
        #       (подпись привязана к инструменту, хешу аргументов, тенанту, пользователю и ключу)
        # TODO: подпись верна, но now >= expires_at -> EXPIRED
        ...
