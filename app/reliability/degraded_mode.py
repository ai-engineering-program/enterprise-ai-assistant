from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Protocol, Sequence

__all__ = [
    "CAP_AGENTS",
    "CAP_BATCH",
    "CAP_RERANKER",
    "CAP_LONG_CONTEXT",
    "CAP_LLM",
    "CAP_RETRIEVAL",
    "CAP_CACHE",
    "CAP_TEMPLATES",
    "CAP_WRITES",
    "CAPABILITIES",
    "MODE_FULL",
    "MODE_NO_AGENTS",
    "MODE_LIGHT",
    "MODE_CACHE_ONLY",
    "MODE_READ_ONLY",
    "KILL_FEATURE",
    "KILL_TENANT",
    "KILL_MODEL",
    "KILL_PROVIDER",
    "KILL_KINDS",
    "ACTION_MODE_AUTO",
    "ACTION_OVERRIDE",
    "ACTION_OVERRIDE_CLEARED",
    "ACTION_OVERRIDE_EXPIRED",
    "ACTION_KILL_ON",
    "ACTION_KILL_OFF",
    "ACTION_KILL_EXPIRED",
    "ACTOR_AUTO",
    "ACTOR_SYSTEM",
    "REASON_ALLOWED",
    "REASON_MODE",
    "REASON_KILL",
    "KILL_NOTICE",
    "DEFAULT_OVERRIDE_TTL_S",
    "DegradedMode",
    "DEFAULT_MODES",
    "ModeRegistry",
    "default_registry",
    "AuditRecord",
    "AuditLog",
    "KillSwitch",
    "KillSwitches",
    "Decision",
    "evaluate_access",
    "CapabilityDisabled",
    "Signals",
    "TriggerRule",
    "DEFAULT_RULES",
    "HysteresisConfig",
    "validate_rules",
    "rule_entered",
    "rule_held",
    "required_mode",
    "describe_signals",
    "BreakerSource",
    "VerdictLike",
    "signals_from_health",
    "ModeChange",
    "ModeSelector",
    "DegradedModeController",
]

logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------------------------------------------------------
# Возможности, режимы, kill switches: константы
# ----------------------------------------------------------------------------------------------------------------------

CAP_AGENTS = "agents"                # агентные сценарии с циклом «модель -> инструмент»
CAP_BATCH = "batch"                  # пакетная и фоновая нагрузка
CAP_RERANKER = "reranker"            # переранжирование найденных фрагментов
CAP_LONG_CONTEXT = "long_context"    # полный контекст (история, много фрагментов)
CAP_LLM = "llm_generation"           # живой вызов модели для генерации ответа
CAP_RETRIEVAL = "retrieval"          # поиск по базе знаний
CAP_CACHE = "cache"                  # ответы из кеша проверенных ответов
CAP_TEMPLATES = "templates"          # шаблонные ответы и «честные отказы»
CAP_WRITES = "writes"                # действия с побочным эффектом: создать тикет, оформить возврат
CAPABILITIES = (
    CAP_AGENTS,
    CAP_BATCH,
    CAP_RERANKER,
    CAP_LONG_CONTEXT,
    CAP_LLM,
    CAP_RETRIEVAL,
    CAP_CACHE,
    CAP_TEMPLATES,
    CAP_WRITES,
)

MODE_FULL = "full"
MODE_NO_AGENTS = "no_agents"
MODE_LIGHT = "light"
MODE_CACHE_ONLY = "cache_only"
MODE_READ_ONLY = "read_only"

# Режимы маршрутизации курса 5 (значения Mode из app/routing/modes.py): здесь строками, чтобы не зависеть от импорта.
ROUTING_NORMAL = "normal"
ROUTING_DEGRADED = "degraded"
ROUTING_EMERGENCY = "emergency"
ROUTING_MODES = (ROUTING_NORMAL, ROUTING_DEGRADED, ROUTING_EMERGENCY)

KILL_FEATURE = "feature"      # цель — имя возможности (CAP_*)
KILL_TENANT = "tenant"        # цель — идентификатор тенанта
KILL_MODEL = "model"          # цель — имя модели
KILL_PROVIDER = "provider"    # цель — имя провайдера
KILL_KINDS = (KILL_FEATURE, KILL_TENANT, KILL_MODEL, KILL_PROVIDER)

ACTION_MODE_AUTO = "mode_auto"
ACTION_OVERRIDE = "override"
ACTION_OVERRIDE_CLEARED = "override_cleared"
ACTION_OVERRIDE_EXPIRED = "override_expired"
ACTION_KILL_ON = "kill_on"
ACTION_KILL_OFF = "kill_off"
ACTION_KILL_EXPIRED = "kill_expired"

ACTOR_AUTO = "auto"       # автоматика выбора режима
ACTOR_SYSTEM = "system"   # истечение срока ручного управления

REASON_ALLOWED = "allowed"
REASON_MODE = "mode"              # возможность выключена текущим режимом
REASON_KILL = "kill_switch"       # возможность выключена kill switch

KILL_NOTICE = "Эта возможность временно отключена дежурным инженером. Основные ответы работают."

DEFAULT_OVERRIDE_TTL_S = 7200.0   # ручное управление само истекает через 2 часа (как в курсе 5)

_NOTICE_NO_AGENTS = "Сейчас ассистент отвечает без сложных многошаговых действий: часть операций недоступна."
_NOTICE_LIGHT = "Сейчас ассистент работает в упрощённом режиме: ответы короче, поиск без дополнительной проверки."
_NOTICE_CACHE_ONLY = "Сейчас доступны только проверенные ответы и шаблоны. Для остальных вопросов обратитесь к оператору."
_NOTICE_READ_ONLY = "Сейчас ассистент только показывает справочные ответы. Изменения (заявки, возвраты) временно недоступны."


# ----------------------------------------------------------------------------------------------------------------------
# Задание 1: реестр режимов, kill switches с аудитом, проверка «разрешена ли возможность»
# ----------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class DegradedMode:
    """Один заранее спроектированный режим: имя, ступень лестницы и набор разрешённых возможностей."""

    name: str
    level: int
    capabilities: frozenset[str]
    routing_mode: str = ROUTING_NORMAL
    notice: str = ""

    def __post_init__(self) -> None:
        # TODO: пустое имя, level < 0, возможности вне CAPABILITIES, routing_mode вне ROUTING_MODES -> ValueError
        ...

    def allows(self, capability: str) -> bool:
        return capability in self.capabilities


_ALL = frozenset(CAPABILITIES)

DEFAULT_MODES: tuple[DegradedMode, ...] = (
    DegradedMode(MODE_FULL, 0, _ALL, ROUTING_NORMAL, ""),
    DegradedMode(MODE_NO_AGENTS, 1, _ALL - {CAP_AGENTS, CAP_BATCH}, ROUTING_DEGRADED, _NOTICE_NO_AGENTS),
    DegradedMode(
        MODE_LIGHT,
        2,
        _ALL - {CAP_AGENTS, CAP_BATCH, CAP_RERANKER, CAP_LONG_CONTEXT},
        ROUTING_DEGRADED,
        _NOTICE_LIGHT,
    ),
    DegradedMode(
        MODE_CACHE_ONLY, 3, frozenset({CAP_CACHE, CAP_TEMPLATES, CAP_WRITES}), ROUTING_EMERGENCY, _NOTICE_CACHE_ONLY
    ),
    DegradedMode(MODE_READ_ONLY, 4, frozenset({CAP_CACHE, CAP_TEMPLATES}), ROUTING_EMERGENCY, _NOTICE_READ_ONLY),
)


class ModeRegistry:
    """Лестница режимов от полного (level 0) к самому ограниченному. Тяжёлый режим не добавляет возможностей."""

    def __init__(self, modes: Iterable[DegradedMode]) -> None:
        # TODO: отсортировать режимы по level; ValueError, если: список пуст, имена не уникальны, уровни не уникальны,
        #       самый лёгкий режим не имеет level 0, более тяжёлый режим ДОБАВЛЯЕТ возможности по сравнению с предыдущим
        # TODO: сохранить лестницу (кортеж) и словарь имя -> режим (их читают ladder/names/base/get)
        ...

    @property
    def ladder(self) -> tuple[DegradedMode, ...]:
        return self._ladder

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(m.name for m in self._ladder)

    @property
    def base(self) -> str:
        return self._ladder[0].name

    def __contains__(self, name: object) -> bool:
        return name in self._by_name

    def __len__(self) -> int:
        return len(self._ladder)

    def get(self, name: str) -> DegradedMode:
        # TODO: вернуть режим по имени; неизвестное имя -> ValueError
        ...

    def level_of(self, name: str) -> int:
        # TODO: level режима
        ...

    def heavier(self, name: str) -> str | None:
        # TODO: имя следующего, более тяжёлого режима; None для самого тяжёлого
        ...

    def lighter(self, name: str) -> str | None:
        # TODO: имя предыдущего, более лёгкого режима; None для базового
        ...


def default_registry() -> ModeRegistry:
    return ModeRegistry(DEFAULT_MODES)


@dataclass(frozen=True)
class AuditRecord:
    at: float
    actor: str
    action: str
    target: str
    reason: str
    before: str = ""
    after: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "at": self.at,
            "actor": self.actor,
            "action": self.action,
            "target": self.target,
            "reason": self.reason,
            "before": self.before,
            "after": self.after,
        }


class AuditLog:
    """Журнал изменений режима и kill switches: кто, когда, что и почему. Только добавление записей."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._records: list[AuditRecord] = []

    def record(
        self, actor: str, action: str, target: str, reason: str, before: str = "", after: str = ""
    ) -> AuditRecord:
        entry = AuditRecord(self._clock(), actor, action, target, reason, before, after)
        self._records.append(entry)
        logger.warning("degraded_audit " + json.dumps(entry.to_dict(), ensure_ascii=False, sort_keys=True))
        return entry

    @property
    def records(self) -> tuple[AuditRecord, ...]:
        return tuple(self._records)

    def where(self, action: str | None = None, target: str | None = None) -> list[AuditRecord]:
        return [
            r
            for r in self._records
            if (action is None or r.action == action) and (target is None or r.target == target)
        ]

    def __len__(self) -> int:
        return len(self._records)


@dataclass(frozen=True)
class KillSwitch:
    kind: str
    target: str
    by: str
    reason: str
    since: float
    expires_at: float | None = None

    @property
    def key(self) -> str:
        return f"{self.kind}:{self.target}"


class KillSwitches:
    """Операционные выключатели без релиза. Каждое включение, снятие и истечение пишется в аудит."""

    def __init__(self, audit: AuditLog, clock: Callable[[], float] = time.monotonic) -> None:
        self._audit = audit
        self._clock = clock
        self._active: dict[tuple[str, str], KillSwitch] = {}

    def _purge(self) -> None:
        now = self._clock()
        for key, switch in sorted(self._active.items()):
            if switch.expires_at is not None and now >= switch.expires_at:
                del self._active[key]
                self._audit.record(
                    ACTOR_SYSTEM, ACTION_KILL_EXPIRED, switch.key, f"истёк срок; включил {switch.by}", "on", "off"
                )

    def engage(
        self, kind: str, target: str, *, by: str, reason: str, ttl_s: float | None = None
    ) -> KillSwitch:
        # TODO: ValueError, если: kind не из KILL_KINDS; target пуст; by или reason пусты; ttl_s не None и <= 0;
        #       kind == KILL_FEATURE и target не из CAPABILITIES (при ошибке ничего не менять и не писать в аудит)
        # TODO: self._purge(); создать KillSwitch(kind, target, by, reason, since=<сейчас>, expires_at=<сейчас + ttl или None>)
        # TODO: сохранить в self._active[(kind, target)] (повторное включение заменяет прежний) и записать в аудит:
        #       self._audit.record(by, ACTION_KILL_ON, switch.key, reason, before, "on"), где before — "on", если уже был, иначе "off"
        ...

    def release(self, kind: str, target: str, *, by: str, reason: str = "") -> bool:
        # TODO: by пустой -> ValueError; self._purge(); такого выключателя нет -> False (в аудит не писать)
        # TODO: убрать выключатель; аудит: self._audit.record(by, ACTION_KILL_OFF, switch.key, reason, "on", "off"); вернуть True
        ...

    def is_engaged(self, kind: str, target: str | None) -> bool:
        # TODO: target is None -> False; self._purge(); включён ли выключатель (kind, target)
        ...

    def get(self, kind: str, target: str | None) -> KillSwitch | None:
        # TODO: то же, но вернуть сам KillSwitch или None
        ...

    def active(self) -> list[KillSwitch]:
        # TODO: self._purge(); список включённых выключателей, отсортированный по (kind, target)
        ...


@dataclass(frozen=True)
class Decision:
    """Ответ на вопрос «можно ли сейчас использовать возможность». notice — что сказать пользователю."""

    allowed: bool
    capability: str
    mode: str
    reason: str
    switch: str | None = None
    notice: str = ""


class CapabilityDisabled(RuntimeError):
    def __init__(self, decision: Decision) -> None:
        super().__init__(
            f"возможность {decision.capability} отключена: {decision.reason}"
            + (f" ({decision.switch})" if decision.switch else f" (режим {decision.mode})")
        )
        self.decision = decision


def evaluate_access(
    registry: ModeRegistry,
    mode_name: str,
    switches: KillSwitches,
    capability: str,
    *,
    tenant: str | None = None,
    model: str | None = None,
    provider: str | None = None,
) -> Decision:
    # TODO: capability не из CAPABILITIES -> ValueError; mode = registry.get(mode_name) (неизвестный режим -> ValueError)
    # TODO: kill switches проверяются первыми, в порядке (KILL_FEATURE, capability), (KILL_TENANT, tenant),
    #       (KILL_MODEL, model), (KILL_PROVIDER, provider); первый включённый ->
    #       Decision(False, capability, mode.name, REASON_KILL, switch.key, KILL_NOTICE)
    # TODO: иначе возможности нет в режиме -> Decision(False, capability, mode.name, REASON_MODE, None, mode.notice)
    # TODO: иначе Decision(True, capability, mode.name, REASON_ALLOWED, None, mode.notice)
    ...


# ----------------------------------------------------------------------------------------------------------------------
# Задание 2: автоматический выбор режима с гистерезисом, ручное переопределение
# ----------------------------------------------------------------------------------------------------------------------

_SLO_LEVELS = ("normal", "warning", "alert")


@dataclass(frozen=True)
class Signals:
    """Сигналы здоровья: доля разомкнутых breaker'ов, burn rate короткого окна, уровень SLO (slo.py, урок 1.3)."""

    open_breaker_share: float = 0.0
    burn_rate: float = 0.0
    slo_level: str = "normal"

    def __post_init__(self) -> None:
        # TODO: open_breaker_share вне [0, 1], burn_rate < 0, slo_level не из _SLO_LEVELS -> ValueError
        ...


@dataclass(frozen=True)
class TriggerRule:
    """Порог входа в режим: срабатывает любой из заданных сигналов (None — сигнал не используется)."""

    mode: str
    breaker_share: float | None = None
    burn_rate: float | None = None
    slo_alert: bool = False

    def __post_init__(self) -> None:
        if self.breaker_share is None and self.burn_rate is None and not self.slo_alert:
            raise ValueError("у правила должен быть хотя бы один сигнал")
        if self.breaker_share is not None and not 0.0 < self.breaker_share <= 1.0:
            raise ValueError("breaker_share должна лежать в (0, 1]")
        if self.burn_rate is not None and self.burn_rate <= 0:
            raise ValueError("burn_rate должен быть положительным")


# Числа иллюстративные: 14.4 — порог быстрого окна из slo.py. В read_only автоматика не заходит: только вручную.
DEFAULT_RULES: tuple[TriggerRule, ...] = (
    TriggerRule(MODE_NO_AGENTS, breaker_share=0.25, burn_rate=6.0, slo_alert=True),
    TriggerRule(MODE_LIGHT, breaker_share=0.5, burn_rate=14.4),
    TriggerRule(MODE_CACHE_ONLY, breaker_share=0.75, burn_rate=30.0),
)


@dataclass(frozen=True)
class HysteresisConfig:
    exit_factor: float = 0.7        # порог удержания = порог входа * exit_factor
    enter_hold_s: float = 30.0      # условие ухудшения должно держаться столько секунд
    exit_hold_s: float = 300.0      # условие улучшения — столько секунд, и только на одну ступень
    override_ttl_s: float = DEFAULT_OVERRIDE_TTL_S

    def __post_init__(self) -> None:
        if not 0.0 < self.exit_factor < 1.0:
            raise ValueError("exit_factor должен лежать строго между 0 и 1")
        if self.enter_hold_s < 0 or self.exit_hold_s < 0:
            raise ValueError("выдержки не могут быть отрицательными")
        if self.override_ttl_s <= 0:
            raise ValueError("override_ttl_s должен быть положительным")


def validate_rules(rules: Sequence[TriggerRule], registry: ModeRegistry) -> None:
    # TODO: ValueError, если правило ведёт в неизвестный режим, в базовый режим (registry.base)
    #       или для одного режима задано больше одного правила
    ...


def rule_entered(signals: Signals, rule: TriggerRule) -> bool:
    # TODO: True, если выполнен любой используемый сигнал правила: open_breaker_share >= rule.breaker_share,
    #       burn_rate >= rule.burn_rate, rule.slo_alert и slo_level == "alert". Сигналы None игнорируются
    ...


def rule_held(signals: Signals, rule: TriggerRule, exit_factor: float) -> bool:
    # TODO: то же, но пороги ниже: значение СТРОГО больше порога * exit_factor;
    #       slo_alert держится, пока slo_level != "normal" (warning ещё держит)
    ...


def required_mode(
    signals: Signals,
    rules: Sequence[TriggerRule],
    registry: ModeRegistry,
    current: str | None = None,
    exit_factor: float = 0.7,
) -> str:
    # TODO: current=None -> базовый режим. Из всех правил выбрать самый тяжёлый режим (по level), для которого
    #       rule_entered(...) ИЛИ (level режима <= level current и rule_held(...)): текущий режим держится, пока сигнал
    #       не упал ниже порога выхода, но удержание не поднимает режим выше текущего. Порядок правил не важен.
    #       Ни одно правило не сработало -> registry.base
    ...


def describe_signals(signals: Signals) -> str:
    return (
        f"open_breaker_share={signals.open_breaker_share:.2f};"
        f"burn_rate={signals.burn_rate:.1f};slo_level={signals.slo_level}"
    )


class BreakerSource(Protocol):
    """Подходит BreakerRegistry из circuit_breaker.py (урок 3.1)."""

    def open_keys(self) -> Sequence[str]: ...

    def snapshot(self) -> Mapping[str, Any]: ...


class VerdictLike(Protocol):
    """Подходит SLOVerdict из slo.py (урок 1.3): level и results[i].short_burn."""

    level: str
    results: Sequence[Any]


def signals_from_health(
    breakers: BreakerSource | None = None,
    verdict: VerdictLike | None = None,
    *,
    burn_rate: float | None = None,
) -> Signals:
    # TODO: доля = len(breakers.open_keys()) / len(breakers.snapshot()); breakers=None или пустой снимок -> 0.0
    # TODO: verdict: slo_level = verdict.level; burn_rate = максимум r.short_burn по verdict.results, пропуская None
    #       (данных нет -> 0.0); verdict=None -> "normal" и 0.0
    # TODO: явный аргумент burn_rate главнее burn rate из verdict
    ...


@dataclass(frozen=True)
class ModeChange:
    at: float
    from_mode: str
    to_mode: str
    reason: str = ""


class ModeSelector:
    """Автоматический выбор режима: ухудшаем после enter_hold_s, улучшаем по одной ступени после exit_hold_s."""

    def __init__(
        self,
        registry: ModeRegistry,
        rules: Sequence[TriggerRule] = DEFAULT_RULES,
        config: HysteresisConfig | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        validate_rules(rules, registry)
        self.registry = registry
        self.rules = tuple(rules)
        self.config = config or HysteresisConfig()
        self._clock = clock
        self._mode = registry.base
        self._enter_since: float | None = None
        self._exit_since: float | None = None
        self._changed_at = clock()
        self.history: list[ModeChange] = []

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def since_s(self) -> float:
        return self._clock() - self._changed_at

    def _switch(self, target: str, reason: str) -> None:
        now = self._clock()
        self.history.append(ModeChange(now, self._mode, target, reason))
        self._mode = target
        self._changed_at = now
        self._enter_since = None
        self._exit_since = None

    def evaluate(self, signals: Signals) -> str:
        # TODO: target = required_mode(signals, self.rules, self.registry, self._mode, self.config.exit_factor)
        # TODO: target тяжелее текущего: сбросить отсчёт выхода, запомнить момент начала (если ещё не помнили);
        #       если держится >= enter_hold_s — self._switch(target, "degrade:" + describe_signals(signals))
        # TODO: target легче текущего: сбросить отсчёт входа, запомнить момент начала; если держится >= exit_hold_s —
        #       перейти на ОДНУ ступень вниз (registry.lighter), но не ниже target: self._switch(step, "recover:" + ...)
        # TODO: target равен текущему: сбросить оба отсчёта (короткий всплеск не накапливается)
        # TODO: вернуть self._mode
        ...


class DegradedModeController:
    """Единая точка: режим (автоматика + ручное переопределение), kill switches, аудит, проверка возможностей."""

    def __init__(
        self,
        registry: ModeRegistry | None = None,
        *,
        rules: Sequence[TriggerRule] = DEFAULT_RULES,
        config: HysteresisConfig | None = None,
        clock: Callable[[], float] = time.monotonic,
        audit: AuditLog | None = None,
    ) -> None:
        self.registry = registry or default_registry()
        self.config = config or HysteresisConfig()
        self._clock = clock
        validate_rules(rules, self.registry)
        self.audit = audit or AuditLog(clock)
        self.switches = KillSwitches(self.audit, clock)
        self.selector = ModeSelector(self.registry, rules, self.config, clock=clock)
        self._override: tuple[str, str, str, float] | None = None  # (режим, кто, почему, момент окончания)

    # --- режим ---------------------------------------------------------------------------------------------------

    def _expire_override(self) -> None:
        if self._override is not None and self._clock() >= self._override[3]:
            mode, by, _reason, _until = self._override
            self._override = None
            self.audit.record(
                ACTOR_SYSTEM, ACTION_OVERRIDE_EXPIRED, "mode", f"истёк срок; включил {by}", mode, self.selector.mode
            )

    @property
    def automatic_mode(self) -> str:
        return self.selector.mode

    @property
    def mode(self) -> str:
        self._expire_override()
        return self._override[0] if self._override is not None else self.selector.mode

    @property
    def current(self) -> DegradedMode:
        return self.registry.get(self.mode)

    def evaluate(self, signals: Signals) -> str:
        # TODO: прогнать signals через self.selector; если автоматический режим сменился — запись в аудит:
        #       self.audit.record(ACTOR_AUTO, ACTION_MODE_AUTO, "mode", <reason последней записи selector.history>, before, after)
        # TODO: вернуть ЭФФЕКТИВНЫЙ режим self.mode (ручное переопределение продолжает действовать, автоматика считает «под» ним)
        ...

    def override(self, mode: str, *, by: str, reason: str, ttl_s: float | None = None) -> str:
        # TODO: ValueError, если by или reason пусты, ttl_s не None и <= 0, режим неизвестен (registry.get)
        # TODO: before = self.mode; ttl по умолчанию self.config.override_ttl_s; self._override = (mode, by, reason, clock() + ttl)
        # TODO: аудит: self.audit.record(by, ACTION_OVERRIDE, "mode", reason, before, mode); повторный override заменяет прежний
        # TODO: вернуть self.mode
        ...

    def clear_override(self, *, by: str, reason: str = "") -> str:
        # TODO: by пустой -> ValueError; self._expire_override(); если переопределения нет — вернуть self.mode без записи в аудит
        # TODO: иначе снять его и записать self.audit.record(by, ACTION_OVERRIDE_CLEARED, "mode", reason, <был>, self.selector.mode)
        ...

    # --- проверки для API и агентов --------------------------------------------------------------------------------

    def check(
        self,
        capability: str,
        *,
        tenant: str | None = None,
        model: str | None = None,
        provider: str | None = None,
    ) -> Decision:
        return evaluate_access(
            self.registry, self.mode, self.switches, capability, tenant=tenant, model=model, provider=provider
        )

    def require(
        self,
        capability: str,
        *,
        tenant: str | None = None,
        model: str | None = None,
        provider: str | None = None,
    ) -> Decision:
        decision = self.check(capability, tenant=tenant, model=model, provider=provider)
        if not decision.allowed:
            raise CapabilityDisabled(decision)
        return decision

    def available(
        self, *, tenant: str | None = None, model: str | None = None, provider: str | None = None
    ) -> frozenset[str]:
        return frozenset(
            cap
            for cap in CAPABILITIES
            if self.check(cap, tenant=tenant, model=model, provider=provider).allowed
        )

    def snapshot(self) -> dict[str, Any]:
        # TODO: словарь для GET /metrics/mode с ключами: mode, automatic_mode, routing_mode (routing_mode эффективного режима),
        #       override (None или {"mode", "by", "reason", "expires_in_s"} с округлением до 3 знаков),
        #       since_s (секунд с последней смены автоматического режима, round(..., 3)), changes (число записей selector.history),
        #       kill_switches (список ключей включённых выключателей, например ["model:big"])
        ...
