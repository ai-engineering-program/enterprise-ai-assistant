from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Iterable, Mapping, Protocol

from app.routing.router import DEFAULT_MODEL, RouteDecision, RouteRequest, Router


__all__ = [
    "NORMAL",
    "DOWNGRADE",
    "BLOCK",
    "STATES",
    "PERIODS",
    "SCOPE_TENANT",
    "SCOPE_USER",
    "UNKNOWN_TENANT",
    "BLOCKED_MODEL",
    "REASON_DOWNGRADE",
    "REASON_FLOOR",
    "REASON_BLOCK",
    "REASON_QUOTA",
    "REASON_UNAVAILABLE",
    "DEFAULT_LADDER",
    "DEFAULT_PROTECTED_DEPARTMENTS",
    "period_key",
    "hour_key",
    "spend_key",
    "count_key",
    "Budget",
    "SpendStore",
    "InMemorySpendStore",
    "BudgetStatus",
    "BudgetLedger",
    "SpendAnomaly",
    "AnomalyDetector",
    "DowngradePolicy",
    "BudgetRouter",
    "is_blocked",
]

logger = logging.getLogger(__name__)

# Состояния бюджета по возрастанию строгости.
NORMAL = "normal"
DOWNGRADE = "downgrade"
BLOCK = "block"
STATES = (NORMAL, DOWNGRADE, BLOCK)

PERIODS = ("day", "month", "quarter")
SCOPE_TENANT = "tenant"   # подразделение или интеграция; в запросе это RouteRequest.department
SCOPE_USER = "user"       # сотрудник; в запросе это RouteRequest.user_id (псевдоним, не имя)
UNKNOWN_TENANT = "unknown"  # под этим именем учитываются запросы без подразделения

# Псевдомодель «отказ». Если решение с ней по ошибке дойдёт до клиента LLM, запрос упадёт, а не потратит деньги.
BLOCKED_MODEL = "budget-blocked"

REASON_DOWNGRADE = "budget_downgrade"      # budget_downgrade:tenant:bi-reports; class:complex
REASON_FLOOR = "budget_floor"              # мягкий бюджет исчерпан: только своё оборудование
REASON_BLOCK = "budget_block"              # жёсткий бюджет исчерпан: отказ
REASON_QUOTA = "quota_exceeded"            # исчерпана квота запросов в час
REASON_UNAVAILABLE = "budget_unavailable"  # учёт расходов недоступен

# Лестница понижения: какая модель заменяет какую. Понижается только сильная модель —
# на неё приходится 79% расходов при 11,9% запросов.
DEFAULT_LADDER: Mapping[str, str] = {"strong-default": "mid-domestic"}
DEFAULT_PROTECTED_DEPARTMENTS: frozenset[str] = frozenset({"legal"})


# --- Ключи --------------------------------------------------------------------------------------

def period_key(now: datetime, period: str = "month") -> str:
    # TODO: "day" -> "2027-02-09", "month" -> "2027-02", "quarter" -> "2027-Q1" (кварталы по 3 месяца)
    # TODO: период не из PERIODS -> ValueError
    ...


def hour_key(now: datetime) -> str:
    # TODO: "2027-01-15T03" — год, месяц, день и час (минуты отбрасываются)
    ...


def spend_key(scope: str, ident: str, bucket: str) -> str:
    # TODO: ключ суммы расходов: "spend:<scope>:<ident>:<bucket>"; bucket — period_key или hour_key
    ...


def count_key(scope: str, ident: str, bucket: str) -> str:
    # TODO: ключ счётчика запросов: "count:<scope>:<ident>:<bucket>" (не должен совпадать с spend_key)
    ...


# --- Бюджет и хранилище ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Budget:
    """Лимит расходов в рублях на период (месяц или квартал — задаёт BudgetLedger)."""

    limit_rub: float
    downgrade_at: float = 0.8     # доля лимита, с которой начинается понижение модели
    block_at: float = 1.0         # доля лимита, с которой бюджет считается исчерпанным
    hard_stop: bool = True        # True — отказ; False — только своё оборудование (для людей)
    hourly_request_limit: int | None = None   # квота запросов в час; None — квоты нет

    def __post_init__(self) -> None:
        # TODO: limit_rub <= 0 -> ValueError
        # TODO: должно выполняться 0 < downgrade_at <= block_at, иначе ValueError
        # TODO: hourly_request_limit, если задан, должен быть > 0, иначе ValueError
        ...

    def share(self, spent_rub: float) -> float:
        # TODO: какая доля лимита потрачена (может быть больше 1)
        ...

    def state_for(self, spent_rub: float) -> str:
        # TODO: share >= block_at -> BLOCK; share >= downgrade_at -> DOWNGRADE; иначе NORMAL
        ...


class SpendStore(Protocol):
    """Хранилище накопительных сумм. В продакшене — Redis (INCRBYFLOAT), в тестах — память."""

    def add(self, key: str, amount: float) -> float: ...   # прибавить и вернуть новую сумму

    def get(self, key: str) -> float: ...                  # нет ключа -> 0.0


class InMemorySpendStore:
    def __init__(self) -> None:
        # TODO: словарь значений и threading.Lock — запросы приходят из нескольких потоков
        ...

    def add(self, key: str, amount: float) -> float:
        # TODO: amount < 0 -> ValueError (возвраты — отдельная операция, здесь их нет)
        # TODO: под блокировкой прибавить amount к значению ключа и вернуть новую сумму
        ...

    def get(self, key: str) -> float:
        # TODO: значение ключа или 0.0
        ...


@dataclass(frozen=True)
class BudgetStatus:
    """Состояние одного бюджета (подразделения или сотрудника) на сейчас."""

    scope: str
    ident: str
    state: str            # NORMAL / DOWNGRADE / BLOCK
    spent_rub: float
    limit_rub: float
    hard_stop: bool
    quota_exceeded: bool = False   # исчерпана квота запросов в этот час

    @property
    def share(self) -> float:
        # TODO: spent_rub / limit_rub
        ...


# --- Учёт расходов ---------------------------------------------------------------------------------

class BudgetLedger:
    """Ведомость расходов: сколько потратили подразделения и сотрудники и в каком они состоянии."""

    def __init__(
        self,
        tenant_budgets: Mapping[str, Budget],
        *,
        default_tenant_budget: Budget,
        user_budget: Budget | None = None,
        store: SpendStore | None = None,
        clock: Callable[[], datetime] | None = None,
        period: str = "month",
    ) -> None:
        # TODO: период не из PERIODS -> ValueError
        # TODO: сохранить КОПИЮ tenant_budgets, остальные параметры; store=None -> InMemorySpendStore();
        #       clock=None -> datetime.now (время всегда берём у clock — так тесты детерминированы)
        ...

    def budget_for(self, scope: str, ident: str) -> Budget | None:
        # TODO: tenant -> tenant_budgets.get(ident, default_tenant_budget) — неизвестное подразделение
        #       НЕ безлимитное; user -> user_budget (может быть None); другой scope -> ValueError
        ...

    def record(self, tenant: str, user: str, cost_rub: float) -> None:
        # TODO: cost_rub < 0 -> ValueError
        # TODO: пустое подразделение учитывается как UNKNOWN_TENANT
        # TODO: прибавить cost_rub к spend_key(tenant, период) и spend_key(tenant, час);
        #       счётчик запросов count_key(tenant, час) увеличить на 1
        # TODO: если user не пустой: spend_key(user, период) и count_key(user, час)
        # TODO: время — один вызов clock() на запись
        ...

    def record_breakdown(self, tenant: str, user: str, breakdown: Any) -> float:
        # TODO: взять breakdown.total_cost (ComponentBreakdown из урока 2.2; здесь достаточно
        #       любого объекта с таким атрибутом), записать через record, вернуть стоимость
        ...

    def spent(self, scope: str, ident: str) -> float:
        # TODO: сумма за ТЕКУЩИЙ период (по clock); для tenant пустое имя -> UNKNOWN_TENANT
        ...

    def status(self, scope: str, ident: str) -> BudgetStatus:
        # TODO: бюджет через budget_for; для scope без бюджета -> ValueError
        # TODO: state = budget.state_for(spent)
        # TODO: quota_exceeded = True, если у бюджета задан hourly_request_limit и счётчик
        #       count_key(scope, ident, hour_key(сейчас)) уже достиг лимита
        ...

    def evaluate(self, tenant: str, user: str = "") -> BudgetStatus:
        # TODO: статус подразделения; если user непустой и есть user_budget — ещё и статус сотрудника
        # TODO: исчерпанная квота главнее: вернуть первый статус с quota_exceeded (подразделение раньше)
        # TODO: иначе — статус с самым строгим состоянием (порядок STATES); при равенстве — подразделение
        ...


# --- Аномалии расходов -----------------------------------------------------------------------------

@dataclass(frozen=True)
class SpendAnomaly:
    tenant: str
    hour: str                # hour_key текущего часа
    spent_rub: float         # потрачено за текущий час
    baseline_rub: float      # обычный расход в этот час суток
    ratio: float | None      # spent / baseline; None, если baseline == 0


class AnomalyDetector:
    """Сравнивает расход текущего часа с обычным расходом в тот же час суток за последние дни."""

    def __init__(
        self,
        store: SpendStore,
        clock: Callable[[], datetime] | None = None,
        *,
        factor: float = 5.0,
        min_rub: float = 300.0,
        lookback_days: int = 7,
    ) -> None:
        # TODO: factor <= 1, min_rub < 0 или lookback_days < 1 -> ValueError
        # TODO: сохранить параметры; clock=None -> datetime.now
        ...

    def baseline(self, tenant: str, now: datetime) -> float:
        # TODO: МЕДИАНА (statistics.median) расходов подразделения за тот же час суток
        #       в каждый из lookback_days предыдущих дней: hour_key(now - timedelta(days=d)), d = 1..lookback_days
        #       дни без расходов считаются нулём; среднее не годится — один прошлый всплеск исказит базу
        ...

    def check(self, tenant: str) -> SpendAnomaly | None:
        # TODO: spent — расход за текущий час (spend_key(tenant, hour_key(now)))
        # TODO: аномалия, если spent >= min_rub И spent >= factor * baseline; иначе None
        # TODO: ratio = spent / baseline или None при нулевой базе
        ...

    def scan(self, tenants: Iterable[str]) -> list[SpendAnomaly]:
        # TODO: аномалии по перечисленным подразделениям в порядке перечисления (без None)
        ...


# --- Политика и подключение к маршрутизатору ----------------------------------------------------------

@dataclass(frozen=True)
class DowngradePolicy:
    ladder: Mapping[str, str] = field(default_factory=lambda: dict(DEFAULT_LADDER))
    protected_departments: frozenset[str] = DEFAULT_PROTECTED_DEPARTMENTS   # нижняя граница качества
    floor_model: str = "small-local"   # куда уходят запросы мягкого бюджета, когда он исчерпан

    def __post_init__(self) -> None:
        # TODO: цепочка понижений не должна зацикливаться (в том числе модель -> она же): ValueError
        ...

    def lower(self, model: str) -> str | None:
        # TODO: модель на ступень ниже по лестнице или None, если понижать нечего
        ...


def is_blocked(decision: RouteDecision) -> bool:
    # TODO: True, если решение — отказ (model == BLOCKED_MODEL)
    ...


class BudgetRouter(Router):
    """Обёртка над любым маршрутизатором: меняет решение в зависимости от бюджета.

    Обёртка не знает, как выбрана модель (правила, классификатор), и не выбирает её заново.
    """

    def __init__(self, inner: Router, ledger: BudgetLedger, policy: DowngradePolicy | None = None) -> None:
        # TODO: сохранить inner, ledger; policy=None -> DowngradePolicy()
        # TODO: self.default_model = getattr(inner, "default_model", DEFAULT_MODEL)
        #       (super().__init__ не вызываем: обёртка не должна зависеть от того, реализован ли Router)
        ...

    def route(self, request: RouteRequest) -> RouteDecision:
        # 1. decision = self.inner.route(request)  (исключения внутреннего маршрутизатора не перехватывать)
        # 2. status = self.ledger.evaluate(request.department, request.user_id)
        #    ЛЮБОЕ исключение учёта: logger.exception(...), затем понижение с причиной REASON_UNAVAILABLE
        #    (не пробрасывать — иначе route_safely вернёт strong-default, то есть самый дорогой путь;
        #    и не пропускать без ограничений)
        # 3. status.quota_exceeded -> отказ: model=BLOCKED_MODEL, fallback_model=None,
        #    reason="quota_exceeded:<scope>:<ident>; <прежняя причина>"
        # 4. NORMAL -> вернуть decision как есть (тот же объект)
        # 5. BLOCK: hard_stop -> отказ с reason="budget_block:<scope>:<ident>; ...";
        #    иначе модель = policy.floor_model, fallback_model=None, reason="budget_floor:...;
        #    (если модель и так floor_model — вернуть decision без изменений)
        # 6. DOWNGRADE: reason="budget_downgrade:<scope>:<ident>; ..."
        #    - request.department в protected_departments -> decision без изменений
        #    - модель = policy.lower(model) или та же, если понижать нечего
        #    - fallback_model тоже пропустить через лестницу; если стал равен новой модели -> None
        #      (запасная дорогая модель не должна вернуть расходы)
        #    - если ничего не изменилось — вернуть тот же decision
        # 7. изменённое решение собирать через dataclasses.replace; request_class сохраняется;
        #    request и исходное решение не изменять
        ...
