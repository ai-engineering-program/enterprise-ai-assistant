from __future__ import annotations

import math
import random
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import lru_cache

from app.scaling.signals import (
    COMPONENT_QUEUE,
    STATE_NORMAL,
    STATE_REPLICA_DEGRADED,
    STATE_REQUEST_SATURATION,
    STATE_UNKNOWN,
    PoolReport,
    PoolSignals,
    SaturationIndex,
)

__all__ = [
    "DATA_PUBLIC",
    "DATA_INTERNAL",
    "DATA_PERSONAL",
    "DATA_RESTRICTED",
    "DATA_CLASSES",
    "LOCAL_ONLY_DATA",
    "CLASS_INTERACTIVE",
    "CLASS_STANDARD",
    "CLASS_BATCH",
    "ACTION_LOCAL",
    "ACTION_SPILL",
    "ACTION_QUEUE",
    "ACTION_DEGRADE",
    "REASON_LOCAL_ROOM",
    "REASON_NOT_SATURATED",
    "REASON_DATA_POLICY",
    "REASON_TENANT_POLICY",
    "REASON_CLASS_POLICY",
    "REASON_BUDGET",
    "REASON_SPILL",
    "DEFAULT_SLO_WAIT_S",
    "SpillRequest",
    "ClassRule",
    "DEFAULT_RULES",
    "SpillPolicy",
    "SpillDecision",
    "request_cost_rub",
    "data_block_reason",
    "SpillGate",
    "SpillBudget",
    "SpillRouter",
    "TrafficSegment",
    "MixEntry",
    "DaySimConfig",
    "ClassStats",
    "DayReport",
    "default_day_config",
    "default_policy",
    "build_arrivals",
    "pool_report_from_backlog",
    "simulate_day",
]

# Классы данных. Какие из них можно отдавать за периметр, решает политика (SpillPolicy.spillable_data).
DATA_PUBLIC = "public"
DATA_INTERNAL = "internal"
DATA_PERSONAL = "personal"
DATA_RESTRICTED = "restricted"
DATA_CLASSES = (DATA_PUBLIC, DATA_INTERNAL, DATA_PERSONAL, DATA_RESTRICTED)
LOCAL_ONLY_DATA = frozenset({DATA_PERSONAL, DATA_RESTRICTED})   # «истина» симулятора: это за периметр уходить не должно

# Классы запросов.
CLASS_INTERACTIVE = "interactive"   # чат поддержки: человек ждёт ответ
CLASS_STANDARD = "standard"         # корпоративный ассистент: ждать можно минуты
CLASS_BATCH = "batch"               # рассылки, пересчёты: ждать можно часы

# Действия и причины решения.
ACTION_LOCAL = "local"        # обслужить на своём флоте (в том числе встать в обычную локальную очередь)
ACTION_SPILL = "spill"        # отправить в облачный провайдер
ACTION_QUEUE = "queue"        # перелив недоступен: осознанно ждать в локальной очереди
ACTION_DEGRADE = "degrade"    # перелив недоступен: ответить облегчённо на своём флоте

REASON_LOCAL_ROOM = "local_room"            # на своём флоте есть место
REASON_NOT_SATURATED = "not_saturated"      # пул не насыщен, перелив выключен
REASON_DATA_POLICY = "data_policy"          # класс данных нельзя отдавать наружу
REASON_TENANT_POLICY = "tenant_policy"      # тенант не допускает перелив
REASON_CLASS_POLICY = "class_policy"        # класс запроса не переливается
REASON_BUDGET = "budget"                    # исчерпан дневной бюджет или доля класса
REASON_SPILL = "spill"                      # все проверки пройдены, запрос переливается

DEFAULT_SLO_WAIT_S = 60.0   # ожидание, допустимое для класса, которого нет в правилах


# ---------------------------------------------------------------- готовые типы


@dataclass(frozen=True)
class SpillRequest:
    request_id: str
    tenant: str
    request_class: str
    data_class: str
    est_tokens: int

    def __post_init__(self) -> None:
        if not self.request_id:
            raise ValueError("request_id не может быть пустым")
        if self.est_tokens < 0:
            raise ValueError("est_tokens не может быть отрицательным")


@dataclass(frozen=True)
class ClassRule:
    """Правило для класса запросов. priority: меньше — важнее."""

    priority: int
    spill: bool = True                  # можно ли переливать этот класс вообще
    fallback: str = ACTION_QUEUE        # что делать, если перелив недоступен: ACTION_QUEUE или ACTION_DEGRADE
    budget_share: float = 1.0           # какую долю дневного бюджета класс может израсходовать
    slo_wait_s: float = 30.0            # допустимое ожидание до начала обслуживания

    def __post_init__(self) -> None:
        if self.fallback not in (ACTION_QUEUE, ACTION_DEGRADE):
            raise ValueError("fallback должен быть ACTION_QUEUE или ACTION_DEGRADE")
        if not 0.0 <= self.budget_share <= 1.0:
            raise ValueError("budget_share должна быть в [0, 1]")
        if not self.slo_wait_s > 0:
            raise ValueError("slo_wait_s должно быть положительным")


DEFAULT_RULES: Mapping[str, ClassRule] = {
    CLASS_INTERACTIVE: ClassRule(priority=0, spill=True, fallback=ACTION_DEGRADE, budget_share=1.0, slo_wait_s=30.0),
    CLASS_STANDARD: ClassRule(priority=1, spill=True, fallback=ACTION_QUEUE, budget_share=0.6, slo_wait_s=120.0),
    CLASS_BATCH: ClassRule(priority=2, spill=False, fallback=ACTION_QUEUE, budget_share=0.0, slo_wait_s=14400.0),
}


@dataclass(frozen=True)
class SpillPolicy:
    enter_index: float = 1.0                       # индекс насыщения, с которого перелив разрешён
    exit_index: float = 0.8                        # ниже этого индекса перелив выключается (гистерезис)
    min_active_s: float = 120.0                    # минимальное время во включённом состоянии
    spillable_data: frozenset[str] = frozenset({DATA_PUBLIC, DATA_INTERNAL})   # белый список классов данных
    local_only_tenants: frozenset[str] = frozenset()
    daily_budget_rub: float = 3000.0
    rub_per_1k_tokens: float = 1.5                 # условная цена облачного API
    rules: Mapping[str, ClassRule] = field(default_factory=lambda: dict(DEFAULT_RULES))

    def __post_init__(self) -> None:
        # TODO: enter_index не конечен или <= 0 -> ValueError
        # TODO: exit_index вне (0, enter_index] -> ValueError (равенство допустимо: это «гистерезис выключен»)
        # TODO: min_active_s не конечно или < 0, daily_budget_rub не конечен или < 0,
        #       rub_per_1k_tokens не конечна или < 0 -> ValueError
        # TODO: rules пуст -> ValueError
        # TODO: в spillable_data есть метка, которой нет в DATA_CLASSES (опечатка) -> ValueError
        ...


@dataclass(frozen=True)
class SpillDecision:
    request_id: str
    action: str            # ACTION_*
    reason: str            # REASON_*
    cost_rub: float = 0.0  # ненулевая только у ACTION_SPILL
    gate_active: bool = False


# ---------------------------------------------------------------- задание: примитивы


def request_cost_rub(est_tokens: int, rub_per_1k_tokens: float) -> float:
    # TODO: est_tokens / 1000 * rub_per_1k_tokens; отрицательные токены или цена -> ValueError
    ...


def data_block_reason(policy: SpillPolicy, request: SpillRequest) -> str | None:
    # TODO: белый список: data_class не входит в policy.spillable_data -> REASON_DATA_POLICY
    #       (неизвестная и пустая метка тоже не входят: что не разрешено явно, остаётся внутри периметра)
    # TODO: tenant входит в policy.local_only_tenants -> REASON_TENANT_POLICY
    # TODO: иначе None. Причина данных проверяется раньше причины тенанта
    ...


class SpillGate:
    """Включает и выключает перелив по отчёту о пуле — с гистерезисом и минимальным временем во включённом состоянии."""

    def __init__(self, policy: SpillPolicy) -> None:
        # TODO: сохранить self._policy; self._active = False; self._since_s = None (когда последний раз переключались);
        #       self._last_t_s = None (время последнего обработанного отчёта); self.transitions = [] (пары (t_s, включён))
        ...

    @property
    def active(self) -> bool:
        return self._active

    @property
    def since_s(self) -> float | None:
        return self._since_s

    def update(self, report: PoolReport) -> bool:
        # TODO: report.state == STATE_UNKNOWN -> ничего не менять, вернуть текущее состояние (время не запоминать)
        # TODO: report.t_s меньше последнего обработанного -> игнорировать, вернуть текущее состояние; иначе запомнить время
        # TODO: если state == STATE_REPLICA_DEGRADED и report.signals.replicas == 0 — здоровой ёмкости нет:
        #       считать индекс равным math.inf; иначе брать report.index.value
        # TODO: выключен: value >= policy.enter_index -> включить (self._switch(True, t))
        # TODO: включён: value < policy.exit_index (строго) И прошло не меньше policy.min_active_s с момента включения
        #       (граница включительна) -> выключить; иначе остаться включённым
        # TODO: вернуть self._active
        ...

    def _switch(self, active: bool, t: float) -> None:
        self._active = active
        self._since_s = t
        self.transitions.append((t, active))

    def active_time_s(self, until_s: float) -> float:
        total = 0.0
        start: float | None = None
        for t, on in self.transitions:
            if on:
                start = t
            elif start is not None:
                total += max(0.0, min(t, until_s) - start)
                start = None
        if start is not None:
            total += max(0.0, until_s - start)
        return total


class SpillBudget:
    """Дневной бюджет перелива в рублях с долями по классам запросов."""

    def __init__(self, daily_limit_rub: float, class_shares: Mapping[str, float] | None = None, *,
                 day_s: float = 86400.0) -> None:
        # TODO: daily_limit_rub не конечен или < 0, day_s <= 0, доля класса вне [0, 1] -> ValueError
        # TODO: сохранить лимит, копию долей и day_s; потраченное хранить по суткам и по классам
        ...

    def day_of(self, t_s: float) -> int:
        # TODO: номер суток: floor(t_s / day_s)
        ...

    def spent_rub(self, t_s: float, request_class: str | None = None) -> float:
        # TODO: сколько потрачено в сутках момента t_s: всего (request_class=None) или по классу
        ...

    def remaining_rub(self, t_s: float, request_class: str | None = None) -> float:
        # TODO: без класса: лимит - потрачено за сутки
        # TODO: с классом: минимум из общего остатка и остатка доли класса (лимит × доля - потрачено классом);
        #       класс без доли в class_shares ограничен только общим лимитом; результат не меньше 0
        ...

    def try_charge(self, t_s: float, request_class: str, cost_rub: float) -> bool:
        # TODO: cost_rub < 0 -> ValueError
        # TODO: cost_rub больше remaining_rub(t_s, request_class) (допуск 1e-9, ровно до лимита — можно)
        #       -> False и НИЧЕГО не списывать
        # TODO: иначе списать в сутки t_s на класс и вернуть True
        ...


class SpillRouter:
    """Решает, куда отправить запрос: на свой флот, в облако, в очередь или в облегчённый режим."""

    def __init__(self, policy: SpillPolicy, *, budget: SpillBudget | None = None,
                 gate: SpillGate | None = None) -> None:
        self.policy = policy
        self.gate = gate if gate is not None else SpillGate(policy)
        self.budget = budget if budget is not None else SpillBudget(
            policy.daily_budget_rub, {name: rule.budget_share for name, rule in policy.rules.items()})

    def decide(self, request: SpillRequest, report: PoolReport, *, local_has_room: bool = False) -> SpillDecision:
        # TODO: active = self.gate.update(report) — первым делом и при любом исходе (гистерезис живёт на каждом запросе)
        # TODO: local_has_room -> SpillDecision(request_id, ACTION_LOCAL, REASON_LOCAL_ROOM, 0.0, active)
        # TODO: перелив выключен -> ACTION_LOCAL, REASON_NOT_SATURATED (запрос встаёт в обычную локальную очередь)
        # TODO: rule = self.policy.rules.get(request.request_class); запасное действие fallback = rule.fallback,
        #       а для класса без правила — ACTION_QUEUE
        # TODO: проверки по порядку, на первой же неудаче вернуть fallback с причиной и cost_rub=0.0:
        #       1) data_block_reason(...) — вернуть его причину; 2) нет правила или rule.spill ложно -> REASON_CLASS_POLICY;
        #       3) стоимость request_cost_rub(...) и self.budget.try_charge(report.t_s, класс, стоимость) отказал -> REASON_BUDGET
        # TODO: всё пройдено -> ACTION_SPILL, REASON_SPILL, cost_rub=стоимость. Бюджет списывается ТОЛЬКО здесь
        ...


# ---------------------------------------------------------------- готовая часть симулятора


@dataclass(frozen=True)
class TrafficSegment:
    start_s: float
    end_s: float
    rps: float


@dataclass(frozen=True)
class MixEntry:
    tenant: str
    request_class: str
    data_class: str
    weight: float
    est_tokens: int


HOUR = 3600.0

DEFAULT_SEGMENTS = (
    TrafficSegment(0 * HOUR, 6 * HOUR, 0.075),       # ночь
    TrafficSegment(9 * HOUR, 10 * HOUR, 1.0),      # утренний пик
    TrafficSegment(14 * HOUR, 15 * HOUR, 0.85),     # дневной пик
    TrafficSegment(20 * HOUR, 24 * HOUR, 0.15),     # вечер
)

DEFAULT_MIX = (
    MixEntry("retail", CLASS_INTERACTIVE, DATA_INTERNAL, 40, 1500),    # чат поддержки, ПДн замаскированы
    MixEntry("retail", CLASS_INTERACTIVE, DATA_PERSONAL, 8, 1500),     # чат, где маскирование не сработало
    MixEntry("bank", CLASS_INTERACTIVE, DATA_INTERNAL, 5, 1500),       # тенант с договорным запретом перелива
    MixEntry("staff", CLASS_STANDARD, DATA_INTERNAL, 22, 2500),        # корпоративный ассистент
    MixEntry("legal", CLASS_STANDARD, DATA_RESTRICTED, 8, 6000),       # юридический отдел: договоры с ПДн
    MixEntry("marketing", CLASS_BATCH, DATA_PUBLIC, 17, 800),          # рассылки и пересчёты
)


@dataclass(frozen=True)
class DaySimConfig:
    replicas: int = 4
    replica_rps: float = 0.125                      # запросов в секунду на реплику (один запрос = один слот)
    base_rps: float = 0.275                         # нагрузка вне сегментов
    segments: tuple[TrafficSegment, ...] = DEFAULT_SEGMENTS
    mix: tuple[MixEntry, ...] = DEFAULT_MIX
    duration_s: float = 86400.0
    step_s: float = 30.0
    target_waiting_per_replica: float = 4.0        # ждущих на реплику = индекс 1.0
    degrade_rps: float = 0.05                      # отдельная ёмкость облегчённого режима (малая модель, кэш, шаблон)
    must_stay_local_data: frozenset[str] = LOCAL_ONLY_DATA                # «истина» для подсчёта нарушений
    must_stay_local_tenants: frozenset[str] = frozenset({"bank"})
    seed: int = 7

    def __post_init__(self) -> None:
        if self.replicas < 1:
            raise ValueError("replicas должно быть не меньше 1")
        if not (self.replica_rps > 0 and self.step_s > 0 and self.duration_s > 0):
            raise ValueError("replica_rps, step_s и duration_s должны быть положительными")
        if not self.mix or not all(m.weight > 0 for m in self.mix):
            raise ValueError("mix не может быть пустым, веса должны быть положительными")
        if self.degrade_rps < 0:
            raise ValueError("degrade_rps не может быть отрицательной")

    @property
    def steps(self) -> int:
        return int(self.duration_s // self.step_s)

    def rate_at(self, t_s: float) -> float:
        t_s = t_s % 86400.0   # суточный профиль повторяется
        for seg in self.segments:
            if seg.start_s <= t_s < seg.end_s:
                return seg.rps
        return self.base_rps


def default_day_config() -> DaySimConfig:
    return DaySimConfig()


def default_policy(**overrides: object) -> SpillPolicy:
    """Политика примера: тенант bank не переливается, остальное по умолчанию."""
    params: dict[str, object] = {"local_only_tenants": frozenset({"bank"})}
    params.update(overrides)
    return SpillPolicy(**params)  # type: ignore[arg-type]


@lru_cache(maxsize=8)
def build_arrivals(cfg: DaySimConfig) -> tuple[tuple[SpillRequest, ...], ...]:
    """Поступления по шагам (результат кэшируется по конфигурации).
    Детерминировано: число запросов копится дробно, состав выбирает rng с seed."""
    rng = random.Random(cfg.seed)
    weights = [m.weight for m in cfg.mix]
    indices = list(range(len(cfg.mix)))
    carry = 0.0
    counter = 0
    steps: list[tuple[SpillRequest, ...]] = []
    for k in range(cfg.steps):
        carry += cfg.rate_at(k * cfg.step_s) * cfg.step_s
        n = int(carry)
        carry -= n
        batch = []
        for i in rng.choices(indices, weights=weights, k=n):
            m = cfg.mix[i]
            batch.append(SpillRequest(f"r{counter}", m.tenant, m.request_class, m.data_class, m.est_tokens))
            counter += 1
        steps.append(tuple(batch))
    return tuple(steps)


def pool_report_from_backlog(t_s: float, backlog: int, replicas: int,
                             target_waiting_per_replica: float = 4.0) -> PoolReport:
    """Отчёт о пуле по длине локальной очереди — то, что видела бы метрика num_requests_waiting."""
    waiting_per_replica = backlog / replicas
    value = waiting_per_replica / target_waiting_per_replica
    signals = PoolSignals(t_s=t_s, replicas=replicas, waiting=float(backlog),
                          waiting_per_replica=waiting_per_replica)
    index = SaturationIndex(value=value, dominant=COMPONENT_QUEUE, components={COMPONENT_QUEUE: value})
    state = STATE_REQUEST_SATURATION if value >= 1.0 else STATE_NORMAL
    return PoolReport(t_s=t_s, state=state, index=index, signals=signals, raw=signals)


@dataclass(frozen=True)
class ClassStats:
    total: int = 0
    in_slo: int = 0
    spilled: int = 0
    degraded: int = 0

    @property
    def in_slo_share(self) -> float:
        return self.in_slo / self.total if self.total else 1.0


@dataclass(frozen=True)
class DayReport:
    total: int
    served_local: int          # обслужено на своём флоте полноценно
    spilled: int               # отправлено в облако
    degraded: int              # обслужено облегчённо
    final_backlog: int         # осталось в очереди к концу симуляции
    in_slo: int                # обслужено с ожиданием в пределах SLO класса (облегчённые тоже)
    cost_rub: float
    violations: int            # переливов запросов, которым уходить за периметр нельзя
    transitions: int           # переключений перелива (вкл + выкл)
    active_s: float            # сколько секунд перелив был включён
    budget_denied: int         # отказов из-за бюджета
    first_budget_denied_s: float | None
    by_class: Mapping[str, ClassStats]
    reasons: Mapping[str, int]

    @property
    def in_slo_share(self) -> float:
        return self.in_slo / self.total if self.total else 1.0

    @property
    def spill_share(self) -> float:
        return self.spilled / self.total if self.total else 0.0


# ---------------------------------------------------------------- задание: симуляция дня


def _priority(policy: SpillPolicy, request_class: str) -> int:
    rule = policy.rules.get(request_class)
    return rule.priority if rule is not None else 10**6


def _slo_wait_s(policy: SpillPolicy, request_class: str) -> float:
    rule = policy.rules.get(request_class)
    return rule.slo_wait_s if rule is not None else DEFAULT_SLO_WAIT_S


def simulate_day(cfg: DaySimConfig, policy: SpillPolicy, *, router: SpillRouter | None = None) -> DayReport:
    # TODO: router=None -> SpillRouter(policy); arrivals = build_arrivals(cfg); очереди по классам (FIFO, элемент — (запрос, шаг прихода))
    # TODO: на каждом шаге k (t = k * cfg.step_s):
    #   1. слоты: credit += replicas * replica_rps * step_s; целые слоты = floor(credit), остаток переносится на следующий шаг;
    #      так же отдельно копится ёмкость облегчённого режима (degrade_rps * step_s)
    #   2. report = pool_report_from_backlog(t, суммарная длина очередей на начало шага, replicas, target_waiting_per_replica);
    #      router.gate.update(report)
    #   3. классы шага — те, у кого есть очередь или поступления, по возрастанию _priority(policy, класс), затем по имени.
    #      Для каждого класса сначала разберите его очередь (пока есть слоты), затем новые запросы шага:
    #      d = router.decide(запрос, report, local_has_room=слотов >= 1); посчитайте d.reason в reasons
    #        ACTION_SPILL   -> в облако: счёт += d.cost_rub, ожидание 0; нарушение, если data_class в cfg.must_stay_local_data
    #                          или tenant в cfg.must_stay_local_tenants (cfg — «истина», не policy!)
    #        ACTION_LOCAL   -> есть слот: обслужить; нет слота: встать в очередь класса
    #        ACTION_DEGRADE -> есть слот облегчённого режима: обслужить облегчённо; нет: в очередь
    #        ACTION_QUEUE   -> в очередь
    #      REASON_BUDGET: считать budget_denied и запомнить время первого отказа
    #      «в SLO» — обслужено с ожиданием (k - шаг прихода) * step_s <= slo_wait_s класса (_slo_wait_s); облако и облегчённые — ожидание 0.
    #      Решение о переливе принимается один раз, при поступлении: запросы из очереди дальше обслуживаются только локально
    # TODO: после цикла собрать DayReport: total, served_local, spilled, degraded, final_backlog (остаток очередей), in_slo, cost_rub,
    #       violations, transitions = len(router.gate.transitions), active_s = router.gate.active_time_s(steps * step_s),
    #       budget_denied, first_budget_denied_s, by_class (ClassStats по классам), reasons
    # Инвариант: total == served_local + spilled + degraded + final_backlog
    ...
