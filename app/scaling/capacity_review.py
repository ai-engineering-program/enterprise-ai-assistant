from __future__ import annotations

import math  # noqa: F401 - понадобится в replicas_for_headroom и assess_pool
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from app.observability.quality_alerts import (
    DEFAULT_BURN_POLICIES,
    ROUTE_DASHBOARD,
    ROUTE_PAGE,
    ROUTE_TICKET,
    SEVERITY_INFO,
    Alert,  # noqa: F401 - понадобится в to_alert
    BurnPolicy,
    alert_key,  # noqa: F401 - понадобится в to_alert
)
from app.observability.usage import SEVERITY_CRITICAL, SEVERITY_WARNING
from app.scaling.capacity_plan import CapacityPlan
from app.scaling.load_test import Breach, LoadReport
from app.scaling.signals import DEFAULT_THRESHOLDS, SignalThresholds

__all__ = [
    "RISK_NO_HEADROOM",
    "RISK_LOW_HEADROOM",
    "RISK_NO_LOSS_MARGIN",
    "RISK_QUOTA_CEILING",
    "RISK_SCALE_UP_DEPENDENCY",
    "RISK_PLAN_GAP",
    "RISK_TEST_BREACH",
    "RISK_TEST_SHORT",
    "ACTION_ADD_REPLICAS",
    "ACTION_RAISE_QUOTA",
    "ACTION_PREWARM",
    "ACTION_RERUN_LOAD_TEST",
    "ACTION_ENABLE_SPILLOVER",
    "ACTION_DEFER_BATCH",
    "ACTION_TIGHTEN_ADMISSION",
    "VERDICT_GO",
    "VERDICT_CONDITIONAL",
    "VERDICT_NO_GO",
    "KIND_THRESHOLD",
    "KIND_BURN",
    "SIGNAL_INDEX",
    "SIGNAL_WAITING",
    "SIGNAL_KV",
    "SIGNAL_WARMING_AGE",
    "SIGNAL_SATURATED",
    "CAT_CAPACITY",
    "RUNBOOK_SURGE",
    "RUNBOOK_BACKLOG",
    "ROUTE_BY_SEVERITY",
    "PoolConfig",
    "PoolForecast",
    "ReviewPolicy",
    "PoolReview",
    "Risk",
    "Action",
    "FleetReview",
    "AlertRule",
    "RuleState",
    "BurnState",
    "replicas_lost",
    "capacity_headroom",
    "headroom_after_loss",
    "effective_replicas",
    "replicas_for_headroom",
    "replicas_for_loss_margin",
    "proven_rps",
    "assess_pool",
    "pool_risks",
    "load_test_risks",
    "recommend_actions",
    "build_review",
    "render_review",
    "exhaustion_eta_s",
    "build_alert_rules",
    "evaluate_threshold_rule",
    "saturation_burn_rate",
    "evaluate_saturation_burn",
    "to_alert",
]

_EPS = 1e-9

# --------------------------------------------------------------------------
# Константы (готово)
# --------------------------------------------------------------------------

RISK_NO_HEADROOM = "no_headroom"                    # ёмкость к пику меньше прогнозного пика
RISK_LOW_HEADROOM = "low_headroom"                  # запас есть, но меньше политики
RISK_NO_LOSS_MARGIN = "no_loss_margin"              # после потери реплики/зоны запас ниже политики
RISK_QUOTA_CEILING = "quota_ceiling"                # расписание прогноза требует больше реплик, чем разрешает потолок
RISK_SCALE_UP_DEPENDENCY = "scale_up_dependency"    # установленных реплик на пик не хватает: ждём холодный старт
RISK_PLAN_GAP = "plan_gap"                          # к пику реплик меньше, чем в плане ёмкости (урок 1.2)
RISK_TEST_BREACH = "load_test_breach"               # система нарушила SLO в нагрузочном тесте раньше (или близко к) пика
RISK_TEST_SHORT = "load_test_short"                 # тест не дошёл до пика с запасом или его не было

ACTION_ADD_REPLICAS = "add_replicas"
ACTION_RAISE_QUOTA = "raise_quota"
ACTION_PREWARM = "prewarm"
ACTION_RERUN_LOAD_TEST = "rerun_load_test"
ACTION_ENABLE_SPILLOVER = "enable_spillover"
ACTION_DEFER_BATCH = "defer_batch"
ACTION_TIGHTEN_ADMISSION = "tighten_admission"

VERDICT_GO = "go"
VERDICT_CONDITIONAL = "conditional"
VERDICT_NO_GO = "no_go"

KIND_THRESHOLD = "threshold"
KIND_BURN = "burn"

SIGNAL_INDEX = "saturation_index"          # PoolReport.index.value из app/scaling/signals.py
SIGNAL_WAITING = "waiting_per_replica"     # PoolSignals.waiting_per_replica
SIGNAL_KV = "kv_max"                       # PoolSignals.kv_max
SIGNAL_WARMING_AGE = "warming_age_s"       # сколько секунд самая «старая» реплика в состоянии warming
SIGNAL_SATURATED = "saturated"             # булев флаг «пул насыщен» в каждом отсчёте (scrape, например, раз в 15 с) для burn rate

CAT_CAPACITY = "capacity"                  # категория алертов ёмкости рядом с CAT_QUALITY/CAT_BURN курса 8

RUNBOOK_SURGE = "docs/runbooks/traffic_surge_gpu.md"
RUNBOOK_BACKLOG = "docs/runbooks/queue_backlog.md"

# Маршрут уведомления по важности: так же, как в курсе 8 (page / ticket / dashboard).
ROUTE_BY_SEVERITY = {
    SEVERITY_CRITICAL: ROUTE_PAGE,
    SEVERITY_WARNING: ROUTE_TICKET,
    SEVERITY_INFO: ROUTE_DASHBOARD,
}

EARLY_QUEUE_FRACTION = 0.5     # ранний алерт очереди: половина целевого числа ждущих на реплику
KV_EARLY_MARGIN = 0.10         # ранний алерт KV cache: на 10 п.п. ниже порога насыщения
WARMING_STUCK_FACTOR = 1.5     # реплика «застряла в warming», если прогревается дольше 1,5 × cold_start_s


# --------------------------------------------------------------------------
# Входные данные (готово): конфигурация флота, прогноз, политика
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class PoolConfig:
    """Конфигурация пула флота: один пул = один класс нагрузки (LoadClass из урока 1.2)."""

    name: str
    replicas: int                    # реплик в состоянии ready сейчас (минимум, который держим всегда)
    max_replicas: int                # потолок: квота GPU или лимит autoscaler
    cold_start_s: float              # сколько секунд новая реплика идёт до ready (урок 5.1)
    zones: int = 1                   # зон доступности; при zones > 1 худший отказ — самая крупная зона
    interactive: bool = True         # False — batch: допускает задержку и откладывается первым
    spill_available: bool = False    # разрешён ли spillover для этого пула (политика данных, урок 6.3)
    replica_hour_rub: float = 0.0    # условная цена реплики в час, рубли

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("name must be non-empty")
        if self.replicas < 0 or self.max_replicas < self.replicas:
            raise ValueError("нужно 0 <= replicas <= max_replicas")
        if self.cold_start_s < 0 or self.zones < 1 or self.replica_hour_rub < 0:
            raise ValueError("некорректный пул")


@dataclass(frozen=True)
class PoolForecast:
    """Прогноз пула на событие: пик (peak_forecast_rps) и расписание реплик (replica_schedule, урок 6.2)."""

    name: str
    peak_rps: float
    schedule: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not (self.peak_rps >= 0 and math.isfinite(self.peak_rps)):
            raise ValueError("peak_rps должен быть неотрицательным конечным числом")
        if any(n < 0 for n in self.schedule):
            raise ValueError("schedule не может содержать отрицательных значений")
        object.__setattr__(self, "schedule", tuple(self.schedule))

    @property
    def scheduled_peak(self) -> int:
        return max(self.schedule, default=0)


@dataclass(frozen=True)
class ReviewPolicy:
    min_headroom: float = 0.2              # запас ёмкости к пику: capacity / peak - 1 не ниже
    min_headroom_after_loss: float = 0.0   # после потери реплики/зоны ёмкости должно хватать как минимум на пик
    test_margin: float = 0.25              # нагрузочный тест должен подтверждать пик с запасом 25%

    def __post_init__(self) -> None:
        if self.min_headroom < 0 or self.test_margin < 0:
            raise ValueError("запасы не могут быть отрицательными")
        if self.min_headroom_after_loss < -1:
            raise ValueError("min_headroom_after_loss должен быть не меньше -1")


# --------------------------------------------------------------------------
# Результаты (готово)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class PoolReview:
    name: str
    peak_rps: float
    goodput_rps: float                    # goodput одной реплики из плана ёмкости
    planned_replicas: int                 # реплик в плане ёмкости (с N+1 и зонами)
    installed_replicas: int               # PoolConfig.replicas
    scheduled_peak_replicas: int          # максимум расписания прогноза
    max_replicas: int
    peak_replicas: int                    # сколько реплик будет к пику: effective_replicas
    capacity_rps: float                   # peak_replicas * goodput_rps
    headroom: float | None                # capacity / peak - 1; None при нулевом пике
    headroom_after_loss: float | None
    installed_headroom: float | None      # то же для installed_replicas (без масштабирования)
    cost_rub_per_hour: float


@dataclass(frozen=True)
class Risk:
    code: str
    pool: str                 # "" — риск всего флота (нагрузочный тест)
    severity: str
    detail: str
    value: float | None = None


@dataclass(frozen=True)
class Action:
    code: str
    pool: str
    priority: int             # 1 — сделать до события, 2 — желательно, 3 — когда будет время
    detail: str
    amount: int | None = None


@dataclass(frozen=True)
class FleetReview:
    pools: tuple[PoolReview, ...]
    risks: tuple[Risk, ...]
    actions: tuple[Action, ...]
    verdict: str
    total_peak_rps: float
    tested_rps: float | None              # до какой нагрузки система подтверждена тестом
    test_headroom: float | None           # tested_rps / total_peak_rps - 1
    cost_rub_per_hour: float

    def pool(self, name: str) -> PoolReview:
        for item in self.pools:
            if item.name == name:
                return item
        raise KeyError(name)

    def risks_for(self, name: str) -> tuple[Risk, ...]:
        return tuple(r for r in self.risks if r.pool == name)

    def has(self, code: str, pool: str | None = None) -> bool:
        return any(r.code == code and (pool is None or r.pool == pool) for r in self.risks)


@dataclass(frozen=True)
class AlertRule:
    """Правило алерта на насыщение. Порог — по сигналам урока 1.3; burn-правило — на доле насыщенных окон."""

    name: str
    pool: str
    kind: str                      # KIND_THRESHOLD или KIND_BURN
    signal: str
    threshold: float               # значение сигнала; для burn — множитель factor из BurnPolicy
    for_s: float                   # сколько секунд подряд сигнал должен быть выше порога (0 для burn)
    severity: str
    route: str
    runbook: str
    burn: BurnPolicy | None = None
    objective: float = 0.0         # доля «ненасыщенных» окон, которую обещаем (для burn)


@dataclass(frozen=True)
class RuleState:
    rule: str
    firing: bool
    since_s: float | None          # когда начался текущий непрерывный отрезок над порогом
    value: float | None            # последнее значение сигнала


@dataclass(frozen=True)
class BurnState:
    firing: bool
    long_burn: float | None
    short_burn: float | None
    long_n: int
    short_n: int


# --------------------------------------------------------------------------
# Задание 1, часть A: арифметика запаса (формулы урока 1.2 в терминах «что есть сейчас»)
# --------------------------------------------------------------------------


def replicas_lost(replicas: int, zones: int) -> int:
    # TODO: сколько реплик теряем в худшем случае: то же правило, что worst_case_loss в уроке 1.2.
    #       ValueError: replicas < 0 или zones < 1. Нет реплик -> 0; одна зона -> 1 (одна реплика);
    #       zones > 1 -> отказ самой крупной зоны: ceil(replicas / zones).
    ...


def capacity_headroom(replicas: int, goodput_rps: float, peak_rps: float) -> float | None:
    # TODO: запас ёмкости до насыщения: replicas * goodput_rps / peak_rps - 1.
    #       ValueError: replicas < 0, goodput_rps < 0 или peak_rps < 0. peak_rps == 0 -> None (запас не определён).
    #       Здесь goodput целиком (насыщение), без целевой утилизации: «сколько ещё можно добавить до предела».
    ...


def headroom_after_loss(replicas: int, zones: int, goodput_rps: float, peak_rps: float) -> float | None:
    # TODO: запас после худшей потери: capacity_headroom(replicas - replicas_lost(replicas, zones), ...).
    ...


def effective_replicas(pool: PoolConfig, scheduled_peak: int) -> int:
    # TODO: сколько реплик будет к пику: расписание прогноза поднимает число реплик выше установленного,
    #       но не выше потолка: min(max(pool.replicas, scheduled_peak), pool.max_replicas).
    #       scheduled_peak < 0 -> ValueError.
    ...


def replicas_for_headroom(peak_rps: float, goodput_rps: float, headroom: float) -> int:
    # TODO: наименьшее число реплик с запасом не меньше headroom: ceil(peak_rps * (1 + headroom) / goodput_rps),
    #       перед ceil округлить до 9 знаков (math.ceil(round(x, 9))).
    #       ValueError: peak_rps < 0 или headroom < 0. peak_rps == 0 -> 0.
    #       goodput_rps <= 0 при peak_rps > 0 -> ValueError.
    ...


def replicas_for_loss_margin(
    peak_rps: float, goodput_rps: float, zones: int, margin: float = 0.0, *, limit: int = 100_000
) -> int:
    # TODO: наименьшее число реплик n, при котором headroom_after_loss(n, zones, goodput_rps, peak_rps)
    #       не меньше margin (с допуском _EPS). peak_rps == 0 -> 0.
    #       ValueError: peak_rps < 0, zones < 1, goodput_rps <= 0 при peak_rps > 0.
    #       Перебирайте n = 1, 2, ...; не нашли до limit включительно -> ValueError.
    ...


# --------------------------------------------------------------------------
# Задание 1, часть B: нагрузочный тест, оценка пула, риски
# --------------------------------------------------------------------------


def proven_rps(report: LoadReport | None, breaches: Mapping[str, Breach | None] | None) -> float | None:
    # TODO: до какой суммарной нагрузки система подтверждена нагрузочным тестом.
    #       Если среди breaches (значения не None) есть нарушения: минимальный sustainable_rps из них
    #       (sustainable_rps is None, то есть нарушена уже первая ступень, считать 0.0).
    #       Иначе, если у report есть ступени: максимальный planned_rps среди ступеней report.steps
    #       (нарушений нет: «выдержали всё, что давали»).
    #       Нет ни нарушений, ни ступеней (report is None или пуст) -> None.
    ...


def assess_pool(pool: PoolConfig, forecast: PoolForecast, class_plan) -> PoolReview:
    # TODO: свести пул, прогноз и класс плана (ClassPlan из capacity_plan.py) в PoolReview.
    #       Имена pool.name, forecast.name и class_plan.name должны совпадать, иначе ValueError.
    #       goodput = class_plan.capacity.goodput_rps; planned = class_plan.replicas;
    #       scheduled = forecast.scheduled_peak; peak_replicas = effective_replicas(pool, scheduled);
    #       capacity_rps = peak_replicas * goodput; headroom = capacity_headroom(peak_replicas, goodput, peak);
    #       headroom_after_loss — для peak_replicas и pool.zones; installed_headroom — для pool.replicas;
    #       cost_rub_per_hour = peak_replicas * pool.replica_hour_rub.
    ...


def pool_risks(review: PoolReview, pool: PoolConfig, policy: ReviewPolicy) -> list[Risk]:
    # TODO: риски одного пула, строго в таком порядке (каждый — не более одного раза):
    #       1) RISK_QUOTA_CEILING, SEVERITY_CRITICAL: scheduled_peak_replicas > pool.max_replicas (value = scheduled_peak_replicas);
    #       2) запас headroom (если не None): headroom + _EPS < 0 -> RISK_NO_HEADROOM, SEVERITY_CRITICAL;
    #          иначе headroom + _EPS < policy.min_headroom -> RISK_LOW_HEADROOM, SEVERITY_WARNING (value = headroom);
    #       3) RISK_NO_LOSS_MARGIN, SEVERITY_WARNING: только если запас headroom не отрицательный (при отрицательном
    #          пул и так в красной зоне) и headroom_after_loss + _EPS < policy.min_headroom_after_loss (value = headroom_after_loss);
    #       4) RISK_SCALE_UP_DEPENDENCY, SEVERITY_WARNING: installed_headroom + _EPS < 0 и peak_replicas > pool.replicas
    #          (нехватку закроет только масштабирование); value = pool.cold_start_s;
    #       5) RISK_PLAN_GAP, SEVERITY_WARNING: peak_replicas < planned_replicas (value = planned_replicas - peak_replicas).
    #       Поле pool у риска — review.name; detail — короткая русская фраза с числами (формат свободный, не пустой).
    ...


def load_test_risks(
    total_peak_rps: float,
    tested: float | None,
    breaches: Mapping[str, Breach | None] | None,
    policy: ReviewPolicy,
) -> list[Risk]:
    # TODO: риски нагрузочного теста для всего флота (суммарный пик total_peak_rps; total_peak_rps == 0 -> []).
    #       Сравнения с допуском _EPS. Не более одного риска:
    #       - tested is None: RISK_TEST_SHORT, SEVERITY_CRITICAL, pool "" (теста нет);
    #       - есть нарушения (значения breaches не None):
    #           tested + _EPS < total_peak_rps -> RISK_TEST_BREACH, SEVERITY_CRITICAL;
    #           иначе tested + _EPS < total_peak_rps * (1 + policy.test_margin) -> RISK_TEST_BREACH, SEVERITY_WARNING;
    #         pool риска — class_name нарушения с минимальным sustainable_rps (None считать 0.0; при равенстве — по имени);
    #       - нарушений нет: tested + _EPS < total_peak_rps * (1 + policy.test_margin) -> RISK_TEST_SHORT,
    #         SEVERITY_WARNING, pool "".
    #       Нарушения есть, но tested не меньше total_peak_rps * (1 + policy.test_margin) — рисков нет.
    #       value риска — tested.
    ...


# --------------------------------------------------------------------------
# Задание 1, часть C: рекомендации и сборка отчёта
# --------------------------------------------------------------------------


def recommend_actions(
    reviews: Sequence[PoolReview],
    pools: Sequence[PoolConfig],
    risks: Sequence[Risk],
    policy: ReviewPolicy,
) -> list[Action]:
    # TODO: рекомендуемые действия. Для каждого пула (в порядке reviews; конфигурацию брать из pools по имени)
    #       mine = риски пула (Risk.pool == review.name), кроме RISK_TEST_BREACH и RISK_TEST_SHORT; critical = среди них есть SEVERITY_CRITICAL;
    #       prio = 1 при critical, иначе 2.
    #       1) Цели по числу реплик (целое число, максимум из них станет target):
    #          RISK_QUOTA_CEILING -> scheduled_peak_replicas; NO_HEADROOM или LOW_HEADROOM ->
    #          replicas_for_headroom(peak, goodput, policy.min_headroom); NO_LOSS_MARGIN ->
    #          replicas_for_loss_margin(peak, goodput, pool.zones, policy.min_headroom_after_loss); PLAN_GAP -> planned_replicas.
    #          Целей нет — reachable = review.peak_replicas.
    #          Иначе: target > pool.max_replicas -> Action ACTION_RAISE_QUOTA (amount = target - max_replicas, prio),
    #          reachable = pool.max_replicas; иначе reachable = max(review.peak_replicas, target).
    #          reachable > review.peak_replicas -> Action ACTION_ADD_REPLICAS (amount = reachable - review.peak_replicas, prio).
    #       2) RISK_SCALE_UP_DEPENDENCY -> ACTION_PREWARM, prio 2, amount = review.peak_replicas - pool.replicas
    #          (прогреть до начала события; в detail укажите cold_start_s).
    #       3) «Рубильники». short = capacity_headroom(reachable, goodput, peak) не None и + _EPS < 0 (даже на потолке пик
    #          не покрыт): pool.spill_available -> ACTION_ENABLE_SPILLOVER, иначе ACTION_TIGHTEN_ADMISSION, prio 1;
    #          если short у interactive-пула, запомнить, что нужно отложить batch.
    #          Не short, но есть RISK_NO_LOSS_MARGIN, pool.spill_available и headroom_after_loss(reachable, ...) не None
    #          и + _EPS < policy.min_headroom_after_loss -> ACTION_ENABLE_SPILLOVER, prio 2.
    #       4) После всех пулов, если нужно отложить batch: для каждого пула из pools с interactive=False (в порядке pools)
    #          -> ACTION_DEFER_BATCH, prio 1 (pool = его имя).
    #       5) Для каждого риска RISK_TEST_BREACH и RISK_TEST_SHORT -> ACTION_RERUN_LOAD_TEST (pool = risk.pool),
    #          prio 1 при SEVERITY_CRITICAL, иначе 3.
    #       Результат — устойчивая сортировка по prio (при равных — порядок создания).
    ...


def build_review(
    plan: CapacityPlan,
    forecasts: Sequence[PoolForecast],
    pools: Sequence[PoolConfig],
    *,
    load_report: LoadReport | None = None,
    breaches: Mapping[str, Breach | None] | None = None,
    policy: ReviewPolicy | None = None,
) -> FleetReview:
    # TODO: собрать отчёт capacity review. policy=None -> ReviewPolicy().
    #       ValueError: pools пуст; имена в pools повторяются; наборы имён pools и forecasts различаются;
    #       пула нет в плане (plan.class_plan(name) бросает KeyError — превратите его в ValueError).
    #       1) reviews = assess_pool для каждого пула (в порядке pools);
    #       2) total_peak = сумма forecast.peak_rps; tested = proven_rps(load_report, breaches);
    #       3) risks = pool_risks всех пулов подряд (в порядке pools) + load_test_risks(total_peak, tested, breaches, policy);
    #       4) actions = recommend_actions(reviews, pools, risks, policy);
    #       5) verdict: есть SEVERITY_CRITICAL риск -> VERDICT_NO_GO; иначе есть любой риск -> VERDICT_CONDITIONAL; иначе VERDICT_GO;
    #       6) test_headroom = tested / total_peak - 1 (None, если tested None или total_peak == 0);
    #          cost_rub_per_hour = сумма по пулам.
    ...


def render_review(review: FleetReview) -> str:
    """Текстовый отчёт для обсуждения с руководителем: вердикт, таблица пулов, риски и действия (готово)."""
    lines = [f"Capacity review: {review.verdict.upper()}"]
    tested = "нет данных" if review.tested_rps is None else f"{review.tested_rps:.1f} rps"
    lines.append(f"Пик флота: {review.total_peak_rps:.1f} rps; подтверждено нагрузкой: {tested}")
    lines.append("пул | пик rps | ёмкость rps | запас | после потери | реплик (уст -> пик / макс) | руб/ч")
    for p in review.pools:
        head = "-" if p.headroom is None else f"{p.headroom:+.0%}"
        loss = "-" if p.headroom_after_loss is None else f"{p.headroom_after_loss:+.0%}"
        lines.append(
            f"{p.name} | {p.peak_rps:.1f} | {p.capacity_rps:.1f} | {head} | {loss} | "
            f"{p.installed_replicas} -> {p.peak_replicas} / {p.max_replicas} | {p.cost_rub_per_hour:.0f}"
        )
    if review.risks:
        lines.append("Риски:")
        for r in review.risks:
            lines.append(f"- [{r.severity}] {r.pool or 'флот'}: {r.code}: {r.detail}")
    if review.actions:
        lines.append("Действия:")
        for i, a in enumerate(review.actions, 1):
            amount = "" if a.amount is None else f" ({a.amount})"
            lines.append(f"{i}. P{a.priority} {a.code}{amount} {a.pool or 'флот'}: {a.detail}")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Задание 2: прогноз исчерпания и алерты на насыщение
# --------------------------------------------------------------------------


def exhaustion_eta_s(capacity_rps: float, current_rps: float, growth_rps_per_s: float) -> float | None:
    # TODO: через сколько секунд нагрузка дойдёт до ёмкости при линейном росте (для дашборда ёмкости).
    #       ValueError: capacity_rps < 0 или current_rps < 0.
    #       current_rps >= capacity_rps -> 0.0 (уже исчерпана, даже при нулевом росте);
    #       иначе growth_rps_per_s <= 0 -> None (не исчерпается); иначе (capacity - current) / growth.
    ...


def build_alert_rules(
    pools: Sequence[PoolConfig],
    thresholds: SignalThresholds = DEFAULT_THRESHOLDS,
    *,
    burn_policies: Sequence[BurnPolicy] = DEFAULT_BURN_POLICIES,
    objective: float = 0.99,
) -> tuple[AlertRule, ...]:
    # TODO: правила алертов на насыщение, ДО нарушения SLO. ValueError: pools пуст, имена повторяются,
    #       objective вне (0, 1). Для каждого пула (в порядке pools) — правила в таком порядке:
    #       1) f"{pool}/saturation_early": KIND_THRESHOLD, SIGNAL_INDEX, threshold = thresholds.exit_index,
    #          for_s=120, SEVERITY_WARNING;
    #       2) f"{pool}/saturation": SIGNAL_INDEX, threshold 1.0, for_s=60,
    #          SEVERITY_CRITICAL для interactive-пула, SEVERITY_WARNING для остальных;
    #       3) f"{pool}/queue_growth": SIGNAL_WAITING, threshold = thresholds.target_waiting_per_replica * EARLY_QUEUE_FRACTION,
    #          for_s=120, SEVERITY_WARNING;
    #       4) f"{pool}/kv_cache": SIGNAL_KV, threshold = round(thresholds.kv_high - KV_EARLY_MARGIN, 6),
    #          for_s=180, SEVERITY_WARNING;
    #       5) f"{pool}/warming_stuck": SIGNAL_WARMING_AGE, threshold = pool.cold_start_s * WARMING_STUCK_FACTOR,
    #          for_s=0, SEVERITY_WARNING;
    #       6) для каждой BurnPolicy: f"{pool}/saturation_burn/{policy.name}": KIND_BURN, SIGNAL_SATURATED,
    #          threshold = policy.factor, for_s=0, severity = policy.severity, burn=policy, objective=objective.
    #       route = ROUTE_BY_SEVERITY[severity]; runbook = RUNBOOK_SURGE для interactive-пула, RUNBOOK_BACKLOG для остальных.
    ...


def evaluate_threshold_rule(rule: AlertRule, series: Sequence[tuple[float, float]]) -> RuleState:
    # TODO: сработало ли пороговое правило. series — пары (время_с, значение) со строго возрастающим временем
    #       (иначе ValueError); rule.kind != KIND_THRESHOLD -> ValueError. Пустой ряд -> RuleState(rule.name, False, None, None).
    #       Смотрим последний непрерывный отрезок, заканчивающийся на последнем отсчёте, где value >= rule.threshold
    #       (граница включена). Последний отсчёт ниже порога -> firing=False, since_s=None, value=последнее значение.
    #       Иначе since_s = время первого отсчёта этого отрезка; firing, если last_t - since_s >= rule.for_s
    #       (граница включена; for_s = 0 срабатывает сразу). Для не сработавшего, но превысившего порог правила
    #       since_s всё равно заполняем (алерт «вот-вот»). value — последнее значение.
    ...


def saturation_burn_rate(saturated: int, total: int, objective: float) -> float | None:
    # TODO: во сколько раз быстрее бюджета «насыщенного времени» мы его тратим:
    #       (saturated / total) / (1 - objective). Та же формула, что burn_rate курса 8, но «плохое» — окно насыщения.
    #       ValueError: objective вне (0, 1) или saturated вне [0, total]. total == 0 -> None.
    ...


def evaluate_saturation_burn(
    samples: Sequence[tuple[float, bool]], now_s: float, policy: BurnPolicy, objective: float
) -> BurnState:
    # TODO: samples — пары (время_с, насыщен ли пул в этом отсчёте: scrape, например, раз в 15 с). Отсчётов должно быть достаточно для policy.min_n в КАЖДОМ окне (при min_n=30 и scrape раз в 15 с короткое окно в 900 с даёт 60).
    #       Длинное окно [now_s - policy.long_s, now_s],
    #       короткое [now_s - policy.short_s, now_s], границы включены. Для каждого окна: n = число отсчётов,
    #       burn = saturation_burn_rate(число насыщенных, n, objective) (None при n == 0).
    #       firing — только если n в ОБОИХ окнах не меньше policy.min_n и оба burn >= policy.factor
    #       (короткое окно говорит «проблема идёт сейчас», длинное — «это не всплеск на минуту»).
    #       Возвращайте BurnState(firing, long_burn, short_burn, long_n, short_n).
    ...


def to_alert(rule: AlertRule, *, now_s: float, observed: float | None, since_s: float | None = None) -> Alert:
    # TODO: превратить сработавшее правило в Alert из app/observability/quality_alerts.py, чтобы AlertManager курса 8
    #       мог маршрутизировать его вместе с остальными. key = alert_key(CAT_CAPACITY, rule.name);
    #       rule=rule.name; category=CAT_CAPACITY; severity=rule.severity; window_start = since_s, если задан и не позже
    #       now_s, иначе now_s; window_end = now_s; observed; expected = rule.threshold;
    #       summary — строка, содержащая имя сигнала и пул; details = {"pool": ..., "runbook": rule.runbook,
    #       "route": rule.route, "kind": rule.kind}.
    ...
