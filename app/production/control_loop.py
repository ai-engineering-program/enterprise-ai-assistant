from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Optional, Protocol, Sequence

from app.reliability.vtime import ManualClock

__all__ = [
    "KNOB_ROUTING_THRESHOLD",
    "KNOB_CACHE_TTL",
    "KNOB_WARM_POOL",
    "KNOB_MODEL",
    "KNOB_HITL_POLICY",
    "AUTONOMY_AUTO",
    "AUTONOMY_HUMAN",
    "KNOB_POLICIES",
    "CHANGE_AUTO",
    "CHANGE_APPROVAL",
    "CHANGE_HUMAN",
    "ACTION_HOLD",
    "ACTION_LOWER",
    "ACTION_RAISE",
    "REASON_INSUFFICIENT",
    "REASON_IN_BAND",
    "REASON_AT_BOUND",
    "REASON_ABOVE_LIMIT",
    "REASON_BELOW_BAND",
    "SHADOW_OK",
    "SHADOW_TOO_FEW",
    "SHADOW_OVER_LIMIT",
    "CANARY_PROMOTE",
    "CANARY_WAIT",
    "CANARY_ROLLBACK",
    "CANARY_REGRESSION",
    "CANARY_STALLED",
    "CANARY_MIN_DWELL",
    "CANARY_NO_DATA",
    "CANARY_HEALTHY",
    "PHASE_PENDING",
    "PHASE_RUNNING",
    "PHASE_COMPLETED",
    "PHASE_ROLLED_BACK",
    "EVENT_NAIVE_UPDATE",
    "EVENT_LOWERED",
    "EVENT_SHADOW_REJECTED",
    "EVENT_CANARY_STARTED",
    "EVENT_CANARY_COMPLETED",
    "EVENT_CANARY_ROLLED_BACK",
    "EVENT_APPROVAL_NEEDED",
    "EVENT_APPROVED",
    "EVENT_REJECTED",
    "KnobPolicy",
    "PlantParams",
    "Measurement",
    "Assignment",
    "ShadowSample",
    "ShadowProbe",
    "RoutingPlant",
    "Estimate",
    "ObservationWindow",
    "ControlConfig",
    "StepPlan",
    "ShadowVerdict",
    "CanaryConfig",
    "CanaryDecision",
    "CanaryRollout",
    "LoopEvent",
    "LoopController",
    "NaiveController",
    "SafeController",
    "TickPoint",
    "LoopTrace",
    "TraceMetrics",
    "wilson_interval",
    "diff_lower_bound",
    "classify_change",
    "plan_step",
    "shadow_check",
    "trace_metrics",
    "simulate",
    "SweepPoint",
    "sweep_testkit_routing",
]

# --- Какие решения можно автоматизировать (готовая таблица) --------------------------------------------------

KNOB_ROUTING_THRESHOLD = "routing_threshold"
KNOB_CACHE_TTL = "cache_ttl_s"
KNOB_WARM_POOL = "warm_pool_size"
KNOB_MODEL = "model"
KNOB_HITL_POLICY = "hitl_policy"

AUTONOMY_AUTO = "auto"      # петля вправе менять сама, в пределах шага и суммарного отхода от якоря
AUTONOMY_HUMAN = "human"    # петля может только предложить: решение принимает человек

CHANGE_AUTO = "auto"
CHANGE_APPROVAL = "approval"
CHANGE_HUMAN = "human"


@dataclass(frozen=True)
class KnobPolicy:
    knob: str
    autonomy: str
    max_step: float          # за один шаг петли (в единицах ручки)
    approval_total: float    # суммарный отход от последнего одобренного человеком значения (якоря)


KNOB_POLICIES: dict[str, KnobPolicy] = {
    KNOB_ROUTING_THRESHOLD: KnobPolicy(KNOB_ROUTING_THRESHOLD, AUTONOMY_AUTO, 0.08, 0.20),
    KNOB_CACHE_TTL: KnobPolicy(KNOB_CACHE_TTL, AUTONOMY_AUTO, 600.0, 3600.0),
    KNOB_WARM_POOL: KnobPolicy(KNOB_WARM_POOL, AUTONOMY_AUTO, 1.0, 4.0),
    KNOB_MODEL: KnobPolicy(KNOB_MODEL, AUTONOMY_HUMAN, 0.0, 0.0),
    KNOB_HITL_POLICY: KnobPolicy(KNOB_HITL_POLICY, AUTONOMY_HUMAN, 0.0, 0.0),
}

ACTION_HOLD = "hold"
ACTION_LOWER = "lower"   # порог вниз: больше трафика на сильную модель (безопаснее, дороже)
ACTION_RAISE = "raise"   # порог вверх: больше трафика на малую модель (дешевле, рискованнее)

REASON_INSUFFICIENT = "insufficient_data"
REASON_IN_BAND = "in_band"
REASON_AT_BOUND = "at_bound"
REASON_ABOVE_LIMIT = "above_limit"
REASON_BELOW_BAND = "below_band"

SHADOW_OK = "ok"
SHADOW_TOO_FEW = "too_few_samples"
SHADOW_OVER_LIMIT = "proven_over_limit"

CANARY_PROMOTE = "promote"
CANARY_WAIT = "wait"
CANARY_ROLLBACK = "rollback"
CANARY_REGRESSION = "regression"
CANARY_STALLED = "stalled"
CANARY_MIN_DWELL = "min_dwell"
CANARY_NO_DATA = "insufficient_data"
CANARY_HEALTHY = "healthy"

PHASE_PENDING = "pending"
PHASE_RUNNING = "running"
PHASE_COMPLETED = "completed"
PHASE_ROLLED_BACK = "rolled_back"

EVENT_NAIVE_UPDATE = "naive_update"
EVENT_LOWERED = "lowered"
EVENT_SHADOW_REJECTED = "shadow_rejected"
EVENT_CANARY_STARTED = "canary_started"
EVENT_CANARY_COMPLETED = "canary_completed"
EVENT_CANARY_ROLLED_BACK = "canary_rolled_back"
EVENT_APPROVAL_NEEDED = "approval_needed"
EVENT_APPROVED = "approved"
EVENT_REJECTED = "rejected"


# --- Объект управления: стенд (готов, не задание) ---------------------------------------------------------------

@dataclass(frozen=True)
class PlantParams:
    """Параметрическая модель роутинга. Наклон и стоимости откалиброваны по прогону testkit (см. sweep_testkit_routing)."""

    fail_floor: float = 0.0715       # доля проваленных оценок при пороге 0 (почти всё на сильной модели)
    fail_slope: float = 0.0525       # прирост доли провалов на единицу порога (линейная аппроксимация стенда)
    share_slope: float = 0.85        # доля трафика на малую модель = share_slope * порог
    cost_large_rub: float = 3.6      # LLM-стоимость запроса на сильной модели
    cost_small_rub: float = 0.8      # на малой
    requests_per_tick: int = 9000    # запросов за тик (30 минут при 5 rps)
    eval_rate: float = 0.05          # доля запросов, размеченных online eval
    label_delay_ticks: int = 2       # метки приходят позже запроса: judge, implicit signals, окно атрибуции
    tick_s: float = 1800.0
    noise: bool = True               # False: детерминированные ожидаемые счётчики (изолирует эффект запаздывания)
    drift_at_s: Optional[float] = None
    drift_fail: float = 0.0          # сдвиг fail_floor после drift_at_s (дрейф данных, новые документы)

    def __post_init__(self) -> None:
        if self.fail_slope <= 0 or self.share_slope <= 0:
            raise ValueError("fail_slope и share_slope положительны")
        if self.label_delay_ticks < 0 or self.requests_per_tick <= 0 or self.tick_s <= 0:
            raise ValueError("некорректные параметры времени и трафика")
        if not 0.0 < self.eval_rate <= 1.0:
            raise ValueError("eval_rate в (0, 1]")


@dataclass(frozen=True)
class Assignment:
    """Какая версия порога обслуживает какую долю трафика."""

    version: str
    theta: float
    share: float


@dataclass(frozen=True)
class Measurement:
    """Результат online eval по запросам одной версии, обслуженным в момент served_at."""

    version: str
    served_at: float
    available_at: float
    theta: float
    n: int
    bad: float


@dataclass(frozen=True)
class ShadowSample:
    theta: float
    n: int
    bad: float


class ShadowProbe(Protocol):
    def run(self, theta: float, now: float, n: int) -> ShadowSample: ...


class RoutingPlant:
    """Порог -> доля малой модели -> провалы eval и стоимость. Реализует ShadowProbe."""

    def __init__(self, params: PlantParams = PlantParams(), *, rng: Optional[random.Random] = None) -> None:
        self.params = params
        self._rng = rng or random.Random(0)

    def fail_rate(self, theta: float, now: float = 0.0) -> float:
        p = self.params
        floor = p.fail_floor
        if p.drift_at_s is not None and now >= p.drift_at_s:
            floor += p.drift_fail
        return floor + p.fail_slope * theta

    def small_share(self, theta: float) -> float:
        return min(1.0, self.params.share_slope * theta)

    def cost_rub(self, theta: float) -> float:
        p = self.params
        return p.cost_large_rub - (p.cost_large_rub - p.cost_small_rub) * self.small_share(theta)

    def _count(self, n: int, p: float) -> float:
        if not self.params.noise:
            return n * p
        rng = self._rng
        return float(sum(1 for _ in range(n) if rng.random() < p))

    def serve(self, now: float, assignments: Sequence[Assignment]) -> list[Measurement]:
        p = self.params
        out = []
        for a in assignments:
            n = round(p.requests_per_tick * p.eval_rate * a.share)
            if n <= 0:
                continue
            bad = self._count(n, self.fail_rate(a.theta, now))
            out.append(Measurement(a.version, now, now + p.label_delay_ticks * p.tick_s, a.theta, n, bad))
        return out

    def run(self, theta: float, now: float, n: int) -> ShadowSample:
        """Теневой прогон: повтор n запросов на кандидате, метки сразу (офлайн-разметка)."""
        return ShadowSample(theta, n, self._count(n, self.fail_rate(theta, now)))


# --- Статистика --------------------------------------------------------------------------------------------------

def wilson_interval(bad: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 1.0
    p = bad / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def diff_lower_bound(bad_c: float, n_c: int, bad_b: float, n_b: int, z: float = 1.96) -> float:
    """Нижняя граница разности долей (канарейка минус база), метод Ньюкомба на интервалах Уилсона."""
    if n_c <= 0 or n_b <= 0:
        return -1.0
    p_c, p_b = bad_c / n_c, bad_b / n_b
    l_c, _ = wilson_interval(bad_c, n_c, z)
    _, u_b = wilson_interval(bad_b, n_b, z)
    return (p_c - p_b) - math.sqrt((p_c - l_c) ** 2 + (u_b - p_b) ** 2)


# --- Упражнение 1: окно, ступень, shadow, анализ трассы -----------------------------------------------------------

@dataclass(frozen=True)
class Estimate:
    n: int
    bad: float

    @property
    def rate(self) -> float:
        return self.bad / self.n if self.n > 0 else 0.0

    @property
    def se(self) -> float:
        if self.n <= 0:
            return 0.0
        r = self.rate
        return math.sqrt(r * (1.0 - r) / self.n)


class ObservationWindow:
    """Окно наблюдения: считает только запросы, обслуженные ПОСЛЕ последнего изменения порога."""

    def __init__(self, span_s: float) -> None:
        if span_s <= 0:
            raise ValueError("span_s должен быть положительным")
        self.span_s = span_s
        self._since = -math.inf
        self._items: list[Measurement] = []

    @property
    def since(self) -> float:
        return self._since

    def restart(self, now: float) -> None:
        # TODO: запомнить момент изменения (since = now) и сбросить накопленные измерения
        ...

    def add(self, m: Measurement) -> bool:
        # TODO: измерение с served_at <= since устарело (запросы шли по старому порогу): вернуть False
        # TODO: иначе сохранить его и вернуть True
        ...

    def estimate(self) -> Estimate:
        # TODO: нет измерений -> Estimate(0, 0.0)
        # TODO: граница окна = (самый свежий served_at среди сохранённых) - span_s; суммировать n и bad измерений со served_at строго больше границы
        ...


@dataclass(frozen=True)
class ControlConfig:
    limit: float = 0.10            # верхняя граница доли провалов, при превышении порог понижаем
    band: float = 0.012            # ширина зоны гистерезиса: [limit - band, limit] — ничего не делаем
    g_est: float = 0.0525          # оценка наклона: доля провалов на единицу порога
    min_step: float = 0.01
    max_step_up: float = 0.04      # ослабление (дешевле): шаг осторожный
    max_step_down: float = 0.08    # ужесточение (безопаснее): шаг крупнее
    theta_min: float = 0.05
    theta_max: float = 0.90
    z_act: float = 1.0             # реагируем, только если выход из зоны доказан на z_act стандартных ошибок
    min_samples: int = 2700        # запросов с метками после последнего изменения
    window_s: float = 6 * 1800.0   # ширина окна по времени обслуживания (от самого свежего обслуженного тика)
    shadow_n: int = 2000
    shadow_min_samples: int = 1000
    cooldown_s: float = 4 * 3600.0  # пауза после отклонённого shadow или отката canary
    z_shadow: float = 1.96

    def __post_init__(self) -> None:
        if not 0.0 < self.limit < 1.0 or self.band <= 0 or self.band >= self.limit:
            raise ValueError("нужно 0 < band < limit < 1")
        if not 0.0 < self.min_step <= min(self.max_step_up, self.max_step_down):
            raise ValueError("нужно 0 < min_step <= max_step_*")
        if not 0.0 <= self.theta_min < self.theta_max <= 1.0:
            raise ValueError("нужно 0 <= theta_min < theta_max <= 1")
        if self.g_est <= 0 or self.min_samples <= 0 or self.window_s <= 0:
            raise ValueError("g_est, min_samples, window_s положительны")


@dataclass(frozen=True)
class StepPlan:
    action: str
    theta: float
    reason: str

    @property
    def changed(self) -> bool:
        return self.action != ACTION_HOLD


def classify_change(knob: str, anchor: float, proposed: float) -> str:
    # TODO: неизвестная ручка -> ValueError; ручка с autonomy human -> CHANGE_HUMAN
    # TODO: |proposed - anchor| > approval_total (граница включительно допустима) -> CHANGE_APPROVAL, иначе CHANGE_AUTO
    ...


def plan_step(theta: float, estimate: Estimate, cfg: ControlConfig) -> StepPlan:
    # TODO: estimate.n < cfg.min_samples -> StepPlan(HOLD, theta, REASON_INSUFFICIENT)
    # TODO: center = limit - band/2; f = estimate.rate
    # TODO: f - z_act*se > limit -> LOWER: шаг = (f - center)/g_est, не меньше min_step и не больше max_step_down; новый порог не ниже theta_min
    # TODO: f + z_act*se < limit - band -> RAISE: шаг = (center - f)/g_est, в пределах [min_step, max_step_up]; не выше theta_max
    # TODO: иначе HOLD / REASON_IN_BAND. Порог округлить до 4 знаков; если порог не изменился (упёрлись в границу) -> HOLD / REASON_AT_BOUND
    ...


@dataclass(frozen=True)
class ShadowVerdict:
    accept: bool
    reason: str
    rate: float
    low: float
    n: int


def shadow_check(sample: ShadowSample, *, limit: float, min_samples: int, z: float = 1.96) -> ShadowVerdict:
    # TODO: rate = bad / n (0.0 при n == 0); low — нижняя граница Уилсона (wilson_interval)
    # TODO: n < min_samples -> ShadowVerdict(False, SHADOW_TOO_FEW, ...)
    # TODO: low > limit -> отказ SHADOW_OVER_LIMIT (нарушение доказано), иначе принять с SHADOW_OK
    ...


@dataclass(frozen=True)
class TraceMetrics:
    reversals: int
    tail_range: float
    settled_index: Optional[int]
    max_swing: float


def trace_metrics(
    thetas: Sequence[float],
    *,
    min_move: float = 0.02,
    tail_fraction: float = 0.5,
    settle_band: float = 0.03,
    min_settled: int = 10,
) -> TraceMetrics:
    # TODO: пустая последовательность -> TraceMetrics(0, 0.0, None, 0.0)
    # TODO: reversals — число смен направления среди ЗНАЧИМЫХ движений: движение считается от последней опорной точки,
    #       меньше min_move игнорируем; опорная точка сдвигается только при значимом движении
    # TODO: tail_range = max - min по последней доле tail_fraction значений (начало хвоста = int(len * (1 - tail_fraction)))
    # TODO: settled_index — наименьший i <= len - min_settled, для которого max - min значений [i:] не больше 2 * settle_band; иначе None
    # TODO: max_swing = max - min по всей последовательности
    ...


# --- Упражнение 2: canary, контроллер, трасса ----------------------------------------------------------------------

@dataclass(frozen=True)
class CanaryConfig:
    stages: tuple[float, ...] = (0.2, 0.5, 1.0)
    min_samples: int = 120
    min_dwell_s: float = 3600.0
    max_dwell_s: float = 6 * 3600.0
    tolerance: float = 0.05        # допустимое ухудшение доли провалов канарейки относительно базы
    z_rollback: float = 2.33

    def __post_init__(self) -> None:
        s = self.stages
        if len(s) < 2 or s[-1] != 1.0 or any(not 0.0 < x <= 1.0 for x in s) or any(b <= a for a, b in zip(s, s[1:])):
            raise ValueError("stages: возрастающие доли из (0, 1], последняя равна 1.0")
        if self.min_samples < 2 or not 0 <= self.min_dwell_s <= self.max_dwell_s:
            raise ValueError("min_samples >= 2 и 0 <= min_dwell_s <= max_dwell_s")


@dataclass(frozen=True)
class CanaryDecision:
    action: str
    reason: str
    stage_index: int
    share: float
    delta: Optional[float] = None
    low: Optional[float] = None


class CanaryRollout:
    """Ступенчатая выкатка нового порога. Здесь минимальная версия; в production её роль играет RolloutController курса 10."""

    def __init__(self, config: CanaryConfig = CanaryConfig(), *, baseline: str = "stable", canary: str = "canary") -> None:
        if baseline == canary:
            raise ValueError("имена версий должны различаться")
        self.config = config
        self.baseline = baseline
        self.canary = canary
        self.phase = PHASE_PENDING
        self.stage_index = 0
        self._stage_started = 0.0
        self._counts = self._fresh()

    @staticmethod
    def _fresh() -> dict[str, list[float]]:
        return {"canary": [0, 0.0], "baseline": [0, 0.0]}

    @property
    def share(self) -> float:
        if self.phase == PHASE_RUNNING:
            return self.config.stages[self.stage_index]
        if self.phase == PHASE_COMPLETED:
            return 1.0
        return 0.0

    def start(self, now: float) -> None:
        # TODO: фаза не PENDING -> RuntimeError; фаза RUNNING, ступень 0, начало ступени = now, счётчики обнулить
        ...

    def record(self, version: str, *, served_at: float, n: int, bad: float) -> bool:
        # TODO: не RUNNING или served_at <= начала ступени -> False
        # TODO: версия canary / baseline -> накопить n и bad в своём счётчике; иная -> ValueError; вернуть True
        ...

    def step(self, now: float) -> CanaryDecision:
        # TODO: фаза не RUNNING -> RuntimeError
        # TODO: enough = в обеих версиях n >= config.min_samples; delta = доля канарейки - доля базы (если есть данные в обеих)
        # TODO: enough и diff_lower_bound(..., z_rollback) > tolerance -> фаза ROLLED_BACK, CanaryDecision(CANARY_ROLLBACK, CANARY_REGRESSION, stage, 0.0, delta, low) — даже до min_dwell_s
        # TODO: elapsed < min_dwell_s -> WAIT / CANARY_MIN_DWELL (share — доля текущей ступени)
        # TODO: not enough: elapsed >= max_dwell_s -> ROLLBACK / CANARY_STALLED (фаза ROLLED_BACK, share 0.0), иначе WAIT / CANARY_NO_DATA
        # TODO: иначе PROMOTE / CANARY_HEALTHY с номером и долей пройденной ступени. Следующая ступень равна 1.0 -> фаза COMPLETED;
        #       иначе stage_index += 1, начало ступени = now, счётчики обнулить
        ...


@dataclass(frozen=True)
class LoopEvent:
    at: float
    kind: str
    old_theta: float
    new_theta: float
    reason: str = ""


class LoopController(Protocol):
    def assignments(self) -> tuple[Assignment, ...]: ...
    def observe(self, m: Measurement) -> None: ...
    def step(self, now: float, probe: ShadowProbe) -> list[LoopEvent]: ...


class NaiveController:
    """Как в истории урока: каждый тик пересчитываем порог по самой свежей оценке (готов, не задание)."""

    def __init__(self, theta: float, *, target: float = 0.10, g_est: float = 0.0525,
                 theta_min: float = 0.05, theta_max: float = 0.90) -> None:
        self.theta = theta
        self.target = target
        self.g_est = g_est
        self.theta_min = theta_min
        self.theta_max = theta_max
        self._fresh: Optional[Measurement] = None

    def assignments(self) -> tuple[Assignment, ...]:
        return (Assignment("stable", self.theta, 1.0),)

    def observe(self, m: Measurement) -> None:
        if self._fresh is None or m.available_at >= self._fresh.available_at:
            self._fresh = m

    def step(self, now: float, probe: ShadowProbe) -> list[LoopEvent]:
        m, self._fresh = self._fresh, None
        if m is None or m.n <= 0:
            return []
        new = self.theta + (self.target - m.bad / m.n) / self.g_est
        new = round(min(self.theta_max, max(self.theta_min, new)), 4)
        old, self.theta = self.theta, new
        return [LoopEvent(now, EVENT_NAIVE_UPDATE, old, new)] if new != old else []


class SafeController:
    """Контроллер с окном наблюдения, гистерезисом, ограничением шага, shadow-проверкой и canary."""

    STABLE = "stable"
    CANARY = "canary"

    def __init__(self, theta: float, *, config: ControlConfig = ControlConfig(),
                 canary_config: CanaryConfig = CanaryConfig()) -> None:
        self.cfg = config
        self.canary_config = canary_config
        self.theta = theta
        self.anchor = theta
        self.window = ObservationWindow(config.window_s)
        self.rollout: Optional[CanaryRollout] = None
        self.candidate: Optional[float] = None
        self.pending: Optional[StepPlan] = None
        self.cooldown_until = -math.inf
        self.events: list[LoopEvent] = []

    def assignments(self) -> tuple[Assignment, ...]:
        # TODO: идёт canary (rollout запущен и есть кандидат) -> две версии: STABLE с долей 1 - share и порогом self.theta,
        #       CANARY с долей share (rollout.share) и порогом self.candidate; доли округлить до 6 знаков
        # TODO: иначе одна версия STABLE с порогом self.theta и долей 1.0
        ...

    def observe(self, m: Measurement) -> None:
        # TODO: canary идёт -> передать измерение в rollout.record(m.version, served_at=..., n=..., bad=...)
        # TODO: иначе измерения версии STABLE добавить в окно наблюдения; остальное игнорировать
        ...

    def approve(self, by: str, now: float) -> bool:
        # TODO: нет ожидающего предложения (pending) -> False
        # TODO: якорь одобрения становится порогом предложения, pending сбрасывается
        # TODO: записать LoopEvent(now, EVENT_APPROVED, старый_якорь, новый_якорь, by) в self.events; вернуть True. Порог НЕ меняется: изменение применит следующий step()
        ...

    def reject(self, by: str, now: float) -> bool:
        # TODO: нет pending -> False
        # TODO: записать LoopEvent(now, EVENT_REJECTED, self.theta, порог_предложения, by) в self.events, сбросить pending,
        #       установить cooldown_until = now + cfg.cooldown_s и перезапустить окно; вернуть True
        ...

    def _emit(self, out: list[LoopEvent], ev: LoopEvent) -> None:
        out.append(ev)
        self.events.append(ev)

    def step(self, now: float, probe: ShadowProbe) -> list[LoopEvent]:
        # TODO: 1) canary идёт: rollout.step(now). PROMOTE и фаза COMPLETED -> self.theta = кандидат, событие EVENT_CANARY_COMPLETED,
        #       сбросить rollout и candidate, перезапустить окно. ROLLBACK -> событие EVENT_CANARY_ROLLED_BACK (причина — d.reason),
        #       сбросить rollout и candidate, cooldown_until = now + cfg.cooldown_s, перезапустить окно. Вернуть список событий этого вызова
        # TODO: 2) есть pending или now < cooldown_until -> []
        # TODO: 3) plan = plan_step(self.theta, окно.estimate(), self.cfg); не изменение -> []
        # TODO: 4) classify_change(KNOB_ROUTING_THRESHOLD, self.anchor, plan.theta) не AUTO -> pending = plan, событие EVENT_APPROVAL_NEEDED
        #       (причина — результат классификации), порог не меняется
        # TODO: 5) LOWER: применить сразу (без shadow и canary), событие EVENT_LOWERED, перезапустить окно
        # TODO: 6) RAISE: shadow_check(probe.run(plan.theta, now, cfg.shadow_n), limit=cfg.limit, min_samples=cfg.shadow_min_samples, z=cfg.z_shadow);
        #       отказ -> EVENT_SHADOW_REJECTED (причина — verdict.reason), cooldown, перезапустить окно;
        #       иначе создать CanaryRollout(self.canary_config, baseline=STABLE, canary=CANARY), start(now), candidate = plan.theta, событие EVENT_CANARY_STARTED
        # TODO: каждое событие добавляйте и в возвращаемый список, и в self.events (удобно через self._emit)
        ...


@dataclass(frozen=True)
class TickPoint:
    time_s: float
    theta: float             # эффективный порог: доли версий, взвешенные по трафику
    fail_true: float         # истинная доля провалов (не видна контроллеру)
    cost_rub: float          # средняя LLM-стоимость запроса
    events: tuple[LoopEvent, ...] = ()


@dataclass
class LoopTrace:
    points: list[TickPoint] = field(default_factory=list)

    def thetas(self) -> list[float]:
        return [p.theta for p in self.points]

    def changes(self) -> int:
        return sum(len(p.events) for p in self.points)

    def mean_cost_rub(self, start: int = 0) -> float:
        pts = self.points[start:]
        return sum(p.cost_rub for p in pts) / len(pts) if pts else 0.0

    def slo_breach_share(self, slo: float, start: int = 0) -> float:
        pts = self.points[start:]
        return sum(1 for p in pts if p.fail_true > slo) / len(pts) if pts else 0.0

    def events(self, kind: Optional[str] = None) -> list[LoopEvent]:
        out = [e for p in self.points for e in p.events]
        return [e for e in out if kind is None or e.kind == kind]


def simulate(controller: LoopController, plant: RoutingPlant, *, ticks: int,
             clock: Optional[ManualClock] = None) -> LoopTrace:
    clock = clock or ManualClock()
    inbox: list[Measurement] = []
    trace = LoopTrace()
    for _ in range(ticks):
        clock.advance(plant.params.tick_s)
        now = clock()
        assigns = controller.assignments()
        inbox.extend(plant.serve(now, assigns))
        ready = sorted((m for m in inbox if m.available_at <= now), key=lambda m: (m.available_at, m.version))
        inbox = [m for m in inbox if m.available_at > now]
        for m in ready:
            controller.observe(m)
        events = controller.step(now, plant)
        theta = sum(a.share * a.theta for a in assigns)
        fail = sum(a.share * plant.fail_rate(a.theta, now) for a in assigns)
        cost = sum(a.share * plant.cost_rub(a.theta) for a in assigns)
        trace.points.append(TickPoint(now, theta, fail, cost, tuple(events)))
    return trace


@dataclass(frozen=True)
class SweepPoint:
    threshold: float
    small_share: float
    accuracy: float
    llm_cost_rub: float


def sweep_testkit_routing(thresholds: Sequence[float] = (0.2, 0.45, 0.8), *, n: int = 2000, seed: int = 1) -> list[SweepPoint]:
    """Прогон стенда testkit по порогам: чем калибровались PlantParams (готов, не задание)."""
    from app.production.testkit import COST_LLM, MODEL_LOCAL_SMALL, SimSystem, SystemConfig, summarize, traffic

    reqs = traffic(n, seed=seed, rps=5.0)
    points = []
    for th in thresholds:
        outs = SimSystem(SystemConfig().with_(routing_threshold=th), record_traces=False).run(reqs)
        s = summarize(outs)
        share = sum(1 for o in outs if o.model == MODEL_LOCAL_SMALL) / len(outs)
        points.append(SweepPoint(th, share, s.accuracy, s.cost_by_component[COST_LLM]))
    return points
