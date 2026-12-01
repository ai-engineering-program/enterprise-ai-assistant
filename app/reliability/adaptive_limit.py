from __future__ import annotations

import heapq
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from app.reliability.admission import EVENT_COMPLETED, AdmissionController, AdmissionEvent, ConcurrencyLimit
from app.reliability.vtime import ClockFn, ManualClock

__all__ = [
    "CLASS_VIP",
    "CLASS_INTERACTIVE",
    "CLASS_BACKGROUND",
    "CLASSES",
    "REASON_OK",
    "REASON_STARVATION_GUARD",
    "REASON_RESERVED",
    "REASON_OVER_LIMIT",
    "REASON_TOO_COSTLY",
    "SHED_REASONS",
    "ewma",
    "AimdConfig",
    "AimdSnapshot",
    "AimdLimiter",
    "gradient_step",
    "ShedConfig",
    "ShedDecision",
    "ShedStats",
    "decide_shed",
    "LoadShedder",
    "Phase",
    "TrafficClass",
    "Scenario",
    "SimRequest",
    "RequestRecord",
    "SimResult",
    "GatePolicy",
    "StaticPolicy",
    "AdaptivePolicy",
    "static_policy",
    "adaptive_policy",
    "provider_speedup_slowdown",
    "SIM_AIMD_CONFIG",
    "SIM_SHED_CONFIG",
    "arrivals",
    "run_simulation",
    "percentile",
    "ClassReport",
    "PhaseReport",
    "SimReport",
    "summarize_class",
    "build_report",
]

# --- классы запросов ------------------------------------------------------

CLASS_VIP = "vip"                    # интерактивный запрос VIP-клиента
CLASS_INTERACTIVE = "interactive"    # обычный интерактивный запрос
CLASS_BACKGROUND = "background"      # фоновая и пакетная работа
CLASSES = (CLASS_VIP, CLASS_INTERACTIVE, CLASS_BACKGROUND)  # от высшего приоритета к низшему

REASON_OK = "ok"
REASON_STARVATION_GUARD = "starvation_guard"   # допущен защитой от голодания
REASON_RESERVED = "reserved"                   # влезает в лимит, но место зарезервировано для высших классов
REASON_OVER_LIMIT = "over_limit"               # не влезает в лимит целиком
REASON_TOO_COSTLY = "too_costly"               # запрос дороже ёмкости своего класса даже при пустой системе
SHED_REASONS = (REASON_RESERVED, REASON_OVER_LIMIT, REASON_TOO_COSTLY)

_EPS = 1e-9


def _check_finite(**values: float) -> None:
    for name, value in values.items():
        if math.isnan(value) or math.isinf(value):
            raise ValueError(f"{name} должен быть конечным числом, получено {value}")


def ewma(previous: float | None, value: float, alpha: float) -> float:
    # TODO: alpha вне (0, 1] или value не конечное число -> ValueError
    # TODO: previous is None -> первое наблюдение, вернуть value
    # TODO: иначе alpha * value + (1 - alpha) * previous
    ...


# --- AIMD -----------------------------------------------------------------


@dataclass(frozen=True)
class AimdConfig:
    initial: int = 10
    minimum: int = 1
    maximum: int = 200
    increase: float = 1.0            # прибавка за «окно» из limit успешных ответов (по increase / limit за ответ)
    decrease_factor: float = 0.7     # множитель при перегрузке
    latency_target_s: float | None = None   # допустимая сглаженная задержка; None — ориентироваться только на ошибки
    alpha: float = 0.2               # вес нового наблюдения в EWMA задержки
    cooldown_s: float = 1.0          # не чаще одного снижения за cooldown_s
    use_threshold: float = 0.5       # растим лимит, только если занято не меньше этой доли лимита

    def __post_init__(self) -> None:
        if self.minimum < 1 or self.maximum < self.minimum or not (self.minimum <= self.initial <= self.maximum):
            raise ValueError("нужно 1 <= minimum <= initial <= maximum")
        if self.increase <= 0 or not (0 < self.decrease_factor < 1) or not (0 < self.alpha <= 1):
            raise ValueError("increase > 0, 0 < decrease_factor < 1, 0 < alpha <= 1")
        if self.cooldown_s < 0 or not (0 <= self.use_threshold <= 1):
            raise ValueError("cooldown_s >= 0, 0 <= use_threshold <= 1")
        if self.latency_target_s is not None and self.latency_target_s <= 0:
            raise ValueError("latency_target_s должен быть положительным")


@dataclass(frozen=True)
class AimdSnapshot:
    limit: int
    limit_exact: float
    smoothed_latency_s: float | None
    samples: int
    increases: int
    decreases: int
    last_decrease_at: float | None


class AimdLimiter:
    def __init__(self, config: AimdConfig | None = None, *, limit: ConcurrencyLimit | None = None) -> None:
        self.config = config or AimdConfig()
        self._target = limit if limit is not None else ConcurrencyLimit(
            self.config.initial, minimum=self.config.minimum, maximum=self.config.maximum
        )
        self._limit = float(self.config.initial)
        self._ewma: float | None = None
        self._samples = 0
        self._increases = 0
        self._decreases = 0
        self._last_decrease_at: float | None = None
        self._publish()

    @property
    def target(self) -> ConcurrencyLimit:
        return self._target

    @property
    def limit(self) -> int:
        return self._published()

    @property
    def smoothed_latency_s(self) -> float | None:
        return self._ewma

    def _published(self) -> int:
        value = int(math.floor(self._limit + _EPS))
        return max(self.config.minimum, min(self.config.maximum, value))

    def _publish(self) -> None:
        self._target.limit = self._published()

    def snapshot(self) -> AimdSnapshot:
        return AimdSnapshot(
            self._published(), self._limit, self._ewma, self._samples, self._increases, self._decreases,
            self._last_decrease_at,
        )

    def attach(self, controller: AdmissionController) -> None:
        controller.add_listener(self.on_admission_event)

    def on_admission_event(self, event: AdmissionEvent) -> None:
        if event.kind == EVENT_COMPLETED:
            self.observe(event.duration_s, event.ok, in_flight=event.in_flight + 1, now=event.at)

    def observe(
        self, latency_s: float, ok: bool = True, *, in_flight: float | None = None, now: float | None = None
    ) -> int:
        # TODO: latency_s < 0, NaN или бесконечность -> ValueError (состояние не менять)
        # TODO: увеличить счётчик наблюдений; если ok — обновить сглаженную задержку: self._ewma = ewma(self._ewma, latency_s,
        #       cfg.alpha). Неуспешные наблюдения в EWMA не входят: время оборванного вызова — это таймаут, а не скорость
        # TODO: перегрузка = (not ok) или (cfg.latency_target_s задан, self._ewma не None и self._ewma > cfg.latency_target_s)
        # TODO: при перегрузке: если now is None или снижений ещё не было или now - self._last_decrease_at >= cfg.cooldown_s:
        #       self._limit = max(cfg.minimum, self._limit * cfg.decrease_factor); запомнить now, увеличить счётчик снижений.
        #       Внутри cooldown лимит не меняется совсем (и не растёт тоже)
        # TODO: без перегрузки: растим, только если in_flight is None или in_flight >= cfg.use_threshold * self._limit:
        #       self._limit = min(cfg.maximum, self._limit + cfg.increase / self._limit); увеличить счётчик повышений.
        #       Если лимит почти не используется, расти нечему: растить «в пустоту» — значит потерять запас осторожности
        # TODO: опубликовать целое значение (self._publish()) и вернуть self.limit
        ...


def gradient_step(
    limit: float,
    short_latency_s: float,
    baseline_latency_s: float,
    *,
    tolerance: float = 1.5,
    headroom: float | None = None,
    smoothing: float = 0.2,
    minimum: float = 1.0,
    maximum: float = 1000.0,
) -> float:
    # TODO: limit <= 0, short_latency_s <= 0, baseline_latency_s <= 0, tolerance < 1, headroom < 0, smoothing вне (0, 1],
    #       minimum < 1 или maximum < minimum, нечисла -> ValueError
    # TODO: gradient = min(1.0, max(0.5, tolerance * baseline / short)); запас headroom по умолчанию sqrt(limit)
    # TODO: raw = limit * gradient + headroom; new = (1 - smoothing) * limit + smoothing * raw
    # TODO: вернуть new, зажатое в [minimum, maximum]
    ...


# --- load shedder ---------------------------------------------------------


@dataclass(frozen=True)
class ShedConfig:
    # доля лимита, до которой класс ещё допускается; остаток (1 - доля) резервируется для высших классов
    thresholds: dict[str, float] = field(
        default_factory=lambda: {CLASS_VIP: 1.0, CLASS_INTERACTIVE: 0.85, CLASS_BACKGROUND: 0.6}
    )
    starvation_after_s: float | None = 10.0   # класс без допуска дольше этого срока получает доступ ко всему лимиту

    def __post_init__(self) -> None:
        if set(self.thresholds) != set(CLASSES):
            raise ValueError(f"пороги нужны ровно для классов {CLASSES}")
        values = [self.thresholds[c] for c in CLASSES]
        if any(not (0 < v <= 1) for v in values):
            raise ValueError("порог класса должен быть в (0, 1]")
        if any(values[i] < values[i + 1] for i in range(len(values) - 1)):
            raise ValueError("порог высшего класса не может быть меньше порога низшего")
        if self.starvation_after_s is not None and self.starvation_after_s <= 0:
            raise ValueError("starvation_after_s должен быть положительным")


@dataclass(frozen=True)
class ShedDecision:
    admitted: bool
    cls: str
    cost: float
    reason: str
    in_flight_cost: float     # занято до этого решения
    capacity: float           # сколько единиц стоимости доступно классу при этом решении


@dataclass(frozen=True)
class ShedStats:
    admitted: dict[str, int]
    shed: dict[str, dict[str, int]]
    in_flight_cost: float
    limit: int

    def shed_total(self, cls: str) -> int:
        return sum(self.shed[cls].values())

    def shed_share(self, cls: str) -> float:
        total = self.admitted[cls] + self.shed_total(cls)
        return self.shed_total(cls) / total if total else 0.0


def decide_shed(
    cls: str,
    cost: float,
    *,
    in_flight_cost: float,
    limit: float,
    config: ShedConfig,
    starved: bool = False,
) -> ShedDecision:
    # TODO: cls не из CLASSES, cost <= 0, in_flight_cost < 0, limit < 1 или нечисла -> ValueError
    # TODO: threshold = config.thresholds[cls]; capacity = limit, если starved, иначе threshold * limit
    # TODO: in_flight_cost + cost <= capacity (+1e-9) -> допущен; причина REASON_STARVATION_GUARD, если starved и запрос
    #       не влез бы в threshold * limit, иначе REASON_OK
    # TODO: иначе отказ с причиной: cost > capacity -> REASON_TOO_COSTLY (не влезет даже в пустую систему);
    #       in_flight_cost + cost > limit -> REASON_OVER_LIMIT (нет места вообще);
    #       иначе REASON_RESERVED (место есть, но оно оставлено высшим классам)
    ...


class LoadShedder:
    def __init__(
        self, limit: ConcurrencyLimit | int, config: ShedConfig | None = None, *, clock: ClockFn = time.monotonic
    ) -> None:
        self._limit = limit if isinstance(limit, ConcurrencyLimit) else ConcurrencyLimit(limit)
        self.config = config or ShedConfig()
        self._clock = clock
        self._in_flight_cost = 0.0
        start = clock()
        self._last_admit = {c: start for c in CLASSES}
        self._admitted = {c: 0 for c in CLASSES}
        self._shed = {c: {r: 0 for r in SHED_REASONS} for c in CLASSES}

    @property
    def limit(self) -> int:
        return self._limit.limit

    @property
    def limit_object(self) -> ConcurrencyLimit:
        return self._limit

    @property
    def in_flight_cost(self) -> float:
        return self._in_flight_cost

    def class_capacity(self, cls: str) -> float:
        return self.config.thresholds[cls] * self._limit.limit

    def is_starved(self, cls: str) -> bool:
        after = self.config.starvation_after_s
        if after is None or self.config.thresholds[cls] >= 1.0:
            return False
        return self._clock() - self._last_admit[cls] >= after

    def stats(self) -> ShedStats:
        return ShedStats(
            dict(self._admitted),
            {c: dict(r) for c, r in self._shed.items()},
            self._in_flight_cost,
            self._limit.limit,
        )

    def admit(self, cls: str, cost: float = 1.0) -> ShedDecision:
        # TODO: cls не из CLASSES -> ValueError (is_starved для неизвестного класса упал бы с KeyError)
        # TODO: starved = self.is_starved(cls)
        # TODO: decision = decide_shed(cls, cost, in_flight_cost=..., limit=self.limit, config=self.config, starved=starved)
        # TODO: допущен -> занять стоимость (self._in_flight_cost += cost), запомнить время допуска self._last_admit[cls],
        #       увеличить self._admitted[cls]; отказ -> увеличить self._shed[cls][decision.reason]
        # TODO: вернуть decision
        ...

    def release(self, cls: str, cost: float = 1.0) -> None:
        # TODO: cls не из CLASSES или cost <= 0 -> ValueError; cost больше занятого (с допуском 1e-9) -> ValueError
        #       (освобождение без допуска — ошибка вызывающего кода)
        # TODO: self._in_flight_cost = max(0.0, self._in_flight_cost - cost)
        ...


# --- симуляция (готовая часть) -----------------------------------------------


@dataclass(frozen=True)
class Phase:
    name: str
    start_s: float
    end_s: float
    base_latency_s: float   # время запроса стоимости 1 на ненагруженном провайдере
    knee: float             # нагрузка в единицах стоимости, после которой задержка растёт пропорционально


@dataclass(frozen=True)
class TrafficClass:
    cls: str
    rate_rps: float
    cost: float = 1.0
    heavy_every: int = 0     # каждый N-й запрос класса тяжёлый (0 — все обычные)
    heavy_cost: float = 1.0
    offset_s: float = 0.0


@dataclass(frozen=True)
class Scenario:
    phases: tuple[Phase, ...]
    traffic: tuple[TrafficClass, ...]
    timeout_s: float = 15.0

    @property
    def horizon_s(self) -> float:
        return self.phases[-1].end_s

    def phase_index(self, t: float) -> int:
        for i, phase in enumerate(self.phases):
            if phase.start_s <= t < phase.end_s:
                return i
        return len(self.phases) - 1


@dataclass(frozen=True)
class SimRequest:
    id: int
    cls: str
    cost: float
    arrival_s: float
    phase: int


@dataclass
class RequestRecord:
    id: int
    cls: str
    cost: float
    arrival_s: float
    phase: int
    admitted: bool = False
    reason: str = ""
    latency_s: float | None = None
    ok: bool | None = None


@dataclass(frozen=True)
class SimResult:
    scenario: Scenario
    records: list[RequestRecord]
    limit_trace: list[tuple[float, int]]


class GatePolicy(Protocol):
    @property
    def limit(self) -> int: ...

    def admit(self, cls: str, cost: float) -> tuple[bool, str]: ...

    def complete(self, cls: str, cost: float, latency_s: float, ok: bool) -> None: ...


class StaticPolicy:
    """Статический лимит без приоритетов: кто пришёл раньше, тот и занял место."""

    def __init__(self, limit: int) -> None:
        self._limit = limit
        self._in_flight_cost = 0.0

    @property
    def limit(self) -> int:
        return self._limit

    def admit(self, cls: str, cost: float) -> tuple[bool, str]:
        if self._in_flight_cost + cost <= self._limit + _EPS:
            self._in_flight_cost += cost
            return True, REASON_OK
        return False, REASON_OVER_LIMIT

    def complete(self, cls: str, cost: float, latency_s: float, ok: bool) -> None:
        self._in_flight_cost = max(0.0, self._in_flight_cost - cost)


class AdaptivePolicy:
    """AIMD-лимит управляет ёмкостью, load shedder распределяет её по классам."""

    def __init__(self, clock: ClockFn, aimd: AimdConfig, shed: ShedConfig) -> None:
        self._clock = clock
        self.aimd = AimdLimiter(aimd)
        self.shedder = LoadShedder(self.aimd.target, shed, clock=clock)
        self._saturated = False

    @property
    def limit(self) -> int:
        return self.aimd.limit

    def admit(self, cls: str, cost: float) -> tuple[bool, str]:
        decision = self.shedder.admit(cls, cost)
        if not decision.admitted and decision.reason != REASON_TOO_COSTLY:
            self._saturated = True   # спрос упёрся в лимит: растить его имеет смысл
        return decision.admitted, decision.reason

    def complete(self, cls: str, cost: float, latency_s: float, ok: bool) -> None:
        busy = self.shedder.in_flight_cost
        if self._saturated:
            # резерв делает занятость ниже лимита, хотя отказы идут: считаем лимит занятым целиком
            busy = max(busy, float(self.limit))
            self._saturated = False
        self.shedder.release(cls, cost)
        # задержка нормируется на стоимость: тяжёлый запрос медленнее по природе, а не из-за перегрузки
        self.aimd.observe(latency_s / cost, ok, in_flight=busy, now=self._clock())


def static_policy(limit: int) -> Callable[[ManualClock], GatePolicy]:
    return lambda clock: StaticPolicy(limit)


def adaptive_policy(aimd: AimdConfig, shed: ShedConfig) -> Callable[[ManualClock], GatePolicy]:
    return lambda clock: AdaptivePolicy(clock, aimd, shed)


SIM_AIMD_CONFIG = AimdConfig(
    initial=40, minimum=4, maximum=70, increase=3.0, decrease_factor=0.7,
    latency_target_s=7.0, alpha=0.2, cooldown_s=6.0, use_threshold=0.7,
)
SIM_SHED_CONFIG = ShedConfig()


def provider_speedup_slowdown() -> Scenario:
    """Утро: провайдер быстрый; день: обычный; вечер: медленный (в 3 раза медленнее утра, ёмкость ниже)."""
    return Scenario(
        phases=(
            Phase("утро: быстро", 0.0, 100.0, base_latency_s=2.0, knee=80.0),
            Phase("день: обычно", 100.0, 200.0, base_latency_s=4.0, knee=60.0),
            Phase("вечер: медленно", 200.0, 320.0, base_latency_s=6.0, knee=30.0),
        ),
        traffic=(
            TrafficClass(CLASS_VIP, 1.5, offset_s=0.10),
            TrafficClass(CLASS_INTERACTIVE, 2.5, offset_s=0.05),
            TrafficClass(CLASS_BACKGROUND, 14.0, cost=1.0, heavy_every=4, heavy_cost=3.0),
        ),
        timeout_s=15.0,
    )


def arrivals(scenario: Scenario) -> list[SimRequest]:
    raw: list[tuple[float, int, int, str, float]] = []
    for traffic in scenario.traffic:
        k = 0
        while True:
            t = traffic.offset_s + k / traffic.rate_rps
            if t >= scenario.horizon_s:
                break
            heavy = traffic.heavy_every > 0 and (k + 1) % traffic.heavy_every == 0
            raw.append((t, CLASSES.index(traffic.cls), k, traffic.cls, traffic.heavy_cost if heavy else traffic.cost))
            k += 1
    raw.sort(key=lambda item: item[:3])
    return [
        SimRequest(i, cls, cost, t, scenario.phase_index(t)) for i, (t, _rank, _k, cls, cost) in enumerate(raw)
    ]


def run_simulation(
    scenario: Scenario, make_policy: Callable[[ManualClock], GatePolicy], *, trace_every_s: float = 5.0
) -> SimResult:
    clock = ManualClock()
    policy = make_policy(clock)
    records: list[RequestRecord] = []
    pending: list[tuple[float, int]] = []   # (момент завершения, индекс записи)
    load = 0.0
    trace: list[tuple[float, int]] = []
    next_trace = 0.0

    def finish_until(t: float) -> None:
        nonlocal load
        while pending and pending[0][0] <= t:
            finish_s, index = heapq.heappop(pending)
            clock.set(max(clock(), finish_s))
            record = records[index]
            load = max(0.0, load - record.cost)
            policy.complete(record.cls, record.cost, record.latency_s or 0.0, bool(record.ok))

    for request in arrivals(scenario):
        finish_until(request.arrival_s)
        while next_trace <= request.arrival_s:
            trace.append((next_trace, policy.limit))
            next_trace += trace_every_s
        clock.set(max(clock(), request.arrival_s))
        record = RequestRecord(request.id, request.cls, request.cost, request.arrival_s, request.phase)
        records.append(record)
        admitted, reason = policy.admit(request.cls, request.cost)
        record.admitted, record.reason = admitted, reason
        if not admitted:
            continue
        phase = scenario.phases[request.phase]
        load += request.cost
        duration = phase.base_latency_s * request.cost * max(1.0, load / phase.knee)
        record.ok = duration <= scenario.timeout_s
        record.latency_s = duration if record.ok else scenario.timeout_s
        heapq.heappush(pending, (request.arrival_s + record.latency_s, len(records) - 1))
    finish_until(math.inf)
    return SimResult(scenario, records, trace)


# --- отчёт ----------------------------------------------------------------


def percentile(values: Sequence[float], q: float) -> float | None:
    """Перцентиль по методу ближайшего ранга; None для пустой выборки."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100.0 * len(ordered) - 1e-12))
    return ordered[min(rank, len(ordered)) - 1]


@dataclass(frozen=True)
class ClassReport:
    cls: str
    offered: int
    admitted: int
    shed: int
    ok: int
    failed: int
    shed_share: float
    throughput_rps: float
    latency_p50_s: float | None
    latency_p95_s: float | None
    shed_by_reason: dict[str, int]


@dataclass(frozen=True)
class PhaseReport:
    name: str
    start_s: float
    end_s: float
    classes: dict[str, ClassReport]


@dataclass(frozen=True)
class SimReport:
    overall: dict[str, ClassReport]
    phases: tuple[PhaseReport, ...]
    limit_trace: tuple[tuple[float, int], ...] = ()

    def format(self) -> str:
        lines = []

        def block(title: str, classes: dict[str, ClassReport]) -> None:
            lines.append(title)
            for cls in CLASSES:
                r = classes[cls]
                p95 = "-" if r.latency_p95_s is None else f"{r.latency_p95_s:.1f}"
                lines.append(
                    f"  {cls:<12} предложено {r.offered:>5}  отказ {r.shed_share:>5.0%}  "
                    f"успешно {r.throughput_rps:>5.2f} запр./с  p95 {p95} с"
                )

        block("всего", self.overall)
        for phase in self.phases:
            block(f"{phase.name} ({phase.start_s:.0f}-{phase.end_s:.0f} с)", phase.classes)
        return "\n".join(lines)


def summarize_class(records: Sequence[RequestRecord], cls: str, duration_s: float) -> ClassReport:
    # TODO: duration_s <= 0 -> ValueError; cls не из CLASSES -> ValueError
    # TODO: взять записи своего класса: offered — все, admitted — допущенные, shed = offered - admitted,
    #       ok — допущенные с ok is True, failed — допущенные с ok is False (таймаут или ошибка)
    # TODO: shed_share = shed / offered (0.0 при offered == 0); throughput_rps = ok / duration_s
    # TODO: latency_p50_s и latency_p95_s — percentile() от latency_s успешных запросов (None, если таких нет)
    # TODO: shed_by_reason — счётчик причин отказа среди недопущенных (только встретившиеся причины)
    ...


def build_report(result: SimResult) -> SimReport:
    # TODO: overall — summarize_class по всем записям для каждого класса из CLASSES; длительность = scenario.horizon_s
    # TODO: phases — для каждой фазы сценария записи с record.phase == индекс фазы; длительность = end_s - start_s
    # TODO: вернуть SimReport(overall, phases, tuple(result.limit_trace))
    ...
