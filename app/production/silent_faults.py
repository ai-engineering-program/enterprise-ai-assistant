from __future__ import annotations

import hashlib
import math
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterable, Mapping, Optional, Protocol, Sequence

from app.production.testkit import (
    FAULT_EMBEDDING_MISMATCH,
    FAULT_INDEX_STALE,
    FAULT_PROMPT_REGRESSION,
    FAULT_SOURCE_WEIGHT_DRIFT,
    INTERACTIVE_CLASSES,
    SILENT_FAULTS,
    SLICES,
    STATUS_OK_,
    TENANT_ANALYTICS,
    TENANTS,
    EvalCase,
    Fault,
    Outcome,
    SimRequest,
    SimSystem,
    SystemConfig,
    default_golden_set,
    production_ready,
    traffic,
)

__all__ = [
    "HOUR_S",
    "DAY_S",
    "EVENT_REQUEST",
    "EVENT_LABEL",
    "EVENT_FEEDBACK",
    "EVENT_CANARY",
    "EVENT_KINDS",
    "MECH_FAULT",
    "MECH_CONFIG",
    "KIND_EMBEDDING_CONFIG",
    "SILENT_KINDS",
    "NOT_MODELED_SILENT",
    "MITIGATION_ACTION_S",
    "SilentSpec",
    "SILENT_CATALOG",
    "silent_spec",
    "Injection",
    "build_injection",
    "DailyProfile",
    "IndexCatalog",
    "JudgePolicy",
    "FeedbackModel",
    "CanaryPolicy",
    "StreamConfig",
    "Observation",
    "Event",
    "Alert",
    "Detector",
    "OnlineEvalDetector",
    "ConfidenceAlertDetector",
    "IndexStalenessDetector",
    "SourceDriftDetector",
    "ImplicitSignalDetector",
    "CanaryDetector",
    "default_detectors",
    "select_canaries",
    "judge_events",
    "feedback_events",
    "canary_events",
    "build_events",
    "replay_events",
    "MitigationPlan",
    "Impact",
    "DetectorResult",
    "DetectionReport",
    "time_to_detect",
    "false_alarms",
    "time_to_mitigate",
    "lost_answers",
    "SilentFaultError",
    "observe",
    "run_silent_experiment",
    "Window",
    "Baseline",
    "MeanShiftDetector",
    "Scenario",
    "STANDARD_SCENARIOS",
    "run_scenarios",
    "SegmentedDetector",
    "BlindSpot",
    "find_blind_spots",
    "extended_detectors",
    "render_reports",
]

HOUR_S = 3600.0
DAY_S = 86400.0

EVENT_REQUEST = "request"
EVENT_LABEL = "label"
EVENT_FEEDBACK = "feedback"
EVENT_CANARY = "canary"
EVENT_KINDS = (EVENT_REQUEST, EVENT_LABEL, EVENT_FEEDBACK, EVENT_CANARY)

MECH_FAULT = "fault"      # отказ инжектируется в стенд как Fault
MECH_CONFIG = "config"    # отказ — ошибка конфигурации, видимая в SystemConfig

KIND_EMBEDDING_CONFIG = "embedding_config_mismatch"
SILENT_KINDS = (FAULT_INDEX_STALE, FAULT_EMBEDDING_MISMATCH, KIND_EMBEDDING_CONFIG,
                FAULT_SOURCE_WEIGHT_DRIFT, FAULT_PROMPT_REGRESSION)

# Тихие деградации из каталога урока, которые стенд не моделирует: их тоже нужно ловить, но проверить на стенде нельзя.
NOT_MODELED_SILENT = (
    "замена модели провайдером без смены имени",
    "сломанный парсер ingestion (часть документов пропала из индекса)",
    "дрейф входных данных (новые типы вопросов, формат документов)",
)

# Сколько уходит на устранение после того, как алерт получен (секунды): откат конфигурации быстрый, пересборка индекса — нет.
MITIGATION_ACTION_S = {
    FAULT_INDEX_STALE: 6 * HOUR_S,          # пересборка и переключение индекса
    FAULT_EMBEDDING_MISMATCH: 8 * HOUR_S,   # переиндексация той моделью, которой отвечаем
    KIND_EMBEDDING_CONFIG: 600.0,           # правка конфигурации и выкатка
    FAULT_SOURCE_WEIGHT_DRIFT: 900.0,       # откат весов источников
    FAULT_PROMPT_REGRESSION: 600.0,         # откат версии промпта
}


class SilentFaultError(ValueError):
    pass


# ================================================================================= каталог


@dataclass(frozen=True)
class SilentSpec:
    kind: str
    title: str
    mechanism: str
    footprint: tuple[str, ...]      # где остаётся след: labels, confidence, feedback, canary, index_version, top_source, config
    default_intensity: float = 1.0


SILENT_CATALOG: tuple[SilentSpec, ...] = (
    SilentSpec(FAULT_INDEX_STALE, "Индекс устарел: документы обновились, индекс нет", MECH_FAULT,
               ("labels", "confidence", "feedback", "canary", "index_version")),
    SilentSpec(FAULT_EMBEDDING_MISMATCH, "Индекс собран другой embedding-моделью", MECH_FAULT,
               ("labels", "confidence", "feedback", "canary")),
    SilentSpec(KIND_EMBEDDING_CONFIG, "embedding_model_query в конфигурации не совпадает с индексом", MECH_CONFIG,
               ("labels", "confidence", "feedback", "canary", "config")),
    SilentSpec(FAULT_SOURCE_WEIGHT_DRIFT, "Вес Slack поднят: шумный источник перевешивает Confluence", MECH_FAULT,
               ("labels", "confidence", "feedback", "canary", "top_source")),
    SilentSpec(FAULT_PROMPT_REGRESSION, "Регрессия промпта: формат валиден, ответы хуже", MECH_FAULT,
               ("labels", "confidence", "feedback", "canary")),
)


def silent_spec(kind: str) -> SilentSpec:
    for spec in SILENT_CATALOG:
        if spec.kind == kind:
            return spec
    raise SilentFaultError(f"unknown silent kind: {kind!r}")


@dataclass(frozen=True)
class Injection:
    kind: str
    faults: tuple[Fault, ...]
    config: SystemConfig            # конфигурация до start_s
    start_s: float
    tenant: Optional[str] = None
    freeze_index: bool = False      # индекс перестаёт обновляться с start_s (видно по версиям индекса в трейсах)
    broken_config: Optional[SystemConfig] = None   # конфигурация с start_s (None — не меняется)

    def config_at(self, t_s: float) -> SystemConfig:
        if self.broken_config is not None and t_s >= self.start_s:
            return self.broken_config
        return self.config


def build_injection(kind: str, *, start_s: float, config: Optional[SystemConfig] = None,
                    intensity: Optional[float] = None, tenant: Optional[str] = None) -> Injection:
    # TODO: собрать Injection для тихой деградации kind.
    #   - silent_spec(kind) даёт спецификацию (неизвестный kind -> SilentFaultError)
    #   - base = config или production_ready(); level = intensity или spec.default_intensity;
    #     level вне (0, 1] -> SilentFaultError; tenant не из TENANTS -> SilentFaultError
    #   - spec.mechanism == MECH_CONFIG (несовпадение embedding в конфигурации): конфигурация глобальна,
    #     с tenant -> SilentFaultError; broken = base.with_(embedding_model_query=base.embedding_model_index + "-next");
    #     вернуть Injection(kind, (), base, start_s, None, False, broken) — отказ включается с start_s сменой конфигурации
    #   - иначе: Fault(kind, start_s=start_s, intensity=level, tenant=tenant) и
    #     freeze_index=True только для FAULT_INDEX_STALE (индекс перестаёт обновляться)
    ...


# ================================================================================= поток


@dataclass(frozen=True)
class DailyProfile:
    """Суточный профиль: рабочие часы будних дней — пик, ночью и в выходные — малая доля. t=0 — понедельник 00:00."""

    peak_rps: float = 0.2
    night_share: float = 0.05
    weekend_share: float = 0.10
    start_hour: float = 9.0
    end_hour: float = 19.0

    def rate_at(self, t_s: float) -> float:
        day = int(t_s // DAY_S) % 7
        hour = (t_s % DAY_S) / HOUR_S
        if day >= 5:
            return self.peak_rps * self.weekend_share
        if self.start_hour <= hour < self.end_hour:
            return self.peak_rps
        return self.peak_rps * self.night_share


@dataclass(frozen=True)
class IndexCatalog:
    """Календарь пересборки индекса: версия idx-<n> публикуется каждые period_s в offset_s суток."""

    period_s: float = DAY_S
    offset_s: float = 3 * HOUR_S

    def version_number(self, t_s: float) -> int:
        return int(math.floor((t_s - self.offset_s) / self.period_s))

    def published_at(self, version: str) -> float:
        return int(version[len("idx-"):]) * self.period_s + self.offset_s

    def serving_version(self, t_s: float, *, frozen_at_s: Optional[float] = None) -> str:
        at = t_s if frozen_at_s is None else min(t_s, frozen_at_s)
        return f"idx-{self.version_number(at)}"

    def age_s(self, version: str, now_s: float) -> float:
        return now_s - self.published_at(version)


def _unit(seed: int, key: str) -> float:
    digest = hashlib.sha256(f"{seed}:{key}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2.0 ** 64


@dataclass(frozen=True)
class JudgePolicy:
    """Online eval: доля запросов, уходящих LLM-судье, и когда приходит вердикт."""

    sample_rate: float = 0.05
    delay_s: float = 1800.0
    batch_period_s: Optional[float] = None   # None — судья работает непрерывно; число — пакетный прогон раз в период
    batch_offset_s: float = 4 * HOUR_S
    error_rate: float = 0.05
    seed: int = 0

    def sampled(self, request_id: str) -> bool:
        return _unit(self.seed, "sample:" + request_id) < self.sample_rate

    def label_time(self, arrival_s: float) -> float:
        # TODO: момент, когда вердикт судьи становится известен детекторам.
        #   ready = arrival_s + delay_s. batch_period_s is None — судья непрерывный, вернуть ready.
        #   Иначе вердикты выдаются пакетом: ближайшая граница k * batch_period_s + batch_offset_s (k целое),
        #   которая не раньше ready (если ready ровно на границе — вернуть её же)
        ...

    def verdict(self, outcome: Outcome) -> bool:
        flipped = _unit(self.seed, "judge:" + outcome.request_id) < self.error_rate
        return outcome.correct != flipped


@dataclass(frozen=True)
class FeedbackModel:
    """Неявные сигналы: переформулировка/дизлайк чаще после неверного ответа, но и после верного бывает."""

    p_negative_wrong: float = 0.20
    p_negative_right: float = 0.03
    delay_s: float = 120.0
    seed: int = 1

    def negative(self, outcome: Outcome) -> bool:
        p = self.p_negative_right if outcome.correct else self.p_negative_wrong
        return _unit(self.seed, "fb:" + outcome.request_id) < p


@dataclass(frozen=True)
class CanaryPolicy:
    interval_s: float = 900.0
    size: int = 30


@dataclass(frozen=True)
class StreamConfig:
    duration_s: float = 5 * DAY_S
    warmup_s: float = 2 * DAY_S
    profile: DailyProfile = DailyProfile()
    traffic_seed: int = 3
    system_seed: int = 0
    judge: JudgePolicy = JudgePolicy()
    feedback: FeedbackModel = FeedbackModel()
    canary: CanaryPolicy = CanaryPolicy()
    catalog: IndexCatalog = IndexCatalog()
    canary_seed: int = 17


@dataclass(frozen=True)
class Observation:
    """Что видит наблюдаемость о запросе. Правильности ответа здесь нет — её знает только судья."""

    t_s: float
    request_id: str
    tenant: str
    request_class: str
    topic: str
    status: str
    confidence: float
    needs_review: bool
    top_source: Optional[str]
    index_version: str
    embedding_index: str
    embedding_query: str
    prompt_version: str
    cache_hit: bool


@dataclass(frozen=True)
class Event:
    """Событие потока. value: label — 1.0 если судья признал ответ верным; feedback — 1.0 негативный сигнал;
    canary — 1.0 если канарейка прошла. t_s — момент, когда событие стало известно детекторам."""

    t_s: float
    kind: str
    tenant: str = ""
    topic: str = ""
    request_id: str = ""
    value: float = 0.0
    source_s: float = 0.0
    obs: Optional[Observation] = None


@dataclass(frozen=True)
class Alert:
    detector: str
    at_s: float
    reason: str
    scope: str = "all"
    score: float = 0.0


class Detector(Protocol):
    name: str

    def feed(self, event: Event) -> Optional[Alert]: ...


def observe(outcome: Outcome, t_s: float, *, catalog: IndexCatalog, frozen_at_s: Optional[float],
            config: SystemConfig) -> Observation:
    return Observation(
        t_s=t_s, request_id=outcome.request_id, tenant=outcome.tenant, request_class=outcome.request_class,
        topic=outcome.topic, status=outcome.status, confidence=outcome.confidence,
        needs_review=outcome.needs_review, top_source=outcome.top_source,
        index_version=catalog.serving_version(t_s, frozen_at_s=frozen_at_s),
        embedding_index=config.embedding_model_index, embedding_query=config.embedding_model_query,
        prompt_version=config.prompt_version, cache_hit=outcome.cache_hit,
    )


# ================================================================================= детекторы


class Window:
    """Скользящее по времени окно чисел с суммами для среднего и дисперсии."""

    def __init__(self, span_s: float) -> None:
        self.span_s = span_s
        self._items: deque[tuple[float, float]] = deque()
        self.total = 0.0
        self.total_sq = 0.0

    def add(self, t_s: float, value: float) -> None:
        self._items.append((t_s, value))
        self.total += value
        self.total_sq += value * value

    def evict(self, now_s: float) -> None:
        while self._items and self._items[0][0] <= now_s - self.span_s:
            _, v = self._items.popleft()
            self.total -= v
            self.total_sq -= v * v

    @property
    def n(self) -> int:
        return len(self._items)

    @property
    def mean(self) -> float:
        return self.total / self.n if self.n else 0.0

    @property
    def variance(self) -> float:
        if self.n < 2:
            return 0.0
        m = self.mean
        return max(0.0, (self.total_sq - self.n * m * m) / (self.n - 1))


class Baseline:
    """Статистика «здорового» периода: накапливается, пока события приходят раньше warmup_s."""

    def __init__(self) -> None:
        self.n = 0
        self.total = 0.0
        self.total_sq = 0.0

    def add(self, value: float) -> None:
        self.n += 1
        self.total += value
        self.total_sq += value * value

    @property
    def mean(self) -> float:
        return self.total / self.n if self.n else 0.0

    @property
    def variance(self) -> float:
        if self.n < 2:
            return 0.0
        m = self.mean
        return max(0.0, (self.total_sq - self.n * m * m) / (self.n - 1))


class MeanShiftDetector:
    """Общая основа: сравнить среднее окна с базовым периодом, z-критерий + минимальный практический сдвиг."""

    name = "mean_shift"
    kind = EVENT_REQUEST

    def __init__(self, *, window_s: float, min_samples: int, z: float, min_shift: float, warmup_s: float,
                 direction: int = -1, cooldown_s: float = HOUR_S, eval_every_s: float = 300.0) -> None:
        self.window = Window(window_s)
        self.base = Baseline()
        self.min_samples = min_samples
        self.z = z
        self.min_shift = min_shift
        self.warmup_s = warmup_s
        self.direction = direction
        self.cooldown_s = cooldown_s
        self.eval_every_s = eval_every_s
        self._last_alert = -math.inf
        self._last_eval = -math.inf

    def value_of(self, event: Event) -> Optional[float]:
        raise NotImplementedError

    def feed(self, event: Event) -> Optional[Alert]:
        if event.kind != self.kind:
            return None
        value = self.value_of(event)
        if value is None:
            return None
        if event.t_s < self.warmup_s:
            self.base.add(value)
            return None
        self.window.add(event.t_s, value)
        if event.t_s - self._last_eval < self.eval_every_s:
            return None
        self._last_eval = event.t_s
        self.window.evict(event.t_s)
        if self.window.n < self.min_samples or self.base.n < self.min_samples:
            return None
        shift = (self.window.mean - self.base.mean) * self.direction   # положительный — в плохую сторону
        se = math.sqrt(self.window.variance / self.window.n + self.base.variance / self.base.n)
        if shift < self.min_shift or se <= 0 or shift / se < self.z:
            return None
        if event.t_s - self._last_alert < self.cooldown_s:
            return None
        self._last_alert = event.t_s
        return Alert(self.name, event.t_s,
                     f"{self.name}: окно {self.window.mean:.3f} против базы {self.base.mean:.3f}, "
                     f"n={self.window.n}, z={shift / se:.1f}", score=shift / se)


class OnlineEvalDetector(MeanShiftDetector):
    """Online eval: доля верных ответов по вердиктам судьи в окне против базового периода."""

    name = "online_eval"
    kind = EVENT_LABEL

    def __init__(self, *, window_s: float = DAY_S, min_samples: int = 100, z: float = 3.0,
                 min_shift: float = 0.04, warmup_s: float = 2 * DAY_S) -> None:
        super().__init__(window_s=window_s, min_samples=min_samples, z=z, min_shift=min_shift,
                         warmup_s=warmup_s, direction=-1, eval_every_s=0.0)

    def value_of(self, event: Event) -> Optional[float]:
        # окно и база строятся по моменту запроса, а не по моменту прихода вердикта
        return event.value

    def feed(self, event: Event) -> Optional[Alert]:
        if event.kind != self.kind:
            return None
        # база — вердикты на запросы, пришедшие до warmup_s; окно — по времени прихода вердикта
        if event.source_s < self.warmup_s:
            self.base.add(event.value)
            return None
        return super().feed(event)


class ConfidenceAlertDetector(MeanShiftDetector):
    """Quality alert по скользящему окну: средняя уверенность ответов (то, что видит HITL)."""

    name = "quality_alert"

    def __init__(self, *, window_s: float = 6 * HOUR_S, min_samples: int = 500, z: float = 4.0,
                 min_shift: float = 0.025, warmup_s: float = 2 * DAY_S) -> None:
        super().__init__(window_s=window_s, min_samples=min_samples, z=z, min_shift=min_shift,
                         warmup_s=warmup_s, direction=-1)

    def value_of(self, event: Event) -> Optional[float]:
        o = event.obs
        if o is None or o.status != STATUS_OK_:
            return None
        return o.confidence


class ImplicitSignalDetector(MeanShiftDetector):
    """Неявные сигналы: доля запросов с негативной реакцией (переформулировка, дизлайк) в окне."""

    name = "implicit_signals"
    kind = EVENT_FEEDBACK

    def __init__(self, *, window_s: float = 12 * HOUR_S, min_samples: int = 1000, z: float = 3.0,
                 min_shift: float = 0.01, warmup_s: float = 2 * DAY_S) -> None:
        super().__init__(window_s=window_s, min_samples=min_samples, z=z, min_shift=min_shift,
                         warmup_s=warmup_s, direction=+1)

    def value_of(self, event: Event) -> Optional[float]:
        return event.value


def _psi(actual: Mapping[str, float], expected: Mapping[str, float], eps: float = 1e-4) -> float:
    total = 0.0
    for key in set(actual) | set(expected):
        a = max(actual.get(key, 0.0), eps)
        e = max(expected.get(key, 0.0), eps)
        total += (a - e) * math.log(a / e)
    return total


class SourceDriftDetector:
    """Дрейф распределения top_source среди запросов с retrieval: PSI окна против базового периода."""

    name = "source_drift"

    def __init__(self, *, window_s: float = 6 * HOUR_S, min_samples: int = 500, psi_threshold: float = 0.25,
                 warmup_s: float = 2 * DAY_S, cooldown_s: float = HOUR_S, eval_every_s: float = 600.0) -> None:
        self.window_s = window_s
        self.min_samples = min_samples
        self.psi_threshold = psi_threshold
        self.warmup_s = warmup_s
        self.cooldown_s = cooldown_s
        self.eval_every_s = eval_every_s
        self._base: dict[str, int] = {}
        self._items: deque[tuple[float, str]] = deque()
        self._counts: dict[str, int] = {}
        self._last_alert = -math.inf
        self._last_eval = -math.inf

    def feed(self, event: Event) -> Optional[Alert]:
        o = event.obs
        if event.kind != EVENT_REQUEST or o is None or o.status != STATUS_OK_ or o.top_source is None:
            return None
        if event.t_s < self.warmup_s:
            self._base[o.top_source] = self._base.get(o.top_source, 0) + 1
            return None
        self._items.append((event.t_s, o.top_source))
        self._counts[o.top_source] = self._counts.get(o.top_source, 0) + 1
        while self._items and self._items[0][0] <= event.t_s - self.window_s:
            _, s = self._items.popleft()
            self._counts[s] -= 1
        if event.t_s - self._last_eval < self.eval_every_s:
            return None
        self._last_eval = event.t_s
        n = len(self._items)
        base_n = sum(self._base.values())
        if n < self.min_samples or base_n < self.min_samples:
            return None
        value = _psi({k: v / n for k, v in self._counts.items() if v > 0},
                     {k: v / base_n for k, v in self._base.items()})
        if value < self.psi_threshold or event.t_s - self._last_alert < self.cooldown_s:
            return None
        self._last_alert = event.t_s
        top = max(self._counts, key=lambda k: self._counts[k])
        return Alert(self.name, event.t_s, f"source_drift: PSI={value:.2f}, чаще всего {top}", score=value)


class IndexStalenessDetector:
    """Устаревание по версиям индекса в трейсах: возраст обслуживающей версии выше порога у заметной доли запросов."""

    name = "index_staleness"

    def __init__(self, catalog: IndexCatalog, *, max_age_s: float = 30 * HOUR_S, window_s: float = HOUR_S,
                 min_samples: int = 50, min_share: float = 0.05, cooldown_s: float = HOUR_S) -> None:
        self.catalog = catalog
        self.max_age_s = max_age_s
        self.window = Window(window_s)
        self.min_samples = min_samples
        self.min_share = min_share
        self.cooldown_s = cooldown_s
        self._last_alert = -math.inf

    def feed(self, event: Event) -> Optional[Alert]:
        o = event.obs
        if event.kind != EVENT_REQUEST or o is None:
            return None
        stale = self.catalog.age_s(o.index_version, event.t_s) > self.max_age_s
        self.window.add(event.t_s, 1.0 if stale else 0.0)
        self.window.evict(event.t_s)
        if self.window.n < self.min_samples or self.window.mean < self.min_share:
            return None
        if event.t_s - self._last_alert < self.cooldown_s:
            return None
        self._last_alert = event.t_s
        age_h = self.catalog.age_s(o.index_version, event.t_s) / HOUR_S
        return Alert(self.name, event.t_s, f"index_staleness: версия {o.index_version} старше {age_h:.0f} ч",
                     score=self.window.mean)


class CanaryDetector:
    """Канарейки: запросы с известным ответом, которые раньше проходили. Сработало — если новых провалов не меньше k."""

    name = "canary"

    def __init__(self, *, min_new_failures: int = 3, consecutive_runs: int = 2, warmup_s: float = 2 * DAY_S) -> None:
        self.min_new_failures = min_new_failures
        self.consecutive_runs = consecutive_runs
        self.warmup_s = warmup_s
        self._baseline_fail: set[str] = set()
        self._run_t: Optional[float] = None
        self._run: dict[str, bool] = {}
        self._streak = 0
        self._fired = False

    def _close_run(self, t_s: float) -> Optional[Alert]:
        run, self._run = self._run, {}
        if self._run_t is None or self._run_t < self.warmup_s:
            self._baseline_fail |= {c for c, ok in run.items() if not ok}
            return None
        new_fail = [c for c, ok in run.items() if not ok and c not in self._baseline_fail]
        if len(new_fail) >= self.min_new_failures:
            self._streak += 1
        else:
            self._streak = 0
        if self._streak >= self.consecutive_runs and not self._fired:
            self._fired = True
            return Alert(self.name, self._run_t, f"canary: новых провалов {len(new_fail)} из {len(run)}",
                         score=float(len(new_fail)))
        return None

    def feed(self, event: Event) -> Optional[Alert]:
        if event.kind != EVENT_CANARY:
            return None
        alert = None
        if self._run_t is not None and event.t_s != self._run_t:
            alert = self._close_run(event.t_s)
        self._run_t = event.t_s
        self._run[event.request_id] = event.value >= 0.5
        return alert


def default_detectors(catalog: Optional[IndexCatalog] = None, *, warmup_s: float = 2 * DAY_S,
                      volume: float = 1.0) -> list[Detector]:
    """Набор детекторов по умолчанию. volume — во сколько раз поток меньше пилотного (масштабирует min_samples)."""
    cat = catalog or IndexCatalog()

    def scaled(n: int) -> int:
        return max(10, int(n * volume))

    return [
        OnlineEvalDetector(min_samples=scaled(100), warmup_s=warmup_s),
        ConfidenceAlertDetector(min_samples=scaled(500), warmup_s=warmup_s),
        IndexStalenessDetector(cat, min_samples=scaled(50)),
        SourceDriftDetector(min_samples=scaled(500), warmup_s=warmup_s),
        ImplicitSignalDetector(min_samples=scaled(1000), warmup_s=warmup_s),
        CanaryDetector(warmup_s=warmup_s),
    ]


# ================================================================================= события


def select_canaries(config: SystemConfig, *, size: int = 30, seed: int = 17, system_seed: int = 0) -> list[SimRequest]:
    cases: list[EvalCase] = default_golden_set(600, seed=seed)
    system = SimSystem(config, seed=system_seed, record_traces=False)
    by_slice: dict[str, list[SimRequest]] = {s: [] for s in SLICES}
    for case in cases:
        req = case.request
        if req.request_class not in INTERACTIVE_CLASSES:
            continue
        out = system.handle(req, now_s=0.0)
        if out.status == STATUS_OK_ and out.correct:
            by_slice[req.topic].append(req)
    chosen: list[SimRequest] = []
    i = 0
    while len(chosen) < size:
        progressed = False
        for s in SLICES:
            if i < len(by_slice[s]) and len(chosen) < size:
                chosen.append(by_slice[s][i])
                progressed = True
        if not progressed:
            break
        i += 1
    return chosen


def judge_events(requests: Sequence[SimRequest], outcomes: Sequence[Outcome], policy: JudgePolicy) -> list[Event]:
    # TODO: события EVENT_LABEL для запросов, попавших в выборку судьи.
    #   Для каждой пары (req, o): пропустить, если o.status != STATUS_OK_ или not policy.sampled(o.request_id).
    #   Event(t_s=policy.label_time(req.arrival_s), kind=EVENT_LABEL, tenant=o.tenant, topic=o.topic,
    #         request_id=o.request_id, value=1.0 если policy.verdict(o) иначе 0.0, source_s=req.arrival_s)
    #   Порядок — как в requests; сортировку по времени делает build_events
    ...


def feedback_events(requests: Sequence[SimRequest], outcomes: Sequence[Outcome], model: FeedbackModel) -> list[Event]:
    events: list[Event] = []
    for req, o in zip(requests, outcomes):
        if o.status != STATUS_OK_:
            continue
        events.append(Event(req.arrival_s + model.delay_s, EVENT_FEEDBACK, o.tenant, o.topic, o.request_id,
                            1.0 if model.negative(o) else 0.0, req.arrival_s))
    return events


def canary_events(injection: Injection, canaries: Sequence[SimRequest], policy: CanaryPolicy, *,
                  duration_s: float, system_seed: int = 0) -> list[Event]:
    before = SimSystem(injection.config, faults=injection.faults, seed=system_seed, record_traces=False)
    after = (SimSystem(injection.broken_config, faults=injection.faults, seed=system_seed, record_traces=False)
             if injection.broken_config is not None else before)
    events: list[Event] = []
    t = policy.interval_s
    while t < duration_s:
        system = after if t >= injection.start_s else before
        for req in canaries:
            o = system.handle(req, now_s=t)
            events.append(Event(t, EVENT_CANARY, req.tenant, req.topic, req.request_id,
                                1.0 if (o.status == STATUS_OK_ and o.correct) else 0.0, t))
        t += policy.interval_s
    return events


_ORDER = {EVENT_REQUEST: 0, EVENT_FEEDBACK: 1, EVENT_LABEL: 2, EVENT_CANARY: 3}


def build_events(requests: Sequence[SimRequest], injection: Injection, cfg: StreamConfig,
                 canaries: Sequence[SimRequest] = ()) -> tuple[list[Event], list[Outcome]]:
    before = SimSystem(injection.config, faults=injection.faults, seed=cfg.system_seed, record_traces=False)
    after = (SimSystem(injection.broken_config, faults=injection.faults, seed=cfg.system_seed, record_traces=False)
             if injection.broken_config is not None else before)
    outcomes = [(after if r.arrival_s >= injection.start_s else before).handle(r) for r in requests]
    events: list[Event] = []
    for req, o in zip(requests, outcomes):
        frozen = None
        if injection.freeze_index and (injection.tenant is None or injection.tenant == req.tenant):
            frozen = injection.start_s
        obs = observe(o, req.arrival_s, catalog=cfg.catalog, frozen_at_s=frozen,
                      config=injection.config_at(req.arrival_s))
        events.append(Event(req.arrival_s, EVENT_REQUEST, o.tenant, o.topic, o.request_id, 0.0, req.arrival_s, obs))
    events += judge_events(requests, outcomes, cfg.judge)
    events += feedback_events(requests, outcomes, cfg.feedback)
    events += canary_events(injection, canaries, cfg.canary, duration_s=cfg.duration_s, system_seed=cfg.system_seed)
    events.sort(key=lambda e: (e.t_s, _ORDER[e.kind]))
    return events, outcomes


def replay_events(events: Iterable[Event], detectors: Sequence[Detector]) -> dict[str, list[Alert]]:
    alerts: dict[str, list[Alert]] = {d.name: [] for d in detectors}
    for event in events:
        for d in detectors:
            alert = d.feed(event)
            if alert is not None:
                alerts[d.name].append(alert)
    return alerts


@dataclass(frozen=True)
class MitigationPlan:
    triage_s: float = 1800.0
    actions_s: Mapping[str, float] = field(default_factory=lambda: dict(MITIGATION_ACTION_S))


@dataclass(frozen=True)
class Impact:
    exposed_requests: int
    lost_answers: int
    lost_by_tenant: Mapping[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class DetectorResult:
    name: str
    ttd_s: Optional[float]
    false_alarms: int
    alerts: tuple[Alert, ...] = ()

    @property
    def detected(self) -> bool:
        return self.ttd_s is not None


@dataclass(frozen=True)
class DetectionReport:
    kind: str
    fault_start_s: float
    tenant: Optional[str]
    results: Mapping[str, DetectorResult]
    first_detector: Optional[str]
    ttd_s: Optional[float]
    ttm_s: Optional[float]
    impact: Optional[Impact]

    @property
    def undetected(self) -> bool:
        return self.ttd_s is None


def time_to_detect(alerts: Sequence[Alert], fault_start_s: float) -> Optional[float]:
    # TODO: время от начала отказа до первого алерта: min(at_s) - fault_start_s среди алертов с at_s >= fault_start_s.
    #   Алерты до начала отказа — ложные, в TTD не входят. Подходящих алертов нет -> None (не обнаружено)
    ...


def false_alarms(alerts: Sequence[Alert], fault_start_s: float) -> int:
    # TODO: число алертов до начала отказа (at_s < fault_start_s)
    ...


def time_to_mitigate(ttd_s: Optional[float], kind: str, plan: MitigationPlan = MitigationPlan()) -> Optional[float]:
    # TODO: время от начала отказа до устранения: ttd_s + plan.triage_s + plan.actions_s[kind].
    #   ttd_s is None -> None (устранять нечего: о проблеме не знают). kind нет в plan.actions_s -> SilentFaultError
    ...


def lost_answers(requests: Sequence[SimRequest], clean: Sequence[Outcome], faulted: Sequence[Outcome], *,
                 start_s: float, end_s: float) -> Impact:
    # TODO: ущерб по контрфактуалу: запросы из окна [start_s, end_s) по req.arrival_s; в тройках
    #   (req, c, f) c — исход здоровой системы, f — исход с отказом.
    #   exposed = число запросов окна; потеряно — те, где c.correct и not f.correct (здоровая система ответила бы верно).
    #   lost_by_tenant — потери по req.tenant (только тенанты с потерями). Вернуть Impact(exposed, lost, by_tenant)
    ...


def run_silent_experiment(kind: str, *, cfg: StreamConfig = StreamConfig(), fault_start_s: float = 2 * DAY_S + 14 * HOUR_S,
                          tenant: Optional[str] = None, intensity: Optional[float] = None,
                          detectors: Optional[Sequence[Detector]] = None, plan: MitigationPlan = MitigationPlan(),
                          base_config: Optional[SystemConfig] = None, volume: float = 1.0,
                          extra_kinds: Sequence[str] = ()) -> DetectionReport:
    base = base_config or production_ready()
    requests = traffic(duration_s=cfg.duration_s, profile=cfg.profile, seed=cfg.traffic_seed)
    injection = build_injection(kind, start_s=fault_start_s, config=base, intensity=intensity, tenant=tenant)
    for extra in extra_kinds:
        more = build_injection(extra, start_s=fault_start_s, config=base, intensity=intensity, tenant=tenant)
        injection = replace(injection, faults=injection.faults + more.faults,
                            freeze_index=injection.freeze_index or more.freeze_index,
                            broken_config=injection.broken_config or more.broken_config)
    canaries = select_canaries(base, size=cfg.canary.size, seed=cfg.canary_seed, system_seed=cfg.system_seed)
    events, outcomes = build_events(requests, injection, cfg, canaries)
    dets = list(detectors) if detectors is not None else default_detectors(cfg.catalog, warmup_s=cfg.warmup_s, volume=volume)
    alerts = replay_events(events, dets)
    results = {}
    for name, found in alerts.items():
        results[name] = DetectorResult(name, time_to_detect(found, fault_start_s), false_alarms(found, fault_start_s),
                                       tuple(found))
    detected = [(r.ttd_s, n) for n, r in results.items() if r.ttd_s is not None]
    first = min(detected) if detected else None
    ttd = first[0] if first else None
    ttms = [time_to_mitigate(ttd, k, plan) for k in (kind, *extra_kinds)]
    ttm = max(ttms) if ttd is not None else None
    clean = SimSystem(base, seed=cfg.system_seed, record_traces=False).run(requests)
    end = fault_start_s + ttm if ttm is not None else cfg.duration_s
    impact = lost_answers(requests, clean, outcomes, start_s=fault_start_s, end_s=min(end, cfg.duration_s))
    return DetectionReport(kind, fault_start_s, tenant, results, first[1] if first else None, ttd, ttm, impact)


@dataclass(frozen=True)
class Scenario:
    kind: str
    tenant: Optional[str] = None
    intensity: Optional[float] = None

    @property
    def label(self) -> str:
        scope = self.tenant or "all"
        level = "" if self.intensity is None else f"@{self.intensity:g}"
        return f"{self.kind}/{scope}{level}"


STANDARD_SCENARIOS: tuple[Scenario, ...] = (
    Scenario(FAULT_INDEX_STALE),
    Scenario(FAULT_EMBEDDING_MISMATCH),
    Scenario(KIND_EMBEDDING_CONFIG),
    Scenario(FAULT_SOURCE_WEIGHT_DRIFT),
    Scenario(FAULT_PROMPT_REGRESSION),
    Scenario(FAULT_EMBEDDING_MISMATCH, TENANT_ANALYTICS, 0.25),
)


def run_scenarios(scenarios: Sequence[Scenario] = STANDARD_SCENARIOS, *, cfg: StreamConfig = StreamConfig(),
                  volume: float = 1.0, detectors_factory: Any = None) -> dict[str, DetectionReport]:
    reports: dict[str, DetectionReport] = {}
    for sc in scenarios:
        dets = detectors_factory() if detectors_factory is not None else None
        reports[sc.label] = run_silent_experiment(sc.kind, cfg=cfg, tenant=sc.tenant, intensity=sc.intensity,
                                                  detectors=dets, volume=volume)
    return reports


class SegmentedDetector:
    """Запускает отдельный экземпляр детектора для каждого сегмента (по умолчанию — тенант) со своей базой."""

    def __init__(self, factory: Callable[[], Detector], *, name: str,
                 segment_of: Callable[[Event], str] = lambda e: e.tenant) -> None:
        self.name = name
        self._factory = factory
        self._segment_of = segment_of
        self._detectors: dict[str, Detector] = {}

    @property
    def segments(self) -> tuple[str, ...]:
        return tuple(sorted(self._detectors))

    def feed(self, event: Event) -> Optional[Alert]:
        # TODO: делегировать событие детектору своего сегмента.
        #   segment = self._segment_of(event); пустой сегмент — вернуть None.
        #   Детектор сегмента создаётся лениво (self._factory()) и хранится в self._detectors: у каждого сегмента
        #   своя база и своё окно. Алерт детектора вернуть копией (dataclasses.replace) с detector=self.name,
        #   scope=segment, reason=f"[{segment}] {alert.reason}"; нет алерта — None
        ...


@dataclass(frozen=True)
class BlindSpot:
    label: str
    kind: str
    tenant: Optional[str]
    lost_answers: int
    lost_by_tenant: Mapping[str, int]


def find_blind_spots(reports: Mapping[str, DetectionReport], *, min_lost: int = 1) -> list[BlindSpot]:
    # TODO: выбрать деградации, которых не заметил ни один детектор, и ранжировать по ущербу.
    #   Слепое пятно: r.undetected и r.impact is not None и r.impact.lost_answers >= min_lost.
    #   BlindSpot(label, r.kind, r.tenant, impact.lost_answers, dict(impact.lost_by_tenant)).
    #   Порядок: больше потерянных ответов — раньше, при равенстве — по label
    ...


def extended_detectors(catalog: Optional[IndexCatalog] = None, *, warmup_s: float = 2 * DAY_S,
                       volume: float = 1.0) -> list[Detector]:
    def per_tenant() -> Detector:
        return ConfidenceAlertDetector(window_s=24 * HOUR_S, min_samples=max(10, int(300 * volume)),
                                       min_shift=0.03, warmup_s=warmup_s)

    return default_detectors(catalog, warmup_s=warmup_s, volume=volume) + [
        SegmentedDetector(per_tenant, name="quality_by_tenant")]


def _hours(value: Optional[float]) -> str:
    return "—" if value is None else f"{value / HOUR_S:.1f} ч"


def render_reports(reports: Mapping[str, DetectionReport]) -> str:
    """Таблица: по строке на сценарий, по столбцу на детектор (время обнаружения), итоговые TTD, TTM и ущерб."""
    names: list[str] = []
    for r in reports.values():
        for n in r.results:
            if n not in names:
                names.append(n)
    header = ["сценарий", *names, "TTD", "TTM", "потеряно"]
    rows = [header]
    for label, r in reports.items():
        lost = "—" if r.impact is None else str(r.impact.lost_answers)
        rows.append([label, *(_hours(r.results[n].ttd_s) if n in r.results else "" for n in names),
                     _hours(r.ttd_s), _hours(r.ttm_s), lost])
    widths = [max(len(row[i]) for row in rows) for i in range(len(header))]
    return "\n".join("  ".join(cell.ljust(w) for cell, w in zip(row, widths)).rstrip() for row in rows)


def main() -> None:
    import sys

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    reports = run_scenarios()
    print(render_reports(reports))
    for spot in find_blind_spots(reports):
        print(f"слепое пятно: {spot.label} — потеряно ответов: {spot.lost_answers} {dict(spot.lost_by_tenant)}")


if __name__ == "__main__":
    main()
