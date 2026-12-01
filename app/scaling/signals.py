from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace

from app.llm.vllm import VllmLoad

__all__ = [
    "STATE_UNKNOWN",
    "STATE_NORMAL",
    "STATE_REQUEST_SATURATION",
    "STATE_CONTEXT_SATURATION",
    "STATE_REPLICA_DEGRADED",
    "COMPONENT_QUEUE",
    "COMPONENT_KV",
    "COMPONENT_TTFT",
    "COMPONENT_PREEMPTIONS",
    "ReplicaSnapshot",
    "SignalThresholds",
    "DEFAULT_THRESHOLDS",
    "PoolSignals",
    "SaturationIndex",
    "PoolReport",
    "snapshot_from_vllm",
    "Smoother",
    "preemption_rate",
    "aggregate_pool",
    "saturation_index",
    "is_replica_degraded",
    "classify_pool",
    "SignalTracker",
]

# Состояние пула. Это стабильный контракт для autoscaler (6.1), GPU/CPU-роутера (4.1),
# балансировщика (5.3) и spillover (6.3): строки менять нельзя.
STATE_UNKNOWN = "unknown"                          # свежих метрик нет
STATE_NORMAL = "normal"
STATE_REQUEST_SATURATION = "request_saturation"    # слишком много запросов: помогают реплики
STATE_CONTEXT_SATURATION = "context_saturation"    # слишком тяжёлые контексты: реплики помогут слабо
STATE_REPLICA_DEGRADED = "replica_degraded"        # пул не насыщен, но есть «больные» реплики

# Компоненты индекса насыщения.
COMPONENT_QUEUE = "queue"
COMPONENT_KV = "kv_cache"
COMPONENT_TTFT = "ttft"
COMPONENT_PREEMPTIONS = "preemptions"

_SATURATED_STATES = (STATE_REQUEST_SATURATION, STATE_CONTEXT_SATURATION)


# ---------------------------------------------------------------- готовые типы


@dataclass(frozen=True)
class ReplicaSnapshot:
    """Один скрейп метрик одной реплики. None — сигнала нет (это не ноль!).

    preemptions_total — накопительный счётчик vLLM, а не скорость.
    gpu_utilization — только для дашборда: в расчётах модуля НЕ участвует."""

    replica_id: str
    t_s: float
    running: float | None = None
    waiting: float | None = None
    kv_cache_usage: float | None = None            # доля занятых блоков KV cache, 0..1
    preemptions_total: float | None = None
    ttft_p95_s: float | None = None
    prefill_tokens_per_s: float | None = None
    decode_tokens_per_s: float | None = None
    gpu_utilization: float | None = None

    def __post_init__(self) -> None:
        if not self.replica_id:
            raise ValueError("replica_id не может быть пустым")
        if not math.isfinite(self.t_s):
            raise ValueError("t_s должно быть конечным числом")
        for name in ("running", "waiting", "preemptions_total", "ttft_p95_s",
                     "prefill_tokens_per_s", "decode_tokens_per_s", "gpu_utilization"):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or value < 0):
                raise ValueError(f"{name} должно быть конечным и неотрицательным или None")
        kv = self.kv_cache_usage
        if kv is not None and not (0.0 <= kv <= 1.0):
            raise ValueError("kv_cache_usage должно быть в [0, 1] или None")


@dataclass(frozen=True)
class SignalThresholds:
    target_waiting_per_replica: float = 4.0    # столько ждущих на реплику = индекс очереди 1.0
    kv_high: float = 0.85                      # занятость KV cache, при которой индекс = 1.0
    ttft_slo_s: float = 2.0                    # TTFT p95, при котором индекс = 1.0
    max_preemptions_per_replica_s: float = 0.2 # вытеснений в секунду на реплику: индекс = 1.0
    exit_index: float = 0.8                    # гистерезис: из насыщения выходим, когда индекс < exit_index
    heavy_kv_per_request: float = 0.02         # доля KV cache на один running-запрос: «тяжёлый контекст»
    healthy_load_fraction: float = 0.5         # реплика «не загружена», если её очередь и KV ниже этой доли порога
    stale_after_s: float = 30.0                # снапшот старше — реплика считается молчащей
    smoothing_tau_s: float = 15.0              # постоянная времени сглаживания

    def __post_init__(self) -> None:
        positive = ("target_waiting_per_replica", "kv_high", "ttft_slo_s", "max_preemptions_per_replica_s",
                    "heavy_kv_per_request", "stale_after_s", "smoothing_tau_s")
        for name in positive:
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} должно быть положительным")
        if not 0 < self.kv_high <= 1:
            raise ValueError("kv_high должно быть в (0, 1]")
        if not 0 < self.exit_index <= 1:
            raise ValueError("exit_index должно быть в (0, 1]")
        if not 0 < self.healthy_load_fraction <= 1:
            raise ValueError("healthy_load_fraction должно быть в (0, 1]")


DEFAULT_THRESHOLDS = SignalThresholds()


@dataclass(frozen=True)
class PoolSignals:
    """Агрегат по свежим репликам пула. Суммы считаются по репликам, у которых сигнал известен."""

    t_s: float
    replicas: int                                   # свежие реплики, вошедшие в агрегат
    stale: tuple[str, ...] = ()                     # молчащие реплики (в агрегат не входят)
    running: float = 0.0
    waiting: float = 0.0
    running_per_replica: float = 0.0
    waiting_per_replica: float = 0.0
    kv_mean: float | None = None                    # среднее по репликам; None — ни у кого нет сигнала
    kv_max: float | None = None
    preemption_rate_per_s: float = 0.0              # сумма скоростей по пулу
    ttft_p95_s: float | None = None                 # худший p95 среди реплик
    prefill_tokens_per_s: float | None = None
    decode_tokens_per_s: float | None = None


@dataclass(frozen=True)
class SaturationIndex:
    """value >= 1.0 — пул у предела. components — вклад каждого сигнала (1.0 = порог сигнала)."""

    value: float
    dominant: str                                   # COMPONENT_* с максимальным вкладом ("" для пустого пула)
    components: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class PoolReport:
    t_s: float
    state: str                                      # STATE_*
    index: SaturationIndex
    signals: PoolSignals                            # сглаженные сигналы
    raw: PoolSignals                                # несглаженные
    degraded_replicas: tuple[str, ...] = ()

    @property
    def saturated(self) -> bool:
        return self.state in _SATURATED_STATES


def snapshot_from_vllm(
    replica_id: str,
    t_s: float,
    load: VllmLoad,
    *,
    ttft_p95_s: float | None = None,
    prefill_tokens_per_s: float | None = None,
    decode_tokens_per_s: float | None = None,
    gpu_utilization: float | None = None,
) -> ReplicaSnapshot:
    """Мост от разбора метрик vLLM (app/llm/vllm.py) к снапшоту реплики."""
    return ReplicaSnapshot(
        replica_id=replica_id,
        t_s=t_s,
        running=load.running,
        waiting=load.waiting,
        kv_cache_usage=load.kv_cache_usage,
        preemptions_total=load.preemptions_total,
        ttft_p95_s=ttft_p95_s,
        prefill_tokens_per_s=prefill_tokens_per_s,
        decode_tokens_per_s=decode_tokens_per_s,
        gpu_utilization=gpu_utilization,
    )


# ---------------------------------------------------------------- задание


class Smoother:
    """Экспоненциальное сглаживание с учётом времени между замерами (скрейпы приходят неравномерно)."""

    def __init__(self, tau_s: float) -> None:
        # TODO: tau_s <= 0 или не конечное -> ValueError; сохранить tau_s; значение и время последнего замера пока не заданы
        ...

    @property
    def value(self) -> float | None:
        # TODO: текущее сглаженное значение или None, если замеров ещё не было
        ...

    def update(self, t_s: float, x: float) -> float:
        # TODO: первый замер -> значение = x
        # TODO: dt = t_s - последнее время; dt <= 0 (повторный или запоздавший замер) -> значение НЕ меняется, вернуть текущее
        # TODO: иначе alpha = 1 - exp(-dt / tau_s); value += alpha * (x - value); запомнить t_s; вернуть value
        ...


def preemption_rate(prev: ReplicaSnapshot, curr: ReplicaSnapshot) -> float | None:
    # TODO: скорость вытеснений в секунду = (curr.preemptions_total - prev.preemptions_total) / (curr.t_s - prev.t_s)
    # TODO: None, если у любого из снапшотов нет счётчика, dt <= 0, или счётчик уменьшился (реплика перезапустилась)
    ...


def aggregate_pool(
    snapshots: Sequence[ReplicaSnapshot],
    *,
    now_s: float,
    stale_after_s: float = 30.0,
    preemption_rates: Mapping[str, float] | None = None,
) -> PoolSignals:
    # TODO: повторяющийся replica_id -> ValueError
    # TODO: свежий снапшот: now_s - t_s <= stale_after_s (граница включительно); остальные — в stale (отсортированные id)
    # TODO: replicas = число свежих; running/waiting — суммы по свежим, у которых сигнал известен; *_per_replica = сумма / replicas
    # TODO: kv_mean — среднее, kv_max — максимум по известным; ttft_p95_s — максимум по известным (худшая реплика);
    #       tokens_per_s — суммы по известным; нигде нет сигнала -> None
    # TODO: preemption_rate_per_s — сумма preemption_rates по свежим репликам (нет в словаре -> 0.0)
    # TODO: свежих нет -> PoolSignals(now_s, 0, stale=...) со значениями по умолчанию
    ...


def saturation_index(signals: PoolSignals, thresholds: SignalThresholds = DEFAULT_THRESHOLDS) -> SaturationIndex:
    # TODO: components[COMPONENT_QUEUE] = waiting_per_replica / target_waiting_per_replica
    # TODO: components[COMPONENT_KV] = kv_mean / kv_high (если kv_mean известен)
    # TODO: components[COMPONENT_TTFT] = ttft_p95_s / ttft_slo_s (если известен)
    # TODO: components[COMPONENT_PREEMPTIONS] = preemption_rate_per_s / replicas / max_preemptions_per_replica_s
    # TODO: value = максимум компонентов; dominant — имя максимума (при равенстве — первый в порядке
    #       queue, kv_cache, ttft, preemptions); replicas == 0 -> SaturationIndex(0.0, "", {})
    # GPU utilization в индексе не участвует
    ...


def is_replica_degraded(snapshot: ReplicaSnapshot, thresholds: SignalThresholds = DEFAULT_THRESHOLDS) -> bool:
    # TODO: «завис»: running > 0 и decode_tokens_per_s известен и равен 0 -> True
    # TODO: «медленная при малой нагрузке»: ttft_p95_s известен и >= ttft_slo_s, при этом собственная нагрузка реплики
    #       мала: waiting / target_waiting_per_replica <= healthy_load_fraction И kv_cache_usage / kv_high <= healthy_load_fraction
    #       (неизвестный сигнал нагрузки считается малым) -> True
    # TODO: иначе False
    ...


def classify_pool(
    signals: PoolSignals,
    index: SaturationIndex,
    thresholds: SignalThresholds = DEFAULT_THRESHOLDS,
    *,
    degraded_replicas: Collection[str] = (),
    previous_state: str = STATE_NORMAL,
) -> str:
    # TODO: signals.replicas == 0: есть degraded_replicas -> STATE_REPLICA_DEGRADED, иначе STATE_UNKNOWN
    # TODO: гистерезис: limit = thresholds.exit_index, если previous_state — одно из насыщенных состояний, иначе 1.0;
    #       пул насыщен, если index.value >= limit
    # TODO: насыщен и «контекстный» -> STATE_CONTEXT_SATURATION: (вклад KV >= limit или вклад вытеснений >= limit)
    #       И контексты тяжёлые: kv_mean / running_per_replica >= heavy_kv_per_request
    #       (running_per_replica == 0 при известном kv_mean — тоже «тяжёлые»; неизвестный kv_mean — не тяжёлые)
    # TODO: насыщен, но не контекстный -> STATE_REQUEST_SATURATION
    # TODO: не насыщен и есть degraded_replicas -> STATE_REPLICA_DEGRADED; иначе STATE_NORMAL
    ...


class SignalTracker:
    """Принимает снапшоты реплик, отдаёт отчёт по пулу. Это точка входа для остальных модулей курса."""

    def __init__(self, thresholds: SignalThresholds = DEFAULT_THRESHOLDS) -> None:
        # TODO: сохранить thresholds; последние снапшоты по replica_id (self._latest); скорости вытеснений
        #       по replica_id (self._rates); четыре Smoother(thresholds.smoothing_tau_s): очередь на реплику, KV, TTFT,
        #       скорость вытеснений; предыдущее состояние = STATE_NORMAL
        ...

    def observe(self, snapshot: ReplicaSnapshot) -> bool:
        # TODO: снапшот не новее сохранённого для этой реплики (t_s <= прежнего) -> игнорировать, вернуть False
        # TODO: если прежний снапшот был — пересчитать preemption_rate(prev, snapshot) и сохранить (None -> 0.0)
        # TODO: сохранить снапшот, вернуть True
        ...

    def forget(self, replica_id: str) -> None:
        self._latest.pop(replica_id, None)
        self._rates.pop(replica_id, None)

    def report(self, now_s: float) -> PoolReport:
        # TODO: degraded = отсортированные id СВЕЖИХ реплик, для которых is_replica_degraded(...) истинно
        # TODO: raw = aggregate_pool по всем снапшотам, кроме degraded: больная реплика не даёт ёмкости и не искажает пул
        #       (молчащие реплики попадут в raw.stale)
        # TODO: raw.replicas > 0: сгладить waiting_per_replica, kv_mean, ttft_p95_s, preemption_rate_per_s
        #       (None не сглаживается и остаётся None) и собрать signals = dataclasses.replace(raw, ...);
        #       иначе signals = raw
        # TODO: index = saturation_index(signals); state = classify_pool(..., previous_state=прежнее состояние);
        #       запомнить состояние; вернуть PoolReport(now_s, state, index, signals, raw, tuple(degraded))
        ...
