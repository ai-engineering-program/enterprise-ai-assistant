from __future__ import annotations

import hashlib
import math  # noqa: F401 - понадобится в PrefixAffinity
import random
from bisect import bisect_left  # noqa: F401 - понадобится в HashRing
from collections import OrderedDict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from app.scaling.signals import ReplicaSnapshot

__all__ = [
    "METRIC_REQUESTS",
    "METRIC_TOKENS",
    "METRICS",
    "DEFAULT_VNODES",
    "DEFAULT_LOAD_FACTOR",
    "NoReadyReplica",
    "LbRequest",
    "ReplicaView",
    "Balancer",
    "ready_views",
    "request_cost",
    "least_loaded",
    "RoundRobin",
    "LeastOutstanding",
    "PowerOfTwoChoices",
    "stable_hash",
    "HashRing",
    "PrefixAffinity",
    "PrefixCacheModel",
    "ReplicaConfig",
    "WorkloadConfig",
    "make_workload",
    "RequestRecord",
    "simulate_fleet",
    "StrategyReport",
    "percentile",
    "load_imbalance",
    "summarize_run",
    "compare_balancers",
]

# ---------------------------------------------------------------- константы и типы (готово)

METRIC_REQUESTS = "requests"  # нагрузка реплики = число запросов в обработке и в очереди
METRIC_TOKENS = "tokens"  # нагрузка реплики = оценка токенов (промпт + ответ) этих запросов
METRICS = (METRIC_REQUESTS, METRIC_TOKENS)

DEFAULT_VNODES = 64  # виртуальных точек на реплику в кольце
DEFAULT_LOAD_FACTOR = 1.25  # (1 + eps) в bounded loads: реплика может взять не больше 125% средней нагрузки


class NoReadyReplica(RuntimeError):
    """Среди переданных реплик нет ни одной готовой принимать трафик."""


@dataclass(frozen=True)
class LbRequest:
    request_id: str
    arrival_s: float
    prompt_tokens: int
    output_tokens: int
    prefix_key: str | None = None  # диалог или общий префикс; None — запрос без переиспользуемого префикса
    prefix_tokens: int = 0  # сколько токенов промпта — повторяющееся начало (<= prompt_tokens)

    def __post_init__(self) -> None:
        if self.prompt_tokens < 1 or self.output_tokens < 0:
            raise ValueError("prompt_tokens >= 1 и output_tokens >= 0")
        if not 0 <= self.prefix_tokens <= self.prompt_tokens:
            raise ValueError("prefix_tokens должно быть в [0, prompt_tokens]")

    @property
    def est_tokens(self) -> int:
        return self.prompt_tokens + self.output_tokens


@dataclass(frozen=True)
class ReplicaView:
    """Что балансировщик знает о реплике в момент выбора."""

    replica_id: str
    outstanding: int = 0  # запросов в обработке и в очереди реплики
    outstanding_tokens: int = 0  # оценка токенов этих запросов
    ready: bool = True
    snapshot: ReplicaSnapshot | None = None  # последний скрейп метрик (урок 1.3), если есть

    def load(self, metric: str = METRIC_REQUESTS) -> float:
        if metric == METRIC_REQUESTS:
            return float(self.outstanding)
        if metric == METRIC_TOKENS:
            return float(self.outstanding_tokens)
        raise ValueError(f"неизвестная метрика нагрузки: {metric!r}")

    @classmethod
    def from_snapshot(cls, snapshot: ReplicaSnapshot, *, outstanding_tokens: int = 0, ready: bool = True) -> ReplicaView:
        """Построить вид реплики из скрейпа метрик: running + waiting — это её очередь."""
        running = snapshot.running or 0.0
        waiting = snapshot.waiting or 0.0
        return cls(
            replica_id=snapshot.replica_id,
            outstanding=int(round(running + waiting)),
            outstanding_tokens=outstanding_tokens,
            ready=ready,
            snapshot=snapshot,
        )


class Balancer(Protocol):
    name: str

    def pick(self, request: LbRequest, replicas: Sequence[ReplicaView]) -> str:
        """Вернуть replica_id реплики из числа готовых. Нет готовых — NoReadyReplica."""
        ...


def ready_views(replicas: Sequence[ReplicaView]) -> list[ReplicaView]:
    """Готовые реплики, отсортированные по replica_id (готово). Пусто — NoReadyReplica."""
    ready = sorted((v for v in replicas if v.ready), key=lambda v: v.replica_id)
    if not ready:
        raise NoReadyReplica("нет ни одной готовой реплики")
    return ready


def request_cost(request: LbRequest, metric: str = METRIC_REQUESTS) -> float:
    """Вклад запроса в нагрузку реплики в единицах метрики (готово)."""
    if metric == METRIC_REQUESTS:
        return 1.0
    if metric == METRIC_TOKENS:
        return float(request.est_tokens)
    raise ValueError(f"неизвестная метрика нагрузки: {metric!r}")


# ---------------------------------------------------------------- стратегии без состояния реплики


def least_loaded(replicas: Sequence[ReplicaView], metric: str = METRIC_REQUESTS) -> str:
    # TODO: среди готовых реплик (ready_views) вернуть id реплики с наименьшим v.load(metric);
    #       при равенстве нагрузки — реплика с наименьшим replica_id.
    ...


class RoundRobin:
    name = "round_robin"

    def __init__(self) -> None:
        self._cursor = 0

    def pick(self, request: LbRequest, replicas: Sequence[ReplicaView]) -> str:
        # TODO: взять готовые реплики (ready_views, они уже отсортированы по id), вернуть
        #       ready[self._cursor % len(ready)] и сдвинуть курсор на 1. Нагрузку не смотреть.
        ...


class LeastOutstanding:
    name = "least_outstanding"

    def __init__(self, metric: str = METRIC_REQUESTS) -> None:
        if metric not in METRICS:
            raise ValueError(f"metric должен быть одним из {METRICS}")
        self.metric = metric

    def pick(self, request: LbRequest, replicas: Sequence[ReplicaView]) -> str:
        # TODO: вернуть least_loaded(replicas, self.metric)
        ...


class PowerOfTwoChoices:
    name = "power_of_two"

    def __init__(self, rng: random.Random | None = None, metric: str = METRIC_REQUESTS) -> None:
        if metric not in METRICS:
            raise ValueError(f"metric должен быть одним из {METRICS}")
        self._rng = rng if rng is not None else random.Random(0)
        self.metric = metric

    def pick(self, request: LbRequest, replicas: Sequence[ReplicaView]) -> str:
        # TODO: готовые реплики (ready_views); если она одна — вернуть её. Иначе выбрать ДВЕ разные
        #       случайные через self._rng.sample(ready, 2) и вернуть менее загруженную по
        #       v.load(self.metric) (при равенстве — с меньшим replica_id).
        ...


# ---------------------------------------------------------------- consistent hashing с ограничением нагрузки


def stable_hash(text: str) -> int:
    """64-битный хэш, одинаковый в любом процессе (готово; встроенный hash() для этого не годится)."""
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")


class HashRing:
    def __init__(self, nodes: Iterable[str], *, vnodes: int = DEFAULT_VNODES) -> None:
        # TODO: names = отсортированные уникальные nodes. Пусто -> ValueError; vnodes < 1 -> ValueError.
        #       Сохранить self.vnodes и self._nodes = tuple(names).
        #       Построить кольцо: для каждой реплики vnodes точек с хэшем stable_hash(f"{node}#{i}"),
        #       отсортировать точки по (хэш, имя реплики); сохранить self._hashes (хэши) и
        #       self._owners (имена) в одном порядке — по ним удобно искать через bisect.
        self.vnodes = vnodes
        self._nodes: tuple[str, ...] = ()
        self._hashes: list[int] = []
        self._owners: list[str] = []

    @property
    def nodes(self) -> tuple[str, ...]:
        return self._nodes

    def walk(self, key: str) -> Iterator[str]:
        # TODO: найти первую точку кольца с хэшем >= stable_hash(key) (bisect_left; за концом списка
        #       кольцо замыкается на начало) и идти по кругу, отдавая каждую реплику ровно один раз
        #       в порядке первого появления. Остановиться, когда отданы все реплики.
        #       Это генератор: используйте yield.
        raise NotImplementedError
        yield  # делает функцию генератором; после реализации эту строку можно убрать

    def primary(self, key: str) -> str:
        return next(self.walk(key))


class PrefixAffinity:
    name = "prefix_affinity"

    def __init__(
        self,
        *,
        load_factor: float = DEFAULT_LOAD_FACTOR,
        metric: str = METRIC_REQUESTS,
        vnodes: int = DEFAULT_VNODES,
    ) -> None:
        if load_factor < 1.0:
            raise ValueError("load_factor должен быть >= 1.0")
        if metric not in METRICS:
            raise ValueError(f"metric должен быть одним из {METRICS}")
        self.load_factor = load_factor
        self.metric = metric
        self.vnodes = vnodes
        self.overflows = 0  # сколько раз запрос ушёл не на «свою» реплику из-за ограничения нагрузки
        self._rings: dict[frozenset[str], HashRing] = {}

    def _ring(self, nodes: frozenset[str]) -> HashRing:
        ring = self._rings.get(nodes)
        if ring is None:
            ring = HashRing(nodes, vnodes=self.vnodes)
            self._rings[nodes] = ring
        return ring

    def pick(self, request: LbRequest, replicas: Sequence[ReplicaView]) -> str:
        # TODO: 1) ready = ready_views(replicas).
        #       2) Нет prefix_key — вернуть least_loaded(ready, self.metric).
        #       3) loads = {replica_id: load(metric)}, cost = request_cost(request, metric).
        #          Предел нагрузки: bound = ceil(load_factor * (sum(loads) + cost) / len(ready) - 1e-9).
        #       4) ring = self._ring(frozenset(loads)); идти по ring.walk(prefix_key) и вернуть первую
        #          реплику, у которой loads[rid] + cost <= bound.
        #       5) Если вернули не первую реплику кольца — self.overflows += 1.
        #       6) Если не подошла ни одна (бывает при метрике tokens) — self.overflows += 1 и
        #          least_loaded(ready, self.metric).
        ...


# ---------------------------------------------------------------- модель prefix cache реплики


class PrefixCacheModel:
    """Упрощённый prefix cache: для ключа помним, сколько токенов его префикса посчитано. LRU по ключам."""

    def __init__(self, capacity_tokens: int) -> None:
        if capacity_tokens < 1:
            raise ValueError("capacity_tokens должно быть >= 1")
        self.capacity_tokens = capacity_tokens
        self._items: OrderedDict[str, int] = OrderedDict()

    @property
    def used_tokens(self) -> int:
        return sum(self._items.values())

    def __contains__(self, key: object) -> bool:
        return key in self._items

    def lookup(self, key: str | None, prefix_tokens: int) -> int:
        # TODO: ключа нет (или key is None) — 0. Иначе отметить ключ как недавно использованный
        #       (self._items.move_to_end) и вернуть min(сохранённые токены, prefix_tokens).
        ...

    def store(self, key: str | None, tokens: int) -> None:
        # TODO: key is None или tokens <= 0 — ничего не делать. Иначе записать для ключа
        #       min(max(tokens, уже сохранённое), capacity_tokens) (запись не уменьшается),
        #       отметить ключ как самый свежий и, пока self.used_tokens > capacity_tokens,
        #       вытеснять самый давний ключ: self._items.popitem(last=False).
        ...


# ---------------------------------------------------------------- симуляция (готово)


@dataclass(frozen=True)
class ReplicaConfig:
    slots: int = 4  # запросов, которые реплика обслуживает одновременно; остальные ждут в очереди
    prefill_tokens_per_s: float = 3000.0
    decode_s_per_token: float = 0.02
    cache_capacity_tokens: int = 60_000


@dataclass(frozen=True)
class WorkloadConfig:
    duration_s: float = 180.0
    rps: float = 2.4
    conversations: int = 24
    system_prompt_tokens: int = 1500
    turn_tokens: int = 300
    max_context_tokens: int = 12_000
    heavy_share: float = 0.05
    heavy_every: int = 0  # > 0: каждый heavy_every-й запрос тяжёлый (худший случай для round-robin)
    heavy_prompt_tokens: int = 20_000
    heavy_output_tokens: int = 300
    seed: int = 7


def make_workload(config: WorkloadConfig | None = None) -> list[LbRequest]:
    """Диалоги с растущей историей плюс редкие тяжёлые запросы без префикса (готово, детерминировано по seed)."""
    cfg = config or WorkloadConfig()
    rng = random.Random(cfg.seed)
    history = [cfg.system_prompt_tokens] * cfg.conversations
    requests: list[LbRequest] = []
    t = 0.0
    while True:
        t += rng.expovariate(cfg.rps)
        if t > cfg.duration_s:
            break
        n = len(requests)
        heavy = (n % cfg.heavy_every == cfg.heavy_every - 1) if cfg.heavy_every > 0 else rng.random() < cfg.heavy_share
        if heavy:
            requests.append(
                LbRequest(f"heavy-{n}", t, cfg.heavy_prompt_tokens, cfg.heavy_output_tokens)
            )
            continue
        conv = rng.randrange(cfg.conversations)
        new = rng.randint(cfg.turn_tokens // 2, cfg.turn_tokens * 3 // 2)
        output = rng.randint(80, 200)
        if history[conv] + new + output > cfg.max_context_tokens:
            history[conv] = cfg.system_prompt_tokens
        prefix = history[conv]
        prompt = prefix + new
        requests.append(LbRequest(f"q-{n}", t, prompt, output, prefix_key=f"conv-{conv}", prefix_tokens=prefix))
        history[conv] = prompt + output
    return requests


@dataclass(frozen=True)
class RequestRecord:
    request_id: str
    replica_id: str
    arrival_s: float
    start_s: float
    ttft_s: float
    end_s: float
    prompt_tokens: int
    cached_tokens: int
    service_s: float  # сколько секунд слот реплики был занят этим запросом


def simulate_fleet(
    requests: Sequence[LbRequest],
    balancer: Balancer,
    *,
    replicas: int | Sequence[str] = 3,
    config: ReplicaConfig | None = None,
) -> list[RequestRecord]:
    """Дискретно-событийная симуляция флота на виртуальном времени (готово).

    Запросы обрабатываются по порядку прибытия. В момент прибытия балансировщик видит
    outstanding реплик (запросы, которые ещё не завершились). Реплика — FIFO-очередь
    с `slots` параллельными слотами; prefill считает только токены, которых нет в кэше."""
    cfg = config or ReplicaConfig()
    ids = [f"vllm-{i}" for i in range(replicas)] if isinstance(replicas, int) else list(replicas)
    slots: dict[str, list[float]] = {rid: [0.0] * cfg.slots for rid in ids}
    inflight: dict[str, list[tuple[float, int]]] = {rid: [] for rid in ids}
    caches = {rid: PrefixCacheModel(cfg.cache_capacity_tokens) for rid in ids}
    records: list[RequestRecord] = []
    for req in sorted(requests, key=lambda r: (r.arrival_s, r.request_id)):
        views = []
        for rid in ids:
            inflight[rid] = [(end, tok) for end, tok in inflight[rid] if end > req.arrival_s]
            views.append(
                ReplicaView(rid, outstanding=len(inflight[rid]), outstanding_tokens=sum(t for _, t in inflight[rid]))
            )
        chosen = balancer.pick(req, views)
        if chosen not in slots:
            raise ValueError(f"балансировщик вернул неизвестную реплику {chosen!r}")
        free = slots[chosen]
        idx = min(range(len(free)), key=free.__getitem__)
        start = max(req.arrival_s, free[idx])
        cached = caches[chosen].lookup(req.prefix_key, req.prefix_tokens)
        prefill_s = (req.prompt_tokens - cached) / cfg.prefill_tokens_per_s
        service = prefill_s + req.output_tokens * cfg.decode_s_per_token
        end = start + service
        free[idx] = end
        inflight[chosen].append((end, req.est_tokens))
        caches[chosen].store(req.prefix_key, req.est_tokens)
        records.append(
            RequestRecord(req.request_id, chosen, req.arrival_s, start, start - req.arrival_s + prefill_s, end,
                          req.prompt_tokens, cached, service)
        )
    return records


# ---------------------------------------------------------------- отчёт


@dataclass(frozen=True)
class StrategyReport:
    name: str
    requests: int
    ttft_p50_s: float
    ttft_p95_s: float
    imbalance: float  # max / mean по занятости реплик (1.0 — идеально ровно)
    hit_ratio: float  # доля токенов промпта, взятых из prefix cache
    requests_per_replica: Mapping[str, int] = field(default_factory=dict)
    busy_s_per_replica: Mapping[str, float] = field(default_factory=dict)


def percentile(values: Sequence[float], pct: float) -> float:
    """Перцентиль с линейной интерполяцией, pct в [0, 100] (готово). Пустой список — 0.0."""
    if not values:
        return 0.0
    ordered = sorted(values)
    pos = (len(ordered) - 1) * pct / 100.0
    lo = math.floor(pos)
    hi = math.ceil(pos)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def load_imbalance(loads: Iterable[float]) -> float:
    # TODO: max / mean по значениям. Пустой набор или нулевое среднее — 1.0.
    ...


def summarize_run(name: str, records: Sequence[RequestRecord], replica_ids: Sequence[str]) -> StrategyReport:
    # TODO: собрать StrategyReport:
    #       requests_per_replica и busy_s_per_replica — по ВСЕМ replica_ids (у молчавших реплик 0 и 0.0),
    #       busy = сумма service_s записей реплики; imbalance = load_imbalance(busy.values());
    #       ttft_p50_s / ttft_p95_s = percentile(ttft_s записей, 50 / 95);
    #       hit_ratio = сумма cached_tokens / сумма prompt_tokens (нет записей — 0.0).
    ...


def compare_balancers(
    requests: Sequence[LbRequest],
    balancers: Sequence[Balancer],
    *,
    replicas: int = 3,
    config: ReplicaConfig | None = None,
) -> dict[str, StrategyReport]:
    """Прогнать один и тот же трафик через каждую стратегию (готово)."""
    ids = [f"vllm-{i}" for i in range(replicas)]
    return {
        b.name: summarize_run(b.name, simulate_fleet(requests, b, replicas=ids, config=config), ids)
        for b in balancers
    }
