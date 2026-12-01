from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "PHASE_PROVISION",
    "PHASE_IMAGE_PULL",
    "PHASE_WEIGHTS_FETCH",
    "PHASE_GPU_LOAD",
    "PHASE_COMPILE",
    "PHASE_WARMUP",
    "PHASES",
    "KIND_IN_IMAGE",
    "KIND_SHARED_VOLUME",
    "KIND_OBJECT_STORE",
    "KIND_NODE_CACHE",
    "KINDS",
    "COMPLEXITY",
    "ReplicaProfile",
    "NodeProfile",
    "DeliveryStrategy",
    "ColdStartReport",
    "transfer_s",
    "download_rate_gib_s",
    "image_pull_gib",
    "load_rate_gib_s",
    "weights_fetch_s",
    "phase_times",
    "cold_start",
    "compare_strategies",
    "choose_strategy",
    "rollout_duration_s",
    "story_replica",
    "story_node",
    "default_candidates",
]

# Фазы холодного старта в порядке выполнения (порядок важен: от него зависят ничьи в bottleneck).
PHASE_PROVISION = "provision"          # появление GPU-ноды (0, если нода уже есть)
PHASE_IMAGE_PULL = "image_pull"        # скачивание и распаковка слоёв образа
PHASE_WEIGHTS_FETCH = "weights_fetch"  # доставка весов на локальный диск ноды
PHASE_GPU_LOAD = "gpu_load"            # запуск процесса + загрузка весов в память GPU
PHASE_COMPILE = "compile"              # компиляция и CUDA graphs
PHASE_WARMUP = "warmup"                # прогрев: первые запросы, prefix cache
PHASES = (
    PHASE_PROVISION,
    PHASE_IMAGE_PULL,
    PHASE_WEIGHTS_FETCH,
    PHASE_GPU_LOAD,
    PHASE_COMPILE,
    PHASE_WARMUP,
)

# Способы доставки весов.
KIND_IN_IMAGE = "in_image"            # веса запечены в образ
KIND_SHARED_VOLUME = "shared_volume"  # общий том (PVC, NFS): читаем прямо при загрузке в GPU
KIND_OBJECT_STORE = "object_store"    # объектное хранилище: параллельная загрузка на локальный диск
KIND_NODE_CACHE = "node_cache"        # локальный кэш ноды (предзагрузка DaemonSet'ом); при промахе — как object_store
KINDS = (KIND_IN_IMAGE, KIND_SHARED_VOLUME, KIND_OBJECT_STORE, KIND_NODE_CACHE)

# Условная операционная сложность способа (меньше — проще в эксплуатации): нужна, чтобы при равенстве
# по времени старта выбирать более простой способ.
COMPLEXITY = {
    KIND_IN_IMAGE: 0,
    KIND_SHARED_VOLUME: 1,
    KIND_OBJECT_STORE: 2,
    KIND_NODE_CACHE: 3,
}

_EPS = 1e-9


def _positive(value: float) -> bool:
    return math.isfinite(value) and value > 0


def _non_negative(value: float) -> bool:
    return math.isfinite(value) and value >= 0


@dataclass(frozen=True)
class ReplicaProfile:
    image_gib: float           # размер образа БЕЗ весов (CUDA, Python, vLLM, код)
    weights_gib: float         # размер весов модели
    runtime_init_s: float = 20.0  # запуск процесса, импорт библиотек, CUDA-контекст
    compile_s: float = 0.0     # компиляция и построение CUDA graphs
    warmup_s: float = 0.0      # прогрев после загрузки

    def __post_init__(self) -> None:
        # TODO: ValueError, если image_gib или weights_gib <= 0 или не конечны;
        #       runtime_init_s, compile_s, warmup_s < 0 или не конечны
        ...


@dataclass(frozen=True)
class NodeProfile:
    registry_gib_s: float      # эффективная скорость скачивания и распаковки образа
    network_gib_s: float       # пропускная способность сети ноды к хранилищу и тому
    disk_gib_s: float          # скорость локального диска ноды (чтение и запись)
    gpu_copy_gib_s: float      # скорость копирования весов из памяти хоста в GPU
    stream_gib_s: float        # скорость одного потока загрузки из объектного хранилища
    volume_gib_s: float        # суммарная пропускная способность общего тома (на все реплики вместе)
    provision_s: float = 0.0   # сколько ждать новую GPU-ноду (0 — нода уже есть)
    image_cached_gib: float = 0.0  # сколько гибибайт образа уже лежит на ноде (общие слои)
    weights_cached: bool = False   # веса уже лежат в локальном кэше ноды (предзагрузка)
    concurrent_starts: int = 1     # сколько реплик стартуют одновременно и делят общий том

    def __post_init__(self) -> None:
        # TODO: ValueError, если registry_gib_s, network_gib_s, disk_gib_s, gpu_copy_gib_s, stream_gib_s,
        #       volume_gib_s <= 0 или не конечны; provision_s, image_cached_gib < 0 или не конечны;
        #       concurrent_starts < 1
        ...


@dataclass(frozen=True)
class DeliveryStrategy:
    name: str
    kind: str
    streams: int = 1           # число параллельных потоков загрузки (для object_store и промаха node_cache)
    streaming: bool = False    # потоковая загрузка: перенос в GPU идёт, пока скачивание ещё продолжается

    def __post_init__(self) -> None:
        # TODO: ValueError, если name пустое или из одних пробелов; kind не из KINDS; streams < 1
        ...


@dataclass(frozen=True)
class ColdStartReport:
    strategy: DeliveryStrategy
    phases: dict[str, float]   # секунды по фазам; ключи — PHASES в порядке PHASES

    @property
    def total_s(self) -> float:
        # TODO: сумма времён всех фаз
        ...

    @property
    def bottleneck(self) -> str:
        # TODO: имя фазы с наибольшим временем; при равенстве — та, что раньше в PHASES
        ...

    def share(self, phase: str) -> float:
        # TODO: доля фазы в общем времени (0..1). Неизвестная фаза -> ValueError; total_s == 0 -> 0.0
        ...


def transfer_s(size_gib: float, rate_gib_s: float) -> float:
    # TODO: время передачи size_gib со скоростью rate_gib_s, секунды.
    #       size_gib < 0 или не конечен, rate_gib_s <= 0 или не конечна -> ValueError; size_gib == 0 -> 0.0
    ...


def download_rate_gib_s(node: NodeProfile, streams: int) -> float:
    # TODO: скорость загрузки весов из объектного хранилища на локальный диск:
    #       min(streams * stream_gib_s, network_gib_s, disk_gib_s) — потоки масштабируют скорость
    #       до потолка сети, а запись упирается в диск. streams < 1 -> ValueError
    ...


def image_pull_gib(replica: ReplicaProfile, node: NodeProfile, strategy: DeliveryStrategy) -> float:
    # TODO: сколько гибибайт нужно скачать при pull: образ (+ веса, если kind == in_image)
    #       минус уже лежащее на ноде (node.image_cached_gib); не меньше нуля
    ...


def load_rate_gib_s(node: NodeProfile, strategy: DeliveryStrategy) -> float:
    # TODO: скорость, с которой веса попадают в GPU, откуда их читает загрузчик:
    #       in_image, object_store, node_cache -> min(disk_gib_s, gpu_copy_gib_s)  (читаем с локального диска);
    #       shared_volume -> min(network_gib_s, volume_gib_s / concurrent_starts, gpu_copy_gib_s)  (читаем по сети,
    #       общий том делится между одновременно стартующими репликами)
    ...


def weights_fetch_s(replica: ReplicaProfile, node: NodeProfile, strategy: DeliveryStrategy) -> float:
    # TODO: фаза «доставка весов на локальный диск»:
    #       in_image и shared_volume -> 0.0 (веса уже в образе или читаются прямо с тома);
    #       object_store -> transfer_s(weights_gib, download_rate_gib_s(node, strategy.streams));
    #       node_cache -> 0.0, если node.weights_cached, иначе как object_store (промах кэша)
    ...


def phase_times(
    replica: ReplicaProfile, node: NodeProfile, strategy: DeliveryStrategy
) -> dict[str, float]:
    # TODO: время каждой фазы, словарь с ключами PHASES в порядке PHASES.
    #       provision = node.provision_s
    #       image_pull = transfer_s(image_pull_gib(...), node.registry_gib_s)
    #       weights_fetch = weights_fetch_s(...)
    #       gpu_load = runtime_init_s + L, где raw = transfer_s(weights_gib, load_rate_gib_s(...));
    #                  L = raw при streaming == False, иначе max(0, raw - weights_fetch)
    #                  (потоковая загрузка прячет перенос в GPU за скачиванием)
    #       compile = replica.compile_s;  warmup = replica.warmup_s
    ...


def cold_start(
    replica: ReplicaProfile, node: NodeProfile, strategy: DeliveryStrategy
) -> ColdStartReport:
    # TODO: ColdStartReport(strategy, phase_times(...))
    ...


def compare_strategies(
    replica: ReplicaProfile, node: NodeProfile, strategies: Iterable[DeliveryStrategy]
) -> dict[str, ColdStartReport]:
    # TODO: словарь «имя стратегии -> отчёт» в порядке следования. Повторяющееся имя -> ValueError
    ...


def choose_strategy(
    replica: ReplicaProfile,
    node: NodeProfile,
    target_s: float,
    candidates: Iterable[DeliveryStrategy],
) -> ColdStartReport | None:
    # TODO: выбрать стратегию под целевое время холодного старта.
    #       Из кандидатов с total_s <= target_s (+ _EPS) взять минимум по ключу
    #       (COMPLEXITY[kind], total_s, name) и вернуть её отчёт; подходящих нет -> None.
    #       target_s <= 0 или не конечна, пустой список кандидатов -> ValueError
    ...


def rollout_duration_s(total_s: float, replicas: int, parallel: int) -> float:
    # TODO: сколько длится выкатка (или откат) replicas реплик, если одновременно стартуют parallel реплик
    #       и каждая тратит total_s: ceil(replicas / parallel) * total_s.
    #       total_s < 0 или не конечно, replicas < 1, parallel < 1 -> ValueError
    ...


def story_replica(warmup_s: float = 0.0) -> ReplicaProfile:
    """Инцидент урока: образ 8 ГиБ без весов, веса около 30 ГиБ, 2 минуты на CUDA graphs. Цифры условные."""
    return ReplicaProfile(
        image_gib=8.0, weights_gib=30.0, runtime_init_s=20.0, compile_s=120.0, warmup_s=warmup_s
    )


def story_node() -> NodeProfile:
    """Нода из инцидента: медленный реестр, сетевой диск (около 0,19 ГиБ/с), сеть около 1 ГиБ/с. Цифры условные."""
    return NodeProfile(
        registry_gib_s=0.07,
        network_gib_s=1.0,
        disk_gib_s=0.19,
        gpu_copy_gib_s=12.0,
        stream_gib_s=0.1,
        volume_gib_s=2.0,
    )


def default_candidates() -> tuple[DeliveryStrategy, ...]:
    """Пять способов, которые сравнивает урок."""
    return (
        DeliveryStrategy("in_image", KIND_IN_IMAGE),
        DeliveryStrategy("shared_volume", KIND_SHARED_VOLUME),
        DeliveryStrategy("object_store", KIND_OBJECT_STORE, streams=8),
        DeliveryStrategy("object_store_streaming", KIND_OBJECT_STORE, streams=8, streaming=True),
        DeliveryStrategy("node_cache", KIND_NODE_CACHE, streams=8, streaming=True),
    )
