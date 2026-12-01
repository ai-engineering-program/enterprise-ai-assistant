from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from app.llm.kv_cache import GIB, ModelConfig
from app.llm.quantization import FORMATS
from app.scaling.gpu_planner import GpuSpec

__all__ = [
    "PROCESS_OVERHEAD_GIB",
    "DEFAULT_UTILIZATION",
    "MIG_LAYOUTS",
    "MIG_CAPABLE",
    "REASON_TOO_LARGE",
    "REASON_NO_FP8",
    "REASON_NO_CAPACITY",
    "ModelSpec",
    "AdapterSpec",
    "Footprint",
    "Item",
    "Slot",
    "CardPlan",
    "PlacementResult",
    "PoolReport",
    "SwitchReport",
    "weights_gib",
    "kv_reserve_gib",
    "model_footprint",
    "build_items",
    "slot_capacities",
    "first_fit_decreasing",
    "one_per_card",
    "summarize",
    "compare_strategies",
    "simulate_switching",
    "make_traffic",
    "estimate_load_s",
]

# Накладные расходы одного процесса inference-сервера на карте: CUDA-контекст, активации, буферы.
PROCESS_OVERHEAD_GIB = 2.0
# Доля памяти карты (или раздела), которую разрешено занять (аналог gpu_memory_utilization).
DEFAULT_UTILIZATION = 0.9

# УСЛОВНЫЕ раскладки MIG: размеры разделов в ГиБ. Реальные профили, их число и допустимые комбинации
# зависят от карты и драйвера — сверяйтесь с документацией вендора; полезная память раздела
# в реальности чуть меньше номинала. Здесь важен принцип: жёсткие изолированные куски памяти.
MIG_LAYOUTS: dict[str, tuple[float, ...]] = {
    "2x40": (40.0, 40.0),
    "3x20": (20.0, 20.0, 20.0),
    "7x10": (10.0,) * 7,
}
# Условное допущение примера: разделы MIG есть только у карт классов A100/H100.
MIG_CAPABLE = frozenset({"a100_80g_pcie", "a100_80g_nvlink", "h100_80g_pcie", "h100_80g_nvlink"})

REASON_TOO_LARGE = "too_large"  # не помещается даже на пустую карту (или в пустой раздел)
REASON_NO_FP8 = "fp8_unsupported"  # нужен fp8, а карта его не поддерживает
REASON_NO_CAPACITY = "no_capacity"  # достигнут предел числа карт


# ---------------------------------------------------------------- готовые структуры данных


@dataclass(frozen=True)
class ModelSpec:
    """Базовая модель, которую нужно разместить. Готовый класс, менять не нужно."""

    name: str
    model: ModelConfig
    fmt: str = "fp16"
    concurrency: int = 8  # целевое число одновременных последовательностей
    context_tokens: int = 4096
    replicas: int = 1  # число независимых копий (отказоустойчивость, пропускная способность)
    kv_bytes_per_elem: float = 2.0

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("пустое имя модели")
        if self.fmt not in FORMATS:
            raise ValueError(f"неизвестный формат весов: {self.fmt}")
        if self.concurrency < 1 or self.context_tokens < 1 or self.replicas < 1:
            raise ValueError("concurrency, context_tokens и replicas должны быть >= 1")
        if self.kv_bytes_per_elem <= 0:
            raise ValueError("kv_bytes_per_elem должно быть положительным")

    @property
    def requires_fp8(self) -> bool:
        return FORMATS[self.fmt].family == "fp8"


@dataclass(frozen=True)
class AdapterSpec:
    """LoRA-адаптер к базовой модели ModelSpec.name == base."""

    name: str
    base: str
    size_gib: float

    def __post_init__(self) -> None:
        if not self.name.strip() or not self.base.strip():
            raise ValueError("пустое имя адаптера или базовой модели")
        if not self.size_gib > 0:
            raise ValueError("size_gib должно быть положительным")


@dataclass(frozen=True)
class Footprint:
    weights_gib: float
    kv_gib: float
    overhead_gib: float
    adapters_gib: float = 0.0

    @property
    def total_gib(self) -> float:
        return self.weights_gib + self.kv_gib + self.overhead_gib + self.adapters_gib


@dataclass(frozen=True)
class Item:
    """Единица размещения: один процесс inference-сервера с моделью (и, возможно, адаптерами)."""

    name: str
    memory_gib: float
    requires_fp8: bool = False
    spread_group: str | None = None  # элементы одной группы нельзя ставить на одну карту


@dataclass
class Slot:
    """Место для элементов: вся карта целиком или один раздел MIG."""

    capacity_gib: float
    exclusive: bool = False  # раздел MIG: не больше одного элемента
    items: list[Item] = field(default_factory=list)

    @property
    def used_gib(self) -> float:
        return sum(i.memory_gib for i in self.items)

    @property
    def free_gib(self) -> float:
        return self.capacity_gib - self.used_gib


@dataclass
class CardPlan:
    index: int
    slots: list[Slot]

    @property
    def items(self) -> list[Item]:
        return [i for s in self.slots for i in s.items]

    @property
    def used_gib(self) -> float:
        return sum(s.used_gib for s in self.slots)


@dataclass(frozen=True)
class PlacementResult:
    gpu: GpuSpec
    cards: tuple[CardPlan, ...]
    unplaced: tuple[tuple[str, str], ...] = ()  # (имя элемента, причина REASON_*)

    @property
    def n_cards(self) -> int:
        return len(self.cards)

    def assignments(self) -> dict[str, int]:
        """Имя элемента -> номер карты: из этой таблицы собирается реестр бэкендов."""
        return {i.name: c.index for c in self.cards for i in c.items}


@dataclass(frozen=True)
class PoolReport:
    strategy: str
    cards: int
    used_gib: float
    memory_utilization: float  # занято / (карт * память карты)
    cost_per_hour_rub: float
    unplaced: tuple[str, ...]


@dataclass(frozen=True)
class SwitchReport:
    requests: int
    cold_loads: int
    evictions: int
    cold_rate: float  # cold_loads / requests
    load_seconds_total: float
    mean_penalty_s: float  # load_seconds_total / requests


# ---------------------------------------------------------------- задание 1: память и упаковка


def weights_gib(model: ModelConfig, fmt: str) -> float:
    # TODO: n_params * bits_per_weight / 8 / GIB, биты берутся из FORMATS[fmt]
    # TODO: неизвестный fmt -> ValueError
    ...


def kv_reserve_gib(
    model: ModelConfig,
    *,
    concurrency: int,
    context_tokens: int,
    kv_bytes_per_elem: float = 2.0,
) -> float:
    # TODO: резерв KV cache под целевую конкурентность:
    #       2 * n_layers * n_kv_heads * head_dim * kv_bytes_per_elem * concurrency * context_tokens / GIB
    # TODO: ValueError при concurrency < 1, context_tokens < 1, kv_bytes_per_elem <= 0
    ...


def model_footprint(
    spec: ModelSpec,
    adapters: Sequence[AdapterSpec] = (),
    *,
    overhead_gib: float = PROCESS_OVERHEAD_GIB,
) -> Footprint:
    # TODO: Footprint(веса, резерв KV, overhead, сумма размеров адаптеров)
    # TODO: ValueError при overhead_gib < 0 или если у какого-то адаптера base != spec.name
    ...


def build_items(
    models: Sequence[ModelSpec],
    adapters: Sequence[AdapterSpec] = (),
    *,
    multi_lora: bool,
    overhead_gib: float = PROCESS_OVERHEAD_GIB,
) -> list[Item]:
    # TODO: ValueError: повторяющиеся имена моделей; адаптер ссылается на неизвестную модель
    # TODO: multi_lora=True: один процесс на каждую копию модели; в него загружены ВСЕ её адаптеры
    #       (память = model_footprint(spec, её адаптеры).total_gib)
    # TODO: multi_lora=False: база без адаптеров (model_footprint(spec)) и ОТДЕЛЬНЫЙ процесс на каждый
    #       адаптер: model_footprint(база, [этот адаптер]) — полная копия базы
    # TODO: replicas > 1 -> копии получают имена f"{имя}#{i}" (i с 0) и spread_group = исходное имя;
    #       у адаптеров-процессов число копий и spread_group берутся от базовой модели;
    #       replicas == 1 -> имя без суффикса, spread_group = None
    # TODO: requires_fp8 элемента = spec.requires_fp8 его базовой модели
    # Порядок результата не важен: first_fit_decreasing сам отсортирует.
    ...


def slot_capacities(
    gpu: GpuSpec,
    mig_layout: str | None = None,
    utilization: float = DEFAULT_UTILIZATION,
) -> tuple[float, ...]:
    # TODO: utilization вне (0, 1] -> ValueError
    # TODO: mig_layout is None -> одна ёмкость gpu.memory_gib * utilization
    # TODO: mig_layout не из MIG_LAYOUTS или gpu.name не из MIG_CAPABLE -> ValueError
    # TODO: иначе ёмкость каждого раздела = размер раздела * utilization
    ...


def first_fit_decreasing(
    items: Sequence[Item],
    gpu: GpuSpec,
    *,
    utilization: float = DEFAULT_UTILIZATION,
    mig_layout: str | None = None,
    max_cards: int | None = None,
) -> PlacementResult:
    # TODO: ValueError при повторяющихся именах элементов или max_cards < 1
    # TODO: порядок обработки: по убыванию memory_gib, при равенстве — по имени
    # TODO: для элемента с requires_fp8 на карте без supports_fp8 -> в unplaced с REASON_NO_FP8
    # TODO: перебирать уже открытые карты по порядку открытия, внутри карты — слоты по порядку;
    #       слот подходит, если элемент помещается в free_gib (допуск 1e-9), слот MIG (exclusive) пуст
    #       и на карте нет элемента с той же spread_group (если она задана)
    # TODO: ни один слот не подошёл: если элемент не помещается в ПУСТУЮ карту (ни в один её слот) ->
    #       unplaced с REASON_TOO_LARGE; иначе если уже открыто max_cards карт -> REASON_NO_CAPACITY;
    #       иначе открыть новую карту (слоты = slot_capacities, exclusive=True для MIG)
    # TODO: карты без элементов в результат не попадают; unplaced хранить в порядке обработки
    ...


# ---------------------------------------------------------------- задание 2: сравнение и переключение


def one_per_card(
    items: Sequence[Item],
    gpu: GpuSpec,
    *,
    utilization: float = DEFAULT_UTILIZATION,
    max_cards: int | None = None,
) -> PlacementResult:
    # TODO: «одна модель — одна карта»: каждый элемент на собственной карте с одним слотом
    #       ёмкостью gpu.memory_gib * utilization, карты нумеруются с 0 в порядке имён элементов
    # TODO: ValueError при повторяющихся именах, max_cards < 1, utilization вне (0, 1]
    # TODO: REASON_NO_FP8 / REASON_TOO_LARGE как в first_fit_decreasing; после max_cards карт -> REASON_NO_CAPACITY
    ...


def summarize(strategy: str, result: PlacementResult) -> PoolReport:
    # TODO: cards = число карт; used_gib = сумма memory_gib размещённых элементов
    # TODO: memory_utilization = used_gib / (cards * gpu.memory_gib); 0.0 без карт
    # TODO: cost_per_hour_rub = cards * gpu.price_rub_per_hour; unplaced — имена из result.unplaced
    ...


def compare_strategies(
    models: Sequence[ModelSpec],
    adapters: Sequence[AdapterSpec],
    gpu: GpuSpec,
    *,
    utilization: float = DEFAULT_UTILIZATION,
    mig_layout: str | None = None,
    max_cards: int | None = None,
) -> dict[str, PoolReport]:
    # TODO: вернуть словарь из трёх отчётов с ключами (в этом порядке):
    #   "one_per_card" — build_items(multi_lora=False) + one_per_card
    #   "packed"       — build_items(multi_lora=False) + first_fit_decreasing (процесс на модель и на адаптер)
    #   "multi_lora"   — build_items(multi_lora=True) + first_fit_decreasing
    # TODO: mig_layout и max_cards передаются в first_fit_decreasing; one_per_card получает только max_cards
    ...


def simulate_switching(
    requests: Sequence[str],
    sizes_gib: Mapping[str, float],
    load_s: Mapping[str, float],
    *,
    capacity_gib: float,
) -> SwitchReport:
    # TODO: на карте одновременно загружены модели суммарным размером <= capacity_gib; вытеснение — LRU
    # TODO: запрос к загруженной модели: «обновить» её давность; к незагруженной — холодная загрузка:
    #       cold_loads += 1, load_seconds_total += load_s[модель]; пока не хватает места, вытеснять
    #       самую давнюю модель (evictions += 1), затем загрузить. Карта в начале пуста
    # TODO: ValueError: capacity_gib <= 0; запрошенной модели нет в sizes_gib или load_s;
    #       размер модели больше capacity_gib
    # TODO: пустой список запросов -> нулевой отчёт (cold_rate = mean_penalty_s = 0.0)
    ...


# ---------------------------------------------------------------- готовые помощники


def make_traffic(
    weights: Mapping[str, float],
    n: int,
    rng: random.Random,
    *,
    stickiness: float = 0.0,
) -> list[str]:
    """Профиль трафика: n запросов к моделям/тенантам с заданными весами.

    stickiness — вероятность повторить предыдущую модель (сессии клиента идут подряд).
    Готовая функция, менять не нужно.
    """
    if n < 0:
        raise ValueError("n не может быть отрицательным")
    if not weights or any(w <= 0 for w in weights.values()):
        raise ValueError("веса должны быть положительными")
    if not 0.0 <= stickiness < 1.0:
        raise ValueError("stickiness должно быть в [0, 1)")
    names = list(weights)
    probs = [weights[k] for k in names]
    out: list[str] = []
    for _ in range(n):
        if out and rng.random() < stickiness:
            out.append(out[-1])
        else:
            out.append(rng.choices(names, weights=probs, k=1)[0])
    return out


def estimate_load_s(size_gib: float, *, read_gib_s: float = 2.0, init_s: float = 15.0) -> float:
    """Грубая оценка холодной загрузки: чтение весов с диска/сети плюс инициализация процесса."""
    if size_gib < 0 or read_gib_s <= 0 or init_s < 0:
        raise ValueError("некорректные параметры загрузки")
    return size_gib / read_gib_s + init_s
