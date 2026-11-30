from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

__all__ = [
    "GIB",
    "DEFAULT_BLOCK_SIZE",
    "BYTES_FP16",
    "BYTES_FP8",
    "ModelConfig",
    "LLAMA3_8B",
    "LLAMA3_70B",
    "LLAMA2_7B_MHA",
    "OutOfBlocksError",
    "MemoryPlan",
    "AllocationComparison",
    "weights_bytes",
    "kv_bytes_per_token",
    "kv_budget_bytes",
    "blocks_for_tokens",
    "max_concurrent_sequences",
    "max_context_len",
    "plan_memory",
    "fragmentation",
    "naive_reserved_tokens",
    "paged_reserved_tokens",
    "compare_allocation",
    "BlockAllocator",
]

GIB = 2**30
DEFAULT_BLOCK_SIZE = 16
BYTES_FP16 = 2.0
BYTES_FP8 = 1.0


@dataclass(frozen=True)
class ModelConfig:
    """Параметры архитектуры, нужные для расчёта памяти."""

    name: str
    n_params: int
    n_layers: int
    n_attention_heads: int
    n_kv_heads: int
    head_dim: int

    def __post_init__(self) -> None:
        for field_name in ("n_params", "n_layers", "n_attention_heads", "n_kv_heads", "head_dim"):
            if getattr(self, field_name) < 1:
                raise ValueError(f"{field_name} должен быть положительным")
        if self.n_attention_heads % self.n_kv_heads != 0:
            raise ValueError("n_attention_heads должно делиться на n_kv_heads")

    @property
    def attention_kind(self) -> str:
        if self.n_kv_heads == self.n_attention_heads:
            return "MHA"
        if self.n_kv_heads == 1:
            return "MQA"
        return "GQA"


LLAMA3_8B = ModelConfig("llama-3-8b", 8_030_000_000, 32, 32, 8, 128)
LLAMA3_70B = ModelConfig("llama-3-70b", 70_600_000_000, 80, 64, 8, 128)
LLAMA2_7B_MHA = ModelConfig("llama-2-7b", 6_740_000_000, 32, 32, 32, 128)


class OutOfBlocksError(RuntimeError):
    """Запрошенная последовательность не поместилась бы даже в пустой кэш."""


@dataclass(frozen=True)
class MemoryPlan:
    weights_bytes: int
    overhead_bytes: int
    kv_budget_bytes: int
    kv_bytes_per_token: int
    max_kv_tokens: int
    max_sequences: int
    fits: bool


@dataclass(frozen=True)
class AllocationComparison:
    used_tokens: int
    naive_reserved_tokens: int
    paged_reserved_tokens: int
    naive_fragmentation: float
    paged_fragmentation: float


# ---------------------------------------------------------------- калькулятор памяти


def weights_bytes(n_params: int, bytes_per_param: float) -> int:
    # TODO: ceil(n_params * bytes_per_param); ValueError при n_params < 1 или bytes_per_param <= 0
    ...


def kv_bytes_per_token(config: ModelConfig, kv_bytes_per_elem: float = BYTES_FP16) -> int:
    # TODO: ceil(2 * layers * kv_heads * head_dim * kv_bytes_per_elem)
    # ValueError при kv_bytes_per_elem <= 0
    ...


def kv_budget_bytes(
    gpu_memory_bytes: int,
    gpu_memory_utilization: float,
    weights: int,
    overhead_bytes: int = 0,
) -> int:
    # TODO: int(gpu_memory_bytes * gpu_memory_utilization) - weights - overhead_bytes,
    # но не меньше 0. ValueError: утилизация вне (0, 1], отрицательные байты
    ...


def blocks_for_tokens(n_tokens: int, block_size: int = DEFAULT_BLOCK_SIZE) -> int:
    # TODO: число блоков, чтобы вместить n_tokens (округление вверх; 0 токенов -> 0 блоков)
    # ValueError: n_tokens < 0 или block_size < 1
    ...


def max_concurrent_sequences(
    kv_budget: int,
    kv_per_token: int,
    context_len: int,
    block_size: int = DEFAULT_BLOCK_SIZE,
    max_num_seqs: int | None = None,
) -> int:
    # TODO: сколько последовательностей длиной context_len помещается в бюджет,
    # если каждая занимает целое число блоков; ограничить сверху max_num_seqs (если задан)
    # ValueError: context_len < 1, kv_per_token < 1, max_num_seqs < 1
    ...


def max_context_len(
    kv_budget: int,
    kv_per_token: int,
    n_seqs: int,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> int:
    # TODO: наибольшая длина контекста (кратная block_size), при которой в бюджет
    # помещаются n_seqs последовательностей; ValueError при n_seqs < 1
    ...


def plan_memory(
    config: ModelConfig,
    gpu_memory_bytes: int,
    *,
    gpu_memory_utilization: float,
    weight_bytes_per_param: float,
    kv_bytes_per_elem: float = BYTES_FP16,
    context_len: int,
    overhead_bytes: int = 0,
    block_size: int = DEFAULT_BLOCK_SIZE,
    max_num_seqs: int | None = None,
) -> MemoryPlan:
    # TODO: собрать MemoryPlan из функций выше
    # max_kv_tokens = число целых блоков в бюджете * block_size
    # fits = max_sequences >= 1
    ...


# ---------------------------------------------------------------- фрагментация


def fragmentation(used_tokens: int, reserved_tokens: int) -> float:
    # TODO: 1 - used / reserved; 0.0 при reserved == 0
    # ValueError: отрицательные значения или used > reserved
    ...


def naive_reserved_tokens(seq_lens: list[int], max_model_len: int) -> int:
    # TODO: наивное выделение резервирует max_model_len токенов на каждую последовательность
    # ValueError, если какая-то длина больше max_model_len
    ...


def paged_reserved_tokens(seq_lens: list[int], block_size: int = DEFAULT_BLOCK_SIZE) -> int:
    # TODO: сумма (blocks_for_tokens(длина) * block_size)
    ...


def compare_allocation(
    seq_lens: list[int],
    max_model_len: int,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> AllocationComparison:
    # TODO: used = sum(seq_lens); собрать AllocationComparison для наивного и блочного выделения
    ...


# ---------------------------------------------------------------- блочный аллокатор


class BlockAllocator:
    def __init__(self, num_blocks: int, block_size: int = DEFAULT_BLOCK_SIZE) -> None:
        if num_blocks < 1 or block_size < 1:
            raise ValueError("num_blocks и block_size должны быть положительными")
        self.num_blocks = num_blocks
        self.block_size = block_size
        self._free: deque[int] = deque(range(num_blocks))
        self._tables: dict[str, list[int]] = {}
        self._tokens: dict[str, int] = {}
        self.preemptions = 0
        self.recompute_tokens = 0

    @property
    def free_blocks(self) -> int:
        return len(self._free)

    @property
    def used_blocks(self) -> int:
        return self.num_blocks - len(self._free)

    @property
    def sequences(self) -> tuple[str, ...]:
        """Идентификаторы в порядке поступления (самая новая — последняя)."""
        return tuple(self._tables)

    def num_tokens(self, seq_id: str) -> int:
        return self._tokens[seq_id]

    def block_table(self, seq_id: str) -> tuple[int, ...]:
        return tuple(self._tables[seq_id])

    def add_sequence(self, seq_id: str, n_tokens: int) -> bool:
        # TODO: ValueError, если n_tokens < 1 или seq_id уже есть
        # не хватает блоков -> вернуть False, состояние не меняется
        # иначе взять нужные блоки слева из self._free, по порядку записать в таблицу
        ...

    def append_tokens(self, seq_id: str, n: int = 1) -> bool:
        # TODO: KeyError для неизвестной последовательности, ValueError при n < 1
        # новый блок нужен, только когда токены переходят границу блока
        # не хватает свободных блоков -> False, состояние не меняется
        ...

    def free(self, seq_id: str) -> int:
        # TODO: KeyError для неизвестной; вернуть блоки в конец self._free в порядке таблицы
        # удалить последовательность; вернуть число освобождённых блоков
        ...

    def internal_fragmentation(self) -> float:
        # TODO: fragmentation(сумма токенов, used_blocks * block_size); 0.0, если блоков нет
        ...

    def append_with_preemption(self, seq_id: str, n: int = 1) -> list[str]:
        # TODO: KeyError для неизвестной последовательности
        # если blocks_for_tokens(токены + n) > num_blocks -> OutOfBlocksError, ничего не вытеснять
        # пока append_tokens возвращает False: вытеснить самую новую из ДРУГИХ последовательностей
        #   (free), preemptions += 1, recompute_tokens += её токены
        # вернуть идентификаторы вытесненных в порядке вытеснения
        ...
