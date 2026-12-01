from __future__ import annotations

import hashlib  # noqa: F401 - понадобится в block_keys
import re
from collections import OrderedDict
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass

from app.cache.prompt_layout import DEFAULT_VOLATILE_PATTERNS
from app.llm.kv_cache import DEFAULT_BLOCK_SIZE, blocks_for_tokens  # noqa: F401 - blocks_for_tokens нужен в process

__all__ = [
    "DEFAULT_PLACEHOLDER",
    "Tokenizer",
    "simple_tokenize",
    "shared_prefix_len",
    "block_keys",
    "CacheLookup",
    "PrefixCache",
    "PromptHit",
    "SimulationReport",
    "simulate_prefix_cache",
    "estimate_ttft_s",
    "VolatileSpan",
    "Poisoner",
    "find_volatile_spans",
    "mask_volatile",
    "find_poisoners",
]

DEFAULT_PLACEHOLDER = "<VOLATILE>"

Tokenizer = Callable[[str], Sequence[Hashable]]


def simple_tokenize(text: str) -> list[str]:
    """Учебный токенайзер (готово): слова и знаки препинания. Настоящие токены сервера
    другие, но границы блоков и логика совпадений от этого не зависят."""
    return re.findall(r"\w+|[^\w\s]", text)


# --------------------------------------------------------------------------
# Блоки и цепочка хэшей
# --------------------------------------------------------------------------


def shared_prefix_len(sequences: Sequence[Sequence[Hashable]]) -> int:
    # TODO: длина общего начала ВСЕХ последовательностей (в элементах).
    #       Пустой список -> 0; одна последовательность -> её длина.
    #       Останавливаться на первой позиции, где хотя бы одна последовательность отличается
    #       от первой или закончилась.
    ...


def block_keys(tokens: Sequence[Hashable], block_size: int = DEFAULT_BLOCK_SIZE) -> list[str]:
    # TODO: ключи ПОЛНЫХ блоков по block_size токенов (неполный хвост ключа не получает).
    #       Ключ блока — хэш ЦЕПОЧКИ: sha256 от (ключ предыдущего блока, "\x1e", токены блока,
    #       склеенные через "\x1f"), первые 16 hex-символов; у первого блока «предыдущий ключ» — "".
    #       Так одинаковый по тексту блок на другой позиции или после другого начала получает другой ключ.
    #       hash() из Python не использовать (он меняется между запусками).
    #       block_size < 1 -> ValueError.
    ...


@dataclass(frozen=True)
class CacheLookup:
    total_tokens: int
    cached_tokens: int          # токены в блоках, найденных в кэше (кратно block_size)
    hit_blocks: int
    new_blocks: int             # блоки, добавленные в кэш этим запросом
    evicted_blocks: int         # блоки, вытесненные ради них
    compute_blocks: int = 0     # блоки prefill-а: все блоки промпта (с неполным хвостом) минус найденные

    @property
    def computed_tokens(self) -> int:
        return self.total_tokens - self.cached_tokens

    @property
    def hit_ratio(self) -> float:
        return self.cached_tokens / self.total_tokens if self.total_tokens else 0.0


class PrefixCache:
    def __init__(self, *, block_size: int = DEFAULT_BLOCK_SIZE, capacity_blocks: int | None = None) -> None:
        if block_size < 1:
            raise ValueError("block_size должен быть >= 1")
        if capacity_blocks is not None and capacity_blocks < 1:
            raise ValueError("capacity_blocks должен быть >= 1")
        self.block_size = block_size
        self.capacity_blocks = capacity_blocks
        self._blocks: OrderedDict[str, None] = OrderedDict()  # начало словаря — кандидаты на вытеснение

    def __len__(self) -> int:
        return len(self._blocks)

    def matched_blocks(self, tokens: Sequence[Hashable]) -> int:
        # TODO: сколько ПЕРВЫХ подряд блоков промпта (по block_keys) уже есть в кэше.
        #       Первый промах обрывает счёт. Кэш не изменять (порядок вытеснения тоже).
        ...

    def process(self, tokens: Sequence[Hashable]) -> CacheLookup:
        # TODO: обработать один запрос:
        #       1) hit = matched_blocks(tokens); new = число полных блоков - hit;
        #       2) обновить кэш, идя по ключам блоков промпта В ОБРАТНОМ ПОРЯДКЕ (от хвоста к началу):
        #          уже известный ключ -> self._blocks.move_to_end(key), новый -> добавить в конец.
        #          Тогда начало цепочки оказывается «свежее» хвоста, и вытесняются сначала хвосты;
        #       3) если capacity_blocks задан и блоков больше — вытеснять с начала словаря
        #          (popitem(last=False)), пока не уложимся; считать вытесненные;
        #       4) вернуть CacheLookup: cached_tokens = hit * block_size,
        #          compute_blocks = blocks_for_tokens(len(tokens), block_size) - hit
        #          (blocks_for_tokens — из урока 7.2: неполный хвост тоже нужно посчитать).
        ...


# --------------------------------------------------------------------------
# Симуляция набора запросов
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class PromptHit:
    index: int
    total_tokens: int
    cached_tokens: int

    @property
    def hit_ratio(self) -> float:
        return self.cached_tokens / self.total_tokens if self.total_tokens else 0.0


@dataclass(frozen=True)
class SimulationReport:
    hits: tuple[PromptHit, ...]
    block_size: int
    evicted_blocks: int

    @property
    def total_tokens(self) -> int:
        return sum(h.total_tokens for h in self.hits)

    @property
    def cached_tokens(self) -> int:
        return sum(h.cached_tokens for h in self.hits)

    @property
    def hit_ratio(self) -> float:
        total = self.total_tokens
        return self.cached_tokens / total if total else 0.0


def simulate_prefix_cache(
    prompts: Sequence[str],
    *,
    block_size: int = DEFAULT_BLOCK_SIZE,
    capacity_blocks: int | None = None,
    tokenize: Tokenizer = simple_tokenize,
) -> SimulationReport:
    # TODO: один PrefixCache на весь набор, промпты обрабатываются ПО ПОРЯДКУ.
    #       Для каждого: tokenize -> process -> PromptHit(index, total_tokens, cached_tokens).
    #       evicted_blocks в отчёте — сумма вытеснений по всем запросам.
    ...


def estimate_ttft_s(
    total_tokens: int,
    cached_tokens: int,
    *,
    prefill_s_per_token: float,
    base_s: float = 0.0,
) -> float:
    """Готово: TTFT ≈ base + время prefill только для НЕ найденных в кэше токенов."""
    if total_tokens < 0 or not 0 <= cached_tokens <= total_tokens:
        raise ValueError("cached_tokens должен лежать в [0, total_tokens]")
    if prefill_s_per_token < 0 or base_s < 0:
        raise ValueError("время не может быть отрицательным")
    return base_s + prefill_s_per_token * (total_tokens - cached_tokens)


# --------------------------------------------------------------------------
# «Отравители» префикса
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class VolatileSpan:
    kind: str
    start: int                  # смещение в символах
    end: int
    text: str


@dataclass(frozen=True)
class Poisoner:
    kind: str
    token_index: int            # позиция поля в «маскированном» промпте (в токенах)
    example: str                # значение поля из первого промпта, где оно встретилось
    distinct_values: int        # сколько разных значений видно в наборе
    lost_tokens: int            # сколько токенов кэша теряется из-за этого поля (кратно block_size)


def find_volatile_spans(
    text: str,
    patterns: Sequence[tuple[str, str]] = DEFAULT_VOLATILE_PATTERNS,
) -> list[VolatileSpan]:
    # TODO: найти все вставки по regex (re.finditer; пустые совпадения пропускать),
    #       отсортировать по (start, -длина). Пересекающиеся вставки не дублировать:
    #       идти по порядку и оставлять вставку, только если она начинается не раньше конца
    #       последней оставленной (так «дата + время» выигрывает у одной «даты»).
    #       Это упрощённый аналог find_volatile из app/cache/prompt_layout.py курса 6.
    ...


def mask_volatile(
    text: str,
    patterns: Sequence[tuple[str, str]] = DEFAULT_VOLATILE_PATTERNS,
    placeholder: str = DEFAULT_PLACEHOLDER,
) -> str:
    # TODO: заменить каждую вставку из find_volatile_spans на placeholder, остальной текст не менять.
    ...


def find_poisoners(
    prompts: Sequence[str],
    *,
    block_size: int = DEFAULT_BLOCK_SIZE,
    tokenize: Tokenizer = simple_tokenize,
    patterns: Sequence[tuple[str, str]] = DEFAULT_VOLATILE_PATTERNS,
) -> list[Poisoner]:
    # TODO: меньше двух промптов -> [].
    #       1) potential = shared_prefix_len(токены mask_volatile(p) для всех промптов) —
    #          сколько токенов было бы общими, если бы изменчивые поля не менялись;
    #       2) для каждого промпта и каждой вставки (find_volatile_spans):
    #          index = len(tokenize(mask_volatile(prompt[:span.start]))) — позиция поля в «маскированном»
    #          промпте (другие поля к этому моменту заменены заглушками, поэтому разная длина значений
    #          не сдвигает позицию); учитывать вставку, только если index < potential;
    #       3) сгруппировать значения по (index, kind); если разных значений >= 2 — это отравитель:
    #          Poisoner(kind, index, значение из первого промпта, число разных значений,
    #                   lost_tokens = (potential // block_size) * block_size - (index // block_size) * block_size,
    #                   но не меньше 0);
    #       4) вернуть отсортированными по (index, kind).
    ...
