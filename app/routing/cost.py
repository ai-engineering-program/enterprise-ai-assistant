from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


__all__ = [
    "ModelPrice",
    "TokenUsage",
    "CostBreakdown",
    "UnknownModelError",
    "CostCalculator",
    "DEFAULT_PRICES",
    "prices_from_dict",
]

TOKENS_PER_MILLION = 1_000_000


@dataclass(frozen=True)
class ModelPrice:
    """Прайс одной модели. Цены — в рублях за миллион токенов (с учётом курса и НДС, как в счёте)."""

    input_per_mtok: float
    output_per_mtok: float
    cached_input_per_mtok: float | None = None  # None — кеширования входа нет, кешированные токены стоят как обычные
    batch_multiplier: float = 1.0               # 0.5 — пакетная скидка 50%; 1.0 — пакетной обработки нет
    currency: str = "RUB"

    def __post_init__(self) -> None:
        # TODO: отрицательные цены (input, output, cached) -> ValueError
        # TODO: batch_multiplier должен лежать в (0, 1], иначе ValueError
        ...


@dataclass(frozen=True)
class TokenUsage:
    """Расход токенов одного запроса так, как его отдаёт провайдер."""

    input_tokens: int                # ВСЕ входные токены, включая кешированные
    output_tokens: int
    cached_input_tokens: int = 0     # часть input_tokens, прочитанная из кеша

    def __post_init__(self) -> None:
        # TODO: отрицательные значения -> ValueError
        # TODO: cached_input_tokens больше input_tokens -> ValueError
        ...


@dataclass(frozen=True)
class CostBreakdown:
    """Стоимость запроса в рублях, разложенная по составляющим."""

    input_cost: float         # обычные (некешированные) входные токены
    cached_input_cost: float  # кешированные входные токены
    output_cost: float

    @property
    def total(self) -> float:
        # TODO: сумма трёх составляющих
        ...


class UnknownModelError(KeyError):
    """Для модели нет цены в конфигурации."""


# Цены «Ладоги Ритейл» из курса (₽ за 1 млн токенов). В уроке 2.3 они переедут в models.yaml.
DEFAULT_PRICES: dict[str, ModelPrice] = {
    "strong-default": ModelPrice(2700, 5400, cached_input_per_mtok=1350, batch_multiplier=0.5),
    "mid-domestic": ModelPrice(540, 1080),
    "small-local": ModelPrice(135, 270),
}


def prices_from_dict(raw: Mapping[str, Mapping[str, object]]) -> dict[str, ModelPrice]:
    # TODO: собрать {имя_модели: ModelPrice} из словаря вида
    #       {"strong-default": {"input_per_mtok": 2700, "output_per_mtok": 5400, ...}}
    #       (в уроке 2.3 такой же словарь придёт из YAML)
    # TODO: input_per_mtok и output_per_mtok обязательны; если их нет — ValueError с именем модели
    # TODO: неизвестные ключи (опечатки вроде "imput_per_mtok") -> ValueError, а не молчаливое игнорирование
    ...


class CostCalculator:
    def __init__(self, prices: Mapping[str, ModelPrice]) -> None:
        # TODO: сохранить КОПИЮ словаря цен (dict(prices)), чтобы внешние изменения не влияли на расчёт
        ...

    def calculate(self, model: str, usage: TokenUsage, batch: bool = False) -> CostBreakdown:
        # TODO: найти цену модели; нет в конфигурации -> UnknownModelError(model)
        # TODO: обычный вход = input_tokens - cached_input_tokens, по цене input_per_mtok
        # TODO: кешированный вход — по cached_input_per_mtok, а если он None — по input_per_mtok
        # TODO: выход — по output_per_mtok
        # TODO: цена = токены * цена_за_млн / TOKENS_PER_MILLION
        # TODO: при batch=True умножить КАЖДУЮ составляющую на batch_multiplier модели
        ...

    def cost(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        cached_input_tokens: int = 0,
        batch: bool = False,
    ) -> float:
        # TODO: удобная обёртка: собрать TokenUsage, вызвать calculate и вернуть total
        ...
