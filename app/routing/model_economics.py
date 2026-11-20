from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from app.routing.cost import CostCalculator
from app.routing.registry import ModelRegistry


__all__ = [
    "HOURS_PER_MONTH",
    "OnPremCosts",
    "LADOGA_SMALL_SERVER",
    "attempt_cost",
    "cost_per_correct_answer",
    "pick_cheapest_correct",
]

HOURS_PER_MONTH = 720  # 30 суток


def attempt_cost(
    registry: ModelRegistry,
    calculator: CostCalculator,
    model: str,
    input_chars: int,
    output_chars: int,
    *,
    extra_input_tokens: int = 0,
    output_factor: float = 1.0,
) -> float:
    """Стоимость ОДНОЙ попытки в рублях для текста заданной длины в символах (урок 2.3)."""
    # TODO: spec = registry.get(model); токены входа = spec.estimate_tokens(input_chars) + extra_input_tokens
    #       (extra_input_tokens — удлинившаяся инструкция, в токенах ЭТОЙ модели)
    # TODO: токены выхода = ceil(spec.estimate_tokens(output_chars) * output_factor);
    #       output_factor > 1 — модель отвечает многословнее
    # TODO: extra_input_tokens < 0 или output_factor <= 0 -> ValueError
    # TODO: цену посчитать через calculator.cost(...), не дублируя формулу
    ...


def cost_per_correct_answer(attempt_cost_rub: float, success_rate: float) -> float:
    """Стоимость правильного ответа = стоимость попытки / доля принятых ответов."""
    # TODO: attempt_cost_rub < 0 или success_rate вне (0, 1] -> ValueError
    # TODO: вернуть attempt_cost_rub / success_rate
    ...


def pick_cheapest_correct(
    success_rates: Mapping[str, float],
    attempt_costs: Mapping[str, float],
    min_success: float,
) -> str | None:
    """Самая дешёвая по стоимости правильного ответа модель среди тех, кто держит порог качества."""
    # TODO: рассматривать только модели, которые есть в ОБОИХ словарях и у которых
    #       success_rates[m] >= min_success (и > 0)
    # TODO: из них выбрать минимум по cost_per_correct_answer(attempt_costs[m], success_rates[m]);
    #       при равенстве — по имени модели
    # TODO: ни одна не прошла порог -> None (решение «что делать» принимает вызывающий код)
    ...


@dataclass(frozen=True)
class OnPremCosts:
    """Расходы на собственный сервер с моделью, ₽ (урок 2.3)."""

    hardware_rub: float            # покупка сервера
    amortization_months: int       # за сколько месяцев списываем оборудование
    power_kw: float                # средняя потребляемая мощность сервера
    tariff_rub_per_kwh: float      # тариф на электроэнергию
    hosting_rub_per_month: float   # площадка, сеть, средства защиты
    staff_rub_per_month: float     # доля времени инженеров (ставка с взносами x доля ставки)
    cooling_overhead: float = 1.4  # множитель на охлаждение и потери (PUE), не меньше 1

    def __post_init__(self) -> None:
        # TODO: hardware_rub, power_kw, tariff, hosting, staff < 0 -> ValueError;
        #       amortization_months < 1 -> ValueError; cooling_overhead < 1 -> ValueError
        ...

    def hardware_per_month(self) -> float:
        # TODO: hardware_rub / amortization_months
        ...

    def electricity_per_month(self) -> float:
        # TODO: power_kw * HOURS_PER_MONTH * cooling_overhead * tariff_rub_per_kwh
        ...

    def monthly_total(self) -> float:
        # TODO: оборудование + электроэнергия + площадка + люди
        ...

    def per_request(self, requests_per_month: int) -> float:
        # TODO: monthly_total / requests_per_month; requests_per_month <= 0 -> ValueError
        ...

    def break_even_requests(self, alternative_cost_per_request: float) -> float:
        # TODO: при каком числе запросов в месяц цена запроса на своём сервере сравнивается
        #       с альтернативой (monthly_total / alternative_cost_per_request);
        #       alternative_cost_per_request <= 0 -> ValueError
        ...


# Сервер «Ладоги Ритейл» для малой модели: 2 GPU по 24 ГБ. Расчёт — в тексте урока.
LADOGA_SMALL_SERVER = OnPremCosts(
    hardware_rub=1_440_000,
    amortization_months=36,
    power_kw=0.9,
    tariff_rub_per_kwh=7.5,
    hosting_rub_per_month=8_000,
    staff_rub_per_month=19_500,   # 0,05 ставки инженера платформы (около 390 тыс. ₽ с взносами)
)
