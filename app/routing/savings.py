from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping


__all__ = [
    "CLASSES",
    "ControlCosts",
    "saving_per_request",
    "saving_share",
    "monthly_net_saving",
    "break_even_requests",
    "shares_with_complex",
    "break_even_complex_share",
]

CLASSES = ("simple", "medium", "complex")


@dataclass(frozen=True)
class ControlCosts:
    """Расходы на саму маршрутизацию и контроль качества (урок 3.2)."""

    classifier_per_request: float = 0.0   # ₽ за запрос: классификатор (урок 3.3)
    shadow_rate: float = 0.0              # доля запросов, попадающих в теневой прогон, 0..1
    shadow_cost_per_sample: float = 0.0   # ₽ за один запрос выборки: ответ сильной модели + оценка
    fixed_per_month: float = 0.0          # ₽ в месяц: сервер классификатора, труд на разметку

    @property
    def variable_per_request(self) -> float:
        # TODO: classifier_per_request + shadow_rate * shadow_cost_per_sample
        ...


def saving_per_request(
    shares: Mapping[str, float],
    strong_cost: Mapping[str, float],
    target_cost: Mapping[str, float],
    routed_ok: Mapping[str, float],
) -> float:
    """Экономия на одном среднем запросе потока, ₽ (до расходов на контроль)."""
    # TODO: сумма по классам из CLASSES: shares[c] * routed_ok[c] * (strong_cost[c] - target_cost[c])
    #       routed_ok[c] — доля запросов класса c, ушедших на целевую (дешёвую) модель;
    #       остальные уходят на сильную («неясное — выше») и экономии не дают
    # TODO: во всех четырёх словарях должны быть все три класса, иначе KeyError;
    #       доли shares в сумме дают 1 (допуск 1e-6), иначе ValueError;
    #       routed_ok вне 0..1 -> ValueError
    ...


def saving_share(
    saving: float,
    shares: Mapping[str, float],
    strong_cost: Mapping[str, float],
) -> float:
    """Экономия как доля счёта «всё на сильной модели» (0.62 = -62%)."""
    # TODO: вернуть saving / (сумма shares[c] * strong_cost[c]); нулевой базовый счёт -> ValueError
    ...


def monthly_net_saving(
    requests_per_month: int,
    saving: float,
    costs: ControlCosts,
) -> float:
    """Чистая экономия в месяц, ₽: после классификатора, теневого прогона и постоянных расходов."""
    # TODO: requests_per_month * (saving - costs.variable_per_request) - costs.fixed_per_month
    # TODO: requests_per_month < 0 -> ValueError; результат может быть отрицательным
    ...


def break_even_requests(saving: float, costs: ControlCosts) -> float:
    """Сколько запросов в месяц нужно, чтобы маршрутизация окупила постоянные расходы."""
    # TODO: fixed_per_month / (saving - variable_per_request)
    # TODO: если saving - variable_per_request <= 0: вернуть math.inf (не окупится никогда);
    #       если fixed_per_month == 0 и разность > 0: вернуть 0.0
    ...


def shares_with_complex(shares: Mapping[str, float], complex_share: float) -> dict[str, float]:
    """Новое распределение: доля сложных задана, остальные классы сохраняют пропорцию."""
    # TODO: complex_share вне 0..1 -> ValueError
    # TODO: simple и medium умножить на (1 - complex_share) / (shares["simple"] + shares["medium"]);
    #       complex = complex_share; вернуть словарь с тремя классами
    # TODO: если simple + medium == 0 и complex_share < 1 -> ValueError
    ...


def break_even_complex_share(
    shares: Mapping[str, float],
    strong_cost: Mapping[str, float],
    target_cost: Mapping[str, float],
    routed_ok: Mapping[str, float],
    costs: ControlCosts,
    requests_per_month: int,
) -> float:
    """Доля сложных запросов, при которой чистая экономия равна нулю (0..1)."""
    # TODO: saving(c) линейна по доле сложных c: saving(c) = (1 - c) * k0 + c * kc, где
    #       k0 — saving_per_request для shares_with_complex(shares, 0.0),
    #       kc — saving_per_request для shares_with_complex(shares, 1.0)
    # TODO: need = costs.variable_per_request + costs.fixed_per_month / requests_per_month;
    #       решить (1 - c) * k0 + c * kc = need относительно c
    # TODO: если k0 <= need — вернуть 0.0 (не окупается даже без сложных);
    #       если kc >= need — вернуть 1.0 (окупается при любой доле)
    # TODO: requests_per_month <= 0 -> ValueError
    ...
