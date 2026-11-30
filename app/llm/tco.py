from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

__all__ = [
    "HOURS_PER_MONTH",
    "SECONDS_PER_MONTH",
    "TOKENS_PER_MILLION",
    "DEFAULT_PROFILES_PATH",
    "Hardware",
    "CloudPrice",
    "Workload",
    "CostBreakdown",
    "BreakEven",
    "TcoReport",
    "monthly_capex_rub",
    "monthly_capacity_tokens",
    "utilization",
    "average_utilization",
    "energy_cost_rub",
    "local_monthly_cost_rub",
    "cost_per_million_tokens",
    "local_cost_per_million",
    "cloud_cost_rub",
    "servers_needed",
    "break_even",
    "payback_months",
    "hybrid_monthly_cost_rub",
    "compare",
    "request_cost_rub",
    "load_profile_cost_rub",
    "profile_gap",
]

HOURS_PER_MONTH = 730.0
SECONDS_PER_MONTH = HOURS_PER_MONTH * 3600.0
TOKENS_PER_MILLION = 1_000_000.0
DEFAULT_PROFILES_PATH = Path(__file__).resolve().parents[1] / "routing" / "model_profiles.yaml"


def _check(**values: float) -> None:
    # TODO: каждое значение — конечное неотрицательное число (не bool, не NaN, не inf), иначе ValueError с именем
    ...


def _check_positive(**values: float) -> None:
    # TODO: как _check, но ещё и строго больше нуля
    ...


@dataclass(frozen=True)
class Hardware:
    """Один сервер (или тип сервера): цена, производительность, электричество, люди."""

    capex_rub: float
    throughput_tok_s: float            # токенов/с (вход + выход) при 100% загрузки
    amortization_months: int = 36
    residual_share: float = 0.0        # доля цены, которую можно вернуть при перепродаже
    power_idle_kw: float = 0.0
    power_load_kw: float = 0.0
    tariff_rub_kwh: float = 0.0
    ops_rub_month: float = 0.0         # эксплуатация кластера целиком (доля инженера), не на сервер
    other_rub_month: float = 0.0       # стойко-место, сеть, лицензии — на каждый сервер

    def __post_init__(self) -> None:
        # TODO: все денежные и мощностные поля и residual_share — через _check; throughput_tok_s — _check_positive
        # TODO: amortization_months — целое (не bool) > 0; residual_share < 1; power_load_kw >= power_idle_kw
        ...


@dataclass(frozen=True)
class CloudPrice:
    input_rub_per_m: float
    output_rub_per_m: float

    def __post_init__(self) -> None:
        # TODO: обе цены через _check
        ...

    def request_cost_rub(self, input_tokens: float, output_tokens: float) -> float:
        # TODO: (вход * цена_входа + выход * цена_выхода) / 1 000 000; токены проверить через _check
        ...

    def blended_per_million(self, input_tokens: float, output_tokens: float) -> float:
        # TODO: цена миллиона токенов запроса данного состава = стоимость запроса / токены * 1 000 000;
        #       запрос без токенов -> ValueError
        ...


@dataclass(frozen=True)
class Workload:
    requests_per_month: float
    input_tokens: float
    output_tokens: float

    def __post_init__(self) -> None:
        # TODO: все три поля через _check
        ...

    @property
    def tokens_per_request(self) -> float:
        # TODO: вход + выход
        ...

    @property
    def tokens_per_month(self) -> float:
        # TODO: запросы * токены на запрос
        ...


@dataclass(frozen=True)
class CostBreakdown:
    capex_rub: float       # амортизация в месяц
    energy_rub: float
    ops_rub: float
    other_rub: float
    servers: int = 1

    @property
    def total_rub(self) -> float:
        # TODO: сумма четырёх статей
        ...


@dataclass(frozen=True)
class BreakEven:
    tokens_per_month: float
    requests_per_month: float
    utilization: float
    feasible: bool         # помещается ли точка безубыточности в мощность (utilization <= 1)


@dataclass(frozen=True)
class TcoReport:
    utilization: float
    cloud_monthly_rub: float
    local_monthly_rub: float
    cloud_per_million_rub: float
    local_per_million_rub: float
    savings_monthly_rub: float
    payback_months: float
    break_even: BreakEven
    cheaper: str           # "local" или "cloud"


# ---------------------------------------------------------------- стоимость железа


def monthly_capex_rub(hw: Hardware, servers: int = 1) -> float:
    # TODO: servers * capex * (1 - residual_share) / amortization_months; servers < 0 -> ValueError
    ...


def monthly_capacity_tokens(hw: Hardware, servers: int = 1) -> float:
    # TODO: servers * throughput_tok_s * SECONDS_PER_MONTH
    ...


def utilization(tokens_per_month: float, hw: Hardware, servers: int = 1) -> float:
    # TODO: tokens_per_month / мощность; значение выше 1 не обрезать — это сигнал «не помещается»;
    #       нулевая мощность (servers=0) -> ValueError
    ...


def average_utilization(profile: Sequence[float]) -> float:
    # TODO: среднее по суточному профилю (например, 24 значения); пустой профиль или значение вне [0, 1],
    #       bool, NaN -> ValueError
    ...


def energy_cost_rub(hw: Hardware, util: float, servers: int = 1) -> float:
    # TODO: мощность линейна по загрузке: idle + (load - idle) * min(util, 1); дальше * servers * HOURS * тариф
    ...


def local_monthly_cost_rub(hw: Hardware, tokens_per_month: float, servers: int = 1) -> CostBreakdown:
    # TODO: servers < 1 -> ValueError; загрузка = min(utilization, 1) для электричества
    # TODO: capex — monthly_capex_rub; ops — hw.ops_rub_month ОДИН раз на кластер;
    #       other — hw.other_rub_month * servers
    ...


def cost_per_million_tokens(monthly_cost_rub: float, tokens_per_month: float) -> float:
    # TODO: затраты / токены * 1 000 000; токенов 0 -> math.inf; отрицательные значения -> ValueError
    ...


def local_cost_per_million(hw: Hardware, util: float, servers: int = 1) -> float:
    # TODO: стоимость миллиона токенов при заданной загрузке: токены = мощность * util;
    #       util > 1 -> ValueError; util == 0 -> math.inf
    ...


def cloud_cost_rub(work: Workload, price: CloudPrice) -> float:
    # TODO: запросы * стоимость одного запроса
    ...


def servers_needed(peak_tokens_per_s: float, hw: Hardware, *, max_utilization: float = 0.7, redundancy: int = 0) -> int:
    # TODO: ceil(пик / (throughput * max_utilization)), минимум 1, плюс redundancy резервных;
    #       max_utilization вне (0, 1] или отрицательные пик/redundancy -> ValueError
    #       (граничные значения вида «ровно 70%» в тестах не проверяются: float-шум)
    ...


# ---------------------------------------------------------------- окупаемость


def break_even(hw: Hardware, price: CloudPrice, work: Workload, servers: int = 1) -> BreakEven:
    # TODO: локально: F + e * t, где F — «постоянная» часть (амортизация + ops + other * servers + электричество
    #       простоя), e — стоимость электричества сверх простоя на один токен при полной загрузке;
    #       облако: p * t, где p — цена токена при составе запроса из work
    # TODO: точка равенства t = F / (p - e); p <= e -> BreakEven(inf, inf, inf, False)
    # TODO: utilization = t / мощность; requests = t / токенов на запрос; feasible = utilization <= 1
    ...


def payback_months(capex_rub: float, monthly_saving_rub: float) -> float:
    # TODO: capex / экономия в месяц; экономия <= 0 -> math.inf; capex < 0 -> ValueError
    ...


def hybrid_monthly_cost_rub(
    work: Workload,
    hw: Hardware,
    price: CloudPrice,
    *,
    local_share: float,
    escalation_share: float = 0.0,
    servers: int = 1,
) -> float:
    # TODO: local_share и escalation_share вне [0, 1] -> ValueError
    # TODO: локально обрабатывается local_share запросов; escalation_share из них всё равно уходит в облако
    #       (после неудачной локальной попытки): они считаются и локально, и в облаке
    # TODO: в облако идут запросы (1 - local_share) + local_share * escalation_share
    # TODO: локальные токены не помещаются в мощность servers -> ValueError; железо оплачивается всегда,
    #       даже при local_share=0
    ...


def compare(work: Workload, hw: Hardware, price: CloudPrice, servers: int = 1) -> TcoReport:
    # TODO: собрать TcoReport: утилизация, затраты облака и локально, цена миллиона токенов в обоих вариантах,
    #       экономия в месяц, окупаемость (capex * servers / экономия), break_even, cheaper ("local" при экономии > 0)
    ...


# ---------------------------------------------------------------- связь с routing


def request_cost_rub(per_million_rub: float, tokens_per_request: float) -> float:
    # TODO: цена запроса из цены миллиона токенов (отрицательные значения -> ValueError)
    ...


def load_profile_cost_rub(
    model: str = "small-local",
    request_class: str = "simple",
    path: str | Path | None = None,
) -> float:
    # TODO: прочитать YAML (import yaml внутри функции, UTF-8), вернуть models[model].classes[request_class].cost_rub;
    #       нет модели или класса -> KeyError с понятным текстом
    ...


def profile_gap(tco_cost_rub: float, profile_cost_rub: float) -> float:
    # TODO: во сколько раз цена из TCO отличается от цены профиля (tco / profile);
    #       profile_cost_rub <= 0 или tco < 0 -> ValueError
    ...
