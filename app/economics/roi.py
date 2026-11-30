from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Mapping, Sequence

from app.economics.token_ledger import (
    STAGE_CACHE_HIT,
    STAGE_CACHE_MISS,
    STAGE_ESCALATION,
    STAGE_GENERATION,
    STAGE_LOCAL_REPAIR,
    STAGE_REPAIR,
    STAGE_RETRY,
    LedgerReport,
)


__all__ = [
    "SENSITIVITY_AXES",
    "UnitCosts",
    "FeatureModel",
    "MonthlyResult",
    "Segment",
    "SegmentResult",
    "breakdown_from_ledger",
    "value_per_success",
    "margin_per_document",
    "evaluate",
    "roi_ratio",
    "payback_months",
    "break_even_documents",
    "analyze_segments",
    "unprofitable_segments",
    "portfolio_net",
    "sensitivity",
    "sensitivity_grid",
    "rank_variants",
]

# Оси анализа чувствительности: поля FeatureModel и объём документов в месяц.
# «Доля ручного разбора» в модели равна 1 - success_rate, поэтому её меняет ось success_rate.
SENSITIVITY_AXES = ("success_rate", "manual_review_rub", "documents")


@dataclass(frozen=True)
class UnitCosts:
    """Переменные затраты на ОДИН обработанный документ (любой, в том числе неудачный), ₽."""

    llm_rub: float = 0.0         # первая генерация (с кешем и локальным repair, они почти бесплатны)
    retry_rub: float = 0.0       # повторы генерации
    repair_rub: float = 0.0      # repair-запросы (урок 4.2)
    escalation_rub: float = 0.0  # эскалации на сильную модель (урок 4.4)
    infra_rub: float = 0.0       # переменная инфраструктура: OCR, хранилище, очередь

    def __post_init__(self) -> None:
        # Готово: отрицательные затраты недопустимы
        for name in ("llm_rub", "retry_rub", "repair_rub", "escalation_rub", "infra_rub"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")

    @property
    def per_document(self) -> float:
        # Готово: полная цена ЗАПРОСА к pipeline — то, что обычно ошибочно называют стоимостью фичи
        return self.llm_rub + self.retry_rub + self.repair_rub + self.escalation_rub + self.infra_rub


@dataclass(frozen=True)
class FeatureModel:
    """Модель экономики AI-фичи для одного клиента (или одного сценария)."""

    unit_costs: UnitCosts
    success_rate: float                        # доля документов, прошедших без ручного разбора, 0..1
    manual_review_rub: float                   # стоимость разбора ОДНОГО сбоя человеком сверх обычной работы, ₽
    minutes_saved: float                       # минут оператора, которые экономит один успешный документ
    hourly_rate_rub: float                     # полная стоимость часа оператора (ЗП + налоги + накладные), ₽
    prevented_errors_per_success: float = 0.0  # сколько ошибок ручного ввода предотвращает один успешный документ
    error_cost_rub: float = 0.0                # цена одной такой ошибки, ₽
    fixed_rub_month: float = 0.0               # фиксированные затраты на клиента: интеграция, поддержка, ₽ в месяц

    def __post_init__(self) -> None:
        # Готово: проверки диапазонов
        if not 0.0 <= self.success_rate <= 1.0:
            raise ValueError("success_rate must be in [0, 1]")
        for name in (
            "manual_review_rub",
            "minutes_saved",
            "hourly_rate_rub",
            "prevented_errors_per_success",
            "error_cost_rub",
            "fixed_rub_month",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")


@dataclass(frozen=True)
class MonthlyResult:
    """Итог месяца для одного клиента при заданном объёме документов."""

    documents: int
    successes: float                       # documents * success_rate (не округлять)
    failures: float                        # documents - successes
    llm_side_rub: float                    # documents * unit_costs.per_document
    manual_review_rub: float               # failures * manual_review_rub
    fixed_rub: float                       # фиксированные затраты на клиента
    total_cost_rub: float                  # llm_side + manual + fixed
    value_rub: float                       # successes * value_per_success
    net_rub: float                         # value - total_cost
    roi: float                             # (value - cost) / cost
    cost_per_request_rub: float            # «наивная» метрика: llm_side / documents
    variable_cost_per_success_rub: float   # (llm_side + manual) / successes, без фиксированных
    cost_per_success_rub: float            # total_cost / successes — стоимость успешного документа
    hours_saved: float                     # successes * minutes_saved / 60


@dataclass(frozen=True)
class Segment:
    """Сегмент клиентов с одинаковым потоком документов в месяц."""

    name: str
    clients: int
    documents_per_client: int

    def __post_init__(self) -> None:
        # Готово
        if self.clients < 0 or self.documents_per_client < 0:
            raise ValueError("clients and documents_per_client must be >= 0")


@dataclass(frozen=True)
class SegmentResult:
    segment: Segment
    per_client: MonthlyResult   # экономика ОДНОГО клиента сегмента
    net_rub: float              # per_client.net_rub * clients
    value_rub: float            # per_client.value_rub * clients
    cost_rub: float             # per_client.total_cost_rub * clients
    hours_saved: float          # per_client.hours_saved * clients

    @property
    def profitable(self) -> bool:
        # Готово: сегмент прибылен, если у типичного клиента net строго больше нуля
        return self.per_client.net_rub > 0


def breakdown_from_ledger(
    report: LedgerReport,
    *,
    documents: int,
    infra_rub_per_document: float = 0.0,
) -> UnitCosts:
    # TODO: documents <= 0 или infra_rub_per_document < 0 -> ValueError
    # TODO: взять рубли по этапам из report.by_stage[stage].rub (отсутствующий этап = 0) и разделить на documents:
    #   llm_rub        = STAGE_GENERATION + STAGE_CACHE_MISS + STAGE_CACHE_HIT + STAGE_LOCAL_REPAIR
    #   retry_rub      = STAGE_RETRY
    #   repair_rub     = STAGE_REPAIR
    #   escalation_rub = STAGE_ESCALATION
    #   infra_rub      = infra_rub_per_document
    # TODO: сумма per_document * documents должна совпасть с report.total_rub (если infra = 0)
    ...


def value_per_success(model: FeatureModel) -> float:
    # TODO: ценность одного успешного документа, ₽:
    #   minutes_saved / 60 * hourly_rate_rub + prevented_errors_per_success * error_cost_rub
    ...


def margin_per_document(model: FeatureModel) -> float:
    # TODO: переменная маржа одного документа БЕЗ фиксированных затрат:
    #   success_rate * value_per_success - unit_costs.per_document - (1 - success_rate) * manual_review_rub
    ...


def roi_ratio(value_rub: float, cost_rub: float) -> float:
    # TODO: value_rub < 0 или cost_rub < 0 -> ValueError
    # TODO: cost_rub == 0: вернуть 0.0, если и value_rub == 0, иначе math.inf
    # TODO: иначе (value_rub - cost_rub) / cost_rub
    ...


def evaluate(model: FeatureModel, documents: int) -> MonthlyResult:
    # TODO: documents < 0 -> ValueError
    # TODO: successes = documents * success_rate; failures = documents - successes (не округлять)
    # TODO: llm_side = documents * per_document; manual = failures * manual_review_rub; fixed = fixed_rub_month
    # TODO: total_cost = llm_side + manual + fixed; value = successes * value_per_success(model)
    # TODO: net = value - total_cost; roi = roi_ratio(value, total_cost)
    # TODO: cost_per_request_rub = llm_side / documents (при documents == 0 -> 0.0)
    # TODO: variable_cost_per_success_rub = (llm_side + manual) / successes, cost_per_success_rub = total_cost / successes;
    #       при successes == 0 обе равны math.inf
    # TODO: hours_saved = successes * minutes_saved / 60
    ...


def payback_months(monthly_net_rub: float, one_time_rub: float) -> float:
    # TODO: one_time_rub < 0 -> ValueError
    # TODO: one_time_rub == 0 -> 0.0 (окупать нечего), даже если net отрицательный
    # TODO: monthly_net_rub <= 0 -> math.inf (не окупится никогда)
    # TODO: иначе one_time_rub / monthly_net_rub
    ...


def break_even_documents(
    model: FeatureModel,
    *,
    one_time_rub: float = 0.0,
    horizon_months: float | None = None,
) -> float:
    # TODO: one_time_rub < 0, horizon_months <= 0 (если задан),
    #       либо one_time_rub > 0 без horizon_months -> ValueError
    # TODO: месячные фиксированные = fixed_rub_month + one_time_rub / horizon_months (если horizon задан)
    # TODO: margin = margin_per_document(model); margin <= 0 -> math.inf (не окупится при любом объёме)
    # TODO: вернуть месячные_фиксированные / margin (float, не округлять); без фиксированных затрат -> 0.0
    ...


def analyze_segments(model: FeatureModel, segments: Sequence[Segment]) -> list[SegmentResult]:
    # TODO: для каждого сегмента (порядок сохранить) посчитать evaluate(model, documents_per_client)
    #       и умножить net/value/cost/hours на число клиентов; пустой список -> []
    ...


def unprofitable_segments(results: Sequence[SegmentResult]) -> list[str]:
    # TODO: имена сегментов, где profitable == False, в исходном порядке
    ...


def portfolio_net(results: Sequence[SegmentResult], *, only_profitable: bool = False) -> float:
    # TODO: сумма net_rub по сегментам; при only_profitable=True убыточные сегменты пропускаются
    #       (сценарий «фичу для них выключили»); пустой список -> 0.0
    ...


def sensitivity(
    model: FeatureModel,
    documents: int,
    axis: str,
    values: Sequence[float],
) -> list[tuple[float, float]]:
    # TODO: axis не из SENSITIVITY_AXES -> ValueError
    # TODO: для каждого значения вернуть пару (значение, roi):
    #   axis == "documents"  -> evaluate(model, int(value)) (параметр documents игнорируется)
    #   иначе                -> evaluate(replace(model, **{axis: value}), documents)
    # TODO: исходный model не мутировать (dataclass frozen: dataclasses.replace)
    ...


def sensitivity_grid(
    model: FeatureModel,
    *,
    success_rates: Sequence[float],
    volumes: Sequence[int],
) -> dict[tuple[float, int], float]:
    # TODO: ROI для каждой пары (success_rate, documents) -> словарь {(success_rate, documents): roi}
    ...


def rank_variants(
    variants: Mapping[str, FeatureModel],
    documents: int,
) -> list[tuple[str, MonthlyResult]]:
    # TODO: evaluate каждого варианта при одинаковом объёме
    # TODO: сортировка по net_rub по убыванию, при равенстве — по имени по возрастанию
    ...
