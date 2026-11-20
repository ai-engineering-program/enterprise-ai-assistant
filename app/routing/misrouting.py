from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping, Protocol

from app.routing.router import RouteRequest, Router


__all__ = [
    "LabeledRequest",
    "MisroutingReport",
    "evaluate_router",
    "estimated_saving",
    "misrouted",
]

CLASSES = ("simple", "medium", "complex")


class LabeledRequest(Protocol):
    """Подходит и LogRecord из traffic_analysis.py: нужны только эти поля."""

    request_id: str
    department: str
    text: str
    category: str | None


@dataclass(frozen=True)
class MisroutingReport:
    """Куда ушли размеченные запросы каждого класса."""

    skipped: int                              # записи без категории (category=None)
    to_cheap: Mapping[str, int] = field(default_factory=dict)   # класс -> число ушедших на дешёвую
    to_strong: Mapping[str, int] = field(default_factory=dict)  # класс -> число ушедших на сильную

    @property
    def total(self) -> int:
        # TODO: число размеченных записей (дешёвая + сильная по всем классам)
        ...

    @property
    def under_routed(self) -> int:
        # TODO: опасные ошибки: средние и сложные запросы, ушедшие на дешёвую модель
        ...

    @property
    def over_routed(self) -> int:
        # TODO: лишние расходы: простые запросы, ушедшие на сильную модель
        ...

    @property
    def under_rate(self) -> float:
        # TODO: under_routed / (число средних + сложных); нет таких запросов -> 0.0
        ...

    @property
    def over_rate(self) -> float:
        # TODO: over_routed / число простых; нет простых -> 0.0
        ...


def evaluate_router(
    records: Iterable[LabeledRequest],
    router: Router,
    cheap_model: str,
) -> MisroutingReport:
    # TODO: для каждой записи с категорией построить RouteRequest(text, request_id, department),
    #       получить решение router.route(...) и засчитать запрос в to_cheap, если
    #       decision.model == cheap_model, иначе в to_strong
    # TODO: записи с category=None пропускать (считать в skipped); неизвестная категория -> ValueError
    # TODO: в to_cheap и to_strong всегда три ключа из CLASSES (нули тоже)
    ...


def estimated_saving(
    report: MisroutingReport,
    cost_cheap: Mapping[str, float],
    cost_strong: Mapping[str, float],
) -> float:
    # TODO: расходы с маршрутизацией: сумма по классам
    #       (to_cheap[класс] * cost_cheap[класс] + to_strong[класс] * cost_strong[класс])
    # TODO: расходы без маршрутизации: все запросы на сильной модели
    #       (сумма по классам (to_cheap + to_strong) * cost_strong)
    # TODO: вернуть 1 - с_маршрутизацией / без_маршрутизации (доля, не проценты);
    #       пустой отчёт (нулевые расходы без маршрутизации) -> ValueError
    ...


def misrouted(
    records: Iterable[LabeledRequest],
    router: Router,
    cheap_model: str,
    limit: int = 10,
) -> list[LabeledRequest]:
    # TODO: вернуть до limit записей, которые ушли «не туда»: простые — на сильную,
    #       средние и сложные — на дешёвую; порядок — как в records; limit <= 0 -> []
    # TODO: записи без категории не учитывать
    ...
