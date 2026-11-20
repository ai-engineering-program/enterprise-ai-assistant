from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Iterable, Mapping


__all__ = [
    "VERDICTS",
    "ShadowSampler",
    "ShadowRecord",
    "ShadowReport",
    "build_report",
    "Guardrail",
    "RouteVerdict",
    "wilson_lower_bound",
    "check_guardrails",
]

VERDICTS = ("cheap_better", "tie", "cheap_worse")  # ответ дешёвой модели лучше / не отличим / хуже сильной


class ShadowSampler:
    """Решает, отправлять ли запрос в теневой прогон на сильную модель."""

    def __init__(self, rate: float, salt: str = "") -> None:
        # TODO: rate вне 0..1 -> ValueError; сохранить rate и salt
        ...

    def bucket(self, request_id: str) -> float:
        # TODO: число из [0, 1) по хэшу salt + request_id: взять sha256 (hashlib), первые 8 байт
        #       как беззнаковое целое (big-endian) и разделить на 2**64; результат зависит только от входа
        ...

    def should_sample(self, request_id: str, *, routed_cheap: bool, personal_data: bool) -> bool:
        # TODO: personal_data=True -> False всегда (152-ФЗ: в теневой прогон за рубеж ПДн не уходят)
        # TODO: routed_cheap=False -> False (запрос и так отвечала сильная модель, сравнивать не с чем)
        # TODO: иначе вернуть bucket(request_id) < rate
        ...


@dataclass(frozen=True)
class ShadowRecord:
    request_id: str
    route: str      # на какую дешёвую модель ушёл запрос: "small-local", "mid-domestic"
    verdict: str    # одно из VERDICTS


@dataclass(frozen=True)
class ShadowReport:
    """Итог попарного сравнения: для каждого маршрута — число вердиктов каждого вида."""

    counts: Mapping[str, Mapping[str, int]] = field(default_factory=dict)  # route -> verdict -> число

    def n(self, route: str) -> int:
        # TODO: число сравнений по маршруту (нет такого маршрута -> 0)
        ...

    def worse_rate(self, route: str) -> float:
        # TODO: доля cheap_worse среди сравнений маршрута; n == 0 -> 0.0
        ...

    def better_rate(self, route: str) -> float:
        # TODO: доля cheap_better среди сравнений маршрута; n == 0 -> 0.0
        ...


def build_report(records: Iterable[ShadowRecord]) -> ShadowReport:
    # TODO: сгруппировать записи по route; для каждого маршрута в counts присутствуют
    #       все три вердикта из VERDICTS (нули тоже)
    # TODO: неизвестный verdict -> ValueError
    ...


@dataclass(frozen=True)
class Guardrail:
    """Пороговое ограничение качества для одного маршрута."""

    route: str
    max_worse_rate: float   # допустимая доля ответов, где дешёвая модель хуже сильной
    min_samples: int        # меньше сравнений — решение не принимаем


@dataclass(frozen=True)
class RouteVerdict:
    route: str
    action: str             # "collect" | "keep" | "watch" | "rollback"
    n: int
    worse_rate: float
    reason: str = ""


def wilson_lower_bound(successes: int, n: int, z: float = 1.96) -> float:
    """Нижняя граница доверительного интервала Уилсона для доли successes / n."""
    # TODO: n == 0 -> 0.0; successes вне 0..n -> ValueError
    # TODO: p = successes / n; вернуть max(0.0, (p + z²/(2n) - z·sqrt(p(1-p)/n + z²/(4n²))) / (1 + z²/n))
    ...


def check_guardrails(report: ShadowReport, guardrails: Iterable[Guardrail]) -> list[RouteVerdict]:
    # TODO: по одному RouteVerdict на каждое ограничение (в порядке guardrails)
    # TODO: n < min_samples -> action "collect" (данных мало, решения нет)
    # TODO: иначе, если нижняя граница Уилсона доли cheap_worse > max_worse_rate -> "rollback"
    #       (даже в лучшем случае интервала порог нарушен)
    # TODO: иначе, если наблюдаемая worse_rate > max_worse_rate -> "watch" (превышение может быть шумом)
    # TODO: иначе "keep"; в reason коротко записать причину (например, "worse 12.0% > 8.0%")
    ...
