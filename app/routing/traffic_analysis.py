from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


__all__ = [
    "CATEGORIES",
    "LogRecord",
    "load_log",
    "normalize_text",
    "category_shares",
    "cost_shares",
    "hourly_volume",
    "window_shares",
    "head_coverage",
]


CATEGORIES = ("simple", "medium", "complex")


@dataclass(frozen=True)
class LogRecord:
    """Одна строка журнала запросов ассистента «Навигатор»."""

    request_id: str
    timestamp: datetime
    department: str
    text: str
    category: str | None  # None — запрос ещё не размечен
    input_tokens: int
    output_tokens: int
    cost_rub: float


def load_log(path: str | Path) -> list[LogRecord]:
    # TODO: прочитать JSON Lines (UTF-8), по одной записи на строку
    # TODO: пустые строки пропускать
    # TODO: timestamp разобрать через datetime.fromisoformat
    # TODO: отсутствующее или null-поле "category" -> category=None
    # TODO: category вне CATEGORIES -> ValueError (опечатки разметчика лучше ловить сразу)
    ...


def normalize_text(text: str) -> str:
    # TODO: привести к нижнему регистру, схлопнуть пробелы (в том числе по краям),
    #       убрать завершающие знаки '?', '!', '.' — чтобы «Привет!» и «привет»
    #       считались одной формулировкой
    ...


def category_shares(records: list[LogRecord]) -> dict[str, float]:
    # TODO: посчитать долю каждой категории среди РАЗМЕЧЕННЫХ записей
    # TODO: в результате всегда три ключа из CATEGORIES, сумма долей = 1.0
    # TODO: нет ни одной размеченной записи -> ValueError
    ...


def cost_shares(records: list[LogRecord]) -> dict[str, float]:
    # TODO: доля суммарного cost_rub по каждой категории среди размеченных записей
    # TODO: ключи и ошибки — как в category_shares; нулевая общая стоимость -> ValueError
    ...


def hourly_volume(records: list[LogRecord]) -> dict[int, int]:
    # TODO: число запросов по часам суток 0..23 (учитывать ВСЕ записи, и размеченные, и нет)
    # TODO: в результате всегда 24 ключа, часы без запросов — 0
    ...


def window_shares(
    records: list[LogRecord],
    start_hour: int,
    end_hour: int,
    weekdays: set[int] | None = None,
) -> dict[str, float]:
    # TODO: доли категорий только для записей с start_hour <= hour < end_hour
    # TODO: weekdays — множество дней недели (0 = понедельник ... 6 = воскресенье);
    #       None — любые дни
    # TODO: переиспользовать category_shares; пустой срез (нет размеченных) -> ValueError
    ...


def head_coverage(records: list[LogRecord], top_n: int) -> float:
    # TODO: какую долю ВСЕХ записей покрывают top_n самых частых формулировок
    #       (сравнение через normalize_text)
    # TODO: top_n <= 0 -> ValueError; пустой список записей -> 0.0
    ...
