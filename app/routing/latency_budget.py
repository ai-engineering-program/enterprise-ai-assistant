from __future__ import annotations

from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass

from app.routing.paths import ASYNC_PATH, FAST_PATH, SLOW_PATH, STAGE_SECONDS


__all__ = [
    "UNKNOWN_CLASS",
    "VERDICT_OK",
    "VERDICT_LATE_START",
    "VERDICT_LATE_FINISH",
    "VERDICT_LATE_BOTH",
    "STATUS_COMPLETED",
    "STATUS_ABANDONED",
    "LatencyBudget",
    "DEFAULT_BUDGETS",
    "BudgetVerdict",
    "budget_for",
    "check_budget",
    "compliance",
    "min_total_budget",
    "expected_latency",
    "AbandonmentLedger",
]

UNKNOWN_CLASS = "unknown"

# Вердикты проверки бюджета (урок 4.3).
VERDICT_OK = "ok"                    # уложились и по первому токену, и по полному времени
VERDICT_LATE_START = "late_start"    # первый токен позже бюджета, полное время в норме
VERDICT_LATE_FINISH = "late_finish"  # первый токен вовремя, полное время выше бюджета
VERDICT_LATE_BOTH = "late_both"      # нарушены оба бюджета

# Исход запроса для учёта брошенных диалогов.
STATUS_COMPLETED = "completed"       # клиент дождался последнего сообщения ответа
STATUS_ABANDONED = "abandoned"       # клиент закрыл соединение раньше


@dataclass(frozen=True)
class LatencyBudget:
    """Бюджет задержки маршрута: отдельно до первого признака ответа и до конца ответа, секунды."""

    ttft_s: float
    total_s: float
    early_signal: bool = True   # человек видит что-то раньше конца: поток слов, статус или ответ 202

    def __post_init__(self) -> None:
        # TODO: ttft_s <= 0 или total_s <= 0 -> ValueError
        # TODO: ttft_s > total_s -> ValueError
        # TODO: early_signal=False (ответ приходит целиком) и ttft_s != total_s -> ValueError:
        #       без раннего сигнала первое слово и конец ответа — один и тот же момент
        ...


# Бюджеты по ключу (путь, класс запроса). Значения — из таблицы урока 4.3.
DEFAULT_BUDGETS: dict[tuple[str, str], LatencyBudget] = {
    # TODO: заполните по таблице урока (ttft_s / total_s, секунды):
    #   (FAST_PATH, "simple")   2,0 / 2,0, без раннего сигнала (ответ целиком)
    #   (SLOW_PATH, "simple")   1,5 / 3,0
    #   (SLOW_PATH, "medium")   2,5 / 8,0
    #   (SLOW_PATH, "complex")  3,0 / 15,0
    #   (ASYNC_PATH, "complex") 0,3 / 180,0 (первый сигнал — ответ 202; 180 с — лимит выполнения из урока 4.1)
}


@dataclass(frozen=True)
class BudgetVerdict:
    ttft_ok: bool
    total_ok: bool
    verdict: str            # одно из VERDICT_*
    ttft_over_s: float      # на сколько секунд превышен бюджет первого токена (0,0, если не превышен)
    total_over_s: float     # то же для полного времени


def budget_for(path: str, request_class: str | None) -> LatencyBudget:
    # TODO: путь не из {FAST_PATH, SLOW_PATH, ASYNC_PATH} -> ValueError
    # TODO: точное совпадение (path, request_class) -> вернуть этот бюджет
    # TODO: иначе (класс None, «unknown» или для этого пути бюджета класса нет) — самый ЩАДЯЩИЙ бюджет
    #       пути, то есть с наибольшим total_s: «неясный запрос — на более высокий класс» (урок 1.3)
    ...


def check_budget(budget: LatencyBudget, ttft_s: float, total_s: float) -> BudgetVerdict:
    # TODO: отрицательные или нечисловые (NaN) значения, а также ttft_s > total_s -> ValueError
    # TODO: значение РАВНО бюджету — уложились (сравнение «<=»)
    # TODO: при early_signal=False первый токен совпадает с концом ответа: ttft_ok = total_ok,
    #       ttft_over_s = total_over_s, а вердикт — только VERDICT_OK или VERDICT_LATE_FINISH
    # TODO: иначе по паре (ttft_ok, total_ok): (True, True) -> OK, (False, True) -> LATE_START,
    #       (True, False) -> LATE_FINISH, (False, False) -> LATE_BOTH
    ...


def compliance(budget: LatencyBudget, samples: Iterable[tuple[float, float]]) -> dict | None:
    # TODO: samples — пары (ttft_s, total_s). Вернуть
    #       {"count": N, "ttft_within": доля, "total_within": доля, "both_within": доля уложившихся в оба бюджета}
    #       Доли — числа от 0 до 1. Пустой набор -> None. Использовать check_budget
    ...


def min_total_budget(ttft_budget_s: float, output_tokens: int, tokens_per_s: float, post_s: float = 0.0) -> float:
    # TODO: нижняя граница бюджета полного времени: ttft_budget_s + output_tokens / tokens_per_s + post_s.
    #       Здесь output_tokens — длина ответа, которую вы готовы покрыть (например, p95), post_s — стадии
    #       после генерации, которые ждёт человек. tokens_per_s <= 0 или отрицательные остальные -> ValueError
    ...


def expected_latency(
    pre_stages: Sequence[str],
    model_ttft_s: float,
    generation_s: float,
    post_stages: Sequence[str] = (),
    skip: Collection[str] = (),
) -> tuple[float, float]:
    # TODO: оценка (ttft, total) для конвейера. Время стадий — из STAGE_SECONDS.
    #       ttft  = сумма стадий pre_stages (кроме skip) + model_ttft_s
    #       total = ttft + generation_s + сумма стадий post_stages (кроме skip)
    #       Стадия не из STAGE_SECONDS (даже если она в skip) -> ValueError; отрицательные числа -> ValueError
    ...


class AbandonmentLedger:
    """Учёт брошенных запросов по разрезу (путь, класс). Хранит исходы, а не задержки: задержки — в latency_metrics."""

    def __init__(self) -> None:
        # TODO: счётчики и список ожиданий брошенных по ключу (path, request_class)
        ...

    def record(
        self,
        path: str,
        request_class: str,
        status: str,
        waited_s: float,
        first_token_seen: bool = False,
    ) -> None:
        # TODO: status не из {STATUS_COMPLETED, STATUS_ABANDONED} -> ValueError;
        #       waited_s отрицательное или NaN -> ValueError
        # TODO: сохранить исход. waited_s — сколько клиент ждал до конца ответа (завершённый)
        #       или до закрытия соединения (брошенный)
        ...

    def rate(self, path: str | None = None, request_class: str | None = None) -> float | None:
        # TODO: доля брошенных среди всех записей, подходящих под фильтр (None в фильтре — «любое значение»);
        #       нет записей -> None
        ...

    def seen_nothing_share(self, path: str | None = None, request_class: str | None = None) -> float | None:
        # TODO: среди БРОШЕННЫХ — доля тех, кто ушёл, не увидев ни одного токена (first_token_seen=False);
        #       нет брошенных -> None
        ...

    def median_wait_at_abandon(self, path: str | None = None, request_class: str | None = None) -> float | None:
        # TODO: медиана waited_s среди брошенных (statistics.median); нет брошенных -> None
        ...

    def summary(self) -> dict[tuple[str, str], dict]:
        # TODO: {(path, request_class): {"count": N, "abandoned": M, "rate": M / N, "seen_nothing_share": ... или None}}
        ...
