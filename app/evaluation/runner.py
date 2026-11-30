from __future__ import annotations

import asyncio
import inspect
import json
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Mapping, Protocol, Sequence

from app.economics.token_ledger import STAGE_CACHE_HIT, STAGE_GENERATION, TokenEntry
from app.evaluation.cases import (
    SCHEMA_VERSION,
    CaseResult,
    EvalCase,
    EvalRun,
    MetricScore,
    SystemVersion,
)

__all__ = [
    "ERROR_BUDGET",
    "ERROR_TIMEOUT",
    "ClockFn",
    "SystemOutput",
    "EvalSystem",
    "Scorer",
    "LedgerLike",
    "ResponseCache",
    "InMemoryResponseCache",
    "cache_key",
    "BudgetTracker",
    "RunnerConfig",
    "RunStats",
    "EvalRunner",
    "save_run_jsonl",
    "load_run_jsonl",
]

ERROR_BUDGET = "budget_exceeded"     # кейс не запускался: лимит стоимости уже исчерпан
ERROR_TIMEOUT = "timeout"            # префикс ошибки кейса, не уложившегося в timeout_s

ClockFn = Callable[[], float]        # монотонные секунды; в тестах подменяется фейком


@dataclass(frozen=True)
class SystemOutput:
    """Что возвращает оцениваемая система на один кейс."""

    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost_rub: float = 0.0
    metadata: Mapping[str, Any] = field(default_factory=dict)


class EvalSystem(Protocol):
    """Оцениваемая система: async-callable. Может вернуть SystemOutput или просто строку."""

    async def __call__(self, case: EvalCase) -> SystemOutput | str: ...


class Scorer(Protocol):
    """Точка подключения метрик (урок 1.3): (кейс, результат) -> одна оценка или несколько.

    Scorer может быть обычной функцией или корутиной (судья-LLM). Имя берётся из атрибута name,
    иначе из __name__.
    """

    def __call__(
        self, case: EvalCase, result: CaseResult
    ) -> MetricScore | Sequence[MetricScore] | Awaitable[MetricScore | Sequence[MetricScore]]: ...


class LedgerLike(Protocol):
    """Минимум от TokenLedger курса 6: метод add(entry). Настоящий TokenLedger ему удовлетворяет."""

    def add(self, entry: TokenEntry) -> Any: ...


class ResponseCache(Protocol):
    def get(self, key: str) -> SystemOutput | None: ...

    def set(self, key: str, value: SystemOutput) -> None: ...


class InMemoryResponseCache:
    """Кэш ответов в памяти процесса."""

    def __init__(self) -> None:
        # TODO: словарь key -> SystemOutput
        ...

    def __len__(self) -> int:
        # TODO: число записей
        ...

    def get(self, key: str) -> SystemOutput | None:
        # TODO: значение или None
        ...

    def set(self, key: str, value: SystemOutput) -> None:
        # TODO: сохранить
        ...


def cache_key(system: SystemVersion, case: EvalCase) -> str:
    # TODO: "<system.fingerprint()>:<case.input_hash()>".
    #       Один input_hash без отпечатка системы нельзя: после правки промпта вы получите
    #       старые ответы и «прогон» ничего не проверит
    ...


class BudgetTracker:
    """Лимит стоимости прогона в рублях. None — лимита нет."""

    def __init__(self, max_cost_rub: float | None = None) -> None:
        # TODO: max_cost_rub < 0 -> ValueError; spent_rub = 0.0
        ...

    @property
    def spent_rub(self) -> float:
        # TODO: сколько потрачено
        ...

    @property
    def exhausted(self) -> bool:
        # TODO: True, если лимит задан и spent_rub >= лимита (при лимите 0 — сразу исчерпан)
        ...

    def charge(self, cost_rub: float) -> None:
        # TODO: cost_rub < 0 -> ValueError; прибавить к spent_rub
        ...


@dataclass(frozen=True)
class RunnerConfig:
    concurrency: int = 8                 # сколько кейсов одновременно выполняет система
    timeout_s: float | None = None       # лимит времени на один вызов системы; None — без лимита
    max_cost_rub: float | None = None    # бюджет прогона; None — без лимита
    use_cache: bool = True

    def __post_init__(self) -> None:
        # TODO: concurrency < 1 -> ValueError; timeout_s <= 0 (если задан) -> ValueError
        ...


@dataclass(frozen=True)
class RunStats:
    """Служебная статистика последнего прогона (в EvalRun не попадает)."""

    system_calls: int = 0
    cache_hits: int = 0
    skipped_budget: int = 0
    errors: int = 0
    spent_rub: float = 0.0


def _utc_now_iso() -> str:
    # Готово: значение по умолчанию для часов created_at
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _scorer_name(scorer: Any) -> str:
    # Готово
    return str(getattr(scorer, "name", None) or getattr(scorer, "__name__", type(scorer).__name__))


class EvalRunner:
    """Асинхронный eval-раннер: система + кейсы -> EvalRun."""

    def __init__(
        self,
        system: EvalSystem,
        version: SystemVersion,
        *,
        scorers: Sequence[Scorer] = (),
        cache: ResponseCache | None = None,
        ledger: LedgerLike | None = None,
        config: RunnerConfig | None = None,
        clock: ClockFn = time.perf_counter,
        now: Callable[[], str] = _utc_now_iso,
    ) -> None:
        # TODO: сохранить аргументы; config по умолчанию RunnerConfig(); cache=None -> InMemoryResponseCache()
        # TODO: last_stats = RunStats()
        ...

    async def run(
        self,
        cases: Sequence[EvalCase],
        *,
        dataset_version: str,
        run_id: str | None = None,
    ) -> EvalRun:
        # TODO: повторяющиеся case_id -> ValueError ДО запуска системы
        # TODO: BudgetTracker из config.max_cost_rub и asyncio.Semaphore(config.concurrency)
        # TODO: запустить _run_one для всех кейсов через asyncio.gather; результаты — в порядке cases,
        #       а не в порядке завершения
        # TODO: created_at = self._now(); run_id по умолчанию f"{version.fingerprint()}-{created_at}"
        # TODO: заполнить self.last_stats и вернуть EvalRun(run_id, version, dataset_version, results, created_at)
        ...

    async def _run_one(self, case: EvalCase, sem: asyncio.Semaphore, budget: BudgetTracker) -> CaseResult:
        # TODO: async with sem. Проверка бюджета — ВНУТРИ семафора, после ожидания очереди:
        #       если budget.exhausted -> CaseResult(case_id, error=ERROR_BUDGET, metadata={"skipped": True}), систему не вызывать
        # TODO: ключ кэша = cache_key(version, case); при use_cache и попадании: система НЕ вызывается,
        #       latency_s=0, токены и cost_rub = 0, metadata["cache_hit"] = True; в ledger — запись STAGE_CACHE_HIT
        # TODO: промах: замерить latency_s по self._clock, вызвать систему (с asyncio.wait_for, если задан timeout_s).
        #       str от системы превратить в SystemOutput(text=...)
        # TODO: Exception от системы (в том числе TimeoutError) -> CaseResult(error="ТипИсключения: сообщение",
        #       для таймаута — error начинается с ERROR_TIMEOUT). asyncio.CancelledError НЕ глотать.
        #       Ошибочный ответ в кэш не класть
        # TODO: успех: положить в кэш (если use_cache), budget.charge(cost_rub), записать TokenEntry(STAGE_GENERATION)
        #       в ledger (contract_id=f"eval@{version.prompt_version}", model=version.model)
        # TODO: затем прогнать scorers -> _apply_scorers
        ...

    async def _apply_scorers(self, case: EvalCase, result: CaseResult) -> CaseResult:
        # TODO: для каждого scorer: вызвать (case, result); если вернулся awaitable (inspect.isawaitable) — await;
        #       одиночный MetricScore или последовательность -> добавить к scores
        # TODO: исключение scorer не роняет прогон: error = f"scorer {имя}: ТипИсключения: сообщение"
        #       (несколько ошибок через "; "), остальные scorers выполняются, ответ системы сохраняется
        # TODO: вернуть новый CaseResult через dataclasses.replace (результат неизменяем)
        ...


def save_run_jsonl(run: EvalRun, path: str | os.PathLike[str]) -> None:
    # TODO: формат JSONL, одна запись на строку (json.dumps(..., ensure_ascii=False, sort_keys=True)):
    #   1-я строка: {"type": "run", "schema_version": SCHEMA_VERSION, "run_id", "system": {...}, "dataset_version",
    #                "created_at", "num_results": число результатов}
    #   далее по строке на результат: {"type": "result", **result.to_dict()}
    # TODO: запись атомарная: сначала во временный файл рядом (path + ".tmp"), затем os.replace;
    #       родительские каталоги создать (Path.mkdir(parents=True, exist_ok=True))
    ...


def load_run_jsonl(path: str | os.PathLike[str]) -> EvalRun:
    # TODO: прочитать файл (utf-8), пустые строки пропускать
    # TODO: нет первой строки type == "run", другая schema_version, либо число result-строк != num_results
    #       (обрезанный файл) -> ValueError; неизвестный type -> ValueError
    # TODO: собрать EvalRun; результаты — в порядке файла
    ...
