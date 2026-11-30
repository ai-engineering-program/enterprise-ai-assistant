from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Protocol, Sequence

from app.structured.repair import RepairIteration
from app.structured.retry import (
    OUTCOME_FAILED,
    OUTCOME_OK,
    PURPOSE_GENERATION,
    CostFn,
)


__all__ = [
    "STAGE_GENERATION",
    "STAGE_RETRY",
    "STAGE_REPAIR",
    "STAGE_ESCALATION",
    "STAGE_LOCAL_REPAIR",
    "STAGE_CACHE_MISS",
    "STAGE_CACHE_HIT",
    "STAGES",
    "REASON_USEFUL",
    "REASON_FAILED",
    "REASON_REPAIR",
    "REASON_ESCALATION",
    "REASON_SCHEMA_RESEND",
    "REASON_CACHE_MISS",
    "make_contract_id",
    "TokenEntry",
    "EntryLoss",
    "StageTotals",
    "LedgerReport",
    "SpendSink",
    "stage_for_row",
    "classify_entry",
    "TokenLedger",
]

# Этапы цепочки. У каждого записи свой смысл в отчёте.
STAGE_GENERATION = "generation"      # первая попытка получить объект
STAGE_RETRY = "retry"                # повтор генерации (попытка 2 и далее, та же модель)
STAGE_REPAIR = "repair"              # запрос на исправление (урок 4.2)
STAGE_ESCALATION = "escalation"      # повтор на более сильной модели (урок 4.4)
STAGE_LOCAL_REPAIR = "local_repair"  # детерминированная правка кодом (урок 4.3): 0 токенов, 0 рублей
STAGE_CACHE_MISS = "cache_miss"      # вызов, которому полагалось попасть в кеш, но он промахнулся (модуль 6)
STAGE_CACHE_HIT = "cache_hit"        # запрос обслужен из кеша: 0 токенов модели
STAGES = (
    STAGE_GENERATION,
    STAGE_RETRY,
    STAGE_REPAIR,
    STAGE_ESCALATION,
    STAGE_LOCAL_REPAIR,
    STAGE_CACHE_MISS,
    STAGE_CACHE_HIT,
)

# Почему токены записи считаются потерянными (REASON_USEFUL — не потерянные).
REASON_USEFUL = "useful"
REASON_FAILED = "failed_attempt"         # попытка не дала валидного объекта
REASON_REPAIR = "repair"                 # весь расход repair-итерации
REASON_ESCALATION = "escalation"         # весь расход эскалации
REASON_SCHEMA_RESEND = "schema_resend"   # повторная отправка схемы в успешном retry
REASON_CACHE_MISS = "cache_miss"         # переплата за префикс, который должен был прийти из кеша (только рубли)


def make_contract_id(name: str, version: str) -> str:
    # Готово: идентификатор контракта в формате name@version (как OutputContract.contract_id, урок 1.4)
    return f"{name}@{version}"


@dataclass(frozen=True)
class TokenEntry:
    """Одна строка журнала: один вызов (или одно бесплатное событие) на одном этапе одного контракта."""

    contract_id: str                    # name@version
    stage: str                          # один из STAGES
    model: str
    input_tokens: int = 0               # ВСЕ входные токены вызова, включая схему и кешированные
    output_tokens: int = 0
    cost_rub: float = 0.0
    outcome: str = OUTCOME_OK           # OUTCOME_OK / OUTCOME_FAILED: дала ли попытка валидный объект
    schema_tokens: int = 0              # сколько из input_tokens занимает схема контракта
    cached_input_tokens: int = 0        # часть input_tokens, прочитанная из кеша (учёт — простым полем)
    missed_cache_rub: float = 0.0       # переплата из-за кеш-промаха, уже входящая в cost_rub
    request_id: str = ""                # сквозной id запроса; пустой — запись считается отдельным запросом
    tenant: str = ""                    # подразделение для BudgetLedger
    user: str = ""                      # псевдоним сотрудника для BudgetLedger

    @property
    def total_tokens(self) -> int:
        # Готово
        return self.input_tokens + self.output_tokens


@dataclass(frozen=True)
class EntryLoss:
    """Результат классификации одной записи."""

    lost_input_tokens: int = 0
    lost_output_tokens: int = 0
    lost_rub: float = 0.0
    reason: str = REASON_USEFUL

    @property
    def lost_tokens(self) -> int:
        # Готово
        return self.lost_input_tokens + self.lost_output_tokens


@dataclass
class StageTotals:
    """Итоги по одному ключу отчёта (этапу или контракту)."""

    calls: int = 0
    tokens: int = 0
    lost_tokens: int = 0
    rub: float = 0.0
    lost_rub: float = 0.0

    @property
    def useful_tokens(self) -> int:
        # Готово
        return self.tokens - self.lost_tokens

    @property
    def useful_rub(self) -> float:
        # Готово
        return round(self.rub - self.lost_rub, 6)


@dataclass
class LedgerReport:
    total_tokens: int = 0
    lost_tokens: int = 0
    total_rub: float = 0.0
    lost_rub: float = 0.0
    by_stage: dict[str, StageTotals] = field(default_factory=dict)
    by_contract: dict[str, StageTotals] = field(default_factory=dict)
    lost_tokens_by_reason: dict[str, int] = field(default_factory=dict)

    @property
    def useful_tokens(self) -> int:
        # Готово
        return self.total_tokens - self.lost_tokens

    @property
    def useful_rub(self) -> float:
        # Готово
        return round(self.total_rub - self.lost_rub, 6)

    @property
    def lost_token_share(self) -> float:
        # Готово: пустой журнал -> 0.0, а не ZeroDivisionError
        return self.lost_tokens / self.total_tokens if self.total_tokens else 0.0

    @property
    def lost_rub_share(self) -> float:
        # Готово
        return self.lost_rub / self.total_rub if self.total_rub else 0.0


class SpendSink(Protocol):
    """Куда передаём расходы: BudgetLedger из app/routing/budget.py (курс 5) удовлетворяет этому протоколу."""

    def record(self, tenant: str, user: str, cost_rub: float) -> None: ...


def stage_for_row(row: Mapping[str, Any], first_model: str) -> str:
    # TODO: purpose == "repair" -> STAGE_REPAIR
    # TODO: иначе attempt <= 1 -> STAGE_GENERATION
    # TODO: иначе model != first_model -> STAGE_ESCALATION (смена модели при повторе — эскалация)
    # TODO: иначе STAGE_RETRY
    # Строка — элемент AttemptLog.to_rows() (урок 4.1): ключи purpose, attempt, model
    ...


def classify_entry(entry: TokenEntry, cost_fn: CostFn | None = None) -> EntryLoss:
    # TODO: порядок правил важен, первое сработавшее побеждает:
    #   1. outcome != OUTCOME_OK            -> потеряно ВСЁ (вход и выход, вся стоимость), REASON_FAILED
    #   2. stage == STAGE_REPAIR            -> потеряно всё, REASON_REPAIR
    #   3. stage == STAGE_ESCALATION        -> потеряно всё, REASON_ESCALATION
    #   4. stage == STAGE_RETRY             -> потеряна только повторно отправленная схема:
    #        lost_input = min(schema_tokens, input_tokens); lost_output = 0; reason REASON_SCHEMA_RESEND
    #        рубли: cost_fn(model, lost_input, 0), если cost_fn задана, иначе cost_rub * lost_input / total_tokens
    #        (при total_tokens == 0 — 0); не больше cost_rub
    #   5. иначе (generation, cache_*, local_repair) -> токены полезны
    # TODO: во всех случаях, кроме 1-3, missed_cache_rub добавляется к lost_rub (токенов не добавляет),
    #       но суммарно lost_rub не больше cost_rub; если остались только такие рубли — reason REASON_CACHE_MISS
    # TODO: рубли округлять до 6 знаков
    ...


class TokenLedger:
    """Журнал токенов и стоимости по этапам и контрактам."""

    def __init__(self, cost_fn: CostFn | None = None) -> None:
        # TODO: сохранить cost_fn; пустой список записей; множество индексов уже переданных в бюджет записей
        ...

    def __len__(self) -> int:
        # TODO: число записей
        ...

    @property
    def entries(self) -> tuple[TokenEntry, ...]:
        # TODO: неизменяемая копия списка записей
        ...

    def add(self, entry: TokenEntry) -> TokenEntry:
        # TODO: stage не из STAGES, отрицательные токены/рубли, cached_input_tokens > input_tokens,
        #       schema_tokens > input_tokens -> ValueError
        # TODO: сохранить запись и вернуть её
        ...

    def add_attempt_rows(
        self,
        rows: Iterable[Mapping[str, Any]],
        *,
        contract_id: str,
        schema_tokens: int = 0,
        request_id: str = "",
        tenant: str = "",
        user: str = "",
    ) -> list[TokenEntry]:
        # TODO: rows — результат AttemptLog.to_rows() (урок 4.1), порядок попыток сохранить
        # TODO: first_model — model первой строки; этап каждой строки — stage_for_row
        # TODO: outcome брать из строки; токены и cost_rub — input_tokens, output_tokens, cost_rub
        # TODO: schema_tokens записывать только в строки purpose == "generation" (в repair-запросе схемы нет)
        # TODO: добавить через add и вернуть список; пустой rows -> []
        ...

    def add_repair_iterations(
        self,
        iterations: Iterable[RepairIteration],
        *,
        contract_id: str,
        model: str,
        request_id: str = "",
        tenant: str = "",
        user: str = "",
    ) -> list[TokenEntry]:
        # TODO: RepairIteration (урок 4.2) не хранит модель и рубли: модель приходит параметром,
        #       стоимость = self._cost_fn(model, input_tokens, output_tokens); cost_fn=None -> ValueError
        # TODO: этап STAGE_REPAIR; outcome ok, если итерация принята (accepted) и errors_after пусты, иначе failed
        # TODO: токены — input_tokens/output_tokens итерации
        ...

    def add_local_repair(self, *, contract_id: str, steps: int = 1, request_id: str = "", tenant: str = "", user: str = "") -> TokenEntry:
        # TODO: steps < 0 -> ValueError (шаги — число правок из журнала RepairStep, урок 4.3; в записи не хранятся)
        # TODO: запись STAGE_LOCAL_REPAIR: model "local", 0 токенов, 0 рублей, outcome ok
        ...

    def add_cache_event(
        self,
        *,
        hit: bool,
        contract_id: str,
        model: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cost_rub: float = 0.0,
        cached_input_tokens: int = 0,
        missed_cache_rub: float = 0.0,
        schema_tokens: int = 0,
        request_id: str = "",
        tenant: str = "",
        user: str = "",
    ) -> TokenEntry:
        # TODO: hit=True  -> STAGE_CACHE_HIT: запрос обслужен без вызова модели, токены и рубли обязаны быть 0, иначе ValueError
        # TODO: hit=False -> STAGE_CACHE_MISS: обычная запись о вызове модели с переданными токенами и missed_cache_rub
        ...

    def report(self, contract_id: str | None = None) -> LedgerReport:
        # TODO: по записям (или только по одному contract_id): суммы токенов и рублей, потерянные через classify_entry
        # TODO: by_stage и by_contract: calls = число записей, tokens, lost_tokens, rub, lost_rub
        # TODO: lost_tokens_by_reason — потерянные токены по причинам (без REASON_USEFUL и без нулевых)
        # TODO: рубли округлять до 6 знаков
        ...

    def flush_to_budget(self, sink: SpendSink) -> float:
        # TODO: записи, ещё не переданные в бюджет, сгруппировать по (tenant, user, request_id):
        #       ОДНА sink.record(tenant, user, сумма cost_rub) на запрос, а не на попытку,
        #       иначе часовая квота запросов в BudgetLedger считает ретраи как отдельные запросы
        # TODO: запись с пустым request_id — отдельный запрос
        # TODO: пометить записи переданными: повторный flush не должен удвоить расход; вернуть переданную сумму (6 знаков)
        # TODO: tenant пустой — передавать как есть (BudgetLedger сам отнесёт к unknown)
        ...
