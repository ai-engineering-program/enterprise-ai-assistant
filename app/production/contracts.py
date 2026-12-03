from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, Protocol, runtime_checkable

from app.hitl.approval import RISK_CRITICAL, RISK_HIGH, RISK_LOW, RISK_MEDIUM, RISKS
from app.reliability.deadline import MIN_STAGE_S
from app.reliability.vtime import ClockFn
from app.scaling.spillover import (
    DATA_CLASSES,
    DATA_INTERNAL,
    DATA_PERSONAL,
    DATA_PUBLIC,
    DATA_RESTRICTED,
    LOCAL_ONLY_DATA,
)

__all__ = [
    # классы данных (из app.scaling.spillover) и классы риска (из app.hitl.approval)
    "DATA_PUBLIC",
    "DATA_INTERNAL",
    "DATA_PERSONAL",
    "DATA_RESTRICTED",
    "DATA_CLASSES",
    "LOCAL_ONLY_DATA",
    "RISK_LOW",
    "RISK_MEDIUM",
    "RISK_HIGH",
    "RISK_CRITICAL",
    "RISKS",
    # слои
    "LAYER_GATEWAY",
    "LAYER_ROUTING",
    "LAYER_RETRIEVAL",
    "LAYER_CONTEXT",
    "LAYER_GENERATION",
    "LAYER_AGENT",
    "LAYERS",
    # правила контракта
    "RULE_MISSING_FIELD",
    "RULE_UNKNOWN_DATA_CLASS",
    "RULE_UNKNOWN_RISK",
    "RULE_INVALID_BUDGET",
    "RULE_INVALID_DEADLINE",
    "RULE_OVERSPENT",
    "RULE_DEADLINE",
    "RULE_TOKENS",
    "RULE_MONEY",
    "RULE_DATA_POLICY",
    "RULE_RETRY_OWNER",
    "RULE_CONFIG_DRIFT",
    "RULE_TRACE_MISMATCH",
    "RULE_BAD_OUTPUT",
    "RULE_UNKNOWN_LAYER",
    "RULES",
    # исключения
    "ContractError",
    "ContractViolation",
    "DeadlineExhausted",
    "BudgetExhausted",
    "DataPolicyViolation",
    # типы
    "RequestContext",
    "LayerOutput",
    "Layer",
    "AsyncLayer",
    "LayerContract",
    "DEFAULT_CONTRACTS",
    "Violation",
    "ContractGuard",
    "check_entry",
    "check_exit",
]

# --- слои -----------------------------------------------------------------------------------------------------
LAYER_GATEWAY = "gateway"          # вход: аутентификация, класс данных, единый кэш ответов
LAYER_ROUTING = "routing"          # выбор модели; единственный владелец проверки политики данных
LAYER_RETRIEVAL = "retrieval"      # поиск по знаниям с фильтром прав
LAYER_CONTEXT = "context"          # сборка контекста под бюджет токенов
LAYER_GENERATION = "generation"    # вызов LLM; единственный владелец retry
LAYER_AGENT = "agent"              # агентный цикл поверх остальных слоёв
LAYERS = (LAYER_GATEWAY, LAYER_ROUTING, LAYER_RETRIEVAL, LAYER_CONTEXT, LAYER_GENERATION, LAYER_AGENT)

# --- правила контракта: что именно нарушено ---------------------------------------------------------------
RULE_MISSING_FIELD = "missing_field"
RULE_UNKNOWN_DATA_CLASS = "unknown_data_class"
RULE_UNKNOWN_RISK = "unknown_risk"
RULE_INVALID_BUDGET = "invalid_budget"
RULE_INVALID_DEADLINE = "invalid_deadline"
RULE_OVERSPENT = "overspent"
RULE_DEADLINE = "deadline"
RULE_TOKENS = "tokens"
RULE_MONEY = "money"
RULE_DATA_POLICY = "data_policy"
RULE_RETRY_OWNER = "retry_owner"
RULE_CONFIG_DRIFT = "config_drift"
RULE_TRACE_MISMATCH = "trace_mismatch"
RULE_BAD_OUTPUT = "bad_output"
RULE_UNKNOWN_LAYER = "unknown_layer"
RULES = (
    RULE_MISSING_FIELD,
    RULE_UNKNOWN_DATA_CLASS,
    RULE_UNKNOWN_RISK,
    RULE_INVALID_BUDGET,
    RULE_INVALID_DEADLINE,
    RULE_OVERSPENT,
    RULE_DEADLINE,
    RULE_TOKENS,
    RULE_MONEY,
    RULE_DATA_POLICY,
    RULE_RETRY_OWNER,
    RULE_CONFIG_DRIFT,
    RULE_TRACE_MISMATCH,
    RULE_BAD_OUTPUT,
    RULE_UNKNOWN_LAYER,
)

_EPS = 1e-9


# --- исключения -----------------------------------------------------------------------------------------------
class ContractError(Exception):
    """Базовое нарушение контракта слоя: кто (layer), что (rule) и подробности (detail)."""

    def __init__(self, layer: str, rule: str, detail: str = "") -> None:
        self.layer = layer
        self.rule = rule
        self.detail = detail
        super().__init__(f"[{layer}] {rule}: {detail}" if detail else f"[{layer}] {rule}")


class ContractViolation(ContractError):
    """Структурное нарушение: пустое поле, неизвестный класс, дрейф версии конфигурации, чужой trace_id."""


class DeadlineExhausted(ContractError):
    """Срок запроса кончился до входа в слой или слой вышел за свой срок. Ретраить нельзя."""


class BudgetExhausted(ContractError):
    """Бюджет токенов (rule=tokens) или денег (rule=money) исчерпан или был бы превышен списанием."""


class DataPolicyViolation(ContractError):
    """Слой сделал внешний вызов там, где политика данных его запрещает."""


# --- контекст запроса -----------------------------------------------------------------------------------------
@dataclass(frozen=True)
class RequestContext:
    """Сквозной неизменяемый контекст запроса. Любое «изменение» возвращает новый объект."""

    trace_id: str
    tenant: str
    user: str
    config_version: str
    started_at: float                 # время создания контекста по часам системы, секунды
    deadline_at: float                # абсолютный срок на тех же часах
    tokens_budget: int                # бюджет токенов ЭТОГО контекста (у дочернего — выделенный кусок)
    money_budget_rub: float           # бюджет денег этого контекста, рубли
    tokens_spent: int = 0
    money_spent_rub: float = 0.0
    data_class: str = DATA_INTERNAL
    risk: str = RISK_LOW
    external_allowed: bool = True     # политика тенанта: можно ли вообще уходить за периметр
    stage: str = "root"
    path: tuple[str, ...] = ()        # цепочка слоёв от корня до этого контекста

    @classmethod
    def new(
        cls,
        *,
        trace_id: str,
        tenant: str,
        user: str,
        config_version: str,
        now: float,
        deadline_s: float,
        tokens_budget: int,
        money_budget_rub: float,
        data_class: str = DATA_INTERNAL,
        risk: str = RISK_LOW,
        external_allowed: bool = True,
    ) -> RequestContext:
        # TODO: собрать контекст: started_at=now, deadline_at=now + deadline_s, остальные поля как переданы
        # TODO: вызвать validate() у созданного контекста (он бросает ContractViolation) и вернуть его
        ...

    def validate(self) -> None:
        # TODO: бросать ContractViolation(self.stage, <RULE_*>, detail) в таком порядке проверок:
        #   1. trace_id, tenant, user, config_version - непустые строки (пробелы не считаются) -> RULE_MISSING_FIELD,
        #      в detail - имя поля
        #   2. data_class из DATA_CLASSES -> иначе RULE_UNKNOWN_DATA_CLASS
        #   3. risk из RISKS -> иначе RULE_UNKNOWN_RISK
        #   4. started_at и deadline_at конечны и deadline_at >= started_at -> иначе RULE_INVALID_DEADLINE
        #   5. бюджеты и списания конечны и не отрицательны -> иначе RULE_INVALID_BUDGET
        #   6. tokens_spent <= tokens_budget и money_spent_rub <= money_budget_rub (с допуском _EPS) -> RULE_OVERSPENT
        ...

    def remaining_s(self, now: float) -> float:
        # TODO: сколько секунд осталось до deadline_at; не отрицательное
        ...

    @property
    def tokens_left(self) -> int:
        # TODO: остаток токенов, не отрицательный
        ...

    @property
    def money_left_rub(self) -> float:
        # TODO: остаток денег, не отрицательный
        ...

    @property
    def may_use_external(self) -> bool:
        # TODO: можно ли уходить за периметр: политика тенанта разрешает И класс данных не из LOCAL_ONLY_DATA
        ...

    def child(
        self,
        stage: str,
        *,
        now: float,
        max_s: float | None = None,
        tokens: int | None = None,
        money_rub: float | None = None,
    ) -> RequestContext:
        if not isinstance(stage, str) or not stage.strip():
            raise ContractViolation(self.stage, RULE_MISSING_FIELD, "stage")
        if max_s is not None and not max_s > 0:
            raise ValueError("max_s должен быть положительным")
        if tokens is not None and tokens < 0:
            raise ValueError("tokens не может быть отрицательным")
        if money_rub is not None and money_rub < 0:
            raise ValueError("money_rub не может быть отрицательным")
        # TODO: (проверки аргументов выше уже готовы)
        #   - если срок родителя исчерпан (remaining_s(now) <= 0) -> DeadlineExhausted(stage, RULE_DEADLINE, ...)
        #   - срок ребёнка: now + min(max_s, остаток родителя); max_s=None -> весь остаток
        #   - бюджеты ребёнка: min(запрошенное, остаток родителя); None -> весь остаток; списания ребёнка обнулены
        #   - started_at=now, stage=stage, path=self.path + (stage,); остальные поля наследуются (replace)
        #   - нулевой остаток бюджета ребёнку НЕ запрещает быть созданным: это решает контракт слоя (check_entry)
        ...

    def charge(self, tokens: int = 0, money_rub: float = 0.0) -> RequestContext:
        # TODO: отрицательные значения -> ValueError
        # TODO: tokens > tokens_left -> BudgetExhausted(self.stage, RULE_TOKENS, ...); money_rub > money_left_rub
        #       (с допуском _EPS) -> BudgetExhausted(..., RULE_MONEY, ...); сначала проверяются токены
        # TODO: вернуть НОВЫЙ контекст с увеличенными tokens_spent и money_spent_rub (не больше бюджета);
        #       при отказе ничего не меняется
        ...

    def absorb(self, child: RequestContext) -> RequestContext:
        # TODO: чужой trace_id у child -> ContractViolation(child.stage, RULE_TRACE_MISMATCH, ...)
        # TODO: вернуть self с добавленным расходом ребёнка (через charge: если параллельные дети вместе
        #       превысили бюджет родителя, BudgetExhausted бросит charge)
        ...


# --- вход и выход слоя ----------------------------------------------------------------------------------------
@dataclass(frozen=True)
class LayerOutput:
    """Что слой обязан сообщить о своей работе (вместе с полезным результатом payload)."""

    payload: Any = None
    tokens_used: int = 0
    cost_rub: float = 0.0
    external_call: bool = False       # был ли вызов за периметр (облачная модель, внешний API)
    retries: int = 0                  # сколько повторных попыток сделал слой внутри себя
    config_version: str = ""          # версия конфигурации, с которой работал слой ("" - слой без версии)


@runtime_checkable
class Layer(Protocol):
    """Синхронный слой: вход (ctx, payload), выход LayerOutput."""

    name: str

    def handle(self, ctx: RequestContext, payload: Any) -> LayerOutput: ...


@runtime_checkable
class AsyncLayer(Protocol):
    """Асинхронный вариант того же контракта (для боевых слоёв на asyncio)."""

    name: str

    async def handle(self, ctx: RequestContext, payload: Any) -> LayerOutput: ...


@dataclass(frozen=True)
class LayerContract:
    layer: str
    min_remaining_s: float = MIN_STAGE_S    # меньше этого остатка слой не вызываем
    needs_tokens: bool = False              # слою нужен ненулевой остаток токенов
    needs_money: bool = False               # слою нужен ненулевой остаток денег
    may_call_external: bool = False         # вправе ли слой вообще ходить за периметр
    max_retries: int = 0                    # сколько повторов слой вправе делать сам (владелец retry - один)


DEFAULT_CONTRACTS: Mapping[str, LayerContract] = MappingProxyType(
    {
        LAYER_GATEWAY: LayerContract(LAYER_GATEWAY),
        LAYER_ROUTING: LayerContract(LAYER_ROUTING),
        LAYER_RETRIEVAL: LayerContract(LAYER_RETRIEVAL),
        LAYER_CONTEXT: LayerContract(LAYER_CONTEXT),
        LAYER_GENERATION: LayerContract(
            LAYER_GENERATION,
            min_remaining_s=1.0,
            needs_tokens=True,
            needs_money=True,
            may_call_external=True,
            max_retries=2,
        ),
        LAYER_AGENT: LayerContract(LAYER_AGENT, min_remaining_s=1.0, needs_tokens=True, needs_money=True),
    }
)


@dataclass(frozen=True)
class Violation:
    layer: str
    rule: str
    trace_id: str
    tenant: str
    at_s: float
    detail: str = ""


# --- проверки на границах ---------------------------------------------------------------------------------------
def check_entry(contract: LayerContract, ctx: RequestContext, now: float) -> None:
    # TODO: ctx.validate()
    # TODO: остаток срока <= 0 или меньше contract.min_remaining_s -> DeadlineExhausted(contract.layer, RULE_DEADLINE, ...)
    # TODO: contract.needs_tokens и токенов не осталось -> BudgetExhausted(..., RULE_TOKENS, ...);
    #       contract.needs_money и денег не осталось -> BudgetExhausted(..., RULE_MONEY, ...)
    ...


def check_exit(contract: LayerContract, ctx: RequestContext, out: LayerOutput, now: float) -> None:
    # TODO: проверки в таком порядке (ctx - контекст, который получил слой):
    #   1. tokens_used, cost_rub, retries отрицательные или cost_rub не конечно -> ContractViolation, RULE_BAD_OUTPUT
    #   2. out.external_call, но слой не вправе (contract.may_call_external) или контекст не разрешает
    #      (ctx.may_use_external) -> DataPolicyViolation, RULE_DATA_POLICY
    #   3. out.retries > contract.max_retries -> ContractViolation, RULE_RETRY_OWNER
    #   4. out.config_version непустая и не равна ctx.config_version -> ContractViolation, RULE_CONFIG_DRIFT
    #   5. now > ctx.deadline_at (слой вышел за свой срок) -> DeadlineExhausted, RULE_DEADLINE
    ...


class ContractGuard:
    def __init__(self, clock: ClockFn, contracts: Mapping[str, LayerContract] = DEFAULT_CONTRACTS) -> None:
        self._clock = clock
        self._contracts = contracts
        self.violations: list[Violation] = []

    def call(
        self,
        layer: Layer,
        ctx: RequestContext,
        payload: Any = None,
        *,
        max_s: float | None = None,
    ) -> tuple[LayerOutput, RequestContext]:
        # TODO: найти контракт слоя по layer.name; нет контракта -> ContractViolation(layer.name, RULE_UNKNOWN_LAYER, ...)
        # TODO: check_entry -> child = ctx.child(layer.name, now=..., max_s=max_s) -> layer.handle(child, payload)
        #       -> check_exit -> child.charge(out.tokens_used, out.cost_rub) -> ctx.absorb(settled)
        #       Время берите из self._clock() заново перед каждой проверкой (слой мог двигать часы)
        # TODO: любое ContractError, возникшее в этой цепочке, записать в self.violations как Violation
        #       (exc.layer, exc.rule, ctx.trace_id, ctx.tenant, self._clock(), exc.detail) и поднять дальше
        # TODO: возвращает (LayerOutput, новый контекст родителя); при отказе родительский ctx не меняется
        ...

    def counts_by_rule(self) -> dict[str, int]:
        return dict(Counter(v.rule for v in self.violations))
