from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from app.production.assembly import Assembly, RetryPolicy
from app.production.contracts import (
    LAYER_CONTEXT,
    LAYER_GENERATION,
    LAYER_RETRIEVAL,
    LAYER_ROUTING,
    RISK_CRITICAL,
    RISK_HIGH,
    RULE_BAD_OUTPUT,
    RULE_TOKENS,
    BudgetExhausted,
    ContractError,
    ContractGuard,
    ContractViolation,
    DataPolicyViolation,
    DeadlineExhausted,
    LayerContract,
    RequestContext,
)
from app.production.testkit import EvalCase, SimRequest, SimSystem, SystemConfig
from app.reliability.vtime import ClockFn

__all__ = [
    "STATUS_OK",
    "STATUS_INVALID",
    "STATUS_ERROR",
    "STATUS_TIMEOUT",
    "STATUS_BUDGET",
    "STATUS_REJECTED",
    "STATUS_NO_MODEL",
    "REASON_EXTERNAL",
    "REASON_SCHEMA",
    "REASON_WINDOW",
    "REASON_UNKNOWN",
    "REPAIR_ERRORS_ONLY",
    "REPAIR_FULL_CONTEXT",
    "KIND_ANSWER",
    "KIND_REPAIR",
    "LIMIT_REQUESTED",
    "LIMIT_WINDOW",
    "LIMIT_BUDGET",
    "ENVELOPE_AUTO",
    "ENVELOPE_REVIEW",
    "ERR_PROVIDER",
    "ERR_INVALID",
    "SEAM_ROUTING_STRUCTURED",
    "SEAM_CONTEXT_LLM",
    "SEAM_RAG_CONTEXT",
    "SEAM_STRUCTURED_RELIABILITY",
    "SEAMS",
    "SEAM_KNOBS",
    "DEFAULT_MODELS",
    "ModelCaps",
    "OutputSchema",
    "PipelineParams",
    "QueryRequest",
    "RoutingDecision",
    "Passage",
    "ContextRequest",
    "BuiltContext",
    "GenerationRequest",
    "Generation",
    "CallSize",
    "TokenPlan",
    "Negotiation",
    "Envelope",
    "QueryResult",
    "SeamRow",
    "SeamReport",
    "ProviderError",
    "NoCompatibleModel",
    "estimate_tokens",
    "validate_output",
    "first_call_size",
    "repair_call_size",
    "incompatibility",
    "negotiate_model",
    "normalize_passages",
    "plan_tokens",
    "single_owner_contracts",
    "build_envelope",
    "QueryPipeline",
    "seam_loss_report",
]

# --- статусы результата -----------------------------------------------------------------------------------------
STATUS_OK = "ok"
STATUS_INVALID = "invalid_output"    # ответ не прошёл схему даже после repair
STATUS_ERROR = "error"              # ошибка провайдера или нарушение контракта слоя
STATUS_TIMEOUT = "timeout"          # срок запроса исчерпан
STATUS_BUDGET = "budget"            # бюджет токенов или денег исчерпан
STATUS_REJECTED = "rejected"        # политика данных
STATUS_NO_MODEL = "no_model"        # нет модели, совместимой со схемой, окном и политикой

# --- причины несовместимости модели ---------------------------------------------------------------------------------
REASON_EXTERNAL = "external_forbidden"   # облачная модель, а запросу нельзя за периметр
REASON_SCHEMA = "no_strict_json"         # модель не держит строгую JSON-схему
REASON_WINDOW = "context_window"         # промпт и ответ не помещаются в окно модели
REASON_UNKNOWN = "unknown_model"         # routing назвал модель, которой нет в реестре

REPAIR_ERRORS_ONLY = "errors_only"       # repair отправляет только ошибку и прошлый ответ
REPAIR_FULL_CONTEXT = "full_context"     # repair отправляет весь контекст заново (так было на staging)
KIND_ANSWER = "answer"
KIND_REPAIR = "repair"
LIMIT_REQUESTED = "requested"            # контекст ограничен тем, что нашёл retrieval
LIMIT_WINDOW = "window"                  # контекст ограничен окном модели
LIMIT_BUDGET = "budget"                  # контекст ограничен бюджетом токенов запроса
ENVELOPE_AUTO = "auto"
ENVELOPE_REVIEW = "needs_review"
ERR_PROVIDER = "provider_error"
ERR_INVALID = "invalid_output"

# --- стыки и ручки стенда, которые их чинят -------------------------------------------------------------------------
SEAM_ROUTING_STRUCTURED = "routing_structured"
SEAM_CONTEXT_LLM = "context_llm"
SEAM_RAG_CONTEXT = "rag_context"
SEAM_STRUCTURED_RELIABILITY = "structured_reliability"
SEAMS = (SEAM_ROUTING_STRUCTURED, SEAM_CONTEXT_LLM, SEAM_RAG_CONTEXT, SEAM_STRUCTURED_RELIABILITY)
SEAM_KNOBS: Mapping[str, tuple[str, ...]] = {
    SEAM_ROUTING_STRUCTURED: ("schema_aware_routing",),
    SEAM_CONTEXT_LLM: ("context_budget_tokens",),
    SEAM_RAG_CONTEXT: ("source_weights",),
    SEAM_STRUCTURED_RELIABILITY: (
        "structured_retry_on_errors",
        "structured_attempts",
        "routing_attempts",
        "repair_full_context",
    ),
}


# --- типы: модели, схема, параметры --------------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelCaps:
    """Возможности модели, которые routing должен учитывать (учебные значения)."""

    name: str
    context_tokens: int          # окно модели: промпт + ответ
    strict_json: bool            # держит ли строгую JSON-схему
    local: bool                  # работает на своих GPU (за периметр не уходит)
    rub_per_1k_tokens: float


DEFAULT_MODELS: Mapping[str, ModelCaps] = {
    "strong-default": ModelCaps("strong-default", 32000, True, False, 0.90),
    "mid-domestic": ModelCaps("mid-domestic", 16000, True, False, 0.35),
    "small-local": ModelCaps("small-local", 8192, False, True, 0.05),
}


@dataclass(frozen=True)
class OutputSchema:
    name: str
    tokens: int = 150                                   # сколько токенов схема занимает в промпте
    strict: bool = True                                 # нужна ли модели строгая поддержка схемы
    required: tuple[str, ...] = ("answer", "confidence")


@dataclass(frozen=True)
class PipelineParams:
    system_tokens: int = 400
    answer_tokens: int = 300
    error_tokens: int = 80                              # текст ошибок валидации в repair-запросе
    min_context_tokens: int = 200                       # меньше этого контекст бесполезен
    repair_mode: str = REPAIR_ERRORS_ONLY
    schema_aware: bool = True                           # False воспроизводит routing без учёта схемы
    review_threshold: float = 0.47                      # confidence ниже - на проверку человеком
    source_weights: Mapping[str, float] = field(default_factory=lambda: {"slack": 0.3})


# --- полезная нагрузка между слоями ----------------------------------------------------------------------------------
@dataclass(frozen=True)
class QueryRequest:
    request_id: str
    question: str
    tenant: str
    user: str
    question_tokens: int = 40
    data_class: str = "internal"
    risk: str = "low"


@dataclass(frozen=True)
class RoutingDecision:
    model: str


@dataclass(frozen=True)
class Passage:
    doc_id: str
    text: str
    tokens: int
    relevance: float
    source: str = "unknown"


@dataclass(frozen=True)
class ContextRequest:
    question: str
    passages: tuple[Passage, ...]
    budget_tokens: int


@dataclass(frozen=True)
class BuiltContext:
    text: str
    tokens: int
    doc_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class GenerationRequest:
    model: str
    kind: str                       # KIND_ANSWER или KIND_REPAIR
    prompt_tokens: int
    answer_tokens: int
    question: str
    context: str
    previous: str = ""              # прошлый ответ (для repair)
    errors: tuple[str, ...] = ()    # ошибки валидации (для repair)


@dataclass(frozen=True)
class Generation:
    text: str
    confidence: float = 1.0


class ProviderError(Exception):
    """Временная ошибка провайдера (таймаут, 5xx): слой не смог получить ответ."""


class NoCompatibleModel(ContractError):
    """Ни одна модель из реестра не подходит под схему, окно и политику данных."""


# --- результаты -------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class CallSize:
    prompt: int
    answer: int

    @property
    def total(self) -> int:
        return self.prompt + self.answer


@dataclass(frozen=True)
class TokenPlan:
    context_tokens: int             # сколько токенов контекста можно отдать context engine
    feasible: bool
    limit_by: str                   # LIMIT_*
    first: CallSize                 # первый вызов при этом контексте
    repair: CallSize | None         # repair-вызов (None, если повторов нет)
    repairs: int
    total_tokens: int               # худший случай: первый вызов + все repair


@dataclass(frozen=True)
class Negotiation:
    chosen: ModelCaps
    requested: str
    changed: bool
    reasons: tuple[str, ...] = ()   # почему запрошенная модель не подошла


@dataclass(frozen=True)
class Envelope:
    status: str                     # ENVELOPE_AUTO или ENVELOPE_REVIEW
    answer: str
    confidence: float
    reason: str                     # "risk", "low_confidence" или ""
    trace_id: str


@dataclass(frozen=True)
class QueryResult:
    request_id: str
    status: str
    answer: str = ""
    envelope: Envelope | None = None
    model: str = ""
    attempts: int = 0               # вызовов слоя generation, включая неудачные
    tokens_spent: int = 0
    cost_rub: float = 0.0
    stages: tuple[str, ...] = ()
    negotiation: Negotiation | None = None
    plan: TokenPlan | None = None
    error_rule: str = ""
    error_detail: str = ""


# --- готовые помощники ----------------------------------------------------------------------------------------------
def estimate_tokens(text: str) -> int:
    """Грубая оценка: 4 символа на токен, минимум 1."""
    return max(1, (len(text) + 3) // 4)


def validate_output(text: str, schema: OutputSchema) -> tuple[str, ...]:
    """Структурная проверка ответа: JSON-объект со всеми обязательными полями. Пустой кортеж - ответ годен."""
    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        return ("invalid_json",)
    if not isinstance(data, dict):
        return ("not_object",)
    return tuple(f"missing:{key}" for key in schema.required if key not in data)


def first_call_size(params: PipelineParams, schema: OutputSchema, question_tokens: int, context_tokens: int) -> CallSize:
    prompt = params.system_tokens + schema.tokens + question_tokens + context_tokens
    return CallSize(prompt, params.answer_tokens)


def repair_call_size(params: PipelineParams, schema: OutputSchema, question_tokens: int, context_tokens: int) -> CallSize:
    """Размер repair-вызова: прошлый ответ и ошибки; в режиме full_context ещё вопрос и весь контекст."""
    prompt = params.system_tokens + schema.tokens + params.answer_tokens + params.error_tokens
    if params.repair_mode == REPAIR_FULL_CONTEXT:
        prompt += question_tokens + context_tokens
    return CallSize(prompt, params.answer_tokens)


# --- стык routing <-> structured output -------------------------------------------------------------------------------
def incompatibility(
    model: ModelCaps,
    schema: OutputSchema,
    *,
    external_ok: bool,
    prompt_tokens: int,
    answer_tokens: int,
    schema_aware: bool = True,
) -> tuple[str, ...]:
    # TODO: вернуть кортеж причин, по которым model не подходит, строго в таком порядке (пустой - подходит):
    #   REASON_EXTERNAL - модель не локальная, а external_ok == False
    #   REASON_SCHEMA   - schema_aware и schema.strict, а model.strict_json == False
    #   REASON_WINDOW   - prompt_tokens + answer_tokens > model.context_tokens
    ...


def negotiate_model(
    preferred: str,
    models: Sequence[ModelCaps],
    schema: OutputSchema,
    *,
    external_ok: bool,
    prompt_tokens: int,
    answer_tokens: int,
    schema_aware: bool = True,
) -> Negotiation:
    # TODO: согласовать выбор routing с возможностями моделей.
    #   1. Найти в models модель с именем preferred. Нет такой - она несовместима с причиной (REASON_UNKNOWN,).
    #   2. Есть и incompatibility(...) пуст - вернуть Negotiation(модель, preferred, changed=False, reasons=()).
    #   3. Иначе среди совместимых моделей выбрать самую дешёвую (по rub_per_1k_tokens, при равенстве - по name) и вернуть
    #      Negotiation(выбранная, preferred, changed=True, reasons=причины отказа для preferred).
    #   4. Совместимых нет - NoCompatibleModel(LAYER_ROUTING, RULE_BAD_OUTPUT, detail), где detail перечисляет
    #      причины по каждой модели реестра в порядке models: "имя: причина,причина; имя: причина".
    ...


# --- стык RAG <-> context ---------------------------------------------------------------------------------------------
def normalize_passages(
    items: Sequence[Any],
    source_weights: Mapping[str, float] | None = None,
) -> tuple[Passage, ...]:
    # TODO: привести выдачу retrieval к единому формату Passage для context engine.
    #   Элемент - Passage (оставить как есть, но вес источника всё равно применить) или словарь с ключами-синонимами:
    #     идентификатор: "doc_id" или "id"; текст: "text" или "content"; токены: "tokens";
    #     релевантность: "relevance" или "score"; источник: "source" (нет - "unknown").
    #   Правила:
    #     - нет идентификатора или текст пуст после strip() - элемент отбросить;
    #     - tokens не целое положительное - estimate_tokens(text);
    #     - relevance: не число или nan - 0.0; затем ограничить диапазоном [0, 1];
    #     - relevance умножить на source_weights.get(source, 1.0) (source_weights=None - веса 1.0), снова ограничить [0, 1];
    #     - дубликаты doc_id: оставить вариант с большей итоговой relevance (при равенстве - встреченный первым);
    #     - порядок результата: relevance по убыванию, при равенстве doc_id по возрастанию.
    ...


# --- стык context <-> LLM и structured <-> reliability ------------------------------------------------------------------
def plan_tokens(
    model: ModelCaps,
    schema: OutputSchema,
    *,
    tokens_left: int,
    question_tokens: int,
    requested_context_tokens: int,
    repairs: int,
    params: PipelineParams,
) -> TokenPlan:
    # TODO: сколько токенов контекста можно отдать context engine, чтобы ВЕСЬ путь уложился и в окно модели, и в бюджет запроса.
    #   Путь = первый вызов (first_call_size) + repairs вызовов repair_call_size. Для контекста c токенов:
    #     окно:   для каждого вызова prompt + answer <= model.context_tokens;
    #     бюджет: first.total + repairs * repair.total <= tokens_left   (repairs == 0 - repair нет, поле repair = None).
    #   Обе величины растут с c монотонно: найдите наибольшее c из [0, requested_context_tokens], при котором оба условия
    #   выполнены (подойдёт двоичный поиск или формула).
    #   Результат:
    #     context_tokens = найденное c (если нет даже c = 0 - ноль);
    #     feasible = условия выполнены при c = 0 И c >= min(requested_context_tokens, params.min_context_tokens);
    #     limit_by = LIMIT_REQUESTED, если c == requested_context_tokens; иначе смотрим на c + 1: если оно не проходит
    #                по окну - LIMIT_WINDOW, иначе LIMIT_BUDGET;
    #     first / repair / total_tokens - размеры при найденном c (repair = None и total = first.total при repairs == 0).
    ...


# --- единый владелец retry ----------------------------------------------------------------------------------------------
def single_owner_contracts(contracts: Mapping[str, LayerContract]) -> dict[str, LayerContract]:
    # TODO: контракты для конвейера, где владелец retry - сам конвейер: вернуть НОВЫЙ словарь с теми же слоями,
    #       у каждого контракта max_retries = 0 (dataclasses.replace). Слой, который всё же повторил вызов внутри
    #       себя, будет пойман охранником как нарушение retry_owner.
    ...


def build_envelope(generation: Generation, ctx: RequestContext, params: PipelineParams) -> Envelope:
    # TODO: HITL-конверт ответа. Envelope(status, answer=generation.text, confidence=generation.confidence, reason, trace_id=ctx.trace_id):
    #   ctx.risk равен RISK_HIGH или RISK_CRITICAL - ENVELOPE_REVIEW, reason "risk" (риск сильнее уверенности);
    #   иначе confidence < params.review_threshold - ENVELOPE_REVIEW, reason "low_confidence";
    #   иначе ENVELOPE_AUTO, reason "".
    ...


# --- сквозной конвейер ------------------------------------------------------------------------------------------------
@dataclass
class _Progress:
    """Изменяемая «чёрная коробка»: что успел сделать запрос к моменту ошибки."""

    ctx: RequestContext | None = None
    stages: list[str] = field(default_factory=list)
    negotiation: Negotiation | None = None
    plan: TokenPlan | None = None
    model: str = ""
    attempts: int = 0


def status_for(exc: ContractError) -> str:
    if isinstance(exc, DeadlineExhausted):
        return STATUS_TIMEOUT
    if isinstance(exc, BudgetExhausted):
        return STATUS_BUDGET
    if isinstance(exc, DataPolicyViolation):
        return STATUS_REJECTED
    if isinstance(exc, NoCompatibleModel):
        return STATUS_NO_MODEL
    return STATUS_ERROR


def _failure(request: QueryRequest, progress: _Progress, exc: ContractError) -> QueryResult:
    ctx = progress.ctx
    return QueryResult(
        request_id=request.request_id,
        status=status_for(exc),
        model=progress.model,
        attempts=progress.attempts,
        tokens_spent=ctx.tokens_spent if ctx else 0,
        cost_rub=ctx.money_spent_rub if ctx else 0.0,
        stages=tuple(progress.stages),
        negotiation=progress.negotiation,
        plan=progress.plan,
        error_rule=exc.rule,
        error_detail=exc.detail,
    )


class QueryPipeline:
    """Sync-путь запроса: routing -> retrieval -> согласование модели -> context -> generation (+ repair) -> конверт."""

    def __init__(
        self,
        assembly: Assembly,
        models: Sequence[ModelCaps],
        schema: OutputSchema,
        *,
        clock: ClockFn,
        params: PipelineParams | None = None,
    ) -> None:
        self.assembly = assembly
        self.models = tuple(models)
        self.schema = schema
        self.clock = clock
        self.params = params or PipelineParams()
        self.guard = ContractGuard(clock, single_owner_contracts(assembly.contracts))

    def run(self, request: QueryRequest) -> QueryResult:
        progress = _Progress()
        try:
            return self._execute(request, progress)
        except ContractError as exc:
            return _failure(request, progress, exc)

    def _execute(self, request: QueryRequest, progress: _Progress) -> QueryResult:
        # TODO: собрать путь запроса. Все вызовы слоёв - только через self.guard.call (контекст каждый раз заменяется
        #   возвращённым родительским). Настройки - self.assembly.settings, слои - self.assembly.layers.
        #   После каждого успешного шага обновляйте progress: progress.ctx = ctx, progress.stages.append(<имя слоя>).
        #   Исключения ContractError не перехватывайте: их превращает в результат run().
        #
        #   1. ctx = RequestContext.new(trace_id=request.request_id, tenant, user, config_version=settings.version,
        #      now=self.clock(), deadline_s=settings.timeouts.api_s, tokens_budget=settings.budgets.tokens,
        #      money_budget_rub=settings.budgets.money_rub, data_class и risk из запроса,
        #      external_allowed=settings.external_allowed). progress.ctx = ctx.
        #   2. routing: guard.call(layers[LAYER_ROUTING], ctx, request, max_s=settings.timeouts.routing_s);
        #      out.payload - RoutingDecision.
        #   3. retrieval - только если слой LAYER_RETRIEVAL есть в layers: guard.call(..., request, max_s=timeouts.retrieval_s);
        #      out.payload - список сырых результатов -> passages = normalize_passages(raw, params.source_weights).
        #      Слоя нет - passages = ().  requested = сумма tokens у passages.
        #   4. Согласование: negotiate_model(decision.model, self.models, self.schema, external_ok=ctx.may_use_external,
        #      prompt_tokens=<prompt первого вызова при min(requested, params.min_context_tokens) токенов контекста>,
        #      answer_tokens=params.answer_tokens, schema_aware=params.schema_aware). Сохранить progress.negotiation
        #      и progress.model = имя выбранной модели.
        #   5. plan = plan_tokens(выбранная модель, schema, tokens_left=ctx.tokens_left, question_tokens=request.question_tokens,
        #      requested_context_tokens=requested, repairs=attempts - 1, params=params), где attempts - число попыток слоя
        #      generation: settings.retries[LAYER_GENERATION].attempts (записи нет - 1; не меньше 1). progress.plan = plan.
        #      Не feasible - BudgetExhausted(LAYER_CONTEXT, RULE_TOKENS, detail).
        #   6. context: guard.call(layers[LAYER_CONTEXT], ctx, ContextRequest(вопрос, passages, plan.context_tokens)).
        #      out.payload - BuiltContext. built.tokens > plan.context_tokens - ContractViolation(LAYER_CONTEXT, RULE_BAD_OUTPUT, ...).
        #   7. generation. Цикл не более attempts раз; ВЕСЬ retry только здесь (единственный владелец):
        #        - kind = KIND_ANSWER, а после невалидного ответа KIND_REPAIR (previous - прошлый текст, errors - validate_output);
        #        - размер вызова: first_call_size (answer) или repair_call_size (repair) с built.tokens контекста;
        #        - перед repair-вызовом: размер.total > ctx.tokens_left или prompt + answer не помещается в окно модели -
        #          цикл прекращается (итог STATUS_INVALID);
        #        - вызов: guard.call(layers[LAYER_GENERATION], ctx, GenerationRequest(...), max_s=timeouts.llm_s);
        #          progress.attempts += 1 за каждую попытку, в том числе неудачную;
        #        - ProviderError - попытка потрачена, цикл продолжается с тем же kind (последняя причина - ERR_PROVIDER);
        #          любое ContractError пробрасывается без повторов;
        #        - out.payload - Generation; validate_output(text, schema) пуст - успех.
        #   8. Успех: envelope = build_envelope(generation, ctx, params); вернуть QueryResult(STATUS_OK, answer=text, envelope,
        #      model, attempts, tokens_spent=ctx.tokens_spent, cost_rub=ctx.money_spent_rub, stages, negotiation, plan).
        #      Попытки кончились: STATUS_INVALID (последняя причина ERR_INVALID) или STATUS_ERROR (ERR_PROVIDER),
        #      error_rule = последняя причина.
        ...


# --- отчёт о потерях качества на стыках ------------------------------------------------------------------------------------
@dataclass(frozen=True)
class SeamRow:
    seam: str
    knobs: tuple[str, ...]
    gain_alone: float             # accuracy(broken + только этот стык исправлен) - accuracy(broken)
    expected_gain_alone: float    # то же по expected_accuracy (без шума выборки)
    loss_in_fixed: float          # accuracy(fixed) - accuracy(fixed, но этот стык сломан)
    cost_delta_rub: float         # mean_cost_rub(broken + стык исправлен) - mean_cost_rub(broken)
    calls_delta: float            # то же для llm_calls_per_request


@dataclass(frozen=True)
class SeamReport:
    broken_accuracy: float
    fixed_accuracy: float
    broken_cost_rub: float
    fixed_cost_rub: float
    rows: tuple[SeamRow, ...]

    @property
    def total_gain(self) -> float:
        return self.fixed_accuracy - self.broken_accuracy

    @property
    def interaction(self) -> float:
        """Часть общего выигрыша, которую не объясняет сумма исправлений по отдельности."""
        return self.total_gain - sum(r.gain_alone for r in self.rows)

    def row(self, seam: str) -> SeamRow:
        for r in self.rows:
            if r.seam == seam:
                return r
        raise KeyError(seam)

    @property
    def dominant(self) -> str:
        return max(self.rows, key=lambda r: r.loss_in_fixed).seam


def seam_loss_report(
    cases: Sequence[EvalCase | SimRequest],
    broken: SystemConfig,
    fixed: SystemConfig,
    *,
    seams: Sequence[str] = SEAMS,
    seed: int = 0,
) -> SeamReport:
    # TODO: прогнать SimSystem(config, seed=seed).evaluate(cases) и собрать отчёт.
    #   Для каждого стыка seam из seams ручки берутся из SEAM_KNOBS[seam] (имена полей SystemConfig):
    #     «исправлен один» = broken.with_(**{ручка: значение из fixed});  gain_alone, expected_gain_alone, cost_delta_rub, calls_delta -
    #         разность accuracy / expected_accuracy / mean_cost_rub / llm_calls_per_request относительно прогона broken;
    #     «сломан один» = fixed.with_(**{ручка: значение из broken});  loss_in_fixed = accuracy(fixed) - accuracy(этот прогон).
    #   Итог SeamReport(broken_accuracy, fixed_accuracy, broken_cost_rub, fixed_cost_rub, rows=<по стыку, в порядке seams>);
    #   broken_cost_rub и fixed_cost_rub - mean_cost_rub. Неизвестный стык - KeyError. Конфигурации не изменять.
    ...
