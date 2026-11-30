from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from pydantic import BaseModel

from app.cache.response_cache import STATUS_BYPASS, STATUS_HIT, STATUS_STALE, CacheContext, ResponseCache
from app.cache.semantic_cache import CacheScope, SemanticAnswerCache
from app.economics.roi import FeatureModel, MonthlyResult, UnitCosts, breakdown_from_ledger, evaluate
from app.economics.token_budget import TokenBudgetPlanner
from app.economics.token_ledger import LedgerReport, TokenLedger, make_contract_id
from app.structured.contract import GenerationRequest, LLMClient, LLMResponse, OutputContract
from app.structured.local_repair import local_repair, pydantic_validator
from app.structured.parsing import parse_model_output
from app.structured.policy import Decision, apply_policy
from app.structured.prompting import BuiltPrompt, build_prompt
from app.structured.registry import contract_fingerprint
from app.structured.repair import RepairMode, RepairResult, make_validator, repair_loop
from app.structured.repair_guard import (
    EscalationChain,
    GuardConfig,
    IterationSnapshot,
    RepairAction,
    RepairGuard,
    build_dead_letter,
)
from app.structured.retry import CostFn
from app.structured.schemas import DocumentExtraction
from app.structured.semantic import SemanticConfig, SemanticContext, SemanticValidator
from app.structured.tiering import EscalationPolicy, ModelTier, escalation_signal, select_tiers
from app.structured.validation import FieldError


__all__ = [
    "KIND_EXTRACTION",
    "KIND_QUESTION",
    "STATUS_OK",
    "STATUS_CACHE_HIT",
    "STATUS_PARTIAL",
    "STATUS_DEAD_LETTER",
    "STATUS_HUMAN_REVIEW",
    "STATUS_REFUSED",
    "CACHE_HIT",
    "CACHE_MISS",
    "CACHE_BYPASS",
    "CACHE_OFF",
    "STEP_CACHE_HIT",
    "STEP_CACHE_MISS",
    "STEP_CACHE_BYPASS",
    "STEP_PREFLIGHT",
    "STEP_GENERATE",
    "STEP_LOCAL_REPAIR",
    "STEP_VALIDATION_FAILED",
    "STEP_REPAIR",
    "STEP_ESCALATE",
    "STEP_ACCEPT",
    "STEP_DEAD_LETTER",
    "STEP_CACHE_STORE",
    "STEP_CACHE_SKIP",
    "PARAM_MAX_TOKENS",
    "CACHE_MODEL_LABEL",
    "PipelineRequest",
    "BusinessAssumptions",
    "PipelineConfig",
    "PipelineDeps",
    "PipelineResult",
    "PipelineStats",
    "EconomicsReport",
    "CheckOutcome",
    "RunState",
    "contains_personal_data",
    "chain_from_tiers",
    "prompt_text",
    "generation_row",
    "snapshot_from_check",
    "snapshot_from_repair",
    "StructuredPipeline",
    "build_pipeline",
    "cache_context",
    "scope_of",
]

logger = logging.getLogger(__name__)

# Вид запроса: извлечение реквизитов из документа или вопрос сотрудника корпоративному ассистенту.
KIND_EXTRACTION = "extraction"
KIND_QUESTION = "question"

# Итог запроса (PipelineResult.status).
STATUS_OK = "ok"                    # валидный объект: сгенерирован (возможно, после repair и эскалации)
STATUS_CACHE_HIT = "cache_hit"      # валидный объект из кеша, модель не вызывалась
STATUS_PARTIAL = "partial"          # политика полей (урок 3.3) приняла часть полей, критичные не затронуты
STATUS_DEAD_LETTER = "dead_letter"  # guard остановил цикл: запись ушла в очередь «мёртвых» писем
STATUS_HUMAN_REVIEW = "human_review"  # то же для критичных запросов: карточка человеку
STATUS_REFUSED = "refused"          # до вызова модели: нет допустимого уровня (152-ФЗ) или не прошёл preflight токенов

# Как отработал кеш (PipelineResult.cache).
CACHE_HIT = "hit"
CACHE_MISS = "miss"
CACHE_BYPASS = "bypass"             # кеш сознательно не использовали: персональные данные, ответ зависит от пользователя
CACHE_OFF = "off"                   # кеш не подключён

# Шаги трассы (PipelineResult.steps). Шаги с моделью пишутся как "<шаг>:<модель>", например "generate:small-local".
STEP_CACHE_HIT = "cache_hit"
STEP_CACHE_MISS = "cache_miss"
STEP_CACHE_BYPASS = "cache_bypass"
STEP_PREFLIGHT = "preflight"
STEP_GENERATE = "generate"
STEP_LOCAL_REPAIR = "local_repair"
STEP_VALIDATION_FAILED = "validation_failed"
STEP_REPAIR = "repair"
STEP_ESCALATE = "escalate"
STEP_ACCEPT = "accept"
STEP_DEAD_LETTER = "dead_letter"
STEP_CACHE_STORE = "cache_store"
STEP_CACHE_SKIP = "cache_skip"

# Нейтральный ключ GenerationRequest.params (как PARAM_TEMPERATURE в retry.py): SDK-адаптер переводит его
# в параметр максимума выходных токенов конкретного провайдера.
PARAM_MAX_TOKENS = "max_tokens"

# Ключ кеша ответов не должен зависеть от модели, которая ответила: документ, разобранный после эскалации,
# отдаётся из кеша любому следующему запросу. Поэтому в CacheContext.model пишем одну метку на весь каскад.
CACHE_MODEL_LABEL = "cascade"


# ----------------------------------------------------------------------------------------------------------------------
# Входы и выходы (готово)
# ----------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class PipelineRequest:
    request_id: str
    text: str                                   # документ (extraction) или вопрос сотрудника (question)
    tenant: str = "default"
    user: str = ""                              # псевдоним сотрудника: нужен только для BudgetLedger (урок 5.4)
    kind: str = KIND_EXTRACTION
    acl_scopes: tuple[str, ...] = ()            # группы доступа: ответ на вопрос зависит от доступных документов
    critical: bool = False                      # True: терминальное решение guard'а — HUMAN_REVIEW, а не DEAD_LETTER
    user_specific: bool = False                 # ответ зависит от пользователя («мой остаток отпуска»): не кешировать


@dataclass(frozen=True)
class BusinessAssumptions:
    """Допущения для экономического отчёта (урок 7.3). Это входы бизнес-модели, а не измерения pipeline."""

    manual_review_rub: float = 45.0             # ручной разбор одного сбоя: 3 минуты оператора по 900 ₽/час
    minutes_saved: float = 6.0                  # сколько минут экономит один успешный документ
    hourly_rate_rub: float = 900.0
    infra_rub_per_document: float = 0.0         # OCR, очередь, хранилище: переменная часть
    fixed_rub_month: float = 0.0                # два сервера small-local, кеш, мониторинг


@dataclass(frozen=True)
class PipelineConfig:
    contract: OutputContract
    tiers: Sequence[ModelTier]                  # от дешёвого к дорогому; фильтр 152-ФЗ — select_tiers (урок 7.1)
    guard: GuardConfig                          # лимиты итераций, бюджет запроса, число эскалаций (урок 4.4)
    document_model: type[BaseModel] = DocumentExtraction
    prompt_version: str = "p1"                  # часть отпечатка контракта в ключе кеша (урок 3.4)
    instructions: str = ""
    max_output_tokens: int = 400                # p95 длины ответа + запас (урок 5.1)
    repair_mode: RepairMode = RepairMode.PATCH
    escalation_policy: EscalationPolicy = field(
        default_factory=lambda: EscalationPolicy(ignore_paths=frozenset({"$.rationale"}))
    )
    semantic_config: SemanticConfig = field(default_factory=SemanticConfig)
    business: BusinessAssumptions = field(default_factory=BusinessAssumptions)


@dataclass
class PipelineDeps:
    """Всё, что тянется во внешний мир. В тестах — fake'и, в проде — SDK-клиент (поверх serve() курса 5), Redis, эмбеддер."""

    client: LLMClient                           # StructuredLLMClient (урок 2.2): режим и prefill выбирает он по модели
    cost_fn: CostFn                             # (модель, вход, выход) -> ₽; обычно calculator_cost_fn(CostCalculator)
    ledger: TokenLedger
    pii_detector: Callable[[str], bool]         # True — в тексте есть персональные данные
    response_cache: ResponseCache | None = None
    semantic_cache: SemanticAnswerCache | None = None   # только для KIND_QUESTION, для документов — никогда
    semantic_validator: SemanticValidator | None = None
    planners: Mapping[str, TokenBudgetPlanner] = field(default_factory=dict)   # модель -> планировщик (урок 5.2)


@dataclass(frozen=True)
class PipelineResult:
    request_id: str
    status: str                                 # STATUS_*
    value: dict[str, Any] | None = None         # валидный объект; None при dead_letter / human_review / refused
    model: str | None = None                    # кто дал принятый ответ; None, если модель не вызывалась
    personal_data: bool = False
    cache: str = CACHE_OFF                      # CACHE_*
    steps: tuple[str, ...] = ()                 # трасса шагов: почему запрос пошёл именно так
    iterations: int = 0                         # итераций цикла guard'а: генерации и repair вместе
    cost_rub: float = 0.0                       # всё, что запрос стоил (совпадает с суммой записей журнала токенов)
    input_tokens: int = 0
    output_tokens: int = 0
    escalated: bool = False
    dead_letter: dict[str, Any] | None = None   # build_dead_letter(...) при dead_letter / human_review
    reason: str = ""                            # код причины: guard (stuck, budget_exhausted...) или refused (no_eligible_tier...)


@dataclass
class PipelineStats:
    requests: int = 0
    by_status: dict[str, int] = field(default_factory=dict)
    cache_hits: int = 0
    escalated: int = 0
    local_repaired: int = 0
    repaired: int = 0

    def count(self, result: PipelineResult, *, local_repaired: bool, repaired: bool) -> None:
        # Готово
        self.requests += 1
        self.by_status[result.status] = self.by_status.get(result.status, 0) + 1
        self.cache_hits += int(result.status == STATUS_CACHE_HIT)
        self.escalated += int(result.escalated)
        self.local_repaired += int(local_repaired)
        self.repaired += int(repaired)


@dataclass(frozen=True)
class EconomicsReport:
    documents: int
    success_rate: float                         # доля запросов, закончившихся ok / cache_hit / partial
    cache_hit_rate: float
    escalation_share: float
    ledger: LedgerReport                        # токены и рубли по этапам, потери (урок 5.4)
    unit_costs: UnitCosts                       # те же рубли на ОДИН документ (урок 7.3)
    cost_per_document_rub: float
    monthly: MonthlyResult | None = None        # ROI при заданном месячном объёме; None, если объём не передали


@dataclass(frozen=True)
class CheckOutcome:
    value: dict[str, Any] | None                # разобранный объект (после local repair), если текст удалось разобрать
    errors: tuple[FieldError, ...]              # пусто — объект прошёл схему и семантику
    steps: tuple[str, ...] = ()                 # STEP_LOCAL_REPAIR, если пришлось чинить текст
    local_steps: int = 0                        # сколько правок сделал local_repair (для ledger.add_local_repair)


@dataclass
class RunState:
    """Изменяемое состояние ОДНОГО запроса. Живёт только внутри run()."""

    request: PipelineRequest
    personal_data: bool
    tiers: list[ModelTier]
    chain: EscalationChain
    guard: RepairGuard
    contract_id: str
    steps: list[str] = field(default_factory=list)
    history: list[IterationSnapshot] = field(default_factory=list)
    rows: list[dict[str, Any]] = field(default_factory=list)            # строки генерации для ledger.add_attempt_rows
    repairs: list[tuple[RepairResult, str]] = field(default_factory=list)   # (результат repair_loop, модель)
    local_steps: int = 0
    iteration: int = 0
    cost_rub: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cache: str = CACHE_OFF
    escalated: bool = False


# ----------------------------------------------------------------------------------------------------------------------
# Адаптеры между модулями курса. Здесь API соседних уроков не стыкуются; каждый шов — в тексте урока 7.4
# ----------------------------------------------------------------------------------------------------------------------

def contains_personal_data(detector: Callable[[str], bool], text: str) -> bool:
    # Готово: детектор упал — считаем, что персональные данные ЕСТЬ (ломаемся в безопасную сторону, как в курсе 5)
    try:
        return bool(detector(text))
    except Exception:
        logger.exception("pii_detector failed; treating the text as personal data")
        return True


def chain_from_tiers(tiers: Sequence[ModelTier], *, personal_data: bool) -> EscalationChain:
    # Шов 1. Уровни каскада (tiering.py, урок 7.1) и цепочка эскалации guard'а (repair_guard.py, урок 4.4) — два списка
    # одних и тех же моделей. Guard не знает про 152-ФЗ, поэтому цепочку строим ТОЛЬКО из отфильтрованных уровней.
    # Готово: select_tiers бросает NoEligibleTierError, если допустимых уровней нет — pipeline превращает это в STATUS_REFUSED.
    allowed = select_tiers(tiers, personal_data=personal_data)
    return EscalationChain(tuple(tier.model for tier in allowed))


def prompt_text(built: BuiltPrompt) -> str:
    # Готово: GenerationRequest.prompt — одна строка, а build_prompt (урок 2.1) возвращает сообщения.
    # Prefill и stop-последовательности не попадают в текст: их применяет StructuredLLMClient (урок 2.2) по возможностям модели.
    return f"{built.system}\n\n{built.user}".strip()


def generation_row(iteration: int, model: str, response: LLMResponse, cost_rub: float, ok: bool) -> dict[str, Any]:
    # Шов 2: AttemptLog (4.1) -> TokenLedger (5.4). Журнал токенов определяет эскалацию по строке так: attempt > 1 и
    # модель отличается от модели ПЕРВОЙ строки (stage_for_row). Поэтому attempt здесь — СКВОЗНОЙ номер итерации
    # цикла guard'а, а не номер попытки внутри уровня: первая генерация на новой модели обязана иметь attempt >= 2.
    # Готово: строка в формате AttemptRecord.to_dict() (только ключи, которые читает ledger).
    return {
        "purpose": "generation",
        "attempt": iteration,
        "model": model,
        "input_tokens": response.input_tokens,
        "output_tokens": response.output_tokens,
        "cost_rub": cost_rub,
        "outcome": "ok" if ok else "failed",
    }


def snapshot_from_check(
    iteration: int,
    model: str,
    errors: Sequence[FieldError],
    cost_rub: float,
) -> IterationSnapshot:
    # Шов 3: проверка ответа -> IterationSnapshot guard'а. Из AttemptRecord (4.1) снимок собрать нельзя: там только
    # error_signature, необратимый хеш, а guard сравнивает ключи ошибок (путь, тип). Поэтому pipeline держит
    # FieldError от валидатора и строит снимок из них. Готово.
    return IterationSnapshot.from_errors(iteration, errors, cost_rub=cost_rub, model=model)


def snapshot_from_repair(
    iteration: int,
    model: str,
    result: RepairResult,
    cost_fn: CostFn,
) -> IterationSnapshot:
    # Шов 3, вторая половина: RepairResult (4.2) -> IterationSnapshot (4.4).
    # RepairIteration не хранит ни модель, ни рубли, поэтому и то и другое приходит снаружи.
    # TODO: стоимость = cost_fn(model, result.input_tokens, result.output_tokens)
    # TODO: ошибки ПОСЛЕ итерации — result.errors (для отклонённого патча они совпадают с errors до него:
    #       итерация потрачена впустую, и guard должен это видеть как «ошибки не изменились»)
    # TODO: вернуть снимок через IterationSnapshot.from_errors(iteration, ..., cost_rub=..., model=model)
    ...


# ----------------------------------------------------------------------------------------------------------------------
# Сборка и сквозной запуск
# ----------------------------------------------------------------------------------------------------------------------

class StructuredPipeline:
    def __init__(self, config: PipelineConfig, deps: PipelineDeps) -> None:
        # Готово: сборка. Ошибки конфигурации должны падать здесь, а не на первом запросе.
        if not config.tiers:
            raise ValueError("tiers не может быть пустым")
        if config.max_output_tokens < 1:
            raise ValueError("max_output_tokens должен быть положительным")
        self.config = config
        self.deps = deps
        self.contract_id = make_contract_id(config.contract.name, config.contract.version)
        self.stats = PipelineStats()
        self.dead_letters: list[dict[str, Any]] = []   # в проде — очередь; здесь in-memory
        self._results: list[PipelineResult] = []
        self._local_repaired = 0

    # --- вспомогательное (готово) ------------------------------------------------------------------------------------

    def _validator_for(self, request: PipelineRequest):
        # Валидатор «объект -> список FieldError» для repair_loop: схема (3.1) -> семантика (3.2).
        ctx = SemanticContext(source_text=request.text, config=self.config.semantic_config)
        return make_validator(self.config.document_model, self.deps.semantic_validator, ctx)

    def _start(self, request: PipelineRequest) -> RunState | PipelineResult:
        # Готово: определяем ПДн, строим допустимые уровни и цепочку guard'а. Нет допустимых уровней — отказ ДО вызова модели.
        personal = contains_personal_data(self.deps.pii_detector, request.text)
        try:
            tiers = list(select_tiers(self.config.tiers, personal_data=personal))
            chain = chain_from_tiers(self.config.tiers, personal_data=personal)
        except Exception as exc:  # NoEligibleTierError и любая ошибка конфигурации
            logger.exception("no eligible tier for request %s", request.request_id)
            result = PipelineResult(
                request.request_id, STATUS_REFUSED, personal_data=personal, reason="no_eligible_tier",
                steps=(f"{STEP_DEAD_LETTER}:{type(exc).__name__}",),
            )
            self._remember(result, local_repaired=False, repaired=False)
            return result
        return RunState(
            request=request,
            personal_data=personal,
            tiers=tiers,
            chain=chain,
            guard=RepairGuard(self.config.guard, chain),
            contract_id=self.contract_id,
        )

    def _remember(self, result: PipelineResult, *, local_repaired: bool, repaired: bool) -> None:
        # Готово: статистика и список результатов для отчёта
        self.stats.count(result, local_repaired=local_repaired, repaired=repaired)
        self._results.append(result)

    def _finish(
        self,
        state: RunState,
        status: str,
        *,
        value: dict[str, Any] | None = None,
        model: str | None = None,
        reason: str = "",
        dead_letter: dict[str, Any] | None = None,
    ) -> PipelineResult:
        # Готово: собрать PipelineResult из состояния запроса. Деньги берём из состояния, а не пересчитываем.
        result = PipelineResult(
            request_id=state.request.request_id,
            status=status,
            value=value,
            model=model,
            personal_data=state.personal_data,
            cache=state.cache,
            steps=tuple(state.steps),
            iterations=state.iteration,
            cost_rub=round(state.cost_rub, 6),
            input_tokens=state.input_tokens,
            output_tokens=state.output_tokens,
            escalated=state.escalated,
            dead_letter=dead_letter,
            reason=reason,
        )
        self._remember(result, local_repaired=state.local_steps > 0, repaired=bool(state.repairs))
        return result

    # --- шаги (логика — ваше задание) --------------------------------------------------------------------------------

    def _lookup_cache(self, state: RunState) -> PipelineResult | None:
        # Шаг 1. Кеш стоит ПЕРЕД любой генерацией и ПЕРЕД токенным бюджетом: попадание не должно тратить ничего.
        # TODO: кеша нет (deps.response_cache и deps.semantic_cache None) -> state.cache = CACHE_OFF, вернуть None
        # TODO: state.personal_data или request.user_specific -> state.cache = CACHE_BYPASS, шаг STEP_CACHE_BYPASS, вернуть None.
        #       Персональные данные не читаем из кеша и не пишем в него (152-ФЗ): ключ кеша не должен нести чужой документ
        # TODO: KIND_EXTRACTION -> ТОЛЬКО точный кеш: response_cache.lookup(request.text, cache_context(...)).
        #       Семантический кеш для документов запрещён: «счёт на 120 000» и «счёт на 210 000» близки по смыслу,
        #       а ложное попадание — неверная сумма в бухгалтерии (текст 4)
        #       KIND_QUESTION -> semantic_cache.get(request.text, scope_of(...)); answer хранится JSON-строкой
        # TODO: попадание (STATUS_HIT, STATUS_STALE у точного; hit у семантического):
        #       ledger.add_cache_event(hit=True, contract_id=..., model=CACHE_MODEL_LABEL, request_id=..., tenant=..., user=...)
        #       (токены и рубли обязаны быть 0), state.cache = CACHE_HIT, шаг STEP_CACHE_HIT,
        #       вернуть _finish(state, STATUS_CACHE_HIT, value=значение из кеша, model=None)
        # TODO: промах -> state.cache = CACHE_MISS, шаг STEP_CACHE_MISS, вернуть None. В журнал токенов промах НЕ пишем:
        #       промах — не расход, расходом станет генерация; add_cache_event(hit=False) вместе со строкой генерации
        #       записал бы вызов модели дважды
        ...

    def _preflight(self, state: RunState, model: str) -> str | None:
        # Шаг 2. Токенный бюджет до вызова (урок 5.2). Возвращает код причины отказа или None.
        # TODO: planner = deps.planners.get(model); планировщика нет -> None (проверку пропускаем)
        # TODO: parts = PromptParts(system=..., schema=compact_schema(contract.json_schema()), user=request.text),
        #       result = planner.preflight(parts, output_tokens=config.max_output_tokens, max_cost_rub=config.guard.budget_rub)
        # TODO: result.allowed -> None; иначе кода первой проблемы из result.issues, шаг f"{STEP_PREFLIGHT}:{код}"
        ...

    def _generate(self, state: RunState, model: str) -> tuple[LLMResponse, bool]:
        # Шаг 3. Одна генерация на модели `model`. Возвращает (ответ, успел ли клиент ответить).
        # TODO: state.iteration += 1
        # TODO: built = build_prompt(config.contract, request.text, instructions=config.instructions); prompt = prompt_text(built)
        # TODO: GenerationRequest(prompt, contract.name, contract.version, model=model, attempt=state.iteration,
        #       response_schema=contract.json_schema(), params={**contract.generation_params, PARAM_MAX_TOKENS: config.max_output_tokens})
        # TODO: ответ = deps.client.complete(...). Исключение клиента — уровень ПРОВАЙДЕРА (курс 5: retry, fallback,
        #       предохранитель), повторы по выводу здесь не нужны: логируем, шаг, и верни (LLMResponse(text="", model=model), False);
        #       итерация считается неудачной, а guard решит, продолжать ли
        # TODO: фактическая модель ответа — response.model (routing мог заменить запрошенную при сбое провайдера, курс 5). Её нет
        #       среди state.tiers (например, ПДн, а ответила модель без допуска) -> итерация неудачна: вернуть (пустой ответ, False)
        #       и записать шаг; в журнал токенов идёт ФАКТИЧЕСКАЯ модель
        # TODO: деньги: cost = deps.cost_fn(model, response.input_tokens, response.output_tokens); прибавить к state.cost_rub и токенам
        # TODO: шаг f"{STEP_GENERATE}:{model}"
        ...

    def _check(self, state: RunState, response: LLMResponse) -> CheckOutcome:
        # Шаг 4. Разбор -> детерминированный repair -> валидация. Всё БЕЗ новых вызовов LLM.
        # TODO: parsed = parse_model_output(response.text) (урок 1.1). Не бросает.
        # TODO: parsed.ok -> value = parsed.value, без правок. Иначе local_repair(response.text,
        #       validator=pydantic_validator(config.document_model)) (урок 4.3): ok -> value, шаги STEP_LOCAL_REPAIR,
        #       local_steps = len(repair.steps); не ok -> CheckOutcome(None, (FieldError на пути "$", уровень syntax), ...)
        #       Ошибка пути "$" — «чинить точечно нечего»: repair_loop остановится сам (STOP_ROOT_ERROR), и guard
        #       получит снимок с этой ошибкой
        # TODO: errors = _validator_for(request)(value) — схема (3.1), затем семантика (3.2) только если схема чиста
        # TODO: вернуть CheckOutcome(value, tuple(errors), steps, local_steps)
        ...

    def _repair(self, state: RunState, model: str, value: Mapping[str, Any], errors: Sequence[FieldError]) -> tuple[RepairResult, IterationSnapshot]:
        # Шаг 5. Один repair-запрос на той же модели. Управление циклом отдано guard'у, поэтому max_iterations=1:
        # после каждого исправления решает guard, а не repair_loop (4.2 ограничивает только число итераций).
        # TODO: state.iteration += 1 (repair — такая же итерация цикла, как генерация)
        # TODO: repair_loop(config.contract, deps.client, value, errors, validate=_validator_for(request),
        #       mode=config.repair_mode, max_iterations=1, model=model, source_text=request.text, base_calls=state.iteration - 1)
        # TODO: state.cost_rub и токены += стоимость repair (cost_fn по токенам результата); state.repairs.append((result, model));
        #       шаг f"{STEP_REPAIR}:{model}"
        # TODO: снимок = snapshot_from_repair(state.iteration, model, result, deps.cost_fn)
        ...

    def _store(self, state: RunState, value: dict[str, Any]) -> None:
        # Шаг 7. Запись в кеш — ТОЛЬКО валидного результата, прошедшего все проверки, и только не персональных данных.
        # TODO: state.personal_data или request.user_specific -> шаг STEP_CACHE_SKIP, выйти
        # TODO: KIND_EXTRACTION и есть response_cache -> response_cache.put(request.text, cache_context(...), value,
        #       cost_rub=state.cost_rub) — стоимость генерации: именно столько экономит каждое будущее попадание
        # TODO: KIND_QUESTION и есть semantic_cache -> semantic_cache.put(request.text, json.dumps(value, ensure_ascii=False), scope)
        # TODO: put вернул True -> шаг STEP_CACHE_STORE
        ...

    def _account(self, state: RunState, *, final_model: str | None) -> None:
        # Шаг 8. Журнал токенов (урок 5.4): всё, что запрос потратил, включая провальные попытки.
        # TODO: строки генерации ОДНИМ вызовом ledger.add_attempt_rows(state.rows, contract_id=..., request_id=..., tenant=..., user=...).
        #       По одной строке за вызов нельзя: этап «эскалация» определяется по сравнению с моделью ПЕРВОЙ строки вызова
        # TODO: для каждой пары (result, model) из state.repairs — ledger.add_repair_iterations(result.iterations,
        #       contract_id=..., model=model, request_id=..., tenant=..., user=...)
        # TODO: state.local_steps > 0 -> ledger.add_local_repair(contract_id=..., steps=state.local_steps, request_id=..., ...)
        # TODO: сумма рублей записей этого request_id должна совпасть с state.cost_rub (проверяет тест)
        ...

    def run(self, request: PipelineRequest) -> PipelineResult:
        # Порядок шагов менять нельзя: каждый стоит там, где он дешевле всего (текст 2 урока 7.4).
        # TODO: 0. state = self._start(request); это PipelineResult (отказ по 152-ФЗ) -> вернуть его
        # TODO: 1. cached = self._lookup_cache(state); не None -> вернуть
        # TODO: 2. model = state.chain.models[0]; reason = self._preflight(state, model); не None -> STATUS_REFUSED
        # TODO: 3. цикл:
        #          response, answered = self._generate(state, model)
        #          check = self._check(state, response) (если answered, иначе синтетическая ошибка генерации)
        #          state.rows.append(generation_row(state.iteration, model, response, стоимость генерации, ok=not check.errors))
        #          errors пусты -> принять (шаг 6); иначе:
        #            а) escalation_signal(check.errors, config.escalation_policy).escalate == False -> ошибки только в
        #               незначимых путях ($.rationale): принять с политикой полей, как в п. 6
        #            б) snapshot_from_check(...) в state.history; decision = state.guard.decide(state.history, critical=request.critical)
        #            в) CONTINUE -> self._repair(...); пустые errors после repair -> принять; иначе снимок в history и снова guard
        #               ESCALATE -> model = decision.next_model; state.escalated = True; шаг f"{STEP_ESCALATE}:{model}";
        #                           убедитесь, что model входит в state.tiers (защита от неверно собранной цепочки — иначе dead letter);
        #                           снова preflight и новая генерация
        #               DEAD_LETTER / HUMAN_REVIEW -> dead = build_dead_letter(request.request_id, state.history, decision);
        #                           self.dead_letters.append, шаг STEP_DEAD_LETTER, _account, _finish со статусом
        #                           STATUS_DEAD_LETTER или STATUS_HUMAN_REVIEW, reason = decision.reason
        # TODO: 6. приём: policy = apply_policy(value, errors=...) (урок 3.3): Decision.REJECT -> считать как провал (dead letter),
        #          PARTIAL -> STATUS_PARTIAL, ACCEPT -> STATUS_OK; шаг STEP_ACCEPT
        # TODO: 7. _store(state, value) — только при STATUS_OK
        # TODO: 8. self._account(state, final_model=model); вернуть self._finish(...)
        # TODO: run не бросает исключений наружу: неожиданный сбой после шага 0 -> logger.exception, STATUS_REFUSED, reason "pipeline_error"
        ...

    def report(self, *, monthly_documents: int | None = None) -> EconomicsReport:
        # Итоговый экономический отчёт (уроки 5.4, 6.4, 7.3). Данные берём из ЖУРНАЛА, а не пересчитываем заново.
        # TODO: documents = число запросов (self.stats.requests); 0 -> ValueError
        # TODO: ledger_report = deps.ledger.report()
        # TODO: unit = breakdown_from_ledger(ledger_report, documents=..., infra_rub_per_document=config.business.infra_rub_per_document)
        # TODO: success_rate — доля результатов со статусом ok / cache_hit / partial; cache_hit_rate — cache_hits / documents;
        #       escalation_share — escalated / documents
        # TODO: monthly_documents задан -> FeatureModel(unit_costs=unit, success_rate=..., manual_review_rub=..., minutes_saved=...,
        #       hourly_rate_rub=..., fixed_rub_month=...) и evaluate(model, monthly_documents); иначе monthly=None
        # TODO: cost_per_document_rub = unit.per_document
        ...


def build_pipeline(config: PipelineConfig, deps: PipelineDeps) -> StructuredPipeline:
    # Готово
    return StructuredPipeline(config, deps)


# ----------------------------------------------------------------------------------------------------------------------
# Адаптеры кеша (готово): ключи и области кеша не должны расходиться между чтением и записью
# ----------------------------------------------------------------------------------------------------------------------

def cache_context(config: PipelineConfig, request: PipelineRequest) -> CacheContext:
    # Отпечаток контракта (урок 3.4) входит в ключ: сменили схему или версию промпта — старые ответы не отдаются.
    return CacheContext(
        model=CACHE_MODEL_LABEL,
        contract_fingerprint=contract_fingerprint(config.contract.json_schema(), config.prompt_version),
        tenant=request.tenant,
        acl_scopes=request.acl_scopes,
        user_specific=request.user_specific,
    )


def scope_of(config: PipelineConfig, request: PipelineRequest) -> CacheScope:
    # Область семантического кеша: тенант + группы доступа + версия промпта (урок 6.3)
    return CacheScope(
        tenant=request.tenant,
        acl_scope="|".join(sorted(request.acl_scopes)) or "all",
        policy_version=config.prompt_version,
    )
