from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Mapping, Protocol, Sequence

from app.routing.classifier import UNKNOWN_INTENT
from app.structured.contract import (
    ContractValidationError,
    GenerationRequest,
    LLMClient,
    LLMResponse,
    ParseError,
)

__all__ = [
    "PATTERN_CHAIN",
    "PATTERN_ROUTING",
    "PATTERN_PARALLEL_SECTIONING",
    "PATTERN_PARALLEL_VOTING",
    "PATTERN_ORCHESTRATOR_WORKERS",
    "PATTERN_EVALUATOR_OPTIMIZER",
    "PATTERNS",
    "FLOW_CODE",
    "FLOW_CLASSIFIER",
    "FLOW_MODEL",
    "PatternInfo",
    "PATTERN_INFO",
    "STOP_COMPLETED",
    "STOP_GATE_FAILED",
    "STOP_STEP_ERROR",
    "STOP_NO_BRANCH",
    "STOP_SELECTOR_ERROR",
    "STOP_TOO_FEW_RESULTS",
    "STOP_AGGREGATE_ERROR",
    "STOP_ACCEPTED",
    "STOP_MAX_ITERATIONS",
    "STOP_NO_PROGRESS",
    "GATE_PARSE",
    "GATE_VALIDATION",
    "Step",
    "Gate",
    "GateVerdict",
    "ContractLike",
    "UsageMeter",
    "llm_step",
    "StepTrace",
    "ChainStep",
    "ChainResult",
    "contract_gate",
    "run_chain",
    "Selector",
    "Predictor",
    "classifier_selector",
    "BranchResult",
    "run_branch",
    "Aggregator",
    "NoConsensusError",
    "FanOutResult",
    "repeat_worker",
    "majority_vote",
    "run_fanout",
    "Evaluation",
    "Attempt",
    "EvalOptResult",
    "gate_evaluator",
    "run_evaluator_optimizer",
]

# --------------------------------------------------------------------------
# Стабильные имена паттернов (готово, не менять).
# На них ссылаются отчёты и советник по уровню автономии (app/agents/autonomy.py).
# --------------------------------------------------------------------------

PATTERN_CHAIN = "prompt_chaining"
PATTERN_ROUTING = "routing"
PATTERN_PARALLEL_SECTIONING = "parallel_sectioning"
PATTERN_PARALLEL_VOTING = "parallel_voting"
PATTERN_ORCHESTRATOR_WORKERS = "orchestrator_workers"
PATTERN_EVALUATOR_OPTIMIZER = "evaluator_optimizer"

PATTERNS = (
    PATTERN_CHAIN,
    PATTERN_ROUTING,
    PATTERN_PARALLEL_SECTIONING,
    PATTERN_PARALLEL_VOTING,
    PATTERN_ORCHESTRATOR_WORKERS,
    PATTERN_EVALUATOR_OPTIMIZER,
)

# Кто решает, что делать дальше.
FLOW_CODE = "code"              # порядок шагов зашит в коде
FLOW_CLASSIFIER = "classifier"  # выбор ветки делает классификатор, ветки зашиты в коде
FLOW_MODEL = "model"            # состав работ определяет модель, исполнение ограничено кодом


@dataclass(frozen=True)
class PatternInfo:
    name: str
    runner: str           # какая функция этого модуля исполняет паттерн
    flow_owner: str       # FLOW_CODE / FLOW_CLASSIFIER / FLOW_MODEL
    bounded_by: str       # чем ограничено число вызовов модели


PATTERN_INFO: Mapping[str, PatternInfo] = {
    PATTERN_CHAIN: PatternInfo(PATTERN_CHAIN, "run_chain", FLOW_CODE, "число шагов цепочки × max_attempts"),
    PATTERN_ROUTING: PatternInfo(PATTERN_ROUTING, "run_branch", FLOW_CLASSIFIER, "одна выбранная ветка"),
    PATTERN_PARALLEL_SECTIONING: PatternInfo(
        PATTERN_PARALLEL_SECTIONING, "run_fanout", FLOW_CODE, "число независимых секций"
    ),
    PATTERN_PARALLEL_VOTING: PatternInfo(PATTERN_PARALLEL_VOTING, "run_fanout", FLOW_CODE, "число голосов"),
    PATTERN_ORCHESTRATOR_WORKERS: PatternInfo(
        PATTERN_ORCHESTRATOR_WORKERS, "run_fanout", FLOW_MODEL, "лимит подзадач в плане"
    ),
    PATTERN_EVALUATOR_OPTIMIZER: PatternInfo(
        PATTERN_EVALUATOR_OPTIMIZER, "run_evaluator_optimizer", FLOW_CODE, "max_iterations"
    ),
}

# Причины остановки (общие для всех паттернов).
STOP_COMPLETED = "completed"
STOP_GATE_FAILED = "gate_failed"
STOP_STEP_ERROR = "step_error"
STOP_NO_BRANCH = "no_branch"
STOP_SELECTOR_ERROR = "selector_error"
STOP_TOO_FEW_RESULTS = "too_few_results"
STOP_AGGREGATE_ERROR = "aggregate_error"
STOP_ACCEPTED = "accepted"
STOP_MAX_ITERATIONS = "max_iterations"
STOP_NO_PROGRESS = "no_progress"

# Причины отказа gate по контракту.
GATE_PARSE = "parse_error"
GATE_VALIDATION = "contract_violation"

# --------------------------------------------------------------------------
# Базовые типы и вспомогательные функции (готово, не менять)
# --------------------------------------------------------------------------

# Шаг workflow: async-функция «вход -> выход».
Step = Callable[[Any], Awaitable[Any]]


@dataclass(frozen=True)
class GateVerdict:
    """Решение gate. value, если задан (не None), заменяет выход шага для следующего шага:
    так gate по контракту передаёт дальше уже разобранный и проверенный объект."""

    ok: bool
    reason: str = ""
    errors: tuple[str, ...] = ()
    value: Any = None


# Gate: детерминированная проверка выхода шага. Синхронная и без вызовов модели.
Gate = Callable[[Any], GateVerdict]


class ContractLike(Protocol):
    """То, что gate берёт у OutputContract из app/structured/contract.py (утиная типизация)."""

    @property
    def contract_id(self) -> str: ...

    def parse(self, raw_text: str) -> Any: ...

    def validate(self, data: Any) -> Any: ...


@dataclass
class UsageMeter:
    """Счётчик вызовов модели и токенов для шагов, созданных через llm_step."""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def add(self, response: LLMResponse) -> None:
        self.calls += 1
        self.input_tokens += response.input_tokens
        self.output_tokens += response.output_tokens


def llm_step(
    client: LLMClient,
    build_prompt: Callable[[Any], str],
    *,
    name: str = "workflow_step",
    model: str | None = None,
    meter: UsageMeter | None = None,
) -> Step:
    """Шаг workflow, который вызывает модель и возвращает текст ответа.
    Клиент синхронный, поэтому вызов уходит в поток и не блокирует event loop."""

    async def _run(value: Any) -> str:
        request = GenerationRequest(
            prompt=build_prompt(value), contract_name=name, contract_version="1", model=model
        )
        response = await asyncio.to_thread(client.complete, request)
        if meter is not None:
            meter.add(response)
        return response.text

    return _run


# --------------------------------------------------------------------------
# 1. Цепочка с gate-проверками — ВАШЕ ЗАДАНИЕ
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class StepTrace:
    step: str
    attempt: int
    ok: bool
    gate_reason: str = ""
    errors: tuple[str, ...] = ()
    error: str = ""  # «ТипИсключения: сообщение», если шаг упал


@dataclass(frozen=True)
class ChainStep:
    name: str
    run: Step
    gate: Gate | None = None
    max_attempts: int = 1  # сколько раз можно запустить шаг, если gate отклонил выход


@dataclass(frozen=True)
class ChainResult:
    ok: bool
    stop_reason: str
    output: Any = None            # выход последнего шага; None, если цепочка не дошла до конца
    last_good: Any = None         # значение, принятое последним успешным gate (или исходный вход)
    failed_step: str | None = None
    traces: tuple[StepTrace, ...] = ()
    pattern: str = PATTERN_CHAIN

    @property
    def attempts_total(self) -> int:
        return len(self.traces)


def contract_gate(contract: ContractLike) -> Gate:
    # TODO: вернуть функцию-gate: Any -> GateVerdict
    # TODO: если выход — строка, разобрать её через contract.parse; иначе считать выход уже разобранным
    # TODO: проверить результат через contract.validate; успех -> GateVerdict(True, value=<проверенный объект>)
    # TODO: ParseError -> GateVerdict(False, reason=GATE_PARSE, errors=(str(exc),))
    # TODO: ContractValidationError -> GateVerdict(False, reason=GATE_VALIDATION,
    #       errors=tuple(exc.errors) или (str(exc),), если список ошибок пуст)
    # TODO: другие исключения не перехватывать: это баг контракта, а не плохой ответ модели
    ...


async def run_chain(steps: Sequence[ChainStep], initial: Any) -> ChainResult:
    # TODO: пустой список шагов, повторяющиеся имена, max_attempts < 1 -> ValueError
    # TODO: шаги идут строго по порядку; выход шага (или verdict.value, если он не None) — вход следующего
    # TODO: шаг без gate принимается сразу; в traces — одна запись StepTrace на каждую попытку
    # TODO: gate отклонил выход -> повторить ТОТ ЖЕ шаг с тем же входом, пока есть попытки;
    #       попытки кончились -> ChainResult(ok=False, stop_reason=STOP_GATE_FAILED, failed_step=<имя>,
    #       last_good=<вход упавшего шага>); следующие шаги НЕ запускаются
    # TODO: исключение шага -> запись с полем error, остановка с STOP_STEP_ERROR без повторов
    #       (повторы ошибок провайдера — задача app/routing/retry.py, а не gate)
    # TODO: успех -> ChainResult(ok=True, stop_reason=STOP_COMPLETED, output=<выход последнего шага>,
    #       last_good=<то же значение>)
    ...


# --------------------------------------------------------------------------
# 2. Ветвление по классификатору — ВАШЕ ЗАДАНИЕ
# --------------------------------------------------------------------------

# Селектор: вход -> имя ветки. Может быть обычной или async-функцией.
Selector = Callable[[Any], "str | Awaitable[str]"]


class Predictor(Protocol):
    """Подходит EmbeddingClassifier из app/routing/classifier.py: predict(text) -> Prediction."""

    def predict(self, text: str) -> Any: ...


def classifier_selector(
    classifier: Predictor,
    *,
    by: str = "complexity",
    text_of: Callable[[Any], str] = str,
) -> Selector:
    """Готовый адаптер: превращает классификатор из курса 5 в селектор ветки.
    by="complexity" -> prediction.complexity, by="intent" -> prediction.intent
    (None заменяется на UNKNOWN_INTENT)."""
    if by not in ("complexity", "intent"):
        raise ValueError(f"by must be 'complexity' or 'intent', got {by!r}")

    def _select(value: Any) -> str:
        prediction = classifier.predict(text_of(value))
        label = prediction.complexity if by == "complexity" else prediction.intent
        return UNKNOWN_INTENT if label is None else label

    return _select


@dataclass(frozen=True)
class BranchResult:
    ok: bool
    stop_reason: str
    branch: str | None = None     # какая ветка реально исполнялась
    output: Any = None
    used_default: bool = False    # метка селектора не нашлась или селектор упал -> взяли default
    error: str = ""
    pattern: str = PATTERN_ROUTING


async def run_branch(
    value: Any,
    selector: Selector,
    branches: Mapping[str, Step],
    *,
    default: str | None = None,
) -> BranchResult:
    # TODO: branches пуст или default не входит в branches -> ValueError
    # TODO: метку получить от selector(value); если вернулся awaitable — дождаться его
    # TODO: метка есть в branches -> исполнить ветку; used_default=False
    # TODO: метки нет в branches (или она не строка) -> если задан default, исполнить его с used_default=True,
    #       иначе BranchResult(ok=False, stop_reason=STOP_NO_BRANCH)
    # TODO: селектор бросил исключение -> тот же default (used_default=True, error заполнить),
    #       без default -> ok=False, STOP_SELECTOR_ERROR. Правило курса 5: «не уверены — берём безопасную ветку»
    # TODO: исключение внутри ветки -> ok=False, STOP_STEP_ERROR, branch=<имя>, error заполнить
    # TODO: успех -> BranchResult(ok=True, stop_reason=STOP_COMPLETED, branch=<имя>, output=<выход ветки>)
    ...


# --------------------------------------------------------------------------
# 3. Параллельный fan-out с агрегацией — ВАШЕ ЗАДАНИЕ
# --------------------------------------------------------------------------

# Агрегатор: {имя воркера: выход} (только успешные, в порядке объявления воркеров) -> итог.
Aggregator = Callable[[Mapping[str, Any]], Any]


class NoConsensusError(ValueError):
    """Голосование не дало строгого большинства (готово, не менять)."""


@dataclass(frozen=True)
class FanOutResult:
    ok: bool
    stop_reason: str
    outputs: Mapping[str, Any] = field(default_factory=dict)   # успешные, в порядке объявления
    errors: Mapping[str, str] = field(default_factory=dict)    # имя воркера -> «Тип: сообщение»
    aggregated: Any = None
    pattern: str = PATTERN_PARALLEL_SECTIONING


def repeat_worker(step: Step, n: int) -> dict[str, Step]:
    """Готово: n одинаковых воркеров vote_0 .. vote_{n-1} для голосования."""
    if n < 1:
        raise ValueError("n must be >= 1")
    return {f"vote_{i}": step for i in range(n)}


def majority_vote(outputs: Mapping[str, Any]) -> Any:
    # TODO: значение, за которое проголосовала СТРОГО больше половины переданных выходов
    # TODO: сравнение по ==, значения могут быть нехешируемыми (списки, dict) — не полагайтесь на hash
    # TODO: нет строгого большинства или outputs пуст -> NoConsensusError
    ...


async def run_fanout(
    value: Any,
    workers: Mapping[str, Step],
    *,
    aggregate: Aggregator | None = None,
    max_concurrency: int | None = None,
    min_success: int | None = None,
    pattern: str = PATTERN_PARALLEL_SECTIONING,
) -> FanOutResult:
    # TODO: workers пуст, max_concurrency < 1, min_success вне [1, len(workers)], pattern не из PATTERNS -> ValueError
    # TODO: все воркеры получают один и тот же value и работают ПАРАЛЛЕЛЬНО (asyncio.gather);
    #       если задан max_concurrency — одновременно выполняется не больше воркеров (asyncio.Semaphore)
    # TODO: падение одного воркера не отменяет остальных: исключение (Exception) -> errors[имя] = «Тип: сообщение»
    # TODO: min_success=None означает «нужны все». Успешных меньше min_success ->
    #       FanOutResult(ok=False, stop_reason=STOP_TOO_FEW_RESULTS), aggregate НЕ вызывается
    # TODO: outputs — только успешные, в порядке объявления воркеров (не в порядке завершения)
    # TODO: aggregate задан -> aggregated = aggregate(outputs); исключение агрегатора (в том числе
    #       NoConsensusError) -> ok=False, STOP_AGGREGATE_ERROR, errors["__aggregate__"] = «Тип: сообщение»;
    #       aggregate не задан -> aggregated = dict(outputs)
    # TODO: успех -> ok=True, STOP_COMPLETED; при min_success < len(workers) ok может быть True и при непустых errors
    # TODO: pattern записать в результат как есть
    ...


# --------------------------------------------------------------------------
# 4. Evaluator-optimizer — ВАШЕ ЗАДАНИЕ
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Evaluation:
    accepted: bool
    score: float | None = None   # 0..1, если оценщик умеет оценивать; иначе None
    feedback: str = ""           # что исправить: уходит в следующую генерацию


@dataclass(frozen=True)
class Attempt:
    iteration: int               # с 1
    candidate: Any
    evaluation: Evaluation


@dataclass(frozen=True)
class EvalOptResult:
    ok: bool
    stop_reason: str
    output: Any = None                 # принятый кандидат или лучший из неудачных
    attempts: tuple[Attempt, ...] = ()
    best_index: int | None = None      # индекс лучшего в attempts
    error: str = ""
    pattern: str = PATTERN_EVALUATOR_OPTIMIZER

    @property
    def iterations(self) -> int:
        return len(self.attempts)


def gate_evaluator(gate: Gate) -> Callable[[Any, Any], Awaitable[Evaluation]]:
    """Готово: детерминированный gate как оценщик. Отказ превращается в feedback."""

    async def _evaluate(task: Any, candidate: Any) -> Evaluation:
        verdict = gate(candidate)
        feedback = "; ".join(verdict.errors) if verdict.errors else verdict.reason
        return Evaluation(accepted=verdict.ok, feedback="" if verdict.ok else feedback)

    return _evaluate


async def run_evaluator_optimizer(
    task: Any,
    generate: Callable[[Any, "Attempt | None"], Awaitable[Any]],
    evaluate: Callable[[Any, Any], Awaitable[Evaluation]],
    *,
    max_iterations: int = 3,
    stop_on_no_progress: bool = True,
) -> EvalOptResult:
    # TODO: max_iterations < 1 -> ValueError
    # TODO: цикл до max_iterations: candidate = await generate(task, предыдущая попытка или None);
    #       evaluation = await evaluate(task, candidate); запись Attempt(iteration с 1, ...)
    # TODO: evaluation.accepted -> EvalOptResult(ok=True, STOP_ACCEPTED, output=candidate, best_index=эта попытка)
    # TODO: stop_on_no_progress и у этой и у какой-либо прежней попытки есть score, и score этой попытки
    #       НЕ выше лучшего прежнего -> остановиться с STOP_NO_PROGRESS (генератор осциллирует: лишние итерации — деньги)
    # TODO: итерации кончились -> STOP_MAX_ITERATIONS, ok=False
    # TODO: при ok=False output — кандидат лучшей попытки: наибольший score (при равенстве — более ранняя);
    #       если ни у одной попытки нет score — последняя; best_index — её индекс
    # TODO: исключение generate или evaluate -> ok=False, STOP_STEP_ERROR, error=«Тип: сообщение»;
    #       output и best_index считаются по уже сделанным попыткам (нет попыток -> None)
    ...
