from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Protocol, Sequence

from app.routing.model_economics import cost_per_correct_answer
from app.structured.contract import GenerationRequest, LLMClient
from app.structured.failures import LEVEL_SCHEMA, LEVEL_SEMANTIC, LEVEL_SYNTAX
from app.structured.policy import Decision, vote_on_fields
from app.structured.retry import PARAM_TEMPERATURE, CostFn
from app.structured.validation import FieldError

__all__ = [
    "SIGNAL_NONE",
    "SIGNAL_VALIDATION",
    "SIGNAL_VOTE",
    "SIGNAL_GENERATION",
    "REASON_OK",
    "REASON_EXHAUSTED",
    "NoEligibleTierError",
    "ModelTier",
    "SavingsReport",
    "ValidatorTradeoff",
    "EscalationPolicy",
    "EscalationDecision",
    "TierAttempt",
    "TieredResult",
    "DistillationExample",
    "DistillationSink",
    "InMemorySink",
    "TierContract",
    "Validator",
    "Voter",
    "select_tiers",
    "tiers_from_registry",
    "reach_probabilities",
    "expected_cascade_cost",
    "cascade_savings",
    "tier_cost_per_accepted",
    "validator_tradeoff",
    "total_cost_with_loss",
    "break_even_recall",
    "escalation_signal",
    "vote_agreement",
    "tiered_generate",
    "collect_example",
]

# Почему запрос поднялся на следующий уровень (TierAttempt.signal)
SIGNAL_NONE = ""                        # ответ принят
SIGNAL_VALIDATION = "validation"        # валидатор вернул значимые ошибки
SIGNAL_VOTE = "vote_disagreement"       # ответ валиден, но дешёвые сэмплы разошлись
SIGNAL_GENERATION = "generation_error"  # клиент бросил исключение (повторы провайдера — курс 5, retry.py)

# Итог TieredResult.reason
REASON_OK = "ok"
REASON_EXHAUSTED = "exhausted"          # последний допустимый уровень тоже не прошёл проверку


class NoEligibleTierError(ValueError):
    """Для запроса нет ни одной допустимой модели (например, персональные данные и нет разрешённых)."""


# --------------------------------------------------------------------------
# Типы (готово, не менять)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelTier:
    """Один уровень каскада. Порядок в списке — от дешёвого к сильному."""

    model: str
    personal_data_allowed: bool = True   # 152-ФЗ: можно ли отправлять сюда персональные данные


@dataclass(frozen=True)
class SavingsReport:
    cascade_cost_rub: float    # ожидаемая стоимость одного запроса через каскад
    baseline_cost_rub: float   # то же, если все запросы идут на самую сильную модель
    saved_rub: float           # baseline - cascade
    saved_share: float         # saved / baseline, 0..1 (может быть отрицательной, если каскад дороже)
    reach_last: float          # доля запросов, дошедших до последнего уровня


@dataclass(frozen=True)
class ValidatorTradeoff:
    """Что делает с каскадом качество валидатора (две модели: дешёвая и сильная)."""

    escalated_share: float     # доля запросов, ушедших на сильную модель
    silent_error_share: float  # доля запросов с неверным ответом, который валидатор пропустил
    accuracy: float            # доля верных итоговых ответов
    pass_share: float          # 1 - escalated_share: сколько остаётся на дешёвой модели


@dataclass(frozen=True)
class EscalationPolicy:
    """Какие ошибки валидатора считаются сигналом эскалации."""

    levels: frozenset[str] = frozenset({LEVEL_SYNTAX, LEVEL_SCHEMA, LEVEL_SEMANTIC})
    ignore_paths: frozenset[str] = frozenset()   # пути вида "$.rationale": ошибки в них не эскалируют
    min_errors: int = 1                          # сколько значимых ошибок нужно для эскалации

    def __post_init__(self) -> None:
        if self.min_errors < 1:
            raise ValueError("min_errors должен быть не меньше 1")


@dataclass(frozen=True)
class EscalationDecision:
    escalate: bool
    relevant: tuple[FieldError, ...] = ()   # ошибки, которые прошли фильтр политики


@dataclass(frozen=True)
class TierAttempt:
    tier_index: int
    model: str
    input_tokens: int
    output_tokens: int
    cost_rub: float                     # с учётом дополнительных сэмплов голосования
    errors: tuple[FieldError, ...] = ()
    signal: str = SIGNAL_NONE
    extra_samples: int = 0              # сколько дополнительных сэмплов запрошено для голосования


@dataclass(frozen=True)
class TieredResult:
    ok: bool
    reason: str                         # REASON_OK или REASON_EXHAUSTED
    text: str = ""                      # принятый сырой ответ ("" при ok=False)
    model: str = ""                     # модель, чей ответ принят
    accepted_index: int = -1            # индекс уровня; -1 если не принят
    attempts: tuple[TierAttempt, ...] = ()

    @property
    def total_cost_rub(self) -> float:
        return sum(a.cost_rub for a in self.attempts)

    @property
    def escalated(self) -> bool:
        return len(self.attempts) > 1


@dataclass(frozen=True)
class DistillationExample:
    contract_id: str
    prompt: str
    completion: str                     # провалидированный ответ сильной модели
    teacher_model: str
    student_model: str                  # дешёвая модель, которая не справилась
    student_signal: str                 # почему дешёвый ответ отвергнут
    student_error_paths: tuple[str, ...] = ()


class DistillationSink(Protocol):
    """Куда складывать пары для дообучения. В production — очередь/хранилище, здесь — in-memory."""

    def add(self, example: DistillationExample) -> None: ...


@dataclass
class InMemorySink:
    """Готово: список примеров; повторный prompt для того же контракта пропускается."""

    examples: list[DistillationExample] = field(default_factory=list)

    def add(self, example: DistillationExample) -> None:
        key = (example.contract_id, example.prompt)
        if any((e.contract_id, e.prompt) == key for e in self.examples):
            return
        self.examples.append(example)


class TierContract(Protocol):
    """То, что нужно каскаду от контракта. Настоящий OutputContract (урок 1.4) подходит как есть."""

    @property
    def name(self) -> str: ...

    @property
    def version(self) -> str: ...

    @property
    def contract_id(self) -> str: ...

    @property
    def generation_params(self) -> Mapping[str, Any]: ...

    def json_schema(self) -> dict[str, Any]: ...


# Валидатор: сырой текст -> ошибки (пусто = ответ годен). Внутри — парсинг, схема (урок 3.1),
# семантика (урок 3.2); каскад о них ничего не знает.
Validator = Callable[[str], Sequence[FieldError]]
# Голосование: тексты сэмплов -> True, если критичные поля согласованы.
Voter = Callable[[Sequence[str]], bool]


# --------------------------------------------------------------------------
# Упражнение 1: уровни и экономика каскада
# --------------------------------------------------------------------------


def select_tiers(tiers: Sequence[ModelTier], *, personal_data: bool) -> list[ModelTier]:
    # TODO: порядок сохранить. При personal_data=True оставить только уровни с personal_data_allowed.
    # TODO: ничего не осталось (или список пуст) -> NoEligibleTierError.
    #       Сильную модель «в обход» подставлять нельзя: нет допустимых уровней — решает вызывающий код
    ...


def tiers_from_registry(
    registry: Any,
    names: Sequence[str],
    *,
    personal_data: bool = False,
) -> list[ModelTier]:
    # TODO: registry — ModelRegistry курса 5 (нужен только registry.get(name) -> ModelSpec).
    #       Для каждого имени: ModelTier(spec.name, spec.personal_data_allowed). Неизвестное имя — исключение get().
    # TODO: порядок names — порядок уровней. Он должен идти от дешёвого к дорогому:
    #       цена выхода (spec.price.output_per_mtok) не убывает, иначе ValueError
    # TODO: затем применить select_tiers(..., personal_data=personal_data)
    ...


def reach_probabilities(p_pass: Sequence[float]) -> list[float]:
    # TODO: R[0] = 1; R[i] = R[i-1] * (1 - p_pass[i-1]). p_pass[i] — УСЛОВНАЯ доля прохождения уровня i
    #       среди запросов, которые до него дошли. Значение вне [0, 1] -> ValueError
    ...


def expected_cascade_cost(attempt_costs: Sequence[float], p_pass: Sequence[float]) -> float:
    # TODO: сумма R[i] * attempt_costs[i] — каждый дошедший до уровня платит за попытку, прошла она или нет
    # TODO: длины должны совпадать и быть >= 1; отрицательная цена -> ValueError.
    #       p_pass последнего уровня на стоимость не влияет (дальше идти некуда), но проверяется
    ...


def cascade_savings(attempt_costs: Sequence[float], p_pass: Sequence[float]) -> SavingsReport:
    # TODO: baseline = стоимость последнего (самого сильного) уровня; cascade = expected_cascade_cost(...)
    # TODO: saved_share = saved / baseline (baseline == 0 -> 0.0); reach_last = reach_probabilities(...)[-1]
    ...


def tier_cost_per_accepted(attempt_cost_rub: float, p_pass: float) -> float:
    # TODO: стоимость принятого ответа уровня = cost_per_correct_answer(attempt_cost_rub, p_pass)
    #       (функция курса 5, урок 2.3 — не пересчитывайте формулу сами); p_pass == 0 -> math.inf
    ...


def validator_tradeoff(
    *,
    cheap_error_rate: float,
    recall: float,
    false_alarm_rate: float = 0.0,
    strong_accuracy: float = 1.0,
) -> ValidatorTradeoff:
    # w = cheap_error_rate, k = recall (доля неверных ответов, которые валидатор поймал),
    # phi = false_alarm_rate (доля верных ответов, которые он зря отверг). Все аргументы в [0, 1], иначе ValueError.
    # TODO: escalated_share = w*k + (1-w)*phi
    # TODO: silent_error_share = w*(1-k)           — неверный ответ принят: потеря качества, которой не видно
    # TODO: accuracy = (1-w)*(1-phi) + escalated_share*strong_accuracy
    # TODO: pass_share = 1 - escalated_share
    ...


def total_cost_with_loss(
    cheap_cost_rub: float,
    strong_cost_rub: float,
    tradeoff: ValidatorTradeoff,
    *,
    loss_per_error_rub: float,
) -> float:
    # TODO: цена одного запроса с учётом потерь от ошибок:
    #       expected_cascade_cost([cheap, strong], [pass_share, 1]) + (1 - accuracy) * loss_per_error_rub
    #       (ошибки сильной модели входят в 1 - accuracy через strong_accuracy)
    ...


def break_even_recall(
    *,
    cheap_cost_rub: float,
    strong_cost_rub: float,
    cheap_error_rate: float,
    loss_per_error_rub: float,
    false_alarm_rate: float = 0.0,
    strong_error_rate: float = 0.0,
) -> float | None:
    # Минимальный recall валидатора, при котором каскад с учётом потерь не дороже «всё на сильной».
    # baseline = strong_cost + strong_error_rate * loss. Стоимость каскада линейна по recall: cost(k) = A + B*k.
    # TODO: посчитать A = cost(0) и B = cost(1) - cost(0) через total_cost_with_loss (две точки: k=0 и k=1)
    # TODO: B >= 0 (повышение recall не удешевляет): вернуть 0.0, если A <= baseline, иначе None
    # TODO: B < 0: k* = (baseline - A) / B; k* <= 0 -> 0.0; k* > 1 -> None (даже идеальный валидатор не спасает)
    ...


# --------------------------------------------------------------------------
# Упражнение 2: tiered-генерация
# --------------------------------------------------------------------------


def escalation_signal(errors: Sequence[FieldError], policy: EscalationPolicy) -> EscalationDecision:
    # TODO: значимые ошибки: error.level в policy.levels И error.path не в policy.ignore_paths
    # TODO: escalate = число значимых ошибок >= policy.min_errors; relevant — значимые ошибки (порядок сохранить)
    ...


def vote_agreement(texts: Sequence[str], critical_fields: Sequence[str]) -> bool:
    # TODO: разобрать каждый текст через json.loads; не JSON или не объект -> None (такой сэмпл не голосует)
    # TODO: vote_on_fields(samples, critical_fields) из policy.py (урок 3.3); True, если decision == Decision.ACCEPT
    ...


def tiered_generate(
    contract: TierContract,
    client: LLMClient,
    prompt: str,
    tiers: Sequence[ModelTier],
    validator: Validator,
    *,
    cost_fn: CostFn,
    policy: EscalationPolicy | None = None,
    personal_data: bool = False,
    voter: Voter | None = None,
    vote_samples: int = 3,
    vote_temperature: float = 0.7,
    sink: DistillationSink | None = None,
    pii_detector: Callable[[str], bool] | None = None,
) -> TieredResult:
    # TODO: 0. policy = policy or EscalationPolicy(); tiers = select_tiers(tiers, personal_data=personal_data)
    # TODO: 1. для каждого уровня по порядку собрать GenerationRequest(prompt, contract.name, contract.version,
    #          model=tier.model, attempt=i + 1, response_schema=contract.json_schema(),
    #          params=contract.generation_params) и вызвать client.complete(...)
    #          Исключение клиента -> TierAttempt(cost 0, signal=SIGNAL_GENERATION) и переход на следующий уровень
    # TODO: 2. стоимость = cost_fn(model, input_tokens, output_tokens); ошибки = validator(response.text)
    #          escalation_signal(...): escalate -> signal=SIGNAL_VALIDATION, перейти на следующий уровень
    # TODO: 3. если ответ валиден, voter задан и уровень НЕ последний: запросить ещё vote_samples - 1 сэмплов
    #          с params + {PARAM_TEMPERATURE: vote_temperature} (attempt тот же), прибавить их стоимость к cost_rub
    #          попытки, extra_samples = vote_samples - 1. voter([первый текст, *остальные]) == False
    #          (или исключение клиента на сэмпле) -> signal=SIGNAL_VOTE и эскалация
    # TODO: 4. принят -> TieredResult(ok=True, reason=REASON_OK, text, model, accepted_index=индекс среди ОТФИЛЬТРОВАННЫХ уровней)
    #          и, если задан sink и уровень не первый, вызвать collect_example(...)
    # TODO: 5. уровни кончились -> TieredResult(ok=False, reason=REASON_EXHAUSTED, attempts=...). Невалидный ответ
    #          НИКОГДА не возвращается как успешный
    ...


def collect_example(
    contract_id: str,
    prompt: str,
    result: TieredResult,
    *,
    sink: DistillationSink,
    personal_data: bool = False,
    pii_detector: Callable[[str], bool] | None = None,
) -> bool:
    # TODO: пример берётся только если: result.ok, ответ принят НЕ на первом уровне (accepted_index > 0),
    #       personal_data=False, а pii_detector (если задан) не нашёл персональных данных ни в prompt, ни в text
    # TODO: student = модель первой попытки, student_signal и student_error_paths — из первой попытки
    #       (пути ошибок: error.path, по порядку, без повторов)
    # TODO: sink.add(DistillationExample(...)); вернуть True, если пример добавлен
    ...
