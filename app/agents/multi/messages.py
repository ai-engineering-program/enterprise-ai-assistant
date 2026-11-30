from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field

from app.economics.token_budget import HeuristicCounter, TokenCounter
from app.structured.semantic import make_error
from app.structured.validation import FieldError, ValidationOutcome, validate_response

__all__ = [
    "SCHEMA_VERSION",
    "MAX_HANDOFF_DEPTH",
    "ESTIMATE_MAX_CONFIDENCE",
    "DEFAULT_CHARS_PER_TOKEN",
    "BASIS_SOURCED",
    "BASIS_ESTIMATE",
    "BASIS_INFERENCE",
    "STATUS_OK",
    "STATUS_PARTIAL",
    "STATUS_FAILED",
    "DUPLICATE_SOURCE",
    "UNKNOWN_SOURCE",
    "SOURCE_MISSING",
    "CONFIDENCE_TOO_HIGH",
    "CONFIDENCE_INFLATED",
    "ERROR_MISSING",
    "EMPTY_RESULT",
    "EMPTY_OBJECTIVE",
    "SELF_ADDRESSED",
    "DEPTH_EXCEEDED",
    "DUPLICATE_CONTEXT_KEY",
    "Source",
    "Finding",
    "ContextItem",
    "TaskMessage",
    "ResultMessage",
    "ContextPackage",
    "AgentHandler",
    "HandoffDepthError",
    "failed_result",
    "check_task_rules",
    "check_result_rules",
    "validate_message",
    "build_subagent_context",
    "to_subtask",
    "compact_result",
    "verified_findings",
    "call_agent",
]

# Версия формата сообщений. Меняется при несовместимых изменениях полей.
SCHEMA_VERSION = 1

# Максимальная глубина цепочки передач: задача от пользователя имеет глубину 0, каждый handoff добавляет 1.
MAX_HANDOFF_DEPTH = 3

# Выводы без источника («оценка», «вывод») не могут быть увереннее этого значения.
ESTIMATE_MAX_CONFIDENCE = 0.6

# Для русского текста токенов больше, чем символов/4 для английского: безопасное значение по умолчанию.
DEFAULT_CHARS_PER_TOKEN = 3.0

# Основание вывода: откуда агент знает то, что утверждает.
BASIS_SOURCED = "sourced"      # прочитано в источнике: есть source_ids
BASIS_ESTIMATE = "estimate"    # оценка «примерно»: данных нет, агент прикинул
BASIS_INFERENCE = "inference"  # вывод из других данных: источника у самого вывода нет

# Статус результата.
STATUS_OK = "ok"
STATUS_PARTIAL = "partial"
STATUS_FAILED = "failed"

# Типы семантических ошибок (поле FieldError.error_type).
DUPLICATE_SOURCE = "duplicate_source"
UNKNOWN_SOURCE = "unknown_source"
SOURCE_MISSING = "source_missing"
CONFIDENCE_TOO_HIGH = "confidence_too_high"
CONFIDENCE_INFLATED = "confidence_inflated"
ERROR_MISSING = "error_missing"
EMPTY_RESULT = "empty_result"
EMPTY_OBJECTIVE = "empty_objective"
SELF_ADDRESSED = "self_addressed"
DEPTH_EXCEEDED = "depth_exceeded"
DUPLICATE_CONTEXT_KEY = "duplicate_context_key"


# --------------------------------------------------------------------------
# Модели сообщений (готово, не менять)
# --------------------------------------------------------------------------


class Source(BaseModel):
    """Источник, на который ссылаются выводы. id уникален внутри одного результата."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1, description="Короткий идентификатор внутри результата, например s1")
    kind: Literal["document", "database", "api", "web", "user", "agent"] = Field(
        description="Тип источника"
    )
    ref: str = Field(min_length=1, description="Адрес: id документа, имя таблицы, URL, номер тикета")
    quote: str = Field(default="", description="Дословная цитата, подтверждающая вывод (если есть)")


class Finding(BaseModel):
    """Один вывод агента. basis отделяет прочитанное в источнике от оценок и догадок."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    claim: str = Field(min_length=1, description="Утверждение одним предложением")
    basis: Literal["sourced", "estimate", "inference"] = Field(description="Откуда агент это знает")
    confidence: float = Field(ge=0.0, le=1.0, description="Уверенность агента в утверждении, 0..1")
    source_ids: list[str] = Field(default_factory=list, description="id источников из sources результата")


class ContextItem(BaseModel):
    """Одна порция контекста для субагента: факт, фрагмент документа, ограничение."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    key: str = Field(min_length=1, description="Уникальное имя порции, например order_id")
    text: str = Field(description="Содержимое порции")
    priority: int = Field(default=0, description="Чем больше, тем важнее при нехватке бюджета")
    pinned: bool = Field(default=False, description="Закреплённая порция: передаётся всегда")


class TaskMessage(BaseModel):
    """Сообщение «задача»: что делать, на каком контексте, в каких рамках и в каком формате вернуть."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    task_id: str = Field(min_length=1)
    parent_task_id: str = ""
    sender: str = Field(min_length=1)
    recipient: str = Field(min_length=1)
    objective: str = Field(description="Что нужно сделать, одним абзацем")
    context: list[ContextItem] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list, description="Ограничения: чего делать нельзя")
    expected_format: str = Field(default="", description="В каком виде ждём результат")
    handoff_depth: int = Field(default=0, ge=0, description="Сколько передач уже было")


class ResultMessage(BaseModel):
    """Сообщение «результат»: сводка, выводы с основаниями, источники, уверенность и открытые вопросы."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    task_id: str = Field(min_length=1)
    sender: str = Field(min_length=1)
    status: Literal["ok", "partial", "failed"]
    summary: str = Field(default="", description="Сжатая сводка результата")
    findings: list[Finding] = Field(default_factory=list)
    sources: list[Source] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0, description="Общая уверенность в результате")
    open_questions: list[str] = Field(default_factory=list, description="Что осталось неизвестным")
    omitted_findings: int = Field(default=0, ge=0, description="Сколько выводов отброшено при сжатии")
    error: str = Field(default="", description="Причина, если status == failed")


# --------------------------------------------------------------------------
# Вспомогательные типы (готово, не менять)
# --------------------------------------------------------------------------

# Агент как функция: получает проверенную задачу, возвращает результат (модель, словарь или JSON-текст).
AgentHandler = Callable[[TaskMessage], "ResultMessage | Mapping[str, Any] | str"]


class HandoffDepthError(ValueError):
    """Подзадача превысила допустимую глубину цепочки передач."""


@dataclass(frozen=True)
class ContextPackage:
    """Итог сборки контекста для субагента."""

    items: tuple[ContextItem, ...]   # что передаём, в исходном порядке
    tokens: int                      # сколько токенов занимают items
    dropped: tuple[str, ...]         # ключи порций, которые не вошли, в исходном порядке
    budget_tokens: int               # заданный бюджет

    @property
    def over_budget(self) -> bool:
        """Бюджет превышен: возможно только из-за закреплённых порций."""
        return self.tokens > self.budget_tokens


def failed_result(task_id: str, sender: str, error: str) -> ResultMessage:
    """Результат-отказ: так агент или граница агента сообщает о сбое, не бросая исключений."""
    return ResultMessage(task_id=task_id, sender=sender, status=STATUS_FAILED, error=error)


# --------------------------------------------------------------------------
# Ваше задание
# --------------------------------------------------------------------------


def check_task_rules(task: TaskMessage, *, max_depth: int = MAX_HANDOFF_DEPTH) -> tuple[FieldError, ...]:
    # TODO: межполевые правила задачи (схема их не выразит). Ошибки — через make_error(path, error_type, message, value),
    #   порядок — как в списке:
    #   1. objective.strip() пуст                 -> "$.objective", EMPTY_OBJECTIVE
    #   2. sender == recipient                    -> "$.recipient", SELF_ADDRESSED
    #   3. handoff_depth > max_depth              -> "$.handoff_depth", DEPTH_EXCEEDED
    #   4. повтор key в context (со 2-го вхождения) -> "$.context[i].key", DUPLICATE_CONTEXT_KEY
    raise NotImplementedError


def check_result_rules(result: ResultMessage) -> tuple[FieldError, ...]:
    # TODO: межполевые правила результата. Ошибки — через make_error, порядок — как в списке:
    #   1. повтор id в sources (со 2-го вхождения)             -> "$.sources[i].id", DUPLICATE_SOURCE
    #   2. для каждого вывода i: source_id без записи в sources -> "$.findings[i].source_ids[j]", UNKNOWN_SOURCE
    #   3. вывод basis == "sourced" без source_ids              -> "$.findings[i].source_ids", SOURCE_MISSING
    #   4. basis != "sourced" и confidence > ESTIMATE_MAX_CONFIDENCE -> "$.findings[i].confidence", CONFIDENCE_TOO_HIGH
    #      (пункты 2-4 идут по очереди для каждого вывода i, затем следующий вывод)
    #   5. status == "failed" и error пуст (после strip)        -> "$.error", ERROR_MISSING
    #   6. status == "ok" и findings пуст                       -> "$.findings", EMPTY_RESULT
    #   7. findings не пуст и confidence результата > максимума confidence выводов (допуск 1e-9)
    #                                                           -> "$.confidence", CONFIDENCE_INFLATED
    raise NotImplementedError


def validate_message(
    model: type[BaseModel],
    payload: str | bytes | Mapping[str, Any] | None,
    *,
    max_depth: int = MAX_HANDOFF_DEPTH,
) -> ValidationOutcome:
    # TODO: два этапа, как в курсе 6.
    #   1. схема: validate_response(model, payload); есть ошибки -> вернуть outcome как есть
    #   2. семантика: для TaskMessage — check_task_rules(value, max_depth=max_depth),
    #      для ResultMessage — check_result_rules(value); для остальных моделей правил нет.
    #      Есть ошибки -> ValidationOutcome(value=value, errors=..., raw_text=outcome.raw_text)
    #      (значение остаётся в outcome, как в validate_semantic курса 6); иначе вернуть outcome.
    raise NotImplementedError


def build_subagent_context(
    items: Sequence[ContextItem],
    budget_tokens: int,
    *,
    counter: TokenCounter | None = None,
) -> ContextPackage:
    # TODO: собрать минимальный достаточный контекст в токенный бюджет.
    #   - budget_tokens < 0 -> ValueError; counter=None -> HeuristicCounter(DEFAULT_CHARS_PER_TOKEN)
    #   - порции с одинаковым key схлопнуть: остаётся с большим priority, при равенстве — более поздняя
    #     (в dropped такая порция не попадает: ключ остаётся в контексте)
    #   - стоимость порции = counter.count(item.text)
    #   - закреплённые (pinned) входят всегда, даже если превышают бюджет (тогда over_budget == True)
    #   - остальные — по убыванию priority (при равенстве — по исходному порядку): порция берётся, если
    #     влезает в остаток бюджета; не влезла — пропускаем и пробуем следующие, меньшие
    #   - items результата — в исходном порядке; dropped — ключи невошедших порций в исходном порядке;
    #     tokens — сумма стоимости вошедших
    raise NotImplementedError


def to_subtask(
    parent: TaskMessage,
    *,
    task_id: str,
    recipient: str,
    objective: str,
    items: Sequence[ContextItem],
    budget_tokens: int,
    constraints: Sequence[str] = (),
    expected_format: str = "",
    counter: TokenCounter | None = None,
    max_depth: int = MAX_HANDOFF_DEPTH,
) -> tuple[TaskMessage, ContextPackage]:
    # TODO: подзадача из родительской.
    #   - глубина = parent.handoff_depth + 1; больше max_depth -> HandoffDepthError
    #   - sender = parent.recipient (делегирует тот, кому пришла родительская задача); parent_task_id = parent.task_id
    #   - constraints = ограничения родителя + новые, без повторов, порядок: сначала родительские
    #     (подзадача не может быть свободнее родительской)
    #   - context = build_subagent_context(items, budget_tokens, counter=counter).items
    #   - вернуть (TaskMessage, ContextPackage)
    raise NotImplementedError


def compact_result(
    result: ResultMessage,
    *,
    max_findings: int = 5,
    max_summary_chars: int = 400,
) -> ResultMessage:
    # TODO: сжать результат для вышестоящего агента (вместо полной траектории).
    #   - max_findings < 1 или max_summary_chars < 1 -> ValueError
    #   - оставить не больше max_findings выводов: сначала basis == "sourced", затем остальные; внутри группы —
    #     по убыванию confidence, при равенстве — по исходному порядку; оставшиеся выводы идут в исходном порядке
    #   - sources — только те, на которые ссылаются оставшиеся выводы, в исходном порядке
    #   - summary обрезать до max_summary_chars символов (срез, без многоточия)
    #   - omitted_findings = result.omitted_findings + число отброшенных выводов
    #   - confidence = min(result.confidence, максимум confidence оставшихся выводов); если выводов нет — без изменений
    #   - open_questions, status, error, task_id, sender — не менять и не терять
    #   - вернуть новую модель (result.model_copy(update=...)), исходную не менять
    raise NotImplementedError


def verified_findings(result: ResultMessage, *, min_confidence: float = 0.0) -> list[Finding]:
    # TODO: выводы, на которые можно опереться дальше по цепочке: basis == "sourced",
    #   confidence >= min_confidence, source_ids не пуст и каждый id есть в result.sources.
    #   Порядок — как в result.findings.
    raise NotImplementedError


def call_agent(
    name: str,
    handler: AgentHandler,
    payload: TaskMessage | str | bytes | Mapping[str, Any] | None,
    *,
    max_depth: int = MAX_HANDOFF_DEPTH,
) -> ResultMessage:
    # TODO: вызов агента с проверками на обеих границах. Функция НЕ бросает исключений (кроме BaseException):
    #   любой сбой возвращается как failed_result(task_id, name, error).
    #   0. TaskMessage в payload превратить в словарь: payload.model_dump(mode="json")
    #   1. validate_message(TaskMessage, payload, max_depth=max_depth); есть ошибки ->
    #      error = "invalid_task: " + "; ".join(f"{e.path}: {e.message}" for e in errors), handler НЕ вызывается.
    #      task_id для отказа — payload["task_id"], если payload словарь с непустой строкой в этом поле; иначе "unknown"
    #   2. task.recipient != name -> error "wrong_recipient: expected <name>, got <recipient>", handler не вызывается
    #   3. raw = handler(task); исключение -> error "agent_error: <ИмяТипа>: <сообщение>"
    #   4. raw (ResultMessage -> model_dump(mode="json"), словарь или JSON-текст) -> validate_message(ResultMessage, ...);
    #      есть ошибки -> error "invalid_result: " + такой же список "path: message"
    #   5. result.task_id != task.task_id -> error "task_id_mismatch: expected <task.task_id>, got <result.task_id>"
    #      result.sender != name          -> error "sender_mismatch: expected <name>, got <result.sender>"
    #   6. иначе вернуть проверенный ResultMessage. Во всех отказах task_id берётся из задачи (кроме шага 1).
    raise NotImplementedError
