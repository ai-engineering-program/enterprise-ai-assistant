from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Mapping, Protocol

__all__ = [
    "STAGE_GENERATION",
    "STAGE_PARSE",
    "STAGE_VALIDATE",
    "ParseError",
    "ContractValidationError",
    "ContractError",
    "GenerationRequest",
    "LLMResponse",
    "LLMClient",
    "ContractFailure",
    "FailureAction",
    "FailureDecision",
    "ContractResult",
    "OutputContract",
    "raise_on_failure",
    "return_failure",
    "fallback_to",
    "generate_with_contract",
]

# Стадии, на которых контракт может сломаться.
STAGE_GENERATION = "generation"  # клиент LLM выбросил исключение
STAGE_PARSE = "parse"            # текст не превратился в Python-объект
STAGE_VALIDATE = "validate"      # объект не соответствует схеме или правилам


# --------------------------------------------------------------------------
# Исключения
# --------------------------------------------------------------------------


class ParseError(ValueError):
    """Ответ модели не удалось разобрать в Python-объект (готово, не менять)."""


class ContractValidationError(ValueError):
    """Объект разобран, но не прошёл проверку (готово, не менять)."""

    def __init__(self, message: str, errors: list[str] | None = None) -> None:
        super().__init__(message)
        self.errors: list[str] = list(errors or [])


# --------------------------------------------------------------------------
# Типы обмена с LLM-клиентом (готово, не менять)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class GenerationRequest:
    """Что контракт просит у клиента. Поля response_schema и params —
    точки расширения: в уроке 2.2 по ним провайдер включит JSON mode или strict."""

    prompt: str
    contract_name: str
    contract_version: str
    model: str | None = None
    attempt: int = 1
    response_schema: dict[str, Any] | None = None
    params: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LLMResponse:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""


class LLMClient(Protocol):
    """Любой объект с таким методом годится: настоящий SDK-адаптер или fake в тестах."""

    def complete(self, request: GenerationRequest) -> LLMResponse: ...


# Парсер: сырой текст -> Python-объект (обычно dict). Бросает ParseError.
# В уроке 1.1 появится app/structured/parsing.py — его функцию можно передать сюда.
Parser = Callable[[str], Any]
# Дополнительная проверка поверх схемы: объект -> объект. Бросает ContractValidationError.
ExtraValidator = Callable[[Any], Any]


# --------------------------------------------------------------------------
# Сбой, решение политики, результат (готово, не менять)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ContractFailure:
    stage: str                       # STAGE_GENERATION / STAGE_PARSE / STAGE_VALIDATE
    message: str
    raw_text: str = ""               # что вернула модель (пусто при сбое генерации)
    errors: tuple[str, ...] = ()     # список ошибок валидации
    contract_id: str = ""


class FailureAction(str, Enum):
    RAISE = "raise"        # бросить ContractError
    RETURN = "return"      # вернуть ContractResult(ok=False), решает вызывающий код
    FALLBACK = "fallback"  # вернуть заранее заданное безопасное значение


@dataclass(frozen=True)
class FailureDecision:
    action: FailureAction
    fallback_value: Any = None


# Политика: сбой -> решение. В уроке 3.3 здесь появятся богатые политики,
# в 4.x — retry и repair; интерфейс «сбой -> решение» остаётся прежним.
FailurePolicy = Callable[[ContractFailure], FailureDecision]


class ContractError(Exception):
    """Бросается, когда политика требует RAISE (готово, не менять)."""

    def __init__(self, failure: ContractFailure) -> None:
        super().__init__(f"[{failure.contract_id}] {failure.stage}: {failure.message}")
        self.failure = failure


@dataclass(frozen=True)
class ContractResult:
    ok: bool
    value: Any = None
    contract_id: str = ""
    raw_text: str = ""
    failure: ContractFailure | None = None
    fallback_used: bool = False
    attempts: int = 1
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""


# Готовые тривиальные политики (готово, не менять).
def raise_on_failure(failure: ContractFailure) -> FailureDecision:
    return FailureDecision(FailureAction.RAISE)


def return_failure(failure: ContractFailure) -> FailureDecision:
    return FailureDecision(FailureAction.RETURN)


def fallback_to(value: Any) -> FailurePolicy:
    def _policy(failure: ContractFailure) -> FailureDecision:
        return FailureDecision(FailureAction.FALLBACK, fallback_value=value)

    return _policy


# --------------------------------------------------------------------------
# Контракт — ВАШЕ ЗАДАНИЕ
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class OutputContract:
    name: str
    version: str
    schema: Any  # подкласс pydantic.BaseModel ИЛИ dict с JSON Schema
    parser: Parser | None = None
    extra_validator: ExtraValidator | None = None
    failure_policy: FailurePolicy = raise_on_failure
    generation_params: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # TODO: name и version обязательны: непустые строки без пробельных символов,
        #       иначе ValueError. schema должна быть подклассом BaseModel или dict,
        #       иначе TypeError.
        ...

    @property
    def contract_id(self) -> str:
        # TODO: вернуть "<name>@<version>", например "invoice_extraction@1.0"
        ...

    def json_schema(self) -> dict[str, Any]:
        # TODO: для Pydantic-модели — model_json_schema(), для dict — его глубокая копия
        ...

    def parse(self, raw_text: str) -> Any:
        # TODO: если задан self.parser — использовать его, иначе встроенный разбор:
        #       убрать пробелы по краям и вызвать json.loads.
        #       Любая ошибка разбора (в том числе из пользовательского парсера,
        #       если это не ParseError) должна стать ParseError.
        ...

    def validate(self, data: Any) -> Any:
        # TODO: Pydantic-схема -> schema.model_validate(data); pydantic.ValidationError
        #       превратить в ContractValidationError со списком ошибок (поле: сообщение).
        #       dict-схема -> data без изменений (полная JSON Schema-валидация придёт в 3.1).
        #       Затем, если задан extra_validator, применить его к результату.
        ...

    def on_failure(self, failure: ContractFailure) -> FailureDecision:
        # TODO: делегировать политике self.failure_policy
        ...


# --------------------------------------------------------------------------
# Единая точка вызова — ВАШЕ ЗАДАНИЕ
# --------------------------------------------------------------------------


def generate_with_contract(
    contract: OutputContract,
    client: LLMClient,
    prompt: str,
    *,
    model: str | None = None,
) -> ContractResult:
    # TODO: 1. собрать GenerationRequest (prompt, имя и версия контракта, model,
    #          attempt=1, response_schema=contract.json_schema(),
    #          params=contract.generation_params)
    #       2. вызвать client.complete; исключение клиента -> ContractFailure(STAGE_GENERATION)
    #       3. contract.parse(response.text); ParseError -> ContractFailure(STAGE_PARSE)
    #       4. contract.validate(data); ContractValidationError -> ContractFailure(STAGE_VALIDATE)
    #          (errors попадают в failure.errors)
    #       5. успех -> ContractResult(ok=True, value=..., токены и модель из ответа)
    #       6. сбой -> decision = contract.on_failure(failure):
    #          RAISE -> бросить ContractError(failure)
    #          RETURN -> ContractResult(ok=False, failure=failure, raw_text=...)
    #          FALLBACK -> ContractResult(ok=True, value=decision.fallback_value,
    #                                     fallback_used=True, failure=failure)
    #       Политика НЕ вызывается при успехе.
    ...
