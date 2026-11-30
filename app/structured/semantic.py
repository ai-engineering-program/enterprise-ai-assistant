from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Callable, Literal, Sequence

from pydantic import BaseModel, ConfigDict, Field

from app.structured.failures import LEVEL_SEMANTIC, RULE_VIOLATION
from app.structured.schemas import DocumentExtraction
from app.structured.validation import MAX_INPUT_REPR, FieldError, ValidationOutcome

__all__ = [
    "EVIDENCE_FIELDS",
    "EVIDENCE_TEXT_FIELDS",
    "FieldEvidence",
    "SentenceEvidence",
    "GroundedExtraction",
    "SentenceGroundedExtraction",
    "SemanticConfig",
    "SemanticContext",
    "NumberedSource",
    "make_error",
    "inn_checksum_valid",
    "check_inn",
    "check_date",
    "check_amounts",
    "split_sentences",
    "number_sentences",
    "normalize_ws",
    "quote_in_source",
    "value_in_quote",
    "resolve_evidence",
    "check_evidence",
    "evidence_rule",
    "default_rules",
    "SemanticValidator",
    "validate_semantic",
    "semantic_level",
]

# Типы ошибок (поле FieldError.error_type). failure_type у всех семантических ошибок — RULE_VIOLATION.
INN_FORMAT = "inn_format"
INN_CHECKSUM = "inn_checksum"
DATE_RANGE = "date_range"
AMOUNT_NEGATIVE = "amount_negative"
AMOUNT_TOO_LARGE = "amount_too_large"
AMOUNT_MISMATCH = "amount_mismatch"
EVIDENCE_MISSING = "evidence_missing"
EVIDENCE_NOT_FOUND = "evidence_not_found"
EVIDENCE_BAD_SENTENCE = "evidence_bad_sentence"
VALUE_NOT_IN_QUOTE = "value_not_in_quote"
SOURCE_MISSING = "source_missing"
RULE_CRASHED = "rule_crashed"

# Веса для контрольных цифр ИНН (алгоритм ФНС): сумма произведений цифр на веса, mod 11, mod 10.
INN10_WEIGHTS = (2, 4, 10, 3, 5, 9, 4, 6, 8)
INN12_WEIGHTS_11 = (7, 2, 4, 10, 3, 5, 9, 4, 6, 8)
INN12_WEIGHTS_12 = (3, 7, 2, 4, 10, 3, 5, 9, 4, 6, 8)

MIN_QUOTE_CHARS = 4  # цитата короче — не доказательство: «45» найдётся в любом документе

# Поля, у которых требуем доказательство в тексте (если значение не null).
EVIDENCE_FIELDS: tuple[str, ...] = (
    "number",
    "doc_date",
    "counterparty_inn",
    "counterparty_name",
    "amount_net",
    "vat_amount",
    "amount_gross",
)
# Из них — текстовые: значение должно целиком входить в цитату. Для чисел и дат это
# зависит от нормализации формата («1 200,50», «15 марта») — урок 3.3.
EVIDENCE_TEXT_FIELDS: tuple[str, ...] = ("number", "counterparty_inn", "counterparty_name")

# Сокращения, после которых точка НЕ заканчивает предложение
NO_SPLIT_AFTER: tuple[str, ...] = ("г.", "ул.", "д.", "стр.", "п.", "руб.", "тыс.", "млн.", "обл.")

EvidenceField = Literal[
    "number",
    "doc_date",
    "counterparty_inn",
    "counterparty_name",
    "amount_net",
    "vat_amount",
    "amount_gross",
]


# --------------------------------------------------------------------------
# Модели с evidence (готово, не менять)
# --------------------------------------------------------------------------
# DocumentExtraction (урок 3.1) не меняем: на нём строятся уроки 3.3 и 3.4. Evidence — это
# расширение для сценариев, где важна проверяемость, поэтому оно живёт в подклассах.


class FieldEvidence(BaseModel):
    """Режим 1: модель копирует дословную цитату из источника."""

    model_config = ConfigDict(extra="forbid")

    field: EvidenceField = Field(description="Имя поля, для которого приведена цитата")
    quote: str = Field(description="Дословная цитата из исходного текста, подтверждающая значение")


class SentenceEvidence(BaseModel):
    """Режим 2: модель возвращает номер предложения вместо копии текста."""

    model_config = ConfigDict(extra="forbid")

    field: EvidenceField = Field(description="Имя поля, для которого указано предложение")
    sentence_id: int = Field(description="Номер предложения из пронумерованного источника, например 3 для [S3]")


class GroundedExtraction(DocumentExtraction):
    evidence: list[FieldEvidence] = Field(
        description="По одной цитате на каждое заполненное (не null) поле: номер, дата, ИНН, название, суммы"
    )


class SentenceGroundedExtraction(DocumentExtraction):
    evidence: list[SentenceEvidence] = Field(
        description="По одному номеру предложения на каждое заполненное (не null) поле: номер, дата, ИНН, название, суммы"
    )


# --------------------------------------------------------------------------
# Конфигурация, контекст, единый формат ошибки (готово)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class SemanticConfig:
    today: date | None = None          # None -> date.today(); в тестах передавайте явно
    min_date: date = date(2000, 1, 1)  # документы старше — почти наверняка ошибка разбора
    max_future_days: int = 30          # допустимая «дата вперёд» (договор подписывают заранее)
    amount_tolerance: float = 0.02     # допуск на копейки при net + vat == gross
    max_amount: float = 1e12           # потолок правдоподобной суммы


@dataclass(frozen=True)
class NumberedSource:
    """Исходный текст, разбитый на пронумерованные предложения (id начинаются с 1)."""

    sentences: tuple[str, ...] = ()

    def render(self) -> str:
        # TODO: вернуть текст для промпта: по предложению на строку, "[S1] первое", "[S2] второе", ...
        raise NotImplementedError

    def get(self, sentence_id: int) -> str | None:
        # TODO: предложение по id (нумерация с 1); для id вне диапазона (в т.ч. 0, отрицательных) — None
        raise NotImplementedError

    def __contains__(self, sentence_id: object) -> bool:
        # TODO: True, если get(sentence_id) не None; для не-int — False
        raise NotImplementedError


@dataclass(frozen=True)
class SemanticContext:
    source_text: str = ""
    numbered: NumberedSource | None = None  # нужен, если модель возвращает SentenceEvidence
    config: SemanticConfig = field(default_factory=SemanticConfig)


SemanticCheck = Callable[[DocumentExtraction, SemanticContext], list[FieldError]]


def make_error(path: str, error_type: str, message: str, value: object = None) -> FieldError:
    """Единый формат: семантическая ошибка выглядит как любая другая FieldError."""
    return FieldError(
        path=path,
        failure_type=RULE_VIOLATION,
        message=message,
        error_type=error_type,
        input_repr="" if value is None else repr(value)[:MAX_INPUT_REPR],
        level=LEVEL_SEMANTIC,
    )


# --------------------------------------------------------------------------
# Ваше задание
# --------------------------------------------------------------------------


def inn_checksum_valid(inn: str) -> bool:
    # TODO: проверка контрольных цифр ИНН. Только цифры и длина 10 или 12, иначе False.
    #   10 цифр (юрлицо): d10 == (sum(d[i] * INN10_WEIGHTS[i] for i in 0..8) % 11) % 10
    #   12 цифр (ИП/физлицо): две контрольные цифры
    #     d11 == (sum(d[i] * INN12_WEIGHTS_11[i] for i in 0..9)  % 11) % 10
    #     d12 == (sum(d[i] * INN12_WEIGHTS_12[i] for i in 0..10) % 11) % 10
    raise NotImplementedError


def check_inn(value: str | None, path: str = "$.counterparty_inn") -> list[FieldError]:
    # TODO: None -> [] (отсутствие значения проверяет схема/политика, не этот валидатор).
    #   Не только цифры или длина не 10/12 -> одна ошибка INN_FORMAT.
    #   Формат верный, но контрольная сумма не сходится -> одна ошибка INN_CHECKSUM.
    #   Валидный ИНН -> []. Две ошибки на одно значение не выдавать.
    raise NotImplementedError


def check_date(value: date | None, config: SemanticConfig, path: str = "$.doc_date") -> list[FieldError]:
    # TODO: None -> []. Дата раньше config.min_date или позже today + max_future_days
    #   (today = config.today or date.today()) -> одна ошибка DATE_RANGE. Границы включаются в допустимый диапазон.
    raise NotImplementedError


def check_amounts(extraction: DocumentExtraction, config: SemanticConfig) -> list[FieldError]:
    # TODO: межполевые правила над amount_net, vat_amount, amount_gross (null-значения пропускать):
    #   1. отрицательное значение -> AMOUNT_NEGATIVE на пути этого поля;
    #   2. значение больше config.max_amount -> AMOUNT_TOO_LARGE на пути этого поля;
    #   3. если заданы все три и |net + vat - gross| > config.amount_tolerance -> одна ошибка
    #      AMOUNT_MISMATCH на пути "$.amount_gross" (в сообщении покажите net, vat, gross).
    #   Правило 3 не запускать, если у какого-то из трёх значений уже есть ошибка по правилам 1-2.
    raise NotImplementedError


def split_sentences(text: str) -> list[str]:
    # TODO: разбить текст на предложения.
    #   Сначала по переводам строк, затем внутри строки — после ".", "!", "?" и пробела, если
    #   следующий символ — заглавная буква или цифра. Точка после сокращения из NO_SPLIT_AFTER
    #   предложение не заканчивает. Пустые фрагменты отбросить, края обрезать.
    raise NotImplementedError


def number_sentences(text: str) -> NumberedSource:
    # TODO: NumberedSource(sentences=tuple(split_sentences(text)))
    raise NotImplementedError


def normalize_ws(text: str) -> str:
    # TODO: заменить неразрывные пробелы (\xa0,  ) пробелами, схлопнуть любые последовательности
    #   пробельных символов в один пробел, обрезать края. Регистр НЕ менять.
    raise NotImplementedError


def quote_in_source(quote: str, source: str) -> bool:
    # TODO: цитата дословно входит в источник: normalize_ws(quote) — подстрока normalize_ws(source).
    #   Цитата короче MIN_QUOTE_CHARS (после нормализации) -> False. Регистр учитывается.
    raise NotImplementedError


def value_in_quote(value: str, quote: str) -> bool:
    # TODO: значение поля целиком входит в цитату: сравнение после normalize_ws, без учёта регистра.
    #   Пустое значение -> False.
    raise NotImplementedError


def resolve_evidence(
    items: Sequence[FieldEvidence | SentenceEvidence], ctx: SemanticContext
) -> tuple[dict[str, str], list[FieldError]]:
    # TODO: превратить evidence в словарь {поле: цитата} и собрать ошибки.
    #   FieldEvidence -> цитата как есть.
    #   SentenceEvidence -> ctx.numbered.get(sentence_id). Нет такого предложения (или ctx.numbered is None)
    #   -> ошибка EVIDENCE_BAD_SENTENCE на пути "$.<field>", поле в словарь не попадает.
    #   Если на одно поле несколько записей — берите первую.
    raise NotImplementedError


def check_evidence(
    extraction: DocumentExtraction, quotes: dict[str, str], source_text: str
) -> list[FieldError]:
    # TODO: для каждого поля из EVIDENCE_FIELDS, значение которого не None:
    #   - нет цитаты в quotes -> EVIDENCE_MISSING на "$.<field>";
    #   - цитата не найдена в source_text (quote_in_source) -> EVIDENCE_NOT_FOUND;
    #   - поле из EVIDENCE_TEXT_FIELDS и str(value) не входит в цитату (value_in_quote) -> VALUE_NOT_IN_QUOTE.
    #   Для одного поля — не больше одной ошибки (проверки идут по порядку). Поля со значением None пропускать,
    #   лишние цитаты (для null-полей) не ошибка.
    raise NotImplementedError


def evidence_rule(extraction: DocumentExtraction, ctx: SemanticContext) -> list[FieldError]:
    # TODO: правило цепочки для grounding.
    #   - у extraction нет атрибута evidence (обычный DocumentExtraction) -> одна ошибка EVIDENCE_MISSING на "$.evidence";
    #   - ctx.source_text пуст -> одна ошибка SOURCE_MISSING на "$" (без источника проверять нечего);
    #   - иначе quotes, errors = resolve_evidence(extraction.evidence, ctx); вернуть errors + check_evidence(...).
    raise NotImplementedError


def default_rules(grounded: bool = False) -> list[SemanticCheck]:
    # TODO: список правил по умолчанию, в таком порядке:
    #   ИНН (check_inn по extraction.counterparty_inn), дата (check_date по extraction.doc_date),
    #   суммы (check_amounts); при grounded=True — ещё и evidence_rule в конце.
    #   Каждое правило — функция (extraction, ctx) -> list[FieldError]; оберните check_* в lambda или def.
    raise NotImplementedError


class SemanticValidator:
    def __init__(self, rules: Sequence[SemanticCheck] | None = None) -> None:
        # TODO: сохранить rules (None -> default_rules())
        ...

    def validate(
        self, extraction: DocumentExtraction, ctx: SemanticContext | None = None
    ) -> tuple[FieldError, ...]:
        # TODO: прогнать ВСЕ правила (не останавливаясь на первой ошибке) и вернуть кортеж ошибок
        #   в порядке правил. ctx=None -> SemanticContext().
        #   Правило, бросившее исключение, не должно ронять цепочку: добавьте ошибку RULE_CRASHED
        #   на пути "$" с именем правила (getattr(rule, "__name__", repr(rule))) и текстом исключения в message.
        raise NotImplementedError


def validate_semantic(
    outcome: ValidationOutcome,
    ctx: SemanticContext | None = None,
    *,
    validator: SemanticValidator | None = None,
) -> ValidationOutcome:
    # TODO: второй этап валидации после схемной (урок 3.1).
    #   - outcome.value is None или в outcome есть ошибки -> вернуть outcome без изменений
    #     (семантику проверяют только у объекта, прошедшего схему);
    #   - иначе errors = (validator or SemanticValidator()).validate(outcome.value, ctx) и вернуть
    #     ValidationOutcome(value=outcome.value, errors=errors, raw_text=outcome.raw_text).
    #     Значение остаётся в outcome: политики урока 3.3 решают, что с ним делать.
    raise NotImplementedError


def semantic_level(outcome: ValidationOutcome) -> str:
    # TODO: ValidationOutcome.level различает только syntax/schema. Верните:
    #   нет ошибок -> LEVEL_OK ("ok"); есть ошибка syntax -> "syntax"; все ошибки semantic -> LEVEL_SEMANTIC;
    #   иначе -> "schema". Константы бери из app.structured.failures.
    raise NotImplementedError
