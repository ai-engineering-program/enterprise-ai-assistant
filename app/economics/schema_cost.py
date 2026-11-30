from __future__ import annotations

import json
import math
import types
import typing
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Iterator, Mapping, Sequence, Union, get_args, get_origin

from pydantic import BaseModel, ConfigDict, Field, create_model

from app.routing.cost import DEFAULT_PRICES, TOKENS_PER_MILLION, ModelPrice
from app.structured.schemas import DocumentExtraction

__all__ = [
    "TokenCounter",
    "DEFAULT_CHARS_PER_TOKEN",
    "DEFAULT_PRICE",
    "DEFAULT_ENUM_CODES",
    "SerializationStyle",
    "ResponseFormat",
    "ResponseVariant",
    "VariantComparison",
    "make_token_counter",
    "serialize_response",
    "drop_nulls",
    "rename_keys",
    "apply_enum_codes",
    "make_short_aliases",
    "walk_models",
    "all_field_names",
    "make_alias_model",
    "from_compact",
    "check_alias_descriptions",
    "evidence_as_ids",
    "count_response_tokens",
    "output_cost_rub",
    "compare_variants",
    "expansion_ratio",
    "monthly_saving_rub",
    "sample_documents",
    "sample_source_sentences",
    "sample_evidence_pair",
]

TokenCounter = Callable[[str], int]

DEFAULT_CHARS_PER_TOKEN = 2.4
DEFAULT_PRICE: ModelPrice = DEFAULT_PRICES["strong-default"]

DEFAULT_ENUM_CODES: dict[str, dict[str, str]] = {
    "doc_type": {"contract": "C", "invoice": "I", "act": "A", "letter": "L", "other": "O"},
    "status": {"draft": "d", "signed": "s", "paid": "p", "cancelled": "c", "unknown": "u"},
}


class SerializationStyle(str, Enum):
    PRETTY = "pretty"
    MINIFIED = "minified"


@dataclass(frozen=True)
class ResponseFormat:
    name: str
    pretty: bool = False
    drop_null_fields: bool = False
    key_map: Mapping[str, str] = field(default_factory=dict)
    enum_codes: Mapping[str, Mapping[str, str]] = field(default_factory=dict)

    def render(self, data: Mapping[str, Any]) -> str:
        # TODO: применить в таком порядке: enum_codes -> drop_nulls (если drop_null_fields) -> rename_keys (если key_map)
        # TODO: сериализовать: PRETTY при pretty=True, иначе MINIFIED. Исходный data не мутировать
        raise NotImplementedError


@dataclass(frozen=True)
class ResponseVariant:
    name: str
    examples: Sequence[Mapping[str, Any]]
    fmt: ResponseFormat


@dataclass(frozen=True)
class VariantComparison:
    # saving_pct: экономия токенов относительно первого варианта в списке, в процентах
    name: str
    avg_chars: float
    avg_tokens: float
    avg_cost_rub: float
    cost_per_1000_rub: float
    saving_pct: float


def make_token_counter(chars_per_token: float = DEFAULT_CHARS_PER_TOKEN) -> TokenCounter:
    # TODO: chars_per_token <= 0 -> ValueError (проверять сразу при создании счётчика)
    # TODO: вернуть функцию text -> число токенов: ceil(len(text) / chars_per_token);
    #       пустая строка -> 0, любой непустой текст -> не меньше 1
    raise NotImplementedError


def serialize_response(data: Any, *, style: SerializationStyle = SerializationStyle.MINIFIED) -> str:
    # TODO: PRETTY -> json.dumps(..., ensure_ascii=False, indent=2)
    # TODO: MINIFIED -> json.dumps(..., ensure_ascii=False, separators=(",", ":"))
    #       кириллица не должна превращаться в \uXXXX: это раздувает и токены, и счёт
    raise NotImplementedError


def drop_nulls(data: Any, *, keep: frozenset[str] = frozenset()) -> Any:
    # TODO: рекурсивно убрать из словарей ключи со значением None (в том числе внутри списков и вложенных объектов)
    # TODO: ключи из keep сохраняются даже при None; 0, "", False, [] остаются; входные данные не мутировать
    raise NotImplementedError


def rename_keys(data: Any, mapping: Mapping[str, str]) -> Any:
    # TODO: рекурсивно переименовать ключи по mapping (словари внутри списков и вложенных объектов тоже);
    #       ключи вне mapping остаются, ЗНАЧЕНИЯ не переименовываются
    # TODO: если после переименования два ключа одного объекта совпали -> ValueError; вход не мутировать
    raise NotImplementedError


def apply_enum_codes(data: Any, codes: Mapping[str, Mapping[str, str]]) -> Any:
    # TODO: рекурсивно заменить строковые значения полей из codes на короткие коды:
    #       {"status": "paid"} + {"status": {"paid": "p"}} -> {"status": "p"}
    # TODO: значение, которого нет в codes[поле], и нестроковые значения (None, числа) остаются как есть
    raise NotImplementedError


def make_short_aliases(names: Sequence[str]) -> dict[str, str]:
    # TODO: короткий алиас = первые буквы частей имени: "counterparty_inn" -> "ci", "number" -> "n"
    # TODO: при совпадении добавить числовой суффикс начиная с 2: "s", "s2", "s3" (порядок — как в names)
    # TODO: повторы в names игнорировать; результат — {имя: алиас}, все алиасы уникальны
    raise NotImplementedError


def iter_nested_models(annotation: Any) -> Iterator[type[BaseModel]]:
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        yield annotation
        return
    if get_origin(annotation) is typing.Literal:
        return
    for arg in get_args(annotation):
        yield from iter_nested_models(arg)


def map_annotation(annotation: Any, fn: Callable[[type[BaseModel]], Any]) -> Any:
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return fn(annotation)
    origin = get_origin(annotation)
    if origin is None or origin is typing.Literal or origin is typing.Annotated:
        return annotation
    args = tuple(map_annotation(a, fn) for a in get_args(annotation))
    if origin in (Union, types.UnionType):
        return Union[args]
    return origin[args]


def walk_models(model: type[BaseModel]) -> list[type[BaseModel]]:
    # TODO: обойти модель и все вложенные модели (iter_nested_models по аннотациям полей);
    #       вернуть список без повторов, первым — сама model; защита от циклов обязательна
    raise NotImplementedError


def all_field_names(model: type[BaseModel]) -> list[str]:
    # TODO: имена полей модели и всех вложенных моделей: без повторов, порядок — по walk_models и порядку полей
    raise NotImplementedError


def make_alias_model(
    model: type[BaseModel],
    aliases: Mapping[str, str],
    *,
    _cache: dict[type[BaseModel], type[BaseModel]] | None = None,
) -> type[BaseModel]:
    # TODO: для каждого поля model.model_fields: alias = aliases.get(имя, имя);
    #       два поля с одинаковым alias -> ValueError
    # TODO: аннотацию пропустить через map_annotation, подставив для вложенных моделей
    #       make_alias_model(m, aliases, _cache=cache) (кеш защищает от повторного создания)
    # TODO: Field(default или ..., alias=alias, description=info.description) — описание ОБЯЗАТЕЛЬНО сохранить
    # TODO: pydantic.create_model(f"{model.__name__}Compact", __config__=ConfigDict(extra="forbid", populate_by_name=True), **fields)
    #       порядок полей сохраняется; исходная модель не меняется
    raise NotImplementedError


def from_compact(alias_model: type[BaseModel], full_model: type[BaseModel], raw: str | Mapping[str, Any]) -> BaseModel:
    # TODO: raw-строка -> alias_model.model_validate_json, словарь -> model_validate
    # TODO: результат model_dump() (полные имена!) провалидировать full_model и вернуть; ошибки — ValidationError без обёрток
    raise NotImplementedError


def check_alias_descriptions(
    model: type[BaseModel], aliases: Mapping[str, str], *, min_len: int = 15
) -> list[str]:
    # TODO: по всем моделям из walk_models: поле, у которого alias != имя, и описание короче min_len
    #       (после strip; None = пусто) -> "ИмяМодели.поле"; поля без алиаса не проверять
    raise NotImplementedError


def _norm(text: str) -> str:
    return " ".join(text.replace("\xa0", " ").split())


def evidence_as_ids(evidence: Sequence[Mapping[str, Any]], sentences: Sequence[str]) -> list[dict[str, Any]]:
    # TODO: для каждого элемента {"field", "quote"} найти ПЕРВОЕ предложение (нумерация с 1), содержащее цитату,
    #       после нормализации пробелов (\xa0 и любые серии пробельных символов -> один пробел)
    # TODO: вернуть [{"field": ..., "sentence_id": ...}] в том же порядке; цитаты нет в источнике -> ValueError
    raise NotImplementedError


def count_response_tokens(
    data: Mapping[str, Any], fmt: ResponseFormat, counter: TokenCounter | None = None
) -> int:
    # TODO: counter по умолчанию — make_token_counter(); вернуть counter(fmt.render(data))
    raise NotImplementedError


def output_cost_rub(tokens: float, price: ModelPrice = DEFAULT_PRICE) -> float:
    # TODO: tokens * price.output_per_mtok / TOKENS_PER_MILLION; отрицательные tokens -> ValueError
    raise NotImplementedError


def compare_variants(
    variants: Sequence[ResponseVariant],
    *,
    price: ModelPrice = DEFAULT_PRICE,
    counter: TokenCounter | None = None,
) -> list[VariantComparison]:
    # TODO: пустой список вариантов, повтор имён или вариант без примеров -> ValueError
    # TODO: для каждого варианта: тексты fmt.render(пример) по всем примерам; средние avg_chars и avg_tokens
    # TODO: avg_cost_rub = output_cost_rub(avg_tokens, price); cost_per_1000_rub = avg_cost_rub * 1000
    # TODO: saving_pct — экономия токенов относительно ПЕРВОГО варианта в процентах (у первого 0.0)
    raise NotImplementedError


def expansion_ratio(response_tokens: int, source_tokens: int) -> float:
    # TODO: response_tokens / source_tokens; source_tokens <= 0 -> ValueError
    raise NotImplementedError


def monthly_saving_rub(base: VariantComparison, other: VariantComparison, calls_per_month: int) -> float:
    # TODO: (base.avg_cost_rub - other.avg_cost_rub) * calls_per_month; calls_per_month < 0 -> ValueError
    raise NotImplementedError


# --------------------------------------------------------------------------
# Примеры данных (готово, не менять)
# --------------------------------------------------------------------------

_SOURCE_SENTENCES: tuple[str, ...] = (
    "Счёт № 45-2025 от 12.03.2025 выставлен ООО «Ромашка», ИНН 7707083893.",
    "Сумма без НДС составляет 100 000,00 руб., НДС 20% — 20 000,00 руб.",
    "Итого к оплате 120 000,00 руб.",
    "Оплата поступила 14.03.2025.",
)


def sample_source_sentences() -> list[str]:
    return list(_SOURCE_SENTENCES)


def sample_documents() -> list[dict[str, Any]]:
    raw = [
        {
            "rationale": "Документ назван счётом, номер и дата указаны в первом предложении, НДС 20% выделен отдельно, оплата поступила, поэтому статус paid.",
            "doc_type": "invoice", "number": "45-2025", "doc_date": "2025-03-12",
            "counterparty_inn": "7707083893", "counterparty_name": "ООО «Ромашка»",
            "amount_net": 100000.0, "vat_amount": 20000.0, "amount_gross": 120000.0,
            "currency": "RUB", "status": "paid",
        },
        {
            "rationale": "Это письмо без реквизитов и сумм: есть только контрагент, статус из текста не следует.",
            "doc_type": "letter", "number": None, "doc_date": None,
            "counterparty_inn": None, "counterparty_name": "АО «Вектор»",
            "amount_net": None, "vat_amount": None, "amount_gross": None,
            "currency": "other", "status": "unknown",
        },
        {
            "rationale": "Договор поставки с номером и датой, суммы указаны с НДС, подписи есть, поэтому статус signed.",
            "doc_type": "contract", "number": "Д-17/2025", "doc_date": "2025-02-03",
            "counterparty_inn": "7736050003", "counterparty_name": "ООО «Север-Трейд»",
            "amount_net": 250000.0, "vat_amount": 50000.0, "amount_gross": 300000.0,
            "currency": "RUB", "status": "signed",
        },
    ]
    return [DocumentExtraction.model_validate(item).model_dump(mode="json") for item in raw]


def sample_evidence_pair() -> tuple[dict[str, Any], dict[str, Any]]:
    base = sample_documents()[0]
    sentences = sample_source_sentences()
    quotes = [
        {"field": "number", "quote": sentences[0]},
        {"field": "doc_date", "quote": sentences[0]},
        {"field": "counterparty_inn", "quote": sentences[0]},
        {"field": "counterparty_name", "quote": sentences[0]},
        {"field": "amount_net", "quote": sentences[1]},
        {"field": "vat_amount", "quote": sentences[1]},
        {"field": "amount_gross", "quote": sentences[2]},
    ]
    by_quotes = {**base, "evidence": quotes}
    ids = [1, 1, 1, 1, 2, 2, 3]  # номера предложений для тех же полей (готово, без вызова вашего кода)
    by_ids = {**base, "evidence": [{"field": q["field"], "sentence_id": i} for q, i in zip(quotes, ids)]}
    return by_quotes, by_ids
