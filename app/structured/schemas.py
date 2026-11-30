from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

__all__ = [
    "DocumentType",
    "DocumentStatus",
    "Currency",
    "DocumentExtraction",
    "EXTRACTION_FIELD_ORDER",
]


# Эти модели готовы: на них строятся уроки 3.2-3.4 (семантика, политики, реестр контрактов).
# Не меняйте имена и порядок полей — от них зависят тесты следующих уроков.


class DocumentType(str, Enum):
    CONTRACT = "contract"
    INVOICE = "invoice"
    ACT = "act"
    LETTER = "letter"
    OTHER = "other"  # выход «не подошло»: без него модель подгоняет ответ под ближайший класс


class DocumentStatus(str, Enum):
    DRAFT = "draft"
    SIGNED = "signed"
    PAID = "paid"
    CANCELLED = "cancelled"
    UNKNOWN = "unknown"  # статус не удалось определить по тексту


# Literal даёт закрытый enum прямо в JSON Schema, без отдельного класса
Currency = Literal["RUB", "USD", "EUR", "CNY", "other"]


class DocumentExtraction(BaseModel):
    """Реквизиты входящего документа, как их возвращает модель."""

    # extra="forbid" -> additionalProperties: false в JSON Schema и ошибка extra_forbidden при валидации
    model_config = ConfigDict(extra="forbid")

    # Рассуждение стоит ПЕРЕД выводами (урок 2.4): модель сначала пишет признаки, потом классифицирует.
    rationale: str = Field(
        description="Кратко: по каким признакам определены тип и статус и какие реквизиты найдены в тексте"
    )
    doc_type: DocumentType = Field(
        description="Тип документа. Если ни один не подходит или текст неоднозначен — other"
    )
    number: str | None = Field(description="Номер документа как в тексте; null, если номера нет")
    doc_date: date | None = Field(description="Дата документа в формате YYYY-MM-DD; null, если даты нет")
    counterparty_inn: str | None = Field(
        description="ИНН контрагента, 10 или 12 цифр строкой; null, если не указан"
    )
    counterparty_name: str | None = Field(description="Название контрагента; null, если не указано")
    amount_net: float | None = Field(description="Сумма без НДС числом; null, если не указана")
    vat_amount: float | None = Field(description="Сумма НДС числом; 0, если НДС нет; null, если неизвестно")
    amount_gross: float | None = Field(description="Сумма с НДС числом; null, если не указана")
    currency: Currency = Field(description="Код валюты; other, если валюта не из списка или не указана")
    status: DocumentStatus = Field(description="Статус документа; unknown, если из текста он не следует")


# Порядок полей в генерируемой схеме = порядок генерации моделью
EXTRACTION_FIELD_ORDER: tuple[str, ...] = tuple(DocumentExtraction.model_fields)
