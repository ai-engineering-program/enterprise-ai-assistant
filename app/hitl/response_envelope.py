from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.hitl.confidence import LEVEL_HIGH, LEVEL_LOW, LEVEL_MEDIUM, ConfidenceResult
from app.hitl.review_queue import VERDICT_APPROVE, VERDICT_REJECT, ReviewResult
from app.hitl.uncertainty import (
    NEXT_CLARIFY,
    NEXT_HANDOFF,
    NEXT_OUT_OF_SCOPE,
    REFUSAL_TEMPLATES,
    AnswerAction,
    AnswerDecision,
)


__all__ = [
    "ENVELOPE_VERSION",
    "LEVELS",
    "REVIEW_NONE",
    "REVIEW_PENDING",
    "REVIEW_APPROVED",
    "REVIEW_REJECTED",
    "REVIEW_HANDED_OFF",
    "REVIEW_STATUSES",
    "ACTION_USE",
    "ACTION_VERIFY",
    "ACTION_WAIT_REVIEW",
    "ACTION_CLARIFY",
    "ACTION_HANDOFF",
    "ACTION_OUT_OF_SCOPE",
    "ACTIONS",
    "REFUSAL_ACTIONS",
    "CAVEAT_CONFLICT",
    "CAVEAT_STALE",
    "CAVEAT_VERIFY",
    "CAVEAT_PRIORITY",
    "MAX_CAVEATS",
    "MAX_SOURCES",
    "WordingPolicy",
    "DEFAULT_POLICY",
    "Source",
    "Caveat",
    "ReviewInfo",
    "ResponseEnvelope",
    "select_sources",
    "cap_level",
    "select_caveats",
    "choose_action",
    "review_status_from",
    "build_refusal",
    "build_envelope",
    "feedback_options",
    "UsageRecord",
    "TrustStats",
    "ALL_LEVELS",
    "trust_report",
]

ENVELOPE_VERSION = 1

# Уровни уверенности от сильного к слабому (значения — из app/hitl/confidence.py, урок 6.2).
LEVELS = (LEVEL_HIGH, LEVEL_MEDIUM, LEVEL_LOW)

# Статус проверки человеком. «Передано оператору» заведён здесь: эскалация (урок 6.3) пишется отдельно.
REVIEW_NONE = "none"
REVIEW_PENDING = "pending"
REVIEW_APPROVED = "approved"
REVIEW_REJECTED = "rejected"
REVIEW_HANDED_OFF = "handed_to_operator"
REVIEW_STATUSES = (REVIEW_NONE, REVIEW_PENDING, REVIEW_APPROVED, REVIEW_REJECTED, REVIEW_HANDED_OFF)

# Рекомендованное действие пользователю.
ACTION_USE = "use"                    # можно действовать
ACTION_VERIFY = "verify_in_source"    # сверьтесь с источником (только если источник есть)
ACTION_WAIT_REVIEW = "wait_review"    # ответ ждёт проверки человеком
ACTION_CLARIFY = "clarify"            # уточните вопрос
ACTION_HANDOFF = "handoff"            # обращение передано оператору
ACTION_OUT_OF_SCOPE = "out_of_scope"  # вопрос не к ассистенту
ACTIONS = (
    ACTION_USE,
    ACTION_VERIFY,
    ACTION_WAIT_REVIEW,
    ACTION_CLARIFY,
    ACTION_HANDOFF,
    ACTION_OUT_OF_SCOPE,
)
REFUSAL_ACTIONS = (ACTION_CLARIFY, ACTION_HANDOFF, ACTION_OUT_OF_SCOPE)

# Оговорки: чем раньше в кортеже, тем важнее (при превышении лимита отбрасываются с конца).
CAVEAT_CONFLICT = "source_conflict"
CAVEAT_STALE = "stale_source"
CAVEAT_VERIFY = "verify"
CAVEAT_PRIORITY = (CAVEAT_CONFLICT, CAVEAT_STALE, CAVEAT_VERIFY)

MAX_CAVEATS = 2
MAX_SOURCES = 3

_ACTION_BY_NEXT = {
    NEXT_CLARIFY: ACTION_CLARIFY,
    NEXT_OUT_OF_SCOPE: ACTION_OUT_OF_SCOPE,
    NEXT_HANDOFF: ACTION_HANDOFF,
}


def _frozen(mapping: Mapping[str, str]) -> Mapping[str, str]:
    return MappingProxyType(dict(mapping))


@dataclass(frozen=True)
class WordingPolicy:
    """Формулировки и лимиты. Тексты видит пользователь, поэтому живут в конфигурации, а не в коде сборки."""

    max_caveats: int = MAX_CAVEATS
    max_sources: int = MAX_SOURCES
    level_headlines: Mapping[str, str] = field(
        default_factory=lambda: _frozen(
            {
                LEVEL_HIGH: "Ответ по документам компании",
                LEVEL_MEDIUM: "Сверьте с источником перед действием",
                LEVEL_LOW: "Предварительный ответ: нужна проверка оператором",
            }
        )
    )
    approved_headline: str = "Проверено сотрудником"
    pending_headline: str = "Ответ проверяет сотрудник"
    refusal_headlines: Mapping[str, str] = field(
        default_factory=lambda: _frozen(
            {
                ACTION_CLARIFY: "Нужно уточнение",
                ACTION_HANDOFF: "Передано оператору",
                ACTION_OUT_OF_SCOPE: "Вопрос вне моей области",
            }
        )
    )
    caveat_texts: Mapping[str, str] = field(
        default_factory=lambda: _frozen(
            {
                CAVEAT_CONFLICT: "Источники расходятся: уточните актуальную редакцию у оператора.",
                CAVEAT_STALE: "Документ мог устареть: проверьте дату редакции.",
                CAVEAT_VERIFY: "Ответ не проверен сотрудником: сверьтесь с источником перед действием.",
            }
        )
    )

    def __post_init__(self) -> None:
        if self.max_caveats < 0 or self.max_sources < 0:
            raise ValueError("лимиты не могут быть отрицательными")
        for level in LEVELS:
            if not self.level_headlines.get(level):
                raise ValueError(f"нет заголовка для уровня {level}")
        for code in CAVEAT_PRIORITY:
            if not self.caveat_texts.get(code):
                raise ValueError(f"нет текста оговорки {code}")
        for action in REFUSAL_ACTIONS:
            if not self.refusal_headlines.get(action):
                raise ValueError(f"нет заголовка отказа {action}")


DEFAULT_POLICY = WordingPolicy()


# ----------------------------------------------------------------------------------------
# Контракт ответа
# ----------------------------------------------------------------------------------------


class Source(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    doc_id: str
    title: str
    locator: str = ""      # «п. 4.2», «раздел 3»: без него «проверьте в регламенте» бесполезно
    url: str = ""
    updated_at: str = ""   # дата редакции документа, ISO-строка

    @field_validator("doc_id", "title")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("поле не может быть пустым")
        return value.strip()


class Caveat(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    code: str
    text: str

    @model_validator(mode="after")
    def _check(self) -> "Caveat":
        if self.code not in CAVEAT_PRIORITY:
            raise ValueError(f"неизвестный код оговорки: {self.code}")
        if not self.text.strip():
            raise ValueError("текст оговорки не может быть пустым")
        return self


class ReviewInfo(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    status: str = REVIEW_NONE
    reviewer_role: str = ""

    @field_validator("status")
    @classmethod
    def _known_status(cls, value: str) -> str:
        if value not in REVIEW_STATUSES:
            raise ValueError(f"неизвестный статус проверки: {value}")
        return value


class ResponseEnvelope(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    version: int = ENVELOPE_VERSION
    text: str
    answered: bool = True
    level: str
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)  # служебное: клиенту не отдаётся
    headline: str = ""
    sources: tuple[Source, ...] = ()
    not_found: tuple[str, ...] = ()
    caveats: tuple[Caveat, ...] = ()
    review: ReviewInfo = ReviewInfo()
    action: str

    @model_validator(mode="after")
    def _check(self) -> "ResponseEnvelope":
        # TODO: text не пустой после strip; level из LEVELS; action из ACTIONS; коды оговорок не повторяются
        #       (нарушение любого правила -> ValueError: pydantic завернёт его в ValidationError)
        # TODO: ответ по существу (answered=True):
        #       - action не из (ACTION_CLARIFY, ACTION_OUT_OF_SCOPE)
        #       - level == LEVEL_HIGH требует непустых sources
        #       - action == ACTION_VERIFY требует непустых sources
        # TODO: отказ (answered=False): action из REFUSAL_ACTIONS, level == LEVEL_LOW, sources пусты
        return self

    def to_client_dict(self) -> dict[str, Any]:
        # TODO: JSON-совместимый словарь для UI БЕЗ поля confidence (model_dump(mode="json", exclude=...))
        ...

    def to_internal_dict(self) -> dict[str, Any]:
        # TODO: JSON-совместимый словарь со всеми полями, включая confidence (для логов и трейсов)
        ...


# ----------------------------------------------------------------------------------------
# Правила выбора формулировок
# ----------------------------------------------------------------------------------------


def select_sources(sources: Sequence[Source], limit: int = MAX_SOURCES) -> tuple[Source, ...]:
    # TODO: limit < 0 -> ValueError
    # TODO: убрать дубликаты по паре (doc_id, locator), оставляя первое вхождение
    # TODO: источники с locator — раньше источников без него; внутри групп порядок поиска сохраняется (стабильно)
    # TODO: вернуть не больше limit источников
    ...


def cap_level(level: str, has_sources: bool) -> str:
    # TODO: неизвестный уровень -> ValueError
    # TODO: LEVEL_HIGH без источников -> LEVEL_MEDIUM (ответ без ссылки не может быть «высоким»); иначе уровень как есть
    ...


def select_caveats(
    level: str,
    *,
    conflict: bool = False,
    stale: bool = False,
    review_status: str = REVIEW_NONE,
    policy: WordingPolicy = DEFAULT_POLICY,
) -> tuple[Caveat, ...]:
    # TODO: неизвестный level или review_status -> ValueError
    # TODO: кандидаты: CAVEAT_CONFLICT при conflict; CAVEAT_STALE при stale;
    #       CAVEAT_VERIFY — только если level != LEVEL_HIGH и review_status != REVIEW_APPROVED
    # TODO: упорядочить по CAVEAT_PRIORITY, оставить не больше policy.max_caveats (лишние — с конца)
    # TODO: текст оговорки — policy.caveat_texts[код]
    ...


def choose_action(level: str, *, review_status: str = REVIEW_NONE, has_sources: bool = True) -> str:
    # TODO: неизвестный level или review_status -> ValueError
    # TODO: по порядку: approved -> ACTION_USE; rejected и handed_to_operator -> ACTION_HANDOFF;
    #       pending и level != high -> ACTION_WAIT_REVIEW (выборочная проверка high-ответа его не задерживает);
    #       high -> ACTION_USE; medium и есть источники -> ACTION_VERIFY; всё остальное -> ACTION_HANDOFF
    ...


def review_status_from(result: Optional[ReviewResult], *, handed_off: bool = False) -> str:
    # TODO: result есть: consensus == VERDICT_APPROVE -> REVIEW_APPROVED; VERDICT_REJECT -> REVIEW_REJECTED;
    #       любой другой consensus (в том числе None при ничьей) -> REVIEW_PENDING
    # TODO: result нет: handed_off -> REVIEW_HANDED_OFF, иначе REVIEW_NONE
    ...


# ----------------------------------------------------------------------------------------
# Построители
# ----------------------------------------------------------------------------------------


def build_refusal(
    decision: AnswerDecision,
    *,
    not_found: Sequence[str] = (),
    review_status: Optional[str] = None,
    policy: WordingPolicy = DEFAULT_POLICY,
) -> ResponseEnvelope:
    # TODO: decision.answers -> ValueError; next_step вне _ACTION_BY_NEXT -> ValueError
    # TODO: текст — REFUSAL_TEMPLATES[decision.next_step] (не render_refusal: не зависим от задания 6.1)
    # TODO: ResponseEnvelope(answered=False, level=LEVEL_LOW, confidence=None, headline=policy.refusal_headlines[action],
    #       not_found=..., review=ReviewInfo(status=...), action=...)
    # TODO: review_status по умолчанию: REVIEW_HANDED_OFF для ACTION_HANDOFF, иначе REVIEW_NONE
    ...


def build_envelope(
    text: str,
    confidence: ConfidenceResult,
    *,
    decision: Optional[AnswerDecision] = None,
    sources: Sequence[Source] = (),
    not_found: Sequence[str] = (),
    conflict: bool = False,
    stale: bool = False,
    review: Optional[ReviewResult] = None,
    handed_off: bool = False,
    policy: WordingPolicy = DEFAULT_POLICY,
) -> ResponseEnvelope:
    # TODO: status = review_status_from(review, handed_off=handed_off)
    # TODO: status == REVIEW_REJECTED -> отказ build_refusal(AnswerDecision(AnswerAction.REFUSE, NEXT_HANDOFF,
    #       ("review_rejected",)), not_found=..., review_status=REVIEW_REJECTED): отклонённый ответ не показываем
    # TODO: decision задан и не отвечает (decision.answers == False) -> build_refusal(decision, not_found=...)
    # TODO: пустой text (после strip) -> ValueError
    # TODO: chosen = select_sources(sources, policy.max_sources); level = cap_level(confidence.level, bool(chosen))
    # TODO: action = choose_action(...); caveats = select_caveats(...)
    # TODO: headline: approved -> policy.approved_headline; pending и level != high -> policy.pending_headline;
    #       иначе policy.level_headlines[level]
    # TODO: ResponseEnvelope(text=text.strip(), answered=True, level, confidence=round(confidence.confidence, 4), ...)
    ...


# ----------------------------------------------------------------------------------------
# Обратная связь в интерфейсе
# ----------------------------------------------------------------------------------------


def feedback_options(envelope: ResponseEnvelope) -> tuple[str, ...]:
    """Коды причин для формы 👎 (совпадают с SUPPORT_TAXONOMY урока 8.1)."""
    # TODO: отказ (answered=False) -> ("irrelevant", "other")
    # TODO: иначе ["factual_error", "outdated", "irrelevant", "incomplete"]; "bad_source" добавить, если есть источники
    # TODO: есть оговорка CAVEAT_STALE -> "outdated" переезжает на первое место (без дубля)
    # TODO: "other" всегда последний
    ...


# ----------------------------------------------------------------------------------------
# Измерение доверия
# ----------------------------------------------------------------------------------------

ALL_LEVELS = "all"


@dataclass(frozen=True)
class UsageRecord:
    level: str
    followed: bool    # пользователь действовал по ответу
    correct: bool     # ответ был верным (по проверке экспертом или судьёй)


@dataclass(frozen=True)
class TrustStats:
    level: str
    n: int
    follow_rate: float
    accuracy: float
    overtrust_rate: float     # последовали и ошиблись: доля ошибочных действий
    undertrust_rate: float    # не последовали, хотя ответ верный

    @property
    def trust_gap(self) -> float:
        return self.follow_rate - self.accuracy


def _stats(level: str, records: Sequence[UsageRecord]) -> TrustStats:
    n = len(records)
    followed = sum(1 for r in records if r.followed)
    correct = sum(1 for r in records if r.correct)
    over = sum(1 for r in records if r.followed and not r.correct)
    under = sum(1 for r in records if not r.followed and r.correct)
    return TrustStats(level, n, followed / n, correct / n, over / n, under / n)


def trust_report(records: Sequence[UsageRecord]) -> dict[str, TrustStats]:
    # TODO: уровень записи вне LEVELS -> ValueError
    # TODO: для каждого уровня из LEVELS (в порядке LEVELS), у которого есть записи, посчитать _stats(level, группа)
    # TODO: если записи вообще есть — добавить ключ ALL_LEVELS со статистикой по всем записям; пустой вход -> {}
    ...
