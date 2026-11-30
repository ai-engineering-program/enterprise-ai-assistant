from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from typing import Literal, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.agents.agent_state import PERSISTABLE_SOURCES, SOURCES
from app.agents.tool_registry import (
    SIDE_EFFECT_READ,
    SIDE_EFFECT_REVERSIBLE_WRITE,
    AgentToolRegistry,
    ExecutableTool,
    ToolSpec,
)
from app.context.long_term_memory import (
    DURABLE_FACT_KEYWORDS,
    TRANSIENT_ACKNOWLEDGEMENT_PHRASES,
    ClockFn,
    Fact,
)

__all__ = [
    "FACT_PREFERENCE",
    "FACT_ACCOUNT",
    "FACT_CONTACT_RULE",
    "FACT_NOTE",
    "FACT_TYPES",
    "STATUS_STORED",
    "STATUS_UPDATED",
    "STATUS_DUPLICATE",
    "STATUS_REJECTED",
    "REASON_SOURCE",
    "REASON_CONFIDENCE",
    "REASON_VOLATILE",
    "REASON_TRANSIENT",
    "REASON_TOO_SHORT",
    "REASON_NO_SIGNAL",
    "REASON_QUOTA",
    "REASON_HINTS",
    "DEFAULT_MIN_CONFIDENCE",
    "DEFAULT_MAX_RECORDS",
    "DEFAULT_TTL_DAYS",
    "MAX_TTL_DAYS",
    "MAX_RECALL_LIMIT",
    "VOLATILE_KEYS",
    "MEMORY_USAGE_PROMPT",
    "MemoryRecord",
    "RememberArgs",
    "RecallArgs",
    "ForgetArgs",
    "RememberResult",
    "RecalledFact",
    "RecallResult",
    "ForgetResult",
    "MemoryPolicy",
    "DEFAULT_POLICY",
    "WorthinessVerdict",
    "MemoryEntry",
    "AgentMemoryStore",
    "REMEMBER_SPEC",
    "RECALL_SPEC",
    "FORGET_SPEC",
    "normalize_value",
    "assess_worthiness",
    "rejected_result",
    "remember_tool",
    "recall_tool",
    "forget_tool",
    "build_memory_tools",
    "register_memory_tools",
]

# --------------------------------------------------------------------------
# Константы контракта
# --------------------------------------------------------------------------

# Тип факта. Для структурных типов сама схема уже говорит «это устойчивый факт»; свободная заметка (note)
# проходит дополнительный фильтр: в ней должен быть признак устойчивости из DURABLE_FACT_KEYWORDS (курс 4).
FACT_PREFERENCE = "preference"          # предпочтение клиента: язык, канал связи, формат
FACT_ACCOUNT = "account_attribute"      # устойчивый атрибут аккаунта: тариф, адрес доставки
FACT_CONTACT_RULE = "contact_rule"      # правило связи: «не звонить», «писать после 18:00»
FACT_NOTE = "note"                      # свободная заметка, самый рискованный тип
FACT_TYPES = (FACT_PREFERENCE, FACT_ACCOUNT, FACT_CONTACT_RULE, FACT_NOTE)

# Исход remember.
STATUS_STORED = "stored"          # новый ключ записан
STATUS_UPDATED = "updated"        # ключ был, значение изменилось: версия выросла
STATUS_DUPLICATE = "duplicate"    # ключ был с тем же значением: запись не создана, срок продлён
STATUS_REJECTED = "rejected"      # политика не пустила запись: см. reason

# Причины отказа (RememberResult.reason).
REASON_SOURCE = "source_not_allowed"
REASON_CONFIDENCE = "low_confidence"
REASON_VOLATILE = "volatile_key"
REASON_TRANSIENT = "transient_acknowledgement"
REASON_TOO_SHORT = "too_short"
REASON_NO_SIGNAL = "no_durable_signal"
REASON_QUOTA = "quota_exceeded"

# Подсказка модели: что делать после отказа. Попадает в RememberResult.message (результат инструмента читает модель).
REASON_HINTS: Mapping[str, str] = {
    REASON_SOURCE: "Источник не подходит для долгосрочной памяти: пишите только то, что подтвердил клиент.",
    REASON_CONFIDENCE: "Уверенность слишком низкая: сначала уточните у клиента, потом записывайте.",
    REASON_VOLATILE: "Это быстро меняющиеся данные: их берут из системы-источника при необходимости, а не из памяти.",
    REASON_TRANSIENT: "Реплика вежливости не является фактом о клиенте: не записывайте её.",
    REASON_TOO_SHORT: "Значение слишком короткое, чтобы быть фактом.",
    REASON_NO_SIGNAL: "В свободной заметке нет признака устойчивого факта: оформите её как preference или account_attribute.",
    REASON_QUOTA: "Лимит записей клиента исчерпан: удалите ненужную запись через forget или обновите существующий ключ.",
}

DEFAULT_MIN_CONFIDENCE = 0.6       # ниже — не пишем: сначала уточнить
DEFAULT_MAX_RECORDS = 50           # квота живых записей на одного пользователя
MAX_TTL_DAYS = 730                 # потолок срока жизни, который может запросить модель
MAX_RECALL_LIMIT = 10              # сколько фактов recall вернёт за раз

# Срок жизни по типу, если модель не указала ttl_days. Заметки живут недолго: это самый ненадёжный тип.
DEFAULT_TTL_DAYS: Mapping[str, int] = {
    FACT_PREFERENCE: 365,
    FACT_ACCOUNT: 180,
    FACT_CONTACT_RULE: 365,
    FACT_NOTE: 30,
}

# Ключи, которые по определению не «знание о клиенте»: время и данные из систем-источников истины (урок 4.1).
VOLATILE_KEYS = frozenset({"today", "current_date", "weekday", "current_time", "order_status", "ticket_status"})

# Фрагмент system prompt: когда звать инструменты памяти. Описания самих инструментов — в *_SPEC ниже.
MEMORY_USAGE_PROMPT = (
    "У вас есть долгосрочная память о клиенте. Перед вопросом, ответ на который клиент уже мог дать раньше, "
    "вызовите recall. Записывайте через remember только устойчивые факты, которые клиент сам сообщил или подтвердил. "
    "Не записывайте благодарности, реплики вежливости, сегодняшнюю дату, статусы заказов и свои догадки."
)


# --------------------------------------------------------------------------
# Контракт записи и аргументы инструментов (готово, не менять)
# --------------------------------------------------------------------------
# user_id в аргументах НЕТ намеренно: чью память читать и писать, решает код (build_memory_tools), а не модель.


class MemoryRecord(BaseModel):
    """Контракт записи памяти. Он же — аргументы инструмента remember: модель заполняет поля, а не пишет текст."""

    model_config = ConfigDict(extra="forbid")

    fact_type: Literal["preference", "account_attribute", "contact_rule", "note"] = Field(
        description="Тип факта: preference, account_attribute, contact_rule или note (свободная заметка, использовать в последнюю очередь)"
    )
    key: str = Field(
        pattern=r"^[a-z][a-z0-9_]{1,39}$",
        description="Стабильный ключ факта в snake_case, например delivery_address; тот же ключ обновляет значение",
    )
    value: str = Field(min_length=1, max_length=300, description="Значение факта своими словами, без лишнего текста")
    source: Literal["user_confirmed", "system_of_record", "tool_result", "long_term_memory", "model_inference"] = Field(
        description="Откуда факт: user_confirmed — клиент сам сообщил или подтвердил; model_inference — ваш вывод"
    )
    ttl_days: int | None = Field(
        default=None, ge=1, le=MAX_TTL_DAYS, description="Через сколько дней факт устареет; не указывайте, чтобы взять срок по типу"
    )
    confidence: float = Field(ge=0.0, le=1.0, description="Уверенность от 0 до 1: 1.0 — клиент назвал факт прямо")

    @field_validator("value")
    @classmethod
    def _value_not_blank(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("значение не может быть пустым")
        return v


RememberArgs = MemoryRecord


class RecallArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=200, description="Слова для поиска по ключам и значениям, например «telegram» или «delivery address»; ключи записаны латиницей")
    fact_type: Literal["preference", "account_attribute", "contact_rule", "note"] | None = Field(
        default=None, description="Искать только факты этого типа; не указывайте, чтобы искать по всем"
    )
    limit: int = Field(default=5, ge=1, le=MAX_RECALL_LIMIT, description="Сколько фактов вернуть, не больше 10")


class ForgetArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: str = Field(pattern=r"^[a-z][a-z0-9_]{1,39}$", description="Ключ факта, который нужно удалить (его показывает recall)")


class RememberResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["stored", "updated", "duplicate", "rejected"]
    key: str
    version: int = 0                      # версия записи после операции; 0 — записи нет
    previous_value: str | None = None     # прежнее значение при updated
    reason: str = ""                      # причина отказа при rejected
    message: str = ""                     # подсказка модели, что делать дальше


class RecalledFact(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: str
    value: str
    fact_type: str
    source: str
    confidence: float
    recorded_at: str                      # ISO 8601
    expires_at: str                       # ISO 8601


class RecallResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    count: int
    facts: list[RecalledFact]


class ForgetResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["forgotten", "not_found"]
    key: str


# --------------------------------------------------------------------------
# Политика «достойно ли памяти»
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class MemoryPolicy:
    """Все пороги в одном месте: их меняют конфигурацией, а не правкой кода. Готово, не менять."""

    allowed_sources: tuple[str, ...] = PERSISTABLE_SOURCES   # как в уроке 4.1: пишется только подтверждённое клиентом
    min_confidence: float = DEFAULT_MIN_CONFIDENCE
    min_value_length: int = 2
    volatile_keys: frozenset[str] = VOLATILE_KEYS
    default_ttl_days: Mapping[str, int] = field(default_factory=lambda: dict(DEFAULT_TTL_DAYS))
    max_records_per_user: int = DEFAULT_MAX_RECORDS

    def __post_init__(self) -> None:
        if self.max_records_per_user < 1:
            raise ValueError("max_records_per_user должен быть не меньше 1")
        if not 0.0 <= self.min_confidence <= 1.0:
            raise ValueError("min_confidence должен быть в диапазоне [0, 1]")
        unknown = [s for s in self.allowed_sources if s not in SOURCES]
        if unknown:
            raise ValueError(f"неизвестные источники: {unknown}")
        missing = [t for t in FACT_TYPES if t not in self.default_ttl_days]
        if missing:
            raise ValueError(f"нет срока жизни по умолчанию для типов: {missing}")


DEFAULT_POLICY = MemoryPolicy()


@dataclass(frozen=True)
class WorthinessVerdict:
    worthy: bool
    reason: str = ""      # одна из REASON_*; пусто, если worthy


def normalize_value(value: str) -> str:
    # Нормальная форма значения: по ней сравнивают дубликаты и ищут фразы-подтверждения.
    # TODO: " ".join(value.lower().split()) — нижний регистр, схлопнуть пробелы и переводы строк
    # TODO: затем убрать по краям символы из " .,!?;:…" (strip) — «Спасибо!» и «спасибо» должны совпасть
    ...


def assess_worthiness(record: MemoryRecord, policy: MemoryPolicy = DEFAULT_POLICY) -> WorthinessVerdict:
    # Правила проверяются СТРОГО в этом порядке, возвращается первая сработавшая причина:
    # TODO: 1. record.source не в policy.allowed_sources -> WorthinessVerdict(False, REASON_SOURCE)
    # TODO: 2. record.confidence < policy.min_confidence -> REASON_CONFIDENCE
    # TODO: 3. record.key в policy.volatile_keys -> REASON_VOLATILE
    # TODO: 4. normalized = normalize_value(record.value); normalized целиком (не подстрока!) входит в
    #          TRANSIENT_ACKNOWLEDGEMENT_PHRASES -> REASON_TRANSIENT (тот же принцип, что в курсе 4)
    # TODO: 5. len(normalized) < policy.min_value_length -> REASON_TOO_SHORT
    # TODO: 6. fact_type == FACT_NOTE и ни одна из DURABLE_FACT_KEYWORDS не является подстрокой normalized -> REASON_NO_SIGNAL
    # TODO: 7. иначе WorthinessVerdict(True)
    ...


def rejected_result(key: str, reason: str) -> RememberResult:
    # Готово: отказ — это нормальный результат инструмента, а не исключение. Модель читает message и меняет поведение.
    return RememberResult(status=STATUS_REJECTED, key=key, reason=reason, message=REASON_HINTS.get(reason, ""))


# --------------------------------------------------------------------------
# Хранилище с дедупликацией, TTL и квотой
# --------------------------------------------------------------------------


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class MemoryEntry:
    user_id: str
    record: MemoryRecord
    recorded_at: datetime
    expires_at: datetime
    version: int = 1
    session_id: str = ""     # в каком прогоне записано (для аудита и для урока 4.4)

    def is_expired(self, now: datetime) -> bool:
        # Готово: срок истёк в момент expires_at включительно.
        return now >= self.expires_at


class AgentMemoryStore:
    """In-memory хранилище для инструментов памяти. LongTermMemoryStore курса 4 только дописывает версии и не умеет
    ни удалять, ни истекать, ни считать квоту, поэтому для агента нужен слой поверх (в production — БД с теми же правилами)."""

    def __init__(self, policy: MemoryPolicy = DEFAULT_POLICY, *, clock: ClockFn = _utc_now) -> None:
        self._policy = policy
        self._clock = clock
        self._entries: dict[tuple[str, str], MemoryEntry] = {}
        self._forgotten: list[MemoryEntry] = []

    @property
    def policy(self) -> MemoryPolicy:
        return self._policy

    def _live(self, user_id: str) -> list[MemoryEntry]:
        # TODO: записи пользователя user_id, срок которых НЕ истёк на момент self._clock() (entry.is_expired(now))
        #       Метод только читает: ничего не удаляет
        ...

    def _purge_expired(self, user_id: str) -> int:
        # TODO: удалить из self._entries просроченные записи пользователя (чужие не трогать), вернуть сколько удалено
        ...

    def count(self, user_id: str) -> int:
        # TODO: число живых (не просроченных) записей пользователя
        ...

    def write(self, user_id: str, record: MemoryRecord, *, session_id: str = "") -> RememberResult:
        # TODO: user_id пустой после strip() -> ValueError
        # TODO: verdict = assess_worthiness(record, self._policy); не worthy -> rejected_result(record.key, verdict.reason),
        #       хранилище не меняется (в том числе просроченные записи не чистятся)
        # TODO: self._purge_expired(user_id); now = self._clock()
        # TODO: срок: ttl = record.ttl_days, а если None — self._policy.default_ttl_days[record.fact_type];
        #       expires_at = now + timedelta(days=ttl)
        # TODO: current = self._entries.get((user_id, record.key)). Если запись есть:
        #       - normalize_value(current.record.value) == normalize_value(record.value) -> ДУБЛИКАТ: новую запись не создавать,
        #         версию и текст значения не менять; продлить срок: expires_at = max(старый, новый) через
        #         dataclasses.replace; вернуть RememberResult(status=STATUS_DUPLICATE, key=..., version=current.version)
        #       - значение другое -> ОБНОВЛЕНИЕ: новый MemoryEntry(record=record, recorded_at=now, expires_at,
        #         version=current.version + 1, session_id=session_id) на то же место; вернуть
        #         RememberResult(STATUS_UPDATED, key, version=новая, previous_value=прежнее значение).
        #         Обновление квоту НЕ расходует и при полной квоте разрешено
        # TODO: ключа нет и число живых записей пользователя >= self._policy.max_records_per_user ->
        #       rejected_result(record.key, REASON_QUOTA)
        # TODO: иначе записать MemoryEntry(version=1, ...) и вернуть RememberResult(STATUS_STORED, key, version=1)
        ...

    def search(
        self, user_id: str, query: str, *, fact_type: str | None = None, limit: int = 5
    ) -> list[MemoryEntry]:
        # TODO: tokens = normalize_value(query).split(); нет токенов или limit < 1 -> []
        # TODO: кандидаты — только живые записи пользователя; fact_type не None -> только этого типа
        # TODO: haystack = f"{key.replace('_', ' ')} {value}".lower(); score = сколько токенов являются подстрокой
        #       haystack; score == 0 -> запись не подходит
        # TODO: порядок: score по убыванию, затем recorded_at по убыванию (свежее раньше), затем key по алфавиту;
        #       вернуть не больше limit записей. Метод ТОЛЬКО читает: просроченные не возвращает, но и не удаляет
        ...

    def forget(self, user_id: str, key: str) -> bool:
        # TODO: сначала удалить просроченные записи пользователя (self._purge_expired)
        # TODO: записи (user_id, key) нет -> False
        # TODO: иначе убрать её из self._entries, добавить в self._forgotten (мягкое удаление, для журнала), вернуть True
        ...

    def forgotten_log(self, user_id: str) -> tuple[MemoryEntry, ...]:
        # Готово: журнал удалений (мягкое удаление): запись можно восстановить вручную, поэтому forget — reversible_write.
        return tuple(e for e in self._forgotten if e.user_id == user_id)

    def export_facts(self, user_id: str) -> list[Fact]:
        # TODO: живые записи пользователя в порядке key (алфавитно) -> Fact(user_id, fact_key=key, value, recorded_at,
        #       source_session_id=session_id или None, если session_id пустой). Это мост к LongTermMemoryStore курса 4
        ...


# --------------------------------------------------------------------------
# Инструменты для AgentToolRegistry (описания — часть промпта, готово)
# --------------------------------------------------------------------------

REMEMBER_SPEC = ToolSpec(
    name="remember",
    description=(
        "Записать в долгосрочную память устойчивый факт о клиенте: предпочтение, правило связи, атрибут аккаунта. "
        "Вызывайте, когда клиент сам сообщил или подтвердил такой факт. Не вызывайте для благодарностей и реплик вежливости, "
        "сегодняшней даты, статусов заказов и ваших догадок. Один вызов — один факт; тот же key обновляет значение. "
        "Если ответ status=rejected, прочитайте message и не повторяйте тот же вызов."
    ),
    args_model=MemoryRecord,
    result_model=RememberResult,
    side_effect=SIDE_EFFECT_REVERSIBLE_WRITE,
)

RECALL_SPEC = ToolSpec(
    name="recall",
    description=(
        "Найти в долгосрочной памяти факты о текущем клиенте по словам запроса. Вызывайте перед вопросом, "
        "ответ на который клиент мог дать раньше (адрес, предпочтения, правила связи), чтобы не переспрашивать. "
        "Только чтение: ничего не меняет."
    ),
    args_model=RecallArgs,
    result_model=RecallResult,
    side_effect=SIDE_EFFECT_READ,
)

FORGET_SPEC = ToolSpec(
    name="forget",
    description=(
        "Удалить из памяти факт о клиенте по ключу: когда клиент просит забыть его или факт перестал быть верным. "
        "Ключ показывает recall. Удалённая запись остаётся в журнале удалений."
    ),
    args_model=ForgetArgs,
    result_model=ForgetResult,
    side_effect=SIDE_EFFECT_REVERSIBLE_WRITE,
)


def remember_tool(store: AgentMemoryStore, user_id: str, args: MemoryRecord, *, session_id: str = "") -> RememberResult:
    # TODO: вызвать store.write(user_id, args, session_id=session_id) и вернуть его результат
    ...


def recall_tool(store: AgentMemoryStore, user_id: str, args: RecallArgs) -> RecallResult:
    # TODO: entries = store.search(user_id, args.query, fact_type=args.fact_type, limit=args.limit)
    # TODO: каждая запись -> RecalledFact(key, value, fact_type, source, confidence, recorded_at.isoformat(),
    #       expires_at.isoformat())
    # TODO: вернуть RecallResult(count=len(facts), facts=facts); ничего не найдено — count=0 и пустой список, не ошибка
    ...


def forget_tool(store: AgentMemoryStore, user_id: str, args: ForgetArgs) -> ForgetResult:
    # TODO: store.forget(user_id, args.key) -> ForgetResult(status="forgotten" или "not_found", key=args.key)
    ...


def build_memory_tools(
    store: AgentMemoryStore, *, user_id: str, session_id: str = ""
) -> tuple[ExecutableTool, ...]:
    # TODO: user_id пустой после strip() -> ValueError
    # TODO: вернуть кортеж из трёх ExecutableTool В ЭТОМ ПОРЯДКЕ: REMEMBER_SPEC, RECALL_SPEC, FORGET_SPEC.
    #       fn каждого получает УЖЕ проверенные аргументы (args) и вызывает remember_tool / recall_tool / forget_tool
    #       с ЗАМКНУТЫМИ store, user_id (и session_id для remember): модель user_id не передаёт и подменить не может
    ...


def register_memory_tools(
    registry: AgentToolRegistry, store: AgentMemoryStore, *, user_id: str, session_id: str = ""
) -> tuple[str, ...]:
    # Готово: регистрирует три инструмента в реестре урока 2.1 и возвращает их имена.
    tools = build_memory_tools(store, user_id=user_id, session_id=session_id)
    for tool in tools:
        registry.register(tool)
    return tuple(t.spec.name for t in tools)
