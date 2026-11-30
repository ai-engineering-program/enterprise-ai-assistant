from __future__ import annotations

import difflib
import json
import math
import re
from dataclasses import asdict, dataclass, replace
from types import MappingProxyType
from typing import Any, Callable, Collection, Mapping, Protocol, Sequence

from langgraph.types import Command, interrupt

from app.agents.checkpoints import (
    DURABILITY,
    STATUS_INTERRUPTED,
    NotWaitingError,
    RunReport,
    thread_config,
    thread_status,
)
from app.agents.trajectory import (
    KIND_FINAL,
    KIND_MODEL_ERROR,
    KIND_TOOL_CALL,
    KIND_UNKNOWN_TOOL,
    Trajectory,
)
from app.flywheel.llm_labeling import SOURCE_EXPERT, LabelRecord, Provenance
from app.hitl.confidence import LEVEL_HIGH, LEVEL_LOW, LEVEL_MEDIUM, ConfidenceResult

__all__ = [
    "ClockFn",
    "TRIGGER_SENSITIVE_TOPIC",
    "TRIGGER_HIGH_RISK",
    "TRIGGER_USER_REQUEST",
    "TRIGGER_REPEATED_FAILURE",
    "TRIGGER_LOW_CONFIDENCE",
    "TRIGGERS",
    "TRIGGER_LABELS",
    "DEFAULT_SKILL",
    "PRIORITY_URGENT",
    "PRIORITY_HIGH",
    "PRIORITY_NORMAL",
    "PRIORITIES",
    "PRIORITY_BY_TRIGGER",
    "DEFAULT_SLA_BY_PRIORITY",
    "USER_REQUEST_PHRASES",
    "SENSITIVE_TOPICS",
    "DEFAULT_SKILL_BY_TOPIC",
    "DEFAULT_SKILL_BY_INTENT",
    "ACTION_ACCEPTED",
    "ACTION_EDITED",
    "ACTION_REWRITTEN",
    "ACTIONS",
    "TICKET_OPEN",
    "TICKET_CLAIMED",
    "TICKET_RESOLVED",
    "KIND_ESCALATION",
    "KIND_ESCALATION_RESOLUTION",
    "ESCALATION_GUIDELINE",
    "ESCALATION_GUIDELINE_VERSION",
    "UnknownTicketError",
    "TicketStateError",
    "EscalationPolicy",
    "DEFAULT_POLICY",
    "EscalationSignals",
    "EscalationDecision",
    "RoutingTable",
    "DEFAULT_TABLE",
    "Route",
    "Fact",
    "Attempt",
    "HandoffPacket",
    "HumanResolution",
    "EscalationTicket",
    "DeliveryReport",
    "LabelSink",
    "EscalationDesk",
    "ticket_id_for",
    "detect_user_request",
    "detect_topics",
    "count_failures",
    "evaluate_escalation",
    "route_escalation",
    "build_packet",
    "render_packet",
    "waiting_message",
    "classify_resolution",
    "escalation_request",
    "resolution_answer",
    "resolution_to_label",
    "deliver_resolution",
    "make_graph_resumer",
    "make_escalation_gate",
]

# Часы возвращают секунды epoch. В production — time.time, в тестах — управляемая подделка.
ClockFn = Callable[[], float]

# --------------------------------------------------------------------------
# Константы и типы (готово, не менять)
# --------------------------------------------------------------------------

# Триггеры эскалации. Порядок кортежа — порядок срочности: чем левее, тем важнее.
TRIGGER_SENSITIVE_TOPIC = "sensitive_topic"      # юридическая, финансовая, персональная тема
TRIGGER_HIGH_RISK = "high_risk"                  # цена ошибки не позволяет отвечать автоматически
TRIGGER_USER_REQUEST = "user_request"            # клиент прямо просит человека
TRIGGER_REPEATED_FAILURE = "repeated_failure"    # ассистент уже несколько раз не справился
TRIGGER_LOW_CONFIDENCE = "low_confidence"        # уровень уверенности из confidence.py — low
TRIGGERS = (
    TRIGGER_SENSITIVE_TOPIC,
    TRIGGER_HIGH_RISK,
    TRIGGER_USER_REQUEST,
    TRIGGER_REPEATED_FAILURE,
    TRIGGER_LOW_CONFIDENCE,
)
TRIGGER_LABELS: Mapping[str, str] = MappingProxyType(
    {
        TRIGGER_SENSITIVE_TOPIC: "Чувствительная тема",
        TRIGGER_HIGH_RISK: "Высокий риск ошибки",
        TRIGGER_USER_REQUEST: "Клиент просит человека",
        TRIGGER_REPEATED_FAILURE: "Повторная неудача ассистента",
        TRIGGER_LOW_CONFIDENCE: "Низкая уверенность",
    }
)

DEFAULT_SKILL = "general"

# Приоритет: 1 — самый срочный.
PRIORITY_URGENT = 1
PRIORITY_HIGH = 2
PRIORITY_NORMAL = 3
PRIORITIES = (PRIORITY_URGENT, PRIORITY_HIGH, PRIORITY_NORMAL)

# Приоритет, который задаёт каждый триггер. У эскалации с несколькими триггерами берётся самый срочный.
PRIORITY_BY_TRIGGER: Mapping[str, int] = MappingProxyType(
    {
        TRIGGER_SENSITIVE_TOPIC: PRIORITY_URGENT,
        TRIGGER_HIGH_RISK: PRIORITY_URGENT,
        TRIGGER_USER_REQUEST: PRIORITY_HIGH,
        TRIGGER_REPEATED_FAILURE: PRIORITY_HIGH,
        TRIGGER_LOW_CONFIDENCE: PRIORITY_NORMAL,
    }
)

# SLA на первый ответ человека, секунды: 15 минут, 30 минут, 2 часа.
DEFAULT_SLA_BY_PRIORITY: Mapping[int, float] = MappingProxyType(
    {PRIORITY_URGENT: 900.0, PRIORITY_HIGH: 1800.0, PRIORITY_NORMAL: 7200.0}
)

# Фразы-просьбы о человеке (после нормализации: нижний регистр, «ё» -> «е»). Ищутся как подстроки.
USER_REQUEST_PHRASES: tuple[str, ...] = (
    "оператор",
    "живой человек",
    "живого человека",
    "живым человеком",
    "с человеком",
    "позовите",
    "соедините",
    "переключите",
    "менеджер",
    "вы бот",
)

# Чувствительные темы: тема -> ключевые слова. Слово со звёздочкой — префикс токена («претензи*»),
# без звёздочки — токен целиком («суд» не совпадёт с «судя» и «осудить»).
SENSITIVE_TOPICS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "legal": ("суд", "суда", "судом", "иск", "иском", "претензи*", "юрист*", "адвокат*", "судебн*", "роспотребнадзор*"),
        "fraud": ("мошенник*", "мошеннич*", "украл*", "взлом*", "несанкционирован*"),
        "personal_data": ("персональн*", "утечк*"),
    }
)

# Навыки операторов: по теме (приоритетнее) и по намерению клиента.
DEFAULT_SKILL_BY_TOPIC: Mapping[str, str] = MappingProxyType(
    {"legal": "legal", "fraud": "security", "personal_data": "legal"}
)
DEFAULT_SKILL_BY_INTENT: Mapping[str, str] = MappingProxyType(
    {"billing": "billing", "refund": "billing", "tariff": "billing", "contract": "legal", "tech": "tech"}
)

# Что человек сделал с черновиком ассистента.
ACTION_ACCEPTED = "accepted"    # отправил черновик как есть
ACTION_EDITED = "edited"        # поправил: ответ в основном совпадает с черновиком
ACTION_REWRITTEN = "rewritten"  # написал своё: черновик не помог
ACTIONS = (ACTION_ACCEPTED, ACTION_EDITED, ACTION_REWRITTEN)

# Жизненный цикл обращения в очереди операторов.
TICKET_OPEN = "open"
TICKET_CLAIMED = "claimed"
TICKET_RESOLVED = "resolved"

# Типы значений, которые уходят в interrupt() и Command(resume=...). Только простые типы.
KIND_ESCALATION = "escalation"
KIND_ESCALATION_RESOLUTION = "escalation_resolution"

ESCALATION_GUIDELINE = "escalation_resolution"
ESCALATION_GUIDELINE_VERSION = "1"

DEFAULT_MIN_EDIT_RATIO = 0.6


class UnknownTicketError(KeyError):
    """Обращения с таким ticket_id нет в очереди."""


class TicketStateError(ValueError):
    """Действие недопустимо в текущем состоянии обращения (не взято, уже закрыто, чужое)."""


def _norm(text: str) -> str:
    """Готово: нижний регистр, «ё» -> «е», схлопнутые пробелы."""
    return " ".join(text.lower().replace("ё", "е").split())


def _clip(text: str, limit: int) -> str:
    """Готово: обрезка без многоточия (в отличие от clip_text из trajectory.py не зависит от вашего кода)."""
    return text[:limit]


def _keyword_matches(token_set: set[str], keyword: str) -> bool:
    """Готово: слово со звёздочкой — префикс любого токена, без звёздочки — токен целиком."""
    if keyword.endswith("*"):
        prefix = _norm(keyword[:-1])
        return any(token.startswith(prefix) for token in token_set)
    return _norm(keyword) in token_set


def ticket_id_for(thread_id: str, episode: int = 1) -> str:
    """Готово: детерминированный номер обращения. Один поток может эскалировать несколько раз — отсюда episode."""
    if not thread_id.strip():
        raise ValueError("thread_id не может быть пустым")
    if episode < 1:
        raise ValueError("episode должен быть не меньше 1")
    return f"esc-{thread_id}-{episode}"


# --------------------------------------------------------------------------
# Упражнение 1: политика эскалации, маршрутизация, пакет передачи — ВАШЕ ЗАДАНИЕ
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class EscalationPolicy:
    """Правила срабатывания триггеров. Порог уверенности здесь НЕ задаётся: уровень приходит из confidence.py."""

    risk_threshold: float = 0.8
    max_failures: int = 2
    low_levels: tuple[str, ...] = (LEVEL_LOW,)
    request_phrases: tuple[str, ...] = USER_REQUEST_PHRASES
    topics: Mapping[str, tuple[str, ...]] = SENSITIVE_TOPICS

    def __post_init__(self) -> None:
        # TODO: risk_threshold не в (0, 1] -> ValueError; max_failures < 1 -> ValueError
        # TODO: в low_levels есть уровень не из (LEVEL_HIGH, LEVEL_MEDIUM, LEVEL_LOW) -> ValueError
        # TODO: topics сохранить копией в MappingProxyType: {тема: tuple(слова)} (frozen-датакласс: object.__setattr__)
        ...


DEFAULT_POLICY = EscalationPolicy()


@dataclass(frozen=True)
class EscalationSignals:
    """Всё, что политика знает о текущем обращении. Собирается вызывающим кодом из 6.1, 6.2 и траектории."""

    message: str = ""                                 # последнее сообщение клиента
    confidence: ConfidenceResult | None = None        # результат confidence.py; None — оценки нет
    risk: float = 0.0                                 # риск ошибки, 0..1
    failures: int = 0                                 # сколько раз ассистент уже не справился (count_failures + прошлые ходы)

    def __post_init__(self) -> None:
        # Готово.
        if not 0.0 <= self.risk <= 1.0:
            raise ValueError("risk должен быть в диапазоне [0, 1]")
        if self.failures < 0:
            raise ValueError("failures не может быть отрицательным")


@dataclass(frozen=True)
class EscalationDecision:
    escalate: bool
    triggers: tuple[str, ...] = ()    # в порядке TRIGGERS
    topics: tuple[str, ...] = ()      # найденные чувствительные темы

    @property
    def primary(self) -> str:
        return self.triggers[0] if self.triggers else ""

    @property
    def reasons(self) -> tuple[str, ...]:
        return tuple(TRIGGER_LABELS[t] for t in self.triggers)

    def to_dict(self) -> dict[str, Any]:
        return {
            "escalate": self.escalate,
            "triggers": list(self.triggers),
            "topics": list(self.topics),
            "primary": self.primary,
        }


@dataclass(frozen=True)
class RoutingTable:
    skill_by_topic: Mapping[str, str] = DEFAULT_SKILL_BY_TOPIC
    skill_by_intent: Mapping[str, str] = DEFAULT_SKILL_BY_INTENT
    sla_by_priority: Mapping[int, float] = DEFAULT_SLA_BY_PRIORITY
    default_skill: str = DEFAULT_SKILL
    vip_bump: bool = True                     # клиент VIP: приоритет на ступень выше

    def __post_init__(self) -> None:
        # TODO: default_skill пуст после strip -> ValueError
        # TODO: ключи sla_by_priority не равны ровно множеству PRIORITIES -> ValueError
        # TODO: какой-либо SLA не > 0 -> ValueError; SLA уменьшается с ростом номера приоритета
        #       (порядок PRIORITIES: P1 <= P2 <= P3) -> ValueError
        # TODO: все три словаря сохранить копиями в MappingProxyType (object.__setattr__)
        ...


DEFAULT_TABLE = RoutingTable()


@dataclass(frozen=True)
class Route:
    queue: str          # имя очереди: "escalation.<skill>"
    skill: str
    priority: int
    sla_seconds: float
    reason: str         # главный триггер


def detect_user_request(message: str, phrases: Sequence[str] = USER_REQUEST_PHRASES) -> bool:
    # TODO: сравнивать после _norm и у сообщения, и у фраз; True, если какая-то фраза — подстрока сообщения
    # TODO: пустая (после нормализации) фраза не считается совпадением
    ...


def detect_topics(message: str, topics: Mapping[str, Sequence[str]] = SENSITIVE_TOPICS) -> tuple[str, ...]:
    # TODO: токены = set(re.findall(r"\w+", _norm(message)))
    # TODO: тема найдена, если совпало хотя бы одно её слово (_keyword_matches); порядок тем — как в topics
    ...


def count_failures(trajectory: Trajectory) -> int:
    # TODO: число шагов entries, которые провалились: kind в (KIND_MODEL_ERROR, KIND_UNKNOWN_TOOL) или is_error.
    #       Каждый шаг считается один раз. Trajectory.summary() НЕ использовать: оно из курса 7 и может быть не готово.
    ...


def evaluate_escalation(
    signals: EscalationSignals, policy: EscalationPolicy = DEFAULT_POLICY
) -> EscalationDecision:
    # TODO: topics = detect_topics(signals.message, policy.topics)
    # TODO: сработавшие триггеры:
    #       TRIGGER_SENSITIVE_TOPIC — найдена хотя бы одна тема;
    #       TRIGGER_HIGH_RISK — risk >= policy.risk_threshold (граница включена);
    #       TRIGGER_USER_REQUEST — detect_user_request(message, policy.request_phrases);
    #       TRIGGER_REPEATED_FAILURE — failures >= policy.max_failures;
    #       TRIGGER_LOW_CONFIDENCE — confidence не None и confidence.level in policy.low_levels
    #       (оценки нет — это НЕ триггер: за недоступные сигналы отвечает confidence.py).
    # TODO: triggers — кортеж сработавших в порядке TRIGGERS; escalate = bool(triggers)
    # TODO: вернуть EscalationDecision(escalate, triggers, topics) — topics возвращать и без эскалации
    ...


def route_escalation(
    decision: EscalationDecision,
    *,
    intent: str = "",
    vip: bool = False,
    table: RoutingTable = DEFAULT_TABLE,
) -> Route:
    # TODO: decision.escalate == False -> ValueError
    # TODO: навык: первая тема из decision.topics, которая есть в table.skill_by_topic; иначе
    #       table.skill_by_intent[intent], если намерение известно; иначе table.default_skill
    # TODO: приоритет = минимум PRIORITY_BY_TRIGGER по decision.triggers (1 — самый срочный)
    # TODO: vip и table.vip_bump -> приоритет на ступень выше (число меньше), но не ниже PRIORITY_URGENT
    # TODO: Route(f"escalation.{skill}", skill, priority, table.sla_by_priority[priority], decision.primary)
    ...


@dataclass(frozen=True)
class Fact:
    source: str     # инструмент, который вернул данные
    text: str
    step: int


@dataclass(frozen=True)
class Attempt:
    step: int
    action: str     # что пробовал ассистент: "orders__get({...})"
    ok: bool
    note: str = ""


@dataclass(frozen=True)
class HandoffPacket:
    ticket_id: str
    thread_id: str
    created_at: float
    deadline: float
    summary: str
    customer_message: str
    facts: tuple[Fact, ...]
    attempts: tuple[Attempt, ...]
    draft: str
    draft_complete: bool
    confidence: float | None
    confidence_level: str
    triggers: tuple[str, ...]
    topics: tuple[str, ...]
    skill: str
    queue: str
    priority: int
    sla_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_packet(
    trajectory: Trajectory,
    decision: EscalationDecision,
    route: Route,
    *,
    ticket_id: str,
    now: float,
    thread_id: str = "",
    draft: str = "",
    confidence: ConfidenceResult | None = None,
    redact: Callable[[str], str] | None = None,
    max_facts: int = 5,
    max_attempts: int = 8,
    note_chars: int = 160,
) -> HandoffPacket:
    # TODO: decision.escalate == False, ticket_id пуст после strip, max_facts / max_attempts / note_chars < 0 -> ValueError
    # TODO: redact (если не задан — тождественная функция) применить КО ВСЕМУ тексту пакета: сообщению клиента,
    #       фактам, заметкам попыток, черновику
    # TODO: customer_message = redact(trajectory.task.strip())
    # TODO: facts — шаги KIND_TOOL_CALL без is_error с непустым (после strip) observation; повтор пары
    #       (инструмент, текст) пропустить; оставить ПОСЛЕДНИЕ max_facts (max_facts == 0 -> пусто);
    #       Fact(tool_name, redact(text), step)
    # TODO: attempts — все шаги, кроме KIND_FINAL, по порядку; оставить ПОСЛЕДНИЕ max_attempts (0 -> пусто);
    #       action: для KIND_MODEL_ERROR — "model_call", иначе
    #       f"{tool_name}({json.dumps(dict(arguments), ensure_ascii=False, sort_keys=True)})";
    #       ok = (kind == KIND_TOOL_CALL and not is_error);
    #       note = redact(_clip(step.error or step.observation, note_chars))
    # TODO: черновик: непустой (после strip) аргумент draft -> он, draft_complete=True; иначе answer последнего шага
    #       KIND_FINAL с непустым ответом, draft_complete = not step.truncated; иначе "" и draft_complete=False.
    #       Текст черновика пропустить через redact
    # TODO: summary = f"{TRIGGER_LABELS[decision.primary]}. Запрос клиента: {_clip(customer_message, 120)}"
    # TODO: created_at = now, deadline = now + route.sla_seconds; skill/queue/priority/sla_seconds — из route;
    #       triggers/topics — из decision; confidence/confidence_level — из ConfidenceResult (None и "" без него)
    ...


def render_packet(packet: HandoffPacket) -> str:
    """Готово: карточка для оператора. Порядок разделов фиксирован: сначала суть, в конце — черновик."""
    lines = [
        f"Обращение {packet.ticket_id} · очередь {packet.queue} · приоритет P{packet.priority}",
        f"Суть: {packet.summary}",
        "Причины: " + ", ".join(TRIGGER_LABELS[t] for t in packet.triggers),
        "Сообщение клиента: " + packet.customer_message,
        "Найдено:",
    ]
    lines += [f"  - [{f.source}] {f.text}" for f in packet.facts] or ["  - ничего"]
    lines.append("Что пробовал ассистент:")
    lines += [f"  - {'ok' if a.ok else 'сбой'} {a.action} {a.note}".rstrip() for a in packet.attempts] or ["  - ничего"]
    if packet.draft:
        suffix = "" if packet.draft_complete else " (черновик обрезан)"
        lines.append(f"Черновик ответа{suffix}: {packet.draft}")
    else:
        lines.append("Черновика нет")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Упражнение 2: очередь операторов, ожидание, возврат решения — ВАШЕ ЗАДАНИЕ
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class HumanResolution:
    ticket_id: str
    operator_id: str
    answer: str
    note: str = ""

    def __post_init__(self) -> None:
        # Готово.
        if not self.ticket_id.strip() or not self.operator_id.strip() or not self.answer.strip():
            raise ValueError("ticket_id, operator_id и answer не могут быть пустыми")


@dataclass(frozen=True)
class EscalationTicket:
    ticket_id: str
    packet: HandoffPacket
    status: str
    created_at: float
    deadline: float
    operator_id: str = ""
    claimed_at: float | None = None
    resolved_at: float | None = None
    resolution: HumanResolution | None = None
    delivered: bool = False     # решение возвращено в граф
    labeled: bool = False       # решение записано как размеченный пример

    @property
    def skill(self) -> str:
        return self.packet.skill

    @property
    def priority(self) -> int:
        return self.packet.priority

    @property
    def sla_met(self) -> bool | None:
        if self.resolved_at is None:
            return None
        return self.resolved_at <= self.deadline


@dataclass(frozen=True)
class DeliveryReport:
    ticket_id: str
    delivered: bool
    labeled: bool
    error: str = ""


class LabelSink(Protocol):
    """Куда складывать размеченные примеры. LabelStore из llm_labeling.py подходит."""

    def add(self, record: LabelRecord, *, replace: bool = False) -> None: ...


class EscalationDesk:
    """Очередь обращений к операторам: идемпотентное открытие, выдача по навыку и приоритету, закрытие."""

    def __init__(self, clock: ClockFn) -> None:
        # Готово.
        self._clock = clock
        self._tickets: dict[str, EscalationTicket] = {}

    def open(self, packet: HandoffPacket) -> EscalationTicket:
        # Узел графа с interrupt() после resume выполняется с начала, так что open() вызывается повторно.
        # TODO: обращение с таким packet.ticket_id уже есть (в ЛЮБОМ статусе) -> вернуть существующее, ничего не менять
        # TODO: иначе создать EscalationTicket(ticket_id, packet, TICKET_OPEN, packet.created_at, packet.deadline),
        #       сохранить в self._tickets и вернуть
        ...

    def get(self, ticket_id: str) -> EscalationTicket | None:
        # Готово.
        return self._tickets.get(ticket_id)

    def tickets(self, status: str | None = None) -> list[EscalationTicket]:
        # Готово: в порядке создания; status задан — только этого статуса.
        return [t for t in self._tickets.values() if status is None or t.status == status]

    def claim(self, operator_id: str, skills: Collection[str]) -> EscalationTicket | None:
        # TODO: operator_id пуст после strip -> ValueError
        # TODO: кандидаты — обращения в статусе TICKET_OPEN, у которых навык в skills ИЛИ навык == DEFAULT_SKILL
        #       («general» берёт любой оператор); кандидатов нет -> None
        # TODO: выбрать минимум по (priority, deadline, ticket_id): срочнее — раньше, при равенстве — ближний дедлайн
        # TODO: заменить обращение (dataclasses.replace): status=TICKET_CLAIMED, operator_id, claimed_at=self._clock()
        ...

    def resolve(self, resolution: HumanResolution) -> EscalationTicket:
        # TODO: обращения нет -> UnknownTicketError(ticket_id)
        # TODO: статус не TICKET_CLAIMED (не взято или уже закрыто) -> TicketStateError
        # TODO: resolution.operator_id != ticket.operator_id (взял другой оператор) -> TicketStateError
        # TODO: заменить: status=TICKET_RESOLVED, resolved_at=self._clock(), resolution=resolution; вернуть новое
        ...

    def overdue(self, now: float | None = None) -> list[EscalationTicket]:
        # TODO: now не задан -> self._clock()
        # TODO: незакрытые (статус != TICKET_RESOLVED) обращения с deadline < now (строго), по (deadline, ticket_id)
        ...

    def mark_delivered(self, ticket_id: str) -> EscalationTicket:
        # TODO: _require_resolved(ticket_id); заменить delivered=True; сохранить и вернуть
        ...

    def mark_labeled(self, ticket_id: str) -> EscalationTicket:
        # TODO: то же для labeled=True
        ...

    def _require(self, ticket_id: str) -> EscalationTicket:
        # Готово.
        ticket = self._tickets.get(ticket_id)
        if ticket is None:
            raise UnknownTicketError(ticket_id)
        return ticket

    def _require_resolved(self, ticket_id: str) -> EscalationTicket:
        # Готово.
        ticket = self._require(ticket_id)
        if ticket.status != TICKET_RESOLVED:
            raise TicketStateError(f"обращение {ticket_id} ещё не закрыто")
        return ticket


def waiting_message(ticket: EscalationTicket, now: float) -> str:
    # Текст для клиента, пока он ждёт. Не обещайте того, чего не контролируете.
    # TODO: статус TICKET_RESOLVED -> ValueError
    # TODO: now > ticket.deadline (строго) -> извинение БЕЗ нового срока: текст содержит номер обращения
    #       (f"№ {ticket_id}"), слово «прощения» и фразу «Повторять вопрос не нужно»; цифр минут и слова «мин» нет
    # TODO: иначе minutes = max(1, math.ceil((deadline - now) / 60)); текст из двух частей:
    #       1) TICKET_CLAIMED: «Специалист взял обращение № <id> в работу и видит ваш вопрос и данные по нему.»
    #          иначе: «Обращение № <id> передано специалисту: он увидит ваш вопрос и данные по нему.»
    #       2) « Повторять ничего не нужно. Ответим в течение <minutes> мин.»
    ...


def classify_resolution(draft: str, answer: str, *, edited_min_ratio: float = DEFAULT_MIN_EDIT_RATIO) -> str:
    # TODO: edited_min_ratio не в (0, 1] -> ValueError
    # TODO: сравнивать тексты с нормализацией пробелов (" ".join(text.split()))
    # TODO: черновик непуст и совпал с ответом -> ACTION_ACCEPTED; черновик пуст -> ACTION_REWRITTEN
    # TODO: иначе difflib.SequenceMatcher(None, draft, answer).ratio() >= edited_min_ratio -> ACTION_EDITED, иначе ACTION_REWRITTEN
    ...


def escalation_request(ticket: EscalationTicket) -> dict[str, Any]:
    """Готово: значение для interrupt(). Только простые типы — оно сохраняется в checkpoint."""
    packet = ticket.packet
    return {
        "kind": KIND_ESCALATION,
        "ticket_id": ticket.ticket_id,
        "thread_id": packet.thread_id,
        "skill": packet.skill,
        "queue": packet.queue,
        "priority": packet.priority,
        "deadline": packet.deadline,
        "summary": packet.summary,
    }


def resolution_answer(ticket: EscalationTicket) -> dict[str, Any]:
    """Готово: значение для Command(resume=...). Закрытое обращение обязательно."""
    resolution = ticket.resolution
    if ticket.status != TICKET_RESOLVED or resolution is None:
        raise TicketStateError(f"обращение {ticket.ticket_id} ещё не закрыто")
    return {
        "kind": KIND_ESCALATION_RESOLUTION,
        "ticket_id": ticket.ticket_id,
        "operator": resolution.operator_id,
        "answer": resolution.answer,
        "action": classify_resolution(ticket.packet.draft, resolution.answer),
        "note": resolution.note,
    }


def resolution_to_label(ticket: EscalationTicket) -> LabelRecord:
    # TODO: обращение не закрыто (статус != TICKET_RESOLVED или нет resolution) -> TicketStateError
    # TODO: action = classify_resolution(черновик пакета, ответ оператора)
    # TODO: Provenance(source=SOURCE_EXPERT, guideline=ESCALATION_GUIDELINE, guideline_version=ESCALATION_GUIDELINE_VERSION,
    #       annotator=operator_id, created_at=float(ticket.resolved_at or 0.0))
    # TODO: LabelRecord(f"escalation:{ticket_id}", action, SOURCE_EXPERT, 1.0, provenance)
    ...


def deliver_resolution(
    desk: EscalationDesk,
    ticket_id: str,
    resume: Callable[[str, Mapping[str, Any]], Any],
    labels: LabelSink | None = None,
) -> DeliveryReport:
    # Вызов можно повторять: уже выполненные части не выполняются снова.
    # TODO: обращения нет -> UnknownTicketError; не закрыто -> TicketStateError (это даёт resolution_answer)
    # TODO: answer = resolution_answer(ticket); errors = []
    # TODO: возврат в граф: если ticket.delivered ещё False — resume(ticket.packet.thread_id, answer);
    #       успех -> desk.mark_delivered; исключение Exception -> errors.append(f"{ТипИсключения}: {текст}"), delivered=False.
    #       Уже доставленное повторно НЕ доставлять (delivered=True в отчёте)
    # TODO: разметка выполняется НЕЗАВИСИМО от успеха доставки (работа оператора не должна пропасть):
    #       labels задан и ticket.labeled == False -> labels.add(resolution_to_label(ticket), replace=True);
    #       успех -> desk.mark_labeled; Exception -> в errors. Сбой разметки не отменяет доставку
    # TODO: DeliveryReport(ticket_id, delivered, labeled, "; ".join(errors))
    ...


def make_graph_resumer(
    graph: Any, *, recursion_limit: int | None = None
) -> Callable[[str, Mapping[str, Any]], RunReport]:
    # Нужна готовая app/agents/checkpoints.py (урок 3.3 курса 7): thread_status, thread_config, DURABILITY.
    # TODO: вернуть функцию resume(thread_id, answer):
    #       status = thread_status(graph, thread_id)
    #       нужная пауза — status.status == STATUS_INTERRUPTED и среди status.interrupts есть Mapping с
    #       kind == KIND_ESCALATION и ticket_id == answer.get("ticket_id") (другая пауза, например подтверждение
    #       инструмента, НЕ подходит); иначе NotWaitingError
    # TODO: graph.invoke(Command(resume=dict(answer)), thread_config(thread_id, recursion_limit=recursion_limit), durability=DURABILITY)
    # TODO: вернуть RunReport(thread_id, thread_status(graph, thread_id), invoked=True, resumed=True)
    ...


def make_escalation_gate(
    desk: EscalationDesk,
    build: Callable[[Mapping[str, Any]], HandoffPacket],
    *,
    ask: Callable[[Any], Any] = interrupt,
) -> Callable[[Mapping[str, Any]], dict[str, Any]]:
    # TODO: вернуть функцию-узел gate(state):
    #       ticket = desk.open(build(state))  — до ask() только идемпотентные действия: узел перезапустится после resume
    #       answer = ask(escalation_request(ticket))
    # TODO: answer не Mapping, answer["kind"] != KIND_ESCALATION_RESOLUTION или ticket_id не совпал с ticket.ticket_id
    #       -> ValueError (чужой или устаревший ответ нельзя принимать за решение)
    # TODO: вернуть {"human_answer": str(answer.get("answer", "")), "escalation_ticket": ticket.ticket_id}
    ...
