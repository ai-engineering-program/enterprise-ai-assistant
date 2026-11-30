from __future__ import annotations

import operator
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Annotated, Any, Callable, Iterable, Mapping, Protocol, Sequence, TypedDict

from app.agents.loop import (
    ROLE_ASSISTANT,
    ROLE_SYSTEM,
    ROLE_USER,
    AgentModel,
    AgentResult,
    Message,
    ModelTurn,
)
from app.context.episodic_memory import OUTCOME_ESCALATED, OUTCOME_RESOLVED, OUTCOME_UNRESOLVED
from app.context.long_term_memory import ClockFn

__all__ = [
    "SOURCE_USER_CONFIRMED",
    "SOURCE_SYSTEM_OF_RECORD",
    "SOURCE_TOOL_RESULT",
    "SOURCE_MEMORY",
    "SOURCE_MODEL_INFERENCE",
    "SOURCES",
    "PERSISTABLE_SOURCES",
    "PINNED_HEADER",
    "EPISODES_HEADER",
    "DEFAULT_MAX_LOADED_FACTS",
    "PinnedFact",
    "confirm_fact",
    "pin_fact",
    "merge_pinned",
    "merge_notes",
    "render_pinned_facts",
    "is_pinned_message",
    "inject_pinned",
    "AgentState",
    "AgentGraphState",
    "PinnedContextModel",
    "LoadedMemory",
    "SaveReport",
    "AgentMemoryAdapter",
]

# Откуда взялся закреплённый факт. Источник и момент подтверждения лежат в самом факте:
# урок 4.4 (memory_guard.py) строит на них доверие и запрет переопределения.
SOURCE_USER_CONFIRMED = "user_confirmed"        # пользователь явно подтвердил в диалоге
SOURCE_SYSTEM_OF_RECORD = "system_of_record"    # данные системы-источника истины (CRM, биллинг)
SOURCE_TOOL_RESULT = "tool_result"              # результат инструмента в этом прогоне
SOURCE_MEMORY = "long_term_memory"              # загружено из долгосрочной памяти (курс 4)
SOURCE_MODEL_INFERENCE = "model_inference"      # вывод самой модели, никем не подтверждённый
SOURCES = (
    SOURCE_USER_CONFIRMED,
    SOURCE_SYSTEM_OF_RECORD,
    SOURCE_TOOL_RESULT,
    SOURCE_MEMORY,
    SOURCE_MODEL_INFERENCE,
)

# В долгосрочную память по окончании прогона уходят только факты, которые подтвердил пользователь.
# Данные систем-источников истины дублировать нельзя, а вывод модели и загруженное из памяти пишется не заново.
PERSISTABLE_SOURCES = (SOURCE_USER_CONFIRMED,)

PINNED_HEADER = "Закреплённые факты прогона (не переспрашивать, не противоречить без нового подтверждения):"
EPISODES_HEADER = "Прошлые обращения клиента (справочно):"

# Сколько фактов из долгосрочной памяти загружать в состояние прогона (самые свежие).
DEFAULT_MAX_LOADED_FACTS = 10


# --------------------------------------------------------------------------
# Закреплённый факт
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class PinnedFact:
    """Подтверждённый факт прогона. Живёт в состоянии и попадает в контекст на КАЖДОМ шаге."""

    key: str                      # например "delivery_address"
    value: str
    source: str                   # одно из SOURCES
    confirmed_at: datetime        # момент подтверждения, обязательно с часовым поясом
    step: int = 0                 # на каком шаге прогона закреплён (0 — загружен до начала)

    def __post_init__(self) -> None:
        # TODO: key и value после strip() не пустые -> иначе ValueError
        # TODO: source должен входить в SOURCES -> иначе ValueError
        # TODO: confirmed_at.tzinfo is None (наивное время) -> ValueError: сравнивать моменты без пояса нельзя
        # TODO: step < 0 -> ValueError
        ...

    def to_dict(self) -> dict[str, Any]:
        # Готово: для JSON, логов и хранения вне памяти процесса.
        return {
            "key": self.key,
            "value": self.value,
            "source": self.source,
            "confirmed_at": self.confirmed_at.isoformat(),
            "step": self.step,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> PinnedFact:
        # Готово: обратная операция к to_dict (валидация — в __post_init__).
        return cls(
            key=raw["key"],
            value=raw["value"],
            source=raw["source"],
            confirmed_at=datetime.fromisoformat(raw["confirmed_at"]),
            step=int(raw.get("step", 0)),
        )


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def confirm_fact(
    key: str,
    value: str,
    *,
    source: str = SOURCE_USER_CONFIRMED,
    step: int = 0,
    clock: ClockFn = _utc_now,
) -> PinnedFact:
    # Готово: создать факт «подтверждён сейчас» по инъецированным часам.
    return PinnedFact(key=key, value=value, source=source, confirmed_at=clock(), step=step)


def pin_fact(facts: Sequence[PinnedFact], new: PinnedFact) -> tuple[PinnedFact, ...]:
    # Чистая функция: возвращает НОВЫЙ кортеж, входную последовательность не меняет.
    # TODO: факта с таким key нет -> новый факт в конец
    # TODO: ключ уже есть: new.confirmed_at >= у существующего -> заменить НА ТОМ ЖЕ месте
    #       (при равных моментах побеждает новый); new старше существующего -> оставить существующий
    # TODO: порядок остальных фактов не меняется
    ...


def merge_pinned(
    left: Iterable[PinnedFact] | None,
    right: PinnedFact | Iterable[PinnedFact] | None,
) -> tuple[PinnedFact, ...]:
    # Reducer для поля состояния графа LangGraph: Annotated[tuple[PinnedFact, ...], merge_pinned].
    # TODO: left None -> пустой кортеж; right None -> ничего не добавлять; right может быть одним PinnedFact
    # TODO: свернуть right в left через pin_fact, по одному факту, в порядке right
    ...


def merge_notes(left: Mapping[str, str] | None, right: Mapping[str, str] | None) -> dict[str, str]:
    # Готово: reducer для рабочих полей — ключи из right перезаписывают left, остальное сохраняется.
    merged = dict(left or {})
    merged.update(right or {})
    return merged


# --------------------------------------------------------------------------
# Рендер в контекст
# --------------------------------------------------------------------------


def render_pinned_facts(facts: Sequence[PinnedFact]) -> str:
    # Этот текст использует урок 4.2 (компакция): закреплённые факты должны переживать любую компакцию истории.
    # TODO: пустая последовательность -> "" (пустую строку, а не заголовок без фактов)
    # TODO: иначе первая строка — PINNED_HEADER, затем по строке на факт в порядке следования, строки через "\n":
    #   "- {key}: {value} [источник: {source}; подтверждено: {YYYY-MM-DD HH:MM} UTC; шаг {step}]"
    #   время перед выводом привести к UTC (astimezone(timezone.utc)), формат "%Y-%m-%d %H:%M"
    ...


def is_pinned_message(message: Message) -> bool:
    # Готово: сообщение — блок закреплённых фактов (его нельзя удалять и пересказывать при компакции).
    return message.role == ROLE_SYSTEM and message.content.startswith(PINNED_HEADER)


def inject_pinned(
    messages: Sequence[Message],
    facts: Sequence[PinnedFact],
    *,
    prefix: Sequence[Message] = (),
) -> tuple[Message, ...]:
    # Строит «вид для модели»: история прогона + закреплённые факты. Саму историю не меняет.
    # TODO: убрать из messages прежние блоки закреплённых фактов (is_pinned_message) — вызов идемпотентен
    # TODO: порядок результата: ведущие system-сообщения исходной истории, затем блок
    #       Message(ROLE_SYSTEM, render_pinned_facts(facts)) (если фактов нет — блока нет), затем prefix, затем остальное
    # TODO: вернуть tuple; входные последовательности не изменять
    ...


# --------------------------------------------------------------------------
# Состояние прогона: два способа использования
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class AgentState:
    """Рабочее состояние прогона для цикла из loop.py. История сообщений в него НЕ входит: ею владеет цикл."""

    run_id: str
    user_id: str
    session_id: str
    pinned: tuple[PinnedFact, ...] = ()
    notes: Mapping[str, str] = field(default_factory=dict)   # рабочие поля: найденный order_id, номер тикета

    def pin(self, fact: PinnedFact) -> AgentState:
        # TODO: вернуть НОВОЕ состояние с фактом, закреплённым через pin_fact (replace(self, ...)); self не менять
        ...

    def with_note(self, key: str, value: str) -> AgentState:
        # TODO: key после strip() пустой -> ValueError
        # TODO: вернуть новое состояние, где notes — копия с добавленным ключом (исходный словарь не менять)
        ...


class AgentGraphState(TypedDict, total=False):
    """То же состояние как state графа LangGraph. Готово: поля и reducers объявлены, модулей графа не требуется."""

    messages: Annotated[list[Message], operator.add]       # история: узлы только дописывают
    pinned: Annotated[tuple[PinnedFact, ...], merge_pinned]  # закреплённые факты: свёртка с учётом времени подтверждения
    notes: Annotated[dict[str, str], merge_notes]
    user_id: str
    session_id: str


class PinnedContextModel:
    """Обёртка над AgentModel: перед каждым шагом добавляет в вид модели закреплённые факты. loop.py менять не нужно."""

    def __init__(
        self,
        inner: AgentModel,
        state_fn: Callable[[], AgentState],
        *,
        prefix: Sequence[Message] = (),
    ) -> None:
        self._inner = inner
        self._state_fn = state_fn
        self._prefix = tuple(prefix)

    def decide(self, messages: Sequence[Message]) -> ModelTurn:
        # TODO: state = self._state_fn() — читать состояние на КАЖДОМ шаге, не кэшировать в конструкторе
        # TODO: view = inject_pinned(messages, state.pinned, prefix=self._prefix)
        # TODO: вернуть self._inner.decide(view)
        ...


# --------------------------------------------------------------------------
# Адаптер к памяти курса 4: загрузка в начале прогона, сохранение в конце
# --------------------------------------------------------------------------
# Protocol'ы совпадают по сигнатурам с SessionMemory, LongTermMemoryStore и EpisodicMemoryStore из app/context/.


class SessionStore(Protocol):
    def get_history(self, session_id: str, max_tokens: int | None = None, max_turns: int | None = None) -> list[Any]: ...
    def append_turn(self, session_id: str, role: str, content: str) -> None: ...


class FactStore(Protocol):
    def get_facts(self, user_id: str, fact_key: str | None = None) -> dict[str, Any]: ...
    def remember_fact(self, user_id: str, fact_key: str, value: str, session_id: str | None = None) -> Any: ...


class EpisodeStore(Protocol):
    def retrieve_relevant_episodes(self, user_id: str, query_topic: str | None = None, top_k: int = 3) -> list[Any]: ...
    def record_episode(
        self,
        user_id: str,
        summary: str,
        outcome: str,
        topic: str | None = None,
        ticket_id: str | None = None,
    ) -> Any: ...


@dataclass(frozen=True)
class LoadedMemory:
    state: AgentState
    history: tuple[Message, ...] = ()     # недавние реплики сессии (SessionMemory)
    episodes: tuple[str, ...] = ()        # краткие строки о прошлых обращениях (EpisodicMemoryStore)

    def context_prefix(self) -> tuple[Message, ...]:
        # Готово: что вставить в вид модели перед историей прогона (параметр prefix у inject_pinned / PinnedContextModel).
        blocks: list[Message] = []
        if self.episodes:
            blocks.append(Message(ROLE_SYSTEM, "\n".join([EPISODES_HEADER, *(f"- {e}" for e in self.episodes)])))
        return tuple(blocks) + self.history


@dataclass(frozen=True)
class SaveReport:
    session_turns: int                    # сколько реплик дописано в SessionMemory
    facts_saved: tuple[str, ...]          # ключи фактов, записанных в долгосрочную память
    facts_skipped: tuple[str, ...]        # ключи подходящих фактов, которые не пришлось писать (значение не изменилось)
    episode_recorded: bool


class AgentMemoryAdapter:
    """Мост между состоянием прогона и системами памяти курса 4. Любой из трёх хранилищ можно не передавать."""

    def __init__(
        self,
        *,
        session: SessionStore | None = None,
        long_term: FactStore | None = None,
        episodic: EpisodeStore | None = None,
        max_loaded_facts: int = DEFAULT_MAX_LOADED_FACTS,
        history_max_tokens: int = 800,
        history_max_turns: int = 6,
        max_episodes: int = 3,
    ) -> None:
        self._session = session
        self._long_term = long_term
        self._episodic = episodic
        self._max_loaded_facts = max_loaded_facts
        self._history_max_tokens = history_max_tokens
        self._history_max_turns = history_max_turns
        self._max_episodes = max_episodes

    def load(self, *, run_id: str, user_id: str, session_id: str, topic: str | None = None) -> LoadedMemory:
        # Вызывается ОДИН раз, до первого шага прогона.
        # TODO: история: session.get_history(session_id, max_tokens=..., max_turns=...) -> tuple[Message(turn.role, turn.content)]
        # TODO: факты: long_term.get_facts(user_id) -> dict ключ -> Fact(value, recorded_at). Взять self._max_loaded_facts
        #       самых свежих (по recorded_at, при равенстве — по ключу), превратить в PinnedFact(source=SOURCE_MEMORY,
        #       confirmed_at=recorded_at, step=0). Наивное recorded_at считать UTC (replace(tzinfo=timezone.utc))
        #       Итоговый порядок закреплённых фактов — по ключу (алфавитно)
        # TODO: эпизоды: episodic.retrieve_relevant_episodes(user_id, topic, top_k=self._max_episodes) ->
        #       строки f"{ep.occurred_at:%Y-%m-%d} [{ep.outcome}] {ep.summary}"
        # TODO: хранилище не задано (None) -> соответствующая часть пустая, без ошибки
        # TODO: AgentState(run_id, user_id, session_id, pinned=...) и LoadedMemory(state, history, episodes)
        ...

    def save(
        self,
        state: AgentState,
        result: AgentResult,
        *,
        task: str,
        topic: str | None = None,
        ticket_id: str | None = None,
        escalated: bool = False,
    ) -> SaveReport:
        # Вызывается ОДИН раз, после завершения прогона (в любом исходе).
        # TODO: сессия: append_turn(session_id, ROLE_USER, task); если result.answer не None — ещё append_turn(ROLE_ASSISTANT, answer)
        # TODO: долгосрочная память: для каждого факта из state.pinned с source из PERSISTABLE_SOURCES:
        #       текущее значение = long_term.get_facts(user_id).get(key); совпадает по value -> в facts_skipped (не писать);
        #       иначе remember_fact(user_id, key, value, session_id=state.session_id) -> в facts_saved
        # TODO: эпизод: record_episode(user_id, summary, outcome, topic=topic, ticket_id=ticket_id), где
        #       summary = f"Задача: {task[:120]}. Итог: {text[:200]}", text = result.answer, а если его нет — result.error,
        #       а если и его нет — result.stop_reason.value
        #       outcome = OUTCOME_ESCALATED при escalated=True, иначе OUTCOME_RESOLVED при result.ok, иначе OUTCOME_UNRESOLVED
        # TODO: отсутствующее хранилище пропускать; вернуть SaveReport
        ...
