from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Callable, Protocol

from app.agents.multi.messages import MAX_HANDOFF_DEPTH, HandoffDepthError, TaskMessage
from app.routing.budget import BLOCK, BudgetStatus

__all__ = [
    "DIM_TOKENS",
    "DIM_LLM_CALLS",
    "DIM_TOOL_CALLS",
    "DIM_COST_RUB",
    "DIM_SECONDS",
    "DIMENSIONS",
    "POOLED_DIMENSIONS",
    "DEFAULT_MAX_DEPTH",
    "DEFAULT_MAX_SUBAGENTS",
    "DEFAULT_MAX_CHILDREN",
    "DEFAULT_WINDOW_S",
    "DEFAULT_RESERVE_FRACTION",
    "DEFAULT_HEADROOM",
    "DEFAULT_TOKENS_PER_CALL",
    "DEFAULT_TOOL_CALLS_PER_LLM_CALL",
    "ClockFn",
    "TeamBudgetError",
    "UnknownTaskError",
    "DuplicateTaskError",
    "ClosedTaskError",
    "InsufficientBudgetError",
    "SubagentLimitError",
    "TeamNotAdmittedError",
    "Share",
    "Usage",
    "TeamLimits",
    "BudgetNode",
    "ChargeVerdict",
    "TeamLedger",
    "TeamEstimate",
    "TeamBudget",
    "fair_shares",
    "team_share_from_estimate",
    "admit_team",
]

# Измерения бюджета. Первые четыре «делимые»: родитель отдаёт часть пула и получает остаток назад.
DIM_TOKENS = "tokens"
DIM_LLM_CALLS = "llm_calls"
DIM_TOOL_CALLS = "tool_calls"
DIM_COST_RUB = "cost_rub"
DIM_SECONDS = "seconds"   # время не делится: это крайний срок (deadline), а не пул
POOLED_DIMENSIONS = (DIM_TOKENS, DIM_LLM_CALLS, DIM_TOOL_CALLS, DIM_COST_RUB)
DIMENSIONS = POOLED_DIMENSIONS + (DIM_SECONDS,)

# Лимиты команды по умолчанию. Глубина считается как в messages.py: корень = 0, каждый handoff добавляет 1.
DEFAULT_MAX_DEPTH = 2
DEFAULT_MAX_SUBAGENTS = 12
DEFAULT_MAX_CHILDREN = 4
DEFAULT_WINDOW_S = 60.0

# Какую часть бюджета supervisor оставляет себе (на сводку и согласование), когда делит остальное между работниками.
DEFAULT_RESERVE_FRACTION = 0.2

# Запас над ожидаемым расходом при оценке бюджета по топологии (урок 5.1) и допущения о размере вызова.
DEFAULT_HEADROOM = 1.5
DEFAULT_TOKENS_PER_CALL = 3000
DEFAULT_TOOL_CALLS_PER_LLM_CALL = 2.0

ClockFn = Callable[[], float]


# --------------------------------------------------------------------------
# Исключения и типы (готово, не менять)
# --------------------------------------------------------------------------


class TeamBudgetError(Exception):
    """Базовая ошибка бюджета команды."""


class UnknownTaskError(TeamBudgetError):
    """Задача (task_id) не зарегистрирована в бюджете."""


class DuplicateTaskError(TeamBudgetError):
    """Такой task_id уже есть в бюджете."""


class ClosedTaskError(TeamBudgetError):
    """Задача закрыта: из неё нельзя выделять доли и в неё нельзя списывать."""


class InsufficientBudgetError(TeamBudgetError):
    """Запрошенная доля больше свободного остатка родителя. Текст содержит имя измерения."""


class SubagentLimitError(TeamBudgetError):
    """Превышено число субагентов: у одного родителя или во всей команде."""


class TeamNotAdmittedError(TeamBudgetError):
    """Бюджет тенанта не позволяет запускать команду."""


@dataclass(frozen=True)
class Share:
    """Доля бюджета: что можно потратить по каждому измерению. Ноль означает «нельзя»."""

    tokens: int = 0
    llm_calls: int = 0
    tool_calls: int = 0
    cost_rub: float = 0.0
    seconds: float = 0.0

    def __post_init__(self) -> None:
        # TODO: любое измерение < 0 -> ValueError (имя измерения в сообщении)
        ...

    def scaled(self, fraction: float) -> Share:
        # TODO: fraction вне [0, 1] -> ValueError
        # TODO: целые измерения (tokens, llm_calls, tool_calls) умножить и округлить ВНИЗ (int(...));
        #       cost_rub и seconds — просто умножить
        ...

    def pooled(self) -> Usage:
        """Делимая часть доли в виде Usage (секунды в пул не входят)."""
        return Usage(self.tokens, self.llm_calls, self.tool_calls, self.cost_rub)


@dataclass(frozen=True)
class Usage:
    """Фактический расход по делимым измерениям."""

    tokens: int = 0
    llm_calls: int = 0
    tool_calls: int = 0
    cost_rub: float = 0.0

    def __post_init__(self) -> None:
        for name in POOLED_DIMENSIONS:
            if getattr(self, name) < 0:
                raise ValueError(f"Usage.{name} must be >= 0, got {getattr(self, name)}")

    def plus(self, other: Usage) -> Usage:
        return Usage(
            self.tokens + other.tokens,
            self.llm_calls + other.llm_calls,
            self.tool_calls + other.tool_calls,
            self.cost_rub + other.cost_rub,
        )

    def minus(self, other: Usage) -> Usage:
        """Разность по измерениям, не меньше нуля: перерасход не превращается в «долг» другого измерения."""
        return Usage(
            max(0, self.tokens - other.tokens),
            max(0, self.llm_calls - other.llm_calls),
            max(0, self.tool_calls - other.tool_calls),
            max(0.0, self.cost_rub - other.cost_rub),
        )


@dataclass(frozen=True)
class TeamLimits:
    """Структурные лимиты команды, не зависящие от размера доли."""

    max_depth: int = DEFAULT_MAX_DEPTH               # глубина узла: корень = 0
    max_subagents: int = DEFAULT_MAX_SUBAGENTS       # сколько субагентов команда может создать за прогон (без корня)
    max_children: int = DEFAULT_MAX_CHILDREN         # сколько прямых потомков может создать один агент
    max_calls_per_window: int | None = None          # доля команды в лимите провайдера; None — не ограничено
    window_s: float = DEFAULT_WINDOW_S               # длина окна для max_calls_per_window

    def __post_init__(self) -> None:
        # TODO: max_depth, max_subagents или max_children < 0 -> ValueError
        # TODO: max_calls_per_window, если задан, должен быть > 0; window_s должен быть > 0 -> ValueError
        ...


@dataclass
class BudgetNode:
    """Узел дерева бюджета: одна задача (task_id) и её доля."""

    task_id: str
    parent_task_id: str
    depth: int
    allocated: Share
    deadline: float                      # момент по часам, после которого узел считается просроченным
    used: Usage = field(default_factory=Usage)   # потрачено самим узлом + итоги закрытых потомков
    lent: Usage = field(default_factory=Usage)   # отдано живым потомкам и пока не вернулось
    children: list[str] = field(default_factory=list)   # все потомки, которых создал узел (в том числе закрытые)
    closed: bool = False


@dataclass(frozen=True)
class ChargeVerdict:
    """Итог списания: можно ли агенту продолжать работать в своей доле."""

    task_id: str
    exhausted: tuple[str, ...]   # измерения, в которых доля исчерпана (в порядке DIMENSIONS)
    remaining: Share

    @property
    def ok(self) -> bool:
        return not self.exhausted


class TeamLedger(Protocol):
    """Часть BudgetLedger курса 5, которая нужна команде: проверка перед стартом и итоговое списание."""

    def evaluate(self, tenant: str, user: str = "") -> BudgetStatus: ...

    def record(self, tenant: str, user: str, cost_rub: float) -> None: ...


class TeamEstimate(Protocol):
    """Часть TopologyEstimate урока 5.1, которая нужна для оценки доли."""

    expected_llm_calls: float
    expected_cost_rub: float
    critical_path_latency_s: float


# --------------------------------------------------------------------------
# Ваше задание
# --------------------------------------------------------------------------


class TeamBudget:
    """Иерархический бюджет одной команды агентов на один прогон (одно обращение пользователя)."""

    def __init__(self, total: Share, limits: TeamLimits | None = None, *, clock: ClockFn = time.monotonic) -> None:
        # TODO: сохранить в атрибутах (остальной готовый код опирается на эти имена):
        #       self._total = total; self._limits = limits или TeamLimits(); self._clock = clock
        #       self._nodes: dict[str, BudgetNode] = {}; self._root_id = ""
        #       self._spent = Usage() — всё, что списано командой за прогон; self._subagents = 0
        #       self._call_times: deque[float] = deque() — моменты разрешённых вызовов; self._settled = False
        ...

    @property
    def limits(self) -> TeamLimits:
        return self._limits

    @property
    def subagents_launched(self) -> int:
        """Сколько субагентов создано за прогон (корень не считается, закрытые считаются)."""
        return self._subagents

    def team_spent(self) -> Usage:
        """Итог списаний всей команды: каждое charge учитывается один раз, release его не удваивает."""
        return self._spent

    def node(self, task_id: str) -> BudgetNode:
        try:
            return self._nodes[task_id]
        except KeyError:
            raise UnknownTaskError(task_id) from None

    # --- дерево ---------------------------------------------------------

    def open_root(self, task_id: str) -> BudgetNode:
        # TODO: корень уже открыт -> TeamBudgetError
        # TODO: узел глубины 0 без родителя (parent_task_id=""), allocated=self._total,
        #       deadline = clock() + total.seconds; зарегистрировать в self._nodes и self._root_id, вернуть узел
        ...

    def allocate(self, parent_id: str, child_id: str, share: Share) -> BudgetNode:
        # Порядок проверок важен; при любой ошибке состояние бюджета не меняется.
        # TODO: 1. родитель неизвестен -> UnknownTaskError (self.node); родитель закрыт -> ClosedTaskError
        # TODO: 2. child_id уже есть -> DuplicateTaskError
        # TODO: 3. глубина = parent.depth + 1 больше limits.max_depth -> HandoffDepthError (из messages.py)
        # TODO: 4. создано субагентов уже >= max_subagents -> SubagentLimitError (лимит команды)
        # TODO: 5. у родителя уже len(children) >= max_children -> SubagentLimitError; считаются ВСЕ потомки,
        #          в том числе закрытые: освободить место можно только новым прогоном, а не закрыв ребёнка
        # TODO: 6. free = self.remaining(parent_id); для каждого измерения из POOLED_DIMENSIONS
        #          значение share больше свободного -> InsufficientBudgetError (в тексте — имя измерения);
        #          если у родителя не осталось секунд (free.seconds <= 0) -> InsufficientBudgetError("seconds ...")
        # TODO: 7. создать узел: deadline = min(deadline родителя, clock() + share.seconds) — секунды НЕ вычитаются
        #          из родителя; parent.lent += share.pooled(); parent.children.append(child_id);
        #          self._nodes[child_id] = узел; self._subagents += 1; вернуть узел
        ...

    def allocate_for_task(self, task: TaskMessage, share: Share) -> BudgetNode:
        # TODO: у задачи нет parent_task_id (корневая) -> ValueError
        # TODO: task.handoff_depth > limits.max_depth -> HandoffDepthError (до обращения к дереву)
        # TODO: родитель по task.parent_task_id (UnknownTaskError, если нет); глубина в сообщении должна быть
        #       parent.depth + 1, иначе ValueError; затем allocate(task.parent_task_id, task.task_id, share)
        ...

    # --- расход ---------------------------------------------------------

    def remaining(self, task_id: str) -> Share:
        # TODO: закрытый узел -> Share() (ноль везде)
        # TODO: делимые измерения: allocated - (used + lent), не меньше нуля (Usage.minus уже обрезает снизу)
        # TODO: seconds = max(0, deadline - clock())
        ...

    def charge(self, task_id: str, usage: Usage) -> ChargeVerdict:
        # TODO: неизвестный узел -> UnknownTaskError, закрытый -> ClosedTaskError
        # TODO: ВСЕГДА записать расход (вызов уже случился): node.used += usage, self._spent += usage
        # TODO: исчерпано измерение dim из POOLED_DIMENSIONS, если consumed >= granted, где
        #       consumed = (used + lent)[dim], granted = allocated[dim], и при этом granted > 0 или consumed > 0
        #       (нулевая выдача, которой не пользовались, исчерпанной не считается); DIM_SECONDS исчерпан,
        #       если clock() >= deadline. Порядок в exhausted — как в DIMENSIONS
        # TODO: вернуть ChargeVerdict(task_id, tuple(exhausted), self.remaining(task_id))
        ...

    def release(self, task_id: str) -> Share:
        # TODO: узел уже закрыт -> Share() (идемпотентность: доля не возвращается дважды)
        # TODO: сначала release для всех потомков (в обратном порядке создания)
        # TODO: не израсходованное = allocated - (used + lent) по делимым измерениям (seconds в возврате = 0)
        # TODO: node.closed = True; у родителя (если есть): lent -= allocated узла (Usage.minus),
        #       used += used узла (расход всплывает наверх; перерасход уменьшает пул родителя)
        # TODO: вернуть не израсходованное как Share
        ...

    # --- лимит провайдера -----------------------------------------------

    def _prune(self, now: float) -> None:
        window = self._limits.window_s
        while self._call_times and self._call_times[0] <= now - window:
            self._call_times.popleft()

    def try_acquire_call(self) -> bool:
        # TODO: max_calls_per_window is None -> True (ничего не запоминать)
        # TODO: убрать из окна устаревшие моменты (self._prune), затем:
        #       в окне уже max_calls_per_window вызовов -> False и НИЧЕГО не записывать;
        #       иначе записать clock() в self._call_times и вернуть True
        ...

    def retry_after_s(self) -> float:
        # TODO: лимита нет или в окне есть место -> 0.0
        # TODO: иначе через сколько секунд освободится самое старое место: oldest + window_s - now
        ...

    # --- итог в бюджет тенанта ------------------------------------------

    def settle(self, ledger: TeamLedger, tenant: str, user: str = "") -> float:
        # TODO: корень не открыт или не закрыт (release) -> TeamBudgetError
        # TODO: повторный вызов -> 0.0 без записи в ledger
        # TODO: иначе один раз ledger.record(tenant, user, team_spent().cost_rub); вернуть эту стоимость
        ...


def fair_shares(free: Share, count: int, *, reserve_fraction: float = DEFAULT_RESERVE_FRACTION) -> tuple[Share, ...]:
    # TODO: count < 1 или reserve_fraction вне [0, 1) -> ValueError
    # TODO: pool = free.scaled(1 - reserve_fraction) — запас остаётся supervisor'у
    # TODO: tokens, llm_calls, tool_calls — целочисленное деление pool на count; cost_rub — деление;
    #       seconds НЕ делится: каждому работнику ставится срок pool.seconds (параллельная работа)
    # TODO: вернуть кортеж из count одинаковых долей
    ...


def team_share_from_estimate(
    estimate: TeamEstimate,
    *,
    headroom: float = DEFAULT_HEADROOM,
    tokens_per_call: int = DEFAULT_TOKENS_PER_CALL,
    tool_calls_per_llm_call: float = DEFAULT_TOOL_CALLS_PER_LLM_CALL,
) -> Share:
    # TODO: headroom < 1 -> ValueError
    # TODO: llm_calls = ceil(expected_llm_calls * headroom); tokens = llm_calls * tokens_per_call;
    #       tool_calls = ceil(llm_calls * tool_calls_per_llm_call); cost_rub = expected_cost_rub * headroom;
    #       seconds = critical_path_latency_s * headroom
    ...


def admit_team(ledger: TeamLedger, tenant: str, user: str, wanted: Share) -> Share:
    # TODO: status = ledger.evaluate(tenant, user)
    # TODO: status.quota_exceeded или status.state == BLOCK -> TeamNotAdmittedError (с причиной в тексте)
    # TODO: иначе вернуть wanted, у которого cost_rub = min(wanted.cost_rub, остаток бюджета),
    #       остаток = max(0, status.limit_rub - status.spent_rub); остальные измерения без изменений
    ...
