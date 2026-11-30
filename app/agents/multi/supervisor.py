from __future__ import annotations

import operator
from dataclasses import asdict, dataclass, field
from typing import Annotated, Any, Callable, Mapping, Sequence, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from app.agents.multi.messages import (
    MAX_HANDOFF_DEPTH,
    STATUS_FAILED,
    AgentHandler,
    ContextItem,
    ResultMessage,
    TaskMessage,
    call_agent,
)

__all__ = [
    "NODE_SUPERVISOR",
    "NODE_ESCALATE",
    "SUPERVISOR_NAME",
    "HANDOFF_PREFIX",
    "DEFAULT_MAX_HANDOFFS",
    "ACTION_DISPATCH",
    "ACTION_FINISH",
    "ACTION_ESCALATE",
    "VERDICT_ALLOW",
    "VERDICT_RETURN",
    "VERDICT_ESCALATE",
    "KIND_DISPATCH",
    "KIND_HANDOFF",
    "KIND_DENIED",
    "OUTCOME_DONE",
    "OUTCOME_ESCALATED",
    "REASON_UNKNOWN_TARGET",
    "REASON_SELF_HANDOFF",
    "REASON_HANDOFF_LIMIT",
    "REASON_DEPTH_LIMIT",
    "REASON_PING_PONG",
    "REASON_REPEAT_WITHOUT_BASIS",
    "REASON_UNKNOWN_WORKER",
    "REASON_PLANNER_ERROR",
    "REASON_SUPERVISOR",
    "HandoffRequest",
    "HandoffRecord",
    "HandoffVerdict",
    "Decision",
    "PlannerView",
    "Planner",
    "SupervisorConfig",
    "SupervisorDeps",
    "SupervisorState",
    "chain_since_dispatch",
    "known_refs",
    "build_planner_view",
    "make_task",
    "parse_handoff",
    "decide_handoff",
    "supervisor_node",
    "worker_node",
    "escalate_node",
    "build_supervisor_graph",
    "run_supervisor",
]

# --------------------------------------------------------------------------
# Имена, действия, исходы и причины (готово, не менять)
# --------------------------------------------------------------------------

NODE_SUPERVISOR = "supervisor"
NODE_ESCALATE = "escalate"
SUPERVISOR_NAME = NODE_SUPERVISOR  # имя отправителя в сообщениях, которые рассылает supervisor

# Работник просит передачу строкой в open_questions своего результата: "handoff:<кому>: <почему>".
HANDOFF_PREFIX = "handoff:"

# Сколько передач управления (включая назначения supervisor) разрешено на одно обращение.
DEFAULT_MAX_HANDOFFS = 6

# Решения supervisor (поле Decision.action).
ACTION_DISPATCH = "dispatch"
ACTION_FINISH = "finish"
ACTION_ESCALATE = "escalate"

# Вердикты охранника передач (поле HandoffVerdict.action).
VERDICT_ALLOW = "allow"
VERDICT_RETURN = "return"        # вернуть обращение supervisor
VERDICT_ESCALATE = "escalate"    # передать человеку

# Виды записей журнала передач.
KIND_DISPATCH = "dispatch"   # supervisor назначил работника
KIND_HANDOFF = "handoff"     # работник передал обращение коллеге
KIND_DENIED = "denied"       # передача запрещена охранником

OUTCOME_DONE = "done"
OUTCOME_ESCALATED = "escalated"

REASON_UNKNOWN_TARGET = "unknown_target"
REASON_SELF_HANDOFF = "self_handoff"
REASON_HANDOFF_LIMIT = "handoff_limit"
REASON_DEPTH_LIMIT = "depth_limit"
REASON_PING_PONG = "ping_pong"
REASON_REPEAT_WITHOUT_BASIS = "repeat_without_basis"
REASON_UNKNOWN_WORKER = "unknown_worker"
REASON_PLANNER_ERROR = "planner_error"
REASON_SUPERVISOR = "supervisor"

DEFAULT_ESCALATION_MESSAGE = "Передаю обращение специалисту: автоматическая обработка остановлена."


# --------------------------------------------------------------------------
# Типы данных (готово, не менять)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class HandoffRequest:
    """Просьба работника передать обращение коллеге."""

    source: str                       # кто просит
    target: str                       # кому передать
    reason: str = ""                  # почему
    evidence: tuple[str, ...] = ()    # ref источников из результата работника: его «новое основание»


@dataclass(frozen=True)
class HandoffRecord:
    """Одна запись журнала передач."""

    source: str
    target: str
    kind: str = KIND_HANDOFF
    reason: str = ""
    evidence: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "evidence": list(self.evidence)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "HandoffRecord":
        return cls(
            source=data["source"],
            target=data["target"],
            kind=data.get("kind", KIND_HANDOFF),
            reason=data.get("reason", ""),
            evidence=tuple(data.get("evidence", ())),
        )


@dataclass(frozen=True)
class HandoffVerdict:
    """Решение охранника: пустить, вернуть supervisor или передать человеку."""

    action: str
    reason: str = ""

    @property
    def allowed(self) -> bool:
        return self.action == VERDICT_ALLOW


@dataclass(frozen=True)
class Decision:
    """Решение supervisor на очередном шаге."""

    action: str
    worker: str = ""      # для dispatch
    objective: str = ""   # для dispatch: что поручаем
    answer: str = ""      # для finish: итоговый ответ
    reason: str = ""      # для dispatch и escalate: почему


@dataclass(frozen=True)
class PlannerView:
    """Что видит planner (модель supervisor): обращение, результаты, журнал и остаток лимита."""

    task: str
    workers: tuple[str, ...]
    results: tuple[ResultMessage, ...]
    history: tuple[HandoffRecord, ...]
    handoffs_used: int
    handoffs_left: int


Planner = Callable[[PlannerView], Decision]


@dataclass(frozen=True)
class SupervisorConfig:
    max_handoffs: int = DEFAULT_MAX_HANDOFFS
    max_depth: int = MAX_HANDOFF_DEPTH
    constraints: tuple[str, ...] = ()
    escalation_message: str = DEFAULT_ESCALATION_MESSAGE

    def __post_init__(self) -> None:
        if self.max_handoffs < 1:
            raise ValueError("max_handoffs must be >= 1")
        if self.max_depth < 1:
            raise ValueError("max_depth must be >= 1")


@dataclass(frozen=True)
class SupervisorDeps:
    planner: Planner
    workers: Mapping[str, AgentHandler]
    config: SupervisorConfig = field(default_factory=SupervisorConfig)


class SupervisorState(TypedDict, total=False):
    task: str                                      # вход: текст обращения
    task_id: str                                   # вход: идентификатор обращения
    results: Annotated[list[dict], operator.add]   # ResultMessage.model_dump(mode="json"), по порядку
    history: Annotated[list[dict], operator.add]   # HandoffRecord.to_dict(), по порядку
    handoffs: Annotated[int, operator.add]         # счётчик передач: узлы возвращают приращение
    objective: str                                 # что поручено текущей цепочке работников
    outcome: str                                   # OUTCOME_DONE | OUTCOME_ESCALATED
    reason: str                                    # причина эскалации
    answer: str                                    # итог


# --------------------------------------------------------------------------
# Готовые помощники (не менять)
# --------------------------------------------------------------------------


def chain_since_dispatch(history: Sequence[Mapping[str, Any] | HandoffRecord]) -> tuple[HandoffRecord, ...]:
    """Цепочка передач с последнего назначения supervisor: dispatch и все handoff после него.

    Записи denied в цепочку не входят: запрещённая передача управления не меняла.
    """
    records = [r if isinstance(r, HandoffRecord) else HandoffRecord.from_dict(r) for r in history]
    start = 0
    for i, rec in enumerate(records):
        if rec.kind == KIND_DISPATCH:
            start = i
    return tuple(r for r in records[start:] if r.kind in (KIND_DISPATCH, KIND_HANDOFF))


def known_refs(results: Sequence[Mapping[str, Any] | ResultMessage]) -> frozenset[str]:
    """ref всех источников во всех результатах: то, что команда уже видела."""
    refs: set[str] = set()
    for item in results:
        result = item if isinstance(item, ResultMessage) else ResultMessage.model_validate(item)
        refs.update(source.ref for source in result.sources)
    return frozenset(refs)


def build_planner_view(state: Mapping[str, Any], deps: SupervisorDeps) -> PlannerView:
    used = int(state.get("handoffs", 0))
    return PlannerView(
        task=state.get("task", ""),
        workers=tuple(deps.workers),
        results=tuple(ResultMessage.model_validate(r) for r in state.get("results", [])),
        history=tuple(HandoffRecord.from_dict(r) for r in state.get("history", [])),
        handoffs_used=used,
        handoffs_left=max(0, deps.config.max_handoffs - used),
    )


def make_task(state: Mapping[str, Any], worker: str, config: SupervisorConfig) -> TaskMessage:
    """Задача работнику. Глубина равна длине цепочки передач, отправитель — тот, кто передал управление."""
    chain = chain_since_dispatch(state.get("history", []))
    sender = chain[-1].source if chain else SUPERVISOR_NAME
    context = [ContextItem(key="task", text=state.get("task", ""), pinned=True)]
    if chain and chain[-1].reason:
        context.append(ContextItem(key="handoff_reason", text=chain[-1].reason, pinned=True))
    for i, raw in enumerate(state.get("results", [])):
        context.append(ContextItem(key=f"result_{i}_{raw['sender']}", text=raw.get("summary", "")))
    return TaskMessage(
        task_id=f"{state.get('task_id', 'task')}.{state.get('handoffs', 0)}",
        parent_task_id=state.get("task_id", ""),
        sender=sender,
        recipient=worker,
        objective=state.get("objective", ""),
        context=context,
        constraints=list(config.constraints),
        handoff_depth=len(chain),
    )


def escalate_node(state: SupervisorState, deps: SupervisorDeps) -> dict[str, Any]:
    return {
        "outcome": OUTCOME_ESCALATED,
        "reason": state.get("reason") or REASON_SUPERVISOR,
        "answer": deps.config.escalation_message,
    }


# --------------------------------------------------------------------------
# Ваше задание
# --------------------------------------------------------------------------


def parse_handoff(result: ResultMessage) -> HandoffRequest | None:
    # TODO: найти в result.open_questions просьбу о передаче.
    #   - failed-результат (status == STATUS_FAILED) просьбы не порождает -> None
    #   - строки смотрите по порядку, перед проверкой делайте strip(); подходит строка, начинающаяся с HANDOFF_PREFIX
    #   - формат "handoff:<кому>: <почему>": от префикса до первого ":" — имя адресата (strip), дальше — причина (strip);
    #     двоеточия после адресата может не быть, тогда причина пустая
    #   - строка с пустым адресатом пропускается, берётся следующая подходящая; подходящих нет -> None
    #   - source = result.sender; evidence = ref всех result.sources без повторов, в порядке появления
    raise NotImplementedError


def decide_handoff(
    request: HandoffRequest,
    chain: Sequence[HandoffRecord],
    *,
    known_agents: Sequence[str],
    seen_refs: frozenset[str],
    handoffs_used: int,
    config: SupervisorConfig = SupervisorConfig(),
) -> HandoffVerdict:
    # TODO: охранник передач. Проверки идут строго в таком порядке, первая сработавшая определяет вердикт:
    #   1. request.target нет в known_agents          -> HandoffVerdict(VERDICT_RETURN, REASON_UNKNOWN_TARGET)
    #   2. target == source                            -> VERDICT_RETURN, REASON_SELF_HANDOFF
    #   3. handoffs_used >= config.max_handoffs        -> VERDICT_ESCALATE, REASON_HANDOFF_LIMIT (человеку)
    #   4. len(chain) + 1 > config.max_depth           -> VERDICT_RETURN, REASON_DEPTH_LIMIT
    #   5. адресат уже держал обращение в этой цепочке (он source или target какой-либо записи chain)
    #      И нового основания нет (в request.evidence нет ни одного ref, которого нет в seen_refs):
    #        - последняя запись chain — ровно обратная передача (source == request.target, target == request.source)
    #          -> VERDICT_RETURN, REASON_PING_PONG
    #        - иначе -> VERDICT_RETURN, REASON_REPEAT_WITHOUT_BASIS
    #      Новое основание (хотя бы один ref вне seen_refs) снимает запрет на возврат.
    #   6. иначе -> HandoffVerdict(VERDICT_ALLOW)
    #   Аргументы не изменять.
    raise NotImplementedError


def supervisor_node(state: SupervisorState, deps: SupervisorDeps) -> Command:
    # TODO: узел supervisor. Возвращает Command(goto=..., update=...).
    #   1. decision = deps.planner(build_planner_view(state, deps)); исключение planner-а -> на NODE_ESCALATE
    #      с update {"reason": REASON_PLANNER_ERROR}
    #   2. ACTION_FINISH   -> Command(goto=END, update={"outcome": OUTCOME_DONE, "answer": decision.answer})
    #   3. ACTION_ESCALATE -> goto NODE_ESCALATE, update {"reason": decision.reason или REASON_SUPERVISOR, если пусто}
    #   4. любое другое действие, кроме ACTION_DISPATCH -> goto NODE_ESCALATE, reason REASON_PLANNER_ERROR
    #   5. ACTION_DISPATCH:
    #        - decision.worker нет в deps.workers            -> эскалация, reason REASON_UNKNOWN_WORKER
    #        - state.get("handoffs", 0) >= config.max_handoffs -> эскалация, reason REASON_HANDOFF_LIMIT
    #        - иначе Command(goto=decision.worker, update={"objective": decision.objective,
    #            "history": [запись KIND_DISPATCH от SUPERVISOR_NAME к работнику с reason=decision.reason, .to_dict()],
    #            "handoffs": 1})   # приращение: редьюсер сложит
    raise NotImplementedError


def worker_node(state: SupervisorState, name: str, handler: AgentHandler, deps: SupervisorDeps) -> Command:
    # TODO: узел работника с именем name.
    #   1. task = make_task(state, name, deps.config); result = call_agent(name, handler, task, max_depth=deps.config.max_depth)
    #      Сбой агента call_agent возвращает как failed-результат: он тоже попадает в "results" и уходит supervisor.
    #   2. update = {"results": [result.model_dump(mode="json")]}
    #   3. request = parse_handoff(result); просьбы нет -> Command(goto=NODE_SUPERVISOR, update=update)
    #   4. verdict = decide_handoff(request, chain_since_dispatch(state.get("history", [])),
    #        known_agents=tuple(deps.workers), seen_refs=known_refs(state.get("results", [])),
    #        handoffs_used=state.get("handoffs", 0), config=deps.config)
    #      (state["results"] ещё не содержит результат, который вы только что получили: это важно для «нового основания»)
    #   5. verdict.allowed -> запись KIND_HANDOFF (source=name, target=request.target, reason=request.reason,
    #        evidence=request.evidence) в update["history"], "handoffs": 1, Command(goto=request.target, update=update)
    #   6. запрещено -> запись KIND_DENIED (reason=verdict.reason, остальное как выше) в update["history"], handoffs не растёт;
    #        VERDICT_ESCALATE -> дополнительно update["reason"] = verdict.reason, goto NODE_ESCALATE;
    #        VERDICT_RETURN   -> goto NODE_SUPERVISOR
    raise NotImplementedError


def build_supervisor_graph(
    deps: SupervisorDeps,
    *,
    checkpointer: Any = None,
    name: str = "supervisor_graph",
):
    # TODO: собрать и скомпилировать граф.
    #   - ValueError: нет работников; имя работника пустое или равно NODE_SUPERVISOR / NODE_ESCALATE
    #   - StateGraph(SupervisorState); узлы: NODE_SUPERVISOR, по одному на каждого работника (под его именем),
    #     NODE_ESCALATE (escalate_node(state, deps))
    #   - узлы, возвращающие Command, объявите с destinations=(...) — иначе в графе не будет рёбер передач:
    #       supervisor -> все работники, NODE_ESCALATE, END;
    #       работник   -> все работники, NODE_SUPERVISOR, NODE_ESCALATE
    #   - лямбды в цикле по работникам замыкаются на переменную цикла: фиксируйте имя и обработчик аргументами по умолчанию
    #   - рёбра: START -> NODE_SUPERVISOR, NODE_ESCALATE -> END (остальные рёбра задают Command-ы узлов)
    #   - return builder.compile(checkpointer=checkpointer, name=name)
    raise NotImplementedError


def run_supervisor(
    graph: Any,
    task: str,
    *,
    task_id: str = "t1",
    max_handoffs: int = DEFAULT_MAX_HANDOFFS,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Запуск графа. recursion_limit LangGraph — страховка поверх счётчика передач, а не замена ему."""
    run_config: dict[str, Any] = {"recursion_limit": 3 * (max_handoffs + 2) + 5}
    run_config.update(config or {})
    return graph.invoke({"task": task, "task_id": task_id, "handoffs": 0}, config=run_config)
