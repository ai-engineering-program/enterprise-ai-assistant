from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Protocol

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.config import get_config
from langgraph.types import Command, interrupt

from app.agents.graph_guards import LoopLimits
from app.agents.loop import Observation, ToolCall
from app.agents.support_graph import AgentLoopDeps, SupportDeps, ToolRunner, build_support_graph
from app.agents.tool_safety import (
    DECISION_ALLOW,
    DECISION_DUPLICATE,
    DECISION_NEEDS_CONFIRMATION,
    CallContext,
    Decision,
)

__all__ = [
    "STATUS_NEW",
    "STATUS_RUNNING",
    "STATUS_INTERRUPTED",
    "STATUS_FINISHED",
    "STATUSES",
    "DURABILITY",
    "KIND_TOOL_APPROVAL",
    "REASON_REJECTED",
    "REASON_APPROVAL_MISMATCH",
    "STATE_MSGPACK_TYPES",
    "NotWaitingError",
    "ThreadStatus",
    "RunReport",
    "ActionGuard",
    "GuardedToolRunner",
    "current_thread_id",
    "rejection_message",
    "thread_config",
    "checkpoint_serde",
    "make_checkpointer",
    "build_checkpointed_graph",
    "thread_status",
    "run_or_resume",
    "approval_request",
    "approval_answer",
    "resume_with_decision",
]

# --------------------------------------------------------------------------
# Константы и типы (готово, не менять)
# --------------------------------------------------------------------------

# Состояние потока (thread) по его последнему checkpoint.
STATUS_NEW = "new"                  # checkpoint-ов нет: поток не запускали
STATUS_RUNNING = "running"          # есть невыполненные узлы и нет паузы: прогон оборвался (сбой, деплой)
STATUS_INTERRUPTED = "interrupted"  # граф на паузе в interrupt(): ждёт решения человека
STATUS_FINISHED = "finished"        # следующих узлов нет: прогон завершён
STATUSES = (STATUS_NEW, STATUS_RUNNING, STATUS_INTERRUPTED, STATUS_FINISHED)

# Режим записи checkpoint-ов для graph.invoke: "sync" — checkpoint записан ДО начала следующего шага.
# По умолчанию LangGraph пишет асинхронно ("async"): при обрыве процесса можно потерять последний checkpoint,
# а для узлов с побочными эффектами это значит повтор уже выполненного шага.
DURABILITY = "sync"

KIND_TOOL_APPROVAL = "tool_approval"            # тип запроса на паузе: подтверждение необратимого инструмента
REASON_REJECTED = "rejected"                    # человек отклонил действие
REASON_APPROVAL_MISMATCH = "approval_mismatch"  # подтверждено не то действие, о котором спрашивали

# Типы, которые лежат в состоянии support_graph (Message, ToolCall, RetrievedChunk) и попадают в checkpoint.
# LangGraph предупреждает о десериализации незарегистрированных типов, а в строгом режиме
# (LANGGRAPH_STRICT_MSGPACK=true) возвращает вместо них обычные dict. Явный список — «модуль, имя класса».
STATE_MSGPACK_TYPES: tuple[tuple[str, str], ...] = (
    ("app.agents.loop", "Message"),
    ("app.routing.tool_guard", "ToolCall"),
    ("app.rag.retriever", "RetrievedChunk"),
)


class NotWaitingError(RuntimeError):
    """Поток не ждёт решения человека: возобновлять с решением нечего."""


@dataclass(frozen=True)
class ThreadStatus:
    thread_id: str
    status: str                          # STATUS_*
    next_nodes: tuple[str, ...] = ()     # какие узлы выполнятся при возобновлении
    interrupts: tuple[Any, ...] = ()     # значения, с которыми узлы вызвали interrupt()
    values: Mapping[str, Any] | None = None
    step: int = -1                       # номер супершага последнего checkpoint (-1 — checkpoint-ов нет)

    @property
    def finished(self) -> bool:
        return self.status == STATUS_FINISHED

    @property
    def waiting_for_human(self) -> bool:
        return self.status == STATUS_INTERRUPTED


@dataclass(frozen=True)
class RunReport:
    thread_id: str
    status: ThreadStatus     # состояние потока ПОСЛЕ вызова
    invoked: bool            # граф запускали (или продолжали) в этом вызове
    resumed: bool            # продолжили оборванный прогон с последнего checkpoint

    @property
    def state(self) -> Mapping[str, Any]:
        return self.status.values or {}

    @property
    def finished(self) -> bool:
        return self.status.finished

    @property
    def waiting_for_human(self) -> bool:
        return self.status.waiting_for_human


class ActionGuard(Protocol):
    """Часть ToolGuard (урок 2.3), которая нужна runner-у. Настоящий ToolGuard ей удовлетворяет."""

    def check(
        self, call: ToolCall, ctx: CallContext, *, confirmation: str = "", idempotency_key: str = ""
    ) -> Decision: ...

    def confirm(self, ctx: CallContext, call: ToolCall, *, idempotency_key: str = "") -> str: ...

    def complete(self, decision: Decision, result: str) -> None: ...

    def fail(self, decision: Decision, *, outcome_unknown: bool) -> None: ...


def current_thread_id() -> str:
    """Готово: thread_id текущего прогона. Работает только внутри узла графа; вне графа возвращает пустую строку."""
    try:
        config = get_config()
    except RuntimeError:
        return ""
    return str(config.get("configurable", {}).get("thread_id", ""))


def rejection_message(reason: str = "") -> str:
    """Готово: текст для модели, если человек отклонил действие."""
    why = reason.strip() or "без пояснения"
    return f"Действие отклонено человеком: {why}. Не повторяйте его; предложите клиенту другой вариант."


# --------------------------------------------------------------------------
# Подготовка (не в этом файле): tools_node в support_graph.py не должен перехватывать GraphBubbleUp —
# см. TODO в tools_node и текст задания. Без этого interrupt() внутри инструмента превратится в «ошибку инструмента».
# --------------------------------------------------------------------------

# --------------------------------------------------------------------------
# Упражнение 1: checkpointer, потоки, возобновление — ВАШЕ ЗАДАНИЕ
# --------------------------------------------------------------------------


def thread_config(thread_id: str, *, recursion_limit: int | None = None) -> dict[str, Any]:
    # TODO: thread_id не строка или пуст после strip -> ValueError
    # TODO: recursion_limit задан и < 1 -> ValueError
    # TODO: {"configurable": {"thread_id": thread_id}}; ключ "recursion_limit" добавлять ТОЛЬКО если лимит задан
    ...


def checkpoint_serde(extra_types: Iterable[tuple[str, str]] = ()) -> JsonPlusSerializer:
    # TODO: список разрешённых типов = STATE_MSGPACK_TYPES + extra_types, без повторов, порядок сохранить
    # TODO: элемент не пара непустых строк (модуль, имя класса) -> ValueError
    # TODO: JsonPlusSerializer(allowed_msgpack_modules=<список пар>)
    ...


def make_checkpointer(serde: JsonPlusSerializer | None = None) -> InMemorySaver:
    # TODO: InMemorySaver(serde=serde), а если serde не передан — checkpoint_serde()
    # (в production здесь SqliteSaver/PostgresSaver с тем же serde; в тестах — InMemorySaver)
    ...


def build_checkpointed_graph(
    deps: SupportDeps,
    *,
    checkpointer: Any,
    agent: AgentLoopDeps | None = None,
    limits: LoopLimits | None = None,
    name: str = "support_graph",
):
    # TODO: checkpointer is None -> ValueError (без него нет ни возобновления, ни interrupt)
    # TODO: build_support_graph(deps, checkpointer=checkpointer, name=name, agent=agent, limits=limits)
    ...


def thread_status(graph: Any, thread_id: str) -> ThreadStatus:
    # TODO: snapshot = graph.get_state(thread_config(thread_id))
    # TODO: interrupts = значения всех item.value для task in snapshot.tasks, item in task.interrupts (tuple)
    # TODO: values = dict(snapshot.values or {})
    # TODO: snapshot.created_at is None (checkpoint-ов нет) -> ThreadStatus(thread_id, STATUS_NEW, values=values)
    # TODO: next_nodes = tuple(snapshot.next); step = int((snapshot.metadata or {}).get("step", -1))
    # TODO: статус: нет next_nodes -> STATUS_FINISHED; есть interrupts -> STATUS_INTERRUPTED; иначе STATUS_RUNNING
    #       (узлы не выполнены, паузы нет — значит прогон оборвался)
    ...


def run_or_resume(
    graph: Any,
    thread_id: str,
    initial_input: Mapping[str, Any],
    *,
    recursion_limit: int | None = None,
) -> RunReport:
    # Единая точка входа: «запустить новый прогон или продолжить оборванный». Вызов идемпотентен.
    # TODO: config = thread_config(thread_id, recursion_limit=recursion_limit); before = thread_status(graph, thread_id)
    # TODO: STATUS_NEW -> graph.invoke(dict(initial_input), config, durability=DURABILITY): invoked=True, resumed=False
    # TODO: STATUS_RUNNING -> graph.invoke(None, config, durability=DURABILITY) (None = «продолжить с последнего checkpoint»): invoked=True, resumed=True
    # TODO: STATUS_INTERRUPTED и STATUS_FINISHED -> граф НЕ вызывать (пауза ждёт решения человека, а не повторного запуска;
    #       завершённый прогон повторять нельзя): invoked=False, resumed=False
    # TODO: исключения graph.invoke не перехватывать: сбой — это сигнал вызывающему коду
    # TODO: вернуть RunReport(thread_id, thread_status(graph, thread_id) — состояние ПОСЛЕ вызова, invoked, resumed)
    ...


# --------------------------------------------------------------------------
# Упражнение 2: interrupt перед необратимыми инструментами — ВАШЕ ЗАДАНИЕ
# --------------------------------------------------------------------------


def approval_request(decision: Decision, thread_id: str) -> dict[str, Any]:
    # Что увидит человек. Только простые типы (dict/list/str/bool): это значение сохраняется в checkpoint.
    # TODO: {"kind": KIND_TOOL_APPROVAL, "thread_id": thread_id, "tool": decision.call.name,
    #        "arguments": dict(decision.call.arguments) (копия), "summary": plan.summary,
    #        "consequences": list(plan.consequences), "reversible": plan.reversible,
    #        "idempotency_key": decision.idempotency_key, "args_hash": decision.args_hash}
    # TODO: decision.plan или decision.call равны None -> пустые значения ("" / {} / [] / False), без исключения
    ...


def approval_answer(approved: bool, approver: str, reason: str = "", args_hash: str = "") -> dict[str, Any]:
    # Что приложение передаёт в Command(resume=...) после решения человека.
    # TODO: approved и approver пуст после strip -> ValueError (нужно знать, кто разрешил)
    # TODO: {"approved": bool(approved), "approver": approver, "reason": reason, "args_hash": args_hash}
    ...


def resume_with_decision(
    graph: Any,
    thread_id: str,
    *,
    approved: bool,
    approver: str,
    reason: str = "",
    args_hash: str = "",
    recursion_limit: int | None = None,
) -> RunReport:
    # TODO: answer = approval_answer(...) — проверка аргументов ДО обращения к графу
    # TODO: статус потока не STATUS_INTERRUPTED (включая STATUS_NEW) -> NotWaitingError: возобновлять с решением нечего
    # TODO: graph.invoke(Command(resume=answer), thread_config(thread_id, recursion_limit=recursion_limit), durability=DURABILITY)
    # TODO: вернуть RunReport(thread_id, thread_status(graph, thread_id), invoked=True, resumed=True)
    ...


class GuardedToolRunner:
    """ToolRunner для tools-узла: ToolGuard решает, interrupt() ждёт человека, inner выполняет.

    Подключается как AgentLoopDeps(model=..., tools=GuardedToolRunner(...)); support_graph.py менять не нужно."""

    def __init__(
        self,
        inner: ToolRunner,
        guard: ActionGuard,
        context_for: Callable[[str], CallContext],
        *,
        key_argument: str = "",
        thread_id_fn: Callable[[], str] = current_thread_id,
        ask: Callable[[Any], Any] = interrupt,
    ) -> None:
        # TODO: сохранить все аргументы (inner, guard, context_for, key_argument, thread_id_fn, ask)
        ...

    def execute(self, call: ToolCall) -> Observation:
        # Важно: при возобновлении узел tools выполняется с начала, поэтому всё ДО ask() должно быть без побочных эффектов.
        # TODO: thread_id = self._thread_id_fn(); пуст -> ValueError (вызов вне графа с checkpointer)
        # TODO: ctx = self._context_for(thread_id); decision = self._guard.check(call, ctx)
        # TODO: DECISION_NEEDS_CONFIRMATION:
        #       answer = self._ask(approval_request(decision, thread_id))
        #       - answer не Mapping или answer.get("approved") is not True -> Observation(call.name,
        #         rejection_message(str(answer.get("reason", "")) или "" для не-Mapping), is_error=True); confirm не вызывать
        #       - в answer непустой args_hash и он != decision.args_hash -> Observation(call.name,
        #         rejection_message(REASON_APPROVAL_MISMATCH), is_error=True)
        #       - иначе token = self._guard.confirm(ctx, call, idempotency_key=decision.idempotency_key), затем
        #         decision = self._guard.check(call, ctx, confirmation=token, idempotency_key=decision.idempotency_key)
        # TODO: DECISION_DUPLICATE -> Observation(call.name, decision.stored_result): действие уже выполнено, не повторять
        # TODO: любое решение, кроме DECISION_ALLOW (в том числе повторное NEEDS_CONFIRMATION) ->
        #       Observation(call.name, decision.message или decision.reason, is_error=True), инструмент не вызывать
        # TODO: DECISION_ALLOW -> return self._run(decision)
        ...

    def _run(self, decision: Decision) -> Observation:
        # TODO: call = decision.call (с подставленными tenant/user), НЕ исходный вызов
        # TODO: key_argument непуст и у решения есть idempotency_key -> новый ToolCall с копией аргументов
        #       плюс {key_argument: decision.idempotency_key}; исходный call не менять
        # TODO: observation = self._inner.execute(call)
        # TODO: исключение Exception -> guard.fail(decision, outcome_unknown=True) и
        #       Observation(call.name, f"{ТипИсключения}: {текст}", is_error=True).
        #       BaseException (обрыв процесса) НЕ перехватывать: ключ остаётся в состоянии pending
        # TODO: observation.is_error -> guard.fail(decision, outcome_unknown=True) (таймаут мог выполнить действие);
        #       иначе guard.complete(decision, observation.content)
        # TODO: вернуть observation
        ...
