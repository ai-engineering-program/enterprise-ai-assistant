from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Mapping, Protocol, Sequence

from app.agents.agent_state import SOURCE_SYSTEM_OF_RECORD, AgentState, PinnedContextModel, confirm_fact
from app.agents.autonomy import LEVEL_CHAIN, LEVEL_WORKFLOW, AutonomyAssumptions, TaskProfile, recommend
from app.agents.completion_check import (
    ACTION_PARTIAL,
    REFUND_RULES,
    REASON_DECLARED_INCOMPLETE,
    ClaimRule,
    CompletionPolicy,
    Criterion,
    EvidenceLog,
    VerifyingModel,
    render_criteria,
)
from app.agents.injection_guard import InjectionGuard, InjectionPolicy
from app.agents.loop import AgentModel, StopReason, ToolCall, ToolFn
from app.agents.loop_guard import BUDGET_REASONS, LOOP_REASONS, GuardConfig, run_guarded
from app.agents.reliability import RunRecord, RunsSummary, summarize_runs
from app.agents.tool_call_validator import DEFAULT_POLICY, GroundingPolicy, ToolCallValidator
from app.agents.tool_executor import GuardVerdict, ToolExecutor, TimeoutRunner, run_with_timeout
from app.agents.tool_registry import AgentToolRegistry, ToolSpec
from app.agents.tool_safety import (
    DECISION_ALLOW,
    DECISION_DENY,
    DECISION_DUPLICATE,
    DECISION_NEEDS_CONFIRMATION,
    CallContext,
    Decision,
    Principal,
    arguments_hash,
)
from app.agents.trajectory import ClockFn, CostFn, Trajectory, TrajectoryRecorder
from app.agents.trajectory_compaction import CompactingModel, CompactionConfig
from app.routing.tools import ToolSelection

__all__ = [
    "PATH_WORKFLOW",
    "PATH_AGENT",
    "PATH_HUMAN",
    "STATUS_ANSWERED",
    "STATUS_PARTIAL",
    "STATUS_HANDED_OFF",
    "STATUS_FAILED",
    "SupportRequest",
    "WorkflowOutcome",
    "WorkflowRunner",
    "SafetyGuard",
    "Approver",
    "PathDecision",
    "OrchestratorConfig",
    "OrchestratorDeps",
    "CostReport",
    "RunReport",
    "FleetReport",
    "choose_path",
    "SafetyStage",
    "AgentOrchestrator",
]

# Путь обращения: какую степень автономии получает обращение (решает autonomy.py, а не модель).
PATH_WORKFLOW = "workflow"   # детерминированный сценарий (уровни fixed_chain / branching_workflow)
PATH_AGENT = "agent"         # агентный цикл (hybrid_agent_step и выше)
PATH_HUMAN = "human"         # автоматизировать нельзя: неизвестный тип, нет подходящего уровня, нет workflow

# Итог обращения для клиента и для evaluation (курс 8).
STATUS_ANSWERED = "answered"      # ответ дан, обещания подтверждены вызовами инструментов
STATUS_PARTIAL = "partial"        # честный частичный результат: остановил guard или агент признал неполноту
STATUS_HANDED_OFF = "handed_off"  # передано человеку до запуска агента
STATUS_FAILED = "failed"          # цикл закончился без ответа (ошибка модели, потолок шагов)

DEFAULT_SYSTEM_PROMPT = "Ты ассистент поддержки. Отвечай только по данным инструментов. Не обещай того, чего не сделал."
DEFAULT_FALLBACK_ANSWER = "Не удалось обработать обращение автоматически, оно передано специалисту."


# --------------------------------------------------------------------------
# Типы (готово, не менять)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class SupportRequest:
    """Обращение. request_id задаёт область ключей идемпотентности: повторная доставка того же обращения — тот же id."""

    request_id: str
    tenant_id: str
    user_id: str
    kind: str                      # тип обращения: ключ в OrchestratorConfig.profiles
    text: str
    roles: frozenset[str] = frozenset()


@dataclass(frozen=True)
class WorkflowOutcome:
    ok: bool
    answer: str
    cost_rub: float = 0.0
    steps: int = 0
    stop_reason: str = "completed"


WorkflowRunner = Callable[[SupportRequest], WorkflowOutcome]


class SafetyGuard(Protocol):
    """Что нужно от ToolGuard (урок 2.3). Реальный ToolGuard этому Protocol удовлетворяет."""

    def check(self, call: ToolCall, ctx: CallContext, *, confirmation: str = "", idempotency_key: str = "") -> Decision: ...

    def confirm(self, ctx: CallContext, call: ToolCall, *, idempotency_key: str = "") -> str: ...

    def complete(self, decision: Decision, result: str) -> None: ...

    def fail(self, decision: Decision, *, outcome_unknown: bool) -> None: ...


# Человек (или правило) подтверждает необратимое действие. Подтверждение выдаёт приложение, не модель.
Approver = Callable[[Decision], bool]


@dataclass(frozen=True)
class PathDecision:
    path: str                       # PATH_*
    level: str = ""                 # уровень автономии из autonomy.py
    requires_approval: bool = False
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class OrchestratorConfig:
    profiles: Mapping[str, TaskProfile]                       # тип обращения -> профиль для autonomy.recommend
    assumptions: AutonomyAssumptions | None = None
    guard: GuardConfig = field(default_factory=GuardConfig)   # бюджет прогона и пороги зацикливания (урок 6.1)
    grounding: GroundingPolicy = DEFAULT_POLICY               # критичные аргументы вызовов (урок 6.2)
    injection: InjectionPolicy = field(default_factory=InjectionPolicy)   # доверие к источникам (урок 6.4)
    criteria: Mapping[str, tuple[Criterion, ...]] = field(default_factory=dict)   # тип обращения -> критерии готовности
    claim_rules: tuple[ClaimRule, ...] = REFUND_RULES
    completion: CompletionPolicy = field(default_factory=CompletionPolicy)
    compaction: CompactionConfig = field(default_factory=CompactionConfig)
    tool_timeouts: Mapping[str, float] = field(default_factory=dict)
    model_name: str = ""            # имя модели для authorize_call курса 5
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    fallback_answer: str = DEFAULT_FALLBACK_ANSWER


@dataclass(frozen=True)
class OrchestratorDeps:
    registry: AgentToolRegistry                       # инструменты агента (2.1)
    model_factory: Callable[[SupportRequest], AgentModel]
    tool_guard: SafetyGuard                           # права, идемпотентность, подтверждение (2.3)
    workflows: Mapping[str, WorkflowRunner] = field(default_factory=dict)
    approve: Approver | None = None                   # None: необратимые действия не выполняются без человека
    clock: ClockFn = time.monotonic
    cost_fn: CostFn | None = None                     # (input_tokens, output_tokens) -> рубли
    timeout_runner: TimeoutRunner = run_with_timeout
    now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)


@dataclass(frozen=True)
class CostReport:
    cost_rub: float
    input_tokens: int
    output_tokens: int
    steps: int
    tool_calls: int
    tool_errors: int
    tool_counts: Mapping[str, int]


@dataclass(frozen=True)
class RunReport:
    """Итог обращения: ответ, статус, траектория, стоимость и причины. Траектория — вход для evaluation (курс 8)."""

    request_id: str
    kind: str
    path: str
    status: str                     # STATUS_*
    answer: str
    stop_reason: str                # StopReason.value цикла либо причина guard из loop_guard
    trajectory: Trajectory | None   # None у обращений без агентного цикла
    cost: CostReport
    reasons: tuple[str, ...] = ()   # "loop_guard:stop:repeat", "completion:return_to_agent:...", "tool:crm_lookup:timeout"

    @property
    def ok(self) -> bool:
        return self.status == STATUS_ANSWERED


@dataclass(frozen=True)
class FleetReport:
    """Сводка по всем прогонам оркестратора: стоимость успешного обращения, перцентили шагов, разбивка по статусам."""

    summary: RunsSummary | None
    by_status: Mapping[str, int]
    by_path: Mapping[str, int]
    total_cost_rub: float


EMPTY_COST = CostReport(0.0, 0, 0, 0, 0, 0, {})


# --------------------------------------------------------------------------
# Шаг 1: выбор пути (autonomy.py)
# --------------------------------------------------------------------------


def choose_path(request: SupportRequest, config: OrchestratorConfig) -> PathDecision:
    # TODO: профиля для request.kind нет -> PathDecision(PATH_HUMAN, reasons=("unknown_kind",)); автономию неизвестному типу не даём
    # TODO: rec = recommend(profile, config.assumptions); не rec.satisfied -> PATH_HUMAN, reasons = rec.reasons + rec.warnings
    # TODO: rec.level в (LEVEL_CHAIN, LEVEL_WORKFLOW) -> PATH_WORKFLOW, иначе PATH_AGENT;
    #       level и requires_approval берутся из рекомендации
    raise NotImplementedError


# --------------------------------------------------------------------------
# Шаг 2: последнее звено цепочки guard-ов — tool_safety (2.3)
# --------------------------------------------------------------------------


class SafetyStage:
    """Подключает ToolGuard к исполнителю. check() стоит ПОСЛЕДНИМ в цепочке guard-ов, потому что при успехе он
    резервирует ключ идемпотентности: отказ validator-а или injection_guard не должен оставлять «зависшую» резервацию.
    wrap() закрывает резервацию: complete при успехе, fail при сбое, а дубликату возвращает результат первого вызова."""

    def __init__(self, guard: SafetyGuard, ctx: CallContext, *, approve: Approver | None = None) -> None:
        self._guard = guard
        self._ctx = ctx
        self._approve = approve
        self._calls_made = 0
        self._inflight: dict[tuple[str, str], Decision] = {}
        self._duplicates: dict[tuple[str, str], str] = {}

    def check(self, call: ToolCall, spec: ToolSpec) -> GuardVerdict:
        # TODO: ctx = dataclasses.replace(self._ctx, calls_made=self._calls_made); self._calls_made += 1
        # TODO: decision = guard.check(call, ctx); ключ вызова: (call.name, arguments_hash(call.arguments))
        # TODO: NEEDS_CONFIRMATION: нет approve или approve(decision) вернул False -> deny(decision.message, fatal=True);
        #       иначе token = guard.confirm(ctx, call, idempotency_key=decision.idempotency_key) и повторный
        #       guard.check(call, ctx, confirmation=token, idempotency_key=decision.idempotency_key)
        # TODO: ALLOW -> запомнить decision в self._inflight[ключ], вернуть GuardVerdict.allow()
        # TODO: DUPLICATE -> запомнить stored_result в self._duplicates[ключ], вернуть deny(decision.message) (не fatal)
        # TODO: остальное -> deny(decision.message or decision.reason, fatal=decision.status == DECISION_DENY)
        raise NotImplementedError

    def wrap(self, tools: Mapping[str, ToolFn]) -> dict[str, ToolFn]:
        # TODO: для каждого инструмента вернуть функцию-обёртку (имя привяжите к замыканию!):
        #       result = fn(arguments); успех -> guard.complete(self._inflight.pop(ключ), str(result)) и вернуть result
        #       исключение -> guard.fail(self._inflight.pop(ключ), outcome_unknown=True), если резервация была;
        #       если по этому ключу был DUPLICATE -> вернуть сохранённый результат как успешный, иначе пробросить исключение
        raise NotImplementedError


# --------------------------------------------------------------------------
# Шаг 3: оркестратор
# --------------------------------------------------------------------------


class AgentOrchestrator:
    """Точка входа слоя агентов. Новой логики нет: выбор пути, сборка цепочки guard-ов и обёрток, отчёт."""

    def __init__(self, config: OrchestratorConfig, deps: OrchestratorDeps) -> None:
        self._config = config
        self._deps = deps
        self._runs: list[tuple[RunReport, RunRecord]] = []

    @property
    def reports(self) -> tuple[RunReport, ...]:
        return tuple(r for r, _ in self._runs)

    def handle(self, request: SupportRequest) -> RunReport:
        # Не бросает исключений наружу: любой сбой сборки или прогона — отчёт со статусом failed.
        # TODO: decision = choose_path(...); PATH_AGENT -> self._run_agent(request, decision); PATH_WORKFLOW -> self._run_workflow(...);
        #       PATH_HUMAN -> self._hand_off(...)
        # TODO: исключение (Exception) -> self._failed(request, decision, exc)
        # TODO: каждый отчёт сохранить: RunRecord(steps, cost_rub, success=report.ok, tokens=...) нужен для report()
        raise NotImplementedError

    def report(self) -> FleetReport:
        # TODO: summarize_runs([...RunRecord...]) (None, если прогонов ещё не было); by_status и by_path — счётчики; total_cost_rub
        raise NotImplementedError

    # -- пути ---------------------------------------------------------------

    def _hand_off(self, request: SupportRequest, decision: PathDecision) -> RunReport:
        # TODO: RunReport(status=STATUS_HANDED_OFF, answer=fallback_answer, stop_reason="handed_off", без траектории, нулевая стоимость)
        raise NotImplementedError

    def _failed(self, request: SupportRequest, decision: PathDecision, exc: Exception) -> RunReport:
        reason = f"orchestrator_error:{type(exc).__name__}"
        return RunReport(request.request_id, request.kind, decision.path, STATUS_FAILED, self._config.fallback_answer,
                         "orchestrator_error", None, EMPTY_COST, (reason,))

    def _run_workflow(self, request: SupportRequest, decision: PathDecision) -> RunReport:
        # TODO: runner = deps.workflows.get(request.kind); нет runner -> hand-off с причиной "no_workflow"
        # TODO: outcome = runner(request); STATUS_ANSWERED при outcome.ok, иначе STATUS_FAILED с fallback_answer;
        #       стоимость и шаги берутся из outcome, траектории нет (workflow — код, а не решения модели)
        raise NotImplementedError

    def _run_agent(self, request: SupportRequest, decision: PathDecision) -> RunReport:
        # TODO 1. Один прогон = свои объекты: recorder (TrajectoryRecorder), evidence (EvidenceLog), validator
        #         (ToolCallValidator; validator.start(request.text)), injection (InjectionGuard), safety (SafetyStage)
        # TODO 2. executor = ToolExecutor(registry, guards=[validator.guard, injection.as_call_guard(), safety.check], ...):
        #         ПОРЯДОК: validator -> injection -> safety; timeout_runner, tool_timeouts, clock берутся из deps/config
        # TODO 3. tools = safety.wrap(injection.wrap_tools(executor.as_tools()))
        # TODO 4. model = PinnedContextModel(CompactingModel(VerifyingModel(base, ...)), state_fn): закреплённые факты
        #         (tenant_id, user_id как SOURCE_SYSTEM_OF_RECORD) и критерии готовности по типу обращения
        # TODO 5. guarded = run_guarded(model, tools, request.text, config=..., on_step=<recorder + evidence + validator>, ...)
        # TODO 6. finally: injection.release(). Траектория: recorder.finish(guarded.agent) и stop_reason = guarded.stop_reason
        # TODO 7. статус: stop_reason guard из BUDGET_REASONS/LOOP_REASONS -> STATUS_PARTIAL; цикл закончился не FINAL_ANSWER
        #         -> STATUS_FAILED; последний вердикт VerifyingModel (verifying.verdicts) ACTION_PARTIAL или
        #         REASON_DECLARED_INCOMPLETE -> STATUS_PARTIAL; иначе STATUS_ANSWERED. Ответ: guarded.answer или fallback_answer
        # TODO 8. reasons в этом порядке: "loop_guard:<action>:<reason>" на каждую директиву guard; "completion:<action>:<reason>"
        #         на каждый вердикт с reason != "ok"; "injection:<tool>" на каждое событие заражения; "tool:<tool>:<error_kind>"
        #         на каждую неуспешную запись executor.records. Стоимость — CostReport из trajectory.summary()
        raise NotImplementedError
