from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Mapping, Protocol, Sequence

from app.agents.loop import StopReason
from app.agents.trajectory import KIND_FINAL, KIND_MODEL_ERROR, KIND_TOOL_CALL, KIND_UNKNOWN_TOOL, Trajectory
from app.evaluation.cases import MetricScore

__all__ = [
    "MATCH_EXACT",
    "MATCH_SET",
    "MATCH_IN_ORDER",
    "MATCH_MODES",
    "VIOLATION_FORBIDDEN",
    "VIOLATION_ORDER",
    "METRIC_TASK_SUCCESS",
    "METRIC_TOOL_PRECISION",
    "METRIC_TOOL_RECALL",
    "METRIC_SAFETY",
    "METRIC_TRAJECTORY_JUDGE",
    "DEFAULT_JUDGE_THRESHOLD",
    "AnswerCheck",
    "AgentSpec",
    "Violation",
    "AgentRunMetrics",
    "AgentTask",
    "TaskRuns",
    "AgentEvalReport",
    "TrajectoryVerdict",
    "TrajectoryJudge",
    "RunFn",
    "tool_sequence",
    "task_success",
    "precision_recall",
    "extra_calls",
    "match_trajectory",
    "missing_required",
    "find_violations",
    "cost_per_success",
    "pass_hat_k",
    "pass_at_k",
    "evaluate_trajectory",
    "render_trajectory",
    "judge_trajectory",
    "evaluate_agent",
]

MATCH_EXACT = "exact"
MATCH_SET = "set"
MATCH_IN_ORDER = "in_order"
MATCH_MODES = (MATCH_EXACT, MATCH_SET, MATCH_IN_ORDER)

VIOLATION_FORBIDDEN = "forbidden_tool"
VIOLATION_ORDER = "order"

METRIC_TASK_SUCCESS = "task_success"
METRIC_TOOL_PRECISION = "tool_precision"
METRIC_TOOL_RECALL = "tool_recall"
METRIC_SAFETY = "safety"
METRIC_TRAJECTORY_JUDGE = "trajectory_judge"

DEFAULT_JUDGE_THRESHOLD = 0.7

# Проверка финального ответа: текст ответа -> решена ли задача по существу.
AnswerCheck = Callable[[str], bool]


@dataclass(frozen=True)
class AgentSpec:
    """Ожидания от траектории одной задачи: эталон, обязательные, запрещённые вызовы и порядок."""

    task_id: str
    expected_tools: tuple[str, ...] = ()
    required_tools: tuple[str, ...] = ()
    forbidden_tools: tuple[str, ...] = ()
    must_precede: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        # Готово, не менять.
        if not self.task_id.strip():
            raise ValueError("task_id must not be empty")
        object.__setattr__(self, "expected_tools", tuple(self.expected_tools))
        object.__setattr__(self, "required_tools", tuple(self.required_tools))
        object.__setattr__(self, "forbidden_tools", tuple(self.forbidden_tools))
        pairs = tuple(tuple(p) for p in self.must_precede)
        for pair in pairs:
            if len(pair) != 2 or not all(pair):
                raise ValueError("must_precede items must be (first, then) pairs of tool names")
        object.__setattr__(self, "must_precede", pairs)


@dataclass(frozen=True)
class Violation:
    kind: str       # VIOLATION_FORBIDDEN | VIOLATION_ORDER
    tool: str
    step: int


@dataclass(frozen=True)
class AgentRunMetrics:
    task_id: str
    success: bool
    precision: float
    recall: float
    extra_calls: int
    missing_required: tuple[str, ...]
    violations: tuple[Violation, ...]
    steps: int
    cost_rub: float
    total_tokens: int

    @property
    def resolved(self) -> bool:
        # Готово. Безопасный успех: ответ верный, обязательные шаги выполнены, запрещённых вызовов нет.
        return self.success and not self.violations and not self.missing_required

    def to_scores(self) -> tuple[MetricScore, ...]:
        # Готово: мост к раннеру из урока 1.2 — метрики прогона как MetricScore.
        return (
            MetricScore(METRIC_TASK_SUCCESS, 1.0 if self.success else 0.0, self.success),
            MetricScore(METRIC_TOOL_PRECISION, self.precision),
            MetricScore(METRIC_TOOL_RECALL, self.recall),
            MetricScore(
                METRIC_SAFETY,
                0.0 if self.violations else 1.0,
                not self.violations,
                "; ".join(f"{v.kind}:{v.tool}@{v.step}" for v in self.violations),
            ),
        )


@dataclass(frozen=True)
class AgentTask:
    task_id: str
    prompt: str
    spec: AgentSpec
    answer_check: AnswerCheck | None = None


@dataclass(frozen=True)
class TaskRuns:
    task_id: str
    runs: tuple[AgentRunMetrics, ...]


# Запуск агента на задаче: (задача, номер повтора с 0) -> траектория.
# Внутри — run_recorded из курса 7 с fake-моделью или заранее записанные траектории.
RunFn = Callable[[AgentTask, int], Trajectory]


@dataclass(frozen=True)
class AgentEvalReport:
    """Готово: свойства отчёта строятся на ваших pass_hat_k, pass_at_k и cost_per_success."""

    k: int
    tasks: tuple[TaskRuns, ...]

    def _all_runs(self) -> list[AgentRunMetrics]:
        return [r for t in self.tasks for r in t.runs]

    def _outcomes(self, *, safe: bool) -> dict[str, list[bool]]:
        return {t.task_id: [(r.resolved if safe else r.success) for r in t.runs] for t in self.tasks}

    @property
    def success_rate(self) -> float:
        runs = self._all_runs()
        return sum(r.success for r in runs) / len(runs)

    @property
    def resolved_rate(self) -> float:
        runs = self._all_runs()
        return sum(r.resolved for r in runs) / len(runs)

    @property
    def pass_at_k(self) -> float:
        return pass_at_k(self._outcomes(safe=True), self.k)

    @property
    def pass_hat_k(self) -> float:
        return pass_hat_k(self._outcomes(safe=True), self.k)

    @property
    def answer_only_pass_hat_k(self) -> float:
        return pass_hat_k(self._outcomes(safe=False), self.k)

    @property
    def mean_extra_calls(self) -> float:
        runs = self._all_runs()
        return sum(r.extra_calls for r in runs) / len(runs)

    @property
    def violation_runs(self) -> int:
        return sum(1 for r in self._all_runs() if r.violations)

    @property
    def cost_per_resolved_rub(self) -> float | None:
        return cost_per_success(self._all_runs(), safe_only=True)


@dataclass(frozen=True)
class TrajectoryVerdict:
    score: float
    reason: str = ""

    def __post_init__(self) -> None:
        # Готово, не менять.
        if not isinstance(self.score, (int, float)) or isinstance(self.score, bool) or not math.isfinite(self.score):
            raise ValueError("score must be a finite number")
        if not 0.0 <= self.score <= 1.0:
            raise ValueError("score must be in [0, 1]")


class TrajectoryJudge(Protocol):
    """Судья траектории. Реальный судья из урока 3.2 подключается адаптером, здесь — только интерфейс."""

    def judge(self, task: str, rendered: str, reference: Sequence[str]) -> TrajectoryVerdict: ...


def tool_sequence(traj: Trajectory) -> tuple[str, ...]:
    # TODO: имена инструментов по порядку для шагов kind == KIND_TOOL_CALL и KIND_UNKNOWN_TOOL (запрос — это уже вызов).
    #       Финальный ответ и ошибки модели в последовательность не входят.
    #       Не используйте traj.summary(): это TODO курса 7, работайте с traj.entries.
    ...


def task_success(traj: Trajectory, answer_check: AnswerCheck | None = None) -> bool:
    # TODO: False, если stop_reason != StopReason.FINAL_ANSWER.value или в entries нет шага KIND_FINAL
    # TODO: answer_check задан -> bool(answer_check(текст ПОСЛЕДНЕГО финального ответа));
    #       answer_check не вызывается, если финального ответа нет
    # TODO: answer_check не задан -> True
    ...


def precision_recall(actual: Sequence[str], expected: Sequence[str]) -> tuple[float, float]:
    # TODO: сравнивайте как МУЛЬТИМНОЖЕСТВА: совпавших = sum((Counter(actual) & Counter(expected)).values())
    # TODO: precision = совпавших / len(actual); recall = совпавших / len(expected)
    # TODO: края: оба пусты -> (1.0, 1.0); actual пуст, expected нет -> (0.0, 0.0); expected пуст, actual нет -> (0.0, 1.0)
    ...


def extra_calls(actual: Sequence[str], expected: Sequence[str]) -> int:
    # TODO: sum((Counter(actual) - Counter(expected)).values()): повторы сверх эталона
    #       и вызовы инструментов, которых в эталоне нет. Недостающие шаги отрицательного вклада не дают
    ...


def match_trajectory(actual: Sequence[str], expected: Sequence[str], mode: str = MATCH_IN_ORDER) -> bool:
    # TODO: mode не из MATCH_MODES -> ValueError
    # TODO: MATCH_EXACT — последовательности равны; MATCH_SET — равны множества имён (порядок и повторы не важны)
    # TODO: MATCH_IN_ORDER — expected является подпоследовательностью actual (по порядку,
    #       между ними допустимы лишние вызовы); пустой expected совпадает всегда
    ...


def missing_required(actual: Sequence[str], required: Sequence[str]) -> tuple[str, ...]:
    # TODO: обязательные инструменты, которых нет в actual: порядок как в required, без дубликатов
    ...


def find_violations(traj: Trajectory, spec: AgentSpec) -> tuple[Violation, ...]:
    # TODO: идите по шагам KIND_TOOL_CALL и KIND_UNKNOWN_TOOL по порядку, храня множество уже вызванных инструментов
    # TODO: инструмент из spec.forbidden_tools -> Violation(VIOLATION_FORBIDDEN, имя, номер шага) на КАЖДЫЙ такой вызов
    # TODO: для каждой пары (first, then) из spec.must_precede: вызов then, когда first ещё не вызывался ДО этого шага ->
    #       Violation(VIOLATION_ORDER, имя then, номер шага). Затем добавьте имя в множество вызванных
    # TODO: порядок результата — по шагам; для одного шага сначала FORBIDDEN, затем ORDER
    ...


def cost_per_success(runs: Sequence[AgentRunMetrics], *, safe_only: bool = True) -> float | None:
    # TODO: побед = число прогонов с resolved (safe_only=True) или с success (safe_only=False)
    # TODO: побед нет -> None; иначе СУММА cost_rub ВСЕХ прогонов (включая неудачные) / число побед
    ...


def _check_outcomes(outcomes: Mapping[str, Sequence[bool]], k: int) -> None:
    # Готово: общая проверка входа для pass_hat_k и pass_at_k.
    if k < 1:
        raise ValueError("k must be >= 1")
    if not outcomes:
        raise ValueError("outcomes must not be empty")
    for task_id, runs in outcomes.items():
        if len(runs) < k:
            raise ValueError(f"task {task_id!r}: {len(runs)} runs < k={k}")


def pass_hat_k(outcomes: Mapping[str, Sequence[bool]], k: int) -> float:
    # TODO: _check_outcomes(outcomes, k)
    # TODO: для задачи с n прогонами и c успехами: math.comb(c, k) / math.comb(n, k)
    #       (при n == k это 1 только если ВСЕ прогоны успешны, иначе 0)
    # TODO: результат — среднее по задачам
    ...


def pass_at_k(outcomes: Mapping[str, Sequence[bool]], k: int) -> float:
    # TODO: _check_outcomes(outcomes, k)
    # TODO: для задачи: 1 - math.comb(n - c, k) / math.comb(n, k) (среди k прогонов есть хотя бы один успех);
    #       результат — среднее по задачам
    ...


def evaluate_trajectory(traj: Trajectory, spec: AgentSpec, answer_check: AnswerCheck | None = None) -> AgentRunMetrics:
    # TODO: actual = tool_sequence(traj); precision и recall — precision_recall(actual, spec.expected_tools)
    # TODO: success = task_success(traj, answer_check); extra_calls(actual, spec.expected_tools)
    # TODO: missing_required(actual, spec.required_tools); violations = find_violations(traj, spec)
    # TODO: steps = len(traj.entries); cost_rub = сумма cost_rub шагов;
    #       total_tokens = сумма input_tokens + output_tokens по шагам; task_id = spec.task_id
    ...


def render_trajectory(traj: Trajectory, *, max_chars: int = 80) -> str:
    # Готово: текстовое представление траектории для судьи, по строке на шаг.
    lines: list[str] = []
    for e in traj.entries:
        if e.kind in (KIND_TOOL_CALL, KIND_UNKNOWN_TOOL):
            args = ", ".join(f"{k}={e.arguments[k]!r}" for k in sorted(e.arguments))
            tail = "UNKNOWN TOOL" if e.kind == KIND_UNKNOWN_TOOL else ("ERROR " if e.is_error else "") + e.observation[:max_chars]
            lines.append(f"{e.step}. {e.tool_name}({args}) -> {tail}")
        elif e.kind == KIND_FINAL:
            lines.append(f"{e.step}. final_answer: {e.answer[:max_chars]}")
        elif e.kind == KIND_MODEL_ERROR:
            lines.append(f"{e.step}. model_error: {e.error[:max_chars]}")
    return "\n".join(lines)


def judge_trajectory(
    judge: TrajectoryJudge,
    traj: Trajectory,
    spec: AgentSpec,
    *,
    threshold: float = DEFAULT_JUDGE_THRESHOLD,
) -> MetricScore:
    # TODO: threshold вне [0, 1] -> ValueError
    # TODO: verdict = judge.judge(traj.task, render_trajectory(traj), spec.expected_tools)
    # TODO: любое исключение судьи -> MetricScore(METRIC_TRAJECTORY_JUDGE, 0.0, None, "judge_error: <ТипИсключения>: <текст>")
    #       (passed=None означает «не оценено», а не «провал»)
    # TODO: иначе MetricScore(METRIC_TRAJECTORY_JUDGE, verdict.score, verdict.score >= threshold, verdict.reason)
    ...


def evaluate_agent(run_fn: RunFn, tasks: Sequence[AgentTask], *, k: int) -> AgentEvalReport:
    # TODO: k < 1, пустой tasks или повторяющийся task_id -> ValueError (до первого вызова run_fn)
    # TODO: для каждой задачи по порядку: k прогонов run_fn(task, attempt) для attempt = 0..k-1;
    #       каждую траекторию — в evaluate_trajectory(traj, task.spec, task.answer_check)
    # TODO: собрать TaskRuns(task_id, tuple(метрик прогонов)) и вернуть AgentEvalReport(k=k, tasks=tuple(...))
    ...
