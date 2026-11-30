from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

from app.agents.reliability import (
    AgentRunModel,
    StepModel,
    estimate_agent,
    estimate_chain,
    step_outcome,
)


__all__ = [
    "TOPOLOGY_SINGLE",
    "TOPOLOGY_SUPERVISOR",
    "TOPOLOGY_PIPELINE",
    "TOPOLOGY_PEER",
    "TOPOLOGIES",
    "TOPOLOGY_INFO",
    "TopologyInfo",
    "REASON_PERMISSIONS",
    "REASON_CONTEXT",
    "REASON_PARALLEL",
    "REASON_MODEL",
    "DEFAULT_CONTEXT_THRESHOLD_TOKENS",
    "AgentSpec",
    "HandoffSpec",
    "Stage",
    "Topology",
    "AgentProfile",
    "FailurePoint",
    "StageEstimate",
    "TopologyEstimate",
    "SubtaskProfile",
    "at_least_k",
    "agent_profile",
    "single_agent",
    "supervisor_workers",
    "pipeline",
    "peer_to_peer",
    "estimate_topology",
    "choose_topology",
    "split_reasons",
]

# Имена топологий.
TOPOLOGY_SINGLE = "single_agent"
TOPOLOGY_SUPERVISOR = "supervisor_workers"
TOPOLOGY_PIPELINE = "pipeline"
TOPOLOGY_PEER = "peer_to_peer"
TOPOLOGIES = (TOPOLOGY_SINGLE, TOPOLOGY_SUPERVISOR, TOPOLOGY_PIPELINE, TOPOLOGY_PEER)

# Причины, по которым подзадачу имеет смысл отдать отдельному агенту (порядок важен: так их возвращает split_reasons).
REASON_PERMISSIONS = "permissions"
REASON_CONTEXT = "context_isolation"
REASON_PARALLEL = "parallel_independent"
REASON_MODEL = "model_specialization"

DEFAULT_CONTEXT_THRESHOLD_TOKENS = 6000


@dataclass(frozen=True)
class TopologyInfo:
    """Справочное описание топологии (готово)."""

    name: str
    coordination: str     # кто решает, что делать дальше
    calls_growth: str     # как растёт число вызовов
    latency_rule: str     # из чего складывается задержка критического пути
    main_risk: str        # главный риск


TOPOLOGY_INFO: Mapping[str, TopologyInfo] = {
    TOPOLOGY_SINGLE: TopologyInfo(
        TOPOLOGY_SINGLE, "сам агент", "число итераций цикла", "сумма итераций", "перегруженный контекст и набор инструментов"
    ),
    TOPOLOGY_SUPERVISOR: TopologyInfo(
        TOPOLOGY_SUPERVISOR, "supervisor", "план + работники + сборка", "план + max(работники) + сборка", "supervisor как единая точка отказа"
    ),
    TOPOLOGY_PIPELINE: TopologyInfo(
        TOPOLOGY_PIPELINE, "порядок стадий в коде", "сумма по стадиям", "сумма стадий", "ошибка стадии передаётся дальше"
    ),
    TOPOLOGY_PEER: TopologyInfo(
        TOPOLOGY_PEER, "сами агенты, по раундам", "агенты × раунды", "сумма раундов, в раунде max", "квадратичный рост сообщений"
    ),
}


@dataclass(frozen=True)
class AgentSpec:
    """Агент как узел топологии: модель его прогона (reliability.py) и цена одного вызова по времени."""

    name: str
    run: AgentRunModel
    latency_per_call_s: float = 2.0
    tools: tuple[str, ...] = ()
    model: str = ""

    def __post_init__(self) -> None:
        # TODO: пустое name или latency_per_call_s < 0 -> ValueError
        ...


@dataclass(frozen=True)
class HandoffSpec:
    """Одна передача сообщения между агентами: может потерять контекст, стоит денег и времени."""

    reliability: float = 0.98     # P(сообщение дошло и контекст не потерян)
    cost_rub: float = 0.0         # стоимость одного сообщения (токены на чтение/запись)
    latency_s: float = 0.0        # задержка одной передачи

    def __post_init__(self) -> None:
        # TODO: reliability вне [0, 1], cost_rub < 0 или latency_s < 0 -> ValueError
        ...


@dataclass(frozen=True)
class Stage:
    """Стадия: агенты внутри неё работают параллельно, стадии идут друг за другом."""

    name: str
    agents: tuple[AgentSpec, ...]
    min_success: int | None = None   # сколько агентов стадии должны успешно завершиться; None = все
    fan_in: int = 1                  # сколько сообщений получает каждый агент стадии (у первой стадии передач нет)

    def __post_init__(self) -> None:
        # TODO: пустое name, пустой agents, fan_in < 1 -> ValueError
        # TODO: min_success задан и вне [1, len(agents)] -> ValueError
        ...

    @property
    def required(self) -> int:
        # TODO: min_success, а если он None — число агентов
        ...

    @property
    def redundant(self) -> bool:
        # TODO: True, если стадия переживает отказ части агентов (required < числа агентов)
        ...


@dataclass(frozen=True)
class Topology:
    kind: str
    name: str
    stages: tuple[Stage, ...]
    handoff: HandoffSpec = HandoffSpec()

    def __post_init__(self) -> None:
        # TODO: kind не из TOPOLOGIES, пустое name или пустой stages -> ValueError
        ...

    @property
    def agents(self) -> tuple[AgentSpec, ...]:
        # TODO: уникальные по имени агенты в порядке первого появления (supervisor на двух стадиях считается один раз)
        ...

    @property
    def messages(self) -> int:
        # TODO: число сообщений между агентами: сумма len(stage.agents) * stage.fan_in по всем стадиям, кроме первой
        ...


@dataclass(frozen=True)
class AgentProfile:
    name: str
    success_probability: float
    expected_calls: float          # ожидаемое число вызовов модели за прогон агента (с учётом retry)
    expected_cost_rub: float
    expected_latency_s: float


@dataclass(frozen=True)
class FailurePoint:
    stage: str
    agents: tuple[str, ...]
    fail_probability: float   # доля ВСЕХ прогонов, оборвавшихся именно на этой стадии
    share: float              # доля этой стадии в общей вероятности провала (0, если провалов нет)
    redundant: bool           # стадия переживает отказ части агентов


@dataclass(frozen=True)
class StageEstimate:
    name: str
    success_probability: float   # P(стадия дала достаточно успешных агентов), с учётом передач
    expected_calls: float        # если стадия запущена
    cost_rub: float              # если стадия запущена
    latency_s: float             # критический путь стадии: max по агентам
    critical_agent: str          # агент, который определяет latency_s


@dataclass(frozen=True)
class TopologyEstimate:
    kind: str
    name: str
    agents_count: int
    messages: int
    success_probability: float
    expected_llm_calls: float     # среднее по всем прогонам, включая оборвавшиеся
    expected_cost_rub: float      # среднее по всем прогонам, включая оборвавшиеся
    critical_path_latency_s: float   # задержка полного (успешного) прогона
    stages: tuple[StageEstimate, ...]
    failure_points: tuple[FailurePoint, ...]   # по убыванию fail_probability

    @property
    def cost_per_success_rub(self) -> float:
        # TODO: expected_cost_rub / success_probability; при нулевом успехе -> math.inf
        ...

    @property
    def weakest_stage(self) -> str:
        # TODO: имя стадии с наибольшим fail_probability
        ...


@dataclass(frozen=True)
class SubtaskProfile:
    """Подзадача, которую рассматривают как кандидата на отдельного субагента."""

    name: str
    independent: bool = False             # не зависит от результатов соседних подзадач
    latency_critical: bool = False        # задержка важна: параллельность сократит критический путь
    context_tokens: int = 0               # сколько токенов сырого материала подзадача тянет в контекст
    main_needs_raw_context: bool = False  # главному агенту нужен этот сырой материал дальше
    needs_restricted_access: bool = False  # нужны инструменты или права, которых нет у основного агента
    needs_other_model: bool = False       # подзадача требует другой модели (дешевле или сильнее)

    def __post_init__(self) -> None:
        # TODO: context_tokens < 0 -> ValueError
        ...


def at_least_k(probabilities: Sequence[float], k: int) -> float:
    # TODO: пустая последовательность, вероятность вне [0, 1] или k вне [1, len] -> ValueError
    # TODO: вероятность, что успешны минимум k независимых агентов (динамика по числу успехов: Poisson-binomial)
    ...


def agent_profile(agent: AgentSpec) -> AgentProfile:
    # TODO: estimate_agent(agent.run) и step_outcome(agent.run.step) из reliability.py — формулы не повторять
    # TODO: success_probability = estimate.success_probability; expected_cost_rub = estimate.expected_cost_rub
    # TODO: expected_calls = estimate.expected_steps * outcome.expected_attempts (одна итерация = в среднем столько вызовов)
    # TODO: expected_latency_s = expected_calls * agent.latency_per_call_s
    ...


def single_agent(agent: AgentSpec, *, name: str = "") -> Topology:
    # TODO: одна стадия с одним агентом; имя стадии = agent.name; имя топологии = name или agent.name
    ...


def supervisor_workers(
    supervisor: AgentSpec,
    workers: Sequence[AgentSpec],
    *,
    synthesizer: AgentSpec | None = None,
    parallel: bool = True,
    min_workers: int | None = None,
    handoff: HandoffSpec = HandoffSpec(),
    name: str = "",
) -> Topology:
    # TODO: пустой workers -> ValueError; min_workers при parallel=False не поддерживается -> ValueError
    # TODO: стадии: "plan" [supervisor]; затем работники; затем "synthesize" [synthesizer или supervisor] с fan_in = число работников
    # TODO: parallel=True — одна стадия "workers" (min_success=min_workers); False — стадия "worker:<имя>" на каждого, по порядку
    ...


def pipeline(agents: Sequence[AgentSpec], *, handoff: HandoffSpec = HandoffSpec(), name: str = "") -> Topology:
    # TODO: пустой agents -> ValueError; каждый агент — своя стадия с именем агента, по порядку
    ...


def peer_to_peer(
    agents: Sequence[AgentSpec],
    *,
    rounds: int = 2,
    handoff: HandoffSpec = HandoffSpec(),
    name: str = "",
) -> Topology:
    # TODO: меньше двух агентов или rounds < 1 -> ValueError
    # TODO: стадия "round_<r>" на каждый раунд r = 1..rounds, в ней все агенты параллельно;
    #       с раунда 2 каждый агент читает сообщения всех остальных: fan_in = len(agents) - 1
    ...


def estimate_topology(topology: Topology) -> TopologyEstimate:
    # TODO: по каждой стадии i посчитайте профили агентов (agent_profile); для i > 0 добавьте передачу:
    #       success *= handoff.reliability ** fan_in; cost += fan_in * handoff.cost_rub; latency += handoff.latency_s
    # TODO: success стадии = at_least_k(успехи агентов, stage.required); cost стадии = сумма по агентам;
    #       calls = сумма; latency = max по агентам (критический путь), critical_agent — имя агента с max
    # TODO: стадии -> цепочка StepModel(stage.name, success, cost) и estimate_chain(...) из reliability.py:
    #       success_probability и expected_cost_rub берите оттуда
    # TODO: reach стадии = произведение outcome.accepted предыдущих стадий; expected_llm_calls = сумма reach * calls стадии
    # TODO: critical_path_latency_s = сумма latency стадий; failure point стадии = reach * outcome.exhausted;
    #       share = fail / (1 - success_probability), 0 если провалов нет; сортировка по убыванию fail_probability
    ...


def choose_topology(
    candidates: Sequence[Topology],
    *,
    min_success: float,
    max_latency_s: float = math.inf,
    max_cost_rub: float = math.inf,
) -> TopologyEstimate | None:
    # TODO: пустой candidates или min_success вне [0, 1] -> ValueError
    # TODO: оценить все, оставить те, что удовлетворяют success >= min_success, latency <= max_latency_s, cost <= max_cost_rub
    # TODO: вернуть оценку с наименьшим cost_per_success_rub; при равенстве — с меньшим agents_count, затем первую по порядку;
    #       подходящих нет -> None
    ...


def split_reasons(
    subtask: SubtaskProfile,
    *,
    context_threshold_tokens: int = DEFAULT_CONTEXT_THRESHOLD_TOKENS,
) -> tuple[str, ...]:
    # TODO: context_threshold_tokens < 1 -> ValueError
    # TODO: причины в порядке REASON_PERMISSIONS, REASON_CONTEXT, REASON_PARALLEL, REASON_MODEL:
    #       PERMISSIONS — needs_restricted_access; CONTEXT — context_tokens >= порога и не main_needs_raw_context;
    #       PARALLEL — independent и latency_critical; MODEL — needs_other_model
    # TODO: пустой кортеж означает «оставить в основном агенте»
    ...
