from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import pytest

from app.agents.graph_guards import OUTCOME_DEGRADED, LoopLimits, required_recursion_limit
from app.agents.graph_testing import (
    FakeAgentModel,
    FakeLLM,
    FakeTools,
    GoldenCase,
    GraphTrajectory,
    RecordingAgentModel,
    RecordingLLM,
    RecordingTools,
    ReplayResult,
    ScriptExhaustedError,
    TrajectoryRules,
    assert_invariants,
    golden_paths,
    load_golden,
    record,
    replay,
    rules_from_dict,
    rules_from_limits,
    thread_config,
    time_travel,
    verify_fakes,
)
from app.agents.loop import ModelTurn
from app.agents.support_graph import (
    NODE_CHECK,
    NODE_CLASSIFY,
    OUTCOME_ANSWERED,
    OUTCOME_ESCALATED,
    AgentLoopDeps,
    SupportConfig,
    SupportDeps,
    build_support_graph,
    run_support,
)
from app.rag.retriever import RetrievedChunk
from app.structured.contract import ContractValidationError, ParseError

FIXTURES_DIR = Path(__file__).parent / "fixtures" / "agents"

GOOD_ANSWER = json.dumps({"answer": "Заказ 42 отправлен, возврат оформляется за 5 дней.", "sources": ["kb/refunds.md"]}, ensure_ascii=False)
BAD_ANSWER = "это не JSON"

DEFAULT_SETUP: dict[str, Any] = {
    "intent": "refund",
    "chunks": [{"source": "kb/refunds.md", "text": "Возврат за 5 дней", "score": 0.9}],
    "limits": None,
    "agent": False,
}


# --------------------------------------------------------------------------
# Сборка графа из описания сценария (setup). Здесь нет сети: всё снаружи графа — fake или replay.
# --------------------------------------------------------------------------


class FakeClassifier:
    def __init__(self, intent: str):
        self.intent = intent

    def predict(self, text: str) -> Any:
        return SimpleNamespace(intent=self.intent, complexity="simple")


class FakeRetriever:
    def __init__(self, chunks: Sequence[RetrievedChunk]):
        self.chunks = list(chunks)

    def retrieve(self, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        return list(self.chunks)


class MiniContract:
    contract_id = "support_answer@1"

    def parse(self, raw_text: str) -> Any:
        try:
            return json.loads(raw_text.strip())
        except ValueError as exc:
            raise ParseError(f"not json: {exc}") from exc

    def validate(self, data: Any) -> Any:
        errors = []
        if not isinstance(data, dict) or not str(data.get("answer", "")).strip():
            errors.append("answer: required")
        if not isinstance(data, dict) or not isinstance(data.get("sources"), list):
            errors.append("sources: must be a list")
        if errors:
            raise ContractValidationError("invalid answer", errors)
        return data


def limits_of(setup: Mapping[str, Any]) -> LoopLimits | None:
    raw = setup.get("limits")
    return LoopLimits(**raw) if raw else None


def build_graph(setup: Mapping[str, Any], *, llm: Any, agent_model: Any, tools: Any, checkpointer: Any = None):
    chunks = [RetrievedChunk(text=c["text"], source=c["source"], score=c["score"]) for c in setup.get("chunks", [])]
    deps = SupportDeps(
        classifier=FakeClassifier(setup.get("intent", "refund")),
        retrievers={"kb": FakeRetriever(chunks)},
        llm=llm,
        contract=MiniContract(),
        config=SupportConfig(),
    )
    agent = AgentLoopDeps(model=agent_model, tools=tools) if setup.get("agent") else None
    return build_support_graph(deps, agent=agent, limits=limits_of(setup), checkpointer=checkpointer)


def run_graph(setup: Mapping[str, Any], question: str, *, llm: Any, agent_model: Any, tools: Any) -> Mapping[str, Any]:
    graph = build_graph(setup, llm=llm, agent_model=agent_model, tools=tools)
    limits = limits_of(setup)
    config = {"recursion_limit": required_recursion_limit(limits, with_agent=bool(setup.get("agent")))} if limits else None
    return run_support(graph, question, config=config)


def draft_case(
    name: str,
    setup: Mapping[str, Any],
    question: str,
    *,
    llm: Sequence[Any] = (),
    agent: Sequence[Any] = (),
    tools: Mapping[str, Any] | None = None,
    description: str = "",
) -> dict[str, Any]:
    """Черновик золотой фикстуры: прогоняет сценарий на fake-моделях и записывает траекторию.

    Это ЧЕРНОВИК. Перед сохранением сверьте trace, исход и счётчики со спецификацией графа: золотой тест,
    записанный с бага, закрепляет баг."""

    def run(log):
        return run_graph(
            setup,
            question,
            llm=RecordingLLM(FakeLLM(llm), log),
            agent_model=RecordingAgentModel(FakeAgentModel(agent), log),
            tools=RecordingTools(FakeTools(tools or {}), log),
        )

    trajectory = record(question, run)
    return GoldenCase(name, description, setup, trajectory).to_dict()


def replay_case(case: GoldenCase) -> ReplayResult:
    """Проигрывает записанную траекторию через ТЕКУЩИЙ граф: модели и инструменты отдают записанное."""
    return replay(
        case.trajectory,
        lambda kit: run_graph(case.setup, case.trajectory.question, llm=kit.llm, agent_model=kit.agent_model, tools=kit.tools),
    )


# --------------------------------------------------------------------------
# Золотые траектории: tests/fixtures/agents/*.json
# --------------------------------------------------------------------------

PATHS = golden_paths(FIXTURES_DIR)
CASES = [load_golden(p) for p in PATHS]
IDS = [p.stem for p in PATHS]

# Инварианты, общие для ВСЕХ сценариев графа поддержки.
COMMON_RULES = TrajectoryRules(
    required_nodes=(NODE_CLASSIFY,),
    node_order=((NODE_CLASSIFY, "escalate"), (NODE_CLASSIFY, NODE_CHECK)),
    allowed_outcomes=frozenset({OUTCOME_ANSWERED, OUTCOME_ESCALATED, OUTCOME_DEGRADED}),
)


@pytest.mark.unit
class TestGoldenSet:
    def test_fixtures_are_present(self):
        assert len(CASES) >= 5, "в tests/fixtures/agents должно быть не меньше пяти сценариев"

    def test_names_match_file_names(self):
        assert [c.name for c in CASES] == IDS

    def test_scenarios_cover_all_outcomes(self):
        outcomes = {c.trajectory.outcome for c in CASES}
        assert {OUTCOME_ANSWERED, OUTCOME_ESCALATED, OUTCOME_DEGRADED} <= outcomes, (
            f"не хватает исходов: {sorted({OUTCOME_ANSWERED, OUTCOME_ESCALATED, OUTCOME_DEGRADED} - outcomes)}; "
            "добавьте фикстуру деградированного сценария (задание 2)"
        )

    def test_scenarios_cover_both_graph_modes(self):
        modes = {bool(c.setup.get("agent")) for c in CASES}
        assert modes == {True, False}

    def test_fixtures_have_no_obvious_personal_data(self):
        email = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
        phone = re.compile(r"\+?\d[\d\s\-()]{9,}\d")
        for path in PATHS:
            text = path.read_text(encoding="utf-8")
            assert not email.search(text), f"{path.name}: похоже на e-mail"
            assert not phone.search(text), f"{path.name}: похоже на телефон"

    def test_every_fixture_is_a_valid_trajectory(self):
        for case in CASES:
            assert GraphTrajectory.from_json(case.trajectory.to_json()) == case.trajectory


@pytest.mark.unit
@pytest.mark.parametrize("case", CASES, ids=IDS)
class TestGoldenReplay:
    def test_route_and_counters_match_recording(self, case: GoldenCase):
        result = replay_case(case)
        assert result.ok, "\n".join([*result.differences, *result.problems])

    def test_replay_is_deterministic(self, case: GoldenCase):
        first, second = replay_case(case), replay_case(case)
        assert dict(first.state) == dict(second.state)

    def test_common_invariants(self, case: GoldenCase):
        assert_invariants(case.trajectory, COMMON_RULES)

    def test_scenario_invariants(self, case: GoldenCase):
        limits = limits_of(case.setup)
        if limits is not None:
            assert_invariants(case.trajectory, rules_from_limits(limits))
        if case.rules:
            assert_invariants(case.trajectory, rules_from_dict(case.rules))


def case_named(name: str) -> GoldenCase:
    return next(c for c in CASES if c.name == name)


@pytest.mark.unit
class TestGoldenSetCatchesRegressions:
    """Золотые тесты нужны, чтобы ловить изменения маршрута. Проверяем, что они их действительно ловят."""

    def test_changed_classifier_decision_is_a_trace_difference(self):
        case = case_named("answered_refund")
        changed = GoldenCase(case.name, case.description, {**case.setup, "intent": "legal"}, case.trajectory)
        result = replay_case(changed)
        assert not result.ok
        assert result.differences[0].startswith("trace:")
        assert any(d.startswith("outcome:") for d in result.differences)

    def test_lower_rewrite_limit_changes_the_route(self):
        case = case_named("answered_after_rewrite")
        tighter = {**case.setup, "limits": {**case.setup["limits"], "max_rewrites": 0}}
        result = replay_case(GoldenCase(case.name, case.description, tighter, case.trajectory))
        assert not result.ok
        assert result.state["outcome"] == OUTCOME_DEGRADED

    def test_graph_that_asks_for_something_not_recorded_fails_loudly(self):
        case = case_named("agent_order_status")
        without_agent = {**case.setup, "agent": False}
        # граф пошёл по другому пути (generate вместо агента) и запросил ответ LLM, которого в записи нет
        with pytest.raises(ScriptExhaustedError):
            replay_case(GoldenCase(case.name, case.description, without_agent, case.trajectory))


# --------------------------------------------------------------------------
# Time travel на настоящем графе поддержки
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestTimeTravelOnSupportGraph:
    def setup_graph(self, llm_script: Sequence[Any]):
        from langgraph.checkpoint.memory import InMemorySaver

        llm = FakeLLM(llm_script)
        graph = build_graph(DEFAULT_SETUP, llm=llm, agent_model=FakeAgentModel([]), tools=FakeTools(), checkpointer=InMemorySaver())
        return graph, llm

    def test_changed_intent_sends_the_same_run_to_escalation_without_model_calls(self):
        graph, llm = self.setup_graph([GOOD_ANSWER])
        config = thread_config("t-intent")
        first = run_support(graph, "Как вернуть товар?", config=config)
        assert first["outcome"] == OUTCOME_ANSWERED and len(llm.requests) == 1

        forked = time_travel(graph, config, before_node="classify", update={"intent": "legal"}, as_node="classify")
        assert forked["outcome"] == OUTCOME_ESCALATED
        assert forked["trace"] == ["escalate"]
        assert len(llm.requests) == 1  # ветка не дошла до generate
        verify_fakes(llm)

    def test_replaying_from_generate_calls_the_model_again(self):
        graph, llm = self.setup_graph([BAD_ANSWER, GOOD_ANSWER])
        config = thread_config("t-generate")
        first = run_support(graph, "Как вернуть товар?", config=config)
        assert first["outcome"] == OUTCOME_ESCALATED  # без лимитов плохой ответ ведёт к эскалации

        again = time_travel(graph, config, before_node="generate")
        assert again["outcome"] == OUTCOME_ANSWERED
        assert len(llm.requests) == 2  # узлы после checkpoint-а выполняются заново, вызов модели тоже
        verify_fakes(llm)
