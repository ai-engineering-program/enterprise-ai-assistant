import math

import pytest

from app.agents.multi.topology import (
    DEFAULT_CONTEXT_THRESHOLD_TOKENS,
    REASON_CONTEXT,
    REASON_MODEL,
    REASON_PARALLEL,
    REASON_PERMISSIONS,
    TOPOLOGIES,
    TOPOLOGY_INFO,
    TOPOLOGY_PEER,
    TOPOLOGY_PIPELINE,
    TOPOLOGY_SINGLE,
    TOPOLOGY_SUPERVISOR,
    AgentSpec,
    HandoffSpec,
    Stage,
    SubtaskProfile,
    Topology,
    agent_profile,
    at_least_k,
    choose_topology,
    estimate_topology,
    peer_to_peer,
    pipeline,
    single_agent,
    split_reasons,
    supervisor_workers,
)
from app.agents.reliability import AgentRunModel, StepModel, estimate_agent, step_outcome


def agent(name="a", p=1.0, finish=1.0, max_steps=1, cost=1.0, latency=2.0, growth=0.0, attempts=1) -> AgentSpec:
    step = StepModel(name, p, cost, attempts=attempts)
    return AgentSpec(name, AgentRunModel(step, finish, max_steps, growth), latency_per_call_s=latency)


def sure(name, cost=1.0, latency=2.0) -> AgentSpec:
    """Детерминированный агент: один вызов, всегда успех."""
    return agent(name, cost=cost, latency=latency)


def coin(name, p=0.5, cost=1.0, latency=2.0) -> AgentSpec:
    """Один вызов, успех с вероятностью p."""
    return agent(name, p=p, cost=cost, latency=latency)


NO_HANDOFF = HandoffSpec(reliability=1.0, cost_rub=0.0, latency_s=0.0)


# --- описание и валидация -------------------------------------------------------------------


@pytest.mark.unit
class TestDescriptions:
    def test_topology_catalog_is_complete(self):
        assert set(TOPOLOGIES) == {TOPOLOGY_SINGLE, TOPOLOGY_SUPERVISOR, TOPOLOGY_PIPELINE, TOPOLOGY_PEER}
        assert set(TOPOLOGY_INFO) == set(TOPOLOGIES)
        assert all(info.main_risk for info in TOPOLOGY_INFO.values())

    def test_agent_spec_validation(self):
        run = AgentRunModel(StepModel("s", 0.9, 1.0), 0.5, 5)
        with pytest.raises(ValueError):
            AgentSpec("", run)
        with pytest.raises(ValueError):
            AgentSpec("a", run, latency_per_call_s=-1.0)
        assert AgentSpec("a", run).latency_per_call_s == 2.0

    def test_handoff_validation(self):
        for kwargs in ({"reliability": 1.1}, {"reliability": -0.1}, {"cost_rub": -1.0}, {"latency_s": -1.0}):
            with pytest.raises(ValueError):
                HandoffSpec(**kwargs)
        assert HandoffSpec().reliability == 0.98

    def test_stage_validation(self):
        a = sure("a")
        with pytest.raises(ValueError):
            Stage("", (a,))
        with pytest.raises(ValueError):
            Stage("s", ())
        with pytest.raises(ValueError):
            Stage("s", (a,), fan_in=0)
        with pytest.raises(ValueError):
            Stage("s", (a, a), min_success=0)
        with pytest.raises(ValueError):
            Stage("s", (a, a), min_success=3)

    def test_stage_required_and_redundant(self):
        a, b, c = sure("a"), sure("b"), sure("c")
        assert Stage("s", (a, b, c)).required == 3
        assert Stage("s", (a, b, c)).redundant is False
        assert Stage("s", (a, b, c), min_success=2).required == 2
        assert Stage("s", (a, b, c), min_success=2).redundant is True
        assert Stage("s", (a, b, c), min_success=3).redundant is False

    def test_topology_validation(self):
        stage = Stage("s", (sure("a"),))
        with pytest.raises(ValueError):
            Topology("swarm", "x", (stage,))
        with pytest.raises(ValueError):
            Topology(TOPOLOGY_SINGLE, "", (stage,))
        with pytest.raises(ValueError):
            Topology(TOPOLOGY_SINGLE, "x", ())

    def test_subtask_profile_validation(self):
        with pytest.raises(ValueError):
            SubtaskProfile("x", context_tokens=-1)


@pytest.mark.unit
class TestAtLeastK:
    def test_two_coins(self):
        assert at_least_k([0.5, 0.5], 1) == pytest.approx(0.75)
        assert at_least_k([0.5, 0.5], 2) == pytest.approx(0.25)

    def test_all_required_is_product(self):
        assert at_least_k([0.9, 0.8, 0.7], 3) == pytest.approx(0.9 * 0.8 * 0.7)

    def test_two_of_three(self):
        # 3 * 0.9^2 * 0.1 + 0.9^3
        assert at_least_k([0.9, 0.9, 0.9], 2) == pytest.approx(0.972)

    def test_different_probabilities(self):
        # P(>=1) = 1 - (1-0.5)(1-0.2)
        assert at_least_k([0.5, 0.2], 1) == pytest.approx(0.6)

    def test_bad_arguments(self):
        for probs, k in (([], 1), ([0.5], 0), ([0.5], 2), ([1.2], 1), ([-0.1, 0.5], 1)):
            with pytest.raises(ValueError):
                at_least_k(probs, k)


# --- профиль агента -------------------------------------------------------------------------


@pytest.mark.unit
class TestAgentProfile:
    def test_deterministic_agent(self):
        pr = agent_profile(sure("a", cost=0.7, latency=3.0))
        assert pr.name == "a"
        assert pr.success_probability == pytest.approx(1.0)
        assert pr.expected_calls == pytest.approx(1.0)
        assert pr.expected_cost_rub == pytest.approx(0.7)
        assert pr.expected_latency_s == pytest.approx(3.0)

    def test_matches_reliability_module(self):
        a = agent("loop", p=0.95, finish=0.2, max_steps=12, cost=0.8, growth=0.05, latency=1.6)
        est = estimate_agent(a.run)
        pr = agent_profile(a)
        assert pr.success_probability == pytest.approx(est.success_probability)
        assert pr.expected_cost_rub == pytest.approx(est.expected_cost_rub)
        assert pr.expected_calls == pytest.approx(est.expected_steps)
        assert pr.expected_latency_s == pytest.approx(est.expected_steps * 1.6)

    def test_retries_count_as_calls(self):
        a = agent("r", p=0.9, attempts=2, cost=1.0, latency=2.0)
        o = step_outcome(a.run.step)
        pr = agent_profile(a)
        assert pr.expected_calls == pytest.approx(o.expected_attempts)
        assert pr.expected_calls == pytest.approx(1.1)
        assert pr.expected_latency_s == pytest.approx(2.2)


# --- конструкторы топологий -----------------------------------------------------------------


@pytest.mark.unit
class TestBuilders:
    def test_single_agent(self):
        t = single_agent(sure("solo"))
        assert t.kind == TOPOLOGY_SINGLE
        assert t.name == "solo"
        assert [s.name for s in t.stages] == ["solo"]
        assert t.messages == 0
        assert len(t.agents) == 1
        assert single_agent(sure("solo"), name="support").name == "support"

    def test_supervisor_parallel(self):
        sup = sure("sup")
        t = supervisor_workers(sup, [sure("w1"), sure("w2"), sure("w3")], min_workers=2)
        assert t.kind == TOPOLOGY_SUPERVISOR
        assert [s.name for s in t.stages] == ["plan", "workers", "synthesize"]
        assert t.stages[1].min_success == 2
        assert t.stages[1].required == 2
        assert t.stages[2].fan_in == 3
        assert t.stages[2].agents[0].name == "sup"
        assert [a.name for a in t.agents] == ["sup", "w1", "w2", "w3"]
        assert t.messages == 3 + 3

    def test_supervisor_sequential(self):
        t = supervisor_workers(sure("sup"), [sure("w1"), sure("w2")], parallel=False)
        assert [s.name for s in t.stages] == ["plan", "worker:w1", "worker:w2", "synthesize"]
        assert t.stages[-1].fan_in == 2
        assert t.messages == 1 + 1 + 2

    def test_supervisor_with_separate_synthesizer(self):
        t = supervisor_workers(sure("sup"), [sure("w1")], synthesizer=sure("writer"))
        assert t.stages[-1].agents[0].name == "writer"
        assert len(t.agents) == 3

    def test_supervisor_errors(self):
        with pytest.raises(ValueError):
            supervisor_workers(sure("sup"), [])
        with pytest.raises(ValueError):
            supervisor_workers(sure("sup"), [sure("w1"), sure("w2")], parallel=False, min_workers=1)

    def test_pipeline(self):
        t = pipeline([sure("a"), sure("b"), sure("c")], handoff=NO_HANDOFF)
        assert t.kind == TOPOLOGY_PIPELINE
        assert [s.name for s in t.stages] == ["a", "b", "c"]
        assert all(s.fan_in == 1 for s in t.stages)
        assert t.messages == 2
        assert t.handoff == NO_HANDOFF
        with pytest.raises(ValueError):
            pipeline([])

    def test_peer_to_peer(self):
        t = peer_to_peer([sure("a"), sure("b"), sure("c")], rounds=3)
        assert t.kind == TOPOLOGY_PEER
        assert [s.name for s in t.stages] == ["round_1", "round_2", "round_3"]
        assert [s.fan_in for s in t.stages][1:] == [2, 2]
        assert all(len(s.agents) == 3 for s in t.stages)
        assert t.messages == 2 * 3 * 2
        assert len(t.agents) == 3

    def test_peer_to_peer_errors(self):
        with pytest.raises(ValueError):
            peer_to_peer([sure("a")])
        with pytest.raises(ValueError):
            peer_to_peer([sure("a"), sure("b")], rounds=0)

    def test_messages_grow_quadratically_with_agents(self):
        def msgs(n):
            return peer_to_peer([sure(f"a{i}") for i in range(n)], rounds=2).messages

        assert msgs(3) == 3 * 2
        assert msgs(5) == 5 * 4
        assert msgs(5) / msgs(3) > 3


# --- оценка топологий -----------------------------------------------------------------------


@pytest.mark.unit
class TestEstimateSingle:
    def test_deterministic(self):
        e = estimate_topology(single_agent(sure("a", cost=0.7, latency=3.0)))
        assert e.kind == TOPOLOGY_SINGLE
        assert e.agents_count == 1
        assert e.messages == 0
        assert e.success_probability == pytest.approx(1.0)
        assert e.expected_llm_calls == pytest.approx(1.0)
        assert e.expected_cost_rub == pytest.approx(0.7)
        assert e.critical_path_latency_s == pytest.approx(3.0)
        assert e.cost_per_success_rub == pytest.approx(0.7)

    def test_matches_estimate_agent(self):
        a = agent("loop", p=0.95, finish=0.2, max_steps=12, cost=0.8, growth=0.05, latency=1.6)
        est = estimate_agent(a.run)
        e = estimate_topology(single_agent(a))
        assert e.success_probability == pytest.approx(est.success_probability)
        assert e.expected_cost_rub == pytest.approx(est.expected_cost_rub)
        assert e.expected_llm_calls == pytest.approx(est.expected_steps)
        assert e.critical_path_latency_s == pytest.approx(est.expected_steps * 1.6)
        assert e.stages[0].critical_agent == "loop"

    def test_zero_success_gives_infinite_cost_per_success(self):
        e = estimate_topology(single_agent(agent("bad", p=0.0)))
        assert e.success_probability == 0.0
        assert e.cost_per_success_rub == math.inf


@pytest.mark.unit
class TestEstimateComposition:
    def test_pipeline_latency_cost_and_calls_add_up(self):
        h = HandoffSpec(reliability=1.0, cost_rub=0.1, latency_s=0.5)
        t = pipeline([sure("a", cost=1.0, latency=2.0), sure("b", cost=2.0, latency=3.0), sure("c", cost=3.0, latency=4.0)], handoff=h)
        e = estimate_topology(t)
        assert e.success_probability == pytest.approx(1.0)
        assert e.expected_llm_calls == pytest.approx(3.0)
        assert e.expected_cost_rub == pytest.approx(1.0 + 2.0 + 3.0 + 2 * 0.1)
        assert e.critical_path_latency_s == pytest.approx(2.0 + 3.0 + 4.0 + 2 * 0.5)
        assert e.messages == 2

    def test_first_stage_has_no_handoff(self):
        h = HandoffSpec(reliability=0.5, cost_rub=1.0, latency_s=1.0)
        e = estimate_topology(single_agent(sure("a")))
        assert e.success_probability == pytest.approx(1.0)
        e2 = estimate_topology(Topology(TOPOLOGY_SINGLE, "x", (Stage("a", (sure("a"),)),), handoff=h))
        assert e2.success_probability == pytest.approx(1.0)
        assert e2.expected_cost_rub == pytest.approx(1.0)
        assert e2.critical_path_latency_s == pytest.approx(2.0)

    def test_pipeline_success_is_product_with_handoffs(self):
        h = HandoffSpec(reliability=0.95)
        t = pipeline([coin("a", 0.9), coin("b", 0.9), coin("c", 0.9)], handoff=h)
        e = estimate_topology(t)
        assert e.success_probability == pytest.approx(0.9 * (0.9 * 0.95) ** 2)

    def test_failed_runs_stop_early(self):
        # второй агент запускается только в половине прогонов
        t = pipeline([coin("a", 0.5, cost=1.0), sure("b", cost=1.0)], handoff=NO_HANDOFF)
        e = estimate_topology(t)
        assert e.expected_llm_calls == pytest.approx(1.0 + 0.5)
        assert e.expected_cost_rub == pytest.approx(1.0 + 0.5)
        assert e.success_probability == pytest.approx(0.5)
        assert e.cost_per_success_rub == pytest.approx(3.0)

    def test_parallel_workers_latency_is_max(self):
        t = supervisor_workers(sure("sup", latency=2.0), [sure("w1", latency=3.0), sure("w2", latency=5.0)], handoff=NO_HANDOFF)
        e = estimate_topology(t)
        assert e.critical_path_latency_s == pytest.approx(2.0 + 5.0 + 2.0)
        workers = e.stages[1]
        assert workers.latency_s == pytest.approx(5.0)
        assert workers.critical_agent == "w2"
        assert workers.expected_calls == pytest.approx(2.0)

    def test_sequential_workers_latency_is_sum(self):
        t = supervisor_workers(
            sure("sup", latency=2.0), [sure("w1", latency=3.0), sure("w2", latency=5.0)], parallel=False, handoff=NO_HANDOFF
        )
        e = estimate_topology(t)
        assert e.critical_path_latency_s == pytest.approx(2.0 + 3.0 + 5.0 + 2.0)

    def test_parallel_and_sequential_differ_in_latency_and_cost(self):
        ws = [coin("w1", 0.9, latency=3.0), coin("w2", 0.8, latency=5.0)]
        h = HandoffSpec(0.97, 0.1, 0.4)
        par = estimate_topology(supervisor_workers(sure("sup"), ws, handoff=h))
        seq = estimate_topology(supervisor_workers(sure("sup"), ws, parallel=False, handoff=h))
        assert par.success_probability == pytest.approx(seq.success_probability)
        # параллельные воркеры стартуют все сразу и платят за всех; последовательные не запускаются после сбоя предыдущего
        assert par.expected_cost_rub > seq.expected_cost_rub
        assert par.expected_llm_calls > seq.expected_llm_calls
        assert par.critical_path_latency_s < seq.critical_path_latency_s

    def test_handoff_latency_counts_once_per_parallel_stage(self):
        h = HandoffSpec(reliability=1.0, cost_rub=0.0, latency_s=1.0)
        t = supervisor_workers(sure("sup", latency=2.0), [sure("w1", latency=3.0), sure("w2", latency=3.0)], handoff=h)
        e = estimate_topology(t)
        # plan 2 + (workers: 3 + 1) + (synthesize: 2 + 1)
        assert e.critical_path_latency_s == pytest.approx(9.0)

    def test_handoff_cost_scales_with_fan_in(self):
        h = HandoffSpec(reliability=1.0, cost_rub=0.5, latency_s=0.0)
        t = supervisor_workers(sure("sup", cost=1.0), [sure("w1", cost=1.0), sure("w2", cost=1.0)], handoff=h)
        e = estimate_topology(t)
        # агентов 4 вызова по 1 ₽ + 2 сообщения воркерам + 2 сообщения в сборку
        assert e.expected_cost_rub == pytest.approx(4.0 + 4 * 0.5)
        assert e.messages == 4

    def test_handoff_loss_lowers_success(self):
        ws = [sure("w1"), sure("w2")]
        good = estimate_topology(supervisor_workers(sure("sup"), ws, handoff=HandoffSpec(1.0)))
        lossy = estimate_topology(supervisor_workers(sure("sup"), ws, handoff=HandoffSpec(0.9)))
        # воркеры: 0.9 каждый (оба нужны) = 0.81; сборка получает 2 сообщения: 0.81
        assert good.success_probability == pytest.approx(1.0)
        assert lossy.success_probability == pytest.approx(0.81 * 0.81)

    def test_min_workers_adds_redundancy(self):
        ws = [coin("w1", 0.8), coin("w2", 0.8), coin("w3", 0.8)]
        strict = estimate_topology(supervisor_workers(sure("sup"), ws, handoff=NO_HANDOFF))
        tolerant = estimate_topology(supervisor_workers(sure("sup"), ws, min_workers=2, handoff=NO_HANDOFF))
        assert strict.success_probability == pytest.approx(0.8**3)
        assert tolerant.success_probability == pytest.approx(3 * 0.8**2 * 0.2 + 0.8**3)
        # сборка запускается чаще, поэтому и стоит чуть больше; но воркеры платятся в обоих вариантах
        assert tolerant.expected_cost_rub > strict.expected_cost_rub
        assert tolerant.expected_llm_calls > strict.expected_llm_calls

    def test_peer_to_peer_grows_with_rounds_and_agents(self):
        def est(n, rounds):
            return estimate_topology(peer_to_peer([sure(f"a{i}") for i in range(n)], rounds=rounds, handoff=NO_HANDOFF))

        assert est(3, 2).expected_llm_calls == pytest.approx(6.0)
        assert est(3, 3).expected_llm_calls == pytest.approx(9.0)
        assert est(5, 2).expected_llm_calls == pytest.approx(10.0)
        # раунд параллелен: задержка = раунды * max
        assert est(5, 2).critical_path_latency_s == pytest.approx(4.0)

    def test_inputs_are_not_mutated(self):
        t = supervisor_workers(sure("sup"), [coin("w1"), coin("w2")])
        before = repr(t)
        estimate_topology(t)
        estimate_topology(t)
        assert repr(t) == before


@pytest.mark.unit
class TestFailurePoints:
    def test_probabilities_add_up_to_failure(self):
        t = pipeline([coin("a", 0.9), coin("b", 0.8), coin("c", 0.95)], handoff=HandoffSpec(0.97))
        e = estimate_topology(t)
        total = sum(fp.fail_probability for fp in e.failure_points)
        assert total == pytest.approx(1.0 - e.success_probability)
        assert sum(fp.share for fp in e.failure_points) == pytest.approx(1.0)

    def test_sorted_and_weakest_stage(self):
        t = pipeline([coin("a", 0.95), coin("b", 0.6), coin("c", 0.9)], handoff=NO_HANDOFF)
        e = estimate_topology(t)
        probs = [fp.fail_probability for fp in e.failure_points]
        assert probs == sorted(probs, reverse=True)
        assert e.weakest_stage == "b"
        by_stage = {fp.stage: fp for fp in e.failure_points}
        assert by_stage["a"].fail_probability == pytest.approx(0.05)
        # b запускается в 95% прогонов и падает в 40% из них
        assert by_stage["b"].fail_probability == pytest.approx(0.95 * 0.4)
        assert by_stage["c"].fail_probability == pytest.approx(0.95 * 0.6 * 0.1)

    def test_redundant_flag_and_agents(self):
        t = supervisor_workers(sure("sup"), [coin("w1"), coin("w2"), coin("w3")], min_workers=2, handoff=NO_HANDOFF)
        e = estimate_topology(t)
        by_stage = {fp.stage: fp for fp in e.failure_points}
        assert by_stage["workers"].redundant is True
        assert by_stage["workers"].agents == ("w1", "w2", "w3")
        assert by_stage["plan"].redundant is False
        assert by_stage["plan"].agents == ("sup",)

    def test_no_failures_means_zero_shares(self):
        e = estimate_topology(pipeline([sure("a"), sure("b")], handoff=NO_HANDOFF))
        assert all(fp.fail_probability == pytest.approx(0.0) for fp in e.failure_points)
        assert all(fp.share == 0.0 for fp in e.failure_points)

    def test_supervisor_is_a_single_point_of_failure(self):
        t = supervisor_workers(sure("sup"), [sure("w1"), sure("w2")], handoff=NO_HANDOFF)
        e = estimate_topology(t)
        singles = [fp.stage for fp in e.failure_points if len(fp.agents) == 1 and not fp.redundant]
        assert set(singles) == {"plan", "synthesize"}


@pytest.mark.unit
class TestCompareScenarios:
    """Контрольные сравнения из урока: нужны ли несколько агентов."""

    H = HandoffSpec(reliability=0.99, cost_rub=0.3, latency_s=0.3)

    def run(self, name, p=0.97, finish=0.5, max_steps=12, cost=0.8, growth=0.0):
        return agent(name, p=p, finish=finish, max_steps=max_steps, cost=cost, growth=growth, latency=1.6)

    def test_split_without_reason_costs_more_and_slows_down(self):
        single = estimate_topology(single_agent(self.run("single", finish=0.2, growth=0.05)))
        five = estimate_topology(
            pipeline(
                [self.run(n, finish=f) for n, f in (("planner", 0.7), ("researcher", 0.4), ("analyst", 0.5), ("writer", 0.7), ("critic", 0.7))],
                handoff=HandoffSpec(0.97, 0.3, 0.3),
            )
        )
        assert five.expected_llm_calls > single.expected_llm_calls
        assert five.critical_path_latency_s > 2 * single.critical_path_latency_s
        assert five.cost_per_success_rub > 1.5 * single.cost_per_success_rub
        assert five.success_probability < single.success_probability

    def test_parallel_specialists_beat_overloaded_single_agent(self):
        single = estimate_topology(single_agent(self.run("single", p=0.94, finish=0.07, max_steps=30, growth=0.06)))
        sup = self.run("supervisor", p=0.98, finish=0.8, max_steps=4)
        workers = [self.run(n, p=0.98, finish=0.35, max_steps=10, growth=0.02) for n in ("crm", "jira", "wiki")]
        team = estimate_topology(supervisor_workers(sup, workers, handoff=self.H))
        assert team.critical_path_latency_s < single.critical_path_latency_s
        assert team.success_probability > single.success_probability
        assert team.cost_per_success_rub < single.cost_per_success_rub
        assert team.expected_llm_calls > single.expected_llm_calls


@pytest.mark.unit
class TestChooseTopology:
    def candidates(self):
        solo = single_agent(coin("solo", 0.8, cost=1.0, latency=6.0), name="solo")
        team = supervisor_workers(sure("sup", cost=0.5, latency=1.0), [sure("w1", cost=0.5), sure("w2", cost=0.5)], handoff=NO_HANDOFF, name="team")
        return [solo, team]

    def test_cheapest_per_success_wins(self):
        best = choose_topology(self.candidates(), min_success=0.0)
        # solo: 1.0 / 0.8 = 1.25; team: 2.0 / 1.0 = 2.0
        assert best is not None and best.name == "solo"

    def test_success_threshold_filters(self):
        best = choose_topology(self.candidates(), min_success=0.95)
        assert best is not None and best.name == "team"

    def test_latency_and_cost_limits(self):
        assert choose_topology(self.candidates(), min_success=0.0, max_latency_s=4.5).name == "team"
        assert choose_topology(self.candidates(), min_success=0.0, max_cost_rub=1.0).name == "solo"

    def test_none_when_nothing_fits(self):
        assert choose_topology(self.candidates(), min_success=0.99, max_cost_rub=1.0) is None

    def test_tie_prefers_fewer_agents(self):
        a = pipeline([sure("a"), sure("b")], handoff=NO_HANDOFF, name="two")
        b = single_agent(agent("solo", cost=2.0, latency=2.0), name="one")
        best = choose_topology([a, b], min_success=0.5)
        assert best.name == "one"

    def test_validation(self):
        with pytest.raises(ValueError):
            choose_topology([], min_success=0.5)
        with pytest.raises(ValueError):
            choose_topology(self.candidates(), min_success=1.5)


@pytest.mark.unit
class TestSplitReasons:
    def test_nothing_to_split(self):
        assert split_reasons(SubtaskProfile("lookup")) == ()

    def test_permissions(self):
        assert split_reasons(SubtaskProfile("payments", needs_restricted_access=True)) == (REASON_PERMISSIONS,)

    def test_context_isolation_needs_big_context_and_no_raw_need(self):
        big = DEFAULT_CONTEXT_THRESHOLD_TOKENS
        assert split_reasons(SubtaskProfile("kb", context_tokens=big)) == (REASON_CONTEXT,)
        assert split_reasons(SubtaskProfile("kb", context_tokens=big - 1)) == ()
        assert split_reasons(SubtaskProfile("kb", context_tokens=big, main_needs_raw_context=True)) == ()

    def test_parallel_needs_independent_and_latency_critical(self):
        assert split_reasons(SubtaskProfile("crm", independent=True, latency_critical=True)) == (REASON_PARALLEL,)
        assert split_reasons(SubtaskProfile("crm", independent=True)) == ()
        assert split_reasons(SubtaskProfile("crm", latency_critical=True)) == ()

    def test_model_and_order(self):
        sub = SubtaskProfile(
            "all",
            independent=True,
            latency_critical=True,
            context_tokens=20000,
            needs_restricted_access=True,
            needs_other_model=True,
        )
        assert split_reasons(sub) == (REASON_PERMISSIONS, REASON_CONTEXT, REASON_PARALLEL, REASON_MODEL)

    def test_custom_threshold(self):
        sub = SubtaskProfile("kb", context_tokens=1000)
        assert split_reasons(sub, context_threshold_tokens=500) == (REASON_CONTEXT,)
        with pytest.raises(ValueError):
            split_reasons(sub, context_threshold_tokens=0)
