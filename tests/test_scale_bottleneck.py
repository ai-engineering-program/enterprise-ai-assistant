import copy
import math

import pytest

from app.observability.latency import ATTR_STAGE
from app.observability.tracing import Span, Trace
from app.scaling.bottleneck import (
    ATTR_WAIT_S,
    LIMITED_NONE,
    LIMITED_RATE,
    LIMITED_SLOTS,
    StageCapacity,
    StageProfile,
    TraceProfile,
    amdahl_ceiling,
    amdahl_speedup,
    analyze_capacity,
    erlang_c,
    expected_wait_s,
    forecast_scaling,
    profile_stages,
    rank_by_wait,
    scale_stage,
    scaling_roadmap,
    stage_limit_rps,
)


def sp(tid, sid, name, start, end, parent="root", stage=None, wait=None):
    attrs = {}
    if stage is not None:
        attrs[ATTR_STAGE] = stage
    if wait is not None:
        attrs[ATTR_WAIT_S] = wait
    return Span(name=name, trace_id=tid, span_id=sid, parent_id=parent,
                start_time=start, end_time=end, attributes=attrs)


def mk(tid, children, total=10.0, root_end="auto"):
    end = total if root_end == "auto" else root_end
    root = Span(name="request", trace_id=tid, span_id="root", parent_id=None,
                start_time=0.0, end_time=end)
    return Trace(tid, [root, *children])


def profile_of(*items):
    """Профиль без трейсов: (stage, visits, service[, wait])."""
    stages = []
    for item in items:
        stage, visits, service = item[:3]
        wait = item[3] if len(item) > 3 else 0.0
        stages.append(StageProfile(stage, 100, visits, service, wait, wait))
    return TraceProfile(100, 0, tuple(sorted(stages, key=lambda s: s.stage)))


def story_profile():
    return profile_of(
        ("crm_api", 0.8, 0.2), ("db_pool", 1.0, 3.0), ("embed", 1.0, 0.04),
        ("generate", 1.0, 6.0), ("rerank", 1.0, 0.35), ("vector_search", 1.0, 0.26),
    )


def story_caps():
    items = [
        StageCapacity("crm_api", 32, 18.0), StageCapacity("db_pool", 40),
        StageCapacity("embed", 8), StageCapacity("generate", 60),
        StageCapacity("rerank", 6), StageCapacity("vector_search", 3),
    ]
    return {c.stage: c for c in items}


# ---------------------------------------------------------------- задание 1

@pytest.mark.unit
class TestProfileStages:
    def test_basic_service_and_wait(self):
        trace = mk("t1", [
            sp("t1", "a", "db", 0.0, 1.0, wait=0.25),
            sp("t1", "b", "rerank", 1.0, 3.0, wait=1.0),
        ])
        profile = profile_stages([trace])
        assert profile.n_traces == 1 and profile.skipped == 0
        db = profile.stage("db")
        assert db.visits_per_request == 1.0
        assert db.service_s == pytest.approx(0.75)
        assert db.wait_s == pytest.approx(0.25)
        assert db.demand_s == pytest.approx(0.75)
        rr = profile.stage("rerank")
        assert rr.service_s == pytest.approx(1.0) and rr.wait_s == pytest.approx(1.0)
        assert rr.wait_share == pytest.approx(0.5)

    def test_wait_is_not_resource_holding(self):
        trace = mk("t1", [sp("t1", "a", "db", 0.0, 4.0, wait=3.0)])
        db = profile_stages([trace]).stage("db")
        assert db.demand_s == pytest.approx(1.0)

    def test_visits_are_averaged_over_all_traces(self):
        with_stage = mk("t1", [sp("t1", "a", "crm", 0.0, 1.0), sp("t1", "b", "crm", 2.0, 3.0)])
        without = mk("t2", [sp("t2", "a", "db", 0.0, 1.0)])
        profile = profile_stages([with_stage, without])
        crm = profile.stage("crm")
        assert crm.visits_per_request == pytest.approx(1.0)   # 2 визита / 2 трейса
        assert crm.traces_with == 1
        assert crm.service_s == pytest.approx(1.0)
        assert crm.demand_s == pytest.approx(1.0)
        assert profile.stage("db").visits_per_request == pytest.approx(0.5)

    def test_only_leaf_spans_count(self):
        trace = mk("t1", [
            sp("t1", "retr", "retrieval", 0.0, 3.0),
            sp("t1", "e", "embed", 0.0, 1.0, parent="retr"),
            sp("t1", "s", "search", 1.0, 3.0, parent="retr"),
        ])
        profile = profile_stages([trace])
        assert [s.stage for s in profile.stages] == ["embed", "search"]
        assert profile.stage("retrieval") is None

    def test_root_never_counts(self):
        trace = mk("t1", [])
        profile = profile_stages([trace])
        assert profile.n_traces == 1 and profile.stages == ()

    def test_stage_attribute_merges_spans(self):
        trace = mk("t1", [
            sp("t1", "a", "embed_1", 0.0, 0.5, stage="embed"),
            sp("t1", "b", "embed_2", 0.5, 1.5, stage="embed"),
        ])
        profile = profile_stages([trace])
        assert [s.stage for s in profile.stages] == ["embed"]
        embed = profile.stage("embed")
        assert embed.visits_per_request == 2.0
        assert embed.service_s == pytest.approx(0.75)
        assert embed.demand_s == pytest.approx(1.5)

    def test_wait_is_clamped_and_garbage_ignored(self):
        trace = mk("t1", [
            sp("t1", "a", "x", 0.0, 1.0, wait=5.0),        # больше длительности -> 1.0
            sp("t1", "b", "x", 1.0, 2.0, wait=-2.0),       # отрицательное -> 0
            sp("t1", "c", "x", 2.0, 3.0, wait="slow"),     # не число -> 0
            sp("t1", "d", "x", 3.0, 4.0, wait=True),       # bool -> 0
            sp("t1", "e", "x", 4.0, 5.0, wait=float("nan")),
        ])
        x = profile_stages([trace]).stage("x")
        assert x.visits_per_request == 5.0
        assert x.wait_s == pytest.approx(1.0 / 5)
        assert x.service_s == pytest.approx(4.0 / 5)

    def test_wait_p95_uses_linear_interpolation(self):
        children = [sp("t1", f"s{i}", "q", float(i), float(i) + 1.0, wait=0.1 * i) for i in range(11)]
        q = profile_stages([mk("t1", children, total=20.0)]).stage("q")
        # значения 0.0 .. 1.0 с шагом 0.1; p95 = 0.95
        assert q.wait_p95_s == pytest.approx(0.95)
        assert q.wait_s == pytest.approx(0.5)

    def test_unfinished_spans_and_incomplete_traces(self):
        good = mk("t1", [
            sp("t1", "a", "db", 0.0, 1.0),
            Span("db", "t1", "open", "root", 1.0, None),
        ])
        no_root_end = mk("t2", [sp("t2", "a", "db", 0.0, 1.0)], root_end=None)
        empty = Trace("t3", [])
        profile = profile_stages([good, no_root_end, empty])
        assert profile.n_traces == 1 and profile.skipped == 2
        assert profile.stage("db").visits_per_request == 1.0

    def test_no_complete_traces(self):
        with pytest.raises(ValueError):
            profile_stages([])
        with pytest.raises(ValueError):
            profile_stages([Trace("t", [])])

    def test_accepts_iterator_and_sorts_stages(self):
        traces = (mk(f"t{i}", [sp(f"t{i}", "a", "zeta", 0, 1), sp(f"t{i}", "b", "alpha", 1, 2)])
                  for i in range(3))
        profile = profile_stages(traces)
        assert profile.n_traces == 3
        assert [s.stage for s in profile.stages] == ["alpha", "zeta"]

    def test_does_not_mutate_traces(self):
        trace = mk("t1", [sp("t1", "a", "db", 0.0, 2.0, wait=0.5)])
        before = copy.deepcopy(trace)
        assert profile_stages([trace]).n_traces == 1
        assert trace == before


@pytest.mark.unit
class TestRankByWait:
    def test_orders_by_wait_per_request(self):
        profile = profile_of(("a", 1.0, 1.0, 0.5), ("b", 2.0, 1.0, 0.4), ("c", 1.0, 1.0, 0.0), ("d", 1.0, 1.0, 0.8))
        ranked = rank_by_wait(profile)
        assert [s.stage for s in ranked] == ["b", "d", "a"]   # 0.8 (b: 2*0.4), 0.8, 0.5; ничья b/d -> по имени

    def test_tie_broken_by_name_and_zero_excluded(self):
        profile = profile_of(("b", 1.0, 1.0, 0.3), ("a", 1.0, 1.0, 0.3), ("z", 1.0, 1.0))
        assert [s.stage for s in rank_by_wait(profile)] == ["a", "b"]
        assert rank_by_wait(profile_of(("z", 1.0, 1.0))) == []


@pytest.mark.unit
class TestStageLimit:
    def test_slots_limit(self):
        limit = stage_limit_rps(StageCapacity("generate", 60), StageProfile("generate", 10, 1.0, 6.0, 0.0, 0.0))
        assert limit.rps == pytest.approx(10.0) and limit.limited_by == LIMITED_SLOTS

    def test_visits_multiply_demand(self):
        limit = stage_limit_rps(StageCapacity("embed", 8), StageProfile("embed", 10, 2.0, 0.1, 0.0, 0.0))
        assert limit.rps == pytest.approx(8 / 0.2)

    def test_rate_limit_wins_when_lower(self):
        profile = StageProfile("crm", 10, 0.8, 0.2, 0.0, 0.0)
        limit = stage_limit_rps(StageCapacity("crm", 32, 18.0), profile)
        assert limit.rps == pytest.approx(22.5) and limit.limited_by == LIMITED_RATE
        slots_only = stage_limit_rps(StageCapacity("crm", 32), profile)
        assert slots_only.rps == pytest.approx(200.0) and slots_only.limited_by == LIMITED_SLOTS

    def test_rate_limit_not_binding(self):
        profile = StageProfile("crm", 10, 1.0, 1.0, 0.0, 0.0)
        limit = stage_limit_rps(StageCapacity("crm", 2, 100.0), profile)
        assert limit.rps == pytest.approx(2.0) and limit.limited_by == LIMITED_SLOTS

    def test_no_demand(self):
        profile = StageProfile("idle", 0, 0.0, 0.0, 0.0, 0.0)
        limit = stage_limit_rps(StageCapacity("idle", 4), profile)
        assert math.isinf(limit.rps) and limit.limited_by == LIMITED_NONE
        limited = stage_limit_rps(StageCapacity("idle", 4, 5.0), StageProfile("idle", 1, 0.5, 0.0, 0.0, 0.0))
        assert limited.rps == pytest.approx(10.0) and limited.limited_by == LIMITED_RATE


@pytest.mark.unit
class TestQueueMath:
    def test_erlang_c_known_values(self):
        assert erlang_c(1, 0.5) == pytest.approx(0.5)
        assert erlang_c(2, 1.0) == pytest.approx(1 / 3)
        assert erlang_c(3, 2.86) == pytest.approx(0.91312, abs=1e-4)
        assert erlang_c(10, 5.0) == pytest.approx(0.0361, abs=1e-3)

    def test_erlang_c_edges(self):
        assert erlang_c(4, 0.0) == 0.0
        assert erlang_c(4, 4.0) == 1.0
        assert erlang_c(4, 9.0) == 1.0
        with pytest.raises(ValueError):
            erlang_c(0, 1.0)
        with pytest.raises(ValueError):
            erlang_c(2, -0.1)
        with pytest.raises(ValueError):
            erlang_c(2, float("nan"))

    def test_erlang_c_large_pool_is_stable(self):
        value = erlang_c(500, 450.0)
        assert 0.0 < value < 1.0

    def test_expected_wait_mm1(self):
        # M/M/1: Wq = rho / (mu - lambda); lambda=5, mu=10 -> 0.1 с
        assert expected_wait_s(1, 5.0, 0.1) == pytest.approx(0.1)

    def test_expected_wait_grows_near_saturation(self):
        waits = [expected_wait_s(3, rps, 0.26) for rps in (9.0, 10.0, 11.0, 11.4)]
        assert waits == sorted(waits)
        assert expected_wait_s(3, 11.0, 0.26) == pytest.approx(1.6958, abs=1e-3)
        assert expected_wait_s(40, 13.0, 3.0) == pytest.approx(2.4627, abs=1e-3)

    def test_expected_wait_edges(self):
        assert expected_wait_s(3, 0.0, 0.26) == 0.0
        assert expected_wait_s(3, 5.0, 0.0) == 0.0
        assert math.isinf(expected_wait_s(3, 12.0, 0.25))   # a = 3.0 = servers
        assert math.isinf(expected_wait_s(3, 20.0, 0.25))
        with pytest.raises(ValueError):
            expected_wait_s(0, 1.0, 1.0)
        with pytest.raises(ValueError):
            expected_wait_s(2, -1.0, 1.0)
        with pytest.raises(ValueError):
            expected_wait_s(2, 1.0, -1.0)

    def test_amdahl(self):
        assert amdahl_speedup(0.35, 2.0) == pytest.approx(1.2121, abs=1e-4)
        assert amdahl_speedup(0.0, 100.0) == pytest.approx(1.0)
        assert amdahl_speedup(1.0, 4.0) == pytest.approx(4.0)
        assert amdahl_speedup(0.6, 1.0) == pytest.approx(1.0)
        assert amdahl_ceiling(0.35) == pytest.approx(1.5385, abs=1e-4)
        assert amdahl_ceiling(0.0) == 1.0
        assert math.isinf(amdahl_ceiling(1.0))
        for bad in (-0.1, 1.1):
            with pytest.raises(ValueError):
                amdahl_speedup(bad, 2.0)
            with pytest.raises(ValueError):
                amdahl_ceiling(bad)
        with pytest.raises(ValueError):
            amdahl_speedup(0.5, 0.0)


# ---------------------------------------------------------------- задание 2

@pytest.mark.unit
class TestAnalyzeCapacity:
    def test_ranks_stages_from_narrowest(self):
        report = analyze_capacity(story_profile(), story_caps(), 9.0)
        assert [s.stage for s in report.stages] == [
            "generate", "vector_search", "db_pool", "rerank", "crm_api", "embed"]
        assert report.bottleneck == "generate"
        assert report.max_rps == pytest.approx(10.0)
        limits = [s.limit_rps for s in report.stages]
        assert limits == sorted(limits)
        assert report.load("crm_api").limited_by == LIMITED_RATE
        assert report.load("embed").limit_rps == pytest.approx(200.0)

    def test_utilization_and_littles_law(self):
        report = analyze_capacity(story_profile(), story_caps(), 9.0)
        gen = report.load("generate")
        assert gen.utilization == pytest.approx(0.9)
        assert gen.in_use == pytest.approx(54.0)           # L = lambda * W = 9 * 6
        db = report.load("db_pool")
        assert db.in_use == pytest.approx(27.0)
        assert db.utilization == pytest.approx(9.0 / (40 / 3.0))
        crm = report.load("crm_api")
        assert crm.utilization == pytest.approx(9.0 / 22.5)
        assert not report.saturated

    def test_predicted_wait_per_visit(self):
        report = analyze_capacity(story_profile(), story_caps(), 11.0)
        assert report.load("vector_search").wait_s == pytest.approx(1.6958, abs=1e-3)
        assert report.load("embed").wait_s == pytest.approx(0.0, abs=1e-6)
        saturated = analyze_capacity(story_profile(), story_caps(), 12.0)
        assert saturated.saturated
        assert math.isinf(saturated.load("vector_search").wait_s)
        assert saturated.load("vector_search").utilization > 1.0

    def test_zero_rps(self):
        report = analyze_capacity(story_profile(), story_caps(), 0.0)
        assert all(s.utilization == 0.0 and s.in_use == 0.0 and s.wait_s == 0.0 for s in report.stages)
        assert report.max_rps == pytest.approx(10.0)

    def test_unbounded_stages_and_unknown_capacity(self):
        caps = {k: v for k, v in story_caps().items() if k in ("generate", "db_pool")}
        report = analyze_capacity(story_profile(), caps, 5.0)
        assert report.unbounded == ("crm_api", "embed", "rerank", "vector_search")
        assert [s.stage for s in report.stages] == ["generate", "db_pool"]
        with pytest.raises(ValueError):
            analyze_capacity(story_profile(), {"gpu": StageCapacity("gpu", 4)}, 1.0)

    def test_validation(self):
        with pytest.raises(ValueError):
            analyze_capacity(story_profile(), {}, 1.0)
        for bad in (-1.0, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                analyze_capacity(story_profile(), story_caps(), bad)

    def test_tie_broken_by_stage_name(self):
        profile = profile_of(("b", 1.0, 1.0), ("a", 1.0, 1.0))
        caps = {"a": StageCapacity("a", 5), "b": StageCapacity("b", 5)}
        assert [s.stage for s in analyze_capacity(profile, caps, 1.0).stages] == ["a", "b"]

    def test_idle_stage_has_no_limit(self):
        profile = profile_of(("idle", 0.0, 0.0), ("work", 1.0, 1.0))
        caps = {"idle": StageCapacity("idle", 2), "work": StageCapacity("work", 4)}
        report = analyze_capacity(profile, caps, 2.0)
        assert report.bottleneck == "work" and report.stages[-1].stage == "idle"
        only_idle = analyze_capacity(profile, {"idle": StageCapacity("idle", 2)}, 2.0)
        assert only_idle.bottleneck is None and math.isinf(only_idle.max_rps)

    def test_does_not_mutate_inputs(self):
        caps = story_caps()
        before = dict(caps)
        assert analyze_capacity(story_profile(), caps, 9.0).bottleneck == "generate"
        assert caps == before


@pytest.mark.unit
class TestScaleStage:
    def test_scales_slots_and_returns_copy(self):
        caps = story_caps()
        scaled = scale_stage(caps, "db_pool", 2.0)
        assert scaled["db_pool"].slots == 80
        assert caps["db_pool"].slots == 40
        assert scaled["generate"] == caps["generate"]

    def test_ceil_and_minimum(self):
        caps = story_caps()
        assert scale_stage(caps, "vector_search", 1.5)["vector_search"].slots == 5   # 4.5 -> 5
        assert scale_stage(caps, "vector_search", 0.1)["vector_search"].slots == 1
        assert scale_stage(caps, "vector_search", 1.0)["vector_search"].slots == 3
        assert scale_stage(caps, "embed", 0.5)["embed"].slots == 4

    def test_rate_limit_is_untouched(self):
        scaled = scale_stage(story_caps(), "crm_api", 4.0)
        assert scaled["crm_api"].slots == 128
        assert scaled["crm_api"].rate_limit_rps == 18.0

    def test_validation(self):
        with pytest.raises(ValueError):
            scale_stage(story_caps(), "nope", 2.0)
        for bad in (0.0, -1.0, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                scale_stage(story_caps(), "embed", bad)


@pytest.mark.unit
class TestForecastScaling:
    def test_story_doubling_gpu_gives_fifteen_percent(self):
        forecast = forecast_scaling(story_profile(), story_caps(), "generate", 2.0)
        assert forecast.stage == "generate"
        assert forecast.slots_before == 60 and forecast.slots_after == 120
        assert forecast.max_rps_before == pytest.approx(10.0)
        assert forecast.max_rps_after == pytest.approx(11.5385, abs=1e-3)
        assert forecast.new_bottleneck == "vector_search"
        assert forecast.limited_by_after == LIMITED_SLOTS
        assert forecast.gain == pytest.approx(0.1538, abs=1e-3)

    def test_default_stage_is_current_bottleneck(self):
        forecast = forecast_scaling(story_profile(), story_caps())
        assert forecast.stage == "generate" and forecast.factor == 2.0

    def test_scaling_a_non_bottleneck_gives_nothing(self):
        forecast = forecast_scaling(story_profile(), story_caps(), "db_pool", 4.0)
        assert forecast.max_rps_after == pytest.approx(forecast.max_rps_before)
        assert forecast.gain == pytest.approx(0.0, abs=1e-9)
        assert forecast.new_bottleneck == "generate"

    def test_rate_limited_bottleneck_cannot_be_scaled_by_slots(self):
        caps = {k: v for k, v in story_caps().items() if k in ("crm_api", "embed")}
        forecast = forecast_scaling(story_profile(), caps, None, 10.0)
        assert forecast.stage == "crm_api"
        assert forecast.gain == pytest.approx(0.0, abs=1e-9)
        assert forecast.new_bottleneck == "crm_api"
        assert forecast.limited_by_after == LIMITED_RATE

    def test_validation(self):
        with pytest.raises(ValueError):
            forecast_scaling(story_profile(), story_caps(), "nope")
        idle = profile_of(("idle", 0.0, 0.0))
        with pytest.raises(ValueError):
            forecast_scaling(idle, {"idle": StageCapacity("idle", 2)})


@pytest.mark.unit
class TestScalingRoadmap:
    def test_bottleneck_moves_after_each_step(self):
        roadmap = scaling_roadmap(story_profile(), story_caps(), 21.0)
        assert roadmap.reached and roadmap.blocked_by is None
        assert [s.stage for s in roadmap.steps] == [
            "generate", "vector_search", "db_pool", "rerank", "generate"]
        assert [s.new_bottleneck for s in roadmap.steps] == [
            "vector_search", "db_pool", "rerank", "generate", "crm_api"]
        assert roadmap.steps[0].slots_before == 60 and roadmap.steps[0].slots_after == 120
        assert roadmap.steps[-1].slots_after == 240
        assert [round(s.max_rps_after, 2) for s in roadmap.steps] == [11.54, 13.33, 17.14, 20.0, 22.5]
        assert roadmap.steps[1].max_rps_before == pytest.approx(roadmap.steps[0].max_rps_after)

    def test_external_rate_limit_blocks_the_plan(self):
        roadmap = scaling_roadmap(story_profile(), story_caps(), 24.0)
        assert not roadmap.reached
        assert roadmap.blocked_by == "crm_api"
        assert len(roadmap.steps) == 5

    def test_already_reached_has_no_steps(self):
        roadmap = scaling_roadmap(story_profile(), story_caps(), 10.0)
        assert roadmap.reached and roadmap.steps == () and roadmap.blocked_by is None

    def test_max_steps(self):
        roadmap = scaling_roadmap(story_profile(), story_caps(), 21.0, max_steps=2)
        assert not roadmap.reached and roadmap.blocked_by is None
        assert len(roadmap.steps) == 2

    def test_max_steps_exactly_enough(self):
        roadmap = scaling_roadmap(story_profile(), story_caps(), 21.0, max_steps=5)
        assert roadmap.reached and len(roadmap.steps) == 5

    def test_factor_changes_granularity(self):
        roadmap = scaling_roadmap(story_profile(), story_caps(), 12.0, factor=1.5)
        assert [s.stage for s in roadmap.steps][0] == "generate"
        assert roadmap.steps[0].slots_after == 90
        assert roadmap.reached

    def test_does_not_mutate_capacities(self):
        caps = story_caps()
        before = dict(caps)
        assert scaling_roadmap(story_profile(), caps, 21.0).reached
        assert caps == before

    def test_validation(self):
        for bad in (0.0, -1.0, float("inf"), float("nan")):
            with pytest.raises(ValueError):
                scaling_roadmap(story_profile(), story_caps(), bad)
        for bad in (1.0, 0.5):
            with pytest.raises(ValueError):
                scaling_roadmap(story_profile(), story_caps(), 20.0, factor=bad)
        with pytest.raises(ValueError):
            scaling_roadmap(story_profile(), story_caps(), 20.0, max_steps=0)


@pytest.mark.unit
class TestEndToEnd:
    def test_traces_to_roadmap(self):
        traces = []
        for i in range(20):
            tid = f"t{i}"
            traces.append(mk(tid, [
                sp(tid, "e", "embed", 0.0, 0.1, wait=0.0),
                sp(tid, "v", "vector_search", 0.1, 0.9, wait=0.5),     # 0.3 работы + 0.5 ожидания
                sp(tid, "g", "generate", 0.9, 5.9, wait=0.0),          # 5.0
            ], total=6.0))
        profile = profile_stages(traces)
        assert rank_by_wait(profile)[0].stage == "vector_search"
        caps = {"embed": StageCapacity("embed", 4), "vector_search": StageCapacity("vector_search", 3),
                "generate": StageCapacity("generate", 60)}
        report = analyze_capacity(profile, caps, 9.0)
        assert [s.stage for s in report.stages] == ["vector_search", "generate", "embed"] or \
            report.bottleneck in ("vector_search", "generate")
        assert report.max_rps == pytest.approx(min(3 / 0.3, 50 / 5.0))
        roadmap = scaling_roadmap(profile, caps, 18.0)
        assert roadmap.reached
