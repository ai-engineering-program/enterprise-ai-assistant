import itertools
import random

import pytest

from app.production.testkit import (
    SystemConfig,
    default_golden_set,
    production_ready,
)
from app.production.tuning import (
    DEFAULT_OBJECTIVES,
    DEFAULT_SPACE,
    M_COST,
    M_LLM_COST,
    M_P95,
    M_QUALITY,
    MAXIMIZE,
    MINIMIZE,
    REASON_BASELINE_BEST,
    REASON_IMPROVED,
    REASON_NO_FEASIBLE,
    REASON_NO_HOLDOUT,
    V_BUDGET,
    V_COST_RATIO,
    V_P95,
    V_QUALITY,
    V_QUALITY_DROP,
    V_STALENESS,
    Bench,
    Candidate,
    Constraints,
    Factor,
    Knob,
    Measurement,
    SearchSpace,
    analyze_interactions,
    class_metric,
    dominates,
    enumerate_grid,
    factor_effects,
    factorial_design,
    holdout_check,
    pareto_front,
    recommend,
    render_report,
    sample_random,
    search,
    violations,
)

BASE = production_ready()


def meas(quality=0.90, cost=10.0, p95=2.5, stale=1800.0, classes=None, version="v"):
    return Measurement(version, 100, quality, quality, quality, cost, cost * 0.25, p95, stale, dict(classes or {}))


def cfg(i):
    """Конфигурации с разными version."""
    return BASE.with_(compression=round(0.2 + 0.01 * i, 2))


class FakeBench:
    """Стенд-заменитель: измерения заданы таблицей по version конфигурации."""

    def __init__(self, table, keys):
        self.table = table
        self.case_keys = frozenset(keys)

    def measure(self, config):
        return self.table[config.version]


# --- пространство поиска: сетка и случайный поиск -------------------------------------------------------------------

@pytest.mark.unit
class TestGrid:
    def test_size_and_order(self):
        space = SearchSpace((Knob("routing_threshold", (0.45, 0.62)), Knob("compression", (0.2, 0.3, 0.45))))
        grid = enumerate_grid(space, BASE)
        assert space.size == 6 and len(grid) == 6
        points = [(c.routing_threshold, c.compression) for c in grid]
        assert points == list(itertools.product((0.45, 0.62), (0.2, 0.3, 0.45)))
        assert all(isinstance(c, SystemConfig) for c in grid)

    def test_other_fields_come_from_base(self):
        base = BASE.with_(cache_ttl_s=900.0)
        grid = enumerate_grid(SearchSpace((Knob("compression", (0.3, 0.4)),)), base)
        assert {c.cache_ttl_s for c in grid} == {900.0}

    def test_invalid_points_are_skipped(self):
        space = SearchSpace((Knob("compression", (0.3, 0.95, 0.4)),))   # 0.95 > 0.9 — стенд не принимает
        assert [c.compression for c in enumerate_grid(space, BASE)] == [0.3, 0.4]

    def test_duplicates_by_version_are_dropped(self):
        # name не входит в version: обе точки — одна и та же конфигурация
        grid = enumerate_grid(SearchSpace((Knob("name", ("a", "b")),)), BASE)
        assert len(grid) == 1 and grid[0].name == "a"

    def test_limit_protects_from_explosion(self):
        with pytest.raises(ValueError, match="sample_random"):
            enumerate_grid(DEFAULT_SPACE, BASE, limit=50)
        assert len(enumerate_grid(DEFAULT_SPACE, BASE, limit=DEFAULT_SPACE.size)) == DEFAULT_SPACE.size


@pytest.mark.unit
class TestRandomSearch:
    def test_distinct_points_inside_space(self):
        configs = sample_random(DEFAULT_SPACE, BASE, 20, rng=random.Random(1))
        assert len(configs) == 20
        assert len({c.version for c in configs}) == 20
        for c in configs:
            assert c.routing_threshold in (0.45, 0.55, 0.62)
            assert c.compression in (0.2, 0.3, 0.45)
            assert c.cache_ttl_s in (1800.0, 7200.0, 14400.0)
            assert c.context_budget_tokens in (4000, 6000)
            assert c.reranker in ("full", "lite")

    def test_deterministic_by_seed_and_seeds_differ(self):
        a = [c.version for c in sample_random(DEFAULT_SPACE, BASE, 10, rng=random.Random(5))]
        b = [c.version for c in sample_random(DEFAULT_SPACE, BASE, 10, rng=random.Random(5))]
        c = [c.version for c in sample_random(DEFAULT_SPACE, BASE, 10, rng=random.Random(6))]
        assert a == b and a != c

    def test_uses_only_given_rng(self):
        random.seed(123)
        expected = random.random()
        random.seed(123)
        sample_random(DEFAULT_SPACE, BASE, 5, rng=random.Random(1))
        assert random.random() == expected

    def test_n_covers_space_returns_whole_grid(self):
        space = SearchSpace((Knob("compression", (0.2, 0.3)), Knob("reranker", ("full", "lite"))))
        configs = sample_random(space, BASE, 99, rng=random.Random(0))
        assert {c.version for c in configs} == {c.version for c in enumerate_grid(space, BASE)}

    def test_n_must_be_positive(self):
        with pytest.raises(ValueError):
            sample_random(DEFAULT_SPACE, BASE, 0, rng=random.Random(0))

    def test_every_grid_point_is_reachable(self):
        space = SearchSpace((Knob("compression", (0.2, 0.3, 0.45)), Knob("reranker", ("full", "lite"))))
        seen = set()
        for seed in range(40):
            seen |= {c.version for c in sample_random(space, BASE, 2, rng=random.Random(seed))}
        assert len(seen) == space.size


# --- ограничения ---------------------------------------------------------------------------------------------------

@pytest.mark.unit
class TestViolations:
    ref = meas(quality=0.90, cost=10.0)

    def test_nothing_violated(self):
        c = Constraints(min_quality=0.88, max_quality_drop=0.02, max_p95_s=3.0, max_cost_ratio=1.0,
                        max_staleness_s=7200, min_class_quality={"multi_hop": 0.8},
                        monthly_requests=100_000, max_monthly_budget_rub=1_100_000)
        m = meas(quality=0.89, cost=10.0, p95=2.9, stale=7200.0, classes={"multi_hop": 0.81})
        assert violations(m, c, self.ref) == []

    def test_each_limit_is_named(self):
        assert violations(meas(quality=0.85), Constraints(min_quality=0.88)) == [V_QUALITY]
        assert violations(meas(quality=0.85), Constraints(max_quality_drop=0.02), self.ref) == [V_QUALITY_DROP]
        assert violations(meas(p95=3.1), Constraints(max_p95_s=3.0)) == [V_P95]
        assert violations(meas(cost=10.6), Constraints(max_cost_ratio=1.05), self.ref) == [V_COST_RATIO]
        assert violations(meas(stale=14400.0), Constraints(max_staleness_s=7200)) == [V_STALENESS]
        budget = Constraints(monthly_requests=100_000, max_monthly_budget_rub=900_000)
        assert violations(meas(cost=10.0), budget) == [V_BUDGET]

    def test_boundary_values_are_allowed(self):
        c = Constraints(min_quality=0.9, max_p95_s=2.5, max_staleness_s=1800)
        assert violations(meas(quality=0.9, p95=2.5, stale=1800.0), c) == []

    def test_order_and_class_names(self):
        c = Constraints(min_quality=0.95, max_p95_s=1.0, max_staleness_s=60,
                        min_class_quality={"rag": 0.99, "multi_hop": 0.99})
        got = violations(meas(classes={"rag": 0.9, "multi_hop": 0.8}), c)
        assert got == [V_QUALITY, "quality:multi_hop", "quality:rag", V_P95, V_STALENESS]

    def test_class_without_data_is_a_violation(self):
        c = Constraints(min_class_quality={"agent": 0.5})
        assert violations(meas(classes={"rag": 0.9}), c) == ["quality:agent"]

    def test_relative_limits_need_reference(self):
        with pytest.raises(ValueError):
            violations(meas(), Constraints(max_cost_ratio=1.0))
        with pytest.raises(ValueError):
            violations(meas(), Constraints(max_quality_drop=0.01))

    def test_budget_can_be_skipped(self):
        c = Constraints(monthly_requests=100_000, max_monthly_budget_rub=1.0)
        assert violations(meas(), c, check_budget=False) == []

    def test_constraints_validate_themselves(self):
        with pytest.raises(ValueError):
            Constraints(max_monthly_budget_rub=1.0)           # без monthly_requests
        with pytest.raises(ValueError):
            Constraints(min_class_quality={"rag": 1.5})


# --- Парето-фронт ---------------------------------------------------------------------------------------------------

@pytest.mark.unit
class TestPareto:
    def test_dominates_basic(self):
        better = meas(quality=0.92, cost=9.0, p95=2.0, stale=1800.0)
        worse = meas(quality=0.90, cost=10.0, p95=2.5, stale=1800.0)
        assert dominates(better, worse)
        assert not dominates(worse, better)

    def test_equal_does_not_dominate(self):
        assert not dominates(meas(), meas())

    def test_tradeoff_does_not_dominate(self):
        cheap = meas(quality=0.88, cost=8.0)
        good = meas(quality=0.92, cost=11.0)
        assert not dominates(cheap, good) and not dominates(good, cheap)

    def test_better_in_one_equal_in_rest_dominates(self):
        assert dominates(meas(p95=2.0), meas(p95=2.5))
        assert dominates(meas(quality=0.91), meas(quality=0.90))

    def test_directions_are_respected(self):
        a, b = meas(quality=0.95, cost=20.0), meas(quality=0.90, cost=10.0)
        assert dominates(a, b, ((M_QUALITY, MAXIMIZE),))
        assert dominates(b, a, ((M_COST, MINIMIZE),))
        assert not dominates(a, b, ((M_QUALITY, MAXIMIZE), (M_COST, MINIMIZE)))

    def test_eps_ignores_noise(self):
        assert not dominates(meas(cost=9.9999), meas(cost=10.0), eps=0.001)

    def test_unknown_direction_and_empty_objectives(self):
        with pytest.raises(ValueError):
            dominates(meas(), meas(), (("quality", "up"),))
        with pytest.raises(ValueError):
            dominates(meas(), meas(), ())
        with pytest.raises(ValueError):
            pareto_front([], ())

    def test_front_drops_dominated_keeps_order(self):
        cands = [
            Candidate(cfg(0), meas(quality=0.90, cost=10.0, version="a")),
            Candidate(cfg(1), meas(quality=0.89, cost=11.0, version="b")),      # хуже a по двум целям
            Candidate(cfg(2), meas(quality=0.86, cost=8.0, version="c")),       # дешевле, но хуже
            Candidate(cfg(3), meas(quality=0.90, cost=10.0, p95=3.5, version="d")),   # доминирует a? нет: p95 хуже
            Candidate(cfg(4), meas(quality=0.90, cost=10.0, stale=7200.0, version="e")),   # хуже a по свежести
        ]
        front = pareto_front(cands)
        assert [c.measurement.config_version for c in front] == ["a", "c"]

    def test_identical_candidates_both_stay(self):
        cands = [Candidate(cfg(0), meas(version="a")), Candidate(cfg(1), meas(version="b"))]
        assert len(pareto_front(cands)) == 2

    def test_every_objective_matters(self):
        # a лучше по свежести — выпадет, если свежесть не учитывать
        a = Candidate(cfg(0), meas(quality=0.90, cost=10.0, p95=2.5, stale=600.0, version="a"))
        b = Candidate(cfg(1), meas(quality=0.90, cost=10.0, p95=2.5, stale=7200.0, version="b"))
        assert [c.version for c in pareto_front([a, b])] == [a.version]
        assert len(pareto_front([a, b], DEFAULT_OBJECTIVES[:3])) == 2

    def test_empty(self):
        assert pareto_front([]) == []

    def test_front_is_not_dominated_and_covers_rest(self):
        rng = random.Random(3)
        cands = [Candidate(cfg(i), meas(quality=rng.uniform(0.8, 0.95), cost=rng.uniform(8, 12),
                                        p95=rng.uniform(2, 3), stale=rng.choice([600.0, 1800.0, 7200.0])))
                 for i in range(40)]
        front = pareto_front(cands)
        assert front
        for f in front:
            assert not any(dominates(o.measurement, f.measurement) for o in cands)
        for c in cands:
            if c not in front:
                assert any(dominates(f.measurement, c.measurement) for f in front)


# --- факторный эксперимент --------------------------------------------------------------------------------------------

@pytest.mark.unit
class TestFactorial:
    F = [Factor("a", 0, 1), Factor("b", 0, 1), Factor("c", 0, 1)]

    def test_design_has_all_subsets_in_order(self):
        design = factorial_design(self.F)
        assert len(design) == 8
        assert design[0] == frozenset()
        assert design[1:4] == [frozenset("a"), frozenset("b"), frozenset("c")]
        assert design[4:7] == [frozenset("ab"), frozenset("ac"), frozenset("bc")]
        assert design[7] == frozenset("abc")

    def test_design_validation(self):
        with pytest.raises(ValueError):
            factorial_design([])
        with pytest.raises(ValueError):
            factorial_design([Factor("a", 0, 1), Factor("a", 0, 2)])
        with pytest.raises(ValueError):
            factorial_design([Factor(f"f{i}", 0, 1) for i in range(7)])

    def test_two_factor_effects(self):
        y = {frozenset(): 10.0, frozenset("a"): 7.0, frozenset("b"): 8.0, frozenset("ab"): 2.0}
        e = factor_effects(y)
        assert e[frozenset("a")] == pytest.approx(-3.0)
        assert e[frozenset("b")] == pytest.approx(-2.0)
        assert e[frozenset("ab")] == pytest.approx(-3.0)   # 2 - 7 - 8 + 10

    def test_additive_response_has_no_interactions(self):
        y = {s: 5.0 + 2.0 * ("a" in s) - 1.5 * ("b" in s) + 0.5 * ("c" in s) for s in factorial_design(self.F)}
        e = factor_effects(y)
        assert e[frozenset("a")] == pytest.approx(2.0)
        assert e[frozenset("b")] == pytest.approx(-1.5)
        assert e[frozenset("c")] == pytest.approx(0.5)
        for s, v in e.items():
            if len(s) >= 2:
                assert v == pytest.approx(0.0, abs=1e-12)

    def test_effects_add_up_to_the_response(self):
        rng = random.Random(8)
        y = {s: rng.uniform(0, 1) for s in factorial_design(self.F)}
        e = factor_effects(y)
        assert len(e) == 7
        for s in y:
            if s:
                assert y[frozenset()] + sum(v for t, v in e.items() if t <= s) == pytest.approx(y[s])

    def test_three_way_effect(self):
        y = {s: 0.0 for s in factorial_design(self.F)}
        y[frozenset("abc")] = 4.0
        e = factor_effects(y)
        assert e[frozenset("abc")] == pytest.approx(4.0)
        assert e[frozenset("ab")] == pytest.approx(0.0)

    def test_incomplete_responses_rejected(self):
        with pytest.raises(ValueError):
            factor_effects({frozenset(): 1.0, frozenset("a"): 2.0, frozenset("b"): 3.0})
        with pytest.raises(ValueError):
            factor_effects({frozenset("a"): 2.0, frozenset("b"): 3.0, frozenset("ab"): 4.0, frozenset("x"): 1.0})


# --- защита от переобучения и рекомендация ------------------------------------------------------------------------------

def _tables():
    """base + 4 кандидата; на holdout «самый дешёвый» не подтверждается (переобучение), «медленный» — нарушает p95."""
    cheap, good, slow, bad = cfg(1), cfg(2), cfg(3), cfg(4)
    tune = {
        BASE.version: meas(quality=0.900, cost=10.0, p95=2.6, version=BASE.version),
        cheap.version: meas(quality=0.905, cost=8.0, p95=2.6, version=cheap.version),   # на tune «улучшил» качество
        good.version: meas(quality=0.895, cost=9.0, p95=2.5, version=good.version),
        slow.version: meas(quality=0.900, cost=7.0, p95=3.4, version=slow.version),     # дёшево, но p95 > SLO
        bad.version: meas(quality=0.800, cost=6.0, p95=2.4, version=bad.version),       # качество рухнуло
    }
    hold = {
        BASE.version: meas(quality=0.905, cost=11.0, p95=2.6, version=BASE.version),
        cheap.version: meas(quality=0.850, cost=11.5, p95=2.6, version=cheap.version),
        good.version: meas(quality=0.899, cost=10.4, p95=2.5, version=good.version),
        slow.version: meas(quality=0.903, cost=8.0, p95=3.4, version=slow.version),
        bad.version: meas(quality=0.800, cost=7.0, p95=2.4, version=bad.version),
    }
    return (FakeBench(tune, [("t", i) for i in range(10)]), FakeBench(hold, [("h", i) for i in range(10)]),
            (cheap, good, slow, bad))


CONSTRAINTS = Constraints(max_quality_drop=0.02, max_p95_s=3.0, max_cost_ratio=1.0,
                          monthly_requests=100_000, max_monthly_budget_rub=1_000_000)


@pytest.mark.unit
class TestSearchAndHoldout:
    def test_search_splits_feasible_and_rejected(self):
        tune, _, (cheap, good, slow, bad) = _tables()
        res = search(tune, BASE, [BASE, cheap, good, slow, bad, good], CONSTRAINTS)
        assert len(res.candidates) == 5                       # дубликат good не считается дважды
        assert {c.version for c in res.feasible} == {BASE.version, cheap.version, good.version}
        assert {r.candidate.version: r.reasons for r in res.rejected} == {
            slow.version: (V_P95,), bad.version: (V_QUALITY_DROP,)}
        assert res.rejection_counts() == {V_P95: 1, V_QUALITY_DROP: 1}

    def test_front_is_built_from_feasible_only(self):
        tune, _, (cheap, good, slow, bad) = _tables()
        res = search(tune, BASE, [BASE, cheap, good, slow, bad], CONSTRAINTS)
        front = {c.version for c in res.front}
        assert slow.version not in front and bad.version not in front
        assert BASE.version not in front        # cheap лучше по качеству и стоимости при равных p95/свежести
        assert front == {cheap.version, good.version}

    def test_holdout_check_gap_is_relative_to_baseline(self):
        tune, hold, (cheap, good, _, _) = _tables()
        chk = holdout_check(cheap, BASE, tune, hold, CONSTRAINTS, max_gap=0.02)
        # заявлено +0.005, подтверждено 0.850 - 0.905 = -0.055
        assert chk.gap == pytest.approx(0.005 - (-0.055))
        assert chk.overfit and not chk.passed
        ok = holdout_check(good, BASE, tune, hold, CONSTRAINTS, max_gap=0.02)
        assert ok.gap == pytest.approx(-0.005 - (-0.006))
        assert not ok.overfit and ok.violations == () and ok.passed

    def test_holdout_violations_use_baseline_of_holdout(self):
        tune, hold, (cheap, good, slow, _) = _tables()
        chk = holdout_check(slow, BASE, tune, hold, CONSTRAINTS, max_gap=0.5)
        assert chk.violations == (V_P95,) and not chk.passed
        # абсолютный бюджет на holdout не проверяется: стоимость good на holdout 10.4 ₽ > 10 ₽ из бюджета, но < baseline
        assert holdout_check(good, BASE, tune, hold, CONSTRAINTS).violations == ()

    def test_holdout_must_not_overlap_tuning_set(self):
        tune, _, (cheap, *_) = _tables()
        with pytest.raises(ValueError, match="overlap"):
            holdout_check(cheap, BASE, tune, tune, CONSTRAINTS)
        with pytest.raises(ValueError):
            holdout_check(cheap, BASE, tune, FakeBench(tune.table, [("h", 0)]), CONSTRAINTS, max_gap=-1)

    def test_recommend_skips_overfit_candidate(self):
        tune, hold, configs = _tables()
        rec = recommend(tune, hold, BASE, configs, CONSTRAINTS)
        assert rec.reason == REASON_IMPROVED and rec.changed
        assert rec.config.version == configs[1].version                   # good
        assert [c.version for c in rec.checks] == [configs[0].version, configs[1].version]
        assert [c.passed for c in rec.checks] == [False, True]
        assert rec.tuned.cost_rub == 9.0 and rec.holdout.cost_rub == 10.4
        assert rec.base_tuned.cost_rub == 10.0 and rec.base_holdout.cost_rub == 11.0
        assert rec.diff() == {"compression": (0.2, 0.22)}

    def test_recommend_ranks_by_chosen_metric(self):
        tune, hold, configs = _tables()
        rec = recommend(tune, hold, BASE, configs, CONSTRAINTS, rank_by=M_QUALITY)
        assert rec.checks[0].version == configs[0].version               # cheap — лучшее качество на tune
        rec2 = recommend(tune, hold, BASE, configs, CONSTRAINTS, rank_by=M_P95)
        assert rec2.checks[0].version == configs[1].version              # good — минимальный p95

    def test_recommend_falls_back_to_baseline(self):
        tune, hold, (cheap, good, slow, bad) = _tables()
        rec = recommend(tune, hold, BASE, (cheap,), CONSTRAINTS)
        assert rec.reason == REASON_NO_HOLDOUT
        assert rec.config.version == BASE.version and not rec.changed
        assert rec.holdout is rec.base_holdout

    def test_recommend_no_feasible(self):
        tune, hold, configs = _tables()
        strict = Constraints(max_p95_s=1.0)
        rec = recommend(tune, hold, BASE, configs, strict)
        assert rec.reason == REASON_NO_FEASIBLE and rec.checks == () and not rec.changed

    def test_recommend_baseline_can_be_best(self):
        tune, hold, (cheap, good, slow, bad) = _tables()
        rec = recommend(tune, hold, BASE, (slow, bad), CONSTRAINTS)
        assert rec.reason == REASON_BASELINE_BEST and not rec.changed

    def test_report_text(self):
        tune, hold, configs = _tables()
        text = render_report(recommend(tune, hold, BASE, configs, CONSTRAINTS))
        lines = text.split("\n")
        assert lines[0] == f"Recommended: {configs[1].version} (changed) - improved"
        assert "Changes vs baseline:" in lines
        assert "  compression: 0.2 -> 0.22" in lines
        assert "  cost_rub: 10.0000 | 9.0000 | 10.4000" in lines
        assert "Rejected by constraints: 2 of 5" in lines
        assert f"  {V_P95}: 1" in lines and f"  {V_QUALITY_DROP}: 1" in lines
        assert "Pareto front: 2 of 3 feasible" in lines
        assert any(l.startswith(f"  {configs[0].version}: rejected gap=+0.0600") and "overfit" in l for l in lines)
        assert any(l.startswith(f"  {configs[1].version}: passed gap=+0.0010") for l in lines)

    def test_report_for_unchanged_baseline(self):
        tune, hold, (cheap, *_) = _tables()
        text = render_report(recommend(tune, hold, BASE, (cheap,), CONSTRAINTS))
        assert text.startswith(f"Recommended: {BASE.version} (unchanged) - {REASON_NO_HOLDOUT}")
        assert "  (none)" in text.split("\n")


# --- на стенде -----------------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def golden_a():
    return Bench(default_golden_set(500, seed=17), seed=0, name="tune")


@pytest.fixture(scope="module")
def golden_b():
    return Bench(default_golden_set(500, seed=29), seed=1, name="holdout")


@pytest.mark.unit
class TestOnTestbed:
    story = [Factor("routing_threshold", 0.45, 0.62), Factor("compression", 0.2, 0.45),
             Factor("cache_ttl_s", 1800.0, 14400.0)]

    def test_story_effects_are_reproduced(self, golden_a):
        rep = analyze_interactions(golden_a, BASE, self.story, class_metric("multi_hop"))
        assert rep.main("routing_threshold") == pytest.approx(-0.030, abs=0.002)
        assert rep.main("compression") == pytest.approx(-0.024, abs=0.002)
        assert rep.main("cache_ttl_s") == pytest.approx(-0.031, abs=0.002)
        assert rep.additive == pytest.approx(-0.085, abs=0.004)
        assert rep.joint == pytest.approx(-0.134, abs=0.004)

    def test_interaction_is_between_routing_and_compression(self, golden_a):
        rep = analyze_interactions(golden_a, BASE, self.story, class_metric("multi_hop"))
        assert rep.gap == pytest.approx(rep.joint - rep.additive)
        top = rep.interactions(min_abs=0.01)
        assert [e.names for e in top] == [("routing_threshold", "compression")]
        assert rep.pair("routing_threshold", "compression") == pytest.approx(-0.058, abs=0.004)
        assert abs(rep.pair("routing_threshold", "cache_ttl_s")) < 0.015
        assert abs(rep.pair("compression", "cache_ttl_s")) < 0.005

    def test_routing_change_cuts_llm_cost_but_not_total_cost(self, golden_a):
        base = golden_a.measure(BASE)
        routed = golden_a.measure(BASE.with_(routing_threshold=0.62))
        llm_change = routed.llm_cost_rub / base.llm_cost_rub - 1
        assert -0.22 < llm_change < -0.14
        assert routed.value(M_LLM_COST) < base.value(M_LLM_COST)
        assert routed.cost_rub > base.cost_rub - 0.5        # экономия съедена ревью: полная стоимость не падает на 30%

    def test_bench_caches_by_version(self):
        bench = Bench(default_golden_set(60, seed=17))
        a = bench.measure(BASE)
        assert bench.measure(BASE.with_(name="other")) is a and bench.runs_done == 1

    def test_end_to_end_recommendation(self, golden_a, golden_b):
        space = SearchSpace((Knob("routing_threshold", (0.45, 0.62)), Knob("compression", (0.2, 0.3)),
                             Knob("cache_ttl_s", (1800.0, 7200.0))))
        constraints = Constraints(max_quality_drop=0.015, max_p95_s=3.0, max_cost_ratio=1.0, max_staleness_s=7200,
                                  min_class_quality={"multi_hop": 0.82})
        rec = recommend(golden_a, golden_b, BASE, enumerate_grid(space, BASE), constraints)
        again = recommend(golden_a, golden_b, BASE, enumerate_grid(space, BASE), constraints)
        assert rec.config.version == again.config.version and rec.reason == again.reason
        assert rec.reason in (REASON_IMPROVED, REASON_BASELINE_BEST)
        assert rec.holdout.cost_rub <= rec.base_holdout.cost_rub + 1e-9
        assert violations(rec.tuned, constraints, rec.base_tuned) == []
        for c in rec.result.front:
            assert not any(dominates(o.measurement, c.measurement) for o in rec.result.feasible)
        assert "Recommended: " + rec.config.version in render_report(rec)
