import json
import math

import pytest

from app.production.optimization import (
    BASIS_EXPECTED,
    CHECK_COST,
    CHECK_EFFECT,
    CHECK_LATENCY,
    CHECK_QUALITY_OVERALL,
    CHECK_QUALITY_SLICE_PREFIX,
    DECISION_APPROVED,
    DECISION_PENDING,
    DECISION_REJECTED,
    DIRECTION_DECREASE,
    METRIC_MEAN_COST,
    METRIC_P95_S,
    STATUS_FAIL,
    STATUS_OK,
    STATUS_WARN,
    Evaluator,
    ExpectedEffect,
    Experiment,
    ExperimentJournal,
    GatePolicy,
    RunRecord,
    build_report,
    classify_drop,
    compare_configs,
    decide,
    paired_mean,
    paired_proportion,
    reranker_lite_experiment,
    run_experiment,
    slice_metric,
)
from app.production.testkit import (
    COST_COMPONENTS,
    COST_HUMAN_REVIEW,
    SLICE_CONTRACTS,
    SLICE_PRODUCTS,
    SLICE_REGULATORY,
    SimSystem,
    baseline,
    default_golden_set,
)


# --- вспомогательные синтетические прогоны ---------------------------------------------------------------------

def make_run(version, slices, correct, *, cost=None, latency=None, interactive=None, p_correct=None, components=None):
    n = len(slices)
    return RunRecord(
        config_version=version,
        seed=0,
        case_ids=tuple(f"c{i}" for i in range(n)),
        slices=tuple(slices),
        correct=tuple(correct),
        p_correct=tuple(p_correct if p_correct is not None else [1.0 if c else 0.0 for c in correct]),
        cost_rub=tuple(cost if cost is not None else [1.0] * n),
        latency_s=tuple(latency if latency is not None else [1.0] * n),
        interactive=tuple(interactive if interactive is not None else [True] * n),
        cost_components=components or {},
    )


def two_slice_runs(*, reg_losses, reg_wins=0, prod_losses=0, reg_n=70, prod_n=150, cost_delta=0.0, p95_delta=0.0):
    """baseline: все верно; кандидат теряет reg_losses кейсов regulatory и prod_losses кейсов products."""
    slices = [SLICE_REGULATORY] * reg_n + [SLICE_PRODUCTS] * prod_n
    base = [True] * reg_n + [True] * prod_n
    cand = list(base)
    for i in range(reg_losses):
        cand[i] = False
    for i in range(reg_wins):
        base[reg_losses + i] = False   # baseline неверно, кандидат верно
    for i in range(prod_losses):
        cand[reg_n + i] = False
    n = len(slices)
    lat_b = [1.0] * n
    lat_c = [1.0 + p95_delta] * n
    b = make_run("cfg-base", slices, base, latency=lat_b)
    c = make_run("cfg-cand", slices, cand, latency=lat_c, cost=[1.0 + cost_delta] * n)
    return b, c


# --- упражнение 1: статистика ----------------------------------------------------------------------------------

@pytest.mark.unit
class TestPairedProportion:
    def test_only_losses(self):
        base = [True] * 70
        cand = [False] * 6 + [True] * 64
        est = paired_proportion(base, cand)
        assert est.n == 70
        assert est.delta == pytest.approx(-6 / 70)
        assert est.losses == 6 and est.wins == 0
        assert est.se == pytest.approx(math.sqrt(6 - 36 / 70) / 70)
        assert est.ci_low == pytest.approx(est.delta - 1.96 * est.se)
        assert est.ci_high == pytest.approx(est.delta + 1.96 * est.se)
        assert est.ci_high < 0
        assert est.p_value == pytest.approx(2 / 64)

    def test_mixed_discordant_pairs(self):
        base = [True] * 5 + [False] * 2 + [True] * 93
        cand = [False] * 5 + [True] * 2 + [True] * 93
        est = paired_proportion(base, cand)
        assert est.losses == 5 and est.wins == 2
        assert est.delta == pytest.approx(-0.03)
        assert est.se == pytest.approx(math.sqrt(7 - 9 / 100) / 100)
        # P(X <= 2), X ~ Bin(7, 0.5): (1 + 7 + 21) / 128, двусторонний x2
        assert est.p_value == pytest.approx(58 / 128)
        assert est.ci_high > 0   # при таком разбросе падение не значимо

    def test_no_difference(self):
        est = paired_proportion([True, False, True] * 20, [True, False, True] * 20)
        assert est.delta == 0.0 and est.se == 0.0
        assert (est.ci_low, est.ci_high) == (0.0, 0.0)
        assert est.p_value == 1.0

    def test_balanced_changes_have_no_effect(self):
        base = [True] * 10 + [False] * 10
        cand = [False] * 10 + [True] * 10
        est = paired_proportion(base, cand)
        assert est.delta == 0.0
        assert est.p_value == 1.0
        assert est.se > 0

    def test_single_pair_is_uninformative(self):
        est = paired_proportion([True], [False])
        assert est.delta == -1.0
        assert math.isinf(est.se) and est.ci_low == -math.inf and est.ci_high == math.inf
        assert est.p_value == 1.0

    def test_validation(self):
        with pytest.raises(ValueError):
            paired_proportion([], [])
        with pytest.raises(ValueError):
            paired_proportion([True], [True, False])
        with pytest.raises(ValueError):
            paired_proportion([True, False], [True, False], z=0)


@pytest.mark.unit
class TestPairedMean:
    def test_known_numbers(self):
        est = paired_mean([1, 2, 3, 4], [2, 2, 5, 4])
        assert est.delta == pytest.approx(0.75)
        assert est.se == pytest.approx(math.sqrt(0.9166666667 / 4))
        assert est.wins == 2 and est.losses == 0
        assert est.p_value == pytest.approx(math.erfc(0.75 / est.se / math.sqrt(2)))
        assert est.ci_low == pytest.approx(0.75 - 1.96 * est.se)

    def test_identical_samples(self):
        est = paired_mean([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
        assert est.delta == 0.0 and est.se == 0.0 and est.p_value == 1.0
        assert est.wins == 0 and est.losses == 0

    def test_constant_shift_is_certain(self):
        est = paired_mean([2.0, 3.0, 4.0], [1.5, 2.5, 3.5])
        assert est.delta == pytest.approx(-0.5)
        assert est.se == 0.0
        assert est.p_value == 0.0
        assert est.losses == 3

    def test_float_noise_is_not_a_win(self):
        est = paired_mean([0.1 + 0.2, 1.0], [0.3, 1.0])
        assert est.wins == 0 and est.losses == 0

    def test_single_value(self):
        est = paired_mean([1.0], [3.0])
        assert est.delta == 2.0 and math.isinf(est.se) and est.p_value == 1.0

    def test_validation(self):
        with pytest.raises(ValueError):
            paired_mean([], [])
        with pytest.raises(ValueError):
            paired_mean([1.0], [1.0, 2.0])


@pytest.mark.unit
class TestClassifyDrop:
    def est(self, delta, half):
        from app.production.optimization import PairedEstimate

        return PairedEstimate(n=100, delta=delta, se=half / 1.96, ci_low=delta - half, ci_high=delta + half,
                              p_value=0.5)

    def kw(self, **over):
        base = dict(n=100, limit=0.02, critical=False, margin=0.05, min_cases=30)
        base.update(over)
        return base

    def test_within_tolerance(self):
        assert classify_drop(self.est(-0.01, 0.02), **self.kw()) == STATUS_OK
        assert classify_drop(self.est(0.03, 0.02), **self.kw()) == STATUS_OK

    def test_boundary_is_inclusive(self):
        assert classify_drop(self.est(-0.02, 0.01), **self.kw()) == STATUS_OK

    def test_significant_drop_fails_everywhere(self):
        assert classify_drop(self.est(-0.08, 0.05), **self.kw()) == STATUS_FAIL
        assert classify_drop(self.est(-0.08, 0.05), **self.kw(critical=True)) == STATUS_FAIL

    def test_noisy_drop_depends_on_criticality(self):
        noisy = self.est(-0.05, 0.08)   # ДИ [-0.13; +0.03]
        assert classify_drop(noisy, **self.kw()) == STATUS_WARN
        assert classify_drop(noisy, **self.kw(critical=True)) == STATUS_FAIL

    def test_non_inferiority_margin_for_critical(self):
        wide = self.est(-0.005, 0.08)   # падение в допуске, но ДИ уходит глубже -0.05
        assert classify_drop(wide, **self.kw(critical=True)) == STATUS_WARN
        assert classify_drop(wide, **self.kw(critical=False)) == STATUS_OK

    def test_small_slice_is_a_warning(self):
        assert classify_drop(self.est(0.0, 0.0), **self.kw(n=10)) == STATUS_WARN
        assert classify_drop(self.est(0.0, 0.0), **self.kw(n=30)) == STATUS_OK

    def test_validation(self):
        with pytest.raises(ValueError):
            classify_drop(self.est(0, 0), **self.kw(limit=-0.1))
        with pytest.raises(ValueError):
            classify_drop(self.est(0, 0), **self.kw(min_cases=0))


@pytest.mark.unit
class TestDecide:
    def test_identical_runs_are_approved(self):
        base, cand = two_slice_runs(reg_losses=0)
        verdict = decide(build_report(base, cand))
        assert verdict.decision == DECISION_APPROVED and verdict.approved
        assert verdict.reasons == ()
        assert verdict.failed() == () and verdict.warnings() == ()
        names = [f.check for f in verdict.findings]
        assert names[0] == CHECK_QUALITY_OVERALL
        assert CHECK_QUALITY_SLICE_PREFIX + SLICE_REGULATORY in names
        assert CHECK_LATENCY in names and CHECK_COST in names
        assert CHECK_EFFECT not in names   # эксперимента нет -> ожидаемого эффекта нет

    def test_average_hides_critical_slice(self):
        base, cand = two_slice_runs(reg_losses=6)   # 6 из 220 кейсов: общее -2,7 п.п., в срезе regulatory -8,6 п.п.
        report = build_report(base, cand)
        assert report.overall.observed.delta == pytest.approx(-6 / 220)
        verdict = decide(report, GatePolicy(max_overall_drop=0.03))
        overall = verdict.finding(CHECK_QUALITY_OVERALL)
        reg = verdict.finding(CHECK_QUALITY_SLICE_PREFIX + SLICE_REGULATORY, SLICE_REGULATORY)
        assert overall.status == STATUS_OK
        assert reg.status == STATUS_FAIL
        assert verdict.decision == DECISION_REJECTED and verdict.rejected
        assert any(SLICE_REGULATORY in r and "n=70" in r for r in verdict.reasons)
        assert verdict.reasons == tuple(f.detail for f in verdict.failed())

    def test_noisy_ordinary_slice_gives_pending(self):
        base, cand = two_slice_runs(reg_losses=0, prod_losses=3, reg_n=70, prod_n=150)
        policy = GatePolicy(max_slice_drop=0.01, max_overall_drop=0.05)
        verdict = decide(build_report(base, cand), policy)
        prod = verdict.finding(CHECK_QUALITY_SLICE_PREFIX + SLICE_PRODUCTS, SLICE_PRODUCTS)
        assert prod.status == STATUS_WARN
        assert verdict.decision == DECISION_PENDING
        assert verdict.reasons == (prod.detail,)

    def test_noisy_critical_slice_is_rejected(self):
        base, cand = two_slice_runs(reg_losses=2)
        verdict = decide(build_report(base, cand))
        reg = verdict.finding(CHECK_QUALITY_SLICE_PREFIX + SLICE_REGULATORY, SLICE_REGULATORY)
        assert reg.status == STATUS_FAIL
        assert verdict.rejected

    def test_guard_slice_gets_strict_limit(self):
        base, cand = two_slice_runs(reg_losses=0, prod_losses=3)
        exp = Experiment("e1", "h", {"compression": 0.3}, (ExpectedEffect(METRIC_P95_S, DIRECTION_DECREASE, 0.0),),
                         guard_slices=(SLICE_PRODUCTS,))
        policy = GatePolicy(max_overall_drop=0.05)
        plain = decide(build_report(base, cand), policy)
        guarded = decide(build_report(base, cand), policy, exp)
        assert plain.finding(CHECK_QUALITY_SLICE_PREFIX + SLICE_PRODUCTS, SLICE_PRODUCTS).status == STATUS_OK
        assert guarded.finding(CHECK_QUALITY_SLICE_PREFIX + SLICE_PRODUCTS, SLICE_PRODUCTS).status == STATUS_FAIL

    def test_latency_regression_and_slo(self):
        base, cand = two_slice_runs(reg_losses=0, p95_delta=0.2)
        report = build_report(base, cand)
        assert decide(report).finding(CHECK_LATENCY).status == STATUS_FAIL
        assert decide(report, GatePolicy(max_p95_regress_s=0.5)).finding(CHECK_LATENCY).status == STATUS_OK
        assert decide(report, GatePolicy(max_p95_regress_s=0.5, p95_slo_s=1.1)).finding(CHECK_LATENCY).status == STATUS_FAIL

    def test_cost_growth_significant_fails_noisy_warns(self):
        base, cand = two_slice_runs(reg_losses=0, cost_delta=0.5)
        verdict = decide(build_report(base, cand))
        assert verdict.finding(CHECK_COST).status == STATUS_FAIL
        assert verdict.rejected

        slices = [SLICE_PRODUCTS] * 40
        cost_b = [1.0] * 40
        cost_c = [1.0] * 40
        cost_c[0], cost_c[1] = 9.0, 1.0   # один дорогой запрос: рост средней есть, значимости нет
        b = make_run("b", slices, [True] * 40, cost=cost_b)
        c = make_run("c", slices, [True] * 40, cost=cost_c)
        v = decide(build_report(b, c), GatePolicy(max_cost_increase_share=0.05))
        assert v.finding(CHECK_COST).status == STATUS_WARN
        assert v.decision == DECISION_PENDING

    def test_cost_decrease_is_fine(self):
        base, cand = two_slice_runs(reg_losses=0, cost_delta=-0.3)
        assert decide(build_report(base, cand)).approved

    def test_expected_effect_must_be_confirmed(self):
        base, cand = two_slice_runs(reg_losses=0, p95_delta=-0.18)
        report = build_report(base, cand)
        ok = Experiment("e", "h", {"compression": 0.3}, (ExpectedEffect(METRIC_P95_S, DIRECTION_DECREASE, 0.15),))
        no = Experiment("e", "h", {"compression": 0.3}, (ExpectedEffect(METRIC_P95_S, DIRECTION_DECREASE, 0.3),))
        assert decide(report, experiment=ok).approved
        verdict = decide(report, experiment=no)
        eff = verdict.finding(CHECK_EFFECT, METRIC_P95_S)
        assert eff.status == STATUS_FAIL and verdict.rejected
        soft = decide(report, GatePolicy(require_expected_effect=False), no)
        assert soft.finding(CHECK_EFFECT, METRIC_P95_S).status == STATUS_WARN
        assert soft.decision == DECISION_PENDING

    def test_slice_metric_effect(self):
        base, cand = two_slice_runs(reg_losses=0, prod_losses=0)
        exp = Experiment("e", "h", {"compression": 0.3},
                         (ExpectedEffect(slice_metric(SLICE_PRODUCTS), "increase", 0.01),))
        verdict = decide(build_report(base, cand), experiment=exp)
        assert verdict.finding(CHECK_EFFECT, slice_metric(SLICE_PRODUCTS)).status == STATUS_FAIL

    def test_expected_basis_uses_p_correct(self):
        slices = [SLICE_REGULATORY] * 70
        correct = [True] * 70
        p_base = [0.9] * 70
        p_cand = [0.8] * 70       # реализованные ответы не изменились, а вероятность упала
        b = make_run("b", slices, correct, p_correct=p_base)
        c = make_run("c", slices, correct, p_correct=p_cand)
        report = build_report(b, c)
        assert decide(report).approved
        verdict = decide(report, GatePolicy(basis=BASIS_EXPECTED))
        assert verdict.rejected
        assert verdict.finding(CHECK_QUALITY_SLICE_PREFIX + SLICE_REGULATORY, SLICE_REGULATORY).status == STATUS_FAIL

    def test_conversion_to_course8_gate_decision(self):
        base, cand = two_slice_runs(reg_losses=6)
        verdict = decide(build_report(base, cand), GatePolicy(max_overall_drop=0.03))
        gate = verdict.to_gate_decision("exp-1")
        assert gate.candidate_id == "exp-1"
        assert gate.status == DECISION_REJECTED
        assert not gate.approved
        assert len(gate.checks) == len(verdict.findings)
        assert [c.passed for c in gate.checks].count(False) == len(verdict.failed())
        assert gate.reasons == verdict.reasons
        assert SLICE_REGULATORY in verdict.render()


# --- упражнение 2: эксперимент, прогон и журнал ----------------------------------------------------------------

@pytest.mark.unit
class TestBuildReport:
    def test_structure_and_numbers(self):
        slices = [SLICE_REGULATORY] * 4 + [SLICE_PRODUCTS] * 6
        b = make_run("b", slices, [True] * 10, cost=[2.0] * 10, latency=[1.0, 2.0] * 5,
                     interactive=[True] * 8 + [False] * 2, components={"llm": 1.0, "gpu": 1.0})
        c_correct = [False, True, True, True] + [True] * 6
        c = make_run("c", slices, c_correct, cost=[3.0] * 10, latency=[0.5, 1.5] * 5,
                     interactive=[True] * 8 + [False] * 2, components={"llm": 1.0, "gpu": 0.5, "rerank": 0.1})
        r = build_report(b, c)
        assert (r.baseline_version, r.candidate_version, r.n) == ("b", "c", 10)
        assert [s.slice for s in r.slices] == [SLICE_PRODUCTS, SLICE_REGULATORY]
        reg = r.slice(SLICE_REGULATORY)
        assert reg.n == 4 and reg.base_accuracy == 1.0 and reg.cand_accuracy == 0.75
        assert reg.observed.delta == pytest.approx(-0.25) and reg.observed.losses == 1
        assert r.slice(SLICE_PRODUCTS).observed.delta == 0.0
        assert r.overall.slice == "*" and r.slice("*") is r.overall
        assert r.overall.n == 10 and r.overall.observed.delta == pytest.approx(-0.1)
        assert reg.base_expected == 1.0 and reg.cand_expected == 0.75
        assert r.cost_base_rub == 2.0 and r.cost_cand_rub == 3.0
        assert r.cost.delta == pytest.approx(1.0) and r.cost_delta_rub == pytest.approx(1.0)
        assert r.cost_components_delta == pytest.approx({"gpu": -0.5, "llm": 0.0, "rerank": 0.1})
        assert list(r.cost_components_delta) == ["gpu", "llm", "rerank"]
        assert r.latency_mean.n == 8 and r.latency_mean.delta == pytest.approx(-0.5)
        assert r.p95_base_s == pytest.approx(2.0) and r.p95_cand_s == pytest.approx(1.5)
        assert r.p95_delta_s == pytest.approx(-0.5)
        assert r.worst_slice().slice == SLICE_REGULATORY
        assert r.metric_change(METRIC_P95_S) == pytest.approx(-0.5)
        assert r.metric_change(slice_metric(SLICE_REGULATORY)) == pytest.approx(-0.25)

    def test_p95_uses_only_interactive_requests(self):
        slices = [SLICE_PRODUCTS] * 20
        lat = [1.0] * 19 + [100.0]
        inter = [True] * 19 + [False]
        b = make_run("b", slices, [True] * 20, latency=lat, interactive=inter)
        r = build_report(b, b)
        assert r.p95_base_s == pytest.approx(1.0)

    def test_no_interactive_requests(self):
        b = make_run("b", [SLICE_PRODUCTS] * 3, [True] * 3, interactive=[False] * 3)
        r = build_report(b, b)
        assert r.latency_mean is None and r.p95_base_s == 0.0

    def test_different_sets_are_rejected(self):
        a = make_run("a", [SLICE_PRODUCTS] * 3, [True] * 3)
        b = make_run("b", [SLICE_PRODUCTS] * 4, [True] * 4)
        with pytest.raises(ValueError):
            build_report(a, b)
        shuffled = make_run("c", [SLICE_PRODUCTS, SLICE_PRODUCTS, SLICE_REGULATORY], [True] * 3)
        with pytest.raises(ValueError):
            build_report(a, shuffled)


@pytest.mark.unit
class TestExperimentApply:
    def make(self, **over):
        args = dict(experiment_id="e1", hypothesis="h", change={"compression": 0.3},
                    expected=(ExpectedEffect(METRIC_P95_S, DIRECTION_DECREASE, 0.05),))
        args.update(over)
        return Experiment(**args)

    def test_applies_change_without_mutating_baseline(self):
        base = baseline()
        cand = self.make().apply(base)
        assert cand.compression == 0.3 and base.compression == 0.2
        assert cand.version != base.version

    def test_invalid_experiments(self):
        base = baseline()
        for bad in (self.make(experiment_id=" "), self.make(hypothesis=""), self.make(change={}),
                    self.make(expected=())):
            with pytest.raises(ValueError):
                bad.apply(base)

    def test_noop_change_is_rejected(self):
        base = baseline()
        with pytest.raises(ValueError):
            self.make(change={"compression": base.compression}).apply(base)
        with pytest.raises(ValueError):
            self.make(change={"name": "renamed"}).apply(base)

    def test_unknown_field_and_invalid_value(self):
        base = baseline()
        with pytest.raises(TypeError):
            self.make(change={"no_such_knob": 1}).apply(base)
        with pytest.raises(ValueError):
            self.make(change={"compression": 0.99}).apply(base)

    def test_expected_effect_validation(self):
        with pytest.raises(ValueError):
            ExpectedEffect(METRIC_P95_S, "sideways", 0.1)
        with pytest.raises(ValueError):
            ExpectedEffect(METRIC_P95_S, DIRECTION_DECREASE, -1.0)


@pytest.mark.unit
class TestEvaluator:
    def test_run_columns(self):
        cases = default_golden_set(100)
        ev = Evaluator(cases, seed=3)
        rec = ev.run(baseline())
        assert rec.n == 100 and rec.seed == 3
        assert rec.case_ids == tuple(c.case_id for c in cases)
        assert rec.slices == tuple(c.slice for c in cases)
        assert all(isinstance(x, bool) for x in rec.correct)
        assert set(rec.cost_components) == set(COST_COMPONENTS)
        assert sum(rec.cost_components.values()) == pytest.approx(rec.mean_cost())
        assert rec.config_version == baseline().version

    def test_matches_stand_summary(self):
        cases = default_golden_set(100)
        summary = SimSystem(baseline(), seed=5, record_traces=False).evaluate(cases)
        rec = Evaluator(cases, seed=5).run(baseline())
        assert rec.accuracy() == pytest.approx(summary.accuracy)
        assert rec.expected_accuracy() == pytest.approx(summary.expected_accuracy)
        assert rec.p95_latency_s() == pytest.approx(summary.latency_p95_s)
        assert rec.mean_cost() == pytest.approx(summary.mean_cost_rub)

    def test_results_are_cached_by_config_version(self):
        built = []

        def factory(cfg):
            built.append(cfg.version)
            return SimSystem(cfg, seed=0, record_traces=False)

        ev = Evaluator(default_golden_set(50), system_factory=factory)
        first = ev.run(baseline())
        again = ev.run(baseline().with_(name="other-name"))   # name не входит в version
        assert again is first
        assert built == [baseline().version]
        ev.run(baseline().with_(compression=0.3))
        assert len(built) == 2 and ev.runs_done == 2

    def test_same_seed_is_deterministic(self):
        cases = default_golden_set(60)
        a = Evaluator(cases, seed=1).run(baseline())
        b = Evaluator(cases, seed=1).run(baseline())
        assert a == b

    def test_empty_and_duplicate_sets(self):
        with pytest.raises(ValueError):
            Evaluator([])
        cases = default_golden_set(50)
        with pytest.raises(ValueError):
            Evaluator(cases + cases[:1])


@pytest.mark.unit
class TestJournal:
    def run_two(self):
        ev = Evaluator(default_golden_set(500), seed=0)
        journal = ExperimentJournal()
        lite = run_experiment(reranker_lite_experiment(), ev, baseline(), journal=journal)
        comp = run_experiment(
            Experiment("exp-compression-03", "Сжатие контекста 0.3 снизит p95 минимум на 50 мс",
                       {"compression": 0.3}, (ExpectedEffect(METRIC_P95_S, DIRECTION_DECREASE, 0.05),),
                       author="ilya.safin"),
            ev, baseline(), journal=journal)
        return journal, lite, comp

    def test_records_get_sequence_numbers(self):
        journal, lite, comp = self.run_two()
        assert (lite.seq, comp.seq) == (1, 2)
        assert len(journal) == 2
        assert journal.get("exp-reranker-lite") is lite
        assert [r.experiment.experiment_id for r in journal.results] == ["exp-reranker-lite", "exp-compression-03"]
        with pytest.raises(KeyError):
            journal.get("nope")

    def test_duplicate_id_is_rejected(self):
        journal, lite, _ = self.run_two()
        with pytest.raises(ValueError):
            journal.record(lite)
        assert len(journal) == 2

    def test_run_without_journal_keeps_seq_zero(self):
        ev = Evaluator(default_golden_set(100), seed=0)
        res = run_experiment(reranker_lite_experiment(), ev, baseline())
        assert res.seq == 0

    def test_rejected_attempts_stay_in_the_journal(self):
        journal, lite, comp = self.run_two()
        assert journal.rejected() == (lite,)
        assert journal.approved() == (comp,)

    def test_records_are_json_serialisable(self):
        journal, lite, comp = self.run_two()
        records = journal.to_records()
        json.dumps(records, ensure_ascii=False)
        first = records[0]
        assert first["seq"] == 1 and first["experiment_id"] == "exp-reranker-lite"
        assert first["change"] == {"reranker": "lite"}
        assert first["decision"] == DECISION_REJECTED
        assert first["baseline_version"] == baseline().version
        assert first["candidate_version"] == lite.candidate_version != lite.baseline_version
        assert set(first["slice_deltas"]) == {s.slice for s in lite.report.slices}
        assert first["slice_deltas"][SLICE_REGULATORY] < -0.05
        assert first["reasons"] == list(lite.verdict.reasons)
        assert first["p95_delta_s"] == pytest.approx(lite.report.p95_delta_s)
        text = journal.render()
        assert "exp-reranker-lite" in text and "rejected" in text and SLICE_REGULATORY in text


@pytest.fixture(scope="module")
def result():
    ev = Evaluator(default_golden_set(500), seed=0)
    return run_experiment(reranker_lite_experiment(), ev, baseline())


@pytest.mark.unit
class TestRerankerLiteOnStand:
    """Эксперимент из истории урока на eval-наборе стенда (500 кейсов, срез regulatory — 70)."""

    def test_gate_rejects(self, result):
        v = result.verdict
        assert v.decision == DECISION_REJECTED
        assert result.config_diff == {"reranker": ("full", "lite")}
        reg = v.finding(CHECK_QUALITY_SLICE_PREFIX + SLICE_REGULATORY, SLICE_REGULATORY)
        assert reg.status == STATUS_FAIL
        assert any(SLICE_REGULATORY in r and "n=70" in r for r in v.reasons)

    def test_average_looks_acceptable(self, result):
        r = result.report
        assert -0.02 < r.overall.observed.delta < -0.005          # около -1,2 п.п.
        assert result.verdict.finding(CHECK_QUALITY_OVERALL).status == STATUS_OK
        assert result.verdict.finding(CHECK_LATENCY).status == STATUS_OK
        assert result.verdict.finding(CHECK_EFFECT, METRIC_P95_S).status == STATUS_OK

    def test_latency_gain_is_real(self, result):
        assert -0.19 < result.report.p95_delta_s < -0.17

    def test_regulatory_drop_and_other_slices(self, result):
        r = result.report
        reg = r.slice(SLICE_REGULATORY)
        assert -0.15 < reg.observed.delta < -0.05
        assert reg.observed.ci_high < 0 and reg.observed.n == 70
        assert reg.expected.delta == pytest.approx(-0.102, abs=0.005)   # без шума выборки
        for name in (SLICE_CONTRACTS, SLICE_PRODUCTS):
            assert r.slice(name).observed.delta == 0.0
        assert r.worst_slice().slice == SLICE_REGULATORY
        assert r.worst_slice(BASIS_EXPECTED).slice == SLICE_REGULATORY

    def test_cheaper_reranker_makes_the_system_more_expensive(self, result):
        r = result.report
        assert r.cost_components_delta["rerank"] < 0
        assert r.cost_components_delta[COST_HUMAN_REVIEW] > 1.0
        assert r.cost_delta_rub > 1.0
        cost = result.verdict.finding(CHECK_COST)
        assert cost.status == STATUS_FAIL and COST_HUMAN_REVIEW in cost.detail

    def test_unpaired_wilson_would_not_see_it(self, result):
        # две независимые оценки по 70 кейсов: ДИ долей перекрываются, парный тест на тех же кейсах видит падение
        reg = result.report.slice(SLICE_REGULATORY)
        n = reg.n

        def wilson(p, n, z=1.96):
            d = 1 + z * z / n
            c = (p + z * z / (2 * n)) / d
            h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
            return c - h, c + h

        lo_b, hi_b = wilson(reg.base_accuracy, n)
        lo_c, hi_c = wilson(reg.cand_accuracy, n)
        assert lo_b < hi_c and lo_c < hi_b
        assert reg.observed.ci_high < 0

    def test_deterministic(self, result):
        again = run_experiment(reranker_lite_experiment(), Evaluator(default_golden_set(500), seed=0), baseline())
        assert again.report == result.report
        assert again.verdict == result.verdict


@pytest.mark.unit
class TestCompareConfigs:
    def test_safe_change_is_approved(self):
        ev = Evaluator(default_golden_set(500), seed=0)
        exp = Experiment("exp-compression-03", "h", {"compression": 0.3},
                         (ExpectedEffect(METRIC_P95_S, DIRECTION_DECREASE, 0.05),
                          ExpectedEffect(METRIC_MEAN_COST, DIRECTION_DECREASE, 0.0)))
        res = run_experiment(exp, ev, baseline())
        assert res.verdict.approved, res.verdict.render()
        assert res.report.p95_delta_s < -0.05

    def test_baseline_run_is_reused(self):
        built = []

        def factory(cfg):
            built.append(cfg.version)
            return SimSystem(cfg, seed=0, record_traces=False)

        ev = Evaluator(default_golden_set(100), system_factory=factory)
        base = baseline()
        compare_configs(ev, base, base.with_(compression=0.3))
        compare_configs(ev, base, base.with_(compression=0.25))
        assert built.count(base.version) == 1 and len(built) == 3

    def test_policy_z_is_used(self):
        ev = Evaluator(default_golden_set(200), seed=0)
        base = baseline()
        cand = base.with_(reranker="lite")
        narrow, _ = compare_configs(ev, base, cand, policy=GatePolicy(z=1.0))
        wide, _ = compare_configs(ev, base, cand, policy=GatePolicy(z=3.0))
        a, b = narrow.slice(SLICE_REGULATORY).observed, wide.slice(SLICE_REGULATORY).observed
        assert b.ci_high - b.ci_low == pytest.approx(3 * (a.ci_high - a.ci_low))
