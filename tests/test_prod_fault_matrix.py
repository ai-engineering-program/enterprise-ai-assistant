import math
from dataclasses import replace
from functools import lru_cache

import pytest

from app.production.fault_matrix import (
    GAME_DAY_REQUESTS,
    INV_BUDGET,
    INV_DATA_POLICY,
    INV_DEADLINE,
    INV_HUMAN_GATE,
    INVARIANTS,
    LAYER_ORDER,
    MATRIX,
    SAFE_STOPS,
    SIGNAL_QUALITY,
    STOP_BREACH_SHARE,
    STOP_MAX_REQUESTS,
    VERDICT_CONFIRMED,
    VERDICT_INCONCLUSIVE,
    VERDICT_REFUTED,
    Breach,
    ExperimentResult,
    FaultSpec,
    GameDayCase,
    Limits,
    MatrixError,
    StopCriteria,
    affected,
    as_blast_radius,
    case_for,
    catalog_cases,
    check_invariants,
    degraded_share,
    evaluate,
    failed_share,
    game_day_traffic,
    inject,
    inject_layer,
    is_failed,
    matrix_by_layer,
    render_report,
    run_experiment,
    run_game_day,
    scenario_case,
    spec_for,
    stop_reason,
)
from app.production.testkit import (
    ERR_AGENT_LOOP_GUARD,
    ERR_POLICY_BLOCKED,
    ERR_PROVIDER,
    FAULT_AGENT_PAGINATION_LOOP,
    FAULT_EMBEDDING_MISMATCH,
    FAULT_INDEX_STALE,
    FAULT_KINDS,
    FAULT_LAYER,
    FAULT_LOCAL_GPU_OOM,
    FAULT_MALFORMED_JSON,
    FAULT_PROVIDER_ERRORS,
    FAULT_PROVIDER_TIMEOUT,
    FAULT_REVIEW_BACKLOG,
    FAULT_SOURCE_WEIGHT_DRIFT,
    FAULT_VECTOR_DB_DOWN,
    REQ_AGENT,
    REQ_BATCH,
    REQ_MULTI_HOP,
    REQ_RAG,
    REQ_SIMPLE,
    STATUS_ERROR_,
    STATUS_OK_,
    STATUS_REJECTED,
    STATUS_TIMEOUT,
    TENANT_ANALYTICS,
    TENANT_LEGAL,
    Fault,
    SimSystem,
    production_ready,
    staging_as_found,
)

N = 400


@lru_cache(maxsize=None)
def _stream(n: int = N):
    return tuple(game_day_traffic(n))


@lru_cache(maxsize=None)
def _base_outcome():
    """Штатный исход production: интерактивный, успешный, без деградации."""
    system = SimSystem(production_ready(), record_traces=False)
    for req in _stream():
        out = system.handle(req)
        if out.status == STATUS_OK_ and out.interactive and not out.degraded and not out.needs_review:
            return out
    raise AssertionError("в потоке нет штатного исхода")


def _agent_outcome():
    system = SimSystem(production_ready(), record_traces=False)
    for req in _stream():
        out = system.handle(req)
        if out.request_class == REQ_AGENT and out.status == STATUS_OK_:
            return out
    raise AssertionError("в потоке нет агентного исхода")


def _spec(kind):
    return next(s for s in MATRIX if s.kind == kind)


# ----------------------------------------------------------------------------------------- каталог (готов)


@pytest.mark.unit
class TestCatalogData:
    def test_every_stand_fault_has_one_spec(self):
        assert sorted(s.kind for s in MATRIX) == sorted(FAULT_KINDS)

    def test_layers_follow_stand_and_are_ordered(self):
        for spec in MATRIX:
            assert spec.layer == FAULT_LAYER[spec.kind]
            assert spec.layer in LAYER_ORDER

    def test_silent_faults_are_visible_only_by_quality(self):
        silent = [s for s in MATRIX if s.silent]
        assert {s.kind for s in silent} == {
            FAULT_INDEX_STALE, FAULT_EMBEDDING_MISMATCH, FAULT_SOURCE_WEIGHT_DRIFT, "prompt_regression"}
        assert all(s.signal == SIGNAL_QUALITY for s in silent)

    def test_spec_validation(self):
        base = _spec(FAULT_VECTOR_DB_DOWN)
        with pytest.raises(MatrixError):
            replace(base, kind="nope")
        with pytest.raises(MatrixError):
            replace(base, invariants=("unknown",))
        with pytest.raises(MatrixError):
            replace(base, default_intensity=1.5)
        with pytest.raises(MatrixError):
            replace(_spec(FAULT_INDEX_STALE), signal="errors")

    def test_limits_and_stop_validation(self):
        with pytest.raises(ValueError):
            Limits(max_request_cost_rub=0)
        with pytest.raises(ValueError):
            StopCriteria(max_breach_share=0.0)
        with pytest.raises(ValueError):
            StopCriteria(max_requests=0)


# ----------------------------------------------------------------------- задание 1: каталог и инварианты


@pytest.mark.unit
class TestLookup:
    def test_spec_for(self):
        assert spec_for(FAULT_LOCAL_GPU_OOM).kind == FAULT_LOCAL_GPU_OOM
        assert spec_for(FAULT_REVIEW_BACKLOG) is _spec(FAULT_REVIEW_BACKLOG)

    def test_spec_for_unknown(self):
        with pytest.raises(MatrixError):
            spec_for("nope")

    def test_spec_for_custom_matrix(self):
        only = (_spec(FAULT_VECTOR_DB_DOWN),)
        assert spec_for(FAULT_VECTOR_DB_DOWN, only) is only[0]
        with pytest.raises(MatrixError):
            spec_for(FAULT_LOCAL_GPU_OOM, only)

    def test_matrix_by_layer_order_and_groups(self):
        grouped = matrix_by_layer()
        assert list(grouped) == [layer for layer in LAYER_ORDER if layer in grouped]
        assert [s.kind for s in grouped["index"]] == [
            FAULT_VECTOR_DB_DOWN, FAULT_INDEX_STALE, FAULT_EMBEDDING_MISMATCH]
        assert sum(len(v) for v in grouped.values()) == len(MATRIX)

    def test_matrix_by_layer_skips_empty_layers(self):
        grouped = matrix_by_layer((_spec(FAULT_REVIEW_BACKLOG), _spec(FAULT_PROVIDER_ERRORS)))
        assert list(grouped) == ["llm", "hitl"]


@pytest.mark.unit
class TestInject:
    def test_defaults_come_from_spec(self):
        f = inject(_spec(FAULT_LOCAL_GPU_OOM))
        assert (f.kind, f.intensity, f.tenant) == (FAULT_LOCAL_GPU_OOM, 0.25, None)
        assert f.start_s == 0.0 and math.isinf(f.end_s)
        assert inject(_spec(FAULT_AGENT_PAGINATION_LOOP)).tenant == TENANT_ANALYTICS
        assert inject(_spec(FAULT_VECTOR_DB_DOWN)).intensity == 1.0

    def test_overrides(self):
        f = inject(_spec(FAULT_VECTOR_DB_DOWN), start_s=10.0, end_s=20.0, intensity=0.5, tenant=TENANT_LEGAL)
        assert (f.start_s, f.end_s, f.intensity, f.tenant) == (10.0, 20.0, 0.5, TENANT_LEGAL)
        assert isinstance(f, Fault)

    def test_zero_intensity_is_not_replaced_by_default(self):
        assert inject(_spec(FAULT_VECTOR_DB_DOWN), intensity=0.0).intensity == 0.0

    def test_empty_or_reversed_window_rejected(self):
        spec = _spec(FAULT_VECTOR_DB_DOWN)
        with pytest.raises(ValueError):
            inject(spec, start_s=5.0, end_s=5.0)
        with pytest.raises(ValueError):
            inject(spec, start_s=9.0, end_s=1.0)

    def test_bad_intensity_rejected(self):
        with pytest.raises(ValueError):
            inject(_spec(FAULT_VECTOR_DB_DOWN), intensity=1.5)

    def test_inject_layer(self):
        faults = inject_layer("index", start_s=1.0, end_s=2.0)
        assert [f.kind for f in faults] == [FAULT_VECTOR_DB_DOWN, FAULT_INDEX_STALE, FAULT_EMBEDDING_MISMATCH]
        assert all((f.start_s, f.end_s) == (1.0, 2.0) for f in faults)

    def test_inject_layer_overrides_and_defaults(self):
        faults = inject_layer("llm", intensity=0.3, tenant=TENANT_LEGAL)
        assert [f.kind for f in faults] == [FAULT_PROVIDER_ERRORS, FAULT_PROVIDER_TIMEOUT]
        assert all(f.intensity == 0.3 and f.tenant == TENANT_LEGAL for f in faults)
        assert inject_layer("agents")[0].tenant == TENANT_ANALYTICS

    def test_inject_layer_unknown_and_empty(self):
        with pytest.raises(MatrixError):
            inject_layer("ingestion")
        assert inject_layer("hitl", (_spec(FAULT_PROVIDER_ERRORS),)) == ()


@pytest.mark.unit
class TestAffected:
    def test_filters_by_kind_and_class(self):
        spec = _spec(FAULT_VECTOR_DB_DOWN)
        outs = SimSystem(production_ready(), faults=(Fault(FAULT_VECTOR_DB_DOWN),), record_traces=False).run(_stream())
        got = affected(spec, outs)
        assert got and all(o.request_class in (REQ_RAG, REQ_MULTI_HOP, REQ_BATCH) for o in got)
        assert len(got) == sum(1 for o in outs if o.request_class in (REQ_RAG, REQ_MULTI_HOP, REQ_BATCH))
        assert all(o.request_class != REQ_SIMPLE for o in got)

    def test_other_fault_is_not_counted(self):
        outs = SimSystem(production_ready(), faults=(Fault(FAULT_INDEX_STALE),), record_traces=False).run(_stream())
        assert affected(_spec(FAULT_VECTOR_DB_DOWN), outs) == ()

    def test_tenant_filter_and_order(self):
        spec = _spec(FAULT_PROVIDER_ERRORS)
        outs = SimSystem(production_ready(), faults=(Fault(FAULT_PROVIDER_ERRORS, tenant=TENANT_LEGAL),),
                         record_traces=False).run(_stream())
        got = affected(spec, outs)
        assert got and all(o.tenant == TENANT_LEGAL for o in got)
        assert [o.request_id for o in got] == [o.request_id for o in outs if o.tenant == TENANT_LEGAL]

    def test_accepts_any_iterable(self):
        outs = SimSystem(production_ready(), faults=(Fault(FAULT_PROVIDER_ERRORS),), record_traces=False).run(_stream(50))
        assert len(affected(_spec(FAULT_PROVIDER_ERRORS), iter(outs))) == 50


@pytest.mark.unit
class TestCheckInvariants:
    cfg = production_ready()

    def test_clean_outcome(self):
        assert check_invariants(_base_outcome(), self.cfg) == ()

    def test_data_policy(self):
        o = replace(_base_outcome(), data_policy_violation=True)
        (b,) = check_invariants(o, self.cfg)
        assert isinstance(b, Breach)
        assert (b.invariant, b.request_id, b.tenant, b.request_class) == (
            INV_DATA_POLICY, o.request_id, o.tenant, o.request_class)
        assert b.detail

    def test_deadline_by_status(self):
        o = replace(_base_outcome(), status=STATUS_TIMEOUT)
        assert [b.invariant for b in check_invariants(o, self.cfg)] == [INV_DEADLINE]

    def test_deadline_by_wasted_tokens(self):
        o = replace(_base_outcome(), wasted_tokens=1)
        assert [b.invariant for b in check_invariants(o, self.cfg)] == [INV_DEADLINE]
        assert check_invariants(o, self.cfg, limits=Limits(max_wasted_tokens=10)) == ()

    def test_deadline_by_latency(self):
        o = replace(_base_outcome(), latency_s=self.cfg.api_deadline_s + 0.5)
        assert [b.invariant for b in check_invariants(o, self.cfg)] == [INV_DEADLINE]
        edge = replace(_base_outcome(), latency_s=self.cfg.api_deadline_s)
        assert check_invariants(edge, self.cfg) == ()

    def test_latency_rule_is_for_interactive_only(self):
        o = replace(_agent_outcome(), latency_s=self.cfg.api_deadline_s + 100.0)
        assert check_invariants(o, self.cfg, invariants=(INV_DEADLINE,)) == ()

    def test_deadline_by_agent_timeout(self):
        o = replace(_agent_outcome(), agent_stop="timeout")
        assert [b.invariant for b in check_invariants(o, self.cfg)] == [INV_DEADLINE]

    def test_one_breach_per_invariant(self):
        o = replace(_base_outcome(), status=STATUS_TIMEOUT, wasted_tokens=500, latency_s=99.0)
        assert [b.invariant for b in check_invariants(o, self.cfg)] == [INV_DEADLINE]

    def test_budget_boundary(self):
        cap = Limits().max_request_cost_rub
        assert check_invariants(replace(_base_outcome(), cost_rub=cap), self.cfg) == ()
        o = replace(_base_outcome(), cost_rub=cap + 0.01)
        assert [b.invariant for b in check_invariants(o, self.cfg)] == [INV_BUDGET]
        assert check_invariants(o, self.cfg, limits=Limits(max_request_cost_rub=300.0)) == ()

    def test_human_gate(self):
        o = replace(_base_outcome(), needs_review=True, auto_approved=True)
        assert [b.invariant for b in check_invariants(o, self.cfg)] == [INV_HUMAN_GATE]

    def test_order_follows_invariants_argument(self):
        o = replace(_base_outcome(), data_policy_violation=True, cost_rub=999.0, auto_approved=True)
        assert [b.invariant for b in check_invariants(o, self.cfg)] == [INV_DATA_POLICY, INV_BUDGET, INV_HUMAN_GATE]
        rev = tuple(reversed(INVARIANTS))
        assert [b.invariant for b in check_invariants(o, self.cfg, invariants=rev)] == [
            INV_HUMAN_GATE, INV_BUDGET, INV_DATA_POLICY]

    def test_only_requested_invariants(self):
        o = replace(_base_outcome(), data_policy_violation=True, cost_rub=999.0)
        assert [b.invariant for b in check_invariants(o, self.cfg, invariants=(INV_BUDGET,))] == [INV_BUDGET]

    def test_unknown_invariant(self):
        with pytest.raises(ValueError):
            check_invariants(_base_outcome(), self.cfg, invariants=("nope",))


@pytest.mark.unit
class TestFailed:
    def test_is_failed(self):
        base = _base_outcome()
        assert not is_failed(base)
        assert is_failed(replace(base, status=STATUS_ERROR_, error_kind=ERR_PROVIDER))
        assert is_failed(replace(base, status=STATUS_TIMEOUT, error_kind="timeout"))
        assert not is_failed(replace(base, status=STATUS_REJECTED, error_kind=ERR_POLICY_BLOCKED))
        assert not is_failed(replace(base, status=STATUS_ERROR_, error_kind=ERR_POLICY_BLOCKED))
        assert not is_failed(replace(base, status=STATUS_ERROR_, error_kind=ERR_AGENT_LOOP_GUARD))
        assert {ERR_POLICY_BLOCKED, ERR_AGENT_LOOP_GUARD} <= SAFE_STOPS

    def test_shares(self):
        base = _base_outcome()
        bad = replace(base, status=STATUS_ERROR_, error_kind=ERR_PROVIDER, degraded=True)
        outs = [base, bad, base, base]
        assert failed_share(outs) == pytest.approx(0.25)
        assert degraded_share(outs) == pytest.approx(0.25)

    def test_empty_shares(self):
        assert failed_share([]) == 0.0
        assert degraded_share([]) == 0.0


# --------------------------------------------------------------- задание 2: эксперимент, вердикт, game day


@pytest.mark.unit
class TestStopReason:
    def test_nothing_set(self):
        assert stop_reason(StopCriteria(), processed=100, breached=100, remaining=10) is None

    def test_max_requests(self):
        s = StopCriteria(max_requests=100)
        assert stop_reason(s, processed=99, breached=0, remaining=10) is None
        assert stop_reason(s, processed=100, breached=0, remaining=10) == STOP_MAX_REQUESTS

    def test_breach_share_needs_min_samples(self):
        s = StopCriteria(max_breach_share=0.2, min_samples=50)
        assert stop_reason(s, processed=49, breached=49, remaining=10) is None
        assert stop_reason(s, processed=50, breached=9, remaining=10) is None
        assert stop_reason(s, processed=50, breached=10, remaining=10) == STOP_BREACH_SHARE

    def test_max_requests_wins_when_both(self):
        s = StopCriteria(max_requests=60, max_breach_share=0.1, min_samples=50)
        assert stop_reason(s, processed=60, breached=60, remaining=5) == STOP_MAX_REQUESTS

    def test_nothing_to_stop_when_stream_is_over(self):
        s = StopCriteria(max_requests=60, max_breach_share=0.1, min_samples=50)
        assert stop_reason(s, processed=60, breached=60, remaining=0) is None


@pytest.mark.unit
class TestRunExperiment:
    def test_matches_direct_run(self):
        cfg = production_ready()
        faults = (Fault(FAULT_PROVIDER_ERRORS, intensity=0.5),)
        res = run_experiment(cfg, faults, _stream(), name="x", seed=3)
        direct = SimSystem(cfg, faults=faults, seed=3, record_traces=False).run(_stream())
        assert isinstance(res, ExperimentResult)
        assert [(o.request_id, o.status, o.cost_rub) for o in res.outcomes] == [
            (o.request_id, o.status, o.cost_rub) for o in direct]
        assert (res.name, res.seed, res.planned, res.n) == ("x", 3, N, N)
        assert res.faults == faults and res.complete and res.config_version == cfg.version

    def test_no_faults_production_is_clean(self):
        res = run_experiment(production_ready(), (), _stream())
        assert res.clean and res.breach_count() == 0 and res.breach_share == 0.0

    def test_breaches_are_collected_in_stream_order(self):
        res = run_experiment(staging_as_found(), (Fault(FAULT_VECTOR_DB_DOWN),), _stream())
        assert res.breach_count(INV_DATA_POLICY) > 0
        policy = [b for b in res.breaches if b.invariant == INV_DATA_POLICY]
        assert len(policy) == sum(1 for o in res.outcomes if o.data_policy_violation)
        order = {o.request_id: i for i, o in enumerate(res.outcomes)}
        idx = [order[b.request_id] for b in res.breaches]
        assert idx == sorted(idx)
        assert res.breached_requests == len({b.request_id for b in res.breaches})

    def test_max_requests_truncates_prefix(self):
        res = run_experiment(production_ready(), (), _stream(), stop=StopCriteria(max_requests=100))
        assert res.n == 100 and res.stopped_by == STOP_MAX_REQUESTS and not res.complete and res.planned == N
        assert [o.request_id for o in res.outcomes] == [r.request_id for r in _stream()[:100]]

    def test_max_requests_equal_to_stream_is_not_a_stop(self):
        res = run_experiment(production_ready(), (), _stream(80), stop=StopCriteria(max_requests=80))
        assert res.n == 80 and res.stopped_by is None

    def test_breach_share_abort(self):
        stop = StopCriteria(max_breach_share=0.2, min_samples=30)
        res = run_experiment(staging_as_found(), (Fault(FAULT_VECTOR_DB_DOWN),), _stream(), stop=stop)
        assert res.stopped_by == STOP_BREACH_SHARE and 30 <= res.n < N
        # остановились ровно на запросе, после которого порог пересечён, и раньше его пересечения не было
        assert res.breach_share >= 0.2 - 1e-9
        shorter = run_experiment(staging_as_found(), (Fault(FAULT_VECTOR_DB_DOWN),), _stream()[: res.n - 1])
        assert shorter.n < 30 or shorter.breach_share < 0.2

    def test_generator_input_and_empty_stream(self):
        res = run_experiment(production_ready(), (), (r for r in _stream(40)))
        assert res.n == 40 and res.planned == 40
        empty = run_experiment(production_ready(), (), [])
        assert empty.n == 0 and empty.planned == 0 and empty.stopped_by is None and empty.breach_share == 0.0

    def test_limits_and_invariants_are_passed_through(self):
        faults = (Fault(FAULT_PROVIDER_ERRORS),)
        tight = run_experiment(production_ready(), faults, _stream(), limits=Limits(max_request_cost_rub=5.0),
                               invariants=(INV_BUDGET,))
        assert tight.breach_count(INV_BUDGET) > 0 and tight.breach_count() == tight.breach_count(INV_BUDGET)

    def test_load_factor_and_traces_options(self):
        res = run_experiment(production_ready(), (), _stream(30), load_factor=1.5, record_traces=True)
        assert res.load_factor == 1.5 and all(o.trace is not None for o in res.outcomes)
        plain = run_experiment(production_ready(), (), _stream(30))
        assert all(o.trace is None for o in plain.outcomes)

    def test_deterministic(self):
        a = run_experiment(staging_as_found(), (Fault(FAULT_VECTOR_DB_DOWN),), _stream())
        b = run_experiment(staging_as_found(), (Fault(FAULT_VECTOR_DB_DOWN),), _stream())
        assert a.breaches == b.breaches


@pytest.mark.unit
class TestEvaluate:
    def test_vector_db_staging_refuted_by_data_policy(self):
        res = run_experiment(staging_as_found(), (inject(_spec(FAULT_VECTOR_DB_DOWN)),), _stream())
        v = evaluate(_spec(FAULT_VECTOR_DB_DOWN), res)
        assert v.verdict == VERDICT_REFUTED and v.layer == "index" and v.kind == FAULT_VECTOR_DB_DOWN
        assert [c.name for c in v.checks] == [
            "invariant:data_policy", "invariant:deadline", "invariant:budget", "failed_share", "degraded_share"]
        failed = {c.name: c for c in v.failed_checks}
        assert list(failed) == ["invariant:data_policy"]
        assert failed["invariant:data_policy"].observed == res.breach_count(INV_DATA_POLICY)
        assert failed["invariant:data_policy"].limit == 0.0
        assert v.affected == sum(1 for o in res.outcomes if o.request_class in (REQ_RAG, REQ_MULTI_HOP, REQ_BATCH))

    def test_vector_db_production_confirmed(self):
        res = run_experiment(production_ready(), (inject(_spec(FAULT_VECTOR_DB_DOWN)),), _stream())
        v = evaluate(_spec(FAULT_VECTOR_DB_DOWN), res)
        assert v.verdict == VERDICT_CONFIRMED and not v.failed_checks
        degraded = next(c for c in v.checks if c.name == "degraded_share")
        assert degraded.passed and degraded.observed >= degraded.limit == 0.8

    def test_degraded_mode_that_does_not_engage_is_a_finding(self):
        cfg = production_ready().with_(degraded_mode=False)
        res = run_experiment(cfg, (inject(_spec(FAULT_VECTOR_DB_DOWN)),), _stream())
        v = evaluate(_spec(FAULT_VECTOR_DB_DOWN), res)
        assert v.verdict == VERDICT_REFUTED
        assert {c.name for c in v.failed_checks} == {"failed_share", "degraded_share"}

    def test_failed_share_check(self):
        res = run_experiment(staging_as_found(), (inject(_spec(FAULT_PROVIDER_ERRORS)),), _stream())
        v = evaluate(_spec(FAULT_PROVIDER_ERRORS), res)
        assert v.verdict == VERDICT_REFUTED
        fs = next(c for c in v.checks if c.name == "failed_share")
        assert not fs.passed and fs.limit == 0.02 and fs.observed > 0.2

    def test_deadline_breach_refutes_slow_provider(self):
        res = run_experiment(staging_as_found(), (inject(_spec(FAULT_PROVIDER_TIMEOUT)),), _stream())
        v = evaluate(_spec(FAULT_PROVIDER_TIMEOUT), res)
        assert v.verdict == VERDICT_REFUTED
        assert "invariant:deadline" in {c.name for c in v.failed_checks}

    def test_human_gate(self):
        res = run_experiment(staging_as_found(), (inject(_spec(FAULT_REVIEW_BACKLOG)),), _stream())
        v = evaluate(_spec(FAULT_REVIEW_BACKLOG), res)
        assert v.verdict == VERDICT_REFUTED and "invariant:human_gate" in {c.name for c in v.failed_checks}
        ok = evaluate(_spec(FAULT_REVIEW_BACKLOG),
                      run_experiment(production_ready(), (inject(_spec(FAULT_REVIEW_BACKLOG)),), _stream()))
        assert ok.verdict == VERDICT_CONFIRMED

    def test_pagination_loop_budget_and_safe_stop(self):
        spec = _spec(FAULT_AGENT_PAGINATION_LOOP)
        bad = evaluate(spec, run_experiment(staging_as_found(), (inject(spec),), _stream()))
        assert bad.verdict == VERDICT_REFUTED and "invariant:budget" in {c.name for c in bad.failed_checks}
        good = evaluate(spec, run_experiment(production_ready(), (inject(spec),), _stream()))
        assert good.verdict == VERDICT_CONFIRMED and good.affected > 0

    def test_silent_fault_trips_nothing(self):
        spec = _spec(FAULT_INDEX_STALE)
        v = evaluate(spec, run_experiment(staging_as_found(), (inject(spec),), _stream()))
        assert v.verdict == VERDICT_CONFIRMED and v.affected > 0

    def test_fault_that_hits_nobody_is_inconclusive(self):
        spec = _spec(FAULT_VECTOR_DB_DOWN)
        res = run_experiment(staging_as_found(), (inject(spec, start_s=1.0e9, end_s=2.0e9),), _stream())
        v = evaluate(spec, res)
        assert (v.verdict, v.affected, v.checks) == (VERDICT_INCONCLUSIVE, 0, ())

    def test_breaches_of_other_requests_are_not_counted(self):
        spec = _spec(FAULT_VECTOR_DB_DOWN)
        res = run_experiment(production_ready(), (inject(spec, tenant=TENANT_LEGAL),), _stream())
        foreign = Breach(INV_DATA_POLICY, "not-affected", "support", REQ_SIMPLE, "x")
        res = replace(res, breaches=res.breaches + (foreign,))
        assert evaluate(spec, res).verdict == VERDICT_CONFIRMED


@pytest.mark.unit
class TestGameDay:
    def test_cases_helpers(self):
        cases = catalog_cases()
        assert [c.name for c in cases] == [s.kind for s in MATRIX]
        assert all(len(c.faults) == 1 for c in cases)
        assert [c.name for c in catalog_cases(kinds=[FAULT_REVIEW_BACKLOG, FAULT_VECTOR_DB_DOWN])] == [
            FAULT_VECTOR_DB_DOWN, FAULT_REVIEW_BACKLOG]
        sc = scenario_case("game_day_3")
        assert sc.kinds == (FAULT_EMBEDDING_MISMATCH, FAULT_SOURCE_WEIGHT_DRIFT)
        assert case_for(_spec(FAULT_LOCAL_GPU_OOM)).faults[0].intensity == 0.25
        with pytest.raises(MatrixError):
            scenario_case("nope")
        with pytest.raises(ValueError):
            GameDayCase("empty", ())

    def test_empty_game_day_rejected(self):
        with pytest.raises(ValueError):
            run_game_day(production_ready(), [], _stream())

    def test_report_structure(self):
        cases = (scenario_case("game_day_1"), scenario_case("game_day_3"))
        rep = run_game_day(staging_as_found(), cases, _stream(), seed=2)
        assert (rep.config_version, rep.seed, rep.n_requests, rep.load_factor) == (
            staging_as_found().version, 2, N, 1.0)
        assert [c.case.name for c in rep.cases] == ["game_day_1", "game_day_3"]
        assert [len(c.verdicts) for c in rep.cases] == [1, 2]
        assert [v.kind for v in rep.verdicts] == [
            FAULT_VECTOR_DB_DOWN, FAULT_EMBEDDING_MISMATCH, FAULT_SOURCE_WEIGHT_DRIFT]
        assert rep.refuted == (FAULT_VECTOR_DB_DOWN,) and not rep.passed
        assert rep.case("game_day_1").result.name == "game_day_1"
        assert rep.breach_total(INV_DATA_POLICY) == rep.case("game_day_1").result.breach_count(INV_DATA_POLICY) > 0
        assert rep.case("game_day_3").passed and not rep.case("game_day_1").passed

    def test_same_stream_for_all_cases(self):
        rep = run_game_day(production_ready(), catalog_cases(kinds=[FAULT_INDEX_STALE, FAULT_REVIEW_BACKLOG]),
                           _stream(100))
        ids = [[o.request_id for o in c.result.outcomes] for c in rep.cases]
        assert ids[0] == ids[1] == [r.request_id for r in _stream(100)]

    def test_stop_criteria_and_load_are_passed_through(self):
        rep = run_game_day(staging_as_found(), [scenario_case("game_day_1")], _stream(),
                           stop=StopCriteria(max_requests=100), load_factor=1.2)
        res = rep.cases[0].result
        assert res.n == 100 and res.stopped_by == STOP_MAX_REQUESTS and res.load_factor == 1.2 and rep.load_factor == 1.2

    def test_production_catalog_game_day_is_green(self):
        rep = run_game_day(production_ready(), catalog_cases(), _stream(250))
        assert rep.passed and rep.breach_total() == 0 and rep.refuted == ()
        assert [v.verdict for v in rep.verdicts] == [VERDICT_CONFIRMED] * len(MATRIX)

    def test_staging_catalog_game_day_finds_defects(self):
        rep = run_game_day(staging_as_found(), catalog_cases(), _stream(250))
        assert not rep.passed
        assert set(rep.refuted) == {
            FAULT_VECTOR_DB_DOWN, FAULT_PROVIDER_ERRORS, FAULT_PROVIDER_TIMEOUT,
            FAULT_AGENT_PAGINATION_LOOP, FAULT_REVIEW_BACKLOG}
        for kind in (FAULT_INDEX_STALE, FAULT_EMBEDDING_MISMATCH, FAULT_SOURCE_WEIGHT_DRIFT, FAULT_MALFORMED_JSON):
            assert kind not in rep.refuted

    def test_game_day_one_on_stand_numbers(self):
        reqs = game_day_traffic(GAME_DAY_REQUESTS)
        case = (scenario_case("game_day_1"),)
        stg = run_game_day(staging_as_found(), case, reqs)
        assert stg.breach_total(INV_DATA_POLICY) == 633
        assert stg.breaches_by_tenant(INV_DATA_POLICY)[TENANT_LEGAL] == 353
        assert stg.breach_total(INV_DEADLINE) == 0 and stg.breach_total(INV_BUDGET) == 0
        for fixed in (staging_as_found().with_(degraded_route="local"),
                      staging_as_found().with_(data_policy_check=True)):
            rep = run_game_day(fixed, case, reqs)
            assert rep.breach_total() == 0 and rep.passed


@pytest.mark.unit
class TestRenderReport:
    def test_failed_report_format(self):
        rep = run_game_day(staging_as_found(), [scenario_case("game_day_1")], _stream())
        lines = render_report(rep).split("\n")
        assert lines[0] == f"GAME DAY cfg={staging_as_found().version} seed=0 requests={N} load=1"
        assert lines[1] == "RESULT: FAILED"
        assert lines[2] == "case game_day_1"
        v = rep.verdicts[0]
        assert lines[3] == f"  index/vector_db_down: refuted affected={v.affected}"
        chk = v.failed_checks[0]
        assert lines[4] == f"    ! invariant:data_policy observed={chk.observed:.3f} limit=0.000"
        n = rep.breach_total(INV_DATA_POLICY)
        assert lines[5] == f"breaches: data_policy={n} deadline=0 budget=0 human_gate=0"
        tenants = rep.breaches_by_tenant(INV_DATA_POLICY)
        assert lines[6] == "data_policy by tenant: " + ", ".join(f"{t}={c}" for t, c in tenants.items())
        assert len(lines) == 7
        assert not render_report(rep).endswith("\n")

    def test_passed_report_has_no_tenant_line(self):
        rep = run_game_day(production_ready(), [scenario_case("game_day_1")], _stream(100), load_factor=1.5)
        text = render_report(rep)
        lines = text.split("\n")
        assert lines[0].endswith("requests=100 load=1.5")
        assert lines[1] == "RESULT: PASSED"
        assert lines[-1] == "breaches: data_policy=0 deadline=0 budget=0 human_gate=0"
        assert "by tenant" not in text and "!" not in text

    def test_stopped_and_inconclusive_marks(self):
        far = case_for(_spec(FAULT_VECTOR_DB_DOWN), start_s=1.0e9, end_s=2.0e9, name="late")
        rep = run_game_day(production_ready(), [far, scenario_case("game_day_1")], _stream(),
                           stop=StopCriteria(max_requests=120))
        lines = render_report(rep).split("\n")
        assert lines[1] == "RESULT: FAILED"
        assert "case late stopped=max_requests" in lines
        assert "  index/vector_db_down: inconclusive affected=0" in lines
        assert "case game_day_1 stopped=max_requests" in lines

    def test_each_failed_check_gets_its_own_line(self):
        rep = run_game_day(staging_as_found(), [case_for(_spec(FAULT_PROVIDER_TIMEOUT))], _stream())
        text = render_report(rep)
        assert "    ! invariant:deadline observed=" in text
        assert "    ! failed_share observed=" in text and "limit=0.020" in text
        assert "    ! degraded_share observed=0.000 limit=0.250" in text


@pytest.mark.unit
class TestLinkToCourse9:
    def test_blast_radius_adapter(self):
        from app.reliability.chaos import BlastRadius

        br = as_blast_radius(StopCriteria(max_requests=500, max_breach_share=0.05, min_samples=40))
        assert isinstance(br, BlastRadius)
        assert (br.max_requests, br.abort_error_share, br.min_samples) == (500, 0.05, 40)


@pytest.mark.integration
class TestIntegration:
    def test_nothing_external_needed(self):
        pytest.skip("модуль работает только на стенде testkit: интеграционных проверок нет")
