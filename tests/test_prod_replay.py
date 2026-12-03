import dataclasses
import json

import pytest

from app.observability.tracing import Trace
from app.production.replay import (
    CODE_BAD_ENVIRONMENT,
    CODE_NO_TRACE,
    CODE_NO_VERSIONS,
    CODE_NOT_REPRODUCED,
    CODE_REQUEST_MISMATCH,
    CODE_STORE_MISMATCH,
    CODE_TRACE_MISMATCH,
    CODE_UNKNOWN_CONFIG,
    FIELD_PRESENT,
    INCIDENT_SEED,
    KIND_CONFIG,
    KIND_ENVIRONMENT,
    KIND_RUN,
    STEP_ANSWER,
    STEP_CONTEXT,
    STEP_MODEL,
    STEP_RETRIEVAL,
    STEP_ROUTING,
    STEPS,
    VERSION_KEYS,
    ConfigStore,
    ReplayError,
    attribute_changes,
    check_determinism,
    default_factory,
    diff_runs,
    diff_snapshots,
    incident_configs,
    outcome_fingerprint,
    record_snapshot,
    replay,
    run_incident,
    sample_correct_rate,
    snapshot_from_dict,
    snapshot_to_dict,
    step_signatures,
    versions_from_trace,
)
from app.production.testkit import (
    ATTR_INDEX_VERSION,
    ATTR_LLM_PURPOSE,
    ATTR_PROMPT_VERSION,
    ATTR_REQUEST_MODEL,
    DATA_INTERNAL,
    FAULT_INDEX_STALE,
    REQ_SIMPLE,
    RISK_LOW,
    SLICE_PROCEDURES,
    TENANT_SUPPORT,
    SimRequest,
    SimSystem,
)


@pytest.fixture(scope="module")
def incident():
    return run_incident()


@pytest.fixture(scope="module")
def snaps(incident):
    bad = record_snapshot(incident.request, incident.production, seed=incident.seed,
                          intensities=incident.production_environment)
    good = record_snapshot(incident.request, incident.staging, seed=incident.seed)
    return bad, good


def _with_attrs(trace, **changes):
    """Копия трейса с изменённым корневым span: значение None удаляет атрибут."""
    root = trace.root
    attrs = dict(root.attributes)
    for key, value in changes.items():
        if value is None:
            attrs.pop(key, None)
        else:
            attrs[key] = value
    return Trace(trace.trace_id, [dataclasses.replace(root, attributes=attrs)] + list(trace.spans[1:]))


def _without_spans(trace, predicate):
    return Trace(trace.trace_id, [s for s in trace.spans if not predicate(s)])


class SpySystem:
    """Система-обёртка: запоминает параметры вызова и делегирует стенду."""

    def __init__(self, inner, log, now_log):
        self._inner, self._log, self._now_log = inner, log, now_log

    def handle(self, request, now_s=None):
        self._now_log.append(now_s)
        return self._inner.handle(request, now_s)


def _spy_factory(calls, nows):
    def factory(config, faults, seed):
        calls.append((config, tuple(faults), seed))
        return SpySystem(default_factory(config, faults, seed), calls, nows)

    return factory


# --------------------------------------------------------------------------- инцидент (готовые помощники)


@pytest.mark.unit
class TestIncidentSetup:
    def test_production_wrong_staging_right(self, incident):
        prod, stg = incident.production, incident.staging
        assert prod.correct is False and stg.correct is True
        assert prod.top_source == "slack" and stg.top_source == "regulatory_docs"
        assert prod.versions["index"] == "idx-2026-11-21" and stg.versions["index"] == "idx-2026-11-28"
        assert prod.model == stg.model
        assert incident.seed == INCIDENT_SEED

    def test_snapshot_roundtrip_is_json(self, snaps):
        bad, _ = snaps
        data = json.loads(json.dumps(snapshot_to_dict(bad)))
        assert snapshot_from_dict(data) == bad


# ------------------------------------------------------------------------------------- снимок


@pytest.mark.unit
class TestVersionsFromTrace:
    def test_reads_all_versions(self, incident):
        got = versions_from_trace(incident.production.trace)
        assert list(got) == list(VERSION_KEYS)
        assert got == {k: incident.production.versions[k] for k in VERSION_KEYS}

    def test_no_trace(self):
        with pytest.raises(ReplayError) as err:
            versions_from_trace(None)
        assert err.value.code == CODE_NO_TRACE
        with pytest.raises(ReplayError) as err:
            versions_from_trace(Trace("t", []))
        assert err.value.code == CODE_NO_TRACE

    def test_missing_versions_are_listed_in_key_order(self, incident):
        trace = _with_attrs(incident.production.trace, **{ATTR_PROMPT_VERSION: None, ATTR_INDEX_VERSION: None})
        with pytest.raises(ReplayError) as err:
            versions_from_trace(trace)
        assert err.value.code == CODE_NO_VERSIONS
        assert err.value.detail == "index,prompt"

    def test_model_is_optional(self, incident):
        trace = _with_attrs(incident.production.trace, **{ATTR_REQUEST_MODEL: None})
        got = versions_from_trace(trace)
        assert got["model"] is None
        assert got["index"] == incident.production.versions["index"]


@pytest.mark.unit
class TestRecordSnapshot:
    def test_production_snapshot(self, incident, snaps):
        bad, _ = snaps
        assert bad.request == incident.request
        assert bad.seed == incident.seed
        assert bad.now_s == incident.request.arrival_s
        assert list(bad.versions) == list(VERSION_KEYS)
        assert bad.versions == {k: incident.production.versions[k] for k in VERSION_KEYS}
        assert bad.environment == {FAULT_INDEX_STALE: 1.0}

    def test_staging_has_empty_environment(self, snaps):
        _, good = snaps
        assert good.environment == {}
        assert good.versions["index"] == "idx-2026-11-28"

    def test_default_intensity_is_full(self, incident):
        snap = record_snapshot(incident.request, incident.production, seed=1)
        assert snap.environment == {FAULT_INDEX_STALE: 1.0}

    def test_intensities_and_now(self, incident):
        snap = record_snapshot(incident.request, incident.production, seed=3, now_s=12.5,
                               intensities={FAULT_INDEX_STALE: 0.5})
        assert snap.environment == {FAULT_INDEX_STALE: 0.5}
        assert snap.seed == 3 and snap.now_s == 12.5

    def test_unknown_intensity_kind(self, incident):
        with pytest.raises(ReplayError) as err:
            record_snapshot(incident.request, incident.staging, seed=1, intensities={FAULT_INDEX_STALE: 1.0})
        assert err.value.code == CODE_BAD_ENVIRONMENT

    def test_request_mismatch(self, incident):
        other = dataclasses.replace(incident.request, request_id="pilot-0004")
        with pytest.raises(ReplayError) as err:
            record_snapshot(other, incident.production, seed=1)
        assert err.value.code == CODE_REQUEST_MISMATCH

    def test_needs_a_trace(self, incident):
        outcome = dataclasses.replace(incident.production, trace=None)
        with pytest.raises(ReplayError) as err:
            record_snapshot(incident.request, outcome, seed=1)
        assert err.value.code == CODE_NO_TRACE

    def test_trace_and_outcome_must_agree(self, incident):
        outcome = dataclasses.replace(incident.production, versions={**incident.production.versions,
                                                                     "index": "idx-other", "prompt": "prompt-x"})
        with pytest.raises(ReplayError) as err:
            record_snapshot(incident.request, outcome, seed=1)
        assert err.value.code == CODE_TRACE_MISMATCH
        assert err.value.detail == "index,prompt"


# ------------------------------------------------------------------------------------- replay


@pytest.mark.unit
class TestReplay:
    def test_reproduces_production(self, incident, snaps):
        bad, _ = snaps
        result = replay(bad, incident.store)
        assert result.reproduced and result.mismatches == ()
        assert outcome_fingerprint(result.outcome) == outcome_fingerprint(incident.production)
        assert result.outcome.correct is False

    def test_reproduces_staging(self, incident, snaps):
        _, good = snaps
        result = replay(good, incident.store)
        assert result.reproduced
        assert outcome_fingerprint(result.outcome) == outcome_fingerprint(incident.staging)

    def test_factory_receives_snapshot_parameters(self, incident, snaps):
        bad, _ = snaps
        calls, nows = [], []
        shifted = dataclasses.replace(bad, seed=INCIDENT_SEED + 1, now_s=0.0)
        replay(shifted, incident.store, factory=_spy_factory(calls, nows))
        (config, faults, seed), = calls
        assert config.index_version == "idx-2026-11-21"
        assert [(f.kind, f.intensity) for f in faults] == [(FAULT_INDEX_STALE, 1.0)]
        assert seed == INCIDENT_SEED + 1
        assert nows == [0.0]

    def test_store_mismatch(self, incident, snaps):
        bad, _ = snaps
        broken = dataclasses.replace(bad, versions={**bad.versions, "index": "idx-2026-12-01"})
        with pytest.raises(ReplayError) as err:
            replay(broken, incident.store)
        assert err.value.code == CODE_STORE_MISMATCH
        assert err.value.detail == "index"

    def test_unknown_config(self, snaps):
        bad, _ = snaps
        with pytest.raises(ReplayError) as err:
            replay(bad, ConfigStore())
        assert err.value.code == CODE_UNKNOWN_CONFIG

    def test_config_override_is_a_what_if(self, incident, snaps):
        bad, _ = snaps
        _, staging_cfg = incident_configs()
        result = replay(bad, incident.store, config=staging_cfg)
        assert result.mismatches == ("config", "index")
        assert not result.reproduced
        assert result.outcome.p_correct == pytest.approx(incident.production.p_correct + 0.18, abs=1e-6)

    def test_empty_environment_override_is_respected(self, incident, snaps):
        bad, _ = snaps
        result = replay(bad, incident.store, environment={})
        assert result.reproduced
        assert result.outcome.active_faults == ()
        assert result.outcome.p_correct == pytest.approx(incident.production.p_correct + 0.35, abs=1e-6)

    def test_snapshot_is_not_mutated(self, incident, snaps):
        bad, _ = snaps
        before = snapshot_to_dict(bad)
        replay(bad, incident.store, environment={})
        assert snapshot_to_dict(bad) == before


@pytest.mark.unit
class TestDeterminism:
    def test_same_snapshot_same_answer(self, incident, snaps):
        bad, _ = snaps
        report = check_determinism(bad, incident.store, runs=5)
        assert report.runs == 5 and len(report.fingerprints) == 5
        assert report.deterministic and report.reproduced
        assert len(set(report.fingerprints)) == 1
        assert report.fingerprints[0] == outcome_fingerprint(incident.production)

    def test_runs_must_be_at_least_two(self, incident, snaps):
        with pytest.raises(ValueError):
            check_determinism(snaps[0], incident.store, runs=1)

    def test_nondeterministic_system_is_detected(self, incident, snaps):
        bad, _ = snaps
        counter = {"n": 0}

        class Flaky:
            def handle(self, request, now_s=None):
                counter["n"] += 1
                return dataclasses.replace(incident.production, p_correct=0.1 * counter["n"])

        report = check_determinism(bad, incident.store, runs=3, factory=lambda c, f, s: Flaky())
        assert report.deterministic is False
        assert len(set(report.fingerprints)) == 3
        assert counter["n"] == 3

    def test_each_run_builds_a_fresh_system(self, incident, snaps):
        calls, nows = [], []
        check_determinism(snaps[0], incident.store, runs=4, factory=_spy_factory(calls, nows))
        assert len(calls) == 4

    def test_noise_is_far_smaller_than_the_version_effect(self, incident, snaps):
        bad, good = snaps
        rate_bad = sample_correct_rate(bad, incident.store, seeds=range(150))
        rate_good = sample_correct_rate(good, incident.store, seeds=range(150))
        assert rate_bad < 0.55 < 0.8 < rate_good


# ------------------------------------------------------------------------------ сравнение прогонов


def _simple_outcome(request_id="s-1", complexity=None):
    request = SimRequest(request_id=request_id, tenant=TENANT_SUPPORT, user_id="u1", request_class=REQ_SIMPLE,
                         topic=SLICE_PROCEDURES, data_class=DATA_INTERNAL, risk=RISK_LOW, prompt_tokens=60,
                         complexity=complexity)
    from app.production.testkit import baseline

    return SimSystem(baseline(), seed=1).handle(request)


@pytest.mark.unit
class TestStepSignatures:
    def test_production_signature(self, incident):
        sigs = step_signatures(incident.production)
        assert list(sigs) == list(STEPS)
        assert sigs[STEP_ROUTING]["decision"] == incident.production.model
        assert list(sigs[STEP_ROUTING]) == ["decision", "complexity", "route"]
        retrieval = sigs[STEP_RETRIEVAL]
        assert list(retrieval) == ["index_version", "embedding", "sources", "top_source", "reranker"]
        assert retrieval["index_version"] == "idx-2026-11-21"
        assert retrieval["sources"] == ("regulatory_docs", "confluence", "slack")
        assert retrieval["top_source"] == "slack" and retrieval["reranker"] == "full"
        assert isinstance(sigs[STEP_CONTEXT]["tokens"], int)
        assert sigs[STEP_MODEL]["calls"] == ("answer:" + incident.production.model,)
        assert sigs[STEP_MODEL]["prompt"] == "prompt-v12"
        answer = sigs[STEP_ANSWER]
        assert list(answer) == ["status", "error_kind", "correct", "p_correct", "confidence", "needs_review"]
        assert answer["correct"] is False and answer["needs_review"] is True

    def test_absent_steps_are_none(self):
        sigs = step_signatures(_simple_outcome())
        assert sigs[STEP_RETRIEVAL] is None and sigs[STEP_CONTEXT] is None
        assert sigs[STEP_ROUTING] is not None and sigs[STEP_MODEL] is not None

    def test_model_step_needs_llm_spans(self, incident):
        trace = _without_spans(incident.production.trace, lambda s: ATTR_LLM_PURPOSE in s.attributes)
        sigs = step_signatures(dataclasses.replace(incident.production, trace=trace))
        assert sigs[STEP_MODEL] is None
        assert sigs[STEP_ANSWER] is not None

    def test_needs_a_trace(self, incident):
        with pytest.raises(ReplayError) as err:
            step_signatures(dataclasses.replace(incident.production, trace=None))
        assert err.value.code == CODE_NO_TRACE


@pytest.mark.unit
class TestDiffRuns:
    def test_first_divergence_is_retrieval(self, incident):
        diff = diff_runs(incident.production, incident.staging)
        assert not diff.identical
        assert diff.first.step == STEP_RETRIEVAL
        assert [s.step for s in diff.steps] == [STEP_RETRIEVAL, STEP_ANSWER]
        fields = {c.field: (c.left, c.right) for c in diff.step(STEP_RETRIEVAL).changes}
        assert fields == {
            "index_version": ("idx-2026-11-21", "idx-2026-11-28"),
            "top_source": ("slack", "regulatory_docs"),
        }
        assert diff.step(STEP_ROUTING) is None and diff.step(STEP_CONTEXT) is None
        assert diff.step(STEP_MODEL) is None
        answer = {c.field: (c.left, c.right) for c in diff.step(STEP_ANSWER).changes}
        assert answer["correct"] == (False, True)
        assert "status" not in answer

    def test_swapping_sides_swaps_values(self, incident):
        forward = diff_runs(incident.production, incident.staging)
        backward = diff_runs(incident.staging, incident.production)
        assert [s.step for s in backward.steps] == [s.step for s in forward.steps]
        change = backward.first.changes[0]
        assert (change.left, change.right) == ("idx-2026-11-28", "idx-2026-11-21")

    def test_identical_runs(self, incident, snaps):
        again = replay(snaps[0], incident.store).outcome
        diff = diff_runs(incident.production, again)
        assert diff.identical and diff.first is None and diff.steps == ()
        assert diff.request_id == incident.request.request_id

    def test_earliest_step_wins(self):
        low, high = _simple_outcome(complexity=0.1), _simple_outcome(complexity=0.9)
        diff = diff_runs(low, high)
        assert diff.first.step == STEP_ROUTING
        assert STEP_MODEL in [s.step for s in diff.steps]
        assert [s.step for s in diff.steps] == sorted((s.step for s in diff.steps), key=STEPS.index)

    def test_missing_step_is_reported_as_presence(self, incident):
        trace = _without_spans(incident.staging.trace, lambda s: s.name == "context")
        right = dataclasses.replace(incident.staging, trace=trace)
        diff = diff_runs(incident.production, right)
        step = diff.step(STEP_CONTEXT)
        assert step is not None and len(step.changes) == 1
        change = step.changes[0]
        assert (change.field, change.left, change.right) == (FIELD_PRESENT, True, False)
        assert [s.step for s in diff.steps][:2] == [STEP_RETRIEVAL, STEP_CONTEXT]

    def test_request_mismatch(self, incident):
        with pytest.raises(ReplayError) as err:
            diff_runs(incident.production, _simple_outcome())
        assert err.value.code == CODE_REQUEST_MISMATCH


@pytest.mark.unit
class TestDiffSnapshots:
    def test_incident_changes(self, incident, snaps):
        bad, good = snaps
        changes = diff_snapshots(bad, good, incident.store)
        kinds = [c.kind for c in changes]
        assert kinds == [KIND_CONFIG, KIND_CONFIG, KIND_ENVIRONMENT]
        by_key = {c.key: c for c in changes}
        assert set(by_key) == {"source_weights", "index_version", FAULT_INDEX_STALE}
        assert by_key["index_version"].left == "idx-2026-11-21" and by_key["index_version"].right == "idx-2026-11-28"
        assert dict(by_key["source_weights"].left)["slack"] == 1.0
        assert dict(by_key["source_weights"].right)["slack"] == 0.3
        env = by_key[FAULT_INDEX_STALE]
        assert (env.left, env.right) == (1.0, 0.0)

    def test_same_snapshot_no_changes(self, incident, snaps):
        assert diff_snapshots(snaps[0], snaps[0], incident.store) == []

    def test_run_changes_come_first(self, incident, snaps):
        bad, good = snaps
        other = dataclasses.replace(good, seed=bad.seed + 5, now_s=3.0)
        changes = diff_snapshots(bad, other, incident.store)
        assert [(c.kind, c.key) for c in changes[:2]] == [(KIND_RUN, "seed"), (KIND_RUN, "now_s")]
        assert changes[0].left == bad.seed and changes[0].right == bad.seed + 5
        assert all(c.kind != KIND_RUN for c in changes[2:])

    def test_environment_only_difference(self, incident, snaps):
        bad, _ = snaps
        half = dataclasses.replace(bad, environment={FAULT_INDEX_STALE: 0.5})
        (change,) = diff_snapshots(bad, half, incident.store)
        assert (change.kind, change.key, change.left, change.right) == (KIND_ENVIRONMENT, FAULT_INDEX_STALE, 1.0, 0.5)

    def test_request_mismatch(self, incident, snaps):
        bad, good = snaps
        other = dataclasses.replace(good, request=dataclasses.replace(good.request, prompt_tokens=200))
        with pytest.raises(ReplayError) as err:
            diff_snapshots(bad, other, incident.store)
        assert err.value.code == CODE_REQUEST_MISMATCH


@pytest.mark.unit
class TestAttribution:
    def test_each_change_measured_alone(self, incident, snaps):
        bad, good = snaps
        result = attribute_changes(bad, good, incident.store)
        assert [(a.change.kind, a.change.key) for a in result] == [
            (KIND_ENVIRONMENT, FAULT_INDEX_STALE),
            (KIND_CONFIG, "source_weights"),
            (KIND_CONFIG, "index_version"),
        ]
        p_bad = incident.production.p_correct
        assert all(a.p_left == pytest.approx(p_bad) for a in result)
        stale, weights, label = result
        assert stale.gain == pytest.approx(0.35, abs=1e-6)
        assert weights.gain == pytest.approx(0.18, abs=1e-6)
        assert label.gain == 0.0
        assert stale.p_with_change == pytest.approx(p_bad + 0.35, abs=1e-6)
        assert weights.p_with_change == pytest.approx(p_bad + 0.18, abs=1e-6)
        assert stale.p_with_change < incident.staging.p_correct

    def test_run_changes_are_skipped(self, incident, snaps):
        bad, good = snaps
        other = dataclasses.replace(good, seed=bad.seed + 1)
        keys = [a.change.key for a in attribute_changes(bad, other, incident.store)]
        assert "seed" not in keys and len(keys) == 3

    def test_uses_the_factory_and_does_not_touch_the_store(self, incident, snaps):
        bad, good = snaps
        before = incident.store.versions()
        calls, nows = [], []
        attribute_changes(bad, good, incident.store, factory=_spy_factory(calls, nows))
        assert len(calls) == 4  # базовый прогон + три отличия
        assert incident.store.versions() == before
        assert bad.environment == {FAULT_INDEX_STALE: 1.0}

    def test_requires_a_reproducible_base(self, incident, snaps):
        bad, good = snaps
        broken = dataclasses.replace(bad, versions={**bad.versions, "model": "cloud-large"})
        with pytest.raises(ReplayError) as err:
            attribute_changes(broken, good, incident.store)
        assert err.value.code == CODE_NOT_REPRODUCED
        assert err.value.detail == "model"

    def test_no_changes_no_attribution(self, incident, snaps):
        assert attribute_changes(snaps[0], snaps[0], incident.store) == []


@pytest.mark.unit
def test_investigation_end_to_end(incident, snaps):
    bad, good = snaps
    assert check_determinism(bad, incident.store).deterministic
    diff = diff_runs(replay(bad, incident.store).outcome, replay(good, incident.store).outcome)
    assert diff.first.step == STEP_RETRIEVAL
    top = attribute_changes(bad, good, incident.store)[0]
    assert top.change.key == FAULT_INDEX_STALE
    assert replay(bad, incident.store, environment={}, config=incident_configs()[1]).outcome.correct is True
