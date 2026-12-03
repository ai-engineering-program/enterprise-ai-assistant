from functools import lru_cache
from types import SimpleNamespace

import pytest

from app.production.silent_faults import (
    DAY_S,
    EVENT_CANARY,
    EVENT_FEEDBACK,
    EVENT_LABEL,
    EVENT_REQUEST,
    HOUR_S,
    KIND_EMBEDDING_CONFIG,
    MITIGATION_ACTION_S,
    SILENT_KINDS,
    Alert,
    CanaryPolicy,
    DailyProfile,
    Injection,
    JudgePolicy,
    MitigationPlan,
    SilentFaultError,
    StreamConfig,
    build_events,
    build_injection,
    default_detectors,
    false_alarms,
    judge_events,
    lost_answers,
    replay_events,
    select_canaries,
    time_to_detect,
    time_to_mitigate,
)
from app.production.testkit import (
    FAULT_EMBEDDING_MISMATCH,
    FAULT_INDEX_STALE,
    FAULT_PROMPT_REGRESSION,
    SILENT_FAULTS,
    STATUS_OK_,
    TENANT_ANALYTICS,
    TENANT_LEGAL,
    Fault,
    SimSystem,
    production_ready,
    traffic,
)

T0 = 1 * DAY_S + 14 * HOUR_S
MINI = StreamConfig(
    duration_s=2.5 * DAY_S,
    warmup_s=DAY_S,
    profile=DailyProfile(peak_rps=0.1),
    judge=JudgePolicy(sample_rate=0.2),
)
VOLUME = 0.5


def _alert(at_s, name="d"):
    return Alert(name, at_s, "test")


# ------------------------------------------------------------------------------ инъекторы


@pytest.mark.unit
class TestBuildInjection:
    def test_fault_injection_is_scoped_in_time_and_intensity(self):
        inj = build_injection(FAULT_PROMPT_REGRESSION, start_s=T0)
        assert isinstance(inj, Injection)
        assert inj.faults == (Fault(FAULT_PROMPT_REGRESSION, start_s=T0, intensity=1.0, tenant=None),)
        assert inj.broken_config is None
        assert inj.start_s == T0
        assert inj.config.version == production_ready().version

    def test_intensity_and_tenant_are_passed_to_fault(self):
        inj = build_injection(FAULT_EMBEDDING_MISMATCH, start_s=T0, intensity=0.25, tenant=TENANT_ANALYTICS)
        (fault,) = inj.faults
        assert fault.intensity == 0.25
        assert fault.tenant == TENANT_ANALYTICS
        assert fault.start_s == T0
        assert inj.tenant == TENANT_ANALYTICS

    def test_only_index_stale_freezes_the_index(self):
        assert build_injection(FAULT_INDEX_STALE, start_s=T0).freeze_index is True
        for kind in SILENT_KINDS:
            if kind != FAULT_INDEX_STALE:
                assert build_injection(kind, start_s=T0).freeze_index is False

    def test_injected_faults_are_silent(self):
        for kind in SILENT_KINDS:
            inj = build_injection(kind, start_s=T0)
            assert all(f.kind in SILENT_FAULTS for f in inj.faults)

    def test_config_mismatch_changes_config_not_faults(self):
        base = production_ready()
        inj = build_injection(KIND_EMBEDDING_CONFIG, start_s=T0, config=base)
        assert inj.faults == ()
        assert inj.broken_config is not None
        assert inj.broken_config.embedding_model_index == base.embedding_model_index
        assert inj.broken_config.embedding_model_query != base.embedding_model_index
        assert inj.config_at(T0 - 1.0).version == base.version
        assert inj.config_at(T0).version == inj.broken_config.version

    def test_custom_base_config_is_kept(self):
        base = production_ready().with_(compression=0.3)
        inj = build_injection(FAULT_PROMPT_REGRESSION, start_s=T0, config=base)
        assert inj.config.compression == 0.3

    @pytest.mark.parametrize("intensity", [0.0, -0.1, 1.5])
    def test_bad_intensity_rejected(self, intensity):
        with pytest.raises(SilentFaultError):
            build_injection(FAULT_PROMPT_REGRESSION, start_s=T0, intensity=intensity)

    def test_unknown_tenant_and_kind_rejected(self):
        with pytest.raises(SilentFaultError):
            build_injection(FAULT_PROMPT_REGRESSION, start_s=T0, tenant="bank")
        with pytest.raises(SilentFaultError):
            build_injection("provider_errors", start_s=T0)

    def test_config_mismatch_is_global(self):
        with pytest.raises(SilentFaultError):
            build_injection(KIND_EMBEDDING_CONFIG, start_s=T0, tenant=TENANT_LEGAL)


# ------------------------------------------------------------------------------ вердикты судьи


@pytest.mark.unit
class TestJudgeDelivery:
    def test_continuous_judge_adds_delay(self):
        policy = JudgePolicy(delay_s=1800.0)
        assert policy.label_time(1000.0) == pytest.approx(2800.0)

    def test_batch_judge_waits_for_next_batch(self):
        policy = JudgePolicy(delay_s=1800.0, batch_period_s=DAY_S, batch_offset_s=4 * HOUR_S)
        arrival = 2 * DAY_S + 14 * HOUR_S
        assert policy.label_time(arrival) == pytest.approx(3 * DAY_S + 4 * HOUR_S)

    def test_batch_boundary_is_inclusive(self):
        policy = JudgePolicy(delay_s=1800.0, batch_period_s=DAY_S, batch_offset_s=4 * HOUR_S)
        arrival = 3 * DAY_S + 4 * HOUR_S - 1800.0
        assert policy.label_time(arrival) == pytest.approx(3 * DAY_S + 4 * HOUR_S)
        assert policy.label_time(arrival + 1.0) == pytest.approx(4 * DAY_S + 4 * HOUR_S)

    def test_batch_before_first_boundary_of_the_day(self):
        policy = JudgePolicy(delay_s=1800.0, batch_period_s=DAY_S, batch_offset_s=4 * HOUR_S)
        assert policy.label_time(1 * HOUR_S) == pytest.approx(4 * HOUR_S)


@lru_cache(maxsize=1)
def _small_run():
    requests = traffic(300, rps=0.5, seed=5)
    outcomes = SimSystem(production_ready(), seed=0, record_traces=False).run(requests)
    return requests, outcomes


@pytest.mark.unit
class TestJudgeEvents:
    def test_full_sampling_labels_every_ok_answer(self):
        requests, outcomes = _small_run()
        policy = JudgePolicy(sample_rate=1.0, delay_s=60.0, error_rate=0.0)
        events = judge_events(requests, outcomes, policy)
        ok = [(r, o) for r, o in zip(requests, outcomes) if o.status == STATUS_OK_]
        assert len(events) == len(ok)
        for ev, (req, out) in zip(events, ok):
            assert ev.kind == EVENT_LABEL
            assert ev.request_id == out.request_id
            assert ev.tenant == out.tenant and ev.topic == out.topic
            assert ev.source_s == pytest.approx(req.arrival_s)
            assert ev.t_s == pytest.approx(req.arrival_s + 60.0)
            assert ev.value == (1.0 if out.correct else 0.0)

    def test_no_sampling_no_events(self):
        requests, outcomes = _small_run()
        assert judge_events(requests, outcomes, JudgePolicy(sample_rate=0.0)) == []

    def test_sampling_is_a_deterministic_subset(self):
        requests, outcomes = _small_run()
        policy = JudgePolicy(sample_rate=0.3, seed=4)
        first = judge_events(requests, outcomes, policy)
        again = judge_events(requests, outcomes, policy)
        assert first == again
        assert 0.15 * len(requests) < len(first) < 0.45 * len(requests)
        assert {e.request_id for e in first} == {
            o.request_id for o in outcomes if o.status == STATUS_OK_ and policy.sampled(o.request_id)
        }

    def test_judge_error_flips_some_verdicts(self):
        requests, outcomes = _small_run()
        policy = JudgePolicy(sample_rate=1.0, error_rate=0.2, seed=2)
        events = judge_events(requests, outcomes, policy)
        by_id = {o.request_id: o for o in outcomes}
        flipped = sum(1 for e in events if (e.value == 1.0) != by_id[e.request_id].correct)
        assert 0.1 * len(events) < flipped < 0.3 * len(events)

    def test_batch_labels_share_delivery_time(self):
        requests, outcomes = _small_run()
        policy = JudgePolicy(sample_rate=1.0, batch_period_s=600.0, batch_offset_s=0.0, delay_s=0.0)
        events = judge_events(requests, outcomes, policy)
        assert events
        assert all(e.t_s % 600.0 == pytest.approx(0.0) or e.t_s % 600.0 == pytest.approx(600.0) for e in events)
        assert all(e.t_s >= e.source_s for e in events)


# ------------------------------------------------------------------------------ метрики


@pytest.mark.unit
class TestDetectionMetrics:
    def test_time_to_detect_is_first_alert_after_start(self):
        alerts = [_alert(T0 + 7200.0), _alert(T0 + 3600.0), _alert(T0 + 9000.0)]
        assert time_to_detect(alerts, T0) == pytest.approx(3600.0)

    def test_alert_before_start_is_not_detection(self):
        assert time_to_detect([_alert(T0 - 10.0)], T0) is None
        assert time_to_detect([_alert(T0 - 10.0), _alert(T0 + 50.0)], T0) == pytest.approx(50.0)

    def test_alert_at_start_counts(self):
        assert time_to_detect([_alert(T0)], T0) == 0.0

    def test_no_alerts_means_not_detected(self):
        assert time_to_detect([], T0) is None

    def test_false_alarms_counts_only_before_start(self):
        alerts = [_alert(T0 - 1.0), _alert(T0 - 50.0), _alert(T0), _alert(T0 + 5.0)]
        assert false_alarms(alerts, T0) == 2
        assert false_alarms([], T0) == 0

    def test_time_to_mitigate_adds_triage_and_action(self):
        plan = MitigationPlan(triage_s=1200.0, actions_s={FAULT_INDEX_STALE: 5 * HOUR_S})
        assert time_to_mitigate(3600.0, FAULT_INDEX_STALE, plan) == pytest.approx(3600.0 + 1200.0 + 5 * HOUR_S)

    def test_time_to_mitigate_default_plan(self):
        got = time_to_mitigate(0.0, FAULT_EMBEDDING_MISMATCH)
        assert got == pytest.approx(1800.0 + MITIGATION_ACTION_S[FAULT_EMBEDDING_MISMATCH])

    def test_undetected_fault_is_never_mitigated(self):
        assert time_to_mitigate(None, FAULT_PROMPT_REGRESSION) is None

    def test_unknown_action_rejected(self):
        with pytest.raises(SilentFaultError):
            time_to_mitigate(10.0, "provider_errors", MitigationPlan(actions_s={}))

    def test_detection_is_cheaper_than_mitigation_for_index(self):
        # пересборка индекса дороже отката промпта: TTM различается при одном и том же TTD
        assert time_to_mitigate(600.0, FAULT_INDEX_STALE) > time_to_mitigate(600.0, FAULT_PROMPT_REGRESSION)


def _req(arrival, tenant):
    return SimpleNamespace(arrival_s=arrival, tenant=tenant)


def _out(correct):
    return SimpleNamespace(correct=correct)


@pytest.mark.unit
class TestLostAnswers:
    def test_counterfactual_loss(self):
        reqs = [_req(10.0, "legal"), _req(20.0, "support"), _req(30.0, "legal"), _req(40.0, "support")]
        clean = [_out(True), _out(True), _out(False), _out(True)]
        faulted = [_out(False), _out(True), _out(False), _out(False)]
        got = lost_answers(reqs, clean, faulted, start_s=0.0, end_s=100.0)
        assert got.exposed_requests == 4
        assert got.lost_answers == 2
        assert dict(got.lost_by_tenant) == {"legal": 1, "support": 1}

    def test_window_is_half_open(self):
        reqs = [_req(10.0, "legal"), _req(20.0, "legal"), _req(30.0, "legal")]
        clean = [_out(True)] * 3
        faulted = [_out(False)] * 3
        got = lost_answers(reqs, clean, faulted, start_s=10.0, end_s=30.0)
        assert got.exposed_requests == 2
        assert got.lost_answers == 2

    def test_faulted_better_than_clean_is_not_negative_loss(self):
        reqs = [_req(1.0, "legal")]
        got = lost_answers(reqs, [_out(False)], [_out(True)], start_s=0.0, end_s=10.0)
        assert got.lost_answers == 0
        assert dict(got.lost_by_tenant) == {}

    def test_empty_window(self):
        got = lost_answers([_req(1.0, "legal")], [_out(True)], [_out(False)], start_s=50.0, end_s=60.0)
        assert got.exposed_requests == 0 and got.lost_answers == 0


# ------------------------------------------------------------------------------ сквозной прогон


@lru_cache(maxsize=1)
def _prompt_regression_stream():
    base = production_ready()
    requests = traffic(duration_s=MINI.duration_s, profile=MINI.profile, seed=MINI.traffic_seed)
    injection = build_injection(FAULT_PROMPT_REGRESSION, start_s=T0, config=base)
    canaries = select_canaries(base, size=MINI.canary.size, seed=MINI.canary_seed)
    events, outcomes = build_events(requests, injection, MINI, canaries)
    alerts = replay_events(events, default_detectors(MINI.catalog, warmup_s=MINI.warmup_s, volume=VOLUME))
    return requests, events, outcomes, alerts


@pytest.mark.unit
class TestSilentRegressionEndToEnd:
    def test_stream_has_all_event_kinds_in_time_order(self):
        _, events, _, _ = _prompt_regression_stream()
        kinds = {e.kind for e in events}
        assert kinds == {EVENT_REQUEST, EVENT_LABEL, EVENT_FEEDBACK, EVENT_CANARY}
        times = [e.t_s for e in events]
        assert times == sorted(times)

    def test_regression_lowers_real_quality_but_not_errors(self):
        requests, _, outcomes, _ = _prompt_regression_stream()
        before = [o for r, o in zip(requests, outcomes) if r.arrival_s < T0]
        after = [o for r, o in zip(requests, outcomes) if r.arrival_s >= T0]
        acc = lambda xs: sum(o.correct for o in xs) / len(xs)  # noqa: E731
        err = lambda xs: sum(o.status != STATUS_OK_ for o in xs) / len(xs)  # noqa: E731
        assert acc(before) - acc(after) > 0.06
        assert abs(err(before) - err(after)) < 0.03

    def test_no_false_alarms_before_the_fault(self):
        *_, alerts = _prompt_regression_stream()
        for name, found in alerts.items():
            assert false_alarms(found, T0) == 0, name

    def test_canary_and_quality_alert_catch_it_fast(self):
        *_, alerts = _prompt_regression_stream()
        assert time_to_detect(alerts["canary"], T0) <= 1 * HOUR_S
        assert time_to_detect(alerts["quality_alert"], T0) <= 4 * HOUR_S

    def test_online_eval_is_slower_than_canary_but_catches_it(self):
        *_, alerts = _prompt_regression_stream()
        ttd = time_to_detect(alerts["online_eval"], T0)
        assert ttd is not None and ttd <= 12 * HOUR_S
        assert ttd > time_to_detect(alerts["canary"], T0)

    def test_regression_leaves_no_footprint_in_versions_or_sources(self):
        *_, alerts = _prompt_regression_stream()
        assert time_to_detect(alerts["index_staleness"], T0) is None
        assert time_to_detect(alerts["source_drift"], T0) is None

    def test_canary_policy_defaults(self):
        assert CanaryPolicy().interval_s == 900.0
