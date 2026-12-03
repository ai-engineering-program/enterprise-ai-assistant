import os
import random
from functools import lru_cache

import pytest

from app.production.silent_faults import (
    DAY_S,
    EVENT_REQUEST,
    HOUR_S,
    STANDARD_SCENARIOS,
    Alert,
    BlindSpot,
    ConfidenceAlertDetector,
    DailyProfile,
    DetectionReport,
    DetectorResult,
    Event,
    Impact,
    JudgePolicy,
    Observation,
    SegmentedDetector,
    StreamConfig,
    build_events,
    build_injection,
    default_detectors,
    extended_detectors,
    false_alarms,
    find_blind_spots,
    replay_events,
    run_scenarios,
    select_canaries,
    time_to_detect,
)
from app.production.testkit import (
    FAULT_EMBEDDING_MISMATCH,
    FAULT_PROMPT_REGRESSION,
    TENANT_ANALYTICS,
    TENANT_LEGAL,
    TENANT_OPS,
    TENANT_SUPPORT,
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


# ------------------------------------------------------------------------------ SegmentedDetector


class EveryThird:
    """Детектор-заглушка: срабатывает на каждом третьем событии, которое он увидел."""

    name = "every_third"

    def __init__(self):
        self.seen = 0

    def feed(self, event):
        self.seen += 1
        if self.seen % 3 == 0:
            return Alert(self.name, event.t_s, "три события", scope="all", score=3.0)
        return None


def _ev(t, tenant, topic="products"):
    return Event(t_s=t, kind="request", tenant=tenant, topic=topic, request_id=f"{tenant}-{t}")


@pytest.mark.unit
class TestSegmentedDetector:
    def test_each_tenant_gets_its_own_detector(self):
        created = []

        def factory():
            created.append(EveryThird())
            return created[-1]

        det = SegmentedDetector(factory, name="by_tenant")
        out = []
        # три события legal и два support вперемешку: только legal дошёл до порога
        for i, tenant in enumerate(["legal", "support", "legal", "support", "legal"]):
            out.append(det.feed(_ev(float(i), tenant)))
        assert len(created) == 2
        assert [a is not None for a in out] == [False, False, False, False, True]
        assert det.segments == ("legal", "support")

    def test_alert_is_retagged_with_segment(self):
        det = SegmentedDetector(EveryThird, name="by_tenant")
        alert = None
        for i in range(3):
            alert = det.feed(_ev(float(i), TENANT_LEGAL))
        assert isinstance(alert, Alert)
        assert alert.detector == "by_tenant"
        assert alert.scope == TENANT_LEGAL
        assert alert.reason == f"[{TENANT_LEGAL}] три события"
        assert alert.at_s == 2.0 and alert.score == 3.0

    def test_empty_segment_is_ignored(self):
        created = []

        def factory():
            created.append(1)
            return EveryThird()

        det = SegmentedDetector(factory, name="by_tenant")
        assert all(det.feed(_ev(float(i), "")) is None for i in range(6))
        assert created == []
        assert det.segments == ()

    def test_custom_segment_key(self):
        det = SegmentedDetector(EveryThird, name="by_topic", segment_of=lambda e: e.topic)
        got = [det.feed(_ev(float(i), "legal", topic=topic)) for i, topic in
               enumerate(["regulatory", "contracts", "regulatory", "regulatory"])]
        assert got[3] is not None and got[3].scope == "regulatory"
        assert all(a is None for a in got[:3])

    def test_detector_state_is_not_shared_between_segments(self):
        det = SegmentedDetector(EveryThird, name="x")
        for i in range(2):
            det.feed(_ev(float(i), "legal"))
        # у support свой счётчик: на его первом событии алерта нет, хотя у legal уже два
        assert det.feed(_ev(5.0, "support")) is None
        assert det.feed(_ev(6.0, "legal")) is not None


def _obs(t, tenant, confidence):
    return Observation(
        t_s=t, request_id=f"{tenant}-{t}", tenant=tenant, request_class="rag", topic="products", status="ok",
        confidence=confidence, needs_review=False, top_source="confluence", index_version="idx-0",
        embedding_index="emb-v3", embedding_query="emb-v3", prompt_version="prompt-v12", cache_hit=False,
    )


def _confidence_stream(drop_for=None):
    """Двое суток запросов: по 120 в час у четырёх тенантов; на вторые сутки у drop_for уверенность ниже на 0.12."""
    rng = random.Random(11)
    tenants = [TENANT_LEGAL, TENANT_SUPPORT, TENANT_OPS, TENANT_ANALYTICS]
    events = []
    for hour in range(48):
        for tenant in tenants:
            for k in range(120 if tenant != TENANT_LEGAL else 40):
                t = hour * HOUR_S + (k + 0.5) * (HOUR_S / 120)
                mean = 0.80 - (0.12 if (drop_for == tenant and hour >= 30) else 0.0)
                conf = min(1.0, max(0.0, rng.gauss(mean, 0.1)))
                events.append(Event(t, EVENT_REQUEST, tenant, "products", f"{tenant}-{hour}-{k}", obs=_obs(t, tenant, conf)))
    events.sort(key=lambda e: e.t_s)
    return events


def _confidence_factory():
    return ConfidenceAlertDetector(window_s=6 * HOUR_S, min_samples=200, z=4.0, min_shift=0.05, warmup_s=DAY_S)


@pytest.mark.unit
class TestSegmentedConfidence:
    def test_local_drop_is_found_in_its_own_segment_only(self):
        events = _confidence_stream(drop_for=TENANT_ANALYTICS)
        det = SegmentedDetector(_confidence_factory, name="quality_by_tenant")
        alerts = replay_events(events, [det])["quality_by_tenant"]
        assert alerts
        assert {a.scope for a in alerts} == {TENANT_ANALYTICS}
        assert min(a.at_s for a in alerts) >= 30 * HOUR_S
        assert min(a.at_s for a in alerts) <= 36 * HOUR_S

    def test_same_drop_is_invisible_to_the_global_detector(self):
        events = _confidence_stream(drop_for=TENANT_ANALYTICS)
        alerts = replay_events(events, [_confidence_factory()])["quality_alert"]
        assert alerts == []

    def test_healthy_stream_has_no_alerts(self):
        events = _confidence_stream(drop_for=None)
        det = SegmentedDetector(_confidence_factory, name="quality_by_tenant")
        assert replay_events(events, [det])["quality_by_tenant"] == []


# ------------------------------------------------------------------------------ слепые пятна


def _report(label, kind, tenant, ttd, lost, by_tenant=None, impact=True):
    results = {"canary": DetectorResult("canary", ttd, 0)}
    return DetectionReport(kind, T0, tenant, results, "canary" if ttd is not None else None, ttd,
                           None if ttd is None else ttd + 600.0,
                           Impact(100, lost, by_tenant or {}) if impact else None)


@pytest.mark.unit
class TestFindBlindSpots:
    def test_only_undetected_with_loss_are_reported(self):
        reports = {
            "a": _report("a", "prompt_regression", None, 900.0, 40),
            "b": _report("b", "embedding_mismatch", TENANT_ANALYTICS, None, 237, {TENANT_ANALYTICS: 237}),
        }
        spots = find_blind_spots(reports)
        assert [s.label for s in spots] == ["b"]
        spot = spots[0]
        assert isinstance(spot, BlindSpot)
        assert (spot.kind, spot.tenant, spot.lost_answers) == ("embedding_mismatch", TENANT_ANALYTICS, 237)
        assert spot.lost_by_tenant == {TENANT_ANALYTICS: 237}

    def test_sorted_by_loss_then_label(self):
        reports = {
            "z": _report("z", "index_stale", None, None, 50),
            "m": _report("m", "index_stale", None, None, 300),
            "a": _report("a", "index_stale", None, None, 50),
        }
        assert [s.label for s in find_blind_spots(reports)] == ["m", "a", "z"]

    def test_min_lost_filters_noise(self):
        reports = {"a": _report("a", "x", None, None, 3), "b": _report("b", "x", None, None, 30)}
        assert [s.label for s in find_blind_spots(reports, min_lost=10)] == ["b"]
        assert [s.label for s in find_blind_spots(reports)] == ["b", "a"]

    def test_missing_impact_and_zero_loss_are_skipped(self):
        reports = {"a": _report("a", "x", None, None, 0), "b": _report("b", "x", None, None, 0, impact=False)}
        assert find_blind_spots(reports) == []
        assert [s.label for s in find_blind_spots(reports, min_lost=0)] == ["a"]

    def test_empty(self):
        assert find_blind_spots({}) == []

    def test_result_does_not_alias_report_dict(self):
        by_tenant = {TENANT_LEGAL: 5}
        spots = find_blind_spots({"a": _report("a", "x", TENANT_LEGAL, None, 5, by_tenant)})
        by_tenant[TENANT_LEGAL] = 99
        assert spots[0].lost_by_tenant == {TENANT_LEGAL: 5}


# ------------------------------------------------------------------------------ сквозной прогон


@lru_cache(maxsize=1)
def _analytics_stream():
    base = production_ready()
    requests = traffic(duration_s=MINI.duration_s, profile=MINI.profile, seed=MINI.traffic_seed)
    injection = build_injection(FAULT_EMBEDDING_MISMATCH, start_s=T0, config=base, intensity=0.25,
                                tenant=TENANT_ANALYTICS)
    canaries = select_canaries(base, size=MINI.canary.size, seed=MINI.canary_seed)
    events, _ = build_events(requests, injection, MINI, canaries)
    alerts = replay_events(events, extended_detectors(MINI.catalog, warmup_s=MINI.warmup_s, volume=VOLUME))
    return alerts


@pytest.mark.unit
class TestLocalDegradationEndToEnd:
    def test_segmented_quality_detector_catches_local_fault(self):
        alerts = _analytics_stream()
        found = alerts["quality_by_tenant"]
        assert found, "по-тенантный детектор должен заметить локальную деградацию"
        assert {a.scope for a in found} == {TENANT_ANALYTICS}
        ttd = time_to_detect(found, T0)
        assert ttd is not None and ttd <= 12 * HOUR_S

    def test_global_quality_alert_and_canary_miss_it(self):
        alerts = _analytics_stream()
        assert time_to_detect(alerts["quality_alert"], T0) is None
        assert time_to_detect(alerts["canary"], T0) is None

    def test_no_false_alarms_in_extended_set(self):
        for name, found in _analytics_stream().items():
            assert false_alarms(found, T0) == 0, name

    def test_extended_set_keeps_default_detectors(self):
        names = [d.name for d in extended_detectors()]
        assert names[:-1] == [d.name for d in default_detectors()]
        assert names[-1] == "quality_by_tenant"


@pytest.mark.unit
def test_standard_scenarios_include_one_local_partial_fault():
    local = [s for s in STANDARD_SCENARIOS if s.tenant is not None]
    assert len(local) == 1 and local[0].tenant == TENANT_ANALYTICS and local[0].intensity == 0.25
    assert local[0].kind == FAULT_EMBEDDING_MISMATCH
    assert FAULT_PROMPT_REGRESSION in {s.kind for s in STANDARD_SCENARIOS}


@pytest.mark.full
@pytest.mark.skipif(not os.environ.get("SILENT_FULL"), reason="полный масштаб (~1 мин): SILENT_FULL=1 pytest -m full")
def test_full_scale_harness_finds_exactly_one_blind_spot():
    reports = run_scenarios()
    spots = find_blind_spots(reports)
    assert [s.label for s in spots] == ["embedding_mismatch/analytics@0.25"]
    assert spots[0].lost_answers > 100
    extended = run_scenarios(
        [s for s in STANDARD_SCENARIOS if s.tenant is not None],
        detectors_factory=lambda: extended_detectors(),
    )
    assert find_blind_spots(extended) == []
