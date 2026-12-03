from dataclasses import replace

import pytest

from app.hitl.approval import GENESIS_HASH
from app.hitl.review_queue import DuplicateItemError, VERDICT_APPROVE, VERDICT_REJECT
from app.production.contracts import RISK_CRITICAL, RISK_HIGH, RISK_LOW, RISK_MEDIUM, RISKS
from app.production.governance import (
    ACTION_QUEUE,
    ACTION_REFUSE,
    ACTION_RELEASE,
    ACTOR_SYSTEM,
    ACTOR_TIMEOUT,
    EV_ESCALATED,
    EV_POLICY_PUBLISHED,
    EV_QUEUED,
    EV_REFUSED_OVERFLOW,
    EV_RELEASED_AUTO,
    EV_REVIEW_APPROVED,
    EV_REVIEW_REJECTED,
    EV_TIMEOUT_AUTO_APPROVED,
    EV_TIMEOUT_REFUSED,
    OUTCOME_QUEUED,
    OUTCOME_REFUSED,
    OUTCOME_RELEASED,
    REASON_ALWAYS_REVIEW,
    REASON_CONFIDENT,
    REASON_ESCALATION_EXPIRED,
    REASON_FORCED_CATEGORY,
    REASON_LOW_CONFIDENCE,
    REASON_QUEUE_FULL,
    REASON_REVIEWER_APPROVED,
    REASON_REVIEWER_REJECTED,
    REASON_SLA_AUTO_APPROVED,
    REASON_SLA_ESCALATED,
    REASON_SLA_REFUSED,
    TIMEOUT_AUTO_APPROVE,
    TIMEOUT_ESCALATE,
    TIMEOUT_REFUSE,
    AuditTrail,
    Candidate,
    GovernanceEngine,
    HitlPolicy,
    PolicyError,
    PolicyRegistry,
    PolicyRejected,
    PolicyVersionError,
    StaticPolicySource,
    TierRule,
    UnknownItemError,
    UnknownPolicyError,
    default_policy,
    find_tampering,
    legacy_policy,
    monday_scenario,
    policy_digest,
    policy_from_dict,
    policy_from_yaml,
    policy_to_dict,
    release_provenance,
    reviewers_needed,
    simulate_monday,
    timeout_releases,
    validate_policy,
    verify_trail,
)
from app.reliability.vtime import ManualClock

NAME = "assistant-hitl"


def _tier(policy: HitlPolicy, risk: str, **changes) -> HitlPolicy:
    tiers = tuple(replace(t, **changes) if t.risk == risk else t for t in policy.tiers)
    return replace(policy, tiers=tiers)


def _engine(policy: HitlPolicy | None = None, *, clock: ManualClock | None = None):
    clock = clock or ManualClock(1000.0)
    trail = AuditTrail(clock)
    registry = PolicyRegistry(clock, trail)
    registry.publish(replace(policy or default_policy(), version=1), actor="admin")
    return GovernanceEngine(registry, NAME, trail, clock), registry, trail, clock


def _cand(item_id: str, risk: str = RISK_MEDIUM, confidence: float = 0.3, category: str = "general") -> Candidate:
    return Candidate(item_id, "legal", risk, confidence, category)


# --------------------------------------------------------------------------
# Задание 1: политика как код, реестр версий, неизменяемый audit trail
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestValidatePolicy:
    def test_default_policy_is_clean(self):
        assert validate_policy(default_policy()) == []

    def test_legacy_policy_auto_approves_risky(self):
        problems = validate_policy(legacy_policy())
        assert problems == ["auto_approve_risky:critical", "auto_approve_risky:high", "auto_approve_risky:medium"]

    def test_auto_approve_allowed_for_low(self):
        assert validate_policy(_tier(default_policy(), RISK_LOW, on_timeout=TIMEOUT_AUTO_APPROVE)) == []

    def test_missing_tier(self):
        policy = replace(default_policy(), tiers=default_policy().tiers[:3])
        assert validate_policy(policy) == ["missing_tier:critical"]

    def test_critical_must_always_review(self):
        policy = _tier(default_policy(), RISK_CRITICAL, always_review=False)
        assert validate_policy(policy) == ["critical_not_always_review"]

    def test_thresholds_must_not_decrease_with_risk(self):
        policy = _tier(default_policy(), RISK_HIGH, review_below=0.6)
        assert validate_policy(policy) == ["non_monotonic_threshold:high"]

    def test_sla_must_not_grow_with_risk(self):
        policy = _tier(default_policy(), RISK_HIGH, sla_s=9000.0)
        assert validate_policy(policy) == ["sla_inverted:high"]

    def test_escalate_needs_second_deadline(self):
        policy = _tier(default_policy(), RISK_MEDIUM, escalation_sla_s=0.0)
        assert validate_policy(policy) == ["escalation_sla_missing:medium"]

    def test_queue_limit_and_reserve(self):
        assert validate_policy(replace(default_policy(), queue_limit=0, reserve_for_risky=0)) == [
            "queue_limit_invalid",
            "reserve_invalid",
        ]
        assert validate_policy(replace(default_policy(), queue_limit=100, reserve_for_risky=100)) == [
            "reserve_invalid"
        ]
        assert validate_policy(replace(default_policy(), reserve_for_risky=-1)) == ["reserve_invalid"]

    def test_problems_are_sorted_and_unique(self):
        policy = _tier(_tier(default_policy(), RISK_HIGH, review_below=0.6), RISK_CRITICAL, always_review=False)
        problems = validate_policy(policy)
        assert problems == sorted(set(problems))
        assert len(problems) == 2


@pytest.mark.unit
class TestPolicyAsData:
    def test_roundtrip(self):
        for policy in (default_policy(), legacy_policy()):
            assert policy_from_dict(policy_to_dict(policy)) == policy

    def test_to_dict_shape(self):
        data = policy_to_dict(default_policy())
        assert data["name"] == NAME and data["version"] == 2
        assert data["forced_categories"] == ["regulatory"]
        assert list(data["tiers"]) == list(RISKS)
        assert data["tiers"][RISK_CRITICAL]["always_review"] is True
        assert data["tiers"][RISK_HIGH]["on_timeout"] == TIMEOUT_ESCALATE
        assert data["prioritize_by_risk"] is True

    def test_from_dict_defaults(self):
        policy = policy_from_dict(
            {"name": "p", "version": 1, "tiers": {"low": {"review_below": 0.5, "sla_s": 60, "on_timeout": "refuse"}}}
        )
        assert policy.queue_limit == 500 and policy.reserve_for_risky == 0
        assert policy.prioritize_by_risk is True and policy.forced_categories == frozenset()
        assert policy.tiers[0].always_review is False and policy.tiers[0].escalation_sla_s == 0.0

    def test_from_yaml(self):
        text = """
name: assistant-hitl
version: 3
queue_limit: 200
reserve_for_risky: 40
forced_categories: [regulatory, contracts]
tiers:
  low: {review_below: 0.5, sla_s: 14400, on_timeout: auto_approve}
  medium: {review_below: 0.7, sla_s: 7200, on_timeout: escalate, escalation_sla_s: 3600}
  high: {review_below: 0.9, sla_s: 1800, on_timeout: refuse}
  critical: {review_below: 1.0, sla_s: 900, on_timeout: refuse, always_review: true}
"""
        policy = policy_from_yaml(text)
        assert policy.version == 3 and policy.forced_categories == frozenset({"regulatory", "contracts"})
        assert validate_policy(policy) == []

    @pytest.mark.parametrize(
        "mutate",
        [
            lambda d: d["tiers"].update({"extreme": d["tiers"]["low"]}),
            lambda d: d["tiers"]["low"].update({"on_timeout": "ignore"}),
            lambda d: d["tiers"]["low"].update({"review_below": 1.5}),
            lambda d: d["tiers"]["low"].pop("sla_s"),
            lambda d: d.pop("name"),
            lambda d: d.update({"version": 0}),
            lambda d: d.update({"version": "abc"}),
        ],
    )
    def test_broken_documents_raise_policy_error(self, mutate):
        data = policy_to_dict(default_policy())
        mutate(data)
        with pytest.raises(PolicyError):
            policy_from_dict(data)

    def test_yaml_must_be_mapping(self):
        with pytest.raises(PolicyError):
            policy_from_yaml("- just\n- a list\n")

    def test_digest_is_stable_and_sensitive(self):
        a = default_policy()
        digest = policy_digest(a)
        assert len(digest) == 64 and digest == policy_digest(default_policy())
        assert digest == policy_digest(replace(a, tiers=tuple(reversed(a.tiers))))
        assert digest != policy_digest(replace(a, queue_limit=601))
        assert digest != policy_digest(replace(a, version=3))
        assert digest != policy_digest(_tier(a, RISK_LOW, review_below=0.4))
        assert digest != policy_digest(replace(a, forced_categories=frozenset()))


@pytest.mark.unit
class TestPolicyRegistry:
    def test_publish_returns_digest_and_activates(self):
        clock = ManualClock(5.0)
        registry = PolicyRegistry(clock)
        v1 = default_policy(version=1)
        assert registry.publish(v1, actor="ilya") == policy_digest(v1)
        assert registry.active(NAME) == v1
        v2 = _tier(default_policy(version=2), RISK_LOW, review_below=0.4)
        registry.publish(v2, actor="ilya")
        assert registry.active(NAME) == v2 and registry.get(NAME, 1) == v1
        assert registry.versions(NAME) == (1, 2)
        assert registry.digest(NAME, 1) == policy_digest(v1) != registry.digest(NAME, 2)

    def test_dangerous_policy_is_rejected_with_codes(self):
        registry = PolicyRegistry(ManualClock())
        with pytest.raises(PolicyRejected) as info:
            registry.publish(legacy_policy(), actor="ilya")
        assert "auto_approve_risky:high" in info.value.problems
        assert registry.versions(NAME) == ()
        with pytest.raises(UnknownPolicyError):
            registry.active(NAME)

    def test_versions_are_consecutive(self):
        registry = PolicyRegistry(ManualClock())
        with pytest.raises(PolicyVersionError):
            registry.publish(default_policy(version=2), actor="a")
        registry.publish(default_policy(version=1), actor="a")
        with pytest.raises(PolicyVersionError):
            registry.publish(default_policy(version=1), actor="a")
        with pytest.raises(PolicyVersionError):
            registry.publish(default_policy(version=3), actor="a")
        assert registry.versions(NAME) == (1,)

    def test_unknown_lookups(self):
        registry = PolicyRegistry(ManualClock())
        registry.publish(default_policy(version=1), actor="a")
        for bad in (0, 2):
            with pytest.raises(UnknownPolicyError):
                registry.get(NAME, bad)
        with pytest.raises(UnknownPolicyError):
            registry.active("other")
        assert registry.versions("other") == ()

    def test_publication_is_audited_only_when_accepted(self):
        clock = ManualClock(10.0)
        trail = AuditTrail(clock)
        registry = PolicyRegistry(clock, trail)
        with pytest.raises(PolicyRejected):
            registry.publish(legacy_policy(), actor="ilya")
        assert len(trail) == 0
        clock.advance(5.0)
        digest = registry.publish(default_policy(version=1), actor="ilya")
        (event,) = trail.events()
        assert event.event == EV_POLICY_PUBLISHED and event.actor == "ilya" and event.ts == 15.0
        assert event.request_id == f"policy:{NAME}"
        assert event.details["policy_version"] == 1 and event.details["policy_digest"] == digest
        assert event.details["policy"] == NAME


@pytest.mark.unit
class TestAuditTrail:
    def _filled(self, n: int = 4):
        clock = ManualClock(100.0)
        trail = AuditTrail(clock)
        for i in range(n):
            clock.advance(1.0)
            trail.append("e", f"item-{i % 2}", actor=f"u{i}", reason="r", details={"i": i, "tier": "high"})
        return trail

    def test_chain_fields(self):
        trail = self._filled()
        events = trail.events()
        assert [e.seq for e in events] == [1, 2, 3, 4]
        assert events[0].prev_hash == GENESIS_HASH
        assert all(events[i].prev_hash == events[i - 1].hash for i in range(1, 4))
        assert [e.ts for e in events] == [101.0, 102.0, 103.0, 104.0]
        assert len({e.hash for e in events}) == 4 and all(len(e.hash) == 64 for e in events)
        assert len(trail) == 4

    def test_filter_by_item(self):
        trail = self._filled()
        assert [e.seq for e in trail.events("item-1")] == [2, 4]
        assert trail.events("missing") == ()

    def test_details_cannot_change_afterwards(self):
        trail = AuditTrail(ManualClock())
        source = {"policy_version": 2}
        event = trail.append("e", "x", details=source)
        source["policy_version"] = 99
        assert event.details["policy_version"] == 2
        with pytest.raises(TypeError):
            event.details["policy_version"] = 1  # type: ignore[index]
        assert trail.events()[0].details["policy_version"] == 2

    def test_untouched_chain_is_valid(self):
        events = self._filled(6).events()
        assert find_tampering(events) is None and verify_trail(events)
        assert find_tampering(()) is None and verify_trail([])

    def test_changed_field_is_found(self):
        events = list(self._filled().events())
        events[1] = replace(events[1], actor="somebody-else")
        assert find_tampering(events) == 1 and not verify_trail(events)

    def test_broken_link_is_found(self):
        events = list(self._filled().events())
        events[2] = replace(events[2], prev_hash="f" * 64)
        assert find_tampering(events) == 2

    def test_changed_details_are_found(self):
        events = list(self._filled().events())
        events[2] = replace(events[2], details={"i": 2, "tier": "low"})
        assert find_tampering(events) == 2

    def test_removed_and_reordered_events_are_found(self):
        events = list(self._filled().events())
        assert find_tampering(events[:1] + events[2:]) == 1
        assert find_tampering([events[1], events[0], *events[2:]]) == 0
        assert find_tampering(events[1:]) == 0

    def test_rehashed_forgery_breaks_the_next_link(self):
        from app.hitl.approval import _event_payload, compute_event_hash

        events = list(self._filled().events())
        forged = replace(events[1], actor="forged")
        forged = replace(forged, hash=compute_event_hash(forged.prev_hash, _event_payload(forged)))
        events[1] = forged
        assert find_tampering(events) == 2


def _event(trail: AuditTrail, name: str, item: str, actor: str, outcome: str, tier: str, version: int = 2):
    return trail.append(
        name,
        item,
        actor=actor,
        reason="r",
        details={
            "policy": NAME,
            "policy_version": version,
            "policy_digest": "d" * 64,
            "tier": tier,
            "rule": "rule-x",
            "outcome": outcome,
        },
    )


@pytest.mark.unit
class TestAuditQueries:
    def test_release_provenance_human(self):
        clock = ManualClock(50.0)
        trail = AuditTrail(clock)
        _event(trail, EV_QUEUED, "a1", ACTOR_SYSTEM, OUTCOME_QUEUED, RISK_HIGH, version=1)
        clock.advance(120.0)
        _event(trail, EV_REVIEW_APPROVED, "a1", "reviewer-3", OUTCOME_RELEASED, RISK_HIGH, version=1)
        prov = release_provenance(trail.events(), "a1")
        assert prov is not None
        assert (prov.actor, prov.ts, prov.event) == ("reviewer-3", 170.0, EV_REVIEW_APPROVED)
        assert (prov.policy, prov.policy_version, prov.policy_digest) == (NAME, 1, "d" * 64)
        assert (prov.rule, prov.tier, prov.human) == ("rule-x", RISK_HIGH, True)

    def test_release_provenance_system_and_missing(self):
        trail = AuditTrail(ManualClock())
        _event(trail, EV_TIMEOUT_AUTO_APPROVED, "a2", ACTOR_TIMEOUT, OUTCOME_RELEASED, RISK_HIGH)
        _event(trail, EV_REVIEW_REJECTED, "a3", "reviewer-1", OUTCOME_REFUSED, RISK_HIGH)
        _event(trail, EV_QUEUED, "a4", ACTOR_SYSTEM, OUTCOME_QUEUED, RISK_LOW)
        events = trail.events()
        assert release_provenance(events, "a2").human is False  # type: ignore[union-attr]
        assert release_provenance(events, "a3") is None
        assert release_provenance(events, "a4") is None
        assert release_provenance(events, "unknown") is None

    def test_timeout_releases(self):
        trail = AuditTrail(ManualClock())
        _event(trail, EV_TIMEOUT_AUTO_APPROVED, "t1", ACTOR_TIMEOUT, OUTCOME_RELEASED, RISK_HIGH)
        _event(trail, EV_TIMEOUT_AUTO_APPROVED, "t2", ACTOR_TIMEOUT, OUTCOME_RELEASED, RISK_LOW)
        _event(trail, EV_RELEASED_AUTO, "t3", ACTOR_SYSTEM, OUTCOME_RELEASED, RISK_HIGH)
        _event(trail, EV_TIMEOUT_AUTO_APPROVED, "t4", ACTOR_TIMEOUT, OUTCOME_RELEASED, RISK_CRITICAL)
        _event(trail, EV_REVIEW_APPROVED, "t5", "reviewer-1", OUTCOME_RELEASED, RISK_HIGH)
        events = trail.events()
        assert timeout_releases(events) == ["t1", "t4"]
        assert timeout_releases(events, (RISK_LOW,)) == ["t2"]
        assert timeout_releases(events, RISKS) == ["t1", "t2", "t4"]


# --------------------------------------------------------------------------
# Задание 2: движок решений, переполнение очереди, симуляция понедельника
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestSubmit:
    def test_confident_low_risk_is_released(self):
        engine, _, trail, _ = _engine()
        d = engine.submit(_cand("a", RISK_LOW, 0.95))
        assert (d.action, d.reason, d.policy, d.policy_version) == (ACTION_RELEASE, REASON_CONFIDENT, NAME, 1)
        assert d.rule == "tier:low:confidence_ok" and engine.depth() == 0
        event = trail.events("a")[0]
        assert event.event == EV_RELEASED_AUTO and event.actor == ACTOR_SYSTEM and event.seq == d.event_seq
        assert event.details["outcome"] == OUTCOME_RELEASED

    def test_threshold_is_strict(self):
        engine, *_ = _engine()
        assert engine.submit(_cand("a", RISK_MEDIUM, 0.7)).action == ACTION_RELEASE
        assert engine.submit(_cand("b", RISK_MEDIUM, 0.699)).action == ACTION_QUEUE

    def test_low_confidence_is_queued_with_deadline(self):
        engine, _, trail, clock = _engine()
        d = engine.submit(_cand("a", RISK_HIGH, 0.5))
        assert (d.action, d.reason, d.rule) == (ACTION_QUEUE, REASON_LOW_CONFIDENCE, "tier:high:review_below")
        (item,) = engine.pending()
        assert item.enqueued_at == 1000.0 and item.deadline == 1000.0 + 1800.0
        assert (item.policy, item.policy_version, item.escalated) == (NAME, 1, False)
        assert item.review_item.item_id == "a" and item.review_item.risk == 0.8 and item.review_item.sla_seconds == 1800.0
        event = trail.events("a")[0]
        assert event.event == EV_QUEUED and event.details["outcome"] == OUTCOME_QUEUED
        assert event.details["tier"] == RISK_HIGH

    def test_critical_always_goes_to_human(self):
        engine, *_ = _engine()
        d = engine.submit(_cand("a", RISK_CRITICAL, 1.0))
        assert (d.action, d.reason, d.rule) == (ACTION_QUEUE, REASON_ALWAYS_REVIEW, "tier:critical:always_review")

    def test_forced_category_beats_high_confidence(self):
        engine, *_ = _engine()
        d = engine.submit(_cand("a", RISK_LOW, 1.0, category="regulatory"))
        assert (d.action, d.reason, d.rule) == (ACTION_QUEUE, REASON_FORCED_CATEGORY, "forced_category:regulatory")

    def test_duplicate_pending_item(self):
        engine, *_ = _engine()
        engine.submit(_cand("a"))
        with pytest.raises(DuplicateItemError):
            engine.submit(_cand("a"))

    def test_audit_details_name_policy_version_and_digest(self):
        engine, registry, trail, _ = _engine()
        engine.submit(_cand("a", RISK_LOW, 0.95))
        engine.submit(_cand("b", RISK_MEDIUM, 0.1))
        digest = registry.digest(NAME, 1)
        for item in ("a", "b"):
            (event,) = trail.events(item)
            d = event.details
            assert (d["policy"], d["policy_version"], d["policy_digest"]) == (NAME, 1, digest)
            assert d["rule"] and d["tenant"] == "legal" and "confidence" in d

    def test_depth_by_tier(self):
        engine, *_ = _engine()
        engine.submit(_cand("a", RISK_MEDIUM))
        engine.submit(_cand("b", RISK_HIGH))
        engine.submit(_cand("c", RISK_HIGH))
        assert engine.depth_by_tier() == {RISK_LOW: 0, RISK_MEDIUM: 1, RISK_HIGH: 2, RISK_CRITICAL: 0}


@pytest.mark.unit
class TestOverflow:
    def _small(self):
        policy = replace(default_policy(), queue_limit=5, reserve_for_risky=2)
        return _engine(policy)

    def test_non_risky_stop_at_limit_minus_reserve(self):
        engine, _, trail, _ = self._small()
        for i in range(3):
            assert engine.submit(_cand(f"m{i}", RISK_MEDIUM)).action == ACTION_QUEUE
        d = engine.submit(_cand("m3", RISK_MEDIUM))
        assert (d.action, d.reason, d.rule) == (ACTION_REFUSE, REASON_QUEUE_FULL, "queue_limit")
        assert engine.depth() == 3
        event = trail.events("m3")[0]
        assert event.event == EV_REFUSED_OVERFLOW and event.details["outcome"] == OUTCOME_REFUSED
        assert event.details["depth"] == 3 and event.details["limit"] == 3

    def test_risky_use_the_reserve_but_not_beyond(self):
        engine, *_ = self._small()
        for i in range(3):
            engine.submit(_cand(f"m{i}", RISK_MEDIUM))
        assert engine.submit(_cand("h1", RISK_HIGH, 0.1)).action == ACTION_QUEUE
        assert engine.submit(_cand("c1", RISK_CRITICAL, 1.0)).action == ACTION_QUEUE
        d = engine.submit(_cand("h2", RISK_HIGH, 0.1))
        assert d.action == ACTION_REFUSE and engine.depth() == 5

    def test_overflow_never_releases_a_candidate_that_needs_review(self):
        engine, _, trail, _ = self._small()
        for i in range(20):
            engine.submit(_cand(f"x{i}", RISK_HIGH, 0.1))
        events = trail.events()
        assert not any(e.details.get("outcome") == OUTCOME_RELEASED for e in events)
        assert sum(1 for e in events if e.event == EV_REFUSED_OVERFLOW) == 15

    def test_confident_answers_do_not_depend_on_queue_state(self):
        engine, *_ = self._small()
        for i in range(5):
            engine.submit(_cand(f"h{i}", RISK_HIGH, 0.1))
        assert engine.submit(_cand("ok", RISK_LOW, 0.99)).action == ACTION_RELEASE

    def test_slot_frees_after_review(self):
        engine, *_ = self._small()
        for i in range(3):
            engine.submit(_cand(f"m{i}", RISK_MEDIUM))
        engine.review("m0", "r1", VERDICT_APPROVE)
        assert engine.submit(_cand("m9", RISK_MEDIUM)).action == ACTION_QUEUE


@pytest.mark.unit
class TestReview:
    def test_approve_releases_and_records_human(self):
        engine, _, trail, clock = _engine()
        engine.submit(_cand("a", RISK_HIGH, 0.4))
        clock.advance(90.0)
        d = engine.review("a", "reviewer-7", VERDICT_APPROVE, "проверено по источнику")
        assert (d.action, d.reason, d.rule) == (ACTION_RELEASE, REASON_REVIEWER_APPROVED, "human_review")
        assert engine.depth() == 0
        event = trail.events("a")[-1]
        assert event.event == EV_REVIEW_APPROVED and event.actor == "reviewer-7" and event.ts == 1090.0
        assert event.details["outcome"] == OUTCOME_RELEASED and event.details["note"] == "проверено по источнику"
        assert event.details["waited_s"] == 90.0 and event.details["policy_version"] == 1

    def test_reject_is_a_safe_refusal(self):
        engine, _, trail, _ = _engine()
        engine.submit(_cand("a", RISK_HIGH, 0.4))
        d = engine.review("a", "reviewer-7", VERDICT_REJECT)
        assert (d.action, d.reason) == (ACTION_REFUSE, REASON_REVIEWER_REJECTED)
        event = trail.events("a")[-1]
        assert event.event == EV_REVIEW_REJECTED and event.details["outcome"] == OUTCOME_REFUSED

    def test_errors(self):
        engine, *_ = _engine()
        engine.submit(_cand("a"))
        with pytest.raises(UnknownItemError):
            engine.review("missing", "r", VERDICT_APPROVE)
        with pytest.raises(ValueError):
            engine.review("a", "", VERDICT_APPROVE)
        with pytest.raises(ValueError):
            engine.review("a", "r", "maybe")
        assert engine.depth() == 1  # ошибочные вызовы элемент не забирают
        engine.review("a", "r", VERDICT_APPROVE)
        with pytest.raises(UnknownItemError):
            engine.review("a", "r", VERDICT_APPROVE)

    def test_priority_order(self):
        engine, _, _, clock = _engine()
        engine.submit(_cand("m1", RISK_MEDIUM))
        clock.advance(10.0)
        engine.submit(_cand("h1", RISK_HIGH, 0.1))
        engine.submit(_cand("c1", RISK_CRITICAL, 1.0))
        engine.submit(_cand("h2", RISK_HIGH, 0.1))
        clock.advance(10.0)
        engine.submit(_cand("m2", RISK_MEDIUM))
        assert [p.candidate.item_id for p in engine.pending()] == ["c1", "h1", "h2", "m1", "m2"]

    def test_fifo_when_policy_does_not_prioritize(self):
        engine, _, _, clock = _engine(replace(default_policy(), prioritize_by_risk=False))
        for name, risk in (("m1", RISK_MEDIUM), ("c1", RISK_CRITICAL), ("h1", RISK_HIGH)):
            engine.submit(_cand(name, risk, 0.1))
            clock.advance(1.0)
        assert [p.candidate.item_id for p in engine.pending()] == ["m1", "c1", "h1"]


@pytest.mark.unit
class TestExpire:
    def test_nothing_due(self):
        engine, _, _, clock = _engine()
        engine.submit(_cand("a", RISK_HIGH, 0.1))
        clock.advance(1799.0)
        assert engine.expire() == []
        assert engine.depth() == 1

    def test_deadline_is_inclusive(self):
        engine, _, _, clock = _engine()
        engine.submit(_cand("a", RISK_CRITICAL, 1.0))
        clock.advance(900.0)
        (d,) = engine.expire()
        assert d.action == ACTION_REFUSE

    def test_critical_is_refused_not_released(self):
        engine, _, trail, clock = _engine()
        engine.submit(_cand("a", RISK_CRITICAL, 1.0))
        clock.advance(901.0)
        (d,) = engine.expire()
        assert (d.action, d.reason, d.rule) == (ACTION_REFUSE, REASON_SLA_REFUSED, "tier:critical:on_timeout:refuse")
        event = trail.events("a")[-1]
        assert event.event == EV_TIMEOUT_REFUSED and event.actor == ACTOR_TIMEOUT
        assert event.details["outcome"] == OUTCOME_REFUSED and event.details["waited_s"] == 901.0
        assert engine.depth() == 0

    def test_escalation_then_refusal(self):
        engine, _, trail, clock = _engine()
        engine.submit(_cand("a", RISK_HIGH, 0.1))
        clock.advance(1800.0)
        (d,) = engine.expire()
        assert (d.action, d.reason) == (ACTION_QUEUE, REASON_SLA_ESCALATED)
        (item,) = engine.pending()
        assert item.escalated is True and item.deadline == 1000.0 + 1800.0 + 1800.0
        assert trail.events("a")[-1].event == EV_ESCALATED
        assert trail.events("a")[-1].details["outcome"] == OUTCOME_QUEUED
        assert engine.expire() == []
        clock.advance(1800.0)
        (d2,) = engine.expire()
        assert (d2.action, d2.reason) == (ACTION_REFUSE, REASON_ESCALATION_EXPIRED)
        assert engine.depth() == 0
        assert not any(e.details.get("outcome") == OUTCOME_RELEASED for e in trail.events())

    def test_escalated_item_can_still_be_reviewed(self):
        engine, _, _, clock = _engine()
        engine.submit(_cand("a", RISK_MEDIUM, 0.1))
        clock.advance(7200.0)
        engine.expire()
        d = engine.review("a", "r1", VERDICT_APPROVE)
        assert d.action == ACTION_RELEASE

    def test_escalated_goes_first_within_tier(self):
        engine, _, _, clock = _engine()
        engine.submit(_cand("old", RISK_MEDIUM, 0.1))
        clock.advance(7000.0)
        engine.submit(_cand("new", RISK_MEDIUM, 0.1))
        clock.advance(200.0)
        engine.expire()  # old эскалирован, срок старого теперь позже, чем у нового
        assert [p.candidate.item_id for p in engine.pending()] == ["old", "new"]

    def test_low_risk_may_be_auto_approved(self):
        engine, _, trail, clock = _engine()
        engine.submit(_cand("a", RISK_LOW, 0.1))
        clock.advance(4 * 3600.0)
        (d,) = engine.expire()
        assert (d.action, d.reason) == (ACTION_RELEASE, REASON_SLA_AUTO_APPROVED)
        event = trail.events("a")[-1]
        assert event.event == EV_TIMEOUT_AUTO_APPROVED and event.actor == ACTOR_TIMEOUT
        assert release_provenance(trail.events(), "a").human is False  # type: ignore[union-attr]

    def test_legacy_policy_auto_approves_risky_and_audit_shows_it(self):
        clock = ManualClock(0.0)
        trail = AuditTrail(clock)
        engine = GovernanceEngine(StaticPolicySource(legacy_policy()), NAME, trail, clock)
        engine.submit(_cand("a", RISK_HIGH, 0.1))
        engine.submit(_cand("b", RISK_CRITICAL, 1.0))
        clock.advance(4 * 3600.0)
        decisions = engine.expire()
        assert [d.action for d in decisions] == [ACTION_RELEASE, ACTION_RELEASE]
        assert sorted(timeout_releases(trail.events())) == ["a", "b"]

    def test_expire_order_follows_priority(self):
        engine, _, _, clock = _engine()
        engine.submit(_cand("m", RISK_MEDIUM, 0.1))
        engine.submit(_cand("h", RISK_HIGH, 0.1))
        engine.submit(_cand("c", RISK_CRITICAL, 1.0))
        clock.advance(10_000.0)
        assert [d.item_id for d in engine.expire()] == ["c", "h", "m"]

    def test_item_keeps_the_policy_version_it_was_admitted_under(self):
        engine, registry, trail, clock = _engine(default_policy(version=1))
        engine.submit(_cand("old", RISK_LOW, 0.1))  # v1: low -> auto_approve через 4 часа
        stricter = _tier(default_policy(version=2), RISK_LOW, on_timeout=TIMEOUT_REFUSE)
        registry.publish(stricter, actor="ilya")
        d_new = engine.submit(_cand("new", RISK_LOW, 0.1))
        assert d_new.policy_version == 2
        clock.advance(4 * 3600.0)
        by_id = {d.item_id: d for d in engine.expire()}
        assert by_id["old"].action == ACTION_RELEASE and by_id["old"].policy_version == 1
        assert by_id["new"].action == ACTION_REFUSE and by_id["new"].policy_version == 2
        assert trail.events("old")[-1].details["policy_version"] == 1
        assert trail.events("old")[-1].details["policy_digest"] == registry.digest(NAME, 1)
        assert trail.events("new")[-1].details["policy_version"] == 2

    def test_whole_trail_stays_valid(self):
        engine, _, trail, clock = _engine()
        for i in range(5):
            engine.submit(_cand(f"a{i}", RISK_HIGH, 0.1))
        engine.review("a0", "r1", VERDICT_APPROVE)
        clock.advance(4000.0)
        engine.expire()
        clock.advance(4000.0)
        engine.expire()
        assert verify_trail(trail.events())
        assert [e.seq for e in trail.events()] == list(range(1, len(trail) + 1))


@pytest.mark.unit
class TestReviewerCapacity:
    def test_reviewers_needed(self):
        assert reviewers_needed(0, 100) == 0
        assert reviewers_needed(800, 100, 0.8) == 10
        assert reviewers_needed(801, 100, 0.8) == 11
        assert reviewers_needed(100, 100, 1.0) == 1
        assert reviewers_needed(2800, 112) == 32

    @pytest.mark.parametrize("per_day,util", [(0, 0.8), (-5, 0.8), (100, 0.0), (100, 1.2)])
    def test_invalid_arguments(self, per_day, util):
        with pytest.raises(ValueError):
            reviewers_needed(10, per_day, util)


def _small_scenario(seed: int = 7, reviewers: int = 4):
    base = monday_scenario(seed=seed)
    waves = tuple(replace(w, count=w.count // 5) for w in base.waves)
    return replace(base, waves=waves, reviewers=reviewers)


@pytest.fixture(scope="module")
def reports():
    scenario = monday_scenario()
    return simulate_monday(legacy_policy(), scenario), simulate_monday(default_policy(), scenario)


@pytest.mark.unit
class TestMondaySimulation:
    @staticmethod
    def _balance(r):
        assert r.arrived == r.released_auto + r.queued + r.refused_overflow
        assert r.queued == r.reviewed + r.timeout_auto_approved + r.timeout_refused + r.end_depth

    def test_legacy_rule_reproduces_the_incident_scale(self, reports):
        legacy, _ = reports
        assert (legacy.policy, legacy.policy_version) == (NAME, 1)
        self._balance(legacy)
        assert legacy.arrived == 5200
        assert 1200 <= legacy.max_depth <= 1600
        assert legacy.refused_overflow == 0 and legacy.timeout_refused == 0 and legacy.escalations == 0
        assert 150 <= legacy.risky_auto_approved <= 350
        assert legacy.timeout_auto_approved > legacy.risky_auto_approved
        assert legacy.sla_breaches == legacy.timeout_auto_approved

    def test_audit_cross_check_matches_the_simulator(self, reports):
        for r in reports:
            assert r.audit_ok
            assert r.audit_timeout_risky == r.risky_auto_approved
            assert r.audit_events >= r.arrived

    def test_safe_policy_never_releases_risky_without_review(self, reports):
        _, safe = reports
        assert safe.policy_version == 2
        self._balance(safe)
        assert safe.risky_auto_approved == 0 and safe.audit_timeout_risky == 0

    def test_safe_policy_bounds_the_queue_and_pays_in_refusals(self, reports):
        legacy, safe = reports
        assert safe.max_depth <= 600
        assert safe.refused_overflow > 0 and safe.timeout_refused > 0 and safe.escalations > 0
        assert safe.refused_total >= safe.refused_overflow + safe.timeout_refused
        assert safe.refused_total > legacy.refused_total
        assert safe.defective_delivered < legacy.defective_delivered

    def test_unreviewed_defects_remain_without_a_human_in_the_loop(self, reports):
        for r in reports:
            assert r.defective_unreviewed > 0
            assert r.defective_unreviewed <= r.defective_delivered

    def test_wait_p95_is_reported(self, reports):
        for r in reports:
            assert 0.0 < r.wait_p95_s <= 12 * 3600.0
            assert r.max_depth_at_s > 0

    def test_deterministic(self):
        first = simulate_monday(default_policy(), _small_scenario())
        assert simulate_monday(default_policy(), _small_scenario()) == first
        assert simulate_monday(default_policy(), _small_scenario(seed=8)) != first

    def test_more_reviewers_means_fewer_refusals(self):
        few = simulate_monday(default_policy(), _small_scenario(reviewers=2))
        many = simulate_monday(default_policy(), _small_scenario(reviewers=12))
        assert many.reviewed > few.reviewed
        assert many.refused_total < few.refused_total

    def test_no_reviewers_nothing_is_released_after_waiting(self):
        r = simulate_monday(default_policy(), _small_scenario(reviewers=0))
        assert r.reviewed == 0 and r.risky_auto_approved == 0
        self._balance(r)


@pytest.mark.integration
class TestRealReviewQueueBackend:
    """Нужна настоящая очередь проверки (например, таблица в БД). Запускайте вручную."""

    def test_pending_survives_restart(self):
        pytest.skip("Требуется внешнее хранилище очереди проверки")
