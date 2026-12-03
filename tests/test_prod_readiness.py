from dataclasses import replace
from pathlib import Path

import pytest

from app.core.arch_spec import (
    ARCHITECTURE_SPEC,
    PRODUCTION_MODULES,
    production_layer_spec,
)
from app.core.architecture_validator import ArchitectureValidator
from app.observability.tracing import Span, Trace
from app.observability.usage import ATTR_TENANT
from app.production.readiness import (
    CHECKS,
    SEV_BLOCKER,
    SEV_CONDITION,
    STATUS_FAIL,
    STATUS_MISSING,
    STATUS_PASS,
    STATUS_WAIVED,
    VERDICT_CONDITIONAL,
    VERDICT_GO,
    VERDICT_NO_GO,
    ArtifactEvidence,
    EconomicsEvidence,
    EvidenceBundle,
    FleetLossEvidence,
    GameDayEvidence,
    GovernanceEvidence,
    ReadinessPolicy,
    ReleaseEvidence,
    SilentEvidence,
    StormEvidence,
    TraceCoverage,
    Waiver,
    apply_waivers,
    check_artifacts,
    check_operations,
    check_resilience,
    collect_stand_evidence,
    decide,
    make_finding,
    render_review,
    review,
    scan_artifacts,
    trace_coverage,
)
from validate_arch import check_production_layer

REPO_ROOT = Path(__file__).resolve().parent.parent

ADRS = ("0001-single-retry-owner", "0002-data-policy-in-routing", "0003-single-response-cache")


def good_artifacts() -> ArtifactEvidence:
    return ArtifactEvidence(
        adr_files=ADRS,
        runbooks=("queue_backlog", "traffic_surge_gpu"),
        has_postmortem_template=True,
        config_errors=(),
        retry_multiplier=3,
    )


def good_bundle() -> EvidenceBundle:
    return EvidenceBundle(
        config_version="cfg-test",
        artifacts=good_artifacts(),
        game_day=GameDayEvidence("cfg-test", 11),
        fleet_loss=FleetLossEvidence(3000, 0.024, 0.29, "cloud"),
        silent=SilentEvidence(1),
        storm=StormEvidence("координация", 0.0, 1.0, 120.0),
        governance=GovernanceEvidence("assistant-hitl", 5200, 0, 400, True),
        economics=EconomicsEvidence(3000, 9.8),
        release=ReleaseEvidence(True, True, 240.0),
        traces=TraceCoverage(500, 500),
    )


def span(span_id, parent, *, trace_id="t1", end=1.0, tenant=None):
    attrs = {ATTR_TENANT: tenant} if tenant else {}
    return Span("s", trace_id, span_id, parent, 0.0, end, attributes=attrs)


def trace(*spans, trace_id="t1"):
    return Trace(trace_id, list(spans))


def by_check(findings):
    return {f.check: f for f in findings}


# ------------------------------------------------------------------------------------------------ артефакты


@pytest.mark.unit
class TestScanArtifacts:
    def test_collects_names_without_templates(self, tmp_path):
        (tmp_path / "docs" / "adr").mkdir(parents=True)
        (tmp_path / "docs" / "adr" / "TEMPLATE.md").write_text("x")
        (tmp_path / "docs" / "adr" / "0002-b.md").write_text("x")
        (tmp_path / "docs" / "adr" / "0001-a.md").write_text("x")
        (tmp_path / "docs" / "adr" / "notes.txt").write_text("x")
        (tmp_path / "docs" / "runbooks").mkdir()
        (tmp_path / "docs" / "runbooks" / "queue_backlog.md").write_text("x")
        (tmp_path / "docs" / "postmortems").mkdir()
        (tmp_path / "docs" / "postmortems" / "TEMPLATE.md").write_text("x")
        ev = scan_artifacts(tmp_path)
        assert ev.adr_files == ("0001-a", "0002-b")
        assert ev.runbooks == ("queue_backlog",)
        assert ev.has_postmortem_template is True

    def test_empty_repo(self, tmp_path):
        ev = scan_artifacts(tmp_path)
        assert ev.adr_files == () and ev.runbooks == ()
        assert ev.has_postmortem_template is False
        assert ev.config_errors is None and ev.retry_multiplier is None

    def test_passes_through_config_and_multiplier(self, tmp_path):
        ev = scan_artifacts(tmp_path, config_errors=["a", "b"], retry_multiplier=3)
        assert ev.config_errors == ("a", "b")
        assert ev.retry_multiplier == 3
        assert scan_artifacts(tmp_path, config_errors=[]).config_errors == ()

    def test_postmortem_template_must_be_a_file(self, tmp_path):
        (tmp_path / "docs" / "postmortems" / "TEMPLATE.md").mkdir(parents=True)
        assert scan_artifacts(tmp_path).has_postmortem_template is False


@pytest.mark.unit
class TestTraceCoverage:
    def test_complete_trace(self):
        t = trace(span("a", None, tenant="legal"), span("b", "a"), span("c", "b"))
        cov = trace_coverage([t])
        assert (cov.n, cov.complete, dict(cov.issues)) == (1, 1, {})
        assert cov.ratio == 1.0

    def test_empty_stream(self):
        cov = trace_coverage([])
        assert cov.n == 0 and cov.complete == 0 and cov.ratio == 0.0

    def test_orphan_span(self):
        t = trace(span("a", None, tenant="x"), span("b", "ghost"))
        assert dict(trace_coverage([t]).issues) == {"orphan_span": 1}

    def test_two_roots(self):
        t = trace(span("a", None, tenant="x"), span("b", None))
        cov = trace_coverage([t])
        assert cov.issues["no_root"] == 1 and cov.complete == 0

    def test_no_root_at_all(self):
        t = trace(span("a", "b"), span("b", "a"))
        assert trace_coverage([t]).issues["no_root"] == 1

    def test_unended_span(self):
        t = trace(span("a", None, tenant="x"), span("b", "a", end=None))
        assert dict(trace_coverage([t]).issues) == {"unended": 1}

    def test_mixed_trace_id(self):
        t = trace(span("a", None, tenant="x"), span("b", "a", trace_id="other"))
        assert dict(trace_coverage([t]).issues) == {"trace_id_mismatch": 1}

    def test_missing_tenant_on_root(self):
        t = trace(span("a", None), span("b", "a", tenant="legal"))
        assert dict(trace_coverage([t]).issues) == {"no_tenant": 1}

    def test_counts_each_issue_once_per_trace(self):
        t = trace(span("a", None, tenant="x"), span("b", "ghost"), span("c", "ghost"), span("d", "a", end=None))
        cov = trace_coverage([t])
        assert dict(cov.issues) == {"orphan_span": 1, "unended": 1}

    def test_aggregates_over_stream(self):
        good = trace(span("a", None, tenant="x"))
        bad = trace(span("a", None))
        cov = trace_coverage(iter([good, bad, good, good]))
        assert (cov.n, cov.complete) == (4, 3)
        assert cov.ratio == 0.75
        assert dict(cov.issues) == {"no_tenant": 1}


@pytest.mark.unit
class TestCheckArtifacts:
    policy = ReadinessPolicy()

    def test_missing_evidence(self):
        out = check_artifacts(None, self.policy)
        assert [f.check for f in out] == ["adr_decisions", "runbooks", "postmortem_template", "config_valid",
                                          "retry_multiplication"]
        assert all(f.status == STATUS_MISSING for f in out)

    def test_all_good(self):
        out = check_artifacts(good_artifacts(), self.policy)
        assert [f.status for f in out] == [STATUS_PASS] * 5
        assert by_check(out)["adr_decisions"].refs == ADRS
        assert by_check(out)["runbooks"].refs == ("queue_backlog", "traffic_surge_gpu")

    def test_missing_adrs_listed_in_policy_order(self):
        ev = replace(good_artifacts(), adr_files=("0003-single-response-cache",))
        f = by_check(check_artifacts(ev, self.policy))["adr_decisions"]
        assert f.status == STATUS_FAIL
        assert f.detail == "нет ADR: 0001, 0002"
        assert f.refs == ("0003-single-response-cache",)

    def test_adr_matches_by_prefix_only(self):
        ev = replace(good_artifacts(), adr_files=("x0001-wrong", "0002-b", "0003-c"))
        assert by_check(check_artifacts(ev, self.policy))["adr_decisions"].detail == "нет ADR: 0001"

    def test_missing_runbook(self):
        ev = replace(good_artifacts(), runbooks=("queue_backlog",))
        f = by_check(check_artifacts(ev, self.policy))["runbooks"]
        assert f.status == STATUS_FAIL and f.detail == "нет runbooks: traffic_surge_gpu"

    def test_postmortem_template_is_a_condition(self):
        ev = replace(good_artifacts(), has_postmortem_template=False)
        f = by_check(check_artifacts(ev, self.policy))["postmortem_template"]
        assert f.status == STATUS_FAIL and f.severity == SEV_CONDITION

    def test_config_errors(self):
        ev = replace(good_artifacts(), config_errors=("a", "b"))
        f = by_check(check_artifacts(ev, self.policy))["config_valid"]
        assert f.status == STATUS_FAIL and f.value == 2.0 and f.detail == "a; b"
        assert by_check(check_artifacts(replace(good_artifacts(), config_errors=None), self.policy))[
            "config_valid"].status == STATUS_MISSING

    def test_retry_multiplier_limit_is_inclusive(self):
        at_limit = by_check(check_artifacts(replace(good_artifacts(), retry_multiplier=4), self.policy))
        assert at_limit["retry_multiplication"].status == STATUS_PASS
        over = by_check(check_artifacts(replace(good_artifacts(), retry_multiplier=27), self.policy))
        f = over["retry_multiplication"]
        assert f.status == STATUS_FAIL and f.value == 27.0
        assert f.detail == "ретраи умножаются в 27 раз при пределе 4"
        unknown = by_check(check_artifacts(replace(good_artifacts(), retry_multiplier=None), self.policy))
        assert unknown["retry_multiplication"].status == STATUS_MISSING


# ------------------------------------------------------------------------------------------------ прогоны


@pytest.mark.unit
class TestCheckResilience:
    policy = ReadinessPolicy()

    def run(self, **changes):
        return by_check(check_resilience(replace(good_bundle(), **changes), self.policy))

    def test_order_and_all_good(self):
        out = check_resilience(good_bundle(), self.policy)
        assert [f.check for f in out] == ["game_day", "fleet_loss", "silent_faults", "retry_storm"]
        assert all(f.status == STATUS_PASS for f in out)

    def test_nothing_collected(self):
        out = check_resilience(EvidenceBundle(), self.policy)
        assert [f.status for f in out] == [STATUS_MISSING] * 4

    def test_game_day_refuted(self):
        f = self.run(game_day=GameDayEvidence("c", 11, ("local_gpu_oom", "index_stale")))["game_day"]
        assert f.status == STATUS_FAIL and f.value == 2.0
        assert f.detail == "опровергнуты: local_gpu_oom, index_stale"

    def test_game_day_data_policy_breach_alone_fails(self):
        f = self.run(game_day=GameDayEvidence("c", 11, (), 5))["game_day"]
        assert f.status == STATUS_FAIL and f.detail == "нарушений политики данных: 5"

    def test_game_day_both_reasons(self):
        f = self.run(game_day=GameDayEvidence("c", 3, ("a",), 2))["game_day"]
        assert f.detail == "опровергнуты: a; нарушений политики данных: 2"

    def test_fleet_loss_known_risk(self):
        f = self.run(fleet_loss=FleetLossEvidence(3000, 0.632, 0.0, "local"))["fleet_loss"]
        assert f.status == STATUS_FAIL and f.severity == SEV_BLOCKER
        assert f.value == pytest.approx(0.632)
        assert f.detail == "неконтролируемых отказов 63.2%, контролируемых отказов 0.0% (fallback_route=local)"

    def test_fleet_loss_threshold_is_inclusive(self):
        f = self.run(fleet_loss=FleetLossEvidence(100, 0.10, 0.3, "cloud"))["fleet_loss"]
        assert f.status == STATUS_PASS

    def test_blind_spots_are_a_condition(self):
        f = self.run(silent=SilentEvidence(6, ("embedding_mismatch@analytics",), 120))["silent_faults"]
        assert f.status == STATUS_FAIL and f.severity == SEV_CONDITION and f.value == 1.0
        assert f.detail == "слепые пятна: embedding_mismatch@analytics"

    def test_storm_each_condition(self):
        base = good_bundle().storm
        peak = self.run(storm=replace(base, peak_retry_share=0.97))["retry_storm"]
        assert peak.status == STATUS_FAIL and "доля повторов 97% при пределе 30%" in peak.detail
        goodput = self.run(storm=replace(base, goodput_incident=0.78))["retry_storm"]
        assert goodput.status == STATUS_FAIL and "goodput 78% при минимуме 95%" in goodput.detail
        slow = self.run(storm=replace(base, recovery_s=285.0 + 100))["retry_storm"]
        assert slow.status == STATUS_FAIL and "восстановление 385 с при пределе 300 с" in slow.detail
        never = self.run(storm=replace(base, recovery_s=None))["retry_storm"]
        assert never.status == STATUS_FAIL and "не восстановилась за горизонт" in never.detail

    def test_storm_value_and_joined_details(self):
        bad = StormEvidence("без координации", 0.97, 0.78, 285.0)
        f = self.run(storm=replace(bad, recovery_s=None))["retry_storm"]
        assert f.value == pytest.approx(0.97)
        assert f.detail.count("; ") == 2


@pytest.mark.unit
class TestCheckOperations:
    policy = ReadinessPolicy()

    def run(self, **changes):
        return by_check(check_operations(replace(good_bundle(), **changes), self.policy))

    def test_order_and_all_good(self):
        out = check_operations(good_bundle(), self.policy)
        assert [f.check for f in out] == ["governance", "review_capacity", "unit_economics", "release_gate",
                                          "trace_completeness"]
        assert all(f.status == STATUS_PASS for f in out)

    def test_nothing_collected(self):
        out = check_operations(EvidenceBundle(), self.policy)
        assert len(out) == 5 and all(f.status == STATUS_MISSING for f in out)

    def test_risky_released_by_timer_is_a_blocker(self):
        f = self.run(governance=GovernanceEvidence("v1", 5200, 235, 83, True))["governance"]
        assert f.status == STATUS_FAIL and f.severity == SEV_BLOCKER and f.value == 235.0
        assert f.detail == "рискованных выпущено по таймеру: 235"

    def test_broken_audit_chain(self):
        f = self.run(governance=GovernanceEvidence("v2", 5200, 0, 0, False))["governance"]
        assert f.status == STATUS_FAIL and f.detail == "цепочка аудита нарушена"

    def test_review_capacity(self):
        out = self.run(governance=GovernanceEvidence("v2", 5200, 0, 1264, True))
        assert out["governance"].status == STATUS_PASS
        cap = out["review_capacity"]
        assert cap.status == STATUS_FAIL and cap.severity == SEV_CONDITION
        assert cap.value == pytest.approx(1264 / 5200)
        assert cap.detail == "отказов из-за очереди 24.3% при пределе 10.0%"

    def test_economics(self):
        f = self.run(economics=EconomicsEvidence(3000, 34.0))["unit_economics"]
        assert f.status == STATUS_FAIL and f.detail == "34.00 ₽ за ответ при бюджете 12.00 ₽"
        assert self.run(economics=EconomicsEvidence(3000, 12.0))["unit_economics"].status == STATUS_PASS

    def test_release_gate_and_rollback(self):
        f = self.run(release=ReleaseEvidence(False, True, 240.0))["release_gate"]
        assert f.status == STATUS_FAIL and "gate пропустил заведомо плохое изменение" in f.detail
        f = self.run(release=ReleaseEvidence(True, False, 240.0))["release_gate"]
        assert "gate отклонил безопасное изменение" in f.detail
        f = self.run(release=ReleaseEvidence(True, True, None))["release_gate"]
        assert f.status == STATUS_FAIL and "откат не отрепетирован" in f.detail
        f = self.run(release=ReleaseEvidence(True, True, 900.0))["release_gate"]
        assert f.status == STATUS_FAIL and "откат 900 с при пределе 600 с" in f.detail
        assert self.run(release=ReleaseEvidence(True, True, 600.0))["release_gate"].status == STATUS_PASS

    def test_trace_coverage(self):
        f = self.run(traces=TraceCoverage(200, 190, {"orphan_span": 8, "no_tenant": 2}))["trace_completeness"]
        assert f.status == STATUS_FAIL and f.severity == SEV_CONDITION
        assert f.value == pytest.approx(0.95)
        assert f.detail == "полных трейсов 95.0% (проблемы: no_tenant=2, orphan_span=8)"
        assert self.run(traces=TraceCoverage(200, 198))["trace_completeness"].status == STATUS_PASS

    def test_empty_trace_stream_is_not_evidence(self):
        assert self.run(traces=TraceCoverage(0, 0))["trace_completeness"].status == STATUS_FAIL


# ------------------------------------------------------------------------------------------------ waiver и вердикт


def fleet_blocker():
    return make_finding("fleet_loss", STATUS_FAIL, "63.2%", value=0.632)


@pytest.mark.unit
class TestApplyWaivers:
    waiver = Waiver("fleet_loss", "И. Сафин", "0004", "legal допускает отказ вместо утечки")

    def test_valid_waiver_turns_blocker_into_condition(self):
        out = apply_waivers([fleet_blocker()], [self.waiver], ["0001-a", "0004-accept-fleet-loss"])
        assert len(out) == 1
        f = out[0]
        assert f.status == STATUS_WAIVED
        assert f.detail == "63.2% [waiver: И. Сафин, 0004-accept-fleet-loss]"
        assert f.refs == ("0004-accept-fleet-loss",)
        assert f.value == 0.632

    def test_missing_adr_rejects_waiver(self):
        out = apply_waivers([fleet_blocker()], [self.waiver], ["0001-a"])
        assert out[0].status == STATUS_FAIL
        assert out[0].detail == "63.2% [waiver отклонён: нет ADR 0004]"

    def test_empty_owner_or_reason(self):
        out = apply_waivers([fleet_blocker()], [replace(self.waiver, owner="  ")], ["0004-x"])
        assert out[0].status == STATUS_FAIL and out[0].detail.endswith("[waiver отклонён: нет владельца]")
        out = apply_waivers([fleet_blocker()], [replace(self.waiver, reason="")], ["0004-x"])
        assert out[0].detail.endswith("[waiver отклонён: нет причины]")

    def test_missing_evidence_cannot_be_waived(self):
        f = make_finding("fleet_loss", STATUS_MISSING, "нет")
        out = apply_waivers([f], [self.waiver], ["0004-x"])
        assert out == [f]

    def test_adr_check_cannot_be_waived(self):
        f = make_finding("adr_decisions", STATUS_FAIL, "нет ADR: 0001")
        w = Waiver("adr_decisions", "me", "0004", "reason")
        assert apply_waivers([f], [w], ["0004-x"]) == [f]

    def test_condition_is_left_alone(self):
        f = make_finding("silent_faults", STATUS_FAIL, "слепые пятна: a")
        w = Waiver("silent_faults", "me", "0004", "reason")
        assert apply_waivers([f], [w], ["0004-x"]) == [f]

    def test_other_findings_and_order_are_kept(self):
        ok = make_finding("game_day", STATUS_PASS, "ok")
        other = make_finding("retry_storm", STATUS_FAIL, "bad")
        out = apply_waivers([ok, fleet_blocker(), other], [self.waiver], ["0004-x"])
        assert [f.check for f in out] == ["game_day", "fleet_loss", "retry_storm"]
        assert [f.status for f in out] == [STATUS_PASS, STATUS_WAIVED, STATUS_FAIL]


@pytest.mark.unit
class TestDecide:
    def test_go(self):
        assert decide([make_finding("game_day", STATUS_PASS, "ok")]) == VERDICT_GO
        assert decide([]) == VERDICT_GO

    def test_blocker_means_no_go(self):
        assert decide([make_finding("retry_storm", STATUS_FAIL, "x")]) == VERDICT_NO_GO

    def test_missing_blocker_means_no_go(self):
        assert decide([make_finding("game_day", STATUS_MISSING, "x")]) == VERDICT_NO_GO

    def test_condition_means_conditional(self):
        assert decide([make_finding("silent_faults", STATUS_FAIL, "x")]) == VERDICT_CONDITIONAL
        assert decide([make_finding("trace_completeness", STATUS_MISSING, "x")]) == VERDICT_CONDITIONAL

    def test_waived_means_conditional(self):
        f = replace(fleet_blocker(), status=STATUS_WAIVED)
        assert decide([f]) == VERDICT_CONDITIONAL

    def test_blocker_beats_condition(self):
        both = [make_finding("silent_faults", STATUS_FAIL, "x"), make_finding("retry_storm", STATUS_FAIL, "y")]
        assert decide(both) == VERDICT_NO_GO


@pytest.mark.unit
class TestReview:
    def test_clean_bundle_is_go(self):
        report = review(good_bundle())
        assert report.verdict == VERDICT_GO
        assert report.passed == len(report.findings) == len(CHECKS)
        assert report.blockers == () and report.conditions == () and report.actions == ()
        assert report.config_version == "cfg-test"

    def test_findings_order(self):
        report = review(good_bundle())
        assert [f.check for f in report.findings] == [
            "adr_decisions", "runbooks", "postmortem_template", "config_valid", "retry_multiplication",
            "game_day", "fleet_loss", "silent_faults", "retry_storm",
            "governance", "review_capacity", "unit_economics", "release_gate", "trace_completeness"]

    def test_empty_bundle_is_no_go_with_every_check_missing(self):
        report = review(EvidenceBundle())
        assert report.verdict == VERDICT_NO_GO
        assert len(report.findings) == 14
        assert all(f.status == STATUS_MISSING for f in report.findings)
        assert report.passed == 0

    def test_known_risk_blocks_launch(self):
        bundle = replace(good_bundle(), fleet_loss=FleetLossEvidence(3000, 0.632, 0.0, "local"))
        report = review(bundle)
        assert report.verdict == VERDICT_NO_GO
        assert [f.check for f in report.blockers] == ["fleet_loss"]
        assert report.actions == (CHECKS["fleet_loss"].remedy,)

    def test_waiver_with_adr_turns_no_go_into_conditional(self):
        arts = replace(good_artifacts(), adr_files=ADRS + ("0004-accept-fleet-loss",))
        waiver = Waiver("fleet_loss", "И. Сафин", "0004", "контролируемый отказ legal лучше утечки")
        bundle = replace(good_bundle(), artifacts=arts, fleet_loss=FleetLossEvidence(3000, 0.632, 0.0, "local"))
        report = review(bundle, ReadinessPolicy(waivers=(waiver,)))
        assert report.verdict == VERDICT_CONDITIONAL
        assert report.blockers == ()
        assert [f.check for f in report.conditions] == ["fleet_loss"]
        assert report.actions == ()

    def test_waiver_without_adr_file_does_not_help(self):
        waiver = Waiver("fleet_loss", "И. Сафин", "0004", "причина")
        bundle = replace(good_bundle(), fleet_loss=FleetLossEvidence(3000, 0.632, 0.0, "local"))
        assert review(bundle, ReadinessPolicy(waivers=(waiver,))).verdict == VERDICT_NO_GO

    def test_actions_blockers_first_without_duplicates(self):
        bundle = replace(
            good_bundle(),
            silent=SilentEvidence(1, ("a",)),
            storm=StormEvidence("s", 0.9, 0.5, None),
            governance=GovernanceEvidence("v2", 100, 0, 50, True),
        )
        report = review(bundle)
        assert report.actions == (CHECKS["retry_storm"].remedy, CHECKS["silent_faults"].remedy,
                                  CHECKS["review_capacity"].remedy)

    def test_missing_artifacts_do_not_break_waivers(self):
        bundle = replace(good_bundle(), artifacts=None)
        waiver = Waiver("game_day", "me", "0004", "r")
        assert review(bundle, ReadinessPolicy(waivers=(waiver,))).verdict == VERDICT_NO_GO

    def test_report_lookup(self):
        report = review(good_bundle())
        assert report.finding("fleet_loss").status == STATUS_PASS
        with pytest.raises(KeyError):
            report.finding("nope")

    def test_render_go(self):
        text = render_review(review(good_bundle()))
        assert text == "READINESS REVIEW cfg=cfg-test\nVERDICT: GO\npassed: 14/14"

    def test_render_no_go_and_conditions(self):
        bundle = replace(
            good_bundle(),
            fleet_loss=FleetLossEvidence(3000, 0.632, 0.0, "local"),
            silent=SilentEvidence(1, ("a",)),
        )
        lines = render_review(review(bundle)).split("\n")
        assert lines[:3] == ["READINESS REVIEW cfg=cfg-test", "VERDICT: NO_GO", "passed: 12/14"]
        assert lines[3] == "blockers (1):"
        assert lines[4] == ("  [blocker] fleet_loss: неконтролируемых отказов 63.2%, контролируемых отказов 0.0% "
                            "(fallback_route=local)")
        assert lines[5] == "conditions (1):"
        assert lines[6] == "  [fail] silent_faults: слепые пятна: a"
        assert lines[7] == "actions:"
        assert lines[8] == "  - " + CHECKS["fleet_loss"].remedy
        assert lines[9] == "  - " + CHECKS["silent_faults"].remedy
        assert len(lines) == 10


# ------------------------------------------------------------------------------------------------ arch_spec


def make_repo(root: Path, *, modules=PRODUCTION_MODULES, adrs=("0001-a", "0002-b", "0003-c"), runbooks=("r",),
              template=True):
    (root / "app" / "production").mkdir(parents=True)
    for m in modules:
        (root / "app" / "production" / f"{m}.py").write_text("")
    (root / "docs" / "adr").mkdir(parents=True)
    (root / "docs" / "adr" / "TEMPLATE.md").write_text("")
    for a in adrs:
        (root / "docs" / "adr" / f"{a}.md").write_text("")
    (root / "docs" / "runbooks").mkdir(parents=True)
    for r in runbooks:
        (root / "docs" / "runbooks" / f"{r}.md").write_text("")
    if template:
        (root / "docs" / "postmortems").mkdir(parents=True)
        (root / "docs" / "postmortems" / "TEMPLATE.md").write_text("")


@pytest.mark.unit
class TestProductionLayerSpec:
    def test_existing_architecture_spec_is_not_broken(self):
        validator = ArchitectureValidator()
        assert validator.validate(ARCHITECTURE_SPEC) == []
        assert validator.get_score(ARCHITECTURE_SPEC) == 100

    def test_architecture_spec_describes_the_layer(self):
        section = ARCHITECTURE_SPEC["production_layer"]
        assert section["enabled"] is True
        assert section["modules"] == list(PRODUCTION_MODULES)
        assert "readiness" in PRODUCTION_MODULES and "launch" in PRODUCTION_MODULES
        assert len(PRODUCTION_MODULES) == len(set(PRODUCTION_MODULES)) == 22

    def test_complete_repo(self, tmp_path):
        make_repo(tmp_path)
        spec = production_layer_spec(tmp_path)
        assert spec["enabled"] is True
        assert spec["modules"] == list(PRODUCTION_MODULES) and spec["missing_modules"] == []
        assert spec["adr_count"] == 3 and spec["missing_adrs"] == []
        assert spec["runbook_count"] == 1 and spec["postmortem_template"] is True

    def test_empty_repo(self, tmp_path):
        spec = production_layer_spec(tmp_path)
        assert spec["enabled"] is False
        assert spec["modules"] == [] and spec["missing_modules"] == list(PRODUCTION_MODULES)
        assert spec["adr_count"] == 0 and spec["missing_adrs"] == ["0001", "0002", "0003"]
        assert spec["runbook_count"] == 0 and spec["postmortem_template"] is False

    def test_partial_repo_keeps_spec_order(self, tmp_path):
        make_repo(tmp_path, modules=("launch", "inventory", "testkit"), adrs=("0002-b",))
        spec = production_layer_spec(tmp_path)
        assert spec["modules"] == ["testkit", "inventory", "launch"]
        assert spec["missing_modules"][0] == "contracts"
        assert spec["adr_count"] == 1 and spec["missing_adrs"] == ["0001", "0003"]
        assert spec["enabled"] is False

    @pytest.mark.parametrize("hole", ["adrs", "runbooks", "template"])
    def test_each_artifact_hole_disables_the_layer(self, tmp_path, hole):
        make_repo(tmp_path, adrs=() if hole == "adrs" else ("0001-a", "0002-b", "0003-c"),
                  runbooks=() if hole == "runbooks" else ("r",), template=hole != "template")
        spec = production_layer_spec(tmp_path)
        assert spec["missing_modules"] == [] and spec["enabled"] is False

    def test_custom_required_adrs(self, tmp_path):
        make_repo(tmp_path, adrs=("0001-a",))
        assert production_layer_spec(tmp_path, ("0001",))["missing_adrs"] == []

    def test_validate_arch_check_complete(self, tmp_path):
        make_repo(tmp_path)
        assert check_production_layer(tmp_path) == []

    def test_validate_arch_check_lists_problems_in_order(self, tmp_path):
        make_repo(tmp_path, modules=PRODUCTION_MODULES[:-2], adrs=("0001-a",), runbooks=(), template=False)
        assert check_production_layer(tmp_path) == [
            "missing module: app/production/readiness.py",
            "missing module: app/production/launch.py",
            "missing ADR: 0002",
            "missing ADR: 0003",
            "no runbooks in docs/runbooks",
            "missing docs/postmortems/TEMPLATE.md",
        ]


# ------------------------------------------------------------------------------------------------ полный прогон


def _solved() -> bool:
    """Модули курса, нужные полному прогону, решены (эталоны или ваши решения)."""
    from app.production import fault_matrix, testkit

    probe = fault_matrix.run_experiment(
        testkit.production_ready(), [], fault_matrix.game_day_traffic(5), name="probe")
    return probe is not None


@pytest.mark.integration
class TestStandEvidence:
    """Полный прогон на стенде: нужны решённые задания 1.3, 3.1, 3.2, 5.1, 7.1 (см. exercise_1.html)."""

    def test_review_of_production_ready(self):
        if not _solved():
            pytest.skip("задания курса 11 не решены: полный прогон пропущен")
        bundle = collect_stand_evidence(REPO_ROOT, n_requests=1000, rollback_s=240.0)
        report = review(bundle)
        assert report.verdict in (VERDICT_NO_GO, VERDICT_CONDITIONAL)
        assert "fleet_loss" in {f.check for f in report.blockers}
