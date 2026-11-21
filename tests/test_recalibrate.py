import inspect
import json
from pathlib import Path

import pytest

from app.routing.classifier import resolve_class
from app.routing.recalibrate import (
    CHEAP_MODELS,
    CONFIDENCE_GRID,
    DEFAULT_THRESHOLDS,
    OVERPAY_RUB,
    SIMILARITY_GRID,
    STATUS_APPROVED,
    STATUS_BLOCKED,
    STATUS_NO_CHANGE,
    STATUS_PENDING,
    STATUS_REJECTED,
    Guardrails,
    LabeledPrediction,
    Metrics,
    Proposal,
    ThresholdStore,
    Thresholds,
    clip_step,
    evaluate_thresholds,
    load_samples,
    main,
    propose_thresholds,
    search_thresholds,
    violations,
)

KEEP = {"small-local": "keep", "mid-domestic": "keep"}


def resolver(top, confidence, highest, best_similarity, threshold, min_similarity):
    """Правило «неуверенно — выше» из classifier.resolve_class (тесты не зависят от решения урока 3.3)."""
    if best_similarity < min_similarity:
        return "complex", top != "complex"
    if confidence >= threshold:
        return top, False
    return highest, highest != top


def rec(true, top, conf, highest=None, sim=0.8, confirmed=True):
    return LabeledPrediction(true, top, conf, highest or top, sim, confirmed)


def many(n, *args, **kwargs):
    return [rec(*args, **kwargs) for _ in range(n)]


def base_scenario(extra=None):
    """510 записей: 60 сложных, 150 средних, 300 простых; все верны, кроме добавленных extra."""
    samples = many(60, "complex", "complex", 0.95) + many(150, "medium", "medium", 0.95)
    samples += many(300 - len(extra or []), "simple", "simple", 0.95)
    return samples + list(extra or [])


def run(samples, current=DEFAULT_THRESHOLDS, **kwargs):
    kwargs.setdefault("resolver", resolver)
    return propose_thresholds(samples, current, **kwargs)


@pytest.mark.unit
class TestThresholdsAndConstants:
    def test_defaults(self):
        assert DEFAULT_THRESHOLDS == Thresholds(0.75, 0.35)

    @pytest.mark.parametrize("confidence,min_similarity", [(0.0, 0.3), (1.1, 0.3), (0.7, -0.1), (0.7, 1.5)])
    def test_invalid_thresholds_rejected(self, confidence, min_similarity):
        with pytest.raises(ValueError):
            Thresholds(confidence, min_similarity)

    def test_grids_contain_current_defaults(self):
        assert 0.75 in CONFIDENCE_GRID and 0.35 in SIMILARITY_GRID
        assert CHEAP_MODELS == ("small-local", "mid-domestic")

    def test_overpay_table_only_for_upward_errors(self):
        assert OVERPAY_RUB[("simple", "complex")] == pytest.approx(1.90)
        assert ("complex", "simple") not in OVERPAY_RUB

    def test_default_resolver_is_resolve_class(self):
        for fn in (evaluate_thresholds, search_thresholds, propose_thresholds):
            assert inspect.signature(fn).parameters["resolver"].default is resolve_class


@pytest.mark.unit
class TestEvaluateThresholds:
    def test_counts_hand_checked_sample(self):
        samples = [
            rec("simple", "simple", 0.9),                       # верно
            rec("simple", "medium", 0.9),                       # вверх: +0,62
            rec("medium", "simple", 0.9),                       # вниз
            rec("complex", "medium", 0.9, highest="complex"),   # вниз по сложному
            rec("medium", "complex", 0.5, highest="complex"),   # вверх: +2,90
            rec("simple", "simple", 0.9, confirmed=False),      # не учитываем
            rec("simple", "simple", 0.9, sim=0.1),              # «ни на что не похоже» -> сложный: +1,90
        ]
        m = evaluate_thresholds(samples, DEFAULT_THRESHOLDS, resolver=resolver)
        assert (m.n, m.excluded) == (6, 1)
        assert (m.under, m.under_complex, m.over) == (2, 1, 3)
        assert m.overpay_rub == pytest.approx(0.62 + 2.90 + 1.90)
        assert dict(m.n_by_class) == {"simple": 3, "medium": 2, "complex": 1}
        assert m.under_rate == pytest.approx(2 / 6)
        assert m.over_rate == pytest.approx(3 / 6)
        assert m.overpay_per_request == pytest.approx(5.42 / 6)

    def test_threshold_changes_result(self):
        samples = [rec("simple", "simple", 0.70, highest="medium")]
        assert evaluate_thresholds(samples, Thresholds(0.75, 0.35), resolver=resolver).over == 1
        assert evaluate_thresholds(samples, Thresholds(0.70, 0.35), resolver=resolver).over == 0    # порог включительно

    def test_unconfirmed_labels_never_count(self):
        samples = many(5, "complex", "simple", 0.95, confirmed=False)
        m = evaluate_thresholds(samples, DEFAULT_THRESHOLDS, resolver=resolver)
        assert (m.n, m.excluded, m.under) == (0, 5, 0)
        assert m.under_rate == m.over_rate == m.overpay_per_request == 0.0
        assert dict(m.n_by_class) == {"simple": 0, "medium": 0, "complex": 0}

    def test_unknown_class_rejected_even_if_unconfirmed(self):
        with pytest.raises(ValueError):
            evaluate_thresholds([rec("hard", "simple", 0.9, confirmed=False)], DEFAULT_THRESHOLDS, resolver=resolver)

    def test_empty_sample(self):
        m = evaluate_thresholds([], DEFAULT_THRESHOLDS, resolver=resolver)
        assert m.n == 0 and m.overpay_per_request == 0.0


@pytest.mark.unit
class TestGuardrailsAndHelpers:
    def metrics(self, **kwargs):
        defaults = dict(n=600, excluded=0, n_by_class={"simple": 400, "medium": 140, "complex": 60}, under=0, under_complex=0, over=0, overpay_rub=0.0)
        defaults.update(kwargs)
        return Metrics(**defaults)

    def test_clean_metrics_have_no_violations(self):
        assert violations(self.metrics(), Guardrails()) == []

    def test_violation_codes_and_order(self):
        m = self.metrics(n=300, n_by_class={"simple": 200, "medium": 80, "complex": 20}, under=30, under_complex=1)
        assert violations(m, Guardrails()) == ["too_few_samples", "too_few_complex", "under_complex", "under_rate"]

    def test_under_rate_limit_is_strict(self):
        assert violations(self.metrics(under=12), Guardrails()) == []                    # 12 / 600 = 2%
        assert violations(self.metrics(under=13), Guardrails()) == ["under_rate"]

    def test_clip_step(self):
        kw = dict(max_down=0.05, max_up=0.10)
        assert clip_step(0.75, 0.60, **kw) == 0.70
        assert clip_step(0.75, 0.95, **kw) == 0.85
        assert clip_step(0.75, 0.72, **kw) == 0.72
        assert clip_step(0.75, 0.75, **kw) == 0.75
        assert clip_step(0.70, 0.60, **kw) == 0.65          # без хвостов float

    def test_guardrails_defaults_match_decisions(self):
        g = Guardrails()
        assert (g.max_under_complex, g.max_under_rate, g.min_samples, g.min_complex) == (0, 0.02, 500, 40)
        assert (g.max_step_down, g.max_step_up, g.min_gain_rub) == (0.05, 0.10, 0.01)


@pytest.mark.unit
class TestSearchThresholds:
    def test_finds_cheapest_safe_point(self):
        extra = many(100, "simple", "simple", 0.70, highest="medium")
        target = search_thresholds(base_scenario(extra), DEFAULT_THRESHOLDS, Guardrails(), resolver=resolver)
        assert target == Thresholds(0.70, 0.35)          # ближайшая к текущим из точек без переплаты

    def test_tie_goes_to_current(self):
        target = search_thresholds(base_scenario(), DEFAULT_THRESHOLDS, Guardrails(), resolver=resolver)
        assert target == DEFAULT_THRESHOLDS

    def test_unsafe_points_are_skipped(self):
        # сложные ушли бы вниз при любом пороге ниже 0,95: безопасна только строгая уверенность
        extra = many(45, "complex", "medium", 0.90, highest="complex")
        samples = many(60 - 0, "complex", "complex", 0.95) + extra + many(150, "medium", "medium", 0.95) + many(255, "simple", "simple", 0.95)
        target = search_thresholds(samples, DEFAULT_THRESHOLDS, Guardrails(), resolver=resolver)
        assert target is not None and target.confidence == 0.95

    def test_no_safe_point_returns_none(self):
        samples = base_scenario(many(45, "complex", "simple", 1.0, highest="simple"))
        assert search_thresholds(samples, DEFAULT_THRESHOLDS, Guardrails(), resolver=resolver) is None

    def test_custom_grids(self):
        extra = many(100, "simple", "simple", 0.65, highest="medium")
        target = search_thresholds(
            base_scenario(extra), DEFAULT_THRESHOLDS, Guardrails(), resolver=resolver,
            confidence_grid=(0.65, 0.75), similarity_grid=(0.35,),
        )
        assert target == Thresholds(0.65, 0.35)


@pytest.mark.unit
class TestProposeThresholds:
    def test_too_few_samples_blocked(self):
        p = run(many(30, "simple", "simple", 0.9) + many(5, "complex", "complex", 0.9), now=5.0)
        assert p.status == STATUS_BLOCKED
        assert p.reasons == ("too_few_samples", "too_few_complex")
        assert p.proposed == DEFAULT_THRESHOLDS and p.target is None
        assert p.created_at == 5.0

    def test_loosening_with_shadow_confirmed_is_pending(self):
        extra = many(100, "simple", "simple", 0.70, highest="medium")
        p = run(base_scenario(extra), shadow_actions=KEEP, now=7.0)
        assert p.status == STATUS_PENDING
        assert p.proposed == Thresholds(0.70, 0.35)
        assert p.target == p.proposed and "step_limited" not in p.reasons
        assert p.before.overpay_rub == pytest.approx(62.0)
        assert p.after.overpay_rub == 0.0
        assert p.gain_per_request == pytest.approx(62.0 / 510)
        assert p.decided_by is None

    def test_step_is_limited_and_marked(self):
        extra = many(60, "simple", "simple", 0.70, highest="medium") + many(40, "simple", "simple", 0.60, highest="medium")
        p = run(base_scenario(extra), shadow_actions=KEEP)
        assert p.target == Thresholds(0.60, 0.35)
        assert p.proposed == Thresholds(0.70, 0.35)
        assert p.status == STATUS_PENDING and "step_limited" in p.reasons
        assert p.after.overpay_rub == pytest.approx(40 * 0.62)

    def test_loosening_without_shadow_is_blocked(self):
        extra = many(100, "simple", "simple", 0.70, highest="medium")
        p = run(base_scenario(extra))
        assert p.status == STATUS_BLOCKED
        assert p.reasons == ("shadow_not_confirmed:small-local:missing", "shadow_not_confirmed:mid-domestic:missing")
        assert p.proposed == DEFAULT_THRESHOLDS and p.after == p.before

    def test_shadow_watch_is_not_enough(self):
        extra = many(100, "simple", "simple", 0.70, highest="medium")
        p = run(base_scenario(extra), shadow_actions={"small-local": "keep", "mid-domestic": "watch"})
        assert p.status == STATUS_BLOCKED
        assert p.reasons == ("shadow_not_confirmed:mid-domestic:watch",)

    def test_degraded_signals_block_loosening(self):
        extra = many(100, "simple", "simple", 0.70, highest="medium")
        p = run(base_scenario(extra), shadow_actions=KEEP, degraded_models=["small-local", "strong-default"])
        assert p.status == STATUS_BLOCKED
        assert p.reasons == ("signals_degraded:small-local",)

    def test_gain_below_minimum_is_no_change(self):
        extra = many(2, "simple", "simple", 0.70, highest="medium")
        p = run(base_scenario(extra))                      # даже без теневого прогона: менять нечего
        assert p.status == STATUS_NO_CHANGE
        assert p.reasons == ("gain_below_min",)
        assert p.proposed == DEFAULT_THRESHOLDS

    def test_already_optimal_is_no_change(self):
        p = run(base_scenario())
        assert p.status == STATUS_NO_CHANGE and p.reasons == ("already_optimal",)

    def test_tightening_does_not_need_shadow(self):
        current = Thresholds(0.60, 0.35)
        samples = many(40, "complex", "medium", 0.65, highest="complex") + many(220, "medium", "medium", 0.95) + many(250, "simple", "simple", 0.95)
        p = run(samples, current)
        assert p.status == STATUS_PENDING
        assert p.proposed == Thresholds(0.70, 0.35)
        assert p.before.under_complex == 40 and p.after.under_complex == 0

    def test_unsafe_after_step_is_blocked(self):
        # цель — 0,95, но шаг вверх ограничен до 0,85; при 0,85 сложные всё ещё уходят вниз
        samples = many(45, "complex", "medium", 0.90, highest="complex") + many(15, "complex", "complex", 0.95) \
            + many(150, "medium", "medium", 0.95) + many(300, "simple", "simple", 0.95)
        p = run(samples)
        assert p.status == STATUS_BLOCKED
        assert p.reasons[0] == "unsafe_after_step:under_complex"
        assert p.target is not None and p.target.confidence == 0.95
        assert p.proposed == DEFAULT_THRESHOLDS and p.after == p.before

    def test_no_safe_thresholds_is_blocked(self):
        p = run(base_scenario(many(45, "complex", "simple", 1.0, highest="simple")))
        assert p.status == STATUS_BLOCKED and p.reasons == ("no_safe_thresholds",)
        assert p.target is None

    def test_unconfirmed_labels_do_not_block_or_count(self):
        extra = many(100, "simple", "simple", 0.70, highest="medium")
        noise = many(100, "complex", "simple", 0.95, highest="simple", confirmed=False)
        p = run(base_scenario(extra) + noise, shadow_actions=KEEP)
        assert p.status == STATUS_PENDING
        assert p.before.excluded == 100 and p.before.n == 510

    def test_proposal_does_not_mutate_inputs(self):
        samples = base_scenario(many(100, "simple", "simple", 0.70, highest="medium"))
        snapshot = list(samples)
        run(samples, shadow_actions=KEEP)
        assert samples == snapshot


@pytest.mark.unit
class TestProposalDecision:
    def pending(self):
        extra = many(100, "simple", "simple", 0.70, highest="medium")
        return run(base_scenario(extra), shadow_actions=KEEP)

    def test_approve(self):
        approved = self.pending().approve("m.vorontsova", 100.0)
        assert approved.status == STATUS_APPROVED
        assert (approved.decided_by, approved.decided_at) == ("m.vorontsova", 100.0)
        assert approved.proposed == Thresholds(0.70, 0.35)

    def test_reject_records_reason(self):
        rejected = self.pending().reject("m.vorontsova", 100.0, reason="сезон")
        assert rejected.status == STATUS_REJECTED
        assert rejected.reasons[-1] == "rejected:сезон"

    def test_reject_without_reason_keeps_reasons(self):
        p = self.pending()
        assert p.reject("m.vorontsova", 1.0).reasons == p.reasons

    def test_only_pending_can_be_decided(self):
        approved = self.pending().approve("m.vorontsova", 1.0)
        with pytest.raises(ValueError):
            approved.approve("m.vorontsova", 2.0)
        with pytest.raises(ValueError):
            approved.reject("m.vorontsova", 2.0)
        blocked = run(base_scenario(many(100, "simple", "simple", 0.70, highest="medium")))
        with pytest.raises(ValueError):
            blocked.approve("m.vorontsova", 1.0)

    def test_empty_approver_rejected(self):
        with pytest.raises(ValueError):
            self.pending().approve("  ", 1.0)

    def test_proposal_is_immutable(self):
        with pytest.raises(Exception):
            self.pending().status = STATUS_APPROVED


@pytest.mark.unit
class TestThresholdStore:
    def approved(self, current=DEFAULT_THRESHOLDS):
        extra = many(100, "simple", "simple", 0.70, highest="medium")
        return run(base_scenario(extra), current, shadow_actions=KEEP).approve("m.vorontsova", 10.0)

    def test_initial_state(self):
        store = ThresholdStore()
        assert store.active == DEFAULT_THRESHOLDS
        assert len(store.history) == 1

    def test_apply_approved_proposal(self):
        store = ThresholdStore()
        assert store.apply(self.approved(), 20.0) == Thresholds(0.70, 0.35)
        assert store.active == Thresholds(0.70, 0.35)
        assert len(store.history) == 2

    def test_pending_proposal_cannot_be_applied(self):
        pending = run(base_scenario(many(100, "simple", "simple", 0.70, highest="medium")), shadow_actions=KEEP)
        with pytest.raises(ValueError):
            ThresholdStore().apply(pending, 1.0)

    def test_stale_proposal_cannot_be_applied(self):
        store = ThresholdStore()
        proposal = self.approved()
        store.apply(proposal, 1.0)
        with pytest.raises(ValueError):          # построено на 0,75, а действуют уже 0,70
            store.apply(proposal, 2.0)

    def test_rollback_restores_previous_and_keeps_history(self):
        store = ThresholdStore()
        store.apply(self.approved(), 1.0)
        assert store.rollback("i.safin", 2.0) == DEFAULT_THRESHOLDS
        assert store.active == DEFAULT_THRESHOLDS
        assert len(store.history) == 3

    def test_rollback_without_history_fails(self):
        with pytest.raises(ValueError):
            ThresholdStore().rollback("i.safin", 1.0)

    def test_rollback_requires_author(self):
        store = ThresholdStore()
        store.apply(self.approved(), 1.0)
        with pytest.raises(ValueError):
            store.rollback("", 2.0)

    def test_history_is_a_copy(self):
        store = ThresholdStore()
        store.history.append({"fake": True})
        assert len(store.history) == 1


@pytest.mark.unit
class TestLoadSamplesAndCli:
    def write(self, tmp_path, samples):
        path = tmp_path / "control.jsonl"
        lines = [json.dumps(s.__dict__, ensure_ascii=False) for s in samples]
        path.write_text("\n".join(lines) + "\n\n", encoding="utf-8")
        return str(path)

    def test_load_samples_roundtrip(self, tmp_path):
        samples = [rec("simple", "simple", 0.9), rec("complex", "medium", 0.6, highest="complex", sim=0.4, confirmed=False)]
        assert load_samples(self.write(tmp_path, samples)) == samples

    def test_load_samples_reports_line_number(self, tmp_path):
        path = tmp_path / "bad.jsonl"
        path.write_text(json.dumps({"true_class": "simple"}) + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match="1"):
            load_samples(str(path))

    def test_cli_pending_returns_zero(self, tmp_path, capsys):
        path = self.write(tmp_path, base_scenario(many(100, "simple", "simple", 0.70, highest="medium")))
        code = main(["--samples", path, "--shadow", "small-local=keep", "--shadow", "mid-domestic=keep"], resolver=resolver)
        out = json.loads(capsys.readouterr().out)
        assert code == 0
        assert out["status"] == STATUS_PENDING
        assert out["proposed"] == {"confidence": 0.7, "min_similarity": 0.35}

    def test_cli_blocked_returns_two(self, tmp_path, capsys):
        path = self.write(tmp_path, base_scenario(many(100, "simple", "simple", 0.70, highest="medium")))
        code = main(["--samples", path], resolver=resolver)
        out = json.loads(capsys.readouterr().out)
        assert code == 2
        assert out["status"] == STATUS_BLOCKED
        assert out["current"] == {"confidence": 0.75, "min_similarity": 0.35}

    def test_cli_accepts_current_thresholds_and_degraded(self, tmp_path, capsys):
        path = self.write(tmp_path, base_scenario(many(100, "simple", "simple", 0.65, highest="medium")))
        code = main(["--samples", path, "--confidence", "0.70", "--shadow", "small-local=keep", "--shadow", "mid-domestic=keep",
                     "--degraded", "small-local"], resolver=resolver)
        out = json.loads(capsys.readouterr().out)
        assert code == 2
        assert out["reasons"] == ["signals_degraded:small-local"]


@pytest.mark.unit
class TestBundledControlSample:
    """Контрольная выборка недель 8-11 (data/control_sample_w08_w11.jsonl): 800 записей с проверкой человеком и 60 меток модели-судьи."""

    PATH = Path(__file__).resolve().parent.parent / "data" / "control_sample_w08_w11.jsonl"

    def test_cli_on_real_sample(self, capsys):
        code = main(["--samples", str(self.PATH), "--shadow", "small-local=keep", "--shadow", "mid-domestic=keep"], resolver=resolver)
        out = json.loads(capsys.readouterr().out)
        assert code == 0
        assert out["status"] == STATUS_PENDING
        assert out["proposed"] == {"confidence": 0.7, "min_similarity": 0.35}
        assert (out["before"]["n"], out["before"]["excluded"], out["before"]["over"]) == (800, 60, 71)
        assert out["after"]["over"] == 52
        assert out["gain_per_request"] == pytest.approx(0.0233, abs=1e-4)

    def test_why_the_search_stops_at_070(self):
        samples = load_samples(str(self.PATH))
        below = evaluate_thresholds(samples, Thresholds(0.65, 0.35), resolver=resolver)
        sparse = evaluate_thresholds(samples, Thresholds(0.70, 0.30), resolver=resolver)
        assert below.under_complex == 2          # сложные запросы уходят вниз уже при 0,65
        assert sparse.under_complex == 1         # и при снижении порога «ни на что не похоже»


@pytest.mark.integration
class TestRecalibrateIntegration:
    """Нужны запущенный сервис и боевая контрольная выборка. Запуск вручную: pytest -m integration."""

    def test_weekly_job_creates_proposal(self):
        pytest.skip("Требуется запущенный сервис: недельное задание строит Proposal по накопленной контрольной выборке и кладёт его в очередь утверждения")
