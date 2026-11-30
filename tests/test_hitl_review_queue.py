from __future__ import annotations

import math
import random

import pytest

from app.hitl.review_queue import (
    DAY_SECONDS,
    DEFAULT_SLA_SECONDS,
    FLAG_LOW_GOLDEN_ACCURACY,
    FLAG_RUBBER_STAMP,
    MIN_TIME_LEFT_SECONDS,
    REASON_FORCED,
    REASON_HIGH_RISK,
    REASON_LOW_CONFIDENCE,
    REASON_SPOT_CHECK,
    VERDICT_APPROVE,
    VERDICT_REJECT,
    DuplicateItemError,
    ReviewItem,
    ReviewPolicy,
    ReviewQueue,
    Reviewer,
    UnknownAssignmentError,
    UnknownReviewerError,
    cohens_kappa,
    expected_wait_seconds,
    fit_confidence_threshold,
    priority_score,
)


class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class ScriptedRng:
    """random.Random, у которого random() возвращает заранее заданные числа."""

    def __init__(self, *values: float) -> None:
        self._values = list(values)
        self.calls = 0

    def random(self) -> float:
        self.calls += 1
        return self._values.pop(0) if self._values else 0.99


def item(item_id: str = "i1", **kw) -> ReviewItem:
    kw.setdefault("payload", f"ответ {item_id}")
    return ReviewItem(item_id, **kw)


def make_queue(clock=None, *, policy=None, rng=None, golden_every=0):
    clock = clock or FakeClock()
    queue = ReviewQueue(clock, policy or ReviewPolicy(), rng or ScriptedRng(), golden_every=golden_every)
    return queue, clock


# --------------------------------------------------------------------------
# Политика отбора
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestReviewPolicy:
    def test_low_confidence_goes_to_review(self):
        policy = ReviewPolicy(confidence_threshold=0.7, risk_threshold=0.8, spot_check_rate=0.0)
        assert policy.decide(item(confidence=0.69), ScriptedRng()) == REASON_LOW_CONFIDENCE

    def test_threshold_is_strict(self):
        policy = ReviewPolicy(confidence_threshold=0.7, spot_check_rate=0.0)
        assert policy.decide(item(confidence=0.7), ScriptedRng()) is None

    def test_high_risk_goes_to_review_even_if_confident(self):
        policy = ReviewPolicy(risk_threshold=0.8, spot_check_rate=0.0)
        assert policy.decide(item(confidence=0.99, risk=0.8), ScriptedRng()) == REASON_HIGH_RISK

    def test_risk_reason_wins_over_low_confidence(self):
        policy = ReviewPolicy(confidence_threshold=0.7, risk_threshold=0.8)
        assert policy.decide(item(confidence=0.1, risk=0.9), ScriptedRng()) == REASON_HIGH_RISK

    def test_spot_check_picks_confident_answer(self):
        policy = ReviewPolicy(spot_check_rate=0.05)
        assert policy.decide(item(confidence=0.99), ScriptedRng(0.049)) == REASON_SPOT_CHECK
        assert policy.decide(item(confidence=0.99), ScriptedRng(0.05)) is None

    def test_rng_is_not_consumed_when_item_is_selected_anyway(self):
        policy = ReviewPolicy()
        rng = ScriptedRng()
        policy.decide(item(confidence=0.1), rng)
        policy.decide(item(risk=0.95), rng)
        assert rng.calls == 0
        policy.decide(item(confidence=0.99), rng)
        assert rng.calls == 1

    def test_spot_check_share_is_close_to_rate(self):
        policy = ReviewPolicy(spot_check_rate=0.05)
        rng = random.Random(42)
        picked = sum(policy.decide(item(confidence=0.95), rng) is not None for _ in range(4000))
        assert 0.035 < picked / 4000 < 0.065

    @pytest.mark.parametrize("field", ["confidence_threshold", "risk_threshold", "spot_check_rate"])
    def test_rejects_out_of_range(self, field):
        with pytest.raises(ValueError):
            ReviewPolicy(**{field: 1.5})


@pytest.mark.unit
class TestReviewItemValidation:
    @pytest.mark.parametrize(
        "kw",
        [{"confidence": 1.2}, {"risk": -0.1}, {"error_cost_rub": -1}, {"sla_seconds": 0}, {"reviews_required": 0}],
    )
    def test_rejects_bad_values(self, kw):
        with pytest.raises(ValueError):
            item(**kw)


# --------------------------------------------------------------------------
# Приоритет, порог под ёмкость, ожидание, каппа
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestPriorityScore:
    def test_formula_matches_spec(self):
        it = item(confidence=0.5, risk=0.5, error_cost_rub=1000.0)
        # value = 1.5 * (1 + 1000 * 0.5) = 751.5; time_left = 1000
        assert priority_score(it, deadline=1000.0, now=0.0) == pytest.approx(0.7515)

    def test_closer_deadline_means_higher_priority(self):
        it = item(confidence=0.5, error_cost_rub=500.0)
        assert priority_score(it, 600.0, 0.0) > priority_score(it, 6000.0, 0.0)

    def test_expensive_error_beats_cheap_error_with_same_deadline(self):
        cheap = item("a", confidence=0.5, error_cost_rub=100.0)
        dear = item("b", confidence=0.5, error_cost_rub=50_000.0)
        assert priority_score(dear, 3600.0, 0.0) > priority_score(cheap, 3600.0, 0.0)

    def test_higher_risk_raises_priority(self):
        low = item("a", confidence=0.5, error_cost_rub=100.0, risk=0.0)
        high = item("b", confidence=0.5, error_cost_rub=100.0, risk=0.9)
        assert priority_score(high, 3600.0, 0.0) > priority_score(low, 3600.0, 0.0)

    def test_breached_deadline_is_clamped_not_infinite(self):
        it = item(confidence=0.5, error_cost_rub=100.0)
        at_floor = priority_score(it, deadline=100.0, now=100.0 - MIN_TIME_LEFT_SECONDS)
        assert priority_score(it, deadline=100.0, now=5000.0) == pytest.approx(at_floor)
        assert math.isfinite(priority_score(it, deadline=100.0, now=100.0))

    def test_items_without_cost_are_ordered_by_deadline(self):
        label = item("label", kind="label")
        assert priority_score(label, 1000.0, 0.0) > priority_score(label, 5000.0, 0.0)
        assert priority_score(label, 1000.0, 0.0) > 0


@pytest.mark.unit
class TestFitConfidenceThreshold:
    def test_threshold_keeps_review_count_within_capacity(self):
        rng = random.Random(7)
        confidences = [rng.random() for _ in range(400)]
        t = fit_confidence_threshold(confidences, 150, spot_check_rate=0.05)
        # резерв под контрольную выборку: 20 мест, остаётся 130
        assert sum(c < t for c in confidences) <= 130
        assert sum(c < t for c in confidences) >= 129  # порог не занижен: ёмкость используется

    def test_exact_value_on_small_sample(self):
        confidences = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        assert fit_confidence_threshold(confidences, 3, spot_check_rate=0.0) == pytest.approx(0.4)

    def test_spot_check_reserves_capacity_first(self):
        confidences = [i / 100 for i in range(100)]
        # 100 элементов, 5% резерв = 5 мест, на низкую уверенность остаётся 15
        t = fit_confidence_threshold(confidences, 20, spot_check_rate=0.05)
        assert sum(c < t for c in confidences) == 15

    def test_no_budget_left_means_no_threshold_reviews(self):
        confidences = [i / 100 for i in range(100)]
        assert fit_confidence_threshold(confidences, 5, spot_check_rate=0.05) == 0.0
        assert fit_confidence_threshold(confidences, 0, spot_check_rate=0.0) == 0.0

    def test_enough_capacity_returns_max_threshold(self):
        confidences = [0.2, 0.5, 0.9]
        assert fit_confidence_threshold(confidences, 10, spot_check_rate=0.0) == 1.0
        assert fit_confidence_threshold(confidences, 10, spot_check_rate=0.0, max_threshold=0.7) == 0.7

    def test_never_above_max_threshold(self):
        confidences = [i / 100 for i in range(100)]
        t = fit_confidence_threshold(confidences, 90, spot_check_rate=0.0, max_threshold=0.7)
        assert t == pytest.approx(0.7)

    def test_ties_do_not_overflow_capacity(self):
        confidences = [0.5] * 10 + [0.9] * 10
        t = fit_confidence_threshold(confidences, 4, spot_check_rate=0.0)
        assert sum(c < t for c in confidences) <= 4

    def test_negative_capacity_is_error(self):
        with pytest.raises(ValueError):
            fit_confidence_threshold([0.5], -1)


@pytest.mark.unit
class TestExpectedWait:
    def test_story_numbers(self):
        # накопилось 750 ответов, юристы проверяют 150 в день
        assert expected_wait_seconds(750, 150) == pytest.approx(5 * DAY_SECONDS)

    def test_empty_backlog_no_wait(self):
        assert expected_wait_seconds(0, 150) == 0.0

    def test_zero_capacity_is_infinite(self):
        assert expected_wait_seconds(10, 0) == math.inf


@pytest.mark.unit
class TestCohensKappa:
    def test_perfect_agreement(self):
        labels = ["approve", "reject", "approve", "reject"]
        assert cohens_kappa(labels, labels) == pytest.approx(1.0)

    def test_known_value(self):
        a = ["y", "y", "n", "n"]
        b = ["y", "n", "n", "n"]
        assert cohens_kappa(a, b) == pytest.approx(0.5)

    def test_rubber_stamp_has_zero_kappa_despite_high_raw_agreement(self):
        stamp = ["approve"] * 4
        careful = ["approve", "approve", "approve", "reject"]
        assert cohens_kappa(stamp, careful) == pytest.approx(0.0)

    def test_systematic_disagreement_is_negative(self):
        assert cohens_kappa(["y", "n", "y", "n"], ["n", "y", "n", "y"]) == pytest.approx(-1.0)

    def test_single_label_everywhere(self):
        assert cohens_kappa(["x", "x"], ["x", "x"]) == 1.0

    def test_bad_input(self):
        with pytest.raises(ValueError):
            cohens_kappa(["a"], ["a", "b"])
        with pytest.raises(ValueError):
            cohens_kappa([], [])


# --------------------------------------------------------------------------
# Очередь
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestSubmit:
    def test_confident_answer_passes_without_review(self):
        queue, _ = make_queue()
        assert queue.submit(item(confidence=0.95)) is None
        assert queue.stats().waiting == 0

    def test_low_confidence_creates_ticket_with_deadline(self):
        queue, clock = make_queue()
        clock.now = 1000.0
        ticket = queue.submit(item(confidence=0.3, sla_seconds=600.0))
        assert ticket is not None
        assert ticket.reason == REASON_LOW_CONFIDENCE
        assert ticket.enqueued_at == 1000.0
        assert ticket.deadline == 1600.0

    def test_spot_check_uses_injected_rng(self):
        queue, _ = make_queue(rng=ScriptedRng(0.01))
        ticket = queue.submit(item(confidence=0.99))
        assert ticket is not None and ticket.reason == REASON_SPOT_CHECK

    def test_force_enqueues_labeling_task_regardless_of_policy(self):
        queue, _ = make_queue()
        ticket = queue.submit(item("lbl-1", kind="label", confidence=1.0), force=True)
        assert ticket is not None and ticket.reason == REASON_FORCED

    def test_duplicate_item_id(self):
        queue, _ = make_queue()
        queue.submit(item(confidence=0.1))
        with pytest.raises(DuplicateItemError):
            queue.submit(item(confidence=0.1))

    def test_duplicate_check_does_not_consume_rng(self):
        rng = ScriptedRng()
        queue, _ = make_queue(rng=rng)
        queue.submit(item(confidence=0.1))
        with pytest.raises(DuplicateItemError):
            queue.submit(item(confidence=0.99))
        assert rng.calls == 0


@pytest.mark.unit
class TestAssignment:
    def test_returns_none_for_empty_queue(self):
        queue, _ = make_queue()
        queue.add_reviewer(Reviewer("ann", frozenset({"billing"})))
        assert queue.next_for("ann") is None

    def test_unknown_reviewer(self):
        queue, _ = make_queue()
        with pytest.raises(UnknownReviewerError):
            queue.next_for("ghost")

    def test_highest_priority_goes_first(self):
        queue, _ = make_queue()
        queue.add_reviewer(Reviewer("ann", frozenset({"billing"}), daily_capacity=10))
        queue.submit(item("cheap", confidence=0.5, error_cost_rub=100.0, skill="billing"))
        queue.submit(item("dear", confidence=0.5, error_cost_rub=90_000.0, skill="billing"))
        queue.submit(item("mid", confidence=0.5, error_cost_rub=5_000.0, skill="billing"))
        order = [queue.next_for("ann").item.item_id for _ in range(3)]
        assert order == ["dear", "mid", "cheap"]

    def test_approaching_deadline_overtakes_older_but_relaxed_item(self):
        queue, clock = make_queue()
        queue.add_reviewer(Reviewer("ann", frozenset(), daily_capacity=10))
        queue.submit(item("relaxed", confidence=0.5, error_cost_rub=1000.0, sla_seconds=48 * 3600))
        clock.advance(100)
        queue.submit(item("urgent", confidence=0.5, error_cost_rub=1000.0, sla_seconds=900.0))
        assert queue.next_for("ann").item.item_id == "urgent"

    def test_waiting_changes_priority_over_time(self):
        queue, clock = make_queue()
        queue.add_reviewer(Reviewer("ann", frozenset(), daily_capacity=10))
        queue.submit(item("a", confidence=0.5, error_cost_rub=1000.0, sla_seconds=10_000.0))
        clock.advance(5000.0)
        queue.submit(item("b", confidence=0.5, error_cost_rub=1500.0, sla_seconds=10_000.0))
        # у «a» осталось 5000 с, у «b» 10000 с: «a» срочнее, хотя «b» дороже
        assert queue.next_for("ann").item.item_id == "a"

    def test_ties_are_broken_by_deadline_then_item_id(self):
        queue, _ = make_queue()
        queue.add_reviewer(Reviewer("ann", frozenset(), daily_capacity=10))
        queue.submit(item("b", confidence=0.5), force=True)
        queue.submit(item("a", confidence=0.5), force=True)
        assert [queue.next_for("ann").item.item_id for _ in range(2)] == ["a", "b"]

    def test_assigned_item_is_not_given_twice(self):
        queue, _ = make_queue()
        for name in ("ann", "bob"):
            queue.add_reviewer(Reviewer(name, frozenset(), daily_capacity=10))
        queue.submit(item("only", confidence=0.1))
        assert queue.next_for("ann") is not None
        assert queue.next_for("bob") is None

    def test_skills_are_respected(self):
        queue, _ = make_queue()
        queue.add_reviewer(Reviewer("lawyer", frozenset({"legal"}), daily_capacity=10))
        queue.add_reviewer(Reviewer("agent", frozenset({"billing"}), daily_capacity=10))
        queue.submit(item("contract", confidence=0.1, skill="legal"))
        queue.submit(item("invoice", confidence=0.1, skill="billing"))
        queue.submit(item("any", confidence=0.1, skill=""))
        agent_got = {queue.next_for("agent").item.item_id for _ in range(2)}
        assert agent_got == {"invoice", "any"}
        assert queue.next_for("agent") is None          # «contract» требует legal
        assert queue.next_for("lawyer").item.item_id == "contract"
        assert queue.next_for("lawyer") is None

    def test_no_skilled_reviewer_leaves_item_waiting(self):
        queue, _ = make_queue()
        queue.add_reviewer(Reviewer("agent", frozenset({"billing"}), daily_capacity=10))
        queue.submit(item("contract", confidence=0.1, skill="legal"))
        assert queue.next_for("agent") is None
        assert queue.stats().waiting == 1

    def test_daily_capacity_is_hard_limit_and_resets_next_day(self):
        queue, clock = make_queue()
        queue.add_reviewer(Reviewer("ann", frozenset(), daily_capacity=2))
        for i in range(5):
            queue.submit(item(f"i{i}", confidence=0.1))
        assert queue.next_for("ann") is not None
        assert queue.next_for("ann") is not None
        assert queue.next_for("ann") is None
        clock.advance(DAY_SECONDS)
        assert queue.next_for("ann") is not None

    def test_zero_capacity_reviewer_gets_nothing(self):
        queue, _ = make_queue()
        queue.add_reviewer(Reviewer("off", frozenset(), daily_capacity=0))
        queue.submit(item(confidence=0.1))
        assert queue.next_for("off") is None

    def test_assignment_carries_item_and_deadline(self):
        queue, clock = make_queue()
        queue.add_reviewer(Reviewer("ann", frozenset()))
        queue.submit(item("x", confidence=0.1, sla_seconds=900.0))
        clock.advance(60.0)
        a = queue.next_for("ann")
        assert a.reviewer_id == "ann"
        assert a.item.item_id == "x"
        assert a.assigned_at == 60.0
        assert a.deadline == 900.0


@pytest.mark.unit
class TestComplete:
    def _setup(self, **item_kw):
        queue, clock = make_queue()
        queue.add_reviewer(Reviewer("ann", frozenset(), daily_capacity=10))
        queue.add_reviewer(Reviewer("bob", frozenset(), daily_capacity=10))
        queue.add_reviewer(Reviewer("eve", frozenset(), daily_capacity=10))
        queue.submit(item("x", confidence=0.1, sla_seconds=1000.0, **item_kw))
        return queue, clock

    def test_single_review_returns_result(self):
        queue, clock = self._setup()
        a = queue.next_for("ann")
        clock.advance(120.0)
        result = queue.complete(a.assignment_id, VERDICT_APPROVE)
        assert result.item.item_id == "x"
        assert result.verdicts == (("ann", VERDICT_APPROVE),)
        assert result.consensus == VERDICT_APPROVE
        assert result.unanimous is True
        assert result.sla_met is True
        assert result.wait_seconds == 120.0
        assert result.reason == REASON_LOW_CONFIDENCE
        assert queue.stats().waiting == 0 and queue.stats().in_progress == 0

    def test_sla_miss_is_recorded(self):
        queue, clock = self._setup()
        a = queue.next_for("ann")
        clock.advance(1001.0)
        assert queue.complete(a.assignment_id, VERDICT_REJECT).sla_met is False

    def test_double_review_needs_two_different_reviewers(self):
        queue, _ = self._setup(reviews_required=2)
        first = queue.next_for("ann")
        assert queue.next_for("ann") is None            # тот же ревьюер второй раз не получает
        second = queue.next_for("bob")
        assert queue.next_for("eve") is None            # места заняты
        assert queue.complete(first.assignment_id, VERDICT_APPROVE) is None
        result = queue.complete(second.assignment_id, VERDICT_REJECT)
        assert result.verdicts == (("ann", VERDICT_APPROVE), ("bob", VERDICT_REJECT))
        assert result.consensus is None                 # ничья
        assert result.unanimous is False

    def test_majority_consensus(self):
        queue, _ = self._setup(reviews_required=3)
        ids = [queue.next_for(n).assignment_id for n in ("ann", "bob", "eve")]
        queue.complete(ids[0], VERDICT_APPROVE)
        queue.complete(ids[1], VERDICT_APPROVE)
        result = queue.complete(ids[2], VERDICT_REJECT)
        assert result.consensus == VERDICT_APPROVE
        assert result.unanimous is False

    def test_unknown_or_repeated_assignment(self):
        queue, _ = self._setup()
        a = queue.next_for("ann")
        queue.complete(a.assignment_id, VERDICT_APPROVE)
        with pytest.raises(UnknownAssignmentError):
            queue.complete(a.assignment_id, VERDICT_APPROVE)
        with pytest.raises(UnknownAssignmentError):
            queue.complete("nope", VERDICT_APPROVE)

    def test_empty_verdict_is_rejected(self):
        queue, _ = self._setup()
        a = queue.next_for("ann")
        with pytest.raises(ValueError):
            queue.complete(a.assignment_id, "")

    def test_completed_item_can_be_enqueued_again(self):
        queue, _ = self._setup()
        queue.complete(queue.next_for("ann").assignment_id, VERDICT_APPROVE)
        assert queue.submit(item("x", confidence=0.1)) is not None

    def test_reclaim_stale_returns_items_to_queue(self):
        queue, clock = self._setup()
        a = queue.next_for("ann")
        clock.advance(500.0)
        assert queue.reclaim_stale(600.0) == ()
        clock.advance(200.0)
        assert queue.reclaim_stale(600.0) == (a.assignment_id,)
        assert queue.stats().waiting == 1 and queue.stats().in_progress == 0
        assert queue.next_for("bob").item.item_id == "x"
        with pytest.raises(UnknownAssignmentError):
            queue.complete(a.assignment_id, VERDICT_APPROVE)


@pytest.mark.unit
class TestStats:
    def test_stats_snapshot(self):
        queue, clock = make_queue()
        queue.add_reviewer(Reviewer("ann", frozenset(), daily_capacity=5))
        queue.add_reviewer(Reviewer("bob", frozenset(), daily_capacity=3))
        queue.submit(item("a", confidence=0.1, sla_seconds=100.0))
        clock.advance(50.0)
        queue.submit(item("b", confidence=0.1, sla_seconds=1000.0))
        queue.submit(item("c", confidence=0.1, sla_seconds=1000.0))
        queue.next_for("ann")
        clock.advance(100.0)
        s = queue.stats()
        assert s.waiting == 2
        assert s.in_progress == 1
        assert s.remaining_capacity_today == 7
        assert s.oldest_wait_seconds == 100.0     # элемент «a» уже выдан; из ожидающих старший — «b»
        assert s.sla_breached == 0

    def test_breached_counts_only_waiting(self):
        queue, clock = make_queue()
        queue.submit(item("a", confidence=0.1, sla_seconds=100.0))
        queue.submit(item("b", confidence=0.1, sla_seconds=1000.0))
        clock.advance(101.0)
        s = queue.stats()
        assert s.sla_breached == 1
        assert s.oldest_wait_seconds == 101.0


@pytest.mark.unit
class TestGoldenTasks:
    def _queue(self, golden_every=2):
        queue, clock = make_queue(golden_every=golden_every)
        queue.add_reviewer(Reviewer("ann", frozenset({"legal"}), daily_capacity=100))
        queue.add_reviewer(Reviewer("bob", frozenset({"legal"}), daily_capacity=100))
        queue.register_golden(item("g1", payload="заведомо плохой ответ", skill="legal"), VERDICT_REJECT)
        queue.register_golden(item("g2", payload="заведомо верный ответ", skill="legal"), VERDICT_APPROVE)
        for i in range(10):
            queue.submit(item(f"r{i}", confidence=0.1, skill="legal"))
        return queue, clock

    def test_golden_is_inserted_after_every_n_regular_items(self):
        queue, _ = self._queue(golden_every=2)
        ids = []
        for _ in range(5):
            a = queue.next_for("ann")
            ids.append(a.item.item_id)
            queue.complete(a.assignment_id, VERDICT_APPROVE)
        assert [i.startswith("g") for i in ids] == [False, False, True, False, False]
        assert ids[2] == "g1"

    def test_golden_is_never_repeated_for_the_same_reviewer(self):
        queue, _ = self._queue(golden_every=1)
        seen = []
        for _ in range(8):
            a = queue.next_for("ann")
            seen.append(a.item.item_id)
            queue.complete(a.assignment_id, VERDICT_REJECT)
        assert sorted(i for i in seen if i.startswith("g")) == ["g1", "g2"]

    def test_golden_disabled_by_default(self):
        queue, _ = make_queue()
        queue.add_reviewer(Reviewer("ann", frozenset(), daily_capacity=100))
        queue.register_golden(item("g1"), VERDICT_REJECT)
        for i in range(30):
            queue.submit(item(f"r{i}", confidence=0.1))
        for _ in range(30):
            a = queue.next_for("ann")
            assert a.item.item_id != "g1"
            queue.complete(a.assignment_id, VERDICT_APPROVE)

    def test_golden_result_is_hidden_and_goes_to_stats(self):
        queue, _ = self._queue(golden_every=1)
        a1 = queue.next_for("ann")
        assert queue.complete(a1.assignment_id, VERDICT_APPROVE) is not None   # обычная проверка
        a2 = queue.next_for("ann")
        assert a2.item.item_id == "g1"
        assert queue.complete(a2.assignment_id, VERDICT_APPROVE) is None       # ошибка на золотом
        stats = queue.reviewer_stats("ann")
        assert stats.reviews == 1
        assert stats.golden_total == 1 and stats.golden_correct == 0
        assert stats.golden_accuracy == 0.0

    def test_golden_does_not_count_as_regular_approval(self):
        queue, _ = self._queue(golden_every=1)
        for _ in range(4):
            a = queue.next_for("ann")
            queue.complete(a.assignment_id, VERDICT_APPROVE)
        stats = queue.reviewer_stats("ann")
        assert stats.reviews == 2 and stats.approvals == 2
        assert stats.golden_total == 2 and stats.golden_correct == 1
        assert stats.approval_rate == 1.0

    def test_golden_consumes_daily_capacity(self):
        queue, _ = make_queue(golden_every=1)
        queue.add_reviewer(Reviewer("ann", frozenset(), daily_capacity=2))
        queue.register_golden(item("g1"), VERDICT_REJECT)
        for i in range(5):
            queue.submit(item(f"r{i}", confidence=0.1))
        ids = []
        for _ in range(3):
            a = queue.next_for("ann")
            if a is None:
                break
            ids.append(a.item.item_id)
            queue.complete(a.assignment_id, VERDICT_REJECT)
        assert len(ids) == 2 and "g1" in ids

    def test_golden_respects_skills(self):
        queue, _ = make_queue(golden_every=1)
        queue.add_reviewer(Reviewer("agent", frozenset({"billing"}), daily_capacity=100))
        queue.register_golden(item("g-legal", skill="legal"), VERDICT_REJECT)
        for i in range(3):
            queue.submit(item(f"r{i}", confidence=0.1, skill="billing"))
        for _ in range(3):
            a = queue.next_for("agent")
            assert a.item.item_id != "g-legal"
            queue.complete(a.assignment_id, VERDICT_APPROVE)

    def test_stale_golden_can_be_issued_again(self):
        queue, clock = self._queue(golden_every=1)
        queue.complete(queue.next_for("ann").assignment_id, VERDICT_APPROVE)
        g = queue.next_for("ann")
        assert g.item.item_id == "g1"
        clock.advance(1000.0)
        assert queue.reclaim_stale(500.0) == (g.assignment_id,)
        queue.complete(queue.next_for("ann").assignment_id, VERDICT_APPROVE)
        assert queue.next_for("ann").item.item_id == "g1"


@pytest.mark.unit
class TestReviewerQuality:
    def _run(self, queue, reviewer_id, verdicts, clock, seconds=30.0):
        for verdict in verdicts:
            a = queue.next_for(reviewer_id)
            clock.advance(seconds)
            queue.complete(a.assignment_id, verdict)

    def test_mean_seconds(self):
        queue, clock = make_queue()
        queue.add_reviewer(Reviewer("ann", frozenset(), daily_capacity=100))
        for i in range(2):
            queue.submit(item(f"r{i}", confidence=0.1))
        assert queue.reviewer_stats("ann").mean_seconds is None
        self._run(queue, "ann", [VERDICT_APPROVE, VERDICT_APPROVE], clock, seconds=30.0)
        assert queue.reviewer_stats("ann").mean_seconds == pytest.approx(30.0)

    def test_stats_for_new_reviewer_are_empty(self):
        queue, _ = make_queue()
        queue.add_reviewer(Reviewer("ann", frozenset()))
        st = queue.reviewer_stats("ann")
        assert st.reviews == 0 and st.approval_rate is None and st.golden_accuracy is None

    def test_unknown_reviewer_stats(self):
        queue, _ = make_queue()
        with pytest.raises(UnknownReviewerError):
            queue.reviewer_stats("ghost")

    def test_rubber_stamp_and_low_golden_accuracy_are_flagged(self):
        queue, clock = make_queue(golden_every=4)
        queue.add_reviewer(Reviewer("stamp", frozenset(), daily_capacity=1000))
        queue.add_reviewer(Reviewer("careful", frozenset(), daily_capacity=1000))
        for i in range(10):
            queue.register_golden(item(f"g{i}"), VERDICT_REJECT if i % 2 == 0 else VERDICT_APPROVE)
        for i in range(120):
            queue.submit(item(f"r{i}", confidence=0.1))
        # «stamp» одобряет всё подряд
        for _ in range(30):
            a = queue.next_for("stamp")
            queue.complete(a.assignment_id, VERDICT_APPROVE)
        # «careful» отвечает на золотые правильно, обычные — вперемешку
        n = 0
        for _ in range(30):
            a = queue.next_for("careful")
            if a.item.item_id.startswith("g"):
                verdict = VERDICT_REJECT if int(a.item.item_id[1:]) % 2 == 0 else VERDICT_APPROVE
            else:
                n += 1
                verdict = VERDICT_APPROVE if n % 3 else VERDICT_REJECT
            queue.complete(a.assignment_id, verdict)
        stamp = queue.reviewer_stats("stamp")
        assert stamp.golden_total >= 5
        assert stamp.golden_accuracy < 0.8
        assert stamp.approval_rate == 1.0
        careful = queue.reviewer_stats("careful")
        assert careful.golden_accuracy == 1.0
        flags = queue.flag_reviewers(min_golden=5, min_reviews=20)
        assert {(f.reviewer_id, f.flag) for f in flags} == {
            ("stamp", FLAG_LOW_GOLDEN_ACCURACY),
            ("stamp", FLAG_RUBBER_STAMP),
        }

    def test_flags_need_enough_data(self):
        queue, clock = make_queue(golden_every=1)
        queue.add_reviewer(Reviewer("ann", frozenset(), daily_capacity=100))
        queue.register_golden(item("g1"), VERDICT_REJECT)
        for i in range(4):
            queue.submit(item(f"r{i}", confidence=0.1))
        self._run(queue, "ann", [VERDICT_APPROVE] * 3, clock)
        assert queue.flag_reviewers() == ()

    def test_agreement_between_reviewers(self):
        queue, _ = make_queue()
        for name in ("ann", "bob", "eve"):
            queue.add_reviewer(Reviewer(name, frozenset(), daily_capacity=100))
        verdicts = {
            "x1": ("approve", "approve"),
            "x2": ("approve", "reject"),
            "x3": ("reject", "reject"),
            "x4": ("reject", "reject"),
        }
        for item_id in verdicts:
            queue.submit(item(item_id, confidence=0.1, reviews_required=2))
        for item_id, (a_verdict, b_verdict) in verdicts.items():
            a = queue.next_for("ann")
            b = queue.next_for("bob")
            assert a.item.item_id == b.item.item_id
            queue.complete(a.assignment_id, verdicts[a.item.item_id][0])
            queue.complete(b.assignment_id, verdicts[b.item.item_id][1])
        # po = 3/4; ann: 2/2, bob: 1/3 approve/reject -> pe = (2*1 + 2*3) / 16 = 0.5
        assert queue.agreement("ann", "bob") == pytest.approx(0.5)
        assert queue.agreement("bob", "ann") == pytest.approx(0.5)
        assert queue.agreement("ann", "eve") is None


@pytest.mark.unit
class TestCapacityScenario:
    def test_threshold_tuned_to_capacity_keeps_queue_from_growing(self):
        """400 ответов в день, 150 проверок: порог подстраивается, очередь не растёт."""
        rng = random.Random(11)
        confidences = [rng.random() ** 0.5 for _ in range(400)]     # уверенность смещена к высоким значениям
        clock = FakeClock()
        naive = ReviewQueue(clock, ReviewPolicy(confidence_threshold=0.9, spot_check_rate=0.0), ScriptedRng())
        t = fit_confidence_threshold(confidences, 150, spot_check_rate=0.05, max_threshold=0.9)
        tuned = ReviewQueue(
            clock, ReviewPolicy(confidence_threshold=t, spot_check_rate=0.05), random.Random(3)
        )
        for q in (naive, tuned):
            for name in ("lawyer_1", "lawyer_2"):
                q.add_reviewer(Reviewer(name, frozenset(), daily_capacity=75))
            for i, c in enumerate(confidences):
                q.submit(item(f"r{i}", confidence=c, error_cost_rub=1000.0))
        assert naive.stats().waiting > 150
        assert tuned.stats().waiting <= 150 * 1.1
        assert expected_wait_seconds(naive.stats().waiting - 150, 150) > DAY_SECONDS
        assert t < 0.9

    def test_default_sla_is_sane(self):
        assert DEFAULT_SLA_SECONDS > 0
