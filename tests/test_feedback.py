import pytest

from app.routing.feedback import (
    DEFAULT_ATTRIBUTION_WINDOW_S,
    EXPLICIT_SIGNALS,
    NEGATIVE_SIGNALS,
    POSITIVE_SIGNALS,
    SIGNAL_ABANDONED,
    SIGNAL_COPIED,
    SIGNAL_ESCALATION,
    SIGNAL_HUMAN_HANDOFF,
    SIGNAL_REFORMULATION,
    SIGNAL_THUMBS_DOWN,
    SIGNAL_THUMBS_UP,
    SIGNALS,
    UNKNOWN_INTENT_KEY,
    FeedbackCollector,
    FeedbackEvent,
    FeedbackLedger,
    ReformulationDetector,
    RouteKey,
    RouteStats,
)

SMALL = "small-local"
MID = "mid-domestic"

# Три «темы» в трёхмерном пространстве: две близкие формулировки про отпуск и одна про кассу.
VACATION = [1.0, 0.0, 0.0]
VACATION_REPHRASED = [0.95, 0.31, 0.0]       # косинус с VACATION ≈ 0,95
CASH_DESK = [0.0, 1.0, 0.0]
TEXTS = {
    "сколько дней отпуска осталось": VACATION,
    "остаток отпуска, сколько дней": VACATION_REPHRASED,
    "как закрыть смену на кассе": CASH_DESK,
}


class FakeClock:
    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class CountingEmbedder:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, text: str):
        self.calls += 1
        return TEXTS[text]


def key(model=SMALL, cls="simple", intent="reference") -> RouteKey:
    return RouteKey(model, cls, intent)


def ledger_with(n_served: int, k: RouteKey = None, at: float = 0.0) -> FeedbackLedger:
    k = k or key()
    ledger = FeedbackLedger()
    for i in range(n_served):
        ledger.register(f"{k.model}-{k.request_class}-{i}", k.model, k.request_class, k.intent, at)
    return ledger


@pytest.mark.unit
class TestSignalConstants:
    def test_groups_are_consistent(self):
        assert set(EXPLICIT_SIGNALS) <= set(SIGNALS)
        assert set(NEGATIVE_SIGNALS) | set(POSITIVE_SIGNALS) == set(SIGNALS)
        assert not set(NEGATIVE_SIGNALS) & set(POSITIVE_SIGNALS)
        assert len(set(SIGNALS)) == len(SIGNALS) == 7


@pytest.mark.unit
class TestRouteStats:
    def test_rates(self):
        stats = RouteStats(key(), served=200, counts={SIGNAL_THUMBS_UP: 6, SIGNAL_THUMBS_DOWN: 4}, unhappy=10)
        assert stats.rate(SIGNAL_THUMBS_UP) == pytest.approx(0.03)
        assert stats.rate(SIGNAL_COPIED) == 0.0
        assert stats.bad_rate == pytest.approx(0.05)
        assert stats.explicit_share == pytest.approx(0.05)

    def test_zero_served_is_zero(self):
        stats = RouteStats(key(), served=0)
        assert stats.bad_rate == 0.0
        assert stats.explicit_share == 0.0
        assert stats.rate(SIGNAL_THUMBS_UP) == 0.0

    def test_unknown_signal_rejected(self):
        with pytest.raises(ValueError):
            RouteStats(key(), served=10).rate("like")


@pytest.mark.unit
class TestFeedbackLedger:
    def test_register_returns_key_and_counts_served(self):
        ledger = FeedbackLedger()
        k = ledger.register("r1", SMALL, "simple", "reference", 0.0)
        assert k == key()
        assert ledger.stats(k).served == 1

    def test_register_is_idempotent(self):
        ledger = FeedbackLedger()
        ledger.register("r1", SMALL, "simple", "reference", 0.0)
        ledger.register("r1", SMALL, "simple", "reference", 5.0)
        assert ledger.stats(key()).served == 1

    def test_missing_intent_becomes_unknown_key(self):
        ledger = FeedbackLedger()
        assert ledger.register("r1", SMALL, "simple", None, 0.0).intent == UNKNOWN_INTENT_KEY
        assert ledger.register("r2", SMALL, "simple", "", 0.0).intent == UNKNOWN_INTENT_KEY

    def test_empty_request_id_rejected(self):
        with pytest.raises(ValueError):
            FeedbackLedger().register("", SMALL, "simple", "reference", 0.0)

    def test_invalid_window_rejected(self):
        with pytest.raises(ValueError):
            FeedbackLedger(attribution_window_s=0)

    def test_record_counts_signal(self):
        ledger = ledger_with(3)
        assert ledger.record(FeedbackEvent("small-local-simple-0", SIGNAL_THUMBS_UP, 10.0)) is True
        stats = ledger.stats(key())
        assert stats.counts[SIGNAL_THUMBS_UP] == 1
        assert stats.unhappy == 0

    def test_unknown_signal_raises(self):
        ledger = ledger_with(1)
        with pytest.raises(ValueError):
            ledger.record(FeedbackEvent("small-local-simple-0", "like", 1.0))

    def test_orphan_event_is_counted_not_raised(self):
        ledger = ledger_with(1)
        assert ledger.record(FeedbackEvent("no-such-request", SIGNAL_THUMBS_DOWN, 1.0)) is False
        assert ledger.orphan_events == 1

    def test_late_event_is_ignored(self):
        ledger = ledger_with(1, at=0.0)
        late = DEFAULT_ATTRIBUTION_WINDOW_S + 1
        assert ledger.record(FeedbackEvent("small-local-simple-0", SIGNAL_THUMBS_DOWN, late)) is False
        assert ledger.late_events == 1
        assert ledger.stats(key()).unhappy == 0

    def test_event_exactly_on_window_boundary_is_counted(self):
        ledger = ledger_with(1, at=0.0)
        assert ledger.record(FeedbackEvent("small-local-simple-0", SIGNAL_THUMBS_DOWN, DEFAULT_ATTRIBUTION_WINDOW_S)) is True

    def test_duplicate_signal_counted_once(self):
        ledger = ledger_with(1)
        event = FeedbackEvent("small-local-simple-0", SIGNAL_THUMBS_DOWN, 1.0)
        assert ledger.record(event) is True
        assert ledger.record(event) is False
        assert ledger.stats(key()).counts[SIGNAL_THUMBS_DOWN] == 1

    def test_unhappy_counts_distinct_requests(self):
        ledger = ledger_with(10)
        for signal in (SIGNAL_THUMBS_DOWN, SIGNAL_REFORMULATION, SIGNAL_ESCALATION):
            ledger.record(FeedbackEvent("small-local-simple-0", signal, 1.0))
        ledger.record(FeedbackEvent("small-local-simple-1", SIGNAL_HUMAN_HANDOFF, 1.0))
        ledger.record(FeedbackEvent("small-local-simple-2", SIGNAL_COPIED, 1.0))
        stats = ledger.stats(key())
        assert stats.unhappy == 2
        assert stats.bad_rate == pytest.approx(0.2)

    def test_explicit_share(self):
        ledger = ledger_with(10)
        ledger.record(FeedbackEvent("small-local-simple-0", SIGNAL_THUMBS_UP, 1.0))
        ledger.record(FeedbackEvent("small-local-simple-1", SIGNAL_THUMBS_DOWN, 1.0))
        ledger.record(FeedbackEvent("small-local-simple-2", SIGNAL_ABANDONED, 1.0))
        assert ledger.stats(key()).explicit_share == pytest.approx(0.2)

    def test_stats_for_unknown_key_is_empty(self):
        stats = FeedbackLedger().stats(key("strong-default", "complex", "analytics"))
        assert stats.served == 0
        assert set(stats.counts) == set(SIGNALS)
        assert all(v == 0 for v in stats.counts.values())

    def test_stats_returns_copy(self):
        ledger = ledger_with(2)
        stats = ledger.stats(key())
        try:
            stats.counts[SIGNAL_THUMBS_UP] = 99
        except TypeError:
            pass
        assert ledger.stats(key()).counts[SIGNAL_THUMBS_UP] == 0

    def test_keys_sorted(self):
        ledger = FeedbackLedger()
        ledger.register("a", SMALL, "simple", "reference", 0.0)
        ledger.register("b", MID, "medium", "procedure", 0.0)
        ledger.register("c", MID, "medium", "analytics", 0.0)
        assert ledger.keys() == [key(MID, "medium", "analytics"), key(MID, "medium", "procedure"), key()]

    def test_aggregate_by_model_and_class(self):
        ledger = FeedbackLedger()
        for i in range(4):
            ledger.register(f"a{i}", SMALL, "simple", "reference", 0.0)
        for i in range(6):
            ledger.register(f"b{i}", SMALL, "medium", "procedure", 0.0)
        ledger.register("c0", MID, "medium", "procedure", 0.0)
        ledger.record(FeedbackEvent("a0", SIGNAL_THUMBS_DOWN, 1.0))
        ledger.record(FeedbackEvent("b0", SIGNAL_REFORMULATION, 1.0))
        ledger.record(FeedbackEvent("c0", SIGNAL_REFORMULATION, 1.0))
        by_model = ledger.aggregate(model=SMALL)
        assert by_model.key == RouteKey(SMALL, "*", "*")
        assert (by_model.served, by_model.unhappy) == (10, 2)
        by_class = ledger.aggregate(request_class="medium")
        assert by_class.key == RouteKey("*", "medium", "*")
        assert (by_class.served, by_class.unhappy) == (7, 2)
        everything = ledger.aggregate()
        assert (everything.served, everything.unhappy) == (11, 3)

    def test_degraded_keys(self):
        ledger = FeedbackLedger()
        bad, ok, few = key(SMALL, "medium", "procedure"), key(SMALL, "simple", "reference"), key(MID, "medium", "reference")
        for k, n, unhappy in ((bad, 200, 24), (ok, 300, 20), (few, 50, 20)):
            for i in range(n):
                ledger.register(f"{k}-{i}", k.model, k.request_class, k.intent, 0.0)
            for i in range(unhappy):
                ledger.record(FeedbackEvent(f"{k}-{i}", SIGNAL_REFORMULATION, 1.0))
        baseline = {bad: 0.08, ok: 0.06, few: 0.05}       # bad: 12% > 8% + 2 п.п.; ok: 6,7% < 6% + 2; few: мало данных
        assert ledger.degraded_keys(baseline) == [bad]

    def test_degraded_keys_threshold_is_strict_and_baseline_required(self):
        ledger = FeedbackLedger()
        k = key()
        for i in range(200):
            ledger.register(f"r{i}", k.model, k.request_class, k.intent, 0.0)
        for i in range(20):
            ledger.record(FeedbackEvent(f"r{i}", SIGNAL_THUMBS_DOWN, 1.0))      # bad_rate = 0,10
        assert ledger.degraded_keys({k: 0.08}) == []             # 0,10 > 0,10 неверно: строго больше
        assert ledger.degraded_keys({k: 0.07}) == [k]
        assert ledger.degraded_keys({}) == []


@pytest.mark.unit
class TestReformulationDetector:
    def make(self, clock=None, **kwargs):
        clock = clock or FakeClock()
        embed = CountingEmbedder()
        return ReformulationDetector(embed, clock=clock, **kwargs), clock, embed

    def test_similar_question_within_window_flags_previous(self):
        detector, clock, _ = self.make()
        assert detector.observe("u1", "r1", "сколько дней отпуска осталось") is None
        clock.advance(60)
        assert detector.observe("u1", "r2", "остаток отпуска, сколько дней") == "r1"

    def test_different_topic_is_not_reformulation(self):
        detector, clock, _ = self.make()
        detector.observe("u1", "r1", "сколько дней отпуска осталось")
        clock.advance(30)
        assert detector.observe("u1", "r2", "как закрыть смену на кассе") is None

    def test_outside_window_is_not_reformulation(self):
        detector, clock, _ = self.make()
        detector.observe("u1", "r1", "сколько дней отпуска осталось")
        clock.advance(301)
        assert detector.observe("u1", "r2", "остаток отпуска, сколько дней") is None

    def test_window_boundary_is_inclusive(self):
        detector, clock, _ = self.make()
        detector.observe("u1", "r1", "сколько дней отпуска осталось")
        clock.advance(300)
        assert detector.observe("u1", "r2", "остаток отпуска, сколько дней") == "r1"

    def test_similarity_threshold_is_inclusive(self):
        detector, clock, _ = self.make(similarity=1.0)
        detector.observe("u1", "r1", "сколько дней отпуска осталось")
        assert detector.observe("u1", "r2", "сколько дней отпуска осталось") == "r1"     # то же самое, косинус 1,0
        detector, clock, _ = self.make(similarity=0.99)
        detector.observe("u1", "r1", "сколько дней отпуска осталось")
        assert detector.observe("u1", "r2", "остаток отпуска, сколько дней") is None      # 0,95 < 0,99

    def test_users_are_independent(self):
        detector, clock, _ = self.make()
        detector.observe("u1", "r1", "сколько дней отпуска осталось")
        assert detector.observe("u2", "r2", "остаток отпуска, сколько дней") is None

    def test_chain_points_to_latest_previous_request(self):
        detector, clock, _ = self.make()
        detector.observe("u1", "r1", "сколько дней отпуска осталось")
        clock.advance(10)
        assert detector.observe("u1", "r2", "остаток отпуска, сколько дней") == "r1"
        clock.advance(10)
        assert detector.observe("u1", "r3", "сколько дней отпуска осталось") == "r2"

    def test_empty_text_changes_nothing(self):
        detector, clock, embed = self.make()
        detector.observe("u1", "r1", "сколько дней отпуска осталось")
        clock.advance(5)
        assert detector.observe("u1", "r2", "   ") is None
        assert embed.calls == 1
        clock.advance(5)
        assert detector.observe("u1", "r3", "остаток отпуска, сколько дней") == "r1"

    def test_one_embedding_call_per_request(self):
        detector, clock, embed = self.make()
        detector.observe("u1", "r1", "сколько дней отпуска осталось")
        detector.observe("u1", "r2", "остаток отпуска, сколько дней")
        assert embed.calls == 2

    def test_invalid_parameters_rejected(self):
        with pytest.raises(ValueError):
            ReformulationDetector(CountingEmbedder(), window_s=0)
        with pytest.raises(ValueError):
            ReformulationDetector(CountingEmbedder(), similarity=0.0)
        with pytest.raises(ValueError):
            ReformulationDetector(CountingEmbedder(), similarity=1.2)

    def test_prune_removes_only_expired(self):
        detector, clock, _ = self.make()
        detector.observe("old", "r1", "сколько дней отпуска осталось")
        clock.advance(200)
        detector.observe("fresh", "r2", "как закрыть смену на кассе")
        clock.advance(101)                       # «old» теперь 301 с, «fresh» 101 с
        assert detector.prune() == 1
        assert detector.prune() == 0
        clock.advance(10)
        assert detector.observe("fresh", "r3", "как закрыть смену на кассе") == "r2"

    def test_prune_keeps_record_exactly_on_boundary(self):
        detector, clock, _ = self.make()
        detector.observe("u1", "r1", "сколько дней отпуска осталось")
        clock.advance(300)
        assert detector.prune() == 0


@pytest.mark.unit
class TestFeedbackCollector:
    def make(self):
        clock = FakeClock()
        ledger = FeedbackLedger()
        detector = ReformulationDetector(CountingEmbedder(), clock=clock)
        return FeedbackCollector(ledger, detector, clock), ledger, clock

    def test_reformulation_marks_previous_request(self):
        collector, ledger, clock = self.make()
        assert collector.on_request("u1", "r1", "сколько дней отпуска осталось", model=SMALL, request_class="simple", intent="reference") is None
        clock.advance(40)
        previous = collector.on_request("u1", "r2", "остаток отпуска, сколько дней", model=MID, request_class="medium", intent="reference")
        assert previous == "r1"
        # недовольство записано маршруту ПРЕДЫДУЩЕГО ответа, а не нового
        assert ledger.stats(key(SMALL, "simple", "reference")).counts[SIGNAL_REFORMULATION] == 1
        assert ledger.stats(key(MID, "medium", "reference")).counts[SIGNAL_REFORMULATION] == 0
        assert ledger.stats(key(MID, "medium", "reference")).served == 1

    def test_unrelated_requests_leave_no_signals(self):
        collector, ledger, clock = self.make()
        collector.on_request("u1", "r1", "сколько дней отпуска осталось", model=SMALL, request_class="simple")
        clock.advance(40)
        assert collector.on_request("u1", "r2", "как закрыть смену на кассе", model=SMALL, request_class="simple") is None
        assert ledger.aggregate().unhappy == 0
        assert ledger.keys() == [key(SMALL, "simple", UNKNOWN_INTENT_KEY)]

    def test_detector_failure_does_not_break_request(self):
        clock = FakeClock()
        ledger = FeedbackLedger()

        def broken(text):
            raise RuntimeError("encoder is down")

        collector = FeedbackCollector(ledger, ReformulationDetector(broken, clock=clock), clock)
        assert collector.on_request("u1", "r1", "любой текст", model=SMALL, request_class="simple") is None
        assert ledger.stats(key(SMALL, "simple", UNKNOWN_INTENT_KEY)).served == 1

    def test_on_signal_uses_clock_and_ledger(self):
        collector, ledger, clock = self.make()
        collector.on_request("u1", "r1", "сколько дней отпуска осталось", model=SMALL, request_class="simple", intent="reference")
        clock.advance(20)
        assert collector.on_signal("r1", SIGNAL_THUMBS_DOWN) is True
        assert collector.on_signal("r1", SIGNAL_THUMBS_DOWN) is False
        assert collector.on_signal("missing", SIGNAL_THUMBS_UP) is False
        assert ledger.stats(key(SMALL, "simple", "reference")).unhappy == 1


@pytest.mark.integration
class TestFeedbackIntegration:
    """Нужен запущенный сервис «Навигатор». Запуск вручную: pytest -m integration."""

    def test_feedback_endpoint_records_thumbs(self):
        pytest.skip("Требуется запущенный сервис: POST /feedback {request_id, signal} -> журнал обратной связи")

    def test_metrics_feedback_endpoint_reports_routes(self):
        pytest.skip("Требуется запущенный сервис: GET /metrics/feedback -> доли сигналов по маршрутам")
