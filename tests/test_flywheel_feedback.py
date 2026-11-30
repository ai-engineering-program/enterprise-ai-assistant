import math

import pytest

from app.evaluation.cases import SystemVersion
from app.flywheel.feedback import (
    ADD_ADDED,
    ADD_DUPLICATE,
    ADD_REPLACED,
    ADD_STALE,
    FWD_ALREADY,
    FWD_ERROR,
    FWD_REJECTED,
    FWD_SENT,
    FWD_SKIPPED_FACT,
    MAX_TEXT_CHARS,
    RATING_DOWN,
    RATING_UP,
    SUPPORT_TAXONOMY,
    TARGET_ANSWER,
    TARGET_FACT,
    TARGET_OTHER,
    TARGET_UNKNOWN,
    FeedbackError,
    FeedbackEvent,
    FeedbackStore,
    Reason,
    ReasonTaxonomy,
    RoutingBridge,
    build_event,
    classify_event,
    pseudonymize,
    quality_negatives,
    reason_breakdown,
    reweighted_down_rate,
    routing_signal,
    skewed_slices,
    slice_bias,
    target_split,
)
from app.routing.feedback import SIGNAL_THUMBS_DOWN, SIGNAL_THUMBS_UP

TAX = SUPPORT_TAXONOMY
SYSTEM = SystemVersion("support-v7", "model-m", index_version="idx-3")


@pytest.fixture(autouse=True)
def _reset_tracing_context():
    from app.observability import tracing

    var = getattr(tracing, "_current_span", None)
    if var is not None:
        var.set(None)
    yield
    if var is not None:
        var.set(None)


class Ids:
    def __init__(self, prefix="fb"):
        self.n = 0
        self.prefix = prefix

    def __call__(self):
        self.n += 1
        return f"{self.prefix}-{self.n}"


class Clock:
    def __init__(self, start=1000.0):
        self.now = start

    def __call__(self):
        return self.now

    def advance(self, s):
        self.now += s
        return self.now


def make(
    rating=RATING_DOWN,
    reasons=("factual_error",),
    *,
    trace_id="tr-1",
    user_id="u1",
    request_id="req-1",
    clock=None,
    ids=None,
    slices=None,
    **kw,
):
    clock = clock or Clock()
    ids = ids or Ids()
    return build_event(
        TAX,
        trace_id=trace_id,
        request_id=request_id,
        user_id=user_id,
        rating=rating,
        reasons=reasons if rating == RATING_DOWN else (),
        system=SYSTEM,
        clock=clock,
        new_id=ids,
        slices=slices,
        **kw,
    )


def raw_event(event_id, *, rating=RATING_DOWN, reasons=("factual_error",), trace_id=None, user="h", at=1.0, slices=None):
    return FeedbackEvent(
        event_id=event_id,
        trace_id=trace_id or f"tr-{event_id}",
        request_id=f"req-{event_id}",
        user_hash=user + event_id,
        rating=rating,
        created_at=at,
        reasons=tuple(reasons),
        system=SYSTEM,
        slices=slices or {},
    )


# ------------------------------------------------------------------------------------------
# Задание 1: таксономия, контракт события, хранилище
# ------------------------------------------------------------------------------------------


@pytest.mark.unit
class TestTaxonomy:
    def test_default_taxonomy_codes_and_targets(self):
        assert "factual_error" in TAX.codes
        assert TAX.codes[0] == "factual_error"
        assert TAX.target_of("outdated") == TARGET_ANSWER
        assert TAX.target_of("unwelcome_outcome") == TARGET_FACT
        assert TAX.target_of("other") == TARGET_OTHER
        assert TAX.get("outdated").label

    def test_unknown_code_is_not_an_error(self):
        assert TAX.target_of("removed_in_v0") == TARGET_UNKNOWN
        assert TAX.get("removed_in_v0") is None

    def test_invalid_taxonomies(self):
        with pytest.raises(ValueError):
            ReasonTaxonomy("f", "v1", ())
        with pytest.raises(ValueError):
            ReasonTaxonomy(" ", "v1", (Reason("a", "A", TARGET_ANSWER),))
        with pytest.raises(ValueError):
            ReasonTaxonomy("f", "", (Reason("a", "A", TARGET_ANSWER),))
        with pytest.raises(ValueError):
            ReasonTaxonomy("f", "v1", (Reason("a", "A", TARGET_ANSWER), Reason("a", "B", TARGET_FACT)))
        with pytest.raises(ValueError):
            ReasonTaxonomy("f", "v1", (Reason("a", "A", "weird"),))
        with pytest.raises(ValueError):
            ReasonTaxonomy("f", "v1", (Reason("", "A", TARGET_ANSWER),))

    def test_features_have_own_taxonomy(self):
        contracts = ReasonTaxonomy(
            "contract_search",
            "v1",
            (Reason("wrong_clause", "Не тот пункт договора", TARGET_ANSWER), Reason("other", "Другое", TARGET_OTHER)),
        )
        assert contracts.codes == ("wrong_clause", "other")
        assert "factual_error" not in contracts.codes


@pytest.mark.unit
class TestBuildEvent:
    def test_binds_trace_versions_and_context(self):
        clock, ids = Clock(5000.0), Ids("ev")
        e = make(
            clock=clock,
            ids=ids,
            reasons=("outdated", "bad_source"),
            comment="  тариф давно другой  ",
            doc_ids=["doc-7", "doc-9", "doc-7", " "],
            slices={"intent": "tariffs"},
        )
        assert e.event_id == "ev-1"
        assert e.trace_id == "tr-1"
        assert e.request_id == "req-1"
        assert e.created_at == 5000.0
        assert e.reasons == ("outdated", "bad_source")
        assert e.comment == "тариф давно другой"
        assert e.doc_ids == ("doc-7", "doc-9")
        assert e.system == SYSTEM
        assert e.system.prompt_version == "support-v7"
        assert e.feature == "support_chat"
        assert e.taxonomy_version == "v1"
        assert dict(e.slices) == {"intent": "tariffs"}
        assert e.dedup_key == ("tr-1", e.user_hash)

    def test_user_id_is_pseudonymized(self):
        e = make(user_id="client-4711", salt="s1")
        assert "4711" not in e.user_hash
        assert e.user_hash == pseudonymize("client-4711", "s1")
        assert pseudonymize("client-4711", "s1") != pseudonymize("client-4711", "s2")
        assert len(e.user_hash) == 16

    def test_rating_validation(self):
        with pytest.raises(FeedbackError):
            make(rating="meh")

    def test_feedback_error_is_value_error(self):
        assert issubclass(FeedbackError, ValueError)

    def test_down_requires_reason_from_taxonomy(self):
        with pytest.raises(FeedbackError):
            make(reasons=())
        with pytest.raises(FeedbackError):
            make(reasons=("no_such_reason",))
        with pytest.raises(FeedbackError):
            make(reasons=("factual_error", "outdated", "irrelevant", "incomplete"))

    def test_duplicate_reasons_collapse_before_limit(self):
        e = make(reasons=("outdated", "outdated", "irrelevant", "outdated", "incomplete"))
        assert e.reasons == ("outdated", "irrelevant", "incomplete")

    def test_up_has_no_reasons_and_no_correction(self):
        e = make(rating=RATING_UP)
        assert e.reasons == ()
        with pytest.raises(FeedbackError):
            build_event(
                TAX, trace_id="t", request_id="r", user_id="u", rating=RATING_UP, reasons=("outdated",),
                system=SYSTEM, clock=Clock(), new_id=Ids(),
            )
        with pytest.raises(FeedbackError):
            make(rating=RATING_UP, correction="правильно так")

    def test_missing_ids_rejected(self):
        with pytest.raises(FeedbackError):
            make(request_id=" ")
        with pytest.raises(FeedbackError):
            make(user_id="")

    def test_trace_id_required(self):
        # вне трассировки текущий trace_id неизвестен: отзыв без привязки не принимаем
        with pytest.raises(FeedbackError):
            make(trace_id=None)
        with pytest.raises(FeedbackError):
            make(trace_id="   ")

    def test_trace_id_from_resolver(self):
        e = make(trace_id=None, trace_resolver=lambda: "tr-from-context")
        assert e.trace_id == "tr-from-context"
        explicit = make(trace_id="tr-explicit", trace_resolver=lambda: "tr-from-context")
        assert explicit.trace_id == "tr-explicit"

    def test_redactor_runs_before_truncation(self):
        seen = []

        def redact(text):
            seen.append(text)
            return text.replace("+7 900 111-22-33", "[PHONE]")

        e = make(comment="позвоните +7 900 111-22-33 " + "а" * 5000, redactor=redact, correction=" верно: 5 дней ")
        assert "[PHONE]" in e.comment
        assert "900" not in e.comment
        assert len(e.comment) == MAX_TEXT_CHARS
        assert e.correction == "верно: 5 дней"
        assert len(seen) == 2
        assert seen[1] == "верно: 5 дней"

    def test_slices_are_copied(self):
        src = {"intent": "refund"}
        e = make(slices=src)
        src["intent"] = "changed"
        assert e.slices["intent"] == "refund"
        assert make().slices == {}

    def test_roundtrip(self):
        e = make(reasons=("incomplete", "unclear"), comment="длинно", correction="надо коротко", doc_ids=["d1"], slices={"intent": "x"})
        again = FeedbackEvent.from_dict(e.to_dict())
        assert again.to_dict() == e.to_dict()
        assert again.system.prompt_version == "support-v7"
        assert again.reasons == ("incomplete", "unclear")


@pytest.mark.unit
class TestFeedbackStore:
    def test_add_and_get(self):
        store = FeedbackStore()
        e = raw_event("1", trace_id="t1")
        assert store.add(e) == ADD_ADDED
        assert len(store) == 1
        assert store.get("1") is e
        assert store.get("nope") is None
        assert store.added == 1

    def test_retry_of_same_event_is_duplicate(self):
        store = FeedbackStore()
        e = raw_event("1")
        store.add(e)
        assert store.add(e) == ADD_DUPLICATE
        assert len(store) == 1
        assert store.duplicates == 1

    def test_user_changes_mind_replaces_older(self):
        store = FeedbackStore()
        old = FeedbackEvent("a", "t1", "r1", "u", RATING_UP, 10.0, system=SYSTEM)
        new = FeedbackEvent("b", "t1", "r1", "u", RATING_DOWN, 20.0, reasons=("outdated",), system=SYSTEM)
        assert store.add(old) == ADD_ADDED
        assert store.add(new) == ADD_REPLACED
        assert len(store) == 1
        assert store.get("a") is None
        assert store.get("b") is new
        assert store.replaced == 1

    def test_late_delivery_of_older_event_is_stale(self):
        store = FeedbackStore()
        new = FeedbackEvent("b", "t1", "r1", "u", RATING_DOWN, 20.0, reasons=("outdated",), system=SYSTEM)
        old = FeedbackEvent("a", "t1", "r1", "u", RATING_UP, 10.0, system=SYSTEM)
        same_time = FeedbackEvent("c", "t1", "r1", "u", RATING_UP, 20.0, system=SYSTEM)
        store.add(new)
        assert store.add(old) == ADD_STALE
        assert store.add(same_time) == ADD_STALE
        assert store.get("b") is new
        assert len(store) == 1
        assert store.stale == 2

    def test_different_users_on_same_trace_both_kept(self):
        store = FeedbackStore()
        store.add(FeedbackEvent("a", "t1", "r1", "u1", RATING_UP, 1.0, system=SYSTEM))
        store.add(FeedbackEvent("b", "t1", "r1", "u2", RATING_UP, 2.0, system=SYSTEM))
        assert [e.event_id for e in store.for_trace("t1")] == ["a", "b"]
        assert store.for_trace("zzz") == []

    def test_events_filters_and_order(self):
        store = FeedbackStore()
        store.add(raw_event("3", at=30.0))
        store.add(raw_event("1", at=10.0, rating=RATING_UP, reasons=()))
        store.add(raw_event("2", at=20.0))
        assert [e.event_id for e in store.events()] == ["1", "2", "3"]
        assert [e.event_id for e in store.events(rating=RATING_DOWN)] == ["2", "3"]
        assert [e.event_id for e in store.events(since=20.0)] == ["2", "3"]
        assert [e.event_id for e in store.events(until=20.0)] == ["1"]
        assert [e.event_id for e in store.events(since=10.0, until=30.0)] == ["1", "2"]

    def test_counters_start_at_zero(self):
        store = FeedbackStore()
        assert (store.added, store.replaced, store.duplicates, store.stale) == (0, 0, 0, 0)


# ------------------------------------------------------------------------------------------
# Задание 2: недовольство ответом и фактом, смещение, передача в routing
# ------------------------------------------------------------------------------------------


def negative(i, reasons, slices=None):
    return raw_event(str(i), reasons=reasons, slices=slices)


@pytest.mark.unit
class TestTargets:
    def test_classify_priority(self):
        assert classify_event(negative(1, ("outdated",)), TAX) == TARGET_ANSWER
        assert classify_event(negative(2, ("unwelcome_outcome",)), TAX) == TARGET_FACT
        assert classify_event(negative(3, ("unwelcome_outcome", "other")), TAX) == TARGET_FACT
        assert classify_event(negative(4, ("unwelcome_outcome", "outdated")), TAX) == TARGET_ANSWER
        assert classify_event(negative(5, ("other",)), TAX) == TARGET_OTHER
        assert classify_event(negative(6, ()), TAX) == TARGET_OTHER
        assert classify_event(negative(7, ("old_code",)), TAX) == TARGET_UNKNOWN
        assert classify_event(negative(8, ("old_code", "unwelcome_outcome")), TAX) == TARGET_UNKNOWN
        assert classify_event(negative(9, ("old_code", "outdated")), TAX) == TARGET_ANSWER

    def test_classify_rejects_positive(self):
        with pytest.raises(ValueError):
            classify_event(raw_event("p", rating=RATING_UP, reasons=()), TAX)

    def test_story_split_30_percent_fact(self):
        events = (
            [negative(i, ("factual_error",)) for i in range(50)]
            + [negative(100 + i, ("unwelcome_outcome",)) for i in range(30)]
            + [negative(200 + i, ("other",)) for i in range(15)]
            + [negative(300 + i, ("legacy",)) for i in range(5)]
            + [raw_event("up", rating=RATING_UP, reasons=())]
        )
        split = target_split(events, TAX)
        assert (split.answer, split.fact, split.other, split.unknown) == (50, 30, 15, 5)
        assert split.total == 100
        assert split.fact_share == pytest.approx(0.30)
        assert split.answer_share == pytest.approx(0.50)

    def test_empty_split(self):
        split = target_split([], TAX)
        assert split.total == 0
        assert split.fact_share == 0.0
        assert split.answer_share == 0.0

    def test_reason_breakdown_counts_every_reason(self):
        events = [
            negative(1, ("outdated", "bad_source")),
            negative(2, ("outdated",)),
            negative(3, ("irrelevant",)),
            raw_event("up", rating=RATING_UP, reasons=()),
        ]
        result = reason_breakdown(events)
        assert result == {"outdated": 2, "bad_source": 1, "irrelevant": 1}
        assert list(result) == ["outdated", "bad_source", "irrelevant"]

    def test_quality_negatives_drop_fact_and_other(self):
        events = [
            negative(1, ("outdated",)),
            negative(2, ("unwelcome_outcome",)),
            negative(3, ("other",)),
            negative(4, ("legacy",)),
            raw_event("up", rating=RATING_UP, reasons=()),
        ]
        kept = quality_negatives(events, TAX)
        assert [e.event_id for e in kept] == ["1", "4"]


def feedback_for(traffic_slices):
    """traffic_slices: {срез: (число отзывов, из них отрицательных)}"""
    events = []
    n = 0
    for name, (count, down) in traffic_slices.items():
        for i in range(count):
            n += 1
            if i < down:
                events.append(raw_event(str(n), slices={"intent": name}))
            else:
                events.append(raw_event(str(n), rating=RATING_UP, reasons=(), slices={"intent": name}))
    return events


@pytest.mark.unit
class TestSelectionBias:
    TRAFFIC = {"status": 700, "refund": 200, "contract": 100}

    def test_shares_and_ratio(self):
        events = feedback_for({"status": (10, 2), "refund": (20, 15), "contract": (10, 8)})
        rows = {r.slice: r for r in slice_bias(events, self.TRAFFIC, "intent")}
        assert list(rows) == ["contract", "refund", "status"]
        assert rows["status"].traffic_share == pytest.approx(0.7)
        assert rows["status"].feedback_share == pytest.approx(0.25)
        assert rows["status"].ratio == pytest.approx(0.25 / 0.7)
        assert rows["refund"].ratio == pytest.approx(0.5 / 0.2)
        assert rows["contract"].ratio == pytest.approx(0.25 / 0.1)
        assert rows["refund"].feedback_rate == pytest.approx(20 / 200)
        assert rows["refund"].down_rate == pytest.approx(0.75)
        assert rows["status"].feedback == 10 and rows["status"].traffic == 700

    def test_slice_missing_in_events_and_in_traffic(self):
        events = feedback_for({"status": (4, 0)}) + [raw_event("x", slices={"intent": "new"}), raw_event("y")]
        rows = {r.slice: r for r in slice_bias(events, {"status": 90, "refund": 10}, "intent")}
        assert rows["refund"].feedback == 0
        assert rows["refund"].ratio == 0.0
        assert rows["refund"].down_rate == 0.0
        assert rows["new"].traffic == 0
        assert math.isinf(rows["new"].ratio)
        assert rows["unknown"].feedback == 1
        assert math.isinf(rows["unknown"].ratio)
        assert rows["unknown"].feedback_rate == 0.0

    def test_no_events(self):
        rows = slice_bias([], {"a": 10}, "intent")
        assert rows[0].feedback_share == 0.0

    def test_invalid_traffic(self):
        with pytest.raises(ValueError):
            slice_bias([], {"a": 0}, "intent")
        with pytest.raises(ValueError):
            slice_bias([], {"a": 10, "b": -1}, "intent")

    def test_skewed_slices(self):
        events = feedback_for({"status": (10, 2), "refund": (20, 15), "contract": (10, 8)})
        rows = slice_bias(events, self.TRAFFIC, "intent")
        assert skewed_slices(rows) == {"contract": "over", "refund": "over", "status": "under"}
        assert skewed_slices(rows, over=3.0) == {"status": "under"}
        with pytest.raises(ValueError):
            skewed_slices(rows, over=1.0)
        with pytest.raises(ValueError):
            skewed_slices(rows, under=1.0)

    def test_slice_without_traffic_is_over_and_silent_slice_is_under(self):
        rows = slice_bias([raw_event("x", slices={"intent": "new"})], {"a": 10}, "intent")
        assert skewed_slices(rows) == {"a": "under", "new": "over"}

    def test_reweighting_changes_estimate(self):
        events = feedback_for({"status": (10, 1), "refund": (20, 15), "contract": (10, 8)})
        result = reweighted_down_rate(events, self.TRAFFIC, "intent", min_feedback_per_slice=5)
        assert result.raw_down_rate == pytest.approx(24 / 40)
        expected = 0.7 * 0.1 + 0.2 * 0.75 + 0.1 * 0.8
        assert result.adjusted_down_rate == pytest.approx(expected)
        assert result.covered_share == pytest.approx(1.0)
        assert result.uncovered == ()
        assert result.adjusted_down_rate < result.raw_down_rate

    def test_thin_slices_are_not_extrapolated(self):
        events = feedback_for({"status": (10, 1), "refund": (3, 3)})
        result = reweighted_down_rate(events, self.TRAFFIC, "intent", min_feedback_per_slice=5)
        assert result.adjusted_down_rate == pytest.approx(0.1)
        assert result.covered_share == pytest.approx(0.7)
        assert result.uncovered == ("contract", "refund")

    def test_nothing_covered(self):
        result = reweighted_down_rate(feedback_for({"status": (2, 2)}), self.TRAFFIC, "intent")
        assert result.adjusted_down_rate is None
        assert result.covered_share == 0.0
        assert result.raw_down_rate == 1.0
        empty = reweighted_down_rate([], self.TRAFFIC, "intent")
        assert empty.raw_down_rate == 0.0


class FakeSink:
    def __init__(self, accept=True, fail=0):
        self.calls = []
        self.accept = accept
        self.fail = fail

    def on_signal(self, request_id, signal):
        if self.fail:
            self.fail -= 1
            raise RuntimeError("ledger down")
        self.calls.append((request_id, signal))
        return self.accept


@pytest.mark.unit
class TestRoutingBridge:
    def test_routing_signal_mapping(self):
        assert routing_signal(raw_event("1", rating=RATING_UP, reasons=()), TAX) == SIGNAL_THUMBS_UP
        assert routing_signal(negative(2, ("outdated",)), TAX) == SIGNAL_THUMBS_DOWN
        assert routing_signal(negative(3, ("unwelcome_outcome",)), TAX) is None
        assert routing_signal(negative(4, ("other",)), TAX) == SIGNAL_THUMBS_DOWN
        assert routing_signal(negative(5, ("legacy",)), TAX) == SIGNAL_THUMBS_DOWN

    def test_forward_sends_request_id_and_signal(self):
        sink = FakeSink()
        bridge = RoutingBridge(sink, TAX)
        assert bridge.forward(negative(1, ("irrelevant",))) == FWD_SENT
        assert bridge.forward(raw_event("2", rating=RATING_UP, reasons=())) == FWD_SENT
        assert sink.calls == [("req-1", SIGNAL_THUMBS_DOWN), ("req-2", SIGNAL_THUMBS_UP)]
        assert bridge.counts[FWD_SENT] == 2

    def test_fact_complaint_is_not_forwarded(self):
        sink = FakeSink()
        bridge = RoutingBridge(sink, TAX)
        assert bridge.forward(negative(1, ("unwelcome_outcome",))) == FWD_SKIPPED_FACT
        assert sink.calls == []
        assert bridge.counts[FWD_SKIPPED_FACT] == 1

    def test_second_forward_of_same_event_is_noop(self):
        sink = FakeSink()
        bridge = RoutingBridge(sink, TAX)
        e = negative(1, ("outdated",))
        bridge.forward(e)
        assert bridge.forward(e) == FWD_ALREADY
        assert len(sink.calls) == 1
        skipped = negative(2, ("unwelcome_outcome",))
        bridge.forward(skipped)
        assert bridge.forward(skipped) == FWD_ALREADY
        assert bridge.counts[FWD_ALREADY] == 2

    def test_rejected_by_ledger_is_final(self):
        sink = FakeSink(accept=False)
        bridge = RoutingBridge(sink, TAX)
        e = negative(1, ("outdated",))
        assert bridge.forward(e) == FWD_REJECTED
        assert bridge.forward(e) == FWD_ALREADY
        assert len(sink.calls) == 1

    def test_sink_failure_does_not_raise_and_allows_retry(self):
        sink = FakeSink(fail=1)
        bridge = RoutingBridge(sink, TAX)
        e = negative(1, ("outdated",))
        assert bridge.forward(e) == FWD_ERROR
        assert bridge.counts[FWD_ERROR] == 1
        assert bridge.forward(e) == FWD_SENT
        assert sink.calls == [("req-1", SIGNAL_THUMBS_DOWN)]

    def test_counts_have_all_keys(self):
        bridge = RoutingBridge(FakeSink(), TAX)
        assert set(bridge.counts) == {FWD_SENT, FWD_SKIPPED_FACT, FWD_REJECTED, FWD_ALREADY, FWD_ERROR}
        assert all(v == 0 for v in bridge.counts.values())


@pytest.mark.unit
class TestEndToEnd:
    def test_form_to_store_to_routing(self):
        clock, ids = Clock(), Ids()
        store = FeedbackStore()
        bridge = RoutingBridge(FakeSink(), TAX)
        first = make(rating=RATING_UP, clock=clock, ids=ids)
        clock.advance(30)
        second = make(reasons=("unwelcome_outcome",), clock=clock, ids=ids, comment="кредит не одобрен")
        assert store.add(first) == ADD_ADDED
        assert store.add(second) == ADD_REPLACED
        assert bridge.forward(second) == FWD_SKIPPED_FACT
        assert target_split(store.events(), TAX).fact == 1
        assert quality_negatives(store.events(), TAX) == []


@pytest.mark.integration
class TestWithRealRoutingLedger:
    def test_collector_accepts_bridge_signals(self):
        pytest.skip("Нужны выполненные задания курса 5 (FeedbackLedger, FeedbackCollector) — запустите вручную")
