import math

import numpy as np
import pytest

from app.evaluation.cases import CaseResult, EvalCase, EvalRun, MetricScore, SystemVersion
from app.evaluation.datasets import EvalDataset
from app.evaluation.online_eval import OnlineResult, ProblemFinding
from app.evaluation.regression import RegressionConfig
from app.evaluation.release_gate import (
    DECISION_APPROVED,
    DECISION_PENDING,
    DECISION_REJECTED,
    GateConfig,
    GateDecision,
    InMemoryApprovals,
    ReleaseGate,
)
from app.flywheel.drift import TASK_ADD_CASES, TASK_REVIEW_REFERENCE, DriftTask
from app.flywheel.feedback import RATING_DOWN, RATING_UP, FeedbackEvent
from app.flywheel.implicit_signals import (
    LABEL_RESOLVED,
    LABEL_UNCERTAIN,
    LABEL_UNRESOLVED,
    SIG_ESCALATION,
    ImplicitSignal,
    SessionOutcome,
)
from app.flywheel.loop import (
    DEFAULT_COSTS,
    STATUS_APPROVED,
    STATUS_CANDIDATE,
    STATUS_CLOSED,
    STATUS_DISMISSED,
    STATUS_INEFFECTIVE,
    STATUS_OPEN,
    STATUS_REJECTED,
    STATUS_RELEASED,
    Backlog,
    ChangeProposal,
    CostTable,
    FlywheelLoop,
    LoopConfig,
    Owners,
    Problem,
    ProblemCluster,
    RankedCluster,
    collect_problems,
    cluster_problems,
    count_occurrences,
    fix_check,
    flywheel_metrics,
    percentile,
    prioritize,
    problems_from_drift,
    problems_from_feedback,
    problems_from_findings,
    problems_from_outcomes,
    rate_change,
)

DAY = 86400.0


# --- Помощники --------------------------------------------------------------------------------------------------

def event(eid, trace, *, rating=RATING_DOWN, at=100.0, slices=None, reasons=()):
    return FeedbackEvent(event_id=eid, trace_id=trace, request_id="r-" + eid, user_hash="u-" + eid, rating=rating,
                         created_at=at, reasons=tuple(reasons), slices=slices or {})


def outcome(sid, traces, *, label=LABEL_UNRESOLVED, signal_at=(200.0,)):
    signals = tuple(ImplicitSignal(SIG_ESCALATION, at, trace_id=traces[0]) for at in signal_at)
    return SessionOutcome(sid, tuple(traces), signals, (), 0.1, label)


def finding(trace, *, at=300.0, slices=None, failed=("faithfulness",), negative=False, query="q"):
    result = OnlineResult(trace_id=trace, observed_at=at, evaluated_at=at + 1, slices=slices or {}, scores=(),
                          query=query, answer="a")
    return ProblemFinding(result, tuple(failed), negative)


def problem(pid, topic="refund", *, source="feedback", risk="medium", at=100.0, traces=(), weight=1.0, text=""):
    return Problem(pid, source, topic, risk, at, tuple(traces), weight, text)


class DictEmbedder:
    def __init__(self, table):
        self.table = table
        self.calls = 0

    def embed(self, texts):
        self.calls += 1
        return np.array([self.table[t] for t in texts], dtype=float)


# --- Упражнение 1: сигналы -> проблемы -> кластеры -> приоритет ---------------------------------------------------

@pytest.mark.unit
class TestProblemsFromFeedback:
    def test_only_negative_in_input_order(self):
        events = [event("e1", "t1", slices={"intent": "refund", "risk": "high"}, reasons=("wrong_answer", "rude")),
                  event("e2", "t2", rating=RATING_UP),
                  event("e3", "t3", at=50.0, slices={"intent": "kassa"})]
        problems = problems_from_feedback(events, queries={"t1": "Как вернуть товар?"})
        assert [p.problem_id for p in problems] == ["feedback:e1", "feedback:e3"]
        first = problems[0]
        assert (first.source, first.topic, first.risk, first.observed_at) == ("feedback", "refund", "high", 100.0)
        assert first.trace_ids == ("t1",) and first.text == "Как вернуть товар?"
        assert first.detail == "wrong_answer,rude" and first.weight == 1.0

    def test_missing_and_dirty_slices(self):
        events = [event("e1", "t1", slices={"intent": "  Refund ", "risk": "extreme"}), event("e2", "t2")]
        a, b = problems_from_feedback(events, default_risk="low")
        assert (a.topic, a.risk) == ("refund", "low")
        assert (b.topic, b.risk, b.text) == ("unknown", "low", "")

    def test_custom_topic_key_and_empty_trace(self):
        e = event("e1", "", slices={"product": "kassa", "intent": "refund"})
        (p,) = problems_from_feedback([e], topic_key="product")
        assert p.topic == "kassa" and p.trace_ids == ()


@pytest.mark.unit
class TestProblemsFromOutcomes:
    def test_only_unresolved(self):
        outs = [outcome("s1", ["t1"]), outcome("s2", ["t2"], label=LABEL_RESOLVED),
                outcome("s3", ["t3"], label=LABEL_UNCERTAIN)]
        problems = problems_from_outcomes(outs)
        assert [p.problem_id for p in problems] == ["implicit:s1"]
        assert problems[0].source == "implicit" and problems[0].trace_ids == ("t1",)

    def test_slices_lookup_session_then_traces(self):
        slices = {"s1": {"intent": "refund", "risk": "high"}, "t5": {"intent": "kassa"}, "t6": {"intent": "late"}}
        outs = [outcome("s1", ["t9"]), outcome("s2", ["t4", "t5", "t6"]), outcome("s3", ["t7"])]
        a, b, c = problems_from_outcomes(outs, slices_by_id=slices)
        assert (a.topic, a.risk) == ("refund", "high")
        assert (b.topic, b.risk) == ("kassa", "medium")
        assert (c.topic, c.risk) == ("unknown", "medium")

    def test_observed_at_is_latest_signal_and_text(self):
        o = outcome("s1", ["t1", "t2"], signal_at=(210.0, 250.0, 230.0))
        (p,) = problems_from_outcomes([o], queries={"t2": "где мой заказ"})
        assert p.observed_at == 250.0 and p.text == "где мой заказ"
        (empty,) = problems_from_outcomes([outcome("s2", ["t3"], signal_at=())])
        assert empty.observed_at == 0.0


@pytest.mark.unit
class TestProblemsFromFindings:
    def test_fields(self):
        f = finding("t1", at=300.0, slices={"intent": "contract", "risk": "high"}, failed=("faithfulness", "tone"),
                    negative=True, query="расторгнуть договор")
        (p,) = problems_from_findings([f])
        assert p.problem_id == "online:t1" and p.source == "online"
        assert (p.topic, p.risk, p.observed_at) == ("contract", "high", 300.0)
        assert p.trace_ids == ("t1",) and p.text == "расторгнуть договор"
        assert p.detail == "faithfulness,tone,user_negative"

    def test_no_negative_flag(self):
        (p,) = problems_from_findings([finding("t1", failed=("tone",))])
        assert p.detail == "tone" and p.topic == "unknown"


@pytest.mark.unit
class TestProblemsFromDrift:
    def tasks(self):
        return [
            DriftTask("drift-cell-kassa-medium", TASK_ADD_CASES, "cell:kassa/medium", 0.2, 30, ("Подключить Кассу",), "нет кейсов"),
            DriftTask("drift-cluster-5", TASK_ADD_CASES, "cluster:5", 0.2, 20, ("Касса Лайт вариант 12", "x"), "кластер"),
            DriftTask("drift-reference-inc-77", TASK_REVIEW_REFERENCE, "case:inc-77", 0.0, 1, (), "устарел"),
            DriftTask("drift-cell-zero", TASK_ADD_CASES, "cell:faq/low", 0.0, 5, (), "нулевая доля"),
        ]

    def test_weights_and_parsing(self):
        problems = problems_from_drift(self.tasks(), traffic_requests=5000, error_rate=0.1,
                                       cluster_topics={"cluster:5": "Kassa"}, observed_at=777.0)
        assert [p.problem_id for p in problems] == ["drift:drift-cell-kassa-medium", "drift:drift-cluster-5"]
        cell, cluster = problems
        assert (cell.topic, cell.risk, cell.source) == ("kassa", "medium", "drift")
        assert math.isclose(cell.weight, 100.0)           # 0.2 * 5000 * 0.1
        assert cell.trace_ids == () and cell.observed_at == 777.0 and cell.text == "Подключить Кассу"
        assert (cluster.topic, cluster.text) == ("kassa", "Касса Лайт вариант 12")

    def test_unmapped_cluster_keeps_target(self):
        (cell, cluster) = problems_from_drift(self.tasks(), traffic_requests=1000)
        assert cluster.topic == "cluster:5" and cluster.risk == "medium"

    def test_validation(self):
        with pytest.raises(ValueError):
            problems_from_drift([], traffic_requests=-1)
        with pytest.raises(ValueError):
            problems_from_drift([], traffic_requests=10, error_rate=0.0)
        with pytest.raises(ValueError):
            problems_from_drift([], traffic_requests=10, error_rate=1.5)


@pytest.mark.unit
class TestCollect:
    def kwargs(self):
        return dict(
            events=[event("e1", "t1", at=120.0, slices={"intent": "refund"}), event("e2", "t2", at=110.0)],
            outcomes=[outcome("s1", ["t1"], signal_at=(115.0,))],
            findings=[finding("t3", at=105.0)],
            tasks=[DriftTask("drift-cluster-1", TASK_ADD_CASES, "cluster:1", 0.1, 5)],
            traffic_requests=1000, observed_at=500.0,
        )

    def test_merge_order_and_ids(self):
        problems = collect_problems(**self.kwargs())
        assert [p.problem_id for p in problems] == ["online:t3", "feedback:e2", "implicit:s1", "feedback:e1", "drift:drift-cluster-1"]

    def test_duplicates_removed_and_idempotent(self):
        kw = self.kwargs()
        once = collect_problems(**kw)
        kw["events"] = kw["events"] + kw["events"]
        kw["outcomes"] = kw["outcomes"] * 2
        assert collect_problems(**kw) == once

    def test_empty(self):
        assert collect_problems() == []


@pytest.mark.unit
class TestCountOccurrences:
    def test_same_trace_across_sources_is_one(self):
        ps = [problem("feedback:1", traces=["t1"]), problem("online:t1", source="online", traces=["t1"]),
              problem("implicit:s1", source="implicit", traces=["t1", "t2"])]
        assert count_occurrences(ps) == 1.0

    def test_chain_links_and_separate(self):
        ps = [problem("a", traces=["t1", "t2"]), problem("b", traces=["t2", "t3"]), problem("c", traces=["t3"]),
              problem("d", traces=["t9"])]
        assert count_occurrences(ps) == 2.0

    def test_traceless_add_weight_and_drift_ignored(self):
        ps = [problem("a", traces=["t1"]), problem("b", weight=2.5), problem("c"),
              problem("drift:x", source="drift", weight=100.0)]
        assert count_occurrences(ps) == 1.0 + 2.5 + 1.0

    def test_empty(self):
        assert count_occurrences([]) == 0.0


@pytest.mark.unit
class TestClusterProblems:
    def test_group_by_topic(self):
        ps = [problem("a", "refund", at=100.0, traces=["t1"], text="вернуть товар", risk="high"),
              problem("b", "refund", at=90.0, traces=["t2"], text="как вернуть деньги", risk="medium"),
              problem("c", "kassa", at=95.0, traces=["t3"]),
              problem("a", "refund", at=100.0, traces=["t1"], text="вернуть товар", risk="high")]
        clusters = cluster_problems(ps)
        assert [c.cluster_id for c in clusters] == ["prob-kassa", "prob-refund"]
        refund = clusters[1]
        assert refund.frequency == 2.0 and refund.risk == "high" and refund.topics == ("refund",)
        assert refund.first_seen == 90.0 and refund.last_seen == 100.0
        assert refund.trace_ids == ("t1", "t2") and refund.sources == ("feedback",)
        assert refund.examples == ("как вернуть деньги", "вернуть товар")     # по времени, без пустых
        assert [p.problem_id for p in refund.problems] == ["b", "a"]

    def test_cross_source_trace_not_double_counted(self):
        ps = [problem("feedback:1", traces=["t1"]), problem("implicit:s1", source="implicit", traces=["t1", "t2"]),
              problem("online:t3", source="online", traces=["t3"])]
        (c,) = cluster_problems(ps)
        assert c.frequency == 2.0 and c.sources == ("feedback", "implicit", "online")

    def test_drift_exposure_is_max_not_sum(self):
        drift = [problem("drift:cell", "kassa", source="drift", weight=100.0, text="Касса"),
                 problem("drift:cluster", "kassa", source="drift", weight=80.0)]
        (only_drift,) = cluster_problems(drift)
        assert only_drift.frequency == 100.0
        observed = [problem(f"feedback:{i}", "kassa", traces=[f"t{i}"]) for i in range(30)]
        (mixed,) = cluster_problems(observed + drift)
        assert mixed.frequency == 100.0 and mixed.sources == ("drift", "feedback")
        observed = [problem(f"feedback:{i}", "kassa", traces=[f"t{i}"]) for i in range(150)]
        (big,) = cluster_problems(observed + drift)
        assert big.frequency == 150.0

    def test_examples_limited_to_three(self):
        ps = [problem(f"p{i}", at=float(i), traces=[f"t{i}"], text=f"вопрос {i}") for i in range(6)]
        (c,) = cluster_problems(ps)
        assert c.examples == ("вопрос 0", "вопрос 1", "вопрос 2")

    def test_embedder_merges_synonyms(self):
        table = {"вернуть товар": [1.0, 0.0], "возврат денег": [0.98, 0.2], "где курьер": [0.0, 1.0]}
        ps = [problem("a", "refund", traces=["t1"], text="вернуть товар"),
              problem("b", "refund", traces=["t2"], text="вернуть товар"),
              problem("c", "returns", traces=["t3"], text="возврат денег"),
              problem("d", "delivery", traces=["t4"], text="где курьер"),
              problem("e", "notext", traces=["t5"])]
        assert len(cluster_problems(ps)) == 4
        embedder = DictEmbedder(table)
        clusters = cluster_problems(ps, embedder=embedder, merge_threshold=0.95)
        assert [c.cluster_id for c in clusters] == ["prob-delivery", "prob-notext", "prob-refund"]
        refund = clusters[2]
        assert refund.topics == ("refund", "returns") and refund.frequency == 3.0 and refund.topic == "refund"
        assert embedder.calls == 3                      # тема без текстов не отправляется в эмбеддер

    def test_embedder_threshold_keeps_distinct_and_transitive(self):
        table = {"a": [1.0, 0.0], "b": [0.9, 0.44], "c": [0.6, 0.8]}
        ps = [problem("1", "ta", traces=["t1"], text="a"), problem("2", "tb", traces=["t2"], text="b"),
              problem("3", "tc", traces=["t3"], text="c")]
        assert len(cluster_problems(ps, embedder=DictEmbedder(table), merge_threshold=0.99)) == 3
        # a~b = 0.9, b~c = 0.9, a~c = 0.6: при пороге 0.89 a-b и b-c объединяются, транзитивно — все три
        clusters = cluster_problems(ps, embedder=DictEmbedder(table), merge_threshold=0.89)
        assert len(clusters) == 1 and clusters[0].topics == ("ta", "tb", "tc")

    def test_merged_name_is_biggest_topic(self):
        table = {"x": [1.0, 0.0]}
        ps = [problem("1", "zeta", traces=["t1"], text="x"), problem("2", "zeta", traces=["t2"], text="x"),
              problem("3", "alpha", traces=["t3"], text="x")]
        (c,) = cluster_problems(ps, embedder=DictEmbedder(table), merge_threshold=0.9)
        assert c.topic == "zeta" and c.cluster_id == "prob-zeta"

    def test_bad_threshold_and_empty(self):
        assert cluster_problems([]) == []
        with pytest.raises(ValueError):
            cluster_problems([], merge_threshold=0.0)
        with pytest.raises(ValueError):
            cluster_problems([], merge_threshold=1.5)


@pytest.mark.unit
class TestCostsAndPriority:
    def test_cost_precedence(self):
        table = CostTable({"low": 50.0, "high": 2000.0}, {"contract": 5000.0}, default=100.0)
        assert table.cost_for("contract", "low") == 5000.0
        assert table.cost_for("faq", "high") == 2000.0
        assert table.cost_for("faq", "medium") == 100.0

    def test_negative_cost_rejected(self):
        with pytest.raises(ValueError):
            CostTable({"low": -1.0})

    def cluster(self, topic, freq, risk):
        return ProblemCluster(f"prob-{topic}", topic, (topic,), risk, (), freq, ("feedback",), (), 0.0, 1.0, ())

    def test_frequency_times_cost_ranking(self):
        clusters = [self.cluster("delivery", 150.0, "low"), self.cluster("kassa", 40.0, "medium"),
                    self.cluster("refund", 12.0, "high")]
        ranked = prioritize(clusters, DEFAULT_COSTS)
        assert [r.item_id for r in ranked] == ["prob-refund", "prob-kassa", "prob-delivery"]
        assert [r.priority for r in ranked] == [24000.0, 12000.0, 7500.0]
        assert ranked[0].cost_per_error == 2000.0
        by_frequency = sorted(clusters, key=lambda c: -c.frequency)
        assert by_frequency[0].topic == "delivery"          # по одной частоте порядок был бы другим

    def test_min_frequency_and_escalation(self):
        clusters = [self.cluster("rare_low", 1.0, "low"), self.cluster("rare_high", 1.0, "high"),
                    self.cluster("ok", 2.0, "low")]
        ids = [r.item_id for r in prioritize(clusters, DEFAULT_COSTS, min_frequency=2.0)]
        assert ids == ["prob-rare_high", "prob-ok"]
        ids = [r.item_id for r in prioritize(clusters, DEFAULT_COSTS, min_frequency=2.0, escalate_risks=())]
        assert ids == ["prob-ok"]

    def test_tie_by_id_and_validation(self):
        clusters = [self.cluster("b", 10.0, "low"), self.cluster("a", 10.0, "low")]
        assert [r.item_id for r in prioritize(clusters, DEFAULT_COSTS)] == ["prob-a", "prob-b"]
        with pytest.raises(ValueError):
            prioritize(clusters, DEFAULT_COSTS, min_frequency=-1.0)


# --- Упражнение 2: бэклог, кандидат, эффект, метрики ---------------------------------------------------------------

OWNERS = Owners({"triage": "support-lead", "fix": "ml-team", "gate": "qa-lead", "release": "sre", "measure": "analyst"},
                {"retrieval": "search-team"})


def cluster_of(topic, *, first=100.0, freq=10.0, risk="medium", problems=()):
    return ProblemCluster(f"prob-{topic}", topic, (topic,), risk, tuple(problems), freq, ("feedback",), (), first,
                          first + 1, ())


def ranked_of(topic, priority=3000.0, **kw):
    return RankedCluster(cluster_of(topic, **kw), 300.0, priority)


@pytest.mark.unit
class TestOwners:
    def test_owner_for(self):
        assert OWNERS.owner_for("triage") == "support-lead"
        assert OWNERS.owner_for("fix") == "ml-team"
        assert OWNERS.owner_for("fix", "retrieval") == "search-team"
        assert OWNERS.owner_for("gate", "retrieval") == "qa-lead"
        assert Owners({}).owner_for("gate") == ""


@pytest.mark.unit
class TestBacklogSync:
    def test_create_update_and_dismissed(self):
        b = Backlog()
        report = b.sync([ranked_of("kassa", 5000.0, first=50.0, freq=10.0), ranked_of("refund", 900.0)],
                        now=1000.0, owners=OWNERS)
        assert report.created == ("prob-kassa", "prob-refund") and report.updated == () and report.reopened == ()
        item = b.get("prob-kassa")
        assert (item.status, item.owner, item.signal_at, item.updated_at) == (STATUS_OPEN, "support-lead", 50.0, 1000.0)
        assert item.priority == 5000.0 and item.topics == ("kassa",)
        report = b.sync([ranked_of("kassa", 8000.0, freq=14.0, risk="high")], now=2000.0, owners=OWNERS)
        assert report.created == () and report.updated == ("prob-kassa",)
        item = b.get("prob-kassa")
        assert (item.priority, item.frequency, item.risk, item.updated_at, item.signal_at) == (8000.0, 14.0, "high", 1000.0, 50.0)
        b.transition("prob-refund", STATUS_DISMISSED, now=2100.0, owners=OWNERS, note="дубль")
        report = b.sync([ranked_of("refund", 99999.0)], now=3000.0, owners=OWNERS)
        assert report == type(report)((), (), ()) and b.get("prob-refund").priority == 900.0

    def closed_item(self):
        b = Backlog()
        b.sync([ranked_of("kassa", first=50.0)], now=100.0, owners=OWNERS)
        b.transition("prob-kassa", STATUS_CANDIDATE, now=200.0, owners=OWNERS, kind="prompt")
        b.transition("prob-kassa", STATUS_APPROVED, now=300.0, owners=OWNERS)
        b.transition("prob-kassa", STATUS_RELEASED, now=400.0, owners=OWNERS, released_at=400.0)
        b.transition("prob-kassa", STATUS_CLOSED, now=900.0, owners=OWNERS, closed_at=900.0)
        return b

    def test_closed_returns_only_with_enough_new_signals(self):
        b = self.closed_item()
        few = [problem(f"f{i}", "kassa", at=1000.0 + i, traces=[f"t{i}"]) for i in range(2)]
        old = [problem("old", "kassa", at=800.0, traces=["to"])]
        report = b.sync([ranked_of("kassa", problems=old + few)], now=2000.0, owners=OWNERS)
        assert report.reopened == () and b.get("prob-kassa").status == STATUS_CLOSED
        more = few + [problem("f9", "kassa", at=1500.0, traces=["t9"])]
        report = b.sync([ranked_of("kassa", 7000.0, problems=old + more)], now=2000.0, owners=OWNERS)
        assert report.reopened == ("prob-kassa",)
        item = b.get("prob-kassa")
        assert item.status == STATUS_OPEN and item.returns == 1 and item.signal_at == 1000.0
        assert item.owner == "support-lead" and item.priority == 7000.0
        assert (item.released_at, item.closed_at, item.kind, item.candidate_id) == (None, None, "", "")
        assert [(e.signal_at, e.released_at, e.closed_at) for e in item.past] == [(50.0, 400.0, 900.0)]

    def test_same_trace_does_not_count_twice_for_return(self):
        b = self.closed_item()
        dup = [problem("a", "kassa", at=1000.0, traces=["t1"]), problem("b", "kassa", at=1001.0, traces=["t1"]),
               problem("c", "kassa", at=1002.0, traces=["t1", "t2"])]
        report = b.sync([ranked_of("kassa", problems=dup)], now=2000.0, owners=OWNERS)
        assert report.reopened == ()


@pytest.mark.unit
class TestBacklogOperations:
    def filled(self):
        b = Backlog()
        b.sync([ranked_of("a", 100.0), ranked_of("b", 500.0), ranked_of("c", 500.0)], now=0.0, owners=OWNERS)
        return b

    def test_transition_rules_and_owner(self):
        b = self.filled()
        item = b.transition("prob-a", STATUS_CANDIDATE, now=10.0, owners=OWNERS, kind="retrieval", candidate_id="c1")
        assert (item.status, item.owner, item.updated_at, item.kind) == (STATUS_CANDIDATE, "qa-lead", 10.0, "retrieval")
        item = b.transition("prob-a", STATUS_REJECTED, now=20.0, owners=OWNERS)
        assert item.owner == "search-team" and item.stage == "fix"
        with pytest.raises(ValueError):
            b.transition("prob-a", STATUS_RELEASED, now=30.0, owners=OWNERS)
        with pytest.raises(ValueError):
            b.transition("prob-b", STATUS_CLOSED, now=30.0, owners=OWNERS)
        with pytest.raises(KeyError):
            b.transition("prob-zzz", STATUS_CANDIDATE, now=30.0, owners=OWNERS)
        b.transition("prob-b", STATUS_DISMISSED, now=30.0, owners=OWNERS, note="x")
        assert b.get("prob-b").owner == ""
        with pytest.raises(ValueError):
            b.transition("prob-b", STATUS_OPEN, now=40.0, owners=OWNERS)

    def test_next_items(self):
        b = self.filled()
        assert [i.item_id for i in b.next_items(2)] == ["prob-b", "prob-c"]
        b.transition("prob-b", STATUS_CANDIDATE, now=1.0, owners=OWNERS)
        assert [i.item_id for i in b.next_items(5)] == ["prob-c", "prob-a"]
        assert b.next_items(0) == []
        with pytest.raises(ValueError):
            b.next_items(-1)

    def test_unowned_and_stuck(self):
        b = Backlog()
        weak = Owners({"triage": "lead"})
        b.sync([ranked_of("a"), ranked_of("b")], now=0.0, owners=weak)
        b.transition("prob-a", STATUS_CANDIDATE, now=1.0, owners=weak)
        assert [i.item_id for i in b.unowned()] == ["prob-a"]
        sla = {"triage": 100.0, "gate": 100.0}
        assert b.stuck(100.0, sla) == []
        assert [i.item_id for i in b.stuck(101.0, sla)] == ["prob-b"]
        assert [i.item_id for i in b.stuck(102.0, sla)] == ["prob-a", "prob-b"]
        assert [i.item_id for i in b.stuck(102.0, {"triage": 100.0})] == ["prob-b"]
        b.transition("prob-a", STATUS_DISMISSED, now=3.0, owners=weak)
        assert b.unowned() == []

    def test_serialization_roundtrip(self):
        b = TestBacklogSync().closed_item()
        b.sync([ranked_of("x", 10.0)], now=5.0, owners=OWNERS)
        raw = b.to_dict()
        restored = Backlog.from_dict(raw)
        assert restored.to_dict() == raw
        assert restored.get("prob-kassa").status == STATUS_CLOSED
        import json
        assert Backlog.from_dict(json.loads(json.dumps(raw))).to_dict() == raw
        with pytest.raises(ValueError):
            Backlog.from_dict({"schema_version": 99, "items": []})


def run(system, dataset, failed):
    results = tuple(
        CaseResult(c.case_id, "o", (MetricScore("quality", 0.0 if c.case_id in failed else 1.0, passed=c.case_id not in failed),))
        for c in dataset.cases
    )
    return EvalRun(f"run-{system.fingerprint()}-{dataset.version}", system, dataset.version, results)


@pytest.mark.unit
class TestFixCheck:
    def test_counts(self):
        ds = EvalDataset("d", tuple(EvalCase(f"c{i}", f"q{i}") for i in range(4)))
        base = run(SystemVersion("p@1", "m-2025-01-01"), ds, {"c0", "c1", "c2"})
        cand = run(SystemVersion("p@2", "m-2025-01-01"), ds, {"c2"})
        fc = fix_check(base, cand, ["c0", "c1", "c2", "c3"])
        assert (fc.n_cases, fc.baseline_failed, fc.fixed, fc.reproduced) == (4, 3, 2, True)
        assert math.isclose(fc.fix_rate, 2 / 3)

    def test_not_reproduced_and_missing(self):
        ds = EvalDataset("d", (EvalCase("c0", "q0"),))
        ok = run(SystemVersion("p@1", "m-2025-01-01"), ds, set())
        fc = fix_check(ok, ok, ["c0"])
        assert (fc.baseline_failed, fc.fix_rate, fc.reproduced) == (0, 0.0, False)
        fc = fix_check(ok, ok, ["ghost"])                       # нет в прогоне -> непройден на обеих сторонах
        assert (fc.baseline_failed, fc.fixed, fc.fix_rate) == (1, 0, 0.0)


@pytest.mark.unit
class TestStats:
    def test_rate_change(self):
        rc = rate_change(60, 4000, 30, 4200)
        assert math.isclose(rc.rate_before, 0.015) and math.isclose(rc.rate_after, 30 / 4200)
        assert math.isclose(rc.relative_change, (30 / 4200 - 0.015) / 0.015)
        assert math.isclose(rc.z, -3.41346, abs_tol=1e-4) and math.isclose(rc.p_value, 0.000641, abs_tol=1e-5)
        weak = rate_change(60, 4000, 50, 4200)
        assert math.isclose(weak.z, -1.21783, abs_tol=1e-4) and weak.p_value > 0.2

    def test_rate_change_edges(self):
        zero = rate_change(0, 100, 0, 100)
        assert zero.z == 0.0 and zero.p_value == 1.0 and zero.relative_change is None
        with pytest.raises(ValueError):
            rate_change(1, 0, 1, 10)
        with pytest.raises(ValueError):
            rate_change(11, 10, 1, 10)
        with pytest.raises(ValueError):
            rate_change(-1, 10, 1, 10)

    def test_percentile(self):
        vals = [40.0, 10.0, 30.0, 20.0]
        assert percentile(vals, 50) == 25.0
        assert math.isclose(percentile(vals, 90), 37.0)
        assert percentile(vals, 0) == 10.0 and percentile(vals, 100) == 40.0
        assert percentile([7.0], 90) == 7.0
        assert percentile([], 50) is None
        with pytest.raises(ValueError):
            percentile(vals, 101)


# --- Оркестратор --------------------------------------------------------------------------------------------------

V0 = SystemVersion("support@1#aa", "support-llm-2025-01-01", "idx-1", {"temperature": 0.2})
V_PROMPT = SystemVersion("support@2#bb", "support-llm-2025-01-01", "idx-1", {"temperature": 0.2})
V_MODEL = SystemVersion("support@1#aa", "support-llm-2025-06-01", "idx-1", {"temperature": 0.2})


class Clock:
    def __init__(self, now=0.0):
        self.now = now

    def __call__(self):
        return self.now


class Evals:
    """Скриптованный run_eval: какие кейсы падают на какой версии системы."""

    def __init__(self, failing):
        self.failing = failing
        self.calls = []

    def __call__(self, system, dataset):
        self.calls.append((system.fingerprint(), dataset.version))
        return run(system, dataset, self.failing.get(system.prompt_version + "|" + system.model, set()))


def key(system):
    return system.prompt_version + "|" + system.model


def base_dataset():
    return EvalDataset("support", tuple(EvalCase(f"old-{i}", f"вопрос {i}", slices={"intent": "faq", "risk": "low"})
                                         for i in range(6)))


def new_cases(prefix="kassa", n=3):
    return tuple(EvalCase(f"{prefix}-{i}", f"как подключить кассу {i}", slices={"intent": "kassa", "risk": "medium"})
                 for i in range(n))


def make_gate(approvals=None):
    cfg = GateConfig(regression=RegressionConfig(critical_slices={}, fail_on_underpowered=False, max_regressed_cases=0))
    return ReleaseGate(approvals, config=cfg)


def make_loop(failing, *, gate=None, clock=None, config=None, approvals=None):
    clock = clock or Clock(1000.0)
    evals = Evals(failing)
    loop = FlywheelLoop(gate=gate or make_gate(approvals), run_eval=evals, dataset=base_dataset(), owners=OWNERS,
                        config=config or LoopConfig(), clock=clock)
    loop.backlog.sync([ranked_of("kassa", 9000.0, first=100.0, freq=20.0)], now=clock(), owners=OWNERS)
    return loop, evals, clock


GOOD_FAILING = {key(V0): {"kassa-0", "kassa-1", "kassa-2"}}          # V_PROMPT исправляет все три
ITEM = "prob-kassa"


class ScriptedGate:
    def __init__(self, status, reasons=()):
        self.status, self.reasons, self.seen = status, tuple(reasons), []

    def evaluate(self, candidate, evidence):
        self.seen.append((candidate, evidence))
        return GateDecision(candidate.candidate_id, self.status, (), self.reasons)


@pytest.mark.unit
class TestPropose:
    def proposal(self, kind="prompt", after=V_PROMPT, cases=None):
        return ChangeProposal(kind, after, "ilya", cases if cases is not None else new_cases(), "новый промпт")

    def test_approved_path_with_real_gate(self):
        approvals = InMemoryApprovals()
        loop, evals, clock = make_loop(GOOD_FAILING, approvals=approvals)
        out = loop.propose(ITEM, self.proposal(), current=V0)
        assert out.status == "pending" and out.candidate_id == "cand-prob-kassa-1"       # нужен человек
        assert out.fix.reproduced and out.fix.fix_rate == 1.0
        assert out.added_case_ids == ("kassa-0", "kassa-1", "kassa-2")
        item = loop.backlog.get(ITEM)
        assert item.status == STATUS_CANDIDATE and item.kind == "prompt" and item.owner == "qa-lead"
        assert item.case_ids == ("kassa-0", "kassa-1", "kassa-2")
        assert [r.status for r in item.candidates] == ["pending"]
        approvals.approve("cand-prob-kassa-1", "olga")
        out = loop.propose(ITEM, self.proposal(), current=V0)                              # повторная проверка того же кандидата
        assert out.status == "approved" and out.candidate_id == "cand-prob-kassa-1"
        assert out.added_case_ids == ()
        item = loop.backlog.get(ITEM)
        assert item.status == STATUS_APPROVED and item.owner == "sre"
        assert [r.status for r in item.candidates] == ["approved"]

    def test_cases_added_with_tags_via_evolve(self):
        loop, evals, clock = make_loop(GOOD_FAILING, gate=ScriptedGate(DECISION_APPROVED))
        before = loop.dataset
        loop.propose(ITEM, self.proposal(), current=V0)
        assert len(loop.dataset) == len(before) + 3 and len(before) == 6
        case = loop.dataset.get("kassa-1")
        assert "flywheel" in case.tags and "flywheel:prob-kassa" in case.tags
        assert case.slices["intent"] == "kassa"
        # оба прогона сделаны на новом наборе
        assert {v for _, v in evals.calls} == {loop.dataset.version}
        assert before.get("kassa-1") is None

    def test_baseline_cached(self):
        loop, evals, clock = make_loop(GOOD_FAILING, gate=ScriptedGate(DECISION_REJECTED, ["x"]))
        loop.propose(ITEM, self.proposal(), current=V0)
        n = len(evals.calls)
        assert n == 2 and loop.backlog.get(ITEM).status == STATUS_REJECTED
        loop.propose(ITEM, self.proposal(), current=V0)       # те же кейсы, тот же набор: baseline из кэша
        assert len(evals.calls) == n + 1

    def test_gate_rejection_and_fix_checks(self):
        gate = ScriptedGate(DECISION_REJECTED, ["regression: просели критичные срезы"])
        loop, _, _ = make_loop(GOOD_FAILING, gate=gate)
        out = loop.propose(ITEM, self.proposal(), current=V0)
        assert out.status == "rejected" and out.reasons == ("regression: просели критичные срезы",)
        item = loop.backlog.get(ITEM)
        assert item.status == STATUS_REJECTED and item.owner == "ml-team"
        assert item.candidates[0].status == "rejected"

    def test_not_reproduced_is_rejected_even_if_gate_approves(self):
        loop, _, _ = make_loop({}, gate=ScriptedGate(DECISION_APPROVED))
        out = loop.propose(ITEM, self.proposal(), current=V0)
        assert out.status == "rejected" and not out.fix.reproduced
        assert any("воспроизвод" in r for r in out.reasons)

    def test_low_fix_rate_rejected(self):
        failing = {key(V0): {"kassa-0", "kassa-1", "kassa-2"}, key(V_PROMPT): {"kassa-1", "kassa-2"}}
        loop, _, _ = make_loop(failing, gate=ScriptedGate(DECISION_APPROVED))
        out = loop.propose(ITEM, self.proposal(), current=V0)
        assert out.status == "rejected" and math.isclose(out.fix.fix_rate, 1 / 3)
        assert any("1 из 3" in r for r in out.reasons)

    def test_real_gate_catches_regression_on_old_cases(self):
        failing = {key(V0): {"kassa-0", "kassa-1", "kassa-2"}, key(V_PROMPT): {"old-0", "old-1", "old-2"}}
        approvals = InMemoryApprovals()
        approvals.approve("cand-prob-kassa-1", "olga")
        loop, _, _ = make_loop(failing, approvals=approvals)
        out = loop.propose(ITEM, self.proposal(), current=V0)
        assert out.status == "rejected" and out.fix.fix_rate == 1.0
        assert out.decision.status == DECISION_REJECTED
        assert any(r.startswith("regression") for r in out.reasons)

    def test_validation_before_any_state_change(self):
        loop, evals, _ = make_loop(GOOD_FAILING, gate=ScriptedGate(DECISION_APPROVED))
        with pytest.raises(ValueError):
            loop.propose(ITEM, self.proposal(cases=()), current=V0)
        with pytest.raises(ValueError):
            loop.propose(ITEM, self.proposal(kind="magic"), current=V0)
        with pytest.raises(ValueError):                             # заявлен retrieval, изменился промпт
            loop.propose(ITEM, self.proposal(kind="retrieval"), current=V0)
        with pytest.raises(ValueError):                             # нечего выкатывать
            loop.propose(ITEM, self.proposal(after=V0), current=V0)
        with pytest.raises(KeyError):
            loop.propose("prob-nope", self.proposal(), current=V0)
        assert evals.calls == [] and len(loop.dataset) == 6
        assert loop.backlog.get(ITEM).status == STATUS_OPEN

    def test_status_guard(self):
        loop, _, _ = make_loop(GOOD_FAILING, gate=ScriptedGate(DECISION_APPROVED))
        loop.propose(ITEM, self.proposal(), current=V0)
        loop.record_release(ITEM)
        with pytest.raises(ValueError):
            loop.propose(ITEM, self.proposal(), current=V0)

    def test_model_kind_second_candidate_number(self):
        gate = ScriptedGate(DECISION_REJECTED, ["x"])
        failing = {key(V0): {"kassa-0", "kassa-1", "kassa-2"}, key(V_MODEL): {"kassa-0"}}
        loop, _, _ = make_loop(failing, gate=gate)
        loop.propose(ITEM, self.proposal(), current=V0)
        out = loop.propose(ITEM, self.proposal(kind="model", after=V_MODEL), current=V0)
        assert out.candidate_id == "cand-prob-kassa-2"
        assert [r.kind for r in loop.backlog.get(ITEM).candidates] == ["prompt", "model"]

    def test_gate_receives_full_dataset(self):
        gate = ScriptedGate(DECISION_APPROVED)
        loop, _, _ = make_loop(GOOD_FAILING, gate=gate)
        loop.propose(ITEM, self.proposal(), current=V0)
        candidate, evidence = gate.seen[0]
        assert candidate.before == V0 and candidate.after == V_PROMPT and candidate.author == "ilya"
        assert len(evidence.cases) == 9
        assert evidence.baseline_run.system == V0 and evidence.candidate_run.system == V_PROMPT


@pytest.mark.unit
class TestReleaseAndMeasure:
    def released_loop(self, **kw):
        loop, evals, clock = make_loop(GOOD_FAILING, gate=ScriptedGate(DECISION_APPROVED), **kw)
        loop.propose(ITEM, ChangeProposal("prompt", V_PROMPT, "ilya", new_cases()), current=V0)
        clock.now = 5000.0
        loop.record_release(ITEM)
        return loop, clock

    def test_record_release(self):
        loop, clock = self.released_loop()
        item = loop.backlog.get(ITEM)
        assert item.status == STATUS_RELEASED and item.released_at == 5000.0 and item.owner == "analyst"
        fresh, _, _ = make_loop(GOOD_FAILING, gate=ScriptedGate(DECISION_APPROVED))
        with pytest.raises(ValueError):
            fresh.record_release(ITEM)
        with pytest.raises(KeyError):
            fresh.record_release("prob-nope")

    def traffic(self, before=4000, after=4200):
        def fn(topics, start, end):
            return before if end <= 5000.0 else after
        return fn

    def spread(self, n, start, span, prefix):
        return [problem(f"{prefix}{i}", "kassa", at=start + span * i / n, traces=[f"{prefix}{i}"]) for i in range(n)]

    def test_improved_closes(self):
        loop, clock = self.released_loop()
        t0 = 5000.0
        problems = self.spread(60, t0 - 6 * DAY, 5 * DAY, "b") + self.spread(30, t0 + 1.5 * DAY, 4 * DAY, "a")
        clock.now = t0 + 9 * DAY
        report = loop.measure(ITEM, problems, self.traffic())
        assert report.verdict == "improved" and report.basis == "rates"
        assert (report.n_before, report.n_after) == (60, 30) and (report.requests_before, report.requests_after) == (4000, 4200)
        assert math.isclose(report.rate_before, 0.015) and report.p_value < 0.001
        item = loop.backlog.get(ITEM)
        assert item.status == STATUS_CLOSED and item.closed_at == clock.now

    def test_other_topics_sources_and_grace_period_ignored(self):
        loop, clock = self.released_loop()
        t0 = 5000.0
        noise = [problem("n1", "refund", at=t0 + 2 * DAY, traces=["x1"]),
                 problem("n2", "kassa", source="drift", at=t0 + 2 * DAY, weight=500.0),
                 problem("n3", "kassa", at=t0 + 0.5 * DAY, traces=["x3"])]        # внутри паузы после выкатки
        problems = self.spread(60, t0 - 6 * DAY, 5 * DAY, "b") + self.spread(30, t0 + 1.5 * DAY, 4 * DAY, "a") + noise
        clock.now = t0 + 9 * DAY
        report = loop.measure(ITEM, problems, self.traffic())
        assert (report.n_before, report.n_after) == (60, 30)

    def test_unchanged_and_worse_mark_ineffective(self):
        loop, clock = self.released_loop()
        t0 = 5000.0
        problems = self.spread(60, t0 - 6 * DAY, 5 * DAY, "b") + self.spread(50, t0 + 1.5 * DAY, 4 * DAY, "a")
        clock.now = t0 + 9 * DAY
        report = loop.measure(ITEM, problems, self.traffic())
        assert report.verdict == "unchanged"
        item = loop.backlog.get(ITEM)
        assert item.status == STATUS_INEFFECTIVE and item.owner == "ml-team" and item.closed_at is None
        loop2, clock2 = self.released_loop()
        bad = self.spread(30, t0 - 6 * DAY, 5 * DAY, "b") + self.spread(80, t0 + 1.5 * DAY, 4 * DAY, "a")
        clock2.now = t0 + 9 * DAY
        assert loop2.measure(ITEM, bad, self.traffic()).verdict == "worse"
        assert loop2.backlog.get(ITEM).status == STATUS_INEFFECTIVE

    def test_insufficient_traffic_keeps_released(self):
        loop, clock = self.released_loop()
        clock.now = 5000.0 + 9 * DAY
        report = loop.measure(ITEM, [], self.traffic(before=4000, after=50))
        assert report.verdict == "insufficient" and loop.backlog.get(ITEM).status == STATUS_RELEASED

    def test_after_window_cut_at_now(self):
        loop, clock = self.released_loop()
        t0 = 5000.0
        clock.now = t0 + 1.2 * DAY                               # окно «после» ещё не началось по сути
        seen = []

        def traffic(topics, start, end):
            seen.append((start, end))
            return 4000 if end <= t0 else 10

        report = loop.measure(ITEM, [], traffic)
        assert report.verdict == "insufficient"
        assert seen[0] == (t0 - 7 * DAY, t0)

    def test_ab_report_overrides(self):
        class Ab:
            def __init__(self, decision):
                self.decision = decision

        for decision, verdict, status in (("ship", "improved", STATUS_CLOSED), ("rollback", "worse", STATUS_INEFFECTIVE),
                                          ("hold", "unchanged", STATUS_INEFFECTIVE), ("invalid", "insufficient", STATUS_RELEASED)):
            loop, clock = self.released_loop()
            clock.now = 5000.0 + 9 * DAY
            report = loop.measure(ITEM, [], self.traffic(), ab_report=Ab(decision))
            assert (report.verdict, report.basis) == (verdict, "ab")
            assert loop.backlog.get(ITEM).status == status

    def test_measure_status_guard(self):
        loop, _, _ = make_loop(GOOD_FAILING, gate=ScriptedGate(DECISION_APPROVED))
        with pytest.raises(ValueError):
            loop.measure(ITEM, [], self.traffic())

    def test_dismiss(self):
        loop, _, _ = make_loop(GOOD_FAILING, gate=ScriptedGate(DECISION_APPROVED))
        with pytest.raises(ValueError):
            loop.dismiss(ITEM, "  ")
        item = loop.dismiss(ITEM, "это не ошибка системы")
        assert item.status == STATUS_DISMISSED and item.note == "это не ошибка системы"


def item_of(iid, **kw):
    base = dict(item_id=iid, topic=iid, topics=(iid,), risk="medium", status=STATUS_OPEN, priority=1.0, frequency=1.0,
                trace_ids=(), signal_at=0.0, updated_at=0.0, owner="x")
    base.update(kw)
    from app.flywheel.loop import BacklogItem
    return BacklogItem(**base)


@pytest.mark.unit
class TestMetrics:
    def test_metrics(self):
        from app.flywheel.loop import CandidateRecord, Episode
        rec = lambda s: CandidateRecord("c", "prompt", s, 0.0)
        items = [
            item_of("a", status=STATUS_CLOSED, signal_at=0.0, released_at=10.0, closed_at=20.0,
                    candidates=(rec("rejected"), rec("approved"))),
            item_of("b", status=STATUS_CLOSED, signal_at=0.0, released_at=30.0, closed_at=40.0, returns=0,
                    candidates=(rec("approved"),)),
            item_of("c", status=STATUS_OPEN, signal_at=100.0, returns=1,
                    past=(Episode(0.0, 20.0, 25.0),), candidates=(rec("rejected"), rec("pending"))),
            item_of("d", status=STATUS_DISMISSED),
            item_of("e", status=STATUS_RELEASED, signal_at=0.0, released_at=40.0, owner=""),
        ]
        m = flywheel_metrics(items, now=10.0)
        assert (m.n_items, m.n_closed, m.n_dismissed, m.n_in_work) == (5, 2, 1, 2)
        assert math.isclose(m.closed_share, 0.4) and math.isclose(m.dismissed_share, 0.2)
        assert m.n_fixed_episodes == 4                      # a:10, b:30, c(прошлый):20, e:40
        assert m.time_to_fix_median_s == 25.0 and math.isclose(m.time_to_fix_p90_s, 37.0)
        assert m.candidates_decided == 4 and m.candidates_rejected == 2 and m.rejection_share == 0.5
        assert m.returns == 1 and math.isclose(m.return_share, 1 / 3)      # закрывались: a, b, c(в прошлом)
        assert m.unowned == 1
        assert m.to_dict()["n_items"] == 5

    def test_empty(self):
        m = flywheel_metrics([], now=0.0)
        assert m.n_items == 0 and m.closed_share == 0.0 and m.time_to_fix_median_s is None
        assert m.rejection_share == 0.0 and m.return_share == 0.0

    def test_stuck_uses_sla(self):
        items = [item_of("a", status=STATUS_OPEN, updated_at=0.0)]
        assert flywheel_metrics(items, now=3 * DAY).stuck == 1
        assert flywheel_metrics(items, now=1 * DAY).stuck == 0
        assert flywheel_metrics(items, now=3 * DAY, sla_s={"triage": 10 * DAY}).stuck == 0


@pytest.mark.unit
class TestEndToEnd:
    def test_full_cycle(self):
        clock = Clock(10_000.0)
        approvals = InMemoryApprovals()
        evals = Evals(GOOD_FAILING)
        loop = FlywheelLoop(gate=make_gate(approvals), run_eval=evals, dataset=base_dataset(), owners=OWNERS,
                            config=LoopConfig(), clock=clock)
        events = [event(f"e{i}", f"t{i}", at=9000.0 + i, slices={"intent": "kassa", "risk": "medium"}) for i in range(5)]
        outs = [outcome("s1", ["t0", "t9"], signal_at=(9100.0,))]
        tasks = [DriftTask("drift-cell-kassa-medium", TASK_ADD_CASES, "cell:kassa/medium", 0.01, 30)]
        problems = collect_problems(events=events, outcomes=outs, tasks=tasks, traffic_requests=1000,
                                    slices_by_id={"s1": {"intent": "kassa"}}, observed_at=9500.0)
        report = loop.triage(problems)
        assert report.created == ("prob-kassa",)
        item = loop.backlog.get("prob-kassa")
        assert item.frequency == 5.0                          # t0..t4; сессия s1 (t0, t9) — то же происшествие, что отзыв t0
        assert item.priority == 5.0 * 300.0
        outcome1 = loop.propose("prob-kassa", ChangeProposal("prompt", V_PROMPT, "ilya", new_cases()), current=V0)
        assert outcome1.status == "pending"
        approvals.approve(outcome1.candidate_id, "olga")
        outcome2 = loop.propose("prob-kassa", ChangeProposal("prompt", V_PROMPT, "ilya", new_cases()), current=V0)
        assert outcome2.status == "approved"
        clock.now = 20_000.0
        loop.record_release("prob-kassa")
        clock.now = 20_000.0 + 9 * DAY
        before = [problem(f"b{i}", "kassa", at=20_000.0 - 6 * DAY + i * 3000.0, traces=[f"b{i}"]) for i in range(60)]
        after = [problem(f"a{i}", "kassa", at=20_000.0 + 1.5 * DAY + i * 9000.0, traces=[f"a{i}"]) for i in range(30)]
        effect = loop.measure("prob-kassa", before + after, lambda topics, a, b: 4000 if b <= 20_000.0 else 4200)
        assert effect.verdict == "improved"
        metrics = loop.metrics()
        assert metrics.n_closed == 1 and metrics.closed_share == 1.0
        assert metrics.time_to_fix_median_s == 20_000.0 - 9000.0
        assert metrics.candidates_decided == 1 and metrics.rejection_share == 0.0
        # состояние переживает перезапуск
        restored = Backlog.from_dict(loop.backlog.to_dict())
        assert restored.get("prob-kassa").status == STATUS_CLOSED
