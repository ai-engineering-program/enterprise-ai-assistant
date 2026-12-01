import math

import pytest

from app.observability.tracing import Span, Trace
from app.scaling.critical_path import (
    CriticalPath,
    Node,
    all_stages,
    analyze_traces,
    build_tree,
    critical_path,
    heaviest_chain,
    percentile,
    rank_opportunities,
    replay_duration,
    span_stage,
    what_if,
)


def make_trace(rows, trace_id="t1"):
    """rows: (имя, родитель или None, start, end[, stage]). Первая строка — корень. Имена уникальны."""
    spans = []
    for row in rows:
        name, parent, start, end = row[:4]
        attrs = {"app.stage": row[4]} if len(row) > 4 else {}
        spans.append(
            Span(
                name=name,
                trace_id=trace_id,
                span_id=name,
                parent_id=parent,
                start_time=float(start),
                end_time=None if end is None else float(end),
                attributes=attrs,
            )
        )
    return Trace(trace_id=trace_id, spans=spans)


def node(start, end, index=0):
    span = Span(name=f"n{index}", trace_id="t", span_id=f"n{index}", parent_id=None, start_time=start, end_time=end)
    return Node(span, float(start), float(end), index)


def support_trace(trace_id="support", generation_s=2.835, profile_s=0.6):
    """Один запрос ассистента поддержки: 8,1 с, генерация занимает 35% критического пути."""
    g0 = 4.50
    g1 = g0 + generation_s
    rows = [
        ("request", None, 0.0, g1 + 0.765),
        ("gateway", "request", 0.0, 0.15),
        ("admission_queue", "request", 0.15, 0.40),
        ("routing", "request", 0.40, 0.50),
        ("retrieval", "request", 0.50, 3.05),
        ("embed_query", "retrieval", 0.50, 0.95),
        ("embed_rewrite", "retrieval", 0.95, 1.35),
        ("search_docs", "retrieval", 1.35, 2.25),
        ("search_tickets", "retrieval", 2.25, 3.05),
        ("customer_profile", "request", 0.50, 0.50 + profile_s),
        ("rerank", "request", 3.05, 4.50),
        ("rerank_wait", "rerank", 3.05, 4.15),
        ("rerank_compute", "rerank", 4.15, 4.50),
        ("generation", "request", g0, g1),
        ("validation", "request", g1, g1 + 0.765),
        ("validate", "validation", g1, g1 + 0.40),
        ("revalidate", "validation", g1 + 0.40, g1 + 0.765),
    ]
    return make_trace(rows, trace_id)


def wait_trace(i):
    """Генерация 2 с и ожидание i * 0.5 с: общая задержка 2 + 0.5 * i."""
    wait = i * 0.5
    return make_trace(
        [
            ("request", None, 0.0, 2.0 + wait),
            ("generation", "request", 0.0, 2.0),
            ("queue_wait", "request", 2.0, 2.0 + wait),
        ],
        trace_id=f"w{i}",
    )


# ---------------------------------------------------------------- задание 1


@pytest.mark.unit
class TestPercentile:
    def test_interpolates_like_numpy(self):
        assert percentile([1, 2, 3, 4], 50) == pytest.approx(2.5)
        assert percentile([1, 2, 3, 4], 25) == pytest.approx(1.75)

    def test_extremes(self):
        assert percentile([5, 1, 9], 0) == 1
        assert percentile([5, 1, 9], 100) == 9

    def test_unsorted_input_and_input_not_mutated(self):
        values = [9, 1, 5, 3]
        assert percentile(values, 50) == pytest.approx(4.0)
        assert values == [9, 1, 5, 3]

    def test_single_value(self):
        assert percentile([7.5], 95) == 7.5

    def test_integer_rank_returns_exact_value(self):
        values = list(range(21))
        assert percentile(values, 95) == 19
        assert percentile(values, 60) == 12

    def test_p95_of_twenty_values(self):
        assert percentile(list(range(1, 21)), 95) == pytest.approx(19.05)

    @pytest.mark.parametrize("q", [-1, 100.5, float("nan")])
    def test_invalid_q(self, q):
        with pytest.raises(ValueError):
            percentile([1, 2, 3], q)

    def test_empty(self):
        with pytest.raises(ValueError):
            percentile([], 50)


@pytest.mark.unit
class TestHeaviestChain:
    def test_empty(self):
        assert heaviest_chain([], lambda n: n.duration) == (0.0, [])

    def test_sequential_nodes_form_one_chain(self):
        a, b, c = node(0, 2, 0), node(2, 7, 1), node(7, 10, 2)
        total, chain = heaviest_chain([a, b, c], lambda n: n.duration)
        assert total == pytest.approx(10)
        assert chain == [a, b, c]

    def test_parallel_nodes_pick_the_heavier(self):
        a, b, c = node(0, 4, 0), node(0, 6, 1), node(6, 10, 2)
        total, chain = heaviest_chain([a, b, c], lambda n: n.duration)
        assert total == pytest.approx(10)
        assert chain == [b, c]

    def test_overlapping_nodes_are_not_a_chain(self):
        a, b = node(0, 9, 0), node(8, 10, 1)
        total, chain = heaviest_chain([a, b], lambda n: n.duration)
        assert total == pytest.approx(9)
        assert chain == [a]

    def test_touching_nodes_are_a_chain(self):
        a, b = node(0, 1, 0), node(1, 2, 1)
        assert heaviest_chain([a, b], lambda n: n.duration)[1] == [a, b]

    def test_gap_between_nodes_is_not_counted(self):
        a, b = node(0, 1, 0), node(5, 6, 1)
        total, chain = heaviest_chain([a, b], lambda n: n.duration)
        assert total == pytest.approx(2)
        assert chain == [a, b]

    def test_custom_weight_changes_the_choice(self):
        a, b, c = node(0, 4, 0), node(0, 6, 1), node(6, 10, 2)
        weights = {a: 10.0, b: 6.0, c: 4.0}
        total, chain = heaviest_chain([a, b, c], weights.__getitem__)
        assert total == pytest.approx(14)
        assert chain == [a, c]

    def test_independent_pair_is_not_chained(self):
        a, b = node(0, 1, 0), node(1, 3, 1)
        total, chain = heaviest_chain([a, b], lambda n: n.duration, lambda x, y: True)
        assert total == pytest.approx(2)
        assert chain == [b]

    def test_independent_does_not_cut_transitive_dependency(self):
        a, x, b = node(0, 1, 0), node(1, 2, 1), node(2, 4, 2)
        both = {a, b}
        total, chain = heaviest_chain([a, x, b], lambda n: n.duration, lambda p, q: p in both and q in both)
        assert total == pytest.approx(4)
        assert chain == [a, x, b]

    def test_tie_prefers_later_end_then_lower_index(self):
        a, b = node(0, 1, 0), node(0, 1, 1)
        assert heaviest_chain([a, b], lambda n: n.duration)[1] == [a]
        c, d = node(0, 2, 0), node(1, 3, 1)
        assert heaviest_chain([c, d], lambda n: 2.0)[1] == [d]

    def test_does_not_depend_on_input_order(self):
        a, b, c = node(0, 2, 0), node(2, 7, 1), node(7, 10, 2)
        assert heaviest_chain([c, a, b], lambda n: n.duration)[1] == [a, b, c]


@pytest.mark.unit
class TestBuildTreeHelpers:
    def test_span_stage_prefers_attribute(self):
        trace = make_trace([("request", None, 0, 1), ("s1", "request", 0, 1, "search")])
        assert span_stage(trace.spans[0]) == "request"
        assert span_stage(trace.spans[1]) == "search"

    def test_all_stages_are_sorted_and_unique(self):
        trace = make_trace([("request", None, 0, 4), ("a", "request", 0, 2, "x"), ("b", "request", 2, 4, "x")])
        assert all_stages([trace]) == ["request", "x"]

    def test_tree_clips_and_drops_garbage(self):
        trace = make_trace(
            [
                ("request", None, 0, 10),
                ("late", "request", 8, 15),
                ("open", "request", 1, None),
                ("empty", "request", 5, 5),
                ("orphan", "ghost", 1, 2),
            ]
        )
        root = build_tree(trace)
        assert [(c.span.name, c.start, c.end) for c in root.children] == [("late", 8.0, 10.0)]


@pytest.mark.unit
class TestCriticalPath:
    def test_sequential_chain(self):
        trace = make_trace(
            [
                ("request", None, 0, 10),
                ("a", "request", 0, 2),
                ("b", "request", 2, 7),
                ("c", "request", 7, 10),
            ]
        )
        path = critical_path(trace)
        assert isinstance(path, CriticalPath)
        assert path.trace_id == "t1"
        assert path.total_s == pytest.approx(10)
        assert [(s.name, s.start, s.end) for s in path.segments] == [("a", 0, 2), ("b", 2, 7), ("c", 7, 10)]
        assert path.by_stage() == pytest.approx({"b": 5.0, "c": 3.0, "a": 2.0})

    def test_gaps_are_parent_self_time(self):
        trace = make_trace([("request", None, 0, 10), ("child", "request", 2, 5)])
        path = critical_path(trace)
        assert [(s.name, s.start, s.end) for s in path.segments] == [
            ("request", 0, 2),
            ("child", 2, 5),
            ("request", 5, 10),
        ]
        assert path.by_stage() == pytest.approx({"request": 7.0, "child": 3.0})

    def test_only_the_longer_parallel_branch_is_on_the_path(self):
        trace = make_trace(
            [
                ("request", None, 0, 10),
                ("fast", "request", 0, 3),
                ("slow", "request", 0, 6),
                ("tail", "request", 6, 10),
            ]
        )
        by_stage = critical_path(trace).by_stage()
        assert by_stage == pytest.approx({"slow": 6.0, "tail": 4.0})
        assert "fast" not in by_stage

    def test_nested_spans_and_container_self_time(self):
        trace = make_trace(
            [
                ("request", None, 0, 10),
                ("retrieval", "request", 1, 9),
                ("embed", "retrieval", 2, 4),
                ("search", "retrieval", 5, 8),
            ]
        )
        path = critical_path(trace)
        assert [(s.name, s.start, s.end) for s in path.segments] == [
            ("request", 0, 1),
            ("retrieval", 1, 2),
            ("embed", 2, 4),
            ("retrieval", 4, 5),
            ("search", 5, 8),
            ("retrieval", 8, 9),
            ("request", 9, 10),
        ]
        assert path.by_stage() == pytest.approx({"retrieval": 3.0, "search": 3.0, "embed": 2.0, "request": 2.0})

    def test_segments_cover_the_whole_trace(self):
        path = critical_path(support_trace())
        assert sum(s.duration for s in path.segments) == pytest.approx(path.total_s)
        assert path.segments[0].start == 0.0
        assert path.segments[-1].end == pytest.approx(path.total_s)
        for prev, nxt in zip(path.segments, path.segments[1:]):
            assert nxt.start == pytest.approx(prev.end)

    def test_support_trace_story(self):
        path = critical_path(support_trace())
        assert path.total_s == pytest.approx(8.1)
        shares = path.share_by_stage()
        assert shares["generation"] == pytest.approx(0.35)
        assert shares["rerank_wait"] == pytest.approx(1.10 / 8.1)
        assert "customer_profile" not in shares
        assert sum(shares.values()) == pytest.approx(1.0)
        assert list(path.by_stage())[0] == "generation"

    def test_slow_side_branch_moves_onto_the_path(self):
        # профиль клиента (3,5 с) дольше retrieval (2,5 с): критический путь переключается на него
        trace = make_trace(
            [
                ("request", None, 0, 6),
                ("retrieval", "request", 0, 2.5),
                ("customer_profile", "request", 0, 3.5),
                ("generation", "request", 3.5, 6),
            ]
        )
        by_stage = critical_path(trace).by_stage()
        assert by_stage == pytest.approx({"customer_profile": 3.5, "generation": 2.5})

    def test_equal_branches_tie_goes_to_the_first(self):
        trace = make_trace([("request", None, 0, 4), ("shard_a", "request", 0, 4), ("shard_b", "request", 0, 4)])
        assert list(critical_path(trace).by_stage()) == ["shard_a"]

    def test_same_stage_spans_are_summed(self):
        trace = make_trace(
            [
                ("request", None, 0, 4),
                ("embed_1", "request", 0, 1, "embed"),
                ("embed_2", "request", 1, 4, "embed"),
            ]
        )
        assert critical_path(trace).by_stage() == pytest.approx({"embed": 4.0})

    def test_by_stage_order_is_by_seconds_then_name(self):
        trace = make_trace(
            [
                ("request", None, 0, 6),
                ("b", "request", 0, 2),
                ("a", "request", 2, 4),
                ("c", "request", 4, 6),
            ]
        )
        assert list(critical_path(trace).by_stage()) == ["a", "b", "c"]

    def test_unfinished_and_missing_root(self):
        assert critical_path(Trace(trace_id="empty")) is None
        assert critical_path(make_trace([("request", None, 0, None), ("a", "request", 0, 1)])) is None

    def test_garbage_spans_are_ignored(self):
        trace = make_trace(
            [
                ("request", None, 0, 10),
                ("open", "request", 1, None),
                ("empty", "request", 5, 5),
                ("orphan", "ghost", 0, 10),
                ("late", "request", 8, 15),
            ]
        )
        path = critical_path(trace)
        assert path.total_s == pytest.approx(10)
        assert path.by_stage() == pytest.approx({"request": 8.0, "late": 2.0})

    def test_root_without_children(self):
        path = critical_path(make_trace([("request", None, 0, 3)]))
        assert path.by_stage() == pytest.approx({"request": 3.0})

    def test_trace_is_not_modified(self):
        trace = support_trace()
        before = [(s.name, s.start_time, s.end_time, dict(s.attributes)) for s in trace.spans]
        critical_path(trace)
        assert [(s.name, s.start_time, s.end_time, dict(s.attributes)) for s in trace.spans] == before


# ---------------------------------------------------------------- задание 2


@pytest.mark.unit
class TestAnalyzeTraces:
    def traces(self):
        return [wait_trace(i) for i in range(21)]

    def test_percentiles_of_total(self):
        report = analyze_traces(self.traces())
        assert report.n_traces == 21
        assert report.skipped == 0
        assert report.p50_total_s == pytest.approx(7.0)
        assert report.p95_total_s == pytest.approx(11.5)

    def test_contribution_near_p50_and_p95(self):
        report = analyze_traces(self.traces())
        wait, gen = report.stage("queue_wait"), report.stage("generation")
        assert wait.at_p50_s == pytest.approx(5.0)
        assert gen.at_p50_s == pytest.approx(2.0)
        assert wait.share_p50 == pytest.approx(5.0 / 7.0)
        assert wait.at_p95_s == pytest.approx(9.25)
        assert gen.at_p95_s == pytest.approx(2.0)
        assert wait.share_p95 == pytest.approx(9.25 / 11.25)
        assert gen.share_p95 == pytest.approx(2.0 / 11.25)

    def test_tail_is_made_of_waiting_not_generation(self):
        report = analyze_traces(self.traces())
        gen = report.stage("generation")
        assert gen.share_p95 < gen.share_p50

    def test_shares_sum_to_one(self):
        report = analyze_traces(self.traces())
        assert sum(s.share_p50 for s in report.stages) == pytest.approx(1.0)
        assert sum(s.share_p95 for s in report.stages) == pytest.approx(1.0)

    def test_on_path_rate_counts_traces_where_stage_is_present(self):
        report = analyze_traces(self.traces())
        assert report.stage("generation").on_path_rate == pytest.approx(1.0)
        assert report.stage("queue_wait").on_path_rate == pytest.approx(20 / 21)  # у первого трейса ожидания нет

    def test_stages_sorted_by_tail_contribution(self):
        report = analyze_traces(self.traces())
        assert [s.stage for s in report.stages] == ["queue_wait", "generation"]

    def test_unknown_stage(self):
        assert analyze_traces(self.traces()).stage("nope") is None

    def test_incomplete_traces_are_skipped(self):
        traces = self.traces() + [Trace(trace_id="x"), make_trace([("request", None, 0, None)], "y")]
        report = analyze_traces(iter(traces))
        assert report.n_traces == 21
        assert report.skipped == 2

    def test_no_traces(self):
        with pytest.raises(ValueError):
            analyze_traces([])
        with pytest.raises(ValueError):
            analyze_traces([Trace(trace_id="x")])

    @pytest.mark.parametrize("band", [-1.0, 50.1])
    def test_invalid_band(self, band):
        with pytest.raises(ValueError):
            analyze_traces(self.traces(), band_pp=band)

    def test_zero_band_takes_traces_exactly_at_percentile(self):
        report = analyze_traces(self.traces(), band_pp=0.0)
        assert report.stage("queue_wait").at_p50_s == pytest.approx(5.0)
        assert report.stage("queue_wait").at_p95_s == pytest.approx(9.5)

    def test_single_trace(self):
        report = analyze_traces([support_trace()])
        assert report.p50_total_s == pytest.approx(8.1)
        assert report.stage("generation").share_p95 == pytest.approx(0.35)


@pytest.mark.unit
class TestReplayDuration:
    def fork_join(self):
        return make_trace(
            [
                ("request", None, 0, 10),
                ("fast", "request", 0, 3),
                ("slow", "request", 0, 6),
                ("tail", "request", 6, 10),
            ]
        )

    def chain(self):
        return make_trace(
            [
                ("request", None, 0, 10),
                ("a", "request", 0, 2),
                ("b", "request", 2, 7),
                ("c", "request", 7, 10),
            ]
        )

    def test_baseline_equals_original_duration(self):
        for trace in (self.fork_join(), self.chain(), support_trace()):
            assert replay_duration(trace) == pytest.approx(build_tree(trace).duration)

    def test_baseline_with_gaps_and_overlaps(self):
        trace = make_trace(
            [
                ("request", None, 0, 10),
                ("a", "request", 0, 4),
                ("b", "request", 1, 6),
                ("c", "request", 7, 9),
            ]
        )
        assert replay_duration(trace) == pytest.approx(10)

    def test_speeding_up_a_stage_on_the_path(self):
        assert replay_duration(self.chain(), reduce={"b": 0.5}) == pytest.approx(7.5)
        assert replay_duration(self.chain(), reduce={"b": 1.0}) == pytest.approx(5.0)

    def test_speeding_up_a_stage_off_the_path_gives_nothing(self):
        assert replay_duration(self.fork_join(), reduce={"fast": 1.0}) == pytest.approx(10)

    def test_gain_is_capped_by_the_parallel_branch(self):
        # slow: 6 -> 3, но fast тоже занимает 3 с: выигрыш 3 с (10 -> 7)
        assert replay_duration(self.fork_join(), reduce={"slow": 0.5}) == pytest.approx(7.0)
        # даже при полном устранении slow остаётся fast: 3 + 4
        assert replay_duration(self.fork_join(), reduce={"slow": 1.0}) == pytest.approx(7.0)

    def test_container_self_time_is_scaled(self):
        trace = make_trace(
            [
                ("request", None, 0, 5),
                ("retrieval", "request", 0, 5),
                ("search", "retrieval", 1, 4),
            ]
        )
        assert replay_duration(trace, reduce={"retrieval": 0.5}) == pytest.approx(4.0)
        assert replay_duration(trace, reduce={"search": 0.5}) == pytest.approx(3.5)

    def test_parallelizing_sequential_stages(self):
        trace = make_trace([("request", None, 0, 3), ("a", "request", 0, 1), ("b", "request", 1, 3)])
        assert replay_duration(trace, parallel=[["a", "b"]]) == pytest.approx(2.0)
        assert replay_duration(trace, parallel=[["a"]]) == pytest.approx(3.0)

    def test_groups_do_not_mix(self):
        trace = make_trace([("request", None, 0, 3), ("a", "request", 0, 1), ("b", "request", 1, 3)])
        assert replay_duration(trace, parallel=[["a"], ["b"]]) == pytest.approx(3.0)
        assert replay_duration(trace, parallel=[]) == pytest.approx(3.0)

    def test_group_must_not_be_a_string(self):
        trace = make_trace([("request", None, 0, 3), ("a", "request", 0, 1), ("b", "request", 1, 3)])
        with pytest.raises(ValueError):
            replay_duration(trace, parallel=["ab"])

    def test_parallelizing_keeps_gaps(self):
        trace = make_trace([("request", None, 0, 10), ("a", "request", 1, 3), ("b", "request", 4, 9)])
        assert replay_duration(trace, parallel=[["a", "b"]]) == pytest.approx(8.0)

    def test_parallelizing_does_not_skip_a_stage_between_them(self):
        trace = make_trace(
            [("request", None, 0, 4), ("a", "request", 0, 1), ("x", "request", 1, 2), ("b", "request", 2, 4)]
        )
        assert replay_duration(trace, parallel=[["a", "b"]]) == pytest.approx(4.0)

    def test_support_trace_what_ifs(self):
        trace = support_trace()
        assert replay_duration(trace, reduce={"generation": 0.3}) == pytest.approx(8.1 - 0.8505)
        assert replay_duration(trace, parallel=[["embed_query", "embed_rewrite"]]) == pytest.approx(8.1 - 0.40)
        assert replay_duration(trace, parallel=[["search_docs", "search_tickets"]]) == pytest.approx(8.1 - 0.80)
        both = replay_duration(trace, parallel=[["embed_query", "embed_rewrite"], ["search_docs", "search_tickets"]])
        assert both == pytest.approx(8.1 - 1.20)
        assert replay_duration(trace, reduce={"customer_profile": 1.0}) == pytest.approx(8.1)
        assert replay_duration(trace, reduce={"rerank_wait": 0.5}) == pytest.approx(8.1 - 0.55)

    def test_reduce_and_parallel_combine(self):
        trace = support_trace()
        new = replay_duration(
            trace,
            reduce={"generation": 0.3},
            parallel=[["search_docs", "search_tickets"]],
        )
        assert new == pytest.approx(8.1 - 0.8505 - 0.80)

    @pytest.mark.parametrize("bad", [1.2, -0.1, float("nan"), "0.5", None])
    def test_invalid_reduce(self, bad):
        with pytest.raises(ValueError):
            replay_duration(self.chain(), reduce={"b": bad})

    def test_invalid_reduce_is_checked_even_for_incomplete_trace(self):
        with pytest.raises(ValueError):
            replay_duration(Trace(trace_id="x"), reduce={"b": 2})

    def test_incomplete_trace(self):
        assert replay_duration(Trace(trace_id="x")) is None
        assert replay_duration(make_trace([("request", None, 0, None)])) is None

    def test_trace_is_not_modified(self):
        trace = support_trace()
        before = [(s.start_time, s.end_time) for s in trace.spans]
        replay_duration(trace, reduce={"generation": 0.5}, parallel=[["search_docs", "search_tickets"]])
        assert [(s.start_time, s.end_time) for s in trace.spans] == before


@pytest.mark.unit
class TestWhatIf:
    def test_percentiles_before_and_after(self):
        traces = [wait_trace(i) for i in range(21)]
        report = what_if(traces, reduce={"queue_wait": 0.5})
        assert report.n_traces == 21
        assert report.baseline_p50_s == pytest.approx(7.0)
        assert report.baseline_p95_s == pytest.approx(11.5)
        assert report.new_p50_s == pytest.approx(4.5)
        assert report.new_p95_s == pytest.approx(6.75)
        assert report.saved_p50_s == pytest.approx(2.5)
        assert report.saved_p95_s == pytest.approx(4.75)
        assert report.saved_p95_fraction == pytest.approx(4.75 / 11.5)

    def test_no_changes_no_savings(self):
        report = what_if([wait_trace(i) for i in range(5)])
        assert report.saved_p50_s == pytest.approx(0.0)
        assert report.saved_p95_s == pytest.approx(0.0)

    def test_generation_matters_less_at_the_tail(self):
        traces = [wait_trace(i) for i in range(21)]
        report = what_if(traces, reduce={"generation": 0.3})
        assert report.saved_p50_s == pytest.approx(0.6)
        assert report.saved_p95_s == pytest.approx(0.6)
        assert report.saved_p95_fraction < report.saved_p50_s / report.baseline_p50_s

    def test_skipped_and_empty(self):
        report = what_if([support_trace(), Trace(trace_id="x")], reduce={"generation": 0.3})
        assert (report.n_traces, report.skipped) == (1, 1)
        with pytest.raises(ValueError):
            what_if([Trace(trace_id="x")])

    def test_accepts_one_shot_iterators(self):
        traces = (wait_trace(i) for i in range(3))
        report = what_if(traces, parallel=iter([["generation", "queue_wait"]]))
        assert report.n_traces == 3
        assert report.new_p50_s == pytest.approx(2.0)  # у каждого трейса остаётся max(generation, queue_wait) = 2,0
        assert report.saved_p50_s == pytest.approx(0.5)


@pytest.mark.unit
class TestRankOpportunities:
    def traces(self):
        return [support_trace(f"s{i}", generation_s=2.0 + 0.5 * i) for i in range(5)]

    def test_ranking_by_tail_saving(self):
        ranked = rank_opportunities(self.traces(), reduction=0.3)
        assert ranked[0].stage == "generation"
        assert ranked[0].saved_p95_s == pytest.approx(0.3 * 3.9)
        assert [o.saved_p95_s for o in ranked] == sorted((o.saved_p95_s for o in ranked), reverse=True)

    def test_off_path_stage_has_zero_saving_and_zero_rate(self):
        ranked = {o.stage: o for o in rank_opportunities(self.traces(), reduction=0.5)}
        profile = ranked["customer_profile"]
        assert profile.saved_p50_s == pytest.approx(0.0)
        assert profile.saved_p95_s == pytest.approx(0.0)
        assert profile.on_path_rate == pytest.approx(0.0)
        assert ranked["generation"].on_path_rate == pytest.approx(1.0)

    def test_ties_sorted_by_name(self):
        ranked = rank_opportunities(self.traces(), reduction=0.5)
        zero = [o.stage for o in ranked if o.saved_p95_s == 0.0 and o.saved_p50_s == 0.0]
        assert zero == sorted(zero)
        assert "customer_profile" in zero

    def test_stages_filter_and_one_shot_iterator(self):
        ranked = rank_opportunities(iter(self.traces()), 0.3, stages=["rerank_wait", "validate"])
        assert {o.stage for o in ranked} == {"rerank_wait", "validate"}
        assert ranked[0].stage == "rerank_wait"
        assert ranked[0].saved_p50_s == pytest.approx(0.3 * 1.10)

    @pytest.mark.parametrize("reduction", [0.0, -0.1, 1.5, math.nan])
    def test_invalid_reduction(self, reduction):
        with pytest.raises(ValueError):
            rank_opportunities(self.traces(), reduction=reduction)

    def test_total_removal_of_a_stage(self):
        ranked = rank_opportunities([support_trace()], reduction=1.0, stages=["generation"])
        assert ranked[0].saved_p95_s == pytest.approx(2.835)
