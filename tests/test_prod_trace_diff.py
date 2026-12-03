import functools

import pytest

from app.evaluation.release_gate import (
    DECISION_APPROVED,
    DECISION_PENDING,
    DECISION_REJECTED,
    GateCheck,
    GateDecision,
)
from app.observability.tracing import ATTR_INPUT_TOKENS, ATTR_SPAN_KIND, KIND_GENERATION, Span, Trace
from app.production.trace_diff import (
    CAUSE_PREFILL,
    CAUSE_PREFIX_CACHE,
    CAUSE_QUEUE,
    CAUSE_RETRIES,
    CHECK_LATENCY,
    REASON_INSUFFICIENT,
    REASON_P95_RATIO,
    REASON_PREFIX_DROP,
    DiagnosisConfig,
    LatencyGatePolicy,
    apply_latency_check,
    collect_release_traces,
    compare_traces,
    diagnose,
    extract_signals,
    latency_gate_check,
    profile_traces,
    stage_deltas,
    stage_self_times,
)

STAGE = "app.stage"


def _span(trace_id, sid, name, stage, start, end, parent, **attrs):
    attributes = {STAGE: stage}
    attributes.update(attrs)
    return Span(name=name, trace_id=trace_id, span_id=sid, parent_id=parent, start_time=start, end_time=end,
                attributes=attributes)


def _llm(trace_id, sid, start, queue, prefill, decode, *, hit=True, purpose="answer", attempt=1,
         key="app.prefix_cache.hit", tokens=2500):
    """LLM-вызов с тремя дочерними этапами; возвращает список span-ов."""
    end = start + queue + prefill + decode
    spans = [_span(trace_id, sid, "llm.local", "llm", start, end, "root", **{
        ATTR_SPAN_KIND: KIND_GENERATION, key: hit, "app.llm.purpose": purpose, "app.llm.attempt": attempt,
        ATTR_INPUT_TOKENS: tokens})]
    cursor = start
    for stage, length in (("queue", queue), ("prefill", prefill), ("decode", decode)):
        if length > 0:
            spans.append(_span(trace_id, f"{sid}-{stage}", stage, stage, cursor, cursor + length, sid))
        cursor += length
    return spans


def make_trace(i, *, queue=0.1, prefill=0.3, decode=0.4, hit=True, retry=None, retrieval=0.2, tail=0.0,
               key="app.prefix_cache.hit", retry_hit=None):
    """request(api) -> retrieval, llm(queue/prefill/decode)[, llm retry]. retry = (queue, prefill, decode)."""
    tid = f"t{i}"
    spans = [_span(tid, "root", "request", "api", 0.0, 0.0, None)]
    spans.append(_span(tid, "ret", "retrieval", "retrieval", 0.0, retrieval, "root"))
    spans += _llm(tid, "l1", retrieval, queue, prefill, decode, hit=hit, key=key)
    cursor = retrieval + queue + prefill + decode
    if retry is not None:
        spans += _llm(tid, "l2", cursor, *retry, hit=hit if retry_hit is None else retry_hit, purpose="retry", attempt=2)
        cursor += sum(retry)
    spans[0].end_time = cursor + tail
    return Trace(tid, spans)


def many(count, **kwargs):
    return [make_trace(i, **kwargs) for i in range(count)]


@pytest.mark.unit
class TestStageSelfTimes:
    def test_stages_partition_total(self):
        times = stage_self_times(make_trace(0, tail=0.1))
        assert times["queue"] == pytest.approx(0.1)
        assert times["prefill"] == pytest.approx(0.3)
        assert times["decode"] == pytest.approx(0.4)
        assert times["retrieval"] == pytest.approx(0.2)
        assert times["api"] == pytest.approx(0.1)  # время корня вне дочерних span-ов
        assert sum(times.values()) == pytest.approx(1.1)

    def test_parent_self_time_excludes_children(self):
        times = stage_self_times(make_trace(0))
        assert "llm" not in times and "api" not in times  # дети покрывают родителя целиком

    def test_ordered_by_seconds_then_name(self):
        times = stage_self_times(make_trace(0))
        assert list(times) == ["decode", "prefill", "retrieval", "queue"]

    def test_overlapping_children_not_double_counted(self):
        spans = [
            _span("t", "root", "request", "api", 0.0, 1.0, None),
            _span("t", "a", "a", "retrieval", 0.0, 0.6, "root"),
            _span("t", "b", "b", "rerank", 0.4, 1.0, "root"),
        ]
        spans[2].end_time = 0.8
        times = stage_self_times(Trace("t", spans))
        assert times["api"] == pytest.approx(0.2)  # объединение детей 0.8 с, а не сумма 1.0 с

    def test_child_clipped_to_parent(self):
        spans = [
            _span("t", "root", "request", "api", 0.0, 1.0, None),
            _span("t", "a", "a", "llm", 0.5, 3.0, "root"),  # LLM работает дольше корня (после 504)
        ]
        times = stage_self_times(Trace("t", spans))
        assert times["llm"] == pytest.approx(0.5)
        assert times["api"] == pytest.approx(0.5)

    def test_unfinished_trace_gives_empty(self):
        trace = make_trace(0)
        trace.spans[0].end_time = None
        assert stage_self_times(trace) == {}


@pytest.mark.unit
class TestSignals:
    def test_queue_and_prefill_of_first_call(self):
        s = extract_signals(make_trace(0, queue=0.5, prefill=0.7))
        assert s.queue_s == pytest.approx(0.5)
        assert s.prefill_s == pytest.approx(0.7)
        assert s.llm_calls == 1 and s.retry_calls == 0 and s.retry_s == 0.0
        assert s.total_s == pytest.approx(0.2 + 0.5 + 0.7 + 0.4)
        assert s.input_tokens == 2500

    def test_retry_call_is_not_counted_as_queue_or_prefill(self):
        s = extract_signals(make_trace(0, queue=0.1, prefill=0.3, decode=0.4, retry=(0.2, 0.3, 0.5)))
        assert s.llm_calls == 2 and s.retry_calls == 1
        assert s.retry_s == pytest.approx(1.0)
        assert s.queue_s == pytest.approx(0.1)  # очередь повторного вызова — в retry_s
        assert s.prefill_s == pytest.approx(0.3)
        assert s.input_tokens == 5000

    def test_prefix_hit_comes_from_first_call(self):
        assert extract_signals(make_trace(0, hit=True)).prefix_hit is True
        assert extract_signals(make_trace(0, hit=False)).prefix_hit is False

    def test_prefix_hit_ignores_later_calls(self):
        s = extract_signals(make_trace(0, hit=True, retry=(0.1, 0.2, 0.3), retry_hit=False))
        assert s.prefix_hit is True

    def test_prefix_hit_alternative_key(self):
        assert extract_signals(make_trace(0, hit=False, key="app.prefix_cache_hit")).prefix_hit is False

    def test_no_llm_gives_none_hit(self):
        spans = [_span("t", "root", "request", "api", 0.0, 0.5, None),
                 _span("t", "c", "cache.lookup", "cache", 0.0, 0.5, "root")]
        s = extract_signals(Trace("t", spans))
        assert s.llm_calls == 0 and s.prefix_hit is None and s.queue_s == 0.0

    def test_unfinished_gives_none(self):
        trace = make_trace(0)
        trace.spans[0].end_time = None
        assert extract_signals(trace) is None

    def test_retry_by_attempt_when_no_purpose(self):
        trace = make_trace(0, retry=(0.0, 0.2, 0.2))
        del trace.spans[-1 - 2].attributes["app.llm.purpose"]  # span llm retry (последние три: llm, prefill, decode)
        s = extract_signals(trace)
        assert s.retry_calls == 1


@pytest.mark.unit
class TestProfile:
    def test_basic_numbers(self):
        traces = [make_trace(i, queue=0.1 * i) for i in range(21)]  # итого 0.9 + 0.1 * i
        p = profile_traces(traces, "before")
        assert p.label == "before" and p.n == 21 and p.skipped == 0
        assert p.p50_total_s == pytest.approx(1.9)
        assert p.p95_total_s == pytest.approx(2.8)
        assert p.mean_total_s == pytest.approx(1.9)
        assert p.queue_mean_s == pytest.approx(1.0)
        assert p.prefill_mean_s == pytest.approx(0.3)
        assert p.stage_mean_s["queue"] == pytest.approx(1.0)

    def test_prefix_hit_rate_and_llm_traces(self):
        traces = many(3, hit=True) + many(1, hit=False)
        spans = [_span("x", "root", "request", "api", 0.0, 0.5, None)]
        traces.append(Trace("x", spans))  # трейс без LLM не участвует в доле
        p = profile_traces(traces)
        assert p.n == 5 and p.llm_traces == 4
        assert p.prefix_hit_rate == pytest.approx(0.75)

    def test_retry_stats(self):
        traces = many(3) + [make_trace(9, retry=(0.0, 0.4, 0.6))]
        p = profile_traces(traces)
        assert p.retry_rate == pytest.approx(0.25)
        assert p.retry_mean_s == pytest.approx(0.25)

    def test_unfinished_traces_are_skipped(self):
        broken = make_trace(7)
        broken.spans[0].end_time = None
        p = profile_traces(many(3) + [broken])
        assert p.n == 3 and p.skipped == 1

    def test_stage_missing_in_some_traces_counts_as_zero(self):
        p = profile_traces([make_trace(0, retrieval=0.2), make_trace(1, retrieval=0.0)])
        assert p.stage_mean_s["retrieval"] == pytest.approx(0.1)

    def test_empty_raises(self):
        with pytest.raises(ValueError):
            profile_traces([])
        broken = make_trace(0)
        broken.spans[0].end_time = None
        with pytest.raises(ValueError):
            profile_traces([broken])

    def test_accepts_iterator(self):
        assert profile_traces(iter(many(4))).n == 4


@pytest.mark.unit
class TestDiagnose:
    def test_stage_deltas_sorted_and_complete(self):
        before = profile_traces(many(10, queue=0.1))
        after = profile_traces(many(10, queue=0.9, retrieval=0.0))
        deltas = stage_deltas(before, after)
        assert deltas[0].stage == "queue" and deltas[0].delta_s == pytest.approx(0.8)
        assert deltas[-1].stage == "retrieval" and deltas[-1].delta_s == pytest.approx(-0.2)
        assert {d.stage for d in deltas} == set(before.stage_mean_s) | set(after.stage_mean_s)

    def test_prefix_cache_is_root_cause(self):
        before = profile_traces(many(20, queue=0.1, prefill=0.3, hit=True))
        after = profile_traces(many(20, queue=0.9, prefill=0.5, hit=False))
        d = diagnose(before, after)
        assert [c.kind for c in d.causes] == [CAUSE_PREFIX_CACHE, CAUSE_QUEUE, CAUSE_PREFILL]
        top = d.top
        assert top.kind == CAUSE_PREFIX_CACHE and top.explained_by is None
        assert top.delta_s == pytest.approx(1.0)
        assert top.before == pytest.approx(1.0) and top.after == pytest.approx(0.0)
        assert d.cause(CAUSE_QUEUE).explained_by == CAUSE_PREFIX_CACHE
        assert d.cause(CAUSE_PREFILL).explained_by == CAUSE_PREFIX_CACHE
        assert d.cause(CAUSE_QUEUE).delta_s == pytest.approx(0.8)
        assert d.cause(CAUSE_QUEUE).share == pytest.approx(0.8 / 1.0)
        assert d.mean_delta_s == pytest.approx(1.0)
        assert d.unexplained_s == pytest.approx(0.0)
        assert d.p95_ratio == pytest.approx(after.p95_total_s / before.p95_total_s)

    def test_queue_alone_without_cache_drop(self):
        before = profile_traces(many(20, queue=0.1, hit=True))
        after = profile_traces(many(20, queue=1.1, hit=True))
        d = diagnose(before, after)
        assert [c.kind for c in d.causes] == [CAUSE_QUEUE]
        assert d.top.explained_by is None
        assert d.cause(CAUSE_PREFIX_CACHE) is None

    def test_prefill_growth_without_cache_drop(self):
        d = diagnose(profile_traces(many(20, prefill=0.3)), profile_traces(many(20, prefill=0.9)))
        assert d.top.kind == CAUSE_PREFILL and d.top.explained_by is None

    def test_small_hit_drop_is_not_a_cause(self):
        before = profile_traces(many(19, hit=True) + many(1, hit=False))
        after = profile_traces(many(18, hit=True, queue=0.5) + many(2, hit=False, queue=0.5))
        d = diagnose(before, after)
        assert d.cause(CAUSE_PREFIX_CACHE) is None
        assert d.cause(CAUSE_QUEUE).explained_by is None

    def test_retries_as_independent_cause_when_rate_changes(self):
        before = profile_traces(many(20))
        after = profile_traces(many(10) + [make_trace(100 + i, retry=(0.2, 0.4, 0.6)) for i in range(10)])
        d = diagnose(before, after)
        assert d.top.kind == CAUSE_RETRIES and d.top.explained_by is None
        assert d.top.delta_s == pytest.approx(0.6)

    def test_retries_inherited_when_rate_unchanged(self):
        retry_before = (0.1, 0.3, 0.4)
        retry_after = (0.9, 0.5, 0.4)
        before = profile_traces(many(10, hit=True) + [make_trace(50 + i, retry=retry_before, hit=True) for i in range(10)])
        after = profile_traces(many(10, hit=False, queue=0.9, prefill=0.5)
                               + [make_trace(50 + i, retry=retry_after, hit=False, queue=0.9, prefill=0.5)
                                  for i in range(10)])
        d = diagnose(before, after)
        retries = d.cause(CAUSE_RETRIES)
        assert retries is not None and retries.explained_by == CAUSE_PREFIX_CACHE
        # растущее время ретраев входит в долю prefix cache
        assert d.top.kind == CAUSE_PREFIX_CACHE
        assert d.top.delta_s == pytest.approx(0.8 + 0.2 + 0.5)  # очередь + prefill + время ретраев
        assert retries.delta_s == pytest.approx(0.5)

    def test_unexplained_is_the_rest(self):
        before = profile_traces(many(10, queue=0.1, decode=0.4))
        after = profile_traces(many(10, queue=0.6, decode=0.9))
        d = diagnose(before, after)
        assert d.mean_delta_s == pytest.approx(1.0)
        assert d.unexplained_s == pytest.approx(0.5)  # рост decode ни одной из причин не объяснён

    def test_min_delta_threshold(self):
        before = profile_traces(many(10, queue=0.10))
        after = profile_traces(many(10, queue=0.13))
        assert diagnose(before, after).causes == ()
        loose = diagnose(before, after, DiagnosisConfig(min_delta_s=0.01))
        assert [c.kind for c in loose.causes] == [CAUSE_QUEUE]

    def test_no_change_no_causes(self):
        p = profile_traces(many(10))
        d = diagnose(p, p)
        assert d.causes == () and d.top is None
        assert d.p95_ratio == pytest.approx(1.0)
        assert d.mean_delta_s == pytest.approx(0.0)

    def test_improvement_has_no_share(self):
        d = diagnose(profile_traces(many(10, queue=0.9)), profile_traces(many(10, queue=0.1)))
        assert d.causes == () and d.mean_delta_s < 0

    def test_compare_traces_shortcut(self):
        d = compare_traces(many(10, queue=0.1), many(10, queue=0.9, hit=False))
        assert d.before.label == "before" and d.after.label == "after"
        assert d.top.kind == CAUSE_PREFIX_CACHE


@pytest.mark.unit
class TestLatencyGate:
    def profiles(self, **after):
        return profile_traces(many(60, hit=True)), profile_traces(many(60, **after))

    def test_pass_when_nothing_changed(self):
        before, after = self.profiles()
        check = latency_gate_check(before, after)
        assert check.name == CHECK_LATENCY and check.passed is True and check.skipped is False

    def test_fail_on_p95_ratio(self):
        before, after = self.profiles(queue=0.9)
        check = latency_gate_check(before, after)
        assert not check.passed
        assert REASON_P95_RATIO in check.detail and REASON_PREFIX_DROP not in check.detail

    def test_fail_on_prefix_drop_even_if_latency_ok(self):
        before, after = self.profiles(hit=False)  # задержка та же: кэш упал, но запас по очереди есть
        check = latency_gate_check(before, after)
        assert not check.passed
        assert REASON_PREFIX_DROP in check.detail and REASON_P95_RATIO not in check.detail

    def test_both_reasons_listed(self):
        before, after = self.profiles(queue=0.9, hit=False)
        detail = latency_gate_check(before, after).detail
        assert REASON_P95_RATIO in detail and REASON_PREFIX_DROP in detail

    def test_insufficient_traces(self):
        before = profile_traces(many(10))
        after = profile_traces(many(60))
        check = latency_gate_check(before, after)
        assert not check.passed and REASON_INSUFFICIENT in check.detail
        assert latency_gate_check(before, after, LatencyGatePolicy(min_traces=10)).passed

    def test_policy_thresholds(self):
        before, after = self.profiles(queue=0.3)
        assert not latency_gate_check(before, after, LatencyGatePolicy(max_p95_ratio=1.1)).passed
        assert latency_gate_check(before, after, LatencyGatePolicy(max_p95_ratio=2.0)).passed

    def test_exact_threshold_passes(self):
        shape = dict(retrieval=0.25, prefill=0.25, decode=0.5)
        before = profile_traces(many(60, queue=0.0, **shape))    # итого 1.0 с
        after = profile_traces(many(60, queue=0.25, **shape))    # итого 1.25 с (двоичные дроби: без погрешности)
        assert latency_gate_check(before, after, LatencyGatePolicy(max_p95_ratio=1.25)).passed

    def test_no_llm_traces_skips_prefix_rule(self):
        no_llm = [Trace("x", [_span("x", "root", "request", "api", 0.0, 0.5, None)]) for _ in range(60)]
        p = profile_traces(no_llm)
        assert latency_gate_check(p, p).passed

    def test_apply_rejects_approved_decision(self):
        before, after = self.profiles(queue=0.9, hit=False)
        decision = GateDecision("c-1", DECISION_APPROVED, (GateCheck("regression", True),), ())
        out = apply_latency_check(decision, latency_gate_check(before, after))
        assert out.status == DECISION_REJECTED and not out.approved
        assert [c.name for c in out.checks] == ["regression", CHECK_LATENCY]
        assert len(out.reasons) == 1 and out.reasons[0].startswith(f"{CHECK_LATENCY}: ")
        assert decision.status == DECISION_APPROVED and len(decision.checks) == 1  # исходное решение не менялось

    def test_apply_keeps_status_when_passed(self):
        before, after = self.profiles()
        for status in (DECISION_APPROVED, DECISION_PENDING):
            decision = GateDecision("c-1", status, (GateCheck("regression", True),), ())
            out = apply_latency_check(decision, latency_gate_check(before, after))
            assert out.status == status and out.reasons == () and len(out.checks) == 2

    def test_apply_keeps_earlier_reasons(self):
        before, after = self.profiles(queue=0.9)
        decision = GateDecision("c-1", DECISION_REJECTED, (GateCheck("regression", False, "drop"),),
                                ("regression: drop",))
        out = apply_latency_check(decision, latency_gate_check(before, after))
        assert out.status == DECISION_REJECTED
        assert out.reasons[0] == "regression: drop" and len(out.reasons) == 2

    def test_apply_twice_raises(self):
        before, after = self.profiles()
        check = latency_gate_check(before, after)
        decision = apply_latency_check(GateDecision("c", DECISION_APPROVED, (), ()), check)
        with pytest.raises(ValueError):
            apply_latency_check(decision, check)


@functools.lru_cache(maxsize=1)
def _release_diagnosis():
    before, after = collect_release_traces(n=1500)
    return compare_traces(before, after)


@pytest.mark.unit
class TestOnTestbed:
    """Два набора трейсов со стенда: релиз «дата и тенант в начало промпта»."""

    @pytest.fixture
    def diagnosis(self):
        return _release_diagnosis()

    def test_latency_regression_is_visible(self, diagnosis):
        assert diagnosis.before.prefix_hit_rate > 0.6 and diagnosis.after.prefix_hit_rate < 0.1
        assert 1.8 < diagnosis.p95_ratio < 3.0
        assert diagnosis.after.p95_total_s > diagnosis.before.p95_total_s + 2.0

    def test_prefix_cache_ranked_first(self, diagnosis):
        assert diagnosis.top.kind == CAUSE_PREFIX_CACHE
        queue = diagnosis.cause(CAUSE_QUEUE)
        assert queue is not None and queue.explained_by == CAUSE_PREFIX_CACHE
        assert queue.delta_s > diagnosis.cause(CAUSE_PREFILL).delta_s  # главный симптом — очередь, не prefill
        assert abs(diagnosis.unexplained_s) < 0.05

    def test_retries_are_inherited_not_a_cause(self, diagnosis):
        retries = diagnosis.cause(CAUSE_RETRIES)
        assert retries is None or retries.explained_by == CAUSE_PREFIX_CACHE
        assert abs(diagnosis.after.retry_rate - diagnosis.before.retry_rate) < 0.02

    def test_gate_blocks_the_release(self, diagnosis):
        check = latency_gate_check(diagnosis.before, diagnosis.after)
        assert not check.passed
        assert REASON_P95_RATIO in check.detail and REASON_PREFIX_DROP in check.detail

    def test_gate_passes_same_layout(self):
        before, after = collect_release_traces(n=800, before_layout="static_first", after_layout="static_first")
        d = compare_traces(before, after)
        assert latency_gate_check(d.before, d.after).passed
        assert d.causes == ()


@pytest.mark.integration
class TestIntegration:
    def test_with_real_traces(self):
        pytest.skip("Требуется реальный backend трассировки: запускать вручную")
