from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import Any, Sequence

import pytest

from app.evaluation.cases import CaseResult, EvalCase, EvalRun, MetricScore, SystemVersion
from app.evaluation.metrics import Metric, MetricRegistry
from app.evaluation.ragas_eval import GoldenRecord
from app.evaluation.rag_eval import (
    ACTIONS,
    CHUNKS_KEY,
    COMPONENT_BOTH,
    COMPONENT_GENERATION,
    COMPONENT_NONE,
    COMPONENT_RETRIEVAL,
    COMPONENT_UNKNOWN,
    DEFAULT_THRESHOLDS,
    LLM_METRICS,
    MATCH_CONTAINS,
    MATCH_EXACT,
    META_COST_RUB,
    META_INPUT_TOKENS,
    META_OUTPUT_TOKENS,
    META_VERSION,
    METRIC_ANSWER_RELEVANCY,
    METRIC_CHUNK_PRECISION,
    METRIC_CHUNK_RECALL,
    METRIC_CONTEXT_PRECISION,
    METRIC_CONTEXT_RECALL,
    METRIC_FAITHFULNESS,
    VERDICT_HEALTHY,
    VERDICT_INSUFFICIENT,
    VERDICT_MIXED,
    VERDICT_OFFTOPIC,
    VERDICT_RETRIEVAL_MISS,
    VERDICT_RETRIEVAL_NOISE,
    VERDICT_UNFAITHFUL,
    BackendResult,
    Chunk,
    IncomparableRunsError,
    JudgeBackend,
    RagasBackend,
    RagBackendError,
    RagMetricSet,
    RagMetricsVersion,
    RagSample,
    assert_comparable,
    build_sample,
    chunk_matches,
    chunk_metrics,
    chunks_from_result,
    diagnose,
    diagnose_run,
    diagnosis_breakdown,
    estimate_calls,
    match_chunks,
    rag_slice_report,
    register_rag_metrics,
    run_cost_rub,
    run_metrics_versions,
    stamp_run,
)
from app.evaluation.runner import EvalRunner, SystemOutput

# ----------------------------------------------------------------------------------------------
# Общие заготовки
# ----------------------------------------------------------------------------------------------

VERSION = RagMetricsVersion("fake", "1.0", judge_model="judge-2026-01", embedding_model="emb-small")


def make_case(
    case_id: str = "c1",
    *,
    reference: str = "Возврат в течение 14 дней.",
    contexts: Sequence[str] = ("refund-14d",),
    slices: dict[str, str] | None = None,
) -> EvalCase:
    return EvalCase(
        case_id=case_id,
        input=f"Вопрос {case_id}: как оформить возврат?",
        reference_answer=reference,
        reference_contexts=tuple(contexts),
        slices=slices or {},
    )


def chunk_dicts(*pairs: tuple[str, str]) -> list[dict[str, str]]:
    return [{"id": cid, "text": text} for cid, text in pairs]


def make_result(
    case_id: str = "c1",
    *,
    output: str = "Возврат возможен в течение 14 дней [src:refund-14d].",
    chunks: Any = None,
    scores: Sequence[MetricScore] = (),
    error: str = "",
    metadata: dict[str, Any] | None = None,
) -> CaseResult:
    meta = dict(metadata or {})
    if chunks is not None:
        meta[CHUNKS_KEY] = chunks
    return CaseResult(case_id, output=output, scores=tuple(scores), error=error, metadata=meta)


class FakeBackend:
    """Fake RagBackend: скриптованные оценки, журнал вызовов, фиксированная стоимость вызова."""

    def __init__(
        self,
        scores: dict[str, float] | None = None,
        *,
        errors: dict[str, str] | None = None,
        cost_rub: float = 1.5,
        raises: Exception | None = None,
        version: RagMetricsVersion = VERSION,
    ) -> None:
        self.scores = scores if scores is not None else {m: 0.9 for m in LLM_METRICS}
        self.errors = errors or {}
        self.cost_rub = cost_rub
        self.raises = raises
        self.version = version
        self.calls: list[tuple[RagSample, tuple[str, ...]]] = []

    def score(self, sample: RagSample, metrics: Sequence[str]) -> BackendResult:
        self.calls.append((sample, tuple(metrics)))
        if self.raises is not None:
            raise self.raises
        return BackendResult(
            scores={m: self.scores[m] for m in metrics if m in self.scores and m not in self.errors},
            cost_rub=self.cost_rub,
            input_tokens=1000,
            output_tokens=100,
            errors={m: self.errors[m] for m in metrics if m in self.errors},
        )


def score_by_name(scores: Sequence[MetricScore] | MetricScore) -> dict[str, MetricScore]:
    if isinstance(scores, MetricScore):
        scores = (scores,)
    return {s.name: s for s in scores}


def run_metrics(metric_set: RagMetricSet, case: EvalCase, result: CaseResult) -> dict[str, MetricScore]:
    """Как раннер: вызвать каждую метрику набора на кейсе."""
    out: dict[str, MetricScore] = {}
    for metric in metric_set.metrics():
        out.update(score_by_name(metric(case, result)))
    return out


# ----------------------------------------------------------------------------------------------
# Упражнение 1
# ----------------------------------------------------------------------------------------------


@pytest.mark.unit
class TestChunkMatches:
    def test_match_by_id_in_both_modes(self) -> None:
        chunk = Chunk("kb-12", "совсем другой текст")
        assert chunk_matches("kb-12", chunk, mode=MATCH_EXACT)
        assert chunk_matches(" kb-12 ", chunk, mode=MATCH_CONTAINS)

    def test_exact_compares_normalized_text(self) -> None:
        chunk = Chunk("", "  Возврат   ВОЗМОЖЕН\nв течение 14 дней ")
        assert chunk_matches("возврат возможен в течение 14 дней", chunk)
        assert chunk_matches("Ёлка", Chunk("", "елка"))

    def test_exact_rejects_substring_contains_accepts(self) -> None:
        chunk = Chunk("c-7", "Раздел 3. Возврат возможен в течение 14 дней. Раздел 4. Обмен.")
        assert not chunk_matches("Возврат возможен в течение 14 дней", chunk, mode=MATCH_EXACT)
        assert chunk_matches("Возврат возможен в течение 14 дней", chunk, mode=MATCH_CONTAINS)

    def test_blank_reference_never_matches(self) -> None:
        assert not chunk_matches("   ", Chunk("", ""), mode=MATCH_CONTAINS)
        assert not chunk_matches("", Chunk("", "текст"), mode=MATCH_CONTAINS)

    def test_empty_chunk_id_is_not_an_id_match(self) -> None:
        assert not chunk_matches("kb-1", Chunk("", "другое"))

    def test_unknown_mode(self) -> None:
        with pytest.raises(ValueError):
            chunk_matches("a", Chunk("a", "a"), mode="fuzzy")
        with pytest.raises(ValueError):
            chunk_matches("", Chunk("a", "a"), mode="fuzzy")


@pytest.mark.unit
class TestMatchChunks:
    def test_recall_precision_and_ranks(self) -> None:
        chunks = [Chunk("A", "a"), Chunk("X", "x"), Chunk("Y", "y")]
        match = match_chunks(["A", "B"], chunks)
        assert match is not None
        assert match.recall == pytest.approx(0.5)
        assert match.precision == pytest.approx(1 / 3)
        assert match.matched == ("A",)
        assert match.missed == ("B",)
        assert match.relevant_ranks == (1,)
        assert match.first_hit_rank == 1
        assert match.considered == 3

    def test_k_cuts_the_list(self) -> None:
        chunks = [Chunk("x1", "1"), Chunk("x2", "2"), Chunk("x3", "3"), Chunk("A", "a")]
        full = match_chunks(["A"], chunks)
        cut = match_chunks(["A"], chunks, k=3)
        assert full is not None and cut is not None
        assert full.recall == 1.0 and full.first_hit_rank == 4
        assert cut.recall == 0.0 and cut.precision == 0.0 and cut.considered == 3
        assert cut.first_hit_rank is None

    def test_no_references_is_not_measurable(self) -> None:
        assert match_chunks([], [Chunk("A", "a")]) is None
        assert match_chunks(["  ", ""], [Chunk("A", "a")]) is None

    def test_duplicate_references_collapse_after_normalization(self) -> None:
        match = match_chunks(["Возврат 14 дней", "  возврат   14 ДНЕЙ "], [Chunk("", "возврат 14 дней")])
        assert match is not None
        assert match.matched == ("Возврат 14 дней",)
        assert match.recall == 1.0

    def test_empty_retrieval(self) -> None:
        match = match_chunks(["A"], [])
        assert match is not None
        assert match.recall == 0.0 and match.precision == 0.0 and match.considered == 0
        assert match.missed == ("A",)

    def test_one_chunk_matching_two_references_counts_once_in_precision(self) -> None:
        chunk = Chunk("", "Срок возврата 14 дней. Деньги возвращаются на карту за 5 дней.")
        match = match_chunks(["срок возврата 14 дней", "деньги возвращаются на карту"], [chunk], mode=MATCH_CONTAINS)
        assert match is not None
        assert match.recall == 1.0
        assert match.precision == 1.0
        assert match.relevant_ranks == (1,)

    def test_matched_and_missed_follow_reference_order(self) -> None:
        chunks = [Chunk("c", "c"), Chunk("a", "a")]
        match = match_chunks(["a", "b", "c", "d"], chunks)
        assert match is not None
        assert match.matched == ("a", "c")
        assert match.missed == ("b", "d")
        assert match.relevant_ranks == (1, 2)

    def test_rechunked_index_exact_loses_fact_contains_keeps_it(self) -> None:
        reference = "Возврат возможен в течение 14 дней"
        bigger_chunk = [Chunk("new-3", "Раздел 3. Возврат возможен в течение 14 дней. Раздел 4.")]
        assert match_chunks([reference], bigger_chunk, mode=MATCH_EXACT).recall == 0.0
        assert match_chunks([reference], bigger_chunk, mode=MATCH_CONTAINS).recall == 1.0

    def test_fact_split_between_chunks_is_lost(self) -> None:
        reference = "Возврат возможен в течение 14 дней"
        halves = [Chunk("n-1", "Раздел 3. Возврат возможен"), Chunk("n-2", "в течение 14 дней. Раздел 4.")]
        match = match_chunks([reference], halves, mode=MATCH_CONTAINS)
        assert match is not None and match.recall == 0.0

    def test_argument_validation(self) -> None:
        with pytest.raises(ValueError):
            match_chunks(["a"], [], k=0)
        with pytest.raises(ValueError):
            match_chunks([], [], mode="fuzzy")


@pytest.mark.unit
class TestChunkMetrics:
    def test_two_metrics_with_specs(self) -> None:
        recall, precision = chunk_metrics()
        assert isinstance(recall, Metric) and isinstance(precision, Metric)
        assert recall.name == METRIC_CHUNK_RECALL and precision.name == METRIC_CHUNK_PRECISION
        assert recall.spec.stage == "retrieval" and recall.spec.cost == "free"

    def test_recall_score_reason_and_passed(self) -> None:
        recall, _ = chunk_metrics()
        case = make_case(contexts=("kb-1", "kb-2"))
        result = make_result(chunks=chunk_dicts(("kb-1", "text"), ("kb-9", "other")))
        score = score_by_name(recall(case, result))[METRIC_CHUNK_RECALL]
        assert score.value == pytest.approx(0.5)
        assert score.passed is False  # порог 0.7
        assert "missed 1/2" in score.reason

    def test_no_reason_when_nothing_missed(self) -> None:
        recall, _ = chunk_metrics()
        score = score_by_name(recall(make_case(), make_result(chunks=chunk_dicts(("refund-14d", "t")))))[METRIC_CHUNK_RECALL]
        assert score.value == 1.0 and score.passed is True and score.reason == ""

    def test_precision_score(self) -> None:
        _, precision = chunk_metrics()
        result = make_result(chunks=chunk_dicts(("refund-14d", "t"), ("x", "t2"), ("y", "t3"), ("z", "t4")))
        score = score_by_name(precision(make_case(), result))[METRIC_CHUNK_PRECISION]
        assert score.value == pytest.approx(0.25)
        assert score.passed is False  # порог 0.3

    def test_not_measurable_returns_empty(self) -> None:
        recall, precision = chunk_metrics()
        no_key = make_result()  # система не сообщила найденные фрагменты
        assert tuple(recall(make_case(), no_key)) == ()
        assert tuple(precision(make_case(), no_key)) == ()
        no_refs = make_case(contexts=())
        assert tuple(recall(no_refs, make_result(chunks=chunk_dicts(("a", "b"))))) == ()

    def test_empty_retrieval_is_zero_not_missing(self) -> None:
        recall, precision = chunk_metrics()
        result = make_result(chunks=[])
        assert score_by_name(recall(make_case(), result))[METRIC_CHUNK_RECALL].value == 0.0
        assert score_by_name(precision(make_case(), result))[METRIC_CHUNK_PRECISION].value == 0.0

    def test_case_without_reference_answer_is_skipped_by_metric_gate(self) -> None:
        recall, _ = chunk_metrics()
        case = make_case(reference="")
        assert tuple(recall(case, make_result(chunks=chunk_dicts(("refund-14d", "t"))))) == ()

    def test_custom_thresholds_and_missing_threshold(self) -> None:
        recall, _ = chunk_metrics(thresholds={METRIC_CHUNK_RECALL: 0.4})
        result = make_result(chunks=chunk_dicts(("kb-1", "t")))
        case = make_case(contexts=("kb-1", "kb-2"))
        assert score_by_name(recall(case, result))[METRIC_CHUNK_RECALL].passed is True
        _, precision = chunk_metrics(thresholds={})
        assert score_by_name(precision(case, result))[METRIC_CHUNK_PRECISION].passed is None

    def test_k_and_mode_are_applied(self) -> None:
        result = make_result(chunks=chunk_dicts(("x", "text"), ("kb-1", "Раздел. Срок 14 дней. Конец.")))
        case = make_case(contexts=("срок 14 дней",))
        r_exact, _ = chunk_metrics()
        r_contains, _ = chunk_metrics(mode=MATCH_CONTAINS)
        r_k1, _ = chunk_metrics(k=1, mode=MATCH_CONTAINS)
        assert score_by_name(r_exact(case, result))[METRIC_CHUNK_RECALL].value == 0.0
        assert score_by_name(r_contains(case, result))[METRIC_CHUNK_RECALL].value == 1.0
        assert score_by_name(r_k1(case, result))[METRIC_CHUNK_RECALL].value == 0.0

    def test_invalid_arguments_fail_at_creation(self) -> None:
        with pytest.raises(ValueError):
            chunk_metrics(k=0)
        with pytest.raises(ValueError):
            chunk_metrics(mode="fuzzy")


GOOD = {
    METRIC_CHUNK_RECALL: 0.82,
    METRIC_CHUNK_PRECISION: 0.5,
    METRIC_FAITHFULNESS: 0.91,
    METRIC_ANSWER_RELEVANCY: 0.88,
}


@pytest.mark.unit
class TestDiagnose:
    def test_healthy(self) -> None:
        d = diagnose(GOOD)
        assert d.verdict == VERDICT_HEALTHY
        assert d.component == COMPONENT_NONE
        assert d.low == () and d.missing == ()
        assert d.action == ACTIONS[VERDICT_HEALTHY]

    def test_story_recall_drop_after_chunking_change(self) -> None:
        before = diagnose({**GOOD, METRIC_CHUNK_RECALL: 0.82})
        after = diagnose({**GOOD, METRIC_CHUNK_RECALL: 0.55, METRIC_FAITHFULNESS: 0.90})
        assert before.verdict == VERDICT_HEALTHY
        assert after.verdict == VERDICT_RETRIEVAL_MISS
        assert after.component == COMPONENT_RETRIEVAL
        assert after.low == (METRIC_CHUNK_RECALL,)

    def test_low_recall_wins_even_if_generation_also_looks_bad(self) -> None:
        d = diagnose({**GOOD, METRIC_CHUNK_RECALL: 0.3, METRIC_FAITHFULNESS: 0.4, METRIC_ANSWER_RELEVANCY: 0.2})
        assert d.verdict == VERDICT_RETRIEVAL_MISS
        assert d.low == (METRIC_CHUNK_RECALL, METRIC_FAITHFULNESS, METRIC_ANSWER_RELEVANCY)

    def test_low_recall_is_enough_without_generation_metrics(self) -> None:
        d = diagnose({METRIC_CONTEXT_RECALL: 0.4})
        assert d.verdict == VERDICT_RETRIEVAL_MISS
        assert d.missing == ("precision", "faithfulness", "relevancy")

    def test_unfaithful_generation(self) -> None:
        d = diagnose({**GOOD, METRIC_FAITHFULNESS: 0.6})
        assert d.verdict == VERDICT_UNFAITHFUL
        assert d.component == COMPONENT_GENERATION

    def test_noise_in_retrieval(self) -> None:
        d = diagnose({**GOOD, METRIC_CHUNK_PRECISION: 0.1})
        assert d.verdict == VERDICT_RETRIEVAL_NOISE
        assert d.component == COMPONENT_RETRIEVAL

    def test_mixed_when_noise_and_unfaithful(self) -> None:
        d = diagnose({**GOOD, METRIC_CHUNK_PRECISION: 0.1, METRIC_FAITHFULNESS: 0.5})
        assert d.verdict == VERDICT_MIXED
        assert d.component == COMPONENT_BOTH
        assert d.low == (METRIC_CHUNK_PRECISION, METRIC_FAITHFULNESS)

    def test_offtopic_answer(self) -> None:
        d = diagnose({**GOOD, METRIC_ANSWER_RELEVANCY: 0.4})
        assert d.verdict == VERDICT_OFFTOPIC
        assert d.component == COMPONENT_GENERATION

    def test_noise_has_priority_over_offtopic(self) -> None:
        d = diagnose({**GOOD, METRIC_CHUNK_PRECISION: 0.1, METRIC_ANSWER_RELEVANCY: 0.4})
        assert d.verdict == VERDICT_RETRIEVAL_NOISE

    def test_insufficient_without_recall(self) -> None:
        d = diagnose({METRIC_FAITHFULNESS: 0.5, METRIC_ANSWER_RELEVANCY: 0.9})
        assert d.verdict == VERDICT_INSUFFICIENT
        assert d.component == COMPONENT_UNKNOWN
        assert d.missing[0] == "recall"

    def test_insufficient_without_faithfulness(self) -> None:
        d = diagnose({METRIC_CHUNK_RECALL: 0.9})
        assert d.verdict == VERDICT_INSUFFICIENT
        assert "faithfulness" in d.missing

    def test_missing_precision_does_not_block(self) -> None:
        d = diagnose({METRIC_CHUNK_RECALL: 0.9, METRIC_FAITHFULNESS: 0.9})
        assert d.verdict == VERDICT_HEALTHY
        assert set(d.missing) == {"precision", "relevancy"}

    def test_deterministic_metric_has_priority_over_llm_metric(self) -> None:
        d = diagnose({**GOOD, METRIC_CHUNK_RECALL: 0.9, METRIC_CONTEXT_RECALL: 0.1})
        assert d.verdict == VERDICT_HEALTHY
        d2 = diagnose({METRIC_CONTEXT_RECALL: 0.9, METRIC_FAITHFULNESS: 0.9, METRIC_CONTEXT_PRECISION: 0.2})
        assert d2.verdict == VERDICT_RETRIEVAL_NOISE
        assert d2.low == (METRIC_CONTEXT_PRECISION,)

    def test_threshold_is_strict_and_configurable(self) -> None:
        assert diagnose({**GOOD, METRIC_CHUNK_RECALL: 0.7}).verdict == VERDICT_HEALTHY
        assert diagnose({**GOOD, METRIC_CHUNK_RECALL: 0.69}).verdict == VERDICT_RETRIEVAL_MISS
        strict = {**DEFAULT_THRESHOLDS, METRIC_CHUNK_RECALL: 0.9}
        assert diagnose(GOOD, strict).verdict == VERDICT_RETRIEVAL_MISS

    def test_none_and_nan_are_missing(self) -> None:
        d = diagnose({METRIC_CHUNK_RECALL: None, METRIC_CONTEXT_RECALL: math.nan, METRIC_FAITHFULNESS: 0.9})
        assert d.verdict == VERDICT_INSUFFICIENT
        assert "recall" in d.missing

    def test_every_verdict_has_action_and_component(self) -> None:
        verdicts = {
            diagnose(GOOD).verdict, diagnose({**GOOD, METRIC_CHUNK_RECALL: 0.1}).verdict,
            diagnose({**GOOD, METRIC_CHUNK_PRECISION: 0.0}).verdict,
            diagnose({**GOOD, METRIC_FAITHFULNESS: 0.1}).verdict,
            diagnose({**GOOD, METRIC_ANSWER_RELEVANCY: 0.1}).verdict,
            diagnose({**GOOD, METRIC_CHUNK_PRECISION: 0.0, METRIC_FAITHFULNESS: 0.1}).verdict,
            diagnose({}).verdict,
        }
        assert len(verdicts) == 7
        assert all(ACTIONS[v] for v in verdicts)


def run_of(results: Sequence[CaseResult]) -> EvalRun:
    return EvalRun("r1", SystemVersion("p1", "m1", "idx-1"), "ds-1", tuple(results))


def scored(case_id: str, **values: float) -> CaseResult:
    return CaseResult(case_id, output="x", scores=tuple(MetricScore(k, v) for k, v in values.items()))


@pytest.mark.unit
class TestDiagnoseRun:
    def test_diagnose_run_uses_metric_means(self) -> None:
        run = run_of([
            scored("a", chunk_recall=1.0, faithfulness=0.9),
            scored("b", chunk_recall=0.2, faithfulness=0.9),
            scored("c", chunk_recall=0.3, faithfulness=0.9),
        ])
        d = diagnose_run(run)
        assert d.verdict == VERDICT_RETRIEVAL_MISS  # среднее 0.5 < 0.7
        assert d.low == (METRIC_CHUNK_RECALL,)

    def test_breakdown_counts_cases_and_sorts(self) -> None:
        run = run_of([
            scored("a", chunk_recall=1.0, faithfulness=0.9),
            scored("b", chunk_recall=0.0, faithfulness=0.9),
            scored("c", chunk_recall=0.0, faithfulness=0.2),
            scored("d", chunk_recall=1.0, faithfulness=0.2),
            scored("e", chunk_recall=1.0, faithfulness=0.95),
            CaseResult("f", error="timeout"),
            scored("g", faithfulness=0.9),
        ])
        breakdown = diagnosis_breakdown(run)
        assert breakdown == {
            VERDICT_HEALTHY: 2,
            VERDICT_RETRIEVAL_MISS: 2,
            VERDICT_UNFAITHFUL: 1,
            VERDICT_INSUFFICIENT: 1,
        }
        # порядок: по убыванию числа кейсов, при равенстве — по имени вердикта
        assert list(breakdown) == [VERDICT_HEALTHY, VERDICT_RETRIEVAL_MISS, VERDICT_UNFAITHFUL, VERDICT_INSUFFICIENT]

    def test_breakdown_of_empty_run(self) -> None:
        assert diagnosis_breakdown(run_of([])) == {}


# ----------------------------------------------------------------------------------------------
# Упражнение 2
# ----------------------------------------------------------------------------------------------

FULL_CHUNKS = chunk_dicts(("refund-14d", "Возврат 14 дней"), ("x", "Прочее"))


@pytest.mark.unit
class TestMetricSetInit:
    def test_validation(self) -> None:
        with pytest.raises(ValueError):
            RagMetricSet(FakeBackend(), metrics=())
        with pytest.raises(ValueError):
            RagMetricSet(FakeBackend(), metrics=(METRIC_FAITHFULNESS, METRIC_FAITHFULNESS))
        with pytest.raises(ValueError):
            RagMetricSet(FakeBackend(), metrics=("chunk_recall",))
        with pytest.raises(ValueError):
            RagMetricSet(FakeBackend(), k=0)


@pytest.mark.unit
class TestRequested:
    def test_all_when_sample_is_complete(self) -> None:
        ms = RagMetricSet(FakeBackend())
        sample = build_sample(make_case(), make_result(chunks=FULL_CHUNKS))
        assert ms.requested(sample) == LLM_METRICS

    def test_no_contexts_drops_context_metrics(self) -> None:
        ms = RagMetricSet(FakeBackend())
        sample = build_sample(make_case(), make_result(chunks=[]))
        assert ms.requested(sample) == (METRIC_ANSWER_RELEVANCY,)

    def test_no_reference_drops_reference_metrics(self) -> None:
        ms = RagMetricSet(FakeBackend())
        sample = build_sample(make_case(reference=""), make_result(chunks=FULL_CHUNKS))
        assert ms.requested(sample) == (METRIC_FAITHFULNESS, METRIC_ANSWER_RELEVANCY)

    def test_respects_configured_subset_and_order(self) -> None:
        ms = RagMetricSet(FakeBackend(), metrics=(METRIC_CONTEXT_RECALL, METRIC_FAITHFULNESS))
        sample = build_sample(make_case(), make_result(chunks=FULL_CHUNKS))
        assert ms.requested(sample) == (METRIC_CONTEXT_RECALL, METRIC_FAITHFULNESS)


@pytest.mark.unit
class TestMetricSetScoring:
    def test_one_backend_call_for_four_metrics(self) -> None:
        backend = FakeBackend({
            METRIC_FAITHFULNESS: 0.9, METRIC_ANSWER_RELEVANCY: 0.7,
            METRIC_CONTEXT_PRECISION: 0.8, METRIC_CONTEXT_RECALL: 0.5,
        })
        ms = RagMetricSet(backend)
        out = run_metrics(ms, make_case(), make_result(chunks=FULL_CHUNKS))
        assert len(backend.calls) == 1
        assert backend.calls[0][1] == LLM_METRICS
        assert {k: v.value for k, v in out.items()} == {
            METRIC_FAITHFULNESS: 0.9, METRIC_ANSWER_RELEVANCY: 0.7,
            METRIC_CONTEXT_PRECISION: 0.8, METRIC_CONTEXT_RECALL: 0.5,
        }
        assert out[METRIC_FAITHFULNESS].passed is True      # 0.9 >= 0.85
        assert out[METRIC_ANSWER_RELEVANCY].passed is False  # 0.7 < 0.8
        assert out[METRIC_CONTEXT_RECALL].passed is False    # 0.5 < 0.7

    def test_backend_receives_sample_built_from_case_and_result(self) -> None:
        backend = FakeBackend()
        ms = RagMetricSet(backend)
        case = make_case(contexts=("refund-14d", "refund-5d"))
        run_metrics(ms, case, make_result(chunks=FULL_CHUNKS))
        sample = backend.calls[0][0]
        assert sample.question == case.input
        assert sample.answer.startswith("Возврат возможен")
        assert sample.contexts == ("Возврат 14 дней", "Прочее")
        assert sample.reference == case.reference_answer
        assert sample.reference_contexts == ("refund-14d", "refund-5d")

    def test_k_truncates_contexts(self) -> None:
        backend = FakeBackend()
        ms = RagMetricSet(backend, k=1)
        run_metrics(ms, make_case(), make_result(chunks=FULL_CHUNKS))
        assert backend.calls[0][0].contexts == ("Возврат 14 дней",)

    def test_case_without_reference_answer_requests_only_two_metrics(self) -> None:
        backend = FakeBackend()
        ms = RagMetricSet(backend)
        out = run_metrics(ms, make_case(reference=""), make_result(chunks=FULL_CHUNKS))
        assert backend.calls[0][1] == (METRIC_FAITHFULNESS, METRIC_ANSWER_RELEVANCY)
        assert set(out) == {METRIC_FAITHFULNESS, METRIC_ANSWER_RELEVANCY}

    def test_retrieval_not_observed_skips_context_metrics(self) -> None:
        backend = FakeBackend()
        ms = RagMetricSet(backend)
        out = run_metrics(ms, make_case(), make_result())  # нет ключа с фрагментами
        assert set(out) == {METRIC_ANSWER_RELEVANCY}
        assert backend.calls[0][1] == (METRIC_ANSWER_RELEVANCY,)

    def test_empty_retrieval_gives_zero_recall_without_backend(self) -> None:
        backend = FakeBackend()
        ms = RagMetricSet(backend)
        out = run_metrics(ms, make_case(), make_result(chunks=[]))
        assert out[METRIC_CONTEXT_RECALL].value == 0.0
        assert out[METRIC_CONTEXT_RECALL].passed is False
        assert out[METRIC_CONTEXT_RECALL].reason
        assert METRIC_FAITHFULNESS not in out and METRIC_CONTEXT_PRECISION not in out
        assert backend.calls[0][1] == (METRIC_ANSWER_RELEVANCY,)

    def test_nothing_to_request_means_no_backend_call(self) -> None:
        backend = FakeBackend()
        ms = RagMetricSet(backend, metrics=(METRIC_FAITHFULNESS,))
        assert run_metrics(ms, make_case(), make_result(chunks=[])) == {}
        assert backend.calls == []

    def test_metric_error_becomes_exception_others_survive(self) -> None:
        backend = FakeBackend(errors={METRIC_FAITHFULNESS: "NaN: no parsable answer"})
        ms = RagMetricSet(backend)
        case, result = make_case(), make_result(chunks=FULL_CHUNKS)
        by_name = {m.name: m for m in ms.metrics()}
        with pytest.raises(RagBackendError, match="faithfulness"):
            by_name[METRIC_FAITHFULNESS](case, result)
        assert score_by_name(by_name[METRIC_CONTEXT_RECALL](case, result))[METRIC_CONTEXT_RECALL].value == 0.9
        assert len(backend.calls) == 1

    def test_backend_exception_is_one_attempt_and_every_metric_fails(self) -> None:
        backend = FakeBackend(raises=TimeoutError("judge timeout"))
        ms = RagMetricSet(backend)
        case, result = make_case(), make_result(chunks=FULL_CHUNKS)
        for metric in ms.metrics():
            with pytest.raises(RagBackendError, match="TimeoutError"):
                metric(case, result)
        assert len(backend.calls) == 1

    @pytest.mark.parametrize("bad", [1.5, -0.1, math.nan])
    def test_out_of_range_score_is_rejected(self, bad: float) -> None:
        backend = FakeBackend({**{m: 0.9 for m in LLM_METRICS}, METRIC_ANSWER_RELEVANCY: bad})
        ms = RagMetricSet(backend)
        by_name = {m.name: m for m in ms.metrics()}
        with pytest.raises(RagBackendError, match="answer_relevancy"):
            by_name[METRIC_ANSWER_RELEVANCY](make_case(), make_result(chunks=FULL_CHUNKS))

    def test_missing_score_is_rejected(self) -> None:
        backend = FakeBackend({METRIC_FAITHFULNESS: 0.9})
        ms = RagMetricSet(backend)
        by_name = {m.name: m for m in ms.metrics()}
        with pytest.raises(RagBackendError, match="no score"):
            by_name[METRIC_CONTEXT_RECALL](make_case(), make_result(chunks=FULL_CHUNKS))

    def test_thresholds_are_configurable(self) -> None:
        ms = RagMetricSet(FakeBackend(), thresholds={METRIC_FAITHFULNESS: 0.95})
        out = run_metrics(ms, make_case(), make_result(chunks=FULL_CHUNKS))
        assert out[METRIC_FAITHFULNESS].passed is False
        assert out[METRIC_ANSWER_RELEVANCY].passed is None

    def test_score_equal_to_threshold_passes(self) -> None:
        ms = RagMetricSet(FakeBackend({m: 0.9 for m in LLM_METRICS}), thresholds={METRIC_FAITHFULNESS: 0.9})
        out = run_metrics(ms, make_case(), make_result(chunks=FULL_CHUNKS))
        assert out[METRIC_FAITHFULNESS].passed is True

    def test_metric_specs_come_from_rag_specs(self) -> None:
        metrics = RagMetricSet(FakeBackend()).metrics()
        assert [m.name for m in metrics] == list(LLM_METRICS)
        assert metrics[0].spec.needs_reference is False
        assert metrics[3].spec.needs_reference is True
        assert metrics[3].spec.stage == "retrieval"

    def test_repeat_of_same_sample_hits_memo(self) -> None:
        backend = FakeBackend()
        ms = RagMetricSet(backend)
        case, result = make_case(), make_result(chunks=FULL_CHUNKS)
        run_metrics(ms, case, result)
        run_metrics(ms, case, result)
        assert len(backend.calls) == 1
        assert ms.cost_summary().backend_calls == 1
        assert ms.cost_summary().total_rub == pytest.approx(1.5)

    def test_changed_answer_is_a_new_backend_call(self) -> None:
        backend = FakeBackend()
        ms = RagMetricSet(backend)
        case = make_case()
        run_metrics(ms, case, make_result(chunks=FULL_CHUNKS))
        run_metrics(ms, case, make_result(output="Другой ответ", chunks=FULL_CHUNKS))
        assert len(backend.calls) == 2


@pytest.mark.unit
class TestCostSummary:
    def test_empty(self) -> None:
        summary = RagMetricSet(FakeBackend()).cost_summary()
        assert summary.total_rub == 0.0 and summary.backend_calls == 0 and dict(summary.per_case) == {}

    def test_failed_calls_still_cost_money(self) -> None:
        backend = FakeBackend(errors={m: "boom" for m in LLM_METRICS}, cost_rub=2.0)
        ms = RagMetricSet(backend)
        for metric in ms.metrics():
            with pytest.raises(RagBackendError):
                metric(make_case(), make_result(chunks=FULL_CHUNKS))
        assert ms.cost_summary().total_rub == pytest.approx(2.0)

    def test_totals_and_per_case(self) -> None:
        ms = RagMetricSet(FakeBackend(cost_rub=1.5))
        for cid in ("a", "b", "c"):
            run_metrics(ms, make_case(cid), make_result(cid, chunks=FULL_CHUNKS))
        summary = ms.cost_summary()
        assert summary.backend_calls == 3
        assert summary.total_rub == pytest.approx(4.5)
        assert summary.input_tokens == 3000 and summary.output_tokens == 300
        assert set(summary.per_case) == {"a", "b", "c"}
        assert summary.per_case["b"].cost_rub == pytest.approx(1.5)
        assert summary.per_case["b"].input_tokens == 1000


class FakeSystem:
    """Async-система для EvalRunner: ответ и найденные фрагменты зависят от кейса."""

    def __init__(self, chunks_by_case: dict[str, list[dict[str, str]]]) -> None:
        self.chunks_by_case = chunks_by_case

    async def __call__(self, case: EvalCase) -> SystemOutput:
        return SystemOutput(
            text="Возврат возможен в течение 14 дней.",
            metadata={CHUNKS_KEY: self.chunks_by_case.get(case.case_id, [])},
        )


@pytest.mark.unit
class TestRunnerIntegration:
    def test_scorers_work_inside_eval_runner_and_failures_land_in_error(self) -> None:
        backend = FakeBackend(errors={METRIC_FAITHFULNESS: "NaN"})
        ms = RagMetricSet(backend)
        recall, precision = chunk_metrics()
        runner = EvalRunner(
            FakeSystem({"a": FULL_CHUNKS, "b": FULL_CHUNKS}),
            SystemVersion("p1", "m1", "idx-1"),
            scorers=[recall, precision, *ms.metrics()],
        )
        cases = [make_case("a"), make_case("b")]
        run = asyncio.run(runner.run(cases, dataset_version="ds-1"))
        assert len(run.results) == 2
        first = run.results[0]
        assert "scorer faithfulness" in first.error
        assert first.score(METRIC_CHUNK_RECALL) == 1.0
        assert first.score(METRIC_CONTEXT_RECALL) == 0.9
        assert first.score(METRIC_CHUNK_PRECISION) == 0.5
        assert not first.passed  # ошибка измерения — не успех
        assert len(backend.calls) == 2

    def test_full_pipeline_stamp_and_report(self) -> None:
        backend = FakeBackend()
        ms = RagMetricSet(backend)
        registry = MetricRegistry()
        names = register_rag_metrics(registry, ms)
        assert names == [METRIC_CHUNK_RECALL, METRIC_CHUNK_PRECISION, *LLM_METRICS]
        runner = EvalRunner(
            FakeSystem({"a": FULL_CHUNKS, "b": FULL_CHUNKS}),
            SystemVersion("p1", "m1", "idx-1"),
            scorers=[registry.get(n) for n in names],
        )
        cases = [make_case("a", slices={"intent": "refund"}), make_case("b", slices={"intent": "refund"})]
        run = stamp_run(asyncio.run(runner.run(cases, dataset_version="ds-1")), ms)
        report = rag_slice_report(run, cases, ("intent",), min_cases=2)
        assert report.cost_rub == pytest.approx(3.0)
        assert report.metrics_versions == (VERSION.label(),)
        assert report.get("intent", "refund").diagnosis.verdict == VERDICT_HEALTHY


@pytest.mark.unit
class TestRegistry:
    def test_register_chunk_metrics_only(self) -> None:
        registry = MetricRegistry()
        assert register_rag_metrics(registry) == [METRIC_CHUNK_RECALL, METRIC_CHUNK_PRECISION]
        assert registry.names() == [METRIC_CHUNK_RECALL, METRIC_CHUNK_PRECISION]

    def test_register_all_and_select_by_stage(self) -> None:
        registry = MetricRegistry()
        register_rag_metrics(registry, RagMetricSet(FakeBackend()))
        assert len(registry) == 6
        retrieval = {m.name for m in registry.select(stages=["retrieval"])}
        assert retrieval == {METRIC_CHUNK_RECALL, METRIC_CHUNK_PRECISION, METRIC_CONTEXT_PRECISION, METRIC_CONTEXT_RECALL}
        online = {m.name for m in registry.select(needs_reference=False)}
        assert online == {METRIC_FAITHFULNESS, METRIC_ANSWER_RELEVANCY}

    def test_double_registration_fails(self) -> None:
        registry = MetricRegistry()
        register_rag_metrics(registry)
        with pytest.raises(ValueError):
            register_rag_metrics(registry)


def stamped(case_id: str, label: str, cost: float = 1.0) -> CaseResult:
    return make_result(case_id, metadata={META_VERSION: label, META_COST_RUB: cost})


@pytest.mark.unit
class TestStampRun:
    def test_metadata_is_added_for_scored_cases_only(self) -> None:
        backend = FakeBackend(cost_rub=2.0)
        ms = RagMetricSet(backend)
        cases = [make_case("a"), make_case("b"), make_case("c")]
        results = [
            make_result("a", chunks=FULL_CHUNKS),
            make_result("b", chunks=FULL_CHUNKS),
            make_result("c", output="", error="timeout"),  # система упала: оценивать нечего
        ]
        for case, result in zip(cases, results):
            if not result.error:
                run_metrics(ms, case, result)
        run = run_of(results)
        out = stamp_run(run, ms)
        by_id = {r.case_id: r for r in out.results}
        assert by_id["a"].metadata[META_VERSION] == VERSION.label()
        assert by_id["a"].metadata[META_COST_RUB] == pytest.approx(2.0)
        assert by_id["a"].metadata[META_INPUT_TOKENS] == 1000
        assert by_id["a"].metadata[META_OUTPUT_TOKENS] == 100
        assert META_VERSION not in by_id["c"].metadata
        assert by_id["a"].metadata[CHUNKS_KEY] == FULL_CHUNKS  # прежняя metadata сохранена
        assert run_cost_rub(out) == pytest.approx(4.0)
        assert run_metrics_versions(out) == frozenset({VERSION.label()})

    def test_source_run_is_not_mutated(self) -> None:
        ms = RagMetricSet(FakeBackend())
        result = make_result("a", chunks=FULL_CHUNKS)
        run_metrics(ms, make_case("a"), result)
        run = run_of([result])
        out = stamp_run(run, ms)
        assert META_VERSION not in run.results[0].metadata
        assert out is not run and out.run_id == run.run_id and out.dataset_version == run.dataset_version

    def test_scores_and_order_are_preserved(self) -> None:
        ms = RagMetricSet(FakeBackend())
        r1 = make_result("a", chunks=FULL_CHUNKS, scores=[MetricScore("m", 0.5)])
        r2 = make_result("b", chunks=FULL_CHUNKS)
        run_metrics(ms, make_case("b"), r2)
        out = stamp_run(run_of([r1, r2]), ms)
        assert [r.case_id for r in out.results] == ["a", "b"]
        assert out.results[0] == r1
        assert out.results[0].score("m") == 0.5

    def test_no_calls_means_unchanged(self) -> None:
        run = run_of([make_result("a")])
        assert stamp_run(run, RagMetricSet(FakeBackend())).results == run.results


@pytest.mark.unit
class TestAssertComparable:
    def test_same_version(self) -> None:
        a, b = run_of([stamped("a", "v1")]), run_of([stamped("a", "v1"), stamped("b", "v1")])
        assert assert_comparable(a, b) == "v1"

    def test_different_versions(self) -> None:
        with pytest.raises(IncomparableRunsError, match="v1") as info:
            assert_comparable(run_of([stamped("a", "v1")]), run_of([stamped("a", "v2")]))
        assert "v2" in str(info.value)

    def test_unstamped_run(self) -> None:
        with pytest.raises(IncomparableRunsError):
            assert_comparable(run_of([make_result("a")]), run_of([stamped("a", "v1")]))
        with pytest.raises(IncomparableRunsError):
            assert_comparable(run_of([stamped("a", "v1")]), run_of([make_result("a")]))

    def test_mixed_versions_inside_one_run(self) -> None:
        mixed = run_of([stamped("a", "v1"), stamped("b", "v2")])
        with pytest.raises(IncomparableRunsError):
            assert_comparable(mixed, mixed)

    def test_partially_stamped_run_is_ok_if_labels_agree(self) -> None:
        part = run_of([stamped("a", "v1"), make_result("b", error="timeout")])
        assert assert_comparable(part, run_of([stamped("a", "v1")])) == "v1"


def case_with(case_id: str, intent: str, risk: str) -> EvalCase:
    return make_case(case_id, slices={"intent": intent, "risk": risk})


def scored_result(case_id: str, label: str, **values: float) -> CaseResult:
    return CaseResult(
        case_id,
        output="x",
        scores=tuple(MetricScore(k, v) for k, v in values.items()),
        metadata={META_VERSION: label, META_COST_RUB: 0.5},
    )


@pytest.mark.unit
class TestSliceReport:
    def setup_method(self) -> None:
        good = dict(chunk_recall=0.9, faithfulness=0.95, answer_relevancy=0.9)
        bad = dict(chunk_recall=0.3, faithfulness=0.95, answer_relevancy=0.9)
        self.cases = (
            [case_with(f"r{i}", "refund", "high") for i in range(4)]
            + [case_with(f"t{i}", "tariff", "medium") for i in range(3)]
            + [case_with("f0", "faq", "low")]
        )
        results = (
            [scored_result(f"r{i}", "L1", **bad) for i in range(4)]
            + [scored_result(f"t{i}", "L1", **good) for i in range(3)]
            + [scored_result("f0", "L1", chunk_recall=0.1, faithfulness=0.95)]
        )
        self.run = run_of(results)

    def test_diagnosis_per_slice(self) -> None:
        report = rag_slice_report(self.run, self.cases, ("intent", "risk"), min_cases=3)
        assert report.get("intent", "refund").diagnosis.verdict == VERDICT_RETRIEVAL_MISS
        assert report.get("intent", "tariff").diagnosis.verdict == VERDICT_HEALTHY
        assert report.get("risk", "high").diagnosis.verdict == VERDICT_RETRIEVAL_MISS
        assert report.get("intent", "refund").n == 4
        assert report.get("intent", "nothing") is None
        dims = [s.dimension for s in report.slices]
        assert dims == sorted(dims, key=("intent", "risk").index)  # сначала все intent, затем все risk

    def test_overall_hides_what_slices_show(self) -> None:
        report = rag_slice_report(self.run, self.cases, ("intent",), min_cases=3)
        # chunk_recall в среднем: (4*0.3 + 3*0.9 + 0.1) / 8 = 0.5 -> общий диагноз тоже плохой, но срез tariff здоров
        assert report.overall.n == 8
        assert report.overall.metric_means[METRIC_CHUNK_RECALL] == pytest.approx(0.5)
        assert report.get("intent", "tariff").diagnosis.verdict == VERDICT_HEALTHY

    def test_problem_slices_only_reliable_by_default(self) -> None:
        report = rag_slice_report(self.run, self.cases, ("intent",), min_cases=3)
        assert [(s.value, s.n) for s in report.problem_slices()] == [("refund", 4)]
        assert [s.value for s in report.problem_slices(include_unreliable=True)] == ["refund", "faq"]
        faq = report.get("intent", "faq")
        assert faq.reliable is False and faq.diagnosis.verdict == VERDICT_RETRIEVAL_MISS

    def test_version_and_cost_come_from_run(self) -> None:
        report = rag_slice_report(self.run, self.cases, ("intent",), min_cases=3)
        assert report.metrics_versions == ("L1",)
        assert report.cost_rub == pytest.approx(4.0)
        assert report.min_cases == 3

    def test_insufficient_slice_is_not_a_problem(self) -> None:
        run = run_of([scored_result("r0", "L1", answer_relevancy=0.9)])
        report = rag_slice_report(run, [case_with("r0", "refund", "high")], ("intent",), min_cases=1)
        assert report.get("intent", "refund").diagnosis.verdict == VERDICT_INSUFFICIENT
        assert report.problem_slices() == []

    def test_unknown_result_is_an_error_like_in_slice_report(self) -> None:
        with pytest.raises(ValueError):
            rag_slice_report(self.run, self.cases[:2], ("intent",))


# ----------------------------------------------------------------------------------------------
# Готовые адаптеры бэкендов (код выдан в скелете, тесты — для проверки контракта)
# ----------------------------------------------------------------------------------------------


class FakeRagasEvaluator:
    def __init__(self, report: Any = None, raises: Exception | None = None) -> None:
        self.report = report
        self.raises = raises
        self.seen: dict[str, Any] = {}

    def run(self, retriever: Any, generator: Any) -> Any:
        self.seen["chunks"] = retriever.retrieve("q", top_k=1)
        self.seen["answer"] = generator.generate("q", [])
        if self.raises:
            raise self.raises
        return self.report


def ragas_report(**kw: float) -> SimpleNamespace:
    base = dict(faithfulness=0.9, answer_relevancy=0.8, context_precision=0.7, context_recall=0.6)
    return SimpleNamespace(**{**base, **kw})


SAMPLE = RagSample("q?", "ответ", ("c1", "c2", "c3"), "эталон", ("e1",))


@pytest.mark.unit
class TestRagasBackend:
    def test_scores_cost_and_replay(self) -> None:
        evaluator = FakeRagasEvaluator(ragas_report())
        records: list[list[GoldenRecord]] = []

        def factory(recs: list[GoldenRecord]) -> FakeRagasEvaluator:
            records.append(recs)
            return evaluator

        backend = RagasBackend(factory, version=VERSION, price_per_call_rub=0.25)
        out = backend.score(SAMPLE, (METRIC_FAITHFULNESS, METRIC_CONTEXT_RECALL))
        assert out.scores == {METRIC_FAITHFULNESS: 0.9, METRIC_CONTEXT_RECALL: 0.6}
        assert out.errors == {}
        assert out.cost_rub == pytest.approx(0.25 * estimate_calls(LLM_METRICS, 3))
        assert records[0][0].question == "q?" and records[0][0].reference_contexts == ["e1"]
        assert [c["text"] for c in evaluator.seen["chunks"]] == ["c1", "c2", "c3"]  # top_k игнорируется
        assert evaluator.seen["answer"] == "ответ"
        assert backend.version is VERSION

    def test_nan_missing_and_exception(self) -> None:
        nan_backend = RagasBackend(lambda r: FakeRagasEvaluator(ragas_report(faithfulness=math.nan)), version=VERSION)
        out = nan_backend.score(SAMPLE, (METRIC_FAITHFULNESS, METRIC_ANSWER_RELEVANCY))
        assert METRIC_FAITHFULNESS in out.errors and out.scores == {METRIC_ANSWER_RELEVANCY: 0.8}
        gone = RagasBackend(lambda r: FakeRagasEvaluator(SimpleNamespace()), version=VERSION)
        assert METRIC_FAITHFULNESS in gone.score(SAMPLE, (METRIC_FAITHFULNESS,)).errors
        boom = RagasBackend(lambda r: FakeRagasEvaluator(raises=RuntimeError("rate limit")), version=VERSION)
        out = boom.score(SAMPLE, (METRIC_FAITHFULNESS, METRIC_CONTEXT_RECALL))
        assert set(out.errors) == {METRIC_FAITHFULNESS, METRIC_CONTEXT_RECALL}
        assert "RuntimeError" in out.errors[METRIC_FAITHFULNESS] and out.scores == {}

    def test_negative_price(self) -> None:
        with pytest.raises(ValueError):
            RagasBackend(lambda r: None, version=VERSION, price_per_call_rub=-1)


@dataclass
class FakeCriterionScore:
    criterion: str
    normalized: float


@dataclass
class FakeVerdict:
    ok: bool = True
    scores: tuple[FakeCriterionScore, ...] = ()
    input_tokens: int = 2000
    output_tokens: int = 200
    error: str = "invalid_verdict: not json"

    def error_message(self) -> str:
        return "" if self.ok else self.error


@dataclass
class FakeJudge:
    verdict: FakeVerdict = field(default_factory=FakeVerdict)
    raises: Exception | None = None
    calls: list[tuple[Any, ...]] = field(default_factory=list)
    version: Any = field(default_factory=lambda: SimpleNamespace(label=lambda: "judge-2026-01|j3|rag@1#abc"))

    def evaluate(self, case: Any, answer: str, context: Sequence[str] = (), reference: str = "") -> FakeVerdict:
        self.calls.append((case, answer, tuple(context), reference))
        if self.raises:
            raise self.raises
        return self.verdict


@pytest.mark.unit
class TestJudgeBackend:
    def test_maps_criteria_and_prices_tokens(self) -> None:
        judge = FakeJudge(FakeVerdict(scores=(FakeCriterionScore("faithfulness", 1.0), FakeCriterionScore("grounding", 0.5))))
        backend = JudgeBackend(
            judge, criteria_map={"grounding": METRIC_CONTEXT_PRECISION},
            price_fn=lambda i, o: i * 0.0001 + o * 0.0004,
        )
        out = backend.score(SAMPLE, (METRIC_FAITHFULNESS, METRIC_CONTEXT_PRECISION, METRIC_ANSWER_RELEVANCY))
        assert out.scores == {METRIC_FAITHFULNESS: 1.0, METRIC_CONTEXT_PRECISION: 0.5}
        assert set(out.errors) == {METRIC_ANSWER_RELEVANCY}
        assert out.cost_rub == pytest.approx(0.28)
        assert (out.input_tokens, out.output_tokens) == (2000, 200)
        assert judge.calls == [("q?", "ответ", ("c1", "c2", "c3"), "эталон")]

    def test_invalid_verdict_keeps_cost_and_fails_all(self) -> None:
        backend = JudgeBackend(FakeJudge(FakeVerdict(ok=False)), price_fn=lambda i, o: 1.0)
        out = backend.score(SAMPLE, (METRIC_FAITHFULNESS, METRIC_ANSWER_RELEVANCY))
        assert set(out.errors) == {METRIC_FAITHFULNESS, METRIC_ANSWER_RELEVANCY}
        assert "invalid_verdict" in out.errors[METRIC_FAITHFULNESS]
        assert out.cost_rub == 1.0

    def test_judge_exception(self) -> None:
        out = JudgeBackend(FakeJudge(raises=ConnectionError("down"))).score(SAMPLE, (METRIC_FAITHFULNESS,))
        assert "ConnectionError" in out.errors[METRIC_FAITHFULNESS]

    def test_version_comes_from_judge(self) -> None:
        version = JudgeBackend(FakeJudge()).version
        assert version.backend == "judge"
        assert "judge-2026-01|j3" in version.label()


@pytest.mark.unit
class TestVersionAndHelpers:
    def test_label_and_fingerprint(self) -> None:
        assert VERSION.label() == "fake@1.0|judge=judge-2026-01|emb=emb-small"
        other = replace(VERSION, judge_model="judge-2026-06")
        assert other.label() != VERSION.label()
        assert len(VERSION.fingerprint()) == 12 and other.fingerprint() != VERSION.fingerprint()

    def test_estimate_calls(self) -> None:
        assert estimate_calls(LLM_METRICS, 5) == 2 + 1 + 5 + 1
        assert estimate_calls((METRIC_FAITHFULNESS,), 5) == 2
        assert estimate_calls((METRIC_CONTEXT_PRECISION,), 0) == 1

    def test_chunks_from_result_formats(self) -> None:
        result = make_result(chunks=["plain", {"id": "k1", "text": "t"}, Chunk("k2", "t2")])
        assert chunks_from_result(result) == (Chunk("", "plain"), Chunk("k1", "t"), Chunk("k2", "t2"))
        assert chunks_from_result(make_result()) == ()
        with pytest.raises(TypeError):
            chunks_from_result(make_result(chunks=[42]))
