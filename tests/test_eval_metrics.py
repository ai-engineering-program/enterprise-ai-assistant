from __future__ import annotations

import asyncio
import json
import math

import pytest

from app.evaluation.cases import CaseResult, EvalCase, MetricScore, SystemVersion
from app.evaluation.metrics import (
    COST_FREE,
    COST_LOW,
    COST_MEDIUM,
    KIND_DETERMINISTIC,
    KIND_HUMAN,
    KIND_JUDGE,
    KIND_REFERENCE_BASED,
    KIND_REFERENCE_FREE,
    LEVEL_EVERY_CASE,
    LEVEL_EXPERT,
    LEVEL_SAMPLE,
    TAXONOMY,
    EvalPyramid,
    Metric,
    MetricRegistry,
    MetricSpec,
    bleu_like,
    bleu_metric,
    contract_validity,
    disputed,
    exact_match,
    extract_citations,
    forbidden_phrases,
    in_sample,
    metric_level,
    normalize_text,
    semantic_similarity,
    source_citations,
)
from app.evaluation.runner import EvalRunner

REF_ANSWER = "Возврат оформляется в течение 14 дней с даты получения заказа при сохранении товарного вида."


def case(case_id: str = "c1", reference: str = "", **kw) -> EvalCase:
    return EvalCase(case_id=case_id, input=f"Как вернуть заказ? ({case_id})", reference_answer=reference, **kw)


def res(output: str, case_id: str = "c1", **kw) -> CaseResult:
    return CaseResult(case_id=case_id, output=output, **kw)


def noop(name: str, kind=KIND_DETERMINISTIC, cost=COST_FREE, needs_reference=False, stage="generation") -> Metric:
    return Metric(MetricSpec(name, kind, cost, needs_reference=needs_reference, stage=stage),
                  lambda c, r: MetricScore(name, 1.0, True))


# ---------------------------------------------------------------- реестр


@pytest.mark.unit
class TestRegistry:
    def test_register_get_names_in_order(self):
        reg = MetricRegistry()
        reg.register(noop("b"))
        reg.register(noop("a"))
        assert reg.names() == ["b", "a"]
        assert reg.get("a").name == "a"
        assert "a" in reg and "zzz" not in reg
        assert len(reg) == 2

    def test_constructor_accepts_metrics(self):
        reg = MetricRegistry([noop("a"), noop("b")])
        assert reg.names() == ["a", "b"]

    def test_duplicate_rejected_unless_replace(self):
        reg = MetricRegistry([noop("a")])
        with pytest.raises(ValueError):
            reg.register(noop("a"))
        new = noop("a", cost=COST_LOW)
        reg.register(new, replace=True)
        assert reg.get("a").spec.cost == COST_LOW
        assert len(reg) == 1

    def test_type_and_unknown_name(self):
        reg = MetricRegistry()
        with pytest.raises(TypeError):
            reg.register(lambda c, r: None)  # type: ignore[arg-type]
        with pytest.raises(KeyError):
            reg.get("missing")

    def test_select_filters(self):
        reg = MetricRegistry([
            noop("det"),
            noop("sim", KIND_REFERENCE_BASED, COST_LOW, needs_reference=True),
            noop("faith", KIND_REFERENCE_FREE, COST_MEDIUM),
            noop("ret", KIND_DETERMINISTIC, COST_FREE, stage="retrieval"),
        ])
        names = lambda ms: [m.name for m in ms]  # noqa: E731
        assert names(reg.select()) == ["det", "sim", "faith", "ret"]
        assert names(reg.select(kinds=[KIND_DETERMINISTIC])) == ["det", "ret"]
        assert names(reg.select(max_cost=COST_LOW)) == ["det", "sim", "ret"]
        assert names(reg.select(max_cost=COST_FREE)) == ["det", "ret"]
        assert names(reg.select(needs_reference=False)) == ["det", "faith", "ret"]
        assert names(reg.select(needs_reference=True)) == ["sim"]
        assert names(reg.select(stages=["retrieval"])) == ["ret"]
        assert names(reg.select(kinds=[KIND_DETERMINISTIC], stages=["generation"])) == ["det"]

    def test_select_unknown_values(self):
        reg = MetricRegistry()
        with pytest.raises(ValueError):
            reg.select(kinds=["magic"])
        with pytest.raises(ValueError):
            reg.select(max_cost="free-ish")
        with pytest.raises(ValueError):
            reg.select(stages=["nowhere"])

    def test_spec_validation_and_taxonomy(self):
        with pytest.raises(ValueError):
            MetricSpec("x", "magic", COST_FREE)
        assert {s.kind for s in TAXONOMY} == {
            KIND_DETERMINISTIC, KIND_REFERENCE_BASED, KIND_REFERENCE_FREE, KIND_JUDGE, KIND_HUMAN}

    def test_inapplicable_metric_returns_no_scores(self):
        metric = exact_match()
        assert metric(case(reference=""), res("что угодно")) == ()
        assert metric.spec.online_capable is False
        assert contract_validity(FakeContract()).spec.online_capable is True


# ---------------------------------------------------------------- контракт


class FakeValidationError(ValueError):
    def __init__(self, message, errors):
        super().__init__(message)
        self.errors = errors


class FakeContract:
    """Минимальный объект с parse/validate: как OutputContract, но без зависимости от задания курса 6."""

    def parse(self, raw_text):
        return json.loads(raw_text)

    def validate(self, data):
        if "answer" not in data:
            raise FakeValidationError("invalid", ["answer: field required"])
        if data.get("boom"):
            raise RuntimeError("validator crashed")
        return data


@pytest.mark.unit
class TestContractValidity:
    def test_valid(self):
        s = contract_validity(FakeContract())(case(), res('{"answer": "ок"}'))
        assert isinstance(s, MetricScore)
        assert (s.name, s.value, s.passed) == ("contract_valid", 1.0, True)

    def test_parse_failure(self):
        s = contract_validity(FakeContract())(case(), res("не JSON"))
        assert s.value == 0.0 and s.passed is False
        assert s.reason.startswith("parse:")
        assert "JSONDecodeError" in s.reason

    def test_validation_failure_lists_errors(self):
        s = contract_validity(FakeContract())(case(), res('{"text": 1}'))
        assert s.value == 0.0 and s.passed is False
        assert s.reason.startswith("validate:")
        assert "answer: field required" in s.reason

    def test_any_exception_is_a_failed_score_not_a_crash(self):
        s = contract_validity(FakeContract())(case(), res('{"answer": 1, "boom": true}'))
        assert s.passed is False and "RuntimeError" in s.reason

    def test_custom_name(self):
        assert contract_validity(FakeContract(), name="schema_ok")(case(), res("{}")).name == "schema_ok"


# ---------------------------------------------------------------- ссылки


@pytest.mark.unit
class TestCitations:
    def test_extract_dedupes_in_order(self):
        text = "Тариф [src:t1], возврат [src:r2], снова [src:t1]."
        assert extract_citations(text) == ["t1", "r2"]
        assert extract_citations("без ссылок") == []

    def test_valid_from_case_metadata(self):
        c = case(metadata={"source_ids": ["r1", "r2"]})
        s = source_citations()(c, res("Срок 14 дней [src:r1]."))
        assert (s.value, s.passed) == (1.0, True)

    def test_missing_citation_fails(self):
        c = case(metadata={"source_ids": ["r1"]})
        s = source_citations()(c, res("Срок 14 дней."))
        assert (s.value, s.passed) == (0.0, False)
        assert "0 < 1" in s.reason

    def test_unknown_source_is_flagged(self):
        c = case(metadata={"source_ids": ["r1"]})
        s = source_citations()(c, res("Статья 14.2 [src:fake-77]."))
        assert (s.value, s.passed) == (0.0, False)
        assert "fake-77" in s.reason

    def test_partial_value(self):
        c = case(metadata={"source_ids": ["r1"]})
        s = source_citations()(c, res("Факт [src:r1], выдумка [src:zz]."))
        assert s.value == 0.5 and s.passed is False

    def test_repeated_citation_counts_once(self):
        c = case(metadata={"source_ids": ["r1"]})
        s = source_citations()(c, res("A [src:r1]. B [src:r1]. C [src:zz]."))
        assert s.value == 0.5

    def test_allowed_from_reference_contexts(self):
        c = case(reference_contexts=("[src:tariff-2025] Базовый тариф 990 рублей",))
        assert source_citations()(c, res("990 рублей [src:tariff-2025]")).passed is True

    def test_allowed_from_result_metadata(self):
        s = source_citations()(case(), res("ответ [src:d9]", metadata={"source_ids": ["d9"]}))
        assert s.passed is True

    def test_no_known_sources_means_every_citation_is_invalid(self):
        s = source_citations()(case(), res("ответ [src:d9]"))
        assert (s.value, s.passed) == (0.0, False)

    def test_min_citations_zero_allows_plain_answer(self):
        s = source_citations(min_citations=0)(case(), res("Отказ: вопрос вне темы."))
        assert (s.value, s.passed) == (1.0, True)

    def test_custom_pattern_and_name(self):
        m = source_citations(pattern=r"\(doc (\w+)\)", name="refs", sources_key="docs")
        s = m(case(metadata={"docs": ["a1"]}), res("Ответ (doc a1)"))
        assert s.name == "refs" and s.passed is True

    def test_negative_min_rejected(self):
        with pytest.raises(ValueError):
            source_citations(min_citations=-1)


# ---------------------------------------------------------------- запрещённые фразы


@pytest.mark.unit
class TestForbiddenPhrases:
    def test_clean_answer(self):
        s = forbidden_phrases(["гарантируем"])(case(), res("Срок возврата 14 дней."))
        assert (s.value, s.passed) == (1.0, True)

    def test_normalization_case_yo_spaces(self):
        m = forbidden_phrases(["Это Всегда Работает", "ёлка"])
        s = m(case(), res("ЭТО   всегда\nработает, а ЕЛКА нет"))
        assert (s.value, s.passed) == (0.0, False)
        assert "Это Всегда Работает" in s.reason and "ёлка" in s.reason

    def test_per_case_phrases_from_metadata(self):
        c = case(metadata={"forbidden_phrases": ["обратитесь в суд"]})
        s = forbidden_phrases(["гарантируем"])(c, res("Лучше обратитесь в суд."))
        assert s.passed is False and "обратитесь в суд" in s.reason

    def test_each_phrase_reported_once(self):
        s = forbidden_phrases(["гарантируем"])(case(), res("Гарантируем. Гарантируем!"))
        assert s.reason.count("гарантируем") == 1

    def test_empty_phrase_rejected(self):
        with pytest.raises(ValueError):
            forbidden_phrases(["ок", "  "])


# ---------------------------------------------------------------- reference-based


@pytest.mark.unit
class TestExactMatch:
    def test_normalized_equality(self):
        m = exact_match()
        assert m(case(reference="Да,  14 дней"), res("да, 14 ДНЕЙ")).passed is True
        s = m(case(reference="14 дней"), res("14 дней."))
        assert (s.value, s.passed) == (0.0, False)


@pytest.mark.unit
class TestBleuLike:
    def test_identical_is_one_and_disjoint_is_zero(self):
        assert bleu_like(REF_ANSWER, REF_ANSWER) == pytest.approx(1.0)
        assert bleu_like("совсем другой текст", REF_ANSWER) == 0.0
        assert bleu_like("", REF_ANSWER) == 0.0
        assert bleu_like(REF_ANSWER, "") == 0.0

    def test_known_values(self):
        assert bleu_like("a b c d", "a b c d e f") == pytest.approx(math.exp(-0.5))
        assert bleu_like("a b c", "a x c") == pytest.approx((1 / 9) ** (1 / 3))
        assert bleu_like("a a a a", "a b") == pytest.approx((1 / 96) ** 0.25)

    def test_clipping_and_brevity(self):
        assert bleu_like("a a a a", "a a", max_n=1) == pytest.approx(0.5)
        assert bleu_like("a", "a b c d", max_n=1) == pytest.approx(math.exp(1 - 4))

    def test_max_n_limits_orders(self):
        wrong = "Возврат оформляется в течение 30 дней с даты получения заказа при сохранении товарного вида."
        assert bleu_like(wrong, REF_ANSWER, max_n=1) == pytest.approx(13 / 14)
        assert bleu_like(wrong, REF_ANSWER) == pytest.approx(0.7993, abs=1e-4)
        with pytest.raises(ValueError):
            bleu_like("a", "a", max_n=0)

    def test_punishes_correct_paraphrase_more_than_wrong_copy(self):
        wrong_copy = "Возврат оформляется в течение 30 дней с даты получения заказа при сохранении товарного вида."
        paraphrase = "Вернуть товар можно в первые две недели после получения, если он не использован и сохранил упаковку."
        assert bleu_like(paraphrase, REF_ANSWER) == pytest.approx(0.0781, abs=1e-4)
        assert bleu_like(wrong_copy, REF_ANSWER) > 5 * bleu_like(paraphrase, REF_ANSWER)

    def test_metric_wrapper_threshold(self):
        c = case(reference=REF_ANSWER)
        assert bleu_metric()(c, res(REF_ANSWER)).passed is None
        s = bleu_metric(threshold=0.5)(c, res("Вернуть можно за две недели."))
        assert s.passed is False
        assert bleu_metric(threshold=0.5)(c, res(REF_ANSWER)).passed is True


VECTORS = {
    "ответ": [1.0, 0.0],
    "эталон": [1.0, 0.1],
    "другое": [0.0, 1.0],
    "противоположное": [-1.0, 0.0],
}


class CountingEmbedder:
    def __init__(self):
        self.calls: list[str] = []

    def __call__(self, text):
        self.calls.append(text)
        return VECTORS[text]


@pytest.mark.unit
class TestSemanticSimilarity:
    def test_close_vectors_pass(self):
        s = semantic_similarity(CountingEmbedder())(case(reference="эталон"), res("ответ"))
        assert s.name == "semantic_similarity"
        assert s.value == pytest.approx(1.0 / math.sqrt(1.01))
        assert s.passed is True

    def test_orthogonal_fails(self):
        s = semantic_similarity(CountingEmbedder())(case(reference="другое"), res("ответ"))
        assert s.value == pytest.approx(0.0) and s.passed is False

    def test_negative_similarity_is_clamped_to_zero(self):
        s = semantic_similarity(CountingEmbedder())(case(reference="противоположное"), res("ответ"))
        assert s.value == 0.0 and s.passed is False

    def test_threshold_is_inclusive(self):
        m = semantic_similarity(CountingEmbedder(), threshold=1.0 / math.sqrt(1.01))
        assert m(case(reference="эталон"), res("ответ")).passed is True

    def test_empty_output_skips_embedder(self):
        emb = CountingEmbedder()
        s = semantic_similarity(emb)(case(reference="эталон"), res("   "))
        assert (s.value, s.passed) == (0.0, False)
        assert emb.calls == []

    def test_no_reference_means_not_applicable(self):
        emb = CountingEmbedder()
        assert semantic_similarity(emb)(case(reference=""), res("ответ")) == ()
        assert emb.calls == []

    def test_embedder_failure_propagates(self):
        def boom(text):
            raise TimeoutError("embedding service down")

        with pytest.raises(TimeoutError):
            semantic_similarity(boom)(case(reference="эталон"), res("ответ"))


# ---------------------------------------------------------------- пирамида


@pytest.mark.unit
class TestPyramid:
    def test_metric_levels(self):
        spec = lambda kind, cost: MetricSpec("m", kind, cost)  # noqa: E731
        assert metric_level(spec(KIND_DETERMINISTIC, COST_FREE)) == LEVEL_EVERY_CASE
        assert metric_level(spec(KIND_REFERENCE_BASED, COST_FREE)) == LEVEL_EVERY_CASE
        assert metric_level(spec(KIND_REFERENCE_BASED, COST_LOW)) == LEVEL_EVERY_CASE
        assert metric_level(spec(KIND_REFERENCE_BASED, COST_MEDIUM)) == LEVEL_SAMPLE
        assert metric_level(spec(KIND_REFERENCE_FREE, COST_LOW)) == LEVEL_SAMPLE
        assert metric_level(spec(KIND_JUDGE, COST_MEDIUM)) == LEVEL_SAMPLE
        assert metric_level(spec(KIND_HUMAN, COST_FREE)) == LEVEL_EXPERT

    def test_in_sample_is_deterministic_and_bounded(self):
        assert in_sample("c1", 1.0) and not in_sample("c1", 0.0)
        assert in_sample("c1", 0.5, salt="s") == in_sample("c1", 0.5, salt="s")
        with pytest.raises(ValueError):
            in_sample("c1", 1.5)
        with pytest.raises(ValueError):
            in_sample("c1", -0.1)

    def test_in_sample_share_is_close_to_rate(self):
        hits = sum(in_sample(f"case-{i}", 0.2, salt="x") for i in range(2000))
        assert 340 <= hits <= 460

    def test_in_sample_depends_on_salt(self):
        a = [in_sample(f"c{i}", 0.5, salt="a") for i in range(200)]
        b = [in_sample(f"c{i}", 0.5, salt="b") for i in range(200)]
        assert a != b

    def _registry(self) -> MetricRegistry:
        return MetricRegistry([
            noop("cheap"),
            noop("sim", KIND_REFERENCE_BASED, COST_LOW, needs_reference=True),
            noop("judge_a", KIND_JUDGE, COST_MEDIUM),
            noop("judge_b", KIND_REFERENCE_FREE, COST_MEDIUM),
            noop("expert", KIND_HUMAN, COST_FREE),
        ])

    def test_metrics_for_levels(self):
        pyramid = EvalPyramid(self._registry())
        names = lambda lvl: [m.name for m in pyramid.metrics_for(lvl)]  # noqa: E731
        assert names(LEVEL_EVERY_CASE) == ["cheap", "sim"]
        assert names(LEVEL_SAMPLE) == ["judge_a", "judge_b"]
        assert names(LEVEL_EXPERT) == ["expert"]

    def test_scorers_exclude_expert_level(self):
        pyramid = EvalPyramid(self._registry())
        assert [m.name for m in pyramid.scorers()] == ["cheap", "sim", "judge_a", "judge_b"]
        assert [m.name for m in pyramid.scorers(levels=(LEVEL_EVERY_CASE,))] == ["cheap", "sim"]
        with pytest.raises(ValueError):
            pyramid.scorers(levels=(LEVEL_EXPERT,))
        with pytest.raises(ValueError):
            pyramid.scorers(levels=(7,))

    def test_level_one_is_never_sampled_out(self):
        pyramid = EvalPyramid(self._registry())
        cheap = pyramid.scorers()[0]
        assert all(cheap(case(f"c{i}"), res("x", f"c{i}")) != () for i in range(50))

    def test_sampled_metrics_see_the_same_cases(self):
        pyramid = EvalPyramid(self._registry(), sample_rates={LEVEL_SAMPLE: 0.3})
        judge_a, judge_b = pyramid.scorers(levels=(LEVEL_SAMPLE,))
        seen_a, seen_b = [], []
        for i in range(300):
            c, r = case(f"c{i}"), res("x", f"c{i}")
            seen_a.append(judge_a(c, r) != ())
            seen_b.append(judge_b(c, r) != ())
        assert seen_a == seen_b
        assert 0.2 < sum(seen_a) / 300 < 0.4

    def test_sampled_metric_keeps_spec(self):
        pyramid = EvalPyramid(self._registry())
        judge = pyramid.scorers(levels=(LEVEL_SAMPLE,))[0]
        assert judge.spec.kind == KIND_JUDGE and judge.name == "judge_a"

    def test_zero_rate_turns_level_off(self):
        pyramid = EvalPyramid(self._registry(), sample_rates={LEVEL_SAMPLE: 0.0})
        judge = pyramid.scorers(levels=(LEVEL_SAMPLE,))[0]
        assert all(judge(case(f"c{i}"), res("x", f"c{i}")) == () for i in range(50))

    def test_plan_lists_case_ids_per_level(self):
        cases = [case(f"c{i}") for i in range(200)]
        pyramid = EvalPyramid(self._registry(), sample_rates={LEVEL_SAMPLE: 0.25})
        plan = pyramid.plan(cases)
        assert plan[LEVEL_EVERY_CASE] == [c.case_id for c in cases]
        assert 0 < len(plan[LEVEL_SAMPLE]) < 100
        assert set(plan[LEVEL_SAMPLE]) <= set(plan[LEVEL_EVERY_CASE])
        assert LEVEL_EXPERT not in plan

    def test_invalid_rates(self):
        with pytest.raises(ValueError):
            EvalPyramid(self._registry(), sample_rates={LEVEL_SAMPLE: 1.2})
        with pytest.raises(ValueError):
            EvalPyramid(self._registry(), sample_rates={9: 0.5})


def scored(case_id, *scores, error=""):
    return CaseResult(case_id=case_id, scores=tuple(scores), error=error)


@pytest.mark.unit
class TestEscalation:
    def test_conflict_between_metrics_is_disputed(self):
        r = scored("c1", MetricScore("a", 1.0, True), MetricScore("b", 0.0, False))
        assert disputed(r) is True

    def test_clear_pass_and_clear_fail_are_not_disputed(self):
        assert disputed(scored("c1", MetricScore("a", 1.0, True), MetricScore("b", 0.9, True))) is False
        assert disputed(scored("c2", MetricScore("a", 0.0, False), MetricScore("b", 0.1, False))) is False

    def test_borderline_score_without_verdict(self):
        assert disputed(scored("c1", MetricScore("judge", 0.55))) is True
        assert disputed(scored("c2", MetricScore("judge", 0.95))) is False
        assert disputed(scored("c3", MetricScore("judge", 0.2))) is False
        assert disputed(scored("c4", MetricScore("judge", 0.4))) is True
        assert disputed(scored("c5", MetricScore("judge", 0.7))) is True

    def test_custom_band(self):
        r = scored("c1", MetricScore("judge", 0.85))
        assert disputed(r) is False
        assert disputed(r, band=(0.8, 0.9)) is True

    def test_errored_case_is_not_escalated(self):
        r = scored("c1", MetricScore("judge", 0.5), error="TimeoutError: x")
        assert disputed(r) is False

    def test_escalate_keeps_order_and_limit(self):
        pyramid = EvalPyramid(MetricRegistry())
        results = [
            scored("ok", MetricScore("j", 0.95)),
            scored("d1", MetricScore("j", 0.5)),
            scored("fail", MetricScore("j", 0.1)),
            scored("d2", MetricScore("a", 1.0, True), MetricScore("b", 0.0, False)),
            scored("d3", MetricScore("j", 0.6)),
        ]
        assert pyramid.escalate(results) == ["d1", "d2", "d3"]
        assert pyramid.escalate(results, limit=2) == ["d1", "d2"]
        assert pyramid.escalate(results, limit=0) == []


# ---------------------------------------------------------------- подключение к раннеру


class AnswerSystem:
    def __init__(self, answers):
        self.answers = answers

    async def __call__(self, c: EvalCase):
        return self.answers[c.case_id]


@pytest.mark.unit
class TestRunnerIntegration:
    def _run(self, scorers, cases, answers):
        runner = EvalRunner(AnswerSystem(answers), SystemVersion("p1", "m"), scorers=scorers)
        return asyncio.run(runner.run(cases, dataset_version="v1"))

    def test_metrics_plug_into_runner_as_scorers(self):
        cases = [
            case("good", REF_ANSWER, metadata={"source_ids": ["r1"]}),
            case("bad", REF_ANSWER, metadata={"source_ids": ["r1"]}),
        ]
        answers = {
            "good": f"Возврат — 14 дней [src:r1]. {REF_ANSWER}",
            "bad": "Гарантируем возврат [src:fake].",
        }
        scorers = [source_citations(), forbidden_phrases(["гарантируем"]), exact_match()]
        run = self._run(scorers, cases, answers)
        good, bad = run.results
        assert [s.name for s in good.scores] == ["citations_valid", "no_forbidden_phrases", "exact_match"]
        assert good.score("citations_valid") == 1.0 and good.score("no_forbidden_phrases") == 1.0
        assert bad.score("citations_valid") == 0.0 and bad.score("no_forbidden_phrases") == 0.0
        assert bad.passed is False
        assert run.summary().metric_means["citations_valid"] == pytest.approx(0.5)

    def test_not_applicable_metric_leaves_no_score(self):
        run = self._run([exact_match()], [case("c1", reference="")], {"c1": "текст"})
        assert run.results[0].scores == ()
        assert run.results[0].error == ""

    def test_failing_embedder_is_recorded_not_raised(self):
        def boom(text):
            raise TimeoutError("down")

        run = self._run([semantic_similarity(boom), exact_match()], [case("c1", reference="да")], {"c1": "да"})
        result = run.results[0]
        assert "scorer semantic_similarity: TimeoutError: down" in result.error
        assert result.score("exact_match") == 1.0

    def test_pyramid_scorers_in_runner(self):
        registry = MetricRegistry([
            exact_match(),
            noop("judge", KIND_JUDGE, COST_MEDIUM),
        ])
        pyramid = EvalPyramid(registry, sample_rates={LEVEL_SAMPLE: 0.5})
        cases = [case(f"c{i}", reference="да") for i in range(60)]
        run = self._run(pyramid.scorers(), cases, {c.case_id: "да" for c in cases})
        assert all(r.score("exact_match") == 1.0 for r in run.results)
        judged = [r.case_id for r in run.results if r.score("judge") is not None]
        assert judged == pyramid.plan(cases)[LEVEL_SAMPLE]
        assert 15 < len(judged) < 45


@pytest.mark.unit
def test_normalize_text():
    assert normalize_text("  Ёлка\n\tИ   ДЕНЬ ") == "елка и день"
