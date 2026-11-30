import json
import logging
import re
from dataclasses import dataclass

import pytest

from app.evaluation.cases import CaseResult, EvalCase, EvalRun, MetricScore, SystemVersion
from app.evaluation.datasets import EvalDataset
from app.evaluation.hallucination import (
    STATUS_CONTRADICTED,
    STATUS_NOT_FOUND,
    STATUS_SUPPORTED,
    STATUS_UNCHECKED,
    ClaimCheck,
    ClaimVerdict,
    GroundednessReport,
)
from app.flywheel.corrections import (
    CRITERION_NOT_KNOWN_BAD,
    DEFAULT_EDIT_CONFIG,
    KIND_STYLISTIC,
    KIND_SUBSTANTIVE,
    KIND_UNCHANGED,
    ORIGIN_HUMAN,
    ORIGIN_LLM,
    ORIGIN_TEMPLATE,
    SKIP_EMPTY,
    SKIP_NO_EXCHANGE,
    SKIP_NO_OUTPUT,
    SKIP_NOT_NEGATIVE,
    SKIP_PASSED,
    SKIP_STYLISTIC,
    SKIP_UNCHANGED,
    SOURCE_EVAL_FAILURE,
    SOURCE_FEEDBACK,
    SOURCE_OPERATOR_EDIT,
    STATUS_FAILED,
    STATUS_INCOMPLETE,
    STATUS_NEEDS_CORRECTION,
    STATUS_PENDING,
    STATUS_UNGROUNDED,
    STATUS_UNVERIFIABLE,
    STATUS_VERIFIED,
    TAG_CORRECTION,
    CollectionReport,
    CorrectionPair,
    CorrectionVerifier,
    DraftEdit,
    EditConfig,
    Exchange,
    Provenance,
    build_correction_prompt,
    classify_edit,
    dedupe_pairs,
    extract_entities,
    extract_numbers,
    generate_correction,
    make_pair_id,
    merge_into_dataset,
    negation_count,
    pairs_from_edits,
    pairs_from_eval_run,
    pairs_from_feedback,
    read_preference_jsonl,
    render_prompt,
    run_pipeline,
    sanitize_pair,
    to_eval_case,
    to_preference_record,
    token_change_ratio,
    tokenize,
    vary_pair,
    write_preference_jsonl,
)
from app.flywheel.feedback import RATING_DOWN, RATING_UP, FeedbackEvent

SYSTEM = SystemVersion("support-v7", "model-m")

DRAFT = (
    "Здравствуйте! Возврат товара надлежащего качества возможен в течение 14 дней с момента получения "
    "при сохранении товарного вида и упаковки. Деньги вернутся на карту в течение 10 дней."
)
CONTEXT = [
    "Возврат товара надлежащего качества возможен в течение 30 дней с момента получения.",
    "Деньги возвращаются на карту в течение 10 дней после одобрения заявки.",
]
QUESTION = "Как вернуть товар?"
FIXED = "Возврат товара возможен в течение 30 дней с момента получения. Деньги вернутся на карту в течение 10 дней."


# ------------------------------------------------------------------------------------------
# Вспомогательные объекты: fake-проверка groundedness, fake-LLM, fake-санитайзер, fake-классификатор
# ------------------------------------------------------------------------------------------


def make_report(*statuses, answer="ответ", abstained=False):
    checks = tuple(ClaimCheck(f"утверждение {i}", s) for i, s in enumerate(statuses, 1))
    return GroundednessReport(answer, checks, abstained=abstained)


class ScriptedCheck:
    """Подменяет check_answer: отчёт зависит от текста исправления; запоминает вызовы."""

    def __init__(self, report_for=None, error=None):
        self.calls = []
        self.report_for = report_for or (lambda answer: make_report(STATUS_SUPPORTED, answer=answer))
        self.error = error

    def __call__(self, answer, context, *, checker, extractor=None):
        self.calls.append({"answer": answer, "context": list(context), "checker": checker, "extractor": extractor})
        if self.error is not None:
            raise self.error
        return self.report_for(answer)


def lying_report(answer):
    """Ответ с маркером ЛОЖЬ содержит неподтверждённое утверждение, остальные ответы подтверждены."""
    if "ЛОЖЬ" in answer:
        return GroundednessReport(answer, (
            ClaimCheck(answer[:120], STATUS_NOT_FOUND, "нет в контексте"),
            ClaimCheck("верное утверждение", STATUS_SUPPORTED),
        ))
    return make_report(STATUS_SUPPORTED, STATUS_SUPPORTED, answer=answer)


class FakeWriter:
    def __init__(self, *outputs):
        self.outputs = list(outputs)
        self.prompts = []

    def write(self, prompt):
        self.prompts.append(prompt)
        out = self.outputs.pop(0) if self.outputs else FIXED
        if isinstance(out, Exception):
            raise out
        return out


class FakeClassifier:
    def __init__(self, answer="stylistic", error=None):
        self.answer = answer
        self.error = error
        self.calls = 0

    def classify(self, draft, final):
        self.calls += 1
        if self.error:
            raise self.error
        return self.answer


@dataclass(frozen=True)
class FakeMatch:
    pii_type: str


class FakeSanitizer:
    PHONE = re.compile(r"\+7\d{10}")
    EMAIL = re.compile(r"[\w.]+@[\w.]+\.\w+")

    def __init__(self, fail_on=None):
        self.calls = []
        self.fail_on = fail_on

    def sanitize(self, text, mode="mask"):
        self.calls.append((text, mode))
        if self.fail_on and self.fail_on in text:
            raise RuntimeError("sanitizer down")
        matches = [FakeMatch("phone")] * len(self.PHONE.findall(text)) + [FakeMatch("email")] * len(
            self.EMAIL.findall(text)
        )
        text = self.PHONE.sub("[PHONE]", text)
        text = self.EMAIL.sub("[EMAIL]", text)
        return text, matches


def pair(question=QUESTION, bad="Возврат за 14 дней.", corrected=FIXED, **kw):
    defaults = dict(
        pair_id=make_pair_id(question, bad),
        source=SOURCE_OPERATOR_EDIT,
        question=question,
        bad_answer=bad,
        corrected=corrected,
        contexts=tuple(CONTEXT),
        kind=KIND_SUBSTANTIVE,
        status=STATUS_PENDING,
    )
    defaults.update(kw)
    return CorrectionPair(**defaults)


def verified(question=QUESTION, bad="Возврат за 14 дней.", **kw):
    kw.setdefault("status", STATUS_VERIFIED)
    kw.setdefault("groundedness", 1.0)
    return pair(question, bad, **kw)


def event(trace_id="t1", rating=RATING_DOWN, correction="", comment="", event_id=None, **kw):
    return FeedbackEvent(
        event_id=event_id or f"e-{trace_id}",
        trace_id=trace_id,
        request_id="r-" + trace_id,
        user_hash="u1",
        rating=rating,
        created_at=1000.0,
        comment=comment,
        correction=correction,
        system=SYSTEM,
        **kw,
    )


def exchange(trace_id="t1", question=QUESTION, answer="Возврат за 14 дней.", **kw):
    return Exchange(trace_id, question, answer, tuple(CONTEXT), **kw)


def _cases_ready() -> bool:
    try:
        return CaseResult("x").passed is True
    except Exception:
        return False


def _dataset_ready() -> bool:
    try:
        ds = EvalDataset("probe").evolve(add=[EvalCase("a", "b")])
        return len(ds) == 1
    except Exception:
        return False


requires_cases = pytest.mark.skipif(not _cases_ready(), reason="сначала задание 1.1 (cases.py): CaseResult.passed")
requires_dataset = pytest.mark.skipif(
    not _dataset_ready(), reason="сначала задание 2.1 (datasets.py): EvalDataset.evolve"
)


# ------------------------------------------------------------------------------------------
# Готовые части: контракты
# ------------------------------------------------------------------------------------------


@pytest.mark.unit
class TestContracts:
    def test_pair_id_stable_and_normalized(self):
        a = make_pair_id("Как  вернуть товар?", "Ответ\nтекст")
        assert a == make_pair_id("Как вернуть товар?", "Ответ текст")
        assert a.startswith("corr-") and len(a) == len("corr-") + 12
        assert a != make_pair_id("Как вернуть товар?", "Другой ответ")

    def test_pair_is_immutable_and_normalizes(self):
        p = pair(contexts=["a", "b"], metadata={"k": 1})
        assert p.contexts == ("a", "b")
        with pytest.raises(TypeError):
            p.metadata["k"] = 2
        with pytest.raises(TypeError):
            pair(contexts="строка")

    def test_pair_to_dict_is_json(self):
        d = verified().to_dict()
        assert json.loads(json.dumps(d))["status"] == STATUS_VERIFIED
        assert d["provenance"]["origin"] == ORIGIN_HUMAN

    def test_edit_config_validates(self):
        with pytest.raises(ValueError):
            EditConfig(substantive_ratio=0.2, gray_low=0.3)
        with pytest.raises(ValueError):
            EditConfig(substantive_ratio=1.5)

    def test_tokenize_and_negations(self):
        assert tokenize("Нельзя, НЕТ! Возврат-1") == ["нельзя", "нет", "возврат", "1"]
        assert negation_count("Нет, это нельзя, а не так") == 3

    def test_skipped_share(self):
        r = CollectionReport((), {"stylistic": 7}, 10)
        assert r.skipped_share("stylistic") == pytest.approx(0.7)
        assert r.skipped_share("unchanged") == 0.0
        assert CollectionReport().skipped_share("x") == 0.0


# ------------------------------------------------------------------------------------------
# Задание 1: признаки и классификация правок
# ------------------------------------------------------------------------------------------


@pytest.mark.unit
class TestFeatures:
    def test_numbers_are_normalized(self):
        text = "Возврат 1 500 ₽ за 14 дней, ставка 3,5%"
        assert extract_numbers(text) == frozenset({"1500", "14", "3.5"})

    def test_numbers_nbsp_and_dates(self):
        assert extract_numbers("1 500 руб.") == frozenset({"1500"})
        assert extract_numbers("до 12.05.2025") == frozenset({"12.05", "2025"})
        assert extract_numbers("без чисел") == frozenset()

    def test_numbers_return_frozenset(self):
        assert isinstance(extract_numbers("5"), frozenset)

    def test_entities_codes(self):
        assert extract_entities("Заказ ЗК-4471 и ORD-12 оформлены") == frozenset({"ЗК-4471", "ORD-12"})
        assert extract_entities("заказ номер 4471") == frozenset()

    def test_entities_terms_word_boundaries(self):
        terms = ["Тариф Плюс", ""]
        assert extract_entities("Подключён тариф плюс.", terms) == frozenset({"тариф плюс"})
        assert extract_entities("Подключён Тариф Плюсовый", terms) == frozenset()

    def test_entities_terms_are_escaped(self):
        assert extract_entities("Услуга C++ включена", ["C++"]) == frozenset({"c++"})

    def test_change_ratio_edges(self):
        assert token_change_ratio("", "") == 0.0
        assert token_change_ratio("Привет, мир", "привет МИР") == 0.0
        assert token_change_ratio("текст", "") == 1.0
        assert token_change_ratio("", "текст") == 1.0
        assert token_change_ratio("раз два", "три четыре") == 1.0

    def test_change_ratio_uses_longer_text(self):
        twenty = " ".join(f"слово{i}" for i in range(20))
        assert token_change_ratio(twenty, twenty + " один два три") == pytest.approx(3 / 23)
        assert token_change_ratio("а б в г", "а х в г") == pytest.approx(0.25)

    def test_change_ratio_symmetric_for_replace(self):
        assert token_change_ratio("а б в г", "а х в г") == token_change_ratio("а х в г", "а б в г")


@pytest.mark.unit
class TestClassify:
    def test_greeting_and_signature_is_stylistic(self):
        final = DRAFT.replace("Здравствуйте!", "Добрый день, Ирина!") + " С уважением, Мария."
        v = classify_edit(DRAFT, final)
        assert v.kind == KIND_STYLISTIC
        assert v.reasons == ()
        assert v.method == "rules"
        assert 0.0 < v.change_ratio < DEFAULT_EDIT_CONFIG.gray_low + 0.1

    def test_formatting_only_is_unchanged(self):
        v = classify_edit(DRAFT, "  " + DRAFT.upper().replace("!", " !") + "\n")
        assert v.kind == KIND_UNCHANGED
        assert v.reasons == ()
        assert v.change_ratio == 0.0

    def test_changed_number_is_substantive(self):
        v = classify_edit(DRAFT, DRAFT.replace("14 дней", "30 дней"))
        assert v.kind == KIND_SUBSTANTIVE
        assert v.reasons == ("numbers",)
        assert v.method == "rules"

    def test_thousand_separator_is_not_a_change(self):
        v = classify_edit("Штраф 1500 ₽ при просрочке платежа более чем на семь дней.",
                          "Штраф 1 500 ₽ при просрочке платежа более чем на семь дней.")
        assert v.kind == KIND_STYLISTIC
        assert v.reasons == ()

    def test_negation_flip_is_substantive(self):
        v = classify_edit(DRAFT, DRAFT.replace("возможен", "нельзя оформить"))
        assert v.kind == KIND_SUBSTANTIVE
        assert "negation" in v.reasons

    def test_entity_change_is_substantive(self):
        cfg = EditConfig(entity_terms=frozenset({"Тариф Плюс", "Тариф Базовый"}))
        long = "Для вашего договора действуют условия обслуживания, которые вы выбрали при подключении услуги. "
        v = classify_edit(long + "Тариф Плюс", long + "Тариф Базовый", config=cfg)
        assert v.kind == KIND_SUBSTANTIVE
        assert v.reasons == ("entities",)
        # без глоссария та же правка выглядит стилистической
        assert classify_edit(long + "Тариф Плюс", long + "Тариф Базовый").kind == KIND_STYLISTIC

    def test_order_code_change_is_numbers_and_entities(self):
        long = "Ваше обращение принято в работу и будет рассмотрено в порядке очереди, номер заявки "
        v = classify_edit(long + "ЗК-4471", long + "ЗК-4472")
        assert v.kind == KIND_SUBSTANTIVE
        assert v.reasons == ("numbers", "entities")

    def test_rewrite_by_ratio(self):
        v = classify_edit("Заявка принята и будет рассмотрена", "Мы свяжемся с вами по телефону завтра днём")
        assert v.kind == KIND_SUBSTANTIVE
        assert v.reasons == ("rewrite",)
        assert v.change_ratio >= DEFAULT_EDIT_CONFIG.substantive_ratio

    def test_reason_order(self):
        v = classify_edit("Можно вернуть за 14 дней", "Нельзя вернуть за 30 дней")
        assert v.reasons[:2] == ("numbers", "negation")

    GRAY_FINAL = DRAFT.replace("надлежащего качества", "хорошего вида").replace("вернутся", "поступят")

    def test_gray_zone_precondition(self):
        ratio = token_change_ratio(DRAFT, self.GRAY_FINAL)
        assert 0.1 <= ratio < DEFAULT_EDIT_CONFIG.substantive_ratio

    def test_classifier_not_called_below_gray_low(self):
        clf = FakeClassifier("substantive")
        cfg = EditConfig(gray_low=0.3, substantive_ratio=0.5)
        v = classify_edit(DRAFT, self.GRAY_FINAL, config=cfg, classifier=clf)
        assert clf.calls == 0
        assert v.kind == KIND_STYLISTIC and v.method == "rules"

    def test_classifier_decides_in_gray_zone(self):
        cfg = EditConfig(gray_low=0.05)
        clf = FakeClassifier("substantive")
        v = classify_edit(DRAFT, self.GRAY_FINAL, config=cfg, classifier=clf)
        assert clf.calls == 1
        assert (v.kind, v.reasons, v.method) == (KIND_SUBSTANTIVE, ("llm",), "llm")
        v2 = classify_edit(DRAFT, self.GRAY_FINAL, config=cfg, classifier=FakeClassifier("stylistic"))
        assert (v2.kind, v2.reasons, v2.method) == (KIND_STYLISTIC, ("llm",), "llm")

    def test_classifier_not_called_when_rules_decided(self):
        clf = FakeClassifier("stylistic")
        v = classify_edit(DRAFT, DRAFT.replace("14 дней", "30 дней"), config=EditConfig(gray_low=0.0), classifier=clf)
        assert clf.calls == 0
        assert v.kind == KIND_SUBSTANTIVE

    def test_classifier_failure_falls_back_to_rules(self):
        cfg = EditConfig(gray_low=0.05)
        v = classify_edit(DRAFT, self.GRAY_FINAL, config=cfg, classifier=FakeClassifier(error=RuntimeError("x")))
        assert (v.kind, v.reasons, v.method) == (KIND_STYLISTIC, ("classifier_error",), "rules")
        v = classify_edit(DRAFT, self.GRAY_FINAL, config=cfg, classifier=FakeClassifier("maybe"))
        assert (v.kind, v.reasons, v.method) == (KIND_STYLISTIC, ("classifier_invalid",), "rules")


# ------------------------------------------------------------------------------------------
# Задание 1: сбор пар
# ------------------------------------------------------------------------------------------


def edit(trace_id, draft=DRAFT, final=None, **kw):
    return DraftEdit(trace_id, kw.pop("question", QUESTION), draft, final if final is not None else draft, **kw)


@pytest.mark.unit
class TestPairsFromEdits:
    def test_collect_and_skip_counts(self):
        edits = [
            edit("t1", final=DRAFT.replace("Здравствуйте!", "Добрый день!") + " С уважением, Мария."),
            edit("t2", final=DRAFT.replace("14 дней", "30 дней"), operator_id="op-7", intent="refund"),
            edit("t3", final=DRAFT.upper()),
            edit("t4", draft="", final="Ответ"),
            edit("t5", question="  ", final="Ответ"),
        ]
        report = pairs_from_edits(edits)
        assert report.seen == 5
        assert dict(report.skipped) == {SKIP_EMPTY: 2, SKIP_STYLISTIC: 1, SKIP_UNCHANGED: 1}
        assert len(report.pairs) == 1
        p = report.pairs[0]
        assert p.source == SOURCE_OPERATOR_EDIT
        assert p.bad_answer == DRAFT and p.corrected == DRAFT.replace("14 дней", "30 дней")
        assert p.status == STATUS_PENDING and p.kind == KIND_SUBSTANTIVE
        assert p.trace_id == "t2"
        assert p.pair_id == make_pair_id(QUESTION, DRAFT)
        assert p.provenance == Provenance(ORIGIN_HUMAN, author="op-7")
        assert p.reasons == ("numbers",)
        assert p.slices == {"intent": "refund"}
        assert p.metadata["classifier"] == "rules"
        assert isinstance(p.metadata["change_ratio"], float)

    def test_include_stylistic_keeps_kind(self):
        e = edit("t1", final=DRAFT.replace("Здравствуйте!", "Добрый день!") + " С уважением, Мария.")
        report = pairs_from_edits([e], include_stylistic=True)
        assert [p.kind for p in report.pairs] == [KIND_STYLISTIC]
        assert report.skipped == {}

    def test_contexts_and_slices_are_passed(self):
        e = edit("t1", final=DRAFT.replace("14", "30"), contexts=("фрагмент",), slices={"risk": "high"}, intent="refund")
        p = pairs_from_edits([e]).pairs[0]
        assert p.contexts == ("фрагмент",)
        assert p.slices == {"risk": "high", "intent": "refund"}

    def test_story_stylistic_share(self):
        names = ["Ирина", "Олег", "Анна", "Пётр", "Мария", "Иван", "Ольга"]
        edits = []
        for i in range(10):
            if i < 7:
                final = DRAFT.replace("Здравствуйте!", f"Добрый день, {names[i]}!")
            else:
                final = DRAFT.replace("14 дней", f"{20 + i} дней")
            edits.append(edit(f"t{i}", question=f"Вопрос {i}", final=final))
        report = pairs_from_edits(edits)
        assert report.skipped_share(SKIP_STYLISTIC) == pytest.approx(0.7)
        assert len(report.pairs) == 3

    def test_classifier_and_config_are_forwarded(self):
        gray = TestClassify.GRAY_FINAL
        cfg = EditConfig(gray_low=0.05)
        report = pairs_from_edits([edit("t1", final=gray)], config=cfg, classifier=FakeClassifier("substantive"))
        assert len(report.pairs) == 1
        assert report.pairs[0].reasons == ("llm",)
        assert report.pairs[0].metadata["classifier"] == "llm"

    def test_empty_input(self):
        report = pairs_from_edits([])
        assert report.pairs == () and report.seen == 0 and dict(report.skipped) == {}


@pytest.mark.unit
class TestPairsFromFeedback:
    def test_collects_with_correction(self):
        ex = {"t1": exchange("t1", intent="refund", slices={"risk": "high"})}
        ev = event("t1", correction="Возврат за 30 дней.", reasons=("wrong_answer",), slices={"risk": "medium"})
        report = pairs_from_feedback([ev], ex)
        p = report.pairs[0]
        assert p.source == SOURCE_FEEDBACK and p.status == STATUS_PENDING and p.kind == KIND_SUBSTANTIVE
        assert p.question == QUESTION and p.bad_answer == "Возврат за 14 дней."
        assert p.corrected == "Возврат за 30 дней."
        assert p.contexts == tuple(CONTEXT) and p.trace_id == "t1"
        assert p.provenance == Provenance(ORIGIN_HUMAN, author="user")
        assert p.reasons == ("wrong_answer",)
        assert p.slices == {"risk": "medium", "intent": "refund"}
        assert p.metadata["event_id"] == "e-t1"
        assert "hint" not in p.metadata

    def test_without_correction_needs_generation(self):
        report = pairs_from_feedback([event("t1", comment="  срок другой  ")], {"t1": exchange()})
        p = report.pairs[0]
        assert p.status == STATUS_NEEDS_CORRECTION and p.corrected == ""
        assert p.metadata["hint"] == "срок другой"

    def test_no_comment_no_hint(self):
        p = pairs_from_feedback([event("t1")], {"t1": exchange()}).pairs[0]
        assert "hint" not in p.metadata

    def test_skips(self):
        events = [
            event("t1", rating=RATING_UP, correction="x"),
            event("t2", correction="Исправление"),
            event("t3", correction="  возврат ЗА 14 дней!  "),
            event("t4", correction="Исправление"),
        ]
        ex = {
            "t1": exchange("t1"),
            "t3": exchange("t3"),
            "t4": exchange("t4", answer="  "),
        }
        report = pairs_from_feedback(events, ex)
        assert report.pairs == ()
        assert report.seen == 4
        assert dict(report.skipped) == {
            SKIP_NOT_NEGATIVE: 1, SKIP_NO_EXCHANGE: 1, SKIP_UNCHANGED: 1, SKIP_EMPTY: 1,
        }


def _run_and_cases():
    cases = [
        EvalCase("c1", QUESTION, reference_answer=FIXED, reference_contexts=tuple(CONTEXT), slices={"intent": "refund"}),
        EvalCase("c2", "Сколько стоит доставка?", reference_contexts=("Доставка стоит 300 рублей.",)),
        EvalCase("c3", "Есть ли гарантия?", reference_answer="Гарантия 12 месяцев."),
        EvalCase("c4", "Как отменить заказ?", reference_answer="Позвоните в поддержку."),
        EvalCase("c5", "Где мой заказ?", reference_answer="Отслеживайте заказ в кабинете."),
    ]
    results = (
        CaseResult("c1", "Возврат за 14 дней.", scores=(MetricScore("groundedness", 0.0, passed=False),
                                                         MetricScore("style", 1.0, passed=True))),
        CaseResult("c2", "Доставка бесплатна.", scores=(MetricScore("groundedness", 0.0, passed=False),)),
        CaseResult("c3", "Гарантия 12 месяцев.", scores=(MetricScore("groundedness", 1.0, passed=True),)),
        CaseResult("c4", "", error="timeout"),
        CaseResult("zz", "Ответ", scores=(MetricScore("groundedness", 0.0, passed=False),)),
        CaseResult("c5", "отслеживайте ЗАКАЗ в кабинете!", scores=(MetricScore("exact", 0.0, passed=False),)),
    )
    return EvalRun("run-1", SYSTEM, "ds-1", results), cases


@pytest.mark.unit
@requires_cases
class TestPairsFromEvalRun:
    def test_collects_failed_cases(self):
        run, cases = _run_and_cases()
        report = pairs_from_eval_run(run, cases)
        assert report.seen == 6
        assert dict(report.skipped) == {
            SKIP_PASSED: 1, SKIP_NO_OUTPUT: 1, SKIP_NO_EXCHANGE: 1, SKIP_UNCHANGED: 1,
        }
        assert [p.metadata["case_id"] for p in report.pairs] == ["c1", "c2"]

    def test_reference_becomes_correction(self):
        run, cases = _run_and_cases()
        p = pairs_from_eval_run(run, cases).pairs[0]
        assert p.source == SOURCE_EVAL_FAILURE and p.status == STATUS_PENDING and p.kind == KIND_SUBSTANTIVE
        assert p.question == QUESTION and p.bad_answer == "Возврат за 14 дней." and p.corrected == FIXED
        assert p.contexts == tuple(CONTEXT)
        assert p.metadata["failed_metrics"] == ["groundedness"]
        assert p.metadata["run_id"] == "run-1"
        assert p.provenance == Provenance(ORIGIN_HUMAN, author="eval_reference")
        assert p.slices == {"intent": "refund"}
        assert p.pair_id == make_pair_id(QUESTION, "Возврат за 14 дней.")

    def test_no_reference_needs_generation(self):
        run, cases = _run_and_cases()
        p = pairs_from_eval_run(run, cases).pairs[1]
        assert p.status == STATUS_NEEDS_CORRECTION and p.corrected == ""
        assert p.contexts == ("Доставка стоит 300 рублей.",)


@pytest.mark.unit
class TestDedupe:
    def test_prefers_pair_with_correction_then_priority(self):
        feedback_no_fix = pair(source=SOURCE_FEEDBACK, corrected="", status=STATUS_NEEDS_CORRECTION)
        operator = pair(source=SOURCE_OPERATOR_EDIT)
        eval_pair = pair(source=SOURCE_EVAL_FAILURE)
        out = dedupe_pairs([feedback_no_fix, eval_pair, operator])
        assert len(out) == 1
        assert out[0].source == SOURCE_OPERATOR_EDIT
        assert out[0].metadata["merged_sources"] == [SOURCE_EVAL_FAILURE, SOURCE_FEEDBACK]

    def test_correction_beats_source_priority(self):
        no_fix = pair(source=SOURCE_FEEDBACK, corrected="", status=STATUS_NEEDS_CORRECTION)
        with_fix = pair(source=SOURCE_EVAL_FAILURE)
        out = dedupe_pairs([no_fix, with_fix])
        assert len(out) == 1
        assert out[0].source == SOURCE_EVAL_FAILURE and out[0].corrected == FIXED
        assert out[0].metadata["merged_sources"] == [SOURCE_FEEDBACK]

    def test_feedback_beats_eval_failure(self):
        out = dedupe_pairs([pair(source=SOURCE_EVAL_FAILURE), pair(source=SOURCE_FEEDBACK)])
        assert out[0].source == SOURCE_FEEDBACK
        assert out[0].metadata["merged_sources"] == [SOURCE_EVAL_FAILURE]

    def test_order_by_first_appearance_and_no_merge_key_for_single(self):
        a = pair("Вопрос А", "плохой А")
        b = pair("Вопрос Б", "плохой Б")
        a2 = pair("Вопрос А", "плохой А", source=SOURCE_FEEDBACK)
        out = dedupe_pairs([a, b, a2])
        assert [p.question for p in out] == ["Вопрос А", "Вопрос Б"]
        assert "merged_sources" not in out[1].metadata

    def test_same_source_twice_is_not_merged_sources(self):
        out = dedupe_pairs([pair(), pair()])
        assert len(out) == 1
        assert "merged_sources" not in out[0].metadata

    def test_inputs_are_not_mutated(self):
        a = pair(source=SOURCE_FEEDBACK)
        b = pair(source=SOURCE_OPERATOR_EDIT)
        dedupe_pairs([a, b])
        assert "merged_sources" not in b.metadata and "merged_sources" not in a.metadata

    def test_equal_priority_keeps_first(self):
        a = pair(corrected="Первое исправление", status=STATUS_PENDING)
        b = pair(corrected="Второе исправление", status=STATUS_PENDING)
        assert dedupe_pairs([a, b])[0].corrected == "Первое исправление"


# ------------------------------------------------------------------------------------------
# Задание 2: промпт, проверка, генерация
# ------------------------------------------------------------------------------------------


@pytest.mark.unit
class TestPrompt:
    def test_structure_and_order(self):
        p = build_correction_prompt(QUESTION, "плохой", ["один", "", "  ", "два"], hint="срок другой")
        lines = p.split("\n")
        assert lines[1] == "Контекст:"
        assert "[1] один" in lines and "[2] два" in lines
        assert "[3]" not in p
        assert "Вопрос: Как вернуть товар?" in lines
        assert "Неверный ответ: плохой" in lines
        assert "Замечание: срок другой" in lines
        assert lines[-1] == "Исправленный ответ:"
        order = [p.index(s) for s in ("Контекст:", "Вопрос:", "Неверный ответ:", "Замечание:", "Исправленный ответ:")]
        assert order == sorted(order)
        assert "только на контекст" in lines[0]

    def test_no_hint_no_context(self):
        p = build_correction_prompt(QUESTION, "плохой", [], hint="   ")
        assert "Замечание" not in p
        assert "(пусто)" in p
        assert "[1]" not in p


@pytest.mark.unit
class TestVerifier:
    def verifier(self, check, **kw):
        return CorrectionVerifier("CHECKER", check_fn=check, **kw)

    def test_supported_is_verified(self):
        check = ScriptedCheck()
        out = self.verifier(check, extractor="EXTRACTOR").verify(pair())
        assert out.status == STATUS_VERIFIED and out.groundedness == 1.0
        call = check.calls[0]
        assert call["answer"] == FIXED
        assert call["context"] == CONTEXT
        assert call["checker"] == "CHECKER" and call["extractor"] == "EXTRACTOR"

    def test_does_not_mutate_input(self):
        p = pair(reasons=("numbers",))
        out = self.verifier(ScriptedCheck()).verify(p)
        assert p.status == STATUS_PENDING and p.groundedness is None
        assert out is not p
        assert out.reasons == ("numbers",)

    def test_unsupported_claim_is_ungrounded(self):
        long_claim = "Срок возврата составляет сорок пять дней. " * 5
        report = GroundednessReport("a", (
            ClaimCheck(long_claim, STATUS_NOT_FOUND),
            ClaimCheck("второе", STATUS_CONTRADICTED),
            ClaimCheck("верное", STATUS_SUPPORTED),
            ClaimCheck("третье", STATUS_NOT_FOUND),
            ClaimCheck("четвёртое", STATUS_NOT_FOUND),
        ))
        out = self.verifier(ScriptedCheck(lambda a: report)).verify(pair(reasons=("rewrite",)))
        assert out.status == STATUS_UNGROUNDED
        assert out.groundedness == pytest.approx(0.2)
        assert out.reasons[0] == "rewrite"
        assert out.reasons[1] == "unsupported:" + long_claim[:80]
        assert len([r for r in out.reasons if r.startswith("unsupported:")]) == 3

    def test_unsupported_wins_over_unchecked(self):
        out = self.verifier(ScriptedCheck(lambda a: make_report(STATUS_UNCHECKED, STATUS_NOT_FOUND))).verify(pair())
        assert out.status == STATUS_UNGROUNDED

    def test_unchecked_is_incomplete_not_verified(self):
        out = self.verifier(ScriptedCheck(lambda a: make_report(STATUS_SUPPORTED, STATUS_UNCHECKED))).verify(pair())
        assert out.status == STATUS_INCOMPLETE
        assert "unchecked_claims:1" in out.reasons

    def test_abstention_is_unverifiable(self):
        out = self.verifier(ScriptedCheck(lambda a: make_report(abstained=True))).verify(pair())
        assert out.status == STATUS_UNVERIFIABLE and out.reasons == ("abstained",)

    def test_zero_claims_is_not_verified(self):
        out = self.verifier(ScriptedCheck(lambda a: make_report())).verify(pair())
        assert out.status == STATUS_UNVERIFIABLE and out.reasons == ("no_claims",)

    def test_no_context_skips_checker(self):
        check = ScriptedCheck()
        for contexts in ((), ("", "   ")):
            out = self.verifier(check).verify(pair(contexts=contexts))
            assert out.status == STATUS_UNVERIFIABLE and out.reasons == ("no_context",)
        assert check.calls == []

    def test_checker_failure_is_incomplete(self):
        out = self.verifier(ScriptedCheck(error=RuntimeError("judge down"))).verify(pair())
        assert out.status == STATUS_INCOMPLETE
        assert out.reasons == ("check_error:RuntimeError",)

    def test_empty_correction_is_error(self):
        with pytest.raises(ValueError):
            self.verifier(ScriptedCheck()).verify(pair(corrected="  ", status=STATUS_NEEDS_CORRECTION))


def needs(**kw):
    return pair(corrected="", status=STATUS_NEEDS_CORRECTION, **kw)


@pytest.mark.unit
class TestGenerate:
    def setup_method(self):
        self.check = ScriptedCheck(lying_report)
        self.verifier = CorrectionVerifier("CHECKER", check_fn=self.check)

    def test_first_attempt_verified(self):
        writer = FakeWriter("  " + FIXED + "  ")
        out = generate_correction(needs(), writer, self.verifier, model="model-x", prompt_version="c9")
        assert out.status == STATUS_VERIFIED and out.corrected == FIXED
        assert out.provenance == Provenance(ORIGIN_LLM, author="llm", model="model-x", prompt_version="c9")
        assert out.kind == KIND_SUBSTANTIVE
        assert out.metadata["attempts"] == 1
        assert len(writer.prompts) == 1
        assert CONTEXT[0] in writer.prompts[0] and QUESTION in writer.prompts[0]

    def test_retry_with_hint_after_ungrounded(self):
        writer = FakeWriter("Возврат за 90 дней. ЛОЖЬ", FIXED)
        out = generate_correction(needs(), writer, self.verifier)
        assert out.status == STATUS_VERIFIED and out.metadata["attempts"] == 2
        assert "Прошлая попытка содержала неподтверждённые утверждения" in writer.prompts[1]
        assert "Возврат за 90 дней. ЛОЖЬ" in writer.prompts[1]
        assert "неподтверждённые" not in writer.prompts[0]

    def test_ungrounded_after_all_attempts_is_not_exportable(self):
        writer = FakeWriter("ЛОЖЬ раз", "ЛОЖЬ два", "ЛОЖЬ три")
        out = generate_correction(needs(), writer, self.verifier, max_attempts=2)
        assert out.status == STATUS_UNGROUNDED and out.metadata["attempts"] == 2
        assert out.corrected == "ЛОЖЬ два"
        assert len(writer.prompts) == 2
        with pytest.raises(ValueError):
            to_eval_case(out)

    def test_hint_from_feedback_comment_is_used(self):
        writer = FakeWriter()
        generate_correction(needs(metadata={"hint": "срок другой"}), writer, self.verifier)
        assert "Замечание: срок другой" in writer.prompts[0]

    def test_writer_error_then_success(self):
        writer = FakeWriter(RuntimeError("boom"), FIXED)
        out = generate_correction(needs(), writer, self.verifier)
        assert out.status == STATUS_VERIFIED and out.metadata["attempts"] == 2

    def test_writer_always_fails(self):
        writer = FakeWriter(RuntimeError("a"), "   ")
        out = generate_correction(needs(reasons=("x",)), writer, self.verifier)
        assert out.status == STATUS_FAILED
        assert out.reasons == ("x", "writer_error:RuntimeError", "empty_output")
        assert out.corrected == ""
        assert out.metadata["attempts"] == 2
        assert self.check.calls == []

    def test_no_context_does_not_call_writer(self):
        writer = FakeWriter()
        out = generate_correction(needs(contexts=()), writer, self.verifier)
        assert out.status == STATUS_UNVERIFIABLE and out.reasons == ("no_context",)
        assert writer.prompts == []

    def test_incomplete_check_is_returned_without_retry(self):
        verifier = CorrectionVerifier("C", check_fn=ScriptedCheck(error=RuntimeError("down")))
        writer = FakeWriter()
        out = generate_correction(needs(), writer, verifier, max_attempts=3)
        assert out.status == STATUS_INCOMPLETE
        assert len(writer.prompts) == 1

    def test_guards(self):
        with pytest.raises(ValueError):
            generate_correction(pair(), FakeWriter(), self.verifier)
        with pytest.raises(ValueError):
            generate_correction(needs(), FakeWriter(), self.verifier, max_attempts=0)

    def test_input_is_not_mutated(self):
        p = needs(metadata={"hint": "h"})
        generate_correction(p, FakeWriter(), self.verifier)
        assert p.status == STATUS_NEEDS_CORRECTION and p.corrected == "" and "attempts" not in p.metadata


# ------------------------------------------------------------------------------------------
# Задание 2: обезличивание
# ------------------------------------------------------------------------------------------


@pytest.mark.unit
class TestSanitize:
    PHONE_PAIR = dict(
        question="Мой номер +79991234567, как вернуть товар?",
        bad="Позвоним на +79991234567 и вернём.",
        corrected="Напишите на ivan@mail.ru, вернём за 30 дней.",
        contexts=("Контакт: support@shop.ru", "Без данных"),
    )

    def make(self, **kw):
        d = self.PHONE_PAIR
        return pair(d["question"], d["bad"], d["corrected"], contexts=d["contexts"], **kw)

    def test_masks_every_text_field(self):
        out = sanitize_pair(self.make(metadata={"hint": "звоните +79990000000"}), FakeSanitizer())
        blob = " ".join([out.question, out.bad_answer, out.corrected, *out.contexts, out.metadata["hint"]])
        assert "+7999" not in blob and "@" not in blob
        assert "[PHONE]" in out.question and "[EMAIL]" in out.corrected and "[EMAIL]" in out.contexts[0]
        assert out.contexts[1] == "Без данных"
        assert out.metadata["hint"] == "звоните [PHONE]"

    def test_counts_by_type(self):
        out = sanitize_pair(self.make(metadata={"hint": "+79990000000"}), FakeSanitizer())
        assert out.metadata["pii_redacted"] == {"email": 2, "phone": 3}

    def test_counts_accumulate_with_previous(self):
        out = sanitize_pair(self.make(metadata={"pii_redacted": {"phone": 1}}), FakeSanitizer())
        assert out.metadata["pii_redacted"] == {"email": 2, "phone": 3}

    def test_identity_fields_unchanged(self):
        p = self.make(status=STATUS_VERIFIED, groundedness=0.9, trace_id="t9")
        out = sanitize_pair(p, FakeSanitizer())
        assert out.pair_id == p.pair_id and out.status == STATUS_VERIFIED and out.groundedness == 0.9
        assert out.trace_id == "t9" and out.source == p.source and out.provenance == p.provenance
        assert p.question == self.PHONE_PAIR["question"]

    def test_clean_pair_has_no_counter_and_empty_strings_are_not_sent(self):
        san = FakeSanitizer()
        p = pair("Вопрос", "Плохой", "", contexts=("", "Фрагмент"), status=STATUS_NEEDS_CORRECTION)
        out = sanitize_pair(p, san, mode="remove")
        assert "pii_redacted" not in out.metadata
        assert [t for t, _ in san.calls] == ["Вопрос", "Плохой", "Фрагмент"]
        assert {m for _, m in san.calls} == {"remove"}

    def test_failure_propagates(self):
        with pytest.raises(RuntimeError):
            sanitize_pair(self.make(), FakeSanitizer(fail_on="вернём"))


# ------------------------------------------------------------------------------------------
# Задание 2: экспорт
# ------------------------------------------------------------------------------------------


@pytest.mark.unit
class TestToEvalCase:
    def test_fields(self):
        p = verified(trace_id="t7", slices={"intent": "refund"}, metadata={"pii_redacted": {"phone": 1}},
                     provenance=Provenance(ORIGIN_LLM, model="m"))
        case = to_eval_case(p)
        assert case.case_id == p.pair_id
        assert case.input == QUESTION and case.reference_answer == FIXED
        assert tuple(case.reference_contexts) == tuple(CONTEXT)
        assert case.tags == (TAG_CORRECTION, f"source:{SOURCE_OPERATOR_EDIT}", f"kind:{KIND_SUBSTANTIVE}")
        assert dict(case.slices) == {"intent": "refund"}
        assert [c.name for c in case.criteria] == [CRITERION_NOT_KNOWN_BAD]
        meta = dict(case.metadata)
        assert meta == {
            "source": "correction",
            "correction_source": SOURCE_OPERATOR_EDIT,
            "origin": ORIGIN_LLM,
            "known_bad_answer": "Возврат за 14 дней.",
            "groundedness": 1.0,
            "trace_id": "t7",
            "pii_redacted": {"phone": 1},
        }

    def test_optional_fields_are_absent(self):
        case = to_eval_case(verified(kind=""))
        assert case.tags == (TAG_CORRECTION, f"source:{SOURCE_OPERATOR_EDIT}")
        assert "trace_id" not in case.metadata and "pii_redacted" not in case.metadata

    @pytest.mark.parametrize("status", [
        STATUS_PENDING, STATUS_UNGROUNDED, STATUS_UNVERIFIABLE, STATUS_INCOMPLETE, STATUS_NEEDS_CORRECTION, STATUS_FAILED,
    ])
    def test_only_verified_is_exported(self, status):
        with pytest.raises(ValueError):
            to_eval_case(pair(status=status))

    def test_empty_texts_rejected(self):
        with pytest.raises(ValueError):
            to_eval_case(verified(corrected=" "))


@pytest.mark.unit
@requires_dataset
class TestMerge:
    def base(self):
        return EvalDataset("support", (EvalCase("inc-1", "Как  ВЕРНУТЬ товар", reference_answer="Старый эталон"),
                                       EvalCase("inc-2", "Где мой заказ?", reference_answer="В кабинете")))

    def test_adds_new_cases(self):
        ds = self.base()
        p = verified("Сколько стоит доставка?", "Бесплатно")
        res = merge_into_dataset(ds, [p])
        assert res.added == (p.pair_id,)
        assert len(res.dataset) == 3 and len(ds) == 2
        assert res.dataset.get(p.pair_id).tags[0] == TAG_CORRECTION
        assert res.dataset.version != ds.version
        assert res.skipped == {}

    def test_skips_and_counts(self):
        ds = self.base()
        fresh = verified("Сколько стоит доставка?", "Бесплатно")
        res = merge_into_dataset(ds, [
            verified("Как вернуть товар?", "Плохо"),                          # вопрос уже есть в наборе
            pair("Новый вопрос", "ответ", status=STATUS_UNGROUNDED),          # не проверена
            fresh,
            fresh,                                                            # тот же pair_id второй раз
            verified("сколько СТОИТ доставка", "Другой плохой ответ"),        # тот же вопрос внутри пачки
        ])
        assert res.added == (fresh.pair_id,)
        assert dict(res.skipped) == {"duplicate_input": 2, "not_verified": 1, "duplicate_case": 1}

    def test_existing_case_id(self):
        ds = self.base().evolve(add=[to_eval_case(verified("Сколько стоит доставка?", "Бесплатно"))])
        again = verified("Другой вопрос про доставку?", "x", pair_id=make_pair_id("Сколько стоит доставка?", "Бесплатно"))
        res = merge_into_dataset(ds, [again])
        assert res.added == () and res.skipped == {"duplicate_case": 1}

    def test_nothing_to_add_returns_same_dataset(self):
        ds = self.base()
        res = merge_into_dataset(ds, [pair(status=STATUS_PENDING)])
        assert res.dataset is ds and res.added == ()
        assert res.skipped == {"not_verified": 1}
        assert merge_into_dataset(ds, []).dataset is ds


@pytest.mark.unit
class TestPreference:
    def test_render_prompt(self):
        assert render_prompt("Вопрос?", ["А", " ", "Б"]) == "Контекст:\n[1] А\n[2] Б\n\nВопрос: Вопрос?"
        assert render_prompt("Вопрос?", []) == "Вопрос: Вопрос?"
        assert render_prompt("Вопрос?", ["", " "]) == "Вопрос: Вопрос?"

    def test_record(self):
        p = verified(provenance=Provenance(ORIGIN_LLM, model="m"))
        rec = to_preference_record(p)
        assert rec["chosen"] == FIXED and rec["rejected"] == "Возврат за 14 дней."
        assert rec["prompt"] == render_prompt(QUESTION, CONTEXT)
        assert rec["metadata"] == {
            "pair_id": p.pair_id, "source": SOURCE_OPERATOR_EDIT, "kind": KIND_SUBSTANTIVE,
            "origin": ORIGIN_LLM, "groundedness": 1.0,
        }
        assert to_preference_record(p, include_context=False)["prompt"] == f"Вопрос: {QUESTION}"

    def test_record_guards(self):
        with pytest.raises(ValueError):
            to_preference_record(pair(status=STATUS_UNGROUNDED))
        with pytest.raises(ValueError):
            to_preference_record(verified(bad="возврат ТОВАРА возможен в течение 30 дней с момента получения. "
                                              "Деньги вернутся на карту в течение 10 дней"))

    def test_write_filters_sorts_and_roundtrips(self, tmp_path):
        a = verified("Вопрос А", "плохо А")
        b = verified("Вопрос Б", "плохо Б")
        style = verified("Вопрос В", "плохо В", kind=KIND_STYLISTIC)
        junk = pair("Вопрос Г", "плохо Г", status=STATUS_UNGROUNDED)
        same = verified("Вопрос Д", FIXED)
        path = tmp_path / "out" / "pref.jsonl"
        n = write_preference_jsonl([b, style, junk, same, a], path)
        assert n == 2
        rows = read_preference_jsonl(path)
        assert [r["metadata"]["pair_id"] for r in rows] == sorted([a.pair_id, b.pair_id])
        assert set(rows[0]) == {"prompt", "chosen", "rejected", "metadata"}
        assert write_preference_jsonl([b, style, a], path, include_stylistic=True) == 3
        assert len(read_preference_jsonl(path)) == 3

    def test_file_format(self, tmp_path):
        path = tmp_path / "pref.jsonl"
        write_preference_jsonl([verified("Вопрос А", "плохо А")], path, include_context=False)
        raw = path.read_bytes().decode("utf-8")
        assert "Вопрос А" in raw and "\\u" not in raw
        assert raw.endswith("\n") and raw.count("\n") == 1
        assert json.loads(raw)["prompt"] == "Вопрос: Вопрос А"
        assert not list(tmp_path.glob("*.tmp"))

    def test_deterministic_regardless_of_order(self, tmp_path):
        ps = [verified(f"Вопрос {i}", f"плохо {i}") for i in range(5)]
        write_preference_jsonl(ps, tmp_path / "a.jsonl")
        write_preference_jsonl(list(reversed(ps)), tmp_path / "b.jsonl")
        assert (tmp_path / "a.jsonl").read_bytes() == (tmp_path / "b.jsonl").read_bytes()

    def test_empty_result(self, tmp_path):
        path = tmp_path / "e.jsonl"
        assert write_preference_jsonl([pair(status=STATUS_PENDING)], path) == 0
        assert path.read_text(encoding="utf-8") == ""


@pytest.mark.unit
class TestVary:
    def test_substitutes_everywhere(self):
        p = pair(bad="Возврат за 14 дней.", corrected="Возврат за 30 дней.", contexts=("Срок: 30 дней.",),
                 status=STATUS_VERIFIED, groundedness=1.0, question="Можно вернуть за 30 дней?")
        out = vary_pair(p, "30 дней", ["60 дней", "45 дней", "30 дней", "60 дней", ""])
        assert [v.corrected for v in out] == ["Возврат за 60 дней.", "Возврат за 45 дней."]
        assert out[0].contexts == ("Срок: 60 дней.",)
        assert out[0].question == "Можно вернуть за 60 дней?"
        for v in out:
            assert v.status == STATUS_PENDING and v.groundedness is None and v.reasons == ()
            assert v.provenance.origin == ORIGIN_TEMPLATE
            assert v.metadata["template_of"] == p.pair_id
            assert v.pair_id != p.pair_id
        assert len({v.pair_id for v in out}) == 2

    def test_absent_value_gives_nothing(self):
        assert vary_pair(pair(), "не встречается", ["x"]) == []
        assert vary_pair(pair(), "", ["x"]) == []


# ------------------------------------------------------------------------------------------
# Задание 2: конвейер
# ------------------------------------------------------------------------------------------


@pytest.mark.unit
class TestPipeline:
    def test_end_to_end_statuses(self):
        check = ScriptedCheck(lying_report)
        verifier = CorrectionVerifier("C", check_fn=check)
        writer = FakeWriter(FIXED)
        ok = pair("Вопрос 1", "плохо 1")
        bad = pair("Вопрос 2", "плохо 2", corrected="ЛОЖЬ")
        gen = needs(question="Вопрос 3", bad_answer="плохо 3", pair_id=make_pair_id("Вопрос 3", "плохо 3"))
        done = pair("Вопрос 4", "плохо 4", status=STATUS_UNVERIFIABLE)
        report = run_pipeline([ok, bad, gen, done], verifier=verifier, writer=writer)
        assert [p.status for p in report.pairs] == [
            STATUS_VERIFIED, STATUS_UNGROUNDED, STATUS_VERIFIED, STATUS_UNVERIFIABLE]
        assert report.status_counts == {STATUS_UNGROUNDED: 1, STATUS_UNVERIFIABLE: 1, STATUS_VERIFIED: 2}
        assert list(report.status_counts) == sorted(report.status_counts)
        assert [p.question for p in report.verified] == ["Вопрос 1", "Вопрос 3"]
        assert len(check.calls) == 3          # уже решённая пара не перепроверяется
        assert report.dropped == {}

    def test_needs_correction_without_writer_stays(self):
        report = run_pipeline([needs()], verifier=CorrectionVerifier("C", check_fn=ScriptedCheck()))
        assert report.pairs[0].status == STATUS_NEEDS_CORRECTION
        assert report.status_counts == {STATUS_NEEDS_CORRECTION: 1}

    def test_duplicates_are_merged_before_any_paid_call(self):
        check = ScriptedCheck()
        verifier = CorrectionVerifier("C", check_fn=check)
        a = pair(source=SOURCE_FEEDBACK)
        b = pair(source=SOURCE_OPERATOR_EDIT)
        report = run_pipeline([a, b, a], verifier=verifier)
        assert len(report.pairs) == 1 and report.dropped == {"duplicate": 2}
        assert len(check.calls) == 1

    def test_sanitize_happens_before_writer_and_checker(self):
        check = ScriptedCheck()
        verifier = CorrectionVerifier("C", check_fn=check)
        writer = FakeWriter(FIXED)
        san = FakeSanitizer()
        raw_q = "Звоните +79991234567, как вернуть?"
        p1 = pair(raw_q, "плохо", corrected="Ответ для ivan@mail.ru")
        p2 = needs(question=raw_q + " ещё", bad_answer="плохо 2", pair_id="corr-aaaaaaaaaaaa",
                   metadata={"hint": "мой +79991234567"})
        report = run_pipeline([p1, p2], verifier=verifier, sanitizer=san, writer=writer, mode="mask")
        assert "ivan@mail.ru" not in check.calls[0]["answer"]
        assert "+7999" not in writer.prompts[0]
        assert "[PHONE]" in writer.prompts[0]
        for p in report.pairs:
            assert "+7999" not in p.question + p.bad_answer + p.corrected
        assert report.pairs[0].metadata["pii_redacted"]["email"] == 1
        assert {m for _, m in san.calls} == {"mask"}

    def test_sanitizer_failure_drops_pair_and_does_not_leak(self, caplog):
        verifier = CorrectionVerifier("C", check_fn=ScriptedCheck())
        secret = "+79991234567"
        broken = pair(f"Мой номер {secret}", "плохо")
        fine = pair("Чистый вопрос", "плохо 2")
        san = FakeSanitizer(fail_on="Мой номер")
        with caplog.at_level(logging.DEBUG):
            report = run_pipeline([broken, fine], verifier=verifier, sanitizer=san)
        assert [p.question for p in report.pairs] == ["Чистый вопрос"]
        assert report.dropped == {"sanitize_error": 1}
        assert secret not in caplog.text

    def test_order_is_preserved(self):
        verifier = CorrectionVerifier("C", check_fn=ScriptedCheck())
        ps = [pair(f"Вопрос {i}", f"плохо {i}") for i in (3, 1, 2)]
        report = run_pipeline(ps, verifier=verifier)
        assert [p.question for p in report.pairs] == ["Вопрос 3", "Вопрос 1", "Вопрос 2"]

    def test_full_flow_to_exports(self, tmp_path):
        verifier = CorrectionVerifier("C", check_fn=ScriptedCheck(lying_report))
        edits = [edit(f"t{i}", question=f"Вопрос {i}", final=DRAFT.replace("14 дней", f"{30 + i} дней"),
                      contexts=tuple(CONTEXT)) for i in range(3)]
        collected = pairs_from_edits(edits)
        report = run_pipeline(collected.pairs, verifier=verifier)
        assert len(report.verified) == 3
        n = write_preference_jsonl(report.verified, tmp_path / "p.jsonl")
        assert n == 3
        assert all(to_eval_case(p).tags[0] == TAG_CORRECTION for p in report.verified)


# ------------------------------------------------------------------------------------------
# Реальные модули предыдущих уроков (нужны задания 3.4 и курса 3)
# ------------------------------------------------------------------------------------------


@pytest.mark.integration
class TestWithCourseModules:
    class OverlapChecker:
        """Подтверждает утверждение, если все его числа есть в контексте."""

        def check(self, claim, context):
            numbers = set(re.findall(r"\d+", claim))
            joined = " ".join(context)
            ok = all(n in joined for n in numbers)
            return ClaimVerdict(STATUS_SUPPORTED if ok else STATUS_NOT_FOUND)

    def test_real_check_answer(self):
        from app.evaluation.hallucination import check_answer

        probe = None
        try:
            probe = check_answer("Возврат за 30 дней.", CONTEXT, checker=self.OverlapChecker())
        except NotImplementedError:
            pass
        if probe is None:
            pytest.skip("check_answer — скелет: сначала задание 3.4")
        verifier = CorrectionVerifier(self.OverlapChecker())
        good = verifier.verify(pair(corrected="Возврат товара возможен в течение 30 дней."))
        assert good.status == STATUS_VERIFIED
        bad = verifier.verify(pair(corrected="Возврат товара возможен в течение 90 дней."))
        assert bad.status == STATUS_UNGROUNDED

    def test_real_pii_sanitizer(self):
        from app.ingestion.pii_sanitizer import PIISanitizer

        san = PIISanitizer()
        probe = None
        try:
            probe = san.sanitize("Почта ivan@mail.ru", "mask")
        except NotImplementedError:
            pass
        if not probe:
            pytest.skip("PIISanitizer — скелет: сначала задание курса 3")
        out = sanitize_pair(pair("Моя почта ivan@mail.ru, как вернуть?", "плохо"), san)
        assert "ivan@mail.ru" not in out.question
        assert out.metadata["pii_redacted"]["email"] == 1
