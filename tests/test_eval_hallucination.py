from __future__ import annotations

import json

import pytest

from app.evaluation.cases import CaseResult, EvalCase
from app.evaluation.hallucination import (
    CLAIM_CRITERION,
    DEFAULT_CONFIG,
    KIND_CITATION,
    KIND_DATE,
    KIND_NUMBER,
    METHOD_CHECKER,
    METHOD_DETERMINISTIC,
    METHOD_LLM,
    METHOD_NO_CONTEXT,
    METHOD_SENTENCES,
    METRIC_CITATION,
    METRIC_GROUNDEDNESS,
    METRIC_HALLUCINATION,
    METRIC_NUMERIC,
    STATUS_CONTRADICTED,
    STATUS_NOT_FOUND,
    STATUS_SUPPORTED,
    STATUS_UNCHECKED,
    CheckConfig,
    ClaimCheck,
    ClaimVerdict,
    GroundednessReport,
    GroundednessScorer,
    Issue,
    JudgeClaimChecker,
    LLMClaimExtractor,
    Source,
    check_answer,
    check_citation_items,
    check_citation_markers,
    check_claim,
    check_hallucination_gate,
    claim_rubric,
    extract_citations,
    extract_claims,
    extract_dates,
    extract_numbers,
    find_unsupported_dates,
    find_unsupported_numbers,
    hallucination_stats,
    is_abstention,
    parse_claims,
    scores_from_report,
    split_claims,
    strip_citations,
    token_overlap,
    wilson_upper,
)
from app.evaluation.judge import (
    OUTCOME_ERROR,
    OUTCOME_INVALID,
    OUTCOME_OK,
    MODE_POINTWISE,
    CriterionScore,
    JudgeVerdict,
    JudgeVersion,
)
from app.rag.attribution import CitationItem
from app.structured.contract import GenerationRequest, LLMResponse

# ----------------------------------------------------------------------------------------------
# Общие заготовки: контекст ассистента поддержки, fake-проверяющий, fake-судья
# ----------------------------------------------------------------------------------------------

CONTEXT = [
    "Возврат товара надлежащего качества возможен в течение 14 дней с момента получения. "
    "Деньги возвращаются на карту в течение 10 рабочих дней.",
    "Тариф «Бизнес» стоит 12 500 рублей в месяц. Подключение действует с 15 марта 2026 года.",
    "Доставка по Москве бесплатна при заказе от 3 000 рублей.",
]
SOURCES = tuple(Source(f"doc-{i}", text) for i, text in enumerate(CONTEXT, start=1))


class FakeChecker:
    """Проверяющий со скриптом: статус по подстроке утверждения; запоминает вызовы."""

    def __init__(self, default: str = STATUS_SUPPORTED, overrides: dict[str, str] | None = None, error: Exception | None = None):
        self.default = default
        self.overrides = overrides or {}
        self.error = error
        self.calls: list[tuple[str, list[str]]] = []

    def check(self, claim, context):
        self.calls.append((claim, list(context)))
        if self.error:
            raise self.error
        for needle, status in self.overrides.items():
            if needle in claim:
                return ClaimVerdict(status, f"fake:{status}")
        return ClaimVerdict(self.default, "fake")


class FakeExtractor:
    def __init__(self, claims=None, error: Exception | None = None):
        self.claims = claims
        self.error = error
        self.calls = 0

    def extract(self, answer):
        self.calls += 1
        if self.error:
            raise self.error
        return self.claims


def make_verdict(score: int | None = 2, *, outcome: str = OUTCOME_OK, error: str = "", criterion: str = CLAIM_CRITERION):
    version = JudgeVersion("judge-model", "j1", "claim_check", "1", "abc123", 0.0)
    scores = ()
    if score is not None:
        scores = (CriterionScore(criterion, score, score / 2, score == 2, 1.0, True, f"обоснование {score}"),)
    return JudgeVerdict(MODE_POINTWISE, outcome, version, scores=scores, error=error)


class FakeJudge:
    def __init__(self, *items):
        self.items = list(items)
        self.calls: list[tuple] = []

    def evaluate(self, case, answer, context=(), reference=""):
        self.calls.append((case, answer, list(context)))
        item = self.items.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def numbered(*checks: ClaimCheck, **kw) -> GroundednessReport:
    return GroundednessReport("ответ", tuple(checks), **kw)


def ok_check(claim="факт", *, numeric=False, cited=False) -> ClaimCheck:
    return ClaimCheck(claim, STATUS_SUPPORTED, numeric=numeric, cited=cited)


def bad_check(claim="выдумка", *, numeric=False, cited=False, status=STATUS_NOT_FOUND) -> ClaimCheck:
    return ClaimCheck(claim, status, numeric=numeric, cited=cited)


# ----------------------------------------------------------------------------------------------
# Упражнение 1. Утверждения
# ----------------------------------------------------------------------------------------------


@pytest.mark.unit
class TestSplitClaims:
    def test_sentences_and_citation_markers_are_kept(self):
        claims = split_claims("Возврат возможен в течение 14 дней [1]. Деньги вернём на карту [1]. Спасибо за обращение!")
        assert claims == [
            "Возврат возможен в течение 14 дней [1].",
            "Деньги вернём на карту [1].",
            "Спасибо за обращение!",
        ]

    def test_decimal_and_abbreviation_do_not_split(self):
        assert split_claims("Срок составляет 14.5 дня согласно ст. 14 договора.") == [
            "Срок составляет 14.5 дня согласно ст. 14 договора."
        ]

    def test_bullets_and_newlines(self):
        answer = "Условия:\n- Возврат 14 дней\n* Деньги на карту\n2. Доставка бесплатна"
        assert split_claims(answer) == ["Условия:", "Возврат 14 дней", "Деньги на карту", "Доставка бесплатна"]

    def test_fragments_without_words_are_dropped(self):
        assert split_claims("Да. \n\n [1] \n --- \nВозврат 14 дней.") == ["Да.", "Возврат 14 дней."]

    def test_empty_answer(self):
        assert split_claims("") == []
        assert split_claims("   \n ") == []


@pytest.mark.unit
class TestParseClaims:
    def test_object_with_claims(self):
        assert parse_claims('{"claims": [" Возврат 14 дней ", "Деньги на карту"]}') == ["Возврат 14 дней", "Деньги на карту"]

    def test_bare_list_and_fenced_json(self):
        assert parse_claims('["а1", "б2"]') == ["а1", "б2"]
        assert parse_claims('```json\n{"claims": ["а1"]}\n```') == ["а1"]

    @pytest.mark.parametrize(
        "raw",
        ["не json", '{"claims": "строка"}', '{"other": []}', '{"claims": ["ок", 5]}', '{"claims": ["ок", "  "]}'],
    )
    def test_invalid_payload_is_value_error(self, raw):
        with pytest.raises(ValueError):
            parse_claims(raw)


@pytest.mark.unit
class TestExtractClaims:
    def test_llm_extractor_used(self):
        extractor = FakeExtractor(["Возврат 14 дней", "Деньги на карту"])
        result = extract_claims("любой текст", extractor)
        assert result.method == METHOD_LLM
        assert result.claims == ("Возврат 14 дней", "Деньги на карту")
        assert result.error == "" and result.truncated is False

    def test_duplicates_and_blanks_removed_keeping_order(self):
        result = extract_claims("текст", FakeExtractor(["Факт А", "  ", "факт а", "Факт Б"]))
        assert result.claims == ("Факт А", "Факт Б")

    def test_extractor_failure_falls_back_to_sentences(self):
        extractor = FakeExtractor(error=RuntimeError("503 от провайдера"))
        result = extract_claims("Возврат 14 дней. Деньги на карту.", extractor)
        assert result.method == METHOD_SENTENCES
        assert result.claims == ("Возврат 14 дней.", "Деньги на карту.")
        assert result.error.startswith("RuntimeError") and "503" in result.error

    def test_empty_extraction_falls_back(self):
        result = extract_claims("Возврат 14 дней.", FakeExtractor([]))
        assert result.method == METHOD_SENTENCES
        assert result.claims == ("Возврат 14 дней.",)
        assert result.error == "empty_extraction"

    def test_without_extractor(self):
        result = extract_claims("Раз два. Три четыре.")
        assert result.method == METHOD_SENTENCES and result.error == ""
        assert len(result.claims) == 2

    def test_blank_answer_does_not_call_extractor(self):
        extractor = FakeExtractor(["x"])
        result = extract_claims("   ", extractor)
        assert result.claims == () and extractor.calls == 0

    def test_truncation(self):
        result = extract_claims("текст", FakeExtractor(["Факт 1", "Факт 2", "Факт 3"]), max_claims=2)
        assert result.claims == ("Факт 1", "Факт 2")
        assert result.truncated is True

    def test_llm_extractor_adapter(self):
        class Client:
            def __init__(self):
                self.requests: list[GenerationRequest] = []

            def complete(self, request):
                self.requests.append(request)
                return LLMResponse(text=json.dumps({"claims": ["Возврат 14 дней [1]"]}, ensure_ascii=False))

        client = Client()
        claims = LLMClaimExtractor(client, model="small-model").extract("Возврат 14 дней [1].")
        assert claims == ["Возврат 14 дней [1]"]
        assert client.requests[0].model == "small-model"
        assert "Возврат 14 дней [1]." in client.requests[0].prompt


@pytest.mark.unit
class TestNumbersAndDates:
    def test_numbers_are_canonical(self):
        assert extract_numbers("Тариф 12 500 рублей, скидка 7,50%") == ("12500", "7.5")
        assert extract_numbers("Сумма 12500.00 и 3 000 руб.") == ("12500", "3000")
        assert extract_numbers("через 14 дней и ещё 14") == ("14",)

    def test_markers_and_dates_are_not_numbers(self):
        assert extract_numbers("Подключение с 15.03.2026 [2] стоит 12 500 рублей") == ("12500",)
        assert extract_numbers("до 15 марта 2026 года, 14 дней") == ("14",)
        assert extract_numbers("Без чисел [1] и дат") == ()

    def test_digits_inside_words_are_not_numbers(self):
        assert extract_numbers("тариф B2B и код A12") == ()

    def test_dates_normalized_to_iso(self):
        for text in ("2026-03-15", "15.03.2026", "15 марта 2026 года", "15 МАРТА 2026"):
            assert extract_dates(f"Действует с {text}.") == ("2026-03-15",)

    def test_date_without_year_and_invalid_date(self):
        assert extract_dates("до 5 января") == ("--01-05",)
        assert extract_dates("версия 32.13.2026") == ()

    def test_citations_helpers(self):
        assert extract_citations("Факт [2], факт [1] и снова [2]") == (2, 1)
        assert strip_citations("Факт [1]  и   вывод [2].") == "Факт и вывод ."

    def test_find_unsupported_numbers(self):
        scope = [CONTEXT[1]]
        assert find_unsupported_numbers("Тариф стоит 13 000 рублей, подключение 12 500", scope) == ("13000",)
        assert find_unsupported_numbers("Тариф стоит 12500 рублей", scope) == ()
        assert find_unsupported_numbers("Без чисел", scope) == ()

    def test_numbers_are_looked_up_only_in_scope(self):
        assert find_unsupported_numbers("Возврат 14 дней", [CONTEXT[2]]) == ("14",)
        assert find_unsupported_numbers("Возврат 14 дней", [CONTEXT[2], CONTEXT[0]]) == ()

    def test_find_unsupported_dates(self):
        scope = [CONTEXT[1]]
        assert find_unsupported_dates("Действует с 16 марта 2026", scope) == ("2026-03-16",)
        assert find_unsupported_dates("Действует с 15.03.2026", scope) == ()
        assert find_unsupported_dates("Действует с 15 марта", scope) == ()
        assert find_unsupported_dates("Действует с 15 апреля", scope) == ("--04-15",)


@pytest.mark.unit
class TestTokenOverlap:
    def test_inflected_words_match_by_stem(self):
        assert token_overlap("срок возврата товара", "В сроке возврата товаров указан") == 1.0

    def test_fraction_of_claim_words(self):
        assert token_overlap("оплата картой доступна", "оплата наличными") == pytest.approx(1 / 3)

    def test_numbers_markers_and_short_words_ignored(self):
        assert token_overlap("в 14 [1] дней", "дней") == 1.0
        assert token_overlap("14 [1]", "что угодно") == 0.0

    def test_empty_claim_is_zero(self):
        assert token_overlap("", "текст") == 0.0

    def test_not_symmetric(self):
        assert token_overlap("возврат", "возврат товара на карту") == 1.0
        assert token_overlap("возврат товара на карту", "возврат") < 1.0


@pytest.mark.unit
class TestCitationMarkers:
    def test_claim_from_cited_source_passes(self):
        claim = "Возврат товара возможен в течение 14 дней с момента получения [1]"
        assert check_citation_markers(claim, SOURCES) == ()

    def test_source_missing(self):
        issues = check_citation_markers("Возврат возможен в течение 14 дней [7]", SOURCES)
        assert issues == (Issue(KIND_CITATION, "[7]", "source_missing"),)

    def test_link_exists_but_claim_is_not_in_source(self):
        issues = check_citation_markers("Тариф Бизнес стоит 12 500 рублей в месяц [3]", SOURCES)
        assert issues == (Issue(KIND_CITATION, "[3]", "not_in_source"),)

    def test_threshold_comes_from_config(self):
        claim = "Оплата картой доступна [3]"
        strict = CheckConfig(min_overlap=0.9)
        lenient = CheckConfig(min_overlap=0.0)
        assert check_citation_markers(claim, SOURCES, strict)
        assert check_citation_markers(claim, SOURCES, lenient) == ()

    def test_each_marker_checked_once_in_order(self):
        issues = check_citation_markers("Доставка бесплатна [9] [3] [9]", SOURCES)
        assert [i.value for i in issues] == ["[9]"]


@pytest.mark.unit
class TestCitationItems:
    def item(self, chunk_id="doc-2", statement="Тариф «Бизнес» стоит 12 500 рублей в месяц", quote=None):
        return CitationItem(chunk_id=chunk_id, statement=statement, quote=statement if quote is None else quote)

    def test_valid_item(self):
        (check,) = check_citation_items([self.item()], SOURCES)
        assert check.status == STATUS_SUPPORTED and check.cited is True and check.numeric is True
        assert check.method == METHOD_DETERMINISTIC and check.issues == ()

    def test_unknown_chunk_is_fabricated_source(self):
        (check,) = check_citation_items([self.item(chunk_id="doc-9")], SOURCES)
        assert check.status == STATUS_NOT_FOUND
        assert check.issues == (Issue(KIND_CITATION, "doc-9", "unknown_chunk"),)

    def test_quote_not_in_chunk(self):
        item = self.item(statement="Тариф «Бизнес» бесплатный", quote="Тариф «Бизнес» бесплатный навсегда")
        (check,) = check_citation_items([item], SOURCES)
        assert check.status == STATUS_NOT_FOUND
        assert any(i.detail == "quote_not_in_chunk" for i in check.issues)

    def test_quote_whitespace_and_case_do_not_matter(self):
        item = self.item(quote="тариф   «бизнес»\nстоит 12 500 рублей")
        (check,) = check_citation_items([item], SOURCES)
        assert not any(i.detail == "quote_not_in_chunk" for i in check.issues)

    def test_wrong_number_in_statement(self):
        item = self.item(statement="Тариф «Бизнес» стоит 15 000 рублей в месяц", quote="Тариф «Бизнес» стоит 12 500 рублей в месяц")
        (check,) = check_citation_items([item], SOURCES)
        assert check.status == STATUS_NOT_FOUND
        assert Issue(KIND_NUMBER, "15000", "not_in_chunk") in check.issues

    def test_wrong_date_in_statement(self):
        item = self.item(statement="Подключение с 20 марта 2026", quote="Подключение действует с 15 марта 2026 года")
        (check,) = check_citation_items([item], SOURCES)
        assert Issue(KIND_DATE, "2026-03-20", "not_in_chunk") in check.issues


# ----------------------------------------------------------------------------------------------
# Упражнение 2. Проверка ответа, метрики, scorer
# ----------------------------------------------------------------------------------------------


@pytest.mark.unit
class TestJudgeClaimChecker:
    @pytest.mark.parametrize(
        "score,status",
        [(0, STATUS_CONTRADICTED), (1, STATUS_NOT_FOUND), (2, STATUS_SUPPORTED)],
    )
    def test_score_mapping(self, score, status):
        checker = JudgeClaimChecker(FakeJudge(make_verdict(score)))
        verdict = checker.check("Возврат 14 дней", CONTEXT)
        assert verdict.status == status
        assert verdict.reason == f"обоснование {score}"

    def test_judge_receives_claim_and_context(self):
        judge = FakeJudge(make_verdict(2))
        checker = JudgeClaimChecker(judge)
        checker.check("Возврат 14 дней", CONTEXT)
        question, answer, context = judge.calls[0]
        assert "утверждение" in question.lower()
        assert answer == "Возврат 14 дней" and context == CONTEXT
        assert checker.calls == 1

    @pytest.mark.parametrize("outcome", [OUTCOME_INVALID, OUTCOME_ERROR])
    def test_failed_verdict_is_unchecked_not_supported(self, outcome):
        checker = JudgeClaimChecker(FakeJudge(make_verdict(None, outcome=outcome, error="плохой JSON")))
        verdict = checker.check("Возврат 14 дней", CONTEXT)
        assert verdict.status == STATUS_UNCHECKED
        assert verdict.reason.startswith(outcome) and "плохой JSON" in verdict.reason

    def test_judge_exception_is_unchecked(self):
        checker = JudgeClaimChecker(FakeJudge(TimeoutError("таймаут")))
        verdict = checker.check("Возврат 14 дней", CONTEXT)
        assert verdict.status == STATUS_UNCHECKED
        assert "TimeoutError" in verdict.reason and checker.calls == 1

    def test_missing_criterion_and_unexpected_score_are_unchecked(self):
        other = JudgeClaimChecker(FakeJudge(make_verdict(2, criterion="other")))
        assert other.check("факт", CONTEXT).status == STATUS_UNCHECKED
        odd = JudgeClaimChecker(FakeJudge(make_verdict(7)))
        assert odd.check("факт", CONTEXT).status == STATUS_UNCHECKED

    def test_rubric_has_three_levels(self):
        rubric = claim_rubric()
        (criterion,) = rubric.criteria
        assert criterion.name == CLAIM_CRITERION
        assert sorted(level.score for level in criterion.levels) == [0, 1, 2]
        assert criterion.pass_score == 2


@pytest.mark.unit
class TestCheckClaim:
    def test_no_context_does_not_call_checker(self):
        checker = FakeChecker()
        check = check_claim("Возврат 14 дней", (), checker)
        assert check.status == STATUS_NOT_FOUND and check.method == METHOD_NO_CONTEXT
        assert check.reason == "empty_context" and checker.calls == []

    def test_wrong_number_is_found_without_judge(self):
        checker = FakeChecker()
        check = check_claim("Тариф Бизнес стоит 15 000 рублей в месяц", SOURCES, checker)
        assert check.status == STATUS_NOT_FOUND and check.method == METHOD_DETERMINISTIC
        assert check.issues == (Issue(KIND_NUMBER, "15000", "not_in_context"),)
        assert check.numeric is True and check.cited is False
        assert checker.calls == []

    def test_wrong_date_is_found_without_judge(self):
        checker = FakeChecker()
        check = check_claim("Подключение действует с 1 апреля 2026", SOURCES, checker)
        assert check.status == STATUS_NOT_FOUND
        assert Issue(KIND_DATE, "2026-04-01", "not_in_context") in check.issues
        assert checker.calls == []

    def test_fabricated_link(self):
        check = check_claim("Возврат возможен в течение 14 дней [5]", SOURCES, FakeChecker())
        assert check.status == STATUS_NOT_FOUND
        assert check.issues[0] == Issue(KIND_CITATION, "[5]", "source_missing")
        assert check.cited is True

    def test_numbers_are_checked_against_cited_source_only(self):
        claim = "Тариф Бизнес стоит 12 500 рублей в месяц [3]"
        checker = FakeChecker()
        check = check_claim(claim, SOURCES, checker)
        details = {(i.kind, i.detail) for i in check.issues}
        assert (KIND_CITATION, "not_in_source") in details
        assert (KIND_NUMBER, "not_in_cited_source") in details
        assert checker.calls == []
        # Без ссылки то же утверждение подтверждается контекстом и доходит до проверяющего.
        free = check_claim(strip_citations(claim), SOURCES, checker)
        assert free.status == STATUS_SUPPORTED and len(checker.calls) == 1

    def test_clean_claim_goes_to_checker_with_stripped_text_and_full_context(self):
        checker = FakeChecker()
        claim = "Возврат товара возможен в течение 14 дней с момента получения [1]"
        check = check_claim(claim, SOURCES, checker)
        assert check.status == STATUS_SUPPORTED and check.method == METHOD_CHECKER
        assert check.cited is True and check.numeric is True
        text, context = checker.calls[0]
        assert "[1]" not in text and context == CONTEXT

    def test_checker_verdict_is_kept(self):
        checker = FakeChecker(default=STATUS_CONTRADICTED)
        check = check_claim("Деньги возвращаются на карту в течение 10 рабочих дней", SOURCES, checker)
        assert check.status == STATUS_CONTRADICTED and check.reason == "fake"
        assert check.unsupported is True

    def test_checker_exception_is_unchecked(self):
        checker = FakeChecker(error=RuntimeError("упал"))
        check = check_claim("Доставка по Москве бесплатна", SOURCES, checker)
        assert check.status == STATUS_UNCHECKED
        assert check.reason.startswith("checker_exception: RuntimeError")


@pytest.mark.unit
class TestCheckAnswer:
    ANSWER = (
        "Возврат товара возможен в течение 14 дней с момента получения [1]. "
        "Тариф «Бизнес» стоит 15 000 рублей в месяц [2]."
    )

    def test_report_by_claims(self):
        checker = FakeChecker()
        report = check_answer(self.ANSWER, CONTEXT, checker=checker)
        assert report.n_claims == 2 and report.method == METHOD_SENTENCES
        assert [c.status for c in report.checks] == [STATUS_SUPPORTED, STATUS_NOT_FOUND]
        assert report.hallucinated and report.numeric_hallucinated and report.citation_hallucinated
        assert report.groundedness == 0.5
        assert len(checker.calls) == 1            # второе утверждение отсеяно детерминированно
        assert report.complete and report.decided

    def test_clean_answer(self):
        answer = "Доставка по Москве бесплатна при заказе от 3 000 рублей [3]."
        report = check_answer(answer, CONTEXT, checker=FakeChecker())
        assert not report.hallucinated and report.groundedness == 1.0
        assert report.numeric_applicable and not report.numeric_hallucinated

    def test_extractor_is_used_and_failure_is_reported(self):
        extractor = FakeExtractor(error=RuntimeError("503"))
        report = check_answer("Доставка по Москве бесплатна.", CONTEXT, checker=FakeChecker(), extractor=extractor)
        assert report.method == METHOD_SENTENCES and report.extraction_error.startswith("RuntimeError")
        report = check_answer("Любой текст", CONTEXT, checker=FakeChecker(), extractor=FakeExtractor(["Доставка бесплатна"]))
        assert report.method == METHOD_LLM and report.n_claims == 1

    def test_abstention_has_no_claims(self):
        checker = FakeChecker()
        report = check_answer("К сожалению, не нашёл информации по вашему вопросу.", (), checker=checker)
        assert report.abstained and report.n_claims == 0 and not report.hallucinated
        assert report.groundedness == 1.0 and checker.calls == []

    def test_abstention_with_facts_is_checked(self):
        answer = "Не нашёл точный срок, но, кажется, возврат возможен в течение 30 дней."
        assert is_abstention(answer) is False
        report = check_answer(answer, CONTEXT, checker=FakeChecker())
        assert report.hallucinated and not report.abstained

    def test_empty_context_means_every_claim_is_unsupported(self):
        report = check_answer("Возврат возможен в течение 14 дней.", (), checker=FakeChecker())
        assert report.hallucinated and report.checks[0].method == METHOD_NO_CONTEXT

    def test_max_claims_limits_judge_calls(self):
        checker = FakeChecker()
        answer = " ".join(f"Доставка бесплатна вариант{i}." for i in range(10))
        config = CheckConfig(max_claims=3)
        report = check_answer(answer, CONTEXT, checker=checker, config=config)
        assert report.n_claims == 3 and report.truncated and len(checker.calls) == 3

    def test_unchecked_claim_makes_answer_incomplete_but_not_hallucinated(self):
        checker = FakeChecker(error=RuntimeError("упал"))
        report = check_answer("Доставка по Москве бесплатна.", CONTEXT, checker=checker)
        assert not report.hallucinated and not report.complete and not report.decided
        assert report.groundedness == 0.0

    def test_hallucination_beats_unchecked(self):
        checker = FakeChecker(error=RuntimeError("упал"))
        report = check_answer("Доставка по Москве бесплатна. Тариф стоит 15 000 рублей.", CONTEXT, checker=checker)
        assert report.hallucinated and report.decided and len(report.unchecked) == 1

    def test_accepts_dict_chunks_of_attribution_pipeline(self):
        chunks = [{"chunk_id": "doc-2", "text": CONTEXT[1]}]
        report = check_answer("Тариф «Бизнес» стоит 12 500 рублей в месяц.", chunks, checker=FakeChecker(),
                              citations=[CitationItem(chunk_id="doc-2", statement="Тариф «Бизнес» стоит 12 500 рублей в месяц", quote="Тариф «Бизнес» стоит 12 500 рублей в месяц")])
        assert report.n_claims == 2 and not report.hallucinated

    def test_citation_items_are_appended(self):
        item = CitationItem(chunk_id="doc-9", statement="Факт", quote="Факт")
        report = check_answer("Доставка по Москве бесплатна.", SOURCES, checker=FakeChecker(), citations=[item])
        assert report.n_claims == 2 and report.checks[-1].issues[0].detail == "unknown_chunk"
        assert report.citation_hallucinated


@pytest.mark.unit
class TestStats:
    def test_rate_is_share_of_answers_not_claims(self):
        reports = [numbered(ok_check(), ok_check(), ok_check()) for _ in range(8)]
        reports.append(numbered(ok_check(), bad_check(), bad_check()))   # 2 плохих утверждения — один плохой ответ
        reports.append(numbered(ok_check(), ok_check()))
        stats = hallucination_stats(reports)
        assert stats.n_answers == 10 and stats.n_decided == 10 and stats.n_hallucinated == 1
        assert stats.rate == pytest.approx(0.1)
        assert stats.rate_upper == pytest.approx(wilson_upper(1, 10)) and stats.rate_upper > 0.1

    def test_numeric_and_citation_rates_have_own_denominators(self):
        reports = [
            numbered(ok_check(numeric=True)),
            numbered(ok_check(numeric=True), bad_check(numeric=True)),
            numbered(ok_check(cited=True)),
            numbered(ok_check(cited=True), bad_check(cited=True)),
            numbered(ok_check(cited=True), bad_check(cited=True)),
            numbered(ok_check()),
            numbered(bad_check()),
        ]
        stats = hallucination_stats(reports)
        assert (stats.n_numeric, stats.n_numeric_hallucinated, stats.numeric_rate) == (2, 1, 0.5)
        assert stats.n_citation == 3 and stats.n_citation_hallucinated == 2
        assert stats.citation_rate == pytest.approx(2 / 3)
        assert stats.rate == pytest.approx(4 / 7)

    def test_undecided_answers_are_excluded_from_denominators(self):
        undecided = numbered(ok_check(), ClaimCheck("?", STATUS_UNCHECKED))
        reports = [numbered(ok_check()), numbered(bad_check()), undecided]
        stats = hallucination_stats(reports)
        assert stats.n_answers == 3 and stats.n_decided == 2
        assert stats.rate == 0.5

    def test_undecided_answer_with_found_hallucination_is_decided(self):
        report = numbered(bad_check(), ClaimCheck("?", STATUS_UNCHECKED))
        stats = hallucination_stats([report])
        assert stats.n_decided == 1 and stats.rate == 1.0

    def test_means(self):
        reports = [numbered(ok_check(), ok_check()), numbered(ok_check(), bad_check())]
        stats = hallucination_stats(reports)
        assert stats.mean_groundedness == pytest.approx(0.75)
        assert stats.claim_support_rate == pytest.approx(3 / 4)

    def test_no_data(self):
        stats = hallucination_stats([])
        assert stats.n_answers == 0 and stats.rate is None and stats.rate_upper is None
        assert stats.numeric_rate is None and stats.citation_rate is None
        assert stats.mean_groundedness is None and stats.claim_support_rate is None

    def test_answers_without_claims_count_as_clean(self):
        stats = hallucination_stats([GroundednessReport("не нашёл", abstained=True), numbered(bad_check())])
        assert stats.n_decided == 2 and stats.rate == 0.5
        assert stats.claim_support_rate == 0.0

    def test_link_present_but_claim_not_in_source(self):
        """История урока: ссылка есть почти везде, а утверждение в источнике — не везде."""
        good = "Возврат товара возможен в течение 14 дней с момента получения [1]."
        bad = "Доставка по Москве бесплатна при заказе от 3 000 рублей [1]."
        answers = [good] * 9 + [bad]
        with_link = sum(1 for a in answers if extract_citations(a)) / len(answers)
        reports = [check_answer(a, CONTEXT, checker=FakeChecker()) for a in answers]
        stats = hallucination_stats(reports)
        assert with_link == 1.0
        assert stats.rate == pytest.approx(0.1)
        assert stats.citation_rate == pytest.approx(0.1)


@pytest.mark.unit
class TestScores:
    def test_clean_report(self):
        scores = {s.name: s for s in scores_from_report(numbered(ok_check(), ok_check()))}
        assert set(scores) == {METRIC_GROUNDEDNESS, METRIC_HALLUCINATION}
        assert scores[METRIC_GROUNDEDNESS].value == 1.0 and scores[METRIC_GROUNDEDNESS].passed is True
        assert scores[METRIC_HALLUCINATION].value == 0.0 and scores[METRIC_HALLUCINATION].passed is True

    def test_hallucinated_report_with_numeric_and_citation(self):
        report = numbered(ok_check(), bad_check("Тариф 15 000 рублей [2]", numeric=True, cited=True))
        scores = {s.name: s for s in scores_from_report(report)}
        assert set(scores) == {METRIC_GROUNDEDNESS, METRIC_HALLUCINATION, METRIC_NUMERIC, METRIC_CITATION}
        assert scores[METRIC_GROUNDEDNESS].value == 0.5 and scores[METRIC_GROUNDEDNESS].passed is False
        for name in (METRIC_HALLUCINATION, METRIC_NUMERIC, METRIC_CITATION):
            assert scores[name].value == 1.0 and scores[name].passed is False
        reason = scores[METRIC_GROUNDEDNESS].reason
        assert "claims=2" in reason and "unsupported=1" in reason and "Тариф 15 000 рублей [2]" in reason

    def test_numeric_metric_only_when_applicable(self):
        names = {s.name for s in scores_from_report(numbered(ok_check(numeric=True), bad_check()))}
        assert METRIC_NUMERIC in names and METRIC_CITATION not in names
        scores = {s.name: s for s in scores_from_report(numbered(ok_check(numeric=True), bad_check()))}
        assert scores[METRIC_NUMERIC].value == 0.0 and scores[METRIC_HALLUCINATION].value == 1.0

    def test_long_claims_are_cut_in_reason(self):
        report = numbered(bad_check("а" * 300))
        (first, *_) = scores_from_report(report)
        assert "а" * 81 not in first.reason

    def test_at_most_three_claims_in_reason(self):
        report = numbered(*[bad_check(f"выдумка-{i}") for i in range(5)])
        (first, *_) = scores_from_report(report)
        assert "выдумка-2" in first.reason and "выдумка-3" not in first.reason

    def test_undecided_report_has_only_groundedness_without_verdict(self):
        report = numbered(ok_check(), ClaimCheck("?", STATUS_UNCHECKED))
        scores = scores_from_report(report)
        assert [s.name for s in scores] == [METRIC_GROUNDEDNESS]
        assert scores[0].passed is None and scores[0].value == 0.5
        assert "unchecked=1" in scores[0].reason

    def test_empty_report_is_clean(self):
        scores = {s.name: s for s in scores_from_report(GroundednessReport("не нашёл", abstained=True))}
        assert scores[METRIC_GROUNDEDNESS].value == 1.0 and scores[METRIC_HALLUCINATION].value == 0.0


@pytest.mark.unit
class TestScorer:
    CASE = EvalCase(
        case_id="refund-1",
        input="Какой срок возврата?",
        reference_contexts=(CONTEXT[0],),
    )

    def result(self, output: str, **kw) -> CaseResult:
        return CaseResult(case_id="refund-1", output=output, **kw)

    def test_uses_contexts_from_result_metadata(self):
        scorer = GroundednessScorer(FakeChecker())
        result = self.result(
            "Доставка по Москве бесплатна при заказе от 3 000 рублей [1].",
            metadata={"contexts": [CONTEXT[2]]},
        )
        scores = {s.name: s for s in scorer(self.CASE, result)}
        assert scores[METRIC_HALLUCINATION].value == 0.0
        assert METRIC_CITATION in scores

    def test_falls_back_to_reference_contexts(self):
        scorer = GroundednessScorer(FakeChecker())
        ok = {s.name: s for s in scorer(self.CASE, self.result("Возврат возможен в течение 14 дней."))}
        assert ok[METRIC_HALLUCINATION].value == 0.0
        bad = {s.name: s for s in scorer(self.CASE, self.result("Возврат возможен в течение 30 дней."))}
        assert bad[METRIC_HALLUCINATION].value == 1.0

    def test_system_error_gives_no_scores(self):
        scorer = GroundednessScorer(FakeChecker())
        result = self.result("", error="timeout")
        assert list(scorer(self.CASE, result)) == []
        assert scorer.reports == {}

    def test_reports_are_kept_by_case_id(self):
        scorer = GroundednessScorer(FakeChecker(), config=CheckConfig(max_claims=5))
        scorer(self.CASE, self.result("Возврат возможен в течение 14 дней."))
        assert isinstance(scorer.reports["refund-1"], GroundednessReport)
        stats = hallucination_stats(list(scorer.reports.values()))
        assert stats.n_answers == 1 and stats.rate == 0.0

    def test_custom_context_key_and_name(self):
        scorer = GroundednessScorer(FakeChecker(), context_key="retrieved")
        assert scorer.name == METRIC_GROUNDEDNESS
        result = self.result("Доставка по Москве бесплатна.", metadata={"retrieved": [CONTEXT[2]]})
        assert {s.name: s for s in scorer(self.CASE, result)}[METRIC_HALLUCINATION].value == 0.0

    def test_mean_of_hallucination_metric_is_the_rate(self):
        scorer = GroundednessScorer(FakeChecker())
        outputs = ["Возврат возможен в течение 14 дней."] * 9 + ["Возврат возможен в течение 30 дней."]
        values = []
        for i, output in enumerate(outputs):
            case = EvalCase(case_id=f"c{i}", input="Какой срок возврата?", reference_contexts=(CONTEXT[0],))
            result = CaseResult(case_id=f"c{i}", output=output)
            values.extend(s.value for s in scorer(case, result) if s.name == METRIC_HALLUCINATION)
        assert sum(values) / len(values) == pytest.approx(0.1)


@pytest.mark.unit
class TestGate:
    def stats(self, n_bad: int, n: int):
        reports = [numbered(bad_check()) for _ in range(n_bad)] + [numbered(ok_check()) for _ in range(n - n_bad)]
        return hallucination_stats(reports)

    def test_small_sample_does_not_pass_on_upper_bound(self):
        stats = self.stats(0, 20)
        assert stats.rate == 0.0 and stats.rate_upper > 0.1
        assert not check_hallucination_gate(stats, max_rate=0.05).passed
        assert check_hallucination_gate(stats, max_rate=0.05, use_upper_bound=False).passed

    def test_large_clean_sample_passes(self):
        result = check_hallucination_gate(self.stats(0, 500), max_rate=0.02)
        assert result.passed and result.reasons == ()

    def test_no_data_fails(self):
        assert not check_hallucination_gate(hallucination_stats([])).passed

    def test_numeric_limit(self):
        reports = [numbered(bad_check(numeric=True))] + [numbered(ok_check(numeric=True)) for _ in range(199)]
        result = check_hallucination_gate(hallucination_stats(reports), max_rate=0.5, max_numeric_rate=0.001)
        assert not result.passed and any("числовые" in r for r in result.reasons)

    def test_wilson_upper_validation(self):
        with pytest.raises(ValueError):
            wilson_upper(1, 0)
        with pytest.raises(ValueError):
            wilson_upper(5, 3)
        assert wilson_upper(0, 100) == pytest.approx(0.0370, abs=1e-3)


# ----------------------------------------------------------------------------------------------
# Связка с настоящим Judge из урока 3.2 (нужны задания 3.2 курса 8 и 1.4 курса 6; без них — skip)
# ----------------------------------------------------------------------------------------------


@pytest.mark.integration
class TestWithRealJudge:
    def test_real_judge_through_adapter(self):
        from app.evaluation.judge import Judge, JudgeConfig

        class Client:
            def __init__(self, *texts):
                self.texts = list(texts)

            def complete(self, request):
                return LLMResponse(text=self.texts.pop(0), input_tokens=100, output_tokens=20, model="judge")

        def verdict_json(score: int) -> str:
            return json.dumps(
                {"criteria": [{"criterion": CLAIM_CRITERION, "reasoning": "сверка с контекстом", "score": score}]},
                ensure_ascii=False,
            )

        judge = Judge(Client(verdict_json(2), verdict_json(0), "не json"), claim_rubric(), JudgeConfig(model="judge"))
        if judge.evaluate("q", "a", ()) is None:
            pytest.skip("Judge.evaluate ещё не реализован (задание 3.2)")
        judge = Judge(Client(verdict_json(2), verdict_json(0), "не json"), claim_rubric(), JudgeConfig(model="judge"))
        checker = JudgeClaimChecker(judge)
        assert checker.check("Возврат 14 дней", CONTEXT).status == STATUS_SUPPORTED
        assert checker.check("Возврат 30 дней", CONTEXT).status == STATUS_CONTRADICTED
        assert checker.check("Возврат 30 дней", CONTEXT).status == STATUS_UNCHECKED
