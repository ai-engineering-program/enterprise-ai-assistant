from __future__ import annotations

import json
from datetime import date

import pytest

from app.structured.failures import (
    LEVEL_OK,
    LEVEL_SCHEMA,
    LEVEL_SEMANTIC,
    LEVEL_SYNTAX,
    RULE_VIOLATION,
    WRONG_TYPE,
)
from app.structured.schemas import DocumentExtraction
from app.structured.semantic import (
    AMOUNT_MISMATCH,
    AMOUNT_NEGATIVE,
    AMOUNT_TOO_LARGE,
    DATE_RANGE,
    EVIDENCE_BAD_SENTENCE,
    EVIDENCE_MISSING,
    EVIDENCE_NOT_FOUND,
    INN_CHECKSUM,
    INN_FORMAT,
    RULE_CRASHED,
    SOURCE_MISSING,
    VALUE_NOT_IN_QUOTE,
    FieldEvidence,
    GroundedExtraction,
    NumberedSource,
    SemanticConfig,
    SemanticContext,
    SemanticValidator,
    SentenceEvidence,
    SentenceGroundedExtraction,
    check_amounts,
    check_date,
    check_evidence,
    check_inn,
    default_rules,
    evidence_rule,
    inn_checksum_valid,
    normalize_ws,
    number_sentences,
    quote_in_source,
    resolve_evidence,
    semantic_level,
    split_sentences,
    validate_semantic,
    value_in_quote,
)
from app.structured.validation import FieldError, ValidationOutcome

TODAY = date(2025, 6, 1)
CFG = SemanticConfig(today=TODAY)

SOURCE = (
    "Счёт № 45 от 15.03.2025\n"
    "Поставщик: ООО «Ромашка», ИНН 7707083893.\n"
    "Итого к оплате: 120 000,00 руб., в том числе НДС 20 000,00 руб."
)

BASE = {
    "rationale": "Заголовок «Счёт № 45», поставщик с ИНН, итого с НДС",
    "doc_type": "invoice",
    "number": "45",
    "doc_date": date(2025, 3, 15),
    "counterparty_inn": "7707083893",
    "counterparty_name": "ООО «Ромашка»",
    "amount_net": 100000.0,
    "vat_amount": 20000.0,
    "amount_gross": 120000.0,
    "currency": "RUB",
    "status": "unknown",
}

GOOD_EVIDENCE = [
    {"field": "number", "quote": "Счёт № 45 от 15.03.2025"},
    {"field": "doc_date", "quote": "Счёт № 45 от 15.03.2025"},
    {"field": "counterparty_inn", "quote": "ИНН 7707083893"},
    {"field": "counterparty_name", "quote": "ООО «Ромашка»"},
    {"field": "amount_net", "quote": "Итого к оплате: 120 000,00 руб."},
    {"field": "vat_amount", "quote": "НДС 20 000,00 руб."},
    {"field": "amount_gross", "quote": "Итого к оплате: 120 000,00 руб."},
]


def plain(**over) -> DocumentExtraction:
    return DocumentExtraction(**{**BASE, **over})


def grounded(evidence=None, **over) -> GroundedExtraction:
    ev = GOOD_EVIDENCE if evidence is None else evidence
    return GroundedExtraction(**{**BASE, **over}, evidence=ev)


def ctx(source: str = SOURCE, **kw) -> SemanticContext:
    return SemanticContext(source_text=source, config=CFG, **kw)


# Независимый генератор валидных ИНН (контрольные цифры считаются по алгоритму ФНС).
def make_inn10(prefix9: str) -> str:
    w = (2, 4, 10, 3, 5, 9, 4, 6, 8)
    c = sum(int(a) * b for a, b in zip(prefix9, w)) % 11 % 10
    return prefix9 + str(c)


def make_inn12(prefix10: str) -> str:
    w1 = (7, 2, 4, 10, 3, 5, 9, 4, 6, 8)
    w2 = (3, 7, 2, 4, 10, 3, 5, 9, 4, 6, 8)
    c1 = sum(int(a) * b for a, b in zip(prefix10, w1)) % 11 % 10
    p = prefix10 + str(c1)
    c2 = sum(int(a) * b for a, b in zip(p, w2)) % 11 % 10
    return p + str(c2)


def types(errors) -> list[str]:
    return [e.error_type for e in errors]


# --------------------------------------------------------------------------
# ИНН
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestInn:
    @pytest.mark.parametrize("inn", ["7707083893", "7736207543", "7710140679", "7830002293"])
    def test_known_valid_inn10(self, inn):
        assert inn_checksum_valid(inn) is True

    def test_known_valid_inn12(self):
        assert inn_checksum_valid("500100732259") is True

    @pytest.mark.parametrize("prefix", ["123456789", "770708389", "500100732", "000000001", "991234567"])
    def test_generated_valid_inn10(self, prefix):
        assert inn_checksum_valid(make_inn10(prefix)) is True

    @pytest.mark.parametrize("prefix", ["5001007322", "7727563778", "1234567890", "0000000012"])
    def test_generated_valid_inn12(self, prefix):
        assert inn_checksum_valid(make_inn12(prefix)) is True

    def test_any_changed_last_digit_breaks_inn10(self):
        good = "7707083893"
        for d in "0123456789":
            if d != good[-1]:
                assert inn_checksum_valid(good[:-1] + d) is False

    def test_changed_digit_in_middle_breaks_inn10(self):
        assert inn_checksum_valid("7707083993") is False

    def test_each_control_digit_of_inn12_is_checked(self):
        good = "500100732259"
        assert inn_checksum_valid(good[:10] + "0" + good[11]) is False  # 11-я цифра
        assert inn_checksum_valid(good[:11] + "0") is False             # 12-я цифра

    @pytest.mark.parametrize("bad", ["", "123", "77070838931", "770708389a", " 7707083893", "7707 083893", "77070838931111"])
    def test_wrong_format_is_not_valid(self, bad):
        assert inn_checksum_valid(bad) is False

    def test_check_inn_none_is_ok(self):
        assert check_inn(None) == []

    def test_check_inn_valid_is_ok(self):
        assert check_inn("7707083893") == []
        assert check_inn("500100732259") == []

    @pytest.mark.parametrize("bad", ["77070838931", "123", "77070838a3", "", "7707 083893"])
    def test_check_inn_format_error(self, bad):
        errors = check_inn(bad)
        assert types(errors) == [INN_FORMAT]
        e = errors[0]
        assert e.path == "$.counterparty_inn"
        assert e.failure_type == RULE_VIOLATION
        assert e.level == LEVEL_SEMANTIC

    def test_check_inn_checksum_error_is_single(self):
        errors = check_inn("7707083894")
        assert types(errors) == [INN_CHECKSUM]
        assert errors[0].input_repr  # значение попало в ошибку

    def test_check_inn_custom_path(self):
        assert check_inn("123", path="$.items[0].inn")[0].path == "$.items[0].inn"


# --------------------------------------------------------------------------
# Дата
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestDate:
    def test_none_and_normal_date_ok(self):
        assert check_date(None, CFG) == []
        assert check_date(date(2025, 3, 15), CFG) == []

    def test_date_in_2031_is_error(self):
        errors = check_date(date(2031, 3, 15), CFG)
        assert types(errors) == [DATE_RANGE]
        assert errors[0].path == "$.doc_date"
        assert errors[0].level == LEVEL_SEMANTIC

    def test_future_boundary_is_inclusive(self):
        assert check_date(date(2025, 7, 1), CFG) == []              # today + 30
        assert types(check_date(date(2025, 7, 2), CFG)) == [DATE_RANGE]  # today + 31

    def test_min_date_boundary_is_inclusive(self):
        assert check_date(date(2000, 1, 1), CFG) == []
        assert types(check_date(date(1999, 12, 31), CFG)) == [DATE_RANGE]

    def test_custom_limits(self):
        cfg = SemanticConfig(today=TODAY, max_future_days=0)
        assert check_date(TODAY, cfg) == []
        assert types(check_date(date(2025, 6, 2), cfg)) == [DATE_RANGE]

    def test_default_today_is_real_today(self):
        assert check_date(date(2025, 3, 15), SemanticConfig()) == []
        assert types(check_date(date(2999, 1, 1), SemanticConfig())) == [DATE_RANGE]


# --------------------------------------------------------------------------
# Суммы
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestAmounts:
    def test_consistent_amounts_ok(self):
        assert check_amounts(plain(), CFG) == []

    def test_gross_less_than_net_is_mismatch(self):
        errors = check_amounts(plain(amount_gross=90000.0), CFG)
        assert types(errors) == [AMOUNT_MISMATCH]
        assert errors[0].path == "$.amount_gross"
        assert "100000" in errors[0].message and "90000" in errors[0].message

    def test_kopeck_rounding_is_tolerated(self):
        assert check_amounts(plain(amount_net=99999.99, vat_amount=20000.0, amount_gross=120000.0), CFG) == []
        assert check_amounts(plain(amount_gross=120000.01), CFG) == []

    def test_difference_above_tolerance(self):
        assert types(check_amounts(plain(amount_gross=120000.5), CFG)) == [AMOUNT_MISMATCH]

    def test_missing_values_skip_cross_check(self):
        assert check_amounts(plain(vat_amount=None), CFG) == []
        assert check_amounts(plain(amount_net=None, amount_gross=None), CFG) == []
        assert check_amounts(plain(amount_net=None, vat_amount=None, amount_gross=None), CFG) == []

    def test_zero_vat(self):
        assert check_amounts(plain(vat_amount=0.0, amount_gross=100000.0), CFG) == []

    def test_negative_amount(self):
        errors = check_amounts(plain(amount_net=-5.0, vat_amount=None, amount_gross=None), CFG)
        assert types(errors) == [AMOUNT_NEGATIVE]
        assert errors[0].path == "$.amount_net"

    def test_negative_suppresses_mismatch(self):
        errors = check_amounts(plain(vat_amount=-20000.0), CFG)
        assert types(errors) == [AMOUNT_NEGATIVE]
        assert errors[0].path == "$.vat_amount"

    def test_too_large_amount(self):
        errors = check_amounts(plain(amount_net=5e12, vat_amount=None, amount_gross=None), CFG)
        assert types(errors) == [AMOUNT_TOO_LARGE]

    def test_several_independent_errors_are_all_reported(self):
        errors = check_amounts(plain(amount_net=-1.0, vat_amount=None, amount_gross=-2.0), CFG)
        assert [e.path for e in errors] == ["$.amount_net", "$.amount_gross"]


# --------------------------------------------------------------------------
# Нумерация предложений
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestSentences:
    def test_split_by_lines(self):
        assert split_sentences("первая строка\n\nвторая строка\n") == ["первая строка", "вторая строка"]

    def test_split_by_terminators(self):
        assert split_sentences("Сумма 100 рублей. Срок 5 дней. Всё!") == ["Сумма 100 рублей.", "Срок 5 дней.", "Всё!"]

    def test_abbreviation_does_not_split(self):
        assert split_sentences("Договор заключён в г. Москва. Сумма 100 рублей.") == [
            "Договор заключён в г. Москва.",
            "Сумма 100 рублей.",
        ]

    def test_word_ending_like_abbreviation_still_splits(self):
        # «год.» заканчивается на «д.», но это не сокращение «д.»
        assert split_sentences("Срок — один год. Оплата сразу.") == ["Срок — один год.", "Оплата сразу."]

    def test_lowercase_after_dot_does_not_split(self):
        assert split_sentences("Версия 1.2 и т.д. действует") == ["Версия 1.2 и т.д. действует"]

    def test_empty_text(self):
        assert split_sentences("") == []
        assert split_sentences("  \n \n") == []

    def test_number_sentences_and_render(self):
        src = number_sentences(SOURCE)
        assert len(src.sentences) == 3
        assert src.render().splitlines()[0] == "[S1] Счёт № 45 от 15.03.2025"
        assert src.render().splitlines()[2].startswith("[S3] Итого к оплате")

    def test_get_is_one_based(self):
        src = NumberedSource(sentences=("a-a-a", "b-b-b"))
        assert src.get(1) == "a-a-a"
        assert src.get(2) == "b-b-b"
        assert src.get(0) is None
        assert src.get(3) is None
        assert src.get(-1) is None

    def test_contains_is_the_grounding_check(self):
        src = NumberedSource(sentences=("a-a-a", "b-b-b"))
        assert 2 in src
        assert 3 not in src
        assert 0 not in src
        assert "2" not in src
        assert None not in src

    def test_render_empty(self):
        assert NumberedSource().render() == ""


# --------------------------------------------------------------------------
# Цитаты
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestQuotes:
    def test_normalize_ws(self):
        assert normalize_ws("  120\xa0000,00   руб.\n\tитого ") == "120 000,00 руб. итого"
        assert normalize_ws("a b") == "a b"

    def test_normalize_ws_keeps_case(self):
        assert normalize_ws("ИНН") == "ИНН"

    def test_verbatim_quote_found(self):
        assert quote_in_source("ИНН 7707083893", SOURCE) is True

    def test_quote_tolerates_whitespace_differences(self):
        assert quote_in_source("Итого к оплате:\n120 000,00  руб.", SOURCE) is True
        assert quote_in_source("120\xa0000,00 руб.", SOURCE) is True

    def test_paraphrase_is_not_found(self):
        assert quote_in_source("ИНН поставщика 7707083893", SOURCE) is False

    def test_invented_number_is_not_found(self):
        assert quote_in_source("Договор № ДГ-77", SOURCE) is False

    def test_case_matters_for_quote(self):
        assert quote_in_source("инн 7707083893", SOURCE) is False

    def test_too_short_quote_is_not_evidence(self):
        assert quote_in_source("45", SOURCE) is False
        assert quote_in_source("   ", SOURCE) is False
        assert quote_in_source("", SOURCE) is False

    def test_value_in_quote(self):
        assert value_in_quote("7707083893", "ИНН 7707083893") is True
        assert value_in_quote("ооо «ромашка»", "Поставщик: ООО «Ромашка»") is True
        assert value_in_quote("7707083893", "ИНН 7707083894") is False
        assert value_in_quote("", "что угодно") is False


# --------------------------------------------------------------------------
# Evidence
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestEvidence:
    def test_models_are_closed(self):
        assert GroundedExtraction.model_json_schema()["additionalProperties"] is False
        assert FieldEvidence.model_json_schema()["additionalProperties"] is False
        assert SentenceEvidence.model_json_schema()["additionalProperties"] is False

    def test_base_model_is_not_changed(self):
        assert "evidence" not in DocumentExtraction.model_fields
        assert list(GroundedExtraction.model_fields)[: len(DocumentExtraction.model_fields)] == list(
            DocumentExtraction.model_fields
        )
        assert issubclass(GroundedExtraction, DocumentExtraction)
        assert issubclass(SentenceGroundedExtraction, DocumentExtraction)

    def test_evidence_field_is_restricted_to_known_fields(self):
        with pytest.raises(ValueError):
            FieldEvidence(field="status", quote="что-то")

    def test_resolve_quotes_as_is(self):
        quotes, errors = resolve_evidence([FieldEvidence(field="number", quote="Счёт № 45")], ctx())
        assert quotes == {"number": "Счёт № 45"}
        assert errors == []

    def test_resolve_first_record_wins(self):
        items = [
            FieldEvidence(field="number", quote="первая цитата"),
            FieldEvidence(field="number", quote="вторая цитата"),
        ]
        quotes, _ = resolve_evidence(items, ctx())
        assert quotes == {"number": "первая цитата"}

    def test_resolve_sentence_ids(self):
        c = ctx(numbered=number_sentences(SOURCE))
        quotes, errors = resolve_evidence(
            [SentenceEvidence(field="counterparty_inn", sentence_id=2), SentenceEvidence(field="number", sentence_id=1)], c
        )
        assert errors == []
        assert quotes["counterparty_inn"].startswith("Поставщик:")
        assert quotes["number"] == "Счёт № 45 от 15.03.2025"

    def test_resolve_unknown_sentence_id(self):
        c = ctx(numbered=number_sentences(SOURCE))
        quotes, errors = resolve_evidence([SentenceEvidence(field="number", sentence_id=99)], c)
        assert quotes == {}
        assert types(errors) == [EVIDENCE_BAD_SENTENCE]
        assert errors[0].path == "$.number"

    def test_resolve_sentence_without_numbered_source(self):
        _, errors = resolve_evidence([SentenceEvidence(field="number", sentence_id=1)], ctx())
        assert types(errors) == [EVIDENCE_BAD_SENTENCE]

    def test_check_evidence_all_good(self):
        quotes = {e["field"]: e["quote"] for e in GOOD_EVIDENCE}
        assert check_evidence(plain(), quotes, SOURCE) == []

    def test_invented_contract_number(self):
        # история урока: номера договора в документе не было, модель его придумала
        ex = plain(number="ДГ-77/2025")
        quotes = {e["field"]: e["quote"] for e in GOOD_EVIDENCE}
        quotes["number"] = "Договор № ДГ-77/2025"
        errors = check_evidence(ex, quotes, SOURCE)
        assert [(e.path, e.error_type) for e in errors] == [("$.number", EVIDENCE_NOT_FOUND)]

    def test_missing_quote_for_filled_field(self):
        quotes = {e["field"]: e["quote"] for e in GOOD_EVIDENCE if e["field"] != "counterparty_inn"}
        errors = check_evidence(plain(), quotes, SOURCE)
        assert [(e.path, e.error_type) for e in errors] == [("$.counterparty_inn", EVIDENCE_MISSING)]

    def test_real_quote_but_value_is_not_in_it(self):
        # цитата настоящая, но ИНН в значении — другой: модель «подправила» цифры
        ex = plain(counterparty_inn="7736207543")
        quotes = {e["field"]: e["quote"] for e in GOOD_EVIDENCE}
        errors = check_evidence(ex, quotes, SOURCE)
        assert [(e.path, e.error_type) for e in errors] == [("$.counterparty_inn", VALUE_NOT_IN_QUOTE)]

    def test_null_fields_need_no_evidence(self):
        ex = plain(number=None, doc_date=None, counterparty_inn=None, counterparty_name=None,
                   amount_net=None, vat_amount=None, amount_gross=None)
        assert check_evidence(ex, {}, SOURCE) == []

    def test_extra_quote_for_null_field_is_not_an_error(self):
        ex = plain(vat_amount=None, amount_gross=None)
        quotes = {e["field"]: e["quote"] for e in GOOD_EVIDENCE}
        assert check_evidence(ex, quotes, SOURCE) == []

    def test_one_error_per_field(self):
        quotes = {"number": "Счёт № 99999 от 01.01.2020"}
        errors = check_evidence(plain(number="99999"), quotes, SOURCE)
        assert [e.path for e in errors].count("$.number") == 1

    def test_errors_use_unified_format(self):
        errors = check_evidence(plain(), {}, SOURCE)
        assert errors and all(
            isinstance(e, FieldError) and e.level == LEVEL_SEMANTIC and e.failure_type == RULE_VIOLATION for e in errors
        )

    def test_evidence_rule_on_grounded_model(self):
        assert evidence_rule(grounded(), ctx()) == []

    def test_evidence_rule_catches_hallucination(self):
        bad = [dict(e) for e in GOOD_EVIDENCE]
        bad[0] = {"field": "number", "quote": "Договор № ДГ-77/2025"}
        errors = evidence_rule(grounded(evidence=bad, number="ДГ-77/2025"), ctx())
        assert types(errors) == [EVIDENCE_NOT_FOUND]

    def test_evidence_rule_requires_evidence_attribute(self):
        errors = evidence_rule(plain(), ctx())
        assert [(e.path, e.error_type) for e in errors] == [("$.evidence", EVIDENCE_MISSING)]

    def test_evidence_rule_requires_source(self):
        errors = evidence_rule(grounded(), SemanticContext(config=CFG))
        assert [(e.path, e.error_type) for e in errors] == [("$", SOURCE_MISSING)]

    def test_sentence_mode_end_to_end(self):
        numbered = number_sentences(SOURCE)
        ev = [
            SentenceEvidence(field="number", sentence_id=1),
            SentenceEvidence(field="doc_date", sentence_id=1),
            SentenceEvidence(field="counterparty_inn", sentence_id=2),
            SentenceEvidence(field="counterparty_name", sentence_id=2),
            SentenceEvidence(field="amount_net", sentence_id=3),
            SentenceEvidence(field="vat_amount", sentence_id=3),
            SentenceEvidence(field="amount_gross", sentence_id=3),
        ]
        ex = SentenceGroundedExtraction(**BASE, evidence=ev)
        c = SemanticContext(source_text=SOURCE, numbered=numbered, config=CFG)
        assert evidence_rule(ex, c) == []

    def test_sentence_mode_wrong_sentence_for_inn(self):
        numbered = number_sentences(SOURCE)
        ev = [SentenceEvidence(field=f, sentence_id=1) for f in
              ("number", "doc_date", "counterparty_inn", "counterparty_name", "amount_net", "vat_amount", "amount_gross")]
        ex = SentenceGroundedExtraction(**BASE, evidence=ev)
        c = SemanticContext(source_text=SOURCE, numbered=numbered, config=CFG)
        errors = evidence_rule(ex, c)
        paths = {e.path: e.error_type for e in errors}
        assert paths["$.counterparty_inn"] == VALUE_NOT_IN_QUOTE
        assert paths["$.counterparty_name"] == VALUE_NOT_IN_QUOTE
        assert "$.number" not in paths


# --------------------------------------------------------------------------
# Цепочка
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestChain:
    def test_default_rules_count(self):
        assert len(default_rules()) == 3
        assert len(default_rules(grounded=True)) == 4

    def test_valid_extraction_passes_default_chain(self):
        assert SemanticValidator().validate(plain(), ctx()) == ()

    def test_valid_grounded_extraction_passes(self):
        v = SemanticValidator(default_rules(grounded=True))
        assert v.validate(grounded(), ctx()) == ()

    def test_story_of_the_lesson_all_problems_at_once(self):
        # дата 2031, ИНН из 11 цифр, сумма с НДС меньше суммы без НДС
        ex = plain(doc_date=date(2031, 3, 15), counterparty_inn="77070838931", amount_gross=90000.0)
        errors = SemanticValidator().validate(ex, ctx())
        assert [(e.path, e.error_type) for e in errors] == [
            ("$.counterparty_inn", INN_FORMAT),
            ("$.doc_date", DATE_RANGE),
            ("$.amount_gross", AMOUNT_MISMATCH),
        ]

    def test_chain_does_not_stop_on_first_error(self):
        ex = plain(counterparty_inn="7707083894", doc_date=date(1990, 1, 1))
        assert len(SemanticValidator().validate(ex, ctx())) == 2

    def test_grounded_chain_adds_evidence_errors_after_rules(self):
        v = SemanticValidator(default_rules(grounded=True))
        errors = v.validate(grounded(evidence=[], doc_date=date(2031, 1, 1)), ctx())
        assert errors[0].error_type == DATE_RANGE
        assert EVIDENCE_MISSING in types(errors)

    def test_grounded_chain_on_plain_extraction(self):
        v = SemanticValidator(default_rules(grounded=True))
        assert types(v.validate(plain(), ctx())) == [EVIDENCE_MISSING]

    def test_custom_rules(self):
        def only_rub(ex, c):
            return [] if ex.currency == "RUB" else [FieldError("$.currency", RULE_VIOLATION, "только RUB")]

        v = SemanticValidator([only_rub])
        assert v.validate(plain(), ctx()) == ()
        assert len(v.validate(plain(currency="USD"), ctx())) == 1

    def test_crashing_rule_becomes_error(self):
        def broken(ex, c):
            raise RuntimeError("boom")

        def inn_rule(ex, c):
            return check_inn(ex.counterparty_inn)

        errors = SemanticValidator([broken, inn_rule]).validate(plain(counterparty_inn="123"), ctx())
        assert types(errors) == [RULE_CRASHED, INN_FORMAT]
        assert "broken" in errors[0].message and "boom" in errors[0].message
        assert errors[0].path == "$"

    def test_context_defaults(self):
        assert SemanticValidator().validate(plain(doc_date=None)) == ()

    def test_validate_does_not_mutate_extraction(self):
        ex = plain(doc_date=date(2031, 3, 15))
        before = ex.model_dump()
        SemanticValidator().validate(ex, ctx())
        assert ex.model_dump() == before


# --------------------------------------------------------------------------
# Стыковка со схемным этапом
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestValidateSemantic:
    def test_schema_errors_are_returned_untouched(self):
        outcome = ValidationOutcome(errors=(FieldError("$.amount_net", WRONG_TYPE, "x"),), raw_text="{}")
        assert validate_semantic(outcome, ctx()) is outcome

    def test_empty_outcome_is_returned_untouched(self):
        outcome = ValidationOutcome()
        assert validate_semantic(outcome, ctx()) is outcome

    def test_ok_outcome_stays_ok(self):
        outcome = ValidationOutcome(value=plain(), raw_text="raw")
        result = validate_semantic(outcome, ctx())
        assert result.ok
        assert result.value is outcome.value
        assert result.raw_text == "raw"

    def test_semantic_errors_keep_value(self):
        outcome = ValidationOutcome(value=plain(counterparty_inn="7707083894"), raw_text="raw")
        result = validate_semantic(outcome, ctx())
        assert not result.ok
        assert result.value is outcome.value  # политики 3.3 решают, что делать со значением
        assert result.paths == ("$.counterparty_inn",)
        assert result.raw_text == "raw"

    def test_custom_validator(self):
        outcome = ValidationOutcome(value=plain(counterparty_inn="7707083894"))
        assert validate_semantic(outcome, ctx(), validator=SemanticValidator([])).ok

    def test_grounded_value_with_grounded_chain(self):
        outcome = ValidationOutcome(value=grounded())
        result = validate_semantic(outcome, ctx(), validator=SemanticValidator(default_rules(grounded=True)))
        assert result.ok

    def test_semantic_level(self):
        sem = FieldError("$.x", RULE_VIOLATION, "m", level=LEVEL_SEMANTIC)
        sch = FieldError("$.y", WRONG_TYPE, "m")
        syn = FieldError("$", "invalid_json", "m", level=LEVEL_SYNTAX)
        assert semantic_level(ValidationOutcome(value=plain())) == LEVEL_OK
        assert semantic_level(ValidationOutcome(value=plain(), errors=(sem,))) == LEVEL_SEMANTIC
        assert semantic_level(ValidationOutcome(errors=(sem, sch))) == LEVEL_SCHEMA
        assert semantic_level(ValidationOutcome(errors=(sch,))) == LEVEL_SCHEMA
        assert semantic_level(ValidationOutcome(errors=(syn,))) == LEVEL_SYNTAX
        assert semantic_level(ValidationOutcome(errors=(syn, sem))) == LEVEL_SYNTAX


@pytest.mark.integration
class TestWithSchemaStage:
    """Нужно выполненное задание урока 3.1 (validate_response). Сетевых вызовов нет."""

    def _response(self, **over) -> str:
        data = {**BASE, **over, "doc_date": (over.get("doc_date") or BASE["doc_date"]).isoformat(),
                "evidence": GOOD_EVIDENCE}
        return json.dumps(data, ensure_ascii=False)

    def test_full_two_stage_ok(self):
        from app.structured.validation import validate_response

        schema_stage = validate_response(GroundedExtraction, self._response(), strict=True)
        result = validate_semantic(schema_stage, ctx(), validator=SemanticValidator(default_rules(grounded=True)))
        assert result.ok

    def test_semantic_errors_merge_with_schema_format(self):
        from app.structured.validation import format_errors, validate_response

        schema_stage = validate_response(GroundedExtraction, self._response(doc_date=date(2031, 3, 15)), strict=True)
        result = validate_semantic(schema_stage, ctx(), validator=SemanticValidator(default_rules(grounded=True)))
        assert format_errors(result.errors) == [
            f"$.doc_date: {result.errors[0].message} [rule_violation]"
        ]

    def test_schema_failure_blocks_semantic_stage(self):
        from app.structured.validation import validate_response

        raw = self._response().replace('"amount_net": 100000.0', '"amount_net": "100000"')
        schema_stage = validate_response(GroundedExtraction, raw, strict=True)
        assert not schema_stage.ok
        assert validate_semantic(schema_stage, ctx()) is schema_stage
