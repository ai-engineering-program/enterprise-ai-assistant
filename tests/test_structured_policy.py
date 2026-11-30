from __future__ import annotations

import copy
import datetime

import pytest

from app.structured.policy import (
    DEFAULT_EXTRACTION_POLICY,
    AmbiguousValueError,
    Decision,
    FieldMode,
    FieldPolicy,
    NormalizationError,
    PolicyResult,
    VoteResult,
    apply_policy,
    canonical_key,
    field_name_from_path,
    merge_voted,
    normalize_amount,
    normalize_currency,
    normalize_date,
    normalize_identifier,
    vote_on_fields,
)
from app.structured.schemas import DocumentExtraction
from app.structured.validation import FieldError

# Уже распарсенный ответ модели, который проходит политику без замечаний
VALID = {
    "rationale": "В заголовке «Счёт № 45 от 15.03.2025», итого 120 000 с НДС 20 000",
    "doc_type": "invoice",
    "number": "45",
    "doc_date": "2025-03-15",
    "counterparty_inn": "7707083893",
    "counterparty_name": "ООО «Ромашка»",
    "amount_net": 100000.0,
    "vat_amount": 20000.0,
    "amount_gross": 120000.0,
    "currency": "RUB",
    "status": "paid",
}

CRITICAL = ("amount_net", "vat_amount", "amount_gross", "counterparty_inn")


def make(**changes):
    data = copy.deepcopy(VALID)
    data.update(changes)
    return data


def without(*names):
    return {k: v for k, v in copy.deepcopy(VALID).items() if k not in names}


# --------------------------------------------------------------------------
# Нормализаторы
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestNormalizeAmount:
    @pytest.mark.parametrize(
        "raw, expected",
        [
            ("1 200,50 ₽", 1200.5),
            ("1 200,50", 1200.5),          # неразрывный пробел
            ("1 200,50 руб.", 1200.5),      # узкий неразрывный пробел
            ("1,200.50", 1200.5),
            ("1.200,50", 1200.5),
            ("1200,50", 1200.5),
            ("1200.50", 1200.5),
            ("1 200", 1200.0),
            ("$1,200.00", 1200.0),
            ("1.200.000", 1200000.0),
            ("1,200,000", 1200000.0),
            ("−350,5", -350.5),                  # настоящий минус U+2212
            (1200, 1200.0),
            (1200.5, 1200.5),
        ],
    )
    def test_safe_formats(self, raw, expected):
        result = normalize_amount(raw)
        assert isinstance(result, float)
        assert result == pytest.approx(expected)

    @pytest.mark.parametrize("raw", ["1.200", "1,200", "12 345,678"])
    def test_one_separator_and_three_digits_is_ambiguous(self, raw):
        with pytest.raises(AmbiguousValueError):
            normalize_amount(raw)

    @pytest.mark.parametrize("raw", ["", "   ", "abc", "12 abc", "1,20,000", "1,2,3", "--5", None, True, [1], {"a": 1}])
    def test_garbage_is_refused(self, raw):
        with pytest.raises(NormalizationError):
            normalize_amount(raw)

    @pytest.mark.parametrize("raw", [float("nan"), float("inf")])
    def test_nan_and_inf_are_refused(self, raw):
        with pytest.raises(NormalizationError):
            normalize_amount(raw)

    def test_ambiguous_is_a_normalization_error(self):
        assert issubclass(AmbiguousValueError, NormalizationError)
        assert AmbiguousValueError.reason == "ambiguous"
        assert NormalizationError.reason == "unparsable"


@pytest.mark.unit
class TestNormalizeDate:
    @pytest.mark.parametrize(
        "raw, expected",
        [
            ("2025-03-15", "2025-03-15"),
            ("15.03.2025", "2025-03-15"),
            ("5.3.2025", "2025-03-05"),
            ("15.03.2025 г.", "2025-03-15"),
            ("«15» марта 2025 г.", "2025-03-15"),
            ("15 Марта 2025", "2025-03-15"),
            ("1 января 2024 года", "2024-01-01"),
            ("25/03/2025", "2025-03-25"),         # 25 > 12: это день
            ("03/25/2025", "2025-03-25"),         # 25 > 12: это день, формат США
            ("05/05/2025", "2025-05-05"),         # день == месяц: порядок неважен
            (datetime.date(2025, 3, 15), "2025-03-15"),
        ],
    )
    def test_unambiguous_formats(self, raw, expected):
        assert normalize_date(raw) == expected

    @pytest.mark.parametrize("raw", ["01.02.03", "15.03.25", "01/02/2025", "03/04/2025"])
    def test_ambiguous_dates_are_refused(self, raw):
        with pytest.raises(AmbiguousValueError):
            normalize_date(raw)

    @pytest.mark.parametrize(
        "raw",
        [
            "31.02.2025",       # нет такой даты
            "03.15.2025",       # месяц 15: день и месяц местами не меняем
            "15.03.0025",       # год вне диапазона
            "вчера",
            "15 мартобря 2025",
            "",
            None,
            20250315,
            datetime.datetime(2025, 3, 15, 10, 0),
        ],
    )
    def test_invalid_dates_are_refused(self, raw):
        with pytest.raises(NormalizationError):
            normalize_date(raw)


@pytest.mark.unit
class TestOtherNormalizers:
    @pytest.mark.parametrize(
        "raw, expected",
        [("₽", "RUB"), ("руб.", "RUB"), (" RUB ", "RUB"), ("$", "USD"), ("usd", "USD"), ("€", "EUR"),
         ("Евро", "EUR"), ("юань", "CNY"), ("other", "other")],
    )
    def test_currency(self, raw, expected):
        assert normalize_currency(raw) == expected

    def test_yen_sign_is_ambiguous(self):
        with pytest.raises(AmbiguousValueError):
            normalize_currency("¥")

    @pytest.mark.parametrize("raw", ["тугрики", "", 5, None])
    def test_unknown_currency_is_refused(self, raw):
        with pytest.raises(NormalizationError):
            normalize_currency(raw)

    @pytest.mark.parametrize(
        "raw, expected",
        [("45", "45"), ("  45/А ", "45/А"), (45, "45"), ("", None), ("   ", None), (None, None)],
    )
    def test_identifier(self, raw, expected):
        assert normalize_identifier(raw) == expected

    @pytest.mark.parametrize("raw", [12.0, True, ["45"]])
    def test_identifier_refuses_guesses(self, raw):
        with pytest.raises(NormalizationError):
            normalize_identifier(raw)

    @pytest.mark.parametrize(
        "path, expected",
        [("$.amount_net", "amount_net"), ("$.items[0].name", "items"), ("$.a.b", "a"), ("$", None), ("", None)],
    )
    def test_field_name_from_path(self, path, expected):
        assert field_name_from_path(path) == expected


# --------------------------------------------------------------------------
# Политика по полям
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestPolicyConfig:
    def test_default_policy_covers_every_field(self):
        assert set(DEFAULT_EXTRACTION_POLICY) == set(DocumentExtraction.model_fields)

    def test_money_and_inn_are_critical(self):
        for name in CRITICAL + ("doc_type",):
            assert DEFAULT_EXTRACTION_POLICY[name].mode is FieldMode.CRITICAL

    def test_name_is_optional_and_number_is_coerce(self):
        assert DEFAULT_EXTRACTION_POLICY["counterparty_name"].mode is FieldMode.OPTIONAL
        assert DEFAULT_EXTRACTION_POLICY["number"].mode is FieldMode.COERCE
        assert DEFAULT_EXTRACTION_POLICY["doc_date"].mode is FieldMode.COERCE


@pytest.mark.unit
class TestApplyPolicy:
    def test_clean_response_is_accepted(self):
        result = apply_policy(VALID)
        assert isinstance(result, PolicyResult)
        assert result.decision is Decision.ACCEPT
        assert result.ok
        assert isinstance(result.value, DocumentExtraction)
        assert result.value.doc_date == datetime.date(2025, 3, 15)
        assert not result.coercions and not result.degraded and not result.rejections

    def test_input_is_not_mutated(self):
        data = make(amount_net="1 200,50 ₽", doc_date="15.03.2025", confidence=0.9)
        snapshot = copy.deepcopy(data)
        apply_policy(data)
        assert data == snapshot

    def test_coercion_of_formatted_amount_is_accepted_and_recorded(self):
        result = apply_policy(make(amount_net="100 000,00 ₽", amount_gross="120 000,00"))
        assert result.decision is Decision.ACCEPT
        assert result.value.amount_net == pytest.approx(100000.0)
        assert result.value.amount_gross == pytest.approx(120000.0)
        paths = {c.path for c in result.coercions}
        assert {"$.amount_net", "$.amount_gross"} <= paths
        coercion = next(c for c in result.coercions if c.path == "$.amount_net")
        assert coercion.before == "100 000,00 ₽"
        assert coercion.after == pytest.approx(100000.0)
        assert coercion.rule == "normalize_amount"

    def test_date_in_russian_format_is_coerced(self):
        result = apply_policy(make(doc_date="«15» марта 2025 г."))
        assert result.decision is Decision.ACCEPT
        assert result.value.doc_date == datetime.date(2025, 3, 15)
        assert any(c.path == "$.doc_date" for c in result.coercions)

    def test_int_number_is_coerced_to_str(self):
        result = apply_policy(make(number=45))
        assert result.decision is Decision.ACCEPT
        assert result.value.number == "45"

    def test_ambiguous_date_degrades_to_partial_not_reject(self):
        result = apply_policy(make(doc_date="01.02.03"))
        assert result.decision is Decision.PARTIAL
        assert result.ok
        assert result.value.doc_date is None
        assert [i.path for i in result.degraded] == ["$.doc_date"]
        assert result.degraded[0].reason == "ambiguous"
        assert not result.rejections

    def test_unknown_currency_falls_back_to_other(self):
        result = apply_policy(make(currency="тугрики"))
        assert result.decision is Decision.PARTIAL
        assert result.value.currency == "other"
        assert result.degraded[0].reason == "unparsable"

    def test_optional_fields_are_dropped_silently(self):
        result = apply_policy(make(counterparty_name=12345, status="in_progress"))
        assert result.decision is Decision.ACCEPT
        assert result.value.counterparty_name is None
        assert result.value.status.value == "unknown"
        assert {i.path for i in result.dropped} == {"$.counterparty_name", "$.status"}
        assert not result.degraded

    def test_null_optional_field_is_not_an_issue(self):
        result = apply_policy(make(counterparty_name=None))
        assert result.decision is Decision.ACCEPT
        assert not result.dropped

    def test_missing_optional_key_uses_fallback(self):
        result = apply_policy(without("status", "rationale"))
        assert result.decision is Decision.ACCEPT
        assert result.value.status.value == "unknown"
        assert result.value.rationale == ""

    def test_unknown_keys_are_dropped_and_recorded(self):
        result = apply_policy(make(confidence=0.97))
        assert result.decision is Decision.ACCEPT
        assert any(i.path == "$.confidence" and i.reason == "unknown_field" for i in result.dropped)

    @pytest.mark.parametrize("field", ["amount_net", "amount_gross", "counterparty_inn"])
    def test_null_critical_field_rejects(self, field):
        result = apply_policy(make(**{field: None}))
        assert result.decision is Decision.REJECT
        assert not result.ok
        assert result.value is None
        assert [i.path for i in result.rejections] == [f"$.{field}"]
        assert result.rejections[0].reason == "null"

    def test_missing_critical_key_rejects_with_missing_reason(self):
        result = apply_policy(without("amount_net"))
        assert result.decision is Decision.REJECT
        assert result.rejections[0].path == "$.amount_net"
        assert result.rejections[0].reason == "missing"

    def test_nullable_critical_field_may_be_null(self):
        result = apply_policy(make(vat_amount=None))
        assert result.decision is Decision.ACCEPT
        assert result.value.vat_amount is None

    def test_ambiguous_critical_amount_rejects(self):
        result = apply_policy(make(amount_net="1.200"))
        assert result.decision is Decision.REJECT
        assert result.rejections[0].path == "$.amount_net"
        assert result.rejections[0].reason == "ambiguous"
        assert result.value is None

    def test_critical_field_without_normalizer_is_strict(self):
        # ИНН числом теряет ведущий ноль: молча приводить к строке нельзя
        result = apply_policy(make(counterparty_inn=7707083893))
        assert result.decision is Decision.REJECT
        assert result.rejections[0].path == "$.counterparty_inn"
        assert result.rejections[0].reason == "wrong_type"

    def test_invalid_enum_in_critical_doc_type_rejects(self):
        result = apply_policy(make(doc_type="receipt"))
        assert result.decision is Decision.REJECT
        assert result.rejections[0].path == "$.doc_type"

    def test_reject_wins_over_degraded(self):
        result = apply_policy(make(doc_date="01.02.03", amount_net=None))
        assert result.decision is Decision.REJECT
        assert [i.path for i in result.rejections] == ["$.amount_net"]
        assert [i.path for i in result.degraded] == ["$.doc_date"]

    def test_strict_field_does_not_coerce(self):
        policy = dict(DEFAULT_EXTRACTION_POLICY)
        policy["doc_date"] = FieldPolicy(FieldMode.STRICT, normalizer=normalize_date, allow_null=True)
        result = apply_policy(make(doc_date="15.03.2025"), policy)
        assert result.decision is Decision.PARTIAL
        assert result.degraded[0].path == "$.doc_date"
        assert result.degraded[0].reason == "wrong_type"

    def test_strict_policy_accepts_valid_iso_date(self):
        policy = dict(DEFAULT_EXTRACTION_POLICY)
        policy["doc_date"] = FieldPolicy(FieldMode.STRICT, allow_null=True)
        result = apply_policy(make(doc_date="2025-03-15"), policy)
        assert result.decision is Decision.ACCEPT

    def test_policy_can_promote_field_to_critical(self):
        policy = dict(DEFAULT_EXTRACTION_POLICY)
        policy["doc_date"] = FieldPolicy(FieldMode.CRITICAL, normalizer=normalize_date)
        result = apply_policy(make(doc_date="01.02.03"), policy)
        assert result.decision is Decision.REJECT

    def test_non_object_input_is_rejected(self):
        result = apply_policy(["not", "an", "object"])  # type: ignore[arg-type]
        assert result.decision is Decision.REJECT
        assert result.rejections[0].path == "$"
        assert result.rejections[0].reason == "not_an_object"


@pytest.mark.unit
class TestExternalErrors:
    """Ошибки семантической проверки (урок 3.2) приходят списком FieldError."""

    def test_error_on_critical_field_rejects(self):
        errors = [FieldError("$.counterparty_inn", "semantic", "контрольная сумма ИНН не сходится")]
        result = apply_policy(VALID, errors=errors)
        assert result.decision is Decision.REJECT
        assert result.rejections[0].path == "$.counterparty_inn"
        assert result.rejections[0].reason == "external_error"
        assert "ИНН" in result.rejections[0].detail

    def test_error_on_coerce_field_degrades(self):
        errors = [FieldError("$.doc_date", "semantic", "дата в будущем")]
        result = apply_policy(VALID, errors=errors)
        assert result.decision is Decision.PARTIAL
        assert result.value.doc_date is None
        assert result.degraded[0].reason == "external_error"

    def test_error_on_optional_field_is_dropped(self):
        errors = [FieldError("$.counterparty_name", "semantic", "название не найдено в тексте")]
        result = apply_policy(VALID, errors=errors)
        assert result.decision is Decision.ACCEPT
        assert result.value.counterparty_name is None
        assert result.dropped[0].path == "$.counterparty_name"

    def test_error_without_field_path_rejects(self):
        errors = [FieldError("$", "semantic", "сумма с НДС не равна сумме без НДС плюс НДС")]
        result = apply_policy(VALID, errors=errors)
        assert result.decision is Decision.REJECT

    def test_empty_errors_do_not_change_the_result(self):
        assert apply_policy(VALID, errors=[]).decision is Decision.ACCEPT


# --------------------------------------------------------------------------
# Голосование
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestCanonicalKey:
    def test_numbers_are_compared_with_kopeck_precision(self):
        assert canonical_key(1200) == canonical_key(1200.0) == canonical_key(1200.004)
        assert canonical_key(1200.5) != canonical_key(1200.0)

    def test_strings_are_compared_exactly_except_whitespace(self):
        assert canonical_key("ООО  «Ромашка» ") == canonical_key("ООО «Ромашка»")
        assert canonical_key("770 7083893") != canonical_key("7707083893")

    def test_none_and_bool_and_collections(self):
        assert canonical_key(None) is None
        assert canonical_key(True) is True
        assert canonical_key({"b": 1, "a": 2}) == canonical_key({"a": 2, "b": 1})
        hash(canonical_key({"a": [1, 2]}))


@pytest.mark.unit
class TestVote:
    def test_unanimous_samples_are_accepted(self):
        result = vote_on_fields([VALID, make(), make()], CRITICAL)
        assert isinstance(result, VoteResult)
        assert result.decision is Decision.ACCEPT
        assert result.agreed
        assert result.values["amount_gross"] == 120000.0
        assert result.values["counterparty_inn"] == "7707083893"
        assert not result.disagreements
        assert (result.samples_total, result.samples_valid) == (3, 3)

    def test_two_of_three_is_enough(self):
        samples = [make(), make(amount_gross=12000.0), make()]
        result = vote_on_fields(samples, CRITICAL)
        assert result.agreed
        assert result.values["amount_gross"] == 120000.0

    def test_three_different_values_escalate(self):
        samples = [make(amount_gross=1.0), make(amount_gross=2.0), make(amount_gross=3.0)]
        result = vote_on_fields(samples, CRITICAL)
        assert result.decision is Decision.REJECT
        assert not result.agreed
        assert result.reason == "disagreement"
        assert [d.field for d in result.disagreements] == ["amount_gross"]
        assert {v for v, _ in result.disagreements[0].candidates} == {1.0, 2.0, 3.0}

    def test_two_samples_must_agree_exactly(self):
        result = vote_on_fields([make(), make(counterparty_inn="7707083894")], CRITICAL)
        assert result.decision is Decision.REJECT
        assert [d.field for d in result.disagreements] == ["counterparty_inn"]

    def test_tie_is_a_disagreement(self):
        samples = [make(), make(), make(amount_net=1.0), make(amount_net=1.0)]
        result = vote_on_fields(samples, ("amount_net",))
        assert result.decision is Decision.REJECT

    def test_disagreement_outside_critical_fields_is_ignored(self):
        samples = [make(counterparty_name="А"), make(counterparty_name="Б"), make(counterparty_name="В")]
        assert vote_on_fields(samples, CRITICAL).agreed

    def test_candidates_are_sorted_by_votes(self):
        samples = [make(amount_net=5.0), make(amount_net=7.0), make(amount_net=7.0), make(amount_net=9.0), make(amount_net=9.0)]
        result = vote_on_fields(samples, ("amount_net",), min_agreement=3)
        assert result.decision is Decision.REJECT
        counts = [c for _, c in result.disagreements[0].candidates]
        assert counts == sorted(counts, reverse=True)

    def test_failed_sample_counts_against_the_threshold(self):
        # 2 из 3: сэмпл, который не распарсился, не голосует, но порог считается от всех
        assert vote_on_fields([make(), make(), None], CRITICAL).agreed
        result = vote_on_fields([make(), None, None], CRITICAL)
        assert result.decision is Decision.REJECT
        assert result.samples_total == 3 and result.samples_valid == 1

    def test_no_valid_samples(self):
        result = vote_on_fields([None, None], CRITICAL)
        assert result.decision is Decision.REJECT
        assert result.reason == "no_samples"
        assert vote_on_fields([], CRITICAL).reason == "no_samples"

    def test_missing_key_counts_as_null(self):
        samples = [without("vat_amount"), make(vat_amount=None), make(vat_amount=None)]
        result = vote_on_fields(samples, ("vat_amount",))
        assert result.agreed
        assert result.values["vat_amount"] is None

    def test_single_sample_agrees_with_itself(self):
        assert vote_on_fields([VALID], CRITICAL).agreed

    def test_empty_critical_fields_accept(self):
        result = vote_on_fields([VALID, VALID], ())
        assert result.agreed
        assert dict(result.values) == {}

    def test_min_agreement_can_be_raised(self):
        samples = [make(), make(), make(amount_gross=1.0)]
        assert not vote_on_fields(samples, CRITICAL, min_agreement=3).agreed

    def test_samples_are_not_mutated(self):
        samples = [make(), make(amount_gross=1.0), make()]
        snapshot = copy.deepcopy(samples)
        vote_on_fields(samples, CRITICAL)
        assert samples == snapshot


@pytest.mark.unit
class TestMergeVoted:
    def test_takes_whole_first_matching_sample(self):
        samples = [make(amount_gross=1.0, counterparty_name="А"), make(counterparty_name="Б"), make(counterparty_name="В")]
        result = vote_on_fields(samples, CRITICAL)
        merged = merge_voted(samples, result)
        assert merged is not None
        assert merged["counterparty_name"] == "Б"        # первый сэмпл, согласный по критичным полям
        assert merged["amount_gross"] == 120000.0
        assert merged is not samples[1]

    def test_returns_none_without_agreement(self):
        samples = [make(amount_gross=1.0), make(amount_gross=2.0), make(amount_gross=3.0)]
        assert merge_voted(samples, vote_on_fields(samples, CRITICAL)) is None


@pytest.mark.unit
class TestPolicyPlusVote:
    def test_voted_result_goes_through_policy(self):
        samples = [make(amount_net="100 000,00 ₽"), make(), None]
        vote = vote_on_fields(
            [apply_policy(s).data if s else None for s in samples],
            CRITICAL,
        )
        assert vote.agreed
        merged = merge_voted([apply_policy(s).data if s else None for s in samples], vote)
        assert apply_policy(merged).decision is Decision.ACCEPT


@pytest.mark.integration
class TestPolicyIntegration:
    def test_with_real_model_samples(self):
        pytest.skip("Requires a model API key and the completed tasks of lessons 1.4 and 3.1 — run manually")
