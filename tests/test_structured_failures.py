import copy
import json

import pytest

from app.structured.failures import (
    EMPTY_RESPONSE,
    INVALID_JSON,
    LEVEL_OK,
    LEVEL_SCHEMA,
    LEVEL_SEMANTIC,
    LEVEL_SYNTAX,
    LEVELS,
    MISSING_FIELD,
    NOT_AN_OBJECT,
    NOT_IN_ENUM,
    NULL_NOT_ALLOWED,
    RULE_VIOLATION,
    UNEXPECTED_FIELD,
    WRONG_TYPE,
    Classification,
    Failure,
    FailureClassifier,
    FailureStats,
    FieldSpec,
    SemanticRule,
)

SCHEMA = {
    "number": FieldSpec("str"),
    "amount": FieldSpec("float"),
    "vat": FieldSpec("float", nullable=True),
    "status": FieldSpec("str", enum=("draft", "approved", "paid")),
    "tags": FieldSpec("list", required=False),
}

RULES = [
    SemanticRule("vat_not_above_amount", lambda d: d["vat"] is None or d["vat"] <= d["amount"]),
    SemanticRule("amount_positive", lambda d: d["amount"] > 0),
]

GOOD = {"number": "СЧ-1042", "amount": 1200.5, "vat": 200.08, "status": "approved"}


def make(**changes):
    data = copy.deepcopy(GOOD)
    data.update(changes)
    return data


def without(*keys):
    return {k: v for k, v in GOOD.items() if k not in keys}


@pytest.fixture
def clf() -> FailureClassifier:
    return FailureClassifier(SCHEMA, RULES)


def types_of(result: Classification) -> list[str]:
    return [f.type for f in result.failures]


@pytest.mark.unit
class TestFieldSpec:
    def test_unknown_type_rejected(self):
        with pytest.raises(ValueError):
            FieldSpec("decimal")

    def test_known_types_accepted(self):
        for t in ("str", "int", "float", "bool", "list", "object"):
            assert FieldSpec(t).type == t


@pytest.mark.unit
class TestSyntaxLevel:
    def test_valid_json_text_is_ok(self, clf):
        result = clf.classify(json.dumps(GOOD))
        assert result.level == LEVEL_OK
        assert result.ok is True
        assert result.failures == ()

    def test_bytes_accepted(self, clf):
        assert clf.classify(json.dumps(GOOD).encode("utf-8")).ok

    def test_dict_skips_syntax(self, clf):
        assert clf.classify(GOOD).ok

    @pytest.mark.parametrize("raw", ['{"number": "СЧ-1", "amount": ', "Вот результат: {}", "{'a': 1}"])
    def test_broken_text_is_invalid_json(self, clf, raw):
        result = clf.classify(raw)
        assert result.level == LEVEL_SYNTAX
        assert types_of(result) == [INVALID_JSON]
        assert result.failures[0].level == LEVEL_SYNTAX
        assert result.ok is False

    @pytest.mark.parametrize("raw", [None, "", "   \n"])
    def test_empty_response(self, clf, raw):
        result = clf.classify(raw)
        assert result.level == LEVEL_SYNTAX
        assert types_of(result) == [EMPTY_RESPONSE]


@pytest.mark.unit
class TestSchemaLevel:
    def test_amount_as_formatted_string_is_wrong_type(self, clf):
        """Случай из истории урока: «1 200,50 ₽» вместо числа."""
        result = clf.classify(make(amount="1 200,50 ₽"))
        assert result.level == LEVEL_SCHEMA
        assert types_of(result) == [WRONG_TYPE]
        assert result.failures[0].field == "amount"

    def test_numeric_string_is_not_coerced(self, clf):
        assert types_of(clf.classify(make(amount="1200.5"))) == [WRONG_TYPE]

    def test_status_outside_enum(self, clf):
        result = clf.classify(make(status="в обработке"))
        assert result.level == LEVEL_SCHEMA
        assert types_of(result) == [NOT_IN_ENUM]
        assert result.failures[0].field == "status"

    def test_missing_required_field(self, clf):
        result = clf.classify(without("number"))
        assert types_of(result) == [MISSING_FIELD]
        assert result.failures[0].field == "number"

    def test_missing_optional_field_is_fine(self, clf):
        assert "tags" not in GOOD
        assert clf.classify(GOOD).ok

    def test_unexpected_field(self, clf):
        result = clf.classify(make(comment="лишнее"))
        assert types_of(result) == [UNEXPECTED_FIELD]
        assert result.failures[0].field == "comment"

    def test_allow_extra(self):
        loose = FailureClassifier(SCHEMA, RULES, allow_extra=True)
        assert loose.classify(make(comment="лишнее")).ok

    def test_null_in_non_nullable_field(self, clf):
        result = clf.classify(make(amount=None))
        assert types_of(result) == [NULL_NOT_ALLOWED]
        assert result.failures[0].field == "amount"

    def test_null_in_nullable_field_is_fine(self, clf):
        assert clf.classify(make(vat=None)).ok

    def test_int_is_valid_float(self, clf):
        assert clf.classify(make(amount=1200)).ok

    def test_bool_is_not_a_number(self, clf):
        assert types_of(clf.classify(make(amount=True))) == [WRONG_TYPE]

    def test_list_field_type(self, clf):
        assert clf.classify(make(tags=["urgent"])).ok
        assert types_of(clf.classify(make(tags="urgent"))) == [WRONG_TYPE]

    @pytest.mark.parametrize("raw", ["[]", "42", '"text"'])
    def test_valid_json_but_not_object(self, clf, raw):
        result = clf.classify(raw)
        assert result.level == LEVEL_SCHEMA
        assert types_of(result) == [NOT_AN_OBJECT]

    def test_collects_all_schema_failures(self, clf):
        result = clf.classify({"amount": "много", "status": "?", "extra": 1})
        assert result.level == LEVEL_SCHEMA
        assert sorted(types_of(result)) == sorted(
            [MISSING_FIELD, MISSING_FIELD, WRONG_TYPE, NOT_IN_ENUM, UNEXPECTED_FIELD]
        )

    def test_schema_failure_skips_semantic_rules(self, clf):
        # amount — строка: правило amount_positive упало бы с TypeError, но до него дело не доходит
        result = clf.classify(make(amount="-5"))
        assert result.level == LEVEL_SCHEMA
        assert RULE_VIOLATION not in types_of(result)

    def test_enum_not_checked_when_type_is_wrong(self, clf):
        assert types_of(clf.classify(make(status=7))) == [WRONG_TYPE]


@pytest.mark.unit
class TestSemanticLevel:
    def test_schema_valid_but_rule_violated(self, clf):
        result = clf.classify(make(amount=0.0, vat=None))
        assert result.level == LEVEL_SEMANTIC
        assert types_of(result) == [RULE_VIOLATION]
        assert result.failures[0].field == "amount_positive"
        assert result.failures[0].level == LEVEL_SEMANTIC

    def test_vat_above_amount(self, clf):
        result = clf.classify(make(amount=100.0, vat=500.0))
        assert result.level == LEVEL_SEMANTIC
        assert [f.field for f in result.failures] == ["vat_not_above_amount"]

    def test_all_violated_rules_are_reported(self, clf):
        result = clf.classify(make(amount=-10.0, vat=5.0))
        assert {f.field for f in result.failures} == {"amount_positive", "vat_not_above_amount"}

    def test_rule_that_raises_counts_as_violation(self):
        boom = SemanticRule("boom", lambda d: 1 / 0)
        result = FailureClassifier(SCHEMA, [boom]).classify(GOOD)
        assert result.level == LEVEL_SEMANTIC
        assert types_of(result) == [RULE_VIOLATION]
        assert result.failures[0].field == "boom"

    def test_no_rules_means_schema_valid_is_ok(self):
        assert FailureClassifier(SCHEMA).classify(make(amount=-1.0)).ok


@pytest.mark.unit
class TestNoSilentDefaults:
    def test_input_dict_is_not_mutated(self, clf):
        data = without("number", "vat")
        snapshot = copy.deepcopy(data)
        clf.classify(data)
        assert data == snapshot

    def test_missing_field_is_never_filled(self, clf):
        """Классификатор сообщает о пропуске, а не подставляет 0 вместо суммы."""
        result = clf.classify(without("amount"))
        assert not result.ok
        assert result.failures[0].type == MISSING_FIELD


@pytest.mark.unit
class TestFailureStats:
    @pytest.fixture
    def stats(self, clf) -> FailureStats:
        s = FailureStats()
        responses = [
            GOOD,
            GOOD,
            "Вот результат: {}",
            make(amount="1 200,50 ₽"),
            make(status="в обработке"),
            make(amount="2 000 ₽", status="???"),
            make(amount=0.0, vat=None),
        ]
        for r in responses:
            s.record(clf.classify(r))
        return s

    def test_empty_stats(self):
        s = FailureStats()
        assert s.total == 0
        assert s.ok_count == 0
        assert s.failure_rate() == 0.0
        assert s.by_type() == {}
        assert s.top_types() == []

    def test_totals(self, stats):
        assert stats.total == 7
        assert stats.ok_count == 2

    def test_by_level_has_all_levels(self, stats):
        assert stats.by_level() == {
            LEVEL_OK: 2,
            LEVEL_SYNTAX: 1,
            LEVEL_SCHEMA: 3,
            LEVEL_SEMANTIC: 1,
        }
        assert set(FailureStats().by_level()) == set(LEVELS)

    def test_by_type_counts_every_failure(self, stats):
        assert stats.by_type() == {
            INVALID_JSON: 1,
            WRONG_TYPE: 2,
            NOT_IN_ENUM: 2,
            RULE_VIOLATION: 1,
        }

    def test_by_field(self, stats):
        by_field = stats.by_field()
        assert by_field["amount"] == 2
        assert by_field["status"] == 2
        assert by_field["amount_positive"] == 1

    def test_failure_rate(self, stats):
        assert stats.failure_rate() == pytest.approx(5 / 7)
        assert stats.failure_rate(LEVEL_SCHEMA) == pytest.approx(3 / 7)
        assert stats.failure_rate(LEVEL_SYNTAX) == pytest.approx(1 / 7)

    def test_unknown_level_rejected(self, stats):
        with pytest.raises(ValueError):
            stats.failure_rate("fatal")

    def test_top_types_sorted_with_tie_break_by_name(self, stats):
        assert stats.top_types(3) == [(NOT_IN_ENUM, 2), (WRONG_TYPE, 2), (INVALID_JSON, 1)]
        assert stats.top_types(1) == [(NOT_IN_ENUM, 2)]

    def test_reset(self, stats):
        stats.reset()
        assert stats.total == 0
        assert stats.by_type() == {}

    def test_failure_dataclass_is_hashable(self):
        f = Failure(LEVEL_SCHEMA, WRONG_TYPE, "amount")
        assert f in {f}


@pytest.mark.integration
class TestFailuresWithRealModel:
    """Требует ключ провайдера и реальные ответы модели — запускать вручную."""

    def test_classify_real_responses(self):
        pytest.skip("Requires LLM provider — run manually")
