from __future__ import annotations

import json

import pytest
from pydantic import BaseModel, Field, ValidationError

from app.economics.schema_cost import (
    DEFAULT_ENUM_CODES,
    DEFAULT_PRICE,
    ResponseFormat,
    ResponseVariant,
    SerializationStyle,
    all_field_names,
    apply_enum_codes,
    check_alias_descriptions,
    compare_variants,
    count_response_tokens,
    drop_nulls,
    evidence_as_ids,
    expansion_ratio,
    from_compact,
    make_alias_model,
    make_short_aliases,
    make_token_counter,
    monthly_saving_rub,
    output_cost_rub,
    rename_keys,
    sample_documents,
    sample_evidence_pair,
    sample_source_sentences,
    serialize_response,
    walk_models,
)
from app.routing.cost import ModelPrice
from app.structured.schemas import DocumentExtraction
from app.structured.semantic import SentenceGroundedExtraction


def len_counter(text: str) -> int:
    """Fake-счётчик: один токен на символ, чтобы ожидаемые числа считались в уме."""
    return len(text)


@pytest.fixture
def docs() -> list[dict]:
    return sample_documents()


@pytest.fixture
def aliases() -> dict[str, str]:
    return make_short_aliases(all_field_names(SentenceGroundedExtraction))


@pytest.mark.unit
class TestTokenCounter:
    def test_empty_is_zero(self):
        assert make_token_counter()("") == 0

    def test_non_empty_at_least_one(self):
        assert make_token_counter(10)("a") == 1

    def test_rounds_up(self):
        counter = make_token_counter(2.4)
        assert counter("x" * 24) == 10
        assert counter("x" * 25) == 11

    @pytest.mark.parametrize("bad", [0, -1, -0.5])
    def test_bad_chars_per_token(self, bad):
        with pytest.raises(ValueError):
            make_token_counter(bad)


@pytest.mark.unit
class TestSerialization:
    DATA = {"name": "ООО «Ромашка»", "items": [1, 2], "nested": {"a": None}}

    def test_pretty_has_indent(self):
        text = serialize_response(self.DATA, style=SerializationStyle.PRETTY)
        assert "\n" in text and '  "name"' in text

    def test_minified_has_no_spaces_between_tokens(self):
        text = serialize_response(self.DATA, style=SerializationStyle.MINIFIED)
        assert "\n" not in text
        assert '"name":"' in text and '","items"' in text

    def test_cyrillic_not_escaped(self):
        for style in SerializationStyle:
            assert "Ромашка" in serialize_response(self.DATA, style=style)

    def test_both_styles_are_same_json(self):
        pretty = serialize_response(self.DATA, style=SerializationStyle.PRETTY)
        mini = serialize_response(self.DATA, style=SerializationStyle.MINIFIED)
        assert json.loads(pretty) == json.loads(mini) == self.DATA

    def test_default_style_is_minified(self):
        assert serialize_response({"a": 1}) == '{"a":1}'


@pytest.mark.unit
class TestDropNulls:
    def test_removes_none_recursively(self):
        data = {"a": 1, "b": None, "c": {"d": None, "e": 2}, "f": [{"g": None, "h": 3}]}
        assert drop_nulls(data) == {"a": 1, "c": {"e": 2}, "f": [{"h": 3}]}

    def test_falsy_values_survive(self):
        data = {"zero": 0, "empty": "", "no": False, "list": []}
        assert drop_nulls(data) == data

    def test_keep_protects_listed_keys(self):
        assert drop_nulls({"a": None, "b": None}, keep=frozenset({"a"})) == {"a": None}

    def test_does_not_mutate_input(self):
        data = {"a": None, "b": {"c": None}}
        drop_nulls(data)
        assert data == {"a": None, "b": {"c": None}}


@pytest.mark.unit
class TestRenameKeys:
    def test_renames_nested_and_in_lists(self):
        data = {"amount": 1, "evidence": [{"field": "x", "sentence_id": 2}]}
        out = rename_keys(data, {"amount": "a", "evidence": "e", "field": "f", "sentence_id": "si"})
        assert out == {"a": 1, "e": [{"f": "x", "si": 2}]}

    def test_unmapped_keys_stay(self):
        assert rename_keys({"a": 1, "b": 2}, {"a": "x"}) == {"x": 1, "b": 2}

    def test_collision_raises(self):
        with pytest.raises(ValueError):
            rename_keys({"a": 1, "b": 2}, {"a": "x", "b": "x"})

    def test_collision_with_existing_key_raises(self):
        with pytest.raises(ValueError):
            rename_keys({"a": 1, "x": 2}, {"a": "x"})

    def test_values_are_not_renamed(self):
        assert rename_keys({"a": "a"}, {"a": "x"}) == {"x": "a"}

    def test_does_not_mutate_input(self):
        data = {"a": {"b": 1}}
        rename_keys(data, {"a": "x", "b": "y"})
        assert data == {"a": {"b": 1}}


@pytest.mark.unit
class TestEnumCodes:
    def test_replaces_values(self):
        out = apply_enum_codes({"doc_type": "invoice", "status": "paid"}, DEFAULT_ENUM_CODES)
        assert out == {"doc_type": "I", "status": "p"}

    def test_unknown_value_stays(self):
        assert apply_enum_codes({"doc_type": "memo"}, DEFAULT_ENUM_CODES) == {"doc_type": "memo"}

    def test_only_listed_fields_and_strings(self):
        data = {"number": "invoice", "status": None}
        assert apply_enum_codes(data, DEFAULT_ENUM_CODES) == data

    def test_applies_in_nested_objects(self):
        out = apply_enum_codes({"items": [{"status": "draft"}]}, DEFAULT_ENUM_CODES)
        assert out == {"items": [{"status": "d"}]}


@pytest.mark.unit
class TestShortAliases:
    def test_initials(self):
        assert make_short_aliases(["doc_type", "number", "counterparty_inn"]) == {
            "doc_type": "dt", "number": "n", "counterparty_inn": "ci",
        }

    def test_collisions_get_numeric_suffix(self):
        result = make_short_aliases(["status", "state", "size"])
        assert result == {"status": "s", "state": "s2", "size": "s3"}

    def test_duplicates_in_input_are_ignored(self):
        assert make_short_aliases(["a_b", "a_b"]) == {"a_b": "ab"}

    def test_aliases_are_unique_for_whole_domain(self, aliases):
        assert len(set(aliases.values())) == len(aliases)

    def test_all_aliases_shorter_than_names(self, aliases):
        assert all(len(alias) < len(name) for name, alias in aliases.items() if len(name) > 2)

    def test_empty(self):
        assert make_short_aliases([]) == {}


@pytest.mark.unit
class TestWalkModels:
    def test_finds_nested_models(self):
        names = [m.__name__ for m in walk_models(SentenceGroundedExtraction)]
        assert names[0] == "SentenceGroundedExtraction"
        assert "SentenceEvidence" in names

    def test_plain_model_returns_itself(self):
        assert walk_models(DocumentExtraction) == [DocumentExtraction]

    def test_field_names_include_nested_without_duplicates(self):
        names = all_field_names(SentenceGroundedExtraction)
        assert "evidence" in names and "sentence_id" in names and "field" in names
        assert len(names) == len(set(names))
        assert names[:3] == ["rationale", "doc_type", "number"]


@pytest.mark.unit
class TestAliasModel:
    def test_json_schema_uses_short_keys(self, aliases):
        compact = make_alias_model(DocumentExtraction, aliases)
        props = compact.model_json_schema()["properties"]
        assert set(props) == {aliases[n] for n in DocumentExtraction.model_fields}
        assert "amount_net" not in props

    def test_descriptions_survive_aliasing(self, aliases):
        compact = make_alias_model(DocumentExtraction, aliases)
        props = compact.model_json_schema()["properties"]
        assert props["an"]["description"] == DocumentExtraction.model_fields["amount_net"].description

    def test_field_order_is_preserved(self, aliases):
        compact = make_alias_model(DocumentExtraction, aliases)
        assert list(compact.model_fields) == list(DocumentExtraction.model_fields)
        keys = list(compact.model_json_schema()["properties"])
        assert keys == [aliases[n] for n in DocumentExtraction.model_fields]

    def test_validates_short_keys_and_full_names(self, aliases, docs):
        compact = make_alias_model(DocumentExtraction, aliases)
        short = rename_keys(docs[0], aliases)
        by_alias = compact.model_validate(short)
        by_name = compact.model_validate(docs[0])
        assert by_alias.amount_net == 100000.0
        assert by_alias == by_name

    def test_dump_by_alias_gives_short_keys(self, aliases, docs):
        compact = make_alias_model(DocumentExtraction, aliases)
        obj = compact.model_validate(docs[0])
        assert set(obj.model_dump(by_alias=True)) == set(aliases[n] for n in DocumentExtraction.model_fields)
        assert "amount_net" in obj.model_dump()

    def test_nested_models_get_aliases_too(self, aliases):
        compact = make_alias_model(SentenceGroundedExtraction, aliases)
        schema = compact.model_json_schema()
        assert "e" in schema["properties"]
        item = next(d for d in schema["$defs"].values() if "properties" in d)
        assert set(item["properties"]) == {"f", "si"}
        parsed = compact.model_validate({**sample_documents()[0], "evidence": [{"f": "number", "si": 1}]})
        assert parsed.evidence[0].sentence_id == 1

    def test_extra_keys_still_forbidden(self, aliases, docs):
        compact = make_alias_model(DocumentExtraction, aliases)
        with pytest.raises(ValidationError):
            compact.model_validate({**rename_keys(docs[0], aliases), "zzz": 1})

    def test_alias_collision_raises(self):
        class M(BaseModel):
            a: int = Field(description="поле a")
            b: int = Field(description="поле b")

        with pytest.raises(ValueError):
            make_alias_model(M, {"a": "x", "b": "x"})

    def test_original_model_is_untouched(self, aliases):
        make_alias_model(DocumentExtraction, aliases)
        assert "amount_net" in DocumentExtraction.model_json_schema()["properties"]

    def test_from_compact_returns_full_model(self, aliases, docs):
        compact = make_alias_model(DocumentExtraction, aliases)
        raw = ResponseFormat("c", key_map=aliases).render(docs[0])
        result = from_compact(compact, DocumentExtraction, raw)
        assert isinstance(result, DocumentExtraction)
        assert result == DocumentExtraction.model_validate(docs[0])
        assert result.amount_net == 100000.0

    def test_from_compact_accepts_dict(self, aliases, docs):
        compact = make_alias_model(DocumentExtraction, aliases)
        result = from_compact(compact, DocumentExtraction, rename_keys(docs[2], aliases))
        assert result.number == "Д-17/2025"

    def test_from_compact_bad_json_raises_validation_error(self, aliases):
        compact = make_alias_model(DocumentExtraction, aliases)
        with pytest.raises(ValidationError):
            from_compact(compact, DocumentExtraction, '{"r":"x"}')


@pytest.mark.unit
class TestAliasDescriptions:
    def test_documented_domain_has_no_problems(self, aliases):
        assert check_alias_descriptions(SentenceGroundedExtraction, aliases) == []

    def test_flags_aliased_field_without_description(self):
        class M(BaseModel):
            amount: float
            comment: str = Field(description="Свободный комментарий к документу")

        problems = check_alias_descriptions(M, {"amount": "a", "comment": "c"})
        assert problems == ["M.amount"]

    def test_short_description_is_flagged(self):
        class M(BaseModel):
            amount: float = Field(description="сумма")

        assert check_alias_descriptions(M, {"amount": "a"}) == ["M.amount"]
        assert check_alias_descriptions(M, {"amount": "a"}, min_len=3) == []

    def test_not_aliased_field_is_ignored(self):
        class M(BaseModel):
            amount: float

        assert check_alias_descriptions(M, {}) == []

    def test_nested_models_are_checked(self):
        class Inner(BaseModel):
            sentence_id: int

        class Outer(BaseModel):
            item: Inner = Field(description="Вложенный объект со ссылкой на предложение")

        assert check_alias_descriptions(Outer, {"item": "i", "sentence_id": "si"}) == ["Inner.sentence_id"]


@pytest.mark.unit
class TestEvidenceAsIds:
    def test_replaces_quotes_with_sentence_ids(self):
        sentences = sample_source_sentences()
        ev = [
            {"field": "number", "quote": "Счёт № 45-2025"},
            {"field": "amount_gross", "quote": "Итого к оплате 120 000,00 руб."},
        ]
        assert evidence_as_ids(ev, sentences) == [
            {"field": "number", "sentence_id": 1},
            {"field": "amount_gross", "sentence_id": 3},
        ]

    def test_whitespace_is_normalized(self):
        ev = [{"field": "amount_gross", "quote": "Итого  к\xa0оплате\n120 000,00 руб."}]
        assert evidence_as_ids(ev, sample_source_sentences()) == [{"field": "amount_gross", "sentence_id": 3}]

    def test_first_matching_sentence_wins(self):
        assert evidence_as_ids([{"field": "x", "quote": "руб."}], sample_source_sentences())[0]["sentence_id"] == 2

    def test_missing_quote_raises(self):
        with pytest.raises(ValueError):
            evidence_as_ids([{"field": "number", "quote": "этого нет в источнике"}], sample_source_sentences())

    def test_empty_evidence(self):
        assert evidence_as_ids([], sample_source_sentences()) == []


@pytest.mark.unit
class TestResponseFormat:
    def test_default_is_minified_everything_else_untouched(self, docs):
        assert ResponseFormat("m").render(docs[0]) == serialize_response(docs[0])

    def test_pretty(self, docs):
        assert "\n" in ResponseFormat("p", pretty=True).render(docs[0])

    def test_drop_null_fields(self, docs):
        out = json.loads(ResponseFormat("n", drop_null_fields=True).render(docs[1]))
        assert "number" not in out and "amount_net" not in out
        assert out["counterparty_name"] == "АО «Вектор»"

    def test_key_map(self, docs, aliases):
        out = json.loads(ResponseFormat("k", key_map=aliases).render(docs[0]))
        assert out["an"] == 100000.0 and "amount_net" not in out

    def test_enum_codes_use_full_field_names(self, docs, aliases):
        fmt = ResponseFormat("e", key_map=aliases, enum_codes=DEFAULT_ENUM_CODES)
        out = json.loads(fmt.render(docs[0]))
        assert out["dt"] == "I" and out["s"] == "p"

    def test_does_not_mutate_example(self, docs, aliases):
        snapshot = json.loads(json.dumps(docs[1]))
        ResponseFormat("all", True, True, aliases, DEFAULT_ENUM_CODES).render(docs[1])
        assert docs[1] == snapshot

    def test_render_is_valid_json_in_every_combination(self, docs, aliases):
        for pretty in (True, False):
            for drop in (True, False):
                text = ResponseFormat("x", pretty, drop, aliases).render(docs[2])
                assert isinstance(json.loads(text), dict)


@pytest.mark.unit
class TestCostAndCounting:
    def test_count_uses_injected_counter(self, docs):
        fmt = ResponseFormat("m")
        assert count_response_tokens(docs[0], fmt, len_counter) == len(fmt.render(docs[0]))

    def test_count_default_counter(self, docs):
        fmt = ResponseFormat("m")
        assert count_response_tokens(docs[0], fmt) == make_token_counter()(fmt.render(docs[0]))

    def test_output_cost_strong_default(self):
        assert output_cost_rub(1_000_000) == pytest.approx(5400)
        assert output_cost_rub(1000, DEFAULT_PRICE) == pytest.approx(5.4)

    def test_output_cost_custom_price(self):
        assert output_cost_rub(1_000_000, ModelPrice(100, 270)) == pytest.approx(270)

    def test_output_cost_negative_tokens(self):
        with pytest.raises(ValueError):
            output_cost_rub(-1)


@pytest.mark.unit
class TestCompareVariants:
    def test_first_variant_is_baseline(self, docs):
        result = compare_variants(
            [ResponseVariant("a", docs, ResponseFormat("a")), ResponseVariant("b", docs, ResponseFormat("b"))]
        )
        assert result[0].saving_pct == 0.0 and result[1].saving_pct == 0.0
        assert [r.name for r in result] == ["a", "b"]

    def test_exact_numbers_with_len_counter(self):
        base = [{"k": "xxxx"}]  # {"k":"xxxx"} = 12 символов
        variants = [
            ResponseVariant("long", base, ResponseFormat("l")),
            ResponseVariant("short", base, ResponseFormat("s", key_map={"k": "z"})),
        ]
        long_, short = compare_variants(variants, counter=len_counter)
        assert long_.avg_tokens == 12 and short.avg_tokens == 12
        variants = [
            ResponseVariant("long", [{"key": "xxxx"}], ResponseFormat("l")),  # 14 символов
            ResponseVariant("short", [{"key": "xxxx"}], ResponseFormat("s", key_map={"key": "k"})),  # 12
        ]
        long_, short = compare_variants(variants, counter=len_counter)
        assert (long_.avg_tokens, short.avg_tokens) == (14, 12)
        assert short.saving_pct == pytest.approx(100 * 2 / 14)

    def test_average_over_examples(self):
        examples = [{"a": "x"}, {"a": "xxxxxx"}]  # 9 и 14 символов
        (only,) = compare_variants([ResponseVariant("v", examples, ResponseFormat("v"))], counter=len_counter)
        assert only.avg_tokens == pytest.approx(11.5)
        assert only.avg_chars == pytest.approx(11.5)

    def test_cost_follows_price(self):
        variants = [ResponseVariant("v", [{"a": "x" * 100}], ResponseFormat("v"))]
        (res,) = compare_variants(variants, price=ModelPrice(0, 1_000_000), counter=len_counter)
        assert res.avg_tokens == 108
        assert res.avg_cost_rub == pytest.approx(108.0)
        assert res.cost_per_1000_rub == pytest.approx(108_000.0)

    def test_default_price_is_strong_default(self, docs):
        (res,) = compare_variants([ResponseVariant("v", docs, ResponseFormat("v"))], counter=len_counter)
        assert res.avg_cost_rub == pytest.approx(res.avg_tokens * 5400 / 1_000_000)

    def test_each_technique_reduces_tokens(self, docs, aliases):
        formats = [
            ResponseFormat("pretty", pretty=True),
            ResponseFormat("minified"),
            ResponseFormat("no_nulls", drop_null_fields=True),
            ResponseFormat("short_keys", drop_null_fields=True, key_map=aliases),
        ]
        result = compare_variants([ResponseVariant(f.name, docs, f) for f in formats])
        tokens = [r.avg_tokens for r in result]
        assert tokens == sorted(tokens, reverse=True) and len(set(tokens)) == 4
        assert [r.saving_pct for r in result] == sorted(r.saving_pct for r in result)
        assert result[-1].saving_pct > 30

    def test_ids_instead_of_quotes_save_tokens(self):
        by_quotes, by_ids = sample_evidence_pair()
        fmt = ResponseFormat("p", pretty=True)
        quotes, ids = compare_variants(
            [ResponseVariant("quotes", [by_quotes], fmt), ResponseVariant("ids", [by_ids], fmt)]
        )
        assert ids.avg_tokens < quotes.avg_tokens
        assert ids.saving_pct > 20

    def test_combined_savings_on_grounded_answer(self, aliases):
        by_quotes, by_ids = sample_evidence_pair()
        base = ResponseVariant("verbose", [by_quotes], ResponseFormat("v", pretty=True))
        best = ResponseVariant(
            "compact", [by_ids], ResponseFormat("c", drop_null_fields=True, key_map=aliases)
        )
        _, compact = compare_variants([base, best])
        assert compact.saving_pct > 50

    def test_validation(self, docs):
        v = ResponseVariant("a", docs, ResponseFormat("a"))
        with pytest.raises(ValueError):
            compare_variants([])
        with pytest.raises(ValueError):
            compare_variants([v, v])
        with pytest.raises(ValueError):
            compare_variants([ResponseVariant("empty", [], ResponseFormat("e"))])


@pytest.mark.unit
class TestEconomics:
    def test_expansion_ratio(self):
        assert expansion_ratio(150, 50) == pytest.approx(3.0)

    def test_expansion_ratio_zero_source(self):
        with pytest.raises(ValueError):
            expansion_ratio(10, 0)

    def test_story_numbers_on_sample_invoice(self, docs):
        """История урока: JSON-ответ в ~3 раза длиннее тех же фактов, записанных строкой."""
        counter = make_token_counter()
        plain = (
            "Счёт 45-2025 от 12.03.2025, ООО «Ромашка», ИНН 7707083893; "
            "без НДС 100000, НДС 20000, всего 120000 руб.; оплачен."
        )
        pretty_tokens = count_response_tokens(docs[0], ResponseFormat("p", pretty=True), counter)
        assert 2.5 <= expansion_ratio(pretty_tokens, counter(plain)) <= 4.5

    def test_monthly_saving(self, docs):
        pretty, mini = compare_variants(
            [
                ResponseVariant("pretty", docs, ResponseFormat("p", pretty=True)),
                ResponseVariant("min", docs, ResponseFormat("m")),
            ]
        )
        expected = (pretty.avg_cost_rub - mini.avg_cost_rub) * 300_000
        assert monthly_saving_rub(pretty, mini, 300_000) == pytest.approx(expected)
        assert monthly_saving_rub(pretty, mini, 300_000) > 0
        assert monthly_saving_rub(pretty, pretty, 300_000) == 0
        assert monthly_saving_rub(mini, pretty, 1000) < 0

    def test_monthly_saving_negative_calls(self, docs):
        (a,) = compare_variants([ResponseVariant("a", docs, ResponseFormat("a"))])
        with pytest.raises(ValueError):
            monthly_saving_rub(a, a, -1)


@pytest.mark.integration
class TestRealTokenizer:
    """Требует tiktoken (или счётчика вашего провайдера). Запускайте вручную."""

    def test_ranking_matches_heuristic(self, docs):
        tiktoken = pytest.importorskip("tiktoken")
        enc = tiktoken.get_encoding("cl100k_base")
        pretty = len(enc.encode(ResponseFormat("p", pretty=True).render(docs[0])))
        mini = len(enc.encode(ResponseFormat("m").render(docs[0])))
        assert mini < pretty
