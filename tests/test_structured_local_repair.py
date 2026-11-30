from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.structured.local_repair import (
    REASON_RISKY_DISABLED,
    REASON_VALIDATION_FAILED,
    STEP_CLOSE_BRACKETS,
    STEP_EXTRACT_SPAN,
    STEP_SINGLE_QUOTES,
    STEP_STRIP_FENCE,
    STEP_TRAILING_COMMAS,
    PartialJsonStream,
    close_open_brackets,
    consume_stream,
    extract_json_span,
    local_repair,
    pydantic_validator,
    remove_trailing_commas,
    single_to_double_quotes,
    strip_markdown_fence,
)
from app.structured.parsing import ParseErrorKind
from app.structured.schemas import DocumentExtraction

CORPUS_PATH = Path(__file__).parent / "fixtures" / "structured_broken_outputs.jsonl"


def load_corpus() -> list[dict]:
    with CORPUS_PATH.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


CORPUS = load_corpus()

VALIDATORS = {
    None: None,
    "accept_all": lambda value: True,
    "extraction": pydantic_validator(DocumentExtraction),
}

EXPECTED_KIND = {
    STEP_STRIP_FENCE: ParseErrorKind.MARKDOWN_FENCE,
    STEP_EXTRACT_SPAN: ParseErrorKind.SURROUNDING_TEXT,
    STEP_SINGLE_QUOTES: ParseErrorKind.SYNTAX,
    STEP_TRAILING_COMMAS: ParseErrorKind.SYNTAX,
    STEP_CLOSE_BRACKETS: ParseErrorKind.TRUNCATED,
}


# ---------------------------------------------------------------- отдельные исправления

@pytest.mark.unit
class TestSingleFixes:
    def test_strip_fence(self):
        assert strip_markdown_fence('```json\n{"a": 1}\n```') == '{"a": 1}'

    def test_strip_fence_without_closing(self):
        assert strip_markdown_fence('```\n{"a": 1}') == '{"a": 1}'

    def test_strip_fence_absent(self):
        assert strip_markdown_fence('{"a": 1}') is None

    def test_extract_span_cuts_prefix_and_suffix(self):
        assert extract_json_span('Вот: {"a": [1, 2]} Готово.') == '{"a": [1, 2]}'

    def test_extract_span_ignores_brackets_inside_strings(self):
        assert extract_json_span('x {"a": "}"} y') == '{"a": "}"}'

    def test_extract_span_nothing_to_do(self):
        assert extract_json_span('{"a": 1}') is None
        assert extract_json_span("просто текст") is None

    def test_single_quotes(self):
        assert json.loads(single_to_double_quotes("{'a': 'б'}")) == {"a": "б"}

    def test_single_quotes_refuses_mixed_quotes(self):
        # непонятно, что апостроф, а что кавычка: не угадываем
        assert single_to_double_quotes("""{"a": 'b'}""") is None

    def test_single_quotes_unterminated(self):
        assert single_to_double_quotes("{'a': 'b") is None

    def test_trailing_commas(self):
        assert json.loads(remove_trailing_commas('{"a": [1, 2, ], }')) == {"a": [1, 2]}

    def test_trailing_commas_keep_string_content(self):
        assert remove_trailing_commas('{"a": "x,}"}') is None

    def test_close_brackets_success(self):
        text, info = close_open_brackets('{"a": [{"b": 1}, {"b": "x"}')
        assert json.loads(text) == {"a": [{"b": 1}, {"b": "x"}]}
        assert "]}" in info

    @pytest.mark.parametrize(
        "text, reason",
        [
            ('{"a": "обор', "truncated_in_string"),
            ('{"a": 1000', "truncated_in_number"),
            ('{"a": 1, "b":', "truncated_unclosable"),
            ('{"a": 1, "b"', "truncated_unclosable"),
        ],
    )
    def test_close_brackets_refusals(self, text, reason):
        closed, info = close_open_brackets(text)
        assert closed is None
        assert info == reason


# ---------------------------------------------------------------- конвейер и журнал

@pytest.mark.unit
class TestLocalRepairPipeline:
    def test_valid_json_needs_no_repair(self):
        result = local_repair('{"a": 1}')
        assert result.ok and result.value == {"a": 1}
        assert result.steps == ()
        assert not result.risky

    def test_null_is_valid_value(self):
        result = local_repair("null")
        assert result.ok and result.value is None

    def test_steps_are_bound_to_parse_error_kinds(self):
        result = local_repair("Ответ:\n```json\n{'a': 1,}\n```")
        assert result.ok
        assert result.step_names == (STEP_STRIP_FENCE, STEP_SINGLE_QUOTES, STEP_TRAILING_COMMAS)
        assert [s.kind for s in result.steps] == [
            ParseErrorKind.MARKDOWN_FENCE,
            ParseErrorKind.SYNTAX,
            ParseErrorKind.SYNTAX,
        ]
        assert not any(s.risky for s in result.steps)

    def test_journal_does_not_leak_payload(self):
        raw = "Вот: ```json\n{'name': 'ООО Секретная', 'inn': '7707083893',}\n```"
        result = local_repair(raw)
        assert result.ok
        for step in result.steps:
            assert "Секретная" not in step.detail
            assert "7707083893" not in step.detail

    def test_risky_step_requires_validator(self):
        result = local_repair('{"a": ["x"')
        assert not result.ok
        assert result.value is None
        assert result.reason == "validation_required"
        assert result.steps[-1].name == STEP_CLOSE_BRACKETS
        assert result.steps[-1].risky
        assert result.risky

    def test_risky_step_disabled(self):
        result = local_repair('{"a": ["x"', validator=lambda v: True, allow_risky=False)
        assert not result.ok and result.reason == REASON_RISKY_DISABLED

    def test_risky_step_rejected_by_validator(self):
        result = local_repair('{"a": ["x"', validator=lambda v: False)
        assert not result.ok and result.reason == REASON_VALIDATION_FAILED

    def test_validator_not_called_for_safe_steps(self):
        calls = []

        def validator(value):
            calls.append(value)
            return False

        result = local_repair("```json\n{'a': 1}\n```", validator=validator)
        assert result.ok
        assert calls == []

    def test_repair_is_idempotent(self):
        first = local_repair("Вот:\n```json\n{'a': [1, 2,],}\n```")
        assert first.ok
        second = local_repair(first.repaired_text)
        assert second.ok and second.steps == ()
        assert second.value == first.value

    def test_truncated_string_value_is_never_completed(self):
        result = local_repair('{"counterparty_name": "ООО «Рома', validator=lambda v: True)
        assert not result.ok
        assert result.value is None

    def test_never_raises_on_garbage(self):
        for raw in ["", "{", "[", '"', "{'", '{"a"', "```", "```json", "}{", "\x00", "[[[[", '{"a": "\\']:
            result = local_repair(raw, validator=lambda v: True)
            assert isinstance(result.ok, bool)
            if not result.ok:
                assert result.value is None and result.reason


# ---------------------------------------------------------------- корпус реальных сломанных ответов

@pytest.mark.unit
class TestBrokenOutputsCorpus:
    def test_corpus_is_not_empty_and_ids_unique(self):
        ids = [c["id"] for c in CORPUS]
        assert len(ids) >= 15
        assert len(ids) == len(set(ids))

    def test_corpus_covers_every_repair_class(self):
        used = {name for c in CORPUS for name in c["expect_steps"]}
        assert used >= set(EXPECTED_KIND)
        assert any(c["expect_reason"] == "truncated_in_string" for c in CORPUS)
        assert any(c["expect_reason"] == "truncated_in_number" for c in CORPUS)

    @pytest.mark.parametrize("case", CORPUS, ids=[c["id"] for c in CORPUS])
    def test_case(self, case):
        result = local_repair(case["raw"], validator=VALIDATORS[case["validator"]])
        assert result.ok is case["expect_ok"], case["note"]
        assert result.step_names == tuple(case["expect_steps"]), case["note"]
        assert result.risky is case["expect_risky"]
        if case["expect_ok"]:
            assert result.value == case["expect_value"]
            assert result.reason is None
        else:
            assert result.value is None
            assert result.reason == case["expect_reason"]
        for step in result.steps:
            assert step.kind is EXPECTED_KIND[step.name]
            assert step.risky is (step.name == STEP_CLOSE_BRACKETS)


# ---------------------------------------------------------------- фаззинг (нужен hypothesis)

@pytest.mark.unit
class TestFuzz:
    """hypothesis не входит в requirements.txt: pip install hypothesis. Без него тесты пропускаются."""

    def test_never_raises_and_result_is_consistent(self):
        pytest.importorskip("hypothesis")
        from hypothesis import given, settings
        from hypothesis import strategies as st

        alphabet = st.sampled_from(list('{}[]",:\'` \n\\') + list("ab1-.e") + ["true", "null", "```json"])
        raw_strategy = st.one_of(st.text(), st.lists(alphabet, max_size=40).map("".join))

        @settings(max_examples=300, deadline=None)
        @given(raw_strategy)
        def run(raw):
            result = local_repair(raw, validator=lambda v: True)
            if result.ok:
                assert result.value == json.loads(result.repaired_text)
            else:
                assert result.value is None and result.reason
            # повторный запуск на починенном тексте ничего не меняет
            if result.ok:
                again = local_repair(result.repaired_text)
                assert again.ok and again.steps == ()

        run()

    def test_wrappers_do_not_change_data(self):
        pytest.importorskip("hypothesis")
        from hypothesis import given, settings
        from hypothesis import strategies as st

        scalars = st.one_of(st.none(), st.booleans(), st.integers(), st.text())
        values = st.recursive(
            scalars,
            lambda inner: st.one_of(st.lists(inner, max_size=3), st.dictionaries(st.text(max_size=5), inner, max_size=3)),
            max_leaves=8,
        )
        objects = st.dictionaries(st.text(max_size=5), values, min_size=1, max_size=4)
        prose = st.text(alphabet="абвгд еёж.!", max_size=20)

        @settings(max_examples=200, deadline=None)
        @given(objects, prose, prose)
        def run(obj, before, after):
            body = json.dumps(obj, ensure_ascii=False)
            fenced = local_repair(f"{before}\n```json\n{body}\n```\n{after}")
            assert fenced.ok and fenced.value == obj
            wrapped = local_repair(f"{before} {body} {after}")
            assert wrapped.ok and wrapped.value == obj

        run()

    def test_truncation_never_invents_scalars(self):
        pytest.importorskip("hypothesis")
        from hypothesis import given, settings
        from hypothesis import strategies as st

        scalars = st.one_of(st.none(), st.booleans(), st.integers(min_value=0, max_value=10**6), st.text(max_size=8))
        values = st.recursive(scalars, lambda inner: st.lists(inner, max_size=3), max_leaves=8)
        objects = st.dictionaries(st.text(min_size=1, max_size=5), values, min_size=1, max_size=4)

        def scalars_of(x, acc):
            if isinstance(x, dict):
                for k, v in x.items():
                    acc.add(("s", k))
                    scalars_of(v, acc)
            elif isinstance(x, list):
                for v in x:
                    scalars_of(v, acc)
            else:
                acc.add((type(x).__name__, x))
            return acc

        @settings(max_examples=300, deadline=None)
        @given(objects, st.data())
        def run(obj, data):
            body = json.dumps(obj, ensure_ascii=False)
            cut = data.draw(st.integers(min_value=1, max_value=len(body) - 1)) if len(body) > 1 else 1
            result = local_repair(body[:cut], validator=lambda v: True)
            if result.ok:
                # починка может потерять хвост, но не может придумать новые строки и числа
                assert scalars_of(result.value, set()) <= scalars_of(obj, set()) | {("NoneType", None)}

        run()


# ---------------------------------------------------------------- потоковый разбор (часть 2)

def feed_all(chunks):
    stream = PartialJsonStream()
    events = []
    for chunk in chunks:
        events.extend(stream.feed(chunk))
    return stream, events


@pytest.mark.unit
class TestPartialJsonStream:
    BODY = '{"rationale": "Счёт, шапка", "doc_type": "invoice", "amount_net": 100000.5, "items": [1, {"a": "}"}], "ok": true, "n": null}'

    def test_fields_arrive_incrementally(self):
        stream = PartialJsonStream()
        first = stream.feed('{"rationale": "Счёт", "doc_ty')
        assert [(e.key, e.value) for e in first] == [("rationale", "Счёт")]
        second = stream.feed('pe": "invoice", "amount_net": 1')
        assert [(e.key, e.value) for e in second] == [("doc_type", "invoice")]
        assert stream.fields == {"rationale": "Счёт", "doc_type": "invoice"}
        assert not stream.done

    def test_number_completes_only_on_delimiter(self):
        stream = PartialJsonStream()
        assert stream.feed('{"a": 10') == []
        assert stream.feed("00") == []
        events = stream.feed(', "b": 2}')
        assert [(e.key, e.value) for e in events] == [("a", 1000), ("b", 2)]
        assert stream.done and stream.error is None

    @pytest.mark.parametrize("size", [1, 2, 3, 7, 1000])
    def test_any_chunking_gives_same_result(self, size):
        chunks = [self.BODY[i : i + size] for i in range(0, len(self.BODY), size)]
        stream, events = feed_all(chunks)
        assert stream.finish() is None
        assert stream.done
        assert stream.fields == json.loads(self.BODY)
        assert [e.key for e in events] == list(json.loads(self.BODY))
        assert [e.index for e in events] == list(range(len(events)))

    def test_escapes_across_chunk_boundary(self):
        stream, _ = feed_all(['{"a": "x\\', '"y", "b": 1}'])
        assert stream.fields == {"a": 'x"y', "b": 1}

    @pytest.mark.parametrize(
        "text, kind",
        [
            ('```json\n{"a": 1}', ParseErrorKind.MARKDOWN_FENCE),
            ('Вот JSON: {"a": 1}', ParseErrorKind.SURROUNDING_TEXT),
            ("[1, 2]", ParseErrorKind.SYNTAX),
            ('{"a": 1,}', ParseErrorKind.SYNTAX),
            ("{'a': 1}", ParseErrorKind.SYNTAX),
            ('{"a": }', ParseErrorKind.SYNTAX),
            ('{"a": True}', ParseErrorKind.SYNTAX),
            ('{"a": "x" "b": 1}', ParseErrorKind.SYNTAX),
        ],
    )
    def test_early_error_detection(self, text, kind):
        stream, _ = feed_all([text])
        assert stream.error is not None
        assert stream.error.kind is kind

    def test_error_position_is_absolute(self):
        stream, _ = feed_all(['{"a": 1, ', '"b": 2,', "}"])
        assert stream.error is not None
        assert stream.error.position == len('{"a": 1, "b": 2,}') - 1

    def test_fields_before_error_survive_and_feed_stops(self):
        stream, events = feed_all(['{"a": 1, "b": 2, c', ': 3}', ', "d": 4'])
        assert [e.key for e in events] == ["a", "b"]
        assert stream.error is not None and stream.error.kind is ParseErrorKind.SYNTAX
        assert stream.feed('"x": 1}') == []

    def test_text_after_root_object(self):
        stream, events = feed_all(['{"a": 1}', "\n", "Надеюсь, помогло"])
        assert [e.key for e in events] == ["a"]
        assert stream.error is not None and stream.error.kind is ParseErrorKind.SURROUNDING_TEXT
        assert stream.fields == {"a": 1}

    def test_finish_reports_truncation(self):
        stream, _ = feed_all(['{"a": 1, "b": "обор'])
        error = stream.finish()
        assert error is not None and error.kind is ParseErrorKind.TRUNCATED
        assert stream.fields == {"a": 1}
        assert not stream.done

    def test_empty_object(self):
        stream, events = feed_all(["{ }"])
        assert events == [] and stream.done and stream.fields == {}

    def test_error_message_has_no_payload(self):
        stream, _ = feed_all(['{"inn": "7707083893", \'x\': 1}'])
        assert stream.error is not None
        assert "7707083893" not in stream.error.message


@pytest.mark.unit
class TestConsumeStream:
    def test_aborts_source_on_first_error(self):
        pulled = []

        def source():
            for chunk in ['{"a": 1, ', "'b': 2, ", '"c": 3, ', '"d": 4}']:
                pulled.append(chunk)
                yield chunk

        seen = []
        outcome = consume_stream(source(), on_field=seen.append)
        assert outcome.error is not None and outcome.error.kind is ParseErrorKind.SYNTAX
        assert not outcome.done
        assert outcome.fields == {"a": 1}
        assert [e.key for e in seen] == ["a"]
        assert outcome.chunks_consumed == 2
        assert len(pulled) == 2  # остальные чанки не запрашивались: генерацию можно оборвать

    def test_full_stream(self):
        outcome = consume_stream(['{"a": 1,', ' "b": [1, 2]}'])
        assert outcome.done and outcome.error is None
        assert outcome.fields == {"a": 1, "b": [1, 2]}
        assert outcome.chunks_consumed == 2

    def test_truncated_stream(self):
        outcome = consume_stream(['{"a": 1,', ' "b": "обор'])
        assert not outcome.done
        assert outcome.error is not None and outcome.error.kind is ParseErrorKind.TRUNCATED
        assert outcome.fields == {"a": 1}
