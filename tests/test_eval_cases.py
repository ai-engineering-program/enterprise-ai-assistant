from __future__ import annotations

import dataclasses
import json

import pytest

from app.evaluation.cases import (
    SCHEMA_VERSION,
    CaseResult,
    Criterion,
    EvalCase,
    EvalRun,
    MetricScore,
    RunSummary,
    SystemVersion,
    from_golden_record,
)
from app.evaluation.ragas_eval import GoldenRecord


def make_case(**overrides) -> EvalCase:
    base = dict(
        case_id="refund-001",
        input="Как вернуть товар, купленный 20 дней назад?",
        reference_answer="Возврат возможен в течение 30 дней.",
        reference_contexts=("Регламент возвратов v3: срок 30 дней.",),
        criteria=(Criterion("cites_source", "ссылка на регламент"), Criterion("polite", required=False)),
        tags=("refund", "regression"),
        slices={"intent": "refund", "risk": "high"},
        metadata={"source": "incident-2024-17"},
    )
    base.update(overrides)
    return EvalCase(**base)


def make_run(results=None, run_id="run-1") -> EvalRun:
    if results is None:
        results = (
            CaseResult("a", output="ok", scores=(MetricScore("faithfulness", 0.9, True), MetricScore("len", 120.0)),
                       latency_s=1.5, cost_rub=0.4, input_tokens=100, output_tokens=20),
            CaseResult("b", output="bad", scores=(MetricScore("faithfulness", 0.5, False),),
                       cost_rub=0.6, input_tokens=200, output_tokens=30),
            CaseResult("c", error="TimeoutError: provider"),
        )
    system = SystemVersion("prompt-v7", "gpt-x", "idx-2024-05", {"temperature": 0.0, "top_k": 5})
    return EvalRun(run_id, system, "golden-v3", tuple(results), created_at="2024-06-01T10:00:00+00:00")


@pytest.mark.unit
class TestEvalCase:
    def test_valid_case_fields(self):
        case = make_case()
        assert case.case_id == "refund-001"
        assert case.tags == ("refund", "regression")
        assert case.slices["intent"] == "refund"
        assert case.criteria[0].required is True and case.criteria[1].required is False

    @pytest.mark.parametrize("field_name", ["case_id", "input"])
    @pytest.mark.parametrize("value", ["", "   "])
    def test_blank_required_text_rejected(self, field_name, value):
        with pytest.raises(ValueError):
            make_case(**{field_name: value})

    def test_string_instead_of_sequence_rejected(self):
        with pytest.raises(TypeError):
            make_case(tags="refund")
        with pytest.raises(TypeError):
            make_case(reference_contexts="один контекст")

    def test_lists_become_tuples_and_tags_deduplicated(self):
        case = make_case(tags=["a", "b", "a", "c", "b"], reference_contexts=["x", "y"])
        assert case.tags == ("a", "b", "c")
        assert case.reference_contexts == ("x", "y")

    def test_empty_tag_rejected(self):
        with pytest.raises(ValueError):
            make_case(tags=("ok", ""))

    def test_duplicate_criteria_names_rejected(self):
        with pytest.raises(ValueError):
            make_case(criteria=(Criterion("a"), Criterion("a")))

    def test_bad_slices_rejected(self):
        with pytest.raises(ValueError):
            make_case(slices={"intent": ""})
        with pytest.raises(ValueError):
            make_case(slices={"": "refund"})

    def test_case_is_frozen(self):
        case = make_case()
        with pytest.raises(dataclasses.FrozenInstanceError):
            case.input = "другое"  # type: ignore[misc]

    def test_external_mutation_does_not_leak_in(self):
        slices = {"intent": "refund"}
        meta = {"k": 1}
        case = make_case(slices=slices, metadata=meta)
        slices["intent"] = "other"
        meta["k"] = 2
        assert case.slices["intent"] == "refund"
        assert case.metadata["k"] == 1

    def test_mappings_are_read_only(self):
        case = make_case()
        with pytest.raises(TypeError):
            case.slices["risk"] = "low"  # type: ignore[index]
        with pytest.raises(TypeError):
            case.metadata["x"] = 1  # type: ignore[index]

    def test_input_hash_stable_and_sensitive(self):
        a = make_case()
        b = make_case(case_id="other", reference_answer="другой эталон")
        c = make_case(input="Как вернуть товар, купленный 21 день назад?")
        assert len(a.input_hash()) == 16
        assert a.input_hash() == b.input_hash()
        assert a.input_hash() != c.input_hash()
        int(a.input_hash(), 16)  # hex

    def test_to_dict_is_plain_json(self):
        data = make_case().to_dict()
        assert data["tags"] == ["refund", "regression"]
        assert data["reference_contexts"] == ["Регламент возвратов v3: срок 30 дней."]
        assert data["criteria"][1] == {"name": "polite", "description": "", "required": False}
        assert type(data["slices"]) is dict and type(data["metadata"]) is dict
        json.dumps(data, ensure_ascii=False)  # не падает

    def test_roundtrip_through_json(self):
        case = make_case()
        restored = EvalCase.from_dict(json.loads(json.dumps(case.to_dict(), ensure_ascii=False)))
        assert restored == case

    def test_from_dict_defaults_and_unknown_keys(self):
        case = EvalCase.from_dict({"case_id": "x", "input": "вопрос", "future_field": 1})
        assert case.reference_answer == "" and case.tags == () and dict(case.slices) == {}

    def test_from_dict_requires_id_and_input(self):
        with pytest.raises(KeyError):
            EvalCase.from_dict({"input": "вопрос"})
        with pytest.raises(KeyError):
            EvalCase.from_dict({"case_id": "x"})


@pytest.mark.unit
class TestMetricScoreAndResult:
    def test_score_validation(self):
        with pytest.raises(ValueError):
            MetricScore("", 0.5)
        with pytest.raises(ValueError):
            MetricScore("m", float("nan"))
        with pytest.raises(ValueError):
            MetricScore("m", float("inf"))

    def test_score_value_coerced_to_float_and_roundtrip(self):
        score = MetricScore("m", 1, True, "ok")
        assert isinstance(score.value, float)
        assert MetricScore.from_dict(json.loads(json.dumps(score.to_dict()))) == score
        assert MetricScore.from_dict({"name": "m", "value": 0.2}).passed is None

    def test_result_validation(self):
        with pytest.raises(ValueError):
            CaseResult("")
        with pytest.raises(ValueError):
            CaseResult("a", cost_rub=-0.01)
        with pytest.raises(ValueError):
            CaseResult("a", input_tokens=-1)
        with pytest.raises(ValueError):
            CaseResult("a", latency_s=-1.0)

    def test_duplicate_metric_names_rejected(self):
        with pytest.raises(ValueError):
            CaseResult("a", scores=(MetricScore("m", 0.1), MetricScore("m", 0.2)))

    def test_passed_logic(self):
        assert CaseResult("a", scores=(MetricScore("m", 0.9, True), MetricScore("i", 3.0, None))).passed is True
        assert CaseResult("a", scores=(MetricScore("m", 0.9, True), MetricScore("n", 0.1, False))).passed is False
        assert CaseResult("a", output="ответ", error="Boom: x").passed is False
        assert CaseResult("a").passed is True

    def test_score_lookup(self):
        result = CaseResult("a", scores=[MetricScore("m", 0.7)])
        assert isinstance(result.scores, tuple)
        assert result.score("m") == pytest.approx(0.7)
        assert result.score("absent") is None

    def test_result_roundtrip(self):
        result = CaseResult("a", "ответ", [MetricScore("m", 0.7, True, "r")], "", 1.25, 0.5, 10, 5, {"k": "v"})
        restored = CaseResult.from_dict(json.loads(json.dumps(result.to_dict(), ensure_ascii=False)))
        assert restored == result
        with pytest.raises(dataclasses.FrozenInstanceError):
            result.output = "x"  # type: ignore[misc]


@pytest.mark.unit
class TestSystemVersion:
    def test_validation(self):
        with pytest.raises(ValueError):
            SystemVersion("", "gpt-x")
        with pytest.raises(ValueError):
            SystemVersion("p1", " ")

    def test_fingerprint_ignores_config_order(self):
        a = SystemVersion("p1", "m", "i1", {"temperature": 0.0, "top_k": 5})
        b = SystemVersion("p1", "m", "i1", {"top_k": 5, "temperature": 0.0})
        assert a.fingerprint() == b.fingerprint()
        assert len(a.fingerprint()) == 12

    @pytest.mark.parametrize(
        "other",
        [
            SystemVersion("p2", "m", "i1", {"temperature": 0.0}),
            SystemVersion("p1", "m2", "i1", {"temperature": 0.0}),
            SystemVersion("p1", "m", "i2", {"temperature": 0.0}),
            SystemVersion("p1", "m", "i1", {"temperature": 0.7}),
        ],
    )
    def test_fingerprint_changes_with_any_component(self, other):
        base = SystemVersion("p1", "m", "i1", {"temperature": 0.0})
        assert base.fingerprint() != other.fingerprint()

    def test_roundtrip_and_read_only_config(self):
        version = SystemVersion("p1", "m", "i1", {"temperature": 0.0})
        assert SystemVersion.from_dict(json.loads(json.dumps(version.to_dict()))) == version
        with pytest.raises(TypeError):
            version.config["x"] = 1  # type: ignore[index]


@pytest.mark.unit
class TestEvalRun:
    def test_run_validation(self):
        system = SystemVersion("p", "m")
        with pytest.raises(ValueError):
            EvalRun("", system, "ds")
        with pytest.raises(ValueError):
            EvalRun("r", system, "")
        with pytest.raises(ValueError):
            EvalRun("r", system, "ds", (CaseResult("a"), CaseResult("a")))

    def test_results_become_tuple(self):
        run = EvalRun("r", SystemVersion("p", "m"), "ds", [CaseResult("a")])
        assert isinstance(run.results, tuple)

    def test_summary_numbers(self):
        summary = make_run().summary()
        assert isinstance(summary, RunSummary)
        assert summary.num_cases == 3
        assert summary.num_errors == 1
        assert summary.pass_rate == pytest.approx(1 / 3)
        assert summary.metric_means["faithfulness"] == pytest.approx(0.7)   # (0.9 + 0.5) / 2: у «c» метрики нет
        assert summary.metric_means["len"] == pytest.approx(120.0)
        assert list(summary.metric_means) == ["faithfulness", "len"]
        assert summary.total_cost_rub == pytest.approx(1.0)
        assert summary.total_tokens == 350

    def test_empty_run_summary(self):
        summary = EvalRun("r", SystemVersion("p", "m"), "ds").summary()
        assert summary.num_cases == 0 and summary.pass_rate == 0.0
        assert summary.metric_means == {} and summary.total_tokens == 0

    def test_summary_to_dict(self):
        data = make_run().summary().to_dict()
        assert type(data["metric_means"]) is dict
        json.dumps(data)

    def test_to_dict_has_schema_version(self):
        data = make_run().to_dict()
        assert data["schema_version"] == SCHEMA_VERSION
        assert data["system"]["prompt_version"] == "prompt-v7"
        assert [r["case_id"] for r in data["results"]] == ["a", "b", "c"]

    def test_json_roundtrip(self):
        run = make_run()
        restored = EvalRun.from_json(run.to_json())
        assert restored == run
        assert restored.summary() == run.summary()
        assert restored.system.fingerprint() == run.system.fingerprint()

    def test_to_json_keeps_russian_text(self):
        run = make_run([CaseResult("a", output="Возврат возможен")])
        assert "Возврат возможен" in run.to_json()

    def test_unknown_schema_version_rejected(self):
        data = make_run().to_dict()
        data["schema_version"] = SCHEMA_VERSION + 1
        with pytest.raises(ValueError):
            EvalRun.from_dict(data)
        del data["schema_version"]
        with pytest.raises(ValueError):
            EvalRun.from_dict(data)


@pytest.mark.unit
class TestFromGoldenRecord:
    def make_record(self, **meta) -> GoldenRecord:
        return GoldenRecord(
            question="Какой срок возврата?",
            reference_answer="30 дней",
            reference_contexts=["Регламент v3", "Регламент v2"],
            metadata=dict(meta),
        )

    def test_basic_conversion(self):
        case = from_golden_record(self.make_record())
        assert case.input == "Какой срок возврата?"
        assert case.reference_answer == "30 дней"
        assert case.reference_contexts == ("Регламент v3", "Регламент v2")
        assert case.metadata["source"] == "golden_record"

    def test_default_id_is_stable_and_prefixed(self):
        a = from_golden_record(self.make_record())
        b = from_golden_record(self.make_record(topic="refund"))
        assert a.case_id.startswith("golden-") and len(a.case_id) == len("golden-") + 12
        assert a.case_id == b.case_id

    def test_explicit_id_and_criteria(self):
        case = from_golden_record(self.make_record(), case_id="gs-1", criteria=[Criterion("cites_source")])
        assert case.case_id == "gs-1"
        assert case.criteria == (Criterion("cites_source"),)

    def test_tags_and_slices_extracted_from_metadata(self):
        case = from_golden_record(self.make_record(tags=["refund"], slices={"intent": "refund"}, topic="returns"))
        assert case.tags == ("refund",)
        assert case.slices["intent"] == "refund"
        assert "tags" not in case.metadata and "slices" not in case.metadata
        assert case.metadata["topic"] == "returns"

    def test_existing_source_not_overwritten(self):
        assert from_golden_record(self.make_record(source="faq")).metadata["source"] == "faq"

    def test_record_not_mutated(self):
        record = self.make_record(tags=["refund"], topic="returns")
        from_golden_record(record)
        assert record.metadata == {"tags": ["refund"], "topic": "returns"}
        assert record.reference_contexts == ["Регламент v3", "Регламент v2"]

    def test_converted_case_survives_roundtrip(self):
        case = from_golden_record(self.make_record(tags=["x"]))
        assert EvalCase.from_dict(case.to_dict()) == case
