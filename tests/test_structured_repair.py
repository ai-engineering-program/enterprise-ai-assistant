from __future__ import annotations

import copy
import json
from typing import Any

import pytest

from app.structured.contract import GenerationRequest, LLMResponse, OutputContract
from app.structured.failures import (
    LEVEL_SCHEMA,
    LEVEL_SEMANTIC,
    MISSING_FIELD,
    RULE_VIOLATION,
    UNEXPECTED_FIELD,
    WRONG_TYPE,
)
from app.structured.repair import (
    PatchError,
    RepairMode,
    apply_patch,
    build_repair_prompt,
    get_by_pointer,
    merge_corrections,
    ops_outside_scope,
    parse_object,
    parse_patch,
    path_to_pointer,
    pointer_to_path,
    repair_loop,
    summarize_repairs,
)
from app.structured.schemas import DocumentExtraction
from app.structured.validation import FieldError

# --------------------------------------------------------------------------
# Фикстуры: мини-документ, свой валидатор и fake-клиент (без сети и без TODO других уроков)
# --------------------------------------------------------------------------

ALLOWED_KEYS = {"number", "counterparty_inn", "amount_net", "vat_amount", "amount_gross", "status"}

GOOD = {
    "number": "СЧ-1042",
    "counterparty_inn": "7707083893",
    "amount_net": 1000.0,
    "vat_amount": 200.0,
    "amount_gross": 1200.0,
    "status": "paid",
}


def err(path: str, failure_type: str = RULE_VIOLATION, message: str = "плохое значение",
        error_type: str = "", level: str = LEVEL_SEMANTIC) -> FieldError:
    return FieldError(path=path, failure_type=failure_type, message=message, error_type=error_type, level=level)


def validate(doc: Any) -> list[FieldError]:
    """Мини-валидатор: тип суммы, длина ИНН, net + vat == gross, лишние поля, обязательные поля."""
    out: list[FieldError] = []
    for key in sorted(set(doc) - ALLOWED_KEYS):
        out.append(err(f"$.{key}", UNEXPECTED_FIELD, "Extra inputs are not permitted", "extra_forbidden", LEVEL_SCHEMA))
    for key in sorted(ALLOWED_KEYS - set(doc)):
        out.append(err(f"$.{key}", MISSING_FIELD, "Field required", "missing", LEVEL_SCHEMA))
    for key in ("amount_net", "vat_amount", "amount_gross"):
        if key in doc and doc[key] is not None and not isinstance(doc[key], (int, float)):
            out.append(err(f"$.{key}", WRONG_TYPE, "Input should be a valid number", "float_parsing", LEVEL_SCHEMA))
    inn = doc.get("counterparty_inn")
    if isinstance(inn, str) and len(inn) not in (10, 12):
        out.append(err("$.counterparty_inn", message="ИНН должен содержать 10 или 12 цифр", error_type="inn_format"))
    nums = [doc.get(k) for k in ("amount_net", "vat_amount", "amount_gross")]
    if all(isinstance(n, (int, float)) for n in nums) and abs(nums[0] + nums[1] - nums[2]) > 0.01:
        out.append(err("$.amount_gross", message="net + vat != gross", error_type="amount_mismatch"))
    return out


class ScriptedClient:
    """Отдаёт заранее заданные ответы по очереди и запоминает запросы."""

    def __init__(self, *replies: str | Exception) -> None:
        self._replies = list(replies)
        self.requests: list[GenerationRequest] = []

    def complete(self, request: GenerationRequest) -> LLMResponse:
        self.requests.append(request)
        reply = self._replies.pop(0) if self._replies else "[]"
        if isinstance(reply, Exception):
            raise reply
        return LLMResponse(text=reply, input_tokens=100, output_tokens=20, model="fake")


@pytest.fixture
def contract() -> OutputContract:
    return OutputContract(name="invoice_extraction", version="1.0", schema=DocumentExtraction)


def broken(**over: Any) -> dict[str, Any]:
    return {**GOOD, **over}


def patch(*ops: dict[str, Any]) -> str:
    return json.dumps(list(ops), ensure_ascii=False)


# --------------------------------------------------------------------------
# JSON Pointer
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestPointers:
    @pytest.mark.parametrize(
        "path, pointer",
        [
            ("$", ""),
            ("$.amount_net", "/amount_net"),
            ("$.vendor.inn", "/vendor/inn"),
            ("$.items[0].name", "/items/0/name"),
            ("$.items[12]", "/items/12"),
        ],
    )
    def test_roundtrip(self, path, pointer):
        assert path_to_pointer(path) == pointer
        assert pointer_to_path(pointer) == path

    def test_escaping(self):
        assert path_to_pointer("$.a/b") == "/a~1b"
        assert get_by_pointer({"a/b": 1}, "/a~1b") == 1

    def test_bad_path(self):
        with pytest.raises(ValueError):
            path_to_pointer("amount_net")

    def test_get_by_pointer(self):
        doc = {"items": [{"name": "x"}]}
        assert get_by_pointer(doc, "/items/0/name") == "x"
        assert get_by_pointer(doc, "/items/5/name", "no") == "no"
        assert get_by_pointer(doc, "", None) == doc


# --------------------------------------------------------------------------
# JSON Patch (минимальное подмножество RFC 6902)
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestApplyPatch:
    def test_replace_add_remove(self):
        doc = {"a": 1, "b": {"c": 2}, "drop": True}
        out = apply_patch(doc, [
            {"op": "replace", "path": "/a", "value": 10},
            {"op": "add", "path": "/b/d", "value": 3},
            {"op": "remove", "path": "/drop"},
        ])
        assert out == {"a": 10, "b": {"c": 2, "d": 3}}

    def test_input_is_not_mutated(self):
        doc = {"a": [1, 2]}
        snapshot = copy.deepcopy(doc)
        apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 3}])
        assert doc == snapshot

    def test_array_operations(self):
        doc = {"items": ["x", "y"]}
        out = apply_patch(doc, [
            {"op": "add", "path": "/items/1", "value": "m"},
            {"op": "add", "path": "/items/-", "value": "z"},
            {"op": "replace", "path": "/items/0", "value": "X"},
            {"op": "remove", "path": "/items/3"},
        ])
        assert out == {"items": ["X", "m", "y"]}

    def test_add_replaces_existing_key(self):
        assert apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]) == {"a": 2}

    def test_value_is_copied(self):
        value = {"k": 1}
        out = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        out["v"]["k"] = 99
        assert value == {"k": 1}

    @pytest.mark.parametrize(
        "op",
        [
            {"op": "replace", "path": "/missing", "value": 1},   # replace несуществующего поля
            {"op": "remove", "path": "/missing"},
            {"op": "add", "path": "/no/parent", "value": 1},
            {"op": "move", "from": "/a", "path": "/b"},           # вне подмножества
            {"op": "test", "path": "/a", "value": 1},
            {"op": "replace", "path": "/a"},                      # нет value
            {"op": "replace", "path": "", "value": {}},           # замена корня
            {"op": "replace", "value": 1},                        # нет path
            {"op": "replace", "path": "a", "value": 1},           # не JSON Pointer
            "not-an-object",
        ],
    )
    def test_invalid_ops_raise(self, op):
        with pytest.raises(PatchError):
            apply_patch({"a": 1}, [op])

    def test_array_index_errors(self):
        with pytest.raises(PatchError):
            apply_patch({"items": [1]}, [{"op": "replace", "path": "/items/5", "value": 1}])
        with pytest.raises(PatchError):
            apply_patch({"items": [1]}, [{"op": "add", "path": "/items/x", "value": 1}])

    def test_patch_is_atomic(self):
        doc = {"a": 1}
        with pytest.raises(PatchError):
            apply_patch(doc, [
                {"op": "replace", "path": "/a", "value": 2},
                {"op": "remove", "path": "/missing"},
            ])
        assert doc == {"a": 1}


@pytest.mark.unit
class TestParsing:
    def test_parse_patch_plain_and_fenced(self):
        raw = '[{"op": "replace", "path": "/a", "value": 1}]'
        assert parse_patch(raw) == [{"op": "replace", "path": "/a", "value": 1}]
        assert parse_patch("```json\n" + raw + "\n```") == parse_patch(raw)

    def test_parse_patch_empty_list_ok(self):
        assert parse_patch("[]") == []

    @pytest.mark.parametrize("raw", ["", "не json", '{"op": "replace"}', "[1, 2]"])
    def test_parse_patch_rejects(self, raw):
        with pytest.raises(PatchError):
            parse_patch(raw)

    def test_parse_object(self):
        assert parse_object('```\n{"a": 1}\n```') == {"a": 1}
        with pytest.raises(PatchError):
            parse_object("[1]")
        with pytest.raises(PatchError):
            parse_object("текст")


# --------------------------------------------------------------------------
# Защита от выхода за список ошибок и слияние
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestScopeAndMerge:
    def test_ops_inside_scope(self):
        ops = [{"op": "replace", "path": "/amount_gross", "value": 1}]
        assert ops_outside_scope(ops, ["$.amount_gross"]) == []

    def test_ops_outside_scope_reported(self):
        ops = [
            {"op": "replace", "path": "/amount_gross", "value": 1},
            {"op": "replace", "path": "/number", "value": "X"},
        ]
        assert ops_outside_scope(ops, ["$.amount_gross"]) == ["/number"]

    def test_descendants_are_allowed_but_not_siblings(self):
        ops_ok = [{"op": "replace", "path": "/items/0/name", "value": "x"}]
        ops_bad = [{"op": "replace", "path": "/items_extra", "value": "x"}]
        assert ops_outside_scope(ops_ok, ["$.items[0]"]) == []
        assert ops_outside_scope(ops_bad, ["$.items"]) == ["/items_extra"]

    def test_root_error_allows_nothing(self):
        assert ops_outside_scope([{"op": "add", "path": "/a", "value": 1}], ["$"]) == ["/a"]

    def test_merge_takes_only_error_paths(self):
        original = broken(amount_gross=999.0)
        fixed = broken(amount_gross=1200.0, number="ПОДМЕНА")
        merged, ignored = merge_corrections(original, fixed, ["$.amount_gross"])
        assert merged["amount_gross"] == 1200.0
        assert merged["number"] == GOOD["number"]
        assert ignored == ["$.number"]

    def test_merge_keeps_original_untouched(self):
        original = broken(amount_gross=999.0)
        snapshot = copy.deepcopy(original)
        merge_corrections(original, broken(), ["$.amount_gross"])
        assert original == snapshot

    def test_merge_removes_extra_field_dropped_by_model(self):
        original = {**GOOD, "comment": "лишнее"}
        merged, ignored = merge_corrections(original, dict(GOOD), ["$.comment"])
        assert "comment" not in merged
        assert ignored == []

    def test_merge_adds_missing_field(self):
        original = {k: v for k, v in GOOD.items() if k != "status"}
        merged, _ = merge_corrections(original, dict(GOOD), ["$.status"])
        assert merged == GOOD

    def test_merge_nested_path(self):
        original = {"vendor": {"inn": "123", "name": "ООО"}, "n": 1}
        fixed = {"vendor": {"inn": "7707083893", "name": "ДРУГОЕ"}, "n": 1}
        merged, ignored = merge_corrections(original, fixed, ["$.vendor.inn"])
        assert merged == {"vendor": {"inn": "7707083893", "name": "ООО"}, "n": 1}
        assert ignored == ["$.vendor.name"]


# --------------------------------------------------------------------------
# Repair-промпт
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestPrompt:
    ERRORS = [err("$.amount_gross", message="net + vat != gross", error_type="amount_mismatch")]

    def test_patch_prompt_has_only_problem_fragment(self):
        doc = broken(amount_gross=999.0, number="СЕКРЕТНЫЙ-НОМЕР-777")
        prompt = build_repair_prompt(doc, self.ERRORS, mode=RepairMode.PATCH)
        assert "/amount_gross" in prompt
        assert "999.0" in prompt
        assert "net + vat != gross" in prompt
        assert "amount_mismatch" in prompt
        assert "СЕКРЕТНЫЙ-НОМЕР-777" not in prompt
        assert "RFC 6902" in prompt

    def test_full_prompt_has_whole_original(self):
        doc = broken(amount_gross=999.0, number="СЕКРЕТНЫЙ-НОМЕР-777")
        prompt = build_repair_prompt(doc, self.ERRORS, mode=RepairMode.FULL)
        assert "СЕКРЕТНЫЙ-НОМЕР-777" in prompt
        assert "/amount_gross" in prompt
        assert "RFC 6902" not in prompt

    def test_missing_field_marked_in_fragment(self):
        doc = {k: v for k, v in GOOD.items() if k != "status"}
        prompt = build_repair_prompt(
            doc, [err("$.status", MISSING_FIELD, "Field required", "missing", LEVEL_SCHEMA)], mode=RepairMode.PATCH
        )
        assert "<отсутствует>" in prompt

    def test_source_text_and_note_are_included(self):
        prompt = build_repair_prompt(
            dict(GOOD), self.ERRORS, mode=RepairMode.PATCH,
            source_text="Счёт на оплату № СЧ-1042", note="патч трогает поля вне списка ошибок",
        )
        assert "Счёт на оплату № СЧ-1042" in prompt
        assert "вне списка ошибок" in prompt


# --------------------------------------------------------------------------
# Repair loop
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestRepairLoop:
    def test_valid_document_makes_no_calls(self, contract):
        client = ScriptedClient()
        result = repair_loop(contract, client, dict(GOOD), validate=validate)
        assert result.ok and result.iterations == () and client.requests == []
        assert result.total_calls == 1 and result.repair_calls == 0

    def test_patch_fixes_in_first_iteration(self, contract):
        doc = broken(amount_gross=999.0)
        client = ScriptedClient(patch({"op": "replace", "path": "/amount_gross", "value": 1200.0}))
        result = repair_loop(contract, client, doc, validate=validate, mode=RepairMode.PATCH)
        assert result.ok
        assert result.value == GOOD
        assert result.fixed_at == 1
        assert result.repair_calls == 1 and result.total_calls == 2
        it = result.iterations[0]
        assert [e.path for e in it.errors_before] == ["$.amount_gross"]
        assert it.errors_after == ()
        assert it.fixed_paths == ("$.amount_gross",) and it.new_paths == ()
        assert (it.input_tokens, it.output_tokens) == (100, 20)
        assert doc["amount_gross"] == 999.0  # вход не изменён

    def test_request_goes_through_contract_metadata(self, contract):
        client = ScriptedClient(patch({"op": "replace", "path": "/amount_gross", "value": 1200.0}))
        repair_loop(contract, client, broken(amount_gross=1.0), validate=validate, model="mid-domestic")
        req = client.requests[0]
        assert (req.contract_name, req.contract_version, req.model) == ("invoice_extraction", "1.0", "mid-domestic")
        assert req.attempt == 2
        assert "/amount_gross" in req.prompt

    def test_patch_outside_error_list_is_rejected(self, contract):
        doc = broken(amount_gross=999.0)
        bad = patch({"op": "replace", "path": "/number", "value": "ПОДМЕНА"},
                    {"op": "replace", "path": "/amount_gross", "value": 1200.0})
        good = patch({"op": "replace", "path": "/amount_gross", "value": 1200.0})
        client = ScriptedClient(bad, good)
        result = repair_loop(contract, client, doc, validate=validate)
        first, second = result.iterations
        assert first.accepted is False and first.rejected_reason == "out_of_scope"
        assert first.errors_after == first.errors_before
        assert second.accepted and second.errors_after == ()
        assert result.ok and result.value["number"] == GOOD["number"]
        assert "вне списка ошибок" in client.requests[1].prompt  # причина отказа возвращается модели

    def test_garbage_reply_is_rejected_document_unchanged(self, contract):
        doc = broken(amount_gross=999.0)
        client = ScriptedClient("Конечно! Вот исправление: 1200", "не json")
        result = repair_loop(contract, client, doc, validate=validate, max_iterations=2)
        assert not result.ok
        assert result.value == doc
        assert [i.rejected_reason for i in result.iterations] == ["bad_json", "bad_json"]
        assert result.stop_reason == "max_iterations"

    def test_max_iterations_limits_calls(self, contract):
        useless = patch({"op": "replace", "path": "/amount_gross", "value": 5.0})
        client = ScriptedClient(useless, useless, useless, useless)
        result = repair_loop(contract, client, broken(amount_gross=1.0), validate=validate, max_iterations=3)
        assert not result.ok
        assert len(client.requests) == 3
        assert result.repair_calls == 3 and result.total_calls == 4
        assert result.errors and result.errors[0].path == "$.amount_gross"

    def test_zero_iterations_makes_no_calls(self, contract):
        client = ScriptedClient()
        result = repair_loop(contract, client, broken(amount_gross=1.0), validate=validate, max_iterations=0)
        assert not result.ok and client.requests == []

    def test_explicit_errors_are_used_without_validating_first(self, contract):
        calls: list[Any] = []

        def counting(doc):
            calls.append(1)
            return validate(doc)

        client = ScriptedClient(patch({"op": "replace", "path": "/amount_gross", "value": 1200.0}))
        errors = validate(broken(amount_gross=999.0))
        repair_loop(contract, client, broken(amount_gross=999.0), errors, validate=counting)
        assert len(calls) == 1  # только проверка результата патча

    def test_patch_fixing_one_field_and_breaking_another_is_visible(self, contract):
        doc = broken(vat_amount="двадцать", amount_gross=999.0)
        fix = patch({"op": "replace", "path": "/vat_amount", "value": 100.0})
        result = repair_loop(contract, ScriptedClient(fix), doc, validate=validate, max_iterations=1)
        it = result.iterations[0]
        assert "$.vat_amount" in it.fixed_paths
        assert "$.amount_gross" in [e.path for e in it.errors_after]

    def test_two_errors_fixed_by_one_patch(self, contract):
        doc = broken(counterparty_inn="123", status=None)
        doc.pop("status")
        fix = patch({"op": "replace", "path": "/counterparty_inn", "value": "7707083893"},
                    {"op": "add", "path": "/status", "value": "paid"})
        result = repair_loop(contract, ScriptedClient(fix), doc, validate=validate)
        assert result.ok and result.value == GOOD and result.repair_calls == 1

    def test_remove_extra_field(self, contract):
        doc = {**GOOD, "comment": "лишнее"}
        client = ScriptedClient(patch({"op": "remove", "path": "/comment"}))
        result = repair_loop(contract, client, doc, validate=validate)
        assert result.ok and result.value == GOOD

    def test_full_mode_merges_without_losing_good_fields(self, contract):
        doc = broken(amount_gross=999.0)
        reply = json.dumps(broken(amount_gross=1200.0, number="ПОДМЕНА", status="draft"), ensure_ascii=False)
        result = repair_loop(contract, ScriptedClient(reply), doc, validate=validate, mode=RepairMode.FULL)
        assert result.ok and result.value == GOOD
        assert set(result.iterations[0].ignored_paths) == {"$.number", "$.status"}

    def test_full_mode_prompt_contains_original(self, contract):
        client = ScriptedClient(json.dumps(GOOD))
        repair_loop(contract, client, broken(amount_gross=999.0), validate=validate, mode=RepairMode.FULL)
        assert "СЧ-1042" in client.requests[0].prompt

    def test_client_exception_stops_loop(self, contract):
        client = ScriptedClient(TimeoutError("boom"))
        result = repair_loop(contract, client, broken(amount_gross=1.0), validate=validate, max_iterations=3)
        assert not result.ok
        assert result.stop_reason == "client_error"
        assert result.iterations[0].rejected_reason == "client_error"
        assert len(client.requests) == 1

    def test_root_error_is_not_repaired(self, contract):
        client = ScriptedClient()
        result = repair_loop(contract, client, {}, [err("$", "not_an_object", "Input should be an object")],
                             validate=validate)
        assert not result.ok and client.requests == [] and result.stop_reason == "root_error"

    def test_invalid_arguments(self, contract):
        with pytest.raises(ValueError):
            repair_loop(contract, ScriptedClient(), dict(GOOD), validate=validate, max_iterations=-1)
        with pytest.raises(TypeError):
            repair_loop(contract, ScriptedClient(), "не dict", validate=validate)  # type: ignore[arg-type]

    def test_history_feeds_statistics(self, contract):
        fix = patch({"op": "replace", "path": "/amount_gross", "value": 1200.0})
        useless = patch({"op": "replace", "path": "/amount_gross", "value": 5.0})
        r_valid = repair_loop(contract, ScriptedClient(), dict(GOOD), validate=validate)
        r_first = repair_loop(contract, ScriptedClient(fix), broken(amount_gross=1.0), validate=validate)
        r_second = repair_loop(contract, ScriptedClient(useless, fix), broken(amount_gross=1.0), validate=validate)
        r_failed = repair_loop(contract, ScriptedClient(useless, useless), broken(amount_gross=1.0), validate=validate)
        stats = summarize_repairs([r_valid, r_first, r_second, r_failed])
        assert (stats.total, stats.already_valid, stats.repaired, stats.failed) == (4, 1, 2, 1)
        assert stats.fixed_at_iteration == {1: 1, 2: 1}
        assert stats.first_iteration_rate == pytest.approx(1 / 3)
        assert stats.mean_total_calls == pytest.approx((1 + 2 + 3 + 3) / 4)
        assert stats.mean_repair_output_tokens == pytest.approx((20 + 40 + 40) / 3)

    def test_summarize_empty(self):
        stats = summarize_repairs([])
        assert stats.total == 0 and stats.mean_total_calls == 0.0 and stats.first_iteration_rate == 0.0


@pytest.mark.integration
class TestWithRealValidation:
    """Нужны выполненные задания 3.1 (validate_response) и 3.2 (SemanticValidator). Сетевых вызовов нет."""

    def test_make_validator_reports_schema_paths(self):
        from app.structured.repair import make_validator

        check = make_validator(DocumentExtraction)
        errors = check({"rationale": "x"})
        assert "$.doc_type" in {e.path for e in errors}

    def test_patch_fixes_schema_error_on_real_model(self, contract):
        from app.structured.repair import make_validator

        data = {
            "rationale": "счёт", "doc_type": "invoice", "number": "СЧ-1042", "doc_date": "2025-03-15",
            "counterparty_inn": "7707083893", "counterparty_name": "ООО Ромашка",
            "amount_net": "тысяча", "vat_amount": 200.0, "amount_gross": 1200.0,
            "currency": "RUB", "status": "paid",
        }
        client = ScriptedClient(patch({"op": "replace", "path": "/amount_net", "value": 1000.0}))
        result = repair_loop(contract, client, data, validate=make_validator(DocumentExtraction))
        assert result.ok and result.value["amount_net"] == 1000.0
