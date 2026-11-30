from __future__ import annotations

import copy

import pytest

from app.structured.registry import (
    BatchMigration,
    Change,
    ChangeKind,
    CompatReport,
    IncompatibleChangeError,
    MigrationError,
    SchemaRegistry,
    StoredResult,
    UnknownVersionError,
    VersionConflictError,
    add_field,
    bump_between,
    canonical_schema,
    compose,
    contract_fingerprint,
    diff_schemas,
    parse_version,
    rename_field,
    split_contract_id,
    validate_against_schema,
)
from app.structured.schemas import DocumentExtraction

NAME = "document_extraction"


# --------------------------------------------------------------------------
# Фикстуры: v1 — боевая схема, v2 — «обязательное поле + переименование» из истории урока
# --------------------------------------------------------------------------


def v1_schema() -> dict:
    return DocumentExtraction.model_json_schema()


def v2_schema() -> dict:
    schema = copy.deepcopy(v1_schema())
    props = {}
    for key, value in schema["properties"].items():
        props["counterparty_tax_id" if key == "counterparty_inn" else key] = value
    props["payment_terms_days"] = {
        "anyOf": [{"type": "integer"}, {"type": "null"}],
        "description": "Срок оплаты в днях; null, если не указан",
    }
    schema["properties"] = props
    schema["required"] = [
        "counterparty_tax_id" if r == "counterparty_inn" else r for r in schema["required"]
    ] + ["payment_terms_days"]
    return schema


def v1_data() -> dict:
    return {
        "rationale": "Счёт №15 от 01.03.2025, сумма 1200 руб. без НДС",
        "doc_type": "invoice",
        "number": "15",
        "doc_date": "2025-03-01",
        "counterparty_inn": "7707083893",
        "counterparty_name": "ООО Ромашка",
        "amount_net": 1000.0,
        "vat_amount": 200.0,
        "amount_gross": 1200.0,
        "currency": "RUB",
        "status": "draft",
    }


def migration_v1_to_v2():
    return compose(rename_field("counterparty_inn", "counterparty_tax_id"), add_field("payment_terms_days", None))


def obj(props: dict, required: list[str] | None = None, *, closed: bool = True) -> dict:
    schema: dict = {"type": "object", "properties": props, "required": required or []}
    if closed:
        schema["additionalProperties"] = False
    return schema


def kinds(report: CompatReport) -> dict[str, ChangeKind]:
    return {c.path: c.kind for c in report.changes}


def make_registry() -> SchemaRegistry:
    reg = SchemaRegistry()
    reg.register(NAME, "1.0", v1_schema(), prompt_version="p1")
    return reg


# --------------------------------------------------------------------------
# Версии
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestVersions:
    def test_parse_two_and_three_parts(self):
        assert tuple(parse_version("1.2")) == (1, 2, 0)
        assert tuple(parse_version("2.10.3")) == (2, 10, 3)

    @pytest.mark.parametrize("bad", ["", "v1", "1", "1.0-beta", "1.2.3.4", "a.b"])
    def test_parse_invalid(self, bad):
        with pytest.raises(ValueError):
            parse_version(bad)

    def test_numeric_comparison(self):
        assert parse_version("1.10") > parse_version("1.9")

    def test_bump_between(self):
        assert bump_between("1.0", "1.1") == "minor"
        assert bump_between("1.1", "2.0") == "major"
        assert bump_between("1.0", "1.0.1") == "patch"

    @pytest.mark.parametrize("old,new", [("1.1", "1.1"), ("2.0", "1.9")])
    def test_bump_requires_growth(self, old, new):
        with pytest.raises(ValueError):
            bump_between(old, new)

    def test_split_contract_id(self):
        assert split_contract_id("document_extraction@2.0") == ("document_extraction", "2.0")
        with pytest.raises(ValueError):
            split_contract_id("no_version")


# --------------------------------------------------------------------------
# CompatReport
# --------------------------------------------------------------------------


def change(kind: ChangeKind, backward: bool, forward: bool) -> Change:
    return Change("$.x", kind, "m", backward, forward)


@pytest.mark.unit
class TestCompatReport:
    def test_empty_report_is_full(self):
        report = CompatReport()
        assert report.backward and report.forward
        assert report.level == "full"
        assert report.required_bump == "none"

    def test_levels(self):
        assert CompatReport((change(ChangeKind.FIELD_ADDED_OPTIONAL, True, False),)).level == "backward"
        assert CompatReport((change(ChangeKind.BECAME_REQUIRED, False, True),)).level == "forward"
        assert CompatReport((change(ChangeKind.TYPE_CHANGED, False, False),)).level == "breaking"
        assert CompatReport((change(ChangeKind.DESCRIPTION_CHANGED, True, True),)).level == "full"

    def test_all_changes_must_be_compatible(self):
        report = CompatReport(
            (
                change(ChangeKind.FIELD_ADDED_OPTIONAL, True, False),
                change(ChangeKind.BECAME_REQUIRED, False, True),
            )
        )
        assert report.backward is False
        assert report.forward is False
        assert report.level == "breaking"

    def test_required_bump(self):
        desc = change(ChangeKind.DESCRIPTION_CHANGED, True, True)
        opt = change(ChangeKind.FIELD_ADDED_OPTIONAL, True, False)
        brk = change(ChangeKind.FIELD_ADDED_REQUIRED, False, False)
        assert CompatReport((desc,)).required_bump == "patch"
        assert CompatReport((desc, opt)).required_bump == "minor"
        assert CompatReport((opt, brk)).required_bump == "major"

    def test_blocking(self):
        opt = change(ChangeKind.FIELD_ADDED_OPTIONAL, True, False)
        req = change(ChangeKind.BECAME_REQUIRED, False, True)
        report = CompatReport((opt, req))
        assert report.blocking("backward") == (req,)
        assert report.blocking("forward") == (opt,)
        assert set(report.blocking("both")) == {opt, req}
        with pytest.raises(ValueError):
            report.blocking("sideways")


# --------------------------------------------------------------------------
# diff_schemas
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestDiffSchemas:
    def test_identical_schemas_no_changes(self):
        report = diff_schemas(v1_schema(), v1_schema())
        assert report.changes == ()
        assert report.level == "full"

    def test_story_rename_plus_required_field_is_breaking(self):
        report = diff_schemas(v1_schema(), v2_schema())
        found = kinds(report)
        assert found["$.counterparty_inn"] == ChangeKind.FIELD_REMOVED_REQUIRED
        assert found["$.counterparty_tax_id"] == ChangeKind.FIELD_ADDED_REQUIRED
        assert found["$.payment_terms_days"] == ChangeKind.FIELD_ADDED_REQUIRED
        assert report.level == "breaking"
        assert report.required_bump == "major"

    def test_optional_field_on_closed_schema_is_backward_only(self):
        old = obj({"a": {"type": "string"}}, ["a"])
        new = obj({"a": {"type": "string"}, "b": {"type": "string"}}, ["a"])
        report = diff_schemas(old, new)
        assert kinds(report) == {"$.b": ChangeKind.FIELD_ADDED_OPTIONAL}
        assert report.backward is True
        assert report.forward is False  # старые потребители с additionalProperties:false отвергнут "b"
        assert report.level == "backward"
        assert report.required_bump == "minor"

    def test_optional_field_on_open_schema_is_fully_compatible(self):
        old = obj({"a": {"type": "string"}}, ["a"], closed=False)
        new = obj({"a": {"type": "string"}, "b": {"type": "string"}}, ["a"], closed=False)
        assert diff_schemas(old, new).level == "full"

    def test_required_field_added_breaks_backward(self):
        old = obj({"a": {"type": "string"}}, ["a"], closed=False)
        new = obj({"a": {"type": "string"}, "b": {"type": "string"}}, ["a", "b"], closed=False)
        report = diff_schemas(old, new)
        assert kinds(report) == {"$.b": ChangeKind.FIELD_ADDED_REQUIRED}
        assert report.backward is False
        assert report.forward is True

    def test_removing_optional_field(self):
        old = obj({"a": {"type": "string"}, "b": {"type": "string"}}, ["a"], closed=False)
        new = obj({"a": {"type": "string"}}, ["a"], closed=False)
        report = diff_schemas(old, new)
        assert kinds(report) == {"$.b": ChangeKind.FIELD_REMOVED_OPTIONAL}
        assert report.level == "full"

    def test_removing_optional_field_from_closed_schema_breaks_stored_data(self):
        old = obj({"a": {"type": "string"}, "b": {"type": "string"}}, ["a"])
        new = obj({"a": {"type": "string"}}, ["a"])
        report = diff_schemas(old, new)
        assert report.backward is False  # сохранённые данные с "b" новая закрытая схема отвергнет
        assert report.forward is True

    def test_required_optional_transitions(self):
        old = obj({"a": {"type": "string"}}, ["a"])
        new = obj({"a": {"type": "string"}}, [])
        down = diff_schemas(old, new)
        assert kinds(down) == {"$.a": ChangeKind.BECAME_OPTIONAL}
        assert (down.backward, down.forward) == (True, False)
        up = diff_schemas(new, old)
        assert kinds(up) == {"$.a": ChangeKind.BECAME_REQUIRED}
        assert (up.backward, up.forward) == (False, True)

    def test_integer_to_number_is_widening(self):
        old = obj({"n": {"type": "integer"}}, ["n"])
        new = obj({"n": {"type": "number"}}, ["n"])
        report = diff_schemas(old, new)
        assert kinds(report) == {"$.n": ChangeKind.TYPE_WIDENED}
        assert (report.backward, report.forward) == (True, False)
        back = diff_schemas(new, old)
        assert kinds(back) == {"$.n": ChangeKind.TYPE_NARROWED}
        assert (back.backward, back.forward) == (False, True)

    def test_incompatible_type_change(self):
        old = obj({"n": {"type": "string"}}, ["n"])
        new = obj({"n": {"type": "integer"}}, ["n"])
        report = diff_schemas(old, new)
        assert kinds(report) == {"$.n": ChangeKind.TYPE_CHANGED}
        assert report.level == "breaking"

    def test_making_field_nullable_is_widening(self):
        old = obj({"n": {"type": "string"}}, ["n"])
        new = obj({"n": {"anyOf": [{"type": "string"}, {"type": "null"}]}}, ["n"])
        assert kinds(diff_schemas(old, new)) == {"$.n": ChangeKind.TYPE_WIDENED}

    def test_inline_enum_value_added(self):
        new = v1_schema()
        new["properties"]["currency"]["enum"].append("GBP")
        report = diff_schemas(v1_schema(), new)
        assert kinds(report) == {"$.currency": ChangeKind.ENUM_VALUE_ADDED}
        assert (report.backward, report.forward) == (True, False)
        assert report.required_bump == "minor"

    def test_enum_behind_ref_is_resolved(self):
        new = v1_schema()
        new["$defs"]["DocumentStatus"]["enum"].remove("cancelled")
        report = diff_schemas(v1_schema(), new)
        assert kinds(report) == {"$.status": ChangeKind.ENUM_VALUE_REMOVED}
        assert (report.backward, report.forward) == (False, True)
        assert report.required_bump == "major"

    def test_description_change_is_patch(self):
        new = v1_schema()
        new["properties"]["number"]["description"] = "Номер документа; null, если не найден"
        report = diff_schemas(v1_schema(), new)
        assert kinds(report) == {"$.number": ChangeKind.DESCRIPTION_CHANGED}
        assert report.level == "full"
        assert report.required_bump == "patch"

    def test_nested_object_changes_have_nested_paths(self):
        inner_old = obj({"inn": {"type": "string"}}, ["inn"])
        inner_new = obj({"inn": {"type": "string"}, "kpp": {"type": "string"}}, ["inn", "kpp"])
        old = obj({"party": inner_old}, ["party"])
        new = obj({"party": inner_new}, ["party"])
        assert kinds(diff_schemas(old, new)) == {"$.party.kpp": ChangeKind.FIELD_ADDED_REQUIRED}

    def test_nested_object_behind_ref(self):
        def make(extra: bool) -> dict:
            party = obj({"inn": {"type": "string"}}, ["inn"])
            if extra:
                party["properties"]["kpp"] = {"type": "string"}
            return {
                "type": "object",
                "properties": {"party": {"$ref": "#/$defs/Party"}},
                "required": ["party"],
                "additionalProperties": False,
                "$defs": {"Party": party},
            }

        report = diff_schemas(make(False), make(True))
        assert kinds(report) == {"$.party.kpp": ChangeKind.FIELD_ADDED_OPTIONAL}

    def test_opening_and_closing_schema(self):
        closed = obj({"a": {"type": "string"}}, ["a"])
        opened = obj({"a": {"type": "string"}}, ["a"], closed=False)
        up = diff_schemas(closed, opened)
        assert kinds(up) == {"$": ChangeKind.ADDITIONAL_PROPERTIES_OPENED}
        assert (up.backward, up.forward) == (True, False)
        down = diff_schemas(opened, closed)
        assert kinds(down) == {"$": ChangeKind.ADDITIONAL_PROPERTIES_CLOSED}
        assert (down.backward, down.forward) == (False, True)

    def test_inputs_not_mutated_and_output_sorted(self):
        old, new = v1_schema(), v2_schema()
        old_copy, new_copy = copy.deepcopy(old), copy.deepcopy(new)
        report = diff_schemas(old, new)
        assert old == old_copy and new == new_copy
        keys = [(c.path, c.kind.value) for c in report.changes]
        assert keys == sorted(keys)


# --------------------------------------------------------------------------
# Отпечаток контракта
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestFingerprint:
    def test_format_and_stability(self):
        fp = contract_fingerprint(v1_schema(), "p1")
        assert len(fp) == 16
        int(fp, 16)
        assert fp == contract_fingerprint(v1_schema(), "p1")

    def test_prompt_version_changes_fingerprint(self):
        assert contract_fingerprint(v1_schema(), "p1") != contract_fingerprint(v1_schema(), "p2")

    def test_schema_change_changes_fingerprint(self):
        assert contract_fingerprint(v1_schema(), "p1") != contract_fingerprint(v2_schema(), "p1")

    def test_description_change_changes_fingerprint(self):
        changed = v1_schema()
        changed["properties"]["number"]["description"] += "!"
        assert contract_fingerprint(changed, "p1") != contract_fingerprint(v1_schema(), "p1")

    def test_top_level_key_order_does_not_matter(self):
        schema = v1_schema()
        shuffled = {k: schema[k] for k in reversed(list(schema))}
        assert contract_fingerprint(shuffled, "p1") == contract_fingerprint(schema, "p1")

    def test_required_order_does_not_matter(self):
        schema = v1_schema()
        other = copy.deepcopy(schema)
        other["required"] = list(reversed(other["required"]))
        assert contract_fingerprint(other, "p1") == contract_fingerprint(schema, "p1")

    def test_property_order_matters(self):
        schema = v1_schema()
        other = copy.deepcopy(schema)
        items = list(other["properties"].items())
        items[0], items[1] = items[1], items[0]
        other["properties"] = dict(items)
        assert contract_fingerprint(other, "p1") != contract_fingerprint(schema, "p1")

    def test_canonical_schema_does_not_mutate_and_keeps_property_order(self):
        schema = v1_schema()
        before = copy.deepcopy(schema)
        canon = canonical_schema(schema)
        assert schema == before
        assert list(canon["properties"]) == list(schema["properties"])
        assert list(canon) == sorted(canon)


# --------------------------------------------------------------------------
# Реестр: регистрация
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestRegistryRegister:
    def test_first_version_has_no_compat_report(self):
        reg = SchemaRegistry()
        entry = reg.register(NAME, "1.0", v1_schema(), prompt_version="p1")
        assert entry.compat is None
        assert entry.contract_id == f"{NAME}@1.0"
        assert entry.fingerprint == contract_fingerprint(v1_schema(), "p1")

    def test_accepts_pydantic_model(self):
        reg = SchemaRegistry()
        entry = reg.register(NAME, "1.0", DocumentExtraction, prompt_version="p1")
        assert entry.schema == v1_schema()

    def test_dict_schema_is_copied(self):
        reg = SchemaRegistry()
        schema = v1_schema()
        reg.register(NAME, "1.0", schema, prompt_version="p1")
        schema["properties"].clear()
        assert reg.get(NAME, "1.0").schema["properties"]

    def test_invalid_arguments(self):
        reg = SchemaRegistry()
        with pytest.raises(ValueError):
            reg.register("", "1.0", v1_schema(), prompt_version="p1")
        with pytest.raises(ValueError):
            reg.register(NAME, "1.0", v1_schema(), prompt_version=" ")
        with pytest.raises(ValueError):
            reg.register(NAME, "v1", v1_schema(), prompt_version="p1")
        with pytest.raises(TypeError):
            reg.register(NAME, "1.0", "not a schema", prompt_version="p1")

    def test_duplicate_and_older_versions_rejected(self):
        reg = make_registry()
        reg.register(NAME, "1.1", v1_schema(), prompt_version="p2")
        with pytest.raises(VersionConflictError):
            reg.register(NAME, "1.1", v1_schema(), prompt_version="p3")
        with pytest.raises(VersionConflictError):
            reg.register(NAME, "1.0.5", v1_schema(), prompt_version="p3")

    def test_breaking_change_requires_major(self):
        reg = make_registry()
        with pytest.raises(IncompatibleChangeError) as exc:
            reg.register(NAME, "1.1", v2_schema(), prompt_version="p2")
        assert exc.value.required == "major"
        assert exc.value.actual == "minor"
        assert exc.value.report.level == "breaking"
        assert reg.versions(NAME) == ["1.0"]  # неудачная регистрация ничего не сохраняет

    def test_breaking_change_with_major_is_accepted(self):
        reg = make_registry()
        entry = reg.register(NAME, "2.0", v2_schema(), prompt_version="p2")
        assert entry.compat is not None and entry.compat.level == "breaking"

    def test_backward_compatible_change_requires_at_least_minor(self):
        new = v1_schema()
        new["properties"]["currency"]["enum"].append("GBP")
        reg = make_registry()
        with pytest.raises(IncompatibleChangeError):
            reg.register(NAME, "1.0.1", new, prompt_version="p1")
        assert reg.register(NAME, "1.1", new, prompt_version="p1").version == "1.1"

    def test_description_change_allows_patch(self):
        new = v1_schema()
        new["properties"]["number"]["description"] = "Номер, как в тексте"
        reg = make_registry()
        assert reg.register(NAME, "1.0.1", new, prompt_version="p1").version == "1.0.1"

    def test_prompt_only_change_has_no_schema_diff(self):
        reg = make_registry()
        entry = reg.register(NAME, "1.0.1", v1_schema(), prompt_version="p2")
        assert entry.compat is not None and entry.compat.changes == ()
        assert entry.fingerprint != reg.get(NAME, "1.0").fingerprint

    def test_latest_and_versions_use_numeric_order(self):
        reg = make_registry()
        reg.register(NAME, "1.9", v1_schema(), prompt_version="p1")
        reg.register(NAME, "1.10", v1_schema(), prompt_version="p1")
        assert reg.versions(NAME) == ["1.0", "1.9", "1.10"]
        assert reg.latest(NAME).version == "1.10"

    def test_unknown_lookups(self):
        reg = make_registry()
        assert reg.versions("nope") == []
        with pytest.raises(UnknownVersionError):
            reg.latest("nope")
        with pytest.raises(UnknownVersionError):
            reg.get(NAME, "9.9")
        with pytest.raises(UnknownVersionError):
            reg.get("nope", "1.0")

    def test_registries_are_independent_per_name(self):
        reg = make_registry()
        reg.register("chat_answer", "1.0", obj({"a": {"type": "string"}}, ["a"]), prompt_version="c1")
        assert reg.versions(NAME) == ["1.0"]
        assert reg.versions("chat_answer") == ["1.0"]


# --------------------------------------------------------------------------
# Реестр: миграции
# --------------------------------------------------------------------------


def registry_with_v2() -> SchemaRegistry:
    reg = make_registry()
    reg.register(NAME, "2.0", v2_schema(), prompt_version="p2")
    reg.add_migration(NAME, "1.0", "2.0", migration_v1_to_v2())
    return reg


@pytest.mark.unit
class TestMigrationSteps:
    def test_rename_keeps_position_and_missing_field_is_noop(self):
        step = rename_field("a", "b")
        assert list(step({"x": 1, "a": 2, "y": 3})) == ["x", "b", "y"]
        assert step({"x": 1}) == {"x": 1}

    def test_add_field_does_not_overwrite(self):
        step = add_field("n", None)
        assert step({"n": 5}) == {"n": 5}
        assert step({}) == {"n": None}

    def test_validate_against_schema(self):
        assert validate_against_schema(v1_data(), v1_schema()) == []
        bad = v1_data()
        bad["currency"] = "GBP"
        bad["amount_net"] = "1000"
        bad["extra"] = 1
        del bad["status"]
        errors = validate_against_schema(bad, v1_schema())
        assert len(errors) == 4
        joined = "\n".join(errors)
        for path in ("$.currency", "$.amount_net", "$.extra", "$.status"):
            assert path in joined


@pytest.mark.unit
class TestRegistryMigration:
    def test_add_migration_only_between_adjacent_versions(self):
        reg = make_registry()
        reg.register(NAME, "1.1", v1_schema(), prompt_version="p2")
        reg.register(NAME, "2.0", v2_schema(), prompt_version="p3")
        with pytest.raises(ValueError):
            reg.add_migration(NAME, "1.0", "2.0", migration_v1_to_v2())
        with pytest.raises(UnknownVersionError):
            reg.add_migration(NAME, "1.0", "3.0", migration_v1_to_v2())

    def test_migrate_v1_to_v2(self):
        reg = registry_with_v2()
        result = reg.migrate(NAME, v1_data(), "1.0", "2.0")
        assert result.steps == ("1.0", "2.0")
        assert "counterparty_inn" not in result.data
        assert result.data["counterparty_tax_id"] == "7707083893"
        assert result.data["payment_terms_days"] is None
        assert validate_against_schema(result.data, v2_schema()) == []

    def test_input_is_not_mutated(self):
        reg = registry_with_v2()
        data = v1_data()
        before = copy.deepcopy(data)
        reg.migrate(NAME, data, "1.0", "2.0")
        assert data == before

    def test_same_version_returns_copy(self):
        reg = registry_with_v2()
        data = v1_data()
        result = reg.migrate(NAME, data, "1.0", "1.0")
        assert result.data == data and result.data is not data
        assert result.steps == ("1.0",)

    def test_missing_migration_for_breaking_step(self):
        reg = make_registry()
        reg.register(NAME, "2.0", v2_schema(), prompt_version="p2")
        with pytest.raises(MigrationError) as exc:
            reg.migrate(NAME, v1_data(), "1.0", "2.0")
        assert "1.0" in str(exc.value) and "2.0" in str(exc.value)

    def test_backward_compatible_step_needs_no_migration(self):
        reg = make_registry()
        new = v1_schema()
        new["properties"]["currency"]["enum"].append("GBP")
        reg.register(NAME, "1.1", new, prompt_version="p1")
        steps = reg.plan(NAME, "1.0", "1.1")
        assert [(s.from_version, s.to_version, s.migration) for s in steps] == [("1.0", "1.1", None)]
        result = reg.migrate(NAME, v1_data(), "1.0", "1.1")
        assert result.data == v1_data()
        assert result.steps == ("1.0", "1.1")

    def test_chain_through_intermediate_versions(self):
        reg = make_registry()
        new = v1_schema()
        new["properties"]["currency"]["enum"].append("GBP")
        reg.register(NAME, "1.1", new, prompt_version="p1")
        reg.register(NAME, "2.0", v2_schema_from(new), prompt_version="p2")
        reg.add_migration(NAME, "1.1", "2.0", migration_v1_to_v2())
        result = reg.migrate(NAME, v1_data(), "1.0", "2.0")
        assert result.steps == ("1.0", "1.1", "2.0")
        assert result.data["counterparty_tax_id"] == "7707083893"

    def test_downgrade_is_not_supported(self):
        reg = registry_with_v2()
        with pytest.raises(MigrationError):
            reg.migrate(NAME, v1_data(), "2.0", "1.0")

    def test_result_is_validated_against_target_schema(self):
        reg = make_registry()
        reg.register(NAME, "2.0", v2_schema(), prompt_version="p2")
        reg.add_migration(NAME, "1.0", "2.0", rename_field("counterparty_inn", "counterparty_tax_id"))
        with pytest.raises(MigrationError) as exc:
            reg.migrate(NAME, v1_data(), "1.0", "2.0")
        assert "payment_terms_days" in str(exc.value)

    def test_unknown_version(self):
        reg = registry_with_v2()
        with pytest.raises(UnknownVersionError):
            reg.migrate(NAME, v1_data(), "1.0", "3.0")


def v2_schema_from(base: dict) -> dict:
    """v2 поверх произвольной v1 (для цепочки через промежуточную версию)."""
    schema = copy.deepcopy(base)
    props = {}
    for key, value in schema["properties"].items():
        props["counterparty_tax_id" if key == "counterparty_inn" else key] = value
    props["payment_terms_days"] = {"anyOf": [{"type": "integer"}, {"type": "null"}]}
    schema["properties"] = props
    schema["required"] = [
        "counterparty_tax_id" if r == "counterparty_inn" else r for r in schema["required"]
    ] + ["payment_terms_days"]
    return schema


@pytest.mark.unit
class TestMigrateRecords:
    def test_mixed_storage_is_brought_to_one_version(self):
        reg = registry_with_v2()
        already_v2 = migration_v1_to_v2()(v1_data())
        broken = v1_data()
        del broken["status"]
        records = [
            StoredResult(f"{NAME}@1.0", v1_data()),
            StoredResult(f"{NAME}@2.0", already_v2),
            StoredResult(f"{NAME}@1.0", broken),
            StoredResult("chat_answer@1.0", {"a": "x"}),
            StoredResult("garbage", {}),
            StoredResult(f"{NAME}@7.0", {}),
        ]
        batch = reg.migrate_records(NAME, records, "2.0")
        assert isinstance(batch, BatchMigration)
        assert batch.unchanged == 1
        assert [r.contract_id for r in batch.migrated] == [f"{NAME}@2.0", f"{NAME}@2.0"]
        assert batch.migrated[0].data["counterparty_tax_id"] == "7707083893"
        assert batch.migrated[1] is records[1]
        assert [f.index for f in batch.failed] == [2, 3, 4, 5]
        assert batch.failed[0].contract_id == f"{NAME}@1.0"
        assert all(f.error for f in batch.failed)

    def test_original_records_untouched(self):
        reg = registry_with_v2()
        record = StoredResult(f"{NAME}@1.0", v1_data())
        reg.migrate_records(NAME, [record], "2.0")
        assert record.data == v1_data()

    def test_empty_input(self):
        batch = registry_with_v2().migrate_records(NAME, [], "2.0")
        assert batch.migrated == () and batch.failed == () and batch.unchanged == 0


# --------------------------------------------------------------------------
# Реестр: безопасность выкатки
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestBlockedConsumers:
    def test_new_required_field_blocks_old_consumers(self):
        reg = registry_with_v2()
        assert reg.blocked_consumers(NAME, "2.0", ["1.0"]) == ["1.0"]

    def test_same_version_is_safe(self):
        reg = registry_with_v2()
        assert reg.blocked_consumers(NAME, "2.0", ["2.0"]) == []

    def test_order_follows_input(self):
        reg = make_registry()
        reg.register(NAME, "1.1", v1_schema(), prompt_version="p2")
        reg.register(NAME, "2.0", v2_schema(), prompt_version="p3")
        assert reg.blocked_consumers(NAME, "2.0", ["1.1", "2.0", "1.0"]) == ["1.1", "1.0"]

    def test_open_schemas_tolerate_optional_additions(self):
        base = obj({"a": {"type": "string"}}, ["a"], closed=False)
        extended = obj({"a": {"type": "string"}, "b": {"type": "string"}}, ["a"], closed=False)
        reg = SchemaRegistry()
        reg.register("open", "1.0", base, prompt_version="p")
        reg.register("open", "1.1", extended, prompt_version="p")
        assert reg.blocked_consumers("open", "1.1", ["1.0"]) == []

    def test_closed_schema_blocks_even_optional_additions(self):
        base = obj({"a": {"type": "string"}}, ["a"])
        extended = obj({"a": {"type": "string"}, "b": {"type": "string"}}, ["a"])
        reg = SchemaRegistry()
        reg.register("closed", "1.0", base, prompt_version="p")
        reg.register("closed", "1.1", extended, prompt_version="p")
        assert reg.blocked_consumers("closed", "1.1", ["1.0"]) == ["1.0"]

    def test_unknown_version(self):
        reg = registry_with_v2()
        with pytest.raises(UnknownVersionError):
            reg.blocked_consumers(NAME, "2.0", ["0.9"])
        with pytest.raises(UnknownVersionError):
            reg.blocked_consumers(NAME, "9.0", ["1.0"])
