from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date

import pytest

from app.evaluation.cases import Criterion, EvalCase
from app.evaluation.datasets import (
    CHANGELOG_FILE,
    ChangelogEntry,
    DatasetIntegrityError,
    DatasetStore,
    EvalDataset,
    IncidentReport,
    diff_datasets,
    find_stale,
    import_golden,
    incident_to_case,
    load_jsonl,
    missing_incident_cases,
    sanitize_case,
    save_jsonl,
)
from app.evaluation.ragas_eval import GoldenRecord


def make_case(case_id="refund-001", **overrides) -> EvalCase:
    base = dict(
        case_id=case_id,
        input=f"Как вернуть товар? ({case_id})",
        reference_answer="Возврат возможен в течение 30 дней.",
        criteria=(Criterion("cites_source", "ссылка на регламент"),),
        tags=("refund",),
        slices={"intent": "refund"},
        metadata={"reviewed_at": "2026-11-01"},
    )
    base.update(overrides)
    return EvalCase(**base)


def make_dataset(name="support-golden", ids=("a", "b", "c")) -> EvalDataset:
    return EvalDataset(name, tuple(make_case(i) for i in ids))


@dataclass
class FakeMatch:
    pii_type: str


class FakeSanitizer:
    """Заменяет телефоны +7XXXXXXXXXX и email; считает вызовы."""

    PHONE = re.compile(r"\+7\d{10}")
    EMAIL = re.compile(r"[\w.]+@[\w.]+\.\w+")

    def __init__(self) -> None:
        self.calls: list[str] = []

    def sanitize(self, text, mode="mask"):
        self.calls.append(text)
        matches = [FakeMatch("phone")] * len(self.PHONE.findall(text)) + [FakeMatch("email")] * len(self.EMAIL.findall(text))
        out = self.PHONE.sub("" if mode == "remove" else "[PHONE_REDACTED]", text)
        out = self.EMAIL.sub("" if mode == "remove" else "[EMAIL_REDACTED]", out)
        return out, matches


class ExplodingSanitizer:
    def sanitize(self, text, mode="mask"):
        raise RuntimeError("sanitizer down")


# ---------------------------------------------------------------------------
# Часть 1: версия, JSONL, diff, хранилище
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestEvalDataset:
    def test_cases_sorted_and_unique(self):
        ds = EvalDataset("x", [make_case("b"), make_case("a")])
        assert [c.case_id for c in ds] == ["a", "b"]
        assert len(ds) == 2
        with pytest.raises(ValueError, match="duplicate"):
            EvalDataset("x", (make_case("a"), make_case("a", input="другой вход")))

    def test_rejects_bad_name_and_foreign_items(self):
        for bad in ("", "../x", "A b", "x/y", "-x"):
            with pytest.raises(ValueError):
                EvalDataset(bad)
        with pytest.raises(TypeError):
            EvalDataset("x", ({"case_id": "a"},))

    def test_version_is_12_hex_and_order_independent(self):
        v1 = EvalDataset("x", (make_case("a"), make_case("b"))).version
        v2 = EvalDataset("x", (make_case("b"), make_case("a"))).version
        assert re.fullmatch(r"[0-9a-f]{12}", v1)
        assert v1 == v2

    def test_version_ignores_name_but_not_content(self):
        base = make_dataset("one")
        assert make_dataset("two").version == base.version
        changed = base.evolve(replace=[make_case("a", reference_answer="Срок возврата — 14 дней.")])
        assert changed.version != base.version
        tagged = base.evolve(replace=[make_case("a", tags=("refund", "regression"))])
        assert tagged.version != base.version
        meta = base.evolve(replace=[make_case("a", metadata={"reviewed_at": "2026-11-02"})])
        assert meta.version != base.version

    def test_version_of_empty_dataset(self):
        assert re.fullmatch(r"[0-9a-f]{12}", EvalDataset("x").version)

    def test_version_is_canonical_json_hash(self):
        import hashlib

        ds = make_dataset(ids=("a",))
        raw = json.dumps([ds.cases[0].to_dict()], sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        assert ds.version == hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]

    def test_get(self):
        ds = make_dataset()
        assert ds.get("b").case_id == "b"
        assert ds.get("zzz") is None

    def test_evolve_add_replace_remove(self):
        ds = make_dataset(ids=("a", "b"))
        new = ds.evolve(add=[make_case("c")], replace=[make_case("a", reference_answer="Новый эталон")], remove=["b"])
        assert [c.case_id for c in new] == ["a", "c"]
        assert new.get("a").reference_answer == "Новый эталон"
        assert new.name == ds.name
        assert [c.case_id for c in ds] == ["a", "b"]          # исходный набор не изменился

    def test_evolve_errors(self):
        ds = make_dataset(ids=("a", "b"))
        with pytest.raises(KeyError):
            ds.evolve(remove=["nope"])
        with pytest.raises(KeyError):
            ds.evolve(replace=[make_case("nope")])
        with pytest.raises(ValueError):
            ds.evolve(add=[make_case("a", input="другой")])
        with pytest.raises(KeyError):
            ds.evolve(remove=["a"], replace=[make_case("a")])      # remove выполняется раньше replace

    def test_evolve_remove_then_add_same_id(self):
        ds = make_dataset(ids=("a",))
        new = ds.evolve(remove=["a"], add=[make_case("a", reference_answer="Заново")])
        assert new.get("a").reference_answer == "Заново"

    def test_duplicate_inputs(self):
        ds = EvalDataset("x", (
            make_case("c", input="Где мой заказ?"), make_case("a", input="Где мой заказ?"),
            make_case("b", input="Другое"), make_case("e", input="Тот же"), make_case("d", input="Тот же"),
        ))
        assert ds.duplicate_inputs() == [("a", "c"), ("d", "e")]
        assert make_dataset().duplicate_inputs() == []


@pytest.mark.unit
class TestJsonl:
    def test_roundtrip(self, tmp_path):
        ds = make_dataset()
        path = save_jsonl(ds, tmp_path / "nested" / "ds.jsonl")
        assert path == tmp_path / "nested" / "ds.jsonl"
        loaded = load_jsonl(path)
        assert loaded == ds
        assert loaded.version == ds.version

    def test_file_layout(self, tmp_path):
        ds = make_dataset()
        path = save_jsonl(ds, tmp_path / "ds.jsonl")
        raw = path.read_bytes()
        assert b"\r" not in raw and raw.endswith(b"\n")
        assert "Как вернуть".encode("utf-8") in raw                  # кириллица не экранирована
        lines = raw.decode("utf-8").splitlines()
        assert len(lines) == 1 + len(ds)
        header = json.loads(lines[0])["dataset"]
        assert header == {"name": "support-golden", "version": ds.version, "schema_version": 1, "num_cases": 3}
        assert [json.loads(x)["case_id"] for x in lines[1:]] == ["a", "b", "c"]

    def test_deterministic_bytes_and_no_tmp_left(self, tmp_path):
        ds = make_dataset()
        p1 = save_jsonl(ds, tmp_path / "a.jsonl")
        p2 = save_jsonl(EvalDataset(ds.name, tuple(reversed(ds.cases))), tmp_path / "b.jsonl")
        assert p1.read_bytes() == p2.read_bytes()
        assert sorted(p.name for p in tmp_path.iterdir()) == ["a.jsonl", "b.jsonl"]

    def test_overwrite_replaces_content(self, tmp_path):
        path = tmp_path / "ds.jsonl"
        save_jsonl(make_dataset(ids=("a", "b", "c")), path)
        save_jsonl(make_dataset(ids=("a",)), path)
        assert len(load_jsonl(path)) == 1

    def test_blank_lines_are_ignored(self, tmp_path):
        path = save_jsonl(make_dataset(), tmp_path / "ds.jsonl")
        lines = path.read_text(encoding="utf-8").splitlines()
        path.write_text("\n\n" + "\n\n".join(lines) + "\n\n", encoding="utf-8")
        assert load_jsonl(path) == make_dataset()

    def test_tampered_case_detected(self, tmp_path):
        path = save_jsonl(make_dataset(), tmp_path / "ds.jsonl")
        text = path.read_text(encoding="utf-8").replace("30 дней", "10 дней", 1)
        path.write_text(text, encoding="utf-8")
        with pytest.raises(DatasetIntegrityError):
            load_jsonl(path)

    def test_deleted_case_detected(self, tmp_path):
        path = save_jsonl(make_dataset(), tmp_path / "ds.jsonl")
        lines = path.read_text(encoding="utf-8").splitlines()
        path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
        with pytest.raises(DatasetIntegrityError):
            load_jsonl(path)

    def test_integrity_error_is_value_error(self):
        assert issubclass(DatasetIntegrityError, ValueError)

    def test_bad_json_reports_line_number(self, tmp_path):
        path = save_jsonl(make_dataset(), tmp_path / "ds.jsonl")
        lines = path.read_text(encoding="utf-8").splitlines()
        lines[2] = "{не json"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match="line 3"):
            load_jsonl(path)

    def test_missing_header_and_schema_version(self, tmp_path):
        path = tmp_path / "ds.jsonl"
        path.write_text(json.dumps(make_case("a").to_dict(), ensure_ascii=False) + "\n", encoding="utf-8")
        with pytest.raises(ValueError):
            load_jsonl(path)
        header = {"dataset": {"name": "x", "version": "0" * 12, "schema_version": 99, "num_cases": 0}}
        path.write_text(json.dumps(header) + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match="schema_version"):
            load_jsonl(path)

    def test_empty_dataset_roundtrip(self, tmp_path):
        ds = EvalDataset("empty")
        assert load_jsonl(save_jsonl(ds, tmp_path / "e.jsonl")) == ds


@pytest.mark.unit
class TestDiff:
    def test_added_removed_changed(self):
        old = make_dataset(ids=("a", "b", "c", "d"))
        new = old.evolve(
            add=[make_case("e")], remove=["d"],
            replace=[make_case("b", reference_answer="Новый эталон", tags=("refund", "regression")),
                     make_case("c", slices={"intent": "tariff"})],
        )
        diff = diff_datasets(old, new)
        assert diff.added == ("e",)
        assert diff.removed == ("d",)
        assert dict(diff.changed) == {"b": ("reference_answer", "tags"), "c": ("slices",)}
        assert list(diff.changed) == ["b", "c"]
        assert diff.unchanged == 1
        assert not diff.is_empty

    def test_identical_is_empty(self):
        ds = make_dataset()
        diff = diff_datasets(ds, EvalDataset("other", tuple(reversed(ds.cases))))
        assert diff.is_empty
        assert diff.unchanged == 3
        assert diff.to_dict() == {"added": [], "removed": [], "changed": {}, "unchanged": 3}

    def test_metadata_and_criteria_changes_are_visible(self):
        old = make_dataset(ids=("a",))
        new = old.evolve(replace=[make_case("a", metadata={"reviewed_at": "2026-12-01"},
                                             criteria=(Criterion("polite"),))])
        assert dict(diff_datasets(old, new).changed) == {"a": ("criteria", "metadata")}

    def test_diff_against_empty(self):
        diff = diff_datasets(EvalDataset("x"), make_dataset(name="x", ids=("b", "a")))
        assert diff.added == ("a", "b") and diff.removed == () and diff.unchanged == 0


@pytest.mark.unit
class TestDatasetStore:
    def test_first_save_creates_version_and_changelog(self, tmp_path):
        store = DatasetStore(tmp_path)
        ds = make_dataset()
        entry = store.save(ds, message="первая версия", author="ilya", created_at="2026-11-01T10:00:00+00:00")
        assert entry == ChangelogEntry(ds.version, "", ("a", "b", "c"), (), (), "первая версия", "ilya",
                                       "2026-11-01T10:00:00+00:00")
        assert (tmp_path / ds.name / f"{ds.version}.jsonl").exists()
        assert store.changelog(ds.name) == [entry]
        assert store.versions(ds.name) == [ds.version]
        assert store.load(ds.name) == ds
        assert store.load(ds.name, ds.version) == ds

    def test_second_version_records_diff_and_keeps_old_file(self, tmp_path):
        store = DatasetStore(tmp_path)
        v1 = make_dataset(ids=("a", "b"))
        store.save(v1)
        v2 = v1.evolve(add=[make_case("c")], replace=[make_case("a", reference_answer="Новый эталон")], remove=["b"])
        entry = store.save(v2, message="тарифы изменились")
        assert entry.parent_version == v1.version and entry.version == v2.version
        assert (entry.added, entry.removed, entry.changed) == (("c",), ("b",), ("a",))
        assert store.versions(v1.name) == [v1.version, v2.version]
        assert store.load(v1.name) == v2
        assert store.load(v1.name, v1.version) == v1                # старая версия доступна и неизменна

    def test_save_is_idempotent(self, tmp_path):
        store = DatasetStore(tmp_path)
        ds = make_dataset()
        first = store.save(ds, message="m")
        again = store.save(EvalDataset(ds.name, tuple(reversed(ds.cases))), message="другое сообщение")
        assert again == first
        assert len(store.changelog(ds.name)) == 1
        lines = (tmp_path / ds.name / CHANGELOG_FILE).read_text(encoding="utf-8").splitlines()
        assert len(lines) == 1

    def test_revert_appends_entry_without_rewriting_file(self, tmp_path):
        store = DatasetStore(tmp_path)
        v1 = make_dataset(ids=("a", "b"))
        v2 = v1.evolve(add=[make_case("c")])
        store.save(v1)
        store.save(v2)
        file_v1 = tmp_path / v1.name / f"{v1.version}.jsonl"
        before = file_v1.read_bytes()
        mtime = file_v1.stat().st_mtime_ns
        entry = store.save(v1, message="откат")
        assert entry.parent_version == v2.version and entry.removed == ("c",)
        assert file_v1.read_bytes() == before and file_v1.stat().st_mtime_ns == mtime
        assert store.versions(v1.name) == [v1.version, v2.version]
        assert store.load(v1.name) == v1                            # последняя запись changelog — откат

    def test_datasets_are_isolated_by_name(self, tmp_path):
        store = DatasetStore(tmp_path)
        store.save(make_dataset("one"))
        assert store.versions("two") == []
        with pytest.raises(FileNotFoundError):
            store.load("two")

    def test_load_errors(self, tmp_path):
        store = DatasetStore(tmp_path)
        ds = make_dataset()
        store.save(ds)
        with pytest.raises(FileNotFoundError):
            store.load(ds.name, "0" * 12)
        for bad in ("../../etc", "short", "G" * 12, ds.version + "0"):
            with pytest.raises(ValueError):
                store.load(ds.name, bad)
        with pytest.raises(ValueError):
            store.load("../evil")
        with pytest.raises(ValueError):
            store.changelog("a/b")

    def test_file_with_wrong_version_in_name_is_rejected(self, tmp_path):
        store = DatasetStore(tmp_path)
        v1 = make_dataset(ids=("a",))
        v2 = make_dataset(ids=("a", "b"))
        store.save(v1)
        # подмена: содержимое v2 лежит в файле с именем v1 (заголовок и содержимое согласованы между собой)
        save_jsonl(v2, tmp_path / v1.name / f"{v1.version}.jsonl")
        with pytest.raises(DatasetIntegrityError):
            store.load(v1.name, v1.version)

    def test_changelog_entry_roundtrip(self):
        e = ChangelogEntry("a" * 12, "b" * 12, ("x",), ("y",), ("z",), "msg", "me", "2026-01-01")
        assert ChangelogEntry.from_dict(json.loads(json.dumps(e.to_dict()))) == e


# ---------------------------------------------------------------------------
# Часть 2: обезличивание, инциденты, golden set, устаревание
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestSanitizeCase:
    def test_masks_input_and_answer_and_counts(self):
        case = make_case("a", input="Мой телефон +79161234567, почта a.b@mail.ru", reference_answer="Перезвоним на +79161234567")
        san = FakeSanitizer()
        out = sanitize_case(case, san)
        assert out.input == "Мой телефон [PHONE_REDACTED], почта [EMAIL_REDACTED]"
        assert out.reference_answer == "Перезвоним на [PHONE_REDACTED]"
        assert out.metadata["pii_redacted"] == {"email": 1, "phone": 2}
        assert list(out.metadata["pii_redacted"]) == ["email", "phone"]
        assert out.metadata["reviewed_at"] == "2026-11-01"
        assert (out.case_id, out.tags, dict(out.slices), out.criteria) == (case.case_id, case.tags, dict(case.slices), case.criteria)
        assert "+7916" in case.input                                  # исходный кейс не изменён

    def test_empty_reference_answer_not_sent_to_sanitizer(self):
        san = FakeSanitizer()
        sanitize_case(make_case("a", reference_answer=""), san)
        assert len(san.calls) == 1

    def test_clean_case_keeps_metadata(self):
        case = make_case("a")
        out = sanitize_case(case, FakeSanitizer())
        assert out == case
        assert "pii_redacted" not in out.metadata

    def test_counts_accumulate_and_pass_is_idempotent(self):
        case = make_case("a", input="Звоните +79161234567")
        once = sanitize_case(case, FakeSanitizer())
        twice = sanitize_case(once, FakeSanitizer())
        assert twice == once
        again = sanitize_case(make_case("a", input="Звоните +79160000000", metadata={"pii_redacted": {"phone": 2, "inn": 1}}),
                              FakeSanitizer())
        assert again.metadata["pii_redacted"] == {"inn": 1, "phone": 3}

    def test_mode_is_forwarded_and_blank_input_rejected(self):
        out = sanitize_case(make_case("a", input="Привет +79161234567"), FakeSanitizer(), mode="remove")
        assert out.input.strip() == "Привет"
        with pytest.raises(ValueError):
            sanitize_case(make_case("a", input="+79161234567"), FakeSanitizer(), mode="remove")

    def test_sanitizer_failure_propagates(self):
        with pytest.raises(RuntimeError):
            sanitize_case(make_case("a"), ExplodingSanitizer())

    def test_real_pii_sanitizer_from_course_3(self):
        from app.ingestion.pii_sanitizer import PIISanitizer

        if PIISanitizer.PHONE_PATTERN is None:
            pytest.skip("PIISanitizer курса 3 ещё не реализован: сначала выполните задание урока 4.4 курса 3")
        out = sanitize_case(make_case("a", input="Телефон +79161234567, почта ivan@example.com"), PIISanitizer())
        assert "+79161234567" not in out.input and "ivan@example.com" not in out.input
        assert out.metadata["pii_redacted"]["phone"] == 1


def make_incident(**overrides) -> IncidentReport:
    base = dict(
        ticket_id=" SUP-4821 ",
        user_message="Можно вернуть билет, купленный 25 дней назад? Мой номер +79161234567",
        expected_answer="Да, возврат возможен в течение 30 дней с даты покупки.",
        bad_answer="Нет, срок возврата — 14 дней. Позвоните +79161234567",
        root_cause="В индексе остался регламент возвратов v2",
        severity="high",
        intent="refund",
        criteria=(Criterion("cites_source", "ссылка на регламент v3"),),
        reference_contexts=("Регламент возвратов v3: срок 30 дней.",),
    )
    base.update(overrides)
    return IncidentReport(**base)


@pytest.mark.unit
class TestIncidents:
    def test_fields_without_sanitizer(self):
        case = incident_to_case(make_incident())
        assert case.case_id == "inc-sup-4821"
        assert case.input.startswith("Можно вернуть билет") and "+79161234567" in case.input
        assert case.reference_answer.startswith("Да, возврат")
        assert case.reference_contexts == ("Регламент возвратов v3: срок 30 дней.",)
        assert [c.name for c in case.criteria] == ["cites_source"]
        assert case.tags == ("incident", "severity:high")
        assert dict(case.slices) == {"intent": "refund"}
        assert dict(case.metadata) == {
            "source": "incident", "ticket_id": "SUP-4821",
            "root_cause": "В индексе остался регламент возвратов v2",
            "known_bad_answer": "Нет, срок возврата — 14 дней. Позвоните +79161234567",
        }

    def test_sanitizer_applied_before_case_is_built(self):
        case = incident_to_case(make_incident(), sanitizer=FakeSanitizer())
        dumped = json.dumps(case.to_dict(), ensure_ascii=False)
        assert "+79161234567" not in dumped
        assert "[PHONE_REDACTED]" in case.input
        assert "[PHONE_REDACTED]" in case.metadata["known_bad_answer"]
        assert case.metadata["pii_redacted"] == {"phone": 2}

    def test_sanitizer_skips_empty_fields(self):
        san = FakeSanitizer()
        incident_to_case(make_incident(bad_answer="", root_cause=""), sanitizer=san)
        assert len(san.calls) == 2
        case = incident_to_case(make_incident(bad_answer="", root_cause="", intent="  "))
        assert "known_bad_answer" not in case.metadata and "root_cause" not in case.metadata
        assert dict(case.slices) == {}

    def test_sanitizer_failure_propagates(self):
        with pytest.raises(RuntimeError):
            incident_to_case(make_incident(), sanitizer=ExplodingSanitizer())

    def test_validation(self):
        with pytest.raises(ValueError):
            incident_to_case(make_incident(ticket_id="  "))
        with pytest.raises(ValueError):
            incident_to_case(make_incident(severity="catastrophic"))
        with pytest.raises(ValueError):
            incident_to_case(make_incident(expected_answer="  ", criteria=()))
        with pytest.raises(ValueError):
            incident_to_case(make_incident(user_message=" "))

    def test_criteria_alone_is_enough(self):
        case = incident_to_case(make_incident(expected_answer=""))
        assert case.reference_answer == "" and len(case.criteria) == 1

    def test_missing_incident_cases(self):
        ds = EvalDataset("x", (
            incident_to_case(make_incident(ticket_id="SUP-1")),
            incident_to_case(make_incident(ticket_id="SUP-2")),
            make_case("golden-1", metadata={"source": "golden_record", "ticket_id": "SUP-3"}),
        ))
        closed = ["sup-1", " SUP-3 ", "SUP-4", "SUP-4", "", "  ", "SUP-2", "SUP-0"]
        assert missing_incident_cases(closed, ds) == ["SUP-0", "SUP-3", "SUP-4"]
        assert missing_incident_cases([], ds) == []
        assert missing_incident_cases(["A-1"], EvalDataset("empty")) == ["A-1"]


@pytest.mark.unit
class TestImportGolden:
    def records(self):
        return [
            GoldenRecord("Какой срок возврата?", "30 дней", ["Регламент v3"], {"tags": ["refund"], "slices": {"intent": "refund"}, "owner": "kb"}),
            GoldenRecord("Как сменить тариф?", "Через личный кабинет", ["Тарифы"], {}),
        ]

    def test_converts_and_adds_tags(self):
        cases = import_golden(self.records())
        assert [c.input for c in cases] == ["Какой срок возврата?", "Как сменить тариф?"]
        assert cases[0].tags == ("refund", "golden") and cases[1].tags == ("golden",)
        assert cases[0].case_id.startswith("golden-") and len(cases[0].case_id) == len("golden-") + 12
        assert cases[0].metadata["source"] == "golden_record" and cases[0].metadata["owner"] == "kb"
        assert dict(cases[0].slices) == {"intent": "refund"}

    def test_criteria_and_extra_tags(self):
        cases = import_golden(self.records(), criteria=[Criterion("cites_source")], extra_tags=("golden", "refund", "course2"))
        assert all([c.name for c in x.criteria] == ["cites_source"] for x in cases)
        assert cases[0].tags == ("refund", "golden", "course2")
        assert import_golden(self.records(), extra_tags=())[1].tags == ()

    def test_duplicate_question_rejected(self):
        recs = self.records() + [GoldenRecord("Какой срок возврата?", "Другое", [], {})]
        with pytest.raises(ValueError, match="duplicate"):
            import_golden(recs)

    def test_records_not_mutated_and_dataset_buildable(self):
        recs = self.records()
        import_golden(recs)
        assert recs[0].metadata == {"tags": ["refund"], "slices": {"intent": "refund"}, "owner": "kb"}
        ds = EvalDataset("golden-course2", import_golden(recs))
        assert len(ds) == 2
        assert import_golden([]) == ()


@pytest.mark.unit
class TestFindStale:
    def test_boundaries(self):
        ds = EvalDataset("x", (
            make_case("fresh", metadata={"reviewed_at": "2026-11-20"}),
            make_case("edge", metadata={"reviewed_at": "2026-09-01"}),      # ровно 90 дней
            make_case("old", metadata={"reviewed_at": "2026-08-31"}),       # 91 день
            make_case("future", metadata={"reviewed_at": "2027-01-01"}),
        ))
        assert find_stale(ds, today=date(2026, 11, 30), max_age_days=90) == ["old"]
        assert find_stale(ds, today=date(2026, 11, 30), max_age_days=0) == ["edge", "fresh", "old"]

    def test_missing_or_broken_date_is_stale(self):
        ds = EvalDataset("x", (
            make_case("no-key", metadata={}),
            make_case("garbage", metadata={"reviewed_at": "вчера"}),
            make_case("empty", metadata={"reviewed_at": ""}),
            make_case("none", metadata={"reviewed_at": None}),
            make_case("datetime", metadata={"reviewed_at": "2026-11-29T12:30:00+00:00"}),
        ))
        assert find_stale(ds, today=date(2026, 11, 30), max_age_days=30) == ["empty", "garbage", "no-key", "none"]

    def test_negative_age_rejected(self):
        with pytest.raises(ValueError):
            find_stale(make_dataset(), today=date(2026, 11, 30), max_age_days=-1)

    def test_stale_review_changes_version(self):
        ds = make_dataset(ids=("a",))
        fixed = ds.evolve(replace=[make_case("a", metadata={"reviewed_at": "2026-11-30"})])
        assert fixed.version != ds.version
        assert find_stale(fixed, today=date(2026, 11, 30), max_age_days=0) == []
