from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Protocol, Sequence

from app.evaluation.cases import SCHEMA_VERSION, Criterion, EvalCase, from_golden_record
from app.evaluation.ragas_eval import GoldenRecord

__all__ = [
    "NAME_PATTERN",
    "VERSION_PATTERN",
    "SEVERITIES",
    "CHANGELOG_FILE",
    "DatasetIntegrityError",
    "EvalDataset",
    "save_jsonl",
    "load_jsonl",
    "DatasetDiff",
    "diff_datasets",
    "ChangelogEntry",
    "DatasetStore",
    "TextSanitizer",
    "sanitize_case",
    "IncidentReport",
    "incident_to_case",
    "missing_incident_cases",
    "import_golden",
    "find_stale",
]

NAME_PATTERN = re.compile(r"[a-z0-9][a-z0-9_-]*")   # имя набора = имя папки: никаких "..", "/" и пробелов
VERSION_PATTERN = re.compile(r"[0-9a-f]{12}")        # версия набора = 12 hex-символов хэша содержимого
SEVERITIES = ("low", "medium", "high", "critical")
CHANGELOG_FILE = "CHANGELOG.jsonl"


class DatasetIntegrityError(ValueError):
    """Содержимое файла набора не совпадает с версией, записанной в заголовке или в имени файла."""


# ---------------------------------------------------------------------------
# Часть 1. Версионируемый набор: версия, JSONL, diff, хранилище с changelog
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EvalDataset:
    """Неизменяемый набор кейсов. Версия набора — хэш его содержимого."""

    name: str
    cases: tuple[EvalCase, ...] = ()

    def __post_init__(self) -> None:
        # TODO: name должно целиком соответствовать NAME_PATTERN (fullmatch) -> иначе ValueError
        # TODO: cases -> tuple; каждый элемент — EvalCase (иначе TypeError);
        #       case_id уникальны -> иначе ValueError("duplicate case_id: ...");
        #       храни кейсы отсортированными по case_id: порядок на входе не должен влиять ни на версию, ни на ==
        # Подсказка: у frozen dataclass поля меняются через object.__setattr__(self, "поле", значение)
        ...

    def __len__(self) -> int:
        return len(self.cases)

    def __iter__(self) -> Iterator[EvalCase]:
        return iter(self.cases)

    @property
    def version(self) -> str:
        # TODO: первые 12 hex-символов sha256 от канонического JSON списка [case.to_dict() для кейсов по порядку case_id]:
        #       json.dumps(..., sort_keys=True, ensure_ascii=False, separators=(",", ":")), кодировка UTF-8.
        #       В хэш входит всё содержимое кейсов, но НЕ имя набора. Пустой набор тоже имеет версию
        ...

    def get(self, case_id: str) -> EvalCase | None:
        # TODO: кейс по case_id или None
        ...

    def evolve(
        self,
        *,
        add: Iterable[EvalCase] = (),
        replace: Iterable[EvalCase] = (),
        remove: Iterable[str] = (),
    ) -> "EvalDataset":
        # TODO: вернуть НОВЫЙ набор с тем же именем; self не меняется. Порядок применения: remove -> replace -> add
        #   remove: case_id, которого нет в наборе -> KeyError
        #   replace: кейс с таким case_id должен быть в наборе (после remove), иначе KeyError; заменяет его целиком
        #   add: кейс с case_id, который уже есть (после remove и replace) -> ValueError
        ...

    def duplicate_inputs(self) -> list[tuple[str, ...]]:
        # TODO: группы case_id, у которых совпадает input_hash() (точные дубликаты входа).
        #       Только группы из 2+ кейсов; case_id внутри группы отсортированы, группы — по первому case_id
        ...


def save_jsonl(dataset: EvalDataset, path: str | Path) -> Path:
    # TODO: записать набор в JSONL (UTF-8, перевод строки "\n", кириллица без экранирования):
    #   строка 1 — заголовок {"dataset": {"name": ..., "version": ..., "schema_version": SCHEMA_VERSION, "num_cases": N}}
    #   далее по строке на кейс — json.dumps(case.to_dict(), ensure_ascii=False, sort_keys=True), порядок по case_id
    # TODO: создать недостающие родительские папки
    # TODO: запись атомарная: пишем во временный файл рядом (path.name + ".tmp") и делаем os.replace(tmp, path);
    #       после успешной записи временного файла быть не должно
    # TODO: вернуть Path итогового файла. Два сохранения одного набора дают побайтно одинаковые файлы
    ...


def load_jsonl(path: str | Path) -> EvalDataset:
    # TODO: прочитать файл, записанный save_jsonl; пустые строки пропускать
    #   первая непустая строка — заголовок с ключом "dataset", иначе ValueError
    #   schema_version из заголовка != SCHEMA_VERSION -> ValueError
    #   строка, которая не разбирается как JSON-объект -> ValueError, в тексте ошибки "line N" (N — 1-based номер строки файла)
    #   число кейсов не совпало с num_cases или версия пересчитанного набора не совпала с header["version"]
    #       -> DatasetIntegrityError (файл правили руками или он повреждён)
    ...


@dataclass(frozen=True)
class DatasetDiff:
    added: tuple[str, ...] = ()                                   # case_id, которых не было в старой версии
    removed: tuple[str, ...] = ()                                 # case_id, которых нет в новой версии
    changed: Mapping[str, tuple[str, ...]] = field(default_factory=dict)   # case_id -> имена изменённых полей
    unchanged: int = 0

    @property
    def is_empty(self) -> bool:
        return not (self.added or self.removed or self.changed)

    def to_dict(self) -> dict[str, Any]:
        return {"added": list(self.added), "removed": list(self.removed),
                "changed": {k: list(v) for k, v in self.changed.items()}, "unchanged": self.unchanged}


def diff_datasets(old: EvalDataset, new: EvalDataset) -> DatasetDiff:
    # TODO: сравнить два набора по case_id.
    #   added / removed — отсортированные кортежи case_id
    #   changed — для общих case_id, у которых case.to_dict() различается: {case_id: имена ключей to_dict(), значения которых
    #             различаются, в алфавитном порядке}; ключи словаря отсортированы по case_id
    #   unchanged — число общих case_id без изменений
    ...


@dataclass(frozen=True)
class ChangelogEntry:
    version: str
    parent_version: str = ""                  # "" у первой версии набора
    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    changed: tuple[str, ...] = ()
    message: str = ""
    author: str = ""
    created_at: str = ""                      # ISO-строка, подставляет вызывающий код

    def to_dict(self) -> dict[str, Any]:
        return {"version": self.version, "parent_version": self.parent_version, "added": list(self.added),
                "removed": list(self.removed), "changed": list(self.changed), "message": self.message,
                "author": self.author, "created_at": self.created_at}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ChangelogEntry":
        return cls(raw["version"], raw.get("parent_version", ""), tuple(raw.get("added", ())),
                   tuple(raw.get("removed", ())), tuple(raw.get("changed", ())), raw.get("message", ""),
                   raw.get("author", ""), raw.get("created_at", ""))


class DatasetStore:
    """Хранилище версий на диске: <root>/<name>/<version>.jsonl и <root>/<name>/CHANGELOG.jsonl."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def _dir(self, name: str) -> Path:
        # TODO: name должно соответствовать NAME_PATTERN (иначе ValueError) -> вернуть self.root / name
        ...

    def changelog(self, name: str) -> list[ChangelogEntry]:
        # TODO: записи из <root>/<name>/CHANGELOG.jsonl по порядку строк; файла нет -> []; пустые строки пропускать
        ...

    def versions(self, name: str) -> list[str]:
        # TODO: версии из changelog в порядке первого появления, без повторов
        ...

    def save(self, dataset: EvalDataset, *, message: str = "", author: str = "", created_at: str = "") -> ChangelogEntry:
        # TODO: 1. parent = версия последней записи changelog (или "", если записей нет)
        #       2. если parent == dataset.version -> вернуть последнюю запись, ничего не записывая (идемпотентность)
        #       3. old = загруженная parent-версия (или пустой EvalDataset с тем же именем); diff = diff_datasets(old, dataset)
        #       4. файл <version>.jsonl записать через save_jsonl, ТОЛЬКО если его ещё нет (существующий файл версии не трогаем)
        #       5. дописать в CHANGELOG.jsonl одну строку json.dumps(entry.to_dict(), ensure_ascii=False, sort_keys=True)
        #          (changed в записи — отсортированные case_id из diff.changed)
        #       6. вернуть ChangelogEntry
        ...

    def load(self, name: str, version: str | None = None) -> EvalDataset:
        # TODO: version=None -> версия последней записи changelog; записей нет -> FileNotFoundError
        #       version не соответствует VERSION_PATTERN -> ValueError (защита от выхода за пределы папки)
        #       файла версии нет -> FileNotFoundError
        #       прочитать load_jsonl; версия загруженного набора != запрошенной -> DatasetIntegrityError
        ...


# ---------------------------------------------------------------------------
# Часть 2. Источники кейсов: обезличивание, инциденты, golden set курса 2, устаревание
# ---------------------------------------------------------------------------


class TextSanitizer(Protocol):
    """Минимальный контракт обезличивателя. PIISanitizer из app/ingestion/pii_sanitizer.py (курс 3) ему соответствует:
    sanitize(text, mode) возвращает (очищенный текст, найденные совпадения), у совпадения есть атрибут pii_type."""

    def sanitize(self, text: str, mode: str = "mask") -> tuple[str, Sequence[Any]]: ...


def sanitize_case(case: EvalCase, sanitizer: TextSanitizer, *, mode: str = "mask") -> EvalCase:
    # TODO: обезличить input и reference_answer (пустой reference_answer не отправлять в санитайзер):
    #       sanitizer.sanitize(text, mode) -> (text, matches); считать совпадения по match.pii_type
    #       метаданные: если что-то найдено — metadata["pii_redacted"] = {тип: число} (ключи по алфавиту); если уже было
    #       "pii_redacted", числа складываются по типам. Ничего не найдено -> metadata не менять
    #       case_id, теги, срезы, критерии и прочее не меняются; исходный case не мутируется (dataclasses.replace)
    #       Исключение санитайзера пробрасывать: кейс с необезличенным текстом не должен «проскочить» молча.
    #       Если input стал пустым (mode="remove") — ValueError выбросит сам EvalCase
    ...


@dataclass(frozen=True)
class IncidentReport:
    ticket_id: str                              # номер тикета: "SUP-4821"
    user_message: str                           # что написал клиент
    expected_answer: str = ""                   # как следовало ответить
    bad_answer: str = ""                        # что ассистент ответил на самом деле
    root_cause: str = ""
    severity: str = "medium"                    # одно из SEVERITIES
    intent: str = ""
    criteria: tuple[Criterion, ...] = ()
    reference_contexts: tuple[str, ...] = ()


def incident_to_case(incident: IncidentReport, *, sanitizer: TextSanitizer | None = None, mode: str = "mask") -> EvalCase:
    # TODO: ticket_id пустой -> ValueError; severity не из SEVERITIES -> ValueError;
    #       нет ни expected_answer (после strip), ни criteria -> ValueError (без ожидания кейс ничего не проверяет)
    # TODO: если sanitizer задан — обезличить user_message, expected_answer, bad_answer и root_cause ДО создания кейса
    #       (необезличенный текст не должен попасть в объект); непустые поля отправлять в sanitizer по одному
    # TODO: case_id = "inc-" + ticket_id.strip().lower(); input = user_message; reference_answer = expected_answer;
    #       reference_contexts и criteria берутся из инцидента; tags = ("incident", f"severity:{severity}");
    #       slices = {"intent": intent} только если intent непустой
    #       metadata: "source": "incident", "ticket_id": ticket_id.strip(); "root_cause" и "known_bad_answer" (bad_answer)
    #       — только если непусты; "pii_redacted" ({тип: число}, ключи по алфавиту) — только если что-то найдено
    ...


def missing_incident_cases(closed_ticket_ids: Iterable[str], dataset: EvalDataset) -> list[str]:
    # TODO: тикеты, для которых в наборе нет кейса-инцидента (metadata["source"] == "incident" и совпадающий
    #       metadata["ticket_id"]). Сравнение без учёта регистра и пробелов по краям. Вернуть уникальные
    #       тикеты в виде strip-строк, отсортированные; пустые строки игнорировать. Это проверка «тикет нельзя закрыть без кейса»
    ...


def import_golden(
    records: Iterable[GoldenRecord],
    *,
    criteria: Iterable[Criterion] = (),
    extra_tags: Iterable[str] = ("golden",),
) -> tuple[EvalCase, ...]:
    # TODO: каждую запись превратить через from_golden_record(record, criteria=criteria) и добавить к тегам кейса extra_tags
    #       (дубликаты тегов убираются, порядок: сначала теги записи, потом extra_tags)
    #       два кейса с одинаковым case_id (одинаковый вопрос) -> ValueError("duplicate case_id: ...")
    #       исходные записи не менять; порядок результата — как порядок записей
    ...


def find_stale(dataset: EvalDataset, *, today: date, max_age_days: int) -> list[str]:
    # TODO: case_id кейсов, которые пора пересматривать. Дата последнего пересмотра — metadata["reviewed_at"],
    #       строка ISO: берутся первые 10 символов (YYYY-MM-DD), разбор через date.fromisoformat.
    #       Нет ключа или дата не разбирается -> кейс считается устаревшим. Устарел, если (today - reviewed).days > max_age_days
    #       (ровно max_age_days — ещё не устарел; дата в будущем — не устарел). max_age_days < 0 -> ValueError
    #       Результат — отсортированный список case_id
    ...
