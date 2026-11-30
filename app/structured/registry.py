from __future__ import annotations

import copy
import hashlib
import json
import re
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Iterable, Mapping, NamedTuple, Sequence

__all__ = [
    "ChangeKind",
    "Change",
    "CompatReport",
    "Version",
    "parse_version",
    "bump_between",
    "diff_schemas",
    "canonical_schema",
    "contract_fingerprint",
    "RegisteredVersion",
    "StoredResult",
    "MigrationStep",
    "MigrationResult",
    "FailedRecord",
    "BatchMigration",
    "SchemaRegistry",
    "VersionConflictError",
    "IncompatibleChangeError",
    "UnknownVersionError",
    "MigrationError",
    "split_contract_id",
    "validate_against_schema",
    "rename_field",
    "add_field",
    "drop_field",
    "compose",
]


# --------------------------------------------------------------------------
# Типы и исключения (готово, не менять)
# --------------------------------------------------------------------------


class ChangeKind(str, Enum):
    FIELD_ADDED_REQUIRED = "field_added_required"
    FIELD_ADDED_OPTIONAL = "field_added_optional"
    FIELD_REMOVED_REQUIRED = "field_removed_required"
    FIELD_REMOVED_OPTIONAL = "field_removed_optional"
    BECAME_REQUIRED = "became_required"
    BECAME_OPTIONAL = "became_optional"
    TYPE_WIDENED = "type_widened"
    TYPE_NARROWED = "type_narrowed"
    TYPE_CHANGED = "type_changed"
    ENUM_VALUE_ADDED = "enum_value_added"
    ENUM_VALUE_REMOVED = "enum_value_removed"
    ADDITIONAL_PROPERTIES_OPENED = "additional_properties_opened"
    ADDITIONAL_PROPERTIES_CLOSED = "additional_properties_closed"
    DESCRIPTION_CHANGED = "description_changed"


@dataclass(frozen=True)
class Change:
    path: str            # "$.amount_net", "$.counterparty.name"; для всей схемы — "$"
    kind: ChangeKind
    message: str
    backward: bool       # новая схема принимает данные, записанные по старой
    forward: bool        # старая схема принимает данные, записанные по новой


@dataclass(frozen=True)
class CompatReport:
    changes: tuple[Change, ...] = ()

    @property
    def backward(self) -> bool:
        # TODO: True, если ВСЕ изменения обратно совместимы (пустой список -> True)
        ...

    @property
    def forward(self) -> bool:
        # TODO: True, если ВСЕ изменения прямо совместимы
        ...

    @property
    def level(self) -> str:
        # TODO: "full" (обе), "backward" (только обратная), "forward" (только прямая),
        #       "breaking" (ни одной)
        ...

    @property
    def required_bump(self) -> str:
        # TODO: "none" — изменений нет; "patch" — только DESCRIPTION_CHANGED;
        #       "minor" — изменения есть, но схема обратно совместима;
        #       "major" — обратная совместимость нарушена
        ...

    def blocking(self, direction: str) -> tuple[Change, ...]:
        # TODO: изменения, нарушающие совместимость. direction: "backward" | "forward" | "both"
        #       (both — нарушающие хотя бы одно направление). Иное значение -> ValueError
        ...


class Version(NamedTuple):
    major: int
    minor: int
    patch: int


class VersionConflictError(ValueError):
    """Версия уже зарегистрирована или не больше последней (готово)."""


class IncompatibleChangeError(ValueError):
    """Номер версии не соответствует характеру изменений (готово)."""

    def __init__(self, message: str, report: CompatReport, required: str, actual: str) -> None:
        super().__init__(message)
        self.report = report
        self.required = required
        self.actual = actual


class UnknownVersionError(LookupError):
    """Контракт или версия не найдены в реестре (готово)."""


class MigrationError(Exception):
    """Миграция невозможна или результат не прошёл проверку (готово)."""


@dataclass(frozen=True, eq=False)
class RegisteredVersion:
    name: str
    version: str
    schema: dict[str, Any]
    prompt_version: str
    compat: CompatReport | None = None   # отчёт относительно предыдущей версии; у первой — None

    @property
    def contract_id(self) -> str:
        return f"{self.name}@{self.version}"

    @property
    def fingerprint(self) -> str:
        return contract_fingerprint(self.schema, self.prompt_version)


@dataclass(frozen=True)
class StoredResult:
    """Сохранённый результат извлечения: данные и контракт, по которому они получены."""

    contract_id: str
    data: dict[str, Any]


MigrationFn = Callable[[dict[str, Any]], dict[str, Any]]


@dataclass(frozen=True)
class MigrationStep:
    from_version: str
    to_version: str
    migration: MigrationFn | None   # None — шаг без изменений данных


@dataclass(frozen=True)
class MigrationResult:
    data: dict[str, Any]
    from_version: str
    to_version: str
    steps: tuple[str, ...]   # версии на пути данных, включая первую и последнюю: ("1.0", "1.1", "2.0")


@dataclass(frozen=True)
class FailedRecord:
    index: int
    contract_id: str
    error: str


@dataclass(frozen=True)
class BatchMigration:
    migrated: tuple[StoredResult, ...]   # все успешные, включая уже актуальные; порядок как на входе
    failed: tuple[FailedRecord, ...]
    unchanged: int                       # сколько записей уже были на целевой версии


# --------------------------------------------------------------------------
# Работа с JSON Schema (готово, не менять)
# --------------------------------------------------------------------------


def _resolve(schema: Mapping[str, Any], root: Mapping[str, Any]) -> dict[str, Any]:
    """Раскрывает локальные $ref вида '#/$defs/Name'; соседние ключи ($ref + description) сохраняются."""
    current = dict(schema)
    for _ in range(20):
        ref = current.get("$ref")
        if not isinstance(ref, str):
            break
        target: Any = root
        for part in ref.removeprefix("#/").split("/"):
            target = target[part]
        rest = {k: v for k, v in current.items() if k != "$ref"}
        current = {**target, **rest}
    return current


def _json_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    return "object"


def _types(schema: Mapping[str, Any], root: Mapping[str, Any]) -> set[str]:
    """Множество JSON-типов, которые принимает схема (anyOf/oneOf объединяются)."""
    s = _resolve(schema, root)
    out: set[str] = set()
    for key in ("anyOf", "oneOf"):
        for sub in s.get(key, []):
            out |= _types(sub, root)
    t = s.get("type")
    if isinstance(t, str):
        out.add(t)
    elif isinstance(t, list):
        out.update(t)
    if not t:
        if "enum" in s:
            out.update(_json_type(v) for v in s["enum"])
        elif "const" in s:
            out.add(_json_type(s["const"]))
    return out


def _enum(schema: Mapping[str, Any], root: Mapping[str, Any]) -> frozenset[Any] | None:
    """Допустимые значения закрытого enum/const или None, если значения не ограничены."""
    s = _resolve(schema, root)
    if "enum" in s:
        return frozenset(s["enum"])
    if "const" in s:
        return frozenset([s["const"]])
    values: set[Any] = set()
    found = False
    for key in ("anyOf", "oneOf"):
        for branch in s.get(key, []):
            if _types(branch, root) == {"null"}:
                continue
            sub = _enum(branch, root)
            if sub is None:
                return None
            values |= sub
            found = True
    return frozenset(values) if found else None


def _covers(wide: set[str], narrow: set[str]) -> bool:
    """wide принимает все типы narrow (integer входит в number)."""
    return all(t in wide or (t == "integer" and "number" in wide) for t in narrow)


def _as_object(schema: Mapping[str, Any], root: Mapping[str, Any]) -> dict[str, Any] | None:
    """Схема вложенного объекта (с учётом $ref и Optional[Obj]) или None."""
    s = _resolve(schema, root)
    if "properties" in s:
        return s
    for key in ("anyOf", "oneOf"):
        for sub in s.get(key, []):
            r = _resolve(sub, root)
            if "properties" in r:
                return r
    return None


def split_contract_id(contract_id: str) -> tuple[str, str]:
    """'document_extraction@2.0' -> ('document_extraction', '2.0')."""
    name, sep, version = contract_id.rpartition("@")
    if not sep or not name or not version:
        raise ValueError(f"contract_id должен иметь вид name@version: {contract_id!r}")
    return name, version


def validate_against_schema(data: Any, schema: Mapping[str, Any]) -> list[str]:
    """Лёгкая проверка объекта верхнего уровня: required, лишние поля, типы, enum.
    Нужна, чтобы проверить результат миграции без Pydantic-модели нужной версии."""
    if not isinstance(data, dict):
        return ["$: ожидался объект"]
    errors: list[str] = []
    props = schema.get("properties", {})
    for name in schema.get("required", []):
        if name not in data:
            errors.append(f"$.{name}: отсутствует обязательное поле")
    closed = schema.get("additionalProperties") is False
    for key, value in data.items():
        if key not in props:
            if closed:
                errors.append(f"$.{key}: лишнее поле")
            continue
        types = _types(props[key], schema)
        actual = _json_type(value)
        if types and actual not in types and not (actual == "integer" and "number" in types):
            errors.append(f"$.{key}: тип {actual} не входит в {sorted(types)}")
            continue
        allowed = _enum(props[key], schema)
        if allowed is not None and value is not None and not any(value == a for a in allowed):
            errors.append(f"$.{key}: значение {value!r} вне enum")
    return errors


# --------------------------------------------------------------------------
# Шаги миграции (готово, не менять)
# --------------------------------------------------------------------------


def rename_field(old: str, new: str) -> MigrationFn:
    """Переименовать поле с сохранением позиции; если old нет — данные не меняются."""

    def _step(data: dict[str, Any]) -> dict[str, Any]:
        return {(new if k == old else k): v for k, v in data.items()}

    return _step


def add_field(name: str, default: Any) -> MigrationFn:
    """Добавить поле со значением по умолчанию, если его ещё нет."""

    def _step(data: dict[str, Any]) -> dict[str, Any]:
        if name in data:
            return dict(data)
        return {**data, name: copy.deepcopy(default)}

    return _step


def drop_field(name: str) -> MigrationFn:
    def _step(data: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in data.items() if k != name}

    return _step


def compose(*steps: MigrationFn) -> MigrationFn:
    def _step(data: dict[str, Any]) -> dict[str, Any]:
        for fn in steps:
            data = fn(data)
        return data

    return _step


# --------------------------------------------------------------------------
# Версии — ВАШЕ ЗАДАНИЕ
# --------------------------------------------------------------------------

_VERSION_RE = re.compile(r"^(\d+)\.(\d+)(?:\.(\d+))?$")
_BUMP_RANK = {"none": 0, "patch": 1, "minor": 2, "major": 3}


def parse_version(text: str) -> Version:
    # TODO: "MAJOR.MINOR" или "MAJOR.MINOR.PATCH" -> Version (patch по умолчанию 0).
    #       Иной формат ("v1", "1", "1.0-beta", "", не строка) -> ValueError. Используйте _VERSION_RE
    ...


def bump_between(old: str, new: str) -> str:
    # TODO: какой компонент вырос: "major" | "minor" | "patch".
    #       new <= old -> ValueError. 1.0 -> 1.1 = "minor", 1.1 -> 2.0 = "major", 1.0 -> 1.0.1 = "patch"
    ...


# --------------------------------------------------------------------------
# Сравнение схем — ВАШЕ ЗАДАНИЕ
# --------------------------------------------------------------------------


def diff_schemas(old: Mapping[str, Any], new: Mapping[str, Any]) -> CompatReport:
    # TODO: сравнить две JSON Schema (объекты верхнего уровня) и вернуть CompatReport.
    #       Вызвать _diff_object(old, new, old, new, "$", changes), затем отсортировать
    #       изменения по (path, kind.value) — порядок должен быть детерминированным.
    #       Таблицу «изменение -> backward/forward» см. в тексте урока (шаг 2).
    ...


def _diff_object(
    old_obj: Mapping[str, Any],
    new_obj: Mapping[str, Any],
    old_root: Mapping[str, Any],
    new_root: Mapping[str, Any],
    path: str,
    out: list[Change],
) -> None:
    # TODO: 1. additionalProperties: closed = (значение is False). Закрытая -> открытая и обратно
    #          дают ADDITIONAL_PROPERTIES_OPENED / _CLOSED (путь — path).
    #       2. Поля только в старой схеме: FIELD_REMOVED_REQUIRED / _OPTIONAL.
    #          backward = «новая схема НЕ закрыта» (старые данные содержат это поле);
    #          forward: удалили обязательное -> False, необязательное -> True.
    #       3. Поля только в новой схеме: FIELD_ADDED_REQUIRED / _OPTIONAL.
    #          forward = «старая схема НЕ закрыта» (новые данные содержат это поле);
    #          backward: обязательное -> False, необязательное -> True.
    #       4. Общие поля (путь f"{path}.{name}"):
    #          required <-> optional (BECAME_REQUIRED / BECAME_OPTIONAL);
    #          тип через _types и _covers (TYPE_WIDENED / TYPE_NARROWED / TYPE_CHANGED);
    #          enum через _enum (ENUM_VALUE_ADDED / ENUM_VALUE_REMOVED; сравнивайте и «был enum -> нет»);
    #          description (DESCRIPTION_CHANGED, backward=forward=True);
    #          рекурсия во вложенные объекты через _as_object.
    ...


# --------------------------------------------------------------------------
# Отпечаток контракта — ВАШЕ ЗАДАНИЕ
# --------------------------------------------------------------------------


def canonical_schema(value: Any, *, keep_order: bool = False) -> Any:
    # TODO: каноническая форма схемы для хеширования (возвращает новые объекты, вход не меняется).
    #       - ключи объектов сортируются, КРОМЕ содержимого "properties": порядок полей
    #         влияет на генерацию (урок 2.4), поэтому перестановка полей должна менять отпечаток
    #         (keep_order=True передаётся при обходе значения ключа "properties");
    #       - списки "required" сортируются (порядок в них не значим);
    #       - остальные списки (enum, anyOf) сохраняют порядок, элементы канонизируются.
    ...


def contract_fingerprint(schema: Mapping[str, Any], prompt_version: str) -> str:
    # TODO: sha256 от компактного JSON (ensure_ascii=False, separators=(",", ":"))
    #       словаря {"schema": canonical_schema(schema), "prompt_version": prompt_version};
    #       вернуть первые 16 hex-символов. Одна пара (схема, версия промпта) -> один отпечаток
    #       независимо от порядка ключей; изменение description, enum, порядка полей
    #       или версии промпта -> другой отпечаток.
    ...


# --------------------------------------------------------------------------
# Реестр версий — ВАШЕ ЗАДАНИЕ
# --------------------------------------------------------------------------


class SchemaRegistry:
    """Реестр версий контрактов ответа модели. Не путать с app/routing/registry.py:
    тот хранит каталог LLM-моделей, этот — версии схем ответа."""

    def __init__(self) -> None:
        self._versions: dict[str, dict[str, RegisteredVersion]] = {}
        self._migrations: dict[tuple[str, str, str], MigrationFn] = {}

    def register(
        self,
        name: str,
        version: str,
        schema: Any,
        *,
        prompt_version: str,
    ) -> RegisteredVersion:
        # TODO: 1. name, prompt_version — непустые строки, иначе ValueError; version — через parse_version.
        #       2. schema: подкласс pydantic.BaseModel -> model_json_schema(); dict -> глубокая копия;
        #          иное -> TypeError.
        #       3. Версия уже есть или не больше последней -> VersionConflictError.
        #       4. Если есть предыдущая версия: report = diff_schemas(prev.schema, schema);
        #          required = report.required_bump; actual = bump_between(prev.version, version).
        #          Ранг actual ниже ранга required (_BUMP_RANK) -> IncompatibleChangeError.
        #          Рост major допустим всегда.
        #       5. Сохранить RegisteredVersion(compat=report или None для первой версии) и вернуть его.
        ...

    def get(self, name: str, version: str) -> RegisteredVersion:
        # TODO: контракта или версии нет -> UnknownVersionError
        ...

    def latest(self, name: str) -> RegisteredVersion:
        # TODO: максимальная версия по parse_version (а не по строке: "1.10" > "1.9");
        #       контракта нет -> UnknownVersionError
        ...

    def versions(self, name: str) -> list[str]:
        # TODO: версии контракта по возрастанию (по parse_version); контракта нет -> []
        ...

    def add_migration(self, name: str, from_version: str, to_version: str, fn: MigrationFn) -> None:
        # TODO: обе версии должны быть зарегистрированы (иначе UnknownVersionError)
        #       и идти ПОДРЯД в versions(name) (иначе ValueError). Сохранить в self._migrations.
        ...

    def plan(self, name: str, from_version: str, to_version: str) -> list[MigrationStep]:
        # TODO: цепочка шагов между соседними версиями от from до to.
        #       from == to -> []. from > to (откат) -> MigrationError.
        #       Для шага берётся зарегистрированная миграция; если её нет, но версия to обратно
        #       совместима с from (compat.backward) — шаг с migration=None; иначе MigrationError
        #       с указанием пары версий. Неизвестная версия -> UnknownVersionError.
        ...

    def migrate(
        self, name: str, data: Mapping[str, Any], from_version: str, to_version: str
    ) -> MigrationResult:
        # TODO: выполнить plan, применяя миграции к ГЛУБОКОЙ копии data (вход не меняется).
        #       После последнего шага проверить результат validate_against_schema по схеме to_version;
        #       ошибки -> MigrationError с перечислением. from == to — вернуть копию и steps=(from,)
        #       без проверки схемы. steps — все версии по пути, включая начальную и конечную.
        ...

    def migrate_records(
        self, name: str, records: Sequence[StoredResult], to_version: str
    ) -> BatchMigration:
        # TODO: для каждой записи: split_contract_id; чужое имя, неизвестная версия, откат или
        #       ошибка миграции -> FailedRecord (остальные записи обрабатываются дальше).
        #       Записи на целевой версии попадают в migrated без изменений и увеличивают unchanged.
        #       Успешно мигрированные -> StoredResult(contract_id целевой версии, новые данные).
        ...

    def blocked_consumers(
        self, name: str, producer_version: str, consumer_versions: Iterable[str]
    ) -> list[str]:
        # TODO: безопасен ли выпуск версии продюсера: каждый потребитель на версии c должен уметь
        #       прочитать данные продюсера. Для c: diff_schemas(schema(c), schema(producer)).forward.
        #       Вернуть версии потребителей, которые НЕ смогут прочитать (в порядке входа).
        #       Неизвестная версия -> UnknownVersionError.
        ...
