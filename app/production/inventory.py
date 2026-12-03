from __future__ import annotations

import ast
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

__all__ = [
    "KIND_RETRY",
    "KIND_CACHE",
    "KIND_TIMEOUT",
    "KINDS",
    "DEFAULT_MULTIPLIER_LIMIT",
    "InventoryError",
    "Mechanism",
    "Component",
    "DuplicateGroup",
    "CascadeReport",
    "layer_of",
    "kinds_of_name",
    "default_scope",
    "module_name",
    "find_number",
    "scan_module",
    "scan_package",
    "component_from_dict",
    "load_declared",
    "merge_inventories",
    "find_duplicates",
    "retry_multiplier",
    "cascade_report",
    "check_retry_multiplication",
    "STAGING_REQUEST_PATH",
    "STAGING_DECLARED",
]

KIND_RETRY = "retry"
KIND_CACHE = "cache"
KIND_TIMEOUT = "timeout"
KINDS = (KIND_RETRY, KIND_CACHE, KIND_TIMEOUT)

# Сколько вызовов LLM на один запрос пользователя допускаем в худшем случае
# (первая попытка плюс не больше трёх повторов на всю цепочку слоёв).
DEFAULT_MULTIPLIER_LIMIT = 4

# Пакеты app/*, через которые проходит интерактивный запрос. Остальные пакеты
# (ingestion, flywheel, evaluation...) живут вне пути запроса: их ретраи и таймауты
# не умножаются с ретраями слоёв запроса.
_REQUEST_PATH_PACKAGES = frozenset(
    {"api", "rag", "context", "routing", "structured", "cache", "agents", "reliability", "llm", "scaling"}
)

# Человекочитаемое имя слоя по имени пакета (курс, в котором слой построен).
_LAYER_BY_PACKAGE = {
    "api": "API (курс 1)",
    "rag": "RAG (курс 2)",
    "ingestion": "Ingestion (курс 3)",
    "context": "Context (курс 4)",
    "routing": "Routing (курс 5)",
    "structured": "Structured output (курс 6)",
    "economics": "Economics (курс 6)",
    "cache": "Cache (курс 6)",
    "agents": "Agents (курс 7)",
    "evaluation": "Evaluation (курс 8)",
    "hitl": "HITL (курс 8)",
    "flywheel": "Flywheel (курс 8)",
    "observability": "Observability (курс 8)",
    "reliability": "Reliability (курс 9)",
    "llm": "Inference (курс 9)",
    "scaling": "Deployment + Scaling (курс 10)",
    "production": "Production (курс 11)",
}

# По каким именам искать числа механизма: константы модуля (по приоритету)
# и имена параметров/полей с значением по умолчанию.
_NUMBER_SOURCES = {
    KIND_RETRY: (("DEFAULT_MAX_ATTEMPTS", "MAX_ATTEMPTS"), ("max_attempts",)),
    KIND_CACHE: (("DEFAULT_TTL_S", "TTL_S"), ("ttl_s",)),
    KIND_TIMEOUT: (("DEFAULT_TIMEOUT_S", "TIMEOUT_S"), ("timeout_s",)),
}

_NAME_KEYWORDS = {
    KIND_RETRY: ("retry", "backoff"),
    KIND_CACHE: ("cache",),
    KIND_TIMEOUT: ("timeout", "deadline"),
}


class InventoryError(ValueError):
    """Инвентарь нельзя построить или использовать: сообщение называет модуль или ключ."""


@dataclass(frozen=True)
class Mechanism:
    kind: str                       # KIND_RETRY / KIND_CACHE / KIND_TIMEOUT
    name: str                       # класс или функция, в которой живёт механизм
    scope: str                      # что именно механизм защищает; один scope у двух модулей = дубль
    attempts: int | None = None     # для retry: всего попыток вместе с первой
    ttl_s: float | None = None      # для cache
    timeout_s: float | None = None  # для timeout
    budget_id: str | None = None    # общий бюджет повторов: слои с одним budget_id не умножаются

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"unknown kind: {self.kind!r}")
        if not self.name or not self.scope:
            raise ValueError("name and scope must be non-empty")
        if self.attempts is not None and (
            isinstance(self.attempts, bool) or not isinstance(self.attempts, int) or self.attempts < 1
        ):
            raise ValueError("attempts must be an int >= 1")
        for label, value in (("ttl_s", self.ttl_s), ("timeout_s", self.timeout_s)):
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError(f"{label} must be finite and > 0")


@dataclass(frozen=True)
class Component:
    module: str                     # например "app.routing.retry"
    layer: str                      # результат layer_of(module)
    responsibility: str             # первая строка docstring модуля или ""
    mechanisms: tuple[Mechanism, ...] = ()

    def __post_init__(self) -> None:
        kinds = [m.kind for m in self.mechanisms]
        if len(set(kinds)) != len(kinds):
            raise ValueError(f"{self.module}: at most one mechanism of each kind")

    def mechanism(self, kind: str) -> Mechanism | None:
        for m in self.mechanisms:
            if m.kind == kind:
                return m
        return None


@dataclass(frozen=True)
class DuplicateGroup:
    kind: str
    scope: str
    modules: tuple[str, ...]        # отсортированы, не меньше двух


@dataclass(frozen=True)
class CascadeReport:
    path: tuple[str, ...]
    factors: tuple[tuple[str, int], ...]   # (метка, попыток): модуль или "budget:<id>"
    multiplier: int                        # во сколько раз один запрос умножается в худшем случае


# ---------------------------------------------------------------- готовые помощники


def layer_of(module: str) -> str:
    parts = module.split(".")
    package = parts[1] if len(parts) >= 2 else parts[0]
    return _LAYER_BY_PACKAGE.get(package, package)


def kinds_of_name(name: str) -> tuple[str, ...]:
    """Какие механизмы подсказывает имя класса или функции (порядок: retry, cache, timeout)."""
    low = name.lower()
    return tuple(k for k in KINDS if any(word in low for word in _NAME_KEYWORDS[k]))


def default_scope(kind: str, module: str) -> str:
    """Что защищает механизм по умолчанию. Один scope у двух модулей — кандидат в дубли."""
    parts = module.split(".")
    package = parts[1] if len(parts) >= 2 else parts[0]
    stem = parts[-1]
    if kind == KIND_CACHE:
        if "semantic" in stem or "response" in stem:
            return "response"
        if any(word in stem for word in ("prefix", "kv", "prompt")):
            return "prefix"
        return f"local:{module}"
    base = "llm_call" if kind == KIND_RETRY else "request"
    return base if package in _REQUEST_PATH_PACKAGES else f"offline:{package}"


def module_name(path: Path, root: Path) -> str:
    """app/routing/retry.py относительно root -> "app.routing.retry"."""
    rel = path.resolve().relative_to(root.resolve()).with_suffix("")
    return ".".join(rel.parts)


# ---------------------------------------------------------------- упражнение 1: сбор инвентаря


def find_number(tree: ast.AST, const_names: Sequence[str], param_names: Sequence[str]) -> int | float | None:
    """Число по умолчанию для механизма или None.

    # TODO: 1. Просмотреть присваивания верхнего уровня модуля (tree.body: ast.Assign и ast.AnnAssign)
    #          к имени из const_names. Приоритет у имени, стоящего раньше в const_names.
    #          Значение — ast.Constant с int или float (bool не считается); иначе пропустить.
    #       2. Если не нашли — обойти дерево через ast.walk(tree) и вернуть первое значение по умолчанию
    #          у имени из param_names: аннотированное поле класса (ast.AnnAssign с ast.Name в target),
    #          параметр функции (ast.FunctionDef / ast.AsyncFunctionDef: args.defaults относится
    #          к последним позиционным параметрам posonlyargs + args, kw_defaults — к kwonlyargs,
    #          элемент kw_defaults может быть None).
    #       3. Ничего не нашли — None.
    """
    ...


def scan_module(source: str, module: str) -> Component:
    """Статический разбор одного модуля без импорта.

    # TODO: 1. ast.parse(source); SyntaxError -> InventoryError, в сообщении имя модуля.
    #       2. responsibility — первая непустая строка ast.get_docstring(tree) без пробелов по краям, иначе "".
    #       3. Определения верхнего уровня (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef в tree.body)
    #          в порядке исходника. Для каждого вида из KINDS механизм создаёт ПЕРВОЕ определение,
    #          у которого kind входит в kinds_of_name(name). Одно определение может дать несколько видов.
    #       4. Числа: find_number(tree, *_NUMBER_SOURCES[kind]). Для retry attempts — только если число
    #          целое (int), иначе None; для cache — ttl_s, для timeout — timeout_s (float).
    #          Значение <= 0 считать неизвестным (None).
    #       5. scope = default_scope(kind, module), name = имя определения.
    #       6. layer = layer_of(module). Порядок mechanisms — как в KINDS.
    """
    ...


def scan_package(root: Path, package: str = "app") -> list[Component]:
    """Инвентарь всех модулей пакета package, лежащего в папке root.

    # TODO: найти root / package / **/*.py, пропустить __init__.py и всё внутри __pycache__,
    #       отсортировать по posix-пути, прочитать как utf-8, имя модуля — module_name(path, root),
    #       собрать scan_module. Отсутствующая папка пакета -> InventoryError.
    """
    ...


def component_from_dict(raw: Mapping[str, Any]) -> Component:
    """Декларативное описание компонента.

    Формат: {"module": "app.routing.retry", "responsibility": "...",   # responsibility необязателен
             "mechanisms": [{"kind": "retry", "name": "RetryPolicy", "attempts": 3,
                             "budget_id": "provider"}]}               # scope, attempts, ttl_s,
                                                                      # timeout_s, budget_id необязательны
    # TODO: обязательные ключи module, а в механизме kind и name; нет ключа -> InventoryError с именем ключа.
    #       Неизвестный kind -> InventoryError. scope по умолчанию — default_scope(kind, module).
    #       ValueError из конструкторов Mechanism/Component (плохое число, два механизма одного вида)
    #       превратить в InventoryError, сохранив текст. layer = layer_of(module).
    """
    ...


def load_declared(raw: Sequence[Mapping[str, Any]]) -> list[Component]:
    """Список описаний -> компоненты в том же порядке.

    # TODO: повтор одного модуля в списке -> InventoryError с именем модуля.
    """
    ...


def merge_inventories(scanned: Sequence[Component], declared: Sequence[Component]) -> list[Component]:
    """Сливает факты из кода и декларацию команды.

    # TODO: результат отсортирован по module. Модуль только в одном списке — берётся как есть.
    #       Модуль в обоих: механизм вида K из declared заменяет механизм вида K из scanned,
    #       механизмы других видов остаются от scanned; responsibility берётся из declared, если она
    #       непустая, иначе из scanned. Повтор модуля внутри одного из списков -> InventoryError.
    """
    ...


# ---------------------------------------------------------------- упражнение 2: дубли и каскад


def find_duplicates(components: Sequence[Component]) -> list[DuplicateGroup]:
    """Механизмы одного вида с одним scope в разных модулях.

    # TODO: сгруппировать механизмы по (kind, scope); оставить группы, где не меньше двух разных модулей.
    #       modules — отсортированный кортеж. Результат отсортирован по (kind, scope).
    """
    ...


def retry_multiplier(attempts: Sequence[int]) -> int:
    """Произведение попыток вложенных слоёв: 3 * 3 * 3 = 27.

    # TODO: пустая последовательность -> 1. Элемент не int, bool или < 1 -> ValueError.
    """
    ...


def cascade_report(components: Sequence[Component], path: Sequence[str]) -> CascadeReport:
    """Мультипликатор ретраев на пути запроса: модули перечислены снаружи внутрь.

    # TODO: 1. Модуль из path, которого нет в components -> InventoryError с именем модуля.
    #       2. Модуль без механизма retry пропускается.
    #       3. У retry без attempts (None) -> InventoryError с именем модуля: неизвестный фактор
    #          нельзя молча считать единицей.
    #       4. Слои с одинаковым непустым budget_id делят общий бюджет повторов: они дают ОДИН фактор
    #          budget:<id> со значением max(attempts) группы. Остальные дают фактор по своему модулю.
    #          Фактор budget:<id> стоит там, где встретился первый модуль группы.
    #       5. multiplier = retry_multiplier(значения факторов); path и factors — кортежи.
    """
    ...


def check_retry_multiplication(
    components: Sequence[Component],
    path: Sequence[str],
    limit: int = DEFAULT_MULTIPLIER_LIMIT,
) -> list[str]:
    """Список проблем (пустой, если мультипликатор не больше limit).

    # TODO: limit < 1 -> ValueError. Если cascade_report(...).multiplier > limit — одна строка вида
    #       "retry cascade: 27x LLM calls per request (limit 4): app.a=3, app.b=3, app.c=3"
    #       (число, лимит и все факторы «метка=попыток» через запятую в порядке пути). Иначе [].
    """
    ...


# ---------------------------------------------------------------- данные staging (готовые)

# Путь запроса в staging: routing снаружи, затем structured output, затем стек надёжности.
STAGING_REQUEST_PATH = (
    "app.routing.retry",
    "app.structured.retry",
    "app.reliability.retry_policy",
)

# Что команда знает о staging, но чего нет в константах кода: стек надёжности использует
# RetryPolicy маршрутизации с тремя попытками, общего бюджета повторов между слоями нет.
STAGING_DECLARED: tuple[dict[str, Any], ...] = (
    {
        "module": "app.reliability.retry_policy",
        "responsibility": "Ретраи стека надёжности",
        "mechanisms": [{"kind": "retry", "name": "RetryPolicy", "attempts": 3}],
    },
)
