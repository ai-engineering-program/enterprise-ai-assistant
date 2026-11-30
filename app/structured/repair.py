from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Mapping, Sequence

from app.structured.contract import GenerationRequest, LLMClient, OutputContract
from app.structured.validation import FieldError

__all__ = [
    "RepairMode",
    "PatchError",
    "RepairIteration",
    "RepairResult",
    "RepairStats",
    "split_pointer",
    "get_by_pointer",
    "path_to_pointer",
    "pointer_to_path",
    "apply_patch",
    "parse_patch",
    "parse_object",
    "ops_outside_scope",
    "merge_corrections",
    "build_repair_prompt",
    "make_validator",
    "repair_loop",
    "summarize_repairs",
]

REASON_BAD_JSON = "bad_json"
REASON_BAD_PATCH = "bad_patch"
REASON_NOT_OBJECT = "not_object"
REASON_OUT_OF_SCOPE = "out_of_scope"
REASON_CLIENT_ERROR = "client_error"

STOP_FIXED = "fixed"
STOP_MAX_ITERATIONS = "max_iterations"
STOP_CLIENT_ERROR = "client_error"
STOP_ROOT_ERROR = "root_error"
STOP_NO_ERRORS = "no_errors"

MISSING_TEXT = "<отсутствует>"
SUPPORTED_OPS = ("replace", "add", "remove")

_ABSENT = object()


class RepairMode(str, Enum):
    FULL = "full"
    PATCH = "patch"


class PatchError(ValueError):
    def __init__(self, message: str, reason: str = REASON_BAD_PATCH) -> None:
        super().__init__(message)
        self.reason = reason


@dataclass(frozen=True)
class RepairIteration:
    number: int
    mode: RepairMode
    errors_before: tuple[FieldError, ...]
    errors_after: tuple[FieldError, ...]
    accepted: bool = True
    rejected_reason: str | None = None
    ignored_paths: tuple[str, ...] = ()
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def fixed_paths(self) -> tuple[str, ...]:
        after = {e.path for e in self.errors_after}
        return tuple(dict.fromkeys(e.path for e in self.errors_before if e.path not in after))

    @property
    def new_paths(self) -> tuple[str, ...]:
        before = {e.path for e in self.errors_before}
        return tuple(dict.fromkeys(e.path for e in self.errors_after if e.path not in before))


@dataclass(frozen=True)
class RepairResult:
    ok: bool
    value: dict[str, Any]
    errors: tuple[FieldError, ...] = ()
    initial_errors: tuple[FieldError, ...] = ()
    iterations: tuple[RepairIteration, ...] = ()
    stop_reason: str = STOP_NO_ERRORS
    base_calls: int = 1

    @property
    def repair_calls(self) -> int:
        return len(self.iterations)

    @property
    def total_calls(self) -> int:
        return self.base_calls + self.repair_calls

    @property
    def fixed_at(self) -> int | None:
        if self.ok and self.iterations:
            return self.iterations[-1].number
        return None

    @property
    def input_tokens(self) -> int:
        return sum(i.input_tokens for i in self.iterations)

    @property
    def output_tokens(self) -> int:
        return sum(i.output_tokens for i in self.iterations)


@dataclass(frozen=True)
class RepairStats:
    total: int
    already_valid: int
    repaired: int
    failed: int
    fixed_at_iteration: dict[int, int]
    first_iteration_rate: float
    mean_total_calls: float
    mean_repair_output_tokens: float


# --------------------------------------------------------------------------
# JSON Pointer
# --------------------------------------------------------------------------


def _escape(token: str) -> str:
    return token.replace("~", "~0").replace("/", "~1")


def _unescape(token: str) -> str:
    return token.replace("~1", "/").replace("~0", "~")


def split_pointer(pointer: str) -> list[str]:
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise ValueError(f"JSON Pointer должен начинаться с '/': {pointer!r}")
    return [_unescape(t) for t in pointer[1:].split("/")]


def get_by_pointer(doc: Any, pointer: str, default: Any = None) -> Any:
    node = doc
    for token in split_pointer(pointer):
        if isinstance(node, dict):
            if token not in node:
                return default
            node = node[token]
        elif isinstance(node, list):
            if not token.isdigit() or int(token) >= len(node):
                return default
            node = node[int(token)]
        else:
            return default
    return node


def path_to_pointer(path: str) -> str:
    # TODO: превратить путь FieldError в JSON Pointer:
    #   "$" -> ""; "$.amount_net" -> "/amount_net"; "$.items[0].name" -> "/items/0/name".
    #   Токены экранируйте через _escape. Путь без префикса "$" или нечитаемый -> ValueError.
    raise NotImplementedError


def pointer_to_path(pointer: str) -> str:
    # TODO: обратное преобразование: "" -> "$"; "/items/0/name" -> "$.items[0].name".
    #   Токен из цифр считается индексом массива: [i], остальные — именем поля: .name
    raise NotImplementedError


# --------------------------------------------------------------------------
# JSON Patch
# --------------------------------------------------------------------------


def apply_patch(doc: Any, ops: Sequence[Mapping[str, Any]]) -> Any:
    # TODO: применить операции replace/add/remove (RFC 6902) к ГЛУБОКОЙ КОПИИ doc и вернуть её.
    #   - вход не изменять; патч атомарен: при ошибке любой операции бросить PatchError, а исходный doc остаётся как был;
    #   - операция не из SUPPORTED_OPS, нет path/value, path не JSON Pointer, путь с несуществующим родителем,
    #     replace/remove несуществующего поля или индекса, замена корня (path == "") -> PatchError;
    #   - объект: add создаёт или заменяет ключ, replace/remove требуют, чтобы ключ существовал;
    #   - массив: add вставляет по индексу 0..len или в конец через "-", replace/remove — индекс 0..len-1;
    #   - value в документ кладите копией (copy.deepcopy), чтобы патч и документ не делили объекты.
    #   Подсказка: удобно написать _apply_one(doc, op), мутирующую копию, и вызывать её в цикле.
    raise NotImplementedError


def parse_patch(text: str) -> list[dict[str, Any]]:
    # TODO: достать JSON-массив операций из ответа модели.
    #   Допустимы обрамляющие ```json ... ``` (модель любит забор). Не JSON -> PatchError(reason=REASON_BAD_JSON);
    #   не массив объектов -> PatchError(reason=REASON_BAD_PATCH). Пустой массив [] допустим.
    raise NotImplementedError


def parse_object(text: str) -> dict[str, Any]:
    # TODO: то же для режима FULL: JSON-объект из ответа (с учётом ``` забора).
    #   Не JSON -> PatchError(reason=REASON_BAD_JSON); не объект -> PatchError(reason=REASON_NOT_OBJECT).
    raise NotImplementedError


def _in_scope(pointer: str, allowed: str) -> bool:
    return pointer == allowed or pointer.startswith(allowed + "/")


def ops_outside_scope(ops: Sequence[Mapping[str, Any]], error_paths: Sequence[str]) -> list[str]:
    # TODO: вернуть pointer'ы операций, которые выходят за список ошибок.
    #   Разрешено: path == pointer ошибки или лежит внутри него (pointer + "/..."), см. _in_scope.
    #   Путь ошибки "$" ничего не разрешает. Операция без строкового path считается нарушением.
    #   Пустой результат -> патч безопасен.
    raise NotImplementedError


def _diff_pointers(a: Any, b: Any, prefix: str = "") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        out: list[str] = []
        for key in sorted(set(a) | set(b)):
            ptr = f"{prefix}/{_escape(str(key))}"
            if key not in a or key not in b:
                out.append(ptr)
            else:
                out.extend(_diff_pointers(a[key], b[key], ptr))
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        out = []
        for i, (x, y) in enumerate(zip(a, b)):
            out.extend(_diff_pointers(x, y, f"{prefix}/{i}"))
        return out
    return [] if a == b else [prefix]


def merge_corrections(
    original: Mapping[str, Any], fixed: Mapping[str, Any], error_paths: Sequence[str]
) -> tuple[dict[str, Any], list[str]]:
    # TODO: режим FULL. Взять из fixed значения ТОЛЬКО по путям из error_paths и перенести в копию original.
    #   - поле есть в fixed -> replace (или add, если в original его не было);
    #   - поля нет в fixed, а в original было -> remove (так лечится unexpected_field);
    #   - родителя нет / путь не применим -> пропустить, не падать;
    #   - всё, что модель изменила вне error_paths, не переносить, а вернуть вторым элементом
    #     списком путей "$.x" (используйте _diff_pointers и _in_scope).
    #   original и fixed не изменять. Пути "$" пропускайте.
    raise NotImplementedError


# --------------------------------------------------------------------------
# Промпт
# --------------------------------------------------------------------------


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2)


def build_repair_prompt(
    original: Mapping[str, Any],
    errors: Sequence[FieldError],
    *,
    mode: RepairMode,
    source_text: str | None = None,
    note: str | None = None,
) -> str:
    # TODO: собрать repair-промпт (русский текст, структура свободная, но тесты проверяют содержимое):
    #   - ошибки списком: путь, pointer, сообщение, тип (error_type или failure_type);
    #   - PATCH: ТОЛЬКО проблемные фрагменты {путь: текущее значение} (для отсутствующего поля — MISSING_TEXT);
    #     остальные значения документа в промпт попадать не должны; требование вернуть массив JSON Patch (RFC 6902)
    #     с pointer'ами из списка ошибок и пример операции;
    #   - FULL: весь исходный ответ целиком и просьба вернуть полный объект, не меняя поля вне списка ошибок;
    #   - source_text (если задан) — блок «Исходный документ»; note (если задан) — причина отказа прошлой попытки.
    raise NotImplementedError


# --------------------------------------------------------------------------
# Валидатор и цикл
# --------------------------------------------------------------------------

Validator = Callable[[Mapping[str, Any]], Sequence[FieldError]]


def make_validator(model: type, semantic: Any = None, ctx: Any = None) -> Validator:
    # TODO: собрать Validator для Pydantic-модели из готовых этапов:
    #   validate_response(model, data) из validation.py (урок 3.1); если схемных ошибок нет и задан semantic —
    #   semantic.validate(outcome.value, ctx) (урок 3.2). Вернуть кортеж FieldError.
    #   Импорт validate_response делайте внутри функции.
    raise NotImplementedError


def repair_loop(
    contract: OutputContract,
    client: LLMClient,
    original: Mapping[str, Any],
    errors: Sequence[FieldError] | None = None,
    *,
    validate: Validator,
    mode: RepairMode = RepairMode.PATCH,
    max_iterations: int = 2,
    model: str | None = None,
    source_text: str | None = None,
    base_calls: int = 1,
) -> RepairResult:
    # TODO: цикл исправления (контракт работы — в уроке 4.2).
    #   1. max_iterations < 0 -> ValueError; original не Mapping -> TypeError; рабочая копия current.
    #   2. errs = errors или validate(current). Пустые -> вернуть RepairResult(ok=True) без вызовов.
    #   3. Пока есть ошибки и не исчерпан max_iterations:
    #        - ошибка на пути "$" -> stop_reason=STOP_ROOT_ERROR, выход (точечно чинить нечего);
    #        - GenerationRequest(prompt=build_repair_prompt(...), contract_name/version из контракта, model,
    #          attempt=base_calls + n, params=dict(contract.generation_params)); client.complete;
    #          исключение клиента -> итерация с REASON_CLIENT_ERROR, STOP_CLIENT_ERROR, выход;
    #        - PATCH: parse_patch -> ops_outside_scope (нарушение -> PatchError(REASON_OUT_OF_SCOPE)) -> apply_patch;
    #          FULL: parse_object -> merge_corrections (ignored_paths в итерацию);
    #        - PatchError -> итерация отклонена: документ и ошибки не меняются, причина уходит в note
    #          следующего промпта; иначе errs = validate(новый документ);
    #        - в историю: RepairIteration с errors_before/after и токенами из LLMResponse.
    #   4. stop_reason: STOP_FIXED, если ошибки кончились; STOP_MAX_ITERATIONS, если лимит; и т.д.
    #   Контроль сходимости и осцилляций — урок 4.4; здесь только лимит итераций.
    raise NotImplementedError


def summarize_repairs(results: Sequence[RepairResult]) -> RepairStats:
    # TODO: агрегировать историю по документам:
    #   already_valid — без initial_errors; needed — с ошибками; repaired — needed и ok; failed — остальные;
    #   fixed_at_iteration — {номер итерации: сколько документов исправлено на ней} (отсортировать по ключу);
    #   first_iteration_rate — доля исправленных на 1-й итерации среди needed (0.0, если needed пусто);
    #   mean_total_calls — среднее total_calls по всем результатам; mean_repair_output_tokens — среднее
    #   output_tokens среди needed. Пустой вход -> нули, без деления на ноль.
    raise NotImplementedError


