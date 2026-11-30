from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Collection, Iterable, Literal, Mapping, Protocol

from pydantic import BaseModel, ConfigDict, Field, create_model

from app.agents.loop import ToolFn
from app.agents.tool_registry import (
    FORMAT_OPENAI,
    FORMATS,
    SIDE_EFFECT_IRREVERSIBLE,
    SIDE_EFFECTS,
    AgentToolRegistry,
    ExecutableTool,
    ToolSpec,
)
from app.economics.token_budget import TokenCounter
from app.routing.classifier import UNKNOWN_INTENT

__all__ = [
    "DEFAULT_TOP_K",
    "DEFAULT_BUDGET_TOKENS",
    "SKIP_SCOPE",
    "SKIP_TOP_K",
    "SKIP_BUDGET",
    "REJECT_MALFORMED",
    "REJECT_NOT_ALLOWLISTED",
    "REJECT_DESCRIPTION_CHANGED",
    "REJECT_DESCRIPTION_TOO_LONG",
    "REJECT_UNSUPPORTED_SCHEMA",
    "REJECT_NAME_COLLISION",
    "REJECT_INVALID_SPEC",
    "MAX_MCP_DESCRIPTION_CHARS",
    "UNSUPPORTED_KEYWORDS",
    "Scorer",
    "IntentPredictor",
    "McpClient",
    "BaseOverBudgetError",
    "McpDescriptionError",
    "McpSchemaError",
    "McpToolError",
    "CatalogMeta",
    "CatalogSelection",
    "ToolCatalog",
    "McpToolDescription",
    "AllowedMcpTool",
    "McpImport",
    "sanitize_name",
    "schema_to_args_model",
    "mcp_result_text",
    "make_mcp_tool_fn",
    "import_mcp_tools",
]

# Сколько инструментов под запрос добавляется к базовому набору, и общий бюджет токенов на описания (база + отобранные).
DEFAULT_TOP_K = 5
DEFAULT_BUDGET_TOKENS = 1500

# Почему инструмент не попал в выборку (CatalogSelection.skipped).
SKIP_SCOPE = "no_scope"   # у вызывающего нет нужного права (CatalogMeta.required_scope)
SKIP_TOP_K = "top_k"      # кандидат подходит, но все top_k мест заняты более сильными
SKIP_BUDGET = "budget"    # кандидат подходит, но его описание не помещается в бюджет токенов

# Почему инструмент MCP-сервера не зарегистрирован (McpImport.rejected).
REJECT_MALFORMED = "malformed_description"      # запись tools/list не разобрать: нет имени, неверные типы
REJECT_NOT_ALLOWLISTED = "not_allowlisted"      # инструмента нет в allowlist
REJECT_DESCRIPTION_CHANGED = "description_changed"  # хеш описания не совпал с тем, что проверили при добавлении в allowlist
REJECT_DESCRIPTION_TOO_LONG = "description_too_long"
REJECT_UNSUPPORTED_SCHEMA = "unsupported_schema"    # inputSchema выходит за поддерживаемое подмножество JSON Schema
REJECT_NAME_COLLISION = "name_collision"            # после приведения имени к snake_case имя уже занято
REJECT_INVALID_SPEC = "invalid_spec"                # ToolSpec отверг имя, описание или модель

# Потолок длины описания, которое увидит модель. Описания-«отравленные» инструкции обычно длиннее честных.
MAX_MCP_DESCRIPTION_CHARS = 1000

# Ключевые слова JSON Schema, которые адаптер НЕ поддерживает: поле с таким ключом отвергает весь инструмент.
UNSUPPORTED_KEYWORDS = frozenset({"$ref", "anyOf", "oneOf", "allOf", "not", "if", "then", "else"})

# Допустимые значения "type" у поля и их скалярные типы Python (тип "array" разбирается отдельно).
_SCALAR_TYPES: Mapping[str, type] = {"string": str, "integer": int, "number": float, "boolean": bool}

# Оценка релевантности инструмента запросу: (query, spec) -> число, больше — лучше.
# Сюда подключают семантическую близость (эмбеддинги описаний); по умолчанию её нет.
Scorer = Callable[[str, ToolSpec], float]


class IntentPredictor(Protocol):
    """Подходит EmbeddingClassifier из app/routing/classifier.py: predict(text) -> Prediction с полем intent."""

    def predict(self, text: str) -> Any: ...


class McpClient(Protocol):
    """Минимум от MCP-клиента: вызов инструмента (JSON-RPC tools/call). Транспорт и сессия — забота реализации."""

    def call_tool(self, name: str, arguments: Mapping[str, Any]) -> Any: ...


# --------------------------------------------------------------------------
# Ошибки (готово, не менять)
# --------------------------------------------------------------------------


class BaseOverBudgetError(ValueError):
    """Базовый набор сам не помещается в бюджет токенов: это ошибка конфигурации, а не повод молча урезать базу."""


class McpDescriptionError(ValueError):
    """Запись из ответа tools/list нельзя разобрать."""


class McpSchemaError(ValueError):
    """inputSchema инструмента выходит за поддерживаемое подмножество JSON Schema."""


class McpToolError(RuntimeError):
    """MCP-сервер вернул результат с isError=true: текст — то, что сервер сообщил об ошибке."""


# --------------------------------------------------------------------------
# Каталог
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class CatalogMeta:
    """Что каталог знает об инструменте сверх ToolSpec: когда его показывать модели."""

    name: str                       # qualified_name
    intents: tuple[str, ...] = ()   # при каких намерениях инструмент кандидат; пусто — при любых («универсальный»)
    base: bool = False              # входит в постоянный базовый набор
    required_scope: str = ""        # право, без которого инструмент не показывают; "" — доступен всем
    priority: int = 0               # при равной оценке выше приоритет — раньше в top-k


@dataclass(frozen=True)
class CatalogSelection:
    """Результат отбора под один запрос."""

    intent: str | None                  # намерение, по которому отбирали; None — неизвестно
    base: tuple[str, ...]               # базовые инструменты (в порядке регистрации)
    dynamic: tuple[str, ...]            # отобранные под запрос (в порядке ранжирования: лучшие первыми)
    names: tuple[str, ...]              # base + dynamic в ПОРЯДКЕ РЕГИСТРАЦИИ: его передают в describe/as_tools
    skipped: Mapping[str, str]          # qualified_name -> SKIP_*
    tokens: int                         # сколько токенов займут описания выбранных инструментов
    budget_tokens: int
    intent_error: str = ""              # «Тип: сообщение», если классификатор упал


class ToolCatalog:
    """Двухуровневый каталог: постоянный базовый набор + top-k инструментов под запрос в пределах бюджета токенов."""

    def __init__(
        self,
        *,
        counter: TokenCounter,
        classifier: IntentPredictor | None = None,
        fmt: str = FORMAT_OPENAI,
        top_k: int = DEFAULT_TOP_K,
        budget_tokens: int = DEFAULT_BUDGET_TOKENS,
        require_field_docs: bool = False,
    ) -> None:
        # TODO: fmt не из FORMATS -> ValueError; top_k < 0 или budget_tokens < 0 -> ValueError
        # TODO: сохранить counter, classifier, fmt, top_k, budget_tokens
        # TODO: self._registry = AgentToolRegistry(require_field_docs=require_field_docs); self._meta: dict[str, CatalogMeta] = {}
        ...

    @property
    def registry(self) -> AgentToolRegistry:
        # TODO: вернуть внутренний реестр: исполнитель (урок 2.2) вызывает инструменты именно через него
        ...

    def add(
        self,
        tool: ExecutableTool,
        *,
        intents: Collection[str] = (),
        base: bool = False,
        required_scope: str = "",
        priority: int = 0,
    ) -> str:
        # TODO: intents — одна строка (а не коллекция строк) -> TypeError: tuple("incident") дало бы буквы
        # TODO: base=True вместе с непустыми intents -> ValueError: базовому набору намерение не нужно
        # TODO: зарегистрировать tool в self._registry (повтор qualified_name -> ValueError из реестра);
        #       метаданные сохранять только ПОСЛЕ успешной регистрации
        # TODO: сохранить CatalogMeta (intents -> tuple) и вернуть qualified_name
        ...

    def meta(self, name: str) -> CatalogMeta:
        # TODO: метаданные по qualified_name; неизвестное имя -> UnknownAgentToolError (через self._registry.spec(name))
        ...

    def namespaces(self) -> dict[str, tuple[str, ...]]:
        # TODO: пространство имён -> qualified_name его инструментов в порядке регистрации;
        #       инструменты без пространства имён — под ключом ""
        ...

    def find_conflicts(self) -> dict[str, tuple[str, ...]]:
        # TODO: локальное имя (spec.name) -> qualified_name всех инструментов с этим именем,
        #       но только если их больше одного (например, "search" в jira и в confluence)
        ...

    def catalog_tokens(self) -> int:
        # Готово: сколько токенов заняли бы описания ВСЕГО каталога — цена «плоского» подхода без отбора.
        return self._registry.prompt_tokens(self._counter, None, self._fmt)

    def select(
        self,
        query: str,
        *,
        intent: str | None = None,
        scopes: Collection[str] = (),
        scorer: Scorer | None = None,
        top_k: int | None = None,
        budget_tokens: int | None = None,
    ) -> CatalogSelection:
        # TODO: top_k / budget_tokens не заданы -> значения из конструктора; отрицательные -> ValueError;
        #       scopes — одна строка вместо коллекции -> TypeError
        # TODO: намерение. Явный intent главнее. Иначе, если есть classifier: getattr(classifier.predict(query), "intent", None);
        #       исключение классификатора НЕ пробрасывать: intent=None, intent_error=f"{type(exc).__name__}: {exc}".
        #       Не строка, пустая строка и UNKNOWN_INTENT -> None
        # TODO: обойти инструменты в порядке регистрации:
        #       - required_scope задан и его нет в scopes -> skipped[name] = SKIP_SCOPE (и базовый, и динамический);
        #         права по умолчанию пустые: без прав недоступно всё, что их требует
        #       - base -> в базовый набор
        #       - иначе кандидат, если у него нет intents (универсальный) ИЛИ намерение известно и входит в meta.intents.
        #         При неизвестном намерении остаются только универсальные
        # TODO: токены базового набора (self._registry.prompt_tokens(self._counter, base, self._fmt)) > бюджета -> BaseOverBudgetError
        # TODO: ранжировать кандидатов по ключу (-оценка, -priority, порядок регистрации); оценка = scorer(query, spec) или 0.0
        # TODO: жадно по порядку ранга:
        #       - в dynamic уже top_k -> skipped[name] = SKIP_TOP_K
        #       - описания base + dynamic + этот кандидат не помещаются в бюджет (считать prompt_tokens ВСЕГО набора, а не сумму
        #         по одному: запятые и скобки JSON тоже токены) -> skipped[name] = SKIP_BUDGET и ИДТИ ДАЛЬШЕ:
        #         более короткий кандидат ниже по рангу может поместиться; промах по бюджету не занимает место в top_k
        #       - иначе -> в dynamic
        # TODO: names = base + dynamic в порядке регистрации; tokens = prompt_tokens(names); вернуть CatalogSelection
        ...

    def describe(self, selection: CatalogSelection, fmt: str | None = None) -> list[dict[str, Any]]:
        # Готово: описания только выбранных инструментов, в порядке регистрации.
        return self._registry.describe(fmt or self._fmt, selection.names)

    def as_tools(self, selection: CatalogSelection) -> dict[str, ToolFn]:
        # Готово: только выбранные инструменты для run_agent. Невыбранные модель вызвать не сможет: UnknownAgentToolError.
        return self._registry.as_tools(selection.names)

    def register_mcp(
        self,
        server: str,
        descriptions: Iterable[Mapping[str, Any] | McpToolDescription],
        client: McpClient,
        allowlist: Iterable[AllowedMcpTool],
    ) -> McpImport:
        # TODO: imported = import_mcp_tools(server, descriptions, client, allowlist)
        # TODO: ПРОВЕРИТЬ ВСЕ qualified_name из imported.tools до регистрации: любое имя уже в каталоге -> ValueError
        #       и ни один инструмент не добавлен (частично подключённый сервер хуже неподключённого)
        # TODO: для каждого инструмента self.add(tool, intents=..., base=..., required_scope=..., priority=...)
        #       по записи allowlist: imported.allowed[qualified_name]
        # TODO: вернуть imported
        ...


# --------------------------------------------------------------------------
# MCP: описание инструмента, allowlist, преобразование схемы
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class McpToolDescription:
    """Элемент ответа tools/list: name, description, inputSchema (JSON Schema аргументов)."""

    name: str
    description: str = ""
    input_schema: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> McpToolDescription:
        # TODO: payload не Mapping, "name" не непустая строка, "description" (если есть) не строка,
        #       "inputSchema" (если есть) не Mapping -> McpDescriptionError
        # TODO: ключ именно "inputSchema" (camelCase, как в протоколе); нет description -> "", нет inputSchema -> {}
        ...

    def fingerprint(self) -> str:
        # TODO: sha256 (hexdigest) от канонического JSON:
        #       json.dumps({"name": ..., "description": ..., "inputSchema": ...}, sort_keys=True, ensure_ascii=False,
        #                  separators=(",", ":")).encode("utf-8")
        #       Порядок ключей в словаре сервера не должен менять хеш; изменение имени, описания или схемы — менять
        ...


@dataclass(frozen=True)
class AllowedMcpTool:
    """Запись allowlist: что именно проверили и разрешили. Решение принимает команда, а не сервер."""

    name: str                           # имя инструмента на сервере
    fingerprint: str                    # McpToolDescription.fingerprint() на момент проверки
    side_effect: str = SIDE_EFFECT_IRREVERSIBLE   # класс побочного эффекта назначаем МЫ; подсказкам сервера не верим
    description: str = ""               # наше описание вместо серверного; "" — показывать серверное
    intents: tuple[str, ...] = ()       # как в CatalogMeta
    base: bool = False
    required_scope: str = ""
    priority: int = 0

    def __post_init__(self) -> None:
        # TODO: пустые name или fingerprint -> ValueError (allowlist без хеша не защищает от смены описания)
        # TODO: side_effect не из SIDE_EFFECTS -> ValueError
        # TODO: intents не tuple (например, строка) -> TypeError; base вместе с непустыми intents -> ValueError
        ...

    @classmethod
    def pin(cls, tool: McpToolDescription, /, **kwargs: Any) -> AllowedMcpTool:
        # Готово: зафиксировать описание, которое человек только что проверил.
        return cls(name=tool.name, fingerprint=tool.fingerprint(), **kwargs)


@dataclass(frozen=True)
class McpImport:
    """Итог подключения MCP-сервера."""

    server: str
    tools: tuple[ExecutableTool, ...]
    allowed: Mapping[str, AllowedMcpTool]   # qualified_name -> запись allowlist
    rejected: Mapping[str, str]             # имя на сервере (или "#<номер>" для неразобранной записи) -> REJECT_*
    missing: tuple[str, ...] = ()           # есть в allowlist, но сервер больше не предлагает

    @property
    def names(self) -> tuple[str, ...]:
        # Готово
        return tuple(t.spec.qualified_name for t in self.tools)


def sanitize_name(name: str) -> str:
    # TODO: имя MCP (например, "searchIssues", "get-issue", "Jira Cloud") -> snake_case по шаблону ^[a-z][a-z0-9_]*$:
    #       1) camelCase: вставить "_" между строчной буквой или цифрой и следующей заглавной буквой
    #       2) нижний регистр; 3) всё, кроме [a-z0-9], -> "_"; 4) подряд идущие "_" -> один, "_" по краям убрать
    #       5) результат пуст -> "" (вызывающий решает, что делать); начинается с цифры -> добавить префикс "x_"
    ...


def schema_to_args_model(tool_name: str, schema: Mapping[str, Any]) -> type[BaseModel]:
    # Минимальное подмножество JSON Schema -> модель Pydantic (pydantic.create_model) с extra="forbid".
    # Всё, что не умеем проверять честно, — McpSchemaError: лучше не подключить инструмент, чем подключить без проверки.
    # TODO: корень: type — "object" или отсутствует; "properties" — Mapping (нет — полей нет); "required" — список строк,
    #       каждая должна быть в properties. Иначе McpSchemaError
    # TODO: корневые additionalProperties, title, $schema, description игнорировать; extra="forbid" включаем всегда
    # TODO: имя поля — корректный идентификатор Python (str.isidentifier()), не ключевое слово и не начинается с "_";
    #       иначе McpSchemaError (например, "order-id")
    # TODO: поле — Mapping; ключ из UNSUPPORTED_KEYWORDS -> McpSchemaError
    # TODO: "enum" — непустой список из одних строк или одних целых (bool не считается целым): тип — Literal[значения]
    # TODO: иначе "type" из _SCALAR_TYPES -> str / int / float / bool; "array" -> list[скаляр], где скаляр берётся из
    #       обязательного "items" с таким же "type" из _SCALAR_TYPES. Любой другой type (object, null, список типов)
    #       или его отсутствие -> McpSchemaError
    # TODO: ограничения: string — minLength -> min_length, maxLength -> max_length; integer/number — minimum -> ge, maximum -> le;
    #       array — minItems -> min_length, maxItems -> max_length. Ограничение не того типа игнорируем
    # TODO: "description" поля -> Field(description=...)
    # TODO: обязательное поле: Field(..., ...); необязательное с "default": тип + этот default;
    #       необязательное без default: тип | None, default None
    # TODO: ошибки с путём в тексте: f"{tool_name}: properties.{поле}: <причина>"
    ...


def mcp_result_text(result: Any) -> str:
    # Результат tools/call -> текст для Observation. В спецификации результат — объект с массивом content
    # (элементы вида {"type": "text", "text": ...}) и флагом isError; точный набор полей зависит от версии протокола.
    # TODO: str -> как есть
    # TODO: Mapping с "content" — списком: тексты элементов с type == "text" через "\n"; элемент другого типа —
    #       плейсхолдер f"[{type}]" ("[unknown]" без типа или не Mapping)
    # TODO: Mapping без списка "content" -> compact JSON (ensure_ascii=False, separators=(",", ":")); прочее -> str(result)
    # TODO: isError is True -> McpToolError(текст); пустой текст -> "MCP-сервер вернул ошибку без текста"
    ...


def make_mcp_tool_fn(client: McpClient, mcp_name: str) -> Callable[[BaseModel], str]:
    # TODO: функция fn(args): client.call_tool(mcp_name, args.model_dump(exclude_unset=True)) -> mcp_result_text(...).
    #       exclude_unset: серверу уходит ровно то, что передала модель, без наших None по умолчанию
    # TODO: mcp_name фиксируется в замыкании ЭТОЙ функции (не в цикле вызывающего): иначе все инструменты
    #       сервера вызовут последнее имя
    ...


def import_mcp_tools(
    server: str,
    descriptions: Iterable[Mapping[str, Any] | McpToolDescription],
    client: McpClient,
    allowlist: Iterable[AllowedMcpTool],
) -> McpImport:
    # Превращает ответ tools/list в исполняемые инструменты. Ничего не регистрирует: это делает вызывающий
    # (AgentToolRegistry.register или ToolCatalog.register_mcp). Исключение наружу — только за ошибку конфигурации.
    # TODO: namespace = sanitize_name(server); пусто -> ValueError. Повтор имени в allowlist -> ValueError
    # TODO: для каждого элемента descriptions (индекс i), по порядку:
    #       1) не McpToolDescription -> McpToolDescription.from_dict; McpDescriptionError -> rejected[f"#{i}"] = REJECT_MALFORMED
    #       2) имени нет в allowlist -> REJECT_NOT_ALLOWLISTED
    #       3) fingerprint() != запись.fingerprint -> REJECT_DESCRIPTION_CHANGED
    #       4) текст для модели = запись.description или описание сервера; длиннее MAX_MCP_DESCRIPTION_CHARS -> REJECT_DESCRIPTION_TOO_LONG
    #       5) schema_to_args_model: McpSchemaError -> REJECT_UNSUPPORTED_SCHEMA
    #       6) локальное имя = sanitize_name(имя); пусто или уже занято в этом импорте -> REJECT_NAME_COLLISION
    #       7) ToolSpec(локальное имя, текст, модель, side_effect=запись.side_effect, namespace=namespace):
    #          ValueError/TypeError -> REJECT_INVALID_SPEC
    #       8) успех: ExecutableTool(spec, make_mcp_tool_fn(client, имя на сервере)); allowed[spec.qualified_name] = запись
    # TODO: missing — имена из allowlist, которых сервер не предложил (в порядке allowlist)
    # TODO: вернуть McpImport(server, tools, allowed, rejected, missing)
    ...
