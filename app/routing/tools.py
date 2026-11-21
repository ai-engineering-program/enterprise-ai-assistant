from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field, replace
from typing import Callable, Iterable, Iterator, Mapping, Sequence

from app.context.source_selector import DEFAULT_TICKET_PATTERN
from app.routing.classifier import UNKNOWN_INTENT
from app.routing.router import DEFAULT_MODEL, RouteDecision, RouteRequest, Router


__all__ = [
    "DIRECT_TOOL",
    "SEARCH_TOOL",
    "KINDS",
    "SENSITIVITIES",
    "PERSONAL_DATA_MODELS",
    "PERSONAL_DATA_FALLBACK_MODEL",
    "DEFAULT_TOOLS",
    "INTENT_TOOLS",
    "TOOL_MARKERS",
    "NUMERIC_INTENTS",
    "REASON_INTENT_UNKNOWN",
    "REASON_NO_TOOLS",
    "REASON_MARKER",
    "REASON_DEFAULT_SEARCH",
    "REASON_DEFAULT_FIRST",
    "UnknownToolError",
    "Tool",
    "ToolRegistry",
    "default_registry",
    "normalize",
    "find_marker",
    "ToolSelection",
    "select_tools",
    "ToolRouter",
]

logger = logging.getLogger(__name__)

# «Инструмент» прямого ответа: модель отвечает сама, без поиска и без обращения к системам.
DIRECT_TOOL = "direct_answer"
# Поиск по базе знаний (Confluence, Slack): тот самый RAG из курсов 2 и 4.
SEARCH_TOOL = "knowledge_search"

KINDS = ("direct", "search", "api", "sql", "calc")
SENSITIVITIES = ("public", "internal", "personal")   # по возрастанию чувствительности данных

# Модели, которым можно отдавать персональные данные (152-ФЗ): см. models.yaml (урок 2.3).
PERSONAL_DATA_MODELS = frozenset({"small-local", "mid-domestic"})
PERSONAL_DATA_FALLBACK_MODEL = "mid-domestic"

# Основания выбора (ToolSelection.reason).
REASON_INTENT_UNKNOWN = "intent_unknown"       # намерение неизвестно: безопасный набор и поиск
REASON_NO_TOOLS = "no_tools"                   # для намерения (или у сотрудника) нет доступных инструментов
REASON_MARKER = "marker"                       # главный инструмент выбран по слову-маркеру
REASON_DEFAULT_SEARCH = "default_search"       # маркеров нет, в наборе есть поиск — идём в поиск
REASON_DEFAULT_FIRST = "default_first"         # маркеров нет, поиска нет — первый инструмент набора


class UnknownToolError(KeyError):
    """Инструмента с таким именем нет в реестре."""


@dataclass(frozen=True)
class Tool:
    """Паспорт инструмента. Хранит факты; решение «какой инструмент нужен» принимает select_tools."""

    name: str                        # стабильное имя: его видит модель и журнал, оно не зависит от системы-источника
    kind: str                        # из KINDS
    description: str                 # что инструмент делает: этот текст попадает в запрос к модели
    backend: str                     # из какой системы берутся данные (для людей и журнала)
    sensitivity: str                 # из SENSITIVITIES
    latency_s: float                 # типичное время работы инструмента, секунды
    description_tokens: int          # сколько токенов занимает описание в запросе к модели
    departments: tuple[str, ...] = ()   # у каких подразделений есть доступ; пусто — у всех
    requires_identity: bool = False     # нужен ли user_id: без него инструмент вызвать нельзя
    stale_ok: bool = False              # можно ли при отказе системы ответить по документам с оговоркой

    def __post_init__(self) -> None:
        # TODO: пустое имя или пустое описание -> ValueError
        # TODO: kind не из KINDS или sensitivity не из SENSITIVITIES -> ValueError
        # TODO: latency_s < 0 или description_tokens < 0 -> ValueError
        # TODO: kind == "direct": description_tokens должен быть 0 (модели такой инструмент не описывают)
        ...


# Реестр «Навигатора». Шесть инструментов, которые описываются модели (800 токенов), и прямой ответ.
DEFAULT_TOOLS: tuple[Tool, ...] = (
    Tool(DIRECT_TOOL, "direct", "Ответить самостоятельно, без поиска и обращения к системам",
         "модель", "public", 0.0, 0),
    Tool(SEARCH_TOOL, "search", "Поиск по регламентам, инструкциям и обсуждениям компании",
         "Confluence и Slack (поиск по базе знаний)", "internal", 0.7, 130),
    Tool("ticket_stats", "api", "Число и статусы тикетов команды, карточка тикета по ключу",
         "Jira", "internal", 0.6, 130),
    Tool("leave_balance", "api", "Остаток отпуска сотрудника по данным кадровой системы",
         "кадровая система (1С:ЗУП)", "personal", 0.4, 100, requires_identity=True),
    Tool("stock_balance", "api", "Остаток товара по магазину или складу",
         "WMS и 1С", "internal", 0.5, 140),
    Tool("sales_report", "sql", "Сводка продаж по категории, региону и периоду",
         "витрина «Аналитики и отчётности»", "internal", 3.5, 200,
         departments=("category_mgmt", "finance"), stale_ok=True),
    Tool("calculator", "calc", "Точный расчёт по формуле: арифметика, проценты, даты",
         "встроенный вычислитель", "public", 0.01, 100),
)

# Какие инструменты вообще допустимы при каждом намерении (намерения — из урока 3.3).
# Порядок важен: главным становится первый из подходящих по маркеру.
INTENT_TOOLS: Mapping[str, tuple[str, ...]] = {
    "smalltalk": (),
    "drafting": (),
    "reference": ("leave_balance", "stock_balance", "ticket_stats", SEARCH_TOOL),
    "procedure": (SEARCH_TOOL,),
    "explanation": (SEARCH_TOOL,),
    "summary": (SEARCH_TOOL,),
    "document": (SEARCH_TOOL,),
    "comparison": (SEARCH_TOOL, "calculator"),
    "calculation": ("calculator", SEARCH_TOOL),
    "analytics": ("sales_report", "ticket_stats", "stock_balance", "calculator", SEARCH_TOOL),
    "decision": (SEARCH_TOOL, "sales_report"),
    "incident": ("ticket_stats", SEARCH_TOOL),
}

# Основы слов, которые указывают на инструмент (ищутся в normalize(text)).
TOOL_MARKERS: Mapping[str, tuple[str, ...]] = {
    "ticket_stats": ("тикет", "заявок", "заявки", "открытых задач"),
    "leave_balance": ("остаток отпуск", "дней отпуска", "отпускных дней", "баланс отпуск"),
    "stock_balance": ("на складе", "в наличии", "остатки товар", "остаток товар", "артикул"),
    "sales_report": ("продаж", "выручк", "товарооборот", "динамик"),
    "calculator": ("посчитай", "рассчитай", "вычисли", "сколько будет"),
}

# При этих намерениях любая цифра в запросе — признак расчёта (для calculator).
NUMERIC_INTENTS = frozenset({"calculation"})


class ToolRegistry:
    """Реестр инструментов: единственное место, где перечислено, что ассистент вообще умеет."""

    def __init__(self, tools: Iterable[Tool]) -> None:
        # TODO: сохранить инструменты в порядке передачи (self._tools: dict[str, Tool])
        # TODO: повторяющееся имя -> ValueError; пустой набор -> ValueError
        # TODO: должен быть инструмент DIRECT_TOOL с kind="direct" — иначе ValueError
        ...

    def get(self, name: str) -> Tool:
        # TODO: нет такого имени -> UnknownToolError(name)
        ...

    def __contains__(self, name: object) -> bool:
        # TODO: есть ли инструмент с таким именем
        ...

    def __iter__(self) -> Iterator[Tool]:
        # TODO: инструменты в порядке регистрации
        ...

    def __len__(self) -> int:
        # TODO: число инструментов (прямой ответ тоже считается)
        ...

    def names(self) -> tuple[str, ...]:
        # TODO: имена в порядке регистрации
        ...

    def prompt_tokens(self, names: Iterable[str]) -> int:
        # TODO: сумма description_tokens по указанным именам; повторы считать один раз;
        #       неизвестное имя -> UnknownToolError
        ...


def default_registry() -> ToolRegistry:
    # TODO: ToolRegistry(DEFAULT_TOOLS)
    ...


def normalize(text: str) -> str:
    # TODO: нижний регистр, «ё» -> «е», любая последовательность пробельных символов -> один пробел,
    #       пробелы по краям убрать. Знаки препинания не трогаем.
    # TODO: свой код: функция normalize_text из paths.py (урок 4.1) может быть ещё не написана студентом
    ...


def find_marker(tool_name: str, text: str) -> str | None:
    # TODO: нормализовать text и вернуть первый маркер из TOOL_MARKERS[tool_name], который в нём встречается
    #       (в порядке кортежа); нет маркеров у инструмента или ни один не найден -> None
    # TODO: для ticket_stats — ещё и ключ тикета: DEFAULT_TICKET_PATTERN ищется в ИСХОДНОМ тексте
    #       (регистр важен: «SUPPORT-8842»), результат — найденный ключ; маркеры проверяются раньше
    ...


@dataclass(frozen=True)
class ToolSelection:
    """Результат выбора: главный инструмент и набор, который можно показать модели."""

    intent: str | None
    primary: str                     # имя главного инструмента; DIRECT_TOOL — модель отвечает сама
    allowed: tuple[str, ...]         # допустимые инструменты в порядке реестра, без DIRECT_TOOL
    reason: str                      # одно из REASON_*
    prompt_tokens: int               # сколько токенов займут описания allowed в запросе
    denied: tuple[str, ...] = ()     # инструменты намерения, закрытые для этого запроса (доступ, личность)


def select_tools(
    intent: str | None,
    request: RouteRequest,
    registry: ToolRegistry | None = None,
) -> ToolSelection:
    # Чистая функция: не обращается к сети, не изменяет request и registry.
    # TODO: registry=None -> default_registry()
    # 1. Намерение None, UNKNOWN_INTENT или отсутствует в INTENT_TOOLS:
    #    кандидаты — все инструменты реестра кроме DIRECT_TOOL и инструментов с sensitivity == "personal",
    #    которые доступны запросу (правила доступа ниже); primary = SEARCH_TOOL, reason = REASON_INTENT_UNKNOWN
    #    (набор не по намерению — безопасный минимум: чужие личные данные не раздаём «на всякий случай»)
    # 2. Иначе кандидаты — INTENT_TOOLS[intent] с учётом доступа. Правила доступа:
    #    - tool.departments не пуст и request.department не входит в него -> инструмент в denied;
    #    - tool.requires_identity и request.user_id пуст -> инструмент в denied.
    #    Имена из INTENT_TOOLS, которых нет в реестре, тихо пропускаются (реестр может быть урезан).
    # 3. Кандидатов нет -> primary = DIRECT_TOOL, allowed = (), reason = REASON_NO_TOOLS
    # 4. Главный — первый кандидат, у которого find_marker не None -> reason = REASON_MARKER.
    #    Для calculator при intent из NUMERIC_INTENTS маркером считается и любая цифра в тексте.
    # 5. Маркеров нет: SEARCH_TOOL среди кандидатов -> он и главный (REASON_DEFAULT_SEARCH),
    #    иначе первый кандидат (REASON_DEFAULT_FIRST)
    # 6. allowed — кандидаты в порядке РЕЕСТРА (а не INTENT_TOOLS): порядок описаний в запросе должен быть
    #    одинаковым, иначе провайдер не найдёт общее начало для кеша; prompt_tokens = registry.prompt_tokens(allowed)
    # 7. denied — закрытые инструменты в порядке INTENT_TOOLS; при неизвестном намерении denied пуст
    ...


class ToolRouter(Router):
    """Надстройка над маршрутизатором модели: заполняет RouteDecision.tool и следит за персональными данными."""

    def __init__(
        self,
        base: Router,
        intent_of: Callable[[str], str | None],
        registry: ToolRegistry | None = None,
        pd_allowed: Callable[[str], bool] | None = None,
        personal_model: str = PERSONAL_DATA_FALLBACK_MODEL,
    ) -> None:
        # TODO: сохранить base, intent_of, registry (None -> default_registry()), personal_model
        # TODO: pd_allowed=None -> проверка «имя модели входит в PERSONAL_DATA_MODELS»
        # TODO: personal_model должна проходить pd_allowed, иначе ValueError (ошибка настройки — при запуске)
        # TODO: default_model = getattr(base, "default_model", DEFAULT_MODEL): базовый маршрутизатор
        #       из урока 1.4 мог быть ещё не написан. super().__init__ не вызывать с обязательными аргументами
        ...

    def route_with_tools(self, request: RouteRequest) -> tuple[RouteDecision, ToolSelection]:
        # 1. decision = self.base.route(request) — исключения базового маршрутизатора не перехватывать
        # 2. намерение: self.intent_of(request.text); любое исключение -> logger.exception(...),
        #    намерение None (сломанный классификатор не должен ронять запрос; набор будет безопасным)
        # 3. selection = select_tools(intent, request, self.registry)
        # 4. tool = registry.get(selection.primary). Если tool.sensitivity == "personal"
        #    и модель решения не проходит pd_allowed -> заменить модель на personal_model
        #    (в тексте вопроса «какой у меня остаток отпуска» персональных данных нет — они появятся
        #    в ОТВЕТЕ инструмента, поэтому детектор из rules.py их не видит);
        #    если fallback_model не проходит pd_allowed — убрать её (None)
        # 5. решение = dataclasses.replace(decision, model=..., fallback_model=..., tool=selection.primary,
        #    reason=...): reason = прежняя причина (если не пуста) + ";" + f"tool:{primary}:{selection.reason}",
        #    а при замене модели ещё + f";personal_tool:{primary}"
        # 6. вернуть (решение, selection); request не изменять, к сети не обращаться
        ...

    def route(self, request: RouteRequest) -> RouteDecision:
        # TODO: первый элемент route_with_tools(request)
        ...
