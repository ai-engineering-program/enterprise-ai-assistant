from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Mapping, Sequence

from app.routing.cost import CostCalculator, TokenUsage


__all__ = [
    "INPUT_COMPONENTS",
    "OTHER",
    "OUTPUT",
    "LOG_PREFIX",
    "CHARS_PER_TOKEN",
    "PromptParts",
    "PromptTokens",
    "ComponentLine",
    "ComponentBreakdown",
    "estimate_tokens",
    "estimate_prompt_tokens",
    "build_breakdown",
    "merge_breakdowns",
    "log_breakdown",
    "account_request",
]

logger = logging.getLogger(__name__)

# Порядок составляющих входа — это порядок в запросе к модели: сначала стабильное начало
# (системная инструкция, описания инструментов), потом изменчивое. Кешируется именно начало.
INPUT_COMPONENTS = ("system", "tools", "history", "rag", "question")
OTHER = "other"      # входные токены, которых нет ни в одной составляющей (разметка, ошибка оценки)
OUTPUT = "output"    # выходные токены
LOG_PREFIX = "cost_breakdown "

# Символов на токен для русского текста (урок 2.1). Для неизвестной модели берём худший случай.
CHARS_PER_TOKEN = {"strong-default": 2.4, "mid-domestic": 3.8, "small-local": 2.8}
DEFAULT_CHARS_PER_TOKEN = 2.4


@dataclass(frozen=True)
class PromptParts:
    """Тексты составляющих запроса к модели. Только для подсчёта токенов — в журнал не попадают."""

    system: str = ""
    tools: str = ""      # описания инструментов, как они уходят в запрос (JSON-схемы)
    history: str = ""
    rag: str = ""
    question: str = ""


@dataclass(frozen=True)
class PromptTokens:
    """Число токенов по составляющим входа."""

    system: int = 0
    tools: int = 0
    history: int = 0
    rag: int = 0
    question: int = 0

    @property
    def total(self) -> int:
        # TODO: сумма всех пяти составляющих
        ...

    def as_dict(self) -> dict[str, int]:
        # TODO: {имя: токены} в порядке INPUT_COMPONENTS
        ...


@dataclass(frozen=True)
class ComponentLine:
    """Одна строка разбивки: сколько токенов, сколько из них из кеша и сколько это стоит (₽)."""

    tokens: int
    cached_tokens: int
    cost: float


@dataclass(frozen=True)
class ComponentBreakdown:
    """Стоимость запроса (или нескольких обращений к модели), разложенная по составляющим."""

    model: str
    lines: Mapping[str, ComponentLine]   # ключи: INPUT_COMPONENTS + OTHER + OUTPUT, в таком порядке
    calls: int = 1                       # сколько обращений к модели вошло в разбивку

    @property
    def total_cost(self) -> float:
        # TODO: сумма cost по всем строкам
        ...

    @property
    def input_tokens(self) -> int:
        # TODO: сумма tokens по всем строкам, кроме OUTPUT
        ...

    @property
    def output_tokens(self) -> int:
        # TODO: tokens строки OUTPUT
        ...

    @property
    def cached_tokens(self) -> int:
        # TODO: сумма cached_tokens по всем строкам
        ...

    def share(self, name: str) -> float:
        # TODO: доля строки в общей стоимости (0..1); если общая стоимость нулевая — 0.0
        ...

    def dominant(self) -> str:
        # TODO: имя строки с наибольшей стоимостью; при равенстве — та, что раньше в порядке строк
        ...

    def to_log_dict(self) -> dict[str, object]:
        # TODO: словарь для журнала: model, calls, total_rub, input_tokens, output_tokens, cached_tokens
        #       и components = {имя: {"tokens": ..., "cached": ..., "cost_rub": ...}}
        # TODO: деньги округлить до 4 знаков; ТОЛЬКО числа и имя модели — никаких текстов (152-ФЗ)
        ...


def estimate_tokens(text: str, model: str = "strong-default") -> int:
    # TODO: пустой текст -> 0
    # TODO: иначе ceil(len(text) / символов_на_токен), но не меньше 1;
    #       символов на токен берём из CHARS_PER_TOKEN, для неизвестной модели — DEFAULT_CHARS_PER_TOKEN
    ...


def estimate_prompt_tokens(parts: PromptParts, model: str = "strong-default") -> PromptTokens:
    # TODO: оценить токены каждой составляющей через estimate_tokens
    ...


def build_breakdown(
    calculator: CostCalculator,
    model: str,
    usage: TokenUsage,
    prompt: PromptTokens,
    batch: bool = False,
) -> ComponentBreakdown:
    # usage — «истина» (счётчики провайдера); prompt — наша оценка того, из чего состоит вход.
    # TODO: если prompt.total <= usage.input_tokens: составляющие как есть,
    #       OTHER = usage.input_tokens - prompt.total
    # TODO: если оценка больше фактического входа: пропорционально уменьшить составляющие
    #       (токены_i * usage.input_tokens // prompt.total), остаток от округления добавить
    #       к самой большой составляющей; OTHER = 0
    # TODO: кешированные токены (usage.cached_input_tokens) — это НАЧАЛО запроса: раздать их по строкам
    #       в порядке system, tools, history, rag, question, OTHER, пока не закончатся
    # TODO: стоимость каждой входной строки — calculator.calculate(model, TokenUsage(tokens, 0, cached), batch).total;
    #       строки OUTPUT — calculator.calculate(model, TokenUsage(0, usage.output_tokens), batch).total
    # TODO: в результате должны быть все 7 строк (5 составляющих, OTHER, OUTPUT) в этом порядке,
    #       а сумма стоимостей равна calculator.calculate(model, usage, batch).total
    # TODO: неизвестная модель -> UnknownModelError пробрасывается как есть
    ...


def merge_breakdowns(items: Sequence[ComponentBreakdown]) -> ComponentBreakdown:
    # TODO: пустой список -> ValueError
    # TODO: сложить tokens, cached_tokens и cost по одноимённым строкам, calls — сумма calls
    # TODO: model — общее имя; если модели разные (повтор ушёл на запасную) — имена через "+"
    #       в порядке первого появления без повторов
    ...


def log_breakdown(breakdown: ComponentBreakdown, request_id: str = "") -> None:
    # TODO: одна строка журнала уровня INFO в logger этого модуля:
    #       LOG_PREFIX + JSON (json.dumps(..., ensure_ascii=False, sort_keys=True))
    #       из breakdown.to_log_dict() и ключа "request_id"
    # TODO: в журнал не попадают тексты вопросов, ответов и документов, имена и идентификаторы сотрудников
    ...


def account_request(
    calculator: CostCalculator,
    model: str,
    parts: PromptParts,
    answer: str,
    *,
    usage: TokenUsage | None = None,
    request_id: str = "",
    batch: bool = False,
) -> ComponentBreakdown | None:
    # TODO: prompt = estimate_prompt_tokens(parts, model)
    # TODO: если usage не передан (реальной модели ещё нет) — собрать его из оценок:
    #       TokenUsage(prompt.total, estimate_tokens(answer, model))
    # TODO: breakdown = build_breakdown(...); log_breakdown(...); вернуть breakdown
    # TODO: при ЛЮБОМ исключении не пробрасывать его: logger.warning с request_id и ИМЕНЕМ типа ошибки
    #       (type(exc).__name__, без текста ошибки и без текстов запроса) и вернуть None —
    #       сломанный учёт не должен ронять /query
    ...
