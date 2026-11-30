from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Mapping, Sequence

from app.economics.token_budget import TokenCounter
from app.routing.cost import ModelPrice
from app.structured.prompting import BuiltPrompt


__all__ = [
    "BLOCK_ORDER",
    "BLOCK_SEPARATOR",
    "DEFAULT_VOLATILE_PATTERNS",
    "ISSUE_VOLATILE_IN_PREFIX",
    "ISSUE_ORDER_VIOLATION",
    "ISSUE_PREFIX_TOO_SHORT",
    "ISSUE_UNSTABLE_SERIALIZATION",
    "ISSUE_PREFIX_CHANGED",
    "PromptBlock",
    "VolatileMatch",
    "PrefixAnalysis",
    "PrefixDiff",
    "CacheProfile",
    "LayoutIssue",
    "CacheabilityReport",
    "SavingsEstimate",
    "WarmupPlan",
    "prefix_fingerprint",
    "canonical_json",
    "serialize_tools",
    "blocks_from_built_prompt",
    "render_blocks",
    "find_volatile",
    "analyze_prefix",
    "diff_requests",
    "detect_unstable_serialization",
    "check_cacheability",
    "estimate_savings",
    "breakeven_hit_rate",
    "required_read_multiplier",
    "plan_warmup",
    "estimate_wave_cost",
]

# Канонический порядок блоков под префиксный кеш: самое стабильное — в начале,
# самое изменчивое — в конце. Схема извлечения живёт в блоке tools и тоже кешируется.
BLOCK_ORDER = ("tools", "system", "documents", "history", "question")

# Разделитель при склейке блоков в один текст запроса (одинаковый для всех запросов).
BLOCK_SEPARATOR = "\n\n"

# Коды проблем: по ним строятся алерты и ветки логики, а не по тексту сообщения.
ISSUE_VOLATILE_IN_PREFIX = "volatile_in_prefix"            # дата, имя, request id в стабильной части
ISSUE_ORDER_VIOLATION = "order_violation"                  # блоки идут не в порядке BLOCK_ORDER
ISSUE_PREFIX_TOO_SHORT = "prefix_too_short"                # стабильный префикс короче минимума провайдера
ISSUE_UNSTABLE_SERIALIZATION = "unstable_serialization"    # один смысл, разные байты (порядок ключей, пробелы)
ISSUE_PREFIX_CHANGED = "prefix_changed"                    # стабильный блок отличается от прошлого запроса

# Типичные изменчивые вставки: (вид, регулярное выражение). Список расширяемый.
DEFAULT_VOLATILE_PATTERNS: tuple[tuple[str, str], ...] = (
    ("timestamp", r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2})?"),
    ("date", r"\d{4}-\d{2}-\d{2}|\d{2}\.\d{2}\.\d{4}"),
    ("request_id", r"(?i)\b(?:request|req|trace)[_-]?id\b\s*[:=]?\s*[\w-]+"),
    ("uuid", r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"),
    ("user_name", r"(?i)\b(?:user|пользователь|сотрудник)\s*[:=]\s*[^\n]+"),
)


# --------------------------------------------------------------------------
# Типы результата (готово, не менять)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class PromptBlock:
    """Один блок запроса. stable=False — блок меняется от запроса к запросу by design
    (документ, вопрос): префикс кеша заканчивается перед первым таким блоком."""

    kind: str          # одно из BLOCK_ORDER
    text: str
    stable: bool = True


@dataclass(frozen=True)
class VolatileMatch:
    kind: str          # "date", "request_id", ...
    start: int         # смещение в тексте (в символах)
    end: int
    text: str


@dataclass(frozen=True)
class PrefixAnalysis:
    prefix_text: str                    # стабильный префикс (то, что может попасть в кеш)
    prefix_tokens: int
    total_tokens: int
    breaker: VolatileMatch | None       # изменчивая вставка, оборвавшая префикс; None — префикс оборван блоком stable=False или его нет
    breaker_block: int | None           # индекс блока, где префикс оборвался; None — весь запрос стабилен

    @property
    def stable_ratio(self) -> float:
        return self.prefix_tokens / self.total_tokens if self.total_tokens else 0.0


@dataclass(frozen=True)
class PrefixDiff:
    """Сравнение двух последовательных запросов побайтово."""

    identical: bool
    first_diff_byte: int | None         # смещение первого расхождения в UTF-8 байтах; None — запросы совпали
    first_diff_block: int | None        # индекс блока с расхождением (по первому запросу)
    first_diff_kind: str | None         # kind этого блока
    in_stable_block: bool               # расхождение внутри блока stable=True — кеш сломан
    common_prefix_text: str             # общий префикс (по символам, до расхождения)


@dataclass(frozen=True)
class CacheProfile:
    """Параметры провайдера для проверки. Значения берутся из документации конкретного
    провайдера и модели и могут меняться: в коде нет «правильных» чисел по умолчанию."""

    name: str
    min_prefix_tokens: int = 0          # короче — префикс не кешируется (у провайдеров порог разный)
    ttl_s: float | None = None          # время жизни записи; None — не проверяем
    write_multiplier: float = 1.0       # цена записи в кеш / обычная цена input (у части провайдеров > 1)
    explicit_breakpoints: bool = False  # True — точки кеша ставит клиент, False — провайдер сам


@dataclass(frozen=True)
class LayoutIssue:
    code: str
    message: str
    block_index: int | None = None


@dataclass(frozen=True)
class CacheabilityReport:
    cacheable: bool
    prefix_tokens: int
    total_tokens: int
    issues: tuple[LayoutIssue, ...] = ()

    @property
    def codes(self) -> set[str]:
        return {i.code for i in self.issues}


@dataclass(frozen=True)
class SavingsEstimate:
    cost_without_cache_rub: float       # на весь набор запросов, если кеша нет
    cost_with_cache_rub: float
    saved_rub: float
    saved_ratio: float                  # saved / without, доля 0..1
    reduction_factor: float             # without / with: «в сколько раз дешевле»
    prefix_cost_ratio: float            # стоимость префикса с кешем / без кеша, на один запрос


@dataclass(frozen=True)
class WarmupPlan:
    waves: tuple[tuple[str, ...], ...]  # волны запросов; внутри волны — параллельно, волны — последовательно
    warmup_ids: tuple[str, ...]         # запросы, которые прогревают кеш (по одному на уникальный префикс)


def prefix_fingerprint(prefix_text: str) -> str:
    """Короткий отпечаток префикса (готово): ключ для группировки запросов при прогреве."""
    return hashlib.sha256(prefix_text.encode("utf-8")).hexdigest()[:16]


# --------------------------------------------------------------------------
# Стабильная сериализация и сборка блоков
# --------------------------------------------------------------------------


def canonical_json(value: object) -> str:
    # TODO: байтово стабильная сериализация: json.dumps с sort_keys=True,
    #       компактными separators=(",", ":") и ensure_ascii=False.
    #       Один и тот же смысл -> одна и та же строка при любом порядке ключей в исходном dict.
    ...


def serialize_tools(tools: Sequence[Mapping[str, object]]) -> str:
    # TODO: фиксированный порядок tools: отсортировать по имени инструмента
    #       (поле "name", а если его нет — по полю ["function"]["name"]); инструмент без имени -> ValueError.
    #       Затем каждый инструмент и весь список — через canonical_json.
    #       Порядок, в котором tools пришли в функцию, не должен влиять на результат.
    ...


def blocks_from_built_prompt(
    prompt: BuiltPrompt,
    *,
    tools: Sequence[Mapping[str, object]] | None = None,
    documents: Sequence[str] = (),
) -> list[PromptBlock]:
    # TODO: собрать блоки в порядке BLOCK_ORDER из BuiltPrompt (урок 2.1):
    #       tools (serialize_tools, stable=True; пропустить, если tools пуст) ->
    #       system (prompt.system, stable=True; пропустить, если пусто) ->
    #       documents (каждый документ — свой блок, stable=False) ->
    #       history (сообщения assistant и все user-сообщения, кроме последнего, stable=False) ->
    #       question (последнее user-сообщение, stable=False).
    #       Пустые блоки не создавать.
    ...


def render_blocks(blocks: Sequence[PromptBlock]) -> str:
    # TODO: склеить text блоков через BLOCK_SEPARATOR в порядке следования
    ...


# --------------------------------------------------------------------------
# Изменчивые вставки и стабильный префикс
# --------------------------------------------------------------------------


def find_volatile(
    text: str,
    patterns: Sequence[tuple[str, str]] = DEFAULT_VOLATILE_PATTERNS,
) -> list[VolatileMatch]:
    # TODO: найти все вставки по регулярным выражениям (re.finditer), вернуть отсортированными
    #       по start. Если два шаблона пересекаются (timestamp и date на одной дате) —
    #       оставить более раннюю/длинную вставку, пересечения не дублировать.
    ...


def analyze_prefix(
    blocks: Sequence[PromptBlock],
    counter: TokenCounter,
    patterns: Sequence[tuple[str, str]] = DEFAULT_VOLATILE_PATTERNS,
) -> PrefixAnalysis:
    # TODO: идти по блокам по порядку:
    #       - блок stable=False -> префикс заканчивается перед ним (breaker=None, breaker_block=индекс);
    #       - в блоке stable=True есть изменчивая вставка -> префикс заканчивается ПЕРЕД ней
    #         (в префикс идёт текст блока до match.start; breaker=первая вставка);
    #       - иначе блок целиком в префиксе.
    #       prefix_text — склейка через BLOCK_SEPARATOR (как в render_blocks);
    #       prefix_tokens = counter.count(prefix_text), total_tokens = counter.count(render_blocks(blocks)).
    #       Пустой префикс -> prefix_tokens == 0.
    ...


# --------------------------------------------------------------------------
# Сравнение запросов и нестабильная сериализация
# --------------------------------------------------------------------------


def diff_requests(previous: Sequence[PromptBlock], current: Sequence[PromptBlock]) -> PrefixDiff:
    # TODO: сравнить render_blocks(previous) и render_blocks(current) в UTF-8 байтах
    #       (не по символам: кириллица занимает 2 байта).
    #       Найти первое расхождение, определить блок по первому запросу и его kind,
    #       in_stable_block = блок.stable. Если один запрос — префикс другого, расхождение
    #       начинается там, где кончился короткий. Совпали полностью -> identical=True, остальное None/"".
    ...


def detect_unstable_serialization(previous_raw: str, current_raw: str) -> bool:
    # TODO: True, если строки отличаются, но смысл тот же: json.loads даёт равные структуры
    #       (другой порядок ключей, пробелы) ИЛИ оба документа — списки, которые отличаются только
    #       порядком элементов верхнего уровня (переставленные tools; сравнивать через canonical_json элементов).
    #       Одинаковые строки -> False; смысл изменился -> False; невалидный JSON -> False.
    ...


# --------------------------------------------------------------------------
# Проверка кешируемости
# --------------------------------------------------------------------------


def check_cacheability(
    blocks: Sequence[PromptBlock],
    counter: TokenCounter,
    profile: CacheProfile,
    *,
    previous: Sequence[PromptBlock] | None = None,
    patterns: Sequence[tuple[str, str]] = DEFAULT_VOLATILE_PATTERNS,
) -> CacheabilityReport:
    # TODO: собрать проблемы (LayoutIssue) в порядке обнаружения:
    #       1. ISSUE_ORDER_VIOLATION — порядок kind не соответствует BLOCK_ORDER
    #          (kind вне BLOCK_ORDER -> ValueError);
    #       2. ISSUE_VOLATILE_IN_PREFIX — analyze_prefix нашёл breaker (block_index = breaker_block);
    #       3. ISSUE_PREFIX_TOO_SHORT — prefix_tokens < profile.min_prefix_tokens;
    #       4. если передан previous: diff_requests; расхождение в stable-блоке ->
    #          ISSUE_UNSTABLE_SERIALIZATION, когда JSON блока tools (или другого stable-блока,
    #          который парсится как JSON) тот же по смыслу, иначе ISSUE_PREFIX_CHANGED.
    #       cacheable == False при любой проблеме, кроме ISSUE_ORDER_VIOLATION: порядок блоков кеш сам
    #       не ломает, но сокращает префикс, поэтому это предупреждение, а не блокер.
    ...


# --------------------------------------------------------------------------
# Экономика кеша
# --------------------------------------------------------------------------


def estimate_savings(
    *,
    prefix_tokens: int,
    variable_tokens: int,
    output_tokens: int,
    price: ModelPrice,
    hit_rate: float,
    requests: int = 1,
    write_multiplier: float = 1.0,
) -> SavingsEstimate:
    # TODO: цены в ₽ за млн токенов берутся из ModelPrice (app/routing/cost.py);
    #       цена чтения кеша = price.cached_input_per_mtok, а если она None — input_per_mtok
    #       (кеширования нет, экономии нет).
    #       Цена записи = input_per_mtok * write_multiplier.
    #       Без кеша: requests * (prefix+variable)*input + output*output_price.
    #       С кешем (в среднем): префикс стоит hit_rate*чтение + (1-hit_rate)*запись,
    #       variable — по обычной цене input, output — по output_price.
    #       Проверки: hit_rate в [0, 1], токены и requests >= 0, write_multiplier > 0 -> иначе ValueError.
    #       prefix_cost_ratio — доля стоимости префикса с кешем относительно без кеша.
    #       reduction_factor = without / with (если with == 0 — float("inf")).
    ...


def breakeven_hit_rate(price: ModelPrice, write_multiplier: float = 1.0) -> float:
    # TODO: hit rate, при котором кеш не дороже его отсутствия:
    #       h*read + (1-h)*write == input  =>  h = (write - input) / (write - read).
    #       Если write <= input — кеш не дороже при любом hit rate -> 0.0.
    #       Если read >= write (кеш ничего не даёт) и write > input -> ValueError.
    ...


def required_read_multiplier(target_factor: float, hit_rate: float, write_multiplier: float = 1.0) -> float | None:
    # TODO: во сколько раз цена чтения кеша должна быть ниже обычной (доля r от input), чтобы
    #       стоимость префикса упала в target_factor раз при данном hit rate:
    #       (1-h)*write + h*r = 1/target  =>  r = (1/target - (1-h)*write) / h.
    #       Если r <= 0 — цель недостижима при любой скидке -> None.
    #       target_factor <= 0 или hit_rate не в (0, 1] -> ValueError.
    ...


# --------------------------------------------------------------------------
# Прогрев кеша
# --------------------------------------------------------------------------


def plan_warmup(
    prefix_keys: Mapping[str, str],
    *,
    max_parallel: int,
) -> WarmupPlan:
    # TODO: prefix_keys — {request_id: ключ префикса} (например, prefix_fingerprint стабильной части).
    #       Прогревающие запросы — ПЕРВЫЙ по порядку словаря запрос каждого уникального префикса.
    #       Сначала идут волны прогрева: прогревающие запросы пачками по max_parallel (один прогрев на префикс);
    #       затем волны остальных запросов тоже пачками по max_parallel, порядок сохраняется.
    #       Волны выполняются строго последовательно: следующая стартует, когда завершилась предыдущая.
    #       Прогревающий запрос не повторяется в следующих волнах.
    #       max_parallel < 1 -> ValueError. Пустой вход -> пустой план (waves == (), warmup_ids == ()).
    ...


def estimate_wave_cost(
    *,
    requests: int,
    prefix_tokens: int,
    price: ModelPrice,
    write_multiplier: float = 1.0,
    warmed: bool,
) -> float:
    # TODO: стоимость ПРЕФИКСА для параллельной волны из requests запросов (₽):
    #       warmed=False — кеш холодный и все запросы стартуют одновременно: каждый платит запись;
    #       warmed=True — один запрос платит запись (прогрев), остальные читают кеш.
    #       Цены — как в estimate_savings. requests <= 0 -> 0.0.
    ...
