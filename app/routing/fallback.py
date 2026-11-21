from __future__ import annotations

import logging
import math
import threading
import time
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Collection, Iterable, Mapping

from app.routing.latency_guard import DeadlineExceeded
from app.routing.objectives import CONTEXT_MARGIN, RELAXABLE
from app.routing.router import RouteDecision

__all__ = [
    "DEFAULT_FALLBACKS_PATH",
    "MAX_CHAIN_LENGTH",
    "MIN_ATTEMPT_S",
    "RETRY_AFTER_MAX_S",
    "ALERT_SHARE",
    "ALERT_MIN_REQUESTS",
    "FALLBACK_SOURCE",
    "ACTION_RETRY",
    "ACTION_FALLBACK",
    "ACTION_STOP",
    "ACTION_BIGGER_CONTEXT",
    "KIND_CONNECTION",
    "KIND_TIMEOUT",
    "KIND_CONTEXT_LENGTH",
    "KIND_CONTENT_POLICY",
    "KIND_INSUFFICIENT_BALANCE",
    "EXHAUSTED_ACTIONS",
    "KNOWN_UNREGISTERED",
    "DEGRADED_NOTICE",
    "FallbackError",
    "ProviderError",
    "ErrorVerdict",
    "classify_error",
    "FallbackChain",
    "FallbackBook",
    "fallbacks_from_dict",
    "load_fallbacks",
    "ContextSpec",
    "pick_bigger_context",
    "attempt_timeout_s",
    "Attempt",
    "FallbackResult",
    "call_with_fallback",
    "make_admit",
    "attach_fallback",
    "exhausted_action",
    "FallbackStats",
    "ModelFacts",
    "Issue",
    "facts_from_raw",
    "check_consistency",
]

logger = logging.getLogger(__name__)

DEFAULT_FALLBACKS_PATH = Path(__file__).with_name("fallbacks.yaml")

MAX_CHAIN_LENGTH = 3          # основная модель + не больше двух запасных
MIN_ATTEMPT_S = 0.5           # меньше этого остатка срока новую попытку не начинаем
RETRY_AFTER_MAX_S = 1.0       # 429 с «подождите» не дольше секунды — кандидат на повтор (урок 6.2)
ALERT_SHARE = 0.01            # доля ответов запасными моделями, выше которой зажигается тревога
ALERT_MIN_REQUESTS = 50       # на меньшей выборке долю не оцениваем
FALLBACK_SOURCE = "fallback"  # источник замены для PolicyRouter.substitute (попадает в reason)

# Что делать с ошибкой вызова (результат classify_error).
ACTION_RETRY = "retry"                          # повторить на той же модели (сами повторы — урок 6.2)
ACTION_FALLBACK = "fallback"                    # перейти к следующей модели цепочки
ACTION_STOP = "stop"                            # остановиться: запасная модель ошибку не исправит
ACTION_BIGGER_CONTEXT = "reroute_bigger_context"  # не «следующая в цепочке», а модель с большим контекстом

# Виды ошибок, которые клиент модели может указать явно (ProviderError.kind).
KIND_CONNECTION = "connection"
KIND_TIMEOUT = "timeout"
KIND_CONTEXT_LENGTH = "context_length"
KIND_CONTENT_POLICY = "content_policy"
KIND_INSUFFICIENT_BALANCE = "insufficient_balance"

EXHAUSTED_ACTIONS = ("ocr_local", "queue_async", "honest_refusal")

# Модели, которые есть в capabilities.yaml, но намеренно не внесены в models.yaml (тест реестра требует ровно 3).
# Для них check_consistency даёт предупреждение, а не ошибку; запасной моделью они быть не могут.
KNOWN_UNREGISTERED = frozenset({"code-local"})

DEGRADED_NOTICE = (
    "Сейчас отвечает упрощённая модель: основная временно недоступна. "
    "Для решений с финансовыми или юридическими последствиями дождитесь основной."
)

OUTCOME_OK = "ok"
OUTCOME_FAILED = "failed"
OUTCOME_SKIPPED = "skipped"
OUTCOME_STOPPED = "stopped"


class FallbackError(ValueError):
    """Цепочка или файл цепочек составлены неверно. Сообщение называет модель."""


class ProviderError(Exception):
    """Ошибка обращения к провайдеру. Тестовые клиенты-заглушки бросают именно её."""

    def __init__(
        self,
        message: str = "",
        *,
        status: int | None = None,
        kind: str | None = None,
        retry_after_s: float | None = None,
    ) -> None:
        # TODO: передать message в super().__init__ и сохранить status, kind и retry_after_s
        #       в атрибуты с теми же именами
        ...


@dataclass(frozen=True)
class ErrorVerdict:
    action: str                        # ACTION_RETRY / ACTION_FALLBACK / ACTION_STOP / ACTION_BIGGER_CONTEXT
    code: str                          # короткий код причины для журнала и метрик
    retry_after_s: float | None = None


def classify_error(error: BaseException) -> ErrorVerdict:
    # Чистая функция: решает, что делать с ошибкой вызова. Порядок проверок важен.
    # TODO: DeadlineExceeded (срок запроса вышел) -> ACTION_STOP, код "deadline_exceeded": переключаться некуда
    # TODO: ProviderError — сначала смотрим kind, затем status:
    #   kind KIND_CONNECTION -> ACTION_FALLBACK, код "connection";  KIND_TIMEOUT -> ACTION_FALLBACK, "timeout";
    #   KIND_CONTEXT_LENGTH -> ACTION_BIGGER_CONTEXT, "context_length";
    #   KIND_CONTENT_POLICY -> ACTION_STOP, "content_policy";
    #   KIND_INSUFFICIENT_BALANCE -> ACTION_STOP, "insufficient_balance"
    #   status 429 -> код "rate_limited", retry_after_s из ошибки; ACTION_RETRY, если retry_after_s задан и
    #                 <= RETRY_AFTER_MAX_S, иначе ACTION_FALLBACK
    #   status 408 -> ACTION_FALLBACK, "timeout";  500..599 -> ACTION_FALLBACK, "server_error"
    #   400 и 422 -> ACTION_STOP, "bad_request";  401 -> "auth";  403 -> "forbidden";
    #   402 -> "insufficient_balance";  404 -> "model_not_found" (все — ACTION_STOP);
    #   любой другой 4xx -> ACTION_STOP, "client_error"
    #   ни kind, ни понятного status (в том числе bool вместо числа) -> ACTION_STOP, "unknown_error"
    # TODO: встроенный TimeoutError (в том числе asyncio.TimeoutError) -> ACTION_FALLBACK, "timeout";
    #       ConnectionError (и ConnectionResetError) -> ACTION_FALLBACK, "connection"
    # TODO: всё остальное — ошибка в НАШЕМ коде (KeyError, TypeError...) -> ACTION_STOP, "unknown_error":
    #       запасная модель чужой баг не исправит, а переключение его скроет
    ...


@dataclass(frozen=True)
class FallbackChain:
    primary: str
    fallbacks: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        # TODO: fallbacks, пришедшие списком, привести к tuple (object.__setattr__: класс frozen)
        # TODO: FallbackError с именем основной модели, если: имя пустое или не строка; в цепочке есть пустое имя;
        #       модель повторяется (в том числе запасная совпадает с основной); всего моделей больше MAX_CHAIN_LENGTH
        ...

    def models(self) -> tuple[str, ...]:
        # TODO: основная модель и запасные по порядку
        ...

    def after(self, model: str) -> tuple[str, ...]:
        # TODO: модели цепочки после model; model нет в цепочке -> ValueError
        ...


@dataclass(frozen=True)
class FallbackBook:
    chains: Mapping[str, FallbackChain]
    exhausted: Mapping[str, str] = field(default_factory=dict)   # код нарушения -> действие из EXHAUSTED_ACTIONS

    def chain_for(self, model: str) -> FallbackChain:
        # TODO: цепочка основной модели model; если её нет в книге — цепочка без запасных: FallbackChain(model)
        ...

    def names(self) -> list[str]:
        # TODO: основные модели в порядке файла
        ...


def fallbacks_from_dict(raw: Mapping[str, Any]) -> FallbackBook:
    # TODO: верхний уровень — только ключи version (необязателен), chains (обязателен, непустой словарь),
    #       exhausted (необязателен, словарь); лишний ключ или не словарь -> FallbackError
    # TODO: chains: имя -> список имён; не список -> FallbackError; каждую пару превратить в FallbackChain
    # TODO: exhausted: значение не из EXHAUSTED_ACTIONS -> FallbackError с названием кода
    ...


def load_fallbacks(path: str | Path = DEFAULT_FALLBACKS_PATH) -> FallbackBook:
    # TODO: import yaml внутри функции; yaml.safe_load, файл в UTF-8
    # TODO: пустой файл или не словарь на верхнем уровне -> FallbackError; иначе fallbacks_from_dict(...)
    ...


@dataclass(frozen=True)
class ContextSpec:
    max_context: int          # вход + выход, токенов
    max_output: int
    chars_per_token: float    # знаков русского текста на токен (урок 2.1)

    def fits(self, input_chars: int, output_tokens: int = 0) -> bool:
        # TODO: входные токены = ceil(input_chars * CONTEXT_MARGIN / chars_per_token) (0 знаков -> 0);
        #       True, если входные + output_tokens <= max_context И output_tokens <= max_output
        #       (та же формула, что в ModelCapabilities.fits, урок 5.2)
        ...


def pick_bigger_context(
    input_chars: int,
    output_tokens: int,
    specs: Mapping[str, ContextSpec],
    tried: Collection[str] = (),
) -> str | None:
    # TODO: среди моделей, которых нет в tried и в которые запрос помещается (spec.fits), выбрать с наименьшим
    #       max_context (при равенстве — по имени): зачем брать самую большую, если хватает поменьше
    # TODO: подходящих нет -> None. Порядок цепочки здесь не важен: «следующая» модель может быть меньше упавшей
    ...


def attempt_timeout_s(remaining_s: float, models_left: int, first_share: float = 0.5) -> float:
    # TODO: first_share вне (0, 1] -> ValueError
    # TODO: remaining_s <= 0 -> 0.0
    # TODO: models_left <= 0 (это последняя модель) -> весь остаток; иначе remaining_s * first_share:
    #       зависшая основная модель не должна съесть срок, оставленный запасной
    ...


@dataclass(frozen=True)
class Attempt:
    model: str
    outcome: str            # "ok" / "failed" / "skipped" (отклонена ограничениями) / "stopped" (цепочка остановлена)
    code: str = ""          # код ошибки или коды нарушений через запятую
    elapsed_s: float = 0.0
    relaxed: str = ""       # коды ослабленных ограничений, если модель допущена как исключение


@dataclass(frozen=True)
class FallbackResult:
    ok: bool
    primary: str
    model: str | None = None                  # модель, давшая ответ
    value: Any = None
    attempts: tuple[Attempt, ...] = ()
    reason: str = ""                          # сегменты для reason решения, через ";"
    stop_code: str | None = None              # причина остановки (ACTION_STOP, срок, нет модели с большим контекстом)
    exhausted_codes: tuple[str, ...] = ()     # коды нарушений, из-за которых запасные модели отклонены
    error: BaseException | None = None        # последняя ошибка вызова

    @property
    def degraded(self) -> bool:
        # TODO: True, если ответ получен (ok) НЕ от основной модели
        ...


def call_with_fallback(
    chain: FallbackChain,
    call: Callable[[str, float | None], Any],
    *,
    admit: Callable[[str], Iterable[str]] | None = None,
    relaxable: Collection[str] = (),
    remaining_s: Callable[[], float] | None = None,
    specs: Mapping[str, ContextSpec] | None = None,
    input_chars: int = 0,
    output_tokens: int = 0,
    first_share: float = 0.5,
    clock: Callable[[], float] = time.monotonic,
) -> FallbackResult:
    # call(model, timeout_s) — вызов клиента модели; бросает ProviderError или встроенные исключения.
    # admit(model) — коды нарушений жёстких ограничений ДЛЯ ЗАПАСНОЙ модели (пусто — допустима);
    #   в приложении её строит make_admit поверх PolicyRouter.substitute.
    # TODO: идти по chain.models() по порядку. Основную модель admit не проверяет (её выбрал маршрутизатор),
    #       запасную — всегда. admit бросила исключение -> logger.exception(...) и коды ("admit_error",)
    # TODO: коды нарушений непусты -> если ВСЕ они входят в relaxable, модель допускается как исключение
    #       (Attempt.relaxed = коды через запятую); иначе Attempt(model, "skipped", коды через запятую),
    #       коды копятся (без повторов, в порядке появления), переходим к следующей модели
    # TODO: remaining_s задан: остаток < MIN_ATTEMPT_S -> Attempt(model, "stopped", "deadline_exceeded"),
    #       результат ok=False, stop_code="deadline_exceeded"; иначе таймаут вызова = attempt_timeout_s(остаток,
    #       сколько моделей осталось в очереди, first_share). remaining_s не задан -> timeout None
    # TODO: вызвать call(model, timeout) и замерить время через clock. Успех -> Attempt(model, "ok", "", время,
    #       relaxed), результат ok=True, model, value
    # TODO: исключение -> classify_error:
    #   ACTION_RETRY и ACTION_FALLBACK -> Attempt(model, "failed", код, время), к следующей модели
    #       (повторов на одной модели в этом уроке нет — их добавит урок 6.2)
    #   ACTION_STOP -> Attempt(model, "stopped", код), результат ok=False, stop_code=код, error=исключение
    #   ACTION_BIGGER_CONTEXT -> Attempt(model, "failed", "context_length"); target = pick_bigger_context(...,
    #       tried=все уже опробованные и отклонённые модели), если задан specs; target нет -> остановка с
    #       stop_code="context_length"; иначе очередь становится [target] (остаток цепочки отбрасывается:
    #       следующая модель цепочки с тем же размером контекста снова упадёт). target тоже проходит admit
    # TODO: цепочка кончилась без ответа -> ok=False, exhausted_codes = накопленные коды нарушений, error = последняя
    #       ошибка вызова
    # TODO: reason — сегменты через ";" в порядке попыток, без ведущей ";":
    #       "failed:<модель>:<код>", "skipped:<модель>:<коды>", "stop:<модель>:<код>"; после успешного ответа
    #       НЕ основной модели — "served_by:<модель>" и, если ослаблялись ограничения, "relaxed:<модель>:<коды>";
    #       при исчерпании цепочки в конце "exhausted". Ответ основной модели с первой попытки — пустая строка
    # TODO: call_with_fallback не бросает исключений наружу: любой сбой превращается в FallbackResult
    ...


def make_admit(
    policy_router: Any,
    request: Any,
    decision: RouteDecision,
    source: str = FALLBACK_SOURCE,
) -> Callable[[str], tuple[str, ...]]:
    # Мост к уроку 5.4: жёсткие ограничения запроса перепроверяет PolicyRouter.substitute, а не наш код.
    # TODO: вернуть функцию admit(model) -> tuple[str, ...]:
    #   result = policy_router.substitute(request, decision, model, source)
    #   последний сегмент result.reason (после последней ";") начинается с
    #   f"substitution_rejected:{source}:{model}:" -> коды после этого префикса (через запятую);
    #   иначе замена принята (или model совпала с моделью решения) -> пустой кортеж
    # TODO: substitute бросила исключение -> logger.exception(...) и ("substitute_error",): ломаемся в безопасную сторону
    ...


def attach_fallback(
    decision: RouteDecision,
    book: FallbackBook,
    admit: Callable[[str], Iterable[str]] | None = None,
) -> RouteDecision:
    # Поле RouteDecision.fallback_model (урок 1.4) — первая допустимая запасная модель; вся цепочка — в книге.
    # TODO: цепочка = book.chain_for(decision.model); первая запасная, для которой admit не вернул нарушений
    #       (admit=None — первая запасная), иначе None
    # TODO: совпало с decision.fallback_model -> вернуть decision (тот же объект); иначе dataclasses.replace
    #       (причину reason не менять)
    ...


def exhausted_action(codes: Iterable[str], table: Mapping[str, str]) -> str:
    # Цепочка исчерпана — что делать с запросом: распознать фото на своём сервере, поставить в очередь или отказать.
    # TODO: первый из codes (в порядке аргумента), который есть в table, -> table[код]
    # TODO: ни одного нет -> table.get("default", "honest_refusal")
    ...


class FallbackStats:
    """Счётчики запасных моделей для GET /metrics/routing и тревог."""

    def __init__(self) -> None:
        # TODO: блокировка threading.Lock; счётчики: запросов, ответов запасной моделью, неудач (ok=False),
        #       ответов по моделям, ошибок вида "<модель>:<код>" (Counter)
        ...

    def record(self, result: FallbackResult) -> None:
        # TODO: учесть один результат под блокировкой: запрос; ok -> ответ модели (result.model),
        #       degraded -> ещё и запасной; не ok -> неудача; каждую попытку "failed" -> счётчик "<модель>:<код>"
        ...

    def degraded_share(self) -> float:
        # TODO: доля ответов запасной моделью среди ВСЕХ запросов; запросов нет -> 0.0
        ...

    def should_alert(self, threshold: float = ALERT_SHARE, min_requests: int = ALERT_MIN_REQUESTS) -> bool:
        # TODO: запросов меньше min_requests -> False; иначе доля СТРОГО больше threshold
        ...

    def snapshot(self) -> dict[str, Any]:
        # TODO: {"requests", "degraded", "failed", "degraded_share" (4 знака), "served_by": {модель: число},
        #       "errors": {"<модель>:<код>": число}} — словари отсортированы по ключу
        ...


@dataclass(frozen=True)
class ModelFacts:
    """Факты о модели из одного файла. None — файл этого факта не хранит."""

    name: str
    max_context: int | None = None
    max_output: int | None = None
    personal_data_allowed: bool | None = None
    images: bool | None = None


@dataclass(frozen=True)
class Issue:
    code: str
    model: str
    severity: str          # "error" или "warning"
    detail: str = ""


def facts_from_raw(source: str, raw: Mapping[str, Any]) -> dict[str, ModelFacts]:
    # source: "registry" (models.yaml), "capabilities" (capabilities.yaml) или "profiles" (model_profiles.yaml);
    # raw — результат yaml.safe_load. Парсить нужно именно сырые словари, а не классы других уроков:
    # проверка должна работать, даже если те классы сломаны.
    # TODO: другой source -> ValueError; нет ключа models -> {}; модели с enabled: false пропустить
    # TODO: registry: context_window, max_output_tokens, personal_data_allowed (images = None)
    #       capabilities: max_context, max_output, personal_data_allowed, images = "image" in modalities
    #       profiles: max_context, personal_data_allowed, images (max_output = None)
    ...


def check_consistency(
    facts: Mapping[str, Mapping[str, ModelFacts]],
    book: FallbackBook,
    *,
    known_unregistered: Collection[str] = KNOWN_UNREGISTERED,
) -> list[Issue]:
    # facts: источник -> {имя -> ModelFacts}. Реестр — источник "registry"; "capabilities" и "profiles" необязательны.
    # Чистая функция. Правила, в этом порядке (внутри правила — по имени модели):
    # TODO: 1. модель встречается в любом источнике, в цепочках (основная или запасная), но её нет в реестре:
    #       запасная -> Issue("chain_member_unregistered", ..., "error");
    #       иначе в known_unregistered -> Issue("not_in_registry", ..., "warning");
    #       иначе Issue("not_in_registry", ..., "error")
    # TODO: 2. для "capabilities" и "profiles" (если источник передан): модель из реестра без записи ->
    #       Issue("missing_in_capabilities" / "missing_in_profiles", ..., "error")
    # TODO: 3. для каждой модели и каждого факта (max_context, max_output, personal_data_allowed, images):
    #       непустые значения из разных источников различаются -> Issue("mismatch:<факт>", модель, "error",
    #       detail="registry=..., capabilities=...") — источники в порядке registry, capabilities, profiles
    # TODO: 4. по каждой основной модели книги (по имени): запасных нет -> Issue("no_fallback", ..., "warning");
    #       последняя запасная не допущена к ПДн (или допуск неизвестен) -> Issue("chain_ends_unsafe", ..., "error").
    #       Допуск берётся из первого источника, где он задан: registry, capabilities, profiles
    ...
