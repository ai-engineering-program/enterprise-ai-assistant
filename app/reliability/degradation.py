from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from app.reliability.circuit_breaker import CODE_CIRCUIT_OPEN, OUTCOME_FAILURE, classify_failure
from app.reliability.deadline import remaining_s
from app.reliability.slo import OUTCOME_DEGRADED, OUTCOME_ERROR, OUTCOME_OK

__all__ = [
    "KIND_MODEL",
    "KIND_CACHE",
    "KIND_TEMPLATE",
    "KINDS",
    "LEVEL_PRIMARY",
    "LEVEL_ALT_MODEL",
    "LEVEL_LOCAL",
    "LEVEL_CACHE",
    "LEVEL_TEMPLATE",
    "LEVEL_NAMES",
    "CLASS_SIMPLE",
    "CLASS_MEDIUM",
    "CLASS_COMPLEX",
    "REQUEST_CLASSES",
    "SKIP_CLASS",
    "SKIP_PERSONAL_DATA",
    "SKIP_CIRCUIT_OPEN",
    "SKIP_NO_TIME",
    "SKIP_FILTER_ERROR",
    "ATTEMPT_ANSWERED",
    "ATTEMPT_SKIPPED",
    "ATTEMPT_MISS",
    "ATTEMPT_ERROR",
    "ATTEMPT_TIMEOUT",
    "CACHE_HIT",
    "CACHE_STALE",
    "DEFAULT_SHARE",
    "DEFAULT_RESERVE_S",
    "MIN_STEP_S",
    "DEFAULT_MAX_STALE_S",
    "SPAN_NAME",
    "ATTR_STEP",
    "ATTR_KIND",
    "ATTR_LEVEL",
    "ATTR_LEVEL_NAME",
    "ATTR_DEGRADED",
    "ATTR_ATTEMPTS",
    "ATTR_SKIPPED",
    "ATTR_ELAPSED_S",
    "LadderRequest",
    "StepOutput",
    "StepRun",
    "StepFilter",
    "Step",
    "StepAttempt",
    "PlanEntry",
    "LadderAnswer",
    "LadderExhausted",
    "BreakerLike",
    "BreakerSource",
    "TextProvider",
    "CacheLike",
    "step_timeout_s",
    "model_step",
    "cache_step",
    "template_step",
    "DegradationLadder",
    "slo_outcome",
    "LadderReport",
    "analyze_ladder",
]

logger = logging.getLogger(__name__)

# Тип ступени: чем она отвечает.
KIND_MODEL = "model"        # вызов LLM (облачной или локальной): медленно, стоит денег, ходит по сети
KIND_CACHE = "cache"        # ответ из кэша: быстро, бесплатно, но может промахнуться
KIND_TEMPLATE = "template"  # шаблонный честный ответ: мгновенно и всегда; последняя ступень лестницы
KINDS = (KIND_MODEL, KIND_CACHE, KIND_TEMPLATE)

# Уровень деградации: 0 — основная модель, дальше хуже. Это рекомендуемые значения; Step.level — любое int >= 0.
LEVEL_PRIMARY = 0
LEVEL_ALT_MODEL = 1   # другая модель того же провайдера или другой провайдер
LEVEL_LOCAL = 2       # локальная модель (small-local из model_profiles.yaml)
LEVEL_CACHE = 3       # ответ из кэша
LEVEL_TEMPLATE = 4    # шаблон с честным сообщением
LEVEL_NAMES = {
    LEVEL_PRIMARY: "primary",
    LEVEL_ALT_MODEL: "alt_model",
    LEVEL_LOCAL: "local",
    LEVEL_CACHE: "cache",
    LEVEL_TEMPLATE: "template",
}

# Классы запроса — те же, что в app/routing/model_profiles.yaml.
CLASS_SIMPLE = "simple"
CLASS_MEDIUM = "medium"
CLASS_COMPLEX = "complex"
REQUEST_CLASSES = (CLASS_SIMPLE, CLASS_MEDIUM, CLASS_COMPLEX)

# Почему ступень пропущена (StepAttempt.code при ATTEMPT_SKIPPED).
SKIP_CLASS = "class_not_supported"
SKIP_PERSONAL_DATA = "personal_data"
SKIP_CIRCUIT_OPEN = CODE_CIRCUIT_OPEN
SKIP_NO_TIME = "no_time"
SKIP_FILTER_ERROR = "filter_error"

# Исход попытки одной ступени.
ATTEMPT_ANSWERED = "answered"
ATTEMPT_SKIPPED = "skipped"
ATTEMPT_MISS = "miss"        # ступень отработала, но ответа нет (промах кэша, пустой ответ модели)
ATTEMPT_ERROR = "error"
ATTEMPT_TIMEOUT = "timeout"

# Статусы ответа кэша: совпадают со STATUS_HIT / STATUS_STALE из app/cache/response_cache.py (курс 6).
CACHE_HIT = "hit"
CACHE_STALE = "stale"

DEFAULT_SHARE = 0.5              # какую долю остатка срока получает модельная ступень, если позади есть ещё модельные
DEFAULT_RESERVE_S = 0.0          # сколько секунд срока оставить на кэш и шаблон
MIN_STEP_S = 0.5                 # меньше этого времени модельную ступень не начинаем
DEFAULT_MAX_STALE_S = 6 * 3600.0  # как у DEGRADED_MAX_STALE_S курса 6: кэш при сбое может быть старше TTL

# Имена для tracing курса 8.
SPAN_NAME = "reliability.degradation.answer"
ATTR_STEP = "reliability.degradation.step"
ATTR_KIND = "reliability.degradation.kind"
ATTR_LEVEL = "reliability.degradation.level"
ATTR_LEVEL_NAME = "reliability.degradation.level_name"
ATTR_DEGRADED = "reliability.degradation.degraded"
ATTR_ATTEMPTS = "reliability.degradation.attempts"
ATTR_SKIPPED = "reliability.degradation.skipped"
ATTR_ELAPSED_S = "reliability.degradation.elapsed_s"


# --------------------------------------------------------------------------------------------------
# Данные и протоколы (готово, не менять)
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class LadderRequest:
    """Запрос глазами лестницы: текст и признаки, по которым решается допустимость ступеней."""

    prompt: str
    request_class: str = CLASS_SIMPLE        # simple / medium / complex
    personal_data: bool = False              # в запросе есть персональные данные
    tenant: str = ""
    acl_scopes: tuple[str, ...] = ()         # нужны ступени-кэшу для построения ключа


@dataclass(frozen=True)
class StepOutput:
    text: str
    age_s: float | None = None               # возраст ответа, если он взят из кэша


# run(request, timeout_s) -> ответ ступени или None («ответа нет», например промах кэша).
StepRun = Callable[[LadderRequest, "float | None"], Awaitable["StepOutput | None"]]

# Фильтр допустимости: вернуть код причины, чтобы ПРОПУСТИТЬ ступень, или None / "", чтобы допустить.
# Точка расширения: урок 4.2 подключает сюда матрицу «ступень × срез».
StepFilter = Callable[["Step", LadderRequest], "str | None"]


class BreakerLike(Protocol):
    """Минимум от Breaker из circuit_breaker.py (урок 3.1)."""

    def peek(self) -> bool: ...

    def acquire(self) -> Any: ...

    def release(self, permit: Any) -> None: ...

    def record_success(self, permit: Any = None, duration_s: float | None = None) -> None: ...

    def record_failure(self, permit: Any = None, duration_s: float | None = None, reason: str = "error") -> None: ...


class BreakerSource(Protocol):
    """Минимум от BreakerRegistry: breaker по ключу «провайдер:модель»."""

    def get(self, key: str) -> BreakerLike: ...


class TextProvider(Protocol):
    """Минимум от провайдера LLM: FakeProvider из faults.py (урок 1.2) и клиенты курса 5 подходят."""

    async def generate(self, prompt: str, *, max_tokens: int | None = None) -> Any: ...  # объект с полем .text


class CacheLike(Protocol):
    """Минимум от ResponseCache курса 6: lookup возвращает объект со статусом, значением и возрастом."""

    def lookup(self, query: str, ctx: Any, *, max_stale_s: float = 0.0) -> Any: ...  # .status / .value / .age_s


@dataclass(frozen=True)
class Step:
    name: str
    kind: str                                  # KIND_MODEL / KIND_CACHE / KIND_TEMPLATE
    level: int                                 # уровень деградации ответа этой ступени
    run: StepRun
    breaker_key: str | None = None             # ключ breaker'а «провайдер:модель»; None — ступень без breaker'а
    classes: frozenset[str] | None = None      # классы запроса, для которых ступень годится; None — для любых
    personal_data_ok: bool = False             # можно ли отдавать этой ступени запросы с персональными данными
    min_s: float = MIN_STEP_S                  # меньше такого времени ступень не начинаем
    cap_s: float | None = None                 # потолок времени на ступень
    domains: frozenset[str] = frozenset()      # домены отказа: зона, аккаунт, upstream
    notice: str = ""                           # пояснение пользователю для ответа этой ступени

    def __post_init__(self) -> None:
        # TODO: ValueError, если: имя пустое или не строка; kind не из KINDS; level не int (bool не годится) или < 0;
        #       min_s < 0; cap_s задан и <= 0; kind == KIND_MODEL и min_s <= 0 (модельная ступень без минимума
        #       времени может зависнуть без таймаута); classes задан и содержит что-то вне REQUEST_CLASSES или пуст
        # TODO: classes, пришедшие set/list, привести к frozenset, domains — тоже (object.__setattr__: класс frozen)
        ...

    def applies_to(self, request: LadderRequest) -> str | None:
        # TODO: статическая проверка применимости, без breaker'а и времени. Вернуть код причины пропуска или None:
        #   1. classes задан и request.request_class в нём нет -> SKIP_CLASS
        #   2. request.personal_data и не self.personal_data_ok -> SKIP_PERSONAL_DATA
        ...


@dataclass(frozen=True)
class StepAttempt:
    step: str
    outcome: str                # ATTEMPT_*
    code: str = ""              # причина пропуска (SKIP_*), класс ошибки или пустая строка
    elapsed_s: float = 0.0


@dataclass(frozen=True)
class PlanEntry:
    step: Step
    skip: str | None = None     # код причины пропуска; None — ступень допущена к вызову


class LadderExhausted(Exception):
    """Лестница пройдена до конца, ответа нет (последняя ступень тоже не ответила)."""

    def __init__(self, attempts: Sequence[StepAttempt] = ()) -> None:
        super().__init__("лестница деградации исчерпана")
        self.attempts = tuple(attempts)


@dataclass(frozen=True)
class LadderAnswer:
    text: str
    step: str                   # имя ступени, давшей ответ
    kind: str
    level: int                  # уровень деградации ответа
    attempts: tuple[StepAttempt, ...] = ()
    notice: str = ""            # пояснение пользователю; у основной модели пусто
    elapsed_s: float = 0.0
    age_s: float | None = None  # возраст ответа из кэша

    @property
    def degraded(self) -> bool:
        return self.level > 0

    @property
    def level_name(self) -> str:
        return LEVEL_NAMES.get(self.level, f"level_{self.level}")

    def to_attributes(self) -> dict[str, Any]:
        # TODO: словарь атрибутов span'а для tracing курса 8:
        #   ATTR_STEP -> имя ступени, ATTR_KIND, ATTR_LEVEL (int), ATTR_LEVEL_NAME, ATTR_DEGRADED (bool),
        #   ATTR_ATTEMPTS -> число попыток, ATTR_SKIPPED -> сколько из них пропущено (outcome == ATTEMPT_SKIPPED),
        #   ATTR_ELAPSED_S -> elapsed_s, округлённое до 4 знаков
        ...


# --------------------------------------------------------------------------------------------------
# Часть 1: время и ступени
# --------------------------------------------------------------------------------------------------


def step_timeout_s(
    remaining: float | None,
    model_steps_left: int,
    *,
    share: float = DEFAULT_SHARE,
    reserve_s: float = 0.0,
    cap_s: float | None = None,
) -> float | None:
    # Сколько времени отдать ступени. Обобщение attempt_timeout_s курса 5: считаем только МОДЕЛЬНЫЕ ступени позади
    # (кэш и шаблон времени почти не требуют), и оставляем reserve_s на них.
    # TODO: share вне (0, 1] или reserve_s < 0 -> ValueError
    # TODO: remaining is None (срока нет) -> cap_s (может быть None)
    # TODO: available = max(remaining - reserve_s, 0.0); если позади есть модельные ступени (model_steps_left > 0) —
    #       available *= share: зависшая ступень не должна съесть срок остальных
    # TODO: cap_s задан -> min(available, cap_s); вернуть available
    ...


def model_step(
    provider: TextProvider,
    *,
    name: str,
    level: int,
    breaker_key: str | None = None,
    classes: Collection[str] | None = None,
    personal_data_ok: bool = False,
    domains: Iterable[str] = (),
    min_s: float = MIN_STEP_S,
    cap_s: float | None = None,
    notice: str = "",
    max_tokens: int | None = None,
) -> Step:
    # TODO: Step(kind=KIND_MODEL, ...) с run, который вызывает provider.generate(request.prompt, max_tokens=max_tokens)
    #       и возвращает StepOutput(completion.text). Пустой или состоящий из пробелов текст -> None (ответа нет).
    #       Ошибки провайдера не перехватывать: их классифицирует лестница.
    ...


def cache_step(
    cache: CacheLike,
    context_for: Callable[[LadderRequest], Any],
    *,
    name: str = "cache",
    level: int = LEVEL_CACHE,
    max_stale_s: float = DEFAULT_MAX_STALE_S,
    render: Callable[[Any], str] = str,
    classes: Collection[str] | None = None,
    personal_data_ok: bool = False,
    notice: str = "",
) -> Step:
    # TODO: Step(kind=KIND_CACHE, min_s=0.0, ...) с run, который вызывает
    #       cache.lookup(request.prompt, context_for(request), max_stale_s=max_stale_s):
    #       status CACHE_HIT или CACHE_STALE -> StepOutput(render(lookup.value), age_s=lookup.age_s);
    #       любой другой статус (miss, bypass) -> None. Кэш синхронный: await внутри run не нужен.
    ...


def template_step(
    templates: Mapping[str, str],
    default: str,
    *,
    name: str = "template",
    level: int = LEVEL_TEMPLATE,
    notice: str = "",
) -> Step:
    # TODO: Step(kind=KIND_TEMPLATE, min_s=0.0, personal_data_ok=True, classes=None) — подходит любому запросу.
    #       run возвращает StepOutput(templates.get(request.request_class, default)); никакой сети и никаких исключений.
    ...


# --------------------------------------------------------------------------------------------------
# Часть 2: лестница
# --------------------------------------------------------------------------------------------------


class DegradationLadder:
    def __init__(
        self,
        steps: Sequence[Step],
        *,
        breakers: BreakerSource | None = None,
        filters: Iterable[StepFilter] = (),
        remaining: Callable[[], float | None] | None = None,
        clock: Callable[[], float] | None = None,
        share: float = DEFAULT_SHARE,
        reserve_s: float = DEFAULT_RESERVE_S,
    ) -> None:
        # TODO: сохранить параметры в атрибуты _steps (tuple), _breakers, _filters (list), _remaining, _clock, _share,
        #       _reserve_s — на эти имена опирается inserted(). remaining по умолчанию — remaining_s из deadline.py (остаток
        #       срока текущего запроса или None), clock по умолчанию выбирается в answer: время event loop.
        # TODO: ValueError, если: ступеней нет; имена повторяются; первая ступень не level 0 (основная);
        #       уровни убывают (должны не убывать); share вне (0, 1]; reserve_s < 0;
        #       последняя ступень — не KIND_TEMPLATE, или у неё classes не None, или personal_data_ok False
        #       (последняя ступень обязана подходить ЛЮБОМУ запросу: честный отказ всегда возможен)
        ...

    @property
    def steps(self) -> tuple[Step, ...]:
        return self._steps

    def add_filter(self, flt: StepFilter) -> None:
        self._filters.append(flt)

    def inserted(self, step: Step, *, before: str) -> DegradationLadder:
        # Новая лестница с добавленной ступенью — так урок 6.4 регистрирует локальный бэкенд.
        names = [s.name for s in self._steps]
        if before not in names:
            raise ValueError(f"нет ступени {before!r}")
        steps = list(self._steps)
        steps.insert(names.index(before), step)
        return DegradationLadder(
            steps,
            breakers=self._breakers,
            filters=tuple(self._filters),
            remaining=self._remaining,
            clock=self._clock,
            share=self._share,
            reserve_s=self._reserve_s,
        )

    def plan(self, request: LadderRequest) -> list[PlanEntry]:
        # Чистая проверка без вызовов ступеней: что допущено, что пропущено и почему.
        # TODO: по каждой ступени по порядку:
        #   1. step.applies_to(request) -> код пропуска (SKIP_CLASS / SKIP_PERSONAL_DATA);
        #   2. ступень не последняя: фильтры по очереди; первый, вернувший непустой код, даёт пропуск с этим кодом.
        #      Фильтр бросил исключение -> logger.exception и пропуск с кодом SKIP_FILTER_ERROR
        #      (безопасная сторона: сломанная проверка допустимости не должна пропускать ступень);
        #   3. ступень не последняя, breaker'ы заданы, у ступени есть breaker_key: breakers.get(key).peek() is False ->
        #      пропуск SKIP_CIRCUIT_OPEN. peek бросил исключение -> logger.exception и ступень допущена
        #      (как make_breaker_admit: сломанный мониторинг не должен гасить рабочую ступень).
        #   Последнюю ступень (шаблон) фильтры, breaker и время не отключают.
        ...

    async def answer(self, request: LadderRequest) -> LadderAnswer:
        # TODO: plan = self.plan(request); started = clock(); для каждой записи по порядку:
        #   - skip задан -> StepAttempt(step, ATTEMPT_SKIPPED, skip), дальше;
        #   - remaining = self._remaining(); timeout = step_timeout_s(remaining, число ДОПУЩЕННЫХ модельных ступеней
        #     после этой (для немодельной — 0), share=..., reserve_s=... (резерв только для модельной), cap_s=step.cap_s);
        #   - ступень не последняя и timeout < step.min_s -> ATTEMPT_SKIPPED с кодом SKIP_NO_TIME, дальше;
        #   - у ступени есть breaker_key и breaker'ы заданы: permit = breaker.acquire(); None (в half-open пробы уже
        #     розданы, или breaker разомкнулся после plan) -> ATTEMPT_SKIPPED, SKIP_CIRCUIT_OPEN, дальше;
        #     acquire бросил исключение -> logger.exception, работаем без breaker'а;
        #   - вызвать step.run(request, timeout) под asyncio.timeout(timeout), если ступень не последняя и
        #     timeout не None и > 0; замерить время по clock;
        #   - StepOutput -> breaker.record_success(permit, duration); вернуть LadderAnswer(text, step.name, step.kind,
        #     step.level, attempts + ATTEMPT_ANSWERED, step.notice, elapsed_s от started, age_s);
        #   - None -> ATTEMPT_MISS, breaker.release(permit): промах — не сведения о здоровье зависимости;
        #   - TimeoutError -> ATTEMPT_TIMEOUT; другое Exception -> ATTEMPT_ERROR с code = имя класса исключения;
        #     breaker: classify_failure(exc) == OUTCOME_FAILURE -> record_failure(permit, duration), иначе release(permit);
        #   - CancelledError и прочие BaseException -> breaker.release(permit) и пробросить дальше;
        #   - любые сбои самого breaker'а при записи -> logger.exception, ответ не теряем.
        # TODO: дошли до конца без ответа -> LadderExhausted(attempts)
        ...


# --------------------------------------------------------------------------------------------------
# Часть 3: оценка лестницы
# --------------------------------------------------------------------------------------------------


def slo_outcome(answer: LadderAnswer, *, template_counts_as: str = OUTCOME_ERROR) -> str:
    # Как ответ лестницы считается в SLO (slo.py, урок 1.3): один исход на пользовательский запрос.
    # TODO: уровень 0 -> OUTCOME_OK; ответ ступени KIND_TEMPLATE -> template_counts_as (честный отказ не решает
    #       задачу пользователя, и по умолчанию тратит бюджет ошибок); остальное (другая модель, локальная, кэш) ->
    #       OUTCOME_DEGRADED. template_counts_as вне OUTCOMES из slo.py -> ValueError
    ...


@dataclass(frozen=True)
class LadderReport:
    failed_domains: tuple[str, ...]
    coverage: Mapping[tuple[str, bool], tuple[str, ...]]   # (класс, есть ПДн) -> имена ступеней, которые могут ответить
    refusal_only: tuple[tuple[str, bool], ...]             # пары, у которых остался только шаблонный отказ
    shared_domains: Mapping[str, tuple[str, ...]]          # домен -> ступени (две и больше) с общей причиной отказа


def analyze_ladder(
    steps: Sequence[Step],
    *,
    failed_domains: Collection[str] = (),
    classes: Sequence[str] = REQUEST_CLASSES,
) -> LadderReport:
    # Статический разбор лестницы: что останется, если домен(ы) отказа лежат. Чистая функция.
    # TODO: failed_domains -> отсортированный tuple без повторов
    # TODO: coverage: для каждой пары (класс из classes, personal_data из (False, True)) — имена ступеней по порядку,
    #       КРОМЕ шаблонных (KIND_TEMPLATE), которые подходят по классу и ПДн (как Step.applies_to) и НЕ пересекаются
    #       по domains с failed_domains. Ключи — в порядке: классы по порядку аргумента, для каждого False, затем True
    # TODO: refusal_only: пары с пустым списком ступеней, в том же порядке
    # TODO: shared_domains: для каждого домена, встречающегося у двух и более ступеней, — имена этих ступеней по порядку
    #       (все ступени, включая шаблон); домены в словаре отсортированы
    ...
