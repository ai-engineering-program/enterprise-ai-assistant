from __future__ import annotations

import logging
import math
import random
import threading
import time
from collections import deque
from dataclasses import dataclass, replace
from typing import Any, Callable, Iterable, Mapping, Sequence

from app.routing.fallback import (
    ACTION_FALLBACK,
    ACTION_RETRY,
    FallbackChain,
    FallbackResult,
    ProviderError,
    call_with_fallback,
    classify_error,
)

__all__ = [
    "SMALL_LOCAL_SLOTS",
    "POOL_ANSWERS",
    "POOL_ROUTER_LLM",
    "POOL_OCR",
    "TIER_ORDER",
    "DEFAULT_SHED_UTILIZATION",
    "DEFAULT_RAMP_STEPS",
    "STATE_CLOSED",
    "STATE_OPEN",
    "STATE_HALF_OPEN",
    "RAMP_IDLE",
    "RAMP_RUNNING",
    "RAMP_DONE",
    "RAMP_ROLLED_BACK",
    "littles_slots",
    "wait_probability",
    "plan_redirect_quota",
    "reserve_is_safe",
    "CapacityPlan",
    "DEFAULT_CAPACITY_PLAN",
    "FallbackCapacity",
    "make_capacities",
    "RampController",
    "counts_as_failure",
    "RouteBreaker",
    "shed_order",
    "shed_tiers",
    "allocate_by_priority",
    "RouteRejected",
    "call_with_cascade_guard",
]

logger = logging.getLogger(__name__)

# Свои GPU «Навигатора» (урок 1.3): 16 одновременных запросов на всех. Делим на три независимых пула (урок 6.4):
# ответы (простые запросы и перебрасываемые), LLM-уровень каскада (урок 5.3, долг №6) и распознавание текста.
SMALL_LOCAL_SLOTS = 16
POOL_ANSWERS = "small-local"
POOL_ROUTER_LLM = "small-local:router_llm"
POOL_OCR = "small-local:ocr"

# Порядок ЗАЩИТЫ уровней обслуживания (урок 5.4): первыми обслуживаем левых, последним отказываем правым.
# Порядок сброса нагрузки — обратный (shed_order).
TIER_ORDER = ("frontline", "executive", "legal", "standard", "batch")

# При какой занятости (доля слотов, строго больше) уровень больше не допускается. Руководство, юристы и зал в списке
# нет: они не отсекаются по занятости (им остаются очередь из урока 6.3 или честный отказ цепочки).
DEFAULT_SHED_UTILIZATION = {"batch": 0.75, "standard": 0.90}

# Постепенное переключение: доли трафика по ступеням; последняя ступень — 100% (переключение завершено).
DEFAULT_RAMP_STEPS = (0.10, 0.25, 0.50, 1.0)

STATE_CLOSED = "closed"        # маршрут здоров: пропускаем всё
STATE_OPEN = "open"            # маршрут отключён: в провайдера не ходим
STATE_HALF_OPEN = "half_open"  # пробуем несколькими запросами, здоров ли маршрут

RAMP_IDLE = "idle"                  # переключение не начато: доля 0
RAMP_RUNNING = "running"            # идём по ступеням
RAMP_DONE = "done"                  # последняя ступень пройдена: доля 1,0
RAMP_ROLLED_BACK = "rolled_back"    # ступень не прошла проверку здоровья: доля 0, нужен новый start()


# ───────────────────────── Задание 1: ёмкость запасной модели и постепенное переключение ─────────────────────────


def littles_slots(rate_per_s: float, hold_s: float) -> float:
    # Закон Литтла: сколько слотов занято в среднем (урок 1.3).
    # TODO: rate_per_s * hold_s; отрицательные или NaN аргументы -> ValueError
    ...


def wait_probability(servers: int, offered: float) -> float:
    # Вероятность того, что новому запросу придётся ждать слот (формула Эрланга C), при servers одинаковых слотах
    # и средней нагрузке offered (в слотах, то есть littles_slots).
    # TODO: servers < 1 или offered < 0 -> ValueError; offered >= servers -> 1.0 (очередь растёт без предела)
    # TODO: считайте через рекуррентную формулу Эрланга B: B(0) = 1, B(k) = offered * B(k-1) / (k + offered * B(k-1)),
    #       затем C = B(servers) / (1 - offered / servers * (1 - B(servers))). Факториалы не нужны: при больших
    #       servers они переполняют float
    # Проверка: wait_probability(8, 4.7) ≈ 0,127; wait_probability(6, 4.7) ≈ 0,485; wait_probability(1, 0.5) == 0,5
    ...


def plan_redirect_quota(limit: int, own_peak_slots: float, margin_slots: float = 0.0) -> int:
    # Сколько слотов можно отдать перебрасываемому трафику: то, что остаётся от лимита после собственного пика.
    # TODO: limit < 1, own_peak_slots < 0 или margin_slots < 0 -> ValueError
    # TODO: floor(limit - own_peak_slots - margin_slots), но не меньше 0. Учтите погрешность float:
    #       8 - 5.0 должно давать 3, а не 2
    ...


def reserve_is_safe(limit: int, reserved: int, own_peak_slots: float, max_wait_probability: float = 0.15) -> bool:
    # Резерв слотов не бесплатен: основной трафик живёт на оставшихся limit - reserved слотах.
    # TODO: reserved < 0 или reserved >= limit -> ValueError
    # TODO: True, если вероятность ожидания основного трафика на limit - reserved слотах при нагрузке own_peak_slots
    #       не больше max_wait_probability (wait_probability)
    ...


@dataclass(frozen=True)
class CapacityPlan:
    limit: int                          # сколько одновременных запросов нам разрешено к модели (урок 4.4)
    reserved: int = 0                   # слоты, закрытые для основного трафика: только для перебрасываемых
    redirect_quota: int | None = None   # сколько слотов одновременно могут занять перебрасываемые; None — все


# TODO: заполните план по расчётам урока 6.4 (текст 4):
#   "strong-default": limit 8 (урок 4.4), reserved 0, redirect_quota — plan_redirect_quota(8, 4.7) = 3
#   "mid-domestic":   limit 6 (из 10 общей квоты, урок 4.4), reserved 1, redirect_quota — plan_redirect_quota(6, 2.3) = 3
#   POOL_ANSWERS:     limit 10, reserved 3, redirect_quota 4
#   POOL_ROUTER_LLM:  limit 4 (долг №6: LLM-уровень не больше 4 из 16 слотов и не меньше), reserved 0, redirect_quota 0
#   POOL_OCR:         limit 2, reserved 0, redirect_quota 0
#   Лимиты трёх пулов small-local в сумме дают SMALL_LOCAL_SLOTS
DEFAULT_CAPACITY_PLAN: dict[str, CapacityPlan] = {}


class FallbackCapacity:
    """Учёт слотов одной модели: отдельно основной и перебрасываемый трафик, резерв и «зомби»-слоты."""

    def __init__(
        self,
        limit: int,
        *,
        reserved: int = 0,
        redirect_quota: int | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        # TODO: limit < 1, reserved < 0 или reserved >= limit -> ValueError;
        #       redirect_quota задана и вне [0, limit] -> ValueError (None означает «все limit слотов»)
        # TODO: блокировка threading.Lock; занятые слоты (всего и перебрасываемые); список «зомби»-слотов
        #       [(момент освобождения, перебрасываемый)]; счётчики отказов основному и перебрасываемому трафику
        ...

    def try_acquire(self, redirected: bool = False) -> bool:
        # Не ждёт: слот либо есть, либо нет. Все проверки и изменения — под одной блокировкой.
        # TODO: сначала убрать из списка «зомби» тех, у кого момент освобождения уже наступил (<= clock())
        # TODO: занято = обычные слоты + «зомби». Основной трафик допускается, если занято < limit - reserved.
        #       Перебрасываемый — если занято < limit И перебрасываемых (обычных и «зомби») < redirect_quota
        # TODO: отказ -> увеличить счётчик отказов нужного вида и вернуть False; успех -> занять слот, True
        ...

    def release(self, redirected: bool = False, linger_s: float = 0.0) -> None:
        # Слот освобождается, когда запрос ЗАКОНЧИЛСЯ У ПРОВАЙДЕРА, а не когда от него отказался клиент (долг №5).
        # TODO: linger_s < 0 -> ValueError; занятых слотов нет (или redirected=True, а перебрасываемых нет) -> ValueError
        # TODO: вернуть слот; если linger_s > 0, слот остаётся занятым как «зомби» ещё linger_s секунд по clock()
        #       (клиент оборвал вызов, а отмена до провайдера не дошла: он досчитает ответ и возьмёт за него деньги)
        ...

    @property
    def in_flight(self) -> int:
        # TODO: занято сейчас: обычные слоты плюс «зомби», срок которых не истёк
        ...

    @property
    def redirected_in_flight(self) -> int:
        # TODO: из них перебрасываемых (обычных и «зомби»)
        ...

    @property
    def lingering(self) -> int:
        # TODO: сколько «зомби»-слотов ещё занято
        ...

    @property
    def utilization(self) -> float:
        # TODO: in_flight / limit
        ...

    def snapshot(self) -> dict[str, Any]:
        # TODO: {"limit", "in_flight", "redirected", "lingering", "rejected_primary", "rejected_redirected"}
        ...


def make_capacities(
    plans: Mapping[str, CapacityPlan] | None = None,
    *,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, FallbackCapacity]:
    # TODO: по FallbackCapacity на каждую запись плана (plans=None — DEFAULT_CAPACITY_PLAN), с общими часами clock
    ...


class RampController:
    """Постепенное переключение трафика (10% -> 25% -> 50% -> 100%) с проверкой здоровья на каждой ступени.

    Один экземпляр — на один процесс и один маршрут. Время и случайность внедряются снаружи.
    """

    def __init__(
        self,
        steps: Sequence[float] = DEFAULT_RAMP_STEPS,
        *,
        step_s: float = 120.0,
        jitter_s: float = 20.0,
        max_error_share: float = 0.05,
        min_samples: int = 20,
        clock: Callable[[], float] = time.monotonic,
        rng: Callable[[], float] = random.random,
    ) -> None:
        # TODO: ValueError, если: steps пуст, последняя ступень не равна 1.0, есть ступень вне (0, 1] или ступени
        #       не строго возрастают; step_s <= 0; jitter_s < 0; max_error_share вне [0, 1); min_samples < 1
        # TODO: сохранить параметры (steps — как tuple); состояние RAMP_IDLE; номер ступени 0; счётчики наблюдений и
        #       ошибок ступени; момент начала ступени; удержание ступени; число откатов self.rollbacks = 0
        ...

    def start(self) -> None:
        # TODO: состояние RAMP_RUNNING, ступень 0, новые счётчики. Время ступени: step_s + rng() * jitter_s секунд
        #       (разброс у каждой копии приложения свой, поэтому четыре копии не переходят на следующую ступень
        #       в одну и ту же секунду). Если первая же ступень 1.0 — сразу RAMP_DONE
        # TODO: повторный start() (после отката) начинает с первой ступени заново
        ...

    @property
    def state(self) -> str:
        # TODO: RAMP_IDLE / RAMP_RUNNING / RAMP_DONE / RAMP_ROLLED_BACK
        ...

    @property
    def stage(self) -> int:
        # TODO: номер текущей ступени (с нуля)
        ...

    @property
    def share(self) -> float:
        # TODO: RUNNING -> доля текущей ступени; DONE -> 1.0; IDLE и ROLLED_BACK -> 0.0
        ...

    def report(self, ok: bool) -> None:
        # TODO: засчитать результат вызова на текущей ступени; вне состояния RUNNING — игнорировать
        ...

    def advance(self) -> str:
        # Вызывается периодически (например, раз в секунду); возвращает состояние.
        # TODO: не RUNNING -> вернуть состояние без изменений
        # TODO: время ступени ещё не вышло ИЛИ наблюдений меньше min_samples -> остаться на ступени (данных мало:
        #       судить рано, срок не сбрасывается)
        # TODO: доля ошибок строго больше max_error_share -> RAMP_ROLLED_BACK, rollbacks += 1
        # TODO: иначе следующая ступень; если её доля 1.0 — RAMP_DONE, иначе новые счётчики, новое время начала и новый
        #       разброс времени ступени
        ...

    def allow(self) -> bool:
        # Решение для ОДНОГО запроса: идти ли по переключаемому маршруту.
        # TODO: rng() < share (случайность на каждый запрос: так копии приложения не «шагают» строем)
        ...


# ───────────────────────── Задание 2: предохранитель, сброс по приоритетам, подключение к цепочке ─────────────────────────


def counts_as_failure(error: BaseException) -> bool:
    # Какие ошибки говорят о болезни МАРШРУТА (провайдера), а какие — о нашем коде или запросе.
    # TODO: classify_error(error).action — ACTION_FALLBACK или ACTION_RETRY -> True (обрыв, 5xx, таймаут, 429);
    #       всё остальное (400/422, политика, 401/403, контекст, неизвестное исключение) -> False
    ...


class RouteBreaker:
    """Предохранитель (circuit breaker) одного маршрута: closed -> open -> half_open -> closed.

    Углублённо предохранители и обратное давление разбирает курс 9; здесь — то, что нужно слою маршрутизации.
    """

    def __init__(
        self,
        name: str,
        *,
        failure_share: float = 0.5,
        min_requests: int = 5,
        window_s: float = 60.0,
        open_s: float = 30.0,
        jitter: float = 0.2,
        half_open_probes: int = 3,
        clock: Callable[[], float] = time.monotonic,
        rng: Callable[[], float] = random.random,
    ) -> None:
        # TODO: ValueError, если: name пуст; failure_share вне (0, 1]; min_requests < 1; window_s <= 0; open_s <= 0;
        #       jitter < 0; half_open_probes < 1
        # TODO: сохранить параметры; блокировка threading.Lock; состояние STATE_CLOSED; окно результатов
        #       deque[(момент, ok)]; момент открытия и длительность открытого состояния; счётчики пробных запросов
        #       и удачных проб; счётчики self.opened_count и self.rejected
        ...

    @property
    def state(self) -> str:
        # TODO: перед ответом обновить состояние: OPEN и прошло не меньше открытого срока -> HALF_OPEN
        #       (счётчики проб с нуля). Все обращения — под блокировкой
        ...

    def allow(self) -> bool:
        # TODO: CLOSED -> True; HALF_OPEN -> True для первых half_open_probes запросов (считать выданные пробы),
        #       остальным False; OPEN -> False. Каждый отказ увеличивает self.rejected
        ...

    def record(self, ok: bool) -> None:
        # TODO: CLOSED: добавить (момент, ok) в окно, выбросить записи старше window_s; если в окне не меньше
        #       min_requests записей и доля ошибок >= failure_share -> открыть
        # TODO: HALF_OPEN: ошибка -> снова открыть; успех -> считать пробу удачной, и когда удачных стало
        #       half_open_probes — STATE_CLOSED и очистить окно (старые ошибки забыть)
        # TODO: OPEN: результат игнорировать (это поздний ответ вызова, начатого до открытия)
        # TODO: открытие: STATE_OPEN, момент открытия = clock(), срок = open_s * (1 + jitter * rng()) (разброс у каждой
        #       копии приложения свой: все четыре не пробуют провайдера в одну секунду), opened_count += 1, окно очистить
        ...

    def snapshot(self) -> dict[str, Any]:
        # TODO: {"name", "state", "opened", "rejected", "window_requests", "window_failures"}
        ...


def shed_order(tiers: Iterable[str]) -> list[str]:
    # В каком порядке отказывать уровням обслуживания при нехватке слотов: первым — batch, последним — frontline.
    # TODO: новый список (вход не менять) по убыванию позиции в TIER_ORDER; неизвестный уровень (например, предложенный
    #       в уроке 5.4 service) считать стоящим там же, где standard; равные — в порядке аргумента
    ...


def shed_tiers(utilization: float, thresholds: Mapping[str, float] = DEFAULT_SHED_UTILIZATION) -> list[str]:
    # Каким уровням при текущей занятости отказать сразу (до вызова модели).
    # TODO: уровни из thresholds, у которых utilization СТРОГО больше порога, в порядке shed_order.
    #       Уровней вне thresholds (руководство, юристы, зал) здесь не отсекаем никогда
    ...


def allocate_by_priority(slots: int, demand: Mapping[str, int]) -> tuple[dict[str, int], dict[str, int]]:
    # Раздать slots слотов между уровнями: сначала защищённые (TIER_ORDER слева направо), остаток — следующим.
    # TODO: slots < 0 или отрицательный спрос -> ValueError
    # TODO: вернуть (принято, отказано) по каждому уровню из demand: принято = min(осталось, спрос), отказано = разница
    ...


class RouteRejected(ProviderError):
    """Маршрут отклонён защитой ДО обращения к провайдеру (квота перенаправления или открытый предохранитель)."""

    def __init__(self, model: str, reason: str) -> None:
        # TODO: super().__init__ с понятным сообщением, status=503 (call_with_fallback поймёт это как «переключиться»);
        #       сохранить model и reason в атрибуты
        ...


def call_with_cascade_guard(
    chain: FallbackChain,
    call: Callable[[str, float | None], Any],
    *,
    capacities: Mapping[str, FallbackCapacity],
    breakers: Mapping[str, RouteBreaker],
    linger_s: Mapping[str, float] | None = None,
    **fallback_kwargs: Any,
) -> FallbackResult:
    # call_with_fallback (урок 6.1) менять не нужно: защита оборачивает call. Модели без записи в capacities или
    # breakers идут без соответствующей проверки. call может быть RetryingCaller из урока 6.2: защита снаружи повторов.
    # TODO: guarded(model, timeout_s): redirected = model != chain.primary
    #   1. capacities.get(model).try_acquire(redirected=...) -> False: записать событие "guard:<модель>:capacity" и
    #      бросить RouteRejected
    #   2. breakers.get(model).allow() -> False: вернуть слот (release без «зомби»), записать событие
    #      "guard:<модель>:breaker_open", бросить RouteRejected. Порядок важен: пробу полуоткрытого состояния не тратим
    #      на запрос, который всё равно не дойдёт до провайдера
    #   3. вызвать call(model, timeout_s). Успех -> breaker.record(True). Исключение -> breaker.record(not
    #      counts_as_failure(исключение)): ошибка в нашем запросе не должна открывать предохранитель, но и пробу
    #      полуоткрытого состояния не оставляем без результата; исключение пробросить дальше
    #   4. слот возвращается ВСЕГДА (finally). Исключение — таймаут (TimeoutError или ProviderError.kind == "timeout"):
    #      release(linger_s=linger_s.get(model, 0.0)) — отмена могла не дойти до провайдера (урок 6.4, долг №5)
    # TODO: result = call_with_fallback(chain, guarded, **fallback_kwargs)
    # TODO: события защиты дописать к result.reason СЛЕВА через ";" (dataclasses.replace); событий нет — результат
    #       без изменений. Не забудьте пустую reason: лишней ";" быть не должно
    ...
