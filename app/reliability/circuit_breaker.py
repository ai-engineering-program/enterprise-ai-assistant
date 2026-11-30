from __future__ import annotations

import asyncio
import logging
import random
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Mapping, NamedTuple, TypeVar

import httpx

from app.reliability.vtime import ClockFn
from app.routing.fallback import KIND_CONNECTION, KIND_TIMEOUT, ProviderError

__all__ = [
    "STATE_CLOSED",
    "STATE_OPEN",
    "STATE_HALF_OPEN",
    "REASON_FAILURE_RATE",
    "REASON_SLOW_RATE",
    "REASON_OPEN_ELAPSED",
    "REASON_PROBES_OK",
    "REASON_PROBE_FAILED",
    "REASON_FORCED_OPEN",
    "REASON_RESET",
    "REASON_ERROR",
    "REASON_BAD_RESULT",
    "OUTCOME_FAILURE",
    "OUTCOME_IGNORED",
    "CODE_CIRCUIT_OPEN",
    "SPAN_NAME",
    "ATTR_KEY",
    "ATTR_FROM_STATE",
    "ATTR_TO_STATE",
    "ATTR_REASON",
    "ATTR_FAILURE_RATE",
    "ATTR_SLOW_RATE",
    "ATTR_CALLS",
    "BreakerConfig",
    "WindowStats",
    "Permit",
    "BreakerEvent",
    "CircuitOpenError",
    "classify_failure",
    "Breaker",
    "breaker_key",
    "BreakerRegistry",
    "make_breaker_admit",
    "guard_call",
    "tracing_listener",
]

logger = logging.getLogger(__name__)

T = TypeVar("T")

STATE_CLOSED = "closed"
STATE_OPEN = "open"
STATE_HALF_OPEN = "half_open"

# Причины смены состояния (BreakerEvent.reason).
REASON_FAILURE_RATE = "failure_rate"
REASON_SLOW_RATE = "slow_rate"
REASON_OPEN_ELAPSED = "open_elapsed"
REASON_PROBES_OK = "probes_succeeded"
REASON_PROBE_FAILED = "probe_failed"
REASON_FORCED_OPEN = "forced_open"
REASON_RESET = "reset"

# Причины записи отказа (аргумент reason метода record_failure).
REASON_ERROR = "error"
REASON_BAD_RESULT = "bad_result"

# Что делать с ошибкой вызова (результат classify_failure).
OUTCOME_FAILURE = "failure"    # здоровье зависимости: идёт в окно как отказ
OUTCOME_IGNORED = "ignored"    # не про здоровье: в окно не попадает

CODE_CIRCUIT_OPEN = "circuit_open"   # код нарушения для admit в цепочке fallback

# Имена для tracing курса 8.
SPAN_NAME = "reliability.breaker.transition"
ATTR_KEY = "reliability.breaker.key"
ATTR_FROM_STATE = "reliability.breaker.from_state"
ATTR_TO_STATE = "reliability.breaker.to_state"
ATTR_REASON = "reliability.breaker.reason"
ATTR_FAILURE_RATE = "reliability.breaker.failure_rate"
ATTR_SLOW_RATE = "reliability.breaker.slow_rate"
ATTR_CALLS = "reliability.breaker.calls"

HISTORY_LIMIT = 200   # сколько последних событий хранит реестр


@dataclass(frozen=True)
class BreakerConfig:
    window_s: float = 60.0                 # ширина скользящего окна по времени
    window_max_calls: int = 200            # и не больше стольких последних вызовов
    min_calls: int = 20                    # меньше вызовов в окне — решения нет
    failure_rate_threshold: float = 0.5    # доля отказов, при которой breaker размыкается
    slow_call_s: float | None = None       # вызов не короче этого считается медленным; None — не следим
    slow_rate_threshold: float = 0.8       # доля медленных вызовов, при которой breaker размыкается
    open_for_s: float = 30.0               # сколько breaker стоит разомкнутым
    open_jitter: float = 0.0               # разброс: open_for_s * (1 + open_jitter * rng())
    half_open_probes: int = 3              # сколько пробных вызовов пускаем и сколько должно удаться

    def __post_init__(self) -> None:
        # TODO: ValueError, если: window_s <= 0; min_calls < 1; window_max_calls < min_calls;
        #       failure_rate_threshold или slow_rate_threshold вне (0, 1]; slow_call_s задан и <= 0;
        #       open_for_s <= 0; open_jitter вне [0, 1); half_open_probes < 1
        ...


class _Call(NamedTuple):
    at: float       # момент завершения вызова по часам breaker
    failed: bool
    slow: bool


@dataclass(frozen=True)
class WindowStats:
    calls: int = 0
    failures: int = 0
    slow: int = 0

    @property
    def failure_rate(self) -> float:
        # TODO: failures / calls; вызовов нет -> 0.0
        ...

    @property
    def slow_rate(self) -> float:
        # TODO: slow / calls; вызовов нет -> 0.0
        ...


@dataclass(frozen=True)
class Permit:
    """Разрешение на вызов. generation — «эпоха» breaker: после смены состояния старые разрешения устаревают."""

    key: str
    generation: int
    probe: bool          # True — пробный вызов в half-open
    started_at: float


@dataclass(frozen=True)
class BreakerEvent:
    key: str
    from_state: str
    to_state: str
    reason: str
    at: float
    failure_rate: float = 0.0
    slow_rate: float = 0.0
    calls: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "from_state": self.from_state,
            "to_state": self.to_state,
            "reason": self.reason,
            "at": self.at,
            "failure_rate": self.failure_rate,
            "slow_rate": self.slow_rate,
            "calls": self.calls,
        }

    def to_attributes(self) -> dict[str, Any]:
        # TODO: атрибуты для span курса 8: ATTR_KEY, ATTR_FROM_STATE, ATTR_TO_STATE, ATTR_REASON,
        #       ATTR_FAILURE_RATE и ATTR_SLOW_RATE (round(..., 4)), ATTR_CALLS
        ...


class CircuitOpenError(ProviderError):
    """Breaker разомкнут: к провайдеру не ходили. Для call_with_fallback это обычный отказ вызова."""

    def __init__(self, key: str, retry_in_s: float = 0.0) -> None:
        super().__init__(f"circuit open: {key}")
        self.key = key
        self.retry_in_s = retry_in_s
        # Атрибуты ProviderError выставляем сами, чтобы не зависеть от реализации курса 5:
        # classify_error увидит kind=connection и отправит запрос к следующей модели цепочки.
        self.status = None
        self.kind = KIND_CONNECTION
        self.retry_after_s = None
        self.code = CODE_CIRCUIT_OPEN


def classify_failure(error: BaseException, *, count_rate_limited: bool = False) -> str:
    # Чистая функция: OUTCOME_FAILURE (сигнал о здоровье зависимости) или OUTCOME_IGNORED.
    # TODO: CircuitOpenError -> OUTCOME_IGNORED (проверять первой: у неё kind=connection)
    # TODO: TimeoutError, asyncio.TimeoutError, ConnectionError, httpx.TransportError -> OUTCOME_FAILURE
    # TODO: атрибут kind равен KIND_TIMEOUT или KIND_CONNECTION -> OUTCOME_FAILURE
    # TODO: атрибут status — int (но не bool): 429 -> OUTCOME_FAILURE только при count_rate_limited, иначе
    #       OUTCOME_IGNORED; 408 и 500..599 -> OUTCOME_FAILURE
    # TODO: всё остальное (4xx, content_policy, context_length, KeyError...) -> OUTCOME_IGNORED
    ...


class Breaker:
    def __init__(
        self,
        key: str,
        config: BreakerConfig | None = None,
        *,
        clock: ClockFn = time.monotonic,
        rng: Callable[[], float] | None = None,
        on_event: Callable[[BreakerEvent], None] | None = None,
    ) -> None:
        self.key = key
        self.config = config or BreakerConfig()
        self._clock = clock
        self._rng = rng or random.random
        self._on_event = on_event
        self._state = STATE_CLOSED
        self._window: deque[_Call] = deque()    # завершённые вызовы, только в closed
        self._generation = 0                    # растёт при каждой смене состояния
        self._opened_at = 0.0
        self._open_for = self.config.open_for_s  # фактическая длительность текущего open (с jitter)
        self._probes_started = 0                # выдано пробных разрешений в текущем half-open
        self._probes_ok = 0                     # из них успешно завершилось
        self.rejected = 0                       # сколько раз acquire() отказал
        self.opened_total = 0                   # сколько раз breaker размыкался

    # --- состояние ---------------------------------------------------------

    @property
    def state(self) -> str:
        return self.current_state()

    def current_state(self) -> str:
        # TODO: если breaker open и с момента _opened_at прошло не меньше _open_for —
        #       перейти в half-open через self._transition(STATE_HALF_OPEN, REASON_OPEN_ELAPSED).
        #       Вернуть текущее состояние. Переход ленивый: таймеров и фоновых задач нет
        ...

    def retry_in_s(self) -> float:
        # TODO: пока breaker open — сколько секунд осталось до half-open (не меньше 0); иначе 0.0
        ...

    def stats(self) -> WindowStats:
        # TODO: убрать устаревшие вызовы (self._trim по текущему времени) и посчитать calls, failures, slow
        ...

    def snapshot(self) -> dict[str, Any]:
        # TODO: словарь: key, state, calls, failures, slow, failure_rate и slow_rate (round 4),
        #       rejected, opened_total, retry_in_s (round 3)
        ...

    # --- допуск ------------------------------------------------------------

    def peek(self) -> bool:
        # TODO: можно ли сейчас пустить вызов — БЕЗ побочных эффектов (пробный слот не занимать,
        #       rejected не увеличивать): closed -> True; half-open -> True, пока выдано меньше
        #       half_open_probes пробных разрешений; open -> False
        ...

    def acquire(self) -> Permit | None:
        # TODO: closed -> Permit(key, generation, False, now)
        #       half-open и пробные слоты ещё есть -> занять слот (_probes_started += 1),
        #       Permit(key, generation, True, now)
        #       иначе -> rejected += 1 и None
        ...

    def allow(self) -> bool:
        # TODO: acquire() is not None
        ...

    def release(self, permit: Permit | None) -> None:
        # TODO: вернуть пробный слот, если вызов отменили или он не говорит о здоровье: permit не None,
        #       та же эпоха (generation), permit.probe, сейчас half-open, слотов выдано больше нуля
        ...

    # --- запись результатов -----------------------------------------------

    def record_success(self, permit: Permit | None = None, duration_s: float | None = None) -> None:
        self._record(permit, duration_s, failed=False)

    def record_failure(
        self,
        permit: Permit | None = None,
        duration_s: float | None = None,
        reason: str = REASON_ERROR,
    ) -> None:
        self._record(permit, duration_s, failed=True)

    def _record(self, permit: Permit | None, duration_s: float | None, *, failed: bool) -> None:
        # TODO: permit не None и из другой эпохи (generation) -> игнорировать
        # TODO: медленный вызов: slow_call_s задан, duration_s известна и >= slow_call_s
        # TODO: closed: добавить _Call(now, failed, slow) в окно; если в окне (после _trim) не меньше min_calls
        #       вызовов: доля отказов >= failure_rate_threshold -> _transition(STATE_OPEN, REASON_FAILURE_RATE);
        #       иначе slow_call_s задан и доля медленных >= slow_rate_threshold -> REASON_SLOW_RATE
        # TODO: half-open: отказ ИЛИ медленный пробный вызов -> _transition(STATE_OPEN, REASON_PROBE_FAILED);
        #       иначе _probes_ok += 1 и, когда _probes_ok >= half_open_probes, -> STATE_CLOSED, REASON_PROBES_OK
        # TODO: open: ничего не делать (запоздавший ответ не должен менять состояние)
        ...

    # --- ручное управление -------------------------------------------------

    def force_open(self) -> None:
        # TODO: если breaker не open — _transition(STATE_OPEN, REASON_FORCED_OPEN); повтор события не плодит
        ...

    def reset(self) -> None:
        # TODO: не closed -> _transition(STATE_CLOSED, REASON_RESET); closed -> просто очистить окно
        ...

    # --- обёртки вызова ----------------------------------------------------

    def call(
        self,
        fn: Callable[[], T],
        *,
        classify: Callable[[BaseException], str] = classify_failure,
        is_bad_result: Callable[[T], bool] | None = None,
    ) -> T:
        # TODO: permit = acquire(); None -> raise CircuitOpenError(self.key, self.retry_in_s())
        # TODO: started = clock(); result = fn()
        # TODO: except Exception -> self._finish_error(permit, длительность, exc, classify) и raise дальше;
        #       любое другое BaseException (KeyboardInterrupt...) -> release(permit) и raise дальше
        # TODO: успех -> self._finish_result(permit, длительность, result, is_bad_result); вернуть result
        ...

    async def acall(
        self,
        fn: Callable[[], Awaitable[T]],
        *,
        timeout_s: float | None = None,
        classify: Callable[[BaseException], str] = classify_failure,
        is_bad_result: Callable[[T], bool] | None = None,
    ) -> T:
        # То же, что call, но fn — фабрика корутины. Часы breaker — self._clock (в тестах — now из vtime).
        # TODO: timeout_s не None -> asyncio.wait_for(fn(), timeout_s) ВНУТРИ breaker: таймаут должен попасть
        #       в окно как отказ. Отмена задачи (CancelledError — это BaseException) -> release(permit) и raise
        ...

    def _finish_error(
        self, permit: Permit, duration_s: float, exc: BaseException, classify: Callable[[BaseException], str]
    ) -> None:
        # TODO: classify(exc) == OUTCOME_FAILURE -> record_failure(permit, duration_s, REASON_ERROR);
        #       иначе release(permit): ошибка не про здоровье, слот пробы возвращаем
        ...

    def _finish_result(
        self, permit: Permit, duration_s: float, result: Any, is_bad_result: Callable[[Any], bool] | None
    ) -> None:
        # TODO: is_bad_result задан и вернул True -> record_failure(permit, duration_s, REASON_BAD_RESULT);
        #       иначе record_success(permit, duration_s). Результат вызывающему всё равно возвращается
        ...

    # --- внутреннее --------------------------------------------------------

    def _trim(self, now: float) -> None:
        # TODO: убрать из окна вызовы с at <= now - window_s (ровно window_s назад — уже вне окна),
        #       затем оставить не больше window_max_calls последних
        ...

    def _transition(self, new_state: str, reason: str) -> None:
        # TODO: снять stats() ДО изменений; сохранить старое состояние
        # TODO: записать новое состояние, увеличить _generation, обнулить _probes_started и _probes_ok
        # TODO: переход в open: _opened_at = now, _open_for = open_for_s * (1 + open_jitter * rng()),
        #       opened_total += 1
        # TODO: во всех состояниях, кроме half-open, очистить окно
        # TODO: создать BreakerEvent (rate и calls — из stats до очистки) и, если on_event задан, вызвать его
        ...


def breaker_key(provider: str, model: str | None = None) -> str:
    # TODO: provider — непустая строка без пробелов и без ":" (двоеточие разделяет провайдера и модель);
    #       model, если задана, — непустая строка без пробелов (двоеточие допустимо: "llama3:8b");
    #       иначе ValueError
    # TODO: model не задана -> provider ("провайдер целиком"); иначе "provider:model"
    ...


class BreakerRegistry:
    def __init__(
        self,
        default: BreakerConfig | None = None,
        overrides: Mapping[str, BreakerConfig] | None = None,
        *,
        clock: ClockFn = time.monotonic,
        rng: Callable[[], float] | None = None,
    ) -> None:
        self.default = default or BreakerConfig()
        self.overrides = dict(overrides or {})
        self._clock = clock
        self._rng = rng
        self._breakers: dict[str, Breaker] = {}
        self._listeners: list[Callable[[BreakerEvent], None]] = []
        self._history: deque[BreakerEvent] = deque(maxlen=HISTORY_LIMIT)

    def __len__(self) -> int:
        return len(self._breakers)

    def __contains__(self, key: object) -> bool:
        return key in self._breakers

    def config_for(self, key: str) -> BreakerConfig:
        # TODO: точное совпадение ключа в overrides; иначе override по провайдеру (часть ключа до первого ":");
        #       иначе default
        ...

    def get(self, key: str) -> Breaker:
        # TODO: breaker по ключу; нет — создать лениво: Breaker(key, config_for(key), clock=..., rng=...,
        #       on_event=self._emit) и запомнить. Повторный get возвращает тот же объект
        ...

    def for_model(self, provider: str, model: str) -> Breaker:
        # TODO: get(breaker_key(provider, model))
        ...

    def add_listener(self, listener: Callable[[BreakerEvent], None]) -> None:
        # TODO: добавить слушателя событий
        ...

    @property
    def events(self) -> list[BreakerEvent]:
        # TODO: копия списка последних событий (не больше HISTORY_LIMIT), от старых к новым
        ...

    def open_keys(self) -> list[str]:
        # TODO: отсортированные ключи breaker'ов, которые сейчас open (ленивый переход в half-open учитывать)
        ...

    def snapshot(self) -> dict[str, dict[str, Any]]:
        # TODO: ключ -> Breaker.snapshot(); ключи отсортированы
        ...

    def _emit(self, event: BreakerEvent) -> None:
        # TODO: добавить событие в _history; вызвать каждого слушателя. Исключение слушателя НЕ должно
        #       ломать вызов и остальных слушателей: logger.exception(...) и дальше
        ...


def make_breaker_admit(
    registry: BreakerRegistry, key_of: Callable[[str], str]
) -> Callable[[str], tuple[str, ...]]:
    # Проверка admit для call_with_fallback (app/routing/fallback.py): коды нарушений для модели.
    # TODO: вернуть admit(model): breaker = registry.get(key_of(model)); breaker.peek() — без занятия
    #       пробных слотов. Можно -> (); нельзя -> (CODE_CIRCUIT_OPEN,)
    # TODO: любое исключение (key_of, реестр) -> logger.exception(...) и (): ошибка в мониторинге здоровья
    #       не должна лишать систему запасных моделей
    ...


def guard_call(
    registry: BreakerRegistry,
    key_of: Callable[[str], str],
    call: Callable[[str, float | None], Any],
    *,
    classify: Callable[[BaseException], str] = classify_failure,
    is_bad_result: Callable[[Any], bool] | None = None,
) -> Callable[[str, float | None], Any]:
    # Оборачивает call(model, timeout_s) для call_with_fallback: вызов идёт через breaker модели.
    # TODO: вернуть guarded(model, timeout_s): registry.get(key_of(model)).call(lambda: call(model, timeout_s),
    #       classify=..., is_bad_result=...). Разомкнутый breaker бросает CircuitOpenError, не вызывая call
    ...


def tracing_listener(tracer: Any) -> Callable[[BreakerEvent], None]:
    # Слушатель событий для tracing курса 8 (app/observability/tracing.py). Импортировать tracing не нужно:
    # достаточно объекта с методом span(name, *, kind, attributes) — контекстного менеджера.
    # TODO: вернуть listener(event): with tracer.span(SPAN_NAME, kind="other", attributes=event.to_attributes()): pass
    ...
