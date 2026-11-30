from __future__ import annotations

import asyncio
import math
from collections.abc import AsyncIterator, Callable, Iterable, Mapping
from dataclasses import dataclass, field

from app.reliability.deadline import remaining_s as _request_remaining_s
from app.reliability.vtime import ClockFn

__all__ = [
    "REASON_COMPLETE",
    "REASON_TTFT",
    "REASON_STALL",
    "REASON_TOTAL",
    "REASON_DEADLINE",
    "REASON_ERROR",
    "REASON_EMPTY",
    "REASONS",
    "ACTION_ACCEPT",
    "ACTION_RETRY",
    "ACTION_FALLBACK",
    "ACTION_PARTIAL",
    "ACTION_FAIL",
    "NON_RETRYABLE_STATUSES",
    "StreamLimits",
    "DEFAULT_LIMITS",
    "effective_limits",
    "StreamResult",
    "guarded_stream",
    "percentile",
    "required_samples",
    "choose_limits",
    "false_positive_share",
    "PartialPolicy",
    "Decision",
    "decide",
    "TokenPrice",
    "AttemptUsage",
    "RequestUsage",
    "StreamUsageLedger",
]

# Причины завершения потока (StreamResult.reason).
REASON_COMPLETE = "complete"          # поток закончился сам, токены были
REASON_TTFT = "ttft_timeout"          # первый токен не пришёл за ttft_s
REASON_STALL = "stall_timeout"        # пауза между токенами дольше stall_s
REASON_TOTAL = "total_timeout"        # весь поток не уложился в total_s
REASON_DEADLINE = "deadline"          # вышел сквозной срок запроса (не вина провайдера)
REASON_ERROR = "error"                # провайдер вернул ошибку или оборвал соединение
REASON_EMPTY = "empty"                # поток закончился, не дав ни одного токена
REASONS = (
    REASON_COMPLETE,
    REASON_TTFT,
    REASON_STALL,
    REASON_TOTAL,
    REASON_DEADLINE,
    REASON_ERROR,
    REASON_EMPTY,
)

# Решения политики (Decision.action).
ACTION_ACCEPT = "accept"              # ответ получен целиком
ACTION_RETRY = "retry"                # повторить на том же провайдере
ACTION_FALLBACK = "fallback"          # перейти на запасного провайдера
ACTION_PARTIAL = "partial"            # отдать то, что есть, с пометкой «ответ неполный»
ACTION_FAIL = "fail"                  # показывать нечего и повторять нечем

# Ошибки клиента: повтор тех же данных ничего не изменит.
NON_RETRYABLE_STATUSES = frozenset({400, 401, 403, 404, 422})


# ---------------------------------------------------------------- лимиты (задание 1)


def _positive(name: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} должен быть конечным числом > 0, получено {value!r}")


@dataclass(frozen=True)
class StreamLimits:
    ttft_s: float = 5.0
    stall_s: float = 10.0
    total_s: float = 60.0

    def __post_init__(self) -> None:
        # TODO: ttft_s, stall_s, total_s — конечные числа > 0 (готовый помощник _positive), bool не годится;
        #       total_s меньше ttft_s -> ValueError
        ...


DEFAULT_LIMITS = StreamLimits()


def effective_limits(limits: StreamLimits, remaining_s: float | None) -> StreamLimits:
    # TODO: remaining_s None -> вернуть limits как есть
    # TODO: NaN или bool -> ValueError; remaining_s <= 0 -> ValueError (потоку нечего выделять)
    # TODO: иначе новый StreamLimits, где каждый из трёх лимитов = min(лимит, remaining_s)
    ...


# ---------------------------------------------------------------- обёртка над потоком (задание 1)


@dataclass(frozen=True)
class StreamResult:
    tokens: tuple[str, ...]
    reason: str
    elapsed_s: float
    ttft_s: float | None = None                 # время до первого токена; None — токенов не было
    gaps_s: tuple[float, ...] = ()              # паузы между соседними токенами (без ожидания первого)
    error: BaseException | None = field(default=None, compare=False)
    limit_s: float | None = None                # сколько ждали, когда сработал таймаут (None — не таймаут)

    @property
    def text(self) -> str:
        return "".join(self.tokens)

    @property
    def delivered_tokens(self) -> int:
        return len(self.tokens)

    @property
    def complete(self) -> bool:
        return self.reason == REASON_COMPLETE

    @property
    def partial(self) -> bool:
        return not self.complete and bool(self.tokens)

    @property
    def max_gap_s(self) -> float:
        return max(self.gaps_s, default=0.0)


async def guarded_stream(
    source: AsyncIterator[str],
    limits: StreamLimits = DEFAULT_LIMITS,
    *,
    clock: ClockFn | None = None,
    deadline_remaining: Callable[[], float | None] | None = None,
) -> StreamResult:
    # TODO: часы: clock или asyncio.get_running_loop().time. started = clock().
    # TODO: остаток срока запроса: deadline_remaining() или (если не передан) готовый _request_remaining_s().
    #       None — срока нет; иначе deadline_at = started + остаток (абсолютный момент)
    # TODO: цикл «ждём следующий токен». Перед каждым ожиданием выбрать, сколько ждать и КАКАЯ причина сработает:
    #         - токенов ещё нет -> limits.ttft_s (REASON_TTFT), есть -> limits.stall_s (REASON_STALL);
    #         - осталось от общего лимита: limits.total_s - (now - started); если меньше — ждём столько,
    #           причина REASON_TOTAL;
    #         - осталось до deadline_at; если СТРОГО меньше — ждём столько, причина REASON_DEADLINE
    #           (при равенстве побеждает локальная причина);
    #         - ждать <= 0: поток к источнику не трогаем, завершаем с этой причиной (limit_s = 0.0)
    # TODO: ожидание — `async with asyncio.timeout(wait) as scope: token = await anext(iterator)`,
    #       iterator = source.__aiter__().
    #         StopAsyncIteration: поток кончился — REASON_COMPLETE, если токены были, иначе REASON_EMPTY
    #         TimeoutError, и scope.expired() — наш таймаут: причина из выбора выше, limit_s = wait
    #         TimeoutError, но scope.expired() False — это собственный TimeoutError провайдера: REASON_ERROR
    #         любое другое Exception — REASON_ERROR, исключение в StreamResult.error (наружу НЕ бросать)
    #         CancelledError не перехватывать: отмена снаружи должна доходить до вызывающего
    # TODO: по каждому токену: первый — ttft_s = момент - started; остальные — пауза в gaps_s;
    # TODO: в finally закрыть источник: у iterator есть aclose — await iterator.aclose() (ошибки закрытия глушить),
    #       чтобы провайдер увидел отмену/закрытие и освободил соединение
    # TODO: вернуть StreamResult(tokens, reason, elapsed_s=clock() - started, ttft_s, gaps_s, error, limit_s)
    raise NotImplementedError


# ---------------------------------------------------------------- выбор лимитов по данным (задание 2)


def percentile(values: Iterable[float], q: float) -> float:
    # TODO: метод ближайшего ранга: отсортировать, взять элемент с рангом ceil(q * n) (нумерация с 1, не меньше 1).
    #       q == 0 -> минимум. Пустой набор или q вне [0, 1] (в том числе NaN и bool) -> ValueError.
    #       Осторожно с плавающей точкой: q * n округляйте (round(..., 9)) перед ceil
    ...


def required_samples(q: float) -> int:
    # TODO: минимум наблюдений, чтобы перцентиль q не был шумом: выше него не меньше 10 наблюдений,
    #       ceil(10 / (1 - q)). 0.5 -> 20, 0.95 -> 200, 0.99 -> 1000, 0.999 -> 10000 (округляйте через round(..., 6)).
    #       q вне (0, 1) -> ValueError
    ...


def choose_limits(
    ttft_samples: Iterable[float],
    gap_samples: Iterable[float],
    *,
    expected_tokens: int,
    ttft_q: float = 0.99,
    stall_q: float = 0.999,
    total_q: float = 0.95,
    margin: float = 1.5,
    min_limit_s: float = 0.5,
    max_total_s: float | None = None,
) -> StreamLimits:
    # TODO: проверки (ValueError): expected_tokens >= 1 (не bool); margin >= 1; min_limit_s > 0; max_total_s (если
    #       задан) > 0; все значения выборок конечны и неотрицательны.
    #       Данных мало: ttft_samples < required_samples(ttft_q) или gap_samples < max(required_samples(stall_q),
    #       required_samples(total_q)) -> ValueError, в тексте сообщения — сколько нужно и сколько есть
    # TODO: ttft_s  = max(min_limit_s, margin * percentile(ttft, ttft_q))
    #       stall_s = max(min_limit_s, margin * percentile(gaps, stall_q))
    #       total_s = ttft_s + expected_tokens * percentile(gaps, total_q) * margin
    #       Каждое значение округляется ВВЕРХ до миллисекунды (math.ceil(round(x * 1000, 6)) / 1000)
    # TODO: max_total_s задан -> total_s = min(total_s, max_total_s); итог — StreamLimits (он сам отвергнет
    #       total_s < ttft_s)
    ...


def false_positive_share(gap_samples: Iterable[float], limit_s: float, tokens_per_stream: int) -> float:
    # TODO: доля здоровых стримов, которые хотя бы раз превысят limit_s между токенами.
    #       p = доля пауз строго больше limit_s в выборке; результат 1 - (1 - p) ** tokens_per_stream.
    #       Пустая выборка, limit_s <= 0 или tokens_per_stream < 1 -> ValueError
    ...


# ---------------------------------------------------------------- политика решения (задание 2)


@dataclass(frozen=True)
class PartialPolicy:
    max_attempts: int = 2                  # попыток на основном провайдере, включая первую
    hold_back_tokens: int = 0              # сколько первых токенов сервер держит в буфере и не показывает пользователю
    min_useful_tokens: int = 20            # от скольких токенов обрывок ответа ещё стоит показать
    allow_partial: bool = True             # разрешено ли отдавать неполный ответ
    can_discard_visible: bool = False      # умеет ли клиент стереть уже показанный текст и начать заново
    min_retry_s: float = 1.0               # меньше времени до срока — ни повтора, ни fallback

    def __post_init__(self) -> None:
        # TODO: ValueError, если max_attempts < 1, hold_back_tokens < 0, min_useful_tokens < 1 или min_retry_s < 0
        ...


@dataclass(frozen=True)
class Decision:
    action: str                            # одна из ACTION_*
    reason: str                            # причина завершения потока (result.reason)
    visible_tokens: int = 0                # сколько токенов пользователь уже видит
    discard_partial: bool = False          # клиенту нужно стереть показанный фрагмент перед новой попыткой


def decide(
    result: StreamResult,
    policy: PartialPolicy,
    *,
    attempt: int = 1,
    fallback_available: bool = False,
    time_left_s: float | None = None,
) -> Decision:
    # attempt — номер только что завершившейся попытки (с 1). attempt < 1 -> ValueError.
    # TODO: result.complete -> Decision(ACTION_ACCEPT, reason, число токенов)
    # TODO: visible = max(0, result.delivered_tokens - policy.hold_back_tokens) — токены, которые пользователь уже видит
    # TODO: visible == 0 и у result.error есть .status из NON_RETRYABLE_STATUSES -> ACTION_FAIL (повтор не поможет)
    # TODO: «время есть» = причина не REASON_DEADLINE И (time_left_s None или time_left_s >= policy.min_retry_s)
    # TODO: перезапуск (restart(discard)): если время есть — attempt < policy.max_attempts -> ACTION_RETRY;
    #       иначе fallback_available -> ACTION_FALLBACK; иначе перезапуска нет. discard_partial = discard
    # TODO: visible == 0 -> перезапуск без стирания; нет перезапуска -> ACTION_FAIL
    # TODO: иначе (пользователь уже видит текст):
    #         delivered_tokens >= min_useful_tokens и allow_partial -> ACTION_PARTIAL (не повторяем: задвоим текст);
    #         can_discard_visible -> перезапуск со стиранием, а если его нет — как ниже;
    #         иначе (стереть нельзя, либо перезапуска нет) -> ACTION_PARTIAL, если allow_partial, иначе ACTION_FAIL
    raise NotImplementedError


# ---------------------------------------------------------------- учёт токенов (задание 2)


@dataclass(frozen=True)
class TokenPrice:
    input_per_1k_rub: float
    output_per_1k_rub: float


@dataclass(frozen=True)
class AttemptUsage:
    request_id: str
    attempt: int
    provider: str
    prompt_tokens: int
    output_tokens: int
    accepted: bool = False                 # именно эту попытку увидел пользователь
    reason: str = REASON_COMPLETE


@dataclass(frozen=True)
class RequestUsage:
    request_id: str
    attempts: int = 0
    prompt_tokens: int = 0                 # оплачено входных токенов (все попытки)
    output_tokens: int = 0                 # оплачено выходных токенов (все попытки)
    delivered_tokens: int = 0              # выходные токены принятой попытки
    wasted_prompt_tokens: int = 0          # входные токены непринятых попыток
    wasted_output_tokens: int = 0          # выходные токены непринятых попыток

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.output_tokens

    @property
    def wasted_tokens(self) -> int:
        return self.wasted_prompt_tokens + self.wasted_output_tokens

    @property
    def waste_share(self) -> float:
        return self.wasted_tokens / self.total_tokens if self.total_tokens else 0.0


class StreamUsageLedger:
    def __init__(self) -> None:
        # TODO: хранилище попыток по request_id (внутри — по номеру попытки)
        ...

    def record(
        self,
        request_id: str,
        attempt: int,
        *,
        provider: str,
        prompt_tokens: int,
        output_tokens: int,
        accepted: bool = False,
        reason: str = REASON_COMPLETE,
    ) -> bool:
        # TODO: attempt < 1 или отрицательные токены -> ValueError
        # TODO: попытка (request_id, attempt) уже записана -> ничего не менять, вернуть False
        # TODO: accepted=True, а у запроса уже есть принятая попытка -> ValueError (пользователь видит один ответ)
        # TODO: сохранить AttemptUsage, вернуть True
        ...

    def attempts(self, request_id: str) -> tuple[AttemptUsage, ...]:
        # TODO: попытки запроса по возрастанию номера; неизвестный запрос -> ()
        ...

    def summary(self, request_id: str) -> RequestUsage:
        # TODO: неизвестный запрос -> RequestUsage(request_id) с нулями.
        #       Иначе: attempts, prompt_tokens и output_tokens — суммы по ВСЕМ попыткам (всё это оплачено);
        #       delivered_tokens — output_tokens принятой попытки (нет принятой -> 0);
        #       wasted_* — суммы по непринятым попыткам
        ...

    def cost_rub(self, request_id: str, prices: Mapping[str, TokenPrice]) -> float:
        # TODO: сумма по всем попыткам: prompt_tokens / 1000 * input_per_1k_rub + output_tokens / 1000 * output_per_1k_rub,
        #       цена берётся по provider попытки (нет цены — KeyError)
        ...
