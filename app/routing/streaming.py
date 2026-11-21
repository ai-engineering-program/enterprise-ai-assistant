from __future__ import annotations

import json
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence


__all__ = [
    "EVENT_STATUS",
    "EVENT_TOKEN",
    "EVENT_DONE",
    "HEARTBEAT_COMMENT",
    "HEARTBEAT_INTERVAL_S",
    "STATUS_TEXTS",
    "format_sse",
    "status_plan",
    "generated_tokens",
    "abandoned_request_cost",
    "cancellation_saving",
    "stream_events",
]

# Типы событий потока SSE (Server-Sent Events).
EVENT_STATUS = "status"   # промежуточный статус: {"stage": ..., "text": ...}
EVENT_TOKEN = "token"     # фрагмент ответа: {"text": ...}
EVENT_DONE = "done"       # конец ответа: {"tokens": N}

# Строка-комментарий SSE: клиент её игнорирует, а прокси и мобильная сеть видят живое соединение.
# Прокси «Навигатора» рвёт молчащее соединение через 30 с (урок 4.1), поэтому шлём раз в 10 с.
HEARTBEAT_COMMENT = ": ping\n\n"
HEARTBEAT_INTERVAL_S = 10.0

# Тексты промежуточных статусов по стадиям конвейера (ключи — как в STAGE_SECONDS, урок 4.1).
# Стадии без текста пользователю не показываются.
STATUS_TEXTS: dict[str, str] = {
    # TODO: заполните по таблице урока:
    #   "router"        -> "Принял вопрос…"
    #   "embed"         -> "Ищу в регламентах…"
    #   "search"        -> "Ищу в регламентах…"
    #   "rerank"        -> "Выбираю самые подходящие фрагменты…"
    #   "assemble"      -> "Готовлю ответ…"
    #   "validate_full" -> "Проверяю ответ по источникам…"
    # «validate_light» (0,01 с) не показываем: человек не успеет её прочитать
}


def format_sse(event: str, data: dict) -> str:
    # TODO: вернуть одно событие SSE: f"event: {event}\ndata: {JSON}\n\n".
    #       JSON — json.dumps(data, ensure_ascii=False) (русский текст не экранируется).
    #       event пустой или содержит перевод строки -> ValueError
    ...


def status_plan(stages: Sequence[str]) -> list[tuple[str, str]]:
    # TODO: по списку стадий вернуть [(стадия, текст статуса), ...] в том же порядке:
    #       - стадии без текста в STATUS_TEXTS пропускаются;
    #       - подряд идущие одинаковые тексты показываются один раз (первой из стадий):
    #         ["router", "embed", "search", "assemble"] -> router, embed («Ищу в регламентах…»), assemble
    ...


def generated_tokens(elapsed_s: float, generation_start_s: float, tokens_per_s: float, planned_tokens: int) -> int:
    # TODO: сколько токенов модель успела выдать к моменту elapsed_s.
    #       До generation_start_s (включительно) — 0, дальше int((elapsed_s - start) * tokens_per_s),
    #       но не больше planned_tokens. Отрицательные elapsed_s / generation_start_s / planned_tokens
    #       или tokens_per_s <= 0 -> ValueError
    ...


def abandoned_request_cost(
    input_tokens: int,
    planned_output_tokens: int,
    generated_before_leave: int,
    input_per_mtok: float,
    output_per_mtok: float,
    cancelled: bool,
) -> float:
    # TODO: во сколько рублей обошёлся брошенный запрос. Вход оплачен полностью всегда.
    #       Выход: если генерацию отменили — только generated_before_leave токенов, иначе — все planned_output_tokens
    #       (провайдер дописал ответ в пустоту). Цены — рубли за 1 млн токенов.
    #       Отрицательные числа и generated_before_leave > planned_output_tokens -> ValueError
    ...


def cancellation_saving(
    leave_at_s: float,
    generation_start_s: float,
    tokens_per_s: float,
    input_tokens: int,
    planned_output_tokens: int,
    input_per_mtok: float,
    output_per_mtok: float,
) -> float:
    # TODO: сколько рублей экономит отмена генерации, если сотрудник ушёл на секунде leave_at_s:
    #       стоимость без отмены минус стоимость с отменой. Используйте generated_tokens и abandoned_request_cost
    ...


async def stream_events(
    stage_names: AsyncIterator[str],
    tokens: AsyncIterator[str],
    is_disconnected: Callable[[], Awaitable[bool]],
    on_abandon: Callable[[bool], None] | None = None,
) -> AsyncIterator[str]:
    # TODO: асинхронный генератор строк SSE. Порядок работы:
    #  1. Пока есть стадии: ПЕРЕД запросом очередной стадии вызвать await is_disconnected().
    #     Если клиент ушёл — перейти к отмене (шаг 4) с first_token_seen=False.
    #     Иначе взять стадию через await stage_names.__anext__() (StopAsyncIteration — стадии кончились);
    #     если у стадии есть текст в STATUS_TEXTS и он не равен предыдущему показанному — отдать
    #     format_sse(EVENT_STATUS, {"stage": стадия, "text": текст}).
    #  2. Затем токены: ПЕРЕД запросом каждого токена (и перед проверкой конца потока) вызвать await is_disconnected().
    #     Ушёл — отмена (шаг 4) с first_token_seen = «уже отдали хотя бы один токен».
    #     Иначе взять токен через await tokens.__anext__() и отдать format_sse(EVENT_TOKEN, {"text": токен}).
    #     Так мы не просим у модели лишний токен после ухода клиента: каждый токен стоит денег.
    #  3. Токены кончились и клиент на месте — отдать format_sse(EVENT_DONE, {"tokens": число отданных токенов}).
    #  4. Отмена: вызвать on_abandon(first_token_seen) (если задан), закрыть источник токенов и стадий
    #     (await .aclose(), если у объекта есть такой метод), ничего больше не отдавать.
    #  Источник токенов нужно закрывать и тогда, когда сам генератор остановили снаружи (aclose() на stream_events
    #  из-за разрыва соединения): используйте try / finally.
    ...
    yield ""  # TODO: убрать; наличие yield делает функцию асинхронным генератором
