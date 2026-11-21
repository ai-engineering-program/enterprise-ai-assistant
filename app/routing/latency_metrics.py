from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass


__all__ = [
    "DEFAULT_BUCKETS",
    "QUANTILES",
    "UNKNOWN",
    "PATH_HEADER",
    "MODEL_HEADER",
    "CLASS_HEADER",
    "KEY_FIELDS",
    "min_samples_for_quantile",
    "LatencyHistogram",
    "LatencyKey",
    "RequestTimer",
    "LatencyRecorder",
    "LatencyMiddleware",
]

# Верхние границы интервалов гистограммы, секунды (урок 4.2). Включают бюджеты задержки: 2, 5 и 15 с.
# Значение, равное границе, попадает в интервал с этой границей (как «le» в Prometheus).
# Сверх последней границы — отдельный интервал «+Inf».
DEFAULT_BUCKETS: tuple[float, ...] = (
    0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.5, 10.0, 15.0, 20.0, 30.0, 60.0,
)

QUANTILES: dict[str, float] = {"p50": 0.5, "p95": 0.95, "p99": 0.99}

UNKNOWN = "unknown"   # значение метки, если заголовка нет

# Заголовки ответа (ASGI передаёт их в нижнем регистре), по которым промежуточный слой берёт метки.
PATH_HEADER = b"x-path"                 # путь обработки: fast / slow / async (урок 4.1)
MODEL_HEADER = b"x-model"               # выбранная модель
CLASS_HEADER = b"x-request-class"       # класс запроса: simple / medium / complex

# Поля ключа LatencyKey; по ним можно группировать сводку.
KEY_FIELDS: tuple[str, ...] = ("endpoint", "path", "model", "request_class")


def min_samples_for_quantile(q: float) -> int:
    # TODO: минимальное число наблюдений, при котором перцентиль q считается надёжным:
    #       выше него должно лежать не меньше 10 наблюдений, то есть ceil(10 / (1 - q)).
    #       p50 -> 20, p95 -> 200, p99 -> 1000. q вне (0, 1) -> ValueError.
    #       Осторожно с плавающей точкой: 10 / (1 - 0.99) даёт 1000.0000000000009 — округлите разумно
    #       (например, round(..., 6) перед ceil)
    ...


class LatencyHistogram:
    """Гистограмма задержек с фиксированными границами интервалов."""

    def __init__(self, bounds: Sequence[float] = DEFAULT_BUCKETS) -> None:
        # TODO: bounds — непустая строго возрастающая последовательность положительных чисел, иначе ValueError
        # TODO: сохранить self.bounds (кортеж), счётчики интервалов (len(bounds) + 1, последний — «+Inf»),
        #       общее число наблюдений и сумму значений
        ...

    @property
    def count(self) -> int:
        # TODO: число наблюдений
        ...

    @property
    def total(self) -> float:
        # TODO: сумма всех наблюдённых значений, секунды
        ...

    def observe(self, seconds: float) -> None:
        # TODO: отрицательное число, NaN или бесконечность -> ValueError.
        #       Найти интервал: первая граница >= seconds (значение, равное границе, — в этот интервал);
        #       если такой нет — интервал «+Inf». Увеличить счётчик, count и total
        ...

    def mean(self) -> float | None:
        # TODO: total / count; None, если наблюдений нет
        ...

    def quantile(self, q: float) -> float | None:
        # TODO: оценка перцентиля q (0 < q <= 1), иначе ValueError; пустая гистограмма -> None.
        #       target = q * count. Найти первый интервал, где накопленная сумма счётчиков >= target.
        #       Внутри интервала — линейная интерполяция между нижней и верхней границей:
        #       lower + (upper - lower) * (target - накоплено_до_интервала) / счётчик_интервала.
        #       Нижняя граница первого интервала — 0. Если перцентиль попал в интервал «+Inf»,
        #       вернуть последнюю конечную границу (точнее оценить нельзя)
        ...

    def fraction_within(self, limit: float) -> float | None:
        # TODO: доля наблюдений с задержкой <= limit; None, если наблюдений нет.
        #       limit должен быть одной из границ self.bounds, иначе ValueError (гистограмма не знает
        #       точных значений внутри интервала)
        ...

    def merge(self, other: LatencyHistogram) -> LatencyHistogram:
        # TODO: вернуть НОВУЮ гистограмму: счётчики, count и total складываются; self и other не меняются.
        #       Разные границы -> ValueError
        ...

    def to_dict(self) -> dict:
        # TODO: {"bounds": [...], "counts": [...], "total": float} — снимок для передачи между экземплярами сервиса
        ...

    @classmethod
    def from_dict(cls, data: dict) -> LatencyHistogram:
        # TODO: восстановить гистограмму из to_dict(); число счётчиков != len(bounds) + 1 -> ValueError
        ...


@dataclass(frozen=True)
class LatencyKey:
    """Разрез, в котором копятся задержки. Поле path — путь обработки (fast/slow/async), не URL."""

    endpoint: str          # URL-маршрут, например "/query"
    path: str = UNKNOWN
    model: str = UNKNOWN
    request_class: str = UNKNOWN


class RequestTimer:
    """Секундомер одного запроса с внедряемыми часами."""

    def __init__(self, clock: Callable[[], float]) -> None:
        # TODO: запомнить часы и момент старта clock()
        ...

    def first_token(self) -> None:
        # TODO: зафиксировать момент первого токена; повторные вызовы ничего не меняют
        ...

    def stop(self) -> tuple[float, float]:
        # TODO: вернуть (ttft, total) в секундах: total = clock() - старт; ttft = момент первого токена - старт,
        #       а если first_token() не вызывали (ответ без потока) — ttft = total
        ...


class LatencyRecorder:
    """Копит задержки по ключам: для каждого ключа две гистограммы — время до первого токена и полное время."""

    def __init__(
        self,
        clock: Callable[[], float] = time.monotonic,
        bounds: Sequence[float] = DEFAULT_BUCKETS,
    ) -> None:
        # TODO: сохранить часы и границы; словарь LatencyKey -> (гистограмма TTFT, гистограмма полного времени)
        ...

    def start(self) -> RequestTimer:
        # TODO: вернуть RequestTimer на часах рекордера
        ...

    def observe(self, key: LatencyKey, ttft_s: float, total_s: float) -> None:
        # TODO: ttft_s > total_s -> ValueError; иначе записать оба значения в гистограммы ключа (создать при первом разе)
        ...

    def get(self, key: LatencyKey) -> tuple[LatencyHistogram, LatencyHistogram] | None:
        # TODO: вернуть (гистограмма TTFT, гистограмма полного времени) для ключа или None, если замеров не было
        ...

    def summary(self, group_by: Sequence[str] = ("path", "model")) -> dict[tuple[str, ...], dict]:
        # TODO: сгруппировать ключи по полям group_by (подмножество KEY_FIELDS, иначе ValueError),
        #       гистограммы одной группы ОБЪЕДИНИТЬ через merge (не усреднять перцентили!).
        #       Результат: {значения полей: {"count": N,
        #                                     "ttft": {"p50": .., "p95": .., "p99": ..},
        #                                     "total": {"p50": .., "p95": .., "p99": ..},
        #                                     "reliable": {"p95": bool, "p99": bool}}}
        #       reliable: count >= min_samples_for_quantile(q)
        ...


class LatencyMiddleware:
    """Промежуточный слой ASGI: измеряет задержки каждого HTTP-запроса и пишет их в LatencyRecorder."""

    def __init__(self, app, recorder: LatencyRecorder, ignore_endpoints: Sequence[str] = ("/health",)) -> None:
        # TODO: сохранить app, recorder и ignore_endpoints
        ...

    async def __call__(self, scope, receive, send) -> None:
        # TODO: не HTTP (scope["type"] != "http") и ignored endpoints (scope["path"]) — передать дальше без замеров.
        #       Иначе: timer = recorder.start(); обернуть send:
        #         - "http.response.start": прочитать метки из заголовков PATH_HEADER / MODEL_HEADER / CLASS_HEADER
        #           (значения bytes -> str; нет заголовка -> UNKNOWN);
        #         - "http.response.body" с непустым body: первый раз — timer.first_token();
        #         - "http.response.body" с more_body == False: ответ завершён -> ttft, total = timer.stop() и
        #           recorder.observe(LatencyKey(endpoint=scope["path"], ...), ttft, total).
        #       Каждое сообщение передаётся в исходный send. Оборванный ответ (more_body не стал False)
        #       не записывается. Исключение приложения пробрасывается наружу
        ...
