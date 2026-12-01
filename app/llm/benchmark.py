from __future__ import annotations

import asyncio  # noqa: F401 - понадобится в measure_request / run_step
import math  # noqa: F401 - понадобится в percentile / find_saturation
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from app.llm.backend import GenerationParams, InferenceBackend  # noqa: F401

__all__ = [
    "REASON_NONE",
    "REASON_PLATEAU",
    "REASON_ERRORS",
    "BenchRequest",
    "sample_lengths",
    "make_workload",
    "RequestMetrics",
    "SLO",
    "percentile",
    "measure_request",
    "StepReport",
    "summarize_step",
    "run_step",
    "BenchConfig",
    "BenchReport",
    "run_benchmark",
    "Saturation",
    "find_saturation",
    "max_sustainable_concurrency",
]

REASON_NONE = "none"
REASON_PLATEAU = "throughput_plateau"
REASON_ERRORS = "errors"

ClockFn = Callable[[], float]


# --------------------------------------------------------------------------
# Нагрузка (готово)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class BenchRequest:
    id: str
    prompt: str
    max_tokens: int


def sample_lengths(n: int, *, median: int, sigma: float, low: int, high: int, seed: int) -> list[int]:
    """Готово: n длин из логнормального распределения (хвост вправо, как у реальных запросов),
    обрезанных до [low, high]. Результат зависит только от аргументов и seed."""
    if n < 0 or median < 1 or sigma < 0 or not 1 <= low <= high:
        raise ValueError("некорректные параметры распределения")
    rng = random.Random(seed)
    mu = math.log(median)
    return [min(high, max(low, round(rng.lognormvariate(mu, sigma)))) for _ in range(n)]


def make_workload(
    n: int,
    *,
    prompt_median: int = 400,
    prompt_sigma: float = 0.8,
    output_median: int = 150,
    output_sigma: float = 0.7,
    shared_prefix_tokens: int = 0,
    seed: int = 0,
) -> list[BenchRequest]:
    """Готово: реалистичная нагрузка. Промпт — общий префикс из shared_prefix_tokens слов
    + уникальная часть; «токен» здесь — слово, разделённое пробелом."""
    prompts = sample_lengths(n, median=prompt_median, sigma=prompt_sigma, low=8, high=prompt_median * 8, seed=seed)
    outputs = sample_lengths(n, median=output_median, sigma=output_sigma, low=4, high=output_median * 8, seed=seed + 1)
    prefix = " ".join(f"sys{i}" for i in range(shared_prefix_tokens))
    result = []
    for i, (p, o) in enumerate(zip(prompts, outputs)):
        body = " ".join(f"r{i}w{j}" for j in range(p))
        result.append(BenchRequest(id=f"req-{i}", prompt=f"{prefix} {body}".strip(), max_tokens=o))
    return result


# --------------------------------------------------------------------------
# Метрики одного запроса
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class RequestMetrics:
    request_id: str
    ok: bool
    started_s: float
    finished_s: float
    ttft_s: float | None = None
    output_tokens: int = 0
    gaps_s: tuple[float, ...] = ()      # паузы между соседними непустыми чанками (ITL)
    error: str = ""

    @property
    def latency_s(self) -> float:
        return self.finished_s - self.started_s

    @property
    def mean_itl_s(self) -> float | None:
        # TODO: среднее gaps_s; нет пауз (один токен или ни одного) -> None
        ...

    @property
    def tokens_per_s(self) -> float:
        # TODO: output_tokens / latency_s (скорость запроса «от начала до конца»); latency_s <= 0 -> 0.0
        ...


@dataclass(frozen=True)
class SLO:
    ttft_s: float | None = None
    itl_s: float | None = None
    latency_s: float | None = None

    def meets(self, m: RequestMetrics) -> bool:
        # TODO: запрос укладывается в SLO, если m.ok и выполнены ВСЕ заданные (не None) пороги:
        #       ttft_s: m.ttft_s не None и <= порога (границу включаем);
        #       itl_s: mean_itl_s <= порога; если паузы не измерены (mean_itl_s is None) — условие выполнено;
        #       latency_s: m.latency_s <= порога.
        #       Неуспешный запрос никогда не «хороший».
        ...


def percentile(values: Sequence[float], p: float) -> float:
    # TODO: перцентиль по методу nearest-rank: отсортировать, k = ceil(p * len(values) / 100)
    #       (сначала умножайте, потом делите: p / 100 * n даёт ошибки округления),
    #       вернуть элемент с номером k (нумерация с 1; k не меньше 1).
    #       Пустой values -> ValueError; p вне (0, 100] -> ValueError
    ...


async def measure_request(
    backend: InferenceBackend,
    request: BenchRequest,
    *,
    timeout_s: float | None = None,
    clock: ClockFn | None = None,
) -> RequestMetrics:
    # TODO: один замер. clock по умолчанию — asyncio.get_running_loop().time.
    #       started = clock(). Читать backend.stream(request.prompt, params=GenerationParams(max_tokens=request.max_tokens))
    #       внутри `async with asyncio.timeout(timeout_s)`.
    #       Чанк с НЕПУСТЫМ delta — это токен(ы): первый задаёт ttft_s (= время - started),
    #       каждый следующий добавляет в gaps_s паузу от предыдущего непустого чанка.
    #       Чанк с usage — запомнить usage.completion_tokens; output_tokens = это значение,
    #       а если usage не пришёл — число непустых чанков.
    #       Ошибки — это РЕЗУЛЬТАТ, а не исключение: TimeoutError -> ok=False, error="timeout";
    #       любое другое Exception -> ok=False, error=имя класса исключения. Уже собранные ttft/токены/паузы
    #       сохранять. CancelledError не глотать (она не наследует Exception — отдельный except не нужен).
    #       Поток закончился без единого токена и без ошибки -> ok=False, error="empty".
    #       finished_s = clock() после завершения (в том числе после ошибки).
    ...


# --------------------------------------------------------------------------
# Ступень нагрузки
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class StepReport:
    concurrency: int
    requests: int
    ok: int
    failed: int
    duration_s: float
    ttft_p50_s: float | None
    ttft_p95_s: float | None
    itl_p50_s: float | None
    itl_p95_s: float | None
    throughput_tok_s: float        # сервер: токены всех успешных ответов / длительность ступени
    per_request_tok_s: float       # клиент: средняя скорость одного запроса
    request_rate_rps: float
    good: int
    goodput_rps: float
    good_share: float
    error_share: float


def summarize_step(
    concurrency: int,
    results: Sequence[RequestMetrics],
    duration_s: float,
    slo: SLO | None = None,
) -> StepReport:
    # TODO: свернуть результаты ступени в StepReport.
    #       ok — успешные запросы, failed = len(results) - ok.
    #       ttft_* — перцентили (nearest-rank) ttft_s УСПЕШНЫХ запросов; itl_* — перцентили всех gaps_s
    #       успешных запросов (пул пауз, а не средние по запросам); нет данных -> None.
    #       throughput_tok_s = сумма output_tokens успешных / duration_s; per_request_tok_s = среднее tokens_per_s
    #       успешных (нет успешных -> 0.0); request_rate_rps = ok / duration_s.
    #       good = число запросов, укладывающихся в slo (slo=None -> просто успешные);
    #       goodput_rps = good / duration_s; good_share = good / len(results);
    #       error_share = failed / len(results). Пустой results -> доли 0.0.
    #       duration_s <= 0 -> все «в секунду» метрики 0.0.
    ...


async def run_step(
    backend: InferenceBackend,
    requests: Sequence[BenchRequest],
    concurrency: int,
    *,
    timeout_s: float | None = None,
    clock: ClockFn | None = None,
) -> tuple[list[RequestMetrics], float]:
    # TODO: closed loop. Запустить min(concurrency, len(requests)) воркеров; каждый берёт следующий
    #       запрос из ОБЩЕГО итератора, замеряет его (measure_request) и сразу берёт следующий,
    #       пока запросы не кончатся. Вернуть (результаты в порядке завершения, длительность ступени
    #       = время от старта до завершения последнего запроса).
    #       concurrency < 1 -> ValueError.
    ...


# --------------------------------------------------------------------------
# Весь бенчмарк
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class BenchConfig:
    concurrency_levels: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
    rounds_per_level: int = 4
    min_requests_per_level: int = 8
    warmup_requests: int = 2
    timeout_s: float | None = None
    slo: SLO | None = None

    def __post_init__(self) -> None:
        levels = self.concurrency_levels
        if not levels or any(c < 1 for c in levels) or list(levels) != sorted(set(levels)):
            raise ValueError("concurrency_levels: положительные, по возрастанию, без повторов")
        if self.rounds_per_level < 1 or self.min_requests_per_level < 1 or self.warmup_requests < 0:
            raise ValueError("некорректное число запросов")

    def requests_for(self, concurrency: int) -> int:
        return max(self.min_requests_per_level, concurrency * self.rounds_per_level)


@dataclass(frozen=True)
class BenchReport:
    steps: tuple[StepReport, ...]
    warmup_requests: int


async def run_benchmark(
    backend: InferenceBackend,
    workload: Sequence[BenchRequest],
    config: BenchConfig | None = None,
    *,
    clock: ClockFn | None = None,
) -> BenchReport:
    # TODO: config=None -> BenchConfig(). Пустая workload -> ValueError.
    #       Запросы берутся из workload ПО КРУГУ одним общим счётчиком: workload[offset % len(workload)],
    #       счётчик растёт и между разогревом и ступенями (каждая ступень видит новые запросы).
    #       1) разогрев: warmup_requests запросов с concurrency=1 — результаты отбросить (если > 0);
    #       2) для каждого уровня из concurrency_levels: config.requests_for(level) запросов,
    #          run_step -> summarize_step(level, results, duration, config.slo).
    #       Вернуть BenchReport(steps=..., warmup_requests=...).
    ...


# --------------------------------------------------------------------------
# Точка насыщения
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Saturation:
    saturated: bool
    reason: str                       # REASON_NONE / REASON_PLATEAU / REASON_ERRORS
    knee_concurrency: int | None      # последний «здоровый» уровень перед сработавшей ступенью
    trigger_concurrency: int | None   # ступень, на которой насыщение обнаружено
    peak_goodput_concurrency: int     # уровень с максимальным goodput_rps (при равенстве — меньший)


def _check_steps(steps: Sequence[StepReport]) -> None:
    if not steps:
        raise ValueError("нет ступеней")
    levels = [s.concurrency for s in steps]
    if levels != sorted(set(levels)):
        raise ValueError("ступени должны идти по возрастанию concurrency без повторов")


def find_saturation(
    steps: Sequence[StepReport],
    *,
    min_gain: float = 0.10,
    max_error_share: float = 0.05,
) -> Saturation:
    # TODO: _check_steps(steps). peak_goodput_concurrency — по всем ступеням.
    #       Идти по ступеням по порядку, первая сработавшая определяет результат:
    #       - error_share > max_error_share (строго) -> REASON_ERRORS;
    #       - (кроме первой ступени) относительный прирост throughput_tok_s к предыдущей ступени
    #         < min_gain (строго; падение тоже) -> REASON_PLATEAU. Если предыдущая пропускная способность 0:
    #         прирост бесконечен, когда текущая > 0, иначе 0.
    #       Ошибки на одной ступени проверять раньше плато.
    #       knee_concurrency — concurrency ПРЕДЫДУЩЕЙ ступени (None, если сработала первая),
    #       trigger_concurrency — сработавшей. Ничего не сработало -> Saturation(False, REASON_NONE, None, None, peak).
    ...


def max_sustainable_concurrency(steps: Sequence[StepReport], *, min_good_share: float = 0.95) -> int | None:
    # TODO: _check_steps(steps). Идти по ступеням по возрастанию и вернуть concurrency последней ступени
    #       ДО первой, где good_share < min_good_share (граница включается). Если уже первая не проходит — None.
    #       Последующие «снова хорошие» ступени не учитываются.
    ...
