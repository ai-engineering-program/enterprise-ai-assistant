from __future__ import annotations

import asyncio
import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any

import httpx

from app.llm.backend import (
    HEALTH_DEGRADED,
    HEALTH_OK,
    BackendTimeoutError,
    HealthStatus,
    ModelInfo,
    OpenAICompatBackend,
)

__all__ = [
    "KIND_VLLM",
    "DEFAULT_METRICS_PATH",
    "GIB",
    "LOAD_UNKNOWN",
    "LOAD_OK",
    "LOAD_BUSY",
    "LOAD_OVERLOADED",
    "REASON_NO_METRICS",
    "REASON_QUEUE_GROWING",
    "REASON_QUEUE_FULL",
    "REASON_KV_HIGH",
    "REASON_KV_FULL",
    "Sample",
    "MetricNames",
    "DEFAULT_METRIC_NAMES",
    "VllmLoad",
    "LoadPolicy",
    "DEFAULT_LOAD_POLICY",
    "LoadAssessment",
    "parse_prometheus_text",
    "extract_load",
    "queue_wait_estimate_s",
    "assess_load",
    "safe_gpu_memory_utilization",
    "vllm_options",
    "VllmBackend",
]

KIND_VLLM = "vllm"
DEFAULT_METRICS_PATH = "/metrics"
GIB = 1024**3

# Уровень нагрузки сервера по метрикам.
LOAD_UNKNOWN = "unknown"        # метрик нет: не знаем, не блокируем (fail-open)
LOAD_OK = "ok"
LOAD_BUSY = "busy"              # принимаем, но очередь растёт: сигнал для деградации и дашборда
LOAD_OVERLOADED = "overloaded"  # новые запросы принимать нельзя

# Причины, по которым нагрузка не «ok».
REASON_NO_METRICS = "metrics_unavailable"
REASON_QUEUE_GROWING = "queue_growing"
REASON_QUEUE_FULL = "queue_full"
REASON_KV_HIGH = "kv_cache_high"
REASON_KV_FULL = "kv_cache_full"


# ---------------------------------------------------------------- метрики Prometheus (готовые типы)


@dataclass(frozen=True)
class Sample:
    """Одна строка текстового формата Prometheus: имя, метки, число."""

    name: str
    labels: Mapping[str, str] = field(default_factory=dict)
    value: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "labels", MappingProxyType(dict(self.labels)))


@dataclass(frozen=True)
class MetricNames:
    """Имена метрик vLLM. Они менялись между версиями, поэтому для каждого сигнала — список кандидатов:
    берётся первое имя, под которым в ответе есть данные. Значения по умолчанию — отправная точка,
    а не гарантия: сверьте их с ответом /metrics вашей версии сервера."""

    running: tuple[str, ...] = ("vllm:num_requests_running",)
    waiting: tuple[str, ...] = ("vllm:num_requests_waiting",)
    kv_cache_usage: tuple[str, ...] = ("vllm:gpu_cache_usage_perc", "vllm:kv_cache_usage_perc")
    preemptions: tuple[str, ...] = ("vllm:num_preemptions_total",)
    kv_cache_scale: float = 1.0  # множитель к значению занятости: 0.01, если сервер отдаёт проценты


DEFAULT_METRIC_NAMES = MetricNames()


@dataclass(frozen=True)
class VllmLoad:
    """Нагрузка сервера. None — метрики нет в ответе (это не ноль!). error — почему не удалось прочитать."""

    running: float | None = None
    waiting: float | None = None
    kv_cache_usage: float | None = None  # доля занятых блоков KV cache, 0..1
    preemptions_total: float | None = None
    error: str = ""

    @property
    def known(self) -> bool:
        # TODO: истина, если известен хотя бы один из сигналов running / waiting / kv_cache_usage
        ...


@dataclass(frozen=True)
class LoadPolicy:
    busy_waiting: int = 4       # столько ждущих в очереди — уже «busy»
    max_waiting: int = 16       # больше ждущих — «overloaded»
    kv_busy: float = 0.85       # занятость KV cache от этой доли — «busy»
    kv_critical: float = 0.95   # от этой доли — «overloaded»

    def __post_init__(self) -> None:
        # TODO: busy_waiting и max_waiting — целые (не bool), 1 <= busy_waiting <= max_waiting
        # TODO: 0 < kv_busy <= kv_critical <= 1; нарушение — ValueError
        ...


DEFAULT_LOAD_POLICY = LoadPolicy()


@dataclass(frozen=True)
class LoadAssessment:
    level: str                            # LOAD_*
    accept: bool                          # можно ли отправлять новый запрос
    reasons: tuple[str, ...] = ()         # REASON_* — всё, что сработало, сначала очередь, затем KV cache
    estimated_wait_s: float | None = None


# ---------------------------------------------------------------- разбор и оценка


def parse_prometheus_text(text: str) -> list[Sample]:
    # TODO: текстовый формат: строки "# HELP ...", "# TYPE ..." и пустые пропускаем (CRLF тоже)
    # TODO: строка вида  имя  |  имя{метка="значение",...}  затем пробел и число, затем (необязательно) timestamp
    #       Имя метрики может содержать ":" (vllm:num_requests_waiting)
    # TODO: значение метки — в двойных кавычках; внутри допустимы "}", "," и пробелы, а также escape-последовательности
    #       \\  \"  \n. Нельзя резать строку по "}" или ","; после последней метки допускается запятая; "{}" — без меток
    # TODO: число — float(): понимает NaN, +Inf, -Inf и 1e3. Timestamp (целое) игнорируем
    # TODO: битую строку (нет значения, не число, незакрытая кавычка или скобка) ПРОПУСКАЕМ, остальные не страдают
    ...


def extract_load(
    samples: list[Sample], names: MetricNames = DEFAULT_METRIC_NAMES, *, model_name: str | None = None
) -> VllmLoad:
    # TODO: для каждого сигнала (running, waiting, kv_cache_usage, preemptions) перебрать кандидатов из names
    #       по порядку и взять ПЕРВОГО, у которого есть подходящие серии; нет ни одной — None
    # TODO: подходящая серия: имя совпало точно (не префикс: *_bucket и *_sum не годятся), значение конечное
    #       (NaN и ±Inf игнорируем); при заданном model_name отбрасываем серии с ДРУГИМ значением метки model_name,
    #       серии без этой метки оставляем
    # TODO: несколько серий (например, несколько engine): running, waiting, preemptions — сумма, kv_cache_usage — максимум
    #       (худший случай); затем kv_cache_usage умножить на names.kv_cache_scale
    ...


def queue_wait_estimate_s(waiting: float, running: float, avg_service_s: float) -> float | None:
    # TODO: закон Литтла. running запросов, каждый занимает слот avg_service_s секунд, значит слоты освобождаются
    #       со скоростью running / avg_service_s в секунду, и очередь из waiting запросов рассосётся за
    #       waiting * avg_service_s / running секунд
    # TODO: waiting < 0 или running < 0 или avg_service_s <= 0 -> ValueError; waiting == 0 -> 0.0 (даже при running == 0);
    #       waiting > 0 и running == 0 (сервер стоит) -> None, оценки нет
    ...


def assess_load(
    load: VllmLoad, policy: LoadPolicy = DEFAULT_LOAD_POLICY, *, avg_service_s: float | None = None
) -> LoadAssessment:
    # TODO: load.known == False -> LoadAssessment(LOAD_UNKNOWN, True, (REASON_NO_METRICS,), None): нет метрик — не блокируем
    # TODO: очередь: waiting > policy.max_waiting (СТРОГО) -> REASON_QUEUE_FULL и overloaded;
    #       иначе waiting >= policy.busy_waiting -> REASON_QUEUE_GROWING и busy
    # TODO: KV cache: usage >= policy.kv_critical -> REASON_KV_FULL и overloaded; иначе usage >= policy.kv_busy -> REASON_KV_HIGH и busy
    # TODO: итоговый level — худший из сработавших; reasons — все сработавшие (сначала очередь, затем KV cache);
    #       accept = level != LOAD_OVERLOADED; отсутствующий (None) сигнал ничего не вызывает
    # TODO: estimated_wait_s = queue_wait_estimate_s(...), только если заданы avg_service_s, waiting и running; иначе None
    ...


def safe_gpu_memory_utilization(
    gpu_total_bytes: int,
    neighbors_bytes: int,
    *,
    margin_bytes: int = 2 * GIB,
    max_utilization: float = 0.95,
) -> float:
    # TODO: доля памяти GPU, которую можно отдать vLLM, если на карте уже сидят соседи:
    #       (gpu_total - neighbors - margin) / gpu_total, ОКРУГЛЁННАЯ ВНИЗ до сотых (0.8231 -> 0.82) и не больше max_utilization
    #       Подсказка: floor(x * 100) страдает от ошибок float (0.8 * 100 = 80.00000000000001, а бывает 79.99999...);
    #       добавьте к x * 100 малую поправку вроде 1e-9
    # TODO: gpu_total <= 0, neighbors < 0, margin < 0, max_utilization вне (0, 1] -> ValueError
    # TODO: свободной памяти не осталось (результат <= 0) -> ValueError
    ...


def vllm_options(options: Mapping[str, Any]) -> dict[str, Any]:
    # TODO: вернуть НОВЫЙ словарь (вход не менять), готовый для VllmBackend(**...)
    # TODO: options["load_policy"], если это Mapping -> LoadPolicy(**...)
    # TODO: options["metric_names"], если это Mapping -> MetricNames(**...): строка в списковом поле — одно имя,
    #       остальные последовательности -> tuple, kv_cache_scale -> float
    # TODO: неизвестное поле (TypeError из dataclass) превратить в ValueError с понятным текстом: это ошибка конфигурации
    ...


# ---------------------------------------------------------------- адаптер


class VllmBackend(OpenAICompatBackend):
    kind = KIND_VLLM
    supports_json_schema = True

    def __init__(
        self,
        model: str,
        *,
        metric_names: MetricNames = DEFAULT_METRIC_NAMES,
        load_policy: LoadPolicy | None = DEFAULT_LOAD_POLICY,
        metrics_path: str = DEFAULT_METRICS_PATH,
        quantization: str | None = None,
        **kwargs: Any,
    ) -> None:
        # TODO: super().__init__(model, **kwargs); сохранить metric_names, load_policy, metrics_path, quantization
        ...

    def parse_model_info(self, data: Mapping[str, Any]) -> ModelInfo:
        # TODO: базовый разбор + dataclasses.replace: quantization=self.quantization,
        #       supports_json_schema=self.supports_json_schema
        ...

    async def metrics(self) -> list[Sample]:
        # TODO: GET metrics_path под asyncio.timeout(health_timeout_s) и httpx.Timeout(health_timeout_s)
        #       БЕЗ срока запроса (фоновый запрос: без outbound_headers и stage_budget); заголовки — extra_headers()
        #       и Authorization: Bearer при заданном api_key
        # TODO: таймаут -> BackendTimeoutError(backend=self.name, budget_s=...); httpx.HTTPError -> self._transport_error;
        #       status >= 400 -> raise self.map_error(...); иначе parse_prometheus_text(response.text)
        ...

    async def load(self) -> VllmLoad:
        # TODO: metrics() -> extract_load(samples, self.metric_names, model_name=self.model)
        # TODO: метод НЕ бросает: любое Exception (не CancelledError) -> VllmLoad(error=текст ошибки)
        ...

    async def admit(self, *, avg_service_s: float | None = None) -> LoadAssessment:
        # TODO: assess_load(await self.load(), политика, avg_service_s=...); если load_policy None — DEFAULT_LOAD_POLICY
        ...

    async def health(self) -> HealthStatus:
        # TODO: статус = await super().health(); состояние не ok или load_policy is None -> вернуть как есть
        #       (у упавшего сервера метрики не спрашиваем)
        # TODO: иначе load() + assess_load(load, self.load_policy); level == LOAD_OVERLOADED ->
        #       HealthStatus(HEALTH_DEGRADED, status.latency_s, "перегрузка: <причины через запятую>; ...", status.model_loaded);
        #       busy и ниже — вернуть исходный статус (занятый сервер — здоровый сервер)
        # TODO: метод по-прежнему никогда не бросает исключений
        ...
