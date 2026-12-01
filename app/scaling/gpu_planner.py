from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from app.llm.kv_cache import GIB, ModelConfig
from app.llm.quantization import FORMATS

__all__ = [
    "SERVING_FORMATS",
    "GpuSpec",
    "GPUS",
    "PlanConfig",
    "Workload",
    "MemoryFit",
    "PlanResult",
    "hidden_size",
    "check_format",
    "validate_parallelism",
    "weights_bytes_per_gpu",
    "kv_bytes_per_token_per_gpu",
    "memory_fit",
    "allreduce_time_s",
    "decode_step_s",
    "prefill_s",
    "evaluate",
    "replicas_needed",
    "enumerate_plans",
    "pareto_front",
    "cheapest",
    "compare_tp_vs_replicas",
]

# Форматы весов, которые рассматривает планировщик (имена из app.llm.quantization.FORMATS).
SERVING_FORMATS = ("fp16", "fp8", "awq_int4")

ACTIVATION_BYTES = 2  # активации между слоями передаются в fp16


@dataclass(frozen=True)
class GpuSpec:
    """Условная карточка GPU для учебных расчётов. Готовый класс, менять не нужно.

    Все числа — округлённые допущения примера, а не паспорт конкретного устройства и не прайс
    конкретного облака: перед реальным решением замените их своими замерами и тарифами.
    link_gb_s — достижимая скорость обмена между картами одного узла (NVLink или PCIe),
    link_latency_us — накладная задержка одного all-reduce.
    """

    name: str
    memory_gib: float
    bandwidth_gb_s: float
    compute_tflops: float
    price_rub_per_hour: float
    link_gb_s: float
    link_latency_us: float
    supports_fp8: bool
    max_gpus_per_node: int = 8
    bandwidth_efficiency: float = 0.7
    compute_efficiency: float = 0.5

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("пустое имя GPU")
        for label, value in (
            ("memory_gib", self.memory_gib),
            ("bandwidth_gb_s", self.bandwidth_gb_s),
            ("compute_tflops", self.compute_tflops),
            ("price_rub_per_hour", self.price_rub_per_hour),
            ("link_gb_s", self.link_gb_s),
        ):
            if not value > 0:
                raise ValueError(f"{label} должно быть положительным")
        if self.link_latency_us < 0:
            raise ValueError("link_latency_us не может быть отрицательным")
        if self.max_gpus_per_node < 1:
            raise ValueError("max_gpus_per_node должно быть положительным")
        for label, value in (
            ("bandwidth_efficiency", self.bandwidth_efficiency),
            ("compute_efficiency", self.compute_efficiency),
        ):
            if not 0 < value <= 1:
                raise ValueError(f"{label} должно быть в (0, 1]")

    @property
    def effective_bandwidth_bytes_s(self) -> float:
        return self.bandwidth_gb_s * 1e9 * self.bandwidth_efficiency

    @property
    def effective_flops(self) -> float:
        return self.compute_tflops * 1e12 * self.compute_efficiency


# УСЛОВНЫЕ допущения примера (не прайс и не паспорт): порядки величин, достаточные для сравнения схем.
GPUS: dict[str, GpuSpec] = {
    g.name: g
    for g in (
        GpuSpec("l4_24g", 24.0, 300.0, 120.0, 45.0, 28.0, 25.0, True),
        GpuSpec("l40s_48g", 48.0, 864.0, 360.0, 95.0, 28.0, 25.0, True),
        GpuSpec("a100_80g_pcie", 80.0, 1935.0, 312.0, 170.0, 28.0, 25.0, False),
        GpuSpec("a100_80g_nvlink", 80.0, 2039.0, 312.0, 190.0, 250.0, 8.0, False),
        GpuSpec("h100_80g_pcie", 80.0, 3350.0, 990.0, 300.0, 50.0, 20.0, True),
        GpuSpec("h100_80g_nvlink", 80.0, 3350.0, 990.0, 340.0, 400.0, 6.0, True),
    )
}


@dataclass(frozen=True)
class PlanConfig:
    """Одна конфигурация: тип GPU, степень tensor parallel, число реплик, формат весов."""

    gpu: str
    tp: int
    replicas: int
    fmt: str
    kv_bytes_per_elem: float = 2.0

    def __post_init__(self) -> None:
        if self.tp < 1 or self.replicas < 1:
            raise ValueError("tp и replicas должны быть >= 1")
        if self.kv_bytes_per_elem <= 0:
            raise ValueError("kv_bytes_per_elem должно быть положительным")

    @property
    def total_gpus(self) -> int:
        return self.tp * self.replicas


@dataclass(frozen=True)
class Workload:
    """Целевая нагрузка: поток запросов, размеры запроса и SLO."""

    target_rps: float
    prompt_tokens: int
    output_tokens: int
    ttft_slo_s: float
    latency_slo_s: float

    def __post_init__(self) -> None:
        if not self.target_rps > 0:
            raise ValueError("target_rps должно быть положительным")
        if self.prompt_tokens < 1 or self.output_tokens < 1:
            raise ValueError("prompt_tokens и output_tokens должны быть >= 1")
        if not self.ttft_slo_s > 0 or not self.latency_slo_s > 0:
            raise ValueError("SLO должны быть положительными")

    @property
    def context_tokens(self) -> int:
        return self.prompt_tokens + self.output_tokens


@dataclass(frozen=True)
class MemoryFit:
    weights_gib_per_gpu: float
    kv_budget_gib_per_gpu: float
    kv_tokens: int
    max_seqs: int
    fits: bool


@dataclass(frozen=True)
class PlanResult:
    config: PlanConfig
    fits: bool
    max_batch: int
    replica_rps: float
    fleet_rps: float
    ttft_s: float
    idle_latency_s: float
    full_batch_latency_s: float
    cost_per_hour_rub: float
    cost_per_1000_rub: float
    meets_load: bool
    meets_slo: bool

    @property
    def feasible(self) -> bool:
        return self.fits and self.meets_load and self.meets_slo

    @property
    def rps_per_gpu(self) -> float:
        return self.fleet_rps / self.config.total_gpus


def hidden_size(model: ModelConfig) -> int:
    return model.n_attention_heads * model.head_dim


# ---------------------------------------------------------------- задание 1: память и время


def check_format(gpu: GpuSpec, fmt: str) -> None:
    # TODO: fmt не из SERVING_FORMATS -> ValueError
    # TODO: семейство формата (FORMATS[fmt].family) == "fp8", а gpu.supports_fp8 == False -> ValueError
    ...


def validate_parallelism(model: ModelConfig, gpu: GpuSpec, tp: int) -> None:
    # TODO: ValueError, если tp < 1
    # TODO: ValueError, если tp больше gpu.max_gpus_per_node (мульти-нодовый TP не рассматриваем)
    # TODO: ValueError, если model.n_attention_heads не делится на tp без остатка
    ...


def weights_bytes_per_gpu(model: ModelConfig, fmt: str, tp: int) -> int:
    # TODO: неизвестный fmt (нет в FORMATS) или tp < 1 -> ValueError
    # TODO: ceil(n_params * bits_per_weight / 8 / tp) - веса делятся поровну между картами TP-группы
    ...


def kv_bytes_per_token_per_gpu(model: ModelConfig, tp: int, kv_bytes_per_elem: float = 2.0) -> int:
    # TODO: tp < 1 или kv_bytes_per_elem <= 0 -> ValueError
    # TODO: полный KV на токен = 2 * n_layers * n_kv_heads * head_dim * kv_bytes_per_elem
    # TODO: KV-головы шардируются по картам, но не мельче одной головы на карту:
    #       делить на min(tp, n_kv_heads); округлить вверх (math.ceil)
    ...


def memory_fit(
    model: ModelConfig,
    gpu: GpuSpec,
    tp: int,
    fmt: str,
    *,
    context_tokens: int,
    kv_bytes_per_elem: float = 2.0,
    gpu_memory_utilization: float = 0.9,
    overhead_gib: float = 2.0,
) -> MemoryFit:
    # TODO: ValueError: context_tokens < 1; gpu_memory_utilization вне (0, 1]; overhead_gib < 0
    # TODO: validate_parallelism(model, gpu, tp)
    # TODO: бюджет KV на карту = int(memory_gib * GIB * utilization) - веса на карту - int(overhead_gib * GIB),
    #       но не меньше 0
    # TODO: kv_tokens = бюджет // kv_bytes_per_token_per_gpu; max_seqs = kv_tokens // context_tokens
    # TODO: fits = max_seqs >= 1; гиби-поля MemoryFit - байты / GIB
    ...


def allreduce_time_s(model: ModelConfig, gpu: GpuSpec, tp: int, tokens: int) -> float:
    # TODO: tp < 1 или tokens < 1 -> ValueError; tp == 1 -> 0.0
    # TODO: размер сообщения = tokens * hidden_size(model) * ACTIVATION_BYTES
    # TODO: время одного all-reduce (кольцо) = 2 * (tp - 1) / tp * сообщение / (link_gb_s * 1e9)
    #       + link_latency_us * 1e-6
    # TODO: на каждый слой приходится 2 all-reduce (после внимания и после MLP): 2 * n_layers вызовов
    ...


def decode_step_s(
    model: ModelConfig,
    gpu: GpuSpec,
    tp: int,
    fmt: str,
    *,
    batch: int,
    context_tokens: int,
    kv_bytes_per_elem: float = 2.0,
) -> float:
    # TODO: batch < 1 или context_tokens < 1 -> ValueError
    # TODO: за шаг каждая карта читает свои веса и KV всего батча:
    #       weights_bytes_per_gpu + batch * context_tokens * kv_bytes_per_token_per_gpu
    # TODO: memory_s = байты / gpu.effective_bandwidth_bytes_s
    # TODO: compute_s = 2 * n_params * batch / tp / gpu.effective_flops
    # TODO: шаг = max(memory_s, compute_s) + allreduce_time_s(model, gpu, tp, batch)
    ...


def prefill_s(model: ModelConfig, gpu: GpuSpec, tp: int, fmt: str, *, prompt_tokens: int) -> float:
    # TODO: prompt_tokens < 1 -> ValueError
    # TODO: compute_s = 2 * n_params * prompt_tokens / tp / gpu.effective_flops
    # TODO: memory_s = веса на карту / gpu.effective_bandwidth_bytes_s (один проход по весам)
    # TODO: время = max(compute_s, memory_s) + allreduce_time_s(model, gpu, tp, prompt_tokens)
    ...


# ---------------------------------------------------------------- задание 2: оценка и выбор


def evaluate(
    model: ModelConfig,
    config: PlanConfig,
    workload: Workload,
    *,
    gpus: Mapping[str, GpuSpec] = GPUS,
    max_batch: int = 64,
    target_utilization: float = 0.7,
    gpu_memory_utilization: float = 0.9,
    overhead_gib: float = 2.0,
) -> PlanResult:
    # TODO: ValueError: max_batch < 1; target_utilization вне (0, 1]; config.gpu нет в gpus
    # TODO: check_format(gpu, config.fmt); memory_fit(..., context_tokens=workload.context_tokens, ...)
    #       (везде, где есть kv_bytes_per_elem, передавать config.kv_bytes_per_elem)
    # TODO: cost_per_hour_rub = config.total_gpus * price_rub_per_hour
    # TODO: модель не помещается -> PlanResult(fits=False, max_batch=0, replica_rps=0.0, fleet_rps=0.0,
    #       ttft_s / idle_latency_s / full_batch_latency_s / cost_per_1000_rub = math.inf,
    #       meets_load=False, meets_slo=False), стоимость в час посчитана
    # TODO: batch = min(mem.max_seqs, max_batch); ttft_s = prefill_s(...)
    # TODO: step_idle = decode_step_s(batch=1), step_full = decode_step_s(batch=batch), контекст = workload.context_tokens
    # TODO: цикл реплики = batch * ttft_s + output_tokens * step_full (prefill-ы идут по очереди);
    #       replica_rps = batch / цикл; fleet_rps = replica_rps * replicas
    # TODO: idle_latency_s = ttft_s + (output_tokens - 1) * step_idle;
    #       full_batch_latency_s = ttft_s + (output_tokens - 1) * step_full
    # TODO: cost_per_1000_rub = cost_per_hour / (target_rps * 3600) * 1000
    # TODO: meets_load = fleet_rps * target_utilization >= target_rps;
    #       meets_slo = ttft_s <= ttft_slo_s и full_batch_latency_s <= latency_slo_s
    ...


def replicas_needed(
    model: ModelConfig,
    gpu_name: str,
    tp: int,
    fmt: str,
    workload: Workload,
    *,
    gpus: Mapping[str, GpuSpec] = GPUS,
    kv_bytes_per_elem: float = 2.0,
    max_batch: int = 64,
    target_utilization: float = 0.7,
    gpu_memory_utilization: float = 0.9,
    overhead_gib: float = 2.0,
) -> int | None:
    # TODO: оценить одну реплику (evaluate с replicas=1, те же параметры)
    # TODO: не помещается -> None
    # TODO: иначе ceil(target_rps / (target_utilization * replica_rps)), но не меньше 1
    # ValueError для невозможных сочетаний (tp, формат, GPU) пробрасывается из evaluate
    ...


def enumerate_plans(
    model: ModelConfig,
    workload: Workload,
    *,
    gpus: Mapping[str, GpuSpec] = GPUS,
    tps: Sequence[int] = (1, 2, 4, 8),
    fmts: Sequence[str] = SERVING_FORMATS,
    kv_bytes_per_elem: float = 2.0,
    max_batch: int = 64,
    target_utilization: float = 0.7,
    gpu_memory_utilization: float = 0.9,
    overhead_gib: float = 2.0,
) -> list[PlanResult]:
    # TODO: перебрать gpus (в порядке словаря) x tps x fmts
    # TODO: сочетания, которые вызывают ValueError (tp не подходит, нет fp8), пропускать;
    #       replicas_needed вернул None (не помещается) - пропускать
    # TODO: для остальных - evaluate с минимальным числом реплик (kv_bytes_per_elem попадает в PlanConfig)
    # TODO: результат отсортировать по (cost_per_1000_rub, full_batch_latency_s, gpu, tp, fmt)
    ...


def pareto_front(results: Sequence[PlanResult]) -> list[PlanResult]:
    # TODO: рассматривать только results с feasible == True
    # TODO: вариант r вытеснен, если есть o не хуже по обоим критериям
    #       (cost_per_1000_rub и full_batch_latency_s, меньше - лучше) и строго лучше хотя бы по одному
    # TODO: равные точки не вытесняют друг друга; результат отсортировать по
    #       (cost_per_1000_rub, full_batch_latency_s, gpu, tp, fmt)
    ...


def cheapest(results: Sequence[PlanResult]) -> PlanResult | None:
    # TODO: среди feasible выбрать минимум по (cost_per_hour_rub, full_batch_latency_s,
    #       config.total_gpus, gpu, tp, fmt); нет допустимых -> None
    ...


def compare_tp_vs_replicas(
    model: ModelConfig,
    gpu_name: str,
    fmt: str,
    total_gpus: int,
    workload: Workload,
    *,
    gpus: Mapping[str, GpuSpec] = GPUS,
    kv_bytes_per_elem: float = 2.0,
    max_batch: int = 64,
    target_utilization: float = 0.7,
) -> list[PlanResult]:
    # TODO: total_gpus < 1 -> ValueError; неизвестный gpu_name -> ValueError; check_format(...)
    # TODO: для каждого tp от 1 до total_gpus, на который total_gpus делится нацело и для которого
    #       validate_parallelism не падает (иначе пропустить tp): evaluate(PlanConfig(gpu, tp, total_gpus // tp, fmt, ...))
    # TODO: порядок результатов - по возрастанию tp
    ...
