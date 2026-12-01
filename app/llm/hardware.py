from __future__ import annotations

import math
from dataclasses import dataclass, replace

from app.llm.kv_cache import GIB, ModelConfig, kv_bytes_per_token
from app.llm.quantization import FORMATS, memory_required, weights_bytes

__all__ = [
    "KIND_CPU",
    "KIND_GPU",
    "BOUND_MEMORY",
    "BOUND_COMPUTE",
    "Device",
    "DEVICES",
    "DecodeEstimate",
    "PrefillEstimate",
    "LatencyEstimate",
    "FitReport",
    "decode_estimate",
    "prefill_estimate",
    "request_latency",
    "fit_report",
    "max_gpu_layers",
    "offload_decode_tokens_per_s",
    "implied_bandwidth_gb_s",
    "calibrate_bandwidth_efficiency",
]

KIND_CPU = "cpu"
KIND_GPU = "gpu"
BOUND_MEMORY = "memory"
BOUND_COMPUTE = "compute"


@dataclass(frozen=True)
class Device:
    """Устройство, на котором крутится модель: CPU с RAM или GPU с VRAM.

    bandwidth_gb_s и compute_tflops — паспортные (пиковые) значения; в оценках они умножаются на
    коэффициенты достижимости: на практике decode редко получает больше 60-80% пиковой пропускной
    способности памяти. Готовый класс, менять не нужно.
    """

    name: str
    kind: str
    memory_gib: float
    bandwidth_gb_s: float
    compute_tflops: float
    bandwidth_efficiency: float = 0.7
    compute_efficiency: float = 0.5

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("пустое имя устройства")
        if self.kind not in (KIND_CPU, KIND_GPU):
            raise ValueError(f"неизвестный тип устройства {self.kind!r}")
        for label, value in (
            ("memory_gib", self.memory_gib),
            ("bandwidth_gb_s", self.bandwidth_gb_s),
            ("compute_tflops", self.compute_tflops),
        ):
            if not value > 0:
                raise ValueError(f"{label} должно быть положительным")
        for label, value in (
            ("bandwidth_efficiency", self.bandwidth_efficiency),
            ("compute_efficiency", self.compute_efficiency),
        ):
            if not 0 < value <= 1:
                raise ValueError(f"{label} должно быть в (0, 1]")

    @property
    def effective_bandwidth_bytes_s(self) -> float:
        """Достижимая пропускная способность памяти, байт/с."""
        return self.bandwidth_gb_s * 1e9 * self.bandwidth_efficiency

    @property
    def effective_flops(self) -> float:
        """Достижимая вычислительная мощность, FLOP/с."""
        return self.compute_tflops * 1e12 * self.compute_efficiency


# Паспортные значения округлены; коэффициенты достижимости — учебные допущения, их надо калибровать
# замером на своём железе (llama-bench), см. calibrate_bandwidth_efficiency.
DEVICES: dict[str, Device] = {
    d.name: d
    for d in (
        Device("cpu_64c_ddr4_8ch", KIND_CPU, 256.0, 204.8, 5.0, bandwidth_efficiency=0.6, compute_efficiency=0.4),
        Device("rtx_4090", KIND_GPU, 24.0, 1008.0, 165.0, bandwidth_efficiency=0.8, compute_efficiency=0.5),
        Device("a100_80g", KIND_GPU, 80.0, 2039.0, 312.0, bandwidth_efficiency=0.8, compute_efficiency=0.5),
        Device("m2_ultra", KIND_GPU, 192.0, 800.0, 27.0, bandwidth_efficiency=0.7, compute_efficiency=0.4),
    )
}


@dataclass(frozen=True)
class DecodeEstimate:
    step_s: float
    tokens_per_s_per_stream: float
    tokens_per_s_total: float
    bytes_per_step: int
    bound: str


@dataclass(frozen=True)
class PrefillEstimate:
    time_s: float
    tokens_per_s: float
    bound: str


@dataclass(frozen=True)
class LatencyEstimate:
    ttft_s: float
    total_s: float


@dataclass(frozen=True)
class FitReport:
    fits: bool
    required_gib: float
    available_gib: float
    weights_gib: float
    kv_gib: float
    max_total_context_tokens: int
    max_context_per_slot: int


def _check_format(fmt: str) -> None:
    if fmt not in FORMATS:
        raise ValueError(f"неизвестный формат {fmt!r}")


def decode_estimate(
    device: Device,
    config: ModelConfig,
    fmt: str,
    *,
    context_tokens: int = 0,
    batch: int = 1,
    kv_bytes_per_elem: float = 2.0,
) -> DecodeEstimate:
    # TODO: _check_format(fmt); context_tokens < 0 или batch < 1 -> ValueError
    # TODO: bytes_per_step = веса (weights_bytes из quantization) + KV, который читает шаг:
    #       batch * context_tokens * kv_bytes_per_token(config, kv_bytes_per_elem)
    # TODO: memory_s = bytes_per_step / эффективная пропускная способность;
    #       compute_s = 2 * n_params * batch / эффективные FLOP/с
    # TODO: step_s = max(memory_s, compute_s) (roofline); bound = BOUND_COMPUTE, только если compute_s > memory_s
    # TODO: на один поток 1 / step_s, суммарно batch / step_s
    ...


def prefill_estimate(
    device: Device,
    config: ModelConfig,
    fmt: str,
    prompt_tokens: int,
    *,
    batch_tokens: int = 512,
) -> PrefillEstimate:
    # TODO: _check_format(fmt); prompt_tokens < 1 или batch_tokens < 1 -> ValueError
    # TODO: compute_s = 2 * n_params * prompt_tokens / эффективные FLOP/с
    # TODO: веса читаются один раз на каждый проход по batch_tokens токенов:
    #       passes = ceil(prompt_tokens / batch_tokens); memory_s = passes * weights / эффективная пропускная способность
    # TODO: time_s = max(compute_s, memory_s); bound = BOUND_COMPUTE при compute_s >= memory_s
    # TODO: tokens_per_s = prompt_tokens / time_s
    ...


def request_latency(prefill: PrefillEstimate, decode: DecodeEstimate, output_tokens: int) -> LatencyEstimate:
    # TODO: output_tokens < 1 -> ValueError
    # TODO: ttft_s = время prefill (первый токен выдаёт сам проход prefill);
    #       total_s = ttft_s + (output_tokens - 1) * шаг decode
    ...


def fit_report(
    device: Device,
    config: ModelConfig,
    fmt: str,
    *,
    context_tokens: int,
    n_slots: int = 1,
    kv_bytes_per_elem: float = 2.0,
    overhead_ratio: float = 0.1,
    reserve_gib: float = 0.0,
) -> FitReport:
    # TODO: _check_format(fmt); context_tokens < 1 или n_slots < 1 -> ValueError;
    #       reserve_gib вне [0, memory_gib) -> ValueError
    # TODO: KV-кэш общий на все слоты: kv_bytes = context_tokens * n_slots * kv_bytes_per_token(...)
    # TODO: оценка памяти через memory_required(config.n_params, fmt, kv_cache_bytes=..., overhead_ratio=...)
    # TODO: available_gib = memory_gib - reserve_gib; fits = total_gib <= available_gib
    # TODO: сколько токенов KV поместилось бы в память при тех же весах и overhead_ratio
    #       (свободные байты = available * GIB / (1 + overhead_ratio) - weights); не меньше 0;
    #       max_context_per_slot — целочисленное деление на n_slots
    ...


def max_gpu_layers(
    device: Device,
    config: ModelConfig,
    fmt: str,
    *,
    context_tokens: int,
    n_slots: int = 1,
    kv_bytes_per_elem: float = 2.0,
    overhead_ratio: float = 0.1,
    reserve_gib: float = 0.0,
) -> int:
    # TODO: те же проверки, что в fit_report
    # TODO: допущение: слои одинаковы, на слой приходится 1 / n_layers общей оценки памяти (веса + KV + overhead)
    # TODO: сколько слоёв помещается в memory_gib - reserve_gib; результат ограничить диапазоном [0, n_layers]
    ...


def offload_decode_tokens_per_s(
    gpu: Device,
    cpu: Device,
    config: ModelConfig,
    fmt: str,
    gpu_layers: int,
    *,
    context_tokens: int = 0,
) -> float:
    # TODO: gpu_layers вне [0, n_layers] -> ValueError
    # TODO: слои исполняются последовательно, поэтому складываются ВРЕМЕНА шага, а не скорости:
    #       share = gpu_layers / n_layers; шаг = share * шаг_на_gpu + (1 - share) * шаг_на_cpu
    #       (шаг каждого устройства — decode_estimate на всей модели, batch=1)
    # TODO: вернуть 1 / шаг
    ...


def implied_bandwidth_gb_s(measured_tokens_per_s: float, weights_size_bytes: float, kv_read_bytes: float = 0.0) -> float:
    # TODO: неположительная скорость или размер весов, отрицательный kv_read_bytes -> ValueError
    # TODO: байт читается за шаг (веса + KV) умножить на токенов/с, перевести в ГБ/с (1e9)
    ...


def calibrate_bandwidth_efficiency(
    device: Device,
    measured_tokens_per_s: float,
    config: ModelConfig,
    fmt: str,
    *,
    context_tokens: int = 0,
    kv_bytes_per_elem: float = 2.0,
) -> Device:
    # TODO: _check_format(fmt); KV, читаемый за шаг, = context_tokens * kv_bytes_per_token(...)
    # TODO: implied = implied_bandwidth_gb_s(...); efficiency = implied / device.bandwidth_gb_s
    # TODO: efficiency > 1 -> ValueError (замер выше паспортного предела — ошибка в замере)
    # TODO: вернуть НОВЫЙ Device через dataclasses.replace (исходный не менять)
    ...
