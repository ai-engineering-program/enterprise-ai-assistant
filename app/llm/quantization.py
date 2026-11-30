from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = [
    "SUPPORTED_BITS",
    "GIB",
    "NATIVE",
    "WEIGHT_ONLY",
    "EXPERIMENTAL",
    "UNSUPPORTED",
    "RUNTIMES",
    "HARDWARE",
    "QuantFormat",
    "FORMATS",
    "QuantizedTensor",
    "QuantError",
    "MemoryEstimate",
    "FormatChoice",
    "NoFeasibleFormat",
    "make_outlier_weights",
    "qrange",
    "effective_bits_per_weight",
    "quantize",
    "dequantize",
    "error_metrics",
    "error_by_block_size",
    "bits_per_weight",
    "weights_bytes",
    "memory_required",
    "decode_tokens_per_s_upper_bound",
    "support",
    "choose_format",
]

SUPPORTED_BITS = (4, 8)
GIB = 2**30

# Уровни поддержки пары «формат x runtime x железо» (учебная модель, см. задание).
NATIVE = "native"
WEIGHT_ONLY = "weight_only"
EXPERIMENTAL = "experimental"
UNSUPPORTED = "unsupported"

RUNTIMES = ("ollama", "llamacpp", "vllm")
HARDWARE = ("cpu", "apple_silicon", "nvidia_ampere", "nvidia_ada", "nvidia_hopper")


@dataclass(frozen=True)
class QuantFormat:
    name: str
    family: str  # "none" | "gguf" | "gptq" | "awq" | "fp8" | "int8" | "bnb"
    bits_per_weight: float  # эффективные биты на вес с учётом масштабов
    approximate: bool  # True: значение приблизительное (зависит от модели/упаковки)


# Порядок записей важен: он используется как tie-break в choose_format.
FORMATS: dict[str, QuantFormat] = {
    f.name: f
    for f in (
        QuantFormat("fp16", "none", 16.0, False),
        QuantFormat("fp8", "fp8", 8.0, True),
        QuantFormat("int8_w8a8", "int8", 8.0, True),
        QuantFormat("gguf_q8_0", "gguf", 8.5, False),
        QuantFormat("gguf_q6_k", "gguf", 6.5625, False),
        QuantFormat("gguf_q5_k_m", "gguf", 5.7, True),
        QuantFormat("gguf_q4_k_m", "gguf", 4.89, True),
        QuantFormat("bnb_nf4", "bnb", 4.5, True),
        QuantFormat("gptq_int4", "gptq", 4.16, True),
        QuantFormat("awq_int4", "awq", 4.16, True),
        QuantFormat("gguf_q3_k_m", "gguf", 3.91, True),
    )
}


@dataclass(frozen=True)
class QuantizedTensor:
    codes: np.ndarray  # int16, форма (n,)
    scales: np.ndarray  # float32, форма (n_blocks,)
    zero_points: np.ndarray  # int16, форма (n_blocks,); нули для симметричного режима
    bits: int
    block_size: int
    symmetric: bool
    length: int

    @property
    def n_blocks(self) -> int:
        return math.ceil(self.length / self.block_size)


@dataclass(frozen=True)
class QuantError:
    mse: float
    rmse: float
    max_abs: float
    mean_abs: float
    sqnr_db: float
    cosine: float


@dataclass(frozen=True)
class MemoryEstimate:
    weights_gib: float
    kv_cache_gib: float
    overhead_gib: float
    total_gib: float

    def fits(self, budget_gib: float) -> bool:
        return self.total_gib <= budget_gib


@dataclass(frozen=True)
class FormatChoice:
    format: QuantFormat
    support: str
    memory: MemoryEstimate


class NoFeasibleFormat(Exception):
    """Ни один формат не подошёл под ограничения по памяти, runtime и железу."""


def make_outlier_weights(
    n: int, *, seed: int = 0, outlier_every: int = 0, outlier_scale: float = 20.0
) -> np.ndarray:
    """Готовый генератор тестовых весов: N(0, 0.02) и, опционально, выбросы.

    Каждый outlier_every-й элемент (если outlier_every > 0) умножается на outlier_scale.
    """
    rng = np.random.default_rng(seed)
    w = rng.normal(0.0, 0.02, size=n).astype(np.float32)
    if outlier_every > 0:
        w[::outlier_every] *= np.float32(outlier_scale)
    return w


# ---------------------------------------------------------------------------
# Задание 1: поблочное квантование и метрики ошибки
# ---------------------------------------------------------------------------


def qrange(bits: int, symmetric: bool) -> tuple[int, int]:
    # TODO: bits не из SUPPORTED_BITS -> ValueError
    # TODO: симметричный режим -> (-(2**(bits-1) - 1), 2**(bits-1) - 1)
    # TODO: асимметричный режим -> (0, 2**bits - 1)
    ...


def effective_bits_per_weight(
    bits: int, block_size: int, symmetric: bool, scale_bits: int = 16
) -> float:
    # TODO: bits + (scale_bits + (0 если symmetric, иначе bits)) / block_size
    # TODO: block_size < 1 -> ValueError
    ...


def quantize(
    weights: np.ndarray, *, bits: int = 8, block_size: int = 32, symmetric: bool = True
) -> QuantizedTensor:
    # TODO: валидация: weights - одномерный непустой массив конечных чисел, bits из
    #       SUPPORTED_BITS, block_size >= 1 (иначе ValueError)
    # TODO: резать вектор на блоки по block_size (последний блок может быть короче)
    # TODO: симметричный режим: scale = max|x| / qmax (float32), нулевой блок -> scale 1.0;
    #       codes = clip(rint(x / scale), -qmax, qmax); zero_point = 0
    # TODO: асимметричный режим: lo = min(min(x), 0), hi = max(max(x), 0);
    #       scale = (hi - lo) / (qmax - qmin) (float32), при hi == lo -> 1.0;
    #       zero_point = clip(rint(qmin - lo / scale), qmin, qmax);
    #       codes = clip(rint(x / scale) + zero_point, qmin, qmax)
    # TODO: округление - np.rint (к ближайшему чётному); расчёты в float64
    ...


def dequantize(qt: QuantizedTensor) -> np.ndarray:
    # TODO: (codes - zero_point_блока) * scale_блока, результат float32 длины qt.length
    ...


def error_metrics(original: np.ndarray, restored: np.ndarray) -> QuantError:
    # TODO: формы должны совпадать, иначе ValueError; считать в float64
    # TODO: mse, rmse, max_abs, mean_abs ошибки (restored - original)
    # TODO: sqnr_db = 10*log10(mean(x^2) / mse); mse == 0 -> inf; мощность сигнала 0 -> -inf
    # TODO: cosine - косинусная близость; оба вектора нулевые -> 1.0, один нулевой -> 0.0
    ...


def error_by_block_size(
    weights: np.ndarray,
    block_sizes: list[int],
    *,
    bits: int = 4,
    symmetric: bool = True,
) -> dict[int, QuantError]:
    # TODO: для каждого block_size: quantize -> dequantize -> error_metrics
    # TODO: ключи словаря - в порядке block_sizes
    ...


# ---------------------------------------------------------------------------
# Задание 2: размер модели, память, совместимость и выбор формата
# ---------------------------------------------------------------------------


def bits_per_weight(fmt: str) -> float:
    # TODO: bits_per_weight формата из FORMATS; неизвестное имя -> ValueError
    ...


def weights_bytes(n_params: int, fmt: str) -> int:
    # TODO: ceil(n_params * bits_per_weight / 8); n_params <= 0 -> ValueError
    ...


def memory_required(
    n_params: int,
    fmt: str,
    *,
    kv_cache_bytes: int = 0,
    overhead_ratio: float = 0.1,
) -> MemoryEstimate:
    # TODO: weights = weights_bytes(...), overhead = (weights + kv_cache_bytes) * overhead_ratio
    # TODO: все поля MemoryEstimate - в GiB (деление на GIB); total = сумма трёх частей
    # TODO: kv_cache_bytes < 0 или overhead_ratio вне [0, 1] -> ValueError
    ...


def decode_tokens_per_s_upper_bound(weights_size_bytes: int, bandwidth_gb_s: float) -> float:
    # TODO: bandwidth_gb_s * 1e9 / weights_size_bytes (decode при batch=1 упирается в память)
    # TODO: неположительные аргументы -> ValueError
    ...


def support(fmt: str, runtime: str, hardware: str) -> str:
    # TODO: неизвестный формат / runtime / железо -> ValueError
    # TODO: правила из задания: ollama и llamacpp, vllm по семействам формата и железу
    ...


def choose_format(
    n_params: int,
    *,
    memory_gib: float,
    runtime: str,
    hardware: str,
    kv_cache_bytes: int = 0,
    overhead_ratio: float = 0.1,
    allow_experimental: bool = False,
    min_bits_per_weight: float = 0.0,
) -> FormatChoice:
    # TODO: кандидаты - форматы с support != UNSUPPORTED (EXPERIMENTAL - только если
    #       allow_experimental), bits_per_weight >= min_bits_per_weight и memory.fits(memory_gib)
    # TODO: выбрать максимум bits_per_weight; при равенстве - лучшая поддержка
    #       (NATIVE < WEIGHT_ONLY < EXPERIMENTAL), затем порядок в FORMATS
    # TODO: кандидатов нет -> NoFeasibleFormat с понятным сообщением
    ...
