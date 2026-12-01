from __future__ import annotations

import random
from collections.abc import Sequence  # noqa: F401
from dataclasses import dataclass

__all__ = [
    "LoadModel",
    "WorkloadProfile",
    "AcceptanceStats",
    "Recommendation",
    "expected_tokens_per_step",
    "speedup_simple",
    "speedup",
    "breakeven_alpha",
    "max_useful_batch",
    "simulate_acceptance",
    "recommend",
]


def _check_alpha(alpha: float) -> None:
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha должна быть в [0, 1], получено {alpha}")


@dataclass(frozen=True)
class LoadModel:
    """Грубая roofline-модель. Время шага целевой модели измеряется в единицах «шага при малой загрузке»."""

    ridge_tokens: float = 32.0

    def __post_init__(self) -> None:
        if self.ridge_tokens <= 0:
            raise ValueError("ridge_tokens должен быть > 0")

    def step_factor(self, tokens: float) -> float:
        # TODO: tokens < 0 -> ValueError
        # TODO: вернуть max(1.0, tokens / ridge_tokens): пока токенов меньше ridge, шаг не растёт
        ...


@dataclass(frozen=True)
class WorkloadProfile:
    name: str
    alpha: float  # доля принятых draft-токенов на вашем трафике
    batch: int  # типичное число одновременно декодируемых последовательностей

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("name не должен быть пустым")
        _check_alpha(self.alpha)
        if self.batch < 1:
            raise ValueError("batch должен быть >= 1")


@dataclass(frozen=True)
class AcceptanceStats:
    steps: int  # число шагов «draft + проверка»
    tokens: int  # всего получено токенов (принятые + по одному «своему» на шаг)
    accepted: int  # принятые draft-токены
    trials: int  # проверенные позиции: принятые + по одному отказу на шаг с отказом
    rejections: int  # шаги, где draft-токен был отвергнут

    @property
    def mean_tokens_per_step(self) -> float:
        return self.tokens / self.steps if self.steps else 0.0

    @property
    def alpha_hat(self) -> float | None:
        # Оценка α: принятые / проверенные позиции. Делить на steps * k нельзя — оценка будет занижена.
        return self.accepted / self.trials if self.trials else None


@dataclass(frozen=True)
class Recommendation:
    enable: bool
    k: int  # 0, если включать не нужно
    speedup: float  # эффективное ускорение: 1.0, если решение — не включать
    speedup_by_k: dict[int, float]  # ускорение для каждого k = 1..k_max


def expected_tokens_per_step(alpha: float, k: int) -> float:
    # TODO: _check_alpha(alpha); k < 0 -> ValueError
    # TODO: (1 - alpha^(k+1)) / (1 - alpha); для alpha == 1.0 — k + 1 (деления на ноль быть не должно)
    ...


def speedup_simple(alpha: float, k: int, draft_cost_ratio: float) -> float:
    # TODO: draft_cost_ratio < 0 -> ValueError
    # TODO: E[токенов за шаг] / (1 + k * draft_cost_ratio) — модель для малой загрузки
    ...


def speedup(alpha: float, k: int, draft_cost_ratio: float, batch: int, load: LoadModel) -> float:
    # TODO: draft_cost_ratio < 0 или batch < 1 -> ValueError; k == 0 -> 1.0
    # TODO: base = load.step_factor(batch) — шаг обычного decode;
    #       цикл speculative = k * draft_cost_ratio * base (k шагов draft)
    #                          + load.step_factor(batch * (k + 1)) (проверка k+1 токенов на каждую последовательность)
    # TODO: ускорение = E[токенов за шаг] * base / цикл
    ...


def breakeven_alpha(k: int, draft_cost_ratio: float, batch: int, load: LoadModel) -> float | None:
    # TODO: k < 1 -> ValueError
    # TODO: если speedup при alpha = 1.0 меньше 1.0 -> None (не окупится никогда);
    #       если speedup при alpha = 0.0 уже >= 1.0 -> 0.0
    # TODO: иначе минимальная alpha с speedup >= 1.0 — бисекция по [0, 1] (speedup растёт с alpha), ~100 итераций
    ...


def max_useful_batch(
    alpha: float,
    k: int,
    draft_cost_ratio: float,
    load: LoadModel,
    *,
    min_gain: float = 1.0,
    max_batch: int = 1024,
) -> int:
    # TODO: max_batch < 1 -> ValueError
    # TODO: наибольший batch в 1..max_batch, при котором speedup >= min_gain
    #       (speedup не растёт с batch, поэтому можно остановиться на первом провале); 0, если и batch=1 не проходит
    ...


def simulate_acceptance(alpha: float, k: int, steps: int, rng: random.Random) -> AcceptanceStats:
    # TODO: _check_alpha(alpha); k < 0 или steps < 1 -> ValueError
    # TODO: на каждом шаге проверяйте позиции draft по порядку: позиция принимается, если rng.random() < alpha.
    #       Один вызов rng.random() на каждую проверяемую позицию; после первого отказа остальные позиции не проверяются.
    # TODO: шаг даёт принятые + 1 токен (бонусный или исправленный от целевой модели);
    #       accepted += принятые; trials += принятые + (1, если был отказ); rejections += 1, если был отказ
    ...


def recommend(
    profile: WorkloadProfile,
    *,
    draft_cost_ratio: float,
    load: LoadModel,
    k_max: int = 8,
    min_gain: float = 1.05,
) -> Recommendation:
    # TODO: k_max < 1 -> ValueError
    # TODO: таблица speedup_by_k для k = 1..k_max при profile.alpha и profile.batch
    # TODO: лучший k — с максимальным ускорением, при равенстве — меньший k
    # TODO: если лучшее ускорение >= min_gain -> Recommendation(True, k, ускорение, таблица),
    #       иначе Recommendation(False, 0, 1.0, таблица)
    ...
