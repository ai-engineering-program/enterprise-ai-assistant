from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


__all__ = [
    "StepSpec",
    "PipelineReport",
    "pipeline_reliability",
    "expected_failures",
    "required_step_reliability",
    "step_reliability_with_retries",
    "expected_attempts",
    "analyze_pipeline",
]


@dataclass(frozen=True)
class StepSpec:
    """Один LLM-шаг pipeline: надёжность одной попытки и её стоимость в рублях."""

    name: str
    reliability: float        # доля попыток, давших валидный результат, от 0 до 1
    attempt_cost_rub: float   # стоимость одной попытки (например, из CostCalculator курса 5)

    def __post_init__(self) -> None:
        # TODO: reliability вне [0, 1] -> ValueError
        # TODO: attempt_cost_rub < 0 -> ValueError
        ...


@dataclass(frozen=True)
class PipelineReport:
    """Сводка по pipeline за один день."""

    end_to_end_reliability: float
    expected_failures: float          # документов в день, ушедших на ручной разбор
    llm_cost_rub: float               # расходы на вызовы LLM за день
    manual_review_cost_rub: float     # расходы на ручной разбор за день

    @property
    def total_cost_rub(self) -> float:
        # TODO: llm_cost_rub + manual_review_cost_rub
        ...


def pipeline_reliability(step_reliabilities: Sequence[float]) -> float:
    # TODO: пустая последовательность или значение вне [0, 1] -> ValueError
    # TODO: сквозная надёжность цепочки = произведение надёжностей шагов
    #       (шаги считаем независимыми)
    ...


def expected_failures(reliability: float, volume: int) -> float:
    # TODO: reliability вне [0, 1] или volume < 0 -> ValueError
    # TODO: ожидаемое число сбоев = volume * (1 - reliability); результат не округлять
    ...


def required_step_reliability(
    target: float,
    steps: int,
    fixed_reliabilities: Sequence[float] = (),
) -> float:
    # TODO: target вне (0, 1], steps < 1 или значения fixed_reliabilities вне [0, 1] -> ValueError
    # TODO: надёжность, которой должен обладать каждый из `steps` одинаковых шагов,
    #       чтобы цепочка вместе с уже известными шагами fixed_reliabilities дала target:
    #       (target / произведение(fixed)) ** (1 / steps)
    # TODO: если одни только fixed-шаги уже не дотягивают до target
    #       (их произведение < target) — цель недостижима, ValueError
    # TODO: если fixed-шаги дают ровно 0 — тоже ValueError (деление на ноль не допускаем)
    ...


def step_reliability_with_retries(
    p: float,
    attempts: int,
    retry_p: float | None = None,
) -> float:
    # TODO: p и retry_p (если задан) вне [0, 1] или attempts < 1 -> ValueError
    # TODO: retry_p — вероятность успеха КАЖДОЙ повторной попытки после сбоя;
    #       None означает «ретраи так же надёжны, как первая попытка» (retry_p = p)
    # TODO: надёжность шага с учётом попыток: 1 - (1 - p) * (1 - retry_p) ** (attempts - 1)
    ...


def expected_attempts(
    p: float,
    attempts: int,
    retry_p: float | None = None,
) -> float:
    # TODO: те же проверки и то же значение по умолчанию для retry_p, что выше
    # TODO: ожидаемое число попыток (вызовов LLM) на один шаг:
    #       1 + (1 - p) * сумма_{j=0}^{attempts-2} (1 - retry_p) ** j
    #       (вторая попытка нужна с вероятностью 1 - p, третья — ещё и после неудачи второй и т.д.)
    # TODO: сумму считайте циклом или суммой геометрической прогрессии,
    #       но случай retry_p == 0 должен работать (сумма равна attempts - 1)
    ...


def analyze_pipeline(
    steps: Sequence[StepSpec],
    daily_volume: int,
    manual_review_cost_rub: float,
    max_attempts: int = 1,
    retry_p: float | None = None,
) -> PipelineReport:
    # TODO: пустой список шагов, daily_volume < 0, manual_review_cost_rub < 0 -> ValueError
    # TODO: эффективная надёжность шага = step_reliability_with_retries(step.reliability, max_attempts, retry_p)
    # TODO: end_to_end_reliability = pipeline_reliability(эффективные надёжности)
    # TODO: expected_failures = expected_failures(end_to_end_reliability, daily_volume)
    # TODO: стоимость LLM на один документ = сумма по шагам:
    #       P(шаг запускается) * step.attempt_cost_rub * expected_attempts(...)
    #       где P(шаг запускается) — произведение эффективных надёжностей ПРЕДЫДУЩИХ шагов
    #       (документ, упавший на шаге i, дальше по цепочке не идёт; у первого шага P = 1)
    # TODO: llm_cost_rub = стоимость на документ * daily_volume
    # TODO: manual_review_cost_rub в отчёте = expected_failures * manual_review_cost_rub (параметр — цена ОДНОГО разбора)
    ...
