from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Protocol, Sequence

from app.economics.token_ledger import TokenLedger
from app.structured.reliability_math import (
    StepSpec,
    expected_attempts,
    required_step_reliability,
    step_reliability_with_retries,
)


__all__ = [
    "RunLike",
    "RunRecord",
    "SelfCheck",
    "StepModel",
    "StepOutcome",
    "ChainEstimate",
    "AgentRunModel",
    "AgentEstimate",
    "RunsSummary",
    "step_outcome",
    "step_expected_cost_rub",
    "estimate_chain",
    "estimate_agent",
    "sample_runs",
    "run_from_ledger",
    "percentile_steps",
    "cost_per_success",
    "summarize_runs",
    "required_agent_step_reliability",
]


class RunLike(Protocol):
    """Минимальное описание одного прогона: подходит и RunRecord, и траектория из trajectory.py."""

    @property
    def steps(self) -> int: ...

    @property
    def cost_rub(self) -> float: ...

    @property
    def success(self) -> bool: ...


@dataclass(frozen=True)
class RunRecord:
    """Готовая реализация RunLike: итог одного прогона агента или цепочки."""

    steps: int
    cost_rub: float
    success: bool
    tokens: int = 0

    def __post_init__(self) -> None:
        # TODO: steps < 1, cost_rub < 0 или tokens < 0 -> ValueError
        ...


@dataclass(frozen=True)
class SelfCheck:
    """Самопроверка результата шага: отдельный вызов модели или детерминированный проверяющий код."""

    detect_rate: float            # P(проверка отклонила), если результат невалиден
    false_alarm_rate: float = 0.0  # P(проверка отклонила), если результат валиден
    cost_rub: float = 0.0         # стоимость одной проверки (платится после каждой попытки)

    def __post_init__(self) -> None:
        # TODO: detect_rate и false_alarm_rate вне [0, 1] или cost_rub < 0 -> ValueError
        ...


@dataclass(frozen=True)
class StepModel:
    """Один шаг цепочки или агентного цикла: надёжность попытки, цена попытки, повторы и самопроверка."""

    name: str
    reliability: float                        # P(валидный результат) у первой попытки
    attempt_cost_rub: float                   # стоимость одной попытки (без проверки)
    attempts: int = 1                         # максимум попыток на шаг (1 = без retry)
    retry_reliability: float | None = None    # P(успеха) повторной попытки; None -> как у первой
    check: SelfCheck | None = None            # самопроверка после каждой попытки

    def __post_init__(self) -> None:
        # TODO: reliability / retry_reliability (если задана) вне [0, 1], attempt_cost_rub < 0,
        #       attempts < 1 -> ValueError
        ...

    def to_spec(self) -> StepSpec:
        # TODO: StepSpec(name, reliability, attempt_cost_rub) из reliability_math.py курса 6
        ...


@dataclass(frozen=True)
class StepOutcome:
    """Исходы шага с учётом всех попыток. valid + undetected + exhausted == 1."""

    valid: float                 # принят и действительно валиден
    undetected: float            # принят, но невалиден (проверка пропустила брак)
    exhausted: float             # все попытки отклонены или провалены: прогон останавливается
    expected_attempts: float     # ожидаемое число попыток (вызовов генерации) на шаг

    @property
    def accepted(self) -> float:
        # TODO: valid + undetected: доля случаев, когда прогон идёт дальше
        ...


@dataclass(frozen=True)
class ChainEstimate:
    success_probability: float           # все шаги дали валидный результат
    expected_cost_rub: float             # средняя стоимость ЛЮБОГО прогона, включая упавшие
    expected_llm_calls: float            # ожидаемое число попыток генерации (проверки не считаем)
    outcomes: tuple[StepOutcome, ...]    # исходы по шагам в порядке цепочки

    @property
    def cost_per_success_rub(self) -> float:
        # TODO: expected_cost_rub / success_probability; при success_probability == 0 -> math.inf
        ...


@dataclass(frozen=True)
class AgentRunModel:
    """Агентный цикл: на каждой итерации один StepModel; число итераций случайно и ограничено."""

    step: StepModel
    finish_probability: float          # P(агент решил завершить именно на этой итерации), (0, 1]
    max_steps: int                     # жёсткий лимит итераций (урок 1.1); достигнут без финала -> провал
    context_growth_rub: float = 0.0    # прирост цены попытки на каждой следующей итерации (растёт история)

    def __post_init__(self) -> None:
        # TODO: finish_probability вне (0, 1], max_steps < 1, context_growth_rub < 0 -> ValueError
        ...


@dataclass(frozen=True)
class AgentEstimate:
    success_probability: float
    expected_steps: float
    expected_cost_rub: float
    limit_hit_probability: float       # доля прогонов, остановленных лимитом max_steps
    steps_pmf: tuple[float, ...]       # steps_pmf[n - 1] = P(прогон закончился ровно на шаге n), сумма = 1

    @property
    def cost_per_success_rub(self) -> float:
        # TODO: expected_cost_rub / success_probability; при нулевой успешности -> math.inf
        ...

    def percentile_steps(self, q: float = 95.0) -> int:
        # TODO: q вне (0, 100] -> ValueError
        # TODO: наименьшее n, для которого накопленная вероятность steps_pmf[:n] >= q / 100
        #       (допуск на ошибку float: сравнивайте с q / 100 - 1e-12)
        ...


@dataclass(frozen=True)
class RunsSummary:
    runs: int
    success_rate: float
    mean_steps: float
    p50_steps: int
    p95_steps: int
    mean_cost_rub: float            # средняя стоимость прогона (все прогоны)
    p95_cost_rub: float
    cost_per_success_rub: float     # вся потраченная сумма / число успешных прогонов
    cost_per_step_rub: float        # вся потраченная сумма / все шаги: «наивная» метрика

    @property
    def tail_ratio(self) -> float:
        # TODO: p95_steps / p50_steps — насколько хвост длиннее типичного прогона
        ...


def step_outcome(step: StepModel) -> StepOutcome:
    # TODO: step.check is None -> без самопроверки, берём формулы курса 6 (не переписывайте их):
    #       valid = step_reliability_with_retries(p, attempts, retry_p), undetected = 0,
    #       exhausted = 1 - valid, expected_attempts = expected_attempts(p, attempts, retry_p)
    # TODO: с самопроверкой считайте попытки по очереди. Для попытки k: p_k = reliability (k = 1)
    #       или retry_reliability (или reliability, если None) для k >= 2; d = detect_rate, f = false_alarm_rate.
    #       принят валидным a = p_k * (1 - f); принят невалидным b = (1 - p_k) * (1 - d); отклонён q = 1 - a - b.
    #       alive — вероятность, что попытка k вообще запускается (alive = 1 для k = 1, дальше alive *= q).
    #       valid += alive * a; undetected += alive * b; expected_attempts += alive;
    #       после последней попытки exhausted = alive * q
    ...


def step_expected_cost_rub(step: StepModel, extra_attempt_cost_rub: float = 0.0) -> float:
    # TODO: ожидаемое число попыток * (attempt_cost_rub + extra_attempt_cost_rub + стоимость проверки, если она есть)
    # TODO: extra_attempt_cost_rub < 0 -> ValueError
    ...


def estimate_chain(steps: Sequence[StepModel]) -> ChainEstimate:
    # TODO: пустой список -> ValueError
    # TODO: идём по шагам; reach — вероятность дойти до шага (reach = 1 у первого, дальше reach *= outcome.accepted)
    # TODO: success_probability = произведение outcome.valid по всем шагам
    # TODO: expected_cost_rub += reach * step_expected_cost_rub(step); expected_llm_calls += reach * outcome.expected_attempts
    # Контроль: без самопроверки результат совпадает с analyze_pipeline(..., daily_volume=1, manual_review_cost_rub=0)
    ...


def estimate_agent(model: AgentRunModel) -> AgentEstimate:
    # TODO: динамика по итерациям n = 1..max_steps. Состояния: clean — все шаги до этого валидны,
    #       dirty — был принятый невалидный шаг (прогон идёт дальше, но успехом не кончится). Старт: clean = 1, dirty = 0.
    # TODO: на итерации n: alive = clean + dirty; expected_steps += alive;
    #       expected_cost_rub += alive * step_expected_cost_rub(model.step, extra_attempt_cost_rub=(n - 1) * context_growth_rub)
    # TODO: исходы шага o = step_outcome(model.step) одинаковы на каждой итерации. Остановка на n:
    #       провал шага: alive * o.exhausted; финал: alive * o.accepted * finish_probability.
    #       При n < max_steps steps_pmf[n - 1] = alive * (o.exhausted + o.accepted * finish_probability);
    #       при n == max_steps прогон заканчивается в любом случае: steps_pmf[n - 1] = alive,
    #       а alive * o.accepted * (1 - finish_probability) — это limit_hit_probability
    # TODO: success_probability += clean * o.valid * finish_probability (на каждой итерации)
    # TODO: переход: clean' = clean * o.valid * (1 - finish_probability);
    #       dirty' = (dirty * o.accepted + clean * o.undetected) * (1 - finish_probability)
    ...


def sample_runs(model: AgentRunModel, count: int, seed: int = 0) -> list[RunRecord]:
    # TODO: count < 1 -> ValueError; rng = random.Random(seed); никакого глобального random
    # TODO: симуляция тех же правил, что в estimate_agent, но с жребием на каждом событии:
    #       итерация n, попытки шага по очереди (число попыток и самопроверка — как в step_outcome),
    #       цена каждой попытки = attempt_cost_rub + (n - 1) * context_growth_rub + стоимость проверки (если есть)
    #       шаг исчерпал попытки -> прогон закончен провалом; принят невалидный -> dirty;
    #       после принятого шага финал с вероятностью finish_probability (успех, если не dirty),
    #       на n == max_steps без финала — провал по лимиту
    # TODO: вернуть RunRecord(steps=n, cost_rub=сумма цен попыток, success=...)
    ...


def run_from_ledger(
    ledger: TokenLedger,
    *,
    steps: int,
    success: bool,
    request_id: str = "",
) -> RunRecord:
    # TODO: суммировать по ledger.entries: cost_rub и total_tokens; при непустом request_id — только записи
    #       с этим request_id (журнал может быть общим для нескольких прогонов)
    # TODO: рубли округлить до 6 знаков; вернуть RunRecord(steps, cost_rub, success, tokens)
    ...


def percentile_steps(runs: Sequence[RunLike], q: float = 95.0) -> int:
    # TODO: пустой список или q вне (0, 100] -> ValueError
    # TODO: метод nearest-rank: отсортировать steps, взять элемент с индексом ceil(q / 100 * n) - 1
    ...


def cost_per_success(runs: Sequence[RunLike]) -> float:
    # TODO: пустой список -> ValueError
    # TODO: сумма cost_rub ВСЕХ прогонов (включая неуспешные) / число успешных; нет успешных -> math.inf
    ...


def summarize_runs(runs: Sequence[RunLike]) -> RunsSummary:
    # TODO: пустой список -> ValueError
    # TODO: p50/p95 шагов — percentile_steps; p95_cost_rub — nearest-rank (тот же метод) по cost_rub
    # TODO: cost_per_success_rub — cost_per_success; cost_per_step_rub = сумма стоимостей / сумма шагов
    ...


def required_agent_step_reliability(target_success: float, steps: float) -> float:
    # TODO: steps < 1 -> ValueError
    # TODO: округлить steps вверх (math.ceil) и делегировать required_step_reliability из reliability_math.py
    #       (ValueError для target вне (0, 1] приходит оттуда)
    ...
