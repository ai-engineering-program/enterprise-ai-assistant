from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Iterable, Mapping, Sequence

from app.routing.registry import ModelSpec
from app.structured.validation import FieldError

__all__ = [
    "ErrorKey",
    "RepairAction",
    "SIGNAL_REPEATED",
    "SIGNAL_OSCILLATION",
    "SIGNAL_GROWTH",
    "SIGNAL_NO_PROGRESS",
    "REASON_PROGRESS",
    "REASON_STUCK",
    "REASON_MAX_ITERATIONS",
    "REASON_BUDGET",
    "REASON_NO_ESCALATION",
    "IterationSnapshot",
    "Oscillation",
    "GuardConfig",
    "GuardDecision",
    "EscalationChain",
    "RepairGuard",
    "error_keys",
    "current_run",
    "detect_repeated_errors",
    "detect_oscillation",
    "detect_error_growth",
    "detect_no_progress",
    "total_cost",
    "cost_multiplier",
    "expected_cost_per_fix",
    "worth_continuing",
    "escalation_chain_from_registry",
    "build_dead_letter",
]

# Ключ ошибки: (путь к полю, тип ошибки). Текст сообщения в ключ не входит: он меняется от итерации к итерации.
ErrorKey = tuple[str, str]


class RepairAction(str, Enum):
    CONTINUE = "continue"            # сделать ещё одну итерацию на той же модели
    ESCALATE = "escalate"            # следующая итерация — на более сильной модели
    DEAD_LETTER = "dead_letter"      # остановиться, положить запрос в очередь «мёртвых» писем
    HUMAN_REVIEW = "human_review"    # остановиться, передать документ человеку


SIGNAL_REPEATED = "repeated_errors"   # одна и та же ошибка переживает несколько итераций подряд
SIGNAL_OSCILLATION = "oscillation"    # вернулись к состоянию, которое уже видели (A -> B -> A)
SIGNAL_GROWTH = "error_growth"        # ошибок становится больше с каждой итерацией
SIGNAL_NO_PROGRESS = "no_progress"    # последние итерации не улучшили лучший результат

REASON_PROGRESS = "progress"                  # сходимость есть, можно продолжать
REASON_STUCK = "stuck"                        # цикл не сходится, нужна другая модель
REASON_MAX_ITERATIONS = "max_iterations"      # исчерпан лимит итераций
REASON_BUDGET = "budget_exhausted"            # следующая итерация не влезает в бюджет запроса
REASON_NO_ESCALATION = "escalation_exhausted" # цикл застрял, а сильнее модели нет (или лимит эскалаций)


@dataclass(frozen=True)
class IterationSnapshot:
    """Снимок одной итерации repair loop — всё, что нужно guard'у. Историю из уроков 4.1/4.2 к нему приводит pipeline."""

    iteration: int                                    # 1 — первая генерация, 2 — первое исправление, ...
    errors: frozenset[ErrorKey]                       # ошибки ПОСЛЕ этой итерации; пусто — ответ валиден
    cost_rub: float                                   # во сколько рублей обошлась эта итерация
    model: str                                        # имя модели из реестра
    values: tuple[tuple[str, str], ...] = ()          # необязательно: (путь, repr значения) спорных полей

    def __post_init__(self) -> None:
        if self.iteration < 1:
            raise ValueError("iteration начинается с 1")
        if self.cost_rub < 0:
            raise ValueError("cost_rub не может быть отрицательной")

    @property
    def error_count(self) -> int:
        return len(self.errors)

    @property
    def state_key(self) -> tuple[frozenset[ErrorKey], tuple[tuple[str, str], ...]]:
        """«Состояние» итерации для поиска осцилляций: ошибки и (если переданы) значения полей."""
        return (self.errors, self.values)

    @classmethod
    def from_errors(
        cls,
        iteration: int,
        errors: Iterable[FieldError | ErrorKey],
        *,
        cost_rub: float,
        model: str,
        values: Mapping[str, Any] | None = None,
    ) -> "IterationSnapshot":
        packed = tuple(sorted((path, repr(value)) for path, value in (values or {}).items()))
        return cls(iteration, error_keys(errors), cost_rub, model, packed)


@dataclass(frozen=True)
class Oscillation:
    period: int          # через сколько итераций вернулось состояние (A -> B -> A: 2)
    first_seen: int      # номер итерации (IterationSnapshot.iteration), на которой состояние видели впервые
    repeated_at: int     # номер итерации, на которой оно вернулось


@dataclass(frozen=True)
class GuardConfig:
    budget_rub: float                 # потолок суммарной стоимости ВСЕХ итераций одного запроса
    max_iterations: int = 4           # потолок числа итераций (включая первую генерацию)
    repeat_window: int = 3            # ошибка «повторяется», если жила в стольких последних снимках подряд
    growth_window: int = 2            # рост ошибок: столько подряд шагов «стало больше»
    no_progress_patience: int = 2     # столько последних итераций без нового минимума числа ошибок
    max_escalations: int = 2          # сколько раз за запрос можно сменить модель

    def __post_init__(self) -> None:
        if self.budget_rub <= 0:
            raise ValueError("budget_rub должен быть положительным")
        for name in ("max_iterations", "repeat_window", "growth_window", "no_progress_patience"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} должен быть >= 1")
        if self.max_escalations < 0:
            raise ValueError("max_escalations не может быть отрицательным")


@dataclass(frozen=True)
class GuardDecision:
    action: RepairAction
    reason: str                              # код причины (REASON_*) — по нему строят метрики и алерты
    message: str                             # человекочитаемое пояснение для лога
    signals: tuple[str, ...] = ()            # сработавшие детекторы (SIGNAL_*)
    iterations: int = 0                      # сколько итераций уже сделано
    spent_rub: float = 0.0
    budget_rub: float = 0.0
    model: str = ""                          # модель последней итерации
    next_model: str | None = None            # заполнено только при ESCALATE

    @property
    def is_terminal(self) -> bool:
        return self.action in (RepairAction.DEAD_LETTER, RepairAction.HUMAN_REVIEW)

    def to_log(self) -> dict[str, Any]:
        return {
            "action": self.action.value,
            "reason": self.reason,
            "message": self.message,
            "signals": list(self.signals),
            "iterations": self.iterations,
            "spent_rub": round(self.spent_rub, 4),
            "budget_rub": self.budget_rub,
            "model": self.model,
            "next_model": self.next_model,
        }


@dataclass(frozen=True)
class EscalationChain:
    """Упорядоченная цепочка моделей от дешёвой к сильной."""

    models: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.models:
            raise ValueError("цепочка эскалации не может быть пустой")
        if len(set(self.models)) != len(self.models):
            raise ValueError("модели в цепочке эскалации не должны повторяться")

    def next_after(self, model: str) -> str | None:
        # TODO: следующая за model модель цепочки; у последней — None;
        #       модели нет в цепочке -> ValueError (молча угадывать ступень нельзя)
        ...


# ---------------------------------------------------------------------------
# Снимки и ключи ошибок
# ---------------------------------------------------------------------------


def error_keys(errors: Iterable[FieldError | ErrorKey]) -> frozenset[ErrorKey]:
    # TODO: FieldError -> (path, error_type); если error_type пустой — взять failure_type;
    #       готовую пару (path, type) оставить как есть; дубликаты схлопываются множеством
    ...


def current_run(history: Sequence[IterationSnapshot]) -> list[IterationSnapshot]:
    """Хвост истории, прошедший на модели последней итерации: после эскалации сигналы считаются заново."""
    run: list[IterationSnapshot] = []
    for snap in reversed(history):
        if run and snap.model != run[-1].model:
            break
        run.append(snap)
    run.reverse()
    return run


# ---------------------------------------------------------------------------
# Детекторы сходимости (чистые функции от истории)
# ---------------------------------------------------------------------------


def detect_repeated_errors(history: Sequence[IterationSnapshot], *, window: int = 3) -> frozenset[ErrorKey]:
    # TODO: ключи ошибок, присутствующие в КАЖДОМ из последних `window` снимков;
    #       снимков меньше window -> пустое множество
    ...


def detect_oscillation(history: Sequence[IterationSnapshot]) -> Oscillation | None:
    # TODO: последнее состояние (state_key) уже встречалось раньше, а между ними было ДРУГОЕ состояние
    #       (A -> B -> A). Подряд идущие одинаковые снимки (A -> A -> A) — это застой, не осцилляция.
    #       Пустой набор ошибок осцилляцией не считать. Вернуть самое близкое совпадение:
    #       period = на сколько итераций назад, first_seen/repeated_at — значения .iteration снимков
    ...


def detect_error_growth(history: Sequence[IterationSnapshot], *, window: int = 2) -> bool:
    # TODO: True, если число ошибок СТРОГО росло на каждом из последних `window` шагов
    #       (нужно window + 1 снимков; меньше — False)
    ...


def detect_no_progress(history: Sequence[IterationSnapshot], *, patience: int = 2) -> bool:
    # TODO: True, если ни один из последних `patience` снимков не стал лучше лучшего (минимального)
    #       числа ошибок среди более ранних. Нужны хотя бы patience + 1 снимков; меньше — False
    ...


# ---------------------------------------------------------------------------
# Деньги
# ---------------------------------------------------------------------------


def total_cost(history: Sequence[IterationSnapshot]) -> float:
    # TODO: сумма cost_rub всех итераций
    ...


def cost_multiplier(history: Sequence[IterationSnapshot]) -> float:
    # TODO: во сколько раз запрос обошёлся дороже одной (первой) итерации: total / cost первой;
    #       пустая история или нулевая стоимость первой итерации -> ValueError
    ...


def expected_cost_per_fix(iteration_cost_rub: float, fix_probability: float) -> float:
    # TODO: во сколько рублей обходится ОДИН исправленный документ, если итерация стоит iteration_cost_rub
    #       и исправляет долю fix_probability: cost / probability. probability вне (0, 1] -> ValueError
    ...


def worth_continuing(iteration_cost_rub: float, fix_probability: float, alternative_cost_rub: float) -> bool:
    # TODO: ещё одна итерация оправдана, пока исправление этим способом дешевле альтернативы
    #       (эскалация или ручная обработка): expected_cost_per_fix < alternative_cost_rub.
    #       fix_probability == 0 -> False (а не исключение)
    ...


# ---------------------------------------------------------------------------
# Цепочка эскалации из реестра моделей
# ---------------------------------------------------------------------------


def escalation_chain_from_registry(
    models: Iterable[ModelSpec],
    start: str,
    *,
    personal_data: bool = False,
) -> EscalationChain:
    # TODO: цепочка = start + по одной модели на каждый БОЛЕЕ высокий capability, чем у предыдущей ступени.
    #       На уровне берём самую дешёвую по output_per_mtok (при равенстве — по имени).
    #       personal_data=True: кандидаты только с personal_data_allowed (152-ФЗ: нельзя эскалировать
    #       документ с персональными данными на модель, куда их отправлять запрещено); сама start в цепочку
    #       входит всегда. start нет среди models -> ValueError
    ...


# ---------------------------------------------------------------------------
# Guard
# ---------------------------------------------------------------------------


class RepairGuard:
    """Решает после каждой неудачной итерации: продолжать, эскалировать или остановить цикл."""

    def __init__(
        self,
        config: GuardConfig,
        chain: EscalationChain,
        *,
        cost_estimator: Callable[[str, Sequence[IterationSnapshot]], float] | None = None,
    ) -> None:
        self.config = config
        self.chain = chain
        # Оценка стоимости следующей итерации на модели model. По умолчанию — стоимость последней итерации
        # (оптимистично: промпт исправления растёт, а сильная модель дороже — передайте свой estimator).
        self._estimate = cost_estimator or (lambda model, history: history[-1].cost_rub)

    def analyze(self, history: Sequence[IterationSnapshot]) -> tuple[str, ...]:
        # TODO: прогнать детекторы по current_run(history) с порогами из self.config и вернуть имена
        #       сработавших сигналов (SIGNAL_*) в порядке: repeated, oscillation, growth, no_progress
        ...

    def escalations_used(self, history: Sequence[IterationSnapshot]) -> int:
        # TODO: сколько раз в истории сменилась модель между соседними снимками
        ...

    def decide(self, history: Sequence[IterationSnapshot], *, critical: bool = False) -> GuardDecision:
        # TODO: решение после последней итерации. Порядок проверок важен:
        #   0. истории нет или последний снимок без ошибок -> ValueError (guard зовут только после провала)
        #   1. итераций уже >= max_iterations -> терминальное решение, REASON_MAX_ITERATIONS
        #   2. потрачено >= budget_rub -> терминальное, REASON_BUDGET
        #   3. сигналов нет: если потрачено + оценка следующей итерации на этой же модели > budget_rub ->
        #      терминальное (REASON_BUDGET), иначе CONTINUE (REASON_PROGRESS)
        #   4. сигналы есть, эскалации остались (escalations_used < max_escalations и в цепочке есть
        #      следующая модель): если потрачено + оценка на следующей модели > budget_rub -> терминальное
        #      (REASON_BUDGET), иначе ESCALATE с next_model (REASON_STUCK)
        #   5. иначе терминальное, REASON_NO_ESCALATION
        # Терминальное решение: HUMAN_REVIEW, если critical, иначе DEAD_LETTER.
        # В каждом решении заполните signals, iterations, spent_rub, budget_rub, model и message.
        ...

    def _terminal(self, critical: bool) -> RepairAction:
        return RepairAction.HUMAN_REVIEW if critical else RepairAction.DEAD_LETTER


def build_dead_letter(request_id: str, history: Sequence[IterationSnapshot], decision: GuardDecision) -> dict[str, Any]:
    """Запись для dead-letter очереди / карточки ручной проверки: достаточно, чтобы разобраться без повторного запуска."""
    last = history[-1] if history else None
    return {
        "request_id": request_id,
        "action": decision.action.value,
        "reason": decision.reason,
        "signals": list(decision.signals),
        "iterations": len(history),
        "spent_rub": round(total_cost(history), 4) if history else 0.0,
        "models": [snap.model for snap in history],
        "final_errors": sorted(last.errors) if last else [],
        "error_counts": [snap.error_count for snap in history],
    }
