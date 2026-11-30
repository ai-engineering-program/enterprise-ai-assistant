from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Mapping, Protocol, Sequence

__all__ = [
    "OVERALL_DIM",
    "OVERALL_VALUE",
    "UNKNOWN_SLICE",
    "DECISION_RELEASE",
    "DECISION_RESTRICT",
    "DECISION_BLOCK",
    "DECISIONS",
    "KIND_OVERALL_DROP",
    "KIND_SLICE_DROP",
    "KIND_INSUFFICIENT_DATA",
    "DEFAULT_MIN_CASES",
    "EPSILON",
    "ResultLike",
    "RunLike",
    "CaseLike",
    "wilson_interval",
    "difference_interval",
    "SliceComparison",
    "RunComparison",
    "compare_eval_runs",
    "CriticalSlice",
    "GatePolicy",
    "Violation",
    "GateReport",
    "evaluate_gate",
    "needs_fallback",
]

# Строка «весь набор» в сравнении: dimension="all", value="*".
OVERALL_DIM = "all"
OVERALL_VALUE = "*"
UNKNOWN_SLICE = "unknown"

# Решения гейта.
DECISION_RELEASE = "release"                # выпускать
DECISION_RESTRICT = "release_with_routing"  # выпускать, но критичные срезы направлять в другую модель
DECISION_BLOCK = "block"                    # не выпускать

DECISIONS = (DECISION_RELEASE, DECISION_RESTRICT, DECISION_BLOCK)

# Виды нарушений.
KIND_OVERALL_DROP = "overall_drop"              # деградация по всему набору выше порога
KIND_SLICE_DROP = "slice_drop"                  # деградация критичного среза выше порога
KIND_INSUFFICIENT_DATA = "insufficient_data"    # в срезе слишком мало кейсов, чтобы ему доверять

DEFAULT_MIN_CASES = 30

# Допуск при сравнении с порогом: 0.90 - 0.85 в float даёт 0.05000000000000004, а это не «больше 0.05».
EPSILON = 1e-9

SliceKey = tuple[str, str]  # (dimension, value)


# Эти Protocol совпадают по структуре с EvalRun / CaseResult / EvalCase из app/evaluation/cases.py
# (курс 8), но не требуют их реализации: модуль работает с любыми объектами нужной формы.
class ResultLike(Protocol):
    @property
    def case_id(self) -> str: ...

    @property
    def passed(self) -> bool: ...


class RunLike(Protocol):
    @property
    def results(self) -> Sequence[ResultLike]: ...


class CaseLike(Protocol):
    @property
    def case_id(self) -> str: ...

    @property
    def slices(self) -> Mapping[str, str]: ...


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    # TODO: n < 0, successes < 0 или successes > n -> ValueError; z <= 0 -> ValueError
    # TODO: n == 0 -> (0.0, 1.0): про пустой срез ничего не известно
    # TODO: p = successes / n; denom = 1 + z^2 / n; center = (p + z^2 / (2n)) / denom;
    #       half = z * sqrt(p(1-p)/n + z^2 / (4 n^2)) / denom; вернуть (center - half, center + half),
    #       обрезав границы до [0, 1]
    ...


def difference_interval(
    base_successes: int, cand_successes: int, n: int, z: float = 1.96
) -> tuple[float, float]:
    # Доверительный интервал для падения pass rate d = p_base - p_cand (метод Ньюкома: гибрид интервалов Уилсона).
    # TODO: n < 0, любое из чисел < 0 или больше n -> ValueError; z <= 0 -> ValueError
    # TODO: n == 0 -> (-1.0, 1.0)
    # TODO: p1 = base_successes / n, p2 = cand_successes / n; (l1, u1) и (l2, u2) = wilson_interval для каждого
    # TODO: d = p1 - p2;
    #       low  = d - sqrt((p1 - l1)^2 + (u2 - p2)^2);
    #       high = d + sqrt((u1 - p1)^2 + (p2 - l2)^2);
    #       вернуть (low, high), обрезав границы до [-1, 1]
    ...


@dataclass(frozen=True)
class SliceComparison:
    """Сравнение базовой и кандидатной моделей на одном срезе; n — число кейсов, общих для обоих прогонов."""

    dimension: str
    value: str
    n: int
    base_passed: int
    cand_passed: int
    base_ci: tuple[float, float]    # интервал Уилсона для pass rate базы
    cand_ci: tuple[float, float]    # интервал Уилсона для pass rate кандидата
    drop_ci: tuple[float, float]    # интервал для падения base_rate - cand_rate
    min_cases: int = DEFAULT_MIN_CASES

    @property
    def key(self) -> SliceKey:
        return (self.dimension, self.value)

    @property
    def base_rate(self) -> float:
        # TODO: base_passed / n; для n == 0 -> 0.0
        ...

    @property
    def cand_rate(self) -> float:
        # TODO: cand_passed / n; для n == 0 -> 0.0
        ...

    @property
    def drop(self) -> float:
        # TODO: base_rate - cand_rate (положительное число — кандидат хуже; улучшение даёт отрицательное)
        ...

    @property
    def reliable(self) -> bool:
        # TODO: n >= min_cases
        ...


@dataclass(frozen=True)
class RunComparison:
    overall: SliceComparison
    slices: tuple[SliceComparison, ...]
    missing_case_ids: tuple[str, ...] = ()

    def get(self, dimension: str, value: str) -> SliceComparison | None:
        # TODO: сравнение среза (dimension, value); пара (OVERALL_DIM, OVERALL_VALUE) -> self.overall;
        #       нет такого среза -> None
        ...


def compare_eval_runs(
    base: RunLike,
    candidate: RunLike,
    cases: Iterable[CaseLike],
    dimensions: Sequence[str] | None = None,
    *,
    min_cases: int = DEFAULT_MIN_CASES,
    z: float = 1.96,
) -> RunComparison:
    # TODO: min_cases < 1 или z <= 0 -> ValueError
    # TODO: повторяющийся case_id в cases -> ValueError;
    #       результат прогона (base или candidate) с case_id, которого нет в cases -> ValueError;
    #       успех кейса — bool(result.passed)
    # TODO: dimensions=None -> все ключи case.slices по всем кейсам; иначе заданные (пустое имя -> ValueError)
    # TODO: сравниваются только «общие» кейсы — те, у которых есть результат И в base, И в candidate.
    #       Остальные case_id (в порядке cases) попадают в missing_case_ids
    # TODO: overall = SliceComparison(OVERALL_DIM, OVERALL_VALUE, ...) по всем общим кейсам
    # TODO: значение среза кейса — case.slices.get(dimension, UNKNOWN_SLICE); срез попадает в отчёт, если в cases
    #       есть хоть один его кейс (даже если общих результатов нет -> n == 0);
    #       порядок slices: по возрастанию dimension, внутри — по возрастанию value
    # TODO: для каждого среза: n, base_passed, cand_passed, base_ci/cand_ci = wilson_interval(.., n, z),
    #       drop_ci = difference_interval(base_passed, cand_passed, n, z), min_cases
    ...


@dataclass(frozen=True)
class CriticalSlice:
    """Срез, деградацию которого мы не готовы терпеть: числа, даты, длинные документы, формат ответа."""

    dimension: str
    value: str
    max_drop: float | None = None   # None -> GatePolicy.max_critical_drop

    def __post_init__(self) -> None:
        # TODO: dimension и value не пустые -> иначе ValueError
        # TODO: max_drop, если задан, должен быть в [0, 1] -> иначе ValueError
        ...


@dataclass(frozen=True)
class GatePolicy:
    max_overall_drop: float = 0.03      # допустимое падение pass rate по всему набору
    max_critical_drop: float = 0.05     # допустимое падение на критичном срезе по умолчанию
    critical: tuple[CriticalSlice, ...] = ()
    use_upper_bound: bool = False       # True: сравнивать с порогом верхнюю границу drop_ci, а не точечную оценку
    fallback_available: bool = True     # есть ли модель, куда можно направить проблемные срезы
    max_routed_share: float = 0.3       # какую долю трафика не жалко отправить в дорогую модель

    def __post_init__(self) -> None:
        # TODO: max_overall_drop, max_critical_drop, max_routed_share в [0, 1] -> иначе ValueError
        # TODO: критичные срезы не повторяются (по паре dimension/value) -> иначе ValueError
        # TODO: critical привести к tuple (object.__setattr__)
        ...

    def limit_for(self, item: CriticalSlice) -> float:
        # TODO: item.max_drop, а если он None — max_critical_drop
        ...


@dataclass(frozen=True)
class Violation:
    dimension: str
    value: str
    kind: str           # KIND_*
    measured: float     # измеренное падение; для KIND_INSUFFICIENT_DATA — число кейсов n
    limit: float        # порог; для KIND_INSUFFICIENT_DATA — min_cases
    confident: bool     # нижняя граница drop_ci выше порога: падение не объяснить шумом

    @property
    def key(self) -> SliceKey:
        return (self.dimension, self.value)


@dataclass(frozen=True)
class GateReport:
    decision: str                       # DECISION_*
    comparison: RunComparison
    violations: tuple[Violation, ...]   # сначала нарушение по всему набору, затем критичные срезы в порядке policy.critical
    routing: tuple[SliceKey, ...]       # срезы, которые нужно направлять в другую модель
    routed_share: float | None          # доля трафика в routing (None, если traffic не передан)


def evaluate_gate(
    comparison: RunComparison,
    policy: GatePolicy,
    *,
    traffic: Mapping[SliceKey, float] | None = None,
) -> GateReport:
    # TODO: набор в целом (comparison.overall):
    #       - не reliable -> Violation(OVERALL_DIM, OVERALL_VALUE, KIND_INSUFFICIENT_DATA, measured=n, limit=min_cases, confident=False)
    #       - иначе measured = drop (или drop_ci[1], если policy.use_upper_bound);
    #         measured > max_overall_drop + EPSILON -> Violation(..., KIND_OVERALL_DROP, measured, max_overall_drop,
    #         confident = drop_ci[0] > max_overall_drop + EPSILON)
    # TODO: критичные срезы — по порядку policy.critical, порог policy.limit_for(crit):
    #       - среза нет в comparison или он не reliable -> KIND_INSUFFICIENT_DATA (measured = n или 0, limit = min_cases
    #         или DEFAULT_MIN_CASES, confident=False): «не доказано, что срез в порядке» — считаем проблемным
    #       - иначе measured как выше; measured > limit + EPSILON -> KIND_SLICE_DROP (confident — по тому же правилу)
    #       Некритичные срезы решение не меняют
    # TODO: routing — ключи всех нарушений по критичным срезам (в порядке нарушений);
    #       routed_share = None, если traffic is None, иначе min(1.0, сумма traffic.get(ключ, 0.0) по routing)
    # TODO: решение:
    #       нет нарушений -> DECISION_RELEASE;
    #       есть нарушение по всему набору -> DECISION_BLOCK (модель хуже в целом, маршрутизацией не лечится);
    #       иначе, если нет fallback (policy.fallback_available=False) -> DECISION_BLOCK;
    #       иначе, если routed_share не None и > max_routed_share -> DECISION_BLOCK (дорогая модель съест экономию);
    #       иначе DECISION_RESTRICT
    # Порог сравнивайте с допуском EPSILON: «ровно на пороге» — не нарушение.
    ...


def needs_fallback(report: GateReport, request_slices: Mapping[str, str]) -> bool:
    # TODO: DECISION_RELEASE -> False; DECISION_BLOCK -> True (кандидата нельзя пускать вообще, всё идёт в fallback);
    #       DECISION_RESTRICT -> True, если для какой-то пары (dimension, value) из report.routing
    #       request_slices.get(dimension) == value
    ...
