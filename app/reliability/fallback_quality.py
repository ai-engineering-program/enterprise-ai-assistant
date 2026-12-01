from __future__ import annotations

import logging
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Protocol

from app.reliability.degradation import KIND_TEMPLATE, LEVEL_PRIMARY, LadderRequest, StepFilter

__all__ = [
    "OVERALL_DIM",
    "OVERALL_VALUE",
    "UNKNOWN_SLICE",
    "DIM_INTENT",
    "DIM_RISK",
    "DIM_COMPLEXITY",
    "DEFAULT_Z",
    "DEFAULT_THRESHOLD",
    "DEFAULT_MIN_CASES",
    "DEFAULT_RISK",
    "EPSILON",
    "VERDICT_ALLOWED",
    "VERDICT_DENIED",
    "VERDICT_UNPROVEN",
    "SKIP_QUALITY",
    "SKIP_UNPROVEN",
    "SKIP_UNEVALUATED",
    "ACTION_FALLBACK",
    "ACTION_REFUSE",
    "ACTION_ESCALATE",
    "ResultLike",
    "RunLike",
    "CaseLike",
    "StepLike",
    "SliceMapper",
    "wilson_interval",
    "StepQuality",
    "StepReport",
    "rate_step",
    "QualityPolicy",
    "Cell",
    "judge",
    "AdmissibilityMatrix",
    "build_matrix",
    "make_slice_mapper",
    "make_quality_filter",
    "no_fallback_action",
    "FallbackPlan",
    "plan_fallback",
    "CoverageGroup",
    "CoverageReport",
    "coverage_report",
]

logger = logging.getLogger(__name__)

# Строка «весь набор» и значение «срез не определён» — те же, что в app/evaluation (курс 8).
OVERALL_DIM = "all"
OVERALL_VALUE = "*"
UNKNOWN_SLICE = "unknown"

# Измерения среза, которые знает сопоставление запроса срезам (ключи EvalCase.slices курса 8).
DIM_INTENT = "intent"
DIM_RISK = "risk"
DIM_COMPLEXITY = "complexity"

DEFAULT_Z = 1.96            # 95%-й интервал
DEFAULT_THRESHOLD = 0.8     # минимальное качество ступени на срезе
DEFAULT_MIN_CASES = 30      # меньше кейсов — качество среза не доказано
DEFAULT_RISK = "medium"

# Допуск при сравнении с порогом: 0.90 - 0.85 в float даёт 0.05000000000000004.
EPSILON = 1e-9

# Вердикт для ячейки матрицы «ступень × срез».
VERDICT_ALLOWED = "allowed"      # качество доказано и не ниже порога
VERDICT_DENIED = "denied"        # качество измерено и ниже порога
VERDICT_UNPROVEN = "unproven"    # данных мало или нет: «не доказано» считаем недопустимым

# Коды пропуска ступени (возвращает фильтр лестницы из урока 4.1).
SKIP_QUALITY = "quality_below_threshold"
SKIP_UNPROVEN = "quality_unproven"
SKIP_UNEVALUATED = "step_not_evaluated"

# Что делать, когда допустимой ступени для запроса не осталось.
ACTION_FALLBACK = "fallback"     # есть хотя бы одна допустимая ступень
ACTION_REFUSE = "refuse"         # честный отказ с пояснением (шаблонная ступень лестницы)
ACTION_ESCALATE = "escalate"     # передать человеку (app/hitl/escalation.py курса 8)

SliceKey = tuple[str, str]  # (dimension, value)


# --------------------------------------------------------------------------------------------------
# Структурные типы (готово, не менять)
# --------------------------------------------------------------------------------------------------
# Они совпадают по структуре с EvalRun / CaseResult / EvalCase курса 8 и со Step лестницы из урока 4.1,
# но не требуют их реализации: модуль работает с любыми объектами нужной формы.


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


class StepLike(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def kind(self) -> str: ...

    @property
    def level(self) -> int: ...


# Сопоставление запроса срезам: LadderRequest -> {"intent": ..., "risk": ..., "complexity": ...}.
SliceMapper = Callable[[LadderRequest], Mapping[str, str]]


# --------------------------------------------------------------------------------------------------
# Упражнение 1: качество ступени по срезам и матрица допустимости — ВАШЕ ЗАДАНИЕ
# --------------------------------------------------------------------------------------------------


def wilson_interval(successes: int, n: int, z: float = DEFAULT_Z) -> tuple[float, float]:
    # TODO: n < 0, successes < 0 или successes > n -> ValueError; z <= 0 -> ValueError
    # TODO: n == 0 -> (0.0, 1.0): про пустой срез ничего не известно
    # TODO: p = successes / n; denom = 1 + z^2 / n; center = (p + z^2 / (2n)) / denom;
    #       half = z * sqrt(p(1-p)/n + z^2 / (4 n^2)) / denom; вернуть (center - half, center + half),
    #       обрезав границы до [0, 1]
    ...


@dataclass(frozen=True)
class StepQuality:
    """Качество одной ступени на одном срезе: n кейсов, passed из них пройдено, ci — интервал Уилсона."""

    step: str
    dimension: str
    value: str
    n: int
    passed: int
    ci: tuple[float, float]

    @property
    def key(self) -> SliceKey:
        # Готово.
        return (self.dimension, self.value)

    @property
    def rate(self) -> float:
        # TODO: passed / n; для n == 0 -> 0.0
        ...


@dataclass(frozen=True)
class StepReport:
    """Качество ступени по всем срезам одного eval-прогона."""

    step: str
    overall: StepQuality
    slices: tuple[StepQuality, ...] = ()
    missing_case_ids: tuple[str, ...] = ()

    def get(self, dimension: str, value: str) -> StepQuality | None:
        # Готово: пара ("all", "*") -> overall; нет такого среза -> None.
        if (dimension, value) == (OVERALL_DIM, OVERALL_VALUE):
            return self.overall
        for item in self.slices:
            if item.key == (dimension, value):
                return item
        return None


def rate_step(
    step: str,
    run: RunLike,
    cases: Iterable[CaseLike],
    dimensions: Sequence[str] | None = None,
    *,
    z: float = DEFAULT_Z,
) -> StepReport:
    # TODO: step пуст после strip или z <= 0 -> ValueError
    # TODO: повторяющийся case_id в cases -> ValueError; результат прогона с case_id, которого нет в cases -> ValueError;
    #       два результата с одним case_id -> ValueError. Успех кейса — bool(result.passed)
    # TODO: dimensions=None -> все ключи case.slices по всем кейсам; иначе заданные
    #       (пустой список или пустое имя измерения -> ValueError)
    # TODO: кейсы без результата не считаются в n; их case_id (в порядке cases) идут в missing_case_ids
    # TODO: значение среза кейса — case.slices.get(dimension, UNKNOWN_SLICE); срез попадает в отчёт, если в cases есть
    #       хоть один его кейс (даже без результатов -> n == 0, ci == (0.0, 1.0));
    #       порядок slices: по возрастанию dimension, внутри — по возрастанию value
    # TODO: overall = StepQuality(step, OVERALL_DIM, OVERALL_VALUE, ...) по всем кейсам с результатом;
    #       ci = wilson_interval(passed, n, z) для overall и для каждого среза
    ...


@dataclass(frozen=True)
class QualityPolicy:
    """Когда ступень допустима на срезе: порог качества, минимум кейсов и какие срезы эскалируются к человеку."""

    threshold: float = DEFAULT_THRESHOLD                                # общий порог качества
    thresholds: Mapping[SliceKey, float] = MappingProxyType({})         # строже или мягче для отдельных срезов
    min_cases: int = DEFAULT_MIN_CASES                                  # меньше кейсов -> «не доказано»
    use_lower_bound: bool = True                                        # сравнивать с порогом нижнюю границу Уилсона, а не долю
    escalate_slices: frozenset[SliceKey] = frozenset({(DIM_RISK, "high")})  # без fallback эти срезы идут к человеку

    def __post_init__(self) -> None:
        # TODO: threshold не в (0, 1] -> ValueError; min_cases не int (bool не годится) или < 1 -> ValueError
        # TODO: ключи thresholds — пары (dimension, value) из двух непустых строк, значения в (0, 1] -> иначе ValueError;
        #       то же для элементов escalate_slices (только ключи)
        # TODO: thresholds сохранить копией в MappingProxyType, escalate_slices — frozenset
        #       (frozen-датакласс: object.__setattr__)
        ...

    def threshold_for(self, dimension: str, value: str) -> float:
        # TODO: порог среза из thresholds, а если его там нет — общий threshold
        ...


@dataclass(frozen=True)
class Cell:
    """Ячейка матрицы: что мы знаем о ступени на срезе и к какому вердикту пришли."""

    step: str
    dimension: str
    value: str
    verdict: str            # VERDICT_*
    n: int
    passed: int
    rate: float
    ci_low: float
    ci_high: float
    threshold: float
    bound: float            # то, что сравнивали с порогом: ci_low или rate

    @property
    def key(self) -> SliceKey:
        # Готово.
        return (self.dimension, self.value)


def judge(step: str, quality: StepQuality, policy: QualityPolicy) -> Cell:
    # TODO: threshold = policy.threshold_for(...); bound = нижняя граница ci, если policy.use_lower_bound, иначе rate
    # TODO: вердикт: n < policy.min_cases -> VERDICT_UNPROVEN (даже при идеальной доле);
    #       иначе bound >= threshold - EPSILON -> VERDICT_ALLOWED; иначе VERDICT_DENIED
    # TODO: вернуть Cell со всеми полями (rate, ci_low, ci_high — из quality; bound — то, что сравнивали)
    ...


class AdmissibilityMatrix:
    """Матрица «ступень × срез»: вердикт для каждой ячейки, по которой есть данные."""

    def __init__(self, cells: Iterable[Cell], policy: QualityPolicy, steps: Sequence[str]) -> None:
        # Готово.
        self._policy = policy
        self._steps = tuple(dict.fromkeys(steps))
        self._cells: dict[tuple[str, str, str], Cell] = {}
        for cell in cells:
            self._cells[(cell.step, cell.dimension, cell.value)] = cell
        if not self._steps:
            raise ValueError("нет ступеней")
        unknown = {c.step for c in self._cells.values()} - set(self._steps)
        if unknown:
            raise ValueError(f"ячейки неизвестных ступеней: {sorted(unknown)}")
        self._dimensions = tuple(sorted({c.dimension for c in self._cells.values()}))
        if not self._dimensions:
            raise ValueError("нет срезов")

    @property
    def policy(self) -> QualityPolicy:
        return self._policy

    @property
    def steps(self) -> tuple[str, ...]:
        return self._steps

    @property
    def dimensions(self) -> tuple[str, ...]:
        return self._dimensions

    def cell(self, step: str, dimension: str, value: str) -> Cell | None:
        # Готово.
        return self._cells.get((step, dimension, value))

    def cells(self, step: str | None = None) -> list[Cell]:
        # Готово: порядок — по ступеням матрицы, затем по (dimension, value).
        order = {name: i for i, name in enumerate(self._steps)}
        items = [c for c in self._cells.values() if step is None or c.step == step]
        return sorted(items, key=lambda c: (order[c.step], c.dimension, c.value))

    # --- упражнение 2 ---

    def verdict(self, step: str, dimension: str, value: str) -> str:
        # TODO: вердикт ячейки; ячейки нет (нет данных по этой паре) -> VERDICT_UNPROVEN
        ...

    def check(self, step: str, slices: Mapping[str, str]) -> str | None:
        # TODO: ступени нет в self.steps -> SKIP_UNEVALUATED
        # TODO: для КАЖДОГО измерения матрицы (self.dimensions) взять значение среза запроса
        #       (slices.get(dimension) или UNKNOWN_SLICE, если ключа нет или значение пустое) и его вердикт
        # TODO: хоть один VERDICT_DENIED -> SKIP_QUALITY (приоритетнее остального, в каком бы порядке ни шли измерения);
        #       иначе хоть один VERDICT_UNPROVEN -> SKIP_UNPROVEN; иначе None (ступень допустима)
        ...

    def allowed_steps(self, slices: Mapping[str, str], candidates: Sequence[str] | None = None) -> tuple[str, ...]:
        # TODO: ступени, для которых check(...) is None; candidates=None -> все ступени матрицы в её порядке,
        #       иначе — переданные, в их порядке и без повторов
        ...


def build_matrix(reports: Mapping[str, StepReport], policy: QualityPolicy | None = None) -> AdmissibilityMatrix:
    # TODO: policy=None -> QualityPolicy(); пустой reports или пустое имя ступени -> ValueError
    # TODO: для каждой ступени и КАЖДОГО её среза (report.slices; строку overall в матрицу не кладём) — judge(...)
    # TODO: вернуть AdmissibilityMatrix(ячейки, policy, ступени в порядке reports)
    ...


# --------------------------------------------------------------------------------------------------
# Упражнение 2: запрос -> срезы, фильтр для лестницы, отчёт о покрытии — ВАШЕ ЗАДАНИЕ
# --------------------------------------------------------------------------------------------------


def make_slice_mapper(
    intent_of: Callable[[str], str | None] | None = None,
    *,
    risk_by_intent: Mapping[str, str] | None = None,
    default_risk: str = DEFAULT_RISK,
    extra: Callable[[LadderRequest], Mapping[str, str]] | None = None,
) -> SliceMapper:
    # TODO: default_risk пуст после strip или в risk_by_intent есть пустое имя/значение -> ValueError (при создании)
    # TODO: вернуть функцию mapper(request) -> dict с тремя ключами:
    #       DIM_INTENT — intent_of(request.prompt) (после strip; не строка, пустая строка, None, исключение ->
    #       UNKNOWN_SLICE, исключение логируется как warning); intent_of=None -> UNKNOWN_SLICE;
    #       DIM_RISK — risk_by_intent.get(intent, default_risk);
    #       DIM_COMPLEXITY — request.request_class (пусто -> UNKNOWN_SLICE)
    # TODO: extra(request) — дополнительные срезы (тенант, язык): добавляются, только если ключа ещё нет в словаре
    #       (ядро intent/risk/complexity не затирается) и ключ/значение — непустые строки; сбой extra не фатален
    # TODO: каждый вызов возвращает НОВЫЙ словарь
    ...


def make_quality_filter(
    matrix: AdmissibilityMatrix,
    slice_of: SliceMapper,
    *,
    exempt_levels: Iterable[int] = (LEVEL_PRIMARY,),
    exempt_kinds: Iterable[str] = (KIND_TEMPLATE,),
) -> StepFilter:
    # TODO: вернуть фильтр f(step, request) -> str | None для DegradationLadder.add_filter (урок 4.1)
    # TODO: step.level in exempt_levels или step.kind in exempt_kinds -> None (основную модель и честный шаблон
    #       матрица не ограничивает)
    # TODO: иначе slices = slice_of(request); исключение mapper'а -> logger.exception и пустые срезы
    #       (всё «не доказано» -> ступень пропускается); результат — matrix.check(step.name, slices)
    ...


def no_fallback_action(slices: Mapping[str, str], policy: QualityPolicy) -> str:
    # TODO: ACTION_ESCALATE, если для какой-то пары (dimension, value) из policy.escalate_slices
    #       slices.get(dimension) == value; иначе ACTION_REFUSE
    ...


@dataclass(frozen=True)
class FallbackPlan:
    slices: Mapping[str, str]
    allowed: tuple[str, ...]
    denied: Mapping[str, str]       # ступень -> код пропуска (SKIP_*)
    action: str                     # ACTION_*

    @property
    def escalation_risk(self) -> float:
        # Готово. Значение для EscalationSignals(risk=...) из app/hitl/escalation.py: 1.0 пробивает risk_threshold политики.
        return 1.0 if self.action == ACTION_ESCALATE else 0.0


def plan_fallback(matrix: AdmissibilityMatrix, slices: Mapping[str, str], candidates: Sequence[str]) -> FallbackPlan:
    # TODO: candidates без повторов, порядок сохранить; для каждого — matrix.check(name, slices):
    #       None -> allowed, иначе denied[name] = код
    # TODO: action = ACTION_FALLBACK, если allowed не пуст, иначе no_fallback_action(slices, matrix.policy)
    # TODO: slices и denied в плане — копии (MappingProxyType), чтобы внешняя мутация не влияла
    ...


@dataclass(frozen=True)
class CoverageGroup:
    profile: tuple[tuple[str, str], ...]    # ((dimension, value), ...) по измерениям матрицы
    count: int
    share: float
    allowed: tuple[str, ...]
    action: str


@dataclass(frozen=True)
class CoverageReport:
    total: int
    groups: tuple[CoverageGroup, ...]
    by_step: Mapping[str, float]            # доля трафика, на которой ступень допустима

    @property
    def covered_share(self) -> float:
        # Готово.
        return sum(g.share for g in self.groups if g.allowed)

    @property
    def uncovered_share(self) -> float:
        # Готово.
        return sum(g.share for g in self.groups if not g.allowed)

    def share_of(self, action: str) -> float:
        # Готово.
        return sum(g.share for g in self.groups if g.action == action)

    def uncovered(self) -> list[CoverageGroup]:
        # Готово.
        return [g for g in self.groups if not g.allowed]


def coverage_report(
    matrix: AdmissibilityMatrix, traffic: Iterable[Mapping[str, str]], candidates: Sequence[str]
) -> CoverageReport:
    # Что будет с трафиком, если основная модель недоступна: candidates — резервные ступени, которые ещё живы.
    # TODO: traffic -> list (может быть генератором); пустой -> ValueError
    # TODO: профиль запроса = tuple((dimension, slices.get(dimension) или UNKNOWN_SLICE) для dimension в matrix.dimensions);
    #       запросы с одинаковым профилем — одна группа
    # TODO: для профиля — plan_fallback(matrix, dict(профиль), candidates); CoverageGroup(профиль, count, count / total,
    #       plan.allowed, plan.action)
    # TODO: группы по убыванию count, при равенстве — по profile
    # TODO: by_step[имя] = доля трафика, на которой ступень допустима (для КАЖДОГО кандидата, даже при нуле)
    # TODO: CoverageReport(total, tuple(группы), MappingProxyType(by_step))
    ...
