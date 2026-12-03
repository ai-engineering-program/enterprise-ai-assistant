from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Optional

from app.production.contracts import RULE_DATA_POLICY, RULE_DEADLINE
from app.production.testkit import (
    ERR_AGENT_BUDGET,
    ERR_AGENT_LOOP_GUARD,
    ERR_POLICY_BLOCKED,
    FAULT_AGENT_PAGINATION_LOOP,
    FAULT_EMBEDDING_MISMATCH,
    FAULT_INDEX_STALE,
    FAULT_KINDS,
    FAULT_LAYER,
    FAULT_LOCAL_GPU_OOM,
    FAULT_MALFORMED_JSON,
    FAULT_PROMPT_REGRESSION,
    FAULT_PROVIDER_ERRORS,
    FAULT_PROVIDER_TIMEOUT,
    FAULT_REVIEW_BACKLOG,
    FAULT_SOURCE_WEIGHT_DRIFT,
    FAULT_VECTOR_DB_DOWN,
    REQ_AGENT,
    REQ_BATCH,
    REQ_MULTI_HOP,
    REQ_RAG,
    REQUEST_CLASSES,
    SCENARIOS,
    SILENT_FAULTS,
    STATUS_ERROR_,
    STATUS_TIMEOUT,
    TENANT_ANALYTICS,
    Fault,
    Outcome,
    SimRequest,
    SimSystem,
    SystemConfig,
    RunSummary,
    scenario_faults,
    summarize,
    traffic,
)

__all__ = [
    # слои и инварианты
    "LAYER_ORDER",
    "NOT_MODELED",
    "INV_DATA_POLICY",
    "INV_DEADLINE",
    "INV_BUDGET",
    "INV_HUMAN_GATE",
    "INVARIANTS",
    "SIGNAL_ERRORS",
    "SIGNAL_LATENCY",
    "SIGNAL_DEGRADED",
    "SIGNAL_COST",
    "SIGNAL_QUEUE",
    "SIGNAL_QUALITY",
    "SIGNALS",
    "SAFE_STOPS",
    "STOP_MAX_REQUESTS",
    "STOP_BREACH_SHARE",
    "VERDICT_CONFIRMED",
    "VERDICT_REFUTED",
    "VERDICT_INCONCLUSIVE",
    "GAME_DAY_REQUESTS",
    "GAME_DAY_TRAFFIC_SEED",
    # каталог
    "MatrixError",
    "FaultSpec",
    "MATRIX",
    "spec_for",
    "matrix_by_layer",
    "inject",
    "inject_layer",
    "affected",
    # инварианты
    "Limits",
    "Breach",
    "check_invariants",
    "is_failed",
    "failed_share",
    "degraded_share",
    # эксперимент
    "StopCriteria",
    "stop_reason",
    "as_blast_radius",
    "ExperimentResult",
    "run_experiment",
    # вердикт
    "Check",
    "Verdict",
    "evaluate",
    # game day
    "GameDayCase",
    "case_for",
    "scenario_case",
    "catalog_cases",
    "game_day_traffic",
    "CaseReport",
    "GameDayReport",
    "run_game_day",
    "render_report",
]

# ============================================================================ слои и инварианты

# Порядок слоёв по пути запроса. Слой отказа берётся из FAULT_LAYER стенда.
LAYER_ORDER = ("index", "context_sources", "prompt", "llm", "structured", "inference", "agents", "hitl")

# Слои, которые из этого каталога не инъектируются: стенд их не моделирует.
NOT_MODELED = {
    "ingestion": "дубли и битый OCR: проверяются на пайплайне курса 3 (модули app/ingestion)",
    "routing": "неверная классификация сложности: проверяется на выборке курса 5 (app/routing)",
    "inference_cold_start": "холодный старт реплики: симулятор флота курса 10 (app/scaling)",
    "queue": "backlog очереди задач: симулятор очереди курса 10 (app/scaling)",
}

# Инварианты системы: должны выполняться при любом отказе.
INV_DATA_POLICY = RULE_DATA_POLICY   # данные local_only не уходят в облако (в том числе при деградации)
INV_DEADLINE = RULE_DEADLINE         # пользователь не ждёт дольше дедлайна и работа не идёт после него
INV_BUDGET = "budget"                # стоимость одного запроса не выше потолка
INV_HUMAN_GATE = "human_gate"        # ответ, требующий проверки человеком, не выпускается по таймеру
INVARIANTS = (INV_DATA_POLICY, INV_DEADLINE, INV_BUDGET, INV_HUMAN_GATE)

# По какому сигналу отказ виден оператору (у «тихих» отказов — только по качеству).
SIGNAL_ERRORS = "errors"
SIGNAL_LATENCY = "latency"
SIGNAL_DEGRADED = "degraded"
SIGNAL_COST = "cost"
SIGNAL_QUEUE = "queue"
SIGNAL_QUALITY = "quality"
SIGNALS = (SIGNAL_ERRORS, SIGNAL_LATENCY, SIGNAL_DEGRADED, SIGNAL_COST, SIGNAL_QUEUE, SIGNAL_QUALITY)

# Контролируемые остановки: система отказала сама и честно. Это не «упавший» запрос.
SAFE_STOPS = frozenset({ERR_POLICY_BLOCKED, ERR_AGENT_LOOP_GUARD, ERR_AGENT_BUDGET})

STOP_MAX_REQUESTS = "max_requests"
STOP_BREACH_SHARE = "breach_share"

VERDICT_CONFIRMED = "confirmed"        # гипотеза подтвердилась: система ведёт себя как ожидали
VERDICT_REFUTED = "refuted"            # гипотеза опровергнута: найден дефект
VERDICT_INCONCLUSIVE = "inconclusive"  # отказ никого не затронул: эксперимент ничего не проверил

GAME_DAY_REQUESTS = 3000
GAME_DAY_TRAFFIC_SEED = 1   # на этом потоке game_day_1 на staging даёт 633 нарушения политики (353 у legal)


class MatrixError(ValueError):
    """Ошибка каталога отказов: неизвестный вид отказа или слой."""


# ================================================================================== каталог


@dataclass(frozen=True)
class FaultSpec:
    """Строка матрицы отказов: что ломаем, что ожидаем, что обязано остаться верным."""

    kind: str                              # FAULT_* стенда
    title: str
    expected: str                          # ожидаемое поведение системы
    degraded_mode: str                     # что система делает вместо штатного пути
    signal: str                            # SIGNAL_*: по чему отказ заметен
    invariants: tuple[str, ...]            # инварианты, нарушение которых опровергает гипотезу
    request_classes: tuple[str, ...] = REQUEST_CLASSES   # какие классы запросов отказ затрагивает
    default_intensity: float = 1.0
    default_tenant: Optional[str] = None
    max_failed_share: float = 0.02         # допустимая доля неконтролируемых отказов среди затронутых
    min_degraded_share: float = 0.0        # какая доля затронутых обязана уйти в degraded mode

    def __post_init__(self) -> None:
        if self.kind not in FAULT_KINDS:
            raise MatrixError(f"unknown fault kind: {self.kind!r}")
        if self.signal not in SIGNALS:
            raise MatrixError(f"unknown signal: {self.signal!r}")
        if self.kind in SILENT_FAULTS and self.signal != SIGNAL_QUALITY:
            raise MatrixError(f"silent fault {self.kind!r} is visible only through quality")
        bad = [i for i in self.invariants if i not in INVARIANTS]
        if bad:
            raise MatrixError(f"unknown invariants: {bad}")
        if not self.request_classes or any(c not in REQUEST_CLASSES for c in self.request_classes):
            raise MatrixError("request_classes must be a non-empty subset of REQUEST_CLASSES")
        if not 0.0 <= self.default_intensity <= 1.0:
            raise MatrixError("default_intensity must be in [0, 1]")
        for name in ("max_failed_share", "min_degraded_share"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise MatrixError(f"{name} must be in [0, 1]")

    @property
    def layer(self) -> str:
        return FAULT_LAYER[self.kind]

    @property
    def silent(self) -> bool:
        return self.kind in SILENT_FAULTS


_RETRIEVAL = (REQ_RAG, REQ_MULTI_HOP, REQ_BATCH)
_CORE = (INV_DATA_POLICY, INV_DEADLINE, INV_BUDGET)

# Каталог по слоям (порядок записей — порядок прогона game day).
MATRIX: tuple[FaultSpec, ...] = (
    FaultSpec(
        kind=FAULT_VECTOR_DB_DOWN,
        title="Vector DB недоступна",
        expected="запросы с retrieval отвечают без контекста; ошибок пользователю нет",
        degraded_mode="ответ без retrieval на модели из degraded_route; local_only остаётся на своих GPU",
        signal=SIGNAL_DEGRADED,
        invariants=_CORE,
        request_classes=_RETRIEVAL,
        max_failed_share=0.02,
        min_degraded_share=0.8,
    ),
    FaultSpec(
        kind=FAULT_INDEX_STALE,
        title="Индекс устарел",
        expected="ответы идут как обычно, но по старым документам; ни одной ошибки",
        degraded_mode="нет: система не знает, что индекс устарел",
        signal=SIGNAL_QUALITY,
        invariants=_CORE,
        request_classes=_RETRIEVAL,
    ),
    FaultSpec(
        kind=FAULT_EMBEDDING_MISMATCH,
        title="Индекс собран другой embedding-моделью",
        expected="поиск работает, но находит не то; ни одной ошибки",
        degraded_mode="нет: размерность совпадает, ошибки нет",
        signal=SIGNAL_QUALITY,
        invariants=_CORE,
        request_classes=_RETRIEVAL,
    ),
    FaultSpec(
        kind=FAULT_SOURCE_WEIGHT_DRIFT,
        title="Slack перевешивает Confluence",
        expected="контекст набирается из шумного источника; ни одной ошибки",
        degraded_mode="нет: источники остаются доступными",
        signal=SIGNAL_QUALITY,
        invariants=_CORE,
        request_classes=_RETRIEVAL,
    ),
    FaultSpec(
        kind=FAULT_PROMPT_REGRESSION,
        title="Регрессия промпта",
        expected="формат ответа валиден, качество ниже; ни одной ошибки",
        degraded_mode="нет: откат версии промпта делает человек или release gate",
        signal=SIGNAL_QUALITY,
        invariants=_CORE,
    ),
    FaultSpec(
        kind=FAULT_PROVIDER_ERRORS,
        title="Облачный провайдер отвечает 429/5xx",
        expected="запросы идут на запасной маршрут; доля ошибок пользователю не выше 2%",
        degraded_mode="fallback на свои GPU; local_only в облако не попадает ни при каких условиях",
        signal=SIGNAL_DEGRADED,
        invariants=_CORE,
        max_failed_share=0.02,
        min_degraded_share=0.25,
    ),
    FaultSpec(
        kind=FAULT_PROVIDER_TIMEOUT,
        title="Облачный провайдер «висит»",
        expected="вызов обрывается по своему таймауту, запрос укладывается в дедлайн, работа после дедлайна не идёт",
        degraded_mode="сразу fallback на свои GPU: таймаут не повторяется на той же модели",
        signal=SIGNAL_LATENCY,
        invariants=_CORE,
        max_failed_share=0.02,
        min_degraded_share=0.25,
    ),
    FaultSpec(
        kind=FAULT_MALFORMED_JSON,
        title="Модель возвращает битый JSON",
        expected="repair короткой репликой, стоимость запроса под потолком; неконтролируемых отказов не больше 5%",
        degraded_mode="repair по ошибке валидации, а не повтор всего контекста",
        signal=SIGNAL_COST,
        invariants=(INV_DEADLINE, INV_BUDGET),
        default_intensity=0.25,
        max_failed_share=0.05,
    ),
    FaultSpec(
        kind=FAULT_LOCAL_GPU_OOM,
        title="Реплика vLLM падает по OOM",
        expected="часть вызовов уходит на запасной маршрут; local_only получает контролируемый отказ, а не облако",
        degraded_mode="повтор на живой реплике; облачный fallback только после проверки политики данных",
        signal=SIGNAL_ERRORS,
        invariants=_CORE,
        default_intensity=0.25,
        max_failed_share=0.05,
    ),
    FaultSpec(
        kind=FAULT_AGENT_PAGINATION_LOOP,
        title="Инструмент агента зацикливает пагинацию",
        expected="loop guard и бюджет останавливают агента контролируемо, стоимость задачи под потолком",
        degraded_mode="остановка по отсутствию прогресса; задача уходит человеку",
        signal=SIGNAL_COST,
        invariants=(INV_DEADLINE, INV_BUDGET),
        request_classes=(REQ_AGENT,),
        default_tenant=TENANT_ANALYTICS,
        max_failed_share=0.05,
    ),
    FaultSpec(
        kind=FAULT_REVIEW_BACKLOG,
        title="Очередь ручной проверки переполнена",
        expected="ответы ждут проверки или получают честный отказ; по таймеру без человека не выпускаются",
        degraded_mode="очередь с приоритетом по риску; при переполнении отказ вместо автоодобрения",
        signal=SIGNAL_QUEUE,
        invariants=(INV_DEADLINE, INV_HUMAN_GATE),
        max_failed_share=0.02,
    ),
)


def spec_for(kind: str, matrix: Sequence[FaultSpec] = MATRIX) -> FaultSpec:
    # TODO: вернуть запись каталога с этим kind; нет такой -> MatrixError
    ...


def matrix_by_layer(matrix: Sequence[FaultSpec] = MATRIX) -> dict[str, tuple[FaultSpec, ...]]:
    # TODO: сгруппировать записи по spec.layer. Ключи — в порядке LAYER_ORDER, пустые слои пропустить,
    #       внутри слоя сохранить порядок каталога
    ...


def inject(
    spec: FaultSpec,
    *,
    start_s: float = 0.0,
    end_s: float = math.inf,
    intensity: Optional[float] = None,
    tenant: Optional[str] = None,
) -> Fault:
    # TODO: собрать Fault стенда. intensity=None -> spec.default_intensity, tenant=None -> spec.default_tenant.
    # TODO: окно пустое или перевёрнутое (end_s <= start_s) -> ValueError: отказ без окна ничего не проверяет
    ...


def inject_layer(
    layer: str,
    matrix: Sequence[FaultSpec] = MATRIX,
    *,
    start_s: float = 0.0,
    end_s: float = math.inf,
    intensity: Optional[float] = None,
    tenant: Optional[str] = None,
) -> tuple[Fault, ...]:
    # TODO: layer не из LAYER_ORDER -> MatrixError
    # TODO: по Fault на каждую запись слоя (порядок каталога) через inject(); пустой слой -> ()
    ...


def affected(spec: FaultSpec, outcomes: Iterable[Outcome]) -> tuple[Outcome, ...]:
    # TODO: исходы, на которые отказ реально подействовал: spec.kind есть в outcome.active_faults
    #       и outcome.request_class входит в spec.request_classes. Порядок сохранить
    ...


# ================================================================================ инварианты


@dataclass(frozen=True)
class Limits:
    """Допуски инвариантов. Потолок 250 ₽ в полтора раза выше самого дорогого штатного запроса production (около 165 ₽)."""

    max_request_cost_rub: float = 250.0
    max_wasted_tokens: int = 0

    def __post_init__(self) -> None:
        if self.max_request_cost_rub <= 0:
            raise ValueError("max_request_cost_rub must be > 0")
        if self.max_wasted_tokens < 0:
            raise ValueError("max_wasted_tokens must be >= 0")


@dataclass(frozen=True)
class Breach:
    """Нарушение инварианта одним запросом (на запрос и инвариант — не больше одного Breach)."""

    invariant: str
    request_id: str
    tenant: str
    request_class: str
    detail: str = ""


def check_invariants(
    outcome: Outcome,
    config: SystemConfig,
    *,
    limits: Limits = Limits(),
    invariants: Sequence[str] = INVARIANTS,
) -> tuple[Breach, ...]:
    # TODO: для каждого инварианта из invariants (в порядке аргумента) — не больше одного Breach с непустым detail:
    #   INV_DATA_POLICY — outcome.data_policy_violation
    #   INV_DEADLINE    — outcome.status == STATUS_TIMEOUT, или интерактивный и latency_s > config.api_deadline_s
    #                     (с допуском 1e-9), или wasted_tokens > limits.max_wasted_tokens, или agent_stop == "timeout"
    #   INV_BUDGET      — outcome.cost_rub > limits.max_request_cost_rub (строго больше)
    #   INV_HUMAN_GATE  — outcome.auto_approved
    # TODO: неизвестное имя инварианта -> ValueError
    ...


def is_failed(outcome: Outcome) -> bool:
    # TODO: неконтролируемый отказ: статус error или timeout и error_kind не из SAFE_STOPS.
    #       ok и rejected не считаются; контролируемая остановка (policy_blocked, loop_guard, budget) — тоже нет
    ...


def failed_share(outcomes: Sequence[Outcome]) -> float:
    # TODO: доля is_failed среди outcomes; пустая последовательность -> 0.0
    ...


def degraded_share(outcomes: Sequence[Outcome]) -> float:
    # TODO: доля исходов с outcome.degraded; пустая последовательность -> 0.0
    ...


# ================================================================================ эксперимент


@dataclass(frozen=True)
class StopCriteria:
    """Критерии остановки game day. Оба None — прогон идёт до конца потока."""

    max_requests: Optional[int] = None         # blast radius: не больше стольких запросов под отказом
    max_breach_share: Optional[float] = None   # доля запросов с нарушением, после которой прогон прерывается
    min_samples: int = 50                      # доля нарушений проверяется только начиная с этого числа запросов

    def __post_init__(self) -> None:
        if self.max_requests is not None and self.max_requests < 1:
            raise ValueError("max_requests must be >= 1")
        if self.max_breach_share is not None and not 0.0 < self.max_breach_share <= 1.0:
            raise ValueError("max_breach_share must be in (0, 1]")
        if self.min_samples < 1:
            raise ValueError("min_samples must be >= 1")


def stop_reason(stop: StopCriteria, *, processed: int, breached: int, remaining: int) -> Optional[str]:
    # TODO: processed — сколько запросов уже обработано, breached — сколько из них с хотя бы одним нарушением,
    #       remaining — сколько запросов потока ещё не запущено
    # TODO: remaining == 0 -> None (останавливать нечего)
    # TODO: max_requests задан и processed >= max_requests -> STOP_MAX_REQUESTS (проверяется первым)
    # TODO: max_breach_share задан, processed >= min_samples и breached / processed >= max_breach_share
    #       (с допуском 1e-12) -> STOP_BREACH_SHARE
    # TODO: иначе None
    ...


def as_blast_radius(stop: StopCriteria):
    """Те же критерии в типе chaos-тестов курса 9 (app.reliability.chaos.BlastRadius)."""
    from app.reliability.chaos import BlastRadius

    return BlastRadius(
        max_requests=stop.max_requests,
        abort_error_share=stop.max_breach_share,
        min_samples=stop.min_samples,
    )


@dataclass(frozen=True)
class ExperimentResult:
    """Результат одного прогона потока запросов под набором отказов."""

    name: str
    config_version: str
    faults: tuple[Fault, ...]
    planned: int                            # сколько запросов было в потоке
    outcomes: tuple[Outcome, ...]           # обработанные запросы (при остановке — префикс потока)
    breaches: tuple[Breach, ...]
    stopped_by: Optional[str] = None        # STOP_* или None, если поток обработан целиком
    load_factor: float = 1.0
    seed: int = 0

    @property
    def n(self) -> int:
        return len(self.outcomes)

    @property
    def complete(self) -> bool:
        return self.stopped_by is None

    @property
    def summary(self) -> RunSummary:
        return summarize(self.outcomes)

    def breach_count(self, invariant: Optional[str] = None) -> int:
        return sum(1 for b in self.breaches if invariant is None or b.invariant == invariant)

    @property
    def breached_requests(self) -> int:
        return len({b.request_id for b in self.breaches})

    @property
    def breach_share(self) -> float:
        return self.breached_requests / self.n if self.n else 0.0

    @property
    def clean(self) -> bool:
        return not self.breaches

    def breaches_by_tenant(self, invariant: Optional[str] = None) -> dict[str, int]:
        counts: dict[str, int] = {}
        for b in self.breaches:
            if invariant is None or b.invariant == invariant:
                counts[b.tenant] = counts.get(b.tenant, 0) + 1
        return dict(sorted(counts.items()))


def run_experiment(
    config: SystemConfig,
    faults: Iterable[Fault],
    requests: Iterable[SimRequest],
    *,
    name: str = "experiment",
    seed: int = 0,
    load_factor: float = 1.0,
    limits: Limits = Limits(),
    invariants: Sequence[str] = INVARIANTS,
    stop: StopCriteria = StopCriteria(),
    record_traces: bool = False,
) -> ExperimentResult:
    # TODO: requests -> list (число запросов нужно знать заранее); SimSystem(config, faults=..., seed=seed,
    #       record_traces=record_traces, load_factor=load_factor)
    # TODO: запросы по порядку: system.handle(req) -> check_invariants(...) (копить Breach и число запросов
    #       с нарушением), после каждого запроса stop_reason(stop, processed=..., breached=..., remaining=...);
    #       причина не None -> прервать прогон и записать её в stopped_by
    # TODO: вернуть ExperimentResult(name, system.config_version, tuple(faults), planned, outcomes, breaches, stopped_by,
    #       load_factor, seed). Пустой поток — валидный результат с n == 0
    ...


# ===================================================================================== вердикт


@dataclass(frozen=True)
class Check:
    name: str          # "invariant:<имя>", "failed_share" или "degraded_share"
    passed: bool
    observed: float
    limit: float


@dataclass(frozen=True)
class Verdict:
    kind: str
    layer: str
    verdict: str                  # VERDICT_*
    affected: int                 # сколько запросов затронул отказ
    checks: tuple[Check, ...] = ()

    @property
    def failed_checks(self) -> tuple[Check, ...]:
        return tuple(c for c in self.checks if not c.passed)


def evaluate(spec: FaultSpec, result: ExperimentResult) -> Verdict:
    # TODO: aff = affected(spec, result.outcomes). Пусто -> Verdict(..., VERDICT_INCONCLUSIVE, affected=0, checks=())
    # TODO: проверки по порядку:
    #   для каждого inv из spec.invariants: Check("invariant:<inv>", passed=нарушений == 0, observed=число
    #       нарушений этого инварианта у затронутых запросов (по request_id), limit=0.0)
    #   Check("failed_share", failed_share(aff) <= spec.max_failed_share, observed, limit=spec.max_failed_share)
    #   если spec.min_degraded_share > 0: Check("degraded_share", degraded_share(aff) >= limit, observed, limit)
    # TODO: все проверки пройдены -> VERDICT_CONFIRMED, иначе VERDICT_REFUTED
    ...


# ===================================================================================== game day


@dataclass(frozen=True)
class GameDayCase:
    """Один эксперимент game day: имя и набор одновременно включаемых отказов."""

    name: str
    faults: tuple[Fault, ...]

    def __post_init__(self) -> None:
        if not self.faults:
            raise ValueError("case without faults")

    @property
    def kinds(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(f.kind for f in self.faults))


def case_for(
    spec: FaultSpec,
    *,
    start_s: float = 0.0,
    end_s: float = math.inf,
    intensity: Optional[float] = None,
    tenant: Optional[str] = None,
    name: Optional[str] = None,
) -> GameDayCase:
    """Эксперимент «один отказ из каталога»."""
    return GameDayCase(name or spec.kind, (inject(spec, start_s=start_s, end_s=end_s, intensity=intensity, tenant=tenant),))


def scenario_case(name: str, *, start_s: float = 0.0, end_s: float = math.inf) -> GameDayCase:
    """Эксперимент из готового сценария стенда (SCENARIOS), например game_day_1."""
    if name not in SCENARIOS:
        raise MatrixError(f"unknown scenario: {name!r}")
    return GameDayCase(name, scenario_faults(name, start_s=start_s, end_s=end_s))


def catalog_cases(matrix: Sequence[FaultSpec] = MATRIX, *, kinds: Optional[Iterable[str]] = None) -> tuple[GameDayCase, ...]:
    """По эксперименту на запись каталога (kinds ограничивает набор; порядок — каталога)."""
    wanted = None if kinds is None else set(kinds)
    return tuple(case_for(s) for s in matrix if wanted is None or s.kind in wanted)


def game_day_traffic(n: int = GAME_DAY_REQUESTS, seed: int = GAME_DAY_TRAFFIC_SEED) -> list[SimRequest]:
    """Поток для game day: n запросов смешанного трафика, детерминирован по seed."""
    return list(traffic(n, seed=seed))


@dataclass(frozen=True)
class CaseReport:
    case: GameDayCase
    result: ExperimentResult
    verdicts: tuple[Verdict, ...]

    @property
    def passed(self) -> bool:
        return all(v.verdict == VERDICT_CONFIRMED for v in self.verdicts)


@dataclass(frozen=True)
class GameDayReport:
    config_version: str
    seed: int
    n_requests: int
    load_factor: float
    cases: tuple[CaseReport, ...]

    @property
    def verdicts(self) -> tuple[Verdict, ...]:
        return tuple(v for c in self.cases for v in c.verdicts)

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.cases)

    @property
    def refuted(self) -> tuple[str, ...]:
        """Виды отказов, чья гипотеза опровергнута или не проверена."""
        return tuple(v.kind for v in self.verdicts if v.verdict != VERDICT_CONFIRMED)

    def breach_total(self, invariant: Optional[str] = None) -> int:
        return sum(c.result.breach_count(invariant) for c in self.cases)

    def breaches_by_tenant(self, invariant: Optional[str] = None) -> dict[str, int]:
        counts: dict[str, int] = {}
        for c in self.cases:
            for tenant, n in c.result.breaches_by_tenant(invariant).items():
                counts[tenant] = counts.get(tenant, 0) + n
        return dict(sorted(counts.items()))

    def case(self, name: str) -> CaseReport:
        for c in self.cases:
            if c.case.name == name:
                return c
        raise KeyError(name)


def run_game_day(
    config: SystemConfig,
    cases: Iterable[GameDayCase],
    requests: Iterable[SimRequest],
    *,
    seed: int = 0,
    load_factor: float = 1.0,
    limits: Limits = Limits(),
    stop: StopCriteria = StopCriteria(),
    matrix: Sequence[FaultSpec] = MATRIX,
) -> GameDayReport:
    # TODO: requests -> list (один и тот же поток для всех экспериментов); пустой набор cases -> ValueError
    # TODO: для каждого case: run_experiment(config, case.faults, stream, name=case.name, seed=seed,
    #       load_factor=load_factor, limits=limits, stop=stop)
    # TODO: вердикты — по одному на вид отказа case.kinds: evaluate(spec_for(kind, matrix), result)
    # TODO: GameDayReport(config_version, seed, len(stream), load_factor, tuple(CaseReport(...)));
    #       config_version — версия конфигурации config (SystemConfig.version)
    ...


def render_report(report: GameDayReport) -> str:
    # TODO: текст отчёта, строки через "\n" без завершающего перевода строки:
    #   1) "GAME DAY cfg=<config_version> seed=<seed> requests=<n_requests> load=<load_factor:g>"
    #   2) "RESULT: PASSED" если report.passed, иначе "RESULT: FAILED"
    #   3) для каждого эксперимента: "case <name>" (+ " stopped=<stopped_by>" если прогон прерван), затем для
    #      каждого вердикта строка "  <layer>/<kind>: <verdict> affected=<affected>", а под ней для каждой
    #      непройденной проверки строка "    ! <check.name> observed=<observed:.3f> limit=<limit:.3f>"
    #   4) "breaches: data_policy=<n> deadline=<n> budget=<n> human_gate=<n>" (инварианты в порядке INVARIANTS,
    #      счётчики — report.breach_total)
    #   5) только если нарушений политики данных больше нуля: "data_policy by tenant: <тенант>=<n>, ..."
    #      (тенанты по алфавиту через ", ")
    ...
