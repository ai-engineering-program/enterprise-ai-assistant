from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Optional, Protocol

from app.observability.tracing import Trace
from app.production.testkit import (
    ATTR_CONFIG_VERSION,
    ATTR_CONTEXT_TOKENS,
    ATTR_EMBEDDING_MODEL,
    ATTR_INDEX_VERSION,
    ATTR_LLM_PURPOSE,
    ATTR_PROMPT_VERSION,
    ATTR_RERANKER,
    ATTR_REQUEST_MODEL,
    ATTR_ROUTE,
    ATTR_ROUTING_COMPLEXITY,
    ATTR_ROUTING_DECISION,
    ATTR_SOURCES,
    ATTR_TOP_SOURCE,
    DATA_INTERNAL,
    FAULT_INDEX_STALE,
    REQ_RAG,
    RISK_HIGH,
    SLICE_REGULATORY,
    SOURCE_SLACK,
    TENANT_LEGAL,
    Fault,
    Outcome,
    SimRequest,
    SimSystem,
    SystemConfig,
    baseline,
)

__all__ = [
    "VERSION_KEYS",
    "TRACE_VERSION_ATTRS",
    "CODE_NO_TRACE",
    "CODE_NO_VERSIONS",
    "CODE_TRACE_MISMATCH",
    "CODE_REQUEST_MISMATCH",
    "CODE_BAD_ENVIRONMENT",
    "CODE_UNKNOWN_CONFIG",
    "CODE_STORE_MISMATCH",
    "CODE_NOT_REPRODUCED",
    "STEP_ROUTING",
    "STEP_RETRIEVAL",
    "STEP_CONTEXT",
    "STEP_MODEL",
    "STEP_ANSWER",
    "STEPS",
    "FIELD_PRESENT",
    "KIND_RUN",
    "KIND_CONFIG",
    "KIND_ENVIRONMENT",
    "INCIDENT_SEED",
    "STALE_INDEX_VERSION",
    "ReplayError",
    "Snapshot",
    "ConfigStore",
    "ReplayResult",
    "DeterminismReport",
    "FieldChange",
    "StepDiff",
    "RunDiff",
    "VersionChange",
    "Attribution",
    "Incident",
    "SystemLike",
    "SystemFactory",
    "default_factory",
    "make_faults",
    "snapshot_to_dict",
    "snapshot_from_dict",
    "outcome_fingerprint",
    "versions_from_trace",
    "record_snapshot",
    "replay",
    "check_determinism",
    "sample_correct_rate",
    "step_signatures",
    "diff_runs",
    "diff_snapshots",
    "attribute_changes",
    "incident_configs",
    "incident_request",
    "run_incident",
    "render_run_diff",
]

# Ключи версий в Outcome.versions и соответствующие атрибуты корневого span (стенд, урок 4.1).
VERSION_KEYS = ("config", "index", "embedding", "prompt", "model")
TRACE_VERSION_ATTRS = {
    "config": ATTR_CONFIG_VERSION,
    "index": ATTR_INDEX_VERSION,
    "embedding": ATTR_EMBEDDING_MODEL,
    "prompt": ATTR_PROMPT_VERSION,
    "model": ATTR_REQUEST_MODEL,
}

CODE_NO_TRACE = "no_trace"
CODE_NO_VERSIONS = "no_versions"
CODE_TRACE_MISMATCH = "trace_mismatch"
CODE_REQUEST_MISMATCH = "request_mismatch"
CODE_BAD_ENVIRONMENT = "bad_environment"
CODE_UNKNOWN_CONFIG = "unknown_config"
CODE_STORE_MISMATCH = "store_mismatch"
CODE_NOT_REPRODUCED = "not_reproduced"

STEP_ROUTING = "routing"
STEP_RETRIEVAL = "retrieval"
STEP_CONTEXT = "context"
STEP_MODEL = "model"
STEP_ANSWER = "answer"
STEPS = (STEP_ROUTING, STEP_RETRIEVAL, STEP_CONTEXT, STEP_MODEL, STEP_ANSWER)
FIELD_PRESENT = "present"

KIND_RUN = "run"
KIND_CONFIG = "config"
KIND_ENVIRONMENT = "environment"

INCIDENT_SEED = 7
STALE_INDEX_VERSION = "idx-2026-11-21"


class ReplayError(ValueError):
    """Ошибка записи снимка, replay или сравнения; code — одна из констант CODE_*."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code
        self.detail = detail


# ------------------------------------------------------------------ типы


class SystemLike(Protocol):
    """Всё, что умеет обработать запрос и вернуть Outcome с версиями и трейсом (SimSystem или адаптер конвейера)."""

    def handle(self, request: SimRequest, now_s: Optional[float] = None) -> Outcome: ...


SystemFactory = Callable[[SystemConfig, Sequence[Fault], int], SystemLike]


def default_factory(config: SystemConfig, faults: Sequence[Fault], seed: int) -> SystemLike:
    return SimSystem(config, faults=faults, seed=seed)


def make_faults(environment: Mapping[str, float]) -> tuple[Fault, ...]:
    """Состояние окружения {вид отказа: интенсивность} -> отказы стенда (интенсивность 0 пропускается)."""
    return tuple(Fault(kind, intensity=float(value)) for kind, value in sorted(environment.items()) if value > 0)


@dataclass(frozen=True)
class Snapshot:
    """Всё, что нужно, чтобы повторить обработку одного запроса: сам запрос, seed, момент, версии, окружение."""

    request: SimRequest
    seed: int
    now_s: float
    versions: dict
    environment: dict


class ConfigStore:
    """Реестр конфигураций: версия -> полная конфигурация (в production — артефакт в хранилище конфигов)."""

    def __init__(self, configs: Iterable[SystemConfig] = ()) -> None:
        self._configs: dict[str, SystemConfig] = {}
        for config in configs:
            self.register(config)

    def register(self, config: SystemConfig) -> str:
        self._configs[config.version] = config
        return config.version

    def resolve(self, version: str) -> SystemConfig:
        try:
            return self._configs[version]
        except KeyError:
            raise ReplayError(CODE_UNKNOWN_CONFIG, version) from None

    def __contains__(self, version: object) -> bool:
        return version in self._configs

    def versions(self) -> list[str]:
        return sorted(self._configs)


@dataclass(frozen=True)
class ReplayResult:
    snapshot: Snapshot
    outcome: Outcome
    mismatches: tuple

    @property
    def reproduced(self) -> bool:
        return not self.mismatches


@dataclass(frozen=True)
class DeterminismReport:
    runs: int
    fingerprints: tuple
    deterministic: bool
    reproduced: bool


@dataclass(frozen=True)
class FieldChange:
    field: str
    left: Any
    right: Any


@dataclass(frozen=True)
class StepDiff:
    step: str
    changes: tuple


@dataclass(frozen=True)
class RunDiff:
    request_id: str
    steps: tuple

    @property
    def first(self) -> Optional[StepDiff]:
        return self.steps[0] if self.steps else None

    @property
    def identical(self) -> bool:
        return not self.steps

    def step(self, name: str) -> Optional[StepDiff]:
        for item in self.steps:
            if item.step == name:
                return item
        return None


@dataclass(frozen=True)
class VersionChange:
    kind: str
    key: str
    left: Any
    right: Any


@dataclass(frozen=True)
class Attribution:
    change: VersionChange
    p_left: float
    p_with_change: float
    gain: float


@dataclass(frozen=True)
class Incident:
    request: SimRequest
    seed: int
    production: Outcome
    staging: Outcome
    production_environment: dict
    store: ConfigStore


# ------------------------------------------------------ готовые помощники


def snapshot_to_dict(snapshot: Snapshot) -> dict:
    return {
        "request": dataclasses.asdict(snapshot.request),
        "seed": snapshot.seed,
        "now_s": snapshot.now_s,
        "versions": dict(snapshot.versions),
        "environment": dict(snapshot.environment),
    }


def snapshot_from_dict(data: Mapping[str, Any]) -> Snapshot:
    return Snapshot(
        request=SimRequest(**data["request"]),
        seed=int(data["seed"]),
        now_s=float(data["now_s"]),
        versions={k: data["versions"].get(k) for k in VERSION_KEYS},
        environment={k: float(v) for k, v in sorted(data["environment"].items())},
    )


def _span_signature(trace: Optional[Trace]) -> list:
    if trace is None:
        return []
    return [(s.name, sorted((k, repr(v)) for k, v in s.attributes.items())) for s in trace.spans]


def outcome_fingerprint(outcome: Outcome) -> str:
    """Отпечаток результата: статус, ответ, версии, стоимость и содержательные атрибуты спанов (без времени)."""
    payload = {
        "status": outcome.status,
        "error": outcome.error_kind,
        "correct": outcome.correct,
        "p": outcome.p_correct,
        "confidence": outcome.confidence,
        "model": outcome.model,
        "top_source": outcome.top_source,
        "versions": outcome.versions,
        "cost": outcome.cost_rub,
        "spans": _span_signature(outcome.trace),
    }
    raw = json.dumps(payload, sort_keys=True, default=str, ensure_ascii=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------- 1. снимок


def versions_from_trace(trace: Optional[Trace]) -> dict:
    # TODO: trace is None или нет корня (trace.root) -> ReplayError(CODE_NO_TRACE)
    # TODO: версии — атрибуты корневого span по TRACE_VERSION_ATTRS; вернуть dict со всеми ключами VERSION_KEYS
    #       (порядок как в VERSION_KEYS, отсутствующая версия — None)
    # TODO: «model» может отсутствовать (запрос отклонён до вызова LLM); нет любой другой версии ->
    #       ReplayError(CODE_NO_VERSIONS, <ключи через запятую в порядке VERSION_KEYS>)
    ...


def record_snapshot(
    request: SimRequest,
    outcome: Outcome,
    *,
    seed: int,
    now_s: Optional[float] = None,
    intensities: Optional[Mapping[str, float]] = None,
) -> Snapshot:
    # TODO: outcome.request_id != request.request_id -> ReplayError(CODE_REQUEST_MISMATCH)
    # TODO: версии из трейса — versions_from_trace(outcome.trace) (нет трейса -> no_trace); версии Outcome —
    #       outcome.versions по ключам VERSION_KEYS; если какая-то пара не совпала ->
    #       ReplayError(CODE_TRACE_MISMATCH, <ключи через запятую>)
    # TODO: окружение — по одной записи {вид отказа: интенсивность} на каждый вид из outcome.active_faults
    #       (порядок по имени); интенсивность берётся из intensities, по умолчанию 1.0 (float).
    #       Вид из intensities, которого нет в outcome.active_faults, -> ReplayError(CODE_BAD_ENVIRONMENT, <виды>)
    # TODO: now_s по умолчанию — request.arrival_s (float). Вернуть Snapshot(request, seed, now_s, versions, environment)
    ...


# ----------------------------------------------------------- 2. replay


def replay(
    snapshot: Snapshot,
    store: ConfigStore,
    *,
    config: Optional[SystemConfig] = None,
    environment: Optional[Mapping[str, float]] = None,
    factory: Optional[SystemFactory] = None,
) -> ReplayResult:
    # TODO: config не передан -> store.resolve(snapshot.versions["config"]); затем сверить с версиями снимка:
    #       index_version, embedding_model_index, prompt_version конфигурации должны совпасть с
    #       versions["index"], ["embedding"], ["prompt"], иначе ReplayError(CODE_STORE_MISMATCH, <ключи>).
    #       Переданный config проверке не подлежит (это проверка гипотезы «что если»)
    # TODO: окружение — environment, если передано (в том числе пустое), иначе snapshot.environment;
    #       отказы — make_faults(...). Система — (factory or default_factory)(config, faults, snapshot.seed)
    # TODO: outcome = system.handle(snapshot.request, snapshot.now_s)
    # TODO: mismatches — ключи VERSION_KEYS, у которых outcome.versions.get(key) != snapshot.versions.get(key)
    #       (в порядке VERSION_KEYS). Вернуть ReplayResult(snapshot, outcome, mismatches)
    ...


def check_determinism(
    snapshot: Snapshot,
    store: ConfigStore,
    *,
    runs: int = 3,
    factory: Optional[SystemFactory] = None,
) -> DeterminismReport:
    # TODO: runs < 2 -> ValueError
    # TODO: runs раз выполнить replay(snapshot, store, factory=factory) (каждый раз — новая система из фабрики)
    # TODO: fingerprints — outcome_fingerprint результата каждого прогона; deterministic — все отпечатки одинаковы;
    #       reproduced — все прогоны воспроизвели версии снимка
    ...


def sample_correct_rate(
    snapshot: Snapshot,
    store: ConfigStore,
    *,
    seeds: Iterable[int] = range(200),
    config: Optional[SystemConfig] = None,
    environment: Optional[Mapping[str, float]] = None,
    factory: Optional[SystemFactory] = None,
) -> float:
    """Доля правильных ответов при разных seed (имитация «шума модели») на одних и тех же версиях."""
    seeds = list(seeds)
    hits = 0
    for s in seeds:
        result = replay(dataclasses.replace(snapshot, seed=s), store, config=config, environment=environment,
                        factory=factory)
        hits += 1 if result.outcome.correct else 0
    return hits / len(seeds)


# ---------------------------------------------------------- 3. сравнение


def _attr(trace: Trace, span_name: str, key: str) -> Any:
    spans = trace.find(span_name)
    return spans[0].attributes.get(key) if spans else None


def step_signatures(outcome: Outcome) -> dict:
    # TODO: у outcome нет трейса или корня -> ReplayError(CODE_NO_TRACE)
    # TODO: вернуть dict со всеми ключами STEPS (порядок STEPS); шаг, которого в трейсе нет, — None
    # TODO: routing — span "routing": decision (ATTR_ROUTING_DECISION), complexity (ATTR_ROUTING_COMPLEXITY),
    #       route (ATTR_ROUTE)
    # TODO: retrieval — span "retrieval": index_version, embedding (ATTR_INDEX_VERSION, ATTR_EMBEDDING_MODEL),
    #       sources — кортеж из ATTR_SOURCES (строка «a,b,c»; нет атрибута -> ()), top_source (ATTR_TOP_SOURCE),
    #       reranker — ATTR_RERANKER у span "rerank" (нет span — None)
    # TODO: context — span "context": tokens (ATTR_CONTEXT_TOKENS)
    # TODO: model — только если есть span с атрибутом ATTR_LLM_PURPOSE: model и route из outcome,
    #       prompt — outcome.versions["prompt"], calls — кортеж "<purpose>:<модель>" по этим span в порядке трейса
    #       (модель — ATTR_REQUEST_MODEL span)
    # TODO: answer — всегда: status, error_kind, correct, p_correct, confidence, needs_review из outcome
    #       (порядок полей как в этом списке)
    ...


def diff_runs(left: Outcome, right: Outcome) -> RunDiff:
    # TODO: разные request_id -> ReplayError(CODE_REQUEST_MISMATCH)
    # TODO: по шагам STEPS в порядке конвейера сравнить step_signatures(left) и step_signatures(right):
    #       оба None — шаг пропустить; None только с одной стороны — StepDiff из одного
    #       FieldChange(FIELD_PRESENT, left_есть, right_есть)
    # TODO: иначе поля: сначала поля левой подписи в её порядке, затем поля, которых слева нет; в changes только
    #       отличающиеся — FieldChange(field, значение слева, значение справа); шаг без отличий не включать
    # TODO: вернуть RunDiff(left.request_id, tuple(steps)) — первое расхождение это steps[0]
    ...


def diff_snapshots(left: Snapshot, right: Snapshot, store: ConfigStore) -> list:
    # TODO: left.request != right.request -> ReplayError(CODE_REQUEST_MISMATCH)
    # TODO: порядок результата: запуск, конфигурация, окружение. Запуск: KIND_RUN "seed", затем "now_s" — если отличаются
    # TODO: конфигурация: store.resolve(версия_слева).diff(store.resolve(версия_справа)) -> по одной
    #       VersionChange(KIND_CONFIG, поле, слева, справа) в порядке словаря diff
    # TODO: окружение: по видам отказов из объединения двух окружений в порядке имён; отсутствующий вид считать
    #       интенсивностью 0.0; отличающиеся -> VersionChange(KIND_ENVIRONMENT, вид, слева, справа)
    ...


def attribute_changes(
    bad: Snapshot,
    good: Snapshot,
    store: ConfigStore,
    *,
    factory: Optional[SystemFactory] = None,
) -> list:
    # TODO: базовый прогон — replay(bad, store, factory=factory); он не воспроизвёл версии снимка ->
    #       ReplayError(CODE_NOT_REPRODUCED, <несовпавшие ключи через запятую>); p_left — его p_correct
    # TODO: для каждого отличия из diff_snapshots(bad, good, store), кроме KIND_RUN, выполнить replay плохого снимка
    #       с ОДНИМ применённым отличием хорошего: конфигурация — config=<конфигурация bad>.with_(поле=правое значение);
    #       окружение — environment = окружение bad с интенсивностью из right (right == 0 -> вид убрать)
    # TODO: Attribution(change, p_left, p_with_change, gain=round(p_with_change - p_left, 6));
    #       порядок: по убыванию gain, затем по (kind, key)
    ...


# ------------------------------------------------------------- инцидент


def incident_configs() -> tuple:
    """(production, staging): в production индекс неделей старше, а вес Slack остался из эксперимента."""
    staging = baseline()
    weights = {**dict(staging.source_weights), SOURCE_SLACK: 1.0}
    production = staging.with_(name="production-incident", index_version=STALE_INDEX_VERSION, source_weights=weights)
    return production, staging


def incident_request() -> SimRequest:
    """Вопрос юриста о сроке хранения документов (срез regulatory, тенант legal)."""
    return SimRequest(
        request_id="pilot-0003", tenant=TENANT_LEGAL, user_id="legal-u00199", request_class=REQ_RAG,
        topic=SLICE_REGULATORY, data_class=DATA_INTERNAL, risk=RISK_HIGH, prompt_tokens=117,
    )


def run_incident(*, seed: int = INCIDENT_SEED, factory: Optional[SystemFactory] = None) -> Incident:
    production, staging = incident_configs()
    request = incident_request()
    environment = {FAULT_INDEX_STALE: 1.0}
    build = factory or default_factory
    out_prod = build(production, make_faults(environment), seed).handle(request)
    out_stg = build(staging, (), seed).handle(request)
    return Incident(request, seed, out_prod, out_stg, environment, ConfigStore([production, staging]))


def render_run_diff(diff: RunDiff) -> str:
    if diff.identical:
        return f"{diff.request_id}: прогоны совпадают на всех шагах"
    lines = [f"{diff.request_id}: первое расхождение на шаге «{diff.first.step}»"]
    for item in diff.steps:
        lines.append(f"  [{item.step}]")
        for ch in item.changes:
            lines.append(f"    {ch.field}: {ch.left!r} -> {ch.right!r}")
    return "\n".join(lines)
