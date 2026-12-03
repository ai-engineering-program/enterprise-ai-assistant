from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Optional

from app.observability.tracing import Trace
from app.observability.usage import ATTR_TENANT
from app.scaling.capacity_review import VERDICT_CONDITIONAL, VERDICT_GO, VERDICT_NO_GO

__all__ = [
    "VERDICT_GO",
    "VERDICT_CONDITIONAL",
    "VERDICT_NO_GO",
    "STATUS_PASS",
    "STATUS_FAIL",
    "STATUS_MISSING",
    "STATUS_WAIVED",
    "SEV_BLOCKER",
    "SEV_CONDITION",
    "CHECKS",
    "CheckSpec",
    "Finding",
    "Waiver",
    "ReadinessPolicy",
    "ArtifactEvidence",
    "GameDayEvidence",
    "FleetLossEvidence",
    "SilentEvidence",
    "StormEvidence",
    "GovernanceEvidence",
    "EconomicsEvidence",
    "ReleaseEvidence",
    "TraceCoverage",
    "EvidenceBundle",
    "ReadinessReport",
    "make_finding",
    "missing_finding",
    "scan_artifacts",
    "trace_coverage",
    "check_artifacts",
    "check_resilience",
    "check_operations",
    "apply_waivers",
    "decide",
    "review",
    "render_review",
    "game_day_evidence",
    "fleet_loss_evidence",
    "silent_evidence",
    "storm_evidence",
    "governance_evidence",
    "economics_evidence",
    "release_evidence",
    "collect_stand_evidence",
]

# --------------------------------------------------------------------------
# Константы и каталог проверок (готово)
# --------------------------------------------------------------------------

STATUS_PASS = "pass"
STATUS_FAIL = "fail"          # доказательство есть, и оно не проходит порог
STATUS_MISSING = "missing"    # доказательства нет: прогон не делали или артефакта нет. Это не «ок», а отказ
STATUS_WAIVED = "waived"      # блокер снят оформленным решением (waiver) и превращён в условие запуска

SEV_BLOCKER = "blocker"       # без этого запускать нельзя
SEV_CONDITION = "condition"   # запускать можно, но с письменным условием и сроком

AREA_ARTIFACTS = "artifacts"
AREA_RESILIENCE = "resilience"
AREA_GOVERNANCE = "governance"
AREA_ECONOMICS = "economics"
AREA_RELEASE = "release"
AREA_OBSERVABILITY = "observability"

CHECK_ADR = "adr_decisions"
CHECK_RUNBOOKS = "runbooks"
CHECK_POSTMORTEM = "postmortem_template"
CHECK_CONFIG = "config_valid"
CHECK_RETRY = "retry_multiplication"
CHECK_GAME_DAY = "game_day"
CHECK_FLEET_LOSS = "fleet_loss"
CHECK_SILENT = "silent_faults"
CHECK_STORM = "retry_storm"
CHECK_GOVERNANCE = "governance"
CHECK_REVIEW_CAPACITY = "review_capacity"
CHECK_ECONOMICS = "unit_economics"
CHECK_RELEASE = "release_gate"
CHECK_TRACES = "trace_completeness"


@dataclass(frozen=True)
class CheckSpec:
    name: str
    area: str
    severity: str
    title: str
    remedy: str          # что сделать, если проверка не пройдена: попадает в список действий отчёта


CHECKS: dict[str, CheckSpec] = {
    c.name: c
    for c in (
        CheckSpec(CHECK_ADR, AREA_ARTIFACTS, SEV_BLOCKER, "ADR по сквозным решениям",
                  "написать недостающие ADR в docs/adr/ (владелец retry, политика данных, единый кэш)"),
        CheckSpec(CHECK_RUNBOOKS, AREA_ARTIFACTS, SEV_BLOCKER, "Runbooks дежурного",
                  "добавить недостающие runbooks в docs/runbooks/ и проверить их на учениях"),
        CheckSpec(CHECK_POSTMORTEM, AREA_ARTIFACTS, SEV_CONDITION, "Шаблон postmortem",
                  "добавить docs/postmortems/TEMPLATE.md"),
        CheckSpec(CHECK_CONFIG, AREA_ARTIFACTS, SEV_BLOCKER, "Конфигурация assembly без ошибок",
                  "исправить ошибки validate_config для всех профилей"),
        CheckSpec(CHECK_RETRY, AREA_ARTIFACTS, SEV_BLOCKER, "Ретраи не умножаются на пути запроса",
                  "оставить одного владельца retry с общим budget_id (ADR 0001)"),
        CheckSpec(CHECK_GAME_DAY, AREA_RESILIENCE, SEV_BLOCKER, "Game day: гипотезы матрицы отказов",
                  "разобрать опровергнутые гипотезы и повторить game day"),
        CheckSpec(CHECK_FLEET_LOSS, AREA_RESILIENCE, SEV_BLOCKER, "Полная потеря локального GPU-флота",
                  "сменить fallback_route на cloud (отказы legal станут контролируемыми) или принять риск waiver с ADR"),
        CheckSpec(CHECK_SILENT, AREA_RESILIENCE, SEV_CONDITION, "Тихие отказы без слепых пятен",
                  "добавить сегментированные детекторы по тенантам"),
        CheckSpec(CHECK_STORM, AREA_RESILIENCE, SEV_BLOCKER, "Retry storm: доля повторов, goodput, восстановление",
                  "включить общий retry budget, circuit breaker и приоритет нового трафика"),
        CheckSpec(CHECK_GOVERNANCE, AREA_GOVERNANCE, SEV_BLOCKER, "HITL: рискованное не выпускается по таймеру, аудит цел",
                  "заменить auto-approve по таймеру политикой v2 (отказ или эскалация) и проверить цепочку аудита"),
        CheckSpec(CHECK_REVIEW_CAPACITY, AREA_GOVERNANCE, SEV_CONDITION, "Ёмкость ревьюеров на понедельник",
                  "добавить ревьюеров или расширить шкалу автоматических решений; до этого ограничить поток на ревью"),
        CheckSpec(CHECK_ECONOMICS, AREA_ECONOMICS, SEV_BLOCKER, "Стоимость ответа в рамках бизнес-кейса",
                  "вернуть стоимость к бюджету: ретраи, маршрутизация, простаивающий GPU, доля ревью"),
        CheckSpec(CHECK_RELEASE, AREA_RELEASE, SEV_BLOCKER, "Release gate и откат",
                  "починить gate (он должен отклонять заведомо плохое изменение) и отрепетировать откат"),
        CheckSpec(CHECK_TRACES, AREA_OBSERVABILITY, SEV_CONDITION, "Полнота трейсов",
                  "починить propagation контекста: у каждого запроса один корень, нет сирот, указан тенант"),
    )
}

TRACE_NO_ROOT = "no_root"            # нет единственного корня
TRACE_ORPHAN = "orphan_span"         # parent_id указывает на несуществующий спан
TRACE_UNENDED = "unended"            # спан не закрыт
TRACE_NO_TENANT = "no_tenant"        # у корня нет атрибута тенанта
TRACE_MIXED_ID = "trace_id_mismatch" # спан с чужим trace_id


# --------------------------------------------------------------------------
# Результаты, политика, доказательства (готово)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Finding:
    check: str
    area: str
    severity: str
    status: str
    detail: str
    value: Optional[float] = None
    refs: tuple[str, ...] = ()      # ссылки на доказательства: имена ADR, runbooks

    @property
    def open(self) -> bool:
        return self.status in (STATUS_FAIL, STATUS_MISSING)


@dataclass(frozen=True)
class Waiver:
    """Принятие риска: блокер снимается только решением с владельцем, причиной и существующим ADR."""

    check: str
    owner: str
    adr: str       # префикс имени файла ADR, например "0004"
    reason: str


@dataclass(frozen=True)
class ReadinessPolicy:
    required_adrs: tuple[str, ...] = ("0001", "0002", "0003")
    required_runbooks: tuple[str, ...] = ("queue_backlog", "traffic_surge_gpu")
    max_retry_multiplier: int = 4
    max_fleet_loss_failed_share: float = 0.10     # доля неконтролируемых отказов при полной потере локального флота
    max_blind_spots: int = 0
    max_peak_retry_share: float = 0.30
    min_goodput_incident: float = 0.95
    max_recovery_s: float = 300.0
    max_risky_auto_approved: int = 0
    max_refused_share: float = 0.10
    max_cost_per_answer_rub: float = 12.0
    max_rollback_s: float = 600.0                 # «откат модели за 10 минут»
    min_trace_coverage: float = 0.99
    waivers: tuple[Waiver, ...] = ()


@dataclass(frozen=True)
class ArtifactEvidence:
    adr_files: tuple[str, ...] = ()               # имена файлов docs/adr/*.md без суффикса, кроме TEMPLATE
    runbooks: tuple[str, ...] = ()
    has_postmortem_template: bool = False
    config_errors: Optional[tuple[str, ...]] = None   # None: конфигурацию не проверяли
    retry_multiplier: Optional[int] = None            # None: инвентарь не собирали


@dataclass(frozen=True)
class GameDayEvidence:
    config_version: str
    cases: int
    refuted: tuple[str, ...] = ()                 # виды отказов, чья гипотеза опровергнута или не проверена
    data_policy_breaches: int = 0


@dataclass(frozen=True)
class FleetLossEvidence:
    n: int
    failed_share: float                           # неконтролируемые отказы (ошибки, таймауты)
    refused_share: float = 0.0                    # контролируемые отказы policy_blocked
    fallback_route: str = ""


@dataclass(frozen=True)
class SilentEvidence:
    scenarios: int
    blind_spots: tuple[str, ...] = ()
    lost_answers: int = 0


@dataclass(frozen=True)
class StormEvidence:
    strategy: str
    peak_retry_share: float
    goodput_incident: float
    recovery_s: Optional[float]                   # None: не восстановилась за горизонт


@dataclass(frozen=True)
class GovernanceEvidence:
    policy: str
    arrived: int
    risky_auto_approved: int
    refused_total: int
    audit_ok: bool

    @property
    def refused_share(self) -> float:
        return self.refused_total / self.arrived if self.arrived else 0.0


@dataclass(frozen=True)
class EconomicsEvidence:
    n: int
    cost_per_answer_rub: float


@dataclass(frozen=True)
class ReleaseEvidence:
    bad_change_rejected: bool                     # gate отклонил заведомо плохое изменение
    good_change_approved: bool                    # и пропустил заведомо безопасное
    rollback_s: Optional[float]                   # время отработанного отката модели; None: откат не репетировали


@dataclass(frozen=True)
class TraceCoverage:
    n: int
    complete: int
    issues: Mapping[str, int] = field(default_factory=dict)   # проблема -> число трейсов с ней

    @property
    def ratio(self) -> float:
        return self.complete / self.n if self.n else 0.0


@dataclass(frozen=True)
class EvidenceBundle:
    """Всё, что пришло на ревью. None — доказательства нет, а это само по себе замечание."""

    config_version: str = ""
    artifacts: Optional[ArtifactEvidence] = None
    game_day: Optional[GameDayEvidence] = None
    fleet_loss: Optional[FleetLossEvidence] = None
    silent: Optional[SilentEvidence] = None
    storm: Optional[StormEvidence] = None
    governance: Optional[GovernanceEvidence] = None
    economics: Optional[EconomicsEvidence] = None
    release: Optional[ReleaseEvidence] = None
    traces: Optional[TraceCoverage] = None


@dataclass(frozen=True)
class ReadinessReport:
    config_version: str
    verdict: str
    findings: tuple[Finding, ...]
    actions: tuple[str, ...] = ()

    def finding(self, check: str) -> Finding:
        for f in self.findings:
            if f.check == check:
                return f
        raise KeyError(check)

    @property
    def blockers(self) -> tuple[Finding, ...]:
        return tuple(f for f in self.findings if f.open and f.severity == SEV_BLOCKER)

    @property
    def conditions(self) -> tuple[Finding, ...]:
        return tuple(f for f in self.findings
                     if f.status == STATUS_WAIVED or (f.open and f.severity == SEV_CONDITION))

    @property
    def passed(self) -> int:
        return sum(1 for f in self.findings if f.status == STATUS_PASS)


def make_finding(check: str, status: str, detail: str, *, value: Optional[float] = None,
                 refs: Sequence[str] = ()) -> Finding:
    spec = CHECKS[check]
    return Finding(check, spec.area, spec.severity, status, detail, value, tuple(refs))


def missing_finding(check: str) -> Finding:
    return make_finding(check, STATUS_MISSING, "нет доказательств: прогон не выполнен или артефакт не собран")


# --------------------------------------------------------------------------
# Задание 1, часть A: сбор доказательств из repo и трейсов
# --------------------------------------------------------------------------


def scan_artifacts(root: Path, *, config_errors: Optional[Sequence[str]] = None,
                   retry_multiplier: Optional[int] = None) -> ArtifactEvidence:
    # TODO: adr_files — имена (stem) файлов root/docs/adr/*.md, кроме TEMPLATE.md, по алфавиту; нет папки -> ()
    # TODO: runbooks — stem файлов root/docs/runbooks/*.md по алфавиту; нет папки -> ()
    # TODO: has_postmortem_template — root/docs/postmortems/TEMPLATE.md существует и это файл
    # TODO: config_errors -> tuple (None остаётся None); retry_multiplier передать как есть
    ...


def trace_coverage(traces: Iterable[Trace]) -> TraceCoverage:
    # TODO: трейс полный, если нет ни одной проблемы. Проблемы (константы TRACE_*), каждая считается один раз на трейс:
    #   TRACE_NO_ROOT   — спанов с parent_id None не ровно один
    #   TRACE_ORPHAN    — у какого-то спана parent_id не None и не совпадает с span_id ни одного спана трейса
    #   TRACE_UNENDED   — у какого-то спана end_time is None
    #   TRACE_MIXED_ID  — у какого-то спана trace_id не равен trace.trace_id
    #   TRACE_NO_TENANT — корень (если он один) не имеет непустого атрибута ATTR_TENANT
    # TODO: TraceCoverage(n, complete, issues): issues — словарь только с найденными проблемами; пустой поток -> n == 0
    ...


# --------------------------------------------------------------------------
# Задание 1, часть B: проверки по доказательствам
# --------------------------------------------------------------------------


def check_artifacts(ev: Optional[ArtifactEvidence], policy: ReadinessPolicy) -> list[Finding]:
    # TODO: ровно пять замечаний в порядке CHECK_ADR, CHECK_RUNBOOKS, CHECK_POSTMORTEM, CHECK_CONFIG, CHECK_RETRY.
    #       ev is None -> все пять через missing_finding. Остальное через make_finding(check, status, detail, value=, refs=)
    # TODO: ADR: для каждого policy.required_adrs нужен файл ev.adr_files, имя которого начинается с этого префикса.
    #       Не хватает -> FAIL, detail "нет ADR: 0002, 0003" (через ", ", в порядке policy). Иначе PASS; refs — имена найденных файлов
    # TODO: runbooks: каждый из policy.required_runbooks должен быть в ev.runbooks. Не хватает -> FAIL "нет runbooks: ..."; refs — найденные
    # TODO: postmortem: has_postmortem_template False -> FAIL
    # TODO: config: config_errors None -> missing_finding; непустой -> FAIL, value=число ошибок, detail — ошибки через "; "
    # TODO: retry: retry_multiplier None -> missing_finding; больше policy.max_retry_multiplier -> FAIL, value=множитель,
    #       detail "ретраи умножаются в <N> раз при пределе <limit>"
    ...


def check_resilience(bundle: EvidenceBundle, policy: ReadinessPolicy) -> list[Finding]:
    # TODO: четыре замечания в порядке CHECK_GAME_DAY, CHECK_FLEET_LOSS, CHECK_SILENT, CHECK_STORM; нет доказательства -> missing_finding
    # TODO: game day: FAIL, если есть refuted или data_policy_breaches > 0; value=len(refuted);
    #       detail: "опровергнуты: a, b" и/или "нарушений политики данных: N" (через "; ")
    # TODO: fleet_loss: FAIL при failed_share > policy.max_fleet_loss_failed_share; value=failed_share;
    #       detail "неконтролируемых отказов <доля в процентах с 1 знаком>%, контролируемых отказов <refused_share в процентах>%
    #       (fallback_route=<значение>)"; процент — f"{x * 100:.1f}"
    # TODO: silent: FAIL при len(blind_spots) > policy.max_blind_spots; value=число слепых пятен; detail "слепые пятна: a, b"
    # TODO: storm: FAIL, если peak_retry_share > policy.max_peak_retry_share, или goodput_incident < policy.min_goodput_incident,
    #       или recovery_s None, или recovery_s > policy.max_recovery_s. value=peak_retry_share; detail перечисляет нарушенные условия через "; "
    ...


def check_operations(bundle: EvidenceBundle, policy: ReadinessPolicy) -> list[Finding]:
    # TODO: пять замечаний в порядке CHECK_GOVERNANCE, CHECK_REVIEW_CAPACITY, CHECK_ECONOMICS, CHECK_RELEASE, CHECK_TRACES.
    #       Нет доказательства -> missing_finding. Governance и review_capacity берутся из одного bundle.governance
    # TODO: governance: FAIL, если risky_auto_approved > policy.max_risky_auto_approved или не audit_ok; value=risky_auto_approved;
    #       detail: "рискованных выпущено по таймеру: N" и/или "цепочка аудита нарушена" (через "; ")
    # TODO: review_capacity: FAIL при refused_share > policy.max_refused_share; value=refused_share;
    #       detail "отказов из-за очереди <доля в процентах с 1 знаком>% при пределе <предел в процентах с 1 знаком>%"
    # TODO: economics: FAIL при cost_per_answer_rub > policy.max_cost_per_answer_rub; value=стоимость;
    #       detail "<стоимость:.2f> ₽ за ответ при бюджете <бюджет:.2f> ₽"
    # TODO: release: FAIL, если not bad_change_rejected, или not good_change_approved, или rollback_s None,
    #       или rollback_s > policy.max_rollback_s. value=rollback_s; detail перечисляет нарушенные условия через "; "
    # TODO: traces: FAIL при ratio < policy.min_trace_coverage (n == 0 тоже FAIL); value=ratio;
    #       detail "полных трейсов <ratio в процентах с 1 знаком>%" и, если есть issues, " (проблемы: a=1, b=2)" по алфавиту
    ...


# --------------------------------------------------------------------------
# Задание 1, часть C: waiver, вердикт, отчёт
# --------------------------------------------------------------------------


def apply_waivers(findings: Sequence[Finding], waivers: Sequence[Waiver],
                  adr_files: Sequence[str]) -> list[Finding]:
    # TODO: waiver снимает только замечание со статусом FAIL и важностью SEV_BLOCKER, у которого finding.check == waiver.check.
    #       Не снимаются: STATUS_MISSING (нет доказательств), замечания CHECK_ADR, замечания важности SEV_CONDITION
    # TODO: waiver действителен, если owner и reason непустые (после strip) и среди adr_files есть имя, начинающееся с waiver.adr.
    #       Действительный -> замечание получает status=STATUS_WAIVED, detail += f" [waiver: {owner}, {имя ADR}]", refs += (имя ADR,)
    # TODO: недействительный waiver замечание не снимает: к detail дописать " [waiver отклонён: нет владельца]",
    #       " [waiver отклонён: нет причины]" или " [waiver отклонён: нет ADR <adr>]" (проверять в этом порядке; первая причина)
    # TODO: порядок и остальные замечания не менять; вернуть новый список
    ...


def decide(findings: Sequence[Finding]) -> str:
    # TODO: есть открытое (FAIL или MISSING) замечание важности SEV_BLOCKER -> VERDICT_NO_GO;
    #       иначе есть открытое замечание SEV_CONDITION или замечание со статусом WAIVED -> VERDICT_CONDITIONAL; иначе VERDICT_GO
    ...


def review(bundle: EvidenceBundle, policy: ReadinessPolicy = ReadinessPolicy()) -> ReadinessReport:
    # TODO: findings = check_artifacts(...) + check_resilience(...) + check_operations(...) (в этом порядке)
    # TODO: apply_waivers(findings, policy.waivers, adr_files), где adr_files берутся из bundle.artifacts (нет артефактов -> ())
    # TODO: verdict = decide(...); actions — remedy из CHECKS для открытых блокеров, затем для открытых условий
    #       (порядок findings, без повторов; WAIVED действий не требует)
    # TODO: ReadinessReport(bundle.config_version, verdict, tuple(findings), tuple(actions))
    ...


def render_review(report: ReadinessReport) -> str:
    # TODO: текст отчёта, строки через "\n" без завершающего перевода строки:
    #   1) "READINESS REVIEW cfg=<config_version>"
    #   2) "VERDICT: <GO | CONDITIONAL | NO_GO>" (verdict в верхнем регистре)
    #   3) "passed: <passed>/<всего замечаний>"
    #   4) "blockers (<n>):" и по строке "  [blocker] <check>: <detail>" (блок только если n > 0)
    #   5) "conditions (<n>):" и по строке "  [<status>] <check>: <detail>" (status — статус замечания; только если n > 0)
    #   6) "actions:" и по строке "  - <действие>" (только если действия есть)
    ...


# --------------------------------------------------------------------------
# Адаптеры: готовые отчёты модулей курса -> доказательства (готово)
# --------------------------------------------------------------------------


def game_day_evidence(report: Any) -> GameDayEvidence:
    """GameDayReport из fault_matrix.run_game_day (урок 3.1)."""
    return GameDayEvidence(report.config_version, len(report.cases), tuple(report.refuted),
                           int(report.breach_total("data_policy")))


def fleet_loss_evidence(outcomes: Sequence[Any], fallback_route: str) -> FleetLossEvidence:
    """Исходы прогона с полной потерей локального флота (fault_matrix.run_experiment(...).outcomes)."""
    n = len(outcomes)
    refused = sum(1 for o in outcomes if o.error_kind == "policy_blocked")
    failed = sum(1 for o in outcomes if o.status != "ok" and o.error_kind != "policy_blocked")
    return FleetLossEvidence(n, failed / n if n else 0.0, refused / n if n else 0.0, fallback_route)


def silent_evidence(reports: Mapping[str, Any], blind_spots: Sequence[Any]) -> SilentEvidence:
    """Отчёты silent_faults.run_scenarios и найденные find_blind_spots (урок 3.3)."""
    return SilentEvidence(len(reports), tuple(b.label for b in blind_spots),
                          sum(int(b.lost_answers) for b in blind_spots))


def storm_evidence(report: Any) -> StormEvidence:
    """StormReport из storm.build_report (урок 3.2)."""
    return StormEvidence(report.strategy, report.peak_retry_share, report.goodput_incident, report.recovery_s)


def governance_evidence(report: Any) -> GovernanceEvidence:
    """MondayReport из governance.simulate_monday (урок 7.1)."""
    return GovernanceEvidence(report.policy, report.arrived, report.risky_auto_approved, report.refused_total,
                              bool(report.audit_ok) and report.audit_timeout_risky == 0)


def economics_evidence(summary: Any) -> EconomicsEvidence:
    """RunSummary стенда (testkit.summarize): средняя стоимость ответа."""
    return EconomicsEvidence(summary.n, summary.mean_cost_rub)


def release_evidence(bad_verdict: Any, good_verdict: Any, rollback_s: Optional[float]) -> ReleaseEvidence:
    """Два GateVerdict из optimization.compare_configs (урок 5.1): плохое изменение и безопасное."""
    return ReleaseEvidence(bool(bad_verdict.rejected), bool(good_verdict.approved), rollback_s)


# --------------------------------------------------------------------------
# Сбор доказательств на стенде (готово): каждый источник можно не запускать
# --------------------------------------------------------------------------


def _safe(fn: Callable[[], Any], notes: Optional[list[str]] = None, label: str = "") -> Any:
    """Результат источника или None, если модуль ещё скелет или упал: доказательства нет.

    Причина сбоя попадает в notes (если список передан), чтобы «нет доказательств» можно было разобрать.
    """
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001 - сбор доказательств не должен падать из-за одного источника
        if notes is not None:
            notes.append(f"{label}: {type(exc).__name__}: {exc}")
        return None


def collect_stand_evidence(
    root: Path,
    *,
    config: Any = None,
    n_requests: int = 3000,
    rollback_s: Optional[float] = None,
    silent: bool = False,
    notes: Optional[list[str]] = None,
) -> EvidenceBundle:
    """Прогоняет готовые модули курса на стенде и собирает доказательства.

    Источник, чей модуль ещё не реализован (возвращает None), даёт None в bundle: ревью покажет его как «нет доказательств».
    Причины сбоев источников дописываются в notes. silent=True запускает сценарий тихого отказа у одного тенанта (≈10 с); по умолчанию пропускается.
    """
    from app.production import assembly, fault_matrix, governance, optimization, silent_faults, storm, testkit

    cfg = config or testkit.production_ready()
    requests = fault_matrix.game_day_traffic(n_requests)

    config_errors = _safe(lambda: assembly.validate_config(assembly.DEFAULT_CONFIG), notes, "assembly")
    errors = None if config_errors is None else tuple(i.message for i in config_errors if i.is_error)

    multiplier = _safe(
        lambda: assembly.retry_multiplier(assembly.resolve_profile(assembly.DEFAULT_CONFIG, "prod")["retries"]),
        notes, "retry_multiplier")

    game_day = _safe(lambda: fault_matrix.run_game_day(cfg, fault_matrix.catalog_cases(), requests), notes, "game_day")
    loss = _safe(lambda: fault_matrix.run_experiment(
        cfg, [testkit.Fault(testkit.FAULT_LOCAL_GPU_OOM, intensity=1.0)], requests, name="fleet_loss"),
        notes, "fleet_loss")
    outcomes = testkit.SimSystem(cfg, seed=0, record_traces=True).run(requests[:500])
    summary = testkit.summarize(outcomes)

    silent_ev = None
    if silent:
        scenario = silent_faults.Scenario(testkit.FAULT_EMBEDDING_MISMATCH, testkit.TENANT_ANALYTICS, 0.25)
        reports = _safe(lambda: silent_faults.run_scenarios(
            (scenario,), detectors_factory=lambda: silent_faults.extended_detectors()), notes, "silent")
        spots = None if reports is None else _safe(lambda: silent_faults.find_blind_spots(reports), notes, "blind_spots")
        if reports is not None and spots is not None:
            silent_ev = silent_evidence(reports, spots)

    scenario_storm = storm.game_day_2_scenario()
    storm_report = _safe(lambda: storm.build_report(storm.simulate(scenario_storm, storm.COORDINATED)), notes, "storm")
    monday = _safe(lambda: governance.simulate_monday(governance.default_policy()), notes, "governance")

    release = None
    evaluator = optimization.Evaluator(testkit.default_golden_set(300), seed=0)
    exp = optimization.reranker_lite_experiment()
    bad = _safe(lambda: optimization.compare_configs(evaluator, cfg, exp.apply(cfg), experiment=exp), notes, "release_bad")
    good = _safe(lambda: optimization.compare_configs(evaluator, cfg, cfg.with_(compression=0.3)), notes, "release_good")
    if bad is not None and good is not None:
        release = release_evidence(bad[1], good[1], rollback_s)

    return EvidenceBundle(
        config_version=cfg.version,
        artifacts=scan_artifacts(root, config_errors=errors, retry_multiplier=multiplier),
        game_day=None if game_day is None else game_day_evidence(game_day),
        fleet_loss=None if loss is None else fleet_loss_evidence(loss.outcomes, cfg.fallback_route),
        silent=silent_ev,
        storm=None if storm_report is None else storm_evidence(storm_report),
        governance=None if monday is None else governance_evidence(monday),
        economics=economics_evidence(summary),
        release=release,
        traces=_safe(lambda: trace_coverage(o.trace for o in outcomes if o.trace is not None), notes, "traces"),
    )
