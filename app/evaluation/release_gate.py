from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Callable, Collection, Mapping, Protocol, Sequence

from app.evaluation.cases import EvalCase, EvalRun, SystemVersion
from app.evaluation.regression import RegressionConfig, RegressionReport, compare_runs
from app.hitl.approval import DECISION_APPROVE, STATUS_APPROVED
from app.observability.tracing import ATTR_PROMPT_NAME, ATTR_PROMPT_VERSION, ATTR_REQUEST_MODEL
from app.routing.experiments import CANARY_STAGES, KIND_CANARY, Experiment

__all__ = [
    "ClockFn",
    "HASH_LEN",
    "MIN_HASH_PREFIX",
    "CHANGE_PROMPT",
    "CHANGE_MODEL",
    "CHANGE_PARAMS",
    "CHANGE_INDEX",
    "CHANGE_KINDS",
    "DECISION_APPROVED",
    "DECISION_REJECTED",
    "DECISION_PENDING",
    "CHECK_VERSIONS",
    "CHECK_MODEL_PINNED",
    "CHECK_PROMPT_REGISTERED",
    "CHECK_REGRESSION",
    "CHECK_JUDGE",
    "CHECK_HALLUCINATION",
    "CHECK_APPROVAL",
    "EVENT_CANARY_START",
    "EVENT_PROMOTE",
    "EVENT_FULL",
    "EVENT_ROLLBACK",
    "EVENTS",
    "ATTR_INDEX_VERSION",
    "ATTR_SYSTEM_FINGERPRINT",
    "DEFAULT_PINNED_PATTERNS",
    "DEFAULT_FORBIDDEN_TOKENS",
    "JUDGE_METRIC_PREFIX",
    "RegistryError",
    "IntegrityError",
    "ImmutableVersionError",
    "UnknownVersionError",
    "HashMismatchError",
    "AliasError",
    "GateRejectedError",
    "ReleaseLogError",
    "content_hash",
    "parse_ref",
    "PromptVersion",
    "ModelConfig",
    "AliasPolicy",
    "PromptRegistry",
    "ModelRegistry",
    "build_system_version",
    "changed_components",
    "trace_attributes",
    "ReleaseCandidate",
    "Evidence",
    "GateConfig",
    "GateCheck",
    "GateDecision",
    "AdmissionLike",
    "GateResultLike",
    "ApprovalSource",
    "InMemoryApprovals",
    "PipelineApprovals",
    "uses_judge_metrics",
    "ReleaseGate",
    "RolloutPlan",
    "RolloutStarter",
    "build_rollout_plan",
    "ReleaseRecord",
    "ActiveCanary",
    "ActiveState",
    "ReleaseLog",
    "release",
]

ClockFn = Callable[[], float]

HASH_LEN = 12            # длина хэша содержимого в hex-символах
MIN_HASH_PREFIX = 6      # короче префикс хэша для поиска не принимаем

CHANGE_PROMPT = "prompt"
CHANGE_MODEL = "model"
CHANGE_PARAMS = "params"
CHANGE_INDEX = "index"
CHANGE_KINDS = (CHANGE_PROMPT, CHANGE_MODEL, CHANGE_PARAMS, CHANGE_INDEX)

DECISION_APPROVED = "approved"   # все проверки пройдены, одобрение получено: можно выкатывать
DECISION_REJECTED = "rejected"   # автоматическая проверка не пройдена: выкатывать нельзя
DECISION_PENDING = "pending"     # автоматические проверки пройдены, ждём человека

CHECK_VERSIONS = "versions_match"
CHECK_MODEL_PINNED = "model_pinned"
CHECK_PROMPT_REGISTERED = "prompt_registered"
CHECK_REGRESSION = "regression"
CHECK_JUDGE = "judge_admitted"
CHECK_HALLUCINATION = "hallucination"
CHECK_APPROVAL = "approval"

EVENT_CANARY_START = "canary_start"
EVENT_PROMOTE = "promote"
EVENT_FULL = "full"
EVENT_ROLLBACK = "rollback"
EVENTS = (EVENT_CANARY_START, EVENT_PROMOTE, EVENT_FULL, EVENT_ROLLBACK)

ATTR_INDEX_VERSION = "app.index.version"
ATTR_SYSTEM_FINGERPRINT = "app.system.fingerprint"

# Совпадает с judge.DEFAULT_METRIC_PREFIX (урок 3.2): метрики судьи называются judge/<критерий>.
JUDGE_METRIC_PREFIX = "judge/"

# Признаки «версия зафиксирована»: дата, 8 цифр подряд, суффикс -v2.1 / @1.3.0, git-подобный хэш после @.
DEFAULT_PINNED_PATTERNS = (
    r"\d{4}-\d{2}-\d{2}",
    r"(?<!\d)\d{8}(?!\d)",
    r"[-@:]v\d+(?:\.\d+)*$",
    r"@[0-9a-f]{7,64}$",
)
DEFAULT_FORBIDDEN_TOKENS = ("latest", "default", "stable", "current")

_NAME_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.\-/]*$")
_VERSION_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.\-]*$")
_REF_RE = re.compile(r"^(?P<name>[^@#\s]+)@(?P<version>[^@#\s]+)(?:#(?P<hash>[0-9a-fA-F]+))?$")


class RegistryError(ValueError):
    """Базовая ошибка реестров версий."""


class IntegrityError(RegistryError):
    """Хэш содержимого не сходится с заявленным: запись изменили после публикации."""


class ImmutableVersionError(RegistryError):
    """Попытка опубликовать под существующей версией другое содержимое."""


class UnknownVersionError(RegistryError, LookupError):
    """Версии нет в реестре."""


class HashMismatchError(RegistryError):
    """Версия есть, но её хэш не совпадает с запрошенным: в production ушло бы не то, что проверяли."""


class AliasError(RegistryError):
    """Вместо конкретной версии модели указан алиас."""


class GateRejectedError(RuntimeError):
    """Выкатка запрошена без одобренного решения gate."""


class ReleaseLogError(ValueError):
    """Событие нарушает порядок выкатки (нет канарейки, устаревший baseline, время идёт назад)."""


# --- Хэш содержимого и ссылки ---------------------------------------------------------------------------------

def content_hash(text: str) -> str:
    # Хэш содержимого промпта: HASH_LEN первых hex-символов sha256 от нормализованного текста.
    # TODO: text не строка или пустой после strip() -> ValueError
    # TODO: нормализация: \r\n и \r -> \n; у каждой строки убрать пробелы справа; убрать пустые строки
    #       в начале и конце (strip("\n")). Пробелы внутри строки и слева НЕ трогать: они часть промпта
    # TODO: sha256 от UTF-8, первые HASH_LEN символов hexdigest
    ...


def parse_ref(ref: str) -> tuple[str, str, str]:
    # Разбор ссылки "имя@версия" или "имя@версия#хэш" -> (имя, версия, хэш); хэша нет — пустая строка.
    # TODO: ref не строка или не подходит под _REF_RE -> ValueError
    # TODO: имя проверить по _NAME_RE, версию по _VERSION_RE, иначе ValueError
    # TODO: хэш привести к нижнему регистру
    ...


def _require_text(owner: str, field_name: str, value: Any) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{owner}: поле {field_name} не должно быть пустым")


# --- Версии промптов и конфигураций моделей -------------------------------------------------------------------

@dataclass(frozen=True)
class PromptVersion:
    """Опубликованная версия промпта. Неизменяема: содержимое защищено хэшем."""

    name: str
    version: str
    text: str
    author: str
    changelog: str
    created_at: float = 0.0
    content_hash: str = ""

    def __post_init__(self) -> None:
        # TODO: name, version, text, author, changelog — непустые строки, иначе ValueError
        # TODO: name подходит под _NAME_RE, version под _VERSION_RE (без '@', '#' и пробелов), иначе ValueError
        # TODO: вычислить content_hash(text); если content_hash передан и не равен вычисленному -> IntegrityError
        # TODO: записать вычисленный хэш через object.__setattr__
        ...

    @property
    def ref(self) -> str:
        return f"{self.name}@{self.version}#{self.content_hash}"


def _config_hash(model: str, params: Mapping[str, Any]) -> str:
    payload = json.dumps({"model": model, "params": dict(params)}, sort_keys=True, ensure_ascii=False,
                         separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:HASH_LEN]


@dataclass(frozen=True)
class ModelConfig:
    """Конфигурация модели как артефакт: конкретный идентификатор модели и параметры генерации."""

    name: str
    version: str
    model: str
    author: str
    changelog: str
    params: Mapping[str, Any] = field(default_factory=dict)
    created_at: float = 0.0
    content_hash: str = ""

    def __post_init__(self) -> None:
        # TODO: name, version, model, author, changelog — непустые строки, иначе ValueError;
        #       name и version — как у PromptVersion (_NAME_RE, _VERSION_RE)
        # TODO: params — Mapping, иначе ValueError; значения должны сериализоваться в JSON (иначе ValueError)
        # TODO: хэш = _config_hash(model, params) (порядок ключей params на хэш не влияет);
        #       переданный и не равный вычисленному -> IntegrityError
        # TODO: через object.__setattr__ записать хэш и params = MappingProxyType(dict(params))
        ...

    @property
    def ref(self) -> str:
        return f"{self.name}@{self.version}#{self.content_hash}"


@dataclass(frozen=True)
class AliasPolicy:
    """Правило «алиас запрещён»: в production идёт только модель с зафиксированной версией."""

    pinned_patterns: tuple[str, ...] = DEFAULT_PINNED_PATTERNS
    forbidden_tokens: tuple[str, ...] = DEFAULT_FORBIDDEN_TOKENS
    allowed_aliases: frozenset[str] = frozenset()   # явные исключения: внутренняя модель с неизменным именем

    def is_alias(self, model: str) -> bool:
        # TODO: model не строка или пустая после strip() -> ValueError
        # TODO: model входит в allowed_aliases -> False
        # TODO: есть запрещённый токен (регистр не важен; токены — части имени, разделённого на - _ : @ / и пробелы) -> True
        # TODO: ни один из pinned_patterns не найден в имени (re.search) -> True (имя без версии — алиас); иначе False
        ...


class _VersionedRegistry:
    """Общая основа реестров: имя -> версия -> неизменяемая запись; адресация по версии и по хэшу."""

    def __init__(self, *, clock: ClockFn = time.time) -> None:
        self._clock = clock
        self._items: dict[str, dict[str, Any]] = {}

    def _add(self, item: Any) -> Any:
        # TODO: такой (name, version) уже есть: хэш тот же -> вернуть УЖЕ сохранённую запись (публикация идемпотентна);
        #       хэш другой -> ImmutableVersionError, реестр не меняется
        # TODO: новой версии — сохранить и вернуть item
        ...

    def names(self) -> tuple[str, ...]:
        return tuple(self._items)

    def versions(self, name: str) -> tuple[str, ...]:
        return tuple(self._items.get(name, {}))

    def latest(self, name: str) -> Any:
        versions = self._items.get(name)
        if not versions:
            raise UnknownVersionError(f"{name}: нет опубликованных версий")
        return list(versions.values())[-1]

    def get(self, name: str, version: str, *, expected_hash: str = "") -> Any:
        # TODO: нет имени или версии -> UnknownVersionError (сообщение содержит name@version)
        # TODO: expected_hash задан: короче MIN_HASH_PREFIX -> ValueError; запись не начинается с этого префикса
        #       (регистр не важен) -> HashMismatchError; сообщение называет оба хэша
        ...

    def by_hash(self, name: str, prefix: str) -> tuple[Any, ...]:
        # TODO: префикс короче MIN_HASH_PREFIX -> ValueError
        # TODO: все записи имени, чей хэш начинается с префикса, в порядке публикации; ничего нет — пустой кортеж
        ...

    def resolve(self, ref: str) -> Any:
        # TODO: разобрать ссылку через parse_ref и вернуть self.get(name, version, expected_hash=хэш)
        ...


class PromptRegistry(_VersionedRegistry):
    def publish(self, name: str, version: str, text: str, *, author: str, changelog: str) -> PromptVersion:
        # TODO: создать PromptVersion(created_at=self._clock()); ошибки валидации пробрасываются
        # TODO: версия НОВАЯ, а текст по хэшу совпадает с последней версией этого имени -> RegistryError
        #       («пустой» релиз: номер поднят, содержимое то же)
        # TODO: сохранить через self._add и вернуть результат
        ...


class ModelRegistry(_VersionedRegistry):
    def __init__(self, policy: AliasPolicy | None = None, *, clock: ClockFn = time.time) -> None:
        super().__init__(clock=clock)
        self.policy = policy or AliasPolicy()

    def register(
        self,
        name: str,
        version: str,
        model: str,
        *,
        author: str,
        changelog: str,
        params: Mapping[str, Any] | None = None,
    ) -> ModelConfig:
        # TODO: создать ModelConfig(created_at=self._clock(), params=params or {})
        # TODO: self.policy.is_alias(model) -> AliasError (сообщение называет модель); реестр не меняется
        # TODO: сохранить через self._add и вернуть результат
        ...


# --- Связь версий с прогонами и trace -------------------------------------------------------------------------

def build_system_version(prompt: PromptVersion, model: ModelConfig, *, index_version: str = "") -> SystemVersion:
    # TODO: SystemVersion(prompt_version=prompt.ref, model=model.model, index_version=index_version,
    #       config=dict(model.params)): в отпечаток попадают хэш промпта и параметры генерации
    ...


def changed_components(before: SystemVersion, after: SystemVersion) -> tuple[str, ...]:
    # TODO: что изменилось, в порядке CHANGE_KINDS: CHANGE_PROMPT (prompt_version), CHANGE_MODEL (model),
    #       CHANGE_PARAMS (config, порядок ключей не важен), CHANGE_INDEX (index_version)
    ...


def trace_attributes(system: SystemVersion) -> dict[str, str]:
    # Атрибуты для span/trace (урок 5.1): по ним регрессию в мониторинге привязывают к версии.
    # TODO: ATTR_REQUEST_MODEL -> system.model; ATTR_SYSTEM_FINGERPRINT -> system.fingerprint()
    # TODO: index_version непустая -> ATTR_INDEX_VERSION
    # TODO: prompt_version разбирается как ссылка (parse_ref): ATTR_PROMPT_NAME -> имя,
    #       ATTR_PROMPT_VERSION -> "версия#хэш" (хэша нет — просто версия);
    #       не разбирается — только ATTR_PROMPT_VERSION -> prompt_version как есть
    ...


# --- Кандидат изменения и доказательства ----------------------------------------------------------------------

@dataclass(frozen=True)
class ReleaseCandidate:
    """Изменение, которое хотят выкатить: версия системы до и после."""

    candidate_id: str
    before: SystemVersion
    after: SystemVersion
    author: str
    description: str = ""

    def __post_init__(self) -> None:
        # TODO: candidate_id и author — непустые строки, иначе ValueError
        # TODO: before и after отличаются хотя бы одним компонентом (changed_components непуст), иначе ValueError
        ...

    @property
    def changes(self) -> tuple[str, ...]:
        return changed_components(self.before, self.after)


class AdmissionLike(Protocol):
    """Решение о допуске судьи (AdmissionDecision из judge_calibration.py, урок 3.3)."""

    admitted: bool
    judge_label: str


class GateResultLike(Protocol):
    """Результат hallucination gate (GateResult из hallucination.py, урок 3.4)."""

    passed: bool
    reasons: Sequence[str]


@dataclass(frozen=True)
class Evidence:
    """Доказательства для gate: два прогона на одном датасете и решения смежных проверок."""

    baseline_run: EvalRun
    candidate_run: EvalRun
    cases: Sequence[EvalCase]
    judge: AdmissionLike | None = None
    active_judge_label: str = ""          # какого судью реально использовали в прогонах (judge.version.label())
    hallucination: GateResultLike | None = None


@dataclass(frozen=True)
class GateConfig:
    regression: RegressionConfig = field(default_factory=RegressionConfig)
    require_hallucination: bool = False
    required_approvals: int = 1
    allow_self_approval: bool = False
    enforce_pinned_model: bool = True
    judge_prefix: str = JUDGE_METRIC_PREFIX

    def __post_init__(self) -> None:
        # TODO: required_approvals — int >= 1 (bool не годится), иначе ValueError; judge_prefix — непустая строка
        ...


@dataclass(frozen=True)
class GateCheck:
    name: str
    passed: bool
    detail: str = ""
    skipped: bool = False      # проверка неприменима к этому кандидату; passed при этом True


@dataclass(frozen=True)
class GateDecision:
    candidate_id: str
    status: str
    checks: tuple[GateCheck, ...]
    reasons: tuple[str, ...] = ()
    regression: RegressionReport | None = None

    @property
    def approved(self) -> bool:
        return self.status == DECISION_APPROVED

    @property
    def failed(self) -> tuple[GateCheck, ...]:
        return tuple(c for c in self.checks if not c.passed)

    def check(self, name: str) -> GateCheck | None:
        return next((c for c in self.checks if c.name == name), None)

    def render(self) -> str:
        lines = [f"Кандидат {self.candidate_id}: {self.status}"]
        for c in self.checks:
            mark = "-" if c.skipped else ("ok" if c.passed else "FAIL")
            lines.append(f"  [{mark}] {c.name}" + (f": {c.detail}" if c.detail else ""))
        return "\n".join(lines)


# --- Одобрение человеком --------------------------------------------------------------------------------------

class ApprovalSource(Protocol):
    def approved_by(self, candidate_id: str) -> Collection[str]:
        """Идентификаторы людей, одобривших кандидата; пусто — одобрения нет."""
        ...


class InMemoryApprovals:
    """Простой источник одобрений: для тестов и малых команд."""

    def __init__(self) -> None:
        # TODO: хранилище candidate_id -> множество approver_id
        ...

    def approve(self, candidate_id: str, approver_id: str) -> None:
        # TODO: пустые candidate_id или approver_id -> ValueError; запомнить одобрение (повтор — не ошибка)
        ...

    def revoke(self, candidate_id: str, approver_id: str) -> None:
        # TODO: убрать одобрение; если его не было — ничего не делать
        ...

    def approved_by(self, candidate_id: str) -> Collection[str]:
        # TODO: копия множества одобривших (изменение результата не должно менять хранилище); неизвестный — пустое
        ...


class PipelineApprovals:
    """Адаптер к ApprovalPipeline из app/hitl/approval.py (урок 7.2): кандидат -> запрос на одобрение."""

    def __init__(self, pipeline: Any, request_ids: Mapping[str, str]) -> None:
        self.pipeline = pipeline
        self.request_ids = request_ids      # candidate_id -> request_id в pipeline

    def approved_by(self, candidate_id: str) -> Collection[str]:
        # TODO: request_id = self.request_ids.get(candidate_id); нет -> пустой кортеж
        # TODO: pipeline.status(request_id) не равен STATUS_APPROVED -> пустой кортеж (ждём, отклонили или истекло)
        # TODO: иначе approver_id всех записей pipeline.explain(request_id).decisions, у которых
        #       decision == DECISION_APPROVE, без повторов, в порядке записей
        ...


def uses_judge_metrics(run: EvalRun, prefix: str = JUDGE_METRIC_PREFIX) -> bool:
    # TODO: True, если хотя бы у одного результата есть метрика, имя которой начинается с prefix
    ...


# --- Release gate ---------------------------------------------------------------------------------------------

class ReleaseGate:
    """Решает, можно ли выкатывать изменение. Само ничего не запускает и не меняет: чистая функция от доказательств."""

    def __init__(
        self,
        approvals: ApprovalSource | None = None,
        *,
        config: GateConfig | None = None,
        alias_policy: AliasPolicy | None = None,
        prompts: PromptRegistry | None = None,
    ) -> None:
        self.approvals = approvals
        self.config = config or GateConfig()
        self.alias_policy = alias_policy or AliasPolicy()
        self.prompts = prompts

    def evaluate(self, candidate: ReleaseCandidate, evidence: Evidence) -> GateDecision:
        # Все проверки выполняются ВСЕГДА (без досрочного выхода): в отчёте видны все причины сразу.
        # TODO: checks = версии, модель, промпт, регрессия, судья, hallucination (методы ниже, в этом порядке),
        #       затем одобрение; из _check_regression взять и GateCheck, и RegressionReport
        # TODO: статус: есть непройденная проверка, кроме одобрения -> DECISION_REJECTED;
        #       иначе одобрение не пройдено -> DECISION_PENDING; иначе DECISION_APPROVED
        # TODO: reasons — по строке f"{name}: {detail}" на каждую непройденную проверку, в порядке checks
        # TODO: вернуть GateDecision(candidate_id, status, tuple(checks), tuple(reasons), regression=отчёт)
        ...

    def _check_versions(self, candidate: ReleaseCandidate, evidence: Evidence) -> GateCheck:
        # Прогоны сделаны именно на тех версиях, которые меняем.
        # TODO: evidence.baseline_run.system.fingerprint() должен совпасть с candidate.before.fingerprint(),
        #       evidence.candidate_run.system.fingerprint() — с candidate.after.fingerprint()
        # TODO: GateCheck(CHECK_VERSIONS, passed, detail): при успехе detail пуст; при расхождении назвать,
        #       какой прогон («baseline» или «candidate») сделан на другой версии (можно оба)
        ...

    def _check_model(self, candidate: ReleaseCandidate) -> GateCheck:
        # TODO: config.enforce_pinned_model выключен -> GateCheck(CHECK_MODEL_PINNED, True, skipped=True)
        # TODO: alias_policy.is_alias(candidate.after.model) -> не пройдена, detail называет модель и слово «алиас»;
        #       иначе пройдена
        ...

    def _check_prompt(self, candidate: ReleaseCandidate) -> GateCheck:
        # TODO: реестра нет или CHANGE_PROMPT не среди candidate.changes -> GateCheck(CHECK_PROMPT_REGISTERED, True, skipped=True)
        # TODO: ссылка after.prompt_version без хэша (parse_ref -> пустой хэш) -> не пройдена
        #       («ссылка без хэша»); ссылку не удалось разобрать или prompts.resolve бросил RegistryError/ValueError -> не пройдена,
        #       detail = текст ошибки
        ...

    def _check_regression(self, evidence: Evidence) -> tuple[GateCheck, RegressionReport]:
        # TODO: report = compare_runs(baseline_run, candidate_run, list(cases), self.config.regression)
        # TODO: GateCheck(CHECK_REGRESSION, report.passed, detail): при отказе detail — сообщения причин
        #       (reason.message) через "; ", при успехе — пустой; вернуть (проверка, отчёт)
        ...

    def _check_judge(self, evidence: Evidence) -> GateCheck:
        # Судья нужен, только если в прогонах есть его метрики (имя начинается с config.judge_prefix).
        # TODO: ни в baseline, ни в candidate прогоне судейских метрик нет -> skipped=True, passed=True
        # TODO: evidence.judge is None -> не пройдена; judge.admitted False -> не пройдена (detail называет judge_label);
        #       active_judge_label непустой и не равен judge.judge_label -> не пройдена («допуск выдан другому судье»)
        ...

    def _check_hallucination(self, evidence: Evidence) -> GateCheck:
        # TODO: evidence.hallucination is None: require_hallucination -> не пройдена; иначе skipped=True
        # TODO: результат есть: passed = hallucination.passed; detail — reasons через "; "
        ...

    def _check_approval(self, candidate: ReleaseCandidate) -> GateCheck:
        # TODO: approvers = множество approved_by(candidate_id) (источника нет — пустое)
        # TODO: allow_self_approval выключено -> автора кандидата из множества убрать
        # TODO: passed = len(approvers) >= config.required_approvals; detail f"одобрений {n} из {required}",
        #       а если автор одобрил сам и его голос не засчитан — добавить к detail « (голос автора не считается)»
        ...


# --- Передача в канареечный rollout ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RolloutPlan:
    candidate_id: str
    experiment: Experiment          # канарейка курса 5 с первой ступенью
    stages: tuple[float, ...]
    control: SystemVersion
    treatment: SystemVersion
    changes: tuple[str, ...]


class RolloutStarter(Protocol):
    def start(self, plan: RolloutPlan) -> str:
        """Запускает канарейку, возвращает идентификатор rollout. Ошибку можно бросить любую."""
        ...


def build_rollout_plan(
    candidate: ReleaseCandidate,
    decision: GateDecision,
    *,
    stages: Sequence[float] = CANARY_STAGES,
) -> RolloutPlan:
    # TODO: decision.candidate_id != candidate.candidate_id -> ValueError
    # TODO: decision не одобрено -> GateRejectedError (в сообщении статус и причины)
    # TODO: stages: непусты, строго возрастают, все в (0, 1], последняя равна 1.0, иначе ValueError
    # TODO: поменялась модель (CHANGE_MODEL в changes): control_model/treatment_model = before.model/after.model;
    #       иначе у обеих групп модель одна, и метки — f"{model}#{fingerprint}" (fingerprint версии системы);
    #       приложение само сопоставляет метку варианту промпта/параметров
    # TODO: Experiment(name=f"release-{candidate_id}", salt=f"release:{candidate_id}", control_model, treatment_model,
    #       share=stages[0], kind=KIND_CANARY, description=изменения через ", ")
    # TODO: RolloutPlan(candidate_id, experiment, tuple(stages), candidate.before, candidate.after, candidate.changes)
    ...


# --- Журнал релизов -------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class ReleaseRecord:
    seq: int
    at: float
    event: str
    candidate_id: str
    share: float
    before: SystemVersion
    after: SystemVersion
    changes: tuple[str, ...]
    author: str
    rollout_id: str = ""
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq, "at": self.at, "event": self.event, "candidate_id": self.candidate_id,
            "share": self.share, "before": self.before.to_dict(), "after": self.after.to_dict(),
            "changes": list(self.changes), "author": self.author, "rollout_id": self.rollout_id, "note": self.note,
        }


@dataclass(frozen=True)
class ActiveCanary:
    candidate_id: str
    share: float
    before: SystemVersion
    after: SystemVersion
    changes: tuple[str, ...]


@dataclass(frozen=True)
class ActiveState:
    """Что обслуживало трафик в момент at: стабильная версия и идущие канарейки."""

    at: float
    stable: SystemVersion | None
    canaries: tuple[ActiveCanary, ...] = ()

    @property
    def versions(self) -> tuple[SystemVersion, ...]:
        stable = (self.stable,) if self.stable is not None else ()
        return stable + tuple(c.after for c in self.canaries)


class ReleaseLog:
    """Журнал выкаток: по нему регрессию привязывают к изменению, а алерт — к недавним релизам."""

    def __init__(self, initial: SystemVersion | None = None, *, clock: ClockFn = time.time) -> None:
        self._initial = initial
        self._clock = clock
        self._records: list[ReleaseRecord] = []

    @property
    def records(self) -> tuple[ReleaseRecord, ...]:
        return tuple(self._records)

    def check(self, event: str, candidate: ReleaseCandidate, *, share: float | None = None) -> float:
        # Проверяет событие и возвращает долю, с которой оно будет записано. Журнал не меняет.
        # Текущее состояние — _replay(None). Правила:
        # TODO: event не из EVENTS -> ValueError
        # TODO: EVENT_CANARY_START: канарейка этого кандидата уже идёт -> ReleaseLogError; стабильная версия известна и
        #       её fingerprint не равен candidate.before.fingerprint() -> ReleaseLogError («baseline устарел»);
        #       share None -> CANARY_STAGES[0]; share вне (0, 1] -> ValueError
        # TODO: EVENT_PROMOTE: канарейки нет -> ReleaseLogError; share обязателен и строго больше текущей, не больше 1.0,
        #       иначе ValueError
        # TODO: EVENT_FULL: канарейки нет -> ReleaseLogError; стабильная версия известна и её fingerprint не равен
        #       candidate.before.fingerprint() -> ReleaseLogError; доля 1.0
        # TODO: EVENT_ROLLBACK: канарейки нет -> ReleaseLogError; доля 0.0
        ...

    def append(
        self,
        event: str,
        candidate: ReleaseCandidate,
        *,
        share: float | None = None,
        rollout_id: str = "",
        note: str = "",
    ) -> ReleaseRecord:
        # TODO: value = self.check(...); at = self._clock()
        # TODO: at меньше времени последней записи -> ReleaseLogError («часы пошли назад»)
        # TODO: запись с seq = число записей + 1, changes = candidate.changes, author = candidate.author; сохранить и вернуть
        ...

    def _replay(self, t: float | None) -> ActiveState:
        # Воспроизводит журнал: t=None — все записи, иначе только с at <= t (запись в момент t уже действует).
        # TODO: stable в начале — initial из конструктора (None, если не задан)
        # TODO: CANARY_START и PROMOTE — канарейка кандидата с долей записи (заменяет прежнюю запись о нём);
        #       FULL — stable = after кандидата, канарейка снимается; ROLLBACK — канарейка снимается
        # TODO: ActiveState(at=t, stable, canaries в порядке запуска); при t=None поле at — время последней
        #       учтённой записи (нет записей — 0.0)
        ...

    def changes_between(self, t0: float, t1: float) -> tuple[ReleaseRecord, ...]:
        # Для контекста алерта (урок 5.5): что менялось в окне.
        # TODO: t1 < t0 -> ValueError
        # TODO: записи с t0 <= at <= t1 (границы включены) в порядке записи
        ...

    def active_at(self, t: float) -> ActiveState:
        # Какая версия обслуживала трафик в момент t (стабильная и идущие канарейки).
        return self._replay(t)


def release(
    candidate: ReleaseCandidate,
    decision: GateDecision,
    *,
    starter: RolloutStarter,
    log: ReleaseLog,
    note: str = "",
) -> ReleaseRecord:
    # TODO: plan = build_rollout_plan(candidate, decision) (отказ gate -> GateRejectedError, ничего не запущено)
    # TODO: log.check(EVENT_CANARY_START, candidate, share=plan.stages[0]) — ДО запуска: если журнал не примет событие,
    #       канарейка не стартует
    # TODO: rollout_id = starter.start(plan); исключение starter не перехватывать (журнал при этом остаётся пустым)
    # TODO: вернуть log.append(EVENT_CANARY_START, candidate, share=plan.stages[0], rollout_id=rollout_id, note=note)
    ...
