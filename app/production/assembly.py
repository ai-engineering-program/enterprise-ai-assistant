from __future__ import annotations

import copy
import math
import os
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

from app.production.contracts import (
    DEFAULT_CONTRACTS,
    LAYER_AGENT,
    LAYER_CONTEXT,
    LAYER_GATEWAY,
    LAYER_GENERATION,
    LAYER_RETRIEVAL,
    LAYER_ROUTING,
    LAYERS,
    ContractGuard,
    Layer,
    LayerContract,
    LayerOutput,
    RequestContext,
)
from app.reliability.vtime import ClockFn

__all__ = [
    "PROFILE_DEV",
    "PROFILE_STAGING",
    "PROFILE_PROD",
    "PROFILE_OFFLINE",
    "PROFILES",
    "FLAGS",
    "TIMEOUT_KEYS",
    "TIMEOUT_MARGIN_S",
    "RETRY_MULTIPLIER_LIMIT",
    "KNOWN_MODELS",
    "LOCAL_MODELS",
    "FLAG_DEPENDENCIES",
    "FLAG_CONFLICTS",
    "ALLOWED_PROFILE_DIFFS",
    "SEVERITY_ERROR",
    "SEVERITY_WARNING",
    "ISSUE_UNKNOWN_KEY",
    "ISSUE_MISSING_KEY",
    "ISSUE_BAD_TYPE",
    "ISSUE_TIMEOUT_INVALID",
    "ISSUE_TIMEOUT_HIERARCHY",
    "ISSUE_TIMEOUT_SUM",
    "ISSUE_BUDGET_INVALID",
    "ISSUE_BUDGET_HIERARCHY",
    "ISSUE_RETRY_INVALID",
    "ISSUE_RETRY_OWNER",
    "ISSUE_RETRY_LIMIT",
    "ISSUE_RETRY_CASCADE",
    "ISSUE_FLAG_DEPENDENCY",
    "ISSUE_FLAG_CONFLICT",
    "ISSUE_UNKNOWN_MODEL",
    "ISSUE_OFFLINE_EXTERNAL",
    "ISSUE_PROFILE_MISSING",
    "ISSUE_UNKNOWN_PROFILE",
    "ISSUE_FLAG_NOT_STAGED",
    "ISSUE_PROFILE_DRIFT",
    "ENV_PROFILE",
    "ENV_CONFIG",
    "DEFAULT_CONFIG",
    "INCIDENT_CONFIG",
    "ConfigError",
    "ConfigInvalid",
    "Issue",
    "Timeouts",
    "Budgets",
    "RetryPolicy",
    "ModelsSettings",
    "Settings",
    "LayerSettings",
    "ConfiguredLayer",
    "Assembly",
    "LayerFactory",
    "deep_merge",
    "resolve_profile",
    "flatten",
    "check_structure",
    "orphan_work_s",
    "validate_timeouts",
    "validate_budgets",
    "retry_multiplier",
    "validate_retries",
    "validate_flags",
    "validate_profile",
    "validate_profile_conflicts",
    "validate_config",
    "parse_settings",
    "load_config",
    "enabled_layers",
    "layer_settings",
    "derive_contracts",
    "build_system",
    "install_assembly",
    "assembly_from_env",
]

# --- профили, флаги, пороги ---------------------------------------------------------------------------------
PROFILE_DEV = "dev"
PROFILE_STAGING = "staging"
PROFILE_PROD = "prod"
PROFILE_OFFLINE = "offline"      # закрытый контур: только локальные модели, ни одного вызова за периметр
PROFILES = (PROFILE_DEV, PROFILE_STAGING, PROFILE_PROD, PROFILE_OFFLINE)

FLAGS = ("rag", "agents", "hitl", "response_cache", "semantic_cache", "cloud_fallback", "local_fallback")

TIMEOUT_KEYS = ("api_s", "routing_s", "retrieval_s", "llm_s", "agent_step_s")
TIMEOUT_MARGIN_S = 1.0           # внешний таймаут должен быть больше внутреннего минимум на столько секунд
RETRY_MULTIPLIER_LIMIT = 4       # больше стольких вызовов провайдера на один запрос в худшем случае нельзя

# Имена моделей из app/routing/models.yaml и app/structured/structured_capabilities.yaml (в боевой системе
# список берётся из реестра, а не из константы).
KNOWN_MODELS = ("strong-default", "mid-domestic", "small-local")
LOCAL_MODELS = ("small-local",)

# Флаг -> флаги, без которых он включаться не должен.
FLAG_DEPENDENCIES: Mapping[str, tuple[str, ...]] = {
    "agents": ("rag", "hitl"),
    "semantic_cache": (),
}
# Пары флагов, которые нельзя включать вместе (ADR 0003: единый кэш ответов).
FLAG_CONFLICTS: tuple[tuple[str, str], ...] = (("response_cache", "semantic_cache"),)

# Что вправе отличаться между staging и prod: ёмкость и доля сэмплируемых трейсов. Всё остальное — дрейф.
ALLOWED_PROFILE_DIFFS = frozenset({"limits.max_concurrent", "observability.trace_sample_rate"})

SEVERITY_ERROR = "error"
SEVERITY_WARNING = "warning"

ISSUE_UNKNOWN_KEY = "unknown_key"
ISSUE_MISSING_KEY = "missing_key"
ISSUE_BAD_TYPE = "bad_type"
ISSUE_TIMEOUT_INVALID = "timeout_invalid"
ISSUE_TIMEOUT_HIERARCHY = "timeout_hierarchy"
ISSUE_TIMEOUT_SUM = "timeout_sum"
ISSUE_BUDGET_INVALID = "budget_invalid"
ISSUE_BUDGET_HIERARCHY = "budget_hierarchy"
ISSUE_RETRY_INVALID = "retry_invalid"
ISSUE_RETRY_OWNER = "retry_owner"
ISSUE_RETRY_LIMIT = "retry_limit"
ISSUE_RETRY_CASCADE = "retry_cascade"
ISSUE_FLAG_DEPENDENCY = "flag_dependency"
ISSUE_FLAG_CONFLICT = "flag_conflict"
ISSUE_UNKNOWN_MODEL = "unknown_model"
ISSUE_OFFLINE_EXTERNAL = "offline_external"
ISSUE_PROFILE_MISSING = "profile_missing"
ISSUE_UNKNOWN_PROFILE = "unknown_profile"
ISSUE_FLAG_NOT_STAGED = "flag_not_staged"
ISSUE_PROFILE_DRIFT = "profile_drift"

ENV_PROFILE = "ASSEMBLY_PROFILE"   # имя профиля; не задана — сборка в app/main.py не включается
ENV_CONFIG = "ASSEMBLY_CONFIG"     # путь к YAML-конфигурации; не задана — DEFAULT_CONFIG

# --- конфигурация по умолчанию и конфигурация инцидента --------------------------------------------------------
DEFAULT_CONFIG: dict[str, Any] = {
    "version": "cfg-2026-12-01",
    "base": {
        "external_allowed": True,
        "timeouts": {"api_s": 30.0, "routing_s": 2.0, "retrieval_s": 5.0, "llm_s": 20.0, "agent_step_s": 25.0},
        "budgets": {"tokens": 6000, "money_rub": 8.0, "agent_tokens": 3000, "agent_money_rub": 4.0},
        "retries": {
            "gateway": {"attempts": 1},
            "routing": {"attempts": 1},
            "generation": {"attempts": 3, "budget_id": "request"},
            "agent": {"attempts": 1},
        },
        "flags": {
            "rag": True,
            "agents": True,
            "hitl": True,
            "response_cache": True,
            "semantic_cache": False,
            "cloud_fallback": True,
            "local_fallback": True,
        },
        "models": {"primary": "strong-default", "fallback": "mid-domestic", "local": "small-local"},
        "limits": {"max_concurrent": 64},
        "observability": {"trace_sample_rate": 0.1},
    },
    "profiles": {
        "dev": {
            "flags": {"hitl": False, "agents": False, "cloud_fallback": False},
            "limits": {"max_concurrent": 4},
            "observability": {"trace_sample_rate": 1.0},
        },
        "staging": {
            "limits": {"max_concurrent": 16},
            "observability": {"trace_sample_rate": 1.0},
        },
        "prod": {},
        "offline": {
            "external_allowed": False,
            "timeouts": {"retrieval_s": 4.0, "llm_s": 22.0, "agent_step_s": 26.0},
            "flags": {"cloud_fallback": False},
            "models": {"primary": "small-local", "fallback": "small-local", "local": "small-local"},
            "limits": {"max_concurrent": 8},
        },
    },
}

# Конфигурация инцидента: staging за неделю до game day. Таймауты api 30 < шаг агента 45 < LLM 60, три слоя
# повторяют вызов по три раза без общего бюджета (27 вызовов), бюджет агента больше бюджета запроса,
# включены оба кэша, hitl выключен при включённых агентах; offline «забыли» закрыть от внешних вызовов.
INCIDENT_CONFIG: dict[str, Any] = {
    "version": "cfg-staging-504",
    "base": copy.deepcopy(DEFAULT_CONFIG["base"]),
    "profiles": {
        "dev": {"flags": {"hitl": False, "agents": False, "cloud_fallback": False}},
        "staging": {
            "timeouts": {"api_s": 30.0, "agent_step_s": 45.0, "llm_s": 60.0},
            "budgets": {"agent_tokens": 9000},
            "retries": {
                "gateway": {"attempts": 3},
                "routing": {"attempts": 3},
                "generation": {"attempts": 3, "budget_id": ""},
            },
            "flags": {"hitl": False, "semantic_cache": True},
            "limits": {"max_concurrent": 16},
            "observability": {"trace_sample_rate": 1.0},
        },
        "prod": {},
        "offline": {
            "models": {"primary": "small-local", "fallback": "mid-domestic", "local": "small-local"},
        },
    },
}


# --- исключения и результат проверки -----------------------------------------------------------------------------
class ConfigError(ValueError):
    """Конфигурацию нельзя разобрать или применить (неизвестный профиль, слой с чужим именем)."""


class ConfigInvalid(ConfigError):
    """Валидатор нашёл ошибки: систему с такой конфигурацией собирать нельзя."""

    def __init__(self, issues: list[Issue]) -> None:
        self.issues = tuple(issues)
        lines = [f"{i.profile}:{i.path} [{i.code}] {i.message}" for i in self.issues]
        super().__init__("конфигурация не прошла проверку:\n" + "\n".join(lines))


@dataclass(frozen=True)
class Issue:
    severity: str      # SEVERITY_ERROR блокирует сборку, SEVERITY_WARNING — нет
    code: str          # ISSUE_*
    profile: str       # профиль, к которому относится замечание
    path: str          # точечный путь в настройках: "timeouts.llm_s", "retries", "flags.agents"
    message: str       # объяснение для человека

    @property
    def is_error(self) -> bool:
        return self.severity == SEVERITY_ERROR


# --- настройки: типизированный вид конфигурации ------------------------------------------------------------------
@dataclass(frozen=True)
class Timeouts:
    api_s: float
    routing_s: float
    retrieval_s: float
    llm_s: float
    agent_step_s: float


@dataclass(frozen=True)
class Budgets:
    tokens: int
    money_rub: float
    agent_tokens: int
    agent_money_rub: float


@dataclass(frozen=True)
class RetryPolicy:
    attempts: int = 1          # общее число попыток, включая первую
    budget_id: str = ""        # общий бюджет повторов: слои с одним budget_id делят попытки


@dataclass(frozen=True)
class ModelsSettings:
    primary: str
    fallback: str
    local: str


@dataclass(frozen=True)
class Settings:
    profile: str
    version: str
    external_allowed: bool
    timeouts: Timeouts
    budgets: Budgets
    retries: Mapping[str, RetryPolicy]
    flags: Mapping[str, bool]
    models: ModelsSettings
    max_concurrent: int
    trace_sample_rate: float

    def flag(self, name: str) -> bool:
        return bool(self.flags.get(name, False))


@dataclass(frozen=True)
class LayerSettings:
    """Всё, что нужно одному слою. Слой получает ТОЛЬКО это и сам конфигурацию не читает."""

    layer: str
    timeout_s: float | None
    attempts: int
    budget_id: str
    config_version: str
    external_allowed: bool


class ConfiguredLayer:
    """Слой-заглушка: возвращает payload и ставит версию конфигурации. Реальные слои курсов 1-10 подключаются фабриками."""

    def __init__(self, settings: LayerSettings) -> None:
        self.settings = settings
        self.name = settings.layer

    def handle(self, ctx: RequestContext, payload: Any) -> LayerOutput:
        return LayerOutput(payload=payload, config_version=self.settings.config_version)


LayerFactory = Callable[[LayerSettings], Layer]


@dataclass(frozen=True)
class Assembly:
    profile: str
    settings: Settings
    layers: Mapping[str, Layer]
    contracts: Mapping[str, LayerContract]
    guard: ContractGuard
    warnings: tuple[Issue, ...] = ()

    def layer(self, name: str) -> Layer:
        try:
            return self.layers[name]
        except KeyError:
            raise KeyError(f"слой {name!r} не включён в профиль {self.profile!r}") from None

    def describe(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "config_version": self.settings.version,
            "layers": list(self.layers),
            "flags": {name: self.settings.flag(name) for name in FLAGS},
            "timeouts": asdict(self.settings.timeouts),
            "warnings": [w.message for w in self.warnings],
        }


# --- слияние профилей -----------------------------------------------------------------------------------------------
def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    # TODO: вернуть НОВЫЙ словарь: копия base, поверх которой наложен override.
    #       Если по ключу в обоих словарях лежат словари (Mapping) - слить рекурсивно; иначе значение из override
    #       заменяет значение из base целиком (в том числе списки). Ни base, ни override не менять, и результат
    #       не должен делить с ними вложенные изменяемые объекты (copy.deepcopy)
    ...


def resolve_profile(config: Mapping[str, Any], profile: str) -> dict[str, Any]:
    # TODO: профиль из config["profiles"] наложить на config["base"] через deep_merge (base может отсутствовать, профиль может быть
    #       пустым или None). Профиля нет в config["profiles"] -> ConfigError с именем профиля
    ...


def flatten(mapping: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in mapping.items():
        path = f"{prefix}{key}"
        if isinstance(value, Mapping):
            flat.update(flatten(value, path + "."))
        else:
            flat[path] = value
    return flat


# --- структура настроек (готовый код) ---------------------------------------------------------------------------------
_SETTING_KEYS = ("external_allowed", "timeouts", "budgets", "retries", "flags", "models", "limits", "observability")
_FIXED_SECTIONS: dict[str, dict[str, str]] = {
    "timeouts": {key: "number" for key in TIMEOUT_KEYS},
    "budgets": {"tokens": "int", "money_rub": "number", "agent_tokens": "int", "agent_money_rub": "number"},
    "models": {"primary": "str", "fallback": "str", "local": "str"},
    "limits": {"max_concurrent": "int"},
    "observability": {"trace_sample_rate": "number"},
}


def _type_ok(value: Any, kind: str) -> bool:
    if kind == "bool":
        return isinstance(value, bool)
    if kind == "str":
        return isinstance(value, str)
    if isinstance(value, bool):
        return False
    if kind == "int":
        return isinstance(value, int)
    return isinstance(value, (int, float))


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def check_structure(merged: Mapping[str, Any], profile: str) -> list[Issue]:
    """Опечатки и типы: неизвестные и пропущенные ключи, значения не того типа. Валидаторы ниже зовут её первой."""
    issues: list[Issue] = []

    def err(code: str, path: str, message: str) -> None:
        issues.append(Issue(SEVERITY_ERROR, code, profile, path, message))

    for key in merged:
        if key not in _SETTING_KEYS:
            err(ISSUE_UNKNOWN_KEY, key, f"неизвестная секция {key!r}; допустимы {list(_SETTING_KEYS)}")
    for key in _SETTING_KEYS:
        if key == "external_allowed":
            if key not in merged:
                err(ISSUE_MISSING_KEY, key, "не задан external_allowed")
            elif not _type_ok(merged[key], "bool"):
                err(ISSUE_BAD_TYPE, key, "external_allowed должен быть true или false")
        elif key in ("retries", "flags"):
            _check_open_section(merged.get(key), key, err)
        else:
            _check_fixed_section(merged.get(key), key, err)
    return issues


def _check_fixed_section(section: Any, name: str, err: Callable[[str, str, str], None]) -> None:
    if section is None:
        err(ISSUE_MISSING_KEY, name, f"нет секции {name}")
        return
    if not isinstance(section, Mapping):
        err(ISSUE_BAD_TYPE, name, f"секция {name} должна быть словарём")
        return
    spec = _FIXED_SECTIONS[name]
    for key in section:
        if key not in spec:
            err(ISSUE_UNKNOWN_KEY, f"{name}.{key}", f"неизвестный ключ {key!r}; допустимы {list(spec)}")
    for key, kind in spec.items():
        if key not in section:
            err(ISSUE_MISSING_KEY, f"{name}.{key}", f"не задан {name}.{key}")
        elif not _type_ok(section[key], kind):
            err(ISSUE_BAD_TYPE, f"{name}.{key}", f"{name}.{key}: ожидается {kind}, получено {section[key]!r}")


def _check_open_section(section: Any, name: str, err: Callable[[str, str, str], None]) -> None:
    if section is None:
        return
    if not isinstance(section, Mapping):
        err(ISSUE_BAD_TYPE, name, f"секция {name} должна быть словарём")
        return
    if name == "flags":
        for key, value in section.items():
            if key not in FLAGS:
                err(ISSUE_UNKNOWN_KEY, f"flags.{key}", f"неизвестный флаг {key!r}; допустимы {list(FLAGS)}")
            elif not _type_ok(value, "bool"):
                err(ISSUE_BAD_TYPE, f"flags.{key}", f"флаг {key} должен быть true или false")
        return
    for layer, entry in section.items():
        if layer not in LAYERS:
            err(ISSUE_UNKNOWN_KEY, f"retries.{layer}", f"неизвестный слой {layer!r}; допустимы {list(LAYERS)}")
            continue
        if not isinstance(entry, Mapping):
            err(ISSUE_BAD_TYPE, f"retries.{layer}", "политика повторов должна быть словарём")
            continue
        for key in entry:
            if key not in ("attempts", "budget_id"):
                err(ISSUE_UNKNOWN_KEY, f"retries.{layer}.{key}", f"неизвестный ключ {key!r}")
        if "attempts" not in entry:
            err(ISSUE_MISSING_KEY, f"retries.{layer}.attempts", "не задано число попыток")
        elif not _type_ok(entry["attempts"], "int"):
            err(ISSUE_BAD_TYPE, f"retries.{layer}.attempts", "attempts должно быть целым числом")
        if "budget_id" in entry and not _type_ok(entry["budget_id"], "str"):
            err(ISSUE_BAD_TYPE, f"retries.{layer}.budget_id", "budget_id должен быть строкой")


# --- валидаторы (ссылки на ISSUE_* и пороги выше) -------------------------------------------------------------------
def orphan_work_s(merged: Mapping[str, Any]) -> float:
    # TODO: сколько секунд система продолжает работать после того, как клиент уже получил 504 по api_s.
    #       Самая долгая внутренняя работа - max(llm_s, agent_step_s); результат max(0.0, она - api_s).
    #       Для иерархии без нарушений результат 0.0
    ...


def validate_timeouts(merged: Mapping[str, Any], profile: str) -> list[Issue]:
    # TODO: 1. Каждый из TIMEOUT_KEYS должен быть конечным положительным числом (_finite). Иначе Issue(SEVERITY_ERROR,
    #          ISSUE_TIMEOUT_INVALID, profile, "timeouts.<ключ>", ...); если такие есть - вернуть их и дальше не проверять.
    #       2. Иерархия: для пар (внешний, внутренний) в порядке (api_s, agent_step_s), (agent_step_s, llm_s), (api_s, routing_s),
    #          (api_s, retrieval_s): если внешний - внутренний < TIMEOUT_MARGIN_S -> ошибка ISSUE_TIMEOUT_HIERARCHY,
    #          path = "timeouts.<внутренний>".
    #       3. Цепочка: если routing_s + retrieval_s + llm_s > api_s - TIMEOUT_MARGIN_S -> ПРЕДУПРЕЖДЕНИЕ
    #          (SEVERITY_WARNING) ISSUE_TIMEOUT_SUM, path = "timeouts.api_s".
    #       Текст message - любой, но осмысленный (в нём должны быть значения)
    ...


def validate_budgets(merged: Mapping[str, Any], profile: str) -> list[Issue]:
    # TODO: 1. tokens, money_rub, agent_tokens, agent_money_rub - конечные положительные числа, иначе ошибка
    #          ISSUE_BUDGET_INVALID с path "budgets.<ключ>"; при таких ошибках вернуть их и дальше не проверять.
    #       2. Бюджет агента не больше бюджета запроса: agent_tokens > tokens и agent_money_rub > money_rub - ошибка
    #          ISSUE_BUDGET_HIERARCHY, path "budgets.agent_tokens" / "budgets.agent_money_rub" 
    ...


def retry_multiplier(retries: Mapping[str, Any]) -> int:
    # TODO: во сколько раз повторы слоёв умножают число вызовов провайдера на один запрос в худшем случае.
    #       retries - слой -> {"attempts": int, "budget_id": str (необязательно)}. Слои без budget_id (или с пустым)
    #       дают каждый свой множитель attempts. Слои с одним непустым budget_id делят бюджет: вся группа даёт ОДИН
    #       множитель - максимум attempts в группе. Ответ - произведение множителей; пустой словарь -> 1
    ...


def validate_retries(merged: Mapping[str, Any], profile: str,
                     contracts: Mapping[str, LayerContract] = DEFAULT_CONTRACTS) -> list[Issue]:
    # TODO: retries = merged.get("retries") or {}; слои обходить в порядке LAYERS.
    #       1. attempts < 1 -> ошибка ISSUE_RETRY_INVALID, path "retries.<слой>.attempts"; при таких ошибках вернуть их и закончить.
    #       2. allowed = contracts[слой].max_retries (слоя нет в contracts -> 0). Если attempts - 1 > allowed -> ошибка:
    #          ISSUE_RETRY_OWNER, если allowed == 0 (слой вообще не вправе повторять), иначе ISSUE_RETRY_LIMIT. path тот же.
    #       3. retry_multiplier(retries) > RETRY_MULTIPLIER_LIMIT -> ошибка ISSUE_RETRY_CASCADE, path "retries" 
    ...


def validate_flags(merged: Mapping[str, Any], profile: str, known_models: tuple[str, ...] = KNOWN_MODELS) -> list[Issue]:
    # TODO: flags = merged.get("flags") or {}; "включён" = flags.get(имя, False). Ошибки (SEVERITY_ERROR):
    #       1. FLAG_DEPENDENCIES: флаг включён, а требуемый выключен -> ISSUE_FLAG_DEPENDENCY, path "flags.<флаг>".
    #       2. cloud_fallback включён при merged["external_allowed"] == False -> ISSUE_FLAG_DEPENDENCY, path "flags.cloud_fallback".
    #       3. FLAG_CONFLICTS: оба флага пары включены -> ISSUE_FLAG_CONFLICT, path "flags.<второй флаг пары>".
    #       4. Каждое значение merged["models"] должно быть в known_models, иначе ISSUE_UNKNOWN_MODEL, path "models.<роль>".
    #       5. Только для profile == PROFILE_OFFLINE: external_allowed == True -> ISSUE_OFFLINE_EXTERNAL, path "external_allowed";
    #          известная модель не из LOCAL_MODELS -> ISSUE_OFFLINE_EXTERNAL, path "models.<роль>" (неизвестную модель
    #          второй раз не ругать)
    ...


def _sort(issues: list[Issue]) -> list[Issue]:
    return sorted(issues, key=lambda i: (i.profile, i.path, i.code, i.message))


def validate_profile(merged: Mapping[str, Any], profile: str, *, known_models: tuple[str, ...] = KNOWN_MODELS,
                     contracts: Mapping[str, LayerContract] = DEFAULT_CONTRACTS) -> list[Issue]:
    issues = check_structure(merged, profile)
    if issues:
        return _sort(issues)
    issues += validate_timeouts(merged, profile)
    issues += validate_budgets(merged, profile)
    issues += validate_retries(merged, profile, contracts)
    issues += validate_flags(merged, profile, known_models)
    return _sort(issues)


def validate_profile_conflicts(profiles: Mapping[str, Mapping[str, Any]]) -> list[Issue]:
    # TODO: profiles - профиль -> уже слитые настройки. Результат отсортируйте через _sort.
    #       1. Для каждого имени из PROFILES, которого нет в profiles: ошибка ISSUE_PROFILE_MISSING, profile=имя, path "profiles.<имя>".
    #       2. Для каждого имени, которого нет в PROFILES: ошибка ISSUE_UNKNOWN_PROFILE, profile=имя, path "profiles.<имя>".
    #       3. Если есть и staging, и prod (дальше везде profile=PROFILE_PROD):
    #          а) флаг (из FLAGS) включён в prod и не включён в staging -> ошибка ISSUE_FLAG_NOT_STAGED, path "flags.<флаг>";
    #          б) дрейф: возьмите flatten(staging) и flatten(prod); для каждого пути из объединения (по алфавиту), которого нет в
    #             ALLOWED_PROFILE_DIFFS и который не попал в пункт а), при flat_s.get(path) != flat_p.get(path) -
    #             ПРЕДУПРЕЖДЕНИЕ ISSUE_PROFILE_DRIFT с этим path
    ...


def validate_config(config: Mapping[str, Any], *, known_models: tuple[str, ...] = KNOWN_MODELS,
                    contracts: Mapping[str, LayerContract] = DEFAULT_CONTRACTS) -> list[Issue]:
    issues: list[Issue] = []
    for key in config:
        if key not in ("version", "base", "profiles"):
            issues.append(Issue(SEVERITY_ERROR, ISSUE_UNKNOWN_KEY, "-", key, f"неизвестный ключ верхнего уровня {key!r}"))
    if not config.get("version"):
        issues.append(Issue(SEVERITY_ERROR, ISSUE_MISSING_KEY, "-", "version", "не задана версия конфигурации"))
    merged: dict[str, dict[str, Any]] = {}
    for name in (config.get("profiles") or {}):
        merged[name] = resolve_profile(config, name)
        issues += validate_profile(merged[name], name, known_models=known_models, contracts=contracts)
    issues += validate_profile_conflicts(merged)
    return _sort(issues)


# --- сборка системы -------------------------------------------------------------------------------------------------
def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: ожидался словарь верхнего уровня")
    return data


def parse_settings(merged: Mapping[str, Any], profile: str, version: str) -> Settings:
    retries = {layer: RetryPolicy(int(e["attempts"]), e.get("budget_id") or "") for layer, e in (merged.get("retries") or {}).items()}
    flags = {name: bool((merged.get("flags") or {}).get(name, False)) for name in FLAGS}
    return Settings(
        profile=profile,
        version=version,
        external_allowed=merged["external_allowed"],
        timeouts=Timeouts(**{k: float(merged["timeouts"][k]) for k in TIMEOUT_KEYS}),
        budgets=Budgets(int(merged["budgets"]["tokens"]), float(merged["budgets"]["money_rub"]),
                        int(merged["budgets"]["agent_tokens"]), float(merged["budgets"]["agent_money_rub"])),
        retries=retries,
        flags=flags,
        models=ModelsSettings(**merged["models"]),
        max_concurrent=int(merged["limits"]["max_concurrent"]),
        trace_sample_rate=float(merged["observability"]["trace_sample_rate"]),
    )


_LAYER_TIMEOUT_KEY: dict[str, str | None] = {
    LAYER_GATEWAY: "api_s",
    LAYER_ROUTING: "routing_s",
    LAYER_RETRIEVAL: "retrieval_s",
    LAYER_CONTEXT: None,
    LAYER_GENERATION: "llm_s",
    LAYER_AGENT: "agent_step_s",
}


def enabled_layers(flags: Mapping[str, bool]) -> tuple[str, ...]:
    # TODO: слои из LAYERS в их порядке; retrieval - только при включённом флаге rag, agent - только при включённом agents.
    #       Остальные слои (gateway, routing, context, generation) включены всегда
    ...


def layer_settings(settings: Settings, layer: str) -> LayerSettings:
    # TODO: слоя нет в LAYERS -> ConfigError. Иначе LayerSettings:
    #       timeout_s - значение таймаута слоя из settings.timeouts по таблице _LAYER_TIMEOUT_KEY (None, если у слоя таймаута нет);
    #       attempts и budget_id - из settings.retries[layer] (слоя нет - RetryPolicy() по умолчанию);
    #       config_version - settings.version; external_allowed - settings.external_allowed
    ...


def derive_contracts(settings: Settings, contracts: Mapping[str, LayerContract] = DEFAULT_CONTRACTS) -> dict[str, LayerContract]:
    # TODO: для каждого слоя из enabled_layers(settings.flags) взять контракт base = contracts[layer] и вернуть словарь слой -> контракт,
    #       который только СУЖАЕТ базовый (dataclasses.replace):
    #       max_retries: если у базового контракта max_retries > 0, то min(base.max_retries, attempts - 1), где attempts из settings.retries
    #       (нет записи - 1 попытка); иначе без изменений.
    #       may_call_external: base.may_call_external и settings.external_allowed
    ...


def build_system(
    config: Mapping[str, Any],
    profile: str,
    *,
    clock: ClockFn,
    factories: Mapping[str, LayerFactory] | None = None,
    known_models: tuple[str, ...] = KNOWN_MODELS,
    contracts: Mapping[str, LayerContract] = DEFAULT_CONTRACTS,
) -> Assembly:
    # TODO: 1. merged = resolve_profile(config, profile); issues = validate_profile(merged, profile, known_models=..., contracts=...).
    #       2. Если среди issues есть ошибки (is_error) - ConfigInvalid(только ошибки); предупреждения сборку не блокируют.
    #       3. settings = parse_settings(merged, profile, str(config.get("version", ""))).
    #       4. Для каждого слоя из enabled_layers(settings.flags): фабрика = factories.get(слой, ConfiguredLayer); слой = фабрика(layer_settings(...)).
    #          Имя созданного слоя (атрибут name) не совпало с ожидаемым -> ConfigError. Слои хранить в порядке LAYERS.
    #       5. contracts_ = derive_contracts(settings, contracts); guard = ContractGuard(clock, contracts_).
    #       6. Вернуть Assembly(profile, settings, layers, contracts_, guard, warnings=(предупреждения из issues)).
    #       Конфигурацию слои сами не читают: фабрика получает только LayerSettings
    ...


def install_assembly(app: Any, assembly: Assembly) -> None:
    # TODO: 1. Сохранить сборку в app.state.assembly.
    #       2. Зарегистрировать GET /system/config (app.add_api_route), который возвращает assembly.describe()
    ...


def assembly_from_env(environ: Mapping[str, str] | None = None, *, clock: ClockFn = time.monotonic) -> Assembly | None:
    # TODO: environ - словарь переменных окружения (None - os.environ). Профиль в ENV_PROFILE; нет или пустой -> вернуть None
    #       (сборка не включена, приложение работает как раньше). Конфигурация: путь в ENV_CONFIG -> load_config(путь), иначе DEFAULT_CONFIG.
    #       Вернуть build_system(config, профиль, clock=clock)
    ...
