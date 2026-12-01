from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

import httpx

from app.llm.backend import (
    HEALTH_DOWN,
    Completion,
    GenerationParams,
    HealthStatus,
    InferenceBackend,
    OpenAICompatBackend,
)
from app.llm.vllm import VllmBackend, vllm_options
from app.reliability.circuit_breaker import breaker_key
from app.reliability.degradation import (
    LEVEL_LOCAL,
    MIN_STEP_S,
    DegradationLadder,
    Step,
    model_step,
)
from app.reliability.vtime import ClockFn

__all__ = [
    "DEFAULT_PRIORITY",
    "DEFAULT_HEALTH_TTL_S",
    "DEFAULT_LOCAL_NOTICE",
    "SKIP_BACKEND_UNHEALTHY",
    "ConfigError",
    "UnknownBackendError",
    "UnknownModelError",
    "NoHealthyBackendError",
    "BackendSpec",
    "HealthRecord",
    "BackendFactory",
    "BackendTextProvider",
    "vllm_factory",
    "openai_compat_factory",
    "default_factories",
    "parse_config",
    "InferenceRegistry",
]

DEFAULT_PRIORITY = 100
DEFAULT_HEALTH_TTL_S = 30.0
DEFAULT_LOCAL_NOTICE = "Ответ подготовлен локальной моделью: формулировки могут быть проще обычных."
SKIP_BACKEND_UNHEALTHY = "backend_unhealthy"  # код пропуска ступени в лестнице деградации

# Допустимые ключи описания одного бэкенда в конфигурации (name берётся из ключа словаря или поля name).
_ENTRY_KEYS = frozenset(
    {"kind", "model", "base_url", "profile", "aliases", "priority", "enabled", "personal_data_ok", "classes", "notice", "options"}
)


# ---------------------------------------------------------------- ошибки (готово)


class ConfigError(ValueError):
    """Ошибка конфигурации реестра: опечатка в ключе, неизвестный kind, повтор имени."""


class UnknownBackendError(LookupError):
    """Нет бэкенда с таким именем."""


class UnknownModelError(LookupError):
    """Ни один бэкенд (включая отключённые) не обслуживает такую модель."""


class NoHealthyBackendError(RuntimeError):
    """Бэкенды для модели есть, но все отключены или недоступны."""

    def __init__(self, model: str, tried: Sequence[str] = ()) -> None:
        super().__init__(f"нет доступного бэкенда для модели {model!r}")
        self.model = model
        self.tried = tuple(tried)


# ---------------------------------------------------------------- описание бэкенда


@dataclass(frozen=True)
class BackendSpec:
    name: str                              # уникальное имя экземпляра сервера: "vllm-a100"
    kind: str                              # какая фабрика строит адаптер: "vllm", "openai_compat", позже "ollama", "llamacpp"
    model: str                             # имя модели на сервере (served model name)
    base_url: str = "http://localhost:8000"
    profile: str | None = None             # имя профиля маршрутизации из model_profiles.yaml: "small-local"
    aliases: tuple[str, ...] = ()          # другие имена, по которым выбирают этот бэкенд
    priority: int = DEFAULT_PRIORITY       # меньше — раньше
    enabled: bool = True
    personal_data_ok: bool = False         # можно ли отправлять персональные данные (локальный контур — решение конфигурации)
    classes: tuple[str, ...] | None = None  # какие классы запросов (simple/medium/complex) берёт ступень; None — любые
    notice: str = ""                       # пометка для пользователя; пусто — DEFAULT_LOCAL_NOTICE
    options: Mapping[str, Any] = field(default_factory=dict)  # kwargs для фабрики: таймауты, quantization, load_policy

    def __post_init__(self) -> None:
        # TODO: name, kind, model — непустые строки, иначе ConfigError
        # TODO: ключ breaker'а должен строиться: breaker_key(self.name, self.model); ValueError -> ConfigError
        #       (двоеточие и пробелы в имени недопустимы)
        # TODO: priority — int, но не bool; aliases — не строка и все элементы непустые строки; иначе ConfigError
        # TODO: через object.__setattr__: aliases -> tuple, classes (если не None и не строка) -> tuple,
        #       options -> MappingProxyType(копия словаря)
        ...

    @property
    def models(self) -> tuple[str, ...]:
        # TODO: все имена, по которым выбирают бэкенд: model, затем profile (если задан), затем aliases; без повторов, порядок сохранить
        ...

    @property
    def breaker_key(self) -> str:
        # TODO: ключ circuit breaker этого сервера: breaker_key(self.name, self.model) -> "vllm-a100:qwen2.5-7b-instruct"
        #       (провайдер — имя СЕРВЕРА: у двух серверов с одной моделью состояния breaker независимы)
        ...

    def serves(self, model: str) -> bool:
        # TODO: model входит в self.models
        ...


@dataclass(frozen=True)
class HealthRecord:
    status: HealthStatus
    checked_at: float


# ---------------------------------------------------------------- конфигурация


def _entry_to_spec(name: str, entry: Any) -> BackendSpec:
    # TODO: entry не Mapping -> ConfigError; ключи вне _ENTRY_KEYS -> ConfigError с их списком (опечатки ловим сразу);
    #       нет kind или model -> ConfigError
    # TODO: aliases: строка -> (строка,), список -> tuple; classes: список -> tuple; options должен быть Mapping (иначе ConfigError)
    # TODO: BackendSpec(name=name, **поля)
    ...


def parse_config(config: Mapping[str, Any] | str | Path) -> list[BackendSpec]:
    # TODO: Path -> прочитать файл (UTF-8) и разобрать yaml.safe_load (import yaml внутри функции);
    #       str -> yaml.safe_load(текст); Mapping -> как есть
    # TODO: корень — не Mapping или нет ключа "backends" -> ConfigError
    # TODO: backends — Mapping {имя: описание} или список описаний с полем name; пустое значение — пустой список;
    #       иной тип -> ConfigError; в списковой форме нет name или имя повторяется -> ConfigError
    # TODO: порядок спецификаций — как в конфигурации
    ...


# ---------------------------------------------------------------- фабрики

# Фабрика адаптера: factory(spec, *, transport=None) -> InferenceBackend. Адаптеры Ollama (6.2) и llama.cpp (6.3)
# подключаются так же: register_factory("ollama", ...).
BackendFactory = Callable[..., InferenceBackend]


def vllm_factory(spec: BackendSpec, *, transport: httpx.AsyncBaseTransport | None = None) -> InferenceBackend:
    # TODO: VllmBackend(spec.model, base_url=spec.base_url, name=spec.name, transport=transport, **vllm_options(spec.options))
    ...


def openai_compat_factory(spec: BackendSpec, *, transport: httpx.AsyncBaseTransport | None = None) -> InferenceBackend:
    # TODO: OpenAICompatBackend(spec.model, base_url=spec.base_url, name=spec.name, transport=transport, **spec.options)
    ...


def default_factories() -> dict[str, BackendFactory]:
    return {"vllm": vllm_factory, "openai_compat": openai_compat_factory}


class BackendTextProvider:
    """Переходник: InferenceBackend -> контракт провайдера для model_step() из degradation.py."""

    def __init__(self, backend: InferenceBackend, *, params: GenerationParams | None = None) -> None:
        # TODO: сохранить backend (публичный атрибут), name = backend.name, базовые параметры (по умолчанию GenerationParams())
        ...

    async def generate(self, prompt: str, *, max_tokens: int | None = None) -> Completion:
        # TODO: max_tokens None -> базовые параметры как есть (в запросе поля max_tokens нет);
        #       иначе dataclasses.replace(базовые, max_tokens=max_tokens); вернуть await backend.generate(prompt, params=...)
        ...


# ---------------------------------------------------------------- реестр


class InferenceRegistry:
    def __init__(
        self,
        specs: Iterable[BackendSpec] = (),
        *,
        factories: Mapping[str, BackendFactory] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        clock: ClockFn = time.monotonic,
        health_ttl_s: float = DEFAULT_HEALTH_TTL_S,
    ) -> None:
        if health_ttl_s <= 0:
            raise ValueError("health_ttl_s должен быть положительным")
        self._factories: dict[str, BackendFactory] = {**default_factories(), **dict(factories or {})}
        self._transport = transport
        self._clock = clock
        self.health_ttl_s = health_ttl_s
        self._specs: dict[str, BackendSpec] = {}
        self._backends: dict[str, InferenceBackend] = {}
        self._health: dict[str, HealthRecord] = {}
        self._step_specs: dict[str, str] = {}  # имя ступени лестницы -> имя бэкенда
        for spec in specs:
            self.add(spec)

    @classmethod
    def from_config(cls, config: Mapping[str, Any] | str | Path, **kwargs: Any) -> "InferenceRegistry":
        # TODO: cls(parse_config(config), **kwargs)
        ...

    # --- состав ---------------------------------------------------------------

    def register_factory(self, kind: str, factory: BackendFactory, *, replace: bool = False) -> None:
        # TODO: пустой kind или не вызываемая фабрика -> ValueError; kind уже есть и replace=False -> ConfigError
        ...

    @property
    def kinds(self) -> tuple[str, ...]:
        return tuple(sorted(self._factories))

    def add(self, spec: BackendSpec) -> None:
        # TODO: имя уже занято -> ConfigError; для spec.kind нет фабрики -> ConfigError (с перечнем известных kind)
        ...

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._specs)

    def spec(self, name: str) -> BackendSpec:
        # TODO: спецификация по имени; нет такой -> UnknownBackendError
        ...

    def backend(self, name: str) -> InferenceBackend:
        # TODO: ленивое создание через фабрику своего kind: factory(spec, transport=self._transport); кэшировать;
        #       повторный вызов возвращает тот же объект; нет такого имени -> UnknownBackendError
        ...

    # --- выбор -----------------------------------------------------------------

    def candidates(self, model: str) -> list[BackendSpec]:
        # TODO: включённые (enabled) спецификации, которые обслуживают model; сортировка по priority (устойчивая:
        #       при равенстве — порядок добавления)
        ...

    def _serves_anyone(self, model: str) -> bool:
        return any(s.serves(model) for s in self._specs.values())

    def health_of(self, name: str) -> HealthRecord | None:
        return self._health.get(name)

    def is_usable(self, name: str) -> bool:
        # TODO: нет записи о здоровье или она старше health_ttl_s -> True (нет свежих данных — не блокируем);
        #       иначе status.ready
        ...

    def select_spec(self, model: str) -> BackendSpec:
        # TODO: ни один бэкенд (даже отключённый) модель не обслуживает -> UnknownModelError
        # TODO: первый из candidates(model), у которого is_usable; таких нет (в том числе список пуст) ->
        #       NoHealthyBackendError(model, имена просмотренных кандидатов)
        ...

    def select(self, model: str) -> InferenceBackend:
        return self.backend(self.select_spec(model).name)

    # --- здоровье ---------------------------------------------------------------

    async def _check_one(self, name: str) -> HealthStatus:
        # TODO: await self.backend(name).health(); исключение (адаптер нарушил контракт) -> HealthStatus(HEALTH_DOWN, detail=...);
        #       записать HealthRecord(статус, self._clock()) в self._health; вернуть статус
        ...

    async def check_health(self, names: Iterable[str] | None = None) -> dict[str, HealthStatus]:
        # TODO: names None -> все включённые бэкенды; иначе проверить, что имена известны (UnknownBackendError)
        # TODO: проверять ОДНОВРЕМЕННО (asyncio.gather): медленный сервер не должен задерживать остальные
        # TODO: вернуть {имя: статус} в порядке names
        ...

    # --- лестница деградации -----------------------------------------------------

    def local_step(
        self,
        model: str,
        *,
        name: str | None = None,
        level: int = LEVEL_LOCAL,
        min_s: float = MIN_STEP_S,
        cap_s: float | None = None,
        max_tokens: int | None = None,
        domains: Iterable[str] = (),
    ) -> Step:
        # TODO: кандидаты = candidates(model); пусто: если модель кто-то обслуживает (отключён) -> NoHealthyBackendError,
        #       иначе UnknownModelError. Берём первого по приоритету (здоровье НЕ смотрим: ступень живёт долго,
        #       текущее состояние учитывают health_filter и breaker)
        # TODO: model_step(BackendTextProvider(backend), name=name or f"local:{spec.name}", level=level,
        #       breaker_key=spec.breaker_key, classes=spec.classes, personal_data_ok=spec.personal_data_ok, domains=domains,
        #       min_s=min_s, cap_s=cap_s, notice=spec.notice or DEFAULT_LOCAL_NOTICE, max_tokens=max_tokens)
        # TODO: запомнить self._step_specs[step.name] = spec.name (для фильтра здоровья); вернуть step
        ...

    def health_filter(self) -> Callable[[Step, Any], str | None]:
        # TODO: вернуть функцию (step, request) -> str | None для DegradationLadder.add_filter:
        #       ступень не от этого реестра -> None; нет записи о здоровье или она старше health_ttl_s -> None (fail-open);
        #       статус не ready (down, degraded, модель не загружена) -> SKIP_BACKEND_UNHEALTHY; иначе None
        ...

    def ladder_with_local(
        self, ladder: DegradationLadder, model: str, *, before: str = "cache", health_filter: bool = True, **step_kwargs: Any
    ) -> DegradationLadder:
        # TODO: новая лестница = ladder.inserted(self.local_step(model, **step_kwargs), before=before); исходная не меняется;
        #       несуществующая опорная ступень -> ValueError из inserted (не перехватывать)
        # TODO: health_filter=True -> добавить self.health_filter() в новую лестницу через add_filter
        ...

    # --- наблюдаемость и закрытие --------------------------------------------------

    def snapshot(self) -> dict[str, dict[str, Any]]:
        # TODO: для дашборда: по каждому бэкенду {"kind", "model", "enabled", "breaker_key", "state", "ready", "age_s"};
        #       state / ready / age_s — None, пока проверок не было; age_s = clock() - checked_at
        ...

    async def aclose(self) -> None:
        # TODO: закрыть все созданные бэкенды одновременно (gather с return_exceptions=True), очистить кэш бэкендов
        ...

    async def __aenter__(self) -> "InferenceRegistry":
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()
