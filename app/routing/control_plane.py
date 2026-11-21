from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import random
import time
from collections import deque
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Iterable, Mapping, Sequence

from app.routing.budget import NORMAL
from app.routing.objectives import ModelProfile, Signals
from app.routing.router import RouteDecision, RouteRequest, Router

__all__ = [
    "REQUIRED_SECTIONS",
    "OPTIONAL_SECTIONS",
    "FLAG_DYNAMIC",
    "FLAG_LATENCY",
    "FLAG_HEALTH",
    "FLAG_PRICES",
    "SEVERITY_ERROR",
    "SEVERITY_WARNING",
    "MAX_CHAIN_LENGTH",
    "KNOWN_UNREGISTERED",
    "PRICE_FACTOR_LIMITS",
    "DEFAULT_TTL_S",
    "UNKNOWN_KIND_TTL_S",
    "STATUS_APPLIED",
    "STATUS_UNCHANGED",
    "STATUS_REJECTED",
    "STATUS_UNAVAILABLE",
    "STATUS_BLOCKED",
    "ACTION_APPLIED",
    "ACTION_REJECTED",
    "ACTION_ROLLED_BACK",
    "ACTION_LOAD_FAILED",
    "ACTION_FLAG_OVERRIDE",
    "ACTION_FLAG_CLEARED",
    "OVERRIDE_TTL_S",
    "ConfigError",
    "ValidationIssue",
    "has_errors",
    "ConfigBundle",
    "bundle_from_dict",
    "validate_bundle",
    "consistency_issues",
    "DryRunOutcome",
    "DryRunReport",
    "dry_run",
    "DryRunLimits",
    "check_dry_run",
    "AuditEntry",
    "RefreshResult",
    "poll_delay_s",
    "file_loader",
    "ConfigStore",
    "StateBoard",
    "DwellGate",
    "price_factors",
    "reprice_profiles",
    "DynamicConfig",
    "DynamicChange",
    "DynamicRouter",
]

logger = logging.getLogger(__name__)

# Разделы комплекта конфигурации: каждый — разобранное содержимое одного YAML-файла из app/routing/
# (models.yaml, policies.yaml, fallbacks.yaml, experiments.yaml, modes, флаги). Без обязательных комплект не принимается.
REQUIRED_SECTIONS = ("models", "policies", "fallbacks")
OPTIONAL_SECTIONS = ("experiments", "modes", "flags")

# Флаги функций. Неизвестный или отсутствующий флаг — «выключено»: новая функция по умолчанию не работает.
FLAG_DYNAMIC = "dynamic_routing"     # главный выключатель всей динамики
FLAG_LATENCY = "dynamic_latency"     # учёт живой задержки
FLAG_HEALTH = "dynamic_health"       # учёт здоровья провайдера и остатка лимита
FLAG_PRICES = "dynamic_prices"       # учёт изменения цен и курса

SEVERITY_ERROR = "error"             # комплект не принимается
SEVERITY_WARNING = "warning"         # комплект принимается, но замечание попадает в журнал
MAX_CHAIN_LENGTH = 3                 # основная модель + не больше двух запасных (урок 6.1)
KNOWN_UNREGISTERED = frozenset({"code-local"})   # единственное известное исключение из урока 6.1
PRICE_FACTOR_LIMITS = (0.25, 4.0)    # множитель цены вне этих границ — скорее опечатка, чем рынок

# Сколько секунд живёт показание на доске состояния. Для видов, которых тут нет, — UNKNOWN_KIND_TTL_S.
DEFAULT_TTL_S = {
    "latency_s": 30.0,               # медиана окна задержек из урока 4.4, с
    "latency_ratio": 30.0,           # живая медиана / обычная медиана модели
    "health": 30.0,                  # результат пробы: 1.0 — жива, 0.0 — нет
    "rate_limit_remaining": 60.0,    # доля оставшегося лимита по заголовку вида x-ratelimit-remaining, 0..1
    "slots_busy": 20.0,              # доля занятых слотов (урок 6.4)
    "fx_rub_per_usd": 21600.0,       # курс, ₽ за доллар; 6 часов
}
UNKNOWN_KIND_TTL_S = 60.0

STATUS_APPLIED = "applied"           # новый комплект принят и стал текущим
STATUS_UNCHANGED = "unchanged"       # источник отдал то же самое (или «без изменений»)
STATUS_REJECTED = "rejected"         # комплект не прошёл проверку — остаётся последний исправный
STATUS_UNAVAILABLE = "unavailable"   # плоскость управления недоступна — остаётся последний исправный
STATUS_BLOCKED = "blocked"           # комплект, от которого откатились: повторно не применяем

ACTION_APPLIED = "applied"
ACTION_REJECTED = "rejected"
ACTION_ROLLED_BACK = "rolled_back"
ACTION_LOAD_FAILED = "load_failed"
ACTION_FLAG_OVERRIDE = "flag_override"
ACTION_FLAG_CLEARED = "flag_override_cleared"

OVERRIDE_TTL_S = 7200.0              # ручное переопределение флага само истекает через 2 часа, как в уроке 6.3


class ConfigError(ValueError):
    """Комплект не удалось построить или нет комплекта, который можно использовать."""


@dataclass(frozen=True)
class ValidationIssue:
    code: str
    path: str                        # где: "models.mid-domestic.price", "approved_by", "dry_run"
    severity: str                    # SEVERITY_ERROR или SEVERITY_WARNING
    detail: str = ""


def has_errors(issues: Iterable[ValidationIssue]) -> bool:
    # TODO: True, если среди замечаний есть хотя бы одно с severity == SEVERITY_ERROR (предупреждения не мешают)
    ...


# ----------------------------------------------------------------------------------------------------------------------
# Задание 1: комплект конфигурации, проверка, пробный прогон, хранилище с горячей перезагрузкой
# ----------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class ConfigBundle:
    """Один версионированный комплект: модели, цены, политики, запасные цепочки, эксперименты, режимы, флаги."""

    version: int                     # целое >= 0, растёт с каждым опубликованным комплектом; 0 — встроенный в образ
    sections: Mapping[str, Any]      # имя раздела -> разобранное содержимое
    author: str                      # кто подготовил
    approved_by: str = ""            # кто утвердил (автор и утверждающий — разные люди, правило урока 7.1)
    created_at: float = 0.0          # время создания, секунды Unix
    note: str = ""                   # зачем (одна строка для журнала)

    def __post_init__(self) -> None:
        # TODO: version — не bool, int, >= 0, иначе ConfigError; author — непустая строка (не из одних пробелов),
        #       иначе ConfigError; sections — Mapping, иначе ConfigError
        # TODO: комплект неизменяем: sections глубоко скопировать (copy.deepcopy(dict(...))) и обернуть в
        #       MappingProxyType через object.__setattr__ — правка исходного словаря после создания не должна
        #       менять комплект, а bundle.sections["x"] = 1 должно давать TypeError
        ...

    @property
    def digest(self) -> str:
        # TODO: первые 12 символов SHA-256 от json.dumps(dict(self.sections), sort_keys=True, ensure_ascii=False,
        #       default=str) в UTF-8: порядок ключей не важен, любое изменение содержимого меняет дайджест
        ...

    def section(self, name: str, default: Any = None) -> Any:
        # TODO: раздел по имени или default
        ...

    def flag(self, name: str, default: bool = False) -> bool:
        # TODO: значение из раздела flags, но только если оно bool; иначе (нет раздела, нет флага, не bool) — default
        ...


def bundle_from_dict(raw: Any) -> ConfigBundle:
    # raw — то, что отдал источник: version, author, sections (обязательны); approved_by, created_at, note — нет.
    # TODO: raw не Mapping или нет одного из обязательных ключей -> ConfigError (не KeyError/TypeError)
    # TODO: approved_by и note приводить к строке (None -> ""), created_at к float (None -> 0.0)
    ...


def validate_bundle(
    bundle: ConfigBundle,
    *,
    previous: ConfigBundle | None = None,
    today: date | None = None,
    max_price_age_days: int = 45,
    max_price_jump: float = 3.0,
    known_unregistered: Iterable[str] = KNOWN_UNREGISTERED,
    extra_checks: Sequence[Callable[[ConfigBundle], Iterable[ValidationIssue]]] = (),
) -> list[ValidationIssue]:
    # Чистая функция: ничего не читает и не пишет. Возвращает ВСЕ замечания, а не первое. Правила — в таком порядке
    # (внутри правила — по именам, отсортированным по алфавиту); формат пути указан в скобках.
    # TODO: 1. обязательный раздел из REQUIRED_SECTIONS отсутствует, пуст или не словарь ->
    #       ValidationIssue("missing_section", <имя раздела>, error)
    # TODO: 2. previous задан и bundle.version <= previous.version -> ("version_not_increasing", "version", error)
    # TODO: 3. approved_by пуст (после strip) -> ("not_approved", "approved_by", error);
    #          approved_by == author -> ("self_approval", "approved_by", error)
    # Раздел models — это разобранный models.yaml: {"prices_as_of": ..., "prices_fx_rub_per_usd": ..., "models": {имя: {...}}}
    # TODO: 4. у каждой модели price.input_per_mtok и price.output_per_mtok — числа (не bool) строго больше 0, иначе
    #          ("bad_price", "models.<имя>.price", error)
    # TODO: 5. prices_as_of: строка ISO-даты или date; иначе ("prices_date_invalid", "models.prices_as_of", error);
    #          если today задан и возраст цен > max_price_age_days -> ("prices_stale", ..., warning, "<N> days")
    # TODO: 6. есть модель с currency_exposure == "USD", а prices_fx_rub_per_usd не положительное число ->
    #          ("fx_missing", "models.prices_fx_rub_per_usd", warning)
    # TODO: 7. previous задан: у моделей, есть в обеих версиях, отношение суммы цен (вход + выход) новой версии к старой
    #          больше max_price_jump или меньше 1/max_price_jump -> ("price_jump", "models.<имя>.price", warning,
    #          "x<отношение, 2 знака>"). Снижение цены вдвое — штатное, предупреждения быть не должно (ловим опечатку 540 -> 54)
    # TODO: 8. policies.tiers.<уровень>.weights: непустой словарь неотрицательных чисел с положительной суммой, иначе
    #          ("bad_weights", "policies.tiers.<уровень>.weights", error). Веса относительные, сумма 1 не требуется
    # TODO: 9. fallbacks.chains (только если в models есть модели): ключ не из реестра -> если он в known_unregistered:
    #          ("not_in_registry", "fallbacks.chains.<ключ>", warning), иначе ("unknown_model", тот же путь, error, <ключ>);
    #          запасная не из реестра -> ("unknown_model", путь, error, <имя>); len(цепочка) + 1 > MAX_CHAIN_LENGTH ->
    #          ("chain_too_long", путь, error)
    # TODO: 10. experiments.experiments.<имя>: share — число от 0 до 1, иначе ("bad_share", "experiments.<имя>.share", error);
    #          control_model и treatment_model — из реестра, иначе ("unknown_model", "experiments.<имя>.<поле>", error, <значение>)
    # TODO: 11. flags: значение не bool -> ("bad_flag", "flags.<имя>", error)
    # TODO: 12. extra_checks — по порядку, их замечания добавляются в конец; исключение внутри проверки не должно
    #           ронять проверку комплекта: ("check_failed", <имя функции>, error, repr(исключения))
    ...


def consistency_issues(bundle: ConfigBundle) -> list[ValidationIssue]:
    # Мост к проверке согласованности из урока 6.1: годится как extra_checks=[consistency_issues].
    # TODO: источники для check_consistency: {"registry": facts_from_raw("registry", раздел models)};
    #       если в комплекте есть разделы "capabilities" / "profiles" — добавить и их (facts_from_raw нужного вида);
    #       FallbackBook — fallbacks_from_dict(раздел fallbacks); импортируйте функции из app.routing.fallback внутри функции
    # TODO: каждый Issue из check_consistency превратить в ValidationIssue(code, f"consistency.{issue.model}",
    #       issue.severity, issue.detail)
    ...


@dataclass(frozen=True)
class DryRunOutcome:
    model: str
    cost_rub: float


@dataclass(frozen=True)
class DryRunReport:
    total: int                       # сколько записей сравнили
    changed: int                     # у скольких поменялась модель
    failures: int                    # на скольких записях решение не удалось получить (не входят в total)
    mean_cost_old: float
    mean_cost_new: float
    flips: Mapping[tuple[str, str], int]   # (была, стала) -> число записей

    @property
    def changed_share(self) -> float:
        # TODO: changed / total; нет записей -> 0.0
        ...

    @property
    def cost_change(self) -> float:
        # TODO: относительное изменение средней цены: new / old - 1; старая средняя цена 0 -> 0.0
        ...


def dry_run(
    sample: Iterable[Any],
    decide_old: Callable[[Any], DryRunOutcome],
    decide_new: Callable[[Any], DryRunOutcome],
) -> DryRunReport:
    # Прогон комплекта на записанной выборке БЕЗ обращений к моделям: сколько решений изменится и во что это обойдётся.
    # TODO: для каждой записи получить решение по старому и по новому комплекту
    # TODO: исключение в любом из двух решений -> запись считается в failures и в сравнение не входит (дальше не падаем)
    # TODO: считать total, changed, суммы цен, flips[(старая, новая)] только для изменившихся; средние — по total
    ...


@dataclass(frozen=True)
class DryRunLimits:
    min_records: int = 100           # меньше записей — выводам верить нельзя
    max_changed_share: float = 0.10  # доля изменившихся решений
    max_cost_increase: float = 0.05  # допустимый рост средней цены запроса


def check_dry_run(report: DryRunReport, limits: DryRunLimits | None = None) -> list[ValidationIssue]:
    # TODO: limits=None -> DryRunLimits(). Все замечания — error, путь "dry_run", в detail — значение; порядок:
    #       "sample_too_small" (total < min_records), "dry_run_failures" (failures > 0),
    #       "too_many_changes" (changed_share > max_changed_share), "cost_increase" (cost_change > max_cost_increase)
    ...


@dataclass(frozen=True)
class AuditEntry:
    at: float
    action: str                      # ACTION_*
    version: int | None
    digest: str
    by: str                          # кто: для applied — утвердивший, для rolled_back — тот, кто откатил
    detail: str = ""

    def to_json(self) -> str:
        # TODO: json.dumps(..., ensure_ascii=False) со всеми шестью полями. Секретов и текстов запросов в записи нет
        ...


@dataclass(frozen=True)
class RefreshResult:
    status: str                      # STATUS_*
    version: int | None              # версия текущего комплекта ПОСЛЕ вызова
    issues: tuple[ValidationIssue, ...] = ()


def poll_delay_s(interval_s: float = 30.0, jitter_s: float = 10.0, rng: Callable[[], float] = random.random) -> float:
    # Пауза до следующего опроса плоскости управления. Разброс нужен, чтобы 4 копии приложения не приходили одновременно.
    # TODO: interval_s <= 0 или jitter_s < 0 -> ValueError; вернуть interval_s + rng() * jitter_s
    ...


def file_loader(path: str | Path) -> Callable[[], Any]:
    # Загрузчик «из файла» — самый простой источник комплекта; в тестах подставляют любой другой вызываемый объект.
    # TODO: вернуть функцию без аргументов, которая читает файл в UTF-8 при КАЖДОМ вызове: расширение .json -> json.loads,
    #       иначе yaml.safe_load (import yaml внутри). Ошибки чтения и разбора не перехватывать — это дело хранилища
    ...


class ConfigStore:
    """Текущий комплект конфигурации одной копии приложения: горячая перезагрузка, последний исправный, откат, журнал."""

    def __init__(
        self,
        loader: Callable[[], Any],
        *,
        clock: Callable[[], float] = time.time,
        validate: Callable[[ConfigBundle, ConfigBundle | None], list[ValidationIssue]] | None = None,
        initial: ConfigBundle | None = None,
        history_size: int = 5,
        stale_after_s: float = 3600.0,
    ) -> None:
        # TODO: history_size < 1 или stale_after_s <= 0 -> ValueError
        # TODO: validate=None -> функция (bundle, previous) -> validate_bundle(bundle, previous=previous)
        # TODO: сохранить loader, clock, validate; текущий комплект = initial (встроенный в образ: на случай, когда
        #       плоскость управления недоступна при запуске); история прежних комплектов — deque(maxlen=history_size);
        #       момент последнего ответа источника (None, если initial нет; иначе clock()); множество заблокированных
        #       дайджестов (после отката); множество уже записанных отклонений (чтобы не засорять журнал при каждом
        #       опросе); последняя ошибка ""; число откатов; ручные переопределения флагов; self.audit: list[AuditEntry] = []
        ...

    def _record(self, action: str, bundle: ConfigBundle | None, by: str = "", detail: str = "") -> None:
        # TODO: AuditEntry(clock(), action, версия и дайджест комплекта или None/"", by, detail) -> self.audit
        #       и одна строка журнала logger.warning("config_change " + entry.to_json())
        ...

    @property
    def bundle(self) -> ConfigBundle | None:
        # TODO: текущий комплект или None. Читать ОДИН раз за запрос: ссылка заменяется целиком (атомарно)
        ...

    @property
    def current(self) -> ConfigBundle:
        # TODO: текущий комплект; его нет -> ConfigError("no_config")
        ...

    @property
    def age_s(self) -> float:
        # TODO: секунд с последнего ответа источника (в том числе «без изменений» и «отклонён»); ответа не было — math.inf
        ...

    @property
    def is_stale(self) -> bool:
        # TODO: age_s > stale_after_s. Устаревший комплект продолжает работать — это сигнал для тревоги, а не остановка
        ...

    def refresh(self) -> RefreshResult:
        # Вызывается каждые 15–30 с (poll_delay_s). Никогда не бросает исключения наружу.
        # TODO: 1. вызвать loader(); исключение -> self._last_error = repr(e), запись ACTION_LOAD_FAILED (detail — ошибка),
        #       вернуть RefreshResult(STATUS_UNAVAILABLE, версия текущего). Текущий комплект и момент последнего ответа не менять
        # TODO: 2. источник ответил: запомнить момент ответа, очистить последнюю ошибку; None -> STATUS_UNCHANGED
        # TODO: 3. bundle_from_dict(raw); ConfigError -> STATUS_REJECTED с замечанием ("bad_format", "bundle", error, текст);
        #       запись ACTION_REJECTED один раз на одинаковую ошибку формата
        # TODO: 4. та же версия и тот же дайджест, что у текущего -> STATUS_UNCHANGED (без записи в журнал)
        # TODO: 5. дайджест в заблокированных (от него откатились) -> STATUS_BLOCKED
        # TODO: 6. issues = validate(bundle, текущий); есть ошибки -> STATUS_REJECTED, текущий комплект остаётся тем же ОБЪЕКТОМ
        #       (последний исправный); запись ACTION_REJECTED (by — автор, detail — коды ошибок через запятую) один раз
        #       на пару «версия:дайджест», повторные опросы журнал не засоряют
        # TODO: 7. иначе атомарная замена: прежний комплект — в историю, self._current = bundle ОДНИМ присваиванием;
        #       запись ACTION_APPLIED (by — утвердивший, detail — коды предупреждений через запятую);
        #       RefreshResult(STATUS_APPLIED, версия, issues) — предупреждения возвращаются
        ...

    def rollback(self, by: str, reason: str = "") -> ConfigBundle:
        # Быстрый откат без обращения к плоскости управления: цель — не больше 10 минут от решения до результата.
        # TODO: by пустой -> ValueError (в журнале должно быть, кто откатил); истории нет -> ConfigError("no_previous")
        # TODO: текущий комплект заблокировать по дайджесту (чтобы опрос не вернул его обратно), вернуть предыдущий из
        #       истории (pop), посчитать откат, запись ACTION_ROLLED_BACK (комплект — тот, к которому вернулись;
        #       detail — f"v{плохая}->v{прежняя}:{reason}")
        ...

    def flag(self, name: str, default: bool = False) -> bool:
        # Порядок: ручное переопределение (пока не истекло) -> флаг текущего комплекта -> default.
        # TODO: истёкшее переопределение удалить и не учитывать
        ...

    def override_flag(self, name: str, value: bool, by: str, ttl_s: float | None = None) -> None:
        # Выключатель для дежурного: действует сразу, без публикации комплекта, и сам истекает.
        # TODO: by пустой, value не bool, ttl_s <= 0 -> ValueError; ttl_s=None -> OVERRIDE_TTL_S
        # TODO: запомнить (значение, автор, clock() + ttl); запись ACTION_FLAG_OVERRIDE (detail — "<имя>=<значение>")
        ...

    def clear_flag_override(self, name: str, by: str) -> bool:
        # TODO: by пустой -> ValueError; переопределения не было -> False; иначе снять, запись ACTION_FLAG_CLEARED, True
        ...

    def status(self) -> dict:
        # Для GET /metrics/config.
        # TODO: ключи version, digest (None без комплекта), age_s (округлить до 3 знаков; None, если ответа не было),
        #       stale, last_error, rollbacks, overrides (отсортированные имена флагов с неистёкшим переопределением)
        ...


# ----------------------------------------------------------------------------------------------------------------------
# Задание 2: доска состояния, выдержки против колебаний, динамический маршрутизатор
# ----------------------------------------------------------------------------------------------------------------------

class StateBoard:
    """Живые показания: что известно о моделях прямо сейчас. Каждое показание живёт ограниченное время (TTL)."""

    def __init__(self, ttl_s: Mapping[str, float] | None = None, *, clock: Callable[[], float] = time.monotonic) -> None:
        # TODO: ttl_s=None -> копия DEFAULT_TTL_S; любое значение TTL не число или <= 0 -> ValueError
        # TODO: хранилище: вид -> предмет (имя модели или "USD") -> (значение, момент показания)
        ...

    def ttl_of(self, kind: str) -> float:
        # TODO: TTL вида или UNKNOWN_KIND_TTL_S
        ...

    def put(self, kind: str, subject: str, value: float, *, at: float | None = None) -> bool:
        # TODO: kind или subject пусты -> ValueError; value не число (bool, NaN, бесконечность, строка, None) -> ValueError
        # TODO: at=None -> clock(). Показание СТАРШЕ уже записанного (at меньше) игнорируется: False; иначе записать, True
        ...

    def age(self, kind: str, subject: str) -> float | None:
        # TODO: сколько секунд назад было показание (даже устаревшее); не было — None
        ...

    def get(self, kind: str, subject: str) -> float | None:
        # TODO: значение, если возраст не больше TTL вида (ровно TTL — ещё свежее); устарело или не было — None
        ...

    def fresh(self, kind: str) -> dict[str, float]:
        # TODO: все свежие показания вида: предмет -> значение, по алфавиту предметов
        ...

    def drop_stale(self) -> int:
        # TODO: удалить устаревшие показания, вернуть сколько удалено
        ...

    def snapshot(self) -> dict:
        # Для отладки и GET /metrics/dynamic. Устаревшие показания НЕ скрываются, а помечаются.
        # TODO: {вид: {предмет: {"value": v, "age_s": возраст (3 знака), "stale": возраст > TTL}}}, виды и предметы по алфавиту
        ...


class DwellGate:
    """Двоичное состояние с выдержками: общий кирпич против качелей (для «медленная модель» и «модель недоступна»).

    Вход в состояние — после выдержки enter_hold_s, выход — после exit_hold_s (длиннее), любые два переключения подряд —
    не чаще чем раз в min_dwell_s (минимальное время удержания). К каждой выдержке добавляется случайный разброс до
    jitter_s, свой у каждой копии приложения. Время и случайность внедряются снаружи.
    """

    def __init__(
        self,
        enter_hold_s: float = 30.0,
        exit_hold_s: float = 300.0,
        min_dwell_s: float = 300.0,
        jitter_s: float = 20.0,
        *,
        clock: Callable[[], float] = time.monotonic,
        rng: Callable[[], float] = random.random,
    ) -> None:
        # TODO: любой из четырёх параметров отрицательный -> ValueError; сохранить параметры и clock/rng
        # TODO: состояние «выключено»; момент последнего переключения (None); начало отсчёта выдержки (None);
        #       нужная выдержка; счётчик self.flips = 0
        ...

    @property
    def on(self) -> bool:
        ...

    @property
    def since_s(self) -> float | None:
        # TODO: секунд с последнего переключения; переключений не было — None
        ...

    def update(self, want_on: bool | None) -> bool:
        # want_on: True — условие входа выполнено; False — условие выхода выполнено; None — мёртвая зона (между порогами).
        # TODO: None или желание совпадает с текущим состоянием -> сбросить отсчёт выдержки и вернуть состояние
        # TODO: желание противоположно состоянию: если отсчёта нет — начать его и ОДИН раз за попытку вычислить нужную
        #       выдержку = (enter_hold_s, если хотим включить, иначе exit_hold_s) + rng() * jitter_s
        # TODO: переключить, когда выдержка выдержана И с прошлого переключения прошло не меньше min_dwell_s
        #       (первое переключение ограничением по времени не связано); при переключении запомнить момент,
        #       сбросить отсчёт, увеличить flips
        # TODO: вернуть состояние после обработки
        ...


def price_factors(
    models: Mapping[str, Any], baseline: Mapping[str, Any], *, fx_now: float | None = None
) -> dict[str, float]:
    # Во сколько раз текущая цена модели отличается от той, по которой посчитаны профили. models и baseline — разделы
    # models в формате models.yaml. Никогда не бросает исключения: непонятное — пропускаем.
    # TODO: множитель = (вход + выход новой цены) / (вход + выход цены из baseline); для равномерного изменения точен
    # TODO: если fx_now — положительное число, у models есть положительный prices_fx_rub_per_usd и у модели
    #       currency_exposure == "USD": дополнительно умножить на fx_now / prices_fx_rub_per_usd
    # TODO: множитель вне PRICE_FACTOR_LIMITS -> logger.warning(...) и модель пропускается (опечатка, а не рынок)
    # TODO: в результат — только модели, которые есть в обоих разделах и у которых обе цены корректны
    ...


def reprice_profiles(
    profiles: Mapping[str, Mapping[str, ModelProfile]], factors: Mapping[str, float]
) -> dict[str, dict[str, ModelProfile]]:
    # TODO: новая структура класс -> модель -> профиль; у моделей из factors cost_rub умножен на множитель
    #       (dataclasses.replace), остальные профили — те же ОБЪЕКТЫ; исходные профили не менять
    ...


@dataclass(frozen=True)
class DynamicConfig:
    """Пороги динамики. Значения по умолчанию собраны из решений Марии Воронцовой в уроках 6.3, 6.4 и 7.3."""

    enter_ratio: float = 1.5         # живая медиана / обычная: «медленная» от 1,5
    exit_factor: float = 0.7         # выход из «медленной» при отношении <= enter_ratio * exit_factor (мёртвая зона)
    enter_hold_s: float = 30.0
    exit_hold_s: float = 300.0
    min_dwell_s: float = 300.0       # минимальное время удержания состояния
    jitter_s: float = 20.0           # случайный разброс выдержки: свой у каждой копии приложения
    smoothing: float = 0.3           # вес нового отсчёта в скользящем среднем (сглаживание)
    stale_release_s: float = 600.0   # нет свежих замеров дольше — состояние «медленная» отпускаем (через выдержку выхода)
    quota_floor: float = 0.05        # остаток лимита <= 5% — модель выводим из выбора
    quota_resume: float = 0.15       # возвращаем при >= 15% (мёртвая зона между порогами)
    out_enter_hold_s: float = 10.0   # для «недоступна» выдержки короче: пробы идут раз в 10 с (урок 6.3)
    out_exit_hold_s: float = 120.0
    out_min_dwell_s: float = 120.0

    def __post_init__(self) -> None:
        # TODO: ValueError, если: enter_ratio <= 1; exit_factor не строго между 0 и 1; smoothing не в (0, 1];
        #       любая выдержка, min_dwell_s, jitter_s или stale_release_s отрицательны;
        #       не выполнено 0 <= quota_floor < quota_resume <= 1
        ...


@dataclass(frozen=True)
class DynamicChange:
    model: str
    kind: str                        # "slow" или "out"
    on: bool


DEFAULT_MODELS = ("small-local", "mid-domestic", "strong-default")


class DynamicRouter(Router):
    """Превращает живое состояние в входы для PolicyRouter и подписывает решение версией конфигурации.

    Подключение (PolicyRouter создаётся с его функциями, а DynamicRouter потом «привязывается» к PolicyRouter):
        dyn = DynamicRouter(None, store, board, base_profiles=profiles, baseline_models=models_section)
        policy = PolicyRouter(base, book, dyn.profiles(), signals_of=dyn.signals_of, admissible_of=dyn.admissible_of)
        dyn.bind(policy)
    Раз в 10 секунд приложение вызывает dyn.update(); при смене комплекта — policy.profiles = dyn.profiles().
    """

    def __init__(
        self,
        base: Router | None,
        store: ConfigStore,
        board: StateBoard,
        *,
        models: Sequence[str] = DEFAULT_MODELS,
        base_profiles: Mapping[str, Mapping[str, ModelProfile]] | None = None,
        baseline_models: Mapping[str, Any] | None = None,
        budget_state_of: Callable[[RouteRequest], str] | None = None,
        config: DynamicConfig | None = None,
        clock: Callable[[], float] = time.monotonic,
        rng: Callable[[], float] = random.random,
    ) -> None:
        # TODO: сохранить аргументы в атрибуты с теми же именами (None для base_profiles / baseline_models -> {});
        #       config=None -> DynamicConfig(); models — как tuple
        # TODO: на каждую модель два DwellGate: «медленная» (enter_hold_s, exit_hold_s, min_dwell_s, jitter_s из config) и
        #       «недоступна» (out_enter_hold_s, out_exit_hold_s, out_min_dwell_s, jitter_s); clock и rng — одни и те же
        # TODO: словарь сглаженных отношений задержки self._smoothed = {}
        # TODO: self.default_model = getattr(base, "default_model", "strong-default"); super().__init__ не вызывать
        ...

    def bind(self, base: Router) -> None:
        # TODO: запомнить базовый маршрутизатор; default_model взять у него, если он есть
        ...

    def _on(self, flag: str) -> bool:
        # TODO: True, если включены И главный флаг FLAG_DYNAMIC, И указанный (оба — через self.store.flag)
        ...

    def update(self) -> list[DynamicChange]:
        # Вызывается раз в 10 секунд. Единственное место, где состояние динамики меняется. Для каждой модели:
        # TODO: «медленная». Отношение берётся с доски: board.get("latency_ratio", модель).
        #       Есть показание: сглаживание s = smoothing * новое + (1 - smoothing) * прежнее (первое — как есть);
        #       s >= enter_ratio -> want True; s <= enter_ratio * exit_factor -> want False; между — None (мёртвая зона).
        #       Показания нет (устарело): сбросить сглаживание; want False, если состояние «медленная» включено И
        #       показание старше stale_release_s (или его никогда не было); иначе None — состояние пока держим
        #       Результат — gate.update(want); смена -> DynamicChange(модель, "slow", новое состояние)
        # TODO: «недоступна». health = board.get("health", ...), remaining = board.get("rate_limit_remaining", ...);
        #       плохо: health не None и <= 0, ИЛИ remaining не None и <= quota_floor;
        #       хорошо: (health None или > 0) И (remaining None или >= quota_resume);
        #       want True при «плохо», False при «хорошо», иначе None. Молчание проб — не «болен»: пробы пропали -> возврат
        #       DynamicChange(модель, "out", ...) при смене
        ...

    def slow_models(self) -> frozenset[str]:
        # TODO: модели в состоянии «медленная»
        ...

    def excluded_models(self) -> frozenset[str]:
        # TODO: модели в состоянии «недоступна»
        ...

    def signals_of(self, request: RouteRequest) -> Signals:
        # Подключается к PolicyRouter как signals_of. Не меняет состояние.
        # TODO: budget_state = budget_state_of(request), если задана (исключение -> logger.exception и NORMAL);
        #       иначе NORMAL. Бюджет НЕ зависит от флагов динамики: он появился в уроке 3.4
        # TODO: live_latency_s: только если включены FLAG_DYNAMIC и FLAG_LATENCY; в словарь — модели из slow_models(),
        #       для которых на доске есть СВЕЖЕЕ показание latency_s (устаревшее не передаём: статика лучше выдумки)
        # Вернуть Signals(budget_state=..., live_latency_s=...)
        ...

    def admissible_of(self, request: RouteRequest, decision: RouteDecision) -> list[str]:
        # Подключается к PolicyRouter как admissible_of: кандидаты на выбор.
        # TODO: [decision.model] и decision.fallback_model (если есть и не совпадает); порядок сохранить
        # TODO: если включены FLAG_DYNAMIC и FLAG_HEALTH — убрать модели из excluded_models(); если не осталось никого,
        #       вернуть исходный список (пустой выбор хуже плохого: дальше работают запасные цепочки урока 6.1)
        ...

    def factors(self) -> dict[str, float]:
        # TODO: нет комплекта или не включены FLAG_DYNAMIC и FLAG_PRICES -> {}; иначе
        #       price_factors(раздел models комплекта, self.baseline_models, fx_now=board.get("fx_rub_per_usd", "USD"))
        #       (раздел не словарь -> {})
        ...

    def profiles(self) -> dict[str, dict[str, ModelProfile]]:
        # TODO: reprice_profiles(self.base_profiles, self.factors()): профили с актуальными ценами
        ...

    def route(self, request: RouteRequest) -> RouteDecision:
        # TODO: base не привязан -> RuntimeError; decision = self.base.route(request) (исключения не перехватывать)
        # TODO: метки, в таком порядке: f"cfg:{версия комплекта}" (если комплект есть); если главный флаг выключен — "dyn:off",
        #       иначе "dyn:slow:<модель>" для каждой slow_models() и "dyn:out:<модель>" для каждой excluded_models()
        #       (модели по алфавиту)
        # TODO: меток нет -> вернуть decision (тот же объект); иначе dataclasses.replace с reason = прежняя + ";" + метки
        #       через ";" (прежняя причина пуста — без ведущей ";")
        ...

    def status(self) -> dict:
        # Для GET /metrics/dynamic.
        # TODO: {"config": store.status(), "slow": отсортированный список, "out": отсортированный список,
        #        "factors": {модель: множитель с 4 знаками}, "flips": {модель: число переключений обоих состояний}}
        ...
