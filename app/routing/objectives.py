from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Collection, Iterable, Mapping

from app.routing.budget import BLOCK, BLOCKED_MODEL, DOWNGRADE, NORMAL
from app.routing.capabilities import NO_MODEL
from app.routing.router import RouteDecision, RouteRequest, Router


__all__ = [
    "DEFAULT_POLICIES_PATH",
    "DEFAULT_PROFILES_PATH",
    "OBJECTIVES",
    "REQUEST_CLASSES",
    "DEFAULT_CLASS",
    "MIN_CHARS_PER_TOKEN",
    "CONTEXT_MARGIN",
    "TOLERANCE",
    "RELAXABLE",
    "REASON_POLICY",
    "REASON_SUBSTITUTED",
    "REASON_SUBSTITUTION_REJECTED",
    "PolicyError",
    "normalize",
    "ModelProfile",
    "load_profiles",
    "pareto_front",
    "dominated_by",
    "Objective",
    "Policy",
    "RequestNeeds",
    "Signals",
    "check_constraints",
    "ScoredModel",
    "Scoring",
    "score_models",
    "implied_prices",
    "winner_stability",
    "PolicyBook",
    "policies_from_dict",
    "load_policies",
    "make_tier_of",
    "needs_from_requirements",
    "PolicyRouter",
]

logger = logging.getLogger(__name__)

DEFAULT_POLICIES_PATH = Path(__file__).with_name("policies.yaml")
DEFAULT_PROFILES_PATH = Path(__file__).with_name("model_profiles.yaml")

OBJECTIVES = ("quality", "cost", "latency")           # критерии функции полезности
REQUEST_CLASSES = ("simple", "medium", "complex")     # классы запросов (урок 1.2)
DEFAULT_CLASS = "complex"                             # класс неизвестен — как у сложного («неясный запрос — выше»)

# Для оценки длины запроса без знания модели берём самый «тяжёлый» токенизатор (зарубежная модель, урок 2.1)
# и запас на расхождения токенизаторов (урок 5.2): лучше завысить число токенов, чем пропустить переполнение.
MIN_CHARS_PER_TOKEN = 2.4
CONTEXT_MARGIN = 1.1

TOLERANCE = 1e-9    # допуск при сравнении долей, секунд и рублей с порогами (ошибки округления float)

# Какое ограничение можно ослабить осознанно, если допустимой модели нет (как в уроке 5.2).
# ПДн, изображения и контекст ослаблять нельзя никогда.
RELAXABLE = frozenset({"quality"})

REASON_POLICY = "policy"                                  # policy:<уровень>:<модель> или policy:<уровень>:none:<коды>
REASON_SUBSTITUTED = "substituted"                        # substituted:<источник>:<модель>
REASON_SUBSTITUTION_REJECTED = "substitution_rejected"    # substitution_rejected:<источник>:<модель>:<коды>


class PolicyError(ValueError):
    """Политики или профили моделей составлены неверно. Сообщение называет уровень или модель и поле."""


# --- Нормировка ---------------------------------------------------------------------------------------

def normalize(value: float, worst: float, best: float) -> float:
    # Линейная нормировка критерия в [0, 1]: worst -> 0 баллов, best -> 1 балл, между ними пропорционально,
    # за границами значение обрезается. Работает в обе стороны: для цены worst > best.
    # TODO: worst == best, нечисловые значения (bool числом не считается) или NaN -> ValueError
    # TODO: (value - worst) / (best - worst), затем обрезать до [0, 1]
    ...


# --- Профили моделей и фронт Парето --------------------------------------------------------------------

@dataclass(frozen=True)
class ModelProfile:
    """Что известно о модели для ОДНОГО класса запросов: три критерия и факты для жёстких ограничений."""

    name: str
    quality: float                       # доля верных ответов, 0..1
    cost_rub: float                      # цена одной попытки, ₽
    latency_s: float                     # полное время ответа, с (медиана)
    personal_data_allowed: bool = True   # можно ли отправлять персональные данные (152-ФЗ)
    images: bool = False                 # принимает ли изображения
    max_context: int = 16000             # вход + выход, токенов
    batch_multiplier: float = 1.0        # во сколько раз пакетная обработка дешевле (0.5 — вдвое)

    def __post_init__(self) -> None:
        # TODO: PolicyError с именем модели: пустое name; quality вне [0, 1]; cost_rub < 0; latency_s <= 0;
        #       max_context не целое > 0; batch_multiplier вне (0, 1]; personal_data_allowed / images не bool;
        #       числа — только int или float (bool числом не считается)
        ...


def load_profiles(
    path: str | Path = DEFAULT_PROFILES_PATH,
    *,
    include_disabled: bool = False,
) -> dict[str, dict[str, ModelProfile]]:
    # Результат: класс запроса -> имя модели -> профиль; порядок моделей — как в файле.
    # TODO: прочитать YAML (import yaml внутри функции; yaml.safe_load, файл в UTF-8)
    # TODO: верхний уровень — словарь с обязательным непустым models; пустой файл или не словарь -> PolicyError
    # TODO: у модели обязательны personal_data_allowed, images, max_context, classes; необязательны
    #       batch_multiplier (по умолчанию 1.0) и enabled (по умолчанию True)
    # TODO: classes — ровно REQUEST_CLASSES, у каждого класса ровно quality, cost_rub, latency_s
    # TODO: модели с enabled: false пропускаются, если не include_disabled
    # TODO: любая ошибка формата -> PolicyError, а не KeyError/TypeError/AttributeError
    ...


def _dominates(a: ModelProfile, b: ModelProfile) -> bool:
    # TODO: a обходит b: качество не ниже, цена не выше, задержка не выше, и хотя бы по одному критерию строго лучше
    #       (одинаковые профили друг друга не обходят)
    ...


def pareto_front(profiles: Iterable[ModelProfile]) -> list[str]:
    # Фронт Парето: модели, которых не обходит ни одна другая по всем трём критериям сразу.
    # Цена здесь — cost_rub без пакетной скидки. Чистая функция.
    # TODO: имена моделей фронта в порядке входа; повтор имени -> ValueError
    ...


def dominated_by(profiles: Iterable[ModelProfile]) -> dict[str, list[str]]:
    # TODO: для каждой обойдённой модели — имена моделей, которые её обходят (в порядке входа);
    #       моделей фронта в результате нет
    ...


# --- Политика ------------------------------------------------------------------------------------------

def _by_class(value: Any, request_class: str) -> float | None:
    # Значение может быть числом (для всех классов) или словарём «класс -> число».
    # TODO: None -> None; число -> float(value); словарь -> value[request_class], иначе value["*"], иначе None
    ...


@dataclass(frozen=True)
class Objective:
    """Один критерий функции полезности: вес и шкала нормировки."""

    name: str                              # из OBJECTIVES
    weight: float                          # относительная важность, >= 0
    best: float                            # значение критерия, которое даёт 1 балл
    worst: float | Mapping[str, float]     # значение, которое даёт 0 баллов; можно задать по классам запросов

    def __post_init__(self) -> None:
        # TODO: PolicyError: name не из OBJECTIVES; weight не число или < 0; worst == best (для каждого класса)
        ...

    def worst_for(self, request_class: str) -> float:
        # TODO: через _by_class; значения для класса нет -> PolicyError
        ...


@dataclass(frozen=True)
class Policy:
    """Политика маршрутизации одного уровня обслуживания: веса и шкалы + жёсткие ограничения."""

    tier: str
    objectives: tuple[Objective, ...]                        # ровно по одному на каждый критерий из OBJECTIVES
    min_quality: float | Mapping[str, float] = 0.0           # жёсткий порог доли верных ответов
    max_latency_s: float | Mapping[str, float] | None = None   # жёсткий потолок времени ответа
    max_cost_rub: float | Mapping[str, float] | None = None    # жёсткий потолок цены запроса
    allowed_models: frozenset[str] | None = None             # белый список моделей; None — любые
    batch: bool = False                                      # пакетная обработка: цена умножается на batch_multiplier
    budget_boost: float = 1.0                                # во сколько раз растёт вес цены, когда бюджет под давлением
    allow_relax: bool = False                                # можно ли ослабить порог качества, если допустимой модели нет
    title: str = ""

    def __post_init__(self) -> None:
        # TODO: PolicyError с названием уровня: пустое tier; objectives не по одному на каждый критерий;
        #       сумма весов <= 0; min_quality (число или значения словаря) вне [0, 1];
        #       max_latency_s / max_cost_rub, если заданы, <= 0; allowed_models пуст (None допустим);
        #       budget_boost < 1; batch или allow_relax не bool
        ...

    def objective(self, name: str) -> Objective:
        # TODO: критерий по имени; нет такого -> KeyError
        ...

    def weights(self, pressure: bool = False) -> dict[str, float]:
        # TODO: веса, нормированные на сумму 1: {"quality": ..., "cost": ..., "latency": ...}
        # TODO: pressure=True (бюджет под давлением) -> ПЕРЕД нормировкой вес цены умножается на budget_boost
        ...

    def with_weights(self, weights: Mapping[str, float]) -> Policy:
        # TODO: копия политики с другими весами (ключи ровно OBJECTIVES); шкалы и ограничения те же;
        #       исходную политику не менять (dataclasses.replace)
        ...

    def min_quality_for(self, request_class: str) -> float:
        # TODO: порог для класса; не задан -> 0.0
        ...

    def max_latency_for(self, request_class: str) -> float | None:
        # TODO: потолок задержки для класса или None
        ...

    def max_cost_for(self, request_class: str) -> float | None:
        # TODO: потолок цены для класса или None
        ...


# --- Жёсткие ограничения и оценка ---------------------------------------------------------------------

@dataclass(frozen=True)
class RequestNeeds:
    """Что нужно запросу от модели независимо от уровня обслуживания (факты, а не пожелания)."""

    personal_data: bool = False   # в запросе или ответе инструмента есть ПДн
    image: bool = False           # приложено изображение
    tokens: int = 0               # оценка входа и ожидаемого выхода вместе, токенов


@dataclass(frozen=True)
class Signals:
    """Динамические входы: состояние бюджета (урок 3.4) и живая задержка моделей (урок 4.4)."""

    budget_state: str = NORMAL                                           # NORMAL / DOWNGRADE / BLOCK
    live_latency_s: Mapping[str, float] = field(default_factory=dict)    # модель -> медиана окна, с

    @property
    def pressure(self) -> bool:
        # TODO: True, если бюджет под давлением: состояние DOWNGRADE или BLOCK
        ...


def check_constraints(
    profile: ModelProfile,
    policy: Policy,
    request_class: str,
    needs: RequestNeeds | None = None,
    *,
    latency_s: float | None = None,
    ignore: Collection[str] = (),
) -> list[str]:
    # Чистая функция: какие жёсткие ограничения модель нарушает. Пустой список — модель допустима.
    # Её же вызывают при выборе и при проверке ЛЮБОЙ замены модели (бюджет, защита задержки).
    # TODO: коды в таком порядке (каждый не более одного раза):
    #   "allowed_models" — policy.allowed_models задан, а имени модели в нём нет;
    #   "personal_data"  — needs.personal_data, а модели ПДн нельзя;
    #   "modality:image" — needs.image, а модель изображения не принимает;
    #   "context"        — needs.tokens > profile.max_context;
    #   "quality"        — profile.quality ниже порога min_quality_for(класс) (с допуском TOLERANCE);
    #   "latency"        — время (latency_s, а если не передано — profile.latency_s) выше max_latency_for(класс);
    #   "cost"           — эффективная цена выше max_cost_for(класс); эффективная цена = cost_rub, умноженная на
    #                      batch_multiplier, если policy.batch
    # TODO: ignore — коды, которые не проверяются (только из RELAXABLE, иначе ValueError): так ослабляют порог качества
    # TODO: needs=None — запрос без особых требований
    ...


@dataclass(frozen=True)
class ScoredModel:
    name: str
    utility: float                 # полезность, 0..1
    parts: Mapping[str, float]     # вклад каждого критерия: вес * балл (сумма равна utility)
    cost_rub: float                # эффективная цена, ₽
    latency_s: float               # использованная задержка (живая, если есть, иначе из профиля), с
    quality: float = 0.0           # доля верных ответов из профиля


@dataclass(frozen=True)
class Scoring:
    ranked: tuple[ScoredModel, ...] = ()                                  # допустимые модели от лучшей к худшей
    rejected: Mapping[str, tuple[str, ...]] = field(default_factory=dict)  # имя -> коды нарушений

    @property
    def best(self) -> ScoredModel | None:
        # TODO: первая из ranked или None
        ...

    @property
    def margin(self) -> float | None:
        # TODO: разница полезности первой и второй модели; допустимых моделей меньше двух -> None
        ...


def score_models(
    profiles: Iterable[ModelProfile],
    policy: Policy,
    request_class: str,
    needs: RequestNeeds | None = None,
    signals: Signals | None = None,
    relax: bool = False,
) -> Scoring:
    # Чистая функция: не обращается к сети и не меняет аргументы.
    # TODO: повтор имени модели -> ValueError
    # TODO: веса = policy.weights(pressure=signals.pressure); signals=None — нейтральные сигналы
    # TODO: задержка модели = signals.live_latency_s[имя], если есть, иначе profile.latency_s
    # TODO: модель с нарушениями check_constraints (с этой задержкой) -> rejected[имя] = коды, в оценку не идёт
    # TODO: остальным: балл по критерию = normalize(значение, objective.worst_for(класс), objective.best);
    #       значения — quality, эффективная цена (см. check_constraints), задержка;
    #       вклад = вес * балл; полезность = сумма вкладов
    # TODO: порядок: по убыванию полезности, затем по возрастанию цены, затем по имени
    # TODO: relax=True — порог качества не проверяется (check_constraints(..., ignore=RELAXABLE)), а порядок другой:
    #       «лучшая из слабых» — по убыванию качества, затем полезности, затем по возрастанию цены, затем по имени
    ...


def implied_prices(policy: Policy, request_class: str) -> dict[str, float]:
    # Какой обменный курс на самом деле записан в весах и шкалах: сколько рублей политика готова платить
    # за 1 п.п. качества и за 1 секунду. Вес критерия на единицу его шкалы: w / |worst - best|.
    # TODO: {"rub_per_pp": ..., "rub_per_second": ...}:
    #       рубли за п.п. = (вес качества на единицу шкалы / 100) / (вес цены на единицу шкалы);
    #       рубли за секунду = (вес задержки на единицу шкалы) / (вес цены на единицу шкалы)
    # TODO: вес цены равен нулю -> ValueError (обменного курса нет). Веса — policy.weights() без давления
    ...


def winner_stability(
    profiles: Iterable[ModelProfile],
    policy: Policy,
    request_class: str,
    needs: RequestNeeds | None = None,
    signals: Signals | None = None,
    step: float = 0.1,
) -> float:
    # Насколько выбор устойчив к ошибкам в весах: доля сетки весов, на которой победитель тот же.
    # TODO: 0 < step <= 1 и 1 / step — целое число (с допуском), иначе ValueError
    # TODO: перебрать все тройки весов (качество, цена, задержка), кратные step, с суммой 1 (включая нули);
    #       для каждой — score_models с policy.with_weights(...); сравнить победителя с победителем исходной
    #       политики (None == None — совпадение); вернуть долю совпадений
    ...


# --- Набор политик из YAML ---------------------------------------------------------------------------------

@dataclass(frozen=True)
class PolicyBook:
    """Политики всех уровней обслуживания и привязка подразделений к уровням."""

    tiers: Mapping[str, Policy]
    default_tier: str
    departments: Mapping[str, str] = field(default_factory=dict)   # подразделение -> уровень

    def __post_init__(self) -> None:
        # TODO: PolicyError: tiers пуст; default_tier не из tiers; в departments указан неизвестный уровень
        ...

    def policy(self, tier: str | None) -> Policy:
        # TODO: политика уровня; None или неизвестный уровень -> политика уровня по умолчанию
        #       (для неизвестного непустого имени — ещё logger.warning)
        ...


def policies_from_dict(raw: Mapping[str, Any]) -> PolicyBook:
    # TODO: верхний уровень — только version (необязателен), default_tier, scales, tiers, assignments (необязателен)
    # TODO: scales — ровно OBJECTIVES, у каждого ровно worst и best; worst — число или словарь по классам
    # TODO: уровень: обязателен weights (ровно OBJECTIVES); необязательны title, min_quality, max_latency_s,
    #       max_cost_rub, allowed_models (список -> frozenset), batch, budget_boost, allow_relax; лишний ключ -> PolicyError
    # TODO: Objective для каждого критерия = вес уровня + шкала из scales (общая для всех уровней)
    # TODO: assignments.departments — словарь «подразделение -> уровень»
    # TODO: любая ошибка формата -> PolicyError с названием уровня, а не KeyError/TypeError/AttributeError
    ...


def load_policies(path: str | Path = DEFAULT_POLICIES_PATH) -> PolicyBook:
    # TODO: прочитать YAML (import yaml внутри функции; yaml.safe_load, файл в UTF-8)
    # TODO: пустой файл или не словарь на верхнем уровне -> PolicyError; вернуть policies_from_dict(...)
    ...


def make_tier_of(
    book: PolicyBook,
    user_overrides: Mapping[str, str] | None = None,
) -> Callable[[RouteRequest], str]:
    # Уровень запроса: сначала по сотруднику (группа «руководство» приходит из каталога пользователей),
    # затем по подразделению, иначе уровень по умолчанию.
    # TODO: вернуть функцию request -> имя уровня:
    #       request.user_id в user_overrides -> этот уровень; иначе request.department в book.departments -> его уровень;
    #       иначе book.default_tier
    # TODO: уровень из user_overrides, которого нет в book.tiers, -> PolicyError при создании функции
    ...


def needs_from_requirements(requirements: Any) -> RequestNeeds:
    # Адаптер к Requirements из урока 5.2 (достаточно любого объекта с такими атрибутами).
    # TODO: personal_data = requirements.personal_data; image = "image" in requirements.modalities
    # TODO: tokens = ceil(input_chars * CONTEXT_MARGIN / MIN_CHARS_PER_TOKEN) + max_output_tokens
    #       (0 знаков на входе -> 0 входных токенов)
    ...


# --- Маршрутизатор с политикой -------------------------------------------------------------------------------

class PolicyRouter(Router):
    """Выбирает модель среди допустимых по функции полезности уровня обслуживания.

    Стоит после ModelRouter (жёсткий фильтр возможностей, урок 5.2) и до пути и защиты задержки.
    Замену модели от бюджета или защиты задержки принимает только через substitute().
    """

    def __init__(
        self,
        base: Router,
        book: PolicyBook,
        profiles: Mapping[str, Mapping[str, ModelProfile]],
        tier_of: Callable[[RouteRequest], str] | None = None,
        needs_of: Callable[[RouteRequest, RouteDecision], RequestNeeds] | None = None,
        admissible_of: Callable[[RouteRequest, RouteDecision], Collection[str]] | None = None,
        signals_of: Callable[[RouteRequest], Signals] | None = None,
    ) -> None:
        # TODO: сохранить аргументы в атрибуты с теми же именами; tier_of=None -> make_tier_of(book)
        # TODO: profiles — класс -> модель -> профиль; в нём должны быть все REQUEST_CLASSES, иначе PolicyError
        # TODO: self.default_model = getattr(base, "default_model", "strong-default"); super().__init__ не вызывать
        ...

    def _context(self, request: RouteRequest, decision: RouteDecision) -> tuple[str, Policy, str, RequestNeeds, Signals]:
        # Всё, что нужно для выбора и для проверки замены. Сбои вспомогательных функций не роняют запрос:
        # TODO: tier_of бросила исключение -> logger.exception(...), уровень по умолчанию; неизвестный уровень -> по умолчанию
        # TODO: класс = decision.request_class, если он из REQUEST_CLASSES, иначе DEFAULT_CLASS
        # TODO: needs_of бросила исключение -> logger.exception(...) и считать, что ПДн ЕСТЬ
        #       (RequestNeeds(personal_data=True)): ломаемся в безопасную сторону, как в уроке 5.2;
        #       needs_of не задана -> RequestNeeds()
        # TODO: signals_of бросила исключение -> logger.exception(...) и нейтральные Signals();
        #       не задана -> Signals()
        # Вернуть (имя уровня, политика, класс, потребности, сигналы)
        ...

    def route(self, request: RouteRequest) -> RouteDecision:
        # 1. decision = self.base.route(request) (исключения базового маршрутизатора не перехватывать)
        # 2. модель решения — NO_MODEL или BLOCKED_MODEL: вернуть decision как есть (тот же объект): выбирать нечего
        # 3. кандидаты: admissible_of(request, decision), если задана (исключение -> logger.exception и
        #    только decision.model); иначе имена decision.model и decision.fallback_model (без None)
        # 4. профили кандидатов для класса запроса; кандидаты без профиля пропускаются (logger.warning);
        #    ни у одного нет профиля -> вернуть decision с reason + ";policy:<уровень>:no_profile"
        # 5. scoring = score_models(профили, политика, класс, needs, signals)
        # 6. допустимых нет и policy.allow_relax -> повторить score_models(..., relax=True): есть лучшая из слабых ->
        #    выбрать её, а к причине добавить ":relaxed" (после модели, до ":budget")
        # 6б. допустимых нет по-прежнему -> model=NO_MODEL, fallback_model=None, reason = прежняя + ";" +
        #    f"policy:{уровень}:none:" + коды нарушений ВСЕХ кандидатов через запятую (уникальные, по алфавиту)
        # 7. иначе dataclasses.replace(decision, model=лучшая, fallback_model=вторая или None,
        #    reason=прежняя + ";" + f"policy:{уровень}:{модель}"); если сигналы под давлением — к причине
        #    добавить ":budget". Прежняя причина пуста — без ведущей ";"
        # 8. одна строка журнала на запрос: "policy_decision " + JSON (ensure_ascii=False) с полями request_id, tier,
        #    request_class, model, utility (4 знака), margin (4 знака или null), pressure. Текста запроса в журнале нет:
        #    в нём бывают персональные данные
        # 9. request и исходное решение не менять, к сети не обращаться
        ...

    def substitute(
        self,
        request: RouteRequest,
        decision: RouteDecision,
        new_model: str,
        source: str,
    ) -> RouteDecision:
        # Замена модели, которую хочет сделать другой компонент: лестница бюджета (урок 3.4) или защита
        # задержки (урок 4.4). Закрывает долг урока 5.3: жёсткие ограничения проверяются после ЛЮБОЙ замены.
        # TODO: source пуст -> ValueError
        # TODO: new_model == decision.model -> вернуть decision (тот же объект)
        # TODO: нарушения = check_constraints(профиль new_model для класса, политика, класс, needs,
        #       latency_s = живая задержка из сигналов, если есть); профиля нет -> нарушение "no_profile"
        # TODO: нарушений нет -> replace(decision, model=new_model, fallback_model=None, если запасная совпала
        #       с new_model, иначе прежняя; reason = прежняя + ";" + f"substituted:{source}:{new_model}")
        # TODO: нарушения есть -> заменить НЕЛЬЗЯ: вернуть decision с прежней моделью и reason = прежняя + ";" +
        #       f"substitution_rejected:{source}:{new_model}:" + коды через запятую (в порядке check_constraints).
        #       Что делать дальше (ждать, отказать), решает вызывающий: сам substitute модель не выбирает
        ...
