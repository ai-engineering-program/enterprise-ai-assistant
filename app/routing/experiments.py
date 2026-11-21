from __future__ import annotations

import logging
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Collection, Iterable, Mapping, Sequence

from app.routing.budget import BLOCKED_MODEL
from app.routing.capabilities import NO_MODEL
from app.routing.objectives import REQUEST_CLASSES
from app.routing.router import RouteDecision, RouteRequest, Router


__all__ = [
    "DEFAULT_EXPERIMENTS_PATH",
    "ARM_CONTROL",
    "ARM_TREATMENT",
    "ARM_REJECTED",
    "ARMS",
    "KIND_CANARY",
    "KIND_AB",
    "KIND_EXPLORATION",
    "KINDS",
    "UNIT_USER",
    "UNIT_DIALOG",
    "UNITS",
    "STATUS_RUNNING",
    "STATUS_PAUSED",
    "STATUS_STOPPED",
    "STATUSES",
    "SHARE_BUCKETS",
    "CANARY_STAGES",
    "MAX_EXPLORATION_SHARE",
    "NEVER_EXPLORE_TIERS",
    "ACTION_COLLECT",
    "ACTION_STOP",
    "ACTION_PROMOTE",
    "REASON_EXPERIMENT",
    "ExperimentError",
    "Experiment",
    "bucket_of",
    "assign",
    "next_stage",
    "required_sample_size",
    "experiments_from_dict",
    "load_experiments",
    "default_unit_of",
    "experiment_arm",
    "CanaryRouter",
    "StopRule",
    "ArmMetrics",
    "StopDecision",
    "ExperimentStats",
    "ThompsonBandit",
]

logger = logging.getLogger(__name__)

DEFAULT_EXPERIMENTS_PATH = Path(__file__).with_name("experiments.yaml")

# Группы эксперимента. ARM_REJECTED — запрос назначен в пробную группу, но проверка ограничений не пропустила
# замену, и ответила контрольная модель: в анализ такой запрос не входит ни в одну из групп.
ARM_CONTROL = "control"
ARM_TREATMENT = "treatment"
ARM_REJECTED = "rejected"
ARMS = (ARM_CONTROL, ARM_TREATMENT)

KIND_CANARY = "canary"            # канареечный выпуск новой модели: доля растёт по ступеням
KIND_AB = "ab"                    # A/B-сравнение двух маршрутов на постоянной доле
KIND_EXPLORATION = "exploration"  # исследование: малая доля ради данных о маршруте, где мы не ездим
KINDS = (KIND_CANARY, KIND_AB, KIND_EXPLORATION)

UNIT_USER = "user"      # случайность по сотруднику: опыт человека не «мигает» между моделями
UNIT_DIALOG = "dialog"  # случайность по диалогу: вся беседа идёт на одной модели
UNITS = (UNIT_USER, UNIT_DIALOG)

STATUS_RUNNING = "running"
STATUS_PAUSED = "paused"    # новых назначений нет: все запросы идут на контрольную модель
STATUS_STOPPED = "stopped"  # эксперимент завершён
STATUSES = (STATUS_RUNNING, STATUS_PAUSED, STATUS_STOPPED)

SHARE_BUCKETS = 10_000                              # доля хранится с точностью 0,01%
CANARY_STAGES = (0.01, 0.05, 0.25, 0.50, 1.0)       # ступени канареечного выпуска (урок 7.2)
MAX_EXPLORATION_SHARE = 0.02                        # потолок доли исследования: не больше 2% трафика
NEVER_EXPLORE_TIERS = frozenset({"executive", "legal"})   # на этих уровнях обслуживания не экспериментируем

ACTION_COLLECT = "collect"   # данных мало или вывод пока не сделать: продолжаем набирать
ACTION_STOP = "stop"         # пробная группа ухудшает результат: остановить, вернуть долю 0
ACTION_PROMOTE = "promote"   # ухудшения нет, можно переходить на следующую ступень

REASON_EXPERIMENT = "experiment"   # experiment:<имя>:<группа>


class ExperimentError(ValueError):
    """Эксперимент задан неверно. Сообщение называет эксперимент и поле."""


# --- Описание эксперимента -----------------------------------------------------------------------------

@dataclass(frozen=True)
class Experiment:
    """Один эксперимент: какую долю единиц случайности перевести с контрольной модели на пробную."""

    name: str
    salt: str                                   # соль: у каждого эксперимента своя, иначе назначения коррелируют
    control_model: str
    treatment_model: str
    share: float                                # доля единиц случайности в пробной группе, 0..1
    unit: str = UNIT_USER
    kind: str = KIND_CANARY
    status: str = STATUS_RUNNING
    request_classes: frozenset[str] = frozenset()      # пусто — любые классы
    intents: frozenset[str] = frozenset()              # пусто — любые намерения
    exclude_tiers: frozenset[str] = NEVER_EXPLORE_TIERS
    description: str = ""

    def __post_init__(self) -> None:
        # TODO: ExperimentError с именем эксперимента: пустые name, salt, control_model, treatment_model
        #       (не строки или одни пробелы); control_model == treatment_model; share не число (bool числом
        #       не считается) или вне [0, 1]; unit не из UNITS; kind не из KINDS; status не из STATUSES;
        #       request_classes не подмножество REQUEST_CLASSES;
        #       NEVER_EXPLORE_TIERS не входит в exclude_tiers (руководство и юристы исключены всегда);
        #       kind == KIND_EXPLORATION и share > MAX_EXPLORATION_SHARE (с допуском 1e-12)
        ...

    @property
    def treatment_buckets(self) -> int:
        # TODO: сколько корзин из SHARE_BUCKETS занимает пробная группа: round(share * SHARE_BUCKETS)
        ...

    def with_share(self, share: float) -> Experiment:
        # TODO: копия эксперимента с другой долей (dataclasses.replace); проверки __post_init__ действуют;
        #       исходный объект не менять
        ...


# --- Закреплённое назначение хешированием ----------------------------------------------------------------

def bucket_of(unit_id: str, salt: str) -> int:
    # Номер корзины 0..SHARE_BUCKETS-1: стабильный между вызовами, процессами и перезапусками.
    # TODO: пустой unit_id или salt (после strip) -> ValueError
    # TODO: SHA-256 от UTF-8 строки f"{salt}:{unit_id}"; первые 8 байт как целое (big-endian) % SHARE_BUCKETS
    # TODO: не использовать встроенный hash() (в Python он меняется между запусками) и random
    ...


def assign(unit_id: str, experiment: Experiment) -> str:
    # TODO: пустой unit_id -> ValueError (закрепить нечего), даже если эксперимент не запущен
    # TODO: статус не STATUS_RUNNING -> ARM_CONTROL
    # TODO: bucket_of(unit_id, experiment.salt) < experiment.treatment_buckets -> ARM_TREATMENT, иначе ARM_CONTROL
    # Свойство, которое проверяют тесты: при росте доли единица, однажды попавшая в пробную группу, остаётся в ней
    ...


def next_stage(share: float, stages: Sequence[float] = CANARY_STAGES) -> float | None:
    # TODO: ближайшая ступень строго больше share (с допуском 1e-12); выше последней — None
    # TODO: stages должны строго возрастать, последняя — 1.0, иначе ValueError
    ...


def required_sample_size(
    p_control: float,
    min_detectable_diff: float,
    *,
    z_alpha: float = 1.96,
    z_power: float = 0.84,
) -> int:
    # Сколько единиц случайности нужно в КАЖДОЙ группе, чтобы заметить рост доли «плохих исходов» с p_control
    # на p_control + min_detectable_diff (двусторонняя проверка 5%, мощность 80%).
    # TODO: ValueError, если p_control вне (0, 1), min_detectable_diff <= 0 или p_control + diff >= 1
    # TODO: p2 = p_control + diff; n = (z_alpha + z_power)^2 * (p1(1-p1) + p2(1-p2)) / diff^2; округлить ВВЕРХ
    ...


# --- YAML ---------------------------------------------------------------------------------------------------

def experiments_from_dict(raw: Mapping[str, Any]) -> tuple[Experiment, ...]:
    # TODO: верхний уровень — только version (необязателен) и experiments (словарь «имя -> описание», обязателен)
    # TODO: поля описания: salt, control_model, treatment_model, share — обязательны; необязательны unit, kind,
    #       status, description, scope (словарь с необязательными request_classes и intents — списки),
    #       exclude_tiers (список: к NEVER_EXPLORE_TIERS ДОБАВЛЯЮТСЯ, убрать их нельзя); лишний ключ -> ExperimentError
    # TODO: одинаковая salt у двух экспериментов -> ExperimentError (общая соль даёт коррелированные назначения)
    # TODO: любая ошибка формата -> ExperimentError с именем эксперимента, а не KeyError/TypeError/AttributeError
    # TODO: порядок экспериментов — как в файле (порядок важен: у запроса работает первый подходящий)
    ...


def load_experiments(path: str | Path = DEFAULT_EXPERIMENTS_PATH) -> tuple[Experiment, ...]:
    # TODO: прочитать YAML (import yaml внутри функции; yaml.safe_load, файл в UTF-8)
    # TODO: пустой файл или не словарь на верхнем уровне -> ExperimentError; вернуть experiments_from_dict(...)
    ...


# --- Маршрутизатор с пробной долей ----------------------------------------------------------------------------

def default_unit_of(request: RouteRequest, experiment: Experiment) -> str:
    # TODO: UNIT_USER -> request.user_id; UNIT_DIALOG -> getattr(request, "dialog_id", "")
    #       (поле dialog_id появится у запроса вместе с историей диалога; пока его может не быть)
    # TODO: возвращать строку после strip; нет значения — пустую строку
    ...


def experiment_arm(decision: RouteDecision) -> tuple[str, str] | None:
    # Разбор причины решения: какой эксперимент и какая группа.
    # TODO: среди сегментов reason (разделитель ";") искать сегменты вида "experiment:<имя>:<группа>", где группа —
    #       ARM_CONTROL, ARM_TREATMENT или ARM_REJECTED; взять ПОСЛЕДНИЙ такой; нет — None
    # TODO: сегменты "substituted:experiment:..." и "substitution_rejected:experiment:..." не считать
    ...


class CanaryRouter(Router):
    """Направляет назначенную долю запросов на пробную модель; все ограничения перепроверяются.

    Стоит после PolicyRouter (урок 5.4) и до BudgetRouter. Модель меняет только через policy.substitute():
    ПДн, контекст, изображения и пороги уровня обслуживания проверяются так же, как при замене от бюджета.
    """

    def __init__(
        self,
        base: Router,
        experiments: Iterable[Experiment],
        policy: Any,
        *,
        tier_of: Callable[[RouteRequest], str],
        intent_of: Callable[[str], str | None] | None = None,
        unit_of: Callable[[RouteRequest, Experiment], str] = default_unit_of,
    ) -> None:
        # policy — любой объект с методом substitute(request, decision, new_model, source) -> RouteDecision
        # (на практике PolicyRouter из objectives.py).
        # TODO: сохранить аргументы в атрибуты с теми же именами; experiments — как tuple
        # TODO: self.default_model = getattr(base, "default_model", "strong-default"); super().__init__ не вызывать
        ...

    def _applicable(self, request: RouteRequest, decision: RouteDecision) -> Experiment | None:
        # Первый подходящий эксперимент или None.
        # TODO: эксперимент подходит, если: статус STATUS_RUNNING; decision.model == control_model;
        #       класс решения входит в request_classes (если request_classes задан; класс None не подходит);
        #       намерение, посчитанное intent_of(request.text), входит в intents (если intents задан;
        #       intent_of не задана или бросила исключение -> logger.exception и считать, что не подходит)
        # TODO: уровень обслуживания tier_of(request) не входит в exclude_tiers; tier_of бросила исключение ->
        #       logger.exception и НИ ОДИН эксперимент не подходит (ломаемся в безопасную сторону: руководство
        #       и юристы не должны попасть в опыт из-за сбоя определения уровня)
        ...

    def route(self, request: RouteRequest) -> RouteDecision:
        # 1. decision = self.base.route(request) (исключения базового маршрутизатора не перехватывать)
        # 2. модель решения — NO_MODEL или BLOCKED_MODEL: вернуть decision как есть (тот же объект)
        # 3. experiment = self._applicable(...); нет подходящего — вернуть decision как есть (тот же объект)
        # 4. unit_id = unit_of(request, experiment); исключение или пустая строка -> logger.warning и вернуть
        #    decision как есть: без единицы случайности закрепить назначение нельзя, в опыт запрос не входит
        # 5. arm = assign(unit_id, experiment)
        # 6. ARM_CONTROL: dataclasses.replace(decision, reason=прежняя + ";" + f"experiment:{имя}:control")
        # 7. ARM_TREATMENT: result = self.policy.substitute(request, decision, experiment.treatment_model,
        #    f"experiment:{имя}"); если result.model == treatment_model — группа "treatment", иначе (замену не
        #    пропустили ограничения) — "rejected", модель остаётся прежней. substitute бросил исключение ->
        #    logger.exception и группа "rejected" с прежним решением. К причине result добавить
        #    ";" + f"experiment:{имя}:{группа}"
        # 8. прежняя причина пуста — без ведущей ";"
        # 9. одна строка журнала на запрос: "experiment_assignment " + JSON (ensure_ascii=False) с полями
        #    request_id, experiment, arm, model (модель итогового решения), bucket. Текста запроса и user_id
        #    в журнале нет: в нём бывают персональные данные и идентификаторы людей
        # 10. request и исходное решение не менять, к сети не обращаться
        ...


# --- Метрики и правило остановки ----------------------------------------------------------------------------------

@dataclass(frozen=True)
class StopRule:
    """Правило остановки: сколько данных нужно и какое ухудшение считается недопустимым."""

    min_units: int = 200            # минимум единиц случайности в КАЖДОЙ группе до любого решения
    z_stop: float = 2.326           # остановка: ухудшение значимо (односторонний уровень 99%)
    z_promote: float = 1.645        # переход дальше: верхняя граница ухудшения (односторонний уровень 95%)
    min_harm: float = 0.01          # остановка только если ухудшение не меньше 1 п.п. (доля 0,01)
    tolerance: float = 0.02         # допуск: ухудшение до 2 п.п. считается приемлемым
    max_cost_ratio: float = 1.10    # цена запроса в пробной группе не выше 110% контрольной
    max_latency_ratio: float = 1.25 # p95 задержки в пробной группе не выше 125% контрольной

    def __post_init__(self) -> None:
        # TODO: ValueError: min_units < 1; z_stop или z_promote <= 0; min_harm или tolerance вне [0, 1);
        #       max_cost_ratio или max_latency_ratio < 1
        ...


@dataclass(frozen=True)
class ArmMetrics:
    arm: str
    units: int                 # число единиц случайности (а не запросов!)
    requests: int
    bad_units: int             # единицы, у которых был хотя бы один «плохой исход»
    bad_rate: float            # bad_units / units; 0.0, если единиц нет
    cost_per_request: float    # средняя цена запроса, ₽; 0.0, если запросов нет
    latency_p95_s: float       # p95 задержки по запросам (метод ближайшего ранга), с; 0.0, если запросов нет


@dataclass(frozen=True)
class StopDecision:
    action: str                       # ACTION_COLLECT / ACTION_STOP / ACTION_PROMOTE
    reasons: tuple[str, ...] = ()
    diff: float | None = None         # bad_rate пробной группы минус контрольной
    lower: float | None = None        # diff - z_stop * se
    upper: float | None = None        # diff + z_promote * se


class ExperimentStats:
    """Метрики по группам одного эксперимента. Единица подсчёта — единица случайности (сотрудник или диалог)."""

    def __init__(self, experiment: str) -> None:
        # TODO: сохранить имя; для каждой группы из ARMS: словарь единица -> (запросов, плохой исход ли),
        #       суммарная цена и список задержек
        ...

    def record(
        self,
        unit_id: str,
        arm: str,
        *,
        bad: bool = False,
        cost_rub: float = 0.0,
        latency_s: float = 0.0,
    ) -> None:
        # bad — исход «ответ не помог»: переформулировка, эскалация, брошенный чат, 👎 (сигналы урока 7.1).
        # TODO: arm не из ARMS (в том числе ARM_REJECTED) -> ValueError; пустой unit_id, cost_rub < 0 или
        #       latency_s < 0 -> ValueError
        # TODO: единица уже записана в ДРУГУЮ группу -> ValueError (назначение сломано: единица в двух группах)
        # TODO: у единицы bad накапливается как «хотя бы раз»; запросов, цена и задержки накапливаются
        ...

    def metrics(self, arm: str) -> ArmMetrics:
        # TODO: arm не из ARMS -> ValueError
        # TODO: p95 по методу ближайшего ранга: отсортировать задержки, взять элемент с индексом ceil(0.95 * n) - 1
        ...

    def srm_ok(self, expected_share: float, z_limit: float = 3.0) -> bool:
        # Проверка соотношения групп (sample ratio mismatch): доля единиц в пробной группе должна совпадать
        # с заданной долей; расхождение — признак ошибки в назначении или в сборе данных.
        # TODO: expected_share вне (0, 1) -> ValueError
        # TODO: единиц всего N = n_control + n_treatment; N == 0 -> True
        # TODO: z = (n_treatment / N - s) / sqrt(s * (1 - s) / N); вернуть abs(z) <= z_limit
        ...

    def decide(self, rule: StopRule = StopRule()) -> StopDecision:
        # TODO: единиц в какой-либо группе меньше rule.min_units -> ACTION_COLLECT, reasons ("not_enough_units",),
        #       diff, lower, upper равны None
        # TODO: diff = bad_rate(treatment) - bad_rate(control);
        #       se = sqrt(pt*(1-pt)/nt + pc*(1-pc)/nc); lower = diff - z_stop*se; upper = diff + z_promote*se
        # TODO: причины остановки по порядку: "bad_rate" — diff >= min_harm и lower > 0;
        #       "cost" — цена контроля > 0 и цена пробной группы > цены контроля * max_cost_ratio;
        #       "latency" — p95 контроля > 0 и p95 пробной > p95 контроля * max_latency_ratio
        # TODO: есть хотя бы одна причина -> ACTION_STOP со всеми причинами сразу
        # TODO: иначе upper <= tolerance -> ACTION_PROMOTE; иначе ACTION_COLLECT, reasons ("not_yet_non_inferior",)
        # Здесь нужна оговорка: повторные проверки по ходу набора данных повышают риск ложной остановки —
        # поэтому z_stop выше, чем обычные 1,645, а min_units задаёт минимум.
        ...


# --- Многорукий бандит -----------------------------------------------------------------------------------------

class ThompsonBandit:
    """Выбор маршрута для исследования: выборка Томпсона по Бета-распределению с штрафом за цену.

    Награда — «полезный ответ» (1 или 0, можно дробную), из неё вычитается cost_penalty * цена запроса.
    Случайность внедряется снаружи (rng), чтобы тесты были воспроизводимыми.
    """

    def __init__(
        self,
        arm_costs: Mapping[str, float],
        *,
        cost_penalty: float = 0.0,
        explore_floor: float = 0.0,
        prior: tuple[float, float] = (1.0, 1.0),
        rng: random.Random | None = None,
    ) -> None:
        # arm_costs — маршрут (модель) -> цена запроса, ₽
        # TODO: ValueError: пустой arm_costs; цена < 0; cost_penalty < 0; explore_floor вне [0, 1);
        #       компоненты prior не больше 0
        # TODO: rng=None -> random.Random(); состояние каждого маршрута: (alpha, beta) = prior
        ...

    @property
    def arms(self) -> tuple[str, ...]:
        # TODO: маршруты в порядке, заданном в arm_costs
        ...

    def posterior(self, arm: str) -> tuple[float, float]:
        # TODO: текущие (alpha, beta); неизвестный маршрут -> KeyError
        ...

    def mean(self, arm: str) -> float:
        # TODO: alpha / (alpha + beta)
        ...

    def update(self, arm: str, reward: bool | float) -> None:
        # TODO: reward вне [0, 1] -> ValueError; неизвестный маршрут -> KeyError
        # TODO: alpha += reward; beta += 1 - reward
        ...

    def choose(self, allowed: Collection[str] | None = None) -> str:
        # allowed — маршруты, которые прошли проверку ограничений для ЭТОГО запроса (ПДн, уровень, контекст).
        # TODO: кандидаты = маршруты из allowed в порядке arm_costs (None — все); неизвестное имя в allowed или
        #       пустой список кандидатов -> ValueError
        # TODO: explore_floor > 0 и rng.random() < explore_floor -> кандидат с номером rng.randrange(len(кандидатов))
        #       (равномерная доля исследования: данные о маршруте появляются, даже если апостериорное
        #       распределение уже «решило»). При explore_floor == 0 rng.random() не вызывать
        # TODO: иначе для каждого кандидата по порядку: выборка rng.betavariate(alpha, beta) - cost_penalty * цена;
        #       выбрать максимум; при равенстве — первый по порядку
        ...
