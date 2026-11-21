from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Protocol, Sequence

from app.routing.classifier import (
    CLASSES,
    DEFAULT_CLASS_MODELS,
    DEFAULT_MIN_SIMILARITY,
    DEFAULT_THRESHOLD,
    Prediction,
)
from app.routing.router import DEFAULT_MODEL, RouteDecision, RouteRequest, Router
from app.routing.rules import (
    DEFAULT_CHEAP_MODEL,
    REASON_ATTACHMENTS,
    REASON_DEPARTMENT,
    REASON_KEYWORD,
)


__all__ = [
    "LEVEL_RULES",
    "LEVEL_CLASSIFIER",
    "LEVEL_LLM",
    "LEVEL_NONE",
    "REASON_LEVEL",
    "REASON_TEMPLATE",
    "REASON_LLM",
    "REASON_LEVEL_ERROR",
    "REASON_FALLBACK",
    "REASON_EXHAUSTED",
    "FIRM_RULE_REASONS",
    "STEP_ACCEPTED",
    "STEP_DECLINED",
    "STEP_ERROR",
    "LOG_PREFIX",
    "DEFAULT_LLM_TIMEOUT_S",
    "DEFAULT_LEVEL_COST_RUB",
    "DEFAULT_LEVEL_LATENCY_S",
    "LevelOutcome",
    "CascadeLevel",
    "LevelStep",
    "CascadeTrace",
    "LevelStats",
    "CascadeStats",
    "CascadeRouter",
    "LLMVerdict",
    "LLMRouterClient",
    "parse_llm_verdict",
    "PredictionMemo",
    "make_intent_of",
    "rules_level",
    "classifier_level",
    "llm_level",
    "ThresholdChoice",
    "choose_threshold",
    "CascadeCost",
    "expected_overhead",
    "break_even_error",
    "decided_level",
]

logger = logging.getLogger(__name__)

# Имена уровней каскада: от самого дешёвого к самому дорогому (урок 5.3).
LEVEL_RULES = "rules"
LEVEL_CLASSIFIER = "classifier"
LEVEL_LLM = "llm"
LEVEL_NONE = "none"   # ни один уровень не дал решения

# Основания в reason. Формат: «level:<уровень>;<причина уровня>[;level_error:<уровень>][;cascade_fallback]».
REASON_LEVEL = "level"
REASON_TEMPLATE = "template"             # причина уровня правил: запрос совпал с шаблоном целиком
REASON_LLM = "llm"                       # llm:<класс>
REASON_LEVEL_ERROR = "level_error"       # level_error:<уровень>
REASON_FALLBACK = "cascade_fallback"     # решение взято у уровня, чья уверенность ниже порога
REASON_EXHAUSTED = "cascade_exhausted"   # никто не дал решения: модель по умолчанию

# Правила, которым можно верить без проверки следующим уровнем. «short_plain» и «long_text» (урок 3.1)
# сюда не входят: это эвристики по форме запроса. «personal_data» тоже не входит: персональные данные —
# не оценка сложности, а ограничение на размещение. Правило 3.1 отправляло такой запрос на малую модель
# с неизвестным классом, а ModelRouter (урок 5.2) для неизвестного класса требует рассуждения уровня 2
# и не нашёл бы подходящей модели. Класс определяют дальше, а ограничение накладывает ModelRouter.
FIRM_RULE_REASONS = frozenset({REASON_ATTACHMENTS, REASON_DEPARTMENT, REASON_KEYWORD})

# Статус уровня в одном проходе.
STEP_ACCEPTED = "accepted"   # уровень решил, уверенность не ниже порога
STEP_DECLINED = "declined"   # уровень передал запрос дальше (ответил None или уверенность ниже порога)
STEP_ERROR = "error"         # уровень бросил исключение; для каскада это тоже «передал дальше»

LOG_PREFIX = "cascade_decision "

DEFAULT_LLM_TIMEOUT_S = 1.2

# Цена и задержка одного вызова уровня (на запросе, который до него дошёл). Измерено в «Ладоге» (урок 5.3).
DEFAULT_LEVEL_COST_RUB: Mapping[str, float] = {LEVEL_RULES: 0.0, LEVEL_CLASSIFIER: 0.004, LEVEL_LLM: 0.06}
DEFAULT_LEVEL_LATENCY_S: Mapping[str, float] = {LEVEL_RULES: 0.001, LEVEL_CLASSIFIER: 0.025, LEVEL_LLM: 0.6}


# --- Уровень каскада ------------------------------------------------------------------------------------

@dataclass(frozen=True)
class LevelOutcome:
    """Ответ уровня: решение и уверенность в нём (0..1). Нет ответа — уровень возвращает None."""

    decision: RouteDecision
    confidence: float = 1.0
    intent: str | None = None   # намерение, если уровень его определил (классификатор, LLM-маршрутизатор)

    def __post_init__(self) -> None:
        # TODO: confidence вне [0, 1] -> ValueError
        ...


@dataclass(frozen=True)
class CascadeLevel:
    """Один уровень каскада: имя, функция решения, порог уверенности и цена вызова."""

    name: str
    decide: Callable[[RouteRequest], LevelOutcome | None]
    threshold: float = 0.0     # решение принимается, если outcome.confidence >= threshold
    cost_rub: float = 0.0      # цена вызова одного запроса, ₽
    latency_s: float = 0.0     # ожидаемая задержка вызова, с (для планирования; в работе измеряется)

    def __post_init__(self) -> None:
        # TODO: пустое имя, threshold вне [0, 1], отрицательные cost_rub или latency_s -> ValueError
        ...


@dataclass(frozen=True)
class LevelStep:
    """Что произошло на одном уровне при одном запросе."""

    level: str
    status: str        # STEP_ACCEPTED / STEP_DECLINED / STEP_ERROR
    elapsed_s: float
    cost_rub: float


@dataclass(frozen=True)
class CascadeTrace:
    """След одного прохода по каскаду: итоговое решение и что делал каждый уровень."""

    decision: RouteDecision
    level: str                          # на каком уровне принято решение (LEVEL_NONE, если ни на каком)
    steps: tuple[LevelStep, ...]
    intent: str | None = None
    fallback: bool = False              # решение взято у уровня с уверенностью ниже порога

    @property
    def elapsed_s(self) -> float:
        # TODO: сумма elapsed_s по шагам
        ...

    @property
    def cost_rub(self) -> float:
        # TODO: сумма cost_rub по шагам
        ...


# --- Статистика по уровням -----------------------------------------------------------------------------

@dataclass(frozen=True)
class LevelStats:
    reached: int = 0      # сколько запросов дошло до уровня
    decided: int = 0      # на скольких из них принято итоговое решение (включая резервное)
    declined: int = 0     # сколько уровень передал дальше
    errors: int = 0       # сколько раз бросил исключение
    time_s: float = 0.0   # суммарное время вызовов
    cost_rub: float = 0.0 # суммарная цена вызовов


class CascadeStats:
    """Счётчики по уровням. Потокобезопасны: route вызывается из разных потоков."""

    def __init__(self, levels: Sequence[str]) -> None:
        # TODO: сохранить имена уровней (порядок важен), заготовить счётчики и блокировку threading.Lock
        # TODO: пустой список или повторяющиеся имена -> ValueError
        ...

    @property
    def requests(self) -> int:
        # TODO: сколько трасс записано
        ...

    @property
    def fallbacks(self) -> int:
        # TODO: у скольких запросов решение резервное (trace.fallback)
        ...

    @property
    def exhausted(self) -> int:
        # TODO: у скольких запросов ни один уровень не решил (trace.level == LEVEL_NONE)
        ...

    def record(self, trace: CascadeTrace) -> None:
        # TODO: для каждого шага: reached += 1, time_s и cost_rub накопить; accepted не увеличивает declined,
        #       declined -> declined += 1, error -> errors += 1
        # TODO: trace.level из известных уровней -> decided += 1 у этого уровня
        # TODO: шаг с неизвестным уровнем -> ValueError (ошибка настройки), счётчики при этом не менять
        # TODO: учесть fallbacks и exhausted; всё под блокировкой
        ...

    def level_stats(self, name: str) -> LevelStats:
        # TODO: снимок счётчиков уровня; неизвестное имя -> KeyError
        ...

    def reach_share(self, name: str) -> float:
        # TODO: reached / requests; нет запросов -> 0.0
        ...

    def decided_share(self, name: str) -> float:
        # TODO: decided / requests; нет запросов -> 0.0
        ...

    def mean_overhead_s(self) -> float:
        # TODO: суммарное время всех уровней / requests: накладные расходы маршрутизации на один запрос
        #       (нет запросов -> 0.0)
        ...

    def mean_cost_rub(self) -> float:
        # TODO: суммарная цена всех уровней / requests (нет запросов -> 0.0)
        ...

    def snapshot(self) -> dict[str, Any]:
        # TODO: словарь для журнала и GET /metrics/routing:
        #   {"requests": N, "fallbacks": N, "exhausted": N, "mean_overhead_ms": float (1 знак),
        #    "mean_cost_rub": float (6 знаков),
        #    "levels": {имя: {"reached": N, "decided": N, "declined": N, "errors": N,
        #                     "decided_share": float (4 знака), "reach_share": float (4 знака)}}}
        ...


# --- Каскадный маршрутизатор ---------------------------------------------------------------------------

class CascadeRouter(Router):
    """Гибридный маршрутизатор: уровни от дешёвого к дорогому, каждый решает сам или передаёт дальше."""

    def __init__(
        self,
        levels: Sequence[CascadeLevel],
        default_model: str = DEFAULT_MODEL,
        stats: CascadeStats | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        # TODO: пустой список уровней, повторяющиеся имена -> ValueError
        # TODO: цена уровней не должна убывать (cost_rub[i] <= cost_rub[i+1]): дорогой уровень перед дешёвым — ошибка
        #       настройки -> ValueError
        # TODO: сохранить levels (кортежем), default_model, clock; stats=None -> CascadeStats(имена уровней)
        # TODO: атрибут self.default_model обязателен (на него смотрят обёртки ToolRouter, ModelRouter, BudgetRouter);
        #       super().__init__ не вызывать: он может быть ещё не написан
        ...

    def route_with_trace(self, request: RouteRequest) -> CascadeTrace:
        # Алгоритм (подробности — в тексте урока):
        # 1. Пройти уровни по порядку. На каждом: t0 = clock(); outcome = level.decide(request); elapsed = clock() - t0
        #    (ровно два вызова clock на уровень). Исключение уровня: logger.exception(...), статус STEP_ERROR,
        #    уровень считается «передал дальше»; запрос не падает.
        # 2. Цена шага — level.cost_rub, даже если уровень упал или передал (вызов уже оплачен).
        # 3. outcome есть и outcome.confidence >= level.threshold -> STEP_ACCEPTED, дальше не идти.
        #    outcome None -> STEP_DECLINED. outcome есть, но уверенность ниже порога -> STEP_DECLINED, но
        #    запомнить как «резервное» (более поздний уровень перекрывает более раннего).
        # 4. Никто не принял: есть резервное -> взять его (fallback=True, reason добавит REASON_FALLBACK);
        #    резервного нет -> RouteDecision(model=self.default_model, request_class=None) и level=LEVEL_NONE.
        # 5. reason итогового решения: f"level:{уровень}" + ";" + прежняя причина решения (если не пуста) +
        #    ";level_error:<имя>" для каждого упавшего уровня (в порядке прохода) + ";cascade_fallback" при
        #    резервном решении. Для LEVEL_NONE: "level:none;cascade_exhausted" (+ ошибки уровней).
        #    Остальные поля решения (model, request_class, tool, fallback_model) не менять: dataclasses.replace.
        # 6. intent трассы — intent принятого (или резервного) ответа.
        # 7. stats.record(trace); в журнал: logger.info(LOG_PREFIX + json.dumps(...)) с полями request_id, level,
        #    model, request_class, reason, fallback, elapsed_ms (1 знак), steps (["rules:declined", ...]).
        #    Текст запроса в журнал НЕ писать: в нём бывают персональные данные.
        # 8. request не изменять, к сети напрямую не обращаться (сеть — только внутри уровней)
        ...

    def route(self, request: RouteRequest) -> RouteDecision:
        # TODO: решение из route_with_trace(request)
        ...


# --- LLM-маршрутизатор: интерфейс и разбор ответа -------------------------------------------------------

@dataclass(frozen=True)
class LLMVerdict:
    """Вердикт LLM-маршрутизатора: класс запроса и, если модель его назвала, намерение."""

    request_class: str
    intent: str | None = None

    def __post_init__(self) -> None:
        # TODO: request_class не из CLASSES -> ValueError
        ...


class LLMRouterClient(Protocol):
    """Клиент LLM-маршрутизатора. Реализацию (малая модель с короткой инструкцией) подключает приложение;
    в тестах — подмена. Таймаут и сетевые ошибки клиент не скрывает: каскад их перехватит."""

    def classify(self, text: str, timeout_s: float) -> LLMVerdict: ...


def parse_llm_verdict(raw: str) -> LLMVerdict:
    # Модель отвечает текстом, а не объектом: ответ нужно разобрать и проверить.
    # TODO: взять подстроку от первой «{» до последней «}» (модель может добавить ```json или пояснение)
    # TODO: json.loads; не объект или нет поля "class" -> ValueError
    # TODO: класс: строка, приводится к нижнему регистру и очищается от пробелов; не из CLASSES -> ValueError
    # TODO: поле "intent" необязательно: строка (очищенная от пробелов) или None; пустая строка -> None;
    #       не строка -> ValueError
    # TODO: ошибки разбора JSON тоже должны быть ValueError (json.JSONDecodeError им и является)
    ...


# --- Общий расчёт эмбеддинга ---------------------------------------------------------------------------

class PredictionMemo:
    """Запоминает результат классификатора по тексту, чтобы эмбеддинг запроса считался один раз.

    Класс (3.3) и намерение (5.1) берутся из одного Prediction; без общей памяти ToolRouter и ClassifierRouter
    считали бы вектор запроса дважды.
    """

    def __init__(self, classifier: Any, max_size: int = 256) -> None:
        # TODO: max_size < 1 -> ValueError
        # TODO: сохранить classifier (нужен только метод predict(text) -> Prediction), заготовить
        #       OrderedDict для LRU, счётчики попаданий и промахов и блокировку
        ...

    @property
    def hits(self) -> int:
        # TODO: сколько раз результат взят из памяти
        ...

    @property
    def misses(self) -> int:
        # TODO: сколько раз вызывали classifier.predict (неудачные вызовы тоже считаются)
        ...

    def __len__(self) -> int:
        # TODO: сколько текстов сейчас в памяти
        ...

    def predict(self, text: str) -> Prediction:
        # TODO: текст в памяти -> hits += 1, обновить «свежесть», вернуть тот же объект
        # TODO: иначе misses += 1, classifier.predict(text), положить в память, при переполнении выбросить самый
        #       давний; исключение классификатора пробросить и НЕ запоминать
        # TODO: тяжёлый вызов classifier.predict не держать под блокировкой
        ...

    def intent_of(self, text: str) -> str | None:
        # TODO: намерение из predict(text) (UNKNOWN_INTENT возвращать как есть)
        ...


def make_intent_of(
    memo: PredictionMemo,
    template_matcher: Callable[[str], str | None] | None = None,
    template_intent: str = "smalltalk",
) -> Callable[[str], str | None]:
    # TODO: вернуть функцию text -> намерение для ToolRouter и ModelRouter
    # TODO: template_matcher задан и вернул не None -> template_intent, эмбеддинг не считать
    #       (шаблонный ответ не требует ни инструмента, ни модели)
    # TODO: иначе memo.intent_of(text)
    ...


# --- Фабрики уровней из готовых компонентов ------------------------------------------------------------

def rules_level(
    router: Router,
    cheap_model: str = DEFAULT_CHEAP_MODEL,
    template_matcher: Callable[[str], str | None] | None = None,
    firm_reasons: frozenset[str] = FIRM_RULE_REASONS,
    threshold: float = 1.0,
    cost_rub: float = DEFAULT_LEVEL_COST_RUB[LEVEL_RULES],
    latency_s: float = DEFAULT_LEVEL_LATENCY_S[LEVEL_RULES],
) -> CascadeLevel:
    # Уровень правил на базе RuleBasedRouter (урок 3.1) и шаблонов (урок 4.1). Правила решают только то, в чём уверены.
    # decide(request) вернёт:
    #   1. template_matcher задан, attachments == 0 и template_matcher(text) не None ->
    #      LevelOutcome(RouteDecision(model=cheap_model, request_class="simple", reason="template"), confidence=1.0)
    #   2. иначе decision = router.route(request); если основание причины (часть до первого «:») входит
    #      в firm_reasons -> LevelOutcome(decision, confidence=1.0)
    #   3. иначе (short_plain, long_text и прочие эвристики) -> None: передать дальше
    # TODO: вернуть CascadeLevel(LEVEL_RULES, decide, threshold, cost_rub, latency_s)
    ...


def classifier_level(
    memo: PredictionMemo,
    class_models: Mapping[str, str] | None = None,
    threshold: float = DEFAULT_THRESHOLD,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
    cost_rub: float = DEFAULT_LEVEL_COST_RUB[LEVEL_CLASSIFIER],
    latency_s: float = DEFAULT_LEVEL_LATENCY_S[LEVEL_CLASSIFIER],
) -> CascadeLevel:
    # Уровень классификатора (урок 3.3): класс и намерение за один вызов, уверенность — доля голосов соседей.
    # TODO: class_models=None -> DEFAULT_CLASS_MODELS; ключи должны быть ровно CLASSES, иначе ValueError
    # decide(request): p = memo.predict(request.text)
    #   модель = class_models[p.complexity]; request_class = p.complexity (уже после правила «неуверенно — выше»)
    #   reason = f"unsure:{p.top_class}->{p.complexity}", если p.escalated, иначе f"class:{p.complexity}"
    #   fallback_model = модель самого высокого класса, если она не равна выбранной, иначе None
    #   confidence = 0.0, если p.best_similarity < min_similarity («ни на что не похож»), иначе p.confidence
    #   intent = p.intent
    # TODO: вернуть CascadeLevel(LEVEL_CLASSIFIER, decide, threshold, cost_rub, latency_s)
    ...


def llm_level(
    client: LLMRouterClient,
    class_models: Mapping[str, str] | None = None,
    timeout_s: float = DEFAULT_LLM_TIMEOUT_S,
    cost_rub: float = DEFAULT_LEVEL_COST_RUB[LEVEL_LLM],
    latency_s: float = DEFAULT_LEVEL_LATENCY_S[LEVEL_LLM],
) -> CascadeLevel:
    # Последний уровень: LLM-маршрутизатор для неоднозначных запросов (порог 0.0 — его слово окончательное).
    # TODO: class_models=None -> DEFAULT_CLASS_MODELS; ключи должны быть ровно CLASSES, иначе ValueError;
    #       timeout_s <= 0 -> ValueError
    # decide(request): verdict = client.classify(request.text, timeout_s) — исключения НЕ перехватывать:
    #   таймаут и сбой — дело каскада (он вернётся к резервному решению классификатора)
    #   модель = class_models[verdict.request_class]; reason = f"llm:{класс}"; request_class = класс
    #   fallback_model = модель самого высокого класса, если она не равна выбранной, иначе None
    #   confidence = 1.0; intent = verdict.intent
    # TODO: вернуть CascadeLevel(LEVEL_LLM, decide, 0.0, cost_rub, latency_s)
    ...


# --- Пороги и стоимость самого маршрутизатора ----------------------------------------------------------

@dataclass(frozen=True)
class ThresholdChoice:
    threshold: float
    decided_share: float   # доля наблюдений, которые уровень решил бы сам (уверенность >= threshold)
    error_rate: float      # доля ошибок среди них
    accepted: int          # сколько наблюдений приняты


def choose_threshold(
    observations: Sequence[tuple[float, bool]],
    max_error: float,
    min_accepted: int = 30,
) -> ThresholdChoice | None:
    # observations — пары (уверенность, ответ уровня верен?) на размеченной контрольной выборке.
    # TODO: max_error вне [0, 1], min_accepted < 1, уверенность вне [0, 1] -> ValueError
    # TODO: кандидаты — различные значения уверенности по возрастанию. Для каждого t принятые — наблюдения
    #       с уверенностью >= t; кандидат подходит, если принятых не меньше min_accepted и доля ошибок среди них
    #       не больше max_error
    # TODO: вернуть НАИМЕНЬШИЙ подходящий порог (он решает больше всего запросов); подходящих нет
    #       или наблюдений нет -> None
    ...


@dataclass(frozen=True)
class CascadeCost:
    latency_s: float   # средние накладные расходы маршрутизации на один запрос, с
    cost_rub: float    # средняя цена маршрутизации на один запрос, ₽


def expected_overhead(levels: Sequence[CascadeLevel], decided: Mapping[str, float]) -> CascadeCost:
    # decided — доля ВСЕХ запросов, решённых на каждом уровне (ключ — имя уровня; отсутствующий уровень = 0).
    # TODO: ключ не из имён уровней, доля вне [0, 1] или сумма долей больше 1 (с допуском 1e-9) -> ValueError
    # TODO: до уровня i доходит доля 1 - (сумма decided уровней до i); задержка = сумма (доля дошедших * level.latency_s),
    #       цена = сумма (доля дошедших * level.cost_rub)
    ...


def break_even_error(next_cost_rub: float, loss_rub: float) -> float:
    # Доля ошибок, при которой передать запрос дальше и решить сразу одинаково выгодно: next_cost_rub / loss_rub.
    # TODO: loss_rub <= 0 или next_cost_rub < 0 -> ValueError
    ...


def decided_level(reason: str) -> str | None:
    # Разбор журнала: на каком уровне принято решение. reason — строка из RouteDecision.reason
    # (части разделены «;», после ModelRouter и ToolRouter причина длиннее).
    # TODO: найти часть вида «level:<имя>» (первую; пробелы вокруг частей игнорировать) и вернуть имя;
    #       нет такой части или имя пусто -> None
    ...
