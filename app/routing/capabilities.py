from __future__ import annotations

import datetime
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

from app.routing.cost import UnknownModelError
from app.routing.router import RouteDecision, RouteRequest, Router
from app.routing.tools import DEFAULT_TOOLS, DIRECT_TOOL, SEARCH_TOOL


__all__ = [
    "DEFAULT_CAPABILITIES_PATH",
    "TASKS",
    "CODE_TASKS",
    "LANGUAGES",
    "MODALITIES",
    "PREFERENCES",
    "QUALITY_FLOOR",
    "LANGUAGE_FLOOR",
    "CODE_LANGUAGE_FLOOR",
    "CONTEXT_MARGIN",
    "OUTPUT_TOKENS",
    "DEFAULT_OUTPUT_TOKENS",
    "NO_MODEL",
    "STALE_DAYS",
    "MIN_SAMPLES",
    "RELAXABLE",
    "TASK_MARKERS",
    "DEEP_MARKERS",
    "INTENT_TASKS",
    "CapabilityError",
    "ModelCapabilities",
    "CapabilityMatrix",
    "matrix_from_dict",
    "load_matrix",
    "Requirements",
    "violations",
    "filter_models",
    "RankedModel",
    "rank_models",
    "Selection",
    "select_model",
    "detect_language",
    "detect_task",
    "requirements_from",
    "ModelRouter",
    "stale_models",
    "low_confidence",
    "route_change_share",
]

logger = logging.getLogger(__name__)

DEFAULT_CAPABILITIES_PATH = Path(__file__).with_name("capabilities.yaml")

# Типы задач, для которых в матрице есть оценка (доля верных ответов на размеченном наборе).
TASKS = ("qa", "writing", "code", "bsl", "logs", "analysis")
CODE_TASKS = frozenset({"code", "bsl", "logs"})   # ответ — в основном код или разбор технического текста
LANGUAGES = ("ru", "en")
MODALITIES = ("text", "image")
PREFERENCES = ("cost", "quality")

# Жёсткие пороги качества: модель ниже порога не рассматривается, как бы дёшево она ни стоила.
QUALITY_FLOOR = 0.70          # оценка по типу задачи
LANGUAGE_FLOOR = 0.85         # оценка языка для текстовых задач (qa, writing, analysis)
CODE_LANGUAGE_FLOOR = 0.65    # для задач с кодом: язык пояснений вторичен

# Токенизаторы разные, оценка длины приблизительная: берём запас на входе.
CONTEXT_MARGIN = 1.1

# Ожидаемая длина ответа по классу запроса (урок 1.2). Класс неизвестен — как у сложного.
OUTPUT_TOKENS: Mapping[str, int] = {"simple": 120, "medium": 220, "complex": 800}
DEFAULT_OUTPUT_TOKENS = 800

# Решение «подходящей модели нет» (по образцу BLOCKED_MODEL из урока 3.4): приложение отвечает отказом.
NO_MODEL = "no-capable-model"

STALE_DAYS = 90               # оценка старше этого срока считается устаревшей
MIN_SAMPLES = 50              # на меньшем числе примеров оценке по типу задачи доверять нельзя

# Какие нарушения можно ослабить осознанно. Контекст, изображения, JSON и ПДн ослаблять нельзя.
RELAXABLE = frozenset({"quality"})

# Признаки типа задачи в нормализованном тексте (нижний регистр, «ё» -> «е»): регулярные выражения.
# Порядок проверки: bsl, затем logs, затем code. Ничего не найдено — тип берётся из намерения.
TASK_MARKERS: Mapping[str, tuple[str, ...]] = {
    "bsl": (
        "bsl", "&наклиенте", "&насервере", "конецпроцедуры", "конецфункции",
        "встроенном языке", "встроенный язык", "запрос.текст", "общий модуль", "конфигуратор",
    ),
    "logs": (
        r"\bлог(?:а|у|е|ом|и|ов|ам|ами|ах)?\b", "traceback", r"stack ?trace", "стектрейс",
        "exception", "исключени", r"\b(?:error|fatal)\b", "журнал ошибок",
    ),
    "code": (
        "sql", "select", "скрипт", "powershell", "bash", "python", "cron", "регулярн", "join",
        "запрос к базе",
    ),
}

# Признаки глубокого рассуждения (подстроки в нормализованном тексте): нужен уровень 2.
DEEP_MARKERS = (
    "корневую причину", "корневая причина", "сопостав", "сравни", "в нескольких системах", "по логам трех",
)

# Тип задачи по намерению (уроки 3.3 и 5.1), если маркеров кода нет. Остальные намерения — qa.
INTENT_TASKS: Mapping[str, str] = {
    "drafting": "writing", "analytics": "analysis", "decision": "analysis", "comparison": "analysis",
}

# Чувствительность инструментов (урок 5.1): персональный инструмент делает запрос персональным.
_SENSITIVITY = {tool.name: tool.sensitivity for tool in DEFAULT_TOOLS}


class CapabilityError(ValueError):
    """Матрица возможностей составлена неверно. Сообщение называет модель и поле."""


@dataclass(frozen=True)
class ModelCapabilities:
    """Паспорт возможностей одной модели. Хранит факты и оценки; решения принимает select_model."""

    name: str
    scores: Mapping[str, float]        # тип задачи -> доля верных ответов, 0..1; ключи ровно TASKS
    languages: Mapping[str, float]     # язык -> доля ответов без ошибок языка, 0..1; ключи из LANGUAGES
    modalities: frozenset[str]         # что модель принимает на вход; всегда содержит "text"
    json_mode: bool                    # гарантирует ли модель ответ в формате JSON
    reasoning_level: int               # 0 — нет, 1 — короткие цепочки, 2 — длинные многошаговые
    max_context: int                   # вход + выход, токенов
    max_output: int
    personal_data_allowed: bool        # можно ли отправлять персональные данные (152-ФЗ)
    chars_per_token: float             # знаков русского текста на токен (урок 2.1)
    input_per_mtok: float              # ₽ за 1 млн входных токенов
    output_per_mtok: float             # ₽ за 1 млн выходных токенов
    evaluated_at: str                  # дата последней оценки, ГГГГ-ММ-ДД
    samples: Mapping[str, int] = field(default_factory=dict)   # тип задачи -> число примеров в наборе

    def __post_init__(self) -> None:
        # TODO: все нарушения -> CapabilityError с именем модели:
        #       пустое name; scores не ровно по TASKS или значение не число в [0, 1] (bool числом не считается);
        #       languages пуст, ключ не из LANGUAGES или значение вне [0, 1]; modalities без "text" или с
        #       неизвестным значением; json_mode / personal_data_allowed не bool; reasoning_level не 0, 1, 2;
        #       max_context не целое > 0; max_output не целое в [1, max_context]; chars_per_token <= 0;
        #       цены отрицательные; evaluated_at не дата ГГГГ-ММ-ДД;
        #       samples: ключ не из TASKS или значение не целое >= 1
        ...

    def estimate_tokens(self, chars: int) -> int:
        # TODO: chars / chars_per_token с округлением ВВЕРХ; 0 знаков -> 0; любой ненулевой текст -> не меньше 1;
        #       отрицательные chars -> ValueError
        ...

    def fits(self, input_chars: int, output_tokens: int = 0) -> bool:
        # TODO: входные токены = ceil(input_chars * CONTEXT_MARGIN / chars_per_token) (0 знаков -> 0);
        #       True, если входные + output_tokens <= max_context И output_tokens <= max_output
        ...


class CapabilityMatrix:
    """Набор паспортов возможностей. Порядок моделей — как в файле."""

    def __init__(self, models: Iterable[ModelCapabilities]) -> None:
        # TODO: сохранить модели в порядке передачи (self._models: dict[str, ModelCapabilities])
        # TODO: повтор имени или пустой набор -> CapabilityError
        ...

    def get(self, name: str) -> ModelCapabilities:
        # TODO: нет такой модели -> UnknownModelError(name)
        ...

    def __contains__(self, name: object) -> bool:
        # TODO
        ...

    def __iter__(self) -> Iterator[ModelCapabilities]:
        # TODO: паспорта в порядке файла
        ...

    def __len__(self) -> int:
        # TODO
        ...

    def names(self) -> list[str]:
        # TODO: имена в порядке файла
        ...


def matrix_from_dict(raw: Mapping[str, Any]) -> CapabilityMatrix:
    # TODO: верхний уровень — только ключи version (необязателен) и models (обязателен, непустой словарь)
    # TODO: у модели обязательны scores, languages, modalities, json_mode, reasoning_level, max_context,
    #       max_output, personal_data_allowed, chars_per_token, price, evaluated_at; необязателен samples.
    #       Лишний или пропавший ключ -> CapabilityError с именем модели
    # TODO: price — словарь ровно с input_per_mtok и output_per_mtok; modalities — список -> frozenset
    # TODO: evaluated_at может быть строкой или datetime.date (YAML сам превращает 2026-11-16 в дату) -> ISO-строка
    # TODO: любая ошибка формата -> CapabilityError, а не KeyError/TypeError/AttributeError
    ...


def load_matrix(path: str | Path = DEFAULT_CAPABILITIES_PATH) -> CapabilityMatrix:
    # TODO: прочитать YAML (import yaml внутри функции; yaml.safe_load, файл в UTF-8)
    # TODO: пустой файл или не словарь на верхнем уровне -> CapabilityError; вернуть matrix_from_dict(...)
    ...


@dataclass(frozen=True)
class Requirements:
    """Что нужно запросу от модели. Строится из запроса, намерения, инструмента и класса."""

    task: str                                        # из TASKS
    language: str = "ru"                             # из LANGUAGES: язык ответа
    input_chars: int = 0                             # знаков на входе (вопрос + собранный контекст)
    max_output_tokens: int = 0                       # ожидаемая длина ответа
    modalities: frozenset[str] = frozenset({"text"})
    json_output: bool = False                        # приложение разбирает ответ как JSON
    reasoning: int = 0                               # требуемый reasoning_level: 0..2
    personal_data: bool = False                      # в запросе или ответе инструмента есть ПДн
    request_class: str | None = None
    prefer: str = "cost"                             # из PREFERENCES: порядок ранжирования

    def __post_init__(self) -> None:
        # TODO: ValueError, если task не из TASKS, language не из LANGUAGES, input_chars или max_output_tokens
        #       отрицательные, в modalities есть неизвестное значение, reasoning не 0..2, prefer не из PREFERENCES
        ...


def violations(spec: ModelCapabilities, req: Requirements) -> list[str]:
    # Чистая функция: какие требования запроса модель НЕ выполняет. Пустой список — модель допустима.
    # TODO: коды в таком порядке (каждый не более одного раза, кроме modality):
    #   "modality:<имя>" — по одному на каждую недостающую модальность, по алфавиту;
    #   "context"        — not spec.fits(req.input_chars, req.max_output_tokens);
    #   "json_mode"      — req.json_output, а модель JSON не гарантирует;
    #   "personal_data"  — req.personal_data, а модели ПДн нельзя;
    #   "reasoning"      — spec.reasoning_level < req.reasoning;
    #   "language"       — оценка языка запроса (нет языка у модели -> 0) ниже CODE_LANGUAGE_FLOOR для задач
    #                      из CODE_TASKS и ниже LANGUAGE_FLOOR для остальных;
    #   "quality"        — spec.scores[req.task] < QUALITY_FLOOR
    ...


def filter_models(matrix: CapabilityMatrix, req: Requirements) -> list[ModelCapabilities]:
    # TODO: жёсткие ограничения: модели без нарушений, в порядке матрицы
    ...


@dataclass(frozen=True)
class RankedModel:
    name: str
    score: float             # оценка по типу задачи запроса
    cost_rub: float          # ожидаемая цена одной попытки, ₽
    cost_per_correct: float  # цена верного ответа: cost_rub / score (score == 0 -> inf)


def rank_models(candidates: Iterable[ModelCapabilities], req: Requirements) -> list[RankedModel]:
    # Предпочтения: порядок среди допустимых. Не фильтрует и не проверяет ограничения.
    # TODO: cost_rub = (estimate_tokens(input_chars) * input_per_mtok + max_output_tokens * output_per_mtok) / 1e6;
    #       токены на входе считаются по chars_per_token каждой модели (без запаса CONTEXT_MARGIN)
    # TODO: prefer == "cost": по возрастанию cost_per_correct, затем по убыванию score, затем по имени
    #       prefer == "quality": по убыванию score, затем по возрастанию cost_per_correct, затем по имени
    ...


@dataclass(frozen=True)
class Selection:
    """Итог выбора: модель, весь порядок допустимых и причины отказов остальным."""

    model: str | None                                   # None — подходящей модели нет
    ranked: tuple[RankedModel, ...] = ()                # допустимые модели от лучшей к худшей
    rejected: Mapping[str, tuple[str, ...]] = field(default_factory=dict)   # имя -> коды нарушений
    relaxed: bool = False                               # True, если порог качества пришлось ослабить

    @property
    def fallback(self) -> str | None:
        # TODO: имя второй модели из ranked или None
        ...


def select_model(
    matrix: CapabilityMatrix,
    req: Requirements,
    *,
    relax_quality: bool = False,
    unavailable: Iterable[str] = (),
) -> Selection:
    # Чистая функция: не обращается к сети и не меняет аргументы.
    # TODO: модели из unavailable не рассматриваются: rejected[имя] = ("unavailable",)
    # TODO: остальные проверяются через violations; в rejected попадают все модели хотя бы с одним нарушением
    # TODO: есть модели без нарушений -> ranked = rank_models(...), model = первая, relaxed = False
    # TODO: таких нет, relax_quality=True и есть модели, чьи нарушения целиком входят в RELAXABLE ->
    #       ранжировать их с prefer="quality" (лучшая из слабых), relaxed = True
    # TODO: иначе model = None, ranked = (), relaxed = False
    ...


def detect_language(text: str) -> str:
    # TODO: язык запроса — язык его слов, а не кода и идентификаторов: "ru", если в тексте (в нижнем регистре)
    #       есть хотя бы одно кириллическое слово из 3 букв и более (а–я, ё), иначе "en";
    #       букв нет вообще (пустая строка, цифры) -> "ru"
    ...


def detect_task(text: str, intent: str | None = None) -> str:
    # TODO: нормализовать текст (нижний регистр, «ё» -> «е», пробелы схлопнуть) и проверять TASK_MARKERS
    #       (регулярные выражения, re.search) в порядке bsl, logs, code: первый тип, у которого сработал маркер
    # TODO: маркеров нет -> INTENT_TASKS.get(intent), иначе "qa"
    ...


def requirements_from(
    request: RouteRequest,
    *,
    intent: str | None = None,
    tool: str | None = None,
    request_class: str | None = None,
    context_chars: int = 0,
    personal_data: bool = False,
    prefer: str = "cost",
) -> Requirements:
    # Чистая функция. context_chars < 0 -> ValueError.
    # TODO: task = detect_task(...); language = detect_language(request.text)
    # TODO: input_chars = len(request.text) + context_chars
    # TODO: max_output_tokens = OUTPUT_TOKENS.get(request_class, DEFAULT_OUTPUT_TOKENS)
    # TODO: modalities: {"text"}, а при request.attachments > 0 ещё и "image"
    #       (вложения «Навигатора» — фото ценников и полок; документы идут через конвейер поглощения)
    # TODO: json_output = True, если request_class == "complex" и tool не None, не DIRECT_TOOL и не SEARCH_TOOL
    #       (модель сама заполняет аргументы вызова — режим «модель выбирает внутри набора», урок 5.1)
    # TODO: personal_data = переданный флаг ИЛИ чувствительность инструмента == "personal" (_SENSITIVITY)
    # TODO: reasoning:
    #       2, если task == "analysis" или в нормализованном тексте есть любой из DEEP_MARKERS;
    #       иначе по классу: "simple" -> 0, "medium" -> 1; "complex" или класс неизвестен ->
    #       1 для задач из CODE_TASKS и 2 для остальных («неясный запрос — выше», урок 1.2)
    # TODO: request_class и prefer передать как есть
    ...


class ModelRouter(Router):
    """Выбор модели по матрице: заменяет модель базового решения и заполняет запасную."""

    def __init__(
        self,
        base: Router,
        matrix: CapabilityMatrix | None = None,
        intent_of: Callable[[str], str | None] | None = None,
        personal_data_of: Callable[[str], bool] | None = None,
        unavailable: Callable[[], Iterable[str]] | None = None,
        relax_quality: bool = False,
        prefer: str = "cost",
    ) -> None:
        # TODO: prefer не из PREFERENCES -> ValueError (ошибка настройки — при запуске)
        # TODO: сохранить аргументы в атрибуты с теми же именами; matrix=None -> load_matrix()
        # TODO: self.default_model = getattr(base, "default_model", "strong-default"); super().__init__ не вызывать
        ...

    def route_with_selection(self, request: RouteRequest) -> tuple[RouteDecision, Selection, Requirements]:
        # 1. decision = self.base.route(request) — исключения базового маршрутизатора не перехватывать
        # 2. намерение: intent_of(request.text); исключение -> logger.exception(...), намерение None
        # 3. персональные данные: True, если "personal_data" входит в decision.reason (детектор из rules.py уже
        #    сработал) или personal_data_of(request.text) вернула True. Если personal_data_of бросила
        #    исключение — logger.exception(...) и считать, что ПДн ЕСТЬ (ломаемся в безопасную сторону)
        # 4. req = requirements_from(request, intent=..., tool=decision.tool, request_class=decision.request_class,
        #    personal_data=..., prefer=self.prefer)
        # 5. sel = select_model(self.matrix, req, relax_quality=..., unavailable=unavailable() или ())
        # 6. модель найдена -> dataclasses.replace(decision, model=sel.model, fallback_model=sel.fallback,
        #    reason=...): reason = прежняя (если не пуста) + ";" + f"capability:{req.task}:{sel.model}",
        #    при ослаблении качества ещё + ":relaxed"
        # 7. модели нет -> model=NO_MODEL, fallback_model=None, reason = прежняя + ";" +
        #    "capability:none:" + коды нарушений ВСЕХ моделей через запятую (уникальные, по алфавиту)
        # 8. вернуть (решение, sel, req); request не изменять, к сети не обращаться
        ...

    def route(self, request: RouteRequest) -> RouteDecision:
        # TODO: первый элемент route_with_selection(request)
        ...


def stale_models(
    matrix: CapabilityMatrix,
    today: datetime.date | str,
    max_age_days: int = STALE_DAYS,
) -> list[str]:
    # TODO: имена моделей (в порядке матрицы), у которых с evaluated_at прошло БОЛЬШЕ max_age_days дней;
    #       today — дата или строка ГГГГ-ММ-ДД; max_age_days < 0 -> ValueError
    ...


def low_confidence(matrix: CapabilityMatrix, min_samples: int = MIN_SAMPLES) -> dict[str, tuple[str, ...]]:
    # TODO: {имя модели: типы задач (в порядке TASKS), где примеров меньше min_samples}; нет записи в samples — 0
    #       примеров; модели без таких типов в результат не попадают
    ...


def route_change_share(
    requirements: Sequence[Requirements],
    before: CapabilityMatrix,
    after: CapabilityMatrix,
    *,
    relax_quality: bool = False,
) -> float:
    # TODO: доля запросов, у которых select_model(before, ...).model отличается от select_model(after, ...).model
    #       (None тоже значение); пустой список -> 0.0
    ...
