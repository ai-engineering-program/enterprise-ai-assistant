from __future__ import annotations

from dataclasses import dataclass

from app.routing.router import RouteDecision, RouteRequest


__all__ = [
    "FAST_PATH",
    "SLOW_PATH",
    "ASYNC_PATH",
    "FAST_MODEL",
    "ESCALATION_MODEL",
    "ESCALATION_MARKER",
    "FAST_SYSTEM_PROMPT",
    "STAGE_SECONDS",
    "RETRIEVAL_MARKERS",
    "LONG_TASK_MARKERS",
    "TEMPLATES",
    "ASYNC_MIN_ATTACHMENTS",
    "SLOW_DEPARTMENTS",
    "REASON_UNKNOWN_CLASS",
    "REASON_LONG_TASK",
    "REASON_STANDARD",
    "REASON_TEMPLATE",
    "REASON_ATTACHMENTS",
    "REASON_DEPARTMENT",
    "REASON_NEEDS_RETRIEVAL",
    "REASON_FAST_SIMPLE",
    "PipelineConfig",
    "PATH_CONFIGS",
    "PathDecision",
    "normalize_text",
    "match_template",
    "find_retrieval_marker",
    "find_long_task_marker",
    "select_path",
]

# Три пути обработки запроса (урок 4.1).
FAST_PATH = "fast"     # малая модель или готовый ответ, без поиска по базе знаний
SLOW_PATH = "slow"     # полный конвейер: поиск, инструменты, полная проверка
ASYNC_PATH = "async"   # долгая задача: ответ 202 сразу, результат — уведомлением

FAST_MODEL = "small-local"
ESCALATION_MODEL = "mid-domestic"   # куда уходит запрос, когда быстрый путь «не справился»
ESCALATION_MARKER = "[[НУЖЕН_ПОИСК]]"

# Инструкция быстрого пути: модель сама сообщает, что без документов отвечать нельзя.
FAST_SYSTEM_PROMPT = (
    "Ты — ассистент «Навигатор». Отвечай коротко, до трёх предложений. "
    "Если для ответа нужен документ, регламент или данные из систем компании, "
    f"ответь ровно одной строкой: {ESCALATION_MARKER}"
)

# Время стадий конвейера вокруг модели, секунды (медианные замеры «Навигатора», урок 4.1).
STAGE_SECONDS: dict[str, float] = {
    "router": 0.04,          # маршрутизатор + выбор пути
    "embed": 0.05,           # векторизация запроса
    "search": 0.15,          # поиск по базе знаний
    "rerank": 0.40,          # переранжирование найденных фрагментов
    "assemble": 0.10,        # сборка контекста
    "validate_light": 0.01,  # проверка формата и персональных данных
    "validate_full": 0.50,   # проверка ответа по источникам + персональные данные
}

# Основы слов и фразы, при которых ответ «из головы» модели опасен: нужен документ или данные систем.
# Ищутся в normalize_text(text), дополненном пробелами по краям: f" {text} ".
RETRIEVAL_MARKERS: tuple[str, ...] = (
    "приказ", "регламент", "политик", "инструкц", "договор", "положени",
    "документ", "стандарт", "пункт", "стать", "закон", "норматив", "лимит",
    "порядок", "процедур", "сколько дн", "какой срок",
    " мой ", " моя ", " мои ", " мое ", "у меня", "№",
)

# Признаки долгой задачи (основы слов, после normalize_text).
LONG_TASK_MARKERS: tuple[str, ...] = ("сравни", "сопостав", "проанализируй", "сводн", "подготовь отчет")

# Сложный запрос с таким числом вложений идёт на асинхронный путь.
ASYNC_MIN_ATTACHMENTS = 2

# Подразделения, которые не отправляем на быстрый путь (как в правилах урока 3.1).
SLOW_DEPARTMENTS: frozenset[str] = frozenset({"legal"})

# Шаблоны ответов: ключ — ПОЛНАЯ нормализованная фраза, значение — готовый ответ без вызова модели.
TEMPLATES: dict[str, str] = {
    "спасибо": "Пожалуйста! Если появятся вопросы — пишите.",
    "спасибо большое": "Пожалуйста! Если появятся вопросы — пишите.",
    "благодарю": "Пожалуйста! Если появятся вопросы — пишите.",
    "спс": "Пожалуйста! Если появятся вопросы — пишите.",
    "привет": "Здравствуйте! Чем могу помочь?",
    "здравствуйте": "Здравствуйте! Чем могу помочь?",
    "добрый день": "Здравствуйте! Чем могу помочь?",
    "доброе утро": "Доброе утро! Чем могу помочь?",
    "пока": "До свидания!",
    "до свидания": "До свидания!",
    "ок": "Хорошо. Если нужно что-то ещё — напишите.",
    "понял": "Хорошо. Если нужно что-то ещё — напишите.",
    "понятно": "Хорошо. Если нужно что-то ещё — напишите.",
    "ясно": "Хорошо. Если нужно что-то ещё — напишите.",
}

REASON_UNKNOWN_CLASS = "unknown_class"          # класс не определён (в том числе ошибка маршрутизатора)
REASON_LONG_TASK = "long_task"                  # long_task:сравни / long_task:attachments=3
REASON_STANDARD = "standard"                    # средний или сложный класс (не долгая задача)
REASON_TEMPLATE = "template"
REASON_ATTACHMENTS = "attachments"              # attachments:2
REASON_DEPARTMENT = "department"                # department:legal
REASON_NEEDS_RETRIEVAL = "needs_retrieval"      # needs_retrieval:договор
REASON_FAST_SIMPLE = "fast_simple"


@dataclass(frozen=True)
class PipelineConfig:
    """Настройки конвейера обработки для одного пути."""

    model: str | None
    retrieval: bool            # нужен ли поиск по базе знаний
    top_k: int                 # сколько фрагментов брать (0, если поиска нет)
    tools: bool                # описания инструментов в запросе к модели
    history_pairs: int         # сколько пар реплик истории брать
    validation: str            # "none" | "light" | "full"
    max_output_tokens: int
    deadline_s: float | None   # крайний срок на вызов; None — без срока (асинхронный путь)
    stream: bool               # потоковый вывод

    def __post_init__(self) -> None:
        # TODO: validation не из {"none", "light", "full"} -> ValueError
        # TODO: retrieval=False при top_k != 0 -> ValueError; retrieval=True при top_k <= 0 -> ValueError
        # TODO: max_output_tokens <= 0 или deadline_s <= 0 (когда не None) -> ValueError
        ...

    def stages(self) -> tuple[str, ...]:
        # TODO: вернуть названия стадий (ключи STAGE_SECONDS) в порядке выполнения:
        #       "router"; при retrieval — "embed", "search", "rerank", "assemble";
        #       затем "validate_light" или "validate_full" (при validation="none" — без стадии)
        ...

    def overhead_seconds(self) -> float:
        # TODO: сумма STAGE_SECONDS по stages() — время вокруг модели (без самого вызова модели)
        ...


PATH_CONFIGS: dict[str, PipelineConfig] = {
    FAST_PATH: PipelineConfig(
        model=FAST_MODEL, retrieval=False, top_k=0, tools=False, history_pairs=1,
        validation="light", max_output_tokens=150, deadline_s=2.0, stream=False,
    ),
    SLOW_PATH: PipelineConfig(
        model="strong-default",   # на практике подменяется моделью из решения маршрутизатора
        retrieval=True, top_k=5, tools=True, history_pairs=3,
        validation="full", max_output_tokens=800, deadline_s=15.0, stream=True,
    ),
    ASYNC_PATH: PipelineConfig(
        model="strong-default",   # тоже подменяется моделью из решения маршрутизатора
        retrieval=True, top_k=12, tools=True, history_pairs=3,
        validation="full", max_output_tokens=2048, deadline_s=None, stream=False,
    ),
}


@dataclass(frozen=True)
class PathDecision:
    """Какой путь выбран, как он настроен и почему."""

    path: str
    config: PipelineConfig
    reason: str
    template: str | None = None   # готовый ответ; если задан — модель не вызывается


def normalize_text(text: str) -> str:
    # TODO: нижний регистр, «ё» -> «е», всё кроме букв и цифр -> пробел, пробелы схлопнуть, края убрать
    #       «Спасибо!!» -> «спасибо»; «Спасибо, а как оформить отпуск?» -> «спасибо а как оформить отпуск»
    ...


def match_template(text: str) -> str | None:
    # TODO: вернуть ответ из TEMPLATES, если normalize_text(text) РАВЕН ключу целиком; иначе None
    # Совпадение по вхождению слова запрещено: «спасибо, а как оформить отпуск?» — это настоящий вопрос
    ...


def find_retrieval_marker(text: str) -> str | None:
    # TODO: вернуть первый маркер из RETRIEVAL_MARKERS (в порядке кортежа), найденный в f" {normalize_text(text)} "
    #       (подстрока), либо None. Возвращать нужно сам маркер из кортежа, как он там записан
    ...


def find_long_task_marker(text: str) -> str | None:
    # TODO: то же для LONG_TASK_MARKERS (по normalize_text(text), без пробелов по краям)
    ...


def select_path(request: RouteRequest, decision: RouteDecision) -> PathDecision:
    # TODO: порядок проверок (первая сработавшая определяет путь), подробности — в тексте урока:
    #  1. decision.request_class is None -> SLOW, reason REASON_UNKNOWN_CLASS (неясный запрос — на полный путь)
    #  2. класс "complex" и (attachments >= ASYNC_MIN_ATTACHMENTS или найден маркер долгой задачи)
    #     -> ASYNC, reason f"{REASON_LONG_TASK}:{...}" (маркер или "attachments=N")
    #  3. класс не "simple" -> SLOW, reason REASON_STANDARD
    #  4. attachments == 0 и match_template(text) -> FAST с template=..., reason REASON_TEMPLATE
    #  5. attachments > 0 -> SLOW, reason f"{REASON_ATTACHMENTS}:{N}"
    #  6. request.department in SLOW_DEPARTMENTS -> SLOW, reason f"{REASON_DEPARTMENT}:{отдел}"
    #  7. найден маркер поиска -> SLOW, reason f"{REASON_NEEDS_RETRIEVAL}:{маркер без пробелов по краям}"
    #  8. иначе -> FAST, reason REASON_FAST_SIMPLE
    # Конфигурацию берите из PATH_CONFIGS; для SLOW и ASYNC подставьте модель из решения маршрутизатора
    # (dataclasses.replace(..., model=decision.model)). Для FAST модель — из PATH_CONFIGS.
    # Для шаблонного ответа (шаг 4) используйте ту же конфигурацию FAST, но с model=None.
    # Функция не изменяет request и decision и не обращается к сети.
    ...
