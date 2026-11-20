from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.routing.router import RouteDecision, RouteRequest, Router


__all__ = [
    "DEFAULT_CHEAP_MODEL",
    "DEFAULT_STRONG_MODEL",
    "DEFAULT_MAX_SIMPLE_CHARS",
    "DEFAULT_HEAVY_KEYWORDS",
    "DEFAULT_STRONG_DEPARTMENTS",
    "PERSONAL_DATA_KINDS",
    "REASON_PERSONAL_DATA",
    "REASON_ATTACHMENTS",
    "REASON_DEPARTMENT",
    "REASON_KEYWORD",
    "REASON_LONG_TEXT",
    "REASON_SHORT_PLAIN",
    "RulesConfig",
    "prepare_text",
    "find_personal_data",
    "find_heavy_keyword",
    "RuleBasedRouter",
]

DEFAULT_CHEAP_MODEL = "small-local"
DEFAULT_STRONG_MODEL = "strong-default"

# Запрос длиннее этого порога (после prepare_text) не считается «коротким».
DEFAULT_MAX_SIMPLE_CHARS = 55

# Основы слов (не целые слова): «анализ» ловит «проанализируй», «анализы», «анализировать».
# Вторая половина списка — транслит, который сотрудники набирают с телефона.
DEFAULT_HEAVY_KEYWORDS: tuple[str, ...] = (
    "анализ", "сравн", "сопостав", "противореч", "риск",
    "обоснуй", "оцени", "прогноз", "стратег",
    "analiz", "sravn", "sopostav",
)

# Отделы, где по выборке из урока 1.2 почти нет простых запросов.
DEFAULT_STRONG_DEPARTMENTS: frozenset[str] = frozenset({"legal"})

# Виды маркеров персональных данных, которые возвращает find_personal_data.
PERSONAL_DATA_KINDS = ("inn", "snils", "passport", "phone")

# Основания решения: reason = «<основание>» или «<основание>:<подробность>».
REASON_PERSONAL_DATA = "personal_data"   # personal_data:inn,phone
REASON_ATTACHMENTS = "attachments"       # attachments:2
REASON_DEPARTMENT = "department"         # department:legal
REASON_KEYWORD = "keyword"               # keyword:анализ
REASON_LONG_TEXT = "long_text"
REASON_SHORT_PLAIN = "short_plain"


@dataclass(frozen=True)
class RulesConfig:
    """Настройки правил. Имена моделей — из реестра (models.yaml)."""

    cheap_model: str = DEFAULT_CHEAP_MODEL
    strong_model: str = DEFAULT_STRONG_MODEL
    max_simple_chars: int = DEFAULT_MAX_SIMPLE_CHARS
    heavy_keywords: tuple[str, ...] = DEFAULT_HEAVY_KEYWORDS
    strong_departments: frozenset[str] = DEFAULT_STRONG_DEPARTMENTS

    def __post_init__(self) -> None:
        # TODO: max_simple_chars <= 0 -> ValueError
        # TODO: cheap_model == strong_model -> ValueError (две модели должны быть разными)
        ...


def prepare_text(text: str) -> str:
    # TODO: привести к нижнему регистру, заменить «ё» на «е», схлопнуть пробелы (включая края)
    # TODO: в словах, где есть хотя бы одна кириллическая буква, заменить латинские «двойники»
    #       на кириллицу: a c e o p x y k h m t -> а с е о р х у к н м т
    #       («проaнализируй» с латинской a должно стать «проанализируй»;
    #       слово целиком из латиницы — например «proanaliziruy» — не трогать)
    ...


def find_personal_data(text: str) -> list[str]:
    # TODO: вернуть виды найденных маркеров в порядке PERSONAL_DATA_KINDS, без повторов
    #   inn      — «ИНН»/«INN» и следом 10 или 12 цифр (между ними до 3 не-буквенных символов)
    #   snils    — «123-456-789 01» (три группы по три цифры и две) или «СНИЛС» и 11 цифр
    #   passport — слово «паспорт» (любая форма) и серия+номер «4510 123456» через до 12 символов;
    #              либо «4510 123456» отдельно
    #   phone    — «+7» или «8», затем 10 цифр с любыми пробелами, скобками и дефисами
    # TODO: само слово «телефон» маркером НЕ является: «Телефон службы поддержки» — обычный запрос
    # TODO: искать в prepare_text(text)
    ...


def find_heavy_keyword(text: str, keywords: tuple[str, ...]) -> str | None:
    # TODO: вернуть первое (в порядке keywords) ключевое слово, которое входит
    #       в prepare_text(text) как подстрока; иначе None
    ...


class RuleBasedRouter(Router):
    """Маршрутизатор на правилах для двух моделей: дешёвая и сильная."""

    def __init__(self, registry: Any, config: RulesConfig | None = None) -> None:
        # TODO: вызвать super().__init__(default_model=config.strong_model)
        # TODO: сохранить registry и config (config=None -> RulesConfig())
        # TODO: обе модели должны быть в реестре: registry.get(имя) бросает исключение для неизвестной —
        #       не перехватывайте его, ошибка конфигурации должна падать при запуске, а не на запросе
        # TODO: если у дешёвой модели personal_data_allowed=False -> ValueError:
        #       запросы с персональными данными тогда некуда направлять
        ...

    def route(self, request: RouteRequest) -> RouteDecision:
        # Правила проверяются по порядку, первое сработавшее определяет решение:
        #   1. есть маркеры персональных данных -> дешёвая (резидентная) модель,
        #      reason="personal_data:<виды через запятую>", request_class=None, fallback_model=None
        #   2. request.attachments > 0 -> сильная, reason="attachments:<число>"
        #   3. request.department в strong_departments -> сильная, reason="department:<отдел>"
        #   4. найдено тяжёлое ключевое слово -> сильная, reason="keyword:<слово>"
        #   5. длина prepare_text(request.text) > max_simple_chars -> сильная, reason="long_text"
        #   6. иначе -> дешёвая, reason="short_plain", request_class="simple",
        #      fallback_model=сильная модель
        # Решения по пп. 2-5: request_class=None (простой от среднего правила не отличают),
        # fallback_model=None.
        # TODO: реализовать; не обращаться к сети и не изменять request
        ...
