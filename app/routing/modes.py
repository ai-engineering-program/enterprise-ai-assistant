from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field, replace
from datetime import datetime
from enum import Enum
from typing import Callable, Collection, Mapping

from app.routing.budget import BLOCK, DOWNGRADE, NORMAL as BUDGET_NORMAL
from app.routing.paths import ASYNC_PATH, SLOW_PATH
from app.routing.router import RouteDecision
from app.routing.tool_guard import ACTION_FALLBACK_SEARCH, ACTION_UNAVAILABLE, FailureResponse
from app.routing.tools import Tool

__all__ = [
    "Mode",
    "RETRIEVAL_FULL",
    "RETRIEVAL_LIGHT",
    "RETRIEVAL_LEXICAL",
    "FEATURE_ASYNC_REPORT",
    "FEATURE_PHOTO",
    "ACTION_SERVE",
    "ACTION_QUEUE",
    "ACTION_REFUSE",
    "PROTECTED_TIERS",
    "BATCH_TIER",
    "DEFAULT_TIER",
    "WRITE_TOOLS",
    "STALE_MAX_AGE_S",
    "MODE_NOTICES",
    "QUEUE_NOTICE",
    "REFUSE_FEATURE_NOTICE",
    "READ_ONLY_NOTICE",
    "SOURCE_DOWN_NOTICE",
    "SOURCE_STALE_NOTICE",
    "ModePlan",
    "MODE_PLANS",
    "ModeSignals",
    "ModeConfig",
    "signal_levels",
    "target_mode",
    "ModeChange",
    "ModeController",
    "ModeDecision",
    "apply_mode",
    "is_tool_allowed",
    "source_unavailable",
]

logger = logging.getLogger(__name__)


class Mode(str, Enum):
    """Режим работы сервиса (урок 6.3). Значения — строки: они попадают в журнал, reason и заголовок X-Mode."""

    NORMAL = "normal"          # полный конвейер
    DEGRADED = "degraded"      # деградированный режим: упрощённый поиск, кеш, часть функций отложена
    EMERGENCY = "emergency"    # аварийный режим: краткие ответы, поиск по резервному индексу, только чтение

    @property
    def level(self) -> int:
        # TODO: 0 для NORMAL, 1 для DEGRADED, 2 для EMERGENCY (нужно для сравнения «тяжелее / легче»)
        ...


# Как искать в базе знаний (ModePlan.retrieval).
RETRIEVAL_FULL = "full"          # векторный поиск + переранжирование (как на медленном пути урока 4.1)
RETRIEVAL_LIGHT = "light"        # векторный поиск без переранжирования, меньше фрагментов (рычаг из урока 4.3)
RETRIEVAL_LEXICAL = "lexical"    # резервный полнотекстовый индекс, когда векторный поиск недоступен

# Функции, которые можно отключить ради основных ответов.
FEATURE_ASYNC_REPORT = "async_report"       # асинхронные отчёты (путь async из урока 4.1)
FEATURE_PHOTO = "photo_recognition"         # распознавание фото ценников

# Что делать с запросом (ModeDecision.action).
ACTION_SERVE = "serve"       # отвечать (возможно, в упрощённом виде)
ACTION_QUEUE = "queue"       # принять и ответить позже, когда сервис восстановится
ACTION_REFUSE = "refuse"     # честно отказать

# Уровни обслуживания (урок 5.4), для которых правила особые.
PROTECTED_TIERS = frozenset({"executive", "legal"})   # никогда не получают тихо ухудшенный ответ
BATCH_TIER = "batch"                                  # пакетная нагрузка: при любом ухудшении откладывается
DEFAULT_TIER = "standard"                             # для неизвестного или пустого уровня

# Инструменты с побочным эффектом (сейчас таких нет: инструменты урока 5.1 только читают).
WRITE_TOOLS = frozenset({"ticket_create"})

# Данные недоступной системы можно показать только если им не больше 26 часов (суточное обновление + запас 2 часа).
STALE_MAX_AGE_S = 26 * 3600

# Тексты пользователю.
MODE_NOTICES = {
    Mode.DEGRADED: "Сейчас «Навигатор» работает в упрощённом режиме: ответы могут быть короче и менее подробными.",
    Mode.EMERGENCY: (
        "Сейчас «Навигатор» работает в аварийном режиме: ответ дан кратко и без полного поиска по документам. "
        "Важное сверьте с регламентом."
    ),
}
QUEUE_NOTICE = (
    "Сейчас полноценный ответ недоступен. Ваш вопрос принят: ответ придёт уведомлением после восстановления."
)
REFUSE_FEATURE_NOTICE = "Эта функция временно отключена, чтобы сохранить работу основных ответов. Попробуйте позже."
READ_ONLY_NOTICE = "Сейчас изменения в системах недоступны: «Навигатор» только отвечает на вопросы."
SOURCE_DOWN_NOTICE = "Данные недоступны: источник ({backend}) сейчас не отвечает. Повторите запрос позже."
SOURCE_STALE_NOTICE = (
    "Источник ({backend}) сейчас не отвечает. Последние данные — по состоянию на {stamp}; "
    "сведения могут быть устаревшими."
)


@dataclass(frozen=True)
class ModePlan:
    """Что меняется в конвейере в данном режиме (для уровней без особых правил)."""

    retrieval: str                    # RETRIEVAL_*
    max_top_k: int | None             # потолок числа фрагментов поиска; None — как на пути
    max_output_tokens: int | None     # потолок длины ответа; None — как на пути
    use_cache: bool                   # сначала искать проверенный ответ в кеше (глубоко — курс 6)
    read_only_tools: bool             # инструменты только для чтения
    features_off: frozenset[str]      # какие функции отключены


MODE_PLANS: Mapping[Mode, ModePlan] = {
    Mode.NORMAL: ModePlan(RETRIEVAL_FULL, None, None, False, False, frozenset()),
    Mode.DEGRADED: ModePlan(RETRIEVAL_LIGHT, 3, None, True, False, frozenset({FEATURE_ASYNC_REPORT})),
    Mode.EMERGENCY: ModePlan(
        RETRIEVAL_LEXICAL, 3, 300, True, True, frozenset({FEATURE_ASYNC_REPORT, FEATURE_PHOTO})
    ),
}


# ----------------------------------------------------------------------------------------------------------------------
# Задание 1: сигналы, пороги с гистерезисом, контроллер режима
# ----------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class ModeSignals:
    """Сигналы состояния системы за окно наблюдения (окно 120 с из урока 4.4)."""

    observations: int = 0                       # число запросов в окне; меньше порога — доли не учитываем
    fallback_share: float = 0.0                 # доля ВСЕХ ответов запасными моделями за окно (урок 6.1), по всему потоку
    error_share: float = 0.0                    # доля собственных 5xx/503 «Навигатора»
    latency_ratio: float = 1.0                  # медиана задержки окна / обычная медиана (урок 4.4)
    retry_denied: bool = False                  # бюджет повторов исчерпан (урок 6.2)
    budget_state: str = BUDGET_NORMAL           # NORMAL / DOWNGRADE / BLOCK из app/routing/budget.py (урок 3.4)
    dependencies_down: frozenset[str] = frozenset()   # недоступные зависимости, например {"vector_search"}

    def __post_init__(self) -> None:
        # TODO: observations < 0 -> ValueError
        # TODO: fallback_share или error_share вне [0, 1] -> ValueError; latency_ratio < 0 -> ValueError
        # TODO: budget_state не из (BUDGET_NORMAL, DOWNGRADE, BLOCK) -> ValueError
        ...


@dataclass(frozen=True)
class ModeConfig:
    """Параметры переключения. Значения по умолчанию — решения Марии Воронцовой (урок 6.3)."""

    # Пары (порог входа в degraded, порог входа в emergency).
    fallback_share: tuple[float, float] = (0.10, 0.40)
    error_share: tuple[float, float] = (0.05, 0.20)
    latency_ratio: tuple[float, float] = (2.0, 4.0)
    exit_factor: float = 0.7             # порог выхода = порог входа · exit_factor (гистерезис)
    min_observations: int = 20           # меньше запросов в окне — доли и задержку не учитываем (как в уроке 4.4)
    enter_hold_s: float = 30.0           # условие входа должно держаться столько секунд подряд
    exit_hold_s: float = 300.0           # условие выхода — столько секунд подряд, и только на одну ступень вниз
    critical_dependencies: frozenset[str] = frozenset({"vector_search"})   # без них сразу emergency
    override_ttl_s: float = 7200.0       # ручное управление само истекает через 2 часа

    def __post_init__(self) -> None:
        # TODO: для каждой пары порогов должно быть 0 < первый < второй, иначе ValueError
        # TODO: exit_factor должен лежать строго между 0 и 1
        # TODO: min_observations, enter_hold_s, exit_hold_s < 0 или override_ttl_s <= 0 -> ValueError
        ...


def signal_levels(
    signals: ModeSignals, config: ModeConfig | None = None, current: Mode = Mode.NORMAL
) -> dict[str, int]:
    """Уровень (1 — degraded, 2 — emergency) каждого сигнала, который хоть что-то требует. Спокойные сигналы не входят."""
    # TODO: config=None -> ModeConfig()
    # TODO: fallback_share, error_share, latency_ratio учитываются только при observations >= config.min_observations.
    #       Уровень по входу = число порогов пары, которые value >= порог. Уровень по удержанию = число порогов пары,
    #       которые value > порог · exit_factor. Итоговый уровень = max(по входу, min(по удержанию, current.level)):
    #       текущий режим держится, пока сигнал не упал ниже порога выхода, но удержание не поднимает режим выше текущего
    # TODO: retry_denied -> "retry_denied": 1 (даже на малой выборке)
    # TODO: budget_state == BLOCK -> "budget_state": 1 (DOWNGRADE режим не меняет)
    # TODO: пересечение dependencies_down и config.critical_dependencies непусто -> "dependencies_down": 2
    ...


def target_mode(
    signals: ModeSignals, config: ModeConfig | None = None, current: Mode = Mode.NORMAL
) -> Mode:
    # TODO: самый тяжёлый из signal_levels(...); нет ни одного сигнала -> Mode.NORMAL
    ...


@dataclass(frozen=True)
class ModeChange:
    at: float            # время по часам контроллера
    from_mode: Mode
    to_mode: Mode
    source: str          # "auto" или "manual"
    reason: str = ""     # для auto: "fallback_share:degraded;retry_denied:degraded"; для manual: "override"
    by: str = ""         # кто включил вручную


class ModeController:
    """Текущий режим сервиса: автоматика с гистерезисом + ручное управление дежурного инженера."""

    def __init__(
        self, config: ModeConfig | None = None, *, clock: Callable[[], float] = time.monotonic
    ) -> None:
        # TODO: сохранить config (None -> ModeConfig()) и clock (все отсчёты времени только через него)
        # TODO: автоматический режим Mode.NORMAL; моменты начала «условие входа держится» и «условие выхода держится»
        #       (None, пока не начались); ручной режим и момент его окончания; момент последней смены;
        #       self.history: list[ModeChange] = []
        ...

    @property
    def automatic_mode(self) -> Mode:
        # TODO: режим, который выбрала автоматика (ручное управление не учитывается)
        ...

    @property
    def mode(self) -> Mode:
        # TODO: ручной режим, если он задан и его срок не истёк (clock() < момент окончания); иначе автоматический
        ...

    def evaluate(self, signals: ModeSignals) -> Mode:
        # Вызывается раз в 10 секунд (подокно из урока 4.4). Возвращает self.mode.
        # TODO: target = target_mode(signals, self.config, current=<автоматический режим>)
        # TODO: target тяжелее текущего: запомнить момент начала (если ещё не помнили), сбросить отсчёт выхода;
        #       если держится >= enter_hold_s — перейти СРАЗУ в target (из normal в emergency можно напрямую),
        #       записать ModeChange(source="auto", reason=<signal_levels в виде "имя:режим;...">)
        # TODO: target легче текущего: запомнить момент начала, сбросить отсчёт входа; если держится >= exit_hold_s —
        #       перейти только на ОДНУ ступень вниз (но не ниже target); запись ModeChange
        # TODO: target равен текущему: сбросить оба отсчёта (короткий всплеск не накапливается)
        # TODO: каждую смену записывать в журнал: logger.warning("mode_change " + json.dumps({...}, ensure_ascii=False))
        #       с ключами from, to, source, reason, by
        # TODO: ручное управление не мешает автоматике считать — она продолжает работать «под» ним
        ...

    def override(self, mode: Mode, by: str, ttl_s: float | None = None) -> Mode:
        # TODO: by пустой -> ValueError (в журнале должно быть, кто принял решение); ttl_s <= 0 -> ValueError
        # TODO: ttl_s=None -> config.override_ttl_s; запомнить режим, автора и момент окончания (clock() + ttl)
        # TODO: если эффективный режим изменился — запись ModeChange(source="manual", reason="override", by=by) и журнал
        # TODO: вернуть self.mode
        ...

    def clear_override(self, by: str = "") -> Mode:
        # TODO: снять ручное управление; если эффективный режим изменился — запись
        #       ModeChange(source="manual", reason="override_cleared", by=by) и журнал; вернуть self.mode
        ...

    def snapshot(self) -> dict:
        # TODO: словарь для GET /metrics/mode: mode, automatic_mode (значения-строки),
        #       override (None или {"mode", "by", "expires_in_s"}; истёкшее ручное управление — None),
        #       since_s (секунд с последней смены, округлить до 3 знаков), changes (число записей в history)
        ...


# ----------------------------------------------------------------------------------------------------------------------
# Задание 2: применение режима к решению маршрутизации и честные ответы при недоступной системе
# ----------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class ModeDecision:
    """Решение маршрутизации после применения режима."""

    decision: RouteDecision               # возможно изменённое: модель, запасная, reason
    mode: Mode
    action: str = ACTION_SERVE            # ACTION_SERVE / ACTION_QUEUE / ACTION_REFUSE
    path: str = SLOW_PATH                 # путь урока 4.1; при ACTION_QUEUE — ASYNC_PATH
    retrieval: str = RETRIEVAL_FULL
    max_top_k: int | None = None
    max_output_tokens: int | None = None
    use_cache: bool = False
    read_only_tools: bool = False
    notice: str | None = None             # текст пользователю в начало ответа; None — не нужен


def is_tool_allowed(
    tool: str | None, mode: Mode, write_tools: Collection[str] = WRITE_TOOLS
) -> bool:
    # TODO: tool is None -> True; в режиме только чтения (MODE_PLANS[mode].read_only_tools) инструмент из write_tools
    #       запрещён; остальные — разрешены
    ...


def apply_mode(
    decision: RouteDecision,
    mode: Mode,
    tier: str | None,
    *,
    path: str = SLOW_PATH,
    feature: str | None = None,
    unhealthy_models: Collection[str] = frozenset(),
) -> ModeDecision:
    # Порядок: класс -> инструмент -> модель -> политика уровня -> ПУТЬ -> РЕЖИМ -> вызов. decision не изменять.
    # TODO: Mode.NORMAL -> ModeDecision(decision (тот же объект), mode, ACTION_SERVE, path, RETRIEVAL_FULL), без notice
    # TODO: tier пустой/None/неизвестный -> DEFAULT_TIER; plan = MODE_PLANS[mode]
    # TODO: к reason дописываются сегменты через ";" (пустой reason — без ведущей «;»): всегда "mode:<режим>",
    #       затем причина действия — см. ниже. Исходный decision не изменять (dataclasses.replace)
    # TODO: первое подходящее правило:
    #       1. feature в plan.features_off: FEATURE_ASYNC_REPORT -> ACTION_QUEUE (notice QUEUE_NOTICE),
    #          FEATURE_PHOTO -> ACTION_REFUSE (notice REFUSE_FEATURE_NOTICE); сегмент "mode_action:<действие>:feature:<функция>"
    #       2. инструмент запрещён is_tool_allowed -> ACTION_REFUSE, READ_ONLY_NOTICE,
    #          сегмент "mode_action:refuse:read_only:<инструмент>"
    #       3. tier == BATCH_TIER -> ACTION_QUEUE, QUEUE_NOTICE, сегмент "mode_action:queue:tier:batch"
    #       4. tier из PROTECTED_TIERS и (режим EMERGENCY или decision.model в unhealthy_models) -> ACTION_QUEUE,
    #          QUEUE_NOTICE, сегмент "mode_action:queue:tier:<уровень>": руководство и юристы не получают тихо
    #          ухудшенный ответ — либо полный, либо честная очередь; модель при этом НЕ заменять
    #       5. иначе ACTION_SERVE: если decision.model в unhealthy_models и есть decision.fallback_model — заменить
    #          модель на запасную (fallback_model станет None), сегмент "mode_substituted:<старая>:<новая>";
    #          для уровней из PROTECTED_TIERS (режим DEGRADED, модель здорова) применить план Mode.NORMAL и notice=None,
    #          для остальных — план режима и notice=MODE_NOTICES[mode]
    # TODO: ACTION_QUEUE -> path=ASYNC_PATH (иначе path без изменений); остальные поля ModeDecision берутся из плана
    #       (при отказе и очереди — из плана режима): retrieval, max_top_k, max_output_tokens, use_cache, read_only_tools
    ...


def source_unavailable(
    tool: Tool,
    *,
    last_success: datetime | None,
    now: datetime,
    max_age_s: float = STALE_MAX_AGE_S,
) -> FailureResponse:
    # Закрывает вопрос «данных на сейчас» из урока 5.1: система-источник не отвечает.
    # TODO: tool.kind == "direct" -> ValueError (у прямого ответа нет внешней системы)
    # TODO: tool.stale_ok и last_success не None и 0 <= (now - last_success) <= max_age_s ->
    #       FailureResponse(ACTION_FALLBACK_SEARCH, SOURCE_STALE_NOTICE с backend и датой "дд.мм.гггг чч:мм" последнего
    #       успешного чтения) — устаревшие данные только с явной датой
    # TODO: иначе FailureResponse(ACTION_UNAVAILABLE, SOURCE_DOWN_NOTICE с backend): честное «данные недоступны»,
    #       никаких чисел, дат и «примерных» значений — любое число было бы выдумкой; это же для личных данных
    #       (отпуск) и для слишком старых или будущих отметок времени
    ...
