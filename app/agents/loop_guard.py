from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

from app.agents.graph_guards import NODE_GUARD_AGENT, PARTIAL_HEADER, PARTIAL_PREVIEW_CHARS, ROUTE_CONTINUE, ROUTE_DEGRADE
from app.agents.loop import (
    ROLE_ASSISTANT,
    ROLE_TOOL,
    ROLE_USER,
    AgentModel,
    AgentResult,
    Message,
    ModelTurn,
    Observation,
    StepEvent,
    StepHook,
    StopReason,
    ToolCall,
    ToolFn,
    run_agent,
)
from app.agents.tool_safety import arguments_hash
from app.agents.trajectory import ClockFn, CostFn

__all__ = [
    "ACTION_CONTINUE",
    "ACTION_HINT",
    "ACTION_SWITCH",
    "ACTION_STOP",
    "REASON_BUDGET_STEPS",
    "REASON_BUDGET_TOOL_CALLS",
    "REASON_BUDGET_TOKENS",
    "REASON_BUDGET_COST",
    "REASON_BUDGET_TIME",
    "REASON_REPEAT",
    "REASON_OSCILLATION",
    "REASON_NO_PROGRESS",
    "BUDGET_REASONS",
    "LOOP_REASONS",
    "GUARD_PREFIX",
    "HARD_MAX_STEPS",
    "RunBudget",
    "DEFAULT_BUDGET",
    "RunUsage",
    "StepRecord",
    "LoopSignal",
    "GuardConfig",
    "Directive",
    "LoopGuardStop",
    "ToolBlockedError",
    "GuardedResult",
    "check_budget",
    "call_fingerprint",
    "result_fingerprint",
    "repeat_count",
    "find_oscillation",
    "stagnation",
    "detect_loop",
    "escalate",
    "build_hint",
    "partial_result",
    "LoopGuard",
    "GuardedModel",
    "guard_tools",
    "run_guarded",
    "records_from_messages",
    "replay_guard",
    "loop_guard_update",
    "route_after_loop_guard",
    "blocked_tools",
]

# --------------------------------------------------------------------------
# Константы и типы (готово, не менять; задание — функции и методы с TODO ниже).
# --------------------------------------------------------------------------

# Реакция на сигнал: лестница «подсказка -> смена стратегии -> остановка».
ACTION_CONTINUE = "continue"
ACTION_HINT = "hint"
ACTION_SWITCH = "switch"
ACTION_STOP = "stop"

# Причины остановки по бюджету (по одной на измерение) и по зацикливанию.
# StopReason из loop.py не меняем: причины этого модуля — строки, их же пишет в degrade_reason граф.
REASON_BUDGET_STEPS = "budget_steps"
REASON_BUDGET_TOOL_CALLS = "budget_tool_calls"
REASON_BUDGET_TOKENS = "budget_tokens"
REASON_BUDGET_COST = "budget_cost"
REASON_BUDGET_TIME = "budget_time"
REASON_REPEAT = "repeat_call"
REASON_OSCILLATION = "oscillation"
REASON_NO_PROGRESS = "no_progress"
BUDGET_REASONS = (
    REASON_BUDGET_STEPS,
    REASON_BUDGET_TOOL_CALLS,
    REASON_BUDGET_TOKENS,
    REASON_BUDGET_COST,
    REASON_BUDGET_TIME,
)
LOOP_REASONS = (REASON_REPEAT, REASON_OSCILLATION, REASON_NO_PROGRESS)

# Сообщение guard в истории начинается с этого префикса: по нему видно, что это не слова пользователя.
GUARD_PREFIX = "[loop_guard]"
# Аварийный потолок цикла run_agent, когда в бюджете нет лимита шагов.
HARD_MAX_STEPS = 100

STOP_MESSAGES: Mapping[str, str] = {
    REASON_BUDGET_STEPS: "Прогон остановлен: исчерпан лимит шагов.",
    REASON_BUDGET_TOOL_CALLS: "Прогон остановлен: исчерпан лимит вызовов инструментов.",
    REASON_BUDGET_TOKENS: "Прогон остановлен: исчерпан бюджет токенов.",
    REASON_BUDGET_COST: "Прогон остановлен: исчерпан бюджет по стоимости.",
    REASON_BUDGET_TIME: "Прогон остановлен: исчерпан лимит времени.",
    REASON_REPEAT: "Прогон остановлен: агент повторяет один и тот же вызов и не получает новых данных.",
    REASON_OSCILLATION: "Прогон остановлен: агент ходит по кругу между одними и теми же вызовами.",
    REASON_NO_PROGRESS: "Прогон остановлен: несколько шагов подряд не дали новой информации.",
}


@dataclass(frozen=True)
class RunBudget:
    """Многомерный бюджет одного прогона. None — измерение не ограничено; 0 — «нельзя», как в Share из урока 5.4."""

    max_steps: int | None = None          # вызовы модели
    max_tool_calls: int | None = None
    max_tokens: int | None = None         # input + output
    max_cost_rub: float | None = None
    max_seconds: float | None = None

    def __post_init__(self) -> None:
        # TODO: любое заданное (не None) измерение < 0 -> ValueError с именем поля в сообщении
        ...

    @classmethod
    def from_share(cls, share: Any) -> RunBudget:
        # Готово: доля команды из урока 5.4 (Share) становится лимитами прогона. Ноль в Share означает «нельзя».
        return cls(
            max_steps=share.llm_calls,
            max_tool_calls=share.tool_calls,
            max_tokens=share.tokens,
            max_cost_rub=share.cost_rub,
            max_seconds=share.seconds,
        )


DEFAULT_BUDGET = RunBudget(max_steps=25, max_tool_calls=20, max_tokens=60_000, max_cost_rub=30.0, max_seconds=120.0)


@dataclass(frozen=True)
class RunUsage:
    """Сколько прогон уже потратил по каждому измерению бюджета."""

    steps: int = 0
    tool_calls: int = 0
    tokens: int = 0
    cost_rub: float = 0.0
    seconds: float = 0.0


@dataclass(frozen=True)
class StepRecord:
    """Один шаг с вызовом инструмента в виде отпечатков: сами аргументы и тексты guard не хранит."""

    step: int
    tool: str
    call_fp: str       # отпечаток вызова: инструмент + канонические аргументы
    result_fp: str     # отпечаток результата
    is_error: bool = False


@dataclass(frozen=True)
class LoopSignal:
    """Что нашёл детектор: причина (одна из LOOP_REASONS), пояснение и инструменты, участвующие в петле."""

    reason: str
    detail: str
    tools: tuple[str, ...]


@dataclass(frozen=True)
class GuardConfig:
    budget: RunBudget = DEFAULT_BUDGET
    repeat_threshold: int = 3          # столько раз подряд тот же вызов с тем же результатом — повтор
    window: int = 10                   # сколько последних шагов смотрит детектор повторов
    oscillation_cycles: int = 2        # сколько полных циклов A-B считаются осцилляцией
    max_period: int = 3                # самый длинный цикл, который ищем (A-B, A-B-C)
    no_progress_steps: int = 5         # K: столько шагов подряд без новой информации — стоп-сигнал
    reserve_tokens: int = 0            # запас на следующий шаг, как step_reserve_tokens в graph_guards
    reserve_cost_rub: float = 0.0
    ladder: tuple[str, ...] = (ACTION_HINT, ACTION_SWITCH)   # реакции по порядку; когда они кончились — стоп

    def __post_init__(self) -> None:
        # TODO: repeat_threshold < 2, oscillation_cycles < 2, max_period < 2, no_progress_steps < 2,
        #       window < repeat_threshold, reserve_tokens < 0 или reserve_cost_rub < 0 -> ValueError
        # TODO: ladder: каждый элемент из (ACTION_HINT, ACTION_SWITCH), без повторов; пустая лестница допустима
        #       (первое же срабатывание — остановка); иначе ValueError
        ...


@dataclass(frozen=True)
class Directive:
    """Решение guard перед следующим шагом."""

    action: str                                    # ACTION_*
    reason: str = ""                               # причина; пусто у ACTION_CONTINUE
    message: str = ""                              # текст для модели (hint/switch) или для пользователя (stop)
    blocked: frozenset[str] = frozenset()          # инструменты, закрытые после смены стратегии
    signal: LoopSignal | None = None

    @property
    def stop(self) -> bool:
        return self.action == ACTION_STOP


class LoopGuardStop(Exception):
    """Guard запретил следующий шаг. Бросается из GuardedModel.decide: run_agent превратит его в MODEL_ERROR,
    а run_guarded распознает и подменит причину остановки."""

    def __init__(self, directive: Directive) -> None:
        super().__init__(directive.reason)
        self.directive = directive


class ToolBlockedError(RuntimeError):
    """Инструмент закрыт после смены стратегии. run_agent превратит исключение в Observation с is_error."""


@dataclass(frozen=True)
class GuardedResult:
    agent: AgentResult                 # результат цикла как есть (при остановке guard — MODEL_ERROR с LoopGuardStop)
    stop_reason: str                   # StopReason.value цикла или причина guard из BUDGET_REASONS / LOOP_REASONS
    answer: str | None                 # финальный ответ модели либо частичный результат при остановке guard
    partial: bool                      # True: ответ собран guard из наблюдений, модель его не давала
    directives: tuple[Directive, ...]  # все вмешательства guard по порядку (последнее может быть стопом)
    usage: RunUsage

    @property
    def ok(self) -> bool:
        return self.agent.ok


# --------------------------------------------------------------------------
# Задание 1: бюджет, отпечатки, детекторы, лестница реакций
# --------------------------------------------------------------------------


def check_budget(
    budget: RunBudget,
    usage: RunUsage,
    *,
    reserve_tokens: int = 0,
    reserve_cost_rub: float = 0.0,
) -> str | None:
    # Возвращает причину первого исчерпанного измерения или None. Чистая функция.
    # TODO: порядок проверки: steps, tool_calls, tokens, cost, seconds. Измерение None пропускается
    # TODO: исчерпано — это >=: steps >= max_steps, tool_calls >= max_tool_calls, seconds >= max_seconds
    # TODO: tokens и cost — с запасом на следующий шаг: usage.tokens + reserve_tokens >= max_tokens,
    #       usage.cost_rub + reserve_cost_rub >= max_cost_rub
    # TODO: вернуть REASON_BUDGET_STEPS / TOOL_CALLS / TOKENS / COST / TIME
    ...


def call_fingerprint(call: ToolCall) -> str:
    # Отпечаток вызова: «инструмент + канонические аргументы».
    # TODO: f"{call.name}:{arguments_hash(call.arguments)[:16]}" — arguments_hash и canonical_json из tool_safety.py (урок 2.3).
    #       Порядок ключей и 1500 против 1500.0 не должны менять отпечаток
    ...


def result_fingerprint(observation: Observation) -> str:
    # Отпечаток результата: что именно инструмент вернул.
    # TODO: нормализовать текст: пробельные последовательности (пробелы, переводы строк, табы) -> один пробел, края обрезать
    # TODO: sha256 (hex, первые 16 символов) от строки f"{tool_name}\n{'err' if is_error else 'ok'}\n{нормализованный текст}"
    #       Одинаковый текст у ошибки и у успеха — разные отпечатки; тот же текст у другого инструмента — тоже
    ...


def repeat_count(records: Sequence[StepRecord], *, window: int = 10) -> int:
    # Сколько раз ПОСЛЕДНИЙ шаг «повторился» среди последних `window` шагов (включая сам последний).
    # TODO: пустой список -> 0
    # TODO: считать шаги окна с тем же call_fp И тем же result_fp, что у последнего. Они не обязаны идти подряд
    #       (A, B, A, C, A — это три повтора A). Тот же вызов с другим результатом не повтор
    ...


def find_oscillation(
    records: Sequence[StepRecord],
    *,
    min_cycles: int = 2,
    max_period: int = 3,
) -> tuple[int, int] | None:
    # Ищет в хвосте записей цикл из period >= 2 разных шагов, повторённый не меньше min_cycles раз. Возвращает (period, cycles).
    # Шаг-единица — пара (call_fp, result_fp).
    # TODO: для period от 2 до max_period (меньший period приоритетнее): хвост из period * min_cycles единиц должен быть
    #       периодичным (unit[i] == unit[i + period]), а внутри одного периода — минимум 2 разные единицы
    #       (A, A, A, A — это повтор, не осцилляция). Записей меньше нужного -> None
    # TODO: cycles — сколько полных периодов подряд повторилось в хвосте на самом деле (A-B-A-B-A-B -> (2, 3))
    ...


def stagnation(records: Sequence[StepRecord], *, since: int = 0) -> int:
    # Метрика «нет прогресса»: сколько последних шагов подряд не принесли новой информации.
    # TODO: проиграть все записи по порядку с множеством уже виденных result_fp. Шаг — прогресс, если
    #       его result_fp раньше не встречался и это не ошибка (is_error). Ошибка прогрессом не считается никогда
    # TODO: вернуть длину хвоста из шагов без прогресса, но не больше len(records) - since:
    #       записи до индекса `since` участвуют в «виденном», но в счёт хвоста не входят
    ...


def detect_loop(records: Sequence[StepRecord], config: GuardConfig, *, since: int = 0) -> LoopSignal | None:
    # Применяет детекторы к записям начиная с индекса `since` (всё, что раньше, после вмешательства не считается).
    # TODO: порядок проверки: повтор -> осцилляция -> нет прогресса; вернуть первый сработавший
    # TODO: повтор: repeat_count(records[since:], window=config.window) >= config.repeat_threshold -> REASON_REPEAT;
    #       tools = (имя инструмента последней записи,)
    # TODO: осцилляция: find_oscillation(records[since:], min_cycles=..., max_period=...) -> REASON_OSCILLATION;
    #       tools = имена инструментов хвоста длиной period (по порядку, без повторов)
    # TODO: нет прогресса: stagnation(records, since=since) >= config.no_progress_steps -> REASON_NO_PROGRESS;
    #       tools = имена инструментов этого хвоста (по порядке первого появления)
    # TODO: detail — короткое пояснение по-русски (какой вызов, сколько раз); нет сигнала -> None
    ...


def escalate(interventions: int, ladder: Sequence[str]) -> str:
    # Какая реакция следует за (interventions + 1)-м срабатыванием детектора.
    # TODO: interventions < 0 -> ValueError; interventions < len(ladder) -> ladder[interventions]; иначе ACTION_STOP
    ...


# --------------------------------------------------------------------------
# Тексты подсказок (готово, не менять)
# --------------------------------------------------------------------------


def build_hint(signal: LoopSignal, action: str, blocked: frozenset[str] = frozenset()) -> str:
    tools = ", ".join(signal.tools)
    if action == ACTION_HINT:
        return (
            f"{GUARD_PREFIX} {signal.detail} (инструменты: {tools}). Не повторяй этот вызов с теми же данными: "
            "используй уже полученные результаты, измени подход или дай ответ с тем, что известно."
        )
    if action == ACTION_SWITCH:
        closed = ", ".join(sorted(blocked))
        return (
            f"{GUARD_PREFIX} {signal.detail} Подсказка не помогла. Инструменты закрыты: {closed}. "
            "Смени стратегию: ответь по уже собранным данным, используй другие инструменты или честно скажи, чего не хватает."
        )
    raise ValueError(f"для действия {action!r} подсказки нет")


# --------------------------------------------------------------------------
# Задание 2: guard прогона и подключение к loop.py и графу
# --------------------------------------------------------------------------


def partial_result(
    observations: Sequence[Observation],
    directive: Directive,
    *,
    max_items: int = 3,
    preview_chars: int = PARTIAL_PREVIEW_CHARS,
) -> str:
    # Честный частичный результат при остановке guard. Зацикленный прогон копит одинаковые observation — их не повторяем.
    # TODO: заголовок = STOP_MESSAGES.get(directive.reason, "Прогон остановлен.")
    # TODO: кандидаты — observation без ошибки и с непустым (после strip) текстом; строка = f"{tool_name}: {content}"
    # TODO: дубликаты (одна и та же строка) оставить один раз — по последнему появлению; взять последние max_items
    #       в порядке появления; длиннее preview_chars обрезать и дописать «…»
    # TODO: нет кандидатов или max_items <= 0 -> вернуть только заголовок;
    #       иначе: заголовок, пустая строка, PARTIAL_HEADER, строки "- <строка>" (соединить символом перевода строки)
    ...


class LoopGuard:
    """Guard одного прогона: бюджет, отпечатки, детекторы, лестница реакций. Один объект — один прогон."""

    def __init__(
        self,
        config: GuardConfig | None = None,
        *,
        clock: ClockFn = time.monotonic,
        cost_fn: CostFn | None = None,
        started_at: float | None = None,
    ) -> None:
        self._config = config or GuardConfig()
        self._clock = clock
        self._cost_fn = cost_fn
        self._started_at = clock() if started_at is None else started_at
        self._records: list[StepRecord] = []
        self._steps = 0
        self._tool_calls = 0
        self._tokens = 0
        self._cost_rub = 0.0
        self._mark = 0                                  # с какой записи считаем после последнего вмешательства
        self._directives: list[Directive] = []          # все вмешательства
        self._blocked: frozenset[str] = frozenset()
        self._pending = Directive(ACTION_CONTINUE)      # решение перед следующим шагом
        self._stop: Directive | None = None

    @property
    def config(self) -> GuardConfig:
        return self._config

    @property
    def records(self) -> tuple[StepRecord, ...]:
        return tuple(self._records)

    @property
    def directives(self) -> tuple[Directive, ...]:
        return tuple(self._directives)

    @property
    def blocked(self) -> frozenset[str]:
        return self._blocked

    @property
    def stop(self) -> Directive | None:
        return self._stop

    @property
    def switched(self) -> bool:
        return any(d.action == ACTION_SWITCH for d in self._directives)

    @property
    def usage(self) -> RunUsage:
        # TODO: RunUsage из счётчиков; seconds = clock() - started_at (не меньше 0)
        ...

    def charge(self, *, steps: int = 0, tool_calls: int = 0, input_tokens: int = 0, output_tokens: int = 0) -> None:
        # Учёт расхода. Вызывается и из on_step, и при восстановлении по состоянию графа.
        # TODO: прибавить steps, tool_calls, input_tokens + output_tokens к счётчикам
        # TODO: cost_fn задан -> прибавить cost_fn(input_tokens, output_tokens) к cost_rub (иначе стоимость не растёт)
        ...

    def add_record(self, record: StepRecord) -> None:
        # Добавляет шаг и СРАЗУ решает, что делать перед следующим: результат лежит в _pending и отдаётся из check().
        # TODO: после остановки (self._stop не None) запись добавить, но решения не менять
        # TODO: signal = detect_loop(self._records, self._config, since=self._mark); сигнала нет -> _pending = CONTINUE
        # TODO: сигнал есть: action = escalate(len(self._directives), self._config.ladder).
        #       Считаются все вмешательства, включая прошлые; после любого вмешательства _mark = len(self._records)
        # TODO: ACTION_SWITCH: self._blocked |= set(signal.tools); Directive(..., blocked=self._blocked, message=build_hint(...))
        # TODO: ACTION_HINT: Directive(ACTION_HINT, signal.reason, build_hint(...), signal=signal)
        # TODO: ACTION_STOP: Directive(ACTION_STOP, signal.reason, STOP_MESSAGES[signal.reason], signal=signal); запомнить в _stop
        # TODO: вмешательство добавить в _directives и сделать _pending
        ...

    def on_step(self, event: StepEvent) -> None:
        # Хук для run_agent(on_step=...).
        # TODO: event.turn не None: charge(steps=1, input_tokens/output_tokens из turn, tool_calls=1, если turn просит инструмент)
        # TODO: есть и turn.tool_call, и event.observation: add_record(StepRecord(event.step, имя, call_fingerprint, result_fingerprint, is_error))
        # TODO: события без turn (упавшая модель) расход не увеличивают
        ...

    def check(self) -> Directive:
        # Решение перед следующим вызовом модели. Идемпотентно: два вызова подряд без нового шага дают одно и то же и не эскалируют.
        # TODO: остановка уже принята -> вернуть её (залипает)
        # TODO: check_budget(config.budget, self.usage, reserve_tokens=..., reserve_cost_rub=...) -> причина:
        #       Directive(ACTION_STOP, причина, STOP_MESSAGES[причина]); запомнить в _stop и добавить в _directives
        # TODO: иначе вернуть self._pending
        ...


class GuardedModel:
    """Обёртка над AgentModel (как PinnedContextModel и CompactingModel): перед шагом спрашивает guard."""

    def __init__(self, inner: AgentModel, guard: LoopGuard, *, fallback: AgentModel | None = None) -> None:
        self._inner = inner
        self._guard = guard
        self._fallback = fallback

    def decide(self, messages: Sequence[Message]) -> ModelTurn:
        # TODO: directive = guard.check(); directive.stop -> raise LoopGuardStop(directive) ДО вызова модели
        # TODO: после смены стратегии (guard.switched) и при наличии fallback решает fallback, иначе inner
        # TODO: hint/switch -> модели отдать tuple(messages) + (Message(ROLE_USER, directive.message),);
        #       историю цикла (аргумент messages) не менять: подсказка живёт только во входе этого шага
        # TODO: continue -> модели отдать tuple(messages)
        ...


def guard_tools(tools: Mapping[str, ToolFn], guard: LoopGuard) -> dict[str, ToolFn]:
    # Обёртка над набором инструментов: после смены стратегии закрытые инструменты не выполняются.
    # TODO: для каждого имени вернуть функцию, которая ПРИ ВЫЗОВЕ проверяет guard.blocked (не при создании обёртки):
    #       имя закрыто -> raise ToolBlockedError(...) с именем инструмента; иначе вызвать оригинал и вернуть его результат
    ...


def run_guarded(
    model: AgentModel,
    tools: Mapping[str, ToolFn],
    task: str,
    *,
    config: GuardConfig | None = None,
    guard: LoopGuard | None = None,
    fallback: AgentModel | None = None,
    clock: ClockFn = time.monotonic,
    cost_fn: CostFn | None = None,
    system_prompt: str = "",
    on_step: StepHook | None = None,
) -> GuardedResult:
    # Агентный цикл урока 1.1 под защитой guard. loop.py не меняется.
    # TODO: guard = guard or LoopGuard(config, clock=clock, cost_fn=cost_fn)
    # TODO: hook: сначала guard.on_step(event), затем on_step(event), если задан (например, TrajectoryRecorder.on_step)
    # TODO: max_steps для run_agent = budget.max_steps + 1, а без лимита шагов — HARD_MAX_STEPS (запасной предохранитель:
    #       первым срабатывает guard, а не max_steps цикла); run_agent(GuardedModel(model, guard, fallback=fallback),
    #       guard_tools(tools, guard), task, max_steps=..., system_prompt=..., on_step=hook)
    # TODO: guard.stop есть, result.stop_reason is MODEL_ERROR и в result.error имя LoopGuardStop ->
    #       GuardedResult(agent=result, stop_reason=stop.reason, answer=partial_result(result.observations, stop), partial=True, ...)
    # TODO: иначе stop_reason = result.stop_reason.value, answer = result.answer, partial=False
    # TODO: directives = guard.directives, usage = guard.usage
    ...


def records_from_messages(
    messages: Sequence[Message],
    *,
    is_error: Callable[[Message], bool] | None = None,
) -> list[StepRecord]:
    # История графа -> записи для детекторов. Вызов — ассистентское сообщение с tool_call, результат — следующее сообщение ROLE_TOOL.
    # TODO: идти по messages; ROLE_ASSISTANT с tool_call запоминается как ожидающий вызов; ROLE_TOOL при ожидающем вызове
    #       закрывает его: StepRecord(номер с 1, имя инструмента, call_fingerprint, result_fingerprint(Observation(...)), is_error)
    # TODO: is_error по умолчанию всегда False (в сообщении графа признак ошибки не сохраняется); функцию можно передать
    # TODO: прочие сообщения (user, system, подсказки guard), tool-сообщение без вызова и вызов без результата — игнорировать
    ...


def replay_guard(
    state: Mapping[str, Any],
    config: GuardConfig,
    *,
    started_at: float | None = None,
    clock: ClockFn = time.monotonic,
    cost_fn: CostFn | None = None,
    is_error: Callable[[Message], bool] | None = None,
) -> LoopGuard:
    # Восстанавливает guard по состоянию графа: он чистая функция состояния и переживает перезапуск и replay из checkpoint.
    # TODO: LoopGuard(config, clock=clock, cost_fn=cost_fn, started_at=started_at)
    # TODO: add_record для каждой записи records_from_messages(state.get("messages", []), is_error=is_error) по порядку
    # TODO: charge(steps=agent_steps, tool_calls=tool_calls, input_tokens=input_tokens, output_tokens=output_tokens)
    #       из state (нет поля -> 0). Это итоговые счётчики графа, а не приращения
    ...


def loop_guard_update(
    state: Mapping[str, Any],
    config: GuardConfig,
    *,
    started_at: float | None = None,
    clock: ClockFn = time.monotonic,
    cost_fn: CostFn | None = None,
    is_error: Callable[[Message], bool] | None = None,
) -> dict[str, Any]:
    # Тело guard-узла графа, совместимое с guard_update из graph_guards.py. state не менять; возвращать только изменения.
    # TODO: directive = replay_guard(...).check()
    # TODO: stop -> {"guard_route": ROUTE_DEGRADE, "degrade_reason": directive.reason, "trace": [NODE_GUARD_AGENT]}
    # TODO: hint/switch -> {"guard_route": ROUTE_CONTINUE, "messages": [Message(ROLE_USER, directive.message)], "trace": [...]}
    # TODO: continue -> {"guard_route": ROUTE_CONTINUE, "trace": [NODE_GUARD_AGENT]}
    ...


def route_after_loop_guard(state: Mapping[str, Any]) -> str:
    # TODO: как route_after_guard из 3.2 (fail-closed): ROUTE_CONTINUE только при state["guard_route"] == ROUTE_CONTINUE,
    #       иначе ROUTE_DEGRADE
    ...


def blocked_tools(
    state: Mapping[str, Any],
    config: GuardConfig,
    *,
    started_at: float | None = None,
    clock: ClockFn = time.monotonic,
) -> frozenset[str]:
    # Готово: какие инструменты закрыты к этому месту прогона. Нужна узлу tools графа, чтобы не выполнять закрытые.
    return replay_guard(state, config, started_at=started_at, clock=clock).blocked
