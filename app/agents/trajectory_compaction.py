from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from hashlib import sha256
from typing import Any, Callable, Mapping, Protocol, Sequence

from app.agents.agent_state import is_pinned_message
from app.agents.loop import ROLE_ASSISTANT, ROLE_TOOL, AgentModel, Message, ModelTurn, ToolFn
from app.context.context_summarizer import SummarizeFn, estimate_tokens
from app.context.token_budget_allocator import BudgetCategory, TokenBudgetAllocator

__all__ = [
    "STRATEGY_CLEAR",
    "STRATEGY_SUMMARY",
    "STRATEGY_OFFLOAD",
    "COMPACTED_PREFIX",
    "DEFAULT_TRIGGER_TOKENS",
    "DEFAULT_TARGET_TOKENS",
    "DEFAULT_KEEP_LAST_STEPS",
    "DEFAULT_MIN_REPLACE_TOKENS",
    "DEFAULT_OFFLOAD_MIN_TOKENS",
    "DEFAULT_PREVIEW_CHARS",
    "TokenCounter",
    "CompactionConfig",
    "Exchange",
    "Replacement",
    "CompactionResult",
    "CompactionStats",
    "ArtifactStore",
    "InMemoryArtifactStore",
    "CompactingModel",
    "message_tokens",
    "history_tokens",
    "find_exchanges",
    "check_pairing",
    "is_compacted_message",
    "build_summary_prompt",
    "render_compacted",
    "choose_strategy",
    "compact_history",
    "make_artifact_tool",
    "history_budget",
    "config_from_budget",
    "cumulative_input_tokens",
    "cumulative_input_tokens_compacted",
]

# Как заменён результат инструмента. Очистка и сводка необратимы, вынос сохраняет оригинал во внешнем хранилище.
STRATEGY_CLEAR = "clear"
STRATEGY_SUMMARY = "summary"
STRATEGY_OFFLOAD = "offload"

# Любое сообщение, заменённое компактором, начинается с этого префикса: повторно его не сжимают.
COMPACTED_PREFIX = "[сжато:"

DEFAULT_TRIGGER_TOKENS = 12_000      # история больше этого порога -> запускаем компакцию
DEFAULT_TARGET_TOKENS = 8_000        # компакция идёт, пока история не станет не больше этого значения
DEFAULT_KEEP_LAST_STEPS = 3          # последние N обменов «вызов + результат» остаются дословно
DEFAULT_MIN_REPLACE_TOKENS = 300     # результаты короче этого не трогаем: замена не окупится
DEFAULT_OFFLOAD_MIN_TOKENS = 1_500   # результаты не короче этого выносим во внешнее хранилище (если оно есть)
DEFAULT_PREVIEW_CHARS = 160          # сколько символов начала результата оставить в замене

# Счётчик токенов: тот же контракт, что у ContextSummarizer и TokenBudgetAllocator курса 4.
TokenCounter = Callable[[str], int]


# --------------------------------------------------------------------------
# Конфигурация и результат (dataclass'ы готовы, кроме проверки конфигурации)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class CompactionConfig:
    trigger_tokens: int = DEFAULT_TRIGGER_TOKENS
    target_tokens: int = DEFAULT_TARGET_TOKENS
    keep_last_steps: int = DEFAULT_KEEP_LAST_STEPS
    min_replace_tokens: int = DEFAULT_MIN_REPLACE_TOKENS
    offload_min_tokens: int = DEFAULT_OFFLOAD_MIN_TOKENS
    preview_chars: int = DEFAULT_PREVIEW_CHARS

    def __post_init__(self) -> None:
        # TODO: trigger_tokens < 1 или target_tokens < 1 -> ValueError
        # TODO: target_tokens > trigger_tokens -> ValueError (иначе компакция сработает и сразу «недожмёт»)
        # TODO: keep_last_steps < 0, min_replace_tokens < 0, offload_min_tokens < 0 -> ValueError
        # TODO: preview_chars < 1 -> ValueError
        ...


@dataclass(frozen=True)
class Exchange:
    """Один шаг цикла в истории: вызов инструмента (assistant) и его observation (tool)."""

    call_index: int
    result_index: int | None     # None: у вызова нет результата


@dataclass(frozen=True)
class Replacement:
    index: int                   # позиция сообщения в истории
    tool_name: str
    strategy: str                # STRATEGY_*
    tokens_before: int
    tokens_after: int
    ref: str = ""                # ссылка на оригинал во внешнем хранилище (только у STRATEGY_OFFLOAD)


@dataclass(frozen=True)
class CompactionResult:
    messages: tuple[Message, ...]
    tokens_before: int
    tokens_after: int
    replacements: tuple[Replacement, ...] = ()
    triggered: bool = False      # история превысила порог и компакция запускалась

    @property
    def tokens_saved(self) -> int:
        return self.tokens_before - self.tokens_after


@dataclass
class CompactionStats:
    """Накопленная статистика обёртки за прогон: сколько токенов НЕ ушло в модель."""

    calls: int = 0               # сколько раз вызывали decide
    compactions: int = 0         # в скольких вызовах компакция запускалась
    tokens_before: int = 0       # сумма размеров истории до компакции по всем вызовам
    tokens_after: int = 0        # сумма размеров того, что реально ушло в модель
    replaced: int = 0            # сумма замен по всем вызовам
    offloaded: int = 0           # сколько из них — вынос во внешнее хранилище

    @property
    def tokens_saved(self) -> int:
        return self.tokens_before - self.tokens_after


# --------------------------------------------------------------------------
# Подсчёт токенов и разбор истории
# --------------------------------------------------------------------------


def message_tokens(message: Message, count_tokens: TokenCounter = estimate_tokens) -> int:
    # TODO: count_tokens(message.content)
    # TODO: если у сообщения есть tool_call — добавить count_tokens(f"{name} {json}"), где json — это
    #       json.dumps(dict(arguments), ensure_ascii=False, sort_keys=True)
    ...


def history_tokens(messages: Sequence[Message], count_tokens: TokenCounter = estimate_tokens) -> int:
    # TODO: сумма message_tokens по всем сообщениям (пустая история -> 0)
    ...


def find_exchanges(messages: Sequence[Message]) -> tuple[Exchange, ...]:
    # TODO: для каждого assistant-сообщения с tool_call (в порядке истории): если СЛЕДУЮЩЕЕ сообщение — ROLE_TOOL
    #       с тем же tool_name, что и call.name -> Exchange(i, i + 1); иначе Exchange(i, None)
    # TODO: tool-сообщения, которые не стоят сразу после своего вызова, в обмены не входят
    ...


def check_pairing(messages: Sequence[Message]) -> tuple[str, ...]:
    # Инвариант, который компакция обязана сохранять: каждый вызов инструмента сразу сопровождается своим результатом,
    # и у каждого результата есть вызов прямо перед ним.
    # TODO: по одной строке на каждую проблему (пустой кортеж — история парная):
    #   - assistant-вызов без результата сразу после него: f"вызов без результата: сообщение {i}"
    #   - tool-сообщение, перед которым нет вызова с тем же именем: f"результат без вызова: сообщение {j}"
    ...


def is_compacted_message(message: Message) -> bool:
    # TODO: ROLE_TOOL и content начинается с COMPACTED_PREFIX
    ...


# --------------------------------------------------------------------------
# Замена одного результата инструмента
# --------------------------------------------------------------------------


def build_summary_prompt(task: str, tool_name: str, content: str) -> str:
    # Запрос-ориентированная сводка, как в ContextSummarizer.build_prompt (курс 4, урок 4.1): модель сводки должна знать,
    # ради какой задачи сокращает текст. Результат отдаётся в SummarizeFn.
    # TODO: вернуть строку, которая содержит и task, и tool_name, и content ПОЛНОСТЬЮ. Рекомендуемый шаблон:
    #   f"Сократи результат инструмента «{tool_name}», сохранив всё, что нужно для задачи: «{task}». "
    #   f"Оставь идентификаторы, суммы, даты и статусы.\n\n{content}"
    ...


def render_compacted(strategy: str, tool_name: str, tokens: int, body: str, *, ref: str = "") -> str:
    # TODO: первая строка — заголовок, затем "\n" и body. Заголовок (ровно такой формат, ref только если он не пуст):
    #   f"{COMPACTED_PREFIX} {strategy}; инструмент {tool_name}; было ~{tokens} ток."  (+ f"; ref={ref}" при непустом ref)  + "]"
    #   пример: "[сжато: offload; инструмент find_order; было ~4200 ток.; ref=art-1a2b3c4d]\nНачало текста"
    ...


def choose_strategy(
    tokens: int,
    config: CompactionConfig,
    *,
    has_summarizer: bool,
    has_store: bool,
) -> str | None:
    # TODO: tokens < config.min_replace_tokens -> None (заменять не нужно)
    # TODO: есть хранилище и tokens >= config.offload_min_tokens -> STRATEGY_OFFLOAD (оригинал не теряем)
    # TODO: иначе есть summarize_fn -> STRATEGY_SUMMARY
    # TODO: иначе STRATEGY_CLEAR
    ...


def _replace_content(
    strategy: str,
    message: Message,
    tokens: int,
    *,
    task: str,
    config: CompactionConfig,
    summarize_fn: SummarizeFn | None,
    store: ArtifactStore | None,
) -> tuple[str, str, str]:
    # Возвращает (новый текст, фактическая стратегия, ref). Приватный помощник compact_history.
    # TODO: preview = message.content[: config.preview_chars]
    # TODO: STRATEGY_OFFLOAD: ref = store.put(message.content); тело — сводка (если есть summarize_fn и она удалась,
    #       см. ниже) иначе preview; стратегия остаётся STRATEGY_OFFLOAD: оригинал сохранён, потери нет
    # TODO: STRATEGY_SUMMARY: тело = summarize_fn(build_summary_prompt(task, message.tool_name, message.content)).strip()
    #       Исключение summarize_fn, пустая сводка или сводка не короче оригинала (по токенам оригинала `tokens` и
    #       счётчику) -> откат на STRATEGY_CLEAR: сводка не должна ронять агента и не должна быть дороже оригинала.
    #       Счётчик токенов сюда не передаётся: сравнивайте len(сводка) с len(оригинал) — этого достаточно
    # TODO: STRATEGY_CLEAR: тело = preview
    # TODO: текст = render_compacted(фактическая стратегия, message.tool_name, tokens, тело, ref=ref)
    ...


def compact_history(
    messages: Sequence[Message],
    config: CompactionConfig | None = None,
    *,
    count_tokens: TokenCounter = estimate_tokens,
    summarize_fn: SummarizeFn | None = None,
    store: ArtifactStore | None = None,
    task: str = "",
) -> CompactionResult:
    # Чистая функция: вход не меняется, возвращается новая история ТОЙ ЖЕ длины и с теми же ролями.
    # TODO: config None -> CompactionConfig(); messages = tuple(messages); before = history_tokens(...)
    # TODO: before <= config.trigger_tokens -> CompactionResult(messages, before, before, (), triggered=False)
    # TODO: обмены = find_exchanges(messages). Последние config.keep_last_steps обменов защищены целиком
    #       (и вызов, и результат). Кандидаты — результаты остальных обменов, у которых result_index не None,
    #       от старых к новым
    # TODO: кандидата пропустить, если: сообщение is_pinned_message, is_compacted_message, либо его токенов
    #       меньше config.min_replace_tokens (через choose_strategy -> None)
    # TODO: пока текущий размер истории > config.target_tokens: взять следующего кандидата, strategy = choose_strategy(...),
    #       текст через _replace_content; если новый текст НЕ короче старого по токенам — оставить как есть
    #       (замена без выгоды не записывается). Иначе заменить сообщение через dataclasses.replace(content=...)
    #       (роль, tool_name и остальные поля сохраняются) и записать Replacement(index, tool_name, strategy,
    #       tokens_before, tokens_after, ref)
    # TODO: assistant-сообщения с вызовами, system, user и закреплённые факты НИКОГДА не удаляются и не меняются:
    #       пара «вызов — результат» не разрывается, потому что меняется только content у результата
    # TODO: вернуть CompactionResult(новая история, before, history_tokens(новая), replacements, triggered=True)
    ...


# --------------------------------------------------------------------------
# Внешнее хранилище больших результатов
# --------------------------------------------------------------------------


class ArtifactStore(Protocol):
    def put(self, content: str) -> str: ...
    def get(self, ref: str) -> str: ...


class InMemoryArtifactStore:
    """Хранилище в памяти процесса. В production — объектное хранилище или БД с TTL и правами доступа."""

    def __init__(self) -> None:
        self._items: dict[str, str] = {}

    def put(self, content: str) -> str:
        # TODO: ref = "art-" + первые 8 символов sha256(content.encode("utf-8")).hexdigest()
        # TODO: одинаковый текст -> тот же ref (идемпотентно, повторный put ничего не дублирует)
        # TODO: сохранить content в self._items[ref] и вернуть ref
        ...

    def get(self, ref: str) -> str:
        # TODO: неизвестный ref -> KeyError(ref); иначе сохранённый текст
        ...

    def __len__(self) -> int:
        # TODO: сколько разных артефактов хранится
        ...


def make_artifact_tool(store: ArtifactStore) -> ToolFn:
    # Инструмент для агента: вернуть оригинал по ссылке из сжатого сообщения. Прочитанный текст снова попадёт в историю.
    # TODO: вернуть функцию (arguments: Mapping[str, Any]) -> str, которая отдаёт store.get(str(arguments["ref"]))
    #       Нет ключа "ref" или неизвестная ссылка — исключение пробрасывать (цикл превратит его в observation с ошибкой)
    ...


# --------------------------------------------------------------------------
# Подключение к циклу: обёртка над AgentModel, loop.py не меняется
# --------------------------------------------------------------------------


class CompactingModel:
    """Показывает внутренней модели сжатый вид истории. Полная история остаётся у цикла, траектория (урок 1.2) — полной."""

    def __init__(
        self,
        inner: AgentModel,
        config: CompactionConfig | None = None,
        *,
        count_tokens: TokenCounter = estimate_tokens,
        summarize_fn: SummarizeFn | None = None,
        store: ArtifactStore | None = None,
        task: str = "",
    ) -> None:
        self._inner = inner
        self._config = config or CompactionConfig()
        self._count_tokens = count_tokens
        self._store = store
        self._task = task
        self._summaries: dict[str, str] = {}
        self._summarize_fn = self._memoize(summarize_fn)
        self.stats = CompactionStats()
        self.last_result: CompactionResult | None = None

    def _memoize(self, summarize_fn: SummarizeFn | None) -> SummarizeFn | None:
        # TODO: None -> None
        # TODO: иначе вернуть функцию-обёртку: результат для одного и того же промпта считается ОДИН раз
        #       (кэш в self._summaries) — иначе каждый шаг цикла заново оплачивал бы сводки одних и тех же результатов.
        #       Исключение summarize_fn не кэшируется и пробрасывается дальше (его перехватит компактор)
        ...

    def decide(self, messages: Sequence[Message]) -> ModelTurn:
        # TODO: result = compact_history(messages, self._config, count_tokens=..., summarize_fn=self._summarize_fn,
        #       store=self._store, task=self._task); сохранить в self.last_result
        # TODO: обновить self.stats: calls += 1; compactions += 1 только если result.triggered; tokens_before/after += ...;
        #       replaced += len(result.replacements); offloaded += число замен со STRATEGY_OFFLOAD
        # TODO: вернуть self._inner.decide(result.messages)
        ...


# --------------------------------------------------------------------------
# Бюджеты курса 4
# --------------------------------------------------------------------------


def history_budget(
    allocator: TokenBudgetAllocator,
    category: BudgetCategory = BudgetCategory.SESSION_HISTORY,
) -> int:
    # Бюджет истории агента берём у TokenBudgetAllocator (курс 4, урок 6.1), а не придумываем число.
    # TODO: budgets = allocator.allocate_category_budgets(); категории нет в словаре или бюджет <= 0 -> ValueError
    # TODO: вернуть бюджет категории
    ...


def config_from_budget(budget_tokens: int, *, target_ratio: float = 0.7, **overrides: int) -> CompactionConfig:
    # TODO: budget_tokens < 1 или target_ratio не в (0, 1] -> ValueError
    # TODO: CompactionConfig(trigger_tokens=budget_tokens, target_tokens=max(1, int(budget_tokens * target_ratio)), **overrides)
    ...


# --------------------------------------------------------------------------
# Квадратичный рост стоимости прогона
# --------------------------------------------------------------------------


def cumulative_input_tokens(steps: int, *, base_tokens: int, step_tokens: int) -> int:
    # Сколько входных токенов оплачено за прогон из `steps` шагов, если на каждом шаге модели отправляют ВСЮ историю:
    # на шаге k запрос весит base_tokens + (k - 1) * step_tokens. Нужна точная целочисленная арифметика без цикла
    # по шагам: n * base + step * n * (n - 1) / 2.
    # TODO: steps < 0, base_tokens < 0 или step_tokens < 0 -> ValueError; steps == 0 -> 0
    ...


def cumulative_input_tokens_compacted(
    steps: int,
    *,
    base_tokens: int,
    step_tokens: int,
    keep_last_steps: int,
    stub_tokens: int,
) -> int:
    # То же, но компакция включена с первого шага: последние keep_last_steps обменов в запросе дословные
    # (step_tokens каждый), все более старые заменены заглушкой stub_tokens.
    # Запрос на шаге k: base + step_tokens * min(k - 1, keep) + stub_tokens * max(0, k - 1 - keep).
    # TODO: те же проверки аргументов, что в cumulative_input_tokens, плюс keep_last_steps < 0 и stub_tokens < 0 -> ValueError
    # TODO: просуммировать по k = 1..steps (цикл допустим)
    ...
