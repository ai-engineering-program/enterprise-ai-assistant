from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Callable, Iterable, Mapping, Protocol, Sequence

from pydantic import BaseModel, ValidationError

from app.agents.loop import ROLE_TOOL, ROLE_USER, Message, Observation, StepEvent, ToolCall
from app.agents.tool_executor import GuardVerdict
from app.agents.tool_registry import ToolSpec
from app.structured.semantic import (
    AMOUNT_NEGATIVE,
    AMOUNT_TOO_LARGE,
    RULE_CRASHED,
    SemanticConfig,
    make_error,
)
from app.structured.validation import FieldError

__all__ = [
    "CHECK_EXISTS",
    "CHECK_SCHEMA",
    "CHECK_GROUNDING",
    "CHECK_RULES",
    "CHECKS",
    "ISSUE_UNKNOWN_TOOL",
    "ISSUE_BAD_ARGUMENT",
    "ISSUE_UNGROUNDED",
    "ISSUE_RULE",
    "ISSUE_RULE_CRASHED",
    "ORIGIN_USER",
    "ORIGIN_OBSERVATION",
    "KIND_ID",
    "KIND_AMOUNT",
    "DEFAULT_SUGGESTION_CUTOFF",
    "MAX_SUGGESTIONS",
    "MAX_LISTED_TOOLS",
    "MAX_VALUE_CHARS",
    "FEEDBACK_FOOTER",
    "FEEDBACK_FOOTER_FATAL",
    "Evidence",
    "CriticalArg",
    "GroundingPolicy",
    "DEFAULT_POLICY",
    "CallIssue",
    "CallCheck",
    "RuleContext",
    "ToolRule",
    "SpecCatalog",
    "EvidenceLedger",
    "ToolCallValidator",
    "suggest_names",
    "clip_value",
    "normalize_id",
    "parse_amount",
    "extract_amounts",
    "value_in_text",
    "looks_like_error",
    "ledger_from_messages",
    "run_rules",
    "amount_limit",
    "format_feedback",
]

# Уровни проверки вызова. Порядок важен: следующий уровень имеет смысл, только если прошёл предыдущий.
CHECK_EXISTS = "exists"        # инструмент есть в наборе
CHECK_SCHEMA = "schema"        # аргументы соответствуют схеме (урок 2.1)
CHECK_GROUNDING = "grounding"  # критичные значения имеют происхождение в диалоге
CHECK_RULES = "rules"          # бизнес-правила
CHECKS = (CHECK_EXISTS, CHECK_SCHEMA, CHECK_GROUNDING, CHECK_RULES)

# Виды замечаний (CallIssue.kind)
ISSUE_UNKNOWN_TOOL = "unknown_tool"
ISSUE_BAD_ARGUMENT = "bad_argument"
ISSUE_UNGROUNDED = "ungrounded_argument"
ISSUE_RULE = "rule_violation"
ISSUE_RULE_CRASHED = "rule_crashed"  # сбой самого правила: модель его не исправит -> фатальный отказ

# Происхождение значения
ORIGIN_USER = "user"
ORIGIN_OBSERVATION = "observation"

# Как сравнивать значение с текстом
KIND_ID = "id"          # идентификатор: целый токен, регистр и тип тире не важны
KIND_AMOUNT = "amount"  # сумма: сравнение как число, формат записи не важен

DEFAULT_SUGGESTION_CUTOFF = 0.6  # порог похожести для difflib.get_close_matches
MAX_SUGGESTIONS = 3              # сколько вариантов «возможно, вы имели в виду» показывать
MAX_LISTED_TOOLS = 10            # сколько доступных инструментов перечислять в подсказке
MAX_VALUE_CHARS = 40             # сколько символов значения аргумента показывать в тексте для модели

FEEDBACK_FOOTER = (
    "Исправьте вызов. Не придумывайте значения аргументов: берите их из сообщений пользователя "
    "и результатов инструментов."
)
FEEDBACK_FOOTER_FATAL = (
    "Не повторяйте этот вызов: проверка не может быть выполнена. Сообщите пользователю, что действие недоступно."
)


# --------------------------------------------------------------------------
# Типы (готово, не менять)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Evidence:
    """Фрагмент диалога, который может служить источником значения аргумента."""

    origin: str  # ORIGIN_USER / ORIGIN_OBSERVATION
    step: int    # номер шага цикла (для сообщений пользователя — 0 или индекс сообщения)
    text: str


@dataclass(frozen=True)
class CriticalArg:
    """Аргумент, значение которого обязано иметь происхождение в траектории."""

    name: str
    kind: str = KIND_ID
    lookup_tools: tuple[str, ...] = ()  # инструменты, которыми значение можно получить законно (для подсказки)


@dataclass(frozen=True)
class GroundingPolicy:
    """Какие аргументы каких инструментов считаются критичными. Ключ — имя инструмента, как его видит модель."""

    critical: Mapping[str, tuple[CriticalArg, ...]] = field(default_factory=dict)

    def for_tool(self, tool: str) -> tuple[CriticalArg, ...]:
        return tuple(self.critical.get(tool, ()))


DEFAULT_POLICY = GroundingPolicy(
    {
        "get_order": (CriticalArg("order_id", KIND_ID, ("find_orders",)),),
        "update_order": (CriticalArg("order_id", KIND_ID, ("find_orders",)),),
        "refund_create": (
            CriticalArg("order_id", KIND_ID, ("find_orders",)),
            CriticalArg("amount", KIND_AMOUNT),
        ),
        "get_customer": (CriticalArg("customer_id", KIND_ID, ("find_customers",)),),
        "ticket_close": (CriticalArg("ticket_id", KIND_ID, ("search_tickets",)),),
    }
)


@dataclass(frozen=True)
class CallIssue:
    """Одно замечание к вызову."""

    check: str          # CHECK_*
    kind: str           # ISSUE_*
    path: str           # "$" для вызова целиком, "$.order_id" для аргумента
    message: str        # что не так
    hint: str = ""      # как исправить


@dataclass(frozen=True)
class CallCheck:
    """Результат проверки вызова."""

    tool: str
    issues: tuple[CallIssue, ...] = ()
    checked: tuple[str, ...] = ()  # какие уровни были запущены (включая тот, что не прошёл)

    @property
    def ok(self) -> bool:
        return not self.issues

    @property
    def failed_check(self) -> str:
        """Уровень первого замечания; пустая строка, если замечаний нет."""
        return self.issues[0].check if self.issues else ""

    @property
    def fatal(self) -> bool:
        """Сбой самой проверки: изменить вызов бесполезно."""
        return any(i.kind == ISSUE_RULE_CRASHED for i in self.issues)

    @property
    def paths(self) -> tuple[str, ...]:
        return tuple(i.path for i in self.issues)


class SpecCatalog(Protocol):
    """Что нужно валидатору от каталога инструментов. AgentToolRegistry (урок 2.1) этому Protocol удовлетворяет."""

    def names(self) -> tuple[str, ...]: ...

    def spec(self, name: str) -> ToolSpec: ...


@dataclass(frozen=True)
class RuleContext:
    tool: str
    ledger: EvidenceLedger
    config: SemanticConfig = field(default_factory=SemanticConfig)


# Бизнес-правило: то же соглашение, что у SemanticCheck из курса 6 — (проверяемый объект, контекст) -> ошибки.
ToolRule = Callable[[BaseModel, RuleContext], list[FieldError]]


def clip_value(value: object, limit: int = MAX_VALUE_CHARS) -> str:
    """Значение аргумента для текста модели: без переводов строк, не длиннее limit символов."""
    text = " ".join(str(value).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


# Сообщения-ошибки исполнителя (tool_executor.format_error) — это НЕ факты: их текст повторяет выдуманное значение.
_ERROR_TEXT = re.compile(r"^(Ошибка вызова \S+ \[|Инструмент \S+ не удалось выполнить \[)")


def looks_like_error(text: str) -> bool:
    return bool(_ERROR_TEXT.match(text.lstrip()))


# --------------------------------------------------------------------------
# Задание урока 6.2, часть 1: подсказки и сравнение значений
# --------------------------------------------------------------------------


def suggest_names(
    name: str,
    candidates: Iterable[str],
    *,
    limit: int = MAX_SUGGESTIONS,
    cutoff: float = DEFAULT_SUGGESTION_CUTOFF,
) -> list[str]:
    # TODO: похожие имена для «возможно, вы имели в виду».
    #   - name в точности совпадает с одним из candidates -> [] (подсказывать нечего);
    #   - сравнение без учёта регистра: difflib.get_close_matches(name.lower(), <lower-имена>, n=limit, cutoff=cutoff);
    #   - вернуть ОРИГИНАЛЬНЫЕ имена кандидатов (с их регистром) в порядке убывания похожести;
    #   - limit < 1 -> [].
    raise NotImplementedError


def normalize_id(value: object) -> str:
    # TODO: канонический вид идентификатора для сравнения: str(value); неразрывные пробелы (\xa0) -> пробел;
    #   типографские тире (‐ ‑ ‒ – — −) -> "-"; обрезать края; casefold(). Пустое/None -> "".
    raise NotImplementedError


def parse_amount(value: object) -> Decimal | None:
    # TODO: число из значения аргумента или None, если это не сумма.
    #   - bool -> None (bool — подкласс int, но «True рублей» суммой не является);
    #   - int, Decimal -> Decimal(...); float -> Decimal(str(value)); nan/inf -> None;
    #   - str: убрать все пробельные символы (включая \xa0), "," -> "."; допустим один необязательный знак и
    #     цифры с необязательной дробной частью (fullmatch r"[-+]?\d+(\.\d+)?"); иначе None;
    #   - любой другой тип -> None.
    raise NotImplementedError


def extract_amounts(text: str) -> set[Decimal]:
    # TODO: все числа из текста как Decimal. Регулярное выражение (флаг re.UNICODE, \xa0 допустим как разделитель разрядов):
    #     (?<![\w.,-])(\d{1,3}(?:[  ]\d{3})+(?:[.,]\d{1,2})?|\d+(?:[.,]\d+)?)
    #   Первая альтернатива — число с разделителем разрядов ("1 200,50"), вторая — обычное ("1200", "12.5").
    #   Из найденной строки уберите пробелы и \xa0, "," замените на "." и преобразуйте в Decimal.
    #   Условие (?<![\w.,-]) защищает от чисел внутри идентификаторов: в "ORD-1042" число 1042 суммой не считается.
    raise NotImplementedError


def value_in_text(value: object, text: str, kind: str = KIND_ID) -> bool:
    # TODO: встречается ли значение в тексте как отдельное значение.
    #   KIND_ID: needle = normalize_id(value); пустой -> False. Текст приведите так же, как needle
    #     (неразрывные пробелы, типографские тире, casefold). Совпадение — только как ЦЕЛЫЙ токен:
    #     re.search(r"(?<![\w-])" + re.escape(needle) + r"(?![\w-])", текст). Поэтому "ORD-10" не найдётся
    #     в "ORD-1042", а "1042" — в "ORD-1042" и в номере телефона.
    #   KIND_AMOUNT: parse_amount(value) не None и входит в extract_amounts(text).
    #   Неизвестный kind -> ValueError.
    raise NotImplementedError


# --------------------------------------------------------------------------
# Задание урока 6.2, часть 2: реестр происхождения значений
# --------------------------------------------------------------------------


class EvidenceLedger:
    """Что модель законно «знает»: ввод пользователя и успешные результаты инструментов."""

    def __init__(self) -> None:
        # TODO: пустой список Evidence
        ...

    def add_user_text(self, text: str, *, step: int = 0) -> bool:
        # TODO: пустой/пробельный текст не записывать (False); иначе Evidence(ORIGIN_USER, step, text) и True
        raise NotImplementedError

    def add_observation(self, observation: Observation, *, step: int = 0) -> bool:
        # TODO: observation.is_error -> НЕ записывать (False): текст ошибки повторяет выдуманное значение модели,
        #   и оно «подтвердило» бы само себя. Пустой content тоже не записывать. Иначе Evidence(ORIGIN_OBSERVATION, step, content), True.
        raise NotImplementedError

    @property
    def items(self) -> tuple[Evidence, ...]:
        # TODO: записи в порядке добавления
        raise NotImplementedError

    def __len__(self) -> int:
        # TODO: число записей
        raise NotImplementedError

    def find(self, value: object, kind: str = KIND_ID) -> Evidence | None:
        # TODO: первая запись (в порядке добавления), в тексте которой value_in_text(value, text, kind); иначе None
        raise NotImplementedError


def ledger_from_messages(
    messages: Sequence[Message],
    *,
    is_error: Callable[[str], bool] = looks_like_error,
) -> EvidenceLedger:
    # TODO: восстановить реестр по истории сообщений (например, после возобновления из checkpoint).
    #   ROLE_USER -> add_user_text(content, step=индекс сообщения);
    #   ROLE_TOOL -> add_observation(Observation(msg.tool_name, msg.content, is_error=is_error(msg.content)), step=индекс);
    #   остальные роли (system, assistant) пропускать: assistant-сообщения — это собственные слова модели, а не факты.
    raise NotImplementedError


# --------------------------------------------------------------------------
# Задание урока 6.2, часть 3: бизнес-правила (по образцу SemanticValidator из курса 6)
# --------------------------------------------------------------------------


def run_rules(
    rules: Sequence[ToolRule], subject: BaseModel, ctx: RuleContext
) -> tuple[FieldError, ...]:
    # TODO: прогнать ВСЕ правила (не останавливаясь на первой ошибке) и вернуть ошибки в порядке правил.
    #   Правило, бросившее исключение, не роняет цепочку: добавьте make_error("$", RULE_CRASHED, <сообщение>)
    #   с именем правила (getattr(rule, "__name__", repr(rule))) и текстом исключения, продолжайте со следующим.
    raise NotImplementedError


def amount_limit(field_name: str, max_amount: float | Decimal | None = None) -> ToolRule:
    # TODO: фабрика правила для поля с суммой. Правило(subject, ctx):
    #   value = getattr(subject, field_name, None); None или parse_amount(value) is None -> [] (это дело схемы);
    #   сумма <= 0 -> [make_error("$.<field_name>", AMOUNT_NEGATIVE, "...", value)];
    #   сумма > лимита -> [make_error("$.<field_name>", AMOUNT_TOO_LARGE, "...", value)];
    #   лимит: max_amount, а если он None — ctx.config.max_amount. В остальных случаях [].
    #   Верните функцию и задайте ей __name__ = f"amount_limit_{field_name}" (по нему правило видно в сбоях).
    raise NotImplementedError


def format_feedback(check: CallCheck) -> str:
    # TODO: текст отказа для модели (он станет содержимым Observation(is_error=True)). Формат:
    #   строка 1: f"Вызов {check.tool} не выполнен: проверка «{check.failed_check}» не пройдена."
    #   затем по строке на замечание: f"- {issue.path}: {issue.message}" и, если есть подсказка, " " + issue.hint
    #   последняя строка: FEEDBACK_FOOTER_FATAL, если check.fatal, иначе FEEDBACK_FOOTER.
    #   Строки соединяются через "\n". Для check.ok — пустая строка.
    raise NotImplementedError


# --------------------------------------------------------------------------
# Задание урока 6.2, часть 4: валидатор вызовов
# --------------------------------------------------------------------------


class ToolCallValidator:
    """Проверяет вызов в четыре уровня и подключается к ToolExecutor как guard."""

    def __init__(
        self,
        catalog: SpecCatalog,
        *,
        policy: GroundingPolicy | None = None,
        rules: Mapping[str, Sequence[ToolRule]] | None = None,
        config: SemanticConfig | None = None,
        ledger: EvidenceLedger | None = None,
    ) -> None:
        # TODO: сохранить параметры; policy=None -> DEFAULT_POLICY; rules=None -> {} (ключ — имя инструмента);
        #   config=None -> SemanticConfig(); ledger=None -> новый EvidenceLedger()
        ...

    @property
    def ledger(self) -> EvidenceLedger:
        # TODO: реестр происхождения
        raise NotImplementedError

    def start(self, task: str) -> None:
        # TODO: записать ввод пользователя в реестр: add_user_text(task)
        raise NotImplementedError

    def on_step(self, event: StepEvent) -> None:
        # TODO: хук для run_agent(on_step=...): если у события есть observation — add_observation(..., step=event.step).
        #   Ошибочные observation реестр сам отбросит.
        raise NotImplementedError

    def check_exists(self, call: ToolCall) -> tuple[CallIssue, ...]:
        # TODO: call.name в catalog.names() -> ().
        #   Иначе одно замечание CallIssue(CHECK_EXISTS, ISSUE_UNKNOWN_TOOL, "$", f"Инструмента {name} нет в наборе.", hint),
        #   где hint = (если есть похожие suggest_names(name, names)) "Возможно, вы имели в виду: a, b." + пробел +
        #   "Доступные инструменты: x, y, z." (первые MAX_LISTED_TOOLS имён по порядку каталога; если их больше — добавьте в конец списка «, …», получится "Доступные инструменты: a, b, ….").
        #   Если похожих нет — только вторая часть.
        raise NotImplementedError

    def check_schema(
        self, call: ToolCall, spec: ToolSpec
    ) -> tuple[tuple[CallIssue, ...], BaseModel | None]:
        # TODO: spec.args_model.model_validate(dict(call.arguments)).
        #   Успех -> ((), модель). ValidationError -> по замечанию на каждую ошибку exc.errors():
        #   CallIssue(CHECK_SCHEMA, ISSUE_BAD_ARGUMENT, path="$." + ".".join(str(p) for p in err["loc"]) (для пустого loc — "$"),
        #   message=err["msg"], hint). Подсказка только для err["type"] == "extra_forbidden": имя лишнего аргумента — loc[-1];
        #   если есть похожие среди args_model.model_fields — "Возможно, вы имели в виду: x.", иначе
        #   "Допустимые аргументы: a, b, c." (поля в порядке объявления). Для остальных ошибок hint пустой. Модель при ошибке — None.
        raise NotImplementedError

    def check_grounding(self, call: ToolCall, arguments: Mapping[str, Any]) -> tuple[CallIssue, ...]:
        # TODO: для каждого CriticalArg из policy.for_tool(call.name), в порядке политики:
        #   аргумента нет в arguments или значение None -> пропустить (обязательность проверяет схема);
        #   значение — список/кортеж -> проверить каждый элемент по отдельности, путь f"$.{name}[{i}]";
        #   иначе путь f"$.{name}". Для каждого значения: ledger.find(value, arg.kind) — нашлось -> всё в порядке;
        #   не нашлось -> CallIssue(CHECK_GROUNDING, ISSUE_UNGROUNDED, path,
        #     f"Значение {name}={clip_value(value)} не встречается ни в сообщениях пользователя, ни в результатах предыдущих вызовов.",
        #     hint). hint для KIND_ID: если у аргумента есть lookup_tools — "Не придумывайте идентификаторы: найдите значение через a, b
        #     или уточните его у пользователя.", иначе "Не придумывайте идентификаторы: уточните значение у пользователя.";
        #   для KIND_AMOUNT: "Сумму называет пользователь или возвращает инструмент: уточните её у пользователя."
        #   В подсказку НЕ попадает ничего из реестра (чужие номера и данные из других результатов) — только имена инструментов.
        raise NotImplementedError

    def check_rules(self, call: ToolCall, model: BaseModel) -> tuple[CallIssue, ...]:
        # TODO: errors = run_rules(self._rules.get(call.name, ()), model, RuleContext(call.name, ledger, config)).
        #   Ошибка с error_type == RULE_CRASHED -> CallIssue(CHECK_RULES, ISSUE_RULE_CRASHED, "$",
        #   "Проверка вызова завершилась внутренней ошибкой."): текст исключения и имя правила модели НЕ показываются.
        #   Остальные -> CallIssue(CHECK_RULES, ISSUE_RULE, error.path, error.message).
        raise NotImplementedError

    def check_with_spec(self, call: ToolCall, spec: ToolSpec) -> CallCheck:
        # TODO: уровни схема -> происхождение -> правила для известного инструмента. Останавливаться на ПЕРВОМ
        #   уровне с замечаниями: модель получает одну группу проблем за раз. Правила запускаются для модели,
        #   которую вернул check_schema; происхождение проверяется по модели: model.model_dump() (значения после приведения типов).
        #   checked — кортеж запущенных уровней в порядке CHECKS (включая не прошедший).
        raise NotImplementedError

    def validate(self, call: ToolCall) -> CallCheck:
        # TODO: полная проверка. check_exists: есть замечания -> CallCheck(call.name, issues, (CHECK_EXISTS,)).
        #   Иначе spec = catalog.spec(call.name) и результат check_with_spec с уровнем CHECK_EXISTS в начале checked.
        raise NotImplementedError

    def reject(self, call: ToolCall) -> Observation | None:
        # TODO: validate(call); нет замечаний -> None; иначе Observation(call.name, format_feedback(check), is_error=True).
        raise NotImplementedError

    def guard(self, call: ToolCall, spec: ToolSpec) -> GuardVerdict:
        # TODO: CallGuard для ToolExecutor(guards=[validator.guard]). Исполнитель уже проверил существование и схему,
        #   поэтому здесь check_with_spec. Нет замечаний -> GuardVerdict.allow();
        #   иначе GuardVerdict.deny(format_feedback(check), fatal=check.fatal).
        raise NotImplementedError
