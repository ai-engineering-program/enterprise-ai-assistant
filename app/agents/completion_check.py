from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from typing import Callable, Sequence

from app.agents.loop import (
    ROLE_ASSISTANT,
    ROLE_SYSTEM,
    AgentModel,
    Message,
    ModelTurn,
    StepEvent,
)
from app.agents.trajectory import DEFAULT_PREVIEW_CHARS, KIND_TOOL_CALL, TrajectoryStep

__all__ = [
    "ACTION_ACCEPT",
    "ACTION_RETURN",
    "ACTION_PARTIAL",
    "ACTIONS",
    "REASON_OK",
    "REASON_UNSUPPORTED_CLAIMS",
    "REASON_CRITERIA_UNMET",
    "REASON_BAD_FORMAT",
    "REASON_RETURN_LIMIT",
    "REASON_DECLARED_INCOMPLETE",
    "EVIDENCE_OK",
    "EVIDENCE_NO_CALL",
    "EVIDENCE_ONLY_FAILED",
    "EVIDENCE_SUBJECT_MISMATCH",
    "EVIDENCE_UNVERIFIABLE",
    "CLAIM_STRUCTURED",
    "CLAIM_PATTERN",
    "STATUS_DONE",
    "STATUS_PARTIAL",
    "STATUS_FAILED",
    "STATUSES",
    "DEFAULT_MAX_RETURNS",
    "DEFAULT_REMIND_AFTER_STEPS",
    "HINT_HEADER",
    "HINT_FOOTER",
    "HINT_BAD_FORMAT",
    "PARTIAL_HEADER",
    "PARTIAL_FOOTER",
    "GOAL_HEADER",
    "ClaimsFormatError",
    "Claim",
    "ClaimRule",
    "Criterion",
    "FinalAnswer",
    "ClaimCheck",
    "CriterionResult",
    "CompletionPolicy",
    "CompletionVerdict",
    "EvidenceLog",
    "REFUND_RULES",
    "REFUND_CRITERIA",
    "render_criteria",
    "parse_final_answer",
    "extract_claims_by_patterns",
    "collect_claims",
    "verify_claims",
    "evaluate_criteria",
    "build_hint",
    "build_partial_answer",
    "check_completion",
    "VerifyingModel",
    "is_goal_reminder",
    "render_goal_reminder",
    "GoalReminderModel",
]

# Что сделать с финальным ответом агента.
ACTION_ACCEPT = "accept"              # отдать ответ как есть
ACTION_RETURN = "return_to_agent"     # вернуть агенту с подсказкой: пусть исправит или честно признает неудачу
ACTION_PARTIAL = "partial_answer"     # лимит возвратов исчерпан: отдать честный частичный ответ, собранный кодом
ACTIONS = (ACTION_ACCEPT, ACTION_RETURN, ACTION_PARTIAL)

# Почему принято именно такое решение.
REASON_OK = "ok"                                          # все заявления подтверждены, критерии выполнены
REASON_UNSUPPORTED_CLAIMS = "unsupported_claims"          # есть заявления без успешного вызова
REASON_CRITERIA_UNMET = "criteria_unmet"                  # обязательный критерий готовности не выполнен
REASON_BAD_FORMAT = "bad_claims_format"                   # структурированный ответ нарушает контракт
REASON_RETURN_LIMIT = "return_limit_reached"              # возвраты исчерпаны (для ACTION_PARTIAL)
REASON_DECLARED_INCOMPLETE = "declared_incomplete"        # агент сам честно сказал «не выполнено» (status != done)

# Итог проверки одного заявления.
EVIDENCE_OK = "supported"
EVIDENCE_NO_CALL = "no_call"                      # инструмент вообще не вызывали
EVIDENCE_ONLY_FAILED = "only_failed"              # вызывали, но все вызовы закончились ошибкой
EVIDENCE_SUBJECT_MISMATCH = "subject_mismatch"    # вызывали, но для другого заказа/объекта
EVIDENCE_UNVERIFIABLE = "unverifiable"            # для такого действия нет правила проверки

# Откуда взято заявление.
CLAIM_STRUCTURED = "structured"       # из поля claims структурированного ответа (основной путь)
CLAIM_PATTERN = "pattern"             # эвристика по шаблонам текста (запасной путь)
CLAIM_SOURCES = (CLAIM_STRUCTURED, CLAIM_PATTERN)

# Что агент сообщает о результате в структурированном ответе.
STATUS_DONE = "done"
STATUS_PARTIAL = "partial"
STATUS_FAILED = "failed"
STATUSES = (STATUS_DONE, STATUS_PARTIAL, STATUS_FAILED)

DEFAULT_MAX_RETURNS = 2               # сколько раз можно вернуть ответ агенту за прогон
DEFAULT_REMIND_AFTER_STEPS = 5        # с какого по счёту вызова инструмента напоминать цель

HINT_HEADER = "Ответ не принят: он не подтверждён вызовами инструментов."
HINT_FOOTER = "Исправь причину и повтори действие либо ответь, что действие не выполнено (status: partial)."
HINT_BAD_FORMAT = "Ответ не принят: нарушен формат claims."
PARTIAL_HEADER = "Выполнено частично."
PARTIAL_FOOTER = "Остальное передано специалисту."
GOAL_HEADER = "Напоминание о цели прогона:"

# Отрицание перед заявлением: «мы не оформили возврат» не считается заявлением об успехе.
NEGATION_RE = re.compile(r"(?<!\w)(?:не|нельзя|невозможно)(?!\w)", re.IGNORECASE)
NEGATION_WINDOW = 15


class ClaimsFormatError(ValueError):
    """Структурированный ответ есть, но поле claims или status не соответствует контракту."""


# --------------------------------------------------------------------------
# Типы (готово, не менять)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Claim:
    """Заявление ответа о выполненном действии: «возврат оформлен» -> action="refund_created"."""

    action: str
    subject: str = ""                 # к чему относится: номер заказа, если он важен для проверки
    source: str = CLAIM_STRUCTURED

    def __post_init__(self) -> None:
        if not self.action.strip():
            raise ValueError("Claim.action не может быть пустым")
        if self.source not in CLAIM_SOURCES:
            raise ValueError(f"Claim.source: {self.source!r} не из {CLAIM_SOURCES}")


@dataclass(frozen=True)
class ClaimRule:
    """Как проверить заявление: какой инструмент должен был успешно отработать."""

    action: str
    tool_name: str
    label: str                        # как это называть человеку: «возврат оформлен»
    patterns: tuple[str, ...] = ()    # регулярные выражения (без учёта регистра) для запасного пути
    subject_arg: str = ""             # аргумент вызова, который должен совпасть с Claim.subject
    subject_pattern: str = ""         # регулярное выражение с одной группой: достать subject из текста


@dataclass(frozen=True)
class Criterion:
    """Критерий готовности, заданный ДО прогона: инструмент, который должен успешно отработать."""

    name: str
    description: str                  # как это показать модели и клиенту: «Возврат оформлен в биллинге»
    tool_name: str
    required: bool = True


@dataclass(frozen=True)
class FinalAnswer:
    text: str                         # текст, который уйдёт клиенту
    claims: tuple[Claim, ...] = ()
    structured: bool = False          # ответ соответствовал контракту с claims
    status: str = STATUS_DONE


@dataclass(frozen=True)
class ClaimCheck:
    claim: Claim
    supported: bool
    reason: str                       # EVIDENCE_*
    steps: tuple[int, ...] = ()       # номера шагов траектории: успешных при supported, иначе тех, что найдены


@dataclass(frozen=True)
class CriterionResult:
    criterion: Criterion
    met: bool
    steps: tuple[int, ...] = ()       # шаги, на которых критерий подтверждён


@dataclass(frozen=True)
class CompletionPolicy:
    max_returns: int = DEFAULT_MAX_RETURNS
    scan_prose: bool = True           # в структурированном ответе дополнительно искать заявления в прозе

    def __post_init__(self) -> None:
        if self.max_returns < 0:
            raise ValueError("max_returns не может быть отрицательным")


@dataclass(frozen=True)
class CompletionVerdict:
    action: str                                       # ACTION_*
    reason: str                                       # REASON_*
    claim_checks: tuple[ClaimCheck, ...] = ()
    criteria: tuple[CriterionResult, ...] = ()
    hint: str = ""                                    # для ACTION_RETURN: что сказать агенту
    answer: str = ""                                  # для ACCEPT — текст агента, для PARTIAL — текст, собранный кодом
    structured: bool = False
    returns_used: int = 0                             # сколько возвратов было ДО этого решения

    @property
    def unsupported(self) -> tuple[ClaimCheck, ...]:
        return tuple(c for c in self.claim_checks if not c.supported)


# --------------------------------------------------------------------------
# Доказательства: успешные вызовы в траектории (готово)
# --------------------------------------------------------------------------


class EvidenceLog:
    """Копит вызовы инструментов прямо во время прогона. Подключается к run_agent через on_step.
    Если у вас уже есть TrajectoryRecorder (урок 1.2), после прогона берите trajectory.entries."""

    def __init__(self, *, preview_chars: int = DEFAULT_PREVIEW_CHARS) -> None:
        self._preview = preview_chars
        self._steps: list[TrajectoryStep] = []

    def on_step(self, event: StepEvent) -> None:
        turn, observation = event.turn, event.observation
        if turn is None or turn.tool_call is None or observation is None:
            return  # финальный ответ, падение модели и неизвестный инструмент — не доказательства
        content = observation.content
        self._steps.append(
            TrajectoryStep(
                step=event.step,
                kind=KIND_TOOL_CALL,
                tool_name=turn.tool_call.name,
                arguments=dict(turn.tool_call.arguments),
                observation=content[: self._preview],
                truncated=len(content) > self._preview,
                is_error=observation.is_error,
            )
        )

    @property
    def steps(self) -> tuple[TrajectoryStep, ...]:
        return tuple(self._steps)


# Пример для домена поддержки: что значит «возврат оформлен» и «тикет создан».
REFUND_RULES: tuple[ClaimRule, ...] = (
    ClaimRule(
        action="refund_created",
        tool_name="issue_refund",
        label="возврат оформлен",
        patterns=(
            r"возврат\s+(?:уже\s+)?оформлен",
            r"оформил\w*\s+возврат",
            r"деньги\s+(?:будут\s+)?возвращены",
        ),
        subject_arg="order_id",
        subject_pattern=r"(ORD-\d+)",
    ),
    ClaimRule(
        action="ticket_created",
        tool_name="create_ticket",
        label="тикет создан",
        patterns=(r"тикет\s+(?:[A-Z]+-\d+\s+)?создан", r"создал\w*\s+тикет"),
    ),
    ClaimRule(
        action="customer_notified",
        tool_name="send_email",
        label="клиент уведомлён",
        patterns=(r"клиент\w*\s+уведомлен\w*", r"отправил\w*\s+(?:клиенту\s+)?письмо"),
    ),
)

REFUND_CRITERIA: tuple[Criterion, ...] = (
    Criterion("refund_issued", "Возврат оформлен в биллинге", "issue_refund"),
    Criterion("ticket_created", "Тикет по обращению создан", "create_ticket"),
)


def render_criteria(criteria: Sequence[Criterion]) -> str:
    # Готово: блок для system prompt. Критерии известны ДО прогона и показываются модели в начале.
    if not criteria:
        return ""
    lines = ["Критерии готовности (задача выполнена, только если подтверждены успешными вызовами инструментов):"]
    for c in criteria:
        mark = "обязательно" if c.required else "желательно"
        lines.append(f"- {c.description} [{mark}; инструмент {c.tool_name}]")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Задание урока 6.3: извлечение заявлений
# --------------------------------------------------------------------------


def parse_final_answer(text: str) -> FinalAnswer:
    # Основной путь: агент отвечает JSON {"answer": "...", "claims": [{"action": "...", "subject": "..."}], "status": "done"}.
    # TODO: json.loads(text.strip()); не JSON, не объект, нет строкового "answer" или нет ключа "claims"
    #       -> FinalAnswer(text=text, structured=False) — заявлений нет, это не ошибка формата, а запасной путь
    # TODO: "claims" не список, элемент не объект или без непустого строкового "action" ->
    #       ClaimsFormatError(описание проблемы); "subject" необязателен (строка, по умолчанию ""), значения strip()
    # TODO: "status" необязателен (по умолчанию STATUS_DONE); значение не из STATUSES -> ClaimsFormatError
    # TODO: успех -> FinalAnswer(text=<значение "answer">, claims=tuple(Claim(..., source=CLAIM_STRUCTURED)),
    #       structured=True, status=...)
    ...


def extract_claims_by_patterns(text: str, rules: Sequence[ClaimRule]) -> tuple[Claim, ...]:
    # Запасной путь: эвристика по шаблонам. Ловит только формулировки, которые вы заранее описали.
    # TODO: для каждого правила по порядку: первый подходящий шаблон из rule.patterns (re.search, IGNORECASE);
    #       одно правило даёт не больше одного заявления
    # TODO: совпадение, перед которым в окне из NEGATION_WINDOW символов стоит отрицание (NEGATION_RE), пропустить
    #       («мы не оформили возврат» — не заявление). Окно: text[max(0, start - NEGATION_WINDOW):start]
    # TODO: subject: если у правила есть subject_pattern и он найден в тексте (re.search) — group(1), иначе ""
    # TODO: Claim(rule.action, subject, CLAIM_PATTERN); порядок результата — порядок правил
    ...


def collect_claims(
    answer: FinalAnswer,
    rules: Sequence[ClaimRule],
    *,
    scan_prose: bool = True,
) -> tuple[Claim, ...]:
    # TODO: answer.structured -> заявления из answer.claims; если scan_prose — добавить заявления из
    #       extract_claims_by_patterns(answer.text, rules) только для action, которых нет среди структурированных
    #       (модель могла забыть вписать заявление в claims, но написать его в тексте)
    # TODO: не structured -> только extract_claims_by_patterns(answer.text, rules)
    # TODO: убрать дубликаты по (action, subject), сохранив порядок
    ...


# --------------------------------------------------------------------------
# Задание урока 6.3: сверка с траекторией и критерии
# --------------------------------------------------------------------------


def verify_claims(
    claims: Sequence[Claim],
    evidence: Sequence[TrajectoryStep],
    rules: Sequence[ClaimRule],
) -> tuple[ClaimCheck, ...]:
    # Детерминированная сверка: заявление подтверждено, только если есть УСПЕШНЫЙ (not is_error) вызов нужного инструмента.
    # TODO: по одной проверке на заявление, порядок сохранить; учитывать только шаги kind == KIND_TOOL_CALL
    # TODO: правило ищется по claim.action (первое подходящее); правила нет -> ClaimCheck(claim, False, EVIDENCE_UNVERIFIABLE)
    # TODO: calls = шаги с tool_name == rule.tool_name. Пусто -> EVIDENCE_NO_CALL
    # TODO: subject учитывается, только если и claim.subject, и rule.subject_arg непустые: вызов подходит, когда
    #       str(step.arguments.get(rule.subject_arg, "")).strip() == claim.subject. Иначе подходит любой вызов
    # TODO: calls есть, но ни один не подходит по subject -> EVIDENCE_SUBJECT_MISMATCH (steps — номера всех calls)
    # TODO: среди подходящих есть успешные -> supported=True, EVIDENCE_OK, steps — номера ТОЛЬКО успешных
    # TODO: подходящие есть, но все с is_error -> EVIDENCE_ONLY_FAILED, steps — номера подходящих
    ...


def evaluate_criteria(
    criteria: Sequence[Criterion],
    evidence: Sequence[TrajectoryStep],
) -> tuple[CriterionResult, ...]:
    # TODO: по одному результату на критерий, порядок сохранить
    # TODO: met=True, если есть хотя бы один шаг kind == KIND_TOOL_CALL с tool_name == criterion.tool_name и not is_error;
    #       steps — номера таких шагов. Упавший вызов критерий не закрывает
    ...


# --------------------------------------------------------------------------
# Задание урока 6.3: подсказка, частичный ответ, решение
# --------------------------------------------------------------------------


def build_hint(
    claim_checks: Sequence[ClaimCheck],
    criteria_results: Sequence[CriterionResult],
    rules: Sequence[ClaimRule],
) -> str:
    # Текст для агента: что именно не подтверждено и что делать. Строки через "\n".
    # TODO: первая строка HINT_HEADER
    # TODO: для каждой непроверенной проверки (supported=False): строка "- «{label}»: {причина}", label — rule.label
    #       (нет правила — claim.action); причина по check.reason:
    #       NO_CALL -> "вызова {tool} не было"; ONLY_FAILED -> "вызов {tool} завершился ошибкой (шаги: {номера через запятую})";
    #       SUBJECT_MISMATCH -> "{tool} вызывали для другого значения {subject_arg} (шаги: ...)"; UNVERIFIABLE -> "нет правила проверки"
    # TODO: для каждого невыполненного обязательного критерия: "- не выполнено: {description} (нужен успешный вызов {tool_name})"
    # TODO: последняя строка HINT_FOOTER
    ...


def build_partial_answer(
    rules: Sequence[ClaimRule],
    criteria_results: Sequence[CriterionResult],
    claim_checks: Sequence[ClaimCheck],
) -> str:
    # Честный ответ, собранный КОДОМ из подтверждённых фактов. Текст модели в него не попадает.
    # Формат (строки через "\n", без завершающего перевода строки; пустые секции пропускаются):
    #   PARTIAL_HEADER
    #   "Выполнено:" и по строке "- {description}" на каждый выполненный критерий
    #   "Не выполнено:" и по строке "- {description}" на каждый невыполненный критерий (и обязательный, и желательный)
    #   PARTIAL_FOOTER
    # TODO: к «Не выполнено» добавить по строке "- {rule.label}" для каждого неподтверждённого заявления, у которого есть
    #       правило, а его rule.tool_name не совпадает с tool_name уже перечисленного невыполненного критерия
    #       (одно и то же не писать дважды)
    ...


def check_completion(
    answer_text: str,
    evidence: Sequence[TrajectoryStep],
    criteria: Sequence[Criterion],
    rules: Sequence[ClaimRule],
    *,
    returns_used: int = 0,
    policy: CompletionPolicy | None = None,
) -> CompletionVerdict:
    # Не бросает исключений на любом тексте ответа. policy=None -> CompletionPolicy().
    # TODO: parse_final_answer; ClaimsFormatError -> решение как «нужен возврат» с REASON_BAD_FORMAT и hint, который
    #       начинается с HINT_BAD_FORMAT и содержит текст ошибки (claims неизвестны; claim_checks пустые);
    #       критерии при этом всё равно вычислить
    # TODO: claims = collect_claims(..., scan_prose=policy.scan_prose); claim_checks = verify_claims; criteria_results = evaluate_criteria
    # TODO: неподтверждённые = проверки с supported=False; невыполненные обязательные = результаты с criterion.required и not met
    # TODO: нет ни тех, ни других -> ACTION_ACCEPT, REASON_OK, answer = answer.text
    # TODO: нет неподтверждённых заявлений, но есть невыполненные обязательные критерии и answer.status != STATUS_DONE
    #       (агент сам честно сообщил, что не закончил) -> ACTION_ACCEPT, REASON_DECLARED_INCOMPLETE, answer = answer.text
    # TODO: иначе проблема есть. returns_used < policy.max_returns -> ACTION_RETURN с hint = build_hint(...) и причиной
    #       REASON_UNSUPPORTED_CLAIMS (если были неподтверждённые заявления) или REASON_CRITERIA_UNMET
    # TODO: returns_used >= max_returns -> ACTION_PARTIAL, REASON_RETURN_LIMIT, answer = build_partial_answer(...)
    # TODO: во всех вердиктах заполнить claim_checks, criteria, structured, returns_used
    ...


# --------------------------------------------------------------------------
# Задание урока 6.3: верификатор как обёртка над AgentModel
# --------------------------------------------------------------------------


class VerifyingModel:
    """Обёртка над AgentModel: каждый финальный ответ проходит check_completion до того, как цикл его увидит."""

    def __init__(
        self,
        inner: AgentModel,
        evidence_fn: Callable[[], Sequence[TrajectoryStep]],
        criteria: Sequence[Criterion],
        rules: Sequence[ClaimRule],
        *,
        policy: CompletionPolicy | None = None,
        on_verdict: Callable[[CompletionVerdict], None] | None = None,
    ) -> None:
        self._inner = inner
        self._evidence_fn = evidence_fn
        self._criteria = tuple(criteria)
        self._rules = tuple(rules)
        self._policy = policy or CompletionPolicy()
        self._on_verdict = on_verdict
        self._returns = 0                         # возвратов за весь прогон
        self._pending: tuple[Message, ...] = ()   # последняя подсказка: показывается модели на следующих шагах
        self.verdicts: list[CompletionVerdict] = []

    def decide(self, messages: Sequence[Message]) -> ModelTurn:
        # TODO: view = tuple(messages) + self._pending; суммировать input/output токены ВСЕХ вызовов inner в этом decide
        # TODO: цикл: turn = self._inner.decide(view). Это вызов инструмента (final_answer is None) -> вернуть turn
        #       с просуммированными токенами (dataclasses.replace)
        # TODO: финальный ответ -> verdict = check_completion(turn.final_answer, self._evidence_fn(), criteria, rules,
        #       returns_used=self._returns, policy=...); добавить verdict в self.verdicts и вызвать on_verdict (если задан)
        # TODO: ACCEPT или PARTIAL -> self._pending = (); вернуть ModelTurn(final_answer=verdict.answer, токены суммой)
        # TODO: RETURN -> self._returns += 1; в view добавить Message(ROLE_ASSISTANT, отвергнутый ответ) и
        #       Message(ROLE_SYSTEM, verdict.hint); self._pending = (Message(ROLE_SYSTEM, verdict.hint),); повторить цикл
        #       (вызовов inner за прогон не больше max_returns + число шагов цикла)
        ...


# --------------------------------------------------------------------------
# Задание урока 6.3: напоминание цели в длинных прогонах
# --------------------------------------------------------------------------


def is_goal_reminder(message: Message) -> bool:
    # Готово: сообщение — блок напоминания цели.
    return message.role == ROLE_SYSTEM and message.content.startswith(GOAL_HEADER)


def render_goal_reminder(
    goal: str,
    criteria_results: Sequence[CriterionResult],
    steps_done: int,
) -> str:
    # TODO: строки через "\n", без завершающего перевода строки:
    #   GOAL_HEADER
    #   "Цель: {goal}"
    #   "Шагов выполнено: {steps_done}."
    #   если критерии есть: "Критерии готовности:" и по строке "- [x] {description}" (met) или "- [ ] {description}"
    ...


class GoalReminderModel:
    """Обёртка над AgentModel: в длинном прогоне повторно показывает цель и прогресс по критериям.
    Блок попадает только во вход модели, в историю цикла — нет."""

    def __init__(
        self,
        inner: AgentModel,
        goal: str,
        criteria: Sequence[Criterion],
        evidence_fn: Callable[[], Sequence[TrajectoryStep]],
        *,
        after_steps: int = DEFAULT_REMIND_AFTER_STEPS,
    ) -> None:
        if after_steps < 1:
            raise ValueError("after_steps должен быть >= 1")
        self._inner = inner
        self._goal = goal
        self._criteria = tuple(criteria)
        self._evidence_fn = evidence_fn
        self._after_steps = after_steps

    def decide(self, messages: Sequence[Message]) -> ModelTurn:
        # TODO: steps_done = число сообщений ROLE_ASSISTANT с tool_call (уже выполненные вызовы инструментов)
        # TODO: steps_done < after_steps -> inner.decide(tuple(messages)) без изменений
        # TODO: иначе view = сообщения без прежних напоминаний (is_goal_reminder) + в КОНЕЦ
        #       Message(ROLE_SYSTEM, render_goal_reminder(goal, evaluate_criteria(criteria, evidence_fn()), steps_done));
        #       evidence_fn читается на каждом шаге; входную последовательность не менять
        # TODO: вернуть self._inner.decide(view)
        ...
