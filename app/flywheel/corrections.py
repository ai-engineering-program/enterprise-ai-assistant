from __future__ import annotations

import dataclasses
import difflib
import hashlib
import json
import logging
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Iterable, Mapping, Protocol, Sequence

from app.evaluation.cases import Criterion, EvalCase, EvalRun
from app.evaluation.datasets import EvalDataset, TextSanitizer
from app.evaluation.hallucination import ClaimChecker, ClaimExtractor, GroundednessReport, check_answer
from app.flywheel.feedback import FeedbackEvent
from app.flywheel.implicit_signals import normalize_text

__all__ = [
    "SOURCE_OPERATOR_EDIT",
    "SOURCE_FEEDBACK",
    "SOURCE_EVAL_FAILURE",
    "SOURCES",
    "KIND_SUBSTANTIVE",
    "KIND_STYLISTIC",
    "KIND_UNCHANGED",
    "ORIGIN_HUMAN",
    "ORIGIN_LLM",
    "ORIGIN_TEMPLATE",
    "STATUS_NEEDS_CORRECTION",
    "STATUS_PENDING",
    "STATUS_VERIFIED",
    "STATUS_UNGROUNDED",
    "STATUS_UNVERIFIABLE",
    "STATUS_INCOMPLETE",
    "STATUS_FAILED",
    "STATUSES",
    "SKIP_UNCHANGED",
    "SKIP_STYLISTIC",
    "SKIP_EMPTY",
    "SKIP_NO_EXCHANGE",
    "SKIP_NOT_NEGATIVE",
    "SKIP_PASSED",
    "SKIP_NO_OUTPUT",
    "TAG_CORRECTION",
    "CRITERION_NOT_KNOWN_BAD",
    "NEGATIONS",
    "Provenance",
    "CorrectionPair",
    "make_pair_id",
    "DraftEdit",
    "Exchange",
    "CollectionReport",
    "EditConfig",
    "DEFAULT_EDIT_CONFIG",
    "EditVerdict",
    "EditClassifier",
    "tokenize",
    "negation_count",
    "extract_numbers",
    "extract_entities",
    "token_change_ratio",
    "classify_edit",
    "pairs_from_edits",
    "pairs_from_feedback",
    "pairs_from_eval_run",
    "dedupe_pairs",
    "CorrectionWriter",
    "CheckFn",
    "build_correction_prompt",
    "CorrectionVerifier",
    "generate_correction",
    "sanitize_pair",
    "to_eval_case",
    "MergeResult",
    "merge_into_dataset",
    "render_prompt",
    "to_preference_record",
    "write_preference_jsonl",
    "read_preference_jsonl",
    "vary_pair",
    "PipelineReport",
    "run_pipeline",
]

logger = logging.getLogger(__name__)

# Откуда пришла пара «плохой ответ -> исправленный».
SOURCE_OPERATOR_EDIT = "operator_edit"      # оператор поправил черновик перед отправкой (урок 8.2)
SOURCE_FEEDBACK = "feedback"                # негативный отзыв с исправлением или комментарием (урок 8.1)
SOURCE_EVAL_FAILURE = "eval_failure"        # проваленный eval-кейс (урок 1.2)
SOURCES = (SOURCE_OPERATOR_EDIT, SOURCE_FEEDBACK, SOURCE_EVAL_FAILURE)   # он же приоритет при дедупликации

# Характер правки.
KIND_SUBSTANTIVE = "substantive"            # изменился смысл: числа, сущности, отрицания, переписанный текст
KIND_STYLISTIC = "stylistic"                # изменилась только форма: приветствие, тон, порядок слов
KIND_UNCHANGED = "unchanged"                # с точностью до регистра, пробелов и знаков препинания текст тот же

# Кто написал исправленный ответ. Нужен всегда: по нему потом отделяют человеческие данные от синтетических.
ORIGIN_HUMAN = "human"
ORIGIN_LLM = "llm"
ORIGIN_TEMPLATE = "template"

# Жизненный цикл пары.
STATUS_NEEDS_CORRECTION = "needs_correction"    # плохой ответ известен, исправления нет: его напишет LLM
STATUS_PENDING = "pending"                      # исправление есть, groundedness не проверена
STATUS_VERIFIED = "verified"                    # проверка пройдена: пару можно экспортировать
STATUS_UNGROUNDED = "ungrounded"                # в исправлении найдены утверждения, которых нет в контексте
STATUS_UNVERIFIABLE = "unverifiable"            # проверить нельзя: нет контекста, ответ-отказ или нет утверждений
STATUS_INCOMPLETE = "incomplete"                # проверяющий недоступен или проверил не всё: повторить позже
STATUS_FAILED = "failed"                        # LLM не смогла написать исправление
STATUSES = (
    STATUS_NEEDS_CORRECTION,
    STATUS_PENDING,
    STATUS_VERIFIED,
    STATUS_UNGROUNDED,
    STATUS_UNVERIFIABLE,
    STATUS_INCOMPLETE,
    STATUS_FAILED,
)

# Причины, по которым запись не стала парой (ключи CollectionReport.skipped).
SKIP_UNCHANGED = "unchanged"
SKIP_STYLISTIC = "stylistic"
SKIP_EMPTY = "empty"
SKIP_NO_EXCHANGE = "no_exchange"
SKIP_NOT_NEGATIVE = "not_negative"
SKIP_PASSED = "passed"
SKIP_NO_OUTPUT = "no_output"

TAG_CORRECTION = "correction"
CRITERION_NOT_KNOWN_BAD = "not_known_bad_answer"

# Слова отрицания. Изменение их числа в тексте — признак содержательной правки: «можно вернуть» и «нельзя вернуть».
NEGATIONS = frozenset({
    "не", "нет", "ни", "без", "нельзя", "невозможно", "отсутствует", "отсутствуют",
    "запрещено", "отказано", "никогда", "нету",
})

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)
_NUMBER_RE = re.compile(r"\d+(?:[   ]\d{3})*(?:[.,]\d+)?")
_CODE_RE = re.compile(r"(?<!\w)[A-ZА-ЯЁ]{1,6}-\d{2,}(?!\w)")


# ----------------------------------------------------------------------------------------------
# Типы (готово)
# ----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Provenance:
    """Кто и чем написал исправление. У каждой пары есть: синтетика без метки происхождения — мусор в данных."""

    origin: str                     # ORIGIN_HUMAN / ORIGIN_LLM / ORIGIN_TEMPLATE
    author: str = ""                # идентификатор оператора, "user" или "eval_reference"
    model: str = ""                 # для ORIGIN_LLM
    prompt_version: str = ""        # для ORIGIN_LLM

    def to_dict(self) -> dict[str, str]:
        return {"origin": self.origin, "author": self.author, "model": self.model,
                "prompt_version": self.prompt_version}


@dataclass(frozen=True)
class CorrectionPair:
    """Пара «плохой ответ -> исправленный» с контекстом, статусом проверки и происхождением. Готово."""

    pair_id: str
    source: str
    question: str
    bad_answer: str
    corrected: str = ""
    contexts: tuple[str, ...] = ()
    trace_id: str = ""
    kind: str = ""
    status: str = STATUS_PENDING
    provenance: Provenance = field(default_factory=lambda: Provenance(ORIGIN_HUMAN))
    groundedness: float | None = None
    reasons: tuple[str, ...] = ()
    slices: Mapping[str, str] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.contexts, str):
            raise TypeError("contexts must be a sequence of strings, not a string")
        object.__setattr__(self, "contexts", tuple(self.contexts))
        object.__setattr__(self, "reasons", tuple(self.reasons))
        object.__setattr__(self, "slices", MappingProxyType(dict(self.slices)))
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "pair_id": self.pair_id,
            "source": self.source,
            "question": self.question,
            "bad_answer": self.bad_answer,
            "corrected": self.corrected,
            "contexts": list(self.contexts),
            "trace_id": self.trace_id,
            "kind": self.kind,
            "status": self.status,
            "provenance": self.provenance.to_dict(),
            "groundedness": self.groundedness,
            "reasons": list(self.reasons),
            "slices": dict(self.slices),
            "metadata": dict(self.metadata),
        }


def make_pair_id(question: str, bad_answer: str) -> str:
    """Стабильный идентификатор пары: один вопрос и один плохой ответ дают один id, откуда бы они ни пришли. Готово."""
    raw = normalize_text(question) + "\x00" + normalize_text(bad_answer)
    return "corr-" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


@dataclass(frozen=True)
class DraftEdit:
    """Правка оператора: что предложил ассистент и что оператор отправил клиенту (источник — урок 8.2). Готово."""

    trace_id: str
    question: str
    draft: str
    final: str
    contexts: tuple[str, ...] = ()
    operator_id: str = ""
    intent: str = ""
    slices: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Exchange:
    """Обмен «вопрос -> ответ ассистента» из журнала трассировок. Нужен, чтобы по trace_id отзыва найти,
    на какой вопрос и какой ответ пожаловались. Готово."""

    trace_id: str
    question: str
    answer: str
    contexts: tuple[str, ...] = ()
    intent: str = ""
    slices: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class CollectionReport:
    """Результат сбора: пары и счётчики пропущенных записей по причинам. Готово."""

    pairs: tuple[CorrectionPair, ...] = ()
    skipped: Mapping[str, int] = field(default_factory=dict)
    seen: int = 0

    def skipped_share(self, reason: str) -> float:
        """Доля записей, пропущенных по причине reason, от всех просмотренных."""
        if self.seen <= 0:
            return 0.0
        return self.skipped.get(reason, 0) / self.seen


@dataclass(frozen=True)
class EditConfig:
    """Пороги классификации правок. Готово."""

    substantive_ratio: float = 0.35     # доля изменённых токенов, начиная с которой текст считается переписанным
    gray_low: float = 0.15              # нижняя граница серой зоны, где можно спросить LLM-классификатор
    entity_terms: frozenset[str] = frozenset()   # названия тарифов, продуктов, документов: их смена — содержательная
    negations: frozenset[str] = NEGATIONS

    def __post_init__(self) -> None:
        if not 0.0 <= self.gray_low <= self.substantive_ratio <= 1.0:
            raise ValueError("нужно 0 <= gray_low <= substantive_ratio <= 1")


DEFAULT_EDIT_CONFIG = EditConfig()


@dataclass(frozen=True)
class EditVerdict:
    """Решение по правке. method — чем принято: "rules" или "llm". Готово."""

    kind: str
    reasons: tuple[str, ...] = ()
    change_ratio: float = 0.0
    method: str = "rules"


class EditClassifier(Protocol):
    """Необязательный LLM-классификатор серой зоны. Возвращает KIND_SUBSTANTIVE или KIND_STYLISTIC."""

    def classify(self, draft: str, final: str) -> str: ...


def tokenize(text: str) -> list[str]:
    """Слова текста в нижнем регистре без знаков препинания. Готово."""
    return _TOKEN_RE.findall(text.casefold())


def negation_count(text: str, negations: frozenset[str] = NEGATIONS) -> int:
    """Сколько слов отрицания в тексте. Готово."""
    return sum(1 for t in tokenize(text) if t in negations)


def _skip(counter: Counter, reason: str) -> None:
    counter[reason] += 1


def _report(pairs: list[CorrectionPair], skipped: Counter, seen: int) -> CollectionReport:
    return CollectionReport(tuple(pairs), dict(sorted(skipped.items())), seen)


# ----------------------------------------------------------------------------------------------
# Задание 1: сбор пар и классификация правок
# ----------------------------------------------------------------------------------------------


def extract_numbers(text: str) -> frozenset[str]:
    """Числа текста в нормализованном виде: «1 500 ₽» и «1500» дают одно значение, «3,5%» -> «3.5»."""
    # TODO: найти все совпадения _NUMBER_RE (число с пробельными разделителями тысяч и десятичной частью)
    # TODO: у каждого убрать пробелы (обычный, неразрывный  , узкий  ) и заменить «,» на «.»
    # TODO: вернуть frozenset строк. Даты «12.05.2025» дадут «12.05» и «2025» — для сравнения этого достаточно
    ...


def extract_entities(text: str, terms: Iterable[str] = ()) -> frozenset[str]:
    """Сущности текста: коды вида «ЗК-4471» и вхождения слов из глоссария terms (тарифы, продукты)."""
    # TODO: все совпадения _CODE_RE, приведённые к верхнему регистру
    # TODO: каждый term из terms, который встречается в тексте как отдельное слово (границы слова, регистр не важен;
    #       для term с пробелом — как целая фраза; re.escape обязателен); в результат — term.casefold()
    # TODO: пустые термины пропускать; вернуть frozenset
    ...


def token_change_ratio(draft: str, final: str) -> float:
    """Доля изменённых токенов: 0.0 — тексты совпали по словам, 1.0 — общего нет."""
    # TODO: токены обоих текстов через tokenize. Оба пусты -> 0.0; ровно один пуст -> 1.0
    # TODO: difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks(): сумма size блоков = сколько
    #       токенов совпало
    # TODO: результат = 1 - совпавшие / max(len(a), len(b)). Знаменатель — длина более длинного текста:
    #       добавление трёх слов к двадцати даёт 1 - 20 / 23 = 3 / 23
    ...


def classify_edit(
    draft: str,
    final: str,
    *,
    config: EditConfig = DEFAULT_EDIT_CONFIG,
    classifier: EditClassifier | None = None,
) -> EditVerdict:
    """Содержательная правка или стилистическая. Сначала детерминированные правила, LLM — только в серой зоне."""
    # TODO 1: tokenize(draft) == tokenize(final) -> EditVerdict(KIND_UNCHANGED, (), 0.0): изменились только
    #         регистр, пробелы и знаки препинания
    # TODO 2: ratio = token_change_ratio. Причины содержательной правки, в этом порядке:
    #         "numbers"   — extract_numbers у текстов различаются;
    #         "entities"  — extract_entities(.., config.entity_terms) различаются;
    #         "negation"  — negation_count(.., config.negations) различается;
    #         "rewrite"   — ratio >= config.substantive_ratio.
    #         Есть хотя бы одна причина -> EditVerdict(KIND_SUBSTANTIVE, причины, ratio, "rules"), LLM не зовём
    # TODO 3: причин нет, classifier задан и config.gray_low <= ratio < config.substantive_ratio -> спросить
    #         classifier.classify(draft, final):
    #           исключение -> KIND_STYLISTIC, причины ("classifier_error",), метод "rules";
    #           ответ не KIND_SUBSTANTIVE/KIND_STYLISTIC -> KIND_STYLISTIC, ("classifier_invalid",), метод "rules";
    #           KIND_SUBSTANTIVE -> KIND_SUBSTANTIVE, ("llm",), метод "llm"; KIND_STYLISTIC -> то же со "stylistic"
    # TODO 4: иначе EditVerdict(KIND_STYLISTIC, (), ratio, "rules")
    ...


def pairs_from_edits(
    edits: Iterable[DraftEdit],
    *,
    config: EditConfig = DEFAULT_EDIT_CONFIG,
    classifier: EditClassifier | None = None,
    include_stylistic: bool = False,
) -> CollectionReport:
    """Правки операторов -> пары. Стилистические правки по умолчанию отбрасываются и считаются."""
    # TODO: для каждой правки seen += 1
    # TODO: нет question, draft или final (после strip) -> пропуск SKIP_EMPTY
    # TODO: verdict = classify_edit(draft, final, config=config, classifier=classifier);
    #       KIND_UNCHANGED -> SKIP_UNCHANGED; KIND_STYLISTIC без include_stylistic -> SKIP_STYLISTIC
    # TODO: иначе CorrectionPair: pair_id = make_pair_id(question, draft), source = SOURCE_OPERATOR_EDIT,
    #       bad_answer = draft, corrected = final, contexts, trace_id, kind = verdict.kind, status = STATUS_PENDING,
    #       provenance = Provenance(ORIGIN_HUMAN, author=operator_id), reasons = verdict.reasons,
    #       slices = edit.slices плюс {"intent": intent}, если intent не пуст,
    #       metadata = {"change_ratio": round(verdict.change_ratio, 3), "classifier": verdict.method}
    # TODO: вернуть _report(pairs, skipped, seen) — счётчики пропусков по ключам SKIP_*
    ...


def pairs_from_feedback(
    events: Iterable[FeedbackEvent],
    exchanges: Mapping[str, Exchange],
) -> CollectionReport:
    """Негативные отзывы -> пары. Исправление пользователя — это заявка, а не истина: статус PENDING."""
    # TODO: seen += 1 на каждое событие
    # TODO: не event.is_negative -> SKIP_NOT_NEGATIVE; нет обмена exchanges.get(event.trace_id) -> SKIP_NO_EXCHANGE;
    #       пустой вопрос или ответ ассистента -> SKIP_EMPTY
    # TODO: corrected = event.correction.strip(). Совпал с ответом ассистента (tokenize равны) -> SKIP_UNCHANGED
    # TODO: пара: source = SOURCE_FEEDBACK, bad_answer = ответ ассистента, kind = KIND_SUBSTANTIVE,
    #       provenance = Provenance(ORIGIN_HUMAN, author="user"), contexts и trace_id из обмена,
    #       slices = обмен.slices + event.slices (у события приоритет) + intent обмена, если он есть,
    #       reasons = event.reasons.
    #       Есть исправление -> status = STATUS_PENDING; нет -> STATUS_NEEDS_CORRECTION (напишет LLM),
    #       при этом комментарий пользователя (если не пуст) кладётся в metadata["hint"]
    # TODO: metadata["event_id"] = event.event_id
    ...


def pairs_from_eval_run(run: EvalRun, cases: Iterable[EvalCase]) -> CollectionReport:
    """Проваленные кейсы прогона -> пары «ответ системы -> эталон кейса»."""
    # TODO: by_id = {case.case_id: case}; для каждого result из run.results: seen += 1
    # TODO: result.passed -> SKIP_PASSED; кейса нет в by_id -> SKIP_NO_EXCHANGE;
    #       result.error или пустой output -> SKIP_NO_OUTPUT: падение системы — не «плохой ответ», учить не на чем
    # TODO: reference = case.reference_answer.strip(). Совпал с output по токенам -> SKIP_UNCHANGED
    # TODO: пара: source = SOURCE_EVAL_FAILURE, question = case.input, bad_answer = result.output,
    #       contexts = case.reference_contexts, trace_id = "", kind = KIND_SUBSTANTIVE,
    #       provenance = Provenance(ORIGIN_HUMAN, author="eval_reference"), slices = case.slices,
    #       metadata = {"case_id": ..., "run_id": run.run_id, "failed_metrics": [имена оценок с passed is False]}.
    #       Эталон есть -> STATUS_PENDING и corrected = reference; нет -> STATUS_NEEDS_CORRECTION
    ...


def dedupe_pairs(pairs: Iterable[CorrectionPair]) -> tuple[CorrectionPair, ...]:
    """Одна пара на pair_id. Один и тот же ответ мог попасть и в правки, и в отзывы, и в проваленные кейсы."""
    # TODO: сгруппировать по pair_id; порядок результата — по первому появлению pair_id
    # TODO: из группы оставить лучшую: сначала та, где есть corrected (непустой после strip), затем та, чей source
    #       раньше в SOURCES; при равенстве — раньше встретившаяся
    # TODO: если в группе были другие источники — metadata["merged_sources"] = отсортированный список их source
    #       (без источника победителя и без повторов). Входные пары не менять: dataclasses.replace
    ...


# ----------------------------------------------------------------------------------------------
# Задание 2: генерация, проверка, обезличивание, экспорт
# ----------------------------------------------------------------------------------------------


class CorrectionWriter(Protocol):
    """LLM, пишущая исправление по готовому промпту. В тестах — fake со скриптованными ответами."""

    def write(self, prompt: str) -> str: ...


# Сигнатура проверки groundedness: как у app.evaluation.hallucination.check_answer (урок 3.4).
CheckFn = Callable[..., GroundednessReport]


def build_correction_prompt(question: str, bad_answer: str, contexts: Sequence[str], hint: str = "") -> str:
    """Промпт для исправления: контекст, вопрос, неверный ответ, замечание."""
    # TODO: строки по порядку, разделённые одним переводом строки:
    #   инструкция: «Перепиши ответ так, чтобы он опирался только на контекст. Если в контексте нет ответа, так и скажи.»
    #   «Контекст:» и по строке на каждый непустой фрагмент: «[1] текст», «[2] текст» (нумерация с 1, считаются только
    #   непустые фрагменты); если фрагментов нет — строка «(пусто)»
    #   «Вопрос: <question>», «Неверный ответ: <bad_answer>»
    #   «Замечание: <hint>» — только если hint непуст после strip
    #   завершающая строка «Исправленный ответ:»
    ...


class CorrectionVerifier:
    """Проверка исправления тем же механизмом, что и релизный gate: ответ против контекста (урок 3.4)."""

    def __init__(
        self,
        checker: ClaimChecker,
        *,
        extractor: ClaimExtractor | None = None,
        check_fn: CheckFn = check_answer,
    ) -> None:
        # TODO: сохранить checker, extractor, check_fn
        ...

    def verify(self, pair: CorrectionPair) -> CorrectionPair:
        """Новая пара со статусом проверки; исходная не меняется."""
        # TODO: пустое corrected (после strip) -> ValueError
        # TODO: нет ни одного непустого фрагмента контекста -> STATUS_UNVERIFIABLE, причина "no_context"
        #       (check_fn не вызывать: проверять не против чего)
        # TODO: report = check_fn(pair.corrected, list(pair.contexts), checker=..., extractor=...).
        #       Исключение -> STATUS_INCOMPLETE, причина "check_error:<ИмяКласса>"
        # TODO: report.hallucinated -> STATUS_UNGROUNDED, groundedness = report.groundedness, причины
        #       "unsupported:<первые 80 символов утверждения>" для первых трёх неподтверждённых утверждений
        # TODO: report.abstained -> STATUS_UNVERIFIABLE, "abstained" (отказ «не нашёл» проверять не против чего)
        # TODO: не report.complete -> STATUS_INCOMPLETE, "unchecked_claims:<число>"
        # TODO: report.n_claims == 0 -> STATUS_UNVERIFIABLE, "no_claims": проверять нечего, это не «всё подтверждено»
        # TODO: иначе STATUS_VERIFIED, groundedness = report.groundedness
        # Порядок проверок — как выше. Прежние reasons пары сохраняются, новые дописываются в конец
        ...


def generate_correction(
    pair: CorrectionPair,
    writer: CorrectionWriter,
    verifier: CorrectionVerifier,
    *,
    max_attempts: int = 2,
    model: str = "",
    prompt_version: str = "c1",
) -> CorrectionPair:
    """Исправление через LLM с обязательной проверкой groundedness и повтором с подсказкой."""
    # TODO: pair.status != STATUS_NEEDS_CORRECTION -> ValueError: человеческое исправление не затираем
    # TODO: max_attempts < 1 -> ValueError
    # TODO: нет непустого контекста -> вернуть пару со статусом STATUS_UNVERIFIABLE и причиной "no_context",
    #       writer не вызывать: без контекста LLM будет выдумывать, а платить за это не нужно
    # TODO: hint = pair.metadata.get("hint", ""). Цикл попыток 1..max_attempts:
    #       prompt = build_correction_prompt(...); text = writer.write(prompt)
    #       исключение writer-а или пустой ответ -> запомнить причину ("writer_error:<Класс>" / "empty_output"),
    #       перейти к следующей попытке
    #       иначе кандидат = пара с corrected = text.strip(), status = STATUS_PENDING, kind = KIND_SUBSTANTIVE,
    #       provenance = Provenance(ORIGIN_LLM, author="llm", model=model, prompt_version=prompt_version),
    #       metadata["attempts"] = номер попытки; результат verifier.verify(кандидат)
    #       STATUS_VERIFIED -> вернуть; STATUS_UNGROUNDED -> hint = «Прошлая попытка содержала неподтверждённые
    #       утверждения: » + их тексты через «; » (из reasons с префиксом "unsupported:") и повторить;
    #       любой другой статус (повтор не поможет) -> вернуть как есть
    # TODO: попытки кончились: если последним был STATUS_UNGROUNDED — вернуть его (с metadata["attempts"]);
    #       если писать так и не удалось — STATUS_FAILED с накопленными причинами и metadata["attempts"] = max_attempts
    ...


def sanitize_pair(pair: CorrectionPair, sanitizer: TextSanitizer, *, mode: str = "mask") -> CorrectionPair:
    """Обезличивание всех текстов пары. Сбой санитайзера не глотаем: лучше потерять пару, чем выпустить ПДн."""
    # TODO: через sanitizer.sanitize(text, mode) -> (text, matches) пропустить question, bad_answer, corrected,
    #       каждый фрагмент contexts и metadata["hint"] (комментарий пользователя — тоже текст клиента).
    #       Пустые строки не отправлять
    # TODO: считать совпадения по типу: getattr(match, "pii_type", "unknown"). Если они были —
    #       metadata["pii_redacted"] = {тип: число}, с прибавкой к уже записанному (сортировка ключей)
    # TODO: pair_id, status и groundedness не менять: id считался по исходным текстам, проверка прошла по ним же.
    #       Исключения санитайзера не перехватывать
    ...


def to_eval_case(pair: CorrectionPair) -> EvalCase:
    """Проверенная пара -> eval-кейс с тегом correction. Тот же кейс сразу попадает в регрессионный набор."""
    # TODO: status != STATUS_VERIFIED или пустой question/corrected -> ValueError
    # TODO: EvalCase(case_id = pair.pair_id, input = question, reference_answer = corrected,
    #       reference_contexts = contexts,
    #       criteria = (Criterion(CRITERION_NOT_KNOWN_BAD, "Ответ не повторяет известную ошибку"),),
    #       tags = (TAG_CORRECTION, "source:<source>") и "kind:<kind>", если kind не пуст,
    #       slices = dict(pair.slices),
    #       metadata = {"source": "correction", "correction_source": pair.source, "origin": provenance.origin,
    #                   "known_bad_answer": bad_answer, "groundedness": groundedness})
    #       плюс "trace_id", если он есть, и "pii_redacted", если он есть в metadata пары
    ...


@dataclass(frozen=True)
class MergeResult:
    """Итог слияния исправлений в набор. Готово."""

    dataset: EvalDataset
    added: tuple[str, ...] = ()
    skipped: Mapping[str, int] = field(default_factory=dict)


def merge_into_dataset(dataset: EvalDataset, pairs: Iterable[CorrectionPair]) -> MergeResult:
    """Слияние проверенных исправлений в EvalDataset без дублей (нужно задание 2.1: EvalDataset.evolve)."""
    # TODO: ключ вопроса = " ".join(tokenize(input)) — регистр, пробелы и знаки препинания не различают вопросы.
    #       Известные ключи — по кейсам набора
    # TODO: по порядку пар: status != STATUS_VERIFIED -> skipped["not_verified"]; pair_id уже есть в наборе ->
    #       skipped["duplicate_case"]; ключ вопроса уже встречался (в наборе или среди добавляемых) ->
    #       skipped["duplicate_input"]; иначе to_eval_case и в список добавляемых
    # TODO: ничего добавлять -> MergeResult с тем же объектом dataset; иначе dataset.evolve(add=...) и список
    #       добавленных case_id. skipped — обычный dict только с ненулевыми ключами
    ...


def render_prompt(question: str, contexts: Sequence[str]) -> str:
    """Промпт для preference-пары: тот, который увидит обучаемая модель."""
    # TODO: есть непустые фрагменты -> «Контекст:\n[1] ...\n[2] ...\n\nВопрос: <question>»;
    #       нет -> «Вопрос: <question>». Нумерация с 1 по непустым фрагментам
    ...


def to_preference_record(pair: CorrectionPair, *, include_context: bool = True) -> dict[str, Any]:
    """Проверенная пара -> запись preference-данных (prompt, chosen, rejected)."""
    # TODO: status != STATUS_VERIFIED -> ValueError; corrected совпал с bad_answer по токенам -> ValueError
    # TODO: {"prompt": render_prompt(question, contexts) (при include_context=False — render_prompt(question, ())),
    #        "chosen": corrected, "rejected": bad_answer,
    #        "metadata": {"pair_id", "source", "kind", "origin", "groundedness"}}
    ...


def write_preference_jsonl(
    pairs: Iterable[CorrectionPair],
    path: str | Path,
    *,
    include_stylistic: bool = False,
    include_context: bool = True,
) -> int:
    """Запись preference-пар в JSONL. Возвращает число записанных строк."""
    # TODO: отобрать пары: status == STATUS_VERIFIED; kind == KIND_STYLISTIC — только при include_stylistic;
    #       пары, у которых corrected совпал с bad_answer, пропустить (to_preference_record бросит ValueError)
    # TODO: порядок строк — по pair_id (воспроизводимость); json.dumps(record, ensure_ascii=False, sort_keys=True)
    # TODO: создать родительские папки; писать во временный файл рядом и os.replace; UTF-8, перевод строки "\n",
    #       файл заканчивается переводом строки. Нет подходящих пар — пустой файл, результат 0
    ...


def read_preference_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Чтение preference-пар. Готово."""
    out: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def vary_pair(pair: CorrectionPair, old: str, new_values: Sequence[str]) -> list[CorrectionPair]:
    """Шаблонные вариации редкой ошибки: во всех текстах пары old заменяется на каждое из new_values. Готово.

    Исправление после замены нужно проверять заново: вариация — синтетика, её статус снова PENDING.
    """
    if not old or not (old in pair.bad_answer or old in pair.corrected):
        return []
    out: list[CorrectionPair] = []
    seen = {pair.pair_id}
    for value in new_values:
        if not value or value == old:
            continue
        question = pair.question.replace(old, value)
        bad = pair.bad_answer.replace(old, value)
        pair_id = make_pair_id(question, bad)
        if pair_id in seen:
            continue
        seen.add(pair_id)
        meta = {k: v for k, v in pair.metadata.items() if k != "pii_redacted"}
        meta.update({"template_of": pair.pair_id, "substitution": f"{old}->{value}"})
        out.append(dataclasses.replace(
            pair,
            pair_id=pair_id,
            question=question,
            bad_answer=bad,
            corrected=pair.corrected.replace(old, value),
            contexts=tuple(c.replace(old, value) for c in pair.contexts),
            status=STATUS_PENDING,
            groundedness=None,
            reasons=(),
            provenance=Provenance(ORIGIN_TEMPLATE, author="template"),
            metadata=meta,
        ))
    return out


@dataclass(frozen=True)
class PipelineReport:
    """Итог конвейера: пары в конечных статусах, счётчики статусов и отброшенное до проверки. Готово."""

    pairs: tuple[CorrectionPair, ...] = ()
    status_counts: Mapping[str, int] = field(default_factory=dict)
    dropped: Mapping[str, int] = field(default_factory=dict)

    @property
    def verified(self) -> tuple[CorrectionPair, ...]:
        return tuple(p for p in self.pairs if p.status == STATUS_VERIFIED)


def run_pipeline(
    pairs: Iterable[CorrectionPair],
    *,
    verifier: CorrectionVerifier,
    sanitizer: TextSanitizer | None = None,
    writer: CorrectionWriter | None = None,
    mode: str = "mask",
    max_attempts: int = 2,
    model: str = "",
) -> PipelineReport:
    """Конвейер: дедупликация -> обезличивание -> генерация или проверка исправления."""
    # TODO: pairs = dedupe_pairs(pairs); сколько пар слилось — dropped["duplicate"] (только если > 0)
    # TODO: каждую пару: если sanitizer задан — sanitize_pair; любое исключение -> пара отбрасывается,
    #       dropped["sanitize_error"] += 1, исключение логируется (logger.warning) БЕЗ текста пары
    # TODO: статус STATUS_NEEDS_CORRECTION и writer задан -> generate_correction(.., max_attempts=, model=);
    #       writer не задан -> пара остаётся как есть; STATUS_PENDING -> verifier.verify; остальные статусы — как есть
    # TODO: PipelineReport(pairs в исходном порядке, status_counts = счётчики статусов с ключами по алфавиту,
    #       dropped = dict(sorted(...)))
    ...
