from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Mapping, Sequence

from pydantic import BaseModel

from app.structured.schemas import DocumentExtraction
from app.structured.validation import FieldError

__all__ = [
    "FieldMode",
    "Decision",
    "FieldPolicy",
    "DEFAULT_EXTRACTION_POLICY",
    "NormalizationError",
    "AmbiguousValueError",
    "normalize_amount",
    "normalize_date",
    "normalize_currency",
    "normalize_identifier",
    "field_name_from_path",
    "FieldIssue",
    "Coercion",
    "PolicyResult",
    "apply_policy",
    "VoteDisagreement",
    "VoteResult",
    "canonical_key",
    "vote_on_fields",
    "merge_voted",
]

# Причины проблем с полем (FieldIssue.reason)
REASON_MISSING = "missing"            # ключа нет в ответе
REASON_NULL = "null"                  # null там, где значение обязательно
REASON_WRONG_TYPE = "wrong_type"      # тип не подходит, нормализация не применялась или не помогла
REASON_AMBIGUOUS = "ambiguous"        # нормализатор отказался: значение читается двумя способами
REASON_UNPARSABLE = "unparsable"      # нормализатор отказался: значение не разобрать
REASON_EXTERNAL = "external_error"    # ошибку передали снаружи (например, из семантической проверки)
REASON_UNKNOWN_FIELD = "unknown_field"
REASON_NOT_AN_OBJECT = "not_an_object"
REASON_MODEL_INVALID = "model_invalid"  # после политики модель всё равно не собралась


# --------------------------------------------------------------------------
# Типы политики (готово, не менять)
# --------------------------------------------------------------------------


class FieldMode(str, Enum):
    STRICT = "strict"      # значение должно быть верного типа как есть; нормализации нет
    COERCE = "coerce"      # можно безопасно нормализовать; не вышло - поле деградирует
    OPTIONAL = "optional"  # можно выбросить и подставить fallback; результат остаётся полным
    CRITICAL = "critical"  # должно быть верным; иначе отклоняется весь результат


class Decision(str, Enum):
    ACCEPT = "accept"
    PARTIAL = "partial"
    REJECT = "reject"


@dataclass(frozen=True)
class FieldPolicy:
    mode: FieldMode
    # Нормализатор: используется в режимах COERCE и CRITICAL; в STRICT и OPTIONAL игнорируется
    normalizer: Callable[[Any], Any] | None = None
    # Может ли значение быть null. Для CRITICAL по умолчанию нет: null в критичном поле - отказ
    allow_null: bool = False
    # Что подставить вместо негодного значения (COERCE, STRICT, OPTIONAL)
    fallback: Any = None


class NormalizationError(ValueError):
    """Нормализатор отказался. reason - REASON_AMBIGUOUS или REASON_UNPARSABLE."""

    reason: str = REASON_UNPARSABLE


class AmbiguousValueError(NormalizationError):
    reason = REASON_AMBIGUOUS


@dataclass(frozen=True)
class FieldIssue:
    path: str              # "$.amount_net"
    reason: str            # одна из констант REASON_*
    detail: str = ""       # пояснение для лога или repair-промпта
    raw_repr: str = ""     # усечённое repr исходного значения


@dataclass(frozen=True)
class Coercion:
    path: str
    before: Any
    after: Any
    rule: str              # имя нормализатора: "normalize_amount"


@dataclass(frozen=True)
class PolicyResult:
    decision: Decision
    value: BaseModel | None = None            # модель; для REJECT всегда None
    data: Mapping[str, Any] = field(default_factory=dict)   # итоговые данные после политики
    coercions: tuple[Coercion, ...] = ()      # что и как нормализовали
    degraded: tuple[FieldIssue, ...] = ()     # поля STRICT/COERCE, заменённые на fallback -> PARTIAL
    dropped: tuple[FieldIssue, ...] = ()      # поля OPTIONAL и лишние ключи, выброшенные без последствий
    rejections: tuple[FieldIssue, ...] = ()   # причины REJECT

    @property
    def ok(self) -> bool:
        return self.decision is not Decision.REJECT


# Политика для DocumentExtraction (готово: это конфигурация, а не задание).
# Критичность читается из бизнес-риска, а не из типа поля: ошибка в сумме или ИНН - деньги и штрафы,
# ошибка в названии контрагента исправляется человеком за секунды.
DEFAULT_EXTRACTION_POLICY: dict[str, "FieldPolicy"] = {}  # заполняется ниже, после определения нормализаторов


# --------------------------------------------------------------------------
# Нормализаторы (ваше задание)
# --------------------------------------------------------------------------


def normalize_amount(value: Any) -> float:
    # TODO: безопасно привести сумму к float. Принимать:
    #   - int/float (но не bool, не NaN, не inf) - вернуть float(value);
    #   - строку: убрать пробелы, неразрывные ( ), узкие ( ) и тонкие ( ) пробелы,
    #     валютные знаки и слова ("₽", "$", "€", "руб.", "руб", "р.", "RUB" ...), знак минус "−" заменить на "-".
    #   Разделители:
    #     "1 200,50" -> 1200.5; "1,200.50" -> 1200.5; "1.200,50" -> 1200.5 (последний из двух разных - десятичный);
    #     "1200,50" -> 1200.5; "1200.50" -> 1200.5; "1 200" -> 1200.0; "1.200.000" / "1,200,000" -> 1200000.0
    #       (повторяющийся разделитель с группами по 3 цифры - разделитель тысяч).
    #   ОТКАЗЫВАТЬСЯ (не угадывать):
    #     - AmbiguousValueError: один разделитель и ровно 3 цифры после него ("1.200", "1,200") -
    #       это 1200 или 1,2? решает не код;
    #     - NormalizationError (unparsable): буквы, пустая строка, несколько минусов, группы не по 3
    #       ("1,20,000"), любые другие типы (list, dict, None).
    raise NotImplementedError


def normalize_date(value: Any) -> str:
    # TODO: привести дату к ISO "YYYY-MM-DD". Принимать:
    #   - datetime.date (не datetime) -> isoformat(); "2025-03-15" -> как есть (после проверки по календарю);
    #   - "15.03.2025", "15.03.2025 г.", «15» марта 2025 г., "15 марта 2025" (русские названия месяцев
    #     в родительном падеже, регистр не важен), "5.3.2025";
    #   - "15/03/2025": только если однозначно: одна из частей > 12, либо день == месяц;
    #     иначе AmbiguousValueError.
    #   ОТКАЗЫВАТЬСЯ:
    #     - AmbiguousValueError: год из двух цифр ("01.02.03", "15.03.25") - век и порядок частей неясны;
    #     - NormalizationError: несуществующая дата ("31.02.2025"), "03.15.2025" (месяц 15 - не менять
    #       местами день и месяц!), год вне 1900..2100, любые другие форматы и типы.
    raise NotImplementedError


def normalize_currency(value: Any) -> str:
    # TODO: привести валюту к коду из Currency (RUB, USD, EUR, CNY, other):
    #   "₽", "руб", "руб.", "рублей", "rub", "RUB" -> "RUB"; "$", "usd", "доллар" -> "USD";
    #   "€", "eur", "евро" -> "EUR"; "юань", "cny", "rmb" -> "CNY"; "other" -> "other".
    #   "¥" неоднозначен (юань или иена) -> AmbiguousValueError. Неизвестное -> NormalizationError.
    raise NotImplementedError


def normalize_identifier(value: Any) -> str | None:
    # TODO: номер документа как строка. str -> strip (пустая после strip -> None);
    #   int (не bool) -> str(value); float и всё остальное -> NormalizationError
    #   (12.0 - это "12" или "12.0"? не угадываем). None -> None.
    raise NotImplementedError


def field_name_from_path(path: str) -> str | None:
    # TODO: имя поля верхнего уровня из пути FieldError:
    #   "$.amount_net" -> "amount_net"; "$.items[0].name" -> "items"; "$" -> None; "" -> None.
    raise NotImplementedError


# --------------------------------------------------------------------------
# Политика по полям (ваше задание)
# --------------------------------------------------------------------------


def apply_policy(
    data: Mapping[str, Any],
    policy: Mapping[str, FieldPolicy] | None = None,
    *,
    errors: Sequence[FieldError] = (),
    model: type[BaseModel] = DocumentExtraction,
) -> PolicyResult:
    # TODO: применить политику к уже распарсенному ответу (dict). policy=None -> DEFAULT_EXTRACTION_POLICY.
    #   Вход не менять. Для каждого поля модели (model.model_fields), в порядке полей:
    #     1. значение: отсутствие ключа -> REASON_MISSING, None -> REASON_NULL.
    #        null/отсутствие допустимо, если policy.allow_null (поле остаётся None);
    #        для OPTIONAL null тоже допустим (подставляется fallback, в dropped не пишем);
    #        иначе - поле негодное.
    #     2. если значение есть и режим COERCE или CRITICAL с normalizer: вызвать normalizer;
    #        изменилось -> записать Coercion; NormalizationError -> поле негодное с причиной e.reason.
    #     3. проверка типа без приведения: TypeAdapter(аннотация поля).validate_json(json.dumps(v), strict=True);
    #        сбой (или не сериализуется в JSON) -> негодное, REASON_WRONG_TYPE.
    #     4. «негодное» поле по режиму:
    #        CRITICAL -> в rejections; OPTIONAL -> fallback + dropped; STRICT/COERCE -> fallback + degraded.
    #   Ключи, которых нет в модели, - выбросить и записать в dropped (REASON_UNKNOWN_FIELD, путь "$.<ключ>").
    #   errors (например, из семантической проверки урока 3.2): по field_name_from_path(error.path):
    #     путь не к полю или поле CRITICAL -> rejections (REASON_EXTERNAL); STRICT/COERCE -> fallback + degraded;
    #     OPTIONAL -> fallback + dropped.
    #   Если data - не Mapping: REJECT, одна причина REASON_NOT_AN_OBJECT, путь "$".
    #   Решение: есть rejections -> REJECT (value=None); иначе есть degraded -> PARTIAL; иначе ACCEPT.
    #   Для ACCEPT/PARTIAL собрать модель model.model_validate(итоговые данные); если она не собралась ->
    #   REJECT с причиной REASON_MODEL_INVALID. Для политики поля без записи: FieldPolicy(FieldMode.STRICT).
    raise NotImplementedError


# --------------------------------------------------------------------------
# Голосование по критичным полям (ваше задание)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class VoteDisagreement:
    field: str
    # (значение, число голосов) по убыванию голосов; значение - представитель группы
    candidates: tuple[tuple[Any, int], ...]


@dataclass(frozen=True)
class VoteResult:
    decision: Decision                                   # ACCEPT или REJECT(эскалация); PARTIAL не используется
    values: Mapping[str, Any] = field(default_factory=dict)          # согласованные значения критичных полей
    disagreements: tuple[VoteDisagreement, ...] = ()
    samples_total: int = 0
    samples_valid: int = 0
    reason: str = ""                                     # "", "no_samples", "disagreement"

    @property
    def agreed(self) -> bool:
        return self.decision is Decision.ACCEPT


def canonical_key(value: Any) -> Any:
    # TODO: ключ сравнения значений из разных сэмплов (должен быть hashable):
    #   None -> None; bool -> как есть; int/float -> round(float(v), 2);
    #   str -> пробелы нормализованы (" ".join(v.split())); остальное (list, dict) -> json.dumps(v, sort_keys=True,
    #   ensure_ascii=False). Так 1200 == 1200.0 == 1200.004, а "770 7083893" != "7707083893" (строки сравниваем
    #   точно: ИНН не нормализуем «по смыслу» при голосовании).
    raise NotImplementedError


def vote_on_fields(
    samples: Sequence[Mapping[str, Any] | None],
    critical_fields: Sequence[str],
    *,
    min_agreement: int | None = None,
) -> VoteResult:
    # TODO: проголосовать по критичным полям между N уже распарсенными сэмплами. Модели не вызываются.
    #   - сэмпл None (не распарсился) не голосует, но считается в samples_total;
    #   - порог по умолчанию: min_agreement = samples_total // 2 + 1 (2 из 3, 2 из 2, 1 из 1);
    #   - для каждого поля сгруппировать значения valid-сэмплов по canonical_key (отсутствие ключа = None);
    #     победитель - группа с числом голосов >= порога и строго больше следующей (ничья - расхождение);
    #   - любое поле без победителя -> decision REJECT, reason "disagreement", disagreements со всеми кандидатами;
    #     нет ни одного valid-сэмпла -> REJECT, reason "no_samples";
    #   - все поля согласованы -> ACCEPT, values[поле] = первое значение из победившей группы (как в сэмпле).
    #   Пустой critical_fields при наличии valid-сэмплов -> ACCEPT с пустым values.
    raise NotImplementedError


def merge_voted(
    samples: Sequence[Mapping[str, Any] | None],
    result: VoteResult,
) -> dict[str, Any] | None:
    # TODO: собрать итоговый ответ: взять первый valid-сэмпл, у которого все критичные поля совпадают с
    #   result.values (по canonical_key), и вернуть его копию. Если result не ACCEPT или такого сэмпла нет -> None.
    #   Некритичные поля берутся из этого же сэмпла целиком (не смешиваем поля из разных сэмплов).
    raise NotImplementedError


# Политика по умолчанию для DocumentExtraction (готово)
DEFAULT_EXTRACTION_POLICY.update(
    {
        "rationale": FieldPolicy(FieldMode.OPTIONAL, fallback=""),
        "doc_type": FieldPolicy(FieldMode.CRITICAL),
        "number": FieldPolicy(FieldMode.COERCE, normalizer=normalize_identifier, allow_null=True),
        "doc_date": FieldPolicy(FieldMode.COERCE, normalizer=normalize_date, allow_null=True),
        "counterparty_inn": FieldPolicy(FieldMode.CRITICAL),
        "counterparty_name": FieldPolicy(FieldMode.OPTIONAL),
        "amount_net": FieldPolicy(FieldMode.CRITICAL, normalizer=normalize_amount),
        "vat_amount": FieldPolicy(FieldMode.CRITICAL, normalizer=normalize_amount, allow_null=True),
        "amount_gross": FieldPolicy(FieldMode.CRITICAL, normalizer=normalize_amount),
        "currency": FieldPolicy(FieldMode.COERCE, normalizer=normalize_currency, fallback="other"),
        "status": FieldPolicy(FieldMode.OPTIONAL, fallback="unknown"),
    }
)
