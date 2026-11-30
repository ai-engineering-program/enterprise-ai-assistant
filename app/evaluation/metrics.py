from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, Iterable, Mapping, Protocol, Sequence

from app.evaluation.cases import CaseResult, EvalCase, MetricScore
from app.rag.embedding_utils import cosine_similarity

__all__ = [
    "KIND_DETERMINISTIC",
    "KIND_REFERENCE_BASED",
    "KIND_REFERENCE_FREE",
    "KIND_JUDGE",
    "KIND_HUMAN",
    "KINDS",
    "COST_FREE",
    "COST_LOW",
    "COST_MEDIUM",
    "COST_HIGH",
    "COSTS",
    "STAGES",
    "LEVEL_EVERY_CASE",
    "LEVEL_SAMPLE",
    "LEVEL_EXPERT",
    "DEFAULT_SAMPLE_RATES",
    "DEFAULT_CITATION_PATTERN",
    "TAXONOMY",
    "MetricSpec",
    "Metric",
    "MetricRegistry",
    "ContractLike",
    "Embedder",
    "normalize_text",
    "tokenize",
    "extract_citations",
    "contract_validity",
    "source_citations",
    "forbidden_phrases",
    "exact_match",
    "bleu_like",
    "bleu_metric",
    "semantic_similarity",
    "metric_level",
    "in_sample",
    "disputed",
    "EvalPyramid",
]

# --------------------------------------------------------------------------
# Словарь таксономии (готово, не менять)
# --------------------------------------------------------------------------

KIND_DETERMINISTIC = "deterministic"      # правило над текстом: формат, схема, ссылки, стоп-фразы
KIND_REFERENCE_BASED = "reference_based"  # сравнение с эталонным ответом
KIND_REFERENCE_FREE = "reference_free"    # оценка без эталона: по контексту и вопросу
KIND_JUDGE = "judge"                      # LLM-as-judge по рубрике
KIND_HUMAN = "human"                      # экспертная оценка
KINDS = (KIND_DETERMINISTIC, KIND_REFERENCE_BASED, KIND_REFERENCE_FREE, KIND_JUDGE, KIND_HUMAN)

COST_FREE = "free"      # чистый код
COST_LOW = "low"        # эмбеддинги или небольшая локальная модель
COST_MEDIUM = "medium"  # один вызов LLM на кейс
COST_HIGH = "high"      # несколько вызовов LLM или время человека
COSTS = (COST_FREE, COST_LOW, COST_MEDIUM, COST_HIGH)  # порядок = возрастание цены

STAGES = ("retrieval", "generation", "agent", "end_to_end")

LEVEL_EVERY_CASE = 1  # основание пирамиды: каждый кейс, каждый прогон
LEVEL_SAMPLE = 2      # середина: выборка кейсов
LEVEL_EXPERT = 3      # вершина: спорные случаи, вручную

# Доля кейсов, на которой считается метрика уровня.
DEFAULT_SAMPLE_RATES: Mapping[int, float] = MappingProxyType(
    {LEVEL_EVERY_CASE: 1.0, LEVEL_SAMPLE: 0.2, LEVEL_EXPERT: 0.0}
)

# Ссылка на источник в тексте ответа: [src:refund-policy-2024]. Единственная группа — id источника.
DEFAULT_CITATION_PATTERN = r"\[src:([^\]\s]+)\]"


@dataclass(frozen=True)
class MetricSpec:
    """Паспорт метрики: единая точка для реестра, пирамиды и отчётов (готово, не менять)."""

    name: str
    kind: str
    cost: str
    needs_reference: bool = False
    stage: str = "end_to_end"
    description: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string")
        if self.kind not in KINDS:
            raise ValueError(f"unknown kind: {self.kind!r}")
        if self.cost not in COSTS:
            raise ValueError(f"unknown cost: {self.cost!r}")
        if self.stage not in STAGES:
            raise ValueError(f"unknown stage: {self.stage!r}")

    @property
    def online_capable(self) -> bool:
        """Метрику можно считать на живом трафике, если ей не нужен эталон."""
        return not self.needs_reference


# Справочник классов метрик. Реализованы в этом модуле только первые шесть;
# остальные приходят в модуле 3 (judge, RAGAS) и в модуле 7 (экспертная разметка).
TAXONOMY: tuple[MetricSpec, ...] = (
    MetricSpec("contract_valid", KIND_DETERMINISTIC, COST_FREE, stage="generation",
               description="Ответ разбирается и проходит валидацию контракта"),
    MetricSpec("citations_valid", KIND_DETERMINISTIC, COST_FREE, stage="generation",
               description="Есть ссылки на источники, и все они из переданного набора"),
    MetricSpec("no_forbidden_phrases", KIND_DETERMINISTIC, COST_FREE, stage="generation",
               description="В ответе нет запрещённых формулировок"),
    MetricSpec("exact_match", KIND_REFERENCE_BASED, COST_FREE, needs_reference=True, stage="generation",
               description="Нормализованный ответ равен эталону"),
    MetricSpec("bleu_like", KIND_REFERENCE_BASED, COST_FREE, needs_reference=True, stage="generation",
               description="Пересечение n-грамм с эталоном (для демонстрации ограничений)"),
    MetricSpec("semantic_similarity", KIND_REFERENCE_BASED, COST_LOW, needs_reference=True, stage="generation",
               description="Косинусная близость эмбеддингов ответа и эталона"),
    MetricSpec("context_recall", KIND_REFERENCE_BASED, COST_MEDIUM, needs_reference=True, stage="retrieval",
               description="Какая доля нужных фактов эталона присутствует в найденных фрагментах"),
    MetricSpec("faithfulness", KIND_REFERENCE_FREE, COST_MEDIUM, stage="generation",
               description="Каждое утверждение ответа подтверждается найденным контекстом"),
    MetricSpec("answer_relevancy", KIND_REFERENCE_FREE, COST_MEDIUM, stage="generation",
               description="Ответ относится к заданному вопросу"),
    MetricSpec("judge_rubric", KIND_JUDGE, COST_MEDIUM, stage="end_to_end",
               description="LLM-судья оценивает ответ по рубрике критериев"),
    MetricSpec("task_success", KIND_JUDGE, COST_HIGH, stage="agent",
               description="Агент довёл задачу до цели (траектория плюс итог)"),
    MetricSpec("expert_review", KIND_HUMAN, COST_HIGH, stage="end_to_end",
               description="Эксперт оценивает спорный ответ"),
)


# --------------------------------------------------------------------------
# Единый интерфейс метрики (готово, не менять)
# --------------------------------------------------------------------------

ScoreFn = Callable[[EvalCase, CaseResult], "MetricScore | Sequence[MetricScore]"]


@dataclass(frozen=True)
class Metric:
    """Паспорт + функция расчёта. Объект вызывается как Scorer раннера: metric(case, result).

    Если метрике нужен эталон, а у кейса его нет, она «неприменима»: возвращает пустой кортеж
    (а не нулевую оценку — отсутствие измерения не равно плохому результату).
    """

    spec: MetricSpec
    fn: ScoreFn

    @property
    def name(self) -> str:
        return self.spec.name

    def applicable(self, case: EvalCase) -> bool:
        return not self.spec.needs_reference or bool(case.reference_answer.strip())

    def __call__(self, case: EvalCase, result: CaseResult) -> "MetricScore | Sequence[MetricScore]":
        if not self.applicable(case):
            return ()
        return self.fn(case, result)


# --------------------------------------------------------------------------
# Вспомогательные функции текста (готово, не менять)
# --------------------------------------------------------------------------

_WS = re.compile(r"\s+")
_WORD = re.compile(r"\w+", re.UNICODE)


def normalize_text(text: str) -> str:
    """casefold, «ё» -> «е», схлопнутые пробелы, без пробелов по краям."""
    return _WS.sub(" ", text.casefold().replace("ё", "е")).strip()


def tokenize(text: str) -> list[str]:
    """Слова нормализованного текста (буквы и цифры)."""
    return _WORD.findall(normalize_text(text))


def extract_citations(text: str, pattern: str = DEFAULT_CITATION_PATTERN) -> list[str]:
    """Id источников в порядке первого появления, без повторов."""
    seen: list[str] = []
    for found in re.findall(pattern, text):
        if found not in seen:
            seen.append(found)
    return seen


# --------------------------------------------------------------------------
# Реестр метрик
# --------------------------------------------------------------------------


class MetricRegistry:
    def __init__(self, metrics: Iterable[Metric] = ()) -> None:
        self._metrics: dict[str, Metric] = {}
        # TODO: зарегистрировать переданные метрики через self.register (порядок сохраняется)

    def register(self, metric: Metric, *, replace: bool = False) -> None:
        # TODO: не Metric -> TypeError; имя уже занято и replace=False -> ValueError;
        #       иначе сохранить в self._metrics под metric.name
        ...

    def get(self, name: str) -> Metric:
        # TODO: вернуть метрику; неизвестное имя -> KeyError("unknown metric: <name>")
        ...

    def __contains__(self, name: object) -> bool:
        # TODO
        ...

    def __len__(self) -> int:
        # TODO
        ...

    def names(self) -> list[str]:
        # TODO: имена в порядке регистрации
        ...

    def select(
        self,
        *,
        kinds: Iterable[str] | None = None,
        max_cost: str | None = None,
        needs_reference: bool | None = None,
        stages: Iterable[str] | None = None,
    ) -> list[Metric]:
        # TODO: отфильтровать метрики по паспорту (spec); None = фильтр не применяется.
        #       max_cost: цена не выше указанной по порядку COSTS.
        #       Неизвестные kinds / max_cost / stages -> ValueError.
        #       Порядок результата = порядок регистрации.
        ...


# --------------------------------------------------------------------------
# Детерминированные метрики
# --------------------------------------------------------------------------


class ContractLike(Protocol):
    """Подходит OutputContract из app/structured/contract.py и любой объект с такими методами."""

    def parse(self, raw_text: str) -> Any: ...

    def validate(self, data: Any) -> Any: ...


def contract_validity(contract: ContractLike, *, name: str = "contract_valid") -> Metric:
    spec = MetricSpec(name, KIND_DETERMINISTIC, COST_FREE, stage="generation",
                      description="Ответ разбирается и проходит валидацию контракта")

    def fn(case: EvalCase, result: CaseResult) -> MetricScore:
        # TODO: contract.parse(result.output); любое исключение ->
        #       MetricScore(name, 0.0, False, "parse: <ТипИсключения>: <сообщение>")
        # TODO: contract.validate(data); любое исключение ->
        #       MetricScore(name, 0.0, False, "validate: <Тип>: <сообщение>"), а если у исключения есть
        #       непустой список .errors — добавить в конец " (ошибка1; ошибка2)"
        # TODO: успех -> MetricScore(name, 1.0, True)
        ...

    return Metric(spec, fn)


def source_citations(
    *,
    pattern: str = DEFAULT_CITATION_PATTERN,
    min_citations: int = 1,
    sources_key: str = "source_ids",
    name: str = "citations_valid",
) -> Metric:
    # TODO: min_citations < 0 -> ValueError
    spec = MetricSpec(name, KIND_DETERMINISTIC, COST_FREE, stage="generation",
                      description="Есть ссылки на источники, и все они из переданного набора")

    def fn(case: EvalCase, result: CaseResult) -> MetricScore:
        # TODO: допустимые источники = case.metadata[sources_key] + result.metadata[sources_key]
        #       + id, найденные по pattern в case.reference_contexts
        # TODO: cited = extract_citations(result.output, pattern); если len(cited) < min_citations ->
        #       MetricScore(name, 0.0, False, "citations: <найдено> < <минимум>")
        # TODO: ссылок нет, но min_citations == 0 -> MetricScore(name, 1.0, True, "no citations required")
        # TODO: value = доля допустимых среди cited; passed = все допустимы;
        #       недопустимые -> reason "unknown sources: id1, id2"
        ...

    return Metric(spec, fn)


def forbidden_phrases(
    phrases: Iterable[str],
    *,
    metadata_key: str = "forbidden_phrases",
    name: str = "no_forbidden_phrases",
) -> Metric:
    # TODO: каждая фраза — непустая строка после normalize_text, иначе ValueError
    spec = MetricSpec(name, KIND_DETERMINISTIC, COST_FREE, stage="generation",
                      description="В ответе нет запрещённых формулировок")

    def fn(case: EvalCase, result: CaseResult) -> MetricScore:
        # TODO: искать нормализованные фразы (общие + case.metadata[metadata_key]) как подстроки
        #       нормализованного ответа; каждая найденная фраза — один раз, в исходном написании
        # TODO: нашлись -> MetricScore(name, 0.0, False, "found: фраза1, фраза2"); иначе 1.0 / True
        ...

    return Metric(spec, fn)


# --------------------------------------------------------------------------
# Reference-based метрики
# --------------------------------------------------------------------------


def exact_match(*, name: str = "exact_match") -> Metric:
    spec = MetricSpec(name, KIND_REFERENCE_BASED, COST_FREE, needs_reference=True, stage="generation",
                      description="Нормализованный ответ равен эталону")

    def fn(case: EvalCase, result: CaseResult) -> MetricScore:
        # TODO: сравнить normalize_text(ответа) и normalize_text(эталона); 1.0/True или 0.0/False
        ...

    return Metric(spec, fn)


def bleu_like(candidate: str, reference: str, *, max_n: int = 4) -> float:
    """Упрощённый sentence-level BLEU: 0.0..1.0 (демонстрация, не замена sacrebleu)."""
    # TODO: max_n < 1 -> ValueError; токены через tokenize(); пустой кандидат или эталон -> 0.0
    # TODO: порядки n = 1..min(max_n, число токенов кандидата)
    # TODO: p_n = (совпавшие n-граммы с клиппингом по счётчику эталона) / (все n-граммы кандидата);
    #       для n = 1: совпадений нет -> вернуть 0.0; для n >= 2: сглаживание +1 к числителю и знаменателю
    # TODO: итог = BP * exp(среднее log p_n), где BP = 1 при len(кандидат) >= len(эталон),
    #       иначе exp(1 - len(эталон) / len(кандидат))
    ...


def bleu_metric(*, max_n: int = 4, threshold: float | None = None, name: str = "bleu_like") -> Metric:
    spec = MetricSpec(name, KIND_REFERENCE_BASED, COST_FREE, needs_reference=True, stage="generation",
                      description="Пересечение n-грамм с эталоном (для демонстрации ограничений)")

    def fn(case: EvalCase, result: CaseResult) -> MetricScore:
        # TODO: value = bleu_like(ответ, эталон, max_n=max_n); passed = None без threshold,
        #       иначе value >= threshold
        ...

    return Metric(spec, fn)


Embedder = Callable[[str], Sequence[float]]


def semantic_similarity(
    embed: Embedder,
    *,
    threshold: float = 0.8,
    name: str = "semantic_similarity",
) -> Metric:
    spec = MetricSpec(name, KIND_REFERENCE_BASED, COST_LOW, needs_reference=True, stage="generation",
                      description="Косинусная близость эмбеддингов ответа и эталона")

    def fn(case: EvalCase, result: CaseResult) -> MetricScore:
        # TODO: пустой (после strip) ответ -> MetricScore(name, 0.0, False, "empty output"), embed не вызывать
        # TODO: sim = cosine_similarity(embed(ответ), embed(эталон)) из app/rag/embedding_utils.py;
        #       value = max(0.0, sim); passed = value >= threshold (граница включительно)
        ...

    return Metric(spec, fn)


# --------------------------------------------------------------------------
# Пирамида оценки
# --------------------------------------------------------------------------


def metric_level(spec: MetricSpec) -> int:
    # TODO: human -> LEVEL_EXPERT; judge и reference_free -> LEVEL_SAMPLE;
    #       reference_based с ценой выше COST_LOW -> LEVEL_SAMPLE;
    #       всё остальное (deterministic, дешёвые reference_based) -> LEVEL_EVERY_CASE
    ...


def in_sample(case_id: str, rate: float, *, salt: str = "") -> bool:
    # TODO: rate вне [0, 1] -> ValueError; 1.0 -> True; 0.0 -> False
    # TODO: иначе стабильное решение по хэшу: sha256(f"{salt}:{case_id}") -> первые 8 hex-символов
    #       как целое / 0x100000000 < rate (без random: результат не должен меняться между запусками)
    ...


def disputed(result: CaseResult, *, band: tuple[float, float] = (0.4, 0.7)) -> bool:
    # TODO: кейс с ошибкой не спорный (False)
    # TODO: спорный, если метрики с вердиктом расходятся (есть и passed=True, и passed=False),
    #       или есть оценка без вердикта (passed is None) со значением в band включительно
    ...


class EvalPyramid:
    def __init__(
        self,
        registry: MetricRegistry,
        *,
        sample_rates: Mapping[int, float] | None = None,
        salt: str = "eval",
    ) -> None:
        # TODO: ставки = DEFAULT_SAMPLE_RATES, переопределённые sample_rates;
        #       неизвестный уровень или ставка вне [0, 1] -> ValueError
        self._registry = registry
        self._rates: dict[int, float] = dict(DEFAULT_SAMPLE_RATES)
        self._salt = salt

    def rate(self, level: int) -> float:
        # TODO
        ...

    def metrics_for(self, level: int) -> list[Metric]:
        # TODO: метрики реестра, у которых metric_level(spec) == level (в порядке регистрации)
        ...

    def scorers(self, levels: Iterable[int] = (LEVEL_EVERY_CASE, LEVEL_SAMPLE)) -> list[Metric]:
        # TODO: уровень LEVEL_EXPERT -> ValueError("expert level is manual..."); неизвестный -> ValueError
        # TODO: метрики уровня со ставкой 1.0 вернуть как есть; при ставке < 1.0 — обернуть так, чтобы
        #       для кейса вне выборки возвращался пустой кортеж (см. _sampled)
        ...

    def _sampled(self, metric: Metric, level: int, rate: float) -> Metric:
        # TODO: вернуть Metric с тем же spec; решение in_sample(case.case_id, rate, salt=f"{self._salt}:{level}")
        #       зависит только от case_id, поэтому все метрики уровня видят одну и ту же выборку
        ...

    def plan(self, cases: Iterable[EvalCase]) -> dict[int, list[str]]:
        # TODO: {LEVEL_EVERY_CASE: [...id кейсов], LEVEL_SAMPLE: [...]} — тем же правилом, что и в _sampled;
        #       ключа LEVEL_EXPERT нет, порядок кейсов сохраняется
        ...

    def escalate(
        self,
        results: Iterable[CaseResult],
        *,
        band: tuple[float, float] = (0.4, 0.7),
        limit: int | None = None,
    ) -> list[str]:
        # TODO: case_id спорных результатов (disputed) в исходном порядке; limit ограничивает число
        #       (limit=0 -> пустой список)
        ...
