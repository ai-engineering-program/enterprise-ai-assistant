from __future__ import annotations

import json
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Collection, Mapping, Protocol, Sequence

from app.evaluation.judge_calibration import CHECK_ACCURACY, CHECK_KAPPA, CHECK_SIZE, model_family
from app.flywheel.feedback import FeedbackEvent

__all__ = [
    "ORIGIN_FEEDBACK",
    "ORIGIN_SYNTHETIC",
    "ORIGIN_EXPERT",
    "ORIGINS",
    "LABELER_HUMAN",
    "LABELER_JUDGE",
    "LABELERS",
    "PROBLEM_UNKNOWN_ORIGIN",
    "PROBLEM_NO_SOURCES",
    "PROBLEM_NO_GENERATOR",
    "PROBLEM_UNKNOWN_LABELER",
    "PROBLEM_JUDGE_WITHOUT_MODEL",
    "PROBLEM_BAD_WEEK",
    "RISK_JUDGE_SAME_FAMILY",
    "RISK_JUDGE_IS_GENERATOR",
    "RISK_DERIVED_FROM_SYSTEM",
    "REJECT_DUPLICATE_ID",
    "REJECT_DUPLICATE_QUESTION",
    "REJECT_GOLDEN_LEAK",
    "REJECT_SYNTHETIC_QUOTA",
    "REJECT_JUDGE_QUOTA",
    "PROVENANCE_PREFIX",
    "RISK_PREFIX",
    "SKIP_NOT_NEGATIVE",
    "SKIP_NO_CORRECTION",
    "SKIP_NO_QUESTION",
    "SKIP_DUPLICATE_EVENT",
    "SKIP_LABEL_REJECTED",
    "VERDICT_OK",
    "VERDICT_DIVERGED",
    "VERDICT_INCONCLUSIVE",
    "REASON_INSUFFICIENT_HISTORY",
    "REASON_GOLDEN_TOO_SMALL",
    "REASON_OPPOSITE_TRENDS",
    "REASON_GAP_EXCEEDED",
    "BLOCK_JUDGE_UNTRUSTED",
    "BLOCK_DIVERGED",
    "BLOCK_GOLDEN_INCONCLUSIVE",
    "BLOCK_GOLDEN_REGRESSED",
    "Provenance",
    "FlywheelCase",
    "QuotaPolicy",
    "AdmissionDecision",
    "LabelVerdict",
    "Labeler",
    "IntakeResult",
    "Agreement",
    "AgreementPolicy",
    "WeeklyMetrics",
    "DivergenceConfig",
    "DivergenceReport",
    "GateDecision",
    "normalize_question",
    "wilson_lower",
    "load_control_pairs",
    "load_golden_questions",
    "simulate_self_confirmation",
    "provenance_problems",
    "self_confirmation_risks",
    "candidates_from_feedback",
    "RegressionSet",
    "judge_agreement",
    "judge_trust_blockers",
    "slope",
    "detect_divergence",
    "release_decision",
]

# ----------------------------------------------------------------------------------------
# Константы
# ----------------------------------------------------------------------------------------

ORIGIN_FEEDBACK = "feedback"     # исправление пользователя из фидбека
ORIGIN_SYNTHETIC = "synthetic"   # кейс сгенерирован моделью
ORIGIN_EXPERT = "expert"         # кейс написан экспертом
ORIGINS = (ORIGIN_FEEDBACK, ORIGIN_SYNTHETIC, ORIGIN_EXPERT)

LABELER_HUMAN = "human"
LABELER_JUDGE = "judge"
LABELERS = (LABELER_HUMAN, LABELER_JUDGE)

PROBLEM_UNKNOWN_ORIGIN = "unknown_origin"
PROBLEM_NO_SOURCES = "no_sources"
PROBLEM_NO_GENERATOR = "no_generator"
PROBLEM_UNKNOWN_LABELER = "unknown_labeler"
PROBLEM_JUDGE_WITHOUT_MODEL = "judge_without_model"
PROBLEM_BAD_WEEK = "bad_week"

RISK_JUDGE_SAME_FAMILY = "judge_same_family"
RISK_JUDGE_IS_GENERATOR = "judge_is_generator"
RISK_DERIVED_FROM_SYSTEM = "derived_from_system_output"

PROVENANCE_PREFIX = "provenance:"
RISK_PREFIX = "risk:"
REJECT_DUPLICATE_ID = "duplicate_id"
REJECT_DUPLICATE_QUESTION = "duplicate_question"
REJECT_GOLDEN_LEAK = "golden_leak"
REJECT_SYNTHETIC_QUOTA = "synthetic_quota"
REJECT_JUDGE_QUOTA = "judge_quota"

SKIP_NOT_NEGATIVE = "not_negative"
SKIP_NO_CORRECTION = "no_correction"
SKIP_NO_QUESTION = "no_question"
SKIP_DUPLICATE_EVENT = "duplicate_event"
SKIP_LABEL_REJECTED = "label_rejected"

VERDICT_OK = "ok"
VERDICT_DIVERGED = "diverged"
VERDICT_INCONCLUSIVE = "inconclusive"

REASON_INSUFFICIENT_HISTORY = "insufficient_history"
REASON_GOLDEN_TOO_SMALL = "golden_too_small"
REASON_OPPOSITE_TRENDS = "opposite_trends"
REASON_GAP_EXCEEDED = "gap_exceeded"

BLOCK_JUDGE_UNTRUSTED = "judge_untrusted"
BLOCK_DIVERGED = "metrics_diverged"
BLOCK_GOLDEN_INCONCLUSIVE = "golden_inconclusive"
BLOCK_GOLDEN_REGRESSED = "golden_regressed"

_EPS = 1e-9


# ----------------------------------------------------------------------------------------
# Данные (готово)
# ----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Provenance:
    """Происхождение кейса регрессионного набора: откуда он взялся и кто его разметил."""

    origin: str                    # ORIGIN_*
    source_ids: tuple[str, ...]    # trace_id / event_id / chunk_id, из которых получен кейс
    producer_model: str            # модель, чей ВЫХОД лёг в основу кейса ("" — выход человека или документа)
    generator_model: str           # модель, которая сгенерировала кейс ("" — кейс не синтетический)
    labeler: str                   # LABELER_*
    labeler_model: str             # модель-judge ("" — разметил человек)
    week: int                      # неделя появления кейса


@dataclass(frozen=True)
class FlywheelCase:
    case_id: str
    question: str
    reference: str                 # эталонный ответ
    slice: str
    provenance: Provenance


@dataclass(frozen=True)
class QuotaPolicy:
    max_synthetic_share: float = 0.3   # доля синтетических кейсов в наборе
    max_judge_share: float = 0.5       # доля кейсов, размеченных только judge'ем

    def __post_init__(self) -> None:
        for name in ("max_synthetic_share", "max_judge_share"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {value}")


@dataclass(frozen=True)
class AdmissionDecision:
    case_id: str
    admitted: bool
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class LabelVerdict:
    valid: bool          # исправление пользователя подтверждено
    labeler: str         # LABELER_*
    labeler_model: str   # "" для человека


class Labeler(Protocol):
    def label(self, question: str, correction: str) -> LabelVerdict: ...


@dataclass(frozen=True)
class IntakeResult:
    cases: tuple[FlywheelCase, ...]
    skipped: Mapping[str, int]     # причина -> сколько событий пропущено (только ненулевые)


@dataclass(frozen=True)
class Agreement:
    n: int
    accuracy: float
    kappa: float
    accuracy_lower: float          # нижняя граница Уилсона (95%) для accuracy


@dataclass(frozen=True)
class AgreementPolicy:
    min_n: int = 200
    min_accuracy_lower: float = 0.90
    min_kappa: float = 0.80


@dataclass(frozen=True)
class WeeklyMetrics:
    week: int
    internal: float                # pass rate на регрессионном наборе, размеченном judge'ем
    golden: float                  # pass rate на независимом golden set
    golden_n: int                  # размер golden set
    synthetic_share: float = 0.0   # доля синтетики в регрессионном наборе (для отчёта)


@dataclass(frozen=True)
class DivergenceConfig:
    window: int = 4                # сколько последних недель анализируем
    min_slope: float = 0.004       # наклон (доля в неделю), с которого тренд считается значимым
    max_gap: float = 0.08          # допустимый разрыв internal - golden
    min_golden_n: int = 100        # меньше — golden set слишком мал для выводов


@dataclass(frozen=True)
class DivergenceReport:
    verdict: str                   # VERDICT_*
    reasons: tuple[str, ...]
    internal_slope: float
    golden_slope: float
    gap: float                     # internal - golden на последней неделе окна


@dataclass(frozen=True)
class GateDecision:
    allowed: bool
    blockers: tuple[str, ...]


# ----------------------------------------------------------------------------------------
# Готовые помощники
# ----------------------------------------------------------------------------------------

_SPACES = re.compile(r"\s+")
_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)


def normalize_question(text: str) -> str:
    """Ключ для поиска дублей и утечек: регистр, ё/е, пунктуация и пробелы не важны."""
    lowered = text.casefold().replace("ё", "е")
    return _SPACES.sub(" ", _PUNCT.sub(" ", lowered)).strip()


def wilson_lower(successes: int, n: int, z: float = 1.96) -> float:
    """Нижняя граница интервала Уилсона для доли successes / n."""
    if n <= 0:
        return 0.0
    p = successes / n
    denom = 1.0 + z * z / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (centre - margin) / denom)


def load_control_pairs(path: str | Path) -> list[tuple[str, str]]:
    """Пары (метка авторазметки, метка человека) из контрольной выборки.

    Берутся только строки с human_confirmed = true: у остальных «истина» человеком не проверена.
    """
    pairs: list[tuple[str, str]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("human_confirmed") is True:
                pairs.append((row["top_class"], row["true_class"]))
    return pairs


def load_golden_questions(path: str | Path) -> frozenset[str]:
    """Нормализованные вопросы независимого golden set: через этот ключ ищем утечки."""
    with open(path, encoding="utf-8") as fh:
        records = json.load(fh)
    return frozenset(normalize_question(r["question"]) for r in records)


def simulate_self_confirmation(
    weeks: int = 8,
    *,
    safeguards: bool,
    seed: int = 7,
    golden_n: int = 200,
) -> list[WeeklyMetrics]:
    """Игрушечная детерминированная модель замкнутого цикла (параметры подобраны для урока, не измерены).

    Скрытая «истинная» доля правильных ответов q растёт от человеческих исправлений и падает от
    обучения на собственных ответах. Без защит синтетика берётся из ответов системы и размечается
    judge'ем той же семьи: такие кейсы проходят в 88-99% случаев (доля растёт по мере дообучения на собственных ответах),
    как бы ни была плоха система.
    С защитами синтетика ограничена квотой, а генерация и оценка независимы: кейсы отражают q.
    """
    rng = random.Random(seed)
    q = 0.72
    human, synthetic = 40, 0
    out: list[WeeklyMetrics] = []
    for week in range(1, weeks + 1):
        new_human, new_synthetic = 12, 30
        if safeguards:
            cap = int(0.3 * (human + new_human) / 0.7) - synthetic
            new_synthetic = max(0, min(new_synthetic, cap))
        human += new_human
        synthetic += new_synthetic
        synthetic_pass = q if safeguards else min(0.99, 0.88 + 0.015 * week)
        total = human + synthetic
        internal = (human * q + synthetic * synthetic_pass) / total + rng.gauss(0.0, 0.004)
        golden = q + rng.gauss(0.0, 0.006)
        out.append(
            WeeklyMetrics(
                week=week,
                internal=round(min(1.0, max(0.0, internal)), 4),
                golden=round(min(1.0, max(0.0, golden)), 4),
                golden_n=golden_n,
                synthetic_share=round(synthetic / total, 4),
            )
        )
        q += 0.012 * new_human / 12
        if not safeguards:
            q -= 0.022 * new_synthetic / 30
    return out


# ----------------------------------------------------------------------------------------
# Упражнение 1: происхождение кейсов и допуск в регрессионный набор
# ----------------------------------------------------------------------------------------


def provenance_problems(p: Provenance) -> tuple[str, ...]:
    # TODO: вернуть кортеж найденных проблем (каждая не более одного раза) в таком порядке:
    #   PROBLEM_UNKNOWN_ORIGIN    — origin не из ORIGINS
    #   PROBLEM_NO_SOURCES        — origin feedback или synthetic, а source_ids пуст
    #   PROBLEM_NO_GENERATOR      — origin synthetic, а generator_model пуста после strip()
    #   PROBLEM_UNKNOWN_LABELER   — labeler не из LABELERS
    #   PROBLEM_JUDGE_WITHOUT_MODEL — labeler judge, а labeler_model пуста после strip()
    #   PROBLEM_BAD_WEEK          — week < 0
    ...


def self_confirmation_risks(case: FlywheelCase, system_model: str) -> tuple[str, ...]:
    # TODO: семейства сравнивать через model_family (импортирована выше); пустое семейство
    #       с любой стороны сравнения риска не даёт. Порядок результата:
    #   RISK_JUDGE_SAME_FAMILY  — размечал judge, и семейство labeler_model = семейству system_model
    #   RISK_JUDGE_IS_GENERATOR — размечал judge, кейс синтетический, семейство labeler_model =
    #                             семейству generator_model
    #   RISK_DERIVED_FROM_SYSTEM — кейс синтетический, и семейство producer_model = семейству system_model
    ...


def candidates_from_feedback(
    events: Sequence[FeedbackEvent],
    questions: Mapping[str, str],
    *,
    labeler: Labeler,
    week: int,
) -> IntakeResult:
    # TODO: для каждого события по порядку (первая сработавшая проверка определяет причину пропуска):
    #   1. не event.is_negative                       -> SKIP_NOT_NEGATIVE
    #   2. correction пуста после strip()             -> SKIP_NO_CORRECTION
    #   3. questions.get(event.trace_id) пуст/нет     -> SKIP_NO_QUESTION
    #   4. event.dedup_key уже встречался             -> SKIP_DUPLICATE_EVENT (ключ запоминать после проверок 1-3)
    #   5. verdict = labeler.label(question, correction); not verdict.valid -> SKIP_LABEL_REJECTED
    # TODO: иначе собрать FlywheelCase: case_id = "fb-" + event_id, reference = correction.strip(),
    #       slice = event.slices.get("topic", "unknown"), Provenance(origin feedback,
    #       source_ids=(trace_id, event_id), producer_model=event.system.model, generator_model="",
    #       labeler и labeler_model из verdict, week)
    # TODO: skipped — только ненулевые счётчики
    ...


class RegressionSet:
    def __init__(
        self,
        system_model: str,
        policy: QuotaPolicy | None = None,
        golden_questions: Collection[str] = (),
    ) -> None:
        self.system_model = system_model
        self.policy = policy or QuotaPolicy()
        self.golden_questions = frozenset(golden_questions)   # уже нормализованные ключи
        self._cases: list[FlywheelCase] = []
        self.rejected: dict[str, int] = {}                     # причина -> сколько отказов

    def __len__(self) -> int:
        return len(self._cases)

    @property
    def cases(self) -> tuple[FlywheelCase, ...]:
        return tuple(self._cases)

    def synthetic_share(self) -> float:
        # TODO: доля кейсов с origin synthetic среди всех; пустой набор -> 0.0
        ...

    def judge_share(self) -> float:
        # TODO: доля кейсов с labeler judge среди всех; пустой набор -> 0.0
        ...

    def provenance_counts(self) -> dict[str, int]:
        # TODO: сколько кейсов с каждым origin из ORIGINS (нулевые тоже присутствуют)
        ...

    def add(self, case: FlywheelCase) -> AdmissionDecision:
        # TODO: 1. проблемы provenance_problems -> отказ сразу, причины PROVENANCE_PREFIX + проблема
        # TODO: 2. иначе собрать ВСЕ причины отказа в порядке:
        #   REJECT_DUPLICATE_ID        — такой case_id уже в наборе
        #   REJECT_DUPLICATE_QUESTION  — normalize_question(question) уже есть среди вопросов набора
        #   REJECT_GOLDEN_LEAK         — normalize_question(question) есть в self.golden_questions
        #   RISK_PREFIX + риск         — для каждого риска из self_confirmation_risks, который блокирует:
        #                                RISK_JUDGE_SAME_FAMILY, RISK_JUDGE_IS_GENERATOR всегда;
        #                                RISK_DERIVED_FROM_SYSTEM — только если labeler не human
        #   REJECT_SYNTHETIC_QUOTA     — origin synthetic и (синтетики + 1) / (размер + 1) > max_synthetic_share
        #   REJECT_JUDGE_QUOTA         — labeler judge и (judge + 1) / (размер + 1) > max_judge_share
        #   (сравнения с допуском _EPS: превышением считается значение > лимит + _EPS)
        # TODO: причины есть -> увеличить self.rejected[причина] на 1 для каждой и вернуть отказ;
        #       иначе добавить кейс в набор и вернуть AdmissionDecision(case_id, True)
        ...


# ----------------------------------------------------------------------------------------
# Упражнение 2: калибровка judge, детектор расхождения, release gate
# ----------------------------------------------------------------------------------------


def judge_agreement(pairs: Sequence[tuple[str, str]]) -> Agreement:
    # TODO: pairs — (метка judge, метка человека); пустой список -> ValueError
    # TODO: accuracy = доля совпадений; kappa Коэна = (po - pe) / (1 - pe), где po = accuracy,
    #       pe = сумма по классам p_judge(c) * p_human(c); если 1 - pe < _EPS: kappa = 1.0 при po == 1.0, иначе 0.0
    # TODO: accuracy_lower = wilson_lower(число совпадений, n)
    ...


def judge_trust_blockers(agreement: Agreement, policy: AgreementPolicy | None = None) -> tuple[str, ...]:
    # TODO: policy по умолчанию AgreementPolicy(). Вернуть в таком порядке:
    #   CHECK_SIZE     — agreement.n < policy.min_n
    #   CHECK_ACCURACY — agreement.accuracy_lower < policy.min_accuracy_lower
    #   CHECK_KAPPA    — agreement.kappa < policy.min_kappa
    ...


def slope(values: Sequence[float]) -> float:
    # TODO: наклон прямой МНК по точкам (0, v0), (1, v1), ...; меньше двух точек -> 0.0
    ...


def detect_divergence(history: Sequence[WeeklyMetrics], config: DivergenceConfig | None = None) -> DivergenceReport:
    # TODO: config по умолчанию DivergenceConfig(); history отсортировать по week, взять последние config.window
    # TODO: записей меньше window -> VERDICT_INCONCLUSIVE, причины (REASON_INSUFFICIENT_HISTORY,), нули в числах
    # TODO: у любой записи окна golden_n < min_golden_n -> VERDICT_INCONCLUSIVE, (REASON_GOLDEN_TOO_SMALL,), нули в числах
    # TODO: иначе internal_slope / golden_slope = slope по окну, gap = internal - golden последней записи
    #   REASON_OPPOSITE_TRENDS — internal_slope >= min_slope и golden_slope <= -min_slope
    #   REASON_GAP_EXCEEDED    — gap > max_gap
    #   есть причины -> VERDICT_DIVERGED, иначе VERDICT_OK
    ...


def release_decision(
    *,
    judge_blockers: Sequence[str],
    divergence: DivergenceReport,
    golden_delta: float,
    max_golden_drop: float = 0.02,
) -> GateDecision:
    # TODO: blockers в таком порядке:
    #   BLOCK_JUDGE_UNTRUSTED     — judge_blockers не пуст
    #   BLOCK_DIVERGED            — divergence.verdict == VERDICT_DIVERGED
    #   BLOCK_GOLDEN_INCONCLUSIVE — divergence.verdict == VERDICT_INCONCLUSIVE
    #   BLOCK_GOLDEN_REGRESSED    — golden_delta < -max_golden_drop - _EPS (golden_delta = кандидат минус baseline)
    # TODO: allowed = blockers пуст
    ...
