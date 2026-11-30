from __future__ import annotations

import json
import math
from dataclasses import dataclass
from enum import Enum
from typing import Sequence

from app.routing.cost import CostCalculator
from app.structured.parsing import ParseErrorKind

__all__ = [
    "FinishReason",
    "FINISH_REASON_MAP",
    "normalize_finish_reason",
    "percentile",
    "LengthStats",
    "summarize_lengths",
    "share_above",
    "LimitPolicy",
    "LimitRecommendation",
    "ContextOverflowError",
    "compute_max_tokens",
    "estimate_object_count",
    "max_tokens_for_objects",
    "max_tokens_for_input",
    "clamp_to_context",
    "is_structurally_incomplete",
    "TruncationReport",
    "detect_truncation",
    "JsonlResult",
    "parse_jsonl",
    "LimitEconomics",
    "evaluate_limit_change",
]


# --------------------------------------------------------------------------------------
# 1. finish_reason: у разных провайдеров значения называются по-разному
# --------------------------------------------------------------------------------------


class FinishReason(str, Enum):
    STOP = "stop"              # модель закончила сама (или сработала стоп-последовательность)
    LENGTH = "length"          # упёрлись в max_tokens: ответ мог быть оборван
    FILTERED = "filtered"      # остановлено фильтром безопасности или отказом
    TOOL_CALLS = "tool_calls"  # модель вернула вызов инструмента
    UNKNOWN = "unknown"        # поле пустое или значение нам не знакомо


# Ключи — в нижнем регистре. Список — отправная точка: сверьте его с документацией своих
# провайдеров и добавляйте значения, которые видите в логах.
FINISH_REASON_MAP: dict[str, FinishReason] = {
    "stop": FinishReason.STOP,
    "end_turn": FinishReason.STOP,
    "stop_sequence": FinishReason.STOP,
    "length": FinishReason.LENGTH,
    "max_tokens": FinishReason.LENGTH,
    "content_filter": FinishReason.FILTERED,
    "safety": FinishReason.FILTERED,
    "refusal": FinishReason.FILTERED,
    "tool_calls": FinishReason.TOOL_CALLS,
    "tool_use": FinishReason.TOOL_CALLS,
}


def normalize_finish_reason(raw: str | None) -> FinishReason:
    # TODO: None или строка из одних пробелов -> FinishReason.UNKNOWN
    # TODO: strip() + lower(), затем поиск в FINISH_REASON_MAP
    # TODO: значения, которых нет в таблице, -> UNKNOWN (НЕ STOP: незнакомая причина не должна
    #       молча считаться «всё в порядке»)
    # Регистр важен: у одного провайдера бывает "MAX_TOKENS", у другого "max_tokens".
    ...


# --------------------------------------------------------------------------------------
# 2. Распределение длин ответов и выбор max_tokens
# --------------------------------------------------------------------------------------


def percentile(values: Sequence[int | float], q: float) -> float:
    # TODO: метод nearest-rank: отсортировать, взять элемент с номером ceil(q / 100 * n) (нумерация с 1)
    # TODO: пустая выборка -> ValueError; q вне (0, 100] -> ValueError
    # Интерполяцию не используем: нам нужна длина, которая реально встречалась в логах.
    ...


@dataclass(frozen=True)
class LengthStats:
    count: int
    mean: float
    p50: float
    p95: float
    p99: float
    maximum: float


def summarize_lengths(samples: Sequence[int]) -> LengthStats:
    # TODO: посчитать count, mean, p50, p95, p99 (через percentile) и максимум
    # TODO: пустая выборка -> ValueError
    ...


def share_above(samples: Sequence[int], limit: int) -> float:
    # TODO: доля ответов, длина которых СТРОГО больше limit (0.0 для пустой выборки)
    # Это доля ответов, которые оборвутся при max_tokens=limit.
    ...


@dataclass(frozen=True)
class LimitPolicy:
    percentile: float = 99.0   # какой перцентиль длин должен помещаться целиком
    headroom: float = 1.25     # запас сверху (множитель)
    floor: int = 128           # нижняя граница: слишком маленький лимит не ставим


@dataclass(frozen=True)
class LimitRecommendation:
    max_tokens: int        # итоговое значение для запроса
    base_tokens: int       # «чистая» потребность до запаса (перцентиль или N * токенов_на_объект + накладные)
    capped: bool           # True, если пришлось урезать до потолка модели
    cap: int               # потолок max_output_tokens модели

    @property
    def needs_split(self) -> bool:
        # Если потребность (с запасом) не влезает под потолок, вход нужно делить на части.
        return self.capped


class ContextOverflowError(ValueError):
    """Вход настолько длинный, что для ответа в окне контекста не осталось места."""


def compute_max_tokens(
    samples: Sequence[int],
    policy: LimitPolicy,
    *,
    model_max_output_tokens: int,
) -> LimitRecommendation:
    # TODO: base = percentile(samples, policy.percentile), округлить вверх до int
    # TODO: value = ceil(base * policy.headroom); не меньше policy.floor
    # TODO: если value > model_max_output_tokens -> value = model_max_output_tokens, capped=True
    # TODO: пустая выборка -> ValueError (через percentile)
    # Потолок модели берите из реестра курса 5: registry.get(name).max_output_tokens.
    ...


def estimate_object_count(input_tokens: int, *, input_tokens_per_object: float, min_objects: int = 1) -> int:
    # TODO: ожидаемое число объектов = ceil(input_tokens / input_tokens_per_object), но не меньше min_objects
    # TODO: input_tokens_per_object <= 0 или input_tokens < 0 -> ValueError
    # Пример: в приложении к договору одна позиция занимает в среднем ~60 токенов входа.
    ...


def max_tokens_for_objects(
    n_objects: int,
    *,
    tokens_per_object: float,
    overhead_tokens: int,
    policy: LimitPolicy,
    model_max_output_tokens: int,
) -> LimitRecommendation:
    # TODO: base = ceil(n_objects * tokens_per_object) + overhead_tokens
    # TODO: value = ceil(base * policy.headroom), не меньше policy.floor, не больше потолка модели
    # TODO: capped=True, если потребность с запасом выше потолка
    # TODO: n_objects < 0 -> ValueError
    # overhead_tokens — токены, которые не зависят от числа объектов: обёртка, rationale, служебные поля.
    ...


def max_tokens_for_input(
    input_tokens: int,
    *,
    input_tokens_per_object: float,
    tokens_per_object: float,
    overhead_tokens: int,
    policy: LimitPolicy,
    model_max_output_tokens: int,
) -> LimitRecommendation:
    # TODO: оценить число объектов по размеру входа (estimate_object_count),
    #       затем вызвать max_tokens_for_objects
    ...


def clamp_to_context(max_tokens: int, *, input_tokens: int, context_window: int) -> int:
    # TODO: окно контекста делится между входом и выходом: доступно context_window - input_tokens
    # TODO: вернуть min(max_tokens, доступно)
    # TODO: если доступно <= 0 -> ContextOverflowError
    ...


# --------------------------------------------------------------------------------------
# 3. Детекция обрезки
# --------------------------------------------------------------------------------------


def is_structurally_incomplete(text: str) -> bool:
    # TODO: проход по символам с учётом строк и экранирования: внутри "..." скобки не считаются,
    #       обратная косая черта экранирует следующий символ
    # TODO: стек из { и [ ; закрывающая скобка снимает со стека
    # TODO: закрывающая скобка, которая не совпала с верхушкой стека (или пустой стек) -> False:
    #       это синтаксическая ошибка, а не обрыв
    # TODO: в конце: оборвано внутри строки ИЛИ стек не пуст -> True, иначе False
    # TODO: пустой текст (после strip) -> False (это отдельный класс EMPTY из урока 1.1)
    # Скан работает и для JSONL: несколько объектов подряд — просто несколько верхнеуровневых значений.
    ...


@dataclass(frozen=True)
class TruncationReport:
    by_finish_reason: bool   # провайдер сказал «упёрся в лимит»
    by_structure: bool       # скобки или строка не закрыты
    by_usage: bool           # сгенерировано столько же токенов, сколько разрешено

    @property
    def truncated(self) -> bool:
        return self.by_finish_reason or self.by_structure or self.by_usage

    @property
    def signals(self) -> tuple[str, ...]:
        names = (
            ("finish_reason", self.by_finish_reason),
            ("structure", self.by_structure),
            ("usage", self.by_usage),
        )
        return tuple(name for name, fired in names if fired)

    @property
    def error_kind(self) -> ParseErrorKind | None:
        # Обрезанный ответ — это ParseErrorKind.TRUNCATED из урока 1.1
        return ParseErrorKind.TRUNCATED if self.truncated else None


def detect_truncation(
    finish_reason: str | None,
    text: str,
    *,
    output_tokens: int | None = None,
    max_tokens: int | None = None,
) -> TruncationReport:
    # TODO: by_finish_reason: normalize_finish_reason(finish_reason) is FinishReason.LENGTH
    # TODO: by_structure: is_structurally_incomplete(text)
    # TODO: by_usage: output_tokens и max_tokens заданы и output_tokens >= max_tokens
    #       (запасной сигнал для шлюзов, которые не отдают finish_reason)
    # Сигналов три намеренно: finish_reason может отсутствовать или быть незнакомым,
    # а структура может оказаться целой, если обрыв пришёлся ровно на закрывающую скобку.
    ...


# --------------------------------------------------------------------------------------
# 4. JSONL: при обрыве сохраняются все полные объекты
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class JsonlResult:
    items: tuple[dict, ...]       # полностью разобранные объекты
    bad_lines: tuple[int, ...]    # номера (с 1) строк, которые не удалось разобрать НЕ на хвосте
    tail_dropped: bool            # последняя строка оборвана и отброшена

    @property
    def complete(self) -> bool:
        return not self.bad_lines and not self.tail_dropped


def parse_jsonl(text: str, *, truncated: bool) -> JsonlResult:
    # TODO: разбить на строки (splitlines), пустые строки пропустить, но нумерацию строк сохранить
    # TODO: каждую непустую строку разобрать json.loads; результат должен быть dict, иначе строка плохая
    # TODO: плохая строка, которая является ПОСЛЕДНЕЙ непустой, при truncated=True -> tail_dropped=True
    #       (обрезанный хвост — ожидаемая потеря одного элемента)
    # TODO: любая другая плохая строка -> её номер в bad_lines (это уже не обрыв, а брак модели)
    # Ничего не «дочиниваем»: полные строки берём как есть, оборванную выбрасываем.
    ...


# --------------------------------------------------------------------------------------
# 5. Экономика снижения лимита
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class LimitEconomics:
    requests: int
    newly_truncated: int      # ответы, которые помещались в старый лимит, но не влезли в новый
    saving_rub: float         # сколько меньше генерации оплачено при новом лимите
    retry_cost_rub: float     # сколько стоят повторные запросы для newly_truncated
    baseline_rub: float       # стоимость выборки при старом лимите (без повторов)

    @property
    def net_rub(self) -> float:
        # Положительное значение — снижение лимита выгодно, отрицательное — убыточно.
        return self.saving_rub - self.retry_cost_rub

    @property
    def newly_truncated_share(self) -> float:
        return self.newly_truncated / self.requests if self.requests else 0.0

    @property
    def net_share(self) -> float:
        # Чистая экономия как доля от baseline_rub (0.0, если baseline нулевой)
        return self.net_rub / self.baseline_rub if self.baseline_rub else 0.0


def evaluate_limit_change(
    output_lengths: Sequence[int],
    *,
    input_tokens: int,
    old_limit: int,
    new_limit: int,
    model: str,
    calculator: CostCalculator,
) -> LimitEconomics:
    # Модель расчёта. L — «естественная» длина ответа (сколько модель написала бы без лимита).
    #   генерация при лимите X = min(L, X) выходных токенов
    # TODO: baseline_rub — сумма calculator.cost(model, input_tokens, min(L, old_limit)) по выборке
    # TODO: saving_rub = baseline_rub минус такая же сумма с min(L, new_limit)
    #       (платим только за сгенерированное: лимит экономит лишь на хвосте длинных ответов)
    # TODO: newly_truncated — ответы с new_limit < L <= old_limit: раньше они были целыми, теперь оборваны
    # TODO: retry_cost_rub — для каждого такого ответа повторный запрос со СТАРЫМ лимитом:
    #       calculator.cost(model, input_tokens, L) (вход оплачивается снова)
    # TODO: ответы с L > old_limit обрывались и раньше — в повторы не включаем, но их «экономия»
    #       от более раннего обрыва входит в saving_rub
    # TODO: new_limit <= 0 или new_limit > old_limit -> ValueError; пустая выборка -> ValueError
    ...
