from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Optional

from app.observability.tracing import Trace
from app.observability.usage import ATTR_TENANT as ATTR_TENANT_ID
from app.production.testkit import (
    ATTR_COST_RUB,
    ATTR_INPUT_TOKENS,
    ATTR_LLM_PURPOSE,
    ATTR_OUTPUT_TOKENS,
    ATTR_REQUEST_CLASS,
    ATTR_REQUEST_ID,
    ATTR_ROUTE,
    ATTR_STAGE,
    ATTR_STATUS,
    ATTR_TENANT,
    COST_COMPONENTS,
    COST_EMBEDDINGS,
    COST_GPU,
    COST_HUMAN_REVIEW,
    COST_LLM,
    COST_RERANK,
    COST_RETRIES_REPAIR,
    COST_TOOLS,
    GPU_TARGET_UTILIZATION,
    PURPOSE_ESCALATION,
    PURPOSE_FALLBACK,
    PURPOSE_REPAIR,
    PURPOSE_RETRY,
    REVIEW_COST_RUB,
    ROUTE_LOCAL,
    STAGE_CACHE,
    STAGE_CONTEXT,
    STAGE_HITL,
    STAGE_LLM,
    STAGE_RERANK,
    STAGE_RETRIEVAL,
    STAGE_ROUTING,
    STAGE_STRUCTURED,
    STAGE_TOOL,
    Outcome,
)

__all__ = [
    "COST_LAYERS",
    "COST_LLM",
    "COST_EMBEDDINGS",
    "COST_RERANK",
    "COST_RETRIES_REPAIR",
    "COST_GPU",
    "COST_HUMAN_REVIEW",
    "COST_TOOLS",
    "GROUP_DIRECT",
    "GROUP_HIDDEN",
    "GROUP_INFRA",
    "GROUP_HUMAN",
    "GROUPS",
    "LAYER_GROUP",
    "HIDDEN_PURPOSES",
    "UNKNOWN_TENANT",
    "BASIS_REQUESTS",
    "BASIS_TOKENS",
    "BASIS_REVIEWS",
    "BASIS_RETRIEVALS",
    "BASIS_DIRECT_RUB",
    "BASES",
    "RANK_TOTAL",
    "RANK_MEAN",
    "RequestCost",
    "FleetCost",
    "SharedCost",
    "LayerBreakdown",
    "ClassCost",
    "TenantCost",
    "PathCost",
    "idle_multiplier",
    "gpu_idle_rub",
    "fleet_cost",
    "allocate_proportional",
    "cost_from_trace",
    "cost_from_outcome",
    "request_costs",
    "request_path",
    "basis_weight",
    "layer_breakdown",
    "layer_delta",
    "cost_by_class",
    "allocate_shared",
    "tenant_report",
    "expensive_paths",
    "cost_per_success",
]

# ---------------------------------------------------------------- слои и группы (готово)

# Слои стоимости ответа совпадают с компонентами стенда: имена используют уроки 6.2 и 8.1.
COST_LAYERS = COST_COMPONENTS

GROUP_DIRECT = "direct"   # токены LLM на полезных вызовах, embeddings, реранкинг, инструменты
GROUP_HIDDEN = "hidden"   # ретраи, repair, fallback, каскадная эскалация
GROUP_INFRA = "infra"     # простаивающие GPU: оплаченное время сверх занятого
GROUP_HUMAN = "human"     # ручная проверка ответов
GROUPS = (GROUP_DIRECT, GROUP_HIDDEN, GROUP_INFRA, GROUP_HUMAN)

LAYER_GROUP = {
    COST_LLM: GROUP_DIRECT,
    COST_EMBEDDINGS: GROUP_DIRECT,
    COST_RERANK: GROUP_DIRECT,
    COST_TOOLS: GROUP_DIRECT,
    COST_RETRIES_REPAIR: GROUP_HIDDEN,
    COST_GPU: GROUP_INFRA,
    COST_HUMAN_REVIEW: GROUP_HUMAN,
}

# Вызовы LLM с этими целями (ATTR_LLM_PURPOSE) — скрытая стоимость; остальные (answer, agent_step) — прямая.
HIDDEN_PURPOSES = frozenset({PURPOSE_RETRY, PURPOSE_REPAIR, PURPOSE_FALLBACK, PURPOSE_ESCALATION})

UNKNOWN_TENANT = "unknown"

# Базы распределения общих затрат между тенантами.
BASIS_REQUESTS = "requests"      # по числу запросов
BASIS_TOKENS = "tokens"          # по токенам (вход + выход) на вызовах LLM
BASIS_REVIEWS = "reviews"        # по числу ручных проверок
BASIS_RETRIEVALS = "retrievals"  # по числу запросов, которые ходили в векторный индекс
BASIS_DIRECT_RUB = "direct_rub"  # по сумме прямых затрат (группа direct)
BASES = (BASIS_REQUESTS, BASIS_TOKENS, BASIS_REVIEWS, BASIS_RETRIEVALS, BASIS_DIRECT_RUB)

RANK_TOTAL = "total"  # самые дорогие пути по суммарным деньгам (частота x цена)
RANK_MEAN = "mean"    # по цене одного запроса
_RANKS = (RANK_TOTAL, RANK_MEAN)


# ---------------------------------------------------------------- типы данных (готово)


@dataclass(frozen=True)
class RequestCost:
    """Стоимость одного запроса по слоям. layers содержит все ключи COST_LAYERS (только для чтения)."""

    request_id: str
    tenant: str
    request_class: str
    layers: Mapping[str, float]
    reviewed: bool = False          # ответ ушёл на ручную проверку, и проверка состоялась
    correct: Optional[bool] = None  # правильность ответа, если известна (из Outcome или eval)
    status: str = "unknown"
    llm_calls: int = 0
    tokens: int = 0                 # входные + выходные токены всех вызовов LLM
    path: str = ""                  # сигнатура пути запроса (request_path)

    @property
    def total(self) -> float:
        return sum(self.layers.values())

    def group(self, name: str) -> float:
        return sum(v for k, v in self.layers.items() if LAYER_GROUP.get(k) == name)


@dataclass(frozen=True)
class FleetCost:
    """Оплаченное время GPU-флота за период: сколько заплатили, сколько из этого было полезной работой."""

    gpu_hours: float
    rub_per_hour: float
    utilization: float
    paid_rub: float
    busy_rub: float
    idle_rub: float


@dataclass(frozen=True)
class SharedCost:
    """Общая статья расходов, которую нельзя привязать к одному запросу (vector DB, очереди, разметка)."""

    name: str
    amount_rub: float
    basis: str = BASIS_REQUESTS


@dataclass(frozen=True)
class LayerBreakdown:
    """Суммы по слоям на наборе запросов. Средние и доли считаются методами."""

    n: int
    by_layer: Mapping[str, float]

    @property
    def total_rub(self) -> float:
        return sum(self.by_layer.values())

    @property
    def mean_total(self) -> float:
        return self.total_rub / self.n if self.n else 0.0

    def mean(self, layer: str) -> float:
        return self.by_layer.get(layer, 0.0) / self.n if self.n else 0.0

    def share(self, layer: str) -> float:
        total = self.total_rub
        return self.by_layer.get(layer, 0.0) / total if total > 0 else 0.0

    def group_mean(self, group: str) -> float:
        return sum(self.mean(k) for k, g in LAYER_GROUP.items() if g == group)

    @property
    def dominant_layer(self) -> Optional[str]:
        if not self.n or self.total_rub <= 0:
            return None
        return max(COST_LAYERS, key=lambda k: (self.by_layer.get(k, 0.0), -COST_LAYERS.index(k)))


@dataclass(frozen=True)
class ClassCost:
    request_class: str
    n: int
    mean_rub: float
    p95_rub: float
    mean_by_layer: Mapping[str, float]


@dataclass(frozen=True)
class TenantCost:
    tenant: str
    requests: int
    layers_rub: float                 # сумма собственных затрат запросов тенанта (все слои)
    shared_rub: float                 # доля общих затрат
    total_rub: float                  # layers_rub + shared_rub
    mean_rub: float                   # total_rub / requests
    share: float                      # доля тенанта в общей сумме
    review_rate: float
    by_layer: Mapping[str, float]
    shared_by_name: Mapping[str, float]


@dataclass(frozen=True)
class PathCost:
    path: str
    requests: int
    total_rub: float
    mean_rub: float
    share: float                      # доля пути в общей сумме
    dominant_layer: Optional[str]
    example_request_id: str           # самый дорогой запрос пути


# ---------------------------------------------------------------- Задание 1: слои, GPU, трейс -> стоимость


def idle_multiplier(utilization: float) -> float:
    """Сколько рублей простоя приходится на рубль занятого GPU: (1 - u) / u."""
    # TODO: utilization должна быть числом (не bool) в (0, 1], иначе ValueError
    # TODO: вернуть (1 - utilization) / utilization (при u = 1 простоя нет -> 0.0)
    ...


def gpu_idle_rub(busy_rub: float, utilization: float) -> float:
    """Стоимость простоя, которую «тащит» за собой занятое время GPU стоимостью busy_rub."""
    # TODO: busy_rub неотрицательно и конечно, иначе ValueError
    # TODO: busy_rub * idle_multiplier(utilization)
    ...


def fleet_cost(gpu_hours: float, rub_per_hour: float, utilization: float) -> FleetCost:
    """Оплаченные GPU-часы -> сколько из денег ушло на работу, а сколько на простой."""
    # TODO: gpu_hours >= 0, rub_per_hour > 0, utilization в (0, 1] — иначе ValueError
    # TODO: paid = gpu_hours * rub_per_hour; busy = paid * utilization; idle = paid - busy
    ...


def allocate_proportional(total_rub: float, weights: Mapping[str, float]) -> dict[str, float]:
    """Разделить сумму между ключами пропорционально весам; сумма долей равна total_rub."""
    # TODO: total_rub < 0, отрицательный/нечисловой вес или пустой weights -> ValueError
    # TODO: total_rub == 0 -> нули для всех ключей (порядок ключей как во входе)
    # TODO: сумма весов 0 при total_rub > 0 -> ValueError
    # TODO: доля = total_rub * w / sum(w); остаток от округления float отдать ключу с наибольшим
    #       весом (при равенстве — первому по порядку), чтобы сумма долей совпала с total_rub
    ...


def cost_from_trace(
    trace: Trace,
    *,
    reviewed: bool = False,
    correct: Optional[bool] = None,
    gpu_utilization: float = GPU_TARGET_UTILIZATION,
    review_cost_rub: float = REVIEW_COST_RUB,
) -> RequestCost:
    """Разложить трейс одного запроса на слои стоимости."""
    # TODO: trace.root is None -> ValueError. request_id, tenant, класс запроса и статус берутся из
    #       атрибутов корня (ATTR_REQUEST_ID, ATTR_TENANT или ATTR_TENANT_ID, ATTR_REQUEST_CLASS,
    #       ATTR_STATUS); нет тенанта -> UNKNOWN_TENANT
    # TODO: ВАЖНО: корень несёт итоговый ATTR_COST_RUB — его не суммировать (иначе двойной счёт).
    #       Учитывать только спаны по ATTR_STAGE: STAGE_LLM, STAGE_RETRIEVAL, STAGE_RERANK, STAGE_TOOL
    # TODO: STAGE_LLM: стоимость в COST_LLM, либо в COST_RETRIES_REPAIR, если ATTR_LLM_PURPOSE
    #       входит в HIDDEN_PURPOSES; если ATTR_ROUTE == ROUTE_LOCAL, то ещё gpu_idle_rub(стоимость,
    #       gpu_utilization) в COST_GPU. Считать llm_calls и tokens (входные + выходные)
    # TODO: STAGE_RETRIEVAL -> COST_EMBEDDINGS, STAGE_RERANK -> COST_RERANK, STAGE_TOOL -> COST_TOOLS
    # TODO: reviewed=True -> review_cost_rub в COST_HUMAN_REVIEW (в трейсе этого нет: проверка
    #       происходит после ответа). Отсутствующая стоимость спана — 0.0
    # TODO: вернуть RequestCost со всеми ключами COST_LAYERS (path оставить пустым)
    ...


# ---------------------------------------------------------------- Готовые адаптеры для уроков 6.2 и 8.1


def cost_from_outcome(outcome: Outcome, *, review_cost_rub: float = REVIEW_COST_RUB) -> RequestCost:
    """Стоимость из готового Outcome.cost (без трейса). Эталон для проверки cost_from_trace."""
    layers = {k: float(outcome.cost.get(k, 0.0)) for k in COST_LAYERS}
    return RequestCost(
        request_id=outcome.request_id,
        tenant=outcome.tenant,
        request_class=outcome.request_class,
        layers=layers,
        reviewed=layers[COST_HUMAN_REVIEW] > 0,
        correct=outcome.correct,
        status=outcome.status,
        llm_calls=outcome.llm_calls,
        tokens=outcome.tokens_in + outcome.tokens_out,
    )


def request_costs(
    outcomes: Iterable[Outcome],
    *,
    gpu_utilization: float = GPU_TARGET_UTILIZATION,
    review_cost_rub: float = REVIEW_COST_RUB,
) -> list[RequestCost]:
    """Outcome -> RequestCost: по трейсу (cost_from_trace + request_path), без трейса — из Outcome.cost."""
    result: list[RequestCost] = []
    for o in outcomes:
        reviewed = bool(o.needs_review and not o.auto_approved)
        if o.trace is None:
            result.append(cost_from_outcome(o, review_cost_rub=review_cost_rub))
            continue
        rc = cost_from_trace(
            o.trace, reviewed=reviewed, correct=o.correct,
            gpu_utilization=gpu_utilization, review_cost_rub=review_cost_rub,
        )
        result.append(replace(rc, path=request_path(o.trace, reviewed=reviewed)))
    return result


def basis_weight(rc: RequestCost, basis: str) -> float:
    """Вес запроса при распределении общей статьи по базе basis."""
    if basis == BASIS_REQUESTS:
        return 1.0
    if basis == BASIS_TOKENS:
        return float(rc.tokens)
    if basis == BASIS_REVIEWS:
        return 1.0 if rc.reviewed else 0.0
    if basis == BASIS_RETRIEVALS:
        return 1.0 if rc.layers.get(COST_EMBEDDINGS, 0.0) > 0 else 0.0
    if basis == BASIS_DIRECT_RUB:
        return rc.group(GROUP_DIRECT)
    raise ValueError(f"unknown basis: {basis!r}")


def layer_delta(before: LayerBreakdown, after: LayerBreakdown) -> dict[str, tuple[float, float, float]]:
    """Средняя стоимость по слоям до/после: {слой: (before, after, after - before)}."""
    return {k: (before.mean(k), after.mean(k), after.mean(k) - before.mean(k)) for k in COST_LAYERS}


# ---------------------------------------------------------------- Задание 2: отчёты


def request_path(trace: Trace, *, reviewed: bool = False) -> str:
    """Сигнатура пути запроса: какие этапы прошёл и где повторялся."""
    # TODO: спаны в порядке (start_time, исходный индекс)
    # TODO: сегмент по ATTR_STAGE: STAGE_CACHE/ROUTING/RETRIEVAL/RERANK/CONTEXT/STRUCTURED/HITL -> span.name;
    #       STAGE_LLM -> f"{span.name}:{purpose}" (purpose из ATTR_LLM_PURPOSE, по умолчанию "answer");
    #       STAGE_TOOL -> span.name; остальные спаны (корень, agent, agent_step, queue/prefill/decode) пропустить
    # TODO: сегменты в порядке ПЕРВОГО появления; если сегмент встретился больше одного раза — суффикс "+"
    #       (число повторов в сигнатуру не входит: путь с 11 и с 500 шагами агента — один и тот же путь)
    # TODO: reviewed=True -> в конец добавить сегмент "review"; сегменты соединить через " > "
    ...


def layer_breakdown(costs: Sequence[RequestCost]) -> LayerBreakdown:
    """Суммы по слоям на наборе запросов (пустой набор — n=0 и нули)."""
    # TODO: n = len(costs); by_layer — суммы по каждому ключу COST_LAYERS (все ключи присутствуют)
    ...


def cost_by_class(costs: Sequence[RequestCost]) -> dict[str, ClassCost]:
    """Стоимость ответа по классам запросов."""
    # TODO: сгруппировать по request_class; для каждого класса: n, mean_rub, p95_rub (перцентиль 95
    #       с линейной интерполяцией по total, как numpy), mean_by_layer (все ключи COST_LAYERS)
    # TODO: порядок ключей результата — по убыванию mean_rub, затем по имени класса
    ...


def allocate_shared(
    costs: Sequence[RequestCost], shared: Sequence[SharedCost]
) -> dict[str, dict[str, float]]:
    """Общие статьи -> {тенант: {имя статьи: рубли}}."""
    # TODO: пустой costs при непустом shared с amount_rub > 0 -> ValueError
    # TODO: amount_rub < 0 или неизвестная база -> ValueError; повтор имён статей -> ValueError
    # TODO: веса тенантов = сумма basis_weight по его запросам; allocate_proportional по тенантам
    # TODO: если все веса равны 0 (например, проверок не было), распределить по BASIS_REQUESTS —
    #       деньги не должны пропадать
    # TODO: в результате присутствуют все тенанты и все статьи (0.0, если доли нет)
    ...


def tenant_report(
    costs: Sequence[RequestCost], shared: Sequence[SharedCost] = ()
) -> list[TenantCost]:
    """Отчёт по тенантам: собственные затраты + доля общих."""
    # TODO: сгруппировать по tenant; layers_rub — сумма total запросов; shared_by_name из allocate_shared
    # TODO: total_rub = layers_rub + shared_rub; mean_rub = total_rub / requests; share — доля в общей сумме
    # TODO: review_rate = доля запросов с reviewed=True; by_layer — суммы по COST_LAYERS
    # TODO: сортировка по убыванию total_rub, затем по имени тенанта
    ...


def expensive_paths(
    costs: Sequence[RequestCost],
    *,
    top: int = 5,
    rank_by: str = RANK_TOTAL,
    min_requests: int = 1,
) -> list[PathCost]:
    """Самые дорогие пути запроса (по RequestCost.path)."""
    # TODO: top < 1, min_requests < 1 или неизвестный rank_by -> ValueError
    # TODO: сгруппировать по path; пути с числом запросов меньше min_requests отбросить
    # TODO: PathCost: requests, total_rub, mean_rub, share (от суммы по ВСЕМ запросам, в том числе
    #       отброшенным), dominant_layer (слой с наибольшей суммой), example_request_id (самый дорогой)
    # TODO: сортировка: по total_rub или mean_rub по убыванию, затем по path; вернуть первые top
    ...


def cost_per_success(costs: Sequence[RequestCost]) -> float:
    """Сколько рублей стоит один правильный ответ: все расходы / число запросов с correct is True."""
    # TODO: пустой набор -> 0.0; нет правильных ответов -> math.inf
    # TODO: считать ВСЕ затраты (включая неудачные запросы), делить на число правильных ответов
    ...
