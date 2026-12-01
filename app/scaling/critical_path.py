from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Optional

from app.observability.latency import ATTR_STAGE
from app.observability.tracing import Span, Trace


__all__ = [
    "EPS",
    "DEFAULT_BAND_PP",
    "Node",
    "PathSegment",
    "CriticalPath",
    "StageContribution",
    "LatencyReport",
    "WhatIfReport",
    "Opportunity",
    "span_stage",
    "build_tree",
    "all_stages",
    "percentile",
    "heaviest_chain",
    "critical_path",
    "analyze_traces",
    "replay_duration",
    "what_if",
    "rank_opportunities",
]

# Допуск для сравнения времён и сумм в секундах (ничьи при выборе цепочки).
EPS = 1e-9
# Полуширина «окна» вокруг перцентиля в процентных пунктах: для p95 берём трейсы между p85 и p100.
DEFAULT_BAND_PP = 10.0


@dataclass(eq=False)
class Node:
    """Span, обрезанный по границам родителя, вместе с дочерними узлами. Сравнивается по идентичности."""

    span: Span
    start: float
    end: float
    index: int  # порядок span-а в trace.spans: нужен для детерминированных ничьих
    children: list["Node"] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def stage(self) -> str:
        return span_stage(self.span)


@dataclass(frozen=True)
class PathSegment:
    """Отрезок критического пути, в течение которого «работает» один span (его собственное время)."""

    span_id: str
    name: str
    stage: str
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass(frozen=True)
class CriticalPath:
    trace_id: str
    total_s: float                       # длительность корневого span, секунды
    segments: tuple[PathSegment, ...]    # в хронологическом порядке; их длины в сумме дают total_s

    def by_stage(self) -> dict[str, float]:
        # TODO: секунды критического пути по этапам: сумма длительностей сегментов с одним stage.
        #       Порядок ключей: по убыванию секунд, при равенстве по имени этапа. Пустой путь -> {}
        ...

    def share_by_stage(self) -> dict[str, float]:
        if self.total_s <= 0:
            return {}
        return {stage: seconds / self.total_s for stage, seconds in self.by_stage().items()}


@dataclass(frozen=True)
class StageContribution:
    stage: str
    at_p50_s: float     # среднее время этапа на критическом пути у трейсов «возле p50», секунды
    at_p95_s: float     # то же для трейсов «возле p95»
    share_p50: float    # доля этапа в средней задержке трейсов возле p50 (0..1)
    share_p95: float
    on_path_rate: float # доля ВСЕХ трейсов, где этап хоть сколько-то лежит на критическом пути


@dataclass(frozen=True)
class LatencyReport:
    n_traces: int       # трейсов, по которым считали
    skipped: int        # трейсов без завершённого корня
    p50_total_s: float
    p95_total_s: float
    stages: tuple[StageContribution, ...]

    def stage(self, name: str) -> Optional[StageContribution]:
        for item in self.stages:
            if item.stage == name:
                return item
        return None


@dataclass(frozen=True)
class WhatIfReport:
    n_traces: int
    skipped: int
    baseline_p50_s: float
    baseline_p95_s: float
    new_p50_s: float
    new_p95_s: float

    @property
    def saved_p50_s(self) -> float:
        return self.baseline_p50_s - self.new_p50_s

    @property
    def saved_p95_s(self) -> float:
        return self.baseline_p95_s - self.new_p95_s

    @property
    def saved_p95_fraction(self) -> float:
        return self.saved_p95_s / self.baseline_p95_s if self.baseline_p95_s > 0 else 0.0


@dataclass(frozen=True)
class Opportunity:
    stage: str
    saved_p50_s: float
    saved_p95_s: float
    on_path_rate: float


def span_stage(span: Span) -> str:
    """Этап span-а: явный атрибут app.stage (непустая строка), иначе имя span-а."""
    value = span.attributes.get(ATTR_STAGE)
    if isinstance(value, str) and value:
        return value
    return span.name


def build_tree(trace: Trace) -> Optional[Node]:
    """Дерево узлов от корня. Готовый код: сюда ничего дописывать не нужно.

    Корня нет, он не завершён или end < start -> None. Незавершённые span-ы, «сироты» (родителя нет
    в трассировке) и span-ы нулевой длины после обрезки по границам родителя отбрасываются.
    Дочерние узлы отсортированы по (start, end, index).
    """
    root_span = trace.root
    if root_span is None or root_span.end_time is None or root_span.end_time < root_span.start_time:
        return None
    by_parent: dict[str, list[tuple[int, Span]]] = {}
    for index, span in enumerate(trace.spans):
        if index == 0 or span.end_time is None or span.parent_id is None:
            continue
        by_parent.setdefault(span.parent_id, []).append((index, span))
    seen = {root_span.span_id}
    root = Node(root_span, root_span.start_time, root_span.end_time, 0)

    def attach(node: Node) -> None:
        for index, span in by_parent.get(node.span.span_id, []):
            if span.span_id in seen:
                continue
            start = max(span.start_time, node.start)
            end = min(span.end_time, node.end)  # type: ignore[type-var]
            if end <= start:
                continue
            seen.add(span.span_id)
            child = Node(span, start, end, index)
            node.children.append(child)
            attach(child)
        node.children.sort(key=lambda c: (c.start, c.end, c.index))

    attach(root)
    return root


def all_stages(traces: Iterable[Trace]) -> list[str]:
    """Отсортированные уникальные этапы всех узлов (включая корень) завершённых трейсов. Готовый код."""
    found: set[str] = set()
    for trace in traces:
        root = build_tree(trace)
        stack = [root] if root is not None else []
        while stack:
            node = stack.pop()
            found.add(node.stage)
            stack.extend(node.children)
    return sorted(found)


def percentile(values: Sequence[float], q: float) -> float:
    # TODO: перцентиль q (0..100) с линейной интерполяцией, как numpy.percentile по умолчанию:
    #       отсортировать, rank = q * (n - 1) / 100 (именно в таком порядке операций),
    #       lo = floor(rank), hi = ceil(rank); если rank целый — вернуть значение как есть,
    #       иначе значение lo + (значение hi - значение lo) * (rank - lo)
    # TODO: пустой набор или q вне [0, 100] (в том числе NaN) -> ValueError
    ...


def heaviest_chain(
    nodes: Sequence[Node],
    weight: Callable[[Node], float],
    independent: Optional[Callable[[Node, Node], bool]] = None,
) -> tuple[float, list[Node]]:
    # TODO: самая «тяжёлая» цепочка последовательных узлов. Узел j предшествует узлу i, если
    #       j.end <= i.start + EPS и НЕ independent(j, i) (если independent задан).
    #       Вес цепочки — сумма weight(узла) по её узлам. Порядок обработки узлов — по (end, start, позиция в nodes).
    #       best[i] = weight(i) + best[лучший предшественник] (или 0, если предшественников нет).
    #       Лучший предшественник и конечный узел цепочки выбираются одинаково: больший вес (разница > EPS);
    #       при ничьей (|разница| <= EPS) — больший end; при равных end — меньшая позиция в nodes.
    #       Вернуть (вес, цепочка в хронологическом порядке). Пустой вход -> (0.0, [])
    ...


def critical_path(trace: Trace) -> Optional[CriticalPath]:
    # TODO: корня нет или он не завершён -> None (build_tree)
    # TODO: рекурсивно по дереву. Для узла: цепочка = heaviest_chain(node.children, lambda c: c.duration)[1].
    #       Курсор идёт от node.start. Для каждого узла цепочки: если c.start > курсора — сегмент
    #       собственного времени node на [курсор, c.start]; затем сегменты самого c (рекурсия);
    #       курсор = c.end. В конце, если node.end > курсора, — сегмент собственного времени node.
    #       Собственное время — это «зазоры» внутри span-а, не покрытые цепочкой дочерних. У сегмента:
    #       span_id, name, stage узла; сегменты нулевой длины не создаются
    # TODO: CriticalPath(trace_id, total_s = длительность корня, segments = сегменты по хронологии)
    ...


def analyze_traces(traces: Iterable[Trace], band_pp: float = DEFAULT_BAND_PP) -> LatencyReport:
    # TODO: для каждого трейса — critical_path; трейсы с None считаются в skipped.
    #       Нет ни одного завершённого трейса -> ValueError. band_pp < 0 или > 50 -> ValueError
    # TODO: totals = total_s всех путей; p50_total_s и p95_total_s — через percentile
    # TODO: «окно» перцентиля q (50 и 95): трейсы, у которых
    #       percentile(totals, max(0, q - band_pp)) - EPS <= total <= percentile(totals, min(100, q + band_pp)) + EPS
    # TODO: по каждому этапу, встречающемуся на каком-либо пути: at_p50_s / at_p95_s — среднее by_stage()
    #       этапа по трейсам окна (нет на пути — 0); share_pXX = at_pXX_s / средний total окна;
    #       on_path_rate — доля всех трейсов, где этап есть на пути
    # TODO: stages отсортировать по убыванию at_p95_s, затем at_p50_s, затем по имени этапа
    ...


def replay_duration(
    trace: Trace,
    reduce: Optional[Mapping[str, float]] = None,
    parallel: Iterable[Iterable[str]] = (),
) -> Optional[float]:
    # TODO: reduce — {этап: доля сокращения времени, 0..1}; значение вне [0, 1], NaN или не число -> ValueError
    #       (проверять до разбора трейса). parallel — ГРУППЫ этапов; этапы одной группы считаются независимыми
    #       друг от друга (каждая группа — набор имён; группа-строка -> ValueError). Группы можно передавать
    #       итераторами: материализуйте их один раз
    # TODO: трейс без завершённого корня -> None
    # TODO: новая длительность узла (рекурсивно):
    #       собственное_время = node.duration - heaviest_chain(children, исходные длительности, без independent)[0]
    #                           (не меньше 0)
    #       новая = собственное_время * (1 - reduce.get(node.stage, 0)) + heaviest_chain(children,
    #               weight = новые длительности детей, independent = «оба узла в одной группе parallel»)[0]
    #       У листа детей нет: новая = duration * (1 - reduce)
    # TODO: вернуть новую длительность корня. Без reduce и parallel она равна исходной
    ...


def what_if(
    traces: Iterable[Trace],
    reduce: Optional[Mapping[str, float]] = None,
    parallel: Iterable[Iterable[str]] = (),
) -> WhatIfReport:
    # TODO: baseline — длительности корней завершённых трейсов, new — replay_duration с теми же reduce/parallel
    #       (parallel может быть итератором: материализуйте группы до цикла по трейсам).
    #       Трейсы без завершённого корня — в skipped; ни одного завершённого -> ValueError
    # TODO: p50 и p95 до/после — через percentile
    ...


def rank_opportunities(
    traces: Iterable[Trace],
    reduction: float = 0.3,
    stages: Optional[Sequence[str]] = None,
) -> list[Opportunity]:
    # TODO: reduction вне (0, 1] -> ValueError. stages по умолчанию — all_stages(traces) (трейсы могут быть
    #       одноразовым итератором: сначала превратите их в список)
    # TODO: для каждого этапа: what_if(traces, reduce={этап: reduction}) -> saved_p50_s, saved_p95_s;
    #       on_path_rate — доля трейсов, где этап есть на критическом пути (analyze_traces / critical_path)
    # TODO: сортировка: по убыванию saved_p95_s, затем saved_p50_s, затем по имени этапа
    ...
