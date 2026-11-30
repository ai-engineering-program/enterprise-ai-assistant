from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "IncidentScenario",
    "CascadeReport",
    "SimulationReport",
    "littles_law",
    "request_hold_s",
    "mean_hold_s",
    "occupancy_at",
    "time_to_exhaustion_s",
    "rejected_share",
    "timed_out_share",
    "max_timeout_s",
    "analyze",
    "compare_scenarios",
    "simulate",
    "friday_incident_scenarios",
]

_EPS = 1e-9  # допуск при сравнении моментов времени (слот, освобождающийся «ровно сейчас», уже свободен)


@dataclass(frozen=True)
class IncidentScenario:
    name: str
    arrival_rate_rps: float          # λ: запросов в секунду, которые приходят к API
    pool_size: int                   # c: сколько запросов можно держать «в полёте» (воркеры, потоки, соединения)
    normal_latency_s: float          # W до инцидента
    slow_latency_s: float            # W во время замедления провайдера
    timeout_s: float | None = None   # таймаут одной попытки; None — таймаута нет
    max_attempts: int = 1            # сколько попыток делает запрос внутри одного слота (паузы между попытками не считаем)
    hang_share: float = 0.0          # доля запросов, на которые провайдер не отвечает вообще (во время замедления)

    def __post_init__(self) -> None:
        # TODO: ValueError, если name пустое или из одних пробелов; arrival_rate_rps <= 0 или бесконечна;
        #       pool_size < 1; normal_latency_s или slow_latency_s <= 0 или бесконечны;
        #       timeout_s не None и <= 0; max_attempts < 1; hang_share вне [0, 1]
        ...


@dataclass(frozen=True)
class CascadeReport:
    name: str
    normal_in_flight: float                # L до инцидента
    demand_in_flight: float                # L, которое «потребовал» бы поток во время замедления (может быть inf)
    pool_size: int
    saturated: bool                        # пул в какой-то момент исчерпывается
    time_to_exhaustion_s: float | None     # через сколько секунд после начала замедления; None — никогда
    rejected_share: float                  # доля запросов, отказанных «пул занят»
    timed_out_share: float                 # доля принятых запросов, завершившихся по таймауту
    failed_share: float                    # доля запросов, не получивших ответ: отказанные + принятые, но завершённые по таймауту


@dataclass(frozen=True)
class SimulationReport:
    arrived: int
    accepted: int
    rejected: int
    ok: int
    timed_out: int
    hung: int                      # приняты, провайдер не ответил, таймаута нет: слот не освободится никогда
    peak_in_flight: int
    first_full_at_s: float | None  # секунды после начала замедления, когда пул впервые оказался полон
    slow_arrived: int              # сколько запросов пришло во время замедления
    slow_rejected: int             # из них отказано

    @property
    def rejected_share_slow(self) -> float:
        # TODO: slow_rejected / slow_arrived; если во время замедления запросов не было — 0.0
        ...


def littles_law(arrival_rate_rps: float, latency_s: float) -> float:
    # TODO: L = λ · W. Отрицательные аргументы -> ValueError.
    #       λ == 0 -> 0.0 (даже при бесконечной задержке: никто не пришёл — никто не ждёт), W = inf при λ > 0 -> inf
    ...


def request_hold_s(natural_latency_s: float, timeout_s: float | None, max_attempts: int = 1) -> float:
    # TODO: сколько секунд запрос занимает слот.
    #       Таймаута нет или ответ укладывается в него (natural <= timeout) -> natural (может быть inf).
    #       Иначе каждая из max_attempts попыток упирается в таймаут -> timeout_s * max_attempts.
    #       natural < 0, timeout_s <= 0 (не None), max_attempts < 1 -> ValueError
    ...


def mean_hold_s(scenario: IncidentScenario, *, slow: bool = True) -> float:
    # TODO: среднее время занятия слота.
    #       slow=False — до инцидента: request_hold_s(normal_latency_s, ...).
    #       slow=True — во время замедления: доля (1 - hang_share) запросов отвечает за slow_latency_s,
    #       доля hang_share не отвечает вообще (natural = inf). Слагаемое с нулевым весом пропускайте:
    #       0 * inf даёт nan
    ...


def occupancy_at(scenario: IncidentScenario, t_s: float) -> float:
    # TODO: сколько слотов потребуется (без ограничения пулом) через t_s секунд после начала замедления.
    #       t_s <= 0 -> стационарное состояние до инцидента: λ · hold_normal.
    #       Иначе складываются три группы (hold_* считайте через request_hold_s):
    #         старые запросы, пришедшие до замедления и ещё не завершённые: λ · max(0, hold_normal - t)
    #         новые «медленные»: λ · (1 - hang_share) · min(t, hold_slow)
    #         новые «зависшие»: λ · hang_share · min(t, hold_hung), где hold_hung = request_hold_s(inf, ...)
    #       Группы с нулевой долей пропускайте (min(t, inf) допустим, но 0 * inf — нет)
    ...


def time_to_exhaustion_s(scenario: IncidentScenario) -> float | None:
    # TODO: первый момент t >= 0, когда occupancy_at(t) >= pool_size; None, если этого не случится.
    #       occupancy_at кусочно-линейна: изломы в 0 и в конечных hold_normal, hold_slow, hold_hung.
    #       1. occupancy_at(0) >= pool_size -> 0.0
    #       2. Пройдите отрезки между соседними изломами: если на левом конце занято < c, а на правом >= c —
    #          вернуть линейную интерполяцию внутри отрезка
    #       3. После последнего излома занятость растёт только если hold_hung бесконечен (зависшие запросы
    #          накапливаются) со скоростью λ · hang_share; иначе — плато, пул не исчерпывается (None)
    ...


def rejected_share(scenario: IncidentScenario) -> float:
    # TODO: установившаяся доля отказов «пул занят» во время замедления.
    #       demand = λ · mean_hold_s(scenario). Бесконечный спрос -> 1.0; demand <= c -> 0.0;
    #       иначе пул принимает ровно столько, сколько успевает освобождать: 1 - c / demand
    ...


def timed_out_share(scenario: IncidentScenario) -> float:
    # TODO: доля принятых запросов, завершившихся по таймауту во время замедления.
    #       Таймаута нет -> 0.0. Иначе обычный медленный запрос (доля 1 - hang_share) заканчивается по таймауту,
    #       если slow_latency_s > timeout_s; зависший запрос (доля hang_share) — всегда
    ...


def max_timeout_s(
    arrival_rate_rps: float,
    pool_size: int,
    utilization_limit: float = 0.8,
    max_attempts: int = 1,
) -> float:
    # TODO: самый длинный таймаут, при котором даже полностью «зависший» поток не займёт больше
    #       utilization_limit от пула: λ · (timeout · max_attempts) <= utilization_limit · pool_size.
    #       arrival_rate_rps <= 0, pool_size < 1, max_attempts < 1, utilization_limit вне (0, 1] -> ValueError
    ...


def analyze(scenario: IncidentScenario) -> CascadeReport:
    # TODO: собрать CascadeReport из функций выше.
    #       normal_in_flight — закон Литтла для нормальной фазы; demand_in_flight = λ · mean_hold_s;
    #       saturated = time_to_exhaustion_s(...) is not None;
    #       failed_share = rejected + (1 - rejected) · timed_out
    ...


def compare_scenarios(scenarios: Iterable[IncidentScenario]) -> dict[str, CascadeReport]:
    # TODO: {name: analyze(s)} в порядке следования; повторяющееся имя -> ValueError
    ...


def simulate(scenario: IncidentScenario, *, slow_start_s: float, duration_s: float) -> SimulationReport:
    # TODO: пошаговая детерминированная симуляция на виртуальном времени (без asyncio и без sleep).
    #       Запрос номер i приходит в момент t = i / λ, пока t < duration_s. Перед обработкой освободите все слоты,
    #       чей момент освобождения <= t (+ _EPS); удобно держать моменты освобождения в куче (heapq).
    #       Запрос во время замедления (t >= slow_start_s) имеет natural = slow_latency_s, иначе normal_latency_s.
    #       Среди запросов замедления k-й по счёту (с нуля) «зависший» (natural = inf), если
    #       floor((k + 1) · hang_share + _EPS) > floor(k · hang_share + _EPS). Так доля выдерживается точно и без random.
    #       Если пул полон (занято >= pool_size) — запрос отклонён, слот не занимает.
    #       Иначе принят: hold = request_hold_s(natural, timeout_s, max_attempts), в куче — t + hold.
    #         таймаута нет: natural конечен -> ok, inf -> hung; таймаут есть: natural <= timeout -> ok, иначе timed_out
    #       first_full_at_s — (t - slow_start_s) первого запроса с t >= slow_start_s, после обработки которого занято
    #       ровно pool_size слотов. Исход запроса не зависит от duration_s.
    #       slow_start_s < 0 или duration_s <= 0 -> ValueError
    ...


def friday_incident_scenarios() -> tuple[IncidentScenario, ...]:
    # Готовые сценарии пятничного инцидента: 4 запроса/с, 64 слота, 3 с в норме и 35 с при замедлении.
    common = dict(arrival_rate_rps=4.0, pool_size=64, normal_latency_s=3.0, slow_latency_s=35.0)
    return (
        IncidentScenario(name="no_timeout", timeout_s=None, **common),
        IncidentScenario(name="timeout_600s", timeout_s=600.0, **common),
        IncidentScenario(name="timeout_10s", timeout_s=10.0, **common),
    )
