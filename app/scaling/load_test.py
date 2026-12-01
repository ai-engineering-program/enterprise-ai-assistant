from __future__ import annotations

import asyncio
import math
import random
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace  # noqa: F401 - replace понадобится в run_closed

from app.llm.benchmark import SLO
from app.reliability.vtime import ClockFn

__all__ = [
    "ClassSpec",
    "RateStep",
    "Profile",
    "LoadRequest",
    "Sample",
    "System",
    "GroupStats",
    "LoadStepReport",
    "LoadReport",
    "LoadTestResult",
    "Breach",
    "CoReport",
    "ModelComparison",
    "Overloaded",
    "SimulatedSystem",
    "staircase",
    "spike_profile",
    "profile_duration",
    "quantile",
    "poisson_arrivals",
    "build_schedule",
    "measure_request",
    "run_open",
    "run_closed",
    "group_stats",
    "summarize",
    "class_breaches",
    "find_breach",
    "detect_coordinated_omission",
    "compare_models",
    "run_load_test",
    "render_report",
]


# --------------------------------------------------------------------------
# Входные данные: классы запросов и профиль интенсивности (готово)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ClassSpec:
    """Класс запросов в смеси трафика: чат, RAG, агент с инструментами, batch."""

    name: str
    weight: float               # относительная доля в смеси (не обязательно в сумме 1)
    prompt_median: int          # медиана длины промпта, токены (вместе с RAG-контекстом)
    output_median: int          # медиана длины ответа, токены
    slo: SLO                    # используется ТОЛЬКО slo.latency_s: от планового времени отправки до конца ответа
    prompt_sigma: float = 0.5   # разброс логнормального распределения (хвост вправо)
    output_sigma: float = 0.5

    def __post_init__(self) -> None:
        if not self.name or self.weight <= 0 or self.prompt_median < 1 or self.output_median < 1:
            raise ValueError("некорректный класс запросов")
        if self.slo.latency_s is None or self.slo.latency_s <= 0:
            raise ValueError("у класса должен быть slo.latency_s > 0")
        if self.prompt_sigma < 0 or self.output_sigma < 0:
            raise ValueError("sigma не может быть отрицательной")

    def draw(self, rng: random.Random) -> tuple[int, int]:
        """Готово: (prompt_tokens, output_tokens) из логнормальных распределений, обрезанных до [1, 8 * медиана]."""

        def one(median: int, sigma: float) -> int:
            return min(median * 8, max(1, round(rng.lognormvariate(math.log(median), sigma))))

        return one(self.prompt_median, self.prompt_sigma), one(self.output_median, self.output_sigma)


@dataclass(frozen=True)
class RateStep:
    """Одна ступень профиля: средняя интенсивность пуассоновского потока и длительность."""

    rate_rps: float
    duration_s: float

    def __post_init__(self) -> None:
        if self.rate_rps < 0 or self.duration_s <= 0:
            raise ValueError("rate_rps >= 0 и duration_s > 0")


Profile = Sequence[RateStep]


def staircase(rates_rps: Sequence[float], step_s: float) -> tuple[RateStep, ...]:
    """Готово: ступенчатая нагрузка — каждая интенсивность держится step_s секунд."""
    return tuple(RateStep(r, step_s) for r in rates_rps)


def spike_profile(base_rps: float, spike_rps: float, *, before_s: float, spike_s: float, after_s: float) -> tuple[RateStep, ...]:
    """Готово: spike-тест — базовая нагрузка, короткий всплеск, возврат к базовой (чтобы увидеть восстановление)."""
    return (RateStep(base_rps, before_s), RateStep(spike_rps, spike_s), RateStep(base_rps, after_s))


def profile_duration(profile: Profile) -> float:
    """Готово: суммарная длительность профиля, секунды."""
    return sum(step.duration_s for step in profile)


def quantile(values: Sequence[float], p: float) -> float:
    """Готово: перцентиль nearest-rank (p в (0, 100]); пустая выборка -> ValueError."""
    if not values:
        raise ValueError("пустая выборка")
    if not 0 < p <= 100:
        raise ValueError("p должен быть в (0, 100]")
    ordered = sorted(values)
    k = max(1, math.ceil(p * len(ordered) / 100))
    return ordered[k - 1]


# --------------------------------------------------------------------------
# Запросы и замеры
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class LoadRequest:
    index: int                  # порядковый номер в расписании (0, 1, 2, ...)
    class_name: str
    scheduled_s: float          # ПЛАНОВОЕ время отправки, секунды от начала теста
    step: int                   # номер ступени профиля, на которую пришёлся плановый момент
    prompt_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class Sample:
    """Результат одного запроса. Все времена — секунды от начала теста."""

    request: LoadRequest
    started_s: float            # когда запрос ФАКТИЧЕСКИ ушёл в систему
    finished_s: float
    ok: bool
    error: str = ""

    @property
    def latency_s(self) -> float:
        """Готово: задержка от ПЛАНОВОГО времени отправки — то, что почувствовал бы пользователь."""
        return self.finished_s - self.request.scheduled_s

    @property
    def service_s(self) -> float:
        """Готово: «наивная» задержка от фактической отправки — её показывает генератор с coordinated omission."""
        return self.finished_s - self.started_s

    @property
    def lag_s(self) -> float:
        """Готово: насколько генератор опоздал с отправкой относительно плана."""
        return self.started_s - self.request.scheduled_s


System = Callable[[LoadRequest], Awaitable[object]]
"""Тестируемая система: корутина от запроса. Исключение = ошибка запроса; возвращаемое значение не используется."""


# --------------------------------------------------------------------------
# Фейковая система для тестов и экспериментов (готово)
# --------------------------------------------------------------------------


class Overloaded(Exception):
    """Фейковая система отвечает «429»: очередь ожидания переполнена."""


class SimulatedSystem:
    """Система с `slots` параллельными слотами генерации и общей очередью (дискретная модель, виртуальное время).

    Время обслуживания: prefill (prompt_tokens / 1000 * prefill_s_per_1k) + decode (output_tokens / decode_tok_s)
    + надбавка класса (RAG-поиск, вызовы инструментов). Создавайте внутри event loop (например, внутри run_virtual).
    """

    def __init__(
        self,
        *,
        slots: int,
        prefill_s_per_1k: float = 0.15,
        decode_tok_s: float = 200.0,
        class_overhead_s: Mapping[str, float] | None = None,
        max_waiting: int | None = None,
        leak_per_request: float = 0.0,
    ) -> None:
        if slots < 1 or decode_tok_s <= 0 or prefill_s_per_1k < 0 or leak_per_request < 0:
            raise ValueError("некорректные параметры системы")
        self.slots = slots
        self.prefill_s_per_1k = prefill_s_per_1k
        self.decode_tok_s = decode_tok_s
        self.class_overhead_s = dict(class_overhead_s or {})
        self.max_waiting = max_waiting
        self.leak_per_request = leak_per_request   # soak: каждое обслуженное замедляет все следующие на эту долю
        self.served = 0
        self.rejected = 0
        self.cancelled = 0
        self.max_queue = 0
        self._waiting = 0
        self._sem: asyncio.Semaphore | None = None

    def service_time_s(self, request: LoadRequest) -> float:
        base = (
            request.prompt_tokens / 1000 * self.prefill_s_per_1k
            + request.output_tokens / self.decode_tok_s
            + self.class_overhead_s.get(request.class_name, 0.0)
        )
        return base * (1.0 + self.leak_per_request * self.served)

    async def __call__(self, request: LoadRequest) -> None:
        if self._sem is None:
            self._sem = asyncio.Semaphore(self.slots)
        sem = self._sem
        if self.max_waiting is not None and sem.locked() and self._waiting >= self.max_waiting:
            self.rejected += 1
            raise Overloaded("очередь переполнена")
        self._waiting += 1
        self.max_queue = max(self.max_queue, self._waiting)
        try:
            await sem.acquire()
        finally:
            self._waiting -= 1
        try:
            await asyncio.sleep(self.service_time_s(request))
            self.served += 1
        except asyncio.CancelledError:
            self.cancelled += 1
            raise
        finally:
            sem.release()


# --------------------------------------------------------------------------
# Упражнение 1. Открытая нагрузка: расписание и исполнение
# --------------------------------------------------------------------------


def poisson_arrivals(rate_rps: float, duration_s: float, rng: random.Random, start_s: float = 0.0) -> list[float]:
    # TODO: моменты прихода запросов пуассоновского потока на отрезке [start_s, start_s + duration_s).
    #       Промежутки между приходами независимы и экспоненциальны со средним 1 / rate_rps
    #       (rng.expovariate(rate_rps)): t = start_s; t += gap; пока t < конца отрезка — добавлять t.
    #       Результат по возрастанию. rate_rps == 0 -> []. rate_rps < 0 или duration_s <= 0 -> ValueError.
    #       Равномерная сетка (ровно каждые 1/rate секунд) здесь НЕ подходит: у неё нет всплесков.
    ...


def build_schedule(profile: Profile, classes: Sequence[ClassSpec], *, seed: int = 0) -> list[LoadRequest]:
    # TODO: расписание всего теста по профилю и смеси классов.
    #       Пустой profile или classes, повторяющиеся имена классов -> ValueError.
    #       Ступени идут друг за другом: ступень i начинается в сумме длительностей предыдущих.
    #       Для каждой ступени — poisson_arrivals(step.rate_rps, step.duration_s, rng, start_s) (один общий
    #       random.Random(seed) на все ступени по порядку); для каждого запроса по порядку сначала класс —
    #       rng_mix.choices(classes, weights=[c.weight ...]) из ОТДЕЛЬНОГО random.Random(seed + 1), затем длины —
    #       class.draw(rng_mix). (Так вы получите те же числа, что в тексте урока.)
    #       index — сквозной номер 0, 1, 2, ... по возрастанию scheduled_s; step — номер ступени профиля.
    #       Результат целиком определяется (profile, classes, seed).
    ...


async def measure_request(
    system: System,
    request: LoadRequest,
    *,
    t0: float,
    clock: ClockFn,
    timeout_s: float | None = None,
) -> Sample:
    """Готово: один замер. started_s/finished_s — от t0; ошибка — это результат, а не исключение."""
    started = clock() - t0
    ok, error = True, ""
    try:
        async with asyncio.timeout(timeout_s):
            await system(request)
    except TimeoutError:
        ok, error = False, "timeout"
    except Exception as exc:  # noqa: BLE001 - любая ошибка системы — результат замера
        ok, error = False, type(exc).__name__
    return Sample(request, started, clock() - t0, ok, error)


async def run_open(
    system: System,
    schedule: Sequence[LoadRequest],
    *,
    timeout_s: float | None = None,
    max_users: int | None = None,
    clock: ClockFn | None = None,
) -> list[Sample]:
    # TODO: ОТКРЫТАЯ модель. clock по умолчанию — asyncio.get_running_loop().time; t0 = clock() в начале.
    #       Для каждого запроса по порядку: дождаться момента t0 + request.scheduled_s (asyncio.sleep на разницу,
    #       если она положительна) и ЗАПУСТИТЬ запрос отдельной задачей (asyncio.create_task) — НЕ дожидаясь
    #       ответов предыдущих. Замер — measure_request(system, request, t0=t0, clock=clock, timeout_s=timeout_s).
    #       max_users=None — число запросов в полёте не ограничено. max_users=N — «пул виртуальных пользователей»:
    #       задача запроса сначала занимает место в asyncio.Semaphore(N) и только потом начинает замер
    #       (started_s — после получения места; место освобождается по окончании замера).
    #       Именно так в реальных генераторах появляется coordinated omission.
    #       Дождаться всех задач, вернуть образцы по возрастанию request.index.
    #       Если run_open отменили снаружи — отменить все ещё работающие задачи запросов и дождаться их отмены.
    #       max_users < 1 -> ValueError. Пустое расписание -> [].
    ...


async def run_closed(
    system: System,
    requests: Sequence[LoadRequest],
    *,
    users: int,
    think_s: float = 0.0,
    timeout_s: float | None = None,
    clock: ClockFn | None = None,
) -> list[Sample]:
    # TODO: ЗАКРЫТАЯ модель: users виртуальных пользователей (воркеров), каждый берёт следующий запрос из ОБЩЕГО
    #       итератора по requests, отправляет СРАЗУ (плановое время игнорируется), дожидается ответа,
    #       ждёт think_s (если > 0) и берёт следующий — пока запросы не кончатся.
    #       В закрытой модели планового времени нет, поэтому в каждом образце request.scheduled_s заменяется на
    #       фактический started_s (dataclasses.replace): задержка «от планового» совпадает с наивной.
    #       Запускать min(users, len(requests)) воркеров. Вернуть образцы по возрастанию request.index.
    #       users < 1 или think_s < 0 -> ValueError. Пустой список запросов -> [].
    ...


# --------------------------------------------------------------------------
# Упражнение 2. Отчёт, точка нарушения SLO и coordinated omission
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class GroupStats:
    requests: int
    ok: int                     # успешные ответы (без ошибки и таймаута)
    good: int                   # успешные И уложившиеся в latency_s своего класса
    p50_s: float | None         # перцентили задержки «от планового» по УСПЕШНЫМ запросам; нет успешных -> None
    p95_s: float | None
    p99_s: float | None
    good_share: float           # good / requests (ошибки и таймауты — тоже нарушение SLO)
    error_share: float          # (requests - ok) / requests


def group_stats(samples: Sequence[Sample], classes: Mapping[str, ClassSpec]) -> GroupStats:
    # TODO: свернуть образцы в GroupStats. Задержка — Sample.latency_s (от планового времени).
    #       good: sample.ok и latency_s <= classes[class_name].slo.latency_s (границу включаем).
    #       Перцентили p50/p95/p99 — quantile() по задержкам успешных; нет успешных -> None.
    #       Пустой samples -> requests=0, все доли 0.0, перцентили None.
    #       Класс образца не найден в classes -> ValueError.
    ...


@dataclass(frozen=True)
class LoadStepReport:
    index: int
    start_s: float
    duration_s: float
    planned_rps: float
    offered_rps: float          # фактически запланировано запросов в секунду на ступени
    goodput_rps: float          # good / duration_s
    total: GroupStats
    by_class: Mapping[str, GroupStats]


@dataclass(frozen=True)
class LoadReport:
    steps: tuple[LoadStepReport, ...]
    total: GroupStats
    by_class: Mapping[str, GroupStats]
    duration_s: float


def summarize(samples: Sequence[Sample], classes: Sequence[ClassSpec], profile: Profile) -> LoadReport:
    # TODO: отчёт по ступеням и классам. Образец относится к ступени request.step (по плановому времени:
    #       запрос, пришедший на ступени i, остаётся в ступени i, даже если закончился много позже).
    #       Для каждой ступени профиля (даже без запросов) — LoadStepReport: index, start_s (сумма длительностей
    #       предыдущих), duration_s, planned_rps = step.rate_rps, offered_rps = число запросов / duration_s,
    #       goodput_rps = good / duration_s, total = group_stats(все образцы ступени), by_class — group_stats
    #       для КАЖДОГО класса из classes (в том числе без запросов).
    #       LoadReport.total / by_class — то же по всему тесту, duration_s = profile_duration(profile).
    #       step образца вне профиля или неизвестный класс -> ValueError. Пустой profile -> ValueError.
    ...


@dataclass(frozen=True)
class Breach:
    step: int
    planned_rps: float
    class_name: str
    good_share: float
    p95_s: float | None
    sustainable_rps: float | None   # planned_rps предыдущей ступени; None, если нарушена уже первая


def class_breaches(
    report: LoadReport,
    *,
    min_good_share: float = 0.95,
    min_requests: int = 20,
) -> dict[str, Breach | None]:
    # TODO: для КАЖДОГО класса из report.by_class — первая ступень, где good_share класса < min_good_share
    #       (строго меньше). Ступени, где у класса меньше min_requests запросов, не оцениваются (мало данных).
    #       Последующие «снова хорошие» ступени не учитываются: берём только первую плохую.
    #       Breach: step, planned_rps ступени, class_name, good_share и p95_s класса на этой ступени,
    #       sustainable_rps = planned_rps предыдущей ступени отчёта (None, если нарушение на ступени 0).
    #       Класс без нарушений -> None.
    ...


def find_breach(
    report: LoadReport,
    *,
    min_good_share: float = 0.95,
    min_requests: int = 20,
) -> Breach | None:
    # TODO: общая точка нарушения SLO — самая ранняя из class_breaches (меньший номер ступени);
    #       при равенстве — класс с меньшим good_share, затем по имени. Нарушений нет -> None.
    ...


@dataclass(frozen=True)
class CoReport:
    p95_service_s: float | None     # p95 от ФАКТИЧЕСКОЙ отправки (то, что видит наивный генератор)
    p95_scheduled_s: float | None   # p95 от ПЛАНОВОЙ отправки
    ratio: float                    # p95_scheduled_s / p95_service_s (1.0 — расхождения нет)
    lag_p95_s: float                # p95 опоздания генератора
    suspected: bool


def detect_coordinated_omission(
    samples: Sequence[Sample],
    *,
    ratio_threshold: float = 1.25,
    lag_threshold_s: float = 0.1,
) -> CoReport:
    # TODO: p95_service_s — quantile(95) от Sample.service_s УСПЕШНЫХ образцов; p95_scheduled_s — то же от latency_s;
    #       нет успешных -> обе None. ratio = p95_scheduled_s / p95_service_s, если оба известны и p95_service_s > 0,
    #       иначе 1.0. lag_p95_s — quantile(95) от lag_s ВСЕХ образцов (пусто -> 0.0).
    #       suspected = ratio >= ratio_threshold ИЛИ lag_p95_s > lag_threshold_s.
    #       Честный открытый генератор отправляет вовремя (lag ~ 0), поэтому на нём suspected == False
    #       даже при перегрузке системы: очередь внутри системы — реальная задержка, а не артефакт.
    ...


@dataclass(frozen=True)
class ModelComparison:
    open_p95_s: float | None        # p95 открытой модели (от планового времени)
    closed_p95_s: float | None      # p95 закрытой модели
    ratio: float                    # open_p95_s / closed_p95_s (1.0, если не определено или closed_p95_s <= 0)
    closed_rps: float               # фактическая интенсивность закрытого прогона
    planned_rps: float
    load_ratio: float               # closed_rps / planned_rps
    suspected: bool


def compare_models(
    open_samples: Sequence[Sample],
    closed_samples: Sequence[Sample],
    *,
    planned_rps: float,
    ratio_threshold: float = 2.0,
    load_threshold: float = 0.9,
) -> ModelComparison:
    # TODO: сравнить два прогона одной и той же системы. p95 — quantile(95) от latency_s УСПЕШНЫХ образцов
    #       (нет успешных -> None). ratio как в описании поля.
    #       closed_rps = число УСПЕШНЫХ закрытого прогона / (max finished_s - min started_s); образцов нет или
    #       длительность <= 0 -> 0.0. load_ratio = closed_rps / planned_rps (planned_rps <= 0 -> ValueError).
    #       suspected = ratio >= ratio_threshold ИЛИ load_ratio < load_threshold: закрытый генератор либо занизил
    #       задержку, либо тихо снизил нагрузку относительно плана.
    ...


# --------------------------------------------------------------------------
# Сборка теста целиком (готово)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class LoadTestResult:
    schedule: tuple[LoadRequest, ...]
    samples: tuple[Sample, ...]
    report: LoadReport
    breach: Breach | None


async def run_load_test(
    system: System,
    profile: Profile,
    classes: Sequence[ClassSpec],
    *,
    seed: int = 0,
    timeout_s: float | None = None,
    max_users: int | None = None,
    min_good_share: float = 0.95,
    clock: ClockFn | None = None,
) -> LoadTestResult:
    """Готово: расписание -> открытый прогон -> отчёт -> точка нарушения SLO."""
    schedule = build_schedule(profile, classes, seed=seed)
    samples = await run_open(system, schedule, timeout_s=timeout_s, max_users=max_users, clock=clock)
    report = summarize(samples, classes, profile)
    return LoadTestResult(tuple(schedule), tuple(samples), report, find_breach(report, min_good_share=min_good_share))


def render_report(report: LoadReport, breach: Breach | None = None) -> str:
    """Готово: текстовая таблица ступеней и классов для вставки в capacity review."""

    def fmt(value: float | None) -> str:
        return "-" if value is None else f"{value:.2f}"

    names = list(report.by_class)
    lines = ["step  rps    good%  p95_s  " + "  ".join(f"{n}:good%/p95" for n in names)]
    for step in report.steps:
        cells = "  ".join(
            f"{step.by_class[n].good_share * 100:5.1f}/{fmt(step.by_class[n].p95_s):>6}" for n in names
        )
        lines.append(
            f"{step.index:<5} {step.planned_rps:<6.1f} {step.total.good_share * 100:5.1f}  {fmt(step.total.p95_s):>5}  {cells}"
        )
    if breach is None:
        lines.append("SLO не нарушен на проверенных ступенях")
    else:
        sustainable = "нет" if breach.sustainable_rps is None else f"{breach.sustainable_rps:.1f} rps"
        lines.append(
            f"Нарушение SLO: ступень {breach.step} ({breach.planned_rps:.1f} rps), класс {breach.class_name}, "
            f"good {breach.good_share * 100:.1f}%; выдерживаем: {sustainable}"
        )
    return "\n".join(lines)
