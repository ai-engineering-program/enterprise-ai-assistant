from __future__ import annotations

import asyncio
import hashlib
import json
import math
import random
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from typing import Generic, TypeVar

from app.reliability.vtime import run_virtual

__all__ = [
    "DEFAULT_TTL_JITTER",
    "OUTCOME_HIT",
    "OUTCOME_LED",
    "OUTCOME_JOINED",
    "OUTCOME_GENERATED",
    "Scope",
    "default_normalizer",
    "acl_fingerprint",
    "flight_key",
    "jittered_ttl",
    "should_refresh_early",
    "FlightResult",
    "FlightAborted",
    "FlightStats",
    "Singleflight",
    "BroadcastAborted",
    "Broadcast",
    "StreamStats",
    "StreamCoalescer",
    "SurgeConfig",
    "SurgeReport",
    "SurgeEnv",
    "handle_request",
    "simulate_surge",
]

T = TypeVar("T")

# Разброс TTL по умолчанию: ±10% от базового значения.
DEFAULT_TTL_JITTER = 0.1

# Чем закончился запрос в симуляции всплеска (результат handle_request).
OUTCOME_HIT = "hit"              # свежая запись в кэше
OUTCOME_LED = "led"              # запись не нашли, запрос стал лидером группы и запустил генерацию
OUTCOME_JOINED = "joined"        # запись не нашли, но генерация по этому ключу уже идёт: присоединились
OUTCOME_GENERATED = "generated"  # coalescing выключен: сгенерировали сами


# ---------------------------------------------------------------------------
# Часть 1: ключ, jitter и раннее обновление
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Scope:
    """Область видимости ответа: кто вправе получить чужой результат. Готово, не менять."""

    tenant: str
    acl_scopes: tuple[str, ...] = ()   # группы доступа; ответ зависит от доступных документов
    policy_version: str = ""           # версия регламента / базы знаний
    user_id: str | None = None         # не None: ответ персональный, делить его можно только с этим же пользователем


def default_normalizer(text: str) -> str:
    """Минимальная нормализация запроса: регистр и пробелы. Готово, не менять."""
    return " ".join(text.casefold().split())


def acl_fingerprint(groups: Iterable[str]) -> str:
    """Стабильный отпечаток набора групп: порядок и дубли не важны. Готово, не менять."""
    unique = "\n".join(sorted(set(groups)))
    return hashlib.sha256(unique.encode("utf-8")).hexdigest()[:12]


def flight_key(
    query: str,
    scope: Scope,
    *,
    normalizer: Callable[[str], str] = default_normalizer,
) -> str:
    if not scope.tenant:
        raise ValueError("tenant must not be empty")
    # TODO: пустой scope.tenant -> ValueError (ответ без тенанта в ключе может утечь между компаниями)
    # TODO: sha256 (64 hex-символа) от json.dumps(части, ensure_ascii=False), где части — список:
    #       [normalizer(query), scope.tenant, acl_fingerprint(scope.acl_scopes), scope.policy_version, scope.user_id]
    #       JSON нужен, чтобы части нельзя было «сдвинуть» через разделитель: запрос «a» + тенант «bc»
    #       не должен совпасть с запросом «ab» + тенантом «c». user_id=None и пустая строка — разные значения.
    ...


def jittered_ttl(ttl_s: float, jitter: float, rng: random.Random) -> float:
    # TODO: ttl_s <= 0 или jitter вне [0, 1) -> ValueError
    # TODO: jitter == 0 -> вернуть ttl_s, не обращаясь к rng (так воспроизводимость seed не зависит от выключенного jitter)
    # TODO: иначе ttl_s * (1 + rng.uniform(-jitter, jitter))
    ...


def should_refresh_early(
    age_s: float,
    ttl_s: float,
    *,
    recompute_s: float,
    rng: random.Random,
    beta: float = 1.0,
) -> bool:
    # TODO: ttl_s <= 0, recompute_s < 0 или beta <= 0 -> ValueError
    # TODO: age_s >= ttl_s -> True, rng не трогать
    # TODO: иначе ровно один вызов rng.random(); u = 1.0 - rng.random() лежит в (0, 1], логарифм определён.
    #       Вернуть age_s - recompute_s * beta * math.log(u) >= ttl_s (вероятность раннего обновления
    #       растёт по экспоненте по мере приближения к концу TTL)
    ...


# ---------------------------------------------------------------------------
# Часть 2: singleflight
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FlightResult(Generic[T]):
    value: T
    leader: bool   # True: этот вызов запустил генерацию; False: присоединился к чужой


class FlightAborted(RuntimeError):
    """Общую генерацию отменили, пока вы её ждали (не вы сами)."""


@dataclass
class FlightStats:
    flights: int = 0     # запущено генераций (лидеров)
    joined: int = 0      # вызовов, присоединившихся к чужой генерации
    errors: int = 0      # генераций, завершившихся исключением
    abandoned: int = 0   # генераций, отменённых, потому что все ожидающие ушли
    peak_group: int = 0  # наибольшее число одновременных ожидающих одной генерации

    @property
    def requests(self) -> int:
        # TODO: все вызовы do(): flights + joined
        ...

    @property
    def coalesced_share(self) -> float:
        # TODO: joined / requests; 0.0, если вызовов не было
        ...


@dataclass
class _Flight:
    task: asyncio.Future
    waiters: int = 0


class Singleflight:
    """Схлопывает одновременные вызовы с одним ключом в одну генерацию (asyncio)."""

    def __init__(self, stats: FlightStats | None = None) -> None:
        self._flights: dict[str, _Flight] = {}
        self.stats = stats if stats is not None else FlightStats()

    @property
    def inflight(self) -> int:
        return len(self._flights)

    def waiters(self, key: str) -> int:
        # TODO: сколько вызовов сейчас ждут генерацию по ключу; 0, если по ключу ничего не летит
        ...

    def _forget(self, key: str, flight: _Flight) -> None:
        if self._flights.get(key) is flight:
            del self._flights[key]

    async def _run(self, fn: Callable[[], Awaitable[T]]) -> T:
        # TODO: await fn(); при исключении (Exception) увеличить stats.errors и пробросить его дальше
        ...

    async def do(self, key: str, fn: Callable[[], Awaitable[T]]) -> FlightResult[T]:
        # TODO: лидер или присоединившийся?
        #   Ключа нет в self._flights: лидер. Создать задачу asyncio.ensure_future(self._run(fn)),
        #   положить _Flight в self._flights[key], навесить add_done_callback -> self._forget(key, flight)
        #   (ключ должен исчезать и при успехе, и при ошибке), stats.flights += 1.
        #   Ключ есть: присоединиться к существующей задаче, stats.joined += 1. fn второй раз НЕ вызывать.
        # TODO: flight.waiters += 1; stats.peak_group = max(stats.peak_group, flight.waiters)
        # TODO: ждать через await asyncio.shield(flight.task): отмена одного ожидающего не должна отменять общую генерацию.
        #   CancelledError: если сама задача flight.task отменена (task.cancelled()) — raise FlightAborted(key) from None;
        #   иначе отменили этого ожидающего: пробросить CancelledError как есть.
        # TODO: в finally: flight.waiters -= 1. Если ожидающих не осталось и задача ещё не завершена —
        #   сразу self._forget(key, flight) (новые вызовы не должны присоединяться к умирающей генерации),
        #   flight.task.cancel() и stats.abandoned += 1: результат больше никому не нужен.
        # TODO: вернуть FlightResult(value, leader)
        ...


# ---------------------------------------------------------------------------
# Часть 3: один стрим нескольким подписчикам
# ---------------------------------------------------------------------------


class BroadcastAborted(RuntimeError):
    """Стрим-источник отменили до конца, подписчик получил только часть."""


class Broadcast(Generic[T]):
    """Читает источник один раз и раздаёт все элементы каждому подписчику с самого начала."""

    def __init__(self, source: AsyncIterator[T]) -> None:
        self._source = source
        self.on_finish: Callable[[], None] | None = None   # вызывается один раз, когда источник закончился или отменён
        self._buffer: list[T] = []
        self._done = False
        self._cancelled = False
        self._error: BaseException | None = None
        self._cond = asyncio.Condition()
        self._task: asyncio.Task | None = None
        self._started = False
        self.subscribers = 0
        self.peak_subscribers = 0

    @property
    def finished(self) -> bool:
        return self._done

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    @property
    def buffered(self) -> int:
        return len(self._buffer)

    def start(self) -> None:
        # TODO: идемпотентно: если задачи ещё нет — self._task = asyncio.ensure_future(self._pump())
        #       и add_done_callback(self._after_pump)
        ...

    def cancel(self) -> None:
        # TODO: если задача есть и не завершена — отменить её
        ...

    async def _pump(self) -> None:
        # TODO: self._started = True. Читать источник один раз: async for item in self._source —
        #   под self._cond добавлять item в self._buffer и делать notify_all().
        # TODO: asyncio.CancelledError -> self._cancelled = True и пробросить дальше;
        #   остальные Exception сохранить в self._error (подписчики получат её после буферизованных токенов).
        # TODO: finally (в таком порядке): self._finish(); закрыть источник (aclose, если он есть) —
        #   так бэкенд узнаёт, что генерацию надо прекратить; под self._cond сделать notify_all().
        ...

    def _finish(self) -> None:
        # TODO: идемпотентно: если уже self._done — выйти; иначе self._done = True и один раз вызвать self.on_finish
        #       (если задан). Вызов должен произойти синхронно в конце работы, чтобы новый стрим по тому же ключу
        #       не присоединился к уже закончившемуся.
        ...

    def _after_pump(self, task: asyncio.Future) -> None:
        if not self._started:
            self._cancelled = True
        self._finish()
        if not self._started:
            aclose = getattr(self._source, "aclose", None)
            if aclose is not None:
                asyncio.ensure_future(aclose())

    async def subscribe(self) -> AsyncIterator[T]:
        # TODO: self.subscribers += 1; обновить peak_subscribers.
        # TODO: цикл с индексом i = 0: под self._cond ждать cond.wait_for(lambda: i < len(buffer) or self._done);
        #   есть элемент buffer[i] — отдать (yield ВНЕ блока async with) и увеличить i: подписчик получает токены
        #   с самого первого, даже если подключился поздно.
        #   Буфер исчерпан и источник закончен: если есть self._error — raise его; если self._cancelled —
        #   raise BroadcastAborted; иначе вернуться (конец потока).
        # TODO: в finally: self.subscribers -= 1; если подписчиков не осталось и источник ещё не закончен —
        #   self.cancel(): никто не читает, генерация на GPU не нужна.
        raise NotImplementedError
        yield  # делает функцию асинхронным генератором; уберите вместе с raise, когда реализуете цикл


@dataclass
class StreamStats:
    streams: int = 0      # запущено источников (лидеров)
    joined: int = 0       # подписчиков, присоединившихся к идущему стриму
    abandoned: int = 0    # стримов, отменённых, потому что ушёл последний подписчик


class StreamCoalescer(Generic[T]):
    """Singleflight для стримов: один источник на ключ, новый подписчик получает ответ с первого токена."""

    def __init__(self, stats: StreamStats | None = None) -> None:
        self._streams: dict[str, Broadcast[T]] = {}
        self.stats = stats if stats is not None else StreamStats()

    @property
    def inflight(self) -> int:
        return len(self._streams)

    async def stream(self, key: str, factory: Callable[[], AsyncIterator[T]]) -> AsyncIterator[T]:
        # TODO: по ключу есть идущий Broadcast — присоединиться (stats.joined += 1).
        #   Нет — создать Broadcast(factory()), положить в self._streams[key], stats.streams += 1,
        #   задать broadcast.on_finish = lambda b=broadcast: self._drop(key, b), вызвать broadcast.start().
        # TODO: подписаться (broadcast.subscribe()) и отдавать элементы через yield.
        #   В finally закрыть подписку (await subscription.aclose()): отказ клиента уменьшает число подписчиков.
        raise NotImplementedError
        yield  # делает функцию асинхронным генератором; уберите вместе с raise, когда реализуете

    def _drop(self, key: str, broadcast: Broadcast[T]) -> None:
        # TODO: если под ключом всё ещё этот broadcast — удалить; если он был отменён (broadcast.cancelled) —
        #       stats.abandoned += 1
        ...


# ---------------------------------------------------------------------------
# Часть 4: симуляция всплеска одинаковых вопросов
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SurgeConfig:
    requests: int = 3000
    distinct_questions: int = 1
    arrival_window_s: float = 1.0   # запросы равномерно приходят в течение окна
    gen_s: float = 2.0              # длительность одной генерации на свободном слоте
    fleet_slots: int = 24           # сколько генераций флот ведёт одновременно
    ttl_s: float = 3600.0
    ttl_jitter: float = 0.0
    warm: bool = False              # кэш заранее заполнен на момент t=0
    seed: int = 0


@dataclass(frozen=True)
class SurgeReport:
    requests: int
    generations: int                # сколько раз флот реально генерировал ответ
    outcomes: dict[str, int]        # OUTCOME_* -> число запросов
    latency_p50_s: float
    latency_p95_s: float
    latency_max_s: float
    peak_concurrent_generations: int
    makespan_s: float               # когда завершился последний запрос

    @property
    def generations_per_request(self) -> float:
        return self.generations / self.requests if self.requests else 0.0


class _Fleet:
    """Флот с ограниченным числом одновременных генераций. Готово, не менять."""

    def __init__(self, slots: int, gen_s: float) -> None:
        self._sem = asyncio.Semaphore(slots)
        self._gen_s = gen_s
        self.generations = 0
        self.active = 0
        self.peak_active = 0

    async def generate(self) -> None:
        self.generations += 1
        async with self._sem:
            self.active += 1
            self.peak_active = max(self.peak_active, self.active)
            try:
                await asyncio.sleep(self._gen_s)
            finally:
                self.active -= 1


class _TtlCache:
    """Кэш «ключ -> момент истечения». Готово, не менять."""

    def __init__(self) -> None:
        self._expires: dict[str, float] = {}

    def fresh(self, key: str, now: float) -> bool:
        return self._expires.get(key, -math.inf) > now

    def put(self, key: str, now: float, ttl_s: float) -> None:
        self._expires[key] = now + ttl_s


@dataclass
class SurgeEnv:
    cfg: SurgeConfig
    fleet: _Fleet
    cache: _TtlCache
    rng: random.Random
    flights: Singleflight | None   # None: coalescing выключен


async def handle_request(env: SurgeEnv, key: str) -> str:
    # TODO: время — asyncio.get_running_loop().time().
    # TODO: локальная корутина generate_and_store(): await env.fleet.generate(), затем записать ключ в кэш:
    #       env.cache.put(key, now, jittered_ttl(env.cfg.ttl_s, env.cfg.ttl_jitter, env.rng)), где now — время ПОСЛЕ генерации.
    # TODO: свежая запись есть (env.cache.fresh(key, now)) -> OUTCOME_HIT, в флот не ходим.
    # TODO: env.flights is None (coalescing выключен) -> await generate_and_store(), вернуть OUTCOME_GENERATED.
    # TODO: иначе result = await env.flights.do(key, generate_and_store);
    #       OUTCOME_LED, если result.leader, иначе OUTCOME_JOINED.
    # Проверку кэша и вызов flights.do() не разделяйте await: иначе между ними генерация успеет закончиться.
    ...


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    pos = (len(ordered) - 1) * pct / 100.0
    low = math.floor(pos)
    high = math.ceil(pos)
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


def simulate_surge(cfg: SurgeConfig, *, coalesce: bool = True) -> SurgeReport:
    """Прогоняет всплеск на виртуальном времени. Готово, не менять."""

    async def scenario() -> SurgeReport:
        loop = asyncio.get_running_loop()
        rng = random.Random(cfg.seed)
        env = SurgeEnv(
            cfg=cfg,
            fleet=_Fleet(cfg.fleet_slots, cfg.gen_s),
            cache=_TtlCache(),
            rng=rng,
            flights=Singleflight() if coalesce else None,
        )
        keys = [f"q{i}" for i in range(cfg.distinct_questions)]
        if cfg.warm:
            for key in keys:
                env.cache.put(key, 0.0, jittered_ttl(cfg.ttl_s, cfg.ttl_jitter, rng))
        outcomes: dict[str, int] = {}
        latencies: list[float] = []

        async def one(i: int) -> None:
            arrival = i * cfg.arrival_window_s / cfg.requests
            await asyncio.sleep(arrival)
            outcome = await handle_request(env, keys[i % len(keys)])
            outcomes[outcome] = outcomes.get(outcome, 0) + 1
            latencies.append(loop.time() - arrival)

        await asyncio.gather(*(one(i) for i in range(cfg.requests)))
        return SurgeReport(
            requests=cfg.requests,
            generations=env.fleet.generations,
            outcomes=outcomes,
            latency_p50_s=_percentile(latencies, 50),
            latency_p95_s=_percentile(latencies, 95),
            latency_max_s=max(latencies) if latencies else 0.0,
            peak_concurrent_generations=env.fleet.peak_active,
            makespan_s=loop.time(),
        )

    return run_virtual(scenario())
