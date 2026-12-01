import asyncio
import math
import random

import pytest

from app.reliability.vtime import run_virtual
from app.scaling.coalescing import (
    DEFAULT_TTL_JITTER,
    OUTCOME_GENERATED,
    OUTCOME_HIT,
    OUTCOME_JOINED,
    OUTCOME_LED,
    Broadcast,
    BroadcastAborted,
    FlightAborted,
    FlightStats,
    Scope,
    Singleflight,
    StreamCoalescer,
    SurgeConfig,
    default_normalizer,
    flight_key,
    jittered_ttl,
    should_refresh_early,
    simulate_surge,
)

# ---------------------------------------------------------------------------
# Вспомогательные заглушки
# ---------------------------------------------------------------------------


class FixedRng:
    """Генератор с заранее заданными ответами: проверяем формулы, а не случайность."""

    def __init__(self, *, uniform=0.0, random_value=0.5):
        self._uniform = uniform
        self._random = random_value
        self.uniform_calls = []
        self.random_calls = 0

    def uniform(self, a, b):
        self.uniform_calls.append((a, b))
        return self._uniform

    def random(self):
        self.random_calls += 1
        return self._random


class Generator:
    """Счётчик «генераций»: каждая длится delay_s виртуального времени."""

    def __init__(self, delay_s=2.0, value="ответ", error=None):
        self.delay_s = delay_s
        self.value = value
        self.error = error
        self.started = 0
        self.cancelled = 0
        self.finished = 0

    async def __call__(self):
        self.started += 1
        try:
            await asyncio.sleep(self.delay_s)
        except asyncio.CancelledError:
            self.cancelled += 1
            raise
        if self.error is not None:
            raise self.error
        self.finished += 1
        return self.value


async def token_source(tokens, *, delay_s=1.0, fail_after=None, log=None):
    """Асинхронный источник «токенов» с паузой перед каждым."""
    try:
        for i, tok in enumerate(tokens):
            if fail_after is not None and i == fail_after:
                raise RuntimeError("backend failed")
            await asyncio.sleep(delay_s)
            yield tok
    finally:
        if log is not None:
            log.append("closed")


# ---------------------------------------------------------------------------
# Упражнение 1: ключ, jitter, раннее обновление
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestFlightKey:
    def test_equivalent_queries_share_key(self):
        scope = Scope("acme")
        assert flight_key("Как оформить  ВОЗВРАТ?", scope) == flight_key("как оформить возврат?", scope)

    def test_key_is_sha256_hex(self):
        key = flight_key("вопрос", Scope("acme"))
        assert len(key) == 64
        int(key, 16)

    def test_tenant_is_part_of_key(self):
        assert flight_key("вопрос", Scope("acme")) != flight_key("вопрос", Scope("globex"))

    def test_empty_tenant_rejected(self):
        with pytest.raises(ValueError):
            flight_key("вопрос", Scope(""))

    def test_acl_order_and_duplicates_do_not_matter(self):
        a = Scope("acme", acl_scopes=("hr", "all-staff"))
        b = Scope("acme", acl_scopes=("all-staff", "hr", "hr"))
        assert flight_key("вопрос", a) == flight_key("вопрос", b)

    def test_different_acl_different_key(self):
        a = Scope("acme", acl_scopes=("all-staff",))
        b = Scope("acme", acl_scopes=("all-staff", "hr-managers"))
        assert flight_key("зарплатная вилка", a) != flight_key("зарплатная вилка", b)

    def test_policy_version_is_part_of_key(self):
        a = Scope("acme", policy_version="2024-01")
        b = Scope("acme", policy_version="2024-02")
        assert flight_key("вопрос", a) != flight_key("вопрос", b)

    def test_users_are_not_merged(self):
        a = Scope("acme", user_id="u1")
        b = Scope("acme", user_id="u2")
        shared = Scope("acme")
        keys = {flight_key("мой остаток отпуска", s) for s in (a, b, shared)}
        assert len(keys) == 3

    def test_parts_cannot_be_shifted(self):
        # запрос «a» + тенант «bc» не должен совпасть с запросом «ab» + тенантом «c»
        assert flight_key("a", Scope("bc")) != flight_key("ab", Scope("c"))

    def test_custom_normalizer_is_used(self):
        scope = Scope("acme")
        strip_digits = lambda text: "".join(ch for ch in text if not ch.isdigit())  # noqa: E731
        assert flight_key("тариф 1", scope, normalizer=strip_digits) == flight_key("тариф 2", scope, normalizer=strip_digits)
        assert flight_key("тариф 1", scope) != flight_key("тариф 2", scope)

    def test_default_normalizer_is_ready(self):
        assert default_normalizer("  Привет   МИР ") == "привет мир"


@pytest.mark.unit
class TestJitteredTtl:
    def test_uses_uniform_over_symmetric_range(self):
        rng = FixedRng(uniform=0.05)
        assert jittered_ttl(3600.0, 0.1, rng) == pytest.approx(3600.0 * 1.05)
        assert rng.uniform_calls == [(-0.1, 0.1)]

    def test_lower_bound(self):
        assert jittered_ttl(100.0, 0.2, FixedRng(uniform=-0.2)) == pytest.approx(80.0)

    def test_zero_jitter_returns_ttl_without_rng(self):
        rng = FixedRng()
        assert jittered_ttl(3600.0, 0.0, rng) == 3600.0
        assert rng.uniform_calls == []

    def test_stays_in_range_and_spreads(self):
        rng = random.Random(7)
        values = [jittered_ttl(3600.0, DEFAULT_TTL_JITTER, rng) for _ in range(500)]
        assert min(values) >= 3600.0 * 0.9
        assert max(values) <= 3600.0 * 1.1
        assert max(values) - min(values) > 600.0   # окно ±10% реально используется

    @pytest.mark.parametrize("ttl, jitter", [(0.0, 0.1), (-5.0, 0.1), (60.0, -0.1), (60.0, 1.0)])
    def test_invalid_arguments(self, ttl, jitter):
        with pytest.raises(ValueError):
            jittered_ttl(ttl, jitter, random.Random(0))


@pytest.mark.unit
class TestShouldRefreshEarly:
    def test_formula_threshold(self):
        # random()=0.5 -> u=0.5, -ln(u)=0.693; delta*beta=10 -> прибавка 6.93 с
        rng = FixedRng(random_value=0.5)
        assert should_refresh_early(93.5, 100.0, recompute_s=10.0, rng=rng) is True
        assert should_refresh_early(92.0, 100.0, recompute_s=10.0, rng=rng) is False

    def test_beta_scales_the_window(self):
        rng = FixedRng(random_value=0.5)
        assert should_refresh_early(88.0, 100.0, recompute_s=10.0, beta=2.0, rng=rng) is True   # +13.9 с
        assert should_refresh_early(88.0, 100.0, recompute_s=10.0, beta=1.0, rng=rng) is False

    def test_expired_always_true_without_rng(self):
        rng = FixedRng()
        assert should_refresh_early(100.0, 100.0, recompute_s=5.0, rng=rng) is True
        assert should_refresh_early(150.0, 100.0, recompute_s=5.0, rng=rng) is True
        assert rng.random_calls == 0

    def test_zero_recompute_never_early(self):
        rng = FixedRng(random_value=0.0001)
        assert should_refresh_early(99.0, 100.0, recompute_s=0.0, rng=rng) is False

    def test_exactly_one_random_call(self):
        rng = FixedRng()
        should_refresh_early(10.0, 100.0, recompute_s=1.0, rng=rng)
        assert rng.random_calls == 1

    def test_probability_matches_exponential(self):
        # P(refresh) = exp(-(ttl-age)/(delta*beta)); при age=90, delta=10: e^-1 = 0.368
        rng = random.Random(42)
        n = 4000
        hits = sum(should_refresh_early(90.0, 100.0, recompute_s=10.0, rng=rng) for _ in range(n))
        assert hits / n == pytest.approx(math.exp(-1), abs=0.04)

    def test_far_from_expiry_almost_never(self):
        rng = random.Random(1)
        hits = sum(should_refresh_early(10.0, 100.0, recompute_s=5.0, rng=rng) for _ in range(2000))
        assert hits == 0

    @pytest.mark.parametrize("kwargs", [{"ttl_s": 0.0}, {"recompute_s": -1.0}, {"beta": 0.0}])
    def test_invalid_arguments(self, kwargs):
        args = {"ttl_s": 100.0, "recompute_s": 1.0, "beta": 1.0}
        args.update(kwargs)
        with pytest.raises(ValueError):
            should_refresh_early(10.0, args["ttl_s"], recompute_s=args["recompute_s"], beta=args["beta"], rng=random.Random(0))


# ---------------------------------------------------------------------------
# Упражнение 1: Singleflight
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestFlightStats:
    def test_properties(self):
        stats = FlightStats(flights=1, joined=3)
        assert stats.requests == 4
        assert stats.coalesced_share == pytest.approx(0.75)
        assert FlightStats().coalesced_share == 0.0


@pytest.mark.unit
class TestSingleflight:
    def test_one_generation_for_many_callers(self):
        gen = Generator(delay_s=2.0)

        async def scenario():
            sf = Singleflight()
            results = await asyncio.gather(*(sf.do("k", gen) for _ in range(50)))
            return sf, results

        sf, results = run_virtual(scenario())
        assert gen.started == 1
        assert [r.value for r in results] == ["ответ"] * 50
        assert sum(r.leader for r in results) == 1
        assert sf.stats.flights == 1
        assert sf.stats.joined == 49
        assert sf.stats.peak_group == 50
        assert sf.inflight == 0

    def test_first_caller_is_leader(self):
        gen = Generator()

        async def scenario():
            sf = Singleflight()
            first = asyncio.ensure_future(sf.do("k", gen))
            await asyncio.sleep(0.5)
            second = await asyncio.gather(sf.do("k", gen), first)
            return second

        (late, early) = run_virtual(scenario())
        assert early.leader is True
        assert late.leader is False
        assert gen.started == 1

    def test_different_keys_are_independent(self):
        gen = Generator()

        async def scenario():
            sf = Singleflight()
            await asyncio.gather(sf.do("a", gen), sf.do("b", gen), sf.do("a", gen))
            return sf

        sf = run_virtual(scenario())
        assert gen.started == 2
        assert sf.stats.flights == 2

    def test_key_is_released_after_completion(self):
        gen = Generator(delay_s=1.0)

        async def scenario():
            sf = Singleflight()
            await sf.do("k", gen)
            assert sf.inflight == 0
            await sf.do("k", gen)
            return sf

        sf = run_virtual(scenario())
        assert gen.started == 2
        assert sf.stats.flights == 2
        assert sf.stats.joined == 0

    def test_waiters_counter(self):
        gen = Generator(delay_s=5.0)

        async def scenario():
            sf = Singleflight()
            tasks = [asyncio.ensure_future(sf.do("k", gen)) for _ in range(3)]
            await asyncio.sleep(1.0)
            seen = (sf.waiters("k"), sf.inflight, sf.waiters("other"))
            await asyncio.gather(*tasks)
            return seen, sf.waiters("k")

        seen, after = run_virtual(scenario())
        assert seen == (3, 1, 0)
        assert after == 0

    def test_error_reaches_everyone_and_is_not_cached(self):
        boom = RuntimeError("backend down")
        gen = Generator(delay_s=1.0, error=boom)

        async def scenario():
            sf = Singleflight()
            results = await asyncio.gather(*(sf.do("k", gen) for _ in range(5)), return_exceptions=True)
            assert sf.inflight == 0
            gen.error = None
            retry = await sf.do("k", gen)
            return sf, results, retry

        sf, results, retry = run_virtual(scenario())
        assert all(r is boom for r in results)
        assert gen.started == 2   # одна упавшая генерация и один повтор
        assert retry.value == "ответ"
        assert sf.stats.errors == 1

    def test_leader_cancel_does_not_break_followers(self):
        gen = Generator(delay_s=4.0)

        async def scenario():
            sf = Singleflight()
            leader = asyncio.ensure_future(sf.do("k", gen))
            await asyncio.sleep(0.1)
            follower = asyncio.ensure_future(sf.do("k", gen))
            await asyncio.sleep(1.0)
            leader.cancel()
            leader_outcome = await asyncio.gather(leader, return_exceptions=True)
            result = await follower
            return sf, leader_outcome[0], result

        sf, leader_outcome, result = run_virtual(scenario())
        assert isinstance(leader_outcome, asyncio.CancelledError)
        assert result.value == "ответ"
        assert result.leader is False
        assert gen.started == 1
        assert gen.cancelled == 0
        assert gen.finished == 1
        assert sf.stats.abandoned == 0

    def test_cancel_of_last_waiter_cancels_generation(self):
        gen = Generator(delay_s=30.0)

        async def scenario():
            sf = Singleflight()
            a = asyncio.ensure_future(sf.do("k", gen))
            b = asyncio.ensure_future(sf.do("k", gen))
            await asyncio.sleep(1.0)
            a.cancel()
            await asyncio.gather(a, return_exceptions=True)
            await asyncio.sleep(1.0)
            alive_after_one = gen.cancelled == 0 and sf.inflight == 1
            b.cancel()
            await asyncio.gather(b, return_exceptions=True)
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            return sf, alive_after_one

        sf, alive_after_one = run_virtual(scenario())
        assert alive_after_one is True
        assert gen.cancelled == 1
        assert gen.finished == 0
        assert sf.inflight == 0
        assert sf.stats.abandoned == 1

    def test_new_call_after_abandon_starts_fresh_generation(self):
        gen = Generator(delay_s=10.0)

        async def scenario():
            sf = Singleflight()
            first = asyncio.ensure_future(sf.do("k", gen))
            await asyncio.sleep(1.0)
            first.cancel()
            await asyncio.gather(first, return_exceptions=True)
            result = await sf.do("k", gen)
            return result

        result = run_virtual(scenario())
        assert result.leader is True
        assert gen.started == 2
        assert gen.cancelled == 1
        assert gen.finished == 1

    def test_internal_cancellation_raises_flight_aborted(self):
        async def self_cancelling():
            await asyncio.sleep(1.0)
            raise asyncio.CancelledError()

        async def scenario():
            sf = Singleflight()
            return await asyncio.gather(sf.do("k", self_cancelling), sf.do("k", self_cancelling), return_exceptions=True)

        results = run_virtual(scenario())
        assert all(isinstance(r, FlightAborted) for r in results)


# ---------------------------------------------------------------------------
# Упражнение 2: Broadcast и StreamCoalescer
# ---------------------------------------------------------------------------


async def collect(aiter):
    return [item async for item in aiter]


@pytest.mark.unit
class TestBroadcast:
    def test_every_subscriber_gets_every_token(self):
        async def scenario():
            b = Broadcast(token_source(["a", "b", "c"]))
            b.start()
            return await asyncio.gather(collect(b.subscribe()), collect(b.subscribe()))

        first, second = run_virtual(scenario())
        assert first == second == ["a", "b", "c"]

    def test_late_subscriber_replays_from_start(self):
        async def scenario():
            b = Broadcast(token_source(["a", "b", "c", "d"], delay_s=1.0))
            b.start()
            early = asyncio.ensure_future(collect(b.subscribe()))
            await asyncio.sleep(2.5)   # к этому моменту уже пришли «a» и «b»
            buffered_at_join = b.buffered
            late = await collect(b.subscribe())
            return await early, late, buffered_at_join

        early, late, buffered = run_virtual(scenario())
        assert buffered == 2
        assert early == late == ["a", "b", "c", "d"]

    def test_source_is_read_once(self):
        calls = []

        async def source():
            calls.append(1)
            for tok in "xyz":
                await asyncio.sleep(0.5)
                yield tok

        async def scenario():
            b = Broadcast(source())
            b.start()
            return await asyncio.gather(*(collect(b.subscribe()) for _ in range(10)))

        results = run_virtual(scenario())
        assert len(calls) == 1
        assert all(r == ["x", "y", "z"] for r in results)

    def test_subscribers_counter(self):
        async def scenario():
            b = Broadcast(token_source(["a", "b"], delay_s=1.0))
            b.start()
            tasks = [asyncio.ensure_future(collect(b.subscribe())) for _ in range(3)]
            await asyncio.sleep(0.5)
            seen = (b.subscribers, b.peak_subscribers)
            await asyncio.gather(*tasks)
            return seen, b.subscribers, b.finished

        seen, after, finished = run_virtual(scenario())
        assert seen == (3, 3)
        assert after == 0
        assert finished is True

    def test_source_error_after_partial_tokens(self):
        async def scenario():
            b = Broadcast(token_source(["a", "b", "c"], fail_after=2))
            b.start()
            got = []

            async def consume():
                try:
                    async for tok in b.subscribe():
                        got.append(tok)
                except RuntimeError as exc:
                    return str(exc)

            return got, await asyncio.gather(consume(), consume())

        got, errors = run_virtual(scenario())
        assert errors == ["backend failed", "backend failed"]
        assert got == ["a", "a", "b", "b"] or sorted(got) == ["a", "a", "b", "b"]

    def test_last_subscriber_leaving_cancels_source(self):
        log = []

        async def scenario():
            b = Broadcast(token_source(list("abcdefgh"), delay_s=1.0, log=log))
            b.start()

            async def take_two():
                out = []
                async for tok in b.subscribe():
                    out.append(tok)
                    if len(out) == 2:
                        break
                return out

            out = await take_two()
            await asyncio.sleep(0.1)
            await asyncio.sleep(0.1)
            return b, out

        b, out = run_virtual(scenario())
        assert out == ["a", "b"]
        assert log == ["closed"]
        assert b.finished is True
        assert b.buffered < 8   # источник не дочитывали «в пустоту»

    def test_source_survives_while_someone_listens(self):
        async def scenario():
            b = Broadcast(token_source(list("abcd"), delay_s=1.0))
            b.start()

            async def quit_early():
                async for _tok in b.subscribe():
                    break

            stayer = asyncio.ensure_future(collect(b.subscribe()))
            await asyncio.sleep(0.1)
            await quit_early()
            return await stayer

        assert run_virtual(scenario()) == list("abcd")

    def test_cancelled_source_signals_late_subscribers(self):
        async def scenario():
            b = Broadcast(token_source(list("abcd"), delay_s=1.0))
            b.start()
            await asyncio.sleep(1.5)
            b.cancel()
            await asyncio.sleep(0.1)
            got = []
            with pytest.raises(BroadcastAborted):
                async for tok in b.subscribe():
                    got.append(tok)
            return got

        assert run_virtual(scenario()) == ["a"]


@pytest.mark.unit
class TestStreamCoalescer:
    def test_one_source_for_many_streams(self):
        started = []

        def factory():
            started.append(1)
            return token_source(["Возврат ", "оформляется ", "в течение 14 дней"], delay_s=1.0)

        async def scenario():
            sc = StreamCoalescer()
            results = await asyncio.gather(*(collect(sc.stream("k", factory)) for _ in range(20)))
            return sc, results

        sc, results = run_virtual(scenario())
        assert len(started) == 1
        assert all(r == ["Возврат ", "оформляется ", "в течение 14 дней"] for r in results)
        assert sc.stats.streams == 1
        assert sc.stats.joined == 19
        assert sc.stats.abandoned == 0
        assert sc.inflight == 0

    def test_joiner_gets_tokens_from_the_beginning(self):
        def factory():
            return token_source(["a", "b", "c", "d"], delay_s=1.0)

        async def scenario():
            sc = StreamCoalescer()
            early = asyncio.ensure_future(collect(sc.stream("k", factory)))
            await asyncio.sleep(2.5)
            late = await collect(sc.stream("k", factory))
            return await early, late

        early, late = run_virtual(scenario())
        assert early == late == ["a", "b", "c", "d"]

    def test_different_keys_do_not_share(self):
        started = []

        def factory_for(name):
            def factory():
                started.append(name)
                return token_source([name], delay_s=1.0)
            return factory

        async def scenario():
            sc = StreamCoalescer()
            return await asyncio.gather(
                collect(sc.stream("a", factory_for("A"))),
                collect(sc.stream("b", factory_for("B"))),
            )

        assert run_virtual(scenario()) == [["A"], ["B"]]
        assert sorted(started) == ["A", "B"]

    def test_new_stream_after_finish_starts_new_source(self):
        started = []

        def factory():
            started.append(1)
            return token_source(["x"], delay_s=1.0)

        async def scenario():
            sc = StreamCoalescer()
            await collect(sc.stream("k", factory))
            await collect(sc.stream("k", factory))
            return sc

        sc = run_virtual(scenario())
        assert len(started) == 2
        assert sc.stats.streams == 2
        assert sc.stats.joined == 0

    def test_all_clients_leave_source_is_cancelled(self):
        log = []

        def factory():
            return token_source(list("abcdefghij"), delay_s=1.0, log=log)

        async def scenario():
            sc = StreamCoalescer()

            async def leave_after(n):
                seen = 0
                async for _tok in sc.stream("k", factory):
                    seen += 1
                    if seen == n:
                        break

            await asyncio.gather(leave_after(2), leave_after(3))
            await asyncio.sleep(0.1)
            await asyncio.sleep(0.1)
            return sc

        sc = run_virtual(scenario())
        assert log == ["closed"]
        assert sc.stats.abandoned == 1
        assert sc.inflight == 0

    def test_error_reaches_all_clients_and_key_is_freed(self):
        def factory():
            return token_source(["a", "b"], fail_after=1, delay_s=1.0)

        async def scenario():
            sc = StreamCoalescer()

            async def consume():
                got = []
                try:
                    async for tok in sc.stream("k", factory):
                        got.append(tok)
                except RuntimeError:
                    got.append("ERR")
                return got

            results = await asyncio.gather(consume(), consume())
            return sc, results

        sc, results = run_virtual(scenario())
        assert results == [["a", "ERR"], ["a", "ERR"]]
        assert sc.inflight == 0


# ---------------------------------------------------------------------------
# Упражнение 2: handle_request и симуляция всплеска
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestSurge:
    STORY = dict(requests=3000, distinct_questions=1, arrival_window_s=1.0, gen_s=2.0, fleet_slots=24)

    def test_without_coalescing_every_request_generates(self):
        report = simulate_surge(SurgeConfig(**self.STORY), coalesce=False)
        assert report.generations == 3000
        assert report.outcomes == {OUTCOME_GENERATED: 3000}
        assert report.peak_concurrent_generations == 24
        # 3000 генераций / (24 слота / 2 с) = 250 с: «4 минуты насыщения» из истории урока
        assert report.latency_max_s == pytest.approx(250.0, abs=1.0)
        assert report.makespan_s == pytest.approx(250.0, abs=1.0)

    def test_with_coalescing_one_generation(self):
        report = simulate_surge(SurgeConfig(**self.STORY), coalesce=True)
        assert report.generations == 1
        assert report.outcomes == {OUTCOME_LED: 1, OUTCOME_JOINED: 2999}
        assert report.latency_max_s <= 2.0 + 1e-9
        assert report.latency_p95_s <= 2.0 + 1e-9
        assert report.peak_concurrent_generations == 1

    def test_requests_after_the_first_answer_hit_cache(self):
        cfg = SurgeConfig(requests=300, arrival_window_s=10.0, gen_s=2.0, fleet_slots=24)
        report = simulate_surge(cfg, coalesce=True)
        assert report.generations == 1
        assert report.outcomes[OUTCOME_LED] == 1
        assert report.outcomes[OUTCOME_HIT] == 300 - 1 - report.outcomes[OUTCOME_JOINED]
        assert report.outcomes[OUTCOME_HIT] > 200

    def test_distinct_questions_each_generate_once(self):
        cfg = SurgeConfig(requests=600, distinct_questions=6, arrival_window_s=1.0, gen_s=2.0, fleet_slots=24)
        assert simulate_surge(cfg, coalesce=True).generations == 6
        assert simulate_surge(cfg, coalesce=False).generations == 600

    def test_warm_cache_has_no_generations(self):
        cfg = SurgeConfig(requests=500, distinct_questions=5, arrival_window_s=5.0, warm=True)
        report = simulate_surge(cfg, coalesce=True)
        assert report.generations == 0
        assert report.outcomes == {OUTCOME_HIT: 500}
        assert report.latency_max_s == 0.0

    def test_report_is_deterministic(self):
        cfg = SurgeConfig(requests=400, distinct_questions=4, arrival_window_s=2.0, ttl_jitter=0.2, seed=3)
        assert simulate_surge(cfg) == simulate_surge(cfg)

    def test_generations_per_request(self):
        report = simulate_surge(SurgeConfig(**self.STORY), coalesce=True)
        assert report.generations_per_request == pytest.approx(1 / 3000)


@pytest.mark.unit
class TestTtlStampede:
    BASE = dict(
        requests=50 * 100,
        distinct_questions=50,
        arrival_window_s=200.0,   # каждый из 50 ключей спрашивают раз в 2 секунды
        gen_s=5.0,
        fleet_slots=100,
        ttl_s=100.0,
        warm=True,
    )

    def test_equal_ttl_regenerates_all_keys_at_once(self):
        report = simulate_surge(SurgeConfig(**self.BASE, ttl_jitter=0.0), coalesce=True)
        assert report.generations == 50           # по одной на ключ, coalescing схлопнул повторы
        assert report.peak_concurrent_generations == 50

    def test_jitter_spreads_regeneration(self):
        flat = simulate_surge(SurgeConfig(**self.BASE, ttl_jitter=0.0), coalesce=True)
        spread = simulate_surge(SurgeConfig(**self.BASE, ttl_jitter=0.2, seed=1), coalesce=True)
        assert spread.peak_concurrent_generations < flat.peak_concurrent_generations / 2
        assert spread.peak_concurrent_generations <= 20
        assert spread.latency_max_s <= flat.latency_max_s

    def test_coalescing_still_needed_with_jitter(self):
        spread = SurgeConfig(**self.BASE, ttl_jitter=0.2, seed=1)
        with_sf = simulate_surge(spread, coalesce=True)
        without_sf = simulate_surge(spread, coalesce=False)
        assert without_sf.generations > 2 * with_sf.generations


@pytest.mark.integration
class TestIntegration:
    def test_real_cache_backend(self):
        pytest.skip("Требуется запущенный Redis: запускать вручную")
