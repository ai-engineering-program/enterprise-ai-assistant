"""Тесты фейкового LLM-провайдера с программируемыми отказами (курс 9, урок 1.2)."""

import asyncio

import pytest

from app.reliability.faults import (
    DEFAULT_RESPONSE,
    HANG_S,
    OUTCOME_CANCELLED,
    OUTCOME_CLOSED,
    OUTCOME_CUT,
    OUTCOME_EMPTY,
    OUTCOME_ERROR,
    OUTCOME_OK,
    Always,
    ByCall,
    ByProbability,
    ByTime,
    Delay,
    Empty,
    Error,
    FakeProvider,
    Hang,
    Ok,
    ProviderFault,
    StreamCut,
    StreamStall,
    as_schedule,
    bad_request,
    connection_dropped,
    context_length_exceeded,
    count_tokens,
    overloaded,
    rate_limited,
    server_error,
    split_tokens,
    unauthorized,
    unavailable,
)
from app.reliability.vtime import now, run_virtual
from app.routing.fallback import ProviderError

N_TOKENS = len(DEFAULT_RESPONSE.split())  # 10 слов


async def collect(agen):
    """Прочитать стрим целиком: (токены, моменты их прихода по виртуальным часам)."""
    tokens, times = [], []
    async for piece in agen:
        tokens.append(piece)
        times.append(now())
    return tokens, times


# ---------------------------------------------------------------- ошибки провайдера


@pytest.mark.unit
class TestProviderFault:
    def test_is_provider_error_with_fields(self):
        err = ProviderFault("слишком много запросов", status=429, retry_after_s=2.5, provider="p1", call_no=3)
        assert isinstance(err, ProviderError)
        assert err.status == 429
        assert err.retry_after_s == 2.5
        assert err.kind is None
        assert (err.provider, err.call_no) == ("p1", 3)
        assert str(err) == "слишком много запросов"

    def test_fields_do_not_depend_on_base_class_init(self):
        err = ProviderFault(status=503, kind="connection", partial_text="Возврат ", tokens_emitted=1)
        assert err.status == 503 and err.kind == "connection"
        assert err.partial_text == "Возврат " and err.tokens_emitted == 1

    def test_default_message_mentions_status_or_kind(self):
        assert "429" in str(ProviderFault(status=429))
        assert "connection" in str(ProviderFault(kind="connection"))

    def test_headers_retry_after(self):
        assert ProviderFault(status=429, retry_after_s=2.0).headers == {"retry-after": "2"}
        assert ProviderFault(status=429, retry_after_s=0.5).headers == {"retry-after": "0.5"}
        assert ProviderFault(status=500).headers == {}


@pytest.mark.unit
class TestFaultValidation:
    @pytest.mark.parametrize(
        "make",
        [
            lambda: Delay(-1),
            lambda: Delay(float("nan")),
            lambda: Error(status=99),
            lambda: Error(status=600),
            lambda: Error(retry_after_s=-1),
            lambda: Error(after_s=-0.1),
            lambda: StreamCut(-1),
            lambda: StreamStall(-1, 1.0),
            lambda: StreamStall(1, -1.0),
            lambda: Empty(-1),
        ],
    )
    def test_invalid_values_rejected(self, make):
        with pytest.raises(ValueError):
            make()

    def test_valid_values_and_names(self):
        assert Error(status=None, kind="connection").status is None
        assert StreamCut(0).after_tokens == 0
        names = {f.name for f in (Ok(), Delay(1), Error(), Hang(), StreamCut(1), StreamStall(1, 1), Empty())}
        assert names == {"ok", "delay", "error", "hang", "stream_cut", "stream_stall", "empty"}

    def test_faults_are_immutable_and_comparable(self):
        assert Delay(3) == Delay(3)
        with pytest.raises(Exception):
            Delay(3).seconds = 1  # type: ignore[misc]

    @pytest.mark.parametrize(
        "fault,status,retry",
        [
            (rate_limited(2.0), 429, 2.0),
            (overloaded(), 529, None),
            (unavailable(5.0), 503, 5.0),
            (server_error(after_s=50), 500, None),
            (bad_request(), 400, None),
            (unauthorized(), 401, None),
        ],
    )
    def test_factories(self, fault, status, retry):
        assert isinstance(fault, Error)
        assert (fault.status, fault.retry_after_s) == (status, retry)

    def test_factories_with_kind(self):
        assert context_length_exceeded().kind == "context_length"
        dropped = connection_dropped()
        assert dropped.status is None and dropped.kind == "connection"


# ---------------------------------------------------------------- токены


@pytest.mark.unit
def test_split_tokens_roundtrip():
    text = "Возврат  оформлен\nв течение пяти дней "
    pieces = split_tokens(text)
    assert "".join(pieces) == text
    assert len(pieces) == count_tokens(text) == 6
    assert split_tokens("") == [] and count_tokens("   ") == 0


# ---------------------------------------------------------------- расписания


@pytest.mark.unit
class TestSchedules:
    def test_always(self):
        sched = Always(Delay(2))
        assert sched.fault_for(1, 0.0) == Delay(2) == sched.fault_for(99, 5.0)
        assert Always().fault_for(1, 0.0) == Ok()

    def test_by_call_exact_range_default(self):
        sched = ByCall({1: rate_limited(), range(3, 5): server_error()}, default=Delay(1))
        assert sched.fault_for(1, 0.0) == rate_limited()
        assert sched.fault_for(2, 0.0) == Delay(1)
        assert sched.fault_for(3, 0.0) == server_error()
        assert sched.fault_for(4, 0.0) == server_error()
        assert sched.fault_for(5, 0.0) == Delay(1)

    def test_by_call_default_is_ok(self):
        assert ByCall({}).fault_for(7, 0.0) == Ok()

    def test_by_call_rejects_bad_keys(self):
        with pytest.raises(ValueError):
            ByCall({0: Ok()})
        with pytest.raises(TypeError):
            ByCall({"a": Ok()})  # type: ignore[dict-item]

    def test_by_call_sequence(self):
        sched = ByCall.sequence([rate_limited(), rate_limited(), Delay(1)], then=Empty())
        got = [sched.fault_for(n, 0.0) for n in range(1, 6)]
        assert got == [rate_limited(), rate_limited(), Delay(1), Empty(), Empty()]
        assert ByCall.sequence([server_error()]).fault_for(2, 0.0) == Ok()

    def test_probability_is_deterministic_and_order_independent(self):
        a = ByProbability([(server_error(), 0.3)], seed=42)
        b = ByProbability([(server_error(), 0.3)], seed=42)
        forward = [a.fault_for(n, 0.0) for n in range(1, 101)]
        backward = [b.fault_for(n, 0.0) for n in range(100, 0, -1)][::-1]
        assert forward == backward
        again = [a.fault_for(n, 0.0) for n in range(1, 101)]
        assert forward == again

    def test_probability_depends_on_seed(self):
        a = [ByProbability([(server_error(), 0.5)], seed=1).fault_for(n, 0.0) for n in range(1, 60)]
        b = [ByProbability([(server_error(), 0.5)], seed=2).fault_for(n, 0.0) for n in range(1, 60)]
        assert a != b

    def test_probability_rate_close_to_target(self):
        sched = ByProbability([(server_error(), 0.2), (Delay(3), 0.1)], seed=7)
        faults = [sched.fault_for(n, 0.0) for n in range(1, 2001)]
        errors = sum(f == server_error() for f in faults) / 2000
        delays = sum(f == Delay(3) for f in faults) / 2000
        assert 0.16 < errors < 0.24
        assert 0.07 < delays < 0.13

    def test_probability_edges(self):
        never = ByProbability([(server_error(), 0.0)], seed=1)
        always = ByProbability([(server_error(), 1.0)], seed=1)
        assert all(never.fault_for(n, 0.0) == Ok() for n in range(1, 50))
        assert all(always.fault_for(n, 0.0) == server_error() for n in range(1, 50))
        assert ByProbability([(server_error(), 0.0)], default=Empty()).fault_for(1, 0.0) == Empty()

    @pytest.mark.parametrize("rules", [[(Ok(), -0.1)], [(Ok(), 1.5)], [(Ok(), 0.7), (Delay(1), 0.7)]])
    def test_probability_invalid(self, rules):
        with pytest.raises(ValueError):
            ByProbability(rules)

    def test_by_time_windows(self):
        sched = ByTime([(10.0, 20.0, unavailable())], default=Ok())
        assert sched.fault_for(1, 9.99) == Ok()
        assert sched.fault_for(2, 10.0) == unavailable()
        assert sched.fault_for(3, 19.99) == unavailable()
        assert sched.fault_for(4, 20.0) == Ok()
        with pytest.raises(ValueError):
            ByTime([(5.0, 5.0, Ok())])

    def test_as_schedule(self):
        assert as_schedule(None).fault_for(1, 0.0) == Ok()
        assert as_schedule(Delay(1)).fault_for(5, 0.0) == Delay(1)
        seq = as_schedule([rate_limited(), Ok()])
        assert seq.fault_for(1, 0.0) == rate_limited() and seq.fault_for(3, 0.0) == Ok()
        custom = Always(Hang())
        assert as_schedule(custom) is custom
        with pytest.raises(TypeError):
            as_schedule(42)  # type: ignore[arg-type]


# ---------------------------------------------------------------- generate


@pytest.mark.unit
class TestGenerate:
    def test_ok_response(self):
        provider = FakeProvider(name="p", model="m1")

        async def scenario():
            return await provider.generate("Как оформить возврат заказа?")

        result = run_virtual(scenario())
        assert result.text == DEFAULT_RESPONSE
        assert result.model == "m1" and result.finish_reason == "stop" and result.call_no == 1
        assert result.usage.prompt_tokens == 4
        assert result.usage.completion_tokens == N_TOKENS
        assert result.usage.total_tokens == 4 + N_TOKENS

    def test_custom_response_callable_and_max_tokens(self):
        provider = FakeProvider(response=lambda prompt: f"эхо {prompt} один два три")

        async def scenario():
            full = await provider.generate("привет")
            short = await provider.generate("привет", max_tokens=2)
            return full, short

        full, short = run_virtual(scenario())
        assert full.text == "эхо привет один два три"
        assert short.text == "эхо привет " and short.finish_reason == "length"
        assert short.usage.completion_tokens == 2

    def test_delay_takes_virtual_time(self):
        provider = FakeProvider(Delay(35))

        async def scenario():
            result = await provider.generate("q")
            return result, now()

        result, finished = run_virtual(scenario())
        assert finished == 35.0
        assert result.text == DEFAULT_RESPONSE

    def test_error_with_status_and_retry_after(self):
        provider = FakeProvider(rate_limited(retry_after_s=2.0))

        async def scenario():
            with pytest.raises(ProviderFault) as info:
                await provider.generate("q")
            return info.value, now()

        err, finished = run_virtual(scenario())
        assert isinstance(err, ProviderError)
        assert err.status == 429 and err.retry_after_s == 2.0
        assert err.headers == {"retry-after": "2"}
        assert err.call_no == 1 and err.fault == "error"
        assert finished == 0.0
        record = provider.calls[0]
        assert record.outcome == OUTCOME_ERROR and record.status == 429

    def test_slow_error_takes_time_before_raising(self):
        provider = FakeProvider(server_error(after_s=50))

        async def scenario():
            with pytest.raises(ProviderFault) as info:
                await provider.generate("q")
            return info.value.status, now()

        assert run_virtual(scenario()) == (500, 50.0)
        assert provider.calls[0].duration_s == 50.0

    def test_connection_error_has_no_status(self):
        provider = FakeProvider(connection_dropped())

        async def scenario():
            with pytest.raises(ProviderFault) as info:
                await provider.generate("q")
            return info.value

        err = run_virtual(scenario())
        assert err.status is None and err.kind == "connection"

    def test_hang_is_cancelled_by_client_timeout(self):
        provider = FakeProvider(Hang())

        async def scenario():
            with pytest.raises(TimeoutError):
                async with asyncio.timeout(10):
                    await provider.generate("q")
            return now()

        assert run_virtual(scenario()) == 10.0
        record = provider.calls[0]
        assert record.outcome == OUTCOME_CANCELLED and record.fault == "hang"
        assert record.duration_s == 10.0
        assert provider.in_flight == 0

    def test_hang_constant_is_huge(self):
        assert HANG_S >= 1.0e6

    def test_empty_response(self):
        provider = FakeProvider(Empty(after_s=1.5))

        async def scenario():
            result = await provider.generate("Как оформить возврат?")
            return result, now()

        result, finished = run_virtual(scenario())
        assert result.text == "" and result.usage.completion_tokens == 0
        assert result.usage.prompt_tokens == 3
        assert finished == 1.5
        assert provider.calls[0].outcome == OUTCOME_EMPTY

    def test_stream_cut_in_non_streaming_call_loses_response(self):
        provider = FakeProvider(StreamCut(after_tokens=3))

        async def scenario():
            with pytest.raises(ProviderFault) as info:
                await provider.generate("q")
            return info.value

        err = run_virtual(scenario())
        assert err.kind == "connection" and err.tokens_emitted == 3
        assert err.partial_text == "".join(split_tokens(DEFAULT_RESPONSE)[:3])
        assert provider.calls[0].outcome == OUTCOME_CUT

    def test_stream_faults_beyond_response_do_not_trigger(self):
        provider = FakeProvider(StreamCut(after_tokens=N_TOKENS))

        async def scenario():
            return await provider.generate("q")

        assert run_virtual(scenario()).text == DEFAULT_RESPONSE


# ---------------------------------------------------------------- stream


@pytest.mark.unit
class TestStream:
    def test_ok_stream_yields_all_tokens(self):
        provider = FakeProvider()

        async def scenario():
            return await collect(provider.stream("q"))

        tokens, times = run_virtual(scenario())
        assert "".join(tokens) == DEFAULT_RESPONSE
        assert len(tokens) == N_TOKENS
        assert set(times) == {0.0}
        record = provider.calls[0]
        assert (record.method, record.outcome, record.tokens_emitted) == ("stream", OUTCOME_OK, N_TOKENS)

    def test_token_interval_and_ttft_delay(self):
        provider = FakeProvider(Delay(2.0), token_interval_s=0.5)

        async def scenario():
            return await collect(provider.stream("q"))

        _, times = run_virtual(scenario())
        assert times[0] == 2.0
        assert times[1] == 2.5
        assert times[-1] == 2.0 + 0.5 * (N_TOKENS - 1)

    def test_cut_after_n_tokens(self):
        provider = FakeProvider(StreamCut(after_tokens=4))

        async def scenario():
            got = []
            with pytest.raises(ProviderFault) as info:
                async for piece in provider.stream("q"):
                    got.append(piece)
            return got, info.value

        got, err = run_virtual(scenario())
        assert len(got) == 4
        assert err.partial_text == "".join(got) and err.tokens_emitted == 4
        assert err.kind == "connection" and err.fault == "stream_cut"
        record = provider.calls[0]
        assert record.outcome == OUTCOME_CUT and record.tokens_emitted == 4

    def test_cut_before_first_token(self):
        provider = FakeProvider(StreamCut(after_tokens=0))

        async def scenario():
            got = []
            with pytest.raises(ProviderFault) as info:
                async for piece in provider.stream("q"):
                    got.append(piece)
            return got, info.value.tokens_emitted

        assert run_virtual(scenario()) == ([], 0)

    def test_stall_pauses_once_between_tokens(self):
        provider = FakeProvider(StreamStall(after_tokens=3, pause_s=20.0), token_interval_s=0.1)

        async def scenario():
            return await collect(provider.stream("q"))

        tokens, times = run_virtual(scenario())
        assert "".join(tokens) == DEFAULT_RESPONSE
        gaps = [round(b - a, 6) for a, b in zip(times, times[1:])]
        assert gaps[2] == 20.1  # пауза между 3-м и 4-м токеном
        assert all(g == 0.1 for i, g in enumerate(gaps) if i != 2)

    def test_stall_forever_is_caught_by_idle_timeout(self):
        provider = FakeProvider(StreamStall(after_tokens=2))

        async def scenario():
            got = []
            iterator = provider.stream("q").__aiter__()
            try:
                while True:
                    async with asyncio.timeout(5):
                        got.append(await iterator.__anext__())
            except TimeoutError:
                return got, now()

        got, finished = run_virtual(scenario())
        assert len(got) == 2
        assert finished == 5.0
        assert provider.calls[0].outcome == OUTCOME_CANCELLED

    def test_hang_before_first_token(self):
        provider = FakeProvider(Hang())

        async def scenario():
            with pytest.raises(TimeoutError):
                async with asyncio.timeout(3):
                    await collect(provider.stream("q"))
            return now()

        assert run_virtual(scenario()) == 3.0
        assert provider.calls[0].outcome == OUTCOME_CANCELLED

    def test_error_before_first_token(self):
        provider = FakeProvider(overloaded())

        async def scenario():
            got = []
            with pytest.raises(ProviderFault) as info:
                async for piece in provider.stream("q"):
                    got.append(piece)
            return got, info.value.status

        assert run_virtual(scenario()) == ([], 529)

    def test_empty_stream(self):
        provider = FakeProvider(Empty())

        async def scenario():
            return await collect(provider.stream("q"))

        tokens, _ = run_virtual(scenario())
        assert tokens == []
        assert provider.calls[0].outcome == OUTCOME_EMPTY

    def test_closing_stream_early_is_journaled(self):
        provider = FakeProvider()

        async def scenario():
            agen = provider.stream("q")
            first = await agen.__anext__()
            await agen.aclose()
            return first

        assert run_virtual(scenario()).strip() == "Возврат"
        record = provider.calls[0]
        assert record.outcome == OUTCOME_CLOSED and record.tokens_emitted == 1

    def test_stream_respects_max_tokens(self):
        provider = FakeProvider()

        async def scenario():
            return await collect(provider.stream("q", max_tokens=3))

        tokens, _ = run_virtual(scenario())
        assert len(tokens) == 3


# ---------------------------------------------------------------- журнал и расписание в провайдере


@pytest.mark.unit
class TestJournal:
    def test_schedule_by_call_number(self):
        provider = FakeProvider([rate_limited(1.0), rate_limited(1.0), Ok()])

        async def scenario():
            outcomes = []
            for _ in range(4):
                try:
                    await provider.generate("q")
                    outcomes.append("ok")
                except ProviderFault as err:
                    outcomes.append(err.status)
            return outcomes

        assert run_virtual(scenario()) == [429, 429, "ok", "ok"]
        assert [r.call_no for r in provider.calls] == [1, 2, 3, 4]
        assert [r.fault for r in provider.calls] == ["error", "error", "ok", "ok"]
        assert provider.call_count == 4

    def test_record_fields(self):
        provider = FakeProvider(Delay(4))

        async def scenario():
            await asyncio.sleep(10)
            await provider.generate("Где мой заказ?")

        run_virtual(scenario())
        record = provider.calls[0]
        assert record.prompt == "Где мой заказ?"
        assert record.method == "generate"
        assert (record.started_at, record.finished_at, record.duration_s) == (10.0, 14.0, 4.0)
        assert record.tokens_emitted == N_TOKENS and record.error == ""

    def test_in_flight_and_pending_record(self):
        provider = FakeProvider(Hang())

        async def scenario():
            tasks = [asyncio.create_task(provider.generate(f"q{i}")) for i in range(3)]
            await asyncio.sleep(1)
            seen = provider.in_flight
            pending = [r.outcome for r in provider.calls]
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            return seen, pending, provider.in_flight

        seen, pending, after = run_virtual(scenario())
        assert seen == 3 and after == 0
        assert pending == ["pending"] * 3
        assert [r.outcome for r in provider.calls] == [OUTCOME_CANCELLED] * 3

    def test_concurrent_calls_numbered_by_invocation_order(self):
        provider = FakeProvider(ByCall({1: Delay(5), 2: Delay(1)}))

        async def scenario():
            slow = asyncio.create_task(provider.generate("a"))
            fast = asyncio.create_task(provider.generate("b"))
            first = await asyncio.wait_for(fast, 10)
            second = await slow
            return first.call_no, second.call_no, now()

        assert run_virtual(scenario()) == (2, 1, 5.0)

    def test_calls_where_filters(self):
        provider = FakeProvider([server_error(), Ok(), server_error(), Empty()])

        async def scenario():
            for _ in range(4):
                try:
                    await provider.generate("q")
                except ProviderFault:
                    pass

        run_virtual(scenario())
        assert [r.call_no for r in provider.calls_where(fault="error")] == [1, 3]
        assert [r.call_no for r in provider.calls_where(outcome=OUTCOME_OK)] == [2]
        assert [r.call_no for r in provider.calls_where(fault="error", outcome=OUTCOME_ERROR)] == [1, 3]
        assert provider.calls_where(fault="hang") == []

    def test_reset_and_set_schedule(self):
        provider = FakeProvider(server_error())

        async def scenario():
            with pytest.raises(ProviderFault):
                await provider.generate("q")
            provider.reset()
            assert provider.call_count == 0 and provider.calls == ()
            provider.set_schedule(None)
            return await provider.generate("q")

        assert run_virtual(scenario()).call_no == 1

    def test_calls_is_a_snapshot(self):
        provider = FakeProvider()

        async def scenario():
            await provider.generate("q")
            snapshot = provider.calls
            await provider.generate("q")
            return snapshot

        assert len(run_virtual(scenario())) == 1

    def test_probability_schedule_is_reproducible_between_providers(self):
        def run(seed):
            provider = FakeProvider(ByProbability([(server_error(), 0.4)], seed=seed))

            async def scenario():
                for _ in range(30):
                    try:
                        await provider.generate("q")
                    except ProviderFault:
                        pass

            run_virtual(scenario())
            return [r.fault for r in provider.calls]

        assert run(11) == run(11)
        assert run(11) != run(12)
        assert "error" in run(11) and "ok" in run(11)

    def test_time_window_outage_and_recovery(self):
        provider = FakeProvider(ByTime([(10.0, 30.0, unavailable())]))

        async def scenario():
            outcomes = []
            for _ in range(5):
                try:
                    await provider.generate("q")
                    outcomes.append("ok")
                except ProviderFault as err:
                    outcomes.append(err.status)
                await asyncio.sleep(10)
            return outcomes

        assert run_virtual(scenario()) == ["ok", 503, 503, "ok", "ok"]

    def test_injected_clock_and_sleep(self):
        slept = []

        async def fake_sleep(seconds):
            slept.append(seconds)

        provider = FakeProvider(Delay(7), clock=lambda: 123.0, sleep=fake_sleep)

        async def scenario():
            await provider.generate("q")

        run_virtual(scenario())
        assert slept == [7]
        assert provider.calls[0].started_at == 123.0

    def test_invalid_token_interval(self):
        with pytest.raises(ValueError):
            FakeProvider(token_interval_s=-1)
