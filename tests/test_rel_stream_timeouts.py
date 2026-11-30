import asyncio
import dataclasses
import math
import random

import pytest

from app.reliability import deadline as deadline_mod
from app.reliability.faults import (
    DEFAULT_RESPONSE,
    ByCall,
    Delay,
    Empty,
    FakeProvider,
    Hang,
    StreamCut,
    StreamStall,
    server_error,
)
from app.reliability.stream_timeouts import (
    ACTION_ACCEPT,
    ACTION_FAIL,
    ACTION_FALLBACK,
    ACTION_PARTIAL,
    ACTION_RETRY,
    REASON_COMPLETE,
    REASON_DEADLINE,
    REASON_EMPTY,
    REASON_ERROR,
    REASON_STALL,
    REASON_TOTAL,
    REASON_TTFT,
    DEFAULT_LIMITS,
    Decision,
    PartialPolicy,
    StreamLimits,
    StreamResult,
    StreamUsageLedger,
    TokenPrice,
    choose_limits,
    decide,
    effective_limits,
    false_positive_share,
    guarded_stream,
    percentile,
    required_samples,
)
from app.reliability.vtime import run_virtual

LIMITS = StreamLimits(ttft_s=2.0, stall_s=1.0, total_s=60.0)


def words(n: int) -> str:
    return " ".join(f"w{i}" for i in range(n))


def result(tokens=0, reason=REASON_COMPLETE, error=None) -> StreamResult:
    return StreamResult(tuple(f"t{i} " for i in range(tokens)), reason, 1.0, error=error)


class StatusError(Exception):
    def __init__(self, status):
        super().__init__(f"HTTP {status}")
        self.status = status


# ---------------------------------------------------------------------------
# Задание 1: лимиты и обёртка над потоком
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestStreamLimits:
    def test_defaults_are_valid(self):
        assert DEFAULT_LIMITS.ttft_s < DEFAULT_LIMITS.stall_s < DEFAULT_LIMITS.total_s

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"ttft_s": 0},
            {"stall_s": -1.0},
            {"total_s": float("nan")},
            {"ttft_s": float("inf")},
            {"stall_s": True},
            {"ttft_s": 10.0, "total_s": 5.0},
        ],
    )
    def test_invalid_limits(self, kwargs):
        with pytest.raises(ValueError):
            StreamLimits(**kwargs)

    def test_frozen(self):
        with pytest.raises(dataclasses.FrozenInstanceError):
            LIMITS.ttft_s = 1.0  # type: ignore[misc]


@pytest.mark.unit
class TestEffectiveLimits:
    def test_no_deadline_returns_same_limits(self):
        assert effective_limits(LIMITS, None) == LIMITS

    def test_plenty_of_time_changes_nothing(self):
        assert effective_limits(LIMITS, 100.0) == LIMITS

    def test_every_limit_is_clipped_by_remaining(self):
        got = effective_limits(LIMITS, 1.5)
        assert got == StreamLimits(ttft_s=1.5, stall_s=1.0, total_s=1.5)

    @pytest.mark.parametrize("remaining", [0.0, -3.0, float("nan")])
    def test_no_time_is_an_error(self, remaining):
        with pytest.raises(ValueError):
            effective_limits(LIMITS, remaining)


@pytest.mark.unit
class TestGuardedStream:
    def test_healthy_stream(self):
        provider = FakeProvider(response=words(10), token_interval_s=0.1)

        async def main():
            return await guarded_stream(provider.stream("q"), LIMITS)

        res = run_virtual(main())
        assert res.complete and res.reason == REASON_COMPLETE
        assert res.delivered_tokens == 10
        assert res.text == words(10)
        assert res.ttft_s == pytest.approx(0.0)
        assert len(res.gaps_s) == 9
        assert all(g == pytest.approx(0.1) for g in res.gaps_s)
        assert res.max_gap_s == pytest.approx(0.1)
        assert res.elapsed_s == pytest.approx(0.9)
        assert res.error is None and not res.partial
        assert provider.calls[0].outcome == "ok"

    def test_ttft_timeout_when_first_token_is_late(self):
        provider = FakeProvider(Delay(5.0))

        async def main():
            return await guarded_stream(provider.stream("q"), LIMITS)

        res = run_virtual(main())
        assert res.reason == REASON_TTFT
        assert res.delivered_tokens == 0 and res.ttft_s is None
        assert res.elapsed_s == pytest.approx(2.0)
        assert res.limit_s == pytest.approx(2.0)
        assert provider.calls[0].outcome == "cancelled"

    def test_hang_before_first_token_is_ttft_timeout(self):
        provider = FakeProvider(Hang())
        res = run_virtual(guarded_stream(provider.stream("q"), LIMITS))
        assert res.reason == REASON_TTFT
        assert res.elapsed_s == pytest.approx(2.0)

    def test_slow_first_token_below_limit_is_fine(self):
        provider = FakeProvider(Delay(1.9), response=words(3))
        res = run_virtual(guarded_stream(provider.stream("q"), LIMITS))
        assert res.complete
        assert res.ttft_s == pytest.approx(1.9)

    def test_stall_after_first_tokens_keeps_partial_text(self):
        provider = FakeProvider(StreamStall(after_tokens=3), response=words(10), token_interval_s=0.1)
        res = run_virtual(guarded_stream(provider.stream("q"), LIMITS))
        assert res.reason == REASON_STALL
        assert res.partial and not res.complete
        assert res.delivered_tokens == 3
        assert res.text == "w0 w1 w2 "
        assert res.elapsed_s == pytest.approx(1.2)
        assert res.limit_s == pytest.approx(1.0)
        assert provider.calls[0].outcome == "cancelled"

    def test_slow_drip_is_caught_only_by_total_limit(self):
        # токен раз в секунду: stall (2 с) не срабатывает никогда, общий лимит — срабатывает
        limits = StreamLimits(ttft_s=2.0, stall_s=2.0, total_s=5.5)
        provider = FakeProvider(response=words(20), token_interval_s=1.0)
        res = run_virtual(guarded_stream(provider.stream("q"), limits))
        assert res.reason == REASON_TOTAL
        assert res.delivered_tokens == 6          # моменты 0, 1, 2, 3, 4, 5
        assert res.elapsed_s == pytest.approx(5.5)
        assert res.limit_s == pytest.approx(0.5)  # на последнее ожидание осталось только 0.5 с
        assert res.max_gap_s == pytest.approx(1.0)

    def test_total_limit_counts_time_before_first_token(self):
        limits = StreamLimits(ttft_s=3.2, stall_s=3.0, total_s=3.5)
        provider = FakeProvider(Delay(3.0), response=words(20), token_interval_s=1.0)
        res = run_virtual(guarded_stream(provider.stream("q"), limits))
        assert res.reason == REASON_TOTAL
        assert res.delivered_tokens == 1
        assert res.elapsed_s == pytest.approx(3.5)

    def test_stream_cut_is_reported_not_raised(self):
        provider = FakeProvider(StreamCut(after_tokens=4), response=words(10))
        res = run_virtual(guarded_stream(provider.stream("q"), LIMITS))
        assert res.reason == REASON_ERROR
        assert res.delivered_tokens == 4
        assert res.partial
        assert getattr(res.error, "kind", None) == "connection"
        assert provider.calls[0].outcome == "cut"

    def test_error_before_first_token(self):
        provider = FakeProvider(server_error())
        res = run_virtual(guarded_stream(provider.stream("q"), LIMITS))
        assert res.reason == REASON_ERROR
        assert res.delivered_tokens == 0 and not res.partial
        assert getattr(res.error, "status", None) == 500

    def test_provider_own_timeout_error_is_not_our_timeout(self):
        async def source():
            yield "a "
            raise TimeoutError("upstream read timeout")

        res = run_virtual(guarded_stream(source(), LIMITS))
        assert res.reason == REASON_ERROR
        assert isinstance(res.error, TimeoutError)
        assert res.limit_s is None

    def test_empty_stream(self):
        provider = FakeProvider(Empty())
        res = run_virtual(guarded_stream(provider.stream("q"), LIMITS))
        assert res.reason == REASON_EMPTY
        assert not res.complete and res.delivered_tokens == 0

    def test_deadline_beats_local_ttft_when_it_is_closer(self):
        provider = FakeProvider(Delay(10.0))
        res = run_virtual(guarded_stream(provider.stream("q"), LIMITS, deadline_remaining=lambda: 1.2))
        assert res.reason == REASON_DEADLINE
        assert res.elapsed_s == pytest.approx(1.2)

    def test_deadline_during_stall(self):
        provider = FakeProvider(StreamStall(after_tokens=2), response=words(10), token_interval_s=0.5)
        limits = StreamLimits(ttft_s=2.0, stall_s=10.0, total_s=60.0)
        res = run_virtual(guarded_stream(provider.stream("q"), limits, deadline_remaining=lambda: 4.0))
        assert res.reason == REASON_DEADLINE
        assert res.delivered_tokens == 2
        assert res.elapsed_s == pytest.approx(4.0)

    def test_far_deadline_does_not_hide_local_reason(self):
        provider = FakeProvider(Delay(10.0))
        res = run_virtual(guarded_stream(provider.stream("q"), LIMITS, deadline_remaining=lambda: 100.0))
        assert res.reason == REASON_TTFT

    def test_tie_goes_to_local_limit(self):
        provider = FakeProvider(Delay(10.0))
        res = run_virtual(guarded_stream(provider.stream("q"), LIMITS, deadline_remaining=lambda: 2.0))
        assert res.reason == REASON_TTFT

    def test_expired_deadline_does_not_call_provider(self):
        provider = FakeProvider()
        res = run_virtual(guarded_stream(provider.stream("q"), LIMITS, deadline_remaining=lambda: 0.0))
        assert res.reason == REASON_DEADLINE
        assert res.elapsed_s == 0.0
        assert provider.call_count == 0

    def test_outer_cancellation_propagates(self):
        provider = FakeProvider(Delay(10.0))

        async def main():
            task = asyncio.create_task(guarded_stream(provider.stream("q"), LIMITS.__class__(20.0, 20.0, 60.0)))
            await asyncio.sleep(1.0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            return provider.calls[0].outcome

        assert run_virtual(main()) == "cancelled"

    def test_injected_clock_is_used_for_timings(self):
        ticks = {"t": 0.0}

        async def source():
            for tok in ("a ", "b ", "c "):
                await asyncio.sleep(0.5)
                yield tok

        def clock():
            return ticks["t"] + asyncio.get_running_loop().time() * 2

        res = run_virtual(guarded_stream(source(), LIMITS, clock=clock))
        # часы идут вдвое быстрее loop.time: 0.5 с цикла = 1.0 с по часам
        assert res.ttft_s == pytest.approx(1.0)


@pytest.mark.unit
class TestWithRequestDeadline:
    """Сквозной срок из урока 2.1. Нужен выполненный урок 2.1, иначе тесты пропускаются."""

    @staticmethod
    def _need_deadline():
        with deadline_mod.request_deadline(10.0):
            if deadline_mod.remaining_s() is None:
                pytest.skip("сначала выполните задание урока 2.1 (app/reliability/deadline.py)")

    def test_default_uses_request_deadline(self):
        self._need_deadline()
        provider = FakeProvider(Delay(30.0))

        async def main():
            with deadline_mod.request_deadline(3.0):
                return await guarded_stream(provider.stream("q"), StreamLimits(5.0, 5.0, 60.0))

        res = run_virtual(main())
        assert res.reason == REASON_DEADLINE
        assert res.elapsed_s == pytest.approx(3.0)

    def test_deadline_already_partly_spent(self):
        self._need_deadline()
        provider = FakeProvider(Delay(30.0))

        async def main():
            with deadline_mod.request_deadline(5.0):
                await asyncio.sleep(4.0)
                return await guarded_stream(provider.stream("q"), StreamLimits(5.0, 5.0, 60.0))

        res = run_virtual(main())
        assert res.reason == REASON_DEADLINE
        assert res.elapsed_s == pytest.approx(1.0)

    def test_without_deadline_local_limits_apply(self):
        provider = FakeProvider(Delay(30.0))
        res = run_virtual(guarded_stream(provider.stream("q"), LIMITS))
        assert res.reason == REASON_TTFT


# ---------------------------------------------------------------------------
# Задание 2: выбор лимитов по данным, политика, учёт токенов
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestPercentile:
    def test_nearest_rank(self):
        data = list(range(1, 11))
        assert percentile(data, 0.5) == 5
        assert percentile(data, 0.9) == 9
        assert percentile(data, 0.95) == 10
        assert percentile(data, 1.0) == 10
        assert percentile(data, 0.0) == 1

    def test_unsorted_and_generator(self):
        assert percentile((x for x in [9, 1, 5, 3, 7]), 0.5) == 5

    @pytest.mark.parametrize("q", [-0.1, 1.1, float("nan")])
    def test_bad_q(self, q):
        with pytest.raises(ValueError):
            percentile([1.0, 2.0], q)

    def test_empty(self):
        with pytest.raises(ValueError):
            percentile([], 0.5)

    def test_required_samples(self):
        assert required_samples(0.5) == 20
        assert required_samples(0.95) == 200
        assert required_samples(0.99) == 1000
        assert required_samples(0.999) == 10000
        for bad in (0.0, 1.0, 1.5):
            with pytest.raises(ValueError):
                required_samples(bad)


TTFT = [0.001 * i for i in range(1, 1001)]
GAPS = [0.00001 * i for i in range(1, 10001)]


@pytest.mark.unit
class TestChooseLimits:
    def test_exact_values(self):
        got = choose_limits(TTFT, GAPS, expected_tokens=400, min_limit_s=0.01)
        assert got.ttft_s == pytest.approx(1.485)     # p99 = 0.990, x1.5
        assert got.stall_s == pytest.approx(0.150)    # p99.9 = 0.0999, x1.5 -> вверх до мс
        assert got.total_s == pytest.approx(58.485)   # ttft + 400 * p95(0.095) * 1.5

    def test_floor_applies(self):
        got = choose_limits(TTFT, GAPS, expected_tokens=400)
        assert got.stall_s == 0.5

    def test_max_total_clips(self):
        got = choose_limits(TTFT, GAPS, expected_tokens=400, max_total_s=30.0)
        assert got.total_s == 30.0

    def test_max_total_below_ttft_is_error(self):
        with pytest.raises(ValueError):
            choose_limits(TTFT, GAPS, expected_tokens=400, max_total_s=1.0)

    def test_not_enough_samples(self):
        with pytest.raises(ValueError, match="1000"):
            choose_limits(TTFT[:999], GAPS, expected_tokens=100)
        with pytest.raises(ValueError, match="10000"):
            choose_limits(TTFT, GAPS[:9999], expected_tokens=100)

    @pytest.mark.parametrize(
        "kwargs",
        [{"expected_tokens": 0}, {"expected_tokens": 10, "margin": 0.9}, {"expected_tokens": 10, "min_limit_s": 0}],
    )
    def test_bad_params(self, kwargs):
        with pytest.raises(ValueError):
            choose_limits(TTFT, GAPS, **kwargs)

    def test_bad_samples(self):
        with pytest.raises(ValueError):
            choose_limits(TTFT, GAPS[:-1] + [-1.0], expected_tokens=10)
        with pytest.raises(ValueError):
            choose_limits(TTFT, GAPS[:-1] + [float("nan")], expected_tokens=10)

    def test_accepts_iterators(self):
        got = choose_limits(iter(TTFT), iter(GAPS), expected_tokens=400, min_limit_s=0.01)
        assert got.ttft_s == pytest.approx(1.485)

    def test_realistic_data_limits_have_low_false_positive_rate(self):
        rng = random.Random(7)
        ttft = [0.8 * rng.lognormvariate(0, 0.5) for _ in range(5000)]
        gaps = []
        for _ in range(20000):
            g = 0.04 * rng.lognormvariate(0, 0.3)
            if rng.random() < 0.002:
                g += rng.uniform(0.2, 0.6)
            gaps.append(g)
        limits = choose_limits(ttft, gaps, expected_tokens=400)
        assert limits.stall_s > percentile(gaps, 0.999)
        assert limits.ttft_s > percentile(ttft, 0.99)
        assert false_positive_share(gaps, limits.stall_s, 300) < 0.05
        # «два медианных интервала» ложно срабатывали бы почти на каждом стриме
        assert false_positive_share(gaps, 2 * percentile(gaps, 0.5), 300) > 0.9


@pytest.mark.unit
class TestFalsePositiveShare:
    def test_formula(self):
        gaps = [0.1] * 99 + [5.0]
        assert false_positive_share(gaps, 1.0, 1) == pytest.approx(0.01)
        assert false_positive_share(gaps, 1.0, 100) == pytest.approx(1 - 0.99**100)

    def test_no_exceedances(self):
        assert false_positive_share([0.1, 0.2], 1.0, 500) == 0.0

    def test_bad_args(self):
        with pytest.raises(ValueError):
            false_positive_share([], 1.0, 10)
        with pytest.raises(ValueError):
            false_positive_share([0.1], 0.0, 10)
        with pytest.raises(ValueError):
            false_positive_share([0.1], 1.0, 0)


@pytest.mark.unit
class TestPartialPolicy:
    def test_validation(self):
        for kwargs in ({"max_attempts": 0}, {"hold_back_tokens": -1}, {"min_useful_tokens": 0}, {"min_retry_s": -1}):
            with pytest.raises(ValueError):
                PartialPolicy(**kwargs)


@pytest.mark.unit
class TestDecide:
    POLICY = PartialPolicy(max_attempts=2, min_useful_tokens=20)

    def test_complete_is_accepted(self):
        d = decide(result(50), self.POLICY)
        assert d.action == ACTION_ACCEPT

    def test_nothing_shown_is_retried_silently(self):
        d = decide(result(0, REASON_TTFT), self.POLICY, attempt=1)
        assert d == Decision(ACTION_RETRY, REASON_TTFT, 0, False)

    def test_nothing_shown_after_last_attempt_goes_to_fallback(self):
        d = decide(result(0, REASON_TTFT), self.POLICY, attempt=2, fallback_available=True)
        assert d.action == ACTION_FALLBACK and not d.discard_partial

    def test_nothing_shown_and_nowhere_to_go_fails(self):
        d = decide(result(0, REASON_TTFT), self.POLICY, attempt=2, fallback_available=False)
        assert d.action == ACTION_FAIL

    def test_empty_stream_is_retried(self):
        assert decide(result(0, REASON_EMPTY), self.POLICY).action == ACTION_RETRY

    def test_visible_useful_text_is_not_retried(self):
        d = decide(result(35, REASON_STALL), self.POLICY, attempt=1, fallback_available=True)
        assert d.action == ACTION_PARTIAL
        assert d.visible_tokens == 35

    def test_useful_text_is_kept_even_if_ui_can_discard(self):
        policy = PartialPolicy(max_attempts=3, min_useful_tokens=20, can_discard_visible=True)
        d = decide(result(35, REASON_STALL), policy, attempt=1, fallback_available=True)
        assert d.action == ACTION_PARTIAL and not d.discard_partial

    def test_short_visible_fragment_cannot_be_erased_stays_partial(self):
        d = decide(result(5, REASON_STALL), self.POLICY, attempt=1, fallback_available=True)
        assert d.action == ACTION_PARTIAL

    def test_short_visible_fragment_is_replaced_if_ui_can_discard(self):
        policy = PartialPolicy(max_attempts=2, min_useful_tokens=20, can_discard_visible=True)
        d = decide(result(5, REASON_STALL), policy, attempt=1)
        assert d == Decision(ACTION_RETRY, REASON_STALL, 5, True)
        d = decide(result(5, REASON_STALL), policy, attempt=2, fallback_available=True)
        assert d.action == ACTION_FALLBACK and d.discard_partial

    def test_short_fragment_with_discard_but_no_attempts_falls_back_to_partial(self):
        policy = PartialPolicy(max_attempts=1, can_discard_visible=True)
        assert decide(result(5, REASON_STALL), policy).action == ACTION_PARTIAL

    def test_hold_back_hides_first_tokens_from_user(self):
        policy = PartialPolicy(max_attempts=2, hold_back_tokens=8)
        d = decide(result(6, REASON_STALL), policy)
        assert d.action == ACTION_RETRY and d.visible_tokens == 0 and not d.discard_partial
        d = decide(result(10, REASON_STALL), policy)       # 2 токена уже видны, 10 < 20
        assert d.action == ACTION_PARTIAL and d.visible_tokens == 2

    def test_partial_forbidden_means_fail(self):
        policy = PartialPolicy(allow_partial=False)
        assert decide(result(35, REASON_STALL), policy).action == ACTION_FAIL

    def test_deadline_never_restarts(self):
        d = decide(result(0, REASON_DEADLINE), self.POLICY, fallback_available=True)
        assert d.action == ACTION_FAIL
        d = decide(result(30, REASON_DEADLINE), self.POLICY, fallback_available=True)
        assert d.action == ACTION_PARTIAL

    def test_little_time_left_blocks_retry(self):
        d = decide(result(0, REASON_TTFT), self.POLICY, time_left_s=0.4)
        assert d.action == ACTION_FAIL
        d = decide(result(0, REASON_TTFT), self.POLICY, time_left_s=1.0)
        assert d.action == ACTION_RETRY

    def test_client_errors_are_not_retried(self):
        for status in (400, 401, 422):
            d = decide(result(0, REASON_ERROR, StatusError(status)), self.POLICY, fallback_available=True)
            assert d.action == ACTION_FAIL
        d = decide(result(0, REASON_ERROR, StatusError(503)), self.POLICY)
        assert d.action == ACTION_RETRY

    def test_attempt_must_be_positive(self):
        with pytest.raises(ValueError):
            decide(result(0, REASON_TTFT), self.POLICY, attempt=0)


@pytest.mark.unit
class TestUsageLedger:
    PRICES = {"main": TokenPrice(0.10, 0.30), "backup": TokenPrice(0.05, 0.15)}

    def test_retry_pays_prompt_again_and_wastes_first_attempt(self):
        ledger = StreamUsageLedger()
        assert ledger.record("r1", 1, provider="main", prompt_tokens=2000, output_tokens=0, reason=REASON_TTFT)
        assert ledger.record("r1", 2, provider="main", prompt_tokens=2000, output_tokens=120, accepted=True)
        s = ledger.summary("r1")
        assert s.attempts == 2
        assert s.prompt_tokens == 4000 and s.output_tokens == 120
        assert s.delivered_tokens == 120
        assert s.wasted_prompt_tokens == 2000 and s.wasted_output_tokens == 0
        assert s.total_tokens == 4120 and s.wasted_tokens == 2000
        assert s.waste_share == pytest.approx(2000 / 4120)

    def test_duplicate_record_is_ignored(self):
        ledger = StreamUsageLedger()
        assert ledger.record("r1", 1, provider="main", prompt_tokens=100, output_tokens=40, accepted=True)
        assert not ledger.record("r1", 1, provider="main", prompt_tokens=100, output_tokens=40, accepted=True)
        s = ledger.summary("r1")
        assert s.output_tokens == 40 and s.attempts == 1

    def test_second_accepted_attempt_is_rejected(self):
        ledger = StreamUsageLedger()
        ledger.record("r1", 1, provider="main", prompt_tokens=100, output_tokens=40, accepted=True)
        with pytest.raises(ValueError):
            ledger.record("r1", 2, provider="backup", prompt_tokens=100, output_tokens=50, accepted=True)

    def test_aborted_stream_tokens_are_billed_but_wasted(self):
        ledger = StreamUsageLedger()
        ledger.record("r1", 1, provider="main", prompt_tokens=1000, output_tokens=30, reason=REASON_STALL)
        ledger.record("r1", 2, provider="backup", prompt_tokens=1000, output_tokens=200, accepted=True)
        s = ledger.summary("r1")
        assert s.output_tokens == 230 and s.delivered_tokens == 200 and s.wasted_output_tokens == 30

    def test_no_accepted_attempt_everything_is_wasted(self):
        ledger = StreamUsageLedger()
        ledger.record("r1", 1, provider="main", prompt_tokens=500, output_tokens=0, reason=REASON_TTFT)
        s = ledger.summary("r1")
        assert s.delivered_tokens == 0 and s.waste_share == 1.0

    def test_unknown_request_is_empty(self):
        s = StreamUsageLedger().summary("nope")
        assert s.attempts == 0 and s.total_tokens == 0 and s.waste_share == 0.0

    def test_attempts_sorted_by_number(self):
        ledger = StreamUsageLedger()
        ledger.record("r1", 2, provider="backup", prompt_tokens=1, output_tokens=1, accepted=True)
        ledger.record("r1", 1, provider="main", prompt_tokens=1, output_tokens=0)
        assert [a.attempt for a in ledger.attempts("r1")] == [1, 2]
        assert ledger.attempts("zzz") == ()

    def test_cost_rub_per_provider_price(self):
        ledger = StreamUsageLedger()
        ledger.record("r1", 1, provider="main", prompt_tokens=2000, output_tokens=50)
        ledger.record("r1", 2, provider="backup", prompt_tokens=2000, output_tokens=100, accepted=True)
        expected = 2 * 0.10 + 0.05 * 0.30 + 2 * 0.05 + 0.1 * 0.15
        assert ledger.cost_rub("r1", self.PRICES) == pytest.approx(expected)

    def test_validation(self):
        ledger = StreamUsageLedger()
        with pytest.raises(ValueError):
            ledger.record("r1", 0, provider="main", prompt_tokens=1, output_tokens=1)
        with pytest.raises(ValueError):
            ledger.record("r1", 1, provider="main", prompt_tokens=-1, output_tokens=1)


@pytest.mark.unit
class TestEndToEnd:
    def test_stalled_primary_then_fallback_with_accounting(self):
        primary = FakeProvider(StreamStall(after_tokens=3), name="main", response=words(40), token_interval_s=0.05)
        backup = FakeProvider(name="backup", response=words(40), token_interval_s=0.05)
        policy = PartialPolicy(max_attempts=1, min_useful_tokens=20, can_discard_visible=True)
        ledger = StreamUsageLedger()

        async def handle():
            attempt = 1
            res = await guarded_stream(primary.stream("q"), LIMITS)
            ledger.record("r1", attempt, provider="main", prompt_tokens=1500, output_tokens=res.delivered_tokens,
                          reason=res.reason)
            decision = decide(res, policy, attempt=attempt, fallback_available=True)
            assert decision.action == ACTION_FALLBACK and decision.discard_partial
            res2 = await guarded_stream(backup.stream("q"), LIMITS)
            ledger.record("r1", 2, provider="backup", prompt_tokens=1500, output_tokens=res2.delivered_tokens,
                          accepted=True)
            return res2

        final = run_virtual(handle())
        assert final.complete and final.text == words(40)
        s = ledger.summary("r1")
        assert s.delivered_tokens == 40
        assert s.wasted_output_tokens == 3
        assert s.output_tokens == 43
        assert primary.calls[0].outcome == "cancelled" and backup.calls[0].outcome == "ok"

    def test_by_call_schedule_retry_succeeds(self):
        provider = FakeProvider(ByCall.sequence([Hang()]), response=DEFAULT_RESPONSE, token_interval_s=0.1)

        async def handle():
            first = await guarded_stream(provider.stream("q"), LIMITS)
            decision = decide(first, PartialPolicy(max_attempts=2), attempt=1)
            assert decision.action == ACTION_RETRY
            return await guarded_stream(provider.stream("q"), LIMITS)

        res = run_virtual(handle())
        assert res.complete and provider.call_count == 2
