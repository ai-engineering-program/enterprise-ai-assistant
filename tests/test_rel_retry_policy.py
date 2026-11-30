import asyncio
import random
from datetime import datetime, timezone

import pytest

from app.reliability.deadline import RequestDeadlineExceeded, request_deadline
from app.reliability.faults import (
    Always,
    ByCall,
    FakeProvider,
    ProviderFault,
    bad_request,
    rate_limited,
    unavailable,
)
from app.reliability.retry_policy import (
    CODE_ATTEMPTS_EXHAUSTED,
    CODE_BUDGET_EXHAUSTED,
    CODE_DEADLINE,
    CODE_NO_BUDGET,
    CODE_NO_TIME,
    CODE_NOT_IDEMPOTENT,
    CODE_PARTIAL,
    CODE_RETRY_AFTER_TOO_LONG,
    CODE_UNKNOWN,
    ErrorClass,
    GlobalRetryBudget,
    RetryDecision,
    RetryExecutor,
    RetryStats,
    budget_amplification_cap,
    classify_for_retry,
    decide_retry,
    expected_attempts_per_request,
    idempotency_key,
    jittered_backoff,
    load_amplification,
    parse_retry_after_s,
    retries_allowed,
    retry_after_of,
    retry_owner,
    retry_scope,
)
from app.reliability.vtime import ManualClock, now, run_virtual
from app.routing.latency_guard import DeadlineExceeded
from app.routing.retry import RetryPolicy

POLICY = RetryPolicy(
    max_attempts=3,
    base_s=0.2,
    cap_s=2.0,
    expected_call_s=1.0,
    connection_retries=1,
    retry_after_max_s=5.0,
)


def half() -> float:
    return 0.5


class FakeErr(Exception):
    """Ошибка с полями, которые читает классификатор (как ProviderError)."""

    def __init__(self, *, status=None, kind=None, retry_after_s=None, headers=None, **extra):
        super().__init__(f"status={status} kind={kind}")
        self.status = status
        self.kind = kind
        self.retry_after_s = retry_after_s
        if headers is not None:
            self.headers = headers
        for name, value in extra.items():
            setattr(self, name, value)


def new_budget(**kw) -> GlobalRetryBudget:
    kw.setdefault("clock", ManualClock())
    return GlobalRetryBudget(**kw)


# ---------------------------------------------------------------------------
# Задание 1: формулы, Retry-After, ключ идемпотентности, бюджет ретраев
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestJitteredBackoff:
    def test_window_doubles_until_cap(self):
        assert jittered_backoff(1, 0.2, 2.0, half) == pytest.approx(0.1)
        assert jittered_backoff(2, 0.2, 2.0, half) == pytest.approx(0.2)
        assert jittered_backoff(3, 0.2, 2.0, half) == pytest.approx(0.4)
        assert jittered_backoff(4, 0.2, 2.0, half) == pytest.approx(0.8)
        assert jittered_backoff(5, 0.2, 2.0, half) == pytest.approx(1.0)  # окно 0.2 * 16 = 3.2 -> потолок 2.0
        assert jittered_backoff(6, 0.2, 2.0, half) == pytest.approx(1.0)

    def test_full_jitter_spans_zero_to_window(self):
        assert jittered_backoff(3, 0.2, 2.0, lambda: 0.0) == 0.0
        assert jittered_backoff(3, 0.2, 2.0, lambda: 0.999999) == pytest.approx(0.8, rel=1e-5)
        rng = random.Random(7)
        samples = [jittered_backoff(3, 0.2, 2.0, rng.random) for _ in range(2000)]
        assert min(samples) < 0.05 and max(samples) > 0.75  # разброс на всё окно, не «±10%»
        assert max(samples) <= 0.8
        assert sum(samples) / len(samples) == pytest.approx(0.4, abs=0.03)

    def test_huge_attempt_does_not_overflow(self):
        assert jittered_backoff(5000, 0.2, 2.0, half) == pytest.approx(1.0)

    def test_rng_called_exactly_once(self):
        calls = []

        def rng():
            calls.append(1)
            return 0.3

        jittered_backoff(2, 0.2, 2.0, rng)
        assert len(calls) == 1

    @pytest.mark.parametrize("args", [(0, 0.2, 2.0), (1, 0.0, 2.0), (1, 0.2, 0.1), (-1, 0.2, 2.0)])
    def test_bad_args(self, args):
        with pytest.raises(ValueError):
            jittered_backoff(*args, half)


@pytest.mark.unit
class TestRetryAfter:
    def test_seconds(self):
        assert parse_retry_after_s("2") == 2.0
        assert parse_retry_after_s(" 1.5 ") == 1.5
        assert parse_retry_after_s("0") == 0.0
        assert parse_retry_after_s(3) == 3.0
        assert parse_retry_after_s(0.25) == 0.25

    @pytest.mark.parametrize("value", [None, "", "   ", "-1", "nan", "inf", "soon", -5, float("nan"), True])
    def test_garbage_is_none(self, value):
        assert parse_retry_after_s(value) is None

    def test_http_date(self):
        current = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
        assert parse_retry_after_s("Thu, 01 Jan 2026 12:00:30 GMT", now=current) == pytest.approx(30.0)

    def test_http_date_in_past_is_zero(self):
        current = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
        assert parse_retry_after_s("Thu, 01 Jan 2026 11:59:00 GMT", now=current) == 0.0

    def test_retry_after_of_prefers_attribute_then_header(self):
        assert retry_after_of(FakeErr(status=429, retry_after_s=2.0)) == 2.0
        assert retry_after_of(FakeErr(status=429, headers={"Retry-After": "3"})) == 3.0
        assert retry_after_of(FakeErr(status=429, headers={"retry-after": "1.5"})) == 1.5
        assert retry_after_of(FakeErr(status=500)) is None
        assert retry_after_of(RuntimeError("x")) is None
        assert retry_after_of(FakeErr(status=429, retry_after_s=1.0, headers={"retry-after": "9"})) == 1.0


@pytest.mark.unit
class TestAmplification:
    def test_expected_attempts(self):
        assert expected_attempts_per_request(0.0, 3) == 1.0
        assert expected_attempts_per_request(1.0, 3) == 3.0
        assert expected_attempts_per_request(0.5, 3) == pytest.approx(1.75)
        assert expected_attempts_per_request(0.02, 3) == pytest.approx(1.0204, abs=1e-4)
        assert expected_attempts_per_request(0.5, 1) == 1.0

    @pytest.mark.parametrize("args", [(-0.1, 3), (1.1, 3), (0.5, 0)])
    def test_expected_attempts_bad_args(self, args):
        with pytest.raises(ValueError):
            expected_attempts_per_request(*args)

    def test_story_27_calls_in_full_outage(self):
        assert load_amplification([3, 3, 3]) == pytest.approx(27.0)
        assert load_amplification([3, 3, 3], failure_rate=1.0) == pytest.approx(27.0)

    def test_single_layer_and_empty(self):
        assert load_amplification([]) == 1.0
        assert load_amplification([1, 1, 1]) == 1.0
        assert load_amplification([4]) == pytest.approx(4.0)

    def test_partial_failure_amplification_is_small(self):
        # при 2% ошибок три слоя по 3 попытки почти не усиливают нагрузку...
        assert load_amplification([3, 3, 3], failure_rate=0.02) == pytest.approx(1.0204, abs=1e-3)
        # ...а при 50% ошибок усиление уже заметное
        assert load_amplification([3, 3, 3], failure_rate=0.5) == pytest.approx(
            (1 - 0.5**27) / 0.5, rel=1e-9
        )

    def test_layers_equal_one_flat_layer(self):
        p = 0.5
        assert load_amplification([2, 3], p) == pytest.approx(1.96875)
        assert load_amplification([3, 2], p) == pytest.approx(1.96875)
        assert load_amplification([2, 3], p) == pytest.approx(expected_attempts_per_request(p, 6))

    def test_bad_layers(self):
        with pytest.raises(ValueError):
            load_amplification([3, 0])
        with pytest.raises(ValueError):
            load_amplification([3], failure_rate=1.5)

    def test_budget_cap(self):
        assert budget_amplification_cap(0.1) == pytest.approx(1.1)
        assert budget_amplification_cap(0.0) == 1.0
        with pytest.raises(ValueError):
            budget_amplification_cap(-0.1)
        with pytest.raises(ValueError):
            budget_amplification_cap(1.5)


@pytest.mark.unit
class TestIdempotencyKey:
    def test_stable_and_hex(self):
        a = idempotency_key("req-1", "refund", "order=42")
        assert a == idempotency_key("req-1", "refund", "order=42")
        assert len(a) == 32
        int(a, 16)

    def test_differs_by_each_part(self):
        base = idempotency_key("req-1", "refund", "order=42")
        assert idempotency_key("req-2", "refund", "order=42") != base
        assert idempotency_key("req-1", "cancel", "order=42") != base
        assert idempotency_key("req-1", "refund", "order=43") != base

    def test_parts_do_not_glue_together(self):
        assert idempotency_key("ab", "c") != idempotency_key("a", "bc")
        assert idempotency_key("a", "b", "c") != idempotency_key("a", "bc", "")

    def test_required_parts(self):
        with pytest.raises(ValueError):
            idempotency_key("", "refund")
        with pytest.raises(ValueError):
            idempotency_key("req-1", "")


@pytest.mark.unit
class TestGlobalRetryBudget:
    def test_initial_burst_then_denied(self):
        budget = new_budget(ratio=0.1, burst=3)
        assert [budget.try_spend() for _ in range(4)] == [True, True, True, False]
        snap = budget.snapshot()
        assert snap["spent"] == 3 and snap["denied"] == 1 and snap["tokens"] == 0.0

    def test_requests_earn_tokens(self):
        budget = new_budget(ratio=0.1, burst=10, initial=0.0)
        assert budget.try_spend() is False
        for _ in range(10):
            budget.on_request()
        # десять раз по 0.1 в float — это «один жетон»
        assert budget.try_spend() is True
        assert budget.try_spend() is False
        assert budget.requests == 10

    def test_tokens_capped_by_burst(self):
        budget = new_budget(ratio=0.5, burst=2, initial=0.0)
        for _ in range(100):
            budget.on_request()
        assert budget.tokens == pytest.approx(2.0)

    def test_initial_is_clamped(self):
        assert new_budget(burst=5, initial=99).tokens == pytest.approx(5.0)
        assert new_budget(burst=5, initial=-3).tokens == 0.0
        assert new_budget(burst=5).tokens == pytest.approx(5.0)

    def test_time_refill(self):
        clock = ManualClock()
        budget = GlobalRetryBudget(ratio=0.0, burst=5, min_rate_per_s=0.5, clock=clock, initial=0.0)
        assert budget.tokens == 0.0
        clock.advance(4.0)
        assert budget.tokens == pytest.approx(2.0)
        assert budget.try_spend() is True
        clock.advance(100.0)
        assert budget.tokens == pytest.approx(5.0)

    def test_clock_going_back_changes_nothing(self):
        t = [10.0]
        budget = GlobalRetryBudget(ratio=0.0, burst=5, min_rate_per_s=1.0, clock=lambda: t[0], initial=1.0)
        t[0] = 4.0
        assert budget.tokens == pytest.approx(1.0)
        assert budget.try_spend() is True
        assert budget.tokens == 0.0

    def test_retry_ratio(self):
        budget = new_budget(ratio=0.1, burst=5)
        assert budget.retry_ratio() == 0.0
        for _ in range(10):
            budget.on_request()
        budget.try_spend()
        budget.try_spend()
        assert budget.retry_ratio() == pytest.approx(0.2)

    def test_fractional_cost(self):
        budget = new_budget(ratio=0.0, burst=1)
        assert all(budget.try_spend(0.1) for _ in range(10))
        assert budget.try_spend(0.1) is False

    @pytest.mark.parametrize("kwargs", [{"ratio": -0.1}, {"ratio": 1.5}, {"burst": 0.5}, {"min_rate_per_s": -1.0}])
    def test_bad_args(self, kwargs):
        with pytest.raises(ValueError):
            new_budget(**kwargs)

    def test_bad_cost(self):
        with pytest.raises(ValueError):
            new_budget().try_spend(0)


# ---------------------------------------------------------------------------
# Задание 2: классификация, решение, маркер, исполнитель
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestClassifyForRetry:
    @pytest.mark.parametrize(
        "error, code",
        [
            (FakeErr(status=500), "server_error"),
            (FakeErr(status=503), "server_error"),
            (FakeErr(status=529), "server_error"),
            (FakeErr(status=408), "timeout"),
            (FakeErr(kind="connection"), "connection"),
            (FakeErr(kind="timeout"), "timeout"),
            (TimeoutError(), "timeout"),
            (asyncio.TimeoutError(), "timeout"),
            (ConnectionResetError(), "connection"),
        ],
    )
    def test_retryable(self, error, code):
        info = classify_for_retry(error)
        assert info.retryable is True
        assert info.code == code

    @pytest.mark.parametrize(
        "error, code",
        [
            (FakeErr(status=400), "client_error"),
            (FakeErr(status=401), "client_error"),
            (FakeErr(status=404), "client_error"),
            (FakeErr(status=400, kind="context_length"), "context_length"),
            (FakeErr(status=400, kind="content_policy"), "content_policy"),
            (FakeErr(status=402, kind="insufficient_balance"), "insufficient_balance"),
            (KeyError("our bug"), CODE_UNKNOWN),
            (ValueError("our bug"), CODE_UNKNOWN),
            (FakeErr(status=True), CODE_UNKNOWN),
        ],
    )
    def test_not_retryable(self, error, code):
        info = classify_for_retry(error)
        assert info.retryable is False
        assert info.code == code

    def test_rate_limited_carries_retry_after(self):
        info = classify_for_retry(FakeErr(status=429, retry_after_s=2.0))
        assert info == ErrorClass(True, "rate_limited", 2.0)
        assert classify_for_retry(FakeErr(status=429, headers={"Retry-After": "4"})).retry_after_s == 4.0
        assert classify_for_retry(FakeErr(status=429)).retry_after_s is None

    def test_deadline_is_never_retried(self):
        assert classify_for_retry(RequestDeadlineExceeded("llm", "timeout", 0.0)) == ErrorClass(False, CODE_DEADLINE)
        assert classify_for_retry(DeadlineExceeded()).code == CODE_DEADLINE
        # RequestDeadlineExceeded — не TimeoutError, поэтому не попадает в «временные»
        assert not isinstance(RequestDeadlineExceeded("llm", "timeout", 0.0), TimeoutError)

    def test_partial_response_is_not_retried(self):
        assert classify_for_retry(FakeErr(status=503, delivered_chars=40)) == ErrorClass(False, CODE_PARTIAL)
        assert classify_for_retry(FakeErr(kind="connection", tokens_emitted=7)).code == CODE_PARTIAL
        assert classify_for_retry(FakeErr(status=503, delivered_chars=0)).retryable is True
        assert classify_for_retry(FakeErr(kind="connection", tokens_emitted=0)).retryable is True


@pytest.mark.unit
class TestDecideRetry:
    def test_retry_with_growing_jittered_delay(self):
        budget = new_budget()
        d1 = decide_retry(FakeErr(status=503), 1, budget=budget, policy=POLICY, rng=half)
        d2 = decide_retry(FakeErr(status=503), 2, budget=budget, policy=POLICY, rng=half)
        assert d1 == RetryDecision(True, "server_error", pytest.approx(0.1))
        assert d2.retry and d2.delay_s == pytest.approx(0.2)
        assert budget.spent == 2

    def test_attempts_exhausted_does_not_spend_budget(self):
        budget = new_budget()
        d = decide_retry(FakeErr(status=503), 3, budget=budget, policy=POLICY, rng=half)
        assert d == RetryDecision(False, CODE_ATTEMPTS_EXHAUSTED, 0.0)
        assert budget.spent == 0 and budget.denied == 0

    def test_not_retryable_error_gives_up_with_its_code(self):
        budget = new_budget()
        d = decide_retry(FakeErr(status=400), 1, budget=budget, policy=POLICY, rng=half)
        assert d == RetryDecision(False, "client_error", 0.0)
        assert budget.spent == 0

    def test_retry_after_is_lower_bound(self):
        d = decide_retry(FakeErr(status=429, retry_after_s=2.0), 1, budget=new_budget(), policy=POLICY, rng=half)
        assert d.retry and d.code == "rate_limited"
        assert d.delay_s == pytest.approx(2.0 + 0.1)

    def test_retry_after_too_long_goes_to_fallback(self):
        budget = new_budget()
        d = decide_retry(FakeErr(status=429, retry_after_s=30.0), 1, budget=budget, policy=POLICY, rng=half)
        assert d == RetryDecision(False, CODE_RETRY_AFTER_TOO_LONG, 0.0)
        assert budget.spent == 0

    def test_connection_errors_get_fewer_attempts(self):
        budget = new_budget()
        assert decide_retry(FakeErr(kind="connection"), 1, budget=budget, policy=POLICY, rng=half).retry
        d = decide_retry(FakeErr(kind="connection"), 2, budget=budget, policy=POLICY, rng=half)
        assert d == RetryDecision(False, CODE_ATTEMPTS_EXHAUSTED, 0.0)

    def test_non_idempotent_only_retries_rate_limit(self):
        budget = new_budget()
        d = decide_retry(FakeErr(status=503), 1, budget=budget, policy=POLICY, rng=half, idempotent=False)
        assert d == RetryDecision(False, CODE_NOT_IDEMPOTENT, 0.0)
        d = decide_retry(FakeErr(status=429, retry_after_s=1.0), 1, budget=budget, policy=POLICY, rng=half, idempotent=False)
        assert d.retry
        d = decide_retry(FakeErr(kind="timeout"), 1, budget=budget, policy=POLICY, rng=half, idempotent=False)
        assert d.code == CODE_NOT_IDEMPOTENT

    def test_deadline_expired(self):
        budget = new_budget()
        d = decide_retry(FakeErr(status=503), 1, budget=budget, policy=POLICY, rng=half, remaining_s=0.0)
        assert d == RetryDecision(False, CODE_DEADLINE, 0.0)
        assert budget.spent == 0

    def test_not_enough_time_for_delay_plus_call(self):
        budget = new_budget()
        # пауза 0.1 + ожидаемый вызов 1.0 = 1.1 > 1.0
        d = decide_retry(FakeErr(status=503), 1, budget=budget, policy=POLICY, rng=half, remaining_s=1.0)
        assert d == RetryDecision(False, CODE_NO_TIME, 0.0)
        assert budget.spent == 0, "жетон тратится только если все остальные проверки пройдены"
        assert decide_retry(FakeErr(status=503), 1, budget=budget, policy=POLICY, rng=half, remaining_s=1.2).retry
        assert decide_retry(
            FakeErr(status=503), 1, budget=budget, policy=POLICY, rng=half, remaining_s=0.7, expected_call_s=0.5
        ).retry

    def test_deadline_from_context(self):
        budget = new_budget()
        clock = ManualClock()
        with request_deadline(1.0, clock=clock):
            d = decide_retry(FakeErr(status=503), 1, budget=budget, policy=POLICY, rng=half)
            assert d.code == CODE_NO_TIME
        with request_deadline(10.0, clock=clock):
            assert decide_retry(FakeErr(status=503), 1, budget=budget, policy=POLICY, rng=half).retry
            # явный остаток важнее контекста
            d = decide_retry(FakeErr(status=503), 1, budget=budget, policy=POLICY, rng=half, remaining_s=0.0)
            assert d.code == CODE_DEADLINE
        # без срока время не ограничено
        assert decide_retry(FakeErr(status=503), 1, budget=budget, policy=POLICY, rng=half).retry

    def test_no_budget_and_exhausted_budget(self):
        d = decide_retry(FakeErr(status=503), 1, budget=None, policy=POLICY, rng=half)
        assert d == RetryDecision(False, CODE_NO_BUDGET, 0.0)
        empty = new_budget(ratio=0.0, burst=1, initial=0.0)
        d = decide_retry(FakeErr(status=503), 1, budget=empty, policy=POLICY, rng=half)
        assert d == RetryDecision(False, CODE_BUDGET_EXHAUSTED, 0.0)
        assert empty.denied == 1

    def test_rng_called_once_per_retry(self):
        calls = []

        def rng():
            calls.append(1)
            return 0.5

        decide_retry(FakeErr(status=503), 1, budget=new_budget(), policy=POLICY, rng=rng)
        assert len(calls) == 1

    def test_custom_classifier_and_default_policy(self):
        info = ErrorClass(True, "weird")
        d = decide_retry(RuntimeError("x"), 1, budget=new_budget(), rng=half, classify=lambda e: info)
        assert d.retry and d.code == "weird"

    def test_bad_attempt(self):
        with pytest.raises(ValueError):
            decide_retry(FakeErr(status=503), 0, budget=new_budget(), policy=POLICY)


@pytest.mark.unit
class TestRetryScope:
    def test_first_scope_owns_nested_does_not(self):
        assert retry_owner() is None and retries_allowed() is True
        with retry_scope("sdk") as outer:
            assert outer is True
            assert retry_owner() == "sdk" and retries_allowed() is False
            with retry_scope("agent") as inner:
                assert inner is False
                assert retry_owner() == "sdk"
            assert retry_owner() == "sdk"
        assert retry_owner() is None and retries_allowed() is True

    def test_marker_reset_after_exception(self):
        with pytest.raises(RuntimeError):
            with retry_scope("sdk"):
                raise RuntimeError("boom")
        assert retry_owner() is None

    def test_owner_required(self):
        with pytest.raises(ValueError):
            with retry_scope(""):
                pass

    def test_marker_is_inherited_by_child_tasks_only(self):
        async def read():
            return retry_owner()

        async def main():
            before = asyncio.create_task(read())
            await asyncio.sleep(0)
            with retry_scope("sdk"):
                inside = await asyncio.create_task(read())
            after = await asyncio.create_task(read())
            return await before, inside, after

        assert run_virtual(main()) == (None, "sdk", None)

    def test_concurrent_requests_do_not_share_the_marker(self):
        async def one():
            with retry_scope("sdk") as owns:
                await asyncio.sleep(1.0)
                return owns, retry_owner()

        async def main():
            return await asyncio.gather(one(), one(), one())

        assert run_virtual(main()) == [(True, "sdk")] * 3


@pytest.mark.unit
class TestRetryExecutor:
    def make(self, budget=None, **kwargs):
        kwargs.setdefault("policy", POLICY)
        kwargs.setdefault("rng", half)
        return RetryExecutor(budget or new_budget(burst=50, clock=now), **kwargs)

    def test_success_after_two_failures(self):
        async def main():
            provider = FakeProvider(ByCall.sequence([unavailable(), unavailable()]))
            ex = self.make()
            result = await ex.call(lambda: provider.generate("привет"))
            return result, provider.call_count, now(), ex

        result, calls, elapsed, ex = run_virtual(main())
        assert result.text and calls == 3
        assert elapsed == pytest.approx(0.1 + 0.2)
        assert ex.stats.calls == 1 and ex.stats.attempts == 3 and ex.stats.retries == 2
        assert ex.stats.amplification() == pytest.approx(3.0)
        assert ex.budget.requests == 1, "on_request — один раз на вызов, а не на попытку"
        assert ex.budget.spent == 2

    def test_non_retryable_error_is_raised_immediately(self):
        async def main():
            provider = FakeProvider(Always(bad_request()))
            ex = self.make()
            with pytest.raises(ProviderFault):
                await ex.call(lambda: provider.generate("x"))
            return provider.call_count, now(), ex.stats.snapshot()

        calls, elapsed, snap = run_virtual(main())
        assert calls == 1 and elapsed == 0.0
        assert snap["give_ups"] == {"client_error": 1} and snap["retries"] == 0

    def test_attempts_exhausted_raises_last_error(self):
        async def main():
            provider = FakeProvider(Always(unavailable()))
            ex = self.make()
            with pytest.raises(ProviderFault) as info:
                await ex.call(lambda: provider.generate("x"))
            return info.value.call_no, provider.call_count, ex.stats.snapshot()

        call_no, calls, snap = run_virtual(main())
        assert call_no == 3 and calls == 3
        assert snap["give_ups"] == {CODE_ATTEMPTS_EXHAUSTED: 1}
        assert snap["retries_by_code"] == {"server_error": 2}

    def test_retry_after_is_respected(self):
        async def main():
            provider = FakeProvider(ByCall.sequence([rate_limited(2.0)]))
            ex = self.make()
            await ex.call(lambda: provider.generate("x"))
            return provider.call_count, now()

        calls, elapsed = run_virtual(main())
        assert calls == 2
        assert elapsed == pytest.approx(2.1)

    def test_retry_after_too_long_is_not_waited(self):
        async def main():
            provider = FakeProvider(Always(rate_limited(30.0)))
            ex = self.make()
            with pytest.raises(ProviderFault):
                await ex.call(lambda: provider.generate("x"))
            return provider.call_count, now(), ex.stats.snapshot()["give_ups"]

        calls, elapsed, give_ups = run_virtual(main())
        assert calls == 1 and elapsed == 0.0
        assert give_ups == {CODE_RETRY_AFTER_TOO_LONG: 1}

    def test_retries_stop_when_deadline_does_not_allow(self):
        async def main():
            provider = FakeProvider(Always(unavailable()))
            ex = self.make(policy=RetryPolicy(max_attempts=10, base_s=0.2, cap_s=2.0, expected_call_s=1.0))
            with request_deadline(5.0):
                with pytest.raises(ProviderFault):
                    await ex.call(lambda: provider.generate("x"))
            return provider.call_count, now(), ex.stats.snapshot()["give_ups"]

        calls, elapsed, give_ups = run_virtual(main())
        # паузы 0.1, 0.2, 0.4, 0.8, 1.0, 1.0 -> t = 3.5; ещё одна пауза 1.0 + вызов 1.0 > остатка 1.5
        assert calls == 7
        assert elapsed == pytest.approx(3.5)
        assert give_ups == {CODE_NO_TIME: 1}

    def test_expired_deadline_error_is_not_retried(self):
        async def main():
            ex = self.make()
            calls = []

            async def fn():
                calls.append(1)
                raise RequestDeadlineExceeded("llm", "timeout", 0.0)

            with pytest.raises(RequestDeadlineExceeded):
                await ex.call(fn)
            return len(calls), ex.stats.snapshot()["give_ups"]

        calls, give_ups = run_virtual(main())
        assert calls == 1 and give_ups == {CODE_DEADLINE: 1}

    def test_budget_caps_amplification_over_many_requests(self):
        async def main():
            provider = FakeProvider(Always(unavailable()))
            budget = GlobalRetryBudget(ratio=0.1, burst=2, initial=0.0, clock=now)
            ex = RetryExecutor(budget, policy=POLICY, rng=half)
            for _ in range(100):
                with pytest.raises(ProviderFault):
                    await ex.call(lambda: provider.generate("x"))
            return provider.call_count, budget.spent, ex.stats.amplification()

        calls, spent, amplification = run_virtual(main())
        # без бюджета было бы 300 вызовов; с бюджетом 10% — 110
        assert calls == 110
        assert spent == 10
        assert amplification == pytest.approx(budget_amplification_cap(0.1))

    def test_nested_executors_retry_only_at_the_owner(self):
        async def main():
            provider = FakeProvider(Always(unavailable()))
            budget = new_budget(burst=50, clock=now)
            outer = RetryExecutor(budget, policy=POLICY, rng=half, owner="routing")
            inner = RetryExecutor(budget, policy=POLICY, rng=half, owner="sdk")
            seen = []

            async def call_provider():
                seen.append(retry_owner())
                return await provider.generate("x")

            with pytest.raises(ProviderFault):
                await outer.call(lambda: inner.call(call_provider))
            return provider.call_count, seen, outer.stats, inner.stats, budget, retry_owner()

        calls, seen, outer, inner, budget, owner_after = run_virtual(main())
        assert calls == 3, "3 x 3 = 9 вызовов превратились в 3: ретраит только внешний слой"
        assert seen == ["routing"] * 3
        assert outer.attempts == 3 and outer.retries == 2
        assert inner.passthrough == 3 and inner.retries == 0 and inner.amplification() == 1.0
        assert budget.requests == 1 and budget.spent == 2
        assert owner_after is None

    def test_marker_set_inside_call_and_reset_after_failure(self):
        async def main():
            ex = self.make()
            seen = []

            async def fn():
                seen.append(retry_owner())
                raise FakeErr(status=400)

            with pytest.raises(FakeErr):
                await ex.call(fn)
            return seen, retry_owner()

        assert run_virtual(main()) == (["reliability"], None)

    def test_non_idempotent_call_is_not_retried_on_5xx(self):
        async def main():
            provider = FakeProvider(Always(unavailable()))
            ex = self.make()
            with pytest.raises(ProviderFault):
                await ex.call(lambda: provider.generate("x"), idempotent=False)
            first = provider.call_count
            limited = FakeProvider(ByCall.sequence([rate_limited(1.0)]))
            await ex.call(lambda: limited.generate("x"), idempotent=False)
            return first, limited.call_count, ex.stats.snapshot()["give_ups"]

        first, second, give_ups = run_virtual(main())
        assert first == 1 and second == 2
        assert give_ups == {CODE_NOT_IDEMPOTENT: 1}

    def test_exhausted_budget_means_no_retry(self):
        async def main():
            provider = FakeProvider(Always(unavailable()))
            ex = RetryExecutor(GlobalRetryBudget(ratio=0.0, burst=1, initial=0.0, clock=now), policy=POLICY, rng=half)
            with pytest.raises(ProviderFault):
                await ex.call(lambda: provider.generate("x"))
            return provider.call_count, ex.stats.snapshot()["give_ups"]

        calls, give_ups = run_virtual(main())
        assert calls == 1 and give_ups == {CODE_BUDGET_EXHAUSTED: 1}

    def test_injected_sleep_receives_delays(self):
        async def main():
            delays = []

            async def fake_sleep(seconds):
                delays.append(seconds)

            provider = FakeProvider(ByCall.sequence([unavailable(), unavailable()]))
            ex = self.make(sleep=fake_sleep)
            await ex.call(lambda: provider.generate("x"))
            return delays, now()

        delays, elapsed = run_virtual(main())
        assert delays == [pytest.approx(0.1), pytest.approx(0.2)]
        assert elapsed == 0.0

    def test_cancellation_is_not_retried(self):
        async def main():
            provider = FakeProvider(Always(unavailable()))
            ex = self.make()
            task = asyncio.create_task(ex.call(lambda: provider.generate("x")))
            await asyncio.sleep(0.05)  # исполнитель спит между попытками
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            return provider.call_count, retry_owner()

        assert run_virtual(main()) == (1, None)

    def test_stats_snapshot_shape(self):
        stats = RetryStats()
        assert stats.amplification() == 1.0
        stats.record_call()
        stats.record_attempt()
        stats.record_attempt()
        stats.record_decision(RetryDecision(True, "server_error", 0.1))
        stats.record_decision(RetryDecision(False, CODE_BUDGET_EXHAUSTED))
        stats.record_passthrough()
        snap = stats.snapshot()
        assert snap == {
            "calls": 1,
            "attempts": 2,
            "retries": 1,
            "passthrough": 1,
            "amplification": 2.0,
            "retries_by_code": {"server_error": 1},
            "give_ups": {CODE_BUDGET_EXHAUSTED: 1},
        }


@pytest.mark.integration
class TestRetryPolicyIntegration:
    def test_with_real_provider(self):
        pytest.skip("Требует реального провайдера: запускать вручную в уроке 8.3")
