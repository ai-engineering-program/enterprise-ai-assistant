import math
import threading
from datetime import datetime, timezone

import pytest

from app.routing.fallback import (
    FallbackChain,
    FallbackResult,
    ProviderError,
    KIND_CONNECTION,
    KIND_CONTEXT_LENGTH,
    KIND_TIMEOUT,
    ErrorVerdict,
    ACTION_RETRY,
)
from app.routing.latency_guard import DeadlineExceeded
from app.routing.retry import (
    CODE_ATTEMPTS_EXHAUSTED,
    CODE_BUDGET_EXHAUSTED,
    CODE_DEADLINE,
    CODE_NO_BUDGET,
    CODE_NO_TIME,
    CODE_NOT_IDEMPOTENT,
    CODE_PARTIAL,
    VERDICT_RETRY,
    VERDICT_STOP,
    VERDICT_SWITCH,
    AttemptDeadline,
    PartialResponseError,
    RetryBudget,
    RetryPolicy,
    RetryStats,
    RetryVerdict,
    RetryingCaller,
    backoff_delay,
    call_with_retries_and_fallback,
    expected_attempts,
    layered_attempts,
    make_budgets,
    parse_retry_after,
    should_retry,
)

MID = "mid-domestic"
STRONG = "strong-default"
SMALL = "small-local"


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class FakeDeadline:
    def __init__(self, remaining: float) -> None:
        self._remaining = remaining

    def remaining(self) -> float:
        return self._remaining


def rate_limited(retry_after_s: float | None = 0.5) -> ProviderError:
    return ProviderError("429", status=429, retry_after_s=retry_after_s)


def server_error() -> ProviderError:
    return ProviderError("502", status=502)


def judge(error, attempt=1, remaining=10.0, budget="fresh", policy=None, rng=lambda: 0.5, **kwargs):
    if budget == "fresh":
        budget = RetryBudget()
    deadline = None if remaining is None else FakeDeadline(remaining)
    return should_retry(error, attempt, deadline, budget, policy, rng=rng, **kwargs)


@pytest.mark.unit
class TestBackoffDelay:
    def test_upper_bound_doubles_with_each_attempt(self):
        top = lambda: 1.0  # noqa: E731 — «самый длинный» исход разброса
        assert backoff_delay(1, 0.2, 2.0, top) == pytest.approx(0.2)
        assert backoff_delay(2, 0.2, 2.0, top) == pytest.approx(0.4)
        assert backoff_delay(3, 0.2, 2.0, top) == pytest.approx(0.8)

    def test_full_jitter_is_uniform_from_zero(self):
        assert backoff_delay(3, 0.2, 2.0, lambda: 0.0) == 0.0
        assert backoff_delay(3, 0.2, 2.0, lambda: 0.5) == pytest.approx(0.4)

    def test_cap_limits_the_window(self):
        assert backoff_delay(10, 0.2, 2.0, lambda: 1.0) == pytest.approx(2.0)

    def test_huge_attempt_number_does_not_overflow(self):
        assert backoff_delay(5000, 0.2, 2.0, lambda: 1.0) == pytest.approx(2.0)

    def test_rng_is_called_once(self):
        calls = []

        def rng():
            calls.append(1)
            return 0.3

        backoff_delay(2, 0.2, 2.0, rng)
        assert len(calls) == 1

    @pytest.mark.parametrize("attempt, base, cap", [(0, 0.2, 2.0), (1, 0.0, 2.0), (1, -1.0, 2.0), (1, 0.5, 0.2)])
    def test_invalid_arguments(self, attempt, base, cap):
        with pytest.raises(ValueError):
            backoff_delay(attempt, base, cap, lambda: 0.5)

    def test_synchronized_clients_are_spread(self):
        # 200 клиентов упали в один момент. Фиксированная пауза даёт одну точку, полный разброс — много разных.
        import random

        rng = random.Random(7)
        delays = {round(backoff_delay(1, 0.2, 2.0, rng.random), 6) for _ in range(200)}
        assert len(delays) > 150
        assert max(delays) <= 0.2


@pytest.mark.unit
class TestParseRetryAfter:
    NOW = datetime(2026, 12, 10, 13, 12, 0, tzinfo=timezone.utc)

    @pytest.mark.parametrize("raw, expected", [("2", 2.0), (" 0.5 ", 0.5), ("0", 0.0), ("30", 30.0)])
    def test_seconds(self, raw, expected):
        assert parse_retry_after(raw) == expected

    @pytest.mark.parametrize("raw", [None, "", "  ", "скоро", "-1", "nan", "inf"])
    def test_garbage_is_none(self, raw):
        assert parse_retry_after(raw) is None

    def test_http_date_in_future(self):
        assert parse_retry_after("Thu, 10 Dec 2026 13:12:30 GMT", now=self.NOW) == pytest.approx(30.0)

    def test_http_date_in_past_is_zero(self):
        assert parse_retry_after("Thu, 10 Dec 2026 13:00:00 GMT", now=self.NOW) == 0.0


@pytest.mark.unit
class TestAmplification:
    def test_no_failures_one_attempt(self):
        assert expected_attempts(0.0, 5) == 1.0

    def test_everything_fails_all_attempts_are_made(self):
        assert expected_attempts(1.0, 5) == 5.0
        assert expected_attempts(1.0, 3) == 3.0

    def test_values_from_the_lesson(self):
        assert expected_attempts(0.5, 3) == pytest.approx(1.75)
        assert expected_attempts(0.8, 5) == pytest.approx(3.3616)
        assert expected_attempts(0.96, 5) == pytest.approx(4.61568)

    def test_single_attempt_never_amplifies(self):
        assert expected_attempts(0.9, 1) == 1.0

    @pytest.mark.parametrize("p, n", [(-0.1, 3), (1.1, 3), (0.5, 0)])
    def test_invalid(self, p, n):
        with pytest.raises(ValueError):
            expected_attempts(p, n)

    def test_layers_multiply(self):
        assert layered_attempts([3, 3, 2]) == 18
        assert layered_attempts([3, 3, 2, 2]) == 36
        assert layered_attempts([]) == 1
        assert layered_attempts([1, 1]) == 1

    def test_layer_below_one_is_error(self):
        with pytest.raises(ValueError):
            layered_attempts([3, 0])


@pytest.mark.unit
class TestRetryPolicy:
    def test_defaults_of_the_lesson(self):
        p = RetryPolicy()
        assert (p.max_attempts, p.base_s, p.cap_s, p.connection_retries) == (3, 0.2, 2.0, 1)
        assert p.retry_after_max_s == 1.0

    @pytest.mark.parametrize(
        "kwargs",
        [{"max_attempts": 0}, {"base_s": 0}, {"base_s": 1.0, "cap_s": 0.5}, {"expected_call_s": -1}, {"connection_retries": -1}],
    )
    def test_invalid(self, kwargs):
        with pytest.raises(ValueError):
            RetryPolicy(**kwargs)


@pytest.mark.unit
class TestRetryBudget:
    def test_starts_full(self):
        b = RetryBudget(ratio=0.1, burst=10)
        assert b.tokens == pytest.approx(10.0)
        assert sum(b.try_spend() for _ in range(15)) == 10

    def test_ten_requests_earn_exactly_one_retry(self):
        b = RetryBudget(ratio=0.1, burst=10, initial=0.0)
        assert b.try_spend() is False
        for _ in range(10):
            b.on_request()
        assert b.try_spend() is True      # 10 × 0,1 в float даёт 0,9999999999999999 — это тоже «один жетон»
        assert b.try_spend() is False

    def test_burst_is_the_ceiling(self):
        b = RetryBudget(ratio=0.5, burst=4)
        for _ in range(1000):
            b.on_request()
        assert b.tokens == pytest.approx(4.0)

    def test_retries_are_at_most_ten_percent_of_requests(self):
        b = RetryBudget(ratio=0.1, burst=10, initial=0.0)
        allowed = 0
        for _ in range(1000):
            b.on_request()
            if b.try_spend():       # каждый запрос «упал» и просит повтор
                allowed += 1
        assert 99 <= allowed <= 100

    def test_min_rate_refills_by_time(self):
        clock = FakeClock()
        b = RetryBudget(ratio=0.0, burst=5, min_rate_per_s=0.5, clock=clock, initial=0.0)
        assert b.try_spend() is False
        clock.advance(4.0)
        assert b.tokens == pytest.approx(2.0)
        assert b.try_spend() and b.try_spend()
        assert b.try_spend() is False

    def test_time_refill_is_capped_and_ignores_clock_going_back(self):
        clock = FakeClock()
        b = RetryBudget(ratio=0.0, burst=3, min_rate_per_s=1.0, clock=clock, initial=0.0)
        clock.advance(100.0)
        assert b.tokens == pytest.approx(3.0)
        clock.advance(-50.0)
        assert b.tokens == pytest.approx(3.0)

    def test_without_min_rate_time_changes_nothing(self):
        clock = FakeClock()
        b = RetryBudget(ratio=0.1, burst=10, clock=clock, initial=0.0)
        clock.advance(3600.0)
        assert b.tokens == 0.0

    def test_try_spend_with_cost(self):
        b = RetryBudget(ratio=0.0, burst=5, initial=3.0)
        assert b.try_spend(2.0) is True
        assert b.try_spend(2.0) is False
        assert b.try_spend(1.0) is True

    @pytest.mark.parametrize("kwargs", [{"ratio": 1.5}, {"ratio": -0.1}, {"burst": 0.5}, {"min_rate_per_s": -1}])
    def test_invalid_arguments(self, kwargs):
        with pytest.raises(ValueError):
            RetryBudget(**kwargs)

    def test_invalid_cost(self):
        with pytest.raises(ValueError):
            RetryBudget().try_spend(0)

    def test_threads_never_overspend(self):
        b = RetryBudget(ratio=0.0, burst=100, initial=100.0)
        wins = []

        def worker():
            got = sum(1 for _ in range(50) if b.try_spend())
            wins.append(got)

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert sum(wins) == 100

    def test_snapshot_counts(self):
        b = RetryBudget(ratio=0.1, burst=2)
        b.on_request()
        b.try_spend()
        b.try_spend()
        b.try_spend()
        snap = b.snapshot()
        assert snap["requests"] == 1
        assert snap["spent"] == 2
        assert snap["denied"] == 1

    def test_make_budgets_are_independent(self):
        budgets = make_budgets([MID, STRONG], ratio=0.1, burst=2)
        assert set(budgets) == {MID, STRONG}
        assert budgets[MID] is not budgets[STRONG]
        budgets[MID].try_spend()
        budgets[MID].try_spend()
        assert budgets[MID].try_spend() is False
        assert budgets[STRONG].try_spend() is True


@pytest.mark.unit
class TestAttemptDeadline:
    def test_unbounded(self):
        d = AttemptDeadline(None, None)
        assert math.isinf(d.remaining())
        assert d.call_timeout() is None

    def test_only_timeout_counts_down(self):
        clock = FakeClock()
        d = AttemptDeadline(None, 3.0, clock)
        assert d.remaining() == pytest.approx(3.0)
        clock.advance(1.0)
        assert d.remaining() == pytest.approx(2.0)
        assert d.call_timeout() == pytest.approx(2.0)

    def test_only_request_deadline(self):
        d = AttemptDeadline(lambda: 5.0, None)
        assert d.remaining() == 5.0

    def test_smaller_of_two_wins(self):
        clock = FakeClock()
        assert AttemptDeadline(lambda: 5.0, 3.0, clock).remaining() == pytest.approx(3.0)
        assert AttemptDeadline(lambda: 1.0, 3.0, clock).remaining() == pytest.approx(1.0)

    def test_never_negative(self):
        clock = FakeClock()
        d = AttemptDeadline(None, 1.0, clock)
        clock.advance(5.0)
        assert d.remaining() == 0.0

    def test_invalid_timeout(self):
        with pytest.raises(ValueError):
            AttemptDeadline(None, 0.0)


@pytest.mark.unit
class TestShouldRetry:
    def test_short_429_is_retried_after_retry_after_plus_jitter(self):
        v = judge(rate_limited(0.5), attempt=1, rng=lambda: 0.5)
        assert v.action == VERDICT_RETRY
        assert v.code == "rate_limited"
        assert v.delay_s == pytest.approx(0.5 + 0.5 * 0.2)

    def test_delay_never_shorter_than_retry_after(self):
        v = judge(rate_limited(0.8), attempt=1, rng=lambda: 0.0)
        assert v.delay_s == pytest.approx(0.8)

    def test_second_retry_has_wider_jitter_window(self):
        v = judge(rate_limited(0.5), attempt=2, rng=lambda: 1.0)
        assert v.delay_s == pytest.approx(0.5 + 0.4)

    def test_long_retry_after_means_switch(self):
        budget = RetryBudget()
        v = judge(rate_limited(2.0), budget=budget)
        assert v.action == VERDICT_SWITCH
        assert v.code == "rate_limited"
        assert budget.tokens == pytest.approx(10.0)

    def test_429_without_retry_after_means_switch(self):
        assert judge(rate_limited(None)).action == VERDICT_SWITCH

    def test_policy_can_tighten_retry_after_limit(self):
        v = judge(rate_limited(0.5), policy=RetryPolicy(retry_after_max_s=0.3))
        assert v.action == VERDICT_SWITCH

    def test_connection_error_is_retried_once(self):
        err = ProviderError("reset", kind=KIND_CONNECTION)
        first = judge(err, attempt=1, rng=lambda: 0.5)
        assert first.action == VERDICT_RETRY
        assert first.delay_s == pytest.approx(0.1)
        second = judge(err, attempt=2)
        assert second.action == VERDICT_SWITCH
        assert second.code == "connection"

    def test_builtin_connection_error_is_retried_once(self):
        assert judge(ConnectionResetError("reset")).action == VERDICT_RETRY

    def test_connection_retries_come_from_policy(self):
        err = ProviderError("reset", kind=KIND_CONNECTION)
        policy = RetryPolicy(max_attempts=4, connection_retries=2)
        assert judge(err, attempt=2, policy=policy).action == VERDICT_RETRY
        assert judge(err, attempt=3, policy=policy).action == VERDICT_SWITCH

    @pytest.mark.parametrize(
        "error, code",
        [
            (server_error(), "server_error"),
            (ProviderError("t", kind=KIND_TIMEOUT), "timeout"),
            (TimeoutError("t"), "timeout"),
        ],
    )
    def test_provider_failures_mean_switch_not_retry(self, error, code):
        v = judge(error)
        assert (v.action, v.code) == (VERDICT_SWITCH, code)

    @pytest.mark.parametrize(
        "error, code",
        [
            (ProviderError("x", status=400), "bad_request"),
            (ProviderError("x", status=422), "bad_request"),
            (ProviderError("x", status=401), "auth"),
            (ProviderError("x", status=402), "insufficient_balance"),
            (ProviderError("x", status=404), "model_not_found"),
            (DeadlineExceeded("срок"), "deadline_exceeded"),
            (KeyError("баг"), "unknown_error"),
        ],
    )
    def test_our_own_errors_and_deadline_mean_stop(self, error, code):
        budget = RetryBudget()
        v = judge(error, budget=budget)
        assert (v.action, v.code) == (VERDICT_STOP, code)
        assert budget.tokens == pytest.approx(10.0)

    def test_context_length_means_switch(self):
        v = judge(ProviderError("big", kind=KIND_CONTEXT_LENGTH))
        assert (v.action, v.code) == (VERDICT_SWITCH, "context_length")

    def test_attempts_are_limited(self):
        policy = RetryPolicy(max_attempts=3)
        assert judge(rate_limited(0.5), attempt=2, policy=policy).action == VERDICT_RETRY
        v = judge(rate_limited(0.5), attempt=3, policy=policy)
        assert (v.action, v.code) == (VERDICT_SWITCH, CODE_ATTEMPTS_EXHAUSTED)

    def test_single_attempt_policy_never_retries(self):
        v = judge(rate_limited(0.5), policy=RetryPolicy(max_attempts=1))
        assert v.action == VERDICT_SWITCH

    def test_expired_deadline_stops(self):
        v = judge(rate_limited(0.5), remaining=0.0)
        assert (v.action, v.code) == (VERDICT_STOP, CODE_DEADLINE)

    def test_not_enough_time_for_pause_and_call_means_switch(self):
        v = judge(rate_limited(0.5), remaining=1.0, rng=lambda: 0.5)   # 0,6 с паузы + 1,0 с вызова > 1,0
        assert (v.action, v.code) == (VERDICT_SWITCH, CODE_NO_TIME)

    def test_exactly_enough_time_is_enough(self):
        policy = RetryPolicy(base_s=0.25, expected_call_s=1.0)
        err = ProviderError("reset", kind=KIND_CONNECTION)
        assert judge(err, remaining=1.125, policy=policy, rng=lambda: 0.5).action == VERDICT_RETRY
        assert judge(err, remaining=1.124, policy=policy, rng=lambda: 0.5).action == VERDICT_SWITCH

    def test_expected_call_time_can_be_overridden(self):
        err = rate_limited(0.5)
        assert judge(err, remaining=3.0, expected_call_s=2.89).action == VERDICT_SWITCH
        assert judge(err, remaining=3.0, expected_call_s=0.74).action == VERDICT_RETRY

    def test_no_deadline_means_no_time_limit(self):
        assert judge(rate_limited(0.5), remaining=None).action == VERDICT_RETRY

    def test_budget_is_spent_only_by_a_real_retry(self):
        budget = RetryBudget(ratio=0.1, burst=10)
        assert judge(rate_limited(0.5), budget=budget).action == VERDICT_RETRY
        assert budget.tokens == pytest.approx(9.0)
        judge(rate_limited(0.5), remaining=0.2, budget=budget)     # не хватило срока
        assert budget.tokens == pytest.approx(9.0)

    def test_empty_budget_means_switch(self):
        budget = RetryBudget(ratio=0.1, burst=10, initial=0.0)
        v = judge(rate_limited(0.5), budget=budget)
        assert (v.action, v.code) == (VERDICT_SWITCH, CODE_BUDGET_EXHAUSTED)

    def test_missing_budget_means_switch(self):
        v = judge(rate_limited(0.5), budget=None)
        assert (v.action, v.code) == (VERDICT_SWITCH, CODE_NO_BUDGET)

    def test_partial_response_is_never_retried(self):
        budget = RetryBudget()
        v = judge(PartialResponseError("обрыв", delivered_chars=40), budget=budget)
        assert (v.action, v.code) == (VERDICT_STOP, CODE_PARTIAL)
        assert budget.tokens == pytest.approx(10.0)

    def test_break_before_first_character_is_like_connection_error(self):
        assert judge(PartialResponseError("обрыв", delivered_chars=0)).action == VERDICT_RETRY

    def test_non_idempotent_call_retries_only_rejection_before_work(self):
        assert judge(rate_limited(0.5), idempotent=False).action == VERDICT_RETRY
        for error in (server_error(), TimeoutError("t"), ConnectionResetError("r")):
            v = judge(error, idempotent=False)
            assert (v.action, v.code) == (VERDICT_STOP, CODE_NOT_IDEMPOTENT)

    def test_non_idempotent_does_not_hide_fatal_codes(self):
        v = judge(ProviderError("x", status=400), idempotent=False)
        assert v.code == "bad_request"

    def test_classifier_is_injectable(self):
        fake = lambda error: ErrorVerdict(ACTION_RETRY, "rate_limited", 0.1)  # noqa: E731
        v = judge(RuntimeError("что угодно"), classify=fake, rng=lambda: 0.0)
        assert v.action == VERDICT_RETRY
        assert v.delay_s == pytest.approx(0.1)

    def test_attempt_must_be_positive(self):
        with pytest.raises(ValueError):
            judge(rate_limited(0.5), attempt=0)


class Scripted:
    """Клиент модели-заглушка: по очереди возвращает значения или бросает ошибки; запоминает вызовы."""

    def __init__(self, outcomes, clock: FakeClock | None = None, duration: float = 0.0) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[tuple[str, float | None]] = []
        self.clock = clock
        self.duration = duration

    def __call__(self, model, timeout):
        self.calls.append((model, timeout))
        if self.clock is not None:
            self.clock.advance(self.duration)
        item = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        if isinstance(item, BaseException):
            raise item
        return item


class Sleeper:
    def __init__(self, clock: FakeClock | None = None) -> None:
        self.pauses: list[float] = []
        self.clock = clock

    def __call__(self, seconds):
        self.pauses.append(seconds)
        if self.clock is not None:
            self.clock.advance(seconds)


def make_caller(call, budgets=None, *, policy=None, sleep=None, clock=None, **kwargs):
    clock = clock or FakeClock()
    sleep = sleep or Sleeper(clock)
    budgets = {MID: RetryBudget(clock=clock), STRONG: RetryBudget(clock=clock)} if budgets is None else budgets
    return RetryingCaller(call, budgets, policy=policy, sleep=sleep, rng=lambda: 0.5, clock=clock, **kwargs), sleep


@pytest.mark.unit
class TestRetryingCaller:
    def test_success_without_retry(self):
        call = Scripted(["ответ"])
        caller, sleep = make_caller(call)
        assert caller(MID, 5.0) == "ответ"
        assert len(call.calls) == 1
        assert sleep.pauses == []

    def test_every_logical_call_counts_as_request_for_budget(self):
        clock = FakeClock()
        budgets = {MID: RetryBudget(ratio=0.1, burst=10, initial=0.0, clock=clock)}
        caller, _ = make_caller(Scripted(["ok"]), budgets, clock=clock)
        for _ in range(5):
            caller(MID, 5.0)
        assert budgets[MID].snapshot()["requests"] == 5

    def test_short_429_then_success(self):
        call = Scripted([rate_limited(0.5), "ответ"])
        caller, sleep = make_caller(call)
        assert caller(MID, 5.0) == "ответ"
        assert len(call.calls) == 2
        assert sleep.pauses == [pytest.approx(0.6)]
        assert caller.retries == {MID: 1}

    def test_gives_up_after_max_attempts_with_the_last_error(self):
        err = rate_limited(0.5)
        call = Scripted([err])
        caller, sleep = make_caller(call, policy=RetryPolicy(max_attempts=3))
        with pytest.raises(ProviderError) as info:
            caller(MID, 10.0)
        assert info.value is err
        assert len(call.calls) == 3
        assert len(sleep.pauses) == 2
        assert caller.retries == {MID: 2}

    def test_pauses_grow(self):
        call = Scripted([rate_limited(0.5)])
        caller, sleep = make_caller(call, policy=RetryPolicy(max_attempts=3))
        with pytest.raises(ProviderError):
            caller(MID, 10.0)
        assert sleep.pauses == [pytest.approx(0.5 + 0.1), pytest.approx(0.5 + 0.2)]

    def test_fatal_error_is_raised_at_once(self):
        call = Scripted([ProviderError("x", status=400)])
        caller, sleep = make_caller(call)
        with pytest.raises(ProviderError):
            caller(MID, 5.0)
        assert len(call.calls) == 1
        assert sleep.pauses == []

    def test_provider_failure_is_not_retried(self):
        call = Scripted([server_error()])
        caller, sleep = make_caller(call)
        with pytest.raises(ProviderError):
            caller(MID, 5.0)
        assert len(call.calls) == 1

    def test_empty_budget_means_no_retry(self):
        clock = FakeClock()
        budgets = {MID: RetryBudget(ratio=0.0, burst=1, initial=0.0, clock=clock)}
        stats = RetryStats()
        call = Scripted([rate_limited(0.5)])
        caller, _ = make_caller(call, budgets, clock=clock, stats=stats)
        with pytest.raises(ProviderError):
            caller(MID, 5.0)
        assert len(call.calls) == 1
        assert stats.snapshot()["budget_denied"] == 1

    def test_model_without_budget_is_never_retried(self):
        call = Scripted([rate_limited(0.5)])
        caller, _ = make_caller(call, budgets={})
        with pytest.raises(ProviderError):
            caller(MID, 5.0)
        assert len(call.calls) == 1

    def test_timeout_of_each_attempt_is_what_is_left_of_the_slice(self):
        clock = FakeClock()
        call = Scripted([rate_limited(0.5), "ok"], clock=clock, duration=0.3)
        caller, _ = make_caller(call, clock=clock)
        caller(MID, 4.0)
        assert call.calls[0][1] == pytest.approx(4.0)
        assert call.calls[1][1] == pytest.approx(4.0 - 0.3 - 0.6 - 0.0)

    def test_request_deadline_limits_retries(self):
        call = Scripted([rate_limited(0.5)])
        caller, sleep = make_caller(call, remaining_s=lambda: 1.2, expected_call_s=1.0)
        with pytest.raises(ProviderError):
            caller(MID, 10.0)
        assert len(call.calls) == 1
        assert sleep.pauses == []

    def test_slice_limits_retries_even_if_request_deadline_is_far(self):
        call = Scripted([rate_limited(0.5)])
        caller, _ = make_caller(call, remaining_s=lambda: 100.0, expected_call_s=2.89)
        with pytest.raises(ProviderError):
            caller(MID, 1.5)
        assert len(call.calls) == 1

    def test_non_idempotent_call_is_not_repeated_after_timeout(self):
        call = Scripted([TimeoutError("t")])
        caller, _ = make_caller(call, idempotent=False)
        with pytest.raises(TimeoutError):
            caller(MID, 5.0)
        assert len(call.calls) == 1

    def test_stats_see_every_decision(self):
        stats = RetryStats()
        call = Scripted([rate_limited(0.5), rate_limited(0.5), "ok"])
        caller, _ = make_caller(call, stats=stats)
        caller(MID, 10.0)
        assert stats.retries(MID) == 2

    def test_keyboard_interrupt_is_not_swallowed(self):
        call = Scripted([KeyboardInterrupt()])
        caller, _ = make_caller(call)
        with pytest.raises(KeyboardInterrupt):
            caller(MID, 5.0)
        assert len(call.calls) == 1


def per_model(**outcomes):
    """Клиент, у которого для каждой модели своя очередь исходов."""
    scripts = {name: Scripted(items) for name, items in outcomes.items()}

    def call(model, timeout):
        return scripts[model](model, timeout)

    call.scripts = scripts  # type: ignore[attr-defined]
    return call


@pytest.mark.unit
class TestRetriesWithFallback:
    CHAIN = FallbackChain(MID, (STRONG, SMALL))

    def run(self, call, *, budgets=None, clock=None, **kwargs):
        clock = clock or FakeClock()
        sleep = kwargs.pop("sleep", None) or Sleeper(clock)
        budgets = budgets if budgets is not None else make_budgets([MID, STRONG, SMALL], clock=clock)
        result = call_with_retries_and_fallback(
            self.CHAIN, call, budgets=budgets, sleep=sleep, rng=lambda: 0.5, clock=clock, **kwargs
        )
        return result, sleep

    def test_retry_on_same_model_keeps_primary(self):
        call = per_model(**{MID: [rate_limited(0.5), "ответ"]})
        result, _ = self.run(call)
        assert isinstance(result, FallbackResult)
        assert result.ok and result.model == MID and not result.degraded
        assert result.reason == f"retried:{MID}:1"

    def test_clean_answer_has_empty_reason(self):
        result, _ = self.run(per_model(**{MID: ["ответ"]}))
        assert result.ok and result.reason == ""

    def test_long_retry_after_switches_without_waiting(self):
        call = per_model(**{MID: [rate_limited(2.0)], STRONG: ["ответ сильной"]})
        result, sleep = self.run(call)
        assert result.ok and result.model == STRONG and result.degraded
        assert result.reason == f"failed:{MID}:rate_limited;served_by:{STRONG}"
        assert sleep.pauses == []
        assert len(call.scripts[MID].calls) == 1

    def test_retries_then_switch(self):
        call = per_model(**{MID: [rate_limited(0.5)], STRONG: ["ответ"]})
        result, sleep = self.run(call, policy=RetryPolicy(max_attempts=3))
        assert result.model == STRONG
        assert result.reason == f"retried:{MID}:2;failed:{MID}:rate_limited;served_by:{STRONG}"
        assert len(call.scripts[MID].calls) == 3
        assert len(sleep.pauses) == 2

    def test_empty_budget_switches_immediately(self):
        clock = FakeClock()
        budgets = make_budgets([MID, STRONG, SMALL], ratio=0.0, burst=1, clock=clock)
        for b in budgets.values():
            b.try_spend()
        call = per_model(**{MID: [rate_limited(0.5)], STRONG: ["ответ"]})
        result, sleep = self.run(call, budgets=budgets, clock=clock)
        assert result.model == STRONG
        assert result.reason == f"failed:{MID}:rate_limited;served_by:{STRONG}"
        assert sleep.pauses == []

    def test_fatal_error_stops_the_whole_chain(self):
        call = per_model(**{MID: [ProviderError("x", status=400)], STRONG: ["ответ"]})
        result, _ = self.run(call)
        assert not result.ok
        assert result.stop_code == "bad_request"
        assert len(call.scripts[STRONG].calls) == 0

    def test_unknown_error_does_not_raise(self):
        call = per_model(**{MID: [KeyError("баг")]})
        result, _ = self.run(call)
        assert not result.ok and result.stop_code == "unknown_error"

    def test_budget_protects_the_provider(self):
        # Провайдер отвечает 429 всегда. Без бюджета каждый запрос сделал бы 3 попытки; с бюджетом 10% и запасом 10
        # к провайдеру уходит не больше 200 + 10 + 0,1 × 200 = 230 попыток.
        clock = FakeClock()
        budgets = make_budgets([MID, STRONG, SMALL], ratio=0.1, burst=10, clock=clock)
        call = per_model(**{MID: [rate_limited(0.5)], STRONG: ["ответ"]})
        for _ in range(200):
            result, _ = self.run(call, budgets=budgets, clock=clock)
            assert result.ok and result.model == STRONG
        assert len(call.scripts[MID].calls) <= 230
        assert len(call.scripts[MID].calls) >= 200

    def test_deadline_decides_between_retry_and_switch(self):
        # Средний запрос: срок 6,76 с, звену достаётся половина (3,38 с). Ответ 429 пришёл за 0,3 с, Retry-After 1 с.
        # Пауза ≈ 1,1 с, а вызов средней занимает ≈ 2,89 с: в остаток звена (3,08 с) это не помещается.
        clock = FakeClock()
        start = clock()
        call = per_model(**{MID: [rate_limited(1.0)], STRONG: ["ответ"]})
        call.scripts[MID].clock = clock
        call.scripts[MID].duration = 0.3
        result, sleep = self.run(
            call, clock=clock, remaining_s=lambda: 6.76 - (clock() - start), expected_call_s=2.89
        )
        assert result.model == STRONG
        assert sleep.pauses == []
        assert "retried" not in result.reason

    def test_same_scene_with_a_short_expected_call_retries(self):
        clock = FakeClock()
        start = clock()
        call = per_model(**{MID: [rate_limited(1.0), "ответ"]})
        call.scripts[MID].clock = clock
        call.scripts[MID].duration = 0.3
        result, sleep = self.run(
            call, clock=clock, remaining_s=lambda: 6.76 - (clock() - start), expected_call_s=0.5
        )
        assert result.model == MID
        assert len(sleep.pauses) == 1
        assert result.reason == f"retried:{MID}:1"

    def test_stats_are_collected(self):
        stats = RetryStats()
        call = per_model(**{MID: [rate_limited(0.5), "ответ"]})
        self.run(call, stats=stats)
        assert stats.snapshot()["retries"] == {MID: 1}


@pytest.mark.unit
class TestRetryStats:
    def test_snapshot_is_sorted_and_split_by_action(self):
        s = RetryStats()
        s.record(MID, RetryVerdict(VERDICT_RETRY, "rate_limited", 0.5))
        s.record(MID, RetryVerdict(VERDICT_RETRY, "rate_limited", 0.5))
        s.record(STRONG, RetryVerdict(VERDICT_SWITCH, "timeout"))
        s.record(MID, RetryVerdict(VERDICT_SWITCH, CODE_BUDGET_EXHAUSTED))
        s.record(SMALL, RetryVerdict(VERDICT_STOP, "bad_request"))
        snap = s.snapshot()
        assert snap["retries"] == {MID: 2}
        assert snap["switches"] == {f"{MID}:{CODE_BUDGET_EXHAUSTED}": 1, f"{STRONG}:timeout": 1}
        assert snap["stops"] == {f"{SMALL}:bad_request": 1}
        assert snap["budget_denied"] == 1
        assert list(snap["switches"]) == sorted(snap["switches"])

    def test_retries_of_unknown_model_is_zero(self):
        assert RetryStats().retries("нет такой") == 0

    def test_empty_snapshot(self):
        assert RetryStats().snapshot() == {"retries": {}, "switches": {}, "stops": {}, "budget_denied": 0}


@pytest.mark.integration
class TestRetryWithRealProvider:
    """Нужен настоящий клиент модели и ключи. Запуск вручную: pytest -m integration"""

    def test_real_client_does_not_retry_inside_sdk(self):
        pytest.skip("Требует ключей провайдера: убедитесь, что max_retries=0 в SDK, и посчитайте попытки на стороне заглушки")
