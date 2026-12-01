import asyncio
import random

import pytest

from app.reliability.chaos import (
    BACKUP,
    CAUSE_AMPLIFICATION,
    CAUSE_NO_SHEDDING,
    CAUSE_NO_TIME,
    CAUSE_NOT_OPENED,
    CAUSE_OVER_SHEDDING,
    CHECK_ADMITTED_SERVED,
    CHECK_AMPLIFICATION,
    CHECK_BUDGET,
    CHECK_CALLS,
    CHECK_DEGRADED,
    CHECK_OK,
    CHECK_P95,
    CHECK_SERVED,
    CHECK_SHED,
    DEFAULT_SLO,
    HARDENED_CONFIG,
    NAIVE_CONFIG,
    PRIMARY,
    PROT_ADMISSION,
    PROT_BREAKER,
    PROT_FALLBACK,
    PROT_RETRY,
    VERDICT_CONFIRMED,
    VERDICT_REFUTED,
    BlastRadius,
    ChaosReport,
    ChaosScenario,
    ChaosTarget,
    CheckResult,
    Criteria,
    Evidence,
    GuardedProvider,
    HandlerResult,
    Hypothesis,
    Metrics,
    ProviderEvidence,
    RequestOutcome,
    StackConfig,
    StackEnv,
    abort_reason,
    build_reference_stack,
    build_report,
    burst_arrivals,
    diagnose,
    evaluate,
    merge_arrivals,
    percentile,
    reference_factory,
    render_report,
    run_chaos,
    run_scenario,
    standard_scenarios,
    steady_arrivals,
    summarize,
)
from app.reliability.circuit_breaker import STATE_OPEN, BreakerConfig, BreakerRegistry, CircuitOpenError
from app.reliability.faults import ByTime, Delay, FakeProvider, Ok, rate_limited, server_error, unavailable
from app.reliability.retry_policy import GlobalRetryBudget, RetryExecutor
from app.reliability.slo import (
    OUTCOME_DEGRADED,
    OUTCOME_ERROR,
    OUTCOME_OK,
    OUTCOME_SLOW,
    AvailabilitySLO,
)
from app.reliability.vtime import now, run_virtual


def _run(coro):
    """Сценарий под страховочным таймаутом: взаимная блокировка даёт падение, а не зависание."""

    async def guarded():
        return await asyncio.wait_for(coro, timeout=100_000)

    return run_virtual(guarded())


def _out(index, outcome=OUTCOME_OK, latency=0.1, shed=False, detail=""):
    return RequestOutcome(index, float(index), latency, outcome, detail, shed)


def _metrics(**kw):
    base = dict(
        total=100,
        admitted=100,
        served=100,
        ok=100,
        degraded=0,
        shed=0,
        served_share=1.0,
        admitted_served_share=1.0,
        ok_share=1.0,
        degraded_share=0.0,
        shed_share=0.0,
        p95_s=0.5,
        max_latency_s=1.0,
        provider_calls=100,
        amplification=1.0,
        budget_consumed=0.0,
    )
    base.update(kw)
    return Metrics(**base)


def _check(name, passed, op="min"):
    return CheckResult(name, op, 1.0, 0.5, passed)


def _names(findings):
    return [(f.protection, f.cause, f.subject) for f in findings]


# ---------------------------------------------------------------- задание 1: измерения, критерии, диагноз, отчёт


@pytest.mark.unit
class TestPercentile:
    def test_nearest_rank(self):
        values = list(range(1, 11))
        assert percentile(values, 0.5) == 5
        assert percentile(values, 0.9) == 9
        assert percentile(values, 1.0) == 10
        assert percentile(values, 0.0) == 1

    def test_float_noise_does_not_shift_rank(self):
        # 0.55 * 100 = 55.00000000000001 без округления: ранг стал бы 56, а правильный — 55
        assert percentile(list(range(1, 101)), 0.55) == 55
        assert percentile(list(range(1, 201)), 0.29) == 58

    def test_unsorted_input_is_not_mutated(self):
        values = [3.0, 1.0, 2.0]
        assert percentile(values, 0.5) == 2.0
        assert values == [3.0, 1.0, 2.0]

    def test_empty_and_single(self):
        assert percentile([], 0.95) == 0.0
        assert percentile([4.2], 0.95) == 4.2

    @pytest.mark.parametrize("q", [-0.1, 1.1])
    def test_bad_q(self, q):
        with pytest.raises(ValueError):
            percentile([1.0], q)


@pytest.mark.unit
class TestSummarize:
    def test_shares_and_counts(self):
        outcomes = (
            [_out(i, OUTCOME_OK, 0.2) for i in range(6)]
            + [_out(6 + i, OUTCOME_DEGRADED, 0.4) for i in range(2)]
            + [_out(8, OUTCOME_ERROR, 5.0)]
            + [_out(9, OUTCOME_ERROR, 0.0, shed=True)]
        )
        m = summarize(outcomes, provider_calls=18, slo=DEFAULT_SLO)
        assert (m.total, m.admitted, m.served, m.ok, m.degraded, m.shed) == (10, 9, 8, 6, 2, 1)
        assert m.served_share == pytest.approx(0.8)
        assert m.admitted_served_share == pytest.approx(8 / 9)
        assert m.ok_share == pytest.approx(0.6)
        assert m.degraded_share == pytest.approx(0.2)
        assert m.shed_share == pytest.approx(0.1)
        assert m.provider_calls == 18
        assert m.amplification == pytest.approx(2.0)
        assert m.max_latency_s == 5.0

    def test_p95_covers_all_requests_including_failures(self):
        outcomes = [_out(i, OUTCOME_OK, 0.1) for i in range(19)] + [_out(19, OUTCOME_ERROR, 9.0)]
        m = summarize(outcomes, provider_calls=20, slo=DEFAULT_SLO)
        assert m.p95_s == pytest.approx(0.1)
        outcomes = [_out(i, OUTCOME_OK, 0.1) for i in range(18)] + [_out(18, OUTCOME_ERROR, 9.0), _out(19, OUTCOME_ERROR, 9.0)]
        assert summarize(outcomes, provider_calls=20, slo=DEFAULT_SLO).p95_s == pytest.approx(9.0)

    def test_budget_consumed_uses_slo_error_budget(self):
        # цель 0.95: на 100 запросов бюджет 5 плохих; плохих 10 -> израсходовано 200%
        outcomes = [_out(i) for i in range(90)] + [_out(90 + i, OUTCOME_ERROR) for i in range(10)]
        m = summarize(outcomes, provider_calls=100, slo=DEFAULT_SLO)
        assert m.budget_consumed == pytest.approx(2.0)

    def test_served_follows_slo_good_outcomes(self):
        strict = AvailabilitySLO("strict", 0.9, period_s=3600.0, good_outcomes=frozenset({OUTCOME_OK}))
        outcomes = [_out(0, OUTCOME_OK), _out(1, OUTCOME_DEGRADED), _out(2, OUTCOME_SLOW), _out(3, OUTCOME_ERROR)]
        m = summarize(outcomes, provider_calls=4, slo=strict)
        assert m.served == 1
        assert m.served_share == pytest.approx(0.25)
        assert m.degraded == 1

    def test_all_shed_has_zero_admitted_share_and_amplification(self):
        outcomes = [_out(i, OUTCOME_ERROR, 0.0, shed=True) for i in range(5)]
        m = summarize(outcomes, provider_calls=0, slo=DEFAULT_SLO)
        assert m.admitted == 0
        assert m.admitted_served_share == 0.0
        assert m.amplification == 0.0
        assert m.shed_share == 1.0

    def test_empty_run(self):
        m = summarize([], provider_calls=0, slo=DEFAULT_SLO)
        assert m.total == 0
        assert m.served_share == 0.0
        assert m.p95_s == 0.0
        assert m.max_latency_s == 0.0
        assert m.budget_consumed == 0.0

    def test_negative_provider_calls_rejected(self):
        with pytest.raises(ValueError):
            summarize([_out(0)], provider_calls=-1, slo=DEFAULT_SLO)


@pytest.mark.unit
class TestEvaluate:
    def test_only_declared_criteria_are_checked_in_fixed_order(self):
        criteria = Criteria(max_p95_s=2.0, min_served_share=0.9, max_provider_calls=150)
        checks = evaluate(criteria, _metrics())
        assert [c.name for c in checks] == [CHECK_SERVED, CHECK_P95, CHECK_CALLS]
        assert all(c.passed for c in checks)

    def test_min_and_max_semantics(self):
        criteria = Criteria(min_served_share=0.9, max_p95_s=2.0)
        checks = {c.name: c for c in evaluate(criteria, _metrics(served_share=0.8, p95_s=3.0))}
        assert checks[CHECK_SERVED].op == "min" and not checks[CHECK_SERVED].passed
        assert checks[CHECK_P95].op == "max" and not checks[CHECK_P95].passed
        assert checks[CHECK_SERVED].limit == 0.9 and checks[CHECK_SERVED].actual == 0.8

    def test_boundary_values_pass(self):
        criteria = Criteria(min_served_share=0.9, max_p95_s=2.0, max_amplification=1.5)
        checks = evaluate(criteria, _metrics(served_share=0.9, p95_s=2.0, amplification=1.5))
        assert all(c.passed for c in checks)

    def test_float_noise_does_not_fail_boundary(self):
        criteria = Criteria(max_amplification=1.3)
        assert evaluate(criteria, _metrics(amplification=1.3 + 1e-12))[0].passed

    def test_every_criterion_maps_to_its_metric(self):
        criteria = Criteria(
            min_served_share=0.5,
            min_admitted_served_share=0.5,
            min_ok_share=0.5,
            max_degraded_share=0.5,
            max_shed_share=0.5,
            max_p95_s=1.0,
            max_amplification=1.0,
            max_provider_calls=10,
            max_budget_consumed=1.0,
        )
        metrics = _metrics(
            served_share=0.61,
            admitted_served_share=0.62,
            ok_share=0.63,
            degraded_share=0.64,
            shed_share=0.65,
            p95_s=0.66,
            amplification=0.67,
            provider_calls=7,
            budget_consumed=0.68,
        )
        actual = {c.name: c.actual for c in evaluate(criteria, metrics)}
        assert actual == {
            CHECK_SERVED: 0.61,
            CHECK_ADMITTED_SERVED: 0.62,
            CHECK_OK: 0.63,
            CHECK_DEGRADED: 0.64,
            CHECK_SHED: 0.65,
            CHECK_P95: 0.66,
            CHECK_AMPLIFICATION: 0.67,
            CHECK_CALLS: 7.0,
            CHECK_BUDGET: 0.68,
        }

    def test_criteria_validation_is_ready(self):
        with pytest.raises(ValueError):
            Criteria()


@pytest.mark.unit
class TestDiagnose:
    def test_nothing_failed_nothing_found(self):
        evidence = Evidence(no_time_skips=50, shed=0, saturated=True)
        assert diagnose([_check(CHECK_SERVED, True)], evidence) == ()
        assert diagnose([], evidence) == ()

    def test_fallback_ran_out_of_time(self):
        found = diagnose([_check(CHECK_SERVED, False)], Evidence(no_time_skips=12))
        assert _names(found) == [(PROT_FALLBACK, CAUSE_NO_TIME, "ladder")]
        assert found[0].message

    def test_no_time_skips_ignored_when_failure_is_not_user_visible(self):
        found = diagnose([_check(CHECK_AMPLIFICATION, False, "max")], Evidence(no_time_skips=12))
        assert CAUSE_NO_TIME not in [f.cause for f in found]

    def test_breaker_never_opened_for_degraded_provider(self):
        evidence = Evidence(
            providers={PRIMARY: ProviderEvidence(calls=60, cancelled=50), BACKUP: ProviderEvidence(calls=10)},
            breaker_opens={PRIMARY: 0, BACKUP: 0},
        )
        found = diagnose([_check(CHECK_P95, False, "max")], evidence)
        assert _names(found) == [(PROT_BREAKER, CAUSE_NOT_OPENED, PRIMARY)]

    def test_breaker_rule_needs_enough_calls_and_share_and_no_opens(self):
        failed = [_check(CHECK_SERVED, False)]
        few = Evidence(providers={PRIMARY: ProviderEvidence(calls=19, errors=19)})
        assert diagnose(failed, few) == ()
        mild = Evidence(providers={PRIMARY: ProviderEvidence(calls=40, errors=19)})
        assert diagnose(failed, mild) == ()
        opened = Evidence(
            providers={PRIMARY: ProviderEvidence(calls=40, errors=30)}, breaker_opens={PRIMARY: 1}
        )
        assert diagnose(failed, opened) == ()

    def test_rate_limited_calls_are_not_breaker_material(self):
        # 429 breaker игнорирует намеренно: обвинять его в том, что он не разомкнулся, нельзя
        evidence = Evidence(providers={PRIMARY: ProviderEvidence(calls=80, rate_limited=80)})
        assert ProviderEvidence(calls=80, rate_limited=80).bad_calls == 0
        assert diagnose([_check(CHECK_P95, False, "max")], evidence) == ()

    def test_breaker_findings_sorted_by_provider(self):
        evidence = Evidence(
            providers={
                PRIMARY: ProviderEvidence(calls=30, errors=30),
                BACKUP: ProviderEvidence(calls=30, errors=30),
            }
        )
        found = diagnose([_check(CHECK_SERVED, False)], evidence)
        assert [f.subject for f in found] == [BACKUP, PRIMARY]

    def test_retry_amplification(self):
        evidence = Evidence(retry_calls=90, retry_attempts=220, retries_denied=0)
        for name in (CHECK_AMPLIFICATION, CHECK_CALLS):
            found = diagnose([_check(name, False, "max")], evidence)
            assert _names(found) == [(PROT_RETRY, CAUSE_AMPLIFICATION, "")]
        assert "220" in found[0].message and "90" in found[0].message

    def test_admission_did_not_shed_under_saturation(self):
        found = diagnose([_check(CHECK_P95, False, "max")], Evidence(shed=0, saturated=True))
        assert _names(found) == [(PROT_ADMISSION, CAUSE_NO_SHEDDING, "")]
        assert diagnose([_check(CHECK_P95, False, "max")], Evidence(shed=0, saturated=False)) == ()
        assert diagnose([_check(CHECK_P95, False, "max")], Evidence(shed=5, saturated=True)) == ()

    def test_admission_shed_too_much(self):
        found = diagnose([_check(CHECK_SHED, False, "max")], Evidence(shed=77, saturated=True))
        assert _names(found) == [(PROT_ADMISSION, CAUSE_OVER_SHEDDING, "")]
        assert "77" in found[0].message

    def test_order_follows_rules_and_messages_are_filled(self):
        evidence = Evidence(
            providers={PRIMARY: ProviderEvidence(calls=60, cancelled=50)},
            no_time_skips=9,
            retry_calls=60,
            retry_attempts=80,
            saturated=True,
        )
        checks = [_check(CHECK_P95, False, "max"), _check(CHECK_AMPLIFICATION, False, "max")]
        found = diagnose(checks, evidence)
        assert [f.cause for f in found] == [
            CAUSE_NO_TIME,
            CAUSE_NOT_OPENED,
            CAUSE_AMPLIFICATION,
            CAUSE_NO_SHEDDING,
        ]
        assert all(f.message.strip() for f in found)


def _hypothesis(**criteria):
    return Hypothesis("клиенты получают ответ", Criteria(**criteria))


@pytest.mark.unit
class TestBuildReport:
    def test_confirmed(self):
        report = build_report("demo", _hypothesis(min_served_share=0.9), _metrics(), Evidence(no_time_skips=5))
        assert isinstance(report, ChaosReport)
        assert report.verdict == VERDICT_CONFIRMED and report.confirmed
        assert report.findings == ()
        assert report.scenario == "demo" and report.statement == "клиенты получают ответ"
        assert report.failed_checks == ()

    def test_refuted_has_findings(self):
        metrics = _metrics(served_share=0.1)
        report = build_report("demo", _hypothesis(min_served_share=0.9), metrics, Evidence(no_time_skips=5))
        assert report.verdict == VERDICT_REFUTED and not report.confirmed
        assert [f.cause for f in report.findings] == [CAUSE_NO_TIME]
        assert [c.name for c in report.failed_checks] == [CHECK_SERVED]

    def test_aborted_run_is_never_confirmed(self):
        report = build_report("demo", _hypothesis(min_served_share=0.9), _metrics(), Evidence(), aborted=True)
        assert report.verdict == VERDICT_REFUTED
        assert report.aborted
        assert all(c.passed for c in report.checks)
        assert report.findings == ()


@pytest.mark.unit
class TestRenderReport:
    def _refuted(self):
        evidence = Evidence(
            providers={PRIMARY: ProviderEvidence(calls=60, cancelled=50)},
            no_time_skips=9,
        )
        metrics = _metrics(served_share=0.13, p95_s=10.0)
        hypothesis = _hypothesis(min_served_share=0.85, max_p95_s=3.0)
        return build_report("slow", hypothesis, metrics, evidence)

    def test_refuted_text(self):
        lines = render_report(self._refuted()).split("\n")
        assert lines[0] == "[ОПРОВЕРГНУТА] slow: клиенты получают ответ"
        assert "  FAIL served_share: 0.130 (нужно >= 0.850)" in lines
        assert "  FAIL p95_s: 10.000 (нужно <= 3.000)" in lines
        assert any(line.startswith("  -> fallback [ladder]: ") for line in lines)
        assert any(line.startswith("  -> breaker [primary]: ") for line in lines)

    def test_confirmed_text(self):
        report = build_report("demo", _hypothesis(min_served_share=0.9), _metrics(), Evidence())
        text = render_report(report)
        assert text.split("\n")[0] == "[ПОДТВЕРЖДЕНА] demo: клиенты получают ответ"
        assert "  OK served_share: 1.000 (нужно >= 0.900)" in text
        assert "->" not in text and not text.endswith("\n")

    def test_aborted_note(self):
        report = build_report("demo", _hypothesis(min_served_share=0.9), _metrics(), Evidence(), aborted=True)
        assert "  эксперимент прерван по радиусу поражения" in render_report(report).split("\n")


@pytest.mark.unit
class TestAbortReason:
    GOOD = frozenset({OUTCOME_OK, OUTCOME_DEGRADED})

    def _done(self, bad, good):
        return [_out(i, OUTCOME_ERROR) for i in range(bad)] + [_out(bad + i) for i in range(good)]

    def test_no_limits_never_aborts(self):
        assert abort_reason(BlastRadius(), self._done(50, 0), launched=500, good_outcomes=self.GOOD) is None

    def test_max_requests(self):
        radius = BlastRadius(max_requests=30)
        assert abort_reason(radius, [], launched=29, good_outcomes=self.GOOD) is None
        assert abort_reason(radius, [], launched=30, good_outcomes=self.GOOD) == "max_requests"

    def test_error_share_needs_enough_samples(self):
        radius = BlastRadius(abort_error_share=0.5, min_samples=20)
        assert abort_reason(radius, self._done(19, 0), launched=19, good_outcomes=self.GOOD) is None
        assert abort_reason(radius, self._done(10, 10), launched=20, good_outcomes=self.GOOD) == "error_share"
        assert abort_reason(radius, self._done(9, 11), launched=20, good_outcomes=self.GOOD) is None

    def test_degraded_is_not_an_error_but_slow_is(self):
        radius = BlastRadius(abort_error_share=0.5, min_samples=4)
        degraded = [_out(i, OUTCOME_DEGRADED) for i in range(4)]
        slow = [_out(i, OUTCOME_SLOW) for i in range(4)]
        assert abort_reason(radius, degraded, launched=4, good_outcomes=self.GOOD) is None
        assert abort_reason(radius, slow, launched=4, good_outcomes=self.GOOD) == "error_share"

    def test_radius_validation_is_ready(self):
        with pytest.raises(ValueError):
            BlastRadius(abort_error_share=0.0)


# ---------------------------------------------------------------- задание 2: стек защит и прогон сценария


def _env(faults=None, *, seed=1):
    faults = faults or {}
    providers = {
        name: FakeProvider(faults.get(name), name=name, clock=now) for name in (PRIMARY, BACKUP)
    }
    return StackEnv(providers, now, random.Random(seed), seed)


def _guarded(provider, *, timeout=None, attempts=3, burst=3.0, config=None):
    registry = BreakerRegistry(config or BreakerConfig(min_calls=20), clock=now)
    from app.routing.retry import RetryPolicy

    executor = RetryExecutor(
        GlobalRetryBudget(0.1, burst, clock=now, initial=burst),
        policy=RetryPolicy(max_attempts=attempts),
        sleep=asyncio.sleep,
        rng=random.Random(0).random,
    )
    breaker = registry.get(provider.name)
    return GuardedProvider(provider, breaker, executor, attempt_timeout_s=timeout), breaker, executor


@pytest.mark.unit
class TestGuardedProvider:
    def test_success_passes_through(self):
        async def scenario():
            provider = FakeProvider(None, name="p", clock=now)
            guarded, breaker, executor = _guarded(provider)
            completion = await guarded.generate("привет")
            return completion, provider.call_count, breaker.stats().calls

        completion, calls, recorded = _run(scenario())
        assert completion.text and calls == 1 and recorded == 1

    def test_attempt_timeout_counts_as_breaker_failure_and_is_retried(self):
        async def scenario():
            provider = FakeProvider(Delay(20.0), name="p", clock=now)
            guarded, breaker, executor = _guarded(provider, timeout=2.0, attempts=3)
            with pytest.raises(TimeoutError):
                await guarded.generate("привет")
            return provider.call_count, breaker.stats().failures, now()

        calls, failures, elapsed = _run(scenario())
        assert calls == 3
        assert failures == 3
        assert 6.0 <= elapsed < 7.5  # три таймаута по 2 с плюс паузы backoff

    def test_every_retry_attempt_goes_through_breaker(self):
        async def scenario():
            provider = FakeProvider([server_error(), server_error(), Ok()], name="p", clock=now)
            guarded, breaker, executor = _guarded(provider)
            completion = await guarded.generate("привет")
            stats = breaker.stats()
            return completion.text, provider.call_count, stats.calls, stats.failures, executor.stats.retries

        text, calls, recorded, failures, retries = _run(scenario())
        assert text and calls == 3
        assert (recorded, failures, retries) == (3, 2, 2)

    def test_outer_cancellation_is_invisible_to_breaker(self):
        # Так устроена история урока: срок снаружи отменил медленный вызов, а breaker «не заметил» отказа
        async def scenario():
            provider = FakeProvider(Delay(20.0), name="p", clock=now)
            guarded, breaker, executor = _guarded(provider, timeout=None)
            with pytest.raises(TimeoutError):
                async with asyncio.timeout(5.0):
                    await guarded.generate("привет")
            return provider.calls[0].outcome, breaker.stats().calls

        outcome, recorded = _run(scenario())
        assert outcome == "cancelled"
        assert recorded == 0

    def test_open_breaker_is_not_retried_and_does_not_reach_provider(self):
        async def scenario():
            provider = FakeProvider(unavailable(), name="p", clock=now)
            guarded, breaker, executor = _guarded(provider, attempts=3, config=BreakerConfig(min_calls=2))
            for _ in range(4):
                try:
                    await guarded.generate("привет")
                except Exception:
                    pass
            calls_before = provider.call_count
            with pytest.raises(CircuitOpenError):
                await guarded.generate("привет")
            return breaker.current_state(), calls_before, provider.call_count

        state, before, after = _run(scenario())
        assert state == STATE_OPEN
        assert after == before


@pytest.mark.unit
class TestReferenceStack:
    def _handle(self, config, faults, prompts=1, *, seed=1):
        async def scenario():
            env = _env(faults, seed=seed)
            target = build_reference_stack(config, env)
            results = [await target.handle(f"вопрос {i}") for i in range(prompts)]
            return results, target.evidence(), env

        return _run(scenario())

    def test_healthy_stack_answers_from_primary(self):
        results, evidence, env = self._handle(HARDENED_CONFIG, {})
        assert results == [HandlerResult(OUTCOME_OK, PRIMARY)]
        assert env.providers[BACKUP].call_count == 0
        assert evidence.no_time_skips == 0 and not evidence.saturated
        assert evidence.retry_calls == 1 and evidence.retry_attempts == 1

    def test_primary_down_falls_back_to_backup_as_degraded(self):
        results, evidence, env = self._handle(HARDENED_CONFIG, {PRIMARY: unavailable()})
        assert results == [HandlerResult(OUTCOME_DEGRADED, BACKUP)]
        assert env.providers[PRIMARY].call_count == 3  # попытка и два повтора
        assert evidence.retry_attempts == 4  # три попытки primary и одна backup

    def test_both_down_returns_template_as_error(self):
        results, evidence, env = self._handle(
            HARDENED_CONFIG, {PRIMARY: unavailable(), BACKUP: unavailable()}
        )
        assert results[0].outcome == OUTCOME_ERROR
        assert results[0].detail == "template" and not results[0].shed

    def test_rate_limited_does_not_open_breaker(self):
        config = StackConfig(breaker=BreakerConfig(min_calls=2), max_attempts=1)
        results, evidence, env = self._handle(config, {PRIMARY: rate_limited(1.0)}, prompts=6)
        assert all(r.outcome == OUTCOME_DEGRADED for r in results)
        assert evidence.breaker_opens[PRIMARY] == 0
        assert env.providers[PRIMARY].call_count == 6

    def test_breaker_opens_and_later_requests_skip_primary(self):
        config = StackConfig(breaker=BreakerConfig(min_calls=3, open_for_s=60.0), max_attempts=1)
        results, evidence, env = self._handle(config, {PRIMARY: unavailable()}, prompts=8)
        assert all(r.outcome == OUTCOME_DEGRADED for r in results)
        assert evidence.breaker_opens[PRIMARY] == 1
        assert env.providers[PRIMARY].call_count == 3
        assert env.providers[BACKUP].call_count == 8

    def test_slow_primary_with_attempt_timeout_still_answers_in_time(self):
        config = StackConfig(attempt_timeout_s=2.0, max_attempts=1, ladder_share=0.5)
        results, evidence, env = self._handle(config, {PRIMARY: Delay(20.0)})
        assert results == [HandlerResult(OUTCOME_DEGRADED, BACKUP)]

    def test_ladder_share_leaves_time_for_backup(self):
        config = StackConfig(attempt_timeout_s=None, ladder_share=0.5, deadline_s=10.0, max_attempts=1)

        async def scenario():
            env = _env({PRIMARY: Delay(20.0)})
            target = build_reference_stack(config, env)
            return await target.handle("вопрос"), now()

        result, elapsed = _run(scenario())
        assert result == HandlerResult(OUTCOME_DEGRADED, BACKUP)
        assert elapsed == pytest.approx(5.0)  # primary получил половину срока и был отменён

    def test_without_attempt_timeout_first_step_eats_deadline(self):
        config = StackConfig(attempt_timeout_s=None, ladder_share=1.0, deadline_s=10.0)

        async def scenario():
            env = _env({PRIMARY: Delay(20.0)})
            target = build_reference_stack(config, env)
            result = await target.handle("вопрос")
            return result, now(), target.evidence()

        result, elapsed, evidence = _run(scenario())
        assert result == HandlerResult(OUTCOME_ERROR, "template")
        assert elapsed == pytest.approx(10.0)
        assert evidence.no_time_skips == 1  # backup пропущен: времени не осталось

    def test_admission_sheds_beyond_capacity(self):
        config = StackConfig(concurrency=2, max_waiting=0)

        async def scenario():
            env = _env({PRIMARY: Delay(1.0)})
            target = build_reference_stack(config, env)
            results = await asyncio.gather(*[target.handle(f"вопрос {i}") for i in range(5)])
            return results, target.evidence()

        results, evidence = _run(scenario())
        shed = [r for r in results if r.shed]
        assert len(shed) == 3
        assert all(r.outcome == OUTCOME_ERROR and r.detail.startswith("shed:") for r in shed)
        assert sum(1 for r in results if r.outcome == OUTCOME_OK) == 2
        assert evidence.saturated

    def test_deadline_aware_admission_rejects_what_cannot_finish(self):
        config = StackConfig(
            concurrency=1,
            max_waiting=10,
            deadline_s=3.0,
            deadline_aware_admission=True,
            expected_service_s=2.0,
        )

        async def scenario():
            env = _env({PRIMARY: Delay(1.0)})
            target = build_reference_stack(config, env)
            return await asyncio.gather(*[target.handle(f"вопрос {i}") for i in range(4)])

        results = _run(scenario())
        assert results[0].outcome == OUTCOME_OK
        assert any(r.shed for r in results)  # ожидание в очереди не уложилось бы в срок

    def test_reference_factory_builds_a_target(self):
        async def scenario():
            target = reference_factory(HARDENED_CONFIG)(_env({}))
            return isinstance(target, ChaosTarget), (await target.handle("вопрос")).outcome

        assert _run(scenario()) == (True, OUTCOME_OK)


def _scenario(faults=None, arrivals=None, *, name="demo", radius=None, criteria=None, **kw):
    return ChaosScenario(
        name,
        "демо",
        Hypothesis("всё работает", criteria or Criteria(min_served_share=0.9)),
        faults or {},
        tuple(arrivals if arrivals is not None else steady_arrivals(2.0, 5.0)),
        blast_radius=radius or BlastRadius(),
        **kw,
    )


def _echo_factory(outcome=OUTCOME_OK, *, work_s=0.0, provider=PRIMARY, evidence=None):
    """Минимальная цель для runner'а: один вызов провайдера на запрос, без защит."""

    def factory(env):
        async def handle(prompt):
            await env.providers[provider].generate(prompt)
            if work_s:
                await asyncio.sleep(work_s)
            return HandlerResult(outcome, "echo")

        return ChaosTarget(handle, (lambda: evidence) if evidence is not None else (lambda: Evidence()))

    return factory


@pytest.mark.unit
class TestRunScenario:
    def test_every_arrival_is_launched_at_its_time(self):
        arrivals = [0.0, 0.5, 0.5, 3.0]
        run = _run(run_scenario(_scenario(arrivals=arrivals), _echo_factory(work_s=0.25)))
        assert [o.index for o in run.outcomes] == [0, 1, 2, 3]
        assert [o.arrival_s for o in run.outcomes] == arrivals
        assert all(o.latency_s == pytest.approx(0.25) for o in run.outcomes)
        assert run.duration_s == pytest.approx(3.25)
        assert not run.aborted and run.abort_cause == ""

    def test_providers_are_built_from_scenario_faults_with_relative_time(self):
        # окно ByTime задано от начала сценария, даже если event loop стартует не с нуля
        faults = {PRIMARY: ByTime([(1.0, 2.0, unavailable())])}
        arrivals = [0.0, 1.5, 3.0]

        async def scenario():
            await asyncio.sleep(1000.0)
            return await run_scenario(_scenario(faults, arrivals), _echo_factory())

        run = run_virtual(scenario(), start=500.0)
        assert [o.outcome for o in run.outcomes] == [OUTCOME_OK, OUTCOME_ERROR, OUTCOME_OK]
        assert [o.detail for o in run.outcomes] == ["echo", "exception:ProviderFault", "echo"]
        assert run.outcomes[0].arrival_s == 0.0

    def test_outcomes_are_ordered_by_index_not_by_completion(self):
        def factory(env):
            async def handle(prompt):
                await asyncio.sleep(5.0 if prompt.endswith(" 0") else 0.1)
                return HandlerResult(OUTCOME_OK)

            return ChaosTarget(handle)

        run = _run(run_scenario(_scenario(arrivals=[0.0, 0.5, 1.0]), factory))
        assert [o.index for o in run.outcomes] == [0, 1, 2]
        assert run.outcomes[0].latency_s == pytest.approx(5.0)

    def test_handler_exception_becomes_error_outcome(self):
        def factory(env):
            async def handle(prompt):
                raise RuntimeError("boom")

            return ChaosTarget(handle)

        run = _run(run_scenario(_scenario(arrivals=[0.0, 1.0]), factory))
        assert [(o.outcome, o.detail) for o in run.outcomes] == [(OUTCOME_ERROR, "exception:RuntimeError")] * 2

    def test_handler_results_are_copied_into_outcomes(self):
        def factory(env):
            async def handle(prompt):
                return HandlerResult(OUTCOME_ERROR, "shed:queue_full", shed=True)

            return ChaosTarget(handle)

        run = _run(run_scenario(_scenario(arrivals=[0.0]), factory))
        assert run.outcomes[0].shed and run.outcomes[0].detail == "shed:queue_full"
        assert run.evidence.shed == 1

    def test_provider_calls_and_evidence_are_collected(self):
        faults = {
            PRIMARY: ByTime(
                [(0.0, 2.0, rate_limited(1.0)), (2.0, 4.0, unavailable()), (4.0, 6.0, Delay(3.0))]
            )
        }
        arrivals = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.5]
        stack_evidence = Evidence(breaker_opens={PRIMARY: 2}, no_time_skips=4, retries_denied=1, saturated=True)

        def factory(env):
            async def handle(prompt):
                try:
                    await env.providers[PRIMARY].generate(prompt)
                except Exception:
                    return HandlerResult(OUTCOME_ERROR)
                return HandlerResult(OUTCOME_OK)

            return ChaosTarget(handle, lambda: stack_evidence)

        run = _run(run_scenario(_scenario(faults, arrivals, slow_call_s=2.0), factory))
        assert run.provider_calls == 7
        primary = run.evidence.providers[PRIMARY]
        assert (primary.calls, primary.rate_limited, primary.errors, primary.slow) == (7, 2, 2, 2)
        assert primary.bad_calls == 4
        assert run.evidence.providers[BACKUP].calls == 0
        assert run.evidence.breaker_opens == {PRIMARY: 2}
        assert (run.evidence.no_time_skips, run.evidence.retries_denied, run.evidence.saturated) == (4, 1, True)

    def test_cancelled_calls_are_counted(self):
        def factory(env):
            async def handle(prompt):
                async with asyncio.timeout(1.0):
                    await env.providers[PRIMARY].generate(prompt)

            return ChaosTarget(handle)

        run = _run(run_scenario(_scenario({PRIMARY: Delay(20.0)}, [0.0, 0.1]), factory))
        assert run.evidence.providers[PRIMARY].cancelled == 2
        assert [o.detail for o in run.outcomes] == ["exception:TimeoutError"] * 2

    def test_blast_radius_max_requests_stops_launching(self):
        radius = BlastRadius(max_requests=3)
        run = _run(run_scenario(_scenario(arrivals=steady_arrivals(2.0, 5.0), radius=radius), _echo_factory()))
        assert len(run.outcomes) == 3
        assert run.aborted and run.abort_cause == "max_requests"

    def test_blast_radius_error_share_stops_the_experiment(self):
        radius = BlastRadius(abort_error_share=0.5, min_samples=5)
        scenario = _scenario(arrivals=steady_arrivals(1.0, 30.0), radius=radius)
        run = _run(run_scenario(scenario, _echo_factory(OUTCOME_ERROR)))
        assert run.aborted and run.abort_cause == "error_share"
        assert 5 <= len(run.outcomes) < 30

    def test_blast_radius_not_triggered_on_healthy_run(self):
        radius = BlastRadius(abort_error_share=0.5, min_samples=5)
        run = _run(run_scenario(_scenario(radius=radius), _echo_factory()))
        assert not run.aborted and len(run.outcomes) == 10

    def test_same_seed_same_result(self):
        scenario = standard_scenarios()["partial_failure_30"]
        factory = reference_factory(HARDENED_CONFIG)
        first = _run(run_scenario(scenario, factory, seed=3))
        second = _run(run_scenario(scenario, factory, seed=3))
        assert first.outcomes == second.outcomes
        assert first.provider_calls == second.provider_calls


@pytest.mark.unit
class TestArrivalHelpers:
    def test_steady(self):
        assert steady_arrivals(2.0, 2.0) == (0.0, 0.5, 1.0, 1.5)
        assert steady_arrivals(1.0, 2.0, start_s=5.0) == (5.0, 6.0)

    def test_burst_and_merge(self):
        assert burst_arrivals(3, 1.0, spread_s=2.0) == (1.0, 2.0, 3.0)
        assert burst_arrivals(1, 4.0) == (4.0,)
        assert merge_arrivals((3.0, 1.0), (2.0,)) == (1.0, 2.0, 3.0)

    def test_scenario_validation(self):
        with pytest.raises(ValueError):
            _scenario(arrivals=[2.0, 1.0])
        with pytest.raises(ValueError):
            _scenario({"nobody": Ok()})


# ---------------------------------------------------------------- набор обязательных сценариев


REQUIRED = (
    "slow_provider",
    "partial_failure_30",
    "account_rate_limit_429",
    "stream_cut",
    "traffic_spike",
    "double_failure",
)

# Какие сценарии «наивный» стек не выдерживает: остальные он держит, и это тоже результат эксперимента
NAIVE_REFUTED = {"slow_provider", "partial_failure_30", "account_rate_limit_429", "traffic_spike", "double_failure"}


def _verdicts(config):
    async def all_runs():
        return {
            name: await run_chaos(scenario, reference_factory(config))
            for name, scenario in standard_scenarios().items()
        }

    return _run(all_runs())


@pytest.fixture(scope="module")
def naive_reports():
    return _verdicts(NAIVE_CONFIG)


@pytest.fixture(scope="module")
def hardened_reports():
    return _verdicts(HARDENED_CONFIG)


@pytest.mark.unit
class TestStandardScenarios:
    def test_catalog_has_required_scenarios_with_hypotheses(self):
        catalog = standard_scenarios()
        assert tuple(catalog) == REQUIRED
        for scenario in catalog.values():
            assert scenario.hypothesis.statement and scenario.title
            assert scenario.faults, scenario.name

    def test_hardened_stack_confirms_every_hypothesis(self, hardened_reports):
        for name in REQUIRED:
            report = hardened_reports[name]
            assert report.confirmed, render_report(report)
            assert report.findings == ()

    def test_naive_stack_is_refuted_where_expected(self, naive_reports):
        refuted = {name for name, report in naive_reports.items() if not report.confirmed}
        assert refuted == NAIVE_REFUTED

    def test_story_slow_provider_breaker_blind_and_fallback_late(self, naive_reports):
        # Воспроизведение истории урока: breaker считал только ошибки, дедлайн кончился на первой ступени
        report = naive_reports["slow_provider"]
        found = {(f.protection, f.cause, f.subject) for f in report.findings}
        assert (PROT_BREAKER, CAUSE_NOT_OPENED, PRIMARY) in found
        assert (PROT_FALLBACK, CAUSE_NO_TIME, "ladder") in found
        assert report.metrics.p95_s == pytest.approx(NAIVE_CONFIG.deadline_s)
        assert report.metrics.served_share < 0.3
        text = render_report(report)
        assert text.startswith("[ОПРОВЕРГНУТА] slow_provider")

    def test_slow_provider_experiment_is_aborted_by_blast_radius(self, naive_reports, hardened_reports):
        assert naive_reports["slow_provider"].aborted
        assert not hardened_reports["slow_provider"].aborted

    def test_naive_retry_findings(self, naive_reports):
        for name in ("partial_failure_30", "account_rate_limit_429", "double_failure"):
            causes = [f.cause for f in naive_reports[name].findings]
            assert CAUSE_AMPLIFICATION in causes, name
        assert naive_reports["partial_failure_30"].metrics.amplification > 1.3

    def test_naive_spike_queue_without_shedding(self, naive_reports):
        report = naive_reports["traffic_spike"]
        assert (PROT_ADMISSION, CAUSE_NO_SHEDDING, "") in {(f.protection, f.cause, f.subject) for f in report.findings}
        assert report.metrics.shed == 0
        assert report.metrics.p95_s >= NAIVE_CONFIG.deadline_s - 1e-6

    def test_hardened_spike_sheds_fast_and_serves_the_rest(self, hardened_reports):
        m = hardened_reports["traffic_spike"].metrics
        assert m.shed > 0
        assert m.admitted_served_share >= 0.95
        assert m.p95_s <= 6.0

    def test_rate_limit_scenario_is_not_blamed_on_breaker(self, naive_reports):
        # 429 breaker игнорирует намеренно
        assert PROT_BREAKER not in {f.protection for f in naive_reports["account_rate_limit_429"].findings}

    def test_hardened_double_failure_stays_cheap(self, hardened_reports):
        m = hardened_reports["double_failure"].metrics
        assert m.provider_calls <= 30
        assert m.p95_s <= 3.0


@pytest.mark.unit
class TestContractForAnyStack:
    """Контракт для урока 8.3: сценарии гоняются против ЛЮБОГО обработчика, а не только против эталонного стека."""

    def test_custom_factory_is_judged_by_the_same_scenarios(self):
        scenario = standard_scenarios()["slow_provider"]

        def factory(env):
            async def handle(prompt):
                try:
                    async with asyncio.timeout(1.0):
                        await env.providers[PRIMARY].generate(prompt)
                    return HandlerResult(OUTCOME_OK, "primary")
                except TimeoutError:
                    await env.providers[BACKUP].generate(prompt)
                    return HandlerResult(OUTCOME_DEGRADED, "backup")

            return ChaosTarget(handle)  # без evidence: диагноз беднее, но отчёт строится

        report = _run(run_chaos(scenario, factory))
        assert report.confirmed
        assert report.metrics.degraded > 0

    def test_failing_custom_stack_gets_a_refuted_report(self):
        scenario = standard_scenarios()["slow_provider"]
        report = _run(run_chaos(scenario, _echo_factory()))  # ждёт медленного провайдера без защит
        assert report.verdict == VERDICT_REFUTED
        assert CHECK_P95 in {c.name for c in report.failed_checks}
