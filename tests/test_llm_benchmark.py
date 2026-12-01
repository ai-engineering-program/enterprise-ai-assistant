import asyncio
from collections.abc import AsyncIterator

import pytest

from app.llm.backend import GenerationParams, HealthStatus, ModelInfo, StreamChunk, Usage
from app.llm.benchmark import (
    REASON_ERRORS,
    REASON_NONE,
    REASON_PLATEAU,
    SLO,
    BenchConfig,
    BenchRequest,
    RequestMetrics,
    StepReport,
    find_saturation,
    make_workload,
    max_sustainable_concurrency,
    measure_request,
    percentile,
    run_benchmark,
    run_step,
    sample_lengths,
    summarize_step,
)
from app.reliability.vtime import run_virtual


# ---------------------------------------------------------------- фейковые бэкенды


class ScriptedBackend:
    """Бэкенд по сценарию: для каждого запроса — список (пауза, чанк). Время виртуальное."""

    name = "scripted"

    def __init__(self, script=None, *, per_request_s: float = 1.0, tokens: int = 3, fail_on: set[str] | None = None):
        self.script = script
        self.per_request_s = per_request_s
        self.tokens = tokens
        self.fail_on = fail_on or set()
        self.in_flight = 0
        self.peak = 0
        self.seen: list[str] = []
        self.params: list[GenerationParams | None] = []

    async def generate(self, prompt, *, params=None):  # pragma: no cover - не используется
        raise NotImplementedError

    async def stream(self, prompt, *, params=None) -> AsyncIterator[StreamChunk]:
        self.seen.append(prompt)
        self.params.append(params)
        self.in_flight += 1
        self.peak = max(self.peak, self.in_flight)
        try:
            if prompt in self.fail_on:
                await asyncio.sleep(0.1)
                raise RuntimeError("boom")
            if self.script is not None:
                for pause, chunk in self.script(prompt):
                    await asyncio.sleep(pause)
                    yield chunk
                return
            step = self.per_request_s / self.tokens
            for _ in range(self.tokens):
                await asyncio.sleep(step)
                yield StreamChunk(delta="t ")
            yield StreamChunk(finish_reason="stop", usage=Usage(len(prompt.split()), self.tokens))
        finally:
            self.in_flight -= 1

    async def health(self) -> HealthStatus:  # pragma: no cover
        return HealthStatus(state="ok")

    async def describe(self) -> ModelInfo:  # pragma: no cover
        return ModelInfo(name="scripted")

    async def aclose(self) -> None:  # pragma: no cover
        return None


class SimBackend:
    """Сервер с непрерывным батчингом в миниатюре: max_batch слотов, prefill по очереди,
    шаг decode тем длиннее, чем больше последовательностей в батче. Свои константы
    (не зависит от других уроков)."""

    name = "sim"

    def __init__(self, *, max_batch=16, prefill_base_s=0.02, prefill_s_per_token=0.0005,
                 decode_base_s=0.025, decode_s_per_seq=0.001, prefix_cache=None):
        self.max_batch = max_batch
        self.prefill_base_s = prefill_base_s
        self.prefill_s_per_token = prefill_s_per_token
        self.decode_base_s = decode_base_s
        self.decode_s_per_seq = decode_s_per_seq
        self.prefix_cache = prefix_cache
        self._slots = asyncio.Semaphore(max_batch)
        self._prefill = asyncio.Lock()
        self.active = 0
        self.calls = 0

    async def generate(self, prompt, *, params=None):  # pragma: no cover
        raise NotImplementedError

    async def stream(self, prompt, *, params=None) -> AsyncIterator[StreamChunk]:
        self.calls += 1
        tokens = prompt.split()
        n_out = params.max_tokens if params and params.max_tokens else 16
        async with self._slots:
            cached = self.prefix_cache.process(tokens).cached_tokens if self.prefix_cache is not None else 0
            async with self._prefill:
                await asyncio.sleep(self.prefill_base_s + self.prefill_s_per_token * (len(tokens) - cached))
            self.active += 1
            try:
                for _ in range(n_out):
                    await asyncio.sleep(self.decode_base_s + self.decode_s_per_seq * self.active)
                    yield StreamChunk(delta="t ")
            finally:
                self.active -= 1
        yield StreamChunk(finish_reason="stop", usage=Usage(len(tokens), n_out))

    async def health(self) -> HealthStatus:  # pragma: no cover
        return HealthStatus(state="ok")

    async def describe(self) -> ModelInfo:  # pragma: no cover
        return ModelInfo(name="sim")

    async def aclose(self) -> None:  # pragma: no cover
        return None


def req(i: int, *, prompt: str | None = None, max_tokens: int = 8) -> BenchRequest:
    return BenchRequest(id=f"r{i}", prompt=prompt or f"prompt number {i}", max_tokens=max_tokens)


def metrics(i=0, *, ok=True, started=0.0, finished=1.0, ttft=0.2, tokens=10, gaps=(0.1, 0.1), error=""):
    return RequestMetrics(
        request_id=f"r{i}", ok=ok, started_s=started, finished_s=finished,
        ttft_s=ttft, output_tokens=tokens, gaps_s=tuple(gaps), error=error,
    )


def step(c, tok_s, *, good_share=1.0, error_share=0.0, goodput=None):
    return StepReport(
        concurrency=c, requests=20, ok=20, failed=0, duration_s=10.0,
        ttft_p50_s=0.1, ttft_p95_s=0.2, itl_p50_s=0.03, itl_p95_s=0.04,
        throughput_tok_s=tok_s, per_request_tok_s=tok_s / c, request_rate_rps=2.0,
        good=int(20 * good_share), goodput_rps=goodput if goodput is not None else 2.0 * good_share,
        good_share=good_share, error_share=error_share,
    )


# ---------------------------------------------------------------- нагрузка (готово)


@pytest.mark.unit
class TestWorkload:
    def test_sample_lengths_bounds_and_determinism(self):
        a = sample_lengths(200, median=400, sigma=0.8, low=20, high=2000, seed=1)
        assert a == sample_lengths(200, median=400, sigma=0.8, low=20, high=2000, seed=1)
        assert a != sample_lengths(200, median=400, sigma=0.8, low=20, high=2000, seed=2)
        assert all(20 <= x <= 2000 for x in a)
        assert len(set(a)) > 20  # распределение, а не константа

    def test_workload_shared_prefix_and_lengths(self):
        w = make_workload(30, shared_prefix_tokens=50, seed=3)
        assert len(w) == 30 and len({r.id for r in w}) == 30
        prefix = " ".join(f"sys{i}" for i in range(50))
        assert all(r.prompt.startswith(prefix) for r in w)
        assert len({len(r.prompt.split()) for r in w}) > 5
        assert w == make_workload(30, shared_prefix_tokens=50, seed=3)


# ---------------------------------------------------------------- percentile и метрики


@pytest.mark.unit
class TestPercentile:
    def test_nearest_rank(self):
        values = list(range(1, 11))
        assert percentile(values, 50) == 5
        assert percentile(values, 95) == 10
        assert percentile(values, 90) == 9
        assert percentile(values, 100) == 10
        assert percentile(values, 1) == 1

    def test_unsorted_and_single(self):
        assert percentile([5, 1, 3], 50) == 3
        assert percentile([7.5], 99) == 7.5

    def test_no_float_artifacts(self):
        assert percentile(list(range(1, 101)), 95) == 95
        assert percentile(list(range(1, 101)), 29) == 29

    def test_errors(self):
        with pytest.raises(ValueError):
            percentile([], 50)
        with pytest.raises(ValueError):
            percentile([1], 0)
        with pytest.raises(ValueError):
            percentile([1], 101)


@pytest.mark.unit
class TestRequestMetrics:
    def test_derived_values(self):
        m = metrics(started=2.0, finished=4.0, tokens=10, gaps=(0.1, 0.3))
        assert m.latency_s == 2.0
        assert m.mean_itl_s == pytest.approx(0.2)
        assert m.tokens_per_s == pytest.approx(5.0)

    def test_no_gaps_and_zero_latency(self):
        m = metrics(started=1.0, finished=1.0, tokens=1, gaps=())
        assert m.mean_itl_s is None
        assert m.tokens_per_s == 0.0


@pytest.mark.unit
class TestSLO:
    def test_empty_slo_accepts_successful_requests(self):
        assert SLO().meets(metrics())
        assert not SLO().meets(metrics(ok=False, error="x"))

    def test_ttft(self):
        slo = SLO(ttft_s=0.5)
        assert slo.meets(metrics(ttft=0.5))
        assert not slo.meets(metrics(ttft=0.51))
        assert not slo.meets(metrics(ttft=None))

    def test_itl_uses_mean_gap_and_ignores_single_token(self):
        slo = SLO(itl_s=0.05)
        assert not slo.meets(metrics(gaps=(0.04, 0.08)))
        assert slo.meets(metrics(gaps=(0.04, 0.05)))
        assert slo.meets(metrics(gaps=()))

    def test_latency(self):
        slo = SLO(latency_s=2.0)
        assert slo.meets(metrics(started=0, finished=2.0))
        assert not slo.meets(metrics(started=0, finished=2.5))

    def test_all_conditions_together(self):
        slo = SLO(ttft_s=0.5, itl_s=0.05, latency_s=2.0)
        assert slo.meets(metrics(ttft=0.3, gaps=(0.04,), finished=1.5))
        assert not slo.meets(metrics(ttft=0.3, gaps=(0.04,), finished=2.5))


# ---------------------------------------------------------------- один запрос


@pytest.mark.unit
class TestMeasureRequest:
    def test_ttft_gaps_and_tokens(self):
        def script(prompt):
            return [
                (0.5, StreamChunk(delta="a")),
                (0.1, StreamChunk(delta="b")),
                (0.3, StreamChunk(delta="c")),
                (0.0, StreamChunk(finish_reason="stop")),
            ]

        async def scenario():
            return await measure_request(ScriptedBackend(script), req(1))

        m = run_virtual(scenario)
        assert m.ok
        assert m.ttft_s == pytest.approx(0.5)
        assert m.gaps_s == pytest.approx((0.1, 0.3))
        assert m.output_tokens == 3
        assert m.latency_s == pytest.approx(0.9)
        assert m.request_id == "r1"

    def test_usage_overrides_chunk_count(self):
        def script(prompt):
            return [
                (0.2, StreamChunk(delta="ab cd")),
                (0.2, StreamChunk(delta=" ef gh")),
                (0.0, StreamChunk(finish_reason="stop", usage=Usage(5, 4))),
            ]

        m = run_virtual(lambda: measure_request(ScriptedBackend(script), req(1)))
        assert m.output_tokens == 4
        assert len(m.gaps_s) == 1

    def test_passes_max_tokens_to_backend(self):
        backend = ScriptedBackend()
        run_virtual(lambda: measure_request(backend, req(1, max_tokens=77)))
        assert backend.params[0].max_tokens == 77
        assert backend.seen == ["prompt number 1"]

    def test_timeout_keeps_partial_data(self):
        def script(prompt):
            return [(0.5, StreamChunk(delta="a")), (100.0, StreamChunk(delta="b"))]

        m = run_virtual(lambda: measure_request(ScriptedBackend(script), req(1), timeout_s=2.0))
        assert not m.ok
        assert m.error == "timeout"
        assert m.ttft_s == pytest.approx(0.5)
        assert m.output_tokens == 1
        assert m.latency_s == pytest.approx(2.0)

    def test_backend_error_is_a_result_not_an_exception(self):
        backend = ScriptedBackend(fail_on={"prompt number 1"})
        m = run_virtual(lambda: measure_request(backend, req(1)))
        assert not m.ok
        assert m.error == "RuntimeError"
        assert m.ttft_s is None
        assert m.latency_s == pytest.approx(0.1)

    def test_empty_stream_is_a_failure(self):
        def script(prompt):
            return [(0.1, StreamChunk(delta="")), (0.0, StreamChunk(finish_reason="stop"))]

        m = run_virtual(lambda: measure_request(ScriptedBackend(script), req(1)))
        assert not m.ok
        assert m.error == "empty"

    def test_cancellation_is_not_swallowed(self):
        async def scenario():
            task = asyncio.ensure_future(measure_request(ScriptedBackend(per_request_s=10), req(1)))
            await asyncio.sleep(1)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        run_virtual(scenario)

    def test_custom_clock(self):
        ticks = iter(range(100))
        backend = ScriptedBackend(per_request_s=0.3, tokens=3)
        m = run_virtual(lambda: measure_request(backend, req(1), clock=lambda: float(next(ticks))))
        assert m.started_s == 0.0
        assert m.ttft_s == 1.0  # первый тик после старта


# ---------------------------------------------------------------- сводка ступени


@pytest.mark.unit
class TestSummarizeStep:
    def test_basic_aggregates(self):
        results = [metrics(i, ttft=0.1 * (i + 1), tokens=10, gaps=(0.02, 0.04)) for i in range(10)]
        r = summarize_step(4, results, 5.0)
        assert (r.concurrency, r.requests, r.ok, r.failed) == (4, 10, 10, 0)
        assert r.ttft_p50_s == pytest.approx(0.5)
        assert r.ttft_p95_s == pytest.approx(1.0)
        assert r.itl_p50_s == pytest.approx(0.02)
        assert r.itl_p95_s == pytest.approx(0.04)
        assert r.throughput_tok_s == pytest.approx(100 / 5.0)
        assert r.request_rate_rps == pytest.approx(2.0)
        assert r.per_request_tok_s == pytest.approx(10.0)  # 10 токенов за 1 с
        assert r.goodput_rps == pytest.approx(2.0)
        assert (r.good_share, r.error_share) == (1.0, 0.0)

    def test_failures_do_not_count_as_throughput_but_do_count_as_bad(self):
        results = [metrics(i) for i in range(8)] + [metrics(8, ok=False, error="timeout", tokens=5, ttft=None, gaps=())] * 2
        r = summarize_step(2, results, 10.0)
        assert (r.ok, r.failed, r.requests) == (8, 2, 10)
        assert r.throughput_tok_s == pytest.approx(8 * 10 / 10.0)  # токены неудачных не считаем
        assert r.error_share == pytest.approx(0.2)
        assert r.good_share == pytest.approx(0.8)

    def test_slo_defines_goodput(self):
        results = [metrics(i, ttft=0.2) for i in range(6)] + [metrics(i, ttft=3.0) for i in range(6, 10)]
        r = summarize_step(8, results, 5.0, SLO(ttft_s=1.0))
        assert r.good == 6
        assert r.goodput_rps == pytest.approx(6 / 5.0)
        assert r.request_rate_rps == pytest.approx(10 / 5.0)
        assert r.good_share == pytest.approx(0.6)
        assert r.error_share == 0.0

    def test_percentiles_use_only_successful_requests(self):
        results = [metrics(0, ttft=0.1), metrics(1, ok=False, ttft=9.0, error="x")]
        assert summarize_step(1, results, 1.0).ttft_p95_s == pytest.approx(0.1)

    def test_all_failed_and_empty(self):
        r = summarize_step(1, [metrics(0, ok=False, ttft=None, gaps=(), error="x")], 1.0)
        assert r.ttft_p50_s is None and r.itl_p95_s is None
        assert r.throughput_tok_s == 0.0 and r.per_request_tok_s == 0.0
        assert r.error_share == 1.0 and r.good_share == 0.0
        e = summarize_step(1, [], 1.0)
        assert (e.requests, e.good_share, e.error_share) == (0, 0.0, 0.0)

    def test_zero_duration(self):
        r = summarize_step(1, [metrics(0)], 0.0)
        assert r.throughput_tok_s == 0.0 and r.goodput_rps == 0.0


# ---------------------------------------------------------------- closed loop


@pytest.mark.unit
class TestRunStep:
    def test_concurrency_is_the_limit_of_in_flight_requests(self):
        backend = ScriptedBackend(per_request_s=1.0)

        async def scenario():
            return await run_step(backend, [req(i) for i in range(6)], 2)

        results, duration = run_virtual(scenario)
        assert len(results) == 6
        assert backend.peak == 2
        assert duration == pytest.approx(3.0)  # 6 запросов по 1 с на 2 «линиях»

    def test_every_request_runs_exactly_once(self):
        backend = ScriptedBackend(per_request_s=0.5)
        requests = [req(i) for i in range(9)]
        results, _ = run_virtual(lambda: run_step(backend, requests, 4))
        assert sorted(backend.seen) == sorted(r.prompt for r in requests)
        assert sorted(m.request_id for m in results) == sorted(r.id for r in requests)

    def test_workers_do_not_exceed_requests(self):
        backend = ScriptedBackend(per_request_s=1.0)
        results, duration = run_virtual(lambda: run_step(backend, [req(i) for i in range(3)], 10))
        assert backend.peak == 3
        assert duration == pytest.approx(1.0)

    def test_new_request_starts_as_soon_as_a_slot_frees_up(self):
        def script(prompt):
            d = 4.0 if prompt.endswith("0") else 1.0
            return [(d, StreamChunk(delta="x"))]

        requests = [req(i) for i in range(4)]
        results, duration = run_virtual(lambda: run_step(ScriptedBackend(script), requests, 2))
        # линия A: r0 (4 с); линия B: r1, r2, r3 по 1 с -> 3 с; итого 4 с
        assert duration == pytest.approx(4.0)

    def test_timeout_and_failures_are_collected(self):
        backend = ScriptedBackend(per_request_s=5.0)
        results, duration = run_virtual(lambda: run_step(backend, [req(i) for i in range(4)], 2, timeout_s=1.0))
        assert [m.error for m in results] == ["timeout"] * 4
        assert duration == pytest.approx(2.0)

    def test_invalid_concurrency(self):
        with pytest.raises(ValueError):
            run_virtual(lambda: run_step(ScriptedBackend(), [req(0)], 0))


# ---------------------------------------------------------------- весь бенчмарк


@pytest.mark.unit
class TestBenchConfig:
    def test_requests_for(self):
        cfg = BenchConfig(rounds_per_level=4, min_requests_per_level=8)
        assert cfg.requests_for(1) == 8
        assert cfg.requests_for(2) == 8
        assert cfg.requests_for(8) == 32

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"concurrency_levels": ()},
            {"concurrency_levels": (4, 2)},
            {"concurrency_levels": (1, 1, 2)},
            {"concurrency_levels": (0, 1)},
            {"rounds_per_level": 0},
            {"warmup_requests": -1},
        ],
    )
    def test_validation(self, kwargs):
        with pytest.raises(ValueError):
            BenchConfig(**kwargs)


@pytest.mark.unit
class TestRunBenchmark:
    def test_steps_counts_and_warmup_are_excluded(self):
        backend = ScriptedBackend(per_request_s=0.2)
        cfg = BenchConfig(concurrency_levels=(1, 4), rounds_per_level=3, min_requests_per_level=5, warmup_requests=3)
        workload = [req(i) for i in range(7)]
        report = run_virtual(lambda: run_benchmark(backend, workload, cfg))
        assert [s.concurrency for s in report.steps] == [1, 4]
        assert [s.requests for s in report.steps] == [5, 12]
        assert report.warmup_requests == 3
        assert len(backend.seen) == 3 + 5 + 12

    def test_warmup_requests_come_first_and_are_not_measured(self):
        slow_first = {"n": 0}

        def script(prompt):
            slow_first["n"] += 1
            d = 50.0 if slow_first["n"] <= 2 else 0.1  # «холодные» первые запросы
            return [(d, StreamChunk(delta="x")), (0.1, StreamChunk(delta="y"))]

        cfg = BenchConfig(concurrency_levels=(1,), min_requests_per_level=4, warmup_requests=2)
        report = run_virtual(lambda: run_benchmark(ScriptedBackend(script), [req(i) for i in range(10)], cfg))
        assert report.steps[0].ttft_p95_s == pytest.approx(0.1)

        cfg0 = BenchConfig(concurrency_levels=(1,), min_requests_per_level=4, warmup_requests=0)
        slow_first["n"] = 0
        cold = run_virtual(lambda: run_benchmark(ScriptedBackend(script), [req(i) for i in range(10)], cfg0))
        assert cold.steps[0].ttft_p95_s == pytest.approx(50.0)

    def test_workload_is_cycled_and_steps_see_different_requests(self):
        backend = ScriptedBackend(per_request_s=0.1)
        cfg = BenchConfig(concurrency_levels=(1, 2), min_requests_per_level=3, rounds_per_level=1, warmup_requests=0)
        run_virtual(lambda: run_benchmark(backend, [req(i) for i in range(4)], cfg))
        assert backend.seen == [f"prompt number {i}" for i in (0, 1, 2, 3, 0, 1)]

    def test_slo_is_applied(self):
        backend = SimBackend(max_batch=2)
        cfg = BenchConfig(concurrency_levels=(1, 8), slo=SLO(ttft_s=0.1), warmup_requests=0, min_requests_per_level=8)
        report = run_virtual(lambda: run_benchmark(backend, make_workload(20, prompt_median=20, output_median=6, seed=1), cfg))
        assert report.steps[0].good_share > report.steps[1].good_share

    def test_empty_workload(self):
        with pytest.raises(ValueError):
            run_virtual(lambda: run_benchmark(ScriptedBackend(), [], BenchConfig()))

    def test_default_config_is_used(self):
        report = run_virtual(lambda: run_benchmark(ScriptedBackend(per_request_s=0.01), [req(0)], None))
        assert [s.concurrency for s in report.steps] == [1, 2, 4, 8, 16, 32]


# ---------------------------------------------------------------- точка насыщения


@pytest.mark.unit
class TestFindSaturation:
    def test_plateau(self):
        steps = [step(1, 40), step(2, 78), step(4, 150), step(8, 160), step(16, 161)]
        s = find_saturation(steps)
        assert s.saturated and s.reason == REASON_PLATEAU
        assert s.knee_concurrency == 4
        assert s.trigger_concurrency == 8

    def test_gain_threshold_is_configurable_and_boundary_is_not_saturation(self):
        steps = [step(1, 100), step(2, 125), step(4, 156.25)]  # ровно +25 % на каждой ступени
        assert find_saturation(steps, min_gain=0.10).saturated is False
        assert find_saturation(steps, min_gain=0.25).saturated is False
        s = find_saturation(steps, min_gain=0.26)
        assert s.saturated and s.knee_concurrency == 1 and s.trigger_concurrency == 2

    def test_throughput_drop_is_saturation(self):
        s = find_saturation([step(1, 50), step(2, 90), step(4, 70)])
        assert s.saturated and s.knee_concurrency == 2 and s.reason == REASON_PLATEAU

    def test_errors_take_priority_over_plateau(self):
        steps = [step(1, 50), step(2, 90), step(4, 90, error_share=0.2)]
        s = find_saturation(steps)
        assert s.reason == REASON_ERRORS
        assert (s.knee_concurrency, s.trigger_concurrency) == (2, 4)

    def test_errors_on_the_first_step(self):
        s = find_saturation([step(1, 50, error_share=0.5), step(2, 90)])
        assert s.saturated and s.reason == REASON_ERRORS
        assert s.knee_concurrency is None and s.trigger_concurrency == 1

    def test_error_share_at_limit_is_allowed(self):
        assert not find_saturation([step(1, 50), step(2, 90, error_share=0.05)]).saturated

    def test_no_saturation(self):
        s = find_saturation([step(1, 40), step(2, 80), step(4, 150)])
        assert not s.saturated and s.reason == REASON_NONE
        assert s.knee_concurrency is None and s.trigger_concurrency is None

    def test_zero_throughput_before_growth(self):
        s = find_saturation([step(1, 0), step(2, 10)])
        assert not s.saturated

    def test_peak_goodput_concurrency(self):
        steps = [step(1, 40, goodput=1.0), step(2, 80, goodput=2.0), step(4, 120, goodput=2.0), step(8, 125, goodput=0.5)]
        assert find_saturation(steps).peak_goodput_concurrency == 2  # при равенстве — меньшая конкурентность

    def test_single_step(self):
        s = find_saturation([step(4, 100)])
        assert not s.saturated and s.peak_goodput_concurrency == 4

    def test_validation(self):
        with pytest.raises(ValueError):
            find_saturation([])
        with pytest.raises(ValueError):
            find_saturation([step(4, 100), step(2, 50)])
        with pytest.raises(ValueError):
            find_saturation([step(2, 100), step(2, 100)])


@pytest.mark.unit
class TestMaxSustainable:
    def test_last_level_before_first_violation(self):
        steps = [step(1, 40), step(2, 80, good_share=0.99), step(4, 150, good_share=0.9), step(8, 160, good_share=0.99)]
        assert max_sustainable_concurrency(steps) == 2  # после нарушения «снова хорошо» не считается

    def test_boundary_inclusive_and_param(self):
        steps = [step(1, 40, good_share=0.95), step(2, 80, good_share=0.8)]
        assert max_sustainable_concurrency(steps) == 1
        assert max_sustainable_concurrency(steps, min_good_share=0.8) == 2

    def test_none_when_even_first_level_fails(self):
        assert max_sustainable_concurrency([step(1, 40, good_share=0.5)]) is None

    def test_validation(self):
        with pytest.raises(ValueError):
            max_sustainable_concurrency([])


# ---------------------------------------------------------------- сквозной сценарий на SimBackend


LEVELS = (1, 2, 4, 8, 16, 32, 64)


def run_sim(**kwargs):
    slo = kwargs.pop("slo", SLO(ttft_s=1.0, itl_s=0.05))
    workload = make_workload(40, prompt_median=100, prompt_sigma=0.3, output_median=30, output_sigma=0.3, seed=7)
    cfg = BenchConfig(concurrency_levels=LEVELS, rounds_per_level=4, warmup_requests=2, slo=slo)

    async def scenario():
        return await run_benchmark(SimBackend(**kwargs), workload, cfg)

    return run_virtual(scenario)


@pytest.mark.unit
class TestEndToEndSimulation:
    def test_throughput_grows_then_saturates_at_batch_limit(self):
        report = run_sim(max_batch=16)
        by_c = {s.concurrency: s for s in report.steps}
        assert by_c[8].throughput_tok_s > 1.5 * by_c[2].throughput_tok_s
        sat = find_saturation(report.steps, min_gain=0.15)
        assert sat.saturated and sat.reason == REASON_PLATEAU
        assert sat.knee_concurrency == 16
        assert sat.trigger_concurrency == 32

    def test_ttft_explodes_beyond_the_knee_and_goodput_collapses(self):
        report = run_sim(max_batch=16)
        by_c = {s.concurrency: s for s in report.steps}
        assert by_c[64].ttft_p95_s > 3 * by_c[16].ttft_p95_s
        assert by_c[16].good_share >= 0.95
        assert by_c[64].good_share < 0.5
        assert by_c[64].goodput_rps < by_c[16].goodput_rps
        sat = find_saturation(report.steps)
        assert sat.peak_goodput_concurrency <= 16
        assert max_sustainable_concurrency(report.steps) in (8, 16)

    def test_bigger_batch_moves_the_knee_right(self):
        small = find_saturation(run_sim(max_batch=4).steps, min_gain=0.15)
        large = find_saturation(run_sim(max_batch=32).steps, min_gain=0.15)
        assert small.knee_concurrency == 4
        assert large.knee_concurrency == 32

    def test_itl_grows_with_batch_size(self):
        report = run_sim(max_batch=64)
        by_c = {s.concurrency: s for s in report.steps}
        assert by_c[32].itl_p50_s > by_c[1].itl_p50_s

    def test_deterministic(self):
        assert run_sim(max_batch=16).steps == run_sim(max_batch=16).steps


@pytest.mark.unit
class TestBenchmarkWithPrefixCache:
    """Нужны PrefixCache.process из задания 1 (app/llm/prefix_cache.py)."""

    def _ttft(self, workload):
        from app.llm.prefix_cache import PrefixCache

        backend = SimBackend(max_batch=8, prefix_cache=PrefixCache(block_size=16))
        cfg = BenchConfig(concurrency_levels=(1,), min_requests_per_level=12, warmup_requests=1)
        return run_virtual(lambda: run_benchmark(backend, workload, cfg)).steps[0].ttft_p50_s

    def test_stable_prefix_lowers_ttft_and_poisoned_prefix_does_not(self):
        stable = make_workload(14, prompt_median=20, prompt_sigma=0.1, shared_prefix_tokens=800, seed=5)
        poisoned = [
            BenchRequest(r.id, f"stamp{i} " + r.prompt, r.max_tokens) for i, r in enumerate(stable)
        ]
        ttft_stable, ttft_poisoned = self._ttft(stable), self._ttft(poisoned)
        assert ttft_stable < 0.5 * ttft_poisoned


@pytest.mark.integration
class TestRealServer:
    def test_against_running_server(self):
        pytest.skip("Нужен запущенный inference-сервер: запустите вручную")
