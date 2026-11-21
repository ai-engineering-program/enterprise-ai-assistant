import asyncio
import math

import pytest

from app.routing.latency_metrics import (
    CLASS_HEADER,
    DEFAULT_BUCKETS,
    KEY_FIELDS,
    MODEL_HEADER,
    PATH_HEADER,
    UNKNOWN,
    LatencyHistogram,
    LatencyKey,
    LatencyMiddleware,
    LatencyRecorder,
    min_samples_for_quantile,
)

SMALL = (1.0, 2.0, 5.0, 10.0)   # маленькие границы: арифметику в тестах удобно проверять руками


class FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def make_hist(values, bounds=SMALL) -> LatencyHistogram:
    hist = LatencyHistogram(bounds)
    for value in values:
        hist.observe(value)
    return hist


@pytest.mark.unit
class TestHelpersUnit:
    def test_default_buckets_contain_latency_budgets(self):
        assert list(DEFAULT_BUCKETS) == sorted(DEFAULT_BUCKETS)
        for budget in (2.0, 5.0, 15.0):
            assert budget in DEFAULT_BUCKETS

    def test_min_samples_for_quantile(self):
        assert min_samples_for_quantile(0.5) == 20
        assert min_samples_for_quantile(0.95) == 200
        assert min_samples_for_quantile(0.99) == 1000
        assert min_samples_for_quantile(0.999) == 10000

    @pytest.mark.parametrize("q", [0, 1, -0.1, 1.5])
    def test_min_samples_rejects_bad_quantile(self, q):
        with pytest.raises(ValueError):
            min_samples_for_quantile(q)


@pytest.mark.unit
class TestHistogramUnit:
    @pytest.mark.parametrize("bounds", [[], [2.0, 1.0], [1.0, 1.0], [0.0, 1.0], [-1.0, 1.0]])
    def test_bad_bounds(self, bounds):
        with pytest.raises(ValueError):
            LatencyHistogram(bounds)

    @pytest.mark.parametrize("value", [-0.1, math.nan, math.inf])
    def test_bad_observation(self, value):
        with pytest.raises(ValueError):
            LatencyHistogram(SMALL).observe(value)

    def test_empty_histogram(self):
        hist = LatencyHistogram(SMALL)
        assert hist.count == 0
        assert hist.total == 0
        assert hist.mean() is None
        assert hist.quantile(0.95) is None
        assert hist.fraction_within(2.0) is None

    def test_count_total_mean(self):
        hist = make_hist([0.5, 1.5, 3.0, 7.0])
        assert hist.count == 4
        assert hist.total == pytest.approx(12.0)
        assert hist.mean() == pytest.approx(3.0)

    def test_value_equal_to_bound_goes_to_that_bucket(self):
        hist = make_hist([1.0])
        assert hist.fraction_within(1.0) == 1.0
        hist = make_hist([1.0001])
        assert hist.fraction_within(1.0) == 0.0
        assert hist.fraction_within(2.0) == 1.0

    def test_quantile_interpolates_inside_bucket(self):
        hist = make_hist([0.5, 1.5, 3.0, 7.0])
        assert hist.quantile(0.25) == pytest.approx(1.0)
        assert hist.quantile(0.5) == pytest.approx(2.0)
        assert hist.quantile(0.75) == pytest.approx(5.0)
        assert hist.quantile(1.0) == pytest.approx(10.0)

    def test_quantile_in_single_bucket(self):
        hist = make_hist([3.0] * 10)            # все в интервале (2; 5]
        assert hist.quantile(0.5) == pytest.approx(3.5)
        assert hist.quantile(0.1) == pytest.approx(2.3)

    def test_quantile_first_bucket_starts_from_zero(self):
        hist = make_hist([0.2] * 4)             # все в интервале (0; 1]
        assert hist.quantile(0.5) == pytest.approx(0.5)

    def test_quantile_in_overflow_bucket_returns_last_bound(self):
        hist = make_hist([0.5] * 90 + [100.0] * 10)
        assert hist.quantile(0.99) == pytest.approx(10.0)
        assert hist.quantile(0.5) < 1.0

    @pytest.mark.parametrize("q", [0, -0.5, 1.01])
    def test_quantile_rejects_bad_q(self, q):
        with pytest.raises(ValueError):
            make_hist([1.0]).quantile(q)

    def test_fraction_within_budget(self):
        hist = make_hist([0.5, 1.5, 3.0, 7.0, 50.0])
        assert hist.fraction_within(2.0) == pytest.approx(0.4)
        assert hist.fraction_within(5.0) == pytest.approx(0.6)
        assert hist.fraction_within(10.0) == pytest.approx(0.8)   # 50 с выходит за все границы и не считается

    def test_fraction_within_requires_a_known_bound(self):
        with pytest.raises(ValueError):
            make_hist([1.0]).fraction_within(3.0)

    def test_bounds_are_kept_as_tuple(self):
        assert LatencyHistogram([1.0, 2.0]).bounds == (1.0, 2.0)


@pytest.mark.unit
class TestMergeUnit:
    def test_merge_equals_histogram_of_union(self):
        a_values = [0.4, 1.2, 1.9, 6.0, 12.0]
        b_values = [0.9, 2.5, 2.6, 9.0]
        merged = make_hist(a_values).merge(make_hist(b_values))
        union = make_hist(a_values + b_values)
        assert merged.to_dict()["counts"] == union.to_dict()["counts"]
        assert merged.count == union.count == 9
        assert merged.total == pytest.approx(union.total)
        assert merged.quantile(0.95) == pytest.approx(union.quantile(0.95))

    def test_merge_does_not_change_arguments(self):
        a, b = make_hist([0.5, 3.0]), make_hist([7.0])
        before_a, before_b = a.to_dict(), b.to_dict()
        merged = a.merge(b)
        assert a.to_dict() == before_a
        assert b.to_dict() == before_b
        assert merged is not a and merged is not b

    def test_merge_with_different_bounds_fails(self):
        with pytest.raises(ValueError):
            make_hist([1.0]).merge(make_hist([1.0], bounds=(1.0, 3.0)))

    def test_average_of_percentiles_is_not_percentile_of_union(self):
        fast_pod = make_hist([1.0] * 90)
        slow_pod = make_hist([10.0] * 10)
        averaged = (fast_pod.quantile(0.95) + slow_pod.quantile(0.95)) / 2
        merged = fast_pod.merge(slow_pod).quantile(0.95)
        assert merged == pytest.approx(7.5)
        assert averaged == pytest.approx(5.35)
        assert merged > averaged

    def test_dict_roundtrip(self):
        hist = make_hist([0.5, 3.0, 99.0])
        data = hist.to_dict()
        assert data["bounds"] == list(SMALL)
        assert data["counts"] == [1, 0, 1, 0, 1]
        assert data["total"] == pytest.approx(102.5)
        restored = LatencyHistogram.from_dict(data)
        assert restored.to_dict() == data
        assert restored.count == 3

    def test_from_dict_rejects_wrong_number_of_counts(self):
        with pytest.raises(ValueError):
            LatencyHistogram.from_dict({"bounds": [1.0, 2.0], "counts": [1, 2], "total": 3.0})


@pytest.mark.unit
class TestTimerAndRecorderUnit:
    def test_timer_measures_ttft_and_total(self):
        clock = FakeClock()
        timer = LatencyRecorder(clock=clock).start()
        clock.advance(0.4)
        timer.first_token()
        clock.advance(0.6)
        timer.first_token()          # повторный вызов ничего не меняет
        clock.advance(1.0)
        ttft, total = timer.stop()
        assert ttft == pytest.approx(0.4)
        assert total == pytest.approx(2.0)

    def test_timer_without_first_token_has_ttft_equal_to_total(self):
        clock = FakeClock()
        timer = LatencyRecorder(clock=clock).start()
        clock.advance(1.2)
        assert timer.stop() == (pytest.approx(1.2), pytest.approx(1.2))

    def test_observe_and_get(self):
        recorder = LatencyRecorder(bounds=SMALL)
        key = LatencyKey("/query", "slow", "mid-domestic", "medium")
        assert recorder.get(key) is None
        recorder.observe(key, 0.5, 3.0)
        recorder.observe(key, 1.5, 4.0)
        ttft_hist, total_hist = recorder.get(key)
        assert ttft_hist.count == total_hist.count == 2
        assert ttft_hist.total == pytest.approx(2.0)
        assert total_hist.total == pytest.approx(7.0)

    def test_observe_rejects_ttft_greater_than_total(self):
        with pytest.raises(ValueError):
            LatencyRecorder().observe(LatencyKey("/query"), 3.0, 2.0)

    def test_key_defaults(self):
        key = LatencyKey("/query")
        assert (key.path, key.model, key.request_class) == (UNKNOWN, UNKNOWN, UNKNOWN)
        assert KEY_FIELDS == ("endpoint", "path", "model", "request_class")

    def test_summary_by_path_and_model(self):
        recorder = LatencyRecorder(bounds=SMALL)
        for _ in range(100):
            recorder.observe(LatencyKey("/query", "slow", "mid-domestic", "medium"), 0.5, 3.0)
        summary = recorder.summary()
        assert list(summary) == [("slow", "mid-domestic")]
        group = summary[("slow", "mid-domestic")]
        assert group["count"] == 100
        assert group["total"]["p50"] == pytest.approx(3.5)
        assert group["ttft"]["p50"] == pytest.approx(0.5)
        assert set(group["total"]) == {"p50", "p95", "p99"}

    def test_summary_merges_histograms_instead_of_averaging_percentiles(self):
        recorder = LatencyRecorder(bounds=SMALL)
        for _ in range(50):
            recorder.observe(LatencyKey("/query", "slow", "mid-domestic", "medium"), 1.0, 1.5)
            recorder.observe(LatencyKey("/query", "slow", "strong-default", "complex"), 1.0, 7.0)
        by_path = recorder.summary(group_by=("path",))
        assert list(by_path) == [("slow",)]
        group = by_path[("slow",)]
        assert group["count"] == 100
        assert group["total"]["p50"] == pytest.approx(2.0)
        assert group["total"]["p95"] == pytest.approx(9.5)       # среднее двух p95 дало бы 5,85

    def test_summary_splits_groups(self):
        recorder = LatencyRecorder(bounds=SMALL)
        recorder.observe(LatencyKey("/query", "fast", "small-local", "simple"), 0.2, 0.7)
        recorder.observe(LatencyKey("/query", "slow", "strong-default", "complex"), 2.0, 9.0)
        recorder.observe(LatencyKey("/query", "slow", "strong-default", "complex"), 3.0, 8.0)
        summary = recorder.summary(group_by=("path", "model", "request_class"))
        assert summary[("fast", "small-local", "simple")]["count"] == 1
        assert summary[("slow", "strong-default", "complex")]["count"] == 2

    def test_summary_rejects_unknown_field(self):
        with pytest.raises(ValueError):
            LatencyRecorder().summary(group_by=("user_id",))

    def test_summary_marks_unreliable_percentiles(self):
        recorder = LatencyRecorder(bounds=SMALL)
        key = LatencyKey("/query", "slow", "strong-default", "complex")
        for _ in range(999):
            recorder.observe(key, 1.0, 3.0)
        group = recorder.summary()[("slow", "strong-default")]
        assert group["reliable"] == {"p95": True, "p99": False}
        recorder.observe(key, 1.0, 3.0)
        group = recorder.summary()[("slow", "strong-default")]
        assert group["reliable"] == {"p95": True, "p99": True}
        other = LatencyKey("/query", "fast", "small-local", "simple")
        for _ in range(100):
            recorder.observe(other, 0.2, 0.7)
        assert recorder.summary()[("fast", "small-local")]["reliable"] == {"p95": False, "p99": False}


def run_asgi(app, scope):
    sent = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    asyncio.run(app(scope, receive, send))
    return sent


def http_scope(path="/query"):
    return {"type": "http", "method": "POST", "path": path, "headers": []}


def start_message(path=b"slow", model=b"strong-default", cls=b"complex"):
    headers = []
    if path is not None:
        headers.append((PATH_HEADER, path))
    if model is not None:
        headers.append((MODEL_HEADER, model))
    if cls is not None:
        headers.append((CLASS_HEADER, cls))
    return {"type": "http.response.start", "status": 200, "headers": headers}


def body(data: bytes, more: bool):
    return {"type": "http.response.body", "body": data, "more_body": more}


@pytest.mark.unit
class TestMiddlewareUnit:
    def test_streaming_response_records_ttft_and_total(self):
        clock = FakeClock()
        recorder = LatencyRecorder(clock=clock)
        messages = [start_message(), body("Первое".encode(), True), body(" слово".encode(), False)]

        async def app(scope, receive, send):
            await send(messages[0])
            clock.advance(1.5)
            await send(messages[1])
            clock.advance(2.5)
            await send(messages[2])

        sent = run_asgi(LatencyMiddleware(app, recorder), http_scope())
        assert sent == messages     # сообщения доходят до клиента без изменений
        ttft_hist, total_hist = recorder.get(LatencyKey("/query", "slow", "strong-default", "complex"))
        assert ttft_hist.count == total_hist.count == 1
        assert ttft_hist.total == pytest.approx(1.5)
        assert total_hist.total == pytest.approx(4.0)

    def test_empty_chunk_is_not_first_token(self):
        clock = FakeClock()
        recorder = LatencyRecorder(clock=clock)

        async def app(scope, receive, send):
            await send(start_message())
            clock.advance(1.0)
            await send(body(b"", True))
            clock.advance(1.0)
            await send(body(b"a", True))
            clock.advance(1.0)
            await send(body(b"b", False))

        run_asgi(LatencyMiddleware(app, recorder), http_scope())
        ttft_hist, total_hist = recorder.get(LatencyKey("/query", "slow", "strong-default", "complex"))
        assert ttft_hist.total == pytest.approx(2.0)
        assert total_hist.total == pytest.approx(3.0)

    def test_plain_response_has_ttft_equal_to_total(self):
        clock = FakeClock()
        recorder = LatencyRecorder(clock=clock)

        async def app(scope, receive, send):
            clock.advance(0.7)
            await send(start_message(b"fast", b"small-local", b"simple"))
            await send(body(b'{"answer": "ok"}', False))

        run_asgi(LatencyMiddleware(app, recorder), http_scope())
        ttft_hist, total_hist = recorder.get(LatencyKey("/query", "fast", "small-local", "simple"))
        assert ttft_hist.total == pytest.approx(0.7)
        assert total_hist.total == pytest.approx(0.7)

    def test_missing_headers_become_unknown(self):
        clock = FakeClock()
        recorder = LatencyRecorder(clock=clock)

        async def app(scope, receive, send):
            await send(start_message(path=None, model=None, cls=None))
            await send(body(b"x", False))

        run_asgi(LatencyMiddleware(app, recorder), http_scope("/ingest"))
        assert recorder.get(LatencyKey("/ingest", UNKNOWN, UNKNOWN, UNKNOWN)) is not None

    def test_ignored_endpoint_is_not_measured_but_forwarded(self):
        recorder = LatencyRecorder()
        messages = [start_message(), body(b"ok", False)]

        async def app(scope, receive, send):
            for message in messages:
                await send(message)

        sent = run_asgi(LatencyMiddleware(app, recorder), http_scope("/health"))
        assert sent == messages
        assert recorder.summary() == {}

    def test_non_http_scope_is_passed_through(self):
        recorder = LatencyRecorder()
        calls = []

        async def app(scope, receive, send):
            calls.append(scope["type"])

        run_asgi(LatencyMiddleware(app, recorder), {"type": "lifespan"})
        assert calls == ["lifespan"]
        assert recorder.summary() == {}

    def test_unfinished_response_is_not_recorded(self):
        recorder = LatencyRecorder()

        async def app(scope, receive, send):
            await send(start_message())
            await send(body("часть".encode(), True))      # клиент закрыл чат, ответ не дописан

        run_asgi(LatencyMiddleware(app, recorder), http_scope())
        assert recorder.summary() == {}

    def test_exception_is_propagated_and_not_recorded(self):
        recorder = LatencyRecorder()

        async def app(scope, receive, send):
            raise RuntimeError("boom")

        with pytest.raises(RuntimeError):
            run_asgi(LatencyMiddleware(app, recorder), http_scope())
        assert recorder.summary() == {}

    def test_two_requests_accumulate_in_summary(self):
        clock = FakeClock()
        recorder = LatencyRecorder(clock=clock, bounds=SMALL)

        async def app(scope, receive, send):
            clock.advance(3.0)
            await send(start_message(b"slow", b"mid-domestic", b"medium"))
            await send(body(b"ok", False))

        middleware = LatencyMiddleware(app, recorder)
        run_asgi(middleware, http_scope())
        run_asgi(middleware, http_scope())
        assert recorder.summary(group_by=("endpoint", "path"))[("/query", "slow")]["count"] == 2


@pytest.mark.integration
class TestWiringIntegration:
    """После подключения к API по TODO в app/api/routes.py. Запуск вручную: pytest -m integration"""

    def test_query_is_measured_by_endpoint(self):
        testclient = pytest.importorskip("fastapi.testclient")
        from app.main import app

        if not any(m.cls is LatencyMiddleware for m in app.user_middleware):
            pytest.skip("LatencyMiddleware ещё не подключён к app.main (см. TODO в app/api/routes.py)")
        client = testclient.TestClient(app)
        response = client.post("/query", json={"text": "спасибо"})
        assert response.status_code == 200
