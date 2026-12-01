import asyncio
import contextlib
import json
import math

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.llm.backend import GenerationParams, StreamChunk, Usage
from app.reliability.vtime import now, run_virtual
from app.scaling.streaming_gateway import (
    DEFAULT_HEARTBEAT_INTERVAL_S,
    EVENT_DONE,
    EVENT_ERROR,
    EVENT_TOKEN,
    HEARTBEAT_FRAME,
    OUTCOME_CANCELLED,
    OUTCOME_COMPLETED,
    OUTCOME_DISCONNECTED,
    OUTCOME_ERROR,
    SSE_MEDIA_TYPE,
    GatewayStats,
    StreamReport,
    create_gateway_router,
    format_sse,
    make_sse_response,
    saved_tokens,
    sse_events,
    sse_headers,
)

ANSWER = ["Возврат ", "оформляется ", "в течение ", "14 дней ", "после ", "обращения."]


# ---------------------------------------------------------------- фейки


class FakeStreamBackend:
    """Фейковый inference-бэкенд: задержка перед каждым токеном задаётся списком delays (виртуальное время)."""

    name = "fake-vllm"

    def __init__(self, tokens, delays, *, fail_at=None, finish_reason="stop", finish_on_last=True, tail_chunk=False):
        assert len(tokens) == len(delays)
        self.tokens = list(tokens)
        self.delays = list(delays)
        self.fail_at = fail_at
        self.finish_reason = finish_reason
        self.finish_on_last = finish_on_last
        self.tail_chunk = tail_chunk
        self.opened = 0     # сколько раз генерацию запустили
        self.produced = 0   # сколько токенов сгенерировано
        self.closed = 0     # сколько раз сработал finally генератора (= соединение с GPU закрыто)
        self.last_params = None

    async def stream(self, prompt, *, params=None):
        self.last_params = params
        self.opened += 1
        try:
            last = len(self.tokens) - 1
            for i, (token, delay) in enumerate(zip(self.tokens, self.delays)):
                await asyncio.sleep(delay)
                if self.fail_at is not None and i == self.fail_at:
                    raise RuntimeError("gpu oom: секретная подробность")
                self.produced += 1
                finish = self.finish_reason if (i == last and self.finish_on_last and not self.tail_chunk) else None
                yield StreamChunk(delta=token, finish_reason=finish)
            if self.tail_chunk:
                yield StreamChunk(finish_reason=self.finish_reason, usage=Usage(prompt_tokens=12, completion_tokens=self.produced))
        finally:
            self.closed += 1

    async def generate(self, prompt, *, params=None):
        raise NotImplementedError

    async def health(self):
        raise NotImplementedError

    async def describe(self):
        raise NotImplementedError

    async def aclose(self):
        return None


def steady(tokens, ttft_s=0.0, interval_s=0.0, **kwargs):
    delays = [ttft_s] + [interval_s] * (len(tokens) - 1)
    return FakeStreamBackend(tokens, delays, **kwargs)


class DisconnectAt:
    """Клиент «уходит» в заданный момент виртуального времени."""

    def __init__(self, at_s):
        self.at_s = at_s
        self.calls = 0

    async def __call__(self):
        self.calls += 1
        return now() >= self.at_s


class Reports:
    def __init__(self):
        self.items = []

    def __call__(self, report):
        self.items.append(report)

    @property
    def one(self):
        assert len(self.items) == 1, f"on_finish должен быть вызван ровно один раз, а вызван {len(self.items)}"
        return self.items[0]


async def collect(gen):
    """Список (момент_времени, кадр)."""
    frames = []
    async for frame in gen:
        frames.append((now(), frame))
    return frames


def parse(frames):
    """Кадры -> список (event, data); heartbeat-комментарии пропускаются."""
    events = []
    for _, frame in frames:
        if frame.startswith(":"):
            continue
        head, body, tail = frame.split("\n", 2)
        assert head.startswith("event: ") and body.startswith("data: ") and tail == "\n"
        events.append((head[len("event: "):], json.loads(body[len("data: "):])))
    return events


# ---------------------------------------------------------------- задание 1: формат, заголовки, учёт


@pytest.mark.unit
class TestFormatSse:
    def test_exact_frame(self):
        assert format_sse("token", {"text": "Привет"}) == 'event: token\ndata: {"text":"Привет"}\n\n'

    def test_cyrillic_is_not_escaped(self):
        assert "\\u" not in format_sse(EVENT_TOKEN, {"text": "возврат"})

    def test_newline_inside_value_does_not_break_frame(self):
        frame = format_sse("token", {"text": "строка 1\nстрока 2\r\n"})
        assert frame.count("\n") == 3  # event, data и пустая строка-разделитель
        assert json.loads(frame.split("\n")[1][len("data: "):]) == {"text": "строка 1\nстрока 2\r\n"}

    @pytest.mark.parametrize("name", ["", "to\nken", "to\rken"])
    def test_bad_event_name(self, name):
        with pytest.raises(ValueError):
            format_sse(name, {})

    def test_heartbeat_is_a_comment(self):
        assert HEARTBEAT_FRAME.startswith(":") and HEARTBEAT_FRAME.endswith("\n\n")


@pytest.mark.unit
class TestSseHeaders:
    def test_anti_buffering_headers(self):
        headers = {k.lower(): v for k, v in sse_headers().items()}
        assert headers["x-accel-buffering"] == "no"
        assert "no-cache" in headers["cache-control"]
        assert "no-transform" in headers["cache-control"]

    def test_returns_fresh_dict(self):
        first = sse_headers()
        first["X-Test"] = "1"
        first["X-Accel-Buffering"] = "yes"
        second = sse_headers()
        assert "X-Test" not in second
        assert second["X-Accel-Buffering"] == "no"


@pytest.mark.unit
class TestSavedTokens:
    def test_disconnect_saves_the_rest(self):
        assert saved_tokens(400, 120, OUTCOME_DISCONNECTED) == 280

    def test_cancelled_saves_the_rest(self):
        assert saved_tokens(400, 0, OUTCOME_CANCELLED) == 400

    @pytest.mark.parametrize("outcome", [OUTCOME_COMPLETED, OUTCOME_ERROR])
    def test_no_saving_without_cancellation(self, outcome):
        assert saved_tokens(400, 120, outcome) == 0

    def test_unknown_plan_means_no_saving(self):
        assert saved_tokens(None, 120, OUTCOME_DISCONNECTED) == 0

    def test_overshoot_is_not_negative(self):
        assert saved_tokens(100, 130, OUTCOME_DISCONNECTED) == 0

    @pytest.mark.parametrize("args", [(100, -1, OUTCOME_DISCONNECTED), (-1, 0, OUTCOME_DISCONNECTED), (100, 5, "weird")])
    def test_bad_arguments(self, args):
        with pytest.raises(ValueError):
            saved_tokens(*args)


@pytest.mark.unit
class TestStreamReport:
    def test_tokens_saved_property(self):
        report = StreamReport(OUTCOME_DISCONNECTED, tokens_generated=41, tokens_planned=200)
        assert report.tokens_saved == 159

    def test_completed_saves_nothing(self):
        assert StreamReport(OUTCOME_COMPLETED, 200, 200).tokens_saved == 0

    def test_frozen(self):
        with pytest.raises(Exception):
            StreamReport(OUTCOME_COMPLETED, 1, 1).tokens_generated = 5  # type: ignore[misc]


@pytest.mark.unit
class TestGatewayStats:
    def test_empty(self):
        stats = GatewayStats()
        assert stats.streams == 0
        assert stats.tokens_generated == 0
        assert stats.saved_share == 0.0
        assert stats.count(OUTCOME_COMPLETED) == 0

    def test_accumulates(self):
        stats = GatewayStats()
        stats.record(StreamReport(OUTCOME_COMPLETED, 300, 300, heartbeats=2))
        stats.record(StreamReport(OUTCOME_DISCONNECTED, 100, 300, heartbeats=1))
        stats.record(StreamReport(OUTCOME_DISCONNECTED, 50, 300))
        stats.record(StreamReport(OUTCOME_ERROR, 10, 300, error="RuntimeError"))
        assert stats.streams == 4
        assert stats.count(OUTCOME_DISCONNECTED) == 2
        assert stats.count(OUTCOME_ERROR) == 1
        assert stats.tokens_generated == 460
        assert stats.tokens_saved == 200 + 250
        assert stats.heartbeats == 3

    def test_saved_share(self):
        stats = GatewayStats()
        stats.record(StreamReport(OUTCOME_COMPLETED, 700, 700))
        stats.record(StreamReport(OUTCOME_DISCONNECTED, 100, 400))  # сэкономлено 300
        assert stats.saved_share == pytest.approx(300 / (800 + 300))

    def test_unknown_outcome(self):
        with pytest.raises(ValueError):
            GatewayStats().count("weird")


# ---------------------------------------------------------------- задание 2: поток событий


@pytest.mark.unit
class TestSseEventsHappyPath:
    def test_tokens_then_done(self):
        backend = steady(ANSWER, ttft_s=0.5, interval_s=0.1)
        reports = Reports()

        async def scenario():
            return await collect(sse_events(backend, "Как вернуть товар?", on_finish=reports))

        frames = run_virtual(scenario())
        events = parse(frames)
        assert [e for e, _ in events] == [EVENT_TOKEN] * 6 + [EVENT_DONE]
        assert "".join(d["text"] for e, d in events if e == EVENT_TOKEN) == "".join(ANSWER)
        assert events[-1][1] == {"tokens": 6, "finish_reason": "stop"}
        report = reports.one
        assert report.outcome == OUTCOME_COMPLETED
        assert report.tokens_generated == 6
        assert report.heartbeats == 0
        assert report.ttft_s == pytest.approx(0.5)
        assert report.duration_s == pytest.approx(1.0)
        assert report.tokens_saved == 0
        assert backend.closed == 1

    def test_finish_reason_is_forwarded(self):
        backend = steady(ANSWER[:2], finish_reason="length")

        async def scenario():
            return await collect(sse_events(backend, "q"))

        events = parse(run_virtual(scenario()))
        assert events[-1] == (EVENT_DONE, {"tokens": 2, "finish_reason": "length"})

    def test_stream_without_finish_reason_ends_with_stop(self):
        backend = steady(ANSWER[:3], finish_on_last=False)

        async def scenario():
            return await collect(sse_events(backend, "q"))

        events = parse(run_virtual(scenario()))
        assert events[-1] == (EVENT_DONE, {"tokens": 3, "finish_reason": "stop"})
        assert backend.closed == 1

    def test_usage_only_chunk_is_not_a_token(self):
        backend = steady(ANSWER[:4], tail_chunk=True)
        reports = Reports()

        async def scenario():
            return await collect(sse_events(backend, "q", on_finish=reports))

        events = parse(run_virtual(scenario()))
        assert [e for e, _ in events].count(EVENT_TOKEN) == 4
        assert events[-1] == (EVENT_DONE, {"tokens": 4, "finish_reason": "stop"})
        assert reports.one.tokens_generated == 4

    def test_prompt_and_params_reach_backend(self):
        backend = steady(ANSWER[:1])
        params = GenerationParams(max_tokens=64)

        async def scenario():
            return await collect(sse_events(backend, "q", params=params))

        run_virtual(scenario())
        assert backend.last_params is params

    def test_empty_stream_still_finishes(self):
        backend = FakeStreamBackend([], [])
        reports = Reports()

        async def scenario():
            return await collect(sse_events(backend, "q", on_finish=reports))

        events = parse(run_virtual(scenario()))
        assert events == [(EVENT_DONE, {"tokens": 0, "finish_reason": "stop"})]
        assert reports.one.ttft_s is None


@pytest.mark.unit
class TestHeartbeat:
    def test_heartbeats_during_long_wait_for_first_token(self):
        backend = steady(ANSWER[:2], ttft_s=40.0, interval_s=0.1)
        reports = Reports()

        async def scenario():
            return await collect(sse_events(backend, "q", heartbeat_interval_s=15.0, on_finish=reports))

        frames = run_virtual(scenario())
        beats = [t for t, f in frames if f == HEARTBEAT_FRAME]
        assert beats == [pytest.approx(15.0), pytest.approx(30.0)]
        first_token = next(t for t, f in frames if f.startswith("event: token"))
        assert first_token == pytest.approx(40.0)
        assert [f for _, f in frames][:2] == [HEARTBEAT_FRAME, HEARTBEAT_FRAME]
        assert reports.one.heartbeats == 2
        assert reports.one.ttft_s == pytest.approx(40.0)

    def test_no_heartbeat_when_tokens_flow(self):
        backend = steady(ANSWER, ttft_s=1.0, interval_s=5.0)

        async def scenario():
            return await collect(sse_events(backend, "q", heartbeat_interval_s=15.0))

        frames = run_virtual(scenario())
        assert all(f != HEARTBEAT_FRAME for _, f in frames)

    def test_timer_restarts_after_each_event(self):
        # токены в 0 с, 20 с, 40 с; пауза 20 с > 15 с, значит, по одному heartbeat в каждой паузе: в 15 и 35 секунд
        backend = FakeStreamBackend(ANSWER[:3], [0.0, 20.0, 20.0])

        async def scenario():
            return await collect(sse_events(backend, "q", heartbeat_interval_s=15.0))

        frames = run_virtual(scenario())
        beats = [t for t, f in frames if f == HEARTBEAT_FRAME]
        assert beats == [pytest.approx(15.0), pytest.approx(35.0)]

    def test_default_interval_is_below_typical_idle_timeout(self):
        assert 0 < DEFAULT_HEARTBEAT_INTERVAL_S <= 20.0

    @pytest.mark.parametrize("interval", [0, -1.0, math.nan, math.inf, True])
    def test_bad_interval(self, interval):
        async def scenario():
            await collect(sse_events(steady(ANSWER[:1]), "q", heartbeat_interval_s=interval))

        with pytest.raises(ValueError):
            run_virtual(scenario())

    def test_bad_expected_tokens(self):
        async def scenario():
            await collect(sse_events(steady(ANSWER[:1]), "q", expected_tokens=-1))

        with pytest.raises(ValueError):
            run_virtual(scenario())


@pytest.mark.unit
class TestClientDisconnect:
    def test_disconnect_between_tokens_stops_generation(self):
        backend = FakeStreamBackend(["т "] * 100, [0.1] * 100)
        reports = Reports()
        gone = DisconnectAt(0.35)

        async def scenario():
            frames = await collect(sse_events(backend, "q", is_disconnected=gone, expected_tokens=100, on_finish=reports))
            # поток бэкенда должен быть закрыт самим шлюзом сразу, а не сборщиком мусора где-то потом
            return frames, backend.closed

        frames, closed_right_away = run_virtual(scenario())
        assert closed_right_away == 1
        events = parse(frames)
        assert [e for e, _ in events] == [EVENT_TOKEN] * 4  # done не отправляем: слушать некому
        report = reports.one
        assert report.outcome == OUTCOME_DISCONNECTED
        assert report.tokens_generated == 4
        assert report.tokens_saved == 96
        assert backend.produced == 4
        assert backend.closed == 1  # поток бэкенда закрыт: на GPU это abort запроса

    def test_disconnect_during_stalled_prefill_is_found_by_heartbeat_tick(self):
        backend = FakeStreamBackend(["т "] * 50, [40.0] + [0.1] * 49)
        reports = Reports()
        gone = DisconnectAt(20.0)

        async def scenario():
            frames = await collect(
                sse_events(
                    backend, "q", params=GenerationParams(max_tokens=300), is_disconnected=gone,
                    heartbeat_interval_s=15.0, on_finish=reports,
                )
            )
            return frames, now()

        frames, finished_at = run_virtual(scenario())
        assert [f for _, f in frames] == [HEARTBEAT_FRAME]
        assert finished_at == pytest.approx(30.0)  # заметили на втором тике, а не после первого токена в 40 с
        report = reports.one
        assert report.outcome == OUTCOME_DISCONNECTED
        assert report.heartbeats == 1
        assert report.tokens_generated == 0
        assert report.tokens_planned == 300
        assert report.tokens_saved == 300
        assert backend.produced == 0
        assert backend.closed == 1

    def test_already_disconnected_never_starts_generation(self):
        backend = steady(ANSWER)
        reports = Reports()

        async def never_alive():
            return True

        async def scenario():
            return await collect(sse_events(backend, "q", is_disconnected=never_alive, on_finish=reports))

        assert run_virtual(scenario()) == []
        assert backend.produced == 0
        assert reports.one.outcome == OUTCOME_DISCONNECTED

    def test_disconnect_check_is_optional(self):
        async def scenario():
            return await collect(sse_events(steady(ANSWER[:2]), "q", is_disconnected=None))

        assert len(run_virtual(scenario())) == 3

    def test_expected_tokens_has_priority_over_max_tokens(self):
        backend = FakeStreamBackend(["т "] * 20, [0.1] * 20)
        reports = Reports()

        async def scenario():
            await collect(
                sse_events(
                    backend, "q", params=GenerationParams(max_tokens=300), expected_tokens=50,
                    is_disconnected=DisconnectAt(0.15), on_finish=reports,
                )
            )

        run_virtual(scenario())
        assert reports.one.tokens_planned == 50

    def test_planned_unknown_when_nothing_given(self):
        backend = FakeStreamBackend(["т "] * 20, [0.1] * 20)
        reports = Reports()

        async def scenario():
            await collect(sse_events(backend, "q", is_disconnected=DisconnectAt(0.15), on_finish=reports))

        run_virtual(scenario())
        assert reports.one.tokens_planned is None
        assert reports.one.tokens_saved == 0


@pytest.mark.unit
class TestCancellationFromOutside:
    def test_task_cancel_closes_backend_stream(self):
        backend = FakeStreamBackend(["т "] * 100, [0.1] * 100)
        reports = Reports()
        seen = []

        async def consumer():
            async for frame in sse_events(backend, "q", expected_tokens=100, on_finish=reports):
                seen.append(frame)

        async def scenario():
            task = asyncio.create_task(consumer())
            await asyncio.sleep(0.25)
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
            await asyncio.sleep(0)
            return task.cancelled()

        assert run_virtual(scenario()) is True  # отмена дошла до вызывающего, а не проглочена
        assert len(seen) == 2
        report = reports.one
        assert report.outcome == OUTCOME_CANCELLED
        assert report.tokens_generated == 2
        assert report.tokens_saved == 98
        assert backend.closed == 1

    def test_aclose_closes_backend_stream(self):
        backend = FakeStreamBackend(["т "] * 100, [0.1] * 100)
        reports = Reports()

        async def scenario():
            gen = sse_events(backend, "q", expected_tokens=100, on_finish=reports)
            count = 0
            async for _ in gen:
                count += 1
                if count == 3:
                    break
            await gen.aclose()
            assert backend.closed == 1  # закрыт сразу после aclose шлюза, без помощи сборщика мусора
            return count

        assert run_virtual(scenario()) == 3
        report = reports.one
        assert report.outcome == OUTCOME_CANCELLED
        assert report.tokens_generated == 3
        assert backend.closed == 1

    def test_on_finish_called_once_on_every_path(self):
        for outcome_backend in (steady(ANSWER), FakeStreamBackend(ANSWER, [0.1] * 6, fail_at=2)):
            reports = Reports()

            async def scenario():
                await collect(sse_events(outcome_backend, "q", on_finish=reports))

            run_virtual(scenario())
            assert len(reports.items) == 1

    def test_on_finish_error_does_not_break_stream(self):
        def broken(report):
            raise RuntimeError("метрики недоступны")

        async def scenario():
            return await collect(sse_events(steady(ANSWER[:3]), "q", on_finish=broken))

        events = parse(run_virtual(scenario()))
        assert events[-1][0] == EVENT_DONE


@pytest.mark.unit
class TestBackendFailure:
    def test_error_event_without_internal_details(self):
        backend = FakeStreamBackend(ANSWER, [0.1] * 6, fail_at=3)
        reports = Reports()

        async def scenario():
            return await collect(sse_events(backend, "q", on_finish=reports))

        frames = run_virtual(scenario())
        events = parse(frames)
        assert [e for e, _ in events] == [EVENT_TOKEN] * 3 + [EVENT_ERROR]
        assert events[-1][1] == {"error": "backend_error", "tokens": 3}
        assert all("gpu oom" not in f and "секретная" not in f for _, f in frames)
        report = reports.one
        assert report.outcome == OUTCOME_ERROR
        assert report.error == "RuntimeError"
        assert report.tokens_generated == 3
        assert report.tokens_saved == 0
        assert backend.closed == 1

    def test_error_before_first_token(self):
        backend = FakeStreamBackend(ANSWER, [0.1] * 6, fail_at=0)
        reports = Reports()

        async def scenario():
            return await collect(sse_events(backend, "q", on_finish=reports))

        events = parse(run_virtual(scenario()))
        assert events == [(EVENT_ERROR, {"error": "backend_error", "tokens": 0})]
        assert reports.one.ttft_s is None


@pytest.mark.unit
class TestCancellationScenario:
    def test_ten_streams_three_users_leave(self):
        """10 стримов по 200 токенов (0,05 с на токен); трое закрывают вкладку на 2,025 секунде."""
        stats = GatewayStats()

        async def one_stream(leaves):
            backend = FakeStreamBackend(["т "] * 200, [0.05] * 200)
            gone = DisconnectAt(2.025) if leaves else DisconnectAt(math.inf)
            await collect(sse_events(backend, "q", is_disconnected=gone, expected_tokens=200, on_finish=stats.record))
            return backend

        async def scenario():
            return await asyncio.gather(*[one_stream(i < 3) for i in range(10)])

        backends = run_virtual(scenario())
        assert stats.streams == 10
        assert stats.count(OUTCOME_COMPLETED) == 7
        assert stats.count(OUTCOME_DISCONNECTED) == 3
        # к 2,025 с выдано 40 токенов, ещё один успел прийти, пока шлюз ждал его (проверка — перед ожиданием)
        assert stats.tokens_generated == 7 * 200 + 3 * 41
        assert stats.tokens_saved == 3 * 159
        assert stats.saved_share == pytest.approx(477 / 2000)
        assert all(b.closed == 1 for b in backends)


# ---------------------------------------------------------------- задание 2: FastAPI-слой


@pytest.mark.unit
class TestGatewayRouter:
    def test_make_sse_response(self):
        async def events():
            yield HEARTBEAT_FRAME

        response = make_sse_response(events())
        assert response.media_type == SSE_MEDIA_TYPE
        assert response.headers["x-accel-buffering"] == "no"
        assert "no-transform" in response.headers["cache-control"]

    def _client(self, backend, stats=None, **kwargs):
        app = FastAPI()
        app.include_router(create_gateway_router(backend, stats=stats, **kwargs))
        return TestClient(app)

    def test_stream_endpoint(self):
        backend = steady(ANSWER)
        stats = GatewayStats()
        client = self._client(backend, stats)
        response = client.post("/stream", json={"prompt": "Как вернуть товар?", "max_tokens": 50})
        assert response.status_code == 200
        assert response.headers["content-type"].startswith(SSE_MEDIA_TYPE)
        assert response.headers["x-accel-buffering"] == "no"
        assert "no-transform" in response.headers["cache-control"]
        frames = [(0.0, chunk + "\n\n") for chunk in response.text.split("\n\n") if chunk]
        events = parse(frames)
        assert "".join(d["text"] for e, d in events if e == EVENT_TOKEN) == "".join(ANSWER)
        assert events[-1][0] == EVENT_DONE
        assert backend.last_params.max_tokens == 50
        assert stats.streams == 1
        assert stats.count(OUTCOME_COMPLETED) == 1
        assert stats.tokens_generated == 6

    def test_expected_tokens_option_is_used(self):
        stats = GatewayStats()
        client = self._client(steady(ANSWER), stats, expected_tokens=300)
        client.post("/stream", json={"prompt": "q"})
        assert stats.streams == 1

    def test_works_without_stats(self):
        client = self._client(steady(ANSWER[:2]))
        assert client.post("/stream", json={"prompt": "q"}).status_code == 200

    @pytest.mark.parametrize("body", [{"prompt": ""}, {"prompt": "q", "max_tokens": 0}, {}])
    def test_validation(self, body):
        client = self._client(steady(ANSWER))
        assert client.post("/stream", json=body).status_code == 422
