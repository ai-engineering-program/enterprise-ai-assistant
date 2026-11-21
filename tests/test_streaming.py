import asyncio
import json

import pytest

from app.routing.streaming import (
    EVENT_DONE,
    EVENT_STATUS,
    EVENT_TOKEN,
    HEARTBEAT_COMMENT,
    HEARTBEAT_INTERVAL_S,
    STATUS_TEXTS,
    abandoned_request_cost,
    cancellation_saving,
    format_sse,
    generated_tokens,
    status_plan,
    stream_events,
)

# Цены strong-default, рубли за 1 млн токенов (models.yaml)
STRONG_IN, STRONG_OUT = 2700.0, 5400.0


class FakeSource:
    """Асинхронный источник с методом aclose: помнит, сколько элементов отдал и закрыт ли он."""

    def __init__(self, items):
        self.items = list(items)
        self.pulled = 0
        self.closed = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self.items:
            raise StopAsyncIteration
        self.pulled += 1
        return self.items.pop(0)

    async def aclose(self):
        self.closed = True


def make_disconnect(on_call: int | None):
    """is_disconnected, который отвечает True начиная с вызова номер on_call (нумерация с 1)."""
    state = {"calls": 0}

    async def is_disconnected() -> bool:
        state["calls"] += 1
        return on_call is not None and state["calls"] >= on_call

    is_disconnected.state = state
    return is_disconnected


def collect(agen) -> list[str]:
    async def run():
        return [event async for event in agen]

    return asyncio.run(run())


def parse(event: str) -> tuple[str, dict]:
    lines = event.rstrip("\n").split("\n")
    assert lines[0].startswith("event: ") and lines[1].startswith("data: ")
    assert event.endswith("\n\n")
    return lines[0][len("event: "):], json.loads(lines[1][len("data: "):])


@pytest.mark.unit
class TestConstantsAndTexts:
    def test_status_texts(self):
        assert STATUS_TEXTS["router"] == "Принял вопрос…"
        assert STATUS_TEXTS["embed"] == STATUS_TEXTS["search"] == "Ищу в регламентах…"
        assert STATUS_TEXTS["rerank"] == "Выбираю самые подходящие фрагменты…"
        assert STATUS_TEXTS["assemble"] == "Готовлю ответ…"
        assert STATUS_TEXTS["validate_full"] == "Проверяю ответ по источникам…"
        assert "validate_light" not in STATUS_TEXTS

    def test_heartbeat_is_below_proxy_timeout(self):
        assert HEARTBEAT_COMMENT.startswith(":") and HEARTBEAT_COMMENT.endswith("\n\n")
        assert HEARTBEAT_INTERVAL_S < 30.0


@pytest.mark.unit
class TestFormatSse:
    def test_format(self):
        assert format_sse("token", {"text": "Привет"}) == 'event: token\ndata: {"text": "Привет"}\n\n'

    def test_russian_not_escaped(self):
        assert "\\u" not in format_sse("status", {"text": "Ищу в регламентах…"})

    @pytest.mark.parametrize("event", ["", "a\nb"])
    def test_bad_event_name(self, event):
        with pytest.raises(ValueError):
            format_sse(event, {})


@pytest.mark.unit
class TestStatusPlan:
    def test_merges_repeated_texts(self):
        plan = status_plan(["router", "embed", "search", "assemble"])
        assert plan == [
            ("router", "Принял вопрос…"),
            ("embed", "Ищу в регламентах…"),
            ("assemble", "Готовлю ответ…"),
        ]

    def test_skips_stages_without_text(self):
        assert status_plan(["validate_light"]) == []
        assert status_plan([]) == []

    def test_same_text_again_after_other_is_shown(self):
        plan = status_plan(["embed", "assemble", "search"])
        assert [stage for stage, _ in plan] == ["embed", "assemble", "search"]


@pytest.mark.unit
class TestGeneratedTokens:
    @pytest.mark.parametrize(
        "elapsed, expected",
        [(0.5, 0), (1.65, 0), (2.65, 80), (6.0, 348), (11.65, 800), (30.0, 800)],
    )
    def test_progress(self, elapsed, expected):
        assert generated_tokens(elapsed, 1.65, 80.0, 800) == expected

    @pytest.mark.parametrize("args", [(-1, 1.0, 80.0, 800), (1, -1.0, 80.0, 800), (1, 1.0, 0.0, 800), (1, 1.0, 80.0, -1)])
    def test_invalid(self, args):
        with pytest.raises(ValueError):
            generated_tokens(*args)


@pytest.mark.unit
class TestAbandonedCost:
    def test_complex_request_without_cancellation(self):
        # урок 2.2: сложный запрос на сильной модели стоит 10,26 ₽
        cost = abandoned_request_cost(2200, 800, 348, STRONG_IN, STRONG_OUT, cancelled=False)
        assert cost == pytest.approx(10.26)

    def test_complex_request_cancelled_at_6s(self):
        cost = abandoned_request_cost(2200, 800, 348, STRONG_IN, STRONG_OUT, cancelled=True)
        assert cost == pytest.approx(5.94 + 348 * 5400 / 1e6)
        assert cost == pytest.approx(7.82, abs=0.01)

    def test_cancelled_before_generation_pays_input_only(self):
        assert abandoned_request_cost(2200, 800, 0, STRONG_IN, STRONG_OUT, cancelled=True) == pytest.approx(5.94)

    def test_invalid(self):
        with pytest.raises(ValueError):
            abandoned_request_cost(2200, 800, 801, STRONG_IN, STRONG_OUT, cancelled=True)
        with pytest.raises(ValueError):
            abandoned_request_cost(-1, 800, 0, STRONG_IN, STRONG_OUT, cancelled=True)
        with pytest.raises(ValueError):
            abandoned_request_cost(2200, 800, 0, -1.0, STRONG_OUT, cancelled=True)


@pytest.mark.unit
class TestCancellationSaving:
    @pytest.mark.parametrize(
        "leave_at, expected",
        [(1.0, 4.32), (6.0, 2.44), (10.0, 0.71), (12.0, 0.0), (20.0, 0.0)],
    )
    def test_saving_curve(self, leave_at, expected):
        saving = cancellation_saving(leave_at, 1.65, 80.0, 2200, 800, STRONG_IN, STRONG_OUT)
        assert saving == pytest.approx(expected, abs=0.01)

    def test_saving_never_negative(self):
        for leave_at in (0.0, 0.5, 3.3, 7.7, 99.0):
            assert cancellation_saving(leave_at, 1.65, 80.0, 2200, 800, STRONG_IN, STRONG_OUT) >= 0


@pytest.mark.unit
class TestStreamEvents:
    def test_happy_path_statuses_then_tokens_then_done(self):
        stages = FakeSource(["router", "embed", "search", "validate_light", "assemble"])
        tokens = FakeSource(["Ост", "аток ", "31 день"])
        events = collect(stream_events(stages, tokens, make_disconnect(None)))
        parsed = [parse(e) for e in events]
        assert [kind for kind, _ in parsed] == [
            EVENT_STATUS, EVENT_STATUS, EVENT_STATUS,            # router, embed (search слит с ним), assemble
            EVENT_TOKEN, EVENT_TOKEN, EVENT_TOKEN,
            EVENT_DONE,
        ]
        assert parsed[0][1] == {"stage": "router", "text": "Принял вопрос…"}
        assert parsed[1][1] == {"stage": "embed", "text": "Ищу в регламентах…"}
        assert parsed[2][1] == {"stage": "assemble", "text": "Готовлю ответ…"}
        assert [data["text"] for kind, data in parsed if kind == EVENT_TOKEN] == ["Ост", "аток ", "31 день"]
        assert parsed[-1][1] == {"tokens": 3}

    def test_no_stages_and_no_tokens_gives_only_done(self):
        events = collect(stream_events(FakeSource([]), FakeSource([]), make_disconnect(None)))
        assert [parse(e)[0] for e in events] == [EVENT_DONE]
        assert parse(events[0])[1] == {"tokens": 0}

    def test_disconnect_in_the_middle_of_tokens_cancels_generation(self):
        # вызовы is_disconnected: 1, 2 — стадии, 3 — «стадии кончились», 4 — первый токен, 5 — ЗДЕСЬ клиент ушёл
        stages = FakeSource(["router", "search"])
        tokens = FakeSource(["a", "b", "c", "d", "e"])
        abandoned = []
        events = collect(stream_events(stages, tokens, make_disconnect(5), on_abandon=abandoned.append))
        kinds = [parse(e)[0] for e in events]
        assert kinds == [EVENT_STATUS, EVENT_STATUS, EVENT_TOKEN]        # без done
        assert abandoned == [True]                                       # токен клиент уже увидел
        assert tokens.closed is True                                     # генерация отменена
        assert tokens.pulled == 1                                        # лишний токен у модели не просили
        assert len(tokens.items) == 4

    def test_disconnect_before_first_token(self):
        stages = FakeSource(["router", "embed"])
        tokens = FakeSource(["a", "b"])
        abandoned = []
        events = collect(stream_events(stages, tokens, make_disconnect(4), on_abandon=abandoned.append))
        assert [parse(e)[0] for e in events] == [EVENT_STATUS, EVENT_STATUS]
        assert abandoned == [False]            # токенов не видел: «ушёл, не увидев ничего»
        assert tokens.pulled == 0 and tokens.closed is True
        assert stages.closed is True

    def test_disconnect_during_stages(self):
        stages = FakeSource(["router", "embed", "search"])
        tokens = FakeSource(["a"])
        abandoned = []
        events = collect(stream_events(stages, tokens, make_disconnect(2), on_abandon=abandoned.append))
        assert [parse(e)[0] for e in events] == [EVENT_STATUS]
        assert abandoned == [False]
        assert tokens.pulled == 0 and tokens.closed is True

    def test_disconnect_at_the_very_end_is_abandon_not_done(self):
        # вызовы: 1 — стадии кончились, 2 — токен «a», 3 — проверка перед концом потока -> клиент ушёл
        stages = FakeSource([])
        tokens = FakeSource(["a"])
        abandoned = []
        events = collect(stream_events(stages, tokens, make_disconnect(3), on_abandon=abandoned.append))
        assert [parse(e)[0] for e in events] == [EVENT_TOKEN]
        assert abandoned == [True]

    def test_on_abandon_not_called_on_success(self):
        abandoned = []
        collect(stream_events(FakeSource(["router"]), FakeSource(["a"]), make_disconnect(None), on_abandon=abandoned.append))
        assert abandoned == []

    def test_outer_close_closes_token_source(self):
        # сервер закрывает генератор, когда соединение оборвалось (Starlette вызывает aclose)
        tokens = FakeSource(["a", "b", "c"])

        async def run():
            agen = stream_events(FakeSource([]), tokens, make_disconnect(None))
            first = await agen.__anext__()
            await agen.aclose()
            return first

        first = asyncio.run(run())
        assert parse(first)[0] == EVENT_TOKEN
        assert tokens.closed is True

    def test_works_with_plain_async_generators(self):
        async def stage_gen():
            yield "router"

        async def token_gen():
            yield "Привет"

        events = collect(stream_events(stage_gen(), token_gen(), make_disconnect(None)))
        assert [parse(e)[0] for e in events] == [EVENT_STATUS, EVENT_TOKEN, EVENT_DONE]


@pytest.mark.integration
class TestStreamingIntegration:
    """Требует запущенного сервиса: curl -N http://localhost:8000/query/stream ... (после подключения по TODO)."""

    def test_sse_endpoint_streams_statuses_before_tokens(self):
        pytest.skip("Запускать вручную после подключения к API")
