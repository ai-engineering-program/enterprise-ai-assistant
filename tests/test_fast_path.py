import asyncio
import dataclasses

import pytest
from httpx import ASGITransport, AsyncClient

from app.api import routes
from app.main import app
from app.routing.fast_path import (
    REASON_ESCALATED,
    UNVERIFIED_ANSWER,
    PipelineResult,
    build_prompt,
    run_pipeline,
)
from app.routing.paths import (
    ASYNC_PATH,
    ESCALATION_MARKER,
    ESCALATION_MODEL,
    FAST_PATH,
    PATH_CONFIGS,
    SLOW_PATH,
    TEMPLATES,
    select_path,
)
from app.routing.router import RouteDecision, RouteRequest


class Spy:
    """Запоминает вызовы retrieve и generate."""

    def __init__(self, answers=None, chunks=None, delay=0.0):
        self.answers = list(answers or ["ответ"])
        self.chunks = chunks if chunks is not None else ["фрагмент 1", "фрагмент 2"]
        self.delay = delay
        self.retrieve_calls: list[str] = []
        self.generate_calls: list[tuple[str, str, int]] = []

    async def retrieve(self, question):
        self.retrieve_calls.append(question)
        await asyncio.sleep(self.delay)
        return list(self.chunks)

    async def generate(self, model, prompt, max_output_tokens):
        self.generate_calls.append((model, prompt, max_output_tokens))
        await asyncio.sleep(self.delay)
        return self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]


def decide(text, cls="simple", model="small-local", **kwargs):
    return select_path(RouteRequest(text=text, **kwargs), RouteDecision(model=model, request_class=cls))


@pytest.mark.unit
class TestBuildPromptUnit:
    def test_question_only(self):
        assert build_prompt("Где касса?", []) == "Вопрос: Где касса?"

    def test_system_chunks_and_question_order(self):
        prompt = build_prompt("Где касса?", ["первый", "второй"], system="Инструкция")
        assert prompt == "Инструкция\n\n[Документ 1] первый\n\n[Документ 2] второй\n\nВопрос: Где касса?"

    def test_chunks_without_system(self):
        assert build_prompt("Q", ["a"]) == "[Документ 1] a\n\nВопрос: Q"


@pytest.mark.unit
@pytest.mark.asyncio
class TestRunPipelineUnit:
    async def test_template_calls_nothing(self):
        spy = Spy()
        result = await run_pipeline("Спасибо!", decide("Спасибо!"), retrieve=spy.retrieve, generate=spy.generate)
        assert isinstance(result, PipelineResult)
        assert result.answer == TEMPLATES["спасибо"]
        assert result.path == FAST_PATH and result.model is None
        assert result.retrieval_used is False and result.escalated is False
        assert result.reason == "template"
        assert spy.retrieve_calls == [] and spy.generate_calls == []

    async def test_fast_path_skips_retrieval(self):
        spy = Spy(answers=["Меня зовут Навигатор."])
        decision = decide("Как тебя зовут?")
        result = await run_pipeline("Как тебя зовут?", decision, retrieve=spy.retrieve, generate=spy.generate)
        assert result.answer == "Меня зовут Навигатор."
        assert result.path == FAST_PATH and result.model == "small-local"
        assert result.retrieval_used is False
        assert spy.retrieve_calls == []
        model, prompt, limit = spy.generate_calls[0]
        assert model == "small-local" and limit == PATH_CONFIGS[FAST_PATH].max_output_tokens
        assert ESCALATION_MARKER in prompt           # системная инструкция быстрого пути
        assert prompt.endswith("Вопрос: Как тебя зовут?")

    async def test_fast_answer_with_marker_escalates_to_slow(self):
        spy = Spy(answers=[ESCALATION_MARKER, "Ответ по документам"])
        decision = decide("Как тебя зовут?")
        result = await run_pipeline("Как тебя зовут?", decision, retrieve=spy.retrieve, generate=spy.generate)
        assert result.escalated is True
        assert result.path == SLOW_PATH and result.model == ESCALATION_MODEL
        assert result.reason == REASON_ESCALATED
        assert result.answer == "Ответ по документам"
        assert result.retrieval_used is True
        assert len(spy.retrieve_calls) == 1
        assert [call[0] for call in spy.generate_calls] == ["small-local", ESCALATION_MODEL]
        assert "[Документ 1] фрагмент 1" in spy.generate_calls[1][1]

    async def test_empty_fast_answer_escalates(self):
        spy = Spy(answers=["   ", "нормальный ответ"])
        result = await run_pipeline("Как тебя зовут?", decide("Как тебя зовут?"),
                                    retrieve=spy.retrieve, generate=spy.generate)
        assert result.escalated is True and result.answer == "нормальный ответ"

    async def test_slow_path_retrieves_and_limits_chunks(self):
        spy = Spy(answers=["Ответ"], chunks=[f"c{i}" for i in range(10)])
        decision = decide("Где регламент?")          # simple + маркер -> slow на small-local
        result = await run_pipeline("Где регламент?", decision, retrieve=spy.retrieve, generate=spy.generate)
        assert result.path == SLOW_PATH and result.model == "small-local"
        assert result.retrieval_used is True and result.escalated is False
        assert spy.retrieve_calls == ["Где регламент?"]
        prompt = spy.generate_calls[0][1]
        assert "[Документ 5] c4" in prompt and "[Документ 6]" not in prompt   # top_k = 5

    async def test_slow_path_uses_router_model(self):
        spy = Spy()
        decision = decide("Как оформить командировку?", cls="medium", model="mid-domestic")
        result = await run_pipeline("Как оформить командировку?", decision,
                                    retrieve=spy.retrieve, generate=spy.generate)
        assert result.model == "mid-domestic" and spy.generate_calls[0][0] == "mid-domestic"

    async def test_validation_failure_replaces_answer(self):
        spy = Spy(answers=["Выдуманный ответ"])
        decision = decide("Где регламент?")
        result = await run_pipeline("Где регламент?", decision, retrieve=spy.retrieve,
                                    generate=spy.generate, validate=lambda answer, chunks: False)
        assert result.answer == UNVERIFIED_ANSWER and result.validated is False

    async def test_validation_success_and_absence(self):
        decision = decide("Где регламент?")
        spy = Spy(answers=["Ответ"])
        ok = await run_pipeline("Где регламент?", decision, retrieve=spy.retrieve,
                                generate=spy.generate, validate=lambda a, c: True)
        assert ok.answer == "Ответ" and ok.validated is True
        spy = Spy(answers=["Ответ"])
        skipped = await run_pipeline("Где регламент?", decision, retrieve=spy.retrieve, generate=spy.generate)
        assert skipped.validated is None

    async def test_async_path_is_rejected(self):
        spy = Spy()
        decision = decide("Сравни три версии договора", cls="complex", model="strong-default")
        assert decision.path == ASYNC_PATH
        with pytest.raises(ValueError):
            await run_pipeline("Сравни три версии договора", decision,
                               retrieve=spy.retrieve, generate=spy.generate)
        assert spy.retrieve_calls == [] and spy.generate_calls == []

    async def test_deadline_is_enforced(self):
        spy = Spy(delay=0.3)
        decision = decide("Как тебя зовут?")
        decision = dataclasses.replace(decision, config=dataclasses.replace(decision.config, deadline_s=0.05))
        with pytest.raises(asyncio.TimeoutError):
            await run_pipeline("Как тебя зовут?", decision, retrieve=spy.retrieve, generate=spy.generate)


class FixedRouter:
    """Подставляет класс «простой», как после классификатора урока 3.3."""

    def route(self, request):
        return RouteDecision(model="small-local", request_class="simple", reason="test")


async def post_query(text):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        return await client.post("/query", json={"text": text})


@pytest.mark.unit
@pytest.mark.asyncio
class TestQueryWiringUnit:
    """Проверяют подключение быстрого пути к /query (TODO в app/api/routes.py)."""

    async def test_thanks_gets_template_without_retrieval(self, monkeypatch):
        monkeypatch.setattr(routes, "_router", FixedRouter(), raising=False)
        response = await post_query("Спасибо!")
        assert response.status_code == 200
        assert response.json()["answer"] == TEMPLATES["спасибо"]
        assert response.headers["X-Path"] == "fast"

    async def test_unknown_class_keeps_slow_path(self, monkeypatch):
        class NoClassRouter:
            def route(self, request):
                return RouteDecision(model="strong-default", reason="passthrough")

        monkeypatch.setattr(routes, "_router", NoClassRouter(), raising=False)
        response = await post_query("Спасибо!")
        assert response.status_code == 200
        assert response.headers["X-Path"] == "slow"
        assert response.json()["answer"] != TEMPLATES["спасибо"]


@pytest.mark.integration
@pytest.mark.asyncio
class TestFastPathIntegration:
    """Нужны запущенные Qdrant и локальная модель. Запуск вручную: pytest -m integration"""

    async def test_with_real_services(self):
        pytest.skip("Requires running Qdrant and local model — run manually")
