import asyncio
import logging

import pytest
from httpx import ASGITransport, AsyncClient

from app.api import routes
from app.main import app
from app.routing.router import (
    DEFAULT_MODEL,
    PASSTHROUGH_REASON,
    ROUTER_ERROR_REASON,
    RouteDecision,
    RouteRequest,
    Router,
    route_safely,
)

QUERY_TEXT = "What is the leave policy?"
EXPECTED_ANSWER = f"[stub] context=0 chars, query={QUERY_TEXT}"


class SpyRouter(Router):
    """Запоминает, какие запросы получил, и ведёт себя как passthrough."""

    def __init__(self):
        super().__init__()
        self.requests: list[RouteRequest] = []

    def route(self, request: RouteRequest) -> RouteDecision:
        self.requests.append(request)
        return super().route(request)


class BrokenRouter(Router):
    def route(self, request: RouteRequest) -> RouteDecision:
        raise RuntimeError("classifier is down")


async def post_query(text: str = QUERY_TEXT):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        return await client.post("/query", json={"text": text})


@pytest.mark.unit
class TestRouterUnit:
    def test_passthrough_returns_default_model(self):
        decision = Router().route(RouteRequest(text="Какой у меня остаток отпуска?"))
        assert isinstance(decision, RouteDecision)
        assert decision.model == DEFAULT_MODEL
        assert decision.reason == PASSTHROUGH_REASON

    def test_passthrough_leaves_other_fields_empty(self):
        decision = Router().route(RouteRequest(text="любой запрос"))
        assert decision.request_class is None
        assert decision.tool is None
        assert decision.fallback_model is None

    def test_custom_default_model(self):
        decision = Router(default_model="gigachat-pro").route(RouteRequest(text="x"))
        assert decision.model == "gigachat-pro"

    def test_decision_does_not_depend_on_text(self):
        router = Router()
        short = router.route(RouteRequest(text="привет"))
        long = router.route(RouteRequest(text="сложный запрос " * 200, department="finance"))
        assert short == long

    def test_decision_is_immutable(self):
        decision = Router().route(RouteRequest(text="x"))
        with pytest.raises(Exception):
            decision.model = "other"  # type: ignore[misc]

    def test_route_safely_returns_router_decision(self):
        decision = route_safely(Router(default_model="m1"), RouteRequest(text="x"))
        assert decision.model == "m1"
        assert decision.reason == PASSTHROUGH_REASON

    def test_route_safely_swallows_errors(self, caplog):
        with caplog.at_level(logging.ERROR):
            decision = route_safely(BrokenRouter(), RouteRequest(text="x"))
        assert decision.model == DEFAULT_MODEL
        assert decision.reason == ROUTER_ERROR_REASON
        assert any(r.levelno >= logging.ERROR for r in caplog.records)


@pytest.mark.unit
class TestQueryWiringUnit:
    """Подключение к /query: поведение эндпоинта не должно измениться."""

    def test_module_has_default_router(self):
        assert isinstance(routes._router, Router)

    @pytest.mark.asyncio
    async def test_query_calls_router_once_with_request_text(self, monkeypatch):
        spy = SpyRouter()
        monkeypatch.setattr(routes, "_router", spy)
        response = await post_query()
        assert response.status_code == 200
        assert len(spy.requests) == 1
        assert spy.requests[0].text == QUERY_TEXT

    @pytest.mark.asyncio
    async def test_query_response_unchanged(self):
        response = await post_query()
        assert response.status_code == 200
        assert response.json() == {"answer": EXPECTED_ANSWER, "status": "ok"}
        assert "X-Response-Time-Ms" in response.headers

    @pytest.mark.asyncio
    async def test_broken_router_does_not_break_query(self, monkeypatch):
        monkeypatch.setattr(routes, "_router", BrokenRouter())
        response = await post_query()
        assert response.status_code == 200
        assert response.json()["answer"] == EXPECTED_ANSWER

    @pytest.mark.asyncio
    async def test_router_called_before_retrieval_timeout(self, monkeypatch):
        """Маршрутизация идёт до поиска: даже при таймауте поиска решение уже принято."""
        spy = SpyRouter()
        monkeypatch.setattr(routes, "_router", spy)
        monkeypatch.setattr(routes, "RETRIEVAL_TIMEOUT", 0.05)

        async def slow_retrieve(query):
            await asyncio.sleep(1)
            return []

        monkeypatch.setattr(routes, "_retrieve_primary", slow_retrieve)
        response = await post_query("slow query")
        assert response.status_code == 504
        assert len(spy.requests) == 1


@pytest.mark.integration
class TestRouterIntegration:
    """Нагрузочная репетиция «11.11» против запущенного сервиса. Запуск вручную."""

    def test_load_rehearsal(self):
        pytest.skip("Требуется запущенный сервис и стенд с квотой посредника — запускается вручную")
