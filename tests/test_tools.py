import pytest

from app.routing.router import RouteDecision, RouteRequest, Router
from app.routing.tools import (
    DEFAULT_TOOLS,
    DIRECT_TOOL,
    INTENT_TOOLS,
    PERSONAL_DATA_MODELS,
    SEARCH_TOOL,
    Tool,
    ToolRegistry,
    ToolRouter,
    ToolSelection,
    UnknownToolError,
    default_registry,
    find_marker,
    normalize,
    select_tools,
)


def make_tool(name="t", **changes):
    values = dict(
        name=name, kind="api", description="Описание", backend="Система", sensitivity="internal",
        latency_s=0.5, description_tokens=100,
    )
    values.update(changes)
    return Tool(**values)


def req(text="", department="category_mgmt", user_id="emp-1", **kw):
    return RouteRequest(text=text, department=department, user_id=user_id, **kw)


class FixedRouter(Router):
    """Базовый маршрутизатор-заглушка: не зависит от урока 1.4."""

    def __init__(self, decision):
        self.decision = decision

    def route(self, request):
        return self.decision


@pytest.mark.unit
class TestToolUnit:
    def test_valid_tool(self):
        tool = make_tool()
        assert tool.name == "t" and tool.stale_ok is False and tool.departments == ()

    @pytest.mark.parametrize("changes", [
        {"name": ""}, {"description": ""}, {"kind": "rest"}, {"sensitivity": "secret"},
        {"latency_s": -0.1}, {"description_tokens": -1},
    ])
    def test_invalid_fields(self, changes):
        with pytest.raises(ValueError):
            make_tool(**changes)

    def test_direct_tool_has_no_description_tokens(self):
        with pytest.raises(ValueError):
            make_tool("direct_answer", kind="direct", description_tokens=10)
        assert make_tool("direct_answer", kind="direct", description_tokens=0).kind == "direct"


@pytest.mark.unit
class TestRegistryUnit:
    def test_default_registry_order_and_size(self):
        registry = default_registry()
        assert len(registry) == 7
        assert registry.names()[:2] == (DIRECT_TOOL, SEARCH_TOOL)
        assert [t.name for t in registry] == list(registry.names())

    def test_six_described_tools_take_800_tokens(self):
        registry = default_registry()
        described = [n for n in registry.names() if n != DIRECT_TOOL]
        assert len(described) == 6
        assert registry.prompt_tokens(described) == 800

    def test_prompt_tokens_counts_duplicates_once(self):
        registry = default_registry()
        assert registry.prompt_tokens([SEARCH_TOOL, SEARCH_TOOL]) == 130
        assert registry.prompt_tokens([]) == 0

    def test_unknown_tool(self):
        registry = default_registry()
        with pytest.raises(UnknownToolError):
            registry.get("weather")
        with pytest.raises(UnknownToolError):
            registry.prompt_tokens(["weather"])
        assert "ticket_stats" in registry and "weather" not in registry

    def test_registry_validation(self):
        direct = make_tool(DIRECT_TOOL, kind="direct", description_tokens=0)
        with pytest.raises(ValueError):
            ToolRegistry([])
        with pytest.raises(ValueError):
            ToolRegistry([make_tool("a")])                      # нет прямого ответа
        with pytest.raises(ValueError):
            ToolRegistry([direct, make_tool("a"), make_tool("a")])   # повтор имени

    def test_default_tools_are_frozen_facts(self):
        names = [t.name for t in DEFAULT_TOOLS]
        assert len(names) == len(set(names))
        leave = default_registry().get("leave_balance")
        assert leave.sensitivity == "personal" and leave.requires_identity


@pytest.mark.unit
class TestMarkersUnit:
    def test_normalize(self):
        assert normalize("  Сколько  ЕЩЁ\tтикетов?\n") == "сколько еще тикетов?"

    def test_find_marker_by_word(self):
        assert find_marker("ticket_stats", "Сколько открытых тикетов в команде?") == "тикет"
        assert find_marker("stock_balance", "Что на складе?") == "на складе"

    def test_find_marker_ticket_key_is_case_sensitive(self):
        assert find_marker("ticket_stats", "Статус SUPPORT-8842?") == "SUPPORT-8842"
        assert find_marker("ticket_stats", "Статус support-8842?") is None

    def test_find_marker_none(self):
        assert find_marker("ticket_stats", "Как оформить отпуск?") is None
        assert find_marker(SEARCH_TOOL, "что угодно") is None


@pytest.mark.unit
class TestSelectToolsUnit:
    def test_ticket_question_goes_to_tracker_not_search(self):
        s = select_tools("reference", req("Сколько открытых тикетов в команде?", department="it"))
        assert s.primary == "ticket_stats" and s.reason == "marker"
        assert SEARCH_TOOL in s.allowed        # поиск остаётся в наборе как запасной для модели

    def test_howto_about_tickets_stays_in_search(self):
        s = select_tools("procedure", req("Как завести тикет в Jira по новой форме?"))
        assert s.primary == SEARCH_TOOL and s.allowed == (SEARCH_TOOL,) and s.reason == "default_search"

    def test_leave_balance_with_identity(self):
        s = select_tools("reference", req("Какой у меня остаток отпуска?", department="store_ops"))
        assert s.primary == "leave_balance" and "leave_balance" in s.allowed

    def test_leave_balance_without_identity_is_denied(self):
        s = select_tools("reference", req("Какой у меня остаток отпуска?", user_id=""))
        assert "leave_balance" in s.denied and "leave_balance" not in s.allowed
        assert s.primary == SEARCH_TOOL and s.reason == "default_search"

    def test_smalltalk_is_direct(self):
        s = select_tools("smalltalk", req("Доброе утро!"))
        assert (s.primary, s.allowed, s.reason, s.prompt_tokens) == (DIRECT_TOOL, (), "no_tools", 0)
        assert select_tools("drafting", req("Перепиши письмо вежливее")).primary == DIRECT_TOOL

    def test_calculation_with_digits_uses_calculator(self):
        s = select_tools("calculation", req("Сколько отпускных мне положено за 14 дней при окладе 80000 ₽?"))
        assert s.primary == "calculator" and s.reason == "marker"

    def test_calculation_without_numbers_goes_to_search(self):
        s = select_tools("calculation", req("Как считаются отпускные?"))
        assert s.primary == SEARCH_TOOL and s.reason == "default_search"

    def test_digits_are_not_a_calculation_sign_for_other_intents(self):
        s = select_tools("comparison", req("Сравни регламенты 2025 и 2026 годов"))
        assert s.primary == SEARCH_TOOL

    def test_analytics_denied_sales_for_store_ops(self):
        s = select_tools("analytics", req("Почему упали продажи молока?", department="store_ops"))
        assert "sales_report" in s.denied and "sales_report" not in s.allowed
        assert s.primary == SEARCH_TOOL

    def test_analytics_sales_for_category_management(self):
        s = select_tools("analytics", req("Почему упали продажи молока?", department="category_mgmt"))
        assert s.primary == "sales_report" and s.denied == ()

    def test_ticket_key_selects_tracker(self):
        s = select_tools("incident", req("Что с ATLAS-231?"))
        assert s.primary == "ticket_stats"

    def test_first_matching_candidate_wins_in_intent_order(self):
        s = select_tools("reference", req("Сколько открытых тикетов и что на складе?"))
        assert s.primary == "stock_balance"        # в INTENT_TOOLS["reference"] он раньше ticket_stats

    def test_allowed_in_registry_order_for_stable_cache(self):
        s = select_tools("reference", req("что-то"))
        assert s.allowed == (SEARCH_TOOL, "ticket_stats", "leave_balance", "stock_balance")
        assert s.prompt_tokens == 500

    def test_analytics_set_tokens(self):
        s = select_tools("analytics", req("Динамика продаж"))
        assert s.prompt_tokens == 700

    @pytest.mark.parametrize("intent", [None, "unknown", "weather"])
    def test_unknown_intent_is_safe_minimum(self, intent):
        s = select_tools(intent, req("Какой у меня остаток отпуска?", department="store_ops"))
        assert s.primary == SEARCH_TOOL and s.reason == "intent_unknown"
        assert "leave_balance" not in s.allowed            # личные данные «на всякий случай» не раздаём
        assert "sales_report" not in s.allowed             # доступ по подразделению соблюдается
        assert DIRECT_TOOL not in s.allowed
        assert s.denied == ()
        assert s.allowed == (SEARCH_TOOL, "ticket_stats", "stock_balance", "calculator")

    def test_default_first_when_registry_has_no_search(self):
        direct = make_tool(DIRECT_TOOL, kind="direct", description_tokens=0)
        registry = ToolRegistry([direct, make_tool("ticket_stats"), make_tool("calculator", kind="calc")])
        s = select_tools("analytics", req("Что-то непонятное"), registry)
        assert s.primary == "ticket_stats" and s.reason == "default_first"
        assert s.allowed == ("ticket_stats", "calculator")       # отсутствующие в реестре имена пропущены

    def test_is_pure_and_deterministic(self):
        registry = default_registry()
        request = req("Сколько открытых тикетов?")
        assert select_tools("reference", request, registry) == select_tools("reference", request, registry)
        assert len(registry) == 7

    def test_intent_table_refers_to_real_tools(self):
        names = set(default_registry().names())
        for intent, tools in INTENT_TOOLS.items():
            assert set(tools) <= names, intent

    def test_returns_selection_type(self):
        assert isinstance(select_tools("reference", req("x")), ToolSelection)


@pytest.mark.unit
class TestToolRouterUnit:
    def base(self, model="small-local", fallback=None, reason="class:simple"):
        return FixedRouter(RouteDecision(model=model, request_class="simple", fallback_model=fallback, reason=reason))

    def test_fills_tool_and_extends_reason(self):
        router = ToolRouter(self.base(), lambda text: "reference")
        d = router.route(req("Сколько открытых тикетов в команде?"))
        assert d.tool == "ticket_stats" and d.model == "small-local" and d.request_class == "simple"
        assert d.reason == "class:simple;tool:ticket_stats:marker"

    def test_empty_base_reason_has_no_leading_separator(self):
        router = ToolRouter(self.base(reason=""), lambda text: "smalltalk")
        d = router.route(req("Привет"))
        assert d.tool == DIRECT_TOOL and d.reason == "tool:direct_answer:no_tools"

    def test_personal_tool_moves_off_strong_model(self):
        router = ToolRouter(self.base("strong-default", fallback="strong-default"), lambda text: "reference")
        d = router.route(req("Какой у меня остаток отпуска?"))
        assert d.tool == "leave_balance"
        assert d.model == "mid-domestic" and d.fallback_model is None
        assert d.reason.endswith(";personal_tool:leave_balance")

    def test_personal_tool_keeps_allowed_model_and_fallback(self):
        router = ToolRouter(self.base("small-local", fallback="mid-domestic"), lambda text: "reference")
        d = router.route(req("Какой у меня остаток отпуска?"))
        assert d.model == "small-local" and d.fallback_model == "mid-domestic"
        assert "personal_tool" not in d.reason

    def test_non_personal_tool_keeps_strong_model(self):
        router = ToolRouter(self.base("strong-default"), lambda text: "reference")
        d = router.route(req("Сколько открытых тикетов в команде?"))
        assert d.model == "strong-default"

    def test_custom_pd_predicate(self):
        router = ToolRouter(self.base("mid-domestic"), lambda text: "reference",
                            pd_allowed=lambda m: m == "small-local", personal_model="small-local")
        d = router.route(req("Какой у меня остаток отпуска?"))
        assert d.model == "small-local"

    def test_bad_personal_model_is_configuration_error(self):
        with pytest.raises(ValueError):
            ToolRouter(self.base(), lambda text: None, personal_model="strong-default")

    def test_broken_intent_function_does_not_break_request(self):
        def broken(text):
            raise RuntimeError("классификатор недоступен")
        d = ToolRouter(self.base(), broken).route(req("Какой у меня остаток отпуска?"))
        assert d.tool == SEARCH_TOOL and d.reason.endswith("tool:knowledge_search:intent_unknown")

    def test_base_router_errors_propagate(self):
        class Broken(Router):
            def __init__(self): pass
            def route(self, request): raise RuntimeError("boom")
        with pytest.raises(RuntimeError):
            ToolRouter(Broken(), lambda text: None).route(req("x"))

    def test_route_with_tools_returns_selection(self):
        router = ToolRouter(self.base(), lambda text: "calculation")
        d, s = router.route_with_tools(req("Посчитай 12% от 80000"))
        assert d.tool == s.primary == "calculator"
        assert "calculator" in s.allowed

    def test_is_a_router_with_default_model(self):
        router = ToolRouter(self.base(), lambda text: None)
        assert isinstance(router, Router)
        assert router.default_model == "strong-default"      # у FixedRouter своего default_model нет

    def test_personal_data_models_constant(self):
        assert PERSONAL_DATA_MODELS == {"small-local", "mid-domestic"}


@pytest.mark.integration
class TestToolRouterIntegration:
    """Нужен обученный классификатор и модель эмбеддингов: запускать вручную."""

    def test_with_real_classifier(self):
        pytest.skip("Requires embedding model — run manually")
