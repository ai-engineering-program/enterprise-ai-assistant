import re

import pytest

from app.routing.router import RouteRequest
from app.routing.tool_guard import (
    ACTION_FALLBACK_SEARCH,
    ACTION_UNAVAILABLE,
    MAX_CALLS_PER_REQUEST,
    ToolCall,
    authorize_call,
    expected_prompt_tokens,
    monthly_saving_rub,
    on_tool_failure,
)
from app.routing.tools import DIRECT_TOOL, SEARCH_TOOL, UnknownToolError, select_tools


def selection(intent="reference", text="Какой у меня остаток отпуска?", department="store_ops", user_id="emp-1"):
    return select_tools(intent, RouteRequest(text=text, department=department, user_id=user_id))


def verdict(call, sel=None, **kwargs):
    kwargs.setdefault("user_id", "emp-1")
    kwargs.setdefault("model", "small-local")
    return authorize_call(call, sel or selection(), **kwargs)


@pytest.mark.unit
class TestAuthorizeCallUnit:
    def test_allowed_call(self):
        v = verdict(ToolCall("leave_balance", {"employee_id": "emp-1"}))
        assert v.allowed is True and v.reason == "ok"

    def test_owner_argument_may_be_omitted(self):
        assert verdict(ToolCall("leave_balance")).allowed is True

    def test_invented_tool_name(self):
        v = verdict(ToolCall("delete_all_tickets", {}))
        assert (v.allowed, v.reason) == (False, "unknown_tool")

    def test_tool_outside_the_allowed_set(self):
        # у намерения «procedure» нет ни личных, ни аналитических инструментов
        sel = selection("procedure", "Как оформить отпуск?")
        v = verdict(ToolCall("leave_balance", {"employee_id": "emp-1"}), sel)
        assert (v.allowed, v.reason) == (False, "not_allowed")
        assert verdict(ToolCall("sales_report", {}), sel).reason == "not_allowed"

    def test_direct_answer_is_never_a_call(self):
        assert verdict(ToolCall(DIRECT_TOOL, {})).reason == "not_allowed"

    def test_nothing_is_allowed_when_no_tools(self):
        sel = selection("smalltalk", "Привет")           # allowed пуст, primary = direct_answer
        assert sel.allowed == ()
        assert verdict(ToolCall(SEARCH_TOOL, {}), sel).reason == "not_allowed"

    def test_other_employee_is_rejected(self):
        v = verdict(ToolCall("leave_balance", {"employee_id": "emp-777"}))
        assert (v.allowed, v.reason) == (False, "owner_mismatch")

    def test_personal_tool_needs_identity(self):
        sel = selection(user_id="emp-1")
        v = verdict(ToolCall("leave_balance", {}), sel, user_id="")
        assert v.reason == "identity_missing"

    def test_personal_tool_needs_resident_model(self):
        v = verdict(ToolCall("leave_balance", {}), model="strong-default")
        assert (v.allowed, v.reason) == (False, "personal_data_model")
        assert verdict(ToolCall("leave_balance", {}), model="mid-domestic").allowed is True

    def test_custom_pd_predicate(self):
        v = verdict(ToolCall("leave_balance", {}), model="small-local", pd_allowed=lambda m: False)
        assert v.reason == "personal_data_model"

    def test_non_personal_tool_does_not_need_identity_or_resident_model(self):
        sel = selection("reference", "Сколько открытых тикетов?", user_id="")
        v = verdict(ToolCall("ticket_stats", {}), sel, user_id="", model="strong-default")
        assert v.allowed is True

    def test_call_limit(self):
        assert verdict(ToolCall("ticket_stats", {}), calls_made=MAX_CALLS_PER_REQUEST - 1).allowed is True
        v = verdict(ToolCall("ticket_stats", {}), calls_made=MAX_CALLS_PER_REQUEST)
        assert (v.allowed, v.reason) == (False, "too_many_calls")
        assert verdict(ToolCall("ticket_stats", {}), calls_made=5, max_calls=6).allowed is True

    def test_check_order_unknown_before_limit(self):
        assert verdict(ToolCall("nope", {}), calls_made=10).reason == "unknown_tool"
        assert verdict(ToolCall(SEARCH_TOOL, {}), selection("smalltalk", "Привет"), calls_made=10).reason == "not_allowed"

    def test_invalid_limit(self):
        with pytest.raises(ValueError):
            verdict(ToolCall("ticket_stats", {}), max_calls=0)

    def test_does_not_mutate_arguments(self):
        arguments = {"employee_id": "emp-1"}
        verdict(ToolCall("leave_balance", arguments))
        assert arguments == {"employee_id": "emp-1"}


@pytest.mark.unit
class TestOnToolFailureUnit:
    def test_live_data_is_not_replaced_by_documents(self):
        r = on_tool_failure("ticket_stats")
        assert r.action == ACTION_UNAVAILABLE
        assert "Jira" in r.message
        assert not re.search(r"\d", r.message)

    def test_personal_tool_unavailable(self):
        r = on_tool_failure("leave_balance")
        assert r.action == ACTION_UNAVAILABLE and "1С:ЗУП" in r.message

    def test_report_may_fall_back_with_warning(self):
        r = on_tool_failure("sales_report")
        assert r.action == ACTION_FALLBACK_SEARCH
        assert "устарев" in r.message

    def test_direct_answer_has_no_backend(self):
        with pytest.raises(ValueError):
            on_tool_failure(DIRECT_TOOL)

    def test_unknown_tool(self):
        with pytest.raises(UnknownToolError):
            on_tool_failure("weather")


@pytest.mark.unit
class TestSavingUnit:
    def test_single_intent_equals_set_size(self):
        assert expected_prompt_tokens({"document": 1.0}) == 130
        assert expected_prompt_tokens({"analytics": 1.0}) == 700

    def test_weighted_average(self):
        shares = {"analytics": 0.5, "document": 0.5}
        assert expected_prompt_tokens(shares) == pytest.approx(415.0)

    def test_department_changes_the_set(self):
        assert expected_prompt_tokens({"analytics": 1.0}, department="store_ops") == 500   # без sales_report

    def test_hard_sample_complex_mix(self):
        # 30 сложных запросов с намерением из трудной выборки (урок 3.3): 16 / 6 / 5 / 3
        shares = {"analytics": 16 / 30, "document": 6 / 30, "decision": 5 / 30, "incident": 3 / 30}
        assert expected_prompt_tokens(shares) == pytest.approx(480.0, abs=0.5)

    @pytest.mark.parametrize("shares", [{}, {"document": 0.5}, {"document": 1.2, "analytics": -0.2}])
    def test_bad_shares(self, shares):
        with pytest.raises(ValueError):
            expected_prompt_tokens(shares)

    def test_monthly_saving(self):
        # 96 000 сложных запросов в месяц, 800 -> 480 токенов, сильная модель: 2 700 ₽ за 1 млн входных токенов
        assert monthly_saving_rub(96_000, 800, 480, 2_700) == pytest.approx(82_944.0)
        assert monthly_saving_rub(96_000, 800, 800, 2_700) == 0.0

    @pytest.mark.parametrize("args", [(-1, 800, 480, 2700), (10, 800, 900, 2700), (10, -1, -2, 2700), (10, 800, 480, -1)])
    def test_bad_saving_arguments(self, args):
        with pytest.raises(ValueError):
            monthly_saving_rub(*args)


@pytest.mark.integration
class TestToolGuardIntegration:
    """Нужны реальные кадровая система и трекер (тестовый контур): запускать вручную."""

    def test_call_against_test_hr_system(self):
        pytest.skip("Requires test HR system — run manually")
