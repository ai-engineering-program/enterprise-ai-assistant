from __future__ import annotations

from decimal import Decimal
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict, Field

from app.agents.loop import (
    ROLE_ASSISTANT,
    ROLE_TOOL,
    ROLE_USER,
    Message,
    ModelTurn,
    Observation,
    StepEvent,
    ToolCall,
    UnknownAgentToolError,
)
from app.agents.tool_call_validator import (
    CHECK_EXISTS,
    CHECK_GROUNDING,
    CHECK_RULES,
    CHECK_SCHEMA,
    DEFAULT_POLICY,
    FEEDBACK_FOOTER,
    FEEDBACK_FOOTER_FATAL,
    ISSUE_BAD_ARGUMENT,
    ISSUE_RULE,
    ISSUE_RULE_CRASHED,
    ISSUE_UNGROUNDED,
    ISSUE_UNKNOWN_TOOL,
    KIND_AMOUNT,
    KIND_ID,
    ORIGIN_OBSERVATION,
    ORIGIN_USER,
    CallCheck,
    CallIssue,
    CriticalArg,
    EvidenceLedger,
    GroundingPolicy,
    RuleContext,
    ToolCallValidator,
    amount_limit,
    clip_value,
    extract_amounts,
    format_feedback,
    ledger_from_messages,
    looks_like_error,
    normalize_id,
    parse_amount,
    run_rules,
    suggest_names,
    value_in_text,
)
from app.agents.tool_executor import GuardVerdict
from app.agents.tool_registry import ToolSpec
from app.structured.semantic import AMOUNT_NEGATIVE, AMOUNT_TOO_LARGE, RULE_CRASHED, SemanticConfig


# --------------------------------------------------------------------------
# Вспомогательные объекты. Тесты не используют TODO-функции других уроков:
# каталог, инструменты и траектории — свои.
# --------------------------------------------------------------------------


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class OrderArgs(Strict):
    order_id: str = Field(description="Номер заказа, например ORD-1042")


class FindOrdersArgs(Strict):
    customer_id: str = Field(description="Идентификатор клиента")


class RefundArgs(Strict):
    order_id: str = Field(description="Номер заказа")
    amount: float = Field(description="Сумма возврата в рублях")
    reason: str = Field(default="", description="Причина")


class TicketArgs(Strict):
    ticket_id: str = Field(description="Ключ тикета, например SUP-77")


class CustomerArgs(Strict):
    customer_id: str = Field(description="Идентификатор клиента")


MODELS: dict[str, type[BaseModel]] = {
    "get_order": OrderArgs,
    "update_order": OrderArgs,
    "find_orders": FindOrdersArgs,
    "refund_create": RefundArgs,
    "ticket_close": TicketArgs,
    "get_customer": CustomerArgs,
}


class FakeCatalog:
    def __init__(self, names: tuple[str, ...] | None = None) -> None:
        self._names = names or tuple(MODELS)

    def names(self) -> tuple[str, ...]:
        return self._names

    def spec(self, name: str) -> ToolSpec:
        if name not in self._names:
            raise UnknownAgentToolError(name)
        return ToolSpec(name, "Тестовый инструмент: читает данные заказов. Для записи не годится.", MODELS[name])


def make_validator(**kw: Any) -> ToolCallValidator:
    catalog = kw.pop("catalog", None) or FakeCatalog()
    return ToolCallValidator(catalog, **kw)


def obs(text: str, *, error: bool = False, tool: str = "find_orders") -> Observation:
    return Observation(tool, text, is_error=error)


def refund(order_id: str = "ORD-1042", amount: float = 1200.0) -> ToolCall:
    return ToolCall("refund_create", {"order_id": order_id, "amount": amount})


# --------------------------------------------------------------------------
# Подсказки и сравнение значений
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestSuggestNames:
    def test_close_name_is_suggested(self):
        assert suggest_names("get_orders", ["get_order", "refund_create", "ticket_close"]) == ["get_order"]

    def test_most_similar_first(self):
        result = suggest_names("get_ordr", ["get_order_status", "get_order", "get_customer"], limit=2)
        assert result[0] == "get_order"
        assert len(result) <= 2

    def test_exact_name_gives_nothing(self):
        assert suggest_names("get_order", ["get_order", "get_orders"]) == []

    def test_no_similar_names(self):
        assert suggest_names("drop_database", ["get_order", "refund_create"]) == []

    def test_case_insensitive_returns_original_spelling(self):
        assert suggest_names("GET_ORDER", ["Get_Order", "refund_create"]) == ["Get_Order"]

    def test_limit_below_one(self):
        assert suggest_names("get_orders", ["get_order"], limit=0) == []

    def test_limit_applied(self):
        names = ["get_order_a", "get_order_b", "get_order_c", "get_order_d"]
        assert len(suggest_names("get_order", names, limit=2)) == 2


@pytest.mark.unit
class TestNormalizeAndParse:
    def test_normalize_id(self):
        assert normalize_id("  ORD–1042 ") == "ord-1042"
        assert normalize_id(42) == "42"
        assert normalize_id(None) == ""
        assert normalize_id("ORD\xa01042") == "ord 1042"

    @pytest.mark.parametrize(
        "raw, expected",
        [
            (1200, Decimal("1200")),
            (1200.5, Decimal("1200.5")),
            ("1 200,50", Decimal("1200.50")),
            ("1\xa0200", Decimal("1200")),
            ("-5", Decimal("-5")),
            (Decimal("3.1"), Decimal("3.1")),
        ],
    )
    def test_parse_amount_ok(self, raw, expected):
        assert parse_amount(raw) == expected

    @pytest.mark.parametrize("raw", [True, "много", "12 руб", None, [1], float("nan"), float("inf"), ""])
    def test_parse_amount_rejects(self, raw):
        assert parse_amount(raw) is None

    def test_extract_amounts_formats(self):
        text = "Верните 1 200,50 ₽ за заказ ORD-1042, доставка 350 руб. и 12.5 бонусов."
        found = extract_amounts(text)
        assert Decimal("1200.50") in found
        assert Decimal("350") in found
        assert Decimal("12.5") in found

    def test_extract_amounts_ignores_digits_inside_ids(self):
        assert Decimal("1042") not in extract_amounts("Заказ ORD-1042 оформлен")
        assert Decimal("1042") not in extract_amounts("Артикул SKU1042")

    def test_extract_amounts_nbsp_thousands(self):
        assert Decimal("12000") in extract_amounts("сумма 12\xa0000 рублей")

    def test_extract_amounts_does_not_split_long_numbers(self):
        found = extract_amounts("итого 12000 рублей")
        assert Decimal("12000") in found
        assert Decimal("1200") not in found


@pytest.mark.unit
class TestValueInText:
    def test_id_case_and_dash_insensitive(self):
        assert value_in_text("ord-1042", "Мой заказ ORD–1042 не пришёл")

    def test_id_must_be_whole_token(self):
        assert not value_in_text("ORD-10", "заказ ORD-1042")
        assert not value_in_text("ORD-1042", "заказ ORD-10421")

    def test_digits_of_id_are_not_an_id(self):
        assert not value_in_text("1042", "заказ ORD-1042")

    def test_phone_does_not_ground_order_id(self):
        assert not value_in_text("9161234567", "перезвоните на +7 916 123-45-67")
        assert not value_in_text("9161234567", "телефон +79161234567")

    def test_punctuation_around_id_is_ok(self):
        assert value_in_text("ORD-1042", "Заказ ORD-1042, статус: в пути.")
        assert value_in_text("ORD-1042", "(ORD-1042)")

    def test_int_id(self):
        assert value_in_text(5521, "клиент 5521 обратился")

    def test_empty_value_is_never_grounded(self):
        assert not value_in_text("", "любой текст")
        assert not value_in_text(None, "любой текст")

    def test_amount_by_value_not_by_format(self):
        assert value_in_text(1200, "верните 1 200 рублей", KIND_AMOUNT)
        assert value_in_text(1200.0, "верните 1200,00 руб", KIND_AMOUNT)
        assert not value_in_text(12000, "верните 1 200 рублей", KIND_AMOUNT)

    def test_amount_not_taken_from_order_number(self):
        assert not value_in_text(1042, "заказ ORD-1042", KIND_AMOUNT)

    def test_non_numeric_amount_is_not_grounded(self):
        assert not value_in_text("много", "много денег", KIND_AMOUNT)

    def test_unknown_kind(self):
        with pytest.raises(ValueError):
            value_in_text("x", "x", "mystery")

    def test_clip_value(self):
        assert clip_value("a\nb") == "a b"
        assert len(clip_value("x" * 100)) == 40
        assert clip_value("x" * 100).endswith("…")


# --------------------------------------------------------------------------
# Реестр происхождения
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestLedger:
    def test_user_text_and_observation_are_evidence(self):
        ledger = EvidenceLedger()
        assert ledger.add_user_text("Где заказ ORD-1042?")
        assert ledger.add_observation(obs("Заказы клиента: ORD-2001, ORD-2002"), step=1)
        assert len(ledger) == 2
        assert ledger.items[0].origin == ORIGIN_USER
        assert ledger.items[1].origin == ORIGIN_OBSERVATION
        assert ledger.items[1].step == 1

    def test_find_returns_origin(self):
        ledger = EvidenceLedger()
        ledger.add_user_text("Где заказ ORD-1042?")
        ledger.add_observation(obs("Заказы: ORD-2001"), step=2)
        assert ledger.find("ORD-1042").origin == ORIGIN_USER
        assert ledger.find("ord-2001").origin == ORIGIN_OBSERVATION
        assert ledger.find("ORD-9999") is None

    def test_find_first_in_insertion_order(self):
        ledger = EvidenceLedger()
        ledger.add_observation(obs("ORD-1"), step=1)
        ledger.add_user_text("ORD-1")
        assert ledger.find("ORD-1").origin == ORIGIN_OBSERVATION

    def test_error_observation_is_not_evidence(self):
        ledger = EvidenceLedger()
        assert ledger.add_observation(obs("Заказ ORD-9999 не найден", error=True)) is False
        assert len(ledger) == 0
        assert ledger.find("ORD-9999") is None

    def test_blank_texts_are_skipped(self):
        ledger = EvidenceLedger()
        assert ledger.add_user_text("   ") is False
        assert ledger.add_observation(obs("")) is False
        assert len(ledger) == 0

    def test_find_amount(self):
        ledger = EvidenceLedger()
        ledger.add_observation(obs("Сумма заказа: 1 200,00 ₽"))
        assert ledger.find(1200, KIND_AMOUNT) is not None
        assert ledger.find(1000, KIND_AMOUNT) is None

    def test_items_is_a_snapshot(self):
        ledger = EvidenceLedger()
        before = ledger.items
        ledger.add_user_text("привет")
        assert before == ()
        assert len(ledger.items) == 1


@pytest.mark.unit
class TestLedgerFromMessages:
    def test_roles_are_filtered(self):
        messages = [
            Message(ROLE_USER, "Верните деньги за ORD-1042"),
            Message(ROLE_ASSISTANT, "Проверю заказ ORD-7777", tool_call=ToolCall("get_order", {"order_id": "ORD-7777"})),
            Message(ROLE_TOOL, "Статус: оплачен. Заказ ORD-1042", tool_name="get_order"),
        ]
        ledger = ledger_from_messages(messages)
        assert len(ledger) == 2
        assert ledger.find("ORD-7777") is None
        assert ledger.find("ORD-1042") is not None

    def test_executor_error_texts_are_skipped(self):
        messages = [
            Message(ROLE_TOOL, "Ошибка вызова get_order [rejected]: Заказ ORD-9999 не найден", tool_name="get_order"),
            Message(
                ROLE_TOOL,
                "Инструмент get_order не удалось выполнить [timeout]: ORD-8888\nНе повторяйте",
                tool_name="get_order",
            ),
        ]
        ledger = ledger_from_messages(messages)
        assert len(ledger) == 0

    def test_custom_error_detector(self):
        messages = [Message(ROLE_TOOL, "ERR ORD-1", tool_name="t"), Message(ROLE_TOOL, "OK ORD-2", tool_name="t")]
        ledger = ledger_from_messages(messages, is_error=lambda text: text.startswith("ERR"))
        assert ledger.find("ORD-1") is None
        assert ledger.find("ORD-2") is not None

    def test_step_is_message_index(self):
        ledger = ledger_from_messages([Message(ROLE_USER, "a"), Message(ROLE_USER, "ORD-5")])
        assert ledger.find("ORD-5").step == 1

    def test_looks_like_error(self):
        assert looks_like_error("Ошибка вызова get_order [invalid_arguments]: ...")
        assert looks_like_error("Инструмент x не удалось выполнить [timeout]: ...")
        assert not looks_like_error("Заказ ORD-1 в пути")


# --------------------------------------------------------------------------
# Правила
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestRules:
    def ctx(self, **kw: Any) -> RuleContext:
        return RuleContext("refund_create", EvidenceLedger(), SemanticConfig(**kw))

    def test_run_rules_collects_all_errors_in_order(self):
        def first(subject, ctx):
            return amount_limit("amount", 100)(subject, ctx)

        def second(subject, ctx):
            return amount_limit("amount", 50)(subject, ctx)

        errors = run_rules([first, second], RefundArgs(order_id="ORD-1", amount=500), self.ctx())
        assert [e.error_type for e in errors] == [AMOUNT_TOO_LARGE, AMOUNT_TOO_LARGE]

    def test_crashing_rule_does_not_stop_chain(self):
        def boom(subject, ctx):
            raise RuntimeError("secret-dsn://db")

        errors = run_rules(
            [boom, amount_limit("amount", 100)], RefundArgs(order_id="ORD-1", amount=500), self.ctx()
        )
        assert [e.error_type for e in errors] == [RULE_CRASHED, AMOUNT_TOO_LARGE]
        assert errors[0].path == "$"
        assert "boom" in errors[0].message
        assert "secret-dsn" in errors[0].message

    def test_no_rules_no_errors(self):
        assert run_rules([], RefundArgs(order_id="ORD-1", amount=5), self.ctx()) == ()

    def test_amount_limit_positive(self):
        rule = amount_limit("amount", 10_000)
        assert rule(RefundArgs(order_id="ORD-1", amount=5000), self.ctx()) == []

    def test_amount_limit_zero_and_negative(self):
        rule = amount_limit("amount", 10_000)
        for value in (0, -50):
            errors = rule(RefundArgs(order_id="ORD-1", amount=value), self.ctx())
            assert [(e.path, e.error_type) for e in errors] == [("$.amount", AMOUNT_NEGATIVE)]

    def test_amount_limit_boundary_is_allowed(self):
        rule = amount_limit("amount", 10_000)
        assert rule(RefundArgs(order_id="ORD-1", amount=10_000), self.ctx()) == []
        errors = rule(RefundArgs(order_id="ORD-1", amount=10_000.01), self.ctx())
        assert [e.error_type for e in errors] == [AMOUNT_TOO_LARGE]

    def test_amount_limit_default_from_config(self):
        rule = amount_limit("amount")
        errors = rule(RefundArgs(order_id="ORD-1", amount=600), self.ctx(max_amount=500))
        assert [e.error_type for e in errors] == [AMOUNT_TOO_LARGE]

    def test_amount_limit_missing_field_is_ignored(self):
        assert amount_limit("amount")(OrderArgs(order_id="ORD-1"), self.ctx()) == []

    def test_amount_limit_name(self):
        assert amount_limit("amount").__name__ == "amount_limit_amount"


# --------------------------------------------------------------------------
# Валидатор: уровни проверки
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestExistsLevel:
    def test_unknown_tool_with_suggestion(self):
        validator = make_validator(catalog=FakeCatalog(("get_customer", "get_order", "refund_create")))
        check = validator.validate(ToolCall("get_customer_by_email", {"email": "a@b.ru"}))
        assert not check.ok
        assert check.checked == (CHECK_EXISTS,)
        assert check.failed_check == CHECK_EXISTS
        issue = check.issues[0]
        assert issue.kind == ISSUE_UNKNOWN_TOOL
        assert issue.path == "$"
        assert "get_customer_by_email" in issue.message
        assert "Возможно, вы имели в виду: get_customer" in issue.hint
        assert "Доступные инструменты: get_customer, get_order, refund_create." in issue.hint

    def test_unknown_tool_without_similar_names(self):
        validator = make_validator(catalog=FakeCatalog(("get_order", "refund_create")))
        issue = validator.validate(ToolCall("drop_everything", {})).issues[0]
        assert "Возможно" not in issue.hint
        assert issue.hint == "Доступные инструменты: get_order, refund_create."

    def test_long_catalog_is_truncated_in_hint(self):
        names = tuple(f"tool_{i:02d}" for i in range(15))
        validator = make_validator(catalog=FakeCatalog(names))
        issue = validator.validate(ToolCall("zzz", {})).issues[0]
        assert "tool_09" in issue.hint
        assert "tool_10" not in issue.hint
        assert ", …." in issue.hint

    def test_unknown_tool_does_not_touch_catalog_spec(self):
        class Strictly(FakeCatalog):
            def spec(self, name: str) -> ToolSpec:  # pragma: no cover - не должен вызываться
                raise AssertionError("spec() вызван для неизвестного инструмента")

        validator = make_validator(catalog=Strictly())
        assert validator.validate(ToolCall("nope", {})).failed_check == CHECK_EXISTS


@pytest.mark.unit
class TestSchemaLevel:
    def test_valid_arguments_pass_schema(self):
        validator = make_validator(policy=GroundingPolicy())
        check = validator.validate(ToolCall("get_order", {"order_id": "ORD-1"}))
        assert check.ok
        assert check.checked == (CHECK_EXISTS, CHECK_SCHEMA, CHECK_GROUNDING, CHECK_RULES)

    def test_missing_argument(self):
        validator = make_validator()
        check = validator.validate(ToolCall("get_order", {}))
        assert check.failed_check == CHECK_SCHEMA
        assert check.paths == ("$.order_id",)
        assert check.issues[0].kind == ISSUE_BAD_ARGUMENT
        assert check.checked == (CHECK_EXISTS, CHECK_SCHEMA)

    def test_invented_argument_gets_suggestion(self):
        validator = make_validator()
        check = validator.validate(ToolCall("get_order", {"order_id": "ORD-1", "order_ids": "x"}))
        issue = check.issues[0]
        assert issue.path == "$.order_ids"
        assert "Возможно, вы имели в виду: order_id." == issue.hint

    def test_invented_argument_without_similar_lists_allowed(self):
        validator = make_validator()
        check = validator.validate(ToolCall("refund_create", {"order_id": "ORD-1", "amount": 1, "currency": "USD"}))
        issue = check.issues[0]
        assert issue.path == "$.currency"
        assert issue.hint == "Допустимые аргументы: order_id, amount, reason."

    def test_wrong_type_has_no_hint(self):
        validator = make_validator()
        check = validator.validate(ToolCall("refund_create", {"order_id": "ORD-1", "amount": "много"}))
        assert check.issues[0].path == "$.amount"
        assert check.issues[0].hint == ""

    def test_all_schema_errors_reported_together(self):
        validator = make_validator()
        check = validator.validate(ToolCall("refund_create", {"amount": "много", "extra": 1}))
        assert set(check.paths) == {"$.order_id", "$.amount", "$.extra"}

    def test_check_schema_returns_model(self):
        validator = make_validator()
        spec = FakeCatalog().spec("refund_create")
        issues, model = validator.check_schema(ToolCall("refund_create", {"order_id": "ORD-1", "amount": "50"}), spec)
        assert issues == ()
        assert model.amount == 50.0
        issues, model = validator.check_schema(ToolCall("refund_create", {}), spec)
        assert issues and model is None


@pytest.mark.unit
class TestGroundingLevel:
    def test_id_from_user_input_is_grounded(self):
        validator = make_validator()
        validator.start("Заказ ORD-1042 не пришёл, верните 1 200 рублей")
        assert validator.validate(refund("ORD-1042", 1200)).ok

    def test_id_from_observation_is_grounded(self):
        validator = make_validator()
        validator.start("Верните деньги за последний заказ")
        validator.on_step(StepEvent(1, None, obs("Заказы клиента: ORD-2001 (1 200 руб.)")))
        assert validator.validate(refund("ORD-2001", 1200)).ok

    def test_invented_id_is_rejected_with_hint(self):
        validator = make_validator()
        validator.start("Мой телефон +7 916 123-45-67, верните 1200 рублей за заказ")
        check = validator.validate(refund("9161234567", 1200))
        assert check.failed_check == CHECK_GROUNDING
        issue = check.issues[0]
        assert issue.kind == ISSUE_UNGROUNDED
        assert issue.path == "$.order_id"
        assert "order_id=9161234567" in issue.message
        assert "find_orders" in issue.hint
        assert "Не придумывайте" in issue.hint

    def test_hint_without_lookup_tools(self):
        policy = GroundingPolicy({"get_order": (CriticalArg("order_id"),)})
        validator = make_validator(policy=policy)
        issue = validator.validate(ToolCall("get_order", {"order_id": "ORD-1"})).issues[0]
        assert issue.hint == "Не придумывайте идентификаторы: уточните значение у пользователя."

    def test_hint_does_not_leak_other_values_from_ledger(self):
        validator = make_validator()
        validator.start("Меня зовут Анна, мой заказ ORD-1042")
        validator.on_step(StepEvent(1, None, obs("Клиент: Иванов И.И., ORD-7777, card **** 4242, 99 999 руб.")))
        check = validator.validate(refund("ORD-9999", 1200))
        feedback = format_feedback(check)
        for secret in ("ORD-7777", "ORD-1042", "Иванов", "4242", "99 999"):
            assert secret not in feedback

    def test_error_observation_does_not_ground_its_own_echo(self):
        validator = make_validator()
        validator.start("Верните деньги за заказ")
        call = ToolCall("get_order", {"order_id": "ORD-9999"})
        assert not validator.validate(call).ok
        # исполнитель вернул ошибку, в тексте которой повторён выдуманный номер
        validator.on_step(StepEvent(1, None, obs("Ошибка вызова get_order [rejected]: Заказ ORD-9999 не найден", error=True)))
        assert validator.validate(call).failed_check == CHECK_GROUNDING

    def test_amount_not_in_dialog_is_rejected(self):
        validator = make_validator()
        validator.start("Заказ ORD-1042 пришёл с браком, верните 1200 рублей")
        check = validator.validate(refund("ORD-1042", 12000))
        assert check.failed_check == CHECK_GROUNDING
        assert check.paths == ("$.amount",)
        assert "уточните её у пользователя" in check.issues[0].hint

    def test_amount_from_observation_is_grounded(self):
        validator = make_validator()
        validator.start("Верните деньги за ORD-1042")
        validator.on_step(StepEvent(1, None, obs("ORD-1042: оплачено 1 349,90 ₽", tool="get_order")))
        assert validator.validate(refund("ORD-1042", 1349.90)).ok

    def test_both_arguments_reported(self):
        validator = make_validator()
        check = validator.validate(refund("ORD-5", 777))
        assert check.paths == ("$.order_id", "$.amount")

    def test_non_critical_argument_is_not_checked(self):
        validator = make_validator()
        validator.start("Заказ ORD-1042, верните 1200")
        call = ToolCall("refund_create", {"order_id": "ORD-1042", "amount": 1200, "reason": "что угодно, 555"})
        assert validator.validate(call).ok

    def test_tool_outside_policy_is_not_checked(self):
        validator = make_validator()
        assert validator.validate(ToolCall("find_orders", {"customer_id": "C-1"})).ok

    def test_list_values_checked_per_item(self):
        class BulkArgs(Strict):
            order_ids: list[str]

        MODELS["bulk_get"] = BulkArgs  # каталог теста берёт модели из MODELS
        policy = GroundingPolicy({"bulk_get": (CriticalArg("order_ids"),)})
        validator = make_validator(catalog=FakeCatalog(("bulk_get",)), policy=policy)
        validator.start("Покажи ORD-1 и ORD-3")
        check = validator.validate(ToolCall("bulk_get", {"order_ids": ["ORD-1", "ORD-2", "ORD-3"]}))
        assert check.paths == ("$.order_ids[1]",)

    def test_none_value_is_skipped(self):
        policy = GroundingPolicy({"get_order": (CriticalArg("order_id"),)})
        validator = make_validator(policy=policy)
        spec = FakeCatalog().spec("get_order")
        assert validator.check_grounding(ToolCall("get_order", {}), {"order_id": None}) == ()
        assert validator.check_grounding(ToolCall("get_order", {}), {}) == ()
        assert spec.name == "get_order"

    def test_value_is_clipped_in_message(self):
        validator = make_validator()
        long_id = "ORD-" + "9" * 200
        issue = validator.validate(ToolCall("get_order", {"order_id": long_id})).issues[0]
        assert long_id not in issue.message
        assert "…" in issue.message

    def test_default_policy_covers_main_tools(self):
        for tool in ("get_order", "update_order", "refund_create", "get_customer", "ticket_close"):
            assert DEFAULT_POLICY.for_tool(tool)
        assert DEFAULT_POLICY.for_tool("unknown") == ()
        assert {a.kind for a in DEFAULT_POLICY.for_tool("refund_create")} == {KIND_ID, KIND_AMOUNT}


@pytest.mark.unit
class TestRulesLevel:
    def make(self, **kw: Any) -> ToolCallValidator:
        validator = make_validator(rules={"refund_create": [amount_limit("amount", 5000)]}, **kw)
        validator.start("Заказ ORD-1042, верните 9000 рублей")
        return validator

    def test_rule_violation_after_grounding(self):
        check = self.make().validate(refund("ORD-1042", 9000))
        assert check.failed_check == CHECK_RULES
        issue = check.issues[0]
        assert issue.kind == ISSUE_RULE
        assert issue.path == "$.amount"
        assert check.checked == (CHECK_EXISTS, CHECK_SCHEMA, CHECK_GROUNDING, CHECK_RULES)
        assert not check.fatal

    def test_rules_not_run_when_grounding_failed(self):
        calls = []

        def spy(subject, ctx):
            calls.append(subject)
            return []

        validator = make_validator(rules={"refund_create": [spy]})
        check = validator.validate(refund("ORD-1", 5))
        assert check.failed_check == CHECK_GROUNDING
        assert calls == []

    def test_rules_not_run_when_schema_failed(self):
        calls = []
        validator = make_validator(rules={"refund_create": [lambda s, c: calls.append(s) or []]})
        validator.validate(ToolCall("refund_create", {"order_id": "ORD-1"}))
        assert calls == []

    def test_rule_receives_validated_model_and_ledger(self):
        seen = {}

        def spy(subject, ctx):
            seen["model"] = subject
            seen["tool"] = ctx.tool
            seen["ledger"] = ctx.ledger
            return []

        validator = make_validator(rules={"refund_create": [spy]})
        validator.start("ORD-1042 верните 100")
        assert validator.validate(refund("ORD-1042", 100)).ok
        assert isinstance(seen["model"], RefundArgs)
        assert seen["tool"] == "refund_create"
        assert seen["ledger"] is validator.ledger

    def test_rules_use_config(self):
        validator = make_validator(
            rules={"refund_create": [amount_limit("amount")]}, config=SemanticConfig(max_amount=500)
        )
        validator.start("ORD-1042 верните 900")
        assert validator.validate(refund("ORD-1042", 900)).failed_check == CHECK_RULES

    def test_crashing_rule_is_fatal_and_hides_details(self):
        def boom(subject, ctx):
            raise RuntimeError("password=hunter2")

        validator = make_validator(rules={"refund_create": [boom]})
        validator.start("ORD-1042 верните 100")
        check = validator.validate(refund("ORD-1042", 100))
        assert check.fatal
        assert check.issues[0].kind == ISSUE_RULE_CRASHED
        text = format_feedback(check)
        assert "hunter2" not in text and "boom" not in text
        assert text.endswith(FEEDBACK_FOOTER_FATAL)

    def test_crash_does_not_hide_other_violations(self):
        def boom(subject, ctx):
            raise RuntimeError("x")

        validator = make_validator(rules={"refund_create": [boom, amount_limit("amount", 10)]})
        validator.start("ORD-1042 верните 100")
        kinds = [i.kind for i in validator.validate(refund("ORD-1042", 100)).issues]
        assert kinds == [ISSUE_RULE_CRASHED, ISSUE_RULE]


# --------------------------------------------------------------------------
# Текст для модели, наблюдения, guard, хук
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestFeedback:
    def test_ok_check_has_empty_feedback(self):
        assert format_feedback(CallCheck("get_order")) == ""

    def test_format(self):
        check = CallCheck(
            "get_order",
            (
                CallIssue(CHECK_GROUNDING, ISSUE_UNGROUNDED, "$.order_id", "Значение не найдено.", "Спросите у пользователя."),
                CallIssue(CHECK_GROUNDING, ISSUE_UNGROUNDED, "$.amount", "Сумма не найдена."),
            ),
        )
        lines = format_feedback(check).split("\n")
        assert lines[0] == "Вызов get_order не выполнен: проверка «grounding» не пройдена."
        assert lines[1] == "- $.order_id: Значение не найдено. Спросите у пользователя."
        assert lines[2] == "- $.amount: Сумма не найдена."
        assert lines[3] == FEEDBACK_FOOTER
        assert len(lines) == 4

    def test_check_properties(self):
        issues = (CallIssue(CHECK_SCHEMA, ISSUE_BAD_ARGUMENT, "$.a", "m"),)
        check = CallCheck("t", issues, (CHECK_EXISTS, CHECK_SCHEMA))
        assert not check.ok and not check.fatal
        assert check.failed_check == CHECK_SCHEMA
        assert CallCheck("t").failed_check == ""


@pytest.mark.unit
class TestIntegrationPoints:
    def test_reject_returns_error_observation(self):
        validator = make_validator()
        result = validator.reject(ToolCall("get_order_by_phone", {"phone": "+79161234567"}))
        assert isinstance(result, Observation)
        assert result.is_error
        assert result.tool_name == "get_order_by_phone"
        assert "нет в наборе" in result.content
        assert "get_order" in result.content

    def test_reject_returns_none_for_good_call(self):
        validator = make_validator()
        validator.start("ORD-1042")
        assert validator.reject(ToolCall("get_order", {"order_id": "ORD-1042"})) is None

    def test_guard_allows_good_call(self):
        validator = make_validator()
        validator.start("ORD-1042")
        spec = FakeCatalog().spec("get_order")
        verdict = validator.guard(ToolCall("get_order", {"order_id": "ORD-1042"}), spec)
        assert isinstance(verdict, GuardVerdict)
        assert verdict.allowed

    def test_guard_denies_ungrounded_call_with_hint(self):
        validator = make_validator()
        spec = FakeCatalog().spec("get_order")
        verdict = validator.guard(ToolCall("get_order", {"order_id": "ORD-4242"}), spec)
        assert not verdict.allowed
        assert not verdict.fatal
        assert "ORD-4242" in verdict.reason
        assert "find_orders" in verdict.reason

    def test_guard_does_not_check_existence(self):
        # исполнитель проверил существование раньше; guard получает spec и не ходит в catalog.names()
        class NoNames(FakeCatalog):
            def names(self) -> tuple[str, ...]:  # pragma: no cover
                raise AssertionError("names() вызван из guard")

        validator = make_validator(catalog=NoNames())
        validator.start("ORD-1")
        spec = FakeCatalog().spec("get_order")
        assert validator.guard(ToolCall("get_order", {"order_id": "ORD-1"}), spec).allowed

    def test_guard_crashed_rule_is_fatal(self):
        def boom(subject, ctx):
            raise RuntimeError("x")

        validator = make_validator(rules={"get_order": [boom]})
        validator.start("ORD-1")
        verdict = validator.guard(ToolCall("get_order", {"order_id": "ORD-1"}), FakeCatalog().spec("get_order"))
        assert not verdict.allowed and verdict.fatal

    def test_on_step_records_success_and_skips_errors_and_empty(self):
        validator = make_validator()
        validator.on_step(StepEvent(1, None, None, error="model failed"))
        validator.on_step(StepEvent(2, ModelTurn(final_answer="x"), obs("Заказ ORD-1")))
        validator.on_step(StepEvent(3, None, obs("Ошибка ORD-2", error=True)))
        assert len(validator.ledger) == 1
        assert validator.ledger.items[0].step == 2

    def test_start_records_user_text(self):
        validator = make_validator()
        validator.start("Заказ ORD-1")
        validator.start("   ")
        assert len(validator.ledger) == 1

    def test_shared_ledger(self):
        ledger = EvidenceLedger()
        ledger.add_user_text("ORD-1")
        validator = make_validator(ledger=ledger)
        assert validator.ledger is ledger
        assert validator.validate(ToolCall("get_order", {"order_id": "ORD-1"})).ok

    def test_validators_do_not_share_state(self):
        a, b = make_validator(), make_validator()
        a.start("ORD-1")
        assert len(b.ledger) == 0
        assert a.ledger is not b.ledger
        assert b.validate(ToolCall("get_order", {"order_id": "ORD-1"})).failed_check == CHECK_GROUNDING


@pytest.mark.integration
class TestWithExecutor:
    """Требует выполненного задания урока 2.2 (ToolExecutor)."""

    def test_validator_as_executor_guard(self):
        from app.agents.tool_executor import ERROR_BLOCKED, ToolExecutor

        class Catalog(FakeCatalog):
            def validate(self, name: str, arguments: Any) -> BaseModel:
                return MODELS[name].model_validate(dict(arguments))

            def call(self, name: str, arguments: Any) -> str:
                return "Заказ ORD-1042: в пути"

        catalog = Catalog()
        validator = ToolCallValidator(catalog)
        validator.start("Где заказ ORD-1042?")

        class WordCounter:
            def count(self, text: str) -> int:
                return len(text.split())

        executor = ToolExecutor(catalog, counter=WordCounter(), guards=[validator.guard])

        good = executor.execute(ToolCall("get_order", {"order_id": "ORD-1042"}))
        assert not good.is_error

        bad = executor.execute(ToolCall("get_order", {"order_id": "ORD-9999"}))
        assert bad.is_error
        assert ERROR_BLOCKED in bad.content
        assert "find_orders" in bad.content
        assert [r.error_kind for r in executor.records][-1] == ERROR_BLOCKED
