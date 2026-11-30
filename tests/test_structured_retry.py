from __future__ import annotations

import json
from typing import Any

import pytest

from app.structured.contract import (
    STAGE_GENERATION,
    STAGE_PARSE,
    STAGE_VALIDATE,
    ContractError,
    ContractFailure,
    ContractValidationError,
    FailureAction,
    FailureDecision,
    GenerationRequest,
    LLMResponse,
    ParseError,
)
from app.structured.providers import PARAM_MODE, StructuredMode
from app.structured.retry import (
    DEFAULT_HINTS,
    OUTCOME_FAILED,
    OUTCOME_OK,
    PARAM_TEMPERATURE,
    PURPOSE_GENERATION,
    STOP_BUDGET,
    STOP_GENERATION_ERROR,
    STOP_MAX_ATTEMPTS,
    STOP_NO_VARIATION,
    STOP_REPEATED_OUTPUT,
    STOP_SUCCESS,
    VARY_HINT,
    VARY_MODE,
    VARY_MODEL,
    VARY_TEMPERATURE,
    AttemptLog,
    AttemptRecord,
    OutputRetryPolicy,
    ProviderRetryClient,
    apply_plan,
    budget_allows,
    build_plan,
    call_with_output_retry,
    check_response,
    error_signature,
    expected_cost,
    success_rate,
)


# --------------------------------------------------------------------------
# Фикстуры: контракт-заглушка, сценарный клиент, цены. Реальный LLM не вызывается,
# реальный OutputContract (урок 1.4) тоже не нужен: цикл работает с протоколом ContractLike.
# --------------------------------------------------------------------------

GOOD = json.dumps({"number": "СЧ-17", "amount": 1200.5})
BAD_A = '{"number": "СЧ-17", "amount": "1 200,50 ₽"}'
BAD_B = '{"number": "СЧ-17"}'
BAD_C = "Вот результат: СЧ-17, 1200.5"

PRICES_PER_1K = {"small-local": (0.1, 0.2), "strong-default": (2.0, 4.0)}


def cost_fn(model: str, input_tokens: int, output_tokens: int) -> float:
    pin, pout = PRICES_PER_1K[model]
    return round((input_tokens * pin + output_tokens * pout) / 1000, 6)


class FakeContract:
    name = "invoice_extraction"
    version = "1.0"
    contract_id = "invoice_extraction@1.0"

    def __init__(
        self,
        params: dict[str, Any] | None = None,
        decision: FailureDecision | None = None,
    ) -> None:
        self.generation_params = dict(params if params is not None else {PARAM_TEMPERATURE: 0.0})
        self._decision = decision or FailureDecision(FailureAction.RETURN)

    def json_schema(self) -> dict[str, Any]:
        return {"type": "object", "required": ["number", "amount"]}

    def parse(self, raw_text: str) -> Any:
        try:
            return json.loads(raw_text.strip())
        except json.JSONDecodeError as exc:
            raise ParseError(str(exc)) from exc

    def validate(self, data: Any) -> Any:
        errors = []
        if not isinstance(data, dict) or "number" not in data:
            errors.append("number: field required")
        if not isinstance(data, dict) or not isinstance(data.get("amount"), (int, float)):
            errors.append("amount: not a number")
        if errors:
            raise ContractValidationError("validation failed", errors)
        return data

    def on_failure(self, failure: ContractFailure) -> FailureDecision:
        return self._decision


class ScriptedClient:
    """Отдаёт ответы по списку; Exception в списке — бросается. Запоминает запросы."""

    def __init__(self, script: list[Any], default_model: str = "strong-default") -> None:
        self.script = list(script)
        self.requests: list[GenerationRequest] = []
        self.default_model = default_model

    def complete(self, request: GenerationRequest) -> LLMResponse:
        self.requests.append(request)
        item = self.script.pop(0) if self.script else self.script_last
        if isinstance(item, Exception):
            raise item
        self.script_last = item
        return LLMResponse(
            text=item, input_tokens=100, output_tokens=50, model=request.model or self.default_model
        )

    script_last: Any = BAD_A


def run(client, contract=None, policy=None, model="strong-default"):
    return call_with_output_retry(
        contract or FakeContract(), client, "Извлеки реквизиты", cost_fn=cost_fn, policy=policy, model=model
    )


# --------------------------------------------------------------------------
# Политика
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestPolicy:
    def test_defaults(self):
        p = OutputRetryPolicy()
        assert p.max_attempts == 3
        assert p.hints == DEFAULT_HINTS

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"max_attempts": 0},
            {"temperatures": (0.3, 2.5)},
            {"temperatures": (-0.1,)},
            {"max_cost_rub": 0},
            {"max_cost_rub": -1.0},
            {"hints": ("",)},
            {"models": ("",)},
        ],
    )
    def test_invalid(self, kwargs):
        with pytest.raises(ValueError):
            OutputRetryPolicy(**kwargs)


# --------------------------------------------------------------------------
# План попытки
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestBuildPlan:
    def test_first_attempt_is_baseline(self):
        plan = build_plan(
            OutputRetryPolicy(), 1, base_model="small-local", base_temperature=0.0, base_mode="json_mode"
        )
        assert (plan.attempt, plan.model, plan.temperature, plan.mode, plan.hint) == (
            1, "small-local", 0.0, "json_mode", "",
        )
        assert plan.varied == ()

    def test_second_attempt_changes_temperature_and_hint(self):
        plan = build_plan(OutputRetryPolicy(), 2, base_model="m", base_temperature=0.0)
        assert plan.temperature == 0.3
        assert plan.hint == DEFAULT_HINTS[0]
        assert plan.varied == (VARY_TEMPERATURE, VARY_HINT)

    def test_third_attempt_moves_up_the_ladder(self):
        plan = build_plan(OutputRetryPolicy(), 3, base_temperature=0.0)
        assert plan.temperature == 0.7
        assert plan.hint == DEFAULT_HINTS[1]
        assert plan.varied == (VARY_TEMPERATURE, VARY_HINT)

    def test_last_step_repeats_and_is_not_a_variation(self):
        plan = build_plan(OutputRetryPolicy(), 4, base_temperature=0.0)
        assert plan.temperature == 0.7
        assert plan.hint == DEFAULT_HINTS[1]
        assert plan.varied == ()

    def test_model_and_mode_ladders(self):
        policy = OutputRetryPolicy(
            temperatures=(), hints=(), modes=(StructuredMode.JSON_MODE,), models=("strong-default",)
        )
        plan = build_plan(policy, 2, base_model="small-local", base_temperature=0.0, base_mode="prompt_prefill")
        assert plan.model == "strong-default"
        assert plan.mode == "json_mode"
        assert plan.varied == (VARY_MODEL, VARY_MODE)

    def test_empty_ladders_mean_no_variation(self):
        policy = OutputRetryPolicy(temperatures=(), hints=())
        plan = build_plan(policy, 2, base_model="m", base_temperature=0.0)
        assert plan.varied == ()
        assert plan.temperature == 0.0

    def test_same_value_is_not_variation(self):
        policy = OutputRetryPolicy(temperatures=(0.3,), hints=())
        plan = build_plan(policy, 2, base_temperature=0.3)
        assert plan.varied == ()

    def test_attempt_must_be_positive(self):
        with pytest.raises(ValueError):
            build_plan(OutputRetryPolicy(), 0)


@pytest.mark.unit
class TestApplyPlan:
    def test_baseline_request_has_original_prompt_and_params(self):
        contract = FakeContract({PARAM_TEMPERATURE: 0.0, "max_tokens": 400})
        plan = build_plan(OutputRetryPolicy(), 1, base_model="m", base_temperature=0.0)
        req = apply_plan(contract, "Извлеки реквизиты", plan)
        assert req.prompt == "Извлеки реквизиты"
        assert req.attempt == 1
        assert req.model == "m"
        assert req.contract_name == "invoice_extraction"
        assert req.contract_version == "1.0"
        assert req.response_schema == contract.json_schema()
        assert req.params[PARAM_TEMPERATURE] == 0.0
        assert req.params["max_tokens"] == 400

    def test_retry_request_carries_hint_temperature_mode(self):
        contract = FakeContract({"max_tokens": 400})
        policy = OutputRetryPolicy(modes=(StructuredMode.TOOL_USE,))
        plan = build_plan(policy, 2, base_temperature=0.0)
        req = apply_plan(contract, "Извлеки реквизиты", plan)
        assert req.prompt == "Извлеки реквизиты\n\n" + DEFAULT_HINTS[0]
        assert req.attempt == 2
        assert req.params[PARAM_TEMPERATURE] == 0.3
        assert req.params[PARAM_MODE] == "tool_use"
        assert req.params["max_tokens"] == 400

    def test_hint_does_not_accumulate(self):
        plan = build_plan(OutputRetryPolicy(), 3, base_temperature=0.0)
        req = apply_plan(FakeContract(), "P", plan)
        assert DEFAULT_HINTS[0] not in req.prompt
        assert req.prompt.endswith(DEFAULT_HINTS[1])

    def test_contract_params_not_mutated(self):
        contract = FakeContract({PARAM_TEMPERATURE: 0.0})
        plan = build_plan(OutputRetryPolicy(), 2, base_temperature=0.0)
        apply_plan(contract, "P", plan)
        assert contract.generation_params == {PARAM_TEMPERATURE: 0.0}


# --------------------------------------------------------------------------
# Отпечаток ошибки, бюджет, математика
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestSignature:
    def test_stable_and_order_independent(self):
        a = ContractFailure(STAGE_VALIDATE, "x", errors=("amount: not a number", "number: field required"))
        b = ContractFailure(STAGE_VALIDATE, "другое сообщение", errors=("number: field required", "amount: not a number"))
        assert error_signature(a) == error_signature(b)
        assert len(error_signature(a)) == 12

    def test_different_errors_different_signature(self):
        a = ContractFailure(STAGE_VALIDATE, "x", errors=("amount: not a number",))
        b = ContractFailure(STAGE_VALIDATE, "x", errors=("number: field required",))
        assert error_signature(a) != error_signature(b)

    def test_stage_matters(self):
        a = ContractFailure(STAGE_PARSE, "boom")
        b = ContractFailure(STAGE_VALIDATE, "boom")
        assert error_signature(a) != error_signature(b)

    def test_without_errors_uses_message(self):
        a = ContractFailure(STAGE_PARSE, "Expecting value")
        b = ContractFailure(STAGE_PARSE, "Unterminated string")
        assert error_signature(a) != error_signature(b)

    def test_duplicates_ignored(self):
        a = ContractFailure(STAGE_VALIDATE, "x", errors=("e1", "e1"))
        b = ContractFailure(STAGE_VALIDATE, "x", errors=("e1",))
        assert error_signature(a) == error_signature(b)


@pytest.mark.unit
class TestBudgetAndMath:
    def test_no_limit(self):
        assert budget_allows(100.0, 50.0, None) is True

    def test_fits_and_not_fits(self):
        assert budget_allows(0.4, 0.4, 0.8) is True       # ровно в предел
        assert budget_allows(0.4, 0.4, 0.79) is False

    def test_success_rate_independent_retries(self):
        assert success_rate(0.9, 0.5, 3) == pytest.approx(0.9 + 0.1 * (1 - 0.25))

    def test_success_rate_useless_retry_equals_first(self):
        # история из урока: тот же запрос при temperature 0 — повтор ничего не даёт
        assert success_rate(0.9, 0.0, 5) == pytest.approx(0.9)

    def test_single_attempt(self):
        assert success_rate(0.9, 0.8, 1) == pytest.approx(0.9)
        assert expected_cost(0.9, 0.8, 1.0, 1.0, 1) == pytest.approx(1.0)

    def test_expected_cost_useless_retry_is_pure_waste(self):
        # 10% проблемных запросов × 4 лишних попытки = +40% к стоимости при том же проценте успеха
        assert expected_cost(0.9, 0.0, 1.0, 1.0, 5) == pytest.approx(1.0 + 0.1 * 4)

    def test_expected_cost_effective_retry(self):
        assert expected_cost(0.9, 0.5, 1.0, 1.2, 3) == pytest.approx(1.0 + 0.1 * 1.2 * (1 + 0.5))

    @pytest.mark.parametrize("args", [(1.2, 0.5, 3), (0.5, -0.1, 3), (0.5, 0.5, 0)])
    def test_success_rate_validation(self, args):
        with pytest.raises(ValueError):
            success_rate(*args)

    def test_expected_cost_negative_cost(self):
        with pytest.raises(ValueError):
            expected_cost(0.5, 0.5, -1.0, 1.0, 3)


# --------------------------------------------------------------------------
# Журнал
# --------------------------------------------------------------------------


def _rec(attempt, model, outcome, cost, tin=100, tout=50, sig=""):
    return AttemptRecord(
        attempt=attempt, purpose=PURPOSE_GENERATION, model=model, temperature=0.0, mode=None, varied=(),
        outcome=outcome, error_signature=sig, input_tokens=tin, output_tokens=tout, cost_rub=cost,
    )


@pytest.mark.unit
class TestAttemptLog:
    def make(self) -> AttemptLog:
        log = AttemptLog()
        log.add(_rec(1, "small-local", OUTCOME_FAILED, 0.02, sig="aaa"))
        log.add(_rec(2, "strong-default", OUTCOME_FAILED, 0.4, sig="aaa"))
        log.add(_rec(3, "strong-default", OUTCOME_OK, 0.4))
        return log

    def test_totals(self):
        log = self.make()
        assert len(log) == 3
        assert log.total_cost_rub == pytest.approx(0.82)
        assert log.wasted_cost_rub == pytest.approx(0.42)
        assert log.input_tokens == 300
        assert log.output_tokens == 150

    def test_empty_log(self):
        log = AttemptLog()
        assert log.total_cost_rub == 0
        assert log.wasted_cost_rub == 0
        assert log.usage_by_model() == {}
        assert log.last is None

    def test_usage_by_model(self):
        usage = self.make().usage_by_model()
        assert usage["small-local"]["calls"] == 1
        assert usage["strong-default"]["calls"] == 2
        assert usage["strong-default"]["input_tokens"] == 200
        assert usage["strong-default"]["output_tokens"] == 100
        assert usage["strong-default"]["cost_rub"] == pytest.approx(0.8)

    def test_signatures_only_failed(self):
        assert self.make().signatures() == ["aaa", "aaa"]

    def test_rows_are_plain_dicts(self):
        rows = self.make().to_rows()
        assert rows[0]["purpose"] == "generation"
        assert rows[0]["varied"] == []
        json.dumps(rows)  # сериализуется без ошибок


# --------------------------------------------------------------------------
# Check response (готовая часть) и цикл
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestCheckResponse:
    def test_ok(self):
        value, failure = check_response(FakeContract(), GOOD)
        assert failure is None and value["number"] == "СЧ-17"

    def test_parse_failure(self):
        value, failure = check_response(FakeContract(), BAD_C)
        assert value is None and failure.stage == STAGE_PARSE

    def test_validate_failure(self):
        value, failure = check_response(FakeContract(), BAD_A)
        assert failure.stage == STAGE_VALIDATE
        assert failure.errors == ("amount: not a number",)


@pytest.mark.unit
class TestLoop:
    def test_success_on_first_attempt(self):
        client = ScriptedClient([GOOD])
        out = run(client)
        assert out.stop_reason == STOP_SUCCESS
        assert out.result.ok and out.result.attempts == 1
        assert len(client.requests) == 1
        assert out.log.total_cost_rub == pytest.approx(0.4)
        assert out.log.wasted_cost_rub == 0

    def test_second_attempt_differs_and_succeeds(self):
        client = ScriptedClient([BAD_A, GOOD])
        out = run(client)
        assert out.stop_reason == STOP_SUCCESS
        assert out.result.attempts == 2
        r1, r2 = client.requests
        assert r1.prompt == "Извлеки реквизиты" and r1.params[PARAM_TEMPERATURE] == 0.0 and r1.attempt == 1
        assert r2.prompt.endswith(DEFAULT_HINTS[0]) and r2.params[PARAM_TEMPERATURE] == 0.3 and r2.attempt == 2
        first, second = out.log.records
        assert first.outcome == OUTCOME_FAILED and first.stage == STAGE_VALIDATE and first.varied == ()
        assert second.outcome == OUTCOME_OK and second.varied == (VARY_TEMPERATURE, VARY_HINT)
        assert first.error_signature and second.error_signature == ""
        assert out.log.wasted_cost_rub == pytest.approx(0.4)
        assert out.result.input_tokens == 200 and out.result.output_tokens == 100

    def test_max_attempts_exhausted_returns_failure(self):
        client = ScriptedClient([BAD_A, BAD_B, BAD_C])
        out = run(client)
        assert out.stop_reason == STOP_MAX_ATTEMPTS
        assert len(client.requests) == 3
        assert out.result.ok is False
        assert out.result.attempts == 3
        assert out.result.failure.stage == STAGE_PARSE
        assert out.log.wasted_cost_rub == pytest.approx(1.2)

    def test_identical_requests_at_temperature_zero_are_not_sent(self):
        # история урока: повтор того же запроса при temperature 0 — просто деньги на ветер
        client = ScriptedClient([BAD_A])
        out = run(client, policy=OutputRetryPolicy(temperatures=(), hints=()))
        assert out.stop_reason == STOP_NO_VARIATION
        assert len(client.requests) == 1
        assert out.result.ok is False

    def test_nonzero_temperature_may_repeat_unchanged(self):
        client = ScriptedClient([BAD_A, BAD_B, GOOD])
        contract = FakeContract({PARAM_TEMPERATURE: 0.7})
        out = run(client, contract, OutputRetryPolicy(temperatures=(), hints=()))
        assert out.stop_reason == STOP_SUCCESS
        assert len(client.requests) == 3

    def test_repeated_output_stops(self):
        client = ScriptedClient([BAD_A, BAD_A, GOOD])
        out = run(client)
        assert out.stop_reason == STOP_REPEATED_OUTPUT
        assert len(client.requests) == 2
        assert out.log.records[1].duplicate_of_previous is True
        assert out.log.records[0].duplicate_of_previous is False
        assert out.log.signatures()[0] == out.log.signatures()[1]

    def test_repeated_output_allowed_when_disabled(self):
        client = ScriptedClient([BAD_A, BAD_A, GOOD])
        out = run(client, policy=OutputRetryPolicy(stop_on_repeat=False))
        assert out.stop_reason == STOP_SUCCESS
        assert len(client.requests) == 3

    def test_budget_stops_before_unaffordable_attempt(self):
        client = ScriptedClient([BAD_A, BAD_B, GOOD])
        out = run(client, policy=OutputRetryPolicy(max_cost_rub=0.7))
        assert out.stop_reason == STOP_BUDGET
        assert len(client.requests) == 1

    def test_budget_allows_exactly_what_fits(self):
        client = ScriptedClient([BAD_A, BAD_B, GOOD])
        out = run(client, policy=OutputRetryPolicy(max_cost_rub=0.85))
        assert out.stop_reason == STOP_BUDGET
        assert len(client.requests) == 2
        assert out.log.total_cost_rub <= 0.85

    def test_generation_error_is_not_retried_by_output_policy(self):
        client = ScriptedClient([RuntimeError("HTTP 503")])
        out = run(client)
        assert out.stop_reason == STOP_GENERATION_ERROR
        assert len(client.requests) == 1
        assert out.result.failure.stage == STAGE_GENERATION
        assert out.log.records[0].cost_rub == 0

    def test_model_escalation_and_cost_by_model(self):
        client = ScriptedClient([BAD_A, GOOD])
        policy = OutputRetryPolicy(models=("strong-default",))
        out = run(client, policy=policy, model="small-local")
        assert [r.model for r in client.requests] == ["small-local", "strong-default"]
        assert out.log.records[1].varied[0] == VARY_MODEL
        usage = out.log.usage_by_model()
        assert usage["small-local"]["cost_rub"] == pytest.approx(0.02)
        assert usage["strong-default"]["cost_rub"] == pytest.approx(0.4)
        assert out.result.model == "strong-default"

    def test_mode_switch_reaches_request(self):
        client = ScriptedClient([BAD_A, GOOD])
        policy = OutputRetryPolicy(modes=(StructuredMode.JSON_MODE,))
        out = run(client, policy=policy)
        assert PARAM_MODE not in client.requests[0].params
        assert client.requests[1].params[PARAM_MODE] == "json_mode"
        assert VARY_MODE in out.log.records[1].varied

    def test_raise_policy_after_exhaustion(self):
        contract = FakeContract(decision=FailureDecision(FailureAction.RAISE))
        with pytest.raises(ContractError):
            run(ScriptedClient([BAD_A, BAD_B, BAD_C]), contract)

    def test_fallback_policy_after_exhaustion(self):
        contract = FakeContract(decision=FailureDecision(FailureAction.FALLBACK, fallback_value={"manual": True}))
        out = run(ScriptedClient([BAD_A, BAD_B, BAD_C]), contract)
        assert out.result.ok is True and out.result.fallback_used is True
        assert out.result.value == {"manual": True}
        assert out.result.failure is not None

    def test_log_rows_expose_fields_for_downstream_lessons(self):
        out = run(ScriptedClient([BAD_A, GOOD]))
        row = out.log.to_rows()[0]
        for key in ("attempt", "purpose", "model", "outcome", "stage", "error_signature",
                    "input_tokens", "output_tokens", "cost_rub", "provider_calls", "varied"):
            assert key in row
        assert row["purpose"] == PURPOSE_GENERATION


# --------------------------------------------------------------------------
# Два слоя повторов: провайдер внутри попытки, вывод между попытками
# --------------------------------------------------------------------------


def simple_runner(max_calls: int):
    def _run(call):
        last: Exception | None = None
        for _ in range(max_calls):
            try:
                return call()
            except ConnectionError as exc:
                last = exc
        assert last is not None
        raise last

    return _run


@pytest.mark.unit
class TestProviderRetryClient:
    def test_last_calls_counts_provider_calls(self):
        inner = ScriptedClient([ConnectionError("429"), ConnectionError("429"), GOOD])
        client = ProviderRetryClient(inner, simple_runner(3))
        resp = client.complete(GenerationRequest("p", "c", "1"))
        assert resp.text == GOOD
        assert client.last_calls == 3

    def test_last_calls_on_failure(self):
        inner = ScriptedClient([ConnectionError("x")] * 3)
        client = ProviderRetryClient(inner, simple_runner(3))
        with pytest.raises(ConnectionError):
            client.complete(GenerationRequest("p", "c", "1"))
        assert client.last_calls == 3


@pytest.mark.unit
class TestLayersCombined:
    def test_provider_retries_live_inside_one_output_attempt(self):
        inner = ScriptedClient([ConnectionError("429"), ConnectionError("429"), BAD_A, GOOD])
        client = ProviderRetryClient(inner, simple_runner(3))
        out = run(client)
        assert out.stop_reason == STOP_SUCCESS
        assert out.result.attempts == 2                       # попыток по ВЫВОДУ две
        assert [r.provider_calls for r in out.log.records] == [3, 1]
        assert len(inner.requests) == 4                       # а обращений к провайдеру четыре
        # платим только за ответы: упавшие вызовы токенов не дали
        assert out.log.input_tokens == 200

    def test_exhausted_provider_retries_do_not_start_output_retry(self):
        inner = ScriptedClient([ConnectionError("503")] * 9)
        client = ProviderRetryClient(inner, simple_runner(3))
        out = run(client)
        assert out.stop_reason == STOP_GENERATION_ERROR
        assert len(inner.requests) == 3                       # не 3 × 3 = 9
        assert len(out.log) == 1
        assert out.log.records[0].provider_calls == 3


@pytest.mark.integration
class TestWithRealContract:
    """Требует выполненных заданий урока 1.4 (OutputContract) и курса 5 (RetryingCaller, CostCalculator)."""

    def test_with_real_output_contract(self):
        pytest.skip("Запускайте вручную после выполнения задания урока 1.4")
