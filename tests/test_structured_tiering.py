from __future__ import annotations

import json
import math
from typing import Any

import pytest

from app.routing.cost import ModelPrice
from app.routing.registry import LatencyParams, ModelSpec
from app.structured import tiering
from app.structured.contract import GenerationRequest, LLMResponse
from app.structured.failures import LEVEL_SCHEMA, LEVEL_SEMANTIC, LEVEL_SYNTAX
from app.structured.policy import Decision, VoteResult
from app.structured.retry import PARAM_TEMPERATURE
from app.structured.tiering import (
    REASON_EXHAUSTED,
    REASON_OK,
    SIGNAL_GENERATION,
    SIGNAL_NONE,
    SIGNAL_VALIDATION,
    SIGNAL_VOTE,
    EscalationPolicy,
    InMemorySink,
    ModelTier,
    NoEligibleTierError,
    TieredResult,
    TierAttempt,
    ValidatorTradeoff,
    break_even_recall,
    cascade_savings,
    collect_example,
    escalation_signal,
    expected_cascade_cost,
    reach_probabilities,
    select_tiers,
    tier_cost_per_accepted,
    tiered_generate,
    tiers_from_registry,
    total_cost_with_loss,
    validator_tradeoff,
    vote_agreement,
)
from app.structured.validation import FieldError

# Цены курса 5 (app/routing/models.yaml), ₽ за млн токенов: (вход, выход)
PRICES = {
    "small-local": (135.0, 270.0),
    "mid-domestic": (540.0, 1080.0),
    "strong-default": (2700.0, 5400.0),
}
IN_TOK, OUT_TOK = 3000, 400   # типичный документ: 3000 токенов на входе, 400 на выходе


def cost_fn(model: str, input_tokens: int, output_tokens: int) -> float:
    pin, pout = PRICES[model]
    return (input_tokens * pin + output_tokens * pout) / 1_000_000


C_SMALL = cost_fn("small-local", IN_TOK, OUT_TOK)      # 0.513
C_MID = cost_fn("mid-domestic", IN_TOK, OUT_TOK)       # 2.052
C_STRONG = cost_fn("strong-default", IN_TOK, OUT_TOK)  # 10.26

GOOD = json.dumps({"amount_net": 100.0, "vat_amount": 20.0, "amount_gross": 120.0})
WRONG_SUM = json.dumps({"amount_net": 100.0, "vat_amount": 20.0, "amount_gross": 210.0})
STRONG_GOOD = json.dumps({"amount_net": 100.0, "vat_amount": 20.0, "amount_gross": 120.0, "src": "strong"})


def validator(text: str) -> list[FieldError]:
    """Мини-валидатор: синтаксис + арифметика суммы (семантика)."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        return [FieldError(path="$", failure_type="invalid_json", message=str(exc), level=LEVEL_SYNTAX)]
    errors: list[FieldError] = []
    if abs(data["amount_net"] + data["vat_amount"] - data["amount_gross"]) > 0.01:
        errors.append(
            FieldError(
                path="$.amount_gross", failure_type="amount_mismatch",
                message="net + vat != gross", level=LEVEL_SEMANTIC,
            )
        )
    return errors


class FakeContract:
    name = "invoice_extraction"
    version = "1.0"
    contract_id = "invoice_extraction@1.0"

    def __init__(self) -> None:
        self.generation_params: dict[str, Any] = {PARAM_TEMPERATURE: 0.0}

    def json_schema(self) -> dict[str, Any]:
        return {"type": "object"}


class ScriptedClient:
    """Ответы по модели: {модель: [текст или Exception, ...]}; последний элемент повторяется."""

    def __init__(self, script: dict[str, list[Any]]) -> None:
        self.script = {m: list(v) for m, v in script.items()}
        self.requests: list[GenerationRequest] = []

    def complete(self, request: GenerationRequest) -> LLMResponse:
        self.requests.append(request)
        queue = self.script[request.model or ""]
        item = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(item, Exception):
            raise item
        return LLMResponse(text=item, input_tokens=IN_TOK, output_tokens=OUT_TOK, model=request.model or "")

    @property
    def models_called(self) -> list[str]:
        return [r.model or "" for r in self.requests]


TIERS = [
    ModelTier("mid-domestic", personal_data_allowed=True),
    ModelTier("strong-default", personal_data_allowed=False),
]


def make_spec(name: str, out_price: float, personal: bool) -> ModelSpec:
    return ModelSpec(
        name=name, tier="mid", capability=2, hosting="domestic_cloud", data_residency="russia",
        personal_data_allowed=personal, context_window=128_000, max_output_tokens=8192,
        chars_per_token=2.4, price=ModelPrice(out_price / 2, out_price),
        latency=LatencyParams(0.1, 0.1, 0.5, 0.1, 50.0), max_concurrent=4,
    )


class FakeRegistry:
    def __init__(self, specs: list[ModelSpec]) -> None:
        self._specs = {s.name: s for s in specs}

    def get(self, name: str) -> ModelSpec:
        return self._specs[name]


# ==========================================================================
# Упражнение 1: уровни и экономика
# ==========================================================================


@pytest.mark.unit
class TestTiers:
    def test_select_keeps_order_without_personal_data(self):
        assert [t.model for t in select_tiers(TIERS, personal_data=False)] == ["mid-domestic", "strong-default"]

    def test_personal_data_drops_foreign_tier(self):
        assert [t.model for t in select_tiers(TIERS, personal_data=True)] == ["mid-domestic"]

    def test_no_eligible_tier_raises(self):
        only_foreign = [ModelTier("strong-default", personal_data_allowed=False)]
        with pytest.raises(NoEligibleTierError):
            select_tiers(only_foreign, personal_data=True)
        with pytest.raises(NoEligibleTierError):
            select_tiers([], personal_data=False)

    def test_tiers_from_registry(self):
        reg = FakeRegistry([
            make_spec("small-local", 270, True),
            make_spec("mid-domestic", 1080, True),
            make_spec("strong-default", 5400, False),
        ])
        tiers = tiers_from_registry(reg, ["small-local", "mid-domestic", "strong-default"])
        assert [t.model for t in tiers] == ["small-local", "mid-domestic", "strong-default"]
        assert tiers[2].personal_data_allowed is False
        pd = tiers_from_registry(reg, ["small-local", "mid-domestic", "strong-default"], personal_data=True)
        assert [t.model for t in pd] == ["small-local", "mid-domestic"]

    def test_registry_order_must_go_up_in_price(self):
        reg = FakeRegistry([make_spec("mid-domestic", 1080, True), make_spec("strong-default", 5400, False)])
        with pytest.raises(ValueError):
            tiers_from_registry(reg, ["strong-default", "mid-domestic"])

    def test_registry_unknown_model(self):
        reg = FakeRegistry([make_spec("mid-domestic", 1080, True)])
        with pytest.raises(KeyError):
            tiers_from_registry(reg, ["mid-domestic", "ghost"])


@pytest.mark.unit
class TestCascadeCost:
    def test_attempt_costs_match_lesson(self):
        assert C_MID == pytest.approx(2.052)
        assert C_STRONG == pytest.approx(10.26)

    def test_reach_probabilities(self):
        assert reach_probabilities([0.91, 0.9, 1.0]) == pytest.approx([1.0, 0.09, 0.009])

    def test_reach_probability_out_of_range(self):
        with pytest.raises(ValueError):
            reach_probabilities([1.2])
        with pytest.raises(ValueError):
            reach_probabilities([-0.1, 1.0])

    def test_two_level_cost_lesson_numbers(self):
        # все платят за дешёвую попытку, 9% дополнительно за сильную
        assert expected_cascade_cost([C_MID, C_STRONG], [0.91, 1.0]) == pytest.approx(2.9754)

    def test_three_level_cost(self):
        cost = expected_cascade_cost([C_SMALL, C_MID, C_STRONG], [0.6, 0.9, 1.0])
        assert cost == pytest.approx(0.513 + 0.4 * 2.052 + 0.04 * 10.26)

    def test_single_level_is_its_own_cost(self):
        assert expected_cascade_cost([C_STRONG], [1.0]) == pytest.approx(C_STRONG)

    def test_input_validation(self):
        with pytest.raises(ValueError):
            expected_cascade_cost([1.0, 2.0], [0.5])
        with pytest.raises(ValueError):
            expected_cascade_cost([], [])
        with pytest.raises(ValueError):
            expected_cascade_cost([-1.0, 2.0], [0.5, 1.0])

    def test_savings_at_91_percent(self):
        rep = cascade_savings([C_MID, C_STRONG], [0.91, 1.0])
        assert rep.baseline_cost_rub == pytest.approx(10.26)
        assert rep.saved_share == pytest.approx(0.71)
        assert rep.reach_last == pytest.approx(0.09)
        assert rep.saved_rub == pytest.approx(10.26 - 2.9754)

    def test_minus_75_needs_95_percent_pass(self):
        assert cascade_savings([C_MID, C_STRONG], [0.95, 1.0]).saved_share == pytest.approx(0.75)

    def test_minus_75_with_cheaper_first_tier(self):
        # при 91% проходов -75% выходит, только если дешёвый уровень стоит 16% от сильного
        assert cascade_savings([0.16 * C_STRONG, C_STRONG], [0.91, 1.0]).saved_share == pytest.approx(0.75)

    def test_break_even_pass_rate_equals_price_ratio(self):
        p = C_MID / C_STRONG   # 0.2
        assert cascade_savings([C_MID, C_STRONG], [p, 1.0]).saved_share == pytest.approx(0.0, abs=1e-9)
        assert cascade_savings([C_MID, C_STRONG], [0.1, 1.0]).saved_share < 0

    def test_cost_per_accepted_delegates_to_course5(self, monkeypatch):
        seen = []

        def fake(cost: float, success: float) -> float:
            seen.append((cost, success))
            return 42.0

        monkeypatch.setattr(tiering, "cost_per_correct_answer", fake)
        assert tier_cost_per_accepted(2.052, 0.91) == 42.0
        assert seen == [(2.052, 0.91)]

    def test_cost_per_accepted_zero_pass_is_infinite(self):
        assert tier_cost_per_accepted(2.052, 0.0) == math.inf


@pytest.mark.unit
class TestValidatorTradeoff:
    def test_perfect_validator_is_the_story(self):
        t = validator_tradeoff(cheap_error_rate=0.09, recall=1.0)
        assert t.escalated_share == pytest.approx(0.09)
        assert t.silent_error_share == pytest.approx(0.0)
        assert t.accuracy == pytest.approx(1.0)
        assert t.pass_share == pytest.approx(0.91)

    def test_weak_validator_hides_errors(self):
        t = validator_tradeoff(cheap_error_rate=0.09, recall=0.8, false_alarm_rate=0.01)
        assert t.escalated_share == pytest.approx(0.0811)
        assert t.silent_error_share == pytest.approx(0.018)
        assert t.accuracy == pytest.approx(0.982)

    def test_strong_model_errors_lower_accuracy(self):
        t = validator_tradeoff(cheap_error_rate=0.09, recall=1.0, strong_accuracy=0.9)
        assert t.accuracy == pytest.approx(0.91 + 0.09 * 0.9)

    def test_useless_validator_saves_most_and_loses_most(self):
        t = validator_tradeoff(cheap_error_rate=0.09, recall=0.0)
        assert t.escalated_share == pytest.approx(0.0)
        assert t.silent_error_share == pytest.approx(0.09)

    def test_range_validation(self):
        with pytest.raises(ValueError):
            validator_tradeoff(cheap_error_rate=1.5, recall=0.5)
        with pytest.raises(ValueError):
            validator_tradeoff(cheap_error_rate=0.1, recall=-0.1)

    def test_total_cost_with_loss(self):
        t = validator_tradeoff(cheap_error_rate=0.09, recall=0.8, false_alarm_rate=0.01)
        total = total_cost_with_loss(C_MID, C_STRONG, t, loss_per_error_rub=400.0)
        assert total == pytest.approx(2.884086 + 0.018 * 400.0, rel=1e-6)

    def test_total_cost_without_loss_is_cascade_cost(self):
        t = ValidatorTradeoff(escalated_share=0.09, silent_error_share=0.0, accuracy=1.0, pass_share=0.91)
        assert total_cost_with_loss(C_MID, C_STRONG, t, loss_per_error_rub=0.0) == pytest.approx(2.9754)

    def test_break_even_recall(self):
        k = break_even_recall(
            cheap_cost_rub=C_MID, strong_cost_rub=C_STRONG,
            cheap_error_rate=0.09, loss_per_error_rub=400.0, false_alarm_rate=0.01,
        )
        assert k == pytest.approx(0.795, abs=0.001)
        # на найденном recall каскад стоит ровно как «всё на сильной»
        t = validator_tradeoff(cheap_error_rate=0.09, recall=k, false_alarm_rate=0.01)
        assert total_cost_with_loss(C_MID, C_STRONG, t, loss_per_error_rub=400.0) == pytest.approx(C_STRONG)

    def test_cheap_errors_are_cheap_no_recall_needed(self):
        k = break_even_recall(
            cheap_cost_rub=C_MID, strong_cost_rub=C_STRONG, cheap_error_rate=0.09, loss_per_error_rub=10.0,
        )
        assert k == 0.0

    def test_no_recall_helps(self):
        k = break_even_recall(
            cheap_cost_rub=C_MID, strong_cost_rub=C_STRONG, cheap_error_rate=0.9, loss_per_error_rub=400.0,
        )
        assert k is None


# ==========================================================================
# Упражнение 2: tiered-генерация
# ==========================================================================


def err(path: str, level: str) -> FieldError:
    return FieldError(path=path, failure_type="x", message="m", level=level)


@pytest.mark.unit
class TestEscalationSignal:
    def test_no_errors_no_escalation(self):
        d = escalation_signal([], EscalationPolicy())
        assert d.escalate is False and d.relevant == ()

    def test_any_error_escalates_by_default(self):
        d = escalation_signal([err("$.amount_gross", LEVEL_SEMANTIC)], EscalationPolicy())
        assert d.escalate is True
        assert len(d.relevant) == 1

    def test_ignored_path_does_not_escalate(self):
        pol = EscalationPolicy(ignore_paths=frozenset({"$.rationale"}))
        d = escalation_signal([err("$.rationale", LEVEL_SCHEMA)], pol)
        assert d.escalate is False

    def test_level_filter(self):
        pol = EscalationPolicy(levels=frozenset({LEVEL_SYNTAX}))
        assert escalation_signal([err("$.a", LEVEL_SEMANTIC)], pol).escalate is False
        assert escalation_signal([err("$", LEVEL_SYNTAX)], pol).escalate is True

    def test_min_errors_threshold_keeps_order(self):
        pol = EscalationPolicy(min_errors=2)
        one = [err("$.a", LEVEL_SCHEMA)]
        two = [err("$.a", LEVEL_SCHEMA), err("$.b", LEVEL_SEMANTIC), err("$.rationale", LEVEL_SCHEMA)]
        assert escalation_signal(one, pol).escalate is False
        d = escalation_signal(two, pol)
        assert d.escalate is True
        assert [e.path for e in d.relevant] == ["$.a", "$.b", "$.rationale"]

    def test_policy_rejects_zero_min_errors(self):
        with pytest.raises(ValueError):
            EscalationPolicy(min_errors=0)


@pytest.mark.unit
class TestVoteAgreement:
    def test_delegates_to_vote_on_fields(self, monkeypatch):
        captured: dict[str, Any] = {}

        def fake_vote(samples, critical_fields, **kw):
            captured["samples"] = list(samples)
            captured["fields"] = list(critical_fields)
            return VoteResult(decision=Decision.ACCEPT)

        monkeypatch.setattr(tiering, "vote_on_fields", fake_vote)
        assert vote_agreement([GOOD, "не json", "[1, 2]"], ["amount_gross"]) is True
        assert captured["fields"] == ["amount_gross"]
        # не JSON и не объект -> None
        assert captured["samples"][0]["amount_gross"] == 120.0
        assert captured["samples"][1] is None and captured["samples"][2] is None

    def test_reject_means_disagreement(self, monkeypatch):
        monkeypatch.setattr(
            tiering, "vote_on_fields",
            lambda samples, fields, **kw: VoteResult(decision=Decision.REJECT, reason="disagreement"),
        )
        assert vote_agreement([GOOD, WRONG_SUM], ["amount_gross"]) is False


@pytest.mark.unit
class TestTieredGenerate:
    def run(self, client, **kw):
        return tiered_generate(FakeContract(), client, "документ", kw.pop("tiers", TIERS), validator,
                               cost_fn=cost_fn, **kw)

    def test_valid_cheap_answer_stays_cheap(self):
        client = ScriptedClient({"mid-domestic": [GOOD], "strong-default": [STRONG_GOOD]})
        res = self.run(client)
        assert res.ok and res.reason == REASON_OK
        assert res.model == "mid-domestic" and res.accepted_index == 0
        assert res.escalated is False
        assert client.models_called == ["mid-domestic"]
        assert res.total_cost_rub == pytest.approx(C_MID)
        assert res.attempts[0].signal == SIGNAL_NONE

    def test_request_carries_contract_data(self):
        client = ScriptedClient({"mid-domestic": [GOOD]})
        self.run(client)
        req = client.requests[0]
        assert req.prompt == "документ"
        assert req.contract_name == "invoice_extraction" and req.contract_version == "1.0"
        assert req.attempt == 1
        assert req.response_schema == {"type": "object"}
        assert req.params[PARAM_TEMPERATURE] == 0.0

    def test_invalid_answer_escalates(self):
        client = ScriptedClient({"mid-domestic": [WRONG_SUM], "strong-default": [STRONG_GOOD]})
        res = self.run(client)
        assert res.ok and res.model == "strong-default" and res.accepted_index == 1
        assert res.text == STRONG_GOOD
        assert res.escalated is True
        first = res.attempts[0]
        assert first.signal == SIGNAL_VALIDATION
        assert [e.path for e in first.errors] == ["$.amount_gross"]
        assert client.requests[1].attempt == 2
        assert res.total_cost_rub == pytest.approx(C_MID + C_STRONG)

    def test_syntax_error_escalates(self):
        client = ScriptedClient({"mid-domestic": ["Вот результат: {"], "strong-default": [STRONG_GOOD]})
        res = self.run(client)
        assert res.model == "strong-default"
        assert res.attempts[0].errors[0].level == LEVEL_SYNTAX

    def test_generation_error_escalates_with_zero_cost(self):
        client = ScriptedClient({"mid-domestic": [TimeoutError("boom")], "strong-default": [STRONG_GOOD]})
        res = self.run(client)
        assert res.ok and res.model == "strong-default"
        assert res.attempts[0].signal == SIGNAL_GENERATION
        assert res.attempts[0].cost_rub == 0.0
        assert res.total_cost_rub == pytest.approx(C_STRONG)

    def test_exhausted_never_returns_invalid_as_ok(self):
        client = ScriptedClient({"mid-domestic": [WRONG_SUM], "strong-default": [WRONG_SUM]})
        res = self.run(client)
        assert res.ok is False and res.reason == REASON_EXHAUSTED
        assert res.text == "" and res.accepted_index == -1
        assert len(res.attempts) == 2
        assert res.total_cost_rub == pytest.approx(C_MID + C_STRONG)

    def test_personal_data_never_reaches_foreign_model(self):
        client = ScriptedClient({"mid-domestic": [WRONG_SUM], "strong-default": [STRONG_GOOD]})
        res = self.run(client, personal_data=True)
        assert res.ok is False and res.reason == REASON_EXHAUSTED
        assert client.models_called == ["mid-domestic"]

    def test_personal_data_with_no_allowed_tier(self):
        client = ScriptedClient({"strong-default": [STRONG_GOOD]})
        with pytest.raises(NoEligibleTierError):
            self.run(client, tiers=[ModelTier("strong-default", personal_data_allowed=False)], personal_data=True)
        assert client.requests == []

    def test_ignored_error_path_keeps_cheap_answer(self):
        client = ScriptedClient({"mid-domestic": [WRONG_SUM], "strong-default": [STRONG_GOOD]})
        pol = EscalationPolicy(ignore_paths=frozenset({"$.amount_gross"}))
        res = self.run(client, policy=pol)
        assert res.model == "mid-domestic" and not res.escalated

    def test_vote_disagreement_escalates_valid_answer(self):
        client = ScriptedClient({"mid-domestic": [GOOD], "strong-default": [STRONG_GOOD]})
        res = self.run(client, voter=lambda texts: False, vote_samples=3, vote_temperature=0.8)
        assert res.model == "strong-default"
        first = res.attempts[0]
        assert first.signal == SIGNAL_VOTE
        assert first.extra_samples == 2
        assert first.cost_rub == pytest.approx(3 * C_MID)
        extras = client.requests[1:3]
        assert all(r.model == "mid-domestic" and r.params[PARAM_TEMPERATURE] == 0.8 for r in extras)
        assert all(r.attempt == 1 for r in extras)
        assert client.requests[3].model == "strong-default"
        assert client.requests[0].params[PARAM_TEMPERATURE] == 0.0

    def test_vote_agreement_accepts_and_pays_for_samples(self):
        client = ScriptedClient({"mid-domestic": [GOOD], "strong-default": [STRONG_GOOD]})
        seen: list[list[str]] = []

        def voter(texts):
            seen.append(list(texts))
            return True

        res = self.run(client, voter=voter, vote_samples=3)
        assert res.model == "mid-domestic" and not res.escalated
        assert res.total_cost_rub == pytest.approx(3 * C_MID)
        assert seen == [[GOOD, GOOD, GOOD]]

    def test_voter_not_called_for_invalid_or_last_tier(self):
        calls: list[Any] = []

        def voter(texts):
            calls.append(texts)
            return False

        client = ScriptedClient({"mid-domestic": [WRONG_SUM], "strong-default": [STRONG_GOOD]})
        res = self.run(client, voter=voter)
        assert res.model == "strong-default"
        assert calls == []   # дешёвый ответ невалиден; на последнем уровне голосования нет
        assert res.attempts[1].extra_samples == 0

    def test_sample_generation_error_counts_as_disagreement(self):
        client = ScriptedClient({"mid-domestic": [GOOD, TimeoutError("x")], "strong-default": [STRONG_GOOD]})
        res = self.run(client, voter=lambda texts: True, vote_samples=2)
        assert res.attempts[0].signal == SIGNAL_VOTE
        assert res.model == "strong-default"


@pytest.mark.unit
class TestDistillationSink:
    def run(self, client, sink, **kw):
        return tiered_generate(FakeContract(), client, "документ №1", TIERS, validator,
                               cost_fn=cost_fn, sink=sink, **kw)

    def test_escalated_strong_answer_is_collected(self):
        sink = InMemorySink()
        client = ScriptedClient({"mid-domestic": [WRONG_SUM], "strong-default": [STRONG_GOOD]})
        self.run(client, sink)
        assert len(sink.examples) == 1
        ex = sink.examples[0]
        assert ex.completion == STRONG_GOOD and ex.prompt == "документ №1"
        assert ex.teacher_model == "strong-default" and ex.student_model == "mid-domestic"
        assert ex.contract_id == "invoice_extraction@1.0"
        assert ex.student_signal == SIGNAL_VALIDATION
        assert ex.student_error_paths == ("$.amount_gross",)

    def test_cheap_accepted_is_not_collected(self):
        sink = InMemorySink()
        self.run(ScriptedClient({"mid-domestic": [GOOD]}), sink)
        assert sink.examples == []

    def test_failed_cascade_is_not_collected(self):
        sink = InMemorySink()
        self.run(ScriptedClient({"mid-domestic": [WRONG_SUM], "strong-default": [WRONG_SUM]}), sink)
        assert sink.examples == []

    def test_pii_detector_blocks_collection(self):
        sink = InMemorySink()
        client = ScriptedClient({"mid-domestic": [WRONG_SUM], "strong-default": [STRONG_GOOD]})
        self.run(client, sink, pii_detector=lambda text: "документ" in text)
        assert sink.examples == []

    def test_collect_example_directly(self):
        sink = InMemorySink()
        attempts = (
            TierAttempt(0, "mid-domestic", 10, 5, 1.0,
                        errors=(err("$.a", LEVEL_SCHEMA), err("$.a", LEVEL_SEMANTIC), err("$.b", LEVEL_SCHEMA)),
                        signal=SIGNAL_VALIDATION),
            TierAttempt(1, "strong-default", 10, 5, 5.0),
        )
        ok = TieredResult(True, REASON_OK, text="T", model="strong-default", accepted_index=1, attempts=attempts)
        assert collect_example("c@1", "p", ok, sink=sink) is True
        assert sink.examples[0].student_error_paths == ("$.a", "$.b")   # без повторов, по порядку
        # персональные данные — нет
        assert collect_example("c@1", "other", ok, sink=sink, personal_data=True) is False
        # принято на первом уровне — нет
        first = TieredResult(True, REASON_OK, text="T", model="mid-domestic", accepted_index=0, attempts=attempts[:1])
        assert collect_example("c@1", "p2", first, sink=sink) is False
        # не принято — нет
        bad = TieredResult(False, REASON_EXHAUSTED, attempts=attempts)
        assert collect_example("c@1", "p3", bad, sink=sink) is False
        assert len(sink.examples) == 1

    def test_in_memory_sink_skips_duplicate_prompts(self):
        sink = InMemorySink()
        client = ScriptedClient({"mid-domestic": [WRONG_SUM], "strong-default": [STRONG_GOOD]})
        self.run(client, sink)
        client2 = ScriptedClient({"mid-domestic": [WRONG_SUM], "strong-default": [STRONG_GOOD]})
        self.run(client2, sink)
        assert len(sink.examples) == 1


@pytest.mark.integration
class TestRealRegistry:
    """Нужны выполненные задания курса 5 (registry.py, cost.py) и дописанный models.yaml."""

    def test_tiers_from_real_models_yaml(self):
        from app.routing.registry import load_registry

        try:
            registry = load_registry()
            names = ["mid-domestic", "strong-default"]
            tiers = tiers_from_registry(registry, names)
        except (NotImplementedError, TypeError, KeyError, AttributeError):
            pytest.skip("Сначала выполните задания курса 5: registry.py и models.yaml")
        if tiers is None:
            pytest.skip("Сначала выполните задание этого урока: tiers_from_registry")
        assert [t.model for t in tiers] == names
        assert tiers[0].personal_data_allowed is True
        assert tiers[1].personal_data_allowed is False
        pd_tiers = tiers_from_registry(registry, names, personal_data=True)
        assert [t.model for t in pd_tiers] == ["mid-domestic"]
