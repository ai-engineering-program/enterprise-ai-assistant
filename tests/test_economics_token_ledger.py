import pytest

from app.economics.token_ledger import (
    REASON_CACHE_MISS,
    REASON_FAILED,
    REASON_SCHEMA_RESEND,
    REASON_USEFUL,
    STAGE_CACHE_HIT,
    STAGE_CACHE_MISS,
    STAGE_ESCALATION,
    STAGE_GENERATION,
    STAGE_LOCAL_REPAIR,
    STAGE_REPAIR,
    STAGE_RETRY,
    TokenEntry,
    TokenLedger,
    classify_entry,
    make_contract_id,
    stage_for_row,
)
from app.structured.repair import RepairIteration, RepairMode
from app.structured.retry import (
    OUTCOME_FAILED,
    OUTCOME_OK,
    PURPOSE_GENERATION,
    AttemptLog,
    AttemptRecord,
)
from app.structured.validation import FieldError

CID = make_contract_id("document_extraction", "3")

# Цены в рублях за миллион токенов (как в app/routing/models.yaml): mid-domestic и strong-default
PRICES = {"mid-domestic": (540.0, 1080.0), "strong-default": (2700.0, 5400.0)}


def cost_fn(model: str, input_tokens: int, output_tokens: int) -> float:
    p_in, p_out = PRICES[model]
    return (input_tokens * p_in + output_tokens * p_out) / 1_000_000


class FakeBudget:
    """Fake BudgetLedger: запоминает вызовы record."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, float]] = []

    def record(self, tenant: str, user: str, cost_rub: float) -> None:
        self.calls.append((tenant, user, cost_rub))


def entry(stage=STAGE_GENERATION, *, inp=3600, out=500, outcome=OUTCOME_OK, model="mid-domestic", **kw) -> TokenEntry:
    return TokenEntry(
        contract_id=CID, stage=stage, model=model, input_tokens=inp, output_tokens=out,
        cost_rub=kw.pop("cost_rub", cost_fn(model, inp, out)), outcome=outcome, **kw,
    )


def record(attempt, purpose=PURPOSE_GENERATION, model="mid-domestic", outcome=OUTCOME_OK, inp=3600, out=500):
    return AttemptRecord(
        attempt=attempt, purpose=purpose, model=model, temperature=0.0, mode=None, varied=(),
        outcome=outcome, input_tokens=inp, output_tokens=out, cost_rub=cost_fn(model, inp, out),
    )


@pytest.mark.unit
class TestStageForRow:
    def test_first_generation(self):
        assert stage_for_row({"purpose": "generation", "attempt": 1, "model": "m"}, "m") == STAGE_GENERATION

    def test_repeat_same_model_is_retry(self):
        assert stage_for_row({"purpose": "generation", "attempt": 2, "model": "m"}, "m") == STAGE_RETRY

    def test_other_model_is_escalation(self):
        assert stage_for_row({"purpose": "generation", "attempt": 3, "model": "big"}, "m") == STAGE_ESCALATION

    def test_repair_purpose(self):
        assert stage_for_row({"purpose": "repair", "attempt": 2, "model": "m"}, "m") == STAGE_REPAIR


@pytest.mark.unit
class TestClassifyEntry:
    def test_successful_generation_is_useful(self):
        loss = classify_entry(entry(schema_tokens=2200))
        assert loss.lost_tokens == 0 and loss.lost_rub == 0 and loss.reason == REASON_USEFUL

    def test_failed_attempt_is_lost_entirely(self):
        e = entry(outcome=OUTCOME_FAILED)
        loss = classify_entry(e)
        assert loss.lost_tokens == 4100
        assert loss.lost_rub == pytest.approx(e.cost_rub)
        assert loss.reason == REASON_FAILED

    def test_repair_and_escalation_are_lost_entirely(self):
        for stage in (STAGE_REPAIR, STAGE_ESCALATION):
            loss = classify_entry(entry(stage, inp=2000, out=200))
            assert loss.lost_tokens == 2200
            assert loss.reason == stage

    def test_successful_retry_loses_only_schema(self):
        loss = classify_entry(entry(STAGE_RETRY, schema_tokens=2200), cost_fn)
        assert loss.lost_input_tokens == 2200 and loss.lost_output_tokens == 0
        assert loss.lost_rub == pytest.approx(cost_fn("mid-domestic", 2200, 0))
        assert loss.reason == REASON_SCHEMA_RESEND

    def test_retry_without_cost_fn_is_proportional(self):
        e = entry(STAGE_RETRY, inp=900, out=100, schema_tokens=900, cost_rub=10.0)
        assert classify_entry(e).lost_rub == pytest.approx(9.0)

    def test_failed_beats_other_rules(self):
        loss = classify_entry(entry(STAGE_RETRY, outcome=OUTCOME_FAILED, schema_tokens=2200))
        assert loss.reason == REASON_FAILED and loss.lost_tokens == 4100

    def test_cache_miss_overpay_counts_rubles_not_tokens(self):
        e = entry(STAGE_CACHE_MISS, cost_rub=10.0, missed_cache_rub=4.0)
        loss = classify_entry(e)
        assert loss.lost_tokens == 0
        assert loss.lost_rub == pytest.approx(4.0)
        assert loss.reason == REASON_CACHE_MISS

    def test_overpay_is_capped_by_cost(self):
        loss = classify_entry(entry(STAGE_CACHE_MISS, cost_rub=1.0, missed_cache_rub=5.0))
        assert loss.lost_rub == pytest.approx(1.0)


@pytest.mark.unit
class TestLedgerAdd:
    def test_rejects_unknown_stage(self):
        with pytest.raises(ValueError):
            TokenLedger().add(entry("magic"))

    def test_rejects_schema_larger_than_input(self):
        with pytest.raises(ValueError):
            TokenLedger().add(entry(inp=100, schema_tokens=200))

    def test_rejects_cached_larger_than_input(self):
        with pytest.raises(ValueError):
            TokenLedger().add(entry(inp=100, cached_input_tokens=200))

    def test_rejects_negative_tokens(self):
        with pytest.raises(ValueError):
            TokenLedger().add(entry(inp=-1))

    def test_entries_is_a_copy(self):
        ledger = TokenLedger()
        ledger.add(entry())
        assert len(ledger) == 1
        assert isinstance(ledger.entries, tuple)


@pytest.mark.unit
class TestAdapters:
    def test_attempt_rows_from_attempt_log(self):
        log = AttemptLog()
        log.add(record(1, outcome=OUTCOME_FAILED))
        log.add(record(2))
        ledger = TokenLedger(cost_fn)
        added = ledger.add_attempt_rows(log.to_rows(), contract_id=CID, schema_tokens=2200, request_id="r1")
        assert [e.stage for e in added] == [STAGE_GENERATION, STAGE_RETRY]
        assert [e.outcome for e in added] == [OUTCOME_FAILED, OUTCOME_OK]
        assert added[0].input_tokens == 3600 and added[0].output_tokens == 500
        assert added[1].schema_tokens == 2200
        assert added[1].request_id == "r1"
        assert added[0].cost_rub == pytest.approx(cost_fn("mid-domestic", 3600, 500))

    def test_model_change_becomes_escalation(self):
        log = AttemptLog()
        log.add(record(1, outcome=OUTCOME_FAILED))
        log.add(record(2, model="strong-default"))
        added = TokenLedger().add_attempt_rows(log.to_rows(), contract_id=CID)
        assert added[1].stage == STAGE_ESCALATION

    def test_repair_rows_have_no_schema(self):
        log = AttemptLog()
        log.add(record(1, outcome=OUTCOME_FAILED))
        log.add(record(2, purpose="repair", inp=2000, out=200))
        added = TokenLedger().add_attempt_rows(log.to_rows(), contract_id=CID, schema_tokens=2200)
        assert added[1].stage == STAGE_REPAIR and added[1].schema_tokens == 0
        assert added[0].schema_tokens == 2200

    def test_empty_rows(self):
        assert TokenLedger().add_attempt_rows([], contract_id=CID) == []

    def test_repair_iterations(self):
        err = FieldError(path="$.amount_net", failure_type="wrong_type", message="bad")
        iters = [
            RepairIteration(1, RepairMode.PATCH, (err,), (err,), input_tokens=2000, output_tokens=200),
            RepairIteration(2, RepairMode.PATCH, (err,), (), input_tokens=2000, output_tokens=200),
        ]
        ledger = TokenLedger(cost_fn)
        added = ledger.add_repair_iterations(iters, contract_id=CID, model="mid-domestic")
        assert [e.stage for e in added] == [STAGE_REPAIR, STAGE_REPAIR]
        assert [e.outcome for e in added] == [OUTCOME_FAILED, OUTCOME_OK]
        assert added[0].cost_rub == pytest.approx(cost_fn("mid-domestic", 2000, 200))

    def test_repair_iterations_need_cost_fn(self):
        it = RepairIteration(1, RepairMode.FULL, (), (), input_tokens=10, output_tokens=5)
        with pytest.raises(ValueError):
            TokenLedger().add_repair_iterations([it], contract_id=CID, model="mid-domestic")

    def test_local_repair_is_free(self):
        e = TokenLedger().add_local_repair(contract_id=CID, steps=3)
        assert e.stage == STAGE_LOCAL_REPAIR
        assert e.total_tokens == 0 and e.cost_rub == 0
        with pytest.raises(ValueError):
            TokenLedger().add_local_repair(contract_id=CID, steps=-1)

    def test_cache_hit_must_be_free(self):
        ledger = TokenLedger()
        e = ledger.add_cache_event(hit=True, contract_id=CID, model="mid-domestic")
        assert e.stage == STAGE_CACHE_HIT
        with pytest.raises(ValueError):
            ledger.add_cache_event(hit=True, contract_id=CID, model="mid-domestic", input_tokens=10)

    def test_cache_miss_is_a_normal_call(self):
        e = TokenLedger().add_cache_event(
            hit=False, contract_id=CID, model="mid-domestic", input_tokens=3600, output_tokens=500,
            cost_rub=2.5, cached_input_tokens=0, missed_cache_rub=1.0,
        )
        assert e.stage == STAGE_CACHE_MISS and e.missed_cache_rub == 1.0


def build_story_ledger() -> TokenLedger:
    """Сценарий из текста урока: 100 запросов, 25 с невалидным первым ответом."""
    ledger = TokenLedger(cost_fn)

    def many(count, **kw):
        for _ in range(count):
            ledger.add(entry(schema_tokens=2200, **kw))

    many(75, stage=STAGE_GENERATION)
    many(25, stage=STAGE_GENERATION, outcome=OUTCOME_FAILED)
    many(16, stage=STAGE_RETRY)
    many(9, stage=STAGE_RETRY, outcome=OUTCOME_FAILED)
    for _ in range(18):
        ledger.add(entry(STAGE_REPAIR, inp=2000, out=200))
    for _ in range(3):
        ledger.add(entry(STAGE_ESCALATION, model="strong-default"))
    return ledger


@pytest.mark.unit
class TestReport:
    def test_empty_ledger(self):
        r = TokenLedger().report()
        assert r.total_tokens == 0 and r.lost_token_share == 0.0 and r.lost_rub_share == 0.0

    def test_story_numbers(self):
        r = build_story_ledger().report()
        assert r.total_tokens == 564_400
        assert r.lost_tokens == 226_500
        assert r.lost_token_share == pytest.approx(0.401, abs=0.001)
        assert r.total_rub == pytest.approx(371.09, abs=0.01)
        assert r.lost_rub == pytest.approx(164.05, abs=0.01)
        assert r.lost_rub_share == pytest.approx(0.442, abs=0.001)
        assert r.useful_tokens + r.lost_tokens == r.total_tokens

    def test_by_stage(self):
        r = build_story_ledger().report()
        assert r.by_stage[STAGE_GENERATION].calls == 100
        assert r.by_stage[STAGE_GENERATION].lost_tokens == 102_500
        assert r.by_stage[STAGE_REPAIR].tokens == 39_600
        assert r.by_stage[STAGE_REPAIR].useful_tokens == 0
        assert r.by_stage[STAGE_ESCALATION].lost_rub == pytest.approx(37.26, abs=0.01)

    def test_lost_tokens_by_reason(self):
        r = build_story_ledger().report()
        assert r.lost_tokens_by_reason[REASON_FAILED] == 102_500 + 36_900
        assert r.lost_tokens_by_reason[REASON_SCHEMA_RESEND] == 16 * 2200
        assert REASON_USEFUL not in r.lost_tokens_by_reason

    def test_report_by_contract(self):
        ledger = build_story_ledger()
        other = make_contract_id("assistant_answer", "1")
        ledger.add(TokenEntry(contract_id=other, stage=STAGE_GENERATION, model="mid-domestic", input_tokens=100, output_tokens=50, cost_rub=0.1))
        full = ledger.report()
        one = ledger.report(other)
        assert one.total_tokens == 150 and one.lost_tokens == 0
        assert set(full.by_contract) == {CID, other}
        assert ledger.report(CID).total_tokens == 564_400

    def test_free_stages_do_not_change_totals(self):
        ledger = TokenLedger()
        ledger.add_local_repair(contract_id=CID, steps=2)
        ledger.add_cache_event(hit=True, contract_id=CID, model="mid-domestic")
        r = ledger.report()
        assert r.total_tokens == 0 and r.by_stage[STAGE_LOCAL_REPAIR].calls == 1


@pytest.mark.unit
class TestFlushToBudget:
    def test_one_record_per_request(self):
        ledger = TokenLedger()
        ledger.add(entry(request_id="r1", tenant="legal", user="u1", cost_rub=1.0))
        ledger.add(entry(STAGE_RETRY, request_id="r1", tenant="legal", user="u1", cost_rub=2.0))
        ledger.add(entry(request_id="r2", tenant="legal", user="u1", cost_rub=4.0))
        budget = FakeBudget()
        total = ledger.flush_to_budget(budget)
        assert total == pytest.approx(7.0)
        assert sorted(budget.calls) == [("legal", "u1", 3.0), ("legal", "u1", 4.0)]

    def test_flush_is_idempotent(self):
        ledger = TokenLedger()
        ledger.add(entry(request_id="r1", tenant="legal", cost_rub=1.0))
        budget = FakeBudget()
        ledger.flush_to_budget(budget)
        assert ledger.flush_to_budget(budget) == 0.0
        assert len(budget.calls) == 1
        ledger.add(entry(request_id="r2", tenant="legal", cost_rub=2.0))
        assert ledger.flush_to_budget(budget) == pytest.approx(2.0)
        assert len(budget.calls) == 2

    def test_empty_request_id_is_separate_requests(self):
        ledger = TokenLedger()
        ledger.add(entry(tenant="hr", cost_rub=1.0))
        ledger.add(entry(tenant="hr", cost_rub=1.0))
        budget = FakeBudget()
        ledger.flush_to_budget(budget)
        assert len(budget.calls) == 2

    def test_different_tenants_are_not_merged(self):
        ledger = TokenLedger()
        ledger.add(entry(request_id="r1", tenant="hr", cost_rub=1.0))
        ledger.add(entry(request_id="r1", tenant="legal", cost_rub=1.0))
        budget = FakeBudget()
        ledger.flush_to_budget(budget)
        assert {c[0] for c in budget.calls} == {"hr", "legal"}

    def test_free_request_still_counts_as_request(self):
        ledger = TokenLedger()
        ledger.add_cache_event(hit=True, contract_id=CID, model="mid-domestic", request_id="r1", tenant="hr")
        budget = FakeBudget()
        assert ledger.flush_to_budget(budget) == 0.0
        assert budget.calls == [("hr", "", 0.0)]


@pytest.mark.integration
class TestWithRealBudgetLedger:
    """Реальный BudgetLedger из курса 5 (нужны выполненные задания курса 5)."""

    def test_flush_into_budget_ledger(self):
        pytest.skip("Требует реализованный app/routing/budget.py — запускайте вручную")
