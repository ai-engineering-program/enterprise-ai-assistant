from __future__ import annotations

import pytest

from app.routing.cost import ModelPrice
from app.routing.registry import LatencyParams, ModelSpec
from app.structured.repair_guard import (
    REASON_BUDGET,
    REASON_MAX_ITERATIONS,
    REASON_NO_ESCALATION,
    REASON_PROGRESS,
    REASON_STUCK,
    SIGNAL_GROWTH,
    SIGNAL_NO_PROGRESS,
    SIGNAL_OSCILLATION,
    SIGNAL_REPEATED,
    EscalationChain,
    GuardConfig,
    IterationSnapshot,
    RepairAction,
    RepairGuard,
    build_dead_letter,
    cost_multiplier,
    current_run,
    detect_error_growth,
    detect_no_progress,
    detect_oscillation,
    detect_repeated_errors,
    error_keys,
    escalation_chain_from_registry,
    expected_cost_per_fix,
    total_cost,
    worth_continuing,
)
from app.structured.validation import FieldError

AMOUNT = ("$.amount_net", "wrong_type")
VAT = ("$.vat_amount", "value_error")
INN = ("$.counterparty_inn", "inn_checksum")
DATE = ("$.doc_date", "date_range")

# Цифры из текста урока: первая попытка — 10,26 ₽, каждое исправление — 11,88 ₽.
FIRST_COST = 10.26
REPAIR_COST = 11.88


def snap(i: int, errors, *, cost: float = 10.0, model: str = "small-local", values=None) -> IterationSnapshot:
    return IterationSnapshot.from_errors(i, errors, cost_rub=cost, model=model, values=values)


def history(error_sets, *, cost: float = 10.0, model: str = "small-local") -> list[IterationSnapshot]:
    return [snap(i, errs, cost=cost, model=model) for i, errs in enumerate(error_sets, start=1)]


def spec(name: str, capability: int, out_price: float, *, pd: bool = True) -> ModelSpec:
    return ModelSpec(
        name=name,
        tier={1: "small", 2: "mid", 3: "frontier"}[capability],
        capability=capability,
        hosting="domestic_cloud" if pd else "foreign_cloud",
        data_residency="russia" if pd else "foreign",
        personal_data_allowed=pd,
        context_window=128000,
        max_output_tokens=8192,
        chars_per_token=2.4,
        price=ModelPrice(input_per_mtok=out_price / 2, output_per_mtok=out_price),
        latency=LatencyParams(0.1, 0.1, 0.5, 0.1, 50),
        max_concurrent=8,
    )


CHAIN = EscalationChain(("small-local", "mid-domestic", "strong-default"))


def make_guard(**overrides) -> RepairGuard:
    cfg = dict(budget_rub=100.0)
    cfg.update(overrides.pop("config", {}))
    return RepairGuard(GuardConfig(**cfg), overrides.pop("chain", CHAIN), **overrides)


# --------------------------------------------------------------------------
# Снимки и ключи ошибок
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestSnapshots:
    def test_error_keys_from_field_error_uses_error_type(self):
        err = FieldError(path="$.amount_net", failure_type="wrong_type", message="m", error_type="decimal_parsing")
        assert error_keys([err]) == frozenset({("$.amount_net", "decimal_parsing")})

    def test_error_keys_falls_back_to_failure_type(self):
        err = FieldError(path="$.doc_date", failure_type="missing_field", message="m")
        assert error_keys([err]) == frozenset({("$.doc_date", "missing_field")})

    def test_error_keys_accepts_pairs_and_dedupes(self):
        err = FieldError(path="$.a", failure_type="x", message="первое", error_type="t")
        dup = FieldError(path="$.a", failure_type="x", message="второе", error_type="t")
        assert error_keys([err, dup, ("$.a", "t"), ("$.b", "u")]) == frozenset({("$.a", "t"), ("$.b", "u")})

    def test_message_text_is_not_part_of_the_key(self):
        a = FieldError(path="$.a", failure_type="x", message="Input should be a number", error_type="t")
        b = FieldError(path="$.a", failure_type="x", message="Ввод должен быть числом", error_type="t")
        assert error_keys([a]) == error_keys([b])

    def test_snapshot_validation(self):
        with pytest.raises(ValueError):
            IterationSnapshot(0, frozenset(), 1.0, "m")
        with pytest.raises(ValueError):
            IterationSnapshot(1, frozenset(), -1.0, "m")

    def test_from_errors_packs_values_sorted(self):
        s = snap(1, [AMOUNT], values={"$.b": 2, "$.a": "x"})
        assert s.values == (("$.a", "'x'"), ("$.b", "2"))
        assert s.error_count == 1


# --------------------------------------------------------------------------
# Детекторы
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestRepeatedErrors:
    def test_key_present_in_every_snapshot_of_window(self):
        h = history([[AMOUNT, VAT], [AMOUNT], [AMOUNT, INN]])
        assert detect_repeated_errors(h, window=3) == frozenset({AMOUNT})

    def test_not_enough_history(self):
        assert detect_repeated_errors(history([[AMOUNT], [AMOUNT]]), window=3) == frozenset()

    def test_key_dropped_in_between_is_not_repeated(self):
        h = history([[AMOUNT], [VAT], [AMOUNT]])
        assert detect_repeated_errors(h, window=3) == frozenset()

    def test_only_last_window_matters(self):
        h = history([[INN], [AMOUNT], [AMOUNT]])
        assert detect_repeated_errors(h, window=2) == frozenset({AMOUNT})


@pytest.mark.unit
class TestOscillation:
    def test_a_b_a(self):
        osc = detect_oscillation(history([[AMOUNT], [VAT], [AMOUNT]]))
        assert osc is not None
        assert (osc.period, osc.first_seen, osc.repeated_at) == (2, 1, 3)

    def test_closest_match_wins(self):
        osc = detect_oscillation(history([[AMOUNT], [VAT], [INN], [VAT]]))
        assert osc is not None and osc.period == 2 and osc.first_seen == 2

    def test_longer_cycle(self):
        osc = detect_oscillation(history([[AMOUNT], [VAT], [INN], [AMOUNT]]))
        assert osc is not None and osc.period == 3

    def test_stall_is_not_oscillation(self):
        assert detect_oscillation(history([[AMOUNT], [AMOUNT], [AMOUNT]])) is None

    def test_no_return_no_oscillation(self):
        assert detect_oscillation(history([[AMOUNT], [VAT], [INN]])) is None

    def test_empty_errors_are_not_a_cycle(self):
        assert detect_oscillation(history([[], [AMOUNT], []])) is None

    def test_short_history(self):
        assert detect_oscillation(history([[AMOUNT]])) is None
        assert detect_oscillation([]) is None

    def test_same_errors_but_different_values_is_not_oscillation(self):
        h = [
            snap(1, [AMOUNT], values={"$.amount_net": "1200"}),
            snap(2, [VAT], values={"$.amount_net": "1000"}),
            snap(3, [AMOUNT], values={"$.amount_net": "1100"}),
        ]
        assert detect_oscillation(h) is None

    def test_same_errors_and_same_values_is_oscillation(self):
        h = [
            snap(1, [AMOUNT], values={"$.amount_net": "1200"}),
            snap(2, [VAT], values={"$.amount_net": "1000"}),
            snap(3, [AMOUNT], values={"$.amount_net": "1200"}),
        ]
        assert detect_oscillation(h) is not None


@pytest.mark.unit
class TestGrowthAndProgress:
    def test_growth_over_window(self):
        assert detect_error_growth(history([[AMOUNT], [AMOUNT, VAT], [AMOUNT, VAT, INN]]), window=2) is True

    def test_plateau_is_not_growth(self):
        assert detect_error_growth(history([[AMOUNT], [AMOUNT, VAT], [INN, VAT]]), window=2) is False

    def test_growth_needs_window_plus_one_snapshots(self):
        assert detect_error_growth(history([[AMOUNT], [AMOUNT, VAT]]), window=2) is False

    def test_growth_only_looks_at_the_tail(self):
        h = history([[AMOUNT, VAT, INN], [AMOUNT], [AMOUNT, VAT]])
        assert detect_error_growth(h, window=1) is True
        assert detect_error_growth(h, window=2) is False

    def test_no_progress_when_best_is_not_beaten(self):
        h = history([[AMOUNT, VAT, INN], [AMOUNT, VAT], [AMOUNT, INN], [VAT, INN]])
        assert detect_no_progress(h, patience=2) is True

    def test_progress_resets_patience(self):
        h = history([[AMOUNT, VAT, INN], [AMOUNT, VAT], [AMOUNT]])
        assert detect_no_progress(h, patience=2) is False

    def test_no_progress_needs_patience_plus_one(self):
        assert detect_no_progress(history([[AMOUNT], [AMOUNT]]), patience=2) is False
        assert detect_no_progress(history([[AMOUNT], [AMOUNT], [AMOUNT]]), patience=2) is True

    def test_getting_worse_is_no_progress(self):
        h = history([[AMOUNT], [AMOUNT, VAT], [AMOUNT, VAT, INN]])
        assert detect_no_progress(h, patience=2) is True


@pytest.mark.unit
def test_current_run_is_the_tail_on_the_last_model():
    h = history([[AMOUNT], [VAT]], model="small-local") + [snap(3, [INN], model="mid-domestic")]
    assert [s.iteration for s in current_run(h)] == [3]
    assert current_run([]) == []


# --------------------------------------------------------------------------
# Деньги: «×14» из истории урока
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestMoney:
    def test_story_multiplier_is_about_14(self):
        h = [snap(1, [AMOUNT], cost=FIRST_COST)] + [snap(i, [AMOUNT], cost=REPAIR_COST) for i in range(2, 13)]
        assert total_cost(h) == pytest.approx(140.94, abs=0.01)
        assert cost_multiplier(h) == pytest.approx(13.74, abs=0.01)

    def test_single_iteration_multiplier_is_one(self):
        assert cost_multiplier([snap(1, [AMOUNT], cost=5.0)]) == pytest.approx(1.0)

    def test_multiplier_rejects_empty_history_and_free_first_call(self):
        with pytest.raises(ValueError):
            cost_multiplier([])
        with pytest.raises(ValueError):
            cost_multiplier([snap(1, [AMOUNT], cost=0.0)])

    def test_cost_per_fix_table_from_the_lesson(self):
        assert expected_cost_per_fix(REPAIR_COST, 0.6) == pytest.approx(19.8)
        assert expected_cost_per_fix(REPAIR_COST, 0.25) == pytest.approx(47.52)
        assert expected_cost_per_fix(REPAIR_COST, 0.1) == pytest.approx(118.8)

    def test_cost_per_fix_rejects_bad_probability(self):
        for p in (0.0, -0.1, 1.5):
            with pytest.raises(ValueError):
                expected_cost_per_fix(REPAIR_COST, p)

    def test_worth_continuing_compares_with_the_alternative(self):
        assert worth_continuing(REPAIR_COST, 0.6, alternative_cost_rub=60.0) is True
        assert worth_continuing(REPAIR_COST, 0.25, alternative_cost_rub=60.0) is True
        assert worth_continuing(REPAIR_COST, 0.1, alternative_cost_rub=60.0) is False

    def test_worth_continuing_with_zero_probability_is_false(self):
        assert worth_continuing(REPAIR_COST, 0.0, alternative_cost_rub=1000.0) is False


# --------------------------------------------------------------------------
# Цепочка эскалации
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestEscalationChain:
    def test_next_after(self):
        assert CHAIN.next_after("small-local") == "mid-domestic"
        assert CHAIN.next_after("mid-domestic") == "strong-default"
        assert CHAIN.next_after("strong-default") is None

    def test_unknown_model_raises(self):
        with pytest.raises(ValueError):
            CHAIN.next_after("gpt-unknown")

    def test_chain_validation(self):
        with pytest.raises(ValueError):
            EscalationChain(())
        with pytest.raises(ValueError):
            EscalationChain(("a", "a"))

    def test_chain_from_registry_picks_cheapest_per_level(self):
        models = [
            spec("strong-default", 3, 5400, pd=False),
            spec("mid-premium", 2, 2000),
            spec("mid-domestic", 2, 1080),
            spec("small-local", 1, 270),
        ]
        chain = escalation_chain_from_registry(models, "small-local")
        assert chain.models == ("small-local", "mid-domestic", "strong-default")

    def test_chain_from_registry_starts_in_the_middle(self):
        models = [spec("small-local", 1, 270), spec("mid-domestic", 2, 1080), spec("strong-default", 3, 5400, pd=False)]
        assert escalation_chain_from_registry(models, "mid-domestic").models == ("mid-domestic", "strong-default")
        assert escalation_chain_from_registry(models, "strong-default").models == ("strong-default",)

    def test_personal_data_blocks_escalation_to_forbidden_model(self):
        models = [spec("small-local", 1, 270), spec("mid-domestic", 2, 1080), spec("strong-default", 3, 5400, pd=False)]
        chain = escalation_chain_from_registry(models, "small-local", personal_data=True)
        assert chain.models == ("small-local", "mid-domestic")

    def test_chain_from_registry_unknown_start(self):
        with pytest.raises(ValueError):
            escalation_chain_from_registry([spec("small-local", 1, 270)], "nope")


# --------------------------------------------------------------------------
# Guard
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestAnalyze:
    def test_signals_order_and_names(self):
        guard = make_guard(config={"repeat_window": 3, "no_progress_patience": 2, "growth_window": 2})
        h = history([[AMOUNT], [AMOUNT, VAT], [AMOUNT, VAT, INN]])
        assert guard.analyze(h) == (SIGNAL_REPEATED, SIGNAL_GROWTH, SIGNAL_NO_PROGRESS)

    def test_oscillation_signal(self):
        guard = make_guard()
        assert SIGNAL_OSCILLATION in guard.analyze(history([[AMOUNT], [VAT], [AMOUNT]]))

    def test_clean_progress_has_no_signals(self):
        guard = make_guard()
        assert guard.analyze(history([[AMOUNT, VAT, INN], [VAT, INN], [DATE]])) == ()

    def test_signals_are_computed_on_current_run_only(self):
        guard = make_guard()
        h = history([[AMOUNT], [VAT], [AMOUNT]]) + [snap(4, [INN], model="mid-domestic")]
        assert guard.analyze(h) == ()

    def test_escalations_used(self):
        guard = make_guard()
        h = history([[AMOUNT], [VAT]]) + [snap(3, [INN], model="mid-domestic"), snap(4, [DATE], model="strong-default")]
        assert guard.escalations_used(h) == 2
        assert guard.escalations_used(history([[AMOUNT], [VAT]])) == 0


@pytest.mark.unit
class TestDecide:
    def test_continue_while_converging(self):
        d = make_guard().decide(history([[AMOUNT, VAT, INN], [AMOUNT, VAT]], cost=10.0))
        assert d.action is RepairAction.CONTINUE
        assert d.reason == REASON_PROGRESS
        assert d.signals == ()
        assert d.iterations == 2 and d.spent_rub == pytest.approx(20.0)
        assert d.model == "small-local" and d.next_model is None

    def test_first_failure_continues(self):
        d = make_guard().decide(history([[AMOUNT]]))
        assert d.action is RepairAction.CONTINUE

    def test_oscillation_escalates_to_next_model(self):
        d = make_guard().decide(history([[AMOUNT], [VAT], [AMOUNT]]))
        assert d.action is RepairAction.ESCALATE
        assert d.reason == REASON_STUCK
        assert d.next_model == "mid-domestic"
        assert SIGNAL_OSCILLATION in d.signals

    def test_escalation_goes_one_step_at_a_time(self):
        h = history([[AMOUNT], [VAT]], model="small-local") + [
            snap(3, [AMOUNT], model="mid-domestic"),
            snap(4, [VAT], model="mid-domestic"),
        ]
        d = make_guard(config={"max_iterations": 8}).decide(h)
        assert d.action is RepairAction.CONTINUE  # на новой модели ещё нет полного цикла

        h.append(snap(5, [AMOUNT], model="mid-domestic"))
        d = make_guard(config={"max_iterations": 8}).decide(h)
        assert d.action is RepairAction.ESCALATE and d.next_model == "strong-default"

    def test_stuck_on_the_strongest_model_goes_to_dead_letter(self):
        h = history([[AMOUNT], [VAT], [AMOUNT]], model="strong-default")
        d = make_guard().decide(h)
        assert d.action is RepairAction.DEAD_LETTER
        assert d.reason == REASON_NO_ESCALATION
        assert d.is_terminal

    def test_critical_document_goes_to_human(self):
        h = history([[AMOUNT], [VAT], [AMOUNT]], model="strong-default")
        d = make_guard().decide(h, critical=True)
        assert d.action is RepairAction.HUMAN_REVIEW
        assert d.reason == REASON_NO_ESCALATION

    def test_escalation_limit(self):
        h = history([[AMOUNT], [VAT], [AMOUNT]])
        d = make_guard(config={"max_escalations": 0}).decide(h)
        assert d.action is RepairAction.DEAD_LETTER and d.reason == REASON_NO_ESCALATION

    def test_max_iterations_beats_everything(self):
        h = history([[AMOUNT, VAT, INN], [AMOUNT, VAT], [AMOUNT]], cost=1.0)
        d = make_guard(config={"max_iterations": 3}).decide(h)
        assert d.action is RepairAction.DEAD_LETTER and d.reason == REASON_MAX_ITERATIONS

    def test_max_iterations_critical(self):
        h = history([[AMOUNT, VAT], [AMOUNT]], cost=1.0)
        d = make_guard(config={"max_iterations": 2}).decide(h, critical=True)
        assert d.action is RepairAction.HUMAN_REVIEW and d.reason == REASON_MAX_ITERATIONS

    def test_budget_already_spent(self):
        h = history([[AMOUNT, VAT], [AMOUNT]], cost=30.0)
        d = make_guard(config={"budget_rub": 60.0}).decide(h)
        assert d.action is RepairAction.DEAD_LETTER and d.reason == REASON_BUDGET

    def test_next_iteration_that_does_not_fit_is_not_started(self):
        h = history([[AMOUNT, VAT, INN], [AMOUNT, VAT]], cost=30.0)  # потрачено 60, следующая ~30 -> 90 <= 100
        assert make_guard(config={"budget_rub": 100.0}).decide(h).action is RepairAction.CONTINUE
        d = make_guard(config={"budget_rub": 80.0}).decide(h)
        assert d.action is RepairAction.DEAD_LETTER and d.reason == REASON_BUDGET

    def test_escalation_blocked_when_stronger_model_does_not_fit_budget(self):
        h = history([[AMOUNT], [VAT], [AMOUNT]], cost=10.0)

        def estimator(model, hist):
            return {"small-local": 10.0, "mid-domestic": 40.0, "strong-default": 120.0}[model]

        guard = make_guard(config={"budget_rub": 60.0}, cost_estimator=estimator)
        d = guard.decide(h)
        assert d.action is RepairAction.DEAD_LETTER
        assert d.reason == REASON_BUDGET

        guard = make_guard(config={"budget_rub": 100.0}, cost_estimator=estimator)
        d = guard.decide(h)
        assert d.action is RepairAction.ESCALATE and d.next_model == "mid-domestic"

    def test_guard_refuses_valid_or_empty_history(self):
        guard = make_guard()
        with pytest.raises(ValueError):
            guard.decide([])
        with pytest.raises(ValueError):
            guard.decide(history([[AMOUNT], []]))

    def test_decision_is_loggable(self):
        d = make_guard().decide(history([[AMOUNT], [VAT], [AMOUNT]]))
        log = d.to_log()
        assert log["action"] == "escalate"
        assert log["reason"] == REASON_STUCK
        assert log["next_model"] == "mid-domestic"
        assert log["iterations"] == 3 and log["budget_rub"] == 100.0
        assert isinstance(log["signals"], list) and isinstance(log["message"], str) and log["message"]


@pytest.mark.unit
class TestStoryScenario:
    """Вложенная схема: исправляя одно поле, модель ломает другое. Без guard — 12 итераций, с guard — остановка."""

    def run_loop(self, guard: RepairGuard | None):
        cycle = [[AMOUNT], [VAT], [INN]]
        hist: list[IterationSnapshot] = []
        model = "small-local"
        for i in range(1, 13):
            cost = FIRST_COST if i == 1 else REPAIR_COST
            hist.append(snap(i, cycle[(i - 1) % 3], cost=cost, model=model))
            if guard is None:
                continue
            d = guard.decide(hist)
            if d.is_terminal:
                return hist, d
            if d.action is RepairAction.ESCALATE:
                model = d.next_model
        return hist, None

    def test_unguarded_loop_costs_14x(self):
        hist, _ = self.run_loop(None)
        assert len(hist) == 12
        assert cost_multiplier(hist) == pytest.approx(13.74, abs=0.01)

    def test_guarded_loop_stops_early_and_cheaply(self):
        guard = make_guard(config={"budget_rub": 60.0, "max_iterations": 6})
        hist, decision = self.run_loop(guard)
        assert decision is not None and decision.is_terminal
        assert len(hist) < 12
        assert total_cost(hist) <= 60.0
        assert cost_multiplier(hist) < 6


@pytest.mark.unit
def test_build_dead_letter_record():
    h = history([[AMOUNT], [VAT], [AMOUNT]], model="strong-default", cost=10.0)
    d = make_guard().decide(h, critical=True)
    rec = build_dead_letter("req-42", h, d)
    assert rec["request_id"] == "req-42"
    assert rec["action"] == "human_review"
    assert rec["iterations"] == 3 and rec["spent_rub"] == pytest.approx(30.0)
    assert rec["models"] == ["strong-default"] * 3
    assert rec["error_counts"] == [1, 1, 1]
    assert rec["final_errors"] == [AMOUNT]


@pytest.mark.integration
class TestRepairGuardIntegration:
    """Нужен реальный реестр моделей с заполненным models.yaml (задание урока 1.1 курса 5). Выключено по умолчанию."""

    def test_chain_from_real_registry(self):
        pytest.skip("Требует выполненного models.yaml курса 5 — запускать вручную")
