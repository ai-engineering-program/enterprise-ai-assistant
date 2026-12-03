from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from app.hitl.approval import RISKS
from app.production.contracts import (
    DATA_CLASSES,
    DATA_INTERNAL,
    DATA_PERSONAL,
    DATA_PUBLIC,
    DEFAULT_CONTRACTS,
    LAYER_AGENT,
    LAYER_GATEWAY,
    LAYER_GENERATION,
    LAYER_RETRIEVAL,
    LAYER_ROUTING,
    LAYERS,
    LOCAL_ONLY_DATA,
    RISK_HIGH,
    RISK_LOW,
    RULE_BAD_OUTPUT,
    RULE_CONFIG_DRIFT,
    RULE_DATA_POLICY,
    RULE_DEADLINE,
    RULE_INVALID_BUDGET,
    RULE_INVALID_DEADLINE,
    RULE_MISSING_FIELD,
    RULE_MONEY,
    RULE_RETRY_OWNER,
    RULE_TOKENS,
    RULE_TRACE_MISMATCH,
    RULE_UNKNOWN_DATA_CLASS,
    RULE_UNKNOWN_LAYER,
    RULE_UNKNOWN_RISK,
    RULES,
    BudgetExhausted,
    ContractError,
    ContractGuard,
    ContractViolation,
    DataPolicyViolation,
    DeadlineExhausted,
    Layer,
    LayerContract,
    LayerOutput,
    RequestContext,
    check_entry,
    check_exit,
)
from app.reliability.vtime import ManualClock
from app.scaling.spillover import DATA_CLASSES as SPILLOVER_DATA_CLASSES


def make_ctx(**over):
    kw = dict(
        trace_id="t-1",
        tenant="support",
        user="u-17",
        config_version="cfg-42",
        now=100.0,
        deadline_s=10.0,
        tokens_budget=1000,
        money_budget_rub=10.0,
    )
    kw.update(over)
    return RequestContext.new(**kw)


class FakeLayer:
    """Слой-заглушка: ведёт себя так, как сказано в параметрах, и двигает время."""

    def __init__(self, name, *, clock=None, takes_s=0.0, **out):
        self.name = name
        self._clock = clock
        self._takes_s = takes_s
        self._out = out
        self.seen = []

    def handle(self, ctx, payload):
        self.seen.append(ctx)
        if self._clock is not None and self._takes_s:
            self._clock.advance(self._takes_s)
        return LayerOutput(payload=payload, **self._out)


# --- готовые типы и согласованность с прошлыми курсами -------------------------------------------------------
@pytest.mark.unit
class TestReadyParts:
    def test_data_and_risk_classes_come_from_earlier_courses(self):
        assert DATA_CLASSES is SPILLOVER_DATA_CLASSES
        assert RISK_LOW in RISKS and RISK_HIGH in RISKS

    def test_layers_have_default_contracts(self):
        assert set(DEFAULT_CONTRACTS) == set(LAYERS)

    def test_only_generation_may_call_external_and_retry(self):
        external = {n for n, c in DEFAULT_CONTRACTS.items() if c.may_call_external}
        retrying = {n for n, c in DEFAULT_CONTRACTS.items() if c.max_retries > 0}
        assert external == {LAYER_GENERATION}
        assert retrying == {LAYER_GENERATION}

    def test_exceptions_hierarchy(self):
        for cls in (ContractViolation, DeadlineExhausted, BudgetExhausted, DataPolicyViolation):
            assert issubclass(cls, ContractError)
        err = ContractViolation("routing", RULE_MISSING_FIELD, "tenant")
        assert (err.layer, err.rule, err.detail) == ("routing", RULE_MISSING_FIELD, "tenant")

    def test_layer_protocol_is_runtime_checkable(self):
        assert isinstance(FakeLayer("x"), Layer)


# --- создание и проверка контекста ---------------------------------------------------------------------------
@pytest.mark.unit
class TestContextCreation:
    def test_new_computes_absolute_deadline(self):
        ctx = make_ctx(now=100.0, deadline_s=12.5)
        assert ctx.started_at == 100.0
        assert ctx.deadline_at == 112.5
        assert ctx.tokens_spent == 0 and ctx.money_spent_rub == 0.0
        assert ctx.data_class == DATA_INTERNAL and ctx.risk == RISK_LOW
        assert ctx.stage == "root" and ctx.path == ()

    def test_context_is_immutable(self):
        ctx = make_ctx()
        with pytest.raises(FrozenInstanceError):
            ctx.tokens_spent = 5  # type: ignore[misc]

    @pytest.mark.parametrize("field", ["trace_id", "tenant", "user", "config_version"])
    @pytest.mark.parametrize("bad", ["", "   "])
    def test_missing_required_field(self, field, bad):
        with pytest.raises(ContractViolation) as exc:
            make_ctx(**{field: bad})
        assert exc.value.rule == RULE_MISSING_FIELD
        assert field in exc.value.detail

    def test_unknown_data_class_and_risk(self):
        with pytest.raises(ContractViolation) as e1:
            make_ctx(data_class="secret")
        assert e1.value.rule == RULE_UNKNOWN_DATA_CLASS
        with pytest.raises(ContractViolation) as e2:
            make_ctx(risk="extreme")
        assert e2.value.rule == RULE_UNKNOWN_RISK

    def test_invalid_deadline(self):
        with pytest.raises(ContractViolation) as e1:
            make_ctx(deadline_s=-1.0)
        assert e1.value.rule == RULE_INVALID_DEADLINE
        with pytest.raises(ContractViolation) as e2:
            make_ctx(deadline_s=float("nan"))
        assert e2.value.rule == RULE_INVALID_DEADLINE

    def test_zero_deadline_is_valid_but_expired(self):
        ctx = make_ctx(deadline_s=0.0)
        assert ctx.remaining_s(100.0) == 0.0

    @pytest.mark.parametrize(
        "over",
        [{"tokens_budget": -1}, {"money_budget_rub": -0.5}, {"money_budget_rub": float("inf")}],
    )
    def test_invalid_budget(self, over):
        with pytest.raises(ContractViolation) as exc:
            make_ctx(**over)
        assert exc.value.rule == RULE_INVALID_BUDGET

    def test_validate_catches_direct_construction_with_overspend(self):
        ctx = make_ctx()
        broken = RequestContext(
            trace_id=ctx.trace_id, tenant=ctx.tenant, user=ctx.user, config_version=ctx.config_version,
            started_at=0.0, deadline_at=5.0, tokens_budget=10, money_budget_rub=1.0, tokens_spent=11,
        )
        with pytest.raises(ContractViolation) as exc:
            broken.validate()
        assert exc.value.rule == "overspent"


@pytest.mark.unit
class TestContextDerivations:
    def test_remaining_and_left(self):
        ctx = make_ctx().charge(tokens=300, money_rub=2.5)
        assert ctx.remaining_s(104.0) == pytest.approx(6.0)
        assert ctx.remaining_s(500.0) == 0.0
        assert ctx.tokens_left == 700
        assert ctx.money_left_rub == pytest.approx(7.5)

    def test_external_policy(self):
        assert make_ctx(data_class=DATA_PUBLIC).may_use_external is True
        assert make_ctx(data_class=DATA_PERSONAL).may_use_external is False
        assert make_ctx(data_class=DATA_PUBLIC, external_allowed=False).may_use_external is False

    def test_charge_returns_new_context_and_keeps_original(self):
        ctx = make_ctx()
        after = ctx.charge(tokens=100, money_rub=1.0)
        assert ctx.tokens_spent == 0 and ctx.money_spent_rub == 0.0
        assert after is not ctx
        assert (after.tokens_spent, after.money_spent_rub) == (100, 1.0)
        again = after.charge(tokens=50)
        assert again.tokens_spent == 150 and again.money_spent_rub == 1.0

    def test_charge_exact_budget_is_ok_and_overspend_raises(self):
        ctx = make_ctx(tokens_budget=100, money_budget_rub=1.0)
        full = ctx.charge(tokens=100, money_rub=1.0)
        assert full.tokens_left == 0 and full.money_left_rub == 0.0
        with pytest.raises(BudgetExhausted) as e1:
            ctx.charge(tokens=101)
        assert e1.value.rule == RULE_TOKENS
        with pytest.raises(BudgetExhausted) as e2:
            ctx.charge(money_rub=1.01)
        assert e2.value.rule == RULE_MONEY

    def test_failed_charge_changes_nothing(self):
        ctx = make_ctx(tokens_budget=100)
        with pytest.raises(BudgetExhausted):
            ctx.charge(tokens=500)
        assert ctx.tokens_spent == 0

    def test_charge_rejects_negative(self):
        ctx = make_ctx()
        with pytest.raises(ValueError):
            ctx.charge(tokens=-1)
        with pytest.raises(ValueError):
            ctx.charge(money_rub=-0.1)

    def test_money_accumulates_without_float_drift_failure(self):
        ctx = make_ctx(money_budget_rub=0.3)
        for _ in range(3):
            ctx = ctx.charge(money_rub=0.1)
        assert ctx.money_left_rub == pytest.approx(0.0, abs=1e-9)


@pytest.mark.unit
class TestChildContext:
    def test_child_inherits_identity_and_extends_path(self):
        root = make_ctx(data_class=DATA_PERSONAL, risk=RISK_HIGH, external_allowed=False)
        child = root.child(LAYER_ROUTING, now=101.0)
        assert child.trace_id == root.trace_id and child.tenant == root.tenant and child.user == root.user
        assert child.config_version == root.config_version
        assert child.data_class == DATA_PERSONAL and child.risk == RISK_HIGH
        assert child.external_allowed is False
        assert child.stage == LAYER_ROUTING and child.path == (LAYER_ROUTING,)
        grand = child.child(LAYER_RETRIEVAL, now=101.0)
        assert grand.path == (LAYER_ROUTING, LAYER_RETRIEVAL)

    def test_child_gets_remaining_deadline_by_default(self):
        root = make_ctx(now=100.0, deadline_s=10.0)
        child = root.child("x", now=104.0)
        assert child.started_at == 104.0
        assert child.deadline_at == root.deadline_at == 110.0
        assert child.remaining_s(104.0) == pytest.approx(6.0)

    def test_child_deadline_is_capped_by_parent(self):
        root = make_ctx(now=100.0, deadline_s=10.0)
        assert root.child("x", now=100.0, max_s=3.0).deadline_at == 103.0
        assert root.child("x", now=108.0, max_s=5.0).deadline_at == 110.0

    def test_child_after_deadline_raises(self):
        root = make_ctx(now=100.0, deadline_s=10.0)
        with pytest.raises(DeadlineExhausted) as exc:
            root.child("x", now=110.0)
        assert exc.value.rule == RULE_DEADLINE and exc.value.layer == "x"

    def test_child_budget_slice_is_capped_by_what_is_left(self):
        root = make_ctx(tokens_budget=1000, money_budget_rub=10.0).charge(tokens=400, money_rub=4.0)
        whole = root.child("x", now=100.0)
        assert (whole.tokens_budget, whole.money_budget_rub) == (600, 6.0)
        assert (whole.tokens_spent, whole.money_spent_rub) == (0, 0.0)
        part = root.child("x", now=100.0, tokens=200, money_rub=1.5)
        assert (part.tokens_budget, part.money_budget_rub) == (200, 1.5)
        capped = root.child("x", now=100.0, tokens=5000, money_rub=99.0)
        assert (capped.tokens_budget, capped.money_budget_rub) == (600, 6.0)

    def test_child_with_empty_budget_is_allowed(self):
        root = make_ctx(tokens_budget=10).charge(tokens=10)
        child = root.child("retrieval", now=100.0)
        assert child.tokens_budget == 0

    def test_child_argument_validation(self):
        root = make_ctx()
        for kw in ({"max_s": 0}, {"max_s": -1.0}, {"tokens": -1}, {"money_rub": -1.0}):
            with pytest.raises(ValueError):
                root.child("x", now=100.0, **kw)
        with pytest.raises(ContractViolation):
            root.child("  ", now=100.0)

    def test_child_does_not_change_parent(self):
        root = make_ctx()
        root.child("x", now=100.0, tokens=100)
        assert root.tokens_budget == 1000 and root.stage == "root" and root.path == ()

    def test_absorb_moves_child_spend_to_parent(self):
        root = make_ctx(tokens_budget=1000, money_budget_rub=10.0)
        child = root.child("generation", now=100.0, tokens=300, money_rub=3.0).charge(tokens=120, money_rub=1.2)
        merged = root.absorb(child)
        assert (merged.tokens_spent, merged.money_spent_rub) == (120, pytest.approx(1.2))
        assert merged.stage == "root" and merged.path == ()
        assert merged.tokens_budget == 1000

    def test_absorb_foreign_trace_is_violation(self):
        root = make_ctx(trace_id="t-1")
        alien = make_ctx(trace_id="t-2").child("x", now=100.0)
        with pytest.raises(ContractViolation) as exc:
            root.absorb(alien)
        assert exc.value.rule == RULE_TRACE_MISMATCH

    def test_parallel_children_cannot_overspend_parent(self):
        root = make_ctx(tokens_budget=100)
        a = root.child("a", now=100.0).charge(tokens=70)
        b = root.child("b", now=100.0).charge(tokens=60)
        merged = root.absorb(a)
        with pytest.raises(BudgetExhausted) as exc:
            merged.absorb(b)
        assert exc.value.rule == RULE_TOKENS


# --- проверки на границах ------------------------------------------------------------------------------------
@pytest.mark.unit
class TestBoundaryChecks:
    def test_entry_ok(self):
        check_entry(DEFAULT_CONTRACTS[LAYER_GENERATION], make_ctx(), 100.0)

    def test_entry_not_enough_time(self):
        ctx = make_ctx(now=100.0, deadline_s=10.0)
        gen = DEFAULT_CONTRACTS[LAYER_GENERATION]  # min_remaining_s = 1.0
        check_entry(gen, ctx, 108.9)
        with pytest.raises(DeadlineExhausted):
            check_entry(gen, ctx, 109.5)
        with pytest.raises(DeadlineExhausted):
            check_entry(DEFAULT_CONTRACTS[LAYER_GATEWAY], ctx, 110.0)

    def test_entry_requires_budget_only_when_contract_says_so(self):
        broke = make_ctx(tokens_budget=10, money_budget_rub=1.0).charge(tokens=10, money_rub=1.0)
        check_entry(DEFAULT_CONTRACTS[LAYER_RETRIEVAL], broke, 100.0)
        with pytest.raises(BudgetExhausted) as exc:
            check_entry(DEFAULT_CONTRACTS[LAYER_GENERATION], broke, 100.0)
        assert exc.value.rule == RULE_TOKENS
        only_money = make_ctx(tokens_budget=10, money_budget_rub=1.0).charge(money_rub=1.0)
        with pytest.raises(BudgetExhausted) as exc2:
            check_entry(DEFAULT_CONTRACTS[LAYER_GENERATION], only_money, 100.0)
        assert exc2.value.rule == RULE_MONEY

    def test_entry_validates_context(self):
        broken = RequestContext(
            trace_id="", tenant="a", user="b", config_version="c",
            started_at=0.0, deadline_at=5.0, tokens_budget=1, money_budget_rub=1.0,
        )
        with pytest.raises(ContractViolation) as exc:
            check_entry(DEFAULT_CONTRACTS[LAYER_GATEWAY], broken, 1.0)
        assert exc.value.rule == RULE_MISSING_FIELD

    def test_exit_external_call_rules(self):
        gen = DEFAULT_CONTRACTS[LAYER_GENERATION]
        out = LayerOutput(external_call=True)
        check_exit(gen, make_ctx(data_class=DATA_PUBLIC), out, 100.0)
        with pytest.raises(DataPolicyViolation) as e1:
            check_exit(gen, make_ctx(data_class=DATA_PERSONAL), out, 100.0)
        assert e1.value.rule == RULE_DATA_POLICY
        with pytest.raises(DataPolicyViolation):
            check_exit(gen, make_ctx(data_class=DATA_PUBLIC, external_allowed=False), out, 100.0)
        with pytest.raises(DataPolicyViolation):
            check_exit(DEFAULT_CONTRACTS[LAYER_RETRIEVAL], make_ctx(data_class=DATA_PUBLIC), out, 100.0)

    def test_exit_retry_ownership(self):
        ctx = make_ctx()
        check_exit(DEFAULT_CONTRACTS[LAYER_GENERATION], ctx, LayerOutput(retries=2), 100.0)
        with pytest.raises(ContractViolation) as e1:
            check_exit(DEFAULT_CONTRACTS[LAYER_GENERATION], ctx, LayerOutput(retries=3), 100.0)
        assert e1.value.rule == RULE_RETRY_OWNER
        with pytest.raises(ContractViolation) as e2:
            check_exit(DEFAULT_CONTRACTS[LAYER_ROUTING], ctx, LayerOutput(retries=1), 100.0)
        assert e2.value.rule == RULE_RETRY_OWNER

    def test_exit_config_drift(self):
        ctx = make_ctx(config_version="cfg-42")
        gen = DEFAULT_CONTRACTS[LAYER_GENERATION]
        check_exit(gen, ctx, LayerOutput(config_version="cfg-42"), 100.0)
        check_exit(gen, ctx, LayerOutput(config_version=""), 100.0)
        with pytest.raises(ContractViolation) as exc:
            check_exit(gen, ctx, LayerOutput(config_version="cfg-41"), 100.0)
        assert exc.value.rule == RULE_CONFIG_DRIFT

    def test_exit_bad_output(self):
        ctx = make_ctx()
        for out in (LayerOutput(tokens_used=-1), LayerOutput(cost_rub=-0.1), LayerOutput(retries=-1)):
            with pytest.raises(ContractViolation) as exc:
                check_exit(DEFAULT_CONTRACTS[LAYER_GENERATION], ctx, out, 100.0)
            assert exc.value.rule == RULE_BAD_OUTPUT

    def test_exit_deadline_overrun(self):
        ctx = make_ctx(now=100.0, deadline_s=5.0)
        check_exit(DEFAULT_CONTRACTS[LAYER_ROUTING], ctx, LayerOutput(), 105.0)
        with pytest.raises(DeadlineExhausted):
            check_exit(DEFAULT_CONTRACTS[LAYER_ROUTING], ctx, LayerOutput(), 105.1)

    def test_custom_contract(self):
        strict = LayerContract("custom", min_remaining_s=5.0, max_retries=0)
        ctx = make_ctx(now=100.0, deadline_s=10.0)
        check_entry(strict, ctx, 105.0)
        with pytest.raises(DeadlineExhausted):
            check_entry(strict, ctx, 105.5)


# --- охранник слоёв ------------------------------------------------------------------------------------------
@pytest.mark.unit
class TestContractGuard:
    def make(self):
        clock = ManualClock(100.0)
        return clock, ContractGuard(clock)

    def test_successful_call_settles_spend_to_parent(self):
        clock, guard = self.make()
        root = make_ctx(now=100.0)
        layer = FakeLayer(LAYER_GENERATION, tokens_used=400, cost_rub=2.0, config_version="cfg-42")
        out, after = guard.call(layer, root, "hello")
        assert out.payload == "hello"
        assert (after.tokens_spent, after.money_spent_rub) == (400, 2.0)
        assert after.stage == "root" and after.trace_id == root.trace_id
        assert root.tokens_spent == 0
        assert guard.violations == []

    def test_layer_sees_a_child_context(self):
        clock, guard = self.make()
        root = make_ctx(now=100.0, tokens_budget=800)
        layer = FakeLayer(LAYER_RETRIEVAL)
        guard.call(layer, root, None, max_s=2.0)
        seen = layer.seen[0]
        assert seen.stage == LAYER_RETRIEVAL and seen.path == (LAYER_RETRIEVAL,)
        assert seen.deadline_at == 102.0
        assert seen.tokens_budget == 800 and seen.tokens_spent == 0

    def test_sequential_calls_accumulate(self):
        clock, guard = self.make()
        ctx = make_ctx(now=100.0)
        for _ in range(3):
            _, ctx = guard.call(FakeLayer(LAYER_GENERATION, tokens_used=100, cost_rub=0.5), ctx)
        assert (ctx.tokens_spent, ctx.money_spent_rub) == (300, pytest.approx(1.5))

    def test_overspending_layer_is_blocked(self):
        clock, guard = self.make()
        root = make_ctx(now=100.0, tokens_budget=500)
        with pytest.raises(BudgetExhausted):
            guard.call(FakeLayer(LAYER_GENERATION, tokens_used=501, cost_rub=0.1), root)
        assert guard.counts_by_rule() == {RULE_TOKENS: 1}

    def test_data_policy_violation_is_recorded(self):
        clock, guard = self.make()
        root = make_ctx(now=100.0, tenant="legal", data_class=DATA_PERSONAL)
        with pytest.raises(DataPolicyViolation):
            guard.call(FakeLayer(LAYER_GENERATION, external_call=True, tokens_used=10, cost_rub=0.1), root)
        assert len(guard.violations) == 1
        v = guard.violations[0]
        assert (v.layer, v.rule, v.trace_id, v.tenant, v.at_s) == (
            LAYER_GENERATION, RULE_DATA_POLICY, "t-1", "legal", 100.0,
        )

    def test_local_call_with_personal_data_is_fine(self):
        clock, guard = self.make()
        root = make_ctx(now=100.0, data_class=DATA_PERSONAL)
        _, after = guard.call(FakeLayer(LAYER_GENERATION, external_call=False, tokens_used=10, cost_rub=0.1), root)
        assert after.tokens_spent == 10

    def test_unknown_layer(self):
        clock, guard = self.make()
        with pytest.raises(ContractViolation) as exc:
            guard.call(FakeLayer("telepathy"), make_ctx(now=100.0))
        assert exc.value.rule == RULE_UNKNOWN_LAYER
        assert guard.counts_by_rule() == {RULE_UNKNOWN_LAYER: 1}

    def test_expired_deadline_blocks_before_the_layer_runs(self):
        clock, guard = self.make()
        root = make_ctx(now=100.0, deadline_s=5.0)
        clock.advance(5.0)
        layer = FakeLayer(LAYER_ROUTING)
        with pytest.raises(DeadlineExhausted):
            guard.call(layer, root)
        assert layer.seen == []

    def test_slow_layer_overruns_its_slice(self):
        clock, guard = self.make()
        root = make_ctx(now=100.0, deadline_s=10.0)
        slow = FakeLayer(LAYER_RETRIEVAL, clock=clock, takes_s=3.0)
        with pytest.raises(DeadlineExhausted) as exc:
            guard.call(slow, root, max_s=2.0)
        assert exc.value.layer == LAYER_RETRIEVAL

    def test_retry_by_wrong_layer(self):
        clock, guard = self.make()
        with pytest.raises(ContractViolation) as exc:
            guard.call(FakeLayer(LAYER_AGENT, retries=1, tokens_used=1, cost_rub=0.0), make_ctx(now=100.0))
        assert exc.value.rule == RULE_RETRY_OWNER

    def test_config_drift_is_caught(self):
        clock, guard = self.make()
        layer = FakeLayer(LAYER_GENERATION, config_version="cfg-41", tokens_used=1, cost_rub=0.0)
        with pytest.raises(ContractViolation) as exc:
            guard.call(layer, make_ctx(now=100.0))
        assert exc.value.rule == RULE_CONFIG_DRIFT

    def test_failed_call_leaves_parent_untouched(self):
        clock, guard = self.make()
        root = make_ctx(now=100.0)
        with pytest.raises(ContractError):
            guard.call(FakeLayer(LAYER_GENERATION, retries=5, tokens_used=100, cost_rub=1.0), root)
        assert root.tokens_spent == 0 and root.money_spent_rub == 0.0

    def test_custom_contracts_mapping(self):
        clock = ManualClock(100.0)
        guard = ContractGuard(clock, {"x": LayerContract("x", may_call_external=True)})
        root = make_ctx(now=100.0, data_class=DATA_PUBLIC)
        out, _ = guard.call(FakeLayer("x", external_call=True), root, 1)
        assert out.external_call is True


@pytest.mark.unit
def test_all_data_classes_can_open_a_context():
    for dc in DATA_CLASSES:
        assert make_ctx(data_class=dc).data_class == dc


# --- ADR ---------------------------------------------------------------------------------------------------
ADR_DIR = Path(__file__).resolve().parents[1] / "docs" / "adr"
ADR_SECTIONS = ("## Контекст", "## Решение", "## Альтернативы", "## Последствия", "## Как проверяем")
ADR_EXPECTED = {
    "0001": ("retry", "generation"),
    "0002": ("routing", "data_class"),
    "0003": ("кэш", "gateway", "tenant", "config_version"),
}


def _adr_files():
    return {p.name.split("-")[0]: p for p in sorted(ADR_DIR.glob("[0-9][0-9][0-9][0-9]-*.md"))}


def _section(text: str, title: str) -> str:
    head, _, rest = text.partition(title)
    assert rest, f"нет раздела {title}"
    return rest.split("\n## ", 1)[0]


@pytest.mark.unit
class TestAdr:
    def test_three_adr_files_exist(self):
        files = _adr_files()
        assert {"0001", "0002", "0003"} <= set(files), f"найдены: {sorted(files)}"

    @pytest.mark.parametrize("number", sorted(ADR_EXPECTED))
    def test_adr_has_required_structure(self, number):
        text = _adr_files()[number].read_text(encoding="utf-8")
        assert text.lstrip().startswith(f"# ADR-{number}:")
        status = [ln for ln in text.splitlines() if ln.startswith("- Статус:")]
        assert status and status[0].split(":", 1)[1].strip() in ("Proposed", "Accepted")
        assert any(ln.startswith("- Дата:") for ln in text.splitlines())
        for title in ADR_SECTIONS:
            assert title in text, f"ADR-{number}: нет раздела {title}"
            assert len(_section(text, title).strip()) >= 40, f"ADR-{number}: раздел {title} пуст"

    @pytest.mark.parametrize("number", sorted(ADR_EXPECTED))
    def test_adr_names_the_owner_and_key_terms(self, number):
        text = _adr_files()[number].read_text(encoding="utf-8").lower()
        for term in ADR_EXPECTED[number]:
            assert term.lower() in text, f"ADR-{number}: не упомянуто {term!r}"

    @pytest.mark.parametrize("number", sorted(ADR_EXPECTED))
    def test_adr_is_tied_to_a_contract_rule_or_a_test(self, number):
        text = _adr_files()[number].read_text(encoding="utf-8")
        checks = _section(text, "## Как проверяем")
        assert any(rule in checks for rule in RULES) or "tests/" in checks

    def test_retry_adr_matches_default_contracts(self):
        text = _adr_files()["0001"].read_text(encoding="utf-8")
        owners = [n for n, c in DEFAULT_CONTRACTS.items() if c.max_retries > 0]
        assert owners == [LAYER_GENERATION]
        assert LAYER_GENERATION in _section(text, "## Решение")

    def test_data_policy_adr_names_checked_classes(self):
        text = _adr_files()["0002"].read_text(encoding="utf-8")
        for data_class in LOCAL_ONLY_DATA:
            assert data_class in text, f"ADR-0002 не называет класс {data_class!r}"
