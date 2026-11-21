import hashlib
import json
import logging
import random
from dataclasses import replace
from types import SimpleNamespace

import pytest

from app.routing.budget import BLOCKED_MODEL
from app.routing.capabilities import NO_MODEL
from app.routing.experiments import (
    ACTION_COLLECT,
    ACTION_PROMOTE,
    ACTION_STOP,
    ARM_CONTROL,
    ARM_REJECTED,
    ARM_TREATMENT,
    CANARY_STAGES,
    DEFAULT_EXPERIMENTS_PATH,
    KIND_EXPLORATION,
    MAX_EXPLORATION_SHARE,
    NEVER_EXPLORE_TIERS,
    SHARE_BUCKETS,
    STATUS_PAUSED,
    STATUS_STOPPED,
    UNIT_DIALOG,
    CanaryRouter,
    Experiment,
    ExperimentError,
    ExperimentStats,
    StopRule,
    ThompsonBandit,
    assign,
    bucket_of,
    default_unit_of,
    experiment_arm,
    experiments_from_dict,
    load_experiments,
    next_stage,
    required_sample_size,
)
from app.routing.router import RouteDecision, RouteRequest

CONTROL = "mid-domestic"
TREATMENT = "small-local"


def make_experiment(**kw) -> Experiment:
    params = dict(
        name="cell_small",
        salt="cell-small-test",
        control_model=CONTROL,
        treatment_model=TREATMENT,
        share=0.5,
        request_classes=frozenset({"medium"}),
        intents=frozenset({"procedure", "reference"}),
    )
    params.update(kw)
    return Experiment(**params)


class StubRouter:
    """Базовый маршрутизатор: всегда возвращает заданное решение (тесты не зависят от прежних уроков)."""

    def __init__(self, decision: RouteDecision) -> None:
        self.decision = decision
        self.default_model = "strong-default"

    def route(self, request: RouteRequest) -> RouteDecision:
        return self.decision


class FakePolicy:
    """Замена PolicyRouter.substitute: принимает любую модель, кроме перечисленных в reject."""

    def __init__(self, reject=(), raises=False) -> None:
        self.reject = set(reject)
        self.raises = raises
        self.calls: list[tuple[str, str]] = []

    def substitute(self, request, decision, new_model, source):
        self.calls.append((new_model, source))
        if self.raises:
            raise RuntimeError("сбой проверки")
        prefix = decision.reason + ";" if decision.reason else ""
        if new_model in self.reject:
            return replace(decision, reason=f"{prefix}substitution_rejected:{source}:{new_model}:quality")
        return replace(decision, model=new_model, reason=f"{prefix}substituted:{source}:{new_model}")


def medium_decision(**kw) -> RouteDecision:
    params = dict(model=CONTROL, request_class="medium", reason="level:classifier;tier")
    params.update(kw)
    return RouteDecision(**params)


def make_router(experiments=None, decision=None, policy=None, tier="standard", intent="procedure", **kw):
    return CanaryRouter(
        StubRouter(decision or medium_decision()),
        [make_experiment()] if experiments is None else experiments,
        policy or FakePolicy(),
        tier_of=(tier if callable(tier) else (lambda request: tier)),
        intent_of=(intent if callable(intent) else (lambda text: intent)),
        **kw,
    )


def user_in(arm: str, experiment: Experiment, start: int = 0) -> str:
    for i in range(start, start + 10_000):
        uid = f"u{i:05d}"
        if assign(uid, experiment) == arm:
            return uid
    raise AssertionError("не нашли пользователя")


def req(uid: str = "u1", text: str = "Как оформить акт расхождений?") -> RouteRequest:
    return RouteRequest(text=text, request_id="r-1", department="stores", user_id=uid)


def feed(stats: ExperimentStats, arm: str, units: int, bad: int, **kw) -> None:
    for i in range(units):
        stats.record(f"{arm}-{i}", arm, bad=i < bad, **kw)


# --- Описание эксперимента -------------------------------------------------------------------------------

@pytest.mark.unit
class TestExperiment:
    def test_valid_experiment(self):
        e = make_experiment(share=0.05)
        assert e.treatment_buckets == 500
        assert e.exclude_tiers == NEVER_EXPLORE_TIERS
        assert e.status != STATUS_PAUSED

    @pytest.mark.parametrize("field,value", [
        ("name", " "),
        ("salt", ""),
        ("control_model", ""),
        ("treatment_model", CONTROL),     # модели совпадают
        ("share", -0.01),
        ("share", 1.01),
        ("share", True),
        ("share", "0.1"),
        ("unit", "request"),              # единица случайности — не запрос
        ("kind", "bandit"),
        ("status", "maybe"),
        ("request_classes", frozenset({"huge"})),
        ("exclude_tiers", frozenset({"legal"})),       # executive убрать нельзя
        ("exclude_tiers", frozenset()),
    ])
    def test_invalid_fields(self, field, value):
        with pytest.raises(ExperimentError):
            make_experiment(**{field: value})

    def test_exploration_share_is_capped(self):
        assert make_experiment(kind=KIND_EXPLORATION, share=MAX_EXPLORATION_SHARE).share == 0.02
        with pytest.raises(ExperimentError):
            make_experiment(kind=KIND_EXPLORATION, share=0.05)

    def test_with_share_returns_copy(self):
        e = make_experiment(share=0.01)
        e2 = e.with_share(0.05)
        assert (e.share, e2.share) == (0.01, 0.05)
        assert e2.salt == e.salt
        with pytest.raises(ExperimentError):
            e.with_share(2.0)


# --- Закреплённое назначение ----------------------------------------------------------------------------------

@pytest.mark.unit
class TestAssign:
    def test_bucket_is_stable_and_follows_the_spec(self):
        expected = int.from_bytes(hashlib.sha256("соль:u42".encode("utf-8")).digest()[:8], "big") % SHARE_BUCKETS
        assert bucket_of("u42", "соль") == expected
        assert bucket_of("u42", "соль") == bucket_of("u42", "соль")
        assert 0 <= bucket_of("u43", "соль") < SHARE_BUCKETS

    def test_empty_unit_or_salt_is_an_error(self):
        with pytest.raises(ValueError):
            bucket_of("", "salt")
        with pytest.raises(ValueError):
            bucket_of("u1", " ")
        with pytest.raises(ValueError):
            assign("", make_experiment())
        with pytest.raises(ValueError):
            assign("  ", make_experiment(status=STATUS_PAUSED))

    def test_share_is_respected(self):
        e = make_experiment(share=0.05)
        n = 20_000
        treated = sum(assign(f"user-{i}", e) == ARM_TREATMENT for i in range(n))
        assert 0.045 <= treated / n <= 0.055

    def test_edges(self):
        ids = [f"user-{i}" for i in range(500)]
        assert {assign(u, make_experiment(share=0.0)) for u in ids} == {ARM_CONTROL}
        assert {assign(u, make_experiment(share=1.0)) for u in ids} == {ARM_TREATMENT}

    def test_not_running_means_control(self):
        ids = [f"user-{i}" for i in range(200)]
        for status in (STATUS_PAUSED, STATUS_STOPPED):
            e = make_experiment(share=1.0, status=status)
            assert {assign(u, e) for u in ids} == {ARM_CONTROL}

    def test_growing_share_keeps_earlier_units_in_treatment(self):
        ids = [f"user-{i}" for i in range(5_000)]
        previous: set[str] = set()
        for share in CANARY_STAGES:
            current = {u for u in ids if assign(u, make_experiment(share=share)) == ARM_TREATMENT}
            assert previous <= current
            previous = current
        assert len(previous) == len(ids)

    def test_different_salts_give_independent_groups(self):
        a = make_experiment(share=0.5, salt="salt-a")
        b = make_experiment(share=0.5, salt="salt-b")
        ids = [f"user-{i}" for i in range(4_000)]
        both = sum(assign(u, a) == ARM_TREATMENT and assign(u, b) == ARM_TREATMENT for u in ids)
        assert 0.20 <= both / len(ids) <= 0.30      # при независимости около 25%

    def test_next_stage(self):
        assert next_stage(0.0) == 0.01
        assert next_stage(0.01) == 0.05
        assert next_stage(0.05) == 0.25
        assert next_stage(0.25) == 0.50
        assert next_stage(0.50) == 1.0
        assert next_stage(1.0) is None
        assert next_stage(0.3) == 0.5
        assert next_stage(0.1, (0.2, 1.0)) == 0.2
        with pytest.raises(ValueError):
            next_stage(0.1, (0.5, 0.2, 1.0))
        with pytest.raises(ValueError):
            next_stage(0.1, (0.2, 0.5))

    @pytest.mark.parametrize("diff,expected", [(0.10, 150), (0.05, 484), (0.025, 1684), (0.01, 9526)])
    def test_required_sample_size(self, diff, expected):
        assert required_sample_size(0.06, diff) == expected

    def test_required_sample_size_validation(self):
        with pytest.raises(ValueError):
            required_sample_size(0.0, 0.05)
        with pytest.raises(ValueError):
            required_sample_size(0.06, 0.0)
        with pytest.raises(ValueError):
            required_sample_size(0.95, 0.05)


# --- YAML ------------------------------------------------------------------------------------------------------

@pytest.mark.unit
class TestYaml:
    def test_default_file(self):
        (e,) = load_experiments(DEFAULT_EXPERIMENTS_PATH)
        assert e.name == "regulation_cell_small"
        assert (e.control_model, e.treatment_model) == ("mid-domestic", "small-local")
        assert e.request_classes == frozenset({"medium"})
        assert e.intents == frozenset({"procedure", "reference"})
        assert NEVER_EXPLORE_TIERS <= e.exclude_tiers
        assert e.unit == "dialog"
        assert e.share == 0.01

    def test_extra_exclusions_are_added_not_replaced(self):
        raw = {"experiments": {"x": {
            "salt": "s", "control_model": "a", "treatment_model": "b", "share": 0.1,
            "scope": {"request_classes": ["simple"]}, "exclude_tiers": ["batch"],
        }}}
        (e,) = experiments_from_dict(raw)
        assert e.exclude_tiers == NEVER_EXPLORE_TIERS | {"batch"}
        assert e.request_classes == frozenset({"simple"})
        assert e.intents == frozenset()

    def test_order_is_preserved(self):
        raw = {"version": 1, "experiments": {
            "b": {"salt": "s1", "control_model": "a", "treatment_model": "b", "share": 0.1},
            "a": {"salt": "s2", "control_model": "a", "treatment_model": "c", "share": 0.1},
        }}
        assert [e.name for e in experiments_from_dict(raw)] == ["b", "a"]

    @pytest.mark.parametrize("raw", [
        [],
        {},
        {"experiments": {}},
        {"experiments": {"x": {"salt": "s", "control_model": "a", "treatment_model": "b"}}},                     # нет share
        {"experiments": {"x": {"salt": "s", "control_model": "a", "treatment_model": "b", "share": 0.1, "zzz": 1}}},
        {"experiments": {"x": {"salt": "s", "control_model": "a", "treatment_model": "b", "share": 3}}},
        {"experiments": {"x": {"salt": "s", "control_model": "a", "treatment_model": "b", "share": 0.1, "scope": ["x"]}}},
        {"experiments": {"x": "не словарь"}},
        {"experiments": {
            "x": {"salt": "same", "control_model": "a", "treatment_model": "b", "share": 0.1},
            "y": {"salt": "same", "control_model": "a", "treatment_model": "c", "share": 0.1},      # общая соль
        }},
    ])
    def test_invalid_files(self, raw):
        with pytest.raises(ExperimentError):
            experiments_from_dict(raw)

    def test_empty_file_is_an_error(self, tmp_path):
        path = tmp_path / "e.yaml"
        path.write_text("", encoding="utf-8")
        with pytest.raises(ExperimentError):
            load_experiments(path)


# --- Маршрутизатор ----------------------------------------------------------------------------------------------

@pytest.mark.unit
class TestCanaryRouter:
    def test_control_user_keeps_model_and_gets_tag(self):
        e = make_experiment()
        policy = FakePolicy()
        router = make_router(policy=policy)
        d = router.route(req(user_in(ARM_CONTROL, e)))
        assert d.model == CONTROL
        assert d.reason == "level:classifier;tier;experiment:cell_small:control"
        assert experiment_arm(d) == ("cell_small", ARM_CONTROL)
        assert policy.calls == []                      # замену не просили

    def test_treatment_user_goes_through_substitute(self):
        e = make_experiment()
        policy = FakePolicy()
        router = make_router(policy=policy)
        d = router.route(req(user_in(ARM_TREATMENT, e)))
        assert d.model == TREATMENT
        assert policy.calls == [(TREATMENT, "experiment:cell_small")]
        assert d.reason == ("level:classifier;tier;substituted:experiment:cell_small:small-local;"
                            "experiment:cell_small:treatment")
        assert experiment_arm(d) == ("cell_small", ARM_TREATMENT)

    def test_rejected_substitution_keeps_control_model(self):
        e = make_experiment()
        router = make_router(policy=FakePolicy(reject={TREATMENT}))
        d = router.route(req(user_in(ARM_TREATMENT, e)))
        assert d.model == CONTROL
        assert "substitution_rejected:experiment:cell_small:small-local:quality" in d.reason
        assert experiment_arm(d) == ("cell_small", ARM_REJECTED)

    def test_failing_policy_does_not_break_the_request(self):
        e = make_experiment()
        router = make_router(policy=FakePolicy(raises=True))
        d = router.route(req(user_in(ARM_TREATMENT, e)))
        assert d.model == CONTROL
        assert experiment_arm(d) == ("cell_small", ARM_REJECTED)

    def test_same_user_always_gets_the_same_model(self):
        e = make_experiment()
        router = make_router()
        for arm in (ARM_CONTROL, ARM_TREATMENT):
            uid = user_in(arm, e)
            assert {router.route(req(uid)).model for _ in range(20)} == {CONTROL if arm == ARM_CONTROL else TREATMENT}

    def test_share_of_traffic(self):
        router = make_router([make_experiment(share=0.05)])
        n = 4_000
        treated = sum(router.route(req(f"user-{i}")).model == TREATMENT for i in range(n))
        assert 0.035 <= treated / n <= 0.065

    @pytest.mark.parametrize("decision", [
        medium_decision(model="strong-default"),          # не контрольная модель
        medium_decision(request_class="complex"),         # класс вне области
        medium_decision(request_class=None),
    ])
    def test_out_of_scope_decision_is_returned_as_is(self, decision):
        e = make_experiment(share=1.0)
        router = make_router([e], decision=decision)
        assert router.route(req("u1")) is decision

    def test_intent_outside_scope(self):
        e = make_experiment(share=1.0)
        d = medium_decision()
        assert make_router([e], decision=d, intent="smalltalk").route(req("u1")) is d
        assert make_router([e], decision=d, intent=None).route(req("u1")) is d
        assert make_router([e], decision=d, intent=lambda text: 1 / 0).route(req("u1")) is d

    def test_intent_not_needed_without_intents_in_scope(self):
        e = make_experiment(share=1.0, intents=frozenset())
        router = make_router([e], intent=lambda text: 1 / 0)
        assert router.route(req("u1")).model == TREATMENT

    @pytest.mark.parametrize("tier", ["executive", "legal"])
    def test_executive_and_legal_never_in_experiment(self, tier):
        e = make_experiment(share=1.0)
        d = medium_decision()
        policy = FakePolicy()
        router = make_router([e], decision=d, policy=policy, tier=tier)
        assert router.route(req("u1")) is d
        assert policy.calls == []

    def test_extra_excluded_tier(self):
        e = make_experiment(share=1.0, exclude_tiers=NEVER_EXPLORE_TIERS | {"batch"})
        d = medium_decision()
        assert make_router([e], decision=d, tier="batch").route(req("u1")) is d
        assert make_router([e], decision=d, tier="standard").route(req("u1")) is not d

    def test_failing_tier_detection_means_no_experiment(self):
        e = make_experiment(share=1.0)
        d = medium_decision()
        policy = FakePolicy()
        router = make_router([e], decision=d, policy=policy, tier=lambda request: 1 / 0)
        assert router.route(req("u1")) is d
        assert policy.calls == []

    @pytest.mark.parametrize("model", [NO_MODEL, BLOCKED_MODEL])
    def test_refusals_pass_through(self, model):
        d = RouteDecision(model=model, request_class="medium", reason="x")
        assert make_router([make_experiment(share=1.0)], decision=d).route(req("u1")) is d

    def test_paused_and_stopped_experiments_do_nothing(self):
        d = medium_decision()
        for status in (STATUS_PAUSED, STATUS_STOPPED):
            router = make_router([make_experiment(share=1.0, status=status)], decision=d)
            assert router.route(req("u1")) is d

    def test_missing_unit_means_not_in_experiment(self):
        d = medium_decision()
        router = make_router([make_experiment(share=1.0)], decision=d)
        assert router.route(req("")) is d

    def test_dialog_unit_uses_dialog_id(self):
        e = make_experiment(share=0.5, unit=UNIT_DIALOG)
        assert default_unit_of(SimpleNamespace(user_id="u1", dialog_id=" d7 "), e) == "d7"
        assert default_unit_of(SimpleNamespace(user_id="u1"), e) == ""
        assert default_unit_of(req("u9"), make_experiment()) == "u9"
        d = medium_decision()
        router = make_router([e], decision=d, unit_of=lambda request, exp: "dialog-77")
        results = {router.route(req(f"u{i}")).model for i in range(10)}
        assert len(results) == 1                        # один диалог — одна модель, кто бы ни писал

    def test_first_applicable_experiment_wins(self):
        first = make_experiment(name="first", salt="s1", share=1.0, treatment_model="small-local")
        second = make_experiment(name="second", salt="s2", share=1.0, treatment_model="strong-default")
        d = make_router([first, second]).route(req("u1"))
        assert experiment_arm(d) == ("first", ARM_TREATMENT)
        assert d.model == "small-local"

    def test_request_and_base_decision_are_not_mutated(self):
        base = medium_decision()
        request = req("u1")
        make_router([make_experiment(share=1.0)], decision=base).route(request)
        assert base == medium_decision()
        assert request == req("u1")

    def test_empty_reason_has_no_leading_separator(self):
        e = make_experiment(share=0.0)
        router = make_router([e], decision=medium_decision(reason=""))
        assert router.route(req("u1")).reason == "experiment:cell_small:control"

    def test_journal_has_no_text_or_user_id(self, caplog):
        router = make_router([make_experiment(share=1.0)])
        with caplog.at_level(logging.INFO):
            router.route(req("secret-user-id", text="Мой паспорт 4500 123456, как оформить акт?"))
        lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("experiment_assignment ")]
        assert len(lines) == 1
        payload = json.loads(lines[0].split(" ", 1)[1])
        assert payload["experiment"] == "cell_small"
        assert payload["arm"] == ARM_TREATMENT
        assert payload["model"] == TREATMENT
        assert payload["request_id"] == "r-1"
        assert payload["bucket"] == bucket_of("secret-user-id", "cell-small-test")
        assert "паспорт" not in lines[0]
        assert "secret-user-id" not in lines[0]

    def test_experiment_arm_parsing(self):
        assert experiment_arm(RouteDecision(model="m", reason="")) is None
        assert experiment_arm(RouteDecision(model="m", reason="a;substituted:experiment:x:small-local")) is None
        assert experiment_arm(RouteDecision(model="m", reason="experiment:x:control;experiment:y:treatment")) == (
            "y", ARM_TREATMENT)
        assert experiment_arm(RouteDecision(model="m", reason="experiment:x:unknown")) is None


# --- Метрики и правило остановки --------------------------------------------------------------------------------

@pytest.mark.unit
class TestExperimentStats:
    def test_units_are_not_requests(self):
        s = ExperimentStats("x")
        s.record("u1", ARM_CONTROL, bad=False, cost_rub=0.72, latency_s=2.0)
        s.record("u1", ARM_CONTROL, bad=True, cost_rub=0.72, latency_s=3.0)
        s.record("u1", ARM_CONTROL, bad=False, cost_rub=0.72, latency_s=4.0)
        s.record("u2", ARM_CONTROL, bad=False, cost_rub=0.0, latency_s=1.0)
        m = s.metrics(ARM_CONTROL)
        assert (m.units, m.requests, m.bad_units) == (2, 4, 1)
        assert m.bad_rate == 0.5
        assert m.cost_per_request == pytest.approx(0.54)
        assert m.latency_p95_s == 4.0
        empty = s.metrics(ARM_TREATMENT)
        assert (empty.units, empty.requests, empty.bad_rate, empty.cost_per_request, empty.latency_p95_s) == (0, 0, 0.0, 0.0, 0.0)

    def test_p95_nearest_rank(self):
        s = ExperimentStats("x")
        for i in range(1, 21):
            s.record(f"u{i}", ARM_TREATMENT, latency_s=float(i))
        assert s.metrics(ARM_TREATMENT).latency_p95_s == 19.0

    def test_invalid_records(self):
        s = ExperimentStats("x")
        with pytest.raises(ValueError):
            s.record("u1", ARM_REJECTED)
        with pytest.raises(ValueError):
            s.record("u1", "other")
        with pytest.raises(ValueError):
            s.record("", ARM_CONTROL)
        with pytest.raises(ValueError):
            s.record("u1", ARM_CONTROL, cost_rub=-1.0)
        with pytest.raises(ValueError):
            s.record("u1", ARM_CONTROL, latency_s=-1.0)
        with pytest.raises(ValueError):
            s.metrics("other")

    def test_unit_in_two_arms_is_an_error(self):
        s = ExperimentStats("x")
        s.record("u1", ARM_CONTROL)
        with pytest.raises(ValueError):
            s.record("u1", ARM_TREATMENT)

    def test_sample_ratio_check(self):
        s = ExperimentStats("x")
        assert s.srm_ok(0.05) is True                       # данных нет
        feed(s, ARM_CONTROL, 950, 0)
        feed(s, ARM_TREATMENT, 50, 0)
        assert s.srm_ok(0.05) is True
        assert s.srm_ok(0.10) is False                      # ждали 10%, получили 5%
        with pytest.raises(ValueError):
            s.srm_ok(0.0)
        with pytest.raises(ValueError):
            s.srm_ok(1.0)

    def test_collect_while_data_is_scarce(self):
        s = ExperimentStats("x")
        feed(s, ARM_CONTROL, 400, 24)
        feed(s, ARM_TREATMENT, 199, 100)                    # ухудшение огромное, но данных мало
        d = s.decide()
        assert d.action == ACTION_COLLECT
        assert d.reasons == ("not_enough_units",)
        assert d.diff is None and d.lower is None and d.upper is None

    def test_stop_on_significant_harm(self):
        s = ExperimentStats("x")
        feed(s, ARM_CONTROL, 400, 24)                       # 6%
        feed(s, ARM_TREATMENT, 400, 48)                     # 12%
        d = s.decide()
        assert d.action == ACTION_STOP
        assert d.reasons == ("bad_rate",)
        assert d.diff == pytest.approx(0.06)
        assert d.lower == pytest.approx(0.06 - 2.326 * 0.020124, abs=2e-4)
        assert d.lower > 0

    def test_promote_when_non_inferior(self):
        s = ExperimentStats("x")
        feed(s, ARM_CONTROL, 2000, 120)                     # 6,0%
        feed(s, ARM_TREATMENT, 2000, 130)                   # 6,5%
        d = s.decide()
        assert d.action == ACTION_PROMOTE
        assert d.reasons == ()
        assert d.diff == pytest.approx(0.005)
        assert d.upper == pytest.approx(0.005 + 1.645 * 0.00766, abs=2e-4)

    def test_collect_when_inconclusive(self):
        s = ExperimentStats("x")
        feed(s, ARM_CONTROL, 400, 24)
        feed(s, ARM_TREATMENT, 400, 28)                     # +1 п.п.: вывод пока не сделать
        d = s.decide()
        assert d.action == ACTION_COLLECT
        assert d.reasons == ("not_yet_non_inferior",)
        assert d.diff == pytest.approx(0.01)

    def test_tiny_harm_does_not_stop(self):
        s = ExperimentStats("x")
        feed(s, ARM_CONTROL, 50_000, 3_000)                 # 6,0%
        feed(s, ARM_TREATMENT, 50_000, 3_400)               # 6,8%: значимо, но меньше min_harm = 1 п.п.
        d = s.decide()
        assert d.lower > 0
        assert d.action == ACTION_PROMOTE

    def test_cost_guardrail(self):
        s = ExperimentStats("x")
        feed(s, ARM_CONTROL, 300, 18, cost_rub=0.72, latency_s=2.0)
        feed(s, ARM_TREATMENT, 300, 18, cost_rub=0.90, latency_s=2.0)    # +25% к цене
        d = s.decide()
        assert (d.action, d.reasons) == (ACTION_STOP, ("cost",))

    def test_latency_guardrail_and_all_reasons_at_once(self):
        s = ExperimentStats("x")
        feed(s, ARM_CONTROL, 300, 18, cost_rub=0.72, latency_s=2.0)
        feed(s, ARM_TREATMENT, 300, 60, cost_rub=1.00, latency_s=3.0)
        d = s.decide()
        assert d.action == ACTION_STOP
        assert d.reasons == ("bad_rate", "cost", "latency")

    def test_custom_rule(self):
        s = ExperimentStats("x")
        feed(s, ARM_CONTROL, 60, 4)
        feed(s, ARM_TREATMENT, 60, 4)
        assert s.decide().action == ACTION_COLLECT
        assert s.decide(StopRule(min_units=50, tolerance=0.20)).action == ACTION_PROMOTE
        with pytest.raises(ValueError):
            StopRule(min_units=0)
        with pytest.raises(ValueError):
            StopRule(max_cost_ratio=0.9)


# --- Многорукий бандит -------------------------------------------------------------------------------------------

class ScriptedRng:
    """Случайность по сценарию: тесты видят, какие параметры получила выборка и что вернули."""

    def __init__(self, floats=(), betas=(), ranges=()) -> None:
        self.floats = list(floats)
        self.betas = list(betas)
        self.ranges = list(ranges)
        self.beta_args: list[tuple[float, float]] = []

    def random(self) -> float:
        return self.floats.pop(0)

    def betavariate(self, alpha: float, beta: float) -> float:
        self.beta_args.append((alpha, beta))
        return self.betas.pop(0)

    def randrange(self, n: int) -> int:
        return self.ranges.pop(0)


COSTS = {"small-local": 0.18, "mid-domestic": 0.72}


@pytest.mark.unit
class TestThompsonBandit:
    def test_cost_penalty_decides_between_close_samples(self):
        rng = ScriptedRng(betas=[0.80, 0.84])
        bandit = ThompsonBandit(COSTS, cost_penalty=0.1, rng=rng)
        assert bandit.choose() == "small-local"             # 0,80 - 0,018 > 0,84 - 0,072
        assert rng.beta_args == [(1.0, 1.0), (1.0, 1.0)]
        rng = ScriptedRng(betas=[0.80, 0.90])
        assert ThompsonBandit(COSTS, cost_penalty=0.1, rng=rng).choose() == "mid-domestic"

    def test_tie_goes_to_the_first_arm(self):
        bandit = ThompsonBandit({"a": 0.0, "b": 0.0}, rng=ScriptedRng(betas=[0.5, 0.5]))
        assert bandit.choose() == "a"

    def test_update_changes_posterior(self):
        bandit = ThompsonBandit(COSTS, rng=ScriptedRng(betas=[0.5, 0.5]))
        bandit.update("small-local", True)
        bandit.update("small-local", True)
        bandit.update("small-local", False)
        bandit.update("mid-domestic", 0.25)
        assert bandit.posterior("small-local") == (3.0, 2.0)
        assert bandit.posterior("mid-domestic") == (1.25, 1.75)
        assert bandit.mean("small-local") == pytest.approx(0.6)
        bandit.choose()
        assert bandit.rng.beta_args == [(3.0, 2.0), (1.25, 1.75)]

    def test_prior_and_validation(self):
        bandit = ThompsonBandit(COSTS, prior=(2.0, 3.0))
        assert bandit.posterior("mid-domestic") == (2.0, 3.0)
        assert bandit.arms == ("small-local", "mid-domestic")
        with pytest.raises(ValueError):
            bandit.update("mid-domestic", 1.5)
        with pytest.raises(KeyError):
            bandit.update("unknown", 1)
        with pytest.raises(KeyError):
            bandit.posterior("unknown")
        for kwargs in ({"cost_penalty": -1.0}, {"explore_floor": 1.0}, {"explore_floor": -0.1}, {"prior": (0.0, 1.0)}):
            with pytest.raises(ValueError):
                ThompsonBandit(COSTS, **kwargs)
        with pytest.raises(ValueError):
            ThompsonBandit({})
        with pytest.raises(ValueError):
            ThompsonBandit({"a": -0.1})

    def test_allowed_arms_restrict_the_choice(self):
        rng = ScriptedRng(betas=[0.1])
        bandit = ThompsonBandit(COSTS, rng=rng)
        assert bandit.choose(["mid-domestic"]) == "mid-domestic"
        assert rng.beta_args == [(1.0, 1.0)]                # выборка только для допустимого маршрута
        with pytest.raises(ValueError):
            bandit.choose([])
        with pytest.raises(ValueError):
            bandit.choose(["unknown"])

    def test_explore_floor_picks_uniformly(self):
        rng = ScriptedRng(floats=[0.05], ranges=[1])
        bandit = ThompsonBandit(COSTS, explore_floor=0.1, rng=rng)
        assert bandit.choose() == "mid-domestic"
        assert rng.beta_args == []                          # апостериорная выборка не нужна
        rng = ScriptedRng(floats=[0.5], betas=[0.9, 0.1])
        assert ThompsonBandit(COSTS, explore_floor=0.1, rng=rng).choose() == "small-local"

    def test_no_random_draw_when_floor_is_zero(self):
        rng = ScriptedRng(betas=[0.2, 0.3])                 # random() не вызывается: floats пуст
        assert ThompsonBandit(COSTS, rng=rng).choose() == "mid-domestic"

    def test_learns_the_better_arm(self):
        env = random.Random(11)
        bandit = ThompsonBandit({"a": 0.0, "b": 0.0}, rng=random.Random(7))
        picks = []
        for _ in range(400):
            arm = bandit.choose()
            p = 0.6 if arm == "a" else 0.9
            bandit.update(arm, env.random() < p)
            picks.append(arm)
        assert picks[-300:].count("b") >= 270

    def test_cost_penalty_prefers_cheaper_arm_with_equal_quality(self):
        def small_share(penalty: float) -> float:
            bandit = ThompsonBandit({"mid": 0.72, "small": 0.18}, cost_penalty=penalty, rng=random.Random(1))
            for arm in ("mid", "small"):
                for i in range(100):
                    bandit.update(arm, i < 90)              # у обоих маршрутов 90% полезных ответов
            return [bandit.choose() for _ in range(2_000)].count("small") / 2_000

        assert 0.40 <= small_share(0.0) <= 0.60             # без штрафа маршруты равноправны
        assert small_share(0.1) >= 0.80                     # со штрафом дешёвый выбирается заметно чаще

    def test_same_seed_same_choices(self):
        def run(seed):
            bandit = ThompsonBandit(COSTS, cost_penalty=0.1, explore_floor=0.05, rng=random.Random(seed))
            out = []
            for i in range(50):
                arm = bandit.choose()
                bandit.update(arm, i % 3 != 0)
                out.append(arm)
            return out
        assert run(1) == run(1)


# --- Интеграционная проверка ---------------------------------------------------------------------------------------

@pytest.mark.integration
class TestWithRealPolicyRouter:
    """Нужны решённые уроки 5.4 (PolicyRouter, политики, профили). Запуск вручную: pytest -m integration."""

    def test_personal_data_never_goes_to_non_resident_treatment(self):
        from app.routing.objectives import (
            DEFAULT_POLICIES_PATH, DEFAULT_PROFILES_PATH, PolicyRouter, RequestNeeds, load_policies, load_profiles,
            make_tier_of,
        )

        book = load_policies(DEFAULT_POLICIES_PATH)
        profiles = load_profiles(DEFAULT_PROFILES_PATH)
        if book is None or profiles is None:
            pytest.skip("load_policies / load_profiles (урок 5.4) ещё не реализованы")
        # Экспериментальный PolicyRouter: оценка ячейки «регламент + справка» вместо оценки класса (урок 7.2)
        medium = dict(profiles["medium"])
        medium["small-local"] = replace(medium["small-local"], quality=0.927)
        profiles = {**profiles, "medium": medium}

        experiment = make_experiment(share=1.0, control_model=CONTROL, treatment_model="strong-default")
        base = StubRouter(medium_decision())
        policy = PolicyRouter(
            base, book, profiles,
            tier_of=make_tier_of(book),
            needs_of=lambda request, decision: RequestNeeds(personal_data=True),
        )
        if policy.substitute(req("u1"), medium_decision(), "strong-default", "probe") is None:
            pytest.skip("PolicyRouter (урок 5.4) ещё не реализован")
        router = CanaryRouter(base, [experiment], policy, tier_of=make_tier_of(book), intent_of=lambda text: "procedure")
        d = router.route(req("u1"))
        assert d.model == CONTROL                           # strong с ПДн не допущен
        assert experiment_arm(d) == ("cell_small", ARM_REJECTED)
