import json
from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest

from app.evaluation.cases import CaseResult, EvalCase, EvalRun, MetricScore, SystemVersion
from app.evaluation.regression import RegressionConfig
from app.evaluation.release_gate import (
    ATTR_INDEX_VERSION,
    ATTR_SYSTEM_FINGERPRINT,
    CHANGE_INDEX,
    CHANGE_MODEL,
    CHANGE_PARAMS,
    CHANGE_PROMPT,
    CHECK_APPROVAL,
    CHECK_HALLUCINATION,
    CHECK_JUDGE,
    CHECK_MODEL_PINNED,
    CHECK_PROMPT_REGISTERED,
    CHECK_REGRESSION,
    CHECK_VERSIONS,
    DECISION_APPROVED,
    DECISION_PENDING,
    DECISION_REJECTED,
    EVENT_CANARY_START,
    EVENT_FULL,
    EVENT_PROMOTE,
    EVENT_ROLLBACK,
    AliasError,
    AliasPolicy,
    Evidence,
    GateConfig,
    GateRejectedError,
    HashMismatchError,
    ImmutableVersionError,
    InMemoryApprovals,
    IntegrityError,
    ModelConfig,
    ModelRegistry,
    PipelineApprovals,
    PromptRegistry,
    PromptVersion,
    RegistryError,
    ReleaseCandidate,
    ReleaseGate,
    ReleaseLog,
    ReleaseLogError,
    UnknownVersionError,
    build_rollout_plan,
    build_system_version,
    changed_components,
    content_hash,
    parse_ref,
    release,
    trace_attributes,
    uses_judge_metrics,
)
from app.observability.tracing import ATTR_PROMPT_NAME, ATTR_PROMPT_VERSION, ATTR_REQUEST_MODEL
from app.routing.experiments import CANARY_STAGES, KIND_CANARY

MODEL_OLD = "support-llm-2025-06-01"
MODEL_NEW = "support-llm-2025-09-15"
PROMPT_V1 = "Ты ассистент поддержки.\nОтвечай по регламенту и называй источник."
PROMPT_V2 = "Ты ассистент поддержки.\nОтвечай по регламенту, называй источник и не придумывай сроки."


class Clock:
    def __init__(self, start: float = 1000.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> float:
        self.t += seconds
        return self.t


@dataclass(frozen=True)
class FakeAdmission:
    admitted: bool
    judge_label: str = "judge-a@r1"


@dataclass(frozen=True)
class FakeGateResult:
    passed: bool
    reasons: tuple[str, ...] = ()


class FakeStarter:
    def __init__(self, fail: bool = False) -> None:
        self.plans = []
        self.fail = fail

    def start(self, plan):
        if self.fail:
            raise RuntimeError("canary backend down")
        self.plans.append(plan)
        return f"rollout-{len(self.plans)}"


# ---------- мир: реестры, системы, прогоны ----------


def make_world():
    clock = Clock()
    prompts = PromptRegistry(clock=clock)
    models = ModelRegistry(clock=clock)
    p1 = prompts.publish("support-answer", "v1", PROMPT_V1, author="ilya", changelog="первая версия")
    p2 = prompts.publish("support-answer", "v2", PROMPT_V2, author="ilya", changelog="запрет выдуманных сроков")
    m1 = models.register("support-llm", "m1", MODEL_OLD, author="ilya", changelog="фиксация", params={"temperature": 0.0})
    m2 = models.register("support-llm", "m2", MODEL_NEW, author="ilya", changelog="обновление", params={"temperature": 0.0})
    return SimpleNamespace(clock=clock, prompts=prompts, models=models, p1=p1, p2=p2, m1=m1, m2=m2)


def make_cases(n: int = 60) -> list[EvalCase]:
    return [EvalCase(case_id=f"c{i:03d}", input=f"вопрос {i}") for i in range(n)]


def make_run(run_id: str, system: SystemVersion, cases, failing=(), *, dataset="ds-v1", judge=False) -> EvalRun:
    results = []
    for c in cases:
        ok = c.case_id not in failing
        scores = [MetricScore("keyword", 1.0 if ok else 0.0, passed=ok)]
        if judge:
            scores.append(MetricScore("judge/overall", 0.9 if ok else 0.2, passed=ok))
        results.append(CaseResult(case_id=c.case_id, output="ответ", scores=tuple(scores)))
    return EvalRun(run_id=run_id, system=system, dataset_version=dataset, results=tuple(results))


GATE_CONFIG = GateConfig(regression=RegressionConfig(critical_slices={}))


def prompt_candidate(w, **kwargs) -> ReleaseCandidate:
    before = build_system_version(w.p1, w.m1, index_version="idx-1")
    after = build_system_version(w.p2, w.m1, index_version="idx-1")
    return ReleaseCandidate("cand-1", before, after, author="ilya", **kwargs)


def make_evidence(candidate, cases=None, *, failing=(), **kwargs) -> Evidence:
    cases = cases if cases is not None else make_cases()
    judge = kwargs.get("judge_metrics", False)
    extra = {k: v for k, v in kwargs.items() if k != "judge_metrics"}
    return Evidence(
        baseline_run=make_run("base", candidate.before, cases, judge=judge),
        candidate_run=make_run("cand", candidate.after, cases, failing=failing, judge=judge),
        cases=cases,
        **extra,
    )


def make_gate(w=None, approvals=None, **kwargs) -> ReleaseGate:
    return ReleaseGate(approvals, config=kwargs.pop("config", GATE_CONFIG), prompts=kwargs.pop("prompts", None), **kwargs)


def approved_decision(w=None):
    w = w or make_world()
    candidate = prompt_candidate(w)
    approvals = InMemoryApprovals()
    approvals.approve("cand-1", "olga")
    decision = make_gate(w, approvals).evaluate(candidate, make_evidence(candidate))
    assert decision.approved, decision.render()
    return w, candidate, decision


# ======================= Упражнение 1: реестры версий =======================


@pytest.mark.unit
class TestContentHash:
    def test_length_and_stability(self):
        h = content_hash(PROMPT_V1)
        assert len(h) == 12 and h == content_hash(PROMPT_V1)
        assert all(ch in "0123456789abcdef" for ch in h)

    def test_ignores_line_endings_and_trailing_whitespace(self):
        windows = PROMPT_V1.replace("\n", "\r\n") + "\r\n\r\n"
        spaced = PROMPT_V1.replace("\n", "   \n")
        assert content_hash(windows) == content_hash(PROMPT_V1)
        assert content_hash(spaced) == content_hash(PROMPT_V1)
        assert content_hash("\n\n" + PROMPT_V1 + "\n") == content_hash(PROMPT_V1)

    def test_changes_when_content_changes(self):
        assert content_hash(PROMPT_V1) != content_hash(PROMPT_V2)
        assert content_hash("a  b") != content_hash("a b")
        assert content_hash("  a") != content_hash("a")

    @pytest.mark.parametrize("bad", ["", "   \n ", None, 5])
    def test_empty_or_non_string(self, bad):
        with pytest.raises(ValueError):
            content_hash(bad)


@pytest.mark.unit
class TestParseRef:
    def test_with_and_without_hash(self):
        assert parse_ref("support-answer@v2#ABCDEF123456") == ("support-answer", "v2", "abcdef123456")
        assert parse_ref("support-answer@v2") == ("support-answer", "v2", "")

    @pytest.mark.parametrize("bad", ["", "support-answer", "a@", "@v1", "a@v1#", "a b@v1", "a@v1#xyz", None, "a@@v1"])
    def test_malformed(self, bad):
        with pytest.raises(ValueError):
            parse_ref(bad)


@pytest.mark.unit
class TestPromptVersion:
    def make(self, **kw):
        base = dict(name="support-answer", version="v1", text=PROMPT_V1, author="ilya", changelog="первая версия")
        base.update(kw)
        return PromptVersion(**base)

    def test_hash_and_ref(self):
        p = self.make()
        assert p.content_hash == content_hash(PROMPT_V1)
        assert p.ref == f"support-answer@v1#{p.content_hash}"

    def test_frozen(self):
        p = self.make()
        with pytest.raises(Exception):
            p.text = "другой"

    @pytest.mark.parametrize("field", ["name", "version", "text", "author", "changelog"])
    def test_required_fields(self, field):
        with pytest.raises(ValueError):
            self.make(**{field: "  "})

    @pytest.mark.parametrize("name,version", [("a@b", "v1"), ("a", "v#1"), ("a b", "v1"), ("a", "v 1")])
    def test_forbidden_characters(self, name, version):
        with pytest.raises(ValueError):
            self.make(name=name, version=version)

    def test_tampered_hash_detected(self):
        good = self.make()
        with pytest.raises(IntegrityError):
            self.make(text=PROMPT_V2, content_hash=good.content_hash)
        assert self.make(content_hash=good.content_hash) == good


@pytest.mark.unit
class TestModelConfig:
    def make(self, **kw):
        base = dict(name="support-llm", version="m1", model=MODEL_OLD, author="ilya", changelog="фиксация",
                    params={"temperature": 0.0, "max_tokens": 600})
        base.update(kw)
        return ModelConfig(**base)

    def test_hash_ignores_key_order_and_metadata(self):
        a = self.make()
        b = self.make(params={"max_tokens": 600, "temperature": 0.0}, version="m9", author="olga")
        assert a.content_hash == b.content_hash and len(a.content_hash) == 12

    def test_hash_depends_on_model_and_params(self):
        a = self.make()
        assert a.content_hash != self.make(model=MODEL_NEW).content_hash
        assert a.content_hash != self.make(params={"temperature": 0.3, "max_tokens": 600}).content_hash

    def test_params_are_copied_and_read_only(self):
        source = {"temperature": 0.0}
        cfg = self.make(params=source)
        source["temperature"] = 1.0
        assert cfg.params["temperature"] == 0.0
        with pytest.raises(TypeError):
            cfg.params["temperature"] = 0.5

    def test_validation(self):
        with pytest.raises(ValueError):
            self.make(params=["temperature"])
        with pytest.raises(ValueError):
            self.make(params={"stop": {1, 2}})
        with pytest.raises(ValueError):
            self.make(model=" ")
        with pytest.raises(ValueError):
            self.make(changelog="")
        with pytest.raises(IntegrityError):
            self.make(content_hash="000000000000")

    def test_ref(self):
        cfg = self.make()
        assert cfg.ref == f"support-llm@m1#{cfg.content_hash}"


@pytest.mark.unit
class TestAliasPolicy:
    @pytest.mark.parametrize(
        "model,alias",
        [
            ("gpt-4o", True),
            ("gpt-4.1", True),
            ("support-llm", True),
            ("support-llm-latest", True),
            ("Support-LLM-Default", True),
            ("support-llm-2025-06-01-latest", True),
            ("gpt-4o-2024-08-06", False),
            ("claude-sonnet-4-20250514", False),
            ("support-llm-2025-09-15", False),
            ("internal-model@3fa9c21d", False),
            ("internal-model-v2.1", False),
            ("local/qwen-72b@v3", False),
        ],
    )
    def test_default_rules(self, model, alias):
        assert AliasPolicy().is_alias(model) is alias

    def test_explicit_exceptions(self):
        policy = AliasPolicy(allowed_aliases=frozenset({"onprem-llm"}))
        assert policy.is_alias("onprem-llm") is False
        assert policy.is_alias("other-llm") is True

    def test_custom_patterns(self):
        policy = AliasPolicy(pinned_patterns=(r"-r\d+$",))
        assert policy.is_alias("model-r12") is False
        assert policy.is_alias("model-2025-01-01") is True

    @pytest.mark.parametrize("bad", ["", "  ", None])
    def test_empty(self, bad):
        with pytest.raises(ValueError):
            AliasPolicy().is_alias(bad)


@pytest.mark.unit
class TestPromptRegistry:
    def test_publish_and_get(self):
        w = make_world()
        assert w.prompts.versions("support-answer") == ("v1", "v2")
        assert w.prompts.latest("support-answer") is w.p2
        assert w.prompts.get("support-answer", "v1") is w.p1
        assert w.p1.created_at == 1000.0 and w.p1.author == "ilya"
        assert w.prompts.names() == ("support-answer",)

    def test_republish_same_content_is_idempotent(self):
        w = make_world()
        w.clock.advance(50)
        again = w.prompts.publish("support-answer", "v1", PROMPT_V1.replace("\n", "\r\n"), author="olga", changelog="повтор")
        assert again is w.p1
        assert w.prompts.versions("support-answer") == ("v1", "v2")

    def test_published_version_is_immutable(self):
        w = make_world()
        with pytest.raises(ImmutableVersionError):
            w.prompts.publish("support-answer", "v1", PROMPT_V2, author="ilya", changelog="правка задним числом")
        assert w.prompts.get("support-answer", "v1").text == PROMPT_V1
        assert w.prompts.versions("support-answer") == ("v1", "v2")

    def test_empty_release_rejected(self):
        w = make_world()
        with pytest.raises(RegistryError):
            w.prompts.publish("support-answer", "v3", PROMPT_V2, author="ilya", changelog="номер поднял, текст нет")
        assert w.prompts.versions("support-answer") == ("v1", "v2")

    def test_rollback_as_new_version_is_allowed(self):
        w = make_world()
        v3 = w.prompts.publish("support-answer", "v3", PROMPT_V1, author="ilya", changelog="откат на текст v1")
        assert v3.content_hash == w.p1.content_hash and w.prompts.latest("support-answer") is v3

    def test_validation_errors_leave_registry_unchanged(self):
        w = make_world()
        with pytest.raises(ValueError):
            w.prompts.publish("support-answer", "v4", "текст", author="", changelog="x")
        assert w.prompts.versions("support-answer") == ("v1", "v2")

    def test_unknown(self):
        w = make_world()
        with pytest.raises(UnknownVersionError, match="support-answer@v9"):
            w.prompts.get("support-answer", "v9")
        with pytest.raises(UnknownVersionError):
            w.prompts.get("nope", "v1")
        with pytest.raises(UnknownVersionError):
            w.prompts.latest("nope")
        assert w.prompts.versions("nope") == ()

    def test_get_with_expected_hash(self):
        w = make_world()
        assert w.prompts.get("support-answer", "v1", expected_hash=w.p1.content_hash) is w.p1
        assert w.prompts.get("support-answer", "v1", expected_hash=w.p1.content_hash[:8].upper()) is w.p1
        with pytest.raises(HashMismatchError):
            w.prompts.get("support-answer", "v1", expected_hash=w.p2.content_hash)
        with pytest.raises(ValueError):
            w.prompts.get("support-answer", "v1", expected_hash="ab")

    def test_by_hash(self):
        w = make_world()
        assert w.prompts.by_hash("support-answer", w.p2.content_hash[:6]) == (w.p2,)
        assert w.prompts.by_hash("support-answer", "ffffff") == ()
        assert w.prompts.by_hash("nope", w.p2.content_hash) == ()
        with pytest.raises(ValueError):
            w.prompts.by_hash("support-answer", "abc")

    def test_by_hash_returns_all_versions_with_same_text(self):
        w = make_world()
        v3 = w.prompts.publish("support-answer", "v3", PROMPT_V1, author="ilya", changelog="откат")
        assert w.prompts.by_hash("support-answer", w.p1.content_hash) == (w.p1, v3)

    def test_resolve(self):
        w = make_world()
        assert w.prompts.resolve(w.p1.ref) is w.p1
        assert w.prompts.resolve("support-answer@v2") is w.p2
        with pytest.raises(HashMismatchError):
            w.prompts.resolve(f"support-answer@v2#{w.p1.content_hash}")
        with pytest.raises(UnknownVersionError):
            w.prompts.resolve("support-answer@v7")
        with pytest.raises(ValueError):
            w.prompts.resolve("support-answer")


@pytest.mark.unit
class TestModelRegistry:
    def test_alias_rejected(self):
        w = make_world()
        with pytest.raises(AliasError, match="support-llm"):
            w.models.register("support-llm", "m3", "support-llm", author="ilya", changelog="по алиасу")
        assert w.models.versions("support-llm") == ("m1", "m2")

    def test_pinned_registered_with_params(self):
        w = make_world()
        assert w.m2.model == MODEL_NEW and w.m2.params == {"temperature": 0.0}
        assert w.models.resolve(w.m2.ref) is w.m2
        assert w.models.latest("support-llm") is w.m2

    def test_params_default_to_empty(self):
        w = make_world()
        cfg = w.models.register("summarizer", "m1", "summ-llm-2025-01-10", author="ilya", changelog="новая")
        assert dict(cfg.params) == {}

    def test_immutability_of_config(self):
        w = make_world()
        with pytest.raises(ImmutableVersionError):
            w.models.register("support-llm", "m1", MODEL_OLD, author="ilya", changelog="правка", params={"temperature": 0.7})
        again = w.models.register("support-llm", "m1", MODEL_OLD, author="ilya", changelog="повтор", params={"temperature": 0.0})
        assert again is w.m1

    def test_custom_policy(self):
        models = ModelRegistry(AliasPolicy(allowed_aliases=frozenset({"onprem-llm"})))
        assert models.register("onprem", "m1", "onprem-llm", author="a", changelog="c").model == "onprem-llm"


@pytest.mark.unit
class TestSystemVersionLinks:
    def test_build_system_version(self):
        w = make_world()
        system = build_system_version(w.p2, w.m1, index_version="idx-7")
        assert system.prompt_version == w.p2.ref
        assert system.model == MODEL_OLD and system.index_version == "idx-7"
        assert dict(system.config) == {"temperature": 0.0}

    def test_prompt_edit_changes_fingerprint_even_with_same_version_number(self):
        w = make_world()
        other = PromptRegistry().publish("support-answer", "v2", PROMPT_V2 + " Не обещай возврат.", author="o", changelog="x")
        a = build_system_version(w.p2, w.m1)
        b = build_system_version(other, w.m1)
        assert a.fingerprint() != b.fingerprint()

    def test_changed_components(self):
        w = make_world()
        base = build_system_version(w.p1, w.m1, index_version="idx-1")
        assert changed_components(base, base) == ()
        assert changed_components(base, build_system_version(w.p2, w.m1, index_version="idx-1")) == (CHANGE_PROMPT,)
        assert changed_components(base, build_system_version(w.p1, w.m2, index_version="idx-1")) == (CHANGE_MODEL,)
        assert changed_components(base, build_system_version(w.p1, w.m1, index_version="idx-2")) == (CHANGE_INDEX,)
        hotter = SystemVersion(base.prompt_version, base.model, base.index_version, {"temperature": 0.7})
        assert changed_components(base, hotter) == (CHANGE_PARAMS,)
        everything = SystemVersion(w.p2.ref, MODEL_NEW, "idx-2", {"temperature": 0.7})
        assert changed_components(base, everything) == (CHANGE_PROMPT, CHANGE_MODEL, CHANGE_PARAMS, CHANGE_INDEX)

    def test_params_key_order_is_not_a_change(self):
        a = SystemVersion("p@v1#aaaaaa111111", MODEL_OLD, "", {"a": 1, "b": 2})
        b = SystemVersion("p@v1#aaaaaa111111", MODEL_OLD, "", {"b": 2, "a": 1})
        assert changed_components(a, b) == ()

    def test_trace_attributes_for_registry_prompt(self):
        w = make_world()
        system = build_system_version(w.p2, w.m1, index_version="idx-7")
        attrs = trace_attributes(system)
        assert attrs[ATTR_PROMPT_NAME] == "support-answer"
        assert attrs[ATTR_PROMPT_VERSION] == f"v2#{w.p2.content_hash}"
        assert attrs[ATTR_REQUEST_MODEL] == MODEL_OLD
        assert attrs[ATTR_INDEX_VERSION] == "idx-7"
        assert attrs[ATTR_SYSTEM_FINGERPRINT] == system.fingerprint()

    def test_trace_attributes_for_plain_version_and_no_index(self):
        attrs = trace_attributes(SystemVersion("v12", MODEL_OLD))
        assert attrs[ATTR_PROMPT_VERSION] == "v12"
        assert ATTR_PROMPT_NAME not in attrs and ATTR_INDEX_VERSION not in attrs

    def test_trace_attributes_ref_without_hash(self):
        attrs = trace_attributes(SystemVersion("support-answer@v3", MODEL_OLD))
        assert attrs[ATTR_PROMPT_NAME] == "support-answer" and attrs[ATTR_PROMPT_VERSION] == "v3"


# ======================= Упражнение 2: gate, rollout, журнал =======================


@pytest.mark.unit
class TestCandidateAndConfig:
    def test_changes_and_validation(self):
        w = make_world()
        c = prompt_candidate(w, description="запрет выдуманных сроков")
        assert c.changes == (CHANGE_PROMPT,)
        with pytest.raises(ValueError):
            ReleaseCandidate("c", c.before, c.before, author="ilya")
        with pytest.raises(ValueError):
            ReleaseCandidate("", c.before, c.after, author="ilya")
        with pytest.raises(ValueError):
            ReleaseCandidate("c", c.before, c.after, author=" ")

    def test_gate_config_validation(self):
        assert GateConfig().required_approvals == 1
        for bad in (0, -1, True, 1.5):
            with pytest.raises(ValueError):
                GateConfig(required_approvals=bad)
        with pytest.raises(ValueError):
            GateConfig(judge_prefix="")

    def test_uses_judge_metrics(self):
        s = SystemVersion("v1", MODEL_OLD)
        cases = make_cases(3)
        assert uses_judge_metrics(make_run("r", s, cases)) is False
        assert uses_judge_metrics(make_run("r", s, cases, judge=True)) is True
        assert uses_judge_metrics(make_run("r", s, cases, judge=True), "llm/") is False
        assert uses_judge_metrics(EvalRun("r", s, "ds")) is False


@pytest.mark.unit
class TestApprovals:
    def test_in_memory(self):
        approvals = InMemoryApprovals()
        assert tuple(approvals.approved_by("c1")) == ()
        approvals.approve("c1", "olga")
        approvals.approve("c1", "olga")
        approvals.approve("c1", "pavel")
        assert set(approvals.approved_by("c1")) == {"olga", "pavel"}
        approvals.revoke("c1", "olga")
        approvals.revoke("c1", "nobody")
        approvals.revoke("c2", "olga")
        assert set(approvals.approved_by("c1")) == {"pavel"}

    def test_in_memory_result_is_a_copy_and_validates(self):
        approvals = InMemoryApprovals()
        approvals.approve("c1", "olga")
        got = approvals.approved_by("c1")
        try:
            got.add("hacker")
        except AttributeError:
            pass
        assert set(approvals.approved_by("c1")) == {"olga"}
        with pytest.raises(ValueError):
            approvals.approve("", "olga")
        with pytest.raises(ValueError):
            approvals.approve("c1", " ")

    def test_pipeline_adapter(self):
        from app.hitl.approval import DECISION_APPROVE, DECISION_REJECT, STATUS_APPROVED, STATUS_PENDING

        class FakePipeline:
            def __init__(self):
                self.statuses = {"r1": STATUS_APPROVED, "r2": STATUS_PENDING}
                self.decisions = {
                    "r1": [
                        SimpleNamespace(approver_id="olga", decision=DECISION_APPROVE),
                        SimpleNamespace(approver_id="boris", decision=DECISION_REJECT),
                        SimpleNamespace(approver_id="pavel", decision=DECISION_APPROVE),
                        SimpleNamespace(approver_id="olga", decision=DECISION_APPROVE),
                    ],
                    "r2": [SimpleNamespace(approver_id="olga", decision=DECISION_APPROVE)],
                }

            def status(self, request_id):
                return self.statuses[request_id]

            def explain(self, request_id):
                return SimpleNamespace(decisions=self.decisions[request_id])

        source = PipelineApprovals(FakePipeline(), {"c1": "r1", "c2": "r2"})
        assert tuple(source.approved_by("c1")) == ("olga", "pavel")
        assert tuple(source.approved_by("c2")) == ()          # запрос ещё не одобрен целиком
        assert tuple(source.approved_by("c3")) == ()          # запроса нет


@pytest.mark.unit
class TestGateDecisions:
    def test_approved_when_everything_passes(self):
        w = make_world()
        c = prompt_candidate(w)
        approvals = InMemoryApprovals()
        approvals.approve("cand-1", "olga")
        d = make_gate(w, approvals, prompts=w.prompts).evaluate(c, make_evidence(c))
        assert d.status == DECISION_APPROVED and d.approved and d.reasons == () and d.failed == ()
        assert d.regression is not None and d.regression.passed
        assert d.check(CHECK_PROMPT_REGISTERED).skipped is False
        assert d.check(CHECK_JUDGE).skipped and d.check(CHECK_HALLUCINATION).skipped
        assert [c.name for c in d.checks] == [CHECK_VERSIONS, CHECK_MODEL_PINNED, CHECK_PROMPT_REGISTERED,
                                              CHECK_REGRESSION, CHECK_JUDGE, CHECK_HALLUCINATION, CHECK_APPROVAL]

    def test_pending_without_approval(self):
        w = make_world()
        c = prompt_candidate(w)
        d = make_gate(w, InMemoryApprovals()).evaluate(c, make_evidence(c))
        assert d.status == DECISION_PENDING and not d.approved
        assert [x.name for x in d.failed] == [CHECK_APPROVAL]
        assert "одобрений 0 из 1" in d.check(CHECK_APPROVAL).detail
        assert d.reasons[0].startswith(f"{CHECK_APPROVAL}: ")
        assert make_gate(w, None).evaluate(c, make_evidence(c)).status == DECISION_PENDING

    def test_author_cannot_approve_own_change(self):
        w = make_world()
        c = prompt_candidate(w)
        approvals = InMemoryApprovals()
        approvals.approve("cand-1", "ilya")
        d = make_gate(w, approvals).evaluate(c, make_evidence(c))
        assert d.status == DECISION_PENDING
        assert "голос автора не считается" in d.check(CHECK_APPROVAL).detail
        allowed = make_gate(w, approvals, config=GateConfig(regression=GATE_CONFIG.regression, allow_self_approval=True))
        assert allowed.evaluate(c, make_evidence(c)).approved

    def test_required_approvals_count(self):
        w = make_world()
        c = prompt_candidate(w)
        approvals = InMemoryApprovals()
        gate = make_gate(w, approvals, config=GateConfig(regression=GATE_CONFIG.regression, required_approvals=2))
        approvals.approve("cand-1", "olga")
        assert gate.evaluate(c, make_evidence(c)).status == DECISION_PENDING
        approvals.approve("cand-1", "pavel")
        assert gate.evaluate(c, make_evidence(c)).approved

    def test_rejected_on_regression_even_with_approval(self):
        w = make_world()
        c = prompt_candidate(w)
        approvals = InMemoryApprovals()
        approvals.approve("cand-1", "olga")
        failing = {f"c{i:03d}" for i in range(15)}
        d = make_gate(w, approvals).evaluate(c, make_evidence(c, failing=failing))
        assert d.status == DECISION_REJECTED
        assert d.check(CHECK_REGRESSION).passed is False and d.check(CHECK_REGRESSION).detail
        assert d.regression is not None and not d.regression.passed
        assert d.check(CHECK_APPROVAL).passed

    def test_alias_model_rejected(self):
        w = make_world()
        before = SystemVersion(w.p1.ref, MODEL_OLD, "idx-1", {"temperature": 0.0})
        after = SystemVersion(w.p2.ref, "support-llm", "idx-1", {"temperature": 0.0})
        c = ReleaseCandidate("cand-alias", before, after, author="ilya")
        d = make_gate(w, InMemoryApprovals()).evaluate(c, make_evidence(c))
        assert d.status == DECISION_REJECTED
        check = d.check(CHECK_MODEL_PINNED)
        assert check.passed is False and "support-llm" in check.detail and "алиас" in check.detail

    def test_alias_check_can_be_disabled_and_policy_customised(self):
        w = make_world()
        before = SystemVersion(w.p1.ref, MODEL_OLD)
        after = SystemVersion(w.p2.ref, "onprem-llm")
        c = ReleaseCandidate("c", before, after, author="ilya")
        off = make_gate(w, config=GateConfig(regression=GATE_CONFIG.regression, enforce_pinned_model=False))
        assert off.evaluate(c, make_evidence(c)).check(CHECK_MODEL_PINNED).skipped
        policy = make_gate(w, alias_policy=AliasPolicy(allowed_aliases=frozenset({"onprem-llm"})))
        assert policy.evaluate(c, make_evidence(c)).check(CHECK_MODEL_PINNED).passed

    def test_evidence_must_match_candidate_versions(self):
        w = make_world()
        c = prompt_candidate(w)
        cases = make_cases()
        stale_baseline = make_run("base", SystemVersion(w.p1.ref, MODEL_OLD, "idx-OLD", {"temperature": 0.0}), cases)
        ev = Evidence(stale_baseline, make_run("cand", c.after, cases), cases)
        d = make_gate(w, InMemoryApprovals()).evaluate(c, ev)
        assert d.status == DECISION_REJECTED
        assert "baseline" in d.check(CHECK_VERSIONS).detail and "candidate" not in d.check(CHECK_VERSIONS).detail
        wrong_candidate = Evidence(make_run("base", c.before, cases), make_run("cand", c.before, cases), cases)
        d2 = make_gate(w, InMemoryApprovals()).evaluate(c, wrong_candidate)
        assert d2.check(CHECK_VERSIONS).passed is False and "candidate" in d2.check(CHECK_VERSIONS).detail

    def test_dataset_version_mismatch_rejected(self):
        w = make_world()
        c = prompt_candidate(w)
        cases = make_cases()
        ev = Evidence(make_run("base", c.before, cases, dataset="ds-v1"), make_run("cand", c.after, cases, dataset="ds-v2"), cases)
        d = make_gate(w, InMemoryApprovals()).evaluate(c, ev)
        assert d.status == DECISION_REJECTED and d.check(CHECK_REGRESSION).passed is False
        assert d.check(CHECK_VERSIONS).passed

    def test_all_failures_are_reported_at_once(self):
        w = make_world()
        before = SystemVersion(w.p1.ref, MODEL_OLD, "idx-1", {"temperature": 0.0})
        after = SystemVersion(w.p2.ref, "support-llm", "idx-1", {"temperature": 0.0})
        c = ReleaseCandidate("cand-bad", before, after, author="ilya")
        failing = {f"c{i:03d}" for i in range(20)}
        d = make_gate(w, InMemoryApprovals()).evaluate(c, make_evidence(c, failing=failing))
        names = {x.name for x in d.failed}
        assert {CHECK_MODEL_PINNED, CHECK_REGRESSION, CHECK_APPROVAL} <= names
        assert len(d.reasons) == len(d.failed)
        assert "FAIL" in d.render() and "cand-bad" in d.render()

    def test_gate_does_not_change_inputs(self):
        w = make_world()
        c = prompt_candidate(w)
        ev = make_evidence(c)
        before_cases = list(ev.cases)
        make_gate(w, InMemoryApprovals()).evaluate(c, ev)
        assert list(ev.cases) == before_cases and len(ev.baseline_run.results) == 60


@pytest.mark.unit
class TestGatePrompt:
    def test_unregistered_prompt_rejected(self):
        w = make_world()
        stranger = PromptRegistry().publish("support-answer", "v2", PROMPT_V2 + " Не обещай возврат.", author="o", changelog="x")
        c = ReleaseCandidate("c", build_system_version(w.p1, w.m1), build_system_version(stranger, w.m1), author="ilya")
        d = make_gate(w, InMemoryApprovals(), prompts=w.prompts).evaluate(c, make_evidence(c))
        assert d.status == DECISION_REJECTED
        assert d.check(CHECK_PROMPT_REGISTERED).passed is False
        assert "support-answer@v2" in d.check(CHECK_PROMPT_REGISTERED).detail

    def test_unknown_version_rejected(self):
        w = make_world()
        before = build_system_version(w.p1, w.m1)
        after = SystemVersion("support-answer@v9#abcdef123456", MODEL_OLD, "", {"temperature": 0.0})
        c = ReleaseCandidate("c", before, after, author="ilya")
        d = make_gate(w, InMemoryApprovals(), prompts=w.prompts).evaluate(c, make_evidence(c))
        assert d.check(CHECK_PROMPT_REGISTERED).passed is False

    def test_reference_without_hash_rejected(self):
        w = make_world()
        before = build_system_version(w.p1, w.m1)
        after = SystemVersion("support-answer@v2", MODEL_OLD, "", {"temperature": 0.0})
        c = ReleaseCandidate("c", before, after, author="ilya")
        d = make_gate(w, InMemoryApprovals(), prompts=w.prompts).evaluate(c, make_evidence(c))
        check = d.check(CHECK_PROMPT_REGISTERED)
        assert check.passed is False and "хэш" in check.detail

    def test_not_checked_without_registry_or_prompt_change(self):
        w = make_world()
        c = prompt_candidate(w)
        assert make_gate(w).evaluate(c, make_evidence(c)).check(CHECK_PROMPT_REGISTERED).skipped
        model_only = ReleaseCandidate("c", build_system_version(w.p1, w.m1), build_system_version(w.p1, w.m2), author="ilya")
        d = make_gate(w, prompts=w.prompts).evaluate(model_only, make_evidence(model_only))
        assert d.check(CHECK_PROMPT_REGISTERED).skipped


@pytest.mark.unit
class TestGateJudgeAndHallucination:
    def test_judge_not_needed_without_judge_metrics(self):
        w = make_world()
        c = prompt_candidate(w)
        d = make_gate(w).evaluate(c, make_evidence(c, judge=FakeAdmission(False)))
        assert d.check(CHECK_JUDGE).skipped and d.check(CHECK_JUDGE).passed

    def test_judge_metrics_without_admission_rejected(self):
        w = make_world()
        c = prompt_candidate(w)
        d = make_gate(w).evaluate(c, make_evidence(c, judge_metrics=True))
        assert d.status == DECISION_REJECTED and d.check(CHECK_JUDGE).passed is False

    def test_not_admitted_judge_rejected(self):
        w = make_world()
        c = prompt_candidate(w)
        d = make_gate(w).evaluate(c, make_evidence(c, judge_metrics=True, judge=FakeAdmission(False, "judge-a@r1")))
        assert d.check(CHECK_JUDGE).passed is False and "judge-a@r1" in d.check(CHECK_JUDGE).detail

    def test_admitted_judge_passes(self):
        w = make_world()
        c = prompt_candidate(w)
        ev = make_evidence(c, judge_metrics=True, judge=FakeAdmission(True), active_judge_label="judge-a@r1")
        d = make_gate(w).evaluate(c, ev)
        assert d.check(CHECK_JUDGE).passed and not d.check(CHECK_JUDGE).skipped

    def test_admission_for_other_judge_version_rejected(self):
        w = make_world()
        c = prompt_candidate(w)
        ev = make_evidence(c, judge_metrics=True, judge=FakeAdmission(True, "judge-a@r1"), active_judge_label="judge-a@r2")
        check = make_gate(w).evaluate(c, ev).check(CHECK_JUDGE)
        assert check.passed is False and "judge-a@r1" in check.detail and "judge-a@r2" in check.detail

    def test_custom_judge_prefix(self):
        w = make_world()
        c = prompt_candidate(w)
        gate = make_gate(w, config=GateConfig(regression=GATE_CONFIG.regression, judge_prefix="llm/"))
        assert gate.evaluate(c, make_evidence(c, judge_metrics=True)).check(CHECK_JUDGE).skipped

    def test_hallucination_optional_by_default(self):
        w = make_world()
        c = prompt_candidate(w)
        assert make_gate(w).evaluate(c, make_evidence(c)).check(CHECK_HALLUCINATION).skipped

    def test_hallucination_required(self):
        w = make_world()
        c = prompt_candidate(w)
        gate = make_gate(w, config=GateConfig(regression=GATE_CONFIG.regression, require_hallucination=True))
        assert gate.evaluate(c, make_evidence(c)).check(CHECK_HALLUCINATION).passed is False
        ok = gate.evaluate(c, make_evidence(c, hallucination=FakeGateResult(True)))
        assert ok.check(CHECK_HALLUCINATION).passed and not ok.check(CHECK_HALLUCINATION).skipped

    def test_hallucination_failure_rejects_with_reasons(self):
        w = make_world()
        c = prompt_candidate(w)
        ev = make_evidence(c, hallucination=FakeGateResult(False, ("rate 5% > 2%", "numeric 3%")))
        d = make_gate(w, InMemoryApprovals()).evaluate(c, ev)
        assert d.status == DECISION_REJECTED
        assert d.check(CHECK_HALLUCINATION).detail == "rate 5% > 2%; numeric 3%"


@pytest.mark.unit
class TestRolloutPlan:
    def test_only_approved_decisions_start_rollout(self):
        w = make_world()
        c = prompt_candidate(w)
        pending = make_gate(w, InMemoryApprovals()).evaluate(c, make_evidence(c))
        with pytest.raises(GateRejectedError, match="pending"):
            build_rollout_plan(c, pending)
        rejected = make_gate(w, InMemoryApprovals()).evaluate(c, make_evidence(c, failing={f"c{i:03d}" for i in range(20)}))
        with pytest.raises(GateRejectedError):
            build_rollout_plan(c, rejected)

    def test_decision_for_other_candidate(self):
        w, c, d = approved_decision()
        other = ReleaseCandidate("cand-2", c.before, c.after, author="ilya")
        with pytest.raises(ValueError):
            build_rollout_plan(other, d)

    def test_prompt_change_uses_variant_labels(self):
        w, c, d = approved_decision()
        plan = build_rollout_plan(c, d)
        exp = plan.experiment
        assert exp.name == "release-cand-1" and exp.salt == "release:cand-1"
        assert exp.control_model == f"{MODEL_OLD}#{c.before.fingerprint()}"
        assert exp.treatment_model == f"{MODEL_OLD}#{c.after.fingerprint()}"
        assert exp.control_model != exp.treatment_model
        assert exp.share == CANARY_STAGES[0] and exp.kind == KIND_CANARY
        assert plan.stages == CANARY_STAGES and plan.changes == (CHANGE_PROMPT,)
        assert plan.control == c.before and plan.treatment == c.after

    def test_model_change_uses_real_model_names(self):
        w = make_world()
        c = ReleaseCandidate("cand-m", build_system_version(w.p1, w.m1), build_system_version(w.p1, w.m2), author="ilya")
        approvals = InMemoryApprovals()
        approvals.approve("cand-m", "olga")
        d = make_gate(w, approvals).evaluate(c, make_evidence(c))
        assert d.approved
        exp = build_rollout_plan(c, d).experiment
        assert (exp.control_model, exp.treatment_model) == (MODEL_OLD, MODEL_NEW)

    def test_custom_and_invalid_stages(self):
        w, c, d = approved_decision()
        assert build_rollout_plan(c, d, stages=(0.1, 1.0)).experiment.share == 0.1
        for bad in ((), (0.5,), (0.5, 0.25, 1.0), (0.0, 1.0), (0.1, 1.5), (0.1, 0.1, 1.0)):
            with pytest.raises(ValueError):
                build_rollout_plan(c, d, stages=bad)


@pytest.mark.unit
class TestReleaseLog:
    def started_log(self):
        w, c, d = approved_decision()
        clock = Clock(5000.0)
        log = ReleaseLog(initial=c.before, clock=clock)
        return c, d, clock, log

    def test_full_flow_and_active_state(self):
        c, d, clock, log = self.started_log()
        starter = FakeStarter()
        r1 = release(c, d, starter=starter, log=log, note="первая ступень")
        assert (r1.seq, r1.event, r1.share, r1.rollout_id, r1.at) == (1, EVENT_CANARY_START, 0.01, "rollout-1", 5000.0)
        assert r1.changes == (CHANGE_PROMPT,) and r1.author == "ilya" and r1.note == "первая ступень"
        clock.advance(3600)
        log.append(EVENT_PROMOTE, c, share=0.25)
        clock.advance(3600)
        log.append(EVENT_FULL, c)
        assert starter.plans[0].candidate_id == "cand-1"
        assert [r.event for r in log.records] == [EVENT_CANARY_START, EVENT_PROMOTE, EVENT_FULL]
        assert [r.share for r in log.records] == [0.01, 0.25, 1.0]

        before_start = log.active_at(4999.0)
        assert before_start.stable == c.before and before_start.canaries == ()
        in_canary = log.active_at(5000.0)
        assert in_canary.stable == c.before and len(in_canary.canaries) == 1 and in_canary.canaries[0].share == 0.01
        assert in_canary.versions == (c.before, c.after)
        mid = log.active_at(5000.0 + 3600)
        assert mid.canaries[0].share == 0.25
        done = log.active_at(5000.0 + 7200)
        assert done.stable == c.after and done.canaries == () and done.versions == (c.after,)

    def test_rollback_restores_stable(self):
        c, d, clock, log = self.started_log()
        release(c, d, starter=FakeStarter(), log=log)
        clock.advance(100)
        rec = log.append(EVENT_ROLLBACK, c, note="жалобы")
        assert rec.share == 0.0
        state = log.active_at(clock())
        assert state.stable == c.before and state.canaries == ()

    def test_changes_between_includes_both_bounds(self):
        c, d, clock, log = self.started_log()
        release(c, d, starter=FakeStarter(), log=log)
        clock.advance(100)
        log.append(EVENT_PROMOTE, c, share=0.05)
        clock.advance(100)
        log.append(EVENT_FULL, c)
        assert [r.event for r in log.changes_between(5000.0, 5100.0)] == [EVENT_CANARY_START, EVENT_PROMOTE]
        assert [r.event for r in log.changes_between(5001.0, 5300.0)] == [EVENT_PROMOTE, EVENT_FULL]
        assert log.changes_between(0.0, 4999.0) == ()
        assert log.changes_between(5100.0, 5100.0)[0].event == EVENT_PROMOTE
        with pytest.raises(ValueError):
            log.changes_between(10.0, 5.0)

    def test_active_without_initial_version(self):
        c, d, clock, _ = self.started_log()
        log = ReleaseLog(clock=clock)
        assert log.active_at(0.0).stable is None and log.active_at(0.0).versions == ()
        log.append(EVENT_CANARY_START, c)
        assert log.active_at(clock()).versions == (c.after,)

    def test_canary_rules(self):
        c, d, clock, log = self.started_log()
        with pytest.raises(ReleaseLogError):
            log.append(EVENT_PROMOTE, c, share=0.5)
        with pytest.raises(ReleaseLogError):
            log.append(EVENT_FULL, c)
        with pytest.raises(ReleaseLogError):
            log.append(EVENT_ROLLBACK, c)
        log.append(EVENT_CANARY_START, c)
        with pytest.raises(ReleaseLogError):
            log.append(EVENT_CANARY_START, c)
        with pytest.raises(ValueError):
            log.append(EVENT_PROMOTE, c, share=0.01)
        with pytest.raises(ValueError):
            log.append(EVENT_PROMOTE, c)
        with pytest.raises(ValueError):
            log.append(EVENT_PROMOTE, c, share=1.2)
        with pytest.raises(ValueError):
            log.append("deploy", c)
        assert len(log.records) == 1

    def test_stale_baseline_is_refused(self):
        w, c, d = approved_decision()
        clock = Clock(5000.0)
        newer = build_system_version(w.p1, w.m2, index_version="idx-1")
        log = ReleaseLog(initial=newer, clock=clock)
        with pytest.raises(ReleaseLogError, match="baseline"):
            log.append(EVENT_CANARY_START, c)
        assert log.records == ()

    def test_clock_going_backwards_is_refused(self):
        c, d, clock, log = self.started_log()
        log.append(EVENT_CANARY_START, c)
        clock.t -= 10
        with pytest.raises(ReleaseLogError):
            log.append(EVENT_PROMOTE, c, share=0.05)
        assert len(log.records) == 1

    def test_check_does_not_modify_log(self):
        c, d, clock, log = self.started_log()
        assert log.check(EVENT_CANARY_START, c) == 0.01
        assert log.check(EVENT_CANARY_START, c, share=0.05) == 0.05
        assert log.records == ()

    def test_records_are_json_serializable(self):
        c, d, clock, log = self.started_log()
        rec = release(c, d, starter=FakeStarter(), log=log)
        data = json.loads(json.dumps(rec.to_dict()))
        assert data["candidate_id"] == "cand-1" and data["changes"] == ["prompt"]
        assert data["after"]["prompt_version"] == c.after.prompt_version


@pytest.mark.unit
class TestRelease:
    def test_rejected_decision_starts_nothing(self):
        w = make_world()
        c = prompt_candidate(w)
        pending = make_gate(w, InMemoryApprovals()).evaluate(c, make_evidence(c))
        starter, log = FakeStarter(), ReleaseLog(c.before, clock=Clock())
        with pytest.raises(GateRejectedError):
            release(c, pending, starter=starter, log=log)
        assert starter.plans == [] and log.records == ()

    def test_starter_failure_leaves_log_empty(self):
        w, c, d = approved_decision()
        log = ReleaseLog(c.before, clock=Clock())
        with pytest.raises(RuntimeError):
            release(c, d, starter=FakeStarter(fail=True), log=log)
        assert log.records == ()

    def test_log_conflict_prevents_start(self):
        w, c, d = approved_decision()
        starter = FakeStarter()
        log = ReleaseLog(build_system_version(w.p1, w.m2, index_version="idx-1"), clock=Clock())
        with pytest.raises(ReleaseLogError):
            release(c, d, starter=starter, log=log)
        assert starter.plans == []

    def test_regression_can_be_tied_to_change(self):
        # Сценарий из истории урока: качество просело в момент t, ищем, что менялось и что было активно.
        w, c, d = approved_decision()
        clock = Clock(10_000.0)
        log = ReleaseLog(c.before, clock=clock)
        release(c, d, starter=FakeStarter(), log=log)
        clock.advance(86_400)
        log.append(EVENT_FULL, c)
        t_alert = clock() + 3600
        suspects = log.changes_between(t_alert - 2 * 86_400, t_alert)
        assert [r.candidate_id for r in suspects] == ["cand-1", "cand-1"]
        assert log.active_at(t_alert).stable == c.after
        assert trace_attributes(log.active_at(t_alert).stable)[ATTR_PROMPT_VERSION].startswith("v2#")


@pytest.mark.integration
class TestWithRealCanaryRouter:
    def test_plan_is_accepted_by_canary_router(self):
        pytest.skip("Нужны CanaryRouter и PolicyRouter курса 5 (урок 7.2): запустите вручную после их реализации")
