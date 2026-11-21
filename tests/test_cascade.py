import json
import logging

import pytest

from app.routing.cascade import (
    DEFAULT_LEVEL_COST_RUB,
    DEFAULT_LEVEL_LATENCY_S,
    DEFAULT_LLM_TIMEOUT_S,
    FIRM_RULE_REASONS,
    LEVEL_CLASSIFIER,
    LEVEL_LLM,
    LEVEL_NONE,
    LEVEL_RULES,
    LOG_PREFIX,
    STEP_ACCEPTED,
    STEP_DECLINED,
    STEP_ERROR,
    CascadeCost,
    CascadeLevel,
    CascadeRouter,
    CascadeStats,
    CascadeTrace,
    LevelOutcome,
    LevelStats,
    LevelStep,
    LLMVerdict,
    PredictionMemo,
    ThresholdChoice,
    break_even_error,
    choose_threshold,
    classifier_level,
    decided_level,
    expected_overhead,
    llm_level,
    make_intent_of,
    parse_llm_verdict,
    rules_level,
)
from app.routing.classifier import Prediction
from app.routing.router import RouteDecision, RouteRequest, Router

SMALL = "small-local"
MID = "mid-domestic"
STRONG = "strong-default"


# ---------------------------------------------------------------- подмены


class FakeClock:
    """Каждый вызов двигает время на step секунд: на уровень приходится ровно step (старт и конец)."""

    def __init__(self, step: float = 0.01) -> None:
        self.now = 0.0
        self.step = step
        self.calls = 0
        self._tick = False

    def __call__(self) -> float:
        # старт уровня — время не двигается, конец — сдвигается на step
        self.calls += 1
        self._tick = not self._tick
        if not self._tick:
            self.now += self.step
        return self.now


def decision(model=SMALL, cls=None, reason="", fallback=None):
    return RouteDecision(model=model, request_class=cls, fallback_model=fallback, reason=reason)


def level(name, outcome=None, threshold=0.0, cost=0.0, latency=0.0, raises=None, calls=None):
    def decide(request):
        if calls is not None:
            calls.append(name)
        if raises is not None:
            raise raises
        return outcome

    return CascadeLevel(name, decide, threshold=threshold, cost_rub=cost, latency_s=latency)


def req(text="вопрос", **kw):
    return RouteRequest(text=text, request_id="req-1", **kw)


def pred(complexity="simple", conf=0.9, top=None, highest=None, sim=0.9, escalated=False, intent=None):
    return Prediction(
        complexity=complexity,
        top_class=top or complexity,
        confidence=conf,
        highest_class=highest or complexity,
        best_similarity=sim,
        escalated=escalated,
        intent=intent,
    )


class FakeClassifier:
    def __init__(self, table=None, default=None, error=None):
        self.table = table or {}
        self.default = default or pred()
        self.error = error
        self.calls = []

    def predict(self, text):
        self.calls.append(text)
        if self.error is not None:
            raise self.error
        return self.table.get(text, self.default)


class FakeRules(Router):
    """Подмена RuleBasedRouter: решения по тексту, как в уроке 3.1."""

    def __init__(self, table):
        self.table = table
        self.default_model = STRONG
        self.calls = 0

    def route(self, request):
        self.calls += 1
        return self.table.get(request.text, decision(SMALL, "simple", "short_plain"))


class FakeLLM:
    def __init__(self, verdict=None, error=None):
        self.verdict = verdict or LLMVerdict("medium", "procedure")
        self.error = error
        self.calls = []

    def classify(self, text, timeout_s):
        self.calls.append((text, timeout_s))
        if self.error is not None:
            raise self.error
        return self.verdict


# ---------------------------------------------------------------- задание 1: ядро каскада


@pytest.mark.unit
class TestLevelTypes:
    def test_outcome_confidence_range(self):
        LevelOutcome(decision(), 0.0)
        LevelOutcome(decision(), 1.0)
        for bad in (-0.1, 1.01):
            with pytest.raises(ValueError):
                LevelOutcome(decision(), bad)

    def test_level_validation(self):
        with pytest.raises(ValueError):
            CascadeLevel("", lambda r: None)
        with pytest.raises(ValueError):
            CascadeLevel("x", lambda r: None, threshold=1.5)
        with pytest.raises(ValueError):
            CascadeLevel("x", lambda r: None, cost_rub=-0.1)
        with pytest.raises(ValueError):
            CascadeLevel("x", lambda r: None, latency_s=-1)
        assert CascadeLevel("x", lambda r: None).threshold == 0.0

    def test_trace_sums_steps(self):
        trace = CascadeTrace(
            decision=decision(),
            level=LEVEL_LLM,
            steps=(
                LevelStep(LEVEL_RULES, STEP_DECLINED, 0.001, 0.0),
                LevelStep(LEVEL_CLASSIFIER, STEP_DECLINED, 0.025, 0.004),
                LevelStep(LEVEL_LLM, STEP_ACCEPTED, 0.6, 0.06),
            ),
        )
        assert trace.elapsed_s == pytest.approx(0.626)
        assert trace.cost_rub == pytest.approx(0.064)


@pytest.mark.unit
class TestCascadeConstruction:
    def test_requires_levels(self):
        with pytest.raises(ValueError):
            CascadeRouter([])

    def test_duplicate_names_rejected(self):
        with pytest.raises(ValueError):
            CascadeRouter([level("a"), level("a")])

    def test_cost_must_not_decrease(self):
        with pytest.raises(ValueError):
            CascadeRouter([level("a", cost=0.06), level("b", cost=0.004)])

    def test_equal_costs_are_allowed(self):
        CascadeRouter([level("a", cost=0.0), level("b", cost=0.0)])

    def test_is_router_with_default_model(self):
        router = CascadeRouter([level("a")], default_model=MID)
        assert isinstance(router, Router)
        assert router.default_model == MID
        assert CascadeRouter([level("a")]).default_model == STRONG


@pytest.mark.unit
class TestCascadeRouting:
    def test_first_confident_level_decides_and_rest_not_called(self):
        calls = []
        rules = level(LEVEL_RULES, LevelOutcome(decision(STRONG, None, "department:legal")), threshold=1.0, calls=calls)
        clf = level(LEVEL_CLASSIFIER, LevelOutcome(decision(SMALL, "simple", "class:simple"), 0.9), 0.75, calls=calls)
        router = CascadeRouter([rules, clf])
        trace = router.route_with_trace(req())
        assert trace.level == LEVEL_RULES
        assert trace.decision.model == STRONG
        assert calls == [LEVEL_RULES]
        assert [s.status for s in trace.steps] == [STEP_ACCEPTED]

    def test_none_passes_to_next_level(self):
        rules = level(LEVEL_RULES, None, threshold=1.0)
        clf = level(LEVEL_CLASSIFIER, LevelOutcome(decision(SMALL, "simple", "class:simple"), 0.9), 0.75)
        trace = CascadeRouter([rules, clf]).route_with_trace(req())
        assert trace.level == LEVEL_CLASSIFIER
        assert [s.status for s in trace.steps] == [STEP_DECLINED, STEP_ACCEPTED]
        assert trace.fallback is False

    def test_low_confidence_passes_and_threshold_is_inclusive(self):
        low = level(LEVEL_CLASSIFIER, LevelOutcome(decision(SMALL, "simple", "class:simple"), 0.7499), 0.75)
        llm = level(LEVEL_LLM, LevelOutcome(decision(MID, "medium", "llm:medium")), cost=0.06)
        assert CascadeRouter([low, llm]).route_with_trace(req()).level == LEVEL_LLM
        exact = level(LEVEL_CLASSIFIER, LevelOutcome(decision(SMALL, "simple", "class:simple"), 0.75), 0.75)
        assert CascadeRouter([exact, llm]).route_with_trace(req()).level == LEVEL_CLASSIFIER

    def test_reason_starts_with_level_code(self):
        clf = level(LEVEL_CLASSIFIER, LevelOutcome(decision(SMALL, "simple", "class:simple"), 0.9), 0.75)
        result = CascadeRouter([clf]).route(req())
        assert result.reason == "level:classifier;class:simple"
        assert result.model == SMALL and result.request_class == "simple"

    def test_empty_inner_reason_has_no_trailing_semicolon(self):
        result = CascadeRouter([level(LEVEL_RULES, LevelOutcome(decision(STRONG, None, "")))]).route(req())
        assert result.reason == "level:rules"

    def test_other_fields_are_preserved(self):
        d = decision(MID, "medium", "class:medium", fallback=STRONG)
        result = CascadeRouter([level(LEVEL_CLASSIFIER, LevelOutcome(d, 0.9), 0.75)]).route(req())
        assert (result.model, result.request_class, result.fallback_model) == (MID, "medium", STRONG)
        assert d.reason == "class:medium"   # исходное решение уровня не изменено

    def test_intent_comes_from_deciding_outcome(self):
        clf = level(LEVEL_CLASSIFIER, LevelOutcome(decision(SMALL, "simple", "c"), 0.9, intent="procedure"), 0.75)
        assert CascadeRouter([clf]).route_with_trace(req()).intent == "procedure"

    def test_error_in_level_is_passed_on_and_recorded(self):
        rules = level(LEVEL_RULES, raises=RuntimeError("сбой правил"), threshold=1.0)
        clf = level(LEVEL_CLASSIFIER, LevelOutcome(decision(SMALL, "simple", "class:simple"), 0.9), 0.75)
        trace = CascadeRouter([rules, clf]).route_with_trace(req())
        assert trace.level == LEVEL_CLASSIFIER
        assert trace.steps[0].status == STEP_ERROR
        assert trace.decision.reason == "level:classifier;class:simple;level_error:rules"

    def test_llm_error_falls_back_to_classifier_decision(self):
        unsure = decision(STRONG, "complex", "unsure:medium->complex")
        clf = level(LEVEL_CLASSIFIER, LevelOutcome(unsure, 0.6), 0.75, cost=0.004)
        llm = level(LEVEL_LLM, raises=TimeoutError("1,2 с"), cost=0.06)
        trace = CascadeRouter([clf, llm]).route_with_trace(req())
        assert trace.fallback is True
        assert trace.level == LEVEL_CLASSIFIER
        assert trace.decision.model == STRONG           # консервативное решение, а не модель по умолчанию из конфигурации
        assert trace.decision.reason == "level:classifier;unsure:medium->complex;level_error:llm;cascade_fallback"
        assert trace.steps[-1].status == STEP_ERROR

    def test_llm_none_also_falls_back(self):
        clf = level(LEVEL_CLASSIFIER, LevelOutcome(decision(STRONG, "complex", "u"), 0.5), 0.75, cost=0.004)
        llm = level(LEVEL_LLM, None, cost=0.06)
        trace = CascadeRouter([clf, llm]).route_with_trace(req())
        assert trace.fallback and trace.level == LEVEL_CLASSIFIER
        assert trace.decision.reason.endswith(";cascade_fallback")
        assert "level_error" not in trace.decision.reason

    def test_later_fallback_overrides_earlier(self):
        a = level("a", LevelOutcome(decision(SMALL, "simple", "ra"), 0.2), 0.9, cost=0.0)
        b = level("b", LevelOutcome(decision(MID, "medium", "rb"), 0.3), 0.9, cost=0.1)
        trace = CascadeRouter([a, b]).route_with_trace(req())
        assert trace.level == "b" and trace.decision.model == MID and trace.fallback

    def test_exhausted_uses_default_model(self):
        trace = CascadeRouter([level("a", None, 1.0), level("b", None, 1.0)], default_model=STRONG).route_with_trace(req())
        assert trace.level == LEVEL_NONE
        assert trace.decision.model == STRONG
        assert trace.decision.request_class is None
        assert trace.decision.reason == "level:none;cascade_exhausted"

    def test_exhausted_after_errors_lists_them(self):
        a = level("a", raises=RuntimeError("x"))
        trace = CascadeRouter([a], default_model=STRONG).route_with_trace(req())
        assert trace.decision.reason == "level:none;cascade_exhausted;level_error:a"

    def test_cost_is_charged_for_declined_and_failed_levels(self):
        a = level("a", None, 1.0, cost=0.0)
        b = level("b", raises=RuntimeError("x"), cost=0.004)
        c = level("c", LevelOutcome(decision(MID, "medium", "r")), cost=0.06)
        trace = CascadeRouter([a, b, c]).route_with_trace(req())
        assert [s.cost_rub for s in trace.steps] == [0.0, 0.004, 0.06]
        assert trace.cost_rub == pytest.approx(0.064)

    def test_elapsed_comes_from_injected_clock(self):
        clock = FakeClock(step=0.01)
        a = level("a", None, 1.0)
        b = level("b", LevelOutcome(decision(MID, "medium", "r")), cost=0.0)
        trace = CascadeRouter([a, b], clock=clock).route_with_trace(req())
        assert [s.elapsed_s for s in trace.steps] == [pytest.approx(0.01), pytest.approx(0.01)]
        assert clock.calls == 4   # ровно два вызова clock на уровень

    def test_route_returns_decision_of_trace(self):
        clf = level(LEVEL_CLASSIFIER, LevelOutcome(decision(SMALL, "simple", "class:simple"), 0.9), 0.75)
        router = CascadeRouter([clf])
        assert router.route(req()) == router.route_with_trace(req()).decision

    def test_request_is_not_mutated(self):
        r = req("вопрос", department="legal")
        before = (r.text, r.department, r.attachments, r.user_id)
        CascadeRouter([level("a", LevelOutcome(decision()))]).route(r)
        assert (r.text, r.department, r.attachments, r.user_id) == before


@pytest.mark.unit
class TestCascadeLogging:
    def test_logs_level_without_request_text(self, caplog):
        clf = level(LEVEL_CLASSIFIER, LevelOutcome(decision(SMALL, "simple", "class:simple"), 0.9), 0.75)
        router = CascadeRouter([level(LEVEL_RULES, None, 1.0), clf], clock=FakeClock())
        with caplog.at_level(logging.INFO, logger="app.routing.cascade"):
            router.route(req("мой ИНН 7707083893"))
        lines = [m for m in caplog.messages if m.startswith(LOG_PREFIX)]
        assert len(lines) == 1
        payload = json.loads(lines[0][len(LOG_PREFIX):])
        assert payload["level"] == LEVEL_CLASSIFIER
        assert payload["request_id"] == "req-1"
        assert payload["model"] == SMALL
        assert payload["reason"] == "level:classifier;class:simple"
        assert payload["steps"] == ["rules:declined", "classifier:accepted"]
        assert payload["fallback"] is False
        assert "elapsed_ms" in payload
        assert "7707083893" not in lines[0]

    def test_logs_exception_of_failed_level(self, caplog):
        router = CascadeRouter([level("a", raises=RuntimeError("сбой")), level("b", LevelOutcome(decision()), cost=0.1)])
        with caplog.at_level(logging.ERROR, logger="app.routing.cascade"):
            router.route(req())
        assert any(r.exc_info for r in caplog.records)


@pytest.mark.unit
class TestCascadeStats:
    def make(self):
        rules = level(LEVEL_RULES, None, 1.0)
        clf = level(LEVEL_CLASSIFIER, None, 0.75, cost=0.004)
        llm = level(LEVEL_LLM, None, cost=0.06)
        return rules, clf, llm

    def test_validation(self):
        with pytest.raises(ValueError):
            CascadeStats([])
        with pytest.raises(ValueError):
            CascadeStats(["a", "a"])

    def test_empty_stats_are_zero(self):
        stats = CascadeStats([LEVEL_RULES, LEVEL_CLASSIFIER])
        assert stats.requests == 0
        assert stats.mean_overhead_s() == 0.0 and stats.mean_cost_rub() == 0.0
        assert stats.decided_share(LEVEL_RULES) == 0.0 and stats.reach_share(LEVEL_RULES) == 0.0
        assert stats.level_stats(LEVEL_RULES) == LevelStats()

    def test_counts_per_level(self):
        stats = CascadeStats([LEVEL_RULES, LEVEL_CLASSIFIER, LEVEL_LLM])
        confident = LevelOutcome(decision(MID, "medium", "r"), 0.9)
        rules_hit = LevelOutcome(decision(STRONG, None, "department:legal"))
        router = CascadeRouter(
            [
                CascadeLevel(LEVEL_RULES, lambda r: rules_hit if r.text == "legal" else None, 1.0, 0.0),
                CascadeLevel(LEVEL_CLASSIFIER, lambda r: confident if r.text == "clear" else (
                    LevelOutcome(decision(STRONG, "complex", "u"), 0.5)), 0.75, 0.004),
                CascadeLevel(LEVEL_LLM, lambda r: LevelOutcome(decision(MID, "medium", "llm:medium")), 0.0, 0.06),
            ],
            stats=stats,
            clock=FakeClock(0.01),
        )
        for text in ["legal", "legal", "clear", "vague"]:
            router.route(req(text))
        assert stats.requests == 4
        assert stats.level_stats(LEVEL_RULES) == LevelStats(reached=4, decided=2, declined=2, errors=0, time_s=pytest.approx(0.04), cost_rub=0.0)
        c = stats.level_stats(LEVEL_CLASSIFIER)
        assert (c.reached, c.decided, c.declined) == (2, 1, 1)
        assert c.cost_rub == pytest.approx(0.008)
        assert stats.level_stats(LEVEL_LLM).reached == 1 and stats.level_stats(LEVEL_LLM).decided == 1
        assert stats.decided_share(LEVEL_RULES) == pytest.approx(0.5)
        assert stats.decided_share(LEVEL_CLASSIFIER) == pytest.approx(0.25)
        assert stats.reach_share(LEVEL_LLM) == pytest.approx(0.25)
        # по всем запросам доли решений складываются в единицу
        total = sum(stats.decided_share(n) for n in (LEVEL_RULES, LEVEL_CLASSIFIER, LEVEL_LLM))
        assert total == pytest.approx(1.0)

    def test_mean_overhead_and_cost(self):
        stats = CascadeStats([LEVEL_RULES, LEVEL_CLASSIFIER])
        router = CascadeRouter(
            [
                CascadeLevel(LEVEL_RULES, lambda r: None, 1.0, 0.0),
                CascadeLevel(LEVEL_CLASSIFIER, lambda r: LevelOutcome(decision(SMALL, "simple", "c"), 0.9), 0.75, 0.004),
            ],
            stats=stats,
            clock=FakeClock(0.02),
        )
        router.route(req())
        router.route(req())
        assert stats.mean_overhead_s() == pytest.approx(0.04)   # 2 уровня по 0,02 с на запрос
        assert stats.mean_cost_rub() == pytest.approx(0.004)

    def test_errors_fallbacks_and_exhausted_counted(self):
        stats = CascadeStats(["a", "b"])
        router = CascadeRouter(
            [
                CascadeLevel("a", lambda r: LevelOutcome(decision(STRONG, "complex", "u"), 0.5) if r.text == "fb" else None, 0.75),
                CascadeLevel("b", lambda r: (_ for _ in ()).throw(RuntimeError("x")), 0.0, 0.06),
            ],
            stats=stats,
        )
        router.route(req("fb"))
        router.route(req("none"))
        assert stats.fallbacks == 1
        assert stats.exhausted == 1
        assert stats.level_stats("b").errors == 2
        assert stats.level_stats("a").decided == 1   # резервное решение засчитано уровню «a»

    def test_record_unknown_level_raises_and_changes_nothing(self):
        stats = CascadeStats(["a"])
        trace = CascadeTrace(decision(), "zzz", (LevelStep("zzz", STEP_ACCEPTED, 0.1, 0.1),))
        with pytest.raises(ValueError):
            stats.record(trace)
        assert stats.requests == 0

    def test_level_stats_unknown_name(self):
        with pytest.raises(KeyError):
            CascadeStats(["a"]).level_stats("b")

    def test_snapshot_is_json_serializable(self):
        stats = CascadeStats([LEVEL_RULES, LEVEL_CLASSIFIER])
        router = CascadeRouter(
            [
                CascadeLevel(LEVEL_RULES, lambda r: None, 1.0),
                CascadeLevel(LEVEL_CLASSIFIER, lambda r: LevelOutcome(decision(SMALL, "simple", "c"), 0.9), 0.75, 0.004),
            ],
            stats=stats,
            clock=FakeClock(0.01),
        )
        router.route(req())
        snap = stats.snapshot()
        assert json.loads(json.dumps(snap)) == snap
        assert snap["requests"] == 1
        assert snap["levels"][LEVEL_CLASSIFIER]["decided"] == 1
        assert snap["levels"][LEVEL_RULES]["decided_share"] == 0.0
        assert snap["levels"][LEVEL_CLASSIFIER]["decided_share"] == 1.0
        assert snap["mean_overhead_ms"] == pytest.approx(20.0)
        assert snap["mean_cost_rub"] == pytest.approx(0.004)


# ---------------------------------------------------------------- задание 2: уровни из готовых компонентов


@pytest.mark.unit
class TestParseLlmVerdict:
    def test_plain_json(self):
        assert parse_llm_verdict('{"class": "medium", "intent": "procedure"}') == LLMVerdict("medium", "procedure")

    def test_fenced_json_and_chatter(self):
        raw = 'Вот ответ:\n```json\n{"class": "complex", "intent": "analytics"}\n```\nГотово.'
        assert parse_llm_verdict(raw) == LLMVerdict("complex", "analytics")

    def test_class_is_normalized(self):
        assert parse_llm_verdict('{"class": "  Simple "}').request_class == "simple"

    def test_intent_optional_and_blank(self):
        assert parse_llm_verdict('{"class": "simple"}').intent is None
        assert parse_llm_verdict('{"class": "simple", "intent": "  "}').intent is None
        assert parse_llm_verdict('{"class": "simple", "intent": null}').intent is None

    @pytest.mark.parametrize(
        "raw",
        [
            "Это простой запрос",
            "",
            '{"class": "hard"}',
            '{"intent": "procedure"}',
            '{"class": 2}',
            '["simple"]',
            '{"class": "simple", "intent": 5}',
            '{"class": "simple"',
        ],
    )
    def test_invalid_answers_raise_value_error(self, raw):
        with pytest.raises(ValueError):
            parse_llm_verdict(raw)

    def test_verdict_validates_class(self):
        with pytest.raises(ValueError):
            LLMVerdict("hard")


@pytest.mark.unit
class TestPredictionMemo:
    def test_second_call_is_served_from_memory(self):
        clf = FakeClassifier(default=pred("medium", intent="procedure"))
        memo = PredictionMemo(clf)
        first = memo.predict("текст")
        second = memo.predict("текст")
        assert first is second
        assert len(clf.calls) == 1
        assert (memo.hits, memo.misses) == (1, 1)

    def test_class_and_intent_share_one_call(self):
        clf = FakeClassifier(default=pred("medium", intent="procedure"))
        memo = PredictionMemo(clf)
        assert memo.predict("текст").complexity == "medium"
        assert memo.intent_of("текст") == "procedure"
        assert len(clf.calls) == 1

    def test_intent_none_and_unknown_pass_through(self):
        memo = PredictionMemo(FakeClassifier(table={"a": pred(intent=None), "b": pred(intent="unknown")}))
        assert memo.intent_of("a") is None
        assert memo.intent_of("b") == "unknown"

    def test_lru_eviction(self):
        clf = FakeClassifier()
        memo = PredictionMemo(clf, max_size=2)
        memo.predict("a")
        memo.predict("b")
        memo.predict("a")        # «a» стал свежим
        memo.predict("c")        # вытесняется «b»
        assert len(memo) == 2
        memo.predict("a")
        assert clf.calls.count("a") == 1
        memo.predict("b")
        assert clf.calls.count("b") == 2

    def test_error_is_propagated_and_not_cached(self):
        clf = FakeClassifier(error=RuntimeError("модель недоступна"))
        memo = PredictionMemo(clf)
        with pytest.raises(RuntimeError):
            memo.predict("текст")
        assert len(memo) == 0
        clf.error = None
        assert memo.predict("текст").complexity == "simple"
        assert memo.misses == 2

    def test_max_size_validation(self):
        with pytest.raises(ValueError):
            PredictionMemo(FakeClassifier(), max_size=0)


@pytest.mark.unit
class TestMakeIntentOf:
    def test_template_skips_embedding(self):
        clf = FakeClassifier()
        memo = PredictionMemo(clf)
        intent_of = make_intent_of(memo, template_matcher=lambda t: "Здравствуйте!" if t == "привет" else None)
        assert intent_of("привет") == "smalltalk"
        assert clf.calls == []

    def test_other_text_uses_memo(self):
        clf = FakeClassifier(default=pred(intent="reference"))
        intent_of = make_intent_of(PredictionMemo(clf), template_matcher=lambda t: None)
        assert intent_of("сколько тикетов") == "reference"
        assert len(clf.calls) == 1

    def test_no_matcher(self):
        clf = FakeClassifier(default=pred(intent="procedure"))
        assert make_intent_of(PredictionMemo(clf))("вопрос") == "procedure"

    def test_custom_template_intent(self):
        intent_of = make_intent_of(PredictionMemo(FakeClassifier()), lambda t: "x", template_intent="direct")
        assert intent_of("любой") == "direct"


@pytest.mark.unit
class TestRulesLevel:
    def test_firm_reasons_constant(self):
        assert {"attachments", "department", "keyword"} == set(FIRM_RULE_REASONS)

    def test_firm_rule_decides(self):
        rules = FakeRules({"анализ продаж": decision(STRONG, None, "keyword:анализ")})
        lvl = rules_level(rules)
        out = lvl.decide(req("анализ продаж"))
        assert out.decision.model == STRONG and out.confidence == 1.0
        assert lvl.name == LEVEL_RULES and lvl.threshold == 1.0 and lvl.cost_rub == 0.0

    @pytest.mark.parametrize(
        "reason", ["attachments:2", "department:legal", "keyword:сравн"]
    )
    def test_all_firm_reasons(self, reason):
        rules = FakeRules({"x": decision(STRONG, None, reason)})
        assert rules_level(rules).decide(req("x")) is not None

    @pytest.mark.parametrize("reason", ["short_plain", "long_text", "personal_data:inn,phone"])
    def test_heuristics_and_personal_data_pass_on(self, reason):
        rules = FakeRules({"x": decision(SMALL, "simple", reason)})
        assert rules_level(rules).decide(req("x")) is None

    def test_template_decides_without_calling_rules(self):
        rules = FakeRules({})
        lvl = rules_level(rules, template_matcher=lambda t: "Пожалуйста!" if t == "спасибо" else None)
        out = lvl.decide(req("спасибо"))
        assert out.decision == RouteDecision(model=SMALL, request_class="simple", reason="template")
        assert out.confidence == 1.0
        assert rules.calls == 0

    def test_template_with_attachment_is_not_a_template(self):
        rules = FakeRules({"спасибо": decision(STRONG, None, "attachments:1")})
        lvl = rules_level(rules, template_matcher=lambda t: "Пожалуйста!")
        out = lvl.decide(req("спасибо", attachments=1))
        assert out.decision.model == STRONG and out.decision.reason == "attachments:1"

    def test_custom_cheap_model_and_firm_set(self):
        lvl = rules_level(FakeRules({}), cheap_model=MID, template_matcher=lambda t: "x", firm_reasons=frozenset({"keyword"}))
        assert lvl.decide(req("a")).decision.model == MID
        rules = FakeRules({"b": decision(STRONG, None, "department:legal")})
        assert rules_level(rules, firm_reasons=frozenset({"keyword"})).decide(req("b")) is None

    def test_rules_error_propagates_to_cascade(self):
        class Broken(Router):
            def route(self, request):
                raise RuntimeError("правила сломаны")

        lvl = rules_level(Broken())
        with pytest.raises(RuntimeError):
            lvl.decide(req("x"))


@pytest.mark.unit
class TestClassifierLevel:
    def test_confident_prediction(self):
        memo = PredictionMemo(FakeClassifier(default=pred("medium", conf=0.8, intent="procedure")))
        lvl = classifier_level(memo)
        out = lvl.decide(req("q"))
        assert out.decision.model == MID
        assert out.decision.request_class == "medium"
        assert out.decision.reason == "class:medium"
        assert out.decision.fallback_model == STRONG
        assert out.confidence == pytest.approx(0.8)
        assert out.intent == "procedure"
        assert (lvl.name, lvl.threshold, lvl.cost_rub) == (LEVEL_CLASSIFIER, 0.75, 0.004)

    def test_complex_has_no_fallback(self):
        out = classifier_level(PredictionMemo(FakeClassifier(default=pred("complex")))).decide(req())
        assert out.decision.model == STRONG and out.decision.fallback_model is None

    def test_unsure_prediction_reports_escalation(self):
        p = pred("complex", conf=0.6, top="medium", highest="complex", escalated=True)
        out = classifier_level(PredictionMemo(FakeClassifier(default=p))).decide(req())
        assert out.decision.model == STRONG
        assert out.decision.reason == "unsure:medium->complex"
        assert out.confidence == pytest.approx(0.6)

    def test_far_from_everything_gets_zero_confidence(self):
        p = pred("complex", conf=1.0, sim=0.2, escalated=False)
        out = classifier_level(PredictionMemo(FakeClassifier(default=p)), min_similarity=0.35).decide(req())
        assert out.confidence == 0.0

    def test_custom_models_and_validation(self):
        models = {"simple": "a", "medium": "b", "complex": "c"}
        out = classifier_level(PredictionMemo(FakeClassifier(default=pred("simple"))), class_models=models).decide(req())
        assert out.decision.model == "a" and out.decision.fallback_model == "c"
        with pytest.raises(ValueError):
            classifier_level(PredictionMemo(FakeClassifier()), class_models={"simple": "a"})

    def test_uses_memo_so_intent_costs_nothing_extra(self):
        clf = FakeClassifier(default=pred("simple", intent="smalltalk"))
        memo = PredictionMemo(clf)
        classifier_level(memo).decide(req("текст"))
        assert memo.intent_of("текст") == "smalltalk"
        assert len(clf.calls) == 1


@pytest.mark.unit
class TestLlmLevel:
    def test_verdict_becomes_decision(self):
        client = FakeLLM(LLMVerdict("medium", "procedure"))
        lvl = llm_level(client, timeout_s=0.9)
        out = lvl.decide(req("неоднозначный"))
        assert out.decision.model == MID and out.decision.request_class == "medium"
        assert out.decision.reason == "llm:medium"
        assert out.decision.fallback_model == STRONG
        assert out.confidence == 1.0 and out.intent == "procedure"
        assert client.calls == [("неоднозначный", 0.9)]
        assert (lvl.name, lvl.threshold, lvl.cost_rub) == (LEVEL_LLM, 0.0, 0.06)

    def test_default_timeout(self):
        client = FakeLLM()
        llm_level(client).decide(req("x"))
        assert client.calls[0][1] == DEFAULT_LLM_TIMEOUT_S

    def test_client_error_propagates(self):
        with pytest.raises(TimeoutError):
            llm_level(FakeLLM(error=TimeoutError("1,2 с"))).decide(req())

    def test_validation(self):
        with pytest.raises(ValueError):
            llm_level(FakeLLM(), timeout_s=0)
        with pytest.raises(ValueError):
            llm_level(FakeLLM(), class_models={"simple": "a"})


@pytest.mark.unit
class TestFullCascadeWithFakes:
    """Три уровня из готовых компонентов: правила, классификатор с общей памятью и LLM-маршрутизатор."""

    def build(self, llm=None, table=None):
        rules = FakeRules(
            {
                "анализ продаж": decision(STRONG, None, "keyword:анализ"),
                "договор": decision(STRONG, None, "department:legal"),
            }
        )
        clf = FakeClassifier(
            table=table
            or {
                "как оформить отпуск": pred("simple", conf=0.95, intent="procedure"),
                "ясный средний": pred("medium", conf=0.9, intent="comparison"),
                "странный запрос": pred("complex", conf=0.55, top="medium", highest="complex", escalated=True, intent="unknown"),
                "ни на что не похож": pred("complex", conf=0.99, sim=0.1, intent=None),
            }
        )
        memo = PredictionMemo(clf)
        llm = llm or FakeLLM(LLMVerdict("medium", "reference"))
        stats = CascadeStats([LEVEL_RULES, LEVEL_CLASSIFIER, LEVEL_LLM])
        router = CascadeRouter(
            [
                rules_level(rules, template_matcher=lambda t: "Пожалуйста!" if t == "спасибо" else None),
                classifier_level(memo),
                llm_level(llm),
            ],
            stats=stats,
            clock=FakeClock(0.01),
        )
        return router, rules, clf, memo, llm, stats

    def test_each_request_is_decided_at_expected_level(self):
        router, rules, clf, memo, llm, stats = self.build()
        cases = {
            "спасибо": (LEVEL_RULES, SMALL),
            "анализ продаж": (LEVEL_RULES, STRONG),
            "как оформить отпуск": (LEVEL_CLASSIFIER, SMALL),
            "ясный средний": (LEVEL_CLASSIFIER, MID),
            "странный запрос": (LEVEL_LLM, MID),
            "ни на что не похож": (LEVEL_LLM, MID),
        }
        for text, (lvl, model) in cases.items():
            trace = router.route_with_trace(req(text))
            assert (trace.level, trace.decision.model) == (lvl, model), text
            assert decided_level(trace.decision.reason) == lvl
        # три запроса дошли до классификатора? нет: четыре, и два из них передал LLM
        assert stats.level_stats(LEVEL_CLASSIFIER).reached == 4
        assert stats.level_stats(LEVEL_LLM).reached == 2
        assert len(llm.calls) == 2

    def test_llm_is_not_called_for_confident_requests(self):
        router, _, _, _, llm, _ = self.build()
        router.route(req("как оформить отпуск"))
        router.route(req("ясный средний"))
        assert llm.calls == []

    def test_llm_failure_keeps_conservative_classifier_decision(self):
        router, *_ = self.build(llm=FakeLLM(error=TimeoutError("1,2 с")))
        trace = router.route_with_trace(req("странный запрос"))
        assert trace.fallback is True
        assert trace.level == LEVEL_CLASSIFIER
        assert trace.decision.model == STRONG
        assert trace.decision.reason == "level:classifier;unsure:medium->complex;level_error:llm;cascade_fallback"

    def test_one_embedding_for_class_and_intent(self):
        router, rules, clf, memo, llm, stats = self.build()
        intent_of = make_intent_of(memo, template_matcher=lambda t: "Пожалуйста!" if t == "спасибо" else None)
        for text in ["как оформить отпуск", "странный запрос"]:
            router.route(req(text))
            intent_of(text)            # вызов ToolRouter после каскада
        assert sorted(clf.calls) == ["как оформить отпуск", "странный запрос"]   # по одному вызову на текст
        router.route(req("спасибо"))
        assert intent_of("спасибо") == "smalltalk"
        assert "спасибо" not in clf.calls

    def test_stats_show_share_of_traffic_per_level(self):
        router, *_, stats = self.build()
        texts = ["спасибо"] * 5 + ["анализ продаж"] + ["как оформить отпуск"] * 3 + ["странный запрос"]
        for text in texts:
            router.route(req(text))
        assert stats.requests == 10
        assert stats.decided_share(LEVEL_RULES) == pytest.approx(0.6)
        assert stats.decided_share(LEVEL_CLASSIFIER) == pytest.approx(0.3)
        assert stats.decided_share(LEVEL_LLM) == pytest.approx(0.1)
        assert stats.reach_share(LEVEL_LLM) == pytest.approx(0.1)

    def test_reason_codes_survive_wrappers(self):
        router, *_ = self.build()
        decided = router.route(req("как оформить отпуск"))
        wrapped = decided.reason + ";tool:knowledge_search:default_search;capability:qa:small-local"
        assert decided_level(wrapped) == LEVEL_CLASSIFIER


@pytest.mark.unit
class TestChooseThreshold:
    def test_picks_lowest_threshold_that_meets_error_target(self):
        obs = [(0.95, True)] * 40 + [(0.8, True)] * 38 + [(0.8, False)] * 2 + [(0.6, True)] * 12 + [(0.6, False)] * 8
        choice = choose_threshold(obs, max_error=0.03, min_accepted=30)
        assert isinstance(choice, ThresholdChoice)
        assert choice.threshold == 0.8
        assert choice.accepted == 80
        assert choice.error_rate == pytest.approx(2 / 80)
        assert choice.decided_share == pytest.approx(80 / 100)

    def test_stricter_target_raises_threshold(self):
        obs = [(0.95, True)] * 40 + [(0.8, True)] * 38 + [(0.8, False)] * 2
        assert choose_threshold(obs, 0.0, 30).threshold == 0.95

    def test_none_when_nothing_fits(self):
        obs = [(0.9, True)] * 10 + [(0.9, False)] * 10
        assert choose_threshold(obs, 0.01, 5) is None

    def test_min_accepted_blocks_tiny_samples(self):
        obs = [(0.99, True)] * 5 + [(0.5, False)] * 50
        assert choose_threshold(obs, 0.0, 30) is None
        assert choose_threshold(obs, 0.0, 5).threshold == 0.99

    def test_empty_and_validation(self):
        assert choose_threshold([], 0.1) is None
        with pytest.raises(ValueError):
            choose_threshold([(0.5, True)], 1.5)
        with pytest.raises(ValueError):
            choose_threshold([(0.5, True)], 0.1, min_accepted=0)
        with pytest.raises(ValueError):
            choose_threshold([(1.5, True)], 0.1)


@pytest.mark.unit
class TestExpectedOverhead:
    def levels(self):
        return [
            CascadeLevel(LEVEL_RULES, lambda r: None, 1.0, DEFAULT_LEVEL_COST_RUB[LEVEL_RULES], DEFAULT_LEVEL_LATENCY_S[LEVEL_RULES]),
            CascadeLevel(LEVEL_CLASSIFIER, lambda r: None, 0.75, DEFAULT_LEVEL_COST_RUB[LEVEL_CLASSIFIER], DEFAULT_LEVEL_LATENCY_S[LEVEL_CLASSIFIER]),
            CascadeLevel(LEVEL_LLM, lambda r: None, 0.0, DEFAULT_LEVEL_COST_RUB[LEVEL_LLM], DEFAULT_LEVEL_LATENCY_S[LEVEL_LLM]),
        ]

    def test_lada_numbers(self):
        cost = expected_overhead(self.levels(), {LEVEL_RULES: 0.55, LEVEL_CLASSIFIER: 0.40, LEVEL_LLM: 0.05})
        assert isinstance(cost, CascadeCost)
        # 0,001 + 0,45 * 0,025 + 0,05 * 0,6 = 0,04225 с
        assert cost.latency_s == pytest.approx(0.04225)
        # 0,45 * 0,004 + 0,05 * 0,06 = 0,0048 ₽
        assert cost.cost_rub == pytest.approx(0.0048)

    def test_monthly_cost_of_routing(self):
        cost = expected_overhead(self.levels(), {LEVEL_RULES: 0.55, LEVEL_CLASSIFIER: 0.40, LEVEL_LLM: 0.05})
        assert cost.cost_rub * 1_200_000 == pytest.approx(5760)

    def test_pure_llm_router_is_the_other_extreme(self):
        llm_only = [CascadeLevel(LEVEL_LLM, lambda r: None, 0.0, 0.06, 0.6)]
        cost = expected_overhead(llm_only, {LEVEL_LLM: 1.0})
        assert cost.latency_s == pytest.approx(0.6)
        assert cost.cost_rub * 1_200_000 == pytest.approx(72_000)

    def test_missing_level_counts_as_zero_share(self):
        cost = expected_overhead(self.levels(), {LEVEL_RULES: 1.0})
        assert cost.latency_s == pytest.approx(0.001)
        assert cost.cost_rub == 0.0

    def test_validation(self):
        with pytest.raises(ValueError):
            expected_overhead(self.levels(), {"unknown": 0.5})
        with pytest.raises(ValueError):
            expected_overhead(self.levels(), {LEVEL_RULES: 0.7, LEVEL_CLASSIFIER: 0.5})
        with pytest.raises(ValueError):
            expected_overhead(self.levels(), {LEVEL_RULES: -0.1})


@pytest.mark.unit
class TestBreakEvenAndJournal:
    def test_break_even_error(self):
        assert break_even_error(0.06, 150.0) == pytest.approx(0.0004)
        assert break_even_error(0.06, 2.3) == pytest.approx(0.0261, abs=1e-4)
        assert break_even_error(0.0, 10.0) == 0.0

    def test_break_even_validation(self):
        with pytest.raises(ValueError):
            break_even_error(0.06, 0.0)
        with pytest.raises(ValueError):
            break_even_error(-0.01, 10.0)

    def test_decided_level_parsing(self):
        assert decided_level("level:rules;department:legal") == "rules"
        assert decided_level("class:simple; level:llm ;llm:medium") == "llm"
        assert decided_level("level:classifier;class:medium;tool:ticket_stats:marker;capability:qa:mid-domestic") == "classifier"

    def test_decided_level_missing(self):
        assert decided_level("") is None
        assert decided_level("class:simple;tool:x") is None
        assert decided_level("level:") is None
        assert decided_level("sublevel:rules") is None


@pytest.mark.integration
class TestCascadeIntegration:
    """Нужны обученный классификатор и модель эмбеддингов (запускать вручную)."""

    def test_real_classifier_calls_encoder_once_per_request(self):
        pytest.skip("Requires a fitted EmbeddingClassifier and the encoder model — run manually")

    def test_real_llm_router(self):
        pytest.skip("Requires small-local with the routing prompt — run manually")
