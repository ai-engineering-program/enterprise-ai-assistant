from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from app.agents.workflows import (
    GATE_PARSE,
    GATE_VALIDATION,
    PATTERN_CHAIN,
    PATTERN_EVALUATOR_OPTIMIZER,
    PATTERN_INFO,
    PATTERN_ORCHESTRATOR_WORKERS,
    PATTERN_PARALLEL_SECTIONING,
    PATTERN_PARALLEL_VOTING,
    PATTERN_ROUTING,
    PATTERNS,
    STOP_ACCEPTED,
    STOP_AGGREGATE_ERROR,
    STOP_COMPLETED,
    STOP_GATE_FAILED,
    STOP_MAX_ITERATIONS,
    STOP_NO_BRANCH,
    STOP_NO_PROGRESS,
    STOP_SELECTOR_ERROR,
    STOP_STEP_ERROR,
    STOP_TOO_FEW_RESULTS,
    ChainStep,
    Evaluation,
    GateVerdict,
    NoConsensusError,
    UsageMeter,
    classifier_selector,
    contract_gate,
    gate_evaluator,
    llm_step,
    majority_vote,
    repeat_worker,
    run_branch,
    run_chain,
    run_evaluator_optimizer,
    run_fanout,
)
from app.structured.contract import (
    ContractValidationError,
    GenerationRequest,
    LLMResponse,
    ParseError,
)


# --------------------------------------------------------------------------
# Вспомогательные fake-объекты: ни сети, ни реального времени
# --------------------------------------------------------------------------


class StubContract:
    """Мини-контракт «разделы ответа на запрос»: тесты не зависят от задания курса 6."""

    contract_id = "tender_sections@1.0"

    def parse(self, raw_text: str) -> Any:
        try:
            return json.loads(raw_text)
        except ValueError as exc:
            raise ParseError(str(exc)) from exc

    def validate(self, data: Any) -> Any:
        if not isinstance(data, dict) or not data.get("sections"):
            raise ContractValidationError("нет разделов", ["sections: список не должен быть пустым"])
        if data.get("boom"):
            raise RuntimeError("баг контракта")
        return data


class FakeClient:
    def __init__(self, texts: list[str]) -> None:
        self._texts = list(texts)
        self.requests: list[GenerationRequest] = []

    def complete(self, request: GenerationRequest) -> LLMResponse:
        self.requests.append(request)
        return LLMResponse(text=self._texts.pop(0), input_tokens=10, output_tokens=5, model="fake")


def step_returning(value: Any, calls: list[str] | None = None, name: str = "") -> Any:
    async def _step(_: Any) -> Any:
        if calls is not None:
            calls.append(name)
        return value

    return _step


def run(coro: Any) -> Any:
    return asyncio.run(coro)


def ok_gate(value: Any) -> GateVerdict:
    return GateVerdict(ok=True)


def not_empty_gate(value: Any) -> GateVerdict:
    if value:
        return GateVerdict(ok=True)
    return GateVerdict(ok=False, reason="empty", errors=("пустой ответ",))


# --------------------------------------------------------------------------
# Каталог паттернов и вспомогательные шаги
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestCatalog:
    def test_pattern_names_are_stable(self):
        assert PATTERN_CHAIN == "prompt_chaining"
        assert PATTERN_ROUTING == "routing"
        assert PATTERN_PARALLEL_SECTIONING == "parallel_sectioning"
        assert PATTERN_PARALLEL_VOTING == "parallel_voting"
        assert PATTERN_ORCHESTRATOR_WORKERS == "orchestrator_workers"
        assert PATTERN_EVALUATOR_OPTIMIZER == "evaluator_optimizer"

    def test_every_pattern_has_info(self):
        assert len(set(PATTERNS)) == len(PATTERNS) == 6
        assert set(PATTERN_INFO) == set(PATTERNS)
        for name, info in PATTERN_INFO.items():
            assert info.name == name

    def test_llm_step_calls_client_and_counts_usage(self):
        client = FakeClient(["ответ 1", "ответ 2"])
        meter = UsageMeter()
        step = llm_step(client, lambda v: f"Составь резюме: {v}", name="summarize", meter=meter)
        assert run(step("тикет 42")) == "ответ 1"
        assert run(step("тикет 43")) == "ответ 2"
        assert client.requests[0].prompt == "Составь резюме: тикет 42"
        assert client.requests[0].contract_name == "summarize"
        assert (meter.calls, meter.input_tokens, meter.output_tokens) == (2, 20, 10)


# --------------------------------------------------------------------------
# 1. Цепочка с gate-проверками
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestChain:
    def test_steps_run_in_order_and_pass_values(self):
        async def draft(v):
            return v + "|draft"

        async def polish(v):
            return v + "|polish"

        result = run(run_chain([ChainStep("draft", draft), ChainStep("polish", polish, gate=ok_gate)], "in"))
        assert result.ok and result.stop_reason == STOP_COMPLETED
        assert result.output == "in|draft|polish"
        assert result.last_good == "in|draft|polish"
        assert result.pattern == PATTERN_CHAIN
        assert [t.step for t in result.traces] == ["draft", "polish"]
        assert result.attempts_total == 2

    def test_gate_failure_stops_chain_before_next_step(self):
        calls: list[str] = []
        steps = [
            ChainStep("outline", step_returning("план", calls, "outline"), gate=ok_gate),
            ChainStep("write", step_returning("", calls, "write"), gate=not_empty_gate),
            ChainStep("translate", step_returning("x", calls, "translate")),
        ]
        result = run(run_chain(steps, "запрос"))
        assert not result.ok
        assert result.stop_reason == STOP_GATE_FAILED
        assert result.failed_step == "write"
        assert result.output is None
        assert result.last_good == "план"
        assert calls == ["outline", "write"]  # третий шаг не запускался
        assert result.traces[-1].gate_reason == "empty"
        assert result.traces[-1].errors == ("пустой ответ",)

    def test_gate_failure_retries_same_step_with_same_input(self):
        seen: list[Any] = []
        outputs = iter(["", "готово"])

        async def flaky(v):
            seen.append(v)
            return next(outputs)

        result = run(run_chain([ChainStep("write", flaky, gate=not_empty_gate, max_attempts=3)], "вход"))
        assert result.ok and result.output == "готово"
        assert seen == ["вход", "вход"]
        assert [(t.attempt, t.ok) for t in result.traces] == [(1, False), (2, True)]

    def test_attempts_are_exhausted(self):
        calls: list[str] = []
        steps = [ChainStep("write", step_returning("", calls, "w"), gate=not_empty_gate, max_attempts=2)]
        result = run(run_chain(steps, "x"))
        assert result.stop_reason == STOP_GATE_FAILED
        assert calls == ["w", "w"]
        assert result.attempts_total == 2

    def test_gate_value_replaces_output_for_next_step(self):
        received: list[Any] = []

        def parsing_gate(raw: str) -> GateVerdict:
            return GateVerdict(ok=True, value={"parsed": raw.upper()})

        async def consume(v):
            received.append(v)
            return "end"

        steps = [ChainStep("a", step_returning("abc"), gate=parsing_gate), ChainStep("b", consume)]
        result = run(run_chain(steps, None))
        assert received == [{"parsed": "ABC"}]
        assert result.output == "end"

    def test_step_exception_stops_without_retry(self):
        calls: list[str] = []

        async def broken(_):
            calls.append("broken")
            raise TimeoutError("провайдер не ответил")

        steps = [
            ChainStep("ok", step_returning("a"), gate=ok_gate),
            ChainStep("broken", broken, gate=ok_gate, max_attempts=3),
        ]
        result = run(run_chain(steps, "x"))
        assert result.stop_reason == STOP_STEP_ERROR
        assert result.failed_step == "broken"
        assert result.last_good == "a"
        assert calls == ["broken"]
        assert result.traces[-1].error == "TimeoutError: провайдер не ответил"

    def test_invalid_configuration(self):
        step = step_returning("x")
        with pytest.raises(ValueError):
            run(run_chain([], "x"))
        with pytest.raises(ValueError):
            run(run_chain([ChainStep("a", step), ChainStep("a", step)], "x"))
        with pytest.raises(ValueError):
            run(run_chain([ChainStep("a", step, max_attempts=0)], "x"))


@pytest.mark.unit
class TestContractGate:
    def test_valid_json_passes_and_returns_parsed_value(self):
        verdict = contract_gate(StubContract())('{"sections": ["scope", "price"]}')
        assert verdict.ok
        assert verdict.value == {"sections": ["scope", "price"]}

    def test_broken_json_is_parse_failure(self):
        verdict = contract_gate(StubContract())("{sections: [")
        assert not verdict.ok
        assert verdict.reason == GATE_PARSE
        assert verdict.errors and verdict.value is None

    def test_schema_violation_carries_errors(self):
        verdict = contract_gate(StubContract())('{"sections": []}')
        assert not verdict.ok
        assert verdict.reason == GATE_VALIDATION
        assert verdict.errors == ("sections: список не должен быть пустым",)

    def test_already_parsed_value_is_not_parsed_again(self):
        verdict = contract_gate(StubContract())({"sections": ["a"]})
        assert verdict.ok and verdict.value == {"sections": ["a"]}

    def test_unexpected_exception_is_not_swallowed(self):
        with pytest.raises(RuntimeError):
            contract_gate(StubContract())({"sections": ["a"], "boom": True})

    def test_chain_with_contract_gate_retries_on_bad_json(self):
        client = FakeClient(["не json", '{"sections": ["scope"]}'])
        steps = [
            ChainStep(
                "sections",
                llm_step(client, lambda v: f"Разделы для {v}"),
                gate=contract_gate(StubContract()),
                max_attempts=2,
            ),
        ]
        result = run(run_chain(steps, "тендер 17"))
        assert result.ok
        assert result.output == {"sections": ["scope"]}
        assert [t.gate_reason for t in result.traces] == [GATE_PARSE, ""]
        assert len(client.requests) == 2


# --------------------------------------------------------------------------
# 2. Ветвление по классификатору
# --------------------------------------------------------------------------


class FakePrediction:
    def __init__(self, complexity: str, intent: str | None) -> None:
        self.complexity = complexity
        self.intent = intent


class FakePredictor:
    def __init__(self, complexity: str = "simple", intent: str | None = None) -> None:
        self._prediction = FakePrediction(complexity, intent)
        self.texts: list[str] = []

    def predict(self, text: str) -> FakePrediction:
        self.texts.append(text)
        return self._prediction


@pytest.mark.unit
class TestBranch:
    def test_runs_only_selected_branch(self):
        calls: list[str] = []
        branches = {
            "refund": step_returning("R", calls, "refund"),
            "faq": step_returning("F", calls, "faq"),
        }
        result = run(run_branch("вернуть деньги", lambda v: "refund", branches))
        assert result.ok and result.stop_reason == STOP_COMPLETED
        assert (result.branch, result.output, result.used_default) == ("refund", "R", False)
        assert result.pattern == PATTERN_ROUTING
        assert calls == ["refund"]

    def test_async_selector_is_awaited(self):
        async def selector(value):
            return "faq"

        result = run(run_branch("x", selector, {"faq": step_returning("F")}))
        assert result.branch == "faq" and result.output == "F"

    def test_unknown_label_uses_default(self):
        branches = {"faq": step_returning("F"), "escalate": step_returning("E")}
        result = run(run_branch("x", lambda v: "weird", branches, default="escalate"))
        assert result.ok and result.branch == "escalate" and result.used_default

    def test_unknown_label_without_default_fails(self):
        result = run(run_branch("x", lambda v: "weird", {"faq": step_returning("F")}))
        assert not result.ok and result.stop_reason == STOP_NO_BRANCH
        assert result.branch is None

    def test_selector_error_uses_default(self):
        def selector(value):
            raise RuntimeError("классификатор недоступен")

        branches = {"faq": step_returning("F"), "escalate": step_returning("E")}
        result = run(run_branch("x", selector, branches, default="escalate"))
        assert result.ok and result.branch == "escalate" and result.used_default
        assert "RuntimeError" in result.error

    def test_selector_error_without_default_fails(self):
        def selector(value):
            raise RuntimeError("упал")

        result = run(run_branch("x", selector, {"faq": step_returning("F")}))
        assert not result.ok and result.stop_reason == STOP_SELECTOR_ERROR

    def test_branch_exception_is_reported_with_branch_name(self):
        async def broken(_):
            raise ValueError("нет данных заказа")

        result = run(run_branch("x", lambda v: "orders", {"orders": broken}))
        assert not result.ok and result.stop_reason == STOP_STEP_ERROR
        assert result.branch == "orders"
        assert result.error == "ValueError: нет данных заказа"

    def test_invalid_configuration(self):
        with pytest.raises(ValueError):
            run(run_branch("x", lambda v: "a", {}))
        with pytest.raises(ValueError):
            run(run_branch("x", lambda v: "a", {"a": step_returning(1)}, default="missing"))

    def test_classifier_selector_uses_complexity_and_text_of(self):
        predictor = FakePredictor(complexity="complex")
        select = classifier_selector(predictor, text_of=lambda v: v["text"])
        assert select({"text": "сложный запрос"}) == "complex"
        assert predictor.texts == ["сложный запрос"]

    def test_classifier_selector_intent_none_becomes_unknown(self):
        select = classifier_selector(FakePredictor(intent=None), by="intent")
        assert select("x") == "unknown"
        with pytest.raises(ValueError):
            classifier_selector(FakePredictor(), by="mood")

    def test_branch_driven_by_classifier(self):
        branches = {"simple": step_returning("дёшево"), "complex": step_returning("дорого")}
        selector = classifier_selector(FakePredictor(complexity="complex"))
        result = run(run_branch("запрос", selector, branches, default="complex"))
        assert result.output == "дорого" and not result.used_default


# --------------------------------------------------------------------------
# 3. Параллельный fan-out с агрегацией
# --------------------------------------------------------------------------


class Gauge:
    """Считает, сколько воркеров выполняются одновременно. Без реального времени."""

    def __init__(self) -> None:
        self.current = 0
        self.peak = 0

    def worker(self, result: Any, yields: int = 3) -> Any:
        async def _worker(_: Any) -> Any:
            self.current += 1
            self.peak = max(self.peak, self.current)
            for _ in range(yields):
                await asyncio.sleep(0)
            self.current -= 1
            return result

        return _worker


@pytest.mark.unit
class TestFanOut:
    def test_workers_run_concurrently(self):
        gauge = Gauge()
        workers = {name: gauge.worker(name.upper()) for name in ("a", "b", "c")}
        result = run(run_fanout("x", workers))
        assert result.ok and result.stop_reason == STOP_COMPLETED
        assert gauge.peak == 3
        assert result.pattern == PATTERN_PARALLEL_SECTIONING
        assert result.aggregated == {"a": "A", "b": "B", "c": "C"}

    def test_max_concurrency_limits_parallelism(self):
        gauge = Gauge()
        workers = {f"w{i}": gauge.worker(i) for i in range(5)}
        result = run(run_fanout("x", workers, max_concurrency=2))
        assert result.ok and len(result.outputs) == 5
        assert gauge.peak == 2

    def test_outputs_follow_declaration_order_not_completion_order(self):
        gauge = Gauge()
        workers = {"slow": gauge.worker("S", yields=10), "fast": gauge.worker("F", yields=0)}
        result = run(run_fanout("x", workers))
        assert list(result.outputs) == ["slow", "fast"]

    def test_all_workers_receive_same_value(self):
        seen: list[Any] = []

        async def spy(v):
            seen.append(v)
            return v

        run(run_fanout({"id": 7}, {"a": spy, "b": spy}))
        assert seen == [{"id": 7}, {"id": 7}]

    def test_failure_without_min_success_fails_but_does_not_cancel_others(self):
        finished: list[str] = []

        async def good(_):
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            finished.append("good")
            return "ok"

        async def bad(_):
            raise ConnectionError("CRM недоступна")

        aggregate_calls: list[Any] = []
        result = run(run_fanout("x", {"crm": bad, "docs": good}, aggregate=lambda o: aggregate_calls.append(o)))
        assert not result.ok and result.stop_reason == STOP_TOO_FEW_RESULTS
        assert result.errors == {"crm": "ConnectionError: CRM недоступна"}
        assert result.outputs == {"docs": "ok"}
        assert finished == ["good"]
        assert aggregate_calls == []

    def test_min_success_allows_partial_result(self):
        async def bad(_):
            raise RuntimeError("упал")

        workers = {"a": step_returning(1), "b": bad, "c": step_returning(3)}
        result = run(run_fanout("x", workers, min_success=2, aggregate=lambda o: sum(o.values())))
        assert result.ok and result.aggregated == 4
        assert list(result.errors) == ["b"]

    def test_aggregator_receives_successful_outputs_in_order(self):
        received: list[Any] = []

        def aggregate(outputs):
            received.append(dict(outputs))
            return "|".join(outputs.values())

        workers = {"intro": step_returning("A"), "body": step_returning("B")}
        result = run(run_fanout("x", workers, aggregate=aggregate))
        assert result.aggregated == "A|B"
        assert received == [{"intro": "A", "body": "B"}]

    def test_aggregator_error_is_reported(self):
        def aggregate(outputs):
            raise KeyError("nope")

        result = run(run_fanout("x", {"a": step_returning(1)}, aggregate=aggregate))
        assert not result.ok and result.stop_reason == STOP_AGGREGATE_ERROR
        assert "KeyError" in result.errors["__aggregate__"]

    def test_invalid_configuration(self):
        w = {"a": step_returning(1)}
        with pytest.raises(ValueError):
            run(run_fanout("x", {}))
        with pytest.raises(ValueError):
            run(run_fanout("x", w, max_concurrency=0))
        with pytest.raises(ValueError):
            run(run_fanout("x", w, min_success=0))
        with pytest.raises(ValueError):
            run(run_fanout("x", w, min_success=2))
        with pytest.raises(ValueError):
            run(run_fanout("x", w, pattern="magic"))


@pytest.mark.unit
class TestVoting:
    def test_majority_vote_strict_majority(self):
        assert majority_vote({"a": "refund", "b": "refund", "c": "faq"}) == "refund"

    def test_majority_vote_works_with_unhashable_values(self):
        assert majority_vote({"a": ["x"], "b": ["x"], "c": ["y"]}) == ["x"]
        assert majority_vote({"a": {"k": 1}, "b": {"k": 1}, "c": {"k": 2}}) == {"k": 1}

    def test_majority_vote_requires_strict_majority(self):
        with pytest.raises(NoConsensusError):
            majority_vote({"a": "x", "b": "y"})
        with pytest.raises(NoConsensusError):
            majority_vote({"a": "x", "b": "y", "c": "z"})
        with pytest.raises(NoConsensusError):
            majority_vote({})

    def test_voting_through_fanout(self):
        answers = iter(["refund", "faq", "refund"])

        async def classify(_):
            return next(answers)

        result = run(
            run_fanout(
                "x", repeat_worker(classify, 3), aggregate=majority_vote, pattern=PATTERN_PARALLEL_VOTING
            )
        )
        assert result.ok and result.aggregated == "refund"
        assert result.pattern == PATTERN_PARALLEL_VOTING
        assert list(result.outputs) == ["vote_0", "vote_1", "vote_2"]

    def test_no_consensus_fails_the_fanout(self):
        answers = iter(["a", "b", "c"])

        async def classify(_):
            return next(answers)

        result = run(run_fanout("x", repeat_worker(classify, 3), aggregate=majority_vote))
        assert not result.ok and result.stop_reason == STOP_AGGREGATE_ERROR
        assert "NoConsensusError" in result.errors["__aggregate__"]

    def test_repeat_worker_validates_n(self):
        with pytest.raises(ValueError):
            repeat_worker(step_returning(1), 0)


# --------------------------------------------------------------------------
# 4. Evaluator-optimizer
# --------------------------------------------------------------------------


class ScriptedLoop:
    """Генератор и оценщик со скриптом: считает вызовы и запоминает, что видел генератор."""

    def __init__(self, evaluations: list[Evaluation]) -> None:
        self._evaluations = list(evaluations)
        self.generate_calls = 0
        self.evaluate_calls = 0
        self.previous_seen: list[Any] = []

    async def generate(self, task: Any, previous: Any) -> str:
        self.generate_calls += 1
        self.previous_seen.append(previous)
        return f"draft-{self.generate_calls}"

    async def evaluate(self, task: Any, candidate: str) -> Evaluation:
        self.evaluate_calls += 1
        return self._evaluations.pop(0)


def bad(score: float | None = None, feedback: str = "переделать") -> Evaluation:
    return Evaluation(accepted=False, score=score, feedback=feedback)


GOOD = Evaluation(accepted=True, score=0.95)


@pytest.mark.unit
class TestEvaluatorOptimizer:
    def test_accepted_on_first_iteration(self):
        loop = ScriptedLoop([GOOD])
        result = run(run_evaluator_optimizer("t", loop.generate, loop.evaluate))
        assert result.ok and result.stop_reason == STOP_ACCEPTED
        assert result.output == "draft-1" and result.best_index == 0
        assert result.iterations == 1
        assert result.pattern == PATTERN_EVALUATOR_OPTIMIZER
        assert (loop.generate_calls, loop.evaluate_calls) == (1, 1)

    def test_feedback_reaches_next_generation(self):
        loop = ScriptedLoop([bad(0.3, "нет раздела «Сроки»"), GOOD])
        result = run(run_evaluator_optimizer("t", loop.generate, loop.evaluate))
        assert result.ok and result.iterations == 2 and result.output == "draft-2"
        assert loop.previous_seen[0] is None
        previous = loop.previous_seen[1]
        assert previous.iteration == 1 and previous.candidate == "draft-1"
        assert previous.evaluation.feedback == "нет раздела «Сроки»"

    def test_iteration_limit_is_a_hard_cap(self):
        loop = ScriptedLoop([bad(0.2), bad(0.5), bad(0.7), bad(0.9), bad(0.95)])
        result = run(run_evaluator_optimizer("t", loop.generate, loop.evaluate, max_iterations=3))
        assert not result.ok and result.stop_reason == STOP_MAX_ITERATIONS
        assert (loop.generate_calls, loop.evaluate_calls) == (3, 3)
        assert result.output == "draft-3" and result.best_index == 2

    def test_no_progress_stops_early_and_returns_best(self):
        loop = ScriptedLoop([bad(0.5), bad(0.4), bad(0.9)])
        result = run(run_evaluator_optimizer("t", loop.generate, loop.evaluate, max_iterations=5))
        assert result.stop_reason == STOP_NO_PROGRESS
        assert loop.generate_calls == 2
        assert result.output == "draft-1" and result.best_index == 0

    def test_equal_score_counts_as_no_progress(self):
        loop = ScriptedLoop([bad(0.5), bad(0.5)])
        result = run(run_evaluator_optimizer("t", loop.generate, loop.evaluate, max_iterations=5))
        assert result.stop_reason == STOP_NO_PROGRESS and result.iterations == 2

    def test_no_progress_check_can_be_disabled(self):
        loop = ScriptedLoop([bad(0.5), bad(0.4), bad(0.4)])
        result = run(
            run_evaluator_optimizer(
                "t", loop.generate, loop.evaluate, max_iterations=3, stop_on_no_progress=False
            )
        )
        assert result.stop_reason == STOP_MAX_ITERATIONS and result.iterations == 3
        assert result.best_index == 0  # при равенстве и в целом — лучший score, более ранняя попытка

    def test_without_scores_best_is_last_and_no_progress_never_triggers(self):
        loop = ScriptedLoop([bad(None), bad(None), bad(None)])
        result = run(run_evaluator_optimizer("t", loop.generate, loop.evaluate, max_iterations=3))
        assert result.stop_reason == STOP_MAX_ITERATIONS
        assert result.output == "draft-3" and result.best_index == 2

    def test_generate_error_keeps_earlier_attempts(self):
        calls = {"n": 0}

        async def generate(task, previous):
            calls["n"] += 1
            if calls["n"] == 2:
                raise TimeoutError("модель не ответила")
            return "draft-1"

        loop = ScriptedLoop([bad(0.4)])
        result = run(run_evaluator_optimizer("t", generate, loop.evaluate, max_iterations=3))
        assert not result.ok and result.stop_reason == STOP_STEP_ERROR
        assert result.error == "TimeoutError: модель не ответила"
        assert result.output == "draft-1" and result.iterations == 1

    def test_evaluate_error_on_first_iteration_gives_no_output(self):
        async def evaluate(task, candidate):
            raise RuntimeError("оценщик упал")

        loop = ScriptedLoop([])
        result = run(run_evaluator_optimizer("t", loop.generate, evaluate))
        assert result.stop_reason == STOP_STEP_ERROR
        assert result.output is None and result.best_index is None and result.iterations == 0

    def test_max_iterations_validation(self):
        loop = ScriptedLoop([GOOD])
        with pytest.raises(ValueError):
            run(run_evaluator_optimizer("t", loop.generate, loop.evaluate, max_iterations=0))

    def test_gate_evaluator_turns_gate_into_feedback(self):
        evaluate = gate_evaluator(not_empty_gate)
        rejected = run(evaluate("t", ""))
        assert not rejected.accepted and rejected.feedback == "пустой ответ"
        assert run(evaluate("t", "текст")).accepted

    def test_gate_as_evaluator_in_loop(self):
        drafts = iter(["", "", "готово"])

        async def generate(task, previous):
            return next(drafts)

        result = run(run_evaluator_optimizer("t", generate, gate_evaluator(not_empty_gate), max_iterations=4))
        assert result.ok and result.iterations == 3 and result.output == "готово"


# --------------------------------------------------------------------------
# Интеграция с настоящим OutputContract курса 6
# --------------------------------------------------------------------------


@pytest.mark.integration
class TestWithRealContract:
    """Нужны выполненные задания курса 6 (OutputContract.parse/validate). Сети нет."""

    def test_chain_gate_with_pydantic_contract(self):
        from pydantic import BaseModel

        from app.structured.contract import OutputContract

        class Sections(BaseModel):
            sections: list[str]

        contract = OutputContract(name="tender_sections", version="1.0", schema=Sections)
        gate = contract_gate(contract)
        good = gate('{"sections": ["scope", "price"]}')
        assert good.ok and good.value.sections == ["scope", "price"]
        assert gate('{"sections": "scope"}').reason == GATE_VALIDATION
        assert gate("не json").reason == GATE_PARSE
