from __future__ import annotations

import copy
import json
from types import SimpleNamespace
from typing import Any

import pytest

from app.agents.support_graph import (
    NODE_CHECK,
    NODE_CLASSIFY,
    NODE_ESCALATE,
    NODE_GENERATE,
    OUTCOME_ANSWERED,
    OUTCOME_ESCALATED,
    REASON_CHECK_FAILED,
    REASON_INTENT,
    ROUTE_DONE,
    ROUTE_ESCALATE,
    SupportConfig,
    SupportDeps,
    build_answer_prompt,
    build_support_builder,
    build_support_graph,
    check_node,
    classify_node,
    escalate_node,
    generate_node,
    merge_chunks,
    retrieve_node,
    retrieve_node_name,
    route_after_check,
    route_after_classify,
    run_support,
)
from app.rag.retriever import RetrievedChunk
from app.routing.classifier import UNKNOWN_INTENT
from app.structured.contract import ContractValidationError, GenerationRequest, LLMResponse, ParseError

# --------------------------------------------------------------------------
# Fake-зависимости: без сети, без ключей, без реальных моделей
# --------------------------------------------------------------------------

GOOD_ANSWER = json.dumps({"answer": "Возврат оформляется в течение 5 дней.", "sources": ["kb/refunds.md"]})


class FakeClassifier:
    def __init__(self, intent: str | None = "refund", error: Exception | None = None):
        self.intent = intent
        self.error = error
        self.texts: list[str] = []

    def predict(self, text: str) -> Any:
        self.texts.append(text)
        if self.error is not None:
            raise self.error
        return SimpleNamespace(intent=self.intent, complexity="simple")


class FakeRetriever:
    def __init__(self, chunks: list[RetrievedChunk] | None = None, error: Exception | None = None):
        self.chunks = chunks or []
        self.error = error
        self.calls: list[tuple[str, int]] = []

    def retrieve(self, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        self.calls.append((query, top_k))
        if self.error is not None:
            raise self.error
        return list(self.chunks)


class ScriptedLLM:
    """LLMClient со скриптом: отдаёт ответы по очереди, записывает запросы."""

    def __init__(self, texts: list[str], input_tokens: int = 100, output_tokens: int = 20):
        self.texts = list(texts)
        self.requests: list[GenerationRequest] = []
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens

    def complete(self, request: GenerationRequest) -> LLMResponse:
        self.requests.append(request)
        text = self.texts.pop(0)
        return LLMResponse(text=text, input_tokens=self.input_tokens, output_tokens=self.output_tokens, model="fake")


class MiniContract:
    """Мини-контракт: JSON с непустым answer и списком sources. Не зависит от заданий курса 6."""

    contract_id = "support_answer@1"

    def parse(self, raw_text: str) -> Any:
        try:
            return json.loads(raw_text.strip())
        except ValueError as exc:
            raise ParseError(f"not json: {exc}") from exc

    def validate(self, data: Any) -> Any:
        errors = []
        if not isinstance(data, dict) or not str(data.get("answer", "")).strip():
            errors.append("answer: required")
        if not isinstance(data, dict) or not isinstance(data.get("sources"), list):
            errors.append("sources: must be a list")
        if errors:
            raise ContractValidationError("invalid answer", errors)
        return data


def chunk(text: str, source: str, score: float) -> RetrievedChunk:
    return RetrievedChunk(text=text, source=source, score=score)


def make_deps(
    *,
    classifier: FakeClassifier | None = None,
    retrievers: dict[str, FakeRetriever] | None = None,
    llm: ScriptedLLM | None = None,
    config: SupportConfig | None = None,
) -> SupportDeps:
    return SupportDeps(
        classifier=classifier or FakeClassifier(),
        retrievers=retrievers if retrievers is not None else {"kb": FakeRetriever([chunk("Возврат за 5 дней", "kb/refunds.md", 0.9)])},
        llm=llm or ScriptedLLM([GOOD_ANSWER]),
        contract=MiniContract(),
        config=config or SupportConfig(),
    )


# --------------------------------------------------------------------------
# Упражнение 1: reducer, узлы и маршруты (LangGraph в этих тестах не нужен)
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestMergeChunks:
    def test_union_without_duplicates(self):
        a = [chunk("A", "s1", 0.5)]
        b = [chunk("A", "s1", 0.5), chunk("B", "s2", 0.7)]
        merged = merge_chunks(a, b)
        assert [(c.source, c.text) for c in merged] == [("s2", "B"), ("s1", "A")]

    def test_sorted_by_score_desc(self):
        merged = merge_chunks([chunk("low", "a", 0.1)], [chunk("high", "b", 0.9), chunk("mid", "c", 0.5)])
        assert [c.score for c in merged] == [0.9, 0.5, 0.1]

    def test_order_of_branches_does_not_matter(self):
        left = [chunk("x", "kb", 0.8), chunk("y", "kb", 0.4)]
        right = [chunk("z", "tickets", 0.8), chunk("x", "kb", 0.8)]
        assert merge_chunks(left, right) == merge_chunks(right, left)

    def test_same_text_from_different_sources_is_kept(self):
        merged = merge_chunks([chunk("same", "kb", 0.5)], [chunk("same", "tickets", 0.5)])
        assert len(merged) == 2

    def test_empty_sides(self):
        assert merge_chunks([], []) == []
        only = [chunk("A", "s", 0.3)]
        assert merge_chunks([], only) == only
        assert merge_chunks(only, []) == only

    def test_does_not_mutate_inputs(self):
        left = [chunk("b", "s", 0.1)]
        right = [chunk("a", "s", 0.9)]
        left_copy, right_copy = list(left), list(right)
        merge_chunks(left, right)
        assert left == left_copy and right == right_copy


@pytest.mark.unit
class TestNodes:
    def test_classify_returns_only_changes(self):
        classifier = FakeClassifier(intent="refund")
        update = classify_node({"question": "Где мои деньги?"}, make_deps(classifier=classifier))
        assert update == {"intent": "refund", "trace": [NODE_CLASSIFY]}
        assert classifier.texts == ["Где мои деньги?"]

    @pytest.mark.parametrize("label", [None, ""])
    def test_classify_empty_label_is_unknown(self, label):
        update = classify_node({"question": "?"}, make_deps(classifier=FakeClassifier(intent=label)))
        assert update["intent"] == UNKNOWN_INTENT

    def test_classify_error_is_unknown_not_exception(self):
        deps = make_deps(classifier=FakeClassifier(error=RuntimeError("embedder down")))
        update = classify_node({"question": "?"}, deps)
        assert update["intent"] == UNKNOWN_INTENT
        assert update["trace"] == [NODE_CLASSIFY]

    def test_retrieve_returns_chunks_and_uses_top_k(self):
        found = [chunk("Возврат за 5 дней", "kb/refunds.md", 0.9)]
        retriever = FakeRetriever(found)
        update = retrieve_node({"question": "возврат"}, "kb", retriever, SupportConfig(top_k=2))
        assert update == {"chunks": found, "trace": ["retrieve_kb"]}
        assert retriever.calls == [("возврат", 2)]

    def test_retrieve_error_degrades_to_errors_field(self):
        retriever = FakeRetriever(error=TimeoutError("qdrant"))
        update = retrieve_node({"question": "q"}, "tickets", retriever, SupportConfig())
        assert "chunks" not in update
        assert update["trace"] == ["retrieve_tickets"]
        assert len(update["errors"]) == 1
        assert "retrieve_tickets" in update["errors"][0] and "TimeoutError" in update["errors"][0]

    def test_generate_calls_llm_with_prompt_and_counts_usage(self):
        llm = ScriptedLLM([GOOD_ANSWER], input_tokens=120, output_tokens=30)
        deps = make_deps(llm=llm, config=SupportConfig(model="small-local"))
        chunks = [chunk("Возврат за 5 дней", "kb/refunds.md", 0.9)]
        update = generate_node({"question": "Как вернуть деньги?", "chunks": chunks}, deps)
        assert update == {
            "draft": GOOD_ANSWER,
            "llm_calls": 1,
            "input_tokens": 120,
            "output_tokens": 30,
            "trace": [NODE_GENERATE],
        }
        (request,) = llm.requests
        assert request.prompt == build_answer_prompt("Как вернуть деньги?", chunks)
        assert request.contract_name == "support_answer"
        assert request.contract_version == "1"
        assert request.model == "small-local"

    def test_generate_without_chunks_still_works(self):
        llm = ScriptedLLM([GOOD_ANSWER])
        update = generate_node({"question": "q"}, make_deps(llm=llm))
        assert update["draft"] == GOOD_ANSWER
        assert "релевантных документов не найдено" in llm.requests[0].prompt

    def test_check_ok_sets_answer_and_outcome(self):
        update = check_node({"draft": GOOD_ANSWER}, make_deps())
        assert update == {
            "check_ok": True,
            "check_errors": [],
            "answer": "Возврат оформляется в течение 5 дней.",
            "outcome": OUTCOME_ANSWERED,
            "trace": [NODE_CHECK],
        }

    def test_check_parse_error(self):
        update = check_node({"draft": "это не JSON"}, make_deps())
        assert update["check_ok"] is False
        assert len(update["check_errors"]) == 1
        assert "answer" not in update and "outcome" not in update
        assert update["trace"] == [NODE_CHECK]

    def test_check_validation_errors_are_listed(self):
        update = check_node({"draft": json.dumps({"answer": ""})}, make_deps())
        assert update["check_ok"] is False
        assert update["check_errors"] == ["answer: required", "sources: must be a list"]

    def test_check_missing_draft_fails_not_crashes(self):
        update = check_node({}, make_deps())
        assert update["check_ok"] is False

    def test_escalate_by_intent(self):
        update = escalate_node({"intent": "legal"}, make_deps())
        assert update["outcome"] == OUTCOME_ESCALATED
        assert update["escalation_reason"] == REASON_INTENT
        assert update["answer"] == SupportConfig().escalation_message
        assert update["trace"] == [NODE_ESCALATE]

    def test_escalate_after_failed_check(self):
        update = escalate_node({"intent": "refund", "check_ok": False}, make_deps())
        assert update["escalation_reason"] == REASON_CHECK_FAILED

    def test_escalate_uses_configured_message(self):
        deps = make_deps(config=SupportConfig(escalation_message="Свяжитесь с менеджером"))
        assert escalate_node({"intent": "legal"}, deps)["answer"] == "Свяжитесь с менеджером"

    def test_nodes_do_not_mutate_state(self):
        state = {
            "question": "q",
            "chunks": [chunk("A", "s", 0.5)],
            "draft": GOOD_ANSWER,
            "trace": ["classify"],
            "intent": "refund",
        }
        before = copy.deepcopy(state)
        deps = make_deps()
        classify_node(state, deps)
        retrieve_node(state, "kb", FakeRetriever([chunk("B", "s", 0.1)]), deps.config)
        generate_node(state, deps)
        check_node(state, deps)
        escalate_node(state, deps)
        assert state == before


@pytest.mark.unit
class TestRouting:
    def test_escalate_intents_skip_retrieval(self):
        deps = make_deps()
        for intent in ("legal", "complaint", UNKNOWN_INTENT):
            assert route_after_classify({"intent": intent}, deps) == [NODE_ESCALATE]

    def test_missing_intent_is_treated_as_unknown(self):
        assert route_after_classify({}, make_deps()) == [NODE_ESCALATE]

    def test_regular_intent_fans_out_to_all_retrievers(self):
        deps = make_deps(retrievers={"kb": FakeRetriever(), "tickets": FakeRetriever()})
        assert route_after_classify({"intent": "refund"}, deps) == ["retrieve_kb", "retrieve_tickets"]

    def test_custom_escalate_intents(self):
        deps = make_deps(config=SupportConfig(escalate_intents=frozenset({"vip"})))
        assert route_after_classify({"intent": "vip"}, deps) == [NODE_ESCALATE]
        assert route_after_classify({"intent": "legal"}, deps) == ["retrieve_kb"]

    def test_route_after_check(self):
        assert route_after_check({"check_ok": True}) == ROUTE_DONE
        assert route_after_check({"check_ok": False}) == ROUTE_ESCALATE
        assert route_after_check({}) == ROUTE_ESCALATE

    def test_retrieve_node_name(self):
        assert retrieve_node_name("kb") == "retrieve_kb"


# --------------------------------------------------------------------------
# Упражнение 2: сборка и прогон графа (нужен установленный langgraph)
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestGraph:
    def test_happy_path(self):
        retriever = FakeRetriever([chunk("Возврат за 5 дней", "kb/refunds.md", 0.9)])
        llm = ScriptedLLM([GOOD_ANSWER], input_tokens=100, output_tokens=20)
        graph = build_support_graph(make_deps(retrievers={"kb": retriever}, llm=llm))
        result = run_support(graph, "Как вернуть деньги?")
        assert result["outcome"] == OUTCOME_ANSWERED
        assert result["answer"] == "Возврат оформляется в течение 5 дней."
        assert result["intent"] == "refund"
        assert result["trace"] == [NODE_CLASSIFY, "retrieve_kb", NODE_GENERATE, NODE_CHECK]
        assert result["llm_calls"] == 1
        assert (result["input_tokens"], result["output_tokens"]) == (100, 20)
        assert retriever.calls == [("Как вернуть деньги?", 3)]
        assert "escalation_reason" not in result

    def test_escalation_by_intent_skips_retrieval_and_llm(self):
        retriever = FakeRetriever([chunk("x", "kb", 0.5)])
        llm = ScriptedLLM([])
        graph = build_support_graph(
            make_deps(classifier=FakeClassifier(intent="legal"), retrievers={"kb": retriever}, llm=llm)
        )
        result = run_support(graph, "Подаём в суд")
        assert result["outcome"] == OUTCOME_ESCALATED
        assert result["escalation_reason"] == REASON_INTENT
        assert result["trace"] == [NODE_CLASSIFY, NODE_ESCALATE]
        assert retriever.calls == []
        assert llm.requests == []
        assert result.get("llm_calls", 0) == 0

    def test_classifier_failure_escalates(self):
        graph = build_support_graph(make_deps(classifier=FakeClassifier(error=RuntimeError("down"))))
        result = run_support(graph, "вопрос")
        assert result["intent"] == UNKNOWN_INTENT
        assert result["outcome"] == OUTCOME_ESCALATED
        assert result["escalation_reason"] == REASON_INTENT

    def test_failed_check_escalates_and_keeps_errors(self):
        llm = ScriptedLLM(['{"answer": ""}'])
        graph = build_support_graph(make_deps(llm=llm))
        result = run_support(graph, "Как вернуть деньги?")
        assert result["outcome"] == OUTCOME_ESCALATED
        assert result["escalation_reason"] == REASON_CHECK_FAILED
        assert result["check_ok"] is False
        assert result["check_errors"] == ["answer: required", "sources: must be a list"]
        assert result["trace"] == [NODE_CLASSIFY, "retrieve_kb", NODE_GENERATE, NODE_CHECK, NODE_ESCALATE]
        assert len(llm.requests) == 1  # в версии 3.1 повторной попытки нет

    def test_parallel_retrievers_merge_without_overwriting(self):
        kb = FakeRetriever([chunk("Возврат за 5 дней", "kb/refunds.md", 0.9), chunk("общее", "kb/faq.md", 0.2)])
        tickets = FakeRetriever([chunk("Прошлый случай возврата", "jira/SUP-1", 0.6), chunk("общее", "kb/faq.md", 0.2)])
        llm = ScriptedLLM([GOOD_ANSWER])
        graph = build_support_graph(make_deps(retrievers={"kb": kb, "tickets": tickets}, llm=llm))
        result = run_support(graph, "возврат")
        assert [c.source for c in result["chunks"]] == ["kb/refunds.md", "jira/SUP-1", "kb/faq.md"]
        assert set(result["trace"]) == {NODE_CLASSIFY, "retrieve_kb", "retrieve_tickets", NODE_GENERATE, NODE_CHECK}
        assert result["trace"][0] == NODE_CLASSIFY and result["trace"][-2:] == [NODE_GENERATE, NODE_CHECK]
        prompt = llm.requests[0].prompt
        assert "Возврат за 5 дней" in prompt and "Прошлый случай возврата" in prompt
        assert prompt.count("общее") == 1  # дубликат из двух веток склеен reducer-ом
        assert len(llm.requests) == 1      # generate ждёт обе ветки и запускается один раз

    def test_one_retriever_down_still_answers(self):
        kb = FakeRetriever([chunk("Возврат за 5 дней", "kb/refunds.md", 0.9)])
        tickets = FakeRetriever(error=TimeoutError("jira"))
        graph = build_support_graph(make_deps(retrievers={"kb": kb, "tickets": tickets}))
        result = run_support(graph, "возврат")
        assert result["outcome"] == OUTCOME_ANSWERED
        assert [c.source for c in result["chunks"]] == ["kb/refunds.md"]
        assert len(result["errors"]) == 1 and "retrieve_tickets" in result["errors"][0]

    def test_all_retrievers_down_generates_without_context(self):
        llm = ScriptedLLM([GOOD_ANSWER])
        graph = build_support_graph(make_deps(retrievers={"kb": FakeRetriever(error=OSError("net"))}, llm=llm))
        result = run_support(graph, "возврат")
        assert "chunks" not in result or result["chunks"] == []
        assert "релевантных документов не найдено" in llm.requests[0].prompt

    def test_runs_do_not_share_state(self):
        llm = ScriptedLLM([GOOD_ANSWER, GOOD_ANSWER])
        graph = build_support_graph(make_deps(llm=llm))
        first = run_support(graph, "первый")
        second = run_support(graph, "второй")
        assert first["trace"] == second["trace"]
        assert second["llm_calls"] == 1
        assert llm.requests[1].prompt.endswith("Вопрос: второй")

    def test_structure_nodes_and_edges(self):
        deps = make_deps(retrievers={"kb": FakeRetriever(), "tickets": FakeRetriever()})
        graph = build_support_graph(deps)
        drawable = graph.get_graph()
        assert set(drawable.nodes) == {
            "__start__",
            NODE_CLASSIFY,
            "retrieve_kb",
            "retrieve_tickets",
            NODE_GENERATE,
            NODE_CHECK,
            NODE_ESCALATE,
            "__end__",
        }
        edges = {(e.source, e.target) for e in drawable.edges}
        assert ("__start__", NODE_CLASSIFY) in edges
        assert (NODE_CLASSIFY, NODE_ESCALATE) in edges
        assert (NODE_CLASSIFY, "retrieve_kb") in edges and (NODE_CLASSIFY, "retrieve_tickets") in edges
        assert ("retrieve_kb", NODE_GENERATE) in edges and ("retrieve_tickets", NODE_GENERATE) in edges
        assert (NODE_GENERATE, NODE_CHECK) in edges
        assert (NODE_CHECK, NODE_ESCALATE) in edges and (NODE_CHECK, "__end__") in edges
        assert (NODE_ESCALATE, "__end__") in edges

    def test_mermaid_export_contains_nodes(self):
        mermaid = build_support_graph(make_deps()).get_graph().draw_mermaid()
        for name in (NODE_CLASSIFY, "retrieve_kb", NODE_GENERATE, NODE_CHECK, NODE_ESCALATE):
            assert name in mermaid

    def test_builder_is_not_compiled_and_can_be_extended(self):
        builder = build_support_builder(make_deps())
        assert hasattr(builder, "compile") and not hasattr(builder, "invoke")
        builder.add_node("extra", lambda state: {"trace": ["extra"]})
        assert "extra" in builder.nodes

    def test_builder_requires_retrievers(self):
        with pytest.raises(ValueError):
            build_support_builder(make_deps(retrievers={}))

    def test_nodes_get_dependencies_not_globals(self):
        # Два графа с разными зависимостями не мешают друг другу.
        llm_a = ScriptedLLM([GOOD_ANSWER])
        llm_b = ScriptedLLM([GOOD_ANSWER])
        graph_a = build_support_graph(make_deps(llm=llm_a))
        graph_b = build_support_graph(make_deps(llm=llm_b))
        run_support(graph_a, "a")
        assert len(llm_a.requests) == 1 and llm_b.requests == []
        run_support(graph_b, "b")
        assert len(llm_b.requests) == 1

    def test_checkpointer_is_passed_to_compile(self):
        from langgraph.checkpoint.memory import InMemorySaver

        saver = InMemorySaver()
        graph = build_support_graph(make_deps(), checkpointer=saver)
        config = {"configurable": {"thread_id": "t-1"}}
        run_support(graph, "Как вернуть деньги?", config=config)
        snapshot = graph.get_state(config)
        assert snapshot.values["outcome"] == OUTCOME_ANSWERED


@pytest.mark.integration
class TestWithRealContract:
    """Нужны выполненные задания курса 6 (OutputContract.parse/validate). Сеть не нужна."""

    def test_graph_with_output_contract(self):
        from pydantic import BaseModel

        from app.structured.contract import OutputContract

        class Answer(BaseModel):
            answer: str
            sources: list[str]

        try:
            contract = OutputContract(name="support_answer", version="1", schema=Answer)
            checked = contract.validate(contract.parse(GOOD_ANSWER))
            if checked is None:  # скелет курса 6: метод вернул None
                pytest.skip("OutputContract из курса 6 ещё не реализован")
        except (NotImplementedError, TypeError, AttributeError):
            pytest.skip("OutputContract из курса 6 ещё не реализован")
        deps = SupportDeps(
            classifier=FakeClassifier(),
            retrievers={"kb": FakeRetriever([chunk("Возврат за 5 дней", "kb/refunds.md", 0.9)])},
            llm=ScriptedLLM([GOOD_ANSWER]),
            contract=contract,
        )
        result = run_support(build_support_graph(deps), "Как вернуть деньги?")
        assert result["outcome"] == OUTCOME_ANSWERED
        assert result["answer"] == "Возврат оформляется в течение 5 дней."
