import json

import pytest

from app.agents.multi.messages import (
    BASIS_ESTIMATE,
    BASIS_INFERENCE,
    BASIS_SOURCED,
    CONFIDENCE_INFLATED,
    CONFIDENCE_TOO_HIGH,
    DEPTH_EXCEEDED,
    DUPLICATE_CONTEXT_KEY,
    DUPLICATE_SOURCE,
    EMPTY_OBJECTIVE,
    EMPTY_RESULT,
    ERROR_MISSING,
    MAX_HANDOFF_DEPTH,
    SELF_ADDRESSED,
    SOURCE_MISSING,
    STATUS_FAILED,
    STATUS_OK,
    STATUS_PARTIAL,
    UNKNOWN_SOURCE,
    ContextItem,
    Finding,
    HandoffDepthError,
    ResultMessage,
    Source,
    TaskMessage,
    build_subagent_context,
    call_agent,
    check_result_rules,
    check_task_rules,
    compact_result,
    to_subtask,
    validate_message,
    verified_findings,
)


class WordCounter:
    """Счётчик для тестов: один токен на слово. Детерминирован и не зависит от других заданий."""

    def count(self, text: str) -> int:
        return len(text.split())


COUNTER = WordCounter()


def make_task(**kw) -> TaskMessage:
    base = dict(
        task_id="t1",
        sender="supervisor",
        recipient="researcher",
        objective="Найти выручку конкурента за 2025 год",
    )
    base.update(kw)
    return TaskMessage(**base)


def make_finding(claim="Выручка 12 млрд руб.", basis=BASIS_SOURCED, confidence=0.9, source_ids=("s1",)) -> Finding:
    return Finding(claim=claim, basis=basis, confidence=confidence, source_ids=list(source_ids))


def make_source(sid="s1") -> Source:
    return Source(id=sid, kind="document", ref=f"doc-{sid}")


def make_result(**kw) -> ResultMessage:
    base = dict(
        task_id="t1",
        sender="researcher",
        status=STATUS_OK,
        summary="Выручка найдена",
        findings=[make_finding()],
        sources=[make_source()],
        confidence=0.9,
    )
    base.update(kw)
    return ResultMessage(**base)


def types(errors) -> list[str]:
    return [e.error_type for e in errors]


# --------------------------------------------------------------------------
# Схема и семантика
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestSchemaStage:
    def test_valid_result_dict_passes(self):
        payload = make_result().model_dump(mode="json")
        outcome = validate_message(ResultMessage, payload)
        assert outcome.ok
        assert isinstance(outcome.value, ResultMessage)

    def test_valid_task_json_text_passes(self):
        text = make_task().model_dump_json()
        outcome = validate_message(TaskMessage, text)
        assert outcome.ok
        assert outcome.value.recipient == "researcher"

    def test_unknown_field_is_schema_error_with_path(self):
        payload = make_result().model_dump(mode="json")
        payload["guess"] = "примерно 10 млрд"
        outcome = validate_message(ResultMessage, payload)
        assert not outcome.ok
        assert "$.guess" in outcome.paths

    def test_wrong_basis_is_schema_error(self):
        payload = make_result().model_dump(mode="json")
        payload["findings"][0]["basis"] = "rumor"
        outcome = validate_message(ResultMessage, payload)
        assert not outcome.ok
        assert "$.findings[0].basis" in outcome.paths

    def test_confidence_out_of_range(self):
        payload = make_result().model_dump(mode="json")
        payload["confidence"] = 1.5
        outcome = validate_message(ResultMessage, payload)
        assert "$.confidence" in outcome.paths

    def test_garbage_text_does_not_raise(self):
        outcome = validate_message(ResultMessage, "это не JSON")
        assert not outcome.ok

    def test_semantic_not_run_when_schema_fails(self):
        payload = make_result(findings=[make_finding(source_ids=("nope",))]).model_dump(mode="json")
        payload["extra"] = 1
        outcome = validate_message(ResultMessage, payload)
        assert all(e.error_type != UNKNOWN_SOURCE for e in outcome.errors)

    def test_semantic_errors_keep_value(self):
        task = make_task(recipient="supervisor")
        outcome = validate_message(TaskMessage, task.model_dump(mode="json"))
        assert not outcome.ok
        assert outcome.value is not None
        assert SELF_ADDRESSED in types(outcome.errors)


@pytest.mark.unit
class TestResultRules:
    def test_clean_result_has_no_errors(self):
        assert check_result_rules(make_result()) == ()

    def test_unknown_source(self):
        res = make_result(findings=[make_finding(source_ids=("s1", "s9"))])
        errors = check_result_rules(res)
        assert types(errors) == [UNKNOWN_SOURCE]
        assert errors[0].path == "$.findings[0].source_ids[1]"

    def test_duplicate_source_from_second_occurrence(self):
        res = make_result(sources=[make_source("s1"), make_source("s1")])
        errors = check_result_rules(res)
        assert types(errors) == [DUPLICATE_SOURCE]
        assert errors[0].path == "$.sources[1].id"

    def test_sourced_without_sources(self):
        res = make_result(findings=[make_finding(source_ids=())])
        errors = check_result_rules(res)
        assert types(errors) == [SOURCE_MISSING]
        assert errors[0].path == "$.findings[0].source_ids"

    def test_estimate_cannot_be_confident(self):
        """Случай из истории: «оценил примерно» с уверенностью 0.9 не должен проходить."""
        res = make_result(
            findings=[make_finding("Выручка конкурента около 5 млрд", BASIS_ESTIMATE, 0.9, ())],
            sources=[],
            confidence=0.9,
        )
        errors = check_result_rules(res)
        assert types(errors) == [CONFIDENCE_TOO_HIGH]
        assert errors[0].path == "$.findings[0].confidence"

    def test_estimate_at_limit_is_allowed(self):
        res = make_result(
            findings=[make_finding("Оценка", BASIS_INFERENCE, 0.6, ())], sources=[], confidence=0.6
        )
        assert check_result_rules(res) == ()

    def test_failed_requires_error(self):
        res = ResultMessage(task_id="t1", sender="researcher", status=STATUS_FAILED)
        assert types(check_result_rules(res)) == [ERROR_MISSING]
        res2 = ResultMessage(task_id="t1", sender="researcher", status=STATUS_FAILED, error="  ")
        assert types(check_result_rules(res2)) == [ERROR_MISSING]

    def test_ok_requires_findings_but_partial_does_not(self):
        ok = ResultMessage(task_id="t1", sender="researcher", status=STATUS_OK)
        assert types(check_result_rules(ok)) == [EMPTY_RESULT]
        partial = ResultMessage(
            task_id="t1", sender="researcher", status=STATUS_PARTIAL, open_questions=["Нет доступа к CRM"]
        )
        assert check_result_rules(partial) == ()

    def test_confidence_cannot_exceed_best_finding(self):
        res = make_result(findings=[make_finding(confidence=0.5)], confidence=0.8)
        errors = check_result_rules(res)
        assert types(errors) == [CONFIDENCE_INFLATED]
        assert errors[0].path == "$.confidence"

    def test_error_order_follows_findings(self):
        res = make_result(
            findings=[
                make_finding(source_ids=("zz",)),
                make_finding(basis=BASIS_ESTIMATE, confidence=0.9, source_ids=()),
            ],
            confidence=0.9,
        )
        assert types(check_result_rules(res)) == [UNKNOWN_SOURCE, CONFIDENCE_TOO_HIGH]


@pytest.mark.unit
class TestTaskRules:
    def test_clean_task(self):
        assert check_task_rules(make_task()) == ()

    def test_blank_objective(self):
        errors = check_task_rules(make_task(objective="   "))
        assert types(errors) == [EMPTY_OBJECTIVE]
        assert errors[0].path == "$.objective"

    def test_self_addressed(self):
        errors = check_task_rules(make_task(recipient="supervisor"))
        assert types(errors) == [SELF_ADDRESSED]

    def test_depth_limit_is_inclusive(self):
        assert check_task_rules(make_task(handoff_depth=MAX_HANDOFF_DEPTH)) == ()
        errors = check_task_rules(make_task(handoff_depth=MAX_HANDOFF_DEPTH + 1))
        assert types(errors) == [DEPTH_EXCEEDED]
        assert check_task_rules(make_task(handoff_depth=5), max_depth=5) == ()

    def test_duplicate_context_key(self):
        ctx = [ContextItem(key="order", text="a"), ContextItem(key="x", text="b"), ContextItem(key="order", text="c")]
        errors = check_task_rules(make_task(context=ctx))
        assert types(errors) == [DUPLICATE_CONTEXT_KEY]
        assert errors[0].path == "$.context[2].key"


# --------------------------------------------------------------------------
# Минимальный контекст
# --------------------------------------------------------------------------


def item(key, words, priority=0, pinned=False) -> ContextItem:
    return ContextItem(key=key, text=" ".join(["w"] * words), priority=priority, pinned=pinned)


@pytest.mark.unit
class TestBuildContext:
    def test_everything_fits(self):
        items = [item("a", 3), item("b", 4)]
        pkg = build_subagent_context(items, 10, counter=COUNTER)
        assert [i.key for i in pkg.items] == ["a", "b"]
        assert pkg.tokens == 7
        assert pkg.dropped == ()
        assert not pkg.over_budget

    def test_priority_wins_but_order_is_preserved(self):
        items = [item("low", 5, priority=1), item("high", 5, priority=9), item("mid", 5, priority=5)]
        pkg = build_subagent_context(items, 10, counter=COUNTER)
        assert [i.key for i in pkg.items] == ["high", "mid"]
        assert pkg.dropped == ("low",)
        assert pkg.tokens == 10

    def test_equal_priority_prefers_earlier(self):
        items = [item("first", 6), item("second", 6)]
        pkg = build_subagent_context(items, 6, counter=COUNTER)
        assert [i.key for i in pkg.items] == ["first"]
        assert pkg.dropped == ("second",)

    def test_skips_item_that_does_not_fit_but_takes_smaller(self):
        items = [item("big", 8, priority=9), item("small", 2, priority=1)]
        pkg = build_subagent_context(items, 5, counter=COUNTER)
        assert [i.key for i in pkg.items] == ["small"]
        assert pkg.dropped == ("big",)

    def test_pinned_always_included_and_reduces_room(self):
        items = [item("pin", 4, pinned=True), item("a", 4, priority=5), item("b", 1, priority=1)]
        pkg = build_subagent_context(items, 6, counter=COUNTER)
        assert [i.key for i in pkg.items] == ["pin", "b"]
        assert pkg.dropped == ("a",)
        assert pkg.tokens == 5

    def test_pinned_over_budget_is_flagged_not_dropped(self):
        pkg = build_subagent_context([item("pin", 9, pinned=True), item("a", 1)], 5, counter=COUNTER)
        assert [i.key for i in pkg.items] == ["pin"]
        assert pkg.over_budget
        assert pkg.tokens == 9
        assert pkg.dropped == ("a",)

    def test_duplicate_keys_collapse_to_higher_priority_then_later(self):
        items = [item("k", 1, priority=1), item("k", 2, priority=5), item("k", 3, priority=5)]
        pkg = build_subagent_context(items, 10, counter=COUNTER)
        assert len(pkg.items) == 1
        assert pkg.items[0].text == "w w w"
        assert pkg.dropped == ()

    def test_zero_budget_and_negative_budget(self):
        pkg = build_subagent_context([item("a", 1)], 0, counter=COUNTER)
        assert pkg.items == () and pkg.dropped == ("a",) and pkg.tokens == 0
        with pytest.raises(ValueError):
            build_subagent_context([], -1, counter=COUNTER)

    def test_empty_text_is_free(self):
        pkg = build_subagent_context([ContextItem(key="e", text="")], 0, counter=COUNTER)
        assert [i.key for i in pkg.items] == ["e"]


@pytest.mark.unit
class TestToSubtask:
    def parent(self, **kw) -> TaskMessage:
        return make_task(
            task_id="t1", sender="user", recipient="supervisor", constraints=["не раскрывать ПДн"], **kw
        )

    def test_basic_delegation(self):
        sub, pkg = to_subtask(
            self.parent(),
            task_id="t1.1",
            recipient="researcher",
            objective="Найти выручку",
            items=[item("a", 2)],
            budget_tokens=5,
            counter=COUNTER,
        )
        assert sub.sender == "supervisor"
        assert sub.recipient == "researcher"
        assert sub.parent_task_id == "t1"
        assert sub.handoff_depth == 1
        assert [c.key for c in sub.context] == ["a"]
        assert pkg.tokens == 2

    def test_constraints_are_inherited_without_duplicates(self):
        sub, _ = to_subtask(
            self.parent(),
            task_id="t1.1",
            recipient="researcher",
            objective="x",
            items=[],
            budget_tokens=0,
            constraints=["только публичные источники", "не раскрывать ПДн"],
            counter=COUNTER,
        )
        assert sub.constraints == ["не раскрывать ПДн", "только публичные источники"]

    def test_context_respects_budget(self):
        sub, pkg = to_subtask(
            self.parent(),
            task_id="t1.1",
            recipient="researcher",
            objective="x",
            items=[item("a", 5, priority=1), item("b", 5, priority=2)],
            budget_tokens=5,
            counter=COUNTER,
        )
        assert [c.key for c in sub.context] == ["b"]
        assert pkg.dropped == ("a",)

    def test_depth_limit(self):
        deep = self.parent(handoff_depth=MAX_HANDOFF_DEPTH)
        with pytest.raises(HandoffDepthError):
            to_subtask(deep, task_id="t", recipient="r", objective="x", items=[], budget_tokens=0, counter=COUNTER)
        sub, _ = to_subtask(
            deep, task_id="t", recipient="r", objective="x", items=[], budget_tokens=0, counter=COUNTER,
            max_depth=MAX_HANDOFF_DEPTH + 1,
        )
        assert sub.handoff_depth == MAX_HANDOFF_DEPTH + 1

    def test_subtask_passes_validation(self):
        sub, _ = to_subtask(
            self.parent(), task_id="t1.1", recipient="researcher", objective="x", items=[], budget_tokens=0,
            counter=COUNTER,
        )
        assert validate_message(TaskMessage, sub.model_dump(mode="json")).ok


# --------------------------------------------------------------------------
# Сжатие результата и опора на проверенное
# --------------------------------------------------------------------------


def big_result() -> ResultMessage:
    findings = [
        make_finding("оценка А", BASIS_ESTIMATE, 0.6, ()),
        make_finding("факт 1", BASIS_SOURCED, 0.7, ("s1",)),
        make_finding("факт 2", BASIS_SOURCED, 0.95, ("s2",)),
        make_finding("факт 3", BASIS_SOURCED, 0.8, ("s3",)),
    ]
    return ResultMessage(
        task_id="t1",
        sender="researcher",
        status=STATUS_OK,
        summary="s" * 50,
        findings=findings,
        sources=[make_source("s1"), make_source("s2"), make_source("s3"), make_source("s4")],
        confidence=0.95,
        open_questions=["Нет данных за Q4"],
    )


@pytest.mark.unit
class TestCompact:
    def test_keeps_sourced_first_then_best_confidence(self):
        out = compact_result(big_result(), max_findings=2)
        assert [f.claim for f in out.findings] == ["факт 2", "факт 3"]
        assert out.omitted_findings == 2

    def test_original_order_is_kept_among_survivors(self):
        out = compact_result(big_result(), max_findings=3)
        assert [f.claim for f in out.findings] == ["факт 1", "факт 2", "факт 3"]

    def test_sources_follow_findings(self):
        out = compact_result(big_result(), max_findings=1)
        assert [s.id for s in out.sources] == ["s2"]

    def test_open_questions_and_status_survive(self):
        out = compact_result(big_result(), max_findings=1)
        assert out.open_questions == ["Нет данных за Q4"]
        assert out.status == STATUS_OK
        assert out.task_id == "t1" and out.sender == "researcher"

    def test_summary_is_clipped(self):
        out = compact_result(big_result(), max_summary_chars=10)
        assert out.summary == "s" * 10

    def test_confidence_is_lowered_to_best_kept_finding(self):
        res = big_result()
        out = compact_result(res, max_findings=1)
        assert out.confidence == pytest.approx(0.95)
        low = res.model_copy(update={"findings": res.findings[:2], "confidence": 0.7})
        out_low = compact_result(low, max_findings=1)
        assert out_low.confidence == pytest.approx(0.7)
        out_est = compact_result(
            ResultMessage(
                task_id="t", sender="a", status=STATUS_PARTIAL,
                findings=[make_finding("о", BASIS_ESTIMATE, 0.5, ()), make_finding("ф", BASIS_SOURCED, 0.4, ("s1",))],
                sources=[make_source()], confidence=0.5,
            ),
            max_findings=1,
        )
        assert out_est.confidence == pytest.approx(0.4)

    def test_result_is_still_valid_and_input_untouched(self):
        res = big_result()
        before = res.model_dump()
        out = compact_result(res, max_findings=2)
        assert res.model_dump() == before
        assert validate_message(ResultMessage, out.model_dump(mode="json")).ok

    def test_omitted_accumulates(self):
        once = compact_result(big_result(), max_findings=3)
        twice = compact_result(once, max_findings=1)
        assert once.omitted_findings == 1
        assert twice.omitted_findings == 3

    def test_no_findings_keeps_confidence(self):
        res = ResultMessage(task_id="t", sender="a", status=STATUS_PARTIAL, confidence=0.3)
        assert compact_result(res).confidence == pytest.approx(0.3)

    def test_bad_arguments(self):
        with pytest.raises(ValueError):
            compact_result(big_result(), max_findings=0)
        with pytest.raises(ValueError):
            compact_result(big_result(), max_summary_chars=0)


@pytest.mark.unit
class TestVerifiedFindings:
    def test_only_sourced_with_known_sources(self):
        res = ResultMessage.model_construct(
            task_id="t", sender="a", status="ok", summary="", confidence=0.9, open_questions=[],
            omitted_findings=0, error="", schema_version=1,
            findings=[
                make_finding("ok", BASIS_SOURCED, 0.9, ("s1",)),
                make_finding("оценка", BASIS_ESTIMATE, 0.5, ()),
                make_finding("битая ссылка", BASIS_SOURCED, 0.9, ("s7",)),
                make_finding("без источника", BASIS_SOURCED, 0.9, ()),
            ],
            sources=[make_source("s1")],
        )
        assert [f.claim for f in verified_findings(res)] == ["ok"]

    def test_min_confidence(self):
        res = big_result()
        assert [f.claim for f in verified_findings(res, min_confidence=0.8)] == ["факт 2", "факт 3"]
        assert [f.claim for f in verified_findings(res)] == ["факт 1", "факт 2", "факт 3"]


# --------------------------------------------------------------------------
# Граница агента
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestCallAgent:
    def test_happy_path_with_model(self):
        seen = []

        def handler(task):
            seen.append(task)
            return make_result()

        res = call_agent("researcher", handler, make_task())
        assert res.status == STATUS_OK
        assert seen and isinstance(seen[0], TaskMessage)

    def test_handler_may_return_dict_or_json(self):
        payload = make_result().model_dump(mode="json")
        assert call_agent("researcher", lambda t: payload, make_task()).status == STATUS_OK
        assert call_agent("researcher", lambda t: json.dumps(payload), make_task()).status == STATUS_OK

    def test_invalid_task_blocks_handler(self):
        calls = []
        bad = make_task().model_dump(mode="json")
        bad["recipient"] = ""
        res = call_agent("researcher", lambda t: calls.append(t), bad)
        assert calls == []
        assert res.status == STATUS_FAILED
        assert res.task_id == "t1"
        assert res.sender == "researcher"
        assert res.error.startswith("invalid_task: ")
        assert "$.recipient" in res.error

    def test_garbage_payload_gives_unknown_task_id(self):
        res = call_agent("researcher", lambda t: make_result(), "не json")
        assert res.status == STATUS_FAILED
        assert res.task_id == "unknown"
        assert res.error.startswith("invalid_task: ")

    def test_semantic_task_error_blocks_handler(self):
        calls = []
        res = call_agent("researcher", lambda t: calls.append(t), make_task(handoff_depth=MAX_HANDOFF_DEPTH + 1))
        assert calls == []
        assert res.error.startswith("invalid_task: ")
        assert "$.handoff_depth" in res.error

    def test_max_depth_is_passed_through(self):
        res = call_agent("researcher", lambda t: make_result(), make_task(handoff_depth=5), max_depth=5)
        assert res.status == STATUS_OK

    def test_wrong_recipient(self):
        calls = []
        res = call_agent("analyst", lambda t: calls.append(t), make_task())
        assert calls == []
        assert res.status == STATUS_FAILED
        assert res.error == "wrong_recipient: expected analyst, got researcher"
        assert res.task_id == "t1"

    def test_handler_exception_becomes_failed_result(self):
        def handler(task):
            raise TimeoutError("crm timeout")

        res = call_agent("researcher", handler, make_task())
        assert res.status == STATUS_FAILED
        assert res.error == "agent_error: TimeoutError: crm timeout"
        assert res.task_id == "t1" and res.sender == "researcher"

    def test_invalid_result_is_rejected(self):
        """Агент вернул «оценку» с уверенностью 0.9: на границе это отказ, а не данные для аналитика."""
        bad = make_result(
            findings=[make_finding("около 5 млрд", BASIS_ESTIMATE, 0.9, ())], sources=[], confidence=0.9
        )
        res = call_agent("researcher", lambda t: bad, make_task())
        assert res.status == STATUS_FAILED
        assert res.error.startswith("invalid_result: ")
        assert "$.findings[0].confidence" in res.error
        assert res.task_id == "t1"

    def test_non_json_result_is_rejected(self):
        res = call_agent("researcher", lambda t: "готово!", make_task())
        assert res.status == STATUS_FAILED
        assert res.error.startswith("invalid_result: ")

    def test_none_result_is_rejected(self):
        res = call_agent("researcher", lambda t: None, make_task())
        assert res.error.startswith("invalid_result: ")

    def test_task_id_mismatch(self):
        res = call_agent("researcher", lambda t: make_result(task_id="other"), make_task())
        assert res.status == STATUS_FAILED
        assert res.error == "task_id_mismatch: expected t1, got other"
        assert res.task_id == "t1"

    def test_sender_mismatch(self):
        res = call_agent("researcher", lambda t: make_result(sender="analyst"), make_task())
        assert res.status == STATUS_FAILED
        assert res.error == "sender_mismatch: expected researcher, got analyst"

    def test_failed_result_from_agent_passes_through(self):
        failed = ResultMessage(task_id="t1", sender="researcher", status=STATUS_FAILED, error="источник недоступен")
        res = call_agent("researcher", lambda t: failed, make_task())
        assert res.status == STATUS_FAILED
        assert res.error == "источник недоступен"

    def test_pipeline_incident_scenario(self):
        """Исследователь «оценил примерно» -> граница не пускает оценку к аналитику как факт."""
        research_result = make_result(
            findings=[
                make_finding("Выручка конкурента 12 млрд (годовой отчёт)", BASIS_SOURCED, 0.9, ("s1",)),
                make_finding("Выручка филиала около 3 млрд", BASIS_ESTIMATE, 0.5, ()),
            ],
            confidence=0.9,
        )
        res = call_agent("researcher", lambda t: research_result, make_task())
        assert res.status == STATUS_OK
        facts = verified_findings(res)
        assert [f.claim for f in facts] == ["Выручка конкурента 12 млрд (годовой отчёт)"]
