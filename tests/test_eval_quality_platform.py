import asyncio
import json
import random
from types import SimpleNamespace

import numpy as np
import pytest

from app.evaluation import quality_platform as qp
from app.evaluation.cases import MetricScore, SystemVersion
from app.evaluation.datasets import EvalDataset
from app.evaluation.online_eval import (
    InMemoryResultSink,
    OnlineAggregator,
    OnlineBudget,
    OnlineEvaluator,
    OnlineSampler,
    SamplingPolicy,
    SliceTracker,
)
from app.evaluation.quality_platform import (
    DISP_ANSWERED,
    DISP_CLARIFY,
    DISP_ESCALATED,
    DISP_PENDING_REVIEW,
    DISP_REFUSED,
    ModelOutput,
    PlatformConfig,
    PlatformDeps,
    QualityPlatform,
    ResultCollector,
    SupportQuery,
    UnknownTraceError,
    choose_disposition,
)
from app.evaluation.release_gate import EVENT_CANARY_START, ReleaseCandidate, ReleaseGate, ReleaseLog
from app.flywheel.feedback import ADD_ADDED, RATING_DOWN, RATING_UP, FeedbackError, FeedbackStore
from app.flywheel.implicit_signals import (
    EVT_ASSISTANT_ANSWER,
    SIG_ESCALATION,
    ImplicitSignal,
    OutcomeScorer,
    Session,
    SessionEvent,
)
from app.flywheel.llm_labeling import SOURCE_EXPERT, LabelStore
from app.flywheel.loop import STAGE_FIX, STAGE_GATE, STAGE_MEASURE, STAGE_RELEASE, STAGE_TRIAGE, FlywheelLoop, Owners
from app.hitl.confidence import ConfidenceScorer
from app.hitl.escalation import TICKET_RESOLVED, EscalationDesk
from app.hitl.response_envelope import Source
from app.hitl.review_queue import ReviewQueue
from app.hitl.uncertainty import AnswerAction
from app.observability import tracing
from app.observability.quality_alerts import (
    DIM_ALL,
    ROUTE_PAGE,
    ROUTE_TICKET,
    AlertManager,
    QualityRule,
)
from app.observability.tracing import InMemorySink, ManualClock, Tracer, sequential_ids
from app.routing.classifier import Prediction

HOUR = 3600.0
T0 = 10 * HOUR  # начало окна: кратно часу, чтобы окна агрегатора были предсказуемыми

V1 = SystemVersion("refund-v1", "model-a", index_version="idx-1")
V2 = SystemVersion("refund-v2", "model-a", index_version="idx-1")

HIGH_SCORES = (0.95, 0.4, 0.3)       # + согласованные сэмплы и уверенный классификатор -> высокая уверенность
MEDIUM_SCORES = (0.5, 0.45, 0.3)     # средняя уверенность (<0.85): ответ уходит на проверку
LOW_SCORES = (0.2, 0.18, 0.15)       # низкая уверенность: эскалация


@pytest.fixture(autouse=True)
def _reset_tracing_context():
    tracing._current_span.set(None)
    yield
    tracing._current_span.set(None)


# --- fake-объекты -----------------------------------------------------------------------------------------------

class FakeModel:
    """Скриптованная модель. Версия V2 (канарейка) отвечает на возвраты устаревшими условиями, но без единой ошибки."""

    def __init__(self):
        self.canary_on = False
        self.calls = []

    def answer(self, query):
        self.calls.append(query)
        if "СБОЙ" in query:
            raise TimeoutError("crm timeout")
        system = V2 if self.canary_on and "верн" in query else V1
        text = "Возврат оформляется в течение 14 дней по новому регламенту."
        if system is V2:
            text = "Возврат оформляется в течение 30 дней. УСТАРЕВШИЕ УСЛОВИЯ."
        scores = HIGH_SCORES
        if "странн" in query.lower():
            scores = LOW_SCORES
        elif "договор" in query.lower():
            scores = MEDIUM_SCORES
        return ModelOutput(
            text=text, retrieval_scores=scores, sources=(Source(doc_id="kb-17", title="Регламент возвратов"),),
            contexts=("Регламент возвратов: срок 14 дней.",), model=system.model, input_tokens=900,
            output_tokens=120, cost_rub=0.5, system=system,
        )


class FakeSampler:
    """Согласованные ответы, а на «странные» вопросы модель каждый раз отвечает по-разному."""

    def sample(self, query, seed):
        if "странн" in query.lower():
            return f"ответ {seed} другой"
        return "один и тот же ответ"


class FakeClassifier:
    def predict(self, text):
        return Prediction("simple", "simple", 0.95, "simple", 0.9, False, "refund", 0.95)


class FakeJudge:
    """Fake-судья: критерий «ответ не содержит устаревших условий». Живёт как Scorer раннера (урок 1.2)."""

    name = "judge_pass"

    def __init__(self):
        self.calls = 0

    def __call__(self, case, result):
        self.calls += 1
        ok = "УСТАРЕВШИЕ" not in result.output
        return MetricScore("judge_pass", 1.0 if ok else 0.0, passed=ok, reason="" if ok else "устаревшие условия")


class FakeEmbedder:
    def embed(self, texts):
        rows = []
        for text in texts:
            low = text.lower()
            if "верн" in low:
                rows.append([1.0, 0.0, 0.0])
            elif "оплат" in low or "счёт" in low:
                rows.append([0.0, 1.0, 0.0])
            else:
                rows.append([0.0, 0.0, 1.0])
        return np.array(rows, dtype=float)


def never_run_eval(system, dataset):
    raise AssertionError("в этих сценариях триаж не запускает eval")


def make_env(*, rules=None, config_kwargs=None, review_policy=None, sampler_obj=None, with_extractor=False,
             budget_share=None, eval_cost_rub=0.0):
    clock = ManualClock(T0)
    sink = InMemorySink()
    tracer = Tracer([sink], clock=clock, new_id=sequential_ids("tr"))
    aggregator = OnlineAggregator(HOUR, clock=clock, dimensions=("intent", "risk"), budget_share=budget_share)
    collector = ResultCollector(aggregator)
    judge = FakeJudge()
    evaluator = OnlineEvaluator([judge], collector, clock=clock, eval_cost_rub=eval_cost_rub)
    sampling = OnlineSampler(
        SamplingPolicy(base_rate=1.0), OnlineBudget(share=1.0, estimate_rub=0.01), SliceTracker(clock)
    )
    log = ReleaseLog(V1, clock=clock)
    store = FeedbackStore()
    labels = LabelStore()
    desk = EscalationDesk(clock)
    from app.hitl.review_queue import ReviewPolicy

    queue = ReviewQueue(
        clock, review_policy or ReviewPolicy(confidence_threshold=0.85, spot_check_rate=0.0), random.Random(7)
    )
    loop = FlywheelLoop(
        gate=ReleaseGate(), run_eval=never_run_eval, dataset=EvalDataset("support", ()),
        owners=Owners({STAGE_TRIAGE: "ilya", STAGE_FIX: "ilya", STAGE_GATE: "anna", STAGE_RELEASE: "anna",
                       STAGE_MEASURE: "ilya"}),
        clock=clock, embedder=FakeEmbedder(),
    )
    model = FakeModel()
    resumed = []
    deps = PlatformDeps(
        model=model, tracer=tracer, scorer=ConfidenceScorer(), desk=desk, review_queue=queue,
        sampler=sampler_obj or sampling, results=collector, feedback=store, alerts=AlertManager(clock),
        loop=loop, clock=clock, new_id=sequential_ids("ev"), evaluator=evaluator, labels=labels, release_log=log,
        answer_sampler=FakeSampler(), classifier=FakeClassifier(),
        resume=lambda thread, payload: resumed.append((thread, dict(payload))),
        signal_extractor=SimpleNamespace(
            extract=lambda session: (ImplicitSignal(SIG_ESCALATION, 5.0, trace_id=session.trace_ids[0]),)
        ) if with_extractor else None,
        outcome_scorer=OutcomeScorer() if with_extractor else None,
    )
    rule = QualityRule("judge_pass", "judge_pass", baseline=0.9, tolerance=0.05, min_n=20, dimensions=(DIM_ALL, "intent"))
    config = PlatformConfig(system=V1, rules=tuple(rules) if rules is not None else (rule,), **(config_kwargs or {}))
    platform = QualityPlatform(deps, config)
    return SimpleNamespace(
        clock=clock, sink=sink, tracer=tracer, collector=collector, judge=judge, evaluator=evaluator, log=log,
        store=store, labels=labels, desk=desk, queue=queue, loop=loop, model=model, resumed=resumed,
        platform=platform, deps=deps,
    )


def query(i, *, text=None, intent="refund", risk="medium", user="u1"):
    return SupportQuery(
        request_id=f"r{i}", user_id=user, text=text or f"Хочу вернуть заказ №{i}", slices={"intent": intent, "risk": risk}
    )


async def flush(env):
    """Дождаться оценки всего, что поставлено в очередь, и оставить воркеры живыми."""
    await env.evaluator.stop(drain=True)
    await env.evaluator.start()


def run_scenario(env, body):
    async def main():
        await env.evaluator.start()
        try:
            await body()
        finally:
            await env.evaluator.stop(drain=True)

    asyncio.run(main())


async def traffic_hour(env, start, n=40):
    """n запросов за час: чётные — возвраты, нечётные — вопросы по оплате; результаты всегда «ответ дан»."""
    env.clock.now = start
    results = []
    for i in range(n):
        env.clock.advance(60)
        if i % 2 == 0:
            q = query(f"{int(start)}-{i}", text=f"Хочу вернуть заказ №{i}", intent="refund")
        else:
            q = query(f"{int(start)}-{i}", text=f"Когда спишется оплата по счёту №{i}", intent="billing")
        results.append(env.platform.handle(q))
    await flush(env)
    return results


# --- unit: чистые функции и конфиг ------------------------------------------------------------------------------

@pytest.mark.unit
class TestChooseDisposition:
    @pytest.mark.parametrize(
        "escalate,action,review,expected",
        [
            (True, AnswerAction.REFUSE, True, DISP_ESCALATED),
            (True, None, False, DISP_ESCALATED),
            (False, AnswerAction.REFUSE, True, DISP_REFUSED),
            (False, AnswerAction.CLARIFY, True, DISP_CLARIFY),
            (False, AnswerAction.ANSWER, True, DISP_PENDING_REVIEW),
            (False, AnswerAction.ANSWER, False, DISP_ANSWERED),
        ],
    )
    def test_priority(self, escalate, action, review, expected):
        assert choose_disposition(escalate=escalate, action=action, under_review=review) == expected


@pytest.mark.unit
class TestConfig:
    def test_default_risk_must_be_known(self):
        with pytest.raises(ValueError):
            PlatformConfig(system=V1, default_risk="extreme")

    def test_risk_values_in_unit_interval(self):
        with pytest.raises(ValueError):
            PlatformConfig(system=V1, risk_values={"low": 0.1, "medium": 1.5})

    def test_positive_limits(self):
        with pytest.raises(ValueError):
            PlatformConfig(system=V1, max_tracked=0)

    def test_result_collector_feeds_aggregator(self):
        clock = ManualClock(T0)
        agg = OnlineAggregator(HOUR, clock=clock)
        collector = ResultCollector(agg)
        sink = InMemoryResultSink()
        assert hasattr(sink, "add") and hasattr(collector, "add")
        assert collector.results == []


# --- unit: один запрос ------------------------------------------------------------------------------------------

@pytest.mark.unit
class TestHandleRequest:
    def test_high_confidence_is_answered_and_sampled(self):
        env = make_env()

        async def body():
            r = env.platform.handle(query(1))
            await flush(env)
            assert r.disposition == DISP_ANSWERED
            assert r.level == "high" and r.confidence >= 0.85
            assert r.sampled and r.sampling_basis
            assert r.system_fingerprint == V1.fingerprint()
            assert r.envelope is not None and "confidence" not in r.envelope
            assert r.ticket_id == "" and r.review_reason == ""

        run_scenario(env, body)
        assert env.judge.calls == 1
        assert len(env.collector.results) == 1

    def test_trace_has_version_and_disposition(self):
        env = make_env()
        r = env.platform.handle(query(1))
        (trace,) = env.sink.traces
        assert trace.trace_id == r.trace_id
        root = trace.root
        assert root.attributes[qp.ATTR_DISPOSITION] == DISP_ANSWERED
        assert root.attributes[qp.ATTR_CONFIDENCE_LEVEL] == "high"
        assert root.attributes["app.system.fingerprint"] == V1.fingerprint()
        assert root.attributes["app.slice.intent"] == "refund"
        assert trace.find("assistant.generate")
        assert not trace.has_error

    def test_medium_confidence_goes_to_review(self):
        env = make_env()
        r = env.platform.handle(query(2, text="Что сказано в договоре про неустойку?", intent="contract"))
        assert r.disposition == DISP_PENDING_REVIEW
        assert r.review_reason
        assert r.envelope["review"]["status"] == "pending"
        from app.hitl.review_queue import Reviewer

        env.queue.add_reviewer(Reviewer("rev-1", frozenset({"", "contract"}), 10))
        assignment = env.queue.next_for("rev-1")
        assert assignment is not None and assignment.item.item_id == "r2"

    def test_low_confidence_escalates_with_packet(self):
        env = make_env()
        r = env.platform.handle(query(3, text="Странный вопрос про непонятную услугу", intent="other"))
        assert r.disposition == DISP_ESCALATED
        assert "low_confidence" in r.triggers
        ticket = env.desk.get(r.ticket_id)
        assert ticket is not None and ticket.packet.thread_id == "r3"
        assert ticket.packet.draft.startswith("Возврат")
        assert r.envelope["action"] == "handoff_to_operator" or r.envelope["action"] == "handoff"
        assert not r.sampled

    def test_escalation_is_idempotent_on_redelivery(self):
        env = make_env()
        q = query(3, text="Странный вопрос про непонятную услугу", intent="other")
        a = env.platform.handle(q)
        b = env.platform.handle(q)
        assert a.ticket_id == b.ticket_id
        assert len(env.desk.tickets()) == 1

    def test_user_request_for_operator_escalates_even_with_high_confidence(self):
        env = make_env()
        r = env.platform.handle(query(4, text="Хочу вернуть заказ, позовите оператора"))
        assert r.disposition == DISP_ESCALATED
        assert "user_request" in r.triggers

    def test_high_risk_escalates(self):
        env = make_env()
        r = env.platform.handle(query(5, risk="high"))
        assert r.disposition == DISP_ESCALATED
        assert "high_risk" in r.triggers

    def test_model_failure_escalates_and_does_not_raise(self):
        env = make_env()
        r = env.platform.handle(query(6, text="СБОЙ: вернуть заказ"))
        assert r.disposition == DISP_ESCALATED
        assert "repeated_failure" in r.triggers
        assert r.envelope is None and r.confidence is None
        assert r.text
        (trace,) = env.sink.traces
        assert trace.find("assistant.generate")[0].status == "error"
        assert env.collector.aggregator.report() == []  # нечего оценивать

    def test_sampling_failure_does_not_break_request(self):
        class BrokenSampler:
            def consider(self, record):
                raise RuntimeError("budget store is down")

        env = make_env(sampler_obj=BrokenSampler())
        r = env.platform.handle(query(7))
        assert r.disposition == DISP_ANSWERED and not r.sampled
        assert env.platform.observability_errors == 1

    def test_traffic_cost_counted_for_every_request(self):
        # Бюджет online-оценки — доля от стоимости ВСЕГО трафика, в том числе эскалированного.
        env = make_env(budget_share=0.5, eval_cost_rub=0.1)

        async def body():
            env.platform.handle(query(1))
            env.platform.handle(query(2, text="Странный вопрос", intent="other"))
            await flush(env)
            cell = next(a for a in env.collector.aggregator.report() if (a.dimension, a.value) == (DIM_ALL, DIM_ALL))
            assert cell.spent_rub == pytest.approx(0.1)
            assert cell.budget_used == pytest.approx(0.1 / (0.5 * 1.0))  # трафик: 2 запроса по 0,5 ₽

        run_scenario(env, body)

    def test_result_to_dict_is_json(self):
        env = make_env()
        r = env.platform.handle(query(1))
        raw = json.loads(json.dumps(r.to_dict()))
        assert raw["disposition"] == DISP_ANSWERED and raw["trace_id"] == r.trace_id


# --- unit: обратная связь и решения людей ---------------------------------------------------------------------

@pytest.mark.unit
class TestFeedbackAndHumans:
    def test_feedback_is_bound_to_trace_and_version(self):
        env = make_env()
        r = env.platform.handle(query(1))
        receipt = env.platform.submit_feedback(
            r.trace_id, user_id="client-9", rating=RATING_DOWN, reasons=("outdated",), comment="срок другой"
        )
        assert receipt.status == ADD_ADDED and receipt.trace_id == r.trace_id
        (event,) = env.store.for_trace(r.trace_id)
        assert event.request_id == "r1"
        assert event.system.fingerprint() == V1.fingerprint()
        assert event.slices["intent"] == "refund"
        assert "client-9" not in event.user_hash

    def test_feedback_for_unknown_trace_is_rejected(self):
        env = make_env()
        with pytest.raises(UnknownTraceError):
            env.platform.submit_feedback("no-such-trace", user_id="u", rating=RATING_UP)
        assert env.store.events() == []

    def test_invalid_feedback_is_not_stored(self):
        env = make_env()
        r = env.platform.handle(query(1))
        with pytest.raises(FeedbackError):
            env.platform.submit_feedback(r.trace_id, user_id="u", rating=RATING_DOWN, reasons=("нет такой причины",))
        assert env.store.events() == []

    def test_old_requests_are_evicted(self):
        env = make_env(config_kwargs={"max_tracked": 2})
        first = env.platform.handle(query(1))
        env.platform.handle(query(2))
        env.platform.handle(query(3))
        with pytest.raises(UnknownTraceError):
            env.platform.tracked(first.trace_id)

    def test_resolve_escalation_returns_answer_and_makes_expert_label(self):
        env = make_env()
        r = env.platform.handle(query(3, text="Странный вопрос про непонятную услугу", intent="other"))
        ticket = env.platform.claim_escalation("op-1", ["support"])
        assert ticket is not None and ticket.ticket_id == r.ticket_id
        outcome = env.platform.resolve_escalation("op-1", r.ticket_id, "Уточнил в биллинге: услуга не подключена.")
        assert outcome.delivered and outcome.labeled and outcome.error == ""
        assert outcome.action == "rewritten"
        assert env.desk.get(r.ticket_id).status == TICKET_RESOLVED
        assert env.resumed and env.resumed[0][0] == "r3"
        label = env.labels.get(f"escalation:{r.ticket_id}", SOURCE_EXPERT)
        assert label is not None and label.label == "rewritten"

    def test_resolution_is_idempotent(self):
        env = make_env()
        r = env.platform.handle(query(3, text="Странный вопрос про непонятную услугу", intent="other"))
        env.platform.claim_escalation("op-1", ["support"])
        env.platform.resolve_escalation("op-1", r.ticket_id, "Ответ оператора.")
        from app.hitl.escalation import TicketStateError

        with pytest.raises(TicketStateError):
            env.platform.resolve_escalation("op-1", r.ticket_id, "Ответ оператора.")
        assert len(env.resumed) == 1

    def test_record_session_requires_configured_signals(self):
        env = make_env()
        session = Session("s1", "u1", (SessionEvent(EVT_ASSISTANT_ANSWER, 1.0, trace_id="t1"),))
        with pytest.raises(RuntimeError):
            env.platform.record_session(session)

    def test_record_session_joins_explicit_feedback(self):
        env = make_env(with_extractor=True)
        r = env.platform.handle(query(1))
        env.platform.submit_feedback(r.trace_id, user_id="u", rating=RATING_DOWN, reasons=("factual_error",))
        session = Session("s1", "u1", (SessionEvent(EVT_ASSISTANT_ANSWER, 1.0, trace_id=r.trace_id),))
        outcome = env.platform.record_session(session)
        names = {s.name for s in outcome.signals}
        assert SIG_ESCALATION in names and "explicit_down" in names


# --- unit: отчёт за период --------------------------------------------------------------------------------------

@pytest.mark.unit
class TestReportPeriod:
    def test_rejects_empty_period(self):
        env = make_env()
        with pytest.raises(ValueError):
            env.platform.report_period(T0, T0)

    def test_empty_period_is_calm(self):
        env = make_env()
        report = env.platform.report_period(T0, T0 + HOUR)
        assert report.requests.total == 0 and report.alerts == () and report.problems == 0
        assert "Качество: в норме" in report.summary
        assert report.requests.mean_confidence is None

    def test_request_stats_counts_every_disposition(self):
        env = make_env()
        env.platform.handle(query(1))
        env.platform.handle(query(2, text="Что в договоре про неустойку?", intent="contract"))
        env.platform.handle(query(3, text="Странный вопрос", intent="other"))
        stats = env.platform.request_stats(T0, T0 + HOUR)
        assert stats.total == 3
        assert stats.by_disposition[DISP_ANSWERED] == 1
        assert stats.by_disposition[DISP_PENDING_REVIEW] == 1
        assert stats.by_disposition[DISP_ESCALATED] == 1
        assert stats.by_disposition[DISP_REFUSED] == 0
        assert stats.escalation_rate == pytest.approx(1 / 3)
        assert stats.sampled == 2  # в online-оценку попадают ответ и ответ на проверке, эскалация — нет
        assert 0.0 < stats.mean_confidence < 1.0
        assert env.platform.request_stats(T0 + HOUR, T0 + 2 * HOUR).total == 0

    def test_period_report_to_dict_is_json(self):
        env = make_env()

        async def body():
            await traffic_hour(env, T0)
            env.clock.now = T0 + HOUR + 10
            report = env.platform.report_period(T0, T0 + HOUR)
            raw = json.loads(json.dumps(report.to_dict()))
            assert raw["requests"]["total"] == 40 and raw["firing"] == []

        run_scenario(env, body)

    def test_unfinished_window_is_not_judged(self):
        env = make_env()

        async def body():
            await traffic_hour(env, T0)  # окно ещё идёт: часы внутри него
            report = env.platform.report_period(T0, T0 + HOUR)
            assert report.quality == () and report.alerts == ()

        run_scenario(env, body)


# --- end-to-end -------------------------------------------------------------------------------------------------

@pytest.mark.unit
class TestEndToEnd:
    def test_silent_regression_is_caught_by_alert(self):
        """Урок 1.1: после выкатки всё «зелёное» — нет ошибок и жалоб. Теперь регрессию ловит алерт."""
        env = make_env()

        async def body():
            baseline = await traffic_hour(env, T0)
            # Канарейка стартует ровно на границе окон: V2 отвечает на возвраты устаревшими условиями.
            env.clock.now = T0 + HOUR
            cand = ReleaseCandidate("cand-2", V1, V2, author="ilya", description="новый промпт возвратов")
            env.log.append(EVENT_CANARY_START, cand, share=0.5)
            env.model.canary_on = True
            degraded = await traffic_hour(env, T0 + HOUR)

            # С точки зрения мониторинга ошибок всё хорошо: ни ошибок, ни эскалаций, трассы без error.
            assert all(r.disposition == DISP_ANSWERED for r in baseline + degraded)
            assert not any(t.has_error for t in env.sink.traces)
            assert env.platform.observability_errors == 0

            env.clock.now = T0 + 2 * HOUR + 600
            report = env.platform.report_period(T0, T0 + 2 * HOUR)

            firing = [(r.rule.name, r.dimension, r.value, r.window_start) for r in report.firing]
            assert ("judge_pass", DIM_ALL, DIM_ALL, T0 + HOUR) in firing
            assert ("judge_pass", "intent", "refund", T0 + HOUR) in firing
            assert not any(window == T0 for *_, window in firing)  # первый, здоровый час чист
            assert report.alerts and report.notifications
            assert report.notifications[0].route in (ROUTE_PAGE, ROUTE_TICKET)
            assert "judge_pass" in report.dashboard_text and "ALERT" in report.dashboard_text

        run_scenario(env, body)

    def test_low_confidence_escalation_operator_decision_expert_label(self):
        """Низкая уверенность -> эскалация -> решение оператора -> метка эксперта и отзыв клиента на той же трассе."""
        env = make_env()

        async def body():
            ok = env.platform.handle(query(1))
            weird = env.platform.handle(query(2, text="Странный вопрос про непонятный тариф", intent="tariff"))
            await flush(env)
            assert ok.disposition == DISP_ANSWERED
            assert weird.disposition == DISP_ESCALATED and "low_confidence" in weird.triggers

            ticket = env.platform.claim_escalation("op-7", ["support", "billing"])
            assert ticket.ticket_id == weird.ticket_id and ticket.operator_id == "op-7"
            draft = ticket.packet.draft
            outcome = env.platform.resolve_escalation("op-7", ticket.ticket_id, draft)  # оператор принял черновик
            assert outcome.action == "accepted" and outcome.delivered and outcome.labeled

            label = env.labels.get(f"escalation:{ticket.ticket_id}", SOURCE_EXPERT)
            assert label.label == "accepted" and label.provenance.annotator == "op-7"

            # Клиент ответом доволен: отзыв привязан к трассе эскалированного запроса и к версии.
            receipt = env.platform.submit_feedback(weird.trace_id, user_id="client-1", rating=RATING_UP)
            assert receipt.status == ADD_ADDED
            assert env.store.for_trace(weird.trace_id)[0].system.fingerprint() == V1.fingerprint()

            # Эскалированный запрос не оценивался судьёй: оценивать нечего, пока ответа клиенту не было.
            assert env.judge.calls == 1

        run_scenario(env, body)

    def test_period_alert_with_canary_version_and_flywheel_backlog(self):
        """Период -> алерт с версией канарейки -> проблема в бэклоге flywheel."""
        env = make_env()

        async def body():
            await traffic_hour(env, T0)
            env.clock.now = T0 + HOUR
            env.log.append(EVENT_CANARY_START, ReleaseCandidate("cand-2", V1, V2, author="ilya"), share=0.25)
            env.model.canary_on = True
            degraded = await traffic_hour(env, T0 + HOUR)
            # Один недовольный клиент: явный сигнал на той же трассе, что и находка судьи.
            refund_trace = next(r.trace_id for r in degraded if env.platform.tracked(r.trace_id).slices["intent"] == "refund")
            env.platform.submit_feedback(refund_trace, user_id="client-5", rating=RATING_DOWN, reasons=("outdated",))

            env.clock.now = T0 + 2 * HOUR + 600
            report = env.platform.report_period(T0, T0 + 2 * HOUR)

            alert = next(a for a in report.alerts if a.slice == ("intent", "refund"))
            ctx = alert.context
            assert ctx.canaries == ("cand-2@25%",)
            assert ctx.stable_version == "refund-v1 / model-a / index idx-1"
            assert [c.candidate_id for c in ctx.recent_changes] == ["cand-2"]
            assert ctx.recent_changes[0].changes == ("prompt",) or "prompt" in ctx.recent_changes[0].changes[0]
            assert any(a.dimension == "intent" and a.value == "refund" for a in ctx.affected)
            assert "cand-2@25%" in report.summary

            # Проблема попала в бэклог и у неё есть владелец; тема — возвраты.
            assert report.problems >= 20
            assert report.sync.created
            top = report.backlog_top[0]
            assert top.topic == "refund" and top.owner == "ilya" and top.status == "open"
            assert top.frequency >= 20
            assert len(report.to_dict()["backlog_top"]) >= 1

            # Повторный отчёт за тот же период ничего не дублирует: алерт на cooldown, бэклог не растёт.
            size = len(env.loop.backlog)
            again = env.platform.report_period(T0, T0 + 2 * HOUR)
            assert len(env.loop.backlog) == size
            assert again.sync.created == ()
            assert again.notifications == ()

        run_scenario(env, body)

    def test_period_does_not_see_later_windows(self):
        env = make_env()

        async def body():
            await traffic_hour(env, T0)
            env.clock.now = T0 + HOUR
            env.log.append(EVENT_CANARY_START, ReleaseCandidate("cand-2", V1, V2, author="ilya"), share=0.5)
            env.model.canary_on = True
            await traffic_hour(env, T0 + HOUR)
            env.clock.now = T0 + 2 * HOUR + 600
            first = env.platform.report_period(T0, T0 + HOUR)
            assert first.firing == () and first.requests.total == 40 and first.problems == 0
            second = env.platform.report_period(T0 + HOUR, T0 + 2 * HOUR)
            assert second.firing and second.requests.total == 40

        run_scenario(env, body)

    def test_healthy_period_produces_no_alerts_and_empty_backlog(self):
        env = make_env()

        async def body():
            await traffic_hour(env, T0)
            env.clock.now = T0 + HOUR + 600
            report = env.platform.report_period(T0, T0 + HOUR)
            assert report.firing == () and report.alerts == () and report.notifications == ()
            assert report.problems == 0 and len(env.loop.backlog) == 0
            assert report.requests.by_disposition[DISP_ANSWERED] == 40
            assert "Качество: в норме" in report.summary

        run_scenario(env, body)
