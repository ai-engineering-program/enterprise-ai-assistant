from __future__ import annotations

import dataclasses
import functools
import math

import pytest

from app.observability.tracing import ATTR_COST_RUB, ATTR_INPUT_TOKENS, ATTR_OUTPUT_TOKENS, STATUS_OK, Span, Trace
from app.production import telemetry
from app.production import testkit as tk
from app.production.contracts import RULE_MONEY, RULE_TOKENS, BudgetExhausted, RequestContext
from app.production.postmortem import (
    ALERT_FIRED,
    ALERT_RESOLVED,
    BLAME_MARKERS,
    ISSUE_BLAME,
    ISSUE_PLACEHOLDER,
    ISSUE_UNFILLED,
    KIND_ALERT_FIRED,
    KIND_ALERT_RESOLVED,
    KIND_COST_MILESTONE,
    KIND_LOOP_STARTED,
    KIND_SPEND_STOPPED,
    PLACEHOLDERS,
    SOURCE_ALERT,
    SOURCE_TRACE,
    STOP_MONEY,
    STOP_STEPS,
    STOP_STUCK,
    STOP_TOKENS,
    TEMPLATE_PATH,
    TODO_MARK,
    ActionItem,
    AgentBudgetGuard,
    AgentLimits,
    AgentStep,
    AlertEvent,
    CostAlertMonitor,
    CostAlertRule,
    PostmortemInput,
    SpendEvent,
    agent_steps,
    analyze_incident,
    build_timeline,
    compute_impact,
    detection_delay,
    find_stuck_run,
    first_alert,
    format_duration,
    format_rub,
    group_runs,
    load_template,
    render_postmortem,
    replay_alerts,
    spend_events,
    trace_tenant,
    validate_postmortem,
)

NIGHT_START_S = 79200.0          # 22:00
PAGING = "jira.search_issues"


# --- помощники ------------------------------------------------------------------------------------------------
def _step(n: int, tool: str, start: float = 0.0, cost: float = 1.0, dur: float = 2.0) -> AgentStep:
    return AgentStep(n, tool, start + n * dur, start + (n + 1) * dur, 100, cost)


def _steps(tools: list[str], start: float = 0.0, cost: float = 1.0) -> list[AgentStep]:
    return [_step(i + 1, t, start, cost) for i, t in enumerate(tools)]


def _trace(
    rid: str,
    tenant: str,
    tools: list[str],
    *,
    start: float = 0.0,
    step_cost: float = 2.0,
    tenant_key: str = tk.ATTR_TENANT,
    dur: float = 2.0,
) -> Trace:
    """Синтетический трейс агента: корень -> agent -> agent.step -> (llm.*, tool.*). Деньги шага: llm + 0.02."""
    spans: list[Span] = []
    root_id, agent_id = f"{rid}-s0", f"{rid}-s1"
    end = start + dur * len(tools)
    total = step_cost * len(tools)
    spans.append(Span("request", f"trace-{rid}", root_id, None, start, end, STATUS_OK, None,
                      {tenant_key: tenant, tk.ATTR_REQUEST_ID: rid, ATTR_COST_RUB: total}))
    spans.append(Span("agent", f"trace-{rid}", agent_id, root_id, start, end, STATUS_OK, None, {}))
    for i, tool in enumerate(tools, 1):
        t0 = start + (i - 1) * dur
        sid = f"{rid}-st{i}"
        spans.append(Span("agent.step", f"trace-{rid}", sid, agent_id, t0, t0 + dur, STATUS_OK, None,
                          {tk.ATTR_AGENT_STEP: i}))
        spans.append(Span("llm.cloud-large", f"trace-{rid}", f"{sid}-llm", sid, t0, t0 + dur * 0.6, STATUS_OK, None,
                          {ATTR_COST_RUB: step_cost - 0.02, ATTR_INPUT_TOKENS: 900, ATTR_OUTPUT_TOKENS: 100}))
        spans.append(Span(f"tool.{tool}", f"trace-{rid}", f"{sid}-tool", sid, t0 + dur * 0.6, t0 + dur, STATUS_OK,
                          None, {tk.ATTR_TOOL_NAME: tool, ATTR_COST_RUB: 0.02}))
    return Trace(f"trace-{rid}", spans)


NORMAL = ["confluence.search", "jira.get_issue", "confluence.search", "jira.get_issue"]


def _looping(rid: str, start: float = 0.0, pages: int = 8, **kw) -> Trace:
    return _trace(rid, "analytics", NORMAL + [PAGING] * pages, start=start, **kw)


# --- часть 1: анализ инцидента и документ ------------------------------------------------------------------------
@pytest.mark.unit
class TestFormatting:
    def test_format_rub(self):
        assert format_rub(6117.6) == "6 118 ₽"
        assert format_rub(41.5) == "42 ₽"
        assert format_rub(171868.7) == "171 869 ₽"

    def test_format_duration(self):
        assert format_duration(623) == "0:10:23"
        assert format_duration(3600 + 5) == "1:00:05"
        assert format_duration(-3) == "0:00:00"

    def test_template_has_all_placeholders(self):
        text = load_template()
        for name in PLACEHOLDERS:
            assert "{{" + name + "}}" in text, name
        assert TEMPLATE_PATH.name == "TEMPLATE.md"


@pytest.mark.unit
class TestTraceHelpers:
    def test_trace_tenant_reads_both_keys(self):
        assert trace_tenant(_trace("a", "analytics", NORMAL)) == "analytics"
        assert trace_tenant(_trace("b", "legal", NORMAL, tenant_key=telemetry.ATTR_TENANT)) == "legal"

    def test_agent_steps_collects_cost_and_tokens(self):
        steps = agent_steps(_trace("a", "analytics", NORMAL, step_cost=2.0))
        assert [s.step for s in steps] == [1, 2, 3, 4]
        assert [s.tool for s in steps][:2] == ["confluence.search", "jira.get_issue"]
        assert steps[0].cost_rub == pytest.approx(2.0)
        assert steps[0].tokens == 1000

    def test_spend_events_skip_root_and_sort(self):
        events = spend_events([_trace("a", "analytics", NORMAL), _trace("b", "support", NORMAL, start=1.0)])
        assert [e.at_s for e in events] == sorted(e.at_s for e in events)
        assert sum(e.cost_rub for e in events) == pytest.approx(2 * 4 * 2.0)
        assert {e.tenant for e in spend_events([_trace("b", "support", NORMAL)])} == {"support"}
        assert spend_events([_trace("a", "analytics", NORMAL), _trace("b", "support", NORMAL)], "support")[0].request_id == "b"


@pytest.mark.unit
class TestGroupRuns:
    def test_empty(self):
        assert group_runs([]) == []

    def test_groups_consecutive_same_tool(self):
        runs = group_runs(_steps(["a", "a", "b", "a", "a", "a"]))
        assert [(r.tool, r.n) for r in runs] == [("a", 2), ("b", 1), ("a", 3)]
        assert [s.step for s in runs[2].steps] == [4, 5, 6]

    def test_alternating_gives_runs_of_one(self):
        assert [r.n for r in group_runs(_steps(["a", "b"] * 3))] == [1] * 6

    def test_empty_tool_is_not_glued(self):
        assert [r.n for r in group_runs(_steps(["", "", "a"]))] == [1, 1, 1]

    def test_run_properties(self):
        run = group_runs(_steps(["a", "a", "a"], cost=1.5))[0]
        assert run.cost_rub == pytest.approx(4.5)
        assert run.start_s == run.steps[0].start_s and run.end_s == run.steps[-1].end_s


@pytest.mark.unit
class TestFindStuckRun:
    def test_none_for_healthy_trajectory(self):
        assert find_stuck_run(_steps(["a", "b"] * 10)) is None

    def test_threshold_is_inclusive(self):
        tools = ["x", "y"] + ["p"] * 6
        assert find_stuck_run(_steps(tools), 6).n == 6
        assert find_stuck_run(_steps(tools), 7) is None

    def test_first_long_run_wins(self):
        run = find_stuck_run(_steps(["a"] * 6 + ["b", "c"] + ["d"] * 9))
        assert run.tool == "a" and run.n == 6

    def test_empty_tool_never_counts(self):
        assert find_stuck_run(_steps([""] * 10)) is None

    def test_rejects_small_threshold(self):
        with pytest.raises(ValueError):
            find_stuck_run(_steps(["a"]), 1)


@pytest.mark.unit
class TestFirstAlert:
    A = [
        AlertEvent(500.0, "global", ALERT_FIRED, None),
        AlertEvent(300.0, "analytics-15m", ALERT_FIRED, "analytics"),
        AlertEvent(200.0, "support-15m", ALERT_FIRED, "support"),
        AlertEvent(100.0, "old", ALERT_FIRED, "analytics"),
        AlertEvent(250.0, "analytics-15m", ALERT_RESOLVED, "analytics"),
    ]

    def test_earliest_matching_tenant_after_start(self):
        assert first_alert(150.0, self.A, tenant="analytics").name == "analytics-15m"

    def test_start_is_inclusive_and_earlier_alerts_ignored(self):
        assert first_alert(100.0, self.A, tenant="analytics").name == "old"
        assert first_alert(301.0, self.A, tenant="analytics").name == "global"

    def test_global_alert_counts_for_every_tenant(self):
        assert first_alert(301.0, self.A, tenant="legal").name == "global"

    def test_none_when_nothing_fired(self):
        assert first_alert(0.0, [AlertEvent(5.0, "x", ALERT_RESOLVED, None)], tenant="analytics") is None
        assert first_alert(600.0, self.A, tenant="analytics") is None

    def test_detection_delay(self):
        assert detection_delay(100.0, self.A, tenant="analytics") == 0.0
        assert detection_delay(150.0, self.A, tenant="analytics") == pytest.approx(150.0)
        assert detection_delay(None, self.A, tenant="analytics") is None
        assert detection_delay(900.0, self.A, tenant="analytics") is None


@pytest.mark.unit
class TestComputeImpact:
    def test_counts_only_looping_tasks_of_tenant(self):
        traces = [
            _looping("a1"),
            _looping("a2", pages=7),
            _trace("healthy", "analytics", NORMAL),
            _trace("other", "support", NORMAL + [PAGING] * 9),
        ]
        impact = compute_impact(traces, tenant="analytics")
        assert impact.tasks == 2
        assert impact.steps == 8 + 7
        assert impact.wasted_rub == pytest.approx(15 * 2.0)
        assert impact.detected is False
        assert impact.before_detection_rub == pytest.approx(impact.wasted_rub)
        assert impact.after_detection_rub == 0.0

    def test_split_by_detection_time(self):
        trace = _looping("a1", start=0.0)       # шаги петли: 5..12, step n заканчивается в 2 * n
        steps = agent_steps(trace)
        detected_at = steps[7].end_s            # конец 8-го шага (включительно "до")
        impact = compute_impact([trace], tenant="analytics", detected_at=detected_at)
        assert impact.detected is True
        assert impact.before_detection_rub == pytest.approx(4 * 2.0)    # шаги 5, 6, 7, 8
        assert impact.after_detection_rub == pytest.approx(4 * 2.0)     # шаги 9..12
        assert impact.before_detection_rub + impact.after_detection_rub == pytest.approx(impact.wasted_rub)

    def test_detection_before_loop_means_everything_after(self):
        impact = compute_impact([_looping("a1", start=100.0)], tenant="analytics", detected_at=1.0)
        assert impact.before_detection_rub == 0.0
        assert impact.after_detection_rub == pytest.approx(impact.wasted_rub)

    def test_threshold_decides_what_is_a_loop(self):
        trace = _looping("a1", pages=5)
        assert compute_impact([trace], tenant="analytics").tasks == 0           # 5 < 6
        assert compute_impact([trace], tenant="analytics", min_stuck_steps=5).tasks == 1

    def test_no_loops(self):
        impact = compute_impact([_trace("h", "analytics", NORMAL)], tenant="analytics")
        assert (impact.tasks, impact.steps, impact.wasted_rub) == (0, 0, 0.0)


@pytest.mark.unit
class TestBuildTimeline:
    def _scenario(self):
        traces = [_looping("a1", start=100.0, step_cost=50.0), _looping("a2", start=500.0, step_cost=50.0),
                  _trace("s1", "support", NORMAL + [PAGING] * 9, start=0.0)]
        alerts = [
            AlertEvent(130.0, "analytics-15m", ALERT_FIRED, "analytics"),
            AlertEvent(140.0, "support-15m", ALERT_FIRED, "support"),
            AlertEvent(900.0, "total-1h", ALERT_FIRED, None),
            AlertEvent(950.0, "analytics-15m", ALERT_RESOLVED, "analytics"),
        ]
        return traces, alerts

    def test_events_are_sorted_and_complete(self):
        traces, alerts = self._scenario()
        tl = build_timeline(traces, alerts, tenant="analytics", milestones_rub=(100.0, 500.0, 100_000.0))
        times = [e.at_s for e in tl.events]
        assert times == sorted(times)
        kinds = [e.kind for e in tl.events]
        assert kinds.count(KIND_LOOP_STARTED) == 1
        assert kinds.count(KIND_COST_MILESTONE) == 2            # порог 100 000 ₽ не достигнут
        assert kinds.count(KIND_ALERT_FIRED) == 2 and kinds.count(KIND_ALERT_RESOLVED) == 1
        assert kinds.count(KIND_SPEND_STOPPED) == 1
        assert kinds[0] == KIND_LOOP_STARTED

    def test_start_and_end(self):
        traces, alerts = self._scenario()
        tl = build_timeline(traces, alerts, tenant="analytics")
        first_loop = find_stuck_run(agent_steps(traces[0]))
        assert tl.started_at == pytest.approx(first_loop.start_s)
        last_loop = find_stuck_run(agent_steps(traces[1]))
        assert tl.ended_at == pytest.approx(last_loop.end_s)
        started = tl.of_kind(KIND_LOOP_STARTED)[0]
        assert started.source == SOURCE_TRACE and "a1" in started.summary and PAGING in started.summary
        stopped = tl.of_kind(KIND_SPEND_STOPPED)[0]
        assert stopped.at_s == pytest.approx(tl.ended_at)

    def test_alerts_filtered_by_tenant(self):
        traces, alerts = self._scenario()
        tl = build_timeline(traces, alerts, tenant="analytics")
        names = " ".join(e.summary for e in tl.events if e.source == SOURCE_ALERT)
        assert "analytics-15m" in names and "total-1h" in names and "support-15m" not in names

    def test_milestone_time_is_first_crossing(self):
        trace = _looping("a1", start=0.0, step_cost=10.0)      # шаги петли: 5..12, расход 10 ₽ в конце каждого
        steps = agent_steps(trace)
        tl = build_timeline([trace], [], tenant="analytics", milestones_rub=(9.99, 34.99, 79.99, 81.0))
        ms = tl.of_kind(KIND_COST_MILESTONE)
        assert [e.at_s for e in ms] == [pytest.approx(steps[4].end_s), pytest.approx(steps[7].end_s),
                                        pytest.approx(steps[11].end_s)]

    def test_no_loop_gives_empty_incident(self):
        tl = build_timeline([_trace("h", "analytics", NORMAL)], [AlertEvent(1.0, "x", ALERT_FIRED, None)],
                            tenant="analytics")
        assert tl.started_at is None and tl.ended_at is None
        assert [e.kind for e in tl.events] == [KIND_ALERT_FIRED]


def _analysis(delay_alert: bool = True):
    traces = [_looping("a1", start=100.0, step_cost=50.0), _looping("a2", start=500.0, step_cost=50.0)]
    started = find_stuck_run(agent_steps(traces[0])).start_s
    alerts = [AlertEvent(started + 600.0, "analytics-15m", ALERT_FIRED, "analytics")] if delay_alert else []
    return traces, alerts, analyze_incident(traces, alerts, tenant="analytics")


FULL_NOTES = PostmortemInput(
    title="Агент аналитиков зациклился на пагинации Jira",
    severity="SEV2",
    contributing=("Loop guard смотрел на идентичные вызовы, а курсор менялся", "Алерт стоимости был на общий счёт"),
    worked=("Лимит job_deadline_s остановил задачи за 30 минут",),
    failed=("Бюджет тенанта проверялся раз в сутки",),
    actions=(
        ActionItem("Guard бюджета агента в реальном времени", "команда агентов", "тест test_prod_postmortem", "2 недели"),
        ActionItem("Алерт стоимости по тенанту", "платформа", "алерт analytics-15m в дашборде"),
    ),
)


@pytest.mark.unit
class TestRenderPostmortem:
    def test_all_placeholders_substituted(self):
        _, _, analysis = _analysis()
        md = render_postmortem(analysis, FULL_NOTES, load_template())
        assert "{{" not in md
        assert md.startswith("# Postmortem: Агент аналитиков зациклился на пагинации Jira")
        assert "SEV2" in md and "analytics" in md

    def test_summary_impact_and_detection_numbers(self):
        _, _, a = _analysis()
        md = render_postmortem(a, FULL_NOTES, "{{summary}}\n---\n{{impact}}\n---\n{{detection}}")
        summary, impact, detection = md.split("\n---\n")
        assert summary == (f"Тенант analytics: затронуто задач - 2, впустую потрачено {format_rub(a.impact.wasted_rub)}. "
                           f"Алерт сработал через 0:10:00 после начала цикла.")
        assert impact.split("\n") == [
            "- Затронуто задач: 2",
            f"- Шагов в цикле: {a.impact.steps}",
            f"- Потрачено впустую: {format_rub(a.impact.wasted_rub)}",
            f"- Из них до обнаружения: {format_rub(a.impact.before_detection_rub)}",
            f"- Из них после обнаружения: {format_rub(a.impact.after_detection_rub)}",
        ]
        assert detection == "Обнаружено через 0:10:00 алертом `analytics-15m`."

    def test_timeline_table_is_relative_to_first_event(self):
        _, _, a = _analysis()
        md = render_postmortem(a, FULL_NOTES, "{{timeline}}")
        rows = md.split("\n")
        assert rows[0] == "| Время | Источник | Событие |" and rows[1] == "|---|---|---|"
        assert len(rows) == 2 + len(a.timeline.events)
        assert rows[2].startswith("| T+0:00:00 | trace |")
        assert any("analytics-15m" in r and "| alert |" in r and "T+0:10:00" in r for r in rows)

    def test_lists_and_actions(self):
        _, _, a = _analysis()
        md = render_postmortem(a, FULL_NOTES, "{{contributing}}\n---\n{{actions}}")
        contributing, actions = md.split("\n---\n")
        assert contributing == "- Loop guard смотрел на идентичные вызовы, а курсор менялся\n- Алерт стоимости был на общий счёт"
        assert actions.split("\n") == [
            "| # | Действие | Владелец | Срок | Проверка |",
            "|---|---|---|---|---|",
            "| 1 | Guard бюджета агента в реальном времени | команда агентов | 2 недели | тест test_prod_postmortem |",
            "| 2 | Алерт стоимости по тенанту | платформа | — | алерт analytics-15m в дашборде |",
        ]

    def test_missing_detection_and_empty_notes_are_marked(self):
        _, _, a = _analysis(delay_alert=False)
        md = render_postmortem(a, PostmortemInput(title="t"), load_template())
        assert "Ни один алерт не сработал." in md and "Не обнаружено: ни один алерт не сработал." in md
        assert md.count(TODO_MARK) >= 4          # причины, сработало, не сработало, action items
        assert a.impact.before_detection_rub == pytest.approx(a.impact.wasted_rub)

    def test_unknown_placeholder(self):
        _, _, a = _analysis()
        with pytest.raises(ValueError, match="unknown_name"):
            render_postmortem(a, FULL_NOTES, "{{title}} {{unknown_name}}")

    def test_action_item_requires_owner_and_check(self):
        with pytest.raises(ValueError):
            ActionItem("title", "", "check")
        with pytest.raises(ValueError):
            ActionItem("title", "team", "  ")


@pytest.mark.unit
class TestValidatePostmortem:
    def test_clean_document(self):
        _, _, a = _analysis()
        assert validate_postmortem(render_postmortem(a, FULL_NOTES, load_template())) == []

    def test_placeholder_unfilled_and_blame(self):
        assert validate_postmortem("текст {{title}}") == [ISSUE_PLACEHOLDER]
        assert validate_postmortem(f"- {TODO_MARK}") == [ISSUE_UNFILLED]
        assert validate_postmortem("Инцидент случился по вине дежурного") == [ISSUE_BLAME]

    def test_order_and_no_duplicates(self):
        text = f"{{{{x}}}} {TODO_MARK} {TODO_MARK} ВИНОВАТ виноват"
        assert validate_postmortem(text) == [ISSUE_PLACEHOLDER, ISSUE_UNFILLED, ISSUE_BLAME]

    def test_blame_markers_are_lowercase(self):
        assert all(m == m.lower() for m in BLAME_MARKERS)


# --- ночь на стенде ------------------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def _night_traces(kind: str) -> tuple[Trace, ...]:
    """28 задач аналитиков за ночь (одна за 1030 с); в staging-ночи ещё фон остальных тенантов (production)."""
    reqs = [r for r in tk.traffic(6000, seed=1, rps=5) if r.tenant == tk.TENANT_ANALYTICS
            and r.request_class == tk.REQ_AGENT][:28]
    cfg = tk.staging_as_found() if kind == "staging" else tk.production_ready()
    system = tk.SimSystem(cfg, faults=tk.scenario_faults("pagination_loop"), seed=0)
    traces = [system.handle(dataclasses.replace(r, arrival_s=NIGHT_START_S + i * 1030.0)).trace
              for i, r in enumerate(reqs)]
    if kind != "staging":
        return tuple(traces)
    background = [r for r in tk.traffic(duration_s=28800, rps=0.1, seed=5, start_s=NIGHT_START_S)
                  if r.tenant != tk.TENANT_ANALYTICS]
    quiet = tk.SimSystem(tk.production_ready(), seed=0)
    traces += [quiet.handle(r).trace for r in background]
    return tuple(traces)


RULES = (
    CostAlertRule("analytics-15m", 3000.0, 900.0, tenant=tk.TENANT_ANALYTICS),
    CostAlertRule("total-1h", 250_000.0, 3600.0),
)


@pytest.mark.unit
class TestIncidentOnStand:
    """Часть 1 на стенде: алерты заданы вручную, чтобы проверка не зависела от части 2."""

    def test_staging_night_matches_story_order_of_magnitude(self):
        traces = _night_traces("staging")
        impact = compute_impact(traces, tenant=tk.TENANT_ANALYTICS)
        assert impact.tasks == 28
        assert 165_000 < impact.wasted_rub < 175_000          # 28 задач * ~6150 ₽ ~ 170 тыс. ₽ из story
        assert 13_000 < impact.steps < 14_500                 # 28 * (500 - несколько обычных шагов)
        assert compute_impact(traces, tenant=tk.TENANT_SUPPORT).tasks == 0

    def test_production_guard_makes_loops_short_near_misses(self):
        traces = _night_traces("production")
        assert compute_impact(traces, tenant=tk.TENANT_ANALYTICS).tasks == 0                 # серия 5 < 6
        near = compute_impact(traces, tenant=tk.TENANT_ANALYTICS, min_stuck_steps=5)
        assert near.tasks == 28 and near.steps == 28 * 5
        assert near.wasted_rub < 1_000

    def test_analysis_with_manual_alert(self):
        traces = _night_traces("staging")
        timeline = build_timeline(traces, [], tenant=tk.TENANT_ANALYTICS)
        alert = AlertEvent(timeline.started_at + 650.0, "analytics-15m", ALERT_FIRED, tk.TENANT_ANALYTICS, 3005.0)
        a = analyze_incident(traces, [alert], tenant=tk.TENANT_ANALYTICS)
        assert a.detection_delay_s == pytest.approx(650.0)
        assert a.detected_by is alert
        assert a.impact.before_detection_rub < 3_500                      # к моменту алерта потрачено ~3 тыс. ₽
        assert a.impact.after_detection_rub > 160_000                     # остальное - цена бездействия после алерта
        assert 28_000 < a.timeline.ended_at - a.timeline.started_at < 30_000     # цикл тянется всю ночь
        milestones = a.timeline.of_kind(KIND_COST_MILESTONE)
        assert [m.summary for m in milestones] == [f"расход цикла достиг {format_rub(x)}" for x in (1000, 10000, 100000)]
        md = render_postmortem(a, FULL_NOTES, load_template())
        assert validate_postmortem(md) == []


# --- часть 2: алерт стоимости и guard -------------------------------------------------------------------------------
def _spend(at: float, cost: float, tenant: str = "analytics", rid: str = "r") -> SpendEvent:
    return SpendEvent(at, tenant, rid, cost)


@pytest.mark.unit
class TestCostAlertMonitor:
    def test_fires_when_window_sum_reaches_threshold(self):
        m = CostAlertMonitor([CostAlertRule("a", 100.0, 60.0, tenant="analytics")])
        assert m.observe(_spend(0, 40)) == []
        assert m.observe(_spend(10, 59.99)) == []
        events = m.observe(_spend(20, 0.01))
        assert [(e.name, e.state, e.at_s, e.tenant) for e in events] == [("a", ALERT_FIRED, 20, "analytics")]
        assert events[0].value_rub == pytest.approx(100.0)
        assert m.is_firing("a")

    def test_no_repeated_fired_while_firing(self):
        m = CostAlertMonitor([CostAlertRule("a", 10.0, 60.0)])
        assert len(m.observe(_spend(0, 10))) == 1
        assert m.observe(_spend(1, 10)) == []
        assert m.observe(_spend(2, 10)) == []

    def test_resolves_when_old_spend_leaves_window(self):
        m = CostAlertMonitor([CostAlertRule("a", 10.0, 60.0)])
        m.observe(_spend(0, 10))
        assert m.advance(59.9) == []
        events = m.advance(60.0)                      # возраст ровно в окно уже не учитывается
        assert [(e.state, e.at_s) for e in events] == [(ALERT_RESOLVED, 60.0)]
        assert m.window_rub("a") == 0.0 and not m.is_firing("a")
        assert len(m.observe(_spend(61, 10))) == 1    # после снятия может сработать снова

    def test_observe_returns_resolve_before_fire(self):
        m = CostAlertMonitor([CostAlertRule("a", 10.0, 60.0)])
        m.observe(_spend(0, 10))
        events = m.observe(_spend(100, 12))
        assert [e.state for e in events] == [ALERT_RESOLVED, ALERT_FIRED]

    def test_tenant_rule_ignores_other_tenants_global_rule_sums_all(self):
        m = CostAlertMonitor([CostAlertRule("tenant", 100.0, 60.0, tenant="analytics"),
                              CostAlertRule("total", 100.0, 60.0)])
        assert m.observe(_spend(0, 60, "support")) == []
        events = m.observe(_spend(1, 60, "analytics"))
        assert [e.name for e in events] == ["total"]
        assert m.window_rub("tenant") == pytest.approx(60.0)
        events = m.observe(_spend(2, 50, "analytics"))
        assert [e.name for e in events] == ["tenant"]

    def test_validation(self):
        with pytest.raises(ValueError):
            CostAlertMonitor([CostAlertRule("a", 1, 1), CostAlertRule("a", 2, 2)])
        m = CostAlertMonitor([CostAlertRule("a", 10.0, 60.0)])
        m.advance(100.0)
        with pytest.raises(ValueError):
            m.advance(99.0)
        with pytest.raises(ValueError):
            CostAlertRule("a", 0, 10)
        with pytest.raises(ValueError):
            CostAlertRule("a", 10, math.inf)

    def test_sum_does_not_drift(self):
        m = CostAlertMonitor([CostAlertRule("a", 1e9, 10.0)])
        for i in range(2000):
            m.observe(_spend(i * 0.01, 0.1))
        m.advance(1e6)
        assert m.window_rub("a") == 0.0


@pytest.mark.unit
class TestReplayAlerts:
    def test_unsorted_input_is_sorted_first(self):
        spends = [_spend(20, 60), _spend(0, 60), _spend(10, 60)]
        events = replay_alerts(spends, [CostAlertRule("a", 100.0, 60.0)])
        assert [(e.state, e.at_s) for e in events] == [(ALERT_FIRED, 10)]

    def test_flapping_is_visible(self):
        spends = [_spend(0, 100), _spend(100, 100), _spend(200, 100)]
        events = replay_alerts(spends, [CostAlertRule("a", 100.0, 50.0)])
        assert [e.state for e in events] == [ALERT_FIRED, ALERT_RESOLVED, ALERT_FIRED, ALERT_RESOLVED, ALERT_FIRED]

    def test_no_rules_no_events(self):
        assert replay_alerts([_spend(0, 1e6)], []) == []


@dataclasses.dataclass(frozen=True)
class FakeCtx:
    """Минимальный двойник RequestContext: те же свойства и тот же контракт charge (токены проверяются первыми)."""

    tokens_budget: int = 1_000_000
    money_budget_rub: float = 1_000.0
    tokens_spent: int = 0
    money_spent_rub: float = 0.0

    @property
    def tokens_left(self) -> int:
        return max(0, self.tokens_budget - self.tokens_spent)

    @property
    def money_left_rub(self) -> float:
        return max(0.0, self.money_budget_rub - self.money_spent_rub)

    def charge(self, tokens: int = 0, money_rub: float = 0.0) -> "FakeCtx":
        if tokens > self.tokens_left:
            raise BudgetExhausted("agent", RULE_TOKENS, "tokens")
        if money_rub > self.money_left_rub + 1e-9:
            raise BudgetExhausted("agent", RULE_MONEY, "money")
        return dataclasses.replace(self, tokens_spent=self.tokens_spent + tokens,
                                   money_spent_rub=self.money_spent_rub + money_rub)


@pytest.mark.unit
class TestAgentBudgetGuard:
    def test_limits_validation(self):
        with pytest.raises(ValueError):
            AgentLimits(max_steps=0)
        with pytest.raises(ValueError):
            AgentLimits(max_steps=5, max_same_tool=1)
        with pytest.raises(ValueError):
            AgentLimits(max_steps=5, max_money_rub=0)

    def test_allows_until_steps_limit(self):
        g = AgentBudgetGuard(FakeCtx(), AgentLimits(max_steps=3))
        assert g.check().allowed
        assert g.record(tokens=10, money_rub=1.0, tool="a").allowed
        assert g.record(tokens=10, money_rub=1.0, tool="b").allowed
        v = g.record(tokens=10, money_rub=1.0, tool="a")
        assert (v.allowed, v.reason) == (False, STOP_STEPS)
        assert g.steps == 3 and g.tokens_spent == 30 and g.money_spent_rub == pytest.approx(3.0)

    def test_money_preflight_stops_before_overspend(self):
        g = AgentBudgetGuard(FakeCtx(), AgentLimits(max_steps=100, max_money_rub=10.0))
        assert g.record(tokens=1, money_rub=6.0, tool="a").allowed
        assert g.check(est_money_rub=4.0).allowed                 # 6 + 4 == лимит: можно
        v = g.check(est_money_rub=4.01)
        assert (v.allowed, v.reason) == (False, STOP_MONEY)
        assert g.money_spent_rub == pytest.approx(6.0)            # лишнего шага не было

    def test_money_exhausted_exactly(self):
        g = AgentBudgetGuard(FakeCtx(), AgentLimits(max_steps=100, max_money_rub=5.0))
        v = g.record(tokens=1, money_rub=5.0, tool="a")
        assert (v.allowed, v.reason) == (False, STOP_MONEY)

    def test_tokens_preflight(self):
        g = AgentBudgetGuard(FakeCtx(), AgentLimits(max_steps=100, max_tokens=1000))
        assert g.record(tokens=900, money_rub=1.0, tool="a").allowed
        assert g.check(est_tokens=100).allowed
        v = g.check(est_tokens=101)
        assert (v.allowed, v.reason) == (False, STOP_TOKENS)

    def test_tokens_exhausted_without_estimate(self):
        g = AgentBudgetGuard(FakeCtx(), AgentLimits(max_steps=100, max_tokens=500))
        assert g.record(tokens=500, money_rub=0.0, tool="a").reason == STOP_TOKENS

    def test_stuck_tool_stops_even_with_new_arguments(self):
        g = AgentBudgetGuard(FakeCtx(), AgentLimits(max_steps=100, max_same_tool=4))
        for tool in ("a", "b", PAGING, PAGING, PAGING):
            assert g.record(tokens=1, money_rub=0.1, tool=tool).allowed
        v = g.record(tokens=1, money_rub=0.1, tool=PAGING)
        assert (v.allowed, v.reason) == (False, STOP_STUCK) and PAGING in v.detail

    def test_tool_change_or_none_resets_the_series(self):
        g = AgentBudgetGuard(FakeCtx(), AgentLimits(max_steps=100, max_same_tool=3))
        for tool in ("a", "a", "b", "a", "a", None, "a", "a"):
            assert g.record(tokens=1, money_rub=0.1, tool=tool).allowed

    def test_stop_is_sticky(self):
        g = AgentBudgetGuard(FakeCtx(), AgentLimits(max_steps=1))
        first = g.record(tokens=1, money_rub=1.0, tool="a")
        assert not first.allowed
        assert g.check() == first and g.stopped == first
        assert g.record(tokens=1, money_rub=1.0, tool="b") == first      # расход учитывается, вердикт прежний
        assert g.steps == 2

    def test_context_budget_is_respected_and_ctx_is_charged(self):
        ctx = FakeCtx(money_budget_rub=8.0)
        g = AgentBudgetGuard(ctx, AgentLimits(max_steps=100))
        assert g.record(tokens=5, money_rub=3.0, tool="a").allowed
        assert g.ctx.money_spent_rub == pytest.approx(3.0) and ctx.money_spent_rub == 0.0
        assert g.check(est_money_rub=5.0).allowed
        v = g.check(est_money_rub=5.5)
        assert (v.allowed, v.reason) == (False, STOP_MONEY)

    def test_charge_failure_stops_guard_and_keeps_ctx(self):
        g = AgentBudgetGuard(FakeCtx(money_budget_rub=5.0), AgentLimits(max_steps=100))
        v = g.record(tokens=1, money_rub=9.0, tool="a")            # шаг уже случился и стоил больше остатка
        assert (v.allowed, v.reason) == (False, STOP_MONEY)
        assert g.ctx.money_spent_rub == 0.0 and g.money_spent_rub == pytest.approx(9.0)
        g2 = AgentBudgetGuard(FakeCtx(tokens_budget=10), AgentLimits(max_steps=100))
        assert g2.record(tokens=50, money_rub=0.1, tool="a").reason == STOP_TOKENS

    def test_negative_values(self):
        g = AgentBudgetGuard(FakeCtx(), AgentLimits(max_steps=5))
        with pytest.raises(ValueError):
            g.check(est_money_rub=-1)
        with pytest.raises(ValueError):
            g.record(tokens=-1, money_rub=0)


def _real_ctx(**kw):
    try:
        ctx = RequestContext.new(trace_id="t", tenant="analytics", user="u", config_version="cfg", now=0.0,
                                 deadline_s=1800.0, tokens_budget=kw.get("tokens", 100_000),
                                 money_budget_rub=kw.get("money", 150.0))
        ctx.charge(1, 0.0)
    except Exception:
        ctx = None
    if ctx is None:
        pytest.skip("нужны RequestContext.new/charge из урока 1.2 курса 11")
    return ctx


@pytest.mark.unit
class TestRealRequestContext:
    """С настоящим RequestContext из контрактов (урок 1.2). Без него тесты пропускаются."""

    def test_guard_charges_real_context(self):
        g = AgentBudgetGuard(_real_ctx(), AgentLimits(max_steps=10))
        assert g.record(tokens=1000, money_rub=12.5, tool="a").allowed
        assert g.ctx.tokens_spent == 1000 and g.ctx.money_spent_rub == pytest.approx(12.5)

    def test_real_context_budget_stops_agent(self):
        g = AgentBudgetGuard(_real_ctx(money=20.0), AgentLimits(max_steps=100))
        assert g.record(tokens=10, money_rub=12.0, tool="a").allowed
        assert g.check(est_money_rub=9.0).reason == STOP_MONEY
        assert g.record(tokens=10, money_rub=12.0, tool="b").reason == STOP_MONEY


def _replay_through_guard(trace: Trace, guard: AgentBudgetGuard) -> tuple[int, float]:
    """Прогоняет шаги записанного трейса через guard, как если бы он стоял в цикле агента."""
    steps = agent_steps(trace)
    spent = 0.0
    done = 0
    for step in steps:
        if not guard.check(est_money_rub=0.0).allowed:
            break
        spent += step.cost_rub
        done += 1
        if not guard.record(tokens=step.tokens, money_rub=step.cost_rub, tool=step.tool).allowed:
            break
    return done, spent


@pytest.mark.unit
class TestGuardOnStand:
    def _staging_trace(self) -> Trace:
        return next(t for t in _night_traces("staging") if trace_tenant(t) == tk.TENANT_ANALYTICS)

    def test_money_budget_caps_the_runaway_agent(self):
        trace = self._staging_trace()
        guard = AgentBudgetGuard(FakeCtx(money_budget_rub=150.0), AgentLimits(max_steps=500, max_money_rub=150.0))
        done, spent = _replay_through_guard(trace, guard)
        assert guard.stopped is not None and guard.stopped.reason == STOP_MONEY
        assert 20 <= done <= 26
        assert spent <= 150.0 + 15.0          # без оценки последний шаг уже случился; с оценкой - см. следующий тест
        assert spent < 0.03 * agent_total(trace)

    def test_preflight_estimate_prevents_overshoot(self):
        trace = self._staging_trace()
        steps = agent_steps(trace)
        guard = AgentBudgetGuard(FakeCtx(), AgentLimits(max_steps=500, max_money_rub=150.0))
        spent = 0.0
        for step in steps:
            if not guard.check(est_money_rub=step.cost_rub).allowed:
                break
            spent += step.cost_rub
            guard.record(tokens=step.tokens, money_rub=step.cost_rub, tool=step.tool)
        assert spent <= 150.0 + 1e-6 and guard.steps < 30

    def test_stuck_limit_stops_pagination_in_a_few_steps(self):
        trace = self._staging_trace()
        guard = AgentBudgetGuard(FakeCtx(), AgentLimits(max_steps=500, max_same_tool=6))
        done, spent = _replay_through_guard(trace, guard)
        assert guard.stopped.reason == STOP_STUCK
        assert done < 15 and spent < 100.0

    def test_alert_rule_fires_in_minutes_while_total_never_does(self):
        spends = spend_events(_night_traces("staging"))
        events = replay_alerts(spends, RULES)
        fired = [e for e in events if e.state == ALERT_FIRED]
        assert [e.name for e in fired] == ["analytics-15m"]              # общий счёт молчит всю ночь
        started = NIGHT_START_S
        assert 500 < fired[0].at_s - started < 800                       # ~11 минут от начала первой задачи
        assert 2_900 < fired[0].value_rub < 3_300

    def test_production_night_is_quiet(self):
        events = replay_alerts(spend_events(_night_traces("production")), RULES)
        assert [e for e in events if e.state == ALERT_FIRED] == []


def agent_total(trace: Trace) -> float:
    return sum(s.cost_rub for s in agent_steps(trace))


@pytest.mark.unit
class TestEndToEnd:
    """Обе части вместе: алерты из replay_alerts питают таймлайн. Выполняйте после обоих заданий."""

    def test_incident_report_from_traces_and_alerts(self):
        traces = _night_traces("staging")
        alerts = replay_alerts(spend_events(traces), RULES)
        a = analyze_incident(traces, alerts, tenant=tk.TENANT_ANALYTICS)
        assert a.detected_by is not None and a.detected_by.name == "analytics-15m"
        assert 500 < a.detection_delay_s < 800
        assert a.impact.tasks == 28 and 165_000 < a.impact.wasted_rub < 175_000
        assert a.impact.before_detection_rub < 3_500
        md = render_postmortem(a, FULL_NOTES, load_template())
        assert validate_postmortem(md) == []
        assert "analytics-15m" in md and "total-1h" not in md.split("## Таймлайн")[1].split("## Причины")[0]
