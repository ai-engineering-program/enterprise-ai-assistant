import pytest

from app.economics.batch_planner import (
    DEST_BATCH,
    DEST_DEAD_LETTER,
    DEST_SYNC,
    FAILURE_INVALID,
    FAILURE_MISSING,
    MODE_BATCH,
    MODE_SYNC,
    REASON_ATTEMPTS_EXHAUSTED,
    REASON_BATCH_CHEAPER,
    REASON_DEADLINE_PASSED,
    REASON_DEADLINE_TIGHT,
    REASON_NO_PROFILE,
    REASON_PII_BLOCKED,
    REASON_SAVING_TOO_SMALL,
    STATUS_ERRORED,
    STATUS_EXPIRED,
    STATUS_SUCCEEDED,
    BatchItemResult,
    BatchProfile,
    BatchTask,
    PlannerConfig,
    batch_lead_time_s,
    build_report,
    decide,
    expected_cached_tokens,
    plan_tasks,
    process_results,
    split_into_batches,
    sync_duration_s,
    task_costs,
)

HOUR = 3600.0

# Цены из app/routing/models.yaml, ₽ за млн токенов: (input, output, cached_input, batch_multiplier)
PRICES = {
    "strong-default": (2700.0, 5400.0, 1350.0, 0.5),
    "mid-domestic": (540.0, 1080.0, None, 1.0),
}


def cost_fn(model, input_tokens, output_tokens, cached_input_tokens=0, batch=False):
    """Фейк с той же сигнатурой, что у CostCalculator.cost из app/routing/cost.py."""
    p_in, p_out, p_cached, mult = PRICES[model]
    plain = input_tokens - cached_input_tokens
    cached = cached_input_tokens * (p_cached if p_cached is not None else p_in)
    total = (plain * p_in + cached + output_tokens * p_out) / 1_000_000
    return total * (mult if batch else 1.0)


def make_task(task_id="t1", *, deadline_s=48 * HOUR, model="strong-default", **kw):
    params = dict(est_input_tokens=6500, est_output_tokens=400, prefix_tokens=4000)
    params.update(kw)
    return BatchTask(task_id, model, deadline_s, **params)


def make_config(window_s=24 * HOUR, **kw):
    profiles = {
        "strong-default": BatchProfile("strong-default", window_s=window_s),
        "mid-domestic": BatchProfile("mid-domestic", window_s=window_s, pii_allowed=True),
    }
    return PlannerConfig(profiles=profiles, **kw)


def ok_validator(task, text):
    return []


# --------------------------------------------------------------------------
# Окно и стоимость
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestCosts:
    def test_lead_time_uses_window_safety_and_overhead(self):
        profile = BatchProfile("strong-default", window_s=24 * HOUR, overhead_s=600)
        assert batch_lead_time_s(profile, 1.25) == pytest.approx(24 * HOUR * 1.25 + 600)

    def test_lead_time_rejects_safety_below_one(self):
        with pytest.raises(ValueError):
            batch_lead_time_s(BatchProfile("strong-default"), 0.9)

    def test_expected_cached_tokens(self):
        task = make_task()
        assert expected_cached_tokens(task, 0.9) == 3600
        assert expected_cached_tokens(task, 0.0) == 0
        assert expected_cached_tokens(task, 1.0) == 4000

    def test_expected_cached_tokens_validates_hit_rate(self):
        with pytest.raises(ValueError):
            expected_cached_tokens(make_task(), 1.5)

    def test_costs_without_cache(self):
        sync, batch = task_costs(make_task(), make_config(), cost_fn)
        assert sync == pytest.approx(19.71)
        assert batch == pytest.approx(9.855)

    def test_costs_cache_stacks_with_batch(self):
        sync, batch = task_costs(make_task(), make_config(cache_hit_rate=0.9), cost_fn)
        assert sync == pytest.approx(14.85)
        assert batch == pytest.approx(7.425)

    def test_costs_when_provider_does_not_stack_discounts(self):
        cfg = make_config(cache_hit_rate=0.9, stack_cache_with_batch=False)
        sync, batch = task_costs(make_task(), cfg, cost_fn)
        assert sync == pytest.approx(14.85)
        assert batch == pytest.approx(9.855)

    def test_story_totals_for_40k_documents(self):
        cfg = make_config(cache_hit_rate=0.9)
        sync, batch = task_costs(make_task(), cfg, cost_fn)
        assert sync * 40_000 == pytest.approx(594_000)
        assert batch * 40_000 == pytest.approx(297_000)


# --------------------------------------------------------------------------
# Решение sync / batch
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestDecide:
    def test_far_deadline_goes_to_batch(self):
        d = decide(make_task(deadline_s=48 * HOUR), make_config(), cost_fn)
        assert d.mode == MODE_BATCH
        assert d.reason == REASON_BATCH_CHEAPER
        assert d.sync_cost_rub == pytest.approx(19.71)
        assert d.batch_cost_rub == pytest.approx(9.855)
        assert d.saving_rub == pytest.approx(9.855)

    def test_tight_deadline_goes_to_sync(self):
        # окно 24 ч с запасом 1.25 не укладывается в 10 часов
        d = decide(make_task(deadline_s=10 * HOUR), make_config(), cost_fn)
        assert d.mode == MODE_SYNC
        assert d.reason == REASON_DEADLINE_TIGHT
        assert d.batch_cost_rub is None
        assert d.saving_rub == 0.0

    def test_same_deadline_fits_shorter_measured_window(self):
        cfg = make_config(window_s=6 * HOUR)  # 6 ч * 1.25 = 7.5 ч <= 10 ч
        assert decide(make_task(deadline_s=10 * HOUR), cfg, cost_fn).mode == MODE_BATCH

    def test_deadline_exactly_equal_to_lead_time_fits(self):
        cfg = make_config(window_s=6 * HOUR)
        lead = batch_lead_time_s(cfg.profiles["strong-default"], cfg.deadline_safety)
        assert decide(make_task(deadline_s=lead), cfg, cost_fn).mode == MODE_BATCH
        assert decide(make_task(deadline_s=lead - 1), cfg, cost_fn).mode == MODE_SYNC

    def test_now_shifts_remaining_time(self):
        cfg = make_config(window_s=6 * HOUR)
        task = make_task(deadline_s=10 * HOUR)
        assert decide(task, cfg, cost_fn, now_s=0).mode == MODE_BATCH
        late = decide(task, cfg, cost_fn, now_s=4 * HOUR)
        assert (late.mode, late.reason) == (MODE_SYNC, REASON_DEADLINE_TIGHT)

    def test_deadline_in_the_past(self):
        d = decide(make_task(deadline_s=100), make_config(), cost_fn, now_s=200)
        assert (d.mode, d.reason) == (MODE_SYNC, REASON_DEADLINE_PASSED)

    def test_pii_blocked_by_profile(self):
        d = decide(make_task(contains_pii=True), make_config(), cost_fn)
        assert (d.mode, d.reason) == (MODE_SYNC, REASON_PII_BLOCKED)

    def test_pii_allowed_when_profile_permits(self):
        task = make_task(model="mid-domestic", contains_pii=True)
        cfg = make_config(min_saving_rub=0.0)
        d = decide(task, cfg, cost_fn)
        # профиль разрешает ПДн, но у модели нет пакетной скидки: экономии нет
        assert (d.mode, d.reason) == (MODE_SYNC, REASON_SAVING_TOO_SMALL)

    def test_model_without_profile(self):
        cfg = PlannerConfig(profiles={})
        d = decide(make_task(), cfg, cost_fn)
        assert (d.mode, d.reason) == (MODE_SYNC, REASON_NO_PROFILE)
        assert d.sync_cost_rub == pytest.approx(19.71)

    def test_saving_below_minimum_stays_sync(self):
        cfg = make_config(min_saving_rub=10.0)  # экономия 9.855 < 10
        d = decide(make_task(), cfg, cost_fn)
        assert (d.mode, d.reason) == (MODE_SYNC, REASON_SAVING_TOO_SMALL)
        assert d.batch_cost_rub == pytest.approx(9.855)

    def test_plan_tasks_keeps_input_order(self):
        tasks = [make_task("a"), make_task("b", deadline_s=HOUR), make_task("c", contains_pii=True)]
        plan = plan_tasks(tasks, make_config(), cost_fn)
        assert [d.task_id for d in plan] == ["a", "b", "c"]
        assert [d.mode for d in plan] == [MODE_BATCH, MODE_SYNC, MODE_SYNC]

    def test_plan_tasks_rejects_duplicate_ids(self):
        with pytest.raises(ValueError):
            plan_tasks([make_task("a"), make_task("a")], make_config(), cost_fn)


@pytest.mark.unit
class TestSyncDuration:
    def test_story_sync_time_under_quota(self):
        # strong-default: 8 одновременных запросов, одна задача ~7.975 с (расчёт из текста урока)
        assert sync_duration_s(40_000, 7.975, 8) == pytest.approx(39_875)

    def test_quota_share_stretches_time(self):
        assert sync_duration_s(40_000, 7.975, 8, quota_share=0.5) == pytest.approx(79_750)

    def test_zero_tasks(self):
        assert sync_duration_s(0, 7.975, 8) == 0.0

    @pytest.mark.parametrize(
        "args",
        [(-1, 1.0, 8), (10, -1.0, 8), (10, 1.0, 0), (10, 1.0, 8, 0.0), (10, 1.0, 8, 1.5)],
    )
    def test_invalid_arguments(self, args):
        with pytest.raises(ValueError):
            sync_duration_s(*args)


# --------------------------------------------------------------------------
# Разбиение на пакеты
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestSplit:
    def test_split_by_request_limit(self):
        tasks = [make_task(f"t{i}") for i in range(5)]
        profile = BatchProfile("strong-default", max_requests=2)
        split = split_into_batches(tasks, profile)
        assert [len(b.task_ids) for b in split.batches] == [2, 2, 1]
        assert [b.batch_id for b in split.batches] == ["strong-default#1", "strong-default#2", "strong-default#3"]
        assert split.oversized == ()

    def test_split_by_token_limit(self):
        tasks = [make_task(f"t{i}", est_input_tokens=4000, prefix_tokens=0) for i in range(3)]
        profile = BatchProfile("strong-default", max_input_tokens=9000)
        split = split_into_batches(tasks, profile)
        assert [b.input_tokens for b in split.batches] == [8000, 4000]

    def test_priority_then_deadline_order(self):
        tasks = [
            make_task("low_early", deadline_s=10, priority=0),
            make_task("high_late", deadline_s=99, priority=5),
            make_task("low_late", deadline_s=50, priority=0),
            make_task("high_early", deadline_s=20, priority=5),
        ]
        split = split_into_batches(tasks, BatchProfile("strong-default", max_requests=3))
        assert split.batches[0].task_ids == ("high_early", "high_late", "low_early")
        assert split.batches[1].task_ids == ("low_late",)

    def test_oversized_task_is_reported_not_dropped(self):
        tasks = [make_task("big", est_input_tokens=20_000, prefix_tokens=0), make_task("ok")]
        split = split_into_batches(tasks, BatchProfile("strong-default", max_input_tokens=10_000))
        assert split.oversized == ("big",)
        assert [b.task_ids for b in split.batches] == [("ok",)]

    def test_every_task_lands_exactly_once(self):
        tasks = [make_task(f"t{i}", priority=i % 3) for i in range(25)]
        split = split_into_batches(tasks, BatchProfile("strong-default", max_requests=4))
        placed = [tid for b in split.batches for tid in b.task_ids]
        assert sorted(placed) == sorted(t.id for t in tasks)
        assert all(len(b.task_ids) <= 4 for b in split.batches)

    def test_empty_input(self):
        split = split_into_batches([], BatchProfile("strong-default"))
        assert split.batches == () and split.oversized == ()


# --------------------------------------------------------------------------
# Результаты пакета и повторная отправка
# --------------------------------------------------------------------------


def ok(task_id, text="{}"):
    return BatchItemResult(task_id, STATUS_SUCCEEDED, text=text)


@pytest.mark.unit
class TestProcessResults:
    def test_all_valid(self):
        tasks = [make_task("a"), make_task("b")]
        out = process_results(
            tasks, {"a": ok("a"), "b": ok("b")}, ok_validator, make_config(), cost_fn, now_s=6 * HOUR
        )
        assert out.accepted == ("a", "b")
        assert out.retries == ()
        assert out.wasted_rub == 0.0 and out.unbilled_rub == 0.0

    def test_validator_receives_task_and_text(self):
        seen = []

        def validator(task, text):
            seen.append((task.id, text))
            return []

        process_results([make_task("a")], {"a": ok("a", "payload")}, validator, make_config(), cost_fn, now_s=0)
        assert seen == [("a", "payload")]

    def test_invalid_goes_to_next_batch_if_deadline_allows(self):
        cfg = make_config(window_s=6 * HOUR)
        task = make_task("a", deadline_s=30 * HOUR)
        out = process_results(
            [task], {"a": ok("a", "bad")}, lambda t, s: ["inn_checksum"], cfg, cost_fn, now_s=6 * HOUR
        )
        assert out.accepted == ()
        assert out.ids_for(DEST_BATCH) == ("a",)
        retry = out.retries[0]
        assert retry.failure == FAILURE_INVALID
        assert retry.reason == REASON_BATCH_CHEAPER
        assert retry.cost_rub == pytest.approx(9.855)
        # невалидный ответ оплачен по пакетной цене
        assert out.wasted_rub == pytest.approx(9.855)
        assert out.unbilled_rub == 0.0

    def test_invalid_falls_back_to_sync_when_deadline_is_close(self):
        cfg = make_config(window_s=6 * HOUR)
        task = make_task("a", deadline_s=10 * HOUR)
        out = process_results([task], {"a": ok("a", "bad")}, lambda t, s: ["x"], cfg, cost_fn, now_s=6 * HOUR)
        assert out.ids_for(DEST_SYNC) == ("a",)
        retry = out.retries[0]
        assert retry.reason == REASON_DEADLINE_TIGHT
        assert retry.cost_rub == pytest.approx(19.71)

    def test_past_deadline_still_resent_sync(self):
        cfg = make_config(window_s=6 * HOUR)
        task = make_task("a", deadline_s=5 * HOUR)
        out = process_results([task], {"a": BatchItemResult("a", STATUS_EXPIRED)}, ok_validator, cfg, cost_fn, now_s=6 * HOUR)
        assert out.retries[0].destination == DEST_SYNC
        assert out.retries[0].reason == REASON_DEADLINE_PASSED

    def test_errored_expired_and_missing_are_failures_without_bill(self):
        cfg = make_config(window_s=6 * HOUR)
        tasks = [make_task(i, deadline_s=30 * HOUR) for i in ("e", "x", "m")]
        results = {
            "e": BatchItemResult("e", STATUS_ERRORED, error="server_error"),
            "x": BatchItemResult("x", STATUS_EXPIRED),
        }
        out = process_results(tasks, results, ok_validator, cfg, cost_fn, now_s=6 * HOUR)
        assert out.accepted == ()
        assert {r.task_id: r.failure for r in out.retries} == {"e": STATUS_ERRORED, "x": STATUS_EXPIRED, "m": FAILURE_MISSING}
        assert out.wasted_rub == 0.0
        assert out.unbilled_rub == pytest.approx(3 * 9.855)

    def test_succeeded_without_text_counts_as_missing(self):
        cfg = make_config(window_s=6 * HOUR)
        out = process_results(
            [make_task("a", deadline_s=30 * HOUR)],
            {"a": BatchItemResult("a", STATUS_SUCCEEDED, text=None)},
            ok_validator,
            cfg,
            cost_fn,
            now_s=0,
        )
        assert out.retries[0].failure == FAILURE_MISSING

    def test_attempts_exhausted_goes_to_dead_letter(self):
        cfg = make_config(window_s=6 * HOUR, max_attempts=2)
        task = make_task("a", deadline_s=30 * HOUR)
        out = process_results(
            [task], {"a": ok("a")}, lambda t, s: ["bad"], cfg, cost_fn, now_s=6 * HOUR, attempts={"a": 2}
        )
        retry = out.retries[0]
        assert retry.destination == DEST_DEAD_LETTER
        assert retry.reason == REASON_ATTEMPTS_EXHAUSTED
        assert retry.cost_rub == 0.0

    def test_first_attempt_is_default(self):
        cfg = make_config(window_s=6 * HOUR, max_attempts=1)
        out = process_results(
            [make_task("a", deadline_s=30 * HOUR)], {"a": ok("a")}, lambda t, s: ["bad"], cfg, cost_fn, now_s=0
        )
        assert out.retries[0].destination == DEST_DEAD_LETTER

    def test_mixed_batch(self):
        cfg = make_config(window_s=6 * HOUR)
        tasks = [make_task(i, deadline_s=30 * HOUR) for i in ("good", "bad", "err")]
        results = {"good": ok("good", "ok"), "bad": ok("bad", "broken"), "err": BatchItemResult("err", STATUS_ERRORED)}
        out = process_results(
            tasks, results, lambda t, s: [] if s == "ok" else ["x"], cfg, cost_fn, now_s=6 * HOUR
        )
        assert out.accepted == ("good",)
        assert set(out.ids_for(DEST_BATCH)) == {"bad", "err"}


# --------------------------------------------------------------------------
# Отчёт об экономии
# --------------------------------------------------------------------------


@pytest.mark.unit
class TestReport:
    def test_report_without_failures(self):
        cfg = make_config(cache_hit_rate=0.9)
        tasks = [make_task(f"t{i}") for i in range(10)]
        report = build_report(plan_tasks(tasks, cfg, cost_fn))
        assert report.total_tasks == 10 and report.batch_tasks == 10 and report.sync_tasks == 0
        assert report.baseline_sync_cost_rub == pytest.approx(148.5)
        assert report.actual_cost_rub == pytest.approx(74.25)
        assert report.saved_rub == pytest.approx(74.25)
        assert report.saved_ratio == pytest.approx(0.5)

    def test_report_counts_sync_reasons(self):
        tasks = [make_task("a"), make_task("b", deadline_s=HOUR), make_task("c", contains_pii=True), make_task("d", deadline_s=HOUR)]
        report = build_report(plan_tasks(tasks, make_config(), cost_fn))
        assert report.batch_tasks == 1 and report.sync_tasks == 3
        assert dict(report.sync_reasons) == {REASON_DEADLINE_TIGHT: 2, REASON_PII_BLOCKED: 1}
        # sync-задачи платят полную цену: экономия только на одной задаче
        assert report.saved_rub == pytest.approx(9.855)

    def test_report_with_retries_reduces_saving(self):
        cfg = make_config(window_s=6 * HOUR)
        tasks = [make_task("good", deadline_s=30 * HOUR), make_task("bad", deadline_s=10 * HOUR)]
        decisions = plan_tasks(tasks, cfg, cost_fn)
        outcome = process_results(
            tasks,
            {"good": ok("good", "ok"), "bad": ok("bad", "broken")},
            lambda t, s: [] if s == "ok" else ["x"],
            cfg,
            cost_fn,
            now_s=6 * HOUR,
        )
        report = build_report(decisions, [outcome])
        # bad: оплачен как batch (9.855), затем повторён sync (19.71) -> 29.565; good: 9.855
        assert report.baseline_sync_cost_rub == pytest.approx(39.42)
        assert report.actual_cost_rub == pytest.approx(9.855 + 9.855 + 19.71)
        assert report.wasted_rub == pytest.approx(9.855)
        assert report.retried == 1 and report.dead_lettered == 0
        assert report.saved_rub == pytest.approx(0.0, abs=1e-9)

    def test_unbilled_failures_are_not_charged(self):
        cfg = make_config(window_s=6 * HOUR)
        tasks = [make_task("a", deadline_s=30 * HOUR)]
        decisions = plan_tasks(tasks, cfg, cost_fn)
        outcome = process_results(
            tasks, {"a": BatchItemResult("a", STATUS_ERRORED)}, ok_validator, cfg, cost_fn, now_s=6 * HOUR
        )
        report = build_report(decisions, [outcome])
        # ошибка не оплачивается; повтор в следующем пакете стоит 9.855
        assert report.actual_cost_rub == pytest.approx(9.855)
        assert report.wasted_rub == 0.0

    def test_empty_report(self):
        report = build_report([])
        assert report.total_tasks == 0
        assert report.saved_ratio == 0.0


@pytest.mark.integration
class TestBatchPlannerIntegration:
    """Требует реальные цены из app/routing/cost.py (после урока 5.1) и очередь из курса 1."""

    def test_with_real_cost_calculator(self):
        pytest.skip("Requires CostCalculator from course 5 implemented — run manually")
