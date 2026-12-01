import asyncio
import random
import statistics

import pytest

from app.llm.benchmark import SLO
from app.reliability.vtime import now, run_virtual
from app.scaling.load_test import (
    Breach,
    ClassSpec,
    GroupStats,
    LoadReport,
    LoadRequest,
    LoadStepReport,
    RateStep,
    Sample,
    SimulatedSystem,
    build_schedule,
    class_breaches,
    compare_models,
    detect_coordinated_omission,
    find_breach,
    group_stats,
    poisson_arrivals,
    run_closed,
    run_load_test,
    run_open,
    spike_profile,
    staircase,
    summarize,
)

CLASSES = [
    ClassSpec("chat", 0.60, 300, 120, SLO(latency_s=2.5)),
    ClassSpec("rag", 0.25, 1800, 200, SLO(latency_s=4.0)),
    ClassSpec("agent", 0.10, 1200, 300, SLO(latency_s=8.0)),
    ClassSpec("batch", 0.05, 4000, 600, SLO(latency_s=30.0)),
]
BY_NAME = {c.name: c for c in CLASSES}
OVERHEAD = {"rag": 0.3, "agent": 1.0}


def req(index, cls="chat", scheduled=0.0, step=0, prompt=100, output=50):
    return LoadRequest(index, cls, scheduled, step, prompt, output)


def sample(index, cls="chat", *, scheduled=0.0, started=None, finished, ok=True, step=0):
    started = scheduled if started is None else started
    return Sample(req(index, cls, scheduled, step), started, finished, ok, "" if ok else "boom")


class FixedSystem:
    """Система с `slots` слотами и фиксированным временем обслуживания (виртуальное время)."""

    def __init__(self, slots, service_s):
        self.slots, self.service_s = slots, service_s
        self.sem = None
        self.cancelled = 0
        self.started = 0

    async def __call__(self, request):
        if self.sem is None:
            self.sem = asyncio.Semaphore(self.slots)
        async with self.sem:
            self.started += 1
            try:
                await asyncio.sleep(self.service_s)
            except asyncio.CancelledError:
                self.cancelled += 1
                raise


# ---------------------------------------------------------------------------
# Упражнение 1. Пуассоновский поток и расписание
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestArrivals:
    def test_zero_rate_gives_no_arrivals(self):
        assert poisson_arrivals(0, 10, random.Random(1)) == []

    def test_times_sorted_and_inside_window(self):
        times = poisson_arrivals(5, 20, random.Random(1), start_s=10.0)
        assert times == sorted(times)
        assert times and all(10.0 <= t < 30.0 for t in times)

    def test_count_close_to_rate_times_duration(self):
        times = poisson_arrivals(50, 100, random.Random(1))
        assert 0.92 * 5000 <= len(times) <= 1.08 * 5000

    def test_gaps_are_exponential_not_a_grid(self):
        times = poisson_arrivals(20, 500, random.Random(3))
        gaps = [b - a for a, b in zip(times, times[1:])]
        mean = statistics.mean(gaps)
        assert mean == pytest.approx(1 / 20, rel=0.06)
        # у экспоненциального распределения стандартное отклонение равно среднему; у «ровной сетки» оно было бы ~0
        assert 0.9 <= statistics.pstdev(gaps) / mean <= 1.1

    def test_deterministic_for_seed(self):
        a = poisson_arrivals(10, 30, random.Random(5))
        assert a == poisson_arrivals(10, 30, random.Random(5))
        assert a != poisson_arrivals(10, 30, random.Random(6))

    def test_invalid_arguments(self):
        with pytest.raises(ValueError):
            poisson_arrivals(-1, 10, random.Random(1))
        with pytest.raises(ValueError):
            poisson_arrivals(5, 0, random.Random(1))


@pytest.mark.unit
class TestSchedule:
    def test_indices_steps_and_order(self):
        profile = staircase([5, 10], 30)
        schedule = build_schedule(profile, CLASSES, seed=1)
        assert [r.index for r in schedule] == list(range(len(schedule)))
        times = [r.scheduled_s for r in schedule]
        assert times == sorted(times) and 0 <= times[0] and times[-1] < 60
        assert all((r.step == 0) == (r.scheduled_s < 30) for r in schedule)
        first = sum(1 for r in schedule if r.step == 0)
        second = len(schedule) - first
        assert 105 <= first <= 195          # 5 rps * 30 s = 150
        assert 230 <= second <= 370         # 10 rps * 30 s = 300

    def test_mix_follows_weights(self):
        schedule = build_schedule(staircase([100], 60), CLASSES, seed=2)
        shares = {c.name: sum(1 for r in schedule if r.class_name == c.name) / len(schedule) for c in CLASSES}
        for spec in CLASSES:
            assert shares[spec.name] == pytest.approx(spec.weight, abs=0.03)

    def test_lengths_depend_on_class_and_are_bounded(self):
        schedule = build_schedule(staircase([100], 60), CLASSES, seed=3)
        for spec in CLASSES:
            mine = [r for r in schedule if r.class_name == spec.name]
            assert all(1 <= r.prompt_tokens <= spec.prompt_median * 8 for r in mine)
            assert all(1 <= r.output_tokens <= spec.output_median * 8 for r in mine)
        chat = statistics.median(r.prompt_tokens for r in schedule if r.class_name == "chat")
        batch = statistics.median(r.prompt_tokens for r in schedule if r.class_name == "batch")
        assert batch > 5 * chat
        assert len({r.prompt_tokens for r in schedule if r.class_name == "chat"}) > 20   # распределение, а не константа

    def test_zero_rate_step_is_empty_but_keeps_offset(self):
        schedule = build_schedule(staircase([0, 20], 10), CLASSES, seed=4)
        assert schedule and all(r.step == 1 and 10 <= r.scheduled_s < 20 for r in schedule)

    def test_deterministic_and_seed_sensitive(self):
        profile = staircase([10, 20], 10)
        assert build_schedule(profile, CLASSES, seed=9) == build_schedule(profile, CLASSES, seed=9)
        assert build_schedule(profile, CLASSES, seed=9) != build_schedule(profile, CLASSES, seed=10)

    def test_validation(self):
        with pytest.raises(ValueError):
            build_schedule([], CLASSES)
        with pytest.raises(ValueError):
            build_schedule(staircase([5], 10), [])
        with pytest.raises(ValueError):
            build_schedule(staircase([5], 10), [CLASSES[0], CLASSES[0]])


# ---------------------------------------------------------------------------
# Упражнение 1. Открытая и закрытая модели
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestRunOpen:
    def test_open_model_does_not_wait_for_responses(self):
        async def scenario():
            schedule = [req(i, scheduled=i * 0.5) for i in range(10)]

            async def hanging(_request):
                await asyncio.sleep(1000)

            samples = await run_open(hanging, schedule)
            return samples, now()

        samples, finished_at = run_virtual(scenario)
        assert all(abs(s.lag_s) < 1e-9 for s in samples)         # каждый запрос ушёл ровно по плану
        assert finished_at == pytest.approx(4.5 + 1000)          # последний ушёл в 4.5 с, а не в 10 * 1000 с

    def test_latency_is_measured_from_planned_time(self):
        async def scenario():
            schedule = [req(0, scheduled=0.0), req(1, scheduled=0.5), req(2, scheduled=1.0)]
            return await run_open(FixedSystem(1, 2.0), schedule)

        samples = run_virtual(scenario)
        assert [s.finished_s for s in samples] == pytest.approx([2.0, 4.0, 6.0])
        assert [s.latency_s for s in samples] == pytest.approx([2.0, 3.5, 5.0])
        assert [s.started_s for s in samples] == pytest.approx([0.0, 0.5, 1.0])    # очередь — внутри системы

    def test_max_users_adds_generator_lag_but_not_latency_change(self):
        async def scenario():
            schedule = [req(0, scheduled=0.0), req(1, scheduled=0.5), req(2, scheduled=1.0)]
            return await run_open(FixedSystem(1, 2.0), schedule, max_users=1)

        samples = run_virtual(scenario)
        assert [s.started_s for s in samples] == pytest.approx([0.0, 2.0, 4.0])
        assert [s.lag_s for s in samples] == pytest.approx([0.0, 1.5, 3.0])
        assert [s.service_s for s in samples] == pytest.approx([2.0, 2.0, 2.0])     # наивный замер: «всё хорошо»
        assert [s.latency_s for s in samples] == pytest.approx([2.0, 3.5, 5.0])     # замер от плана: правда

    def test_errors_and_timeouts_are_results(self):
        async def scenario():
            async def flaky(request):
                if request.index == 0:
                    raise ValueError("boom")
                await asyncio.sleep(5)

            schedule = [req(0, scheduled=0.0), req(1, scheduled=1.0)]
            return await run_open(flaky, schedule, timeout_s=1.0)

        first, second = run_virtual(scenario)
        assert (first.ok, first.error) == (False, "ValueError")
        assert (second.ok, second.error) == (False, "timeout")
        assert second.service_s == pytest.approx(1.0)

    def test_samples_complete_and_sorted(self):
        async def scenario():
            schedule = build_schedule(staircase([20], 5), CLASSES, seed=1)
            return schedule, await run_open(SimulatedSystem(slots=8), schedule)

        schedule, samples = run_virtual(scenario)
        assert [s.request for s in samples] == schedule
        assert all(s.ok for s in samples)

    def test_outer_cancellation_cancels_requests(self):
        async def scenario():
            system = FixedSystem(100, 100.0)
            schedule = [req(i, scheduled=i * 1.0) for i in range(6)]       # планово до 5 с
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(run_open(system, schedule), timeout=2.5)
            await asyncio.sleep(0)
            return system, [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]

        system, leftovers = run_virtual(scenario)
        assert system.started == 3 and system.cancelled == 3              # ушли запросы 0, 1, 2
        assert leftovers == []

    def test_validation_and_empty(self):
        async def scenario():
            with pytest.raises(ValueError):
                await run_open(FixedSystem(1, 1.0), [req(0)], max_users=0)
            return await run_open(FixedSystem(1, 1.0), [])

        assert run_virtual(scenario) == []


@pytest.mark.unit
class TestRunClosed:
    def test_closed_user_waits_for_response(self):
        async def scenario():
            schedule = [req(i, scheduled=0.1 * i) for i in range(3)]       # плановое время должно игнорироваться
            return await run_closed(FixedSystem(10, 2.0), schedule, users=1)

        samples = run_virtual(scenario)
        assert [s.started_s for s in samples] == pytest.approx([0.0, 2.0, 4.0])
        assert [s.finished_s for s in samples] == pytest.approx([2.0, 4.0, 6.0])
        assert [s.request.scheduled_s for s in samples] == pytest.approx([0.0, 2.0, 4.0])   # = started
        assert all(s.latency_s == pytest.approx(s.service_s) for s in samples)

    def test_users_work_in_parallel(self):
        async def scenario():
            return await run_closed(FixedSystem(10, 2.0), [req(i) for i in range(4)], users=2)

        samples = run_virtual(scenario)
        assert sorted(s.started_s for s in samples) == pytest.approx([0.0, 0.0, 2.0, 2.0])
        assert max(s.finished_s for s in samples) == pytest.approx(4.0)

    def test_think_time_between_requests(self):
        async def scenario():
            return await run_closed(FixedSystem(10, 2.0), [req(i) for i in range(3)], users=1, think_s=1.0)

        samples = run_virtual(scenario)
        assert [s.started_s for s in samples] == pytest.approx([0.0, 3.0, 6.0])

    def test_each_request_executed_once_and_sorted(self):
        async def scenario():
            return await run_closed(FixedSystem(3, 1.0), [req(i) for i in range(20)], users=5)

        samples = run_virtual(scenario)
        assert [s.request.index for s in samples] == list(range(20))

    def test_validation_and_empty(self):
        async def scenario():
            with pytest.raises(ValueError):
                await run_closed(FixedSystem(1, 1.0), [req(0)], users=0)
            with pytest.raises(ValueError):
                await run_closed(FixedSystem(1, 1.0), [req(0)], users=1, think_s=-1)
            return await run_closed(FixedSystem(1, 1.0), [], users=3)

        assert run_virtual(scenario) == []


# ---------------------------------------------------------------------------
# Упражнение 2. Отчёты
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestGroupStats:
    def test_counts_shares_and_percentiles(self):
        samples = [sample(i, finished=0.5) for i in range(8)]
        samples.append(sample(8, finished=3.0))                    # успешный, но дольше 2,5 с
        samples.append(sample(9, finished=0.1, ok=False))          # быстрая ошибка — не «хороший» ответ
        stats = group_stats(samples, BY_NAME)
        assert (stats.requests, stats.ok, stats.good) == (10, 9, 8)
        assert stats.good_share == pytest.approx(0.8)
        assert stats.error_share == pytest.approx(0.1)
        assert stats.p50_s == 0.5
        assert stats.p95_s == 3.0 and stats.p99_s == 3.0           # nearest-rank по 9 успешным; ошибка не в перцентилях

    def test_latency_is_from_planned_time_and_boundary_is_inclusive(self):
        on_time = sample(0, scheduled=0.0, started=1.5, finished=2.5)       # 2,5 с от плана — ровно SLO чата
        late = sample(1, scheduled=0.0, started=1.5, finished=2.6)
        stats = group_stats([on_time, late], BY_NAME)
        assert stats.good == 1
        assert stats.p95_s == pytest.approx(2.6)

    def test_slo_is_per_class(self):
        slow = [sample(0, "chat", finished=5.0), sample(1, "batch", finished=5.0)]
        assert group_stats(slow[:1], BY_NAME).good == 0
        assert group_stats(slow[1:], BY_NAME).good == 1

    def test_empty_and_all_failed(self):
        empty = group_stats([], BY_NAME)
        assert (empty.requests, empty.good_share, empty.error_share) == (0, 0.0, 0.0)
        assert empty.p95_s is None
        failed = group_stats([sample(0, finished=1.0, ok=False)], BY_NAME)
        assert failed.error_share == 1.0 and failed.p50_s is None and failed.good_share == 0.0

    def test_unknown_class(self):
        with pytest.raises(ValueError):
            group_stats([sample(0, "voice", finished=1.0)], BY_NAME)


@pytest.mark.unit
class TestSummarize:
    def build(self):
        profile = [RateStep(2, 30), RateStep(4, 30)]
        samples = [
            sample(0, "chat", scheduled=1.0, finished=2.0, step=0),
            sample(1, "chat", scheduled=2.0, finished=9.0, step=0),               # плохой
            sample(2, "rag", scheduled=3.0, finished=4.0, step=0),
            sample(3, "chat", scheduled=31.0, finished=35.0, step=1, ok=False),
            sample(4, "chat", scheduled=32.0, finished=100.0, step=1),             # закончился далеко за ступенью
        ]
        return profile, samples

    def test_steps_and_totals(self):
        profile, samples = self.build()
        report = summarize(samples, CLASSES, profile)
        assert isinstance(report, LoadReport) and report.duration_s == 60
        s0, s1 = report.steps
        assert (s0.index, s0.start_s, s0.duration_s, s0.planned_rps) == (0, 0.0, 30, 2)
        assert (s1.index, s1.start_s, s1.planned_rps) == (1, 30.0, 4)
        assert s0.total.requests == 3 and s0.total.good == 2
        assert s0.offered_rps == pytest.approx(3 / 30) and s0.goodput_rps == pytest.approx(2 / 30)
        assert s1.total.requests == 2 and s1.total.good == 0 and s1.total.error_share == 0.5
        assert report.total.requests == 5 and report.total.good == 2

    def test_by_class_includes_empty_classes(self):
        profile, samples = self.build()
        report = summarize(samples, CLASSES, profile)
        assert set(report.by_class) == {"chat", "rag", "agent", "batch"}
        assert set(report.steps[0].by_class) == {"chat", "rag", "agent", "batch"}
        assert report.by_class["chat"].requests == 4 and report.by_class["agent"].requests == 0
        assert report.steps[0].by_class["rag"].good == 1
        assert report.steps[1].by_class["rag"].requests == 0

    def test_sample_belongs_to_arrival_step(self):
        profile, samples = self.build()
        report = summarize(samples, CLASSES, profile)
        assert report.steps[1].by_class["chat"].requests == 2     # закончился на 100 с, но пришёл на ступени 1

    def test_empty_step_is_present(self):
        report = summarize([], CLASSES, [RateStep(0, 10), RateStep(5, 10)])
        assert len(report.steps) == 2 and report.steps[0].total.requests == 0
        assert report.steps[1].start_s == 10

    def test_validation(self):
        with pytest.raises(ValueError):
            summarize([], CLASSES, [])
        with pytest.raises(ValueError):
            summarize([sample(0, finished=1.0, step=3)], CLASSES, [RateStep(1, 10)])
        with pytest.raises(ValueError):
            summarize([sample(0, "voice", finished=1.0)], CLASSES, [RateStep(1, 10)])


def gs(requests, good_share, p95=1.0):
    good = round(requests * good_share)
    return GroupStats(requests, requests, good, p95, p95, p95, good / requests if requests else 0.0, 0.0)


def fake_report(rates, shares, requests=100):
    """shares[i] = {класс: good_share} для ступени i (классов без записи считаем идеальными)."""
    names = ["chat", "rag", "agent", "batch"]
    steps = []
    for i, rate in enumerate(rates):
        by_class = {n: gs(requests, shares[i].get(n, 1.0), p95=2.0 + i) for n in names}
        if isinstance(shares[i].get("_n"), dict):
            by_class.update({n: gs(shares[i]["_n"][n], shares[i].get(n, 1.0)) for n in shares[i]["_n"]})
        total = gs(requests * 4, 1.0)
        steps.append(LoadStepReport(i, i * 60.0, 60.0, rate, requests * 4 / 60, 1.0, total, by_class))
    return LoadReport(tuple(steps), gs(1, 1.0), {n: gs(1, 1.0) for n in names}, 60.0 * len(rates))


@pytest.mark.unit
class TestBreach:
    def test_no_breach(self):
        report = fake_report([5, 10, 15], [{}, {}, {"chat": 0.95}])           # ровно 95% — не нарушение (строго меньше)
        assert find_breach(report) is None
        assert all(v is None for v in class_breaches(report).values())

    def test_first_breach_and_sustainable_rps(self):
        report = fake_report([5, 10, 15, 20], [{}, {}, {"chat": 0.80}, {"chat": 0.2, "rag": 0.5}])
        breach = find_breach(report)
        assert isinstance(breach, Breach)
        assert (breach.step, breach.planned_rps, breach.class_name) == (2, 15, "chat")
        assert breach.good_share == pytest.approx(0.80) and breach.p95_s == pytest.approx(4.0)
        assert breach.sustainable_rps == 10
        per_class = class_breaches(report)
        assert per_class["chat"].step == 2 and per_class["rag"].step == 3
        assert per_class["agent"] is None and per_class["batch"] is None

    def test_breach_on_first_step_has_no_sustainable_rps(self):
        report = fake_report([5, 10], [{"agent": 0.1}, {}])
        assert find_breach(report).sustainable_rps is None

    def test_only_first_bad_step_counts(self):
        report = fake_report([5, 10, 15], [{}, {"chat": 0.5}, {}])     # на третьей ступени «снова хорошо»
        assert find_breach(report).step == 1

    def test_too_few_requests_are_not_judged(self):
        report = fake_report([5, 10, 15], [{}, {"agent": 0.0, "_n": {"agent": 5}}, {"agent": 0.5}])
        assert class_breaches(report)["agent"].step == 2
        assert class_breaches(report, min_requests=3)["agent"].step == 1

    def test_threshold_is_configurable(self):
        report = fake_report([5, 10], [{}, {"chat": 0.97}])
        assert find_breach(report) is None
        assert find_breach(report, min_good_share=0.99).class_name == "chat"

    def test_ties_prefer_lower_good_share_then_name(self):
        report = fake_report([5, 10], [{}, {"chat": 0.9, "rag": 0.6, "agent": 0.6}])
        assert find_breach(report).class_name == "agent"


# ---------------------------------------------------------------------------
# Упражнение 2. Coordinated omission
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestCoDetection:
    def test_on_time_generator_is_not_suspected_even_when_system_is_slow(self):
        samples = [sample(i, scheduled=i * 0.1, finished=i * 0.1 + 20.0) for i in range(40)]
        report = detect_coordinated_omission(samples)
        assert report.p95_service_s == pytest.approx(20.0)
        assert report.ratio == pytest.approx(1.0) and report.lag_p95_s == pytest.approx(0.0)
        assert report.suspected is False

    def test_blocked_generator_is_suspected(self):
        samples = [sample(i, scheduled=i * 0.1, started=i * 1.0, finished=i * 1.0 + 1.0) for i in range(40)]
        report = detect_coordinated_omission(samples)
        assert report.p95_service_s == pytest.approx(1.0)
        assert report.p95_scheduled_s > 20 * report.p95_service_s / 2
        assert report.ratio > 5 and report.lag_p95_s > 30
        assert report.suspected is True

    def test_lag_alone_is_enough(self):
        samples = [sample(i, scheduled=0.0, started=0.5, finished=10.5) for i in range(20)]   # ratio ~1.05, lag 0.5 с
        report = detect_coordinated_omission(samples)
        assert report.ratio < 1.25 and report.lag_p95_s == pytest.approx(0.5)
        assert report.suspected is True

    def test_failures_do_not_enter_latency_percentiles(self):
        samples = [sample(i, finished=1.0) for i in range(19)] + [sample(19, finished=99.0, ok=False)]
        assert detect_coordinated_omission(samples).p95_scheduled_s == pytest.approx(1.0)

    def test_no_successful_samples_and_empty(self):
        failed = detect_coordinated_omission([sample(0, finished=1.0, ok=False)])
        assert failed.p95_service_s is None and failed.p95_scheduled_s is None and failed.ratio == 1.0
        empty = detect_coordinated_omission([])
        assert empty.lag_p95_s == 0.0 and empty.suspected is False


def closed_run(n, service_s, gap_s):
    return [sample(i, started=i * gap_s, scheduled=i * gap_s, finished=i * gap_s + service_s) for i in range(n)]


@pytest.mark.unit
class TestCompareModels:
    def test_closed_run_hides_the_queue(self):
        open_samples = [sample(i, scheduled=i * 0.5, finished=i * 0.5 + 10.0) for i in range(20)]
        result = compare_models(open_samples, closed_run(20, 1.0, 0.5), planned_rps=2.0)
        assert result.open_p95_s == pytest.approx(10.0) and result.closed_p95_s == pytest.approx(1.0)
        assert result.ratio == pytest.approx(10.0)
        assert result.closed_rps == pytest.approx(20 / 10.5)
        assert result.load_ratio == pytest.approx(20 / 10.5 / 2.0)
        assert result.suspected is True

    def test_consistent_models_are_not_suspected(self):
        open_samples = [sample(i, scheduled=i * 0.5, finished=i * 0.5 + 1.2) for i in range(20)]
        result = compare_models(open_samples, closed_run(20, 1.0, 0.5), planned_rps=1.5)
        assert result.ratio == pytest.approx(1.2) and result.load_ratio > 1.2
        assert result.suspected is False

    def test_silently_reduced_load_is_suspected(self):
        open_samples = [sample(i, finished=1.0) for i in range(20)]
        result = compare_models(open_samples, closed_run(20, 1.0, 1.0), planned_rps=2.0)
        assert result.ratio == pytest.approx(1.0) and result.load_ratio < 0.9
        assert result.suspected is True

    def test_undefined_cases(self):
        failed = [sample(0, finished=1.0, ok=False)]
        result = compare_models(failed, [], planned_rps=1.0)
        assert result.open_p95_s is None and result.closed_p95_s is None
        assert result.ratio == 1.0 and result.closed_rps == 0.0 and result.suspected is True
        with pytest.raises(ValueError):
            compare_models([], [], planned_rps=0)


# ---------------------------------------------------------------------------
# Оба упражнения вместе: фейковая система на виртуальном времени
# ---------------------------------------------------------------------------


def run_mix(profile, *, seed=7, system_kwargs=None, **kwargs):
    async def scenario():
        system = SimulatedSystem(slots=16, class_overhead_s=OVERHEAD, **(system_kwargs or {}))
        return await run_load_test(system, profile, CLASSES, seed=seed, **kwargs)

    return run_virtual(scenario)


@pytest.mark.unit
class TestEndToEnd:
    def test_staircase_finds_the_breaking_point(self):
        result = run_mix(staircase([4, 8, 16, 24], 40))
        report = result.report
        assert [round(s.planned_rps) for s in report.steps] == [4, 8, 16, 24]
        assert report.steps[0].total.good_share >= 0.97 and report.steps[1].total.good_share >= 0.97
        assert report.steps[3].total.good_share < 0.5
        assert result.breach is not None
        assert result.breach.step == 2 and result.breach.sustainable_rps == 8
        assert result.breach.class_name in {"chat", "rag"}        # самые строгие SLO ломаются первыми
        assert report.by_class["batch"].requests > 0

    def test_deterministic(self):
        profile = staircase([4, 16], 30)
        assert run_mix(profile, seed=3).report == run_mix(profile, seed=3).report

    def test_closed_loop_and_paced_generator_hide_the_overload(self):
        profile = staircase([14], 90)
        schedule = build_schedule(profile, CLASSES, seed=3)

        async def scenario():
            def system():
                return SimulatedSystem(slots=16, class_overhead_s=OVERHEAD)

            open_run = await run_open(system(), schedule)
            paced = await run_open(system(), schedule, max_users=16)
            closed = await run_closed(system(), schedule, users=16)
            return open_run, paced, closed

        open_run, paced, closed = run_virtual(scenario)
        assert detect_coordinated_omission(open_run).suspected is False       # очередь в системе — честная задержка
        assert detect_coordinated_omission(open_run).p95_scheduled_s > 10
        assert detect_coordinated_omission(paced).suspected is True            # 16 «пользователей»: генератор опаздывает
        assert detect_coordinated_omission(closed).p95_scheduled_s < 6
        comparison = compare_models(open_run, closed, planned_rps=14)
        assert comparison.suspected is True and comparison.ratio > 3
        assert comparison.load_ratio < 0.9                                      # закрытый прогон тихо снизил нагрузку
        # открытый и «с пулом» прогоны от планового времени видят одно и то же
        p_open = detect_coordinated_omission(open_run).p95_scheduled_s
        assert detect_coordinated_omission(paced).p95_scheduled_s == pytest.approx(p_open, rel=0.05)

    def test_spike_and_recovery(self):
        result = run_mix(spike_profile(6, 20, before_s=60, spike_s=20, after_s=120), seed=5)
        steps = result.report.steps
        assert steps[0].total.good_share >= 0.97
        assert steps[1].total.good_share < 0.5
        assert steps[2].total.good_share < steps[0].total.good_share        # хвост очереди после всплеска
        assert result.breach.step == 1

    def test_realistic_mix_vs_chat_only(self):
        async def chat_only():
            return await run_load_test(
                SimulatedSystem(slots=16, class_overhead_s=OVERHEAD), staircase([4, 8, 16, 32], 30), CLASSES[:1], seed=5
            )

        simple = run_virtual(chat_only)
        mixed = run_mix(staircase([4, 8, 16, 32], 30), seed=5)
        assert simple.breach.step == 3 and simple.breach.sustainable_rps == 16
        assert mixed.breach.step == 2 and mixed.breach.sustainable_rps == 8     # смесь классов ломается вдвое раньше

    def test_overload_protection_shows_up_as_errors(self):
        result = run_mix(staircase([6, 16], 60), system_kwargs={"max_waiting": 20})
        assert result.report.steps[0].total.error_share == 0.0
        assert result.report.steps[1].total.error_share > 0.05
        assert result.breach.step == 1
