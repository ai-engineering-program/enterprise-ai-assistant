import asyncio
import math

import pytest

from app.reliability.adaptive_limit import (
    CLASS_BACKGROUND,
    CLASS_INTERACTIVE,
    CLASS_VIP,
    CLASSES,
    REASON_OK,
    REASON_OVER_LIMIT,
    REASON_RESERVED,
    REASON_STARVATION_GUARD,
    REASON_TOO_COSTLY,
    SIM_AIMD_CONFIG,
    SIM_SHED_CONFIG,
    AimdConfig,
    AimdLimiter,
    LoadShedder,
    RequestRecord,
    ShedConfig,
    SimResult,
    adaptive_policy,
    arrivals,
    build_report,
    decide_shed,
    ewma,
    gradient_step,
    percentile,
    provider_speedup_slowdown,
    run_simulation,
    static_policy,
    summarize_class,
)
from app.reliability.admission import AdmissionController, ConcurrencyLimit
from app.reliability.vtime import ManualClock, now, run_virtual


def _aimd(**kw) -> AimdLimiter:
    base = dict(initial=10, minimum=2, maximum=40, increase=1.0, decrease_factor=0.7, cooldown_s=1.0)
    base.update(kw)
    return AimdLimiter(AimdConfig(**base))


# ---------------------------------------------------------------- Задание 1: адаптивный лимит


@pytest.mark.unit
class TestEwma:
    def test_first_observation_is_the_value(self):
        assert ewma(None, 3.0, 0.2) == 3.0

    def test_formula(self):
        assert ewma(10.0, 20.0, 0.25) == pytest.approx(12.5)

    def test_alpha_one_follows_the_last_value(self):
        assert ewma(10.0, 7.0, 1.0) == 7.0

    @pytest.mark.parametrize("alpha", [0.0, -0.1, 1.5])
    def test_bad_alpha(self, alpha):
        with pytest.raises(ValueError):
            ewma(1.0, 1.0, alpha)

    @pytest.mark.parametrize("value", [float("nan"), float("inf")])
    def test_bad_value(self, value):
        with pytest.raises(ValueError):
            ewma(1.0, value, 0.2)


@pytest.mark.unit
class TestAimdLimiter:
    def test_initial_limit_is_published(self):
        aimd = _aimd(initial=12)
        assert aimd.limit == 12
        assert aimd.target.limit == 12

    def test_uses_external_concurrency_limit(self):
        shared = ConcurrencyLimit(5, minimum=2, maximum=40)
        aimd = AimdLimiter(AimdConfig(initial=10, minimum=2, maximum=40), limit=shared)
        assert aimd.target is shared
        assert shared.limit == 10

    def test_success_adds_increase_over_limit(self):
        aimd = _aimd(initial=10)
        aimd.observe(1.0, True, in_flight=10)
        assert aimd.snapshot().limit_exact == pytest.approx(10 + 1 / 10)

    def test_additive_growth_is_about_one_per_window(self):
        aimd = _aimd(initial=10)
        for _ in range(12):
            aimd.observe(1.0, True, in_flight=aimd.limit)
        assert aimd.limit == 11
        for _ in range(200):
            aimd.observe(1.0, True, in_flight=aimd.limit)
        assert 20 <= aimd.limit <= 25   # ~ +1 за каждые limit ответов, а не ×2

    def test_no_growth_when_limit_is_not_used(self):
        aimd = _aimd(initial=10)
        for _ in range(50):
            aimd.observe(1.0, True, in_flight=2)   # занято 2 из 10 < 50%
        assert aimd.limit == 10
        assert aimd.snapshot().increases == 0

    def test_growth_when_in_flight_unknown(self):
        aimd = _aimd(initial=10)
        for _ in range(12):
            aimd.observe(1.0, True)
        assert aimd.limit == 11

    def test_error_cuts_multiplicatively(self):
        aimd = _aimd(initial=10)
        assert aimd.observe(1.0, False, now=0.0) == 7
        assert aimd.snapshot().decreases == 1

    def test_cooldown_allows_one_decrease_per_window(self):
        aimd = _aimd(initial=20, cooldown_s=1.0)
        aimd.observe(1.0, False, now=0.0)
        aimd.observe(1.0, False, now=0.5)
        assert aimd.limit == 14
        aimd.observe(1.0, False, now=1.0)    # ровно cooldown_s спустя: снижение разрешено
        assert aimd.limit == 9

    def test_without_now_every_error_cuts(self):
        aimd = _aimd(initial=20)
        aimd.observe(1.0, False)
        aimd.observe(1.0, False)
        assert aimd.limit == 9

    def test_no_growth_inside_cooldown_after_congestion(self):
        aimd = _aimd(initial=20, cooldown_s=5.0, latency_target_s=2.0, alpha=1.0)
        aimd.observe(3.0, True, in_flight=20, now=0.0)    # перегрузка: 20 -> 14
        assert aimd.limit == 14
        aimd.observe(3.0, True, in_flight=14, now=1.0)    # всё ещё перегрузка, но cooldown: ничего не меняем
        assert aimd.limit == 14
        assert aimd.snapshot().increases == 0

    def test_never_below_minimum(self):
        aimd = _aimd(initial=10, minimum=3)
        for _ in range(20):
            aimd.observe(1.0, False)
        assert aimd.limit == 3

    def test_never_above_maximum(self):
        aimd = _aimd(initial=9, maximum=10)
        for _ in range(500):
            aimd.observe(1.0, True, in_flight=aimd.limit)
        assert aimd.limit == 10

    def test_latency_above_target_is_congestion(self):
        aimd = _aimd(initial=10, latency_target_s=2.0, alpha=1.0)
        aimd.observe(3.0, True, in_flight=10, now=0.0)
        assert aimd.limit == 7
        aimd2 = _aimd(initial=10, latency_target_s=2.0, alpha=1.0)
        aimd2.observe(1.0, True, in_flight=10, now=0.0)
        assert aimd2.snapshot().decreases == 0 and aimd2.snapshot().increases == 1

    def test_latency_equal_to_target_is_not_congestion(self):
        aimd = _aimd(initial=10, latency_target_s=2.0, alpha=1.0)
        aimd.observe(2.0, True, in_flight=10, now=0.0)
        assert aimd.snapshot().decreases == 0

    def test_smoothing_ignores_a_single_spike(self):
        aimd = _aimd(initial=10, latency_target_s=2.0, alpha=0.2)
        for t in range(5):
            aimd.observe(1.0, True, in_flight=10, now=float(t))
        aimd.observe(5.0, True, in_flight=10, now=5.0)   # EWMA = 1.8 < 2.0
        assert aimd.snapshot().decreases == 0
        assert aimd.smoothed_latency_s == pytest.approx(1.8)

    def test_sustained_slowdown_cuts(self):
        aimd = _aimd(initial=10, latency_target_s=2.0, alpha=0.2)
        for t in range(5):
            aimd.observe(1.0, True, in_flight=10, now=float(t))
        for t in range(5, 15):
            aimd.observe(5.0, True, in_flight=10, now=float(t))
        assert aimd.snapshot().decreases >= 1
        assert aimd.limit < 10

    def test_failed_samples_do_not_enter_the_average(self):
        aimd = _aimd(initial=10, alpha=0.5)
        aimd.observe(2.0, True, in_flight=10)
        aimd.observe(100.0, False, now=0.0)
        assert aimd.smoothed_latency_s == pytest.approx(2.0)

    def test_failure_before_any_success_leaves_average_empty(self):
        aimd = _aimd()
        aimd.observe(30.0, False, now=0.0)
        assert aimd.smoothed_latency_s is None

    @pytest.mark.parametrize("latency", [-1.0, float("nan"), float("inf")])
    def test_bad_latency_raises_and_keeps_state(self, latency):
        aimd = _aimd()
        with pytest.raises(ValueError):
            aimd.observe(latency, True)
        snapshot = aimd.snapshot()
        assert snapshot.samples == 0 and snapshot.limit == 10

    def test_subscribers_are_notified_on_change_only(self):
        aimd = _aimd(initial=10)
        seen: list[int] = []
        aimd.target.subscribe(seen.append)
        aimd.observe(1.0, True, in_flight=10)    # 10.1 -> всё ещё 10: уведомления нет
        assert seen == []
        aimd.observe(1.0, False, now=0.0)
        assert seen == [7]

    def test_snapshot_counters(self):
        aimd = _aimd(initial=10)
        aimd.observe(1.0, True, in_flight=10)
        aimd.observe(1.0, True, in_flight=10)
        aimd.observe(1.0, False, now=3.0)
        s = aimd.snapshot()
        assert (s.samples, s.increases, s.decreases, s.last_decrease_at) == (3, 2, 1, 3.0)


@pytest.mark.unit
class TestAimdWithAdmissionController:
    """Адаптивный лимит питается событиями completed контроллера из урока 5.1 и управляет его лимитом."""

    def test_limit_grows_under_sustained_load(self):
        async def scenario():
            aimd = AimdLimiter(AimdConfig(initial=4, minimum=1, maximum=20))
            controller = AdmissionController(aimd.target, max_waiting=200, clock=now)
            aimd.attach(controller)

            async def call():
                async with controller.slot():
                    await asyncio.sleep(1.0)

            await asyncio.gather(*(call() for _ in range(80)))
            return aimd, controller

        aimd, controller = run_virtual(scenario())
        assert aimd.limit > 4
        assert controller.limit == aimd.limit    # контроллер видит новый лимит через ConcurrencyLimit
        assert aimd.snapshot().samples == 80

    def test_failures_shrink_the_limit(self):
        async def scenario():
            aimd = AimdLimiter(AimdConfig(initial=20, minimum=1, maximum=40, cooldown_s=1.0))
            controller = AdmissionController(aimd.target, max_waiting=10, clock=now)
            aimd.attach(controller)
            for _ in range(3):
                with pytest.raises(RuntimeError):
                    async with controller.slot():
                        await asyncio.sleep(1.0)
                        raise RuntimeError("провайдер вернул 503")
            return aimd

        aimd = run_virtual(scenario())
        assert aimd.snapshot().decreases == 3
        assert aimd.limit == 6    # 20 -> 14 -> 9.8 -> 6.86

    def test_rejections_are_not_samples(self):
        async def scenario():
            aimd = AimdLimiter(AimdConfig(initial=2, minimum=1, maximum=10))
            controller = AdmissionController(aimd.target, max_waiting=0, clock=now)
            aimd.attach(controller)

            async def call():
                async with controller.slot():
                    await asyncio.sleep(1.0)

            results = await asyncio.gather(*(call() for _ in range(6)), return_exceptions=True)
            return aimd, results

        aimd, results = run_virtual(scenario())
        assert sum(isinstance(r, Exception) for r in results) == 4
        assert aimd.snapshot().samples == 2    # только завершённые вызовы


@pytest.mark.unit
class TestGradientStep:
    def test_healthy_latency_grows_by_headroom(self):
        assert gradient_step(100, 2.0, 2.0, headroom=4.0, smoothing=1.0) == pytest.approx(104.0)

    def test_tolerance_absorbs_small_increase(self):
        # 1.5 * 2 / 2.5 = 1.2 -> зажато до 1.0
        assert gradient_step(100, 2.5, 2.0, headroom=0.0, smoothing=1.0) == pytest.approx(100.0)

    def test_slowdown_cuts_by_gradient(self):
        # 1.5 * 2 / 4 = 0.75
        assert gradient_step(100, 4.0, 2.0, headroom=0.0, smoothing=1.0) == pytest.approx(75.0)

    def test_gradient_is_floored_at_half(self):
        assert gradient_step(100, 60.0, 2.0, headroom=0.0, smoothing=1.0) == pytest.approx(50.0)

    def test_smoothing_blends_old_and_new(self):
        assert gradient_step(100, 6.0, 2.0, headroom=0.0, smoothing=0.5) == pytest.approx(75.0)

    def test_default_headroom_is_sqrt_of_limit(self):
        expected = 0.8 * 40 + 0.2 * (40 * 0.5 + math.sqrt(40))
        assert gradient_step(40, 6.0, 2.0) == pytest.approx(expected)

    def test_clamped_to_bounds(self):
        assert gradient_step(100, 2.0, 2.0, headroom=50.0, smoothing=1.0, maximum=120.0) == 120.0
        assert gradient_step(2, 100.0, 1.0, headroom=0.0, smoothing=1.0, minimum=5.0) == 5.0

    @pytest.mark.parametrize(
        "kwargs",
        [
            dict(limit=0, short_latency_s=1.0, baseline_latency_s=1.0),
            dict(limit=10, short_latency_s=0.0, baseline_latency_s=1.0),
            dict(limit=10, short_latency_s=1.0, baseline_latency_s=-1.0),
            dict(limit=10, short_latency_s=1.0, baseline_latency_s=1.0, tolerance=0.5),
            dict(limit=10, short_latency_s=1.0, baseline_latency_s=1.0, smoothing=0.0),
            dict(limit=10, short_latency_s=1.0, baseline_latency_s=1.0, headroom=-1.0),
            dict(limit=10, short_latency_s=1.0, baseline_latency_s=1.0, minimum=5.0, maximum=2.0),
            dict(limit=float("nan"), short_latency_s=1.0, baseline_latency_s=1.0),
        ],
    )
    def test_validation(self, kwargs):
        with pytest.raises(ValueError):
            gradient_step(**kwargs)


# ---------------------------------------------------------------- Задание 2: load shedder и симуляция


def _decide(cls, cost=1.0, in_flight=0.0, limit=10, starved=False, config=None):
    return decide_shed(
        cls, cost, in_flight_cost=in_flight, limit=limit, config=config or ShedConfig(), starved=starved
    )


@pytest.mark.unit
class TestDecideShed:
    def test_empty_system_admits_everyone(self):
        for cls in CLASSES:
            d = _decide(cls)
            assert d.admitted and d.reason == REASON_OK

    def test_vip_may_use_the_whole_limit(self):
        assert _decide(CLASS_VIP, in_flight=9).admitted
        d = _decide(CLASS_VIP, in_flight=10)
        assert not d.admitted and d.reason == REASON_OVER_LIMIT

    def test_interactive_stops_at_its_threshold(self):
        assert _decide(CLASS_INTERACTIVE, in_flight=7).admitted            # 8 <= 8.5
        d = _decide(CLASS_INTERACTIVE, in_flight=8)                        # 9 > 8.5, но в лимит влезает
        assert not d.admitted and d.reason == REASON_RESERVED

    def test_background_stops_earlier(self):
        assert _decide(CLASS_BACKGROUND, in_flight=5).admitted             # 6 <= 6
        d = _decide(CLASS_BACKGROUND, in_flight=6)
        assert not d.admitted and d.reason == REASON_RESERVED

    def test_equality_is_admitted(self):
        d = _decide(CLASS_BACKGROUND, cost=2.0, in_flight=4.0)             # ровно 6.0
        assert d.admitted

    def test_high_class_still_fits_where_low_class_is_shed(self):
        # одно и то же состояние: фоновому нельзя, интерактивному и VIP можно
        assert not _decide(CLASS_BACKGROUND, in_flight=7).admitted
        assert _decide(CLASS_INTERACTIVE, in_flight=7).admitted
        assert _decide(CLASS_VIP, in_flight=7).admitted

    def test_shedding_is_by_cost_not_only_by_count(self):
        # занято 3.5: дешёвый фоновый запрос проходит, дорогой (стоимость 3) — нет
        assert _decide(CLASS_BACKGROUND, cost=1.0, in_flight=3.5).admitted
        d = _decide(CLASS_BACKGROUND, cost=3.0, in_flight=3.5)
        assert not d.admitted and d.reason == REASON_RESERVED

    def test_too_costly_even_for_an_empty_system(self):
        d = _decide(CLASS_BACKGROUND, cost=7.0, in_flight=0.0)             # ёмкость класса 6
        assert not d.admitted and d.reason == REASON_TOO_COSTLY
        assert _decide(CLASS_VIP, cost=7.0).admitted                       # у VIP ёмкость 10

    def test_over_limit_has_priority_over_reserved(self):
        d = _decide(CLASS_BACKGROUND, cost=1.0, in_flight=10.0)
        assert d.reason == REASON_OVER_LIMIT

    def test_starved_class_may_use_reserved_capacity(self):
        d = _decide(CLASS_BACKGROUND, in_flight=8, starved=True)
        assert d.admitted and d.reason == REASON_STARVATION_GUARD
        assert d.capacity == 10

    def test_starved_class_does_not_overbook_the_limit(self):
        d = _decide(CLASS_BACKGROUND, in_flight=10, starved=True)
        assert not d.admitted and d.reason == REASON_OVER_LIMIT

    def test_starved_but_fits_normally_is_plain_ok(self):
        d = _decide(CLASS_BACKGROUND, in_flight=2, starved=True)
        assert d.admitted and d.reason == REASON_OK

    def test_decision_carries_context(self):
        d = _decide(CLASS_INTERACTIVE, cost=2.0, in_flight=3.0)
        assert (d.cls, d.cost, d.in_flight_cost, d.capacity) == (CLASS_INTERACTIVE, 2.0, 3.0, 8.5)

    def test_custom_thresholds(self):
        config = ShedConfig(thresholds={CLASS_VIP: 1.0, CLASS_INTERACTIVE: 0.5, CLASS_BACKGROUND: 0.2})
        assert not _decide(CLASS_INTERACTIVE, in_flight=5, config=config).admitted
        assert _decide(CLASS_BACKGROUND, in_flight=1, config=config).admitted
        assert not _decide(CLASS_BACKGROUND, in_flight=2, config=config).admitted

    @pytest.mark.parametrize(
        "kwargs",
        [
            dict(cls="gold"),
            dict(cls=CLASS_VIP, cost=0.0),
            dict(cls=CLASS_VIP, cost=-1.0),
            dict(cls=CLASS_VIP, in_flight=-1.0),
            dict(cls=CLASS_VIP, limit=0),
            dict(cls=CLASS_VIP, cost=float("nan")),
        ],
    )
    def test_validation(self, kwargs):
        with pytest.raises(ValueError):
            _decide(**kwargs)


@pytest.mark.unit
class TestShedConfig:
    def test_default_is_monotone(self):
        values = [ShedConfig().thresholds[c] for c in CLASSES]
        assert values == sorted(values, reverse=True)

    def test_rejects_inverted_priorities(self):
        with pytest.raises(ValueError):
            ShedConfig(thresholds={CLASS_VIP: 0.5, CLASS_INTERACTIVE: 0.85, CLASS_BACKGROUND: 0.6})

    def test_rejects_missing_class(self):
        with pytest.raises(ValueError):
            ShedConfig(thresholds={CLASS_VIP: 1.0, CLASS_INTERACTIVE: 0.8})


@pytest.mark.unit
class TestLoadShedder:
    def _shedder(self, limit=10, **kw):
        clock = ManualClock()
        return LoadShedder(limit, ShedConfig(**kw) if kw else None, clock=clock), clock

    def test_background_is_cut_first_then_interactive_then_vip(self):
        shedder, _ = self._shedder()
        assert [shedder.admit(CLASS_BACKGROUND).admitted for _ in range(8)] == [True] * 6 + [False] * 2
        assert [shedder.admit(CLASS_INTERACTIVE).admitted for _ in range(4)] == [True, True, False, False]
        assert [shedder.admit(CLASS_VIP).admitted for _ in range(4)] == [True, True, False, False]
        assert shedder.in_flight_cost == 10

    def test_release_frees_capacity(self):
        shedder, _ = self._shedder()
        for _ in range(6):
            shedder.admit(CLASS_BACKGROUND)
        assert not shedder.admit(CLASS_BACKGROUND).admitted
        shedder.release(CLASS_BACKGROUND)
        assert shedder.admit(CLASS_BACKGROUND).admitted

    def test_weighted_costs(self):
        shedder, _ = self._shedder()
        assert shedder.admit(CLASS_BACKGROUND, 3.0).admitted
        assert shedder.admit(CLASS_BACKGROUND, 3.0).admitted
        assert shedder.in_flight_cost == 6.0
        assert not shedder.admit(CLASS_BACKGROUND, 0.5).admitted
        shedder.release(CLASS_BACKGROUND, 3.0)
        assert shedder.in_flight_cost == 3.0

    def test_follows_external_limit(self):
        limit = ConcurrencyLimit(10)
        shedder = LoadShedder(limit, clock=ManualClock())
        for _ in range(6):
            shedder.admit(CLASS_BACKGROUND)
        limit.limit = 5                                  # лимит упал: занято 6 > 0.6 * 5
        assert not shedder.admit(CLASS_BACKGROUND).admitted
        assert not shedder.admit(CLASS_VIP).admitted     # занято 6 > 5
        limit.limit = 20
        assert shedder.admit(CLASS_BACKGROUND).admitted  # 7 <= 12

    def test_starvation_guard_lets_one_through_after_the_deadline(self):
        shedder, clock = self._shedder()
        for _ in range(8):
            assert shedder.admit(CLASS_VIP).admitted      # VIP занял 8 из 10
        assert shedder.admit(CLASS_BACKGROUND).reason == REASON_RESERVED
        clock.advance(9.9)
        assert not shedder.admit(CLASS_BACKGROUND).admitted
        clock.advance(0.1)                                # ровно starvation_after_s
        d = shedder.admit(CLASS_BACKGROUND)
        assert d.admitted and d.reason == REASON_STARVATION_GUARD
        assert shedder.admit(CLASS_BACKGROUND).reason == REASON_RESERVED   # таймер сброшен
        clock.advance(10.0)
        assert shedder.admit(CLASS_BACKGROUND).reason == REASON_STARVATION_GUARD

    def test_starvation_guard_never_exceeds_the_limit(self):
        shedder, clock = self._shedder()
        for _ in range(10):
            shedder.admit(CLASS_VIP)
        clock.advance(60.0)
        d = shedder.admit(CLASS_BACKGROUND)
        assert not d.admitted and d.reason == REASON_OVER_LIMIT
        assert shedder.in_flight_cost == 10

    def test_starvation_guard_can_be_disabled(self):
        shedder, clock = self._shedder(starvation_after_s=None)
        for _ in range(8):
            shedder.admit(CLASS_VIP)
        clock.advance(10_000)
        assert not shedder.admit(CLASS_BACKGROUND).admitted

    def test_vip_is_never_considered_starved(self):
        shedder, clock = self._shedder()
        clock.advance(100.0)
        assert shedder.is_starved(CLASS_BACKGROUND)
        assert shedder.is_starved(CLASS_INTERACTIVE)
        assert not shedder.is_starved(CLASS_VIP)

    def test_stats_count_admissions_and_reasons(self):
        shedder, _ = self._shedder()
        for _ in range(8):
            shedder.admit(CLASS_BACKGROUND)
        shedder.admit(CLASS_BACKGROUND, 7.0)
        for _ in range(11):
            shedder.admit(CLASS_VIP)
        stats = shedder.stats()
        assert stats.admitted[CLASS_BACKGROUND] == 6 and stats.admitted[CLASS_VIP] == 4
        assert stats.shed[CLASS_BACKGROUND][REASON_RESERVED] == 2
        assert stats.shed[CLASS_BACKGROUND][REASON_TOO_COSTLY] == 1
        assert stats.shed[CLASS_VIP][REASON_OVER_LIMIT] == 7
        assert stats.shed_total(CLASS_BACKGROUND) == 3
        assert stats.shed_share(CLASS_BACKGROUND) == pytest.approx(3 / 9)
        assert stats.shed_share(CLASS_INTERACTIVE) == 0.0
        assert stats.in_flight_cost == 10 and stats.limit == 10

    def test_unknown_class(self):
        shedder, _ = self._shedder()
        with pytest.raises(ValueError):
            shedder.admit("gold")
        with pytest.raises(ValueError):
            shedder.release("gold")

    def test_release_without_admit_is_an_error(self):
        shedder, _ = self._shedder()
        with pytest.raises(ValueError):
            shedder.release(CLASS_VIP)
        shedder.admit(CLASS_VIP)
        with pytest.raises(ValueError):
            shedder.release(CLASS_VIP, 2.0)
        shedder.release(CLASS_VIP)
        assert shedder.in_flight_cost == 0.0


def _record(cls, admitted, ok=None, latency=None, reason="", phase=0):
    return RequestRecord(0, cls, 1.0, 0.0, phase, admitted=admitted, reason=reason, latency_s=latency, ok=ok)


@pytest.mark.unit
class TestSummarizeClass:
    def test_counts_throughput_and_percentiles(self):
        records = [_record(CLASS_VIP, True, True, float(s)) for s in range(1, 11)]        # задержки 1..10
        records += [_record(CLASS_VIP, True, False, 15.0)]                                 # таймаут
        records += [_record(CLASS_VIP, False, reason=REASON_OVER_LIMIT)] * 2
        records += [_record(CLASS_BACKGROUND, True, True, 99.0)]                           # чужой класс
        report = summarize_class(records, CLASS_VIP, 5.0)
        assert (report.offered, report.admitted, report.shed, report.ok, report.failed) == (13, 11, 2, 10, 1)
        assert report.shed_share == pytest.approx(2 / 13)
        assert report.throughput_rps == pytest.approx(2.0)
        assert report.latency_p50_s == 5.0       # ближайший ранг: ceil(0.5 * 10) = 5-й
        assert report.latency_p95_s == 10.0
        assert report.shed_by_reason == {REASON_OVER_LIMIT: 2}

    def test_timeouts_are_not_in_latency(self):
        records = [_record(CLASS_VIP, True, False, 15.0), _record(CLASS_VIP, True, True, 1.0)]
        report = summarize_class(records, CLASS_VIP, 1.0)
        assert report.latency_p95_s == 1.0

    def test_empty_class(self):
        report = summarize_class([], CLASS_INTERACTIVE, 10.0)
        assert report.offered == 0 and report.shed_share == 0.0 and report.throughput_rps == 0.0
        assert report.latency_p50_s is None and report.latency_p95_s is None and report.shed_by_reason == {}

    def test_validation(self):
        with pytest.raises(ValueError):
            summarize_class([], CLASS_VIP, 0.0)
        with pytest.raises(ValueError):
            summarize_class([], "gold", 1.0)

    def test_percentile_helper(self):
        assert percentile([], 50) is None
        assert percentile([3.0, 1.0, 2.0], 50) == 2.0
        assert percentile([1.0, 2.0, 3.0, 4.0], 95) == 4.0


@pytest.fixture(scope="module")
def runs():
    scenario = provider_speedup_slowdown()
    static = run_simulation(scenario, static_policy(40))
    adaptive = run_simulation(scenario, adaptive_policy(SIM_AIMD_CONFIG, SIM_SHED_CONFIG))
    return scenario, static, adaptive, build_report(static), build_report(adaptive)


@pytest.mark.unit
class TestSimulationInfrastructure:
    def test_arrivals_are_sorted_and_counted(self):
        scenario = provider_speedup_slowdown()
        requests = arrivals(scenario)
        assert [r.arrival_s for r in requests] == sorted(r.arrival_s for r in requests)
        counts = {c: sum(1 for r in requests if r.cls == c) for c in CLASSES}
        assert counts == {CLASS_VIP: 480, CLASS_INTERACTIVE: 800, CLASS_BACKGROUND: 4480}
        heavy = [r for r in requests if r.cls == CLASS_BACKGROUND and r.cost == 3.0]
        assert len(heavy) == 4480 // 4

    def test_simulation_is_deterministic(self, runs):
        scenario, _static, adaptive, _r1, report = runs
        again = build_report(run_simulation(scenario, adaptive_policy(SIM_AIMD_CONFIG, SIM_SHED_CONFIG)))
        assert again == report


@pytest.mark.unit
class TestReport:
    def test_overall_equals_sum_of_phases(self, runs):
        _scenario, _static, _adaptive, report, _ = runs
        for cls in CLASSES:
            assert report.overall[cls].offered == sum(p.classes[cls].offered for p in report.phases)
            assert report.overall[cls].ok == sum(p.classes[cls].ok for p in report.phases)

    def test_throughput_uses_window_length(self, runs):
        scenario, static, _adaptive, report, _ = runs
        morning = report.phases[0]
        assert (morning.start_s, morning.end_s) == (0.0, 100.0)
        assert morning.classes[CLASS_VIP].throughput_rps == pytest.approx(morning.classes[CLASS_VIP].ok / 100.0)
        assert report.overall[CLASS_VIP].throughput_rps == pytest.approx(
            report.overall[CLASS_VIP].ok / scenario.horizon_s
        )

    def test_every_admitted_request_is_accounted_for(self, runs):
        _scenario, _static, _adaptive, report, adaptive_report = runs
        for r in (report, adaptive_report):
            for cls in CLASSES:
                c = r.overall[cls]
                assert c.admitted == c.ok + c.failed and c.offered == c.admitted + c.shed

    def test_report_text_lists_every_class_and_phase(self, runs):
        text = runs[3].format()
        for cls in CLASSES:
            assert cls in text
        assert "утро" in text and "вечер" in text


@pytest.mark.unit
class TestScenarioStory:
    """Сценарий «ускорение и замедление провайдера»: статический лимит 40 против AIMD + load shedder."""

    def test_static_limit_rejects_about_a_fifth_in_the_fast_morning(self, runs):
        _scenario, _static, _adaptive, report, _ = runs
        morning = report.phases[0].classes
        offered = sum(c.offered for c in morning.values())
        shed = sum(c.shed for c in morning.values())
        assert 0.17 <= shed / offered <= 0.22      # 1 - 40 / 50 из закона Литтла

    def test_static_limit_does_not_distinguish_vip(self, runs):
        _scenario, _static, _adaptive, report, _ = runs
        assert report.overall[CLASS_VIP].shed_share >= 0.3
        evening = report.phases[2].classes
        assert evening[CLASS_VIP].shed_share >= 0.5

    def test_adaptive_protects_vip_and_interactive(self, runs):
        _scenario, _static, _adaptive, static_report, report = runs
        assert report.overall[CLASS_VIP].shed_share <= 0.02
        assert report.overall[CLASS_INTERACTIVE].shed_share <= 0.08
        assert report.phases[2].classes[CLASS_VIP].shed_share <= 0.05
        assert report.phases[2].classes[CLASS_INTERACTIVE].shed_share <= 0.15
        top = lambda r: r.overall[CLASS_VIP].throughput_rps + r.overall[CLASS_INTERACTIVE].throughput_rps  # noqa: E731
        assert top(report) >= 3.5 and top(static_report) <= 2.5

    def test_background_is_the_one_who_pays(self, runs):
        _scenario, _static, _adaptive, _static_report, report = runs
        evening = report.phases[2].classes
        assert evening[CLASS_BACKGROUND].shed_share >= 0.9
        assert report.overall[CLASS_BACKGROUND].shed_share > report.overall[CLASS_INTERACTIVE].shed_share
        reasons = report.overall[CLASS_BACKGROUND].shed_by_reason
        assert reasons.get(REASON_RESERVED, 0) > reasons.get(REASON_OVER_LIMIT, 0)

    def test_adaptive_limit_follows_the_provider(self, runs):
        _scenario, static, adaptive, *_ = runs
        assert {limit for _t, limit in static.limit_trace} == {40}
        morning_peak = max(limit for t, limit in adaptive.limit_trace if t < 200)
        evening_low = min(limit for t, limit in adaptive.limit_trace if t >= 200)
        assert morning_peak >= 60          # лимит вырос, пока провайдер быстрый
        assert evening_low <= 40           # и упал после замедления
        assert evening_low < morning_peak - 20
        assert max(limit for _t, limit in adaptive.limit_trace) <= SIM_AIMD_CONFIG.maximum

    def test_reserve_has_a_price_in_the_fast_phase(self, runs):
        _scenario, _static, _adaptive, static_report, report = runs
        fast_static = static_report.phases[0].classes
        fast = report.phases[0].classes
        # VIP и интерактивные обслужены полностью, а фоновая работа платит за резерв, но не обнуляется
        assert fast[CLASS_VIP].shed_share == 0.0 and fast[CLASS_INTERACTIVE].shed_share == 0.0
        assert 0.7 * fast_static[CLASS_BACKGROUND].throughput_rps <= fast[CLASS_BACKGROUND].throughput_rps
        assert fast[CLASS_BACKGROUND].throughput_rps < fast_static[CLASS_BACKGROUND].throughput_rps

    def test_latency_of_protected_classes_stays_bounded(self, runs):
        _scenario, _static, _adaptive, _static_report, report = runs
        for cls in (CLASS_VIP, CLASS_INTERACTIVE):
            assert report.overall[cls].latency_p95_s <= 10.0
            assert report.overall[cls].failed == 0


@pytest.mark.integration
class TestWithRealProvider:
    """Нужен реальный LLM-провайдер или локальный сервер: запускается вручную."""

    def test_limit_against_live_endpoint(self):
        pytest.skip("Требуется запущенный inference-сервер: запускать вручную")
