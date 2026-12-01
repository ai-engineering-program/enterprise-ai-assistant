import math

import pytest

from app.llm.vllm import VllmLoad
from app.scaling.signals import (
    COMPONENT_KV,
    COMPONENT_PREEMPTIONS,
    COMPONENT_QUEUE,
    COMPONENT_TTFT,
    DEFAULT_THRESHOLDS,
    STATE_CONTEXT_SATURATION,
    STATE_NORMAL,
    STATE_REPLICA_DEGRADED,
    STATE_REQUEST_SATURATION,
    STATE_UNKNOWN,
    PoolSignals,
    ReplicaSnapshot,
    SaturationIndex,
    SignalThresholds,
    SignalTracker,
    Smoother,
    aggregate_pool,
    classify_pool,
    is_replica_degraded,
    preemption_rate,
    saturation_index,
    snapshot_from_vllm,
)

TH = DEFAULT_THRESHOLDS


def snap(rid="r0", t=0.0, **kw):
    return ReplicaSnapshot(rid, t, **kw)


def pool(t, n=4, overrides=None, **kw):
    """n реплик r0..r{n-1} с одинаковыми метриками; overrides: {id: {поле: значение}}."""
    out = []
    for i in range(n):
        fields = dict(kw)
        fields.update((overrides or {}).get(f"r{i}", {}))
        out.append(ReplicaSnapshot(f"r{i}", t, **fields))
    return out


def feed(tracker, snaps):
    for s in snaps:
        tracker.observe(s)


# Записанные «снапшоты метрик»: во всех сценариях GPU utilization около 97% — по ней состояние не определить.
NORMAL = dict(running=12, waiting=0, kv_cache_usage=0.45, ttft_p95_s=0.8,
              decode_tokens_per_s=900, gpu_utilization=97)
REQUEST_SAT = dict(running=64, waiting=12, kv_cache_usage=0.70, ttft_p95_s=4.0,
                   decode_tokens_per_s=2400, gpu_utilization=97)
CONTEXT_SAT = dict(running=6, waiting=5, kv_cache_usage=0.96, ttft_p95_s=3.0,
                   decode_tokens_per_s=300, gpu_utilization=97)


# ---------------------------------------------------------------- Smoother


@pytest.mark.unit
class TestSmoother:
    def test_first_value_is_taken_as_is(self):
        s = Smoother(10.0)
        assert s.value is None
        assert s.update(5.0, 3.0) == 3.0
        assert s.value == 3.0

    def test_time_aware_step(self):
        s = Smoother(10.0)
        s.update(0.0, 0.0)
        assert s.update(10.0, 1.0) == pytest.approx(1 - math.exp(-1))
        # шаг в 2 раза короче даёт меньший сдвиг
        s2 = Smoother(10.0)
        s2.update(0.0, 0.0)
        assert s2.update(5.0, 1.0) == pytest.approx(1 - math.exp(-0.5))

    def test_same_or_older_timestamp_does_not_change_value(self):
        s = Smoother(10.0)
        s.update(10.0, 0.0)
        v = s.update(20.0, 1.0)
        assert s.update(20.0, 100.0) == v
        assert s.update(15.0, 100.0) == v
        # запоздавший замер не сдвигает «последнее время»: следующий шаг считается от 20, а не от 15
        assert s.update(30.0, 1.0) == pytest.approx(v + (1 - math.exp(-1)) * (1.0 - v))

    def test_converges_to_constant_input(self):
        s = Smoother(5.0)
        s.update(0.0, 0.0)
        for t in range(1, 200):
            s.update(float(t), 7.0)
        assert s.value == pytest.approx(7.0, abs=1e-6)

    @pytest.mark.parametrize("tau", [0.0, -1.0, math.inf, math.nan])
    def test_invalid_tau(self, tau):
        with pytest.raises(ValueError):
            Smoother(tau)


# ---------------------------------------------------------------- preemption_rate


@pytest.mark.unit
class TestPreemptionRate:
    def test_rate_per_second(self):
        assert preemption_rate(snap(t=10, preemptions_total=10), snap(t=20, preemptions_total=30)) == pytest.approx(2.0)

    def test_no_growth_is_zero_not_none(self):
        assert preemption_rate(snap(t=0, preemptions_total=5), snap(t=5, preemptions_total=5)) == 0.0

    def test_unknown_counter(self):
        assert preemption_rate(snap(t=0), snap(t=5, preemptions_total=5)) is None
        assert preemption_rate(snap(t=0, preemptions_total=1), snap(t=5)) is None

    def test_counter_reset_after_restart(self):
        assert preemption_rate(snap(t=0, preemptions_total=500), snap(t=5, preemptions_total=3)) is None

    def test_non_positive_dt(self):
        assert preemption_rate(snap(t=5, preemptions_total=1), snap(t=5, preemptions_total=9)) is None
        assert preemption_rate(snap(t=6, preemptions_total=1), snap(t=5, preemptions_total=9)) is None


# ---------------------------------------------------------------- aggregate_pool


@pytest.mark.unit
class TestAggregatePool:
    def test_sums_means_and_worst_ttft(self):
        snaps = [
            snap("a", 100, running=10, waiting=2, kv_cache_usage=0.4, ttft_p95_s=1.0,
                 prefill_tokens_per_s=1000, decode_tokens_per_s=500),
            snap("b", 100, running=30, waiting=6, kv_cache_usage=0.8, ttft_p95_s=3.0,
                 prefill_tokens_per_s=3000, decode_tokens_per_s=700),
        ]
        p = aggregate_pool(snaps, now_s=100)
        assert p.replicas == 2 and p.stale == ()
        assert (p.running, p.waiting) == (40, 8)
        assert (p.running_per_replica, p.waiting_per_replica) == (20, 4)
        assert p.kv_mean == pytest.approx(0.6) and p.kv_max == 0.8
        assert p.ttft_p95_s == 3.0
        assert p.prefill_tokens_per_s == 4000 and p.decode_tokens_per_s == 1200

    def test_missing_signal_is_not_zero(self):
        snaps = [snap("a", 0, kv_cache_usage=0.8, ttft_p95_s=2.0), snap("b", 0)]
        p = aggregate_pool(snaps, now_s=0)
        assert p.replicas == 2
        assert p.kv_mean == pytest.approx(0.8)  # среднее только по тем, у кого сигнал есть
        assert p.ttft_p95_s == 2.0
        assert p.decode_tokens_per_s is None and p.prefill_tokens_per_s is None

    def test_no_data_at_all_gives_none(self):
        p = aggregate_pool([snap("a", 0), snap("b", 0)], now_s=0)
        assert p.replicas == 2
        assert p.kv_mean is None and p.kv_max is None and p.ttft_p95_s is None
        assert p.running == 0 and p.waiting == 0

    def test_stale_replicas_are_excluded_and_listed(self):
        snaps = [snap("fresh", 100, waiting=4), snap("zz", 10, waiting=100), snap("old", 20, waiting=100)]
        p = aggregate_pool(snaps, now_s=100, stale_after_s=30)
        assert p.replicas == 1 and p.waiting == 4
        assert p.stale == ("old", "zz")

    def test_stale_boundary_is_inclusive(self):
        p = aggregate_pool([snap("a", 70, waiting=1)], now_s=100, stale_after_s=30)
        assert p.replicas == 1 and p.stale == ()
        p = aggregate_pool([snap("a", 69.9, waiting=1)], now_s=100, stale_after_s=30)
        assert p.replicas == 0 and p.stale == ("a",)

    def test_all_stale_gives_empty_pool(self):
        p = aggregate_pool([snap("a", 0, waiting=9)], now_s=500)
        assert p.replicas == 0 and p.waiting == 0 and p.waiting_per_replica == 0
        assert p.stale == ("a",) and p.t_s == 500

    def test_preemption_rates_sum_over_fresh_only(self):
        snaps = [snap("a", 100), snap("b", 100), snap("c", 0)]
        p = aggregate_pool(snaps, now_s=100, preemption_rates={"a": 0.5, "c": 9.0})
        assert p.preemption_rate_per_s == pytest.approx(0.5)

    def test_duplicate_replica_id(self):
        with pytest.raises(ValueError):
            aggregate_pool([snap("a", 0), snap("a", 1)], now_s=1)


# ---------------------------------------------------------------- saturation_index


def signals(**kw):
    base = dict(t_s=0.0, replicas=4)
    base.update(kw)
    return PoolSignals(**base)


@pytest.mark.unit
class TestSaturationIndex:
    def test_components(self):
        s = signals(waiting_per_replica=6, kv_mean=0.51, ttft_p95_s=1.0, preemption_rate_per_s=0.4)
        idx = saturation_index(s, TH)
        assert idx.components[COMPONENT_QUEUE] == pytest.approx(1.5)
        assert idx.components[COMPONENT_KV] == pytest.approx(0.6)
        assert idx.components[COMPONENT_TTFT] == pytest.approx(0.5)
        assert idx.components[COMPONENT_PREEMPTIONS] == pytest.approx(0.5)  # 0.4 / 4 реплики / 0.2
        assert idx.value == pytest.approx(1.5) and idx.dominant == COMPONENT_QUEUE

    def test_dominant_is_the_maximum(self):
        idx = saturation_index(signals(waiting_per_replica=1, kv_mean=0.95, ttft_p95_s=1.0), TH)
        assert idx.dominant == COMPONENT_KV
        assert idx.value == pytest.approx(0.95 / 0.85)

    def test_tie_goes_to_first_in_documented_order(self):
        s = signals(waiting_per_replica=4, kv_mean=0.85, ttft_p95_s=2.0)
        idx = saturation_index(s, TH)
        assert idx.value == pytest.approx(1.0) and idx.dominant == COMPONENT_QUEUE

    def test_unknown_signals_are_omitted_not_zeroed(self):
        idx = saturation_index(signals(waiting_per_replica=2), TH)
        assert COMPONENT_KV not in idx.components and COMPONENT_TTFT not in idx.components
        assert idx.value == pytest.approx(0.5)

    def test_custom_thresholds(self):
        th = SignalThresholds(target_waiting_per_replica=10, kv_high=0.5)
        idx = saturation_index(signals(waiting_per_replica=5, kv_mean=0.5), th)
        assert idx.components[COMPONENT_QUEUE] == pytest.approx(0.5)
        assert idx.components[COMPONENT_KV] == pytest.approx(1.0)

    def test_empty_pool(self):
        idx = saturation_index(PoolSignals(0.0, 0), TH)
        assert idx.value == 0.0 and idx.dominant == "" and dict(idx.components) == {}

    def test_gpu_utilization_does_not_matter(self):
        calm = aggregate_pool(pool(0, **{**NORMAL, "gpu_utilization": 5}), now_s=0)
        busy = aggregate_pool(pool(0, **{**NORMAL, "gpu_utilization": 100}), now_s=0)
        assert saturation_index(calm, TH).value == saturation_index(busy, TH).value


# ---------------------------------------------------------------- is_replica_degraded


@pytest.mark.unit
class TestReplicaDegraded:
    def test_healthy_busy_replica(self):
        assert not is_replica_degraded(snap(**REQUEST_SAT), TH)

    def test_slow_but_idle_is_degraded(self):
        assert is_replica_degraded(snap(running=2, waiting=0, kv_cache_usage=0.2, ttft_p95_s=5.0), TH)

    def test_slow_because_loaded_is_not_degraded(self):
        assert not is_replica_degraded(snap(running=60, waiting=12, kv_cache_usage=0.2, ttft_p95_s=5.0), TH)
        assert not is_replica_degraded(snap(running=6, waiting=0, kv_cache_usage=0.9, ttft_p95_s=5.0), TH)

    def test_boundary_of_light_load_is_inclusive(self):
        # waiting 2 из 4 = ровно 0.5; kv 0.425 / 0.85 = ровно 0.5
        assert is_replica_degraded(snap(waiting=2, kv_cache_usage=0.425, ttft_p95_s=2.0), TH)
        assert not is_replica_degraded(snap(waiting=2.1, kv_cache_usage=0.425, ttft_p95_s=2.0), TH)

    def test_ttft_just_below_slo_is_fine(self):
        assert not is_replica_degraded(snap(waiting=0, kv_cache_usage=0.1, ttft_p95_s=1.99), TH)

    def test_unknown_load_counts_as_light(self):
        assert is_replica_degraded(snap(ttft_p95_s=9.0), TH)

    def test_stalled_decode_with_running_requests(self):
        assert is_replica_degraded(snap(running=8, decode_tokens_per_s=0), TH)
        assert not is_replica_degraded(snap(running=0, decode_tokens_per_s=0), TH)   # просто простаивает
        assert not is_replica_degraded(snap(running=8), TH)                           # сигнала нет — не знаем

    def test_no_signals_not_degraded(self):
        assert not is_replica_degraded(snap(), TH)


# ---------------------------------------------------------------- classify_pool


def classify(sig, **kw):
    return classify_pool(sig, saturation_index(sig, TH), TH, **kw)


@pytest.mark.unit
class TestClassifyPool:
    def test_empty_pool(self):
        sig = PoolSignals(0.0, 0)
        assert classify(sig) == STATE_UNKNOWN
        assert classify(sig, degraded_replicas=["r1"]) == STATE_REPLICA_DEGRADED

    def test_normal(self):
        sig = signals(running_per_replica=12, waiting_per_replica=0.5, kv_mean=0.45, ttft_p95_s=0.8)
        assert classify(sig) == STATE_NORMAL

    def test_request_saturation_many_light_requests(self):
        sig = signals(running_per_replica=64, waiting_per_replica=12, kv_mean=0.70, ttft_p95_s=4.0)
        assert classify(sig) == STATE_REQUEST_SATURATION

    def test_same_kv_pressure_light_requests_stays_request_saturation(self):
        # KV высокий, но он занят множеством лёгких запросов: 0.9 / 64 < 0.02
        sig = signals(running_per_replica=64, waiting_per_replica=12, kv_mean=0.90, ttft_p95_s=4.0)
        assert classify(sig) == STATE_REQUEST_SATURATION

    def test_context_saturation_few_heavy_requests(self):
        sig = signals(running_per_replica=6, waiting_per_replica=5, kv_mean=0.96, ttft_p95_s=3.0)
        assert classify(sig) == STATE_CONTEXT_SATURATION

    def test_context_saturation_by_preemptions(self):
        sig = signals(running_per_replica=8, waiting_per_replica=1, kv_mean=0.6, preemption_rate_per_s=2.0)
        assert classify(sig) == STATE_CONTEXT_SATURATION

    def test_queue_only_with_heavy_kv_per_request_is_not_context(self):
        # KV не при пределе и вытеснений нет: причина — число запросов, а не память
        sig = signals(running_per_replica=8, waiting_per_replica=10, kv_mean=0.5, ttft_p95_s=3.0)
        assert classify(sig) == STATE_REQUEST_SATURATION

    def test_zero_running_with_full_cache_is_heavy(self):
        sig = signals(running_per_replica=0, waiting_per_replica=3, kv_mean=0.97)
        assert classify(sig) == STATE_CONTEXT_SATURATION

    def test_unknown_kv_never_context(self):
        sig = signals(running_per_replica=1, waiting_per_replica=20, ttft_p95_s=9.0, preemption_rate_per_s=9.0)
        assert classify(sig) == STATE_REQUEST_SATURATION

    def test_degraded_when_not_saturated(self):
        sig = signals(running_per_replica=12, waiting_per_replica=0, kv_mean=0.4, ttft_p95_s=0.8)
        assert classify(sig, degraded_replicas=("r3",)) == STATE_REPLICA_DEGRADED

    def test_saturation_wins_over_degraded(self):
        sig = signals(running_per_replica=64, waiting_per_replica=12, kv_mean=0.7)
        assert classify(sig, degraded_replicas=("r3",)) == STATE_REQUEST_SATURATION

    def test_hysteresis(self):
        # индекс 0.9: ниже порога входа (1.0), но выше порога выхода (0.8)
        sig = signals(running_per_replica=10, waiting_per_replica=3.6, kv_mean=0.3)
        assert classify(sig, previous_state=STATE_NORMAL) == STATE_NORMAL
        assert classify(sig, previous_state=STATE_REQUEST_SATURATION) == STATE_REQUEST_SATURATION
        assert classify(sig, previous_state=STATE_CONTEXT_SATURATION) == STATE_REQUEST_SATURATION
        low = signals(running_per_replica=10, waiting_per_replica=3.0, kv_mean=0.3)  # индекс 0.75
        assert classify(low, previous_state=STATE_REQUEST_SATURATION) == STATE_NORMAL

    def test_hysteresis_applies_to_context_branch(self):
        sig = signals(running_per_replica=6, waiting_per_replica=1, kv_mean=0.75)  # kv-вклад 0.88
        assert classify(sig, previous_state=STATE_NORMAL) == STATE_NORMAL
        assert classify(sig, previous_state=STATE_CONTEXT_SATURATION) == STATE_CONTEXT_SATURATION


# ---------------------------------------------------------------- SignalTracker


@pytest.mark.unit
class TestSignalTracker:
    def test_empty_tracker(self):
        r = SignalTracker().report(0.0)
        assert r.state == STATE_UNKNOWN and r.signals.replicas == 0 and not r.saturated
        assert r.degraded_replicas == ()

    def test_normal_pool_with_97_percent_gpu_utilization(self):
        tr = SignalTracker()
        feed(tr, pool(0, **NORMAL))
        r = tr.report(0.0)
        assert r.state == STATE_NORMAL and not r.saturated
        assert r.index.value < 1.0

    def test_request_saturation(self):
        tr = SignalTracker()
        feed(tr, pool(0, **REQUEST_SAT))
        r = tr.report(0.0)
        assert r.state == STATE_REQUEST_SATURATION and r.saturated
        assert r.index.dominant == COMPONENT_QUEUE
        assert r.index.value == pytest.approx(3.0)
        assert r.raw.running == 256 and r.raw.waiting == 48

    def test_context_saturation_one_tenant_with_huge_prompts(self):
        tr = SignalTracker()
        feed(tr, pool(0, **CONTEXT_SAT))
        r = tr.report(0.0)
        assert r.state == STATE_CONTEXT_SATURATION and r.saturated

    def test_degraded_replica_is_isolated_from_pool_aggregate(self):
        tr = SignalTracker()
        sick = {"r3": dict(running=2, waiting=0, kv_cache_usage=0.2, ttft_p95_s=6.0, decode_tokens_per_s=40)}
        feed(tr, pool(0, overrides=sick, **NORMAL))
        r = tr.report(0.0)
        assert r.state == STATE_REPLICA_DEGRADED
        assert r.degraded_replicas == ("r3",)
        assert r.raw.replicas == 3                      # больная реплика не даёт ёмкости
        assert r.signals.ttft_p95_s == pytest.approx(0.8)  # и не портит TTFT пула
        assert not r.saturated

    def test_all_replicas_degraded(self):
        tr = SignalTracker()
        feed(tr, pool(0, n=2, running=4, waiting=0, kv_cache_usage=0.1, ttft_p95_s=7.0))
        r = tr.report(0.0)
        assert r.state == STATE_REPLICA_DEGRADED and r.degraded_replicas == ("r0", "r1")
        assert r.signals.replicas == 0

    def test_silent_replica_goes_stale(self):
        tr = SignalTracker()
        feed(tr, pool(0, **NORMAL))
        feed(tr, [s for s in pool(40, **NORMAL) if s.replica_id != "r2"])
        r = tr.report(40.0)
        assert r.raw.replicas == 3 and r.raw.stale == ("r2",)
        assert r.state == STATE_NORMAL

    def test_everything_silent_is_unknown(self):
        tr = SignalTracker()
        feed(tr, pool(0, **REQUEST_SAT))
        assert tr.report(100.0).state == STATE_UNKNOWN

    def test_forget_removes_replica(self):
        tr = SignalTracker()
        feed(tr, pool(0, **NORMAL))
        tr.forget("r0")
        tr.forget("missing")
        assert tr.report(0.0).raw.replicas == 3

    def test_old_snapshot_is_ignored(self):
        tr = SignalTracker()
        assert tr.observe(snap("a", 10, waiting=0)) is True
        assert tr.observe(snap("a", 10, waiting=50)) is False
        assert tr.observe(snap("a", 5, waiting=50)) is False
        assert tr.report(10.0).raw.waiting == 0
        assert tr.observe(snap("a", 11, waiting=2)) is True
        assert tr.report(11.0).raw.waiting == 2

    def test_preemption_rate_comes_from_counter_growth(self):
        tr = SignalTracker()
        feed(tr, pool(0, n=2, running=8, waiting=0, kv_cache_usage=0.5, preemptions_total=100))
        feed(tr, pool(10, n=2, running=8, waiting=0, kv_cache_usage=0.5, preemptions_total=130))
        r = tr.report(10.0)
        assert r.raw.preemption_rate_per_s == pytest.approx(6.0)   # по 3 в секунду с каждой из двух реплик
        assert r.index.components[COMPONENT_PREEMPTIONS] == pytest.approx(6.0 / 2 / 0.2)
        assert r.state == STATE_CONTEXT_SATURATION

    def test_counter_reset_does_not_create_negative_rate(self):
        tr = SignalTracker()
        tr.observe(snap("a", 0, preemptions_total=500))
        tr.observe(snap("a", 5, preemptions_total=2))
        assert tr.report(5.0).raw.preemption_rate_per_s == 0.0

    def test_smoothing_delays_reaction_to_a_spike(self):
        tr = SignalTracker()
        feed(tr, pool(0, **NORMAL))
        tr.report(0.0)
        feed(tr, pool(5, **REQUEST_SAT))
        r5 = tr.report(5.0)
        assert r5.raw.waiting_per_replica == 12
        assert 0 < r5.signals.waiting_per_replica < 12
        assert r5.state == STATE_NORMAL                      # одного скачка мало
        for t in (10, 15, 20, 25, 30):
            feed(tr, pool(t, **REQUEST_SAT))
        r = tr.report(30.0)
        assert r.state == STATE_REQUEST_SATURATION
        assert r.signals.waiting_per_replica > r5.signals.waiting_per_replica

    def test_repeated_report_at_same_time_is_idempotent(self):
        tr = SignalTracker()
        feed(tr, pool(0, **NORMAL))
        tr.report(0.0)
        feed(tr, pool(5, **REQUEST_SAT))
        a = tr.report(5.0)
        b = tr.report(5.0)
        assert a.signals == b.signals and a.state == b.state

    def test_tracker_hysteresis_prevents_flapping(self):
        tr = SignalTracker(SignalThresholds(smoothing_tau_s=1e-6))  # почти без сглаживания
        feed(tr, pool(0, running=10, waiting=4.4, kv_cache_usage=0.3))   # индекс 1.1
        assert tr.report(0.0).state == STATE_REQUEST_SATURATION
        feed(tr, pool(5, running=10, waiting=3.6, kv_cache_usage=0.3))   # 0.9: между 0.8 и 1.0
        assert tr.report(5.0).state == STATE_REQUEST_SATURATION
        feed(tr, pool(10, running=10, waiting=2.0, kv_cache_usage=0.3))  # 0.5
        assert tr.report(10.0).state == STATE_NORMAL
        feed(tr, pool(15, running=10, waiting=3.6, kv_cache_usage=0.3))  # снова 0.9, но входить рано
        assert tr.report(15.0).state == STATE_NORMAL

    def test_unknown_signals_do_not_break_report(self):
        tr = SignalTracker()
        feed(tr, [snap("a", 0), snap("b", 0)])
        r = tr.report(0.0)
        assert r.state == STATE_NORMAL
        assert r.signals.kv_mean is None and r.signals.ttft_p95_s is None


# ---------------------------------------------------------------- мост от vLLM


@pytest.mark.unit
class TestSnapshotFromVllm:
    def test_fields_are_carried_over(self):
        load = VllmLoad(running=3, waiting=1, kv_cache_usage=0.4, preemptions_total=7)
        s = snapshot_from_vllm("r1", 12.0, load, ttft_p95_s=1.5, decode_tokens_per_s=300)
        assert (s.replica_id, s.t_s, s.running, s.waiting) == ("r1", 12.0, 3, 1)
        assert s.kv_cache_usage == 0.4 and s.preemptions_total == 7
        assert s.ttft_p95_s == 1.5 and s.decode_tokens_per_s == 300

    def test_failed_scrape_gives_unknown_not_zero(self):
        s = snapshot_from_vllm("r1", 0.0, VllmLoad(error="timeout"))
        assert s.running is None and s.kv_cache_usage is None


@pytest.mark.unit
def test_invalid_snapshot_and_thresholds():
    with pytest.raises(ValueError):
        ReplicaSnapshot("", 0.0)
    with pytest.raises(ValueError):
        ReplicaSnapshot("a", 0.0, kv_cache_usage=1.5)
    with pytest.raises(ValueError):
        SignalThresholds(exit_index=1.5)
    assert isinstance(saturation_index(PoolSignals(0.0, 0)), SaturationIndex)
