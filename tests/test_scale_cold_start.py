import dataclasses
import math

import pytest

from app.scaling.cold_start import (
    COMPLEXITY,
    KIND_IN_IMAGE,
    KIND_NODE_CACHE,
    KIND_OBJECT_STORE,
    KIND_SHARED_VOLUME,
    KINDS,
    PHASES,
    PHASE_COMPILE,
    PHASE_GPU_LOAD,
    PHASE_IMAGE_PULL,
    PHASE_PROVISION,
    PHASE_WARMUP,
    PHASE_WEIGHTS_FETCH,
    ColdStartReport,
    DeliveryStrategy,
    NodeProfile,
    ReplicaProfile,
    choose_strategy,
    cold_start,
    compare_strategies,
    default_candidates,
    download_rate_gib_s,
    image_pull_gib,
    load_rate_gib_s,
    phase_times,
    rollout_duration_s,
    story_node,
    story_replica,
    transfer_s,
    weights_fetch_s,
)

IN_IMAGE = DeliveryStrategy("in_image", KIND_IN_IMAGE)
VOLUME = DeliveryStrategy("shared_volume", KIND_SHARED_VOLUME)
OBJECT = DeliveryStrategy("object_store", KIND_OBJECT_STORE, streams=8)
OBJECT_STREAM = DeliveryStrategy("object_store_streaming", KIND_OBJECT_STORE, streams=8, streaming=True)
CACHE = DeliveryStrategy("node_cache", KIND_NODE_CACHE, streams=8, streaming=True)

NVME = dataclasses.replace(story_node(), disk_gib_s=2.0)


def total(replica, node, strategy):
    return cold_start(replica, node, strategy).total_s


@pytest.mark.unit
class TestValidation:
    @pytest.mark.parametrize(
        "kwargs",
        [
            dict(image_gib=0.0, weights_gib=1.0),
            dict(image_gib=1.0, weights_gib=-1.0),
            dict(image_gib=float("inf"), weights_gib=1.0),
            dict(image_gib=1.0, weights_gib=1.0, runtime_init_s=-1.0),
            dict(image_gib=1.0, weights_gib=1.0, compile_s=float("nan")),
            dict(image_gib=1.0, weights_gib=1.0, warmup_s=-0.1),
        ],
    )
    def test_replica_profile_rejects_bad_values(self, kwargs):
        with pytest.raises(ValueError):
            ReplicaProfile(**kwargs)

    def test_replica_profile_accepts_zero_times(self):
        r = ReplicaProfile(image_gib=1.0, weights_gib=1.0, runtime_init_s=0.0)
        assert r.compile_s == 0.0 and r.warmup_s == 0.0

    @pytest.mark.parametrize(
        "field, value",
        [
            ("registry_gib_s", 0.0),
            ("network_gib_s", -1.0),
            ("disk_gib_s", float("nan")),
            ("gpu_copy_gib_s", 0.0),
            ("stream_gib_s", float("inf")),
            ("volume_gib_s", 0.0),
            ("provision_s", -1.0),
            ("image_cached_gib", -0.5),
            ("concurrent_starts", 0),
        ],
    )
    def test_node_profile_rejects_bad_values(self, field, value):
        with pytest.raises(ValueError):
            dataclasses.replace(story_node(), **{field: value})

    @pytest.mark.parametrize(
        "kwargs",
        [
            dict(name="", kind=KIND_IN_IMAGE),
            dict(name="   ", kind=KIND_IN_IMAGE),
            dict(name="x", kind="usb_stick"),
            dict(name="x", kind=KIND_OBJECT_STORE, streams=0),
        ],
    )
    def test_strategy_rejects_bad_values(self, kwargs):
        with pytest.raises(ValueError):
            DeliveryStrategy(**kwargs)

    def test_complexity_covers_all_kinds(self):
        assert set(COMPLEXITY) == set(KINDS)


@pytest.mark.unit
class TestTransfer:
    def test_basic(self):
        assert transfer_s(30.0, 0.5) == pytest.approx(60.0)

    def test_zero_size_is_free(self):
        assert transfer_s(0.0, 0.1) == 0.0

    @pytest.mark.parametrize("size, rate", [(-1.0, 1.0), (float("inf"), 1.0), (1.0, 0.0), (1.0, -2.0), (1.0, float("nan"))])
    def test_bad_arguments(self, size, rate):
        with pytest.raises(ValueError):
            transfer_s(size, rate)

    def test_streams_scale_until_network_cap(self):
        node = NVME  # stream 0.1, network 1.0, disk 2.0
        assert download_rate_gib_s(node, 1) == pytest.approx(0.1)
        assert download_rate_gib_s(node, 4) == pytest.approx(0.4)
        assert download_rate_gib_s(node, 8) == pytest.approx(0.8)
        assert download_rate_gib_s(node, 32) == pytest.approx(1.0)  # потолок сети

    def test_download_is_capped_by_disk_write(self):
        slow_disk = story_node()  # disk 0.19
        assert download_rate_gib_s(slow_disk, 8) == pytest.approx(0.19)

    def test_zero_streams_rejected(self):
        with pytest.raises(ValueError):
            download_rate_gib_s(story_node(), 0)


@pytest.mark.unit
class TestImageAndLoad:
    def test_in_image_pulls_weights_too(self):
        r, n = story_replica(), story_node()
        assert image_pull_gib(r, n, IN_IMAGE) == pytest.approx(38.0)

    @pytest.mark.parametrize("strategy", [VOLUME, OBJECT, CACHE])
    def test_other_strategies_pull_only_runtime_image(self, strategy):
        assert image_pull_gib(story_replica(), story_node(), strategy) == pytest.approx(8.0)

    def test_cached_layers_are_subtracted_and_floored_at_zero(self):
        r = story_replica()
        n = dataclasses.replace(story_node(), image_cached_gib=7.0)
        assert image_pull_gib(r, n, OBJECT) == pytest.approx(1.0)
        n = dataclasses.replace(story_node(), image_cached_gib=100.0)
        assert image_pull_gib(r, n, OBJECT) == 0.0

    def test_local_disk_sources_read_at_disk_speed(self):
        assert load_rate_gib_s(story_node(), IN_IMAGE) == pytest.approx(0.19)
        assert load_rate_gib_s(story_node(), OBJECT) == pytest.approx(0.19)
        assert load_rate_gib_s(NVME, CACHE) == pytest.approx(2.0)

    def test_load_rate_capped_by_gpu_copy(self):
        fast = dataclasses.replace(NVME, disk_gib_s=50.0)
        assert load_rate_gib_s(fast, OBJECT) == pytest.approx(12.0)

    def test_shared_volume_divided_between_concurrent_starts(self):
        n = story_node()  # network 1.0, volume 2.0
        assert load_rate_gib_s(n, VOLUME) == pytest.approx(1.0)  # сеть уже, чем том
        n10 = dataclasses.replace(n, concurrent_starts=10)
        assert load_rate_gib_s(n10, VOLUME) == pytest.approx(0.2)


@pytest.mark.unit
class TestWeightsFetch:
    def test_in_image_and_volume_have_no_fetch_phase(self):
        r, n = story_replica(), story_node()
        assert weights_fetch_s(r, n, IN_IMAGE) == 0.0
        assert weights_fetch_s(r, n, VOLUME) == 0.0

    def test_object_store_fetch_time(self):
        assert weights_fetch_s(story_replica(), NVME, OBJECT) == pytest.approx(30.0 / 0.8)

    def test_more_streams_is_faster_until_cap(self):
        r = story_replica()
        slow = weights_fetch_s(r, NVME, DeliveryStrategy("s1", KIND_OBJECT_STORE, streams=1))
        fast = weights_fetch_s(r, NVME, DeliveryStrategy("s8", KIND_OBJECT_STORE, streams=8))
        capped = weights_fetch_s(r, NVME, DeliveryStrategy("s32", KIND_OBJECT_STORE, streams=32))
        assert slow == pytest.approx(300.0)
        assert fast < slow
        assert capped == pytest.approx(30.0)

    def test_node_cache_hit_skips_fetch_miss_pays_it(self):
        r = story_replica()
        miss = weights_fetch_s(r, NVME, CACHE)
        hit = weights_fetch_s(r, dataclasses.replace(NVME, weights_cached=True), CACHE)
        assert hit == 0.0
        assert miss == pytest.approx(37.5)

    def test_cache_flag_does_not_help_object_store(self):
        n = dataclasses.replace(NVME, weights_cached=True)
        assert weights_fetch_s(story_replica(), n, OBJECT) == pytest.approx(37.5)


@pytest.mark.unit
class TestPhases:
    def test_keys_and_order(self):
        phases = phase_times(story_replica(), story_node(), IN_IMAGE)
        assert tuple(phases) == PHASES

    def test_story_incident_is_fourteen_minutes(self):
        report = cold_start(story_replica(), story_node(), IN_IMAGE)
        assert report.phases[PHASE_PROVISION] == 0.0
        assert report.phases[PHASE_IMAGE_PULL] == pytest.approx(38.0 / 0.07)      # ~9 минут
        assert report.phases[PHASE_WEIGHTS_FETCH] == 0.0
        assert report.phases[PHASE_GPU_LOAD] == pytest.approx(20.0 + 30.0 / 0.19)  # ~3 минуты
        assert report.phases[PHASE_COMPILE] == pytest.approx(120.0)
        assert report.phases[PHASE_WARMUP] == 0.0
        assert report.total_s / 60.0 == pytest.approx(14.0, abs=0.1)
        assert report.bottleneck == PHASE_IMAGE_PULL

    def test_provision_and_warmup_are_added(self):
        base = total(story_replica(), story_node(), OBJECT)
        n = dataclasses.replace(story_node(), provision_s=240.0)
        r = story_replica(warmup_s=45.0)
        assert total(r, n, OBJECT) == pytest.approx(base + 240.0 + 45.0)
        assert phase_times(r, n, OBJECT)[PHASE_PROVISION] == 240.0
        assert phase_times(r, n, OBJECT)[PHASE_WARMUP] == 45.0

    def test_shared_volume_reads_over_network_during_load(self):
        phases = phase_times(story_replica(), story_node(), VOLUME)
        assert phases[PHASE_IMAGE_PULL] == pytest.approx(8.0 / 0.07)
        assert phases[PHASE_WEIGHTS_FETCH] == 0.0
        assert phases[PHASE_GPU_LOAD] == pytest.approx(20.0 + 30.0 / 1.0)

    def test_streaming_hides_gpu_copy_behind_download(self):
        plain = phase_times(story_replica(), NVME, OBJECT)
        stream = phase_times(story_replica(), NVME, OBJECT_STREAM)
        assert plain[PHASE_GPU_LOAD] == pytest.approx(20.0 + 30.0 / 2.0)
        # перенос в GPU (15 с) короче скачивания (37,5 с): остаётся только запуск процесса
        assert stream[PHASE_GPU_LOAD] == pytest.approx(20.0)
        assert stream[PHASE_WEIGHTS_FETCH] == pytest.approx(37.5)

    def test_streaming_keeps_the_part_that_is_not_hidden(self):
        slow_load = dataclasses.replace(NVME, disk_gib_s=0.5, gpu_copy_gib_s=0.5, network_gib_s=4.0, stream_gib_s=1.0)
        # скачивание ограничено диском 0.5 -> 60 с; загрузка в GPU тоже 60 с -> скрыта полностью
        s = DeliveryStrategy("s", KIND_OBJECT_STORE, streams=4, streaming=True)
        assert phase_times(story_replica(), slow_load, s)[PHASE_GPU_LOAD] == pytest.approx(20.0)
        # загрузка медленнее скачивания: скачивание 30 с (диск 1.0), загрузка 60 с (копирование 0.5)
        n = dataclasses.replace(slow_load, disk_gib_s=1.0)
        # load_rate = min(disk 1.0, gpu_copy 0.5) = 0.5 -> raw 60; fetch = 30 -> видно 30 с
        assert phase_times(story_replica(), n, s)[PHASE_GPU_LOAD] == pytest.approx(20.0 + 30.0)

    def test_streaming_without_fetch_changes_nothing(self):
        s = DeliveryStrategy("v", KIND_SHARED_VOLUME, streaming=True)
        assert phase_times(story_replica(), story_node(), s) == phase_times(story_replica(), story_node(), VOLUME)

    def test_node_cache_hit_story(self):
        n = dataclasses.replace(NVME, weights_cached=True, image_cached_gib=7.0)
        phases = phase_times(story_replica(), n, CACHE)
        assert phases[PHASE_WEIGHTS_FETCH] == 0.0
        assert phases[PHASE_IMAGE_PULL] == pytest.approx(1.0 / 0.07)
        assert phases[PHASE_GPU_LOAD] == pytest.approx(20.0 + 15.0)


@pytest.mark.unit
class TestReport:
    def _report(self, **phases):
        values = {p: 0.0 for p in PHASES}
        values.update(phases)
        return ColdStartReport(IN_IMAGE, values)

    def test_total_is_sum(self):
        r = self._report(image_pull=100.0, gpu_load=50.0, compile=25.0)
        assert r.total_s == pytest.approx(175.0)

    def test_bottleneck(self):
        assert self._report(image_pull=10.0, compile=90.0).bottleneck == PHASE_COMPILE

    def test_bottleneck_tie_goes_to_earlier_phase(self):
        assert self._report(weights_fetch=60.0, compile=60.0).bottleneck == PHASE_WEIGHTS_FETCH

    def test_all_zero_bottleneck_is_first_phase(self):
        assert self._report().bottleneck == PHASE_PROVISION

    def test_share(self):
        r = self._report(image_pull=75.0, compile=25.0)
        assert r.share(PHASE_IMAGE_PULL) == pytest.approx(0.75)
        assert r.share(PHASE_WARMUP) == 0.0
        assert sum(r.share(p) for p in PHASES) == pytest.approx(1.0)

    def test_share_of_empty_report_and_unknown_phase(self):
        assert self._report().share(PHASE_COMPILE) == 0.0
        with pytest.raises(ValueError):
            self._report(compile=1.0).share("download")


@pytest.mark.unit
class TestCompareAndChoose:
    def test_compare_keeps_order_and_names(self):
        result = compare_strategies(story_replica(), story_node(), default_candidates())
        assert list(result) == [s.name for s in default_candidates()]
        assert all(isinstance(v, ColdStartReport) for v in result.values())

    def test_compare_rejects_duplicate_names(self):
        with pytest.raises(ValueError):
            compare_strategies(story_replica(), story_node(), [IN_IMAGE, IN_IMAGE])

    def test_story_ranking_on_slow_disk(self):
        t = {k: v.total_s for k, v in compare_strategies(story_replica(), story_node(), default_candidates()).items()}
        assert t["in_image"] == pytest.approx(840.8, abs=0.1)
        assert t["shared_volume"] == pytest.approx(284.3, abs=0.1)
        assert t["object_store"] == pytest.approx(570.1, abs=0.1)
        assert t["object_store_streaming"] == pytest.approx(412.2, abs=0.1)
        assert t["shared_volume"] < t["node_cache"] < t["object_store"] < t["in_image"]

    def test_fast_disk_changes_the_ranking(self):
        t = {k: v.total_s for k, v in compare_strategies(story_replica(), NVME, default_candidates()).items()}
        assert t["object_store_streaming"] == pytest.approx(291.8, abs=0.1)
        assert t["object_store"] == pytest.approx(306.8, abs=0.1)
        assert t["in_image"] == pytest.approx(697.9, abs=0.1)

    def test_choose_prefers_simplest_strategy_that_fits(self):
        report = choose_strategy(story_replica(), NVME, 300.0, default_candidates())
        # shared_volume (284 с, сложность 1) проще, чем object_store_streaming (292 с, сложность 2)
        assert report is not None and report.strategy.name == "shared_volume"

    def test_choose_switches_when_shared_volume_is_overloaded(self):
        herd = dataclasses.replace(NVME, concurrent_starts=10)
        report = choose_strategy(story_replica(), herd, 300.0, default_candidates())
        assert report is not None and report.strategy.name == "object_store_streaming"

    def test_choose_breaks_ties_by_complexity(self):
        # object_store_streaming и node_cache дают одинаковое время; берётся менее сложный
        herd = dataclasses.replace(NVME, concurrent_starts=10)
        report = choose_strategy(story_replica(), herd, 292.0, default_candidates())
        assert report is not None and report.strategy.kind == KIND_OBJECT_STORE

    def test_choose_prefers_cache_when_only_it_fits(self):
        n = dataclasses.replace(NVME, weights_cached=True, image_cached_gib=7.0, concurrent_starts=10)
        report = choose_strategy(story_replica(), n, 175.0, default_candidates())
        assert report is not None and report.strategy.name == "node_cache"

    def test_choose_returns_none_when_target_unreachable(self):
        assert choose_strategy(story_replica(), story_node(), 100.0, default_candidates()) is None

    def test_choose_target_is_inclusive(self):
        exact = total(story_replica(), story_node(), VOLUME)
        report = choose_strategy(story_replica(), story_node(), exact, [IN_IMAGE, VOLUME])
        assert report is not None and report.strategy.name == "shared_volume"

    @pytest.mark.parametrize("target", [0.0, -5.0, float("inf"), float("nan")])
    def test_choose_rejects_bad_target(self, target):
        with pytest.raises(ValueError):
            choose_strategy(story_replica(), story_node(), target, default_candidates())

    def test_choose_rejects_empty_candidates(self):
        with pytest.raises(ValueError):
            choose_strategy(story_replica(), story_node(), 300.0, [])


@pytest.mark.unit
class TestRollout:
    def test_waves(self):
        assert rollout_duration_s(100.0, 8, 2) == pytest.approx(400.0)
        assert rollout_duration_s(100.0, 9, 2) == pytest.approx(500.0)
        assert rollout_duration_s(100.0, 1, 5) == pytest.approx(100.0)

    def test_story_rollback_with_baked_weights(self):
        t = total(story_replica(), story_node(), IN_IMAGE)
        assert rollout_duration_s(t, 8, 2) / 60.0 == pytest.approx(56.1, abs=0.1)
        t2 = total(story_replica(), story_node(), VOLUME)
        assert rollout_duration_s(t2, 8, 2) / 60.0 == pytest.approx(19.0, abs=0.1)

    @pytest.mark.parametrize("total_s, replicas, parallel", [(-1.0, 1, 1), (float("inf"), 1, 1), (10.0, 0, 1), (10.0, 1, 0)])
    def test_bad_arguments(self, total_s, replicas, parallel):
        with pytest.raises(ValueError):
            rollout_duration_s(total_s, replicas, parallel)

    def test_float_result(self):
        assert math.isclose(rollout_duration_s(0.0, 3, 1), 0.0)
