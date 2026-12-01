import asyncio

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.reliability.vtime import ManualClock, run_virtual
from app.scaling.lifecycle import (
    DEFAULT_DRAIN_DEADLINE_S,
    DEFAULT_LIVENESS_STALL_S,
    PATH_DRAIN,
    PATH_LIVE,
    PATH_READY,
    PATH_STARTUP,
    STATE_DRAINING,
    STATE_READY,
    STATE_STARTING,
    STATE_STOPPED,
    STATE_WARMING,
    STATES,
    InvalidTransition,
    LifecycleConfig,
    ReplicaLifecycle,
    StreamRejected,
    build_probe_router,
    count_by_state,
    probe_window_s,
    required_grace_period_s,
)


def make_ready(clock=None, config=None) -> ReplicaLifecycle:
    clock = clock or ManualClock()
    replica = ReplicaLifecycle(config, clock=clock)
    replica.mark_loaded()
    replica.mark_warm()
    return replica


# ---------------------------------------------------------------- автомат состояний


@pytest.mark.unit
class TestStateMachine:
    def test_initial_state_is_starting(self):
        replica = ReplicaLifecycle(clock=ManualClock())
        assert replica.state == STATE_STARTING
        assert replica.active_streams == 0
        assert not replica.accepting

    def test_happy_path(self):
        clock = ManualClock()
        replica = ReplicaLifecycle(clock=clock)
        clock.advance(180)
        replica.mark_loaded()
        assert replica.state == STATE_WARMING
        clock.advance(120)
        replica.mark_warm()
        assert replica.state == STATE_READY and replica.accepting
        assert [(t.src, t.dst, t.at) for t in replica.history] == [
            (STATE_STARTING, STATE_WARMING, 180.0),
            (STATE_WARMING, STATE_READY, 300.0),
        ]

    @pytest.mark.parametrize(
        "setup, action",
        [
            ([], "warm"),  # starting -> ready напрямую
            (["loaded"], "loaded"),  # warming -> warming
            (["loaded", "warm"], "loaded"),  # ready -> warming
            (["loaded", "warm", "drain"], "loaded"),  # draining -> warming
            (["loaded", "warm", "drain"], "warm"),  # draining -> ready
        ],
    )
    def test_invalid_transitions_raise(self, setup, action):
        replica = ReplicaLifecycle(clock=ManualClock())
        methods = {"loaded": replica.mark_loaded, "warm": replica.mark_warm, "drain": replica.request_drain}
        for step in setup:
            methods[step]()
        with pytest.raises(InvalidTransition):
            methods[action]()

    def test_invalid_transition_keeps_state(self):
        replica = ReplicaLifecycle(clock=ManualClock())
        with pytest.raises(InvalidTransition):
            replica.mark_warm()
        assert replica.state == STATE_STARTING
        assert replica.history == []

    def test_stopped_is_terminal(self):
        replica = make_ready()
        replica.mark_stopped()
        assert replica.state == STATE_STOPPED
        with pytest.raises(InvalidTransition):
            replica.mark_stopped()
        with pytest.raises(InvalidTransition):
            replica.mark_loaded()

    def test_crash_from_any_live_state_goes_to_stopped(self):
        replica = ReplicaLifecycle(clock=ManualClock())
        replica.mark_stopped()  # упали во время загрузки весов
        assert replica.state == STATE_STOPPED

    @pytest.mark.parametrize("prepare", ["starting", "warming", "ready"])
    def test_request_drain_from_live_states(self, prepare):
        replica = ReplicaLifecycle(clock=ManualClock())
        if prepare in ("warming", "ready"):
            replica.mark_loaded()
        if prepare == "ready":
            replica.mark_warm()
        assert replica.request_drain() is True
        assert replica.state == STATE_DRAINING

    def test_request_drain_is_idempotent(self):
        replica = make_ready()
        assert replica.request_drain() is True
        assert replica.request_drain() is False
        assert replica.state == STATE_DRAINING
        replica.mark_stopped()
        assert replica.request_drain() is False
        assert replica.state == STATE_STOPPED

    def test_seconds_in_accumulates_per_state(self):
        clock = ManualClock()
        replica = ReplicaLifecycle(clock=clock)
        clock.advance(180)
        replica.mark_loaded()
        clock.advance(120)
        replica.mark_warm()
        clock.advance(1000)
        assert replica.seconds_in(STATE_STARTING) == pytest.approx(180)
        assert replica.seconds_in(STATE_WARMING) == pytest.approx(120)
        assert replica.seconds_in(STATE_READY) == pytest.approx(1000)  # включая открытый интервал
        assert replica.seconds_in(STATE_DRAINING) == 0
        replica.request_drain()
        clock.advance(40)
        replica.mark_stopped()
        clock.advance(500)
        assert replica.seconds_in(STATE_READY) == pytest.approx(1000)
        assert replica.seconds_in(STATE_DRAINING) == pytest.approx(40)
        assert replica.seconds_in(STATE_STOPPED) == pytest.approx(500)
        with pytest.raises(ValueError):
            replica.seconds_in("sleeping")

    def test_snapshot_reports_paid_not_ready_time(self):
        clock = ManualClock()
        replica = ReplicaLifecycle(clock=clock)
        clock.advance(180)
        replica.mark_loaded()
        clock.advance(120)
        replica.mark_warm()
        clock.advance(60)
        snap = replica.snapshot()
        assert snap.state == STATE_READY and snap.accepting
        assert snap.seconds_in_state == pytest.approx(60)
        assert snap.paid_not_ready_s == pytest.approx(300)

    def test_count_by_state_includes_all_states(self):
        clock = ManualClock()
        fleet = [make_ready(clock), make_ready(clock), ReplicaLifecycle(clock=clock)]
        fleet[1].request_drain()
        counts = count_by_state(fleet)
        assert set(counts) == set(STATES)
        assert counts[STATE_READY] == 1 and counts[STATE_DRAINING] == 1
        assert counts[STATE_STARTING] == 1 and counts[STATE_STOPPED] == 0


# ---------------------------------------------------------------- пробы


@pytest.mark.unit
class TestProbes:
    @staticmethod
    def probes(replica):
        return replica.startup_ok(), replica.ready_ok(), replica.live_ok()

    def test_probe_table_by_state(self):
        replica = ReplicaLifecycle(clock=ManualClock())
        assert self.probes(replica) == (False, False, True)  # веса грузятся: живы, но не готовы
        replica.mark_loaded()
        assert self.probes(replica) == (True, False, True)  # прогрев
        replica.mark_warm()
        assert self.probes(replica) == (True, True, True)
        replica.request_drain()
        assert self.probes(replica) == (True, False, True)  # drain: из балансировки снят, но жив
        replica.mark_stopped()
        assert self.probes(replica) == (True, False, False)

    def test_loading_model_is_never_a_liveness_failure(self):
        clock = ManualClock()
        replica = ReplicaLifecycle(clock=clock)
        clock.advance(10_000)  # загрузка весов очень долгая, но активных стримов нет
        assert replica.live_ok()

    def test_idle_replica_is_alive_forever(self):
        clock = ManualClock()
        replica = make_ready(clock)
        clock.advance(100_000)
        assert replica.live_ok()

    def test_stall_with_active_streams_fails_liveness(self):
        clock = ManualClock()
        replica = make_ready(clock)
        replica.begin_stream()
        clock.advance(DEFAULT_LIVENESS_STALL_S)  # ровно на границе: ещё жив
        assert replica.live_ok()
        clock.advance(0.5)
        assert not replica.live_ok()

    def test_heartbeat_resets_stall(self):
        clock = ManualClock()
        replica = make_ready(clock)
        replica.begin_stream()
        clock.advance(25)
        replica.heartbeat()
        clock.advance(25)
        assert replica.live_ok()
        clock.advance(10)
        assert not replica.live_ok()

    def test_first_stream_after_long_idle_is_not_instantly_stalled(self):
        clock = ManualClock()
        replica = make_ready(clock)
        clock.advance(3600)
        replica.begin_stream()
        assert replica.live_ok()

    def test_ending_last_stream_clears_stall(self):
        clock = ManualClock()
        replica = make_ready(clock)
        handle = replica.begin_stream()
        clock.advance(100)
        assert not replica.live_ok()
        replica.end_stream(handle)
        assert replica.live_ok()

    def test_custom_stall_threshold(self):
        clock = ManualClock()
        replica = make_ready(clock, LifecycleConfig(liveness_stall_s=5))
        replica.begin_stream()
        clock.advance(6)
        assert not replica.live_ok()

    def test_config_validation(self):
        with pytest.raises(ValueError):
            LifecycleConfig(drain_deadline_s=0)
        with pytest.raises(ValueError):
            LifecycleConfig(liveness_stall_s=float("nan"))


# ---------------------------------------------------------------- стримы


@pytest.mark.unit
class TestStreams:
    def test_only_ready_replica_accepts(self):
        replica = ReplicaLifecycle(clock=ManualClock())
        assert replica.begin_stream() is None  # starting
        replica.mark_loaded()
        assert replica.begin_stream() is None  # warming
        replica.mark_warm()
        assert replica.begin_stream() is not None
        replica.request_drain()
        assert replica.begin_stream() is None  # draining

    def test_stream_ids_are_unique_and_counted(self):
        replica = make_ready()
        a, b = replica.begin_stream(), replica.begin_stream()
        assert a.stream_id != b.stream_id
        assert replica.active_streams == 2
        replica.end_stream(a)
        assert replica.active_streams == 1

    def test_end_stream_is_idempotent(self):
        replica = make_ready()
        a, b = replica.begin_stream(), replica.begin_stream()
        replica.end_stream(a)
        replica.end_stream(a)
        assert replica.active_streams == 1  # второй вызов не отнял чужой стрим
        replica.end_stream(b)
        assert replica.active_streams == 0

    def test_context_manager_releases_on_error(self):
        replica = make_ready()
        with pytest.raises(RuntimeError):
            with replica.stream():
                assert replica.active_streams == 1
                raise RuntimeError("клиент отвалился")
        assert replica.active_streams == 0

    def test_context_manager_rejects_when_draining(self):
        replica = make_ready()
        replica.request_drain()
        with pytest.raises(StreamRejected):
            with replica.stream():
                pass


# ---------------------------------------------------------------- drain на виртуальном времени


async def _stream_worker(replica, duration_s, results, name):
    """Обработчик стрима: работает duration_s, обрыв по aborted фиксирует как aborted."""
    handle = replica.begin_stream()
    if handle is None:
        results[name] = "rejected"
        return
    try:
        elapsed, step = 0.0, 0.5
        while elapsed < duration_s:
            await asyncio.sleep(min(step, duration_s - elapsed))
            elapsed += step
            replica.heartbeat()
            if handle.aborted:
                results[name] = "aborted"
                return
        results[name] = "complete"
    finally:
        replica.end_stream(handle)


@pytest.mark.unit
class TestDrain:
    def test_drain_waits_for_streams_that_fit_the_deadline(self):
        async def scenario():
            loop = asyncio.get_running_loop()
            replica = make_ready(clock=loop.time, config=LifecycleConfig(drain_deadline_s=120))
            results: dict[str, str] = {}
            durations = [5 + 4 * i for i in range(24)]  # 24 стрима: от 5 до 97 секунд
            tasks = [asyncio.create_task(_stream_worker(replica, d, results, f"s{i}")) for i, d in enumerate(durations)]
            await asyncio.sleep(1)  # стримы начались
            report = await replica.drain()
            await asyncio.gather(*tasks)
            return replica, report, results, max(durations)

        replica, report, results, longest = run_virtual(scenario())
        assert report.completed and report.aborted_streams == 0
        assert set(results.values()) == {"complete"}  # ни один стрим не оборван
        assert len(results) == 24
        assert replica.state == STATE_STOPPED
        # ждал самый длинный стрим (стартовал на 0-й секунде, drain — на 1-й): не больше дедлайна и не меньше остатка
        assert longest - 1 - 1e-6 <= report.waited_s <= longest - 1 + 0.25 + 1e-6

    def test_streams_beyond_deadline_are_aborted_at_deadline(self):
        async def scenario():
            loop = asyncio.get_running_loop()
            replica = make_ready(clock=loop.time)
            results: dict[str, str] = {}
            tasks = [
                asyncio.create_task(_stream_worker(replica, d, results, n))
                for n, d in (("short", 10), ("fits", 50), ("long", 500))
            ]
            await asyncio.sleep(0)
            report = await replica.drain(deadline_s=60)
            await asyncio.gather(*tasks)
            return replica, report, results

        replica, report, results = run_virtual(scenario())
        assert results == {"short": "complete", "fits": "complete", "long": "aborted"}
        assert not report.completed
        assert report.aborted_streams == 1
        assert report.waited_s == pytest.approx(60.0)  # ровно дедлайн, не больше
        assert report.deadline_s == 60
        assert replica.state == STATE_STOPPED and replica.active_streams == 0

    def test_new_streams_rejected_and_readiness_drops_immediately(self):
        async def scenario():
            loop = asyncio.get_running_loop()
            replica = make_ready(clock=loop.time)
            results: dict[str, str] = {}
            first = asyncio.create_task(_stream_worker(replica, 30, results, "old"))
            await asyncio.sleep(1)
            drain_task = asyncio.create_task(replica.drain())
            await asyncio.sleep(1)  # drain в процессе
            mid = (replica.state, replica.ready_ok(), replica.live_ok(), replica.startup_ok(), replica.begin_stream())
            late = asyncio.create_task(_stream_worker(replica, 5, results, "new"))
            await asyncio.gather(first, late)
            report = await drain_task
            return mid, results, report

        mid, results, report = run_virtual(scenario())
        assert mid == (STATE_DRAINING, False, True, True, None)
        assert results == {"old": "complete", "new": "rejected"}
        assert report.completed

    def test_drain_without_streams_stops_immediately(self):
        async def scenario():
            replica = make_ready(clock=asyncio.get_running_loop().time)
            report = await replica.drain()
            return replica, report

        replica, report = run_virtual(scenario())
        assert report.completed and report.waited_s == 0 and report.aborted_streams == 0
        assert replica.state == STATE_STOPPED
        assert report.deadline_s == DEFAULT_DRAIN_DEADLINE_S

    def test_drain_during_startup_works(self):
        async def scenario():
            replica = ReplicaLifecycle(clock=asyncio.get_running_loop().time)
            report = await replica.drain()
            return replica, report

        replica, report = run_virtual(scenario())
        assert replica.state == STATE_STOPPED and report.completed

    def test_drain_after_stopped_returns_immediately(self):
        async def scenario():
            replica = make_ready(clock=asyncio.get_running_loop().time)
            await replica.drain()
            return await replica.drain()

        report = run_virtual(scenario())
        assert report.completed and report.waited_s == 0

    def test_two_concurrent_drains_do_not_crash(self):
        async def scenario():
            replica = make_ready(clock=asyncio.get_running_loop().time)
            results: dict[str, str] = {}
            worker = asyncio.create_task(_stream_worker(replica, 20, results, "s"))
            await asyncio.sleep(1)
            r1, r2 = await asyncio.gather(replica.drain(), replica.drain())
            await worker
            return replica, r1, r2, results

        replica, r1, r2, results = run_virtual(scenario())
        assert results == {"s": "complete"}
        assert r1.completed and r2.completed
        assert replica.state == STATE_STOPPED

    def test_drain_uses_injected_sleep(self):
        calls: list[float] = []

        async def fake_sleep(seconds):
            calls.append(seconds)
            replica.end_stream(handle)  # стрим «закончился» за время ожидания

        replica = make_ready()
        handle = replica.begin_stream()
        report = run_virtual(replica.drain(deadline_s=10, sleep=fake_sleep, poll_interval_s=0.5))
        assert calls == [0.5]
        assert report.completed

    def test_last_poll_is_clipped_to_the_deadline(self):
        calls: list[float] = []
        clock = ManualClock()

        async def fake_sleep(seconds):
            calls.append(seconds)
            clock.advance(seconds)

        replica = make_ready(clock)
        handle = replica.begin_stream()
        report = run_virtual(replica.drain(deadline_s=1.0, sleep=fake_sleep, poll_interval_s=0.4))
        assert calls == pytest.approx([0.4, 0.4, 0.2])
        assert report.aborted_streams == 1 and handle.aborted
        assert report.waited_s == pytest.approx(1.0)

    def test_invalid_arguments(self):
        replica = make_ready()
        with pytest.raises(ValueError):
            run_virtual(replica.drain(deadline_s=0))
        with pytest.raises(ValueError):
            run_virtual(replica.drain(poll_interval_s=0))


# ---------------------------------------------------------------- расчёты для манифеста


@pytest.mark.unit
class TestManifestMath:
    def test_required_grace_period(self):
        assert required_grace_period_s(10, 120) == 140  # 10 + 120 + запас 10
        assert required_grace_period_s(10, 120, margin_s=0) == 130
        assert required_grace_period_s(5.2, 100, margin_s=0) == 106  # вверх, а не вниз
        assert required_grace_period_s(0.1 + 0.2, 0.7, margin_s=0) == 1  # шум float не даёт 2

    @pytest.mark.parametrize("bad", [(-1, 120), (10, -1), (10, float("nan")), (float("inf"), 5)])
    def test_required_grace_period_rejects_garbage(self, bad):
        with pytest.raises(ValueError):
            required_grace_period_s(*bad)

    def test_required_grace_period_rejects_bad_margin(self):
        with pytest.raises(ValueError):
            required_grace_period_s(10, 120, margin_s=-5)

    def test_probe_window_defaults(self):
        assert probe_window_s({}) == 30.0  # 0 + 10 * 3
        assert probe_window_s({"httpGet": {"path": "/x"}}) == 30.0

    def test_probe_window_formula(self):
        assert probe_window_s({"periodSeconds": 10, "failureThreshold": 60}) == 600.0
        assert probe_window_s({"initialDelaySeconds": 30, "periodSeconds": 5, "failureThreshold": 4}) == 50.0
        assert probe_window_s({"periodSeconds": 5}) == 15.0  # failureThreshold по умолчанию 3

    @pytest.mark.parametrize(
        "probe",
        [
            {"periodSeconds": 0},
            {"failureThreshold": 0},
            {"initialDelaySeconds": -1},
            {"periodSeconds": "10s"},
            {"failureThreshold": None},
            {"periodSeconds": True},
        ],
    )
    def test_probe_window_rejects_garbage(self, probe):
        with pytest.raises(ValueError):
            probe_window_s(probe)


# ---------------------------------------------------------------- HTTP


@pytest.mark.unit
class TestProbeRouter:
    @staticmethod
    def client_for(replica):
        app = FastAPI()
        app.include_router(build_probe_router(replica))
        return TestClient(app)

    def codes(self, client):
        return tuple(client.get(p).status_code for p in (PATH_STARTUP, PATH_READY, PATH_LIVE))

    def test_status_codes_follow_state(self):
        replica = ReplicaLifecycle(clock=ManualClock())
        client = self.client_for(replica)
        assert self.codes(client) == (503, 503, 200)
        replica.mark_loaded()
        assert self.codes(client) == (200, 503, 200)
        replica.mark_warm()
        assert self.codes(client) == (200, 200, 200)
        replica.request_drain()
        assert self.codes(client) == (200, 503, 200)
        replica.mark_stopped()
        assert self.codes(client) == (200, 503, 503)

    def test_body_describes_probe(self):
        replica = make_ready()
        replica.begin_stream()
        body = self.client_for(replica).get(PATH_READY).json()
        assert body == {"probe": "ready", "ok": True, "state": STATE_READY, "active_streams": 1}

    def test_body_of_failed_probe(self):
        body = self.client_for(ReplicaLifecycle(clock=ManualClock())).get(PATH_STARTUP).json()
        assert body["probe"] == "startup" and body["ok"] is False and body["state"] == STATE_STARTING

    def test_liveness_reports_stall(self):
        clock = ManualClock()
        replica = make_ready(clock)
        replica.begin_stream()
        client = self.client_for(replica)
        assert client.get(PATH_LIVE).status_code == 200
        clock.advance(DEFAULT_LIVENESS_STALL_S + 1)
        response = client.get(PATH_LIVE)
        assert response.status_code == 503 and response.json()["probe"] == "live"

    def test_drain_endpoint_removes_replica_from_traffic(self):
        replica = make_ready()
        client = self.client_for(replica)
        first = client.post(PATH_DRAIN)
        assert first.status_code == 202
        assert first.json() == {"state": STATE_DRAINING, "changed": True, "active_streams": 0}
        assert client.get(PATH_READY).status_code == 503
        second = client.post(PATH_DRAIN)
        assert second.status_code == 202 and second.json()["changed"] is False
