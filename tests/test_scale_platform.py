import copy
import random
from dataclasses import dataclass, replace

import pytest

from app.reliability.slo import OUTCOME_DEGRADED, OUTCOME_ERROR, OUTCOME_OK, OUTCOME_SLOW
from app.reliability.stack import REJECT_ADMISSION, WORKLOAD_AGENTS, WORKLOAD_BATCH, WORKLOAD_CHAT, StackRequest
from app.reliability.vtime import ManualClock
from app.scaling.fair_scheduler import FairScheduler
from app.scaling.job_queue import FifoSelector
from app.scaling.lifecycle import STATE_DRAINING, STATE_READY, STATE_STARTING, STATE_STOPPED
from app.scaling.load_balancer import PowerOfTwoChoices, PrefixAffinity, RoundRobin
from app.scaling.platform import (
    DEFAULT_CONFIG,
    PATH_LOCAL,
    PATH_NO_POOL,
    PATH_SHED,
    PATH_SPILL,
    VERSION_CANARY,
    VERSION_STABLE,
    Arrival,
    BatchLoad,
    PlatformConfigError,
    PoolUsage,
    RequestOutcome,
    RolloutPlan,
    build_platform,
    build_spill_policy,
    data_class_of,
    default_config,
    default_scenario,
    make_balancer,
    parse_platform_config,
    price_fleet,
    run_peak_day,
    service_class_of,
    summarize_outcomes,
    warm_pool_floor,
)
from app.scaling.fleet_cost import PriceBook
from app.scaling.rollout import PHASE_COMPLETED, PHASE_PENDING, PHASE_ROLLED_BACK, PHASE_RUNNING
from app.scaling.spillover import (
    CLASS_BATCH,
    CLASS_INTERACTIVE,
    CLASS_STANDARD,
    DATA_INTERNAL,
    DATA_PERSONAL,
    DATA_PUBLIC,
    DATA_RESTRICTED,
)

CFG = default_config()
SCENARIO = default_scenario()
GPU = CFG.pools[0]


# ---------------------------------------------------------------- вспомогательное


def make(config=CFG, scenario=SCENARIO, **kwargs):
    clock = ManualClock(0.0)
    return build_platform(config, scenario, clock=clock, rng=random.Random(1), **kwargs), clock


_COUNTER = [0]


def arrival(tenant="retail", *, model="chat", personal=False, t=0.0, input_tokens=1500, output_tokens=300,
            prefix_key=None, prefix_tokens=0, workload=WORKLOAD_CHAT):
    _COUNTER[0] += 1
    request = StackRequest(prompt="q", workload=workload, personal_data=personal, tenant=tenant)
    return Arrival(f"t{_COUNTER[0]}", t, request, model, input_tokens, output_tokens, prefix_key, prefix_tokens)


def saturate(platform, clock, outstanding, *, now=30.0):
    """Нагрузить все готовые реплики GPU-пула и обновить сигналы пула (часы идут к now)."""
    clock.advance(now - clock())
    for replica in platform.pools["gpu"].ready():
        replica.advance(now)
        replica.outstanding = float(outstanding)
    for pool in platform.pools.values():
        for replica in pool.ready():
            pool.tracker.observe(replica.snapshot(now))
        platform.reports[pool.name] = pool.tracker.report(now)


def outcome(**kwargs):
    base = dict(request_id="x", t_s=0.0, tenant="retail", model="chat", data_class=DATA_PUBLIC, path=PATH_LOCAL,
                outcome=OUTCOME_OK, latency_s=5.0, in_slo=True)
    base.update(kwargs)
    return RequestOutcome(**base)


@dataclass
class FakeSpec:
    personal_data_ok: bool = False


class FakeCatalog:
    def __init__(self, **specs):
        self._specs = specs

    def spec(self, name):
        if name not in self._specs:
            raise LookupError(name)
        return self._specs[name]


# ---------------------------------------------------------------- конфигурация


@pytest.mark.unit
class TestParseConfig:
    def test_dict_matches_default_config(self):
        assert parse_platform_config(DEFAULT_CONFIG) == default_config()

    def test_yaml_string_and_file(self, tmp_path):
        import yaml

        text = yaml.safe_dump(dict(DEFAULT_CONFIG), allow_unicode=True, sort_keys=False)
        assert parse_platform_config(text) == default_config()
        path = tmp_path / "platform.yaml"
        path.write_text(text, encoding="utf-8")
        assert parse_platform_config(path) == default_config()

    def test_input_is_not_mutated(self):
        raw = copy.deepcopy(dict(DEFAULT_CONFIG))
        before = copy.deepcopy(raw)
        parse_platform_config(raw)
        assert raw == before

    def test_defaults_for_missing_sections(self):
        raw = {"pools": DEFAULT_CONFIG["pools"], "tenants": DEFAULT_CONFIG["tenants"]}
        config = parse_platform_config(raw)
        assert config.slo == default_config().slo
        assert config.balancer == "prefix_affinity"
        assert config.thresholds == default_config().thresholds

    def test_pool_names_come_from_keys(self):
        config = parse_platform_config(DEFAULT_CONFIG)
        assert [p.name for p in config.pools] == ["gpu", "cpu"]
        assert config.pools[0].models == ("chat", "triage")
        assert config.spill.spillable_data == frozenset({DATA_PUBLIC, DATA_INTERNAL})

    @pytest.mark.parametrize("bad", [42, ["pools"], None])
    def test_not_a_mapping(self, bad):
        with pytest.raises(PlatformConfigError):
            parse_platform_config(bad)

    def test_yaml_that_is_not_a_mapping(self):
        with pytest.raises(PlatformConfigError):
            parse_platform_config("- just\n- a list\n")

    def test_unknown_top_level_key_is_named(self):
        raw = {**DEFAULT_CONFIG, "autoscalling": {}}
        with pytest.raises(PlatformConfigError, match="autoscalling"):
            parse_platform_config(raw)

    def test_unknown_nested_key_is_named_with_section(self):
        raw = copy.deepcopy(dict(DEFAULT_CONFIG))
        raw["spill"]["daily_budget"] = 1
        with pytest.raises(PlatformConfigError, match="spill") as info:
            parse_platform_config(raw)
        assert "daily_budget" in str(info.value)

    def test_unknown_pool_key(self):
        raw = copy.deepcopy(dict(DEFAULT_CONFIG))
        raw["pools"]["gpu"]["replica"] = 3
        with pytest.raises(PlatformConfigError, match="replica"):
            parse_platform_config(raw)

    def test_restricted_data_never_spillable(self):
        raw = copy.deepcopy(dict(DEFAULT_CONFIG))
        raw["spill"]["spillable_data"] = ["public", "restricted"]
        with pytest.raises(PlatformConfigError, match="restricted"):
            parse_platform_config(raw)

    def test_local_only_tenant_must_exist(self):
        raw = copy.deepcopy(dict(DEFAULT_CONFIG))
        raw["spill"]["local_only_tenants"] = ["bnak"]
        with pytest.raises(PlatformConfigError, match="bnak"):
            parse_platform_config(raw)

    def test_unknown_balancer_and_policy(self):
        raw = {**DEFAULT_CONFIG, "balancer": "random"}
        with pytest.raises(PlatformConfigError, match="random"):
            parse_platform_config(raw)
        raw = copy.deepcopy(dict(DEFAULT_CONFIG))
        raw["batch"]["policy"] = "lifo"
        with pytest.raises(PlatformConfigError, match="batch"):
            parse_platform_config(raw)

    def test_validation_errors_become_config_errors_with_section(self):
        raw = copy.deepcopy(dict(DEFAULT_CONFIG))
        raw["slo"]["local_wait_s"] = 100.0  # больше shed_wait_s
        with pytest.raises(PlatformConfigError, match="slo"):
            parse_platform_config(raw)
        raw = copy.deepcopy(dict(DEFAULT_CONFIG))
        raw["pools"]["gpu"]["replica_rps"] = 5.0  # не согласуется с slots / service_s
        with pytest.raises(PlatformConfigError, match="gpu"):
            parse_platform_config(raw)

    def test_pools_and_tenants_are_required(self):
        with pytest.raises(PlatformConfigError, match="pools"):
            parse_platform_config({"tenants": DEFAULT_CONFIG["tenants"]})
        with pytest.raises(PlatformConfigError, match="tenants"):
            parse_platform_config({"pools": DEFAULT_CONFIG["pools"]})


# ---------------------------------------------------------------- мелкие функции композиции


@pytest.mark.unit
class TestSmallFunctions:
    def test_personal_flag_beats_tenant_class(self):
        tenants = {t.name: t for t in CFG.tenants}
        request = StackRequest(prompt="q", tenant="corp", personal_data=True)
        assert data_class_of(request, tenants) == DATA_PERSONAL

    def test_tenant_class_and_fail_closed(self):
        tenants = {t.name: t for t in CFG.tenants}
        assert data_class_of(StackRequest(prompt="q", tenant="retail"), tenants) == DATA_PUBLIC
        assert data_class_of(StackRequest(prompt="q", tenant="corp"), tenants) == DATA_INTERNAL
        assert data_class_of(StackRequest(prompt="q", tenant="stranger"), tenants) == DATA_RESTRICTED

    def test_service_class_mapping(self):
        assert service_class_of(WORKLOAD_CHAT) == CLASS_INTERACTIVE
        assert service_class_of(WORKLOAD_AGENTS) == CLASS_STANDARD
        assert service_class_of(WORKLOAD_BATCH) == CLASS_BATCH
        with pytest.raises(ValueError):
            service_class_of("telepathy")

    def test_warm_pool_floor_window_and_size(self):
        pool = replace(GPU, max_replicas=10)
        event = SCENARIO.surges[0]  # старт 1800 с, рост 900 с, держится 1200 с
        # lead = 330 + 30 + 60 = 420 с; extra = ceil(1.75 * 330 / 900 / (0.25 * 0.7)) = 4
        args = (CFG.scaling, pool, (event,), SCENARIO.base_rps)
        assert warm_pool_floor(*args, 1379.0, 30.0) == 0
        assert warm_pool_floor(*args, 1380.0, 30.0) == 6
        assert warm_pool_floor(*args, 3899.0, 30.0) == 6
        assert warm_pool_floor(*args, 3900.0, 30.0) == 0

    def test_warm_pool_floor_respects_quota_and_switch(self):
        event = SCENARIO.surges[0]
        assert warm_pool_floor(CFG.scaling, GPU, (event,), 0.35, 2000.0, 30.0) == GPU.max_replicas
        off = replace(CFG.scaling, warm_pool=False)
        assert warm_pool_floor(off, GPU, (event,), 0.35, 2000.0, 30.0) == 0
        assert warm_pool_floor(CFG.scaling, GPU, (), 0.35, 2000.0, 30.0) == 0

    def test_spill_policy_copies_the_config(self):
        policy = build_spill_policy(CFG)
        assert policy.spillable_data == frozenset({DATA_PUBLIC, DATA_INTERNAL})
        assert policy.local_only_tenants == frozenset({"bank"})
        assert policy.daily_budget_rub == CFG.spill.daily_budget_rub
        assert policy.rub_per_1k_tokens == CFG.cloud.rub_per_1k_tokens
        assert (policy.enter_index, policy.exit_index, policy.min_active_s) == (1.0, 0.8, 120.0)

    def test_make_balancer(self):
        rng = random.Random(0)
        assert isinstance(make_balancer("round_robin", rng), RoundRobin)
        assert isinstance(make_balancer("power_of_two", rng), PowerOfTwoChoices)
        assert isinstance(make_balancer("prefix_affinity", rng), PrefixAffinity)
        assert make_balancer("least_outstanding", rng).name == "least_outstanding"
        with pytest.raises(PlatformConfigError, match="magic"):
            make_balancer("magic", rng)


# ---------------------------------------------------------------- сборка


@pytest.mark.unit
class TestBuild:
    def test_pools_and_initial_fleet(self):
        platform, _ = make()
        assert set(platform.pools) == {"gpu", "cpu"}
        for pool in platform.pools.values():
            assert len(pool.ready()) == 2
            assert all(r.state == STATE_READY for r in pool.replicas)
        assert platform.pools["gpu"].autoscaler is not None
        assert platform.pools["cpu"].autoscaler is None
        assert {s.name for s in platform.specs} == {"gpu", "cpu"}

    def test_autoscaler_config_comes_from_the_pool_and_scaling(self):
        platform, _ = make()
        cfg = platform.pools["gpu"].autoscaler.config
        assert (cfg.min_replicas, cfg.max_replicas) == (2, 5)
        assert cfg.target_per_replica == CFG.scaling.target_per_replica
        assert cfg.scale_down_window_s == CFG.scaling.scale_down_window_s
        assert cfg.count_warming is True

    def test_router_has_signals_from_the_first_request(self):
        platform, _ = make()
        assert set(platform.reports) == {"gpu", "cpu"}
        assert platform.reports["gpu"].signals.replicas == 2

    def test_queue_policy_follows_config(self):
        fair, _ = make()
        assert isinstance(fair.queue.selector, FairScheduler)
        fifo, _ = make(replace(CFG, batch=replace(CFG.batch, policy="fifo")))
        assert isinstance(fifo.queue.selector, FifoSelector)
        assert fair.queue.stats().counts["queued"] == 0

    def test_balancer_and_spill_switches(self):
        platform, _ = make(replace(CFG, balancer="round_robin", spill=replace(CFG.spill, enabled=False)))
        assert isinstance(platform.balancer, RoundRobin)
        assert platform.spill is None
        on, _ = make()
        assert on.spill is not None and isinstance(on.balancer, PrefixAffinity)

    def test_rollout_controller_is_optional_and_uses_slo(self):
        platform, _ = make()
        assert platform.rollout is not None and platform.rollout.phase == PHASE_PENDING
        assert platform.rollout.config.latency_slo_s == CFG.slo.interactive_s
        assert {r.metric for r in platform.rollout.config.rules} == {"slow_rate", "capacity_goodput"}
        off, _ = make(replace(CFG, rollout=replace(CFG.rollout, enabled=False)))
        assert off.rollout is None

    def test_slo_classes_cover_service_classes(self):
        platform, _ = make()
        assert platform.slo_classes[CLASS_INTERACTIVE].latency_s == CFG.slo.interactive_s
        assert platform.slo_classes[CLASS_STANDARD].latency_s == 4 * CFG.slo.interactive_s
        assert platform.slo_classes[CLASS_BATCH].allow_cloud is False

    def test_catalog_is_checked_by_name(self):
        ok = FakeCatalog(**{"vllm-chat": FakeSpec(), "cloud-api": FakeSpec(personal_data_ok=False)})
        make(catalog=ok)
        with pytest.raises(PlatformConfigError, match="cloud-api"):
            make(catalog=FakeCatalog(**{"vllm-chat": FakeSpec()}))
        with pytest.raises(PlatformConfigError, match="vllm-chat"):
            make(catalog=FakeCatalog(**{"cloud-api": FakeSpec()}))

    def test_policy_cannot_be_wider_than_the_cloud_backend(self):
        wide = replace(CFG, spill=replace(CFG.spill, spillable_data=frozenset({DATA_PUBLIC, DATA_INTERNAL, DATA_PERSONAL})))
        strict = FakeCatalog(**{"vllm-chat": FakeSpec(), "cloud-api": FakeSpec(personal_data_ok=False)})
        with pytest.raises(PlatformConfigError, match="персональн"):
            make(wide, catalog=strict)
        lenient = FakeCatalog(**{"vllm-chat": FakeSpec(), "cloud-api": FakeSpec(personal_data_ok=True)})
        make(wide, catalog=lenient)


# ---------------------------------------------------------------- один запрос


@pytest.mark.unit
class TestHandle:
    def test_chat_goes_to_gpu_and_triage_to_cpu(self):
        platform, _ = make()
        chat = platform.handle(arrival("retail"))
        triage = platform.handle(arrival("retail", model="triage", input_tokens=300, output_tokens=30))
        assert (chat.path, chat.pool, chat.outcome, chat.in_slo) == (PATH_LOCAL, "gpu", OUTCOME_OK, True)
        assert chat.replica.startswith("gpu-") and chat.latency_s == pytest.approx(12.0)
        assert (triage.pool, triage.outcome) == ("cpu", OUTCOME_OK)
        assert triage.latency_s < 2.0

    def test_unknown_model_has_no_pool(self):
        platform, _ = make()
        result = platform.handle(arrival("retail", model="vision"))
        assert result.path == PATH_NO_POOL and result.outcome == OUTCOME_ERROR and result.in_slo is False
        assert result.pool is None

    def test_batch_workload_is_rejected(self):
        platform, _ = make()
        with pytest.raises(ValueError):
            platform.handle(arrival("retail", workload=WORKLOAD_BATCH))

    def test_data_class_is_recorded(self):
        platform, _ = make()
        assert platform.handle(arrival("corp")).data_class == DATA_INTERNAL
        assert platform.handle(arrival("corp", personal=True)).data_class == DATA_PERSONAL
        assert platform.handle(arrival("stranger")).data_class == DATA_RESTRICTED

    def test_warming_replicas_get_no_traffic(self):
        platform, _ = make()
        pool = platform.pools["gpu"]
        cold = pool.add_replica(0.0)
        assert cold.state == STATE_STARTING
        for _ in range(12):
            result = platform.handle(arrival("retail"))
            assert result.replica != cold.replica_id
        assert cold.outstanding == 0.0

    def test_prefix_affinity_reuses_the_cache(self):
        platform, _ = make()
        first = platform.handle(arrival("retail", t=0.0, prefix_key="retail-1", prefix_tokens=800))
        second = platform.handle(arrival("retail", t=0.0, prefix_key="retail-1", prefix_tokens=800))
        assert second.replica == first.replica
        assert second.latency_s < first.latency_s
        assert second.latency_s == pytest.approx(12.0 * (1.0 - 0.5 * 800 / 1500))

    def test_public_request_spills_when_the_fleet_is_saturated(self):
        platform, clock = make()
        saturate(platform, clock, 5)
        result = platform.handle(arrival("retail", t=30.0))
        assert result.path == PATH_SPILL and result.spilled is True
        assert result.cost_rub == pytest.approx((1500 + 300) / 1000 * 1.5)
        assert result.latency_s == CFG.cloud.latency_s and result.in_slo is True
        assert result.violation is False
        assert platform.pools["gpu"].replicas[0].outstanding == 5.0  # локальную реплику не нагружали

    def test_personal_and_local_only_requests_never_leave(self):
        platform, clock = make()
        saturate(platform, clock, 5)
        personal = platform.handle(arrival("retail", personal=True, t=30.0))
        bank = platform.handle(arrival("bank", t=30.0))
        for result in (personal, bank):
            assert result.path == PATH_LOCAL and result.spilled is False and result.violation is False
            assert result.degraded is True and result.outcome == OUTCOME_DEGRADED  # перелива нет -> облегчённый ответ
            assert result.cost_rub == 0.0

    def test_violation_is_judged_by_the_truth_not_by_the_policy(self):
        wrong = replace(
            CFG, spill=replace(CFG.spill, spillable_data=frozenset({DATA_PUBLIC, DATA_INTERNAL, DATA_PERSONAL}))
        )
        platform, clock = make(wrong)
        saturate(platform, clock, 5)
        leak = platform.handle(arrival("retail", personal=True, t=30.0))
        assert leak.path == PATH_SPILL and leak.violation is True

    def test_spill_switched_off_means_local_queue(self):
        platform, clock = make(replace(CFG, spill=replace(CFG.spill, enabled=False)))
        saturate(platform, clock, 5)
        result = platform.handle(arrival("retail", t=30.0))
        assert result.path == PATH_LOCAL and result.degraded is False
        assert result.latency_s > 12.0  # ждёт в очереди
        assert result.outcome in (OUTCOME_OK, OUTCOME_SLOW)

    def test_shed_instead_of_hanging(self):
        platform, clock = make(replace(CFG, spill=replace(CFG.spill, enabled=False)))
        saturate(platform, clock, 30)
        replica = platform.pools["gpu"].ready()[0]
        before = [r.outstanding for r in platform.pools["gpu"].ready()]
        result = platform.handle(arrival("retail", t=30.0))
        assert result.path == PATH_SHED and result.outcome == OUTCOME_ERROR and result.in_slo is False
        assert result.retry_after_s is not None and result.retry_after_s > CFG.slo.shed_wait_s
        assert [r.outstanding for r in platform.pools["gpu"].ready()] == before and replica.outstanding == 30.0
        response = result.to_stack_response()
        assert response.rejected == REJECT_ADMISSION and response.shed is True and response.served is False

    def test_stack_response_for_a_served_request(self):
        platform, _ = make()
        response = platform.handle(arrival("retail")).to_stack_response()
        assert response.served is True and response.outcome == OUTCOME_OK and response.rejected == ""


@pytest.mark.unit
class TestHandleRollout:
    """Запросы и выкатка: относится ко второму заданию (нужны start_rollout и control)."""

    def test_requests_feed_the_rollout_windows(self):
        platform, _ = make()
        assert platform.start_rollout(0.0, SCENARIO.rollout) is True
        controller = platform.rollout
        for _ in range(6):
            platform.handle(arrival("retail", t=0.0, prefix_key=None))
        total = controller.baseline_window.requests + controller.canary_window.requests
        assert total == 6

    def test_canary_requests_are_counted(self):
        platform, clock = make()
        platform.start_rollout(0.0, replace(SCENARIO.rollout, canary_slowdown=1.0))
        clock.advance(30.0)
        platform.control(30.0)  # назначает версии репликам
        for _ in range(200):
            platform.handle(arrival("retail", t=30.0))
            for replica in platform.pools["gpu"].ready():
                replica.outstanding = 0.0
        assert platform.canary_requests > 0
        assert platform.canary_requests < 80  # доля 10% ± разброс хэша


# ---------------------------------------------------------------- управление флотом


@pytest.mark.unit
class TestControl:
    def test_idle_fleet_stays_at_base(self):
        platform, clock = make()
        clock.advance(30.0)
        platform.control(30.0)
        pool = platform.pools["gpu"]
        assert len(pool.ready()) == 2 and pool.scale_ups == 0

    def test_load_adds_replicas_with_cold_start_and_quota(self):
        platform, clock = make()
        saturate(platform, clock, 100)
        platform.control(30.0)
        pool = platform.pools["gpu"]
        assert len(pool.in_state(STATE_STARTING)) == 3  # потолок 5
        assert pool.scale_ups == 3 and pool.peak_replicas == 5
        assert len(pool.ready()) == 2  # новые реплики трафик не берут
        clock.advance(329.0)
        platform.control(359.0)
        assert len(pool.in_state(STATE_STARTING)) == 3
        clock.advance(1.0)
        platform.control(360.0)
        assert len(pool.ready()) == 5

    def test_warm_pool_is_raised_before_the_event(self):
        platform, clock = make()
        clock.advance(1380.0)
        platform.control(1380.0)
        pool = platform.pools["gpu"]
        assert len(pool.ready()) + len(pool.in_state(STATE_STARTING)) == 5
        assert pool.scale_ups == 3

    def test_no_warm_pool_without_the_switch(self):
        platform, clock = make(replace(CFG, scaling=replace(CFG.scaling, warm_pool=False)))
        clock.advance(1380.0)
        platform.control(1380.0)
        assert platform.pools["gpu"].scale_ups == 0

    def test_scale_down_drains_but_keeps_the_base(self):
        platform, clock = make()
        pool = platform.pools["gpu"]
        for _ in range(3):
            pool.add_replica(0.0, ready=True)
        for t in range(30, 151, 30):
            clock.advance(30.0)
            platform.control(float(t))
        assert len(pool.ready()) == 2
        assert pool.scale_downs == 3
        assert len([r for r in pool.replicas if r.state == STATE_STOPPED]) == 3
        assert all(r.stopped_at_s is not None for r in pool.replicas if r.state == STATE_STOPPED)

    def test_signals_come_only_from_ready_replicas(self):
        platform, clock = make()
        saturate(platform, clock, 100)
        platform.control(30.0)
        assert platform.reports["gpu"].signals.replicas == 2  # starting-реплики в агрегат не входят

    def test_reports_cover_every_pool(self):
        platform, clock = make()
        clock.advance(30.0)
        platform.control(30.0)
        assert set(platform.reports) == {"gpu", "cpu"}
        assert platform.reports["gpu"].t_s == 30.0

    def test_canary_replicas_and_rollback(self):
        platform, clock = make()
        assert platform.start_rollout(0.0, SCENARIO.rollout) is True
        pool = platform.pools["gpu"]
        clock.advance(30.0)
        platform.control(30.0)
        versions = [r.version for r in pool.ready()]
        assert versions.count(VERSION_CANARY) == 1 and versions.count(VERSION_STABLE) == 1
        canary = next(r for r in pool.ready() if r.version == VERSION_CANARY)
        assert canary.capacity_rps < pool.ready()[0].pool.replica_rps  # новая версия медленнее
        for t in (60.0, 90.0, 120.0):
            clock.advance(30.0)
            platform.control(t)
        assert platform.rollout.phase == PHASE_ROLLED_BACK
        assert platform.rolled_back_at_s is not None and platform.rolled_back_at_s <= 120.0
        assert all(r.version == VERSION_STABLE and r.slowdown == 1.0 for r in pool.ready())
        assert len(platform.rollout_log) >= 1

    def test_healthy_canary_is_promoted(self):
        platform, clock = make()
        platform.start_rollout(0.0, replace(SCENARIO.rollout, canary_slowdown=1.0))
        for i in range(1, 41):
            clock.advance(30.0)
            for _ in range(60):
                platform.handle(arrival("retail", t=30.0 * i))
                for replica in platform.pools["gpu"].ready():
                    replica.outstanding = 0.0
            platform.control(30.0 * i)
            if platform.rollout.phase != PHASE_RUNNING:
                break
        assert platform.rollout.phase == PHASE_COMPLETED
        assert platform.rolled_back_at_s is None

    def test_gate_rejection_blocks_the_rollout(self):
        platform, clock = make()
        assert platform.start_rollout(0.0, replace(SCENARIO.rollout, gate_approved=False)) is False
        assert platform.rollout_blocked is True and platform.rollout.phase == PHASE_PENDING
        clock.advance(30.0)
        platform.control(30.0)
        assert all(r.version == VERSION_STABLE for r in platform.pools["gpu"].ready())

    def test_rollout_without_controller(self):
        platform, _ = make(replace(CFG, rollout=replace(CFG.rollout, enabled=False)))
        assert platform.start_rollout(0.0, SCENARIO.rollout) is False
        assert platform.rollout_blocked is False


# ---------------------------------------------------------------- batch


@pytest.mark.unit
class TestBatch:
    def test_jobs_are_cut_by_docs_per_job(self):
        platform, _ = make()
        assert platform.submit_batch(BatchLoad("small", "reports", 0.0, 12_000)) == 3
        assert platform.docs_total == 12_000
        assert platform.queue.stats().counts["queued"] == 3
        assert sorted(p.est_tokens for p in platform.queue.pending()) == [2000 * 120, 5000 * 120, 5000 * 120]
        assert platform.units_remaining == pytest.approx(12_000 * CFG.batch.doc_cost_units)

    def test_million_documents(self):
        platform, _ = make()
        assert platform.submit_batch(BatchLoad("contracts", "bulk", 0.0, 1_000_000)) == 200

    def test_resubmitting_the_same_load_is_idempotent(self):
        platform, _ = make()
        load = BatchLoad("contracts", "bulk", 0.0, 20_000)
        assert platform.submit_batch(load) == 4
        assert platform.submit_batch(load) == 0
        assert platform.docs_total == 20_000
        assert platform.queue.stats().counts["queued"] == 4

    def test_idle_fleet_gives_batch_the_spare_capacity(self):
        platform, clock = make()
        platform.submit_batch(BatchLoad("contracts", "bulk", 0.0, 100_000))
        clock.advance(30.0)
        spent = platform.run_batch(30.0, 30.0)
        # ёмкость 2 * 0.25 rps, доля 90%, 30 с: 13.5 единиц; задача весит 5 единиц
        assert spent == pytest.approx(13.5)
        assert platform.jobs_done == 2 and platform.docs_done == 10_000
        assert platform.units_remaining == pytest.approx(100_000 * 0.001 - 13.5)
        assert platform.queue.stats().counts["succeeded"] == 2
        assert len(platform.batch_waits["bulk"]) == 2

    def test_unfinished_job_continues_next_step(self):
        platform, clock = make()
        platform.submit_batch(BatchLoad("contracts", "bulk", 0.0, 100_000))
        clock.advance(30.0)
        platform.run_batch(30.0, 30.0)
        clock.advance(30.0)
        platform.run_batch(60.0, 30.0)
        assert platform.jobs_done == 5  # 27 единиц = 5 задач и часть шестой
        assert platform.docs_done == 25_000
        assert platform.queue.stats().counts["succeeded"] == 5

    def test_interactive_traffic_has_priority(self):
        platform, clock = make()
        platform.submit_batch(BatchLoad("contracts", "bulk", 0.0, 100_000))
        for _ in range(14):  # 14 запросов за шаг 30 с = 0.47 rps > 0.45 rps доступных
            platform.handle(arrival("retail"))
            for replica in platform.pools["gpu"].ready():
                replica.outstanding = 0.0
        clock.advance(30.0)
        assert platform.run_batch(30.0, 30.0) == 0.0
        assert platform.interactive_rate == pytest.approx(14 / 30.0)
        clock.advance(30.0)
        assert platform.run_batch(60.0, 30.0) == pytest.approx(13.5)  # счётчик обнулён

    def test_min_rps_guarantees_progress(self):
        config = replace(CFG, batch=replace(CFG.batch, min_rps=0.1))
        platform, clock = make(config)
        platform.submit_batch(BatchLoad("contracts", "bulk", 0.0, 100_000))
        for _ in range(20):
            platform.handle(arrival("retail"))
            for replica in platform.pools["gpu"].ready():
                replica.outstanding = 0.0
        clock.advance(30.0)
        assert platform.run_batch(30.0, 30.0) == pytest.approx(3.0)

    def test_nothing_to_do_without_jobs(self):
        platform, clock = make()
        clock.advance(30.0)
        assert platform.run_batch(30.0, 30.0) == 0.0
        assert platform.jobs_done == 0

    def test_small_tenant_is_not_starved_by_a_million_documents(self):
        platform, clock = make()
        platform.submit_batch(BatchLoad("contracts", "bulk", 0.0, 1_000_000))
        platform.submit_batch(BatchLoad("reports", "reports", 0.0, 10_000))
        for step in range(1, 31):
            clock.advance(30.0)
            platform.run_batch(30.0 * step, 30.0)
        waits = platform.batch_waits
        assert len(waits["reports"]) == 2  # обе задачи отчётов выполнены
        assert max(waits["reports"]) < 300.0
        assert platform.queue.stats().counts["queued"] > 100  # а очередь «миллиона» ещё длинная

    def test_fifo_makes_the_small_tenant_wait_for_everything(self):
        platform, clock = make(replace(CFG, batch=replace(CFG.batch, policy="fifo")))
        platform.submit_batch(BatchLoad("contracts", "bulk", 0.0, 1_000_000))
        platform.submit_batch(BatchLoad("reports", "reports", 0.0, 10_000))
        for step in range(1, 31):
            clock.advance(30.0)
            platform.run_batch(30.0 * step, 30.0)
        assert platform.batch_waits.get("reports", []) == []


# ---------------------------------------------------------------- чистые функции отчёта


@pytest.mark.unit
class TestSummarize:
    def test_empty(self):
        summary = summarize_outcomes([])
        assert summary.requests == 0 and summary.in_slo_share == 1.0 and summary.p95_latency_s is None
        assert summary.windows == () and summary.spill_share == 0.0

    def test_counts(self):
        items = [
            outcome(request_id="a"),
            outcome(request_id="b", outcome=OUTCOME_SLOW, in_slo=False, latency_s=30.0),
            outcome(request_id="c", path=PATH_SPILL, spilled=True, cost_rub=2.5, latency_s=4.0),
            outcome(request_id="d", path=PATH_SPILL, spilled=True, cost_rub=1.5, latency_s=4.0, violation=True),
            outcome(request_id="e", degraded=True, outcome=OUTCOME_DEGRADED),
            outcome(request_id="f", path=PATH_SHED, outcome=OUTCOME_ERROR, in_slo=False, latency_s=0.0),
            outcome(request_id="g", path=PATH_NO_POOL, outcome=OUTCOME_ERROR, in_slo=False, latency_s=0.0),
        ]
        s = summarize_outcomes(items)
        assert (s.requests, s.in_slo, s.degraded, s.shed, s.spilled, s.slow, s.violations) == (7, 4, 1, 1, 2, 1, 1)
        assert s.cloud_cost_rub == pytest.approx(4.0)
        assert s.in_slo_share == pytest.approx(4 / 7) and s.spill_share == pytest.approx(2 / 7)
        assert s.shed_share == pytest.approx(1 / 7) and s.degraded_share == pytest.approx(1 / 7)

    def test_p95_uses_only_served_requests_with_interpolation(self):
        items = [outcome(latency_s=float(i)) for i in range(1, 11)]  # 1..10
        items += [outcome(path=PATH_SHED, outcome=OUTCOME_ERROR, in_slo=False, latency_s=0.0)] * 5
        assert summarize_outcomes(items).p95_latency_s == pytest.approx(9.55)

    def test_windows(self):
        items = [
            outcome(t_s=10.0),
            outcome(t_s=599.0, in_slo=False, outcome=OUTCOME_SLOW),
            outcome(t_s=1250.0, path=PATH_SPILL, spilled=True),
        ]
        windows = summarize_outcomes(items, window_s=600.0).windows
        assert [(w.start_s, w.requests, w.spilled) for w in windows] == [(0.0, 2, 0), (1200.0, 1, 1)]
        assert windows[0].in_slo_share == pytest.approx(0.5) and windows[1].in_slo_share == 1.0
        with pytest.raises(ValueError):
            summarize_outcomes(items, window_s=0.0)


@dataclass
class Paid:
    paid_not_ready_s: float


@pytest.mark.unit
class TestPriceFleet:
    def test_reserved_extra_cpu_and_waste(self):
        prices = PriceBook(reserved_rub_h=180.0, on_demand_rub_h=300.0)
        usages = [
            PoolUsage("gpu", "gpu", 2, 3 * 3600.0, (Paid(1800.0), Paid(1800.0), Paid(0.0)), 180.0),
            PoolUsage("cpu", "cpu", 2, 2 * 3600.0, (Paid(0.0),), 40.0),
        ]
        cost = price_fleet(usages, prices, 3600.0, 50.0)
        assert cost.gpu_hours == pytest.approx(3.0)
        assert cost.gpu_rub == pytest.approx(2 * 180.0 + 1 * 300.0)
        assert cost.paid_not_ready_rub == pytest.approx(1.0 * 300.0)
        assert cost.cpu_rub == pytest.approx(80.0)
        assert cost.cloud_rub == 50.0
        assert cost.total_rub == pytest.approx(660.0 + 80.0 + 50.0)

    def test_fewer_seconds_than_reserved_still_pays_reserved(self):
        usages = [PoolUsage("gpu", "gpu", 2, 3600.0, (), 0.0)]
        cost = price_fleet(usages, PriceBook(), 3600.0, 0.0)
        assert cost.gpu_rub == pytest.approx(2 * 180.0)
        assert cost.gpu_hours == pytest.approx(1.0)

    def test_horizon_must_be_positive(self):
        with pytest.raises(ValueError):
            price_fleet([], PriceBook(), 0.0, 0.0)


# ---------------------------------------------------------------- сценарий «пиковый день»


@pytest.fixture(scope="module")
def day():
    return run_peak_day(CFG, SCENARIO)


@pytest.mark.unit
class TestPeakDay:
    def test_slo_and_policies(self, day):
        s = day.summary
        assert s.requests > 4000
        assert s.in_slo_share >= 0.99
        assert s.shed_share <= 0.01
        assert day.violations == 0
        assert s.p95_latency_s is not None and s.p95_latency_s < CFG.slo.interactive_s

    def test_spillover_is_used_but_bounded(self, day):
        assert 0.01 < day.summary.spill_share < 0.10
        assert day.cost.cloud_rub == pytest.approx(day.summary.cloud_cost_rub)
        assert day.cost.cloud_rub <= CFG.spill.daily_budget_rub
        assert day.summary.degraded_share > 0.0  # персональные данные и тенант bank остались дома и ответили облегчённо

    def test_windows_show_the_surge(self, day):
        by_start = {w.start_s: w for w in day.summary.windows}
        assert by_start[3000.0].requests > 4 * by_start[0.0].requests
        assert by_start[0.0].spilled == 0 and by_start[3000.0].spilled > 0

    def test_fleet_and_cost(self, day):
        assert day.peak_replicas["gpu"] == 5 and day.peak_replicas["cpu"] == 2
        assert day.scale_ups >= 3
        assert 4.5 < day.cost.gpu_hours < 7.0
        assert day.cost.paid_not_ready_rub > 0
        assert day.cost.total_rub == pytest.approx(day.cost.gpu_rub + day.cost.cpu_rub + day.cost.cloud_rub)
        assert 100 < day.cost_per_1000_rub < 1000

    def test_batch_makes_progress_and_small_tenant_is_served(self, day):
        b = day.batch
        assert b.docs_total == 1_020_000
        assert 0.4 < b.done_share < 1.0
        assert b.eta_s is not None and b.eta_s > 0
        assert b.mean_wait_s["reports"] < b.mean_wait_s["bulk"] / 3

    def test_new_version_is_rolled_back(self, day):
        r = day.rollout
        assert r.phase == PHASE_ROLLED_BACK and r.blocked is False
        assert r.rolled_back_at_s is not None and 2700.0 < r.rolled_back_at_s <= 2700.0 + 300.0
        assert r.rollback_time_s == 5.0
        assert 0 < r.canary_requests < 0.01 * day.summary.requests
        assert r.decisions >= 1

    def test_prefix_affinity_pays_off(self, day):
        assert day.prefix_hit_ratio > 0.30

    def test_report_is_deterministic(self, day):
        short = replace(CFG, horizon_s=900.0)
        first, second = run_peak_day(short, SCENARIO), run_peak_day(short, SCENARIO)
        assert first.summary == second.summary and first.cost == second.cost
        other = run_peak_day(short, SCENARIO, seed=99)
        assert other.prefix_hit_ratio != first.prefix_hit_ratio

    def test_reactive_only_fleet_is_worse(self, day):
        config = replace(
            CFG, horizon_s=4200.0, scaling=replace(CFG.scaling, warm_pool=False), spill=replace(CFG.spill, enabled=False)
        )
        weak = run_peak_day(config, SCENARIO)
        assert weak.summary.in_slo_share < day.summary.in_slo_share - 0.05
        assert weak.cost.cloud_rub == 0.0
        assert weak.violations == 0

    def test_round_robin_loses_the_prefix_cache(self, day):
        config = replace(CFG, horizon_s=3000.0, balancer="round_robin")
        rr = run_peak_day(config, SCENARIO)
        assert rr.prefix_hit_ratio < day.prefix_hit_ratio - 0.1

    def test_fifo_queue_starves_the_small_tenant(self, day):
        config = replace(CFG, horizon_s=2400.0, batch=replace(CFG.batch, policy="fifo"))
        fifo = run_peak_day(config, SCENARIO)
        assert "reports" not in fifo.batch.mean_wait_s
        assert fifo.batch.docs_done > 0

    def test_gate_rejection_means_no_canary_traffic(self, day):
        scenario = replace(SCENARIO, rollout=replace(SCENARIO.rollout, gate_approved=False))
        blocked = run_peak_day(replace(CFG, horizon_s=3000.0), scenario)
        assert blocked.rollout.blocked is True and blocked.rollout.phase == PHASE_PENDING
        assert blocked.rollout.canary_requests == 0

    def test_healthy_version_is_rolled_out_completely(self, day):
        scenario = replace(SCENARIO, rollout=replace(SCENARIO.rollout, canary_slowdown=1.0))
        ok = run_peak_day(replace(CFG, horizon_s=3600.0), scenario)
        assert ok.rollout.phase == PHASE_COMPLETED and ok.rollout.rolled_back_at_s is None
        assert ok.rollout.canary_requests > 100

    def test_wrong_policy_is_visible_in_the_report(self, day):
        wrong = replace(
            CFG, horizon_s=3000.0,
            spill=replace(CFG.spill, spillable_data=frozenset({DATA_PUBLIC, DATA_INTERNAL, DATA_PERSONAL}),
                          local_only_tenants=frozenset()),
        )
        assert run_peak_day(wrong, SCENARIO).violations > 0

    def test_catalog_is_passed_through(self, day):
        catalog = FakeCatalog(**{"vllm-chat": FakeSpec(), "cloud-api": FakeSpec()})
        short = replace(CFG, horizon_s=600.0)
        assert run_peak_day(short, SCENARIO, catalog=catalog).summary.requests > 0
        with pytest.raises(PlatformConfigError):
            run_peak_day(short, SCENARIO, catalog=FakeCatalog())
