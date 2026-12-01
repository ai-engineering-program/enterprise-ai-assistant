import random

import pytest

from app.llm.kv_cache import GIB, LLAMA3_8B, LLAMA3_70B, ModelConfig
from app.scaling.gpu_planner import GPUS
from app.scaling.placement import (
    MIG_CAPABLE,
    MIG_LAYOUTS,
    REASON_NO_CAPACITY,
    REASON_NO_FP8,
    REASON_TOO_LARGE,
    AdapterSpec,
    Item,
    ModelSpec,
    PlacementResult,
    build_items,
    compare_strategies,
    estimate_load_s,
    first_fit_decreasing,
    kv_reserve_gib,
    make_traffic,
    model_footprint,
    one_per_card,
    simulate_switching,
    slot_capacities,
    summarize,
    weights_gib,
)

A100 = GPUS["a100_80g_pcie"]  # 80 ГиБ, без fp8, MIG-совместима (условно)
L40S = GPUS["l40s_48g"]  # 48 ГиБ, fp8, без MIG
H100 = GPUS["h100_80g_pcie"]  # 80 ГиБ, fp8, MIG-совместима

SUMMARIZER = ModelConfig("summarizer-3b", 3_200_000_000, 28, 24, 8, 128)


def tenants(n: int = 12, size: float = 0.3) -> list[AdapterSpec]:
    return [AdapterSpec(f"tenant-{i:02d}", "chat-8b", size) for i in range(1, n + 1)]


def chat(replicas: int = 1, **kw) -> ModelSpec:
    return ModelSpec("chat-8b", LLAMA3_8B, concurrency=16, context_tokens=4096, replicas=replicas, **kw)


def summarizer(replicas: int = 1) -> ModelSpec:
    return ModelSpec("summarizer-3b", SUMMARIZER, concurrency=8, context_tokens=4096, replicas=replicas)


def cap(gpu=A100) -> float:
    return slot_capacities(gpu)[0]


# ================================================================ задание 1


@pytest.mark.unit
class TestFootprint:
    def test_weights_by_format(self):
        assert weights_gib(LLAMA3_8B, "fp16") == pytest.approx(8_030_000_000 * 2 / GIB)
        assert weights_gib(LLAMA3_8B, "fp8") == pytest.approx(8_030_000_000 / GIB)
        assert weights_gib(LLAMA3_8B, "awq_int4") == pytest.approx(8_030_000_000 * 4.16 / 8 / GIB)

    def test_weights_unknown_format(self):
        with pytest.raises(ValueError):
            weights_gib(LLAMA3_8B, "fp3")

    def test_kv_reserve_8b(self):
        # 2 * 32 слоя * 8 KV-голов * 128 * 2 байта = 128 КиБ на токен; 16 * 4096 токенов = 8 ГиБ
        assert kv_reserve_gib(LLAMA3_8B, concurrency=16, context_tokens=4096) == pytest.approx(8.0)

    def test_kv_reserve_70b_and_fp8_cache(self):
        per_token = 2 * 80 * 8 * 128 * 2
        assert kv_reserve_gib(LLAMA3_70B, concurrency=3, context_tokens=1000) == pytest.approx(
            per_token * 3000 / GIB
        )
        half = kv_reserve_gib(LLAMA3_8B, concurrency=16, context_tokens=4096, kv_bytes_per_elem=1.0)
        assert half == pytest.approx(4.0)

    @pytest.mark.parametrize(
        "kw",
        [
            {"concurrency": 0, "context_tokens": 10},
            {"concurrency": 1, "context_tokens": 0},
            {"concurrency": 1, "context_tokens": 10, "kv_bytes_per_elem": 0},
        ],
    )
    def test_kv_reserve_validation(self, kw):
        with pytest.raises(ValueError):
            kv_reserve_gib(LLAMA3_8B, **kw)

    def test_footprint_sums_parts(self):
        fp = model_footprint(chat(), tenants(12, 0.3))
        assert fp.weights_gib == pytest.approx(weights_gib(LLAMA3_8B, "fp16"))
        assert fp.kv_gib == pytest.approx(8.0)
        assert fp.overhead_gib == pytest.approx(2.0)
        assert fp.adapters_gib == pytest.approx(3.6)
        assert fp.total_gib == pytest.approx(14.957 + 8.0 + 2.0 + 3.6, abs=1e-2)

    def test_footprint_without_adapters_and_custom_overhead(self):
        fp = model_footprint(chat(), overhead_gib=0.0)
        assert fp.adapters_gib == 0.0 and fp.overhead_gib == 0.0

    def test_footprint_rejects_foreign_adapter_and_negative_overhead(self):
        with pytest.raises(ValueError):
            model_footprint(chat(), [AdapterSpec("x", "another-model", 0.3)])
        with pytest.raises(ValueError):
            model_footprint(chat(), overhead_gib=-1)


@pytest.mark.unit
class TestBuildItems:
    def test_multi_lora_one_process_per_model(self):
        items = build_items([chat(), summarizer()], tenants(), multi_lora=True)
        by = {i.name: i for i in items}
        assert set(by) == {"chat-8b", "summarizer-3b"}
        assert by["chat-8b"].memory_gib == pytest.approx(model_footprint(chat(), tenants()).total_gib)
        assert by["summarizer-3b"].memory_gib == pytest.approx(model_footprint(summarizer()).total_gib)

    def test_without_multi_lora_process_per_adapter(self):
        items = build_items([chat()], tenants(12), multi_lora=False)
        by = {i.name: i for i in items}
        assert len(items) == 13
        base = model_footprint(chat()).total_gib
        assert by["chat-8b"].memory_gib == pytest.approx(base)
        assert by["tenant-05"].memory_gib == pytest.approx(base + 0.3)

    def test_replicas_get_suffix_and_spread_group(self):
        items = build_items([chat(replicas=2)], tenants(2), multi_lora=True)
        assert sorted(i.name for i in items) == ["chat-8b#0", "chat-8b#1"]
        assert {i.spread_group for i in items} == {"chat-8b"}

    def test_adapter_processes_inherit_replicas(self):
        items = build_items([chat(replicas=2)], tenants(2), multi_lora=False)
        names = sorted(i.name for i in items)
        assert names == ["chat-8b#0", "chat-8b#1", "tenant-01#0", "tenant-01#1", "tenant-02#0", "tenant-02#1"]
        groups = {i.name: i.spread_group for i in items}
        assert groups["tenant-01#1"] == "tenant-01"

    def test_single_replica_has_plain_name_and_no_group(self):
        (item,) = build_items([chat()], (), multi_lora=True)
        assert item.name == "chat-8b" and item.spread_group is None

    def test_fp8_flag_follows_base_model(self):
        fp8 = ModelSpec("chat-8b", LLAMA3_8B, fmt="fp8")
        items = build_items([fp8], tenants(1), multi_lora=False)
        assert all(i.requires_fp8 for i in items)
        assert not any(i.requires_fp8 for i in build_items([chat()], tenants(1), multi_lora=False))

    def test_validation(self):
        with pytest.raises(ValueError):
            build_items([chat(), chat()], (), multi_lora=True)
        with pytest.raises(ValueError):
            build_items([chat()], [AdapterSpec("x", "ghost", 0.3)], multi_lora=True)


@pytest.mark.unit
class TestSlotCapacities:
    def test_whole_card(self):
        assert slot_capacities(A100) == (pytest.approx(72.0),)
        assert slot_capacities(L40S, utilization=0.5) == (pytest.approx(24.0),)

    def test_mig_partitions(self):
        assert slot_capacities(A100, "2x40") == (pytest.approx(36.0), pytest.approx(36.0))
        assert len(slot_capacities(H100, "7x10")) == 7

    def test_validation(self):
        with pytest.raises(ValueError):
            slot_capacities(A100, utilization=0)
        with pytest.raises(ValueError):
            slot_capacities(A100, utilization=1.1)
        with pytest.raises(ValueError):
            slot_capacities(A100, "5x16")
        with pytest.raises(ValueError):
            slot_capacities(L40S, "2x40")

    def test_tables_are_consistent(self):
        assert all(sum(v) <= 80.0 for v in MIG_LAYOUTS.values())
        assert MIG_CAPABLE <= set(GPUS)


@pytest.mark.unit
class TestFirstFitDecreasing:
    def test_packs_sorted_descending(self):
        items = [Item(n, m) for n, m in (("a", 10), ("b", 20), ("c", 30), ("d", 40), ("e", 30))]
        res = first_fit_decreasing(items, A100)
        assert res.n_cards == 2
        # 40 + 30 на первую карту (70 <= 72), 30 + 20 + 10 на вторую
        assert res.assignments() == {"d": 0, "c": 0, "e": 1, "b": 1, "a": 1}
        assert not res.unplaced

    def test_input_order_does_not_matter(self):
        items = [Item(f"m{i}", s) for i, s in enumerate((12, 25, 7, 31, 18, 22, 9, 40, 5))]
        base = first_fit_decreasing(items, A100).assignments()
        shuffled = items[:]
        random.Random(3).shuffle(shuffled)
        assert first_fit_decreasing(shuffled, A100).assignments() == base

    def test_ties_broken_by_name(self):
        res = first_fit_decreasing([Item("b", 50), Item("a", 50)], A100)
        assert res.assignments() == {"a": 0, "b": 1}

    def test_first_fit_not_best_fit(self):
        # после 40 и 30 на карте 0 остаётся 2 ГиБ, на карте 1 — 12: элемент 10 идёт в первую подходящую карту
        items = [Item("x", 40), Item("y", 30), Item("z", 60), Item("s", 10)]
        res = first_fit_decreasing(items, A100)
        # z=60 -> карта 0 (остаток 12); x=40 -> карта 1; y=30 -> карта 1 (70); s=10 -> карта 0
        assert res.assignments() == {"z": 0, "s": 0, "x": 1, "y": 1}

    def test_exact_fit_is_allowed(self):
        c = cap()
        res = first_fit_decreasing([Item("full", c)], A100)
        assert res.n_cards == 1 and not res.unplaced

    def test_too_large_does_not_open_a_card(self):
        res = first_fit_decreasing([Item("huge", 100)], A100)
        assert res.n_cards == 0
        assert res.unplaced == (("huge", REASON_TOO_LARGE),)

    def test_fp8_requires_supporting_card(self):
        item = Item("q", 20, requires_fp8=True)
        res = first_fit_decreasing([item], A100)
        assert res.n_cards == 0 and res.unplaced == (("q", REASON_NO_FP8),)
        assert first_fit_decreasing([item], H100).n_cards == 1

    def test_spread_group_never_shares_a_card(self):
        items = [Item("r#0", 10, spread_group="r"), Item("r#1", 10, spread_group="r"), Item("o", 10)]
        res = first_fit_decreasing(items, A100)
        a = res.assignments()
        assert a["r#0"] != a["r#1"]
        assert res.n_cards == 2
        assert a["o"] == 0  # свободное место на первой карте использовано

    def test_max_cards_leaves_rest_unplaced(self):
        items = [Item("a", 50), Item("b", 50), Item("c", 50)]
        res = first_fit_decreasing(items, A100, max_cards=2)
        assert res.n_cards == 2
        assert res.unplaced == (("c", REASON_NO_CAPACITY),)

    def test_small_items_still_fit_after_limit(self):
        items = [Item("a", 60), Item("b", 60), Item("c", 60), Item("tiny", 5)]
        res = first_fit_decreasing(items, A100, max_cards=2)
        assert res.assignments()["tiny"] == 0
        assert res.unplaced == (("c", REASON_NO_CAPACITY),)

    def test_unplaced_in_processing_order(self):
        items = [Item("s", 90), Item("big", 120), Item("q", 20, requires_fp8=True)]
        res = first_fit_decreasing(items, A100)
        assert res.unplaced == (("big", REASON_TOO_LARGE), ("s", REASON_TOO_LARGE), ("q", REASON_NO_FP8))

    def test_validation(self):
        with pytest.raises(ValueError):
            first_fit_decreasing([Item("a", 1), Item("a", 2)], A100)
        with pytest.raises(ValueError):
            first_fit_decreasing([Item("a", 1)], A100, max_cards=0)
        with pytest.raises(ValueError):
            first_fit_decreasing([Item("a", 1)], A100, utilization=1.5)

    def test_slot_accounting(self):
        res = first_fit_decreasing([Item("a", 30), Item("b", 20)], A100)
        (card,) = res.cards
        (slot,) = card.slots
        assert slot.used_gib == pytest.approx(50.0)
        assert slot.free_gib == pytest.approx(22.0)
        assert card.used_gib == pytest.approx(50.0)
        assert [i.name for i in card.items] == ["a", "b"]

    def test_empty_input(self):
        res = first_fit_decreasing([], A100)
        assert res.n_cards == 0 and res.unplaced == ()


@pytest.mark.unit
class TestMigPlacement:
    def test_one_item_per_partition(self):
        items = [Item("a", 30), Item("b", 10), Item("c", 10)]
        res = first_fit_decreasing(items, A100, mig_layout="2x40")
        assert res.n_cards == 2
        first = res.cards[0]
        assert [len(s.items) for s in first.slots] == [1, 1]
        assert all(s.exclusive for s in first.slots)
        assert res.assignments() == {"a": 0, "b": 0, "c": 1}

    def test_item_larger_than_partition_is_too_large(self):
        res = first_fit_decreasing([Item("a", 40)], A100, mig_layout="2x40")
        assert res.unplaced == (("a", REASON_TOO_LARGE),) and res.n_cards == 0
        assert first_fit_decreasing([Item("a", 40)], A100).n_cards == 1

    def test_small_partitions_hold_many_small_models(self):
        items = [Item(f"s{i}", 8) for i in range(7)] + [Item("s7", 8)]
        res = first_fit_decreasing(items, H100, mig_layout="7x10")
        assert res.n_cards == 2
        assert len(res.cards[0].items) == 7

    def test_mig_requires_capable_card(self):
        with pytest.raises(ValueError):
            first_fit_decreasing([Item("a", 1)], L40S, mig_layout="2x40")

    def test_spread_group_in_mig(self):
        items = [Item("r#0", 5, spread_group="r"), Item("r#1", 5, spread_group="r")]
        res = first_fit_decreasing(items, A100, mig_layout="2x40")
        assert res.n_cards == 2


# ================================================================ задание 2


@pytest.mark.unit
class TestOnePerCard:
    def test_each_item_gets_own_card_in_name_order(self):
        res = one_per_card([Item("b", 5), Item("a", 5), Item("c", 5)], A100)
        assert res.assignments() == {"a": 0, "b": 1, "c": 2}
        assert all(len(c.items) == 1 for c in res.cards)

    def test_reasons(self):
        items = [Item("big", 100), Item("q", 10, requires_fp8=True), Item("ok", 10)]
        res = one_per_card(items, A100)
        assert dict(res.unplaced) == {"big": REASON_TOO_LARGE, "q": REASON_NO_FP8}
        assert res.n_cards == 1

    def test_max_cards(self):
        res = one_per_card([Item(n, 5) for n in "abc"], A100, max_cards=2)
        assert res.n_cards == 2 and res.unplaced == (("c", REASON_NO_CAPACITY),)

    def test_validation(self):
        with pytest.raises(ValueError):
            one_per_card([Item("a", 1), Item("a", 1)], A100)
        with pytest.raises(ValueError):
            one_per_card([Item("a", 1)], A100, max_cards=0)
        with pytest.raises(ValueError):
            one_per_card([Item("a", 1)], A100, utilization=0)


@pytest.mark.unit
class TestSummarize:
    def test_report_fields(self):
        res = first_fit_decreasing([Item("a", 40), Item("b", 30), Item("c", 30)], A100)
        rep = summarize("packed", res)
        assert rep.strategy == "packed" and rep.cards == 2
        assert rep.used_gib == pytest.approx(100.0)
        assert rep.memory_utilization == pytest.approx(100.0 / 160.0)
        assert rep.cost_per_hour_rub == pytest.approx(2 * A100.price_rub_per_hour)
        assert rep.unplaced == ()

    def test_unplaced_names_and_empty(self):
        res = first_fit_decreasing([Item("huge", 500)], A100)
        rep = summarize("x", res)
        assert rep.cards == 0 and rep.memory_utilization == 0.0 and rep.cost_per_hour_rub == 0.0
        assert rep.unplaced == ("huge",)

    def test_utilization_uses_physical_memory(self):
        rep = summarize("x", first_fit_decreasing([Item("a", 24)], L40S))
        assert rep.memory_utilization == pytest.approx(24 / 48)


@pytest.mark.unit
class TestCompareStrategies:
    def test_story_scenario(self):
        reports = compare_strategies([chat(), summarizer()], tenants(12), A100)
        assert list(reports) == ["one_per_card", "packed", "multi_lora"]
        assert reports["one_per_card"].cards == 14  # 12 адаптеров + база + суммаризатор
        assert reports["packed"].cards == 7
        assert reports["multi_lora"].cards == 1
        assert reports["one_per_card"].cost_per_hour_rub == pytest.approx(14 * A100.price_rub_per_hour)
        assert reports["multi_lora"].cost_per_hour_rub == pytest.approx(A100.price_rub_per_hour)

    def test_replicas_scale_cards(self):
        reports = compare_strategies([chat(2), summarizer(2)], tenants(12), A100)
        assert [reports[k].cards for k in ("one_per_card", "packed", "multi_lora")] == [28, 14, 2]

    def test_memory_accounting_shows_duplicated_bases(self):
        reports = compare_strategies([chat(), summarizer()], tenants(12), A100)
        dup = 12 * (model_footprint(chat()).total_gib)
        diff = reports["one_per_card"].used_gib - reports["multi_lora"].used_gib
        assert diff == pytest.approx(dup, rel=1e-6)

    def test_smaller_card_changes_packing(self):
        reports = compare_strategies([chat(), summarizer()], tenants(12), L40S)
        assert reports["multi_lora"].cards == 1
        assert reports["packed"].cards == 13  # по одному процессу на 48-гибибайтную карту, суммаризатор рядом

    def test_mig_layout_applies_to_packing_not_to_baseline(self):
        reports = compare_strategies([chat()], tenants(12), A100, mig_layout="2x40")
        assert reports["one_per_card"].cards == 13
        assert reports["packed"].cards == 7
        assert reports["multi_lora"].cards == 1

    def test_mig_partitions_too_small_for_the_model(self):
        reports = compare_strategies([chat()], tenants(12), A100, mig_layout="3x20")
        assert reports["multi_lora"].cards == 0
        assert reports["multi_lora"].unplaced == ("chat-8b",)
        assert reports["one_per_card"].unplaced == ()

    def test_max_cards_limit(self):
        reports = compare_strategies([chat()], tenants(12), A100, max_cards=5)
        assert reports["one_per_card"].cards == 5 and len(reports["one_per_card"].unplaced) == 8
        assert reports["packed"].cards == 5

    def test_fp8_model_on_card_without_fp8(self):
        fp8 = ModelSpec("chat-8b", LLAMA3_8B, fmt="fp8", concurrency=8)
        reports = compare_strategies([fp8], tenants(2), A100)
        assert all(r.cards == 0 and len(r.unplaced) >= 1 for r in reports.values())
        assert compare_strategies([fp8], tenants(2), H100)["multi_lora"].cards == 1


@pytest.mark.unit
class TestSimulateSwitching:
    SIZES = {"A": 10.0, "B": 10.0, "C": 10.0}
    LOAD = {"A": 5.0, "B": 5.0, "C": 5.0}

    def test_lru_not_fifo(self):
        rep = simulate_switching(list("ABACB"), self.SIZES, self.LOAD, capacity_gib=20)
        # A, B — холодные; A — попадание (A теперь самая свежая); C вытесняет B; B вытесняет A
        assert rep.cold_loads == 4 and rep.evictions == 2
        assert rep.load_seconds_total == pytest.approx(20.0)
        assert rep.cold_rate == pytest.approx(0.8)
        assert rep.mean_penalty_s == pytest.approx(4.0)
        assert rep.requests == 5

    def test_everything_resident_only_first_loads(self):
        rep = simulate_switching(list("ABCABCABC"), self.SIZES, self.LOAD, capacity_gib=30)
        assert rep.cold_loads == 3 and rep.evictions == 0

    def test_single_slot_thrashes(self):
        rep = simulate_switching(list("ABABAB"), self.SIZES, self.LOAD, capacity_gib=10)
        assert rep.cold_loads == 6 and rep.evictions == 5 and rep.cold_rate == 1.0

    def test_repeated_requests_are_hits(self):
        rep = simulate_switching(list("AAAA"), self.SIZES, self.LOAD, capacity_gib=10)
        assert rep.cold_loads == 1 and rep.evictions == 0

    def test_eviction_loop_frees_enough_room(self):
        sizes = {"big": 15.0, "s1": 5.0, "s2": 5.0, "s3": 5.0}
        load = {k: 1.0 for k in sizes}
        rep = simulate_switching(["s1", "s2", "s3", "big", "s1"], sizes, load, capacity_gib=20)
        # s1+s2+s3 = 15; big (15) нужно освободить до 5: вытесняются s1, s2 (2 вытеснения);
        # затем s1 (холодная) требует 5 ГиБ: вытесняется самая давняя из оставшихся, s3 (3-е вытеснение)
        assert rep.cold_loads == 5 and rep.evictions == 3

    def test_different_load_times(self):
        load = {"A": 40.0, "B": 1.0, "C": 1.0}
        rep = simulate_switching(["A", "B", "A"], self.SIZES, load, capacity_gib=20)
        assert rep.load_seconds_total == pytest.approx(41.0)

    def test_empty_requests(self):
        rep = simulate_switching([], self.SIZES, self.LOAD, capacity_gib=20)
        assert rep.requests == 0 and rep.cold_rate == 0.0 and rep.mean_penalty_s == 0.0

    def test_validation(self):
        with pytest.raises(ValueError):
            simulate_switching(["A"], self.SIZES, self.LOAD, capacity_gib=0)
        with pytest.raises(ValueError):
            simulate_switching(["Z"], self.SIZES, self.LOAD, capacity_gib=20)
        with pytest.raises(ValueError):
            simulate_switching(["A"], self.SIZES, {"B": 1.0}, capacity_gib=20)
        with pytest.raises(ValueError):
            simulate_switching(["A"], {"A": 30.0}, {"A": 1.0}, capacity_gib=20)

    def test_swapping_models_vs_hot_adapters(self):
        names = [f"tenant-{i:02d}" for i in range(1, 13)]
        traffic = make_traffic({n: 1.0 for n in names}, 3000, random.Random(7))
        full = simulate_switching(
            traffic,
            {n: 25.0 for n in names},
            {n: estimate_load_s(25.0) for n in names},
            capacity_gib=72.0,
        )
        lora = simulate_switching(
            traffic,
            {n: 0.3 for n in names},
            {n: estimate_load_s(0.3, init_s=0.5) for n in names},
            capacity_gib=3.0,
        )
        assert full.cold_rate > 0.7  # на карте помещаются 2 модели из 12
        assert lora.cold_rate < 0.25  # 10 адаптеров из 12 держатся в памяти
        assert lora.mean_penalty_s < full.mean_penalty_s / 50

    def test_session_stickiness_reduces_cold_rate(self):
        names = [f"t{i}" for i in range(12)]
        sizes = {n: 25.0 for n in names}
        load = {n: 40.0 for n in names}
        w = {n: 1.0 for n in names}
        random_traffic = make_traffic(w, 3000, random.Random(1))
        sticky = make_traffic(w, 3000, random.Random(1), stickiness=0.8)
        a = simulate_switching(random_traffic, sizes, load, capacity_gib=72)
        b = simulate_switching(sticky, sizes, load, capacity_gib=72)
        assert b.cold_rate < a.cold_rate / 2


@pytest.mark.unit
class TestReadyHelpers:
    def test_make_traffic_deterministic(self):
        w = {"a": 1.0, "b": 3.0}
        assert make_traffic(w, 50, random.Random(5)) == make_traffic(w, 50, random.Random(5))
        assert len(make_traffic(w, 50, random.Random(5))) == 50

    def test_make_traffic_validation(self):
        with pytest.raises(ValueError):
            make_traffic({}, 5, random.Random(0))
        with pytest.raises(ValueError):
            make_traffic({"a": 1.0}, 5, random.Random(0), stickiness=1.0)

    def test_estimate_load_s(self):
        assert estimate_load_s(20.0, read_gib_s=2.0, init_s=15.0) == pytest.approx(25.0)
        with pytest.raises(ValueError):
            estimate_load_s(-1)

    def test_placement_result_type(self):
        res = first_fit_decreasing([Item("a", 1)], A100)
        assert isinstance(res, PlacementResult) and res.gpu is A100
