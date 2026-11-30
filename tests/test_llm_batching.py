import pytest

from app.llm.batching import (
    STRATEGY_CONTINUOUS,
    STRATEGY_DYNAMIC,
    STRATEGY_STATIC,
    Request,
    RequestResult,
    ServerConfig,
    TimeModel,
    build_report,
    compare_strategies,
    format_comparison,
    percentile,
    prepare_requests,
    simulate,
    simulate_batched,
    simulate_continuous,
    throughput_gain,
)

TM = TimeModel()  # prefill: 0.02 + 0.0005 * токены; decode-шаг: 0.025 + 0.001 * размер пакета


def by_id(report):
    return {r.id: r for r in report.results}


def static(size):
    return ServerConfig(STRATEGY_STATIC, size)


def dynamic(size, wait):
    return ServerConfig(STRATEGY_DYNAMIC, size, wait)


def continuous(size, chunk=None):
    return ServerConfig(STRATEGY_CONTINUOUS, size, prefill_chunk_tokens=chunk)


def mixed_stream(n=16, gap=1.0, long_every=8, long_tokens=500):
    return [
        Request(f"r{k:02d}", k * gap, 300, long_tokens if k % long_every == long_every - 1 else 40)
        for k in range(n)
    ]


@pytest.mark.unit
class TestContracts:
    def test_request_validation(self):
        with pytest.raises(ValueError):
            Request("", 0.0, 10, 10)
        with pytest.raises(ValueError):
            Request("a", -1.0, 10, 10)
        with pytest.raises(ValueError):
            Request("a", 0.0, 0, 10)
        with pytest.raises(ValueError):
            Request("a", 0.0, 10, 0)
        assert Request("a", 0.0, 1, 1).id == "a"

    def test_time_model_validation(self):
        with pytest.raises(ValueError):
            TimeModel(decode_base_s=0.0)
        with pytest.raises(ValueError):
            TimeModel(prefill_s_per_token=-0.1)
        with pytest.raises(ValueError):
            TimeModel(decode_s_per_seq=-0.001)
        with pytest.raises(ValueError):
            TimeModel(prefill_base_s=-1)

    def test_prefill_time_formula(self):
        assert TM.prefill_time_s(0) == 0.0
        assert TM.prefill_time_s(1000) == pytest.approx(0.52)
        with pytest.raises(ValueError):
            TM.prefill_time_s(-1)

    def test_decode_step_formula(self):
        assert TM.decode_step_s(0) == 0.0
        assert TM.decode_step_s(1) == pytest.approx(0.026)
        assert TM.decode_step_s(8) == pytest.approx(0.033)
        with pytest.raises(ValueError):
            TM.decode_step_s(-1)

    def test_decode_batching_is_almost_free(self):
        single = 1 / TM.decode_step_s(1)
        batched = 16 / TM.decode_step_s(16)
        assert batched > 9 * single

    def test_server_config_validation(self):
        with pytest.raises(ValueError):
            ServerConfig("magic")
        with pytest.raises(ValueError):
            ServerConfig(STRATEGY_STATIC, max_batch_size=0)
        with pytest.raises(ValueError):
            ServerConfig(STRATEGY_DYNAMIC, max_wait_s=-0.1)
        with pytest.raises(ValueError):
            ServerConfig(STRATEGY_CONTINUOUS, prefill_chunk_tokens=0)
        with pytest.raises(ValueError):
            ServerConfig(STRATEGY_DYNAMIC, prefill_chunk_tokens=256)
        assert ServerConfig(STRATEGY_CONTINUOUS, 4, prefill_chunk_tokens=256).prefill_chunk_tokens == 256

    def test_result_properties(self):
        r = RequestResult("a", 1.0, 3.0, 4.0, 9.0, 10, 5)
        assert r.queue_wait_s == pytest.approx(2.0)
        assert r.ttft_s == pytest.approx(3.0)
        assert r.latency_s == pytest.approx(8.0)

    def test_percentile_nearest_rank(self):
        values = list(range(1, 21))
        assert percentile(values, 50) == 10
        assert percentile(values, 95) == 19
        assert percentile(values, 100) == 20
        assert percentile([5.0], 50) == 5.0
        assert percentile([3, 1, 2], 50) == 2

    def test_percentile_has_no_float_rounding_error(self):
        # 7 * 100 / 100 = 7.0 -> седьмой элемент; 0.07 * 100 = 7.000000000000001 дало бы восьмой
        assert percentile(list(range(1, 101)), 7) == 7

    def test_percentile_validation(self):
        with pytest.raises(ValueError):
            percentile([], 50)
        with pytest.raises(ValueError):
            percentile([1, 2], 0)
        with pytest.raises(ValueError):
            percentile([1, 2], 101)

    def test_prepare_requests(self):
        a, b, c = Request("b", 1.0, 5, 5), Request("a", 1.0, 5, 5), Request("c", 0.0, 5, 5)
        assert [r.id for r in prepare_requests([a, b, c])] == ["c", "a", "b"]
        with pytest.raises(ValueError):
            prepare_requests([])
        with pytest.raises(ValueError):
            prepare_requests([a, Request("b", 2.0, 5, 5)])

    def test_wrong_strategy_for_simulator(self):
        reqs = [Request("a", 0.0, 10, 10)]
        with pytest.raises(ValueError):
            simulate_batched(reqs, TM, continuous(4))
        with pytest.raises(ValueError):
            simulate_continuous(reqs, TM, static(4))

    def test_build_report_empty(self):
        with pytest.raises(ValueError):
            build_report(STRATEGY_STATIC, [], 0)


@pytest.mark.unit
class TestStaticBatching:
    def test_single_batch_hand_calculation(self):
        # prefill: 0.02 + 0.0005 * (100 + 200) = 0.17; шаг decode для 2 запросов: 0.027
        # первый токен: 0.17 + 0.027 = 0.197; конец пакета: 0.17 + 10 * 0.027 = 0.44
        reqs = [Request("a", 0.0, 100, 10), Request("b", 0.0, 200, 4)]
        report = simulate(reqs, TM, static(2))
        res = by_id(report)
        for r in res.values():
            assert r.start_s == pytest.approx(0.0)
            assert r.first_token_s == pytest.approx(0.197)
            assert r.finish_s == pytest.approx(0.44)
        assert res["b"].latency_s == pytest.approx(0.44)  # короткий ответ ждёт длинный
        assert res["a"].max_token_gap_s == pytest.approx(0.027)
        assert report.makespan_s == pytest.approx(0.44)
        assert report.throughput_tok_s == pytest.approx(14 / 0.44)
        # оплачено 2 * 10 = 20 слотов decode, полезных токенов 14
        assert report.padding_ratio == pytest.approx(0.3)
        assert report.strategy == STRATEGY_STATIC

    def test_waits_for_full_batch(self):
        reqs = [Request("a", 0.0, 100, 1), Request("b", 5.0, 100, 1)]
        res = by_id(simulate(reqs, TM, static(2)))
        assert res["a"].start_s == pytest.approx(5.0)
        assert res["a"].queue_wait_s == pytest.approx(5.0)
        assert res["b"].queue_wait_s == pytest.approx(0.0)

    def test_incomplete_tail_is_flushed(self):
        # размер 2, три запроса: хвост из одного запроса стартует после прихода последнего
        reqs = [Request("a", 0.0, 100, 1), Request("b", 1.0, 100, 1), Request("c", 2.0, 100, 1)]
        res = by_id(simulate(reqs, TM, static(2)))
        assert res["a"].start_s == pytest.approx(1.0)
        # первый пакет: prefill 0.02 + 0.0005 * 200 = 0.12, шаг 0.027 -> сервер свободен в 1.147
        assert res["a"].finish_s == pytest.approx(1.0 + 0.12 + 0.027)
        assert res["c"].start_s == pytest.approx(2.0)

    def test_tail_starts_after_last_arrival(self):
        # размер 3, пять запросов: пакет 1 стартует в 2.0, хвост из двух ждёт последнего прихода (4.0)
        reqs = [Request(f"r{k}", float(k), 100, 1) for k in range(5)]
        res = by_id(simulate(reqs, TM, static(3)))
        assert res["r0"].start_s == pytest.approx(2.0)
        assert res["r3"].start_s == pytest.approx(4.0)
        assert res["r4"].start_s == pytest.approx(4.0)

    def test_busy_server_delays_next_batch_and_batch_is_capped(self):
        # 5 запросов в t=0, размер 2: пакеты по 2, 2, 1
        reqs = [Request(f"r{k}", 0.0, 100, 20) for k in range(5)]
        res = by_id(simulate(reqs, TM, static(2)))
        t1 = 0.02 + 0.0005 * 200 + 20 * 0.027
        assert res["r0"].finish_s == pytest.approx(t1)
        assert res["r2"].start_s == pytest.approx(t1)
        t2 = t1 + 0.12 + 20 * 0.027
        assert res["r4"].start_s == pytest.approx(t2)
        # последний пакет из одного запроса: шаг decode для b = 1
        assert res["r4"].finish_s == pytest.approx(t2 + 0.02 + 0.05 + 20 * 0.026)

    def test_ignores_max_wait(self):
        reqs = [Request("a", 0.0, 100, 1), Request("b", 5.0, 100, 1)]
        cfg = ServerConfig(STRATEGY_STATIC, 2, max_wait_s=0.5)
        assert by_id(simulate(reqs, TM, cfg))["a"].start_s == pytest.approx(5.0)


@pytest.mark.unit
class TestDynamicBatching:
    def test_window_collects_requests(self):
        # окно 0.5 с: a (0.0) и b (0.3) попадают в пакет, c (0.7) уже нет
        reqs = [Request("a", 0.0, 100, 2), Request("b", 0.3, 100, 2), Request("c", 0.7, 100, 2)]
        res = by_id(simulate(reqs, TM, dynamic(8, 0.5)))
        assert res["a"].start_s == pytest.approx(0.5)
        assert res["b"].start_s == pytest.approx(0.5)
        # пакет a+b: prefill 0.02 + 0.0005 * 200 = 0.12; шаг 0.027; конец 0.5 + 0.12 + 2 * 0.027
        end = 0.5 + 0.12 + 2 * 0.027
        assert res["a"].finish_s == pytest.approx(end)
        # c ждёт своё окно: 0.7 + 0.5 = 1.2 > момента освобождения сервера
        assert res["c"].start_s == pytest.approx(1.2)

    def test_full_batch_does_not_wait_for_window(self):
        reqs = [Request("a", 0.0, 100, 2), Request("b", 0.1, 100, 2)]
        res = by_id(simulate(reqs, TM, dynamic(2, 10.0)))
        assert res["a"].start_s == pytest.approx(0.1)

    def test_zero_window_starts_immediately(self):
        reqs = [Request("a", 0.0, 100, 2), Request("b", 0.2, 100, 2)]
        res = by_id(simulate(reqs, TM, dynamic(8, 0.0)))
        assert res["a"].start_s == pytest.approx(0.0)
        assert res["b"].start_s >= res["a"].finish_s - 1e-9

    def test_busy_server_collects_waiting_up_to_size(self):
        # пока идёт первый пакет, накапливаются запросы; следующий пакет берёт не больше max_batch_size
        reqs = [Request("a", 0.0, 100, 50)] + [Request(f"w{k}", 0.1 + 0.01 * k, 100, 5) for k in range(5)]
        res = by_id(simulate(reqs, TM, dynamic(3, 0.0)))
        first_end = res["a"].finish_s
        assert res["w0"].start_s == pytest.approx(first_end)
        assert res["w2"].start_s == pytest.approx(first_end)
        assert res["w3"].start_s > first_end + 0.1  # четвёртый уже не поместился

    def test_window_counts_from_arrival_not_from_server_release(self):
        # a стартует в 0.5 и занимает сервер до ~1.9 с; окно b (0.6 + 0.5 = 1.1) истекло раньше -> b стартует сразу после a
        reqs = [Request("a", 0.0, 100, 50), Request("b", 0.6, 100, 2)]
        res = by_id(simulate(reqs, TM, dynamic(8, 0.5)))
        assert res["a"].start_s == pytest.approx(0.5)  # окно a истекает до прихода b
        assert res["b"].start_s == pytest.approx(res["a"].finish_s)

    def test_dynamic_beats_static_for_sparse_stream(self):
        reqs = [Request(f"r{k}", 3.0 * k, 100, 10) for k in range(8)]
        st = simulate(reqs, TM, static(4))
        dy = simulate(reqs, TM, dynamic(4, 0.5))
        assert dy.latency_p50_s < st.latency_p50_s
        assert dy.strategy == STRATEGY_DYNAMIC


@pytest.mark.unit
class TestContinuousBatching:
    def test_single_request_hand_calculation(self):
        # итерация 1: prefill 0.02 + 0.05 = 0.07, decode (b=1) 0.026 -> первый токен в 0.096
        # ещё две итерации по 0.026 -> конец в 0.148
        res = by_id(simulate([Request("a", 0.0, 100, 3)], TM, continuous(4)))["a"]
        assert res.start_s == pytest.approx(0.0)
        assert res.first_token_s == pytest.approx(0.096)
        assert res.finish_s == pytest.approx(0.148)
        assert res.max_token_gap_s == pytest.approx(0.026)

    def test_idle_server_jumps_to_next_arrival(self):
        reqs = [Request("a", 0.0, 100, 1), Request("b", 50.0, 100, 1)]
        res = by_id(simulate(reqs, TM, continuous(4)))
        assert res["b"].start_s == pytest.approx(50.0)
        assert res["b"].finish_s == pytest.approx(50.0 + 0.07 + 0.026)

    def test_short_request_does_not_wait_for_long_one(self):
        reqs = [Request("long", 0.0, 100, 200), Request("short", 0.0, 100, 5)]
        cont = by_id(simulate(reqs, TM, continuous(8)))
        stat = by_id(simulate(reqs, TM, static(2)))
        assert cont["short"].finish_s < cont["long"].finish_s / 10
        assert stat["short"].finish_s == pytest.approx(stat["long"].finish_s)
        assert cont["short"].latency_s < stat["short"].latency_s / 10

    def test_new_request_joins_running_batch(self):
        # long идёт: первая итерация 0.096, затем по 0.026. Запрос b приходит в 0.5:
        # ближайшая граница итерации 0.096 + 16 * 0.026 = 0.512
        reqs = [Request("long", 0.0, 100, 100), Request("b", 0.5, 100, 2)]
        res = by_id(simulate(reqs, TM, continuous(8)))
        assert res["b"].start_s == pytest.approx(0.512)
        # итерация b: prefill 0.07, decode для двух последовательностей 0.027 -> первый токен в 0.609
        assert res["b"].first_token_s == pytest.approx(0.609)
        assert res["b"].ttft_s == pytest.approx(0.109)
        assert res["b"].finish_s == pytest.approx(0.609 + 0.027)
        assert res["long"].finish_s > res["b"].finish_s

    def test_slot_limit_and_freed_slot_is_reused(self):
        reqs = [Request("a", 0.0, 100, 2), Request("b", 0.0, 100, 4), Request("c", 0.0, 100, 1)]
        res = by_id(simulate(reqs, TM, continuous(2)))
        # итерация 1: prefill 200 токенов = 0.12, decode b=2 -> 0.027; t = 0.147
        # итерация 2: decode b=2 -> t = 0.174, a закончил; c занимает слот
        assert res["a"].finish_s == pytest.approx(0.174)
        assert res["c"].start_s == pytest.approx(0.174)
        assert res["c"].queue_wait_s == pytest.approx(0.174)
        # итерация 3: prefill c 0.07 + decode b=2 (b и c) 0.027 -> t = 0.271; c выдал 1 токен и закончил
        assert res["c"].finish_s == pytest.approx(0.271)

    def test_no_padding(self):
        report = simulate(mixed_stream(), TM, continuous(8))
        assert report.padding_ratio == pytest.approx(0.0)
        assert report.strategy == STRATEGY_CONTINUOUS

    def test_single_output_token_has_no_gap(self):
        res = by_id(simulate([Request("a", 0.0, 100, 1)], TM, continuous(4)))["a"]
        assert res.max_token_gap_s == 0.0
        assert res.first_token_s == pytest.approx(res.finish_s)


@pytest.mark.unit
class TestChunkedPrefill:
    @staticmethod
    def neighbors(chunk):
        reqs = [Request(f"s{k}", 0.0, 100, 40) for k in range(4)] + [Request("long", 0.5, 8000, 20)]
        return by_id(simulate(reqs, TM, continuous(8, chunk)))

    def test_long_prompt_stalls_neighbors_without_chunking(self):
        # prefill 8000 токенов: 0.02 + 4.0 = 4.02 с, плюс шаг decode для 5 последовательностей 0.030
        res = self.neighbors(None)
        assert res["s0"].max_token_gap_s == pytest.approx(4.05)
        assert res["long"].ttft_s == pytest.approx(4.06, abs=0.03)

    def test_chunking_bounds_the_stall(self):
        # итерация с чанком 512: 0.02 + 0.256 = 0.276 на prefill + 0.029 на decode 4 соседей
        res = self.neighbors(512)
        assert res["s0"].max_token_gap_s == pytest.approx(0.305)

    def test_chunking_delays_the_long_request_itself(self):
        plain, chunked = self.neighbors(None), self.neighbors(512)
        assert chunked["long"].ttft_s > plain["long"].ttft_s

    def test_chunk_larger_than_all_prompts_changes_nothing(self):
        reqs = mixed_stream(8)
        a = simulate(reqs, TM, continuous(4))
        b = simulate(reqs, TM, continuous(4, 100_000))
        assert a == b

    def test_prefill_completes_in_chunks_and_decodes_same_iteration(self):
        # промпт 100 токенов, чанк 60: итерация 1 — 60 токенов (0.05), decoders нет;
        # итерация 2 — 40 токенов (0.04) + decode b=1 (0.026): первый токен в 0.05 + 0.066 = 0.116
        res = by_id(simulate([Request("a", 0.0, 100, 2)], TM, continuous(4, 60)))["a"]
        assert res.first_token_s == pytest.approx(0.116)
        assert res.finish_s == pytest.approx(0.142)


@pytest.mark.unit
class TestReports:
    def test_continuous_wins_on_mixed_stream(self):
        reqs = mixed_stream()
        stat = simulate(reqs, TM, static(8))
        cont = simulate(reqs, TM, continuous(8))
        assert cont.throughput_tok_s > stat.throughput_tok_s
        assert cont.latency_p50_s < stat.latency_p50_s / 5
        assert cont.ttft_p95_s < stat.ttft_p95_s
        assert stat.padding_ratio > 0.5

    def test_timestamps_are_consistent(self):
        for cfg in (static(4), dynamic(4, 0.3), continuous(4), continuous(4, 128)):
            report = simulate(mixed_stream(), TM, cfg)
            assert len(report.results) == 16
            for r in report.results:
                assert r.arrival_s <= r.start_s <= r.first_token_s <= r.finish_s
            assert report.ttft_p50_s <= report.ttft_p95_s
            assert report.latency_p50_s <= report.latency_p95_s

    def test_work_is_conserved(self):
        reqs = mixed_stream()
        report = simulate(reqs, TM, continuous(8))
        total = sum(r.output_tokens for r in reqs)
        assert report.throughput_tok_s * report.makespan_s == pytest.approx(total)
        # decode одного токена не быстрее базового шага
        for r in report.results:
            assert r.finish_s - r.first_token_s >= (r.output_tokens - 1) * TM.decode_base_s - 1e-9

    def test_input_order_and_repeat_do_not_matter(self):
        reqs = mixed_stream()
        for cfg in (static(4), dynamic(4, 0.3), continuous(4)):
            assert simulate(reqs, TM, cfg) == simulate(list(reversed(reqs)), TM, cfg)
            assert simulate(reqs, TM, cfg) == simulate(reqs, TM, cfg)

    def test_results_sorted_by_arrival_then_id(self):
        reqs = [Request("b", 1.0, 50, 3), Request("a", 1.0, 50, 3), Request("z", 0.0, 50, 3)]
        report = simulate(reqs, TM, continuous(8))
        assert [r.id for r in report.results] == ["z", "a", "b"]

    def test_report_aggregates_from_results(self):
        results = [
            RequestResult("a", 0.0, 0.0, 1.0, 2.0, 10, 4, 0.5),
            RequestResult("b", 1.0, 1.0, 3.0, 5.0, 10, 6, 0.9),
        ]
        rep = build_report("custom", results, decode_slot_steps=20)
        assert rep.makespan_s == pytest.approx(5.0)
        assert rep.throughput_tok_s == pytest.approx(10 / 5.0)
        assert rep.ttft_p50_s == pytest.approx(1.0)       # ttft: 1.0 и 2.0, ранг ceil(0.5 * 2) = 1
        assert rep.ttft_p95_s == pytest.approx(2.0)
        assert rep.latency_p50_s == pytest.approx(2.0)    # latency: 2.0 и 4.0
        assert rep.latency_p95_s == pytest.approx(4.0)
        assert rep.padding_ratio == pytest.approx(0.5)    # 1 - 10 / 20
        assert rep.max_token_gap_s == pytest.approx(0.9)
        assert build_report("custom", results, 0).padding_ratio == 0.0

    def test_compare_and_gain(self):
        reqs = mixed_stream()
        configs = {"static-8": static(8), "dyn": dynamic(8, 0.5), "cont": continuous(8)}
        reports = compare_strategies(reqs, TM, configs)
        assert list(reports) == ["static-8", "dyn", "cont"]
        gains = throughput_gain(reports, "static-8")
        assert gains["static-8"] == pytest.approx(1.0)
        assert gains["cont"] > 1.3
        with pytest.raises(KeyError):
            throughput_gain(reports, "nope")
        with pytest.raises(ValueError):
            compare_strategies(reqs, TM, {})

    def test_format_comparison_lists_every_strategy(self):
        reports = compare_strategies(mixed_stream(), TM, {"static-8": static(8), "cont": continuous(8)})
        text = format_comparison(reports)
        assert "static-8" in text and "cont" in text
        assert len(text.splitlines()) == 3

    def test_bigger_batch_gives_more_capacity_for_continuous(self):
        burst = [Request(f"r{k:02d}", 0.0, 200, 100) for k in range(32)]
        small = simulate(burst, TM, continuous(4))
        large = simulate(burst, TM, continuous(16))
        assert large.throughput_tok_s > 2 * small.throughput_tok_s
