from __future__ import annotations

import asyncio

import pytest

from app.economics.token_ledger import STAGE_CACHE_HIT, STAGE_GENERATION
from app.evaluation.cases import CaseResult, EvalCase, MetricScore, SystemVersion
from app.evaluation.runner import (
    ERROR_BUDGET,
    ERROR_TIMEOUT,
    BudgetTracker,
    EvalRunner,
    InMemoryResponseCache,
    RunnerConfig,
    SystemOutput,
    cache_key,
    load_run_jsonl,
    save_run_jsonl,
)

V1 = SystemVersion(prompt_version="p1", model="m-small")
V2 = SystemVersion(prompt_version="p2", model="m-small")
NOW = "2026-01-01T00:00:00+00:00"


def make_cases(n: int) -> list[EvalCase]:
    return [EvalCase(case_id=f"c{i}", input=f"Вопрос номер {i}") for i in range(n)]


class FakeSystem:
    """Скриптованная система: считает вызовы и максимальный параллелизм, ошибки задаются по case_id."""

    def __init__(self, cost: float = 0.0, fail_on=(), yields: int = 0) -> None:
        self.calls: list[str] = []
        self.in_flight = 0
        self.max_in_flight = 0
        self.cost = cost
        self.fail_on = set(fail_on)
        self.yields = yields

    async def __call__(self, case: EvalCase) -> SystemOutput:
        self.calls.append(case.case_id)
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            for _ in range(self.yields):
                await asyncio.sleep(0)
            if case.case_id in self.fail_on:
                raise RuntimeError("boom")
            return SystemOutput(
                text=f"ответ на {case.case_id}", input_tokens=100, output_tokens=20, cost_rub=self.cost
            )
        finally:
            self.in_flight -= 1


def runner(system, version=V1, **kw) -> EvalRunner:
    kw.setdefault("now", lambda: NOW)
    return EvalRunner(system, version, **kw)


def run(r: EvalRunner, cases, dataset_version="d1"):
    return asyncio.run(r.run(cases, dataset_version=dataset_version, run_id="r1"))


class FakeLedger:
    def __init__(self) -> None:
        self.entries = []

    def add(self, entry):
        self.entries.append(entry)
        return entry


@pytest.mark.unit
class TestBasics:
    def test_results_in_case_order_with_scored_output(self):
        res = run(runner(FakeSystem()), make_cases(3))
        assert [r.case_id for r in res.results] == ["c0", "c1", "c2"]
        assert res.results[1].output == "ответ на c1"
        assert res.results[1].input_tokens == 100 and res.results[1].output_tokens == 20
        assert res.run_id == "r1" and res.created_at == NOW and res.dataset_version == "d1"
        assert res.system == V1

    def test_result_order_is_case_order_not_completion_order(self):
        events = {k: asyncio.Event() for k in ("a", "b")}

        async def system(case: EvalCase) -> str:
            if case.case_id == "a":
                await events["a"].wait()
            elif case.case_id == "b":
                await events["b"].wait()
                events["a"].set()
            else:
                events["b"].set()
            return case.case_id

        cases = [EvalCase("a", "вопрос a"), EvalCase("b", "вопрос b"), EvalCase("c", "вопрос c")]
        res = run(runner(system, config=RunnerConfig(concurrency=3)), cases)
        assert [r.case_id for r in res.results] == ["a", "b", "c"]
        assert [r.output for r in res.results] == ["a", "b", "c"]

    def test_plain_string_output_is_accepted(self):
        async def system(case: EvalCase) -> str:
            return "просто строка"

        res = run(runner(system), make_cases(1))
        assert res.results[0].output == "просто строка"
        assert res.results[0].cost_rub == 0.0 and not res.results[0].error

    def test_empty_cases(self):
        res = run(runner(FakeSystem()), [])
        assert res.results == () and res.summary().num_cases == 0

    def test_duplicate_case_ids_rejected_before_any_call(self):
        system = FakeSystem()
        cases = [EvalCase("x", "один"), EvalCase("x", "два")]
        with pytest.raises(ValueError):
            run(runner(system), cases)
        assert system.calls == []

    def test_default_run_id_uses_fingerprint_and_clock(self):
        r = runner(FakeSystem())
        res = asyncio.run(r.run(make_cases(1), dataset_version="d1"))
        assert res.run_id == f"{V1.fingerprint()}-{NOW}"

    def test_latency_uses_injected_clock(self):
        ticks = iter(float(i) * 0.5 for i in range(100))
        res = run(runner(FakeSystem(), clock=lambda: next(ticks)), make_cases(1))
        assert res.results[0].latency_s == pytest.approx(0.5)


@pytest.mark.unit
class TestConcurrencyAndErrors:
    def test_concurrency_limit_is_respected_and_used(self):
        system = FakeSystem(yields=5)
        run(runner(system, config=RunnerConfig(concurrency=3)), make_cases(10))
        assert system.max_in_flight == 3
        assert len(system.calls) == 10

    def test_concurrency_one_is_sequential(self):
        system = FakeSystem(yields=3)
        run(runner(system, config=RunnerConfig(concurrency=1)), make_cases(4))
        assert system.max_in_flight == 1

    def test_error_in_one_case_does_not_break_the_run(self):
        res = run(runner(FakeSystem(fail_on={"c1"})), make_cases(3))
        bad = res.results[1]
        assert bad.error == "RuntimeError: boom"
        assert not bad.passed
        assert res.results[0].output and res.results[2].output
        s = res.summary()
        assert s.num_errors == 1 and s.num_cases == 3

    def test_cancelled_error_is_not_swallowed(self):
        async def system(case: EvalCase) -> str:
            raise asyncio.CancelledError()

        with pytest.raises(asyncio.CancelledError):
            run(runner(system), make_cases(1))

    def test_timeout_becomes_case_error(self):
        async def system(case: EvalCase) -> str:
            if case.case_id == "c0":
                await asyncio.Event().wait()  # никогда не завершится
            return "ok"

        res = run(runner(system, config=RunnerConfig(timeout_s=0.01)), make_cases(2))
        assert res.results[0].error.startswith(ERROR_TIMEOUT)
        assert res.results[1].output == "ok" and not res.results[1].error

    def test_config_validation(self):
        with pytest.raises(ValueError):
            RunnerConfig(concurrency=0)
        with pytest.raises(ValueError):
            RunnerConfig(timeout_s=0)


@pytest.mark.unit
class TestCache:
    def test_second_run_is_served_from_cache(self):
        system = FakeSystem(cost=0.5)
        r = runner(system)
        first = run(r, make_cases(3))
        assert len(system.calls) == 3 and r.last_stats.system_calls == 3
        second = run(r, make_cases(3))
        assert len(system.calls) == 3  # новых вызовов нет
        assert r.last_stats.cache_hits == 3 and r.last_stats.system_calls == 0
        assert [x.output for x in second.results] == [x.output for x in first.results]
        for x in second.results:
            assert x.cost_rub == 0.0 and x.input_tokens == 0 and x.latency_s == 0.0
            assert x.metadata["cache_hit"] is True
        assert r.last_stats.spent_rub == 0.0

    def test_cache_key_depends_on_system_version_and_input_only(self):
        a = EvalCase("a", "Какой срок возврата?", reference_answer="14 дней")
        b = EvalCase("b", "Какой срок возврата?", reference_answer="другое")
        assert cache_key(V1, a) == cache_key(V1, b)
        assert cache_key(V1, a) != cache_key(V2, a)

    def test_changed_prompt_version_does_not_reuse_old_answers(self):
        shared = InMemoryResponseCache()
        s1, s2 = FakeSystem(), FakeSystem()
        run(runner(s1, V1, cache=shared), make_cases(2))
        run(runner(s2, V2, cache=shared), make_cases(2))
        assert len(s1.calls) == 2 and len(s2.calls) == 2
        assert len(shared) == 4

    def test_same_input_different_case_id_shares_cache(self):
        system = FakeSystem()
        cases = [EvalCase("a", "Один и тот же вопрос"), EvalCase("b", "Один и тот же вопрос")]
        res = run(runner(system, config=RunnerConfig(concurrency=1)), cases)
        assert len(system.calls) == 1
        assert res.results[1].metadata["cache_hit"] is True

    def test_errors_are_not_cached(self):
        flaky = {"fail": True}

        async def system(case: EvalCase) -> str:
            if flaky["fail"]:
                raise RuntimeError("503")
            return "ok"

        cache = InMemoryResponseCache()
        r = runner(system, cache=cache)
        assert run(r, make_cases(1)).results[0].error
        assert len(cache) == 0
        flaky["fail"] = False
        assert run(r, make_cases(1)).results[0].output == "ok"

    def test_use_cache_false_always_calls_system(self):
        system = FakeSystem()
        r = runner(system, config=RunnerConfig(use_cache=False))
        run(r, make_cases(2))
        run(r, make_cases(2))
        assert len(system.calls) == 4


@pytest.mark.unit
class TestBudgetAndLedger:
    def test_budget_tracker(self):
        b = BudgetTracker(1.0)
        assert not b.exhausted
        b.charge(0.4)
        b.charge(0.6)
        assert b.spent_rub == pytest.approx(1.0) and b.exhausted
        assert not BudgetTracker(None).exhausted
        assert BudgetTracker(0.0).exhausted
        with pytest.raises(ValueError):
            BudgetTracker(-1)
        with pytest.raises(ValueError):
            b.charge(-0.1)

    def test_budget_stops_remaining_cases(self):
        system = FakeSystem(cost=0.3, yields=2)  # yields: кейсы реально ждут своей очереди у семафора
        r = runner(system, config=RunnerConfig(concurrency=1, max_cost_rub=0.5))
        res = run(r, make_cases(5))
        assert system.calls == ["c0", "c1"]  # после 0.6 >= 0.5 лимит исчерпан
        skipped = res.results[2:]
        assert all(x.error == ERROR_BUDGET and x.metadata["skipped"] for x in skipped)
        assert r.last_stats.skipped_budget == 3 and r.last_stats.system_calls == 2
        assert r.last_stats.spent_rub == pytest.approx(0.6)
        assert res.summary().num_errors == 3

    def test_zero_budget_makes_no_calls(self):
        system = FakeSystem(cost=0.3)
        res = run(runner(system, config=RunnerConfig(max_cost_rub=0.0)), make_cases(3))
        assert system.calls == [] and all(x.error == ERROR_BUDGET for x in res.results)

    def test_cache_hits_do_not_consume_budget(self):
        system = FakeSystem(cost=0.3)
        r = runner(system, config=RunnerConfig(concurrency=1, max_cost_rub=1.0))
        run(r, make_cases(3))  # потрачено 0.9
        res = run(r, make_cases(3))
        assert all(not x.error for x in res.results)
        assert r.last_stats.cache_hits == 3

    def test_ledger_gets_generation_and_cache_hit_entries(self):
        ledger = FakeLedger()
        r = runner(FakeSystem(cost=0.25), V2, ledger=ledger)
        run(r, make_cases(2))
        run(r, make_cases(2))
        gen = [e for e in ledger.entries if e.stage == STAGE_GENERATION]
        hits = [e for e in ledger.entries if e.stage == STAGE_CACHE_HIT]
        assert len(gen) == 2 and len(hits) == 2
        assert gen[0].contract_id == "eval@p2" and gen[0].model == "m-small"
        assert (gen[0].input_tokens, gen[0].output_tokens, gen[0].cost_rub) == (100, 20, 0.25)
        assert all(e.total_tokens == 0 and e.cost_rub == 0.0 for e in hits)


@pytest.mark.unit
class TestScorers:
    def test_sync_async_and_multi_scorers(self):
        def length(case: EvalCase, result: CaseResult) -> MetricScore:
            return MetricScore("length", float(len(result.output)))

        async def judge(case: EvalCase, result: CaseResult) -> MetricScore:
            await asyncio.sleep(0)
            return MetricScore("judge", 1.0, passed=True)

        def pair(case: EvalCase, result: CaseResult):
            return [MetricScore("a", 1.0), MetricScore("b", 0.0, passed=False)]

        res = run(runner(FakeSystem(), scorers=[length, judge, pair]), make_cases(1))
        r0 = res.results[0]
        assert [s.name for s in r0.scores] == ["length", "judge", "a", "b"]
        assert r0.score("length") == len("ответ на c0")
        assert not r0.passed  # метрика b провалена

    def test_scorer_failure_is_isolated(self):
        def broken(case: EvalCase, result: CaseResult) -> MetricScore:
            raise KeyError("нет эталона")

        def ok(case: EvalCase, result: CaseResult) -> MetricScore:
            return MetricScore("ok", 1.0, passed=True)

        res = run(runner(FakeSystem(), scorers=[broken, ok]), make_cases(1))
        r0 = res.results[0]
        assert r0.output == "ответ на c0"
        assert r0.score("ok") == 1.0
        assert "scorer broken" in r0.error and "KeyError" in r0.error
        assert not r0.passed

    def test_scorers_not_called_for_failed_system_call(self):
        seen = []

        def spy(case: EvalCase, result: CaseResult) -> MetricScore:
            seen.append(case.case_id)
            return MetricScore("spy", 1.0)

        run(runner(FakeSystem(fail_on={"c0"}), scorers=[spy]), make_cases(2))
        assert seen == ["c1"]

    def test_scorers_run_on_cached_outputs(self):
        def spy(case: EvalCase, result: CaseResult) -> MetricScore:
            return MetricScore("spy", 1.0)

        r = runner(FakeSystem(), scorers=[spy])
        run(r, make_cases(1))
        res = run(r, make_cases(1))
        assert res.results[0].metadata["cache_hit"] is True
        assert res.results[0].score("spy") == 1.0


@pytest.mark.unit
class TestJsonl:
    def test_roundtrip(self, tmp_path):
        def m(case: EvalCase, result: CaseResult) -> MetricScore:
            return MetricScore("m", 0.5, passed=True, reason="ок")

        res = run(runner(FakeSystem(cost=0.1, fail_on={"c1"}), scorers=[m]), make_cases(3))
        path = tmp_path / "nested" / "run.jsonl"
        save_run_jsonl(res, path)
        loaded = load_run_jsonl(path)
        assert loaded == res
        assert loaded.system.fingerprint() == V1.fingerprint()
        assert loaded.summary() == res.summary()

    def test_file_format_one_record_per_line_and_readable_cyrillic(self, tmp_path):
        res = run(runner(FakeSystem()), make_cases(2))
        path = tmp_path / "run.jsonl"
        save_run_jsonl(res, path)
        raw = path.read_text(encoding="utf-8")
        lines = raw.strip().split("\n")
        assert len(lines) == 3
        assert '"type": "run"' in lines[0] and '"num_results": 2' in lines[0]
        assert all('"type": "result"' in line for line in lines[1:])
        assert "ответ на c0" in raw  # ensure_ascii=False
        assert not (tmp_path / "run.jsonl.tmp").exists()

    def test_overwrite_replaces_previous_file(self, tmp_path):
        path = tmp_path / "run.jsonl"
        save_run_jsonl(run(runner(FakeSystem()), make_cases(3)), path)
        save_run_jsonl(run(runner(FakeSystem()), make_cases(1)), path)
        assert len(load_run_jsonl(path).results) == 1

    def test_truncated_file_is_rejected(self, tmp_path):
        path = tmp_path / "run.jsonl"
        save_run_jsonl(run(runner(FakeSystem()), make_cases(3)), path)
        lines = path.read_text(encoding="utf-8").strip().split("\n")
        path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
        with pytest.raises(ValueError):
            load_run_jsonl(path)

    def test_bad_header_and_schema_are_rejected(self, tmp_path):
        path = tmp_path / "run.jsonl"
        path.write_text('{"type": "result", "case_id": "x"}\n', encoding="utf-8")
        with pytest.raises(ValueError):
            load_run_jsonl(path)
        save_run_jsonl(run(runner(FakeSystem()), make_cases(1)), path)
        path.write_text(path.read_text(encoding="utf-8").replace('"schema_version": 1', '"schema_version": 99'),
                        encoding="utf-8")
        with pytest.raises(ValueError):
            load_run_jsonl(path)

    def test_empty_file_is_rejected(self, tmp_path):
        path = tmp_path / "empty.jsonl"
        path.write_text("", encoding="utf-8")
        with pytest.raises(ValueError):
            load_run_jsonl(path)
