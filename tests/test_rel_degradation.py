import asyncio
from types import SimpleNamespace

import pytest

from app.reliability.circuit_breaker import BreakerConfig, BreakerRegistry, breaker_key
from app.reliability.deadline import request_deadline
from app.reliability.degradation import (
    ATTEMPT_ANSWERED,
    ATTEMPT_ERROR,
    ATTEMPT_MISS,
    ATTEMPT_SKIPPED,
    ATTEMPT_TIMEOUT,
    ATTR_ATTEMPTS,
    ATTR_DEGRADED,
    ATTR_ELAPSED_S,
    ATTR_KIND,
    ATTR_LEVEL,
    ATTR_LEVEL_NAME,
    ATTR_SKIPPED,
    ATTR_STEP,
    CLASS_COMPLEX,
    CLASS_MEDIUM,
    CLASS_SIMPLE,
    KIND_CACHE,
    KIND_MODEL,
    KIND_TEMPLATE,
    LEVEL_ALT_MODEL,
    LEVEL_CACHE,
    LEVEL_LOCAL,
    LEVEL_PRIMARY,
    LEVEL_TEMPLATE,
    SKIP_CIRCUIT_OPEN,
    SKIP_CLASS,
    SKIP_FILTER_ERROR,
    SKIP_NO_TIME,
    SKIP_PERSONAL_DATA,
    DegradationLadder,
    LadderAnswer,
    LadderExhausted,
    LadderRequest,
    Step,
    StepOutput,
    analyze_ladder,
    cache_step,
    model_step,
    slo_outcome,
    step_timeout_s,
    template_step,
)
from app.reliability.faults import Always, ByCall, Empty, Error, FakeProvider, Hang, rate_limited, server_error
from app.reliability.slo import OUTCOME_DEGRADED, OUTCOME_ERROR, OUTCOME_OK
from app.reliability.vtime import now, run_virtual

TEMPLATES = {CLASS_SIMPLE: "Сервис временно недоступен, попробуйте позже", CLASS_COMPLEX: "Передаю обращение оператору"}
DEFAULT_TEMPLATE = "Не могу ответить сейчас"


async def _noop(request, timeout_s):
    return StepOutput("ok")


def plain(name="m", kind=KIND_MODEL, level=0, **kw):
    kw.setdefault("min_s", 0.5 if kind == KIND_MODEL else 0.0)
    return Step(name, kind, level, _noop, **kw)


def tmpl():
    return template_step(TEMPLATES, DEFAULT_TEMPLATE, notice="Честный отказ")


class FakeCache:
    def __init__(self, status="miss", value="из кэша", age_s=120.0):
        self.status, self.value, self.age_s = status, value, age_s
        self.calls = []

    def lookup(self, query, ctx, *, max_stale_s=0.0):
        self.calls.append((query, ctx, max_stale_s))
        return SimpleNamespace(status=self.status, value=self.value, age_s=self.age_s)


class StubBreaker:
    def __init__(self, peek=True, permit="permit"):
        self._peek, self._permit = peek, permit
        self.log = []

    def peek(self):
        return self._peek

    def acquire(self):
        return self._permit

    def release(self, permit):
        self.log.append(("release", permit))

    def record_success(self, permit=None, duration_s=None):
        self.log.append(("success", permit))

    def record_failure(self, permit=None, duration_s=None, reason="error"):
        self.log.append(("failure", permit))


class StubRegistry:
    def __init__(self, **breakers):
        self.breakers = breakers

    def get(self, key):
        return self.breakers[key]


def build(primary=None, alt=None, local=None, cache=None, **ladder_kw):
    """Лестница: основная (облако A) -> другой провайдер (облако B) -> локальная -> кэш -> шаблон."""
    p = FakeProvider(primary, name="cloud-a", model="strong", response="ОСНОВНОЙ")
    a = FakeProvider(alt, name="cloud-b", model="mid", response="ДРУГОЙ ПРОВАЙДЕР")
    loc = FakeProvider(local, name="local", model="small", response="ЛОКАЛЬНЫЙ")
    cache = cache if cache is not None else FakeCache()
    steps = [
        model_step(p, name="primary", level=LEVEL_PRIMARY, breaker_key=breaker_key("cloud-a", "strong"),
                   domains={"zone-a"}),
        model_step(a, name="alt", level=LEVEL_ALT_MODEL, breaker_key=breaker_key("cloud-b", "mid"),
                   domains={"zone-a"}, notice="Отвечает резервная модель"),
        model_step(loc, name="local", level=LEVEL_LOCAL, breaker_key=breaker_key("local", "small"),
                   classes={CLASS_SIMPLE, CLASS_MEDIUM}, personal_data_ok=True, domains={"on-prem"},
                   notice="Отвечает упрощённая модель"),
        cache_step(cache, lambda r: ("ctx", r.tenant), notice="Ответ из кэша"),
        tmpl(),
    ]
    ladder_kw.setdefault("remaining", lambda: None)
    return DegradationLadder(steps, **ladder_kw), SimpleNamespace(primary=p, alt=a, local=loc, cache=cache)


def run(ladder, request=None, *, total_s=None):
    request = request or LadderRequest("Где мой возврат?")

    async def scenario():
        if total_s is None:
            return await ladder.answer(request)
        with request_deadline(total_s, clock=now):
            return await ladder.answer(request)

    return run_virtual(scenario)


# --------------------------------------------------------------------------------------------------
# Step
# --------------------------------------------------------------------------------------------------


@pytest.mark.unit
class TestStep:
    @pytest.mark.parametrize(
        "kw",
        [
            dict(name=""),
            dict(kind="database"),
            dict(level=-1),
            dict(level=True),
            dict(min_s=-0.1),
            dict(cap_s=0),
            dict(min_s=0.0),  # модельная ступень без минимума времени
            dict(classes=set()),
            dict(classes={"urgent"}),
        ],
    )
    def test_invalid_step_rejected(self, kw):
        base = dict(name="m", kind=KIND_MODEL, level=0, run=_noop, min_s=0.5)
        base.update(kw)
        with pytest.raises(ValueError):
            Step(**base)

    def test_cache_step_may_have_zero_min_s(self):
        assert plain("c", KIND_CACHE, 3).min_s == 0.0

    def test_collections_become_frozenset(self):
        step = plain(classes={CLASS_SIMPLE}, domains=["zone-a", "zone-a"])
        assert step.classes == frozenset({CLASS_SIMPLE})
        assert isinstance(step.classes, frozenset)
        assert step.domains == frozenset({"zone-a"})
        assert plain().domains == frozenset()

    def test_applies_to(self):
        step = plain(classes={CLASS_SIMPLE})
        assert step.applies_to(LadderRequest("q", CLASS_SIMPLE)) is None
        assert step.applies_to(LadderRequest("q", CLASS_COMPLEX)) == SKIP_CLASS

    def test_personal_data_blocked_unless_allowed(self):
        req = LadderRequest("q", CLASS_SIMPLE, personal_data=True)
        assert plain().applies_to(req) == SKIP_PERSONAL_DATA
        assert plain(personal_data_ok=True).applies_to(req) is None
        assert plain().applies_to(LadderRequest("q")) is None

    def test_class_reason_comes_first(self):
        step = plain(classes={CLASS_SIMPLE})
        req = LadderRequest("q", CLASS_COMPLEX, personal_data=True)
        assert step.applies_to(req) == SKIP_CLASS


# --------------------------------------------------------------------------------------------------
# step_timeout_s
# --------------------------------------------------------------------------------------------------


@pytest.mark.unit
class TestStepTimeout:
    def test_no_deadline_returns_cap(self):
        assert step_timeout_s(None, 2) is None
        assert step_timeout_s(None, 2, cap_s=3.0) == 3.0

    def test_share_when_models_left(self):
        assert step_timeout_s(10.0, 2) == pytest.approx(5.0)
        assert step_timeout_s(10.0, 1, share=0.25) == pytest.approx(2.5)

    def test_last_model_gets_everything(self):
        assert step_timeout_s(10.0, 0) == pytest.approx(10.0)

    def test_reserve_subtracted_before_share(self):
        assert step_timeout_s(10.0, 1, reserve_s=2.0) == pytest.approx(4.0)
        assert step_timeout_s(10.0, 0, reserve_s=2.0) == pytest.approx(8.0)

    def test_cap_limits(self):
        assert step_timeout_s(10.0, 0, cap_s=3.0) == pytest.approx(3.0)
        assert step_timeout_s(2.0, 0, cap_s=3.0) == pytest.approx(2.0)

    def test_never_negative(self):
        assert step_timeout_s(0.0, 1) == 0.0
        assert step_timeout_s(1.0, 0, reserve_s=5.0) == 0.0

    @pytest.mark.parametrize("kw", [dict(share=0.0), dict(share=1.5), dict(reserve_s=-1.0)])
    def test_bad_args(self, kw):
        with pytest.raises(ValueError):
            step_timeout_s(5.0, 1, **kw)


# --------------------------------------------------------------------------------------------------
# Сборка лестницы
# --------------------------------------------------------------------------------------------------


@pytest.mark.unit
class TestLadderConstruction:
    def test_valid(self):
        ladder, _ = build()
        assert [s.name for s in ladder.steps] == ["primary", "alt", "local", "cache", "template"]
        assert isinstance(ladder.steps, tuple)

    def test_empty_rejected(self):
        with pytest.raises(ValueError):
            DegradationLadder([])

    def test_duplicate_names_rejected(self):
        with pytest.raises(ValueError):
            DegradationLadder([plain("a"), plain("a", level=1), tmpl()])

    def test_first_must_be_level_zero(self):
        with pytest.raises(ValueError):
            DegradationLadder([plain("a", level=1), tmpl()])

    def test_levels_must_not_decrease(self):
        with pytest.raises(ValueError):
            DegradationLadder([plain("a"), plain("b", level=2), plain("c", level=1), tmpl()])

    def test_last_must_be_template(self):
        with pytest.raises(ValueError):
            DegradationLadder([plain("a"), plain("b", KIND_CACHE, 3)])

    def test_last_must_accept_any_request(self):
        bad_class = Step("t", KIND_TEMPLATE, 4, _noop, personal_data_ok=True, classes={CLASS_SIMPLE}, min_s=0.0)
        bad_pd = Step("t", KIND_TEMPLATE, 4, _noop, personal_data_ok=False, min_s=0.0)
        for last in (bad_class, bad_pd):
            with pytest.raises(ValueError):
                DegradationLadder([plain("a"), last])

    def test_bad_share_or_reserve(self):
        with pytest.raises(ValueError):
            DegradationLadder([plain("a"), tmpl()], share=0.0)
        with pytest.raises(ValueError):
            DegradationLadder([plain("a"), tmpl()], reserve_s=-1.0)

    def test_inserted_returns_new_ladder(self):
        ladder, _ = build()
        local2 = plain("local2", level=LEVEL_LOCAL)
        new = ladder.inserted(local2, before="cache")
        assert [s.name for s in new.steps] == ["primary", "alt", "local", "local2", "cache", "template"]
        assert len(ladder.steps) == 5
        with pytest.raises(ValueError):
            ladder.inserted(local2, before="nope")


# --------------------------------------------------------------------------------------------------
# plan
# --------------------------------------------------------------------------------------------------


@pytest.mark.unit
class TestPlan:
    def test_everything_allowed(self):
        ladder, _ = build()
        entries = ladder.plan(LadderRequest("q"))
        assert [e.step.name for e in entries] == ["primary", "alt", "local", "cache", "template"]
        assert all(e.skip is None for e in entries)

    def test_class_and_personal_data_skips(self):
        ladder, _ = build()
        complex_plan = {e.step.name: e.skip for e in ladder.plan(LadderRequest("q", CLASS_COMPLEX))}
        assert complex_plan["local"] == SKIP_CLASS
        assert complex_plan["primary"] is None
        pd_plan = {e.step.name: e.skip for e in ladder.plan(LadderRequest("q", personal_data=True))}
        assert pd_plan["primary"] == SKIP_PERSONAL_DATA
        assert pd_plan["alt"] == SKIP_PERSONAL_DATA
        assert pd_plan["cache"] == SKIP_PERSONAL_DATA
        assert pd_plan["local"] is None
        assert pd_plan["template"] is None

    def test_filter_skips_with_reason(self):
        ladder, _ = build()
        ladder.add_filter(lambda step, req: "low_quality" if step.name == "local" else None)
        plan = {e.step.name: e.skip for e in ladder.plan(LadderRequest("q"))}
        assert plan["local"] == "low_quality"
        assert plan["alt"] is None

    def test_first_filter_wins_and_empty_string_allows(self):
        ladder, _ = build(filters=[lambda s, r: "", lambda s, r: "first" if s.name == "alt" else None,
                                   lambda s, r: "second" if s.name == "alt" else None])
        plan = {e.step.name: e.skip for e in ladder.plan(LadderRequest("q"))}
        assert plan["alt"] == "first"
        assert plan["primary"] is None

    def test_filters_not_run_for_statically_skipped_steps(self):
        seen = []
        ladder, _ = build(filters=[lambda s, r: seen.append(s.name)])
        ladder.plan(LadderRequest("q", CLASS_COMPLEX))
        assert "local" not in seen

    def test_broken_filter_skips_step_safely(self):
        def broken(step, req):
            raise RuntimeError("матрица не загрузилась")

        ladder, _ = build(filters=[broken])
        plan = {e.step.name: e.skip for e in ladder.plan(LadderRequest("q"))}
        assert plan["primary"] == SKIP_FILTER_ERROR
        assert plan["template"] is None

    def test_open_breaker_skips(self):
        ladder, _ = build(breakers=StubRegistry(**{
            "cloud-a:strong": StubBreaker(peek=False),
            "cloud-b:mid": StubBreaker(),
            "local:small": StubBreaker(),
        }))
        plan = {e.step.name: e.skip for e in ladder.plan(LadderRequest("q"))}
        assert plan["primary"] == SKIP_CIRCUIT_OPEN
        assert plan["alt"] is None

    def test_peek_failure_keeps_step_allowed(self):
        class Broken(StubBreaker):
            def peek(self):
                raise RuntimeError("мониторинг упал")

        reg = StubRegistry(**{"cloud-a:strong": Broken(), "cloud-b:mid": StubBreaker(), "local:small": StubBreaker()})
        ladder, _ = build(breakers=reg)
        assert ladder.plan(LadderRequest("q"))[0].skip is None

    def test_last_step_protected_from_filters(self):
        ladder, _ = build(filters=[lambda s, r: "no"])
        plan = ladder.plan(LadderRequest("q"))
        assert plan[-1].step.name == "template" and plan[-1].skip is None
        assert all(e.skip == "no" for e in plan[:-1])

    def test_plan_has_no_side_effects(self):
        ladder, parts = build(breakers=BreakerRegistry(clock=now))
        ladder.plan(LadderRequest("q"))
        assert parts.primary.call_count == 0 and parts.cache.calls == []


# --------------------------------------------------------------------------------------------------
# answer: проход по лестнице
# --------------------------------------------------------------------------------------------------


@pytest.mark.unit
class TestAnswer:
    def test_primary_answers(self):
        ladder, parts = build()
        ans = run(ladder)
        assert isinstance(ans, LadderAnswer)
        assert (ans.text, ans.step, ans.kind, ans.level) == ("ОСНОВНОЙ", "primary", KIND_MODEL, LEVEL_PRIMARY)
        assert not ans.degraded and ans.notice == "" and ans.level_name == "primary"
        assert [a.outcome for a in ans.attempts] == [ATTEMPT_ANSWERED]
        assert parts.alt.call_count == 0

    def test_error_moves_down_the_ladder(self):
        ladder, parts = build(primary=server_error())
        ans = run(ladder)
        assert (ans.step, ans.level, ans.degraded) == ("alt", LEVEL_ALT_MODEL, True)
        assert ans.notice == "Отвечает резервная модель"
        first = ans.attempts[0]
        assert (first.step, first.outcome, first.code) == ("primary", ATTEMPT_ERROR, "ProviderFault")
        assert ans.attempts[1].outcome == ATTEMPT_ANSWERED

    def test_correlated_failure_reaches_local_model(self):
        ladder, parts = build(primary=server_error(), alt=server_error())
        ans = run(ladder)
        assert (ans.step, ans.level, ans.text) == ("local", LEVEL_LOCAL, "ЛОКАЛЬНЫЙ")

    def test_complex_request_skips_small_model_and_gets_cache(self):
        cache = FakeCache("hit", value="Тариф «Базовый»: 990 руб.", age_s=300.0)
        ladder, parts = build(primary=server_error(), alt=server_error(), cache=cache)
        ans = run(ladder, LadderRequest("Сравни тарифы", CLASS_COMPLEX))
        assert (ans.step, ans.kind, ans.level) == ("cache", KIND_CACHE, LEVEL_CACHE)
        assert ans.age_s == 300.0 and ans.text.startswith("Тариф")
        assert parts.local.call_count == 0
        codes = {a.step: a.code for a in ans.attempts if a.outcome == ATTEMPT_SKIPPED}
        assert codes == {"local": SKIP_CLASS}

    def test_stale_cache_accepted_and_passes_max_stale(self):
        cache = FakeCache("stale", value="старый ответ", age_s=7200.0)
        ladder, _ = build(primary=server_error(), alt=server_error(), local=server_error(), cache=cache)
        ans = run(ladder, LadderRequest("q", tenant="acme"))
        assert ans.step == "cache" and ans.age_s == 7200.0
        query, ctx, max_stale = cache.calls[0]
        assert query == "q" and ctx == ("ctx", "acme") and max_stale == 6 * 3600.0

    def test_cache_miss_falls_to_template(self):
        ladder, _ = build(primary=server_error(), alt=server_error(), local=server_error())
        ans = run(ladder, LadderRequest("q", CLASS_SIMPLE))
        assert (ans.step, ans.kind, ans.level) == ("template", KIND_TEMPLATE, LEVEL_TEMPLATE)
        assert ans.text == TEMPLATES[CLASS_SIMPLE] and ans.notice == "Честный отказ"
        outcomes = [(a.step, a.outcome) for a in ans.attempts]
        assert ("cache", ATTEMPT_MISS) in outcomes

    def test_template_default_text_for_unlisted_class(self):
        ladder, _ = build(primary=server_error(), alt=server_error(), local=server_error())
        ans = run(ladder, LadderRequest("q", CLASS_MEDIUM))
        assert ans.step == "template" and ans.text == DEFAULT_TEMPLATE

    def test_personal_data_never_reaches_cloud(self):
        ladder, parts = build(primary=server_error())
        ans = run(ladder, LadderRequest("Мой договор 123", CLASS_SIMPLE, personal_data=True))
        assert ans.step == "local"
        assert parts.primary.call_count == 0 and parts.alt.call_count == 0 and parts.cache.calls == []

    def test_personal_data_goes_to_honest_refusal_when_local_down(self):
        ladder, parts = build(local=server_error())
        ans = run(ladder, LadderRequest("Мой договор 123", CLASS_COMPLEX, personal_data=True))
        assert ans.step == "template"
        assert parts.primary.call_count == 0 and parts.alt.call_count == 0

    def test_empty_model_answer_is_a_miss(self):
        ladder, _ = build(primary=Empty())
        ans = run(ladder)
        assert ans.step == "alt"
        assert (ans.attempts[0].outcome, ans.attempts[0].code) == (ATTEMPT_MISS, "")

    def test_custom_filter_applied_in_answer(self):
        ladder, parts = build(filters=[lambda s, r: "not_allowed" if s.name == "primary" else None])
        ans = run(ladder)
        assert ans.step == "alt" and parts.primary.call_count == 0
        assert ans.attempts[0].outcome == ATTEMPT_SKIPPED and ans.attempts[0].code == "not_allowed"

    def test_last_step_failure_raises_exhausted(self):
        async def broken(request, timeout_s):
            return None

        last = Step("template", KIND_TEMPLATE, 4, broken, personal_data_ok=True, min_s=0.0)
        async def failing(request, timeout_s):
            raise RuntimeError("упала")

        ladder = DegradationLadder([Step("a", KIND_MODEL, 0, failing, min_s=0.5), last], remaining=lambda: None)
        with pytest.raises(LadderExhausted) as info:
            run(ladder)
        assert [a.outcome for a in info.value.attempts] == [ATTEMPT_ERROR, ATTEMPT_MISS]

    def test_cancellation_propagates(self):
        async def scenario():
            ladder, _ = build(primary=Hang())
            task = asyncio.ensure_future(ladder.answer(LadderRequest("q")))
            await asyncio.sleep(1)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        run_virtual(scenario)


# --------------------------------------------------------------------------------------------------
# Время
# --------------------------------------------------------------------------------------------------


@pytest.mark.unit
class TestDeadline:
    def test_hang_is_cut_by_share_of_deadline(self):
        ladder, parts = build(primary=Hang(), remaining=None)
        ans = run(ladder, total_s=10.0)
        assert ans.step == "alt"
        first = ans.attempts[0]
        assert (first.step, first.outcome) == ("primary", ATTEMPT_TIMEOUT)
        assert first.elapsed_s == pytest.approx(5.0)
        assert ans.elapsed_s == pytest.approx(5.0)

    def test_two_hangs_share_deadline(self):
        ladder, _ = build(primary=Hang(), alt=Hang(), remaining=None)
        ans = run(ladder, total_s=8.0)
        # основная: 8*0.5 = 4 с; остаток 4 -> другая: 4*0.5 = 2 с; остаток 2 -> локальная получает всё
        assert ans.step == "local"
        assert [round(a.elapsed_s, 3) for a in ans.attempts[:2]] == [4.0, 2.0]
        assert ans.elapsed_s == pytest.approx(6.0)

    def test_cap_limits_step_without_deadline(self):
        p = FakeProvider(Hang(), name="cloud-a", model="strong")
        steps = [model_step(p, name="primary", level=0, cap_s=2.0), tmpl()]
        ladder = DegradationLadder(steps, remaining=lambda: None)
        ans = run(ladder)
        assert ans.step == "template"
        assert ans.attempts[0].outcome == ATTEMPT_TIMEOUT and ans.attempts[0].elapsed_s == pytest.approx(2.0)

    def test_not_enough_time_skips_models_but_cache_and_template_still_work(self):
        cache = FakeCache("hit", value="кэш")
        ladder, parts = build(cache=cache, remaining=None)
        ans = run(ladder, total_s=0.3)
        assert ans.step == "cache"
        skipped = {a.step: a.code for a in ans.attempts if a.outcome == ATTEMPT_SKIPPED}
        assert skipped == {"primary": SKIP_NO_TIME, "alt": SKIP_NO_TIME, "local": SKIP_NO_TIME}
        assert parts.primary.call_count == 0

    def test_template_answers_even_with_zero_time(self):
        ladder, _ = build(remaining=lambda: 0.0)
        ans = run(ladder)
        assert ans.step == "template"

    def test_reserve_leaves_time_for_cheap_steps(self):
        ladder, parts = build(primary=Hang(), alt=Hang(), local=Hang(), remaining=None, reserve_s=1.0)
        ans = run(ladder, total_s=6.0)
        # основная: (6-1)*0.5 = 2.5; остаток 3.5 -> другая (3.5-1)*0.5 = 1.25; остаток 2.25 -> локальная 2.25-1 = 1.25
        assert [round(a.elapsed_s, 3) for a in ans.attempts[:3]] == [2.5, 1.25, 1.25]
        assert ans.step == "template"
        assert ans.elapsed_s == pytest.approx(5.0)

    def test_default_remaining_reads_request_deadline(self):
        p = FakeProvider(Hang(), name="cloud-a", model="strong")
        steps = [model_step(p, name="primary", level=0), model_step(
            FakeProvider(name="b"), name="alt", level=1), tmpl()]
        ladder = DegradationLadder(steps)
        ans = run(ladder, total_s=4.0)
        assert ans.step == "alt" and ans.attempts[0].elapsed_s == pytest.approx(2.0)

    def test_custom_clock_used_for_elapsed(self):
        ticks = iter(range(0, 100))
        ladder, _ = build(clock=lambda: float(next(ticks)))
        ans = run(ladder)
        assert ans.elapsed_s > 0


# --------------------------------------------------------------------------------------------------
# Связка с breaker'ами
# --------------------------------------------------------------------------------------------------


@pytest.mark.unit
class TestBreakers:
    def test_success_failure_and_miss_reported(self):
        a, b, loc = StubBreaker(permit="pa"), StubBreaker(permit="pb"), StubBreaker(permit="pl")
        reg = StubRegistry(**{"cloud-a:strong": a, "cloud-b:mid": b, "local:small": loc})
        ladder, _ = build(primary=server_error(), alt=Empty(), breakers=reg)
        ans = run(ladder)
        assert ans.step == "local"
        assert a.log == [("failure", "pa")]
        assert b.log == [("release", "pb")]
        assert loc.log == [("success", "pl")]

    def test_rate_limit_is_not_a_breaker_failure(self):
        a = StubBreaker(permit="pa")
        reg = StubRegistry(**{"cloud-a:strong": a, "cloud-b:mid": StubBreaker(), "local:small": StubBreaker()})
        ladder, _ = build(primary=rate_limited(), breakers=reg)
        run(ladder)
        assert a.log == [("release", "pa")]

    def test_timeout_counts_as_failure(self):
        a = StubBreaker(permit="pa")
        reg = StubRegistry(**{"cloud-a:strong": a, "cloud-b:mid": StubBreaker(), "local:small": StubBreaker()})
        ladder, _ = build(primary=Hang(), breakers=reg, remaining=None)
        run(ladder, total_s=4.0)
        assert a.log == [("failure", "pa")]

    def test_cancellation_releases_permit(self):
        a = StubBreaker(permit="pa")
        reg = StubRegistry(**{"cloud-a:strong": a, "cloud-b:mid": StubBreaker(), "local:small": StubBreaker()})

        async def scenario():
            ladder, _ = build(primary=Hang(), breakers=reg)
            task = asyncio.ensure_future(ladder.answer(LadderRequest("q")))
            await asyncio.sleep(1)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        run_virtual(scenario)
        assert a.log == [("release", "pa")]

    def test_no_permit_means_skip(self):
        a = StubBreaker(peek=True, permit=None)
        reg = StubRegistry(**{"cloud-a:strong": a, "cloud-b:mid": StubBreaker(), "local:small": StubBreaker()})
        ladder, parts = build(breakers=reg)
        ans = run(ladder)
        assert ans.step == "alt" and parts.primary.call_count == 0
        assert (ans.attempts[0].outcome, ans.attempts[0].code) == (ATTEMPT_SKIPPED, SKIP_CIRCUIT_OPEN)

    def test_broken_breaker_recording_does_not_lose_answer(self):
        class Broken(StubBreaker):
            def record_success(self, permit=None, duration_s=None):
                raise RuntimeError("метрики недоступны")

        reg = StubRegistry(**{"cloud-a:strong": Broken(), "cloud-b:mid": StubBreaker(), "local:small": StubBreaker()})
        ladder, _ = build(breakers=reg)
        assert run(ladder).step == "primary"

    def test_real_registry_opens_and_ladder_skips_dead_provider(self):
        reg = BreakerRegistry(BreakerConfig(window_s=60, window_max_calls=20, min_calls=2,
                                            failure_rate_threshold=0.5, open_for_s=30, half_open_probes=1),
                              clock=now)
        ladder, parts = build(primary=Always(Error(status=500)), breakers=reg)

        async def scenario():
            answers = [await ladder.answer(LadderRequest("q")) for _ in range(4)]
            return answers, reg.open_keys()

        answers, open_keys = run_virtual(scenario)
        assert all(a.step == "alt" for a in answers)
        assert parts.primary.call_count == 2          # после двух отказов breaker разомкнулся
        assert open_keys == ["cloud-a:strong"]
        assert answers[2].attempts[0].code == SKIP_CIRCUIT_OPEN
        assert answers[2].attempts[0].elapsed_s == 0.0

    def test_real_registry_recovers_after_open_period(self):
        reg = BreakerRegistry(BreakerConfig(window_s=60, window_max_calls=20, min_calls=2, open_for_s=30,
                                            half_open_probes=1), clock=now)
        ladder, parts = build(primary=ByCall.sequence([Error(status=500)] * 2), breakers=reg)

        async def scenario():
            for _ in range(3):
                await ladder.answer(LadderRequest("q"))
            await asyncio.sleep(31)
            return await ladder.answer(LadderRequest("q")), reg.open_keys()

        ans, open_keys = run_virtual(scenario)
        assert ans.step == "primary"          # пробный запрос ушёл на основную модель и удался
        assert parts.primary.call_count == 3
        assert open_keys == []


# --------------------------------------------------------------------------------------------------
# Фабрики ступеней
# --------------------------------------------------------------------------------------------------


@pytest.mark.unit
class TestFactories:
    def test_model_step_fields(self):
        p = FakeProvider(name="cloud-a", model="strong", response="привет")
        step = model_step(p, name="primary", level=1, breaker_key="cloud-a:strong", classes=["simple"],
                          personal_data_ok=True, domains=["z"], notice="n", cap_s=3.0)
        assert (step.kind, step.level, step.breaker_key, step.notice, step.cap_s) == (KIND_MODEL, 1, "cloud-a:strong", "n", 3.0)
        assert step.classes == frozenset({"simple"}) and step.domains == frozenset({"z"})
        assert step.personal_data_ok and step.min_s > 0

    def test_model_step_run_returns_text_and_respects_max_tokens(self):
        p = FakeProvider(name="a", model="m", response="один два три четыре")
        step = model_step(p, name="x", level=0, max_tokens=2)
        out = run_virtual(lambda: step.run(LadderRequest("q"), 5.0))
        assert isinstance(out, StepOutput) and out.text and out.age_s is None
        assert p.calls[0].prompt == "q"
        assert len(out.text.split()) <= 2 or len(out.text) < len("один два три четыре")

    def test_model_step_empty_text_is_none(self):
        p = FakeProvider(name="a", model="m", response="   ")
        step = model_step(p, name="x", level=0)
        assert run_virtual(lambda: step.run(LadderRequest("q"), 5.0)) is None

    def test_model_step_does_not_swallow_errors(self):
        step = model_step(FakeProvider(server_error()), name="x", level=0)
        with pytest.raises(Exception):
            run_virtual(lambda: step.run(LadderRequest("q"), 5.0))

    def test_cache_step_fields_and_hit(self):
        cache = FakeCache("hit", value=42, age_s=5.0)
        step = cache_step(cache, lambda r: "ctx", render=lambda v: f"значение {v}", max_stale_s=60.0)
        assert (step.kind, step.level, step.min_s, step.personal_data_ok, step.breaker_key) == (KIND_CACHE, LEVEL_CACHE, 0.0, False, None)
        out = run_virtual(lambda: step.run(LadderRequest("q"), None))
        assert out == StepOutput("значение 42", age_s=5.0)
        assert cache.calls == [("q", "ctx", 60.0)]

    @pytest.mark.parametrize("status", ["miss", "bypass"])
    def test_cache_step_miss_and_bypass_give_none(self, status):
        step = cache_step(FakeCache(status), lambda r: "ctx")
        assert run_virtual(lambda: step.run(LadderRequest("q"), None)) is None

    def test_template_step(self):
        step = template_step(TEMPLATES, DEFAULT_TEMPLATE, notice="n")
        assert (step.kind, step.level, step.classes, step.personal_data_ok, step.min_s) == (KIND_TEMPLATE, LEVEL_TEMPLATE, None, True, 0.0)
        assert run_virtual(lambda: step.run(LadderRequest("q", CLASS_COMPLEX), None)).text == TEMPLATES[CLASS_COMPLEX]
        assert run_virtual(lambda: step.run(LadderRequest("q", CLASS_MEDIUM), None)).text == DEFAULT_TEMPLATE


# --------------------------------------------------------------------------------------------------
# Пометки для API и tracing, SLO
# --------------------------------------------------------------------------------------------------


def answer_of(level, kind=KIND_MODEL, attempts=()):
    return LadderAnswer("t", "s", kind, level, attempts)


@pytest.mark.unit
class TestReporting:
    def test_to_attributes(self):
        ladder, _ = build(primary=server_error(), alt=server_error(), local=server_error())
        ans = run(ladder, LadderRequest("q", CLASS_COMPLEX))
        attrs = ans.to_attributes()
        assert attrs[ATTR_STEP] == "template" and attrs[ATTR_KIND] == KIND_TEMPLATE
        assert attrs[ATTR_LEVEL] == LEVEL_TEMPLATE and attrs[ATTR_LEVEL_NAME] == "template"
        assert attrs[ATTR_DEGRADED] is True
        assert attrs[ATTR_ATTEMPTS] == 5 and attrs[ATTR_SKIPPED] == 1   # local пропущена по классу
        assert attrs[ATTR_ELAPSED_S] == round(ans.elapsed_s, 4)

    def test_attributes_for_primary(self):
        attrs = run(build()[0]).to_attributes()
        assert attrs[ATTR_DEGRADED] is False and attrs[ATTR_LEVEL] == 0 and attrs[ATTR_SKIPPED] == 0

    def test_unknown_level_name(self):
        assert answer_of(7).level_name == "level_7"

    def test_slo_outcomes(self):
        assert slo_outcome(answer_of(0)) == OUTCOME_OK
        assert slo_outcome(answer_of(1)) == OUTCOME_DEGRADED
        assert slo_outcome(answer_of(2)) == OUTCOME_DEGRADED
        assert slo_outcome(answer_of(3, KIND_CACHE)) == OUTCOME_DEGRADED
        assert slo_outcome(answer_of(4, KIND_TEMPLATE)) == OUTCOME_ERROR

    def test_template_counting_configurable(self):
        assert slo_outcome(answer_of(4, KIND_TEMPLATE), template_counts_as=OUTCOME_DEGRADED) == OUTCOME_DEGRADED
        with pytest.raises(ValueError):
            slo_outcome(answer_of(4, KIND_TEMPLATE), template_counts_as="whatever")


# --------------------------------------------------------------------------------------------------
# analyze_ladder
# --------------------------------------------------------------------------------------------------


@pytest.mark.unit
class TestAnalyze:
    def test_no_failures(self):
        ladder, _ = build()
        report = analyze_ladder(ladder.steps)
        assert report.failed_domains == ()
        assert report.coverage[(CLASS_SIMPLE, False)] == ("primary", "alt", "local", "cache")
        assert report.coverage[(CLASS_COMPLEX, False)] == ("primary", "alt", "cache")
        assert report.coverage[(CLASS_SIMPLE, True)] == ("local",)
        assert report.coverage[(CLASS_COMPLEX, True)] == ()
        assert report.refusal_only == ((CLASS_COMPLEX, True),)

    def test_key_order(self):
        ladder, _ = build()
        keys = list(analyze_ladder(ladder.steps).coverage)
        assert keys == [(c, pd) for c in (CLASS_SIMPLE, CLASS_MEDIUM, CLASS_COMPLEX) for pd in (False, True)]

    def test_zone_failure_removes_both_clouds(self):
        ladder, _ = build()
        report = analyze_ladder(ladder.steps, failed_domains=["zone-a"])
        assert report.coverage[(CLASS_SIMPLE, False)] == ("local", "cache")
        assert report.coverage[(CLASS_COMPLEX, False)] == ("cache",)
        assert report.refusal_only == ((CLASS_COMPLEX, True),)

    def test_all_domains_failed(self):
        ladder, _ = build()
        report = analyze_ladder(ladder.steps, failed_domains={"zone-a", "on-prem"})
        assert report.failed_domains == ("on-prem", "zone-a")
        assert report.coverage[(CLASS_SIMPLE, False)] == ("cache",)
        assert (CLASS_SIMPLE, True) in report.refusal_only

    def test_shared_domains(self):
        ladder, _ = build()
        report = analyze_ladder(ladder.steps)
        assert dict(report.shared_domains) == {"zone-a": ("primary", "alt")}

    def test_classes_argument(self):
        ladder, _ = build()
        report = analyze_ladder(ladder.steps, classes=[CLASS_COMPLEX])
        assert list(report.coverage) == [(CLASS_COMPLEX, False), (CLASS_COMPLEX, True)]

    def test_dependent_cache_domain(self):
        steps = [plain("a", domains={"x"}), plain("b", KIND_CACHE, 3, domains={"x"}), tmpl()]
        report = analyze_ladder(steps, failed_domains=["x"])
        assert all(v == () for v in report.coverage.values())
        assert report.shared_domains == {"x": ("a", "b")}
