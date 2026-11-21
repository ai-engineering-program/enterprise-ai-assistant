import copy
import logging
from pathlib import Path

import pytest

from app.routing.fallback import (
    ACTION_BIGGER_CONTEXT,
    ACTION_FALLBACK,
    ACTION_RETRY,
    ACTION_STOP,
    ALERT_MIN_REQUESTS,
    DEFAULT_FALLBACKS_PATH,
    DEGRADED_NOTICE,
    KIND_CONNECTION,
    KIND_CONTENT_POLICY,
    KIND_CONTEXT_LENGTH,
    KIND_INSUFFICIENT_BALANCE,
    KIND_TIMEOUT,
    MAX_CHAIN_LENGTH,
    ContextSpec,
    FallbackBook,
    FallbackChain,
    FallbackError,
    FallbackStats,
    ModelFacts,
    ProviderError,
    attach_fallback,
    attempt_timeout_s,
    call_with_fallback,
    check_consistency,
    classify_error,
    exhausted_action,
    facts_from_raw,
    fallbacks_from_dict,
    load_fallbacks,
    make_admit,
    pick_bigger_context,
)
from app.routing.latency_guard import DeadlineExceeded
from app.routing.router import (
    ROUTER_ERROR_REASON,
    SAFE_MODEL,
    RouteDecision,
    RouteRequest,
    Router,
    route_safely,
)

ROUTING_DIR = Path(__file__).resolve().parent.parent / "app" / "routing"


def err(status=None, kind=None, retry_after_s=None):
    return ProviderError("boom", status=status, kind=kind, retry_after_s=retry_after_s)


# ---------------------------------------------------------------- задание 1

@pytest.mark.unit
class TestClassifyError:
    @pytest.mark.parametrize("status", [500, 502, 503, 504, 529])
    def test_server_errors_switch_model(self, status):
        verdict = classify_error(err(status=status))
        assert (verdict.action, verdict.code) == (ACTION_FALLBACK, "server_error")

    def test_connection_and_timeout_kinds(self):
        assert classify_error(err(kind=KIND_CONNECTION)).action == ACTION_FALLBACK
        assert classify_error(err(kind=KIND_CONNECTION)).code == "connection"
        assert classify_error(err(kind=KIND_TIMEOUT)).code == "timeout"
        assert classify_error(err(status=408)).code == "timeout"

    def test_builtin_exceptions(self):
        assert classify_error(TimeoutError()) == classify_error(err(kind=KIND_TIMEOUT))
        assert classify_error(ConnectionResetError()).code == "connection"
        assert classify_error(ConnectionRefusedError()).action == ACTION_FALLBACK

    def test_rate_limit_without_wait_switches(self):
        verdict = classify_error(err(status=429))
        assert (verdict.action, verdict.code) == (ACTION_FALLBACK, "rate_limited")

    def test_rate_limit_with_short_wait_is_retry_candidate(self):
        verdict = classify_error(err(status=429, retry_after_s=0.5))
        assert (verdict.action, verdict.code, verdict.retry_after_s) == (ACTION_RETRY, "rate_limited", 0.5)

    def test_rate_limit_with_long_wait_switches(self):
        verdict = classify_error(err(status=429, retry_after_s=30))
        assert verdict.action == ACTION_FALLBACK
        assert verdict.retry_after_s == 30

    @pytest.mark.parametrize(
        "status, code",
        [(400, "bad_request"), (422, "bad_request"), (401, "auth"), (403, "forbidden"),
         (402, "insufficient_balance"), (404, "model_not_found"), (418, "client_error")],
    )
    def test_client_errors_stop(self, status, code):
        verdict = classify_error(err(status=status))
        assert (verdict.action, verdict.code) == (ACTION_STOP, code)

    def test_policy_refusal_and_balance_stop_by_kind(self):
        assert classify_error(err(status=400, kind=KIND_CONTENT_POLICY)).code == "content_policy"
        assert classify_error(err(status=429, kind=KIND_INSUFFICIENT_BALANCE)).action == ACTION_STOP

    def test_context_length_reroutes_to_bigger_context(self):
        # 400, но НЕ «ошибка запроса»: тот же запрос поместится в модель побольше
        verdict = classify_error(err(status=400, kind=KIND_CONTEXT_LENGTH))
        assert (verdict.action, verdict.code) == (ACTION_BIGGER_CONTEXT, "context_length")

    def test_deadline_exceeded_stops(self):
        verdict = classify_error(DeadlineExceeded())
        assert (verdict.action, verdict.code) == (ACTION_STOP, "deadline_exceeded")

    def test_own_bug_is_not_a_reason_to_switch(self):
        for exc in (KeyError("x"), TypeError("y"), ValueError("z")):
            assert classify_error(exc) == classify_error(KeyError("again"))
        assert classify_error(KeyError("x")).action == ACTION_STOP
        assert classify_error(KeyError("x")).code == "unknown_error"

    def test_provider_error_without_status_is_unknown(self):
        assert classify_error(err()).code == "unknown_error"
        assert classify_error(err(status=True)).code == "unknown_error"


@pytest.mark.unit
class TestFallbackChain:
    def test_models_and_after(self):
        chain = FallbackChain("mid-domestic", ("strong-default", "small-local"))
        assert chain.models() == ("mid-domestic", "strong-default", "small-local")
        assert chain.after("mid-domestic") == ("strong-default", "small-local")
        assert chain.after("strong-default") == ("small-local",)
        assert chain.after("small-local") == ()

    def test_after_unknown_model(self):
        with pytest.raises(ValueError):
            FallbackChain("a", ("b",)).after("c")

    def test_list_is_converted_to_tuple(self):
        chain = FallbackChain("a", ["b", "c"])
        assert chain.fallbacks == ("b", "c")

    def test_empty_chain_is_allowed(self):
        assert FallbackChain("small-local").models() == ("small-local",)

    @pytest.mark.parametrize(
        "primary, fallbacks",
        [("", ("b",)), ("a", ("",)), ("a", ("b", "b")), ("a", ("a",)), ("a", ("b", "c", "d"))],
    )
    def test_invalid_chain(self, primary, fallbacks):
        with pytest.raises(FallbackError):
            FallbackChain(primary, fallbacks)

    def test_max_length_is_three(self):
        assert MAX_CHAIN_LENGTH == 3
        FallbackChain("a", ("b", "c"))   # ровно три — можно


RAW = {
    "version": 1,
    "chains": {
        "strong-default": ["mid-domestic"],
        "mid-domestic": ["strong-default", "small-local"],
        "small-local": ["mid-domestic"],
    },
    "exhausted": {"modality:image": "ocr_local", "quality": "queue_async", "default": "honest_refusal"},
}


@pytest.mark.unit
class TestFallbackBook:
    def test_from_dict(self):
        book = fallbacks_from_dict(copy.deepcopy(RAW))
        assert book.names() == ["strong-default", "mid-domestic", "small-local"]
        assert book.chain_for("mid-domestic").fallbacks == ("strong-default", "small-local")
        assert book.exhausted["quality"] == "queue_async"

    def test_unknown_primary_gets_empty_chain(self):
        book = fallbacks_from_dict(copy.deepcopy(RAW))
        chain = book.chain_for("no-capable-model")
        assert chain == FallbackChain("no-capable-model")

    def test_exhausted_is_optional(self):
        raw = copy.deepcopy(RAW)
        del raw["exhausted"]
        assert fallbacks_from_dict(raw).exhausted == {}

    @pytest.mark.parametrize(
        "mutate",
        [
            lambda r: r.pop("chains"),
            lambda r: r.update(chains={}),
            lambda r: r.update(chains={"a": "b"}),
            lambda r: r.update(chains={"a": ["a"]}),
            lambda r: r.update(extra=1),
            lambda r: r.update(exhausted={"quality": "wait_forever"}),
            lambda r: r.update(exhausted=["quality"]),
        ],
    )
    def test_invalid_files_raise_fallback_error(self, mutate):
        raw = copy.deepcopy(RAW)
        mutate(raw)
        with pytest.raises(FallbackError):
            fallbacks_from_dict(raw)

    def test_not_a_mapping(self):
        with pytest.raises(FallbackError):
            fallbacks_from_dict([])  # type: ignore[arg-type]

    def test_shipped_file_loads(self):
        book = load_fallbacks(DEFAULT_FALLBACKS_PATH)
        assert book.chain_for("strong-default").fallbacks == ("mid-domestic",)
        assert book.chain_for("mid-domestic").fallbacks[0] == "strong-default"
        assert book.exhausted["modality:image"] == "ocr_local"
        # малая на сложных хуже честного отказа — в цепочке сильной её быть не должно
        assert "small-local" not in book.chain_for("strong-default").models()

    def test_empty_file(self, tmp_path):
        path = tmp_path / "empty.yaml"
        path.write_text("", encoding="utf-8")
        with pytest.raises(FallbackError):
            load_fallbacks(path)


SPECS = {
    "small-local": ContextSpec(16000, 2048, 2.8),
    "mid-domestic": ContextSpec(32000, 4096, 3.8),
    "strong-default": ContextSpec(128000, 8192, 2.4),
}


@pytest.mark.unit
class TestContextAndTimeout:
    def test_fits_uses_margin_and_own_tokenizer(self):
        spec = SPECS["mid-domestic"]
        # 100 000 знаков: 100000 * 1,1 / 3,8 = 28 948,4 -> 28 948 токенов; +1 000 выхода — помещается
        assert spec.fits(100_000, 1000)
        # 120 000 знаков: 34 737 токенов — нет
        assert not spec.fits(120_000, 1000)

    def test_fits_output_limit(self):
        assert not SPECS["small-local"].fits(1000, 3000)    # выход больше max_output
        assert SPECS["small-local"].fits(0, 0)

    def test_same_text_is_fewer_tokens_on_domestic_tokenizer(self):
        text_chars = 60_000   # ≈ 27 500 токенов зарубежной модели
        assert not SPECS["small-local"].fits(text_chars, 500)    # 23 572 токена > 16 000
        assert SPECS["mid-domestic"].fits(text_chars, 500)       # 17 369 токенов

    def test_pick_bigger_context_takes_smallest_sufficient(self):
        # 140 000 знаков: mid не вмещает (40 527), strong вмещает (64 167)
        assert pick_bigger_context(140_000, 800, SPECS) == "strong-default"
        # 60 000 знаков: подходит mid, и он «меньше» strong — берём его
        assert pick_bigger_context(60_000, 500, SPECS) == "mid-domestic"

    def test_pick_bigger_context_skips_tried(self):
        assert pick_bigger_context(60_000, 500, SPECS, tried={"mid-domestic"}) == "strong-default"
        assert pick_bigger_context(60_000, 500, SPECS, tried={"mid-domestic", "strong-default"}) is None

    def test_pick_bigger_context_nothing_fits(self):
        assert pick_bigger_context(1_000_000, 500, SPECS) is None

    def test_attempt_timeout_gives_time_to_the_next_model(self):
        assert attempt_timeout_s(6.76, models_left=1) == pytest.approx(3.38)
        assert attempt_timeout_s(6.76, models_left=2, first_share=0.4) == pytest.approx(2.704)

    def test_last_model_gets_everything(self):
        assert attempt_timeout_s(3.38, models_left=0) == pytest.approx(3.38)

    def test_no_time_left(self):
        assert attempt_timeout_s(0, 1) == 0.0
        assert attempt_timeout_s(-1, 0) == 0.0

    @pytest.mark.parametrize("share", [0, -0.1, 1.5])
    def test_bad_share(self, share):
        with pytest.raises(ValueError):
            attempt_timeout_s(5.0, 1, first_share=share)


# ---------------------------------------------------------------- задание 2

class FakeClient:
    """Клиент-заглушка: на каждую модель — готовый ответ или исключение (одно или по очереди)."""

    def __init__(self, behaviour):
        self.behaviour = {k: (list(v) if isinstance(v, list) else [v]) for k, v in behaviour.items()}
        self.calls = []

    def __call__(self, model, timeout_s):
        self.calls.append((model, timeout_s))
        queue = self.behaviour[model]
        item = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(item, BaseException):
            raise item
        return item


CHAIN = FallbackChain("strong-default", ("mid-domestic", "small-local"))


@pytest.mark.unit
class TestCallWithFallback:
    def test_primary_ok_no_switch(self):
        client = FakeClient({"strong-default": "ответ"})
        result = call_with_fallback(CHAIN, client)
        assert result.ok and result.model == "strong-default" and result.value == "ответ"
        assert not result.degraded
        assert result.reason == ""
        assert [c[0] for c in client.calls] == ["strong-default"]

    def test_switch_on_provider_failure(self):
        client = FakeClient({"strong-default": err(status=502), "mid-domestic": "ответ mid"})
        result = call_with_fallback(CHAIN, client)
        assert result.ok and result.model == "mid-domestic" and result.degraded
        assert result.reason == "failed:strong-default:server_error;served_by:mid-domestic"
        assert [a.outcome for a in result.attempts] == ["failed", "ok"]

    def test_two_switches(self):
        client = FakeClient({
            "strong-default": ConnectionResetError(),
            "mid-domestic": err(status=429),
            "small-local": "ответ small",
        })
        result = call_with_fallback(CHAIN, client)
        assert result.model == "small-local"
        assert result.reason == (
            "failed:strong-default:connection;failed:mid-domestic:rate_limited;served_by:small-local"
        )

    def test_stop_errors_do_not_switch(self):
        for error, code in [(err(status=400), "bad_request"), (err(status=401), "auth"),
                            (err(status=402), "insufficient_balance"),
                            (err(status=400, kind=KIND_CONTENT_POLICY), "content_policy")]:
            client = FakeClient({"strong-default": error, "mid-domestic": "не должна вызываться"})
            result = call_with_fallback(CHAIN, client)
            assert not result.ok and result.stop_code == code
            assert result.error is error
            assert [c[0] for c in client.calls] == ["strong-default"]
            assert result.reason == f"stop:strong-default:{code}"

    def test_own_bug_is_returned_not_raised(self):
        client = FakeClient({"strong-default": KeyError("tool")})
        result = call_with_fallback(CHAIN, client)
        assert not result.ok and result.stop_code == "unknown_error"
        assert isinstance(result.error, KeyError)

    def test_all_models_failed(self):
        client = FakeClient({m: err(status=503) for m in CHAIN.models()})
        result = call_with_fallback(CHAIN, client)
        assert not result.ok and result.stop_code is None
        assert result.exhausted_codes == ()
        assert result.reason.endswith(";exhausted")
        assert len(result.attempts) == 3 and result.error is not None

    def test_admit_is_not_called_for_primary(self):
        asked = []

        def admit(model):
            asked.append(model)
            return ()

        call_with_fallback(CHAIN, FakeClient({"strong-default": "ok"}), admit=admit)
        assert asked == []

    def test_admit_rejects_fallback_and_next_is_tried(self):
        client = FakeClient({"strong-default": err(status=502), "small-local": "ответ small"})
        admit = lambda m: ("quality",) if m == "mid-domestic" else ()
        result = call_with_fallback(CHAIN, client, admit=admit)
        assert result.model == "small-local"
        assert [c[0] for c in client.calls] == ["strong-default", "small-local"]    # mid не вызывали
        assert result.reason == "failed:strong-default:server_error;skipped:mid-domestic:quality;served_by:small-local"

    def test_exhausted_with_violations(self):
        client = FakeClient({"strong-default": err(status=502)})
        admit = lambda m: ("modality:image", "context") if m == "mid-domestic" else ("modality:image",)
        result = call_with_fallback(CHAIN, client, admit=admit)
        assert not result.ok
        assert result.exhausted_codes == ("modality:image", "context")
        assert result.reason == (
            "failed:strong-default:server_error;skipped:mid-domestic:modality:image,context;"
            "skipped:small-local:modality:image;exhausted"
        )
        assert [c[0] for c in client.calls] == ["strong-default"]

    def test_relaxable_quality_allows_degraded_answer(self):
        client = FakeClient({"strong-default": err(status=502), "mid-domestic": "ответ mid"})
        result = call_with_fallback(CHAIN, client, admit=lambda m: ("quality",), relaxable={"quality"})
        assert result.ok and result.model == "mid-domestic"
        assert result.attempts[-1].relaxed == "quality"
        assert result.reason == (
            "failed:strong-default:server_error;served_by:mid-domestic;relaxed:mid-domestic:quality"
        )

    def test_relaxable_never_covers_personal_data(self):
        client = FakeClient({"strong-default": err(status=502)})
        result = call_with_fallback(
            CHAIN, client, admit=lambda m: ("personal_data", "quality"), relaxable={"quality"}
        )
        assert not result.ok
        assert result.exhausted_codes == ("personal_data", "quality")
        assert [c[0] for c in client.calls] == ["strong-default"]

    def test_admit_failure_is_fail_closed(self, caplog):
        def admit(model):
            raise RuntimeError("substitute упала")

        client = FakeClient({"strong-default": err(status=502)})
        with caplog.at_level(logging.ERROR):
            result = call_with_fallback(CHAIN, client, admit=admit)
        assert not result.ok
        assert result.exhausted_codes == ("admit_error",)
        assert caplog.records

    def test_timeouts_share_remaining_time(self):
        client = FakeClient({"strong-default": TimeoutError(), "mid-domestic": "ответ"})
        result = call_with_fallback(CHAIN, client, remaining_s=lambda: 6.0)
        assert result.model == "mid-domestic"
        assert client.calls[0][1] == pytest.approx(3.0)    # осталось две модели -> половина
        assert client.calls[1][1] == pytest.approx(3.0)    # у второй осталась ещё одна -> половина остатка

    def test_last_model_gets_all_time(self):
        two = FallbackChain("strong-default", ("mid-domestic",))
        client = FakeClient({"strong-default": err(status=502), "mid-domestic": "ответ"})
        call_with_fallback(two, client, remaining_s=lambda: 4.0)
        assert client.calls[1][1] == pytest.approx(4.0)

    def test_no_deadline_means_no_timeout(self):
        client = FakeClient({"strong-default": "ответ"})
        call_with_fallback(CHAIN, client)
        assert client.calls == [("strong-default", None)]

    def test_deadline_exhausted_before_next_attempt(self):
        remaining = iter([5.0, 0.2])
        client = FakeClient({"strong-default": TimeoutError(), "mid-domestic": "не успеем"})
        result = call_with_fallback(CHAIN, client, remaining_s=lambda: next(remaining))
        assert not result.ok and result.stop_code == "deadline_exceeded"
        assert [c[0] for c in client.calls] == ["strong-default"]
        assert result.reason == "failed:strong-default:timeout;stop:mid-domestic:deadline_exceeded"

    def test_elapsed_time_is_measured(self):
        ticks = iter([10.0, 10.4, 20.0, 20.9])
        client = FakeClient({"strong-default": err(status=502), "mid-domestic": "ответ"})
        result = call_with_fallback(CHAIN, client, clock=lambda: next(ticks))
        assert [a.elapsed_s for a in result.attempts] == [pytest.approx(0.4), pytest.approx(0.9)]

    def test_context_error_goes_to_bigger_context_not_next_in_chain(self):
        chain = FallbackChain("mid-domestic", ("small-local", "strong-default"))
        client = FakeClient({
            "mid-domestic": err(status=400, kind=KIND_CONTEXT_LENGTH),
            "small-local": "не должна вызываться: контекст ещё меньше",
            "strong-default": "ответ strong",
        })
        result = call_with_fallback(chain, client, specs=SPECS, input_chars=140_000, output_tokens=800)
        assert result.ok and result.model == "strong-default"
        assert [c[0] for c in client.calls] == ["mid-domestic", "strong-default"]
        assert result.reason == "failed:mid-domestic:context_length;served_by:strong-default"

    def test_bigger_context_candidate_must_pass_admit(self):
        chain = FallbackChain("mid-domestic", ("small-local", "strong-default"))
        client = FakeClient({"mid-domestic": err(status=400, kind=KIND_CONTEXT_LENGTH)})
        result = call_with_fallback(
            chain, client, specs=SPECS, input_chars=140_000, output_tokens=800,
            admit=lambda m: ("personal_data",) if m == "strong-default" else (),
        )
        assert not result.ok
        assert result.exhausted_codes == ("personal_data",)
        assert [c[0] for c in client.calls] == ["mid-domestic"]

    def test_no_bigger_context_stops(self):
        chain = FallbackChain("mid-domestic", ("small-local",))
        client = FakeClient({"mid-domestic": err(status=400, kind=KIND_CONTEXT_LENGTH)})
        result = call_with_fallback(chain, client, specs=SPECS, input_chars=1_000_000, output_tokens=800)
        assert not result.ok and result.stop_code == "context_length"
        assert [c[0] for c in client.calls] == ["mid-domestic"]

    def test_context_error_without_specs_stops(self):
        client = FakeClient({"strong-default": err(status=400, kind=KIND_CONTEXT_LENGTH)})
        result = call_with_fallback(CHAIN, client)
        assert not result.ok and result.stop_code == "context_length"


def decision(model="strong-default", reason="level:rules", fallback=None):
    return RouteDecision(model=model, request_class="complex", fallback_model=fallback, reason=reason)


class FakePolicyRouter:
    """Подмена PolicyRouter: правила замены — как у настоящего substitute (reason дописывается справа)."""

    def __init__(self, rejected=None, boom=False):
        self.rejected = rejected or {}
        self.boom = boom
        self.calls = []

    def substitute(self, request, dec, new_model, source):
        self.calls.append((new_model, source))
        if self.boom:
            raise RuntimeError("нет профиля")
        if new_model == dec.model:
            return dec
        codes = self.rejected.get(new_model)
        if codes:
            return RouteDecision(dec.model, dec.request_class, dec.tool, dec.fallback_model,
                                 f"{dec.reason};substitution_rejected:{source}:{new_model}:{','.join(codes)}")
        return RouteDecision(new_model, dec.request_class, dec.tool, dec.fallback_model,
                             f"{dec.reason};substituted:{source}:{new_model}")


@pytest.mark.unit
class TestMakeAdmit:
    def test_accepted_substitution_has_no_violations(self):
        admit = make_admit(FakePolicyRouter(), RouteRequest(text="x"), decision())
        assert admit("mid-domestic") == ()

    def test_rejected_substitution_returns_codes(self):
        router = FakePolicyRouter({"strong-default": ["personal_data", "quality"]})
        admit = make_admit(router, RouteRequest(text="x"), decision("mid-domestic"))
        assert admit("strong-default") == ("personal_data", "quality")
        assert router.calls == [("strong-default", "fallback")]

    def test_codes_of_a_previous_rejection_are_not_reused(self):
        # reason уже содержит старый отказ другой замены — важен только последний сегмент и именно этой модели
        router = FakePolicyRouter()
        old = decision(reason="level:rules;substitution_rejected:budget:small-local:quality")
        assert make_admit(router, RouteRequest(text="x"), old)("mid-domestic") == ()

    def test_same_model_is_accepted(self):
        admit = make_admit(FakePolicyRouter(), RouteRequest(text="x"), decision())
        assert admit("strong-default") == ()

    def test_custom_source(self):
        router = FakePolicyRouter()
        make_admit(router, RouteRequest(text="x"), decision(), source="retry")("mid-domestic")
        assert router.calls == [("mid-domestic", "retry")]

    def test_substitute_error_is_fail_closed(self, caplog):
        admit = make_admit(FakePolicyRouter(boom=True), RouteRequest(text="x"), decision())
        with caplog.at_level(logging.ERROR):
            assert admit("mid-domestic") == ("substitute_error",)
        assert caplog.records

    def test_works_together_with_call_with_fallback(self):
        # сложный запрос руководства: порог качества не пускает ни mid, ни малую; цепочка исчерпана
        router = FakePolicyRouter({"mid-domestic": ["quality"], "small-local": ["quality"]})
        admit = make_admit(router, RouteRequest(text="x"), decision())
        client = FakeClient({"strong-default": err(status=503)})
        result = call_with_fallback(CHAIN, client, admit=admit, relaxable=())
        assert result.exhausted_codes == ("quality",)
        book = fallbacks_from_dict(copy.deepcopy(RAW))
        assert exhausted_action(result.exhausted_codes, book.exhausted) == "queue_async"


@pytest.mark.unit
class TestAttachFallbackAndExhausted:
    def test_first_fallback_without_admit(self):
        book = fallbacks_from_dict(copy.deepcopy(RAW))
        result = attach_fallback(decision("mid-domestic"), book)
        assert result.fallback_model == "strong-default"
        assert result.reason == "level:rules"

    def test_admit_skips_rejected(self):
        book = fallbacks_from_dict(copy.deepcopy(RAW))
        result = attach_fallback(decision("mid-domestic"), book, admit=lambda m: ("personal_data",) if m == "strong-default" else ())
        assert result.fallback_model == "small-local"

    def test_none_when_nothing_admitted(self):
        book = fallbacks_from_dict(copy.deepcopy(RAW))
        assert attach_fallback(decision("strong-default"), book, admit=lambda m: ("quality",)).fallback_model is None

    def test_replaces_upward_fallback_of_the_cascade(self):
        # каскад (урок 5.3) ставил запасной «самую сильную» — вверх, в зарубежную модель
        book = fallbacks_from_dict(copy.deepcopy(RAW))
        dec = decision("small-local", fallback="strong-default")
        assert attach_fallback(dec, book).fallback_model == "mid-domestic"

    def test_same_value_returns_same_object(self):
        book = fallbacks_from_dict(copy.deepcopy(RAW))
        dec = decision("small-local", fallback="mid-domestic")
        assert attach_fallback(dec, book) is dec

    def test_model_without_chain_gets_none(self):
        book = fallbacks_from_dict(copy.deepcopy(RAW))
        assert attach_fallback(decision("no-capable-model", fallback="x"), book).fallback_model is None

    def test_exhausted_action(self):
        table = {"modality:image": "ocr_local", "quality": "queue_async", "default": "honest_refusal"}
        assert exhausted_action(["modality:image"], table) == "ocr_local"
        assert exhausted_action(["personal_data", "quality"], table) == "queue_async"
        assert exhausted_action(["modality:image", "quality"], table) == "ocr_local"
        assert exhausted_action(["personal_data"], table) == "honest_refusal"
        assert exhausted_action([], table) == "honest_refusal"
        assert exhausted_action(["context"], {}) == "honest_refusal"


def make_result(client, **kw):
    return call_with_fallback(CHAIN, client, **kw)


@pytest.mark.unit
class TestFallbackStats:
    def test_empty(self):
        stats = FallbackStats()
        assert stats.degraded_share() == 0.0
        assert stats.snapshot() == {
            "requests": 0, "degraded": 0, "failed": 0, "degraded_share": 0.0, "served_by": {}, "errors": {},
        }
        assert not stats.should_alert()

    def test_counts(self):
        stats = FallbackStats()
        stats.record(make_result(FakeClient({"strong-default": "ok"})))
        stats.record(make_result(FakeClient({"strong-default": err(status=502), "mid-domestic": "ok"})))
        stats.record(make_result(FakeClient({"strong-default": err(status=401)})))
        snap = stats.snapshot()
        assert snap["requests"] == 3 and snap["degraded"] == 1 and snap["failed"] == 1
        assert snap["degraded_share"] == pytest.approx(0.3333, abs=1e-4)
        assert snap["served_by"] == {"mid-domestic": 1, "strong-default": 1}
        assert snap["errors"] == {"strong-default:server_error": 1}

    def test_alert_needs_enough_requests(self):
        stats = FallbackStats()
        for _ in range(ALERT_MIN_REQUESTS - 1):
            stats.record(make_result(FakeClient({"strong-default": err(status=502), "mid-domestic": "ok"})))
        assert not stats.should_alert()
        stats.record(make_result(FakeClient({"strong-default": err(status=502), "mid-domestic": "ok"})))
        assert stats.should_alert()

    def test_alert_threshold_is_strict(self):
        stats = FallbackStats()
        good = FakeClient({"strong-default": "ok"})
        bad = FakeClient({"strong-default": err(status=502), "mid-domestic": "ok"})
        for _ in range(99):
            stats.record(make_result(good))
        stats.record(make_result(bad))                # ровно 1% — не больше порога
        assert stats.degraded_share() == pytest.approx(0.01)
        assert not stats.should_alert()
        stats.record(make_result(bad))
        assert stats.should_alert()

    def test_notice_text_is_honest(self):
        assert "упрощённая" in DEGRADED_NOTICE


REGISTRY = {"models": {
    "strong-default": {"context_window": 128000, "max_output_tokens": 8192, "personal_data_allowed": False},
    "mid-domestic": {"context_window": 32000, "max_output_tokens": 4096, "personal_data_allowed": True},
    "small-local": {"context_window": 16000, "max_output_tokens": 2048, "personal_data_allowed": True},
}}
CAPABILITIES = {"models": {
    "strong-default": {"max_context": 128000, "max_output": 8192, "personal_data_allowed": False,
                       "modalities": ["text", "image"]},
    "mid-domestic": {"max_context": 32000, "max_output": 4096, "personal_data_allowed": True, "modalities": ["text"]},
    "small-local": {"max_context": 16000, "max_output": 2048, "personal_data_allowed": True, "modalities": ["text"]},
    "code-local": {"max_context": 32000, "max_output": 4096, "personal_data_allowed": True, "modalities": ["text"]},
}}
PROFILES = {"models": {
    "strong-default": {"max_context": 128000, "personal_data_allowed": False, "images": True},
    "mid-domestic": {"max_context": 32000, "personal_data_allowed": True, "images": False},
    "small-local": {"max_context": 16000, "personal_data_allowed": True, "images": False},
    "vector-lite": {"enabled": False, "max_context": 32000, "personal_data_allowed": True, "images": False},
}}


def all_facts(registry=REGISTRY, capabilities=CAPABILITIES, profiles=PROFILES):
    return {
        "registry": facts_from_raw("registry", copy.deepcopy(registry)),
        "capabilities": facts_from_raw("capabilities", copy.deepcopy(capabilities)),
        "profiles": facts_from_raw("profiles", copy.deepcopy(profiles)),
    }


def codes(issues):
    return [(i.code, i.model, i.severity) for i in issues]


@pytest.mark.unit
class TestFactsFromRaw:
    def test_registry(self):
        facts = facts_from_raw("registry", REGISTRY)
        assert facts["mid-domestic"] == ModelFacts("mid-domestic", 32000, 4096, True, None)

    def test_capabilities_images_from_modalities(self):
        facts = facts_from_raw("capabilities", CAPABILITIES)
        assert facts["strong-default"].images is True
        assert facts["small-local"].images is False
        assert facts["small-local"].max_output == 2048

    def test_profiles_skip_disabled_and_have_no_max_output(self):
        facts = facts_from_raw("profiles", PROFILES)
        assert "vector-lite" not in facts
        assert facts["strong-default"] == ModelFacts("strong-default", 128000, None, False, True)

    def test_missing_models_key(self):
        assert facts_from_raw("registry", {}) == {}

    def test_unknown_source(self):
        with pytest.raises(ValueError):
            facts_from_raw("prices", {})


@pytest.mark.unit
class TestCheckConsistency:
    BOOK = fallbacks_from_dict(copy.deepcopy(RAW))

    def test_clean_data_has_only_the_known_exception(self):
        issues = check_consistency(all_facts(), self.BOOK)
        assert codes(issues) == [("not_in_registry", "code-local", "warning")]

    def test_unknown_exception_is_error(self):
        issues = check_consistency(all_facts(), self.BOOK, known_unregistered=())
        assert codes(issues) == [("not_in_registry", "code-local", "error")]

    def test_chain_member_must_be_registered(self):
        book = fallbacks_from_dict({"chains": {"small-local": ["code-local"], "mid-domestic": ["small-local"]}})
        issues = check_consistency(all_facts(), book)
        assert ("chain_member_unregistered", "code-local", "error") in codes(issues)
        assert ("not_in_registry", "code-local", "warning") not in codes(issues)

    def test_model_missing_in_capabilities_and_profiles(self):
        caps = copy.deepcopy(CAPABILITIES)
        del caps["models"]["small-local"]
        profiles = copy.deepcopy(PROFILES)
        del profiles["models"]["mid-domestic"]
        issues = check_consistency(all_facts(capabilities=caps, profiles=profiles), self.BOOK)
        assert ("missing_in_capabilities", "small-local", "error") in codes(issues)
        assert ("missing_in_profiles", "mid-domestic", "error") in codes(issues)

    def test_mismatch_of_context(self):
        caps = copy.deepcopy(CAPABILITIES)
        caps["models"]["mid-domestic"]["max_context"] = 128000
        issues = check_consistency(all_facts(capabilities=caps), self.BOOK)
        mismatch = [i for i in issues if i.code == "mismatch:max_context"]
        assert len(mismatch) == 1 and mismatch[0].model == "mid-domestic" and mismatch[0].severity == "error"
        assert mismatch[0].detail == "registry=32000, capabilities=128000, profiles=32000"

    def test_mismatch_of_personal_data_between_registry_and_profiles(self):
        profiles = copy.deepcopy(PROFILES)
        profiles["models"]["strong-default"]["personal_data_allowed"] = True   # опасная опечатка
        issues = check_consistency(all_facts(profiles=profiles), self.BOOK)
        assert ("mismatch:personal_data_allowed", "strong-default", "error") in codes(issues)

    def test_mismatch_of_images(self):
        caps = copy.deepcopy(CAPABILITIES)
        caps["models"]["mid-domestic"]["modalities"] = ["text", "image"]
        issues = check_consistency(all_facts(capabilities=caps), self.BOOK)
        assert ("mismatch:images", "mid-domestic", "error") in codes(issues)

    def test_chain_must_end_in_a_resident_model(self):
        book = fallbacks_from_dict({"chains": {"small-local": ["strong-default"], "mid-domestic": ["small-local"]}})
        issues = check_consistency(all_facts(), book)
        assert ("chain_ends_unsafe", "small-local", "error") in codes(issues)
        assert not [i for i in issues if i.code == "chain_ends_unsafe" and i.model == "mid-domestic"]

    def test_chain_without_fallbacks_is_a_warning(self):
        book = fallbacks_from_dict({"chains": {"small-local": []}})
        issues = check_consistency(all_facts(), book)
        assert ("no_fallback", "small-local", "warning") in codes(issues)

    def test_unknown_personal_data_is_unsafe(self):
        facts = all_facts()
        facts["registry"]["mid-domestic"] = ModelFacts("mid-domestic")
        facts["capabilities"].pop("mid-domestic")
        facts["profiles"].pop("mid-domestic")
        issues = check_consistency(facts, self.BOOK)
        assert ("chain_ends_unsafe", "strong-default", "error") in codes(issues)

    def test_only_registry_given(self):
        issues = check_consistency({"registry": facts_from_raw("registry", REGISTRY)}, self.BOOK)
        assert codes(issues) == []

    def test_real_files_have_only_the_known_gap(self):
        yaml = pytest.importorskip("yaml")
        raws = {}
        for source, name in (("registry", "models.yaml"), ("capabilities", "capabilities.yaml"),
                             ("profiles", "model_profiles.yaml")):
            raws[source] = yaml.safe_load((ROUTING_DIR / name).read_text(encoding="utf-8"))
        if len(raws["registry"].get("models") or {}) < 3:
            pytest.skip("models.yaml не заполнен (задание урока 2.3): нечего сверять")
        facts = {s: facts_from_raw(s, raw) for s, raw in raws.items()}
        issues = check_consistency(facts, load_fallbacks())
        assert codes(issues) == [("not_in_registry", "code-local", "warning")]


@pytest.mark.unit
class TestSafeRouting:
    class Broken(Router):
        def route(self, request):
            raise RuntimeError("сломан")

    def test_safe_model_replaces_expensive_default_on_failure(self, caplog):
        with caplog.at_level(logging.ERROR):
            dec = route_safely(self.Broken(), RouteRequest(text="x"), safe_model=SAFE_MODEL)
        assert SAFE_MODEL == "small-local"
        assert dec.model == "small-local"
        assert dec.reason == f"{ROUTER_ERROR_REASON};safe_model:small-local"
        assert caplog.records

    def test_without_safe_model_behaviour_of_lesson_1_4_is_kept(self):
        dec = route_safely(self.Broken(), RouteRequest(text="x"))
        assert dec.model == "strong-default"
        assert dec.reason == ROUTER_ERROR_REASON

    def test_safe_model_is_ignored_when_router_works(self):
        dec = route_safely(Router(default_model="m1"), RouteRequest(text="x"), safe_model=SAFE_MODEL)
        assert dec.model == "m1"


@pytest.mark.integration
class TestFallbackWithPolicyRouter:
    """Нужен рабочий PolicyRouter из урока 5.4. Запуск вручную: pytest -m integration"""

    def test_hard_constraints_survive_fallback(self):
        pytest.skip("Требует реализованного PolicyRouter (урок 5.4) — запустите вручную, собрав его из policies.yaml")
