import json
import logging

import pytest
from httpx import ASGITransport, AsyncClient

from app.api import routes
from app.main import app
from app.routing.cost import DEFAULT_PRICES, CostCalculator, TokenUsage, UnknownModelError
from app.routing.cost_breakdown import (
    INPUT_COMPONENTS,
    LOG_PREFIX,
    ComponentBreakdown,
    PromptParts,
    PromptTokens,
    account_request,
    build_breakdown,
    estimate_prompt_tokens,
    estimate_tokens,
    log_breakdown,
    merge_breakdowns,
)

LOGGER_NAME = "app.routing.cost_breakdown"
ALL_LINES = list(INPUT_COMPONENTS) + ["other", "output"]


@pytest.fixture
def calc() -> CostCalculator:
    return CostCalculator(DEFAULT_PRICES)


# Составы запросов «Навигатора» из урока 2.2 (токены по составляющим).
SIMPLE = PromptTokens(system=400, question=40, rag=60)                                    # 500
MEDIUM = PromptTokens(system=400, question=50, rag=300, history=150)                       # 900
COMPLEX = PromptTokens(system=400, tools=800, question=60, rag=600, history=340)           # 2 200
HEAVY = PromptTokens(system=400, tools=800, question=40, rag=2600, history=2160)           # 6 000


def breakdown(calc, prompt, output, cached=0, model="strong-default", batch=False):
    usage = TokenUsage(prompt.total, output, cached)
    return build_breakdown(calc, model, usage, prompt, batch=batch)


@pytest.mark.unit
class TestTokenEstimates:
    def test_empty_text_is_zero_tokens(self):
        assert estimate_tokens("") == 0

    def test_foreign_model_uses_2_4_chars_per_token(self):
        assert estimate_tokens("а" * 240, "strong-default") == 100

    def test_domestic_model_needs_fewer_tokens_for_same_text(self):
        assert estimate_tokens("а" * 380, "mid-domestic") == 100
        assert estimate_tokens("а" * 380, "strong-default") > 100

    def test_rounds_up_and_never_returns_zero_for_nonempty_text(self):
        assert estimate_tokens("а" * 241, "strong-default") == 101
        assert estimate_tokens("а", "strong-default") == 1

    def test_unknown_model_uses_worst_case_ratio(self):
        assert estimate_tokens("а" * 240, "some-new-model") == 100

    def test_prompt_tokens_total_and_order(self):
        p = PromptTokens(system=1, tools=2, history=3, rag=4, question=5)
        assert p.total == 15
        assert list(p.as_dict()) == list(INPUT_COMPONENTS)
        assert p.as_dict()["rag"] == 4

    def test_estimate_prompt_tokens_by_component(self):
        parts = PromptParts(system="а" * 240, rag="б" * 480, question="в" * 24)
        p = estimate_prompt_tokens(parts, "strong-default")
        assert (p.system, p.tools, p.history, p.rag, p.question) == (100, 0, 0, 200, 10)


@pytest.mark.unit
class TestBuildBreakdown:
    def test_has_all_lines_in_prompt_order(self, calc):
        b = breakdown(calc, SIMPLE, 120)
        assert isinstance(b, ComponentBreakdown)
        assert list(b.lines) == ALL_LINES

    def test_simple_request_matches_lesson_numbers(self, calc):
        b = breakdown(calc, SIMPLE, 120)
        assert b.lines["system"].cost == pytest.approx(1.08)
        assert b.lines["question"].cost == pytest.approx(0.108)
        assert b.lines["rag"].cost == pytest.approx(0.162)
        assert b.lines["output"].cost == pytest.approx(0.648)
        assert b.total_cost == pytest.approx(1.998)
        assert b.dominant() == "system"          # у простого запроса главный расход — инструкция

    def test_complex_request_matches_lesson_numbers(self, calc):
        b = breakdown(calc, COMPLEX, 800)
        assert b.lines["tools"].cost == pytest.approx(2.16)
        assert b.lines["history"].cost == pytest.approx(0.918)
        assert b.total_cost == pytest.approx(10.26)
        assert b.dominant() == "output"
        assert b.share("output") == pytest.approx(4.32 / 10.26)

    def test_heavy_request_question_is_a_fraction_of_a_percent(self, calc):
        b = breakdown(calc, HEAVY, 900)
        assert b.input_tokens == 6000
        assert b.total_cost == pytest.approx(21.06)
        assert b.dominant() == "rag"
        assert b.share("question") < 0.006
        assert b.share("rag") + b.share("history") > 0.6

    @pytest.mark.parametrize(
        "prompt, output, cached, model, batch",
        [
            (SIMPLE, 120, 0, "strong-default", False),
            (COMPLEX, 800, 1200, "strong-default", False),
            (HEAVY, 900, 1200, "strong-default", True),
            (MEDIUM, 220, 0, "mid-domestic", False),
            (MEDIUM, 220, 300, "small-local", False),
        ],
    )
    def test_lines_sum_to_calculator_total(self, calc, prompt, output, cached, model, batch):
        usage = TokenUsage(prompt.total, output, cached)
        b = build_breakdown(calc, model, usage, prompt, batch=batch)
        assert b.total_cost == pytest.approx(calc.calculate(model, usage, batch=batch).total)
        assert b.input_tokens == usage.input_tokens
        assert b.output_tokens == output
        assert b.cached_tokens == cached

    def test_cache_goes_to_the_start_of_the_request(self, calc):
        b = breakdown(calc, HEAVY, 900, cached=1200)
        assert b.lines["system"].cached_tokens == 400
        assert b.lines["tools"].cached_tokens == 800
        assert b.lines["history"].cached_tokens == 0
        assert b.lines["rag"].cached_tokens == 0
        assert b.total_cost == pytest.approx(19.44)

    def test_partial_cache_splits_a_component(self, calc):
        b = breakdown(calc, COMPLEX, 800, cached=600)
        assert b.lines["system"].cached_tokens == 400
        assert b.lines["tools"].cached_tokens == 200
        assert b.lines["tools"].cost == pytest.approx(200 * 1350 / 1e6 + 600 * 2700 / 1e6)

    def test_model_without_cache_price_pays_full_price(self, calc):
        b = breakdown(calc, COMPLEX, 800, cached=1200, model="mid-domestic")
        assert b.total_cost == pytest.approx(calc.cost("mid-domestic", 2200, 800))

    def test_batch_halves_every_line(self, calc):
        full = breakdown(calc, COMPLEX, 800)
        half = breakdown(calc, COMPLEX, 800, batch=True)
        for name in ALL_LINES:
            assert half.lines[name].cost == pytest.approx(full.lines[name].cost / 2)

    def test_untracked_input_goes_to_other(self, calc):
        b = build_breakdown(calc, "strong-default", TokenUsage(2200, 800), PromptTokens(system=400, rag=1700))
        assert b.lines["other"].tokens == 100
        assert b.lines["other"].cost == pytest.approx(100 * 2700 / 1e6)
        assert b.total_cost == pytest.approx(10.26)

    def test_overestimate_is_scaled_down_to_provider_total(self, calc):
        estimate = PromptTokens(system=400, tools=800, history=340, rag=600, question=260)   # 2 400
        b = build_breakdown(calc, "strong-default", TokenUsage(2200, 800), estimate)
        assert b.lines["other"].tokens == 0
        assert sum(b.lines[n].tokens for n in INPUT_COMPONENTS) == 2200
        assert b.lines["tools"].tokens == pytest.approx(800 * 2200 / 2400, abs=2)
        assert b.total_cost == pytest.approx(10.26)

    def test_unknown_model_raises(self, calc):
        with pytest.raises(UnknownModelError):
            build_breakdown(calc, "gpt-unknown", TokenUsage(500, 120), SIMPLE)

    def test_zero_cost_request_has_zero_shares(self, calc):
        b = build_breakdown(calc, "strong-default", TokenUsage(0, 0), PromptTokens())
        assert b.total_cost == 0
        assert b.share("rag") == 0.0

    def test_to_log_dict_has_only_numbers_and_model(self, calc):
        d = breakdown(calc, SIMPLE, 120).to_log_dict()
        assert d["model"] == "strong-default"
        assert d["total_rub"] == pytest.approx(1.998)
        assert d["input_tokens"] == 500 and d["output_tokens"] == 120
        assert list(d["components"]) == ALL_LINES
        assert d["components"]["rag"] == {"tokens": 60, "cached": 0, "cost_rub": 0.162}
        json.dumps(d)  # сериализуется без ошибок


@pytest.mark.unit
class TestRetriesAndToolCalls:
    def test_retry_after_timeout_pays_input_twice(self, calc):
        # Первая попытка: клиент оборвал ожидание, провайдер успел выдать 500 токенов и выставил счёт.
        first = breakdown(calc, COMPLEX, 500)
        second = breakdown(calc, COMPLEX, 800)
        total = merge_breakdowns([first, second])
        assert first.total_cost == pytest.approx(8.64)
        assert total.total_cost == pytest.approx(18.90)
        assert total.calls == 2
        assert total.lines["system"].tokens == 800
        assert total.share("output") == pytest.approx((2.7 + 4.32) / 18.90)

    def test_tool_loop_pays_growing_context_three_times(self, calc):
        call1 = breakdown(calc, COMPLEX, 120)
        call2 = breakdown(calc, PromptTokens(system=400, tools=800, history=910, rag=600, question=60), 100)
        call3 = breakdown(calc, PromptTokens(system=400, tools=800, history=1360, rag=600, question=60), 800)
        total = merge_breakdowns([call1, call2, call3])
        assert total.calls == 3
        assert total.input_tokens == 2200 + 2770 + 3220
        assert total.output_tokens == 1020
        assert total.lines["history"].tokens == 340 + 910 + 1360
        assert total.total_cost == pytest.approx(27.621)
        assert total.total_cost / calc.cost("strong-default", 2200, 800) == pytest.approx(2.69, abs=0.01)

    def test_merge_of_one_item_is_equal_to_it(self, calc):
        one = breakdown(calc, SIMPLE, 120)
        merged = merge_breakdowns([one])
        assert merged.total_cost == pytest.approx(one.total_cost)
        assert merged.calls == 1

    def test_merge_labels_different_models(self, calc):
        a = breakdown(calc, SIMPLE, 120)
        b = breakdown(calc, SIMPLE, 120, model="mid-domestic")
        assert merge_breakdowns([a, b, a]).model == "strong-default+mid-domestic"
        assert merge_breakdowns([a, a]).model == "strong-default"

    def test_merge_empty_list_is_error(self):
        with pytest.raises(ValueError):
            merge_breakdowns([])


@pytest.mark.unit
class TestLogging:
    SECRET_QUESTION = "Остаток отпуска Ивановой И. И., тел. +7 912 345-67-89"

    def test_log_line_is_prefix_plus_json(self, calc, caplog):
        caplog.set_level(logging.INFO, logger=LOGGER_NAME)
        log_breakdown(breakdown(calc, SIMPLE, 120), request_id="req-42")
        records = [r for r in caplog.records if r.name == LOGGER_NAME]
        assert len(records) == 1
        message = records[0].getMessage()
        assert message.startswith(LOG_PREFIX)
        payload = json.loads(message[len(LOG_PREFIX):])
        assert payload["request_id"] == "req-42"
        assert payload["model"] == "strong-default"
        assert payload["components"]["system"]["tokens"] == 400

    def test_account_request_returns_and_logs_breakdown(self, calc, caplog):
        caplog.set_level(logging.INFO, logger=LOGGER_NAME)
        parts = PromptParts(system="а" * 960, rag="б" * 1440, question=self.SECRET_QUESTION)
        result = account_request(calc, "strong-default", parts, "Ответ" * 20, request_id="r1")
        assert result is not None and result.total_cost > 0
        assert result.lines["system"].tokens == 400
        assert result.lines["rag"].tokens == 600
        text = " ".join(r.getMessage() for r in caplog.records)
        assert LOG_PREFIX in text

    def test_no_texts_in_log(self, calc, caplog):
        caplog.set_level(logging.DEBUG)
        parts = PromptParts(system="Ты помощник «Ладоги Ритейл»", question=self.SECRET_QUESTION, history=self.SECRET_QUESTION)
        account_request(calc, "strong-default", parts, "Остаток: 12 дней, Иванова", request_id="r2")
        text = " ".join(r.getMessage() for r in caplog.records)
        assert LOG_PREFIX in text   # запись есть, но без текстов
        for fragment in ("Иванов", "912", "Остаток", "Ладоги", "помощник"):
            assert fragment not in text

    def test_provider_usage_wins_over_estimate(self, calc):
        parts = PromptParts(system="а" * 240)   # оценка: 100 токенов
        usage = TokenUsage(input_tokens=130, output_tokens=10, cached_input_tokens=100)
        result = account_request(calc, "strong-default", parts, "x", usage=usage)
        assert result.input_tokens == 130
        assert result.lines["other"].tokens == 30
        assert result.lines["system"].cached_tokens == 100

    def test_broken_accounting_does_not_raise(self, calc, caplog):
        caplog.set_level(logging.WARNING, logger=LOGGER_NAME)
        result = account_request(calc, "no-such-model", PromptParts(question=self.SECRET_QUESTION), "ответ", request_id="r3")
        assert result is None
        text = " ".join(r.getMessage() for r in caplog.records if r.name == LOGGER_NAME)
        assert "r3" in text and "UnknownModelError" in text
        assert "912" not in text and "Иванов" not in text


@pytest.mark.unit
class TestQueryEndpoint:
    @pytest.mark.asyncio
    async def test_query_logs_breakdown_and_keeps_response(self, caplog):
        caplog.set_level(logging.INFO, logger=LOGGER_NAME)
        question = "Остаток отпуска Ивановой, тел. +7 912 345-67-89"
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post("/query", json={"text": question})
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok" and set(body) == {"answer", "status"}
        assert "X-Response-Time-Ms" in response.headers

        lines = [r.getMessage() for r in caplog.records if r.name == LOGGER_NAME and r.getMessage().startswith(LOG_PREFIX)]
        assert len(lines) == 1
        payload = json.loads(lines[0][len(LOG_PREFIX):])
        assert payload["model"] == "strong-default"
        assert payload["request_id"]
        assert payload["components"]["question"]["tokens"] == estimate_tokens(question)
        assert payload["components"]["output"]["tokens"] > 0
        assert payload["total_rub"] > 0
        assert "912" not in lines[0] and "Иванов" not in lines[0]

    @pytest.mark.asyncio
    async def test_query_survives_broken_accounting(self, monkeypatch):
        monkeypatch.setattr(routes, "_cost_calculator", CostCalculator({}))   # цен нет — учёт упадёт
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post("/query", json={"text": "Где график работы?"})
        assert response.status_code == 200
        assert response.json()["status"] == "ok"


@pytest.mark.integration
class TestWithRealTokenizer:
    """Нужен токенизатор целевой модели или доступ к API провайдера. Запуск вручную: pytest -m integration"""

    def test_estimate_is_within_10_percent_of_provider_usage(self):
        pytest.skip("Нужен ключ провайдера: сравните usage.input_tokens с оценкой по реальному запросу «Навигатора»")
