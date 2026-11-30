"""Сквозные тесты pipeline структурированной генерации (урок 7.4).

Нужны выполненные задания предыдущих уроков курса: pipeline собирается из их модулей и сам их не заменяет.
Внешних вызовов нет: модель и эмбеддер — fake'и.
"""
from __future__ import annotations

import json
from datetime import date
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict

from app.cache.response_cache import STATUS_MISS, InMemoryLRUBackend, ResponseCache
from app.cache.semantic_cache import SemanticAnswerCache
from app.economics.token_ledger import STAGE_ESCALATION, TokenLedger, stage_for_row
from app.structured.contract import GenerationRequest, LLMResponse, OutputContract, return_failure
from app.structured.pipeline import (
    CACHE_BYPASS,
    CACHE_HIT,
    CACHE_MISS,
    STATUS_CACHE_HIT,
    STATUS_DEAD_LETTER,
    STATUS_HUMAN_REVIEW,
    STATUS_OK,
    STATUS_REFUSED,
    STEP_ESCALATE,
    STEP_GENERATE,
    STEP_LOCAL_REPAIR,
    STEP_REPAIR,
    PipelineConfig,
    PipelineDeps,
    PipelineRequest,
    build_pipeline,
    cache_context,
    chain_from_tiers,
    generation_row,
    snapshot_from_check,
    snapshot_from_repair,
)
from app.structured.repair import RepairIteration, RepairMode, RepairResult
from app.structured.repair_guard import GuardConfig
from app.structured.schemas import DocumentExtraction
from app.structured.semantic import SemanticConfig, SemanticValidator
from app.structured.tiering import ModelTier
from app.structured.validation import FieldError

# Цены курса 5 (app/routing/models.yaml), ₽ за млн токенов: (вход, выход)
PRICES = {
    "small-local": (135.0, 270.0),
    "mid-domestic": (540.0, 1080.0),
    "strong-default": (2700.0, 5400.0),
}

TIERS = (
    ModelTier("small-local", personal_data_allowed=True),
    ModelTier("mid-domestic", personal_data_allowed=True),
    ModelTier("strong-default", personal_data_allowed=False),   # 152-ФЗ: ПДн сюда нельзя
)


def cost_fn(model: str, input_tokens: int, output_tokens: int) -> float:
    price_in, price_out = PRICES[model]
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000


GOOD: dict[str, Any] = {
    "rationale": "Счёт на оплату № 12: указаны сумма без НДС, НДС и итог",
    "doc_type": "invoice",
    "number": "12",
    "doc_date": "2026-11-10",
    "counterparty_inn": "7707083893",
    "counterparty_name": "ООО Ромашка",
    "amount_net": 100000.0,
    "vat_amount": 20000.0,
    "amount_gross": 120000.0,
    "currency": "RUB",
    "status": "draft",
}
BAD_AMOUNT = {**GOOD, "amount_gross": 130000.0}      # net + vat != gross: семантическая ошибка amount_mismatch

GOOD_JSON = json.dumps(GOOD, ensure_ascii=False)
BAD_JSON = json.dumps(BAD_AMOUNT, ensure_ascii=False)
FENCED_JSON = "```json\n" + GOOD_JSON[:-1] + ",}\n```"     # забор markdown + запятая перед скобкой: лечится без LLM
PATCH_FIX = json.dumps([{"op": "replace", "path": "/amount_gross", "value": 120000.0}])
PATCH_SAME = json.dumps([{"op": "replace", "path": "/amount_gross", "value": 130000.0}])   # «исправление» ничего не чинит


class FakeLLM:
    """Ответы по моделям: очередь на каждую модель, последний элемент повторяется. repair-запросы идут через ту же очередь."""

    def __init__(self, script: dict[str, list[str]], tokens: tuple[int, int] = (1000, 150)) -> None:
        self.script = {model: list(queue) for model, queue in script.items()}
        self.tokens = tokens
        self.calls: list[GenerationRequest] = []

    def complete(self, request: GenerationRequest) -> LLMResponse:
        self.calls.append(request)
        queue = self.script[request.model]
        text = queue.pop(0) if len(queue) > 1 else queue[0]
        return LLMResponse(text=text, input_tokens=self.tokens[0], output_tokens=self.tokens[1], model=request.model)

    @property
    def models(self) -> list[str]:
        return [call.model for call in self.calls]


class FakeEmbedder:
    """Эмбеддер без модели: вектор по ключевым словам. Считает вызовы, чтобы проверить, что документы его не трогают."""

    def __init__(self) -> None:
        self.calls = 0

    def embed(self, text: str) -> list[float]:
        self.calls += 1
        low = text.lower()
        return [1.0 if "отпуск" in low else 0.0, 1.0 if "ипотек" in low else 0.0, 0.1]


class AssistantAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    answer: str


def pii_detector(text: str) -> bool:
    return "паспорт" in text.lower()


def doc(n: int = 1, *, extra: str = "") -> str:
    return f"Счёт на оплату № {n} от 10.11.2026. ООО Ромашка, ИНН 7707083893. Итого 120 000 руб. {extra}".strip()


def make_pipeline(
    script: dict[str, list[str]],
    *,
    tiers=TIERS,
    guard: GuardConfig | None = None,
    cache: bool = True,
    semantic_cache: SemanticAnswerCache | None = None,
    detector=pii_detector,
    document_model: type[BaseModel] = DocumentExtraction,
    contract_name: str = "document_extraction",
):
    llm = FakeLLM(script)
    ledger = TokenLedger(cost_fn=cost_fn)
    contract = OutputContract(
        name=contract_name, version="1.0", schema=document_model, failure_policy=return_failure
    )
    config = PipelineConfig(
        contract=contract,
        tiers=tiers,
        guard=guard or GuardConfig(budget_rub=50.0, max_iterations=6, repeat_window=2, max_escalations=2),
        document_model=document_model,
        repair_mode=RepairMode.PATCH,
        semantic_config=SemanticConfig(today=date(2026, 11, 29)),
    )
    deps = PipelineDeps(
        client=llm,
        cost_fn=cost_fn,
        ledger=ledger,
        pii_detector=detector,
        response_cache=ResponseCache(InMemoryLRUBackend(), ttl_s=3600.0) if cache else None,
        semantic_cache=semantic_cache,
        semantic_validator=SemanticValidator() if document_model is DocumentExtraction else None,
    )
    return build_pipeline(config, deps), llm, ledger


def request(text: str, *, request_id: str = "r1", **kwargs: Any) -> PipelineRequest:
    return PipelineRequest(request_id=request_id, text=text, tenant="ladoga", **kwargs)


def stage_rub(ledger: TokenLedger, stage: str) -> float:
    totals = ledger.report().by_stage.get(stage)
    return totals.rub if totals else 0.0


def step_names(result) -> list[str]:
    return [step.split(":")[0] for step in result.steps]


# ----------------------------------------------------------------------------------------------------------------------
# Адаптеры: швы между модулями курса
# ----------------------------------------------------------------------------------------------------------------------

AMOUNT_ERROR = FieldError(
    path="$.amount_gross", failure_type="semantic", message="net + vat != gross",
    error_type="amount_mismatch", level="semantic",
)


@pytest.mark.unit
class TestAdapters:
    def test_chain_excludes_models_without_personal_data_access(self):
        assert chain_from_tiers(TIERS, personal_data=False).models == ("small-local", "mid-domestic", "strong-default")
        assert chain_from_tiers(TIERS, personal_data=True).models == ("small-local", "mid-domestic")

    def test_first_generation_on_new_model_is_escalation_in_ledger(self):
        response = LLMResponse(text="{}", input_tokens=1000, output_tokens=150, model="mid-domestic")
        row = generation_row(3, "mid-domestic", response, 0.5, ok=True)
        assert stage_for_row(row, first_model="small-local") == STAGE_ESCALATION

    def test_snapshot_from_check_keeps_error_keys(self):
        snap = snapshot_from_check(2, "small-local", [AMOUNT_ERROR], 0.18)
        assert snap.iteration == 2
        assert snap.model == "small-local"
        assert snap.errors == frozenset({("$.amount_gross", "amount_mismatch")})

    def test_snapshot_from_repair_takes_money_and_model_from_outside(self):
        iteration = RepairIteration(
            number=1, mode=RepairMode.PATCH, errors_before=(AMOUNT_ERROR,), errors_after=(AMOUNT_ERROR,),
            input_tokens=400, output_tokens=60,
        )
        result = RepairResult(ok=False, value={}, errors=(AMOUNT_ERROR,), initial_errors=(AMOUNT_ERROR,),
                              iterations=(iteration,))
        snap = snapshot_from_repair(2, "small-local", result, cost_fn)
        assert snap.cost_rub == pytest.approx(cost_fn("small-local", 400, 60))
        assert snap.model == "small-local"
        assert snap.errors == frozenset({("$.amount_gross", "amount_mismatch")})


# ----------------------------------------------------------------------------------------------------------------------
# Сквозные сценарии
# ----------------------------------------------------------------------------------------------------------------------

@pytest.mark.unit
class TestEndToEnd:
    def test_invalid_text_is_fixed_locally_without_second_llm_call(self):
        pipeline, llm, ledger = make_pipeline({"small-local": [FENCED_JSON]})

        result = pipeline.run(request(doc()))

        assert result.status == STATUS_OK
        assert result.value["amount_gross"] == 120000.0
        assert result.model == "small-local"
        assert llm.models == ["small-local"]                       # local repair бесплатен: второго вызова нет
        assert STEP_LOCAL_REPAIR in step_names(result)
        assert "local_repair" in ledger.report().by_stage
        assert not result.escalated

    def test_semantic_error_is_fixed_by_repair_loop_on_the_same_model(self):
        pipeline, llm, ledger = make_pipeline({"small-local": [BAD_JSON, PATCH_FIX]})

        result = pipeline.run(request(doc()))

        assert result.status == STATUS_OK
        assert result.value["amount_gross"] == 120000.0
        assert llm.models == ["small-local", "small-local"]        # генерация + один repair, без эскалации
        assert result.iterations == 2
        assert STEP_REPAIR in step_names(result)
        assert not result.escalated
        assert stage_rub(ledger, "repair") > 0
        assert stage_rub(ledger, STAGE_ESCALATION) == 0

    def test_repair_loop_that_does_not_converge_escalates_and_ends_in_dead_letter(self):
        looping = [BAD_JSON, PATCH_SAME]
        pipeline, llm, ledger = make_pipeline(
            {"small-local": looping, "mid-domestic": looping, "strong-default": looping}
        )
        req = request(doc())

        result = pipeline.run(req)

        assert result.status == STATUS_DEAD_LETTER
        assert result.value is None
        assert result.escalated
        assert "mid-domestic" in llm.models and "strong-default" in llm.models
        assert STEP_ESCALATE in step_names(result)
        assert result.dead_letter["action"] == "dead_letter"
        assert result.dead_letter["request_id"] == "r1"
        assert pipeline.dead_letters == [result.dead_letter]
        # деньги зацикленного запроса не потеряны: они лежат в журнале, а эскалации отдельным этапом
        assert stage_rub(ledger, STAGE_ESCALATION) > 0
        assert ledger.report().total_rub == pytest.approx(result.cost_rub)
        # невалидное в кеш не попадает
        cached = pipeline.deps.response_cache.lookup(req.text, cache_context(pipeline.config, req))
        assert cached.status == STATUS_MISS

    def test_critical_request_goes_to_human_review(self):
        looping = [BAD_JSON, PATCH_SAME]
        pipeline, _, _ = make_pipeline({"small-local": looping, "mid-domestic": looping, "strong-default": looping})

        result = pipeline.run(request(doc(), critical=True))

        assert result.status == STATUS_HUMAN_REVIEW
        assert result.dead_letter["action"] == "human_review"

    def test_escalation_to_stronger_model_can_succeed(self):
        pipeline, llm, ledger = make_pipeline(
            {"small-local": [BAD_JSON, PATCH_SAME], "mid-domestic": [GOOD_JSON]}
        )

        result = pipeline.run(request(doc()))

        assert result.status == STATUS_OK
        assert result.model == "mid-domestic"
        assert result.escalated
        assert llm.models[-1] == "mid-domestic"
        assert stage_rub(ledger, STAGE_ESCALATION) > 0             # первая генерация на новой модели — этап escalation


@pytest.mark.unit
class TestCache:
    def test_cache_hit_does_not_call_llm(self):
        pipeline, llm, ledger = make_pipeline({"small-local": [GOOD_JSON]})

        first = pipeline.run(request(doc(), request_id="r1"))
        second = pipeline.run(request(doc(), request_id="r2"))

        assert first.status == STATUS_OK and first.cache == CACHE_MISS
        assert second.status == STATUS_CACHE_HIT and second.cache == CACHE_HIT
        assert second.value == first.value
        assert second.model is None
        assert second.cost_rub == 0.0
        assert len(llm.calls) == 1                                 # второй раз модель не вызывалась
        assert "cache_hit" in ledger.report().by_stage

    def test_cache_is_partitioned_by_tenant(self):
        pipeline, llm, _ = make_pipeline({"small-local": [GOOD_JSON]})

        pipeline.run(PipelineRequest("r1", doc(), tenant="ladoga"))
        other = pipeline.run(PipelineRequest("r2", doc(), tenant="neva"))

        assert other.status == STATUS_OK                           # чужой тенант не получает чужой ответ
        assert len(llm.calls) == 2

    def test_semantic_cache_serves_paraphrase_of_a_question_but_never_documents(self):
        embedder = FakeEmbedder()
        semantic = SemanticAnswerCache(embedder, threshold=0.9)
        answer = json.dumps({"answer": "28 календарных дней"}, ensure_ascii=False)
        qa, qa_llm, _ = make_pipeline(
            {"small-local": [answer]}, cache=False, semantic_cache=semantic,
            document_model=AssistantAnswer, contract_name="assistant_answer",
        )

        first = qa.run(request("Сколько дней отпуска положено сотруднику", kind="question"))
        second = qa.run(request("Какова продолжительность отпуска сотрудника", request_id="r2", kind="question"))

        assert first.status == STATUS_OK
        assert second.status == STATUS_CACHE_HIT
        assert len(qa_llm.calls) == 1

        # документы идут только через точный кеш: эмбеддер на них не вызывается
        calls_before = embedder.calls
        docs, _, _ = make_pipeline({"small-local": [GOOD_JSON]}, semantic_cache=semantic)
        docs.run(request(doc(1), request_id="d1"))
        docs.run(request(doc(2), request_id="d2"))
        assert embedder.calls == calls_before


@pytest.mark.unit
class TestPersonalData:
    def test_personal_data_never_reaches_a_model_without_access(self):
        looping = [BAD_JSON, PATCH_SAME]
        # у strong-default «идеальный» ответ: если ПДн дойдёт туда, тест увидит и модель, и успех
        pipeline, llm, _ = make_pipeline(
            {"small-local": looping, "mid-domestic": looping, "strong-default": [GOOD_JSON]}
        )

        result = pipeline.run(request(doc(extra="Паспорт 4510 123456")))

        assert result.personal_data
        assert "strong-default" not in llm.models
        assert result.status == STATUS_DEAD_LETTER                 # лучше человек, чем нарушение 152-ФЗ
        allowed = {tier.model for tier in TIERS if tier.personal_data_allowed}
        assert set(llm.models) <= allowed

    def test_personal_data_is_not_cached(self):
        pipeline, llm, _ = make_pipeline({"small-local": [GOOD_JSON]})
        text = doc(extra="Паспорт 4510 123456")

        first = pipeline.run(request(text, request_id="r1"))
        second = pipeline.run(request(text, request_id="r2"))

        assert first.status == STATUS_OK and second.status == STATUS_OK
        assert first.cache == CACHE_BYPASS and second.cache == CACHE_BYPASS
        assert len(llm.calls) == 2                                 # ни чтения, ни записи

    def test_no_eligible_tier_refuses_before_any_call(self):
        only_strong = (ModelTier("strong-default", personal_data_allowed=False),)
        pipeline, llm, _ = make_pipeline({"strong-default": [GOOD_JSON]}, tiers=only_strong)

        result = pipeline.run(request(doc(extra="Паспорт 4510 123456")))

        assert result.status == STATUS_REFUSED
        assert result.reason == "no_eligible_tier"
        assert llm.calls == []

    def test_failing_detector_is_treated_as_personal_data(self):
        def broken(_: str) -> bool:
            raise RuntimeError("detector is down")

        pipeline, llm, _ = make_pipeline({"small-local": [GOOD_JSON]}, detector=broken)

        result = pipeline.run(request(doc()))

        assert result.personal_data
        assert result.cache == CACHE_BYPASS
        assert "strong-default" not in llm.models


@pytest.mark.unit
class TestEconomicsReport:
    def test_report_ties_ledger_unit_costs_and_roi(self):
        looping_then_ok = [BAD_JSON, PATCH_SAME]
        pipeline, llm, ledger = make_pipeline({
            # документы по порядку: чистый, local repair, repair loop, (кеш-попадание без вызова), эскалация
            "small-local": [GOOD_JSON, FENCED_JSON, BAD_JSON, PATCH_FIX, *looping_then_ok],
            "mid-domestic": [GOOD_JSON],
        })
        results = [
            pipeline.run(request(doc(1), request_id="a")),
            pipeline.run(request(doc(2), request_id="b")),
            pipeline.run(request(doc(3), request_id="c")),
            pipeline.run(request(doc(1), request_id="d")),          # повтор первого документа: кеш
            pipeline.run(request(doc(5), request_id="e")),
        ]
        assert [r.status for r in results] == [STATUS_OK, STATUS_OK, STATUS_OK, STATUS_CACHE_HIT, STATUS_OK]
        assert [r.escalated for r in results] == [False, False, False, False, True]

        report = pipeline.report(monthly_documents=3_000_000)

        assert report.documents == 5
        assert report.success_rate == pytest.approx(1.0)
        assert report.cache_hit_rate == pytest.approx(0.2)
        assert report.escalation_share == pytest.approx(0.2)
        # журнал и результаты сходятся копейка в копейку
        assert report.ledger.total_rub == pytest.approx(sum(r.cost_rub for r in results))
        assert report.cost_per_document_rub == pytest.approx(report.ledger.total_rub / 5)
        assert report.unit_costs.per_document == pytest.approx(report.cost_per_document_rub)
        stages = set(report.ledger.by_stage)
        assert {"generation", "local_repair", "repair", STAGE_ESCALATION, "cache_hit"} <= stages
        # ROI считается на месячный объём из тех же единичных затрат
        assert report.monthly is not None
        assert report.monthly.documents == 3_000_000
        assert report.monthly.cost_per_request_rub == pytest.approx(report.cost_per_document_rub, rel=0.01)

    def test_report_without_requests_is_an_error(self):
        pipeline, _, _ = make_pipeline({"small-local": [GOOD_JSON]})
        with pytest.raises(ValueError):
            pipeline.report()


@pytest.mark.integration
class TestWithRealProvider:
    """Нужны ключи провайдера и подключённый слой routing курса 5. Запускайте вручную."""

    def test_real_client(self):
        pytest.skip("Requires a real LLM client built on app/routing serve() — run manually")
