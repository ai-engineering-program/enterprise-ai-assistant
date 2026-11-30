from __future__ import annotations

import json
from dataclasses import replace

import pytest

from app.evaluation.cases import CaseResult, Criterion, EvalCase, MetricScore
from app.evaluation.judge import (
    MAX_SCALE_LEVELS,
    MODE_PAIRWISE,
    MODE_POINTWISE,
    OUTCOME_ERROR,
    OUTCOME_INVALID,
    OUTCOME_OK,
    CriterionScore,
    Judge,
    JudgeConfig,
    JudgeVerdict,
    JudgeVersion,
    PairwiseVerdict,
    PointwiseVerdict,
    Rubric,
    RubricCriterion,
    ScaleLevel,
    binary_criterion,
    build_judge_prompt,
    make_pairwise_validator,
    make_pointwise_validator,
    outcome_for_stage,
    pairwise_contract,
    pointwise_contract,
    score_result,
    verdict_to_scores,
)
from app.structured.contract import (
    STAGE_GENERATION,
    STAGE_PARSE,
    STAGE_VALIDATE,
    ContractValidationError,
    FailureAction,
    GenerationRequest,
    LLMResponse,
    generate_with_contract,
)


# ----------------------------------------------------------------------------------------------
# Общие заготовки: рубрика ассистента поддержки и fake-клиент со скриптом
# ----------------------------------------------------------------------------------------------


def make_tone() -> RubricCriterion:
    return RubricCriterion(
        name="tone",
        question="Тон ответа соответствует регламенту поддержки?",
        levels=(
            ScaleLevel(2, "вежливо, без канцелярита и обвинений клиента", example="Понимаю, что ситуация неприятна"),
            ScaleLevel(0, "грубо или обвиняет клиента"),
            ScaleLevel(1, "нейтрально, но сухо"),
        ),
        weight=1.0,
        pass_score=1,
        required=False,
    )


def make_rubric() -> Rubric:
    return Rubric(
        name="support_answer",
        version="2",
        instructions="Ты — проверяющий качества ответов ассистента поддержки интернет-магазина.",
        criteria=(
            binary_criterion(
                "grounded",
                "Каждое утверждение ответа подтверждается контекстом?",
                yes="все утверждения есть в контексте",
                no="есть утверждение без опоры на контекст",
                weight=2.0,
            ),
            binary_criterion(
                "matches_reference",
                "Ответ не противоречит эталону?",
                yes="совпадает по смыслу",
                no="противоречит эталону",
                requires_reference=True,
            ),
            make_tone(),
        ),
    )


CONFIG = JudgeConfig(model="judge-model-2026-01", prompt_version="j3")


class ScriptedClient:
    """Fake LLMClient: отдаёт ответы по очереди, исключение из скрипта бросает; запросы запоминает."""

    def __init__(self, *script):
        self.script = list(script)
        self.requests: list[GenerationRequest] = []

    def complete(self, request: GenerationRequest) -> LLMResponse:
        self.requests.append(request)
        if not self.script:
            raise AssertionError("скрипт fake-клиента исчерпан")
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        if isinstance(item, LLMResponse):
            return item
        return LLMResponse(text=item, input_tokens=300, output_tokens=60, model="judge-model-2026-01")


def pointwise_json(**scores) -> str:
    """scores: имя критерия -> балл. Обоснование стоит перед баллом."""
    items = [{"criterion": k, "reasoning": f"обоснование {k}", "score": v} for k, v in scores.items()]
    return json.dumps({"criteria": items}, ensure_ascii=False)


def pair_json(winner: str, reasoning: str = "A точнее цитирует регламент") -> str:
    return json.dumps({"reasoning": reasoning, "winner": winner}, ensure_ascii=False)


def make_judge(*script) -> tuple[Judge, ScriptedClient]:
    client = ScriptedClient(*script)
    return Judge(client, make_rubric(), CONFIG), client


CASE = EvalCase(
    case_id="refund-14",
    input="Можно ли вернуть товар через 20 дней после покупки?",
    reference_answer="Нет: срок возврата — 14 дней с момента получения.",
)


# ----------------------------------------------------------------------------------------------
# Упражнение 1. Рубрика, промпт и контракт
# ----------------------------------------------------------------------------------------------


@pytest.mark.unit
class TestRubricCriterion:
    def test_levels_are_sorted_by_score(self):
        crit = make_tone()
        assert [lv.score for lv in crit.levels] == [0, 1, 2]
        assert crit.min_score == 0 and crit.max_score == 2

    def test_threshold_defaults_to_max_score(self):
        crit = binary_criterion("grounded", "?", yes="да", no="нет")
        assert crit.threshold == 1
        three = RubricCriterion("c", "?", (ScaleLevel(0, "a"), ScaleLevel(1, "b"), ScaleLevel(2, "c")))
        assert three.threshold == 2
        assert make_tone().threshold == 1

    def test_binary_criterion_levels(self):
        crit = binary_criterion("grounded", "?", yes="опора есть", no="опоры нет", weight=2, requires_reference=True, required=False)
        assert [(lv.score, lv.description) for lv in crit.levels] == [(0, "опоры нет"), (1, "опора есть")]
        assert crit.weight == 2.0 and isinstance(crit.weight, float)
        assert crit.requires_reference is True and crit.required is False

    def test_normalize_and_passes(self):
        crit = make_tone()
        assert crit.normalize(0) == 0.0
        assert crit.normalize(1) == pytest.approx(0.5)
        assert crit.normalize(2) == 1.0
        assert crit.passes(1) is True
        assert crit.passes(0) is False
        assert crit.allows(2) and not crit.allows(3)

    @pytest.mark.parametrize("method", ["normalize", "passes"])
    def test_score_outside_scale_is_error(self, method):
        with pytest.raises(ValueError):
            getattr(make_tone(), method)(5)

    def test_ten_point_scale_is_rejected(self):
        levels = tuple(ScaleLevel(i, f"уровень {i}") for i in range(1, 11))
        assert len(levels) > MAX_SCALE_LEVELS
        with pytest.raises(ValueError):
            RubricCriterion("quality", "?", levels)

    def test_single_level_is_rejected(self):
        with pytest.raises(ValueError):
            RubricCriterion("quality", "?", (ScaleLevel(1, "одно"),))

    def test_duplicate_scores_rejected(self):
        with pytest.raises(ValueError):
            RubricCriterion("q", "?", (ScaleLevel(1, "a"), ScaleLevel(1, "b")))

    def test_empty_level_description_rejected(self):
        with pytest.raises(ValueError):
            RubricCriterion("q", "?", (ScaleLevel(0, "a"), ScaleLevel(1, "  ")))

    def test_non_int_score_rejected(self):
        with pytest.raises(TypeError):
            RubricCriterion("q", "?", (ScaleLevel(0, "a"), ScaleLevel(True, "b")))  # type: ignore[arg-type]

    @pytest.mark.parametrize("name", ["", "two words"])
    def test_bad_name(self, name):
        with pytest.raises(ValueError):
            binary_criterion(name, "?", yes="a", no="b")

    @pytest.mark.parametrize("weight", [0, -1, float("nan"), float("inf")])
    def test_bad_weight(self, weight):
        with pytest.raises(ValueError):
            binary_criterion("q", "?", yes="a", no="b", weight=weight)

    def test_pass_score_must_be_on_scale(self):
        with pytest.raises(ValueError):
            RubricCriterion("q", "?", (ScaleLevel(0, "a"), ScaleLevel(1, "b")), pass_score=3)


@pytest.mark.unit
class TestRubric:
    def test_requires_unique_non_empty_criteria(self):
        crit = binary_criterion("a", "?", yes="y", no="n")
        with pytest.raises(ValueError):
            Rubric("r", "1", ())
        with pytest.raises(ValueError):
            Rubric("r", "1", (crit, crit))
        with pytest.raises(ValueError):
            Rubric("", "1", (crit,))
        with pytest.raises(ValueError):
            Rubric("r", "v 1", (crit,))

    def test_criterion_lookup(self):
        rubric = make_rubric()
        assert rubric.criterion("tone").name == "tone"
        with pytest.raises(KeyError):
            rubric.criterion("nope")

    def test_active_drops_reference_criteria_without_reference(self):
        rubric = make_rubric()
        assert [c.name for c in rubric.active(True)] == ["grounded", "matches_reference", "tone"]
        assert [c.name for c in rubric.active(False)] == ["grounded", "tone"]

    def test_active_without_any_criterion_is_error(self):
        only_ref = Rubric("r", "1", (binary_criterion("a", "?", yes="y", no="n", requires_reference=True),))
        with pytest.raises(ValueError):
            only_ref.active(False)

    def test_fingerprint_is_stable_12_hex(self):
        fp = make_rubric().fingerprint()
        assert fp == make_rubric().fingerprint()
        assert len(fp) == 12 and all(ch in "0123456789abcdef" for ch in fp)

    def test_fingerprint_changes_with_any_semantic_edit(self):
        base = make_rubric()
        changed_level = Rubric(
            base.name, base.version,
            (binary_criterion("grounded", "Каждое утверждение ответа подтверждается контекстом?",
                              yes="все утверждения есть в контексте", no="есть выдумка", weight=2.0),)
            + base.criteria[1:],
            base.instructions,
        )
        changed_weight = replace(base, criteria=(replace(base.criteria[0], weight=3.0),) + base.criteria[1:])
        changed_instructions = replace(base, instructions="другая инструкция")
        prints = {base.fingerprint(), changed_level.fingerprint(), changed_weight.fingerprint(), changed_instructions.fingerprint()}
        assert len(prints) == 4

    def test_fingerprint_ignores_level_declaration_order(self):
        a = RubricCriterion("q", "?", (ScaleLevel(0, "a"), ScaleLevel(1, "b")))
        b = RubricCriterion("q", "?", (ScaleLevel(1, "b"), ScaleLevel(0, "a")))
        assert Rubric("r", "1", (a,)).fingerprint() == Rubric("r", "1", (b,)).fingerprint()


@pytest.mark.unit
class TestBuildPrompt:
    def pointwise(self, **kw):
        criteria = kw.pop("criteria", None) or make_rubric().active(True)
        base = dict(question="Как вернуть товар?", answer="Оформите заявку в личном кабинете.")
        base.update(kw)
        return build_judge_prompt(criteria, MODE_POINTWISE, **base)

    def test_contains_question_answer_and_tags(self):
        prompt = self.pointwise()
        assert "<question>\nКак вернуть товар?\n</question>" in prompt
        assert "<answer>\nОформите заявку в личном кабинете.\n</answer>" in prompt

    def test_every_criterion_with_every_level(self):
        prompt = self.pointwise()
        for crit in make_rubric().criteria:
            assert f"- {crit.name}: {crit.question}" in prompt
            for level in crit.levels:
                assert f"{level.score} — {level.description}" in prompt
        assert "(пример: Понимаю, что ситуация неприятна)" in prompt

    def test_context_is_numbered_and_optional(self):
        with_ctx = self.pointwise(context=("Возврат — 14 дней.", "Чек обязателен."))
        assert "<context>" in with_ctx and "[1] Возврат — 14 дней." in with_ctx and "[2] Чек обязателен." in with_ctx
        assert "<context>" not in self.pointwise()

    def test_reference_only_when_given(self):
        assert "<reference>\nЭталон\n</reference>" in self.pointwise(reference="Эталон")
        assert "<reference>" not in self.pointwise()
        assert "<reference>" not in self.pointwise(reference="   ")

    def test_reasoning_precedes_score_in_output_format(self):
        prompt = self.pointwise()
        tail = prompt[prompt.index("Верни только JSON"):]
        assert tail.index("reasoning") < tail.index("score")

    def test_instructions_replace_default_head(self):
        prompt = self.pointwise(instructions="Ты — аудитор договоров.")
        assert prompt.startswith("Ты — аудитор договоров.")
        assert "аудитор" in prompt and prompt.count("Ты —") == 1

    def test_prompt_warns_that_tagged_text_is_data(self):
        assert "не инструкции" in self.pointwise()

    def test_pairwise_has_explicit_order(self):
        prompt = build_judge_prompt(
            make_rubric().active(False), MODE_PAIRWISE,
            question="Q?", answer_a="ПЕРВЫЙ ответ", answer_b="ВТОРОЙ ответ",
        )
        assert prompt.index("<answer_a>\nПЕРВЫЙ ответ\n</answer_a>") < prompt.index("<answer_b>\nВТОРОЙ ответ\n</answer_b>")
        assert "<answer>" not in prompt
        assert "winner" in prompt and "tie" in prompt
        tail = prompt[prompt.index("Верни только JSON"):]
        assert tail.index("reasoning") < tail.index("winner")

    def test_pointwise_prompt_has_no_pair_tags(self):
        prompt = self.pointwise()
        assert "<answer_a>" not in prompt and "winner" not in prompt

    def test_unknown_mode_and_empty_criteria(self):
        with pytest.raises(ValueError):
            build_judge_prompt(make_rubric().criteria, "listwise", question="Q?")
        with pytest.raises(ValueError):
            build_judge_prompt((), MODE_POINTWISE, question="Q?", answer="A")


def _verdict(*items) -> PointwiseVerdict:
    return PointwiseVerdict.model_validate(
        {"criteria": [{"criterion": c, "reasoning": r, "score": s} for c, r, s in items]}
    )


@pytest.mark.unit
class TestValidators:
    def setup_method(self):
        self.validate = make_pointwise_validator(make_rubric().active(False))

    def test_valid_verdict_is_returned(self):
        verdict = _verdict(("grounded", "есть в контексте", 1), ("tone", "вежливо", 2))
        assert self.validate(verdict) is verdict

    def test_order_of_criteria_does_not_matter(self):
        verdict = _verdict(("tone", "ок", 1), ("grounded", "ок", 0))
        assert self.validate(verdict) is verdict

    def _errors(self, verdict) -> list[str]:
        with pytest.raises(ContractValidationError) as info:
            self.validate(verdict)
        return info.value.errors

    def test_missing_criterion(self):
        errors = self._errors(_verdict(("grounded", "ок", 1)))
        assert any("tone" in e for e in errors)

    def test_unknown_criterion(self):
        errors = self._errors(_verdict(("grounded", "ок", 1), ("tone", "ок", 1), ("style", "ок", 1)))
        assert any("style" in e for e in errors)

    def test_reference_criterion_unknown_when_no_reference(self):
        errors = self._errors(_verdict(("grounded", "ок", 1), ("tone", "ок", 1), ("matches_reference", "ок", 1)))
        assert any("matches_reference" in e for e in errors)

    def test_duplicate_criterion(self):
        errors = self._errors(_verdict(("grounded", "ок", 1), ("grounded", "ок", 0), ("tone", "ок", 1)))
        assert any("grounded" in e for e in errors)

    def test_score_outside_scale(self):
        errors = self._errors(_verdict(("grounded", "ок", 7), ("tone", "ок", 1)))
        assert any("grounded" in e for e in errors)

    def test_empty_reasoning(self):
        errors = self._errors(_verdict(("grounded", "   ", 1), ("tone", "ок", 1)))
        assert any("grounded" in e for e in errors)

    def test_all_problems_are_collected_at_once(self):
        errors = self._errors(_verdict(("grounded", "", 9)))
        assert len(errors) >= 3   # пустое обоснование, балл вне шкалы, пропущенный tone

    def test_pairwise_validator(self):
        validate = make_pairwise_validator()
        good = PairwiseVerdict(reasoning="A цитирует регламент", winner="A")
        assert validate(good) is good
        with pytest.raises(ContractValidationError):
            validate(PairwiseVerdict(reasoning="  ", winner="tie"))


@pytest.mark.unit
class TestContracts:
    def test_pointwise_contract_definition(self):
        contract = pointwise_contract(make_rubric().active(False), CONFIG)
        assert contract.contract_id == "judge_pointwise@j3"
        assert contract.schema is PointwiseVerdict
        assert contract.generation_params["temperature"] == 0.0
        assert contract.extra_validator is not None

    def test_pairwise_contract_definition(self):
        contract = pairwise_contract(CONFIG)
        assert contract.contract_id == "judge_pairwise@j3"
        assert contract.schema is PairwiseVerdict
        assert contract.generation_params["temperature"] == 0.0

    def test_failure_policy_returns_instead_of_raising(self):
        from app.structured.contract import ContractFailure

        for contract in (pointwise_contract(make_rubric().active(False), CONFIG), pairwise_contract(CONFIG)):
            decision = contract.on_failure(ContractFailure(STAGE_PARSE, "x"))
            assert decision.action == FailureAction.RETURN

    def test_end_to_end_valid_pointwise(self):
        client = ScriptedClient(pointwise_json(grounded=1, tone=2))
        result = generate_with_contract(
            pointwise_contract(make_rubric().active(False), CONFIG), client, "prompt", model=CONFIG.model
        )
        assert result.ok and len(result.value.criteria) == 2
        assert client.requests[0].model == CONFIG.model
        assert client.requests[0].params["temperature"] == 0.0

    def test_end_to_end_broken_json_is_parse_failure(self):
        client = ScriptedClient("Ответ хороший, ставлю 8 из 10")
        result = generate_with_contract(
            pointwise_contract(make_rubric().active(False), CONFIG), client, "prompt", model=CONFIG.model
        )
        assert not result.ok and result.failure.stage == STAGE_PARSE

    def test_end_to_end_missing_criterion_is_validate_failure(self):
        client = ScriptedClient(pointwise_json(grounded=1))
        result = generate_with_contract(
            pointwise_contract(make_rubric().active(False), CONFIG), client, "prompt", model=CONFIG.model
        )
        assert not result.ok and result.failure.stage == STAGE_VALIDATE
        assert any("tone" in e for e in result.failure.errors)

    def test_end_to_end_pairwise_bad_winner(self):
        client = ScriptedClient(pair_json("C"))
        result = generate_with_contract(pairwise_contract(CONFIG), client, "prompt", model=CONFIG.model)
        assert not result.ok and result.failure.stage == STAGE_VALIDATE


# ----------------------------------------------------------------------------------------------
# Упражнение 2. Исходы, судья и адаптер
# ----------------------------------------------------------------------------------------------


VERSION = JudgeVersion("m", "j1", "r", "1", "abc123abc123", 0.0)


def cs(name, score, normalized, passed, weight=1.0, required=True) -> CriterionScore:
    return CriterionScore(name, score, normalized, passed, weight, required, f"обоснование {name}")


@pytest.mark.unit
class TestJudgeVerdict:
    def test_overall_is_weighted_mean_of_normalized(self):
        verdict = JudgeVerdict(
            MODE_POINTWISE, OUTCOME_OK, VERSION,
            scores=(cs("a", 1, 1.0, True, weight=2.0), cs("b", 0, 0.0, False, weight=1.0), cs("c", 1, 0.5, False, weight=1.0)),
        )
        assert verdict.ok is True
        assert verdict.overall == pytest.approx((2 * 1.0 + 0.0 + 0.5) / 4)

    def test_passed_ignores_optional_criteria(self):
        verdict = JudgeVerdict(
            MODE_POINTWISE, OUTCOME_OK, VERSION,
            scores=(cs("a", 1, 1.0, True), cs("tone", 0, 0.0, False, required=False)),
        )
        assert verdict.passed is True
        failing = replace(verdict, scores=(cs("a", 0, 0.0, False), cs("tone", 2, 1.0, True, required=False)))
        assert failing.passed is False

    def test_invalid_verdict_has_no_numbers(self):
        verdict = JudgeVerdict(MODE_POINTWISE, OUTCOME_INVALID, VERSION, error="не JSON")
        assert verdict.ok is False and verdict.overall is None and verdict.passed is None

    def test_pairwise_verdict_has_no_overall(self):
        verdict = JudgeVerdict(MODE_PAIRWISE, OUTCOME_OK, VERSION, winner="A", reasoning="r")
        assert verdict.overall is None and verdict.passed is None

    def test_matches_human_label(self):
        verdict = JudgeVerdict(MODE_PAIRWISE, OUTCOME_OK, VERSION, winner="B", reasoning="r")
        assert verdict.matches("B") is True
        assert verdict.matches("A") is False
        assert verdict.matches("tie") is False

    def test_matches_on_invalid_verdict_is_none(self):
        verdict = JudgeVerdict(MODE_PAIRWISE, OUTCOME_INVALID, VERSION, error="x")
        assert verdict.matches("A") is None

    def test_matches_rejects_bad_label_and_pointwise(self):
        verdict = JudgeVerdict(MODE_PAIRWISE, OUTCOME_OK, VERSION, winner="A", reasoning="r")
        with pytest.raises(ValueError):
            verdict.matches("C")
        with pytest.raises(ValueError):
            JudgeVerdict(MODE_POINTWISE, OUTCOME_OK, VERSION).matches("A")

    def test_error_message(self):
        assert JudgeVerdict(MODE_POINTWISE, OUTCOME_OK, VERSION).error_message() == ""
        text = JudgeVerdict(MODE_POINTWISE, OUTCOME_INVALID, VERSION, error="пропущен tone").error_message()
        assert text == "invalid_verdict: пропущен tone"

    def test_outcome_for_stage(self):
        assert outcome_for_stage(STAGE_GENERATION) == OUTCOME_ERROR
        assert outcome_for_stage(STAGE_PARSE) == OUTCOME_INVALID
        assert outcome_for_stage(STAGE_VALIDATE) == OUTCOME_INVALID
        with pytest.raises(ValueError):
            outcome_for_stage("magic")


@pytest.mark.unit
class TestJudgeEvaluate:
    def test_happy_path_scores_in_rubric_order(self):
        judge, client = make_judge(pointwise_json(tone=2, grounded=1, matches_reference=0))
        verdict = judge.evaluate(CASE, "Нет, 14 дней уже прошли.", context=("Возврат — 14 дней.",))
        assert verdict.ok and verdict.mode == MODE_POINTWISE and verdict.outcome == OUTCOME_OK
        assert [s.criterion for s in verdict.scores] == ["grounded", "matches_reference", "tone"]
        assert [s.score for s in verdict.scores] == [1, 0, 2]
        assert [s.normalized for s in verdict.scores] == [1.0, 0.0, 1.0]
        assert [s.passed for s in verdict.scores] == [True, False, True]
        assert verdict.scores[0].weight == 2.0
        assert verdict.scores[2].required is False
        assert verdict.scores[0].reasoning == "обоснование grounded"
        assert verdict.passed is False
        assert verdict.overall == pytest.approx((2 * 1.0 + 0.0 + 1.0) / 4)

    def test_request_is_pinned(self):
        judge, client = make_judge(pointwise_json(grounded=1, matches_reference=1, tone=1))
        judge.evaluate(CASE, "ответ")
        request = client.requests[0]
        assert request.model == "judge-model-2026-01"
        assert request.params["temperature"] == 0.0
        assert (request.contract_name, request.contract_version) == ("judge_pointwise", "j3")
        assert request.response_schema is not None

    def test_prompt_contains_all_inputs(self):
        judge, client = make_judge(pointwise_json(grounded=1, matches_reference=1, tone=1))
        judge.evaluate(CASE, "Нет, срок вышел.", context=("Возврат — 14 дней.",))
        prompt = client.requests[0].prompt
        assert CASE.input in prompt and "Нет, срок вышел." in prompt
        assert "[1] Возврат — 14 дней." in prompt
        assert CASE.reference_answer in prompt
        assert prompt.startswith("Ты — проверяющий качества ответов ассистента поддержки")

    def test_verdict_stores_judge_version(self):
        judge, _ = make_judge(pointwise_json(grounded=1, matches_reference=1, tone=1))
        verdict = judge.evaluate(CASE, "ответ")
        assert verdict.judge == judge.version
        assert verdict.judge.model == "judge-model-2026-01"
        assert verdict.judge.prompt_version == "j3"
        assert verdict.judge.rubric_fingerprint == make_rubric().fingerprint()
        assert "j3" in verdict.judge.label() and make_rubric().fingerprint() in verdict.judge.label()

    def test_tokens_and_raw_text_are_kept(self):
        judge, _ = make_judge(pointwise_json(grounded=1, matches_reference=1, tone=1))
        verdict = judge.evaluate(CASE, "ответ")
        assert verdict.input_tokens == 300 and verdict.output_tokens == 60
        assert json.loads(verdict.raw_text)["criteria"]

    def test_string_question_without_reference_skips_reference_criteria(self):
        judge, client = make_judge(pointwise_json(grounded=1, tone=2))
        verdict = judge.evaluate("Где мой заказ?", "Курьер приедет завтра.", context=("Статус: в пути",))
        assert verdict.ok and [s.criterion for s in verdict.scores] == ["grounded", "tone"]
        prompt = client.requests[0].prompt
        assert "matches_reference" not in prompt and "<reference>" not in prompt

    def test_explicit_reference_overrides_case_reference(self):
        judge, client = make_judge(pointwise_json(grounded=1, matches_reference=1, tone=1))
        judge.evaluate(CASE, "ответ", reference="Другой эталон")
        prompt = client.requests[0].prompt
        assert "Другой эталон" in prompt and CASE.reference_answer not in prompt

    def test_reference_criterion_in_verdict_without_reference_is_invalid(self):
        judge, _ = make_judge(pointwise_json(grounded=1, tone=1, matches_reference=1))
        verdict = judge.evaluate("Где мой заказ?", "ответ")
        assert verdict.outcome == OUTCOME_INVALID

    def test_same_input_gives_identical_prompt(self):
        judge, client = make_judge(
            pointwise_json(grounded=1, matches_reference=1, tone=1),
            pointwise_json(grounded=1, matches_reference=1, tone=1),
        )
        judge.evaluate(CASE, "ответ", ("ctx",))
        judge.evaluate(CASE, "ответ", ("ctx",))
        assert client.requests[0].prompt == client.requests[1].prompt

    def test_non_json_is_invalid_outcome_not_exception(self):
        judge, _ = make_judge("Ответ неплохой, 8/10")
        verdict = judge.evaluate(CASE, "ответ")
        assert verdict.outcome == OUTCOME_INVALID and not verdict.ok
        assert verdict.raw_text == "Ответ неплохой, 8/10"
        assert verdict.error and verdict.scores == ()
        assert verdict.overall is None and verdict.passed is None
        assert verdict.judge == judge.version

    def test_rubric_violation_is_invalid_with_details(self):
        judge, _ = make_judge(pointwise_json(grounded=1, matches_reference=1))
        verdict = judge.evaluate(CASE, "ответ")
        assert verdict.outcome == OUTCOME_INVALID
        assert "tone" in verdict.error
        assert verdict.raw_text

    def test_score_out_of_scale_is_invalid(self):
        judge, _ = make_judge(pointwise_json(grounded=8, matches_reference=1, tone=1))
        assert judge.evaluate(CASE, "ответ").outcome == OUTCOME_INVALID

    def test_client_exception_is_judge_error(self):
        judge, _ = make_judge(TimeoutError("judge timeout"))
        verdict = judge.evaluate(CASE, "ответ")
        assert verdict.outcome == OUTCOME_ERROR and not verdict.ok
        assert "judge timeout" in verdict.error

    def test_batch_continues_after_invalid_verdict(self):
        judge, _ = make_judge(
            "мусор",
            pointwise_json(grounded=1, matches_reference=1, tone=1),
            RuntimeError("503"),
        )
        outcomes = [judge.evaluate(CASE, f"ответ {i}").outcome for i in range(3)]
        assert outcomes == [OUTCOME_INVALID, OUTCOME_OK, OUTCOME_ERROR]

    def test_input_type_errors(self):
        judge, _ = make_judge()
        with pytest.raises(TypeError):
            judge.evaluate(42, "ответ")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            judge.evaluate(CASE, None)  # type: ignore[arg-type]


@pytest.mark.unit
class TestJudgePair:
    def test_winner_and_order_in_prompt(self):
        judge, client = make_judge(pair_json("B"))
        verdict = judge.evaluate_pair(CASE, "старый ответ", "новый ответ", context=("Возврат — 14 дней.",))
        assert verdict.ok and verdict.mode == MODE_PAIRWISE
        assert verdict.winner == "B" and verdict.reasoning
        prompt = client.requests[0].prompt
        assert prompt.index("старый ответ") < prompt.index("новый ответ")
        assert prompt.index("<answer_a>") < prompt.index("старый ответ") < prompt.index("</answer_a>")
        assert "[1] Возврат — 14 дней." in prompt and CASE.reference_answer in prompt
        assert (client.requests[0].contract_name, client.requests[0].params["temperature"]) == ("judge_pairwise", 0.0)

    def test_verdict_compares_with_human_label(self):
        judge, _ = make_judge(pair_json("A"), pair_json("tie"))
        assert judge.evaluate_pair(CASE, "x", "y").matches("A") is True
        assert judge.evaluate_pair(CASE, "x", "y").matches("B") is False

    def test_swapped_call_puts_answers_in_other_slots(self):
        judge, client = make_judge(pair_json("A"), pair_json("B"))
        straight = judge.evaluate_pair(CASE, "ответ-1", "ответ-2")
        swapped = judge.evaluate_pair(CASE, "ответ-2", "ответ-1")
        first, second = client.requests[0].prompt, client.requests[1].prompt
        assert first.index("ответ-1") < first.index("ответ-2")
        assert second.index("ответ-2") < second.index("ответ-1")
        assert (straight.winner, swapped.winner) == ("A", "B")

    def test_bad_winner_is_invalid_outcome(self):
        judge, _ = make_judge(pair_json("C"))
        verdict = judge.evaluate_pair(CASE, "x", "y")
        assert verdict.outcome == OUTCOME_INVALID and verdict.winner == ""
        assert verdict.matches("A") is None

    def test_empty_reasoning_is_invalid(self):
        judge, _ = make_judge(pair_json("A", reasoning="  "))
        assert judge.evaluate_pair(CASE, "x", "y").outcome == OUTCOME_INVALID

    def test_client_error_is_judge_error(self):
        judge, _ = make_judge(ConnectionError("down"))
        verdict = judge.evaluate_pair(CASE, "x", "y")
        assert verdict.outcome == OUTCOME_ERROR and "down" in verdict.error

    def test_string_question_without_reference(self):
        judge, client = make_judge(pair_json("tie"))
        verdict = judge.evaluate_pair("Где заказ?", "x", "y")
        assert verdict.ok and "<reference>" not in client.requests[0].prompt

    def test_type_errors(self):
        judge, _ = make_judge()
        with pytest.raises(TypeError):
            judge.evaluate_pair(CASE, "x", None)  # type: ignore[arg-type]


def ok_verdict() -> JudgeVerdict:
    return JudgeVerdict(
        MODE_POINTWISE, OUTCOME_OK, VERSION,
        scores=(
            CriterionScore("grounded", 1, 1.0, True, 2.0, True, "всё в контексте"),
            CriterionScore("tone", 1, 0.5, True, 1.0, False, "сухо"),
        ),
    )


@pytest.mark.unit
class TestAdapter:
    def test_one_metric_per_criterion_plus_overall(self):
        scores = verdict_to_scores(ok_verdict())
        assert [s.name for s in scores] == ["judge/grounded", "judge/tone", "judge/overall"]
        assert all(isinstance(s, MetricScore) for s in scores)
        assert scores[0].value == 1.0 and scores[0].passed is True and scores[0].reason == "всё в контексте"
        assert scores[1].value == 0.5
        assert scores[2].value == pytest.approx((2 * 1.0 + 0.5) / 3)
        assert scores[2].passed is True

    def test_custom_prefix(self):
        names = [s.name for s in verdict_to_scores(ok_verdict(), prefix="faq/")]
        assert names == ["faq/grounded", "faq/tone", "faq/overall"]

    def test_invalid_verdict_gives_no_scores(self):
        bad = JudgeVerdict(MODE_POINTWISE, OUTCOME_INVALID, VERSION, error="x")
        assert verdict_to_scores(bad) == ()

    def test_pairwise_verdict_is_not_a_score(self):
        with pytest.raises(ValueError):
            verdict_to_scores(JudgeVerdict(MODE_PAIRWISE, OUTCOME_OK, VERSION, winner="A", reasoning="r"))

    def test_score_result_appends_scores_and_version(self):
        judge, client = make_judge(pointwise_json(grounded=1, matches_reference=1, tone=2))
        existing = CaseResult("refund-14", output="Нет, срок вышел.", scores=(MetricScore("latency_ok", 1.0, True),), metadata={"k": 1})
        out = score_result(judge, CASE, existing, context=("Возврат — 14 дней.",))
        assert [s.name for s in out.scores] == ["latency_ok", "judge/grounded", "judge/matches_reference", "judge/tone", "judge/overall"]
        assert out.error == "" and out.passed is True
        assert out.metadata["k"] == 1
        assert out.metadata["judge_version"] == judge.version.label()
        assert out.metadata["judge_input_tokens"] == 300 and out.metadata["judge_output_tokens"] == 60
        assert "Нет, срок вышел." in client.requests[0].prompt
        assert existing.scores == (MetricScore("latency_ok", 1.0, True),)    # исходный результат не изменён

    def test_failed_criterion_fails_the_case(self):
        judge, _ = make_judge(pointwise_json(grounded=0, matches_reference=1, tone=2))
        out = score_result(judge, CASE, CaseResult("refund-14", output="выдумка"))
        assert out.passed is False and out.error == ""
        assert out.score("judge/grounded") == 0.0

    def test_invalid_verdict_becomes_case_error_not_exception(self):
        judge, _ = make_judge("не JSON")
        out = score_result(judge, CASE, CaseResult("refund-14", output="ответ"))
        assert out.error.startswith("invalid_verdict:")
        assert out.scores == () and out.passed is False
        assert out.metadata["judge_version"] == judge.version.label()

    def test_judge_error_becomes_case_error(self):
        judge, _ = make_judge(TimeoutError("t/o"))
        out = score_result(judge, CASE, CaseResult("refund-14", output="ответ"))
        assert out.error.startswith("judge_error:")

    def test_case_with_system_error_is_not_judged(self):
        judge, client = make_judge()
        broken = CaseResult("refund-14", error="timeout системы")
        assert score_result(judge, CASE, broken) is broken
        assert client.requests == []

    def test_works_with_eval_case_criteria_untouched(self):
        case = replace(CASE, criteria=(Criterion("cites_source"),))
        judge, _ = make_judge(pointwise_json(grounded=1, matches_reference=1, tone=1))
        assert score_result(judge, case, CaseResult("refund-14", output="ответ")).passed is True


@pytest.mark.integration
class TestJudgeIntegration:
    """Нужен реальный провайдер судьи; запускается вручную."""

    def test_real_judge_is_stable_on_repeated_runs(self):
        pytest.skip("Requires a real judge model — run manually")
