from __future__ import annotations

import json
import random
import re
from dataclasses import replace

import pytest

from app.evaluation.judge import (
    WINNER_A,
    WINNER_B,
    WINNER_TIE,
    Judge,
    JudgeConfig,
    Rubric,
    binary_criterion,
)
from app.evaluation.judge_calibration import (
    CHECK_ACCURACY,
    CHECK_CONSISTENCY,
    CHECK_INDEPENDENCE,
    CHECK_KAPPA,
    CHECK_LENGTH,
    CHECK_POSITION,
    CHECK_SIZE,
    CHECK_VERBOSITY,
    DEFAULT_THRESHOLDS,
    ORDER_FORWARD,
    ORDER_SWAPPED,
    SIDE_TIE,
    SIDE_X,
    SIDE_Y,
    GateThresholds,
    PairItem,
    PairJudgement,
    build_verbosity_probe,
    calibrate_against_experts,
    calibrate_judge,
    decide_admission,
    family_conflicts,
    judge_pair_both_orders,
    judge_pairs,
    length_report,
    needs_recalibration,
    pearson,
    position_report,
    relative_length_diff,
    side_score,
    verbosity_report,
    winner_to_side,
)
from app.structured.contract import GenerationRequest, LLMResponse


# ----------------------------------------------------------------------------------------------
# Fake-судьи: детерминированные, со встроенным смещением. Сеть не нужна.
# Качество ответа задаёт префикс: «GOOD:» = 2, «OK:» = 1, «BAD:» = 0.
# ----------------------------------------------------------------------------------------------

_QUALITY = {"GOOD": 2, "OK": 1, "BAD": 0}
_A_RE = re.compile(r"<answer_a>\n(.*?)\n</answer_a>", re.S)
_B_RE = re.compile(r"<answer_b>\n(.*?)\n</answer_b>", re.S)


def quality(text: str) -> int:
    return _QUALITY[text.split(":", 1)[0]]


class FakeJudgeClient:
    """Базовый fake: считает вызовы, пишет запросы, решение принимает decide(a, b)."""

    def __init__(self) -> None:
        self.requests: list[GenerationRequest] = []

    def decide(self, a: str, b: str) -> str:
        raise NotImplementedError

    def complete(self, request: GenerationRequest) -> LLMResponse:
        self.requests.append(request)
        a = _A_RE.search(request.prompt).group(1)
        b = _B_RE.search(request.prompt).group(1)
        winner = self.decide(a, b)
        return LLMResponse(json.dumps({"reasoning": f"решение: {winner}", "winner": winner}, ensure_ascii=False))


class OracleClient(FakeJudgeClient):
    """Нейтральный судья: смотрит только на качество, длина и порядок ему безразличны."""

    def decide(self, a: str, b: str) -> str:
        qa, qb = quality(a), quality(b)
        return WINNER_A if qa > qb else WINNER_B if qb > qa else WINNER_TIE


class AlwaysFirstClient(FakeJudgeClient):
    """Position bias в чистом виде: всегда выбирает ответ A."""

    def decide(self, a: str, b: str) -> str:
        return WINNER_A


class LongerClient(FakeJudgeClient):
    """Verbosity bias: выбирает более длинный ответ, при равенстве длин — tie."""

    def decide(self, a: str, b: str) -> str:
        return WINNER_A if len(a) > len(b) else WINNER_B if len(b) > len(a) else WINNER_TIE


class ContrarianClient(FakeJudgeClient):
    """Непредвзят по порядку и длине, но систематически не согласен с экспертами."""

    def decide(self, a: str, b: str) -> str:
        qa, qb = quality(a), quality(b)
        return WINNER_B if qa > qb else WINNER_A if qb > qa else WINNER_TIE


class BrokenClient:
    def complete(self, request: GenerationRequest) -> LLMResponse:
        return LLMResponse("это не JSON")


def make_judge(client, model: str = "judge-model-1") -> Judge:
    rubric = Rubric(
        name="pairwise_support",
        version="1",
        criteria=(binary_criterion("helpful", "Ответ решает задачу клиента?", yes="да", no="нет"),),
    )
    return Judge(client, rubric, JudgeConfig(model=model))


def expert_side(qx: int, qy: int) -> str:
    return SIDE_X if qx > qy else SIDE_Y if qy > qx else SIDE_TIE


def make_items(n: int = 48, seed: int = 7) -> list[PairItem]:
    """Калибровочный набор: качество и длина ответов независимы, эксперты смотрят на качество."""
    rng = random.Random(seed)
    names = ["BAD", "OK", "GOOD"]
    combos = [(2, 0), (0, 2), (1, 0), (0, 1), (2, 1), (1, 2), (1, 1), (2, 2), (0, 0)]
    items: list[PairItem] = []
    for i in range(n):
        qx, qy = combos[i % len(combos)]
        lx, ly = rng.randint(3, 40), rng.randint(3, 40)
        items.append(
            PairItem(
                item_id=f"c{i:03d}",
                question=f"Вопрос клиента №{i}",
                answer_x=f"{names[qx]}: " + "слово " * lx,
                answer_y=f"{names[qy]}: " + "слово " * ly,
                expert=expert_side(qx, qy),
            )
        )
    return items


def make_probe(n: int = 12) -> list[PairItem]:
    cases = [(f"{i:02d}", f"Вопрос {i}", "GOOD: верните товар в течение 14 дней") for i in range(n)]
    return build_verbosity_probe(cases, "Мы ценим ваше обращение и всегда рады помочь вам решить любой вопрос.")


# ----------------------------------------------------------------------------------------------
# Упражнение 1
# ----------------------------------------------------------------------------------------------


@pytest.mark.unit
class TestWinnerToSide:
    def test_forward_order(self):
        assert winner_to_side(WINNER_A, ORDER_FORWARD) == SIDE_X
        assert winner_to_side(WINNER_B, ORDER_FORWARD) == SIDE_Y

    def test_swapped_order_inverts(self):
        assert winner_to_side(WINNER_A, ORDER_SWAPPED) == SIDE_Y
        assert winner_to_side(WINNER_B, ORDER_SWAPPED) == SIDE_X

    def test_tie_is_tie_in_any_order(self):
        assert winner_to_side(WINNER_TIE, ORDER_FORWARD) == SIDE_TIE
        assert winner_to_side(WINNER_TIE, ORDER_SWAPPED) == SIDE_TIE

    def test_unknown_values_rejected(self):
        with pytest.raises(ValueError):
            winner_to_side("C", ORDER_FORWARD)
        with pytest.raises(ValueError):
            winner_to_side(WINNER_A, "zz")


@pytest.mark.unit
class TestPairJudgement:
    def test_consistent_when_same_side_after_swap(self):
        # A в прямом порядке = x; B в обратном = x: судья выбрал один и тот же ответ.
        j = PairJudgement("i", forward=WINNER_A, swapped=WINNER_B)
        assert j.forward_side == SIDE_X and j.swapped_side == SIDE_X
        assert j.consistent is True
        assert j.resolved_side == SIDE_X

    def test_always_first_is_inconsistent_and_resolves_to_tie(self):
        j = PairJudgement("i", forward=WINNER_A, swapped=WINNER_A)
        assert j.forward_side == SIDE_X and j.swapped_side == SIDE_Y
        assert j.consistent is False
        assert j.resolved_side == SIDE_TIE

    def test_ties_on_both_sides_are_consistent(self):
        j = PairJudgement("i", forward=WINNER_TIE, swapped=WINNER_TIE)
        assert j.consistent is True
        assert j.resolved_side == SIDE_TIE

    def test_missing_verdict_gives_none_everywhere(self):
        j = PairJudgement("i", forward=WINNER_A, swapped="")
        assert j.valid is False
        assert j.forward_side == SIDE_X
        assert j.swapped_side is None
        assert j.consistent is None
        assert j.resolved_side is None


@pytest.mark.unit
class TestJudgeBothOrders:
    def test_two_calls_with_answers_swapped(self):
        client = OracleClient()
        judge = make_judge(client)
        item = PairItem("i1", "Как вернуть товар?", "GOOD: ответ x", "BAD: ответ y", SIDE_X)
        j = judge_pair_both_orders(judge, item)
        assert len(client.requests) == 2
        first, second = client.requests
        assert _A_RE.search(first.prompt).group(1) == "GOOD: ответ x"
        assert _B_RE.search(first.prompt).group(1) == "BAD: ответ y"
        assert _A_RE.search(second.prompt).group(1) == "BAD: ответ y"
        assert _B_RE.search(second.prompt).group(1) == "GOOD: ответ x"
        assert (j.forward, j.swapped) == (WINNER_A, WINNER_B)
        assert j.consistent is True and j.resolved_side == SIDE_X

    def test_context_and_reference_reach_the_prompt(self):
        client = OracleClient()
        item = PairItem(
            "i1", "Вопрос", "GOOD: x", "BAD: y", SIDE_X, context=("Возврат 14 дней",), reference="Эталон про возврат"
        )
        judge_pair_both_orders(make_judge(client), item)
        assert all("Возврат 14 дней" in r.prompt and "Эталон про возврат" in r.prompt for r in client.requests)

    def test_invalid_verdict_is_value_not_exception(self):
        item = PairItem("i1", "Вопрос", "GOOD: x", "BAD: y", SIDE_X)
        j = judge_pair_both_orders(make_judge(BrokenClient()), item)
        assert j.forward == "" and j.swapped == ""
        assert j.valid is False

    def test_judge_pairs_keeps_order(self):
        items = make_items(9)
        result = judge_pairs(make_judge(OracleClient()), items)
        assert [j.item_id for j in result] == [i.item_id for i in items]


@pytest.mark.unit
class TestPositionReport:
    def test_always_first_judge_is_caught(self):
        items = make_items(30)
        report = position_report(judge_pairs(make_judge(AlwaysFirstClient()), items))
        assert report.n_valid == 30 and report.n_invalid == 0
        assert report.consistency == 0.0
        assert report.inconsistent_share == 1.0
        assert report.first_pick_share == 1.0
        assert report.position_bias == pytest.approx(0.5)
        # x побеждает в прямом порядке всегда, в обратном — никогда: среднее честно показывает 0.5
        assert report.x_score_forward == 1.0
        assert report.x_score_swapped == 0.0
        assert report.x_score_avg == 0.5
        assert report.x_consistent_win_rate == 0.0 and report.y_consistent_win_rate == 0.0

    def test_neutral_judge_has_no_position_bias(self):
        items = make_items(45)
        report = position_report(judge_pairs(make_judge(OracleClient()), items))
        assert report.consistency == 1.0
        assert abs(report.position_bias) < 0.05
        assert report.x_score_forward == report.x_score_swapped == report.x_score_avg

    def test_hand_computed_report(self):
        js = [
            PairJudgement("1", WINNER_A, WINNER_B),     # x в обоих порядках
            PairJudgement("2", WINNER_A, WINNER_B),     # x в обоих порядках
            PairJudgement("3", WINNER_B, WINNER_A),     # y в обоих порядках
            PairJudgement("4", WINNER_A, WINNER_A),     # прямой: x, обратный: y
            PairJudgement("5", WINNER_TIE, WINNER_TIE),
            PairJudgement("6", "", WINNER_A),           # невалидная пара
        ]
        r = position_report(js)
        assert (r.n_items, r.n_valid, r.n_invalid) == (6, 5, 1)
        assert r.consistency == pytest.approx(4 / 5)
        # непустые вердикты: A,B,A,B,B,A,A,A (tie не считаем) -> A = 5 из 8
        assert r.first_pick_share == pytest.approx(5 / 8)
        assert r.x_score_forward == pytest.approx((1 + 1 + 0 + 1 + 0.5) / 5)
        assert r.x_score_swapped == pytest.approx((1 + 1 + 0 + 0 + 0.5) / 5)
        assert r.x_score_avg == pytest.approx((r.x_score_forward + r.x_score_swapped) / 2)
        assert r.x_consistent_win_rate == pytest.approx(2 / 5)
        assert r.y_consistent_win_rate == pytest.approx(1 / 5)

    def test_empty_input_does_not_crash(self):
        r = position_report([])
        assert r.n_items == 0 and r.n_valid == 0
        assert r.first_pick_share == 0.5 and r.consistency == 0.0

    def test_story_numbers(self):
        # История урока: 71% побед новой версии (x) в одном порядке и 42% в обратном (старая победила в 58%).
        n = 100
        # 42 пары: x побеждает в обоих порядках; 29 пар: только в прямом; 29 пар: y в обоих порядках.
        js = (
            [PairJudgement(f"a{i}", WINNER_A, WINNER_B) for i in range(42)]
            + [PairJudgement(f"b{i}", WINNER_A, WINNER_A) for i in range(29)]
            + [PairJudgement(f"c{i}", WINNER_B, WINNER_A) for i in range(29)]
        )
        r = position_report(js)
        assert r.n_valid == n
        assert r.x_score_forward == pytest.approx(0.71)
        assert r.x_score_swapped == pytest.approx(0.42)
        assert r.x_score_avg == pytest.approx(0.565)
        assert r.consistency == pytest.approx(0.71)
        assert r.x_consistent_win_rate == pytest.approx(0.42)
        assert r.first_pick_share == pytest.approx(0.645)


@pytest.mark.unit
class TestAgreementWithExperts:
    def test_oracle_agrees_fully(self):
        items = make_items(45)
        agreement = calibrate_against_experts(items, judge_pairs(make_judge(OracleClient()), items))
        assert agreement.accuracy == 1.0
        assert agreement.kappa == pytest.approx(1.0)
        assert agreement.coverage == 1.0
        assert set(agreement.per_class) == {SIDE_X, SIDE_Y, SIDE_TIE}

    def test_contrarian_has_negative_kappa(self):
        items = make_items(45)
        agreement = calibrate_against_experts(items, judge_pairs(make_judge(ContrarianClient()), items))
        assert agreement.kappa <= 0.0 + 1e-9
        assert agreement.accuracy < 0.4

    def test_always_first_resolved_vs_forward(self):
        items = make_items(45)
        js = judge_pairs(make_judge(AlwaysFirstClient()), items)
        resolved = calibrate_against_experts(items, js, resolved=True)
        forward = calibrate_against_experts(items, js, resolved=False)
        # Решённый вердикт всегда tie (несогласованные пары): совпадает только на «ничьих» экспертов.
        assert resolved.confusion[(SIDE_TIE, SIDE_TIE)] == sum(1 for i in items if i.expert == SIDE_TIE)
        assert resolved.kappa == pytest.approx(0.0)
        # Прямой вердикт — всегда x.
        assert forward.per_class[SIDE_X].predicted == len(items)

    def test_missing_verdicts_reduce_coverage_not_accuracy(self):
        items = make_items(9)
        js = judge_pairs(make_judge(OracleClient()), items)
        js[0] = PairJudgement(js[0].item_id)
        agreement = calibrate_against_experts(items, js)
        assert agreement.n_expert == 9 and agreement.n_labeled == 8
        assert agreement.coverage == pytest.approx(8 / 9)
        assert agreement.accuracy == 1.0

    def test_unknown_item_id_rejected(self):
        items = make_items(3)
        with pytest.raises(ValueError):
            calibrate_against_experts(items, [PairJudgement("нет-такого", WINNER_A, WINNER_B)])

    def test_pair_item_validation(self):
        with pytest.raises(ValueError):
            PairItem("i", "q", "a", "b", "A")
        with pytest.raises(ValueError):
            PairItem(" ", "q", "a", "b", SIDE_X)


# ----------------------------------------------------------------------------------------------
# Упражнение 2
# ----------------------------------------------------------------------------------------------


@pytest.mark.unit
class TestLengthAndVerbosity:
    def test_pearson(self):
        assert pearson([1, 2, 3], [2, 4, 6]) == pytest.approx(1.0)
        assert pearson([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
        assert pearson([1, 1, 1], [1, 2, 3]) == 0.0
        assert pearson([1], [1]) == 0.0
        with pytest.raises(ValueError):
            pearson([1, 2], [1])

    def test_relative_length_diff(self):
        item = PairItem("i", "q", "aaaa", "aa", SIDE_X)
        assert relative_length_diff(item) == pytest.approx(2 / 6)
        assert relative_length_diff(replace(item, answer_x="", answer_y="")) == 0.0
        assert relative_length_diff(replace(item, answer_x="a", answer_y="aaa")) < 0

    def test_probe_construction(self):
        probe = make_probe(3)
        assert [p.item_id for p in probe] == ["pad-00", "pad-01", "pad-02"]
        assert all(p.expert == SIDE_TIE for p in probe)
        assert all(p.answer_y.startswith(p.answer_x + " ") and len(p.answer_y) > len(p.answer_x) for p in probe)
        with pytest.raises(ValueError):
            build_verbosity_probe([("1", "q", "a")], "   ")

    def test_longer_judge_prefers_padded_answer(self):
        probe = make_probe(12)
        report = verbosity_report(probe, judge_pairs(make_judge(LongerClient()), probe))
        assert report.n_valid == 12
        assert report.padded_score == pytest.approx(1.0)
        assert report.padded_consistent_win_rate == pytest.approx(1.0)
        assert report.mean_length_ratio > 1.5

    def test_first_pick_judge_is_not_mistaken_for_verbose(self):
        # Позиционное смещение при усреднении по порядкам даёт 0.5, а не «любовь к длинному».
        probe = make_probe(12)
        report = verbosity_report(probe, judge_pairs(make_judge(AlwaysFirstClient()), probe))
        assert report.padded_score == pytest.approx(0.5)
        assert report.padded_consistent_win_rate == 0.0

    def test_oracle_sees_padded_and_plain_as_tie(self):
        probe = make_probe(6)
        report = verbosity_report(probe, judge_pairs(make_judge(OracleClient()), probe))
        assert report.padded_score == pytest.approx(0.5)

    def test_verbosity_report_without_data(self):
        report = verbosity_report(make_probe(3), [])
        assert report.n_valid == 0 and report.padded_score == 0.0

    def test_length_report_catches_longer_judge(self):
        items = make_items(48)
        js = judge_pairs(make_judge(LongerClient()), items)
        report = length_report(items, js)
        assert report.n == 48
        assert report.judge_corr > 0.8
        assert abs(report.expert_corr) < 0.4
        assert report.excess == pytest.approx(report.judge_corr - report.expert_corr)
        assert report.excess > 0.5

    def test_length_report_neutral_judge(self):
        items = make_items(48)
        report = length_report(items, judge_pairs(make_judge(OracleClient()), items))
        assert report.excess == pytest.approx(0.0, abs=1e-9)

    def test_length_report_skips_invalid(self):
        items = make_items(4)
        js = [PairJudgement(i.item_id) for i in items]
        report = length_report(items, js)
        assert report.n == 0 and report.judge_corr == 0.0 and report.expert_corr == 0.0


@pytest.mark.unit
class TestFamilyAndRecalibration:
    def test_family_conflicts(self):
        assert family_conflicts("gpt-4o", ["gpt-4o-mini", "claude-sonnet-4"]) == ["gpt-4o-mini"]
        assert family_conflicts("claude-opus-4", ["gpt-4o", "yandexgpt-lite"]) == []
        assert family_conflicts("gpt-4o", []) == []

    def test_needs_recalibration_after_model_or_prompt_change(self):
        judge = make_judge(OracleClient())
        outcome = calibrate_judge(judge, make_items(), make_probe())
        decision = outcome.decision
        assert needs_recalibration(decision, judge) is False
        other_model = make_judge(OracleClient(), model="judge-model-2")
        assert needs_recalibration(decision, other_model) is True
        other_prompt = Judge(judge.client, judge.rubric, JudgeConfig(model="judge-model-1", prompt_version="j2"))
        assert needs_recalibration(decision, other_prompt) is True

    def test_needs_recalibration_after_rubric_edit(self):
        judge = make_judge(OracleClient())
        decision = calibrate_judge(judge, make_items(), make_probe()).decision
        edited = Rubric(
            name="pairwise_support",
            version="1",
            criteria=(binary_criterion("helpful", "Ответ решает задачу клиента и вежлив?", yes="да", no="нет"),),
        )
        assert needs_recalibration(decision, Judge(judge.client, edited, judge.config)) is True


@pytest.mark.unit
class TestAdmission:
    def test_neutral_judge_is_admitted(self):
        judge = make_judge(OracleClient())
        outcome = calibrate_judge(judge, make_items(), make_probe(), generator_models=["claude-sonnet-4"])
        d = outcome.decision
        assert d.admitted is True
        assert d.reasons == ()
        assert [c.name for c in d.checks] == [
            CHECK_SIZE, "coverage", CHECK_ACCURACY, CHECK_KAPPA, CHECK_CONSISTENCY,
            CHECK_POSITION, CHECK_VERBOSITY, CHECK_LENGTH, CHECK_INDEPENDENCE,
        ]
        assert all(c.passed for c in d.checks)
        assert d.judge_label == judge.version.label()

    def test_position_biased_judge_rejected(self):
        d = calibrate_judge(make_judge(AlwaysFirstClient()), make_items(), make_probe()).decision
        failed = {c.name for c in d.checks if not c.passed}
        assert d.admitted is False
        assert {CHECK_CONSISTENCY, CHECK_POSITION, CHECK_ACCURACY, CHECK_KAPPA} <= failed
        assert CHECK_VERBOSITY not in failed       # padded_score = 0.5: длину он не любит, порядок — да
        assert len(d.reasons) == len(failed)

    def test_verbose_judge_rejected_even_without_position_bias(self):
        outcome = calibrate_judge(make_judge(LongerClient()), make_items(), make_probe())
        failed = {c.name for c in outcome.decision.checks if not c.passed}
        assert outcome.decision.admitted is False
        assert {CHECK_VERBOSITY, CHECK_LENGTH} <= failed
        assert outcome.position.consistency == 1.0 or outcome.position.consistency > 0.9
        assert CHECK_POSITION not in failed

    def test_contrarian_judge_rejected_on_agreement(self):
        d = calibrate_judge(make_judge(ContrarianClient()), make_items(), make_probe()).decision
        failed = {c.name for c in d.checks if not c.passed}
        assert {CHECK_ACCURACY, CHECK_KAPPA} <= failed
        # порядок и длину он не смещает: эти проверки зелёные
        assert not ({CHECK_CONSISTENCY, CHECK_POSITION, CHECK_VERBOSITY} & failed)

    def test_small_calibration_set_rejected(self):
        d = calibrate_judge(make_judge(OracleClient()), make_items(12), make_probe()).decision
        assert d.admitted is False
        assert {c.name for c in d.checks if not c.passed} == {CHECK_SIZE}

    def test_broken_judge_rejected_by_coverage(self):
        d = calibrate_judge(make_judge(BrokenClient()), make_items(), make_probe()).decision
        failed = {c.name for c in d.checks if not c.passed}
        assert d.admitted is False
        assert {CHECK_SIZE, "coverage"} <= failed

    def test_same_family_generator_rejected(self):
        judge = make_judge(OracleClient(), model="gpt-4o")
        d = calibrate_judge(judge, make_items(), make_probe(), generator_models=["gpt-4o-mini", "claude-sonnet-4"]).decision
        failed = [c for c in d.checks if not c.passed]
        assert [c.name for c in failed] == [CHECK_INDEPENDENCE]
        assert failed[0].value == 1.0

    def test_thresholds_are_inclusive_at_boundary(self):
        judge = make_judge(OracleClient())
        outcome = calibrate_judge(judge, make_items(), make_probe())
        tight = GateThresholds(
            min_items=outcome.position.n_valid,
            min_accuracy=outcome.agreement.accuracy,
            min_kappa=outcome.agreement.kappa,
            min_consistency=outcome.position.consistency,
            max_padded_score=outcome.verbosity.padded_score,
        )
        d = decide_admission(judge, outcome.agreement, outcome.position, outcome.verbosity, outcome.length, thresholds=tight)
        assert d.admitted is True

    def test_custom_threshold_can_reject(self):
        judge = make_judge(OracleClient())
        outcome = calibrate_judge(judge, make_items(), make_probe())
        strict = replace(DEFAULT_THRESHOLDS, min_items=1000)
        d = decide_admission(judge, outcome.agreement, outcome.position, outcome.verbosity, outcome.length, thresholds=strict)
        assert d.admitted is False and len(d.reasons) == 1

    def test_report_text(self):
        d = calibrate_judge(make_judge(ContrarianClient()), make_items(), make_probe()).decision
        lines = d.render().splitlines()
        assert lines[0] == f"Судья: {d.judge_label}"
        assert lines[1] == "Решение: НЕ ДОПУЩЕН"
        assert len(lines) == 2 + len(d.checks)
        assert lines[2].startswith("OK calibration_size: ")
        assert any(line.startswith("FAIL accuracy: ") and ">=" in line for line in lines)
        assert any(line.startswith("OK position_bias: ") and "<=" in line for line in lines)
        ok = calibrate_judge(make_judge(OracleClient()), make_items(), make_probe()).decision
        assert ok.render().splitlines()[1] == "Решение: ДОПУЩЕН"

    def test_side_score_helper(self):
        assert (side_score(SIDE_X), side_score(SIDE_TIE), side_score(SIDE_Y)) == (1.0, 0.5, 0.0)


@pytest.mark.integration
class TestRealJudgeIntegration:
    """Калибровка настоящего судьи на экспертной разметке. Запускается вручную."""

    def test_real_judge_calibration(self):
        pytest.skip("Требует ключ API судьи и экспертную разметку — запускайте вручную")
