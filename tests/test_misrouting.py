import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.routing.misrouting import (
    MisroutingReport,
    estimated_saving,
    evaluate_router,
    misrouted,
)
from app.routing.router import RouteDecision, RouteRequest, Router
from app.routing.rules import RuleBasedRouter, RulesConfig

SAMPLE_PATH = Path(__file__).resolve().parent.parent / "data" / "request_log_sample.jsonl"

CHEAP = "small-local"
STRONG = "strong-default"

# Стоимость одного запроса по классам, ₽ (токены из урока 2.2, цены из реестра 2.3).
COST_CHEAP = {"simple": 0.0999, "medium": 0.1809, "complex": 0.513}
COST_STRONG = {"simple": 1.998, "medium": 3.618, "complex": 10.26}


@dataclass(frozen=True)
class Rec:
    request_id: str
    department: str
    text: str
    category: str | None


class ListRouter(Router):
    """Отправляет на дешёвую модель только тексты из заданного набора."""

    def __init__(self, cheap_texts):
        super().__init__()
        self.cheap_texts = set(cheap_texts)
        self.seen = []

    def route(self, request: RouteRequest) -> RouteDecision:
        self.seen.append(request)
        model = CHEAP if request.text in self.cheap_texts else STRONG
        return RouteDecision(model=model)


def make_records():
    return [
        Rec("1", "hr", "a", "simple"),     # дешёвая: верно
        Rec("2", "hr", "b", "simple"),     # дешёвая: верно
        Rec("3", "hr", "c", "simple"),     # сильная: лишний расход
        Rec("4", "legal", "d", "medium"),  # дешёвая: опасная ошибка
        Rec("5", "legal", "e", "medium"),  # сильная: верно
        Rec("6", "legal", "f", "complex"), # сильная: верно
        Rec("7", "hr", "g", None),         # без разметки
    ]


class FakeRegistry:
    def get(self, name):
        return SimpleNamespace(name=name, personal_data_allowed=name != STRONG)


def load_sample():
    records = []
    with SAMPLE_PATH.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                records.append(Rec(row["request_id"], row["department"], row["text"], row["category"]))
    return records


@pytest.mark.unit
class TestEvaluateRouter:
    def test_counts_by_class_and_model(self):
        router = ListRouter({"a", "b", "d"})
        report = evaluate_router(make_records(), router, CHEAP)
        assert isinstance(report, MisroutingReport)
        assert dict(report.to_cheap) == {"simple": 2, "medium": 1, "complex": 0}
        assert dict(report.to_strong) == {"simple": 1, "medium": 1, "complex": 1}
        assert report.skipped == 1
        assert report.total == 6

    def test_unlabeled_records_are_not_routed(self):
        router = ListRouter({"a"})
        evaluate_router(make_records(), router, CHEAP)
        assert "g" not in [r.text for r in router.seen]

    def test_request_fields_are_passed_to_router(self):
        router = ListRouter(set())
        evaluate_router([Rec("42", "legal", "d", "medium")], router, CHEAP)
        request = router.seen[0]
        assert (request.text, request.request_id, request.department) == ("d", "42", "legal")

    def test_all_three_classes_always_present(self):
        report = evaluate_router([], ListRouter(set()), CHEAP)
        assert dict(report.to_cheap) == {"simple": 0, "medium": 0, "complex": 0}
        assert dict(report.to_strong) == {"simple": 0, "medium": 0, "complex": 0}
        assert report.total == 0 and report.skipped == 0

    def test_unknown_category_is_an_error(self):
        with pytest.raises(ValueError):
            evaluate_router([Rec("1", "hr", "a", "hard")], ListRouter(set()), CHEAP)

    def test_accepts_generator(self):
        report = evaluate_router((r for r in make_records()), ListRouter({"a"}), CHEAP)
        assert report.total == 6


@pytest.mark.unit
class TestReportProperties:
    def test_under_and_over(self):
        report = evaluate_router(make_records(), ListRouter({"a", "b", "d"}), CHEAP)
        assert report.under_routed == 1
        assert report.over_routed == 1
        assert report.under_rate == pytest.approx(1 / 3)   # средних и сложных: 3
        assert report.over_rate == pytest.approx(1 / 3)    # простых: 3

    def test_rates_without_denominator(self):
        only_simple = [Rec("1", "hr", "a", "simple")]
        report = evaluate_router(only_simple, ListRouter({"a"}), CHEAP)
        assert report.under_rate == 0.0
        only_complex = [Rec("1", "hr", "f", "complex")]
        report = evaluate_router(only_complex, ListRouter(set()), CHEAP)
        assert report.over_rate == 0.0

    def test_report_is_immutable(self):
        report = evaluate_router(make_records(), ListRouter(set()), CHEAP)
        with pytest.raises(Exception):
            report.skipped = 5  # type: ignore[misc]


@pytest.mark.unit
class TestEstimatedSaving:
    def test_manual_formula(self):
        report = MisroutingReport(
            skipped=0,
            to_cheap={"simple": 7, "medium": 0, "complex": 0},
            to_strong={"simple": 0, "medium": 2, "complex": 1},
        )
        with_routing = 7 * 0.1 + 2 * 3.6 + 10
        without = 7 * 2 + 2 * 3.6 + 10
        saving = estimated_saving(
            report,
            cost_cheap={"simple": 0.1, "medium": 0.2, "complex": 0.5},
            cost_strong={"simple": 2, "medium": 3.6, "complex": 10},
        )
        assert saving == pytest.approx(1 - with_routing / without)

    def test_no_routing_means_zero_saving(self):
        report = evaluate_router(make_records(), ListRouter(set()), CHEAP)
        assert estimated_saving(report, COST_CHEAP, COST_STRONG) == pytest.approx(0.0)

    def test_misrouting_looks_like_extra_saving(self):
        """Ошибка «средний на дешёвую» увеличивает экономию: деньги бережёт ценой качества."""
        correct = evaluate_router(make_records(), ListRouter({"a", "b"}), CHEAP)
        leaky = evaluate_router(make_records(), ListRouter({"a", "b", "d"}), CHEAP)
        assert estimated_saving(leaky, COST_CHEAP, COST_STRONG) > estimated_saving(correct, COST_CHEAP, COST_STRONG)

    def test_empty_report_is_an_error(self):
        empty = evaluate_router([], ListRouter(set()), CHEAP)
        with pytest.raises(ValueError):
            estimated_saving(empty, COST_CHEAP, COST_STRONG)


@pytest.mark.unit
class TestMisrouted:
    def test_returns_wrong_ones_in_order(self):
        wrong = misrouted(make_records(), ListRouter({"a", "b", "d"}), CHEAP)
        assert [r.request_id for r in wrong] == ["3", "4"]

    def test_limit(self):
        records = make_records()
        assert [r.request_id for r in misrouted(records, ListRouter({"d"}), CHEAP, limit=1)] == ["1"]
        assert misrouted(records, ListRouter(set()), CHEAP, limit=0) == []

    def test_unlabeled_never_listed(self):
        wrong = misrouted([Rec("7", "hr", "g", None)], ListRouter({"g"}), CHEAP)
        assert wrong == []


@pytest.mark.unit
class TestOnSampleFromLesson12:
    """Проверка правил на размеченной выборке из data/request_log_sample.jsonl."""

    @pytest.fixture(scope="class")
    def records(self):
        return load_sample()

    def build(self, **config):
        return RuleBasedRouter(FakeRegistry(), RulesConfig(**config))

    def test_default_rules_have_no_errors_on_sample(self, records):
        report = evaluate_router(records, self.build(), CHEAP)
        assert report.total == 600
        assert report.skipped == 24
        assert report.under_routed == 0
        assert report.over_routed == 0
        assert dict(report.to_cheap) == {"simple": 422, "medium": 0, "complex": 0}

    def test_default_saving_on_sample(self, records):
        report = evaluate_router(records, self.build(), CHEAP)
        assert estimated_saving(report, COST_CHEAP, COST_STRONG) == pytest.approx(0.447, abs=0.002)

    def test_first_week_rule_leaks_medium_requests(self, records):
        """Порог 60 символов: два средних запроса про отпускные (ровно 60 знаков) уходят на дешёвую."""
        router = self.build(max_simple_chars=60)
        report = evaluate_router(records, router, CHEAP)
        assert report.under_routed == 2
        assert report.over_routed == 0
        assert estimated_saving(report, COST_CHEAP, COST_STRONG) == pytest.approx(0.451, abs=0.002)
        assert len(misrouted(records, router, CHEAP)) == 2

    def test_loose_threshold_saves_more_and_breaks_more(self, records):
        loose = evaluate_router(records, self.build(max_simple_chars=80), CHEAP)
        strict = evaluate_router(records, self.build(), CHEAP)
        assert loose.under_rate > 0.3
        assert estimated_saving(loose, COST_CHEAP, COST_STRONG) > estimated_saving(strict, COST_CHEAP, COST_STRONG)


@pytest.mark.integration
class TestMisroutingIntegration:
    def test_misrouting_on_fresh_production_sample(self):
        pytest.skip("Нужна свежая размеченная выборка из рабочего журнала — запускается вручную")
