import json
from datetime import datetime
from pathlib import Path

import pytest

from app.routing.traffic_analysis import (
    CATEGORIES,
    LogRecord,
    category_shares,
    cost_shares,
    head_coverage,
    hourly_volume,
    load_log,
    normalize_text,
    window_shares,
)

SAMPLE_PATH = Path(__file__).resolve().parent.parent / "data" / "request_log_sample.jsonl"


def rec(i, ts, category, text="вопрос", cost=1.0):
    return LogRecord(
        request_id=f"req-{i}",
        timestamp=datetime.fromisoformat(ts),
        department="store_ops",
        text=text,
        category=category,
        input_tokens=500,
        output_tokens=100,
        cost_rub=cost,
    )


def raw_row(**overrides):
    row = {
        "request_id": "r1",
        "timestamp": "2026-10-06T10:15:00",
        "department": "hr",
        "text": "Как оформить отпуск?",
        "category": "simple",
        "input_tokens": 480,
        "output_tokens": 110,
        "cost_rub": 1.89,
    }
    row.update(overrides)
    return row


@pytest.fixture
def small_log():
    # 2026-10-06 — вторник, 2026-10-09 — пятница
    return [
        rec(1, "2026-10-06T10:15:00", "simple", "Привет!", cost=2.0),
        rec(2, "2026-10-06T11:00:00", "simple", "привет", cost=2.0),
        rec(3, "2026-10-06T15:59:59", "medium", "Рассчитай отпускные", cost=4.0),
        rec(4, "2026-10-06T16:00:00", "complex", "Разбери договор", cost=12.0),
        rec(5, "2026-10-09T10:30:00", "simple", "  Спасибо.  ", cost=2.0),
        rec(6, "2026-10-09T23:10:00", None, "Что-то непонятное", cost=3.0),
    ]


@pytest.mark.unit
class TestLoadLog:
    def test_reads_jsonl(self, tmp_path):
        p = tmp_path / "log.jsonl"
        p.write_text(json.dumps(raw_row(), ensure_ascii=False) + "\n\n", encoding="utf-8")
        records = load_log(p)
        assert len(records) == 1
        assert records[0].timestamp == datetime(2026, 10, 6, 10, 15)
        assert records[0].category == "simple"
        assert records[0].cost_rub == pytest.approx(1.89)

    def test_missing_or_null_category_is_none(self, tmp_path):
        p = tmp_path / "log.jsonl"
        no_category = raw_row(request_id="b")
        del no_category["category"]
        lines = [
            json.dumps(raw_row(request_id="a", category=None)),
            json.dumps(no_category),
        ]
        p.write_text("\n".join(lines), encoding="utf-8")
        assert [r.category for r in load_log(p)] == [None, None]

    def test_unknown_category_raises(self, tmp_path):
        p = tmp_path / "log.jsonl"
        p.write_text(json.dumps(raw_row(category="simpel")), encoding="utf-8")
        with pytest.raises(ValueError):
            load_log(p)


@pytest.mark.unit
class TestNormalizeText:
    def test_case_spaces_and_trailing_punctuation(self):
        assert normalize_text("  Привет!  ") == "привет"
        assert normalize_text("Как   оформить  отпуск?") == "как оформить отпуск"
        assert normalize_text("Спасибо.") == "спасибо"


@pytest.mark.unit
class TestCategoryShares:
    def test_ignores_unlabeled(self, small_log):
        shares = category_shares(small_log)
        assert set(shares) == set(CATEGORIES)
        assert shares["simple"] == pytest.approx(3 / 5)
        assert shares["medium"] == pytest.approx(1 / 5)
        assert shares["complex"] == pytest.approx(1 / 5)
        assert sum(shares.values()) == pytest.approx(1.0)

    def test_missing_category_gets_zero(self):
        shares = category_shares([rec(1, "2026-10-06T10:00:00", "simple")])
        assert shares == {"simple": 1.0, "medium": 0.0, "complex": 0.0}

    def test_no_labeled_records_raises(self):
        with pytest.raises(ValueError):
            category_shares([rec(1, "2026-10-06T10:00:00", None)])
        with pytest.raises(ValueError):
            category_shares([])


@pytest.mark.unit
class TestCostShares:
    def test_cost_weighted(self, small_log):
        shares = cost_shares(small_log)
        # размеченные: simple 2+2+2=6, medium 4, complex 12 -> всего 22
        assert shares["simple"] == pytest.approx(6 / 22)
        assert shares["medium"] == pytest.approx(4 / 22)
        assert shares["complex"] == pytest.approx(12 / 22)

    def test_zero_total_cost_raises(self):
        with pytest.raises(ValueError):
            cost_shares([rec(1, "2026-10-06T10:00:00", "simple", cost=0.0)])


@pytest.mark.unit
class TestHourlyVolume:
    def test_counts_all_records_and_all_hours(self, small_log):
        volume = hourly_volume(small_log)
        assert set(volume) == set(range(24))
        assert volume[10] == 2
        assert volume[11] == 1
        assert volume[15] == 1
        assert volume[16] == 1
        assert volume[23] == 1  # неразмеченная запись тоже считается
        assert sum(volume.values()) == 6


@pytest.mark.unit
class TestWindowShares:
    def test_end_hour_is_exclusive(self, small_log):
        shares = window_shares(small_log, 10, 16)
        # в окне 10:00-15:59: записи 1, 2, 3, 5
        assert shares["simple"] == pytest.approx(3 / 4)
        assert shares["medium"] == pytest.approx(1 / 4)
        assert shares["complex"] == 0.0

    def test_weekdays_filter(self, small_log):
        shares = window_shares(small_log, 0, 24, weekdays={1})  # только вторник
        assert shares["simple"] == pytest.approx(2 / 4)
        assert shares["complex"] == pytest.approx(1 / 4)

    def test_empty_window_raises(self, small_log):
        with pytest.raises(ValueError):
            window_shares(small_log, 3, 5)


@pytest.mark.unit
class TestHeadCoverage:
    def test_top_n(self, small_log):
        # «привет» x2, остальные формулировки по одному разу; всего 6 записей
        assert head_coverage(small_log, 1) == pytest.approx(2 / 6)
        assert head_coverage(small_log, 2) == pytest.approx(3 / 6)

    def test_top_n_larger_than_unique(self, small_log):
        assert head_coverage(small_log, 100) == pytest.approx(1.0)

    def test_edge_cases(self, small_log):
        assert head_coverage([], 5) == 0.0
        with pytest.raises(ValueError):
            head_coverage(small_log, 0)


@pytest.mark.unit
class TestSampleFile:
    """Проверка на учебной выборке data/request_log_sample.jsonl (624 записи, 600 размечены)."""

    def test_load(self):
        records = load_log(SAMPLE_PATH)
        assert len(records) == 624
        assert sum(1 for r in records if r.category is None) == 24

    def test_overall_shares_close_to_october_labeling(self):
        shares = category_shares(load_log(SAMPLE_PATH))
        assert shares["simple"] == pytest.approx(0.70, abs=0.02)
        assert shares["medium"] == pytest.approx(0.22, abs=0.02)
        assert shares["complex"] == pytest.approx(0.08, abs=0.02)

    def test_core_hours_have_more_complex_requests(self):
        records = load_log(SAMPLE_PATH)
        overall = category_shares(records)
        core = window_shares(records, 10, 16, weekdays={1, 2, 3})
        assert core["simple"] == pytest.approx(0.62, abs=0.02)
        assert core["complex"] == pytest.approx(0.13, abs=0.02)
        assert core["complex"] > overall["complex"]

    def test_cost_is_not_proportional_to_volume(self):
        shares = cost_shares(load_log(SAMPLE_PATH))
        assert shares["simple"] == pytest.approx(0.47, abs=0.03)
        assert shares["complex"] == pytest.approx(0.26, abs=0.03)

    def test_head_of_distribution(self):
        records = load_log(SAMPLE_PATH)
        assert 0.35 <= head_coverage(records, 10) <= 0.45


@pytest.mark.integration
class TestFullExport:
    """Требуется выгрузка журнала из рабочей системы. Запуск вручную."""

    def test_full_month_export(self):
        pytest.skip("Нужна полная выгрузка журнала за месяц — запускается вручную")
