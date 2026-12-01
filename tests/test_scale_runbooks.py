import re
from pathlib import Path

import pytest

from app.scaling.capacity_review import RUNBOOK_BACKLOG, RUNBOOK_SURGE

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_SECTIONS = ("Симптомы", "Диагностика", "Действия", "Критерии восстановления", "Ссылки")

# Сигналы, которые в диагностике считаются «конкретными»: метрики vLLM и поля сигналов из app/scaling/signals.py
# и очередей из app/scaling/job_queue.py.
SIGNAL_TOKENS = (
    "vllm:num_requests_waiting",
    "vllm:num_requests_running",
    "vllm:gpu_cache_usage_perc",
    "vllm:kv_cache_usage_perc",
    "vllm:num_preemptions_total",
    "saturation_index",
    "ttft",
    "warming",
    "oldest_wait_s",
    "drain_time_s",
    "dead work",
    "kv cache",
)

RUNBOOKS = {
    "traffic_surge_gpu": {
        "path": RUNBOOK_SURGE,
        "modules": {"signals", "autoscaler", "surge_model", "capacity_review"},
        "knobs": ("spillover", "batch", "admission"),
        "alerts": ("saturation", "warming_stuck"),
    },
    "queue_backlog": {
        "path": RUNBOOK_BACKLOG,
        "modules": {"job_queue", "backlog", "queue_model", "capacity_review"},
        "knobs": ("ttl", "lifo", "codel", "batch", "admission"),
        "alerts": ("queue_growth",),
    },
}


def read(name: str) -> str:
    path = ROOT / RUNBOOKS[name]["path"]
    assert path.is_file(), f"нет файла {RUNBOOKS[name]['path']}"
    return path.read_text(encoding="utf-8")


def sections(text: str) -> dict[str, str]:
    """Разделы второго уровня: заголовок -> текст до следующего заголовка."""
    parts = re.split(r"^## +(.+?)\s*$", text, flags=re.MULTILINE)
    return {parts[i].strip(): parts[i + 1] for i in range(1, len(parts) - 1, 2)}


def find(secs: dict[str, str], title: str) -> str:
    for key, body in secs.items():
        if key.lower().startswith(title.lower()):
            return body
    raise AssertionError(f"нет раздела «{title}», есть: {list(secs)}")


def list_items(body: str) -> list[str]:
    return re.findall(r"^\s*(?:[-*]|\d+\.)\s+(.+)$", body, flags=re.MULTILINE)


def numbered_steps(body: str) -> list[str]:
    return re.findall(r"^\s*\d+\.\s+(.+)$", body, flags=re.MULTILINE)


HAS_NUMBER = re.compile(r"\d")


@pytest.mark.unit
@pytest.mark.parametrize("name", sorted(RUNBOOKS))
class TestRunbook:
    def test_file_exists_and_has_title(self, name):
        text = read(name)
        assert text.lstrip().startswith("# "), "первая строка — заголовок первого уровня"
        assert len(text) > 1500

    def test_no_todo_left(self, name):
        text = read(name)
        assert "TODO" not in text and "TBD" not in text

    def test_required_sections_in_order(self, name):
        secs = sections(read(name))
        titles = [k.lower() for k in secs]
        positions = []
        for required in REQUIRED_SECTIONS:
            matching = [i for i, t in enumerate(titles) if t.startswith(required.lower())]
            assert matching, f"нет раздела «{required}», есть: {list(secs)}"
            positions.append(matching[0])
        assert positions == sorted(positions), "разделы идут не в порядке: симптомы, диагностика, действия, критерии, ссылки"

    def test_symptoms_are_listed(self, name):
        body = find(sections(read(name)), "Симптомы")
        assert len(list_items(body)) >= 3
        assert HAS_NUMBER.search(body), "в симптомах нужны числа: во сколько раз выросло, сколько секунд"

    def test_diagnostics_name_concrete_signals(self, name):
        body = find(sections(read(name)), "Диагностика")
        lowered = body.lower()
        found = {token for token in SIGNAL_TOKENS if token in lowered}
        assert len(found) >= 4, f"в диагностике мало конкретных сигналов: {sorted(found)}"
        assert len(numbered_steps(body)) >= 4
        thresholds = re.findall(r"(?:выше|ниже|не больше|не меньше|>|<|≥|≤)\s*\d", body)
        assert len(thresholds) >= 3, "нужны численные пороги (выше 0,85, не больше 4, ...)"

    def test_actions_are_ordered_steps_with_knobs(self, name):
        spec = RUNBOOKS[name]
        body = find(sections(read(name)), "Действия")
        steps = numbered_steps(body)
        assert len(steps) >= 5
        lowered = body.lower()
        used = [knob for knob in spec["knobs"] if knob in lowered]
        assert len(used) >= 3, f"в действиях не хватает «рубильников»: нашли {used} из {spec['knobs']}"
        assert re.search(r"\bне\b", lowered), "в действиях нужны и запреты: что делать нельзя"

    def test_recovery_criteria_are_measurable(self, name):
        body = find(sections(read(name)), "Критерии восстановления")
        items = list_items(body)
        assert len(items) >= 4
        measurable = [item for item in items if HAS_NUMBER.search(item)]
        assert len(measurable) >= 3, "критерий без числа нельзя проверить: добавьте порог и время"
        assert any(re.search(r"\d+\s*(?:минут|мин|с\b|секунд|%)", item) for item in items), "нужно окно времени или доля"

    def test_references_point_at_existing_modules(self, name):
        spec = RUNBOOKS[name]
        body = find(sections(read(name)), "Ссылки")
        paths = set(re.findall(r"`(app/[\w/]+\.py)`", body))
        assert len(paths) >= 5, f"в ссылках мало модулей: {sorted(paths)}"
        missing = sorted(p for p in paths if not (ROOT / p).is_file())
        assert not missing, f"в repo нет файлов: {missing}"
        scaling = {Path(p).stem for p in paths if p.startswith("app/scaling/")}
        assert spec["modules"] <= scaling, f"не хватает ссылок на модули: {sorted(spec['modules'] - scaling)}"

    def test_alerts_are_mentioned(self, name):
        spec = RUNBOOKS[name]
        text = read(name)
        for alert in spec["alerts"]:
            assert alert in text, f"runbook не упоминает правило алерта «{alert}»"


@pytest.mark.unit
def test_alert_rules_point_at_these_runbooks():
    assert RUNBOOK_SURGE == "docs/runbooks/traffic_surge_gpu.md"
    assert RUNBOOK_BACKLOG == "docs/runbooks/queue_backlog.md"
    for name in RUNBOOKS:
        assert (ROOT / RUNBOOKS[name]["path"]).is_file()


@pytest.mark.unit
def test_runbooks_are_different_documents():
    assert read("traffic_surge_gpu") != read("queue_backlog")
    surge = find(sections(read("traffic_surge_gpu")), "Диагностика").lower()
    backlog = find(sections(read("queue_backlog")), "Диагностика").lower()
    assert "oldest_wait_s" in backlog
    assert "saturation_index" in surge
