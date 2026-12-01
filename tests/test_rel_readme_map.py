import re
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[1] / "app"
README = APP / "reliability" / "README.md"
PACKAGES = ("reliability", "llm")

# Модули курса 9 по пакетам: в app/llm могут появиться модули следующих курсов, поэтому список явный.
COURSE_MODULES = {
    "reliability": (
        "vtime.py",
        "incident_model.py",
        "faults.py",
        "slo.py",
        "deadline.py",
        "stream_timeouts.py",
        "retry_policy.py",
        "circuit_breaker.py",
        "bulkhead.py",
        "degradation.py",
        "fallback_quality.py",
        "degraded_mode.py",
        "admission.py",
        "adaptive_limit.py",
        "chaos.py",
        "stack.py",
    ),
    "llm": (
        "backend.py",
        "tco.py",
        "ollama.py",
        "llamacpp.py",
        "hardware.py",
        "vllm.py",
        "registry.py",
        "batching.py",
        "kv_cache.py",
        "prefix_cache.py",
        "benchmark.py",
        "quantization.py",
        "quant_gate.py",
    ),
}


def all_modules() -> list[tuple[str, str]]:
    return [(package, name) for package, names in COURSE_MODULES.items() for name in names]


@pytest.mark.unit
class TestReadmeMap:
    def test_readme_exists(self):
        assert README.is_file(), "app/reliability/README.md не найден"

    @pytest.mark.parametrize("package,name", all_modules())
    def test_every_module_is_on_the_map(self, package, name):
        text = README.read_text(encoding="utf-8")
        assert f"`{name}`" in text, f"модуль {package}/{name} не описан в README"

    @pytest.mark.parametrize("package,name", all_modules())
    def test_module_file_exists(self, package, name):
        assert (APP / package / name).is_file(), f"app/{package}/{name} нет в репозитории"

    def test_sections_for_both_packages(self):
        text = README.read_text(encoding="utf-8")
        for package in PACKAGES:
            assert f"`app/{package}/`" in text

    def test_map_has_no_phantom_modules(self):
        text = README.read_text(encoding="utf-8")
        mentioned = set(re.findall(r"\|\s*\d\.\d\s*\|\s*`([a-z_0-9]+\.py)`", text))
        existing = {p.name for package in PACKAGES for p in (APP / package).glob("*.py")}
        assert mentioned <= existing, f"в README есть модули, которых нет в repo: {sorted(mentioned - existing)}"

    def test_layer_order_is_documented(self):
        text = README.read_text(encoding="utf-8")
        order = ["admission.py", "deadline.py", "bulkhead.py", "degradation.py", "retry_policy.py", "circuit_breaker.py"]
        section = text[text.index("Порядок слоёв"):]
        positions = [section.index(f"`{name}`") for name in order]
        assert positions == sorted(positions), "порядок слоёв в README не совпадает со стеком"

    def test_how_to_run_tests_is_documented(self):
        text = README.read_text(encoding="utf-8")
        assert "test_rel_" in text and "test_llm_" in text
