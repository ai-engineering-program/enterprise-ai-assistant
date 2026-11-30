from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[1] / "app"
PACKAGES = ("evaluation", "observability", "hitl", "flywheel")
README = APP / "evaluation" / "README.md"
# Эти модули принадлежат курсам 2 и 7: в карте курса 8 их описывает только строка-ссылка.
OUT_OF_SCOPE = {"ragas_eval.py"}


def module_files() -> list[tuple[str, str]]:
    found = []
    for package in PACKAGES:
        for path in sorted((APP / package).glob("*.py")):
            if path.name != "__init__.py" and path.name not in OUT_OF_SCOPE:
                found.append((package, path.name))
    return found


@pytest.mark.unit
class TestReadmeMap:
    def test_readme_exists(self):
        assert README.is_file(), "app/evaluation/README.md не найден"

    @pytest.mark.parametrize("package,name", module_files())
    def test_every_module_is_on_the_map(self, package, name):
        text = README.read_text(encoding="utf-8")
        assert f"`{name}`" in text, f"модуль {package}/{name} не описан в README"

    def test_sections_for_all_packages(self):
        text = README.read_text(encoding="utf-8")
        for package in PACKAGES:
            assert f"`app/{package}/`" in text

    def test_map_has_no_phantom_modules(self):
        import re

        text = README.read_text(encoding="utf-8")
        mentioned = set(re.findall(r"\|\s*\d\.\d\s*\|\s*`([a-z_]+\.py)`", text))
        existing = {name for _, name in module_files()}
        assert mentioned <= existing, f"в README есть модули, которых нет в repo: {sorted(mentioned - existing)}"
