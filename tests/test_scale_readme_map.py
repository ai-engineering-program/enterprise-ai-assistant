import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
README = APP / "scaling" / "README.md"

# Файлы курса 10 вне пакета app/scaling: манифесты, runbooks и тесты этих файлов.
EXTRA_FILES = (
    "deploy/inference/Dockerfile",
    "deploy/inference/Dockerfile.dockerignore",
    "deploy/k8s/inference.yaml",
    "docs/runbooks/traffic_surge_gpu.md",
    "docs/runbooks/queue_backlog.md",
    "tests/test_scale_deploy_dockerfile.py",
    "tests/test_scale_deploy_inference.py",
    "tests/test_scale_runbooks.py",
    "tests/test_scale_platform.py",
    "tests/test_scale_readme_map.py",
)


def scaling_modules() -> list[str]:
    return sorted(p.name for p in (APP / "scaling").glob("*.py") if p.name != "__init__.py")


@pytest.mark.unit
class TestReadmeMap:
    def test_readme_exists(self):
        assert README.is_file(), "app/scaling/README.md не найден"

    @pytest.mark.parametrize("name", scaling_modules())
    def test_every_module_is_on_the_map(self, name):
        text = README.read_text(encoding="utf-8")
        assert f"`{name}`" in text, f"модуль scaling/{name} не описан в README"

    @pytest.mark.parametrize("name", scaling_modules())
    def test_module_is_in_the_lesson_table(self, name):
        text = README.read_text(encoding="utf-8")
        assert re.search(rf"\|\s*\d\.\d\s*\|\s*`{re.escape(name)}`", text), f"у модуля {name} нет строки «урок | файл» в таблицах по урокам"

    def test_map_has_no_phantom_modules(self):
        text = README.read_text(encoding="utf-8")
        mentioned = set(re.findall(r"\|\s*\d\.\d\s*\|\s*`([a-z_0-9]+\.py)`", text))
        assert mentioned, "в README не найдено ни одной строки таблицы по урокам"
        assert mentioned <= set(scaling_modules()), f"в README есть модули, которых нет в repo: {sorted(mentioned - set(scaling_modules()))}"

    def test_every_course_module_has_exactly_one_lesson_row(self):
        text = README.read_text(encoding="utf-8")
        start = text.index("— модули по урокам")
        section = text[start:text.index("\n## ", start + 1)]
        rows = re.findall(r"\|\s*(\d\.\d)\s*\|\s*`([a-z_0-9]+\.py)`", section)
        names = [name for _, name in rows]
        assert len(names) == len(set(names)), "модуль описан в таблицах по урокам дважды"
        assert sorted(names) == scaling_modules()

    @pytest.mark.parametrize("path", EXTRA_FILES)
    def test_extra_files_exist(self, path):
        assert (ROOT / path).is_file(), f"{path} нет в репозитории"

    @pytest.mark.parametrize("path", [p for p in EXTRA_FILES if not p.startswith("tests/")])
    def test_deploy_and_runbooks_are_on_the_map(self, path):
        text = README.read_text(encoding="utf-8")
        assert f"`{path}`" in text, f"{path} не описан в README"

    def test_all_paths_in_readme_exist(self):
        text = README.read_text(encoding="utf-8")
        paths = set(re.findall(r"`((?:app|deploy|docs|tests)/[A-Za-z0-9_./-]+\.[a-z]+)`", text))
        assert paths, "в README нет ни одного пути к файлу"
        missing = sorted(p for p in paths if not (ROOT / p).is_file())
        assert not missing, f"в README упомянуты несуществующие файлы: {missing}"

    def test_layer_order_is_documented(self):
        text = README.read_text(encoding="utf-8")
        order = [
            "signals.py", "hardware_router.py", "load_balancer.py", "spillover.py",
            "job_queue.py", "autoscaler.py", "rollout.py", "fleet_cost.py",
        ]
        start = text.index("## Порядок слоёв")
        section = text[start:text.index("\n## ", start + 1)]
        positions = [section.index(f"`{name}`") for name in order]
        assert positions == sorted(positions), "порядок слоёв в README не совпадает со слоем platform.py"

    def test_entry_point_is_described(self):
        text = README.read_text(encoding="utf-8")
        start = text.index("## Точка входа")
        section = text[start:text.index("\n## ", start + 1)]
        for name in ("platform.py", "parse_platform_config", "build_platform", "run_peak_day"):
            assert name in section

    def test_final_project_dependencies_are_documented(self):
        text = README.read_text(encoding="utf-8")
        start = text.index("## Порядок заданий и зависимости")
        section = text[start:text.index("\n## ", start + 1)]
        row = next(line for line in section.splitlines() if line.startswith("| 9.2 |"))
        for name in (
            "signals.py", "job_queue.py", "fair_scheduler.py", "backlog.py", "hardware_router.py", "lifecycle.py",
            "load_balancer.py", "autoscaler.py", "predictive.py", "spillover.py", "fleet_cost.py", "rollout.py",
        ):
            assert f"`{name}`" in row, f"{name} не указан в зависимостях итогового проекта"

    def test_how_to_run_tests_is_documented(self):
        text = README.read_text(encoding="utf-8")
        assert "test_scale_" in text and "v10.0-scaling" in text
