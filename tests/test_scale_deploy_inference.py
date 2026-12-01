import math
from pathlib import Path

import pytest
import yaml

from app.scaling.lifecycle import (
    DEFAULT_LIVENESS_STALL_S,
    GRACE_MARGIN_S,
    PATH_LIVE,
    PATH_READY,
    PATH_STARTUP,
    STARTUP_BUDGET_S,
)

MANIFEST = Path(__file__).resolve().parent.parent / "deploy" / "k8s" / "inference.yaml"
MAX_STARTUP_WINDOW_S = 1800.0  # окно startupProbe не должно быть «бесконечным»: зависшая загрузка обязана упасть
MAX_READINESS_PERIOD_S = 10
MAX_READINESS_WINDOW_S = 30.0  # реплика, перестав быть готовой, должна уйти из балансировки быстро


def dig(node, *path):
    """Безопасный доступ по пути: None, если чего-то нет (скелет манифеста неполный)."""
    for key in path:
        if isinstance(node, dict):
            node = node.get(key)
        else:
            return None
    return node


def window(probe: dict) -> float:
    return (
        float(probe.get("initialDelaySeconds", 0))
        + float(probe.get("periodSeconds", 10)) * float(probe.get("failureThreshold", 3))
    )


@pytest.fixture(scope="module")
def docs() -> list[dict]:
    assert MANIFEST.exists(), f"нет файла {MANIFEST}"
    loaded = [d for d in yaml.safe_load_all(MANIFEST.read_text(encoding="utf-8")) if d]
    assert loaded, "манифест пуст"
    return loaded


@pytest.fixture(scope="module")
def deployment(docs) -> dict:
    found = [d for d in docs if d.get("kind") == "Deployment"]
    assert len(found) == 1, "ожидается ровно один Deployment"
    return found[0]


@pytest.fixture(scope="module")
def pod(deployment) -> dict:
    spec = dig(deployment, "spec", "template", "spec")
    assert isinstance(spec, dict), "нет spec.template.spec"
    return spec


@pytest.fixture(scope="module")
def container(pod) -> dict:
    containers = pod.get("containers")
    assert isinstance(containers, list) and containers, "нет containers"
    return containers[0]


@pytest.fixture(scope="module")
def probes(container) -> dict:
    found = {}
    for name in ("startupProbe", "readinessProbe", "livenessProbe"):
        probe = container.get(name)
        assert isinstance(probe, dict), f"нет {name}"
        found[name] = probe
    return found


@pytest.fixture(scope="module")
def pdb(docs) -> dict:
    found = [d for d in docs if d.get("kind") == "PodDisruptionBudget"]
    assert len(found) == 1, "ожидается ровно один PodDisruptionBudget"
    return found[0]


def env_int(container: dict, name: str) -> int:
    for item in container.get("env") or []:
        if item.get("name") == name:
            return int(str(item.get("value")))
    pytest.fail(f"нет переменной окружения {name} (значение — строка с числом секунд)")


@pytest.mark.unit
class TestDeployment:
    def test_apps_v1_deployment_with_replicas(self, deployment):
        assert deployment.get("apiVersion") == "apps/v1"
        assert int(dig(deployment, "spec", "replicas") or 0) >= 2, "нужно минимум 2 реплики: PDB не должен блокировать всё"

    def test_selector_matches_template_labels(self, deployment):
        selector = dig(deployment, "spec", "selector", "matchLabels")
        labels = dig(deployment, "spec", "template", "metadata", "labels")
        assert selector and labels, "нет selector.matchLabels или labels шаблона"
        assert all(labels.get(k) == v for k, v in selector.items())

    def test_rolling_update_never_drops_capacity(self, deployment):
        strategy = dig(deployment, "spec", "strategy")
        assert dig(strategy, "type") == "RollingUpdate"
        assert str(dig(strategy, "rollingUpdate", "maxUnavailable")) == "0", "GPU-реплики дороги и долго стартуют: maxUnavailable: 0"

    def test_gpu_requested_via_device_plugin(self, container):
        limits = dig(container, "resources", "limits") or {}
        requests = dig(container, "resources", "requests") or {}
        assert int(limits.get("nvidia.com/gpu", 0)) >= 1, "GPU запрашивается в resources.limits['nvidia.com/gpu']"
        if "nvidia.com/gpu" in requests:
            assert str(requests["nvidia.com/gpu"]) == str(limits["nvidia.com/gpu"]), "requests и limits для GPU должны совпадать"

    def test_gpu_taint_is_tolerated(self, pod):
        tolerations = pod.get("tolerations") or []
        assert any(
            t.get("key") == "nvidia.com/gpu" and t.get("operator") == "Exists" for t in tolerations
        ), "под должен терпеть taint GPU-пула: key nvidia.com/gpu, operator Exists"


@pytest.mark.unit
class TestProbes:
    def test_probe_paths_match_application_endpoints(self, probes):
        assert dig(probes["startupProbe"], "httpGet", "path") == PATH_STARTUP
        assert dig(probes["readinessProbe"], "httpGet", "path") == PATH_READY
        assert dig(probes["livenessProbe"], "httpGet", "path") == PATH_LIVE

    def test_probes_hit_the_container_port(self, container, probes):
        ports = {p.get("name") for p in container.get("ports") or []} | {
            p.get("containerPort") for p in container.get("ports") or []
        }
        for name, probe in probes.items():
            assert dig(probe, "httpGet", "port") in ports, f"{name}: порт не из containerPort/ports.name"

    def test_startup_window_covers_model_load_but_is_bounded(self, probes):
        w = window(probes["startupProbe"])
        assert w >= STARTUP_BUDGET_S, f"окно startupProbe {w} с меньше бюджета загрузки {STARTUP_BUDGET_S} с"
        assert w <= MAX_STARTUP_WINDOW_S, "окно startupProbe слишком велико: зависшая загрузка не будет замечена"

    def test_liveness_tolerates_a_stall_up_to_app_threshold(self, probes):
        w = window(probes["livenessProbe"])
        assert w >= DEFAULT_LIVENESS_STALL_S, "liveness убьёт под раньше, чем приложение сочтёт его зависшим"

    def test_readiness_is_fast(self, probes):
        probe = probes["readinessProbe"]
        assert float(probe.get("periodSeconds", 10)) <= MAX_READINESS_PERIOD_S
        assert window(probe) <= MAX_READINESS_WINDOW_S

    def test_readiness_and_liveness_are_different_endpoints(self, probes):
        assert dig(probes["readinessProbe"], "httpGet", "path") != dig(probes["livenessProbe"], "httpGet", "path")


@pytest.mark.unit
class TestGracefulShutdown:
    def test_prestop_hook_exists(self, container):
        hook = dig(container, "lifecycle", "preStop")
        assert isinstance(hook, dict) and hook, "нет lifecycle.preStop"
        command = " ".join(str(x) for x in (dig(hook, "exec", "command") or []))
        assert "sleep" in command, "preStop: пауза (sleep), пока endpoint уйдёт из балансировки"

    def test_grace_period_covers_prestop_and_drain(self, pod, container):
        prestop = env_int(container, "PRESTOP_DELAY_SECONDS")
        drain = env_int(container, "DRAIN_DEADLINE_SECONDS")
        assert prestop >= 1 and drain >= 1
        grace = pod.get("terminationGracePeriodSeconds")
        assert isinstance(grace, int), "нет terminationGracePeriodSeconds (целое число секунд)"
        required = math.ceil(prestop + drain + GRACE_MARGIN_S)
        assert grace >= required, f"grace period {grace} с меньше preStop + drain + запас = {required} с"

    def test_command_in_prestop_uses_the_configured_delay(self, container):
        command = " ".join(str(x) for x in (dig(container, "lifecycle", "preStop", "exec", "command") or []))
        assert "PRESTOP_DELAY_SECONDS" in command or str(env_int(container, "PRESTOP_DELAY_SECONDS")) in command


@pytest.mark.unit
class TestPodDisruptionBudget:
    def test_api_version(self, pdb):
        assert pdb.get("apiVersion") == "policy/v1"

    def test_selects_the_deployment_pods(self, pdb, deployment):
        selector = dig(pdb, "spec", "selector", "matchLabels")
        labels = dig(deployment, "spec", "template", "metadata", "labels")
        assert selector, "нет spec.selector.matchLabels"
        assert all(labels.get(k) == v for k, v in selector.items()), "селектор PDB не совпадает с labels подов"

    def test_budget_allows_progress_but_not_everything(self, pdb, deployment):
        spec = pdb.get("spec") or {}
        replicas = int(dig(deployment, "spec", "replicas"))
        has_min, has_max = "minAvailable" in spec, "maxUnavailable" in spec
        assert has_min != has_max, "укажите ровно одно из minAvailable / maxUnavailable"
        if has_min:
            value = spec["minAvailable"]
            assert isinstance(value, int), "используйте целое число"
            assert 1 <= value <= replicas - 1, "minAvailable должен оставлять возможность выселять поды, но не все"
        else:
            value = spec["maxUnavailable"]
            assert isinstance(value, int), "используйте целое число"
            assert 1 <= value <= replicas - 1, "maxUnavailable: от 1 до replicas - 1"
