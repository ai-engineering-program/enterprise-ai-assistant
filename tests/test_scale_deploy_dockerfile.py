"""Текстовая проверка deploy/inference/Dockerfile и файла игнорирования контекста сборки.

Docker, сеть и GPU не нужны: файл разбирается как текст. Помощники ниже (разбор Dockerfile и функции
check_*) менять не нужно: они возвращают список нарушений, а тесты проверяют, что он пуст.
"""
from __future__ import annotations

import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = ROOT / "deploy" / "inference" / "Dockerfile"
IGNORE_CANDIDATES = (
    ROOT / "deploy" / "inference" / "Dockerfile.dockerignore",  # BuildKit: рядом с Dockerfile
    ROOT / ".dockerignore",                                      # корень контекста сборки
)

WEIGHT_SUFFIXES = (".safetensors", ".gguf", ".bin", ".pt", ".pth", ".ckpt", ".onnx")
WEIGHT_DIRS = {"models", "model", "weights", "checkpoints"}
WEIGHT_ENV_NAMES = {"MODEL_DIR", "MODEL_PATH", "MODEL_CACHE_DIR", "HF_HOME", "HF_HUB_CACHE"}
REQUIRED_IGNORE = {"*.safetensors", "*.gguf", "*.bin", "models"}
DOWNLOAD_RE = re.compile(
    r"(huggingface-cli\s+download|\bhf\s+download|snapshot_download|hf_hub_download|from_pretrained"
    r"|(wget|curl|aws\s+s3\s+(cp|sync)|gsutil\s+(cp|rsync)|s3cmd\s+get|rclone)\b.*"
    r"(safetensors|gguf|\.bin\b|\.pt\b|\.pth\b|models?/))",
    re.IGNORECASE,
)


@dataclass
class Instruction:
    name: str
    args: str


@dataclass
class Stage:
    base: str                      # значение после FROM (без --platform), как написано
    alias: str | None
    instructions: list[Instruction] = field(default_factory=list)


@dataclass
class Dockerfile:
    global_args: dict[str, str]    # ARG до первого FROM -> значение по умолчанию ("" если не задано)
    stages: list[Stage]


def parse_dockerfile(text: str) -> Dockerfile:
    """Склеивает строки с \\, выкидывает комментарии, делит на стадии."""
    logical: list[str] = []
    buf = ""
    for raw in text.splitlines():
        line = raw.strip()
        if not buf and (not line or line.startswith("#")):
            continue
        if buf and line.startswith("#"):
            continue
        if line.endswith("\\"):
            buf += line[:-1].rstrip() + " "
            continue
        logical.append((buf + line).strip())
        buf = ""
    if buf.strip():
        logical.append(buf.strip())

    global_args: dict[str, str] = {}
    stages: list[Stage] = []
    for line in logical:
        name, _, args = line.partition(" ")
        name = name.upper()
        args = args.strip()
        if name == "FROM":
            tokens = [t for t in args.split() if not t.startswith("--")]
            if not tokens:
                continue
            alias = None
            if len(tokens) >= 3 and tokens[1].lower() == "as":
                alias = tokens[2]
            stages.append(Stage(base=tokens[0], alias=alias))
        elif not stages:
            if name == "ARG":
                key, _, value = args.partition("=")
                global_args[key.strip()] = value.strip().strip("\"'")
        else:
            stages[-1].instructions.append(Instruction(name, args))
    return Dockerfile(global_args, stages)


def resolve_base(base: str, global_args: dict[str, str]) -> str:
    m = re.fullmatch(r"\$\{?(\w+)\}?", base)
    if m:
        return global_args.get(m.group(1), "")
    return base


def is_pinned(image: str) -> bool:
    if not image or image == "scratch":
        return False
    if "@sha256:" in image:
        return True
    last = image.rsplit("/", 1)[-1]
    if ":" not in last:
        return False
    return last.split(":", 1)[1].lower() not in ("", "latest")


def split_copy(args: str) -> tuple[list[str], str]:
    tokens = [t for t in shlex.split(args, posix=True) if not t.startswith("--")]
    if args.lstrip().startswith("["):  # JSON-форма COPY ["a", "b"]
        tokens = [t.strip("[]\", ") for t in args.replace(",", " ").split()]
        tokens = [t for t in tokens if t]
    if len(tokens) < 2:
        return [], tokens[0] if tokens else ""
    return tokens[:-1], tokens[-1]


def looks_like_weights(path: str) -> bool:
    p = path.strip().lower().rstrip("/")
    if p.endswith(WEIGHT_SUFFIXES):
        return True
    parts = [x for x in re.split(r"[\\/]", p) if x not in ("", ".", "..", "*", "**")]
    return any(part in WEIGHT_DIRS for part in parts)


def parse_env(args: str) -> dict[str, str]:
    first = args.split()[0] if args.split() else ""
    if first and "=" not in first:
        key, _, value = args.partition(" ")  # старая форма: ENV KEY value
        return {key: value.strip().strip("\"'")}
    out: dict[str, str] = {}
    for token in shlex.split(args, posix=True):
        key, _, value = token.partition("=")
        out[key] = value
    return out


def check_multistage(df: Dockerfile) -> list[str]:
    problems = []
    if len(df.stages) < 2:
        return ["нужна многоступенчатая сборка: минимум две инструкции FROM"]
    final = df.stages[-1]
    uses_builder = False
    earlier = {s.alias for s in df.stages[:-1] if s.alias}
    for ins in final.instructions:
        if ins.name == "COPY" and re.search(r"--from=(\S+)", ins.args):
            source = re.search(r"--from=(\S+)", ins.args).group(1)
            if source in earlier or source.isdigit():
                uses_builder = True
    if not uses_builder:
        problems.append("итоговая стадия ничего не берёт из предыдущей (COPY --from=<стадия>)")
    first = resolve_base(df.stages[0].base, df.global_args)
    last = resolve_base(final.base, df.global_args)
    if first and first == last:
        problems.append("сборочная и итоговая стадии используют один и тот же базовый образ")
    return problems


def check_pinned_bases(df: Dockerfile) -> list[str]:
    problems = []
    aliases = {s.alias for s in df.stages if s.alias}
    for stage in df.stages:
        if stage.base in aliases:
            continue  # FROM <предыдущая стадия>
        image = resolve_base(stage.base, df.global_args)
        if not image:
            problems.append(f"базовый образ {stage.base!r} не задан (ARG без значения по умолчанию?)")
        elif not is_pinned(image):
            problems.append(f"базовый образ {image!r}: нужна зафиксированная версия (тег, не latest, или digest)")
    return problems


def check_no_weights_copy(df: Dockerfile) -> list[str]:
    problems = []
    for stage in df.stages:
        for ins in stage.instructions:
            if ins.name not in ("COPY", "ADD"):
                continue
            sources, dest = split_copy(ins.args)
            for src in sources:
                if looks_like_weights(src):
                    problems.append(f"{ins.name} {src}: веса не должны попадать в образ")
            if looks_like_weights(dest):
                problems.append(f"{ins.name} → {dest}: каталог весов в образе заполняться не должен")
    return problems


def check_no_weights_download(df: Dockerfile) -> list[str]:
    problems = []
    for stage in df.stages:
        for ins in stage.instructions:
            if ins.name == "RUN" and DOWNLOAD_RE.search(ins.args):
                problems.append(f"RUN скачивает веса на этапе сборки: {ins.args[:60]}")
    return problems


def check_weights_env(df: Dockerfile) -> list[str]:
    if not df.stages:
        return ["нет стадий"]
    found: dict[str, str] = {}
    for ins in df.stages[-1].instructions:
        if ins.name == "ENV":
            found.update(parse_env(ins.args))
    hits = {k: v for k, v in found.items() if k in WEIGHT_ENV_NAMES}
    if not hits:
        return [f"в итоговой стадии нет ENV с путём к весам (одно из имён: {sorted(WEIGHT_ENV_NAMES)})"]
    if not any(v.startswith("/") and v.rstrip("/") not in ("", "/app") for v in hits.values()):
        return ["путь к весам в ENV должен быть абсолютным и не совпадать с каталогом кода /app"]
    return []


def check_non_root(df: Dockerfile) -> list[str]:
    if not df.stages:
        return ["нет стадий"]
    users = [i.args.strip() for i in df.stages[-1].instructions if i.name == "USER"]
    if not users:
        return ["в итоговой стадии нет инструкции USER"]
    user = users[-1].split(":")[0].strip("\"'")
    if user.lower() in ("root", "0", ""):
        return [f"итоговый USER = {users[-1]!r}: нужен непривилегированный пользователь"]
    return []


def check_entrypoint(df: Dockerfile) -> list[str]:
    if not df.stages:
        return ["нет стадий"]
    if not any(i.name in ("ENTRYPOINT", "CMD") for i in df.stages[-1].instructions):
        return ["в итоговой стадии нет ENTRYPOINT или CMD"]
    return []


def normalize_ignore(text: str) -> set[str]:
    patterns = set()
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("!"):
            continue
        while line.startswith("**/"):
            line = line[3:]
        line = line.lstrip("/").rstrip("/")
        if line.endswith("/**"):
            line = line[:-3]
        patterns.add(line)
    return patterns


def check_ignore(text: str) -> list[str]:
    missing = REQUIRED_IGNORE - normalize_ignore(text)
    return [f"в файле игнорирования не хватает шаблонов: {sorted(missing)}"] if missing else []


def load_dockerfile() -> Dockerfile:
    assert DOCKERFILE.exists(), "создайте deploy/inference/Dockerfile"
    parsed = parse_dockerfile(DOCKERFILE.read_text(encoding="utf-8"))
    assert parsed.stages, "в Dockerfile нет ни одной инструкции FROM"
    return parsed


def load_ignore_text() -> str | None:
    for path in IGNORE_CANDIDATES:
        if path.exists():
            return path.read_text(encoding="utf-8")
    return None


GOOD = """\
ARG BUILD_IMAGE=registry.example/base-devel:1.2.3
ARG RUNTIME_IMAGE=registry.example/base-runtime@sha256:abc
FROM ${BUILD_IMAGE} AS builder
WORKDIR /build
COPY requirements.txt .
RUN pip install --prefix=/install -r requirements.txt \\
    && echo done
FROM ${RUNTIME_IMAGE} AS runtime
COPY --from=builder /install /usr/local
COPY app/ /srv/app/
ENV MODEL_DIR=/models \\
    HF_HOME=/models/.cache
RUN useradd --system --uid 10001 infer
USER 10001
ENTRYPOINT ["python", "-m", "server"]
"""


ENV_BLOCK = "ENV MODEL_DIR=/models \\\n    HF_HOME=/models/.cache"


@pytest.mark.unit
class TestCheckerSelfTest:
    """Проверка самих проверок на встроенных образцах (не зависит от вашего Dockerfile)."""

    def test_good_sample_has_no_problems(self):
        df = parse_dockerfile(GOOD)
        for check in (check_multistage, check_pinned_bases, check_no_weights_copy,
                      check_no_weights_download, check_weights_env, check_non_root, check_entrypoint):
            assert check(df) == [], check.__name__

    def test_continuation_lines_are_joined(self):
        df = parse_dockerfile(GOOD)
        env = [i for i in df.stages[-1].instructions if i.name == "ENV"][0]
        assert parse_env(env.args) == {"MODEL_DIR": "/models", "HF_HOME": "/models/.cache"}

    @pytest.mark.parametrize(
        "bad, check",
        [
            (GOOD.replace("FROM ${RUNTIME_IMAGE} AS runtime", "FROM ${BUILD_IMAGE} AS runtime"), check_multistage),
            (GOOD.replace("COPY --from=builder /install /usr/local", "COPY /install /usr/local"), check_multistage),
            (GOOD.replace("base-devel:1.2.3", "base-devel:latest"), check_pinned_bases),
            (GOOD.replace("base-devel:1.2.3", "base-devel"), check_pinned_bases),
            (GOOD.replace("ARG RUNTIME_IMAGE=registry.example/base-runtime@sha256:abc", "ARG RUNTIME_IMAGE="), check_pinned_bases),
            (GOOD.replace("COPY app/ /srv/app/", "COPY models/llama.safetensors /models/"), check_no_weights_copy),
            (GOOD.replace("COPY app/ /srv/app/", "ADD https://host/x/model.gguf /models/"), check_no_weights_copy),
            (GOOD.replace("COPY app/ /srv/app/", "COPY ./models /models"), check_no_weights_copy),
            (GOOD.replace("COPY app/ /srv/app/", "COPY --chown=1:1 weights /w"), check_no_weights_copy),
            (GOOD.replace("echo done", "huggingface-cli download org/model"), check_no_weights_download),
            (GOOD.replace("echo done", "curl -o m.safetensors https://h/m.safetensors"), check_no_weights_download),
            (GOOD.replace(ENV_BLOCK, "ENV SOMETHING=1"), check_weights_env),
            (GOOD.replace(ENV_BLOCK, "ENV MODEL_DIR=models"), check_weights_env),
            (GOOD.replace(ENV_BLOCK, "ENV MODEL_DIR=/app"), check_weights_env),
            (GOOD.replace("USER 10001", "USER root"), check_non_root),
            (GOOD.replace("USER 10001\n", ""), check_non_root),
            (GOOD.replace("USER 10001", "USER 0:0"), check_non_root),
            (GOOD.replace('ENTRYPOINT ["python", "-m", "server"]\n', ""), check_entrypoint),
        ],
    )
    def test_bad_samples_are_caught(self, bad, check):
        assert check(parse_dockerfile(bad)) != []

    def test_single_stage_is_caught(self):
        single = "FROM image:1\nUSER app\nCMD [\"x\"]\n"
        assert check_multistage(parse_dockerfile(single)) != []

    def test_ignore_normalization(self):
        text = "# c\n**/*.safetensors\n*.gguf\n/*.bin\nmodels/\n"
        assert check_ignore(text) == []
        assert check_ignore("*.bin\nmodels\n") != []


@pytest.mark.unit
class TestInferenceDockerfile:
    def test_multistage_build(self):
        assert check_multistage(load_dockerfile()) == []

    def test_base_images_are_pinned(self):
        assert check_pinned_bases(load_dockerfile()) == []

    def test_no_weights_are_copied_into_image(self):
        assert check_no_weights_copy(load_dockerfile()) == []

    def test_no_weights_are_downloaded_during_build(self):
        assert check_no_weights_download(load_dockerfile()) == []

    def test_weights_location_comes_from_env(self):
        assert check_weights_env(load_dockerfile()) == []

    def test_runs_as_non_root(self):
        assert check_non_root(load_dockerfile()) == []

    def test_has_entrypoint_or_cmd(self):
        assert check_entrypoint(load_dockerfile()) == []


@pytest.mark.unit
class TestBuildContext:
    def test_ignore_file_excludes_weights(self):
        text = load_ignore_text()
        assert text is not None, "создайте deploy/inference/Dockerfile.dockerignore (или .dockerignore в корне)"
        assert check_ignore(text) == []
