#!/usr/bin/env python3
"""Prepare the private offline T4 notebooks for pool pretraining (docs/pool-pretrain.md); never
push or submit them.

`--backbone` chooses the pinned backbone (docs/second-member.md); `--mode model-input` builds
the CPU notebook, with Internet on, that saves that backbone's snapshot for the others to attach.

`--mode probe` measures training speed and memory for candidate batch settings and runs a short
two-process training with a resume. `--mode train` runs the bounded pass itself; with
`--resume-kernel` it continues an earlier session from that notebook's saved checkpoint.

Every notebook refuses any pool file but the audited one. Kaggle attaches only a dataset's
latest version, so `--mode pool-input` builds the CPU notebook, with Internet on, that saves the
audited release of the public Open Pool; the others attach its output. The audited selection (artifacts/pool-pretrain, from `python -m ntl.pool_pretrain manifest`) is
embedded with its hashes.
"""

from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import json
import runpy
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_KERNEL = "daichongwei06/name-that-llm-qwen-model-input/1"
DEFAULT_BACKBONE = "Qwen/Qwen3-8B-Base"
# Each backbone's snapshot is the output of a model-input notebook; `folder` is where it is saved.
BACKBONES = {
    DEFAULT_BACKBONE: {"kernel": MODEL_KERNEL, "folder": "qwen3-8b-base"},
    "mistralai/Mistral-7B-v0.3": {"kernel": "daichongwei06/name-that-llm-mistral-model-input/1",
                                  "folder": "mistral-7b-v0.3", "slug": "name-that-llm-mistral-model-input",
                                  "title": "Name That LLM Mistral model input"},
}
DEPENDENCY_KERNEL = "daichongwei06/name-that-llm-neural-wheels/1"
# Kaggle attaches only the latest version of a dataset, and the pool is updated every week or
# so. The audited release is therefore kept as the output of a pool-input notebook, which
# downloads that version and checks the file's hash. The release its card calls v17 is version
# 19 in Kaggle's own numbering (checked by hash on 2026-12-01).
POOL_INPUT = {"release": "v17", "kaggle_version": 19,
              "kernel": "daichongwei06/name-that-llm-open-pool-v17-input/2",
              "slug": "name-that-llm-open-pool-v17-input", "title": "Name That LLM Open Pool v17 input",
              "folder": "open-pool-v17"}
# Kaggle stops a notebook at 12 hours. Training stops here; scoring and saving follow.
TRAIN_HOURS = 11.4


POOL = '''\
pool_candidates = sorted(Path("/kaggle/input").rglob(POOL_FILE))
if len(pool_candidates) != 1:
    raise RuntimeError("Attach the audited Open Pool release exactly once; found " + str(pool_candidates))
POOL_PATH = str(pool_candidates[0])
digest = hashlib.sha256()
with open(POOL_PATH, "rb") as handle:
    for block in iter(lambda: handle.read(1 << 20), b""):
        digest.update(block)
if digest.hexdigest() != POOL_SHA256:
    raise RuntimeError("The attached pool is not the audited release: " + digest.hexdigest())
import base64
import zlib
EXCLUDED_JSON = zlib.decompress(base64.b64decode(EXCLUDED_ZLIB_BASE64)).decode("utf-8")
assert hashlib.sha256(SELECTION_JSON.encode()).hexdigest() == SELECTION_SHA256
assert hashlib.sha256(EXCLUDED_JSON.encode()).hexdigest() == EXCLUDED_SHA256
SELECTION_PATH = "/kaggle/working/pool_selection.json"
EXCLUDED_PATH = "/kaggle/working/pool_excluded_ids.json"
Path(SELECTION_PATH).write_text(SELECTION_JSON, encoding="utf-8")
Path(EXCLUDED_PATH).write_text(EXCLUDED_JSON, encoding="utf-8")
print("Audited pool:", POOL_PATH, "| selected passages:", json.loads(SELECTION_JSON)["selected_rows"])
'''


SUPERVISOR = '''\
import subprocess
gpus = int(subprocess.run([RUNTIME_PYTHON, "-c", "import torch; print(torch.cuda.device_count())"],
                          check=True, env=RUNTIME_ENV, capture_output=True, text=True).stdout.strip())
POOL_ARGUMENTS = ["--train", TRAIN, "--pool", POOL_PATH, "--selection", SELECTION_PATH,
                  "--excluded-ids", EXCLUDED_PATH, "--model-path", MODEL_DIR, "--device", "cuda:0"]

def launch(arguments, output, name, processes):
    """One process per GPU. With several, they train one model together."""
    started = []
    # One port per launch, chosen before any of this launch's logs exist.
    port = 29500 + len(list(output.glob("*-rank0.log")))
    for rank in range(processes):
        environment = dict(RUNTIME_ENV, CUDA_VISIBLE_DEVICES=str(rank), PYTHONUNBUFFERED="1")
        if processes > 1:
            environment.update(RANK=str(rank), WORLD_SIZE=str(processes), MASTER_ADDR="127.0.0.1",
                               MASTER_PORT=str(port))
        log = open(output / f"{name}-rank{rank}.log", "w")
        started.append((subprocess.Popen([RUNTIME_PYTHON, "-m", "ntl.pool_pretrain", *arguments],
                                         env=environment, stdout=log, stderr=subprocess.STDOUT), log))
    return started

def supervise(started, output, name, limit=None):
    """Echo rank 0's log. If one process fails, stop the others: they would wait for it forever."""
    path, printed, begun = output / f"{name}-rank0.log", 0, time.time()
    while True:
        codes = [process.poll() for process, _ in started]
        lines = path.read_text(errors="replace").splitlines()
        for line in lines[printed:]:
            print(line[:700], flush=True)
        printed = len(lines)
        if all(code is not None for code in codes):
            break
        if any(code not in (None, 0) for code in codes) or (limit and time.time() - begun > limit):
            for process, _ in started:
                if process.poll() is None:
                    process.terminate()
            time.sleep(20)
            for process, _ in started:
                if process.poll() is None:
                    process.kill()
            continue
        time.sleep(30)
    for _, log in started:
        log.close()
    codes = [process.returncode for process, _ in started]
    if any(codes):
        for rank in range(1, len(started)):
            print(f"--- {name} rank {rank} ---")
            print((output / f"{name}-rank{rank}.log").read_text(errors="replace")[-3000:])
    return codes
'''


TRAIN_RUN = '''\
OUTPUT = Path("/kaggle/working/pool_pretrain")
OUTPUT.mkdir(parents=True, exist_ok=True)
PROCESSES = gpus if gpus and STEP_BATCHES % gpus == 0 else 1
DEADLINE = NOTEBOOK_STARTED + TRAIN_HOURS * 3600
print("GPUs:", gpus, "| processes:", PROCESSES, "| training stops at",
      time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(DEADLINE)))
previous = sorted(Path("/kaggle/input").rglob("checkpoint-*/progress.json")) if RESUME_KERNEL else []
if RESUME_KERNEL and not previous:
    raise RuntimeError("Attach the earlier session's output: " + RESUME_KERNEL)
RESUME_INPUT = str(previous[-1].parent.parent) if previous else None
STATUS = OUTPUT / "status.json"
attempt = 0
while True:
    STATUS.unlink(missing_ok=True)
    # After a failure in this session, continue from its own last checkpoint.
    resume = str(OUTPUT) if any(OUTPUT.glob("checkpoint-*/progress.json")) else RESUME_INPUT
    arguments = ["train", *POOL_ARGUMENTS, "--output-dir", str(OUTPUT), "--micro-batch", str(MICRO_BATCH),
                 "--step-batches", str(STEP_BATCHES), "--deadline-epoch", str(DEADLINE),
                 "--checkpoint-every", str(CHECKPOINT_EVERY), "--eval-every", str(EVAL_EVERY)]
    if not GRADIENT_CHECKPOINTING:
        arguments.append("--no-gradient-checkpointing")
    if resume:
        arguments += ["--resume", resume]
    if CHANGED:
        arguments += ["--changed", *CHANGED]
    codes = supervise(launch(arguments, OUTPUT, f"attempt{attempt}", PROCESSES), OUTPUT, f"attempt{attempt}")
    # A written status means the stretch finished, whatever a process returned while exiting.
    if STATUS.is_file():
        break
    print(f"Attempt {attempt} failed with exit codes {codes}")
    attempt += 1
    # Exit code 3 is the non-finite stop: the same checkpoint would fail the same way again.
    if 3 in codes or attempt > MAX_RESTARTS or time.time() >= DEADLINE:
        break
if STATUS.is_file():
    print(STATUS.read_text())
else:
    checkpoints = sorted(OUTPUT.glob("checkpoint-*/progress.json"))
    if not checkpoints:
        raise RuntimeError("Pretraining failed before its first checkpoint; see pool_pretrain/*.log")
    # Finish normally, so the saved checkpoint is kept as this notebook's output.
    failure = {"status": "failed", "exit_codes": codes, "attempts": attempt,
               "last_checkpoint": checkpoints[-1].parent.name}
    STATUS.write_text(json.dumps(failure, indent=2) + chr(10))
    print("PRETRAINING FAILED. The last checkpoint is kept:", json.dumps(failure))
'''


PROBE_RUN = '''\
OUTPUT = Path("/kaggle/working/pool_pretrain_probe")
OUTPUT.mkdir(parents=True, exist_ok=True)
# 1. Speed and memory of the candidate settings: one group of settings per GPU, in parallel.
groups = BENCHMARK_GROUPS if gpus > 1 else [[setting for group in BENCHMARK_GROUPS for setting in group]]
groups = [group for group in groups if group]
started = []
for gpu, group in enumerate(groups):
    environment = dict(RUNTIME_ENV, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1",
                       NTL_BENCHMARK_NAME=f"gpu{gpu}")
    log = open(OUTPUT / f"benchmark-gpu{gpu}.log", "w")
    started.append((subprocess.Popen(
        [RUNTIME_PYTHON, "-m", "ntl.pool_pretrain", "benchmark", *POOL_ARGUMENTS, "--output-dir", str(OUTPUT),
         "--setting", *group], env=environment, stdout=log, stderr=subprocess.STDOUT), log, gpu))
for process, log, gpu in started:
    code = process.wait()
    log.close()
    print(f"--- benchmark on GPU {gpu} exited {code} after {time.time() - NOTEBOOK_STARTED:.0f} s ---")
    print((OUTPUT / f"benchmark-gpu{gpu}.log").read_text(errors="replace")[-5000:])
    if code != 0:
        raise RuntimeError("Benchmark failed; see pool_pretrain_probe/benchmark-gpu*.log")
# 2. A short training with every GPU, then the same run resumed from its checkpoint.
SMOKE = OUTPUT / "smoke"
SMOKE.mkdir(exist_ok=True)
PROCESSES = gpus if gpus and STEP_BATCHES % gpus == 0 else 1
smoke = ["train", *POOL_ARGUMENTS, "--output-dir", str(SMOKE), "--micro-batch", str(MICRO_BATCH),
         "--step-batches", str(STEP_BATCHES), "--checkpoint-every", "3", "--eval-every", "3",
         "--eval-rows", "96"]
for name, extra in (("first", ["--max-steps", "6"]), ("resumed", ["--max-steps", "12", "--resume", str(SMOKE)])):
    (SMOKE / "status.json").unlink(missing_ok=True)
    codes = supervise(launch(smoke + extra, SMOKE, name, PROCESSES), SMOKE, name, limit=1800)
    print(f"--- smoke {name}: exit codes {codes} after {time.time() - NOTEBOOK_STARTED:.0f} s ---")
    if any(codes) or not (SMOKE / "status.json").is_file():
        raise RuntimeError(f"Smoke run {name} failed; see pool_pretrain_probe/smoke/*.log")
status = json.loads((SMOKE / "status.json").read_text())
if status["step"] != 12 or status["processes"] != PROCESSES:
    raise RuntimeError("The resumed smoke run did not reach step 12: " + json.dumps(status))
print("Probe finished after", round(time.time() - NOTEBOOK_STARTED), "s with", PROCESSES, "training process(es)")
'''


def needed_sources(sources: dict[str, str], module: str = "pool_pretrain") -> dict[str, str]:
    """The module and the package modules it imports, directly or not. Kaggle rejects a
    notebook that embeds the whole package next to the selection."""
    needed, pending = set(), [module, "__init__"]
    while pending:
        name = pending.pop()
        if name in needed:
            continue
        needed.add(name)
        for node in ast.walk(ast.parse(sources[f"ntl/{name}.py"])):
            if isinstance(node, ast.ImportFrom) and node.level == 1:
                names = [node.module.split(".")[0]] if node.module else [alias.name for alias in node.names]
                pending += [item for item in names if f"ntl/{item}.py" in sources]
            elif isinstance(node, (ast.Import, ast.ImportFrom)) and "ntl" in ast.unparse(node).split():
                raise ValueError(f"ntl/{name}.py must import its package relatively")
    return {f"ntl/{name}.py": sources[f"ntl/{name}.py"] for name in sorted(needed)}


def _backbone(backbone: str) -> dict:
    """The pinned facts of a backbone, from ntl.neural, with its notebook names."""
    sys.path.insert(0, str(ROOT / "src"))
    from ntl import neural

    if backbone not in BACKBONES or backbone not in neural.BACKBONES:
        raise ValueError("Choose one of the pinned backbones: " + ", ".join(sorted(BACKBONES)))
    return {"repo_id": backbone, **neural.BACKBONES[backbone], **BACKBONES[backbone]}


def model_discovery(exporter: dict, backbone: str) -> str:
    """The cell that finds and checks the attached snapshot of this backbone."""
    text = exporter["MODEL_DISCOVERY"]
    if backbone == DEFAULT_BACKBONE:
        return text
    default, spec = _backbone(DEFAULT_BACKBONE), _backbone(backbone)
    architecture = ("model_type", "hidden_size", "num_hidden_layers")
    for old, new in ((default["repo_id"], spec["repo_id"]), (default["revision"], spec["revision"]),
                     (str(tuple(default[key] for key in architecture)).replace("'", '"'),
                      str(tuple(spec[key] for key in architecture)).replace("'", '"')),
                     (default["name"], spec["name"]), ("Qwen3-8B architecture", spec["name"] + " architecture"),
                     ("your-qwen3-8b-base-snapshot", "your-" + spec["folder"] + "-snapshot")):
        if old not in text:
            raise ValueError("Shared model discovery cell changed; review how it names the backbone")
        text = text.replace(old, new)
    if "qwen" in text.lower():
        raise ValueError("The model discovery cell still names the default backbone")
    return text


def build_model_input(username: str, output_dir: str | Path, backbone: str) -> dict:
    """CPU notebook with Internet on: the pinned snapshot of a backbone, with its manifest."""
    spec = _backbone(backbone)
    if "slug" not in spec:
        raise ValueError("This backbone's model-input notebook is built by scripts/prepare_blend_submission.py")
    helper = runpy.run_path(str(ROOT / "scripts" / "prepare_blend_submission.py"))
    exporter = runpy.run_path(str(ROOT / "scripts" / "build_kaggle_notebooks.py"))
    source = (ROOT / "scripts" / "prepare_model.py").read_text(encoding="utf-8")
    digest = hashlib.sha256(source.encode()).hexdigest()
    folder, cell = "/kaggle/working/" + spec["folder"], exporter["cell"]
    cells = [
        cell("markdown", f'''\
        # Prepare the pinned {spec["name"]} model input

        Run once in a **CPU notebook with Internet on**. It downloads the public
        `{backbone}` weights (Apache-2.0) at the project's exact revision and writes the
        snapshot manifest under `{folder}`. The offline training and scoring notebooks
        attach this notebook's output with **Internet off**.
        '''),
        cell("code", '''\
        import importlib.util
        import subprocess
        import sys
        if importlib.util.find_spec("huggingface_hub") is None:
            subprocess.run([sys.executable, "-m", "pip", "install", "huggingface_hub"], check=True)
        from importlib.metadata import version
        print("huggingface_hub", version("huggingface_hub"))
        '''),
        cell("code", f'''\
import hashlib
from pathlib import Path
import runpy

PREPARATION_SOURCE = {source!r}
assert hashlib.sha256(PREPARATION_SOURCE.encode()).hexdigest() == {digest!r}
helper_path = Path("/kaggle/working/prepare_model.py")
helper_path.write_text(PREPARATION_SOURCE, encoding="utf-8")
helper_namespace = runpy.run_path(str(helper_path), run_name="ntl_prepare_model")
preparation_result = helper_namespace["main"](["--output-dir", {folder!r}, "--repo-id", {backbone!r},
                                               "--revision", {spec["revision"]!r}])
if preparation_result not in (None, 0):
    raise RuntimeError(f"Model preparation failed with exit code {{preparation_result}}")
helper_path.unlink()
'''),
        cell("code", f'''\
        import json
        snapshot = Path({folder!r})
        manifest = json.loads((snapshot / "snapshot_manifest.json").read_text())
        assert manifest["repo_id"] == {backbone!r}
        assert manifest["revision"] == {spec["revision"]!r}
        assert manifest["includes_weights"] is True
        print("Files:", len(manifest["files"]), "| bytes:", sum(item["size"] for item in manifest["files"]))
        '''),
    ]
    metadata = helper["_metadata"](username, spec["slug"], spec["title"], gpu=False, internet=True, kernel_sources=[])
    return helper["_write"](Path(output_dir).expanduser().absolute(), cells, metadata, exporter,
                            {"purpose": f"pinned {spec['name']} snapshot", "backbone": backbone,
                             "revision": spec["revision"], "prepare_model_sha256": digest})


def build_pool_input(username: str, output_dir: str | Path) -> dict:
    """CPU notebook with Internet on: the audited release of the Open Pool, checked by hash."""
    sys.path.insert(0, str(ROOT / "src"))
    from ntl import pool_pretrain

    helper = runpy.run_path(str(ROOT / "scripts" / "prepare_blend_submission.py"))
    exporter = runpy.run_path(str(ROOT / "scripts" / "build_kaggle_notebooks.py"))
    release, version = POOL_INPUT["release"], POOL_INPUT["kaggle_version"]
    folder, cell = "/kaggle/working/" + POOL_INPUT["folder"], exporter["cell"]
    cells = [
        cell("markdown", f'''\
        # Keep the audited release of the Open Pool

        Run once in a **CPU notebook with Internet on**. It downloads release {release} of
        the public dataset `{pool_pretrain.POOL_DATASET}` (CC BY-SA 4.0; version {version} in
        Kaggle's numbering), checks the SHA-256 of `{pool_pretrain.POOL_FILE}` and saves the
        file under `{folder}`. Kaggle attaches only a dataset's latest version, so the offline
        training notebooks attach this notebook's output instead of the dataset.
        '''),
        cell("code", f'''\
        import hashlib
        import json
        import urllib.request
        from pathlib import Path

        DATASET, KAGGLE_VERSION = {pool_pretrain.POOL_DATASET!r}, {version}
        POOL_FILE, POOL_SHA256 = {pool_pretrain.POOL_FILE!r}, {pool_pretrain.POOL_SHA256!r}
        # A public file: the request carries no credentials.
        URL = (f"https://www.kaggle.com/api/v1/datasets/download/{{DATASET}}"
               f"?dataset_version_number={{KAGGLE_VERSION}}&file_name={{POOL_FILE}}")
        folder = Path({folder!r})
        folder.mkdir(parents=True)
        target, digest = folder / POOL_FILE, hashlib.sha256()
        with urllib.request.urlopen(URL, timeout=120) as response, open(target, "wb") as handle:
            for block in iter(lambda: response.read(1 << 20), b""):
                handle.write(block)
                digest.update(block)
        if digest.hexdigest() != POOL_SHA256:
            target.unlink()
            raise RuntimeError(f"Version {{KAGGLE_VERSION}} of the pool is not the audited file: " + digest.hexdigest())
        manifest = {{"dataset": DATASET, "release": {release!r}, "kaggle_version": KAGGLE_VERSION, "file": POOL_FILE,
                    "sha256": POOL_SHA256, "bytes": target.stat().st_size, "license": "CC BY-SA 4.0"}}
        (folder / "pool_manifest.json").write_text(json.dumps(manifest, indent=2) + chr(10))
        print(json.dumps(manifest, indent=2))
        '''),
    ]
    metadata = helper["_metadata"](username, POOL_INPUT["slug"], POOL_INPUT["title"], gpu=False, internet=True,
                                   kernel_sources=[])
    metadata["competition_sources"] = []
    return helper["_write"](Path(output_dir).expanduser().absolute(), cells, metadata, exporter,
                            {"purpose": "audited Open Pool release", "pool_dataset": pool_pretrain.POOL_DATASET,
                             "pool_release": release, "pool_kaggle_version": version,
                             "pool_sha256": pool_pretrain.POOL_SHA256})


def _selection(directory: Path) -> tuple[str, str]:
    sys.path.insert(0, str(ROOT / "src"))
    from ntl import pool_pretrain

    selection_text = (directory / "selection.json").read_text(encoding="utf-8")
    excluded_text = (directory / "excluded_ids.json").read_text(encoding="utf-8")
    manifest, excluded = json.loads(selection_text), json.loads(excluded_text)
    if manifest["pool_sha256"] != pool_pretrain.POOL_SHA256 or manifest["excluded_rows"] != len(excluded):
        raise ValueError("The selection does not belong to the audited pool release")
    return selection_text, excluded_text


def build(username: str, output_dir: str | Path, mode: str, slug: str, title: str, *,
          selection_dir: str | Path = ROOT / "artifacts" / "pool-pretrain", micro_batch: int = 16,
          step_batches: int = 2, gradient_checkpointing: bool = True, checkpoint_every: int = 250,
          eval_every: int = 1700, train_hours: float = TRAIN_HOURS, resume_kernel: str | None = None,
          benchmark_groups: list[list[str]] | None = None, changed: tuple[str, ...] = (),
          backbone: str = DEFAULT_BACKBONE) -> dict:
    spec = _backbone(backbone)
    if mode not in {"probe", "train"}:
        raise ValueError("Use mode probe or train")
    if not 0 < train_hours <= TRAIN_HOURS:
        raise ValueError(f"Training must stop within {TRAIN_HOURS} hours: Kaggle stops a notebook at 12")
    if resume_kernel is not None and mode != "train":
        raise ValueError("Only a training notebook resumes an earlier session")
    if changed and resume_kernel is None:
        raise ValueError("Configuration changes are declared only when resuming an earlier session")
    helper = runpy.run_path(str(ROOT / "scripts" / "prepare_blend_submission.py"))
    exporter = runpy.run_path(str(ROOT / "scripts" / "build_kaggle_notebooks.py"))
    sources = exporter["package_sources"]()
    if "ntl/pool_pretrain.py" not in sources:
        raise ValueError("The pool pretraining module must exist before export")
    sources = needed_sources(sources)
    kernel_sources = [spec["kernel"], DEPENDENCY_KERNEL, POOL_INPUT["kernel"]]
    if resume_kernel is not None:
        kernel_sources.append(helper["_pinned"](resume_kernel, "Earlier session kernel"))
    selection_text, excluded_text = _selection(Path(selection_dir))
    manifest = json.loads(selection_text)
    dependencies = exporter["dependency_cell"](neural=True)
    original = 'RUNTIME_DIR = Path("/kaggle/working/ntl_env")'
    if original not in dependencies:
        raise ValueError("Shared dependency cell changed; review the runtime location")
    dependencies = dependencies.replace(original, 'RUNTIME_DIR = Path("/tmp/ntl_env")')
    settings = {"MICRO_BATCH": micro_batch, "STEP_BATCHES": step_batches,
                "GRADIENT_CHECKPOINTING": gradient_checkpointing}
    if mode == "train":
        settings.update(CHECKPOINT_EVERY=checkpoint_every, EVAL_EVERY=eval_every, TRAIN_HOURS=train_hours,
                        MAX_RESTARTS=2, RESUME_KERNEL=resume_kernel, CHANGED=list(changed))
    else:
        settings["BENCHMARK_GROUPS"] = ([["16:on", "32:on"], ["8:on", "16:off", "8:off"]]
                                        if benchmark_groups is None else benchmark_groups)
    cell = exporter["cell"]
    cells = [
        cell("markdown", f'''\
        # Name That LLM: pool pretraining of {spec["name"]} adapters ({mode})

        Private offline T4 notebook; no competition submission is created. Rank-16 adapters on
        the 24 retained blocks of the pinned NF4 {spec["name"]} train with a new head (masked
        means at eight depths) for one class-weighted pass over {manifest["selected_rows"]:,}
        passages of the public Open Pool (`{manifest["pool_dataset"]}`, CC BY-SA 4.0; its 70
        sources are CC BY 4.0, CC BY-SA 4.0 or CC0). No official passage is trained on; every
        official passage is scored afterwards. Attach the competition data, the model snapshot,
        the neural wheels and the pool-input notebook's output.
        '''),
        cell("code", "import time\nNOTEBOOK_STARTED = time.time()\n" + exporter["bootstrap"](sources)),
        cell("code", dependencies),
        cell("code", exporter["DATA_DISCOVERY"]),
        cell("code", model_discovery(exporter, backbone)),
        cell("code", helper["GPU_PROBE"]),
        cell("code", (
            f"POOL_FILE = {manifest['pool_file']!r}\nPOOL_SHA256 = {manifest['pool_sha256']!r}\n"
            f"SELECTION_JSON = {selection_text!r}\n"
            f"SELECTION_SHA256 = {hashlib.sha256(selection_text.encode()).hexdigest()!r}\n"
            f"EXCLUDED_ZLIB_BASE64 = {base64.b64encode(zlib.compress(excluded_text.encode(), 9)).decode()!r}\n"
            f"EXCLUDED_SHA256 = {hashlib.sha256(excluded_text.encode()).hexdigest()!r}\n" + POOL)),
        cell("code", "".join(f"{name} = {value!r}\n" for name, value in settings.items()) + SUPERVISOR),
        cell("code", TRAIN_RUN if mode == "train" else PROBE_RUN),
    ]
    metadata = helper["_metadata"](username, slug, title, gpu=True, internet=False, kernel_sources=kernel_sources)
    return helper["_write"](Path(output_dir).expanduser().absolute(), cells, metadata, exporter, {
        "mode": mode, "backbone": backbone, "settings": settings, "kernel_sources": kernel_sources,
        "pool_dataset": manifest["pool_dataset"], "pool_release": POOL_INPUT["release"],
        "pool_sha256": manifest["pool_sha256"],
        "selected_rows": manifest["selected_rows"], "selected_ids_sha256": manifest["selected_ids_sha256"]})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--username", required=True)
    parser.add_argument("--mode", choices=("model-input", "pool-input", "probe", "train"), required=True)
    parser.add_argument("--backbone", choices=sorted(BACKBONES), default=DEFAULT_BACKBONE)
    parser.add_argument("--slug", help="Not for model-input or pool-input, whose notebook names are fixed")
    parser.add_argument("--title")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--selection-dir", type=Path, default=ROOT / "artifacts" / "pool-pretrain")
    parser.add_argument("--micro-batch", type=int, default=16)
    parser.add_argument("--step-batches", type=int, default=2)
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    parser.add_argument("--checkpoint-every", type=int, default=250)
    parser.add_argument("--eval-every", type=int, default=1700)
    parser.add_argument("--train-hours", type=float, default=TRAIN_HOURS)
    parser.add_argument("--resume-kernel", help="owner/slug/version of the earlier session's notebook")
    parser.add_argument("--skip-benchmark", action="store_true", help="Probe: only the short training")
    parser.add_argument("--benchmark-settings", nargs="+", metavar="BATCH:on|off",
                        help="Probe: these settings only, one per GPU in turn (default: five settings)")
    parser.add_argument("--changed", nargs="*", default=[],
                        help="Configuration fields that deliberately differ from the resumed checkpoint")
    args = parser.parse_args(argv)
    if args.mode in ("probe", "train") and not (args.slug and args.title):
        parser.error("--slug and --title are required for a probe or training notebook")
    groups = [] if args.skip_benchmark else None
    if args.benchmark_settings:
        groups = [args.benchmark_settings[0::2], args.benchmark_settings[1::2]]
    try:
        if args.mode == "model-input":
            result = build_model_input(args.username, args.output_dir, args.backbone)
        elif args.mode == "pool-input":
            result = build_pool_input(args.username, args.output_dir)
        else:
            result = build(args.username, args.output_dir, args.mode, args.slug, args.title,
                           selection_dir=args.selection_dir, micro_batch=args.micro_batch,
                           step_batches=args.step_batches,
                           gradient_checkpointing=not args.no_gradient_checkpointing,
                           checkpoint_every=args.checkpoint_every, eval_every=args.eval_every,
                           train_hours=args.train_hours, resume_kernel=args.resume_kernel,
                           benchmark_groups=groups, changed=tuple(args.changed), backbone=args.backbone)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
