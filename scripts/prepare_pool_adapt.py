#!/usr/bin/env python3
"""Prepare the private offline T4 notebook for stage 2 (docs/pool-adapt.md); never push or
submit it.

The notebook adapts the pool-pretrained adapters to the official passages, one fit per
partition of the folds file (`python -m ntl.pool_adapt folds`). One process per GPU works
through the same list of partitions. The starting checkpoint is the one the submitted mix
recipe pins, by the SHA-256 of its weights.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_KERNEL = "daichongwei06/name-that-llm-qwen-model-input/1"
DEPENDENCY_KERNEL = "daichongwei06/name-that-llm-neural-wheels/1"
# Kaggle stops a notebook at 12 hours. Fits still running at this point are stopped, so the
# finished ones are kept as output.
LIMIT_HOURS = 10.5


START_DISCOVERY = '''\
# Attach the pretraining notebook's output. Every fit starts from the pinned checkpoint only.
def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()

start_candidates = sorted(path.parent for path in Path("/kaggle/input").rglob(PINNED["name"] + "/model.pt"))
if len(start_candidates) != 1:
    raise RuntimeError("Attach the output of " + PINNED["kernel"] + " exactly once; found " + str(start_candidates))
START_DIR = str(start_candidates[0])
if file_sha256(start_candidates[0] / "model.pt") != PINNED["model_sha256"]:
    raise RuntimeError("The attached checkpoint is not the pinned one")
print("Starting checkpoint:", START_DIR, "| step", PINNED["step"], "of", PINNED["total_steps"])
assert hashlib.sha256(FOLDS_CSV.encode()).hexdigest() == FOLDS_SHA256
FOLDS_PATH = "/kaggle/working/folds.csv"
Path(FOLDS_PATH).write_bytes(FOLDS_CSV.encode())
'''


RUN = '''\
import shutil
import subprocess
OUTPUT = Path("/kaggle/working/pool_adapt")
OUTPUT.mkdir(parents=True, exist_ok=True)
gpus = int(subprocess.run([RUNTIME_PYTHON, "-c", "import torch; print(torch.cuda.device_count())"],
                          check=True, env=RUNTIME_ENV, capture_output=True, text=True).stdout.strip())
if gpus < 1:
    raise RuntimeError("Stage 2 needs a GPU")
DEADLINE = NOTEBOOK_STARTED + LIMIT_HOURS * 3600
ARGUMENTS = ["fit", "--train", TRAIN, "--folds", FOLDS_PATH, "--start", START_DIR,
             "--start-sha256", PINNED["model_sha256"], "--model-path", MODEL_DIR,
             "--output-dir", str(OUTPUT), "--device", "cuda:0"]

def state(name):
    return next((kind for kind in ("fit", "failed") if (OUTPUT / name / f"{kind}.json").is_file()), None)

def run_workers(names, attempt):
    """One process per GPU. Each claims the next partition nobody has taken, until none is left."""
    started = []
    for gpu in range(gpus):
        environment = dict(RUNTIME_ENV, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1")
        log = open(OUTPUT / f"attempt{attempt}-gpu{gpu}.log", "w")
        started.append((subprocess.Popen([RUNTIME_PYTHON, "-m", "ntl.pool_adapt", *ARGUMENTS, "--partitions", *names],
                                         env=environment, stdout=log, stderr=subprocess.STDOUT), log))
    printed = [0] * gpus
    while True:
        codes = [process.poll() for process, _ in started]
        for gpu in range(gpus):
            lines = (OUTPUT / f"attempt{attempt}-gpu{gpu}.log").read_text(errors="replace").splitlines()
            for line in lines[printed[gpu]:]:
                print(f"[gpu{gpu}] {line[:420]}", flush=True)
            printed[gpu] = len(lines)
        if all(code is not None for code in codes):
            break
        if time.time() > DEADLINE:
            for process, _ in started:
                if process.poll() is None:
                    process.kill()
        time.sleep(60)
    for _, log in started:
        log.close()
    return codes

attempt, names = 0, list(PARTITIONS)
while True:
    codes = run_workers(names, attempt)
    names = [name for name in PARTITIONS if state(name) is None]
    print(f"Attempt {attempt}: exit codes {codes} after {time.time() - NOTEBOOK_STARTED:.0f} s; unfinished: {names}")
    attempt += 1
    if not names or attempt > MAX_RESTARTS or time.time() > DEADLINE:
        break
    # A partition that was claimed and not finished is fitted again from the start.
    for name in names:
        shutil.rmtree(OUTPUT / name, ignore_errors=True)
STATUS = {"partitions": list(PARTITIONS), "fitted": [name for name in PARTITIONS if state(name) == "fit"],
          "failed": [name for name in PARTITIONS if state(name) == "failed"], "unfinished": names,
          "attempts": attempt, "gpus": gpus, "seconds": time.time() - NOTEBOOK_STARTED}
(OUTPUT / "status.json").write_text(json.dumps(STATUS, indent=2) + chr(10))
print(json.dumps(STATUS, indent=2))
# Held-out balanced accuracy of each fit after each epoch. The notebook ends normally even if
# some fits are missing, so the finished ones are kept as output.
for name in STATUS["fitted"]:
    record = json.loads((OUTPUT / name / "fit.json").read_text())
    scores = [f"{entry['heldout']['balanced_accuracy']:.4f}" for entry in record["by_epoch"] if "heldout" in entry]
    print(f"{name:16s} rows {record['training_rows']:5d} | {record['train_seconds']:6.0f} s | "
          f"skipped {record['skipped_steps']} | held out by epoch: {scores}")
if STATUS["failed"] or STATUS["unfinished"]:
    print("STAGE 2 IS INCOMPLETE:", STATUS["failed"], STATUS["unfinished"])
'''


def build(username: str, output_dir: str | Path, slug: str, title: str, *,
          folds_path: str | Path = ROOT / "artifacts" / "pool-adapt" / "folds.csv",
          mix_recipe: str | Path = ROOT / "artifacts" / "pool-pretrain" / "mix-recipe.json",
          partitions: list[str] | None = None, limit_hours: float = LIMIT_HOURS) -> dict:
    """The stage-2 notebook for the given partitions (default: all of the folds file)."""
    sys.path.insert(0, str(ROOT / "src"))
    from ntl import pool_adapt, pool_submit

    if not 0 < limit_hours <= LIMIT_HOURS:
        raise ValueError(f"Fits must stop within {LIMIT_HOURS} hours: Kaggle stops a notebook at 12")
    helper = runpy.run_path(str(ROOT / "scripts" / "prepare_blend_submission.py"))
    pool_helper = runpy.run_path(str(ROOT / "scripts" / "prepare_pool_pretrain.py"))
    exporter = runpy.run_path(str(ROOT / "scripts" / "build_kaggle_notebooks.py"))
    recipe = json.loads(Path(mix_recipe).read_text(encoding="utf-8"))
    if recipe.get("kind") != pool_submit.RECIPE_KIND:
        raise ValueError("The starting checkpoint is taken from a frozen pool mix recipe")
    pinned = {key: recipe["checkpoint"][key] for key in ("kernel", "name", "step", "total_steps", "model_sha256")}
    helper["_pinned"](pinned["kernel"], "Pretraining kernel")
    folds_text = Path(folds_path).read_bytes().decode("utf-8")
    header = folds_text.splitlines()[0].split(",")
    counts = {split: len({line.split(",")[index] for line in folds_text.splitlines()[1:]})
              for index, split in enumerate(header) if split != "id"}
    available = [f"{split}-fold{fold}" for split, count in counts.items() for fold in range(count)] + [pool_adapt.ALL]
    partitions = available if partitions is None else list(partitions)
    if not partitions or len(set(partitions)) != len(partitions) or set(partitions) - set(available):
        raise ValueError(f"Partitions must be distinct names from {available}")
    sources = pool_helper["needed_sources"](exporter["package_sources"](), "pool_adapt")
    dependencies = exporter["dependency_cell"](neural=True)
    original = 'RUNTIME_DIR = Path("/kaggle/working/ntl_env")'
    if original not in dependencies:
        raise ValueError("Shared dependency cell changed; review the runtime location")
    dependencies = dependencies.replace(original, 'RUNTIME_DIR = Path("/tmp/ntl_env")')
    folds_sha256 = hashlib.sha256(folds_text.encode()).hexdigest()
    kernel_sources = [MODEL_KERNEL, DEPENDENCY_KERNEL, pinned["kernel"]]
    settings = {"PINNED": pinned, "PARTITIONS": partitions, "MAX_RESTARTS": 1, "LIMIT_HOURS": limit_hours,
                "FOLDS_SHA256": folds_sha256}
    cell = exporter["cell"]
    cells = [
        cell("markdown", f'''\
        # Name That LLM: stage 2, adapting the pool-pretrained adapters to the official passages

        Private offline T4 notebook; no competition submission is created. Every fit starts
        from `{pinned["name"]}` of `{pinned["kernel"]}` and trains {pool_adapt.EPOCHS} epochs on
        the official passages it does not hold out, at half of stage 1's learning rates. Each
        fold's held-out passages are scored after each epoch; `all` holds nothing out and saves
        its weights. Attach the competition data, the Qwen snapshot, the neural wheels and the
        pretraining notebook's output.
        '''),
        cell("code", "import time\nNOTEBOOK_STARTED = time.time()\n" + exporter["bootstrap"](sources)),
        cell("code", dependencies),
        cell("code", exporter["DATA_DISCOVERY"]),
        cell("code", exporter["MODEL_DISCOVERY"]),
        cell("code", helper["GPU_PROBE"]),
        cell("code", "".join(f"{name} = {value!r}\n" for name, value in settings.items())
             + f"FOLDS_CSV = {folds_text!r}\n" + START_DISCOVERY),
        cell("code", RUN),
    ]
    metadata = helper["_metadata"](username, slug, title, gpu=True, internet=False, kernel_sources=kernel_sources)
    return helper["_write"](Path(output_dir).expanduser().absolute(), cells, metadata, exporter, {
        "partitions": partitions, "kernel_sources": kernel_sources, "start": pinned, "folds_sha256": folds_sha256,
        "epochs": pool_adapt.EPOCHS, "changes_from_stage_1": pool_adapt.CHANGES,
        "embedded_modules": sorted(sources)})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--username", required=True)
    parser.add_argument("--slug", default="name-that-llm-pool-adapt")
    parser.add_argument("--title", default="Name That LLM pool adapt")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts" / "pool_adapt_run")
    parser.add_argument("--folds", type=Path, default=ROOT / "artifacts" / "pool-adapt" / "folds.csv")
    parser.add_argument("--mix-recipe", type=Path, default=ROOT / "artifacts" / "pool-pretrain" / "mix-recipe.json")
    parser.add_argument("--partitions", nargs="+", help="default: every partition of the folds file")
    parser.add_argument("--limit-hours", type=float, default=LIMIT_HOURS)
    args = parser.parse_args(argv)
    try:
        result = build(args.username, args.output_dir, args.slug, args.title, folds_path=args.folds,
                       mix_recipe=args.mix_recipe, partitions=args.partitions, limit_hours=args.limit_hours)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
