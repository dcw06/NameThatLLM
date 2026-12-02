#!/usr/bin/env python3
"""Prepare the private Kaggle notebook that extracts frozen NF4 Qwen3-8B-Base features for the
distractor passages of docs/prompt-mates.md; never launch or submit it.

The notebook runs offline on the attached model snapshot, wheels and audited Open Pool release.
It takes the distractors from the pool by id, checks that their text is the selected one, and
runs `ntl.ensemble extract` on them: the frozen recipe of the official passages' features. With
two GPUs it extracts two halves at once; a half has an even number of passages, so every batch
of two is the one a single pass would form. It also extracts the first official passages
again, so that the run can be compared with their cached features.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import runpy
import zlib
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SLUG = "name-that-llm-prompt-mate-features"
DEFAULT_TITLE = "Name That LLM prompt mate features"
AGAIN_ROWS = 16


INPUTS = '''\
import base64
import hashlib
import zlib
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
IDS = json.loads(zlib.decompress(base64.b64decode(IDS_ZLIB_BASE64)).decode("utf-8"))
INPUT_DIR = Path("/kaggle/working/inputs")
INPUT_DIR.mkdir(parents=True, exist_ok=True)
(INPUT_DIR / "distractor_ids.json").write_text(json.dumps(IDS))
print("Audited pool:", POOL_PATH, "| distractor passages:", len(IDS))
'''


RUN = '''\
import subprocess
import time
prepare_code = """
import hashlib, json, sys
from pathlib import Path
import pandas as pd
from ntl.data import read_train
ids = json.loads(Path(sys.argv[2]).read_text())
pool = pd.read_parquet(sys.argv[1], columns=['id', 'text']).set_index('id')
chosen = pool.loc[ids].reset_index()
assert len(chosen) == len(set(ids)) == int(sys.argv[3]), 'Unexpected number of distractor passages'
content = chr(30).join(one + chr(31) + text for one, text in zip(chosen['id'], chosen['text']))
assert hashlib.sha256(content.encode('utf-8')).hexdigest() == sys.argv[4], 'The passages are not the selected ones'
parts = int(sys.argv[5])
size = -(-len(chosen) // parts)
size += size % 2
for part in range(parts):
    chosen.iloc[part * size:(part + 1) * size].to_csv(Path(sys.argv[6]) / f'distractors-{part}.csv', index=False)
again = read_train(sys.argv[7]).head(int(sys.argv[8]))[['id', 'text']]
again.to_csv(Path(sys.argv[6]) / 'official-again.csv', index=False)
print(json.dumps({'distractors': len(chosen), 'parts': parts, 'rows_per_part': size, 'official_again': len(again)}))
"""
gpus = int(subprocess.run([RUNTIME_PYTHON, "-c", "import torch; print(torch.cuda.device_count())"],
                          check=True, env=RUNTIME_ENV, capture_output=True, text=True).stdout.strip())
PARTS = min(gpus, 2)
subprocess.run([RUNTIME_PYTHON, "-c", prepare_code, POOL_PATH, str(INPUT_DIR / "distractor_ids.json"), str(len(IDS)),
                CONTENT_SHA256, str(PARTS), str(INPUT_DIR), TRAIN, str(AGAIN_ROWS)], check=True, env=RUNTIME_ENV)
FEATURES = Path("/kaggle/working/features")
FEATURES.mkdir(parents=True, exist_ok=True)
started = time.perf_counter()


def extract(name, gpu):
    # The frozen recipe of the official passages: NF4, 24 blocks, blocks 7 and 22, batches of two.
    environment = dict(RUNTIME_ENV, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1")
    log = open(FEATURES / f"{name}.log", "w")
    process = subprocess.Popen(
        [RUNTIME_PYTHON, "-m", "ntl.ensemble", "extract", "--input", str(INPUT_DIR / f"{name}.csv"),
         "--model-path", MODEL_DIR, "--output", str(FEATURES / f"qwen3-8b-base-{name}.npz"), "--device", "cuda:0"],
        env=environment, stdout=log, stderr=subprocess.STDOUT)
    return process, log, name


def finish(jobs):
    failed = []
    for process, log, name in jobs:
        code = process.wait()
        log.close()
        print(f"--- {name} exited {code} after {time.perf_counter() - started:.0f} s ---")
        print((FEATURES / f"{name}.log").read_text()[-3000:])
        if code != 0:
            failed.append(name)
    if failed:
        raise RuntimeError(f"Feature extraction failed for {failed}; see features/*.log")


finish([extract(f"distractors-{part}", part) for part in range(PARTS)])
finish([extract("official-again", 0)])
print("Features saved", round(time.time() - NOTEBOOK_STARTED), "s after the notebook started, on", PARTS, "GPU(s)")
'''


def content_sha256(distractors: pd.DataFrame) -> str:
    """Identity of the distractors' ids and texts in their order, as the notebook computes it."""
    content = chr(30).join(one + chr(31) + text for one, text in zip(distractors["id"], distractors["text"]))
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def build(username: str, output_dir: str | Path, distractors_path: str | Path, *, slug: str = DEFAULT_SLUG,
          title: str = DEFAULT_TITLE) -> dict:
    distractors_path = Path(distractors_path)
    pretrain = runpy.run_path(str(ROOT / "scripts" / "prepare_pool_pretrain.py"))
    helper = runpy.run_path(str(ROOT / "scripts" / "prepare_blend_submission.py"))
    exporter = runpy.run_path(str(ROOT / "scripts" / "build_kaggle_notebooks.py"))
    from ntl import pool_pretrain
    from ntl.pool_pretrain import sha256_file

    manifest = json.loads(distractors_path.with_suffix(".json").read_text())
    if manifest["file_sha256"] != sha256_file(distractors_path) or manifest["pool_sha256"] != pool_pretrain.POOL_SHA256:
        raise ValueError("The distractors are not the selected ones of the audited pool release")
    distractors = pd.read_csv(distractors_path, dtype=str, keep_default_na=False)
    ids = distractors["id"].tolist()
    if len(ids) != manifest["rows"] or len(set(ids)) != len(ids) or len(ids) % 2:
        raise ValueError("Expected an even number of distinct distractor passages")
    sources = pretrain["needed_sources"](exporter["package_sources"](), "ensemble")
    kernel_sources = [pretrain["_backbone"](pretrain["DEFAULT_BACKBONE"])["kernel"], pretrain["DEPENDENCY_KERNEL"],
                      pretrain["POOL_INPUT"]["kernel"]]
    dependencies = exporter["dependency_cell"](neural=True)
    original = 'RUNTIME_DIR = Path("/kaggle/working/ntl_env")'
    if original not in dependencies:
        raise ValueError("Shared dependency cell changed; review the runtime location")
    dependencies = dependencies.replace(original, 'RUNTIME_DIR = Path("/tmp/ntl_env")')
    packed = base64.b64encode(zlib.compress(json.dumps(ids).encode(), 9)).decode()
    cell = exporter["cell"]
    cells = [
        cell("markdown", f'''\
        # Name That LLM: frozen features of the prompt-mate distractors

        Private offline T4 notebook; no competition submission is created. It extracts the
        frozen Qwen3-8B-Base features (NF4, 24 blocks, masked means after blocks 7 and 22) of
        {len(ids):,} passages of the public Open Pool (`{pool_pretrain.POOL_DATASET}`,
        CC BY-SA 4.0), exactly as for the official passages, and of the first {AGAIN_ROWS}
        official passages again. Attach the competition data, the model snapshot, the neural
        wheels and the pool-input notebook's output.
        '''),
        cell("code", "import time\nNOTEBOOK_STARTED = time.time()\n" + exporter["bootstrap"](sources)),
        cell("code", dependencies),
        cell("code", exporter["DATA_DISCOVERY"]),
        cell("code", pretrain["model_discovery"](exporter, pretrain["DEFAULT_BACKBONE"])),
        cell("code", helper["GPU_PROBE"]),
        cell("code", (
            f"POOL_FILE = {pool_pretrain.POOL_FILE!r}\nPOOL_SHA256 = {pool_pretrain.POOL_SHA256!r}\n"
            f"IDS_ZLIB_BASE64 = {packed!r}\nCONTENT_SHA256 = {content_sha256(distractors)!r}\n"
            f"AGAIN_ROWS = {AGAIN_ROWS}\n" + INPUTS)),
        cell("code", RUN),
    ]
    metadata = helper["_metadata"](username, slug, title, gpu=True, internet=False, kernel_sources=kernel_sources)
    return helper["_write"](Path(output_dir).expanduser().absolute(), cells, metadata, exporter, {
        "kernel_sources": kernel_sources, "pool_sha256": pool_pretrain.POOL_SHA256, "distractors": len(ids),
        "distractor_ids_sha256": manifest["ids_sha256"], "distractors_file_sha256": manifest["file_sha256"],
        "official_again": AGAIN_ROWS})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--username", required=True)
    parser.add_argument("--distractors", type=Path, default=ROOT / "artifacts" / "prompt-mates" / "distractors.csv",
                        help="the .csv of `ntl.prompt_mates distractors`; its manifest lies next to it")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts" / "prompt_mate_features")
    parser.add_argument("--slug", default=DEFAULT_SLUG)
    parser.add_argument("--title", default=DEFAULT_TITLE)
    args = parser.parse_args(argv)
    try:
        result = build(args.username, args.output_dir, args.distractors, slug=args.slug, title=args.title)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
