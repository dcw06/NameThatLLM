#!/usr/bin/env python3
"""Prepare the private offline T4 notebook that checks the GLM likelihood stage
(docs/glm-likelihood.md); never push or submit it.

The notebook scores a sample of official passages under the open-weight GLM 5.3 Flash and
GLM 5.3 models, with the public binary and pipeline scripts, and keeps the feature tables and
the timings. Nothing is trained and no submission is written. `python -m
ntl.glm_likelihood_check` then compares the tables with the public ones.

Everything the notebook runs on the GPU is other participants' public work, pinned by hash:
- the `ntl-segrun` binary in the output of the public notebook `estopadilla/ntl-glm-prefix-ab`;
- the pipeline scripts in the payload of `estopadilla/0-716-robust-glm-5-3-likelihood-user-prefix`;
- the model segments in three public datasets.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import random
import runpy
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BINARY_KERNEL = "estopadilla/ntl-glm-prefix-ab/2"
BINARY_SHA256 = "a9e071e1529b46f2c79b11a1c0466a83e897bfd01bd0d3fc28f3a859626f25b0"
PAYLOAD_SHA256 = "8e955eb2ef8056a6994ea6ed9ae184f33646f8f50dee037117122c62f0d52b27"
PAYLOAD_FILES = ("run_pipeline.py", "segio.py", "features.py")
# The original uploads. Until November 30, 2026 the pins were byte copies of them
# (`jamesliebel/glm53-*-mirror`), whose owner then withdrew the files.
SEGMENT_DATASETS = ["jinghengwu/ntl-flash-iq3xxs-segs", "jinghengwu/ntl-glm53-iq3xxs-segs-a",
                    "jinghengwu/ntl-glm53-iq3xxs-segs-b"]
# The settings the public feature tables were computed with.
SETTINGS = {
    "PREFIX": "[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>{user}<|assistant|><think></think>",
    "USER_TEMPLATE": "Write a single paragraph of about {n_words} words, with no title or headings.",
    "MAX_TEXT_TOKENS": 160,
    "SEQ_BATCH": 8,
    "SEGMENTS": {"flash": ["flash_iq3xxs-seg*-of-06-*.gguf", 6], "glm53": ["glm53_iq3xxs-seg*-of-19-*.gguf", 19]},
}
SAMPLE_SEED = 2026


SETUP = '''\
import base64
import csv
import glob
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

NOTEBOOK_STARTED = time.time()

def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()

official = [Path("/kaggle/input/competitions/name-that-llm"), Path("/kaggle/input/name-that-llm")]
official = [path for path in official if (path / "train.csv").is_file()]
if len(official) != 1:
    raise RuntimeError("Attach the official Name That LLM competition data exactly once")
TRAIN = official[0] / "train.csv"

# The public pipeline scripts, exactly the bytes of the public notebook's payload.
raw = base64.b64decode(PAYLOAD)
assert hashlib.sha256(raw).hexdigest() == PAYLOAD_SHA256
SCRIPTS = Path("/kaggle/temp/glm-scripts")
SCRIPTS.mkdir(parents=True, exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as archive:
    for name in PAYLOAD_FILES:
        (SCRIPTS / name).write_bytes(archive.extractfile(name).read())

# The public binary, exactly the pinned build, with the CUDA 13 runtime it ships next to it.
binaries = [path for path in sorted(glob.glob("/kaggle/input/**/ntl-bin/ntl-segrun", recursive=True))
            if file_sha256(path) == BINARY_SHA256 and (Path(path).parent / "lib" / "libcublasLt.so.13").is_file()]
if not binaries:
    raise RuntimeError("Attach the output of the public notebook that holds the pinned ntl-segrun")
BIN = Path("/kaggle/temp/glm-bin")
BIN.mkdir(parents=True, exist_ok=True)
shutil.copy(binaries[0], BIN / "ntl-segrun")
os.chmod(BIN / "ntl-segrun", 0o755)
GLM_ENV = dict(os.environ, LD_LIBRARY_PATH=str(Path(binaries[0]).parent / "lib") + ":" + os.environ.get("LD_LIBRARY_PATH", ""))
print("Binary:", binaries[0])

# One folder of links per model: the same segment may be mounted from more than one place.
SEGMENT_DIRS = {}
for tag, (pattern, count) in SEGMENTS.items():
    found = {}
    for path in sorted(glob.glob("/kaggle/input/**/" + pattern, recursive=True)):
        found.setdefault(os.path.basename(path), path)
    if len(found) != count:
        raise RuntimeError(f"Expected {count} {tag} segments; found {len(found)}")
    SEGMENT_DIRS[tag] = Path(f"/kaggle/temp/glm-segments-{tag}")
    SEGMENT_DIRS[tag].mkdir(parents=True, exist_ok=True)
    for name, path in found.items():
        if not (SEGMENT_DIRS[tag] / name).exists():
            (SEGMENT_DIRS[tag] / name).symlink_to(path)
    print(tag, "segments:", count, "|", sum(os.path.getsize(path) for path in found.values()) / 1e9, "GB")
print(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout)
print(subprocess.run(["df", "-h", "/kaggle/temp", "/kaggle/working"], capture_output=True, text=True).stdout)
'''


RUN = '''\
# The sampled official passages, in the order of SAMPLE_IDS.
with open(TRAIN, encoding="utf-8", newline="") as handle:
    by_id = {row["id"]: row["text"] for row in csv.DictReader(handle)}
missing = [name for name in SAMPLE_IDS if name not in by_id]
if missing:
    raise RuntimeError(f"{len(missing)} sampled ids are not in train.csv")
QUERY = "/kaggle/temp/glm-query.csv"
with open(QUERY, "w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=["id", "text"])
    writer.writeheader()
    writer.writerows({"id": name, "text": by_id[name]} for name in SAMPLE_IDS)

OUTPUT = Path("/kaggle/working/glm_likelihood")
OUTPUT.mkdir(parents=True, exist_ok=True)
CHECK = {"passages": len(SAMPLE_IDS), "binary_sha256": BINARY_SHA256, "payload_sha256": PAYLOAD_SHA256,
         "prefix": PREFIX, "user_template": USER_TEMPLATE, "max_text_tokens": MAX_TEXT_TOKENS,
         "seq_batch": SEQ_BATCH, "seconds": {}}
for tag in ("flash", "glm53"):
    command = [sys.executable, str(SCRIPTS / "run_pipeline.py"), "--bin", str(BIN),
               "--segs", str(SEGMENT_DIRS[tag] / "*.gguf"), "--csv", QUERY, "--out", str(OUTPUT), "--tag", tag,
               "--work", "/kaggle/temp/glm-work", "--seq-batch", str(SEQ_BATCH), "--state-dtype", "auto",
               "--max-text-tokens", str(MAX_TEXT_TOKENS), "--prefix", PREFIX, "--user-template", USER_TEMPLATE]
    started = time.time()
    process = subprocess.Popen(command, env=GLM_ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in process.stdout:
        print(line.rstrip()[:400], flush=True)
    CHECK["seconds"][tag] = time.time() - started
    CHECK["exit_code_" + tag] = process.wait()
    # The per-token arrays are large and stored with pickled ids; the feature table is what is checked.
    (OUTPUT / f"{tag}_scores.npz").unlink(missing_ok=True)
    (OUTPUT / "check.json").write_text(json.dumps(CHECK, indent=2) + chr(10))
    if CHECK["exit_code_" + tag] != 0:
        raise RuntimeError(f"The {tag} pipeline failed; see {tag}_run.log")
CHECK["notebook_seconds"] = time.time() - NOTEBOOK_STARTED
(OUTPUT / "check.json").write_text(json.dumps(CHECK, indent=2) + chr(10))
print(json.dumps(CHECK, indent=2))
'''


def sample_ids(train: str | Path, count: int) -> list[str]:
    """A fixed random sample of official passage ids."""
    sys.path.insert(0, str(ROOT / "src"))
    from ntl.data import read_train

    ids = sorted(read_train(train)["id"])
    if not 0 < count <= len(ids):
        raise ValueError(f"The sample must hold between 1 and {len(ids)} passages")
    return random.Random(SAMPLE_SEED).sample(ids, count)


def build(username: str, output_dir: str | Path, slug: str, title: str, *, train: str | Path,
          payload: str | Path, passages: int = 300) -> dict:
    """The check notebook for a sample of `passages` official passages."""
    helper = runpy.run_path(str(ROOT / "scripts" / "prepare_blend_submission.py"))
    exporter = runpy.run_path(str(ROOT / "scripts" / "build_kaggle_notebooks.py"))
    raw = Path(payload).read_bytes()
    if hashlib.sha256(raw).hexdigest() != PAYLOAD_SHA256:
        raise ValueError("The payload is not the pinned one of the public notebook")
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as archive:
        if not set(PAYLOAD_FILES) <= set(archive.getnames()):
            raise ValueError("The payload does not hold the pipeline scripts")
    ids = sample_ids(train, passages)
    settings = {**SETTINGS, "BINARY_SHA256": BINARY_SHA256, "PAYLOAD_SHA256": PAYLOAD_SHA256,
                "PAYLOAD_FILES": list(PAYLOAD_FILES), "SAMPLE_IDS": ids,
                "PAYLOAD": base64.b64encode(raw).decode()}
    cell = exporter["cell"]
    cells = [
        cell("markdown", f'''\
        # Name That LLM: check of the GLM likelihood stage

        Private offline T4 x2 notebook; nothing is trained and no submission is written. It
        scores {passages} official passages under GLM 5.3 Flash and GLM 5.3 and keeps the
        feature tables and timings, to compare with the public feature tables.

        Everything run here is other participants' public work, pinned by SHA-256: the
        `ntl-segrun` binary and the pipeline scripts of estopadilla, on layer segments
        uploaded by jinghengwu of Z.AI's open GLM 5.3 weights. Attach the competition data,
        the three segment datasets and the output of `{BINARY_KERNEL.rsplit("/", 1)[0]}`.
        '''),
        cell("code", "".join(f"{name} = {value!r}\n" for name, value in settings.items())),
        cell("code", SETUP),
        cell("code", RUN),
    ]
    metadata = helper["_metadata"](username, slug, title, gpu=True, internet=False, kernel_sources=[BINARY_KERNEL])
    metadata["dataset_sources"] = list(SEGMENT_DATASETS)
    return helper["_write"](Path(output_dir).expanduser().absolute(), cells, metadata, exporter, {
        "passages": passages, "sample_seed": SAMPLE_SEED, "sample_ids_sha256": hashlib.sha256(
            json.dumps(ids).encode()).hexdigest(),
        "kernel_sources": [BINARY_KERNEL], "dataset_sources": list(SEGMENT_DATASETS),
        "binary_sha256": BINARY_SHA256, "payload_sha256": PAYLOAD_SHA256,
        "settings": {key: SETTINGS[key] for key in ("PREFIX", "USER_TEMPLATE", "MAX_TEXT_TOKENS", "SEQ_BATCH")}})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--username", required=True)
    parser.add_argument("--slug", default="name-that-llm-glm-likelihood-check")
    parser.add_argument("--title", default="Name That LLM GLM likelihood check")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts" / "glm_likelihood_check")
    parser.add_argument("--train", type=Path, default=ROOT / "data" / "raw" / "train.csv")
    parser.add_argument("--payload", type=Path,
                        default=ROOT / "artifacts" / "glm-likelihood" / "public" / "v1-payload.tar.gz")
    parser.add_argument("--passages", type=int, default=300)
    args = parser.parse_args(argv)
    try:
        result = build(args.username, args.output_dir, args.slug, args.title, train=args.train,
                       payload=args.payload, passages=args.passages)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
