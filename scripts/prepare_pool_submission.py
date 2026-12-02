#!/usr/bin/env python3
"""Prepare the offline submission that mixes the incumbent with the pool-pretrained adapters;
never push or submit."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import runpy
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUBMISSION_SLUG = "name-that-llm-pool-mix-submission"
STYLEDISTANCE_KERNEL = "daichongwei06/name-that-llm-styledistance-model-input/1"
REHEARSAL_ROWS = 4000
REHEARSAL_BELOW_ROWS = 1000
# The GLM likelihood stage (docs/glm-likelihood.md). The rehearsal scores this many passages
# under the two GLM models; all work of the stage ends this many hours after the notebook starts.
GLM_REHEARSAL_PASSAGES = 400
GLM_DEADLINE_HOURS = 8.0
# What the stage runs is pinned where the check notebook pins it.
GLM_PINS = runpy.run_path(str(ROOT / "scripts" / "prepare_glm_likelihood_check.py"))


CHECKPOINT_DISCOVERY = '''\
# Attach the pretraining notebook's output. Only the checkpoint the mix recipe pins is scored.
MIX_RECIPE = json.loads(MIX_RECIPE_JSON)
PINNED = MIX_RECIPE["checkpoint"]

def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()

checkpoint_candidates = sorted(path.parent for path in Path("/kaggle/input").rglob(PINNED["name"] + "/model.pt"))
if len(checkpoint_candidates) != 1:
    raise RuntimeError("Attach the output of " + PINNED["kernel"] + " exactly once; found "
                       + str(checkpoint_candidates))
CHECKPOINT_DIR = str(checkpoint_candidates[0])
if file_sha256(checkpoint_candidates[0] / "model.pt") != PINNED["model_sha256"]:
    raise RuntimeError("The attached checkpoint is not the one the mix recipe pins")
# The scores that checkpoint's own run recorded for every official passage.
RECORDED_SCORES = str(checkpoint_candidates[0].parent / f"official-step{PINNED['step']:06d}.parquet")
if file_sha256(RECORDED_SCORES) != MIX_RECIPE["official_scores_sha256"]:
    raise RuntimeError("The recorded official scores are not the ones the mix weight was chosen on")
print("Pinned checkpoint:", CHECKPOINT_DIR, "| step", PINNED["step"], "of", PINNED["total_steps"])
'''


ADAPTED_DISCOVERY = '''\
# Attach the stage-2 notebook's output and the pretraining notebook's. Only the fit the mix
# recipe pins is scored. The stage-1 checkpoint it started from checks the scoring path.
MIX_RECIPE = json.loads(MIX_RECIPE_JSON)
START_RECIPE = json.loads(START_RECIPE_JSON)
PINNED, START = MIX_RECIPE["checkpoint"], START_RECIPE["checkpoint"]

def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()

def attached(pinned):
    """The attached directory with this checkpoint's name that holds exactly its weights.
    Another notebook's checkpoint may have the same name; the hash decides."""
    named = sorted(path.parent for path in Path("/kaggle/input").rglob(pinned["name"] + "/model.pt"))
    candidates = [path for path in named if file_sha256(path / "model.pt") == pinned["model_sha256"]]
    if not candidates:
        raise RuntimeError("Attach the output of " + pinned["kernel"] + ": none of " + str(named)
                           + " holds the pinned weights")
    return candidates[0]

CHECKPOINT_DIR = str(attached(PINNED))
START_DIR = str(attached(START))
# The scores the stage-1 run recorded for every official passage.
RECORDED_SCORES = str(Path(START_DIR).parent / f"official-step{START['step']:06d}.parquet")
if file_sha256(RECORDED_SCORES) != START_RECIPE["official_scores_sha256"]:
    raise RuntimeError("The recorded official scores are not the ones the stage-1 recipe pins")
print("Pinned stage-2 fit:", CHECKPOINT_DIR, "| started from", START_DIR, "at step", START["step"])
'''


# A second member (docs/second-member.md): its backbone snapshot is found by the cell before.
PAIR_DISCOVERY = '''\
# The second member: its fit on every official passage and the stage-1 checkpoint that fit
# started from, both pinned by the pair recipe.
PAIR_RECIPE = json.loads(PAIR_RECIPE_JSON)
SECOND_CHECKPOINT_DIR = str(attached(PAIR_RECIPE["checkpoint"]))
SECOND_START_DIR = str(attached(PAIR_RECIPE["start"]))
SECOND_RECORDED_SCORES = str(Path(SECOND_START_DIR).parent / f"official-step{PAIR_RECIPE['start']['step']:06d}.parquet")
if file_sha256(SECOND_RECORDED_SCORES) != PAIR_RECIPE["start"]["official_scores_sha256"]:
    raise RuntimeError("The second member's recorded official scores are not the ones the pair recipe pins")
print("Second member:", SECOND_CHECKPOINT_DIR, "| started from", SECOND_START_DIR, "| share", PAIR_RECIPE["u"])
'''

# In score_and_mix the first member's scores take another name, and the adapters' scores are
# the two members at the frozen share.
ONE_MEMBER = '''\
                                    "--checkpoint", CHECKPOINT_DIR, "--recipe", MIX_RECIPE_PATH,
                                    "--output", str(directory / "pool_probabilities.parquet"),
                                    "--device", "cuda:0"])
'''
TWO_MEMBERS = '''\
                                    "--checkpoint", CHECKPOINT_DIR, "--recipe", MIX_RECIPE_PATH,
                                    "--output", str(directory / "first_probabilities.parquet"),
                                    "--device", "cuda:0"])
    # The second member, on its own backbone, and then the two at the frozen share.
    run_runtime("ntl.pair_submit", ["score", "--test", test, "--model-path", SECOND_MODEL_DIR,
                                    "--checkpoint", SECOND_CHECKPOINT_DIR, "--recipe", PAIR_RECIPE_PATH,
                                    "--output", str(directory / "second_probabilities.parquet"),
                                    "--device", "cuda:0"])
    run_runtime("ntl.pair_submit", ["combine", "--test", test,
                                    "--first", str(directory / "first_probabilities.parquet"),
                                    "--second", str(directory / "second_probabilities.parquet"),
                                    "--recipe", PAIR_RECIPE_PATH,
                                    "--output", str(directory / "pool_probabilities.parquet")])
'''
ONE_MEMBER_PROFILES = '("incumbent_profile.json", "pool_probabilities_profile.json", "submission_profile.json")'
TWO_MEMBER_PROFILES = ('("incumbent_profile.json", "first_probabilities_profile.json", '
                       '"second_probabilities_profile.json",\n'
                       '                 "pool_probabilities_profile.json", "submission_profile.json")')
ONE_MEMBER_FITTED = '["fitted", "--scores", str(rehearsal_dir / "pool_probabilities.parquet"),'
TWO_MEMBER_FITTED = '["fitted", "--scores", str(rehearsal_dir / "first_probabilities.parquet"),'

# The first member's two checks again, for the second member on its backbone.
PAIR_CHECKS = '''\
    # 3. The second member's fit knows the official passages.
    run_runtime("ntl.pair_submit", ["fitted", "--scores", str(rehearsal_dir / "second_probabilities.parquet"),
                                    "--sources", str(rehearsal_dir / "sources.csv"), "--train", TRAIN,
                                    "--recipe", PAIR_RECIPE_PATH, "--output", "/kaggle/working/second-fitted.json"])
    # 4. This scoring path gives its stage-1 checkpoint the scores that checkpoint's run recorded.
    run_runtime("ntl.pair_submit", ["score", "--start", "--test", str(rehearsal_path),
                                    "--model-path", SECOND_MODEL_DIR, "--checkpoint", SECOND_START_DIR,
                                    "--recipe", PAIR_RECIPE_PATH,
                                    "--output", str(rehearsal_dir / "second_start_probabilities.parquet"),
                                    "--device", "cuda:0"])
    shutil.copy(rehearsal_dir / "second_start_probabilities_profile.json",
                kept / "second_start_probabilities_profile.json")
    run_runtime("ntl.pair_submit", ["reproduce", "--scores", str(rehearsal_dir / "second_start_probabilities.parquet"),
                                    "--sources", str(rehearsal_dir / "sources.csv"),
                                    "--recorded", SECOND_RECORDED_SCORES, "--recipe", PAIR_RECIPE_PATH,
                                    "--output", "/kaggle/working/second-reproduction.json"])
'''

# The GLM likelihood stage: public binary, scripts and model segments, each pinned.
GLM_SETUP = '''\
import base64
import glob
import io
import shutil
import tarfile
GLM_RECIPE = json.loads(GLM_RECIPE_JSON)
GLM_DEADLINE = NOTEBOOK_STARTED + GLM_DEADLINE_HOURS * 3600

# The public pipeline scripts, exactly the bytes of the public notebook's payload.
raw = base64.b64decode(GLM_PAYLOAD)
assert hashlib.sha256(raw).hexdigest() == GLM_PAYLOAD_SHA256
GLM_SCRIPTS = Path("/kaggle/temp/glm-scripts")
GLM_SCRIPTS.mkdir(parents=True, exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as archive:
    for name in GLM_PAYLOAD_FILES:
        (GLM_SCRIPTS / name).write_bytes(archive.extractfile(name).read())

# The public binary, exactly the pinned build, with the CUDA 13 runtime it ships next to it.
binaries = [path for path in sorted(glob.glob("/kaggle/input/**/ntl-bin/ntl-segrun", recursive=True))
            if file_sha256(path) == GLM_BINARY_SHA256 and (Path(path).parent / "lib" / "libcublasLt.so.13").is_file()]
if not binaries:
    raise RuntimeError("Attach the output of the public notebook that holds the pinned ntl-segrun")
GLM_BIN = Path("/kaggle/temp/glm-bin")
GLM_BIN.mkdir(parents=True, exist_ok=True)
shutil.copy(binaries[0], GLM_BIN / "ntl-segrun")
os.chmod(GLM_BIN / "ntl-segrun", 0o755)
GLM_ENV = dict(RUNTIME_ENV, LD_LIBRARY_PATH=str(Path(binaries[0]).parent / "lib") + ":" + os.environ.get("LD_LIBRARY_PATH", ""))

# One folder of links per model: the same segment may be mounted from more than one place.
GLM_SEGMENT_DIRS, segment_files = {}, {}
for tag, (pattern, count) in GLM_SEGMENTS.items():
    found = {}
    for path in sorted(glob.glob("/kaggle/input/**/" + pattern, recursive=True)):
        found.setdefault(os.path.basename(path), path)
    if len(found) != count:
        raise RuntimeError(f"Expected {count} {tag} segments; found {len(found)}")
    GLM_SEGMENT_DIRS[tag] = Path(f"/kaggle/temp/glm-segments-{tag}")
    GLM_SEGMENT_DIRS[tag].mkdir(parents=True, exist_ok=True)
    for name, path in found.items():
        if not (GLM_SEGMENT_DIRS[tag] / name).exists():
            (GLM_SEGMENT_DIRS[tag] / name).symlink_to(path)
    segment_files[tag] = {name: {"path": path, "bytes": os.path.getsize(path)} for name, path in found.items()}
# Which files were read, and how large: the datasets are too large to hash here.
Path("/kaggle/working/glm-segments.json").write_text(json.dumps(segment_files, indent=2))
GLM_COSTS_PATH = "/kaggle/working/glm-costs.json"
Path(GLM_COSTS_PATH).write_text(json.dumps(GLM_COSTS))
print("GLM stage: weight", GLM_RECIPE["weight"], "on the", GLM_RECIPE["cover"], "share with the most probability of",
      GLM_RECIPE["select"], "| binary", binaries[0])

def glm_stage(test, directory, submission):
    """Score the passages with the most GLM probability under both GLM models and rewrite the
    submission. A rehearsal directory holds sources.csv: there fewer passages are scored and
    the features are checked against the member's recorded probabilities."""
    directory = Path(directory)
    sources = directory / "sources.csv"
    name = "rehearsal" if sources.is_file() else "test"
    shutil.copy(submission, directory / "system_submission.parquet")
    arguments = ["stage", "--test", test, "--incumbent", str(directory / "incumbent_probabilities.parquet"),
                 "--adapters", str(directory / "pool_probabilities.parquet"), "--mix-recipe", MIX_RECIPE_PATH,
                 "--recipe", GLM_RECIPE_PATH, "--pipeline", str(GLM_SCRIPTS / "run_pipeline.py"), "--bin", str(GLM_BIN),
                 "--flash-segments", str(GLM_SEGMENT_DIRS["flash"] / "*.gguf"),
                 "--glm53-segments", str(GLM_SEGMENT_DIRS["glm53"] / "*.gguf"), "--costs", GLM_COSTS_PATH,
                 "--deadline", repr(GLM_DEADLINE), "--work", f"/kaggle/temp/glm-work-{name}",
                 "--output-dir", f"/kaggle/working/glm-stage/{name}", "--submission", submission]
    if sources.is_file():
        arguments += ["--limit", str(GLM_REHEARSAL_PASSAGES), "--sources", str(sources), "--train", TRAIN]
    subprocess.run([RUNTIME_PYTHON, "-m", "ntl.glm_stage", *arguments], check=True, env=GLM_ENV)
'''

# The prompt-mate head (docs/prompt-mates.md). Its scores for a test file are computed before
# the GLM stage, which adds them to the mix. In a rehearsal directory the head's checks run,
# and they stop the notebook.
GLM_RUN = '''\
    subprocess.run([RUNTIME_PYTHON, "-m", "ntl.glm_stage", *arguments], check=True, env=GLM_ENV)
'''
HEAD_FROZEN = '''\
    head_features = ["--train-features", str(Path(FIT_DIR) / "train-features.npz"),
                     "--test-features", str(Path("/kaggle/temp") / (directory.name + "-qwen-features.npz"))]
'''
HEAD_MEMBERS = '''\
    # What each member's classification layer reads at the end of stage 1, for the official
    # passages and then this test file.
    mates = Path(f"/kaggle/temp/mates-{name}")
    mates.mkdir(parents=True, exist_ok=True)
    head_features = ["--member-features"]
    for index, (model, checkpoint, record) in enumerate(((MODEL_DIR, START_DIR, START),
                                                         (SECOND_MODEL_DIR, SECOND_START_DIR, PAIR_RECIPE["start"]))):
        (mates / f"record-{index}.json").write_text(json.dumps(record))
        run_runtime("ntl.mate_features", ["--input", TRAIN, test, "--model-path", model, "--checkpoint", checkpoint,
                                          "--record", str(mates / f"record-{index}.json"),
                                          "--output", str(mates / f"member-{index}.npz"), "--device", "cuda:0"])
        head_features.append(str(mates / f"member-{index}.npz"))
'''
HEAD_CALL = '''\
    head_arguments = ["--train", TRAIN, "--test", test, "--recipe", HEAD_RECIPE_PATH, *head_features,
                      "--output", str(directory / "head.npz"), "--report", f"/kaggle/working/head-{name}.json"]
    if sources.is_file():
        head_arguments += ["--sources", str(sources)]
    run_runtime("ntl.mate_head", head_arguments)
    arguments += ["--head", str(directory / "head.npz")]
'''
# The frozen-feature head reads the test's features, which the incumbent's scoring computes.
INCUMBENT_SCORES = '''\
                                   "--probabilities", str(directory / "incumbent_probabilities.parquet"),
'''
INCUMBENT_FEATURES = '''\
                                   "--qwen-features", str(Path("/kaggle/temp") / (directory.name + "-qwen-features.npz")),
'''

# Where the mix ends in score_and_mix: with a GLM recipe the stage follows it.
MIX_END = '''\
                                    "--recipe", MIX_RECIPE_PATH, "--output", submission])
'''
GLM_CALL = '''\
    glm_stage(test, directory, submission)
'''


FIT_AND_PREDICT = '''\
import time
FIT_DIR = "/kaggle/working/blend-model"
SPECIALIST_DIR = "/kaggle/working/specialist-model"
SCORES_DIR = Path("/kaggle/working/scores")
started = time.perf_counter()

def score_and_mix(test, directory, submission):
    """Both systems' class probabilities for one test file, then their frozen mix."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    # The incumbent: the CPU + frozen-Qwen blend, redistributed by the Claude-GLM specialist.
    run_runtime("ntl.claude_glm", ["predict", "--specialist-dir", SPECIALIST_DIR, "--blend-dir", FIT_DIR,
                                   "--test", test, "--model-path", MODEL_DIR,
                                   "--styledistance-path", STYLEDISTANCE_DIR,
                                   "--output", str(directory / "incumbent.parquet"),
                                   "--probabilities", str(directory / "incumbent_probabilities.parquet"),
                                   "--device", "cuda:0"])
    # The pool-pretrained adapters and head, exactly as their own run scored the official passages.
    run_runtime("ntl.pool_submit", ["score", "--test", test, "--model-path", MODEL_DIR,
                                    "--checkpoint", CHECKPOINT_DIR, "--recipe", MIX_RECIPE_PATH,
                                    "--output", str(directory / "pool_probabilities.parquet"),
                                    "--device", "cuda:0"])
    run_runtime("ntl.pool_submit", ["mix", "--test", test,
                                    "--incumbent", str(directory / "incumbent_probabilities.parquet"),
                                    "--pool", str(directory / "pool_probabilities.parquet"),
                                    "--recipe", MIX_RECIPE_PATH, "--output", submission])

# The incumbent is refit on every official row; the adapters are fixed.
run_runtime("ntl.ensemble", ["fit", "--train", TRAIN, "--model-path", MODEL_DIR,
                             "--recipe", RECIPE_PATH, "--output-dir", FIT_DIR, "--device", "cuda:0"])
print(f"Current system fit after {time.perf_counter() - started:.0f} s")
run_runtime("ntl.claude_glm", ["fit", "--train", TRAIN, "--blend-dir", FIT_DIR,
                               "--styledistance-path", STYLEDISTANCE_DIR, "--recipe", SPECIALIST_RECIPE_PATH,
                               "--output-dir", SPECIALIST_DIR, "--device", "cuda:0"])
print(f"Specialist fit after {time.perf_counter() - started:.0f} s")
score_and_mix(TEST, SCORES_DIR, SUBMISSION)
print(f"Current test scored after {time.perf_counter() - started:.0f} s")
print(Path("/kaggle/working/submission_profile.json").read_text())
'''


REHEARSAL = f'''\
# The visible test has a few example rows; the hidden rerun has about 4,000.
# Only for the small visible file, run the identical scoring path on a {REHEARSAL_ROWS:,}-row
# workload of official training passages. It times the path, and it checks that the pinned
# adapters are the validated ones. The scored rerun skips this.
import random
import shutil
REHEARSAL = {{"ran": False, "current_test_rows": len(test_rows)}}
if len(test_rows) < {REHEARSAL_BELOW_ROWS}:
    sampler = random.Random(2026)
    rehearsal_dir = Path("/tmp/rehearsal")
    rehearsal_dir.mkdir(parents=True, exist_ok=True)
    rehearsal_path = rehearsal_dir / "test.csv"
    sampled = [sampler.choice(train_rows) for _ in range({REHEARSAL_ROWS})]
    # Each rehearsal row is a copy of one official passage; sources.csv records which.
    for name, column, key in (("test.csv", "text", "text"), ("sources.csv", "source_id", "id")):
        with (rehearsal_dir / name).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["id", column])
            writer.writeheader()
            for index, row in enumerate(sampled):
                writer.writerow({{"id": f"rehearsal-{{index:05d}}", column: row[key]}})
    rehearsal_started = time.perf_counter()
    score_and_mix(str(rehearsal_path), rehearsal_dir, str(rehearsal_dir / "submission.parquet"))
    REHEARSAL.update(ran=True, rows={REHEARSAL_ROWS},
                     predict_seconds=time.perf_counter() - rehearsal_started,
                     run_seconds_including_fit=time.perf_counter() - started)
    subprocess.run([RUNTIME_PYTHON, "-c", validation_code, str(rehearsal_dir / "submission.parquet"),
                    str(rehearsal_path), json.dumps(sorted(VALID_LABELS))], check=True, env=RUNTIME_ENV)
    kept = Path("/kaggle/working/rehearsal")
    kept.mkdir(parents=True, exist_ok=True)
    for name in ("incumbent_profile.json", "pool_probabilities_profile.json", "submission_profile.json"):
        shutil.copy(rehearsal_dir / name, kept / name)
    Path("/kaggle/working/rehearsal.json").write_text(json.dumps(REHEARSAL, indent=2) + chr(10))
'''

# Stage 1: the pinned checkpoint must give official passages the scores its own run recorded.
REPRODUCTION = '''\
    # Stops the notebook, so nothing can be submitted, if the scoring path is not the validated one.
    run_runtime("ntl.pool_submit", ["reproduce", "--scores", str(rehearsal_dir / "pool_probabilities.parquet"),
                                    "--sources", str(rehearsal_dir / "sources.csv"),
                                    "--recorded", RECORDED_SCORES, "--recipe", MIX_RECIPE_PATH,
                                    "--output", "/kaggle/working/reproduction.json"])
'''

# Stage 2: the fit on every official passage recorded no scores. It must know the passages it
# was fitted on, and the same scoring path must reproduce the stage-1 checkpoint's recorded scores.
ADAPTED_CHECKS = '''\
    # Either check stops the notebook, so nothing can be submitted.
    # 1. The pinned fit knows the official passages far better than held-out ones.
    run_runtime("ntl.pool_submit", ["fitted", "--scores", str(rehearsal_dir / "pool_probabilities.parquet"),
                                    "--sources", str(rehearsal_dir / "sources.csv"), "--train", TRAIN,
                                    "--recipe", MIX_RECIPE_PATH, "--output", "/kaggle/working/fitted.json"])
    # 2. This scoring path gives the stage-1 checkpoint the scores its own run recorded.
    run_runtime("ntl.pool_submit", ["score", "--test", str(rehearsal_path), "--model-path", MODEL_DIR,
                                    "--checkpoint", START_DIR, "--recipe", START_RECIPE_PATH,
                                    "--output", str(rehearsal_dir / "start_probabilities.parquet"),
                                    "--device", "cuda:0"])
    shutil.copy(rehearsal_dir / "start_probabilities_profile.json", kept / "start_probabilities_profile.json")
    run_runtime("ntl.pool_submit", ["reproduce", "--scores", str(rehearsal_dir / "start_probabilities.parquet"),
                                    "--sources", str(rehearsal_dir / "sources.csv"),
                                    "--recorded", RECORDED_SCORES, "--recipe", START_RECIPE_PATH,
                                    "--output", "/kaggle/working/reproduction.json"])
'''

REHEARSAL_END = '''\
Path("/kaggle/working/rehearsal.json").write_text(json.dumps(REHEARSAL, indent=2) + chr(10))
print(json.dumps(REHEARSAL, indent=2))
'''


def _packed_bootstrap(exporter: dict, sources: dict[str, str]) -> str:
    """The shared bootstrap cell with the embedded source compressed. With the prompt-mate
    head's modules the plain cell takes the notebook past the largest size Kaggle is known to
    have accepted. The cell still checks the hash of the source it unpacks."""
    payload = json.dumps(sources, ensure_ascii=True, sort_keys=True)
    plain, line = exporter["bootstrap"](sources), f"SOURCE_JSON = {payload!r}\n"
    if plain.count(line) != 1:
        raise ValueError("Shared bootstrap cell changed; review how the source is embedded")
    packed = base64.b64encode(zlib.compress(payload.encode(), 9)).decode()
    return plain.replace(line, "import base64\nimport zlib\n"
                         f"SOURCE_JSON = zlib.decompress(base64.b64decode({packed!r})).decode()\n")


def _embedded(name: str, text: str) -> str:
    """Cell source that writes one frozen recipe to disk after checking its hash."""
    lower = name.lower()
    return (f"{name}_JSON = {text!r}\n"
            f"assert hashlib.sha256({name}_JSON.encode()).hexdigest() == "
            f"{hashlib.sha256(text.encode()).hexdigest()!r}\n"
            f"{name}_PATH = '/kaggle/working/{lower.replace('_', '-')}.json'\n"
            f"Path({name}_PATH).write_text({name}_JSON, encoding='utf-8')\n")


def build(username: str, output_dir: str | Path, current_recipe: str | Path, specialist_recipe: str | Path,
          mix_recipe: str | Path, *, styledistance_kernel: str = STYLEDISTANCE_KERNEL,
          slug: str = SUBMISSION_SLUG, title: str = "Name That LLM pool mix submission",
          start_recipe: str | Path | None = None, glm_recipe: str | Path | None = None,
          glm_payload: str | Path | None = None, glm_costs: str | Path | None = None,
          pair_recipe: str | Path | None = None, head_recipe: str | Path | None = None) -> dict:
    """GPU notebook with Internet off: refit the incumbent, score with the pinned adapters, mix.

    A mix recipe for a stage-2 fit also needs the frozen stage-1 recipe of the checkpoint that
    fit started from: its recorded scores check the scoring path. A GLM likelihood recipe adds
    that stage after the mix; it needs the public payload and the measured costs of the two
    models (fixed seconds and seconds per passage). A pair recipe (ntl.pair_submit) splits the
    adapters' share with a second member on another backbone; it is frozen for one stage-2
    mix recipe and one GLM likelihood recipe, and both must be given. A head recipe
    (ntl.prompt_mates freeze-head) adds the head on pairs of test passages of one prompt before
    the GLM stage; it is frozen for one pair recipe.
    """
    exporter = runpy.run_path(str(ROOT / "scripts" / "build_kaggle_notebooks.py"))
    helper = runpy.run_path(str(ROOT / "scripts" / "prepare_blend_submission.py"))
    specialist_helper = runpy.run_path(str(ROOT / "scripts" / "prepare_specialist_submission.py"))
    pool_helper = runpy.run_path(str(ROOT / "scripts" / "prepare_pool_pretrain.py"))
    helper["_pinned"](styledistance_kernel, "StyleDistance kernel")
    texts = {name: Path(path).read_text(encoding="utf-8") for name, path in (
        ("current", current_recipe), ("specialist", specialist_recipe), ("mix", mix_recipe))}
    current, specialist, mix = (json.loads(texts[name]) for name in ("current", "specialist", "mix"))
    if current.get("kind") != "cpu-qwen-blend-recipe" or current.get("weight") != 0.25:
        raise ValueError("Expected the validated current recipe (weight 0.25)")
    if specialist.get("kind") != "claude-glm-specialist-recipe":
        raise ValueError("Expected a frozen Claude-GLM specialist recipe")

    def identity(recipe: dict) -> str:
        return hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()

    if specialist.get("current_recipe_sha256") != identity(current):
        raise ValueError("The specialist recipe was frozen for a different current system")
    if mix.get("kind") != "pool-mix-recipe" or not 0 < mix.get("weight", 0) <= 1:
        raise ValueError("Expected a frozen pool mix recipe that gives the adapters some weight")
    if (mix["incumbent"]["current_recipe_sha256"] != identity(current)
            or mix["incumbent"]["specialist_recipe_sha256"] != identity(specialist)):
        raise ValueError("The mix recipe was frozen for a different incumbent")
    checkpoint = mix["checkpoint"]
    adapted = checkpoint.get("stage") == 2
    pool_kernels = [helper["_pinned"](checkpoint["kernel"], "Adapter kernel")]
    if adapted:
        if start_recipe is None:
            raise ValueError("A stage-2 mix recipe needs the stage-1 recipe it started from")
        texts["start"] = Path(start_recipe).read_text(encoding="utf-8")
        start = json.loads(texts["start"])
        if (start.get("kind") != "pool-mix-recipe" or mix.get("start_recipe_sha256") != identity(start)
                or start["checkpoint"]["model_sha256"] != checkpoint["start"]["model_sha256"]):
            raise ValueError("The stage-1 recipe is not the one the stage-2 recipe was frozen with")
        if (mix.get("check") or {}).get("kind") != "fitted-passages":
            raise ValueError("A stage-2 mix recipe must set the fitted-passages check")
        pool_kernels.append(helper["_pinned"](start["checkpoint"]["kernel"], "Pretraining kernel"))
    elif start_recipe is not None:
        raise ValueError("Only a stage-2 mix recipe takes a stage-1 recipe")
    glm = None
    if glm_recipe is not None:
        texts["glm"] = Path(glm_recipe).read_text(encoding="utf-8")
        glm = json.loads(texts["glm"])
        if glm.get("kind") != "glm-likelihood-recipe" or not glm.get("weight", 0) > 0:
            raise ValueError("Expected a frozen GLM likelihood recipe that gives the member some weight")
        if glm["validation"]["mix_recipe_sha256"] != hashlib.sha256(texts["mix"].encode()).hexdigest():
            raise ValueError("The GLM likelihood recipe was frozen for a different system")
        if glm_payload is None or glm_costs is None:
            raise ValueError("The GLM likelihood stage needs the public payload and the measured costs")
        payload = Path(glm_payload).read_bytes()
        if hashlib.sha256(payload).hexdigest() != GLM_PINS["PAYLOAD_SHA256"]:
            raise ValueError("The payload is not the pinned one of the public notebook")
        costs = json.loads(Path(glm_costs).read_text(encoding="utf-8"))
        if set(costs) != {"flash", "glm53"} or any(
                set(cost) != {"fixed", "per_passage"} or min(cost.values()) < 0 or cost["per_passage"] <= 0
                for cost in costs.values()):
            raise ValueError("The costs must give fixed and per_passage seconds for flash and glm53")
        settings = GLM_PINS["SETTINGS"]
        if any(glm["settings"][key.lower()] != settings[key] for key in (
                "PREFIX", "USER_TEMPLATE", "MAX_TEXT_TOKENS", "SEQ_BATCH")):
            raise ValueError("The GLM likelihood recipe was frozen with other pipeline settings")
        glm_settings = {"GLM_PAYLOAD_SHA256": GLM_PINS["PAYLOAD_SHA256"],
                        "GLM_PAYLOAD_FILES": list(GLM_PINS["PAYLOAD_FILES"]),
                        "GLM_BINARY_SHA256": GLM_PINS["BINARY_SHA256"], "GLM_SEGMENTS": settings["SEGMENTS"],
                        "GLM_COSTS": costs, "GLM_REHEARSAL_PASSAGES": GLM_REHEARSAL_PASSAGES,
                        "GLM_DEADLINE_HOURS": GLM_DEADLINE_HOURS, "GLM_PAYLOAD": base64.b64encode(payload).decode()}
    elif glm_payload is not None or glm_costs is not None:
        raise ValueError("Only a GLM likelihood recipe takes a payload and costs")
    pair = None
    if pair_recipe is not None:
        if not adapted or glm is None:
            raise ValueError("A pair recipe is frozen for a stage-2 mix recipe and a GLM likelihood recipe")
        texts["pair"] = Path(pair_recipe).read_text(encoding="utf-8")
        pair = json.loads(texts["pair"])
        if pair.get("kind") != "pool-pair-recipe" or not 0 < pair.get("u", 0) <= 1:
            raise ValueError("Expected a frozen pool pair recipe that gives the second member a share")
        if (pair["mix_recipe_sha256"] != hashlib.sha256(texts["mix"].encode()).hexdigest()
                or pair["glm_recipe_sha256"] != hashlib.sha256(texts["glm"].encode()).hexdigest()):
            raise ValueError("The pair recipe was frozen for another mix recipe or GLM likelihood recipe")
        member, member_start = pair["checkpoint"], pair["start"]
        if (member.get("stage") != 2 or (pair.get("check") or {}).get("kind") != "fitted-passages"
                or member_start["model_sha256"] != member["start"]["model_sha256"]):
            raise ValueError("A pair recipe pins a stage-2 fit, its stage-1 start and the fitted-passages check")
        backbones = [name for name in pool_helper["BACKBONES"]
                     if pool_helper["_backbone"](name)["revision"] == member["model_revision"]]
        if len(backbones) != 1 or backbones[0] == pool_helper["DEFAULT_BACKBONE"]:
            raise ValueError("The second member must be on a pinned backbone other than the first member's")
        member_spec = pool_helper["_backbone"](backbones[0])
        member_discovery = re.sub(r"\bMODEL_DIR\b", "SECOND_MODEL_DIR",
                                  pool_helper["model_discovery"](exporter, backbones[0]))
        pair_kernels = [helper["_pinned"](member_spec["kernel"], "Second backbone kernel"),
                        helper["_pinned"](member["kernel"], "Second adapter kernel"),
                        helper["_pinned"](member_start["kernel"], "Second pretraining kernel")]
    head = None
    if head_recipe is not None:
        if pair is None:
            raise ValueError("A head recipe is frozen for a pair recipe, which must be given")
        texts["head"] = Path(head_recipe).read_text(encoding="utf-8")
        head = json.loads(texts["head"])
        if (head.get("kind") != "prompt-mate-head-recipe" or head.get("source") not in ("frozen", "members")
                or not head.get("weight", 0) > 0 or (head.get("check") or {}).get("kind") != "fitted-pairs"):
            raise ValueError("Expected a frozen prompt-mate head recipe with its fitted-pairs check")
        if any(head[f"{name}_recipe_sha256"] != hashlib.sha256(texts[name].encode()).hexdigest()
               for name in ("pair", "mix", "glm")):
            raise ValueError("The head recipe was frozen for another system")
        if head["source"] == "members" and [entry["checkpoint"]["model_sha256"] for entry in head["validation"][
                "members_reproduce"]] != [start["checkpoint"]["model_sha256"], member_start["model_sha256"]]:
            raise ValueError("The head reads other checkpoints than the two members' stage-1 ones")
    sources = exporter["package_sources"]()
    if "ntl/pool_submit.py" not in sources:
        raise ValueError("The pool submission module must exist before export")
    # Kaggle rejects a notebook that embeds the whole package: keep what these commands import.
    needed = {}
    for module in ("ensemble", "claude_glm", "pool_submit") + (("glm_stage",) if glm else ()) + (
            ("pair_submit",) if pair else ()) + (("mate_head",) if head else ()) + (
            ("mate_features",) if head and head["source"] == "members" else ()):
        needed.update(pool_helper["needed_sources"](sources, module))
    dependencies = exporter["dependency_cell"](neural=True)
    original = 'RUNTIME_DIR = Path("/kaggle/working/ntl_env")'
    if original not in dependencies:
        raise ValueError("Shared dependency cell changed; review the runtime location")
    # Keep the multi-GB environment out of the saved notebook output.
    dependencies = dependencies.replace(original, 'RUNTIME_DIR = Path("/tmp/ntl_env")')
    if adapted:
        second = f'''\
        is fixed: rank-16 adapters and a head on the same NF4 backbone, pretrained on the
        public Open Pool (CC BY-SA 4.0) and then adapted for {checkpoint["epochs"]} epochs to the
        {checkpoint["training_rows"]:,} official passages; it is the `{checkpoint["name"]}` fit of
        `{pool_kernels[0]}`, pinned by hash. The'''
        closing = '''\
        `fitted.json` records that the pinned fit knows the official passages, and
        `reproduction.json` that this scoring path reproduces the stage-1 checkpoint's
        recorded official scores.'''
    else:
        second = f'''\
        is fixed: rank-16 adapters and a head on the same NF4 backbone, pretrained on the
        public Open Pool (CC BY-SA 4.0) for {checkpoint["rows_seen"]:,} passages and never on
        an official one; it is `{checkpoint["name"]}` of that run, pinned by hash. The'''
        closing = '''\
        `rehearsal.json` records the 4,000-row
        scoring time, and `reproduction.json` the check against the recorded official scores.'''
    fit_and_predict = FIT_AND_PREDICT
    if glm:
        if fit_and_predict.count(MIX_END) != 1:
            raise ValueError("The scoring cell changed; review where the GLM stage follows the mix")
        fit_and_predict = fit_and_predict.replace(MIX_END, MIX_END + GLM_CALL)
        closing += f'''
        The GLM likelihood stage then scores the {glm["cover"]:.0%} of the test with the most
        probability of GLM 5.3 or GLM 5.3 Flash under the two open-weight GLM models, with
        other participants' public binary, scripts and model segments, and adds a frozen
        logistic regression on those likelihoods at weight {glm["weight"]}. `glm-stage/` holds
        its report, feature tables and logs.'''
    rehearsal = REHEARSAL + (ADAPTED_CHECKS if adapted else REPRODUCTION)
    if pair:
        for old, new, where in ((ONE_MEMBER, TWO_MEMBERS, "scoring"), (ONE_MEMBER_PROFILES, TWO_MEMBER_PROFILES, "rehearsal"),
                                (ONE_MEMBER_FITTED, TWO_MEMBER_FITTED, "rehearsal")):
            text = fit_and_predict if where == "scoring" else rehearsal
            if text.count(old) != 1:
                raise ValueError("The scoring or rehearsal cell changed; review where the second member enters")
            if where == "scoring":
                fit_and_predict = text.replace(old, new)
            else:
                rehearsal = text.replace(old, new)
        rehearsal += PAIR_CHECKS
        closing += f'''
        The adapters' share is split with a second member: the same adapters and head on
        {member_spec["name"]}, pretrained and adapted the same way (`{member["name"]}` of
        `{pair_kernels[1]}`, pinned by hash). The adapters' probabilities are
        `(1 - u) * first + u * second` with `u = {pair["u"]}` frozen beforehand.
        `second-fitted.json` and `second-reproduction.json` record its two checks.'''
    glm_setup = GLM_SETUP
    if head:
        if glm_setup.count(GLM_RUN) != 1 or fit_and_predict.count(INCUMBENT_SCORES) != 1:
            raise ValueError("The scoring or GLM cell changed; review where the prompt-mate head enters")
        members = head["source"] == "members"
        glm_setup = glm_setup.replace(GLM_RUN, (HEAD_MEMBERS if members else HEAD_FROZEN) + HEAD_CALL + GLM_RUN)
        if not members:
            fit_and_predict = fit_and_predict.replace(INCUMBENT_SCORES, INCUMBENT_SCORES + INCUMBENT_FEATURES)
        reads = ("what each member's classification layer reads at the end of its stage 1" if members
                 else "the frozen Qwen3-8B-Base features")
        closing += f'''
        Before the GLM stage, a head reads a test passage against another test passage of
        the same prompt: its nearest text, when each is the other's nearest and it is nearer
        than the second by {head["margin"]}. The head is a logistic regression on the difference
        of {reads}, fit here on every official passage, added at weight {head["weight"]}. A
        passage without such a mate is left as it is. `head-test.json` records how many
        passages had one, and `head-rehearsal.json` the head's two checks.'''
    cell = exporter["cell"]
    cells = [
        cell("markdown", f'''\
        # Name That LLM: incumbent mixed with pool-pretrained adapters

        Offline submission notebook. Attach the official competition data and the pinned
        input notebooks (Qwen snapshot, StyleDistance snapshot, neural wheels, and
        {" and ".join(f"`{kernel}`" for kernel in pool_kernels + (pair_kernels if pair else []))}).
        Select **GPU T4 x2** and
        **Internet off**.

        Two systems score the current `test.csv`. The incumbent (CPU + frozen Qwen3-8B-Base
        blend with the Claude-GLM specialist) is refit here on every official row. The second
''' + second + f'''
        submission is `(1 - v) * incumbent + v * adapters` on class probabilities, with
        `v = {mix["weight"]}` frozen beforehand on every official passage.
        '''),
        cell("code", ("import time\nNOTEBOOK_STARTED = time.time()\n" if glm else "")
             + (_packed_bootstrap(exporter, dict(sorted(needed.items()))) if head
                else exporter["bootstrap"](dict(sorted(needed.items()))))),
        cell("code", dependencies),
        cell("code", exporter["DATA_DISCOVERY"]),
        cell("code", exporter["MODEL_DISCOVERY"]),
        *([cell("code", member_discovery)] if pair else []),
        cell("code", specialist_helper["STYLEDISTANCE_DISCOVERY"]),
        cell("code", _embedded("RECIPE", texts["current"]) + _embedded("SPECIALIST_RECIPE", texts["specialist"])
             + _embedded("MIX_RECIPE", texts["mix"])
             + (_embedded("START_RECIPE", texts["start"]) if adapted else "")
             + (_embedded("GLM_RECIPE", texts["glm"]) if glm else "")
             + (_embedded("PAIR_RECIPE", texts["pair"]) if pair else "")
             + (_embedded("HEAD_RECIPE", texts["head"]) if head else "")
             + "print('Blend weight:', json.loads(RECIPE_JSON)['weight'],\n"
               "      '| specialist weight:', json.loads(SPECIALIST_RECIPE_JSON)['weight'],\n"
               "      '| mix weight:', json.loads(MIX_RECIPE_JSON)['weight'])\n"),
        cell("code", ADAPTED_DISCOVERY if adapted else CHECKPOINT_DISCOVERY),
        *([cell("code", PAIR_DISCOVERY)] if pair else []),
        *([cell("code", "".join(f"{name} = {value!r}\n" for name, value in glm_settings.items()) + glm_setup)]
          if glm else []),
        cell("code", helper["GPU_PROBE"]),
        cell("code", fit_and_predict),
        cell("code", exporter["SUBMISSION_CHECK"]),
        cell("code", rehearsal + REHEARSAL_END),
        cell("markdown", '''\
        Submit this saved version's `submission.parquet`. `submission_profile.json` records how
        many rows the mix changed from either system; `scores/` holds both systems' profiles,
        including what the hidden-state guards bounded.
''' + closing + "\n"),
    ]
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", slug):
        raise ValueError("Notebook slug must use lowercase letters, digits, and hyphens")
    kernel_sources = [specialist_helper["MODEL_KERNEL"], specialist_helper["DEPENDENCY_KERNEL"],
                      styledistance_kernel, *pool_kernels]
    if glm:
        kernel_sources.append(GLM_PINS["BINARY_KERNEL"])
    if pair:
        kernel_sources += pair_kernels
    metadata = helper["_metadata"](username, slug, title, gpu=True, internet=False, kernel_sources=kernel_sources)
    if glm:
        metadata["dataset_sources"] = list(GLM_PINS["SEGMENT_DATASETS"])
        extra_glm = {"glm_recipe_sha256": hashlib.sha256(texts["glm"].encode()).hexdigest(),
                     "glm": {"weight": glm["weight"], "cover": glm["cover"], "select": glm["select"],
                             "binary_sha256": GLM_PINS["BINARY_SHA256"],
                             "payload_sha256": GLM_PINS["PAYLOAD_SHA256"], "costs": costs,
                             "rehearsal_passages": GLM_REHEARSAL_PASSAGES, "deadline_hours": GLM_DEADLINE_HOURS},
                     "dataset_sources": list(GLM_PINS["SEGMENT_DATASETS"])}
    else:
        extra_glm = {}
    pinned = ("kernel", "name", "stage", "model_sha256") if adapted else (
        "kernel", "name", "step", "total_steps", "model_sha256")
    extra = {"start_recipe_sha256": hashlib.sha256(texts["start"].encode()).hexdigest(),
             "check": mix["check"]} if adapted else {}
    if pair:
        extra["pair_recipe_sha256"] = hashlib.sha256(texts["pair"].encode()).hexdigest()
        extra["second_member"] = {
            "u": pair["u"], "backbone": member_spec["repo_id"], "check": pair["check"],
            "checkpoint": {key: member[key] for key in ("kernel", "name", "stage", "model_sha256")},
            "start": {key: member_start[key] for key in ("kernel", "name", "step", "total_steps", "model_sha256")}}
    if head:
        extra["head_recipe_sha256"] = hashlib.sha256(texts["head"].encode()).hexdigest()
        extra["head"] = {key: head[key] for key in ("source", "weight", "c", "components", "margin", "check")}
    return helper["_write"](Path(output_dir).expanduser().absolute(), cells, metadata, exporter, {
        "current_recipe_sha256": hashlib.sha256(texts["current"].encode()).hexdigest(),
        "specialist_recipe_sha256": hashlib.sha256(texts["specialist"].encode()).hexdigest(),
        "mix_recipe_sha256": hashlib.sha256(texts["mix"].encode()).hexdigest(),
        "mix_weight": mix["weight"], "checkpoint": {key: checkpoint[key] for key in pinned}, **extra, **extra_glm,
        "kernel_sources": kernel_sources, "embedded_modules": sorted(needed),
        "rehearsal_rows": REHEARSAL_ROWS, "rehearsal_below_rows": REHEARSAL_BELOW_ROWS})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--username", required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts" / "pool_mix_submission")
    parser.add_argument("--current-recipe", type=Path, default=ROOT / "artifacts" / "qwen-blend" / "recipe.json")
    parser.add_argument("--specialist-recipe", type=Path, default=ROOT / "artifacts" / "claude-glm" / "recipe.json")
    parser.add_argument("--mix-recipe", type=Path, default=ROOT / "artifacts" / "pool-pretrain" / "mix-recipe.json")
    parser.add_argument("--styledistance-kernel", default=STYLEDISTANCE_KERNEL, help="owner/slug/version")
    parser.add_argument("--start-recipe", type=Path, help="stage 2: the frozen stage-1 mix recipe")
    parser.add_argument("--glm-recipe", type=Path, help="add the GLM likelihood stage frozen in this recipe")
    parser.add_argument("--glm-payload", type=Path, help="with --glm-recipe: the public pipeline payload")
    parser.add_argument("--glm-costs", type=Path,
                        help="with --glm-recipe: JSON of fixed and per_passage seconds for flash and glm53")
    parser.add_argument("--pair-recipe", type=Path,
                        help="with --start-recipe and --glm-recipe: split the adapters' share with a second member")
    parser.add_argument("--head-recipe", type=Path,
                        help="with --pair-recipe: add the head on pairs of test passages of one prompt")
    parser.add_argument("--slug", default=SUBMISSION_SLUG)
    parser.add_argument("--title", default="Name That LLM pool mix submission")
    args = parser.parse_args(argv)
    try:
        result = build(args.username, args.output_dir, args.current_recipe, args.specialist_recipe,
                       args.mix_recipe, styledistance_kernel=args.styledistance_kernel, slug=args.slug,
                       title=args.title, start_recipe=args.start_recipe, glm_recipe=args.glm_recipe,
                       glm_payload=args.glm_payload, glm_costs=args.glm_costs, pair_recipe=args.pair_recipe,
                       head_recipe=args.head_recipe)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
