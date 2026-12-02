"""Pool mix submission notebook: private and offline, tied to three frozen recipes and one
pinned checkpoint, and stopped before anything can be submitted if that checkpoint does not
reproduce its recorded scores."""

import ast
import hashlib
import importlib.util
import json
from pathlib import Path

import nbformat
import pytest

SPEC = importlib.util.spec_from_file_location(
    "ntl_prepare_pool_submission", Path(__file__).resolve().parents[1] / "scripts" / "prepare_pool_submission.py")
helper = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(helper)

POOL_KERNEL = "example_user/name-that-llm-pool-pretrain-b/1"
STYLE_KERNEL = "example_user/name-that-llm-styledistance-model-input/1"


def identity(recipe: dict) -> str:
    return hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()


def recipes(directory: Path, *, weight=0.5, kernel=POOL_KERNEL, current_weight=0.25) -> tuple[Path, Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    current = {"kind": "cpu-qwen-blend-recipe", "weight": current_weight}
    specialist = {"kind": "claude-glm-specialist-recipe", "weight": 0.25, "current_recipe_sha256": identity(current)}
    mix = {"kind": "pool-mix-recipe", "weight": weight, "official_scores_sha256": "c" * 64,
           "incumbent": {"reference_sha256": "d" * 64, "current_recipe_sha256": identity(current),
                         "specialist_recipe_sha256": identity(specialist)},
           "checkpoint": {"kernel": kernel, "name": "checkpoint-000042", "step": 42, "total_steps": 50,
                          "rows_seen": 1344, "model_sha256": "e" * 64}}
    paths = []
    for name, value in (("current", current), ("specialist", specialist), ("mix", mix)):
        paths.append(directory / f"{name}.json")
        paths[-1].write_text(json.dumps(value))
    return tuple(paths)


def code(bundle: Path) -> list[str]:
    notebook = nbformat.read(bundle / "main.ipynb", as_version=4)
    cells = [cell.source for cell in notebook.cells if cell.cell_type == "code"]
    for index, source in enumerate(cells):
        ast.parse(source, filename=f"cell{index}")
    return cells


def test_notebook_is_private_offline_and_pins_recipes_checkpoint_and_inputs(tmp_path):
    current, specialist, mix = recipes(tmp_path / "recipes")
    result = helper.build("example_user", tmp_path / "bundle", current, specialist, mix,
                          styledistance_kernel=STYLE_KERNEL)
    assert result["kernel_id"] == f"example_user/{helper.SUBMISSION_SLUG}"
    metadata = json.loads((tmp_path / "bundle" / "kernel-metadata.json").read_text())
    assert metadata["is_private"] and metadata["enable_gpu"] and metadata["enable_internet"] is False
    assert metadata["competition_sources"] == ["name-that-llm"] and metadata["dataset_sources"] == []
    assert metadata["kernel_sources"][-2:] == [STYLE_KERNEL, POOL_KERNEL] and len(metadata["kernel_sources"]) == 4
    manifest = json.loads((tmp_path / "bundle" / "bundle-manifest.json").read_text())
    assert manifest["submitted"] is False and manifest["mix_weight"] == 0.5
    assert manifest["mix_recipe_sha256"] == hashlib.sha256(mix.read_bytes()).hexdigest()
    assert manifest["checkpoint"] == {"kernel": POOL_KERNEL, "name": "checkpoint-000042", "step": 42,
                                      "total_steps": 50, "model_sha256": "e" * 64}
    cells = code(tmp_path / "bundle")
    source = "\n".join(cells)
    # Only what the five commands import is embedded; the whole package is too large for Kaggle.
    embedded = json.loads(ast.literal_eval(cells[0].split("SOURCE_JSON = ", 1)[1].split("\n", 1)[0]))
    assert {"ntl/pool_submit.py", "ntl/pool_pretrain.py", "ntl/claude_glm.py", "ntl/ensemble.py"} <= set(embedded)
    assert set(embedded) == set(manifest["embedded_modules"]) and "ntl/style_adapt.py" not in embedded
    assert (tmp_path / "bundle" / "main.ipynb").stat().st_size < 600_000
    for path in (current, specialist, mix):
        assert hashlib.sha256(path.read_bytes()).hexdigest() in source
    assert "MIX_RECIPE_PATH = '/kaggle/working/mix-recipe.json'" in source
    assert 'RUNTIME_DIR = Path("/tmp/ntl_env")' in source
    # The checkpoint and its recorded scores are checked by hash before anything is fit.
    assert 'PINNED["model_sha256"]' in source and 'MIX_RECIPE["official_scores_sha256"]' in source
    order = [source.index(marker) for marker in (
        'rglob(PINNED["name"] + "/model.pt")', '"ntl.ensemble", ["fit"', '"ntl.claude_glm", ["fit"',
        "score_and_mix(TEST, SCORES_DIR, SUBMISSION)", "validation_code =", '"ntl.pool_submit", ["reproduce"')]
    assert order == sorted(order)
    scoring = source[source.index("def score_and_mix"):source.index('run_runtime("ntl.ensemble"')]
    steps = [scoring.index(marker) for marker in ('"ntl.claude_glm", ["predict"', '"--probabilities"',
                                                  '"ntl.pool_submit", ["score"', '"ntl.pool_submit", ["mix"')]
    assert steps == sorted(steps) and '"--checkpoint", CHECKPOINT_DIR' in scoring
    # The rehearsal and its reproduction check run only on the small visible test.
    rehearsal = cells[-1]
    guarded = rehearsal[rehearsal.index(f"if len(test_rows) < {helper.REHEARSAL_BELOW_ROWS}:"):]
    assert '["reproduce"' in guarded and '"--recorded", RECORDED_SCORES' in guarded
    assert "score_and_mix(str(rehearsal_path), rehearsal_dir" in guarded and '"source_id"' in guarded


def test_unpinned_inputs_and_recipes_of_another_system_are_refused(tmp_path):
    current, specialist, mix = recipes(tmp_path / "ok")

    def build(name, *paths, **options):
        return helper.build("example_user", tmp_path / name, *paths, **{"styledistance_kernel": STYLE_KERNEL,
                                                                        **options})

    with pytest.raises(ValueError, match="owner/slug/version"):
        build("a", current, specialist, mix, styledistance_kernel="example_user/styledistance")
    _, _, unpinned = recipes(tmp_path / "unpinned", kernel="example_user/name-that-llm-pool-pretrain-b")
    with pytest.raises(ValueError, match="owner/slug/version"):
        build("b", current, specialist, unpinned)
    # Adapters that earned no weight are not submitted through this notebook.
    _, _, unused = recipes(tmp_path / "unused", weight=0.0)
    with pytest.raises(ValueError, match="some weight"):
        build("c", current, specialist, unused)
    other_current, other_specialist, other_mix = recipes(tmp_path / "other", current_weight=0.5)
    with pytest.raises(ValueError, match="weight 0.25"):
        build("d", other_current, other_specialist, other_mix)
    with pytest.raises(ValueError, match="different current system"):
        build("e", current, other_specialist, mix)
    changed = json.loads(specialist.read_text())
    (tmp_path / "ok" / "changed.json").write_text(json.dumps(dict(changed, weight=0.5)))
    with pytest.raises(ValueError, match="different incumbent"):
        build("f", current, tmp_path / "ok" / "changed.json", mix)
    assert not any((tmp_path / name).exists() for name in "abcdef")


ADAPT_KERNEL = "example_user/name-that-llm-pool-adapt/1"


def adapted_recipes(directory: Path, **changes) -> tuple[Path, Path, Path, Path]:
    """The three recipes plus a stage-2 mix recipe frozen with the stage-1 one."""
    current, specialist, start = recipes(directory)
    stage_one = json.loads(start.read_text())
    mix = {**stage_one, "weight": 0.75, "start_recipe_sha256": identity(stage_one),
           "check": {"kind": "fitted-passages", "heldout_balanced_accuracy": 0.63, "margin": 0.1,
                     "min_balanced_accuracy": 0.73},
           "checkpoint": {"kernel": ADAPT_KERNEL, "name": "all", "stage": 2, "model_sha256": "f" * 64, "epochs": 2,
                          "training_rows": 2699, "start": {"name": "checkpoint-000042", "model_sha256": "e" * 64}},
           **changes}
    (directory / "adapted.json").write_text(json.dumps(mix))
    return current, specialist, directory / "adapted.json", start


def test_stage_two_notebook_pins_both_checkpoints_and_runs_both_checks(tmp_path):
    current, specialist, mix, start = adapted_recipes(tmp_path / "recipes")
    helper.build("example_user", tmp_path / "bundle", current, specialist, mix, styledistance_kernel=STYLE_KERNEL,
                 start_recipe=start, slug="pool-adapt-submission", title="Pool adapt submission")
    metadata = json.loads((tmp_path / "bundle" / "kernel-metadata.json").read_text())
    assert metadata["id"] == "example_user/pool-adapt-submission" and metadata["is_private"]
    assert metadata["enable_gpu"] and metadata["enable_internet"] is False
    assert metadata["kernel_sources"][-3:] == [STYLE_KERNEL, ADAPT_KERNEL, POOL_KERNEL] and len(metadata["kernel_sources"]) == 5
    manifest = json.loads((tmp_path / "bundle" / "bundle-manifest.json").read_text())
    assert manifest["checkpoint"] == {"kernel": ADAPT_KERNEL, "name": "all", "stage": 2, "model_sha256": "f" * 64}
    assert manifest["mix_weight"] == 0.75 and manifest["check"]["min_balanced_accuracy"] == 0.73
    assert manifest["start_recipe_sha256"] == hashlib.sha256(start.read_bytes()).hexdigest()
    assert "ntl/pool_adapt.py" in manifest["embedded_modules"]
    cells = code(tmp_path / "bundle")
    source = "\n".join(cells)
    for path in (current, specialist, mix, start):
        assert hashlib.sha256(path.read_bytes()).hexdigest() in source
    assert "START_RECIPE_PATH = '/kaggle/working/start-recipe.json'" in source
    # Both checkpoints are found by name and checked by hash; the recorded scores are stage 1's.
    discovery = next(cell for cell in cells if "def attached(pinned):" in cell)
    assert "CHECKPOINT_DIR = str(attached(PINNED))" in discovery and "START_DIR = str(attached(START))" in discovery
    assert 'START_RECIPE["official_scores_sha256"]' in discovery and 'pinned["model_sha256"]' in discovery
    assert (tmp_path / "bundle" / "main.ipynb").stat().st_size < 600_000
    # The test is scored with the stage-2 fit only.
    scoring = source[source.index("def score_and_mix"):source.index('run_runtime("ntl.ensemble"')]
    assert '"--checkpoint", CHECKPOINT_DIR' in scoring and "START_DIR" not in scoring
    # Visible run only: the fit must know its passages, and the path must reproduce stage 1.
    rehearsal = cells[-1]
    guarded = rehearsal[rehearsal.index(f"if len(test_rows) < {helper.REHEARSAL_BELOW_ROWS}:"):]
    order = [guarded.index(marker) for marker in (
        "score_and_mix(str(rehearsal_path), rehearsal_dir", '"ntl.pool_submit", ["fitted"',
        '"--checkpoint", START_DIR, "--recipe", START_RECIPE_PATH', '"ntl.pool_submit", ["reproduce"',
        '"--recorded", RECORDED_SCORES, "--recipe", START_RECIPE_PATH')]
    assert order == sorted(order)
    assert '"--recipe", MIX_RECIPE_PATH, "--output", "/kaggle/working/fitted.json"' in guarded
    assert guarded.count('["reproduce"') == 1 and rehearsal.rstrip().endswith("print(json.dumps(REHEARSAL, indent=2))")


def test_stage_two_recipes_without_their_stage_one_recipe_or_check_are_refused(tmp_path):
    current, specialist, mix, start = adapted_recipes(tmp_path / "ok")

    def build(name, mix_path, **options):
        return helper.build("example_user", tmp_path / name, current, specialist, mix_path,
                            styledistance_kernel=STYLE_KERNEL, **options)

    with pytest.raises(ValueError, match="needs the stage-1 recipe"):
        build("a", mix)
    with pytest.raises(ValueError, match="Only a stage-2 mix recipe"):
        build("b", start, start_recipe=start)
    stage_one = json.loads(start.read_text())
    (tmp_path / "ok" / "other-start.json").write_text(json.dumps(dict(stage_one, weight=0.25)))
    with pytest.raises(ValueError, match="not the one the stage-2 recipe was frozen with"):
        build("c", mix, start_recipe=tmp_path / "ok" / "other-start.json")
    recipe = json.loads(mix.read_text())
    moved = dict(recipe, checkpoint=dict(recipe["checkpoint"], start={"model_sha256": "1" * 64}))
    (tmp_path / "ok" / "moved.json").write_text(json.dumps(moved))
    with pytest.raises(ValueError, match="not the one the stage-2 recipe was frozen with"):
        build("d", tmp_path / "ok" / "moved.json", start_recipe=start)
    (tmp_path / "ok" / "unchecked.json").write_text(json.dumps({k: v for k, v in recipe.items() if k != "check"}))
    with pytest.raises(ValueError, match="fitted-passages check"):
        build("e", tmp_path / "ok" / "unchecked.json", start_recipe=start)
    unpinned = dict(recipe, checkpoint=dict(recipe["checkpoint"], kernel="example_user/name-that-llm-pool-adapt"))
    (tmp_path / "ok" / "unpinned.json").write_text(json.dumps(unpinned))
    with pytest.raises(ValueError, match="owner/slug/version"):
        build("f", tmp_path / "ok" / "unpinned.json", start_recipe=start)
    assert not any((tmp_path / name).exists() for name in "abcdef")


def glm_inputs(directory: Path, mix: Path, monkeypatch, **changes) -> dict:
    """A frozen GLM likelihood recipe for this mix, a payload with the pinned hash, and costs."""
    import io
    import tarfile

    pins = helper.GLM_PINS
    recipe = {"kind": "glm-likelihood-recipe", "weight": 1.0, "cover": 0.5, "select": ["glm-5.3", "glm-5.3-flash"],
              "settings": {key.lower(): pins["SETTINGS"][key] for key in (
                  "PREFIX", "USER_TEMPLATE", "MAX_TEXT_TOKENS", "SEQ_BATCH")},
              "validation": {"mix_recipe_sha256": hashlib.sha256(mix.read_bytes()).hexdigest()}, **changes}
    (directory / "glm.json").write_text(json.dumps(recipe))
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name in pins["PAYLOAD_FILES"]:
            data = f"# {name}\n".encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    (directory / "payload.tar.gz").write_bytes(buffer.getvalue())
    monkeypatch.setitem(pins, "PAYLOAD_SHA256", hashlib.sha256(buffer.getvalue()).hexdigest())
    (directory / "costs.json").write_text(json.dumps({"flash": {"fixed": 120, "per_passage": 2.0},
                                                      "glm53": {"fixed": 520, "per_passage": 3.3}}))
    return {"glm_recipe": directory / "glm.json", "glm_payload": directory / "payload.tar.gz",
            "glm_costs": directory / "costs.json"}


def test_a_glm_recipe_adds_the_likelihood_stage_after_the_mix(tmp_path, monkeypatch):
    current, specialist, mix, start = adapted_recipes(tmp_path / "recipes")
    glm = glm_inputs(tmp_path / "recipes", mix, monkeypatch)
    helper.build("example_user", tmp_path / "bundle", current, specialist, mix, styledistance_kernel=STYLE_KERNEL,
                 start_recipe=start, slug="glm-submission", title="GLM submission", **glm)
    pins = helper.GLM_PINS
    metadata = json.loads((tmp_path / "bundle" / "kernel-metadata.json").read_text())
    assert metadata["is_private"] and metadata["enable_internet"] is False
    assert metadata["kernel_sources"][-3:] == [ADAPT_KERNEL, POOL_KERNEL, pins["BINARY_KERNEL"]]
    assert metadata["dataset_sources"] == pins["SEGMENT_DATASETS"]
    manifest = json.loads((tmp_path / "bundle" / "bundle-manifest.json").read_text())
    assert manifest["glm_recipe_sha256"] == hashlib.sha256(glm["glm_recipe"].read_bytes()).hexdigest()
    assert manifest["glm"]["binary_sha256"] == pins["BINARY_SHA256"] and manifest["glm"]["weight"] == 1.0
    assert manifest["glm"]["costs"]["glm53"] == {"fixed": 520, "per_passage": 3.3}
    assert {"ntl/glm_stage.py", "ntl/glm_likelihood.py", "ntl/glm_likelihood_check.py"} <= set(manifest["embedded_modules"])
    cells = code(tmp_path / "bundle")
    source = "\n".join(cells)
    assert cells[0].startswith("import time\nNOTEBOOK_STARTED = time.time()\n")
    assert "GLM_RECIPE_PATH = '/kaggle/working/glm-recipe.json'" in source and manifest["glm_recipe_sha256"] in source
    setup = next(cell for cell in cells if "def glm_stage(test, directory, submission):" in cell)
    assert f"GLM_BINARY_SHA256 = {pins['BINARY_SHA256']!r}" in setup and "file_sha256(path) == GLM_BINARY_SHA256" in setup
    assert "assert hashlib.sha256(raw).hexdigest() == GLM_PAYLOAD_SHA256" in setup
    assert "GLM_DEADLINE = NOTEBOOK_STARTED + GLM_DEADLINE_HOURS * 3600" in setup and "GLM_DEADLINE_HOURS = 8.0" in setup
    assert f"GLM_REHEARSAL_PASSAGES = {helper.GLM_REHEARSAL_PASSAGES}" in setup
    assert '[RUNTIME_PYTHON, "-m", "ntl.glm_stage", *arguments], check=True, env=GLM_ENV' in setup
    # Only a rehearsal limits the passages and checks its features against the recipe's.
    assert 'arguments += ["--limit", str(GLM_REHEARSAL_PASSAGES), "--sources", str(sources), "--train", TRAIN]' in setup
    # The stage follows the mix, for the test and for the rehearsal alike, and is set up before.
    scoring = source[source.index("def score_and_mix"):source.index("# The incumbent is refit on every official row")]
    assert scoring.rstrip().endswith('"--recipe", MIX_RECIPE_PATH, "--output", submission])\n'
                                     '    glm_stage(test, directory, submission)')
    assert cells.index(setup) < next(index for index, cell in enumerate(cells) if "def score_and_mix" in cell)
    assert (tmp_path / "bundle" / "main.ipynb").stat().st_size < 700_000
    # Without a GLM recipe nothing of the stage is in the notebook.
    helper.build("example_user", tmp_path / "plain", current, specialist, mix, styledistance_kernel=STYLE_KERNEL,
                 start_recipe=start)
    plain = "\n".join(code(tmp_path / "plain"))
    assert "glm" not in plain.split("SOURCE_JSON", 1)[0].lower() and "glm_stage(" not in plain
    assert json.loads((tmp_path / "plain" / "kernel-metadata.json").read_text())["dataset_sources"] == []


def test_a_glm_recipe_of_another_system_or_without_its_inputs_is_refused(tmp_path, monkeypatch):
    current, specialist, mix, start = adapted_recipes(tmp_path / "recipes")
    glm = glm_inputs(tmp_path / "recipes", mix, monkeypatch)

    def build(name, **options):
        return helper.build("example_user", tmp_path / name, current, specialist, mix,
                            styledistance_kernel=STYLE_KERNEL, start_recipe=start, **options)

    with pytest.raises(ValueError, match="needs the public payload and the measured costs"):
        build("a", glm_recipe=glm["glm_recipe"])
    with pytest.raises(ValueError, match="Only a GLM likelihood recipe takes"):
        build("b", glm_costs=glm["glm_costs"])
    (tmp_path / "recipes" / "costs.json").write_text(json.dumps({"flash": {"fixed": 1, "per_passage": 0}}))
    with pytest.raises(ValueError, match="fixed and per_passage seconds"):
        build("c", **glm)
    glm = glm_inputs(tmp_path / "recipes", mix, monkeypatch)
    (tmp_path / "recipes" / "payload.tar.gz").write_bytes(b"other bytes")
    with pytest.raises(ValueError, match="not the pinned one"):
        build("d", **glm)
    recipe = json.loads(glm["glm_recipe"].read_text())
    for name, changed, message in (
            ("e", dict(recipe, validation={"mix_recipe_sha256": "0" * 64}), "frozen for a different system"),
            ("f", dict(recipe, weight=0.0), "gives the member some weight"),
            ("g", dict(recipe, settings=dict(recipe["settings"], max_text_tokens=320)), "other pipeline settings")):
        glm = glm_inputs(tmp_path / "recipes", mix, monkeypatch)
        glm["glm_recipe"].write_text(json.dumps(changed))
        with pytest.raises(ValueError, match=message):
            build(name, **glm)


SECOND_BACKBONE = "mistralai/Mistral-7B-v0.3"
SECOND_ADAPT_KERNEL = "example_user/name-that-llm-pool-adapt-2/1"
SECOND_POOL_KERNEL = "example_user/name-that-llm-pool-pretrain-2-b/2"


def pair_recipe(directory: Path, mix: Path, glm_recipe: Path, **changes) -> Path:
    """A frozen pair recipe for this mix and this GLM stage, with a second member on Mistral."""
    from ntl import neural

    revision = neural.BACKBONES[SECOND_BACKBONE]["revision"]
    recipe = {"kind": "pool-pair-recipe", "u": 0.25,
              "mix_recipe_sha256": hashlib.sha256(mix.read_bytes()).hexdigest(),
              "glm_recipe_sha256": hashlib.sha256(glm_recipe.read_bytes()).hexdigest(),
              "checkpoint": {"kernel": SECOND_ADAPT_KERNEL, "name": "all", "stage": 2, "model_sha256": "a" * 64,
                             "model_revision": revision, "start": {"name": "checkpoint-000099", "model_sha256": "b" * 64}},
              "start": {"kernel": SECOND_POOL_KERNEL, "name": "checkpoint-000099", "step": 99, "total_steps": 99,
                        "model_sha256": "b" * 64, "model_revision": revision, "official_scores_sha256": "9" * 64},
              "check": {"kind": "fitted-passages", "heldout_balanced_accuracy": 0.61, "margin": 0.1,
                        "min_balanced_accuracy": 0.71}, **changes}
    (directory / "pair.json").write_text(json.dumps(recipe))
    return directory / "pair.json"


def test_a_pair_recipe_adds_the_second_member_on_its_backbone_and_its_checks(tmp_path, monkeypatch):
    import re
    import runpy

    from ntl import neural

    current, specialist, mix, start = adapted_recipes(tmp_path / "recipes")
    glm = glm_inputs(tmp_path / "recipes", mix, monkeypatch)
    pair = pair_recipe(tmp_path / "recipes", mix, glm["glm_recipe"])
    helper.build("example_user", tmp_path / "bundle", current, specialist, mix, styledistance_kernel=STYLE_KERNEL,
                 start_recipe=start, slug="pair-submission", title="Pair submission", pair_recipe=pair, **glm)
    pool_helper = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "prepare_pool_pretrain.py"))
    snapshot_kernel = pool_helper["BACKBONES"][SECOND_BACKBONE]["kernel"]
    metadata = json.loads((tmp_path / "bundle" / "kernel-metadata.json").read_text())
    assert metadata["is_private"] and metadata["enable_gpu"] and metadata["enable_internet"] is False
    assert metadata["kernel_sources"][-6:] == [ADAPT_KERNEL, POOL_KERNEL, helper.GLM_PINS["BINARY_KERNEL"],
                                               snapshot_kernel, SECOND_ADAPT_KERNEL, SECOND_POOL_KERNEL]
    manifest = json.loads((tmp_path / "bundle" / "bundle-manifest.json").read_text())
    assert manifest["pair_recipe_sha256"] == hashlib.sha256(pair.read_bytes()).hexdigest()
    assert manifest["second_member"]["u"] == 0.25 and manifest["second_member"]["backbone"] == SECOND_BACKBONE
    assert manifest["second_member"]["checkpoint"] == {"kernel": SECOND_ADAPT_KERNEL, "name": "all", "stage": 2,
                                                       "model_sha256": "a" * 64}
    assert manifest["second_member"]["start"]["model_sha256"] == "b" * 64
    assert manifest["second_member"]["check"]["min_balanced_accuracy"] == 0.71
    assert manifest["checkpoint"]["model_sha256"] == "f" * 64 and "ntl/pair_submit.py" in manifest["embedded_modules"]
    cells = code(tmp_path / "bundle")
    source = "\n".join(cells)
    assert "PAIR_RECIPE_PATH = '/kaggle/working/pair-recipe.json'" in source and manifest["pair_recipe_sha256"] in source
    # Each backbone's snapshot is found by its own pinned revision, under its own name.
    first_model = next(cell for cell in cells if cell.startswith("# Attach the Qwen3-8B-Base snapshot"))
    second_model = next(cell for cell in cells if "SECOND_MODEL_DIR = None" in cell)
    assert neural.BACKBONES[SECOND_BACKBONE]["revision"] in second_model and SECOND_BACKBONE in second_model
    assert not re.search(r"(?<!SECOND_)\bMODEL_DIR\b", second_model) and "qwen" not in second_model.lower()
    assert "SECOND_MODEL_DIR" not in first_model and cells.index(first_model) < cells.index(second_model)
    # A checkpoint is chosen among the attached ones of its name by its hash: both members have an `all` fit.
    discovery = next(cell for cell in cells if "def attached(pinned):" in cell)
    assert 'if file_sha256(path / "model.pt") == pinned["model_sha256"]' in discovery
    second = cells[cells.index(discovery) + 1]
    assert 'SECOND_CHECKPOINT_DIR = str(attached(PAIR_RECIPE["checkpoint"]))' in second
    assert 'SECOND_START_DIR = str(attached(PAIR_RECIPE["start"]))' in second
    assert 'PAIR_RECIPE["start"]["official_scores_sha256"]' in second
    # Scoring: the first member, the second on its backbone, the two at the frozen share, the mix, the GLM stage.
    scoring = source[source.index("def score_and_mix"):source.index("# The incumbent is refit on every official row")]
    order = [scoring.index(marker) for marker in (
        '"--checkpoint", CHECKPOINT_DIR, "--recipe", MIX_RECIPE_PATH',
        '"--output", str(directory / "first_probabilities.parquet")',
        '"ntl.pair_submit", ["score", "--test", test, "--model-path", SECOND_MODEL_DIR',
        '"--checkpoint", SECOND_CHECKPOINT_DIR, "--recipe", PAIR_RECIPE_PATH',
        '"ntl.pair_submit", ["combine"', '"--output", str(directory / "pool_probabilities.parquet")',
        '"ntl.pool_submit", ["mix"', '"--pool", str(directory / "pool_probabilities.parquet")',
        "glm_stage(test, directory, submission)")]
    assert order == sorted(order) and scoring.count("pool_probabilities.parquet") == 2
    # Visible run only: both members' fits must know their passages, and both scoring paths must
    # reproduce their stage-1 checkpoints.
    rehearsal = cells[-1]
    guarded = rehearsal[rehearsal.index(f"if len(test_rows) < {helper.REHEARSAL_BELOW_ROWS}:"):]
    order = [guarded.index(marker) for marker in (
        "score_and_mix(str(rehearsal_path), rehearsal_dir",
        '"ntl.pool_submit", ["fitted", "--scores", str(rehearsal_dir / "first_probabilities.parquet")',
        '"--checkpoint", START_DIR, "--recipe", START_RECIPE_PATH', '"ntl.pool_submit", ["reproduce"',
        '"ntl.pair_submit", ["fitted", "--scores", str(rehearsal_dir / "second_probabilities.parquet")',
        '"ntl.pair_submit", ["score", "--start"', '"--model-path", SECOND_MODEL_DIR, "--checkpoint", SECOND_START_DIR',
        '"ntl.pair_submit", ["reproduce"', '"--recorded", SECOND_RECORDED_SCORES, "--recipe", PAIR_RECIPE_PATH')]
    assert order == sorted(order) and '"second_probabilities_profile.json"' in guarded
    assert "/kaggle/working/second-fitted.json" in guarded and "/kaggle/working/second-reproduction.json" in guarded
    assert rehearsal.rstrip().endswith("print(json.dumps(REHEARSAL, indent=2))")
    assert (tmp_path / "bundle" / "main.ipynb").stat().st_size < 720_000
    # Without a pair recipe nothing of the second member is in the notebook.
    helper.build("example_user", tmp_path / "single", current, specialist, mix, styledistance_kernel=STYLE_KERNEL,
                 start_recipe=start, **glm)
    single = "\n".join(code(tmp_path / "single"))
    assert "pair_submit" not in single and "SECOND_" not in single and "first_probabilities" not in single


def test_a_pair_recipe_of_another_system_or_on_the_first_backbone_is_refused(tmp_path, monkeypatch):
    from ntl import neural

    current, specialist, mix, start = adapted_recipes(tmp_path / "recipes")
    glm = glm_inputs(tmp_path / "recipes", mix, monkeypatch)
    pair = pair_recipe(tmp_path / "recipes", mix, glm["glm_recipe"])
    recipe = json.loads(pair.read_text())

    def build(name, **options):
        return helper.build("example_user", tmp_path / name, current, specialist, mix,
                            styledistance_kernel=STYLE_KERNEL, **options)

    # The pair recipe needs the stage-2 mix recipe and the GLM likelihood recipe it was frozen for.
    with pytest.raises(ValueError, match="frozen for a stage-2 mix recipe and a GLM likelihood recipe"):
        build("a", start_recipe=start, pair_recipe=pair)
    for name, changed, message in (
            ("b", dict(recipe, mix_recipe_sha256="0" * 64), "frozen for another mix recipe or GLM"),
            ("c", dict(recipe, glm_recipe_sha256="0" * 64), "frozen for another mix recipe or GLM"),
            ("d", dict(recipe, u=0.0), "gives the second member a share"),
            ("e", dict(recipe, kind="pool-mix-recipe"), "gives the second member a share"),
            ("f", dict(recipe, check={"kind": "other"}), "pins a stage-2 fit, its stage-1 start"),
            ("g", dict(recipe, start=dict(recipe["start"], model_sha256="c" * 64)), "pins a stage-2 fit, its stage-1 start"),
            ("h", dict(recipe, checkpoint=dict(recipe["checkpoint"], model_revision=neural.MODEL_REVISION)),
             "pinned backbone other than the first member's"),
            ("i", dict(recipe, checkpoint=dict(recipe["checkpoint"], model_revision="unknown")),
             "pinned backbone other than the first member's"),
            ("j", dict(recipe, checkpoint=dict(recipe["checkpoint"], kernel="example_user/pool-adapt-2")),
             "owner/slug/version")):
        pair.write_text(json.dumps(changed))
        with pytest.raises(ValueError, match=message):
            build(name, start_recipe=start, pair_recipe=pair, **glm)
    assert not any((tmp_path / name).exists() for name in "abcdefghij")


def head_recipe(directory: Path, mix: Path, glm_recipe: Path, pair: Path, source: str = "frozen", **changes) -> Path:
    """A frozen prompt-mate head recipe for this system (docs/prompt-mates.md)."""
    recipe = {"kind": "prompt-mate-head-recipe", "source": source, "weight": 0.25, "c": 0.1, "components": 256,
              "pairing": "margin", "margin": 0.02,
              **{f"{name}_recipe_sha256": hashlib.sha256(path.read_bytes()).hexdigest()
                 for name, path in (("pair", pair), ("mix", mix), ("glm", glm_recipe))},
              "check": {"kind": "fitted-pairs", "heldout_balanced_accuracy": 0.38, "margin": 0.1,
                        "min_balanced_accuracy": 0.48},
              "validation": {"members_reproduce": [{"checkpoint": {"model_sha256": "e" * 64}},
                                                   {"checkpoint": {"model_sha256": "b" * 64}}]}, **changes}
    (directory / "head.json").write_text(json.dumps(recipe))
    return directory / "head.json"


def test_a_head_recipe_adds_the_prompt_mate_head_before_the_glm_stage(tmp_path, monkeypatch):
    import base64
    import zlib

    current, specialist, mix, start = adapted_recipes(tmp_path / "recipes")
    glm = glm_inputs(tmp_path / "recipes", mix, monkeypatch)
    pair = pair_recipe(tmp_path / "recipes", mix, glm["glm_recipe"])
    inputs = dict(styledistance_kernel=STYLE_KERNEL, start_recipe=start, pair_recipe=pair, **glm)
    head = head_recipe(tmp_path / "recipes", mix, glm["glm_recipe"], pair)
    helper.build("example_user", tmp_path / "frozen", current, specialist, mix, head_recipe=head, **inputs)
    manifest = json.loads((tmp_path / "frozen" / "bundle-manifest.json").read_text())
    assert manifest["head_recipe_sha256"] == hashlib.sha256(head.read_bytes()).hexdigest()
    assert manifest["head"] == {"source": "frozen", "weight": 0.25, "c": 0.1, "components": 256, "margin": 0.02,
                                "check": json.loads(head.read_text())["check"]}
    assert "ntl/mate_head.py" in manifest["embedded_modules"] and "ntl/mate_features.py" not in manifest["embedded_modules"]
    cells = code(tmp_path / "frozen")
    source = "\n".join(cells)
    assert "HEAD_RECIPE_PATH = '/kaggle/working/head-recipe.json'" in source and manifest["head_recipe_sha256"] in source
    # The source is embedded compressed, and the cell still checks the hash of what it unpacks.
    packed = cells[0].split("SOURCE_JSON = zlib.decompress(base64.b64decode(", 1)[1].split(")).decode()", 1)[0]
    embedded = json.loads(zlib.decompress(base64.b64decode(ast.literal_eval(packed))))
    assert sorted(embedded) == manifest["embedded_modules"] and "def kept_mates" in embedded["ntl/mate_head.py"]
    assert "assert hashlib.sha256(SOURCE_JSON.encode()).hexdigest() == SOURCE_SHA256" in cells[0]
    assert (tmp_path / "frozen" / "main.ipynb").stat().st_size < 450_000
    # The incumbent's scoring keeps the test's features; the head reads them and the official
    # passages' archive of the fitted blend, and its scores go to the GLM stage.
    scoring = source[source.index("def score_and_mix"):source.index("# The incumbent is refit on every official row")]
    assert '"--qwen-features", str(Path("/kaggle/temp") / (directory.name + "-qwen-features.npz"))' in scoring
    stage = source[source.index("def glm_stage(test, directory, submission):"):]
    order = [stage.index(marker) for marker in (
        '"--train-features", str(Path(FIT_DIR) / "train-features.npz")',
        '"--test-features", str(Path("/kaggle/temp") / (directory.name + "-qwen-features.npz"))',
        'head_arguments += ["--sources", str(sources)]', 'run_runtime("ntl.mate_head", head_arguments)',
        'arguments += ["--head", str(directory / "head.npz")]', '"-m", "ntl.glm_stage", *arguments')]
    assert order == sorted(order) and "ntl.mate_features" not in source
    # The members' head: each member's stage-1 checkpoint reads the official passages and the test.
    members = head_recipe(tmp_path / "recipes", mix, glm["glm_recipe"], pair, source="members")
    helper.build("example_user", tmp_path / "members", current, specialist, mix, head_recipe=members, **inputs)
    manifest = json.loads((tmp_path / "members" / "bundle-manifest.json").read_text())
    assert manifest["head"]["source"] == "members" and "ntl/mate_features.py" in manifest["embedded_modules"]
    source = "\n".join(code(tmp_path / "members"))
    stage = source[source.index("def glm_stage(test, directory, submission):"):]
    order = [stage.index(marker) for marker in (
        "(MODEL_DIR, START_DIR, START)", '(SECOND_MODEL_DIR, SECOND_START_DIR, PAIR_RECIPE["start"])',
        '"ntl.mate_features", ["--input", TRAIN, test, "--model-path", model, "--checkpoint", checkpoint',
        'run_runtime("ntl.mate_head", head_arguments)', '"-m", "ntl.glm_stage", *arguments')]
    assert order == sorted(order) and "--qwen-features" not in source and '"--member-features"' in stage
    # Without a head recipe nothing of the head is in the notebook, and the source is embedded as before.
    helper.build("example_user", tmp_path / "plain", current, specialist, mix, **inputs)
    plain = code(tmp_path / "plain")
    assert "SOURCE_JSON = '" in plain[0] and "SOURCE_JSON = zlib.decompress(" not in plain[0]
    assert 'run_runtime("ntl.mate_head"' not in "\n".join(plain) and "HEAD_RECIPE" not in "\n".join(plain)


def test_a_head_recipe_of_another_system_or_without_its_pair_recipe_is_refused(tmp_path, monkeypatch):
    current, specialist, mix, start = adapted_recipes(tmp_path / "recipes")
    glm = glm_inputs(tmp_path / "recipes", mix, monkeypatch)
    pair = pair_recipe(tmp_path / "recipes", mix, glm["glm_recipe"])
    inputs = dict(styledistance_kernel=STYLE_KERNEL, start_recipe=start, **glm)

    def build(name, head, **changes):
        return helper.build("example_user", tmp_path / name, current, specialist, mix, head_recipe=head,
                            **{**inputs, "pair_recipe": pair, **changes})

    head = head_recipe(tmp_path / "recipes", mix, glm["glm_recipe"], pair)
    with pytest.raises(ValueError, match="frozen for a pair recipe"):
        build("a", head, pair_recipe=None)
    for name, changes, message in (
            ("b", {"pair_recipe_sha256": "0" * 64}, "frozen for another system"),
            ("c", {"glm_recipe_sha256": "0" * 64}, "frozen for another system"),
            ("d", {"weight": 0.0}, "with its fitted-pairs check"),
            ("e", {"check": {"kind": "none"}}, "with its fitted-pairs check"),
            ("f", {"source": "adapters"}, "with its fitted-pairs check")):
        with pytest.raises(ValueError, match=message):
            build(name, head_recipe(tmp_path / "recipes", mix, glm["glm_recipe"], pair, **changes))
    other = {"members_reproduce": [{"checkpoint": {"model_sha256": "e" * 64}}, {"checkpoint": {"model_sha256": "c" * 64}}]}
    with pytest.raises(ValueError, match="other checkpoints than the two members"):
        build("g", head_recipe(tmp_path / "recipes", mix, glm["glm_recipe"], pair, source="members", validation=other))
