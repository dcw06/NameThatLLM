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
