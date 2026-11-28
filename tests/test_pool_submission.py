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
