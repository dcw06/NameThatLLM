"""The stage-2 notebook is private and offline, starts only from the pinned checkpoint, embeds
the folds file byte for byte, and keeps finished fits when others fail."""

import ast
import hashlib
import importlib.util
import json
from pathlib import Path

import nbformat
import pytest

from ntl import pool_adapt

SPEC = importlib.util.spec_from_file_location(
    "ntl_prepare_pool_adapt", Path(__file__).resolve().parents[1] / "scripts" / "prepare_pool_adapt.py")
helper = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(helper)

POOL_KERNEL = "example_user/name-that-llm-pool-pretrain-b/1"
FOLDS = "id,prompts,topics8\na1,0,1\nb2,1,0\nc3,2,1\n"


@pytest.fixture
def inputs(tmp_path):
    (tmp_path / "folds.csv").write_text(FOLDS)
    recipe = {"kind": "pool-mix-recipe", "weight": 0.5, "checkpoint": {
        "kernel": POOL_KERNEL, "name": "checkpoint-000042", "step": 42, "total_steps": 50, "rows_seen": 1344,
        "model_sha256": "e" * 64, "config": {}}}
    (tmp_path / "mix.json").write_text(json.dumps(recipe))
    return {"folds_path": tmp_path / "folds.csv", "mix_recipe": tmp_path / "mix.json"}


def code(directory):
    notebook = nbformat.read(directory / "main.ipynb", as_version=4)
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type == "code":
            ast.parse(cell.source, filename=f"cell{index}")
    return "\n".join(cell.source for cell in notebook.cells if cell.cell_type == "code")


def test_notebook_is_private_offline_and_starts_from_the_pinned_checkpoint(inputs, tmp_path):
    helper.build("example_user", tmp_path / "bundle", "pool-adapt", "Pool adapt", **inputs)
    metadata = json.loads((tmp_path / "bundle" / "kernel-metadata.json").read_text())
    assert metadata["is_private"] and metadata["enable_gpu"] and metadata["enable_internet"] is False
    assert metadata["kernel_sources"] == [helper.MODEL_KERNEL, helper.DEPENDENCY_KERNEL, POOL_KERNEL]
    assert metadata["dataset_sources"] == []
    manifest = json.loads((tmp_path / "bundle" / "bundle-manifest.json").read_text())
    everything = ["prompts-fold0", "prompts-fold1", "prompts-fold2", "topics8-fold0", "topics8-fold1", "all"]
    assert manifest["submitted"] is False and manifest["partitions"] == everything
    assert manifest["start"]["model_sha256"] == "e" * 64 and manifest["start"]["name"] == "checkpoint-000042"
    assert manifest["folds_sha256"] == hashlib.sha256(FOLDS.encode()).hexdigest()
    assert manifest["epochs"] == pool_adapt.EPOCHS and manifest["changes_from_stage_1"] == pool_adapt.CHANGES
    source = code(tmp_path / "bundle")
    # The folds file reaches the fits byte for byte, so their recorded hash is the local file's.
    assert f"FOLDS_CSV = {FOLDS!r}" in source and f"FOLDS_SHA256 = {manifest['folds_sha256']!r}" in source
    assert "Path(FOLDS_PATH).write_bytes(FOLDS_CSV.encode())" in source
    assert 'rglob(PINNED["name"] + "/model.pt")' in source and "not the pinned one" in source
    assert '"--start-sha256", PINNED["model_sha256"]' in source and f"PARTITIONS = {everything!r}" in source
    # One process per GPU on the same list, a single retry, and a normal end with a status file.
    assert 'CUDA_VISIBLE_DEVICES=str(gpu)' in source and '"ntl.pool_adapt", *ARGUMENTS, "--partitions", *names' in source
    assert "MAX_RESTARTS = 1" in source and "DEADLINE = NOTEBOOK_STARTED + LIMIT_HOURS * 3600" in source
    assert "shutil.rmtree(OUTPUT / name, ignore_errors=True)" in source and '"status.json"' in source
    assert "competitions submit" not in source and "submission.parquet" not in source.split("SOURCE_JSON", 1)[0]
    # Only the modules the fits import are embedded.
    embedded = json.loads(ast.literal_eval(source.split("SOURCE_JSON = ", 1)[1].split("\n", 1)[0]))
    assert set(embedded) == {f"ntl/{name}.py" for name in (
        "__init__", "constants", "data", "folds", "gemini", "neural", "pool_adapt", "pool_pretrain")}
    assert manifest["embedded_modules"] == sorted(embedded)
    assert (tmp_path / "bundle" / "main.ipynb").stat().st_size < 600_000


def test_chosen_partitions_and_refusals(inputs, tmp_path):
    helper.build("example_user", tmp_path / "some", "pool-adapt", "Pool adapt",
                 partitions=["all", "topics8-fold1"], limit_hours=4, **inputs)
    source = code(tmp_path / "some")
    assert "PARTITIONS = ['all', 'topics8-fold1']" in source and "LIMIT_HOURS = 4" in source
    for partitions in (["prompts-fold3"], ["all", "all"], []):
        with pytest.raises(ValueError, match="distinct names"):
            helper.build("example_user", tmp_path / "bad", "pool-adapt", "Pool adapt", partitions=partitions, **inputs)
    with pytest.raises(ValueError, match="within 10.5 hours"):
        helper.build("example_user", tmp_path / "bad", "pool-adapt", "Pool adapt", limit_hours=11.5, **inputs)
    recipe = json.loads(inputs["mix_recipe"].read_text())
    inputs["mix_recipe"].write_text(json.dumps(dict(recipe, kind="other")))
    with pytest.raises(ValueError, match="frozen pool mix recipe"):
        helper.build("example_user", tmp_path / "bad", "pool-adapt", "Pool adapt", **inputs)
    recipe["checkpoint"]["kernel"] = "example_user/name-that-llm-pool-pretrain-b"
    inputs["mix_recipe"].write_text(json.dumps(recipe))
    with pytest.raises(ValueError, match="explicit owner/slug/version"):
        helper.build("example_user", tmp_path / "bad", "pool-adapt", "Pool adapt", **inputs)
    assert not (tmp_path / "bad").exists()
