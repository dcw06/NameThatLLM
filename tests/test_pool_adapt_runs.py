"""The stage-2 notebook is private and offline, starts only from the pinned checkpoint, embeds
the folds file byte for byte, and keeps finished fits when others fail."""

import ast
import hashlib
import importlib.util
import json
from pathlib import Path

import nbformat
import pytest

from ntl import neural, pool_adapt

SPEC = importlib.util.spec_from_file_location(
    "ntl_prepare_pool_adapt", Path(__file__).resolve().parents[1] / "scripts" / "prepare_pool_adapt.py")
helper = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(helper)

POOL_KERNEL = "example_user/name-that-llm-pool-pretrain-b/1"
QWEN_KERNEL = "daichongwei06/name-that-llm-qwen-model-input/1"
MISTRAL = "mistralai/Mistral-7B-v0.3"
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
    assert metadata["kernel_sources"] == [QWEN_KERNEL, helper.DEPENDENCY_KERNEL, POOL_KERNEL]
    assert metadata["dataset_sources"] == []
    manifest = json.loads((tmp_path / "bundle" / "bundle-manifest.json").read_text())
    everything = ["prompts-fold0", "prompts-fold1", "prompts-fold2", "topics8-fold0", "topics8-fold1", "all"]
    assert manifest["submitted"] is False and manifest["partitions"] == everything
    assert manifest["start"]["model_sha256"] == "e" * 64 and manifest["start"]["name"] == "checkpoint-000042"
    assert manifest["folds_sha256"] == hashlib.sha256(FOLDS.encode()).hexdigest()
    assert manifest["epochs"] == pool_adapt.EPOCHS and manifest["changes_from_stage_1"] == pool_adapt.CHANGES
    assert manifest["backbone"] == neural.MODEL_ID
    source = code(tmp_path / "bundle")
    assert f'manifest.get("revision") != "{neural.MODEL_REVISION}"' in source and '!= ("qwen3", 4096, 36)' in source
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


def progress_file(directory, revision, step=6819):
    """The progress.json of a finished pretraining checkpoint, as downloaded from its notebook."""
    folder = directory / f"checkpoint-{step:06d}"
    folder.mkdir(parents=True)
    (folder / "progress.json").write_text(json.dumps({
        "step": step, "total_steps": 6819, "identity": {"model_revision": revision},
        "files": {"model.pt": "a" * 64, "optimizer.pt": "b" * 64}}))
    return folder / "progress.json"


def test_a_second_backbone_starts_from_its_own_named_checkpoint(inputs, tmp_path):
    revision = neural.BACKBONES[MISTRAL]["revision"]
    start = {"backbone": MISTRAL, "start_kernel": "example_user/name-that-llm-pool-pretrain-2-b/1",
             "start_progress": progress_file(tmp_path / "second", revision)}
    helper.build("example_user", tmp_path / "bundle", "pool-adapt-2", "Pool adapt 2", **inputs, **start)
    metadata = json.loads((tmp_path / "bundle" / "kernel-metadata.json").read_text())
    assert metadata["kernel_sources"] == ["daichongwei06/name-that-llm-mistral-model-input/1", helper.DEPENDENCY_KERNEL,
                                          "example_user/name-that-llm-pool-pretrain-2-b/1"]
    manifest = json.loads((tmp_path / "bundle" / "bundle-manifest.json").read_text())
    assert manifest["backbone"] == MISTRAL
    assert manifest["start"] == {"kernel": start["start_kernel"], "name": "checkpoint-006819", "step": 6819,
                                 "total_steps": 6819, "model_sha256": "a" * 64}
    source = code(tmp_path / "bundle")
    # The notebook checks the attached snapshot against this backbone's pin, not the first member's.
    assert f'manifest.get("repo_id") != "{MISTRAL}"' in source and f'manifest.get("revision") != "{revision}"' in source
    assert '!= ("mistral", 4096, 32)' in source and f'manifest.get("repo_id") != "{neural.MODEL_ID}"' not in source
    assert "Attach one pinned Mistral-7B-v0.3 snapshot" in source
    assert "PINNED = {'kernel': 'example_user/name-that-llm-pool-pretrain-2-b/1', 'name': 'checkpoint-006819'" in source

    # The mix recipe's checkpoint belongs to the first member: another backbone must name its own.
    with pytest.raises(ValueError, match="name this backbone's start"):
        helper.build("example_user", tmp_path / "bad", "pool-adapt-2", "Pool adapt 2", backbone=MISTRAL, **inputs)
    with pytest.raises(ValueError, match="together"):
        helper.build("example_user", tmp_path / "bad", "pool-adapt-2", "Pool adapt 2", backbone=MISTRAL,
                     start_kernel=start["start_kernel"], **inputs)
    # A checkpoint of the other backbone, a file outside its folder, or an unpinned backbone is refused.
    with pytest.raises(ValueError, match="another backbone"):
        helper.build("example_user", tmp_path / "bad", "pool-adapt-2", "Pool adapt 2", **inputs,
                     **dict(start, start_progress=progress_file(tmp_path / "first", neural.MODEL_REVISION)))
    loose = tmp_path / "loose" / "progress.json"
    loose.parent.mkdir()
    loose.write_text(start["start_progress"].read_text())
    with pytest.raises(ValueError, match="checkpoint-NNNNNN"):
        helper.build("example_user", tmp_path / "bad", "pool-adapt-2", "Pool adapt 2", **inputs,
                     **dict(start, start_progress=loose))
    (start["start_progress"].parent / "progress.json").write_text(json.dumps({"step": 6819}))
    with pytest.raises(ValueError, match="not a checkpoint's progress.json"):
        helper.build("example_user", tmp_path / "bad", "pool-adapt-2", "Pool adapt 2", **inputs, **start)
    with pytest.raises(ValueError, match="pinned backbones"):
        helper.build("example_user", tmp_path / "bad", "pool-adapt-2", "Pool adapt 2", **inputs,
                     **dict(start, backbone="example/unknown"))
    assert not (tmp_path / "bad").exists()
