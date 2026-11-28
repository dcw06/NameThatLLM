"""Pool pretraining notebooks are private and offline, pin the audited pool and selection, stop
before Kaggle's limit, and keep a checkpoint when a run fails."""

import ast
import hashlib
import importlib.util
import json
from pathlib import Path

import nbformat
import pytest

from ntl import pool_pretrain

SPEC = importlib.util.spec_from_file_location(
    "ntl_prepare_pool_pretrain", Path(__file__).resolve().parents[1] / "scripts" / "prepare_pool_pretrain.py")
helper = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(helper)


@pytest.fixture
def selection(tmp_path):
    manifest = {"pool_dataset": pool_pretrain.POOL_DATASET, "pool_file": pool_pretrain.POOL_FILE,
                "pool_sha256": pool_pretrain.POOL_SHA256, "selected_rows": 7, "excluded_rows": 2,
                "selected_ids_sha256": "abc"}
    (tmp_path / "selection.json").write_text(json.dumps(manifest))
    (tmp_path / "excluded_ids.json").write_text(json.dumps(["ntlop_000001", "ntlop_000002"]))
    return tmp_path


def code(directory):
    notebook = nbformat.read(directory / "main.ipynb", as_version=4)
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type == "code":
            ast.parse(cell.source, filename=f"cell{index}")
    return "\n".join(cell.source for cell in notebook.cells if cell.cell_type == "code")


def test_training_notebook_is_private_offline_and_pins_pool_and_selection(selection, tmp_path):
    helper.build("example_user", tmp_path / "bundle", "train", "pool-pretrain-a", "Pool pretrain a",
                 selection_dir=selection, micro_batch=32)
    metadata = json.loads((tmp_path / "bundle" / "kernel-metadata.json").read_text())
    assert metadata["is_private"] and metadata["enable_gpu"] and metadata["enable_internet"] is False
    assert metadata["dataset_sources"] == [pool_pretrain.POOL_DATASET]
    assert metadata["kernel_sources"] == [helper.MODEL_KERNEL, helper.DEPENDENCY_KERNEL]
    manifest = json.loads((tmp_path / "bundle" / "bundle-manifest.json").read_text())
    assert manifest["submitted"] is False and manifest["pool_sha256"] == pool_pretrain.POOL_SHA256
    assert manifest["settings"]["MICRO_BATCH"] == 32 and manifest["settings"]["TRAIN_HOURS"] == 11.4
    source = code(tmp_path / "bundle")
    assert f"POOL_SHA256 = {pool_pretrain.POOL_SHA256!r}" in source and "not the audited release" in source
    excluded = (selection / "excluded_ids.json").read_text()
    assert f"EXCLUDED_SHA256 = {hashlib.sha256(excluded.encode()).hexdigest()!r}" in source
    assert "NOTEBOOK_STARTED = time.time()" in source and "DEADLINE = NOTEBOOK_STARTED + TRAIN_HOURS * 3600" in source
    assert '"--deadline-epoch", str(DEADLINE)' in source and "RESUME_KERNEL = None" in source
    # Only the modules the run imports are embedded, and the excluded ids are compressed.
    embedded = json.loads(ast.literal_eval(source.split("SOURCE_JSON = ", 1)[1].split("\n", 1)[0]))
    assert set(embedded) == {f"ntl/{name}.py" for name in (
        "__init__", "constants", "data", "folds", "gemini", "neural", "pool_pretrain")}
    assert "EXCLUDED_ZLIB_BASE64 = " in source and "ntlop_000001" not in source
    # One process per GPU, and a failure after the first checkpoint still ends the notebook normally.
    assert "WORLD_SIZE=str(processes)" in source and "The last checkpoint is kept" in source
    # The cells that run the training never write or validate a competition submission.
    run_cells = [cell.source for cell in nbformat.read(tmp_path / "bundle" / "main.ipynb", as_version=4).cells
                 if cell.cell_type == "code"][-2:]
    assert all("submission" not in cell.lower() for cell in run_cells)


def test_resumed_session_attaches_the_pinned_earlier_notebook(selection, tmp_path):
    helper.build("example_user", tmp_path / "second", "train", "pool-pretrain-b", "Pool pretrain b",
                 selection_dir=selection, resume_kernel="example_user/pool-pretrain-a/1")
    metadata = json.loads((tmp_path / "second" / "kernel-metadata.json").read_text())
    assert metadata["kernel_sources"][-1] == "example_user/pool-pretrain-a/1"
    source = code(tmp_path / "second")
    assert "RESUME_KERNEL = 'example_user/pool-pretrain-a/1'" in source and '"--resume", resume' in source
    assert "CHANGED = []" in source and "if 3 in codes or attempt > MAX_RESTARTS" in source
    helper.build("example_user", tmp_path / "guarded", "train", "pool-pretrain-b", "Pool pretrain b",
                 selection_dir=selection, resume_kernel="example_user/pool-pretrain-a/1", changed=("clamp_hidden",))
    assert "CHANGED = ['clamp_hidden']" in code(tmp_path / "guarded")
    with pytest.raises(ValueError, match="only when resuming"):
        helper.build("example_user", tmp_path / "x", "train", "s", "t", selection_dir=selection,
                     changed=("clamp_hidden",))
    with pytest.raises(ValueError, match="owner/slug/version"):
        helper.build("example_user", tmp_path / "x", "train", "s", "t", selection_dir=selection,
                     resume_kernel="example_user/pool-pretrain-a")
    with pytest.raises(ValueError, match="12"):
        helper.build("example_user", tmp_path / "x", "train", "s", "t", selection_dir=selection, train_hours=11.8)


def test_probe_notebook_benchmarks_settings_and_checks_a_resumed_two_process_run(selection, tmp_path):
    helper.build("example_user", tmp_path / "probe", "probe", "pool-pretrain-probe", "Pool pretrain probe",
                 selection_dir=selection)
    source = code(tmp_path / "probe")
    assert "BENCHMARK_GROUPS = [['16:on', '32:on'], ['8:on', '16:off', '8:off']]" in source
    assert '"benchmark", *POOL_ARGUMENTS' in source and '"--resume", str(SMOKE)' in source
    assert 'status["step"] != 12' in source and "DEADLINE" not in source
    helper.build("example_user", tmp_path / "short", "probe", "pool-pretrain-probe", "Pool pretrain probe",
                 selection_dir=selection, benchmark_groups=[])
    assert "BENCHMARK_GROUPS = []" in code(tmp_path / "short")
    with pytest.raises(ValueError):
        helper.build("example_user", tmp_path / "x", "probe", "s", "t", selection_dir=selection,
                     resume_kernel="example_user/pool-pretrain-a/1")


def test_selection_of_another_pool_release_is_refused(selection, tmp_path):
    manifest = json.loads((selection / "selection.json").read_text())
    (selection / "selection.json").write_text(json.dumps({**manifest, "pool_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="audited pool release"):
        helper.build("example_user", tmp_path / "x", "train", "s", "t", selection_dir=selection)
