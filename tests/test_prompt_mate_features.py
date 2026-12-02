"""The notebook that extracts the distractors' features is private and offline, takes the
passages from the audited pool by id, and checks their text before it runs the model."""

import ast
import base64
import hashlib
import importlib.util
import json
import zlib
from pathlib import Path

import nbformat
import pandas as pd
import pytest

from ntl import pool_pretrain

SPEC = importlib.util.spec_from_file_location(
    "ntl_prepare_prompt_mate_features",
    Path(__file__).resolve().parents[1] / "scripts" / "prepare_prompt_mate_features.py")
helper = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(helper)


def selection(directory, rows=6, **changes):
    """What `ntl.prompt_mates distractors` leaves behind: the passages and their manifest."""
    frame = pd.DataFrame({"id": [f"ntlop_{index:06d}" for index in range(rows)],
                          "text": [f'passage {index}, with a comma and a "quote"\nand a second line' for index in range(rows)],
                          "model": "glm-5.3", "prompt_canon": [f"q{index // 2}" for index in range(rows)]})
    path = directory / "distractors.csv"
    frame.to_csv(path, index=False)
    manifest = {"pool_sha256": pool_pretrain.POOL_SHA256, "rows": rows, "ids_sha256": "ids",
                "file_sha256": pool_pretrain.sha256_file(path), **changes}
    path.with_suffix(".json").write_text(json.dumps(manifest))
    return path, frame


def code(directory):
    notebook = nbformat.read(directory / "main.ipynb", as_version=4)
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type == "code":
            ast.parse(cell.source, filename=f"cell{index}")
    return "\n".join(cell.source for cell in notebook.cells if cell.cell_type == "code")


def test_the_notebook_is_private_offline_and_pins_the_pool_and_the_passages(tmp_path):
    path, frame = selection(tmp_path)
    result = helper.build("example_user", tmp_path / "bundle", path)
    assert result["kernel_id"] == "example_user/" + helper.DEFAULT_SLUG
    metadata = json.loads((tmp_path / "bundle" / "kernel-metadata.json").read_text())
    assert metadata["is_private"] and metadata["enable_gpu"] and metadata["enable_internet"] is False
    assert metadata["dataset_sources"] == [] and len(metadata["kernel_sources"]) == 3
    assert metadata["kernel_sources"][2].startswith("daichongwei06/name-that-llm-open-pool-v17-input/")
    manifest = json.loads((tmp_path / "bundle" / "bundle-manifest.json").read_text())
    assert manifest["submitted"] is False and manifest["distractors"] == 6 and manifest["official_again"] == 16
    assert manifest["distractor_ids_sha256"] == "ids" and manifest["pool_sha256"] == pool_pretrain.POOL_SHA256
    source = code(tmp_path / "bundle")
    assert f"POOL_SHA256 = {pool_pretrain.POOL_SHA256!r}" in source and "not the audited release" in source
    # The ids are compressed; the texts are not embedded and are checked by one hash.
    packed = ast.literal_eval(source.split("IDS_ZLIB_BASE64 = ", 1)[1].split("\n", 1)[0])
    assert json.loads(zlib.decompress(base64.b64decode(packed))) == frame["id"].tolist()
    assert "ntlop_000001" not in source and "second line" not in source
    content = chr(30).join(one + chr(31) + text for one, text in zip(frame["id"], frame["text"]))
    assert f"CONTENT_SHA256 = {hashlib.sha256(content.encode()).hexdigest()!r}" in source
    assert "The passages are not the selected ones" in source and "size += size % 2" in source
    assert '"ntl.ensemble", "extract"' in source and 'extract("official-again", 0)' in source
    # Only the modules the extraction imports are embedded.
    embedded = json.loads(ast.literal_eval(source.split("SOURCE_JSON = ", 1)[1].split("\n", 1)[0]))
    assert "ntl/ensemble.py" in embedded and "ntl/neural.py" in embedded
    assert not {"ntl/prompt_mates.py", "ntl/pool_pretrain.py", "ntl/glm_likelihood.py"} & set(embedded)


def test_the_builder_refuses_passages_that_are_not_the_selected_ones(tmp_path):
    path, frame = selection(tmp_path)
    frame.iloc[::-1].to_csv(path, index=False)                      # changed after the manifest was written
    with pytest.raises(ValueError, match="not the selected ones"):
        helper.build("example_user", tmp_path / "bundle", path)
    path, _ = selection(tmp_path, pool_sha256="another release")
    with pytest.raises(ValueError, match="not the selected ones"):
        helper.build("example_user", tmp_path / "bundle", path)
    path, _ = selection(tmp_path, rows=5)                           # a half would break a batch of two
    with pytest.raises(ValueError, match="even number"):
        helper.build("example_user", tmp_path / "bundle", path)


def member_records():
    """What pins the two members' stage-1 checkpoints: the default backbone, then the other."""
    from ntl import neural

    revisions = [neural.BACKBONES[name]["revision"] for name in ("Qwen/Qwen3-8B-Base", "mistralai/Mistral-7B-v0.3")]
    return [{"kernel": f"example_user/pool-pretrain-{index}/1", "name": f"checkpoint-00000{index}", "step": index,
             "model_sha256": str(index) * 64, "config": {"eval_batch": 32}, "model_revision": revision,
             "pool_sha256": pool_pretrain.POOL_SHA256} for index, revision in enumerate(revisions, start=1)]


def test_the_members_notebook_pins_both_checkpoints_and_scores_official_passages_first(tmp_path):
    path, frame = selection(tmp_path, rows=5)                       # one pass: no halves to keep even
    records = member_records()
    result = helper.build_members("example_user", tmp_path / "bundle", path, records)
    assert result["kernel_id"] == "example_user/" + helper.MEMBERS_SLUG
    metadata = json.loads((tmp_path / "bundle" / "kernel-metadata.json").read_text())
    assert metadata["is_private"] and metadata["enable_gpu"] and metadata["enable_internet"] is False
    assert metadata["kernel_sources"][-2:] == [record["kernel"] for record in records]
    assert len(metadata["kernel_sources"]) == 6 and metadata["dataset_sources"] == []
    manifest = json.loads((tmp_path / "bundle" / "bundle-manifest.json").read_text())
    assert [entry["model_sha256"] for entry in manifest["checkpoints"]] == ["1" * 64, "2" * 64]
    source = code(tmp_path / "bundle")
    assert json.loads(ast.literal_eval(source.split("RECORDS_JSON = ", 1)[1].split("\n", 1)[0])) == records
    assert "holds the pinned weights" in source and "MEMBER_MODELS = [MODEL_DIR, SECOND_MODEL_DIR]" in source
    assert source.count("SECOND_MODEL_DIR = None") == 1 and "mistralai/Mistral-7B-v0.3" in source
    assert "pd.concat([official, chosen], ignore_index=True)" in source and '"ntl.mate_features"' in source
    assert "The passages are not the selected ones" in source
    embedded = json.loads(ast.literal_eval(source.split("SOURCE_JSON = ", 1)[1].split("\n", 1)[0]))
    assert {"ntl/mate_features.py", "ntl/pool_submit.py", "ntl/pool_pretrain.py"} <= set(embedded)
    assert not {"ntl/prompt_mates.py", "ntl/glm_likelihood.py"} & set(embedded)
    # The first member is on the default backbone, the second on the other one, both pinned.
    with pytest.raises(ValueError, match="first member and then of the second"):
        helper.build_members("example_user", tmp_path / "bundle", path, records[::-1])
    with pytest.raises(ValueError, match="first member and then of the second"):
        helper.build_members("example_user", tmp_path / "bundle", path, records[:1])
    with pytest.raises(ValueError, match="not pretrained on the audited pool"):
        helper.build_members("example_user", tmp_path / "bundle", path, [records[0], dict(records[1], pool_sha256="x")])
