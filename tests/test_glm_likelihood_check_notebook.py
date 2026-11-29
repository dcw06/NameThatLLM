"""The GLM likelihood check notebook is private and offline, runs only pinned public code, and
writes no submission."""

import ast
import hashlib
import importlib.util
import io
import json
import tarfile
from pathlib import Path

import nbformat
import pandas as pd
import pytest

from ntl.constants import LABELS

SPEC = importlib.util.spec_from_file_location(
    "ntl_prepare_glm_likelihood_check",
    Path(__file__).resolve().parents[1] / "scripts" / "prepare_glm_likelihood_check.py")
helper = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(helper)


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    rows = [{"id": f"{prompt:02d}-{index:02d}", "prompt_id": f"p{prompt}", "text": f"passage {prompt} {index}",
             "model": label} for prompt in range(3) for index, label in enumerate(LABELS)]
    pd.DataFrame(rows).to_csv(tmp_path / "train.csv", index=False)
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name in (*helper.PAYLOAD_FILES, "ll_model.json"):
            data = f"# {name}\n".encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    (tmp_path / "payload.tar.gz").write_bytes(buffer.getvalue())
    monkeypatch.setattr(helper, "PAYLOAD_SHA256", hashlib.sha256(buffer.getvalue()).hexdigest())
    return {"train": tmp_path / "train.csv", "payload": tmp_path / "payload.tar.gz"}


def test_notebook_is_private_offline_and_runs_only_pinned_public_code(inputs, tmp_path):
    helper.build("example_user", tmp_path / "bundle", "glm-check", "GLM check", passages=10, **inputs)
    metadata = json.loads((tmp_path / "bundle" / "kernel-metadata.json").read_text())
    assert metadata["is_private"] and metadata["enable_gpu"] and metadata["enable_internet"] is False
    assert metadata["kernel_sources"] == [helper.BINARY_KERNEL]
    assert metadata["dataset_sources"] == helper.SEGMENT_DATASETS
    manifest = json.loads((tmp_path / "bundle" / "bundle-manifest.json").read_text())
    assert manifest["submitted"] is False and manifest["passages"] == 10
    assert manifest["binary_sha256"] == helper.BINARY_SHA256 and manifest["payload_sha256"] == helper.PAYLOAD_SHA256
    notebook = nbformat.read(tmp_path / "bundle" / "main.ipynb", as_version=4)
    source = "\n".join(cell.source for cell in notebook.cells if cell.cell_type == "code")
    ast.parse(source)
    settings = {node.targets[0].id: ast.literal_eval(node.value) for node in ast.parse(notebook.cells[1].source).body}
    assert len(settings["SAMPLE_IDS"]) == len(set(settings["SAMPLE_IDS"])) == 10
    assert settings["SAMPLE_IDS"] == helper.sample_ids(inputs["train"], 10)
    assert settings["PREFIX"] == helper.SETTINGS["PREFIX"] and settings["MAX_TEXT_TOKENS"] == 160
    assert settings["SEGMENTS"] == {"flash": ["flash_iq3xxs-seg*-of-06-*.gguf", 6],
                                    "glm53": ["glm53_iq3xxs-seg*-of-19-*.gguf", 19]}
    # The binary and the scripts are used only if their hashes are the pinned ones.
    assert "file_sha256(path) == BINARY_SHA256" in source
    assert "assert hashlib.sha256(raw).hexdigest() == PAYLOAD_SHA256" in source
    assert '"--prefix", PREFIX, "--user-template", USER_TEMPLATE' in source
    assert "submission" not in source and "competitions submit" not in source


def test_another_payload_or_sample_size_is_refused(inputs, tmp_path):
    inputs["payload"].write_bytes(b"other bytes")
    with pytest.raises(ValueError, match="not the pinned one"):
        helper.build("example_user", tmp_path / "bundle", "glm-check", "GLM check", passages=10, **inputs)
    with pytest.raises(ValueError, match="between 1 and"):
        helper.sample_ids(inputs["train"], 1000)
