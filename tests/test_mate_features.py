"""A member's features are what its classification layer reads: the layer applied to them
gives the member's own scores, whatever the batches."""

import json

import numpy as np
import pandas as pd
import pytest
from test_pool_pretrain import run, tiny  # noqa: F401  (shared tiny-Qwen fixture)

from ntl import mate_features, neural, pool_submit
from ntl.constants import LABELS
from ntl.data import read_probabilities

KERNEL = "example_user/pool-pretrain-b/1"


def test_the_features_give_the_members_own_scores_and_are_saved_in_the_passages_order(tiny, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(neural, "MODEL_REVISION", "synthetic")
    official = tiny["official"]
    status = run(tiny, tmp_path / "run", max_steps=6)
    directory = tmp_path / "run" / status["checkpoint"]
    record = pool_submit.checkpoint_record(directory, KERNEL)
    recorded = read_probabilities(tmp_path / "run" / "official-step000006.parquet", official["id"].tolist())
    frame = official[["id", "text"]].iloc[::-1].reset_index(drop=True)          # another order, other batches
    (tmp_path / "record.json").write_text(json.dumps(record))
    frame.to_csv(tmp_path / "passages.csv", index=False)
    assert mate_features.main(["--input", str(tmp_path / "passages.csv"), "--model-path", str(tiny["model"]),
                               "--checkpoint", str(directory), "--record", str(tmp_path / "record.json"),
                               "--output", str(tmp_path / "member.npz"), "--device", "cpu"]) == 0
    archive = np.load(tmp_path / "member.npz", allow_pickle=False)
    metadata = json.loads(str(archive["metadata"]))
    assert archive["ids"].tolist() == frame["id"].tolist() and archive["features"].dtype == np.float16
    assert archive["features"].shape == (len(frame), metadata["width"])
    assert metadata["width"] % len(metadata["readout_layers"]) == 0 and metadata["rows"] == len(frame)
    assert metadata["checkpoint"]["model_sha256"] == record["model_sha256"] and metadata["labels"] == list(LABELS)
    saved = json.loads((tmp_path / "member.json").read_text())
    assert saved["file_sha256"] == pool_submit.sha256_file(tmp_path / "member.npz")
    # The same passages as the run scored: the same probabilities, in this file's order.
    assert np.allclose(archive["probabilities"], recorded[::-1], atol=1e-5)
    # The member's last layer on the saved features gives those scores, up to float16 rounding.
    trainer = pool_submit.load_checkpoint(tiny["model"], directory, record, "cpu")
    weight = trainer.module.linear.weight.detach().float().numpy()
    bias = trainer.module.linear.bias.detach().float().numpy()
    trainer.close()
    logits = archive["features"].astype(np.float64) @ weight.T.astype(np.float64) + bias
    again = np.exp(logits - logits.max(axis=1, keepdims=True))
    again /= again.sum(axis=1, keepdims=True)
    assert np.abs(again - archive["probabilities"]).max() < 0.02
    assert (again.argmax(axis=1) == archive["probabilities"].argmax(axis=1)).mean() > 0.95
    with pytest.raises(ValueError, match="already exists"):
        mate_features.extract(frame, tiny["model"], directory, record, tmp_path / "member.npz", "cpu")
    # Several files are read one after the other, and an id may recur in another file: a test
    # passage is told from an official one by its place.
    frame.iloc[:3].to_csv(tmp_path / "few.csv", index=False)
    assert mate_features.main(["--input", str(tmp_path / "passages.csv"), str(tmp_path / "few.csv"),
                               "--model-path", str(tiny["model"]), "--checkpoint", str(directory),
                               "--record", str(tmp_path / "record.json"), "--output", str(tmp_path / "both.npz"),
                               "--device", "cpu"]) == 0
    both = np.load(tmp_path / "both.npz", allow_pickle=False)
    assert both["ids"].tolist() == frame["id"].tolist() + frame["id"].tolist()[:3]
    assert np.abs(both["probabilities"][-3:] - archive["probabilities"][:3]).max() < 1e-4
    pd.concat([frame, frame]).to_csv(tmp_path / "twice.csv", index=False)
    with pytest.raises(ValueError, match="distinct ids"):
        mate_features.main(["--input", str(tmp_path / "twice.csv"), "--model-path", str(tiny["model"]),
                            "--checkpoint", str(directory), "--record", str(tmp_path / "record.json"),
                            "--output", str(tmp_path / "twice.npz"), "--device", "cpu"])
