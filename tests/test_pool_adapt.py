"""Stage 2: every fit starts from the pinned checkpoint, holds out whole prompts, and scores
only what it held out; the comparison uses exactly one fit per fold."""

import json
import shutil

import numpy as np
import pandas as pd
import pytest
from test_pool_pretrain import (  # noqa: F401  (shared tiny-model fixtures)
    CONFIG,
    run,
    save_mistral,
    tiny,
)

from ntl import pool_adapt, pool_adapt_compare, pool_pretrain
from ntl.constants import LABELS
from ntl.data import read_probabilities, write_probabilities
from ntl.smoke import synthetic_frames

UNIFORM = np.full(len(LABELS), 1 / len(LABELS))


def confident(classes: np.ndarray, mass: float) -> np.ndarray:
    return mass * np.eye(len(LABELS))[classes] + (1 - mass) * UNIFORM


def folds_file(official: pd.DataFrame, path, **splits) -> pd.DataFrame:
    """A folds file whose splits assign each prompt to `prompt number % folds`."""
    number = official["prompt_id"].map({prompt: index for index, prompt in enumerate(sorted(set(official["prompt_id"])))})
    frame = pd.DataFrame({"id": official["id"], **{split: number % count for split, count in splits.items()}})
    frame.sample(frac=1, random_state=1).to_csv(path, index=False)
    return pool_adapt.read_folds(path, official)


def test_folds_hold_out_whole_prompts_and_partitions_cover_every_row(tmp_path):
    official, _ = synthetic_frames(n_prompts=6)
    folds = folds_file(official, tmp_path / "folds.csv", prompts=3, topics=2)
    assert folds["id"].tolist() == official["id"].tolist()
    assert pool_adapt.partition_names(folds) == [
        "prompts-fold0", "prompts-fold1", "prompts-fold2", "topics-fold0", "topics-fold1", "all"]
    held_out = np.zeros(len(official), dtype=int)
    for name in ("prompts-fold0", "prompts-fold1", "prompts-fold2"):
        training, held = pool_adapt.partition(folds, name)
        assert not (training & held).any() and (training | held).all()
        assert not set(official["prompt_id"][training]) & set(official["prompt_id"][held])
        held_out += held
    assert (held_out == 1).all()
    training, held = pool_adapt.partition(folds, "all")
    assert training.all() and not held.any()
    for unknown in ("prompts-fold3", "prompts", "id-fold0", "other-fold0"):
        with pytest.raises(ValueError, match="Unknown partition"):
            pool_adapt.partition(folds, unknown)
    # A split by row would train on the prompt of a passage it scores.
    by_row = pd.DataFrame({"id": official["id"], "rows": np.arange(len(official)) % 2})
    by_row.to_csv(tmp_path / "rows.csv", index=False)
    with pytest.raises(ValueError, match="one prompt in two folds"):
        pool_adapt.read_folds(tmp_path / "rows.csv", official)
    by_row.iloc[1:].to_csv(tmp_path / "short.csv", index=False)
    with pytest.raises(ValueError, match="every official passage once"):
        pool_adapt.read_folds(tmp_path / "short.csv", official)
    pd.DataFrame({"id": official["id"], "all": 0}).to_csv(tmp_path / "named.csv", index=False)
    with pytest.raises(ValueError, match="split columns"):
        pool_adapt.read_folds(tmp_path / "named.csv", official)


def test_stage_two_changes_rates_and_step_size_only():
    saved = json.loads(json.dumps(pool_pretrain.asdict(CONFIG)))
    config = pool_adapt.adapt_config(saved)
    assert (config.adapter_learning_rate, config.head_learning_rate, config.step_batches) == (5e-5, 5e-4, 1)
    assert config.adapter_learning_rate == pool_pretrain.PretrainConfig.adapter_learning_rate / 2
    assert config.head_learning_rate == pool_pretrain.PretrainConfig.head_learning_rate / 2
    changed = {key for key, value in pool_pretrain.asdict(config).items() if value != pool_pretrain.asdict(CONFIG)[key]}
    assert changed == set(pool_adapt.CHANGES)
    assert config.readout_layers == CONFIG.readout_layers and pool_adapt.EPOCHS == 2


def test_each_epoch_passes_over_every_row_in_its_own_order():
    lengths = np.random.default_rng(0).integers(5, 60, size=40)
    config = pool_pretrain.PretrainConfig(micro_batch=4, step_batches=1)
    steps = pool_adapt.passes(lengths, config, epochs=2)
    assert steps.shape == (20, 1, 4)
    first, second = steps[:10].ravel(), steps[10:].ravel()
    assert sorted(first) == sorted(second) == list(range(40))
    assert not np.array_equal(first, second)
    assert np.array_equal(steps, pool_adapt.passes(lengths, config, epochs=2))


def test_a_fit_starts_from_the_pinned_checkpoint_whatever_ran_before(tiny, tmp_path):  # noqa: F811
    official = tiny["official"]
    status = run(tiny, tmp_path / "stage1", max_steps=6)
    start = tmp_path / "stage1" / status["checkpoint"]
    start_sha256 = pool_pretrain.sha256_file(start / "model.pt")
    folds = folds_file(official, tmp_path / "folds.csv", prompts=2)
    folds_sha256 = pool_pretrain.sha256_file(tmp_path / "folds.csv")
    names = pool_adapt.partition_names(folds)

    def work(output, partitions):
        return pool_adapt.work(official, folds, folds_sha256, partitions, tiny["model"], start, start_sha256,
                               output, device="cpu")

    assert work(tmp_path / "together", names) == names
    # Every partition is already claimed: another process fits nothing.
    assert work(tmp_path / "together", names) == []
    assert work(tmp_path / "alone", ["prompts-fold1"]) == ["prompts-fold1"]

    ids = official["id"].to_numpy()
    recorded_start = read_probabilities(tmp_path / "stage1" / "official-step000006.parquet", ids.tolist())
    for name in ("prompts-fold0", "prompts-fold1"):
        training, held = pool_adapt.partition(folds, name)
        record = json.loads((tmp_path / "together" / name / "fit.json").read_text())
        assert record["partition"] == name and record["epochs"] == 2 and record["folds_sha256"] == folds_sha256
        assert (record["training_rows"], record["heldout_rows"]) == (training.sum(), held.sum())
        assert record["heldout_ids_sha256"] == pool_pretrain.ids_sha256(ids[held])
        assert record["training_ids_sha256"] == pool_pretrain.ids_sha256(ids[training])
        assert record["start"]["model_sha256"] == start_sha256 and record["start"]["step"] == 6
        assert record["config"]["step_batches"] == 1 and record["changes_from_stage_1"] == pool_adapt.CHANGES
        assert record["total_steps"] == 2 * record["steps_per_epoch"] == 2 * 9
        assert [entry["epoch"] for entry in record["by_epoch"]] == [1, 2]
        assert record["by_epoch"][1]["heldout"]["rows"] == held.sum()
        assert "model_sha256" not in record and not (tmp_path / "together" / name / "model.pt").exists()
        scores = [read_probabilities(tmp_path / "together" / name / f"heldout-epoch{epoch}.parquet", ids[held].tolist())
                  for epoch in (1, 2)]
        # Training moved the scores, a little more after the second pass.
        assert not np.allclose(scores[0], recorded_start[held], atol=1e-6)
        assert not np.allclose(scores[0], scores[1], atol=1e-6)
        log = [json.loads(line) for line in (tmp_path / "together" / name / "log.jsonl").read_text().splitlines()]
        assert log[-1]["step"] == 18 and log[0]["learning_rate_factor"] > 0.5 > 0.02 > log[-1]["learning_rate_factor"]
    # The second fit of a process equals the same fit run first in another process.
    for epoch in (1, 2):
        _, held = pool_adapt.partition(folds, "prompts-fold1")
        together, alone = (read_probabilities(tmp_path / where / "prompts-fold1" / f"heldout-epoch{epoch}.parquet",
                                              ids[held].tolist()) for where in ("together", "alone"))
        assert np.array_equal(together, alone)

    # `all` holds nothing out and saves weights that differ from the start.
    import torch

    record = json.loads((tmp_path / "together" / "all" / "fit.json").read_text())
    assert record["heldout_rows"] == 0 and record["training_rows"] == len(official)
    assert not list((tmp_path / "together" / "all").glob("heldout-*"))
    assert record["model_sha256"] == pool_pretrain.sha256_file(tmp_path / "together" / "all" / "model.pt")
    fitted = torch.load(tmp_path / "together" / "all" / "model.pt", map_location="cpu", weights_only=True)
    began = torch.load(start / "model.pt", map_location="cpu", weights_only=True)
    assert fitted["labels"] == list(LABELS) and set(fitted["state"]) == set(began["state"])
    assert any(not torch.equal(fitted["state"][name], began["state"][name]) for name in began["state"])
    # The starting checkpoint itself is untouched.
    assert pool_pretrain.sha256_file(start / "model.pt") == start_sha256

    # Another checkpoint under the pinned hash, or another training file, is refused.
    other = tmp_path / "other" / start.name
    shutil.copytree(start, other)
    with (other / "model.pt").open("ab") as handle:
        handle.write(b"0")
    with pytest.raises(ValueError, match="not the pinned one"):
        pool_adapt.work(official, folds, folds_sha256, names, tiny["model"], other, start_sha256,
                        tmp_path / "refused", device="cpu")
    with pytest.raises(ValueError, match="another training file"):
        pool_adapt.work(official.assign(text=official["text"] + " changed"), folds, folds_sha256, names,
                        tiny["model"], start, start_sha256, tmp_path / "refused", device="cpu")
    with pytest.raises(ValueError, match="Unknown partition"):
        work(tmp_path / "refused", ["prompts-fold0", "prompts-fold7"])
    assert not (tmp_path / "refused").exists()


def test_stage_two_fits_the_second_backbone_from_its_own_checkpoint(tiny, tmp_path, monkeypatch):  # noqa: F811
    official = tiny["official"]
    model = save_mistral(tmp_path / "mistral")
    status = pool_pretrain.train(official, tiny["pool"], tiny["manifest"], model, tmp_path / "stage1", CONFIG,
                                 device="cpu", max_steps=4)
    start = tmp_path / "stage1" / status["checkpoint"]
    start_sha256 = pool_pretrain.sha256_file(start / "model.pt")
    folds = folds_file(official, tmp_path / "folds.csv", prompts=2)
    folds_sha256 = pool_pretrain.sha256_file(tmp_path / "folds.csv")
    fitted = pool_adapt.work(official, folds, folds_sha256, ["prompts-fold0"], model, start, start_sha256,
                             tmp_path / "fits", device="cpu")
    assert fitted == ["prompts-fold0"]
    record = json.loads((tmp_path / "fits" / "prompts-fold0" / "fit.json").read_text())
    assert [entry["epoch"] for entry in record["by_epoch"]] == [1, 2] and record["skipped_steps"] == 0
    assert record["start"]["model_sha256"] == start_sha256
    _, held = pool_adapt.partition(folds, "prompts-fold0")
    ids = official["id"].to_numpy()[held].tolist()
    scores = [read_probabilities(tmp_path / "fits" / "prompts-fold0" / f"heldout-epoch{epoch}.parquet", ids)
              for epoch in (1, 2)]
    assert np.isfinite(scores[1]).all() and not np.allclose(scores[0], scores[1], atol=1e-6)
    # A snapshot of another revision than the checkpoint's is refused.
    monkeypatch.setattr(pool_pretrain.neural, "validate_snapshot",
                        lambda *_, **__: {"repo_id": "synthetic", "revision": "another"})
    with pytest.raises(ValueError, match="not the revision the checkpoint was trained on"):
        pool_adapt.work(official, folds, folds_sha256, ["prompts-fold1"], model, start, start_sha256,
                        tmp_path / "wrong", device="cpu")


def fake_fit(run_dir, official, folds, folds_sha256, name, scores_by_epoch, **changes):
    """What a fit leaves behind for the comparison, with the given held-out scores."""
    _, held = pool_adapt.partition(folds, name)
    ids = official["id"].to_numpy()[held]
    for epoch, scores in scores_by_epoch.items():
        write_probabilities(ids, scores[held], run_dir / name / f"heldout-epoch{epoch}.parquet")
    record = {"partition": name, "config": {"step_batches": 1}, "changes_from_stage_1": pool_adapt.CHANGES,
              "start": {"model_sha256": "s"}, "model_revision": "r", "epochs": len(scores_by_epoch),
              "train_fingerprint": pool_pretrain.fingerprint_frame(official), "folds_sha256": folds_sha256,
              "heldout_ids_sha256": pool_pretrain.ids_sha256(ids), "training_rows": int((~held).sum()),
              "heldout_rows": int(held.sum()), "train_seconds": 1.0, "skipped_steps": 0,
              "saturated_elements": {}, "by_epoch": [{"epoch": epoch, "mean_objective": 1.0} for epoch in scores_by_epoch],
              **changes}
    (run_dir / name / "fit.json").write_text(json.dumps(record))


def test_the_comparison_takes_one_fit_per_fold_and_mixes_with_weights_from_other_folds(tmp_path):
    official, _ = synthetic_frames(n_prompts=10)
    folds = folds_file(official, tmp_path / "folds.csv", prompts=5)
    folds_sha256 = pool_pretrain.sha256_file(tmp_path / "folds.csv")
    truth = pool_pretrain.targets_of(official)
    wrong = (truth + 1) % len(LABELS)
    rng = np.random.default_rng(0)
    # Epoch 1 is right on 60% of rows and epoch 2 on 80%; the incumbent on half, weakly.
    epoch1 = confident(np.where(rng.random(len(truth)) < 0.6, truth, wrong), 0.9)
    epoch2 = confident(np.where(rng.random(len(truth)) < 0.8, truth, wrong), 0.9)
    first, second = tmp_path / "run-a", tmp_path / "run-b"
    for fold in range(5):
        fake_fit(first if fold < 3 else second, official, folds, folds_sha256, f"prompts-fold{fold}",
                 {1: epoch1, 2: epoch2})
    by_epoch, fits = pool_adapt_compare.collect([first, second], official, folds, folds_sha256, "prompts")
    assert np.array_equal(by_epoch[1], epoch1) and np.array_equal(by_epoch[2], epoch2)
    assert [item["partition"] for item in fits["fits"]] == [f"prompts-fold{fold}" for fold in range(5)]
    assert fits["shared"]["start"] == {"model_sha256": "s"}

    incumbent = confident(np.where(rng.random(len(truth)) < 0.5, truth, (truth + 2) % len(LABELS)), 0.3)
    pool_only = confident(np.where(rng.random(len(truth)) < 0.7, truth, wrong), 0.9)
    report = pool_adapt_compare.compare(official, folds["prompts"].to_numpy(), incumbent, pool_only, by_epoch, 0.5,
                                        samples=200)
    assert set(report["systems"]) == {"incumbent", "pool_only", "submitted", "adapted", "adapted_mix"}
    assert report["systems"]["adapted"] == report["adapted_by_epoch"]["2"]
    assert report["adapted_by_epoch"]["1"]["balanced_accuracy"] < report["adapted_by_epoch"]["2"]["balanced_accuracy"]
    assert set(report["comparisons"]) == {"adapted_minus_pool_only", "adapted_minus_submitted",
                                          "adapted_mix_minus_submitted", "adapted_mix_minus_adapted"}
    assert report["comparisons"]["adapted_minus_pool_only"]["balanced_accuracy_delta"] == pytest.approx(
        report["systems"]["adapted"]["balanced_accuracy"] - report["systems"]["pool_only"]["balanced_accuracy"])
    assert len(report["adapted_mix_weight_by_fold"]) == 5
    assert report["adapted_mix_by_weight_all_rows"]["0.0"] == report["systems"]["incumbent"]["balanced_accuracy"]
    assert report["adapted_mix_by_weight_all_rows"]["1.0"] == report["systems"]["adapted"]["balanced_accuracy"]
    # The submitted system is the incumbent and the pool-only adapters at the frozen weight.
    expected = pool_pretrain.official_metrics(truth, 0.5 * incumbent + 0.5 * pool_only)["balanced_accuracy"]
    assert report["systems"]["submitted"]["balanced_accuracy"] == pytest.approx(expected)

    # A fold fitted twice, a missing fold, other folds or another recipe are all refused.
    with pytest.raises(ValueError, match="one complete fit of prompts-fold0; found 2"):
        fake_fit(second, official, folds, folds_sha256, "prompts-fold0", {1: epoch1, 2: epoch2})
        pool_adapt_compare.collect([first, second], official, folds, folds_sha256, "prompts")
    shutil.rmtree(second / "prompts-fold0")
    with pytest.raises(ValueError, match="one complete fit of prompts-fold3; found 0"):
        pool_adapt_compare.collect([first], official, folds, folds_sha256, "prompts")
    with pytest.raises(ValueError, match="other folds or passages"):
        pool_adapt_compare.collect([first, second], official, folds, "another-file", "prompts")
    fake_fit(second, official, folds, folds_sha256, "prompts-fold4", {1: epoch1, 2: epoch2}, start={"model_sha256": "t"})
    with pytest.raises(ValueError, match="another recipe or starting checkpoint"):
        pool_adapt_compare.collect([first, second], official, folds, folds_sha256, "prompts")
    fake_fit(second, official, folds, folds_sha256, "prompts-fold4", {1: epoch1})
    with pytest.raises(ValueError, match="another recipe|no out-of-fold score"):
        pool_adapt_compare.collect([first, second], official, folds, folds_sha256, "prompts")


def test_the_folds_command_writes_each_plan_as_one_split(tmp_path, capsys):
    official, _ = synthetic_frames(n_prompts=4)
    official.to_csv(tmp_path / "train.csv", index=False)
    number = official["prompt_id"].map({prompt: index for index, prompt in enumerate(sorted(set(official["prompt_id"])))})
    plan = pd.DataFrame({"id": official["id"], "prompt_id": official["prompt_id"], "outer_fold": number % 2})
    plan.sample(frac=1, random_state=2).to_csv(tmp_path / "plan.csv", index=False)
    plan.assign(outer_fold=number // 2).to_csv(tmp_path / "coarse.csv", index=False)
    arguments = ["folds", "--train", str(tmp_path / "train.csv"), "--plan", f"prompts={tmp_path / 'plan.csv'}",
                 f"coarse={tmp_path / 'coarse.csv'}", "--output", str(tmp_path / "out" / "folds.csv")]
    assert pool_adapt.main(arguments) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["partitions"] == ["prompts-fold0", "prompts-fold1", "coarse-fold0", "coarse-fold1", "all"]
    assert printed["folds_sha256"] == pool_pretrain.sha256_file(tmp_path / "out" / "folds.csv")
    written = pd.read_csv(tmp_path / "out" / "folds.csv", dtype={"id": str})
    assert written["id"].tolist() == sorted(official["id"]) and list(written.columns) == ["id", "prompts", "coarse"]
    folds = pool_adapt.read_folds(tmp_path / "out" / "folds.csv", official)
    assert folds["prompts"].tolist() == (number % 2).tolist() and folds["coarse"].tolist() == (number // 2).tolist()
    with pytest.raises(ValueError, match="written once"):
        pool_adapt.main(arguments)
    plan.assign(prompt_id="other").to_csv(tmp_path / "wrong.csv", index=False)
    with pytest.raises(ValueError, match="other passages or prompts"):
        pool_adapt.main(["folds", "--train", str(tmp_path / "train.csv"), "--plan", f"prompts={tmp_path / 'wrong.csv'}",
                         "--output", str(tmp_path / "wrong-folds.csv")])
