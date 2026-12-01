"""The second member enters the submitted system through one number, `u`, which each fold
takes from the other folds; the rule compares the result with the system at `u = 0`."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest
from test_glm_likelihood import official_frame, system_scores, tables

from ntl import glm_likelihood as gl
from ntl import pool_adapt
from ntl import second_member as sm
from ntl.constants import LABELS
from ntl.data import fingerprint_frame, write_probabilities
from ntl.pool_pretrain import ids_sha256, targets_of

UNIFORM = np.full(len(LABELS), 1 / len(LABELS))
STAGE = {"weight": 0.75, "glm_weight": 1.0, "select": gl.SELECT, "cover": 0.5}


def member(truth: np.ndarray, right: np.ndarray, shift: int) -> np.ndarray:
    """A member that is surer when it is right (0.9) than when it names another class (0.5)."""
    named = np.where(right, truth, (truth + shift) % len(LABELS))
    mass = np.where(right, 0.9, 0.5)[:, None]
    return mass * np.eye(len(LABELS))[named] + (1 - mass) * UNIFORM


def setting(seed: int = 0):
    official, rng = official_frame(), np.random.default_rng(seed)
    truth = targets_of(official)
    folds = official["prompt_id"].str[1:].astype(int).to_numpy() % 5
    first = member(truth, rng.random(len(truth)) < 0.6, 1)
    second = member(truth, rng.random(len(truth)) < 0.6, 2)
    return official, truth, folds, first, second


def test_at_u_zero_the_candidate_is_the_submitted_system_whatever_the_second_member_says():
    official, truth, folds, first, second = setting()
    rng = np.random.default_rng(1)
    incumbent, glm_member = system_scores(official, rng), np.log(system_scores(official, rng))
    system = 0.25 * incumbent + 0.75 * first
    expected = gl.blended(system, glm_member, 1.0, gl.selected(system, folds, gl.SELECT, 0.5))
    for other in (second, first, np.tile(UNIFORM, (len(truth), 1))):
        assert np.array_equal(sm.candidate_scores(incumbent, first, other, 0.0, folds, glm_member, **STAGE), expected)
    # At u = 1 the first member is out of the mix, and the GLM stage reads the new mix.
    system = 0.25 * incumbent + 0.75 * second
    expected = gl.blended(system, glm_member, 1.0, gl.selected(system, folds, gl.SELECT, 0.5))
    assert np.array_equal(sm.candidate_scores(incumbent, first, second, 1.0, folds, glm_member, **STAGE), expected)


def test_a_fold_takes_u_from_the_other_folds_and_ties_keep_the_smaller():
    _, truth, folds, _, _ = setting()
    eye, wrong = np.eye(len(LABELS)), (truth + 1) % len(LABELS)
    half = eye[np.where(np.arange(len(truth)) % 2 == 0, truth, wrong)]
    # Right everywhere but in fold 0: the other folds recommend it to fold 0, where it is wrong.
    elsewhere = eye[np.where(folds == 0, wrong, truth)]
    scores, chosen = sm.cross_fitted(truth, {0.0: half, 1.0: elsewhere}, folds)
    assert chosen == [1.0] * 5 and np.array_equal(scores, elsewhere)
    assert (scores[folds == 0].argmax(axis=1) == truth[folds == 0]).mean() == 0.0
    # Right in fold 0 only: fold 0 would want it, and the other folds decide against it.
    only_there = eye[np.where(folds == 0, truth, wrong)]
    scores, chosen = sm.cross_fitted(truth, {0.0: half, 1.0: only_there}, folds)
    assert chosen[0] == 0.0 and np.array_equal(scores[folds == 0], half[folds == 0])
    assert sm.cross_fitted(truth, {0.0: half, 0.5: half.copy(), 1.0: half.copy()}, folds)[1] == [0.0] * 5


def test_a_member_that_errs_elsewhere_raises_the_candidate_and_a_copy_changes_nothing():
    official, truth, folds, first, second = setting()
    incumbent = np.tile(UNIFORM, (len(truth), 1))
    silent = np.full((len(truth), len(LABELS)), -np.log(len(LABELS)))
    report = sm.compare(official, folds, incumbent, first, {1: first, 2: second}, silent, samples=200, **STAGE)
    change = report["comparisons"]["candidate_minus_reference"]
    assert set(report["comparisons"]) == {"candidate_minus_reference", "second_minus_first", "members_minus_first"}
    assert set(report["u_by_fold"]) <= {0.25, 0.5, 0.75} and len(report["u_by_fold"]) == 5
    assert change["balanced_accuracy_delta"] > 0.1 and change["delta_95_interval"][0] > 0
    assert report["systems"]["second"] == report["second_by_epoch"]["2"]
    assert report["second_by_epoch"]["1"] == report["systems"]["first"]
    # With an incumbent and a GLM member that say nothing, the system is the members' mix.
    assert report["candidate_by_u_all_rows"] == report["members_by_u_all_rows"]
    assert report["candidate_by_u_all_rows"]["0.0"] == report["systems"]["reference"]["balanced_accuracy"]
    assert report["members_by_u_all_rows"]["1.0"] == report["systems"]["second"]["balanced_accuracy"]
    agree = report["members_agree"]
    assert agree["only_first_right"] + agree["only_second_right"] + agree["both_wrong"] < 1
    assert agree["same_top_label"] == pytest.approx(np.mean(first.argmax(axis=1) == second.argmax(axis=1)))
    # The first member again: every u gives the same labels, so each fold keeps u = 0.
    report = sm.compare(official, folds, incumbent, first, {2: first.copy()}, silent, samples=200, **STAGE)
    assert report["u_by_fold"] == [0.0] * 5 and report["members_agree"]["same_top_label"] == 1.0
    assert report["comparisons"]["candidate_minus_reference"]["balanced_accuracy_delta"] == 0.0
    assert report["systems"]["candidate"] == report["systems"]["reference"]


def split_report(split, delta, low, high, **changes):
    return {"split": split, "second_start": {"model_sha256": "second"}, "glm_recipe_sha256": "g",
            "mix_recipe_sha256": "m", "u_grid": list(sm.U_GRID), "u_by_fold": [0.5] * 5,
            "systems": {"reference": {"balanced_accuracy": 0.66}, "candidate": {"balanced_accuracy": 0.66 + delta}},
            "comparisons": {"candidate_minus_reference": {"balanced_accuracy_delta": delta,
                                                          "delta_95_interval": [low, high]}}, **changes}


@pytest.mark.parametrize("prompts, topics, met", [
    ((0.012, 0.002, 0.022), (0.003, -0.004, 0.010), True),    # clear on one split, above on the other
    ((0.005, 0.001, 0.009), (0.001, -0.006, 0.008), True),    # exactly half a point counts
    ((0.012, 0.002, 0.022), (-0.001, -0.008, 0.006), False),  # below the reference on one split
    ((0.012, 0.002, 0.022), (0.0, -0.007, 0.007), False),     # level is not above
    ((0.004, 0.001, 0.007), (0.003, 0.0005, 0.006), False),   # above on both, half a point on neither
    ((0.012, 0.0, 0.025), (0.006, -0.001, 0.012), False),     # the interval must lie above zero
])
def test_the_rule_needs_every_split_above_and_one_of_them_clearly(prompts, topics, met):
    decision = sm.decide([split_report("prompts", *prompts), split_report("topics8", *topics)])
    assert decision["met"] is met and set(decision["by_split"]) == {"prompts", "topics8"}
    assert decision["met"] == (decision["above_on_every_split"] and decision["clear_on_one_split"])
    assert decision["by_split"]["prompts"]["candidate"] == pytest.approx(0.66 + prompts[0])


def test_the_rule_is_applied_to_one_candidate_on_two_splits():
    with pytest.raises(ValueError, match="two or more splits"):
        sm.decide([split_report("prompts", 0.01, 0.002, 0.02)])
    with pytest.raises(ValueError, match="two or more splits"):
        sm.decide([split_report("prompts", 0.01, 0.002, 0.02), split_report("prompts", 0.01, 0.002, 0.02)])
    with pytest.raises(ValueError, match="differ in second_start"):
        sm.decide([split_report("prompts", 0.01, 0.002, 0.02),
                   split_report("topics8", 0.01, 0.002, 0.02, second_start={"model_sha256": "another"})])


def write_fits(run_dir, official, folds, folds_sha256, scores_by_epoch, **changes):
    """What the second member's stage 2 leaves behind for each fold of `prompts`."""
    ids = official["id"].to_numpy()
    for fold in sorted(set(folds["prompts"])):
        name = f"prompts-fold{fold}"
        _, held = pool_adapt.partition(folds, name)
        for epoch, scores in scores_by_epoch.items():
            write_probabilities(ids[held], scores[held], run_dir / name / f"heldout-epoch{epoch}.parquet")
        record = {"partition": name, "config": {"rank": 16}, "changes_from_stage_1": pool_adapt.CHANGES,
                  "start": {"model_sha256": "second", "pool_sha256": "pool", "selected_ids_sha256": "chosen"},
                  "model_revision": "mistral", "epochs": len(scores_by_epoch),
                  "train_fingerprint": fingerprint_frame(official), "folds_sha256": folds_sha256,
                  "heldout_ids_sha256": ids_sha256(ids[held]), "training_rows": int((~held).sum()),
                  "heldout_rows": int(held.sum()), "train_seconds": 1.0, "skipped_steps": 0, "saturated_elements": {},
                  "by_epoch": [{"epoch": epoch, "mean_objective": 1.0} for epoch in scores_by_epoch], **changes}
        (run_dir / name / "fit.json").write_text(json.dumps(record))


def test_the_command_checks_both_members_and_writes_the_report(tmp_path, capsys):
    official, truth, fold_of, first, second = setting(7)
    rng = np.random.default_rng(7)
    official.to_csv(tmp_path / "train.csv", index=False)
    ids = official["id"].to_numpy()
    pd.DataFrame({"id": ids, "prompts": fold_of}).to_csv(tmp_path / "folds.csv", index=False)
    folds = pool_adapt.read_folds(tmp_path / "folds.csv", official)
    incumbent = system_scores(official, rng)
    np.savez(tmp_path / "reference.npz", ids=ids.astype(str), probabilities=incumbent)
    (tmp_path / "reference.json").write_text("{}")
    write_probabilities(ids, first, tmp_path / "first.parquet")

    def sha(name):
        return hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()

    system = 0.25 * incumbent + 0.75 * first
    shared = {"config": {"rank": 16}, "changes_from_stage_1": pool_adapt.CHANGES, "epochs": 2,
              "start": {"model_sha256": "first", "pool_sha256": "pool", "selected_ids_sha256": "chosen"},
              "model_revision": "qwen", "train_fingerprint": fingerprint_frame(official), "folds_sha256": sha("folds.csv")}
    recorded = {"split": "prompts", "folds_sha256": sha("folds.csv"), "reference_sha256": sha("reference.json"),
                "adapted_scores_sha256": {"2": sha("first.parquet")}, "fits": {"shared": shared},
                "adapted_mix_by_weight_all_rows": {"0.75": float(np.mean(
                    [(system.argmax(axis=1) == truth)[truth == index].mean() for index in range(len(LABELS))]))}}
    (tmp_path / "stage2.json").write_text(json.dumps(recorded))
    (tmp_path / "mix.json").write_text(json.dumps(
        {"weight": 0.75, "checkpoint": {"epochs": 2, "folds_sha256": sha("folds.csv")}}))
    made = tables(official, rng)
    for model in gl.MODELS:
        made[model].to_csv(tmp_path / f"{model}.csv", index=False)
    system_arguments = ["--train", str(tmp_path / "train.csv"), "--folds", str(tmp_path / "folds.csv"),
                        "--split", "prompts", "--reference", str(tmp_path / "reference.json"),
                        "--stage-2-comparison", str(tmp_path / "stage2.json"), "--mix-recipe", str(tmp_path / "mix.json"),
                        "--flash", str(tmp_path / "flash.csv"), "--glm53", str(tmp_path / "glm53.csv")]
    assert gl.main([*system_arguments, "--adapted-scores", str(tmp_path / "first.parquet"),
                    "--output-dir", str(tmp_path / "glm")]) == 0
    glm = json.loads((tmp_path / "glm" / "comparison-prompts.json").read_text())
    (tmp_path / "glm-recipe.json").write_text(json.dumps(
        {"kind": "glm-likelihood-recipe", "weight": 1.0, "select": list(gl.SELECT), "cover": 0.5, "member": {"c": 0.05}}))
    (tmp_path / "progress.json").write_text(json.dumps(
        {"files": {"model.pt": "second"}, "identity": {"model_revision": "mistral"}}))
    write_fits(tmp_path / "run", official, folds, sha("folds.csv"), {1: first, 2: second})
    arguments = ["compare", *system_arguments, "--first-scores", str(tmp_path / "first.parquet"),
                 "--second-runs", str(tmp_path / "run"), "--second-start", str(tmp_path / "progress.json"),
                 "--glm-recipe", str(tmp_path / "glm-recipe.json"),
                 "--glm-comparison", str(tmp_path / "glm" / "comparison-prompts.json"),
                 "--output-dir", str(tmp_path / "out")]
    assert sm.main(arguments) == 0
    report = json.loads((tmp_path / "out" / "comparison-prompts.json").read_text())
    # The reference is the submitted system: the score its own comparison recorded at that weight.
    assert report["systems"]["reference"]["balanced_accuracy"] == glm["candidate_by_weight_all_rows"]["1.0"]
    assert report["systems"]["candidate"]["balanced_accuracy"] > report["systems"]["reference"]["balanced_accuracy"]
    assert report["second_start"]["model_sha256"] == "second" and report["first_start"]["model_sha256"] == "first"
    assert report["second_model_revision"] == "mistral" and report["split"] == "prompts"
    assert report["second_scores_sha256"]["2"] == hashlib.sha256(
        (tmp_path / "out" / "second-prompts-epoch2.parquet").read_bytes()).hexdigest()
    assert report["glm_recipe_sha256"] == sha("glm-recipe.json") and report["glm_weight"] == 1.0

    # The rule over two reports of this candidate, from the command.
    other = dict(report, split="topics8")
    (tmp_path / "out" / "comparison-topics8.json").write_text(json.dumps(other))
    capsys.readouterr()
    assert sm.main(["decide", "--comparisons", str(tmp_path / "out" / "comparison-prompts.json"),
                    str(tmp_path / "out" / "comparison-topics8.json"), "--output", str(tmp_path / "decision.json")]) == 0
    decision = json.loads((tmp_path / "decision.json").read_text())
    assert decision == json.loads(capsys.readouterr().out) and decision["met"] is True
    assert decision["by_split"]["prompts"]["u_by_fold"] == report["u_by_fold"]

    # A stage 2 from another checkpoint than the named one, or the first member's own, is refused.
    (tmp_path / "progress.json").write_text(json.dumps(
        {"files": {"model.pt": "third"}, "identity": {"model_revision": "mistral"}}))
    with pytest.raises(ValueError, match="did not start from the named checkpoint"):
        sm.main(arguments)
    (tmp_path / "progress.json").write_text(json.dumps(
        {"files": {"model.pt": "first"}, "identity": {"model_revision": "mistral"}}))
    write_fits(tmp_path / "run", official, folds, sha("folds.csv"), {1: first, 2: second},
               start={"model_sha256": "first", "pool_sha256": "pool", "selected_ids_sha256": "chosen"})
    with pytest.raises(ValueError, match="is the first one"):
        sm.main(arguments)
    # So are another stage-2 recipe and adapters pretrained on other pool passages.
    write_fits(tmp_path / "run", official, folds, sha("folds.csv"), {1: first, 2: second}, config={"rank": 8})
    with pytest.raises(ValueError, match="another recipe"):
        sm.main(arguments)
    write_fits(tmp_path / "run", official, folds, sha("folds.csv"), {1: first, 2: second},
               start={"model_sha256": "second", "pool_sha256": "another", "selected_ids_sha256": "chosen"})
    with pytest.raises(ValueError, match="different pool passages"):
        sm.main(arguments)
    # And feature tables other than the ones the GLM stage was compared on.
    write_fits(tmp_path / "run", official, folds, sha("folds.csv"), {1: first, 2: second})
    (tmp_path / "progress.json").write_text(json.dumps(
        {"files": {"model.pt": "second"}, "identity": {"model_revision": "mistral"}}))
    tables(official, rng)["flash"].to_csv(tmp_path / "flash.csv", index=False)
    with pytest.raises(ValueError, match="not the submitted system's"):
        sm.main(arguments)
