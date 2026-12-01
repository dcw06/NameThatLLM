"""The second member's share is frozen from a comparison whose rule is met, both of its
checkpoints are pinned by hash, and it is scored through the first member's path on its own
backbone."""

import json

import numpy as np
import pandas as pd
import pytest
from test_pool_pretrain import (  # noqa: F401  (shared tiny-model fixtures)
    CONFIG,
    save_mistral,
    tiny,
)

from ntl import pair_submit, pool_adapt, pool_adapt_compare, pool_pretrain, pool_submit
from ntl.constants import LABELS
from ntl.data import fingerprint_frame, read_probabilities, write_probabilities
from ntl.smoke import synthetic_frames

UNIFORM = np.full(len(LABELS), 1 / len(LABELS))
ADAPT_KERNEL, START_KERNEL = "example_user/pool-adapt-2/1", "example_user/pool-pretrain-2-b/2"
GRID = [0.0, 0.25, 0.5, 0.75, 1.0]


def confident(classes: np.ndarray, mass: float) -> np.ndarray:
    return mass * np.eye(len(LABELS))[classes] + (1 - mass) * UNIFORM


def records(official: pd.DataFrame) -> tuple[dict, dict]:
    """A stage-2 fit on every passage and the stage-1 checkpoint it started from."""
    start = {"kernel": START_KERNEL, "name": "checkpoint-000009", "step": 9, "total_steps": 9, "rows_seen": 288,
             "model_sha256": "s" * 64, "config": {"rank": 16}, "config_changes": [], "model_revision": "mistral",
             "pool_sha256": "p" * 64, "selected_ids_sha256": "i" * 64}
    checkpoint = {"kernel": ADAPT_KERNEL, "name": "all", "stage": 2, "model_sha256": "a" * 64,
                  "training_rows": len(official), "config": {"rank": 16}, "changes_from_stage_1": pool_adapt.CHANGES,
                  "start": {"name": "checkpoint-000009", "model_sha256": "s" * 64}, "model_revision": "mistral",
                  "train_fingerprint": fingerprint_frame(official), "folds_sha256": "f" * 64, "epochs": 2}
    return checkpoint, start


def reports(checkpoint: dict, by_u: list[float]) -> tuple[dict, dict]:
    comparison = {"split": "prompts", "u_grid": GRID, "candidate_by_u_all_rows": dict(zip(map(str, GRID), by_u)),
                  "second_fits": {"shared": {key: checkpoint[key] for key in pool_adapt.SHARED}},
                  "systems": {"second": {"balanced_accuracy": 0.61}},
                  "mix_recipe_sha256": "m" * 64, "glm_recipe_sha256": "g" * 64}
    decision = {"min_gain": 0.005, "by_split": {"prompts": {}, "topics8": {}}, "above_on_every_split": True,
                "clear_on_one_split": True, "met": True, "comparisons": {"prompts.json": "c" * 64, "topics8.json": "d" * 64}}
    return comparison, decision


FROZEN = {"comparison_sha256": "c" * 64, "start_scores_sha256": "o" * 64, "mix_recipe_sha256": "m" * 64,
          "glm_recipe_sha256": "g" * 64}


def test_the_share_is_the_best_on_all_rows_and_the_recipe_pins_both_checkpoints():
    official, _ = synthetic_frames(n_prompts=4)
    checkpoint, start = records(official)
    comparison, decision = reports(checkpoint, [0.66, 0.67, 0.67, 0.665, 0.65])
    recipe = json.loads(json.dumps(pair_submit.freeze_recipe(official, checkpoint, start, comparison, decision, **FROZEN)))
    # A quarter and a half tie; the smaller share is kept.
    assert recipe["u"] == 0.25 and recipe["balanced_accuracy_by_u"]["0.5"] == 0.67
    assert recipe["kind"] == pair_submit.RECIPE_KIND and recipe["checkpoint"] == checkpoint
    assert recipe["start"] == {**start, "official_scores_sha256": "o" * 64}
    assert recipe["check"]["kind"] == pool_submit.FITTED_CHECK
    assert recipe["check"]["min_balanced_accuracy"] == pytest.approx(0.71)
    assert (recipe["mix_recipe_sha256"], recipe["glm_recipe_sha256"]) == ("m" * 64, "g" * 64)
    assert recipe["validation"]["decision"]["met"] and recipe["validation"]["split"] == "prompts"
    assert pair_submit._checked(recipe) is recipe

    def frozen(**changes):
        arguments = {"checkpoint": checkpoint, "start": start, "comparison": comparison, "decision": decision}
        options = {**FROZEN, **{key: changes.pop(key) for key in list(changes) if key in FROZEN}}
        arguments.update(changes)
        return pair_submit.freeze_recipe(official, **arguments, **options)

    # Nothing is frozen unless the rule is met for exactly this comparison.
    with pytest.raises(ValueError, match="rule is not met"):
        frozen(decision=dict(decision, met=False))
    with pytest.raises(ValueError, match="rule is not met"):
        frozen(comparison_sha256="e" * 64)
    # The fold fits behind the scores, the start and the two other recipes must all be this system's.
    other_fits = json.loads(json.dumps(comparison))
    other_fits["second_fits"]["shared"]["start"]["model_sha256"] = "t" * 64
    with pytest.raises(ValueError, match="another recipe or starting checkpoint"):
        frozen(comparison=other_fits)
    with pytest.raises(ValueError, match="not the one the fit started from"):
        frozen(start=dict(start, model_sha256="t" * 64))
    with pytest.raises(ValueError, match="not the one the fit started from"):
        frozen(start=dict(start, model_revision="qwen"))
    with pytest.raises(ValueError, match="another mix recipe or another GLM"):
        frozen(glm_recipe_sha256="h" * 64)
    with pytest.raises(ValueError, match="every official passage of this training file"):
        frozen(checkpoint=dict(checkpoint, train_fingerprint="other"))
    with pytest.raises(ValueError, match="every official passage of this training file"):
        frozen(checkpoint={key: value for key, value in checkpoint.items() if key != "stage"})
    # A comparison in which no share beats the first member alone freezes nothing.
    flat, _ = reports(checkpoint, [0.67, 0.67, 0.66, 0.65, 0.64])
    with pytest.raises(ValueError, match="no share"):
        frozen(comparison=flat)
    for broken in (dict(recipe, kind="pool-mix-recipe"), dict(recipe, u=0.0), dict(recipe, labels=list(LABELS[::-1])),
                   dict(recipe, check={"kind": "other"}), dict(recipe, start=start),
                   dict(recipe, checkpoint={"name": "all"})):
        with pytest.raises(ValueError, match="Unsupported pool pair recipe"):
            pair_submit._checked(broken)


def test_the_two_members_are_combined_at_the_frozen_share():
    official, _ = synthetic_frames(n_prompts=4)
    checkpoint, start = records(official)
    recipe = pair_submit.freeze_recipe(official, checkpoint, start, *reports(checkpoint, [0.66, 0.67, 0.66, 0.65, 0.64]),
                                       **FROZEN)
    first, second = confident(np.array([0, 1, 2, 3]), 0.5), confident(np.array([0, 5, 6, 3]), 0.9)
    combined, profile = pair_submit.combine(first, second, recipe)
    assert np.allclose(combined, 0.75 * first + 0.25 * second) and np.allclose(combined.sum(axis=1), 1.0)
    # 0.75 * 0.5 on the first member's class against 0.25 * 0.9 on the second's: the first keeps its label.
    assert combined.argmax(axis=1).tolist() == [0, 1, 2, 3]
    assert profile == {"rows": 4, "u": 0.25, "same_top_label": 0.5, "changed_from_first": 0, "changed_from_second": 2}
    # At a share of three quarters the second member's surer labels win.
    assert pair_submit.combine(first, second, dict(recipe, u=0.75))[0].argmax(axis=1).tolist() == [0, 5, 6, 3]
    with pytest.raises(ValueError, match="from both members"):
        pair_submit.combine(first, second[:-1], recipe)


def test_the_commands_pin_score_and_check_the_second_member_on_its_backbone(tiny, tmp_path, capsys):  # noqa: F811
    official = tiny["official"]
    official.to_csv(tmp_path / "train.csv", index=False)
    ids = official["id"].tolist()
    model = save_mistral(tmp_path / "mistral")
    status = pool_pretrain.train(official, tiny["pool"], tiny["manifest"], model, tmp_path / "stage1", CONFIG,
                                 device="cpu", max_steps=4)
    start = tmp_path / "stage1" / status["checkpoint"]
    recorded = tmp_path / "stage1" / "official-step000004.parquet"
    number = official["prompt_id"].map({prompt: index for index, prompt in enumerate(sorted(set(official["prompt_id"])))})
    pd.DataFrame({"id": official["id"], "prompts": number % 2}).to_csv(tmp_path / "folds.csv", index=False)
    folds = pool_adapt.read_folds(tmp_path / "folds.csv", official)
    folds_sha256 = pool_pretrain.sha256_file(tmp_path / "folds.csv")
    pool_adapt.work(official, folds, folds_sha256, pool_adapt.partition_names(folds), model, start,
                    pool_pretrain.sha256_file(start / "model.pt"), tmp_path / "stage2", device="cpu")
    _, fits = pool_adapt_compare.collect([tmp_path / "stage2"], official, folds, folds_sha256, "prompts")
    for name in ("mix.json", "glm.json"):
        (tmp_path / name).write_text(json.dumps({"name": name}))
    comparison = {"split": "prompts", "u_grid": GRID, "second_fits": fits,
                  "candidate_by_u_all_rows": dict(zip(map(str, GRID), [0.66, 0.67, 0.665, 0.66, 0.65])),
                  "systems": {"second": {"balanced_accuracy": 0.3}},
                  "mix_recipe_sha256": pool_pretrain.sha256_file(tmp_path / "mix.json"),
                  "glm_recipe_sha256": pool_pretrain.sha256_file(tmp_path / "glm.json")}
    (tmp_path / "comparison.json").write_text(json.dumps(comparison))
    decision = {"min_gain": 0.005, "by_split": {}, "above_on_every_split": True, "clear_on_one_split": True, "met": True,
                "comparisons": {"comparison.json": pool_pretrain.sha256_file(tmp_path / "comparison.json")}}
    (tmp_path / "decision.json").write_text(json.dumps(decision))
    freeze = ["freeze", "--train", str(tmp_path / "train.csv"), "--checkpoint", str(tmp_path / "stage2" / "all"),
              "--kernel", ADAPT_KERNEL, "--start", str(start), "--start-kernel", START_KERNEL,
              "--start-scores", str(recorded), "--comparison", str(tmp_path / "comparison.json"),
              "--decision", str(tmp_path / "decision.json"), "--mix-recipe", str(tmp_path / "mix.json"),
              "--glm-recipe", str(tmp_path / "glm.json"), "--output", str(tmp_path / "pair.json")]
    assert pair_submit.main(freeze) == 0
    recipe = json.loads((tmp_path / "pair.json").read_text())
    assert recipe["u"] == 0.25 and recipe["checkpoint"]["kernel"] == ADAPT_KERNEL and recipe["checkpoint"]["stage"] == 2
    assert recipe["start"]["kernel"] == START_KERNEL and recipe["start"]["step"] == 4
    assert recipe["start"]["model_sha256"] == recipe["checkpoint"]["start"]["model_sha256"]
    assert recipe["start"]["official_scores_sha256"] == pool_pretrain.sha256_file(recorded)
    assert recipe["check"]["min_balanced_accuracy"] == pytest.approx(0.4)
    with pytest.raises(ValueError, match="must not be overwritten"):
        pair_submit.main(freeze)
    with pytest.raises(ValueError, match="recorded at the stage-1 checkpoint's step"):
        pair_submit.main([*freeze[:-1], str(tmp_path / "again.json"), "--start-scores", str(tmp_path / "folds.csv")])

    # A rehearsal file: copies of official passages in another order, some of them twice.
    sample = official.sample(n=30, replace=True, random_state=4)
    copies = [f"rehearsal-{index:05d}" for index in range(len(sample))]
    pd.DataFrame({"id": copies, "text": sample["text"].to_numpy()}).to_csv(tmp_path / "test.csv", index=False)
    pd.DataFrame({"id": copies, "source_id": sample["id"].to_numpy()}).to_csv(tmp_path / "sources.csv", index=False)
    common = ["--test", str(tmp_path / "test.csv"), "--model-path", str(model), "--recipe", str(tmp_path / "pair.json"),
              "--device", "cpu"]
    assert pair_submit.main(["score", *common, "--checkpoint", str(tmp_path / "stage2" / "all"),
                             "--output", str(tmp_path / "scores" / "second.parquet")]) == 0
    assert pair_submit.main(["score", "--start", *common, "--checkpoint", str(start),
                             "--output", str(tmp_path / "scores" / "second_start.parquet")]) == 0
    second = read_probabilities(tmp_path / "scores" / "second.parquet", copies)
    began = read_probabilities(tmp_path / "scores" / "second_start.parquet", copies)
    assert not np.allclose(second, began, atol=1e-6)
    profile = json.loads((tmp_path / "scores" / "second_profile.json").read_text())
    assert profile["checkpoint"] == "all" and profile["model_sha256"] == recipe["checkpoint"]["model_sha256"]
    assert json.loads((tmp_path / "scores" / "second_start_profile.json").read_text())["checkpoint"] == start.name
    # Each record scores only with its own weights.
    with pytest.raises(ValueError, match="not the one the recipe was frozen for"):
        pair_submit.main(["score", *common, "--checkpoint", str(start), "--output", str(tmp_path / "scores" / "no.parquet")])

    # The stage-1 checkpoint gives the copies the scores its own run recorded for the passages.
    check = ["--sources", str(tmp_path / "sources.csv"), "--recipe", str(tmp_path / "pair.json")]
    assert pair_submit.main(["reproduce", "--scores", str(tmp_path / "scores" / "second_start.parquet"), *check,
                             "--recorded", str(recorded), "--output", str(tmp_path / "reproduction.json")]) == 0
    report = json.loads((tmp_path / "reproduction.json").read_text())
    assert report["reproduced"] and report["argmax_agreement"] == 1.0 and report["rows"] == 30
    # Scores of other classes are not a reproduction.
    write_probabilities(copies, np.roll(began, 1, axis=1), tmp_path / "shifted.parquet")
    with pytest.raises(ValueError, match="does not reproduce its recorded scores"):
        pair_submit.main(["reproduce", "--scores", str(tmp_path / "shifted.parquet"), *check,
                          "--recorded", str(recorded), "--output", str(tmp_path / "reproduction.json")])
    write_probabilities(ids, read_probabilities(recorded, ids)[::-1], tmp_path / "other-recorded.parquet")
    with pytest.raises(ValueError, match="not the ones the recipe pins"):
        pair_submit.main(["reproduce", "--scores", str(tmp_path / "scores" / "second_start.parquet"), *check,
                          "--recorded", str(tmp_path / "other-recorded.parquet"),
                          "--output", str(tmp_path / "reproduction.json")])

    # The fit must know its passages: scores that name them pass, scores at chance do not.
    truth = pd.Series(pool_pretrain.targets_of(official), index=official["id"]).loc[sample["id"]].to_numpy()
    write_probabilities(copies, confident(truth, 0.9), tmp_path / "knows.parquet")
    fitted = ["fitted", *check, "--train", str(tmp_path / "train.csv"), "--output", str(tmp_path / "fitted.json")]
    assert pair_submit.main([*fitted, "--scores", str(tmp_path / "knows.parquet")]) == 0
    assert json.loads((tmp_path / "fitted.json").read_text())["min_balanced_accuracy"] == pytest.approx(0.4)
    write_probabilities(copies, confident((truth + 1) % len(LABELS), 0.9), tmp_path / "guesses.parquet")
    with pytest.raises(ValueError, match="does not know the passages"):
        pair_submit.main([*fitted, "--scores", str(tmp_path / "guesses.parquet")])

    # The adapters' probabilities for the mix: both members at the frozen share, in test order.
    first = confident(truth, 0.6)
    write_probabilities(copies, first, tmp_path / "scores" / "first.parquet")
    capsys.readouterr()
    assert pair_submit.main(["combine", "--test", str(tmp_path / "test.csv"), "--recipe", str(tmp_path / "pair.json"),
                             "--first", str(tmp_path / "scores" / "first.parquet"),
                             "--second", str(tmp_path / "scores" / "second.parquet"),
                             "--output", str(tmp_path / "scores" / "pool.parquet")]) == 0
    assert json.loads(capsys.readouterr().out)["u"] == 0.25
    assert np.allclose(read_probabilities(tmp_path / "scores" / "pool.parquet", copies), 0.75 * first + 0.25 * second)
    assert json.loads((tmp_path / "scores" / "pool_profile.json").read_text())["rows"] == 30
