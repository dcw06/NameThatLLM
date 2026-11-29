"""Pool mix submission: one pinned checkpoint scores passages exactly as its own run did, and
the frozen mix of both systems' probabilities is what gets written."""

import json
import shutil

import numpy as np
import pandas as pd
import pytest
from test_pool_pretrain import run, tiny  # noqa: F401  (shared tiny-Qwen fixture)

from ntl import neural, pool_adapt, pool_adapt_compare, pool_compare, pool_pretrain, pool_submit
from ntl.constants import LABELS
from ntl.data import read_probabilities, write_probabilities
from ntl.smoke import synthetic_frames

KERNEL = "example_user/pool-pretrain-b/1"
UNIFORM = np.full(len(LABELS), 1 / len(LABELS))


def confident(classes: np.ndarray, mass: float) -> np.ndarray:
    return mass * np.eye(len(LABELS))[classes] + (1 - mass) * UNIFORM


def recipe_for(weight: float = 0.5, **checkpoint) -> dict:
    return {"schema_version": 1, "kind": pool_submit.RECIPE_KIND, "labels": list(LABELS), "weight": weight,
            "checkpoint": {"kernel": KERNEL, "name": "checkpoint-000001", "model_sha256": "0" * 64, "config": {},
                           "model_revision": neural.MODEL_REVISION, **checkpoint},
            "official_scores_sha256": "0" * 64}


def test_the_weight_is_chosen_on_every_official_row_and_ties_keep_the_smaller_one():
    official, _ = synthetic_frames(n_prompts=6)
    truth = pool_pretrain.targets_of(official)
    wrong = (truth + 1) % len(LABELS)
    record = {"kernel": KERNEL, "name": "checkpoint-000001"}
    # The incumbent is confidently wrong everywhere: from v = 0.5 on, the mix is always right.
    recipe = pool_submit.freeze_recipe(official, confident(truth, 0.95), confident(wrong, 0.8), record,
                                       {"current_recipe_sha256": "a"}, official_scores_sha256="b")
    assert recipe["weight"] == 0.5 and recipe["kind"] == pool_submit.RECIPE_KIND
    assert recipe["balanced_accuracy_by_weight"] == {"0.0": 0.0, "0.25": 0.0, "0.5": 1.0, "0.75": 1.0, "1.0": 1.0}
    assert set(map(float, recipe["balanced_accuracy_by_weight"])) == set(pool_compare.MIX_WEIGHTS)
    assert recipe["train_fingerprint"] == pool_pretrain.fingerprint_frame(official)
    assert recipe["checkpoint"] == record and recipe["official_scores_sha256"] == "b"
    # Adapters that are worse than the incumbent get no weight at all.
    none = pool_submit.freeze_recipe(official, confident(wrong, 0.95), confident(truth, 0.8), record, {},
                                     official_scores_sha256="b")
    assert none["weight"] == 0.0
    with pytest.raises(ValueError, match="per official passage"):
        pool_submit.freeze_recipe(official, confident(truth, 0.9)[:-1], confident(truth, 0.9), record, {},
                                  official_scores_sha256="b")


def test_the_mix_is_written_in_test_order_and_counts_what_it_changed(tmp_path):
    test = pd.DataFrame({"id": [f"t{index}" for index in range(6)], "text": ["passage"] * 6})
    first, second = np.array([0, 1, 2, 3, 4, 5]), np.array([0, 1, 7, 8, 9, 10])
    incumbent, pool_only = confident(first, 0.6), confident(second, 0.9)
    submission, profile = pool_submit.mix(test, incumbent, pool_only, recipe_for(0.5), tmp_path / "submission.parquet")
    assert submission["id"].tolist() == test["id"].tolist()
    assert submission["model"].tolist() == [LABELS[index] for index in second]
    assert pd.read_parquet(tmp_path / "submission.parquet").equals(submission)
    assert profile["changed_from_incumbent"] == 4 and profile["changed_from_pool_only"] == 0
    assert profile["weight"] == 0.5 and sum(profile["predicted"].values()) == 6
    # At a quarter weight the less confident incumbent still loses rows it disagrees on only
    # when the adapters' mass exceeds its own: 0.25 * 0.9 against 0.75 * 0.6 keeps the incumbent.
    kept, _ = pool_submit.mix(test, incumbent, pool_only, recipe_for(0.25), tmp_path / "quarter.parquet")
    assert kept["model"].tolist() == [LABELS[index] for index in first]
    with pytest.raises(ValueError, match="per test passage"):
        pool_submit.mix(test, incumbent[:-1], pool_only[:-1], recipe_for(0.5), tmp_path / "short.parquet")
    for broken in (dict(recipe_for(), kind="other"), recipe_for(0.4), recipe_for(model_revision="other"),
                   dict(recipe_for(), labels=list(LABELS[::-1]))):
        with pytest.raises(ValueError, match="Unsupported pool mix recipe"):
            pool_submit.mix(test, incumbent, pool_only, broken, tmp_path / "refused.parquet")
    assert not (tmp_path / "refused.parquet").exists()


def test_probability_tables_keep_ids_and_order_and_refuse_anything_else(tmp_path):
    ids = ["b", "a", "c"]
    scores = confident(np.array([3, 4, 5]), 0.7)
    frame = write_probabilities(ids, scores, tmp_path / "nested" / "scores.parquet")
    assert list(frame.columns) == ["id", *[f"probability::{label}" for label in LABELS]]
    assert np.allclose(read_probabilities(tmp_path / "nested" / "scores.parquet", ids), scores)
    with pytest.raises(ValueError, match="in this order"):
        read_probabilities(tmp_path / "nested" / "scores.parquet", ["a", "b", "c"])
    with pytest.raises(ValueError, match="probability vectors"):
        write_probabilities(ids, scores * 2, tmp_path / "doubled.parquet")
    with pytest.raises(ValueError, match="distinct id"):
        write_probabilities(["a", "a", "c"], scores, tmp_path / "repeated.parquet")
    assert not (tmp_path / "doubled.parquet").exists() and not (tmp_path / "repeated.parquet").exists()


def test_the_pinned_checkpoint_reproduces_its_recorded_scores_in_any_batching(tiny, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(neural, "MODEL_REVISION", "synthetic")
    official = tiny["official"]
    status = run(tiny, tmp_path / "run", max_steps=6)
    directory = tmp_path / "run" / status["checkpoint"]
    recorded_path = tmp_path / "run" / "official-step000006.parquet"
    record = pool_submit.checkpoint_record(directory, KERNEL)
    assert record["name"] == "checkpoint-000006" and record["step"] == 6 and record["kernel"] == KERNEL
    assert record["model_sha256"] == pool_pretrain.sha256_file(directory / "model.pt")
    recorded = read_probabilities(recorded_path, official["id"].tolist())
    recipe = json.loads(json.dumps(pool_submit.freeze_recipe(
        official, recorded, np.tile(UNIFORM, (len(official), 1)), record, {},
        official_scores_sha256=pool_pretrain.sha256_file(recorded_path))))
    # Sampled with replacement and in another order: other batches, the same passages.
    sample = official.sample(n=40, replace=True, random_state=3)
    scores, profile = pool_submit.score(sample["text"].tolist(), tiny["model"], directory, recipe,
                                        tmp_path / "scratch", device="cpu")
    assert scores.shape == (40, len(LABELS)) and np.allclose(scores.sum(axis=1), 1.0)
    assert profile["rows"] == 40 and profile["checkpoint"] == "checkpoint-000006"
    assert set(profile["guards"]) == {"peak", "saturated", "nan", "first_block"}
    assert profile["guards"]["peak"]["block_output"] > 0 and not list((tmp_path / "scratch").iterdir())
    report = pool_submit.reproduce(scores, sample["id"].tolist(), pd.read_parquet(recorded_path))
    assert report["reproduced"] and report["argmax_agreement"] == 1.0 and report["max_abs_difference"] < 1e-5
    assert report["rows"] == 40 and report["distinct_passages"] == sample["id"].nunique() < 40
    # Scores of other passages are not a reproduction.
    shifted = pool_submit.reproduce(np.roll(scores, 1, axis=1), sample["id"].tolist(), pd.read_parquet(recorded_path))
    assert not shifted["reproduced"]

    # Another file under the pinned name is refused before any model is loaded.
    other = tmp_path / "other" / directory.name
    shutil.copytree(directory, other)
    with (other / "model.pt").open("ab") as handle:
        handle.write(b"0")
    with pytest.raises(ValueError, match="not the one the recipe was frozen for"):
        pool_submit.score(sample["text"].tolist(), tiny["model"], other, recipe, tmp_path / "scratch", device="cpu")
    with pytest.raises(ValueError, match="differ from the ones its progress record pins"):
        pool_submit.checkpoint_record(other, KERNEL)


def test_command_line_mixes_saved_scores_and_stops_on_a_failed_reproduction(tmp_path, capsys):
    official, _ = synthetic_frames(n_prompts=2)
    test = official[["id", "text"]].head(8)
    test.to_csv(tmp_path / "test.csv", index=False)
    ids = test["id"].tolist()
    truth = pool_pretrain.targets_of(official.head(8))
    write_probabilities(ids, confident((truth + 1) % len(LABELS), 0.6), tmp_path / "incumbent.parquet")
    recorded = write_probabilities(ids, confident(truth, 0.9), tmp_path / "pool.parquet")
    recipe = dict(recipe_for(0.5), official_scores_sha256=pool_pretrain.sha256_file(tmp_path / "pool.parquet"))
    (tmp_path / "recipe.json").write_text(json.dumps(recipe))
    assert pool_submit.main(["mix", "--test", str(tmp_path / "test.csv"), "--incumbent",
                             str(tmp_path / "incumbent.parquet"), "--pool", str(tmp_path / "pool.parquet"),
                             "--recipe", str(tmp_path / "recipe.json"), "--output",
                             str(tmp_path / "submission.parquet")]) == 0
    submission = pd.read_parquet(tmp_path / "submission.parquet")
    assert submission["id"].tolist() == ids and submission["model"].tolist() == official["model"].head(8).tolist()
    assert json.loads((tmp_path / "submission_profile.json").read_text())["changed_from_incumbent"] == 8

    # Rehearsal rows are copies of official passages; their fresh scores must be the recorded ones.
    copies = [f"rehearsal-{index:05d}" for index in range(5)]
    sources = [ids[index] for index in (3, 3, 0, 7, 1)]
    pd.DataFrame({"id": copies, "source_id": sources}).to_csv(tmp_path / "sources.csv", index=False)
    expected = recorded.set_index("id").loc[sources].to_numpy()
    arguments = ["reproduce", "--sources", str(tmp_path / "sources.csv"), "--recorded", str(tmp_path / "pool.parquet"),
                 "--recipe", str(tmp_path / "recipe.json")]
    write_probabilities(copies, expected, tmp_path / "fresh.parquet")
    assert pool_submit.main([*arguments, "--scores", str(tmp_path / "fresh.parquet"),
                             "--output", str(tmp_path / "reproduction.json")]) == 0
    assert json.loads((tmp_path / "reproduction.json").read_text())["reproduced"] is True
    write_probabilities(copies, np.roll(expected, 1, axis=1), tmp_path / "wrong.parquet")
    with pytest.raises(ValueError, match="does not reproduce"):
        pool_submit.main([*arguments, "--scores", str(tmp_path / "wrong.parquet"),
                          "--output", str(tmp_path / "failed.json")])
    # The failed report is kept for the record.
    assert json.loads((tmp_path / "failed.json").read_text())["argmax_agreement"] == 0.0
    (tmp_path / "stale.json").write_text(json.dumps(dict(recipe, official_scores_sha256="1" * 64)))
    with pytest.raises(ValueError, match="not the ones the recipe was frozen on"):
        pool_submit.main([*arguments[:-1], str(tmp_path / "stale.json"), "--scores", str(tmp_path / "fresh.parquet"),
                          "--output", str(tmp_path / "stale-report.json")])
    capsys.readouterr()


def test_a_stage_two_fit_is_pinned_by_its_record_and_tied_to_its_comparison(tiny, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(neural, "MODEL_REVISION", "synthetic")
    official = tiny["official"]
    ids = official["id"].tolist()
    status = run(tiny, tmp_path / "stage1", max_steps=6)
    start = tmp_path / "stage1" / status["checkpoint"]
    recorded_path = tmp_path / "stage1" / "official-step000006.parquet"
    start_record = pool_submit.checkpoint_record(start, KERNEL)
    start_recipe = json.loads(json.dumps(pool_submit.freeze_recipe(
        official, read_probabilities(recorded_path, ids), np.tile(UNIFORM, (len(official), 1)), start_record, {},
        official_scores_sha256=pool_pretrain.sha256_file(recorded_path))))

    number = official["prompt_id"].map({prompt: index for index, prompt in enumerate(sorted(set(official["prompt_id"])))})
    pd.DataFrame({"id": official["id"], "prompts": number % 2}).to_csv(tmp_path / "folds.csv", index=False)
    folds = pool_adapt.read_folds(tmp_path / "folds.csv", official)
    folds_sha256 = pool_pretrain.sha256_file(tmp_path / "folds.csv")
    output = tmp_path / "stage2"
    pool_adapt.work(official, folds, folds_sha256, pool_adapt.partition_names(folds), tiny["model"], start,
                    start_record["model_sha256"], output, device="cpu")

    record = pool_submit.checkpoint_record(output / "all", "example_user/pool-adapt/1")
    assert record["stage"] == 2 and record["name"] == "all" and record["kernel"] == "example_user/pool-adapt/1"
    assert record["model_sha256"] == pool_pretrain.sha256_file(output / "all" / "model.pt")
    assert record["start"]["model_sha256"] == start_record["model_sha256"] != record["model_sha256"]
    assert record["training_rows"] == len(official) and record["epochs"] == 2 and record["config"]["step_batches"] == 1
    assert "stage" not in start_record

    # The comparison behind the held-out scores: its fold fits share the submitted fit's recipe.
    by_epoch, fits = pool_adapt_compare.collect([output], official, folds, folds_sha256, "prompts")
    write_probabilities(ids, by_epoch[2], tmp_path / "adapted-prompts-epoch2.parquet")
    scores_sha256 = pool_pretrain.sha256_file(tmp_path / "adapted-prompts-epoch2.parquet")
    comparison = {"fits": fits, "adapted_scores_sha256": {"1": "0" * 64, "2": scores_sha256},
                  "reference_sha256": "r" * 64, "systems": {"adapted": {"balanced_accuracy": 0.25}}}
    provenance = pool_submit.stage_two_provenance(record, comparison, scores_sha256, "r" * 64, start_recipe)
    assert provenance["start_recipe_sha256"] == pool_submit.recipe_sha256(start_recipe)
    assert provenance["check"] == {"kind": pool_submit.FITTED_CHECK, "heldout_balanced_accuracy": 0.25,
                                   "margin": 0.1, "min_balanced_accuracy": 0.35}
    other_fits = json.loads(json.dumps(comparison))
    other_fits["fits"]["shared"]["start"]["model_sha256"] = "1" * 64
    with pytest.raises(ValueError, match="another recipe or starting checkpoint"):
        pool_submit.stage_two_provenance(record, other_fits, scores_sha256, "r" * 64, start_recipe)
    for scores, reference in (("1" * 64, "r" * 64), (comparison["adapted_scores_sha256"]["1"], "r" * 64),
                              (scores_sha256, "q" * 64)):
        with pytest.raises(ValueError, match="not the ones of the stage-2 comparison"):
            pool_submit.stage_two_provenance(record, comparison, scores, reference, start_recipe)
    for wrong in (dict(start_recipe, kind="other"),
                  dict(start_recipe, checkpoint=dict(start_record, model_sha256="2" * 64))):
        with pytest.raises(ValueError, match="does not pin the checkpoint stage 2 started from"):
            pool_submit.stage_two_provenance(record, comparison, scores_sha256, "r" * 64, wrong)

    recipe = json.loads(json.dumps(pool_submit.freeze_recipe(
        official, by_epoch[2], np.tile(UNIFORM, (len(official), 1)), record, {},
        official_scores_sha256=scores_sha256, provenance=provenance)))
    assert recipe["check"]["min_balanced_accuracy"] == 0.35 and recipe["checkpoint"]["stage"] == 2
    assert recipe["start_recipe_sha256"] == provenance["start_recipe_sha256"] and "check" not in start_recipe
    # The pinned fit scores through the same path, with its own weights: not the start's scores.
    scores, profile = pool_submit.score(official["text"].tolist(), tiny["model"], output / "all", recipe,
                                        tmp_path / "scratch", device="cpu")
    assert profile["checkpoint"] == "all" and profile["model_sha256"] == record["model_sha256"]
    began, _ = pool_submit.score(official["text"].tolist(), tiny["model"], start, start_recipe,
                                 tmp_path / "scratch", device="cpu")
    assert not np.allclose(scores, began, atol=1e-6)
    assert pool_submit.reproduce(began, ids, pd.read_parquet(recorded_path))["reproduced"]
    with pytest.raises(ValueError, match="not the one the recipe was frozen for"):
        pool_submit.score(official["text"].tolist(), tiny["model"], start, recipe, tmp_path / "scratch", device="cpu")

    # A record whose weights changed, or of a fit that held passages out, pins nothing.
    fit_record = json.loads((output / "all" / "fit.json").read_text())
    (output / "all" / "fit.json").write_text(json.dumps(dict(fit_record, heldout_rows=5)))
    with pytest.raises(ValueError, match="every official passage"):
        pool_submit.checkpoint_record(output / "all", KERNEL)
    (output / "all" / "fit.json").write_text(json.dumps(dict(fit_record, model_sha256="3" * 64)))
    with pytest.raises(ValueError, match="differ from the ones its record pins"):
        pool_submit.checkpoint_record(output / "all", KERNEL)


def test_fitted_adapters_must_know_their_training_passages(tmp_path, capsys):
    official, _ = synthetic_frames(n_prompts=4)
    official.to_csv(tmp_path / "train.csv", index=False)
    truth = pool_pretrain.targets_of(official)
    rng = np.random.default_rng(1)
    sample = rng.integers(0, len(official), size=60)
    copies = [f"rehearsal-{index:05d}" for index in range(60)]
    sources = official["id"].to_numpy()[sample].tolist()
    pd.DataFrame({"id": copies, "source_id": sources}).to_csv(tmp_path / "sources.csv", index=False)
    # Fitted weights are right on 9 of 10 of their passages; unfitted ones on about half.
    knows = confident(np.where(rng.random(60) < 0.9, truth[sample], (truth[sample] + 1) % len(LABELS)), 0.8)
    guesses = confident(np.where(rng.random(60) < 0.5, truth[sample], (truth[sample] + 1) % len(LABELS)), 0.8)
    report = pool_submit.fitted(knows, sources, official, 0.7)
    assert report["fitted"] and report["balanced_accuracy"] > 0.8 and report["rows"] == 60
    assert report["distinct_passages"] == len(set(sources)) < 60
    assert not pool_submit.fitted(guesses, sources, official, 0.7)["fitted"]

    recipe = dict(recipe_for(0.5), check={"kind": pool_submit.FITTED_CHECK, "min_balanced_accuracy": 0.7})
    (tmp_path / "recipe.json").write_text(json.dumps(recipe))
    (tmp_path / "stage1.json").write_text(json.dumps(recipe_for(0.5)))
    write_probabilities(copies, knows, tmp_path / "knows.parquet")
    write_probabilities(copies, guesses, tmp_path / "guesses.parquet")
    arguments = ["fitted", "--sources", str(tmp_path / "sources.csv"), "--train", str(tmp_path / "train.csv")]
    assert pool_submit.main([*arguments, "--scores", str(tmp_path / "knows.parquet"), "--recipe",
                             str(tmp_path / "recipe.json"), "--output", str(tmp_path / "fitted.json")]) == 0
    assert json.loads((tmp_path / "fitted.json").read_text())["fitted"] is True
    with pytest.raises(ValueError, match="do not know the passages"):
        pool_submit.main([*arguments, "--scores", str(tmp_path / "guesses.parquet"), "--recipe",
                          str(tmp_path / "recipe.json"), "--output", str(tmp_path / "failed.json")])
    assert json.loads((tmp_path / "failed.json").read_text())["fitted"] is False
    # A stage-1 recipe sets no such check.
    with pytest.raises(ValueError, match="does not ask for this check"):
        pool_submit.main([*arguments, "--scores", str(tmp_path / "knows.parquet"), "--recipe",
                          str(tmp_path / "stage1.json"), "--output", str(tmp_path / "none.json")])
    capsys.readouterr()
