"""The likelihood member is fit out of fold on the public feature tables, and its blend into
the system takes each fold's weight from the other folds."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from ntl import glm_likelihood as gl
from ntl.constants import LABELS
from ntl.data import write_probabilities
from ntl.pool_pretrain import targets_of

GLM, FLASH = LABELS.index("glm-5.3"), LABELS.index("glm-5.3-flash")


def official_frame(prompts=10):
    """Every label once per prompt."""
    rows = [{"id": f"{prompt:02d}-{index:02d}", "prompt_id": f"p{prompt:02d}", "text": f"passage {prompt} {index}",
             "model": label} for prompt in range(prompts) for index, label in enumerate(LABELS)]
    return pd.DataFrame(rows)


def tables(official, rng, informative=True):
    """Feature tables in which each model gives its own class the highest mean log-probability."""
    truth = targets_of(official)
    made = {}
    for model, own in (("flash", FLASH), ("glm53", GLM)):
        values = rng.normal(size=(len(official), len(gl.FEATURES)))
        if informative:
            values[:, gl.FEATURES.index("lp_mean")] += 6.0 * (truth == own)
        made[model] = pd.DataFrame(values, columns=list(gl.FEATURES)).assign(id=official["id"])[["id", *gl.FEATURES]]
    return made


def system_scores(official, rng):
    """A system that knows every class except which of the two GLMs wrote a GLM passage."""
    truth = targets_of(official)
    scores = np.full((len(truth), len(LABELS)), 0.01)
    scores[np.arange(len(truth)), truth] = 1.0
    pair = np.isin(truth, [GLM, FLASH])
    scores[np.ix_(pair, [GLM, FLASH])] = 1.0 + 0.01 * rng.random((int(pair.sum()), 2))
    return scores / scores.sum(axis=1, keepdims=True)


def test_feature_tables_are_read_in_official_order_and_checked(tmp_path):
    official, rng = official_frame(2), np.random.default_rng(0)
    table = tables(official, rng)["flash"]
    shuffled = table.sample(frac=1.0, random_state=1)
    shuffled.iloc[:20].to_csv(tmp_path / "a.csv", index=False)
    shuffled.iloc[20:].to_csv(tmp_path / "b.csv", index=False)
    ids = official["id"].to_numpy()
    read = gl.read_features([tmp_path / "a.csv", tmp_path / "b.csv"], ids)
    assert np.allclose(read, table[list(gl.FEATURES)].to_numpy())
    with pytest.raises(ValueError, match="every passage exactly once"):
        gl.read_features([tmp_path / "a.csv"], ids)
    with pytest.raises(ValueError, match="every passage exactly once"):
        gl.read_features([tmp_path / "a.csv", tmp_path / "b.csv", tmp_path / "a.csv"], ids)
    with pytest.raises(ValueError, match="every passage exactly once"):
        gl.read_features([tmp_path / "a.csv", tmp_path / "b.csv"], ids[:-1])
    table.rename(columns={"fdg": "other"}).to_csv(tmp_path / "columns.csv", index=False)
    with pytest.raises(ValueError, match="public feature columns"):
        gl.read_features([tmp_path / "columns.csv"], ids)
    table.assign(lp_min=np.inf).to_csv(tmp_path / "infinite.csv", index=False)
    with pytest.raises(ValueError, match="not finite"):
        gl.read_features([tmp_path / "infinite.csv"], ids)


def test_the_matrix_holds_both_models_and_their_differences():
    rng = np.random.default_rng(0)
    flash, glm53 = rng.normal(size=(5, 24)), rng.normal(size=(5, 24))
    matrix, names = gl.feature_matrix(flash, glm53), gl.feature_names()
    assert matrix.shape == (5, 54) and len(names) == 54 and len(set(names)) == 54
    assert np.array_equal(matrix[:, names.index("glm53:top1")], glm53[:, gl.FEATURES.index("top1")])
    column = gl.FEATURES.index("fdg")
    assert np.allclose(matrix[:, names.index("d:fdg")], flash[:, column] - glm53[:, column])


def test_selection_takes_the_top_share_of_each_fold():
    system = np.full((8, len(LABELS)), 0.0)
    system[:, GLM] = [0.1, 0.9, 0.3, 0.3, 0.0, 0.2, 0.1, 0.05]
    system[:, FLASH] = [0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0]
    folds = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    assert gl.selected(system, folds, gl.SELECT, 0.5).tolist() == [False, True, True, False, True, True, False, False]
    assert gl.selected(system, folds, gl.SELECT, 0.2).sum() == 2 and gl.selected(system, folds, gl.SELECT, 1.0).all()
    assert gl.selected(system, folds, ("glm-5.3",), 0.25).tolist() == [False, True, False, False, False, True, False, False]
    with pytest.raises(ValueError, match="share"):
        gl.selected(system, folds, gl.SELECT, 0.0)


def test_an_informative_member_separates_the_pair_and_a_useless_one_changes_nothing():
    official, rng = official_frame(), np.random.default_rng(3)
    truth, folds = targets_of(official), np.repeat(np.arange(5), 2 * len(LABELS))
    system = system_scores(official, rng)
    made = tables(official, rng)
    features = gl.feature_matrix(*(made[model][list(gl.FEATURES)].to_numpy() for model in gl.MODELS))
    member = gl.member_log_probabilities(features, truth, folds)
    assert np.allclose(np.exp(member).sum(axis=1), 1.0)
    report = gl.compare(official, folds, system, member, samples=200)
    change = report["comparisons"]["candidate_minus_system"]
    assert report["pair_accuracy"]["member"] > 0.95 > 0.7 > report["pair_accuracy"]["system"]
    assert report["pair_accuracy"]["candidate"] > 0.95 and min(report["weight_by_fold"]) > 0
    assert change["balanced_accuracy_delta"] > 0.03 and change["first_only_correct"] == 0
    # Only selected passages can change, and the selection holds every GLM passage here.
    assert report["selected"] == len(truth) // 2 and report["selected_by_class"]["glm-5.3"] == 10
    assert [entry["cover"] for entry in report["variants"]] == [0.15, 0.30, 1.0, 0.5, 1.0]
    # A member with no opinion: every weight gives the same labels, so each fold keeps the
    # smallest weight and nothing changes.
    flat = np.full_like(member, -np.log(len(LABELS)))
    report = gl.compare(official, folds, system, flat, samples=200)
    assert report["weight_by_fold"] == [0.0] * 5
    assert report["comparisons"]["candidate_minus_system"]["balanced_accuracy_delta"] == 0.0
    assert report["systems"]["candidate"] == report["systems"]["system"]
    with pytest.raises(ValueError, match="do not hold every class"):
        gl.member_log_probabilities(features, truth, np.where(truth == GLM, 0, 1))


def test_a_fold_never_chooses_its_own_weight():
    official, rng = official_frame(), np.random.default_rng(5)
    truth, folds = targets_of(official), np.repeat(np.arange(5), 2 * len(LABELS))
    system, mask = system_scores(official, rng), np.ones(len(truth), dtype=bool)
    # A member that is right in fold 0 and wrong everywhere else: only fold 0 would want it.
    member = np.log(np.full((len(truth), len(LABELS)), 1e-3))
    wrong = np.where(truth == GLM, FLASH, np.where(truth == FLASH, GLM, truth))
    target = np.where(folds == 0, truth, wrong)
    member[np.arange(len(truth)), target] = 0.0
    scores, weights = gl.cross_fitted_blend(truth, system, member, mask, folds)
    first = folds == 0
    # On the other four folds the member can only hurt, so fold 0 gets no weight and keeps
    # the system's labels, although the member would have made every one of them right.
    assert weights[0] == 0.0 and np.array_equal(scores[first], np.log(system[first]))
    helped = gl.blended(system, member, 1.0, mask)[first].argmax(axis=1)
    assert (helped == truth[first]).mean() == 1.0 > (scores[first].argmax(axis=1) == truth[first]).mean()
    # Passages outside the selection keep the system's scores at any weight.
    partly = gl.blended(system, member, 2.0, first)
    assert np.array_equal(partly[~first], np.log(system[~first])) and not np.array_equal(partly[first], np.log(system[first]))


def test_the_command_checks_what_it_compares_and_writes_the_report(tmp_path):
    official, rng = official_frame(), np.random.default_rng(7)
    official.to_csv(tmp_path / "train.csv", index=False)
    ids, truth = official["id"].to_numpy(), targets_of(official)
    prompt = official["prompt_id"].str[1:].astype(int)
    pd.DataFrame({"id": ids, "prompts": prompt % 5}).to_csv(tmp_path / "folds.csv", index=False)
    incumbent, adapted = system_scores(official, rng), system_scores(official, rng)
    np.savez(tmp_path / "reference.npz", ids=ids.astype(str), probabilities=incumbent)
    (tmp_path / "reference.json").write_text("{}")
    write_probabilities(ids, adapted, tmp_path / "adapted.parquet")

    def sha(name):
        return hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()

    system = 0.25 * incumbent + 0.75 * adapted
    recorded = {"split": "prompts", "folds_sha256": sha("folds.csv"), "reference_sha256": sha("reference.json"),
                "adapted_scores_sha256": {"2": sha("adapted.parquet")},
                "adapted_mix_by_weight_all_rows": {"0.75": float(np.mean(
                    [(system.argmax(axis=1) == truth)[truth == index].mean() for index in range(len(LABELS))]))}}
    (tmp_path / "stage2.json").write_text(json.dumps(recorded))
    (tmp_path / "mix.json").write_text(json.dumps(
        {"weight": 0.75, "checkpoint": {"epochs": 2, "folds_sha256": sha("folds.csv")}}))
    made = tables(official, rng)
    for model in gl.MODELS:
        made[model].iloc[:100].to_csv(tmp_path / f"{model}-a.csv", index=False)
        made[model].iloc[100:].to_csv(tmp_path / f"{model}-b.csv", index=False)
    arguments = ["--train", str(tmp_path / "train.csv"), "--folds", str(tmp_path / "folds.csv"), "--split", "prompts",
                 "--reference", str(tmp_path / "reference.json"), "--adapted-scores", str(tmp_path / "adapted.parquet"),
                 "--stage-2-comparison", str(tmp_path / "stage2.json"), "--mix-recipe", str(tmp_path / "mix.json"),
                 "--flash", str(tmp_path / "flash-a.csv"), str(tmp_path / "flash-b.csv"),
                 "--glm53", str(tmp_path / "glm53-a.csv"), str(tmp_path / "glm53-b.csv"),
                 "--output-dir", str(tmp_path / "out")]
    assert gl.main(arguments) == 0
    report = json.loads((tmp_path / "out" / "comparison-prompts.json").read_text())
    assert report["system_weight"] == 0.75 and report["rows"] == len(official) and len(report["features"]) == 54
    assert report["systems"]["candidate"]["balanced_accuracy"] > report["systems"]["system"]["balanced_accuracy"]
    assert report["feature_tables"]["flash"][str(tmp_path / "flash-a.csv")] == sha("flash-a.csv")
    assert report["member_scores_sha256"] == hashlib.sha256(
        (tmp_path / "out" / "member-prompts.parquet").read_bytes()).hexdigest()
    # A balanced accuracy other than the one stage 2 recorded for these scores is refused.
    wrong = dict(recorded, adapted_mix_by_weight_all_rows={"0.75": 0.5})
    (tmp_path / "stage2.json").write_text(json.dumps(wrong))
    with pytest.raises(ValueError, match="do not reproduce"):
        gl.main(arguments)
    # So are other scores than the ones stage 2 was compared on.
    (tmp_path / "stage2.json").write_text(json.dumps(recorded))
    write_probabilities(ids, incumbent, tmp_path / "adapted.parquet")
    with pytest.raises(ValueError, match="not the ones stage 2 was compared on"):
        gl.main(arguments)


def test_computed_features_are_compared_through_the_member(tmp_path):
    from ntl import glm_likelihood_check as check

    official, rng = official_frame(), np.random.default_rng(11)
    official.to_csv(tmp_path / "train.csv", index=False)
    truth, made = targets_of(official), tables(official, rng)
    public = {model: made[model][list(gl.FEATURES)].to_numpy() for model in gl.MODELS}
    rows = rng.permutation(len(official))[:40]
    near = {model: public[model][rows] + 1e-4 * rng.normal(size=(40, len(gl.FEATURES))) for model in gl.MODELS}
    report = check.agreement(public, near, rows, truth)
    assert report["reproduced"] and report["member"]["argmax_agreement"] >= 0.95
    assert report["member"]["mean_abs_difference"] < 1e-3 and report["passages"] == 40
    assert max(report["features"]["flash"]["max_abs_difference_in_sd"].values()) < 1e-2
    # Features of other passages: the member no longer says the same.
    other = {model: public[model][rng.permutation(len(official))[:40]] for model in gl.MODELS}
    assert not check.agreement(public, other, rows, truth)["reproduced"]
    # The command reads the sample from the computed tables and refuses on disagreement.
    arguments = ["--train", str(tmp_path / "train.csv"), "--output", str(tmp_path / "agreement.json")]
    for model in gl.MODELS:
        made[model].to_csv(tmp_path / f"{model}.csv", index=False)
        made[model].iloc[rows].to_csv(tmp_path / f"{model}-computed.csv", index=False)
        arguments += [f"--{model}", str(tmp_path / f"{model}.csv"),
                      f"--computed-{model}", str(tmp_path / f"{model}-computed.csv")]
    assert check.main(arguments) == 0
    written = json.loads((tmp_path / "agreement.json").read_text())
    assert written["member"]["argmax_agreement"] == 1.0 and written["features"]["glm53"]["same_token_count"] == 40
    made["flash"].iloc[rows[::-1]].assign(id=made["flash"]["id"].to_numpy()[rows]).to_csv(
        tmp_path / "flash-computed.csv", index=False)
    with pytest.raises(SystemExit, match="do not reproduce"):
        check.main(arguments)
    made["flash"].iloc[rows[:-1]].to_csv(tmp_path / "flash-computed.csv", index=False)
    with pytest.raises(ValueError, match="same official passages"):
        check.main(arguments)


def test_the_blend_is_compared_on_the_sampled_passages_from_both_sets_of_features():
    from ntl import glm_likelihood_check as check

    official, rng = official_frame(), np.random.default_rng(13)
    truth, made = targets_of(official), tables(official, rng)
    folds = official["prompt_id"].str[1:].astype(int).to_numpy() % 5
    public = {model: made[model][list(gl.FEATURES)].to_numpy() for model in gl.MODELS}
    system, rows = system_scores(official, rng), rng.permutation(len(official))[:60]
    near = {model: public[model][rows] + 1e-4 * rng.normal(size=(60, len(gl.FEATURES))) for model in gl.MODELS}
    report = check.blend(truth, folds, system, public, near, rows, weight=1.0, cover=0.5)
    pair = int(np.isin(truth[rows], [GLM, FLASH]).sum())
    assert report["passages"] == 60 and report["pair_passages"] == pair and report["labels_that_differ"] == 0
    assert report["label_agreement_on_selected"] == 1.0
    assert report["systems"]["from_computed"] == report["systems"]["from_public"]
    # The member settles the pair the system cannot tell apart.
    assert report["systems"]["from_public"]["pair_recall"] == pair > report["systems"]["system"]["pair_recall"]
    assert report["systems"]["from_public"]["lost"] == 0 and report["systems"]["system"]["gained"] == 0
    # Features that name the other GLM flip the labels of the sampled GLM passages, and only there.
    swapped = {"flash": public["glm53"][rows], "glm53": public["flash"][rows]}
    report = check.blend(truth, folds, system, public, swapped, rows, weight=1.0, cover=0.5)
    assert report["labels_that_differ"] == report["differing_right_from_public"] == pair
    assert report["differing_right_from_computed"] == 0 and report["systems"]["from_computed"]["pair_recall"] == 0
    assert report["label_agreement_on_selected"] < 1.0


def test_tables_made_under_other_settings_are_reported_next_to_the_computed_ones():
    from ntl import glm_likelihood_check as check

    official, rng = official_frame(), np.random.default_rng(17)
    truth, made = targets_of(official), tables(official, rng)
    public = {model: made[model][list(gl.FEATURES)].to_numpy() for model in gl.MODELS}
    rows = rng.permutation(len(official))[:40]
    near = {model: public[model][rows] + 1e-4 * rng.normal(size=(40, len(gl.FEATURES))) for model in gl.MODELS}
    other = {model: public[model][rng.permutation(len(official))] for model in gl.MODELS}
    report = check.agreement(public, near, rows, truth, contrast=other)
    assert report["member"]["argmax_agreement"] > report["contrast"]["argmax_agreement"]
    assert report["member"]["mean_abs_difference"] < report["contrast"]["mean_abs_difference"]
    assert "contrast" not in check.agreement(public, near, rows, truth)


def test_costs_come_from_the_timing_file_and_the_binary_log(tmp_path):
    from ntl import glm_likelihood_check as check

    for model, segments in (("flash", 2), ("glm53", 3)):
        (tmp_path / f"{model}_timing.json").write_text(json.dumps(
            {"n_texts": 50, "n_done": 50, "n_rows": 7000, "total_s": 400.0, "segments": [f"s{k}" for k in range(segments)]}))
        (tmp_path / f"{model}_run.log").write_text("".join(
            f"loading\nntl-segrun: done. load 20.0 s, compute {100 / segments:.4f} s\n" for _ in range(segments)))
    report = check.costs(tmp_path)
    for model in gl.MODELS:
        assert report[model]["per_passage"] == pytest.approx(2.0, abs=1e-3)
        assert report[model]["fixed"] == pytest.approx(300.0, abs=1e-2) and report[model]["passages"] == 50
    assert report["glm53"]["load_seconds"] == 60.0
    # A log with a segment missing is not a finished run.
    (tmp_path / "glm53_run.log").write_text("ntl-segrun: done. load 20.0 s, compute 50.0 s\n")
    with pytest.raises(ValueError, match="one finished run per layer segment"):
        check.costs(tmp_path)
