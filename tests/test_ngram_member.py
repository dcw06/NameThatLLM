"""The n-gram member reads four views of a passage, is fit on the pool and the training folds'
official passages, and enters the system in log space at a weight each fold takes from the
other folds."""

import json

import numpy as np
import pandas as pd
import pytest
from test_glm_likelihood import official_frame

from ntl import glm_likelihood as gl
from ntl import ngram_member as ng
from ntl.constants import LABELS
from ntl.pool_pretrain import targets_of

STAGE = {"glm_weight": 1.0, "select": gl.SELECT, "cover": 0.5}
UNIFORM = np.full(len(LABELS), 1 / len(LABELS))


def styled(prompts=12, seed=0, prefix="o"):
    """Passages in which every author has two words of their own and every prompt a topic."""
    rng = np.random.default_rng(seed)
    frame = official_frame(prompts)
    author = targets_of(frame)
    topic = frame["prompt_id"].str[1:].astype(int).to_numpy()
    frame["text"] = [f"Topic{t} matters, and writer{a} says so; indeed style{a} shows. Filler{rng.integers(50)} here."
                     for t, a in zip(topic, author)]
    frame["id"] = [f"{prefix}{index:04d}" for index in range(len(frame))]
    return frame


def test_the_shape_and_function_word_views_drop_the_vocabulary():
    assert ng.shapes("The Cat sat on 12 mats, twice.") == "X X x x 9 x, x."
    assert ng.functions("The Cat sat on 12 mats, twice.") == "The _ _ on _ _ , _ ."
    assert ng.functions("snake_case and _private") == "_ and _"
    views = ng.vectorizers()
    assert list(views) == ["characters", "words", "shapes", "functions"]
    assert all(view.sublinear_tf and view.min_df == 3 and not view.lowercase for view in views.values())


def test_the_vocabularies_come_from_the_pool_and_other_passages_are_read_in_them():
    pool, official = styled(10, prefix="p"), styled(4, seed=1)
    official["text"] = official["text"] + " Zyzzyva unseen."
    fitted, matrix = ng.fit_views(pool["text"].tolist())
    assert matrix.shape[0] == len(pool) and matrix.shape[1] == sum(len(view.vocabulary_) for view in fitted.values())
    read = ng.in_views(fitted, official["text"].tolist())
    assert read.shape == (len(official), matrix.shape[1])
    assert "Zyzzyva" not in fitted["words"].vocabulary_ and "writer3" in fitted["words"].vocabulary_
    # Each view is a unit vector, so a passage has norm two when all four views see something.
    assert np.allclose(np.sqrt(matrix.multiply(matrix).sum(axis=1)), 2.0)


def test_the_pool_is_capped_by_label_and_weighted_to_equal_totals():
    pool = pd.DataFrame({"id": [f"p{index:03d}" for index in range(60)], "text": "t",
                         "model": [LABELS[0]] * 30 + [LABELS[1]] * 12 + [label for label in LABELS[2:]] + [LABELS[2]] * 2})
    kept = ng.capped(pool.sample(frac=1.0, random_state=1), cap=10, seed=3)
    counts = kept["model"].value_counts()
    assert counts[LABELS[0]] == 10 and counts[LABELS[1]] == 10 and counts[LABELS[2]] == 3 and counts[LABELS[3]] == 1
    assert kept["id"].is_monotonic_increasing and kept.equals(ng.capped(pool, cap=10, seed=3))
    assert not kept.equals(ng.capped(pool, cap=10, seed=4))
    targets = targets_of(kept)
    held = np.array([True, False, False])
    weights = ng.sample_weights(targets, 3, held)
    assert weights[-3:].tolist() == [0.0, 1.0, 1.0] and weights[:-3].mean() == pytest.approx(ng.POOL_WEIGHT)
    totals = np.bincount(targets, weights=weights[:-3])
    assert np.allclose(totals, totals[0])
    assert ng.sample_weights(targets, 3)[-3:].tolist() == [1.0, 1.0, 1.0]


def test_the_member_learns_authors_from_the_pool_and_a_held_out_passage_adds_nothing_to_the_loss():
    pool, official = styled(12, prefix="p"), styled(6, seed=1)
    fitted, pool_matrix = ng.fit_views(pool["text"].tolist())
    matrix = ng.sp.vstack([pool_matrix, ng.in_views(fitted, official["text"].tolist())], format="csr")
    pool_targets, truth = targets_of(pool), targets_of(official)
    targets = np.concatenate([pool_targets, truth])
    held = official["prompt_id"].isin(["p00", "p01"]).to_numpy()
    model = ng.fit(matrix, targets, ng.sample_weights(pool_targets, len(official), held), 0.0001)
    scores = model.decision_function(matrix[len(pool):])
    assert scores.shape == (len(official), len(LABELS)) and (scores.argmax(axis=1) == truth).mean() > 0.9
    # The held-out passages can carry any label: with weight zero the fit does not read it.
    scrambled = targets.copy()
    scrambled[len(pool):][held] = (truth[held] + 1) % len(LABELS)
    again = ng.fit(matrix, scrambled, ng.sample_weights(pool_targets, len(official), held), 0.0001)
    assert np.allclose(again.decision_function(matrix[len(pool):]), scores)
    with pytest.raises(ValueError, match="every class"):
        ng.fit(matrix, np.zeros_like(targets), ng.sample_weights(pool_targets, len(official)), 0.0001)


def setting(seed=0):
    official, rng = official_frame(), np.random.default_rng(seed)
    truth = targets_of(official)
    folds = official["prompt_id"].str[1:].astype(int).to_numpy() % 5
    named = np.where(rng.random(len(truth)) < 0.5, truth, (truth + 1) % len(LABELS))
    system = 0.3 * np.eye(len(LABELS))[named] + 0.7 * UNIFORM
    silent = np.full((len(truth), len(LABELS)), -np.log(len(LABELS)))
    return official, truth, folds, system, silent


def test_the_member_enters_in_log_space_and_each_fold_takes_its_option_from_the_others():
    official, truth, folds, system, silent = setting()
    rng = np.random.default_rng(1)
    helpful = 4.0 * np.eye(len(LABELS))[truth] + rng.normal(size=system.shape)      # mostly right
    useless = rng.normal(size=system.shape)
    scores = {ng.ALPHAS[0]: useless, ng.ALPHAS[1]: helpful}
    report, candidate = ng.compare(official, folds, system, silent, scores, samples=200, **STAGE)
    assert report["candidate_by_option_all_rows"]["reference"] == report["systems"]["reference"]["balanced_accuracy"]
    assert all(option.endswith(f"alpha={ng.ALPHAS[1]}") for option in report["option_by_fold"])
    change = report["comparisons"]["candidate_minus_reference"]
    assert change["balanced_accuracy_delta"] > 0.3 and change["delta_95_interval"][0] > 0
    assert report["member_alone"][str(ng.ALPHAS[1])]["balanced_accuracy"] > 0.9
    assert report["member_alone"][str(ng.ALPHAS[0])]["balanced_accuracy"] < 0.2
    # The candidate's mix is the system with the member at each fold's own option.
    weight = float(report["option_by_fold"][0].split(",")[0].removeprefix("t="))
    rows = folds == 0
    assert np.allclose(candidate[rows], ng.pooled(system[rows], helpful[rows], weight))
    assert np.allclose(candidate.sum(axis=1), 1.0)
    # A member that knows nothing: every fold keeps the reference, and the mix is the system.
    report, candidate = ng.compare(official, folds, system, silent, {alpha: np.zeros_like(system) + 1e-9 * useless
                                                                     for alpha in ng.ALPHAS}, samples=200, **STAGE)
    assert report["option_by_fold"] == ["reference"] * 5 and np.array_equal(candidate, system)
    assert report["comparisons"]["candidate_minus_reference"]["balanced_accuracy_delta"] == 0.0
    assert ng.OPTIONS[0] == (0.0, None) and ng.OPTIONS[1:3] == ((0.1, ng.ALPHAS[0]), (0.1, ng.ALPHAS[1]))
    assert np.array_equal(ng.pooled(system, helpful, 0.0), system)


def split_report(split, delta, low, headed, **changes):
    return {"split": split, "matrix_sha256": "m", "pair_recipe_sha256": "p", "head_recipe_sha256": "h",
            "options": ["reference"], "option_by_fold": ["t=0.2,alpha=0.0001"] * 5,
            "systems": {"reference": {"balanced_accuracy": 0.67}, "candidate": {"balanced_accuracy": 0.67 + delta}},
            "comparisons": {"candidate_minus_reference": {"balanced_accuracy_delta": delta,
                                                          "delta_95_interval": [low, delta + 0.006]}},
            "with_the_head": {"A": {"comparisons": {"candidate_minus_reference": {"balanced_accuracy_delta": headed}}}},
            **changes}


@pytest.mark.parametrize("prompts, topics, met", [
    ((0.008, 0.002, 0.006), (0.003, -0.003, 0.002), True),     # clear on one split, above everywhere
    ((0.008, 0.002, 0.006), (-0.001, -0.007, 0.002), False),   # below the reference on one split
    ((0.004, 0.001, 0.006), (0.003, 0.001, 0.002), False),     # half a point on neither split
    ((0.008, 0.0, 0.006), (0.003, -0.003, 0.002), False),      # the interval must lie above zero
    ((0.008, 0.002, 0.006), (0.003, -0.003, 0.0), False),      # level with the head on one split
    ((0.008, 0.002, -0.001), (0.006, 0.001, 0.002), False),    # the head takes the gain away
])
def test_the_rule_asks_for_a_gain_without_the_head_and_no_loss_with_it(prompts, topics, met):
    decision = ng.decide([split_report("prompts", *prompts), split_report("topics8", *topics)])
    assert decision["met"] is met
    assert decision["met"] == (decision["above_on_every_split"] and decision["clear_on_one_split"]
                               and decision["above_with_the_head_on_every_split"])
    assert json.loads(json.dumps(decision))["by_split"]["prompts"]["delta_with_the_head"] == prompts[2]


def test_the_rule_is_applied_to_one_candidate_on_two_splits():
    with pytest.raises(ValueError, match="two or more splits"):
        ng.decide([split_report("prompts", 0.008, 0.002, 0.006)])
    with pytest.raises(ValueError, match="differ in matrix_sha256"):
        ng.decide([split_report("prompts", 0.008, 0.002, 0.006), split_report("topics8", 0.003, 0.001, 0.002, matrix_sha256="n")])
