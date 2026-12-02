"""The head reads the difference between two passages of one prompt; its weight and its
regularization are chosen by fold from the other folds, and at weight 0 nothing changes."""

import json

import numpy as np
import pandas as pd
import pytest
from test_glm_likelihood import official_frame

from ntl import glm_likelihood as gl
from ntl import mate_head
from ntl import prompt_mates as pm
from ntl.constants import LABELS
from ntl.data import write_probabilities
from ntl.pool_pretrain import targets_of

STAGE = {"glm_weight": 1.0, "select": gl.SELECT, "cover": 0.5}
UNIFORM = np.full(len(LABELS), 1 / len(LABELS))


def setting(prompts=20, seed=0, width=40):
    """Features in which the prompt is loud and the author is quiet: a passage on its own
    says little about its author, and the difference of two passages of a prompt says it."""
    official, rng = official_frame(prompts), np.random.default_rng(seed)
    truth = targets_of(official)
    prompt_index = official["prompt_id"].str[1:].astype(int).to_numpy()
    authors = rng.normal(size=(len(LABELS), width))
    topics = 20.0 * rng.normal(size=(prompts, width))
    features = topics[prompt_index] + authors[truth] + 0.3 * rng.normal(size=(len(truth), width))
    return official, truth, prompt_index % 5, features


def test_true_mates_pair_the_passages_of_a_prompt_and_leave_an_odd_one_alone():
    prompts = np.array(["a"] * 4 + ["b"] * 3 + ["c"] * 2)
    mates = pm.true_mates(prompts, np.random.default_rng(0))
    paired = np.flatnonzero(mates != pm.NO_MATE)
    assert len(paired) == 8 and (mates[4:7] == pm.NO_MATE).sum() == 1
    assert np.array_equal(mates[mates[paired]], paired) and (mates[paired] != paired).all()
    assert (prompts[mates[paired]] == prompts[paired]).all()
    assert np.array_equal(mates, pm.true_mates(prompts, np.random.default_rng(0)))
    assert any(not np.array_equal(mates, pm.true_mates(prompts, np.random.default_rng(seed))) for seed in range(1, 6))


def test_the_differences_are_every_ordered_pair_inside_a_prompt():
    projected = np.arange(10.0).reshape(5, 2)
    pairs, labels = pm.differences(projected, np.array([3, 4, 5, 6, 7]), np.array(["a", "a", "a", "b", "b"]))
    assert pairs.shape == (3 * 2 + 2 * 1, 2) and sorted(labels) == [3, 3, 4, 4, 5, 5, 6, 7]
    assert np.allclose(pairs.sum(axis=0), 0.0)                       # each pair is there in both orders
    assert {tuple(row) for row in pairs[labels == 6]} == {(-2.0, -2.0)}  # passage 3 minus passage 4


def test_a_projected_difference_is_the_difference_of_two_projected_passages():
    _, _, _, features = setting()
    prompts = np.repeat(np.arange(20), len(LABELS))
    projection = pm.fit_projection(features, prompts, components=8)
    assert projection.basis.shape == (features.shape[1], 8)
    assert np.allclose(projection(features[3] - features[7]), projection(features[3]) - projection(features[7]))
    # A feature that never varies inside a prompt is left as it is instead of divided by zero.
    constant = np.hstack([features, np.repeat(np.arange(20.0), len(LABELS))[:, None]])
    assert pm.fit_projection(constant, prompts, components=8).scale[-1] == 1.0


def test_the_head_names_the_author_from_a_difference_where_a_passage_alone_does_not():
    official, truth, folds, features = setting()
    prompts = official["prompt_id"].to_numpy()
    mates = [pm.true_mates(prompts, np.random.default_rng(1))]
    scores = pm.heads_out_of_fold(features, truth, prompts, folds, mates, components=20, c_grid=(0.1,))[0.1][0]
    assert np.allclose(np.exp(scores).sum(axis=1), 1.0)
    assert (scores.argmax(axis=1) == truth).mean() > 0.9
    # With a mate from another prompt the topics no longer cancel, and the head is lost.
    wrong = np.roll(np.arange(len(truth)), len(LABELS))
    lost = pm.heads_out_of_fold(features, truth, prompts, folds, [wrong], components=20, c_grid=(0.1,))[0.1][0]
    assert (lost.argmax(axis=1) == truth).mean() < 0.5
    # A passage without a mate gets a row of zeros.
    alone = mates[0].copy()
    alone[:5] = pm.NO_MATE
    partly = pm.heads_out_of_fold(features, truth, prompts, folds, [alone], components=20, c_grid=(0.1,))[0.1][0]
    assert (partly[:5] == 0).all() and np.array_equal(partly[5:], scores[5:])
    with pytest.raises(ValueError, match="every class"):
        pm.fit_head(np.zeros((4, 2)), np.array([0, 1, 2, 3]), 0.1)


def test_the_head_enters_in_log_space_and_a_passage_without_a_mate_keeps_its_scores():
    rng = np.random.default_rng(0)
    system = rng.dirichlet(np.ones(len(LABELS)), size=6)
    head_log = np.log(rng.dirichlet(np.ones(len(LABELS)), size=6))
    head_log[4:] = 0.0
    assert pm.with_head(system, head_log, 0.0) is system
    mixed = pm.with_head(system, head_log, 0.5)
    assert np.allclose(mixed.sum(axis=1), 1.0) and np.array_equal(mixed[4:], system[4:])
    expected = system[:4] * np.exp(0.5 * head_log[:4])
    assert np.allclose(mixed[:4], expected / expected.sum(axis=1, keepdims=True))


def test_a_fold_takes_its_option_from_the_other_folds_and_ties_keep_the_earlier():
    truth = np.tile(np.arange(len(LABELS)), 10)
    folds = np.repeat(np.arange(5), 2 * len(LABELS))
    wrong = (truth + 1) % len(LABELS)
    half = np.stack([np.where(np.arange(len(truth)) % 2 == 0, truth, wrong)] * 3)
    elsewhere = np.stack([np.where(folds == 0, wrong, truth)] * 3)
    labels, chosen = pm.cross_fitted(truth, {(0.0, None): half, (0.5, 0.1): elsewhere}, folds)
    assert chosen == [(0.5, 0.1)] * 5 and np.array_equal(labels, elsewhere)
    only_there = np.stack([np.where(folds == 0, truth, wrong)] * 3)
    labels, chosen = pm.cross_fitted(truth, {(0.0, None): half, (0.5, 0.1): only_there}, folds)
    assert chosen[0] == (0.0, None) and np.array_equal(labels[:, folds == 0], half[:, folds == 0])
    assert pm.cross_fitted(truth, {(0.0, None): half, (0.25, 0.1): half.copy()}, folds)[1] == [(0.0, None)] * 5
    assert pm.OPTIONS[0] == (0.0, None) and len(pm.OPTIONS) == 1 + (len(pm.WEIGHTS) - 1) * len(pm.C_GRID)
    assert list(pm.OPTIONS[1:3]) == [(0.25, pm.C_GRID[0]), (0.25, pm.C_GRID[1])]


def test_the_candidate_gains_where_the_system_is_unsure_and_the_reference_is_the_system():
    official, truth, folds, features = setting()
    prompts, rng = official["prompt_id"].to_numpy(), np.random.default_rng(2)
    # A system that is right on half of the passages, without conviction.
    named = np.where(rng.random(len(truth)) < 0.5, truth, (truth + 1) % len(LABELS))
    system = 0.3 * np.eye(len(LABELS))[named] + 0.7 * UNIFORM
    silent = np.full((len(truth), len(LABELS)), -np.log(len(LABELS)))
    mates = [pm.true_mates(prompts, rng) for _ in range(3)]
    report = pm.compare(official, folds, system, silent, features, mates, components=20, samples=200, **STAGE)
    reference = report["systems"]["reference"]["balanced_accuracy"]
    assert reference == pytest.approx((named == truth).reshape(-1, len(LABELS)).mean(axis=0).mean())
    assert report["candidate_by_option_all_rows"]["reference"] == reference
    assert report["pairings"] == 3 and report["with_a_mate"] == 1.0 and len(report["option_by_fold"]) == 5
    assert "reference" not in report["option_by_fold"]
    change = report["comparisons"]["candidate_minus_reference"]
    assert change["balanced_accuracy_delta"] > 0.3 and change["delta_95_interval"][0] > 0
    assert change["balanced_accuracy_delta"] == pytest.approx(
        report["systems"]["candidate"]["balanced_accuracy"] - reference)
    assert max(report["head_alone_on_paired_rows"].values()) > 0.9
    assert set(report["systems"]["candidate"]["recall"]) == set(LABELS)
    nobody = [np.full(len(truth), pm.NO_MATE)]
    with pytest.raises(ValueError, match="no passage has a mate"):
        pm.compare(official, folds, system, silent, features, nobody, components=20, samples=200, **STAGE)
    # With a mate for one prompt in twenty, the head can move the score by little.
    one = mates[0].copy()
    one[len(LABELS):] = pm.NO_MATE                      # only the first prompt's passages have a mate
    report = pm.compare(official, folds, system, silent, features, [one], components=20, samples=200, **STAGE)
    assert report["with_a_mate"] == pytest.approx(1 / 20)
    assert abs(report["comparisons"]["candidate_minus_reference"]["balanced_accuracy_delta"]) < 0.05


def ceiling(split, delta, low, high, **changes):
    return {"kind": "ceiling", "split": split, "pair_recipe_sha256": "p", "features_sha256": "f", "pairings": 20,
            "options": ["reference"], "option_by_fold": ["weight=0.5,c=0.01"] * 5,
            "systems": {"reference": {"balanced_accuracy": 0.67}, "candidate": {"balanced_accuracy": 0.67 + delta}},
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
    decision = pm.decide([ceiling("prompts", *prompts), ceiling("topics8", *topics)])
    assert decision["met"] is met and set(decision["by_split"]) == {"prompts", "topics8"}
    assert decision["met"] == (decision["above_on_every_split"] and decision["clear_on_one_split"])


def test_the_rule_is_applied_to_one_candidate_on_two_splits():
    with pytest.raises(ValueError, match="two or more splits"):
        pm.decide([ceiling("prompts", 0.01, 0.002, 0.02)])
    with pytest.raises(ValueError, match="two or more splits"):
        pm.decide([ceiling("prompts", 0.01, 0.002, 0.02), ceiling("prompts", 0.01, 0.002, 0.02)])
    with pytest.raises(ValueError, match="differ in features_sha256"):
        pm.decide([ceiling("prompts", 0.01, 0.002, 0.02), ceiling("topics8", 0.01, 0.002, 0.02, features_sha256="g")])


# Step 2: simulated test sets, mates found by text, passages without one.

def worded(prompts=20):
    """Official passages whose text names the prompt three times and the author once, so that
    a passage's nearest text is one of its own prompt."""
    official = official_frame(prompts)
    number, author = official["prompt_id"].str[1:].astype(int), targets_of(official)
    official["text"] = [f"topic{p}a topic{p}b topic{p}c author{a}" for p, a in zip(number, author)]
    return official


def pool_frame(prompts=40):
    """Three passages by three models for each prompt, four words each like the official ones."""
    rows = [{"id": f"pool-{prompt:03d}-{index}", "text": f"pool{prompt}a pool{prompt}b pool{prompt}c model{index}",
             "model": LABELS[index], "prompt_canon": f"q{prompt:03d}", "max_sim_train_prompt": 0.1, "max_cos_train": 0.1}
            for prompt in range(prompts) for index in range(3)]
    return pd.DataFrame(rows)


def test_the_distractors_are_pairs_of_one_prompt_by_two_models_and_then_single_passages():
    official, pool = worded(), pool_frame()
    pool.loc[pool["prompt_canon"] == "q000", "max_sim_train_prompt"] = 0.5      # near an official prompt
    pool.loc[pool["prompt_canon"] == "q001", "max_cos_train"] = 0.5             # near an official passage
    pool.loc[pool["prompt_canon"] == "q002", "text"] += " and far too many words"
    pool.loc[pool["prompt_canon"] == "q003", "prompt_canon"] = ""               # no known prompt
    pool.loc[pool["prompt_canon"] == "q004", "model"] = LABELS[0]               # one model: never a pair
    pool.loc[pool["id"] == "pool-005-0", "text"] = official["text"].iloc[0]     # an official passage
    chosen = pm.select_distractors(pool, official, pairs=10, singles=20, seed=1)
    assert len(chosen) == 40 and chosen["id"].is_unique and pm.pair_prompts(chosen) == 10
    first, second = chosen.iloc[0:20:2], chosen.iloc[1:20:2]
    assert (first["prompt_canon"].to_numpy() == second["prompt_canon"].to_numpy()).all()
    assert (first["model"].to_numpy() != second["model"].to_numpy()).all()
    assert chosen["prompt_canon"].nunique() == 30 and "q004" not in set(first["prompt_canon"])
    assert not set(chosen["prompt_canon"]) & {"q000", "q001", "q002", ""} and "pool-005-0" not in set(chosen["id"])
    assert chosen.equals(pm.select_distractors(pool, official, pairs=10, singles=20, seed=1))
    assert not chosen.equals(pm.select_distractors(pool, official, pairs=10, singles=20, seed=2))
    with pytest.raises(ValueError, match="that many eligible prompts"):
        pm.select_distractors(pool, official, pairs=10, singles=30, seed=1)
    with pytest.raises(ValueError, match="pairs of one prompt followed by single"):
        pm.pair_prompts(chosen.iloc[::-1])


def test_a_round_puts_every_pair_and_single_passage_of_a_prompt_in_another_set():
    prompts = np.array([f"p{index:02d}" for index in range(4) for _ in range(18)] + ["p04"] * 17)
    sets, mates = pm.deal(prompts, 4, np.random.default_rng(0))
    paired = np.flatnonzero(mates != pm.NO_MATE)
    assert np.array_equal(mates[mates[paired]], paired) and (prompts[mates[paired]] == prompts[paired]).all()
    assert np.array_equal(sets[mates[paired]], sets[paired])
    for prompt, units in (("p00", 14), ("p04", 13)):
        rows = prompts == prompt
        assert (mates[rows] != pm.NO_MATE).sum() == 8 and sorted(set(sets[rows])) == list(range(units))
        assert np.bincount(sets[rows]).max() == 2 and (np.bincount(sets[rows]) == 2).sum() == 4
    # Nine pairs: an 18-passage prompt has no single passage, and the 17-passage prompt has one.
    sets, mates = pm.deal(prompts, 9, np.random.default_rng(0))
    assert (mates[:72] != pm.NO_MATE).all() and (mates[72:] == pm.NO_MATE).sum() == 1 and sets.max() == 8


def test_two_texts_are_mates_when_each_is_the_nearest_of_the_other():
    texts = ["red fox jumps", "red fox sleeps", "blue whale sings", "blue whale dives", "green parrot talks loudly"]
    mates, margin = pm.found_mates(texts)
    assert mates.tolist() == [1, 0, 3, 2, pm.NO_MATE] and (margin[:4] > pm.MARGIN).all() and margin[4] == 0
    # Three of one kind: two of them pair up and the third is left out.
    mates, _ = pm.found_mates(["red fox jumps high", "red fox jumps", "red fox sleeps", "blue whale sings"])
    assert mates.tolist() == [1, 0, pm.NO_MATE, pm.NO_MATE]


def test_the_simulated_sets_hold_each_official_passage_once_and_find_its_mate_by_text():
    official = worded()
    distractors = pm.select_distractors(pool_frame(60), official, pairs=30, singles=30, seed=0)
    mates = pm.simulate(official, distractors, 9, rounds=2, size=60, seed=3)
    true, found = mates["true"], mates["found"]
    assert true.shape == found.shape == mates["margin"].shape == (2, len(official))
    assert (true != pm.NO_MATE).all() and np.array_equal(found, true) and mates["margin"].all()
    assert not np.array_equal(true[0], true[1])
    # Two pairs and fourteen single passages per prompt: a single passage has no mate of its prompt.
    mates = pm.simulate(official, distractors, 2, rounds=1, size=60, seed=3)
    true, found = mates["true"][0], mates["found"][0]
    has = true != pm.NO_MATE
    assert has.mean() == pytest.approx(4 / 18) and np.array_equal(found[has], true[has])
    given = np.flatnonzero(~has & (found != pm.NO_MATE))
    prompts = official["prompt_id"].to_numpy()
    assert all(found[row] >= len(official) or prompts[found[row]] != prompts[row] for row in given)
    with pytest.raises(ValueError, match="too few distractors"):
        pm.simulate(official, distractors, 9, rounds=1, size=400, seed=3)


def test_a_fold_keeps_the_head_of_step_1_and_a_mate_can_be_a_distractor():
    official, truth, folds, features = setting()
    prompts = official["prompt_id"].to_numpy()
    mates = pm.true_mates(prompts, np.random.default_rng(1))
    step_1 = pm.heads_out_of_fold(features, truth, prompts, folds, [mates], components=20, c_grid=(0.1,))[0.1][0]
    settings = [(0.5, 0.1)] * 5
    heads = pm.fold_heads(features, None, truth, prompts, folds, settings, components=20)
    assert np.allclose(pm.weighted_head(heads, mates), 0.5 * step_1)
    # The same mates as distractors: copies of the official passages after the official ones.
    heads = pm.fold_heads(features, features.copy(), truth, prompts, folds, settings, components=20)
    assert np.allclose(pm.weighted_head(heads, np.where(mates == pm.NO_MATE, pm.NO_MATE, mates + len(truth))),
                       0.5 * step_1)
    # A fold that kept the reference in step 1 adds nothing.
    kept = [(0.0, None)] + settings[1:]
    scores = pm.weighted_head(pm.fold_heads(features, None, truth, prompts, folds, kept, components=20), mates)
    assert (scores[folds == 0] == 0).all() and np.allclose(scores[folds != 0], 0.5 * step_1[folds != 0])
    assert pm.setting_of("reference") == (0.0, None) and pm.setting_of("weight=0.25,c=0.1") == (0.25, 0.1)


def test_found_mates_are_scored_next_to_the_true_ones_and_a_wrong_mate_costs():
    official, truth, folds, features = setting()
    prompts, rng = official["prompt_id"].to_numpy(), np.random.default_rng(2)
    named = np.where(rng.random(len(truth)) < 0.5, truth, (truth + 1) % len(LABELS))
    system = 0.3 * np.eye(len(LABELS))[named] + 0.7 * UNIFORM
    silent = np.full((len(truth), len(LABELS)), -np.log(len(LABELS)))
    true = np.stack([pm.true_mates(prompts, rng) for _ in range(2)])
    extra, settings = features[::-1].copy(), [(0.5, 0.1)] * 5
    arguments = (official, folds, system, silent, features, extra)
    right = pm.compare_found(*arguments, {"true": true, "found": true, "margin": np.zeros_like(true, dtype=bool)},
                             settings, components=20, samples=200, **STAGE)
    assert right["mates"]["candidate"] == {"true_mate_found": 1.0, "given_a_wrong_mate": 0.0, "single_given_a_mate": None}
    assert right["systems"]["candidate"] == right["systems"]["true_mates"] == right["systems"]["nearest"]
    assert right["systems"]["margin"] == right["systems"]["reference"]         # no mate is kept
    assert right["pairing"] == "nearest" and set(right["mates"]) == {"candidate", "nearest", "margin"}
    # The other pairing makes the mates kept at the margin the candidate: here, none.
    kept = pm.compare_found(*arguments, {"true": true, "found": true, "margin": np.zeros_like(true, dtype=bool)},
                            settings, pairing="margin", components=20, samples=200, **STAGE)
    assert kept["pairing"] == "margin" and kept["systems"]["candidate"] == kept["systems"]["reference"]
    assert kept["systems"]["nearest"] == right["systems"]["candidate"]
    assert kept["comparisons"]["candidate_minus_reference"]["balanced_accuracy_delta"] == 0.0
    with pytest.raises(ValueError, match="pairing is one of"):
        pm.compare_found(*arguments, {"true": true, "found": true, "margin": np.ones_like(true, dtype=bool)},
                         settings, pairing="threshold", components=20, samples=200, **STAGE)
    assert right["comparisons"]["candidate_minus_reference"]["balanced_accuracy_delta"] > 0.3
    assert right["settings_by_fold"] == ["weight=0.5,c=0.1"] * 5 and right["rounds"] == 2 and right["have_a_mate"] == 1.0
    # Every passage given a passage of another prompt: the head no longer helps.
    wrong = np.roll(np.arange(len(truth)), len(LABELS))
    lost = pm.compare_found(*arguments, {"true": true, "found": np.stack([wrong] * 2), "margin": np.ones_like(true, dtype=bool)},
                            settings, components=20, samples=200, **STAGE)
    assert lost["mates"]["candidate"]["given_a_wrong_mate"] == 1.0
    assert lost["systems"]["true_mates"] == right["systems"]["true_mates"]
    assert lost["systems"]["candidate"]["balanced_accuracy"] < right["systems"]["candidate"]["balanced_accuracy"] - 0.2
    assert lost["systems"]["margin"] == lost["systems"]["candidate"]


def found(scenario, split, delta, low=None, **changes):
    low = delta - 0.004 if low is None else low
    return {"kind": "found", "scenario": scenario, "split": split, "pairing": "nearest", "sets_seed": 2026,
            "pair_recipe_sha256": "p", "features_sha256": "f", "distractor_ids_sha256": "d", "rounds": 10,
            "systems": {"reference": {"balanced_accuracy": 0.67}, "candidate": {"balanced_accuracy": 0.67 + delta}},
            "comparisons": {"candidate_minus_reference": {"balanced_accuracy_delta": delta,
                                                          "delta_95_interval": [low, delta + 0.004]}}, **changes}


def reports(a, b=(0.002, 0.001), c=(0.0, 0.0)):
    return [found(scenario, split, delta) for scenario, deltas in (("A", a), ("B", b), ("C", c))
            for split, delta in zip(("prompts", "topics8"), deltas)]


@pytest.mark.parametrize("a, b, c, met", [
    ((0.008, 0.003), (0.002, 0.001), (0.0, 0.0), True),
    ((0.008, 0.003), (-0.002, 0.001), (-0.001, -0.002), True),    # down by the tolerance at most
    ((0.008, 0.003), (0.002, 0.001), (-0.0021, 0.001), False),    # most passages single costs too much
    ((0.008, -0.001), (0.002, 0.001), (0.0, 0.0), False),         # below the reference with a mate for all
    ((0.004, 0.003), (0.002, 0.001), (0.0, 0.0), False),          # half a point on neither split
    ((0.006, 0.003), (0.002, 0.001), (0.0, 0.0), True),
])
def test_the_head_is_built_when_it_gains_with_mates_and_costs_little_without(a, b, c, met):
    decision = pm.decide_found(reports(a, b, c))
    assert decision["met"] is met and set(decision["by_scenario"]) == set(pm.SCENARIOS)
    assert decision["met"] == (decision["gain_when_every_passage_has_a_mate"]
                               and decision["within_tolerance_when_most_are_single"])


def test_the_building_rule_needs_every_scenario_on_every_split_of_one_candidate():
    complete = reports((0.008, 0.003))
    assert pm.decide_found(complete)["met"]
    with pytest.raises(ValueError, match="every scenario"):
        pm.decide_found(complete[:-1])
    with pytest.raises(ValueError, match="every scenario"):
        pm.decide_found([report for report in complete if report["split"] == "prompts"])
    with pytest.raises(ValueError, match="every scenario"):
        pm.decide_found(complete + [complete[0]])
    unclear = [found("A", "prompts", 0.008, low=0.0), found("A", "topics8", 0.003)] + complete[2:]
    assert not pm.decide_found(unclear)["met"]                     # the interval must lie above zero
    with pytest.raises(ValueError, match="differ in distractor_ids_sha256"):
        pm.decide_found(complete[:-1] + [found("C", "topics8", 0.0, distractor_ids_sha256="e")])
    with pytest.raises(ValueError, match="differ in pairing"):      # reports of two candidates
        pm.decide_found(complete[:-1] + [found("C", "topics8", 0.0, pairing="margin")])
    with pytest.raises(ValueError, match="differ in sets_seed"):         # reports on two draws of the sets
        pm.decide_found(complete[:-1] + [found("C", "topics8", 0.0, sets_seed=2027)])


# Step 4: the head on the members' features.

def test_wide_features_are_projected_as_narrow_ones_are(monkeypatch):
    official, truth, folds, features = setting(width=40)
    prompts = official["prompt_id"].to_numpy()
    mates = [pm.true_mates(prompts, np.random.default_rng(1))]
    narrow = pm.heads_out_of_fold(features, truth, prompts, folds, mates, components=20, c_grid=(0.1,))[0.1][0]
    # The same features through the Gram matrix of the passages, and projected in pieces.
    monkeypatch.setattr(mate_head, "WIDE", 0)
    monkeypatch.setattr(mate_head, "PIECE_ABOVE", 0)
    monkeypatch.setattr(mate_head, "PIECE", 7)
    wide = pm.heads_out_of_fold(features.astype(np.float32), truth, prompts, folds, mates, components=20,
                                c_grid=(0.1,))[0.1][0]
    assert np.abs(wide - narrow).max() < 1e-2 and (wide.argmax(axis=1) == narrow.argmax(axis=1)).mean() > 0.99
    projection = pm.fit_projection(features, prompts, components=20)
    assert projection.basis.shape == (40, 20)
    assert np.allclose(projection(features[:9]), np.vstack([projection(features[:5]), projection(features[5:9])]))


def member_archive(path, ids, features, probabilities):
    np.savez(path, ids=np.asarray(ids).astype(str), features=features.astype(np.float16), probabilities=probabilities,
             metadata=np.array(json.dumps({"checkpoint": {"name": path.stem}})))
    return path


def test_the_members_features_lie_side_by_side_official_passages_first(tmp_path):
    official, rng = official_frame(2), np.random.default_rng(0)
    ids, others = official["id"].tolist(), ["d0", "d1", "d2"]
    values = [rng.normal(size=(len(ids) + 3, 6)).astype(np.float16) for _ in range(2)]
    scores = rng.dirichlet(np.ones(len(LABELS)), size=len(ids) + 3)
    paths = [member_archive(tmp_path / f"member{index}.npz", ids + others, value, scores)
             for index, value in enumerate(values)]
    features, extra = pm.read_member_features(paths, official, others)
    assert features.dtype == np.float32 and features.shape == (len(ids), 12) and extra.shape == (3, 12)
    assert np.array_equal(features[:, :6], values[0][:len(ids)]) and np.array_equal(extra[:, 6:], values[1][len(ids):])
    alone, nothing = pm.read_member_features(paths, official)
    assert nothing is None and np.array_equal(alone, features)
    with pytest.raises(ValueError, match="official passages and then the distractors"):
        pm.read_member_features(paths, official, others[::-1])
    with pytest.raises(ValueError, match="official passages and then the distractors"):
        pm.read_member_features(paths, official, others[:2])
    with pytest.raises(ValueError, match="differ in width"):
        pm.read_member_features([paths[0], member_archive(tmp_path / "thin.npz", ids + others, values[1][:, :4], scores)],
                                official, others)


def test_a_member_must_reproduce_the_scores_its_checkpoints_run_recorded(tmp_path):
    official, rng = official_frame(2), np.random.default_rng(0)
    ids = official["id"].tolist()
    scores = rng.dirichlet(np.ones(len(LABELS)), size=len(ids) + 2)
    recorded = write_probabilities(ids, scores[:len(ids)], tmp_path / "official-step000006.parquet")
    assert len(recorded) == len(ids)
    path = member_archive(tmp_path / "member.npz", ids + ["d0", "d1"], rng.normal(size=(len(ids) + 2, 4)), scores)
    reports = pm.members_reproduce([path], [tmp_path / "official-step000006.parquet"], official)
    assert reports[0]["reproduced"] and reports[0]["argmax_agreement"] == 1.0 and reports[0]["rows"] == len(ids)
    assert reports[0]["checkpoint"] == {"name": "member"}
    other = member_archive(tmp_path / "other.npz", ids + ["d0", "d1"], rng.normal(size=(len(ids) + 2, 4)),
                           np.roll(scores, 1, axis=1))
    with pytest.raises(ValueError, match="does not reproduce"):
        pm.members_reproduce([other], [tmp_path / "official-step000006.parquet"], official)
    with pytest.raises(ValueError, match="one table of recorded scores for each member"):
        pm.members_reproduce([path, path], [tmp_path / "official-step000006.parquet"], official)


def heads(a, frozen_a=(0.006, 0.004), **changes):
    members = [dict(report, features_sha256="members", mates_sha256=report["scenario"], **changes) for report in reports(a)]
    frozen = [dict(report, mates_sha256=report["scenario"]) for report in reports(frozen_a)]
    return members, frozen


@pytest.mark.parametrize("a, build", [
    ((0.009, 0.005), "members"),    # above the frozen head on both splits, by 0.2 points on one
    ((0.008, 0.004), "frozen"),     # level on one split
    ((0.007, 0.005), "frozen"),     # above on both, by 0.2 points on neither
    ((0.012, 0.003), "frozen"),     # far ahead on one split and behind on the other
])
def test_the_members_head_is_built_only_when_it_is_ahead_of_the_frozen_one(a, build):
    decision = pm.decide_head(*heads(a))
    assert decision["build"] == build and decision["members_meet_the_rule"]
    assert decision["members_minus_frozen_with_a_mate_for_every_passage"]["prompts"] == pytest.approx(a[0] - 0.006)


def test_the_two_heads_are_compared_on_the_same_sets():
    members, frozen = heads((0.009, 0.005))
    costly = [found("C", report["split"], -0.004, features_sha256="members", mates_sha256="C")
              if report["scenario"] == "C" else report for report in members]
    decision = pm.decide_head(costly, frozen)                       # ahead, and it fails the rule of step 2
    assert decision["build"] == "frozen" and decision["members_ahead"] and not decision["members_meet_the_rule"]
    with pytest.raises(ValueError, match="not scored on the same sets"):
        pm.decide_head([dict(report, mates_sha256="other") for report in members], frozen)
    with pytest.raises(ValueError, match="not scored on the same sets"):
        pm.decide_head(frozen, frozen)                              # one head twice
    with pytest.raises(ValueError, match="every scenario"):
        pm.decide_head(members, frozen[:-1])


# The recipe of the head that a submission runs.

def ceiling_report(**changes):
    by_option = {pm.name_of(option): 0.67 for option in pm.OPTIONS}
    by_option.update({"weight=0.5,c=0.01": 0.69, "weight=0.5,c=0.1": 0.69, "weight=1.0,c=0.001": 0.68})
    return {"kind": "ceiling", "split": "prompts", "features_sha256": "f", "pair_recipe_sha256": "p", "components": 20,
            "candidate_by_option_all_rows": by_option,
            "head_alone_on_paired_rows": {str(c): 0.5 for c in pm.C_GRID}, **changes}


def test_the_frozen_head_takes_the_best_setting_of_the_ceiling_and_must_know_its_passages():
    official, _, _, features = setting()
    pair = {"mix_recipe_sha256": "m", "glm_recipe_sha256": "g"}
    qualified = {"kind": "found", "met": True, "pairing": "margin", "features_sha256": "f"}
    recipe = pm.freeze_head(official, features, "frozen", ceiling_report(), qualified, pair, {"note": "kept"})
    assert (recipe["weight"], recipe["c"]) == (0.5, 0.01)            # the best; a tie keeps the smaller C
    assert recipe["kind"] == mate_head.RECIPE_KIND and recipe["source"] == "frozen" and recipe["margin"] == pm.MARGIN
    assert recipe["components"] == 20 and recipe["pairing"] == "margin" and recipe["validation"] == {"note": "kept"}
    assert (recipe["pair_recipe_sha256"], recipe["mix_recipe_sha256"], recipe["glm_recipe_sha256"]) == ("p", "m", "g")
    check = recipe["check"]
    assert check["min_balanced_accuracy"] == pytest.approx(0.6) and check["fitted_balanced_accuracy"] > 0.9
    assert mate_head.checked(json.loads(json.dumps(recipe)))["train_fingerprint"] == recipe["train_fingerprint"]
    # The head a submission fits from the recipe is the one whose fitted accuracy was recorded.
    projection, head = mate_head.fit(official, features, recipe)
    assert mate_head.fitted_accuracy(official, features, projection, head) == check["fitted_balanced_accuracy"]
    for decision, message in (
            (dict(qualified, met=False), "does not qualify"),             # the rule of step 2 was not met
            (dict(qualified, pairing="nearest"), "does not qualify"),     # met with every found mate, not this pairing
            (dict(qualified, features_sha256="g"), "does not qualify"),   # decided on other features
            ({"kind": "head", "build": "members", "features_sha256": {"members": "f"}}, "does not qualify")):
        with pytest.raises(ValueError, match=message):
            pm.freeze_head(official, features, "frozen", ceiling_report(), decision, pair, {})
    with pytest.raises(ValueError, match="prompts held out"):
        pm.freeze_head(official, features, "frozen", ceiling_report(split="topics8"), qualified, pair, {})
    known = ceiling_report(head_alone_on_paired_rows={str(c): 0.95 for c in pm.C_GRID})
    with pytest.raises(ValueError, match="does not know the passages"):
        pm.freeze_head(official, features, "frozen", known, qualified, pair, {})
    # The members' head is qualified by the rule of step 4.
    built = {"kind": "head", "build": "members", "features_sha256": {"members": "f", "frozen": "x"}}
    assert pm.freeze_head(official, features, "members", ceiling_report(), built, pair, {})["source"] == "members"
    with pytest.raises(ValueError, match="does not qualify"):
        pm.freeze_head(official, features, "members", ceiling_report(), dict(built, build="frozen"), pair, {})
    with pytest.raises(ValueError, match="does not qualify"):
        pm.freeze_head(official, features, "members", ceiling_report(), qualified, pair, {})
