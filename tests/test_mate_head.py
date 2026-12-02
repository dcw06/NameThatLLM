"""The head as a submission runs it: fit on every official passage, a test passage read
against the mate its text finds, zeros for a passage without one."""

import json

import numpy as np
import pandas as pd
import pytest
from test_prompt_mates import setting, worded

from ntl import mate_head
from ntl.constants import LABELS
from ntl.data import fingerprint_frame
from ntl.pool_pretrain import targets_of


def recipe_for(official, **changes):
    return {"schema_version": 1, "kind": mate_head.RECIPE_KIND, "labels": list(LABELS), "source": "frozen",
            "weight": 0.25, "c": 0.1, "components": 20, "pairing": "margin", "margin": mate_head.MARGIN,
            "train_fingerprint": fingerprint_frame(official),
            "check": {"kind": "fitted-pairs", "min_balanced_accuracy": 0.6}, **changes}


def case():
    """Official passages with features in which the prompt is loud and the author quiet, and
    texts that name their prompt. The test holds two passages of each of twenty other prompts
    and one passage of each of four more."""
    everything, (_, truth, _, features) = worded(40), setting(prompts=40)
    count, rng, rows = 16 * len(LABELS), np.random.default_rng(0), []
    for prompt in range(16, 40):
        picked = prompt * len(LABELS) + rng.choice(len(LABELS), size=2, replace=False)
        rows += picked.tolist() if prompt < 36 else picked[:1].tolist()
    rows = np.asarray(rows)
    test = pd.DataFrame({"id": [f"t{index:03d}" for index in range(len(rows))], "text": everything["text"].to_numpy()[rows]})
    return everything.iloc[:count].reset_index(drop=True), features[:count], test, features[rows], truth[rows]


def copies(official):
    """A rehearsal: copies of two passages of every official prompt, and the rows they copy."""
    rng = np.random.default_rng(1)
    rows = np.concatenate([prompt * len(LABELS) + rng.choice(len(LABELS), size=2, replace=False)
                           for prompt in range(len(official) // len(LABELS))])
    ids = [f"r{index:03d}" for index in range(len(rows))]
    return rows, pd.DataFrame({"id": ids, "text": official["text"].to_numpy()[rows]}), official["id"].to_numpy()[rows].tolist()


def test_a_kept_mate_is_clearly_the_nearest_text_and_not_a_copy():
    texts = ["red fox jumps", "red fox sleeps", "blue whale sings", "blue whale sings", "green parrot talks loudly",
             "grey heron wades slowly east", "grey heron wades slowly west", "grey heron wades slowly north"]
    found, gap = mate_head.found_mates(texts)
    assert found[:4].tolist() == [1, 0, 3, 2] and found[4] == mate_head.NO_MATE
    kept = mate_head.kept_mates(texts)
    assert kept[:2].tolist() == [1, 0]                                   # a mate
    assert (kept[2:5] == mate_head.NO_MATE).all()                        # a copy of itself, and a text alone
    assert (kept[5:] == mate_head.NO_MATE).all() and gap[5:].max() < mate_head.MARGIN   # three equally near
    # One text, or none, has no mate.
    assert mate_head.found_mates(["red fox jumps"])[0].tolist() == [mate_head.NO_MATE]
    assert mate_head.kept_mates(["red fox jumps"]).tolist() == [mate_head.NO_MATE] and len(mate_head.kept_mates([])) == 0
    assert mate_head.kept_mates(["red fox jumps", "red fox sleeps", "blue whale sings"]).tolist() == [1, 0, mate_head.NO_MATE]
    # Texts are taken a few at a time: the same mates.
    whole = mate_head.found_mates(texts)
    try:
        mate_head.NEIGHBOUR_ROWS = 3
        pieces = mate_head.found_mates(texts)
    finally:
        mate_head.NEIGHBOUR_ROWS = 2000
    assert np.array_equal(whole[0], pieces[0]) and np.array_equal(whole[1], pieces[1])


def test_the_head_scores_a_test_passage_against_its_found_mate_and_leaves_the_others_alone():
    official, features, test, test_features, truth = case()
    recipe = recipe_for(official)
    scores, report = mate_head.score(official, features, test, test_features, recipe)
    mates = mate_head.kept_mates(test["text"].tolist())
    mated = mates != mate_head.NO_MATE
    assert scores.shape == (len(test), len(LABELS)) and mated[:40].all() and not mated[40:].any()
    assert report["with_a_mate"] == int(mated.sum()) and report["rows"] == len(test)
    assert (scores[~mated] == 0).all() and (scores[mated].argmax(axis=1) == truth[mated]).mean() > 0.9
    assert np.allclose(np.exp(scores[mated] / recipe["weight"]).sum(axis=1), 1.0)
    # A rehearsal names the official passage each row copies: the checks are in the report.
    rows, rehearsal, sources = copies(official)
    _, report = mate_head.score(official, features, rehearsal, features[rows], recipe, sources)
    fitted = report["fitted"]
    assert report["with_a_mate"] == len(rows)
    assert fitted["passed"] and fitted["balanced_accuracy"] > 0.9 and fitted["same_prompt_share"] == 1.0
    assert fitted["rehearsal_balanced_accuracy"] > 0.9
    # A head that should know its passages far better than it does stops the run.
    strict = recipe_for(official, check={"kind": "fitted-pairs", "min_balanced_accuracy": 1.01})
    assert not mate_head.score(official, features, rehearsal, features[rows], strict, sources)[1]["fitted"]["passed"]
    # Sources of other prompts: the mates found are then not of the passage's prompt.
    monkey = mate_head.MIN_MATED
    try:
        mate_head.MIN_MATED = 10
        wrong = np.roll(np.asarray(sources), 1).tolist()
        other = mate_head.score(official, features, rehearsal, features[rows], recipe, wrong)[1]["fitted"]
        assert other["same_prompt_share"] < 0.6 and not other["passed"]
        assert mate_head.score(official, features, rehearsal, features[rows], recipe, sources)[1]["fitted"]["passed"]
    finally:
        mate_head.MIN_MATED = monkey
    with pytest.raises(ValueError, match="other official passages"):     # a prompt fewer than the recipe's
        mate_head.score(official.iloc[len(LABELS):], features[len(LABELS):], test, test_features, recipe)
    with pytest.raises(ValueError, match="other official passages"):
        mate_head.score(official, features[:-1], test, test_features, recipe)
    with pytest.raises(ValueError, match="one row of features per test passage"):
        mate_head.score(official, features, test, test_features[:-1], recipe)
    with pytest.raises(ValueError, match="Not a frozen recipe"):
        mate_head.score(official, features, test, test_features, dict(recipe, pairing="nearest"))


def test_the_command_reads_frozen_archives_or_the_members_and_saves_scores_in_test_order(tmp_path):
    official, features, test, test_features, _ = case()
    official.to_csv(tmp_path / "train.csv", index=False)
    test.to_csv(tmp_path / "test.csv", index=False)
    (tmp_path / "recipe.json").write_text(json.dumps(recipe_for(official)))
    np.savez(tmp_path / "train.npz", ids=official["id"].to_numpy().astype(str), embeddings=features.astype(np.float32))
    np.savez(tmp_path / "test.npz", ids=test["id"].to_numpy().astype(str), embeddings=test_features.astype(np.float32))
    arguments = ["--train", str(tmp_path / "train.csv"), "--test", str(tmp_path / "test.csv"),
                 "--recipe", str(tmp_path / "recipe.json"), "--output", str(tmp_path / "head.npz"),
                 "--report", str(tmp_path / "head.json")]
    frozen = ["--train-features", str(tmp_path / "train.npz"), "--test-features", str(tmp_path / "test.npz")]
    assert mate_head.main([*arguments, *frozen]) == 0
    scores = mate_head.read_scores(tmp_path / "head.npz", test["id"].tolist())
    report = json.loads((tmp_path / "head.json").read_text())
    assert report["with_a_mate"] == int((scores != 0).any(axis=1).sum()) == 40 and "fitted" not in report
    with pytest.raises(ValueError, match="other test passages"):
        mate_head.read_scores(tmp_path / "head.npz", test["id"].tolist()[::-1])
    with pytest.raises(ValueError, match="other passages, or in another order"):
        mate_head.main([*arguments, "--train-features", str(tmp_path / "test.npz"), "--test-features", str(tmp_path / "test.npz")])
    with pytest.raises(ValueError, match="needs the official and the test"):
        mate_head.main(arguments)
    # The members' features: each archive holds the official passages and then the test.
    (tmp_path / "recipe.json").write_text(json.dumps(recipe_for(official, source="members")))
    half = features.shape[1] // 2
    both = np.vstack([features, test_features])
    ids = np.asarray(official["id"].tolist() + test["id"].tolist()).astype(str)
    for index, part in enumerate((both[:, :half], both[:, half:])):
        np.savez(tmp_path / f"member-{index}.npz", ids=ids, features=part.astype(np.float16))
    assert mate_head.main([*arguments, "--member-features", str(tmp_path / "member-0.npz"),
                           str(tmp_path / "member-1.npz")]) == 0
    again = mate_head.read_scores(tmp_path / "head.npz", test["id"].tolist())
    assert (again.argmax(axis=1) == scores.argmax(axis=1))[(scores != 0).any(axis=1)].mean() > 0.9
    # A rehearsal whose check fails ends the command.
    rows, rehearsal, sources = copies(official)
    rehearsal.to_csv(tmp_path / "test.csv", index=False)
    pd.DataFrame({"id": rehearsal["id"], "source_id": sources}).to_csv(tmp_path / "sources.csv", index=False)
    np.savez(tmp_path / "test.npz", ids=rehearsal["id"].to_numpy().astype(str),
             embeddings=features[rows].astype(np.float32))
    (tmp_path / "recipe.json").write_text(json.dumps(recipe_for(official)))
    assert mate_head.main([*arguments, *frozen, "--sources", str(tmp_path / "sources.csv")]) == 0
    assert json.loads((tmp_path / "head.json").read_text())["fitted"]["passed"]
    (tmp_path / "recipe.json").write_text(json.dumps(recipe_for(
        official, check={"kind": "fitted-pairs", "min_balanced_accuracy": 1.01})))
    with pytest.raises(SystemExit, match="does not know the official passages"):
        mate_head.main([*arguments, *frozen, "--sources", str(tmp_path / "sources.csv")])


def test_the_targets_are_the_labels_in_their_order():
    official = worded(2)
    assert np.array_equal(mate_head.targets(official), targets_of(official))
