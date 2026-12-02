"""The head on pairs of passages of one prompt, as a submission runs it (docs/prompt-mates.md).

The head reads the difference between the features of two passages of one prompt. It is fit
on every official passage. A test passage's mate is found from the test's texts alone: its
nearest neighbour by TF-IDF cosine similarity when each is the other's nearest and it is
clearly nearer than the second. The head's log-probabilities, times the recipe's weight, are
added to the log of the system's mix before the GLM likelihood stage; a passage without a mate
gets a row of zeros. `ntl.prompt_mates` holds the comparisons that chose the recipe.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

from .constants import LABELS
from .data import fingerprint_frame, read_test, read_train
from .glm_likelihood import FLOOR

COMPONENTS = 256
NO_MATE = -1
# A found mate is kept when it is nearer than the second neighbour by this much.
MARGIN = 0.02
# Features far wider than there are training passages (the members' 65,536 values): their
# principal directions come from the passages' Gram matrix, and they are projected in pieces.
WIDE = 8
PIECE_ABOVE, PIECE = 100_000_000, 256
# Nearest neighbours are taken for this many texts at a time.
NEIGHBOUR_ROWS = 2000
RECIPE_KIND = "prompt-mate-head-recipe"
SOURCES = ("frozen", "members")
# A visible run's checks. The head names the official passages it was fit on, each read
# against a true mate, far better than it names held-out ones. And among copies of official
# passages, the mate it finds for a passage is of that passage's prompt.
FITTED_MARGIN = 0.10
FITTED_PAIRINGS = 5
MIN_SAME_PROMPT = 0.90
MIN_MATED = 50


@dataclass(frozen=True)
class Projection:
    """From features to the directions the head reads. A difference of two projected passages
    is the projected difference: the centring of the fit cancels."""
    scale: np.ndarray   # per feature
    basis: np.ndarray   # features x components

    def __call__(self, features: np.ndarray) -> np.ndarray:
        if features.size <= PIECE_ABOVE:
            return (features / self.scale) @ self.basis
        return np.vstack([(features[start:start + PIECE] / self.scale) @ self.basis
                          for start in range(0, len(features), PIECE)])


def fit_projection(features: np.ndarray, prompts: np.ndarray, components: int = COMPONENTS) -> Projection:
    """Features centred on their prompt's mean and divided by their standard deviation, then
    the first principal directions of the result."""
    centred = np.asarray(features, dtype=np.float64).copy()
    for prompt in np.unique(prompts):
        rows = prompts == prompt
        centred[rows] -= centred[rows].mean(axis=0)
    scale = centred.std(axis=0)
    scale[scale == 0] = 1.0
    centred /= scale
    if centred.shape[1] > WIDE * centred.shape[0]:
        values, vectors = np.linalg.eigh(centred @ centred.T)
        top = np.argsort(values)[::-1][:components]
        return Projection(scale, centred.T @ (vectors[:, top] / np.sqrt(values[top])))
    _, _, directions = np.linalg.svd(centred, full_matrices=False)
    return Projection(scale, directions[:components].T)


def differences(projected: np.ndarray, truth: np.ndarray, prompts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Every ordered pair of two passages of one prompt: the first minus the second, and the
    first one's label."""
    first, second = [], []
    for prompt in np.unique(prompts):
        rows = np.flatnonzero(prompts == prompt)
        left, right = np.meshgrid(rows, rows, indexing="ij")
        keep = left != right
        first.append(left[keep])
        second.append(right[keep])
    first, second = np.concatenate(first), np.concatenate(second)
    return projected[first] - projected[second], truth[first]


@dataclass(frozen=True)
class Head:
    spread: np.ndarray        # per component: the differences' standard deviation
    coefficients: np.ndarray  # classes x components
    intercept: np.ndarray

    def log_probabilities(self, projected: np.ndarray, mates: np.ndarray) -> np.ndarray:
        """Log-probabilities in `LABELS` order for the first `len(mates)` passages: those
        that have a mate, and zeros for the others, which adds nothing to a system's scores.
        A mate is a row of `projected`, which may hold more passages than are scored."""
        scores, paired = np.zeros((len(mates), len(LABELS))), np.flatnonzero(mates != NO_MATE)
        values = ((projected[paired] - projected[mates[paired]]) / self.spread) @ self.coefficients.T + self.intercept
        values -= values.max(axis=1, keepdims=True)
        scores[paired] = values - np.log(np.exp(values).sum(axis=1, keepdims=True))
        return scores


def fit_head(pairs: np.ndarray, labels: np.ndarray, c: float) -> Head:
    """A logistic regression over the 18 models on differences scaled to unit variance."""
    if set(labels) != set(range(len(LABELS))):
        raise ValueError("The training differences do not hold every class")
    spread = pairs.std(axis=0)
    spread[spread == 0] = 1.0
    model = LogisticRegression(C=c, max_iter=5000).fit(pairs / spread, labels)  # classes_ is 0..17 in order
    return Head(spread, model.coef_, model.intercept_)


def with_head(system: np.ndarray, head_log: np.ndarray, weight: float) -> np.ndarray:
    """The system's probabilities with `weight` times the head's log-probabilities added in
    log space. A passage whose head row is zero keeps its probabilities."""
    if weight == 0:
        return system
    scores = np.log(np.maximum(system, FLOOR)) + weight * head_log
    scores -= scores.max(axis=1, keepdims=True)
    mixed = np.exp(scores)
    mixed /= mixed.sum(axis=1, keepdims=True)
    return np.where((head_log == 0).all(axis=1, keepdims=True), system, mixed)


def found_mates(texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """A mate for each text from the texts alone: its nearest neighbour by TF-IDF cosine
    similarity (words and word pairs, fit on these texts) when each is the other's nearest,
    else `NO_MATE`. Also returns how much nearer the nearest neighbour is than the second."""
    if len(texts) < 2:
        return np.full(len(texts), NO_MATE), np.zeros(len(texts))
    matrix = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform(texts)
    nearest, gap = np.empty(len(texts), dtype=int), np.empty(len(texts))
    for start in range(0, len(texts), NEIGHBOUR_ROWS):
        rows = np.arange(start, min(start + NEIGHBOUR_ROWS, len(texts)))
        similarity = (matrix[rows] @ matrix.T).toarray()
        similarity[rows - start, rows] = -1.0
        nearest[rows] = similarity.argmax(axis=1)
        top = np.partition(similarity, -2, axis=1)[:, -2:]
        gap[rows] = top[:, 1] - top[:, 0]
    mutual = nearest[nearest] == np.arange(len(texts))
    return np.where(mutual, nearest, NO_MATE), gap


def read_member_features(paths: list[Path], official: pd.DataFrame, distractor_ids: list[str] | None = None,
                         ) -> tuple[np.ndarray, np.ndarray | None]:
    """The members' features side by side (float32): the official passages in their order
    and, when their ids are given, the distractors. Each archive of `ntl.mate_features` holds
    the official passages first and then the distractors."""
    ids = official["id"].astype(str).tolist() + list(distractor_ids or [])
    stacked, width = None, None
    for index, path in enumerate(paths):
        archive = np.load(path, allow_pickle=False)
        held = [str(value) for value in archive["ids"]]
        if held[:len(ids)] != ids or (distractor_ids is not None and len(held) != len(ids)):
            raise ValueError(f"{path} does not hold the official passages and then the distractors, in their order")
        part = archive["features"]
        if stacked is None:
            width = part.shape[1]
            stacked = np.empty((len(ids), width * len(paths)), dtype=np.float32)
        if part.shape[1] != width:
            raise ValueError("The members' features differ in width")
        stacked[:, index * width:(index + 1) * width] = part[:len(ids)]
    if stacked is None or not np.isfinite(stacked).all():
        raise ValueError("The members' features are missing or not finite")
    return stacked[:len(official)], (None if distractor_ids is None else stacked[len(official):])


def true_mates(prompts: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A mate for every passage: each prompt's passages in random pairs. A prompt with an odd
    number of passages leaves one of them with `NO_MATE`."""
    mates = np.full(len(prompts), NO_MATE)
    for prompt in np.unique(prompts):
        rows = rng.permutation(np.flatnonzero(prompts == prompt))
        even = len(rows) - len(rows) % 2
        mates[rows[0:even:2]], mates[rows[1:even:2]] = rows[1:even:2], rows[0:even:2]
    return mates


def kept_mates(texts: list[str], margin: float = MARGIN) -> np.ndarray:
    """The mate a submission reads each text against: found by `found_mates`, nearer than the
    second neighbour by `margin`, and not the same text again, which says nothing of a prompt."""
    mate, gap = found_mates(texts)
    words = np.asarray(texts, dtype=object)
    paired = np.flatnonzero((mate != NO_MATE) & (gap >= margin))
    paired = paired[words[paired] != words[mate[paired]]]
    kept = np.full(len(texts), NO_MATE)
    kept[paired] = mate[paired]
    return kept


def targets(frame: pd.DataFrame) -> np.ndarray:
    return frame["model"].map({label: index for index, label in enumerate(LABELS)}).to_numpy()


def checked(recipe: dict) -> dict:
    if (recipe.get("kind") != RECIPE_KIND or recipe.get("labels") != list(LABELS) or recipe.get("source") not in SOURCES
            or not recipe.get("weight", 0) > 0 or not recipe.get("c", 0) > 0 or recipe.get("pairing") != "margin"
            or not recipe.get("margin", 0) > 0 or not recipe.get("components", 0) > 0):
        raise ValueError("Not a frozen recipe of the prompt-mate head for these labels")
    return recipe


def fit(official: pd.DataFrame, features: np.ndarray, recipe: dict) -> tuple[Projection, Head]:
    """The recipe's head, fit on every official passage."""
    if checked(recipe)["train_fingerprint"] != fingerprint_frame(official) or len(features) != len(official):
        raise ValueError("The recipe was frozen for other official passages, or the features are of other passages")
    truth, prompts = targets(official), official["prompt_id"].to_numpy()
    projection = fit_projection(features, prompts, recipe["components"])
    pairs, labels = differences(projection(features), truth, prompts)
    return projection, fit_head(pairs, labels, recipe["c"])


def fitted_accuracy(official: pd.DataFrame, features: np.ndarray, projection: Projection, head: Head,
                    pairings: int = FITTED_PAIRINGS, seed: int = 2026) -> float:
    """Balanced accuracy of the head alone on the official passages it was fit on, each read
    against a true mate, averaged over random pairings."""
    truth, prompts, rng = targets(official), official["prompt_id"].to_numpy(), np.random.default_rng(seed)
    projected, values = projection(features), []
    for _ in range(pairings):
        mates = true_mates(prompts, rng)
        rows = mates != NO_MATE
        values.append(balanced_accuracy_score(truth[rows], head.log_probabilities(projected, mates)[rows].argmax(axis=1)))
    return float(np.mean(values))


def score(official: pd.DataFrame, features: np.ndarray, test: pd.DataFrame, test_features: np.ndarray,
          recipe: dict, sources: list[str] | None = None) -> tuple[np.ndarray, dict]:
    """The head's log-probabilities times the recipe's weight for every test passage, and
    zeros for a passage without a mate. `sources` names, for every test row, the official
    passage it is a copy of (a rehearsal): then the report also holds the visible run's checks."""
    if len(test_features) != len(test):
        raise ValueError("Expected one row of features per test passage")
    projection, head = fit(official, features, recipe)
    mates = kept_mates(test["text"].tolist(), recipe["margin"])
    alone = head.log_probabilities(projection(test_features), mates)
    mated = mates != NO_MATE
    report = {"rows": len(test), "with_a_mate": int(mated.sum()), "share_with_a_mate": float(mated.mean()),
              "source": recipe["source"], "weight": recipe["weight"], "c": recipe["c"], "margin": recipe["margin"]}
    if sources is not None:
        if len(sources) != len(test):
            raise ValueError("Expected one source passage per test row")
        by_id = official.set_index(official["id"].astype(str))
        prompts = by_id["prompt_id"].loc[sources].to_numpy()
        truth = targets(by_id.loc[sources])
        check = recipe["check"]
        report["fitted"] = {
            "balanced_accuracy": fitted_accuracy(official, features, projection, head),
            "min_balanced_accuracy": check["min_balanced_accuracy"],
            "same_prompt_share": float((prompts[mates[mated]] == prompts[mated]).mean()) if mated.any() else None,
            "min_same_prompt_share": MIN_SAME_PROMPT, "min_mated": MIN_MATED,
            "rehearsal_balanced_accuracy": float(balanced_accuracy_score(truth[mated], alone[mated].argmax(axis=1)))
            if mated.any() else None}
        entry = report["fitted"]
        entry["passed"] = bool(entry["balanced_accuracy"] >= entry["min_balanced_accuracy"]
                               and (mated.sum() < MIN_MATED or entry["same_prompt_share"] >= MIN_SAME_PROMPT))
    return recipe["weight"] * alone, report


def read_archive(path: str | Path, ids: list[str]) -> np.ndarray:
    """The frozen features of exactly these passages, in this order (`ids`, `embeddings`)."""
    archive = np.load(path, allow_pickle=False)
    if [str(value) for value in archive["ids"]] != list(ids):
        raise ValueError(f"{path} holds the features of other passages, or in another order")
    features = archive["embeddings"].astype(np.float64)
    if not np.isfinite(features).all():
        raise ValueError(f"{path} holds features that are not finite")
    return features


def read_scores(path: str | Path, ids: list[str]) -> np.ndarray:
    """The head's weighted log-probabilities that `main` saved for exactly these test ids."""
    archive = np.load(path, allow_pickle=False)
    scores = archive["scores"]
    if [str(value) for value in archive["ids"]] != list(ids) or scores.shape != (len(ids), len(LABELS)):
        raise ValueError("The head's scores are for other test passages")
    if not np.isfinite(scores).all():
        raise ValueError("The head's scores are not finite")
    return scores


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--train-features", type=Path, help="frozen: the archive of the official passages")
    parser.add_argument("--test-features", type=Path, help="frozen: the archive of the test passages")
    parser.add_argument("--member-features", type=Path, nargs="+",
                        help="members: one archive of ntl.mate_features per member, official passages then the test")
    parser.add_argument("--sources", type=Path, help="a rehearsal: CSV of id, source_id (an official passage)")
    parser.add_argument("--output", type=Path, required=True, help="a .npz of ids and scores")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)
    official, test, recipe = read_train(args.train), read_test(args.test), checked(json.loads(args.recipe.read_text()))
    ids = test["id"].astype(str).tolist()
    if recipe["source"] == "frozen":
        if args.train_features is None or args.test_features is None:
            raise ValueError("The frozen-feature head needs the official and the test passages' archives")
        features = read_archive(args.train_features, official["id"].astype(str).tolist())
        test_features = read_archive(args.test_features, ids)
    else:
        if args.member_features is None:
            raise ValueError("The members' head needs one archive per member")
        features, test_features = read_member_features(args.member_features, official, ids)
    sources = None
    if args.sources is not None:
        table = pd.read_csv(args.sources, dtype=str, keep_default_na=False)
        if table["id"].tolist() != ids:
            raise ValueError("The sources are of another test file")
        sources = table["source_id"].tolist()
    scores, report = score(official, features, test, test_features, recipe, sources)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, ids=np.asarray(ids).astype(str), scores=scores)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if "fitted" in report and not report["fitted"]["passed"]:
        raise SystemExit("The head does not know the official passages, or finds mates of other prompts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
