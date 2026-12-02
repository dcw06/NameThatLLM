"""A head that reads a passage against another passage of the same prompt (docs/prompt-mates.md).

Every part of the submitted system scores a passage on its own. The head reads the difference
between the frozen features of two passages of one prompt, which removes what the prompt put
into both. Its log-probabilities are added to the log of the system's mix on the passages that
have a mate, and the GLM likelihood stage then runs as submitted. The weight and the head's
regularization are chosen by fold, each fold from the other folds. The reference is the same
computation at weight 0, which is the submitted system.

Step 1, `ceiling`, gives every passage a true mate: each prompt's passages in random pairs.
Step 2, `found`, puts the official passages into simulated test sets among Open Pool passages
of other prompts, finds each passage's mate from the texts of its set, and leaves some
passages without one. Each fold keeps the setting it took in step 1. Step 3 is step 2 on
other sets with the pairing `margin`, which keeps a found mate only when it is clearly the
nearest text. Step 4 gives the head the features of the two pool-pretrained members
(`ntl.mate_features`) in place of the frozen ones, and `decide-head` says which head is built.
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
from sklearn.metrics import balanced_accuracy_score, recall_score

from . import ensemble, pool_submit
from . import glm_likelihood as gl
from .constants import LABELS
from .data import fingerprint_frame, read_probabilities, read_train
from .pool_pretrain import POOL_SHA256, _json, ids_sha256, sha256_file, targets_of
from .selection import first_best

COMPONENTS = 256
C_GRID = (0.0001, 0.001, 0.01, 0.1)
WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5)
PAIRINGS = 20
# The rule for going on: above the reference on every split, and on one by this much or more
# with a 95% paired prompt-bootstrap interval above zero.
MIN_GAIN = 0.005
NO_MATE = -1
# The reference: no head. Then by weight, then by C, so that ties keep the smaller of each.
OPTIONS = ((0.0, None), *((weight, c) for weight in WEIGHTS[1:] for c in C_GRID))
# Step 2. A scenario is the number of pairs among a prompt's 18 passages; the others are single.
SCENARIOS = {"A": 9, "B": 4, "C": 2}
SET_SIZE = 4000
ROUNDS = 10
# The distractors: prompts of the pool with two passages by different models, and prompts
# with one passage. Not within this similarity of an official prompt or passage.
DISTRACTOR_PAIRS, DISTRACTOR_SINGLES = 2000, 1600
NEAR = 0.3
POOL_COLUMNS = ("id", "text", "model", "prompt_canon", "max_sim_train_prompt", "max_cos_train")
# The pairing `margin`: a mate is kept when it is nearer than the second neighbour by this much.
MARGIN = 0.02
PAIRINGS_BY_TEXT = ("nearest", "margin")
# Scenarios B and C: the candidate may be below the reference by at most this much.
TOLERANCE = 0.002
# The same passages extracted again must give the cached features to within this.
MAX_FEATURE_DIFFERENCE = 1e-3
# Features far wider than there are training passages (the members' 65,536 values): their
# principal directions come from the passages' Gram matrix, and they are projected in pieces.
WIDE = 8
PIECE_ABOVE, PIECE = 100_000_000, 256
# Step 4: the members' head is built when it is above the frozen-feature head on every
# split with a mate for every passage, and by this much on one.
MIN_ADVANTAGE = 0.002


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


def true_mates(prompts: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A mate for every passage: each prompt's passages in random pairs. A prompt with an odd
    number of passages leaves one of them with `NO_MATE`."""
    mates = np.full(len(prompts), NO_MATE)
    for prompt in np.unique(prompts):
        rows = rng.permutation(np.flatnonzero(prompts == prompt))
        even = len(rows) - len(rows) % 2
        mates[rows[0:even:2]], mates[rows[1:even:2]] = rows[1:even:2], rows[0:even:2]
    return mates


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
    scores = np.log(np.maximum(system, gl.FLOOR)) + weight * head_log
    scores -= scores.max(axis=1, keepdims=True)
    mixed = np.exp(scores)
    mixed /= mixed.sum(axis=1, keepdims=True)
    return np.where((head_log == 0).all(axis=1, keepdims=True), system, mixed)


def staged_labels(system: np.ndarray, member_log: np.ndarray, folds: np.ndarray, *, glm_weight: float,
                  select: tuple[str, ...], cover: float) -> np.ndarray:
    """The labels after the GLM likelihood stage as submitted."""
    return gl.blended(system, member_log, glm_weight, gl.selected(system, folds, select, cover)).argmax(axis=1)


def heads_out_of_fold(features: np.ndarray, truth: np.ndarray, prompts: np.ndarray, folds: np.ndarray,
                      mates: list[np.ndarray], *, components: int = COMPONENTS,
                      c_grid: tuple[float, ...] = C_GRID) -> dict[float, np.ndarray]:
    """For every `C`, the head's log-probabilities of every passage under every pairing
    (pairings x rows x classes). A fold's rows are scored by a head fit on the other folds."""
    scores = {c: np.zeros((len(mates), len(truth), len(LABELS))) for c in c_grid}
    for fold in sorted(set(folds)):
        rest = folds != fold
        projection = fit_projection(features[rest], prompts[rest], components)
        projected = projection(features)
        pairs, labels = differences(projected[rest], truth[rest], prompts[rest])
        for c in c_grid:
            head = fit_head(pairs, labels, c)
            for index, mate in enumerate(mates):
                scores[c][index][~rest] = head.log_probabilities(projected, mate)[~rest]
    return scores


def mean_accuracy(truth: np.ndarray, labels: np.ndarray, rows: np.ndarray | None = None) -> float:
    """Balanced accuracy averaged over the pairings (pairings x rows)."""
    rows = slice(None) if rows is None else rows
    return float(np.mean([balanced_accuracy_score(truth[rows], one[rows]) for one in labels]))


def cross_fitted(truth: np.ndarray, by_option: dict[tuple, np.ndarray], folds: np.ndarray) -> tuple[np.ndarray, list]:
    """Each fold's labels under the option that is best on the other folds' passages; ties
    keep the earlier option. Returns the labels (pairings x rows) and the option of each fold."""
    labels, chosen = np.empty_like(next(iter(by_option.values()))), []
    for fold in sorted(set(folds)):
        rest = folds != fold
        option = first_best(by_option, lambda one: mean_accuracy(truth, by_option[one], rest))
        labels[:, ~rest] = by_option[option][:, ~rest]
        chosen.append(option)
    return labels, chosen


def name_of(option: tuple) -> str:
    return "reference" if option[1] is None else f"weight={option[0]},c={option[1]}"


def compare(official: pd.DataFrame, folds: np.ndarray, system: np.ndarray, member_log: np.ndarray,
            features: np.ndarray, mates: list[np.ndarray], *, glm_weight: float, select: tuple[str, ...],
            cover: float, components: int = COMPONENTS, samples: int = 10000, seed: int = 2026) -> dict:
    """The submitted system and the candidate with the head on every official row under every
    pairing, with a paired prompt bootstrap over the stacked pairings."""
    truth, prompts = targets_of(official), official["prompt_id"].to_numpy()
    stage = {"glm_weight": glm_weight, "select": select, "cover": cover}
    if not all((mate != NO_MATE).any() for mate in mates):
        raise ValueError("A pairing in which no passage has a mate has nothing to compare")
    head_log = heads_out_of_fold(features, truth, prompts, folds, mates, components=components)
    reference = staged_labels(system, member_log, folds, **stage)
    by_option = {}
    for weight, c in OPTIONS:
        by_option[(weight, c)] = np.stack([
            reference if c is None else staged_labels(with_head(system, head_log[c][index], weight), member_log,
                                                      folds, **stage) for index in range(len(mates))])
    candidate, chosen = cross_fitted(truth, by_option, folds)
    tiled_truth, tiled_prompts = np.tile(truth, len(mates)), np.tile(prompts, len(mates))
    labels = np.arange(len(LABELS))

    def recall(predicted: np.ndarray) -> dict:
        values = recall_score(tiled_truth, predicted.ravel(), labels=labels, average=None, zero_division=0)
        return dict(zip(LABELS, map(float, values)))

    def by_fold(predicted: np.ndarray) -> list[float]:
        return [mean_accuracy(truth, predicted, folds == fold) for fold in sorted(set(folds))]

    paired = np.stack([mate != NO_MATE for mate in mates])
    head_alone = {str(c): float(np.mean([balanced_accuracy_score(truth[rows], scores[rows].argmax(axis=1))
                                         for scores, rows in zip(head_log[c], paired)])) for c in C_GRID}
    return {"rows": len(truth), "pairings": len(mates), "with_a_mate": float(paired.mean()),
            "components": components, "options": [name_of(option) for option in OPTIONS],
            "option_by_fold": [name_of(option) for option in chosen], **{key: stage[key] for key in ("glm_weight", "cover")},
            "select": list(select),
            "systems": {"reference": {"balanced_accuracy": mean_accuracy(truth, by_option[OPTIONS[0]]),
                                      "by_fold": by_fold(by_option[OPTIONS[0]]), "recall": recall(by_option[OPTIONS[0]])},
                        "candidate": {"balanced_accuracy": mean_accuracy(truth, candidate), "by_fold": by_fold(candidate),
                                      "recall": recall(candidate)}},
            "candidate_by_option_all_rows": {name_of(option): mean_accuracy(truth, predicted)
                                             for option, predicted in by_option.items()},
            "head_alone_on_paired_rows": head_alone,
            "comparisons": {"candidate_minus_reference": ensemble.prompt_bootstrap(
                tiled_truth, by_option[OPTIONS[0]].ravel(), candidate.ravel(), tiled_prompts, samples, seed)}}


def decide(reports: list[dict]) -> dict:
    """The rule over the splits' reports: above the reference on every split, and on at least
    one by `MIN_GAIN` or more with the interval above zero."""
    splits = [report["split"] for report in reports]
    if len(set(splits)) != len(splits) or len(splits) < 2:
        raise ValueError("The rule needs one report for each of two or more splits")
    for key in ("pair_recipe_sha256", "features_sha256", "pairings", "options", "kind"):
        if any(report[key] != reports[0][key] for report in reports):
            raise ValueError(f"The reports differ in {key}: they are not of one candidate")
    by_split = {}
    for report in reports:
        change = report["comparisons"]["candidate_minus_reference"]
        delta, low = change["balanced_accuracy_delta"], change["delta_95_interval"][0]
        by_split[report["split"]] = {
            "reference": report["systems"]["reference"]["balanced_accuracy"],
            "candidate": report["systems"]["candidate"]["balanced_accuracy"], "delta": delta,
            "delta_95_interval": change["delta_95_interval"], "option_by_fold": report["option_by_fold"],
            "above": delta > 0, "clear": delta >= MIN_GAIN and low > 0}
    above = all(entry["above"] for entry in by_split.values())
    clear = any(entry["clear"] for entry in by_split.values())
    return {"kind": reports[0]["kind"], "min_gain": MIN_GAIN, "by_split": by_split, "above_on_every_split": above,
            "clear_on_one_split": clear, "met": above and clear}


def select_distractors(pool: pd.DataFrame, official: pd.DataFrame, *, pairs: int = DISTRACTOR_PAIRS,
                       singles: int = DISTRACTOR_SINGLES, seed: int = 2026) -> pd.DataFrame:
    """The pool passages that stand for other prompts in a simulated test set: `pairs` prompts
    with two passages by different models (rows 2k and 2k + 1), then `singles` prompts with
    one passage. A prompt is a value of `prompt_canon`. Passages near an official prompt or
    passage, and passages shorter or longer than every official one, are not eligible."""
    words = official["text"].str.split().str.len()
    keep = (pool["prompt_canon"].fillna("") != "") & (pool["max_sim_train_prompt"] < NEAR) & (pool["max_cos_train"] < NEAR)
    keep &= pool["text"].str.split().str.len().between(words.min(), words.max())
    keep &= ~pool["text"].isin(set(official["text"]))
    eligible = pool[keep].sort_values("id").drop_duplicates("text")
    groups = {name: frame for name, frame in eligible.groupby("prompt_canon", sort=True)}
    two = [name for name, frame in groups.items() if frame["model"].nunique() >= 2]
    if len(two) < pairs or len(groups) < pairs + singles:
        raise ValueError("The pool does not hold that many eligible prompts")
    rng, rows = np.random.default_rng(seed), []
    chosen = [two[index] for index in rng.choice(len(two), size=pairs, replace=False)]
    for name in chosen:
        frame = groups[name]
        first = frame.iloc[int(rng.integers(len(frame)))]
        others = frame[frame["model"] != first["model"]]
        rows += [first, others.iloc[int(rng.integers(len(others)))]]
    rest = sorted(set(groups) - set(chosen))
    for index in rng.choice(len(rest), size=singles, replace=False):
        frame = groups[rest[index]]
        rows.append(frame.iloc[int(rng.integers(len(frame)))])
    return pd.DataFrame(rows)[["id", "text", "model", "prompt_canon"]].reset_index(drop=True)


def pair_prompts(distractors: pd.DataFrame) -> int:
    """How many of the distractors' prompts have two passages. They come first, two rows each."""
    prompts = distractors["prompt_canon"].to_numpy()
    counts = pd.Series(prompts).value_counts()
    pairs = int((counts == 2).sum())
    if ((counts > 2).any() or len(prompts) != pairs + len(counts)
            or not (prompts[0:2 * pairs:2] == prompts[1:2 * pairs:2]).all()):
        raise ValueError("The distractors are not pairs of one prompt followed by single passages")
    return pairs


def deal(prompts: np.ndarray, pairs: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """One round: each prompt's passages as `pairs` pairs and single passages, every pair and
    every single passage of a prompt in another set. Returns each passage's set and its true
    mate (`NO_MATE` for a single passage). A prompt with fewer passages has fewer of each."""
    sets, mates = np.empty(len(prompts), dtype=int), np.full(len(prompts), NO_MATE)
    for prompt in np.unique(prompts):
        rows = rng.permutation(np.flatnonzero(prompts == prompt))
        paired = 2 * min(pairs, len(rows) // 2)
        mates[rows[0:paired:2]], mates[rows[1:paired:2]] = rows[1:paired:2], rows[0:paired:2]
        order = rng.permutation(paired // 2 + len(rows) - paired)
        sets[rows[0:paired:2]] = sets[rows[1:paired:2]] = order[:paired // 2]
        sets[rows[paired:]] = order[paired // 2:]
    return sets, mates


def found_mates(texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """A mate for each text from the texts alone: its nearest neighbour by TF-IDF cosine
    similarity (words and word pairs, fit on these texts) when each is the other's nearest,
    else `NO_MATE`. Also returns how much nearer the nearest neighbour is than the second."""
    matrix = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform(texts)
    similarity = (matrix @ matrix.T).toarray()
    np.fill_diagonal(similarity, -1.0)
    nearest = similarity.argmax(axis=1)
    top = np.partition(similarity, -2, axis=1)[:, -2:]
    mutual = nearest[nearest] == np.arange(len(texts))
    return np.where(mutual, nearest, NO_MATE), top[:, 1] - top[:, 0]


def simulate(official: pd.DataFrame, distractors: pd.DataFrame, pairs: int, *, rounds: int = ROUNDS,
             size: int = SET_SIZE, seed: int = 2026) -> dict[str, np.ndarray]:
    """Simulated test sets of `size` passages. In a round every official passage is in one
    set, with its true mate or as a single passage, among distractors with the same share of
    single passages. For every round and official passage (rounds x rows): `true`, its mate
    when it has one; `found`, the mate found from the set's texts, as a row of the official
    passages followed by the distractors; `margin`, whether that mate is nearer than the
    second neighbour by `MARGIN`."""
    prompts, texts, extra = official["prompt_id"].to_numpy(), official["text"].to_numpy(), distractors["text"].to_numpy()
    count, two = len(official), pair_prompts(distractors)
    only = np.arange(2 * two, len(distractors))
    rng = np.random.default_rng(seed)
    true, found = np.empty((rounds, count), dtype=int), np.empty((rounds, count), dtype=int)
    margin = np.zeros((rounds, count), dtype=bool)
    for index in range(rounds):
        sets, true[index] = deal(prompts, pairs, rng)
        for one in range(sets.max() + 1):
            rows = np.flatnonzero(sets == one)
            need = size - len(rows)
            alone = int(round(need * float((true[index][rows] == NO_MATE).mean())))
            together = (need - alone) // 2
            if need < 0 or together > two or alone > two - together + len(only):
                raise ValueError("There are too few distractors for a set of this size")
            order = rng.permutation(two)
            both = order[:together]
            candidates = np.concatenate([2 * order[together:] + rng.integers(0, 2, size=two - together), only])
            others = np.concatenate([2 * both, 2 * both + 1, rng.choice(candidates, size=alone, replace=False)])
            members = np.concatenate([rows, count + others])
            mate, gap = found_mates([*texts[rows], *extra[others]])
            mate, gap = mate[:len(rows)], gap[:len(rows)]
            found[index, rows] = np.where(mate == NO_MATE, NO_MATE, members[np.maximum(mate, 0)])
            margin[index, rows] = gap >= MARGIN
    return {"true": true, "found": found, "margin": margin}


@dataclass(frozen=True)
class FoldHead:
    held: np.ndarray               # the fold's passages
    projected: np.ndarray | None   # every official passage, then the distractors
    head: Head | None              # None: the fold kept the reference
    weight: float


def setting_of(name: str) -> tuple:
    """The option that a ceiling report names."""
    return {name_of(option): option for option in OPTIONS}[name]


def fold_heads(features: np.ndarray, extra: np.ndarray | None, truth: np.ndarray, prompts: np.ndarray,
               folds: np.ndarray, settings: list[tuple], components: int = COMPONENTS) -> list[FoldHead]:
    """Each fold's head at the fold's own setting (weight, C), fit on the other folds as in
    step 1, with every passage a mate can be (`extra`: the distractors) projected for it."""
    heads = []
    for fold, (weight, c) in zip(sorted(set(folds)), settings, strict=True):
        rest = folds != fold
        if c is None:
            heads.append(FoldHead(~rest, None, None, 0.0))
            continue
        projection = fit_projection(features[rest], prompts[rest], components)
        projected = projection(features) if extra is None else np.vstack([projection(features), projection(extra)])
        pairs, labels = differences(projected[:len(truth)][rest], truth[rest], prompts[rest])
        heads.append(FoldHead(~rest, projected, fit_head(pairs, labels, c), weight))
    return heads


def weighted_head(heads: list[FoldHead], mates: np.ndarray) -> np.ndarray:
    """Each fold's head on the fold's passages, times the fold's weight."""
    scores = np.zeros((len(mates), len(LABELS)))
    for one in heads:
        if one.head is not None:
            scores[one.held] = one.weight * one.head.log_probabilities(one.projected, mates)[one.held]
    return scores


def compare_found(official: pd.DataFrame, folds: np.ndarray, system: np.ndarray, member_log: np.ndarray,
                  features: np.ndarray, extra: np.ndarray, mates: dict[str, np.ndarray], settings: list[tuple], *,
                  glm_weight: float, select: tuple[str, ...], cover: float, pairing: str = "nearest",
                  components: int = COMPONENTS, samples: int = 10000, seed: int = 2026) -> dict:
    """The submitted system and the candidate on the simulated test sets of `simulate`, each
    fold at its setting of step 1. The candidate uses the mates found by text under `pairing`:
    every mutual nearest neighbour, or only one that is nearer than the second neighbour by
    `MARGIN`. Next to it: both pairings, and the same sets with their true mates."""
    if pairing not in PAIRINGS_BY_TEXT:
        raise ValueError(f"The pairing is one of {PAIRINGS_BY_TEXT}")
    truth, prompts = targets_of(official), official["prompt_id"].to_numpy()
    stage = {"glm_weight": glm_weight, "select": select, "cover": cover}
    heads = fold_heads(features, extra, truth, prompts, folds, settings, components)
    true, found = mates["true"], mates["found"]
    by_text = {"nearest": found, "margin": np.where(mates["margin"], found, NO_MATE)}
    variants = {"candidate": by_text[pairing], "true_mates": true, **by_text}
    labels = {"reference": np.stack([staged_labels(system, member_log, folds, **stage)] * len(found))}
    for name, chosen in variants.items():
        labels[name] = np.stack([staged_labels(with_head(system, weighted_head(heads, one), 1.0), member_log, folds,
                                               **stage) for one in chosen])
    tiled_truth, tiled_prompts, has = np.tile(truth, len(found)), np.tile(prompts, len(found)), true != NO_MATE

    def shares(chosen: np.ndarray) -> dict:
        given = chosen != NO_MATE
        return {"true_mate_found": float((chosen == true)[has].mean()) if has.any() else None,
                "given_a_wrong_mate": float((given & (chosen != true))[has].mean()) if has.any() else None,
                "single_given_a_mate": float(given[~has].mean()) if (~has).any() else None}

    return {"rows": len(truth), "rounds": len(found), "have_a_mate": float(has.mean()), "components": components,
            "settings_by_fold": [name_of(option) for option in settings], "pairing": pairing,
            "mates": {name: shares(variants[name]) for name in ("candidate", *by_text)},
            "glm_weight": glm_weight, "cover": cover, "select": list(select),
            "systems": {name: {"balanced_accuracy": mean_accuracy(truth, predicted),
                               "by_fold": [mean_accuracy(truth, predicted, folds == fold) for fold in sorted(set(folds))]}
                        for name, predicted in labels.items()},
            "comparisons": {f"{name}_minus_reference": ensemble.prompt_bootstrap(
                tiled_truth, labels["reference"].ravel(), labels[name].ravel(), tiled_prompts, samples, seed)
                for name in variants}}


def decide_found(reports: list[dict]) -> dict:
    """The rule for building the head into a submission. Scenario A, in which every passage
    has a mate: above the reference on every split, and on one by `MIN_GAIN` or more with the
    interval above zero. The other scenarios: not below the reference by more than
    `TOLERANCE` on any split."""
    splits = sorted({report["split"] for report in reports})
    seen = [(report["scenario"], report["split"]) for report in reports]
    if len(splits) < 2 or sorted(seen) != sorted((scenario, split) for scenario in SCENARIOS for split in splits):
        raise ValueError("The rule needs one report for every scenario on each of two or more splits")
    for key in ("kind", "pairing", "sets_seed", "pair_recipe_sha256", "features_sha256", "distractor_ids_sha256", "rounds"):
        if any(report[key] != reports[0][key] for report in reports):
            raise ValueError(f"The reports differ in {key}: they are not of one candidate")
    by_scenario = {scenario: {} for scenario in SCENARIOS}
    for report in reports:
        change = report["comparisons"]["candidate_minus_reference"]
        delta, low = change["balanced_accuracy_delta"], change["delta_95_interval"][0]
        by_scenario[report["scenario"]][report["split"]] = {
            "reference": report["systems"]["reference"]["balanced_accuracy"],
            "candidate": report["systems"]["candidate"]["balanced_accuracy"], "delta": delta,
            "delta_95_interval": change["delta_95_interval"], "above": delta > 0,
            "clear": delta >= MIN_GAIN and low > 0, "within_tolerance": delta >= -TOLERANCE}
    first = by_scenario["A"].values()
    gain = all(entry["above"] for entry in first) and any(entry["clear"] for entry in first)
    harmless = all(entry["within_tolerance"] for scenario in SCENARIOS if scenario != "A"
                   for entry in by_scenario[scenario].values())
    return {"kind": reports[0]["kind"], "min_gain": MIN_GAIN, "tolerance": TOLERANCE, "by_scenario": by_scenario,
            "gain_when_every_passage_has_a_mate": gain, "within_tolerance_when_most_are_single": harmless,
            "met": gain and harmless}


def read_extra_features(paths: list[Path], ids: list[str], official_features: Path) -> np.ndarray:
    """The distractors' frozen features in the order of `ids`, from the archives of the GPU
    notebook. They must come from the recipe of the official passages' features."""
    expected = json.loads(str(np.load(official_features, allow_pickle=False)["metadata"]))
    parts, held = [], []
    for path in paths:
        archive = np.load(path, allow_pickle=False)
        metadata = json.loads(str(archive["metadata"]))
        if any(metadata[key] != expected[key] for key in ("model_id", "model_revision", "feature_options")):
            raise ValueError(f"{path} was not extracted with the recipe of the official features")
        parts.append(archive["embeddings"].astype(np.float64))
        held += [str(value) for value in archive["ids"]]
    if held != list(ids):
        raise ValueError("The archives do not hold the distractors in their order")
    features = np.vstack(parts)
    if not np.isfinite(features).all():
        raise ValueError("The distractors' features are not finite")
    return features


def extracted_again(path: Path, official: pd.DataFrame, features: np.ndarray) -> dict:
    """Official passages that the GPU notebook extracted again, against their cached features:
    the largest difference, in units of the cached features' standard deviation."""
    archive = np.load(path, allow_pickle=False)
    rows = pd.Index(official["id"].astype(str)).get_indexer([str(value) for value in archive["ids"]])
    if len(rows) == 0 or (rows < 0).any():
        raise ValueError("The passages extracted again are not official passages")
    difference = float(np.abs(archive["embeddings"].astype(np.float64) - features[rows]).max() / features.std())
    if difference > MAX_FEATURE_DIFFERENCE:
        raise ValueError(f"The GPU notebook does not reproduce the cached features: {difference}")
    return {"rows": len(rows), "max_difference_in_standard_deviations": difference}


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


def members_reproduce(paths: list[Path], recorded: list[Path], official: pd.DataFrame) -> list[dict]:
    """Each member's probabilities for the official passages against the ones its own
    training run recorded at that checkpoint, by the check of the submission notebook."""
    if len(paths) != len(recorded):
        raise ValueError("Give one table of recorded scores for each member")
    ids, reports = official["id"].astype(str).tolist(), []
    for path, table in zip(paths, recorded):
        archive = np.load(path, allow_pickle=False)
        report = pool_submit.reproduce(archive["probabilities"][:len(ids)], ids, pd.read_parquet(table))
        report["checkpoint"] = json.loads(str(archive["metadata"]))["checkpoint"]
        if [str(value) for value in archive["ids"][:len(ids)]] != ids or not report["reproduced"]:
            raise ValueError(f"{path} does not reproduce the scores its checkpoint's run recorded: {report}")
        reports.append(report)
    return reports


def decide_head(members: list[dict], frozen: list[dict]) -> dict:
    """Which head is built (step 4). The members' head: when it meets the rule of step 2,
    and with a mate for every passage it is above the frozen-feature head on every split, by
    `MIN_ADVANTAGE` or more on one. Otherwise the frozen-feature head. Both are scored on the
    same simulated sets."""
    rule = decide_found(members)
    decide_found(frozen)                                      # complete, and of one candidate
    sets = {(report["scenario"], report["split"]): report["mates_sha256"] for report in frozen}
    if (any(sets.get((report["scenario"], report["split"])) != report["mates_sha256"] for report in members)
            or members[0]["pairing"] != frozen[0]["pairing"]
            or members[0]["features_sha256"] == frozen[0]["features_sha256"]):
        raise ValueError("The two heads are not scored on the same sets with the same pairing, or are one head")
    scored = {report["split"]: report["systems"]["candidate"]["balanced_accuracy"]
              for report in frozen if report["scenario"] == "A"}
    advantage = {report["split"]: report["systems"]["candidate"]["balanced_accuracy"] - scored[report["split"]]
                 for report in members if report["scenario"] == "A"}
    ahead = all(value > 0 for value in advantage.values()) and any(value >= MIN_ADVANTAGE for value in advantage.values())
    return {"kind": "head", "min_advantage": MIN_ADVANTAGE, "members_meet_the_rule": rule["met"],
            "members_minus_frozen_with_a_mate_for_every_passage": advantage, "members_ahead": ahead,
            "build": "members" if rule["met"] and ahead else "frozen", "members": rule["by_scenario"]}


def read_features(path: Path, official: pd.DataFrame) -> np.ndarray:
    """The frozen features of the official passages, in their order."""
    archive = np.load(path, allow_pickle=False)
    metadata = json.loads(str(archive["metadata"]))
    if (not np.array_equal(archive["ids"], official["id"].to_numpy().astype(str))
            or metadata["train_fingerprint"] != fingerprint_frame(official)):
        raise ValueError("The features are for other passages")
    features = archive["embeddings"].astype(np.float64)
    if not np.isfinite(features).all():
        raise ValueError("The features are not finite")
    return features


def read_submitted(args: argparse.Namespace, official: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """The folds of the split, the submitted system's mix out of fold, the GLM member's
    out-of-fold log-probabilities and the stage's settings. The files are the ones the
    second member was compared on, and the mix must reproduce its recorded score."""
    ids, truth = official["id"].to_numpy().astype(str), targets_of(official)
    folds, _, _ = gl.read_system(official, folds=args.folds, split=args.split, reference=args.reference,
                                 adapted_scores=args.first_scores, stage_2_comparison=args.stage_2_comparison,
                                 mix_recipe=args.mix_recipe)
    pair, recorded = json.loads(args.pair_recipe.read_text()), json.loads(args.second_comparison.read_text())
    recipe, weight = json.loads(args.glm_recipe.read_text()), json.loads(args.mix_recipe.read_text())["weight"]
    epoch = max(recorded["second_scores_sha256"], key=int)
    if (recorded["split"] != args.split or recorded["second_scores_sha256"][epoch] != sha256_file(args.second_scores)
            or recorded["folds_sha256"] != sha256_file(args.folds)
            or pair["mix_recipe_sha256"] != sha256_file(args.mix_recipe)
            or pair["glm_recipe_sha256"] != sha256_file(args.glm_recipe)
            or recorded["glm_recipe_sha256"] != sha256_file(args.glm_recipe)):
        raise ValueError("The second member's scores or the recipes are not the submitted system's")
    incumbent = np.load(args.reference.with_suffix(".npz"), allow_pickle=False)["probabilities"]
    first, second, u = read_probabilities(args.first_scores, ids), read_probabilities(args.second_scores, ids), pair["u"]
    system = (1 - weight) * incumbent + weight * ((1 - u) * first + u * second)
    features = gl.feature_matrix(*(gl.read_features(getattr(args, model), ids) for model in gl.MODELS))
    member_log = gl.member_log_probabilities(features, truth, folds, c=recipe["member"]["c"])
    stage = {"glm_weight": recipe["weight"], "select": tuple(recipe["select"]), "cover": recipe["cover"]}
    accuracy = float(balanced_accuracy_score(truth, staged_labels(system, member_log, folds, **stage)))
    if accuracy != recorded["candidate_by_u_all_rows"][str(u)]:
        raise ValueError("The reference does not reproduce the submitted system's recorded balanced accuracy")
    return folds, system, member_log, stage


def features_sha256(args: argparse.Namespace) -> str:
    """Identity of the head's features: the frozen archive, or the members' archives."""
    if (args.features is None) == (args.member_features is None):
        raise ValueError("Give the frozen features or the members' features, one of the two")
    if args.features is not None:
        return sha256_file(args.features)
    return "+".join(sha256_file(path) for path in args.member_features)


def _ceiling(args: argparse.Namespace) -> int:
    official = read_train(args.train)
    folds, system, member_log, stage = read_submitted(args, official)
    pin, reproduced = features_sha256(args), None
    if args.features is not None:
        features = read_features(args.features, official)
    else:
        reproduced = members_reproduce(args.member_features, args.member_recorded, official)
        features, _ = read_member_features(args.member_features, official)
    rng = np.random.default_rng(args.seed)
    mates = [true_mates(official["prompt_id"].to_numpy(), rng) for _ in range(args.pairings)]
    report = compare(official, folds, system, member_log, features, mates, seed=args.seed, **stage)
    report.update(kind="ceiling", split=args.split, seed=args.seed, features_sha256=pin,
                  pair_recipe_sha256=sha256_file(args.pair_recipe), folds_sha256=sha256_file(args.folds),
                  second_comparison_sha256=sha256_file(args.second_comparison))
    if reproduced is not None:
        report["members_reproduce"] = reproduced
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _json(args.output_dir / f"ceiling-{args.split}.json", report)
    print(json.dumps({key: report[key] for key in ("option_by_fold", "candidate_by_option_all_rows",
                                                   "head_alone_on_paired_rows", "comparisons")}, indent=2))
    print(json.dumps({name: {key: entry[key] for key in ("balanced_accuracy", "by_fold")}
                      for name, entry in report["systems"].items()}))
    return 0


def _decide(args: argparse.Namespace) -> int:
    decision = decide([json.loads(path.read_text()) for path in args.ceilings])
    decision["reports"] = {str(path): sha256_file(path) for path in args.ceilings}
    _json(args.output, decision)
    print(json.dumps(decision, indent=2))
    return 0


def read_distractors(path: Path, official: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """The distractors of `distractors` and their manifest, which pins the file."""
    manifest = json.loads(path.with_suffix(".json").read_text())
    if manifest["file_sha256"] != sha256_file(path) or manifest["train_fingerprint"] != fingerprint_frame(official):
        raise ValueError("The distractors are not the selected ones, or were selected for other official passages")
    return pd.read_csv(path, dtype=str, keep_default_na=False), manifest


def _distractors(args: argparse.Namespace) -> int:
    official = read_train(args.train)
    if sha256_file(args.pool) != POOL_SHA256:
        raise ValueError("The pool file is not the audited release")
    chosen = select_distractors(pd.read_parquet(args.pool, columns=list(POOL_COLUMNS)), official, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    chosen.to_csv(args.output, index=False)
    manifest = {"kind": "prompt-mate-distractors", "pool_sha256": POOL_SHA256, "seed": args.seed, "rows": len(chosen),
                "prompts_with_two_passages": pair_prompts(chosen), "ids_sha256": ids_sha256(chosen["id"]),
                "by_model": {label: int((chosen["model"] == label).sum()) for label in LABELS},
                "file_sha256": sha256_file(args.output), "train_fingerprint": fingerprint_frame(official)}
    _json(args.output.with_suffix(".json"), manifest)
    print(json.dumps(manifest, indent=2))
    return 0


def _mates(args: argparse.Namespace) -> int:
    official = read_train(args.train)
    distractors, manifest = read_distractors(args.distractors, official)
    mates = simulate(official, distractors, SCENARIOS[args.scenario], rounds=args.rounds, size=args.size, seed=args.seed)
    true, found, has = mates["true"], mates["found"], mates["true"] != NO_MATE
    summary = {"scenario": args.scenario, "pairs_per_prompt": SCENARIOS[args.scenario], "rounds": args.rounds,
               "set_size": args.size, "seed": args.seed, "sets_in_a_round": 18 - SCENARIOS[args.scenario],
               "distractor_ids_sha256": manifest["ids_sha256"], "train_fingerprint": fingerprint_frame(official),
               "have_a_mate": float(has.mean()), "true_mate_found": float((found == true)[has].mean()),
               "given_a_wrong_mate": float(((found != NO_MATE) & (found != true))[has].mean()),
               "single_given_a_mate": float((found != NO_MATE)[~has].mean()) if (~has).any() else None,
               "mate_is_a_distractor": float((found >= len(official)).mean())}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, metadata=np.array(json.dumps(summary)), **mates)
    print(json.dumps(summary, indent=2))
    return 0


def _found(args: argparse.Namespace) -> int:
    official = read_train(args.train)
    folds, system, member_log, stage = read_submitted(args, official)
    ceiling = json.loads(args.ceiling.read_text())
    pins = {"features_sha256": features_sha256(args), "pair_recipe_sha256": sha256_file(args.pair_recipe),
            "folds_sha256": sha256_file(args.folds)}
    if (ceiling["kind"], ceiling["split"]) != ("ceiling", args.split) or any(ceiling[key] != pins[key] for key in pins):
        raise ValueError("The ceiling report is for another split, other features or another system")
    distractors, manifest = read_distractors(args.distractors, official)
    if args.features is not None:
        if args.distractor_features is None or args.extracted_again is None:
            raise ValueError("The frozen features need the distractors' archives and the passages extracted again")
        features = read_features(args.features, official)
        extra = read_extra_features(args.distractor_features, distractors["id"].tolist(), args.features)
        again = extracted_again(args.extracted_again, official, features)
    else:
        again = members_reproduce(args.member_features, args.member_recorded, official)
        features, extra = read_member_features(args.member_features, official, distractors["id"].tolist())
    archive = np.load(args.mates, allow_pickle=False)
    recorded = json.loads(str(archive["metadata"]))
    if (recorded["distractor_ids_sha256"] != manifest["ids_sha256"]
            or recorded["train_fingerprint"] != fingerprint_frame(official)):
        raise ValueError("The simulated sets are of other distractors or other official passages")
    report = compare_found(official, folds, system, member_log, features, extra,
                           {key: archive[key] for key in ("true", "found", "margin")},
                           [setting_of(name) for name in ceiling["option_by_fold"]], pairing=args.pairing,
                           seed=args.seed, **stage)
    report.update(kind="found", scenario=recorded["scenario"], split=args.split, seed=args.seed,
                  sets_seed=recorded["seed"],
                  set_size=recorded["set_size"], distractor_ids_sha256=manifest["ids_sha256"],
                  ceiling_sha256=sha256_file(args.ceiling), mates_sha256=sha256_file(args.mates),
                  distractor_features_sha256=[sha256_file(path) for path in args.distractor_features or []],
                  extracted_again=again, **pins)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _json(args.output_dir / f"found-{recorded['scenario']}-{args.split}.json", report)
    print(json.dumps({key: report[key] for key in ("scenario", "split", "pairing", "have_a_mate", "mates", "settings_by_fold",
                                                   "extracted_again", "comparisons")}, indent=2))
    print(json.dumps({name: entry["balanced_accuracy"] for name, entry in report["systems"].items()}))
    return 0


def _decide_found(args: argparse.Namespace) -> int:
    decision = decide_found([json.loads(path.read_text()) for path in args.reports])
    decision["reports"] = {str(path): sha256_file(path) for path in args.reports}
    _json(args.output, decision)
    print(json.dumps(decision, indent=2))
    return 0


def _decide_head(args: argparse.Namespace) -> int:
    decision = decide_head([json.loads(path.read_text()) for path in args.members],
                           [json.loads(path.read_text()) for path in args.frozen])
    decision["reports"] = {str(path): sha256_file(path) for path in [*args.members, *args.frozen]}
    _json(args.output, decision)
    print(json.dumps(decision, indent=2))
    return 0


def _submitted_arguments(one: argparse.ArgumentParser) -> None:
    """The files of the submitted system on one split, and the official passages' features."""
    one.add_argument("--train", type=Path, required=True)
    one.add_argument("--folds", type=Path, required=True, help="the folds file of ntl.pool_adapt")
    one.add_argument("--split", required=True, help="the split of the folds file to compare on")
    one.add_argument("--reference", type=Path, required=True, help="the locked incumbent for this split")
    one.add_argument("--first-scores", type=Path, required=True,
                     help="adapted-SPLIT-epochN.parquet of ntl.pool_adapt_compare: the first member")
    one.add_argument("--stage-2-comparison", type=Path, required=True,
                     help="comparison-SPLIT.json of ntl.pool_adapt_compare, which pins the three files above")
    one.add_argument("--mix-recipe", type=Path, required=True, help="the submitted stage-2 mix")
    one.add_argument("--second-scores", type=Path, required=True,
                     help="second-SPLIT-epochN.parquet of ntl.second_member: the second member")
    one.add_argument("--second-comparison", type=Path, required=True,
                     help="comparison-SPLIT.json of ntl.second_member, which pins those scores")
    one.add_argument("--pair-recipe", type=Path, required=True, help="the submitted share of the second member")
    one.add_argument("--glm-recipe", type=Path, required=True, help="the submitted GLM likelihood recipe")
    for model in gl.MODELS:
        one.add_argument(f"--{model}", type=Path, nargs="+", required=True,
                         help=f"the public {model}_features.csv tables the GLM stage was compared on")
    one.add_argument("--features", type=Path,
                     help="the frozen Qwen3-8B-Base features of the official passages (.npz)")
    one.add_argument("--member-features", type=Path, nargs="+",
                     help="instead: the archives of ntl.mate_features, one per member, for the official "
                          "passages and then the distractors")
    one.add_argument("--member-recorded", type=Path, nargs="+", default=[],
                     help="with --member-features: official-stepNNNNNN.parquet of each member's checkpoint")
    one.add_argument("--seed", type=int, default=2026)
    one.add_argument("--output-dir", type=Path, required=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("ceiling", help="step 1 on one split: every passage has a true mate")
    _submitted_arguments(one)
    one.add_argument("--pairings", type=int, default=PAIRINGS)
    one.set_defaults(run=_ceiling)
    rule = commands.add_parser("decide", help="the rule for going on, over the splits' ceilings")
    rule.add_argument("--ceilings", type=Path, nargs="+", required=True, help="ceiling-SPLIT.json of `ceiling`")
    rule.add_argument("--output", type=Path, required=True)
    rule.set_defaults(run=_decide)
    chosen = commands.add_parser("distractors", help="step 2: the pool passages of the simulated test sets")
    chosen.add_argument("--train", type=Path, required=True)
    chosen.add_argument("--pool", type=Path, required=True, help="the audited Open Pool release (.parquet)")
    chosen.add_argument("--seed", type=int, default=2026)
    chosen.add_argument("--output", type=Path, required=True, help="a .csv; its manifest is written next to it")
    chosen.set_defaults(run=_distractors)
    sets = commands.add_parser("mates", help="step 2: the simulated sets of one scenario and the mates found by text")
    sets.add_argument("--train", type=Path, required=True)
    sets.add_argument("--distractors", type=Path, required=True, help="the .csv of `distractors`")
    sets.add_argument("--scenario", choices=sorted(SCENARIOS), required=True)
    sets.add_argument("--rounds", type=int, default=ROUNDS)
    sets.add_argument("--size", type=int, default=SET_SIZE)
    sets.add_argument("--seed", type=int, default=2026)
    sets.add_argument("--output", type=Path, required=True, help="a .npz")
    sets.set_defaults(run=_mates)
    found = commands.add_parser("found", help="step 2 on one split and one scenario")
    _submitted_arguments(found)
    found.add_argument("--ceiling", type=Path, required=True, help="ceiling-SPLIT.json: the settings by fold")
    found.add_argument("--distractors", type=Path, required=True, help="the .csv of `distractors`")
    found.add_argument("--distractor-features", type=Path, nargs="+",
                       help="frozen features: the GPU notebook's archives of the distractors, in their order")
    found.add_argument("--extracted-again", type=Path,
                       help="frozen features: the GPU notebook's archive of official passages extracted again")
    found.add_argument("--mates", type=Path, required=True, help="the .npz of `mates` for the scenario")
    found.add_argument("--pairing", choices=PAIRINGS_BY_TEXT, default="nearest",
                       help="which mates found by text the candidate keeps")
    found.set_defaults(run=_found)
    build = commands.add_parser("decide-found", help="the rule for building the head into a submission")
    build.add_argument("--reports", type=Path, nargs="+", required=True, help="found-SCENARIO-SPLIT.json of `found`")
    build.add_argument("--output", type=Path, required=True)
    build.set_defaults(run=_decide_found)
    which = commands.add_parser("decide-head", help="step 4: which head is built")
    which.add_argument("--members", type=Path, nargs="+", required=True,
                       help="found-SCENARIO-SPLIT.json of the head on the members' features")
    which.add_argument("--frozen", type=Path, nargs="+", required=True,
                       help="found-SCENARIO-SPLIT.json of the frozen-feature head on the same sets")
    which.add_argument("--output", type=Path, required=True)
    which.set_defaults(run=_decide_head)
    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    raise SystemExit(main())
