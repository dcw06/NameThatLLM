"""A head that reads a passage against another passage of the same prompt (docs/prompt-mates.md).

Every part of the submitted system scores a passage on its own. The head reads the difference
between the frozen features of two passages of one prompt, which removes what the prompt put
into both. Its log-probabilities are added to the log of the system's mix on the passages that
have a mate, and the GLM likelihood stage then runs as submitted. The weight and the head's
regularization are chosen by fold, each fold from the other folds. The reference is the same
computation at weight 0, which is the submitted system.

Step 1, `ceiling`, gives every passage a true mate: each prompt's passages in random pairs.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, recall_score

from . import ensemble
from . import glm_likelihood as gl
from .constants import LABELS
from .data import fingerprint_frame, read_probabilities, read_train
from .pool_pretrain import _json, sha256_file, targets_of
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


@dataclass(frozen=True)
class Projection:
    """From features to the directions the head reads. A difference of two projected passages
    is the projected difference: the centring of the fit cancels."""
    scale: np.ndarray   # per feature
    basis: np.ndarray   # features x components

    def __call__(self, features: np.ndarray) -> np.ndarray:
        return (features / self.scale) @ self.basis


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
    _, _, directions = np.linalg.svd(centred / scale, full_matrices=False)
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
        """Log-probabilities in `LABELS` order for the passages that have a mate, and zeros
        for the others, which adds nothing to a system's scores."""
        scores, paired = np.zeros((len(projected), len(LABELS))), mates != NO_MATE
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


def _ceiling(args: argparse.Namespace) -> int:
    official = read_train(args.train)
    folds, system, member_log, stage = read_submitted(args, official)
    features = read_features(args.features, official)
    rng = np.random.default_rng(args.seed)
    mates = [true_mates(official["prompt_id"].to_numpy(), rng) for _ in range(args.pairings)]
    report = compare(official, folds, system, member_log, features, mates, seed=args.seed, **stage)
    report.update(kind="ceiling", split=args.split, seed=args.seed, features_sha256=sha256_file(args.features),
                  pair_recipe_sha256=sha256_file(args.pair_recipe), folds_sha256=sha256_file(args.folds),
                  second_comparison_sha256=sha256_file(args.second_comparison))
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("ceiling", help="step 1 on one split: every passage has a true mate")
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
    one.add_argument("--features", type=Path, required=True,
                     help="the frozen Qwen3-8B-Base features of the official passages (.npz)")
    one.add_argument("--pairings", type=int, default=PAIRINGS)
    one.add_argument("--seed", type=int, default=2026)
    one.add_argument("--output-dir", type=Path, required=True)
    one.set_defaults(run=_ceiling)
    rule = commands.add_parser("decide", help="the rule for going on, over the splits' ceilings")
    rule.add_argument("--ceilings", type=Path, nargs="+", required=True, help="ceiling-SPLIT.json of `ceiling`")
    rule.add_argument("--output", type=Path, required=True)
    rule.set_defaults(run=_decide)
    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    raise SystemExit(main())
