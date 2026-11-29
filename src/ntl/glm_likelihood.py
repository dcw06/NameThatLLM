"""Likelihood features under the open-weight GLM 5.3 models, blended into the current system.

The features are public per-passage summaries of token log-probabilities under GLM 5.3 Flash
and GLM 5.3 (docs/glm-likelihood.md). A logistic regression on them, the member, is refit in
every training fold. On the passages to which the system gives the most GLM probability, the
member's log-probabilities are added to the system's, with a weight each fold takes from the
other folds.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import ensemble, pool_adapt
from .constants import LABELS
from .data import read_probabilities, read_train, write_probabilities
from .pool_compare import system_report
from .pool_pretrain import _json, sha256_file, targets_of
from .selection import first_best

MODELS = ("flash", "glm53")
# One row of a public feature table, after its id (features.py of the public notebook).
FEATURES = ("n_tok", "lp_mean", "lp_std", "lp_q05", "lp_q10", "lp_q25", "lp_q50", "lp_q75", "lp_q90", "lp_min",
            "ent_mean", "ent_std", "fdg", "surprise_mean", "z_mean", "logrank_mean", "top1", "top5", "top20",
            "rank_ge100", "lp_mean_first", "lp_mean_second", "bpc", "tok_per_char")
# Flash minus GLM 5.3, for these.
DIFFERENCES = ("lp_mean", "lp_q50", "ent_mean", "top1", "logrank_mean", "fdg")
MEMBER_C = 0.05
WEIGHTS = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0)
SELECT = ("glm-5.3", "glm-5.3-flash")
COVER = 0.5
OTHER_COVERS = (0.15, 0.30, 1.0)
WITH_FABLE = (*SELECT, "claude-fable-5")
COMPARISONS = (("system", "candidate"), ("system", "member"))
FLOOR = 1e-12


def read_features(paths: list[Path], ids: np.ndarray) -> np.ndarray:
    """One model's feature tables as rows in the order of `ids`.

    Together the tables must hold every id exactly once, with the public columns and finite
    values. Passages outside `ids` are refused too: a table for other passages is the wrong one.
    """
    parts = [pd.read_csv(path, dtype={"id": str}, keep_default_na=False) for path in paths]
    for path, part in zip(paths, parts):
        if list(part.columns) != ["id", *FEATURES]:
            raise ValueError(f"{path} does not have the public feature columns")
    table = pd.concat(parts, ignore_index=True)
    if table["id"].duplicated().any() or set(table["id"]) != set(ids):
        raise ValueError("The feature tables must hold every passage exactly once and no other")
    values = table.set_index("id").loc[ids].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("The feature tables hold values that are not finite")
    return values


def feature_names() -> list[str]:
    return [f"{model}:{name}" for model in MODELS for name in FEATURES] + [f"d:{name}" for name in DIFFERENCES]


def feature_matrix(flash: np.ndarray, glm53: np.ndarray) -> np.ndarray:
    """Both models' features, then Flash minus GLM 5.3 for the `DIFFERENCES`."""
    columns = [FEATURES.index(name) for name in DIFFERENCES]
    return np.hstack([flash, glm53, flash[:, columns] - glm53[:, columns]])


def member_log_probabilities(features: np.ndarray, truth: np.ndarray, folds: np.ndarray, *,
                             c: float = MEMBER_C, scored: np.ndarray | None = None) -> np.ndarray:
    """Out-of-fold log-probabilities of the member, in `LABELS` order: each fold is scored by
    a standardization and logistic regression fit on the other folds.

    `scored` holds other features of the same passages: each fold's model, still fit on
    `features`, then scores the fold's rows of `scored`.
    """
    scores, scored = np.full((len(truth), len(LABELS)), np.nan), features if scored is None else scored
    for fold in sorted(set(folds)):
        rest = folds != fold
        if set(truth[rest]) != set(range(len(LABELS))):
            raise ValueError(f"The training passages of fold {fold} do not hold every class")
        model = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=5000))
        model.fit(features[rest], truth[rest])
        scores[~rest] = model.predict_log_proba(scored[~rest])  # classes_ is 0..17 in order
    return scores


def selected(system: np.ndarray, folds: np.ndarray, classes: tuple[str, ...], cover: float) -> np.ndarray:
    """Within each fold, the `cover` share of passages with the most system probability of
    `classes`. Ties keep the earlier passage."""
    if not 0 < cover <= 1:
        raise ValueError("The selected share must be in (0, 1]")
    mass = system[:, [LABELS.index(name) for name in classes]].sum(axis=1)
    mask = np.zeros(len(system), dtype=bool)
    for fold in sorted(set(folds)):
        rows = np.flatnonzero(folds == fold)
        keep = int(np.ceil(cover * len(rows)))
        mask[rows[np.argsort(-mass[rows], kind="stable")[:keep]]] = True
    return mask


def blended(system: np.ndarray, member_log: np.ndarray, weight: float, mask: np.ndarray) -> np.ndarray:
    """Scores whose largest entry is the label: `log p(system) + weight * log p(member)` on
    the selected passages, and `log p(system)` on the others."""
    scores = np.log(np.maximum(system, FLOOR))
    scores[mask] += weight * member_log[mask]
    return scores


def cross_fitted_blend(truth: np.ndarray, system: np.ndarray, member_log: np.ndarray, mask: np.ndarray,
                       folds: np.ndarray, weights: tuple[float, ...] = WEIGHTS) -> tuple[np.ndarray, list[float]]:
    """The blend with each fold's weight chosen on the other folds' passages; ties keep the
    smaller weight. Returns the scores and the weight of each fold."""
    scores, chosen = np.empty_like(system), []
    for fold in sorted(set(folds)):
        rest = folds != fold
        weight = first_best(weights, lambda w: float(balanced_accuracy_score(
            truth[rest], blended(system, member_log, w, mask)[rest].argmax(axis=1))))
        scores[folds == fold] = blended(system, member_log, weight, mask)[folds == fold]
        chosen.append(weight)
    return scores, chosen


def pair_accuracy(truth: np.ndarray, scores: np.ndarray, classes: tuple[str, ...] = SELECT) -> float:
    """Balanced accuracy on the passages of `classes` when the label is forced among them."""
    columns = [LABELS.index(name) for name in classes]
    rows = np.isin(truth, columns)
    return float(balanced_accuracy_score(truth[rows], np.asarray(columns)[scores[rows][:, columns].argmax(axis=1)]))


def compare(official: pd.DataFrame, folds: np.ndarray, system: np.ndarray, member_log: np.ndarray, *,
            samples: int = 10000, seed: int = 2026) -> dict:
    """The system, the member alone and the candidate on every official row, with paired
    prompt-bootstrap comparisons, and the candidate under other selections."""
    truth, prompts = targets_of(official), official["prompt_id"].to_numpy()
    mask = selected(system, folds, SELECT, COVER)
    candidate, weights = cross_fitted_blend(truth, system, member_log, mask, folds)
    systems = {"system": system, "member": member_log, "candidate": candidate}

    def accuracy(scores: np.ndarray) -> float:
        return float(balanced_accuracy_score(truth, scores.argmax(axis=1)))

    def variant(classes: tuple[str, ...], cover: float) -> dict:
        chosen = selected(system, folds, classes, cover)
        scores, by_fold = cross_fitted_blend(truth, system, member_log, chosen, folds)
        return {"classes": list(classes), "cover": cover, "selected": int(chosen.sum()),
                "balanced_accuracy": accuracy(scores), "weight_by_fold": by_fold,
                "selected_by_class": {LABELS[index]: int((truth[chosen] == index).sum()) for index in range(len(LABELS))}}

    report = {"rows": len(truth), "select": list(SELECT), "cover": COVER, "selected": int(mask.sum()),
              "member_c": MEMBER_C, "weights": list(WEIGHTS), "weight_by_fold": weights,
              "selected_by_class": {LABELS[index]: int((truth[mask] == index).sum()) for index in range(len(LABELS))},
              "systems": {name: system_report(truth, scores, folds) for name, scores in systems.items()},
              "pair_accuracy": {name: pair_accuracy(truth, scores) for name, scores in systems.items()},
              "candidate_by_weight_all_rows": {str(w): accuracy(blended(system, member_log, w, mask)) for w in WEIGHTS},
              "variants": [variant(SELECT, cover) for cover in OTHER_COVERS]
                          + [variant(WITH_FABLE, cover) for cover in (COVER, 1.0)],
              "comparisons": {}}
    for first, second in COMPARISONS:
        report["comparisons"][f"{second}_minus_{first}"] = ensemble.prompt_bootstrap(
            truth, systems[first].argmax(axis=1), systems[second].argmax(axis=1), prompts, samples, seed)
    return report


def read_system(official: pd.DataFrame, *, folds: Path, split: str, reference: Path, adapted_scores: Path,
                stage_2_comparison: Path, mix_recipe: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    """The folds of `split`, the submitted system's out-of-fold probabilities on every official
    passage, and the stage-2 comparison that pins the files they are read from."""
    ids = official["id"].to_numpy().astype(str)
    recorded, recipe = json.loads(stage_2_comparison.read_text()), json.loads(mix_recipe.read_text())
    epoch = str(recipe["checkpoint"]["epochs"])
    if (recorded["split"] != split or recorded["folds_sha256"] != sha256_file(folds)
            or recorded["reference_sha256"] != sha256_file(reference)
            or recorded["adapted_scores_sha256"][epoch] != sha256_file(adapted_scores)
            or recipe["checkpoint"]["folds_sha256"] != recorded["folds_sha256"]):
        raise ValueError("The folds, the incumbent or the adapters' scores are not the ones stage 2 was compared on")
    locked = np.load(reference.with_suffix(".npz"), allow_pickle=False)
    if not np.array_equal(locked["ids"], ids):
        raise ValueError("The locked incumbent is for other rows")
    weight = recipe["weight"]
    system = (1 - weight) * locked["probabilities"] + weight * read_probabilities(adapted_scores, ids)
    accuracy = float(balanced_accuracy_score(targets_of(official), system.argmax(axis=1)))
    if accuracy != recorded["adapted_mix_by_weight_all_rows"][str(weight)]:
        raise ValueError("The system's scores do not reproduce the balanced accuracy stage 2 recorded")
    return pool_adapt.read_folds(folds, official)[split].to_numpy(), system, recorded


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--folds", type=Path, required=True, help="the folds file of ntl.pool_adapt")
    parser.add_argument("--split", required=True, help="the split of the folds file to compare on")
    parser.add_argument("--reference", type=Path, required=True, help="the locked incumbent for this split")
    parser.add_argument("--adapted-scores", type=Path, required=True,
                        help="adapted-SPLIT-epochN.parquet of ntl.pool_adapt_compare")
    parser.add_argument("--stage-2-comparison", type=Path, required=True,
                        help="comparison-SPLIT.json of ntl.pool_adapt_compare, which pins the three files above")
    parser.add_argument("--mix-recipe", type=Path, required=True, help="the submitted stage-2 mix")
    for model in MODELS:
        parser.add_argument(f"--{model}", type=Path, nargs="+", required=True,
                            help=f"public {model}_features.csv tables; together, every official passage once")
    parser.add_argument("--tag", default="", help="suffix of the output files, for another set of feature tables")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    official = read_train(args.train)
    ids = official["id"].to_numpy().astype(str)
    folds, system, recorded = read_system(official, folds=args.folds, split=args.split, reference=args.reference,
                                          adapted_scores=args.adapted_scores,
                                          stage_2_comparison=args.stage_2_comparison, mix_recipe=args.mix_recipe)
    weight, truth = json.loads(args.mix_recipe.read_text())["weight"], targets_of(official)
    features = feature_matrix(*(read_features(getattr(args, model), ids) for model in MODELS))
    member_log = member_log_probabilities(features, truth, folds)
    report = compare(official, folds, system, member_log)
    suffix = f"-{args.tag}" if args.tag else ""
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table = args.output_dir / f"member-{args.split}{suffix}.parquet"
    write_probabilities(ids, np.exp(member_log), table)
    report.update(split=args.split, system_weight=weight, folds_sha256=recorded["folds_sha256"],
                  stage_2_comparison_sha256=sha256_file(args.stage_2_comparison),
                  mix_recipe_sha256=sha256_file(args.mix_recipe), member_scores_sha256=sha256_file(table),
                  features=feature_names(),
                  feature_tables={model: {str(path): sha256_file(path) for path in getattr(args, model)}
                                  for model in MODELS})
    _json(args.output_dir / f"comparison-{args.split}{suffix}.json", report)
    print(json.dumps({key: report[key] for key in ("selected", "weight_by_fold", "candidate_by_weight_all_rows",
                                                   "pair_accuracy", "comparisons")}, indent=2))
    print(json.dumps({name: system["balanced_accuracy"] for name, system in report["systems"].items()}))
    print(json.dumps([{key: entry[key] for key in ("classes", "cover", "balanced_accuracy", "weight_by_fold")}
                      for entry in report["variants"]]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
