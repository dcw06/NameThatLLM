"""Pool-only scores (ntl.pool_pretrain) against the locked incumbent, on the official passages.

The pool-only model never saw an official passage, so its scores are held out for every fold
at once. The incumbent's scores are its out-of-fold ones. Both are compared on all rows by a
paired prompt bootstrap, together with a mix whose weight each fold takes from the other four.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, recall_score

from . import ensemble
from .constants import LABELS
from .data import fingerprint_frame, read_train
from .pool_pretrain import _json, sha256_file, targets_of
from .selection import first_best

MIX_WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)


def cross_fitted_mix(truth: np.ndarray, incumbent: np.ndarray, newcomer: np.ndarray,
                     folds: np.ndarray) -> tuple[np.ndarray, list[float]]:
    """`(1 - v) * incumbent + v * newcomer`, with each fold's v chosen on the other folds'
    passages only; ties keep the smaller v. Returns the mix and the weight of each fold."""
    mixed, weights = np.empty_like(incumbent), []
    for fold in sorted(set(folds)):
        rest = folds != fold
        weight = first_best(MIX_WEIGHTS, lambda v: float(balanced_accuracy_score(
            truth[rest], ((1 - v) * incumbent + v * newcomer)[rest].argmax(axis=1))))
        mixed[~rest] = (1 - weight) * incumbent[~rest] + weight * newcomer[~rest]
        weights.append(weight)
    return mixed, weights


def system_report(truth: np.ndarray, probabilities: np.ndarray, folds: np.ndarray) -> dict:
    """Balanced accuracy overall and by fold, and recall and predicted count by class."""
    predictions, labels = probabilities.argmax(axis=1), np.arange(len(LABELS))
    return {"balanced_accuracy": float(balanced_accuracy_score(truth, predictions)),
            "by_fold": [float(balanced_accuracy_score(truth[folds == fold], predictions[folds == fold]))
                        for fold in sorted(set(folds))],
            "recall": dict(zip(LABELS, map(float, recall_score(truth, predictions, labels=labels, average=None,
                                                                zero_division=0)))),
            "predicted": {LABELS[index]: int((predictions == index).sum()) for index in labels}}


def compare(official: pd.DataFrame, pool_only: np.ndarray, incumbent: np.ndarray, folds: np.ndarray, *,
            samples: int = 10000, seed: int = 2026) -> dict:
    """The pool-only scores against the incumbent's out-of-fold scores, and a mix of the two.

    The pool-only model never saw an official passage, so its scores need no folds. The mix
    takes its weight, for each fold, from the other four folds' passages only.
    """
    truth, prompts = targets_of(official), official["prompt_id"].to_numpy()
    mixed, weights = cross_fitted_mix(truth, incumbent, pool_only, folds)
    systems = {"incumbent": incumbent, "pool_only": pool_only, "mix": mixed}
    report = {"rows": len(truth), "mix_weight_by_fold": weights, "comparisons": {},
              "systems": {name: system_report(truth, probabilities, folds) for name, probabilities in systems.items()}}
    for first, second in (("incumbent", "pool_only"), ("incumbent", "mix"), ("pool_only", "mix")):
        report["comparisons"][f"{second}_minus_{first}"] = ensemble.prompt_bootstrap(
            truth, systems[first].argmax(axis=1), systems[second].argmax(axis=1), prompts, samples, seed)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True, help="official-stepNNNNNN.parquet of a run")
    parser.add_argument("--reference", type=Path, required=True, help="the locked incumbent (ntl.style_adapt lock)")
    parser.add_argument("--plan", type=Path, required=True, help="the outer prompt folds")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    official = read_train(args.train)
    reference = json.loads(args.reference.read_text())
    locked = np.load(args.reference.with_suffix(".npz"), allow_pickle=False)
    scores = pd.read_parquet(args.scores)
    plan = pd.read_csv(args.plan, dtype={"id": str, "prompt_id": str}, keep_default_na=False).set_index("id")
    ids = official["id"].to_numpy().astype(str)
    if (not np.array_equal(locked["ids"], ids) or not np.array_equal(scores["id"].to_numpy().astype(str), ids)
            or reference["train_fingerprint"] != fingerprint_frame(official)):
        raise ValueError("The scores or the locked incumbent are for other rows")
    if (plan.loc[ids, "prompt_id"].to_numpy() != official["prompt_id"].to_numpy()).any():
        raise ValueError("The fold plan is for other prompts")
    report = compare(official, scores[[f"probability::{label}" for label in LABELS]].to_numpy(),
                     locked["probabilities"], plan.loc[ids, "outer_fold"].to_numpy())
    if report["systems"]["incumbent"]["balanced_accuracy"] != reference["balanced_accuracy"]:
        raise ValueError("The locked probabilities do not reproduce the incumbent's balanced accuracy")
    report["scores_sha256"], report["reference_sha256"] = sha256_file(args.scores), sha256_file(args.reference)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _json(args.output_dir / "comparison.json", report)
    print(json.dumps({key: report[key] for key in ("mix_weight_by_fold", "comparisons")}, indent=2))
    print(json.dumps({name: system["balanced_accuracy"] for name, system in report["systems"].items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
