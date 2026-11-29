"""Stage-2 adapters (ntl.pool_adapt) against the pool-only adapters and the submitted mix.

Stage 2's scores are out-of-fold: each official passage is scored by the fit that held its
fold out. The incumbent's scores are its own out-of-fold ones for the same folds, and the
pool-only adapters never saw an official passage. Every system is compared on all rows by a
paired prompt bootstrap. The candidate is a mix of the incumbent and the stage-2 adapters
whose weight each fold takes from the other folds; the reference is the submitted mix.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from . import ensemble, pool_adapt
from .constants import LABELS
from .data import fingerprint_frame, read_probabilities, read_train, write_probabilities
from .pool_compare import MIX_WEIGHTS, cross_fitted_mix, system_report
from .pool_pretrain import _json, ids_sha256, sha256_file, targets_of

COMPARISONS = (("pool_only", "adapted"), ("submitted", "adapted"), ("submitted", "adapted_mix"),
               ("adapted", "adapted_mix"))


def collect(runs: list[Path], official: pd.DataFrame, folds: pd.DataFrame, folds_sha256: str,
            split: str) -> tuple[dict[int, np.ndarray], dict]:
    """Out-of-fold scores of every official row after each epoch, and what the fits share.

    Each fold of the split must have exactly one complete fit among the run directories, made
    for these folds and these held-out rows, and all fits must share one recipe and one start.
    """
    ids, by_epoch, shared, summary = official["id"].to_numpy(), {}, None, []
    for fold in sorted(set(folds[split])):
        name = f"{split}-fold{fold}"
        found = [run / name for run in runs if (run / name / "fit.json").is_file()]
        if len(found) != 1:
            raise ValueError(f"Expected one complete fit of {name}; found {len(found)}")
        record = json.loads((found[0] / "fit.json").read_text())
        _, held = pool_adapt.partition(folds, name)
        if (record["partition"] != name or record["folds_sha256"] != folds_sha256
                or record["heldout_ids_sha256"] != ids_sha256(ids[held])
                or record["train_fingerprint"] != fingerprint_frame(official)):
            raise ValueError(f"The fit of {name} was made for other folds or passages")
        common = {key: record[key] for key in pool_adapt.SHARED}
        if shared is not None and common != shared:
            raise ValueError(f"The fit of {name} used another recipe or starting checkpoint")
        shared = common
        for entry in record["by_epoch"]:
            scores = by_epoch.setdefault(entry["epoch"], np.full((len(ids), len(LABELS)), np.nan))
            scores[held] = read_probabilities(found[0] / f"heldout-epoch{entry['epoch']}.parquet", ids[held])
        summary.append({"partition": name, "training_rows": record["training_rows"],
                        "heldout_rows": record["heldout_rows"], "train_seconds": record["train_seconds"],
                        "skipped_steps": record["skipped_steps"], "saturated_elements": record["saturated_elements"],
                        "mean_objective_by_epoch": [entry["mean_objective"] for entry in record["by_epoch"]]})
    if sorted(by_epoch) != list(range(1, shared["epochs"] + 1)) or any(np.isnan(scores).any() for scores in by_epoch.values()):
        raise ValueError("Some official passages have no out-of-fold score for some epoch")
    return by_epoch, {"shared": shared, "fits": summary}


def compare(official: pd.DataFrame, folds: np.ndarray, incumbent: np.ndarray, pool_only: np.ndarray,
            adapted_by_epoch: dict[int, np.ndarray], submitted_weight: float, *, samples: int = 10000,
            seed: int = 2026) -> dict:
    """All systems on every official row, with paired prompt-bootstrap comparisons.

    `adapted` is the last epoch. `adapted_mix` is `(1 - v) * incumbent + v * adapted` with each
    fold's v from the other folds. `submitted` is the incumbent and the pool-only adapters at
    the frozen weight of the submission.
    """
    truth, prompts = targets_of(official), official["prompt_id"].to_numpy()
    adapted = adapted_by_epoch[max(adapted_by_epoch)]
    mixed, weights = cross_fitted_mix(truth, incumbent, adapted, folds)
    systems = {"incumbent": incumbent, "pool_only": pool_only,
               "submitted": (1 - submitted_weight) * incumbent + submitted_weight * pool_only,
               "adapted": adapted, "adapted_mix": mixed}

    def all_rows(probabilities: np.ndarray) -> float:
        return float(balanced_accuracy_score(truth, probabilities.argmax(axis=1)))

    report = {"rows": len(truth), "submitted_weight": submitted_weight, "adapted_mix_weight_by_fold": weights,
              "systems": {name: system_report(truth, probabilities, folds) for name, probabilities in systems.items()},
              "adapted_by_epoch": {str(epoch): system_report(truth, scores, folds)
                                   for epoch, scores in sorted(adapted_by_epoch.items())},
              "adapted_mix_by_weight_all_rows": {str(v): all_rows((1 - v) * incumbent + v * adapted)
                                                 for v in MIX_WEIGHTS},
              "comparisons": {}}
    for first, second in COMPARISONS:
        report["comparisons"][f"{second}_minus_{first}"] = ensemble.prompt_bootstrap(
            truth, systems[first].argmax(axis=1), systems[second].argmax(axis=1), prompts, samples, seed)
    return report


def _reference_folds_sha256(plan: pd.DataFrame) -> str:
    """The hash under which ntl.style_adapt's lock pins a plan's outer and inner folds."""
    values = plan[["id", "outer_fold"] + [f"inner_{fold}" for fold in range(5)]].astype(str).to_numpy().ravel()
    return hashlib.sha256(json.dumps([str(value) for value in values], separators=(",", ":")).encode()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--folds", type=Path, required=True, help="the folds file of ntl.pool_adapt")
    parser.add_argument("--split", required=True, help="the split of the folds file to compare on")
    parser.add_argument("--runs", type=Path, nargs="+", required=True, help="output directories of ntl.pool_adapt fit")
    parser.add_argument("--pool-scores", type=Path, required=True, help="official-stepNNNNNN.parquet of stage 1")
    parser.add_argument("--reference", type=Path, required=True, help="the locked incumbent for this split")
    parser.add_argument("--plan", type=Path, required=True, help="the fold plan the incumbent was locked with")
    parser.add_argument("--groups", type=Path, help="CSV of id, prompt_id: the grouping the incumbent was locked under")
    parser.add_argument("--mix-recipe", type=Path, required=True, help="the submitted mix (ntl.pool_submit freeze)")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    official = read_train(args.train)
    ids = official["id"].to_numpy().astype(str)
    folds = pool_adapt.read_folds(args.folds, official)
    reference, recipe = json.loads(args.reference.read_text()), json.loads(args.mix_recipe.read_text())
    locked = np.load(args.reference.with_suffix(".npz"), allow_pickle=False)
    grouped = official
    if args.groups is not None:
        groups = pd.read_csv(args.groups, dtype=str, keep_default_na=False).set_index("id")["prompt_id"]
        grouped = official.assign(prompt_id=groups.loc[ids].to_numpy())
    plan = pd.read_csv(args.plan, dtype={"id": str, "prompt_id": str}, keep_default_na=False)
    if not np.array_equal(locked["ids"], ids) or reference["train_fingerprint"] != fingerprint_frame(grouped):
        raise ValueError("The locked incumbent is for other rows or another grouping")
    if (_reference_folds_sha256(plan) != reference["folds_sha256"]
            or not np.array_equal(plan.set_index("id").loc[ids, "outer_fold"].to_numpy(), folds[args.split].to_numpy())):
        raise ValueError("The split is not the one the incumbent was locked with")
    if recipe["official_scores_sha256"] != sha256_file(args.pool_scores):
        raise ValueError("The pool-only scores are not the ones the submitted mix was frozen on")
    pool_only = read_probabilities(args.pool_scores, ids)
    adapted_by_epoch, fits = collect(args.runs, official, folds, sha256_file(args.folds), args.split)
    if fits["shared"]["start"]["model_sha256"] != recipe["checkpoint"]["model_sha256"]:
        raise ValueError("Stage 2 did not start from the submitted mix's checkpoint")
    report = compare(official, folds[args.split].to_numpy(), locked["probabilities"], pool_only, adapted_by_epoch,
                     recipe["weight"])
    if report["systems"]["incumbent"]["balanced_accuracy"] != reference["balanced_accuracy"]:
        raise ValueError("The locked probabilities do not reproduce the incumbent's balanced accuracy")
    report.update(split=args.split, fits=fits, folds_sha256=sha256_file(args.folds),
                  reference_sha256=sha256_file(args.reference), pool_scores_sha256=sha256_file(args.pool_scores),
                  mix_recipe_sha256=sha256_file(args.mix_recipe))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report["adapted_scores_sha256"] = {}
    for epoch, scores in sorted(adapted_by_epoch.items()):
        table = args.output_dir / f"adapted-{args.split}-epoch{epoch}.parquet"
        write_probabilities(ids, scores, table)
        report["adapted_scores_sha256"][str(epoch)] = sha256_file(table)
    _json(args.output_dir / f"comparison-{args.split}.json", report)
    print(json.dumps({key: report[key] for key in ("adapted_mix_weight_by_fold", "adapted_mix_by_weight_all_rows",
                                                   "comparisons")}, indent=2))
    print(json.dumps({name: system["balanced_accuracy"] for name, system in report["systems"].items()}))
    print(json.dumps({f"adapted_epoch{epoch}": system["balanced_accuracy"]
                      for epoch, system in report["adapted_by_epoch"].items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
