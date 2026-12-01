"""Submission path for a second pool-pretrained member (docs/second-member.md).

The adapters' share of the submitted mix is split between two members:
`(1 - u) * first + u * second` on class probabilities, with `u` frozen beforehand. A frozen
recipe names the second member's stage-2 fit and the stage-1 checkpoint it started from by
the SHA-256 of their weights. The second member is scored through ntl.pool_submit's path on
its own backbone, and the combined probabilities take the first member's place in the mix
and the GLM likelihood stage, which are unchanged.

The checks are the first member's: the fit must know the passages it was fitted on, and the
scoring path must reproduce the scores the stage-1 run recorded for the official passages.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import pool_submit
from .constants import LABELS
from .data import fingerprint_frame, read_probabilities, read_test, read_train, write_probabilities
from .pool_adapt import SHARED as SHARED_BY_FITS
from .pool_pretrain import _json, sha256_file
from .selection import first_best

RECIPE_KIND = "pool-pair-recipe"


def freeze_recipe(official: pd.DataFrame, checkpoint: dict, start: dict, comparison: dict, decision: dict, *,
                  comparison_sha256: str, start_scores_sha256: str, mix_recipe_sha256: str,
                  glm_recipe_sha256: str) -> dict:
    """Fix `u` at the share that is best on all rows of `comparison`; ties keep the smaller.

    `comparison` is a split's report of ntl.second_member and `decision` its rule over the
    splits, which must be met and must count this report. `checkpoint` is the second member's
    fit on every official passage, `start` the stage-1 checkpoint it started from. The fold
    fits behind the comparison must share that fit's recipe and start, and the comparison
    must be for the system the two other recipes freeze.
    """
    if not decision.get("met") or comparison_sha256 not in decision["comparisons"].values():
        raise ValueError("The rule is not met for this comparison; there is nothing to freeze")
    if checkpoint.get("stage") != 2 or checkpoint["train_fingerprint"] != fingerprint_frame(official):
        raise ValueError("Expected the second member's fit on every official passage of this training file")
    if comparison["second_fits"]["shared"] != {key: checkpoint[key] for key in SHARED_BY_FITS}:
        raise ValueError("The held-out scores come from fits of another recipe or starting checkpoint")
    if (start["model_sha256"] != checkpoint["start"]["model_sha256"]
            or start["model_revision"] != checkpoint["model_revision"]):
        raise ValueError("The stage-1 checkpoint is not the one the fit started from")
    if (comparison["mix_recipe_sha256"], comparison["glm_recipe_sha256"]) != (mix_recipe_sha256, glm_recipe_sha256):
        raise ValueError("The comparison is for another mix recipe or another GLM likelihood recipe")
    by_u = comparison["candidate_by_u_all_rows"]
    u = first_best(comparison["u_grid"], lambda option: by_u[str(option)])
    if not 0 < u <= 1:
        raise ValueError("The comparison gives the second member no share; there is nothing to freeze")
    heldout = comparison["systems"]["second"]["balanced_accuracy"]
    return {"schema_version": 1, "kind": RECIPE_KIND, "labels": list(LABELS), "u": u, "balanced_accuracy_by_u": by_u,
            "checkpoint": checkpoint, "start": {**start, "official_scores_sha256": start_scores_sha256},
            "check": {"kind": pool_submit.FITTED_CHECK, "heldout_balanced_accuracy": heldout,
                      "margin": pool_submit.FITTED_MARGIN,
                      "min_balanced_accuracy": heldout + pool_submit.FITTED_MARGIN},
            "mix_recipe_sha256": mix_recipe_sha256, "glm_recipe_sha256": glm_recipe_sha256,
            "train_fingerprint": fingerprint_frame(official),
            "validation": {"comparison_sha256": comparison_sha256, "split": comparison["split"],
                           "decision": {key: decision[key] for key in (
                               "min_gain", "by_split", "above_on_every_split", "clear_on_one_split", "met")}}}


def _checked(recipe: dict) -> dict:
    if (recipe.get("schema_version") != 1 or recipe.get("kind") != RECIPE_KIND
            or recipe.get("labels") != list(LABELS) or not 0 < recipe.get("u", 0) <= 1
            or not all(pool_submit.pinned_checkpoint(recipe.get(key) or {}) for key in ("checkpoint", "start"))
            or (recipe.get("check") or {}).get("kind") != pool_submit.FITTED_CHECK
            or "official_scores_sha256" not in recipe["start"]):
        raise ValueError("Unsupported pool pair recipe")
    return recipe


def combine(first: np.ndarray, second: np.ndarray, recipe: dict) -> tuple[np.ndarray, dict]:
    """The adapters' class probabilities: the two members at the frozen share."""
    u = _checked(recipe)["u"]
    if first.shape != second.shape or first.ndim != 2 or first.shape[1] != len(LABELS):
        raise ValueError("Expected one row of class probabilities per passage from both members")
    combined = (1 - u) * first + u * second
    top, top_first, top_second = combined.argmax(axis=1), first.argmax(axis=1), second.argmax(axis=1)
    return combined, {"rows": len(combined), "u": u, "same_top_label": float((top_first == top_second).mean()),
                      "changed_from_first": int((top != top_first).sum()),
                      "changed_from_second": int((top != top_second).sum())}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("freeze", help="fix the second member's share and pin its checkpoints")
    freeze.add_argument("--train", type=Path, required=True)
    freeze.add_argument("--checkpoint", type=Path, required=True, help="the `all` fit of the second member's stage 2")
    freeze.add_argument("--kernel", required=True, help="owner/slug/version of the notebook that saved that fit")
    freeze.add_argument("--start", type=Path, required=True, help="the stage-1 checkpoint that fit started from")
    freeze.add_argument("--start-kernel", required=True, help="owner/slug/version of the notebook that saved it")
    freeze.add_argument("--start-scores", type=Path, required=True,
                        help="official-stepNNNNNN.parquet that the stage-1 run recorded at that checkpoint")
    freeze.add_argument("--comparison", type=Path, required=True,
                        help="comparison-SPLIT.json of ntl.second_member: its all-row scores choose the share")
    freeze.add_argument("--decision", type=Path, required=True, help="decision.json of ntl.second_member")
    freeze.add_argument("--mix-recipe", type=Path, required=True)
    freeze.add_argument("--glm-recipe", type=Path, required=True)
    freeze.add_argument("--output", type=Path, required=True)
    scoring = commands.add_parser("score", help="the second member's class probabilities for a test file")
    scoring.add_argument("--test", type=Path, required=True)
    scoring.add_argument("--model-path", type=Path, required=True)
    scoring.add_argument("--checkpoint", type=Path, required=True)
    scoring.add_argument("--recipe", type=Path, required=True)
    scoring.add_argument("--start", action="store_true", help="score with the stage-1 checkpoint the recipe pins")
    scoring.add_argument("--output", type=Path, required=True)
    scoring.add_argument("--device", default="cuda:0")
    combining = commands.add_parser("combine", help="the two members' probabilities at the frozen share")
    combining.add_argument("--test", type=Path, required=True)
    combining.add_argument("--first", type=Path, required=True)
    combining.add_argument("--second", type=Path, required=True)
    combining.add_argument("--recipe", type=Path, required=True)
    combining.add_argument("--output", type=Path, required=True)
    for name, text in (("fitted", "fresh scores of the passages the second member was fitted on"),
                       ("reproduce", "fresh stage-1 scores of official passages against the recorded ones")):
        check = commands.add_parser(name, help=text)
        check.add_argument("--scores", type=Path, required=True)
        check.add_argument("--sources", type=Path, required=True, help="CSV of id, source_id (an official passage)")
        check.add_argument("--train" if name == "fitted" else "--recorded", type=Path, required=True)
        check.add_argument("--recipe", type=Path, required=True)
        check.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "freeze":
        if args.output.exists():
            raise ValueError("Use a new output path; a frozen recipe must not be overwritten")
        start = pool_submit.checkpoint_record(args.start, args.start_kernel)
        if args.start_scores.name != f"official-step{start['step']:06d}.parquet":
            raise ValueError("The scores are not the ones recorded at the stage-1 checkpoint's step")
        recipe = freeze_recipe(
            read_train(args.train), pool_submit.checkpoint_record(args.checkpoint, args.kernel), start,
            json.loads(args.comparison.read_text()), json.loads(args.decision.read_text()),
            comparison_sha256=sha256_file(args.comparison), start_scores_sha256=sha256_file(args.start_scores),
            mix_recipe_sha256=sha256_file(args.mix_recipe), glm_recipe_sha256=sha256_file(args.glm_recipe))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        _json(args.output, recipe)
        print(json.dumps({key: recipe[key] for key in ("u", "balanced_accuracy_by_u", "check")}, indent=2))
        return 0
    recipe = _checked(json.loads(args.recipe.read_text()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.command in ("fitted", "reproduce"):
        sources = pd.read_csv(args.sources, dtype=str, keep_default_na=False)
        scores = read_probabilities(args.scores, sources["id"].tolist())
        if args.command == "fitted":
            report = pool_submit.fitted(scores, sources["source_id"].tolist(), read_train(args.train),
                                        recipe["check"]["min_balanced_accuracy"])
        else:
            if sha256_file(args.recorded) != recipe["start"]["official_scores_sha256"]:
                raise ValueError("The recorded scores are not the ones the recipe pins")
            report = pool_submit.reproduce(scores, sources["source_id"].tolist(), pd.read_parquet(args.recorded))
        _json(args.output, report)
        print(json.dumps(report, indent=2))
        if not report[{"fitted": "fitted", "reproduce": "reproduced"}[args.command]]:
            raise ValueError("The second member does not know the passages it was fitted on" if args.command == "fitted"
                             else "The stage-1 checkpoint does not reproduce its recorded scores on official passages")
        return 0
    test = read_test(args.test)
    ids = test["id"].tolist()
    if args.command == "score":
        probabilities, profile = pool_submit.score_checkpoint(
            test["text"].tolist(), args.model_path, args.checkpoint, recipe["start" if args.start else "checkpoint"],
            args.output.parent / "scratch", args.device)
    else:
        probabilities, profile = combine(read_probabilities(args.first, ids), read_probabilities(args.second, ids), recipe)
    write_probabilities(ids, probabilities, args.output)
    _json(args.output.with_name(f"{args.output.stem}_profile.json"), profile)
    print(json.dumps(profile, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
