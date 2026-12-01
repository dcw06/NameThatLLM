"""The submitted system with the adapters' share split between two pool-pretrained members.

The rule was fixed in docs/second-member.md before the second member had a score. The
candidate is `(1 - w) * incumbent + w * ((1 - u) * first + u * second)`, then the GLM
likelihood stage on the half of each fold to which that mix gives the most GLM probability.
`w` and the stage's weight are the submitted ones. Only `u` is chosen, and each fold takes it
from the other folds. The reference is the same pipeline at `u = 0`, which is the submitted
system, so the two are compared passage by passage.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from . import ensemble, pool_adapt
from . import glm_likelihood as gl
from .data import read_probabilities, read_train, write_probabilities
from .pool_adapt_compare import collect
from .pool_compare import system_report
from .pool_pretrain import _json, sha256_file, targets_of
from .selection import first_best

U_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
# The candidate must be above the reference on every split, and on one by this much or more
# with a 95% paired prompt-bootstrap interval above zero.
MIN_GAIN = 0.005
GLM_RECIPE_KIND = "glm-likelihood-recipe"
# What the two members' stage-2 fits must share. The start and the backbone differ.
SAME_RECIPE = ("config", "changes_from_stage_1", "train_fingerprint", "folds_sha256", "epochs")
SAME_POOL = ("pool_sha256", "selected_ids_sha256")
COMPARISONS = (("reference", "candidate"), ("first", "second"), ("first", "members"))


def candidate_scores(incumbent: np.ndarray, first: np.ndarray, second: np.ndarray, u: float, folds: np.ndarray,
                     member_log: np.ndarray, *, weight: float, glm_weight: float, select: tuple[str, ...],
                     cover: float) -> np.ndarray:
    """Scores whose largest entry is the label, for the share `u` of the second member."""
    system = (1 - weight) * incumbent + weight * ((1 - u) * first + u * second)
    return gl.blended(system, member_log, glm_weight, gl.selected(system, folds, select, cover))


def cross_fitted(truth: np.ndarray, by_u: dict[float, np.ndarray], folds: np.ndarray) -> tuple[np.ndarray, list[float]]:
    """Each fold's scores at the `u` that is best on the other folds' passages; ties keep the
    smaller `u`. Returns the scores and the `u` of each fold."""
    scores, chosen = np.empty_like(next(iter(by_u.values()))), []
    for fold in sorted(set(folds)):
        rest = folds != fold
        u = first_best(by_u, lambda option: float(balanced_accuracy_score(truth[rest], by_u[option][rest].argmax(axis=1))))
        scores[~rest] = by_u[u][~rest]
        chosen.append(u)
    return scores, chosen


def compare(official: pd.DataFrame, folds: np.ndarray, incumbent: np.ndarray, first: np.ndarray,
            second_by_epoch: dict[int, np.ndarray], member_log: np.ndarray, *, weight: float, glm_weight: float,
            select: tuple[str, ...], cover: float, samples: int = 10000, seed: int = 2026) -> dict:
    """The reference and the candidate on every official row, with a paired prompt bootstrap.

    `second` is the second member's last epoch. Reported next to them and deciding nothing:
    each member alone, their equal mix, how often they agree, and the candidate at each `u`.
    """
    truth, prompts = targets_of(official), official["prompt_id"].to_numpy()
    second = second_by_epoch[max(second_by_epoch)]
    by_u = {u: candidate_scores(incumbent, first, second, u, folds, member_log, weight=weight, glm_weight=glm_weight,
                                select=select, cover=cover) for u in U_GRID}
    candidate, chosen = cross_fitted(truth, by_u, folds)
    systems = {"reference": by_u[0.0], "candidate": candidate, "first": first, "second": second,
               "members": 0.5 * first + 0.5 * second}

    def accuracy(scores: np.ndarray) -> float:
        return float(balanced_accuracy_score(truth, scores.argmax(axis=1)))

    top_first, top_second = first.argmax(axis=1), second.argmax(axis=1)
    report = {"rows": len(truth), "u_grid": list(U_GRID), "u_by_fold": chosen, "system_weight": weight,
              "glm_weight": glm_weight, "select": list(select), "cover": cover,
              "systems": {name: system_report(truth, scores, folds) for name, scores in systems.items()},
              "second_by_epoch": {str(epoch): system_report(truth, scores, folds)
                                  for epoch, scores in sorted(second_by_epoch.items())},
              "candidate_by_u_all_rows": {str(u): accuracy(scores) for u, scores in by_u.items()},
              "members_by_u_all_rows": {str(u): accuracy((1 - u) * first + u * second) for u in U_GRID},
              "members_agree": {"same_top_label": float((top_first == top_second).mean()),
                                "only_first_right": float(((top_first == truth) & (top_second != truth)).mean()),
                                "only_second_right": float(((top_first != truth) & (top_second == truth)).mean()),
                                "both_wrong": float(((top_first != truth) & (top_second != truth)).mean())},
              "comparisons": {}}
    for before, after in COMPARISONS:
        report["comparisons"][f"{after}_minus_{before}"] = ensemble.prompt_bootstrap(
            truth, systems[before].argmax(axis=1), systems[after].argmax(axis=1), prompts, samples, seed)
    return report


def decide(reports: list[dict]) -> dict:
    """The rule over the splits' reports: above the reference on every split, and on at least
    one by `MIN_GAIN` or more with the interval above zero."""
    splits = [report["split"] for report in reports]
    if len(set(splits)) != len(splits) or len(splits) < 2:
        raise ValueError("The rule needs one report for each of two or more splits")
    for key in ("second_start", "glm_recipe_sha256", "mix_recipe_sha256", "u_grid"):
        if any(report[key] != reports[0][key] for report in reports):
            raise ValueError(f"The reports differ in {key}: they are not of one candidate")
    by_split = {}
    for report in reports:
        change = report["comparisons"]["candidate_minus_reference"]
        delta, low = change["balanced_accuracy_delta"], change["delta_95_interval"][0]
        by_split[report["split"]] = {
            "reference": report["systems"]["reference"]["balanced_accuracy"],
            "candidate": report["systems"]["candidate"]["balanced_accuracy"], "delta": delta,
            "delta_95_interval": change["delta_95_interval"], "u_by_fold": report["u_by_fold"],
            "above": delta > 0, "clear": delta >= MIN_GAIN and low > 0}
    above = all(entry["above"] for entry in by_split.values())
    clear = any(entry["clear"] for entry in by_split.values())
    return {"min_gain": MIN_GAIN, "by_split": by_split, "above_on_every_split": above, "clear_on_one_split": clear,
            "met": above and clear}


def _second_member(runs: list[Path], official: pd.DataFrame, folds_path: Path, split: str, first_fits: dict,
                   start_progress: Path) -> tuple[dict[int, np.ndarray], dict]:
    """The second member's out-of-fold scores by epoch, checked against the first member's
    stage 2 and against the checkpoint its own stage 2 was to start from."""
    by_epoch, fits = collect(runs, official, pool_adapt.read_folds(folds_path, official), sha256_file(folds_path), split)
    shared, reference = fits["shared"], first_fits["shared"]
    if any(shared[key] != reference[key] for key in SAME_RECIPE):
        raise ValueError("The second member's stage 2 used another recipe, other folds or other passages")
    if any(shared["start"].get(key) != reference["start"].get(key) for key in SAME_POOL):
        raise ValueError("The two members were pretrained on different pool passages")
    progress = json.loads(start_progress.read_text(encoding="utf-8"))
    if (shared["start"]["model_sha256"] != progress["files"]["model.pt"]
            or shared["model_revision"] != progress["identity"]["model_revision"]):
        raise ValueError("The second member's stage 2 did not start from the named checkpoint")
    if shared["start"]["model_sha256"] == reference["start"]["model_sha256"]:
        raise ValueError("The second member is the first one")
    return by_epoch, fits


def _compare(args: argparse.Namespace) -> int:
    official = read_train(args.train)
    ids, truth = official["id"].to_numpy().astype(str), targets_of(official)
    folds, system, recorded = gl.read_system(official, folds=args.folds, split=args.split, reference=args.reference,
                                             adapted_scores=args.first_scores,
                                             stage_2_comparison=args.stage_2_comparison, mix_recipe=args.mix_recipe)
    incumbent = np.load(args.reference.with_suffix(".npz"), allow_pickle=False)["probabilities"]
    first = read_probabilities(args.first_scores, ids)
    weight = json.loads(args.mix_recipe.read_text())["weight"]
    second_by_epoch, fits = _second_member(args.second_runs, official, args.folds, args.split, recorded["fits"],
                                           args.second_start)
    recipe, glm = json.loads(args.glm_recipe.read_text()), json.loads(args.glm_comparison.read_text())
    tables = {model: sorted(sha256_file(path) for path in getattr(args, model)) for model in gl.MODELS}
    if (recipe.get("kind") != GLM_RECIPE_KIND or glm["split"] != args.split
            or glm["folds_sha256"] != sha256_file(args.folds)
            or glm["stage_2_comparison_sha256"] != sha256_file(args.stage_2_comparison)
            or glm["mix_recipe_sha256"] != sha256_file(args.mix_recipe)
            or (glm["select"], glm["cover"], glm["member_c"]) != (recipe["select"], recipe["cover"], recipe["member"]["c"])
            or any(sorted(glm["feature_tables"][model].values()) != tables[model] for model in gl.MODELS)):
        raise ValueError("The GLM stage's recipe, comparison or feature tables are not the submitted system's")
    features = gl.feature_matrix(*(gl.read_features(getattr(args, model), ids) for model in gl.MODELS))
    member_log = gl.member_log_probabilities(features, truth, folds, c=recipe["member"]["c"])
    report = compare(official, folds, incumbent, first, second_by_epoch, member_log, weight=weight,
                     glm_weight=recipe["weight"], select=tuple(recipe["select"]), cover=recipe["cover"])
    reference = report["systems"]["reference"]["balanced_accuracy"]
    if (not np.array_equal((1 - weight) * incumbent + weight * first, system)
            or reference != glm["candidate_by_weight_all_rows"][str(recipe["weight"])]):
        raise ValueError("The reference does not reproduce the submitted system's recorded balanced accuracy")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report.update(split=args.split, second_fits=fits, second_start=fits["shared"]["start"],
                  second_model_revision=fits["shared"]["model_revision"],
                  first_start=recorded["fits"]["shared"]["start"], folds_sha256=sha256_file(args.folds),
                  stage_2_comparison_sha256=sha256_file(args.stage_2_comparison),
                  mix_recipe_sha256=sha256_file(args.mix_recipe), glm_recipe_sha256=sha256_file(args.glm_recipe),
                  glm_comparison_sha256=sha256_file(args.glm_comparison), second_scores_sha256={})
    for epoch, scores in sorted(second_by_epoch.items()):
        table = args.output_dir / f"second-{args.split}-epoch{epoch}.parquet"
        write_probabilities(ids, scores, table)
        report["second_scores_sha256"][str(epoch)] = sha256_file(table)
    _json(args.output_dir / f"comparison-{args.split}.json", report)
    print(json.dumps({key: report[key] for key in ("u_by_fold", "candidate_by_u_all_rows", "members_by_u_all_rows",
                                                   "members_agree", "comparisons")}, indent=2))
    print(json.dumps({name: entry["balanced_accuracy"] for name, entry in report["systems"].items()}))
    print(json.dumps({f"second_epoch{epoch}": entry["balanced_accuracy"]
                      for epoch, entry in report["second_by_epoch"].items()}))
    return 0


def _decide(args: argparse.Namespace) -> int:
    decision = decide([json.loads(path.read_text()) for path in args.comparisons])
    decision["comparisons"] = {str(path): sha256_file(path) for path in args.comparisons}
    _json(args.output, decision)
    print(json.dumps(decision, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("compare", help="the reference and the candidate on one split")
    one.add_argument("--train", type=Path, required=True)
    one.add_argument("--folds", type=Path, required=True, help="the folds file of ntl.pool_adapt")
    one.add_argument("--split", required=True, help="the split of the folds file to compare on")
    one.add_argument("--reference", type=Path, required=True, help="the locked incumbent for this split")
    one.add_argument("--first-scores", type=Path, required=True,
                     help="adapted-SPLIT-epochN.parquet of ntl.pool_adapt_compare: the first member")
    one.add_argument("--stage-2-comparison", type=Path, required=True,
                     help="comparison-SPLIT.json of ntl.pool_adapt_compare, which pins the three files above")
    one.add_argument("--mix-recipe", type=Path, required=True, help="the submitted stage-2 mix")
    one.add_argument("--second-runs", type=Path, nargs="+", required=True,
                     help="output directories of the second member's ntl.pool_adapt fit")
    one.add_argument("--second-start", type=Path, required=True,
                     help="progress.json of the stage-1 checkpoint the second member's stage 2 starts from")
    one.add_argument("--glm-recipe", type=Path, required=True, help="the submitted GLM likelihood recipe")
    one.add_argument("--glm-comparison", type=Path, required=True,
                     help="comparison-SPLIT.json of ntl.glm_likelihood for the submitted system")
    for model in gl.MODELS:
        one.add_argument(f"--{model}", type=Path, nargs="+", required=True,
                         help=f"the public {model}_features.csv tables of that comparison")
    one.add_argument("--output-dir", type=Path, required=True)
    one.set_defaults(run=_compare)
    rule = commands.add_parser("decide", help="the rule over the splits' comparisons")
    rule.add_argument("--comparisons", type=Path, nargs="+", required=True, help="comparison-SPLIT.json of `compare`")
    rule.add_argument("--output", type=Path, required=True)
    rule.set_defaults(run=_decide)
    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    raise SystemExit(main())
