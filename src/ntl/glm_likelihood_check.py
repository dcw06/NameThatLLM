"""Do likelihood features computed in this project's notebook equal the public ones?

The check notebook (scripts/prepare_glm_likelihood_check.py) scores a sample of official
passages under both GLM models. The member is fit on the public tables of all official
passages; the check is whether it says the same about the sampled passages from the computed
features as from the public ones.

Three further reports are optional. With the system's scores: the labels of the blend on the
sampled passages from the computed features against the labels from the public ones. With
tables made under other settings: what the member says from those, as the example of a
pipeline that is set up wrongly. With the run's directory: the seconds each model costs.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import glm_likelihood as gl
from .constants import LABELS
from .data import read_train
from .pool_pretrain import _json, sha256_file, targets_of

# The limits of the check run, set before it (docs/glm-likelihood.md).
MIN_AGREEMENT = 0.95
MAX_MEAN_DIFFERENCE = 0.02
SYSTEM_ARGUMENTS = ("folds", "split", "reference", "adapted_scores", "stage_2_comparison", "mix_recipe", "recipe")


def fit_member(features: np.ndarray, truth: np.ndarray, *, c: float = gl.MEMBER_C):
    """The member on every given passage: standardization, then logistic regression."""
    if set(truth) != set(range(len(LABELS))):
        raise ValueError("The passages do not hold every class")
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=5000)).fit(features, truth)


def _member_agreement(recorded: np.ndarray, fresh: np.ndarray, truth: np.ndarray) -> dict:
    """What the member says from other features (`fresh`) against what it says from the public ones."""
    pair = [LABELS.index(name) for name in gl.SELECT]
    of_pair = np.isin(truth, pair)
    return {"argmax_agreement": float((recorded.argmax(axis=1) == fresh.argmax(axis=1)).mean()),
            "mean_abs_difference": float(np.abs(recorded - fresh).mean()),
            "max_abs_difference": float(np.abs(recorded - fresh).max()),
            "pair_passages": int(of_pair.sum()),
            "pair_choice_agreement": float((recorded[of_pair][:, pair].argmax(axis=1)
                                            == fresh[of_pair][:, pair].argmax(axis=1)).mean()) if of_pair.any() else None,
            "accuracy_recorded": float((recorded.argmax(axis=1) == truth).mean()),
            "accuracy_fresh": float((fresh.argmax(axis=1) == truth).mean())}


def agreement(public: dict[str, np.ndarray], computed: dict[str, np.ndarray], rows: np.ndarray,
              truth: np.ndarray, contrast: dict[str, np.ndarray] | None = None) -> dict:
    """How far the computed features of the passages `rows` are from the public ones, feature by
    feature and in what the member makes of them.

    `public` holds each model's table for all official passages and `computed` for the sampled
    ones, in the order of `rows`. Feature differences are in standard deviations of the feature
    over all official passages. `contrast` holds tables of all official passages made under
    other settings; the member's answers from their sampled rows are reported next to the
    answers from the computed features.
    """
    report = {"passages": len(rows), "features": {}}
    for model in gl.MODELS:
        scale = public[model].std(axis=0)
        difference = np.abs(computed[model] - public[model][rows]) / np.where(scale > 0, scale, 1.0)
        tokens = gl.FEATURES.index("n_tok")
        report["features"][model] = {
            "same_token_count": int((computed[model][:, tokens] == public[model][rows][:, tokens]).sum()),
            "mean_abs_difference_in_sd": dict(zip(gl.FEATURES, map(float, difference.mean(axis=0)))),
            "max_abs_difference_in_sd": dict(zip(gl.FEATURES, map(float, difference.max(axis=0)))),
            "mean_abs_difference_lp_mean": float(np.abs(
                computed[model] - public[model][rows])[:, gl.FEATURES.index("lp_mean")].mean()),
            "median_abs_difference_lp_mean": float(np.median(np.abs(
                computed[model] - public[model][rows])[:, gl.FEATURES.index("lp_mean")]))}
    everything = gl.feature_matrix(*(public[model] for model in gl.MODELS))
    member = fit_member(everything, truth)
    recorded = member.predict_proba(everything[rows])
    fresh = member.predict_proba(gl.feature_matrix(*(computed[model] for model in gl.MODELS)))
    report["member"] = _member_agreement(recorded, fresh, truth[rows])
    if contrast is not None:
        other = member.predict_proba(gl.feature_matrix(*(contrast[model][rows] for model in gl.MODELS)))
        report["contrast"] = _member_agreement(recorded, other, truth[rows])
    report.update(min_agreement=MIN_AGREEMENT, max_mean_difference=MAX_MEAN_DIFFERENCE,
                  reproduced=bool(report["member"]["argmax_agreement"] >= MIN_AGREEMENT
                                  and report["member"]["mean_abs_difference"] <= MAX_MEAN_DIFFERENCE))
    return report


def blend(truth: np.ndarray, folds: np.ndarray, system: np.ndarray, public: dict[str, np.ndarray],
          computed: dict[str, np.ndarray], rows: np.ndarray, *, weight: float, cover: float,
          select: tuple[str, ...] = gl.SELECT) -> dict:
    """The blend's labels on the passages `rows`, from the public features and from the computed ones.

    As in the probe, each fold's member is fit on the public features of the other folds and
    the selection is the `cover` share of each fold with the most system probability of
    `select`. The member then scores the sampled passages twice. `weight` is the frozen one.
    """
    everything = gl.feature_matrix(*(public[model] for model in gl.MODELS))
    replaced = everything.copy()
    replaced[rows] = gl.feature_matrix(*(computed[model] for model in gl.MODELS))
    mask = gl.selected(system, folds, select, cover)
    scores = {"system": np.log(np.maximum(system, gl.FLOOR)),
              "from_public": gl.blended(system, gl.member_log_probabilities(everything, truth, folds), weight, mask),
              "from_computed": gl.blended(
                  system, gl.member_log_probabilities(everything, truth, folds, scored=replaced), weight, mask)}
    labels = {name: values.argmax(axis=1)[rows] for name, values in scores.items()}
    target, pair = truth[rows], [LABELS.index(name) for name in select]
    of_pair, right = np.isin(target, pair), {name: predicted == target for name, predicted in labels.items()}
    differ = labels["from_public"] != labels["from_computed"]
    report = {"passages": len(rows), "selected": int(mask[rows].sum()), "weight": weight, "cover": cover,
              "select": list(select), "pair_passages": int(of_pair.sum()), "systems": {},
              "labels_that_differ": int(differ.sum()),
              "differing_right_from_public": int(right["from_public"][differ].sum()),
              "differing_right_from_computed": int(right["from_computed"][differ].sum()),
              "label_agreement_on_selected": float((~differ)[mask[rows]].mean()) if mask[rows].any() else None}
    for name, predicted in labels.items():
        report["systems"][name] = {
            "correct": int(right[name].sum()),
            # mean recall over the classes the sample holds
            "balanced_accuracy": float(np.mean([right[name][target == index].mean() for index in np.unique(target)])),
            "pair_recall": int(right[name][of_pair].sum()),
            "labels_changed_from_system": int((predicted != labels["system"]).sum()),
            "gained": int((right[name] & ~right["system"]).sum()), "lost": int((~right[name] & right["system"]).sum())}
    return report


def costs(run: Path) -> dict:
    """Each model's fixed seconds and seconds per passage in a run of the public pipeline.

    The binary's log gives the seconds spent scoring in every layer segment; the rest of the
    pipeline's total (loading the segments, tokenizing, starting) does not grow with the passages.
    """
    report = {}
    for model in gl.MODELS:
        timing = json.loads((run / f"{model}_timing.json").read_text())
        log = (run / f"{model}_run.log").read_text(errors="replace")
        done = re.findall(r"ntl-segrun: done\. load ([\d.]+) s, compute ([\d.]+) s", log)
        if len(done) != len(timing["segments"]) or timing["n_done"] != timing["n_texts"] or not timing["n_texts"]:
            raise ValueError(f"The {model} log does not hold one finished run per layer segment for every passage")
        compute = sum(float(seconds) for _, seconds in done)
        report[model] = {"fixed": timing["total_s"] - compute, "per_passage": compute / timing["n_texts"],
                         "passages": timing["n_texts"], "rows": timing["n_rows"], "seconds": timing["total_s"],
                         "load_seconds": sum(float(seconds) for seconds, _ in done), "compute_seconds": compute}
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    for model in gl.MODELS:
        parser.add_argument(f"--{model}", type=Path, nargs="+", required=True,
                            help=f"public {model}_features.csv tables; together, every official passage once")
        parser.add_argument(f"--computed-{model}", type=Path, required=True,
                            help=f"{model}_features.csv of the check notebook")
        parser.add_argument(f"--contrast-{model}", type=Path, nargs="+",
                            help=f"{model} tables of every official passage made under other settings")
    parser.add_argument("--folds", type=Path, help="with the six below: also compare the blend's labels")
    parser.add_argument("--split")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--adapted-scores", type=Path)
    parser.add_argument("--stage-2-comparison", type=Path)
    parser.add_argument("--mix-recipe", type=Path)
    parser.add_argument("--recipe", type=Path, help="the frozen stage, for its weight, cover and selection")
    parser.add_argument("--run-dir", type=Path, help="the check notebook's output: also report the seconds")
    parser.add_argument("--costs", type=Path, help="with --run-dir: write the fixed and per-passage seconds here")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    given = [getattr(args, name) is not None for name in SYSTEM_ARGUMENTS]
    contrasted = [getattr(args, f"contrast_{model}") is not None for model in gl.MODELS]
    if any(given) != all(given) or any(contrasted) != all(contrasted) or (args.costs and not args.run_dir):
        raise SystemExit("Give all of the system's files or none, both contrast tables or none, and --costs with --run-dir")
    official = read_train(args.train)
    ids = official["id"].to_numpy().astype(str)
    public = {model: gl.read_features(getattr(args, model), ids) for model in gl.MODELS}
    sampled = [pd.read_csv(getattr(args, f"computed_{model}"), dtype={"id": str}, keep_default_na=False)["id"].tolist()
               for model in gl.MODELS]
    if sampled[0] != sampled[1] or not set(sampled[0]) <= set(ids):
        raise ValueError("The two computed tables must hold the same official passages in the same order")
    sample = np.asarray(sampled[0])
    computed = {model: gl.read_features([getattr(args, f"computed_{model}")], sample) for model in gl.MODELS}
    rows = pd.Series(np.arange(len(ids)), index=ids).loc[sample].to_numpy()
    contrast = ({model: gl.read_features(getattr(args, f"contrast_{model}"), ids) for model in gl.MODELS}
                if all(contrasted) else None)
    truth = targets_of(official)
    report = agreement(public, computed, rows, truth, contrast)
    report["computed_tables"] = {model: sha256_file(getattr(args, f"computed_{model}")) for model in gl.MODELS}
    report["public_tables"] = {model: {str(path): sha256_file(path) for path in getattr(args, model)}
                               for model in gl.MODELS}
    if contrast is not None:
        report["contrast_tables"] = {model: {str(path): sha256_file(path) for path in getattr(args, f"contrast_{model}")}
                                     for model in gl.MODELS}
    if all(given):
        folds, system, _ = gl.read_system(official, folds=args.folds, split=args.split, reference=args.reference,
                                          adapted_scores=args.adapted_scores,
                                          stage_2_comparison=args.stage_2_comparison, mix_recipe=args.mix_recipe)
        recipe = json.loads(args.recipe.read_text())
        report["blend"] = {"split": args.split, "recipe_sha256": sha256_file(args.recipe),
                           **blend(truth, folds, system, public, computed, rows, weight=recipe["weight"],
                                   cover=recipe["cover"], select=tuple(recipe["select"]))}
    if args.run_dir is not None:
        report["costs"] = costs(args.run_dir)
        if args.costs is not None:
            _json(args.costs, {model: {key: report["costs"][model][key] for key in ("fixed", "per_passage")}
                               for model in gl.MODELS})
    _json(args.output, report)
    shown = {"passages": report["passages"], "member": report["member"], "reproduced": report["reproduced"],
             **{model: {key: report["features"][model][key] for key in
                        ("same_token_count", "mean_abs_difference_lp_mean", "median_abs_difference_lp_mean")}
                for model in gl.MODELS}}
    shown.update({key: report[key] for key in ("contrast", "blend", "costs") if key in report})
    print(json.dumps(shown, indent=2))
    if not report["reproduced"]:
        raise SystemExit("The computed features do not reproduce what the member says from the public ones")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
