"""Do likelihood features computed in this project's notebook equal the public ones?

The check notebook (scripts/prepare_glm_likelihood_check.py) scores a sample of official
passages under both GLM models. The member is fit on the public tables of all official
passages; the check is whether it says the same about the sampled passages from the computed
features as from the public ones.
"""

from __future__ import annotations

import argparse
import json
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

MIN_AGREEMENT = 0.95
MAX_MEAN_DIFFERENCE = 0.02


def fit_member(features: np.ndarray, truth: np.ndarray, *, c: float = gl.MEMBER_C):
    """The member on every given passage: standardization, then logistic regression."""
    if set(truth) != set(range(len(LABELS))):
        raise ValueError("The passages do not hold every class")
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=5000)).fit(features, truth)


def agreement(public: dict[str, np.ndarray], computed: dict[str, np.ndarray], rows: np.ndarray,
              truth: np.ndarray) -> dict:
    """How far the computed features of the passages `rows` are from the public ones, feature by
    feature and in what the member makes of them.

    `public` holds each model's table for all official passages and `computed` for the sampled
    ones, in the order of `rows`. Feature differences are in standard deviations of the feature
    over all official passages.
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
                computed[model] - public[model][rows])[:, gl.FEATURES.index("lp_mean")].mean())}
    everything = gl.feature_matrix(*(public[model] for model in gl.MODELS))
    member = fit_member(everything, truth)
    recorded = member.predict_proba(everything[rows])
    fresh = member.predict_proba(gl.feature_matrix(*(computed[model] for model in gl.MODELS)))
    pair = [LABELS.index(name) for name in gl.SELECT]
    of_pair = np.isin(truth[rows], pair)
    report["member"] = {
        "argmax_agreement": float((recorded.argmax(axis=1) == fresh.argmax(axis=1)).mean()),
        "mean_abs_difference": float(np.abs(recorded - fresh).mean()),
        "max_abs_difference": float(np.abs(recorded - fresh).max()),
        "pair_passages": int(of_pair.sum()),
        "pair_choice_agreement": float((recorded[of_pair][:, pair].argmax(axis=1)
                                        == fresh[of_pair][:, pair].argmax(axis=1)).mean()) if of_pair.any() else None,
        "accuracy_recorded": float((recorded.argmax(axis=1) == truth[rows]).mean()),
        "accuracy_fresh": float((fresh.argmax(axis=1) == truth[rows]).mean())}
    report.update(min_agreement=MIN_AGREEMENT, max_mean_difference=MAX_MEAN_DIFFERENCE,
                  reproduced=bool(report["member"]["argmax_agreement"] >= MIN_AGREEMENT
                                  and report["member"]["mean_abs_difference"] <= MAX_MEAN_DIFFERENCE))
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    for model in gl.MODELS:
        parser.add_argument(f"--{model}", type=Path, nargs="+", required=True,
                            help=f"public {model}_features.csv tables; together, every official passage once")
        parser.add_argument(f"--computed-{model}", type=Path, required=True,
                            help=f"{model}_features.csv of the check notebook")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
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
    report = agreement(public, computed, rows, targets_of(official))
    report["computed_tables"] = {model: sha256_file(getattr(args, f"computed_{model}")) for model in gl.MODELS}
    report["public_tables"] = {model: {str(path): sha256_file(path) for path in getattr(args, model)}
                               for model in gl.MODELS}
    _json(args.output, report)
    print(json.dumps({"passages": report["passages"], "member": report["member"], "reproduced": report["reproduced"],
                      **{model: {key: report["features"][model][key] for key in
                                 ("same_token_count", "mean_abs_difference_lp_mean")} for model in gl.MODELS}}, indent=2))
    if not report["reproduced"]:
        raise SystemExit("The computed features do not reproduce what the member says from the public ones")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
