"""A linear n-gram member trained on the Open Pool and the official passages (docs/ngram-member.md).

Four TF-IDF views of a passage (characters, words, word shapes, function words), with
vocabularies fit on the pool only, feed a one-vs-rest logistic regression trained by
stochastic gradient descent on a capped selection of the pool and on the official passages of
the training folds. The member's scores, times a weight `t`, are added to the log of the
submitted system's mix; the head on pairs of test passages and the GLM likelihood stage follow
as submitted. `alpha` and `t` are chosen by fold, each fold from the other folds. The reference
is the same computation at `t = 0`, which is the submitted system without its head.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import balanced_accuracy_score, recall_score

from . import ensemble, mate_head, pool_adapt, pool_pretrain
from . import prompt_mates as pm
from .constants import LABELS
from .data import fingerprint_frame, read_train
from .pool_pretrain import _json, ids_sha256, sha256_file, targets_of
from .selection import first_best

CAP = 10_000
POOL_WEIGHT = 0.5
ALPHAS = (0.0001, 0.00001)
WEIGHTS = (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)
EPOCHS = 30
SEED = 2026
# The rule: above the reference on every split, and on one by this much or more with a 95%
# paired prompt-bootstrap interval above zero.
MIN_GAIN = 0.005
# The reference: no member. Then by weight, then from the larger alpha to the smaller, so that
# ties keep the smaller weight and the stronger regularization.
OPTIONS = ((0.0, None), *((weight, alpha) for weight in WEIGHTS[1:] for alpha in ALPHAS))
TOKEN = re.compile(r"\w+|[^\w\s]")
FUNCTION_WORDS = frozenset("""
a about above after again against all almost also although always am among an and another any anyone anything are
around as at be because been before being below between both but by can cannot could did do does doing down during
each either enough even ever every few for from further had has have having he her here hers herself him himself his
how however i if in indeed into is it its itself just least less many may me might more moreover most much must my
myself neither never nevertheless no nor not nothing now of off often on once one only or other others our ours
ourselves out over own perhaps rather same shall she should since so some such than that the their theirs them
themselves then there therefore these they this those though through thus to too toward under until up upon us very
was we were what when where whether which while who whom whose why will with within without would yet you your yours
yourself yourselves
""".split())


def shapes(text: str) -> str:
    """The passage with every capitalised word written X, every lower-case run x and every
    number 9: its punctuation and casing without its vocabulary."""
    return re.sub(r"[a-z]+", "x", re.sub(r"[A-Z][a-z]*", "X", re.sub(r"\d+", "9", text)))


def functions(text: str) -> str:
    """The passage's words and punctuation marks, with every word that is not a function
    word written `_`. Punctuation marks stay."""
    return " ".join(token if token.lower() in FUNCTION_WORDS or not token[0].isalnum() and token[0] != "_" else "_"
                    for token in TOKEN.findall(text))


def vectorizers() -> dict[str, TfidfVectorizer]:
    """The four views, unfitted. A term must occur in three passages."""
    shared = {"min_df": 3, "sublinear_tf": True, "lowercase": False, "dtype": np.float64}
    return {"characters": TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), **shared),
            "words": TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b|[^\w\s]", **shared),
            "shapes": TfidfVectorizer(analyzer="char", ngram_range=(1, 4), preprocessor=shapes, **shared),
            "functions": TfidfVectorizer(ngram_range=(1, 3), token_pattern=r"\S+", preprocessor=functions, **shared)}


def fit_views(texts: list[str]) -> tuple[dict[str, TfidfVectorizer], sp.csr_matrix]:
    """Vocabularies of the four views from these passages (the pool's), and the passages in
    them, side by side."""
    fitted = vectorizers()
    return fitted, sp.hstack([view.fit_transform(texts) for view in fitted.values()], format="csr")


def in_views(fitted: dict[str, TfidfVectorizer], texts: list[str]) -> sp.csr_matrix:
    return sp.hstack([view.transform(texts) for view in fitted.values()], format="csr")


def capped(selected: pd.DataFrame, cap: int = CAP, seed: int = SEED) -> pd.DataFrame:
    """At most `cap` pool passages of each label, drawn with `seed`, in the order of their ids."""
    rng, kept = np.random.default_rng(seed), []
    ordered = selected.sort_values("id").reset_index(drop=True)
    for label in LABELS:
        rows = np.flatnonzero(ordered["model"].to_numpy() == label)
        kept.append(rows if len(rows) <= cap else np.sort(rng.choice(rows, size=cap, replace=False)))
    return ordered.iloc[np.sort(np.concatenate(kept))].reset_index(drop=True)


def sample_weights(pool_targets: np.ndarray, official: int, held: np.ndarray | None = None) -> np.ndarray:
    """Weights for the pool passages followed by the official ones. Pool: every label the same
    total, mean `POOL_WEIGHT`. Official: 1, and 0 for the passages a fit holds out."""
    training = np.ones(official) if held is None else (~held).astype(float)
    return np.concatenate([POOL_WEIGHT * pool_pretrain.class_weights(pool_targets), training])


def fit(matrix: sp.csr_matrix, targets: np.ndarray, weights: np.ndarray, alpha: float, *, epochs: int = EPOCHS,
        jobs: int | None = None) -> SGDClassifier:
    """One-vs-rest logistic regression by stochastic gradient descent, for exactly `epochs`
    passes. Its decision values are in `LABELS` order: every label is among the targets.

    There is no stopping rule: scikit-learn's reads the loss of every passage, also of one
    with weight zero, so a held-out passage's label could decide when a fit stops. With a
    fixed number of passes a passage of weight zero has no part in the fit beyond the
    solver's shrinking step, which does not read its label."""
    if set(targets[weights > 0]) != set(range(len(LABELS))):
        raise ValueError("The training passages do not hold every class")
    model = SGDClassifier(loss="log_loss", penalty="l2", alpha=alpha, max_iter=epochs, tol=None, random_state=SEED,
                          n_jobs=jobs)
    return model.fit(matrix, targets, sample_weight=weights)


def pooled(system: np.ndarray, scores: np.ndarray, weight: float) -> np.ndarray:
    """The system's probabilities with `weight` times the member's scores added in log space."""
    return mate_head.with_head(system, scores, weight)


def cross_fitted(truth: np.ndarray, by_option: dict[tuple, np.ndarray], folds: np.ndarray) -> tuple[np.ndarray, list]:
    """Each fold's labels under the option that is best on the other folds' passages; ties
    keep the earlier option. Returns the labels and the option of each fold."""
    labels, chosen = np.empty_like(next(iter(by_option.values()))), []
    for fold in sorted(set(folds)):
        rest = folds != fold
        option = first_best(by_option, lambda one: float(balanced_accuracy_score(truth[rest], by_option[one][rest])))
        labels[~rest] = by_option[option][~rest]
        chosen.append(option)
    return labels, chosen


def name_of(option: tuple) -> str:
    return "reference" if option[1] is None else f"t={option[0]},alpha={option[1]}"


def chosen_system(system: np.ndarray, scores: dict[float, np.ndarray], folds: np.ndarray, chosen: list[tuple]) -> np.ndarray:
    """The system's mix with the member at each fold's own option."""
    mixed = system.copy()
    for fold, (weight, alpha) in zip(sorted(set(folds)), chosen, strict=True):
        if alpha is not None:
            rows = folds == fold
            mixed[rows] = pooled(system[rows], scores[alpha][rows], weight)
    return mixed


def compare(official: pd.DataFrame, folds: np.ndarray, system: np.ndarray, member_log: np.ndarray,
            scores: dict[float, np.ndarray], *, glm_weight: float, select: tuple[str, ...], cover: float,
            samples: int = 10000, seed: int = SEED) -> tuple[dict, np.ndarray]:
    """The submitted system without its head, and the candidate with the member, on every
    official row. Returns the report and the candidate's mix before the head and the stage."""
    truth, prompts = targets_of(official), official["prompt_id"].to_numpy()
    stage = {"glm_weight": glm_weight, "select": select, "cover": cover}
    by_option = {(weight, alpha): pm.staged_labels(system if alpha is None else pooled(system, scores[alpha], weight),
                                                   member_log, folds, **stage) for weight, alpha in OPTIONS}
    candidate, chosen = cross_fitted(truth, by_option, folds)
    reference, labels = by_option[OPTIONS[0]], np.arange(len(LABELS))

    def described(predicted: np.ndarray) -> dict:
        recall = recall_score(truth, predicted, labels=labels, average=None, zero_division=0)
        return {"balanced_accuracy": float(balanced_accuracy_score(truth, predicted)),
                "by_fold": [float(balanced_accuracy_score(truth[folds == fold], predicted[folds == fold]))
                            for fold in sorted(set(folds))], "recall": dict(zip(LABELS, map(float, recall)))}

    top = system.argmax(axis=1)
    report = {"rows": len(truth), "options": [name_of(option) for option in OPTIONS],
              "option_by_fold": [name_of(option) for option in chosen], "glm_weight": glm_weight, "cover": cover,
              "select": list(select),
              "systems": {"reference": described(reference), "candidate": described(candidate)},
              "candidate_by_option_all_rows": {name_of(option): float(balanced_accuracy_score(truth, predicted))
                                               for option, predicted in by_option.items()},
              "member_alone": {str(alpha): {
                  "balanced_accuracy": float(balanced_accuracy_score(truth, values.argmax(axis=1))),
                  "same_top_label_as_the_mix": float((values.argmax(axis=1) == top).mean()),
                  "only_member_right": float(((values.argmax(axis=1) == truth) & (top != truth)).mean()),
                  "only_mix_right": float(((values.argmax(axis=1) != truth) & (top == truth)).mean())}
                  for alpha, values in scores.items()},
              "comparisons": {"candidate_minus_reference": ensemble.prompt_bootstrap(
                  truth, reference, candidate, prompts, samples, seed)}}
    return report, chosen_system(system, scores, folds, chosen)


def with_the_head(official: pd.DataFrame, folds: np.ndarray, system: np.ndarray, candidate: np.ndarray,
                  member_log: np.ndarray, heads: list, kept: np.ndarray, *, glm_weight: float, select: tuple[str, ...],
                  cover: float, samples: int = 10000, seed: int = SEED) -> dict:
    """The reference and the candidate with the head on pairs of test passages, on the
    simulated sets of one scenario. `kept` holds every round's mates (rounds x rows)."""
    truth, prompts = targets_of(official), official["prompt_id"].to_numpy()
    stage = {"glm_weight": glm_weight, "select": select, "cover": cover}
    labels = {name: np.stack([pm.staged_labels(mate_head.with_head(mix, pm.weighted_head(heads, mates), 1.0),
                                               member_log, folds, **stage) for mates in kept])
              for name, mix in (("reference", system), ("candidate", candidate))}
    tiled_truth, tiled_prompts = np.tile(truth, len(kept)), np.tile(prompts, len(kept))
    return {"rounds": len(kept), "with_a_mate": float((kept != mate_head.NO_MATE).mean()),
            "systems": {name: {"balanced_accuracy": pm.mean_accuracy(truth, predicted)} for name, predicted in labels.items()},
            "comparisons": {"candidate_minus_reference": ensemble.prompt_bootstrap(
                tiled_truth, labels["reference"].ravel(), labels["candidate"].ravel(), tiled_prompts, samples, seed)}}


def decide(reports: list[dict]) -> dict:
    """The rule over the splits' reports. Without the head: above the reference on every
    split, and on one by `MIN_GAIN` or more with the interval above zero. With the head, in
    scenario A: above the reference with the head on every split."""
    splits = [report["split"] for report in reports]
    if len(set(splits)) != len(splits) or len(splits) < 2:
        raise ValueError("The rule needs one report for each of two or more splits")
    for key in ("matrix_sha256", "pair_recipe_sha256", "head_recipe_sha256", "options"):
        if any(report[key] != reports[0][key] for report in reports):
            raise ValueError(f"The reports differ in {key}: they are not of one candidate")
    by_split = {}
    for report in reports:
        change, headed = report["comparisons"]["candidate_minus_reference"], report["with_the_head"]["A"]
        delta, low = change["balanced_accuracy_delta"], change["delta_95_interval"][0]
        with_head = headed["comparisons"]["candidate_minus_reference"]["balanced_accuracy_delta"]
        by_split[report["split"]] = {
            "reference": report["systems"]["reference"]["balanced_accuracy"],
            "candidate": report["systems"]["candidate"]["balanced_accuracy"], "delta": delta,
            "delta_95_interval": change["delta_95_interval"], "option_by_fold": report["option_by_fold"],
            "above": delta > 0, "clear": delta >= MIN_GAIN and low > 0, "delta_with_the_head": with_head,
            "above_with_the_head": with_head > 0}
    above = all(entry["above"] for entry in by_split.values())
    clear = any(entry["clear"] for entry in by_split.values())
    headed = all(entry["above_with_the_head"] for entry in by_split.values())
    return {"kind": "ngram-member", "min_gain": MIN_GAIN, "by_split": by_split, "above_on_every_split": above,
            "clear_on_one_split": clear, "above_with_the_head_on_every_split": headed,
            "met": above and clear and headed}


def read_prepared(directory: Path, official: pd.DataFrame) -> tuple[sp.csr_matrix, np.ndarray, dict]:
    """The matrix of `prepare` (pool passages, then the official ones), the pool passages'
    targets, and the manifest. It must be for these official passages."""
    manifest = json.loads((directory / "prepared.json").read_text())
    if (manifest["train_fingerprint"] != fingerprint_frame(official) or manifest["official_rows"] != len(official)
            or manifest["matrix_sha256"] != sha256_file(directory / "views.npz")):
        raise ValueError("The prepared views are for other official passages, or are not the recorded file")
    return sp.load_npz(directory / "views.npz"), np.load(directory / "pool-targets.npy"), manifest


def read_scores(directory: Path, split: str, official: pd.DataFrame, manifest: dict) -> dict[float, np.ndarray]:
    """Every alpha's out-of-fold scores of the official passages on one split."""
    scores, ids = {}, official["id"].to_numpy().astype(str)
    for alpha in ALPHAS:
        archive = np.load(directory / f"scores-{split}-alpha{alpha}.npz", allow_pickle=False)
        if not np.array_equal(archive["ids"], ids) or str(archive["matrix_sha256"]) != manifest["matrix_sha256"]:
            raise ValueError("The scores are of other passages or another matrix")
        if not np.isfinite(archive["scores"]).all():
            raise ValueError("A fold of this split was not fit")
        scores[alpha] = archive["scores"]
    return scores


def _prepare(args: argparse.Namespace) -> int:
    official = read_train(args.train)
    pool = pool_pretrain.load_pool(args.pool)
    manifest = json.loads(args.selection.read_text())
    selected = pool_pretrain.apply_selection(pool, json.loads(args.excluded_ids.read_text()), manifest)
    kept = capped(selected)
    started = time.perf_counter()
    fitted, pool_matrix = fit_views(kept["text"].tolist())
    matrix = sp.vstack([pool_matrix, in_views(fitted, official["text"].tolist())], format="csr")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sp.save_npz(args.output_dir / "views.npz", matrix, compressed=False)
    np.save(args.output_dir / "pool-targets.npy", targets_of(kept))
    prepared = {"kind": "ngram-member-views", "pool_sha256": manifest["pool_sha256"],
                "selected_ids_sha256": manifest["selected_ids_sha256"], "cap": CAP, "seed": SEED,
                "pool_rows": len(kept), "pool_ids_sha256": ids_sha256(kept["id"]),
                "rows_by_label": {label: int((kept["model"] == label).sum()) for label in LABELS},
                "official_rows": len(official), "train_fingerprint": fingerprint_frame(official),
                "features": {name: len(view.vocabulary_) for name, view in fitted.items()},
                "stored_values": int(matrix.nnz), "values_per_passage": matrix.nnz / matrix.shape[0],
                "seconds": time.perf_counter() - started, "matrix_sha256": sha256_file(args.output_dir / "views.npz")}
    _json(args.output_dir / "prepared.json", prepared)
    print(json.dumps(prepared, indent=2))
    return 0


def _fit(args: argparse.Namespace) -> int:
    official = read_train(args.train)
    matrix, pool_targets, manifest = read_prepared(args.dir, official)
    folds = pool_adapt.read_folds(args.folds, official)
    targets = np.concatenate([pool_targets, targets_of(official)])
    ids, first = official["id"].to_numpy().astype(str), len(pool_targets)
    for split in args.splits:
        for alpha in ALPHAS:
            output = args.dir / f"scores-{split}-alpha{alpha}.npz"
            if output.exists():
                continue
            scores, fits = np.full((len(official), len(LABELS)), np.nan), []
            for fold in sorted(set(folds[split])):
                _, held = pool_adapt.partition(folds, f"{split}-fold{fold}")
                started = time.perf_counter()
                model = fit(matrix, targets, sample_weights(pool_targets, len(official), held), alpha, jobs=args.jobs)
                scores[held] = model.decision_function(matrix[first:][held])
                fits.append({"fold": int(fold), "seconds": time.perf_counter() - started, "epochs": int(model.n_iter_),
                             "heldout_rows": int(held.sum()),
                             "heldout_accuracy": float((scores[held].argmax(axis=1) == targets[first:][held]).mean())})
                print(json.dumps({"split": split, "alpha": alpha, **fits[-1]}), flush=True)
            np.savez(output, ids=ids, scores=scores, matrix_sha256=np.array(manifest["matrix_sha256"]),
                     fits=np.array(json.dumps(fits)))
    return 0


def _compare(args: argparse.Namespace) -> int:
    official = read_train(args.train)
    folds, system, member_log, stage = pm.read_submitted(args, official)
    manifest = json.loads((args.dir / "prepared.json").read_text())
    if manifest["train_fingerprint"] != fingerprint_frame(official):
        raise ValueError("The member was prepared for other official passages")
    scores = read_scores(args.dir, args.split, official, manifest)
    report, candidate = compare(official, folds, system, member_log, scores, seed=args.seed, **stage)
    recipe = mate_head.checked(json.loads(args.head_recipe.read_text()))
    if recipe["source"] != "members" or recipe["pair_recipe_sha256"] != sha256_file(args.pair_recipe):
        raise ValueError("The head recipe is not the submitted one of this system")
    truth, prompts = targets_of(official), official["prompt_id"].to_numpy()
    distractors, _ = pm.read_distractors(args.distractors, official)
    pm.members_reproduce(args.member_features, args.member_recorded, official)
    features, extra = mate_head.read_member_features(args.member_features, official, distractors["id"].tolist())
    heads = pm.fold_heads(features, extra, truth, prompts, folds, [(recipe["weight"], recipe["c"])] * len(set(folds)),
                          recipe["components"])
    report["with_the_head"] = {}
    for path in args.mates:
        archive = np.load(path, allow_pickle=False)
        recorded = json.loads(str(archive["metadata"]))
        if recorded["train_fingerprint"] != fingerprint_frame(official):
            raise ValueError("The simulated sets are of other official passages")
        kept = np.where(archive["margin"], archive["found"], mate_head.NO_MATE)
        report["with_the_head"][recorded["scenario"]] = {
            **with_the_head(official, folds, system, candidate, member_log, heads, kept, seed=args.seed, **stage),
            "sets_seed": recorded["seed"], "mates_sha256": sha256_file(path)}
    report.update(kind="ngram-member", split=args.split, seed=args.seed, matrix_sha256=manifest["matrix_sha256"],
                  pair_recipe_sha256=sha256_file(args.pair_recipe), head_recipe_sha256=sha256_file(args.head_recipe),
                  folds_sha256=sha256_file(args.folds))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _json(args.output_dir / f"comparison-{args.split}.json", report)
    print(json.dumps({key: report[key] for key in ("option_by_fold", "candidate_by_option_all_rows", "member_alone",
                                                   "comparisons")}, indent=2))
    print(json.dumps({name: entry["balanced_accuracy"] for name, entry in report["systems"].items()}))
    print(json.dumps({scenario: {"reference": entry["systems"]["reference"]["balanced_accuracy"],
                                 "candidate": entry["systems"]["candidate"]["balanced_accuracy"],
                                 "change": entry["comparisons"]["candidate_minus_reference"]["balanced_accuracy_delta"],
                                 "interval": entry["comparisons"]["candidate_minus_reference"]["delta_95_interval"]}
                      for scenario, entry in report["with_the_head"].items()}))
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
    views = commands.add_parser("prepare", help="the four views of the pool and the official passages")
    views.add_argument("--train", type=Path, required=True)
    views.add_argument("--pool", type=Path, required=True, help="the audited Open Pool release (.parquet)")
    views.add_argument("--selection", type=Path, required=True, help="selection.json of ntl.pool_pretrain")
    views.add_argument("--excluded-ids", type=Path, required=True)
    views.add_argument("--output-dir", type=Path, required=True)
    views.set_defaults(run=_prepare)
    fits = commands.add_parser("fit", help="every fold of the splits at every alpha: out-of-fold scores")
    fits.add_argument("--train", type=Path, required=True)
    fits.add_argument("--dir", type=Path, required=True, help="the output directory of `prepare`")
    fits.add_argument("--folds", type=Path, required=True, help="the folds file of ntl.pool_adapt")
    fits.add_argument("--splits", nargs="+", default=["prompts", "topics8"])
    fits.add_argument("--jobs", type=int, default=6)
    fits.set_defaults(run=_fit)
    one = commands.add_parser("compare", help="the reference and the candidate on one split")
    pm._submitted_arguments(one)
    one.add_argument("--dir", type=Path, required=True, help="the output directory of `prepare` and `fit`")
    one.add_argument("--head-recipe", type=Path, required=True, help="the submitted head's recipe")
    one.add_argument("--distractors", type=Path, required=True, help="the distractors of ntl.prompt_mates")
    one.add_argument("--mates", type=Path, nargs="+", required=True,
                     help="simulated sets of ntl.prompt_mates for the comparison with the head (scenario A, and others)")
    one.set_defaults(run=_compare)
    rule = commands.add_parser("decide", help="the rule over the splits' comparisons")
    rule.add_argument("--comparisons", type=Path, nargs="+", required=True)
    rule.add_argument("--output", type=Path, required=True)
    rule.set_defaults(run=_decide)
    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    raise SystemExit(main())
