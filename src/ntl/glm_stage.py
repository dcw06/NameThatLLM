"""The GLM likelihood stage of a submission (docs/glm-likelihood.md).

After the system has scored the test, the passages to which it gives the most GLM probability
are scored under GLM 5.3 Flash and GLM 5.3 by the public pipeline. The frozen member reads the
two feature tables, and its log-probabilities are added to the system's on those passages.
Passages the two models did not score keep the system's label.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import subprocess
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from . import glm_likelihood as gl
from . import glm_likelihood_check
from .constants import LABELS
from .data import fingerprint_frame, read_probabilities, read_test, read_train, write_submission
from .pool_pretrain import _json, sha256_file, targets_of
from .pool_submit import recipe_sha256
from .selection import first_best

RECIPE_KIND = "glm-likelihood-recipe"
# The settings the public feature tables were computed with.
PREFIX = "[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>{user}<|assistant|><think></think>"
USER_TEMPLATE = "Write a single paragraph of about {n_words} words, with no title or headings."
MAX_TEXT_TOKENS = 160
SEQ_BATCH = 8
# A guard against a pipeline that is set up wrongly, not a test of equality: the same passage
# scored in another run does not get the same features. In the check run the member's top
# label agreed on 85% of the passages (mean probability difference 0.007) for features
# computed with these settings, and on 22% (0.043) for features made with another prefix
# (docs/glm-likelihood.md). The limits sit between the two.
MIN_AGREEMENT = 0.70
MAX_MEAN_DIFFERENCE = 0.02
# The blend changed about one label in eight out of fold. Far more means the features are not
# the ones the member was fit on, and nothing is written. A test of a few passages can change
# that share by chance, so the guard needs this many.
MAX_CHANGED = 0.25
GUARD_ROWS = 200
# Fewer scored passages than this: the system's labels are kept as they are.
MIN_PASSAGES = 50
# The pipeline's exit code when its time budget is not enough.
BUDGET_EXCEEDED = 3


def ordered_ids_sha256(ids) -> str:
    """Identity of a list of ids in its order."""
    return hashlib.sha256("\n".join(map(str, ids)).encode()).hexdigest()


def freeze_recipe(official: pd.DataFrame, public: dict[str, np.ndarray], comparison: dict, mix_recipe: dict,
                  tables: dict, validation: dict) -> dict:
    """The stage as it will run: the member fit on every official passage, the weight that is
    best on all rows of the comparison, and the selection of the comparison.

    `comparison` is the report of ntl.glm_likelihood on the split that chooses the weight. It
    must be for these feature tables and this system. The member's probabilities for the
    official passages are kept in the order of `official`, rounded to float16, so a notebook
    can check its own features.
    """
    if (comparison["feature_tables"] != tables or comparison["mix_recipe_sha256"] != validation["mix_recipe_sha256"]
            or comparison["system_weight"] != mix_recipe["weight"] or comparison["features"] != gl.feature_names()
            or comparison["rows"] != len(official)):
        raise ValueError("The comparison is for other feature tables or another system")
    by_weight = comparison["candidate_by_weight_all_rows"]
    weight = first_best(gl.WEIGHTS, lambda w: by_weight[str(w)])
    if weight <= 0:
        raise ValueError("The comparison gives the member no weight; there is no stage to freeze")
    features = gl.feature_matrix(*(public[model] for model in gl.MODELS))
    model = glm_likelihood_check.fit_member(features, targets_of(official), c=comparison["member_c"])
    scaler, regression = model.steps[0][1], model.steps[1][1]
    recorded = model.predict_proba(features).astype(np.float16)
    return {"schema_version": 1, "kind": RECIPE_KIND, "labels": list(LABELS), "weight": weight,
            "balanced_accuracy_by_weight": by_weight, "select": comparison["select"], "cover": comparison["cover"],
            "features": gl.feature_names(),
            "member": {"c": comparison["member_c"], "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
                       "coefficients": regression.coef_.tolist(), "intercept": regression.intercept_.tolist()},
            "settings": {"prefix": PREFIX, "user_template": USER_TEMPLATE, "max_text_tokens": MAX_TEXT_TOKENS,
                         "seq_batch": SEQ_BATCH},
            "recorded": {"ids_sha256": ordered_ids_sha256(official["id"]), "rows": len(official),
                         "dtype": "float16", "encoding": "zlib+base64",
                         "probabilities": base64.b64encode(zlib.compress(recorded.tobytes(), 9)).decode()},
            "feature_tables": tables, "train_fingerprint": fingerprint_frame(official), "validation": validation}


def _checked(recipe: dict) -> dict:
    if (recipe.get("kind") != RECIPE_KIND or recipe.get("labels") != list(LABELS)
            or recipe.get("features") != gl.feature_names() or not recipe.get("weight", 0) > 0
            or not 0 < recipe.get("cover", 0) <= 1):
        raise ValueError("Not a frozen GLM likelihood recipe for these labels and features")
    return recipe


def member_log_probabilities(recipe: dict, flash: np.ndarray, glm53: np.ndarray) -> np.ndarray:
    """The frozen member's log-probabilities, in `LABELS` order, from both models' features."""
    member = _checked(recipe)["member"]
    features = gl.feature_matrix(flash, glm53)
    if not np.isfinite(features).all():
        raise ValueError("The likelihood features are not finite")
    scores = ((features - np.asarray(member["mean"])) / np.asarray(member["scale"])) @ np.asarray(
        member["coefficients"]).T + np.asarray(member["intercept"])
    scores -= scores.max(axis=1, keepdims=True)
    return scores - np.log(np.exp(scores).sum(axis=1, keepdims=True))


def recorded_probabilities(recipe: dict, official_ids: np.ndarray) -> pd.DataFrame:
    """The member's probabilities for the official passages, as frozen: one row per id. The
    recipe holds them in the order of the official ids, which it pins by hash."""
    recorded = _checked(recipe)["recorded"]
    if len(official_ids) != recorded["rows"] or ordered_ids_sha256(official_ids) != recorded["ids_sha256"]:
        raise ValueError("The recorded probabilities are for other official passages")
    values = np.frombuffer(zlib.decompress(base64.b64decode(recorded["probabilities"])), dtype=recorded["dtype"])
    return pd.DataFrame(values.reshape(recorded["rows"], len(LABELS)).astype(np.float64),
                        index=pd.Index(official_ids, name="id"), columns=list(LABELS))


def priority(system: np.ndarray, recipe: dict) -> np.ndarray:
    """Row numbers by decreasing system probability of the selecting classes; ties keep the
    earlier row. The stage scores a prefix of this order."""
    mass = system[:, [LABELS.index(name) for name in _checked(recipe)["select"]]].sum(axis=1)
    return np.argsort(-mass, kind="stable")


def query_id(row: int) -> str:
    """The id a row has in the pipeline's files. The public pipeline reads ids without a
    declared type, so a test id is never passed to it."""
    return f"r{row:07d}"


def write_query(texts: list[str], rows: np.ndarray, path: str | Path) -> None:
    pd.DataFrame({"id": [query_id(row) for row in rows], "text": [texts[row] for row in rows]}).to_csv(path, index=False)


def read_scored(path: str | Path, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A feature table the pipeline wrote for a query of `rows`: the rows it scored, which must
    be the first ones of the query, and their features."""
    table = pd.read_csv(path, dtype={"id": str}, keep_default_na=False)
    if list(table.columns) != ["id", *gl.FEATURES]:
        raise ValueError(f"{path} does not have the feature columns")
    expected = [query_id(row) for row in rows[:len(table)]]
    if len(table) > len(rows) or table["id"].tolist() != expected:
        raise ValueError(f"{path} does not hold the first passages of the query in order")
    return rows[:len(table)], table[list(gl.FEATURES)].to_numpy(dtype=np.float64)


def blend(test: pd.DataFrame, system: np.ndarray, recipe: dict, rows: np.ndarray, flash: np.ndarray,
          glm53: np.ndarray, output: str | Path) -> tuple[pd.DataFrame, dict]:
    """Write the submission: on the scored `rows` the label is the largest entry of
    `log p(system) + W * log p(member)`; every other passage keeps the system's label."""
    weight = _checked(recipe)["weight"]
    if system.shape != (len(test), len(LABELS)) or len(set(rows.tolist())) != len(rows):
        raise ValueError("Expected one row of class probabilities per test passage and distinct scored rows")
    before = system.argmax(axis=1)
    after = before.copy()
    if len(rows):
        member = member_log_probabilities(recipe, flash, glm53)
        after[rows] = (np.log(np.maximum(system[rows], gl.FLOOR)) + weight * member).argmax(axis=1)
    changed = float((before != after).mean())
    if changed > MAX_CHANGED and len(test) >= GUARD_ROWS:
        raise ValueError(f"The stage changes {changed:.1%} of the labels: these are not the features the member knows")
    submission = write_submission(test["id"], np.asarray(LABELS)[after].tolist(), output)
    profile = {"rows": len(test), "weight": weight, "scored": len(rows), "changed": int((before != after).sum()),
               "changed_share": changed,
               "changed_share_of_scored": float((before[rows] != after[rows]).mean()) if len(rows) else 0.0,
               "predicted_by_system": {label: int((before == index).sum()) for index, label in enumerate(LABELS)},
               "predicted": {label: int((after == index).sum()) for index, label in enumerate(LABELS)}}
    return submission, profile


def reproduce(recipe: dict, rows: np.ndarray, flash: np.ndarray, glm53: np.ndarray, source_ids: list[str],
              official_ids: np.ndarray) -> dict:
    """Compare what the member says from features computed here with what it said from the
    public tables. `source_ids` names, for every test row, the official passage it copies."""
    fresh = np.exp(member_log_probabilities(recipe, flash, glm53))
    expected = recorded_probabilities(recipe, official_ids).loc[[source_ids[row] for row in rows]].to_numpy()
    difference = np.abs(fresh - expected)
    report = {"rows": len(rows), "distinct_passages": len({source_ids[row] for row in rows}),
              "argmax_agreement": float((fresh.argmax(axis=1) == expected.argmax(axis=1)).mean()),
              "mean_abs_difference": float(difference.mean()), "max_abs_difference": float(difference.max()),
              "min_agreement": MIN_AGREEMENT, "max_mean_difference": MAX_MEAN_DIFFERENCE}
    report["reproduced"] = bool(report["argmax_agreement"] >= MIN_AGREEMENT
                                and report["mean_abs_difference"] <= MAX_MEAN_DIFFERENCE)
    return report


def planned(count: int, costs: dict, seconds: float, margin: float = 1.1) -> int:
    """The largest number of passages, at most `count`, whose scoring under both models fits
    in `seconds` with a margin. `costs` holds each model's fixed seconds and seconds per passage."""
    fixed = sum(costs[model]["fixed"] for model in gl.MODELS)
    each = sum(costs[model]["per_passage"] for model in gl.MODELS)
    return int(max(0, min(count, math.floor((seconds / margin - fixed) / each))))


def run_models(texts: list[str], order: np.ndarray, recipe: dict, *, pipeline: Path, binary: Path,
               segments: dict[str, str], work: Path, output: Path, deadline: float, costs: dict,
               environment: dict | None = None, limit: int | None = None) -> dict:
    """Score a prefix of `order` under both models with the public pipeline.

    The prefix is as long as the recipe's cover (or `limit`) allows and the time to `deadline`
    (a `time.time()` value) is planned to hold. Each call gets the remaining time as its
    budget and may keep fewer passages than asked; GLM 5.3 scores what Flash finished. Returns
    the scored rows and both feature arrays, or no rows when too few passages fit.
    """
    settings, report = _checked(recipe)["settings"], {"status": "started", "seconds": {}}
    wanted = math.ceil(recipe["cover"] * len(order)) if limit is None else min(limit, len(order))
    rows = order[:planned(wanted, costs, deadline - time.time())]
    report.update(passages=len(order), wanted=wanted, planned=len(rows))
    work.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    features = {}
    for model in gl.MODELS:
        if len(rows) < min(MIN_PASSAGES, wanted):
            return {**report, "status": "kept-system", "reason": f"only {len(rows)} passages fit before {model}",
                    "rows": order[:0], "features": None}
        query = work / f"query-{model}.csv"
        write_query(texts, rows, query)
        command = [sys.executable, str(pipeline), "--bin", str(binary), "--segs", segments[model], "--csv", str(query),
                   "--out", str(output), "--tag", model, "--work", str(work / "state"),
                   "--seq-batch", str(settings["seq_batch"]), "--state-dtype", "auto",
                   "--max-text-tokens", str(settings["max_text_tokens"]), "--prefix", settings["prefix"],
                   "--user-template", settings["user_template"],
                   "--budget-s", f"{max(1.0, deadline - time.time()):.0f}",
                   "--shrink-min", str(min(MIN_PASSAGES, wanted))]
        started = time.time()
        with open(output / f"{model}_pipeline.txt", "w") as log:
            code = subprocess.call(command, stdout=log, stderr=subprocess.STDOUT, env=environment)
        report["seconds"][model] = time.time() - started
        if code == BUDGET_EXCEEDED:
            return {**report, "status": "kept-system", "reason": f"the time was not enough for {model}",
                    "rows": order[:0], "features": None}
        if code != 0:
            raise RuntimeError(f"The {model} pipeline failed with exit code {code}; see {model}_pipeline.txt")
        # The pipeline may have kept only the first passages of the query.
        rows, features[model] = read_scored(output / f"{model}_features.csv", rows)
        (output / f"{model}_scores.npz").unlink(missing_ok=True)
        report[f"scored_{model}"] = len(rows)
    features["flash"] = features["flash"][:len(rows)]
    return {**report, "status": "scored", "rows": rows, "features": features}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("freeze", help="fit the member on every official passage and fix the stage")
    freeze.add_argument("--train", type=Path, required=True)
    for model in gl.MODELS:
        freeze.add_argument(f"--{model}", type=Path, nargs="+", required=True, help=f"public {model} feature tables")
    freeze.add_argument("--comparison", type=Path, required=True, help="ntl.glm_likelihood report that chooses the weight")
    freeze.add_argument("--validation", type=Path, nargs="+", required=True, help="every ntl.glm_likelihood report")
    freeze.add_argument("--mix-recipe", type=Path, required=True, help="the system the stage is added to")
    freeze.add_argument("--output", type=Path, required=True)
    stage = commands.add_parser("stage", help="score the selected test passages and write the submission")
    stage.add_argument("--test", type=Path, required=True)
    stage.add_argument("--incumbent", type=Path, required=True, help="the incumbent's class probabilities")
    stage.add_argument("--adapters", type=Path, required=True, help="the adapters' class probabilities")
    stage.add_argument("--mix-recipe", type=Path, required=True)
    stage.add_argument("--head", type=Path,
                       help="scores of ntl.mate_head for this test file: added to the mix before the stage")
    stage.add_argument("--recipe", type=Path, required=True)
    stage.add_argument("--pipeline", type=Path, required=True, help="run_pipeline.py of the public payload")
    stage.add_argument("--bin", type=Path, required=True, help="directory of the ntl-segrun binary")
    for model in gl.MODELS:
        stage.add_argument(f"--{model}-segments", required=True, help=f"glob of the {model} segments")
    stage.add_argument("--costs", type=Path, required=True, help="JSON: fixed and per-passage seconds of each model")
    stage.add_argument("--deadline", type=float, required=True, help="time.time() by which the models must be done")
    stage.add_argument("--limit", type=int, help="score at most this many passages (a rehearsal)")
    stage.add_argument("--sources", type=Path, help="CSV of id, source_id: check the features against the recipe's")
    stage.add_argument("--train", type=Path, help="with --sources: the official passages the sources name")
    stage.add_argument("--work", type=Path, required=True)
    stage.add_argument("--output-dir", type=Path, required=True)
    stage.add_argument("--submission", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "freeze":
        official = read_train(args.train)
        ids = official["id"].to_numpy().astype(str)
        public = {model: gl.read_features(getattr(args, model), ids) for model in gl.MODELS}
        tables = {model: {str(path): sha256_file(path) for path in getattr(args, model)} for model in gl.MODELS}
        mix_recipe = json.loads(args.mix_recipe.read_text())
        reports = {str(path): json.loads(path.read_text()) for path in args.validation}
        validation = {"mix_recipe_sha256": sha256_file(args.mix_recipe), "comparison_sha256": sha256_file(args.comparison),
                      "reports": {name: {"sha256": sha256_file(name), "split": report["split"],
                                         "system": report["systems"]["system"]["balanced_accuracy"],
                                         "candidate": report["systems"]["candidate"]["balanced_accuracy"],
                                         "change": report["comparisons"]["candidate_minus_system"]}
                                  for name, report in reports.items()}}
        recipe = freeze_recipe(official, public, json.loads(args.comparison.read_text()), mix_recipe, tables, validation)
        _json(args.output, recipe)
        print(json.dumps({"weight": recipe["weight"], "cover": recipe["cover"], "select": recipe["select"],
                          "recipe_sha256": recipe_sha256(recipe)}, indent=2))
        return 0
    test, recipe = read_test(args.test), _checked(json.loads(args.recipe.read_text()))
    mix_recipe = json.loads(args.mix_recipe.read_text())
    if recipe["validation"]["mix_recipe_sha256"] != sha256_file(args.mix_recipe):
        raise ValueError("The stage was frozen for another system")
    ids = test["id"].tolist()
    weight = mix_recipe["weight"]
    system = (1 - weight) * read_probabilities(args.incumbent, ids) + weight * read_probabilities(args.adapters, ids)
    head = None
    if args.head is not None:
        from . import mate_head

        mixed = system
        system = mate_head.with_head(mixed, mate_head.read_scores(args.head, ids), 1.0)
        head = {"with_a_mate": int((system != mixed).any(axis=1).sum()),
                "labels_changed": int((system.argmax(axis=1) != mixed.argmax(axis=1)).sum())}
    order = priority(system, recipe)
    result = run_models(test["text"].tolist(), order, recipe, pipeline=args.pipeline, binary=args.bin,
                        segments={model: getattr(args, f"{model}_segments") for model in gl.MODELS},
                        work=args.work, output=args.output_dir, deadline=args.deadline,
                        costs=json.loads(args.costs.read_text()), limit=args.limit)
    rows, features = result.pop("rows"), result.pop("features")
    flash, glm53 = (features[model] for model in gl.MODELS) if features else (np.empty((0, len(gl.FEATURES))),) * 2
    if args.sources is not None and len(rows):
        sources = pd.read_csv(args.sources, dtype=str, keep_default_na=False)
        if args.train is None or sources["id"].tolist() != ids:
            raise ValueError("Checking the features needs the official passages and the sources of this test file")
        result["reproduction"] = reproduce(recipe, rows, flash, glm53, sources["source_id"].tolist(),
                                           read_train(args.train)["id"].to_numpy())
    _, profile = blend(test, system, recipe, rows, flash, glm53, args.submission)
    if head is not None:
        result["head"] = head
    result.update(profile=profile, mass_of_last_scored=float(system[rows[-1]][[LABELS.index(name) for name in
                                                                              recipe["select"]]].sum()) if len(rows) else None)
    _json(args.output_dir / "stage.json", result)
    print(json.dumps({key: value for key, value in result.items() if key != "profile"}, indent=2))
    print(json.dumps({key: profile[key] for key in ("rows", "scored", "changed", "changed_share")}))
    if "reproduction" in result and not result["reproduction"]["reproduced"]:
        raise SystemExit("The features computed here do not reproduce what the member says from the public ones")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
