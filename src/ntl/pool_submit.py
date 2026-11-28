"""Submission path for the pool-pretrained adapters (ntl.pool_pretrain): score the current
test with one pinned checkpoint and mix the scores with the incumbent's.

The adapters are fixed. A frozen recipe names the checkpoint by the SHA-256 of its weights,
and no other file is scored. The submission is `(1 - v) * incumbent + v * pool-only` on class
probabilities. v is chosen once, on every official passage, from the pool-only scores (held
out by construction) and the incumbent's out-of-fold scores.

Scoring goes through `pool_pretrain.Trainer.predict`, the path that produced the validated
scores, so the hidden-state guards act here as they did there. `reproduce` checks that on
official passages against the scores the pretraining run recorded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from . import neural
from .constants import LABELS
from .data import (
    fingerprint_frame,
    read_probabilities,
    read_test,
    read_train,
    write_probabilities,
    write_submission,
)
from .pool_compare import MIX_WEIGHTS
from .pool_pretrain import PretrainConfig, Trainer, _json, sha256_file, targets_of
from .selection import first_best

RECIPE_KIND = "pool-mix-recipe"
# Rescoring an official passage in another batch changes float16 rounding, nothing else.
MIN_AGREEMENT = 0.97
MAX_MEAN_DIFFERENCE = 0.02


def recipe_sha256(recipe: dict) -> str:
    """Identity of a frozen recipe, as parsed JSON (the convention of ntl.claude_glm)."""
    return hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()


def checkpoint_record(directory: str | Path, kernel: str) -> dict:
    """What pins one pretraining checkpoint: its weights, configuration and training inputs."""
    directory = Path(directory)
    progress = json.loads((directory / "progress.json").read_text())
    digest = sha256_file(directory / "model.pt")
    if progress["files"]["model.pt"] != digest:
        raise ValueError("The checkpoint's weights differ from the ones its progress record pins")
    identity = progress["identity"]
    return {"kernel": kernel, "name": directory.name, "step": progress["step"],
            "total_steps": progress["total_steps"], "rows_seen": progress["rows_seen"],
            "model_sha256": digest, "config": identity["config"],
            "config_changes": progress.get("config_changes", []), "model_revision": identity["model_revision"],
            "pool_sha256": identity["pool_sha256"], "selected_ids_sha256": identity["selected_ids_sha256"]}


def freeze_recipe(official: pd.DataFrame, pool_only: np.ndarray, incumbent: np.ndarray, checkpoint: dict,
                  incumbent_recipes: dict, *, official_scores_sha256: str, validation: dict | None = None) -> dict:
    """Choose the mix weight once, on every official passage; ties keep the smaller weight."""
    truth = targets_of(official)
    if pool_only.shape != incumbent.shape or pool_only.shape != (len(truth), len(LABELS)):
        raise ValueError("Expected one row of class probabilities per official passage from both systems")
    scores = {weight: float(balanced_accuracy_score(
        truth, ((1 - weight) * incumbent + weight * pool_only).argmax(axis=1))) for weight in MIX_WEIGHTS}
    weight = first_best(MIX_WEIGHTS, scores.__getitem__)
    return {"schema_version": 1, "kind": RECIPE_KIND, "labels": list(LABELS), "weight": weight,
            "balanced_accuracy_by_weight": {str(key): value for key, value in scores.items()},
            "checkpoint": checkpoint, "official_scores_sha256": official_scores_sha256,
            "incumbent": incumbent_recipes, "train_fingerprint": fingerprint_frame(official),
            "validation": validation or {}}


def _checked_recipe(recipe: dict) -> dict:
    checkpoint = recipe.get("checkpoint") or {}
    if (recipe.get("schema_version") != 1 or recipe.get("kind") != RECIPE_KIND
            or recipe.get("labels") != list(LABELS) or recipe.get("weight") not in MIX_WEIGHTS
            or checkpoint.get("model_revision") != neural.MODEL_REVISION
            or not {"model_sha256", "config", "kernel", "name"} <= set(checkpoint)):
        raise ValueError("Unsupported pool mix recipe")
    return recipe


def _config(saved: dict) -> PretrainConfig:
    return PretrainConfig(**{key: tuple(value) if isinstance(value, list) else value for key, value in saved.items()})


def score(texts: list[str], model_path: str | Path, checkpoint_dir: str | Path, recipe: dict,
          scratch: str | Path, device: str = "cuda:0") -> tuple[np.ndarray, dict]:
    """Pool-only class probabilities for every text, from the checkpoint the recipe pins."""
    saved = _checked_recipe(recipe)["checkpoint"]
    weights = Path(checkpoint_dir) / "model.pt"
    if sha256_file(weights) != saved["model_sha256"]:
        raise ValueError("The checkpoint is not the one the recipe was frozen for")
    started = time.perf_counter()
    trainer = Trainer(model_path, _config(saved["config"]), device)
    if trainer.manifest.get("revision") != saved["model_revision"]:
        raise ValueError("The checkpoint was trained on another backbone snapshot")
    payload = trainer.torch.load(weights, map_location="cpu", weights_only=True)
    if payload["labels"] != list(LABELS):
        raise ValueError("The checkpoint's head was trained for other labels")
    trainer.load_state(payload["state"])
    loaded = time.perf_counter()
    scratch = Path(scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    probabilities = trainer.predict(texts, scratch, "pool-score")
    profile = {"rows": len(texts), "checkpoint": saved["name"], "model_sha256": saved["model_sha256"],
               "load_seconds": loaded - started, "score_seconds": time.perf_counter() - loaded,
               "guards": trainer.guard_report(), "device": str(trainer.device), "versions": neural._versions()}
    trainer.close()
    return probabilities, profile


def mix(test: pd.DataFrame, incumbent: np.ndarray, pool_only: np.ndarray, recipe: dict,
        output: str | Path) -> tuple[pd.DataFrame, dict]:
    """Write the submission: the frozen mix of the two systems' class probabilities."""
    weight = _checked_recipe(recipe)["weight"]
    if incumbent.shape != pool_only.shape or incumbent.shape != (len(test), len(LABELS)):
        raise ValueError("Expected one row of class probabilities per test passage from both systems")
    final = (1 - weight) * incumbent + weight * pool_only
    if not np.isfinite(final).all() or not np.allclose(final.sum(axis=1), 1.0):
        raise ValueError("Final scores must be finite probability vectors")
    chosen = final.argmax(axis=1)
    submission = write_submission(test["id"], np.asarray(LABELS)[chosen].tolist(), output)
    profile = {"rows": len(test), "weight": weight,
               "changed_from_incumbent": int((chosen != incumbent.argmax(axis=1)).sum()),
               "changed_from_pool_only": int((chosen != pool_only.argmax(axis=1)).sum()),
               "predicted": {label: int((chosen == index).sum()) for index, label in enumerate(LABELS)}}
    return submission, profile


def reproduce(scores: np.ndarray, source_ids: list[str], recorded: pd.DataFrame) -> dict:
    """Compare fresh scores of official passages with the ones the pretraining run recorded.

    `source_ids` names, for each fresh row, the official passage it is a copy of. Raises when
    the fresh scores are not the recorded ones up to float16 rounding.
    """
    columns = [f"probability::{label}" for label in LABELS]
    expected = recorded.set_index(recorded["id"].astype(str))[columns].loc[source_ids].to_numpy()
    difference = np.abs(scores - expected)
    report = {"rows": len(source_ids), "distinct_passages": len(set(source_ids)),
              "argmax_agreement": float((scores.argmax(axis=1) == expected.argmax(axis=1)).mean()),
              "mean_abs_difference": float(difference.mean()), "max_abs_difference": float(difference.max()),
              "min_agreement": MIN_AGREEMENT, "max_mean_difference": MAX_MEAN_DIFFERENCE}
    report["reproduced"] = (report["argmax_agreement"] >= MIN_AGREEMENT
                            and report["mean_abs_difference"] <= MAX_MEAN_DIFFERENCE)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("freeze", help="Choose the mix weight on every official passage")
    freeze.add_argument("--train", type=Path, required=True)
    freeze.add_argument("--checkpoint", type=Path, required=True, help="checkpoint-NNNNNN of the pretraining run")
    freeze.add_argument("--scores", type=Path, required=True, help="official-stepNNNNNN.parquet of that checkpoint")
    freeze.add_argument("--kernel", required=True, help="owner/slug/version of the pretraining notebook")
    freeze.add_argument("--reference", type=Path, required=True, help="the locked incumbent (ntl.style_adapt lock)")
    freeze.add_argument("--current-recipe", type=Path, required=True)
    freeze.add_argument("--specialist-recipe", type=Path, required=True)
    freeze.add_argument("--validation", type=Path, nargs="+", default=[], help="comparison.json files")
    freeze.add_argument("--output", type=Path, required=True)
    scoring = commands.add_parser("score", help="Pool-only class probabilities for a test file")
    scoring.add_argument("--test", type=Path, required=True)
    scoring.add_argument("--model-path", type=Path, required=True)
    scoring.add_argument("--checkpoint", type=Path, required=True)
    scoring.add_argument("--recipe", type=Path, required=True)
    scoring.add_argument("--output", type=Path, required=True)
    scoring.add_argument("--device", default="cuda:0")
    mixing = commands.add_parser("mix", help="Write submission.parquet from both systems' probabilities")
    mixing.add_argument("--test", type=Path, required=True)
    mixing.add_argument("--incumbent", type=Path, required=True)
    mixing.add_argument("--pool", type=Path, required=True)
    mixing.add_argument("--recipe", type=Path, required=True)
    mixing.add_argument("--output", type=Path, required=True)
    check = commands.add_parser("reproduce", help="Fresh scores of official passages against the recorded ones")
    check.add_argument("--scores", type=Path, required=True)
    check.add_argument("--sources", type=Path, required=True, help="CSV of id, source_id (an official passage)")
    check.add_argument("--recorded", type=Path, required=True)
    check.add_argument("--recipe", type=Path, required=True)
    check.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "freeze":
        if args.output.exists():
            raise ValueError("Use a new output path; a frozen recipe must not be overwritten")
        official = read_train(args.train)
        ids = official["id"].astype(str).tolist()
        reference = json.loads(args.reference.read_text())
        locked = np.load(args.reference.with_suffix(".npz"), allow_pickle=False)
        if locked["ids"].tolist() != ids or reference["train_fingerprint"] != fingerprint_frame(official):
            raise ValueError("The locked incumbent is for other rows")
        progress = json.loads((args.checkpoint / "progress.json").read_text())
        if progress["identity"]["train_fingerprint"] != fingerprint_frame(official):
            raise ValueError("The checkpoint's run scored another training file")
        if args.scores.name != f"official-step{progress['step']:06d}.parquet":
            raise ValueError("The scores are not the ones recorded at this checkpoint's step")
        specialist = json.loads(args.specialist_recipe.read_text())
        current_sha = recipe_sha256(json.loads(args.current_recipe.read_text()))
        if specialist["current_recipe_sha256"] != current_sha:
            raise ValueError("The specialist recipe was frozen for a different current system")
        validation = {}
        for path in args.validation:
            result = json.loads(path.read_text())
            validation[str(path)] = {
                "balanced_accuracy": {name: system["balanced_accuracy"] for name, system in result["systems"].items()},
                "mix_weight_by_fold": result["mix_weight_by_fold"],
                "comparisons": {name: {"delta": item["balanced_accuracy_delta"],
                                       "delta_95_interval": item["delta_95_interval"]}
                                for name, item in result["comparisons"].items()}}
        recipe = freeze_recipe(
            official, read_probabilities(args.scores, ids), locked["probabilities"],
            checkpoint_record(args.checkpoint, args.kernel),
            {"reference_sha256": sha256_file(args.reference), "current_recipe_sha256": current_sha,
             "specialist_recipe_sha256": recipe_sha256(specialist)},
            official_scores_sha256=sha256_file(args.scores), validation=validation)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        _json(args.output, recipe)
        print(json.dumps({key: recipe[key] for key in ("weight", "balanced_accuracy_by_weight")}, indent=2))
        return 0
    recipe = _checked_recipe(json.loads(args.recipe.read_text()))
    if args.command == "reproduce":
        if sha256_file(args.recorded) != recipe["official_scores_sha256"]:
            raise ValueError("The recorded scores are not the ones the recipe was frozen on")
        sources = pd.read_csv(args.sources, dtype=str, keep_default_na=False)
        report = reproduce(read_probabilities(args.scores, sources["id"].tolist()), sources["source_id"].tolist(),
                           pd.read_parquet(args.recorded))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        _json(args.output, report)
        print(json.dumps(report, indent=2))
        if not report["reproduced"]:
            raise ValueError("The checkpoint does not reproduce its recorded scores on official passages")
        return 0
    test = read_test(args.test)
    ids = test["id"].tolist()
    if args.command == "score":
        probabilities, profile = score(test["text"].tolist(), args.model_path, args.checkpoint, recipe,
                                       args.output.parent / "scratch", args.device)
        write_probabilities(ids, probabilities, args.output)
        _json(args.output.with_name(f"{args.output.stem}_profile.json"), profile)
        print(json.dumps(profile, indent=2))
        return 0
    _, profile = mix(test, read_probabilities(args.incumbent, ids), read_probabilities(args.pool, ids), recipe,
                     args.output)
    _json(args.output.with_name(f"{args.output.stem}_profile.json"), profile)
    print(json.dumps(profile, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
