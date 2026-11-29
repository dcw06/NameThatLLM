"""Stage 2 of two-stage adaptation: adapt the pool-pretrained adapters to the official passages.

Every fit starts from the same pinned stage-1 checkpoint (ntl.pool_pretrain): its adapters and
head, with a new optimizer. It trains EPOCHS passes over its training passages at half of
stage 1's learning rates, one micro-batch per optimizer step, and scores the passages it held
out after each pass. Nothing is chosen on those scores: there is one recipe.

A partition names what one fit holds out: a split of the folds file and one of its folds
(`prompts-fold3`), or `all` (nothing is held out, and the fitted weights are saved). Every
split holds out whole prompts. Several processes can share one list of partitions: each claims
a partition by creating its directory, so one process per GPU works through the list.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

from . import neural
from .constants import LABELS
from .data import fingerprint_frame, read_train, write_probabilities
from .pool_pretrain import (
    GUARDS,
    NonFiniteTraining,
    PretrainConfig,
    Trainer,
    _json,
    class_weights,
    config_from,
    ids_sha256,
    learning_rate_factor,
    official_metrics,
    schedule,
    sha256_file,
    targets_of,
)

EPOCHS = 2
# Half of stage 1's learning rates; one micro-batch of 16 passages per optimizer step.
CHANGES = {"adapter_learning_rate": 5e-5, "head_learning_rate": 5e-4, "step_batches": 1}
ALL = "all"
# The fields of fit.json that every fit of one recipe and one starting checkpoint shares.
SHARED = ("config", "changes_from_stage_1", "start", "model_revision", "train_fingerprint", "folds_sha256", "epochs")


def adapt_config(saved: dict) -> PretrainConfig:
    """Stage 1's recorded configuration with stage 2's changes."""
    return replace(config_from(saved), **CHANGES)


def read_folds(path: str | Path, official: pd.DataFrame) -> pd.DataFrame:
    """Each official row's fold in every split, in the order of the official rows.

    The file has an `id` column and one integer column per split. No prompt may lie in two
    folds of a split, so a fit never trains on the prompt of a passage it scores.
    """
    folds = pd.read_csv(path, dtype={"id": str}, keep_default_na=False)
    splits = [column for column in folds.columns if column != "id"]
    if "id" not in folds.columns or not splits or not all(split.isalnum() and split != ALL for split in splits):
        raise ValueError("The folds file needs an id column and alphanumeric split columns")
    if folds["id"].duplicated().any() or set(folds["id"]) != set(official["id"]):
        raise ValueError("The folds file must list every official passage once")
    folds = folds.set_index("id").loc[official["id"]].reset_index()
    prompts = official["prompt_id"].to_numpy()
    for split in splits:
        if not pd.api.types.is_integer_dtype(folds[split]) or folds[split].min() < 0 or folds[split].nunique() < 2:
            raise ValueError(f"Split {split} needs at least two folds numbered from 0")
        if folds[split].groupby(prompts).nunique().max() > 1:
            raise ValueError(f"Split {split} puts one prompt in two folds")
    return folds


def partition_names(folds: pd.DataFrame) -> list[str]:
    """Every partition: each split's folds in file order, then `all`."""
    return [f"{split}-fold{fold}" for split in folds.columns if split != "id"
            for fold in sorted(set(folds[split]))] + [ALL]


def partition(folds: pd.DataFrame, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Which rows a partition trains on and which it holds out."""
    if name == ALL:
        return np.ones(len(folds), dtype=bool), np.zeros(len(folds), dtype=bool)
    if name not in partition_names(folds):
        raise ValueError(f"Unknown partition: {name}")
    split, _, fold = name.rpartition("-fold")
    held = folds[split].to_numpy() == int(fold)
    return ~held, held


def passes(lengths: np.ndarray, config: PretrainConfig, epochs: int = EPOCHS) -> np.ndarray:
    """Row indices for every optimizer step: one pass per epoch, each shuffled on its own."""
    return np.concatenate([schedule(lengths, replace(config, seed=config.seed + epoch)) for epoch in range(epochs)])


def fit(trainer: Trainer, start: dict, official: pd.DataFrame, folds: pd.DataFrame, name: str,
        directory: str | Path, identity: dict, *, epochs: int = EPOCHS, log_every: int = 10) -> dict:
    """One partition, from the starting weights: train, and score the held-out rows per epoch.

    Writes `heldout-epochN.parquet` for each epoch, `log.jsonl`, for `all` the fitted
    `model.pt`, and last `fit.json`, which marks the partition complete.
    """
    directory, config, torch = Path(directory), trainer.config, trainer.torch
    directory.mkdir(parents=True, exist_ok=True)
    training, held = partition(folds, name)
    rows, held_rows = official[training], official[held]
    texts, targets = rows["text"].tolist(), targets_of(rows)
    weights = class_weights(targets)
    steps = passes(trainer.lengths(texts), config, epochs)
    total, per_epoch = len(steps), len(steps) // epochs
    trainer.restart(start)
    trainer.guard_report()
    if trainer.cuda:
        torch.cuda.reset_peak_memory_stats(trainer.device)
    record = {"partition": name, **identity, "epochs": epochs, "training_rows": len(rows),
              "heldout_rows": len(held_rows), "training_ids_sha256": ids_sha256(rows["id"]),
              "heldout_ids_sha256": ids_sha256(held_rows["id"]),
              "schedule_sha256": hashlib.sha256(np.ascontiguousarray(steps, dtype=np.int64).tobytes()).hexdigest(),
              "total_steps": total, "steps_per_epoch": per_epoch, "by_epoch": []}
    saturated = dict.fromkeys(GUARDS, 0)
    window = {"objective": 0.0, "rows": 0, "steps": 0, "seconds": 0.0}
    epoch_total = {"objective": 0.0, "rows": 0}
    seconds = 0.0

    def log(step: int) -> None:
        nonlocal seconds
        guards = trainer.guard_report()
        seconds += window["seconds"]
        for place in GUARDS:
            saturated[place] += guards["saturated"][place]
        entry = {"event": "train", "partition": name, "step": step, "total_steps": total,
                 "learning_rate_factor": learning_rate_factor(step - 1, total, config.warmup_fraction),
                 "mean_objective": window["objective"] / max(window["rows"], 1),
                 "seconds_per_row": window["seconds"] / (window["steps"] * config.rows_per_step),
                 "train_seconds": seconds, "skipped_steps": trainer.skipped, "guards": guards}
        with (directory / "log.jsonl").open("a") as handle:
            handle.write(json.dumps(entry) + "\n")
        print(json.dumps(entry), flush=True)
        window.update(objective=0.0, rows=0, steps=0, seconds=0.0)

    for step in range(total):
        tick = time.perf_counter()
        value, count = trainer.train_step(steps[step], step, total, texts, targets, weights)
        window["seconds"] += time.perf_counter() - tick
        window["objective"], window["rows"], window["steps"] = (
            window["objective"] + value, window["rows"] + count, window["steps"] + 1)
        epoch_total["objective"], epoch_total["rows"] = epoch_total["objective"] + value, epoch_total["rows"] + count
        done = step + 1
        if done % log_every == 0 or done % per_epoch == 0:
            log(done)
        if done % per_epoch:
            continue
        entry = {"epoch": done // per_epoch, "step": done, "train_seconds": seconds, "skipped_steps": trainer.skipped,
                 "mean_objective": epoch_total["objective"] / max(epoch_total["rows"], 1)}
        epoch_total.update(objective=0.0, rows=0)
        if len(held_rows):
            started = time.perf_counter()
            tag = f"heldout-epoch{entry['epoch']}"
            probabilities = trainer.predict(held_rows["text"].tolist(), directory, tag)
            write_probabilities(held_rows["id"], probabilities, directory / f"{tag}.parquet")
            entry.update(heldout=official_metrics(targets_of(held_rows), probabilities),
                         eval_guards=trainer.guard_report(), eval_seconds=time.perf_counter() - started)
        record["by_epoch"].append(entry)
        print(json.dumps({"event": "epoch", "partition": name, **{key: entry[key] for key in (
            "epoch", "step", "train_seconds", "skipped_steps", "mean_objective")}, **{
                key: entry["heldout"][key] for key in ("balanced_accuracy", "log_loss") if "heldout" in entry}}),
            flush=True)
    if name == ALL:
        torch.save({"state": trainer.state(), "labels": list(LABELS)}, directory / "model.pt")
        record["model_sha256"] = sha256_file(directory / "model.pt")
    record.update(train_seconds=seconds, skipped_steps=trainer.skipped, saturated_elements=saturated,
                  versions=neural._versions())
    if trainer.cuda:
        record["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated(trainer.device)
    _json(directory / "fit.json", record)
    return record


def work(official: pd.DataFrame, folds: pd.DataFrame, folds_sha256: str, names: list[str],
         model_path: str | Path, start_dir: str | Path, start_sha256: str, output_dir: str | Path,
         device: str = "cuda:0") -> list[str]:
    """Fit each listed partition that no process has claimed yet; returns those fitted here.

    A partition whose training stops on non-finite gradients gets a `failed.json` and is not
    tried again: the same start would fail the same way.
    """
    start_dir, output = Path(start_dir), Path(output_dir)
    progress = json.loads((start_dir / "progress.json").read_text())
    if progress["files"]["model.pt"] != start_sha256 or sha256_file(start_dir / "model.pt") != start_sha256:
        raise ValueError("The starting checkpoint is not the pinned one")
    saved = progress["identity"]
    if saved["train_fingerprint"] != fingerprint_frame(official):
        raise ValueError("The starting checkpoint was pretrained against another training file")
    for name in names:
        partition(folds, name)
    config = adapt_config(saved["config"])
    identity = {"config": json.loads(json.dumps(asdict(config))), "changes_from_stage_1": CHANGES,
                "start": {"name": start_dir.name, "model_sha256": start_sha256, "step": progress["step"],
                          "total_steps": progress["total_steps"], "pool_sha256": saved["pool_sha256"],
                          "selected_ids_sha256": saved["selected_ids_sha256"]},
                "model_revision": saved["model_revision"], "train_fingerprint": saved["train_fingerprint"],
                "folds_sha256": folds_sha256}
    output.mkdir(parents=True, exist_ok=True)
    trainer, start, fitted = None, None, []
    for name in names:
        directory = output / name
        try:
            directory.mkdir()
        except FileExistsError:
            continue
        if trainer is None:
            trainer = Trainer(model_path, config, device)
            if trainer.world != 1:
                raise ValueError("Stage 2 runs one process per fit")
            if trainer.manifest.get("revision") != saved["model_revision"]:
                raise ValueError("The backbone is not the revision the checkpoint was trained on")
            payload = trainer.torch.load(start_dir / "model.pt", map_location="cpu", weights_only=True)
            if payload["labels"] != list(LABELS):
                raise ValueError("The starting checkpoint was trained with other labels")
            start = payload["state"]
        try:
            fit(trainer, start, official, folds, name, directory, identity)
            fitted.append(name)
        except NonFiniteTraining as exc:
            _json(directory / "failed.json", {"partition": name, "message": str(exc)})
            print(json.dumps({"event": "non_finite", "partition": name, "message": str(exc)}), flush=True)
    if trainer is not None:
        trainer.close()
    return fitted


def write_folds(official: pd.DataFrame, plans: dict[str, Path], output: str | Path) -> pd.DataFrame:
    """The folds file: each named plan's `outer_fold` as one split, rows sorted by id."""
    frame = pd.DataFrame({"id": sorted(official["id"])})
    prompts = official.set_index("id")["prompt_id"]
    for split, path in plans.items():
        plan = pd.read_csv(path, dtype={"id": str, "prompt_id": str}, keep_default_na=False).set_index("id")
        if set(plan.index) != set(frame["id"]) or (plan["prompt_id"] != prompts.loc[plan.index]).any():
            raise ValueError(f"The plan for {split} is for other passages or prompts")
        frame[split] = plan.loc[frame["id"], "outer_fold"].to_numpy()
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination, index=False)
    return read_folds(destination, official)


def _plan(value: str) -> tuple[str, Path]:
    split, separator, path = value.partition("=")
    if not separator or not split or not path:
        raise argparse.ArgumentTypeError("Use SPLIT=PLAN.csv")
    return split, Path(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    folds_parser = commands.add_parser("folds", help="write the folds file from fold plans")
    folds_parser.add_argument("--train", type=Path, required=True)
    folds_parser.add_argument("--plan", type=_plan, nargs="+", required=True, metavar="SPLIT=PLAN.csv",
                              help="a plan with id, prompt_id and outer_fold columns")
    folds_parser.add_argument("--output", type=Path, required=True)
    fit_parser = commands.add_parser("fit", help="fit partitions no other process has claimed")
    fit_parser.add_argument("--train", type=Path, required=True)
    fit_parser.add_argument("--folds", type=Path, required=True, help="CSV: id and one fold column per split")
    fit_parser.add_argument("--start", type=Path, required=True, help="the stage-1 checkpoint directory")
    fit_parser.add_argument("--start-sha256", required=True, help="SHA-256 of that checkpoint's model.pt")
    fit_parser.add_argument("--model-path", type=Path, required=True)
    fit_parser.add_argument("--output-dir", type=Path, required=True)
    fit_parser.add_argument("--partitions", nargs="+", help="default: every partition of the folds file")
    fit_parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    official = read_train(args.train)
    if args.command == "folds":
        if args.output.exists():
            raise ValueError("The folds file exists; it is written once")
        folds = write_folds(official, dict(args.plan), args.output)
        print(json.dumps({"folds_sha256": sha256_file(args.output), "partitions": partition_names(folds)}, indent=2))
        return 0
    folds = read_folds(args.folds, official)
    fitted = work(official, folds, sha256_file(args.folds), args.partitions or partition_names(folds),
                  args.model_path, args.start, args.start_sha256, args.output_dir, args.device)
    print(json.dumps({"event": "done", "fitted": fitted}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
