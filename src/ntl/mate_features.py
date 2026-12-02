"""What a pool-pretrained member's classification layer reads, for the head on pairs of
passages of one prompt (docs/prompt-mates.md, step 4).

One pinned checkpoint scores passages as `ntl.pool_submit` does. Next to its probabilities,
the input of its last linear layer is kept for every passage: the masked token means at the
readout depths, each after the member's trained layer norm.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import neural
from .constants import LABELS
from .pool_pretrain import Trainer, sha256_file
from .pool_submit import load_checkpoint


def read(trainer: Trainer, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Class probabilities and the classification layer's input (float16) for every text, in
    the order of `texts`. The passes are the ones of `Trainer.predict` in one process: sorted
    by length, in batches of `eval_batch`."""
    if trainer.world != 1:
        raise ValueError("Features are read in one process")
    torch, batch, held = trainer.torch, trainer.config.eval_batch, []
    order = np.argsort(trainer.lengths(texts), kind="stable")
    probabilities = np.empty((len(texts), len(LABELS)))
    features = np.empty((len(texts), trainer.module.linear.in_features), dtype=np.float16)
    hook = trainer.module.linear.register_forward_pre_hook(lambda _, inputs: held.append(inputs[0]))
    trainer.module.eval()
    try:
        with torch.inference_mode():
            for start in range(0, len(order), batch):
                rows = order[start:start + batch]
                encoded = trainer._encode([texts[index] for index in rows])
                logits = trainer.module(input_ids=encoded["input_ids"], attention_mask=encoded["attention_mask"])
                probabilities[rows] = torch.softmax(logits.float(), dim=-1).cpu().numpy()
                features[rows] = held.pop().float().cpu().numpy()
    finally:
        hook.remove()
        trainer.module.train()
    if held or not np.isfinite(probabilities).all() or not np.isfinite(features.astype(np.float32)).all():
        raise ValueError("Non-finite or missing probabilities or features")
    return probabilities / probabilities.sum(axis=1, keepdims=True), features


def extract(frame: pd.DataFrame, model_path: str | Path, checkpoint_dir: str | Path, saved: dict,
            output: str | Path, device: str = "cuda:0") -> dict:
    """Save the pinned checkpoint's probabilities and features of every row of `frame`."""
    output = Path(output)
    if output.exists():
        raise ValueError("Feature output already exists; preserve it or choose another output path")
    started = time.perf_counter()
    trainer = load_checkpoint(model_path, checkpoint_dir, saved, device)
    loaded = time.perf_counter()
    probabilities, features = read(trainer, frame["text"].tolist())
    metadata = {"kind": "member-features", "rows": len(frame), "width": int(features.shape[1]),
                "checkpoint": {key: saved[key] for key in ("kernel", "name", "model_sha256", "model_revision")},
                "readout_layers": list(trainer.config.readout_layers), "labels": list(LABELS),
                "load_seconds": loaded - started, "read_seconds": time.perf_counter() - loaded,
                "guards": trainer.guard_report(), "device": str(trainer.device), "versions": neural._versions()}
    trainer.close()
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, ids=frame["id"].to_numpy().astype(str), features=features, probabilities=probabilities,
             metadata=np.array(json.dumps(metadata)))
    metadata["file_sha256"] = sha256_file(output)
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", required=True,
                        help="CSVs with id and text; their passages are read one file after the other")
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--record", type=Path, required=True, help="JSON of what pins the checkpoint")
    parser.add_argument("--output", type=Path, required=True, help="a .npz")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    frames = [pd.read_csv(path, dtype=str, keep_default_na=False)[["id", "text"]] for path in args.input]
    if any(frame["id"].duplicated().any() for frame in frames):
        raise ValueError("The passages of a file need distinct ids")
    # A test id may equal an official one: the rows are told apart by their place, not their id.
    frame = pd.concat(frames, ignore_index=True)
    metadata = extract(frame, args.model_path, args.checkpoint, json.loads(args.record.read_text()), args.output,
                       args.device)
    print(json.dumps(metadata, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
