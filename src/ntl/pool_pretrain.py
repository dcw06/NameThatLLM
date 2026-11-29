"""Stage 1 of two-stage adaptation: pretrain adapters and a new head on the public Open Pool.

No official passage is trained on. Rank-16 adapters on the 24 retained blocks of the pinned NF4
Qwen3-8B-Base train jointly with a new head (masked means at eight depths, a LayerNorm each, one
linear layer) for one class-weighted pass over the selected pool passages. Every official
passage is then scored, so the reported accuracy is held out by construction.

The pass is bounded by a wall-clock deadline and can be resumed: it stops at the deadline, saves
adapters, head and optimizer, and a later session continues at the same optimizer step. One
optimizer step is always `step_batches` micro-batches, shared between however many GPUs run it,
so one GPU and two GPUs follow the same optimization path.

A T4 computes in float16, whose largest value is 65,504. Adapted Qwen hidden states reach that
range, and one overflowing passage makes a whole step's gradient non-finite. Three guards per
block therefore keep hidden states finite (see `Trainer._install_guards`) and count how often
they act. They apply in training and in scoring alike.

Pool prompts with a passage closer to an official passage than the competition-only topic
threshold stay out entirely (docs/external-data.md, rule 2), so prompt-grouped validation of
anything built on these adapters stays clean.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score, log_loss, recall_score

from . import neural
from .constants import LABELS
from .data import fingerprint_frame, read_train

POOL_DATASET = "crtproduction/name-that-llm-open-pool"
POOL_FILE = "ntl_open_pool.parquet"
# Version 17 of the dataset (2026-11-25): 238,750 passages.
POOL_SHA256 = "fe6ece20e6f9f2fe5fb3c47f2aaa9749394c1056bc688a8eab865e0dc2bb56df"
POOL_COLUMNS = ("id", "text", "model", "prompt_canon", "prompt_evidence", "source_dataset",
                "flag_kb_proxy", "flag_kb_proxy_after_ruling")
QUANTILE = 0.95
CHECK_EVERY = 10
NON_FINITE_EXIT = 3


@dataclass(frozen=True)
class PretrainConfig:
    retained_layers: int = 24
    readout_layers: tuple[int, ...] = (2, 4, 6, 8, 12, 16, 20, 24)
    quantization: str = "nf4"
    max_length: int = 512
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    adapter_learning_rate: float = 1e-4
    head_learning_rate: float = 1e-3
    weight_decay: float = 0.01
    warmup_fraction: float = 0.05
    # One optimizer step is step_batches micro-batches of micro_batch passages each.
    micro_batch: int = 16
    step_batches: int = 2
    max_grad_norm: float = 1.0
    gradient_checkpointing: bool = True
    # Hidden states are kept within this magnitude; float16 overflows above 65,504.
    clamp_hidden: float = 6.4e4
    eval_batch: int = 32
    seed: int = 2026

    def validate(self) -> None:
        if min(self.rank, self.alpha, self.micro_batch, self.step_batches, self.eval_batch) < 1:
            raise ValueError("Adapter sizes and batches must be positive")
        if min(self.adapter_learning_rate, self.head_learning_rate) <= 0 or self.weight_decay < 0:
            raise ValueError("Learning rates must be positive and weight decay nonnegative")
        if (not 0 <= self.dropout < 1 or not 0 <= self.warmup_fraction < 1 or self.max_grad_norm <= 0
                or self.clamp_hidden <= 0):
            raise ValueError("Invalid dropout, warmup fraction, gradient norm or hidden-state limit")
        if not self.readout_layers or max(self.readout_layers) > self.retained_layers:
            raise ValueError("Readout layers must be retained decoder blocks")

    @property
    def rows_per_step(self) -> int:
        return self.micro_batch * self.step_batches


def config_from(saved: dict) -> PretrainConfig:
    """The configuration a checkpoint recorded: JSON holds its tuples as lists."""
    return PretrainConfig(**{key: tuple(value) if isinstance(value, list) else value for key, value in saved.items()})


GUARDS = ("block_output", "after_attention", "mlp_product")


class NonFiniteTraining(RuntimeError):
    """Too many optimizer steps had non-finite gradients. A rerun from the same checkpoint
    fails the same way, so the notebook must not restart it."""


def _json(path: Path, value: dict | list) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def ids_sha256(ids) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def load_pool(path: str | Path, expected_sha256: str | None = POOL_SHA256) -> pd.DataFrame:
    """The audited pool file, sorted by id. Only the audited release is accepted."""
    if expected_sha256 is not None and sha256_file(path) != expected_sha256:
        raise ValueError("The pool file is not the audited release; audit the new version first")
    return validate_pool(pd.read_parquet(path, columns=list(POOL_COLUMNS)))


def validate_pool(pool: pd.DataFrame) -> pd.DataFrame:
    missing = set(POOL_COLUMNS) - set(pool.columns)
    if missing:
        raise ValueError(f"Pool is missing columns: {sorted(missing)}")
    if pool[["id", "text", "model"]].isna().any().any() or (pool["text"].str.strip() == "").any():
        raise ValueError("Pool has empty ids, labels or passages")
    if pool["id"].duplicated().any() or pool["text"].duplicated().any():
        raise ValueError("Pool has duplicate ids or passages")
    if set(pool["model"]) != set(LABELS):
        raise ValueError("Pool labels must be exactly the 18 competition labels")
    return pool.sort_values("id", kind="stable").reset_index(drop=True)


def topic_linked(train: pd.DataFrame, pool: pd.DataFrame, quantile: float = QUANTILE) -> tuple[np.ndarray, dict]:
    """Pool rows that stay out of training, by the threshold of docs/external-data.md (rule 2).

    The threshold is the given quantile of an official passage's highest word TF-IDF similarity
    to any other official prompt. A pool passage above it marks its whole pool prompt. Rows
    with no recovered prompt (`prompt_evidence == "none"`) are judged one by one.
    """
    vectorizer = TfidfVectorizer(sublinear_tf=True, min_df=2, stop_words="english")
    vectorizer.fit(pd.concat([train["text"], pool["text"]]))
    competition = vectorizer.transform(train["text"])
    prompts = train["prompt_id"].to_numpy()
    within = (competition @ competition.T).toarray()
    within[prompts[:, None] == prompts[None, :]] = -1
    tau = float(np.quantile(within.max(axis=1), quantile))
    best = np.empty(len(pool))
    for start in range(0, len(pool), 20000):
        block = vectorizer.transform(pool["text"].iloc[start:start + 20000]) @ competition.T
        best[start:start + 20000] = block.max(axis=1).toarray().ravel()
    above = best > tau
    known = pool["prompt_evidence"].to_numpy() != "none"
    marked = set(pool["prompt_canon"].to_numpy()[above & known])
    linked = above | (known & pool["prompt_canon"].isin(marked).to_numpy())
    return linked, {"tau": tau, "quantile": quantile, "rows_above_tau": int(above.sum()),
                    "linked_pool_prompts": len(marked), "excluded_rows": int(linked.sum()),
                    "highest_similarity": float(best.max())}


def _manifest(pool: pd.DataFrame, selected: pd.DataFrame, pool_sha256: str | None, report: dict) -> dict:
    return {"schema_version": 1, "pool_dataset": POOL_DATASET, "pool_file": POOL_FILE,
            "pool_sha256": pool_sha256, "pool_rows": len(pool), **report,
            "selected_rows": len(selected), "selected_ids_sha256": ids_sha256(selected["id"]),
            "rows_by_label": {label: int((selected["model"] == label).sum()) for label in LABELS},
            "kb_proxy_rows": int(selected["flag_kb_proxy"].sum()),
            "kb_proxy_after_ruling_rows": int(selected["flag_kb_proxy_after_ruling"].sum())}


def select(train: pd.DataFrame, pool: pd.DataFrame, pool_sha256: str | None = POOL_SHA256) -> tuple[pd.DataFrame, list[str], dict]:
    """The training selection, the excluded ids, and the manifest that pins both."""
    linked, report = topic_linked(train, pool)
    selected = pool.loc[~linked].reset_index(drop=True)
    manifest = _manifest(pool, selected, pool_sha256, {**report, "train_fingerprint": fingerprint_frame(train)})
    return selected, pool.loc[linked, "id"].tolist(), manifest


def apply_selection(pool: pd.DataFrame, excluded_ids: list[str], manifest: dict) -> pd.DataFrame:
    """The audited selection on another machine: drop the listed ids and verify the result."""
    excluded = set(excluded_ids)
    if len(excluded) != len(excluded_ids) or not excluded.issubset(set(pool["id"])):
        raise ValueError("Excluded ids must be distinct pool ids")
    selected = pool.loc[~pool["id"].isin(excluded)].reset_index(drop=True)
    if (len(pool) != manifest["pool_rows"] or len(selected) != manifest["selected_rows"]
            or ids_sha256(selected["id"]) != manifest["selected_ids_sha256"]
            or {label: int((selected["model"] == label).sum()) for label in LABELS} != manifest["rows_by_label"]):
        raise ValueError("The selected pool passages differ from the audited selection")
    return selected


def targets_of(frame: pd.DataFrame) -> np.ndarray:
    return frame["model"].map({label: index for index, label in enumerate(LABELS)}).to_numpy()


def class_weights(targets: np.ndarray) -> np.ndarray:
    """Per-row weights with mean 1 that give every class the same total weight."""
    counts = np.bincount(targets, minlength=len(LABELS))
    if (counts == 0).any():
        raise ValueError("Every class needs at least one training passage")
    return (len(targets) / (len(LABELS) * counts))[targets]


def schedule(lengths: np.ndarray, config: PretrainConfig) -> np.ndarray:
    """Row indices of one pass, shaped (steps, step_batches, micro_batch).

    Rows are shuffled, sorted by token length within chunks of 32 steps (less padding), cut
    into steps, and the steps shuffled. The micro-batches of one step are neighbours in
    length. A final incomplete step is filled with rows from the start of the shuffle, so
    every row is used at least once.
    """
    rows = config.rows_per_step
    if len(lengths) < rows:
        raise ValueError("Fewer passages than one optimizer step")
    rng = np.random.default_rng(config.seed)
    order = rng.permutation(len(lengths))
    if len(order) % rows:
        order = np.concatenate([order, order[:rows - len(order) % rows]])
    steps = []
    for start in range(0, len(order), rows * 32):
        chunk = order[start:start + rows * 32]
        chunk = chunk[np.argsort(lengths[chunk], kind="stable")]
        steps.append(chunk.reshape(-1, config.step_batches, config.micro_batch))
    steps = np.concatenate(steps)
    return steps[rng.permutation(len(steps))]


def learning_rate_factor(step: int, total: int, warmup_fraction: float) -> float:
    """Linear warmup, then cosine decay to zero at the end of the pass. `step` counts from 0."""
    warmup = max(1, round(total * warmup_fraction))
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


def _bounded(torch, tensor, limit: float):
    """The tensor with NaN replaced by zero and every magnitude held at the limit."""
    return torch.clamp(torch.nan_to_num(tensor, nan=0.0), min=-limit, max=limit)


def _classifier(torch, backbone, config: PretrainConfig, device, unpooled: int | None = None):
    """The head on the adapted backbone. `unpooled` is a token id whose positions are the
    model's input but are left out of the means (see Trainer)."""

    class Classifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            hidden = backbone.config.hidden_size
            self.backbone = backbone
            self.norms = torch.nn.ModuleList(
                torch.nn.LayerNorm(hidden) for _ in config.readout_layers).to(device)
            self.linear = torch.nn.Linear(hidden * len(config.readout_layers), len(LABELS)).to(device)

        def forward(self, input_ids, attention_mask):
            output = self.backbone(input_ids=input_ids, attention_mask=attention_mask,
                                   output_hidden_states=True, use_cache=False)
            # hidden_states[k] is block k's output. The last retained block is the exception:
            # transformers records it after the backbone's final norm. The recorded states are
            # the blocks' raw outputs, taken before the guards act, so they are bounded here
            # exactly as the next block receives them.
            states = {layer: _bounded(torch, output.hidden_states[layer], config.clamp_hidden)
                      for layer in config.readout_layers}
            mask = attention_mask if unpooled is None else attention_mask * (input_ids != unpooled)
            pooled = neural.masked_layer_mean(states, mask, config.readout_layers)
            parts = pooled.view(pooled.shape[0], len(self.norms), -1)
            return self.linear(torch.cat([norm(parts[:, index]) for index, norm in enumerate(self.norms)], dim=-1))

    return Classifier()


class Trainer:
    """The adapted backbone and head on one device; one process per GPU when WORLD_SIZE > 1."""

    def __init__(self, model_path: str | Path, config: PretrainConfig, device: str = "cuda:0"):
        import torch
        from peft import LoraConfig, get_peft_model

        config.validate()
        self.torch, self.config = torch, config
        self.world, self.rank = int(os.environ.get("WORLD_SIZE", "1")), int(os.environ.get("RANK", "0"))
        if config.step_batches % self.world:
            raise ValueError("The number of processes must divide step_batches")
        frozen = neural.FrozenConfig(retained_layers=config.retained_layers, pool_layers=config.readout_layers,
                                     quantization=config.quantization, max_length=config.max_length,
                                     seed=config.seed, device=device)
        # The snapshot names the backbone: any pinned one is accepted, and a checkpoint is tied
        # to it by the revision that every identity records.
        self.tokenizer, backbone, self.device, _, self.manifest = neural.load_backbone(
            model_path, frozen, model_id=None)
        # Mistral's tokenizer opens every passage with a begin-of-sequence token, which Qwen's
        # does not. That position holds no text: the model still reads it, and the means that
        # the head reads leave it out, so both backbones pool the passage's own tokens.
        opening = self.tokenizer("a")["input_ids"][:1]
        self.unpooled = (opening[0] if opening and self.tokenizer.bos_token_id is not None
                         and opening[0] == self.tokenizer.bos_token_id else None)
        self.cuda = str(self.device).startswith("cuda")
        backbone.config.use_cache = False
        self.backbone = backbone
        self.set_checkpointing(config.gradient_checkpointing)
        backbone.enable_input_require_grads()
        # The bare decoder (Qwen3Model, MistralModel) names blocks "layers.N" with no prefix, which peft's
        # layers_to_transform cannot match; a full-name pattern selects the same modules.
        layers = "|".join(str(index) for index in range(config.retained_layers))
        modules = "|".join(config.target_modules)
        torch.manual_seed(config.seed)
        adapted = get_peft_model(backbone, LoraConfig(
            r=config.rank, lora_alpha=config.alpha, lora_dropout=config.dropout, bias="none",
            target_modules=rf"(?:.*\.)?layers\.(?:{layers})\.(?:self_attn|mlp)\.(?:{modules})"))
        self._install_guards()
        self.module = _classifier(torch, adapted, config, self.device, self.unpooled)
        self.parallel = self.module
        if self.world > 1:
            import torch.distributed as dist

            if not dist.is_initialized():
                dist.init_process_group(backend="nccl" if self.cuda else "gloo")
            self.parallel = torch.nn.parallel.DistributedDataParallel(
                self.module, device_ids=[torch.device(self.device).index or 0] if self.cuda else None,
                broadcast_buffers=False)
        named = [(name, value) for name, value in self.module.named_parameters() if value.requires_grad]
        self.names = [name for name, _ in named]
        self.parameters = [value for _, value in named]
        self.base_rates = [config.adapter_learning_rate, config.head_learning_rate]
        self._new_optimizer()

    def _new_optimizer(self) -> None:
        """An optimizer and a gradient scaler with no history."""
        config, named = self.config, list(zip(self.names, self.parameters))
        head = [value for name, value in named if not name.startswith("backbone.")]
        adapters = [value for name, value in named if name.startswith("backbone.")]
        self.optimizer = self.torch.optim.AdamW([
            {"params": adapters, "lr": config.adapter_learning_rate, "weight_decay": config.weight_decay},
            {"params": head, "lr": config.head_learning_rate, "weight_decay": 0.0}])
        self.scaler = self.torch.amp.GradScaler("cuda", enabled=self.cuda)
        self.skipped, self.calls = 0, 0

    def restart(self, state: dict) -> None:
        """Begin another fit on this backbone: the given adapters and head, a new optimizer."""
        self.load_state(state)
        self._new_optimizer()

    def _install_guards(self) -> None:
        """Keep every block's hidden states finite and within `clamp_hidden`.

        Three places per block are bounded, and a NaN there becomes zero: the product inside
        the MLP, the sum after attention as the second norm reads it, and the block's output.
        The norms compute in float32, so a bounded input always gives a finite output. A
        bounded element passes no gradient. The head bounds the states it reads in the same
        way, because `transformers` records each block's output before these guards act.

        The counters record, per place, the largest magnitude seen, the elements that were
        bounded and the NaNs, and the first block that needed it. They are filled on every
        forward pass. `train_step` switches them off while gradient checkpointing recomputes
        the same values during the backward pass.
        """
        torch, limit = self.torch, self.config.clamp_hidden
        self.guard_stats = torch.zeros((len(GUARDS), 3), dtype=torch.float64, device=self.device)
        self.guard_first = torch.full((), float("inf"), dtype=torch.float64, device=self.device)
        self.recording = True

        def bounded(tensor, place: int, block: int):
            result = _bounded(torch, tensor, limit)
            if self.recording:
                with torch.no_grad():
                    magnitude = result.abs()
                    saturated, nans = (magnitude >= limit).sum(), (tensor != tensor).sum()
                    self.guard_stats[place, 0] = torch.maximum(self.guard_stats[place, 0], magnitude.amax())
                    self.guard_stats[place, 1] += saturated
                    self.guard_stats[place, 2] += nans
                    self.guard_first.copy_(torch.where(saturated + nans > 0, torch.clamp(
                        self.guard_first, max=float(block)), self.guard_first))
            return result

        for index, block in enumerate(self.backbone.layers):
            block.mlp.down_proj.register_forward_pre_hook(
                lambda module, args, index=index: (bounded(args[0], 2, index), *args[1:]))
            block.post_attention_layernorm.register_forward_pre_hook(
                lambda module, args, index=index: (bounded(args[0], 1, index), *args[1:]))
            block.register_forward_hook(
                lambda module, args, output, index=index: (bounded(output[0], 0, index), *output[1:])
                if isinstance(output, tuple) else bounded(output, 0, index))

    def guard_report(self) -> dict:
        """What the guards saw on every process since the last report; resets the counters."""
        stats, first = self.guard_stats.cpu().numpy().copy(), float(self.guard_first)
        self.guard_stats.zero_()
        self.guard_first.fill_(float("inf"))
        peaks = self.reduce(stats[:, 0].tolist(), "max")
        saturated, nans = self.reduce(stats[:, 1].tolist()), self.reduce(stats[:, 2].tolist())
        first = self.reduce([first], "min")[0]
        return {"peak": dict(zip(GUARDS, peaks)), "saturated": dict(zip(GUARDS, map(int, saturated))),
                "nan": dict(zip(GUARDS, map(int, nans))), "first_block": int(first) if math.isfinite(first) else None}

    def set_checkpointing(self, enabled: bool) -> None:
        if enabled:
            self.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        else:
            self.backbone.gradient_checkpointing_disable()

    def lengths(self, texts: list[str]) -> np.ndarray:
        result = []
        for start in range(0, len(texts), 4096):
            result += self.tokenizer(texts[start:start + 4096], truncation=True,
                                     max_length=self.config.max_length, return_length=True)["length"]
        return np.asarray(result)

    def _encode(self, texts: list[str]):
        return self.tokenizer(texts, padding=True, truncation=True, max_length=self.config.max_length,
                              return_tensors="pt").to(self.device)

    def reduce(self, values: list[float], op: str = "sum") -> list[float]:
        """Combine one value per process: the same result on every process."""
        if self.world == 1:
            return list(values)
        import torch.distributed as dist

        tensor = self.torch.tensor(values, dtype=self.torch.float64, device=self.device)
        dist.all_reduce(tensor, op={"sum": dist.ReduceOp.SUM, "max": dist.ReduceOp.MAX,
                                    "min": dist.ReduceOp.MIN}[op])
        return tensor.tolist()

    def barrier(self) -> None:
        if self.world > 1:
            import torch.distributed as dist

            dist.barrier()

    def close(self) -> None:
        if self.world > 1:
            import torch.distributed as dist

            dist.destroy_process_group()

    def checksum(self) -> float:
        return float(sum(value.detach().double().sum() for value in self.parameters))

    def assert_synchronized(self) -> None:
        value = self.checksum()
        low, high = self.reduce([value], "min")[0], self.reduce([value], "max")[0]
        if not math.isclose(low, high, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError("Processes hold different trainable weights")

    def train_step(self, step_rows: np.ndarray, step: int, total_steps: int, texts: list[str],
                   targets: np.ndarray, weights: np.ndarray) -> tuple[float, int]:
        """One optimizer step. This process computes its share of the step's micro-batches.

        Each micro-batch's loss is the weighted cross-entropy sum divided by the rows of the
        whole step. Gradients are averaged across processes, so the factor `world` makes the
        step's gradient the same for any number of processes. Dropout is seeded by step and
        micro-batch for the same reason.
        """
        torch = self.torch
        factor = learning_rate_factor(step, total_steps, self.config.warmup_fraction)
        for group, rate in zip(self.optimizer.param_groups, self.base_rates):
            group["lr"] = rate * factor
        self.parallel.train()
        total, count = 0.0, 0
        for slot in range(self.rank, self.config.step_batches, self.world):
            rows = step_rows[slot]
            torch.manual_seed(self.config.seed + 1_000_003 * (step + 1) + slot)
            encoded = self._encode([texts[index] for index in rows])
            logits = self.parallel(input_ids=encoded["input_ids"], attention_mask=encoded["attention_mask"])
            losses = torch.nn.functional.cross_entropy(
                logits.float(), torch.as_tensor(targets[rows], device=self.device), reduction="none")
            weighted = (losses * torch.as_tensor(weights[rows], dtype=torch.float32, device=self.device)).sum()
            self.recording = False
            self.scaler.scale(weighted * (self.world / step_rows.size)).backward()
            self.recording = True
            value = float(weighted.detach())
            if math.isfinite(value):
                total, count = total + value, count + len(rows)
        self.scaler.unscale_(self.optimizer)
        norm = torch.nn.utils.clip_grad_norm_(self.parameters, self.config.max_grad_norm)
        self.calls += 1
        if not torch.isfinite(norm):
            # A float16 overflow in one micro-batch: the gradient scaler skips this step and
            # lowers its scale. Without a scaler (CPU) nothing can overflow, so it is an error.
            self.skipped += 1
            if not self.cuda or (self.skipped > 20 and self.skipped > 0.02 * self.calls):
                raise NonFiniteTraining(f"Non-finite gradients in {self.skipped} of {self.calls} optimizer steps")
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad(set_to_none=True)
        return total, count

    def predict(self, texts: list[str], scratch: Path, tag: str) -> np.ndarray | None:
        """Class probabilities for every text. Processes share the rows; rank 0 returns them."""
        torch = self.torch
        order = np.argsort(self.lengths(texts), kind="stable")[self.rank::self.world]
        probabilities = np.empty((len(order), len(LABELS)))
        self.module.eval()
        with torch.inference_mode():
            for start in range(0, len(order), self.config.eval_batch):
                encoded = self._encode([texts[index] for index in order[start:start + self.config.eval_batch]])
                logits = self.module(input_ids=encoded["input_ids"], attention_mask=encoded["attention_mask"])
                probabilities[start:start + self.config.eval_batch] = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        self.module.train()
        np.savez(scratch / f"{tag}-part{self.rank}.npz", order=order, probabilities=probabilities)
        self.barrier()
        if self.rank:
            return None
        result = np.full((len(texts), len(LABELS)), np.nan)
        for rank in range(self.world):
            part = scratch / f"{tag}-part{rank}.npz"
            with np.load(part) as saved:
                result[saved["order"]] = saved["probabilities"]
            part.unlink()
        if not np.isfinite(result).all():
            raise ValueError("Non-finite or missing probabilities")
        return result / result.sum(axis=1, keepdims=True)

    def state(self) -> dict:
        return {name: value.detach().cpu().clone() for name, value in zip(self.names, self.parameters)}

    def load_state(self, state: dict) -> None:
        if set(state) != set(self.names):
            raise ValueError("Saved weights do not match this model's trainable parameters")
        with self.torch.no_grad():
            for name, value in zip(self.names, self.parameters):
                value.copy_(state[name].to(value.device, value.dtype))

    def save(self, directory: Path, progress: dict) -> None:
        """Adapters and head, then the optimizer; progress.json is written last and pins both."""
        torch = self.torch
        directory.mkdir(parents=True, exist_ok=True)
        torch.save({"state": self.state(), "labels": list(LABELS)}, directory / "model.pt")
        torch.save({"optimizer": self.optimizer.state_dict(), "scaler": self.scaler.state_dict(),
                    "skipped": self.skipped, "calls": self.calls}, directory / "optimizer.pt")
        _json(directory / "progress.json", {**progress, "files": {
            name: sha256_file(directory / name) for name in ("model.pt", "optimizer.pt")}})

    def load(self, directory: Path) -> dict:
        torch = self.torch
        progress = json.loads((directory / "progress.json").read_text())
        for name, digest in progress["files"].items():
            if sha256_file(directory / name) != digest:
                raise ValueError(f"Checkpoint file changed: {name}")
        self.load_state(torch.load(directory / "model.pt", map_location="cpu", weights_only=True)["state"])
        saved = torch.load(directory / "optimizer.pt", map_location="cpu", weights_only=True)
        self.optimizer.load_state_dict(saved["optimizer"])
        self.scaler.load_state_dict(saved["scaler"])
        self.skipped, self.calls = saved["skipped"], saved["calls"]
        return progress


def latest_checkpoint(directory: str | Path) -> Path | None:
    """The newest complete checkpoint under a run directory."""
    complete = [path.parent for path in Path(directory).glob("checkpoint-*/progress.json")]
    return max(complete, key=lambda path: int(path.name.split("-")[1])) if complete else None


def official_metrics(targets: np.ndarray, probabilities: np.ndarray) -> dict:
    predictions = probabilities.argmax(axis=1)
    labels = np.arange(len(LABELS))
    present = np.unique(targets)
    return {"rows": len(targets),
            "balanced_accuracy": float(balanced_accuracy_score(targets, predictions)),
            "accuracy": float((predictions == targets).mean()),
            "log_loss": float(log_loss(targets, probabilities, labels=labels)),
            "recall": {LABELS[index]: float(value) for index, value in zip(
                present, recall_score(targets, predictions, labels=present, average=None))},
            "predicted": {LABELS[index]: int((predictions == index).sum()) for index in labels}}


def train(official: pd.DataFrame, selected: pd.DataFrame, manifest: dict, model_path: str | Path,
          output_dir: str | Path, config: PretrainConfig, *, device: str = "cuda:0",
          deadline: float | None = None, max_steps: int | None = None, resume: str | Path | None = None,
          checkpoint_every: int = 0, eval_every: int = 0, log_every: int = 20,
          changed: tuple[str, ...] = ()) -> dict | None:
    """One bounded stretch of the pass. Returns the status on rank 0.

    A checkpoint is continued only under its own configuration, pool, selection and schedule.
    `changed` names configuration fields that are deliberately different from now on; each
    such change is recorded in every later checkpoint.
    """
    trainer = Trainer(model_path, config, device)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    main = trainer.rank == 0
    texts, targets = selected["text"].tolist(), targets_of(selected)
    weights = class_weights(targets)
    steps = schedule(trainer.lengths(texts), config)
    total = len(steps)
    identity = {"config": json.loads(json.dumps(asdict(config))), "model_revision": trainer.manifest.get("revision"),
                "pool_sha256": manifest["pool_sha256"], "selected_ids_sha256": manifest["selected_ids_sha256"],
                "schedule_sha256": hashlib.sha256(np.ascontiguousarray(steps, dtype=np.int64).tobytes()).hexdigest(),
                "train_fingerprint": fingerprint_frame(official)}
    first, rows_seen, seconds, evaluations, changes = 0, 0, 0.0, [], []
    source = latest_checkpoint(resume) if resume is not None else None
    if resume is not None and source is None:
        raise ValueError("No complete checkpoint to resume from")
    if source is not None:
        progress = trainer.load(source)
        saved = progress["identity"]

        def comparable(value: dict) -> dict:
            return {**value, "config": {key: item for key, item in value["config"].items() if key not in changed}}

        if comparable(saved) != comparable(identity):
            raise ValueError("The checkpoint belongs to a different configuration, pool or schedule")
        differing = {key: [saved["config"].get(key), identity["config"][key]] for key in changed
                     if saved["config"].get(key) != identity["config"][key]}
        changes = progress.get("config_changes", []) + (
            [{"step": progress["step"], "changed": differing}] if differing else [])
        first, rows_seen, seconds = progress["step"], progress["rows_seen"], progress["train_seconds"]
        previous = Path(resume) / "evaluations.json"
        if previous.is_file():
            evaluations = [item for item in json.loads(previous.read_text()) if item["step"] <= first]
    trainer.assert_synchronized()
    official_texts, official_targets = official["text"].tolist(), targets_of(official)

    def progress_record(step: int) -> dict:
        return {"step": step, "total_steps": total, "rows_seen": rows_seen, "pool_rows": len(selected),
                "fraction": step / total, "train_seconds": seconds, "processes": trainer.world,
                "skipped_steps": trainer.skipped, "config_changes": changes, "identity": identity}

    # A checkpoint or evaluation already present at the starting step is not repeated.
    saved_at = first if source is not None and source.parent.resolve() == output.resolve() else -1
    evaluated_at = first if evaluations and evaluations[-1]["step"] == first else -1
    if main and evaluations:
        _json(output / "evaluations.json", evaluations)

    def checkpoint(step: int) -> None:
        nonlocal saved_at
        if main and step != saved_at:
            trainer.save(output / f"checkpoint-{step:06d}", progress_record(step))
            # Keep the two newest checkpoints.
            for old in sorted(output.glob("checkpoint-*"), key=lambda path: int(path.name.split("-")[1]))[:-2]:
                for item in old.iterdir():
                    item.unlink()
                old.rmdir()
        saved_at = step

    def evaluate(step: int) -> None:
        nonlocal evaluated_at
        if step == evaluated_at:
            return
        started = time.perf_counter()
        probabilities = trainer.predict(official_texts, output, f"official-{step:06d}")
        guards = trainer.guard_report()
        if main:
            frame = pd.DataFrame(probabilities, columns=[f"probability::{label}" for label in LABELS])
            frame.insert(0, "id", official["id"].to_numpy())
            frame.to_parquet(output / f"official-step{step:06d}.parquet", index=False)
            record = {"step": step, "rows_seen": rows_seen, "fraction": step / total,
                      **official_metrics(official_targets, probabilities), "guards": guards,
                      "eval_seconds": time.perf_counter() - started}
            evaluations.append(record)
            _json(output / "evaluations.json", evaluations)
            print(json.dumps({"event": "official", **{key: record[key] for key in (
                "step", "rows_seen", "fraction", "balanced_accuracy", "accuracy", "log_loss", "eval_seconds")}}),
                flush=True)
        evaluated_at = step

    if main:
        print(json.dumps({"event": "start", "first_step": first, "total_steps": total, "pool_rows": len(selected),
                          "backbone": trainer.manifest.get("repo_id"), "unpooled_token": trainer.unpooled,
                          "processes": trainer.world, "trainable_parameters": sum(v.numel() for v in trainer.parameters),
                          "micro_batch": config.micro_batch, "step_batches": config.step_batches}), flush=True)
    torch = trainer.torch
    if trainer.cuda:
        torch.cuda.reset_peak_memory_stats(trainer.device)
    last = total if max_steps is None else min(total, max_steps)
    step, stopped, objective, counted, since, window = first, False, 0.0, 0, 0, 0.0
    saturated = dict.fromkeys(GUARDS, 0)

    def log() -> None:
        """Close the current stretch of steps: one record, on every process in step."""
        nonlocal objective, counted, since, window, seconds
        if not since:
            return
        objective, counted = trainer.reduce([objective, float(counted)])
        guards = trainer.guard_report()
        seconds += window
        for place in GUARDS:
            saturated[place] += guards["saturated"][place]
        if main:
            record = {"event": "train", "step": step, "total_steps": total, "rows_seen": rows_seen,
                      "learning_rate_factor": learning_rate_factor(step - 1, total, config.warmup_fraction),
                      "mean_objective": objective / max(counted, 1.0),
                      "seconds_per_row": window / (since * config.rows_per_step),
                      "train_hours": seconds / 3600, "skipped_steps": trainer.skipped, "guards": guards}
            record["hours_left_in_pass"] = record["seconds_per_row"] * (total - step) * config.rows_per_step / 3600
            if trainer.cuda:
                record["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated(trainer.device)
            with (output / "log.jsonl").open("a") as handle:
                handle.write(json.dumps(record) + "\n")
            print(json.dumps(record), flush=True)
        objective, counted, since, window = 0.0, 0, 0, 0.0

    while step < last:
        if deadline is not None and (step - first) % CHECK_EVERY == 0 and trainer.reduce(
                [float(time.time() >= deadline)], "max")[0] > 0:
            stopped = True
            break
        tick = time.perf_counter()
        value, count = trainer.train_step(steps[step], step, total, texts, targets, weights)
        window += time.perf_counter() - tick
        objective, counted, since, step = objective + value, counted + count, since + 1, step + 1
        rows_seen += config.rows_per_step
        scoring = bool(eval_every) and step % eval_every == 0 and step < last
        if step % log_every == 0 or scoring:
            log()
        if checkpoint_every and step % checkpoint_every == 0:
            checkpoint(step)
        if scoring:
            evaluate(step)
    log()
    checkpoint(step)
    evaluate(step)
    trainer.close()
    if not main:
        return None
    status = {"status": "complete" if step == total else "partial", "stopped_by_deadline": stopped,
              **{key: value for key, value in progress_record(step).items() if key != "identity"},
              "saturated_elements": saturated,
              "official": {key: evaluations[-1][key] for key in ("balanced_accuracy", "accuracy", "log_loss")},
              "checkpoint": f"checkpoint-{step:06d}", "selection": {key: manifest[key] for key in (
                  "pool_rows", "selected_rows", "excluded_rows", "kb_proxy_rows", "kb_proxy_after_ruling_rows")},
              "backbone": trainer.manifest.get("repo_id"), "model_revision": trainer.manifest.get("revision"),
              "versions": neural._versions()}
    _json(output / "status.json", status)
    print(json.dumps({"event": "status", **status}), flush=True)
    return status


def benchmark(selected: pd.DataFrame, model_path: str | Path, output_dir: str | Path, config: PretrainConfig,
              settings: list[tuple[int, bool]], *, device: str = "cuda:0", steps: int = 10,
              sample: int = 20000) -> list[dict]:
    """Training speed and peak memory for (micro-batch, gradient checkpointing) settings.

    Each setting trains a few real steps from the same initial weights, then runs one
    micro-batch of the longest sampled passages. Out-of-memory failures are recorded.
    """
    trainer = Trainer(model_path, replace(config, step_batches=1), device)
    torch = trainer.torch
    initial, optimizer_state = trainer.state(), trainer.optimizer.state_dict()
    rows = selected.sample(n=min(sample, len(selected)), random_state=config.seed)
    texts, targets = rows["text"].tolist(), targets_of(rows)
    weights, lengths = np.ones(len(rows)), trainer.lengths(texts)
    longest = np.argsort(lengths, kind="stable")[::-1]
    results = []
    for micro_batch, checkpointing in settings:
        trial = replace(config, micro_batch=micro_batch, step_batches=1, gradient_checkpointing=checkpointing)
        trainer.config = trial
        trainer.set_checkpointing(checkpointing)
        trainer.load_state(initial)
        trainer.optimizer.load_state_dict(optimizer_state)
        trainer.scaler = torch.amp.GradScaler("cuda", enabled=trainer.cuda)
        plan = schedule(lengths, trial)[:steps]
        record = {"micro_batch": micro_batch, "gradient_checkpointing": checkpointing, "steps": len(plan),
                  "out_of_memory": False, "longest_out_of_memory": False}
        if trainer.cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(trainer.device)
        try:
            timings = []
            for index, step_rows in enumerate(plan):
                started = time.perf_counter()
                trainer.train_step(step_rows, index, 1000, texts, targets, weights)
                if trainer.cuda:
                    torch.cuda.synchronize(trainer.device)
                timings.append(time.perf_counter() - started)
            measured, tokens = timings[2:], int(lengths[plan[2:]].sum())
            record.update(seconds_per_row=sum(measured) / (len(measured) * micro_batch),
                          tokens_per_second=tokens / sum(measured),
                          mean_tokens_per_row=tokens / (len(measured) * micro_batch))
            if trainer.cuda:
                record["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated(trainer.device)
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            record["out_of_memory"] = True
        _release(trainer)
        if not record["out_of_memory"]:
            try:
                trainer.optimizer.zero_grad(set_to_none=True)
                started = time.perf_counter()
                trainer.train_step(longest[None, :micro_batch], 0, 1000, texts, targets, weights)
                record.update(longest_tokens=int(lengths[longest[0]]), longest_seconds=time.perf_counter() - started)
                if trainer.cuda:
                    record["longest_peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated(trainer.device)
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower():
                    raise
                record["longest_out_of_memory"] = True
        _release(trainer)
        results.append(record)
        print(json.dumps(record), flush=True)
    started = time.perf_counter()
    trainer.load_state(initial)
    trainer.predict(texts[:256], Path(output_dir), "benchmark")
    scoring = {"eval_batch": config.eval_batch, "eval_seconds_per_row": (time.perf_counter() - started) / 256}
    print(json.dumps(scoring), flush=True)
    report = {"device": torch.cuda.get_device_name(trainer.device) if trainer.cuda else "CPU",
              "trainable_parameters": sum(value.numel() for value in trainer.parameters),
              "settings": results, **scoring, "versions": neural._versions()}
    _json(Path(output_dir) / f"benchmark-{os.environ.get('NTL_BENCHMARK_NAME', 'run')}.json", report)
    return results


def _release(trainer: Trainer) -> None:
    """Drop gradients and, after an out-of-memory failure, the failed step's tensors: those
    are freed only once the exception's frames have been collected."""
    trainer.optimizer.zero_grad(set_to_none=True)
    gc.collect()
    if trainer.cuda:
        trainer.torch.cuda.empty_cache()


def _setting(value: str) -> tuple[int, bool]:
    size, _, flag = value.partition(":")
    if flag not in {"on", "off"}:
        raise argparse.ArgumentTypeError("Use MICRO_BATCH:on or MICRO_BATCH:off (gradient checkpointing)")
    return int(size), flag == "on"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("manifest", "train", "benchmark"):
        sub = commands.add_parser(name)
        sub.add_argument("--train", type=Path, required=True)
        sub.add_argument("--pool", type=Path, required=True)
        sub.add_argument("--output-dir", type=Path, required=True)
        if name == "manifest":
            continue
        sub.add_argument("--selection", type=Path, required=True)
        sub.add_argument("--excluded-ids", type=Path, required=True)
        sub.add_argument("--model-path", type=Path, required=True)
        sub.add_argument("--device", default="cuda:0")
        sub.add_argument("--micro-batch", type=int, default=PretrainConfig.micro_batch)
        sub.add_argument("--step-batches", type=int, default=PretrainConfig.step_batches)
        sub.add_argument("--no-gradient-checkpointing", action="store_true")
    trainer = commands.choices["train"]
    trainer.add_argument("--deadline-epoch", type=float, help="Stop training at this UNIX time")
    trainer.add_argument("--max-steps", type=int, help="Stop after this optimizer step of the pass")
    trainer.add_argument("--resume", type=Path, help="Run directory holding checkpoint-* folders")
    trainer.add_argument("--checkpoint-every", type=int, default=0)
    trainer.add_argument("--eval-every", type=int, default=0)
    trainer.add_argument("--eval-rows", type=int, help="Score only the first N official passages (smoke runs)")
    trainer.add_argument("--changed", nargs="*", default=[],
                         help="Configuration fields that deliberately differ from the resumed checkpoint")
    commands.choices["benchmark"].add_argument("--setting", type=_setting, nargs="+", required=True)
    args = parser.parse_args(argv)
    official = read_train(args.train)
    pool = load_pool(args.pool)
    if args.command == "manifest":
        selected, excluded, manifest = select(official, pool)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        _json(args.output_dir / "selection.json", manifest)
        _json(args.output_dir / "excluded_ids.json", excluded)
        print(json.dumps(manifest, indent=2))
        return 0
    manifest = json.loads(args.selection.read_text())
    if manifest["pool_sha256"] != POOL_SHA256 or manifest["train_fingerprint"] != fingerprint_frame(official):
        raise ValueError("The selection was made for another pool release or training file")
    selected = apply_selection(pool, json.loads(args.excluded_ids.read_text()), manifest)
    config = PretrainConfig(micro_batch=args.micro_batch, step_batches=args.step_batches,
                            gradient_checkpointing=not args.no_gradient_checkpointing)
    if args.command == "benchmark":
        args.output_dir.mkdir(parents=True, exist_ok=True)
        benchmark(selected, args.model_path, args.output_dir, config, args.setting, device=args.device)
        return 0
    if args.eval_rows:
        official = official.head(args.eval_rows)
    try:
        train(official, selected, manifest, args.model_path, args.output_dir, config, device=args.device,
              deadline=args.deadline_epoch, max_steps=args.max_steps, resume=args.resume,
              checkpoint_every=args.checkpoint_every, eval_every=args.eval_every, changed=tuple(args.changed))
    except NonFiniteTraining as exc:
        print(json.dumps({"event": "non_finite", "message": str(exc)}), flush=True)
        return NON_FINITE_EXIT
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
