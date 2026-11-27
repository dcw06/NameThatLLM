# Pool pretraining of the Qwen3-8B-Base adapters (stage 1)

**Question.** Do adapters pretrained on the public Open Pool, before any official passage is
seen, attribute the official passages better than anything trained on the official 2,699
alone?

**Why.** The [QLoRA experiment](lora.md) trained the same backbone on official passages only
and gained nothing. It left "too little labelled text per split" untested. Public solutions
that train in two stages (a pass over community passages, then a short adaptation to the
official ones) report 0.57–0.61 prompt-grouped CV for a single Qwen3-8B model. This document
covers stage 1. Stage 2 is a later experiment that starts from these adapters.

**References:**
- the complete incumbent: 47.01% grouped CV, 42.30% on the eight-topic split, 0.429 public;
- the frozen-Qwen head alone: 43.86% grouped CV;
- QLoRA on official passages only: 43.34%.

## Source

**[Name That LLM Open Pool](https://www.kaggle.com/datasets/crtproduction/name-that-llm-open-pool)**
(crtproduction, 2026; CC BY-SA 4.0), version 17 of 2026-11-25, downloaded to
`data/external/name-that-llm-open-pool/`:
- **File.** `ntl_open_pool.parquet`, SHA-256 `fe6ece20…bb56df`. `ntl.pool_pretrain` accepts
  only this file.
- **Scope.** 238,750 single-paragraph passages over all 18 labels, merged from 70 public
  Kaggle datasets (CC BY 4.0, CC BY-SA 4.0 or CC0; each is credited in the file's
  `source_dataset` and `source_license` columns).
- **Labels are the publishers' claims.** The pool does not re-verify which model wrote a
  passage.

**Rows generated through the Kaggle Benchmarks proxy.** The pool flags 89,750 rows as
generated through that proxy, 22,941 of them after 2026-10-28. Its card reports the hosts'
answer in discussion 752084: the proxy quota is not meant for building training data, and
public datasets made that way are fine to train on. That thread was not read directly for
this document. The run trains on these rows (the instruction was to pretrain on all the
passages). The flags stay in the selection, so a run without them needs no new audit.

## Audit

This was done before any model was fit.

| Check | Result |
| --- | --- |
| Labels | Exactly the 18 competition labels; 3,541 (Gemini 3.7 Flash) to 23,601 (Gemini 3.8 Flash) passages per label |
| Row identity | No duplicate ids or passages |
| Competition text | No pool passage equals an official passage, with or without case and whitespace normalization |
| Similarity to official passages | Highest word TF-IDF cosine 0.337; 9,461 passages exceed the competition-only threshold τ = 0.194 |
| Format | No line breaks and no bold, as in the official passages |
| Lengths | 36–275 words, median 102 (official: 101). With the pinned tokenizer: mean 146 tokens, longest 390 in a 20,000-passage sample, so the 512-token limit truncates nothing |

**Two properties of the pool that touch validation.** Both come from how the pool was built,
not from this project:
- **A typography filter.** The pool drops passages with typography that a label never shows
  in the official passages (an em dash for some Gemini labels, for example).
- **`match_weight`.** This optional sampling weight is fitted to each label's typography
  rates in all official passages. It is not used here.

Both draw on label-level statistics of every official passage. A score on official passages
can therefore read slightly high for any model trained on this pool.

## Selection

**Rule 2 of [external-data.md](external-data.md), applied to a single shared model.** One
set of adapters will serve every validation fold, so a pool passage linked to any official
prompt can never be on the training side:
- **The threshold** is the 95th percentile of an official passage's highest similarity to
  any other official prompt (τ = 0.194, word TF-IDF fit on both sets).
- **Whole pool prompts stay out.** A passage above τ excludes every passage of its pool
  prompt (`prompt_canon`). The 7,713 passages with no recovered prompt are judged one by one.
- **Result.** 2,636 pool prompts and 20,564 passages (8.6%) stay out. **218,186 passages are
  trained on**, 3,409 (Gemini 3.7 Flash) to 21,922 (Gemini 3.8 Flash) per label. Of them,
  82,167 carry the proxy flag and 20,507 the after-ruling flag.

`python -m ntl.pool_pretrain manifest` writes the selection and the excluded ids to
`artifacts/pool-pretrain/`. The Kaggle notebook embeds both with their hashes, checks the
attached file's SHA-256, and refuses any other release.

## Design

This section was written before any training run.

| Part | Setting |
| --- | --- |
| Backbone | Pinned `Qwen/Qwen3-8B-Base`, first 24 blocks, NF4 with float16 compute, at most 512 tokens: the frozen recipe's loading |
| Adapters | Rank 16, `alpha` 32, dropout 0.05, on all seven projections of all 24 blocks |
| Head | New: masked mean of blocks 2, 4, 6, 8, 12, 16, 20 and 24, a LayerNorm each, concatenated, one linear layer to 18 classes |
| Loss | Cross-entropy with per-passage weights that give every class the same total weight |
| Optimizer | AdamW, 1e-4 for adapters (weight decay 0.01) and 1e-3 for the head, gradient clipping at 1.0, gradient scaling |
| Schedule | One pass: linear warmup over the first 5% of steps, then cosine decay to zero |
| Step | Two micro-batches of 16 passages per optimizer step, bucketed by token length; gradient checkpointing on (both chosen from the probe below) |

**No official passage is trained on.** Every official passage is scored after training, and
at fixed points during it, so those scores are held out by construction. Nothing is selected
on them: there is one recipe and one pass.

**Two T4s train one model.** Each GPU runs one process, and each process computes one of the
step's two micro-batches (`DistributedDataParallel`). The step's gradient and its dropout
masks are defined by step and micro-batch, not by process, so one GPU and two GPUs follow
the same path up to float rounding. A local test checks this on a small model.

**The pass is bounded and resumable.** Kaggle stops a notebook at 12 hours.
- **Stop.** Training stops 11.25 hours after the notebook starts. The final scoring and
  saving follow.
- **Checkpoint.** Adapters, head, optimizer and gradient scaler are saved every 250 steps and
  at the stop. The two newest checkpoints are kept.
- **Resume.** A later session continues at the same optimizer step, and refuses a checkpoint
  from another configuration, pool, selection or schedule. A local test checks that a
  resumed pass ends with the same weights as an uninterrupted one.
- **Failure.** If a process fails, the notebook restarts from its last checkpoint, at most
  twice. If that fails too, it still ends normally, so the checkpoint is kept as output.

**Reported:**
- balanced accuracy, accuracy and log loss on all 2,699 official passages, at about each
  quarter of the pass and at its end;
- recall and predicted count for all 18 classes;
- passages seen, training time per passage, peak GPU memory and skipped steps.

**What stage 1 decides.** Nothing is promoted from this document. The pass produces the
adapters that stage 2 starts from. Its held-out probabilities can also be blended with the
incumbent by the existing nested procedure. The promotion rule is unchanged: at least +0.5
points, with a 95% paired prompt-bootstrap interval above zero.

```sh
PYTHONPATH=src .venv/bin/python -m ntl.pool_pretrain manifest --train data/raw/train.csv \
  --pool data/external/name-that-llm-open-pool/ntl_open_pool.parquet --output-dir artifacts/pool-pretrain
PYTHONPATH=src .venv/bin/python scripts/prepare_pool_pretrain.py --username daichongwei06 --mode probe \
  --slug name-that-llm-pool-pretrain-probe --title "Name That LLM pool pretrain probe" \
  --output-dir artifacts/pool_pretrain_probe
kaggle kernels push -p artifacts/pool_pretrain_probe   # private; versions 1 and 2
PYTHONPATH=src .venv/bin/python scripts/prepare_pool_pretrain.py --username daichongwei06 --mode train \
  --slug name-that-llm-pool-pretrain-a --title "Name That LLM pool pretrain a" \
  --micro-batch 16 --step-batches 2 --checkpoint-every 250 --eval-every 1704 \
  --output-dir artifacts/pool_pretrain_a
kaggle kernels push -p artifacts/pool_pretrain_a       # private; session 1
```

A second session continues from the first one's checkpoint: the same command with a new slug
and `--resume-kernel daichongwei06/name-that-llm-pool-pretrain-a/1`.

## Probe (Kaggle T4 x2, November 27, 2026)

**Speed and memory on one T4,** ten training steps per setting on pool passages, then one
micro-batch of the longest sampled passages (392 tokens):

| Micro-batch | Gradient checkpointing | Tokens per second | Seconds per passage | Peak memory | Peak, longest batch |
| ---: | --- | ---: | ---: | ---: | ---: |
| 8 | on | 377 | 0.42 (158 tokens each) | 5.7 GiB | 5.8 GiB |
| 16 | on | 400 | 0.51 (205 tokens each) | 7.4 GiB | 8.0 GiB |
| 32 | on | 372 | 0.40 (148 tokens each) | 11.2 GiB | 12.2 GiB |
| 16 | off | out of memory | — | — | — |

Scoring takes 0.13 s per passage at batch size 32. The adapters and head have 29.8 M
trainable parameters.

**What the probe settles:**
- **Speed does not depend on the micro-batch size:** 370–400 tokens per second throughout.
- **Micro-batch 16 with checkpointing on** leaves about 6 GiB of the T4's 14.6 GiB free on the
  longest batch. Micro-batch 32 leaves about 2 GiB. Without checkpointing, micro-batch 16
  does not fit.
- **The pass needs about 22 GPU-hours.** The 218,186 passages hold about 31.9 M tokens. Two
  T4s at these speeds need 11.1–11.9 hours, against about 10.9 hours of training time in one
  session. One session should therefore cover 91–98% of the pass if the two GPUs lose
  nothing to coordination, and a short second session finishes it.

**Two T4s training one model** (second probe run, 12 optimizer steps of 32 passages):
- **Both processes finished cleanly** in the first stretch (steps 1–6) and in the stretch
  resumed from its checkpoint (steps 7–12).
- **Speed.** 0.19–0.22 s per passage with both GPUs, against 0.19 s if two GPUs were exactly
  twice one. These few steps put the whole pass at 11.8–13.3 hours, so one session should
  cover roughly 82–92% of it.
- **Memory.** Peak 6.2 GiB on the first GPU. No step was skipped for a float16 overflow.
- **Learning signal.** On 96 official passages, log loss fell from 3.02 to 2.90 over the 12
  warmup steps (chance: 2.89 for 18 classes; these steps only show that training moves).
- **Startup** (environment, model load, pool selection, tokenization) took about 12 minutes.

**One setting is not measured.** The first probe's micro-batch 8 without checkpointing ran
after the failed micro-batch 16 and inherited its unreleased memory, so its out-of-memory
result says nothing. The benchmark now releases memory after a failure. The setting was not
rerun: checkpointing stays on.

## Run: session 1 (launched November 27, 2026)

The private notebook `daichongwei06/name-that-llm-pool-pretrain-a` (version 1) runs the pass
with micro-batch 16, two micro-batches per step, 6,819 steps in the pass, a checkpoint every
250 steps, and all official passages scored every 1,704 steps and at the stop.

Results are added here when the session ends.
