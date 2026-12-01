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
- **Later releases are not used.** The pool had a new release on 2026-11-30 (v18 on its
  card). Kaggle attaches only a dataset's latest version, so since 2026-12-01 the notebooks
  attach the output of `daichongwei06/name-that-llm-open-pool-v17-input`, which downloads
  this release (version 19 in Kaggle's own numbering) and checks the hash above. See
  [second-member.md](second-member.md#run-session-2-launched-december-1-2026).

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
| Head | New: masked mean of blocks 2, 4, 6, 8, 12, 16, 20 and 24, a LayerNorm each, concatenated, one linear layer to 18 classes. Block 24, the last retained one, is read after the backbone's final norm, as `transformers` records it |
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
- **Stop.** Training stops 11.25 hours after the notebook starts (11.4 from session 2 on).
  The final scoring and saving follow.
- **Checkpoint.** Adapters, head, optimizer and gradient scaler are saved every 250 steps and
  at the stop. The two newest checkpoints are kept.
- **Resume.** A later session continues at the same optimizer step, and refuses a checkpoint
  from another configuration, pool, selection or schedule. A local test checks that a
  resumed pass ends with the same weights as an uninterrupted one.
- **Failure.** If a process fails, the notebook restarts from its last checkpoint, at most
  twice. If that fails too, it still ends normally, so the checkpoint is kept as output.
  A stop for non-finite gradients is not restarted (from session 2 on): the same checkpoint
  fails the same way.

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

A later session continues from an earlier one's checkpoint: the same command with a new slug
and `--resume-kernel OWNER/SLUG/VERSION` (see session 2 below).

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

## Run: session 1 (November 27, 2026): stopped at step 983

The private notebook `daichongwei06/name-that-llm-pool-pretrain-a` (version 1) ran the pass
with micro-batch 16, two micro-batches per step and 6,819 steps in the pass.

**It stopped after about three hours with non-finite gradients.** Its last checkpoint, at step
750 (24,000 passages), is intact.

| Step | Learning rate (share of peak) | Mean objective | Skipped steps so far |
| ---: | ---: | ---: | ---: |
| 20 | 0.06 | 2.94 | 0 |
| 200 | 0.59 | 2.17 | 0 |
| 500 | 1.00 | 1.77 | 2 |
| 700 | 0.99 | 1.64 | 2 |
| 940 | 0.98 | 1.47 | 2 |
| 960 | 0.98 | 1.51 | 3 |
| 980 | 0.98 | 1.56 | 18 |

- **Until step 960 the pass trained normally:** the objective fell from 2.94 to 1.47, at
  0.20 s per passage with both GPUs (median), and two steps were skipped.
- **From about step 965 most steps had non-finite gradients:** 15 of the 20 steps from 960 to
  980. The run stops when more than 20 steps, and more than 2% of them, have been skipped.
  That happened at step 983.
- **It is deterministic.** The notebook restarted twice from the step-750 checkpoint and
  stopped at the same place each time (steps 982 and 984).
- **No official passage was scored:** the first scoring point was step 1,704.

**Reading.** A skipped step halves the gradient scale, so an overflow of scaled gradients
ends after a few skips. Skips that continue through fifteen halvings point to non-finite
values in the forward pass instead. A T4 computes in float16, whose largest value is 65,504. One overflowing
passage among a step's 32 makes the whole step's gradient non-finite, so an overflow rate of
a few percent of passages is enough to stop every step. Where the overflow happens was not
measured in session 1; the guards below record it.

## Hidden-state guards (from session 2)

Three guards in each block keep hidden states finite. Each holds magnitudes at 64,000 and
replaces a NaN by zero:
- the product inside the MLP, before `down_proj`;
- the sum after attention, as the block's second norm reads it;
- the block's output.

The norms compute in float32, so a bounded input always gives a finite output. A bounded
element passes no gradient. The head bounds the states it reads in the same way, because
`transformers` records each block's output before the guards act. Values within the limit are
unchanged: a local test checks that scores are identical with and without the guards.

**What the guards record,** in every log line and every scoring: per place, the largest
magnitude, the number of bounded elements and of NaNs, and the first block that needed
bounding. This is what shows where the overflow is and how often it happens.

**The guards apply in scoring too,** so any later use of these adapters on a T4 must keep them.

**The step-750 checkpoint continues under the changed configuration.** A resumed pass refuses
a checkpoint from another configuration unless the changed fields are declared
(`--changed clamp_hidden`). The change is recorded in every later checkpoint.

## Run: session 2 (launched November 28, 2026)

The private notebook `daichongwei06/name-that-llm-pool-pretrain-b` (version 1) continues from
session 1's step-750 checkpoint with the guards, a checkpoint every 250 steps, and all
official passages scored every 1,705 steps and at the stop. The remaining 6,069 steps need
about 10.8 hours at session 1's speed, against about 11 hours of training time.

```sh
PYTHONPATH=src .venv/bin/python scripts/prepare_pool_pretrain.py --username daichongwei06 --mode train \
  --slug name-that-llm-pool-pretrain-b --title "Name That LLM pool pretrain b" \
  --micro-batch 16 --step-batches 2 --checkpoint-every 250 --eval-every 1705 \
  --resume-kernel daichongwei06/name-that-llm-pool-pretrain-a/1 --changed clamp_hidden \
  --output-dir artifacts/pool_pretrain_b
kaggle kernels push -p artifacts/pool_pretrain_b       # private; session 2
```

## Result: session 2 (November 28, 2026)

**The pass reached step 6,380 of 6,819 (93.6%) when the time limit stopped it.** The notebook
ran 11.5 hours in one attempt, with no restart. 204,160 passages were trained on in the two
sessions together; about 14,000 remain. Four steps were skipped in all, two of them in session 2.
Training took 0.22 s per passage with both GPUs (median), and peak memory was 7.8 GiB.

**The remaining 439 steps would change little:** the learning rate at the stop was 1.1% of
its peak and falls to zero. They were not run.

**Official passages, none of them trained on** (all 2,699, scored at each point):

| Step | Share of the pass | Pool passages seen | Balanced accuracy | Log loss |
| ---: | ---: | ---: | ---: | ---: |
| 1,705 | 25% | 54,560 | 0.4432 | 1.650 |
| 3,410 | 50% | 109,120 | 0.5460 | 1.249 |
| 5,115 | 75% | 163,680 | 0.5746 | 1.126 |
| 6,380 | 93.6% | 204,160 | **0.5942** | 1.088 |

The curve does not separate the amount of pool text from the learning-rate schedule, which
decays over the same steps.

### Against the incumbent

```sh
PYTHONPATH=src .venv/bin/python -m ntl.pool_compare --train data/raw/train.csv \
  --scores artifacts/pool-pretrain/session-b/pool_pretrain/official-step006380.parquet \
  --reference artifacts/styledistance-adapt/reference-prompts.json --plan artifacts/lora/plan.csv \
  --output-dir artifacts/pool-pretrain/compare
```

Paired prompt bootstrap, 150 prompts, 10,000 resamples, seed 2026:

| System | Grouped balanced accuracy | Change from incumbent | 95% interval | Gained / lost |
| --- | ---: | ---: | --- | --- |
| Incumbent (out-of-fold) | 0.4701 | — | — | — |
| Pool-only adapters | 0.5942 | **+12.41** | [+10.14, +14.67] | 645 / 310 |
| Mix: ½ incumbent + ½ pool-only | **0.6183** | **+14.82** | [+12.89, +16.78] | 584 / 184 |

The mix is +2.40 points over the pool-only adapters (95% interval [+1.33, +3.47]).

| Fold | 0 | 1 | 2 | 3 | 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Incumbent | .498 | .450 | .498 | .439 | .465 |
| Pool-only | .594 | .606 | .602 | .586 | .583 |
| Mix | .617 | .611 | .630 | .606 | .628 |

**How the mix weight is chosen.** `(1 − v) · incumbent + v · pool-only`, with `v` from
{0, ¼, ½, ¾, 1}. Each fold takes `v` from the other four folds' out-of-fold scores; every fold
chose ½. This is a simpler procedure than the earlier documents', which refit the incumbent
inside inner folds. The fold being scored still never chooses its own weight.

**Recall by class:**

| Class | Incumbent | Pool-only | Mix |
| --- | ---: | ---: | ---: |
| GPT-5.5 | 46.0% | 51.3% | 56.7% |
| GPT-5.6 Luna | 36.7% | 52.7% | 55.3% |
| GPT-5.6 Sol | 31.3% | 49.3% | 50.7% |
| GPT-5.6 Terra | 34.7% | 66.7% | 68.7% |
| GPT-6 Astra | 68.7% | 80.0% | 84.0% |
| Gemini 3.1 Pro | 80.0% | 77.3% | 82.0% |
| Gemini 3.6 Flash | 49.3% | 69.3% | 68.7% |
| Gemini 3.7 Flash | 45.3% | 51.3% | 55.3% |
| Gemini 3.8 Flash | 47.3% | 62.7% | 65.3% |
| Claude Fable 5 | 20.1% | 36.9% | 29.5% |
| Claude Opus 4.6 | 65.3% | 78.0% | 81.3% |
| Claude Opus 4.8 | 39.3% | 66.0% | 66.7% |
| Claude Opus 5 | 76.7% | 79.3% | 83.3% |
| Claude Sonnet 5 | 51.3% | 66.7% | 69.3% |
| Qwen3.8 Max | 51.3% | 80.0% | 80.7% |
| GLM 5.3 | 26.7% | 18.7% | 26.7% |
| GLM 5.3 Flash | 32.0% | 31.3% | 35.3% |
| Kimi K3 | 44.0% | 52.0% | 53.3% |

- **The pool-only adapters gain in 15 of the 18 classes.** They lose on GLM 5.3 (−8.0 points),
  Gemini 3.1 Pro (−2.7) and GLM 5.3 Flash (−0.7).
- **The three weakest classes are still Claude Fable 5 and the two GLMs.** Fable rises from
  20.1% to 36.9% with the adapters alone, and the mix gives part of that back (29.5%).
- **The adapters predict Kimi K3 too often** (221 passages against 150 true ones) and GLM 5.3
  too rarely (101).

**Eight-topic split** (the incumbent refit with whole subject areas held out; point values
only, the topic bootstrap was not run): incumbent 0.4230, pool-only 0.5942 (it does not
depend on the split), mix 0.5942 with `v` = ¾ in four folds and ½ in one.

### What the guards recorded

| Scoring at step | Elements held at the limit: block output | After attention | MLP product | NaN | First block |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,705 | 39,674 | 37,301 | 0 | 0 | 7th |
| 3,410 | 45,072 | 42,548 | 0 | 0 | 7th |
| 5,115 | 45,940 | 43,385 | 0 | 0 | 7th |
| 6,380 | 45,534 | 42,991 | 0 | 0 | 7th |

- **The overflow is in the residual stream, from the 7th block on.** At the last scoring about
  33 elements per passage sat at the limit, counted over both places and all blocks. The
  product inside the MLP peaked near 33,600 and was never bounded. No NaN occurred.
- **This is what stopped session 1.** Without the guards these elements exceed float16's
  largest value. With them, session 2 trained 5,630 steps and skipped two.
- **The counters stayed empty during training.** They were filled only on passes without
  gradients, and with this form of gradient checkpointing training has none. The clamps
  themselves acted on every pass. The counters now record each step's forward pass; a test
  checks it. The table above comes from the scorings, where they worked.

### Reading

- **Both candidates pass the promotion rule on the prompt folds** (at least +0.5 points, with
  an interval above zero), by a wide margin.
- **The pool-only score can read high.** It is held out by construction, but the pool was
  filtered with label-level typography of the official passages (see the audit). Public
  reports of the same kind of model put the leaderboard a few points below such a score.
- **Stage 2** (two epochs on the official passages, starting from `checkpoint-006380`) is
  documented in [pool-adapt.md](pool-adapt.md).

## Submission notebook (November 28, 2026)

**What it submits.** `(1 − v) · incumbent + v · adapters` on class probabilities, with
`v` = ½.
- **The incumbent is refit in the notebook** on every official row, exactly as in its own
  submission (57721458, public 0.429).
- **The adapters are fixed.** The notebook scores with `checkpoint-006380` of session 2 and
  accepts no other file: the frozen recipe pins the SHA-256 of its weights (`260093f2…`).
- **Scoring is the validated path.** `ntl.pool_submit score` calls the same
  `Trainer.predict` that produced the official scores above, so the guards act as they did
  there.

**The weight** is frozen in `artifacts/pool-pretrain/mix-recipe.json`. It is the best of
{0, ¼, ½, ¾, 1} on all 2,699 official passages, with the adapters' held-out scores and the
incumbent's out-of-fold scores; ties keep the smaller weight.

| `v` | Incumbent held out by prompt | Incumbent held out by topic |
| ---: | ---: | ---: |
| 0 | 0.4701 | 0.4230 |
| ¼ | 0.5923 | 0.5345 |
| ½ | **0.6183** | 0.6009 |
| ¾ | 0.6042 | 0.6031 |
| 1 | 0.5942 | 0.5942 |

- **The recipe uses the prompt column,** the project's standing rule. Each of the five
  prompt folds also chose ½ from the other four.
- **The topic column says the mix may add nothing over the adapters alone.** There ½ is
  0.67 points above the adapters and ¾ is 0.89 above, and the cross-fitted mix ties them
  (95% interval for the difference [−1.08, +1.07]). The incumbent's public score (0.429)
  sits nearer its topic estimate (0.423) than its prompt estimate (0.470), so the topic
  column may be the better guide to the leaderboard.
- **Neither column puts ½ below the adapters alone.**

**Notebook.** `scripts/prepare_pool_submission.py` writes a private T4 notebook with
Internet off. It attaches the competition data and four pinned notebook outputs: the Qwen
snapshot, the neural wheels, the StyleDistance snapshot and session 2 of this pretraining.
It embeds only the 19 modules its commands import (0.39 MB). Steps:
1. `ntl.ensemble fit` and `ntl.claude_glm fit`, as in the incumbent's submission;
2. `ntl.claude_glm predict --probabilities`, which also saves the incumbent's class
   probabilities;
3. `ntl.pool_submit score`, the adapters' class probabilities;
4. `ntl.pool_submit mix`, which writes `submission.parquet`.

**Rehearsal and reproduction check.** Only when the visible test is small, the notebook
repeats steps 2 to 4 on 4,000 official passages drawn with replacement. `ntl.pool_submit
reproduce` then compares the adapters' fresh scores for those passages with the ones session
2 recorded. The notebook stops, so nothing can be submitted, unless the predicted class
agrees on at least 97% of rows and the mean absolute difference is at most 0.02. A wrong
checkpoint, a missing guard or a changed head fails that check; rescoring in other batches
only changes float16 rounding.

**Local preflight.** The notebook's own cells were run against a fake `/kaggle` tree, with
the real checkpoint and recorded scores attached. The two model-scoring commands were
replaced by stand-ins, because NF4 needs CUDA. Everything else ran for real from the embedded
source: the hash checks, `mix`, `reproduce`, the submission check and the rehearsal.

### Kaggle run (version 1, November 28, 2026)

The private notebook `daichongwei06/name-that-llm-pool-mix-submission`, version 1, completed
on a T4 with Internet off in 37.8 minutes. Its output is kept in
`artifacts/pool_mix_submission/run/`. Running the notebook submits nothing; the competition
submission was a separate command afterwards (see the result below).

**The adapters reproduce their recorded scores.** On the 4,000 rehearsal rows (2,088
distinct official passages):

| Check | Result | Limit |
| --- | ---: | ---: |
| Predicted class agrees with the recorded scores | 99.875% (5 rows differ) | at least 97% |
| Mean absolute difference in probability | 0.000017 | at most 0.02 |
| Largest absolute difference in probability | 0.0024 | none |

- **The guards behave as in session 2's own scorings.** About 33 elements per passage sat
  at the limit, first in the 7th block; the product inside the MLP peaked at 33,632 and was
  never bounded; no NaN occurred.
- **The run used the source in this commit.** All 19 embedded modules in its output are
  byte-identical to `src/ntl/`, and its recipe is the frozen `mix-recipe.json`.

**Time.** The hidden rerun scores about 4,000 rows; the rehearsal measured that.

| Step | Seconds |
| --- | ---: |
| `ntl.ensemble fit` (2,699 rows) | 530 |
| `ntl.claude_glm fit` | 118 |
| Incumbent on 4,000 rows | 735 |
| Adapters on 4,000 rows (21 to load, 471 to score) | 492 |
| Steps 2 to 4 on 4,000 rows | 1,234 |
| From the first fit to the end of the rehearsal | 1,943 |

The last row also covers scoring the three visible rows, so the hidden rerun needs slightly
less: about 32 minutes against the 9-hour limit.

**The submission file is the mix.** `submission.parquet` holds the three visible test ids in
order, and its labels equal the largest entries of ½ · incumbent + ½ · adapters, recomputed
locally from the two saved score tables. The mix differs from the incumbent on two of the
three rows and from the adapters on one.

**The rehearsal's labels say nothing about the hidden test.** There the mix differs from
the incumbent on 175 of 4,000 rows and from the adapters on 1,451. The incumbent was fit on
those very passages, so it is confident on them and carries the mix. On unseen passages its
confidence is that of its out-of-fold scores, which is what the weight was chosen on.

### Submission result (59071493, November 28, 2026)

Version 1 was submitted once:

```sh
.venv/bin/kaggle competitions submit name-that-llm \
  -k daichongwei06/name-that-llm-pool-mix-submission -v 1 -f submission.parquet \
  -m "Incumbent mixed 1:1 with pool-pretrained Qwen adapters (Open Pool v17, step 6380 of 6819)"
```

| System | Prompt-grouped | Eight-topic | Public leaderboard |
| --- | ---: | ---: | ---: |
| Incumbent (57721458) | 0.4701 | 0.4230 | 0.429 |
| Equal mix with the pool-pretrained adapters (59071493) | 0.6183 | 0.6009 | **0.573** |
| Change, in points | +14.82 | +17.79 | **+14.4** |

- **The mix gains 14.4 public points over the incumbent.** That is the gain the prompt
  column gave (+14.8). The topic column gave more (+17.8).
- **The level is below both offline estimates:** 4.5 points below the prompt column and 2.8
  below the topic column. The incumbent's own public score was within 0.6 points of its
  topic estimate.
- **The likeliest reading is that the adapters score lower on the hidden test than on the
  official training passages.** Their offline score (0.5942) is the same in both columns,
  because they never saw an official passage, and the incumbent's topic estimate held on
  the leaderboard. The Reading above expected a shortfall of a few points for this reason.
  This is not measured: only a submission of the adapters alone would show their
  hidden-test score.
- **One public score does not settle the size of the shortfall.** It covers an unknown
  subset of the hidden test.

**Proxy rows.** 82,167 of the training passages were generated through the Kaggle
Benchmarks proxy (see Source). Discussion 752084 has still not been read directly for this
document.
