# Adapting the pool-pretrained adapters to the official passages (stage 2)

**Question.** Do the [pool-pretrained adapters](pool-pretrain.md) attribute unseen official
passages better after a short adaptation to the official passages themselves?

**Why.** Stage 1 never trained on an official passage. The official passages enter the
submitted system only through the incumbent's half of the mix. The public two-stage recipe
this follows reports 0.483 prompt-grouped CV after its stage 1 and 0.569 after its stage 2
for the same backbone (participant-reported, not reproduced here).

**References:**
- the submitted system, ½ incumbent + ½ pool-only adapters: 0.6183 grouped CV, 0.6009 on
  the eight-topic split, **0.573** public (59071493);
- the pool-only adapters: 0.5942 on all official passages;
- the incumbent: 0.4701 grouped CV, 0.4230 on the eight-topic split, 0.429 public.

## Design

This section was written while the run was in progress, before any of its results existed.

| Part | Setting |
| --- | --- |
| Start | Adapters and head of `checkpoint-006380` (stage 1, session 2), pinned by the SHA-256 of its weights (`260093f2…`). The optimizer and gradient scaler are new |
| Training passages | Official passages only. Pool passages are not mixed back in |
| Duration | 2 epochs, each its own shuffle |
| Learning rates | 5e-5 for adapters and 5e-4 for the head: half of stage 1's |
| Step | One micro-batch of 16 passages (stage 1: two) |
| Schedule | As in stage 1: linear warmup over the first 5% of steps, then cosine decay to zero |
| Unchanged from stage 1 | Backbone loading, adapter rank and targets, dropout, class-weighted cross-entropy, weight decay, gradient clipping and scaling, the hidden-state guards |

**The recipe is the public one.** Its author reports: two epochs, 5e-5 and 5e-4, about 18
passages per step; more epochs overfit, and mixing pool passages back in made it worse.
Nothing is tuned here: there is one recipe, and no result of this run chooses anything in it.

**Every fit starts from the same checkpoint.** A fit trains on the official passages it does
not hold out and scores the held-out ones after each epoch. Epoch 2 is the result. Epoch 1
is recorded only to show whether the second epoch helps.

| Fits | Held out | Training passages | Steps |
| --- | --- | ---: | ---: |
| 5 prompt folds | One fold of the incumbent's five prompt folds | 2,159 or 2,160 | 270 |
| 5 topic folds | One fold of the incumbent's eight-topic split | 1,835 to 2,501 | 230 to 314 |
| `all` | Nothing; its weights are saved for a submission | 2,699 | 338 |

- **The folds are the incumbent's.** `artifacts/pool-adapt/folds.csv` holds both splits. The
  comparison refuses to run unless they reproduce the fold hashes pinned in the incumbent's
  locked references.
- **Every split holds out whole prompts.** The folds file is refused otherwise.
- **Stage 1 trained on no pool prompt close to an official passage.** Its selection left
  out every pool prompt with a passage above the topic-similarity threshold (see
  [pool-pretrain.md](pool-pretrain.md)), so held-out scores stay held out after stage 2.

**One Kaggle session, two T4s.** Each GPU runs one process, and both work through the same
list of fits: a process claims a fit by creating its directory. A fit that crashes is run
once more. A fit that stops on non-finite gradients is not repeated. The notebook ends
normally in either case, so finished fits are kept. The estimate is about 3.2 hours.

**A fit does not depend on what ran before it in the same process.** Weights, optimizer,
gradient scaler and dropout seeds are all set anew. A local test checks that a fit run
second in a process gives the same held-out scores as the same fit run alone.

### Decision rule

**Candidate:** `(1 − v) · incumbent + v · stage-2 adapters` on class probabilities. Each
fold takes `v` from {0, ¼, ½, ¾, 1} on the other folds' out-of-fold scores; ties keep the
smaller `v`. This is the procedure that chose the submitted mix.

**The candidate replaces the submitted system only if both hold:**
1. On the prompt folds it gains at least +0.5 points over the submitted system, with a 95%
   paired prompt-bootstrap interval above zero (the project's standing rule).
2. On the eight-topic split it also scores above the submitted system. The public
   leaderboard has followed the topic estimates more closely than the prompt ones, so a gain
   on the prompt folds alone is not submitted.

**Also reported,** without deciding anything:
- the stage-2 adapters alone against the pool-only adapters and against the submitted
  system;
- epoch 1 against epoch 2;
- recall and predicted count by class, the weight each fold chose, and the balanced
  accuracy of every weight on all rows;
- per fit: training time, skipped steps and what the guards bounded.

**If the candidate passes,** the submission scores with the `all` fit's weights, mixed with
the incumbent at the weight that is best on all rows of the prompt folds.

### Commands

```sh
PYTHONPATH=src .venv/bin/python -m ntl.pool_adapt folds --train data/raw/train.csv \
  --plan prompts=artifacts/lora/plan.csv topics8=artifacts/lora/plan-topics8.csv \
  --output artifacts/pool-adapt/folds.csv
PYTHONPATH=src .venv/bin/python scripts/prepare_pool_adapt.py --username daichongwei06
kaggle kernels push -p artifacts/pool_adapt_run        # private; version 1
```

## Run (launched November 28, 2026)

The private notebook `daichongwei06/name-that-llm-pool-adapt`, version 1, runs all 11 fits.
Before the push, the notebook's own worker cell was run locally on a small synthetic model:
two concurrent processes shared one list of fits, and an injected crash was retried.

## Submission notebook

This section was written while the run was in progress, before any of its results existed.

`scripts/prepare_pool_submission.py` builds the same offline notebook as for the first
submission (see [pool-pretrain.md](pool-pretrain.md)), now for a stage-2 fit:
1. the incumbent is refit on every official row;
2. the test is scored with the `all` fit's weights, pinned by SHA-256;
3. the two are mixed at the frozen weight.

**The weight** is chosen as before: the best of {0, ¼, ½, ¾, 1} on all official passages of
the prompt folds, with the stage-2 out-of-fold scores and the incumbent's. `ntl.pool_submit
freeze` refuses those scores unless their fold fits share the `all` fit's recipe and
starting checkpoint.

**The `all` fit recorded no scores.** It trained on every official passage, and this run did
not score them afterwards, so the first submission's check (fresh scores must equal the
recorded ones) cannot be repeated on these weights. Two checks replace it. Both run on 4,000
official passages in the visible run, and either stops the notebook:

| Check | What it establishes |
| --- | --- |
| `fitted`: the pinned weights classify the official passages at least 10 points above the stage-2 held-out balanced accuracy | These weights were fitted on these passages. The stage-1 weights, or a head that did not load, would score at the held-out level or below |
| `reproduce`: the same scoring path gives the stage-1 checkpoint the scores its own run recorded (at least 97% agreement) | The scoring code and environment of this notebook are the validated ones |

The weights file itself is tied to the training run by its hash, which that run recorded
right after saving.

**Local dry run.** With stand-in files (the stage-1 weights as the `all` fit and the
pool-only scores as its held-out scores), `freeze` and the notebook's own cells ran against
a fake `/kaggle` tree. The model-scoring commands were replaced by stand-ins, because NF4
needs CUDA. The hash checks of both checkpoints, `mix`, `fitted`, `reproduce` and the
submission check ran for real from the embedded source.
