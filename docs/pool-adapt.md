# Adapting the pool-pretrained adapters to the official passages (stage 2)

**Question.** Do the [pool-pretrained adapters](pool-pretrain.md) attribute unseen official
passages better after a short adaptation to the official passages themselves?

**Answer.** Yes for the adapters; not clearly for the submitted system. The stage-2 adapters
alone score 0.6220 on the prompt folds and 0.6264 on the eight-topic split, against 0.5942
before (+2.8 and +3.2 points, both intervals above zero). Mixed with the incumbent they beat
the submitted system by +2.8 points on the eight-topic split, but by only +0.4 on the prompt
folds, where the interval includes zero. The [decision rule](#decision-rule) asked for both,
so it is not met. See [Results](#results-november-28-2026).

**Submitted anyway, on the owner's decision: 0.616 public** (59086151), +4.3 points over the
0.573 of the previous submission. See
[Submission result](#submission-result-59086151-november-29-2026-utc).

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

It completed the same day on two T4s. Results are below.

## Results (November 28, 2026)

The run completed in 3.24 hours: all 11 fits in one attempt, and no fit skipped a step. Its
output is kept in `artifacts/pool-adapt/run/`. The source it ran is byte-identical to commit
`59dc0a3`.

```sh
PYTHONPATH=src .venv/bin/python -m ntl.pool_adapt_compare --train data/raw/train.csv \
  --folds artifacts/pool-adapt/folds.csv --split prompts --runs artifacts/pool-adapt/run/pool_adapt \
  --pool-scores artifacts/pool-pretrain/session-b/pool_pretrain/official-step006380.parquet \
  --reference artifacts/styledistance-adapt/reference-prompts.json --plan artifacts/lora/plan.csv \
  --mix-recipe artifacts/pool-pretrain/mix-recipe.json --output-dir artifacts/pool-adapt/compare
# Eight-topic split: --split topics8 --reference artifacts/styledistance-adapt/reference-topics8.json
#   --plan artifacts/lora/plan-topics8.csv --groups artifacts/claude-glm/groups-topics8.csv
```

Out-of-fold balanced accuracy on all 2,699 official passages. Changes are in points against
the submitted system, by paired prompt bootstrap (150 prompts, 10,000 resamples, seed 2026):

| System | Prompt folds | Change | 95% interval | Eight-topic split | Change | 95% interval |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| Incumbent | 0.4701 | | | 0.4230 | | |
| Pool-only adapters (stage 1) | 0.5942 | | | 0.5942 | | |
| Submitted: ½ incumbent + ½ pool-only | 0.6183 | — | — | 0.6009 | — | — |
| Stage-2 adapters alone | 0.6220 | +0.37 | [−0.93, +1.74] | 0.6264 | +2.56 | [+1.22, +3.96] |
| **Candidate:** incumbent + stage-2 adapters | **0.6223** | **+0.41** | [−0.78, +1.63] | **0.6290** | **+2.81** | [+1.56, +4.11] |

### Decision

**The candidate does not meet the rule.**

| Condition | Result | Met |
| --- | --- | --- |
| 1. Prompt folds: at least +0.5 points, interval above zero | +0.41 points, interval [−0.78, +1.63] | No |
| 2. Eight-topic split: above the submitted system | +2.81 points, interval [+1.56, +4.11] | Yes |

By the rule, the candidate does not replace the submitted system. The rule was written
before these results and is not changed here.

**The two splits disagree about the submitted system, not about the candidate.** The
candidate scores about the same on both (0.622 and 0.629). The submitted system drops from
0.618 to 0.601 when whole subject areas are held out, because its incumbent half drops from
0.470 to 0.423.

### Also reported

**The adapters alone against the pool-only adapters:** +2.78 points on the prompt folds
(interval [+1.41, +4.18]) and +3.22 on the eight-topic split ([+1.89, +4.56]).

**The incumbent now adds almost nothing to the adapters:** +0.04 points on the prompt folds
([−0.70, +0.74]) and +0.26 on the eight-topic split ([−0.30, +0.82]). After stage 1 it added
+2.40.

**Epoch 2 against epoch 1:** 0.6094 → 0.6220 on the prompt folds and 0.6068 → 0.6264 on the
eight-topic split. Epoch 2 is higher in 8 of the 10 fits, equal in one and lower in one.

**Weight on the stage-2 adapters.** Four prompt folds chose ¾ and one chose ½; all five
topic folds chose ¾. On all rows:

| Weight | 0 | ¼ | ½ | ¾ | 1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prompt folds | 0.4701 | 0.5960 | 0.6227 | **0.6264** | 0.6220 |
| Eight-topic split | 0.4230 | 0.5475 | 0.6168 | **0.6290** | 0.6264 |

The ¾ column picks its weight on the rows it is scored on, as the submitted system's ½ did.
It is not the number the rule uses.

**By fold:**

| Prompt fold | 0 | 1 | 2 | 3 | 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Submitted | .617 | .611 | .630 | .606 | .628 |
| Stage-2 adapters | .620 | .606 | .670 | .597 | .617 |
| Candidate | .624 | .604 | .643 | .614 | .628 |

| Topic fold | 0 | 1 | 2 | 3 | 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Submitted | .595 | .652 | .620 | .571 | .627 |
| Stage-2 adapters | .618 | .646 | .627 | .626 | .631 |
| Candidate | .625 | .646 | .620 | .631 | .633 |

**Recall by class:**

| Class | Prompt folds: submitted | Stage-2 adapters | Candidate | Eight-topic: submitted | Candidate |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPT-5.5 | 56.7% | 58.7% | 59.3% | 57.3% | 62.7% |
| GPT-5.6 Luna | 55.3% | 61.3% | 59.3% | 52.7% | 58.7% |
| GPT-5.6 Sol | 50.7% | 51.3% | 50.7% | 50.7% | 56.0% |
| GPT-5.6 Terra | 68.7% | 60.0% | 62.0% | 62.0% | 58.0% |
| GPT-6 Astra | 84.0% | 81.3% | 83.3% | 83.3% | 84.0% |
| Gemini 3.1 Pro | 82.0% | 86.0% | 87.3% | 80.0% | 86.0% |
| Gemini 3.6 Flash | 68.7% | 69.3% | 68.7% | 68.0% | 75.3% |
| Gemini 3.7 Flash | 55.3% | 53.3% | 51.3% | 48.0% | 52.0% |
| Gemini 3.8 Flash | 65.3% | 59.3% | 60.0% | 65.3% | 62.0% |
| Claude Fable 5 | 29.5% | 32.9% | 30.9% | 33.6% | 30.9% |
| Claude Opus 4.6 | 81.3% | 78.7% | 79.3% | 78.0% | 80.0% |
| Claude Opus 4.8 | 66.7% | 64.0% | 65.3% | 64.0% | 66.7% |
| Claude Opus 5 | 83.3% | 85.3% | 85.3% | 82.7% | 82.7% |
| Claude Sonnet 5 | 69.3% | 70.7% | 71.3% | 68.0% | 68.7% |
| Qwen3.8 Max | 80.7% | 78.0% | 78.0% | 76.7% | 80.0% |
| GLM 5.3 | 26.7% | 32.7% | 33.3% | 30.7% | 34.7% |
| GLM 5.3 Flash | 35.3% | 42.0% | 39.3% | 30.0% | 40.0% |
| Kimi K3 | 53.3% | 54.7% | 55.3% | 50.7% | 54.0% |

- **On the prompt folds the candidate gains in 9 classes and loses in 7.** On the eight-topic
  split it gains in 14 and loses in 3.
- **The largest gains on the prompt folds:** GLM 5.3 (+6.6 points), Gemini 3.1 Pro (+5.3),
  GLM 5.3 Flash and GPT-5.6 Luna (+4.0 each).
- **The largest losses on both splits:** GPT-5.6 Terra (−6.7 and −4.0) and Gemini 3.8 Flash
  (−5.3 and −3.3).
- **Claude Fable 5 and the two GLMs are still the three weakest classes.** Fable stays near
  31%: +1.4 points on the prompt folds, −2.7 on the eight-topic split.
- **The candidate's predictions are more even across classes.** On the prompt folds its
  counts run from 128 to 169 per class; the submitted system's run from 115 to 184. Every
  class has 150 passages (Claude Fable 5 has 149).

**Per fit:**

| Fit | Training passages | Held out | Training seconds | Skipped steps | Epoch 1 | Epoch 2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `prompts-fold0` | 2,159 | 540 | 1,786 | 0 | 0.6056 | 0.6204 |
| `prompts-fold1` | 2,159 | 540 | 1,662 | 0 | 0.5944 | 0.6056 |
| `prompts-fold2` | 2,159 | 540 | 1,647 | 0 | 0.6315 | 0.6704 |
| `prompts-fold3` | 2,160 | 539 | 1,791 | 0 | 0.6029 | 0.5971 |
| `prompts-fold4` | 2,159 | 540 | 1,655 | 0 | 0.6130 | 0.6167 |
| `topics8-fold0` | 1,961 | 738 | 1,614 | 0 | 0.6098 | 0.6179 |
| `topics8-fold1` | 2,501 | 198 | 1,912 | 0 | 0.6465 | 0.6465 |
| `topics8-fold2` | 2,267 | 432 | 1,879 | 0 | 0.5856 | 0.6273 |
| `topics8-fold3` | 1,835 | 864 | 1,423 | 0 | 0.6146 | 0.6262 |
| `topics8-fold4` | 2,232 | 467 | 1,842 | 0 | 0.5900 | 0.6310 |
| `all` | 2,699 | 0 | 2,157 | 0 | — | — |

- **The guards behaved as in stage 1.** In every fit about 30 elements per training passage
  were held at the limit, first in the 7th block. The product inside the MLP peaked near
  35,100 and was never bounded. No NaN occurred.
- **The training objective fell from about 1.14 in epoch 1 to about 0.60 in epoch 2** in
  every fit. Held-out log loss stayed between 0.91 and 1.16 and fell in 8 of the 10 fits.
- **Weights of `all`:** `model.pt`, SHA-256 `e6cf0a84…`, equal to the hash its fit recorded.

### Reading

- **Stage 2 helps less here than in the public recipe.** Its author reports +8.6 points
  (0.483 → 0.569). Here it is +2.8, from a higher start (0.594).
- **The candidate is mostly the adapters.** The weight is ¾ and the incumbent adds a
  fraction of a point. That the adapters now hold what the incumbent knew about the official
  passages is a plausible reason; it was not tested.
- **Which split to believe is the open point.** For both submitted systems the public score
  was closer to the eight-topic estimate than to the prompt one: 0.429 against 0.423 and
  0.470 for the incumbent, 0.573 against 0.601 and 0.618 for the mix. That is two data
  points. If it holds, the candidate should gain on the leaderboard; the prompt folds alone
  do not show that it would.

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

### Built from the run (November 28, 2026)

**Prepared on request, not under the rule.** The [decision rule](#decision) is not met, so
this notebook is not the replacement the rule would name. It was built so that submitting
the candidate would be one command if the owner decided to. The owner did; see the result
below.

```sh
PYTHONPATH=src .venv/bin/python -m ntl.pool_submit freeze --train data/raw/train.csv \
  --checkpoint artifacts/pool-adapt/run/pool_adapt/all \
  --scores artifacts/pool-adapt/compare/adapted-prompts-epoch2.parquet \
  --kernel daichongwei06/name-that-llm-pool-adapt/1 \
  --comparison artifacts/pool-adapt/compare/comparison-prompts.json \
  --start-recipe artifacts/pool-pretrain/mix-recipe.json \
  --reference artifacts/styledistance-adapt/reference-prompts.json \
  --current-recipe artifacts/qwen-blend/recipe.json --specialist-recipe artifacts/claude-glm/recipe.json \
  --validation artifacts/pool-adapt/compare/comparison-prompts.json artifacts/pool-adapt/compare/comparison-topics8.json \
  --output artifacts/pool-adapt/mix-recipe.json
PYTHONPATH=src .venv/bin/python scripts/prepare_pool_submission.py --username daichongwei06 \
  --mix-recipe artifacts/pool-adapt/mix-recipe.json --start-recipe artifacts/pool-pretrain/mix-recipe.json \
  --slug name-that-llm-pool-adapt-submission --title "Name That LLM pool adapt submission" \
  --output-dir artifacts/pool_adapt_submission
kaggle kernels push -p artifacts/pool_adapt_submission    # private; version 1
```

- **Frozen weight:** ¼ incumbent + ¾ stage-2 adapters, the best weight on all rows of the
  prompt folds (0.6264; see the weight table above).
- **Limit of the `fitted` check:** 0.7220, the held-out 0.6220 plus 10 points.
- **The local dry run was repeated with the run's own files** and passed. Both checkpoints'
  hash checks ran against the real weights.

### Kaggle run (version 1, November 28, 2026)

The private notebook `daichongwei06/name-that-llm-pool-adapt-submission`, version 1,
completed on a T4 with Internet off in 43.2 minutes. Its output is kept in
`artifacts/pool_adapt_submission/run/`. Running the notebook submits nothing.

**Both checks passed** on the 4,000 rehearsal rows (2,088 distinct official passages):

| Check | Result | Limit |
| --- | ---: | ---: |
| `fitted`: balanced accuracy of the pinned weights on passages they were fitted on | 0.8562 | at least 0.7220 |
| `reproduce`: predicted class of the stage-1 checkpoint agrees with its recorded scores | 99.875% (5 rows differ) | at least 97% |
| `reproduce`: mean absolute difference in probability | 0.000017 | at most 0.02 |

- **The reproduction equals the first submission's,** to every digit shown. The scoring path
  is the one that produced the 0.573 submission.
- **The run used the frozen recipes and the source in this commit.** The mix recipe, the
  stage-1 recipe and both incumbent recipes in its output are byte-identical to the local
  ones, and so are all 20 embedded modules to `src/ntl/`.
- **The guards behaved as before.** The product inside the MLP peaked at 33,632 and was
  never bounded; the residual stream was held at the limit from the 7th block on; no NaN
  occurred.

**Time.** The hidden rerun scores about 4,000 rows; the rehearsal measured that.

| Step | Seconds |
| --- | ---: |
| `ntl.ensemble fit` (2,699 rows) | 540 |
| `ntl.claude_glm fit` | 120 |
| Incumbent on 4,000 rows | 711 |
| Stage-2 adapters on 4,000 rows (22 to load, 457 to score) | 480 |
| Steps 2 to 4 on 4,000 rows | 1,199 |
| From the first fit to the end of those steps | 1,924 |
| Stage-1 checkpoint on 4,000 rows, for `reproduce` | 480 |

The hidden rerun needs about 32 minutes against the 9-hour limit. The last row and the
`fitted` check belong to the rehearsal, which runs only on the small visible test; the scored
rerun skips it.

**The submission file is the mix.** `submission.parquet` holds the three visible test ids in
order, and its labels equal the largest entries of ¼ · incumbent + ¾ · adapters, recomputed
locally from the two saved score tables. On all three rows the mix takes the adapters' label
and differs from the incumbent's.

**The rehearsal's labels say nothing about the hidden test.** Both halves were fitted on
those passages: the mix differs from the incumbent on 259 of 4,000 rows and from the
adapters on 294.

### Submission result (59086151, November 29, 2026 UTC)

Version 1 was submitted once, on the owner's decision and outside the decision rule:

```sh
.venv/bin/kaggle competitions submit name-that-llm \
  -k daichongwei06/name-that-llm-pool-adapt-submission -v 1 -f submission.parquet \
  -m "Incumbent 1/4 + Qwen adapters 3/4 (Open Pool pretraining, then 2 epochs on the official passages)"
```

The offline columns are each system at its frozen weight, on all official rows:

| System | Prompts held out | Subject areas held out | Public leaderboard |
| --- | ---: | ---: | ---: |
| Incumbent (57721458) | 0.4701 | 0.4230 | 0.429 |
| ½ incumbent + ½ pool-only adapters (59071493) | 0.6183 | 0.6009 | 0.573 |
| ¼ incumbent + ¾ stage-2 adapters (59086151) | 0.6264 | 0.6290 | **0.616** |
| Change from 59071493, in points | +0.81 | +2.81 | **+4.3** |

- **The public gain is larger than either split gave.** The eight-topic split was the closer
  one (+2.8). The prompt folds gave +0.8 at the frozen weights and +0.4 with the weight
  cross-fitted, which is the number the rule used.
- **The rule's first condition would have kept this gain off the leaderboard.** The rule is
  left as written above. It needs revisiting before the next decision: the prompt folds
  understated a change that moved weight away from the incumbent.
- **The public score is now close to both estimates:** 1.0 point below the prompt one and
  1.3 below the eight-topic one. For the two earlier systems the prompt estimate was 4.1 and
  4.5 points too high, and the eight-topic one 0.6 too low and 2.8 too high.
- **A plausible reading, not tested:** the prompt folds overstate the incumbent. The two
  systems that were all or half incumbent fell 4 points short of their prompt estimates;
  this one is a quarter incumbent and fell 1 point short.
- **One public score is a noisy measure.** A public study of this leaderboard found that
  identical code varies by up to 0.012 between submissions.

**Position.** On the public leaderboard downloaded on November 29, 2026 (06:04 UTC), 0.616
is about 3,860th of 7,380 teams. The median team is at 0.631, 2,101 teams are at 0.70 or
above, and the top score is 0.813.
