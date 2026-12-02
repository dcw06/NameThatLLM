# A second pool-pretrained member on another backbone

**Question.** Does a second set of adapters, trained the same way as the first on a backbone
from another model family, improve the 0.645 system when it is mixed in?

**Why.** The 0.645 system's remaining errors are spread over every model family
([where it still errs](glm-likelihood.md#next-step)). Changes to the adapters have moved the
public score more than anything else: +14.4 points for pool pretraining and +4.3 for stage 2.
The scored run uses about 3.9 of its 9 hours, so a second member fits.

**Status.** Both stages are done, and the [rule](#what-is-decided-and-how) is met. With a
quarter of the adapters' share given to the second member, the 0.645 system goes from
0.6635 to **0.6739** with prompts held out (+1.04 points, 95% interval +0.22 to +1.85) and
from 0.6687 to **0.6709** with subject areas held out (+0.22, interval −0.52 to +1.00). See
the [result](#result-december-1-2026). The [submission notebook](#submission-notebook)
passed every check and was submitted on December 1, 2026 (59223283): **0.653** on the
public leaderboard, against 0.645 before. A gain of 0.8 points is within what one public
score varies by; see the [submission result](#submission-result-59223283-december-1-2026-utc).

**References:**
- the 0.645 system (59116106): 0.6635 with prompts held out, 0.6653 with subject areas held
  out;
- the first member alone, after stage 1: 0.5942; after stage 2: 0.6220.

## Backbone

**`mistralai/Mistral-7B-v0.3`**, revision `caa1feb0e54d415e2df31207e5f4e273e33509b1`
(Apache-2.0, not gated; checked on Hugging Face on November 29, 2026).

| Candidate | Why it was or was not chosen |
| --- | --- |
| **Mistral-7B-v0.3** | Another family, tokenizer and training corpus than Qwen. Its blocks have the layout the adapters and the hidden-state guards rely on, so the training code is unchanged. About 1.3 times the first member's cost. |
| Qwen3-14B-Base | Same family as the first member. About twice the cost, and its 27.5 GiB snapshot does not fit a notebook's output. Its public author reports it level with the 8B model alone. |
| Qwen2.5-7B | Same vendor and tokenizer as the first member. A public team reports no gain from adding it as a third member. |
| Llama-3.1-8B | Gated: it needs an approved account and a token. |
| OLMo-2 7B, GLM-4-9B | Other block layouts: the guards and the adapter targets would need new code. |

- **No public result for this backbone in this competition is known.** The choice rests on
  licence, cost and how little code it changes. Its size as a reader of style is what the
  run measures.
- **Mistral-7B-v0.3 has 32 blocks** of width 4096. The first 24 are kept, as for Qwen.

## Design

This section was written before any run on this backbone. Everything is as in
[stage 1 of the first member](pool-pretrain.md#design): the same 218,186 pool passages, the
same selection, adapters, head, loss, optimizer, schedule, step and guards. Three things
differ:

| Part | First member | Second member |
| --- | --- | --- |
| Backbone | Qwen3-8B-Base, first 24 of 36 blocks | Mistral-7B-v0.3, first 24 of 32 blocks |
| Trainable parameters | 29.8 M | 32.1 M (the MLP is wider: 14,336 against 12,288) |
| Opening token | None: Qwen's tokenizer adds no token | The tokenizer opens every passage with `<s>`. The model reads it; the means the head reads leave it out |

- **Why `<s>` is left out of the means.** It holds no text and is the same in every
  passage. Both backbones then pool the passage's own tokens and nothing else.
- **Passages are longer in this tokenizer:** 165.6 tokens on average against 146, and 36.1 M
  tokens in the pass against 31.9 M. One pool passage reaches the 512-token limit; no
  official passage does (longest: 442).
- **A checkpoint belongs to one backbone.** Every checkpoint records the revision of the
  snapshot it was trained on, and a run refuses a checkpoint from another.

**No official passage is trained on in stage 1.** Every official passage is scored at about
each quarter of the pass and at each stop, as for the first member.

### Cost and sessions

The owner had 11 hours of GPU time left for the week when this was planned.

| Step | Estimate |
| --- | --- |
| Probe: speed, memory and a resumed two-process run | 0.4 hours |
| Stage 1, whole pass | About 17 hours: 1.13 times the tokens and 1.13 times the block size of the first member, which took 0.22 s per passage |
| Session 1, this week | Stops 9.6 hours after its start: roughly half of the pass |
| Session 2, after the weekly reset | The rest of the pass |
| Stage 2 (two epochs on the official passages, both splits) | About 4 hours, from the first member's 3.2 |

### What is decided, and how

**Stage 1 decides nothing.** It produces the adapters that stage 2 starts from.

**The rule for the mix, fixed now, before the second member has any score:**

- **Candidate.** The 0.645 system with the adapters' share split between the two members:
  `¼ incumbent + ¾ ((1 − u) · first + u · second)`, then the GLM likelihood stage as
  submitted. `u` is taken from {0, ¼, ½, ¾, 1}; each fold takes it from the other folds'
  out-of-fold scores. Nothing else is refit.
- **Both members after stage 2,** each scored out of fold on both splits.
- **The candidate is built into a submission notebook if** it scores above the 0.645 system
  on both splits, and on at least one of them by +0.5 points or more with a 95% paired
  prompt-bootstrap interval above zero (150 prompts, 10,000 resamples, seed 2026).
- **Also reported, deciding nothing:** the second member alone, `u` by fold, recall by
  class, and how often the two members agree.

### How the rule is computed

Written on December 1, 2026, while stage 2 was running and before any of its scores was
read. The rule above left three things open; `ntl.second_member` settles them as follows.

- **"As submitted" is the GLM stage at its submitted weight, 1.0, in every fold.** The stage
  acts on the half of each fold to which the candidate's mix gives the most GLM probability.
  Its member is refit in each training fold, as in its own
  [comparison](glm-likelihood.md#results-november-28-2026). Only `u` is chosen.
- **A fold's `u` is the one with the best balanced accuracy of the whole candidate,** GLM
  stage included, on the other folds. Ties keep the smaller `u`.
- **The reference is the same computation at `u` = 0,** so candidate and reference are
  compared passage by passage. It reproduces the recorded scores of the 0.645 system
  exactly.

| Split | Reference in the rule | Quoted above | Why they differ |
| --- | ---: | ---: | --- |
| Prompts held out | 0.6635 | 0.6635 | |
| Subject areas held out | 0.6687 | 0.6653 | The 0.6653 let each fold choose its GLM weight, and one fold chose 0.5. The submission uses 1.0 everywhere |

On the subject-area split the candidate is therefore compared with 0.6687, the higher of
the two numbers.

```sh
PUBLIC=artifacts/glm-likelihood/public
PYTHONPATH=src .venv/bin/python -m ntl.second_member compare --train data/raw/train.csv \
  --folds artifacts/pool-adapt/folds.csv --split prompts \
  --reference artifacts/styledistance-adapt/reference-prompts.json \
  --first-scores artifacts/pool-adapt/compare/adapted-prompts-epoch2.parquet \
  --stage-2-comparison artifacts/pool-adapt/compare/comparison-prompts.json \
  --mix-recipe artifacts/pool-adapt/mix-recipe.json \
  --second-runs artifacts/pool-adapt2/run/pool_adapt \
  --second-start artifacts/pool-pretrain2/session-b/pool_pretrain/checkpoint-006819/progress.json \
  --glm-recipe artifacts/glm-likelihood/recipe.json \
  --glm-comparison artifacts/glm-likelihood/compare/comparison-prompts.json \
  --flash $PUBLIC/ntl-glm-prefix-ab-v1/out/flash_features.csv $PUBLIC/ntl-glm-prefix-ab-v2/out/flash_features.csv \
  --glm53 $PUBLIC/ntl-glm-prefix-ab-v1/out/glm53_features.csv $PUBLIC/ntl-glm-prefix-ab-v2/out/glm53_features.csv \
  --output-dir artifacts/pool-adapt2/compare
# Subject areas: --split topics8, reference-topics8.json, adapted-topics8-epoch2.parquet and
#   both comparison-topics8.json files.
PYTHONPATH=src .venv/bin/python -m ntl.second_member decide \
  --comparisons artifacts/pool-adapt2/compare/comparison-prompts.json \
                artifacts/pool-adapt2/compare/comparison-topics8.json \
  --output artifacts/pool-adapt2/compare/decision.json
```

The first command refuses a second member whose stage 2 used another recipe, other folds or
another pool selection than the first member's, or that did not start from the named
checkpoint.

### Commands

```sh
# The snapshot: a CPU notebook with Internet on. No GPU time.
PYTHONPATH=src .venv/bin/python scripts/prepare_pool_pretrain.py --username daichongwei06 \
  --mode model-input --backbone mistralai/Mistral-7B-v0.3 --output-dir artifacts/mistral_model_input
kaggle kernels push -p artifacts/mistral_model_input           # private; version 1
# The probe.
PYTHONPATH=src .venv/bin/python scripts/prepare_pool_pretrain.py --username daichongwei06 --mode probe \
  --backbone mistralai/Mistral-7B-v0.3 --benchmark-settings 16:on 8:on \
  --slug name-that-llm-pool-pretrain-2-probe --title "Name That LLM pool pretrain 2 probe" \
  --output-dir artifacts/pool_pretrain2_probe
kaggle kernels push -p artifacts/pool_pretrain2_probe          # private
# Session 1.
PYTHONPATH=src .venv/bin/python scripts/prepare_pool_pretrain.py --username daichongwei06 --mode train \
  --backbone mistralai/Mistral-7B-v0.3 --train-hours 9.6 \
  --slug name-that-llm-pool-pretrain-2-a --title "Name That LLM pool pretrain 2 a" \
  --micro-batch 16 --step-batches 2 --checkpoint-every 250 --eval-every 1705 \
  --output-dir artifacts/pool_pretrain2_a
kaggle kernels push -p artifacts/pool_pretrain2_a              # private; session 1
# The audited pool release: a CPU notebook with Internet on. No GPU time. Needed since the
# pool's next release of November 30, 2026 (see session 2).
PYTHONPATH=src .venv/bin/python scripts/prepare_pool_pretrain.py --username daichongwei06 \
  --mode pool-input --output-dir artifacts/pool_input_v17
kaggle kernels push -p artifacts/pool_input_v17                # private; version 2
# Session 2: continues from session 1's checkpoint.
PYTHONPATH=src .venv/bin/python scripts/prepare_pool_pretrain.py --username daichongwei06 --mode train \
  --backbone mistralai/Mistral-7B-v0.3 --train-hours 7.5 \
  --slug name-that-llm-pool-pretrain-2-b --title "Name That LLM pool pretrain 2 b" \
  --resume-kernel daichongwei06/name-that-llm-pool-pretrain-2-a/1 \
  --micro-batch 16 --step-batches 2 --checkpoint-every 250 --eval-every 1705 \
  --output-dir artifacts/pool_pretrain2_b
kaggle kernels push -p artifacts/pool_pretrain2_b              # private; session 2 is version 2
# Stage 2, after session 2: starts from session 2's last checkpoint, named by the
# progress.json downloaded from its output. Same folds file as the first member.
PYTHONPATH=src .venv/bin/python scripts/prepare_pool_adapt.py --username daichongwei06 \
  --backbone mistralai/Mistral-7B-v0.3 \
  --start-kernel daichongwei06/name-that-llm-pool-pretrain-2-b/2 \
  --start-progress artifacts/pool-pretrain2/session-b/pool_pretrain/checkpoint-006819/progress.json \
  --slug name-that-llm-pool-adapt-2 --title "Name That LLM pool adapt 2" \
  --limit-hours 5.5 --output-dir artifacts/pool_adapt2_run
kaggle kernels push -p artifacts/pool_adapt2_run               # private; version 1
```

The stage-2 builder takes the second backbone since November 30, 2026. A dry run against
session 1's `checkpoint-004100` produced a notebook that attaches the Mistral snapshot and
pins that checkpoint by the SHA-256 of its weights; it was not pushed. A local test fits a
four-block Mistral through both stages.

## Probe (Kaggle T4 x2, November 29, 2026)

The private notebook `daichongwei06/name-that-llm-pool-pretrain-2-probe` (version 1) ran
21 minutes with Internet off. The snapshot it attached came from
`daichongwei06/name-that-llm-mistral-model-input` (version 1): 13 files, 14.5 GB, three
weight shards.

**Speed and memory on one T4,** ten training steps per setting, then one micro-batch of the
longest sampled passages (452 tokens):

| Micro-batch | Gradient checkpointing | Tokens per second | Peak memory | Peak, longest batch |
| ---: | --- | ---: | ---: | ---: |
| 16 | on | 345 | 8.3 GiB | 8.7 GiB |
| 8 | on | 279 | 5.7 GiB | 5.9 GiB |

**Two T4s training one model** (12 optimizer steps of 32 passages, resumed after step 6):

| Check | Result |
| --- | --- |
| Both processes, first stretch and resumed stretch | Finished cleanly, at step 12 |
| Trainable parameters | 32,112,658 |
| Opening token left out of the means | Token 1 (`<s>`) |
| Largest hidden-state magnitude | 246 at a block's output, 911 inside an MLP; the guards act at 64,000 |
| Bounded elements, NaNs, skipped steps | 0, 0, 0 |
| Log loss on 96 official passages | 3.04 after 3 steps, 2.94 after 12 (chance: 2.89) |

- **Micro-batch 16 fits:** about 6 GiB of the T4's 14.6 GiB stay free on the longest sampled
  batch. The pass's longest passage has 512 tokens.
- **A token costs 1.16 times what it costs on Qwen** (345 tokens per second against 400).
  With 1.13 times the tokens, the pass needs about 29 GPU-hours, or about 17 hours on two
  T4s at the first member's overhead. That is the estimate made before the probe.
- **The hidden states stay small.** The first member needed the guards within its first
  thousand steps; here the largest value is under 2% of the limit. Twelve steps do not show
  what a long pass does.

## Run: session 1 (November 29–30, 2026)

The private notebook `daichongwei06/name-that-llm-pool-pretrain-2-a` (version 1) trained
from step 0 and stopped at its limit, 9.6 hours after its start. The notebook ran 9.69
hours in all. Its outputs, without the checkpoint's weights, are in
`artifacts/pool-pretrain2/session-a/`.

| Measure | Session 1 |
| --- | --- |
| Steps done | 4,100 of 6,819 (60.1%); 131,200 pool passages seen |
| Learning rate at the stop | 37.5% of its peak |
| Training time | 9.33 hours; 0.255 s per passage with both GPUs (median). The first member took 0.22 |
| Training loss | 2.74 over the first 100 steps, 1.19 over the last 100 |
| Skipped steps (non-finite gradients) | 3: two by step 160 and one near step 1,540. A run stops itself above 2% of its steps |
| Largest hidden-state magnitude | 307 at a block's output, 1,134 inside an MLP; the guards act at 64,000 |
| Bounded elements, NaNs | 0, 0 |
| Peak memory | 8.2 GiB |

**Official passages, none of them trained on** (all 2,699, scored at each point; the
balanced accuracy and log loss were recomputed from the saved tables and match):

| Step | Share of the pass | Second member | Log loss | First member | Log loss |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,705 | 25% | 0.4435 | 1.721 | 0.4432 | 1.650 |
| 3,410 | 50% | 0.5115 | 1.340 | 0.5460 | 1.248 |
| 4,100 | 60% | **0.5353** | 1.310 | not scored at this step | |

- **Level at a quarter of the pass, 3.5 points behind at half.** The first member went on to
  0.5746 at three quarters and 0.5942 at its stop.
- **Recall by class is not settled.** GPT-5.6 Terra's recall is 0.55 at step 3,410 and 0.22
  at step 4,100.
- **The hidden states stay far from the limit.** The first member's overflowed float16
  within its first 750 steps, which is why the guards exist. This backbone's largest value is
  under 2% of the limit after 4,100 steps.

### Do the two members err differently?

This decides nothing. The second member is unfinished here, and the numbers below are
computed on all 2,699 official passages without folds or an interval. The two members'
probabilities are averaged with weight `u` on the second, and nothing else is in the mix.
[Session 2](#the-two-members-after-stage-1) has the same table for the finished pass.

| First member at | Second member at | Same top label | Only first right | Only second right | `u` = 0 | ¼ | ½ | ¾ | 1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,705 | 1,705 | 52.6% | 13.4% | 13.4% | 0.4432 | 0.4591 | 0.4628 | 0.4557 | 0.4435 |
| 3,410 | 3,410 | 58.1% | 14.7% | 11.3% | 0.5460 | 0.5578 | 0.5615 | 0.5412 | 0.5115 |
| 6,380 (its stop) | 4,100 | 61.0% | 15.5% | 9.6% | 0.5942 | 0.5987 | 0.5812 | 0.5623 | 0.5353 |

- **At the same point of training, the equal mix is 1.6 to 2.0 points above the better
  member.** The two disagree on about four passages in ten.
- **Against the first member's finished adapters, the 60%-trained second member adds 0.45
  points at `u` = ¼ and costs 1.3 at ½.** A difference of 0.45 without an interval is not
  evidence of a gain.

## Run: session 2 (December 1, 2026)

The owner's GPU quota grew by 15 hours on November 30, 2026, so the rest runs in the same
week.

**The first launch stopped itself after 7.5 minutes** (version 1, 03:57 UTC). The Open Pool
had a new release the day before, and Kaggle attaches only a dataset's latest version. The
notebook found a pool file with another hash and refused it, as it is built to. No step was
trained, and about 0.13 GPU hours were used.

**The audited release is now kept as a notebook's output:**
- **`daichongwei06/name-that-llm-open-pool-v17-input`** (version 2; CPU, Internet on)
  downloads the release, checks its SHA-256 and saves the file. Training notebooks attach
  this output and no longer the dataset.
- **Kaggle numbers the releases differently from the dataset's card.** The audited file, v17
  on the card, is version 19 in Kaggle's numbering. Kaggle's version 17 is an older, smaller
  file. Both were checked by hash.
- **Two other ways were tried and do not work.** A version number after the dataset's name in
  `kernel-metadata.json` is ignored: a check notebook that asked for one got the latest
  file. `kagglehub` refuses to attach a dataset version in a notebook run from the API.

**The second launch** (version 2, 04:14 UTC) attaches that output. It continues from
session 1's `checkpoint-004100`: 2,719 steps, about 6.5 hours at session 1's pace, with all
official passages scored at step 5,115 and at the end.

**Its training limit was 7.5 hours, not the usual 11.4,** so that a slow run would stop with
a checkpoint and leave enough of the quota for stage 2. The limit was not reached.

### Result

The notebook finished the pass and ran 5.99 hours in all. Its outputs, without the
checkpoints' weights, are in `artifacts/pool-pretrain2/session-b/`.

| Measure | Session 2 | Whole pass |
| --- | --- | --- |
| Steps | 4,100 to 6,819 | 6,819; every selected pool passage seen once |
| Training time | 5.66 hours; 0.236 s per passage (median) | 14.99 hours. The estimate was about 17 |
| Training loss | 1.20 over the first 100 steps, 1.01 over the last 100 | 2.74 at the start |
| Skipped steps (non-finite gradients) | 1, near step 4,270 | 4 of 6,819 |
| Largest hidden-state magnitude | 310 at a block's output, 1,145 inside an MLP | The guards act at 64,000 |
| Bounded elements, NaNs | 0, 0 | 0, 0 |
| Peak memory | 8.2 GiB | 8.2 GiB |

- **The resume is continuous.** The first 100 steps after the resume have a training loss of
  1.20, against 1.19 for the last 100 of session 1, and the learning rate continues its
  schedule from 37% of its peak to zero.
- **The final checkpoint is `checkpoint-006819`.** Its weights have the SHA-256
  `86ab257197dca42cb29ea8c41a7db14d4b3aada86dde29566001d9bebe9744b7`, which stage 2 checks
  before it starts.

**Official passages over the pass** (all 2,699, none trained on; session 2's two scores were
recomputed from the saved tables and match):

| Step | Share of the pass | Second member | Log loss | First member | Log loss |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,705 | 25% | 0.4435 | 1.721 | 0.4432 | 1.650 |
| 3,410 | 50% | 0.5115 | 1.340 | 0.5460 | 1.248 |
| 5,115 | 75% | 0.5587 | 1.195 | 0.5746 | 1.126 |
| 6,380 | 94% | not scored at this step | | 0.5942 (its stop) | 1.088 |
| 6,819 | 100% | **0.5950** | 1.097 | not trained this far | |

- **The second member ends level with the first: 0.5950 against 0.5942.** The first stopped
  439 steps earlier, so the two are not compared at the same point. At three quarters of the
  pass the second was 1.6 points behind.
- **Its log loss is slightly worse** (1.097 against 1.088).
- **Recall by class still moves between scorings.** Gemini 3.6 Flash is at 0.34 at step
  5,115 and 0.67 at the end.

### The two members after stage 1

This decides nothing: no folds, no interval, and stage 2 changes both members. It is the
table of [session 1](#do-the-two-members-err-differently) for the later points.

| First member at | Second member at | Same top label | Only first right | Only second right | `u` = 0 | ¼ | ½ | ¾ | 1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5,115 | 5,115 | 66.9% | 11.7% | 10.1% | 0.5746 | 0.5828 | 0.5905 | 0.5724 | 0.5587 |
| 6,380 (its stop) | 6,819 (its end) | 72.6% | 8.9% | 9.0% | 0.5942 | 0.6064 | 0.6079 | 0.6094 | 0.5950 |

- **The finished members disagree on 27% of the passages,** and each is right alone about as
  often as the other (8.9% and 9.0%).
- **Any mix of the two is 1.1 to 1.4 points above the better member.** The 0.645 system adds
  the incumbent and the GLM stage to the first member, so this is not the gain to expect
  there.
- **Largest differences in recall, second minus first:** GLM 5.3 +0.09 (0.28 against 0.19),
  GPT-5.6 Luna +0.06, Gemini 3.7 Flash −0.10, GPT-5.6 Terra −0.09. Each class has about
  150 passages.

## Stage 2 (December 1, 2026)

The private notebook `daichongwei06/name-that-llm-pool-adapt-2` (version 1) runs the
[first member's stage 2](pool-adapt.md#design) on this backbone: two epochs on the official
passages, 11 fits (five folds of each split and one on all passages), each starting from
`checkpoint-006819`. It was pushed at 10:18 UTC, waited about an hour in Kaggle's queue, and
then ran 4.28 hours with Internet off. Its outputs are in `artifacts/pool-adapt2/run/`.

| Measure | Second member | First member |
| --- | --- | --- |
| Fits finished | 11 of 11, in one attempt | 11 of 11, in one attempt |
| Time per fold fit | 32 to 43 minutes | 24 to 32 minutes |
| Skipped steps per fit (non-finite gradients) | 1 or 2 | 0 |
| Hidden-state elements bounded by the guards, per fold fit | 0 | 111,000 to 152,000 |
| Training loss, first and second epoch | about 1.25, then 0.38 | about 1.13, then 0.60 |

- **Its fits were to stop 5.5 hours after the start,** not the usual 10.5, to protect the
  GPU quota. They needed 4.28.
- **The second member fits the training passages more closely** (0.38 against 0.60 in the
  second epoch) and scores lower on held-out ones (below).

## Result (December 1, 2026)

Out-of-fold balanced accuracy on all 2,699 official passages, from `ntl.second_member`
([how the rule is computed](#how-the-rule-is-computed)). Changes are in points, by paired
prompt bootstrap (150 prompts, 10,000 resamples, seed 2026):

| System | Prompts held out | Subject areas held out |
| --- | ---: | ---: |
| First member alone | 0.6220 | 0.6264 |
| Second member alone, after one epoch | 0.5724 | 0.5786 |
| Second member alone, after two epochs | 0.6124 | 0.6064 |
| Equal mix of the two members | 0.6353 | 0.6316 |
| Reference: the 0.645 system (`u` = 0) | 0.6635 | 0.6687 |
| **Candidate** (`u` from the other folds) | **0.6739** | **0.6709** |
| Change | **+1.04** | +0.22 |
| 95% interval | +0.22 to +1.85 | −0.52 to +1.00 |
| `u` by fold | ¼ in all five | ¼ in all five |
| Labels that became right, became wrong | 84, 56 | 56, 50 |

| Condition of the rule | Result |
| --- | --- |
| Above the 0.645 system on both splits | Yes: +1.04 and +0.22 |
| On one split by +0.5 or more, with the interval above zero | Yes, with prompts held out: +1.04, interval from +0.22 |
| **The rule** | **Met** |

- **The gain is clear on one split only.** With subject areas held out it is +0.22 and its
  interval includes zero. The rule asks for a clear gain on one split and no loss on the
  other.
- **Alone, the second member is behind the first:** by 0.96 points with prompts held out
  (interval −2.78 to +0.82) and by 2.00 with subject areas held out (−3.52 to −0.51).
- **The two give the same top label on 72% and 71% of the passages.** Each is right alone
  on about one passage in ten.

**The candidate at each `u`, on all rows** (not out of fold; the folds' choices above
decide):

| Split | `u` = 0 | ¼ | ½ | ¾ | 1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prompts held out | 0.6635 | **0.6739** | 0.6720 | 0.6672 | 0.6531 |
| Subject areas held out | 0.6687 | **0.6709** | 0.6624 | 0.6516 | 0.6457 |

- **A quarter is the best share on both splits.** Half is still above the reference with
  prompts held out and below it with subject areas held out.

**By fold** (reference, then candidate):

| Split | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prompts held out | 0.6574, 0.6574 | 0.6481, 0.6667 | 0.7000, 0.7019 | 0.6359, 0.6656 | 0.6759, 0.6778 |
| Subject areas held out | 0.6707, 0.6694 | 0.6768, 0.7020 | 0.6435, 0.6574 | 0.6678, 0.6644 | 0.6866, 0.6844 |

- **With prompts held out no fold loses.** With subject areas held out two folds gain and
  three lose 0.1 to 0.3 points.

**Recall by class, prompts held out.** No class moves by more than 4 points:

| Largest gains | Change | Largest losses | Change |
| --- | ---: | --- | ---: |
| GPT-5.6 Luna | +3.3 (0.593 to 0.627) | Gemini 3.7 Flash | −4.0 (0.520 to 0.480) |
| Gemini 3.6 Flash | +3.3 (0.693 to 0.727) | GPT-5.6 Sol | −2.7 (0.527 to 0.500) |
| Gemini 3.8 Flash | +3.3 (0.607 to 0.640) | | |

- **The other 13 classes move by 0 to +2.7 points.** The two GLM classes, which the GLM
  stage decides, move by +0.7 each.
- **Gemini 3.7 Flash is where the second member is furthest behind the first:** 0.400
  alone, against 0.533.

## Submission notebook

The rule is met, so the candidate is built into a notebook. The notebook is the 0.645
system's ([glm-likelihood.md](glm-likelihood.md#submission-notebook-private-run-november-29-2026)) with one change: the
adapters' probabilities are `¾ first + ¼ second` instead of the first member's alone. The
incumbent, the mix weight (¾) and the GLM stage are the same frozen recipes.

| Part | Where it comes from |
| --- | --- |
| The second member's share, `u` = ¼ | Best on all rows with prompts held out (0.6739), the split that also chose the mix weight and the GLM weight. Every fold of both splits chose it too |
| Its weights | The `all` fit of `daichongwei06/name-that-llm-pool-adapt-2/1`, SHA-256 `df3c06b3…911a` |
| Its backbone | The Mistral-7B-v0.3 snapshot of `daichongwei06/name-that-llm-mistral-model-input/1` |
| The pair recipe | `artifacts/pool-adapt2/pair-recipe.json`. It names the mix recipe and the GLM recipe it was frozen for, and the builder refuses any other |

**Checks in the visible run.** Each stops the notebook, so a failed run cannot be submitted.
The first two are the first member's, unchanged; the last two repeat them for the second
member on its backbone:

| Check | Limit |
| --- | --- |
| The first member's fit knows the official passages | Balanced accuracy at least 0.7220 on 4,000 copies |
| The scoring path reproduces the first member's stage-1 scores | Same top label on at least 97% |
| The second member's fit knows the official passages | At least 0.7124: its held-out 0.6124 plus 10 points |
| The scoring path reproduces the second member's stage-1 scores (`checkpoint-006819`) | Same top label on at least 97% |
| The GLM stage's features reproduce the member's recorded probabilities | As before |

- **Two attached notebooks now hold a fit called `all`.** A checkpoint is therefore chosen
  among the attached ones of its name by the SHA-256 of its weights.
- **The weights were hashed on this machine, not loaded.** Both hashes equal the ones the
  training runs recorded.

```sh
PYTHONPATH=src .venv/bin/python -m ntl.pair_submit freeze --train data/raw/train.csv \
  --checkpoint artifacts/pool-adapt2/run/pool_adapt/all --kernel daichongwei06/name-that-llm-pool-adapt-2/1 \
  --start artifacts/pool-pretrain2/session-b/pool_pretrain/checkpoint-006819 \
  --start-kernel daichongwei06/name-that-llm-pool-pretrain-2-b/2 \
  --start-scores artifacts/pool-pretrain2/session-b/pool_pretrain/official-step006819.parquet \
  --comparison artifacts/pool-adapt2/compare/comparison-prompts.json \
  --decision artifacts/pool-adapt2/compare/decision.json \
  --mix-recipe artifacts/pool-adapt/mix-recipe.json --glm-recipe artifacts/glm-likelihood/recipe.json \
  --output artifacts/pool-adapt2/pair-recipe.json
PYTHONPATH=src .venv/bin/python scripts/prepare_pool_submission.py --username daichongwei06 \
  --mix-recipe artifacts/pool-adapt/mix-recipe.json --start-recipe artifacts/pool-pretrain/mix-recipe.json \
  --glm-recipe artifacts/glm-likelihood/recipe.json \
  --glm-payload artifacts/glm-likelihood/public/v1-payload.tar.gz \
  --glm-costs artifacts/glm-likelihood/costs.json \
  --pair-recipe artifacts/pool-adapt2/pair-recipe.json \
  --slug name-that-llm-two-member-submission --title "Name That LLM two member submission" \
  --output-dir artifacts/two_member_submission
kaggle kernels push -p artifacts/two_member_submission           # private; version 1
```

**Local dry run.** The notebook's own cells ran against a fake `/kaggle` tree that links the
real weight files and recipes. The model-scoring commands were replaced by stand-ins,
because NF4 needs CUDA, and so was the GLM binary. The hash checks of all four checkpoints,
the combination of the two members, the mix, both members' checks, the GLM stage and the
submission check ran for real from the embedded source, and passed.

### Private run (December 1, 2026)

**Version 1 stopped after three minutes** (pushed 15:54 UTC), in the GLM stage's setup:
"Expected 6 flash segments; found 0". The three datasets that held the GLM segments had
been withdrawn by their owner the day before. The second member's inputs were all found
and verified before the stop. The GLM stage now reads the original uploads; see the
[note in its source list](glm-likelihood.md#source).

**Version 2** (pushed 16:05 UTC) waited 2 hours 10 minutes in Kaggle's queue and then ran
160 minutes on a T4 with Internet off. Its output is in
`artifacts/two_member_submission/run/`. All six embedded recipes equal the frozen files.

| Check | Result |
| --- | --- |
| The first member's fit knows the official passages (4,000 copies) | Balanced accuracy 0.8562, limit 0.7220. The 0.645 notebook measured the same 0.8562 |
| The scoring path reproduces the first member's stage-1 scores | Same top label on 99.875%, limit 97% |
| The second member's fit knows the official passages | **0.9458**, limit 0.7124 |
| The scoring path reproduces the second member's stage-1 scores | Same top label on **100%**; mean difference 0.00001 |
| GLM stage on the rehearsal | 400 passages scored under both models (223 distinct) |
| Guard: the GLM member's top label agrees with the recorded one | 91.5%, limit 70%. With the withdrawn copies: 91.3% |
| Guard: mean difference in the GLM member's probabilities | 0.0070, limit 0.02. With the withdrawn copies: 0.0070 |
| GLM segment files read | 25, from the three original datasets; every size equals the public listing (117.6 and 278.1 GB) |
| `submission.parquet` | 3 rows, the test's ids in order, valid labels |

- **The original segment datasets give the features the withdrawn copies gave.** Both
  guards land where they did in the 0.645 notebook's run.
- **On the rehearsal the two members name the same class on 86.7% of the copies,** and the
  combined adapters differ from the first member alone on 257 of 4,000. Both were fitted
  on these passages, so this says nothing about new text.
- **The hidden-state guards never act on the second backbone** (largest value 307), and
  bound about 127,000 elements on the first, as in its own runs.
- **The rehearsal is not an estimate of the score.** Every part of the system was fitted
  on the passages it scores.

**Time.** The second member scores 4,000 passages in 608 seconds and loads in 45; the first
needs 490 and 23.

| Part of a scored rerun on about 4,000 passages | Seconds |
| --- | ---: |
| Setup and fitting the incumbent | about 870 |
| Incumbent, both members and the mix on the test (as measured on the rehearsal) | about 2,040 |
| GLM stage on 2,000 passages | about 11,400 |
| **Total** | **about 14,300 (4.0 hours of the 9 allowed)** |

**Not established:**
- **Why the segment copies were withdrawn.** If a ruling of the host on these model
  weights was the reason, it would concern every submission with a GLM stage, the 0.645
  one included. Discussion 752084 has still not been read directly for this project.
- **That the gain carries to the leaderboard.** Offline it is +1.04 points on one split
  and +0.22 on the other. A public study found that identical code varies by up to 1.2
  points between submissions, so one public score cannot confirm a gain of this size.

### Submission result (59223283, December 1, 2026 UTC)

Version 2 was submitted once, by the owner, at 21:00 UTC:

```sh
.venv/bin/kaggle competitions submit name-that-llm \
  -k daichongwei06/name-that-llm-two-member-submission -v 2 -f submission.parquet \
  -m "0.645 system with a second adapter member on Mistral-7B-v0.3 at a quarter of the adapters' share"
```

| System | Prompts held out | Subject areas held out | Public leaderboard |
| --- | ---: | ---: | ---: |
| The 0.645 system (59116106) | 0.6635 | 0.6687 | 0.645 |
| With the second member at a quarter of the adapters' share (59223283) | 0.6739 | 0.6709 | **0.653** |
| Change, in points | +1.04 | +0.22 | **+0.8** |

- **The public gain lies between the two offline gains.**
- **One public score does not establish it.** A public study of this leaderboard found that
  identical code varies by up to 1.2 points between submissions, and the gain is 0.8. The
  evidence that the second member helps is the offline comparison with prompts held out
  (interval +0.22 to +1.85), together with a public score that moved the same way.
- **The public score is 2.1 and 1.8 points below the two offline estimates.** For the 0.645
  system the gaps were 1.8 and 2.4.
- **The score says the GLM stage ran in the scored rerun,** on the original segment
  datasets. The rerun leaves no log, and the system scored 0.616 without the stage.
- **Cost:** about 23 GPU hours of Kaggle quota for the second member: 15.7 for stage 1,
  4.3 for stage 2, 2.7 for the notebook's private run, and 0.6 for the probe and two
  launches that stopped early.
