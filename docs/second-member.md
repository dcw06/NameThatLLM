# A second pool-pretrained member on another backbone

**Question.** Does a second set of adapters, trained the same way as the first on a backbone
from another model family, improve the 0.645 system when it is mixed in?

**Why.** The 0.645 system's remaining errors are spread over every model family
([where it still errs](glm-likelihood.md#next-step)). Changes to the adapters have moved the
public score more than anything else: +14.4 points for pool pretraining and +4.3 for stage 2.
The scored run uses about 3.9 of its 9 hours, so a second member fits.

**Status.** The probe passed and session 1 of stage 1 is running (launched November 29,
2026, 23:02 UTC). Stage 1 has not produced a score yet.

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
```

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

## Run: session 1 (launched November 29, 2026)

The private notebook `daichongwei06/name-that-llm-pool-pretrain-2-a` (version 1) trains
from step 0 of 6,819 and stops 9.6 hours after its start. All official passages are scored
at steps 1,705 and 3,410, if it reaches them, and at the stop. At about 0.28 s per passage
it should stop near step 3,700, a little over half of the pass.
