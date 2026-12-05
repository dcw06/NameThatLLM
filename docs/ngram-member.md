# A linear n-gram member trained on the Open Pool

**Question.** Does the 0.662 system improve when a linear model on word and character
n-grams, trained on the Open Pool and the official passages, is added to its mix?

**Why.**
- **The system's only n-gram model is weak.** The incumbent's CPU classifier is trained on
  the 2,699 official passages alone and scores 0.360 by itself. It still carries about a
  fifth of the probability mix.
- **Public stacks keep an n-gram model trained on the pool.** The repository
  `goldentom42/name-that-llm` reports a linear SVM on four TF-IDF views at 0.519 alone
  (prompts held out), worth about +1.0 point in a three-member blend and given a quarter
  to a half of the weight in larger ones.
- **This repo has not tried it.** The [external-data test](external-data.md) of October
  used another, small dataset (7,753 passages of 10 labels).
- **It needs no GPU.** Every fit runs on this machine's CPU.

**A warning from the same public notes.** Their n-gram model lost 7.5 points from its
validation with prompts held out to the leaderboard (0.519 to 0.444). Their LLM members
lose 2 to 3. An offline gain from this member may therefore carry over less than the
adapters' did. The split with subject areas held out is the harsher of this repo's two.

**Status.** Designed on December 5, 2026, before any fit.

**References** (the 0.662 system, [prompt-mates.md](prompt-mates.md)):
- without its head on pairs of test passages: 0.6739 with prompts held out, 0.6709 with
  subject areas held out;
- with the head, when every passage has a mate (scenario A, sets of seed 2028): 0.6852 and
  0.6806.

## Design

**Training passages.**
- **Open Pool:** the audited selection the adapters were pretrained on (218,186 passages),
  with at most 10,000 passages per label, drawn with seed 2026: 166,952 passages. The cap
  keeps the fit inside this machine's memory.
- **Official passages:** those of the training folds. A held-out fold's passages get weight
  zero in its fit, so every fit reads one matrix. A zero-weight passage adds nothing to the
  loss; it still takes one shrinking step of the solver, 540 steps among 170,000.

**Four TF-IDF views of a passage,** after the public recipe. The vocabularies are fit on
the pool passages only, with sublinear term frequency, and a term must occur in three
passages:

| View | What it counts |
| --- | --- |
| Characters | 2- to 4-grams inside word boundaries, case kept |
| Words | Words and punctuation marks, alone and in pairs, case kept |
| Shapes | Character 1- to 4-grams of the passage with every capitalised word written `X`, every lower-case run `x` and every number `9` |
| Function words | 1- to 3-grams of the passage with every word that is not a function word written `_`; punctuation marks stay |

**Model.** One-vs-rest logistic regression by stochastic gradient descent on the four
views side by side.

| Part | Value | Why |
| --- | --- | --- |
| Solver | `SGDClassifier`, log loss, L2 penalty, exactly 30 passes, seed 2026 | The public recipe's SVM solver copies the matrix and needs about 9 GB here |
| Stopping rule | None | scikit-learn's reads the loss of every passage, also of one with weight zero, so a held-out passage's label could decide when a fit stops. A test showed that it does |
| Weights | Pool passages: every label the same total, mean 0.5. Official passages: 1.0 | The public recipe's, without its per-passage match weights, which the adapters did not use either |
| `alpha` | 0.0001 or 0.00001, chosen by fold | No public value exists for this solver |

**How it enters the system.** The member's scores (its decision values, one per label),
times a weight `t`, are added to the log of the system's mix
(`¼ incumbent + ¾ (¾ first + ¼ second)`), and the result is renormalised. The head on
pairs and the GLM likelihood stage follow as submitted.

**Chosen by fold:** `alpha` and `t` from {0.1, 0.2, 0.3, 0.5, 0.75, 1}. Each fold takes
the pair that gives the candidate without the head the best balanced accuracy on the other
folds' passages. Ties keep the smaller `t`, then the larger `alpha`. At `t` = 0 the
candidate is the reference.

- **Why `t` stops at 1.** The member's scores are log-odds, on the scale of the system's
  log-probabilities. At `t` = 1 a member that names about half of the passages would have
  as much say as the whole system.

**Nothing else is refit.** The reference is the same computation at `t` = 0, and it must
reproduce the recorded 0.6739 and 0.6709.

## What is decided, and how

**The rule for building the member into a submission notebook, fixed now:**

1. **Without the head,** the candidate is above the reference on both splits, and on at
   least one by +0.5 points or more with a 95% paired prompt-bootstrap interval above zero
   (150 prompts, 10,000 resamples, seed 2026).
2. **With the head,** on the simulated sets of scenario A that chose the head (seed 2028,
   mates kept at the margin, the frozen head's setting), the candidate is above the
   reference with the head on both splits. Each fold keeps the `alpha` and `t` of point 1.

**If the rule is met,** the notebook uses the `alpha` and `t` that are best on all rows
with prompts held out. Its private run costs about 4 GPU hours, so the owner decides when.

**Also reported, deciding nothing:** the member alone, how often it agrees with the
system, the candidate at every setting on all rows, recall by class, and the comparison
with the head in scenario C.

## Commands

```sh
N=artifacts/ngram-member
PYTHONPATH=src .venv/bin/python -m ntl.ngram_member prepare --train data/raw/train.csv \
  --pool data/external/name-that-llm-open-pool/ntl_open_pool.parquet \
  --selection artifacts/pool-pretrain/selection.json --excluded-ids artifacts/pool-pretrain/excluded_ids.json \
  --output-dir $N
PYTHONPATH=src .venv/bin/python -m ntl.ngram_member fit --train data/raw/train.csv --dir $N \
  --folds artifacts/pool-adapt/folds.csv
# One split: the arguments of `ntl.prompt_mates ceiling` with --member-features and
# --member-recorded (docs/prompt-mates.md), and
M=artifacts/prompt-mates
PYTHONPATH=src .venv/bin/python -m ntl.ngram_member compare ... --dir $N \
  --head-recipe $M/head-recipe.json --distractors $M/distractors.csv \
  --mates $M/members/mates-A.npz $M/members/mates-C.npz --output-dir $N
PYTHONPATH=src .venv/bin/python -m ntl.ngram_member decide \
  --comparisons $N/comparison-prompts.json $N/comparison-topics8.json --output $N/decision.json
```

## Prepared (December 5, 2026)

No model is fit in this step, and no score exists yet.

| Part | Result |
| --- | --- |
| Pool passages after the cap | 166,952 |
| Features | 1,256,066: 138,062 character n-grams, 997,435 words and word pairs, 14,592 shapes, 105,977 function-word n-grams |
| Stored values | 257 million: 1,517 per passage |
| Time and memory | 2 minutes; the saved matrix is 3.1 GB |
| One pass of the solver over all passages, six threads | 2.6 seconds, so a fit takes about 80 seconds |
