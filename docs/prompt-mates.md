# A head that reads a passage against another passage of the same prompt

**Question.** Does the 0.653 system improve when a passage that shares its prompt with
another test passage is also scored by a head that reads the difference between the two
passages' features?

**Why.**
- **Every part of the 0.653 system scores a passage on its own.** In the official passages
  each of the 150 prompts was answered by every model once (one prompt has 17 passages). The
  test file holds ids and text only, and passages of one prompt can be found in it by their
  text.
- **The difference of two passages of one prompt removes what the prompt put into both.**
  What is left is closer to how each model writes.
- **Public work reports a gain from it:**
  - The public 0.730 notebook groups the test passages by text similarity (at most 18 to a
    group), centres each reader's features inside a group, and adds a second head's scores
    for passages in groups of 2 to 18.
  - The repository `goldentom42/name-that-llm` measured a head on pair differences on its
    own stack: +1.4 to +1.8 points offline with two passages per prompt, +1.1 on the public
    leaderboard (0.613 to 0.624), and +0.9 offline after its GLM stage.
  - Its notes also say the host allows using relationships between test passages. That
    ruling has not been read directly for this project.
- **It costs no training on a GPU.** The head reads the frozen Qwen3-8B-Base features that
  the submission already computes for every official and test passage.

**Status.** Submitted on December 5, 2026 (59373234): **0.662** on the public
leaderboard, against 0.653 before. A gain of 0.9 points is within what one public score
varies by; see the [submission result](#submission-result-59373234-december-5-2026-utc).
- **Which head:** the one that reads the two pool-pretrained members' features, with a
  mate kept only when it is clearly the nearest text. [Step 4](#step-4-result-december-2-2026)
  chose it over the head on frozen features.
- **What it adds offline, by how many test passages have a mate** (prompts held out, then
  subject areas held out): +1.13 and +0.98 points when all do, +0.26 and +0.35 when 44% do,
  +0.04 and +0.20 when 22% do. How many do in the test is not known.
- **The notebook** `daichongwei06/name-that-llm-mates-submission` (version 2) ran 3.75
  hours. See its [private run](#private-run-december-4-2026-utc). A scored rerun is
  estimated at 4.9 of the 9 hours.
- **Earlier steps:** with a true mate for every passage the frozen-feature head adds +1.11
  and +0.88 points ([step 1](#step-1-result-december-1-2026)). With every mate that text
  finds, it loses 0.30 and 0.60 points when few passages have one, and its rule is not met
  ([step 2](#step-2-result-december-2-2026)). Kept at a margin, on new sets, it meets the
  rule ([step 3](#step-3-result-december-2-2026)).

**Reference:** the 0.653 system (59223283): 0.6739 with prompts held out, 0.6709 with
subject areas held out.

## What is not known

**How many test passages share a prompt with another one, and in groups of what size.**
The public notebook above handles groups of 2 to 18. The other repository's notes quote a
forum comment that scores at two passages per prompt track the leaderboard, and their own
leaderboard gain matched their simulations at two per prompt or fewer. The experiment
therefore scores pairs, and step 2 varies how many passages have a mate.

## Design

**Features.** For each passage, the mean token state after blocks 7 and 22 of the frozen
Qwen3-8B-Base (8,192 values), as saved by the [frozen blend](qwen-blend.md). No model is
run for this experiment.

**The head of a fold** is fit on the other folds' passages:

1. Each feature is centred on its prompt's mean and divided by its standard deviation.
2. The first 256 principal directions are kept.
3. The training examples are the differences between two passages of one prompt, in both
   orders (306 for a prompt of 18), each direction scaled to unit variance. The label is
   the first passage's model.
4. A logistic regression over the 18 models is fit on them.

**Scoring a passage that has a mate.** The difference with its mate goes through the same
steps. The head's log-probabilities, times a weight, are added to the log of the system's
mix (`¼ incumbent + ¾ (¾ first + ¼ second)`), and the result is renormalised. The GLM
likelihood stage then runs as submitted: it selects the half of each fold with the most
GLM probability in the new scores and adds its member there. A passage without a mate
keeps the system's scores.

**Settings chosen by fold:** the head's weight from {0, ¼, ½, ¾, 1, 1.5} and the
regression's `C` from {0.0001, 0.001, 0.01, 0.1}. Each fold takes the pair that gives the
whole candidate the best balanced accuracy on the other folds' passages. Ties keep the
smaller weight, then the smaller `C`. At weight 0 the candidate is the reference.

**Nothing else is refit.** The reference is the same computation at weight 0, and it must
reproduce the recorded 0.6739 and 0.6709 exactly.

### Step 1: the ceiling, with true mates

Every prompt's passages are put into random pairs, so every passage has a true mate (one
passage of the 17-passage prompt has none). This is done 20 times (seed 2026), and scores
are averaged over the 20 pairings. It runs on this machine's CPU.

**Rule for going on to step 2, fixed now:** the candidate is above the reference on both
splits, and on at least one by +0.5 points or more with a 95% paired prompt-bootstrap
interval above zero (150 prompts, 10,000 resamples, seed 2026; a prompt's passages stay
together in all 20 pairings). If not, the experiment stops: pairs found by text and
passages without a mate can only lower the gain.

**Also reported, deciding nothing:** the head alone, the candidate at every setting on all
rows, the settings by fold, and recall by class.

### Step 2: mates found by text, and passages without one

Fixed on December 1, 2026, after step 1 and before any step-2 score.

**Simulated test sets of 4,000 passages.** A set holds official passages among Open Pool
passages of other prompts, the distractors. A mate is found from the texts of the set
alone.

| Scenario | An official prompt's 18 passages | Sets in a round | Official passages without a mate |
| --- | --- | ---: | ---: |
| A | 9 pairs | 9 | none |
| B | 4 pairs and 10 single passages | 14 | 56% |
| C | 2 pairs and 14 single passages | 16 | 78% |

- **A round uses every official passage once.** Each set of a round takes one pair or one
  single passage from every prompt, so a single passage's 17 prompt-mates are in other
  sets. There are 10 rounds per scenario (seed 2026).
- **The distractors have the set's share of single passages.** In scenario C a set holds
  about 3,400 prompts; in scenario A, 2,000.
- **The distractor passages** are drawn once from the audited Open Pool release (seed
  2026): 2,000 prompts with two passages by different models, and 1,600 more prompts with
  one passage, 5,600 passages in all. A prompt is a value of the pool's `prompt_canon`.
  Passages near an official prompt or passage are left out (`max_sim_train_prompt` and
  `max_cos_train` below 0.3), and so are passages shorter or longer than any official one.
- **Their features come from a private GPU notebook** that runs the frozen Qwen3-8B-Base
  exactly as for the official passages. A wrong mate is then scored as it would be in the
  test.

**How a mate is found.** TF-IDF of words and word pairs with sublinear term frequency, fit
on the set's own texts. Two passages are mates when each is the other's nearest neighbour
by cosine similarity. There is no threshold.

**Measured from texts alone, before this rule was fixed** (no label and no score is read;
six sets per row, built slightly differently from the sets above):

| Official passages in the set | True mate found | Given a wrong mate | Single passages given a mate |
| --- | ---: | ---: | ---: |
| Every passage has a mate | 82% | 2% | |
| Half are single | 77% | 5% | 18% |
| Four fifths are single | 82% | 4% | 22% |

**Each fold keeps the weight and `C` it took in step 1.** Nothing is chosen on found
mates. The head of a fold is the one of step 1.

**Rule for building the head into a submission notebook:**

- **Scenario A:** the candidate is above the reference on both splits, and on at least one
  by +0.5 points or more with a 95% paired prompt-bootstrap interval above zero (as in
  step 1, over the 10 rounds).
- **Scenarios B and C:** the candidate is not below the reference by more than 0.2 points
  on either split. A test in which most passages are single must not cost more than that.

**If the rule is met,** the notebook uses weight ¼ and `C` = 0.1, the setting that is best
on all rows with prompts held out in step 1 and that most folds of both splits took. Its
head is fit on every official passage.

**Also reported, deciding nothing:** the shares of right and wrong mates, the candidate
with the true mates of the same sets, and the candidate when a mate must be nearer than
the second neighbour by 0.02.

### Commands

```sh
PUBLIC=artifacts/glm-likelihood/public
PYTHONPATH=src .venv/bin/python -m ntl.prompt_mates ceiling --train data/raw/train.csv \
  --folds artifacts/pool-adapt/folds.csv --split prompts \
  --reference artifacts/styledistance-adapt/reference-prompts.json \
  --first-scores artifacts/pool-adapt/compare/adapted-prompts-epoch2.parquet \
  --stage-2-comparison artifacts/pool-adapt/compare/comparison-prompts.json \
  --mix-recipe artifacts/pool-adapt/mix-recipe.json \
  --second-scores artifacts/pool-adapt2/compare/second-prompts-epoch2.parquet \
  --second-comparison artifacts/pool-adapt2/compare/comparison-prompts.json \
  --pair-recipe artifacts/pool-adapt2/pair-recipe.json \
  --glm-recipe artifacts/glm-likelihood/recipe.json \
  --flash $PUBLIC/ntl-glm-prefix-ab-v1/out/flash_features.csv $PUBLIC/ntl-glm-prefix-ab-v2/out/flash_features.csv \
  --glm53 $PUBLIC/ntl-glm-prefix-ab-v1/out/glm53_features.csv $PUBLIC/ntl-glm-prefix-ab-v2/out/glm53_features.csv \
  --features artifacts/qwen-validation-results/features/qwen3-8b-base-train.npz \
  --output-dir artifacts/prompt-mates
# Subject areas: --split topics8, reference-topics8.json, adapted-topics8-epoch2.parquet,
#   second-topics8-epoch2.parquet and both comparison-topics8.json files.
PYTHONPATH=src .venv/bin/python -m ntl.prompt_mates decide \
  --ceilings artifacts/prompt-mates/ceiling-prompts.json artifacts/prompt-mates/ceiling-topics8.json \
  --output artifacts/prompt-mates/ceiling-decision.json

# Step 2. The distractors and the simulated sets need texts only.
PYTHONPATH=src .venv/bin/python -m ntl.prompt_mates distractors --train data/raw/train.csv \
  --pool data/external/name-that-llm-open-pool/ntl_open_pool.parquet \
  --output artifacts/prompt-mates/distractors.csv
for S in A B C; do PYTHONPATH=src .venv/bin/python -m ntl.prompt_mates mates --train data/raw/train.csv \
  --distractors artifacts/prompt-mates/distractors.csv --scenario $S \
  --output artifacts/prompt-mates/mates-$S.npz; done
# The distractors' features: a private GPU notebook.
PYTHONPATH=src .venv/bin/python scripts/prepare_prompt_mate_features.py --username daichongwei06
kaggle kernels push -p artifacts/prompt_mate_features             # private; not pushed yet
kaggle kernels output daichongwei06/name-that-llm-prompt-mate-features -p artifacts/prompt-mates/run
# One scenario on one split: the arguments of `ceiling` above, and
F=artifacts/prompt-mates/run/features
PYTHONPATH=src .venv/bin/python -m ntl.prompt_mates found ... \
  --ceiling artifacts/prompt-mates/ceiling-prompts.json \
  --distractors artifacts/prompt-mates/distractors.csv \
  --distractor-features $F/qwen3-8b-base-distractors-0.npz $F/qwen3-8b-base-distractors-1.npz \
  --extracted-again $F/qwen3-8b-base-official-again.npz \
  --mates artifacts/prompt-mates/mates-A.npz
PYTHONPATH=src .venv/bin/python -m ntl.prompt_mates decide-found \
  --reports artifacts/prompt-mates/found-*.json --output artifacts/prompt-mates/found-decision.json
```

## Step 1 result (December 1, 2026)

Both commands ran on this machine's CPU in 30 seconds each. The reports are in
`artifacts/prompt-mates/`. The reference reproduces the recorded scores of the 0.653 system.
Balanced accuracy is averaged over the 20 pairings; changes are in points.

| System | Prompts held out | Subject areas held out |
| --- | ---: | ---: |
| Reference: the 0.653 system | 0.6739 | 0.6709 |
| **Candidate** (settings from the other folds) | **0.6849** | **0.6797** |
| Change | **+1.11** | **+0.88** |
| 95% interval | +0.40 to +1.81 | +0.18 to +1.58 |
| Weight by fold | ¼ in all five | ¼ in all five |
| `C` by fold | 0.1, 0.01, 0.01, 0.1, 0.1 | 0.1 in all five |
| Labels that became right, became wrong (per pairing) | 107, 77 | 107, 83 |
| The head alone | 0.384 | 0.377 |

| Condition of the rule | Result |
| --- | --- |
| Above the reference on both splits | Yes: +1.11 and +0.88 |
| On one split by +0.5 or more, with the interval above zero | Yes, on both |
| **The rule for going on** | **Met** |

- **The head alone is weak, and it still adds.** It names 38% of the passages; the system
  names 67%. Its errors are other errors.
- **Every fold gains on both splits:** +0.4 to +1.6 points with prompts held out, +0.4 to
  +2.5 with subject areas held out.

**The candidate at each setting, on all rows** (not out of fold; the folds' choices above
decide). Prompts held out, then subject areas held out:

| Weight | `C` = 0.0001 | 0.001 | 0.01 | 0.1 |
| ---: | ---: | ---: | ---: | ---: |
| ¼ | 0.6742, 0.6723 | 0.6813, 0.6775 | 0.6855, 0.6779 | **0.6855**, **0.6797** |
| ½ | 0.6767, 0.6739 | 0.6851, 0.6758 | 0.6793, 0.6751 | 0.6769, 0.6702 |
| ¾ | 0.6786, 0.6768 | 0.6813, 0.6766 | 0.6687, 0.6636 | 0.6606, 0.6521 |
| 1 | 0.6803, 0.6779 | 0.6746, 0.6712 | 0.6537, 0.6485 | 0.6407, 0.6328 |
| 1.5 | 0.6824, 0.6772 | 0.6611, 0.6577 | 0.6228, 0.6175 | 0.6000, 0.5950 |

- **A quarter is the best weight on both splits.** A sharper head (larger `C`) at a larger
  weight lowers the score well below the reference.

**Recall by class, prompts held out.** Thirteen classes gain and five lose:

| Largest gains | Change | Largest losses | Change |
| --- | ---: | --- | ---: |
| Claude Opus 4.8 | +3.8 (0.633 to 0.671) | GLM 5.3 | −1.3 (0.747 to 0.734) |
| Claude Opus 4.6 | +3.4 (0.767 to 0.801) | GPT-5.6 Terra | −0.4 (0.640 to 0.636) |
| GPT-5.6 Sol | +2.4 (0.500 to 0.524) | | |
| Kimi K3 | +2.3 (0.567 to 0.590) | | |

- **The two GLM classes lose 0.3 to 1.3 points on both splits.** The head is added before
  the GLM stage, which then selects its passages from the changed scores. Whether that is
  the reason was not tested.
- **With subject areas held out the gains are elsewhere:** Kimi K3 +3.1, GPT-5.6 Luna +3.0,
  Claude Fable 5 +2.6; Gemini 3.7 Flash loses 1.6.

**Not established:**
- **How much of this survives in the test.** Every passage here has a true mate. Step 2
  measures found mates and single passages.
- **How many test passages have a mate.**

## Step 2: prepared (December 1, 2026)

Everything that needs no GPU is done. No step-2 score exists yet.

**The distractors.** 5,600 passages of the audited Open Pool release: 2,000 prompts with
two passages by different models and 1,600 prompts with one. All 18 models are among them,
from 82 passages (Qwen3.8 Max) to 946 (Gemini 3.8 Flash). The list is
`artifacts/prompt-mates/distractors.csv`.

**The simulated sets and the mates found in them** (10 rounds per scenario; texts only):

| Scenario | Sets | Official passages with a mate in their set | True mate found | Given a wrong mate | Single passages given a mate | Mate is a distractor |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 90 | 99.96% | 81.4% | 1.9% | | 1.3% |
| B | 140 | 44.5% | 80.9% | 4.3% | 21.6% | 11.7% |
| C | 160 | 22.2% | 81.1% | 4.3% | 26.0% | 18.3% |

- **Four mates in five are found in every scenario.** The other passages with a mate
  mostly get none, and 2% to 4% get a wrong one.
- **A quarter of the single passages are given a mate when most passages are single.** The
  head then reads them against a passage of another prompt. Scenarios B and C measure what
  that costs.
- **The last column is why the GPU notebook is needed:** in scenario C, 18% of the official
  passages are scored against a pool passage.

**The GPU notebook** `daichongwei06/name-that-llm-prompt-mate-features` is built in
`artifacts/prompt_mate_features/` (194 KB, private, Internet off) and not pushed.

| Part | What it does |
| --- | --- |
| Inputs | The Qwen3-8B-Base snapshot, the wheels and the audited pool release, each from the notebook output the training runs used |
| Passages | Taken from the pool by id; one hash over ids and texts must equal the selection's |
| Extraction | `ntl.ensemble extract`, the recipe of the official features, on two halves of 2,800 passages, one per GPU. Each half is even, so every batch of two is the one a single pass forms |
| Check | The first 16 official passages are extracted again. The comparison refuses the run if they differ from the cached features by more than 0.001 standard deviations |
| Cost | About 0.19 s per passage on a T4 (from the official extraction): about 9 minutes on two T4s, and about 0.3 hours with setup |

**Dry runs on this machine:**
- **The notebook's own passage selection** ran against the local pool file: 5,600 passages
  in two halves, the same ids and texts as the selection.
- **The comparison ran end to end for scenario A with prompts held out,** with stand-ins
  for the distractors' features (features of random official passages). It gave +0.65
  points. That is not the result: 1.3% of the mates in that scenario are distractors, and
  scenarios B and C lean on them far more.

## Step 2 result (December 2, 2026)

**The GPU notebook** `daichongwei06/name-that-llm-prompt-mate-features` (version 1, private,
Internet off) was pushed at 02:32 UTC on the owner's go, started at once and ran 19
minutes on two T4s. Its output is in `artifacts/prompt-mates/run/`.

| Check | Result |
| --- | --- |
| Passages extracted | 5,600, in two halves of 2,800; none truncated |
| Time | 890 and 897 seconds for the halves: 0.32 s per passage, against 0.19 for the official passages |
| The first 16 official passages, extracted again | Equal to the cached features (largest difference 0.0) |
| Recipe | The model revision and feature options of the official features |

- **The extraction took 15 minutes; the estimate was 9.** Why a passage took longer than
  in the official extraction was not looked into. The run used about 0.3 hours of GPU
  quota, as planned.

**The comparison.** Each fold keeps its setting of step 1. Balanced accuracy is averaged
over the 10 rounds; changes are in points, with 95% paired prompt-bootstrap intervals. The
reports are `artifacts/prompt-mates/found-*.json`.

| Scenario | Official passages with a mate | Prompts held out | Subject areas held out |
| --- | ---: | ---: | ---: |
| Reference: the 0.653 system | | 0.6739 | 0.6709 |
| A: mates found by text | 100% | 0.6805, **+0.66** (+0.03 to +1.29) | 0.6752, **+0.43** (−0.15 to +1.00) |
| B: mates found by text | 44% | 0.6746, +0.07 (−0.36 to +0.51) | 0.6702, −0.07 (−0.55 to +0.42) |
| C: mates found by text | 22% | 0.6709, **−0.30** (−0.75 to +0.14) | 0.6648, **−0.60** (−1.11 to −0.10) |

| Condition of the rule | Result |
| --- | --- |
| A: above the reference on both splits | Yes: +0.66 and +0.43 |
| A: on one split by +0.5 or more, with the interval above zero | Yes, with prompts held out |
| B: not below the reference by more than 0.2 points | Yes: +0.07 and −0.07 |
| C: not below the reference by more than 0.2 points | **No: −0.30 and −0.60** |
| **The rule for building** | **Not met** |

- **With a mate for every passage, about half of the ceiling is kept:** +0.66 of the
  +1.11 of step 1 with prompts held out, and +0.43 of +0.88 with subject areas held out.
- **When four passages in five are single, the head costs.** With subject areas held out
  the whole interval is below zero.

**Also reported, deciding nothing.** The same sets with their true mates, and with a found
mate kept only when it is nearer than the second neighbour by 0.02:

| Scenario | True mates: prompts, subject areas | Margin of 0.02: prompts, subject areas |
| --- | ---: | ---: |
| A | +0.86, +0.56 | +0.66, +0.41 |
| B | +0.41, +0.43 | +0.21, +0.19 |
| C | +0.14, +0.04 | −0.06, −0.14 |

| Mates in scenario C | No threshold | Margin of 0.02 |
| --- | ---: | ---: |
| True mate found | 81% | 70% |
| Given a wrong mate | 4.3% | 0.8% |
| Single passages given a mate | 26% | 8% |

- **The loss comes from wrong mates.** With true mates no scenario is below the reference.
  Without a threshold, a quarter of the single passages are read against a passage of
  another prompt.
- **The margin removes most of the loss and keeps the gain of scenario A.** It would have
  met the rule. It was not the candidate, and choosing it now, on the sets that showed it,
  is not a test of it.
- **Even with true mates the gain is small when few passages have one:** +0.14 and +0.04
  points in scenario C.
- **The true mates of scenario A give less here than in step 1** (+0.86 against +1.11 with
  prompts held out). The pairings differ: 10 here, 20 there.

**Not established:**
- **How many test passages have a mate.** The head is worth about +0.5 points if all do
  and nothing if few do.
- **Whether a stronger head changes this.** The head reads frozen features and names 38%
  of the passages alone. The public head that gained more reads the features of trained
  adapters.

## Step 3: the margin, on new sets

Fixed on December 2, 2026, after step 2 and before any step-3 score.

**Question.** Does the head meet the rule of step 2 when a found mate is kept only if it
is nearer than the passage's second neighbour by 0.02?

**Why a new step.** In step 2 this pairing kept the gain of scenario A and lost little in
scenario C. It was picked out after those scores were seen, so they do not test it.

| Part | Step 3 |
| --- | --- |
| Pairing | Mutual nearest neighbours, kept at a margin of 0.02: the value reported in step 2, not tuned |
| Simulated sets | Built again with seed 2027: other pairs, other sets, other draws from the 5,600 distractors |
| Rule | The rule of step 2, unchanged |
| GPU | None: the distractors' features exist |

**What stays the same, and so is not tested again:** the official passages, each fold's
head and setting, and the distractor passages. New sets guard against a result that
belongs to the sets of step 2. They do not make the choice of the margin independent of
the passages it was seen on.

**If the rule is met,** the head with this pairing is the one to build when a submission
notebook is next built. A private run of that notebook costs about 2.7 GPU hours, so the
owner decides when.

```sh
for S in A B C; do PYTHONPATH=src .venv/bin/python -m ntl.prompt_mates mates --train data/raw/train.csv \
  --distractors artifacts/prompt-mates/distractors.csv --scenario $S --seed 2027 \
  --output artifacts/prompt-mates/margin/mates-$S.npz; done
# Then `found` as in step 2, with --pairing margin, --mates artifacts/prompt-mates/margin/mates-$S.npz
#   and --output-dir artifacts/prompt-mates/margin, and `decide-found` on its six reports.
```

## Step 3 result (December 2, 2026)

The sets were drawn again with seed 2027 and the six comparisons ran on this machine's
CPU. The reports are in `artifacts/prompt-mates/margin/`. Changes are in points, with 95%
paired prompt-bootstrap intervals over the 10 rounds.

| Scenario | Official passages with a mate | Prompts held out | Subject areas held out |
| --- | ---: | ---: | ---: |
| Reference: the 0.653 system | | 0.6739 | 0.6709 |
| A: mates kept at the margin | 100% | 0.6808, **+0.69** (+0.13 to +1.26) | 0.6755, **+0.46** (−0.05 to +0.97) |
| B: mates kept at the margin | 44% | 0.6750, +0.12 (−0.23 to +0.47) | 0.6722, +0.13 (−0.21 to +0.47) |
| C: mates kept at the margin | 22% | 0.6741, +0.03 (−0.23 to +0.28) | 0.6703, −0.06 (−0.37 to +0.25) |

| Condition of the rule | Result |
| --- | --- |
| A: above the reference on both splits | Yes: +0.69 and +0.46 |
| A: on one split by +0.5 or more, with the interval above zero | Yes, with prompts held out |
| B: not below the reference by more than 0.2 points | Yes: +0.12 and +0.13 |
| C: not below the reference by more than 0.2 points | Yes: +0.03 and −0.06 |
| **The rule for building** | **Met** |

**The two pairings on the same new sets** (prompts held out, then subject areas held out):

| Scenario | Every mutual nearest neighbour (step 2's candidate) | Kept at the margin | True mates |
| --- | ---: | ---: | ---: |
| A | +0.79, +0.52 | +0.69, +0.46 | +0.89, +0.65 |
| B | +0.11, −0.15 | +0.12, +0.13 | +0.26, +0.27 |
| C | −0.15, −0.47 | +0.03, −0.06 | +0.25, +0.23 |

| Mates on the new sets, scenario C | Every mutual nearest neighbour | Kept at the margin |
| --- | ---: | ---: |
| True mate found | 80% | 69% |
| Given a wrong mate | 4.7% | 1.0% |
| Single passages given a mate | 26% | 8% |

- **The new sets repeat step 2.** Without the margin, scenario C is again below the
  reference on both splits (−0.47 with subject areas held out; it was −0.60). With it, no
  scenario is more than 0.06 points below.
- **The margin gives up a tenth of a point when every passage has a mate** (+0.69 against
  +0.79) and keeps the head from costing when few do.
- **The gain is clear in one cell only:** scenario A with prompts held out. With subject
  areas held out its interval starts at −0.05, and in scenarios B and C every interval
  includes zero.

**What the head is worth, by how many test passages have a mate:** about +0.5 to +0.7
points if all do, about +0.1 if under half do, and nothing if one in five does.

**The recipe, if it is built:** weight ¼ and `C` = 0.1 (step 1), 256 directions, the head
fit on every official passage, mates by mutual nearest TF-IDF neighbour kept at a margin
of 0.02. The submission notebook would also have to keep the test passages' frozen
features, which it computes today and does not save.

**Not established:**
- **How many test passages have a mate.** Public notes suggest many do; this project has
  no measurement of it.
- **That the margin is right for the test.** It was chosen on these official passages, and
  the test's prompts may be closer to one another than the pool's are.
- **That a public score can show the gain.** At most +0.7 points is within what one public
  score varies by (up to 1.2).
- **Whether a head on the adapters' features gives more.** The public head that gained
  more reads trained adapters; this one reads frozen features and names 38% of the
  passages alone.

## Step 4: a head on the adapters' features

Fixed on December 2, 2026, on the owner's request to test a stronger head and then build,
and before any step-4 run.

**Question.** Does the head gain more when it reads the two pool-pretrained members'
features instead of the frozen ones, and by enough to be the head that is built?

**Why.** The frozen-feature head names 38% of the passages alone. The public head that
gained more reads the features of trained adapters.

**Features.** For each passage, the vector that each member's own classification layer
reads: the masked token means at eight depths, each after the member's trained layer
norm, 32,768 values per member. The two members are concatenated (65,536 values).

| Member | Checkpoint | Why this one |
| --- | --- | --- |
| Qwen3-8B-Base | `checkpoint-006380`, the end of its stage 1 | It never trained on an official passage |
| Mistral-7B-v0.3 | `checkpoint-006819`, the end of its stage 1 | The same |

- **Stage 2 is not used.** Its adapters were trained on the official passages, so their
  features for those passages are not what a test passage gets. Stage-1 features are of
  the same kind for official and test passages.
- **The same pass can run in a scored notebook** on the official and the test passages:
  about 30 more minutes for both members.

**Everything else is the head of steps 1 to 3:** 256 directions, differences inside a
prompt, the same grids, and mates kept at a margin of 0.02.

**Two computations, in this order:**

1. **Settings.** As in step 1: a true mate for every passage, 20 pairings (seed 2026),
   each fold taking its weight and `C` from the other folds.
2. **Found mates.** As in step 3, on sets drawn again with seed 2028. Each fold keeps the
   setting of the first computation. The frozen-feature head is scored on the same sets,
   at its own settings of step 1.

**Rule for which head is built, fixed now:**

- **The adapters' head is built if** it meets the rule of step 2 on the new sets, and in
  scenario A it is above the frozen-feature head on both splits, by 0.2 points or more on
  at least one.
- **Otherwise the frozen-feature head of step 3 is built.** It needs no extra pass in the
  scored run.

**The GPU notebook** scores the 2,699 official passages and the 5,600 distractors with
both checkpoints, one member per GPU: about 25 minutes at the speeds of the submission
notebook's run. **Its check:** each checkpoint's probabilities for the official passages
must give the top label that its own training run recorded on at least 97% of them, the
limit of the submission notebook.

**Also reported, deciding nothing:** each head alone, the candidate with the true mates of
the same sets, and the candidate at every setting on all rows.

## Step 4 result (December 2, 2026)

**The GPU notebook** `daichongwei06/name-that-llm-prompt-mate-members` (version 1, private,
Internet off) was pushed at 03:47 UTC, started at once and ran 27 minutes on two T4s, one
member per GPU: about 0.45 GPU hours. Its output is in
`artifacts/prompt-mates/members/run/`.

| Member | Checkpoint | Load | 8,299 passages | Top label as its own run recorded |
| --- | --- | ---: | ---: | ---: |
| Qwen3-8B-Base | `checkpoint-006380` | 48 s | 903 s (0.11 s each) | 99.93% of the official passages |
| Mistral-7B-v0.3 | `checkpoint-006819` | 51 s | 1,351 s (0.16 s each) | 100% |

- **Both checkpoints pass the check** (limit 97%). The mean difference in probability is
  0.00002 for both.
- **Each archive holds 32,768 values per passage** in float16, 545 MB.

**Settings, with a true mate for every passage** (20 pairings, as in step 1):

| System | Prompts held out | Subject areas held out |
| --- | ---: | ---: |
| Reference: the 0.653 system | 0.6739 | 0.6709 |
| With the head on frozen features (step 1) | 0.6849, +1.11 | 0.6797, +0.88 |
| **With the head on the members' features** | **0.6929, +1.91** (+1.14 to +2.67) | **0.6846, +1.37** (+0.70 to +2.04) |
| The members' head alone | 0.497 (frozen: 0.384) | 0.490 (frozen: 0.377) |
| Setting by fold | weight ¼, `C` 0.1 in all five | weight ¼, `C` 0.1 in all five |

**Found mates kept at the margin, on sets drawn with seed 2028.** Both heads on the same
sets, each fold at its own setting. Changes in points, with 95% intervals:

| Scenario | Passages with a mate | Members' head: prompts, subject areas | Frozen-feature head: prompts, subject areas |
| --- | ---: | ---: | ---: |
| A | 100% | **+1.13** (+0.46 to +1.80), **+0.98** (+0.40 to +1.56) | +0.90 (+0.33 to +1.44), +0.50 (−0.02 to +1.03) |
| B | 44% | +0.26 (−0.10 to +0.62), +0.35 (−0.02 to +0.74) | +0.01, +0.07 |
| C | 22% | +0.04 (−0.26 to +0.35), +0.20 (−0.11 to +0.51) | −0.18, −0.10 |

| Condition of the rule | Result |
| --- | --- |
| The members' head meets the rule of step 2 | Yes: A is +1.13 and +0.98 with both intervals above zero; B and C are above the reference |
| In scenario A it is above the frozen-feature head on both splits | Yes: by 0.23 and 0.47 points |
| By 0.2 points or more on one | Yes, on both |
| **The head that is built** | **The members' head** |

- **The members' head is above the reference in all six cells.** The frozen-feature head
  is below it in scenario C on these sets.
- **With true mates in the same sets the members' head adds +1.70 and +1.34 points** in
  scenario A. Found by text, the mates keep two thirds of that or more.
- **Outside scenario A every interval includes zero.** With few mates the gain is small,
  and it is not shown to be more than nothing.

**The frozen-feature head over three draws of the sets** (kept at the margin; prompts
held out, then subject areas held out). A draw moves a cell by about 0.2 points:

| Scenario | Seed 2026 (reported in step 2) | Seed 2027 (step 3) | Seed 2028 (this step) |
| --- | ---: | ---: | ---: |
| A | +0.66, +0.41 | +0.69, +0.46 | +0.90, +0.50 |
| B | +0.21, +0.19 | +0.12, +0.13 | +0.01, +0.07 |
| C | −0.06, −0.14 | +0.03, −0.06 | −0.18, −0.10 |

**Not established:**
- **How many test passages have a mate.** The gain is about a point if all do and close to
  nothing if one in five does.
- **That the margin of 0.02 suits the test.** It was chosen on these official passages
  among pool passages; the test's prompts may lie closer to one another.
- **The members' head on other draws of the sets.** It was scored on one draw.

## Submission notebook

**The recipe** is `artifacts/prompt-mates/head-recipe.json`, frozen by
`ntl.prompt_mates freeze-head` from step 4's decision. It names the pair recipe, the mix
recipe and the GLM recipe of the 0.653 system by hash, and the builder refuses any other.

| Part | Value |
| --- | --- |
| Features | What each member's classification layer reads at the end of stage 1 (`checkpoint-006380`, `checkpoint-006819`), side by side |
| Head | 256 directions, logistic regression with `C` = 0.1, fit on every official passage |
| Weight | ¼: the best on all rows with prompts held out, and every fold's choice on both splits |
| Mates | Mutual nearest TF-IDF neighbours in the test, kept at a margin of 0.02. A copy of the same text is not a mate |

**The notebook is the one of submission 59223283 with the head added.** Four of its
sixteen cells differ: the embedded source, the recipes, the GLM stage's cell and the
closing note.

| Step in a run | What is added |
| --- | --- |
| After the mix, before the GLM stage | Each member's stage-1 checkpoint reads the official passages and then the test file (`ntl.mate_features`). Both checkpoints were already attached, for the scoring-path checks |
| Then | `ntl.mate_head` fits the head, finds the mates and writes the head's scores for the test |
| GLM stage | Adds those scores to the log of the mix, then selects and scores its passages as before |

**Checks in the visible run.** Each stops the notebook. The earlier ones are unchanged.

| Check | Limit |
| --- | --- |
| The head knows the official passages it was fit on, each read against a true mate | Balanced accuracy at least 0.597: its held-out 0.497 plus 10 points. At the freeze it was 0.680 |
| In the rehearsal of 4,000 copies, a passage's found mate is of its own prompt | At least 90% of the mates, when 50 or more are found |

- **The embedded source is compressed in this notebook.** With the head's modules the plain
  form came to 741 KB, above the largest notebook Kaggle is known to have accepted from
  this project (738 KB). It is now 410 KB, and the cell checks the hash of what it unpacks.
- **A test id that equals an official id does not stop the run:** the members' features
  are told apart by their place in the file.

**Dry runs on this machine:**
- **The head's command ran on the rehearsal set the notebook builds** (4,000 copies drawn
  with the notebook's seed), with the members' real features of the official passages: 112
  passages got a mate, every mate was of the passage's prompt, and the fitted accuracy was
  0.680. It took 9 seconds and 3.4 GB of memory. Copies of one text are no mates of each
  other, so few rehearsal passages get one.
- **Every name the notebook's cells use is defined by an earlier cell.** The cells were
  not executed here: the models need a GPU.
- **The GLM stage with a head's scores** is covered by a test, not by a run.

**Cost, estimated from the features notebook's speeds:**

| Run | Added by the head | Total |
| --- | ---: | ---: |
| Private (visible) run: rehearsal and three test rows | about 46 minutes | about 3.4 GPU hours |
| Scored rerun on about 4,000 passages | about 32 minutes | about 4.5 of the 9 hours |

**The private run is launched by the owner.** On December 2, 2026 the push from this
session was refused by the session's permission check.

```sh
kaggle kernels push -p artifacts/mates_submission          # private
kaggle kernels output daichongwei06/name-that-llm-mates-submission -p artifacts/mates_submission/run
```

### Private run (December 4, 2026 UTC)

**Version 1** (pushed December 2, 04:46 UTC) was cancelled 57 seconds in, during the
dependency install. No step of the pipeline ran.

**Version 2** (pushed December 4, 23:17 UTC) ran 13,492 seconds (3.75 hours) on a T4 with
Internet off. Its output is in `artifacts/mates_submission/run/`. All seven embedded
recipes equal the frozen files, and the 26 modules the notebook unpacked equal the source
at commit `29467e7`.

| Check | Result |
| --- | --- |
| The head knows the official passages it was fit on | Balanced accuracy **0.6805**, limit 0.597. At the freeze, from the features notebook's archives: 0.6802 |
| Rehearsal: a found mate is of the passage's own prompt | **112 of 112**, limit 90% |
| The first member's fit knows the official passages | 0.8562, limit 0.7220: the value of the 0.653 notebook's run |
| The scoring path reproduces the first member's stage-1 scores | Same top label on 99.875% |
| The second member's fit knows the official passages | 0.9458, limit 0.7124 |
| The scoring path reproduces the second member's stage-1 scores | Same top label on 100% |
| GLM guard: the member's top label agrees with the recorded one | 91.0%, limit 70%. In the 0.653 notebook's run: 91.5% |
| GLM guard: mean difference in the member's probabilities | 0.0068, limit 0.02. Before: 0.0070 |
| `submission.parquet` | 3 rows, the test's ids in order, valid labels |

- **In the rehearsal the head gave 112 of the 4,000 passages a mate and changed 10
  labels.** Copies of one text are no mates, so the rehearsal has few. The GLM stage then
  changed 42 labels; it changed 44 in the 0.653 notebook's run.
- **On the three visible test passages** one got a mate and no label changed.
- **The four checks of the two members give the numbers of the 0.653 notebook's run.**
- **The rehearsal is not an estimate of the score.** Every part of the system was fitted
  on the passages it scores.

**Time.** The run took 3.75 hours; the estimate was 3.4.

| Part | Seconds | In the 0.653 notebook's run |
| --- | ---: | ---: |
| Members' features, official passages and 4,000 rehearsal rows (two loads included) | 2,073 | |
| Members' features, official passages and the 3 test rows | 873 | |
| The head: fit, mates and scores | about 30 | |
| GLM stage on 400 rehearsal passages | 3,866 | 3,684 |
| GLM stage on the 3 test rows (2 scored): nearly all of it loading | 2,106 | 1,689 |

| Part of a scored rerun on about 4,000 passages | Seconds |
| --- | ---: |
| Setup and fitting the incumbent | about 890 |
| Incumbent, both members and the mix on the test | about 2,180 |
| The head, with both members' features | about 2,100 |
| GLM stage on 2,000 passages, at this run's loading time | about 12,300 |
| **Total** | **about 17,500 (4.9 of the 9 hours)** |

- **The GLM models loaded more slowly than in the earlier run** (2,106 seconds against
  1,689 for the two test passages). The stage plans its passages to a deadline 8 hours
  after the start, so a slow load costs passages, not the run.

**Not established:**
- **That the gain carries to the leaderboard.** Offline it is +1.13 and +0.98 points if
  every test passage has a mate, and close to nothing if few do. A public score varies by
  up to 1.2 points between identical submissions.
- **How the head behaves on the hidden test.** The rehearsal exercises it on 112 passages
  with mates among copies of official passages; the scored rerun leaves no log.

### Submission result (59373234, December 5, 2026 UTC)

Version 2 was submitted once, by the owner, at 03:16 UTC:

```sh
.venv/bin/kaggle competitions submit name-that-llm \
  -k daichongwei06/name-that-llm-mates-submission -v 2 -f submission.parquet \
  -m "0.653 system with a head on pairs of test passages of one prompt (members' stage-1 features, weight 1/4, mates kept at a margin of 0.02)"
```

| System | Prompts held out | Subject areas held out | Public leaderboard |
| --- | ---: | ---: | ---: |
| The 0.653 system (59223283) | 0.6739 | 0.6709 | 0.653 |
| With the head, if every test passage has a mate (scenario A) | 0.6852 | 0.6806 | |
| With the head, if 22% do (scenario C) | 0.6743 | 0.6729 | |
| With the head, submitted (59373234) | | | **0.662** |
| Change, in points | +0.04 to +1.13 | +0.20 to +0.98 | **+0.9** |

- **The public gain is inside the offline range, near its upper end.** That is what a test
  in which most passages have a mate would give. One score does not show it: with few
  mates and a favourable draw the same score is possible.
- **One public score does not establish the gain.** A public study of this leaderboard
  found that identical code varies by up to 1.2 points between submissions, and the gain
  is 0.9. The evidence that the head helps is the offline comparison of scenario A (both
  intervals above zero), together with a public score that moved the same way.
- **The scored rerun completed,** so every stage ran on the hidden test without an error.
  It finished within 4.7 hours of the submission; the estimate was 4.9.
- **The public score is 2.3 and 1.9 points below scenario A's offline estimates.** For the
  0.653 system the gaps were 2.1 and 1.8.
- **Cost:** about 4.5 GPU hours of Kaggle quota: 0.3 for the distractors' frozen features,
  0.45 for the members' features and 3.75 for the notebook's private run.

**Position.** On the public leaderboard downloaded on December 5, 2026 (07:56 UTC), 0.662
would be 3,601st of 8,151 teams and 0.653 would be 3,825th. The median team is at 0.639
and the top score is 0.825. The team's own entry stands at 0.728, from the public notebook
it ran unchanged on December 1 (59186903).

**Not established:**
- **How many test passages have a mate.** The scored rerun leaves no log, and the score
  cannot separate a large share of mates from noise.
- **Whether the gain holds on the private leaderboard.** Public notes report that the mix
  of models differs between the public and the private part. This project has not read
  the host's statement directly.

### Commands

```sh
M=artifacts/prompt-mates/members
# Step 4: the members' features (a private GPU notebook), then the arguments of `ceiling` and
# `found` with --member-features and --member-recorded in place of --features.
PYTHONPATH=src .venv/bin/python scripts/prepare_prompt_mate_features.py --username daichongwei06 --source members
kaggle kernels push -p artifacts/prompt_mate_members           # private; version 1
PYTHONPATH=src .venv/bin/python -m ntl.prompt_mates decide-head \
  --members $M/found-*.json --frozen $M/frozen/found-*.json --output $M/head-decision.json
# The recipe and the notebook.
PYTHONPATH=src .venv/bin/python -m ntl.prompt_mates freeze-head --train data/raw/train.csv \
  --ceiling $M/ceiling-prompts.json --decision $M/head-decision.json \
  --pair-recipe artifacts/pool-adapt2/pair-recipe.json \
  --member-features $M/run/features/member-0.npz $M/run/features/member-1.npz \
  --member-recorded artifacts/pool-pretrain/session-b/pool_pretrain/official-step006380.parquet \
                    artifacts/pool-pretrain2/session-b/pool_pretrain/official-step006819.parquet \
  --output artifacts/prompt-mates/head-recipe.json
PYTHONPATH=src .venv/bin/python scripts/prepare_pool_submission.py --username daichongwei06 \
  --mix-recipe artifacts/pool-adapt/mix-recipe.json --start-recipe artifacts/pool-pretrain/mix-recipe.json \
  --glm-recipe artifacts/glm-likelihood/recipe.json \
  --glm-payload artifacts/glm-likelihood/public/v1-payload.tar.gz \
  --glm-costs artifacts/glm-likelihood/costs.json \
  --pair-recipe artifacts/pool-adapt2/pair-recipe.json \
  --head-recipe artifacts/prompt-mates/head-recipe.json \
  --slug name-that-llm-mates-submission --title "Name That LLM mates submission" \
  --output-dir artifacts/mates_submission
```
