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

**Status.** Step 1 is done, and its [rule](#step-1-the-ceiling-with-true-mates) is met.
With a true mate for every passage, the 0.653 system goes from 0.6739 to **0.6849** with
prompts held out (+1.11 points, 95% interval +0.40 to +1.81) and from 0.6709 to **0.6797**
with subject areas held out (+0.88, interval +0.18 to +1.58). See the
[result](#step-1-result-december-1-2026). That is a ceiling: in the test the mates must be
found by text, and some passages have none. [Step 2](#step-2-mates-found-by-text-and-passages-without-one)
measures that. It is designed and not run: it needs one short GPU notebook.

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
