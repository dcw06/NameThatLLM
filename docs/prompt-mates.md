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

**Status.** Designed on December 1, 2026, before any fit. Nothing is run yet.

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

Not designed in detail yet. It will be fixed in this file before it runs, and only if
step 1 passes.

- **Simulated test sets of about 4,000 passages:** official pairs among Open Pool passages
  of other prompts, with mates found by text similarity alone. Some sets give every passage
  a mate, others leave half or four fifths of them alone.
- **A wrong mate must be scored as it would be in the test,** so the pool passages need
  the same frozen features. That is one short private GPU notebook.
- **Its rule will decide whether the head is built into a submission notebook.**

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
