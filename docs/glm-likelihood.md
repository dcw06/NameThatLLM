# Likelihood under the open-weight GLM 5.3 models

**Question.** Does the likelihood of a passage under the real GLM 5.3 and GLM 5.3 Flash
models, added to the current best system, recover its three weakest classes?

**Why.** The current best system (¼ incumbent + ¾ [stage-2 adapters](pool-adapt.md), 0.616
public) recalls about 31% of Claude Fable 5, 33% of GLM 5.3 and 39% of GLM 5.3 Flash. Every
other class is at 50% or more. Both GLM models have open weights, so a passage can be scored
by the model that may have written it. A public notebook does this and reports +1.5 public
points on a 0.70 stack, mostly from telling the two GLMs apart (participant-reported, not
reproduced here).

**References:**
- the current best system: 0.6264 with prompts held out, 0.6290 with subject areas held
  out, **0.616** public (59086151);
- its recall with prompts held out: Claude Fable 5 30.9%, GLM 5.3 33.3%, GLM 5.3 Flash 39.3%.

## Source

Everything here is public work of other participants. Nothing in it was produced by this
project.

| What | Where | Used here |
| --- | --- | --- |
| GLM 5.3 Flash weights, IQ3_XXS, 6 layer segments, 117.6 GB | dataset `jamesliebel/glm53-flash-iq3xxs-segs-mirror` (Z.AI, MIT licence) | Not yet: only at inference |
| GLM 5.3 weights, IQ3_XXS, 19 layer segments, about 278 GB | datasets `jamesliebel/glm53-iq3xxs-segs-a-mirror` and `-b-mirror` (Z.AI, GLM-5.3 licence) | Not yet: only at inference |
| `ntl-segrun`: llama.cpp b12247 with a patch that runs one layer segment at a time on two T4s | notebook `estopadilla/ntl-glm-prefix-ab` | Not yet: only at inference |
| Likelihood features of all 2,699 official passages under both models | output of `estopadilla/ntl-glm-prefix-ab`, version 1 (800 passages) and version 2 (the other 1,899) | **Yes: this experiment** |
| The same features with an earlier prefix | output of `estopadilla/ntl-glm-likelihood-train`, version 3 | Reported only |
| The recipe: features, member, blend | notebook `estopadilla/0-716-robust-glm-5-3-likelihood-user-prefix` | Followed, see below |

- **The GLM-5.3 licence** allows use, copying and modification without charge. Its one
  special condition applies to model-as-a-service businesses with revenue above 10 billion
  US dollars.
- **Only the feature tables are read.** They are CSV files: one row per passage, 24 numbers
  per model. The same outputs hold per-token score arrays in a pickled format; those are
  not loaded.
- **Each passage was scored as the answer to a request.** The model first reads
  `[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>Write a single paragraph of about
  {n_words} words, with no title or headings.<|assistant|><think></think>`, where
  `{n_words}` is the passage's word count. Then the passage follows, cut to 160 tokens.

**The 24 features per model** summarise, over the passage's tokens: the log-probability of
the true token (mean, spread, six quantiles, minimum, first and second half), the entropy of
the model's prediction, how far the passage sits above the model's own expected likelihood
(Fast-DetectGPT's curvature and two relatives), the rank of the true token (mean log rank;
share in the top 1, 5 and 20; share at rank 100 or worse), bits per character, tokens per
character, and the token count.

## Design

This section was written before any model was fit on these features. Before writing it, the
class means of six features were looked at, to check that the tables are what they claim.
Under each model its own passages have the highest mean log-probability.

| Part | Setting |
| --- | --- |
| Features | 54: the 24 of each model, and Flash minus GLM 5.3 for six of them (mean and median log-probability, mean entropy, top-1 share, mean log rank, curvature) |
| Member | Standardization, then 18-class logistic regression with `C = 0.05`. Refit on the training passages of every fold |
| Blend | On the selected passages the label is the largest entry of `log p(system) + W · log p(member)`. Other passages keep the system's label |
| Selection | Within each held-out fold, the half of the passages to which the system gives the most probability of GLM 5.3 plus GLM 5.3 Flash |
| `W` | Each fold takes the `W` from {0, ¼, ½, 1, 1½, 2, 3} that gives the best balanced accuracy on the other folds' passages; ties keep the smaller `W` |
| System | ¼ incumbent + ¾ stage-2 adapters, out of fold, as submitted |
| Splits | The incumbent's five prompt folds and its eight-topic split, as in stage 2 |

**The features, the member and the form of the blend are the public recipe.** Nothing in
them is tuned here. Two things differ, both because the system differs:
- **`W` is chosen on this system's own scores.** The public notebook carries a `W` of 1.5
  chosen against another stack, and rescales its stack's temperature to make that transfer.
- **Half of the passages are selected, not 30%.** The public notebook stops at 30% because
  its stack leaves little time. Here the rest of the notebook needs half an hour of nine
  (see [Cost](#cost-in-the-offline-notebook)).

**Why the evaluation is out of fold.** The features come from models that never saw a
label. The member is fit on training passages only, and a fold never chooses its own `W`.
As in the stage-2 comparison, the scores a fold's `W` is chosen on come from fits that
trained on that fold's passages; `W` is one number.

### Decision rule

**Candidate:** the system with the member blended in, as designed above.

**The candidate becomes the system to build a submission for only if both hold:**
1. On both splits it scores above the current best system.
2. On at least one split the gain is at least +0.5 points with a 95% paired
   prompt-bootstrap interval above zero.

**This rule is new.** The earlier rule asked for a clear gain on the prompt folds and any
gain on the eight-topic split. It rejected the stage-2 mix, which then gained 4.3 public
points ([pool-adapt.md](pool-adapt.md)). The prompt folds had understated a change that the
eight-topic split showed clearly. The new rule lets either split carry the evidence, and
still requires that the other does not contradict it.

**Also reported,** without deciding anything:
- the member alone, on all 18 classes and forced between the two GLMs on their 300 passages;
- the candidate at 15%, 30% and 100% of the passages, and with Claude Fable 5 added to the
  classes that select;
- the `W` each fold chose, and balanced accuracy at every `W` on all rows;
- recall and predicted count by class;
- the same member on the earlier prefix's features.

**A pass does not submit anything.** It justifies the next and larger step: running the two
models inside the offline notebook, which this experiment does not do.

### Cost in the offline notebook

From the timing files of the public runs that produced the features (two T4s, 160 tokens per
passage, batches of 8):

| Model | 800 passages | 1,899 passages | Per further passage | Fixed |
| --- | ---: | ---: | ---: | ---: |
| GLM 5.3 Flash | 1,644 s | 3,747 s | 1.91 s | 114 s |
| GLM 5.3 | 3,133 s | 6,727 s | 3.27 s | 516 s |

| Share of a 4,000-passage test | Both models | With a 30% slower session | Plus the rest of the notebook |
| --- | ---: | ---: | ---: |
| 50% | 3.1 h | 4.0 h | 4.5 h |
| 100% | 5.9 h | 7.7 h | 8.2 h |

- **Half of the test fits in the 9-hour limit with a wide margin.** All of it fits only if
  the session is not slow.
- **The 30% is the public authors' figure** for how much the speed of a T4 pair varies
  between sessions. None of these times were measured by this project.

### Commands

```sh
kaggle kernels output estopadilla/ntl-glm-prefix-ab/1 -p artifacts/glm-likelihood/public/ntl-glm-prefix-ab-v1 \
  --file-pattern '(features\.csv|scores\.npz|timing\.json|run\.log)$'      # likewise version 2
PUBLIC=artifacts/glm-likelihood/public
PYTHONPATH=src .venv/bin/python -m ntl.glm_likelihood --train data/raw/train.csv \
  --folds artifacts/pool-adapt/folds.csv --split prompts \
  --reference artifacts/styledistance-adapt/reference-prompts.json \
  --adapted-scores artifacts/pool-adapt/compare/adapted-prompts-epoch2.parquet \
  --stage-2-comparison artifacts/pool-adapt/compare/comparison-prompts.json \
  --mix-recipe artifacts/pool-adapt/mix-recipe.json \
  --flash $PUBLIC/ntl-glm-prefix-ab-v1/out/flash_features.csv $PUBLIC/ntl-glm-prefix-ab-v2/out/flash_features.csv \
  --glm53 $PUBLIC/ntl-glm-prefix-ab-v1/out/glm53_features.csv $PUBLIC/ntl-glm-prefix-ab-v2/out/glm53_features.csv \
  --output-dir artifacts/glm-likelihood/compare
# Eight-topic split: --split topics8, reference-topics8.json, adapted-topics8-epoch2.parquet,
#   comparison-topics8.json
```
