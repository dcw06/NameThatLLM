# Likelihood under the open-weight GLM 5.3 models

**Question.** Does the likelihood of a passage under the real GLM 5.3 and GLM 5.3 Flash
models, added to the 0.616 system, recover its three weakest classes?

**Answer.** It recovers the two GLMs and a little of Claude Fable 5. Offline the system
rises from 0.6264 to 0.6635 with prompts held out and from 0.6290 to 0.6653 with subject
areas held out: +3.7 and +3.6 points, both intervals above zero. Recall of GLM 5.3 goes
from 33% to 74% and of GLM 5.3 Flash from 41% to 77%. The [decision rule](#decision-rule) is
met. See [Results](#results-november-28-2026). Submitted on November 29, 2026 (59116106),
the system with this stage scored **0.645** on the public leaderboard: +2.9 points over the
0.616 system, about four fifths of the offline gain. It was the best system until a
[second set of adapters](second-member.md) was added on December 1, 2026 (0.653). See
[Submission result](#submission-result-59116106-november-29-2026-utc).

**Why.** The system this started from (¼ incumbent + ¾ [stage-2 adapters](pool-adapt.md), 0.616
public) recalls about 33% of Claude Fable 5, 33% of GLM 5.3 and 41% of GLM 5.3 Flash. Every
other class is at 50% or more. Both GLM models have open weights, so a passage can be scored
by the model that may have written it. A public notebook does this and reports +1.5 public
points on a 0.70 stack, mostly from telling the two GLMs apart (participant-reported, not
reproduced here).

**References:**
- the 0.616 system: 0.6264 with prompts held out, 0.6290 with subject areas held
  out, **0.616** public (59086151);
- its recall with prompts held out: Claude Fable 5 32.9%, GLM 5.3 32.7%, GLM 5.3 Flash 41.3%.

## Source

Everything here is public work of other participants. Nothing in it was produced by this
project.

| What | Where | Used here |
| --- | --- | --- |
| GLM 5.3 Flash weights, IQ3_XXS, 6 layer segments, 117.6 GB | dataset `jinghengwu/ntl-flash-iq3xxs-segs` (Z.AI, MIT licence) | Not yet: only at inference |
| GLM 5.3 weights, IQ3_XXS, 19 layer segments, about 278 GB | datasets `jinghengwu/ntl-glm53-iq3xxs-segs-a` and `-b` (Z.AI, GLM-5.3 licence) | Not yet: only at inference |
| `ntl-segrun`: llama.cpp b12247 with a patch that runs one layer segment at a time on two T4s | notebook `estopadilla/ntl-glm-prefix-ab` | Not yet: only at inference |
| Likelihood features of all 2,699 official passages under both models | output of `estopadilla/ntl-glm-prefix-ab`, version 1 (800 passages) and version 2 (the other 1,899) | **Yes: this experiment** |
| The same features with an earlier prefix | output of `estopadilla/ntl-glm-likelihood-train`, version 3 | Reported only |
| The recipe: features, member, blend | notebook `estopadilla/0-716-robust-glm-5-3-likelihood-user-prefix` | Followed, see below |

- **The segment datasets changed on December 1, 2026.** Everything below, the check run and
  submission 59116106 included, read byte copies of them: `jamesliebel/glm53-flash-iq3xxs-segs-mirror`
  and `jamesliebel/glm53-iq3xxs-segs-a-mirror` / `-b-mirror`. Their owner withdrew the
  files on November 30, 2026, and each now holds a note only. Notebooks built since read
  the original uploads named above: the same 25 file names, and the same file counts and
  total sizes as the copies' descriptions state (117.6, 145.1 and 133.0 GB).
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
1. On both splits it scores above the 0.616 system.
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

## Results (November 28, 2026)

The design and the code were committed (`6aaca84`) before the first fit. The two commands
above then ran once each.

Out-of-fold balanced accuracy on all 2,699 official passages. Changes are in points against
the system, by paired prompt bootstrap (150 prompts, 10,000 resamples, seed 2026):

| | Prompts held out | Subject areas held out |
| --- | ---: | ---: |
| System (0.616 public) | 0.6264 | 0.6290 |
| Member alone | 0.2164 | 0.2094 |
| **Candidate:** system + member on half of the passages | **0.6635** | **0.6653** |
| Change | **+3.71** | **+3.63** |
| 95% interval | [+2.70, +4.70] | [+2.52, +4.71] |
| Passages gained / lost | 174 / 74 | 170 / 72 |

### Decision

**The candidate meets the rule.**

| Condition | Result | Met |
| --- | --- | --- |
| 1. Above the system on both splits | +3.71 and +3.63 points | Yes |
| 2. On one split, at least +0.5 points with the interval above zero | Holds on both | Yes |

The candidate is the system to build a submission for. That step is not part of this
experiment (see [Next step](#next-step)).

### Also reported

**The member knows the two GLMs and little else.** Forced to choose between them on their
300 passages:

| | Prompts held out | Subject areas held out |
| --- | ---: | ---: |
| System | 61.0% | 59.7% |
| Member alone | 94.7% | 93.7% |
| Candidate | 94.7% | 93.7% |

On all 18 classes the member alone is right on about 21% of passages: 73% of GLM 5.3, 71% of
GLM 5.3 Flash, about 30% of Claude Fable 5 and of the two newer Gemini Flash models, and
about 20% or less of every other class.

**Recall by class:**

| Class | Prompts held out: system | Candidate | Subject areas held out: system | Candidate |
| --- | ---: | ---: | ---: | ---: |
| GPT-5.5 | 60.0% | 60.7% | 62.7% | 60.0% |
| GPT-5.6 Luna | 59.3% | 59.3% | 58.7% | 58.0% |
| GPT-5.6 Sol | 50.7% | 52.7% | 56.0% | 56.7% |
| GPT-5.6 Terra | 61.3% | 61.3% | 58.0% | 58.0% |
| GPT-6 Astra | 83.3% | 82.0% | 84.0% | 82.7% |
| Gemini 3.1 Pro | 87.3% | 86.7% | 86.0% | 86.0% |
| Gemini 3.6 Flash | 69.3% | 69.3% | 75.3% | 75.3% |
| Gemini 3.7 Flash | 52.7% | 52.0% | 52.0% | 51.3% |
| Gemini 3.8 Flash | 60.0% | 60.7% | 62.0% | 62.7% |
| Claude Fable 5 | 32.9% | 38.9% | 30.9% | 37.6% |
| Claude Opus 4.6 | 78.7% | 75.3% | 80.0% | 78.0% |
| Claude Opus 4.8 | 65.3% | 60.7% | 66.7% | 64.7% |
| Claude Opus 5 | 86.0% | 82.7% | 82.7% | 82.0% |
| Claude Sonnet 5 | 73.3% | 69.3% | 68.7% | 72.7% |
| Qwen3.8 Max | 78.0% | 75.3% | 80.0% | 76.7% |
| **GLM 5.3** | 32.7% | **74.0%** | 34.7% | **69.3%** |
| **GLM 5.3 Flash** | 41.3% | **77.3%** | 40.0% | **72.7%** |
| Kimi K3 | 55.3% | 56.0% | 54.0% | 53.3% |

- **The two GLMs gain 36 to 41 points of recall on the prompt folds** and 33 to 35 on the
  eight-topic split. They are no longer among the weak classes.
- **Claude Fable 5 gains 6 to 7 points and stays the weakest class** (about 38%).
- **The Claude models and Qwen3.8 Max pay for it.** With prompts held out the four other
  Claude models lose 3 to 5 points each and Qwen3.8 Max 3. These are the classes the system
  confuses with the GLMs: the four Claude models are 510 of the 1,350 selected passages.
- **The selected half holds nearly every passage that matters:** all 300 GLM passages and
  148 of the 149 Claude Fable 5 passages, on both splits.

**By fold:**

| | 0 | 1 | 2 | 3 | 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prompt folds: system | .624 | .604 | .663 | .614 | .628 |
| Prompt folds: candidate | .657 | .648 | .700 | .636 | .676 |
| Topic folds: system | .625 | .646 | .620 | .631 | .633 |
| Topic folds: candidate | .659 | .677 | .644 | .668 | .687 |

The candidate is above the system in all ten folds.

**`W`.** Every prompt fold chose 1. Four topic folds chose 1 and one chose ½. On all rows:

| `W` | 0 | ¼ | ½ | 1 | 1½ | 2 | 3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prompts held out | 0.6264 | 0.6531 | 0.6598 | **0.6635** | 0.6601 | 0.6476 | 0.6164 |
| Subject areas held out | 0.6290 | 0.6572 | 0.6672 | **0.6687** | 0.6594 | 0.6494 | 0.6290 |

**Other selections** (each with its own cross-fitted `W`):

| Selected by probability of | Share | Prompts held out | Subject areas held out |
| --- | ---: | ---: | ---: |
| The two GLMs | 15% | 0.6639 | 0.6653 |
| The two GLMs | 30% | 0.6657 | 0.6735 |
| **The two GLMs (the candidate)** | **50%** | **0.6635** | **0.6653** |
| The two GLMs | 100% | 0.6550 | 0.6627 |
| The two GLMs and Claude Fable 5 | 50% | 0.6624 | 0.6627 |

- **From 15% to 50% the result barely moves.** The top 15% already holds three quarters of
  the GLM passages (229 of 300 with prompts held out), and the top 30% holds 294.
- **Blending on every passage is slightly worse** than on half of them.
- **Adding Claude Fable 5 to the selecting classes does not help.**
- These rows decide nothing. The candidate stays at 50%. They show that a notebook short of
  time could score fewer passages without an expected loss.

**The earlier prefix** (an empty user turn and `Reasoning Effort: Max`): 0.6531 and 0.6524,
that is +2.67 points ([+1.59, +3.72]) and +2.34 ([+1.37, +3.30]). Its member separates the
two GLMs on 88.3% and 87.0% of their passages. The prefix that states a request is about one
point better here, as its authors report.

### Reading

- **The gain is one piece of information the system did not have.** The system tells the
  two GLMs apart on 6 passages in 10; the member does on 19 in 20.
- **The offline number is an upper estimate of what a submission would gain.** The public
  authors measured +3 points out of fold with their first version and +0.7 on the
  leaderboard; they traced part of the difference to runs that ran out of time and dropped
  the stage. Their later version, which keeps the stage and uses the request prefix, gained
  +1.5 public points over a stack that already carried the first version.
- **Everything here rests on feature tables this project did not compute.** A submission
  needs the same features for the test passages, from the same models, binary and prefix.
  Whether this project's notebook reproduces the public tables is the first thing to check.

## Check run (launched November 28, 2026)

This section was written while the run was in progress, before any of its results existed.

**Question.** Does a notebook of this project, with Internet off, compute the same features
as the public tables, and how long does it take?

The private notebook `daichongwei06/name-that-llm-glm-likelihood-check`, version 1, scores
300 official passages (a fixed random sample) under both models and keeps the two feature
tables, the logs and the timings. It trains nothing and writes no submission.

| Part | What runs | Pinned by |
| --- | --- | --- |
| Binary | `ntl-segrun` from the output of `estopadilla/ntl-glm-prefix-ab`, version 2, with the CUDA 13 runtime shipped next to it | SHA-256 `a9e071e1…` |
| Pipeline scripts | `run_pipeline.py`, `segio.py` and `features.py` from the payload of the public 0.716 notebook | SHA-256 of the payload, `8e955eb2…` |
| Models | The 6 and 19 layer segments of the three public datasets | File names and counts |
| Settings | The prefix with the request, 160 tokens per passage, batches of 8, no packing | As in the public feature runs |

- **The binary is another participant's build.** It runs inside Kaggle's session with
  Internet off. Building it from the published patch in a notebook of this project is
  possible and was not done for this check.
- **The scripts are run unchanged.** They read the passage ids without a declared type, which
  is safe for the official ids and would not be for arbitrary test ids. A submission
  notebook must pass its own row numbers.

**The check** (`ntl.glm_likelihood_check`) fits the member on the public tables of all 2,699
official passages. It then asks what the member says about the 300 sampled passages from
the computed features and from the public ones. The limits were set before the run:

| Measure | Limit |
| --- | --- |
| The member's predicted class agrees | at least 95% of the passages |
| Mean absolute difference in the member's probabilities | at most 0.02 |

Exact equality is not expected. The public authors report that the same passage scored in
another batch differs by about 0.009 in mean log-probability.

```sh
PYTHONPATH=src .venv/bin/python scripts/prepare_glm_likelihood_check.py --username daichongwei06
kaggle kernels push -p artifacts/glm_likelihood_check        # private; version 1
```

Before the push, the notebook's own cells ran locally against a stand-in Kaggle tree, with
stand-ins for the binary and the pipeline script.

### Result (November 29, 2026)

**Answer.** The public binary runs in a notebook of this project with Internet off, and at
the public speed. The check failed one of its two limits: the member's top label agreed on
85% of the passages, not 95%. The labels of the blend, which are what a submission holds,
were as accurate from the computed features as from the public ones.

| Measure | Limit set before the run | Result |
| --- | --- | --- |
| The member's predicted class agrees | at least 95% of the passages | **85.3%** (256 of 300): failed |
| Mean absolute difference in the member's probabilities | at most 0.02 | 0.0068: passed |

Both models scored all 300 passages (exit code 0), and every passage has the same token
count as in the public tables. The notebook ran for 46 minutes.

**How the features differ.** The absolute difference in a passage's mean log-probability:

| | GLM 5.3 Flash | GLM 5.3 |
| --- | ---: | ---: |
| Median | 0.0012 | 0.019 |
| Mean | 0.0084 | 0.081 |
| Passages that differ by more than 0.05 | 6 | 48 |
| Passages that differ by more than 1.0 | 1 | 8 |

- **Flash matches the public authors' figure** of about 0.009 between batches. GLM 5.3 is
  about ten times less stable, and a few passages get a quite different score.
- **The public tables hold the same kind of outlier.** Of the 8 large GLM 5.3 differences,
  the lower value is the public one for 6 and this run's for 2.
- **The cause was not established.** The recorded settings are the same as the public runs'
  and the GPUs are the same model. What differs is which passages share a batch of 8. The
  small differences are unrelated between the two models (correlation 0.01), as numerical
  noise would be; both models route every token to 8 of several hundred experts, where a
  small change can pick another expert. A few large differences hit the same passage under
  both models, which points to the batch. The binary's source was not read.
- **The member's top label is easy to move.** Out of fold the member alone is right on 22%
  of the passages, and it often holds several classes at nearly the same probability. Its
  probabilities moved by 0.0068 on average; its top label moved on 44 passages.

**What the differences do to the labels.** This comparison was added after the result above
was seen. As in the probe, each fold's member is fit on the public features of the other
folds, and the blend has the frozen weight and selection. The member then scores the 300
sampled passages twice: from the public features and from the computed ones.

| On the 300 sampled passages | Prompts held out | Subject areas held out |
| --- | ---: | ---: |
| System, correct | 190 | 200 |
| Blend from the public features, correct | 209 | 210 |
| Blend from the computed features, correct | 209 | 212 |
| Labels that differ between the two blends | 7 | 2 |
| GLM passages labelled correctly, of 39: system / public / computed | 13 / 30 / 30 | 14 / 27 / 29 |

- **The gain survives features that this project computed.** It is the same size from
  either set of features, on a sample scored with other batch-mates than in the public run.
- **300 passages measure the gain loosely.** The comparison shows that the two sets of
  features lead to nearly the same labels, not a new estimate of the gain.

**Speed.** Seconds per passage for the scoring itself, and the rest of each model's run:

| | GLM 5.3 Flash | GLM 5.3 |
| --- | ---: | ---: |
| Whole run, 300 passages | 1,058 s | 1,718 s |
| Scoring, per passage | 1.82 s | 3.28 s |
| Scoring in the two public runs, per passage | 1.76 s, 1.81 s | 3.19 s, 3.17 s |
| Loading the segments, tokenizing, starting | 511 s | 734 s |

- **Half of a 4,000-passage test takes about 3.2 hours** at these figures
  (511 + 734 + 2,000 × 5.10 seconds).
- **The fixed part of Flash was larger than in the public runs** (511 s against 236 s and
  303 s): the steps before its first segment took about three minutes here. For GLM 5.3 it
  was close (734 s against 585 s and 700 s).

**Guard for the submission notebook.** The notebook rehearses the stage on official
passages and stops if the member's answers are far from the recorded ones. The 95% limit
would stop a correct notebook, so the guard has new limits, chosen after this result and
placed between two measured cases:

| | Member's top label agrees | Mean probability difference |
| --- | ---: | ---: |
| Features computed with the right settings (this run) | 85.3% | 0.0068 |
| Features made with another prefix (the earlier public tables, same 300 passages) | 22.3% | 0.043 |
| **Guard** | **at least 70%** | **at most 0.02** |

The rehearsal scores 400 official passages in a new run with other batches, so it tests
these limits on data they were not chosen on.

```sh
kaggle kernels output daichongwei06/name-that-llm-glm-likelihood-check -p artifacts/glm_likelihood_check/run
PUBLIC=artifacts/glm-likelihood/public
RUN=artifacts/glm_likelihood_check/run/glm_likelihood
PYTHONPATH=src .venv/bin/python -m ntl.glm_likelihood_check --train data/raw/train.csv \
  --flash $PUBLIC/ntl-glm-prefix-ab-v1/out/flash_features.csv $PUBLIC/ntl-glm-prefix-ab-v2/out/flash_features.csv \
  --glm53 $PUBLIC/ntl-glm-prefix-ab-v1/out/glm53_features.csv $PUBLIC/ntl-glm-prefix-ab-v2/out/glm53_features.csv \
  --computed-flash $RUN/flash_features.csv --computed-glm53 $RUN/glm53_features.csv \
  --contrast-flash $PUBLIC/ntl-glm-likelihood-train-v3/out/flash_features.csv \
  --contrast-glm53 $PUBLIC/ntl-glm-likelihood-train-v3/out/glm53_features.csv \
  --folds artifacts/pool-adapt/folds.csv --split prompts \
  --reference artifacts/styledistance-adapt/reference-prompts.json \
  --adapted-scores artifacts/pool-adapt/compare/adapted-prompts-epoch2.parquet \
  --stage-2-comparison artifacts/pool-adapt/compare/comparison-prompts.json \
  --mix-recipe artifacts/pool-adapt/mix-recipe.json --recipe artifacts/glm-likelihood/recipe.json \
  --run-dir $RUN --costs artifacts/glm-likelihood/costs.json \
  --output artifacts/glm-likelihood/check-prompts.json
# Likewise for --split topics8. The command exits with an error: the 95% limit is not met.
```

## Submission notebook (private run, November 29, 2026)

**Answer.** The notebook runs end to end with Internet off and writes a valid submission.
Its rehearsal on official passages met the guard: the member's top label agreed on 91% of
the scored passages. Version 1 was then submitted and scored 0.645
([Submission result](#submission-result-59116106-november-29-2026-utc)).

The notebook is the 0.616 notebook with one more stage. After the system has scored the
test, the half of the passages with the most GLM probability is scored under both GLM
models, and on those passages the label is the largest entry of
`log p(system) + 1.0 · log p(member)`. The member and the weight are frozen
(`artifacts/glm-likelihood/recipe.json`, fit on all 2,699 official passages).

```sh
PYTHONPATH=src .venv/bin/python scripts/prepare_pool_submission.py --username daichongwei06 \
  --mix-recipe artifacts/pool-adapt/mix-recipe.json --start-recipe artifacts/pool-pretrain/mix-recipe.json \
  --glm-recipe artifacts/glm-likelihood/recipe.json \
  --glm-payload artifacts/glm-likelihood/public/v1-payload.tar.gz \
  --glm-costs artifacts/glm-likelihood/costs.json \
  --slug name-that-llm-glm-likelihood-submission --title "Name That LLM GLM likelihood submission" \
  --output-dir artifacts/glm_likelihood_submission
kaggle kernels push -p artifacts/glm_likelihood_submission       # private; version 1
```

The private run of `daichongwei06/name-that-llm-glm-likelihood-submission`, version 1, took
137 minutes:

| Check | Result |
| --- | --- |
| System on the rehearsal (4,000 copies of official passages) | Balanced accuracy 0.8562, limit 0.7220; labels reproduce the recorded ones on 99.875% |
| GLM stage on the rehearsal | 400 passages scored under both models (223 distinct) |
| Guard: the member's top label agrees with the recorded one | **91.3%** (limit 70%) |
| Guard: mean difference in the member's probabilities | 0.0070 (limit 0.02) |
| Labels the stage changed on the rehearsal | 62 of the 400 scored |
| GLM stage on the visible test | 2 of the 3 passages scored, no label changed |
| `submission.parquet` | 3 rows, the test's ids in order, valid labels |

- **The guard's limits were set on the check run and met on new data.** The rehearsal ran
  in another session, on another sample of official passages in other batches.
- **The rehearsal is not an estimate of the score.** The system and the member were both
  fit on the passages it scores.

**Two copies of a passage in one run differ as much as a copy differs from the public
table.** The rehearsal samples official passages with replacement, so 242 pairs of scored
rows hold the same passage. The absolute difference in mean log-probability:

| | GLM 5.3 Flash | GLM 5.3 |
| --- | ---: | ---: |
| Two copies in this run, median | 0.0010 | 0.021 |
| Two copies in this run, pairs above 0.05 | 0 of 242 | 24 of 242 |
| Two copies in this run, pairs above 1.0 | 0 | 2 |
| A copy against the public table, median (223 passages) | 0.0009 | 0.017 |

- **The instability of GLM 5.3 belongs to the computation**, not to a difference between
  this project's setup and the public one. The public tables, which the member was fit and
  validated on, carry it too.
- **The two large differences are between copies in different batches of 8.** Copies in the
  same batch differ by at most 0.12.

**Time.** Scoring cost 1.93 s (Flash) and 3.05 s (GLM 5.3) per passage, and 527 s and 903 s
per model besides.

| Part of a scored rerun on about 4,000 passages | Seconds |
| --- | ---: |
| Setup and fitting the system | about 970 |
| System on the test (as measured on the 4,000-row rehearsal) | about 1,670 |
| GLM stage on 2,000 passages | about 11,400 |
| **Total** | **about 14,000 (3.9 hours of the 9 allowed)** |

The rehearsal runs only when the test is the small visible file, so a scored rerun skips it.

**What the notebook does when something goes wrong in a scored rerun:**

| Event | What happens |
| --- | --- |
| The time is short (the GLM models must finish within 8 hours of the start) | Fewer passages are scored, in order of GLM probability. Below 50, the system's labels are submitted unchanged. |
| The binary or the pipeline fails for another reason | The notebook stops, and the submission fails without a score. |
| The stage would change more than 25% of all labels | The notebook stops, and the submission fails without a score. |

**Not established:**

- **The binary is another participant's build**, pinned by its hash. It was not rebuilt
  from the published patch.
- **Discussion 752084** (the host's ruling on generated data and flagged pool passages) has
  still not been read directly for this project. The system under this stage was pretrained
  on the Open Pool.
- **The offline gain may not carry over in full.** The 0.616 system scored 1.0 to 1.3 points
  below its offline estimates.

### Submission result (59116106, November 29, 2026 UTC)

Version 1 was submitted once, on the owner's decision. The check run had not met the limit
set for it.

```sh
.venv/bin/kaggle competitions submit name-that-llm \
  -k daichongwei06/name-that-llm-glm-likelihood-submission -v 1 -f submission.parquet \
  -m "0.616 system + GLM 5.3 likelihood member on the half with the most GLM probability"
```

| System | Prompts held out | Subject areas held out | Public leaderboard |
| --- | ---: | ---: | ---: |
| ¼ incumbent + ¾ stage-2 adapters (59086151) | 0.6264 | 0.6290 | 0.616 |
| The same with the GLM likelihood stage (59116106) | 0.6635 | 0.6653 | **0.645** |
| Change, in points | +3.71 | +3.63 | **+2.9** |

- **About four fifths of the offline gain carried over.** The public score is 1.8 and 2.0
  points below the two offline estimates; for the 0.616 system it was 1.0 and 1.3 below.
- **The gain is more than twice the noise of one public score.** A public study of this
  leaderboard found that identical code varies by up to 0.012 between submissions.
- **The scored rerun leaves no log.** The size of the gain says the stage ran. How many
  passages it scored, and how long it took, are not known.
- **The gain is larger than the stage's authors report on their stacks:** +0.7 public
  points for their first version on a 0.682 stack, and +1.5 more for the version used here.
  A plausible reading, not tested: a weaker system has more to gain from the same features.

**Position.** On the public leaderboard downloaded on November 29, 2026 (21:41 UTC), 0.645
is 3,485th of 7,441 teams; 0.616 would be 3,900th. The median team is at 0.632, 2,149 teams
are at 0.70 or above, 1,618 are at 0.716 or above (the score of the public notebook this
stage comes from), and the top score is 0.820.

## Next step

**No next experiment is decided.** The 0.645 system is the one to beat.

**Where the 0.645 system still errs, offline.** Points of balanced accuracy lost by the
candidate, out of fold on all 2,699 official passages. Computed once from the probe's
scores; exploratory:

| Errors | Prompts held out | Subject areas held out |
| --- | ---: | ---: |
| Between families | 13.6 | 13.8 |
| Among the five GPT models | 7.6 | 7.6 |
| Among the four Gemini models | 7.1 | 6.7 |
| Among the five Claude models | 5.3 | 5.2 |
| Between the two GLMs | 0.1 | 0.2 |
| **All errors** | **33.7** | **33.5** |

- **The two GLMs are no longer a source of error.**
- **Gemini 3.7 Flash against 3.8 Flash is the largest pair: 3.3 and 3.1 points.** The
  candidate confuses 46 and 44 passages of the two (prompts held out); the incumbent of
  October confused 47 and 45. The adapters did not move this pair, and the
  [pair specialist](gemini-pair.md) did not recover it either.
- **Claude Fable 5 against the two GLMs costs 3.0 points on both splits.** 52 of the 149
  Claude Fable 5 passages are still called a GLM (prompts held out).
- **The likelihood features have no more to give on that pair.** A logistic regression on
  the same 54 features, fit only on the Claude Fable 5 and GLM passages, separates them
  worse than the 18-class member does: area under the curve 0.62 and 0.61 on the two
  splits, against about 0.82 for the member and 0.84 for the candidate.
- **The other errors are spread thinly:** no other pair costs more than 1.6 points.

**Recommended: a second member trained like the adapters, on another backbone.**

- **Changes to the adapters have moved the public score most:** +14.4 points for pool
  pretraining and +4.3 for stage 2, against +2.9 for this stage.
- **The errors are spread over every family.** A general member addresses that; a
  specialist for one pair does not. The [GPT specialist](gpt-specialist.md) (+0.26 points)
  and the [Gemini pair specialist](gemini-pair.md) were not promoted.
- **The scored run has room:** about 3.9 of the 9 hours are used, and the whole present
  system scores 4,000 passages in about 28 minutes.
- **The cost is GPU time.** Pool pretraining of the present adapters took 12.4 hours on two
  T4s and stage 2 took 3.2 hours, out of Kaggle's weekly GPU quota.
- **The size of the gain is not known.** The public reports on adding a member to a stack
  are mixed, and none of them is reproduced here.

Before a second member leans further on the Open Pool, discussion 752084 should be read.
