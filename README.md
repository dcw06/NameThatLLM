# Name That LLM

Reproducible setup for [Kaggle Name That LLM](https://www.kaggle.com/competitions/name-that-llm).
Local development uses Python 3.12. Training and scoring target free Kaggle NVIDIA GPUs.

The selected initial neural backbone is **Qwen/Qwen3-8B-Base**, pinned to revision
`49e3418fbbbca6ecbdf9608b4d22e5a407081db4`. The first executable neural experiment
uses the first 24 decoder blocks with frozen hidden-state features and a linear classifier.
It removes the unused language-model output head. NF4 is an explicit memory-saving
configuration that needs its own validation. This is an initial choice based on public
competition evidence, not a result of our own model comparison.

Read [the selection evidence](docs/model-selection.md), [Kaggle workflow](docs/kaggle.md),
and [experiment protocol](docs/experiments.md). For a first API submission without
preparing neural weights or wheel datasets, see [the API guide](docs/kaggle-api.md).
The [QLoRA experiment](docs/lora.md) adapts Qwen3-8B-Base with nested prompt-grouped
selection and an adapters-disabled control.
The [DeBERTa Gemini-version diagnostic](docs/gemini-deberta.md) records a completed
five-fold experiment on the 570 correctly routed Gemini passages.
The [frozen embedding comparison](docs/frozen-gemini.md) evaluates StyleDistance and
Qwen3-Embedding-0.6B with logistic regression and nested prompt-grouped validation.
The [four-version CPU specialist](docs/cpu-gemini-specialist.md) tests task specialization
and a nested StyleDistance blend, including end-to-end scores on all 2,699 rows.
The [CPU–Qwen blend](docs/qwen-blend.md) validates frozen Qwen3-8B-Base features on all
18 classes, a nested score blend, its audit, and the offline submission notebooks.
The [Claude–GLM specialist](docs/claude-glm.md) redistributes the blend's probability on the
five Claude and two GLM classes, using frozen Qwen plus StyleDistance features.
The [18-class StyleDistance head](docs/styledistance-head.md) tests whether that signal also
helps the other classes, blended after the specialist.
The [Gemini pair specialist](docs/gemini-pair.md) tests whether training on Gemini 3.7 and
3.8 Flash alone recovers the system's errors between the two.
The [adapted StyleDistance experiment](docs/styledistance-adapt.md) fine-tunes StyleDistance's
top four layers on the Claude and GLM passages and mixes it into the Claude–GLM specialist.
[Pool pretraining](docs/pool-pretrain.md) trains the Qwen3-8B-Base adapters on the public Open
Pool before any official passage is seen: stage 1 of a two-stage adaptation. It scores 0.5942
on the official passages, and 0.6183 mixed with the incumbent. That mix scored **0.573** on
the public leaderboard.
[Stage 2](docs/pool-adapt.md) adapts those adapters to the official passages for two epochs,
validated with prompts and with whole subject areas held out. The adapters rise to 0.6220.
Mixed with the incumbent they beat the first mix by +2.8 points with subject areas held out,
but by only +0.4 with prompts held out, so the rule for replacing it was not met. Submitted
anyway on the owner's decision, the stage-2 mix scored **0.616** on the public leaderboard.
The [GLM likelihood probe](docs/glm-likelihood.md) adds public likelihood features under the
open-weight GLM 5.3 models. Offline it lifts that system to 0.6635 (+3.7 points), mostly by
telling GLM 5.3 from GLM 5.3 Flash. A private check run computed the features in a notebook
of this project: the blend's labels from them are as accurate as from the public features.
Submitted with this stage, the system is the current best: **0.645** on the public
leaderboard, +2.9 points.
A [second member](docs/second-member.md) is being trained the same way as the adapters on
another backbone, Mistral-7B-v0.3. The first of two pretraining sessions is finished (60% of
the pass): alone, without any official passage in training, it scores 0.5353 offline, and at
half of the pass it was 3.5 points behind the first member at the same point. The second
session is running (December 1, 2026); stage 2 follows, and nothing about the mix is decided.

## Local setup

```sh
make setup
make doctor
make verify-local
make smoke
```

`uv` must be installed. The setup uses a project-local managed Python and environment;
it does not alter the system Python. Exact direct and transitive dependencies live in
`uv.lock`. The default install has CPU tools and tests; PyTorch/model weights are optional.
`make neural-setup` adds the pinned local neural stack. CUDA-only bitsandbytes is a
separate `gpu` extra and is not installed on macOS.

The smoke dataset is entirely synthetic and tests execution and artifact contracts.
Its score does not estimate competition performance.

## Competition data

Accept the rules yourself using your Kaggle account, then download the official files
into `data/raw/`. Do not put API tokens in chat, tracked files, or notebooks.
The download helper uses an existing Kaggle credential configuration and never accepts rules:

```sh
uv run --extra kaggle python scripts/download_data.py
make check-data
make cv
make train
make predict
```

You may also use Kaggle's Download All button and extract `train.csv`, `test.csv`, and
`sample_submission.parquet` directly into `data/raw/`. The hidden test is available only
in the scoring rerun. Visible test rows are examples; all code accepts arbitrary row counts.

## Kaggle notebooks

Generated notebooks embed this package's source so a scored run does not need internet
or a separate source dataset. Regenerate with `make notebooks` after code changes.
See [the exact upload and model-input steps](docs/kaggle.md).

Two online preparation notebooks create hash-locked dependency wheels and download the
pinned public model snapshot. The CPU and GPU notebooks run in isolated environments
using those offline inputs, preventing conflicts with Kaggle's preinstalled packages.
No model weights, competition files, paid services, or account actions are needed for local
setup and the synthetic smoke run.

## Artifacts and validation

The baseline writes fold manifests, OOF predictions, balanced accuracy, class recalls,
confusion matrices, fitted models, and metadata. Train/validation prompts stay disjoint;
each fold fits its own vocabulary, scalers, and classifier. Duplicate IDs are rejected;
identical passages are retained and reported for ambiguity and possible leakage.
Neural artifact metadata also records the immutable
backbone revision, quantization, truncation, readout layers, and token limit.

Raw data, model files, caches, credentials, and generated predictions are ignored by Git.
Load serialized artifacts only from this project or a trusted source: joblib uses pickle.

## Status

The first official-data CPU baseline has completed prompt-grouped validation: 0.363368
locally and 0.359667 on Kaggle using the same fold assignments. See
[the first-run record](docs/first-run.md) for environments and submission details.
The first Kaggle submission completed successfully with public balanced accuracy **0.360**.
On the fixed 570-row Gemini-version diagnostic, CPU accuracy is 51.05%; frozen
StyleDistance reaches 44.39%, frozen Qwen3-Embedding-0.6B 32.63%, and the earlier
fine-tuned DeBERTa recipe 29.12%. These conditional diagnostic scores are separate
from the full competition score. A four-version CPU specialist reaches 51.93% and its
nested StyleDistance blend 51.75%. Both are within prompt-resampling noise of the
reference, and end-to-end grouped balanced accuracy moves only from 0.359667 to 0.361519
and 0.361148. A training probe shows that the DeBERTa loop fits a small subset and
reproduces the flat loss without AMP: the recipe underfits rather than failing to train.
Frozen Qwen3-8B-Base features with an 18-class head reach 0.4386 grouped balanced
accuracy. The nested CPU–Qwen blend (`w = 0.25`) reaches 0.4541, +9.45 points over the
recorded CPU reference across all five folds. Extraction takes 509 s for 2,699 passages
on one T4 at 5.25 GB of peak memory. Its offline submission (57685450) scored **0.421**
public balanced accuracy, against 0.360 for the CPU baseline; the cross-validation gap is
discussed in [the blend record](docs/qwen-blend.md#submission-result). A
[topic-grouped check](docs/qwen-blend.md#topic-grouped-validation) finds Qwen's 7.5-point
lead over the CPU unchanged when whole subject areas are held out. That is no sign that topic
shift explains the gap, though the check cannot rule it out. [QLoRA adaptation](docs/lora.md)
does not improve on the current system. The adapted model alone reaches 0.4334, no better than
its adapters-disabled control (0.4379). Its nested blend with the current system reaches 0.4545
(+0.04 points, 95% interval [−0.81, +0.89]), so the current system stays.
A [Claude–GLM specialist](docs/claude-glm.md) on frozen Qwen plus StyleDistance features
raises grouped balanced accuracy to 0.4701 (+1.60 points, 95% interval [+0.78, +2.41]). It
improves every fold and all seven of its classes, and its Qwen-only control gains nothing.
With whole subject areas held out, it adds +0.74 points. Its offline submission (57721458)
scored **0.429** public balanced accuracy, +0.8 points over the blend: about the gain that
the topic-held-out check predicted. Adding frozen LUAR-MUD or LUSR features to that specialist
does not help (−0.04 points, 95% interval [−0.70, +0.63]), so neither is promoted. Nor does
an 18-class Qwen + StyleDistance head blended after the specialist (−0.11 points, 95%
interval [−0.67, +0.41]): it gains a little on GPT-5.6 Terra and loses more elsewhere.
A binary Gemini 3.7 / 3.8 Flash specialist changes nothing (0.00 points, 95% interval
[−0.37, +0.41]). Neither CPU nor frozen-Qwen features separate the pair better than the
system's own forced choice (54–61% against 59.7%).
Adapting StyleDistance's top four layers on the Claude and GLM passages, mixed into the
Claude–GLM specialist, does not help either (−0.19 points, 95% interval [−0.41, +0.04]).
On held-out passages the adapted embeddings separate those seven classes no better than
the frozen ones.
A [seven-marker Gemini 3.7 / 3.8 study](docs/gemini-marker-study.md) (word lists, semicolons
and colons) fails its prompt gate (−0.19 points, 95% interval [−0.52, +0.19]); length plus markers
separate the pair at 59.3%, against the incumbent's forced 59.7%.
A [fixed-C seven-marker scoring model](docs/gemini-binary-scoring.md) gets 175 of the 300 pair
passages right on held-out folds, against the incumbent's forced 179.
A [five-class GPT specialist](docs/gpt-specialist.md) mixed into the incumbent's GPT mass gains
+0.26 points (95% interval [−0.30, +0.81]), short of the +0.5 promotion rule. It raises Luna, Sol and
Terra recall by 2–4 points each, at a cost to Qwen3.8 Max.
An [inspection of the Fable / GLM errors](docs/fable-glm-errors.md) finds that most are not narrow:
the true label is second in 48 of 127, and even an in-sample rescaling of the scores recovers about
one passage, so these errors need information the current features lack.
Adding a [block of explicit grammatical features](docs/grammar-block.md) (part-of-speech shares,
clause, voice and modality rates, from a pinned spaCy parse) to that specialist changes nothing
(−0.04 points, 95% interval [−0.41, +0.33]); on its own the block separates the seven classes far
less well than StyleDistance.
[DeTeCtive's authorship embeddings](docs/detective-gpt.md) (its Deepfake checkpoint) separate the five
GPT versions at only 25% (chance 20%), and adding them to the GPT specialist changes nothing (0.00
points, 95% interval [−0.59, +0.63]).
[READER fingerprints](docs/reader-gpt.md) from its Qwen3-8B preset (layer-2 DCT trajectory) separate
the GPT versions far better (48.7% from the mean alone), but add nothing beyond the current features:
the GPT specialist with them gains +0.15 points (95% interval [−0.48, +0.81]).
[External training passages](docs/external-data.md) (6,223 verified rows of a public CC BY 4.0 dataset,
8 labels) added to the CPU model's training lose 1.07 points (95% interval [−2.19, +0.08]): the
augmented classes are predicted more often, at the expense of the 10 without external data.
A [matched GLM 5.3 / GLM Flash comparison](docs/glm-pair.md) (316 Z.AI-served external passages from
shared prompts) moves a CPU-feature binary classifier from 51.7% to 53.3%, below the incumbent's own
forced choice (57.3%), so no integration followed.
On [Qwen + StyleDistance features](docs/glm-pair-qwen.md) the same matched passages lower the binary
classifier from 56.7% to 54.0% (95% interval for the change [−7.7, +2.3]), again tilting it toward
Flash. Version 2 of that dataset withdrew 1,120 rows built with Kaggle Benchmarks quota; only version
2 is used from now on (see [external-data.md](docs/external-data.md)).
[Pool pretraining](docs/pool-pretrain.md) of the Qwen3-8B-Base adapters: one class-weighted pass
over 218,186 passages of the public Open Pool (version 17), with no official passage in training.
The pass reached 93.6% in two Kaggle sessions (about 12.4 hours of training on two T4s). The
first session stopped at step 983 of 6,819 on float16 overflow in the residual stream; guards
that hold hidden states within 64,000 let the second continue from its step-750 checkpoint.
On all 2,699 official passages the pool-only adapters reach **0.5942** balanced accuracy, +12.41
points over the incumbent's 0.4701 (95% interval [+10.14, +14.67]). An equal mix with the
incumbent reaches **0.6183** (+14.82 points, [+12.89, +16.78]). The adapters gain in 15 of 18
classes and lose 8 points on GLM 5.3. With subject areas held out instead of prompts, the mix
(0.6009) is within a point of the adapters alone. An offline
[submission notebook](docs/pool-pretrain.md#submission-notebook-november-28-2026) for the equal
mix ran on Kaggle in 38 minutes; rescoring 4,000 official passages there agrees with the
recorded predictions on 99.9% of rows. Submitted (59071493), it scored **0.573** public
balanced accuracy, +14.4 points over the incumbent's 0.429 and 2.8 to 4.5 points below the
offline estimates. [Stage 2](docs/pool-adapt.md) (two epochs on the official passages, run on
November 28, 2026) lifts the adapters alone from 0.5942 to **0.6220** with prompts held out
(+2.78 points, 95% interval [+1.41, +4.18]) and to 0.6264 with subject areas held out. The
candidate, the incumbent mixed with the stage-2 adapters at a cross-fitted weight (¾ in nine
of ten folds), scores 0.6223 and 0.6290 against the submitted mix's 0.6183 and 0.6009: +0.41
points with prompts held out ([−0.78, +1.63]) and +2.81 with subject areas held out
([+1.56, +4.11]). The rule fixed before the run asked for a clear gain on both, so the
candidate does not replace the submitted system under it.
Its [submission notebook](docs/pool-adapt.md#submission-notebook) was prepared anyway and ran
on Kaggle in 43 minutes with both of its checks passing. Submitted on the owner's decision
(59086151), it scored **0.616** public: +4.3 points over the previous submission, more than
either offline split gave (+0.8 and +2.8 at the frozen weights).
The [GLM likelihood probe](docs/glm-likelihood.md) (November 28, 2026) fits a logistic
regression on public likelihood features of the official passages under the open-weight GLM
5.3 and GLM 5.3 Flash models, and blends it into the 0.616 system on the half of the
passages with the most GLM probability. Out of fold the system rises from 0.6264 to
**0.6635** with prompts held out (+3.71 points, 95% interval [+2.70, +4.70]) and from 0.6290
to 0.6653 with subject areas held out (+3.63, [+2.52, +4.71]). Recall of GLM 5.3 goes from
33% to 74% and of GLM 5.3 Flash from 41% to 77%; Claude Fable 5 stays the weakest class at
about 38%. The features were computed by other participants.

A private check run (November 29, 2026) scored 300 official passages under both models in a
notebook of this project, with Internet off. The features are not equal to the public ones:
the member's top label agreed on 85% of the passages, below the 95% limit set for the check.
The blend's labels were as accurate from the computed features as from the public ones (209
and 209 correct of 300 with prompts held out, 212 and 210 with subject areas held out;
system 190 and 200). Scoring takes 1.8 and 3.3 seconds per passage, so half of a
4,000-passage test takes about 3.2 hours.

The submission notebook with this stage ran privately on Kaggle (November 29, 2026;
`daichongwei06/name-that-llm-glm-likelihood-submission`, version 1, 137 minutes). Its
rehearsal scored 400 official passages under both models: the member's top label agreed
with the recorded one on 91% of them, above the 70% guard that replaced the check's limit.
Two copies of one passage in the same run differ as much as a copy differs from the public
table, so the instability of the GLM 5.3 features belongs to the computation. A scored
rerun was estimated at 3.9 of the 9 hours allowed. Submitted on the owner's decision
(59116106, November 29, 2026), it scored **0.645** public: +2.9 points over the 0.616
system, about four fifths of the offline gain, and 1.8 to 2.0 points below the offline
estimates. That is 3,485th of 7,441 teams; the median team is at 0.632. Offline, the
system's remaining errors are spread over every family; the largest pair is Gemini 3.7
Flash against 3.8 Flash (3.1 to 3.3 points). No next experiment is decided; the
[write-up](docs/glm-likelihood.md#next-step) recommends a second pool-pretrained member.
The written final deadline is January 13, 2027, while live metadata previously showed
January 14; plan for the earlier date until the host resolves the discrepancy.
