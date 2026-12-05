# Name That LLM

Given a passage of AI-generated text, can you tell which of **18 language models** wrote it? This project builds and evaluates classifiers for Kaggle’s Name That LLM competition.

The best submission reached **66.2% balanced accuracy** on Kaggle’s public leaderboard, up from **36.0%** for the CPU baseline (**+30.2 percentage points**).

[Competition](https://www.kaggle.com/competitions/name-that-llm) · [Best submission write-up](docs/prompt-mates.md#submission-result-59373234-december-5-2026-utc) · [Try the baseline](#run-locally)

## Results

Balanced accuracy averages recall across the 18 model labels, giving each label equal weight. The table shows public leaderboard scores for successive submissions.

| Submission | What changed | Public score |
| --- | --- | ---: |
| [CPU baseline](docs/first-run.md) | Logistic regression on word and character TF-IDF and writing-style features | 36.0% |
| [Frozen Qwen blend](docs/qwen-blend.md#submission-result) | Blended the CPU predictions with a classifier trained on frozen Qwen3-8B-Base features | 42.1% |
| [Claude–GLM specialist](docs/claude-glm.md#submission-result) | Used Qwen and StyleDistance features to refine predictions across seven Claude and GLM labels | 42.9% |
| [Stage 1 · Open Pool pretraining](docs/pool-pretrain.md#submission-result-59071493-november-28-2026) | Trained Qwen adapters on a public pool of 218,186 passages and blended them with the previous system | 57.3% |
| [Stage 2 · Competition-data adaptation](docs/pool-adapt.md#submission-result-59086151-november-29-2026-utc) | Continued training those adapters on the official training passages and reweighted the blend | 61.6% |
| [GLM likelihood specialist](docs/glm-likelihood.md#submission-result-59116106-november-29-2026-utc) | Used likelihood scores from GLM 5.3 and GLM 5.3 Flash to refine predictions on passages most likely to be from either model | 64.5% |
| [Second set of adapters](docs/second-member.md#submission-result-59223283-december-1-2026-utc) | Trained the same adapters on Mistral-7B-v0.3 and gave them a quarter of the adapters’ share of the blend | 65.3% |
| [Pairs of test passages](docs/prompt-mates.md#submission-result-59373234-december-5-2026-utc) | Compared each test passage with another test passage written for the same prompt, found by text similarity | **66.2%** |

On the 2,699 labeled competition passages, the system before the last step scored **67.39%** in validation with prompts held out and **67.09%** with entire subject areas held out ([details](docs/second-member.md#result-december-1-2026)). The last step adds between almost nothing and about **one point** to that, depending on how many test passages share a prompt with another one ([details](docs/prompt-mates.md#step-4-result-december-2-2026)). The GLM specialist raised recall from **33% to 74%** for GLM 5.3 and from **41% to 77%** for GLM 5.3 Flash on the prompt split. [See the validation results](docs/glm-likelihood.md#results-november-28-2026).

## Run locally

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run these commands from the repository root. The setup uses a project-local Python 3.12 environment with dependencies pinned in `uv.lock`.

```sh
make setup
make doctor
make smoke
```

The smoke run uses synthetic data and runs on a CPU. It checks that the pipeline runs and writes its expected artifacts. Run `make verify-local` for linting, tests, and a check that the generated notebooks are up to date.

### Train on competition data

Accept the competition rules on Kaggle, then place `train.csv`, `test.csv`, and `sample_submission.parquet` in `data/raw/`. You can download them in the browser or use the first command below with an existing Kaggle credential configuration. The hidden test set is available during Kaggle’s scoring rerun.

```sh
uv run --extra kaggle python scripts/download_data.py
make check-data
make cv
make train
make predict
```

Skip the download command if you already placed the files in `data/raw/`. The CPU baseline writes fold assignments, out-of-fold predictions, per-model recall, and a confusion matrix. Each fold fits its own preprocessing and classifier, and passages from the same prompt stay together. `make predict` writes `artifacts/submission.parquet`. [Experiment protocol](docs/experiments.md)

### Run on Kaggle

The [Kaggle workflow](docs/kaggle.md) shows how to prepare dependencies and model weights for offline CPU and GPU notebooks. The [API guide](docs/kaggle-api.md) covers a first CPU submission. Run `make neural-setup` for the optional local PyTorch stack and `make notebooks` to regenerate the checked-in notebooks after source changes.

## Experiment notes

The largest leaderboard gain came from pretraining on the public Open Pool (**+14.4 points**). Early [QLoRA adaptation](docs/lora.md) and a [Gemini 3.7 vs. 3.8 Flash specialist](docs/gemini-pair.md) produced little change in held-out scores. A [second set of adapters on Mistral-7B-v0.3](docs/second-member.md) added **+0.8 points** and [comparing test passages of the same prompt](docs/prompt-mates.md) added **+0.9 points**. Each is less than a public score varies between identical submissions (up to 1.2 points).

<details>
<summary>More experiment records</summary>

| Topic | Records |
| --- | --- |
| Backbone and features | [Backbone selection](docs/model-selection.md), [frozen embeddings](docs/frozen-gemini.md), [18-class StyleDistance classifier](docs/styledistance-head.md), [adapted StyleDistance](docs/styledistance-adapt.md) |
| Gemini versions | [DeBERTa](docs/gemini-deberta.md), [CPU specialist](docs/cpu-gemini-specialist.md), [writing markers](docs/gemini-marker-study.md), [binary scoring](docs/gemini-binary-scoring.md) |
| Claude, GLM, and GPT | [Fable and GLM error analysis](docs/fable-glm-errors.md), [GPT specialist](docs/gpt-specialist.md), [grammar features](docs/grammar-block.md), [DeTeCtive embeddings](docs/detective-gpt.md), [READER fingerprints](docs/reader-gpt.md) |
| External data | [Data audit](docs/external-data.md), [matched GLM prompts](docs/glm-pair.md), [matched prompts with Qwen and StyleDistance](docs/glm-pair-qwen.md), [n-gram model on the Open Pool](docs/ngram-member.md) |

</details>
