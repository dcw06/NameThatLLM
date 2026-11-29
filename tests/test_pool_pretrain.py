"""Pool pretraining: a pinned selection that keeps validation clean, one resumable pass whose
path does not depend on the number of processes, and held-out scores for the official rows."""

import json
import multiprocessing
import os
import socket
import time

import numpy as np
import pandas as pd
import pytest

from ntl import neural, pool_compare, pool_pretrain
from ntl.constants import LABELS
from ntl.smoke import synthetic_frames

VOCABULARY = {"[PAD]": 0, "[EOS]": 1, "[UNK]": 2, ".": 3} | {
    f"ClassMarker{index:02d}": 4 + index for index in range(len(LABELS))}
CONFIG = pool_pretrain.PretrainConfig(
    retained_layers=3, readout_layers=(1, 2, 3), quantization="none", max_length=16, rank=2, alpha=4,
    adapter_learning_rate=1e-2, head_learning_rate=1e-2, warmup_fraction=0.1, micro_batch=4,
    step_batches=2, eval_batch=8)


def synthetic_pool(n_prompts: int = 12) -> pd.DataFrame:
    frame, _ = synthetic_frames(n_prompts=n_prompts)
    return pool_pretrain.validate_pool(pd.DataFrame({
        "id": [f"pool-{index:04d}" for index in range(len(frame))],
        "text": frame["text"].str.replace("Prompt theme", "Pool theme"), "model": frame["model"],
        "prompt_canon": frame["prompt_id"], "prompt_evidence": "own_text", "source_dataset": "synthetic/source",
        "flag_kb_proxy": [index % 3 == 0 for index in range(len(frame))], "flag_kb_proxy_after_ruling": False}))


def save_model(directory):
    """A four-block Qwen3 with a word-level tokenizer over the synthetic vocabulary."""
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(5)
    Qwen3ForCausalLM(Qwen3Config(
        vocab_size=len(VOCABULARY), hidden_size=16, intermediate_size=32, num_hidden_layers=4,
        num_attention_heads=2, num_key_value_heads=2, head_dim=8, max_position_embeddings=64,
        attention_dropout=0.0, pad_token_id=0, eos_token_id=1)).save_pretrained(directory)
    core = Tokenizer(WordLevel(VOCABULARY, unk_token="[UNK]"))
    core.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=core, pad_token="[PAD]", eos_token="[EOS]",
                            unk_token="[UNK]").save_pretrained(directory)
    return directory


def save_mistral(directory):
    """A four-block Mistral whose tokenizer opens every passage with a begin-of-sequence token."""
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from tokenizers.processors import TemplateProcessing
    from transformers import MistralConfig, MistralForCausalLM, PreTrainedTokenizerFast

    vocabulary = VOCABULARY | {"[BOS]": len(VOCABULARY)}
    torch.manual_seed(5)
    MistralForCausalLM(MistralConfig(
        vocab_size=len(vocabulary), hidden_size=16, intermediate_size=32, num_hidden_layers=4,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=64, attention_dropout=0.0,
        pad_token_id=0, eos_token_id=1, bos_token_id=vocabulary["[BOS]"])).save_pretrained(directory)
    core = Tokenizer(WordLevel(vocabulary, unk_token="[UNK]"))
    core.pre_tokenizer = Whitespace()
    core.post_processor = TemplateProcessing(single="[BOS] $A", special_tokens=[("[BOS]", vocabulary["[BOS]"])])
    PreTrainedTokenizerFast(tokenizer_object=core, pad_token="[PAD]", eos_token="[EOS]", unk_token="[UNK]",
                            bos_token="[BOS]").save_pretrained(directory)
    return directory


def accept_synthetic_snapshot():
    neural.validate_snapshot = lambda *_, **__: {"repo_id": "synthetic", "revision": "synthetic"}


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("peft")
    monkeypatch.setattr(neural, "validate_snapshot",
                        lambda *_, **__: {"repo_id": "synthetic", "revision": "synthetic"})
    official, _ = synthetic_frames(n_prompts=4)
    pool = synthetic_pool()
    manifest = pool_pretrain._manifest(pool, pool, "synthetic-sha", {
        "excluded_rows": 0, "train_fingerprint": pool_pretrain.fingerprint_frame(official)})
    return {"official": official, "pool": pool, "manifest": manifest, "model": save_model(tmp_path / "model")}


def run(tiny, output, **options):
    return pool_pretrain.train(tiny["official"], tiny["pool"], tiny["manifest"], tiny["model"], output, CONFIG,
                               device="cpu", **options)


def saved_state(directory):
    import torch

    checkpoint = pool_pretrain.latest_checkpoint(directory)
    return torch.load(checkpoint / "model.pt", map_location="cpu", weights_only=True)["state"]


def test_schedule_uses_every_row_and_fills_the_last_step():
    lengths = np.random.default_rng(0).integers(5, 60, size=50)
    config = pool_pretrain.PretrainConfig(micro_batch=4, step_batches=2)
    steps = pool_pretrain.schedule(lengths, config)
    assert steps.shape == (7, 2, 4)
    counts = np.bincount(steps.ravel(), minlength=50)
    assert counts.min() == 1 and counts.sum() == 56 and (counts == 2).sum() == 6
    assert np.array_equal(steps, pool_pretrain.schedule(lengths, config))
    # Within a step the two micro-batches are neighbours in length: less waiting between processes.
    spread = np.abs(lengths[steps[:, 0]].mean(axis=1) - lengths[steps[:, 1]].mean(axis=1)).mean()
    shuffled = np.random.default_rng(1).permutation(50)[:48].reshape(6, 2, 4)
    assert spread < np.abs(lengths[shuffled[:, 0]].mean(axis=1) - lengths[shuffled[:, 1]].mean(axis=1)).mean()
    with pytest.raises(ValueError):
        pool_pretrain.schedule(lengths[:5], config)


def test_class_weights_have_mean_one_and_equal_class_totals():
    targets = np.array([0] * 30 + [1] * 6 + list(range(2, len(LABELS))))
    weights = pool_pretrain.class_weights(targets)
    assert weights.mean() == pytest.approx(1.0)
    totals = np.bincount(targets, weights=weights)
    assert np.allclose(totals, totals[0])
    with pytest.raises(ValueError):
        pool_pretrain.class_weights(np.zeros(4, dtype=int))


def test_learning_rate_warms_up_then_decays_to_zero():
    factors = [pool_pretrain.learning_rate_factor(step, 100, 0.05) for step in range(100)]
    assert factors[0] == pytest.approx(0.2) and factors[4] == 1.0 and max(factors) == 1.0
    assert all(first >= second for first, second in zip(factors[4:], factors[5:])) and factors[-1] < 1e-3


def test_topic_linked_prompts_stay_out_and_the_selection_is_pinned():
    official = pd.DataFrame({
        "id": [f"t{i}" for i in range(6)], "prompt_id": ["p1", "p1", "p2", "p2", "p3", "p3"],
        "model": [LABELS[0], LABELS[1]] * 3,
        "text": ["explain the monty hall door goat car switch probability host", "explain monty hall switching doors goat car odds",
                 "explain photosynthesis chlorophyll sunlight plants glucose leaves", "explain how plants turn sunlight into glucose",
                 "explain volcano magma eruption lava ash crater", "explain lava flows from erupting volcano magma ash"]})
    special = [("x1", "own_text", "monty hall goat car switch doors host probability"),
               ("x1", "own_text", "a quiet harbour at dawn with fishing boats"),
               ("none", "none", "plants turn sunlight into glucose with chlorophyll in leaves"),
               ("none", "none", "glaciers carve valleys over many millennia")]
    filler = [(f"f{index}", "own_text", f"filler{index}a filler{index}b filler{index}c") for index in range(len(LABELS))]
    rows = special + filler
    pool = pool_pretrain.validate_pool(pd.DataFrame({
        "id": [f"e{index:02d}" for index in range(len(rows))], "text": [row[2] for row in rows],
        "model": [LABELS[index % len(LABELS)] for index in range(len(rows))],
        "prompt_canon": [row[0] for row in rows], "prompt_evidence": [row[1] for row in rows],
        "source_dataset": "synthetic/source", "flag_kb_proxy": False, "flag_kb_proxy_after_ruling": False}))
    selected, excluded, manifest = pool_pretrain.select(official, pool, "sha")
    # e00 answers p1's topic and e01 shares its pool prompt. e02 has no recovered prompt and is
    # judged alone; e03 shares only the "none" placeholder with it and stays.
    assert excluded == ["e00", "e01", "e02"] and "e03" in set(selected["id"])
    assert manifest["selected_rows"] == len(pool) - 3 and manifest["rows_above_tau"] == 2
    assert pool_pretrain.apply_selection(pool, excluded, manifest)["id"].tolist() == selected["id"].tolist()
    with pytest.raises(ValueError):
        pool_pretrain.apply_selection(pool, excluded[:2], manifest)
    with pytest.raises(ValueError):
        pool_pretrain.apply_selection(pool.iloc[1:], excluded[1:], manifest)
    with pytest.raises(ValueError):
        pool_pretrain.apply_selection(pool, ["e00", "e00", "e01"], manifest)


def test_only_the_audited_pool_release_is_accepted(tmp_path):
    pool = synthetic_pool(2)
    pool.to_parquet(tmp_path / "pool.parquet", index=False)
    with pytest.raises(ValueError, match="audited release"):
        pool_pretrain.load_pool(tmp_path / "pool.parquet")
    digest = pool_pretrain.sha256_file(tmp_path / "pool.parquet")
    assert len(pool_pretrain.load_pool(tmp_path / "pool.parquet", digest)) == len(pool)
    with pytest.raises(ValueError, match="duplicate"):
        pool_pretrain.validate_pool(pd.concat([pool, pool.head(1).assign(id="other")]))
    with pytest.raises(ValueError, match="18 competition labels"):
        pool_pretrain.validate_pool(pool[pool["model"] != LABELS[0]])


def test_a_pass_learns_scores_every_official_row_and_resumes_exactly(tiny, tmp_path):
    import torch

    status = run(tiny, tmp_path / "straight", eval_every=9)
    assert status["status"] == "complete" and status["step"] == status["total_steps"] == 27
    assert status["rows_seen"] == 216 and status["selection"]["kb_proxy_rows"] == 72
    evaluations = json.loads((tmp_path / "straight" / "evaluations.json").read_text())
    assert [item["step"] for item in evaluations] == [9, 18, 27]
    assert evaluations[-1]["log_loss"] < evaluations[0]["log_loss"] < np.log(len(LABELS)) + 0.5
    scores = pd.read_parquet(tmp_path / "straight" / "official-step000027.parquet")
    assert scores["id"].tolist() == tiny["official"]["id"].tolist()
    assert np.allclose(scores.drop(columns="id").sum(axis=1), 1.0)
    assert evaluations[-1]["balanced_accuracy"] == pytest.approx(pool_pretrain.official_metrics(
        pool_pretrain.targets_of(tiny["official"]), scores.drop(columns="id").to_numpy())["balanced_accuracy"])

    records = [json.loads(line) for line in (tmp_path / "straight" / "log.jsonl").read_text().splitlines()]
    assert [record["step"] for record in records] == [9, 18, 20, 27]
    assert all(set(record["guards"]) == {"peak", "saturated", "nan", "first_block"} for record in records)
    # The counters are filled during training, not only while scoring.
    assert all(record["guards"]["peak"]["block_output"] > 0 for record in records)
    assert status["saturated_elements"] == dict.fromkeys(pool_pretrain.GUARDS, 0) and "guards" in evaluations[0]

    partial = run(tiny, tmp_path / "resumed", max_steps=10, checkpoint_every=4, eval_every=9)
    assert partial["status"] == "partial" and partial["step"] == 10 and not partial["stopped_by_deadline"]
    assert sorted(path.name for path in (tmp_path / "resumed").glob("checkpoint-*")) == [
        "checkpoint-000008", "checkpoint-000010"]
    finished = run(tiny, tmp_path / "resumed", resume=tmp_path / "resumed", eval_every=9)
    assert finished["status"] == "complete" and finished["rows_seen"] == 216
    assert [item["step"] for item in json.loads((tmp_path / "resumed" / "evaluations.json").read_text())] == [
        9, 10, 18, 27]
    straight, resumed = saved_state(tmp_path / "straight"), saved_state(tmp_path / "resumed")
    assert set(straight) == set(resumed) and any("lora_B" in name for name in straight)
    assert all(torch.allclose(straight[name], resumed[name], atol=1e-6) for name in straight)
    # A checkpoint of another configuration is refused.
    other = pool_pretrain.PretrainConfig(**{**CONFIG.__dict__, "dropout": 0.1})
    with pytest.raises(ValueError, match="different configuration"):
        pool_pretrain.train(tiny["official"], tiny["pool"], tiny["manifest"], tiny["model"], tmp_path / "other",
                            other, device="cpu", resume=tmp_path / "resumed")


def test_guards_bound_hidden_states_count_what_they_bound_and_are_exact_within_range(tiny):
    import torch

    texts = tiny["pool"]["text"].tolist()[:6]

    def logits(limit):
        trainer = pool_pretrain.Trainer(tiny["model"], pool_pretrain.PretrainConfig(
            **{**CONFIG.__dict__, "clamp_hidden": limit}), "cpu")
        trainer.module.eval()
        with torch.inference_mode():
            encoded = {key: trainer._encode(texts)[key] for key in ("input_ids", "attention_mask")}
            output = trainer.module.backbone(**encoded, output_hidden_states=True, use_cache=False)
            return trainer, trainer.module(**encoded), [state.clone() for state in output.hidden_states]

    wide, reference, _ = logits(6.4e4)
    report = wide.guard_report()
    assert sum(report["saturated"].values()) == 0 and report["first_block"] is None
    assert 0 < report["peak"]["block_output"] < 6.4e4 and set(report["peak"]) == set(pool_pretrain.GUARDS)
    assert wide.guard_report()["peak"]["block_output"] == 0  # the report resets the counters
    _, unguarded, _ = logits(1e30)
    assert torch.equal(reference, unguarded)
    tight, bounded, hidden = logits(0.05)
    report = tight.guard_report()
    assert not torch.equal(bounded, reference)
    assert report["saturated"]["block_output"] > 0 and report["first_block"] == 0
    assert report["peak"]["block_output"] == pytest.approx(0.05) and report["peak"]["after_attention"] == pytest.approx(0.05)
    # transformers records each block's raw output, before the guard: the head must bound what it reads.
    assert max(float(state.abs().max()) for state in hidden[1:-1]) > 0.05
    # An infinite value entering the first block ends as finite scores, and the NaN it causes is
    # counted. The first block's recorded output is NaN there, and the head reads that depth.
    with torch.no_grad():
        wide.module.backbone.get_input_embeddings().weight[4] = float("inf")
    with torch.inference_mode():
        encoded = wide._encode(texts)
        scores = wide.module(input_ids=encoded["input_ids"], attention_mask=encoded["attention_mask"])
    report = wide.guard_report()
    assert torch.isfinite(scores).all() and sum(report["nan"].values()) > 0 and report["first_block"] == 0


def test_a_second_backbone_trains_and_its_opening_token_is_left_out_of_the_means(tiny, tmp_path, monkeypatch):
    import torch

    model = save_mistral(tmp_path / "mistral")
    trainer = pool_pretrain.Trainer(model, CONFIG, "cpu")
    opening = trainer.tokenizer.bos_token_id
    texts = tiny["pool"]["text"].tolist()[:5]
    encoded = trainer._encode(texts)
    assert trainer.unpooled == opening and (encoded["input_ids"][:, 0] == opening).all()
    # Adapters sit on the seven projections of each retained block, as on Qwen.
    assert sum("lora_A" in name for name in trainer.names) == 7 * CONFIG.retained_layers
    trainer.module.eval()

    def head(mask):
        pooled = neural.masked_layer_mean(states, mask, CONFIG.readout_layers)
        parts = pooled.view(len(texts), len(CONFIG.readout_layers), -1)
        return trainer.module.linear(torch.cat(
            [norm(parts[:, index]) for index, norm in enumerate(trainer.module.norms)], dim=-1))

    with torch.inference_mode():
        scores = trainer.module(input_ids=encoded["input_ids"], attention_mask=encoded["attention_mask"])
        states = trainer.module.backbone(input_ids=encoded["input_ids"], attention_mask=encoded["attention_mask"],
                                         output_hidden_states=True, use_cache=False).hidden_states
        text_only = encoded["attention_mask"].clone()
        text_only[:, 0] = 0
        assert torch.allclose(scores, head(text_only), atol=1e-6)
        assert not torch.allclose(scores, head(encoded["attention_mask"]), atol=1e-6)
    # Qwen's tokenizer adds no such token, so nothing is left out there.
    assert pool_pretrain.Trainer(tiny["model"], CONFIG, "cpu").unpooled is None
    status = pool_pretrain.train(tiny["official"], tiny["pool"], tiny["manifest"], model, tmp_path / "run", CONFIG,
                                 device="cpu", max_steps=4, eval_every=2)
    assert status["step"] == 4 and status["backbone"] == "synthetic" and status["model_revision"] == "synthetic"
    assert status["official"]["log_loss"] > 0 and status["skipped_steps"] == 0
    # Another backbone's checkpoint is refused: the identity records the revision it was trained on.
    monkeypatch.setattr(neural, "validate_snapshot", lambda *_, **__: {"repo_id": "synthetic", "revision": "another"})
    with pytest.raises(ValueError, match="different configuration"):
        pool_pretrain.train(tiny["official"], tiny["pool"], tiny["manifest"], model, tmp_path / "other", CONFIG,
                            device="cpu", max_steps=6, resume=tmp_path / "run")


def test_non_finite_gradients_stop_training_with_the_dedicated_error(tiny):
    import torch

    trainer = pool_pretrain.Trainer(tiny["model"], CONFIG, "cpu")
    with torch.no_grad():
        trainer.module.linear.weight.fill_(float("nan"))
    texts, targets = tiny["pool"]["text"].tolist(), pool_pretrain.targets_of(tiny["pool"])
    steps = pool_pretrain.schedule(trainer.lengths(texts), CONFIG)
    with pytest.raises(pool_pretrain.NonFiniteTraining):
        trainer.train_step(steps[0], 0, len(steps), texts, targets, np.ones(len(texts)))
    assert issubclass(pool_pretrain.NonFiniteTraining, RuntimeError) and pool_pretrain.NON_FINITE_EXIT == 3


def test_a_resumed_pass_accepts_only_declared_configuration_changes(tiny, tmp_path):
    run(tiny, tmp_path / "run", max_steps=4)
    lower = pool_pretrain.PretrainConfig(**{**CONFIG.__dict__, "clamp_hidden": 5.0e4})

    def resume(**options):
        return pool_pretrain.train(tiny["official"], tiny["pool"], tiny["manifest"], tiny["model"], tmp_path / "run",
                                   lower, device="cpu", resume=tmp_path / "run", max_steps=6, **options)

    with pytest.raises(ValueError, match="different configuration"):
        resume()
    with pytest.raises(ValueError, match="different configuration"):
        resume(changed=("dropout",))
    status = resume(changed=("clamp_hidden",))
    assert status["step"] == 6 and status["config_changes"] == [
        {"step": 4, "changed": {"clamp_hidden": [6.4e4, 5.0e4]}}]
    progress = json.loads((tmp_path / "run" / "checkpoint-000006" / "progress.json").read_text())
    assert progress["config_changes"] == status["config_changes"] and progress["identity"]["config"]["clamp_hidden"] == 5.0e4
    # Continuing under the new configuration needs no further declaration, and keeps the record.
    again = pool_pretrain.train(tiny["official"], tiny["pool"], tiny["manifest"], tiny["model"], tmp_path / "run",
                                lower, device="cpu", resume=tmp_path / "run", max_steps=8)
    assert again["step"] == 8 and again["config_changes"] == status["config_changes"]


def test_a_passed_deadline_saves_the_start_and_reports_a_partial_pass(tiny, tmp_path):
    status = run(tiny, tmp_path / "late", deadline=time.time() - 1)
    assert status["status"] == "partial" and status["stopped_by_deadline"] and status["step"] == 0
    assert (tmp_path / "late" / "checkpoint-000000" / "progress.json").is_file()
    assert status["official"]["log_loss"] > 0


def _process(rank, world, port, tiny, output, options):
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(world), MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    accept_synthetic_snapshot()
    run(tiny, output, **options)


def test_two_processes_follow_the_single_process_path(tiny, tmp_path):
    import torch

    if not torch.distributed.is_available():
        pytest.skip("torch.distributed is unavailable")
    run(tiny, tmp_path / "one", max_steps=6)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    context = multiprocessing.get_context("spawn")
    workers = [context.Process(target=_process, args=(rank, 2, port, tiny, tmp_path / "two", {"max_steps": 6}))
               for rank in range(2)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=300)
    assert [worker.exitcode for worker in workers] == [0, 0]
    status = json.loads((tmp_path / "two" / "status.json").read_text())
    assert status["processes"] == 2 and status["step"] == 6 and status["rows_seen"] == 48
    one, two = saved_state(tmp_path / "one"), saved_state(tmp_path / "two")
    assert all(torch.allclose(one[name], two[name], atol=1e-5) for name in one)
    first = pd.read_parquet(tmp_path / "one" / "official-step000006.parquet").drop(columns="id").to_numpy()
    second = pd.read_parquet(tmp_path / "two" / "official-step000006.parquet").drop(columns="id").to_numpy()
    assert np.allclose(first, second, atol=1e-4)


def test_comparison_takes_each_folds_mix_weight_from_the_other_folds():
    official, _ = synthetic_frames(n_prompts=10)
    truth = pool_pretrain.targets_of(official)
    folds = official["prompt_id"].str[-1].astype(int).to_numpy() % 5
    weak = np.random.default_rng(0).dirichlet(np.ones(len(LABELS)), size=len(official))
    strong = 0.2 * weak + 0.8 * np.eye(len(LABELS))[truth]
    # Wrong on fold 0 only, and confidently so: every other fold still sees it as the better system.
    strong[folds == 0] = np.eye(len(LABELS))[(truth[folds == 0] + 1) % len(LABELS)]
    report = pool_compare.compare(official, strong, weak, folds, samples=200)
    # Fold 0's weight comes from folds 1-4, where the newcomer is right: it is trusted, and fails.
    assert report["mix_weight_by_fold"][0] >= 0.5 and report["systems"]["mix"]["by_fold"][0] == 0.0
    assert all(weight in pool_compare.MIX_WEIGHTS for weight in report["mix_weight_by_fold"])
    assert report["systems"]["pool_only"]["balanced_accuracy"] == pytest.approx(0.8)
    assert set(report["comparisons"]) == {"pool_only_minus_incumbent", "mix_minus_incumbent", "mix_minus_pool_only"}
    assert report["comparisons"]["pool_only_minus_incumbent"]["balanced_accuracy_delta"] > 0.5
    # A worse newcomer gets weight zero everywhere, and the mix is the incumbent exactly.
    perfect = np.eye(len(LABELS))[truth]
    same = pool_compare.compare(official, weak, perfect, folds, samples=200)
    assert set(same["mix_weight_by_fold"]) == {0.0}
    assert same["comparisons"]["mix_minus_incumbent"]["balanced_accuracy_delta"] == 0.0


def test_benchmark_records_speed_for_each_setting(tiny, tmp_path):
    results = pool_pretrain.benchmark(tiny["pool"], tiny["model"], tmp_path, CONFIG, [(4, True), (8, False)],
                                      device="cpu", steps=4, sample=64)
    assert [(item["micro_batch"], item["gradient_checkpointing"]) for item in results] == [(4, True), (8, False)]
    assert all(item["seconds_per_row"] > 0 and not item["out_of_memory"] for item in results)
    report = json.loads((tmp_path / "benchmark-run.json").read_text())
    assert report["eval_seconds_per_row"] > 0 and len(report["settings"]) == 2
