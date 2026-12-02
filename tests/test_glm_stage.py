"""The GLM likelihood stage freezes the member, scores a prefix of the passages with the most
GLM probability, and changes labels only there."""

import hashlib
import json
import time

import numpy as np
import pandas as pd
import pytest

from ntl import glm_likelihood as gl
from ntl import glm_likelihood_check, glm_stage
from ntl.constants import LABELS
from ntl.data import write_probabilities
from ntl.pool_pretrain import targets_of

GLM, FLASH = LABELS.index("glm-5.3"), LABELS.index("glm-5.3-flash")
COSTS = {"flash": {"fixed": 0.0, "per_passage": 0.001}, "glm53": {"fixed": 0.0, "per_passage": 0.001}}
# A stand-in for the public pipeline: it writes the feature table of the first --keep passages
# of the query, with features looked up by text, or stops as the real one does without time.
PIPELINE = '''
import argparse, json, os, sys
import pandas as pd
p = argparse.ArgumentParser()
for name in ("--bin", "--segs", "--csv", "--out", "--tag", "--work", "--seq-batch", "--state-dtype",
             "--max-text-tokens", "--prefix", "--user-template", "--budget-s", "--shrink-min"):
    p.add_argument(name, required=True)
a = p.parse_args()
plan = json.load(open(os.path.join(a.bin, "plan.json")))
if plan.get("exit", {}).get(a.tag):
    sys.exit(plan["exit"][a.tag])
assert "{user}" in a.prefix and a.max_text_tokens == "160" and float(a.budget_s) > 0
query = pd.read_csv(a.csv)
known = pd.read_csv(os.path.join(a.bin, a.tag + ".csv")).set_index("text")
kept = query.iloc[:plan.get("keep", {}).get(a.tag, len(query))]
table = known.loc[kept["text"]].reset_index(drop=True)
table.insert(0, "id", kept["id"].astype(str).to_numpy())
table.to_csv(os.path.join(a.out, a.tag + "_features.csv"), index=False)
open(os.path.join(a.out, a.tag + "_scores.npz"), "w").write("arrays")
'''


def official_frame(prompts=10):
    rows = [{"id": f"{prompt:02d}-{index:02d}", "prompt_id": f"p{prompt:02d}", "text": f"passage {prompt} {index}",
             "model": label} for prompt in range(prompts) for index, label in enumerate(LABELS)]
    return pd.DataFrame(rows)


def system_scores(truth, rng):
    """A system that knows every class except which of the two GLMs wrote a GLM passage."""
    scores = np.full((len(truth), len(LABELS)), 0.01)
    scores[np.arange(len(truth)), truth] = 1.0
    pair = np.isin(truth, [GLM, FLASH])
    scores[np.ix_(pair, [GLM, FLASH])] = 1.0 + 0.01 * rng.random((int(pair.sum()), 2))
    return scores / scores.sum(axis=1, keepdims=True)


@pytest.fixture
def frozen(tmp_path):
    """Official passages, public tables in which each model favours its own class, the report
    of ntl.glm_likelihood on them, and the recipe frozen from it."""
    official, rng = official_frame(), np.random.default_rng(7)
    official.to_csv(tmp_path / "train.csv", index=False)
    ids, truth = official["id"].to_numpy(), targets_of(official)
    public = {}
    for model, own in (("flash", FLASH), ("glm53", GLM)):
        values = rng.normal(size=(len(official), len(gl.FEATURES)))
        values[:, gl.FEATURES.index("lp_mean")] += 6.0 * (truth == own)
        public[model] = values
        pd.DataFrame(values, columns=list(gl.FEATURES)).assign(id=ids)[["id", *gl.FEATURES]].to_csv(
            tmp_path / f"{model}.csv", index=False)
    pd.DataFrame({"id": ids, "prompts": official["prompt_id"].str[1:].astype(int) % 5}).to_csv(
        tmp_path / "folds.csv", index=False)
    incumbent, adapted = system_scores(truth, rng), system_scores(truth, rng)
    np.savez(tmp_path / "reference.npz", ids=ids.astype(str), probabilities=incumbent)
    (tmp_path / "reference.json").write_text("{}")
    write_probabilities(ids, adapted, tmp_path / "adapted.parquet")

    def sha(name):
        return hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()

    system = 0.25 * incumbent + 0.75 * adapted
    (tmp_path / "stage2.json").write_text(json.dumps({
        "split": "prompts", "folds_sha256": sha("folds.csv"), "reference_sha256": sha("reference.json"),
        "adapted_scores_sha256": {"2": sha("adapted.parquet")},
        "adapted_mix_by_weight_all_rows": {"0.75": float(np.mean(
            [(system.argmax(axis=1) == truth)[truth == index].mean() for index in range(len(LABELS))]))}}))
    (tmp_path / "mix.json").write_text(json.dumps(
        {"weight": 0.75, "checkpoint": {"epochs": 2, "folds_sha256": sha("folds.csv")}}))
    tables = ["--flash", str(tmp_path / "flash.csv"), "--glm53", str(tmp_path / "glm53.csv")]
    assert gl.main(["--train", str(tmp_path / "train.csv"), "--folds", str(tmp_path / "folds.csv"), "--split", "prompts",
                    "--reference", str(tmp_path / "reference.json"), "--adapted-scores", str(tmp_path / "adapted.parquet"),
                    "--stage-2-comparison", str(tmp_path / "stage2.json"), "--mix-recipe", str(tmp_path / "mix.json"),
                    *tables, "--output-dir", str(tmp_path / "compare")]) == 0
    report = str(tmp_path / "compare" / "comparison-prompts.json")
    freeze = ["freeze", "--train", str(tmp_path / "train.csv"), *tables, "--comparison", report, "--validation", report,
              "--mix-recipe", str(tmp_path / "mix.json"), "--output", str(tmp_path / "recipe.json")]
    assert glm_stage.main(freeze) == 0
    return {"path": tmp_path, "official": official, "truth": truth, "public": public, "freeze": freeze,
            "recipe": json.loads((tmp_path / "recipe.json").read_text())}


def test_the_frozen_member_is_the_fitted_one(frozen):
    recipe, public, truth = frozen["recipe"], frozen["public"], frozen["truth"]
    report = json.loads((frozen["path"] / "compare" / "comparison-prompts.json").read_text())
    best = max(report["candidate_by_weight_all_rows"].values())
    assert recipe["kind"] == "glm-likelihood-recipe" and recipe["weight"] > 0 and recipe["cover"] == 0.5
    assert report["candidate_by_weight_all_rows"][str(recipe["weight"])] == best
    assert recipe["select"] == ["glm-5.3", "glm-5.3-flash"] and recipe["settings"]["max_text_tokens"] == 160
    assert recipe["validation"]["reports"][str(frozen["path"] / "compare" / "comparison-prompts.json")]["split"] == "prompts"
    # Plain arithmetic on the frozen numbers gives the fitted model's log-probabilities.
    fitted = glm_likelihood_check.fit_member(gl.feature_matrix(public["flash"], public["glm53"]), truth)
    frozen_scores = glm_stage.member_log_probabilities(recipe, public["flash"], public["glm53"])
    assert np.allclose(frozen_scores, fitted.predict_log_proba(gl.feature_matrix(public["flash"], public["glm53"])))
    ids = frozen["official"]["id"].to_numpy()
    recorded = glm_stage.recorded_probabilities(recipe, ids)
    assert recorded.index.tolist() == ids.tolist() and "ids" not in recipe["recorded"]
    assert np.abs(recorded.to_numpy() - np.exp(frozen_scores)).max() < 1e-3
    with pytest.raises(ValueError, match="other official passages"):
        glm_stage.recorded_probabilities(recipe, ids[::-1])
    with pytest.raises(ValueError, match="not finite"):
        glm_stage.member_log_probabilities(recipe, public["flash"] * np.inf, public["glm53"])
    with pytest.raises(ValueError, match="Not a frozen GLM likelihood recipe"):
        glm_stage.member_log_probabilities(dict(recipe, weight=0.0), public["flash"], public["glm53"])


def test_freezing_refuses_another_system_or_other_tables(frozen):
    path = frozen["path"]
    other = json.loads((path / "mix.json").read_text())
    (path / "other-mix.json").write_text(json.dumps(dict(other, note="another system")))
    arguments = [str(path / "other-mix.json") if value == str(path / "mix.json") else value for value in frozen["freeze"]]
    with pytest.raises(ValueError, match="other feature tables or another system"):
        glm_stage.main(arguments)
    pd.read_csv(path / "flash.csv").assign(top1=0.5).to_csv(path / "flash.csv", index=False)
    with pytest.raises(ValueError, match="other feature tables or another system"):
        glm_stage.main(frozen["freeze"])


def test_the_blend_changes_only_scored_passages(frozen, tmp_path, monkeypatch):
    recipe, public, truth = frozen["recipe"], frozen["public"], frozen["truth"]
    system = system_scores(truth, np.random.default_rng(1))
    test = pd.DataFrame({"id": frozen["official"]["id"], "text": frozen["official"]["text"]})
    order = glm_stage.priority(system, recipe)
    # The passages with the most GLM probability are the 20 GLM passages.
    assert set(truth[order[:20]]) == {GLM, FLASH} and glm_stage.query_id(12) == "r0000012"
    rows = order[:30]
    submission, profile = glm_stage.blend(test, system, recipe, rows, public["flash"][rows], public["glm53"][rows],
                                          tmp_path / "submission.parquet")
    labels = np.asarray(LABELS)
    before = labels[system.argmax(axis=1)]
    assert (submission["model"].to_numpy() == labels[truth]).all() and (before != labels[truth]).any()
    assert profile["scored"] == 30 and profile["changed"] == int((before != submission["model"].to_numpy()).sum())
    assert pd.read_parquet(tmp_path / "submission.parquet")["id"].tolist() == test["id"].tolist()
    # No scored passage: the system's labels.
    kept, profile = glm_stage.blend(test, system, recipe, order[:0], public["flash"][:0], public["glm53"][:0],
                                    tmp_path / "kept.parquet")
    assert (kept["model"].to_numpy() == before).all() and profile["changed"] == 0 and profile["scored"] == 0
    # Features of other passages change far too many labels, and nothing is written.
    monkeypatch.setattr(glm_stage, "GUARD_ROWS", 100)
    wrong = np.roll(np.arange(len(truth)), 7)
    with pytest.raises(ValueError, match="not the features the member knows"):
        glm_stage.blend(test, system, dict(recipe, weight=50.0), np.arange(len(truth)), public["flash"][wrong],
                        public["glm53"][wrong], tmp_path / "wrong.parquet")
    assert not (tmp_path / "wrong.parquet").exists()
    # A test of a few passages is not held to that share: one changed label of three is 33%.
    few = np.flatnonzero(np.isin(truth, [GLM, FLASH]))[:3]
    _, profile = glm_stage.blend(test.iloc[few], system[few], dict(recipe, weight=50.0), np.arange(3),
                                 public["flash"][wrong][few], public["glm53"][wrong][few], tmp_path / "few.parquet")
    assert profile["rows"] == 3 and profile["changed"] >= 1


def test_reproduction_compares_with_the_recorded_member(frozen):
    recipe, public = frozen["recipe"], frozen["public"]
    sources = frozen["official"]["id"].tolist()[::-1]         # test row i copies official passage n - 1 - i
    rows = np.array([3, 0, 7])
    copies = len(sources) - 1 - rows
    ids = frozen["official"]["id"].to_numpy()
    report = glm_stage.reproduce(recipe, rows, public["flash"][copies], public["glm53"][copies], sources, ids)
    assert report["reproduced"] and report["argmax_agreement"] == 1.0 and report["mean_abs_difference"] < 1e-3
    assert report["rows"] == report["distinct_passages"] == 3
    report = glm_stage.reproduce(recipe, rows, public["flash"][rows], public["glm53"][rows], sources, ids)
    assert not report["reproduced"]


def write_pipeline(frozen, directory, plan):
    """The stand-in pipeline and the features it looks up by text."""
    directory.mkdir()
    (directory / "run_pipeline.py").write_text(PIPELINE)
    (directory / "plan.json").write_text(json.dumps(plan))
    for model in gl.MODELS:
        pd.DataFrame(frozen["public"][model], columns=list(gl.FEATURES)).assign(
            text=frozen["official"]["text"].to_numpy()).to_csv(directory / f"{model}.csv", index=False)
    return directory


def run(frozen, directory, tmp_path, **changes):
    recipe, truth = frozen["recipe"], frozen["truth"]
    system = system_scores(truth, np.random.default_rng(1))
    options = {"pipeline": directory / "run_pipeline.py", "binary": directory, "segments": dict.fromkeys(gl.MODELS, "*.gguf"),
               "work": tmp_path / "work", "output": tmp_path / "out", "deadline": time.time() + 600, "costs": COSTS}
    options.update(changes)
    return glm_stage.run_models(frozen["official"]["text"].tolist(), glm_stage.priority(system, recipe), recipe, **options)


def test_both_models_score_a_prefix_of_the_priority_order(frozen, tmp_path):
    truth = frozen["truth"]
    order = glm_stage.priority(system_scores(truth, np.random.default_rng(1)), frozen["recipe"])
    result = run(frozen, write_pipeline(frozen, tmp_path / "all", {}), tmp_path)
    assert result["status"] == "scored" and result["wanted"] == result["planned"] == 90
    assert np.array_equal(result["rows"], order[:90])
    assert np.allclose(result["features"]["glm53"], frozen["public"]["glm53"][order[:90]])
    assert not (tmp_path / "out" / "flash_scores.npz").exists()
    query = pd.read_csv(tmp_path / "work" / "query-flash.csv")
    assert query["id"].tolist() == [glm_stage.query_id(row) for row in order[:90]]
    # Flash keeps 70 passages and GLM 5.3 then 60 of them: the stage has the 60 both scored.
    shrunk = run(frozen, write_pipeline(frozen, tmp_path / "shrunk", {"keep": {"flash": 70, "glm53": 60}}),
                 tmp_path / "second")
    assert shrunk["status"] == "scored" and shrunk["scored_flash"] == 70 and shrunk["scored_glm53"] == 60
    assert np.array_equal(shrunk["rows"], order[:60]) and len(shrunk["features"]["flash"]) == 60
    assert np.allclose(shrunk["features"]["flash"], frozen["public"]["flash"][order[:60]])
    assert len(pd.read_csv(tmp_path / "second" / "work" / "query-glm53.csv")) == 70
    # A rehearsal scores at most its limit.
    assert len(run(frozen, tmp_path / "all", tmp_path / "third", limit=25)["rows"]) == 25


def test_without_time_the_system_is_kept_and_a_failure_is_raised(frozen, tmp_path):
    directory = write_pipeline(frozen, tmp_path / "pipeline", {"exit": {"glm53": 3}})
    late = run(frozen, directory, tmp_path, deadline=time.time() - 1)
    assert late["status"] == "kept-system" and len(late["rows"]) == 0 and late["planned"] == 0
    exceeded = run(frozen, directory, tmp_path / "second")
    assert exceeded["status"] == "kept-system" and "glm53" in exceeded["reason"] and len(exceeded["rows"]) == 0
    (directory / "plan.json").write_text(json.dumps({"exit": {"flash": 1}}))
    with pytest.raises(RuntimeError, match="flash pipeline failed with exit code 1"):
        run(frozen, directory, tmp_path / "third")
    assert glm_stage.planned(2000, {"flash": {"fixed": 100, "per_passage": 2}, "glm53": {"fixed": 500, "per_passage": 3}},
                             6610) == 1081


def test_the_stage_command_writes_the_submission_and_checks_its_features(frozen, tmp_path):
    path, official, truth = frozen["path"], frozen["official"], frozen["truth"]
    rng = np.random.default_rng(5)
    picked = rng.integers(0, len(official), size=60)            # a test of copies of official passages
    test = pd.DataFrame({"id": [f"t{index:03d}" for index in range(60)], "text": official["text"].to_numpy()[picked]})
    test.to_csv(tmp_path / "test.csv", index=False)
    pd.DataFrame({"id": test["id"], "source_id": official["id"].to_numpy()[picked]}).to_csv(
        tmp_path / "sources.csv", index=False)
    incumbent, adapters = system_scores(truth[picked], rng), system_scores(truth[picked], rng)
    write_probabilities(test["id"], incumbent, tmp_path / "incumbent.parquet")
    write_probabilities(test["id"], adapters, tmp_path / "adapters.parquet")
    directory = write_pipeline(frozen, tmp_path / "pipeline", {})
    (tmp_path / "costs.json").write_text(json.dumps(COSTS))
    arguments = ["stage", "--test", str(tmp_path / "test.csv"), "--incumbent", str(tmp_path / "incumbent.parquet"),
                 "--adapters", str(tmp_path / "adapters.parquet"), "--mix-recipe", str(path / "mix.json"),
                 "--recipe", str(path / "recipe.json"), "--pipeline", str(directory / "run_pipeline.py"),
                 "--bin", str(directory), "--flash-segments", "*.gguf", "--glm53-segments", "*.gguf",
                 "--costs", str(tmp_path / "costs.json"), "--deadline", str(time.time() + 600),
                 "--sources", str(tmp_path / "sources.csv"), "--train", str(path / "train.csv"),
                 "--work", str(tmp_path / "work"),
                 "--output-dir", str(tmp_path / "out"), "--submission", str(tmp_path / "submission.parquet")]
    assert glm_stage.main(arguments) == 0
    stage = json.loads((tmp_path / "out" / "stage.json").read_text())
    assert stage["status"] == "scored" and stage["profile"]["scored"] == 30 and stage["reproduction"]["reproduced"]
    system = 0.25 * incumbent + 0.75 * adapters
    submission = pd.read_parquet(tmp_path / "submission.parquet")
    labels = np.asarray(LABELS)
    pair = np.isin(truth[picked], [GLM, FLASH])
    assert submission["id"].tolist() == test["id"].tolist()
    assert (submission["model"].to_numpy()[pair] == labels[truth[picked]][pair]).all()
    assert (submission["model"].to_numpy()[~pair] == labels[system.argmax(axis=1)][~pair]).all()
    assert "head" not in stage
    # The prompt-mate head's scores enter the mix before the stage: a head that is sure of
    # another label decides a passage the system was unsure of, and a row of zeros leaves a
    # passage as it was.
    from ntl import mate_head

    moved = np.flatnonzero(~pair)[:5]
    others = [index for index in range(len(LABELS)) if index not in (GLM, FLASH)]
    target = np.asarray([next(index for index in others if index != truth[picked][row]) for row in moved])
    scores = np.zeros((len(test), len(LABELS)))
    scores[moved] = np.log(1e-9)
    scores[moved, target] = 0.0
    np.savez(tmp_path / "head.npz", ids=test["id"].to_numpy().astype(str), scores=scores)
    assert glm_stage.main([*arguments, "--head", str(tmp_path / "head.npz")]) == 0
    stage = json.loads((tmp_path / "out" / "stage.json").read_text())
    assert stage["head"] == {"with_a_mate": len(moved), "labels_changed": len(moved)}
    with_head = pd.read_parquet(tmp_path / "submission.parquet")["model"].to_numpy()
    assert (with_head[moved] == labels[target]).all()
    untouched = np.setdiff1d(np.arange(len(test)), moved)
    assert (with_head[untouched] == submission["model"].to_numpy()[untouched]).all()
    assert np.array_equal(mate_head.read_scores(tmp_path / "head.npz", test["id"].tolist()), scores)
    np.savez(tmp_path / "other.npz", ids=test["id"].to_numpy()[::-1].astype(str), scores=scores)
    with pytest.raises(ValueError, match="other test passages"):
        glm_stage.main([*arguments, "--head", str(tmp_path / "other.npz")])
    # Sources that name other passages: the features no longer reproduce, and the command says so.
    pd.DataFrame({"id": test["id"], "source_id": official["id"].to_numpy()[np.roll(picked, 1)]}).to_csv(
        tmp_path / "sources.csv", index=False)
    with pytest.raises(SystemExit, match="do not reproduce"):
        glm_stage.main(arguments)
    (path / "mix.json").write_text(json.dumps(dict(json.loads((path / "mix.json").read_text()), note="changed")))
    with pytest.raises(ValueError, match="frozen for another system"):
        glm_stage.main(arguments)
