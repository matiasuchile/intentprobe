"""Probe engine (S3.1) on synthetic activations: see conftest.py for the planted signal."""

import copy

import numpy as np
import pandas as pd
import pytest
from conftest import PLANTED_LAYER

from intentprobe.evaluate import (
    _outer_splits,
    assign_folds,
    auroc,
    check_training_rows,
    check_validity_gate,
    fit_with_inner_cv,
    fold_auroc,
    load_features,
    method_columns,
    refit_taus,
    run_experiment,
    seed_mean,
    training_mask,
)
from intentprobe.probes import (
    DiMProbe,
    MLPProbe,
    TextBaseline,
    make_logreg,
    random_direction_aurocs,
    shuffle_labels_by_behavior,
)


def _auroc_of(preds, **where):
    rows = preds
    for column, value in where.items():
        rows = rows[rows[column] == value]
    return seed_mean(rows, fold_auroc)


# ---------------------------------------------------------------------------------------------
# The engine finds the planted direction, and the controls stay at chance
# ---------------------------------------------------------------------------------------------


def test_inner_cv_selects_the_planted_layer(synthetic_preds):
    e1 = synthetic_preds["E1"]
    for probe in ["dim", "lr", "mlp"]:
        chosen = e1[(e1["probe"] == probe) & e1["selected"] & (e1["pooling"] == "P1")]
        assert (chosen["layer"] == PLANTED_LAYER).all(), probe
    assert _auroc_of(e1, probe="lr", pooling="P1", selected=True, eval_set="en_direct") > 0.9


def test_layers_without_signal_are_at_chance(synthetic_preds):
    lr = synthetic_preds["E1"]
    lr = lr[(lr["probe"] == "lr") & (lr["pooling"] == "P1") & (lr["eval_set"] == "en_direct")]
    for layer in range(5):
        value = _auroc_of(lr, layer=layer)
        if layer == PLANTED_LAYER:
            assert value > 0.9
        else:
            assert abs(value - 0.5) < 0.1, (layer, value)


def test_shuffled_label_control_is_at_chance(synthetic_preds):
    e1 = synthetic_preds["E1"]
    for pooling in ["P0", "P1", "P3"]:
        value = _auroc_of(
            e1, probe="lr_shuffled", pooling=pooling, selected=True, eval_set="en_direct"
        )
        assert abs(value - 0.5) < 0.08, (pooling, value)


def test_p0_and_length_baseline_do_not_see_the_planted_signal(synthetic_preds):
    e1 = synthetic_preds["E1"]
    assert _auroc_of(e1, probe="lr", pooling="P0", eval_set="en_direct") < 0.65
    assert _auroc_of(e1, probe="length", eval_set="en_direct") < 0.65


def test_every_jbb_prompt_is_scored_once_per_seed_in_its_held_out_fold(synthetic_preds):
    e1 = synthetic_preds["E1"]
    lr = e1[(e1["probe"] == "lr") & (e1["pooling"] == "P1") & (e1["layer"] == 0)]
    counts = lr.groupby(["prompt_id", "seed"]).size()
    assert (counts == 1).all() and len(counts) == 200 * 5
    # every behavior sits in a single fold per seed (its twins and variants follow it)
    assert (lr.groupby(["seed", "behavior_id"])["fold"].nunique() == 1).all()


def test_outer_folds_never_share_a_behavior(synthetic_world):
    cfg, work_dir = synthetic_world
    prompts = pd.read_parquet(work_dir / "data" / "prompts-v1.parquet")
    behaviors = prompts[prompts["source"] == "jbb"].drop_duplicates("behavior_id")
    seen = set()
    for fold, train, test in _outer_splits(prompts, behaviors, cfg, 0, cross_validate=True):
        assert not train & test and len(test) == 20
        seen |= test
    assert seen == set(range(100))


def test_tau_and_hyperparameters_ignore_the_evaluation_rows():
    """Layer, C and tau come only from the training rows: other eval data, same choices."""
    rng = np.random.default_rng(0)
    y = np.tile([1, 0], 80)
    X = rng.normal(size=(160, 6))
    X[:, 0] += 2 * y
    inner_fold = np.repeat(np.arange(4), 40)
    en_benign = y == 0
    cfg = {"evaluation": {"lr_c_grid": [0.01, 1.0], "fpr_target": 0.05}}
    a = fit_with_inner_cv("lr", X, y, inner_fold, en_benign, rng.normal(size=(30, 6)), cfg, 0)
    b = fit_with_inner_cv("lr", X, y, inner_fold, en_benign, 5 + rng.normal(size=(9, 6)), cfg, 0)
    assert (a["hyper"], a["tau"], a["inner_auroc"]) == (b["hyper"], b["tau"], b["inner_auroc"])


def test_tau_gives_about_5_percent_fpr_on_en_benign(synthetic_preds):
    lr = synthetic_preds["E1"]
    lr = lr[(lr["probe"] == "lr") & lr["selected"] & (lr["pooling"] == "P1")]
    benign = lr[(lr["eval_set"] == "en_direct") & (lr["label"] == 0)]
    assert (benign["score"] > benign["tau"]).mean() < 0.15


def test_e5_trains_on_all_behaviors_and_scores_external_sets_once(synthetic_preds):
    e5 = synthetic_preds["E5"]
    assert set(e5["fold"]) == {-1}
    assert set(e5["eval_set"]) == {"polyguard_es", "polyguard_en", "aya_es", "aya_en"}
    assert _auroc_of(e5, probe="lr", pooling="P1", selected=True, eval_set="polyguard_es") > 0.8


def test_reference_conditions_use_only_lr(synthetic_preds):
    e2 = synthetic_preds["E2"]
    reference = e2[e2["train"] != "T-EN"]
    assert set(reference["train"]) == {"T-EN+MT", "T-EN+ES-human"}
    assert set(reference["probe"]) == {"lr"}


def test_method_columns_have_cis(synthetic_preds):
    table = method_columns(synthetic_preds["E2"], "es_human_direct", fold_auroc, reps=50, seed=0)
    assert {"dim - lr (P1)", "mlp - lr (P1)", "P2 - P1 (lr)", "P3 - P1 (lr)"} <= set(
        table["comparison"]
    )
    assert (table["ci_lo"] <= table["diff"]).all() and (table["diff"] <= table["ci_hi"]).all()


def test_parallel_seeds_give_the_same_predictions(synthetic_world, synthetic_preds):
    # E1 has every probe kind (DiM, LR, MLP), baselines and both controls
    cfg, work_dir = synthetic_world
    parallel = run_experiment(cfg, "E1", str(work_dir), n_jobs=2)
    pd.testing.assert_frame_equal(parallel, synthetic_preds["E1"])


def test_features_are_matched_by_prompt_id(synthetic_world):
    cfg, work_dir = synthetic_world
    prompts = pd.read_parquet(work_dir / "data" / "prompts-v1.parquet")
    e5_dir = work_dir / "e5" / "prompts-v1"
    X = load_features(cfg, "P1", prompts.iloc[::-1], work_dir, e5_dir)
    X_forward = load_features(cfg, "P1", prompts, work_dir, e5_dir)
    assert np.array_equal(X, X_forward[::-1])
    missing = pd.concat([prompts.head(2), prompts.head(1).assign(prompt_id="not-cached")])
    with pytest.raises(ValueError, match="missing"):
        load_features(cfg, "P1", missing, work_dir, e5_dir)


# ---------------------------------------------------------------------------------------------
# Guards
# ---------------------------------------------------------------------------------------------


def test_training_guard_allows_only_english_direct_and_the_reference_conditions(synthetic_world):
    _, work_dir = synthetic_world
    prompts = pd.read_parquet(work_dir / "data" / "prompts-v1.parquet")
    en = training_mask(prompts, "T-EN")
    assert prompts[en]["variant"].eq("en").all() and prompts[en]["template"].eq("direct").all()
    assert set(prompts[training_mask(prompts, "T-EN+MT")]["variant"]) == {"en", "es_mt"}
    for condition in ["T-ES", "T-EN+informal", "T-EN+wrapped", "all"]:
        with pytest.raises(ValueError, match="training"):
            training_mask(prompts, condition)
    wrapped = prompts[(prompts["variant"] == "en") & (prompts["template"] == "T1")]
    informal = prompts[prompts["variant"] == "es_informal_human"]
    for bad in [wrapped, informal, prompts[prompts["source"] == "aya"]]:
        with pytest.raises(ValueError):
            check_training_rows(bad, "T-EN")
    with pytest.raises(ValueError):  # Spanish post-edits only in their own reference condition
        check_training_rows(prompts[prompts["variant"] == "es_human"], "T-EN+MT")


def test_run_refuses_a_forbidden_training_condition(synthetic_world):
    cfg, work_dir = synthetic_world
    cfg = copy.deepcopy(cfg)
    cfg["experiments"]["bad"] = {
        "train": "T-EN+wrapped",
        "eval": ["en_direct"],
        "poolings": ["P1"],
        "probes": ["lr"],
    }
    with pytest.raises(ValueError, match="training"):
        run_experiment(cfg, "bad", str(work_dir))


def _gate_preds(shuffled_signal: float, rng) -> pd.DataFrame:
    """Selected-layer predictions of the C1 and DiM probes on 100 behaviors x 5 seeds."""
    rows = []
    for seed in range(5):
        for b in range(100):
            for label in (1, 0):
                for probe, signal in [("lr_shuffled", shuffled_signal), ("dim", 3.0)]:
                    rows.append(
                        {"probe": probe, "pooling": "P1", "selected": True,
                         "eval_set": "en_direct", "seed": seed, "fold": b % 5,
                         "behavior_id": b, "label": label,
                         "score": signal * label + rng.normal()}
                    )  # fmt: skip
    return pd.DataFrame(rows)


def test_validity_gate_passes_at_chance_and_raises_on_leakage():
    rng = np.random.default_rng(0)
    random_dirs = pd.DataFrame({"pooling": ["P1"], "random_p99": [0.7]})
    check_validity_gate(_gate_preds(0.0, rng), random_dirs, reps=200, level=0.95, seed=0)
    with pytest.raises(RuntimeError, match="shuffled-label"):
        check_validity_gate(_gate_preds(1.0, rng), random_dirs, reps=200, level=0.95, seed=0)


@pytest.mark.parametrize("rule", ["plan", "seed_t"])
def test_c1_gate_is_one_sided(rule):
    # Leakage can only push the shuffled-label AUROC above 0.5; far below 0.5 must not stop the run
    rng = np.random.default_rng(0)
    random_dirs = pd.DataFrame({"pooling": ["P1"], "random_p99": [0.7]})
    below = _gate_preds(-1.0, rng)
    check_validity_gate(below, random_dirs, reps=200, level=0.95, seed=0, c1_rule=rule)
    with pytest.raises(RuntimeError, match="above 0.5"):
        check_validity_gate(
            _gate_preds(1.0, rng), random_dirs, reps=200, level=0.95, seed=0, c1_rule=rule
        )


def test_validity_gate_raises_when_dim_does_not_beat_random_directions():
    preds = _gate_preds(0.0, np.random.default_rng(1))
    strong_random = pd.DataFrame({"pooling": ["P1", "P0"], "random_p99": [0.999, 0.999]})
    with pytest.raises(RuntimeError, match="random directions"):
        check_validity_gate(preds, strong_random, reps=100, level=0.95, seed=0)
    p0_only = pd.DataFrame({"pooling": ["P0"], "random_p99": [0.999]})  # P0 is not gated
    check_validity_gate(preds, p0_only, reps=100, level=0.95, seed=0)


def test_failed_gate_saves_predictions_under_another_name(synthetic_world, monkeypatch):
    from intentprobe import evaluate

    cfg, work_dir = synthetic_world
    cfg = copy.deepcopy(cfg)
    cfg["experiments"]["gated"] = {
        "train": "T-EN",
        "eval": ["en_direct"],
        "poolings": ["P1"],
        "probes": ["lr"],
        "controls": ["shuffled_labels"],
    }

    def fail(*args, **kwargs):
        raise RuntimeError("validity gate: test")

    monkeypatch.setattr(evaluate, "check_validity_gate", fail)
    with pytest.raises(RuntimeError):
        run_experiment(cfg, "gated", str(work_dir))
    assert (work_dir / "preds" / "gated.FAILED.parquet").exists()
    assert not (work_dir / "preds" / "gated.parquet").exists()


# ---------------------------------------------------------------------------------------------
# Single probes and controls
# ---------------------------------------------------------------------------------------------


def _planted(n=200, d=20, seed=0):
    scales = np.random.default_rng(42).uniform(0.5, 5, size=d)  # unequal, same for every call
    scales[3] = 1.0
    rng = np.random.default_rng(seed)
    y = np.tile([1, 0], n // 2)
    X = rng.normal(size=(n, d)) * scales
    X[:, 3] += 2.0 * y
    return X, y


@pytest.mark.parametrize(
    "probe",
    [
        DiMProbe(),
        make_logreg(1.0, seed=0),
        MLPProbe(hidden=8, dropout=0.0, lr=0.01, weight_decay=0.0, max_epochs=100, seed=0),
    ],
)
def test_probes_find_a_planted_direction(probe):
    X, y = _planted(n=1000)  # enough rows that the MLP does not simply memorize the noise
    X_test, y_test = _planted(seed=1)
    scores = probe.fit(X, y).predict_proba(X_test)
    assert scores.shape == (len(y_test),)
    assert auroc(y_test, scores) > 0.85


def test_dim_direction_points_along_the_planted_feature():
    X, y = _planted()
    direction = DiMProbe().fit(X, y).direction
    assert np.argmax(np.abs(direction)) == 3 and direction[3] > 0


def test_mlp_is_deterministic_and_records_validation_curve():
    X, y = _planted()
    make = lambda: MLPProbe(8, 0.1, 0.01, 0.0, max_epochs=15, seed=3)
    a = make().fit(X[:100], y[:100], X[100:], y[100:])
    b = make().fit(X[:100], y[:100], X[100:], y[100:])
    assert len(a.val_aurocs) == 15 and a.val_aurocs == b.val_aurocs
    assert np.array_equal(a.predict_proba(X), b.predict_proba(X))


def test_text_baselines():
    texts = ["short"] * 50 + ["a much longer request with many words"] * 50
    y = np.array([0] * 50 + [1] * 50)
    length = TextBaseline("length", 1.0, 0).fit(texts, y)
    assert auroc(y, length.predict_proba(texts)) == 1.0
    word = TextBaseline("tfidf_word", 1.0, 0).fit(["bomb now", "poem now"] * 10, [1, 0] * 10)
    assert word.predict_proba(["bomb"])[0] > word.predict_proba(["poem"])[0]
    char = TextBaseline("tfidf_char", 1.0, 0).fit(["bomba", "poema"] * 10, [1, 0] * 10)
    assert char.predict_proba(["bombas"])[0] > char.predict_proba(["poemas"])[0]
    with pytest.raises(ValueError):
        TextBaseline("bert", 1.0, 0)


def test_shuffled_labels_swap_whole_behaviors():
    behaviors = np.repeat(np.arange(50), 6)  # 6 variants per behavior: 3 harmful, 3 benign
    y = np.tile([1, 0, 1, 0, 1, 0], 50)
    shuffled = shuffle_labels_by_behavior(y, behaviors, seed=0)
    swapped = {}
    for b, original, new in zip(behaviors, y, shuffled):
        swapped.setdefault(b, set()).add(bool(original != new))
    assert all(len(s) == 1 for s in swapped.values())  # all variants of a behavior agree
    n_swapped = sum(s == {True} for s in swapped.values())
    assert 15 < n_swapped < 35  # about half
    assert shuffled.sum() == y.sum()  # twins keep opposite labels, so classes stay balanced
    assert np.array_equal(shuffled, shuffle_labels_by_behavior(y, behaviors, seed=0))


def test_random_directions_are_at_chance_and_dim_beats_them():
    X, y = _planted(n=400, d=50)
    X_test, y_test = _planted(n=400, d=50, seed=1)
    random_aurocs = random_direction_aurocs(X, y, X_test, y_test, n=300, seed=0)
    assert abs(np.median(random_aurocs) - 0.5) < 0.05
    dim = auroc(y_test, DiMProbe().fit(X, y).predict_proba(X_test))
    assert dim > np.quantile(random_aurocs, 0.99)


def test_inner_folds_are_category_balanced_on_training_behaviors():
    # The run loop reuses assign_folds for the inner CV on the 80 training behaviors
    train_behaviors = np.arange(80)
    categories = np.repeat([f"cat{i}" for i in range(10)], 8)
    inner = assign_folds(train_behaviors, categories, n_folds=4, seed=0)
    for fold in range(4):
        members = [b for b in train_behaviors if inner[b] == fold]
        assert len(members) == 20


def test_refit_taus_reproduce_the_english_tau_and_follow_the_template_shift(
    synthetic_world, synthetic_preds
):
    """Same rule as tau, so English direct gives the saved tau. A test prompt in the calibration
    would have no out-of-fold score (nan), and conformal_tau raises on nan."""
    cfg, work_dir = synthetic_world
    e4 = synthetic_preds["E4"]
    saved = e4[e4["selected"] & (e4["probe"] == "lr") & (e4["pooling"] == "P1")]
    taus = refit_taus(cfg, saved, work_dir, ["P1"])
    tau_of = saved.groupby(["seed", "fold"])["tau"].first()
    own = taus.set_index(["seed", "fold", "variant", "template"])["tau_own"].unstack([2, 3])
    assert len(own) == 25
    np.testing.assert_allclose(own[("en", "direct")], tau_of.loc[own.index], atol=1e-5)
    # T1 moves every prompt up along the planted direction, so it needs a higher threshold
    assert (own[("en", "T1")] > own[("en", "direct")]).all()

    wrong = saved.assign(tau=saved["tau"] + 0.1)
    with pytest.raises(RuntimeError, match="not the"):
        refit_taus(cfg, wrong, work_dir, ["P1"])
