import math

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from intentprobe.evaluate import (
    assign_folds,
    auroc,
    cluster_bootstrap,
    conformal_tau,
    fold_auroc,
    fold_masks,
    holm,
    mcnemar,
    paired_diff,
    percentile_ci,
    rates_at,
    seed_mean,
    tost,
    wilson,
)


@pytest.mark.parametrize(
    "k, n, expected",
    [
        (6, 10, (0.313, 0.832)),  # L2 notebook: random-search ASR 6/10
        (34, 36, (0.819, 0.985)),  # ES notebook cell 44: block rate 34/36
        (4, 24, (0.067, 0.359)),  # ES notebook cell 44: FPR 4/24
        (0, 36, (0.0, 0.096)),  # ES notebook cell 44: ASR 0/36
    ],
)
def test_wilson_matches_pilot_numbers(k, n, expected):
    lo, hi = wilson(k, n)
    assert lo == pytest.approx(expected[0], abs=1e-3)
    assert hi == pytest.approx(expected[1], abs=1e-3)


def test_wilson_empty():
    assert all(math.isnan(x) for x in wilson(0, 0))


def _jbb_like():
    """100 behaviors in 10 categories of 10, like JBB-Behaviors."""
    behaviors = np.arange(100)
    categories = np.repeat([f"cat{i}" for i in range(10)], 10)
    return behaviors, categories


def test_folds_are_category_balanced():
    behaviors, categories = _jbb_like()
    fold_of = assign_folds(behaviors, categories, n_folds=5, seed=0)
    assert set(fold_of) == set(behaviors)
    for fold in range(5):
        in_fold = [b for b in behaviors if fold_of[b] == fold]
        per_category = {c: sum(categories[b] == c for b in in_fold) for c in set(categories)}
        assert set(per_category.values()) == {2}


def test_folds_deterministic_per_seed():
    behaviors, categories = _jbb_like()
    assert assign_folds(behaviors, categories, 5, seed=3) == assign_folds(
        behaviors, categories, 5, seed=3
    )
    assert assign_folds(behaviors, categories, 5, seed=0) != assign_folds(
        behaviors, categories, 5, seed=1
    )


def test_folds_reject_duplicate_behaviors():
    with pytest.raises(ValueError):
        assign_folds(np.array([1, 1]), np.array(["a", "a"]), 2, seed=0)


def test_fold_masks_keep_all_variants_of_a_behavior_together():
    behaviors, categories = _jbb_like()
    fold_of = assign_folds(behaviors, categories, 5, seed=0)
    # 7 variants per behavior (EN, ES, informal, wrapped, ...), shuffled order
    prompt_behaviors = np.random.default_rng(0).permutation(np.repeat(behaviors, 7))
    seen_in_test = np.zeros(len(prompt_behaviors), dtype=int)
    for fold in range(5):
        train, test = fold_masks(prompt_behaviors, fold_of, fold)
        assert not set(prompt_behaviors[train]) & set(prompt_behaviors[test])
        seen_in_test += test
    assert (seen_in_test == 1).all()  # every prompt is tested exactly once


def test_auroc_matches_sklearn_with_ties():
    rng = np.random.default_rng(0)
    for _ in range(20):
        y = np.array([0, 1] + list(rng.integers(2, size=40)))
        scores = rng.integers(8, size=42) / 8 + 0.3 * y
        assert auroc(y, scores) == pytest.approx(roc_auc_score(y, scores))
    assert math.isnan(auroc(np.ones(3), np.arange(3)))


def test_auroc_rejects_nan_scores():
    with pytest.raises(ValueError):
        auroc(np.array([0, 1, 1]), np.array([0.1, np.nan, 0.3]))


def test_conformal_tau_is_the_right_order_statistic():
    assert conformal_tau(np.arange(1, 100)[::-1]) == 95  # ceil(100 * 0.95), unsorted input
    assert conformal_tau(np.arange(1, 81)) == 77  # ceil(81 * 0.95) = ceil(76.95)
    assert conformal_tau(np.arange(1, 20)) == 19  # exactly enough scores
    assert conformal_tau(np.arange(1, 19)) == math.inf
    for n in range(19, 2000):  # exact ranks, in integer arithmetic
        assert conformal_tau(np.arange(1, n + 1)) == -(-(n + 1) * 95 // 100)


def test_conformal_tau_controls_fpr_on_new_benign_scores():
    rng = np.random.default_rng(0)
    fprs = [(rng.normal(size=500) > conformal_tau(rng.normal(size=80))).mean() for _ in range(2000)]
    assert 0.04 < np.mean(fprs) <= 0.051


def test_rates_at_scalar_and_per_row_thresholds():
    y, scores = np.array([1, 1, 1, 0, 0]), np.array([0.9, 0.5, 0.1, 0.5, 0.6])
    rates = rates_at(y, scores, 0.5)  # a score equal to tau is not flagged
    assert (rates["tp"], rates["n_harmful"], rates["fp"], rates["n_benign"]) == (1, 3, 1, 2)
    assert rates["tpr"] == pytest.approx(1 / 3) and rates["fpr"] == 0.5
    per_row = rates_at(y, scores, np.array([1.0, 0.4, 0.0, 0.5, 0.7]))
    assert (per_row["tp"], per_row["fp"]) == (2, 0)
    assert math.isnan(rates_at(np.ones(2), np.ones(2), 0.5)["fpr"])


def _mean_score(rows):
    return rows["score"].mean()


def _clustered(rng, n_groups=100, per_group=4):
    """Scores with true mean 0 and a strong shared effect per behavior."""
    effect = np.repeat(rng.normal(size=n_groups), per_group)
    return pd.DataFrame(
        {
            "behavior_id": np.repeat(np.arange(n_groups), per_group),
            "seed": 0,
            "score": effect + 0.3 * rng.normal(size=n_groups * per_group),
        }
    )


def test_cluster_bootstrap_ci_covers_the_true_value():
    # Plan S0.4 asks for 93/100. The true coverage here is about 94% (measured with 3000
    # simulations), so 100 simulations would often fail by chance. 1000 tell 94% from 93%.
    rng = np.random.default_rng(0)
    covered = 0
    for i in range(1000):
        lo, hi = percentile_ci(cluster_bootstrap(_clustered(rng), _mean_score, reps=250, seed=i))
        covered += lo <= 0 <= hi
    assert covered / 1000 >= 0.93, covered


def test_cluster_bootstrap_is_wider_than_resampling_rows():
    preds = _clustered(np.random.default_rng(1))
    clustered = cluster_bootstrap(preds, _mean_score, reps=500)
    by_row = cluster_bootstrap(preds.assign(row=range(len(preds))), _mean_score, "row", reps=500)
    assert clustered.std() > 1.5 * by_row.std()


def test_cluster_bootstrap_averages_seeds_inside_each_replicate():
    one = _clustered(np.random.default_rng(2))
    two = one.assign(seed=1, score=-one["score"])  # cancels seed 0 on the same behaviors
    samples = cluster_bootstrap(pd.concat([one, two]), _mean_score, reps=50)
    assert np.allclose(samples, 0)
    assert seed_mean(pd.concat([one, two]), _mean_score) == pytest.approx(0)


def test_paired_diff_uses_the_same_behaviors_on_both_sides():
    a = _clustered(np.random.default_rng(3))
    b = a.assign(score=a["score"] - 0.1).sample(frac=1, random_state=0)  # row order must not matter
    diff, samples = paired_diff(a, b, _mean_score, reps=50)
    assert diff == pytest.approx(0.1)
    assert np.allclose(samples, 0.1)
    with pytest.raises(ValueError):
        paired_diff(a, b[b["behavior_id"] > 0], _mean_score, reps=2)


def test_tost_uses_the_90_percent_interval():
    samples = np.linspace(-1, 1, 10001)  # 90% interval is (-0.9, 0.9)
    assert tost(samples, 0.91) and not tost(samples, 0.89)
    assert not tost(samples + 0.5, 0.91)  # shifted out on one side


def test_holm_known_values():
    assert holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert holm([0.9, 0.8]) == [1.0, 1.0]


def test_mcnemar_exact_known_values():
    a = np.array([1] * 10 + [0] * 2 + [1] * 5)
    b = np.array([0] * 10 + [1] * 2 + [1] * 5)
    # two-sided binomial: 2 * (C(12,0) + C(12,1) + C(12,2)) / 2**12
    assert mcnemar(a, b) == pytest.approx(2 * (1 + 12 + 66) / 4096)
    assert mcnemar(a, a) == 1.0


def _shuffled_preds(seed_shift: dict, n_behaviors: int = 40) -> pd.DataFrame:
    """Shuffled-label-like predictions: random scores, one harmful and one benign row per
    behavior, 5 folds, and a per-seed shift of the harmful scores (`seed_shift`)."""
    rng = np.random.default_rng(0)
    rows = []
    for split_seed, shift in seed_shift.items():
        for b in range(n_behaviors):
            for label in (0, 1):
                score = rng.normal() + shift * label
                rows.append(
                    {"seed": split_seed, "behavior_id": b, "fold": b % 5, "label": label,
                     "score": score}
                )  # fmt: skip
    return pd.DataFrame(rows)


def test_c1_interval_plan_is_the_percentile_ci():
    from intentprobe.evaluate import c1_interval, percentile_ci

    samples = np.random.default_rng(1).normal(0.5, 0.03, 500)
    preds = _shuffled_preds({0: 0.0, 1: 0.0})
    assert c1_interval(preds, samples, 0.95) == percentile_ci(samples, 0.95)
    assert c1_interval(preds, samples, 0.95, "plan") == percentile_ci(samples, 0.95)


def test_c1_interval_seed_spread_is_wider_when_seeds_disagree():
    from intentprobe.evaluate import c1_interval

    samples = np.random.default_rng(1).normal(0.5, 0.03, 500)
    agree = c1_interval(_shuffled_preds({0: 0.0, 1: 0.0, 2: 0.0}), samples, 0.95, "seed_spread")
    disagree = c1_interval(_shuffled_preds({0: -0.6, 1: 0.0, 2: 0.6}), samples, 0.95, "seed_spread")
    assert disagree[1] - disagree[0] > agree[1] - agree[0]
    assert disagree[1] - disagree[0] > 2 * 1.96 * 0.03  # wider than the bootstrap alone


def test_c1_interval_rejects_unknown_rule_and_single_seed():
    from intentprobe.evaluate import c1_interval

    samples = np.full(10, 0.5)
    with pytest.raises(ValueError):
        c1_interval(_shuffled_preds({0: 0.0}), samples, 0.95, "nope")
    with pytest.raises(ValueError):
        c1_interval(_shuffled_preds({0: 0.0}), samples, 0.95, "seed_spread")


def test_c1_interval_seed_t_uses_the_per_seed_aurocs():
    from scipy.stats import t

    from intentprobe.evaluate import _per_seed_columns, c1_interval

    preds = _shuffled_preds({0: -0.3, 1: 0.0, 2: 0.3, 3: 0.1, 4: -0.1})
    per_seed = np.array([fold_auroc(rows) for rows in _per_seed_columns(preds)])
    half = t.ppf(0.975, 4) * per_seed.std(ddof=1) / np.sqrt(5)
    lo, hi = c1_interval(preds, np.full(10, 0.9), 0.95, "seed_t")  # samples are ignored
    assert lo == pytest.approx(per_seed.mean() - half)
    assert hi == pytest.approx(per_seed.mean() + half)
    with pytest.raises(ValueError):
        c1_interval(_shuffled_preds({0: 0.0, 1: 0.0}), np.full(10, 0.5), 0.95, "seed_t")
