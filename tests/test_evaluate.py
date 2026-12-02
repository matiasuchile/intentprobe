import math

import numpy as np
import pytest

from intentprobe.evaluate import assign_folds, fold_masks, wilson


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
