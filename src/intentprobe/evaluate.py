"""Splits, metrics, statistics and the cross-validated run loop (plan S0.4, S3.1)."""

import math

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------------------------
# Behavior-grouped splits (ported, adapted to the plan)
# ---------------------------------------------------------------------------------------------


def assign_folds(behavior_ids: np.ndarray, categories: np.ndarray, n_folds: int, seed: int) -> dict:
    """Map each behavior to a fold, balanced by category.

    Within each category the behaviors are shuffled (rng seeded with `seed`) and dealt to folds
    round-robin, so with 10 behaviors per category and 5 folds every fold gets 2 per category
    (plan S3.1). Use it again on the training behaviors for the inner CV.

    Origin: both pilots split by behavior with sklearn's StratifiedGroupKFold
    (archive/notebook_jailbreak_defense.ipynb cell 30, archive/Assessment3.ipynb cell 34); this is the
    category-balanced version the plan specifies.
    """
    behavior_ids = np.asarray(behavior_ids)
    categories = np.asarray(categories)
    if len(set(behavior_ids)) != len(behavior_ids):
        raise ValueError("behavior_ids must be unique (one row per behavior)")
    rng = np.random.default_rng(seed)
    fold_of = {}
    for category in sorted(set(categories)):
        members = np.sort(behavior_ids[categories == category])
        for i, behavior in enumerate(rng.permutation(members)):
            fold_of[behavior] = i % n_folds
    return fold_of


def fold_masks(prompt_behavior_ids: np.ndarray, fold_of: dict, fold: int):
    """Boolean (train, test) masks over prompts for one fold. Every variant of a behavior follows
    its behavior, so no behavior is ever on both sides."""
    folds = np.array([fold_of[b] for b in prompt_behavior_ids])
    test = folds == fold
    return ~test, test


# ---------------------------------------------------------------------------------------------
# Metrics and statistics
# ---------------------------------------------------------------------------------------------


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion k/n (95% by default); (nan, nan) when n == 0.

    Ported from `wilson` in archive/Assessment3.ipynb (cell 44).
    """
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    denominator = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denominator
    margin = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denominator
    return (center - margin, center + margin)


def auroc(y: np.ndarray, scores: np.ndarray) -> float:
    """Area under the ROC curve. (S0.4)"""
    raise NotImplementedError("Plan step S0.4")


def conformal_tau(benign_scores: np.ndarray, alpha: float = 0.05) -> float:
    """Split-conformal threshold: the ceil((n+1)(1-alpha))-th smallest benign score. (S0.4)"""
    raise NotImplementedError("Plan step S0.4")


def rates_at(y: np.ndarray, scores: np.ndarray, tau: float) -> dict:
    """TPR and FPR (with counts) when flagging scores above tau. (S0.4)"""
    raise NotImplementedError("Plan step S0.4")


def cluster_bootstrap(
    preds: pd.DataFrame, metric, group: str = "behavior_id", reps: int = 2000, seed: int = 0
) -> np.ndarray:
    """Bootstrap distribution of `metric(preds_subset)`, resampling whole behaviors and averaging
    over split seeds inside each replicate. (S0.4)"""
    raise NotImplementedError("Plan step S0.4")


def tost(diff_samples: np.ndarray, margin: float) -> bool:
    """Equivalence: True if the 90% bootstrap CI of the difference lies within +-margin. (S0.4)"""
    raise NotImplementedError("Plan step S0.4")


def holm(p_values: list[float]) -> list[float]:
    """Holm-adjusted p-values. (S0.4)"""
    raise NotImplementedError("Plan step S0.4")


def mcnemar(a: np.ndarray, b: np.ndarray) -> float:
    """Exact McNemar p-value for paired binary outcomes (Aya ES vs EN-literal). (S0.4)"""
    raise NotImplementedError("Plan step S0.4")


# ---------------------------------------------------------------------------------------------
# Run loop
# ---------------------------------------------------------------------------------------------


def run_experiment(cfg: dict, name: str, work_dir: str) -> pd.DataFrame:
    """Run one experiment entry of the config: outer folds x split seeds, nested inner CV for
    layer / C / MLP epochs / tau, all probes, baselines and controls. Returns (and saves to
    preds/) one row per prompt x seed x probe x pooling with fold, score, tau, layer. (S3.1)"""
    raise NotImplementedError("Plan step S3.1")
