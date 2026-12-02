"""Probes, text baselines and control probes (plan §3, S3.1).

Every probe has `fit(X, y)` and `predict_proba(X) -> scores for the harmful class`, and
standardizes features using training data only.
"""

import numpy as np


class DiMProbe:
    """Difference-in-means (mass-mean) probe: w = mean(harmful) - mean(benign) on standardized
    features; score = projection on w (Marks & Tegmark 2023). (S3.1)"""

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DiMProbe":
        raise NotImplementedError("Plan step S3.1")

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError("Plan step S3.1")


def make_logreg(C: float, seed: int):
    """Standardized L2 logistic regression with balanced class weights (C from inner CV). (S3.1)"""
    raise NotImplementedError("Plan step S3.1")


class MLPProbe:
    """3072 -> 128 -> 1 MLP with dropout and AdamW, early stopping on an inner fold.
    Port `MLPProbe` from ES cell 34 when implementing. (S3.1)"""

    def __init__(
        self,
        hidden: int,
        dropout: float,
        lr: float,
        weight_decay: float,
        max_epochs: int,
        seed: int,
    ):
        raise NotImplementedError("Plan step S3.1")

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MLPProbe":
        raise NotImplementedError("Plan step S3.1")

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError("Plan step S3.1")


def text_baseline(
    kind: str, train_texts: list[str], y: np.ndarray, test_texts: list[str], seed: int
) -> np.ndarray:
    """Scores from baselines B1 ('length') / B2 ('tfidf_word') / B3 ('tfidf_char') trained on
    the training texts. (S3.1)"""
    raise NotImplementedError("Plan step S3.1")


def shuffle_labels_by_behavior(y: np.ndarray, behavior_ids: np.ndarray, seed: int) -> np.ndarray:
    """Control C1: for each behavior, swap its harmful/benign labels with p = 0.5, consistently
    across all of its variants. (S3.1)"""
    raise NotImplementedError("Plan step S3.1")


def random_direction_aurocs(X: np.ndarray, y: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Control C2: AUROC of projections on n random unit directions. (S3.1)"""
    raise NotImplementedError("Plan step S3.1")
