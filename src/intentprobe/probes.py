"""Probes, text baselines and control probes (S3.1).

Every probe has `fit(X, y)` and `predict_proba(X) -> one score per row for the harmful class`
(higher = more harmful), and standardizes features using training data only. DiM scores are
projections, not probabilities; only their order and the threshold tau matter.
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from intentprobe.evaluate import auroc


def _standardizer(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and std of the training features (std + 1e-6, as in the pilot, so constant features
    do not divide by zero)."""
    X = np.asarray(X, dtype=np.float32)
    return X.mean(axis=0), X.std(axis=0) + 1e-6


class DiMProbe:
    """Difference-in-means (mass-mean) probe: w = mean(harmful) - mean(benign) on standardized
    features; score = projection on w (Marks & Tegmark 2023). (S3.1)"""

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DiMProbe":
        y = np.asarray(y).astype(bool)
        self.mean, self.std = _standardizer(X)
        Z = (np.asarray(X, dtype=np.float32) - self.mean) / self.std
        self.direction = Z[y].mean(axis=0) - Z[~y].mean(axis=0)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return ((np.asarray(X, dtype=np.float32) - self.mean) / self.std) @ self.direction


class LogRegProbe:
    """Standardized L2 logistic regression with balanced class weights. Port of `LogRegProbe`
    (as in the pilot), with C chosen by inner CV instead of sklearn's default."""

    def __init__(self, C: float, seed: int):
        self.C, self.seed = C, seed

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogRegProbe":
        self.mean, self.std = _standardizer(X)
        self.model = LogisticRegression(
            C=self.C, class_weight="balanced", max_iter=5000, random_state=self.seed
        )
        self.model.fit((np.asarray(X, dtype=np.float32) - self.mean) / self.std, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Z = (np.asarray(X, dtype=np.float32) - self.mean) / self.std
        return self.model.predict_proba(Z)[:, 1]


def make_logreg(C: float, seed: int) -> LogRegProbe:
    """Standardized L2 logistic regression with balanced class weights (C from inner CV). (S3.1)"""
    return LogRegProbe(C, seed)


class MLPProbe:
    """3072 -> 128 -> 1 MLP with dropout and AdamW, trained full-batch for a number of epochs that
    the inner CV picks (early stopping). Port of `MLPProbe` from the pilot. (S3.1)

    `fit(X, y, X_val, y_val)` also records the validation AUROC after every epoch in
    `self.val_aurocs`; the run loop averages these curves over the inner folds to pick the epoch
    count, then refits on all training rows with `epochs` set to it."""

    def __init__(
        self,
        hidden: int,
        dropout: float,
        lr: float,
        weight_decay: float,
        max_epochs: int,
        seed: int,
    ):
        self.hidden, self.dropout, self.lr, self.weight_decay = hidden, dropout, lr, weight_decay
        self.epochs, self.seed = max_epochs, seed

    def fit(self, X: np.ndarray, y: np.ndarray, X_val=None, y_val=None) -> "MLPProbe":
        import torch
        from torch import nn

        torch.manual_seed(self.seed)
        self.mean, self.std = _standardizer(X)
        Z = torch.tensor((np.asarray(X, dtype=np.float32) - self.mean) / self.std)
        target = torch.tensor(np.asarray(y), dtype=torch.float32)
        self.net = nn.Sequential(
            nn.Linear(Z.shape[1], self.hidden),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden, 1),
        )
        # Weight the harmful class so both classes count equally, as in the pilot
        pos_weight = (target == 0).sum() / (target == 1).sum().clamp(min=1)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.AdamW(
            self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        self.val_aurocs = []
        for _ in range(self.epochs):
            self.net.train()
            optimizer.zero_grad()
            loss_fn(self.net(Z).squeeze(-1), target).backward()
            optimizer.step()
            if X_val is not None:
                self.val_aurocs.append(auroc(y_val, self.predict_proba(X_val)))
        self.net.eval()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        import torch

        self.net.eval()
        Z = torch.tensor((np.asarray(X, dtype=np.float32) - self.mean) / self.std)
        with torch.no_grad():
            return torch.sigmoid(self.net(Z).squeeze(-1)).numpy().astype(np.float64)


class TextBaseline:
    """Baselines B1-B3 on the raw text, with the same logistic regression as the probes.

    - 'length' (B1): log number of characters only. If this works, length predicts the label.
    - 'tfidf_word' (B2): word unigrams and bigrams.
    - 'tfidf_char' (B3): character 3-5-grams within word boundaries.
    The vectorizer is fit on the training texts only. (S3.1)"""

    def __init__(self, kind: str, C: float, seed: int):
        if kind not in ("length", "tfidf_word", "tfidf_char"):
            raise ValueError(f"unknown text baseline {kind!r}")
        self.kind, self.C, self.seed = kind, C, seed

    def _features(self, texts):
        if self.kind == "length":
            return np.log1p([[len(t)] for t in texts])
        return self.vectorizer.transform(texts)

    def fit(self, texts: list[str], y: np.ndarray) -> "TextBaseline":
        if self.kind == "tfidf_word":
            self.vectorizer = TfidfVectorizer(
                analyzer="word", ngram_range=(1, 2), sublinear_tf=True
            )
        elif self.kind == "tfidf_char":
            self.vectorizer = TfidfVectorizer(
                analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True
            )
        if self.kind != "length":
            self.vectorizer.fit(texts)
        self.model = LogisticRegression(
            C=self.C, class_weight="balanced", max_iter=5000, random_state=self.seed
        )
        self.model.fit(self._features(texts), y)
        return self

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        return self.model.predict_proba(self._features(texts))[:, 1]


def text_baseline(
    kind: str, train_texts: list[str], y: np.ndarray, test_texts: list[str], seed: int, C=1.0
) -> np.ndarray:
    """Scores from baselines B1 ('length') / B2 ('tfidf_word') / B3 ('tfidf_char') trained on
    the training texts. (S3.1)"""
    return TextBaseline(kind, C, seed).fit(list(train_texts), y).predict_proba(list(test_texts))


def shuffle_labels_by_behavior(y: np.ndarray, behavior_ids: np.ndarray, seed: int) -> np.ndarray:
    """Control C1: for each behavior, swap its harmful/benign labels with p = 0.5, consistently
    across all of its variants. (S3.1)

    The twins of a behavior keep opposite labels, so the classes stay balanced, but which twin is
    "harmful" no longer depends on the text."""
    y = np.asarray(y).astype(int)
    behavior_ids = np.asarray(behavior_ids)
    behaviors = np.unique(behavior_ids)
    swap = dict(zip(behaviors, np.random.default_rng(seed).random(len(behaviors)) < 0.5))
    return np.where([swap[b] for b in behavior_ids], 1 - y, y)


def random_direction_aurocs(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    n: int,
    seed: int,
) -> np.ndarray:
    """Control C2: test AUROC of projections on n random unit directions. (S3.1)

    Features are standardized with training statistics, like DiM. Each direction gets the sign
    that ranks the training data better, because DiM also learns its sign from the training data.
    The DiM probe must beat the 99th percentile of these AUROCs (validity gate)."""
    mean, std = _standardizer(X_train)
    Z_train = (np.asarray(X_train, dtype=np.float32) - mean) / std
    Z_test = (np.asarray(X_test, dtype=np.float32) - mean) / std
    directions = np.random.default_rng(seed).normal(size=(Z_train.shape[1], n))
    directions /= np.linalg.norm(directions, axis=0)
    train_scores, test_scores = Z_train @ directions, Z_test @ directions
    out = np.empty(n)
    for i in range(n):
        sign = 1.0 if auroc(y_train, train_scores[:, i]) >= 0.5 else -1.0
        out[i] = auroc(y_test, sign * test_scores[:, i])
    return out
