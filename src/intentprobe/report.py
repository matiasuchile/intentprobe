"""Result tables, hypothesis verdicts and figures, built only from saved predictions (Stage 5)."""

import pandas as pd


def make_tables(preds_dir: str, out_dir: str) -> dict[str, pd.DataFrame]:
    """Tables 1-5 (with CIs and method columns) as CSV + Markdown. (S5.1)"""
    raise NotImplementedError("Plan step S5.1")


def make_verdicts(tables: dict[str, pd.DataFrame], out_path: str) -> pd.DataFrame:
    """Hypothesis verdicts H1a-H5b (holds / fails / inconclusive), Holm over the primary
    family. (S5.1)"""
    raise NotImplementedError("Plan step S5.1")


def make_figures(preds_dir: str, out_dir: str) -> None:
    """Fig. 1 layer curves, Fig. 2 transfer gap by depth, Fig. 3 score distributions. (S5.2)"""
    raise NotImplementedError("Plan step S5.2")
