"""Config loading, seeding, logging and run metadata. Shared by every script."""

import importlib.metadata
import json
import logging
import os
import platform
import random
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import yaml


def load_config(path: str | Path) -> dict:
    """Read a YAML config into a plain dict."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and (if installed) torch. Prefer passing explicit rngs where possible."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def setup_logging() -> logging.Logger:
    """Plain logging to stderr with timestamps."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    return logging.getLogger("intentprobe")


def get_hf_token() -> str | None:
    """HF token from the HF_TOKEN env var or, on Kaggle, from Kaggle Secrets. Never hard-code it."""
    token = os.environ.get("HF_TOKEN")
    if token:
        return token
    try:
        from kaggle_secrets import UserSecretsClient  # only exists on Kaggle
    except ImportError:
        return None
    return UserSecretsClient().get_secret("HF_TOKEN")


def git_commit() -> str:
    """Current git commit hash (with a '-dirty' suffix if there are uncommitted changes)."""
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"
    return commit + ("-dirty" if dirty else "")


def environment_info() -> dict:
    """Python and library versions, for meta.json."""
    versions = {}
    for pkg in ["numpy", "pandas", "pyarrow", "scikit-learn", "datasets", "torch", "transformers"]:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    return {"python": platform.python_version(), **versions}


def write_meta(out_dir: str | Path, cfg: dict, **extra) -> Path:
    """Write meta.json next to an artifact: commit, versions, config and any extra fields."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "environment": environment_info(),
        "config": cfg,
        **extra,
    }
    path = out_dir / "meta.json"
    path.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return path
