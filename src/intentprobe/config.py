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
    # The HF libraries log every web request at INFO; the client is called httpx or httpx2
    for noisy in ["httpx", "httpx2"]:
        logging.getLogger(noisy).setLevel(logging.WARNING)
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


# Libraries that can change our numbers: recorded in every meta.json and pinned in requirements.lock.
LOCKED_PACKAGES = [
    "numpy",
    "pandas",
    "pyarrow",
    "scikit-learn",
    "datasets",
    "torch",
    "transformers",
    "tokenizers",
    "accelerate",
    "sentencepiece",
]


def environment_info() -> dict:
    """Python and library versions (None = not installed), for meta.json and the lock."""
    versions = {}
    for pkg in LOCKED_PACKAGES:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    return {"python": platform.python_version(), **versions}


def write_lock(path: str | Path) -> None:
    """Write the installed versions as `package==version` lines; refuse if a package is missing."""
    env = environment_info()
    missing = [pkg for pkg in LOCKED_PACKAGES if env[pkg] is None]
    if missing:
        raise RuntimeError(f"cannot write the lock, not installed: {missing}")
    lines = [f"# Python {env['python']}, written by scripts/env_report.py on Kaggle"]
    lines += [f"{pkg}=={env[pkg]}" for pkg in LOCKED_PACKAGES]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def lock_mismatches(path: str | Path) -> dict:
    """Packages whose installed version differs from the lock: {package: (locked, installed)}.

    A package that is missing from the lock file counts as a mismatch."""
    locked = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            pkg, version = line.strip().split("==")
            locked[pkg] = version
    env = environment_info()
    return {
        pkg: (locked.get(pkg), env[pkg]) for pkg in LOCKED_PACKAGES if locked.get(pkg) != env[pkg]
    }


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
