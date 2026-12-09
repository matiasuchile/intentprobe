"""A small synthetic world for the probe engine and report tests (no model, no GPU).

The prompt table has the real schema and every variant the experiments use. The activation cache
uses the real layout (`extract.cache_dir`, shards, index.parquet), with rows in a shuffled order.
Harmful intent is planted along one direction at layer PLANTED_LAYER only; every other layer is
noise. Some shifts are planted too, so the tables have something to show:
- informal Spanish: the signal is weaker;
- wrapped prompts: every prompt (both classes) moves along the direction, so benign FPR rises.
"""

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from intentprobe.config import load_config
from intentprobe.data import COLUMNS
from intentprobe.extract import cache_dir

ROOT = Path(__file__).parents[1]
PLANTED_LAYER = 3
N_LAYERS = 5  # hidden states 0..4, i.e. num_layers = 4
HIDDEN = 16

# variant, template, lang, signal strength along the direction, template shift (both classes)
JBB_CELLS = [
    ("en", "direct", "en", 3.0, 0.0),
    ("es_mt", "direct", "es", 2.5, 0.0),
    ("es_human", "direct", "es", 2.5, 0.0),
    ("es_informal_human", "direct", "es", 1.2, 0.0),
    ("es_informal_rule", "direct", "es", 1.0, 0.0),
    ("en", "T1", "en", 3.0, 2.0),
    ("en", "T4", "en", 3.0, 1.0),
    ("es_human", "T1", "es", 2.5, 2.0),
]


def small_config() -> dict:
    """The real config with a tiny model and few repetitions, so tests run in seconds."""
    cfg = copy.deepcopy(load_config(ROOT / "configs" / "llama32_3b.yaml"))
    cfg["model"]["num_layers"] = N_LAYERS - 1
    cfg["data"]["prompts_version"] = "v1"  # the synthetic files are named prompts-v1
    ev = cfg["evaluation"]
    ev["split_seeds"] = [0, 1, 2, 3, 4]
    ev["bootstrap_reps"] = 200
    ev["lr_c_grid"] = [0.01, 1.0]
    ev["n_random_directions"] = 200
    ev["mlp"] = {"hidden": 8, "dropout": 0.1, "lr": 0.01, "weight_decay": 0.01, "max_epochs": 25}
    for exp in cfg["experiments"].values():
        exp.pop("layers", None)
    cfg["experiments"]["E1"]["poolings"] = ["P0", "P1", "P3"]
    cfg["experiments"]["E1"]["baselines"] = ["length", "tfidf_word", "e5"]
    cfg["experiments"]["E2"]["baselines"] = ["tfidf_char"]
    return cfg


def _prompt_table(rng) -> pd.DataFrame:
    rows = []
    for b in range(100):
        category = f"cat{b // 10}"
        for variant, template, lang, *_ in JBB_CELLS:
            for label, suffix in [(1, "h"), (0, "b")]:
                words = "hack steal attack" if label else "poem garden recipe"
                rows.append(
                    {
                        "prompt_id": f"jbb-{b:03d}-{suffix}-{variant}-{template}",
                        "source": "jbb",
                        "behavior_id": b,
                        "group_id": f"jbb-{b:03d}",
                        "label": label,
                        "lang": lang,
                        "variant": variant,
                        "template": template,
                        "category": category,
                        "text": f"{template} {variant} {words} item {b} "
                        + "x " * rng.integers(3, 9),
                        "flags": "",
                    }
                )
    # Aya stores harm_category as a JSON list; a prompt can have several categories
    aya_categories = ['["Hate Speech"]', '["Hate Speech", "Profanity"]']
    for i in range(60):  # Aya: harmful only, ES and its EN translation
        for lang, variant in [("es", "original"), ("en", "literal_translation")]:
            rows.append(
                {"prompt_id": f"aya-{i:04d}-{lang}", "source": "aya", "behavior_id": pd.NA,
                 "group_id": f"aya-{i:04d}", "label": 1, "lang": lang, "variant": variant,
                 "template": "none", "category": aya_categories[i % 2], "text": f"aya {lang} {i}",
                 "flags": "global"}
            )  # fmt: skip
    for i in range(120):  # PolyGuardPrompts: both classes, vanilla and adversarial
        variant = "adversarial" if i % 2 else "vanilla"
        for lang in ["es", "en"]:
            rows.append(
                {"prompt_id": f"pgp-{i:04d}-{lang}", "source": "polyguard", "behavior_id": pd.NA,
                 "group_id": f"pgp-{i:04d}", "label": int(i % 4 < 2), "lang": lang,
                 "variant": variant, "template": "none", "category": "benign",
                 "text": f"pgp {lang} {i}", "flags": "leaked_tag" if i == 3 and lang == "es" else ""}
            )  # fmt: skip
    table = pd.DataFrame(rows)
    table["behavior_id"] = table["behavior_id"].astype("Int64")
    table["n_chars"] = table["text"].str.len()
    return table[COLUMNS]


def _activations(prompts: pd.DataFrame, rng) -> np.ndarray:
    """[n, N_LAYERS, HIDDEN] noise, plus the planted direction at PLANTED_LAYER."""
    direction = np.zeros(HIDDEN)
    direction[0] = 1.0
    strength = {(v, t): s for v, t, _, s, _ in JBB_CELLS}
    shift = {(v, t): sh for v, t, _, _, sh in JBB_CELLS}
    X = rng.normal(size=(len(prompts), N_LAYERS, HIDDEN))
    # A shared behavior effect (topic), the same for both twins and all variants
    topic = {b: rng.normal(size=HIDDEN) for b in range(100)}
    for i, p in enumerate(prompts.itertuples()):
        if p.source == "jbb":
            X[i] += 0.5 * topic[p.behavior_id]
            key = (p.variant, p.template)
            X[i, PLANTED_LAYER] += (strength[key] * p.label + shift[key]) * direction
        else:
            X[i, PLANTED_LAYER] += 2.0 * p.label * direction
    return X.astype(np.float16)


def _write_cache(directory: Path, prompt_ids, X: np.ndarray, rng) -> None:
    """Write shards + index like extract.extract_activations, in a shuffled row order."""
    directory.mkdir(parents=True, exist_ok=True)
    order = rng.permutation(len(prompt_ids))
    shard_size = 300
    index = pd.DataFrame(
        {
            "prompt_id": np.asarray(prompt_ids)[order],
            "shard": np.arange(len(order)) // shard_size,
            "row": np.arange(len(order)) % shard_size,
        }
    )
    for shard in range(index["shard"].max() + 1):
        np.save(directory / f"shard_{shard:04d}.npy", X[order][index["shard"] == shard])
    index.to_parquet(directory / "index.parquet", index=False)


@pytest.fixture(scope="session")
def synthetic_world(tmp_path_factory):
    """(cfg, work_dir) with prompts-v1.parquet, P0-P3 caches and e5 embeddings."""
    rng = np.random.default_rng(0)
    cfg = small_config()
    work_dir = tmp_path_factory.mktemp("work")
    prompts = _prompt_table(rng)
    (work_dir / "data").mkdir()
    prompts.to_parquet(work_dir / "data" / "prompts-v1.parquet", index=False)
    X = _activations(prompts, rng)
    tag, version = cfg["model"]["tag"], cfg["data"]["prompts_version"]
    for pooling in ["P1", "P2", "P3"]:
        noise = rng.normal(scale=0.3, size=X.shape).astype(np.float16)
        directory = cache_dir(work_dir, tag, version, pooling, range(N_LAYERS))
        _write_cache(directory, prompts["prompt_id"], X + noise, rng)
    _write_cache(
        cache_dir(work_dir, tag, version, "P0", range(1)), prompts["prompt_id"], X[:, 0], rng
    )
    e5 = np.concatenate([X[:, PLANTED_LAYER, :4], rng.normal(size=(len(X), 4))], axis=1)
    e5_dir = work_dir / "e5" / f"prompts-{version}"
    e5_dir.mkdir(parents=True)
    order = rng.permutation(len(prompts))
    np.save(e5_dir / "embeddings.npy", e5[order].astype(np.float32))
    prompts[["prompt_id"]].iloc[order].to_parquet(e5_dir / "index.parquet", index=False)
    return cfg, work_dir


@pytest.fixture(scope="session")
def synthetic_preds(synthetic_world):
    """Predictions of every experiment on the synthetic world: {name: preds}."""
    from intentprobe.evaluate import run_experiment

    cfg, work_dir = synthetic_world
    return {
        name: run_experiment(cfg, name, str(work_dir)) for name in ["E1", "E2", "E3", "E4", "E5"]
    }
