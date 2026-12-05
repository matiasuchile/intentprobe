import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from intentprobe import extract
from intentprobe.config import load_config

CFG = load_config(Path(__file__).parents[1] / "configs" / "llama32_3b.yaml")


def test_batches_cover_every_prompt_once_and_respect_the_budget():
    lengths = [5, 900, 12, 12, 300, 7, 2000, 64]
    batches = extract.make_batches(lengths, max_tokens=1000)
    assert sorted(i for batch in batches for i in batch) == list(range(len(lengths)))
    for batch in batches:
        padded = len(batch) * max(lengths[i] for i in batch)
        assert padded <= 1000 or len(batch) == 1


@pytest.fixture(scope="module")
def tiny_model():
    """A random 3-layer Llama on CPU, so pooling is tested without the real weights."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    config = transformers.LlamaConfig(
        vocab_size=200,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=3,
        num_attention_heads=2,
    )
    return transformers.LlamaModel(config).eval()


def _random_spans(rng, n=12):
    spans = []
    for _ in range(n):
        length = int(rng.integers(8, 40))
        start = 3
        end = int(rng.integers(start + 1, length - 1))
        spans.append((rng.integers(1, 200, size=length).tolist(), start, end))
    return spans


def test_pooling_matches_a_direct_computation_and_ignores_padding(tiny_model):
    import torch

    spans = _random_spans(np.random.default_rng(0))
    pooled = extract.pool_batch(tiny_model, spans, pad_id=0)
    other_pad = extract.pool_batch(tiny_model, spans, pad_id=99)
    for i, (ids, start, end) in enumerate(spans):
        with torch.no_grad():
            hidden = tiny_model(torch.tensor([ids]), output_hidden_states=True).hidden_states
        hidden = torch.stack(hidden)[:, 0].numpy()  # [layers, tokens, hidden], no padding
        expected = {
            "P1": hidden[:, -1],
            "P2": hidden[:, end - 1],
            "P3": hidden[:, start:end].mean(axis=1),
            "P0": hidden[0, start:end].mean(axis=0),
        }
        for name, values in expected.items():
            np.testing.assert_allclose(pooled[name][i], values, atol=1e-5)
            np.testing.assert_allclose(other_pad[name][i], values, atol=1e-5)
    # The tested positions differ, so a swap of P1 and P2 would be noticed
    assert np.abs(pooled["P1"] - pooled["P2"]).max() > 0.1


class _FakeTokenizer:
    eos_token_id = 0


@pytest.fixture
def small_run(tiny_model, monkeypatch, tmp_path):
    """A 10-prompt extraction with the tiny model, shards of 4."""
    cfg = copy.deepcopy(CFG)
    cfg["model"]["num_layers"] = 3
    cfg["extraction"].update(shard_size=4, max_tokens_per_batch=100)
    spans = _random_spans(np.random.default_rng(1), n=10)
    prompts = pd.DataFrame(
        {"prompt_id": [f"p{i}" for i in range(10)], "text": [str(i) for i in range(10)]}
    )
    monkeypatch.setattr(extract, "load_tokenizer", lambda cfg: _FakeTokenizer())
    monkeypatch.setattr(extract, "load_model", lambda cfg: tiny_model)
    monkeypatch.setattr(extract, "user_span", lambda tokenizer, text, chat: spans[int(text)])
    return cfg, prompts, spans, tmp_path


def test_cache_rows_match_their_prompts(small_run, tiny_model):
    cfg, prompts, spans, work_dir = small_run
    extract.extract_activations(cfg, prompts, work_dir)
    dirs = extract.pooling_dirs(cfg, work_dir)
    for name, directory in dirs.items():
        values, index = extract.load_activations(directory)
        assert list(index["prompt_id"]) == list(prompts["prompt_id"])
        for i, span in enumerate(spans):
            alone = extract.pool_batch(tiny_model, [span], pad_id=0)[name][0]
            np.testing.assert_allclose(values[i], alone, atol=2e-3)  # fp16 rounding
        assert (directory / "meta.json").exists()
    one_layer, _ = extract.load_activations(dirs["P1"], layer=2)
    np.testing.assert_array_equal(one_layer, extract.load_activations(dirs["P1"])[0][:, 2])


def test_rerun_skips_written_shards_and_rejects_other_prompts(small_run, monkeypatch):
    cfg, prompts, _, work_dir = small_run
    extract.extract_activations(cfg, prompts, work_dir)
    shard = extract.pooling_dirs(cfg, work_dir)["P2"] / "shard_0001.npy"
    before = np.load(shard)
    shard.unlink()  # as if the session had stopped here
    calls = []
    pool = extract.pool_batch
    monkeypatch.setattr(
        extract,
        "pool_batch",
        lambda model, spans, pad: calls.append(len(spans)) or pool(model, spans, pad),
    )
    extract.extract_activations(cfg, prompts, work_dir)
    assert sum(calls) == 4  # only the missing shard is recomputed
    np.testing.assert_array_equal(np.load(shard), before)
    with pytest.raises(ValueError):
        extract.extract_activations(cfg, prompts.iloc[::-1], work_dir)


def test_nan_stops_the_run(small_run, monkeypatch):
    cfg, prompts, _, work_dir = small_run
    pool = extract.pool_batch

    def broken(model, spans, pad):
        out = pool(model, spans, pad)
        out["P3"][0, 1, 0] = np.inf
        return out

    monkeypatch.setattr(extract, "pool_batch", broken)
    with pytest.raises(RuntimeError, match="P3"):
        extract.extract_activations(cfg, prompts, work_dir)
    assert not list(work_dir.rglob("shard_*.npy"))


def _two_passes(small_run):
    """Pass 1 and a pass 2 with the same prompts in another order plus different batches."""
    cfg, prompts, _, work_dir = small_run
    cfg["data"]["prompts_version"] = "v1"  # independent of the version in the config file
    extract.extract_activations(cfg, prompts, work_dir)
    cfg2 = copy.deepcopy(cfg)
    cfg2["data"]["prompts_version"] = "v2"
    cfg2["extraction"].update(shard_size=3, max_tokens_per_batch=500)
    extract.extract_activations(cfg2, prompts.iloc[::-1].reset_index(drop=True), work_dir)
    root = work_dir / "acts" / cfg["model"]["tag"]
    return root / "prompts-v1", root / "prompts-v2"


def test_compare_passes_matches_rows_by_prompt_id(small_run):
    pass1, pass2 = _two_passes(small_run)
    table = extract.compare_passes(pass1, pass2).set_index("pooling")
    assert list(table.index) == ["P0", "P1", "P2", "P3"]
    assert (table["n_prompts"] == 10).all()
    assert table["max"].max() < 2e-3  # only fp16 storage rounding
    assert (table["prompts_over_limit"] == 0).all()


def test_compare_passes_detects_mixed_up_rows_and_changed_texts(small_run):
    pass1, pass2 = _two_passes(small_run)
    shard = pass2 / "P2" / "layers-0-3" / "shard_0000.npy"
    values = np.load(shard)
    np.save(shard, values[::-1])  # rows no longer match the index
    with pytest.raises(ValueError, match="bug"):
        extract.compare_passes(pass1, pass2)
    np.save(shard, values)
    path = pass2 / "P1" / "layers-0-3" / "index.parquet"
    index = pd.read_parquet(path)
    index.loc[0, "text_sha1"] = "other"
    index.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="different text"):
        extract.compare_passes(pass1, pass2)
