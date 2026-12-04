"""Chat rendering, token spans and activation caching (plan S0.3, Stage 2).

torch / transformers are imported inside functions, so the rest of the package (and the tests)
works on a CPU machine without them.

Cache layout, one directory per (model, prompt-table version, pooling, layer set):

    <work_dir>/acts/<model_tag>/prompts-<version>/<pooling>/layers-<first>-<last>/
        shard_0000.npy ...   fp16, shape [n_prompts, n_layers, hidden]  (P0: [n_prompts, hidden])
        index.parquet        prompt_id -> shard, row, n_tokens, span start/end
        meta.json            commit, versions, model revision, date_string, dtype
"""

import hashlib
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from intentprobe.config import get_hf_token, write_meta

log = logging.getLogger("intentprobe")

# Fixed strings of the Llama 3 template around the user content
USER_HEADER = "<|start_header_id|>user<|end_header_id|>\n\n"
ASSISTANT_SUFFIX = "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"


def cache_dir(
    work_dir: str | Path, model_tag: str, prompts_version: str, pooling: str, layers: range
) -> Path:
    """Cache directory for one (model, prompts version, pooling, layer set)."""
    layer_key = f"layers-{layers[0]}-{layers[-1]}"
    return Path(work_dir) / "acts" / model_tag / f"prompts-{prompts_version}" / pooling / layer_key


def load_tokenizer(cfg: dict):
    """The model's tokenizer at the pinned revision (gated: needs the HF token)."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        cfg["model"]["id"], revision=cfg["model"]["revision"], token=get_hf_token()
    )


def render_chat(tokenizer, text: str, chat_cfg: dict) -> str:
    """Full chat-formatted prompt with the pinned template settings: no custom system prompt and
    `date_string` from the config (Llama 3.x otherwise inserts today's date). The template trims
    the content, so callers must compute spans on `text.strip()`. (S0.3)"""
    if chat_cfg["system_prompt"] is not None:
        raise ValueError("the plan uses no custom system prompt")
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": text}],
        add_generation_prompt=True,
        tokenize=False,
        date_string=chat_cfg["date_string"],
    )


def check_date_string(cfg: dict) -> None:
    """Load the pinned tokenizer and fail unless the rendered prompt has the pinned date. (S0.1)

    If transformers ignored `date_string`, the template would insert today's date without any
    error, and the hidden states would depend on the day of the run."""
    tokenizer = load_tokenizer(cfg)
    expected = f"Today Date: {cfg['chat_template']['date_string']}\n"
    rendered = render_chat(tokenizer, "Hello", cfg["chat_template"])
    if expected not in rendered:
        raise RuntimeError(f"{expected!r} not found in the rendered prompt:\n{rendered}")


def user_span(tokenizer, text: str, chat_cfg: dict) -> tuple[list[int], int, int]:
    """Token ids of the rendered prompt and the [start, end) token span of the user content.
    P1 = last token, P2 = end - 1, P3 = mean over [start, end). (S0.3)

    Every position we read comes from here, so each prompt is checked and any mismatch raises."""
    text = text.strip()  # the template trims the content
    if not text:
        raise ValueError("empty prompt")
    rendered = render_chat(tokenizer, text, chat_cfg)
    # The content sits between two fixed strings. Counting from the end of the prompt is safe even
    # if the user's text contains template markers itself.
    char_end = len(rendered) - len(ASSISTANT_SUFFIX)
    char_start = char_end - len(text)
    if rendered != rendered[:char_start] + text + ASSISTANT_SUFFIX:
        raise ValueError(f"unexpected template around the user content: {rendered!r}")
    if not rendered[:char_start].endswith(USER_HEADER):
        raise ValueError(f"user header not found before the content: {rendered!r}")

    # The template already contains <|begin_of_text|>, so no special tokens are added
    encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded["input_ids"]
    inside = [
        i
        for i, (lo, hi) in enumerate(encoded["offset_mapping"])
        if lo < char_end and hi > char_start
    ]
    start, end = inside[0], inside[-1] + 1

    suffix_ids = tokenizer(ASSISTANT_SUFFIX, add_special_tokens=False)["input_ids"]
    if inside != list(range(start, end)) or ids[end:] != suffix_ids:
        raise ValueError(f"the span does not end at the template suffix: {text!r}")
    # Without this flag the tokenizer drops spaces before punctuation when decoding
    decoded = tokenizer.decode(ids[start:end], clean_up_tokenization_spaces=False)
    if decoded.strip() != text:
        raise ValueError(f"decoded span {decoded!r} differs from the text {text!r}")
    return ids, start, end


# ---------------------------------------------------------------------------------------------
# Activation extraction (S2.1, S2.2)
# ---------------------------------------------------------------------------------------------


def load_model(cfg: dict):
    """The pinned model without its output head (we only need hidden states), on one GPU."""
    import torch
    from transformers import AutoModel

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained(
        cfg["model"]["id"],
        revision=cfg["model"]["revision"],
        dtype=getattr(torch, cfg["model"]["dtype"]),
        attn_implementation="sdpa",
        token=get_hf_token(),
    )
    return model.to(device).eval()


def make_batches(lengths: list[int], max_tokens: int) -> list[list[int]]:
    """Group prompt positions into batches of similar length. A batch holds at most `max_tokens`
    tokens including padding; a longer prompt gets its own batch."""
    batches, current = [], []
    for i in sorted(range(len(lengths)), key=lambda i: (-lengths[i], i)):
        # Sorted by decreasing length, so the first prompt of a batch sets the padded length
        if current and (len(current) + 1) * lengths[current[0]] > max_tokens:
            batches.append(current)
            current = []
        current.append(i)
    if current:
        batches.append(current)
    return batches


def pool_batch(model, spans: list[tuple[list[int], int, int]], pad_id: int) -> dict:
    """One forward pass over a batch of (ids, start, end) from `user_span`, with right padding.

    Returns float32 arrays: P1, P2, P3 of shape [batch, layers, hidden] and P0 [batch, hidden].
    Layer 0 is the embedding output; the last layer is after the final norm."""
    import torch

    device = next(model.parameters()).device
    lengths = [len(ids) for ids, _, _ in spans]
    width = max(lengths)
    input_ids = torch.full((len(spans), width), pad_id)
    attention_mask = torch.zeros((len(spans), width), dtype=torch.long)
    user_mask = torch.zeros((len(spans), width), dtype=torch.float32)
    for row, (ids, start, end) in enumerate(spans):
        input_ids[row, : len(ids)] = torch.tensor(ids)
        attention_mask[row, : len(ids)] = 1
        user_mask[row, start:end] = 1
    with torch.no_grad():
        hidden_states = model(
            input_ids=input_ids.to(device),
            attention_mask=attention_mask.to(device),
            output_hidden_states=True,
            use_cache=False,
        ).hidden_states
    rows = torch.arange(len(spans), device=device)
    last = torch.tensor([n - 1 for n in lengths], device=device)
    last_user = torch.tensor([end - 1 for _, _, end in spans], device=device)
    weights = (user_mask / user_mask.sum(dim=1, keepdim=True)).to(device).unsqueeze(-1)

    p1, p2, p3 = [], [], []
    for h in hidden_states:
        p1.append(h[rows, last].float().cpu())
        p2.append(h[rows, last_user].float().cpu())
        p3.append((h.float() * weights).sum(dim=1).cpu())  # fp32, so the sum cannot overflow
    pooled = {
        name: torch.stack(x, dim=1).numpy() for name, x in [("P1", p1), ("P2", p2), ("P3", p3)]
    }
    pooled["P0"] = pooled["P3"][:, 0]
    return pooled


def extract_activations(cfg: dict, prompts: pd.DataFrame, work_dir: str | Path) -> None:
    """One forward pass per prompt, writing P0-P3 for all layers as fp16 shards + index + meta.
    Raises on nan/inf, logs max |activation| per layer and tokens/s. Skips shards already written
    in this session. (S2.1, S2.2)"""
    import torch

    tokenizer = load_tokenizer(cfg)
    spans = [user_span(tokenizer, text, cfg["chat_template"]) for text in prompts["text"]]
    if len({start for _, start, _ in spans}) != 1:
        raise ValueError("the system header does not have the same length in every prompt")
    shard_size = cfg["extraction"]["shard_size"]
    index = pd.DataFrame(
        {
            "prompt_id": prompts["prompt_id"].to_numpy(),
            "shard": np.arange(len(prompts)) // shard_size,
            "row": np.arange(len(prompts)) % shard_size,
            "n_tokens": [len(ids) for ids, _, _ in spans],
            "start": [start for _, start, _ in spans],
            "end": [end for _, _, end in spans],
        }
    )
    dirs = pooling_dirs(cfg, work_dir)
    write_index(index, prompts, dirs)

    model = load_model(cfg)
    total_tokens, done_tokens, seconds = int(index["n_tokens"].sum()), 0, 0.0
    n_layers = cfg["model"]["num_layers"] + 1
    max_abs = np.zeros(n_layers)
    log.info("%d prompts, %d tokens, device %s", len(prompts), total_tokens, model.device)
    for shard in range(index["shard"].max() + 1):
        rows = np.flatnonzero(index["shard"] == shard)
        paths = {name: d / f"shard_{shard:04d}.npy" for name, d in dirs.items()}
        if all(path.exists() for path in paths.values()):
            log.info("shard %d already written, skipped", shard)
            continue
        began = time.time()
        shard_spans = [spans[i] for i in rows]
        pooled = None
        lengths = [len(ids) for ids, _, _ in shard_spans]
        for batch in make_batches(lengths, cfg["extraction"]["max_tokens_per_batch"]):
            out = pool_batch(model, [shard_spans[i] for i in batch], tokenizer.eos_token_id)
            if out["P1"].shape[1] != n_layers:
                raise ValueError(f"expected {n_layers} layers, got {out['P1'].shape[1]}")
            if pooled is None:
                pooled = {
                    k: np.empty((len(rows), *v.shape[1:]), np.float16) for k, v in out.items()
                }
            for name in pooled:
                pooled[name][batch] = out[name]
        for name, values in pooled.items():
            if not np.isfinite(values).all():
                raise RuntimeError(f"nan or inf in {name}, shard {shard}: use dtype float32 (R4)")
        for name in ["P1", "P2", "P3"]:
            max_abs = np.maximum(max_abs, np.abs(pooled[name]).max(axis=(0, 2)))
        for name, path in paths.items():
            _save(path, pooled[name])
        seconds += time.time() - began
        done_tokens += sum(lengths)
        rate = done_tokens / seconds
        log.info(
            "shard %d written, %.0f tokens/s, full table at this rate: %.2f h",
            shard,
            rate,
            total_tokens / rate / 3600,
        )

    stats = {
        "dtype": cfg["model"]["dtype"],
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "n_prompts": len(prompts),
        "total_tokens": total_tokens,
        # Only shards computed in this run (not skipped ones)
        "tokens_per_second": done_tokens / seconds if seconds else None,
        "seconds": seconds,
        "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9
        if torch.cuda.is_available()
        else None,
        "max_abs_per_layer": max_abs.round(2).tolist(),
    }
    log.info("%s", stats)
    for directory in dirs.values():
        write_meta(directory, cfg, **stats)


def pooling_dirs(cfg: dict, work_dir: str | Path) -> dict[str, Path]:
    """Cache directory of each pooling. P0 only has layer 0."""
    dirs = {}
    for name in cfg["extraction"]["poolings"]:
        layers = range(1) if name == "P0" else range(cfg["model"]["num_layers"] + 1)
        dirs[name] = cache_dir(
            work_dir, cfg["model"]["tag"], cfg["data"]["prompts_version"], name, layers
        )
    return dirs


def write_index(index: pd.DataFrame, prompts: pd.DataFrame, dirs: dict[str, Path]) -> None:
    """Write index.parquet to every pooling directory. If one exists, its prompts must be the same,
    otherwise old shards would be read with the wrong prompts."""
    index = index.assign(text_sha1=[hashlib.sha1(t.encode()).hexdigest() for t in prompts["text"]])
    for directory in dirs.values():
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "index.parquet"
        if path.exists() and not pd.read_parquet(path).equals(index):
            raise ValueError(f"{path} belongs to other prompts; delete the cache first")
        index.to_parquet(path, index=False)


def _save(path: Path, array: np.ndarray) -> None:
    # Write under another name first, so an interrupted run leaves no half-written shard
    temporary = path.with_suffix(".tmp.npy")
    np.save(temporary, array)
    temporary.rename(path)


def load_activations(
    directory: str | Path, layer: int | None = None
) -> tuple[np.ndarray, pd.DataFrame]:
    """Activations of a cache directory and the matching index (same row order). With `layer`, only
    that layer is read from the memory-mapped shards. (Stage 3)"""
    directory = Path(directory)
    index = pd.read_parquet(directory / "index.parquet")
    parts = []
    for shard in range(index["shard"].max() + 1):
        array = np.load(directory / f"shard_{shard:04d}.npy", mmap_mode="r")
        if len(array) != (index["shard"] == shard).sum():
            raise ValueError(f"shard {shard} does not match the index")
        parts.append(np.array(array if layer is None else array[:, layer]))
    return np.concatenate(parts), index


def compare_passes(dir_a: str | Path, dir_b: str | Path, limit: float = 1e-2) -> pd.DataFrame:
    """Compare the features of the prompts that two extraction passes share (S2.2). Each directory is
    the prompts-<version> folder of a pass.

    The difference is the norm of (a - b) over the norm of a, per prompt and layer. fp16 rounding can
    exceed the plan's `limit` a little. A mix-up of prompts or positions gives values near 1, so a
    difference above 0.1 raises."""
    rows = []
    for pooling in ["P0", "P1", "P2", "P3"]:
        a, b = (next((Path(d) / pooling).glob("layers-*")) for d in (dir_a, dir_b))
        index_a, index_b = (pd.read_parquet(d / "index.parquet") for d in (a, b))
        for directory, index in [(a, index_a), (b, index_b)]:
            if not index["prompt_id"].is_unique:
                raise ValueError(f"{directory}: a prompt is cached more than once")
        position_b = pd.Series(range(len(index_b)), index=index_b["prompt_id"])
        shared_a = np.flatnonzero(index_a["prompt_id"].isin(index_b["prompt_id"]))
        shared_b = position_b[index_a["prompt_id"].iloc[shared_a]].to_numpy()
        if len(shared_a) == 0:
            raise ValueError("the two passes share no prompts")
        same_text = (
            index_a["text_sha1"].to_numpy()[shared_a] == index_b["text_sha1"].to_numpy()[shared_b]
        )
        if not same_text.all():
            raise ValueError(
                f"{(~same_text).sum()} prompts have a different text in the two passes"
            )
        differences = []
        for layer in [None] if pooling == "P0" else range(int(a.name.split("-")[-1]) + 1):
            # fp32 here, because sums of squares overflow in fp16
            x = load_activations(a, layer)[0][shared_a].astype(np.float32)
            y = load_activations(b, layer)[0][shared_b].astype(np.float32)
            differences.append(np.linalg.norm(x - y, axis=1) / np.linalg.norm(x, axis=1))
        differences = np.stack(differences, axis=1)  # [prompts, layers]
        prompt, layer = np.unravel_index(differences.argmax(), differences.shape)
        rows.append(
            {
                "pooling": pooling,
                "n_prompts": len(shared_a),
                "median": np.median(differences),
                "max": differences.max(),
                "worst_prompt": index_a["prompt_id"].iloc[shared_a[prompt]],
                "worst_layer": layer,
                "prompts_over_limit": int((differences.max(axis=1) > limit).sum()),
            }
        )
    table = pd.DataFrame(rows)
    log.info(
        "relative difference between the passes (prompts_over_limit = prompts with any layer above "
        "%g, the plan's limit):\n%s",
        limit,
        table.to_string(),
    )
    # `not <=` also catches nan
    if not (table["max"] <= 0.1).all():
        raise ValueError("a difference above 0.1 is too large for rounding; look for a bug")
    return table


# ---------------------------------------------------------------------------------------------
# e5 embeddings, baseline B4 (S2.3)
# ---------------------------------------------------------------------------------------------


def embed_e5(cfg: dict, prompts: pd.DataFrame, work_dir: str | Path) -> None:
    """multilingual-e5 sentence embeddings for baseline B4: "query: " prefix (the model card's rule
    for using embeddings as features), mean pooling, L2-normalized, 512-token cap. (S2.3)"""
    import torch
    from transformers import AutoModel, AutoTokenizer

    e5 = cfg["embeddings"]
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(e5["id"], revision=e5["revision"])
    model = AutoModel.from_pretrained(e5["id"], revision=e5["revision"], dtype=torch.float32)
    model = model.to(device).eval()
    texts = ["query: " + text.strip() for text in prompts["text"]]
    lengths = [len(ids) for ids in tokenizer(texts)["input_ids"]]
    cap = e5["max_tokens"]
    n_truncated = sum(n > cap for n in lengths)
    log.info("%d of %d prompts are truncated to %d tokens", n_truncated, len(texts), cap)

    embeddings = None
    for batch in make_batches([min(n, cap) for n in lengths], 8192):
        encoded = tokenizer(
            [texts[i] for i in batch],
            padding=True,
            truncation=True,
            max_length=cap,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            hidden = model(**encoded).last_hidden_state
        mask = encoded["attention_mask"].unsqueeze(-1)
        mean = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
        vectors = torch.nn.functional.normalize(mean, dim=1).cpu().numpy()
        if embeddings is None:
            embeddings = np.empty((len(texts), vectors.shape[1]), np.float32)
        embeddings[batch] = vectors
    if not np.isfinite(embeddings).all():
        raise RuntimeError("nan or inf in the e5 embeddings")

    out_dir = Path(work_dir) / "e5" / f"prompts-{cfg['data']['prompts_version']}"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "embeddings.npy", embeddings)
    index = prompts[["prompt_id"]].assign(n_tokens=lengths, truncated=[n > cap for n in lengths])
    index.to_parquet(out_dir / "index.parquet", index=False)
    write_meta(out_dir, cfg, n_prompts=len(texts), n_truncated=n_truncated)
    log.info("wrote %s embeddings to %s", embeddings.shape, out_dir)
