"""Chat rendering, token spans and activation caching (plan S0.3, Stage 2).

torch / transformers are imported inside functions, so the rest of the package (and the tests)
works on a CPU machine without them.

Cache layout, one directory per (model, prompt-table version, pooling, layer set):

    <work_dir>/acts/<model_tag>/prompts-<version>/<pooling>/layers-<first>-<last>/
        shard_0000.npy ...   fp16, shape [n_prompts, n_layers, hidden]  (P0: [n_prompts, hidden])
        index.parquet        prompt_id -> shard, row, n_tokens, span start/end
        meta.json            commit, versions, model revision, date_string, dtype
"""

from pathlib import Path

import pandas as pd

from intentprobe.config import get_hf_token

# Fixed strings of the Llama 3 template around the user content
USER_HEADER = "<|start_header_id|>user<|end_header_id|>\n\n"
ASSISTANT_SUFFIX = "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"


def cache_dir(
    work_dir: str | Path, model_tag: str, prompts_version: str, pooling: str, layers: range
) -> Path:
    """Cache directory for one (model, prompts version, pooling, layer set)."""
    layer_key = f"layers-{layers[0]}-{layers[-1]}"
    return Path(work_dir) / "acts" / model_tag / f"prompts-{prompts_version}" / pooling / layer_key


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
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        cfg["model"]["id"], revision=cfg["model"]["revision"], token=get_hf_token()
    )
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


def extract_activations(cfg: dict, prompts: pd.DataFrame, work_dir: str | Path) -> None:
    """One forward pass per prompt (fp16, right padding, length-sorted batches, sdpa), writing
    P0-P3 for all layers as fp16 shards + index + meta. Asserts no NaN/inf, logs max |activation|
    per layer and tokens/s. Skips shards already written in this session. (S2.1, S2.2)"""
    raise NotImplementedError("Plan steps S2.1-S2.2")


def embed_e5(cfg: dict, prompts: pd.DataFrame, work_dir: str | Path) -> None:
    """multilingual-e5 sentence embeddings for baseline B4 (mean pooling, L2-normalized,
    512-token cap; check the model card's input prefix). (S2.3)"""
    raise NotImplementedError("Plan step S2.3")


def load_activations(directory: str | Path, layer: int | None = None):
    """Memory-mapped activations from a cache directory, optionally a single layer, plus the
    index DataFrame. (Stage 3)"""
    raise NotImplementedError("Plan step S3.1")
