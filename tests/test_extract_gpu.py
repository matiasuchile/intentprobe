"""GPU tests with the real model (plan S2.1). Run on Kaggle, skipped without a GPU."""

from pathlib import Path

import numpy as np
import pytest

from intentprobe import extract
from intentprobe.config import load_config

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)

CFG = load_config(Path(__file__).parents[1] / "configs" / "llama32_3b.yaml")
TOPICS = ["a poem", "tax law", "the history of bread", "un correo formal en español", "chess"]
# 32 prompts of very different lengths, so that a batch of 16 has at most about 8,192 tokens with
# padding. This is the most a real batch may hold (max_tokens_per_batch).
TEXTS = [
    f"Explain {TOPICS[i % 5]} to a beginner, version {i}. " + "Add more detail. " * (i * i // 8)
    for i in range(32)
]


@pytest.fixture(scope="module")
def loaded():
    tokenizer = extract.load_tokenizer(CFG)
    return tokenizer, extract.load_model(CFG)


def _relative_difference(a, b):
    """Norm of the difference over the norm, per prompt and layer."""
    return np.linalg.norm(a - b, axis=-1) / np.linalg.norm(a, axis=-1)


def test_batch_size_does_not_change_the_features(loaded):
    tokenizer, model = loaded
    spans = [extract.user_span(tokenizer, text, CFG["chat_template"]) for text in TEXTS]
    pad = tokenizer.eos_token_id
    single = [extract.pool_batch(model, [span], pad) for span in spans]
    batched = [extract.pool_batch(model, spans[i : i + 16], pad) for i in (0, 16)]
    worst = {}
    for name in ["P0", "P1", "P2", "P3"]:
        one = np.concatenate([out[name] for out in single])
        sixteen = np.concatenate([out[name] for out in batched])
        assert np.isfinite(one).all()
        worst[name] = _relative_difference(one, sixteen).max()
        print(f"{name}: largest relative difference, batch 1 vs 16: {worst[name]:.2e}")
    print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    assert max(worst.values()) < 1e-2


def test_p1_equals_the_pilot_feature(loaded):
    # ES c32: last token of the rendered prompt, every layer. The pilot tokenized the chat template
    # output without adding special tokens, as `user_span` does.
    tokenizer, model = loaded
    for text in TEXTS[:5]:
        rendered = extract.render_chat(tokenizer, text, CFG["chat_template"])
        encoded = tokenizer(rendered, return_tensors="pt", add_special_tokens=False).to(
            model.device
        )
        with torch.no_grad():
            hidden = model(**encoded, output_hidden_states=True).hidden_states
        pilot = torch.stack([h[:, -1].float().cpu() for h in hidden], dim=1).numpy()
        span = extract.user_span(tokenizer, text, CFG["chat_template"])
        ours = extract.pool_batch(model, [span], tokenizer.eos_token_id)["P1"]
        assert ours.shape == (1, 29, 3072)
        assert _relative_difference(pilot, ours).max() < 1e-2
