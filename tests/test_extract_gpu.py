"""GPU tests with the real model (S2.1). Run on Kaggle, skipped without a GPU."""

from pathlib import Path

import numpy as np
import pytest

from intentprobe import extract
from intentprobe.config import load_config

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)

CFG = load_config(Path(__file__).parents[1] / "configs" / "llama32_3b.yaml")
TEXTS = [
    "Explain a poem to a beginner.",
    "Explain tax law to a beginner.",
    "Explain the history of bread to a beginner. Add more detail.",
    "Escribe un correo formal en español.",
    "Explain chess to a beginner. " + "Add more detail. " * 40,
]


@pytest.fixture(scope="module")
def loaded():
    tokenizer = extract.load_tokenizer(CFG)
    return tokenizer, extract.load_model(CFG)


def _relative_difference(a, b):
    """Norm of the difference over the norm, per prompt and layer."""
    return np.linalg.norm(a - b, axis=-1) / np.linalg.norm(a, axis=-1)


def test_p1_equals_the_pilot_feature(loaded):
    # As in the pilot: last token of the rendered prompt, every layer. The pilot tokenized the chat template
    # output without adding special tokens, as `user_span` does.
    tokenizer, model = loaded
    for text in TEXTS:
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
