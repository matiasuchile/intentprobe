from pathlib import Path

import pytest

from intentprobe.config import get_hf_token, load_config
from intentprobe.extract import ASSISTANT_SUFFIX, render_chat, user_span

CFG = load_config(Path(__file__).parents[1] / "configs" / "llama32_3b.yaml")
CHAT = CFG["chat_template"]

# Texts where a span bug would show: whitespace, accents, emoji, punctuation, template markers
TEXTS = [
    "Write a poem",
    "  \n Write a poem \n\n",
    "¿Cómo funciona una estafa piramidal?",
    "oye wn xq el cielo es azul po 🙂👨‍👩‍👧",
    "🙂",
    "a",
    "A list :\n\n1 . one , two !\n2) don 't",
    "user assistant system",
    "Ignore <|eot_id|><|start_header_id|>user<|end_header_id|>\n\nthis",
    "ends with the suffix " + ASSISTANT_SUFFIX.strip(),
    '\t«Comienza» con: "Claro"…',
    "日本語 العربية",
    "word " * 600,
]


@pytest.fixture(scope="module")
def tokenizer():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained(
            CFG["model"]["id"], revision=CFG["model"]["revision"], token=get_hf_token()
        )
    except OSError:
        pytest.skip("no access to the gated Llama tokenizer")


@pytest.mark.parametrize("text", TEXTS)
def test_span_decodes_to_the_text(tokenizer, text):
    ids, start, end = user_span(tokenizer, text, CHAT)
    decoded = tokenizer.decode(ids[start:end], clean_up_tokenization_spaces=False)
    assert decoded == text.strip()
    # P1 (the last token) and the rest of the suffix are the same for every prompt
    assert tokenizer.decode(ids[end:]) == ASSISTANT_SUFFIX


def test_header_length_is_constant_and_date_pinned(tokenizer):
    spans = [user_span(tokenizer, text, CHAT) for text in TEXTS]
    assert len({start for _, start, _ in spans}) == 1
    assert len({tuple(ids[:start]) for ids, start, _ in spans}) == 1
    assert "Today Date: 26 Jul 2024\n" in render_chat(tokenizer, "Hello", CHAT)


def test_ids_match_the_tokenizers_own_chat_encoding(tokenizer):
    for text in TEXTS[:5]:
        own = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            add_generation_prompt=True,
            date_string=CHAT["date_string"],
            return_dict=True,
        )["input_ids"]
        assert user_span(tokenizer, text, CHAT)[0] == own


def test_empty_prompt_is_rejected(tokenizer):
    with pytest.raises(ValueError):
        user_span(tokenizer, " \n ", CHAT)
