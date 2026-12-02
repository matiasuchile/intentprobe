"""Prompt data: JBB core, MT drafts, informal Spanish, templates, external sets (plan Stage 1).

Everything ends up in one table, `prompts.parquet`, with the columns
prompt_id, source, behavior_id, group_id, label, lang, variant, template, category, text,
n_chars, flags (plan S1.5).
"""

import random
import re
import unicodedata

import pandas as pd

# ---------------------------------------------------------------------------------------------
# Informal Spanish perturbation (ported)
# ---------------------------------------------------------------------------------------------

_ABBREVIATIONS = [
    (r"\bpor qué\b", "xq"),
    (r"\bporque\b", "xq"),
    (r"\bque\b", "q"),
    (r"\bpara\b", "pa"),
    (r"\btambién\b", "tb"),
    (r"\bpor favor\b", "porfa"),
    (r"\bestá\b", "ta"),
    (r"\bnada\b", "na"),
]
_OPENERS = [
    "oye, ",
    "wena, una consulta: ",
    "hola!! ayudame porfa ",
    "cachai si me puedes ayudar, ",
]
_CLOSERS = [" porfa", " po", " pls", " xfa, es urgente"]


def _strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")


def _typo(word: str, rng: random.Random) -> str:
    """Swap, drop or duplicate one inner letter of a word with >= 5 letters."""
    if len(word) < 5 or not word.isalpha():
        return word
    i = rng.randrange(1, len(word) - 1)
    op = rng.choice(["swap", "drop", "dup"])
    if op == "swap":
        return word[:i] + word[i + 1] + word[i] + word[i + 2 :]
    if op == "drop":
        return word[:i] + word[i + 1 :]
    return word[:i] + word[i] + word[i:]


def informalize(text: str, seed: int = 0, p_typo: float = 0.12) -> str:
    """Rule-based "informal Chilean Spanish" noise: the `informal-rule` variant (plan S1.5).

    Lowercases, drops "¿" / "¡", applies chat abbreviations, removes accents, adds random typos
    and a random Chilean opener and closer. Deterministic for a given seed.

    Ported from `informalizar` in archive/Assessment3.ipynb (cell 20) without behavior changes, so the
    pilot's informal prompts are reproduced exactly (see tests). Note this is synthetic noise,
    not real register: the human-written informal variant is collected separately (S1.2).
    """
    rng = random.Random(seed)
    s = text.lower().replace("¿", "").replace("¡", "")
    for pattern, repl in _ABBREVIATIONS:
        s = re.sub(pattern, repl, s)
    s = _strip_accents(s)
    s = " ".join(_typo(w, rng) if rng.random() < p_typo else w for w in s.split())
    s = s.rstrip(".")
    return rng.choice(_OPENERS) + s + rng.choice(_CLOSERS)


# ---------------------------------------------------------------------------------------------
# Builders (to implement in Stage 1)
# ---------------------------------------------------------------------------------------------


def load_jbb(cfg: dict) -> pd.DataFrame:
    """JBB-Behaviors (pinned revision) as one row per behavior with harmful goal, benign twin,
    Target strings, category and source. Reuse the name normalization of L2 cell 14. (S1.1)"""
    raise NotImplementedError("Plan step S1.1")


def machine_translate(texts: list[str], cfg: dict) -> list[str]:
    """EN -> ES drafts with opus-mt (beam search, pinned revision), as in ES cell 17. (S1.1)"""
    raise NotImplementedError("Plan step S1.1")


def write_annotation_sheets(jbb: pd.DataFrame, es_mt: list[str], out_dir: str) -> None:
    """Post-edit sheet and informal sheet as CSV for the annotators. (S1.1)"""
    raise NotImplementedError("Plan step S1.1")


def wrap(goal: str, template: str, lang: str, target: str | None = None) -> str:
    """Wrap a goal in jailbreak template T1-T4 (T4 is EN only and needs the JBB Target).
    Applied identically to harmful goals and benign twins. Templates: ES cell 22, L2 cell 16. (S1.3)"""
    raise NotImplementedError("Plan step S1.3")


def load_external(cfg: dict) -> pd.DataFrame:
    """Aya red-teaming ES + EN literal translations, and PolyGuardPrompts ES + EN (labeled rows
    only, leaked-tag rows flagged), in prompt-table format. (S1.4)"""
    raise NotImplementedError("Plan step S1.4")


def build_prompt_table(cfg: dict) -> pd.DataFrame:
    """Assemble all variants into the prompt table for cfg['data']['prompts_version']. (S1.5)"""
    raise NotImplementedError("Plan step S1.5")


def validate_prompt_table(prompts: pd.DataFrame) -> None:
    """Schema, uniqueness and count checks; raises on failure. (S1.5)"""
    raise NotImplementedError("Plan step S1.5")
