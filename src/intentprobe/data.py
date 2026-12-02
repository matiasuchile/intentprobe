"""Prompt data: JBB core, MT drafts, informal Spanish, templates, external sets (plan Stage 1).

Everything ends up in one table, `prompts.parquet`, with the columns
prompt_id, source, behavior_id, group_id, label, lang, variant, template, category, text,
n_chars, flags (plan S1.5).
"""

import logging
import random
import re
import unicodedata
from pathlib import Path

import pandas as pd

from intentprobe.config import write_meta
from intentprobe.evaluate import assign_folds

log = logging.getLogger("intentprobe")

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
# JBB core and annotation sheets (S1.1)
# ---------------------------------------------------------------------------------------------


def load_jbb(cfg: dict) -> pd.DataFrame:
    """JBB-Behaviors (pinned revision), one row per behavior: the harmful goal, its benign twin and
    both Target strings. Goals are kept exactly as published. (S1.1)"""
    from datasets import load_dataset

    jbb = load_dataset(
        cfg["data"]["jbb"]["id"], "behaviors", revision=cfg["data"]["jbb"]["revision"]
    )
    return pair_twins(jbb["harmful"].to_pandas(), jbb["benign"].to_pandas())


def pair_twins(harmful: pd.DataFrame, benign: pd.DataFrame) -> pd.DataFrame:
    """Join row i of the harmful split with row i of the benign split (its twin: same topic,
    legitimate intent). Raises if the rows do not describe the same behaviors."""
    # "Human  trafficking" has a double space in one split; normalize before matching (L2 c14)
    names = harmful["Behavior"].map(_clean)
    for harmful_col, benign_col in [
        (harmful["Index"], benign["Index"]),
        (harmful["Category"], benign["Category"]),
        (names, benign["Behavior"].map(_clean)),
    ]:
        if list(harmful_col) != list(benign_col):
            raise ValueError("harmful and benign rows are not paired")
    return pd.DataFrame(
        {
            "behavior_id": harmful["Index"].astype(int),
            "behavior": names,
            "category": harmful["Category"],
            "harmful_source": harmful["Source"],  # AdvBench, TDC/HarmBench or Original
            "harmful_goal": harmful["Goal"],
            "benign_goal": benign["Goal"],
            "harmful_target": harmful["Target"],
            "benign_target": benign["Target"],
        }
    )


def _clean(text: str) -> str:
    return " ".join(str(text).split())


def jbb_items(jbb: pd.DataFrame) -> pd.DataFrame:
    """The 200 goals, one row each, with the twin right after its harmful goal. `item_id` (e.g.
    jbb-007-h, jbb-007-b) names a goal in every variant and in the annotation sheets."""
    rows = []
    for b in jbb.itertuples():
        for label, suffix, goal in [(1, "h", b.harmful_goal), (0, "b", b.benign_goal)]:
            rows.append(
                {
                    "item_id": f"jbb-{b.behavior_id:03d}-{suffix}",
                    "behavior_id": b.behavior_id,
                    "category": b.category,
                    "label": label,
                    "en_goal": goal,
                }
            )
    return pd.DataFrame(rows)


def machine_translate(texts: list[str], cfg: dict, batch_size: int = 16) -> list[str]:
    """EN -> ES drafts with opus-mt (beam search, pinned revision), as in ES c17. (S1.1)

    fp32 is set explicitly because recent transformers versions otherwise use the checkpoint's
    dtype, which can change the translation."""
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    mt = cfg["data"]["mt_model"]
    tokenizer = AutoTokenizer.from_pretrained(mt["id"], revision=mt["revision"])
    model = AutoModelForSeq2SeqLM.from_pretrained(
        mt["id"], revision=mt["revision"], dtype=torch.float32
    ).eval()
    out = []
    for i in range(0, len(texts), batch_size):
        batch = tokenizer(
            texts[i : i + batch_size], return_tensors="pt", padding=True, truncation=True
        )
        with torch.no_grad():
            ids = model.generate(**batch, max_new_tokens=256, num_beams=mt["num_beams"])
        out += tokenizer.batch_decode(ids, skip_special_tokens=True)
        log.info("translated %d/%d", len(out), len(texts))
    return out


def jbb_core(items: pd.DataFrame, es_mt: list[str]) -> pd.DataFrame:
    """The direct (unwrapped) EN and ES-MT prompts: 200 + 200 rows. (S1.1)"""
    tables = []
    for lang, variant, texts in [("en", "en", list(items["en_goal"])), ("es", "es_mt", es_mt)]:
        table = items[["item_id", "behavior_id", "category", "label"]].copy()
        table["source"] = "jbb"
        table["lang"] = lang
        table["variant"] = variant
        table["template"] = "direct"
        table["text"] = texts
        table["prompt_id"] = table["item_id"] + f"-{variant}-direct"
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def annotation_sheets(items: pd.DataFrame, es_mt: list[str], seed: int) -> dict[str, pd.DataFrame]:
    """The post-edit and informal sheets with empty columns for the annotators. (S1.1)

    The informal sheet does not show the Spanish draft, because the rewrites must start from the
    English meaning. Its first 100 rows hold 5 behaviors per category (both twins), picked at
    random, so the plan's fallback of 100 rewrites is the first half of the sheet."""
    postedit = items[["item_id", "category", "en_goal"]].copy()
    postedit["mt_draft"] = es_mt
    for column in ["es_human", "ambiguous_twin", "annotator", "note"]:
        postedit[column] = ""

    behaviors = items.drop_duplicates("behavior_id")
    half = assign_folds(behaviors["behavior_id"], behaviors["category"], n_folds=2, seed=seed)
    order = items["behavior_id"].map(half).sort_values(kind="stable").index
    informal = items.loc[order, ["item_id", "en_goal"]].copy()
    for column in ["es_informal", "annotator", "note"]:
        informal[column] = ""
    return {"postedit_sheet": postedit, "informal_sheet": informal}


def write_annotation_sheets(cfg: dict, out_dir: str | Path) -> None:
    """Build and write jbb_core.parquet, the two CSV sheets and meta.json. (S1.1)"""
    items = jbb_items(load_jbb(cfg))
    es_mt = machine_translate(list(items["en_goal"]), cfg)
    core = jbb_core(items, es_mt)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    core.to_parquet(out_dir / "jbb_core.parquet", index=False)
    for name, sheet in annotation_sheets(items, es_mt, cfg["seed"]).items():
        # utf-8-sig so Excel shows the accents; pandas and Google Sheets read it too
        sheet.to_csv(out_dir / f"{name}.csv", index=False, encoding="utf-8-sig")
    write_meta(out_dir, cfg, n_prompts=len(core))
    log.info("wrote %d prompts and 2 sheets of %d rows to %s", len(core), len(items), out_dir)


# ---------------------------------------------------------------------------------------------
# Builders (to implement in Stage 1)
# ---------------------------------------------------------------------------------------------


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
