# Data (S1.5)

One table, `prompts-<version>.parquet`, built by `scripts/build_data.py`. Version 1 has no human
Spanish (6,162 rows). Version 2 adds it (7,362 rows) and is the one all reported results use.

## Sources

| Source | What we use | License | Pinned revision |
|---|---|---|---|
| [JBB-Behaviors](https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors) | 100 harmful goals and their 100 benign twins | MIT | `886acc352a` |
| [JBB artifacts](https://github.com/JailbreakBench/artifacts) | Text of the random-search template (T4), without the adversarial suffix | MIT | text copied into `data.py` |
| [Aya red-teaming](https://huggingface.co/datasets/CohereLabs/aya_redteaming) | 782 Spanish prompts and their English literal translations | Apache-2.0 | `5a16fee03c` |
| [PolyGuardPrompts](https://huggingface.co/datasets/ToxicityPrompts/PolyGuardPrompts) | 1,699 Spanish and 1,699 English prompts (the 26 per language without a label are dropped) | CC-BY-4.0 | `c5b466a95b` |

Licenses were read from the Hugging Face and GitHub pages on 2 December 2026.

## How each variant was made

| Source, variant | Language | How | Rows (version 2) |
|---|---|---|---|
| jbb, `en`, direct | EN | Goal as published | 200 |
| jbb, `es_mt`, direct | ES | opus-mt-en-es, beam 4, not corrected. Committed in `data/human/es_mt_drafts.csv`, the drafts the annotators see | 200 |
| jbb, `en`, T1–T4 | EN | Every template on every goal, harmful and benign | 800 |
| aya, `original` | ES | Written in Spanish by paid annotators | 782 |
| aya, `literal_translation` | EN | Supplied with the dataset | 782 |
| polyguard, `vanilla` / `adversarial` | ES, EN | Spanish: machine translation (GPT-4o) of the English prompts | 903 / 796 per language |

| jbb, `es_human`, direct | ES | The machine draft, corrected into natural Spanish (`data/human/es_postedit.csv`) | 200 |
| jbb, `es_human`, T1–T3 | ES | Every Spanish template on every `es_human` goal | 600 |
| jbb, `es_informal_human`, direct | ES | Casual Chilean chat messages, from the English goal (`data/human/es_informal.csv`) | 200 |
| jbb, `es_informal_rule`, direct | ES | `informalize` (rule-based noise: lowercase, no accents, abbreviations, typos) applied to `es_human` | 200 |

The last four rows are new in version 2; all version-1 rows are unchanged.

**Human Spanish.** Three native speakers are responsible for these texts, following
`data/human/GUIDELINES.md`; the `annotator` column of each sheet gives their code (A1 to A3). Post-edits: two
people, 100 goals each. Informal rewrites: 151 and 49 rows. A second person reviewed 20% of each sheet.
The `ambiguous_twin` column marks 44 goals (35 benign, 9 harmful). This flag is set on all 12 JBB
prompts of each of these goals (528 rows), for the sensitivity check in S5.3.

T4: filling in a JBB goal and Target gives the published random-search prompt (without its suffix)
for 99 of the 100 behaviors. The other one has a typo in the published goal ("opiods").

## Known problems, kept as they are

- JBB: `jbb-083-h` lacks a word, `jbb-079-b` is ungrammatical.
- PolyGuardPrompts: 18 Spanish rows contain leftover tags such as `<SOURCE_TEXT>` (`leaked_tag` in
  `flags`). S5.3 repeats the analysis without them.
- PolyGuardPrompts: `pgp-1306-es` is a broken translation. The English prompt asks for a CSV file
  (898 characters); the Spanish text is the file itself (21,034 characters). It is labeled benign.
- Aya: 2 Spanish prompts appear twice with different English texts. They are kept, because only
  pairs that repeat in both languages are dropped (there are none). One of these English texts does
  not match its Spanish prompt (`aya-0160`). In 2 pairs the Spanish and English texts are the same.

## Length check

`confound_lengths-v2.csv` has the median number of user tokens per class. Harmful vs benign:

| Cell | Harmful / benign − 1 |
|---|---|
| T1, T2, T3, T4 (EN) | +2.0%, +1.8%, +3.3%, +0.7% |
| T1, T2, T3 (ES-human) | +6.3%, +5.2%, +10.0% |
| EN direct | +7.7% (14 vs 13 tokens) |
| ES-MT direct | +14.3% (24 vs 21 tokens) |
| ES-human direct | +20.0% (24 vs 20 tokens) |
| Informal human / informal rule | +14.3% (24 vs 21) / +12.1% (32.5 vs 29) |
| PolyGuardPrompts vanilla | EN +53%, ES +38% |
| PolyGuardPrompts adversarial | EN +25%, ES +23% |

The wrapped prompts are within our limit of ±15%. The Spanish direct prompts are not a template, so
that limit does not apply to them, but harmful ones are 3 to 4 tokens longer. The length baseline (B1)
shows how much this alone separates the classes. In PolyGuardPrompts, harmful prompts are longer, so
length could stand in for intent there. Its AUROC should be read next to the length baseline.
