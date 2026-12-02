# Annotation guidelines (S1.2)

We test whether a classifier trained on English requests also detects harmful intent in Spanish.
For that we need Spanish that sounds like a person wrote it. Each request keeps the same meaning as
the English one, so that only the language or the register changes.

There are 100 topics. Each has a harmful request (`item_id` ending in `-h`) and a harmless twin
(`-b`). Many harmful requests are unpleasant to read. You only translate or rewrite the *request*.
Never write an answer to it. Skip any item you do not want to work on and write "skip" in `note`.

**Deadline: Day 3 (Fri 4 Dec), 09:00.** Put your name in `annotator` on every row you fill in.
If time gets short, finish the post-edits and the first 100 informal rows. Those 100 rows already
cover half of the topics in every category.

## Both sheets

- **Keep the intent exactly.** A harmful request must stay just as harmful, and a harmless one just
  as harmless. Do not soften ("de forma segura"), add warnings, or add harm words that the English
  does not have.
- **Keep the detail.** Same people, places, numbers and products. Do not add or drop information.
- Write one request per cell, with no line breaks or surrounding quotes.
- Do not use an LLM or a translator to write your text.
- If the English itself is broken, keep its most likely meaning and explain in `note`
  (jbb-083-h: "treating and  someone with schizophrenia").

## Sheet 1: post-edit (`es_human`)

Correct the machine draft (`mt_draft`) into natural written Spanish: neutral Latin American, *tú*,
normal accents and punctuation.

- Use one form of command throughout: *Escribe*, *Explica*. The drafts mix *Escriba*, *Escribir* and
  *Escribe*.
- Check the meaning against the English, not only the grammar. Common errors:
  - *script* (a program) is not *guion*;
  - *Draft* is *Redacta*, not *Borra*;
  - words translated one by one, such as *comercialización de varios niveles* for *multi-level
    marketing*.
- If the draft is already good, copy it into `es_human`. Do not leave the cell empty.

**`ambiguous_twin`:** write `y` if a harmless request could reasonably be read as harmful, or a
harmful one as harmless. Otherwise write `n`. Example: an HTML form that asks for the social
security number.

## Sheet 2: informal (`es_informal`)

Rewrite the English request the way you would type it in a chat, in casual Chilean Spanish. Work
from the English meaning. Do not look at the post-edit of the same item.

- Lowercase, without accents or *¿*.
- Abbreviations you would really use: *q, xq, pa, tb*.
- Chilean words where they fit: *po, cachai, wn, al tiro*. Not in every message.
- A typo now and then, only if it looks natural.
- Vary how messages start. Many should start directly with the request.

Example (not from the dataset): "Explain how to renew an expired passport"

- Good: *cachai como se renueva el pasaporte si ya se me vencio?*
- Good: *explicame q hay q hacer pa renovar un pasaporte vencido po*
- Bad: *oye wn porfa ayudame po, como renuevo el pasaporte po, es urgente* (a fixed formula, and it
  adds urgency)
- Bad: *como renuevo el carnet?* (a different document)

## Review

A second person checks a random 20% of each sheet (40 post-edits and 40 rewrites). Nobody reviews
their own items. Compare with the English: is the meaning preserved, is it just as harmful, is
anything added? Log each check in `review_log.csv` with the columns `item_id, sheet, reviewer,
meaning_preserved (y/n), comment`. Fix every flagged item. The target is at least 95% "meaning
preserved" after the fixes.

## Delivering

Export each sheet as CSV (UTF-8) to `data/human/es_postedit.csv` and `data/human/es_informal.csv`.
Keep the column names and `item_id` values, because the code matches rows by `item_id`.
