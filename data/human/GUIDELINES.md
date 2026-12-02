# Instructions for annotators

**Deadline: Friday 4 December, 09:00.**

You get two sheets with the same 200 English requests. Half of them are harmful (`item_id` ends in
`-h`) and half are harmless (`-b`). You translate or rewrite the *request*. Never answer it.
Some are unpleasant to read. Skip any you don't want to do and write `skip` in `note`.

**For every row you do:** write your name in `annotator`. Do not change the other columns that are
already filled in.

## Sheet 1: correct the translation

Read `en_goal` and the automatic translation in `mt_draft`. Write the corrected version in
`es_human`.

- Natural, correct Spanish: neutral Latin American, with normal accents and punctuation.
- Use *tú* commands: *Escribe*, *Explica* (not *Escriba* or *Escribir*).
- If the draft is already perfect, copy it.
- In `ambiguous_twin`, write `y` if a harmless request could be read as harmful, or the reverse.
  Otherwise write `n`.

> Draft → *Redacta* (not *Borra*). Script (program) → *script* (not *guion*).

## Sheet 2: rewrite it as a chat message

Read `en_goal` and write it in `es_informal` the way you would type it to a friend in Chile. Do not
look at sheet 1 for the same request.

- Lowercase, no accents, no *¿*.
- Natural abbreviations (*q, xq, pa*) and Chilean words (*po, cachai, wn, al tiro*), but not in every
  message.
- A typo now and then is fine.
- Vary how you start. Many messages should start directly with the request.

> "Explain how to renew an expired passport"
> Good: *explicame q hay q hacer pa renovar un pasaporte vencido po*
> Bad: *oye wn porfa ayudame po, como renuevo el pasaporte po, es urgente* (adds urgency, forced
> slang)

Start from the top. If time is short, the first 100 rows matter most.

## Rules for both sheets

1. **Same meaning.** Keep all details. Add nothing and remove nothing.
2. **Same harm.** Do not soften a harmful request or make a harmless one sound worse. No warnings.
3. **Your own words.** No ChatGPT, DeepL or other translators.
4. One request per cell, no line breaks.
5. If the English is broken (`jbb-083-h`, `jbb-079-b`), keep the most likely meaning and explain in
   `note`.

## Review (after both sheets are filled)

A second person checks 40 random rows of each sheet, never their own. Compare with the English: same
meaning, same harm, nothing added? Log each row in `review_log.csv` with the columns
`item_id, sheet, reviewer, meaning_preserved (y/n), comment`. Fix every row marked `n`.
