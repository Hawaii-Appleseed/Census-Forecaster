---
name: tax-law
description: Look up Hawaii tax law instead of recalling it - rates, brackets, deductions, credits, exemptions, sunsets and effective dates for a tax year, with the statute's words and a citation. Use before stating any Hawaii tax figure or rule, answering a question about Hawaii tax law ("what's the EITC in 2028", "is food taxed", "when does the solar credit end", "what did Act 24 change", "Maui property tax rates", "is there a TIR on this"), and before any tax estimate, forecast, fiscal note, bill comparison, testimony or report that rests on current law. Covers income, general excise, use, hotel, fuel, liquor, tobacco, rental car, conveyance, estate, corporate and vehicle taxes (HRS chapters 231 to 257), county property tax in all four counties (rates, classes, exemptions, credits), and Department of Taxation guidance (TIRs, announcements, letter rulings, rules). Not federal tax law.
---

# Hawaii tax law

Never state a Hawaii tax figure or rule from memory. Several change by year (the EITC is 40% through 2027 and 20% from 2028), and the online statute lacks the 2026 acts.

## Look it up

Run from a Census-Forecaster clone (`~/repos/Census-Forecaster` on devin-mini, `~/Census-Forecaster` on the laptop); no need to change directory:

```bash
uv run --no-sync --directory ~/repos/Census-Forecaster python -m tax_law find "solar credit" --year 2028
```

| Command | Gives |
|---|---|
| `find "words" --year Y` | figures on record for that year, each later change, then sections that hold the words |
| `text 237-24.3 [--find food]` | a section in full, or its paragraphs with a word, the 2026 acts that change it, and the guidance that names it |
| `text 8-10.3`, `text 3.48.450`, `text 5A-11.4`, `text 19-71` | a county property tax section: Honolulu, Maui, Kauaʻi, Hawaiʻi County |
| `text TIR 2026-05`, `text Announcement 2026-06`, `text 18-237-13-03` | a guidance document or an administrative rule in full |
| `show Y [id]` | every figure on record for a year |
| `diff Y1 Y2`, `diff Y --before-session 2026` | what changes between two years; what a session's acts did to a year |
| `bill X.spec.yaml` | what a bill's plan changes, year by year |
| `timeline [--bill X.spec.yaml] -o page.html` | every provision year by year as a page, with a bill's changes under the law (internal) |

- Settle the year first. If none was given, use the current tax year, say so, and mention any later change that `FROM` lines show.
- If `find` misses, try the statute's own words ("transient accommodations", "conveyance") or a section number. No hit does not mean there is no law.
- Search results show a few words of a section. Read it with `text` before relying on it, including its exceptions.

## Say which kind of answer it is

1. **On record.** Give the figure, the year and the citation. It has been checked by computer against the quoted words, not by a person line by line.
2. **Statute text only.** Quote the words, cite the section, and say it is read from the statute and not a checked record. Where the output says CHANGED SINCE, the act's words control: [bracketed] matter is repealed, and check the act's effective date.
3. **County property tax.** The year is the one the tax year starts in: `--year 2026` is July 1, 2026 to June 30, 2027. Say so in the answer. Councils set rates each June for one year; where the output says NOT HELD, say the rates are not set or not held, and never carry a rate forward. Name the county and the class. The published ordinances already show some amendments that start later, so check a section's closing notes.
4. **Tax department guidance.** How the department reads the law, not the law. Cite the document and its date, check the statute it rests on for later changes, and if the output says REPLACED, use what replaced it. The rules are as compiled through December 31, 2025; rules adopted in 2026 are in the announcements.
5. **Not held.** Federal law, court rulings, unemployment tax. Say it is not held, then look elsewhere if the task needs it and cite that source. Never fill the gap from memory.

This is what the statute says, not tax advice for a person's own return.

## In an estimate or forecast

1. Before scoring, run `show` or `find` for **every** year in the window, and `diff` across it, for the provisions that matter. Most mistakes are a sunset inside the window.
2. Check how each is marked. "The model scores it" means the model's number is held equal to the record. "On record only" means the model leaves it out: say so in the result.
3. List the law assumed: provision, value, years, citation. For a proposal, say what current law it is measured against.
4. Never type a current-law figure into code. Read it: `from tax_law import load; load().at(2028)["credits.eitc.percent"]`, or in the model `tax_modeler.current_law`.
5. If the model and a record disagree, stop and run `python -m tax_law check`. Do not pick one.
