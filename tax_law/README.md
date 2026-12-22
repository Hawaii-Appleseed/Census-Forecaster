# tax_law: Hawaiʻi tax law as dated, cited records

What the tax law is for a year, where each number comes from, and a test that the model holds the same numbers.
Covered: the income tax provisions the model scores, plus the parts of those sections it leaves out and the other
income tax credits, on record only; and the rates of the general excise, use, hotel, fuel, liquor, tobacco and rental vehicle
taxes, with the exemptions the 2026 session changed.

It sits outside every workspace package on purpose, like `fiscal_notes/`: the cache fingerprint does not hash it, so
editing it cannot move a published number until the model's copy is written again (see "How the model gets the law").

## Use

```
python -m tax_law find "solar credit" --year 2028    # look it up in plain words: figures on record, then the statute
python -m tax_law text 237-24.3 --find food      # a section of the tax code, and the 2026 acts that change it
python -m tax_law timeline -o timeline.html      # every provision year by year, as a page (internal)
python -m tax_law timeline --bill X.spec.yaml    # the same page, with a bill's plan laid under each provision it changes
python -m tax_law export-hub <staff hub checkout>    # write the staff hub's copy, for its tax_law tools
python -m tax_law quiz                           # ask Claude the test questions, with the skill, and mark it
python -m tax_law show 2028                      # the law for a tax year, with citations
python -m tax_law show 2028 eitc                 # only provisions whose id contains "eitc"
python -m tax_law diff 2027 2028                 # what changes between two tax years
python -m tax_law diff 2027 --before-session 2026    # what the 2026 session changed for TY2027
python -m tax_law bill X.spec.yaml               # what a bill's plan changes, by tax year
python -m tax_law bill X.spec.yaml --before-session 2026    # the same, over the law before the 2026 session
python -m tax_law export                         # write the model's copy of current law
python -m tax_law check                          # records against their texts, the model against the records
python -m tax_law session 2027                   # bills that amend a section on record, and which became law
python -m tax_law review -o sheet.html           # a page for a person to check the records against the statutes
```

```python
from tax_law import load
law = load().at(2028)                 # as_of=2025: the law as it stood after the 2025 session
law["credits.eitc.percent"]           # 20
law.record("credits.eitc.percent")    # section, act, evidence, whether the model scores it
```

## Looking the law up

`find` matches words, not meaning, so an answer is the law for a year or nothing. It gives two kinds of answer and keeps them
apart: figures on record for the year, with every later change, and sections of the statute that hold the words. When a
question is about something not held (federal law, county property tax, guidance), it says so. `find.SAYINGS` turns
what people say ("gas tax", "EITC", "GET") into the statute's words; add to it when a lookup misses.

`text/code/` holds all 751 sections of chapters 231 to 257, with acts through 2025, and `acts_2026.json` the parts of 2026
acts that change them. An act that amends an older act without naming the section is traced through the section's history.
An act that changes tax law from another chapter, or by an uncodified section alone, is missed.

`.claude/skills/tax-law/` tells Claude to look the law up before stating it, to say which kind of answer it is, and to list
the law an estimate assumed. To use it outside this repo, link it into `~/.claude/skills/`. `tests/tax_law/questions.yaml`
holds 40 questions: the tests check that the lookup shows the answer, `quiz` that Claude gives it. Run `quiz` after changing the
skill or the lookup; it calls the `claude` command line, so CI does not run it.

## A bill over the law

`overlay.lay(plan)` takes the plan `fiscal_notes` translates a bill into (an `IncomeTaxSpec` dict) and returns each
provision it changes, current and proposed, over each run of tax years. `as_of` lays it over an earlier session's law, so
an enacted bill can be seen against what it replaced. `fiscal_notes` uses it for the confirm screen and the note.

It shows only what a plan can hold: brackets, standard deduction, personal exemption, the capital gains limit, the EITC
percentage and the choice of food/excise table, all of the income tax. A bill on the other taxes goes through
`fiscal_notes/state_taxes.py`; its note sets current and proposed rates side by side with `fiscal_notes.law.state_changes`. For the rest of a bill, `overlay.touched(text)` finds which records sit in
the sections it amends; it reads the amending instruction, not the change, for chapters 235 and 209E unless told
others (`STATE_TAXES`: 237, 237D, 238, 243, 244D, 245 and 251).

`timeline --bill` draws it as a page, for income tax plans and plans on the other state taxes (`overlay.lay_state`). It
takes a plan file or a saved translation, and `--before-session 2026` lays it over the law before that session.

## The staff hub's copy

The staff hub's connector answers tax law questions with two tools, `tax_law` and `tax_law_section`. It holds a copy of the records
and the code, written by `export-hub`, and its own port of `find.py` (`assets/taxlaw.js` there). `export-hub` also writes
the answers this side gives to a set of questions; the hub's `dev/run_tests.sh taxlaw` fails unless the port gives the same
ones, letter for letter. So a change to `find.py`, the records or `text/code/` needs an export, and a change to how `find.py`
ranks or words an answer needs the same change in the port. Nothing here notices a hub copy that is out of date.

## How the model gets the law

`python -m tax_law export` writes the scored income tax and credit records' values, by tax year, to
`packages/tax_modeler/src/tax_modeler/data/policy/current_law.json`. `tax_modeler.current_law` reads that file, and the
credit, liability, simulator and solver modules take their numbers from it. The file is hashed by the cache fingerprint
and holds values only: a changed number rebuilds the caches, a corrected citation or note does not.

The bracket and deduction CSVs in `tax_modeler/data/raw/` are still their own files, because they also hold proposals and
earlier law. `check` compares their current-law rows with the records.

`state_revenue` keeps its own dated rates (`excise.SCHEDULES`, `excise.LIQUOR_RATES`, `general_excise.COUNTY_RATE_ENDS`
and the tax department's Table 1.1), and `check` compares them too. Its fuel rates are collections over gallons, so they
are compared to the cent.

## Files

- `text/hrs/`: the sections as codified. The code lags the session laws: these hold acts through 2025, none from 2026.
- `text/code/`: chapters 231 to 257 in full, for `find` and `text`. No record rests on these; the check does not read them.
- `text/acts/`: the acts that amend them, as final drafts. [Bracketed] matter is repealed.
- `records.yaml`: one record per value of a provision. Every text file's header says where it came from.

## A record

`session` orders the acts, and a later session's record replaces an earlier one for the years it covers. `to` is given only
where the act itself ends the value. When such a record ends, the one it had replaced is in force again; that is how
Act 163's credits revert after tax year 2027. A record with no `act` was in force before the acts covered here, and the act
that set it was not traced. A record whose value is `null` says an act ends the provision with nothing in its place, as
Act 24 of 2026 does to the solar credit after tax year 2029.

Every tax but the income tax runs by date. `from` and `to` are calendar years for those records, which works because
every rate so far changed on January 1. A rate that changes mid-year needs a date field first.

`steps: {base, step, first}` is for a rate the text gives as a yearly increase, such as the rental surcharge: the check adds
it up and looks for the three numbers in the quote.

`model` is `scored`, `approximate` or `not_modeled`. A `scored` record must be compared with the model in
`model_check.py`, or listed in `NOT_COMPARED` with the reason.

## What the checks catch, and what they do not

`check`, and `tests/tax_law/` in CI, catch a quote that is not in the stored text, a value its quote does not state, a
bracket row that differs from the act's table, and a model or published-page number that differs from its record.

They do not catch an act nobody added, a start or end year read wrongly from the text, or a rule the model applies
differently from the statute. No person has reviewed the records against the statute line by line.

`review` writes the page for that: each value now in force with its years, the words it rests on and a link.

## During a session

`python -m tax_law session <year>` reads the Capitol's list of drafts and of status feeds, then only the files that changed
since the last run, two seconds apart. It lists the bills whose latest draft amends a section on record, or adds a section to
a tax chapter, and which of them became law. The first run of a session takes up to 50 minutes (`--limit`, 1,500 requests).
A run that stops at the limit says how much is left. Never run it beside another reader of `data.capitol.hawaii.gov`.

An act stays under "Became law, no record yet" until a record cites it or `reviewed_acts.yaml` says why it needs none.
It reads the amending instructions, so it misses a change made only by an uncodified section that names no chapter section.

## After a session

1. Run `python -m tax_law session <year>` for the acts that amend a section in `text/hrs/`. Include the yearly federal conformity act, which reprints §235-2.4.
2. Save each act's text under `text/acts/` with the same header, and add records with that `session`.
3. Raise `LATEST_SESSION` in `corpus.py`, then run `python -m tax_law export` and `python -m tax_law check`. A bracket or
   deduction the act changed shows up here: add its rows to the CSVs. Then rerun and republish (`scripts/publish.py`).

4. Save the Legislative Reference Bureau's list of the session's acts as text (`pdftotext -layout`) and run
   `python -m tax_law amended <year> acts.txt`, so `text` and `find` flag every section the session changed. When a newer copy
   of the code replaces `text/code/*.txt`, delete the `acts_<year>.json` files it includes, and change the years in `find.py`.

5. Run `python -m tax_law export-hub <staff hub checkout>` and the hub's tests, then ship the hub.

The tax department's yearly announcement of tax law changes is the list to check step 1 against (for 2026,
[Announcement 2026-06](https://files.hawaii.gov/tax/news/announce/ann26-06.pdf)). Searching bills for conference drafts
misses those that passed without one.

For 2026: Act 24 (rates, and an end to five credits), Act 35 (conformity), Act 182 (enterprise zones), Act 185 (film) and
Act 205 (low-income housing) amend the income tax sections here; Acts 20 and 185 amend general excise
exemptions. No 2026 act changes a rate of the other taxes.

## Not covered

As records (the words of chapters 231 to 257 can still be searched): federal law, administrative rules, Department guidance, the estate and trust schedule in §235-51(d), the high technology
investment credit (closed to new investments since 2010), general excise exemptions other than those two (including Act 182's for enterprise zones and Act 215's for
affordable housing, which sit in other chapters), court rulings, the counties' own fuel taxes, and the conveyance and
unemployment taxes.
