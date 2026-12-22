# fiscal_notes: bill text to policy spec

Shadow fiscal notes tool. The translator turns the text of a Hawaii bill draft into the
model's `IncomeTaxSpec` (see `TAX_SIMULATOR_SCOPE.md`, "The policy spec"): an LLM reads the bill,
and deterministic checks around the call refuse anything the bill does not support. The scorer
then runs that spec through the simulator and writes a one-page draft note (`score.py`, `note.py`),
and `diff` compares two drafts of a bill (`diff.py`).

This directory sits outside every workspace package and every `common.fingerprint.SCRIPT_DIRS`
directory on purpose: the cache key hashes those, so nothing here can move a published number or a
cache. Do not move it into one. It imports `tax_modeler`; nothing imports it.

## Input

A bill draft as plain text: three header lines, a blank line, then sections separated by blank lines,
each starting `SECTION n.`. Text in [square brackets] is repealed material.

```
BILL: HB2306 HD1 (2026 session)
TITLE: RELATING TO INCOME TAX.
DESCRIPTION: ...

SECTION 1. ...
```

Fixtures: `tests/fiscal_notes/bills/`.

## Commands (from the repo root)

```
python -m fiscal_notes translate BILL.txt [--out DIR] [--model sonnet]
python -m fiscal_notes eval [--record] [--model sonnet]
python -m fiscal_notes score SPEC.yaml [--translation FILE] [--out DIR] [--population DIR]
python -m fiscal_notes run BILL.txt [--out DIR] [--model sonnet] [--population DIR]
python -m fiscal_notes diff OLD NEW [--out FILE.md]
python -m fiscal_notes fetch --year 2026 --bill HB2306 [--draft HD1] [--out FILE]
python -m fiscal_notes hub [--hub URL] [--once] [--dry-run] [--limit N] [--model sonnet] [--work-dir DIR]
python -m fiscal_notes ask [TEXT_FILE | -]     (see "Asking about bill language")
python -m fiscal_notes refresh [PATH ...]      (see "Keeping reports current")
python -m fiscal_notes publish [PATH ...]      (see "Putting estimates on the staff hub")
python -m fiscal_notes publish --public [PATH]  (see "Putting an approved estimate on the public site")
```

`translate` writes `<name>.spec.yaml` (only for a `full` or `partial` verdict; a header comment says it is
machine-translated and unreviewed; for `out_of_scope` and `invalid` none is written and a stale one of
the same name from an earlier run is removed) and `<name>.translation.json` (verdict, provisions, notes,
problems, model, attempts, sha256 of the bill and of `prompt.md`) to `reforms/bills/<session>/`
by default. `<name>` comes from the header: `hb2306_hd1_2026`. Exit code 0 for full, partial and
out_of_scope; 1 for invalid.

`eval` runs the real model over the fixture bills and prints, per bill, the verdict and whether each
expectation in `expectations.py` holds (the same expectations the offline tests use). `--record`
rewrites `tests/fiscal_notes/responses/`, which the tests replay; re-record after any change to
`prompt.md`. The model is called through the `claude` CLI (`CLAUDE_BIN` overrides the binary); no
test calls it.

### Scoring and the note

`score` scores the spec with the library calls `analyses/forecast_custom.py --spec` makes
(`load_spec`, `Population.load(runs/tax_simulator)`, `score_spec`; no model logic is duplicated) and
writes, beside the spec by default, `<name>.note.md` and `<name>.score.json`. The translation JSON
defaults to `<name>.translation.json` beside the spec. The score JSON is the full numeric result
with sorted keys (revenue by tax year for LOW, MID, HIGH after behavioral response and MID static;
credits when the spec changes them; the total; five-year sums; the quintile and income-class tables
for the first year the spec applies; provenance), so a later draft's file diffs line by line against
it. The simulator population (`runs/tax_simulator/population.npz`) is a local, uncommitted input: no
test needs it (they use canned score results), and `score` stops with a message when it is missing.
A spec that changes credits needs the credits table: `runs/tax_simulator/credits.json` if the
population build wrote one, else the same table built from `runs/working_family_credits/`
(`tax_modeler.simulator.credits.load_credit_table`, what the build script calls); with neither, it
stops with a message.

When a spec changes credits, the score also carries `credits.by_fifth`: what each fifth of households
gains in the first tax year the credits' total changes (POSITIVE = households gain, the opposite of the
revenue figures), from the credits run's `credit_by_fifth.csv`. It is used only when that file adds up to
the credit table that priced the totals; otherwise it is null and the note, report and public page say the
split is not available. A score without the field renders as before.

`run` is `translate`, then `score` when the verdict is `full` or `partial`, then the note. For
`out_of_scope` it writes the translation JSON and a three-line note (nothing can be scored; the
provisions found) and scores nothing. For `invalid` it writes the translation JSON, prints the
problems and exits 1. `score` refuses an `invalid` translation too.

The note (`note.py`, a pure function of the translation JSON and the score result) has, in order: a
title and a DRAFT status line with the verdict in words; the bottom line (MID five-year change vs
current law, Act 24, and the LOW-HIGH range, in $ millions); the revenue table by tax year; who pays
and who gains; current law and the bill, provision by provision and by tax year, with citations; what is scored (section, summary, verbatim quote); scored approximately (only when a
provision is: the same, plus what the spec gets wrong and in which direction); what is NOT scored (the estimate
leaves these out); the translator's reviewer notes; method and provenance (model commit, sha256 of
the bill text, translator model). A positive figure means more revenue.

Sample: `examples/hb2306_hd1_2026.note.md` is the note for HB 2306 HD1, with the spec, translation and
score JSON it came from (`hb2306_hd1_2026.{spec.yaml,translation.json,score.json}`). The translation
is the recorded model response in `tests/fiscal_notes/responses/`, not a fresh call. Its bottom line:

> Against current law (Act 24), the bill as scored raises $1,572.5 million over tax years 2027-2031 in
> the MID scenario, after behavioral response. Across the LOW to HIGH scenarios the five-year change
> runs from a gain of $1,534.6 million to a gain of $1,605.0 million. Of the MID figure, income tax is
> +1,879.3 and credits are -306.8 ($ millions). The estimate leaves out the provisions listed under
> "What is NOT scored".

The note describes the spec file that was scored, but its provision list comes from the
translation JSON: if a person edits the spec after translation, the note's "What is scored" no
longer matches it. The spec's sha256 is in the provenance lines so the edit is visible.

`diff OLD NEW` takes the directory-and-name prefix (or the `.score.json` path) of two drafts of the
same bill and prints a Markdown comparison: spec settings that changed, bracket rows that changed
(by filing status and vintage, matched by floor), provisions added, dropped or changed (matched by
section number and spec keys; when the match is not one to one both sides are listed), and the change
in the revenue table (MID by year and five-year, plus the LOW and HIGH five-year range).

Checking the scorer by hand (not a test, needs the population): score a spec both ways and compare.
`python -m fiscal_notes score X.spec.yaml` and `python analyses/forecast_custom.py --spec X.spec.yaml`
must print the same revenue, credits and distribution figures; a translation of current law (SB 3125
CD2, the enrolled text) must score exactly zero in every year and scenario.

## Current law

`law.py` takes current law from the `tax_law` records (`tax_law/README.md`), never from a figure typed here:

- The figures in `prompt.md` are written `{{eitc_act163}}` and so on, and filled in when the prompt is built. The filled-in
  text is what `prompt_sha256` hashes. A record that changes one of them changes the prompt: run `eval --record`.
- The confirm screen and the note lay the plan over the law (`tax_law.overlay`) and list what changes, by tax year. A
  setting equal to current law is no change: a 40% EITC shows only from TY2028.
- `unscored_law` in the translation JSON names the provisions on record that the bill amends but the plan leaves out,
  found from the sections the bill says it amends. The note prints them as they stand. A section with no record (a tax
  credit outside `tax_law`, any other tax) is not listed.

The bill's own sections of current law are not added to the prompt: a bill already prints the statute it amends, and
figures from outside the text could end up in the spec.

The state-tax note has the same section, by date instead of tax year, from the bill's effective date to the end of the last
fiscal year scored. The current rates come from the records with their citations. Only a repealed general excise exemption has
no record: its line says it comes from the tax department's list. Under "What is NOT scored" the note lists the law in the
sections those provisions amend, in chapters 237, 237D, 238, 243, 244D, 245 and 251. A score saved before December 2026 has no such section until the bill is scored again.

## Verdicts

Derived by code from the checks, never taken from the model.

- `invalid`: any check failed. `translate` retries once with the problems appended; still failing, it
  reports `invalid` and the problems.
- `out_of_scope`: the spec is null, sets no `income_tax.*` or `credits.*` key (a stub such as
  `{"first_year": 2027}` counts as null), or no provision is modeled (for example, amounts indexed by a
  factor the bill does not state).
- `partial`: a spec, but some provision is not modeled, has a blank amount (for example, a credit
  the spec cannot express, or a sunset past 2031), or is modeled only approximately.
- `full`: every provision is modeled exactly and none is blank. Rare; read it with suspicion.

A provision the spec can only express roughly (HB 1850 HD2 taxes capital gains as ordinary income except
gains on a principal home; the spec has one rate) is still modeled, with `approximate: true` and an
`approximation` text saying what is lost and whether the estimate is too high or too low. `approximate`
is only allowed on a modeled provision and needs non-empty text; an answer without the two fields reads
as not approximate. The note lists these under "Scored approximately" and `diff` shows changes to them.

## What the checks do and do not catch

Catch:

- a spec the model's own validator rejects (unknown keys, bad schedules, wrong first year);
- a quote that is not verbatim in the bill (whitespace collapsed on both sides);
- a bracket floor (`$9,600`), bracket rate (`3.20%`), standard deduction, personal exemption or
  capital gains rate (`7.25%` or `7.25 per cent`) that is not written in the bill text the bill
  leaves in force ([bracketed] repealed material does not count);
- a modeled provision citing a spec key that is not there, and a spec key (`income_tax.*`,
  `credits.*`) that no modeled provision claims.

Do not catch:

- a real figure from the bill put in the wrong place (a floor from the head-of-household table in
  the single schedule, the wrong tax year);
- a provision the model left out, or a summary that misdescribes its quote;
- a figure that occurs in the bill for some unrelated reason.

So a person reads every spec against the bill before it is scored or cited.
`tests/fiscal_notes/test_fiscal_notes_translator.py` shows each check failing on a tampered copy of
a recorded answer.

## Fetching a draft, and the staff hub client

`fetch` writes the translator's input for one draft of a bill (header lines, a blank line, sections
separated by blank lines; `--draft` omitted is the introduced draft, labelled `Introduced`), so
`fetch --out BILL.txt` then `run BILL.txt` works by hand. It does not reimplement Legislative-Research-Tool's
(LRT) parser: it runs `fiscal_notes/_lrt_fetch.py` under LRT's own interpreter
(`$FISCAL_NOTES_LRT_ROOT/.venv/bin/python`, default `~/repos/Legislative-Research-Tool`, with
`PYTHONPATH` set to that checkout), which uses `testimony.drafttext.parse` and LRT's paced, cached
client. The URL is built directly, `https://data.capitol.hawaii.gov/sessions/session<year>/bills/<BILL>_<DRAFT>_.HTM`
(introduced: `<BILL>_.HTM`), not from LegiScan's list, which can lag or lack a draft. `data.capitol`,
never `www`, which refuses scripts. A bill carried over the biennium can keep its files in the first
(odd) year's directory: when an even year's URL is a 404 the previous year is tried, and the page must
name the bill or it is refused. The helper's cache entries are `fiscal-notes-draft-<dir year>-<file>`
in LRT's `data/cache/`, so they cannot collide with LRT's own (which are keyed by LegiScan's session).
Not found in either directory, LRT missing, or a page with no sections is an error whose text is what the hub shows.

`hub` is the staff hub client, meant to be run by hand or by a scheduler on a staff Mac (scheduling is
left to the owner: nothing here creates a job, and there is no daemon loop). One run reads the queue
once, oldest request first, and for each: posts `running`, fetches the draft, translates, scores a
`full` or `partial` verdict, renders the note, posts `ready` (the contract's `Result`) or `failed` (the
draft could not be fetched, the translation is `invalid` (its problems, first 2,000 characters), the
translator could not run, or scoring raised). A 409 on `running` means the request was withdrawn
meanwhile: it is skipped. One request failing never stops the next; a hub that cannot be reached, or
that refuses the token, does. Exit 0 when the queue was processed (including requests reported
`failed`), 2 when the hub could not be used. `--dry-run` does everything except the POSTs and prints what
it would post (verdict, headline, counts, sizes); `--limit N` takes the N oldest.

Each request's files are kept in `runs/fiscal_notes/<year>/<name>/` (`CF_RUNS_DIR` or `--work-dir` moves
the root; `runs/` is gitignored): `<name>.txt`, `.spec.yaml`, `.translation.json`, `.score.json`,
`.note.md`, and `posted.json`, the last body sent, so a person can inspect what the hub received.

Credentials, the Cloudflare Access service token, looked up in this order and never printed or logged:
the environment (`CF_ACCESS_CLIENT_ID`, `CF_ACCESS_CLIENT_SECRET`); `~/.config/fiscal-notes/hub.env`
(`KEY=value` lines), only if it exists and is `chmod 600` (otherwise the run stops); the macOS Keychain
items `apps-script:CF_ACCESS_CLIENT_ID` and `apps-script:CF_ACCESS_CLIENT_SECRET`. The default hub is
production; `--hub` points at another. Access answers a bad token with its sign-in page and status 200,
so any non-JSON answer is reported as a refused token.

The contract with the hub (the hub side is built to the same text):

- `GET /api/events-sync/fiscal-notes` returns `{"requests": [{id, bill, year, draft, by, at}]}`, every
  queued request, oldest first. `draft` is `""` for the introduced draft.
- `POST` the same route with `{"id", "status": "running"}`, or `{"id", "status": "ready", "result": Result}`,
  or `{"id", "status": "failed", "detail": "<= 2,000 chars"}`. Answers: 200, 400 bad body, 404 unknown id,
  409 not in an allowed state.
- `Result` is `verdict` (`full`, `partial`, `out_of_scope`), `label`, `markdown` (the note, at most 100,000
  characters; longer is cut with a visible marker line), `headline` (`five_year_mid`, `five_year_low`,
  `five_year_high` in $ millions, positive raises revenue, from the score's five-year totals with
  credits; `first_year`, `last_year`; null for `out_of_scope`), `counts` (`scored`: modeled with an amount
  and exact; `approximate`; `not_scored`: not modeled or the amount is blank), `tool` (`commit`, `model`,
  `bill_sha256`), `score` (the score JSON, null for `out_of_scope`) and `translation` (the translation
  JSON), each at most 400,000 serialized characters. A score over the cap loses `revenue_rows` first
  (`revenue_rows_dropped: true` is added inside it); still over, or a translation over, fails the request.

## Asking about bill language: `ask`

Paste a section of a bill, an amendment or a plain description, and get a scored plan.

```
python -m fiscal_notes ask TEXT_FILE          (or - for stdin)
python -m fiscal_notes ask --bill HB476 --draft SD1 [--year 2026]
python -m fiscal_notes confirm NAME.reading.json [--raise X | --set V] [--every-year] [--out DIR]
python -m fiscal_notes ask-eval [--record] [--repeat 3] [--case NAME ...]
```

`ask` also takes `--raise`, `--set`, `--every-year`, `--first-year Y`, `--name`, `--yes`, `--out`, `--model` and
`--population`. Files go to `runs/fiscal_notes/ask/<name>/`; `confirm` writes beside the reading unless given `--out`.

**Nothing is scored until a person says yes.** The text is read twice. `ask` shows what each change says, what
the model will do, current law beside it, what was assumed, what is not modeled and what is still open. At a
terminal it asks `Score this?`. Otherwise it saves the reading and prints the `confirm` command, which does not
call the model again. If the two readings give different plans, or either fails the checks, nothing is scored
and there is no override (exit 3 for a disagreement, 1 for a failed check).

**Two paths.** A whole bill (with the `BILL:` header a fetched draft has), and any text that restates the bracket
tables, goes to the whole-bill translator above. Pasted language goes to `edits.py`: the model names changes ("add 1
point to the top bracket") using only figures the text states, and code applies them to current law. A whole bill
the translator finds nothing in, or leaves a blank in, is read by `edits.py` too, unless it restates the tables.

**Blanks.** If the text leaves one rate or percent blank, `--raise X` solves it for $X million a year over current
law (MID, after behavioral response, credits included; the worst year with `--every-year`), and `--set V` just
fills it. For the EITC, which costs money, `--raise -40` means a cost of at most $40 million a year. A filled
figure is marked as ours, not the bill's, in the reading, the note and the spec. Two blanks, or a blank in
a bill that restates the tables, are not solved. To solve for a figure when nothing is blank, use `analyses/solve_policy.py`.

**Output.** The note, the spec file, the score JSON, a report (`<name>.report.html` and `.report.pdf`) and a
simulator link with the plan loaded. The plan sits after `#` in the link, so opening it does not send the plan to a
server.

**Years that miss.** A figure solved to a yearly average is also solved for every year when some year falls short.
The console, the note's bottom line and the report name the years and the every-year figure (or say that none does),
and `ask` prints the `confirm ... --every-year` command that scores it, into `every_year/`. With no goal, they say so
when the five-year total and some year have opposite signs.

**The report** (`report.py`) is one self-contained page with no script: key numbers, what changes, charts of
revenue, credits and who pays, how many stress cases reach the goal (`search.stress`, about five seconds; cases, not
a probability), the full tables and caveats. It is a draft, not reviewed. `--title "Working families package"` sets
its heading (otherwise the label; never a file name). `--no-stress` leaves the stress cases out. `--no-pdf` writes
the HTML only. The PDF is printed by a local headless Chrome with its own empty profile (`CHROME_BIN`, Google Chrome,
Playwright's headless shell, then `chromium`/`google-chrome`); without one, a line says so and the HTML is kept. The
page asks Google Fonts for Manrope and Poppins and falls back to Arial.

**What the checks do not catch.** A person still has to read the reading. The checks confirm that quotes and
figures are in the text, and that added points go the way the quote says. They do not show that a change covers the
right years or is the whole proposal. Wording that may end a change ("until", "shall be repealed on") is only pointed
out, because a plan has no end date.

`tests/fiscal_notes/ask_cases.yaml` holds the test cases, answered by hand. `ask-eval` runs the real model over
them; the count that must be zero is WRONG WITHOUT WARNING. Re-record with `ask-eval --record` after any change
to `prompt_edits.md`.

### Keeping reports current

A report is made from a saved reading plus the model, so a change to the model makes old reports wrong with
nothing on the page to show it. The pages can be thrown away. What is kept is the reading, the settings
(`<name>.run.json`, written beside each complete report) and the score.

```
python -m fiscal_notes refresh --check                which reports are out of date, and why; writes nothing
python -m fiscal_notes refresh [PATH ...]             score them again with the saved settings
python -m fiscal_notes refresh --rebuild-model        run scripts/rerun_models.py first
```

`PATH` is a directory (searched all the way down) or a `.run.json` file; the default is `runs/fiscal_notes/ask`.
No language model is called: saying yes to `confirm` covers scoring the same reading again. `--no-pdf` removes
old PDFs without printing new ones.

**The population first.** `refresh` stops and writes nothing when the simulator population is behind the code, or
when that cannot be told. Rebuild it with `python scripts/rerun_models.py`. `ask` and `confirm` still score on a
stale population, and say so on the console, in the note and in the report. This check is cautious and partial:
any change to a source file that makes the numbers counts, even a comment, and a file git does not track is not
seen.

**What you get.** A table of each report's figures before and after, and what moved at the precision printed. An
`index.md` in the directory searched. A report that cannot be rebuilt (the reading changed, the goal is out of
reach, scoring failed) keeps its old figures, is headed "Out of date: do not quote" with the reason, in the note too, and has
its PDF printed again or removed. Its score file is left as it was. Reports made before run files
existed are listed for you to `confirm` again. The exit code is nonzero unless every report is current.

### Putting estimates on the staff hub

```
python -m fiscal_notes publish --dry-run              what would go, with sizes; posts nothing
python -m fiscal_notes publish [PATH ...]             send current reports to the hub
python -m fiscal_notes publish --restore DIR          bring readings and run files back from the hub
```

`PATH` works as it does for `refresh`. Nothing publishes by itself: run this when a report should be on the hub.
`--hub URL` picks another hub. The service token is the one the `hub` command uses (see "Fetching a draft, and
the staff hub client").

**What goes.** The reading, the run file, the score, the report page, the note, the simulator link and the bill
number when the text was a whole bill. A report the hub already holds unchanged is skipped. No folder or user
name of this computer is sent: a report that holds one is left out, and so is one too large for the hub.

**What does not.** A report that `refresh --check` calls out of date is not sent; run `refresh` first. A report
that the last `refresh` could not rebuild is marked out of date on the hub, with the reason, if the hub has it.
Two reports made from the same reading with the same settings are one record, so only the first is sent. The exit
code is 1 when a report was not sent, and 2 when the hub could not be used. People approve an estimate on the hub;
nothing here can.

**A lost `runs/` folder.** `--restore DIR` writes each estimate's reading and run file under `DIR/<name>/` (under
`DIR/<name>/<id>/` when one name has several settings) and never writes over a file. Then run `refresh DIR` to
rebuild the pages. A report scored on a population of its own is rebuilt on the default one.

### Putting an approved estimate on the public site

```
python -m fiscal_notes publish --public PATH --preview DIR   read it first: the site, with this page, built in DIR
python -m fiscal_notes publish --public PATH                 open a pull request that adds or updates the page
python -m fiscal_notes publish --public PATH --dry-run       everything but the push; says what would go
python -m fiscal_notes publish --public                      update the pages already published
```

A person writes `<name>.public.json` beside the run file (run the command once and it writes an empty one):
`slug` (3 to 60 of a-z, 0-9 and -), `title`, `topic` (the small heading, such as "Capital gains"), `intro` (one or
two sentences on what the plan is and whose it is) and, if wanted, `card` (the front page's sentence). `--preview`
needs no hub and no approval, only a complete report; its page says "Preview, not published".

**The gate.** A report goes only when `refresh --check` finds nothing, it was scored on committed code, the staff
hub shows a person's approval of exactly these files, and `<name>.parts.json` (written by `confirm` and
`refresh`) reproduces the report page. Otherwise run `refresh`, `publish`, and have it approved.

**What becomes public** is `site/data/<slug>/plan.json`, built field by field (`fiscal_notes/public.py`), and two
CSVs from it. Never the source text or quotes from it, the open questions, who approved, file names, or the
language model's name. `scripts/build_site.py` makes a page from every such file (`scripts/plan_page.py`).

The pull request comes from a temporary worktree of `origin/main`, on branch `public-<slug>`, after that tree's
build and `tests/site` pass. A person merges it: **this command never merges**. With no `PATH`, each published plan
is matched to a local report: a new approval opens an update, a withdrawn one opens a pull request that only marks
the page "under review" (the figures stay), and an approval given again clears the mark.

## State taxes: general excise, transient accommodations, excises

A second path for bills that change the general excise tax, the transient accommodations tax, the
cigarette, fuel and liquor taxes or the rental vehicle surcharge (`state_taxes.py`,
`prompt_state_taxes.md`). Same pipeline, another model: the spec is scored through `state_revenue`
(`STATE_REVENUE_SCOPE.md`), not the tax-unit simulator, so it needs no population file.

```
python -m fiscal_notes state-run BILL.txt [--out DIR] [--model sonnet]
python -m fiscal_notes state-score NAME.state_spec.yaml [--translation FILE] [--out DIR]
python -m fiscal_notes state-eval [--record] [--model sonnet]
```

`state-run` writes `<name>.state_spec.yaml`, `<name>.state_translation.json`,
`<name>.state_score.json` and `<name>.state_note.md`. On the command line the path is the caller's
choice; the hub client routes (next section).

### Routing in the hub client

`python -m fiscal_notes hub` reads every bill with the income tax path, as before, and also with the
state-tax path when the bill AMENDS a chapter that path models (237 general excise, 237D transient
accommodations, 243 fuel, 244D liquor, 245 tobacco, 251 rental vehicles; `routing.mentions_state_taxes`).
A mention is not enough: income tax bills cite "general excise tax license number" without changing
the tax, and none of the income tax fixtures trips the gate. `--no-state-taxes` turns routing off.

| Income tax path | State-tax path | Posted |
|---|---|---|
| scored | not run, or nothing to score | the income tax note, as before |
| nothing to score, or invalid | scored | the state-tax note |
| scored | scored | one combined note: a combined bottom line, then each part in full |
| nothing / invalid | nothing / fails | what the income tax path alone decides |

The wire contract is unchanged: no field is added. For a state-tax note the headline's years are
fiscal years and `five_year_low` is the total under the largest sourced response of each component that has one
(the transient accommodations tax, cigarettes, gasoline), else the static figure. For a combined note the headlines are
added, the year labels are the income tax path's, the provision list is merged (each provision
tagged `path`), and the state-tax score sits under `score.state_taxes`. A failure on the state-tax
path never fails the request: the income tax result is posted and the reason is left in
`<name>.state_path.txt` in the work directory.

The spec (every key optional; `validate_spec` is the schema):

| Key | Meaning |
|---|---|
| `effective` | first day the provisions apply, `YYYY-MM-DD`, or null |
| `general_excise.exempt` | consumer categories exempted: `groceries`, `restaurants`, `apparel`, `medical_services` |
| `general_excise.rates` | `{activity: percent}` for DOTAX's activities (`retailing`, `services`, `contracting`, ...) |
| `general_excise.repeal_exemptions` | Schedule GE exemption codes repealed in full (`"130"` nonprofits, ...) |
| `transient_accommodations.rate_change_points` or `.rate` | points added to the rate in force, or the new rate |
| `cigarettes.cents_per_cigarette` | tax per cigarette |
| `fuel.cents_per_gallon`, `fuel.dollars_per_barrel` | state fuel tax by fuel; the barrel tax |
| `liquor.dollars_per_gallon` | `spirits`, `wine`, `beer` |
| `rental_vehicle.dollars_per_day` | the surcharge |

Checks, as on the income tax path: the spec validates; every quote is verbatim in the bill; every
figure in the spec appears in the bill's in-force text, as digits or as the statute spells it ("one
percentage point", "four and one-half per cent"); every spec key is claimed by a modeled provision.
The verdict is derived from those, never taken from the model.

Scoring: five fiscal years from the one holding `effective`, the first prorated by days. A date
that is absent or already past is replaced by the start of the baseline's second fiscal year, and
the note says so. Static, one tax at a time, state revenue with the county surcharge beside it.

Fixtures are six 2026 bills in `tests/fiscal_notes/bills_state/` with recorded answers in
`responses_state/`; expectations in `state_expectations.py`. Re-record with `state-eval --record`
after any change to `prompt_state_taxes.md`.
