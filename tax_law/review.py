"""The records as a page a person can check against the statutes: each value, the words it rests on, and a link.

    python -m tax_law review -o sheet.html

The checks in ``corpus`` and ``model_check`` cannot tell a wrong year, a missed act or a misread sentence. A person can.
"""
from __future__ import annotations

import html
from functools import cache

from tax_law import words
from tax_law.corpus import FIRST_TAX_YEAR, LATEST_SESSION, TEXT, Record, load

GROUPS = {"income_tax.": "Income tax", "conformity.": "Income tax", "credits.": "Income tax credits",
          "general_excise.": "General excise and use taxes", "use_tax.": "General excise and use taxes",
          "transient_accommodations.": "Hotel tax", "fuel.": "Fuel taxes", "liquor.": "Liquor tax",
          "tobacco.": "Tobacco tax", "rental_vehicle.": "Rental vehicle surcharge"}
USE = {"scored": "Used in estimates", "approximate": "Used in estimates, roughly", "not_modeled": "On record only"}
_CSS = """
body{font:15px/1.5 -apple-system,"Segoe UI",sans-serif;color:#1d2529;max-width:58rem;margin:2rem auto;padding:0 1.25rem}
h1{font-size:1.5rem;margin:0 0 .5rem}h2{font-size:1.15rem;margin:2.25rem 0 .25rem;border-bottom:2px solid #1d2529}
.r{display:grid;grid-template-columns:1.6rem 1fr;gap:.25rem .6rem;padding:.8rem 0;border-bottom:1px solid #d5dadd;break-inside:avoid}
.r input{width:1.1rem;height:1.1rem;margin:.2rem 0 0}.v{font-weight:600}.m,.n{color:#55626a;font-size:.875rem}
blockquote{margin:.35rem 0;padding-left:.7rem;border-left:3px solid #b9c3c8;font-size:.9rem}
a{color:#0b5c8a}table{border-collapse:collapse;font-size:.85rem;margin:.35rem 0}td,th{padding:.1rem .8rem .1rem 0;text-align:right}
@media print{body{margin:0;max-width:none;font-size:11pt}a{color:inherit}}
"""


@cache
def link(source: str) -> str:
    """The web address in a stored text's header."""
    head = (TEXT / source).read_text(encoding="utf-8").split("\n\n", 1)[0]
    return next(line.removeprefix("URL: ") for line in head.splitlines() if line.startswith("URL: "))


def in_force() -> list[tuple[Record, int, int | None]]:
    """(record, first year, last year) for each run of years in which a record is the law as it now stands. ``None``: no end.
    A value that a later act replaced before it applied is left out."""
    corpus = load()
    end = max(max(r.first_year, r.last_year or 0) for r in corpus.records) + 1
    runs: list[tuple[Record, int, int | None]] = []
    for rid in words.LABELS:
        for year in range(FIRST_TAX_YEAR, end + 1):
            r = corpus.at(year).records.get(rid)
            if r is None:
                continue
            if runs and runs[-1][0] is r and runs[-1][2] == year - 1:
                runs[-1] = (r, runs[-1][1], year)
            else:
                runs.append((r, year, year))
    return [(r, a, None if b == end else b) for r, a, b in runs]


def _years(r: Record, first: int, last: int | None) -> str:
    kind = "Tax year" if r.id.startswith(("income_tax.", "credits.", "conformity.")) else "Calendar year"
    start = f"{first} or before" if first == FIRST_TAX_YEAR else str(first)
    if last is None:
        return f"{kind}s from {start}, with no end set"
    return f"{kind} {start}" if first == last else f"{kind}s {start} to {last}"


def _brackets(value: dict) -> str:
    names = [words.STATUS_WORDS[s].capitalize() for s in value]
    rows = "".join("<tr>" + "".join(f"<td>over ${floor:,.0f}</td><td>{rate:g}%</td>" for floor, rate in row) + "</tr>"
                   for row in zip(*value.values(), strict=True))
    return "<table><tr>" + "".join(f'<th colspan="2">{n}</th>' for n in names) + f"</tr>{rows}</table>"


def _one(r: Record, first: int, last: int | None) -> str:
    e = html.escape
    value = _brackets(r.value) if r.table else f'<div class="v">{e(words.value(r.id, r.value))}</div>'
    sources = [(q["source"], q["quote"]) for q in r.evidence] or [(r.table["source"], "The rate table in the act.")]
    quotes = "".join(f'<blockquote>{e(q)} <a href="{e(link(s))}">{e(s.split("/")[1].removesuffix(".txt").replace("_", " "))}</a>'
                     "</blockquote>" for s, q in sources)
    note = f'<div class="n">{e(r.note)}</div>' if r.note else ""
    return (f'<div class="r"><input type="checkbox" aria-label="checked"><div><div>{e(words.LABELS[r.id])}</div>{value}'
            f'<div class="m">{_years(r, first, last)} &middot; {e(words.cite(r))} &middot; {USE[r.model]}</div>{quotes}{note}</div></div>')


def page() -> str:
    rows = in_force()
    parts = []
    for title in dict.fromkeys(GROUPS.values()):
        mine = [x for x in rows if GROUPS[x[0].id.split(".")[0] + "."] == title]
        mine.sort(key=lambda x: x[0].model == "not_modeled")                  # those the estimates use come first
        parts.append(f"<h2>{title} ({len(mine)})</h2>" + "".join(_one(*x) for x in mine))
    used = sum(r.model != "not_modeled" for r, _, _ in rows)
    return (f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
            f"<title>Tax law records to check</title><style>{_CSS}</style><h1>Tax law records to check</h1>"
            f"<p>{len(rows)} entries of Hawai\u02bbi tax law as it stands after the {LATEST_SESSION} session. {used} are used in estimates and come "
            "first in each section. For each, check three things: the value is what the quoted words say, the years are right, "
            "and no later act changed it. A computer has already checked that each quote is in the source text and states "
            "the number.</p><p>Text in [brackets] in an act is what the act repeals. Statute links go to the current code, "
            "which does not have the 2026 acts yet.</p>" + "".join(parts) + "</html>\n")
