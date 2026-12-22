"""Look the law up in plain words: ``python -m tax_law find "solar credit" --year 2028``.

Two kinds of answer, never mixed. "On record" is a figure read from the statute, checked against its words, for the tax
year asked. "Statute text" is a section that holds the words, as codified after the 2025 session, with the 2026 acts
that changed it named. The words are matched, not their meaning, so that an answer is the law for a year or nothing.
"""
from __future__ import annotations

import functools
import re
import sqlite3

from tax_law import code
from tax_law.corpus import LATEST_SESSION, TEXT, Record, load
from tax_law.words import LABELS, STATUS_WORDS, cite, value

#: What people say -> the statute's or the records' words. Applied to the question, longest first.
SAYINGS = {
    "earned income credit": "earned income tax credit", "eitc": "earned income tax credit", "eic": "earned income tax credit",
    "get": "general excise", "sales tax": "general excise", "excise tax": "general excise", "tat": "transient accommodations hotel",
    "hotel tax": "transient accommodations hotel", "room tax": "transient accommodations hotel", "lodging": "transient accommodations hotel",
    "short-term rental": "transient accommodations hotel", "short term rental": "transient accommodations hotel",
    "vacation rental": "transient accommodations hotel", "airbnb": "transient accommodations hotel",
    "gas tax": "fuel tax gasoline", "gas": "fuel gasoline", "gasoline": "fuel gasoline", "barrel tax": "environmental response barrel",
    "carbon tax": "environmental response", "solar": "solar renewable energy", "wind": "wind renewable energy", "photovoltaic": "solar renewable energy",
    "vape": "electronic smoking", "vaping": "electronic smoking", "e-cigarettes": "electronic smoking", "e-cigarette": "electronic smoking",
    "alcohol": "liquor", "booze": "liquor", "rental car": "rental vehicle", "rental cars": "rental vehicle", "car rental": "rental vehicle",
    "childcare": "dependent care", "child care": "dependent care", "child and dependent care": "dependent care", "cdcc": "dependent care",
    "food credit": "food/excise credit", "food tax credit": "food/excise credit", "grocery credit": "food/excise credit",
    "groceries": "food", "tax rates": "brackets", "tax rate": "rate", "top rate": "brackets", "income tax rate": "income tax brackets",
    "movie": "film", "movies": "film", "motion picture": "film", "capital gain": "capital gains", "cap gains": "capital gains",
    "elderly": "65", "seniors": "65", "senior": "65", "blind": "blind disabled", "disabled": "disabled", "disability": "disabled",
    "farm": "agricultural", "estate tax": "estate transfer tax", "inheritance": "estate transfer tax", "death tax": "estate transfer tax",
    "beer": "beer liquor", "wine": "wine liquor", "smoking": "tobacco cigarette", "rent credit": "renters credit",
    "pass-through": "pass-through entity", "pte": "pass-through entity", "irc conformity": "federal tax code followed",
    "conformity": "federal tax code followed conformance", "car seat": "child car seat", "real estate transfer": "conveyance",
    "corporate income tax": "corporations", "corporate": "corporations", "nonprofit": "charitable religious exempt organized",
    "nonprofits": "charitable religious exempt organized", "late": "failure noncompliance", "penalty": "penalty additions", "penalties": "penalty additions", "pension": "pension retirement", "pensions": "pension retirement",
    "snap": "food stamp coupons", "food stamps": "food stamp coupons", "owner-occupant": "homeowner exemption", "monthly": "month",
    "surcharge on get": "county surcharge general excise",
}
#: Things people ask that neither the records nor the code answer.
OUTSIDE = {
    r"federal|irs|internal revenue|form 1040|child tax credit|ctc\b": "Federal law is not held here, only the date of the Internal Revenue Code Hawaii follows.",
    r"property tax|real property tax": "Property tax is set by each county's ordinances, which are not held here.",
    r"announcement|\btir\b|information release|guidance|administrative rule": "Tax department guidance and administrative rules are not held here.",
    r"court|ruling|lawsuit|struck down|enjoin": "Court rulings are not held here, apart from a note on a record that has one.",
    r"unemployment insurance|unemployment tax": "The unemployment tax (chapter 383) is not held here.",
    r"minimum wage|temporary disability": "This holds tax law only.",
}
_STOP = set(["a", "an", "and", "any", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from", "get", "how", "i", "if", "in", "is", "it", "law", "many", "much", "my", "of", "on", "or", "our", "pay", "state", "tax", "taxes", "taxed", "that", "the", "there", "this", "to", "under", "up", "was", "we", "what", "when", "which", "who", "will", "with", "year", "years", "hawaii", "hawaiian", "still", "subject", "sold", "purchase", "purchases", "available", "apply", "applies"])

#: Words too common in tax law to show, alone, that a provision is the one asked about.
_COMMON = {"rate", "percent", "credit", "exemption", "deduction", "income", "dollar", "million", "highest", "most", "limit", "cap", "refundable",
           "statewide", "home", "good", "year", "month", "day", "per", "counted", "amount", "cost", "single", "joint", "other", "use", "county"}


def _stem(w: str) -> str:
    for end in ("ies", "es", "s"):
        if w.endswith(end) and len(w) > len(end) + 2 and not w.endswith("ss"):
            return w[:-len(end)] + ("y" if end == "ies" else "e" if end == "es" and w[-3] in "tdkmnrlv" else "")
    return w


def _tokens(text: str) -> list[str]:
    text = text.lower().replace("\u02bb", "").replace("\u2018", "").replace("'", "")
    return [_stem(w) for w in re.findall(r"[a-z0-9]+", text)]


def _question(text: str) -> list[str]:
    """The words that count, in the statute's terms."""
    said = " " + re.sub(r"[?,.;:!\"()]", " ", text.lower()) + " "
    out = ""
    for phrase in sorted(SAYINGS, key=len, reverse=True):
        # "get" is the tax only in capitals or beside a word that makes it one; the verb is common
        pattern = rf"(?<= ){re.escape(phrase)}(?= )"
        if phrase == "get" and not re.search(r"\bGET\b", text):
            continue
        if re.search(pattern, said):
            said, out = re.sub(pattern, " ", said), f"{out} {SAYINGS[phrase]}"
    stop = {_stem(w) for w in _STOP}
    return [w for w in dict.fromkeys(_tokens(out + said)) if w not in stop and (w == "65" or not w.isdigit())]


@functools.cache
def _record_words() -> dict[str, tuple[set[str], set[str]]]:
    """{provision: (words of its name, words of its notes, section heading and value)}."""
    out = {}
    for rid, label in LABELS.items():
        mine = [r for r in load().records if r.id == rid]
        rest = [r.note + " " + value(rid, r.value) for r in mine]
        for r in mine:
            if (s := code.sections().get(code.base(r.section))) is not None:
                rest.append(s.heading)
        out[rid] = (set(_tokens(label + " " + re.sub(r"[._]", " ", rid))), set(_tokens(" ".join(rest))))
    return out


def provisions(question: str) -> list[str]:
    """Provisions on record that the question is about, best first."""
    words = _question(question)
    if sections := {code.base(m) for m in re.findall(r"\b\d+[A-Z]?-\d+(?:\.\d+)?", question)}:
        return [rid for rid in LABELS if any(code.base(p) in sections for r in load().records if r.id == rid
                                             for p in r.section.split(", "))]
    index = _record_words()
    # a word is worth more the fewer provisions it names
    worth = {w: 1 / (1 + sum(w in a for a, _ in index.values())) for w in words}
    score = {rid: sum(worth[w] * (3 if w in name else 1 if w in rest else 0) for w in words) for rid, (name, rest) in index.items()}
    best = max(score.values(), default=0)
    telling = [w for w in words if w not in _COMMON]
    hits = {rid: s for rid, s in score.items() if s and s >= 0.6 * best and any(w in index[rid][0] for w in telling)}
    return sorted(hits, key=lambda rid: -hits[rid])[:5]


@functools.cache
def _index() -> sqlite3.Connection:
    db = sqlite3.connect(":memory:")
    db.execute("CREATE VIRTUAL TABLE s USING fts5(number UNINDEXED, chapter, heading, body, tokenize = 'porter unicode61')")
    db.executemany("INSERT INTO s VALUES (?, ?, ?, ?)", ((s.number, code.CHAPTERS[s.chapter], s.heading, s.text + " " + " ".join(a.text for a in code.amended_by(s.number)))
                                                      for s in code.sections().values() if s.status == "in force"))
    return db


@functools.cache
def _section_words() -> dict[str, tuple[set[str], set[str]]]:
    """{section: (words of its chapter and heading, words of its text)}."""
    return {s.number: (set(_tokens(f"{code.CHAPTERS[s.chapter]} {s.heading}")), set(_tokens(s.text))) for s in code.sections().values()}


def statutes(question: str, limit: int = 5) -> list[tuple[code.Section, str]]:
    """``(section, the words found)`` for sections in force that hold the question's words, best first."""
    if named := [code.base(m) for m in re.findall(r"\b\d+[A-Z]?-\d+(?:\.\d+)?", question)]:
        return [(code.sections()[n], "") for n in named if n in code.sections()][:limit]
    words = _question(question)
    if not words:
        return []
    out = {}
    for rid in provisions(question)[:2]:                       # the sections the answer on record comes from
        for r in load().at(LATEST_SESSION + 1).records.values():
            out |= {n: "" for p in r.section.split(", ") if r.id == rid and (n := code.base(p)) in code.sections()}
    telling = {w for w in words if w not in _COMMON}

    def held(number: str, wanted: set[str]) -> int:
        name, body = _section_words()[number]
        return sum(2 if w in name else w in body for w in wanted)

    rows = _index().execute("SELECT number, snippet(s, 3, '', '', ' ... ', 30) FROM s WHERE s MATCH ? ORDER BY bm25(s, 0, 4, 8, 1)",
                            (" OR ".join(f'"{w}"' for w in words),)).fetchall()
    # most of the words that tell one subject from another, then of all of them, then the closest match (the sort is stable)
    rows.sort(key=lambda row: (-held(row[0], telling), -held(row[0], set(words))))
    for n, text in rows[:limit]:
        out[n] = " ".join(text.split())
    return [(code.sections()[n], text) for n, text in list(out.items())[:limit]]


def outside(question: str) -> list[str]:
    return [note for pattern, note in OUTSIDE.items() if re.search(pattern, question.lower())]


def runs(rid: str, first: int, last: int, as_of: int = LATEST_SESSION) -> list[tuple[int, int, Record | None]]:
    """The provision's records over these tax years, consecutive years with the same record joined."""
    out: list[tuple[int, int, Record | None]] = []
    for year in range(first, last + 1):
        r = load().at(year, as_of).records.get(rid)
        if out and out[-1][2] is r:
            out[-1] = (out[-1][0], year, r)
        else:
            out.append((year, year, r))
    return out


@functools.cache
def link(source: str) -> str:
    """The web address in a stored text's header."""
    head = (TEXT / source).read_text(encoding="utf-8").split("\n\n", 1)[0]
    return next(line.removeprefix("URL: ") for line in head.splitlines() if line.startswith("URL: "))


#: Years an answer looks ahead for changes: every end or step now in law falls inside it.
HORIZON = 2032
USE = {"scored": "the model scores it", "approximate": "the model scores it roughly", "not_modeled": "on record only: the model does not score it"}


def said(rid: str, year: int, r: Record | None) -> str:
    """The value in words. No record for a year is not the same as no law: only a record's own end says that."""
    if r is None and not any(x.id == rid and x.first_year < year for x in load().records):
        return "no record for these years"
    if r is None or r.value is None:
        return "not in law"
    if rid == "income_tax.brackets":
        return "; ".join(f"{STATUS_WORDS[s]}: " + ", ".join(f"{rate:g}% over ${floor:,}" for floor, rate in rows) for s, rows in r.value.items())
    return value(rid, r.value)


def _provision(rid: str, year: int, as_of: int) -> str:
    now, *later = runs(rid, year, max(HORIZON, year), as_of)
    r = now[2]
    out = [f"* {LABELS[rid]} ({rid})", f"  {year}: {said(rid, year, r)}"]
    if r:
        out.append(f"  {cite(r)}; {USE[r.model]}")
        sources = [(e["source"], f'"{e["quote"]}" ') for e in r.evidence] or [(r.table["source"], "")] if r.evidence or r.table else []
        out += [f"  source: {quote}{link(s)}" for s, quote in sources[:2]]
        if r.note:
            out.append(f"  note: {r.note}")
    out += [f"  FROM {a}: {said(rid, a, x)}" + (f" ({cite(x)})" if x else "") for a, _, x in later]
    if not later:
        out.append(f"  no change in law through {max(HORIZON, year)}")
    return "\n".join(out)


def answer(question: str, year: int, as_of: int = LATEST_SESSION, limit: int = 5) -> str:
    """Everything the corpus holds on a question, for one tax year."""
    ids, found = provisions(question), statutes(question, limit)
    out = [f"## On record, tax year {year}, law as it stood after the {as_of} session"]
    out += [_provision(rid, year, as_of) for rid in ids] or ["Nothing on record. Any figure below is the statute's own words, not a checked record."]
    out.append("\n## Statute text (acts through 2025; not checked against later acts by a person)")
    for s, words in found:
        out.append(f"* HRS §{s.number} {s.heading}  {s.url}")
        if words:
            out.append(f"  {words}")
        out += [f"  CHANGED SINCE by {a.name}: read `text {s.number}`" for a in code.amended_by(s.number)[:1]]
        if held := [rid for rid in LABELS if rid not in ids and any(s.number in map(code.base, r.section.split(", ")) for r in load().records if r.id == rid)]:
            out.append(f"  on record from this section: {', '.join(held)}")
    if not found:
        out.append("No section holds these words.")
    if notes := outside(question):
        out += ["\n## Not held here", *(f"* {n}" for n in notes)]
    return "\n".join(out)


def section_text(number: str, word: str | None = None) -> str:
    """A section in full, then the parts of later acts that change it. ``word`` keeps only the paragraphs that hold it."""
    s = code.section(number)
    acts, adds = code.amended_by(s.number), [a for a in code.amendments() if s.chapter in a.adds]

    def keep(text: str) -> str:
        paragraphs = text.split("\n")
        kept = [p for p in paragraphs if word.lower() in p.lower()] if word else paragraphs
        return "\n".join(kept) or f"(no paragraph holds {word!r})"

    out = [f"HRS §{s.number} {s.heading} [{s.status}]  {s.url}", "As codified, with acts through 2025."]
    if acts:
        out.append(f"CHANGED SINCE by {', '.join(dict.fromkeys(a.name for a in acts))}: the acts' words follow the section and replace what they amend.")
    out += [f"{a.name} also adds a new section to chapter {s.chapter}: {a.text[:160]}..." for a in adds]
    out += ["", keep(s.text)]
    for a in acts:
        out += ["", f"--- {a.name}. {a.effective}  {a.url}", "[Bracketed] matter is repealed.", keep(a.text)]
    return "\n".join(out)
