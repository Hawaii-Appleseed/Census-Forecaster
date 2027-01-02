"""County property tax: the four counties' ordinances, their yearly rates, and the figures people ask for most.

A tax year is named by the calendar year it starts in, as the counties do: 2026 is July 1, 2026 to June 30, 2027. Each
council sets rates every June for one year, so a later year has none: the answer says so and never carries a rate forward.
"""
from __future__ import annotations

import dataclasses
import re
from functools import cache

import yaml

from tax_law import code, find
from tax_law.corpus import HERE, TEXT, LawError, _stated, source_text, squash
from tax_law.search import Index

FOLDER = TEXT / "county"
COUNTIES = {"honolulu": "Honolulu", "maui": "Maui", "kauai": "Kauaʻi", "hawaii": "Hawaiʻi County"}
CITE = {"honolulu": "ROH", "maui": "MCC", "kauai": "KCC", "hawaii": "HCC"}
_PLACES = {"honolulu": r"honolulu|oahu", "maui": r"maui|molokai|lanai\b", "kauai": r"kauai|niihau",
           "hawaii": r"hawaii county|county of hawaii|big island|hawaii island|island of hawaii|\bhilo\b|\bkona\b"}
#: What makes a question one about property tax. "Home" and "owner-occupant" alone do not: the conveyance tax has both.
_ABOUT = re.compile(r"propert(?:y|ies) tax|real property (?:tax|assess)|residential a\b|home ?owners?'? exemption|home exemption|circuit breaker|assessment cap|"
                    r"assessed value|tvr-strh|\b(?:roh|mcc|kcc|hcc)\b|minimum tax|property assessment")
SECTION = re.compile(r"(?<![\w.-])(8-\d{1,2}\.\d+|3\.48\.\d{3}|5A-\d+A?\.\d+|19-\d+(?:\.\d+)?)(?![\w-])", re.I)


@dataclasses.dataclass(frozen=True)
class Fact:
    """One figure the ordinances state, for the tax years it holds."""

    id: str
    label: str
    section: str
    first_year: int
    says: str
    evidence: tuple[dict, ...]
    last_year: int | None = None
    note: str = ""

    @property
    def county(self) -> str:
        return self.id.split(".")[0]


@dataclasses.dataclass(frozen=True)
class Rate:
    county: str
    label: str                                     # the class, and its tier where it has them
    dollars: float | None                          # per $1,000 of net taxable value; None: the report shows no rate


@cache
def facts() -> tuple[Fact, ...]:
    raw = yaml.safe_load((HERE / "property.yaml").read_text(encoding="utf-8"))
    return tuple(Fact(r["id"], r["label"], str(r["section"]), r["from"], r["says"], tuple(r["evidence"]), r.get("to"), r.get("note", "")) for r in raw)


def problems() -> list[str]:
    """Every fact against the text it cites; empty when all hold."""
    out, seen = [], set()
    for f in facts():
        where = f"{f.id} (tax year {f.first_year})"
        if (f.id, f.first_year) in seen:
            out.append(f"{where}: given twice")
        seen.add((f.id, f.first_year))
        quotes = [squash(e["quote"]) for e in f.evidence]
        out += [f"{where}: quote is not in {e['source']}: {q[:80]!r}" for e, q in zip(f.evidence, quotes, strict=True) if q not in source_text(e["source"])]
        for n in re.findall(r"\d[\d,]*(?:\.\d+)?", f.says):
            if not _stated(float(n.replace(",", "")), " ".join(quotes)):
                out.append(f"{where}: {n} is not in the quoted text")
        for n in re.findall(r"[\dA-Z]+[.-][\d.A]*\d", f.section):
            if n not in sections():
                out.append(f"{where}: no section {n}")
    return out


@cache
def sections() -> dict[str, code.Section]:
    """Every section of the four chapters. Their numbers do not overlap."""
    return {s.number: s for c in COUNTIES for s in code.read(FOLDER / f"{c}.txt")}


def county_of(number: str) -> str:
    return next(c for p, c in (("8-", "honolulu"), ("3.48", "maui"), ("5A-", "kauai"), ("19-", "hawaii")) if number.startswith(p))


def rate_years() -> list[int]:
    return sorted(int(p.stem.split("_")[1]) for p in FOLDER.glob("rates_*.txt"))


@cache
def rates(year: int) -> tuple[Rate, ...]:
    """The rates set for one tax year, from the yearly report on all four counties."""
    if year not in rate_years():
        raise LawError(f"no county rates held for tax year {year}; have {rate_years()}")
    text = (FOLDER / f"rates_{year}.txt").read_text(encoding="utf-8").split("\n\n", 1)[1]
    names = {"HONOLULU": "honolulu", "MAUI": "maui", "KAUAI": "kauai", "HAWAII": "hawaii"}
    out, county = [], None
    for line in text.splitlines():
        m = re.match(r"\s*(?:(HONOLULU|MAUI|KAUAI|HAWAII)\s+)?(\S.*?)\s{3,}(?:\$\s*)?(\d+\.\d\d|-)\s*$", line)
        if m:
            county = names[m[1]] if m[1] else county
            out.append(Rate(county, squash(m[2]), None if m[3] == "-" or float(m[3]) == 0 else float(m[3])))
    return tuple(out)


def _plain(question: str) -> str:
    return re.sub("[\u02bb\u2018\u2019'`]", "", question.lower()).replace("\u0101", "a").replace("\u014d", "o")


def about(question: str) -> bool:
    return bool(_ABOUT.search(_plain(question)) or SECTION.search(question))


def asked(question: str) -> list[str]:
    """The counties a question names, or all four."""
    said = _plain(question)
    named = [c for c, p in _PLACES.items() if re.search(p, said)] or list(dict.fromkeys(county_of(n.upper()) for n in SECTION.findall(question)))
    return named or list(COUNTIES)


def span(year: int) -> str:
    return f"July 1, {year} to June 30, {year + 1}"


def _rates(county: str, year: int) -> list[str]:
    have = [y for y in rate_years() if y <= year]
    if not have:
        return [f"  rates: not held before tax year {rate_years()[0]}"]
    shown = have[-1]
    out = []
    if shown != year:
        out.append(f"  rates for tax year {year}: NOT HELD. The council sets them each June for the year that starts July 1. Do not carry these forward:")
    out.append(f"  rates per $1,000 of net taxable value, tax year {shown} ({span(shown)}): "
               + "; ".join(f"{r.label} {'no rate' if r.dollars is None else f'${r.dollars:.2f}'}" for r in rates(shown) if r.county == county))
    return [*out, f"  source: {find.link(f'county/rates_{shown}.txt')}"]


def _facts(county: str, year: int) -> list[str]:
    out = []
    for rid in dict.fromkeys(f.id for f in facts() if f.county == county):
        mine = [f for f in facts() if f.id == rid]
        now = next((f for f in mine if f.first_year <= year and (f.last_year is None or year <= f.last_year)), None)
        later = [f for f in mine if f.first_year > year]
        if now:
            out.append(f"  {now.label}: {now.says} ({CITE[county]} §{now.section})" + (f". {now.note}" if now.note else ""))
        elif later:
            out.append(f"  {later[0].label}: not held for tax year {year}")
        else:
            out.append(f"  {mine[-1].label}: not held for tax year {year}; for {mine[-1].last_year} it was {mine[-1].says}")
        out += [f"    FROM tax year {f.first_year}: {f.says} ({CITE[county]} §{f.section})" + (f". {f.note}" if f.note else "") for f in later]
    return out


@cache
def _index(county: str) -> Index:
    return Index((n, s.heading, s.text) for n, s in sections().items() if county_of(n) == county and s.status == "in force")


#: Words that only say the question is about property tax, or where.
_SETTING = set(find._tokens("real property tax taxes county honolulu oahu maui molokai lanai kauai niihau hawaii big island hilo kona homeowner per"))


def answer(question: str, year: int, limit: int = 3) -> str:
    """What is held on county property tax for a question, or nothing when it is about something else."""
    if not about(question):
        return ""
    out = [f"## County property tax, tax year {year} ({span(year)})"]
    named = [n.upper() for n in SECTION.findall(question)]
    words = [w for w in find._question(question) if w not in _SETTING]
    for c in asked(question):
        out += [f"* {COUNTIES[c]}", *_rates(c, year), *_facts(c, year)]
        for n in [n for n in named if n in sections() and county_of(n) == c] or _index(c).ranked(words)[:limit]:
            s = sections()[n]
            out.append(f"  ordinance: {CITE[c]} §{n} {s.heading}  {s.url}")
            if words:
                out.append(f"    {find._snippet(s.text, words)}")
    out.append("The ordinances are as published online in January 2027. Some sections already show amendments that start with a later tax year: read the "
               "section's closing notes with `text`.")
    return "\n".join(out)


def section_text(number: str, word: str | None = None) -> str:
    s = sections()[number]
    c = county_of(number)
    kept = [p for p in s.text.split("\n") if not word or word.lower() in p.lower()]
    return "\n".join([f"{COUNTIES[c]}, {CITE[c]} §{number} {s.heading} [{s.status}]  {s.url}",
                      "As published online in January 2027; an unofficial copy. Check the closing notes for amendments that start later.",
                      "", "\n".join(kept) or f"(no paragraph holds {word!r})"])
