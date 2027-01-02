"""Records, the lookup, and the checks of a record against the text it cites."""
from __future__ import annotations

import dataclasses
import re
from collections.abc import Iterable
from functools import cache
from pathlib import Path
from typing import Any

import yaml

from tax_law import tables

HERE = Path(__file__).resolve().parent
TEXT = HERE / "text"
#: The last legislative session whose acts the records cover. Raise it only after the session's acts were read.
LATEST_SESSION = 2026
#: The first tax year the records claim to describe.
FIRST_TAX_YEAR = 2018
STATUSES = ("scored", "approximate", "not_modeled")
_FIELDS = {"id", "section", "act", "session", "from", "to", "value", "evidence", "table", "steps", "model", "note"}


class LawError(ValueError):
    """A malformed record, or a question the corpus cannot answer."""


def squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


@dataclasses.dataclass(frozen=True)
class Record:
    """One value of one provision: what an act set, for which tax years.

    ``to`` is the last tax year only where the act itself ends the value (a sunset). A value that a later act
    replaces has no ``to``: the lookup prefers the later act.
    """

    id: str
    section: str
    session: int                      # the session whose act set it; the order in which acts replace one another
    first_year: int
    value: Any                        # None: the act ends the provision
    act: str | None = None            # None: in force before the first session covered, origin not traced
    last_year: int | None = None
    evidence: tuple[dict, ...] = ()   # {source: file under text/, quote: verbatim}
    table: dict | None = None         # where the value was parsed from, for bracket tables
    steps: dict | None = None         # {base, step, first}: a yearly increase the text states as one, from year ``first``
    model: str = "not_modeled"
    note: str = ""

    def covers(self, year: int) -> bool:
        return self.first_year <= year and (self.last_year is None or year <= self.last_year)


def _record(raw: dict) -> Record:
    where = f"record {raw.get('id', '?')} from {raw.get('from', '?')}"
    if unknown := set(raw) - _FIELDS:
        raise LawError(f"{where}: unknown fields {sorted(unknown)}")
    if missing := {"id", "section", "session", "from", "value", "model"} - set(raw):
        raise LawError(f"{where}: missing {sorted(missing)}")
    if raw["model"] not in STATUSES:
        raise LawError(f"{where}: model is one of {STATUSES}, not {raw['model']!r}")
    if not raw.get("evidence") and not raw.get("table"):
        raise LawError(f"{where}: no evidence")
    if raw.get("to") is not None and raw["to"] < raw["from"]:
        raise LawError(f"{where}: ends before it starts")
    if raw["session"] > LATEST_SESSION:
        raise LawError(f"{where}: session {raw['session']} is after LATEST_SESSION")
    return Record(id=raw["id"], section=str(raw["section"]), session=raw["session"], first_year=raw["from"],
                  value=raw["value"], act=raw.get("act"), last_year=raw.get("to"),
                  evidence=tuple(raw.get("evidence", ())), table=raw.get("table"), steps=raw.get("steps"), model=raw["model"],
                  note=squash(raw.get("note", "")))


@dataclasses.dataclass(frozen=True)
class Law:
    """The law for one tax year. ``law["credits.eitc.percent"]`` is the value; ``law.record(id)`` says where from."""

    year: int
    as_of: int
    records: dict[str, Record]

    def record(self, rid: str) -> Record:
        try:
            return self.records[rid]
        except KeyError:
            raise LawError(f"no provision {rid!r} in force for tax year {self.year}; have {sorted(self.records)}") from None

    def __getitem__(self, rid: str) -> Any:
        return self.record(rid).value

    def __contains__(self, rid: str) -> bool:
        return rid in self.records


@dataclasses.dataclass(frozen=True)
class Corpus:
    records: tuple[Record, ...]

    def __post_init__(self):
        seen: dict[tuple, Record] = {}
        for r in self.records:
            key = (r.id, r.session, r.first_year)
            if key in seen:
                raise LawError(f"two records for {r.id} from TY{r.first_year}, session {r.session}: "
                               "the lookup could not choose between them")
            seen[key] = r

    def at(self, year: int, as_of: int = LATEST_SESSION) -> Law:
        """The law for tax year ``year`` as it stood after session ``as_of``.

        Of the records that cover the year, the latest session's wins, then the latest start. A sunset therefore needs
        no special case: when Act 163's record ends, the one it had replaced is again the latest that covers the year,
        which is what "reenacted in the form in which it read" does.
        """
        if year < FIRST_TAX_YEAR:
            raise LawError(f"the corpus starts at tax year {FIRST_TAX_YEAR}, not {year}")
        if not FIRST_TAX_YEAR <= as_of <= LATEST_SESSION:
            raise LawError(f"as_of is a session from {FIRST_TAX_YEAR} to {LATEST_SESSION}, not {as_of}")
        best: dict[str, Record] = {}
        for r in self.records:
            if r.session <= as_of and r.covers(year):
                b = best.get(r.id)
                if b is None or (r.session, r.first_year) > (b.session, b.first_year):
                    best[r.id] = r
        return Law(year, as_of, dict(sorted(best.items())))

    def changes(self, a: Law, b: Law) -> list[tuple[str, Record | None, Record | None]]:
        """Provisions whose value differs between two lookups."""
        out = []
        for rid in sorted(set(a.records) | set(b.records)):
            x, y = a.records.get(rid), b.records.get(rid)
            if (x and x.value) != (y and y.value):
                out.append((rid, x, y))
        return out

    def problems(self) -> list[str]:
        """Every record checked against its stored text; empty when all hold."""
        return [p for r in self.records for p in _check(r)]


@cache
def source_text(name: str) -> str:
    """A stored text without its header, whitespace collapsed."""
    path = (TEXT / name).resolve()
    if not path.is_relative_to(TEXT) or not path.exists():
        raise LawError(f"no stored text {name!r}")
    return squash(path.read_text(encoding="utf-8").split("\n\n", 1)[1])


def _numbers(value: Any) -> Iterable[float]:
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return
    if isinstance(value, (int, float)):
        yield float(value)
    elif isinstance(value, dict):
        for v in value.values():
            yield from _numbers(v)
    else:
        for v in value:
            yield from _numbers(v)


#: Numbers the statute spells out, as far as the records need them.
_WORDS = {2: ("double", "two"), 1: ("an additional exemption",), 15: ("fifteen",), 20: ("twenty",), 40: ("forty",),
          65: ("sixty-five",), 0.5: ("one-half of one per cent", "one-half per cent"), 3: ("three per cent", "three percent", "subsequent three"),
          4: ("four per cent",), 10: ("ten per cent",), 11: ("eleven per cent",),
          50: ("fifty per cent",), 70: ("seventy per cent",),
          5: ("five per cent",), 7: ("seventh",), 9: ("ninth",), 22: ("twenty-two per cent",), 25: ("twenty-five per cent",),
          27: ("twenty-seven per cent",), 30: ("thirty per cent",), 35: ("thirty-five per cent",), 80: ("eighty per cent",)}


def _stated(n: float, text: str) -> bool:
    forms = {f"{n:,.0f}", f"{n:.0f}"} if n == int(n) else {f"{n:g}"}      # $1,144; 2009
    forms.add(f"{n:,.2f}")                                                # 18.00 cents; $0.50
    return (any(re.search(rf"(?<![\d,.]){re.escape(d)}(?![\d]|,\d|\.\d)", text) for d in forms)
            or any(re.search(rf"(?<![\w-]){w}(?![\w-])", text, re.IGNORECASE) for w in _WORDS.get(n, ())))


def _check(r: Record) -> list[str]:
    where = f"{r.id} (TY{r.first_year}, session {r.session})"
    out = []
    quotes = []
    for e in r.evidence:
        try:
            text = source_text(e["source"])
        except LawError as exc:
            out.append(f"{where}: {exc}")
            continue
        q = squash(e["quote"])
        quotes.append(q)
        if q not in text:
            out.append(f"{where}: quote is not in {e['source']}: {q[:80]!r}")
    if r.table:
        text = source_text(r.table["source"])
        for status, rows in r.value.items():
            got = tables.brackets(text, status, r.table["after"])
            if got != [[float(f), float(p)] for f, p in rows]:
                out.append(f"{where}: {status} rows differ from the table in {r.table['source']}")
    elif r.steps:
        base, step, first = (r.steps[k] for k in ("base", "step", "first"))
        if r.value != base + step * (r.first_year - first + 1):
            out.append(f"{where}: {r.value:g} is not {base:g} plus {step:g} a year from {first}")
        out += [f"{where}: {n:g} is not in the quoted text" for n in (base, step, first) if not _stated(n, " ".join(quotes))]
    else:
        for n in _numbers(r.value):
            if not _stated(n, " ".join(quotes)):
                out.append(f"{where}: {n:g} is not in the quoted text")
    return out


@cache
def load() -> Corpus:
    raw = yaml.safe_load((HERE / "records.yaml").read_text(encoding="utf-8"))
    return Corpus(tuple(_record(r) for r in raw))
