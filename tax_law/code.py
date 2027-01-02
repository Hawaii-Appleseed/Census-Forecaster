"""The state tax code itself: every section of chapters 231 to 257, and what the session's acts did to them since.

The records (``records.yaml``) hold the figures that matter most, checked. This holds the words of everything else, so a
question the records do not answer can still be answered from the statute. Nothing here is checked against later acts by a
person: a section that an act amended after the copy was made carries the act's own words beside it.

``text/code/<chapter>.txt`` is the code; ``text/code/acts_<year>.json`` the parts of that session's acts that change it,
written by ``python -m tax_law amended <year> <list of acts>``.
"""
from __future__ import annotations

import dataclasses
import json
import re
from functools import cache
from pathlib import Path

from tax_law.corpus import TEXT, LawError, squash

CODE = TEXT / "code"
_CHAPTER = r"2(?:3[1-9]|4\d|5[0-7])[A-Z]?"
_SECTION = re.compile(rf"\b({_CHAPTER}-\d+(?:\.\d+)?)")
_ADDS = re.compile(rf"Chapter ({_CHAPTER}), Hawaii Revised Statutes, is amended by adding", re.I)
_HEAD = re.compile(r"^=== (\S+(?: to \S+)?) \| (.*) \| (in force|repealed) \| (\S+)$", re.M)
#: A row of the Legislative Reference Bureau's list of acts: "HB0389 HD1 SD1 (SSCR 3101)  014 2026  TITLE".
_ACT_ROW = r"^((?:HB|SB)\d{{4}})((?: [HSC]D\d)*)\s+(?:\(.*?)?(\d{{3}}) {year}\s"

#: What each chapter taxes, or is about: a section's own heading ("Basis and rate of tax") often does not say.
CHAPTERS = {
    "231": "administration of taxes", "232": "tax appeals", "232E": "tax review commission", "233": "tort actions tax",
    "235": "income tax", "236D": "estate and transfer tax before 2010", "236E": "estate and generation-skipping transfer tax",
    "237": "general excise tax", "237D": "transient accommodations tax hotel", "238": "use tax",
    "239": "public service company tax utilities", "240": "public utility franchise tax", "241": "tax on banks and other financial corporations",
    "243": "fuel tax", "244D": "liquor tax", "245": "cigarette tax and tobacco tax", "247": "conveyance tax",
    "248": "county budgets and taxes", "249": "county vehicular taxes motor vehicle weight registration", "251": "rental motor vehicle surcharge tax",
    "255": "multistate tax compact", "255D": "simplified sales tax", "256": "college savings program", "256B": "", "257": "individual development accounts",
}


@dataclasses.dataclass(frozen=True)
class Section:
    number: str
    heading: str
    status: str
    url: str
    text: str

    @property
    def chapter(self) -> str:
        return self.number.split("-")[0]


@dataclasses.dataclass(frozen=True)
class Amendment:
    """One part of an act that changes the code. [Bracketed] matter in its text is repealed."""

    year: int
    act: int
    bill: str
    url: str
    effective: str
    sections: tuple[str, ...]
    adds: tuple[str, ...]             # chapters it adds a section to
    text: str

    @property
    def name(self) -> str:
        return f"Act {self.act} of {self.year} ({self.bill})"


def read(path: Path) -> list[Section]:
    """The sections in one stored file, each under its "=== number | heading | status | address" line."""
    parts = _HEAD.split(path.read_text(encoding="utf-8"))[1:]
    return [Section(number, heading, status, url, text.strip()) for number, heading, status, url, text in zip(*[iter(parts)] * 5, strict=True)]


@cache
def sections() -> dict[str, Section]:
    return {s.number: s for path in sorted(CODE.glob("*.txt")) for s in read(path)}


@cache
def amendments() -> tuple[Amendment, ...]:
    out = []
    for path in sorted(CODE.glob("acts_*.json")):
        year = int(path.stem.split("_")[1])
        for a in json.loads(path.read_text(encoding="utf-8")):
            out += [Amendment(year, a["act"], a["bill"], a["url"], a["effective"], tuple(p["sections"]), tuple(p["adds"]), p["text"])
                    for p in a["parts"]]
    return tuple(out)


def base(section: str) -> str:
    """``HRS §235-55.75(a)`` -> ``235-55.75``."""
    return re.sub(r"^(?:HRS)?\s*§*\s*", "", section.strip()).split("(")[0]


def section(number: str) -> Section:
    try:
        return sections()[base(number)]
    except KeyError:
        raise LawError(f"no section {number!r}: the copy holds chapters 231 to 257") from None


def amended_by(number: str) -> list[Amendment]:
    """The acts passed after the copy of the code was made that change this section."""
    return [a for a in amendments() if number in a.sections]


# --- writing acts_<year>.json -------------------------------------------------------------------

def act_rows(listing: str, year: int) -> list[tuple[int, str, str, str]]:
    """``(act, bill, last draft, effective)`` for each act in the Legislative Reference Bureau's list, as text."""
    rows = list(re.finditer(_ACT_ROW.format(year=year), listing, re.M))
    out = []
    for m, following in zip(rows, [*rows[1:], None], strict=True):
        body = listing[m.start():following.start() if following else m.end() + 2000]
        body = "\n".join(line[45:] for line in body.splitlines())                 # the bill's own column wraps beside it
        eff = re.search(r"Effective: (.*?)(?:\n\s*\n|$)", body, re.S)
        out.append((int(m[3]), m[1][:2] + str(int(m[1][2:])), (m[2].split() or [""])[-1], squash(eff[1]) if eff else ""))
    return out


def _through(lead: str) -> list[str]:
    """Sections an older act made or changed, when this instruction amends that act: Act 24 of 2026 moved up the end of
    the research credit by amending Act 261 of 2019, without naming the section. Each section lists its acts at its end."""
    if (m := re.search(r"SECTION \d+\. Act (\d+), Session Laws of Hawaii (\d{4})", lead)) is None:
        return []
    return [s.number for s in sections().values() if re.search(rf"\bL {m[2]}, c {m[1]}\b", s.text)]


def parts(text: str) -> list[dict]:
    """The sections of an act that change the tax code, with what each changes."""
    from tax_law import session

    out = []
    for part in re.split(r"(?=\bSECTION \d+\. )", text)[1:]:
        said = session.instructions(part)
        named = sorted({s for lead in said for s in _SECTION.findall(lead)} | {s for lead in said for s in _through(lead)})
        adds = sorted({c for lead in said for c in _ADDS.findall(lead)})
        if named or adds:
            out.append({"sections": named, "adds": adds, "text": part.strip()})
    return out


def write_acts(year: int, listing: Path) -> tuple[Path, list[str]]:
    """Read every act of a session from Legislative-Research-Tool's drafts. Returns the file and what could not be read."""
    from tax_law import session

    rows = act_rows(listing.read_text(encoding="utf-8"), year)
    listed = {int(n) for n in re.findall(rf"\b(\d{{3}}) {year}\b", listing.read_text(encoding="utf-8"))}
    missing = [f"Act {n}: no bill found in the list" for n in sorted(listed - {r[0] for r in rows})]
    acts = []
    for act, bill, draft, effective in sorted(rows):
        file = f"{bill}_{draft + '_' if draft else ''}.HTM"
        path = session.LRT_CACHE / f"draft-{year}-{file}"
        if not path.exists():
            missing.append(f"Act {act}: {file} is not in {session.LRT_CACHE}")
            continue
        if found := parts(session.plain(path.read_bytes().decode("cp1252", "replace"))):
            acts.append({"act": act, "bill": f"{bill} {draft}".strip(), "effective": effective, "parts": found,
                         "url": session.HOST.format(year=year, folder="bills") + file})
    out = CODE / f"acts_{year}.json"
    out.write_text(json.dumps(acts, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return out, missing
