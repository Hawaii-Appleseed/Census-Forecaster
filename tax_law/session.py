"""Follow a legislative session: which bills amend a section the records hold, and which of those became law.

    python -m tax_law session 2027                 # read what is new at the Capitol, then report
    python -m tax_law session 2027 --offline       # report from what was read before

The Capitol's data server lists every draft and every bill's status feed with the time each was last changed, so a run
asks only for what changed since the last one. Requests are two seconds apart: the server is small, and two readers at
once have taken it down. A draft that Legislative-Research-Tool already holds is read from there.

What was read is kept in ``runs/tax_law_session/<year>.json``: each draft's amending instructions and each bill's last
action. They are matched with the records when the report is made, so a section added to the records needs no new reading. An act is settled when a record cites it, or when ``reviewed_acts.yaml`` says why it needs none.
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import html
import json
import re
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path

import yaml

from tax_law import overlay
from tax_law.corpus import HERE, load, squash
from tax_law.words import LABELS

HOST = "https://data.capitol.hawaii.gov/sessions/session{year}/{folder}/"
LRT_CACHE = Path.home() / "repos/Legislative-Research-Tool/data/cache"
STATE = HERE.parent / "runs" / "tax_law_session"
CHAPTERS = overlay.INCOME_TAX + overlay.STATE_TAXES
DELAY = 2.0
_ENTRY = re.compile(r'(\d{1,2}/\d{1,2}/\d{4}\s+\d{1,2}:\d\d [AP]M)\s+\d+ <A HREF="[^"]*/([^"/]+)"', re.I)
_DRAFT = re.compile(r"((?:HB|SB)\d+)_(?:([HS]D\d|CD\d)_)?\.html?", re.I)          # not proposed drafts or floor amendments
_ACT = re.compile(r"\bAct (\d+),")
#: An amending instruction: "Section 235-51, Hawaii Revised Statutes, is amended", "Act 261, Session Laws of Hawaii 2019, ..."
_CHANGES = re.compile(r"(?:Statutes|Hawaii,? (?:Special Session )?\d{4}|Session \d{4}),[^.]{0,250}?\b(?:is|are) (?:hereby |further )*"
                      r"(?:amended|repealed)", re.I)
_SECTION = re.compile(r"\b\d+[A-Z]{0,2}-\d+(?:\.\d+)?(?:\([a-z]\))?")
_ADDS = re.compile(rf"Chapter ({'|'.join(CHAPTERS)}), Hawaii Revised Statutes, is amended by adding", re.I)
_STAGES = {"": 0, "HD": 1, "SD": 1, "CD": 2}


class SessionError(RuntimeError):
    """The Capitol's answer is not one this module can read."""


def listing(page: str) -> dict[str, dt.datetime]:
    """{file name: last changed} from one of the server's folder pages."""
    return {name: dt.datetime.strptime(squash(when), "%m/%d/%Y %I:%M %p") for when, name in _ENTRY.findall(page)}


def plain(page: str) -> str:
    page = re.sub(r"<(style|head)\b.*?</\1>", "", page, flags=re.S | re.I)
    return squash(html.unescape(re.sub(r"<[^>]+>", "", page)).replace("\u2011", "-").replace("\u00ad", "").replace("\xa0", " "))


def instructions(text: str) -> list[str]:
    """What each section of a draft says it amends, repeals or adds to: its words before the statute it quotes.

    An act that amends an act names the sections of law inside, so those are listed after the instruction. Findings are
    left out: they name sections they do not change.
    """
    out = []
    for part in re.split(r"(?=\bSECTION \d+\. )", text)[1:]:
        lead = part.split('"', 1)[0]
        if _CHANGES.search(lead):
            named = dict.fromkeys(_SECTION.findall(part)) if "Session Laws" in lead else ()
            out.append(" ".join([lead[:1000].strip(), *named]))
    return out


def amended(said: list[str]) -> tuple[list[str], list[str]]:
    """(provisions on record in the sections these instructions change, tax chapters they add a section to)."""
    ids = {rid for lead in said for rid in overlay.touched(lead, CHAPTERS)}
    adds = {c for lead in said for c in _ADDS.findall(lead)}
    return [rid for rid in LABELS if rid in ids], sorted(adds)


def capitol(url: str) -> bytes:
    time.sleep(DELAY)
    req = urllib.request.Request(url, headers={"User-Agent": "tax law records check"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def held(year: int, name: str, changed: dt.datetime) -> bytes | None:
    """Legislative-Research-Tool's copy of a draft, unless the Capitol has changed the file since."""
    years = (year, year - 1) if year % 2 == 0 else (year,)            # the second year lists the first year's bills too
    for path in (LRT_CACHE / f"draft-{y}-{re.sub(r'[.]html?$', '.HTM', name, flags=re.I)}" for y in years):
        if path.exists() and dt.datetime.fromtimestamp(path.stat().st_mtime) > changed:
            return path.read_bytes()
    return None


@dataclasses.dataclass
class Session:
    year: int
    drafts: dict[str, dict]            # file -> {changed, says}
    bills: dict[str, dict]             # bill -> {changed, last, act}
    unread: int = 0
    as_of: str = ""

    @classmethod
    def read(cls, year: int) -> Session:
        path = STATE / f"{year}.json"
        return cls(**json.loads(path.read_text())) if path.exists() else cls(year, {}, {})

    def write(self) -> None:
        STATE.mkdir(parents=True, exist_ok=True)
        tmp = STATE / f"{self.year}.json.tmp"
        tmp.write_text(json.dumps(dataclasses.asdict(self), indent=1, sort_keys=True))
        tmp.replace(STATE / f"{self.year}.json")

    def latest(self) -> dict[str, dict]:
        """{bill: its latest draft}, for bills whose latest draft amends a section on record or adds one."""
        last: dict[str, dict] = {}
        for name, d in self.drafts.items():
            m = _DRAFT.fullmatch(name)
            bill, label = m[1].upper(), (m[2] or "").upper()
            key = (_STAGES[label[:2]], d["changed"])
            if bill not in last or key > last[bill]["key"]:
                last[bill] = {"says": d["says"], "key": key, "label": label, "stages": last.get(bill, {}).get("stages", set())}
            last[bill]["stages"].add(label[:2])
        for d in last.values():
            d["ids"], d["adds"] = amended(d["says"])
        return {b: d for b, d in last.items() if d["ids"] or d["adds"]}

    def update(self, get: Callable[[str], bytes] = capitol, limit: int = 1500) -> None:
        """Read the drafts and status feeds that changed, at most ``limit`` requests. The state is saved as it goes."""
        def folder(name: str) -> dict[str, dt.datetime]:
            page = get(HOST.format(year=self.year, folder=name)).decode("cp1252", "replace")
            if "<pre>" not in page.lower():
                raise SessionError(f"the Capitol's list of {name} for {self.year} is not the page expected")
            return listing(page)

        spent = 0
        files = {n: t for n, t in folder("bills").items() if _DRAFT.fullmatch(n)}
        new = [n for n, t in files.items() if self.drafts.get(n, {}).get("changed") != t.isoformat()]
        new.sort(key=lambda n: -_STAGES[(_DRAFT.fullmatch(n)[2] or "").upper()[:2]])       # amended drafts first
        self.unread = 0
        for i, name in enumerate(new):
            raw = held(self.year, name, files[name])
            if raw is None:
                if spent >= limit:
                    self.unread += 1
                    continue
                raw, spent = get(HOST.format(year=self.year, folder="bills") + name), spent + 1
            self.drafts[name] = {"changed": files[name].isoformat(), "says": instructions(plain(raw.decode("cp1252", "replace")))}
            if i % 200 == 199:
                self.write()
        feeds = folder("rss")
        for bill in self.latest():
            t = feeds.get(f"{bill}.xml")
            if t is None or self.bills.get(bill, {}).get("changed") == t.isoformat():
                continue
            if spent >= limit:
                self.unread += 1
                continue
            page = get(HOST.format(year=self.year, folder="rss") + f"{bill}.xml").decode("utf-8", "replace")
            spent += 1
            self.bills[bill] = {"changed": t.isoformat()} | status(page, bill)
        self.as_of = dt.datetime.now().isoformat(timespec="minutes")
        self.write()


def status(feed: str, bill: str) -> dict:
    """The newest action in a bill's feed, and its act number if it has one."""
    rows = [html.unescape(t) for t in re.findall(r"<title>([^<]*)</title>", feed) if f"{bill}:" in t]
    acts = [int(m[1]) for t in rows if (m := _ACT.search(t.split(":", 1)[1]))]
    return {"last": squash(rows[0].replace(f" {bill}:", ":", 1)) if rows else "", "act": acts[0] if acts else None}


def reviewed(year: int) -> dict[int, str]:
    return (yaml.safe_load((HERE / "reviewed_acts.yaml").read_text()) or {}).get(year, {})


def on_record(year: int) -> set[int]:
    """Acts of a session that a record cites."""
    return {int(m[1]) for r in load().records if r.act and (m := re.match(rf"L {year}, c (\d+)", r.act))}


def unsettled(s: Session) -> list[str]:
    """Bills that became law, amend a section on record, and are neither cited by a record nor reviewed."""
    done = on_record(s.year) | set(reviewed(s.year))
    return [b for b in s.latest() if (act := s.bills.get(b, {}).get("act")) and act not in done]


def _line(bill: str, d: dict, b: dict) -> str:
    what = [LABELS[i] for i in d["ids"]] + [f"a new section in chapter {c}" for c in d["adds"]]
    act = f", Act {b['act']}" if b.get("act") else ""
    return (f"- {bill}{' ' + d['label'] if d['label'] else ''}{act}: {'; '.join(what)}"
            + (f"\n    {b['last']}" if b.get("last") else ""))


def report(s: Session) -> str:
    latest, open_ = s.latest(), set(unsettled(s))
    law = [b for b in latest if s.bills.get(b, {}).get("act")]
    moved = [b for b in latest if b not in law
             and ("CD" in latest[b]["stages"] or ("SD" if b.startswith("HB") else "HD") in latest[b]["stages"]
                  or "Enrolled" in s.bills.get(b, {}).get("last", ""))]
    rest = [b for b in latest if b not in law and b not in moved]
    out = [f"{s.year} session, read {s.as_of or 'never'}: {len(s.drafts):,} drafts; {len(latest)} bills amend a section on "
           "record or add one to a tax chapter."]
    if s.unread:
        out.append(f"{s.unread:,} drafts or status feeds not read yet: run again.")
    for title, bills in (("Became law, no record yet", [b for b in law if b in open_]),
                         ("Became law, settled", [b for b in law if b not in open_]),
                         ("Amended in the second chamber, or further", moved), ("Others", rest)):
        out.append(f"\n## {title} ({len(bills)})\n")
        out += [_line(b, latest[b], s.bills.get(b, {}))
                for b in sorted(bills, key=lambda b: (s.bills.get(b, {}).get("act") or 0, b[:2], int(b[2:])))]
    return "\n".join(out)
