"""Fetch the Council on Revenues' letters to the Governor and what they say each act does to the General Fund.

Reads the Council's page and its archive for the general fund letters since August 2019, parses each with
:func:`state_revenue.cor_acts.parse_letter` and writes the three CSVs that module describes.

    python -m state_revenue.scripts.refresh_cor_acts              # read what is new, moved or revised
    python -m state_revenue.scripts.refresh_cor_acts --check      # write nothing; exit 10 if the files would change
    python -m state_revenue.scripts.refresh_cor_acts --all        # read every letter again

Only links the files do not have are downloaded, and the newest letter every time: the Department replaces PDFs in place
and moves the year's letters to the archive, so a letter is known by its date, not its address. A letter that cannot be
read is reported and left out; the others still go in. An act the reader does not recognize is written with no amount and
its text in ``review``. Two letters about one meeting (it happened in 2009) are both kept, and the later one counts.
"""
from __future__ import annotations

import argparse
import csv
import html
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
from datetime import date, datetime
from pathlib import Path

from state_revenue import cor_acts
from state_revenue.cor_acts import MONTHS, Letter, LetterError, parse_letter
from state_revenue.scripts.refresh_annual_collections import _fetch, pdf_text
from state_revenue.scripts.refresh_cor_forecasts import PAGES

FIRST_MEETING = date(2019, 8, 29)
CHANGED = 10                                     # exit code: the files would change, or did
PAGE_KEEPS = 2 * 3600                            # seconds a fetched page is reused
LONGEST_WAIT = 45                                # days from a meeting to its letter; 35 is the longest so far
_LINK = re.compile(r"""<a\b[^>]*?\bhref\s*=\s*(?:"([^"]*)"|'([^']*)')[^>]*>(.*?)(?=</?a\b|<br|</td|</li|</p|$)""", re.S | re.I)
_TITLE = re.compile(rf"General Fund Forecast\W+((?:{MONTHS}) \d{{1,2}}, 20\d\d)", re.I)
_NAME_DATE = re.compile(r"(20\d\d)\D{0,4}(\d\d)[-_](\d\d)(?!\d)")
_NOT_A_LETTER = re.compile(r"attach|presentation|slides|minutes|_min\b|agenda|notice|testimony", re.I)
Rows = list[dict[str, str]]


def pdf_links(page: str, base: str = PAGES[0]) -> list[tuple[str, str]]:
    """``(address, link text)`` of every PDF linked. The page's HTML has unclosed links (``<a/>``), so a link's text ends at
    the next tag that could end it, not at ``</a>``: one stray tag used to hide the March 2020 letter."""
    out = []
    for double, single, label in _LINK.findall(page):
        url = urllib.parse.unquote(html.unescape(double or single)).strip()
        if url.lower().split("?")[0].endswith(".pdf"):
            text = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", label))).strip()
            out.append((urllib.parse.quote(urllib.parse.urljoin(base, url), safe=":/?=&"), text))
    return out


def file_date(url: str) -> date | None:
    m = _NAME_DATE.search(urllib.parse.unquote(url).rsplit("/", 1)[-1])
    try:
        return date(int(m[1]), int(m[2]), int(m[3])) if m else None
    except ValueError:
        return None


def letter_links(pages: list[str]) -> dict[str, list[date]]:
    """``{address: the meeting dates its link text and file name give}`` for the general fund letters to the Governor.

    Either the text ("General Fund Forecast – September 3, 2026") or the name ("2026gf09-03with0909_RptGov.pdf") is
    enough, since both are typed by hand."""
    out: dict[str, list[date]] = {}
    for page in pages:
        for url, text in pdf_links(page):
            name = urllib.parse.unquote(url).rsplit("/", 1)[-1]
            if re.search(r"tpi", name, re.I) or "Personal Income" in text or _NOT_A_LETTER.search(name):
                continue
            title = _TITLE.search(text)
            to_governor = re.search(r"gov", name, re.I) and ("General Fund" in text or re.search(r"gf", name, re.I))
            if not (to_governor or (title and title[0] == text)):
                continue
            dates = [datetime.strptime(title[1], "%B %d, %Y").date()] if title else []
            named = file_date(url)
            dates += [named] if named and named not in dates else []
            if not dates:
                year = re.search(r"20\d\d", name + text)
                if year and int(year[0]) <= FIRST_MEETING.year:
                    continue                     # 2007 to 2010 links give a month only
            elif max(dates) < FIRST_MEETING:
                continue
            out.setdefault(url, dates)
    return out


def meeting_of(letter_date: date, dates: list[date]) -> date:
    """The meeting a letter is about: the first of ``dates`` it could follow, else the letter's own date (a typo in both)."""
    return next((d for d in dates if 0 <= (letter_date - d).days <= LONGEST_WAIT), letter_date)


def letter_rows(meeting: str, url: str, letter: Letter) -> tuple[Rows, Rows]:
    """(rows for ``cor_act_estimates.csv``, rows for ``cor_general_fund.csv``)."""
    stamp = {"meeting": meeting, "letter_date": letter.letter_date.isoformat()}
    fund = [{**stamp, "fiscal_year": str(fy), "total_K": str(k), "growth_pct": str(g), "url": url}
            for fy, (k, g) in letter.general_fund.items()]
    acts: Rows = []
    for a in letter.acts:
        row = {**stamp, "act": a.act, "part": str(a.part), "fiscal_year": "", "amount_M": "", "about": a.about,
               "review": a.review, "url": url}
        acts += [{**row, "fiscal_year": str(fy), "amount_M": str(v)} for fy, v in a.amounts.items()] or [row]
    return acts, fund


def current(history: Rows) -> Rows:
    """The latest letter's figure for each act, part and fiscal year."""
    latest = {}
    for r in sorted(history, key=lambda r: r["letter_date"]):
        if r["amount_M"]:
            latest[r["act"], r["part"], r["fiscal_year"]] = {
                k: r[k] for k in ("act", "part", "fiscal_year", "amount_M", "meeting", "letter_date", "url")}
    return [latest[k] for k in sorted(latest, key=lambda k: (-int(k[0][-4:]), int(re.search(r"\d+", k[0])[0]), *k))]


def _read(path: Path) -> Rows:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _write(path: Path, rows: Rows) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def council_pages(cache: Path) -> list[str]:
    """The Council's page and its archive, read once per run: the steps of a run share ``cache``, and the state's server
    turns away a caller that asks too often (HTTP 429)."""
    out = []
    for n, url in enumerate(PAGES):
        kept = cache / f"council_page_{n}.html"
        if not kept.exists() or time.time() - kept.stat().st_mtime > PAGE_KEEPS:
            kept.write_bytes(_fetch(url))
        out.append(kept.read_text(encoding="utf-8", errors="replace"))
    return out


def download(url: str, cache: Path) -> Path:
    pdf = cache / re.sub(r"\W+", "_", url.rsplit("/", 1)[-1].removesuffix(".pdf"))
    if not pdf.exists():
        try:
            data = _fetch(url)
        except urllib.error.HTTPError as e:
            if e.code not in (403, 404, 410):    # anything else may pass: let the run fail and the next one ask again
                raise
            raise LetterError(f"the link is dead (HTTP {e.code})") from e
        if not data.lstrip()[:5].startswith(b"%PDF"):
            raise LetterError("the address does not return a PDF")
        pdf.write_bytes(data)
    return pdf


def update(urls: dict[str, list[date]], history: Rows, fund: Rows, cache: Path, everything: bool = False
           ) -> tuple[Rows, Rows, list[str], list[str]]:
    """(history, fund, what changed, what could not be read) after reading the letters that need it."""
    known = {r["url"]: r["letter_date"] for r in fund}
    newest = max(known.values(), default="")
    changes, unread = [], []
    for url, dates in urls.items():
        if url in known and known[url] != newest and not everything:
            continue
        try:
            letter = parse_letter(pdf_text(download(url, cache)))
            if not letter.acts:
                raise LetterError("no acts found")
        except (LetterError, subprocess.CalledProcessError) as e:
            unread.append(f"{url}: {e}")
            continue
        day = letter.letter_date.isoformat()
        mine = [r for r in fund if r["letter_date"] == day]
        meeting = mine[0]["meeting"] if mine else meeting_of(letter.letter_date, dates).isoformat()
        acts, totals = letter_rows(meeting, url, letter)
        old = [r for r in history if r["letter_date"] == day]
        if (acts, totals) == (old, mine):
            continue

        def bare(rows: Rows) -> Rows:
            return [{k: v for k, v in r.items() if k != "url"} for r in rows]
        what = "new" if not mine else "moved" if (bare(acts), bare(totals)) == (bare(old), bare(mine)) else "revised"
        changes.append(f"{what}: letter of {day} ({meeting} meeting) {url}")
        history = [r for r in history if r["letter_date"] != day] + acts
        fund = [r for r in fund if r["letter_date"] != day] + totals
    history.sort(key=lambda r: r["letter_date"])      # stable: a letter's own order stays
    fund.sort(key=lambda r: r["letter_date"])
    return history, fund, changes, unread


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cache", type=Path, help="keep downloaded PDFs here (reused if present)")
    ap.add_argument("--out", type=Path, default=cor_acts.DATA, help="folder of the three CSVs")
    ap.add_argument("--check", action="store_true", help=f"write nothing: exit {CHANGED} if the files would change")
    ap.add_argument("--all", action="store_true", help="read every letter again, not only what is new")
    args = ap.parse_args(argv)
    paths = [args.out / p.name for p in (cor_acts.ESTIMATES, cor_acts.GENERAL_FUND, cor_acts.CURRENT)]
    history, fund = _read(paths[0]), _read(paths[1])

    cache = args.cache or Path(tempfile.mkdtemp(prefix="cor_letters_"))
    cache.mkdir(parents=True, exist_ok=True)
    urls = letter_links(council_pages(cache))
    dates = {d.isoformat() for ds in urls.values() for d in ds}
    if len(urls) < 20 or (fund and fund[-1]["meeting"] not in dates and fund[-1]["url"] not in urls):
        print(f"ERROR: {len(urls)} letters found, and the newest one we have is "
              f"{'not ' if fund and fund[-1]['meeting'] not in dates else ''}among them; the page has changed", file=sys.stderr)
        return 1
    history, fund, changes, unread = update(urls, history, fund, cache, args.all)
    print(f"[cor letters] {len(urls)} posted, {len({r['letter_date'] for r in fund})} read")
    print("\n".join([f"CHANGE {c}" for c in changes] + [f"UNREAD {u}" for u in unread]))
    if not changes:
        return 0
    if not args.check:
        for path, rows in zip(paths, (history, fund, current(history)), strict=True):
            _write(path, rows)
    return CHANGED


if __name__ == "__main__":
    sys.exit(main())
