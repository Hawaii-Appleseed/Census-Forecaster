"""Fetch the Council on Revenues' letters to the Governor and what they say each act does to the General Fund.

Reads the Council's page and its archive for the general fund letters since August 2019, parses each with
:func:`state_revenue.cor_acts.parse_letter` and writes the three CSVs that module describes.

    python -m state_revenue.scripts.refresh_cor_acts --cache /tmp/cor
    python -m state_revenue.scripts.refresh_cor_acts --check      # exit 10 if a letter is posted that the files lack

A letter that cannot be read stops the run and nothing is written. An act the reader does not recognize is written with
no amount and its text in ``review``.
"""
from __future__ import annotations

import argparse
import csv
import html
import re
import sys
import tempfile
import urllib.parse
from datetime import date, datetime
from pathlib import Path

from state_revenue import cor_acts
from state_revenue.cor_acts import MONTHS, LetterError, parse_letter
from state_revenue.scripts.refresh_annual_collections import _fetch, pdf_text
from state_revenue.scripts.refresh_cor_forecasts import PAGES

FIRST_MEETING = date(2019, 8, 29)
NEW = 10                                         # exit code: a letter is posted that the files lack
_ANCHOR = re.compile(r'<a\b[^>]*href="(https://files\.hawaii\.gov/tax/useful/cor/[^"]+\.pdf)"[^>]*>(.*?)</a>', re.S | re.I)
_TITLE = re.compile(rf"General Fund Forecast\W+((?:{MONTHS}) \d{{1,2}}, 20\d\d)", re.I)


def letter_urls(pages_html: list[str]) -> dict[date, str]:
    """``{meeting: url}`` for the letters to the Governor; a meeting on both pages keeps the current page's link."""
    out: dict[date, str] = {}
    for page in reversed(pages_html):            # archive first, current page wins
        for url, label in _ANCHOR.findall(page):
            title = _TITLE.search(re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", label))))
            name = urllib.parse.unquote(html.unescape(url)).rsplit("/", 1)[-1]
            if title and re.search(r"gov", name, re.I):
                meeting = datetime.strptime(title[1], "%B %d, %Y").date()
                if meeting >= FIRST_MEETING:
                    out[meeting] = urllib.parse.quote(urllib.parse.unquote(html.unescape(url)), safe=":/")
    return dict(sorted(out.items()))


def known_meetings(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open(encoding="utf-8", newline="") as f:
        return {r["meeting"] for r in csv.DictReader(f)}


def _write(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def tables(letters: dict[date, tuple[str, cor_acts.Letter]]) -> tuple[list[dict], list[dict], list[dict]]:
    """Rows for (every estimate, the latest per act and year, General Fund totals)."""
    history, fund, latest = [], [], {}
    for meeting, (url, letter) in sorted(letters.items()):
        stamp = {"meeting": meeting.isoformat(), "letter_date": letter.letter_date.isoformat()}
        for fy, (thousands, growth) in letter.general_fund.items():
            fund.append({**stamp, "fiscal_year": fy, "total_K": thousands, "growth_pct": growth, "url": url})
        for a in letter.acts:
            row = {**stamp, "act": a.act, "part": a.part, "fiscal_year": "", "amount_M": "", "about": a.about,
                   "review": a.review, "url": url}
            history += [{**row, "fiscal_year": fy, "amount_M": v} for fy, v in a.amounts.items()] or [row]
            for fy, v in a.amounts.items():
                latest[a.act, a.part, fy] = {"act": a.act, "part": a.part, "fiscal_year": fy, "amount_M": v, **stamp, "url": url}
    order = sorted(latest, key=lambda k: (-int(k[0][-4:]), int(re.search(r"\d+", k[0])[0]), k[0], k[1], k[2]))
    return history, [latest[k] for k in order], fund


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cache", type=Path, help="keep downloaded PDFs here (reused if present)")
    ap.add_argument("--out", type=Path, default=cor_acts.DATA, help="folder for the three CSVs")
    ap.add_argument("--check", action="store_true", help=f"only look: exit {NEW} if a letter is posted that the files lack")
    args = ap.parse_args(argv)

    urls = letter_urls([_fetch(p).decode("utf-8", "replace") for p in PAGES])
    if len(urls) < 20:
        print(f"ERROR: only {len(urls)} letters found; the page has changed", file=sys.stderr)
        return 1
    new = sorted({m.isoformat() for m in urls} - known_meetings(args.out / cor_acts.GENERAL_FUND.name))
    print(f"[cor letters] {len(urls)} posted, new: {', '.join(new) or 'none'}")
    if args.check:
        return NEW if new else 0

    cache = args.cache or Path(tempfile.mkdtemp(prefix="cor_letters_"))
    cache.mkdir(parents=True, exist_ok=True)
    letters = {}
    for meeting, url in urls.items():
        pdf = cache / f"{meeting}.pdf"
        if not pdf.exists():
            pdf.write_bytes(_fetch(url))
        try:
            letter = parse_letter(pdf_text(pdf))
        except LetterError as e:
            print(f"ERROR: {url}: {e}", file=sys.stderr)
            return 1
        if not letter.acts or not 0 <= (letter.letter_date - meeting).days <= 45:
            print(f"ERROR: {url}: {len(letter.acts)} acts, dated {letter.letter_date} for a {meeting} meeting", file=sys.stderr)
            return 1
        letters[meeting] = (url, letter)
    history, current, fund = tables(letters)
    for name, rows in ((cor_acts.ESTIMATES.name, history), (cor_acts.CURRENT.name, current), (cor_acts.GENERAL_FUND.name, fund)):
        _write(args.out / name, rows)
    review = [r for r in history if r["review"]]
    print(f"[cor letters] {len(letters)} letters, {len(history) - len(review)} estimates, {len(review)} acts for a person to read")
    for r in review:
        if r["meeting"] == max(r["meeting"] for r in history):
            print(f"REVIEW {r['act']}: {r['review'][:200]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
