"""Bring the state's Act 24 estimate up to the Council on Revenues' latest letter.

    python scripts/update_act24_state_estimate.py            # exit 0: nothing to do; 10: updated; 11: a person must decide
    python scripts/update_act24_state_estimate.py --check    # the same answer, writing nothing

The letter (``cor_act_current.csv``) gives Act 24's total by fiscal year, and that total is what the pages lead with, so a
new one is entered at once. The Department of Taxation's slides for the same meeting split it into brackets and credits,
but on no fixed page or layout, so the split is found by arithmetic: two rows of the slides, one described as brackets and
one as credits, that add to the letter's total in every year. Until exactly one such pair is found, the lines keep the last
split and the difference sits in a ``not_itemized`` line; each run looks again. The files also follow the letter and the
slides when the Department moves them.

One case waits for a person: a total no slides confirm that is more than ``BIG`` away from the last one, or not a gain in
some year, since that is what a misprint or a misreading would look like.

Writes ``dotax_act24_estimate.csv`` (the slides' brackets, and ``other_credits`` as what is left after the named credits)
and ``dotax_act24_source.json``.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
import tempfile
import urllib.error
from datetime import date, datetime
from pathlib import Path

from state_revenue.cor_acts import CURRENT
from state_revenue.scripts.refresh_annual_collections import _fetch, pdf_text
from state_revenue.scripts.refresh_cor_acts import PAGES, download, pdf_links

REPO = Path(__file__).resolve().parent.parent
RAW = REPO / "packages" / "tax_modeler" / "src" / "tax_modeler" / "data" / "raw"
ESTIMATE, SOURCE = RAW / "dotax_act24_estimate.csv", RAW / "dotax_act24_source.json"
ACT = "Act 24, SLH 2026"
SAME = 0.11                                      # both sources round to $0.1M
BIG = 0.25
UPDATED, NEEDS_A_PERSON = 10, 11
Lines = dict[str, list[float]]
_NUMBERS = re.compile(r"\(?-?\$?\(?\d[\d,]*\.\d\)?")
_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")


def deck_url(pages: list[str], meeting: date) -> str | None:
    """The Department's general fund slides for a meeting; their names carry the year and month in several styles."""
    for page in pages:
        for url, _ in pdf_links(page):
            name = url.rsplit("/", 1)[-1].lower()
            if not re.search(r"presentation|slides|deck", name) or "tpi" in name or str(meeting.year) not in name:
                continue
            when = re.search(rf"{meeting.year}\D{{0,4}}(\d\d)", name)
            if (int(when[1]) == meeting.month if when else _MONTHS[meeting.month - 1] in name):
                return url
    return None


def _rows(deck: str) -> list[tuple[int, str, list[float]]]:
    """(slide, the words around it, numbers) for each line of the slides with several numbers."""
    out = []
    for n, slide in enumerate(deck.split("\f"), 1):
        lines = slide.split("\n")
        for i, line in enumerate(lines):
            nums = [float(re.sub(r"[^\d.]", "", x)) * (-1 if x[0] in "(-" else 1) for x in _NUMBERS.findall(line)]
            if len(nums) >= 5:
                out.append((n, " ".join(lines[max(0, i - 7):i + 6]), nums))
    return out


def find_split(deck: str, total: list[float]) -> tuple[list[float], list[int]] | None:
    """(brackets by year, [bracket slide, credit slide]), if exactly one pair of rows adds to ``total``."""
    k, rows = len(total), _rows(deck)
    windows = [(s, w, nums[i:i + k]) for s, w, nums in rows for i in range(len(nums) - k + 1)]
    found = {}
    for s1, w1, b in windows:
        for s2, w2, c in windows:
            if (all(abs(x + y - t) <= SAME for x, y, t in zip(b, c, total, strict=True))
                    and re.search(r"net effect|bracket", w1, re.I) and re.search(r"credit", w2, re.I)
                    and not re.search(r"credit", w1, re.I)):
                found[tuple(b)] = [s1, s2]
    if len(found) != 1:
        return None
    (brackets, slides), = found.items()
    return list(brackets), slides


def itemized(lines: Lines, brackets: list[float], total: list[float]) -> Lines:
    """The lines with the slides' brackets; what the named credits do not explain is ``other_credits``."""
    named = [k for k in lines if k not in ("brackets", "other_credits", "not_itemized")]
    rest = [round(t - b - sum(lines[k][i] for k in named), 1) for i, (t, b) in enumerate(zip(total, brackets, strict=True))]
    rest = [x if abs(x) > SAME else 0.0 for x in rest]           # a tenth is rounding, not a credit
    return {k: brackets if k == "brackets" else rest if k == "other_credits" else v
            for k, v in lines.items() if k != "not_itemized"}


def total_only(lines: Lines, total: list[float]) -> Lines:
    """The last split, and the difference from the letter's total as ``not_itemized``."""
    kept = {k: v for k, v in lines.items() if k != "not_itemized"}
    rest = [round(t - sum(v[i] for v in kept.values()), 1) for i, t in enumerate(total)]
    return {**kept, "not_itemized": rest}


def _sum(lines: Lines) -> list[float]:
    return [sum(v[i] for v in lines.values()) for i in range(len(lines["brackets"]))]


def _long(iso: str) -> str:
    d = date.fromisoformat(iso)
    return f"{d:%B} {d.day}, {d.year}"


def _same(a: list[float], b: list[float]) -> bool:
    return all(abs(x - y) <= SAME for x, y in zip(a, b, strict=True))


def plan(lines: Lines, source: dict, letter: list[dict], deck_of) -> tuple[Lines, dict, str, str]:
    """(lines, source, what happened, why a person is needed) from the letter's row for each year.

    ``deck_of(meeting)`` gives (address, text) of a meeting's slides, or None."""
    total = [float(r["amount_M"]) for r in letter]
    have, src = _sum(lines), dict(source)
    newest = max(letter, key=lambda r: r["letter_date"])
    moved = not _same(total, have)
    said = ""
    if moved or "not_itemized" in lines:
        meeting = newest["meeting"]
        deck = deck_of(date.fromisoformat(meeting))
        split = find_split(deck[1], total) if deck else None
        was = f"${sum(have):,.1f}M to ${sum(total):,.1f}M over five years"
        if split:
            lines = itemized(lines, split[0], total)
            src |= {"slides": " and ".join(str(s) for s in dict.fromkeys(split[1])), "slides_url": deck[0],
                    "slides_date": _long(meeting)}
            said = f"{was}, split into brackets and credits from the slides" if moved else "the slides now give the split"
        elif moved:
            if abs(sum(total) - sum(have)) > BIG * abs(sum(have)) or min(total) <= 0:
                return lines, src, "", (f"the letter's Act 24 total went from {was} and no slides confirm it: check the letter "
                                        f"({newest['url']})")
            lines = total_only(lines, total)
            said = f"{was}; the slides do not show the split yet ({deck[0] if deck else 'none posted'})"
    if moved:
        src |= {"date": _long(newest["meeting"]), "letter_date": _long(newest["letter_date"]), "letter_url": newest["url"],
                "five_year_total_M": round(sum(_sum(lines)), 1), "letter_page": None}
    elif said:
        src["five_year_total_M"] = round(sum(_sum(lines)), 1)
    return lines, src, said, ""


def follow_links(source: dict, letter: list[dict], slides_url: str | None) -> dict:
    """``source`` with the letter's and slides' present addresses, when the Department has moved them."""
    now = {_long(r["letter_date"]): r["url"] for r in letter}
    return {**source, "letter_url": now.get(source["letter_date"], source["letter_url"]),
            "slides_url": slides_url or source["slides_url"]}


def _csv(head: list[str], lines: Lines) -> str:
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(head)
    w.writerows([k, *(f"{x:g}" for x in v)] for k, v in lines.items())
    return out.getvalue()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cache", type=Path, help="folder for downloaded PDFs")
    ap.add_argument("--check", action="store_true", help="write nothing")
    args = ap.parse_args(argv)
    with ESTIMATE.open(encoding="utf-8", newline="") as f:
        head, *body = list(csv.reader(f))
    lines = {r[0]: [float(x) for x in r[1:]] for r in body}
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    with CURRENT.open(encoding="utf-8", newline="") as f:
        rows = {int(r["fiscal_year"]): r for r in csv.DictReader(f) if r["act"] == ACT and r["part"] == "1"}
    try:
        letter = [rows[int(y) + 1] for y in head[1:]]
    except KeyError as e:
        print(f"NEEDS A PERSON: no letter gives {ACT} for fiscal year {e}")
        return NEEDS_A_PERSON
    cache = args.cache or Path(tempfile.mkdtemp(prefix="cor_"))
    cache.mkdir(parents=True, exist_ok=True)
    pages = [_fetch(p).decode("utf-8", "replace") for p in PAGES]

    def deck_of(meeting: date) -> tuple[str, str] | None:
        url = deck_url(pages, meeting)
        try:
            return (url, pdf_text(download(url, cache))) if url else None
        except (urllib.error.URLError, ValueError) as e:       # slides that do not open are slides not posted yet
            print(f"[act 24] slides not read: {url}: {e}")
            return None
    new, src, said, person = plan(lines, source, letter, deck_of)
    if person:
        print(f"NEEDS A PERSON: {person}")
        return NEEDS_A_PERSON
    slides_day = datetime.strptime(src.get("slides_date", src["date"]), "%B %d, %Y").date()
    src = follow_links(src, letter, deck_url(pages, slides_day))
    if src["letter_page"] is None:
        text = pdf_text(download(src["letter_url"], cache)).split("\f")
        src["letter_page"] = next((n for n, t in enumerate(text, 1) if re.search(r"Act 24,? S{1,2}LH 2026", t)), 1)
    if new == lines and src == source:
        pending = "; the slides do not show the split yet" if "not_itemized" in lines else ""
        print(f"[act 24] current: ${sum(_sum(lines)):,.1f}M over five years{pending}")
        return 0
    if not args.check:
        ESTIMATE.write_text(_csv(head, new), encoding="utf-8")
        SOURCE.write_text(json.dumps(src, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"UPDATED: the state's Act 24 estimate: {said or 'its links moved'}")
    return UPDATED


if __name__ == "__main__":
    sys.exit(main())
