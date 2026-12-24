"""Bring the state's Act 24 estimate up to the Council on Revenues' latest letter.

    python scripts/update_act24_state_estimate.py --cache /tmp/cor

The letter (``cor_act_current.csv``) gives Act 24's total by fiscal year. The Department of Taxation's slides for the same
meeting split it into brackets and credits, but on no fixed page or layout. So the split is found by arithmetic: two rows of
the slides, one described as brackets and one as credits, that add to the letter's total in every year. Exactly one such
pair must exist, or nothing changes and a person has to read the slides.

Writes ``dotax_act24_estimate.csv`` (its bracket row, and ``other_credits`` as what is left after the named credits) and
``dotax_act24_source.json``. Exit 0: already current. 10: updated. 11: the total changed but the split was not found.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import re
import sys
import tempfile
import urllib.parse
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RAW = REPO / "packages" / "tax_modeler" / "src" / "tax_modeler" / "data" / "raw"
ESTIMATE, SOURCE = RAW / "dotax_act24_estimate.csv", RAW / "dotax_act24_source.json"
ACT = "Act 24, SLH 2026"
SAME = 0.11                                      # both sources round to $0.1M
UPDATED, NEEDS_A_PERSON = 10, 11
_NUMBERS = re.compile(r"\(?-?\$?\(?\d[\d,]*\.\d\)?")
_DECK = re.compile(r'href="(https://files\.hawaii\.gov/tax/useful/cor/[^"]*presentation[^"]*\.pdf)"', re.I)


def deck_url(page_html: str, meeting: date) -> str | None:
    """The Department's general fund slides for a meeting; their names carry the year and month in several styles."""
    for url in _DECK.findall(page_html):
        name = urllib.parse.unquote(html.unescape(url)).rsplit("/", 1)[-1].lower()
        when = re.match(r"(\d{4})\D{1,3}(\d{2})", name)
        if when and "tpi" not in name and (int(when[1]), int(when[2])) == (meeting.year, meeting.month):
            return html.unescape(url)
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


def updated_lines(lines: dict[str, list[float]], brackets: list[float], total: list[float]) -> dict[str, list[float]]:
    named = [k for k in lines if k not in ("brackets", "other_credits")]
    rest = [round(t - b - sum(lines[k][i] for k in named), 1) for i, (t, b) in enumerate(zip(total, brackets, strict=True))]
    rest = [x if abs(x) > SAME else 0.0 for x in rest]           # a tenth is rounding, not a credit
    return {k: brackets if k == "brackets" else rest if k == "other_credits" else v for k, v in lines.items()}


def main(argv: list[str] | None = None) -> int:
    from state_revenue.cor_acts import CURRENT
    from state_revenue.scripts.refresh_annual_collections import _fetch, pdf_text
    from state_revenue.scripts.refresh_cor_forecasts import PAGES

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cache", type=Path, help="folder with the letters refresh_cor_acts downloaded")
    args = ap.parse_args(argv)
    with ESTIMATE.open(encoding="utf-8", newline="") as f:
        head, *body = list(csv.reader(f))
    years = [int(y) for y in head[1:]]
    lines = {r[0]: [float(x) for x in r[1:]] for r in body}
    with CURRENT.open(encoding="utf-8", newline="") as f:
        letter = {int(r["fiscal_year"]): r for r in csv.DictReader(f) if r["act"] == ACT and r["part"] == "1"}
    try:
        rows = [letter[y + 1] for y in years]
    except KeyError as e:
        print(f"ERROR: no letter gives {ACT} for fiscal year {e}", file=sys.stderr)
        return NEEDS_A_PERSON
    total = [float(r["amount_M"]) for r in rows]
    have = [sum(v[i] for v in lines.values()) for i in range(len(years))]
    if all(abs(a - b) <= SAME for a, b in zip(total, have, strict=True)):
        print(f"[act 24] current: ${sum(have):,.1f}M over five years")
        return 0
    was = f"${sum(have):,.1f}M to ${sum(total):,.1f}M over fiscal years {years[0] + 1} to {years[-1] + 1}"
    if len({r["meeting"] for r in rows}) != 1:
        print(f"NEEDS A PERSON: the state's Act 24 estimate changed, {was}, but the years come from different letters")
        return NEEDS_A_PERSON
    meeting = date.fromisoformat(rows[0]["meeting"])
    cache = args.cache or Path(tempfile.mkdtemp(prefix="cor_"))
    url = deck_url(_fetch(PAGES[0]).decode("utf-8", "replace"), meeting)
    split = None
    if url:
        deck = cache / f"{meeting}-slides.pdf"
        if not deck.exists():
            deck.write_bytes(_fetch(urllib.parse.quote(urllib.parse.unquote(url), safe=":/")))
        split = find_split(pdf_text(deck), total)
    if split is None:
        print(f"NEEDS A PERSON: the state's Act 24 estimate changed, {was}, but its slides do not show the brackets and "
              f"credits in a way this can check ({url or 'no slides posted yet'})")
        return NEEDS_A_PERSON
    brackets, slides = split
    pdf = cache / f"{meeting}.pdf"
    if not pdf.exists():
        pdf.write_bytes(_fetch(rows[0]["url"]))
    page = next((n for n, t in enumerate(pdf_text(pdf).split("\f"), 1) if ACT in t), None)
    new = updated_lines(lines, brackets, total)

    def long(d: date) -> str:
        return f"{d:%B} {d.day}, {d.year}"
    with ESTIMATE.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(head)
        w.writerows([k, *(f"{x:g}" for x in v)] for k, v in new.items())
    src = json.loads(SOURCE.read_text(encoding="utf-8"))
    src |= {"date": long(meeting), "letter_date": long(date.fromisoformat(rows[0]["letter_date"])),
            "five_year_total_M": round(sum(sum(v) for v in new.values()), 1), "letter_page": page, "letter_url": rows[0]["url"],
            "slides": " and ".join(str(s) for s in dict.fromkeys(slides)), "slides_url": url}
    SOURCE.write_text(json.dumps(src, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"UPDATED: the state's Act 24 estimate changed, {was}")
    return UPDATED


if __name__ == "__main__":
    sys.exit(main())
