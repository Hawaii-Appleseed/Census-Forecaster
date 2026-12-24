"""What the Council on Revenues' letters to the Governor say each act does to the General Fund.

After a general fund meeting the Council writes to the Governor. The letter forecasts total General Fund tax revenue and
lists, act by act, the Department of Taxation's estimate of each recent tax law ("Act 24, SLH 2026 ... The estimated gain
to the General Fund is $145.2 million in FY 2028, ..."). :func:`parse_letter` reads both from ``pdftotext -layout`` text.

An act whose wording this module does not recognize, or whose dollar figures it cannot all place in a fiscal year, comes
back with no amounts and ``review`` set to its text. Nothing is guessed.

``data/cor_act_estimates.csv`` holds every letter since the August 2019 meeting, when the wording settled;
``data/cor_act_current.csv`` the latest figure for each act and fiscal year; ``data/cor_general_fund.csv`` the totals.
``scripts/refresh_cor_acts.py`` writes all three. Gains are positive, losses negative, $ millions.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
ESTIMATES = DATA / "cor_act_estimates.csv"
CURRENT = DATA / "cor_act_current.csv"
GENERAL_FUND = DATA / "cor_general_fund.csv"

MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
_LETTER_DATE = re.compile(rf"^\s*((?:{MONTHS}) \d{{1,2}}, 20\d\d)\s*$", re.M)
_PAGE_HEAD = re.compile(rf"\f\s*(?:The Honorable|Governor)[^\n]*\n(?:\s*\n)*\s*(?:{MONTHS}|Jan|Feb|Mar|Apr|Aug|Sept?|Oct|Nov|Dec)\.? \d{{1,2}}, 20\d\d\s*\n(?:\s*\n)*\s*Page \d+",
                        re.I)
_BULLET = re.compile(r"^\s*[•▪·●\uf0b7]\s*(?=Act\b)", re.M)
_PLAIN = re.compile(r"^\s{0,12}(?=Act \d+,? S{1,2}LH)", re.M)          # the August 2019 letter has no bullets
_ACT = re.compile(r"Act (\d+),? (S{1,2}LH) (20\d\d)")
_FUND_ROW = re.compile(r"^\s*(20\d\d)\s+\$?\s*([\d,]{9,})\s+(\(?-?[\d.]+\)?)\s*%", re.M)
_CLAUSE = re.compile(r"\b(?:estimated|expected|net|annual|projected)\b[^.$]{0,90}?\b(gain|loss|decline)(?:es|s)?\b"
                     r"|\b(gain|loss|decline) to the General Fund (?:is|of)\b", re.I)
_FY = r"(?:FYs? ?|fiscal years? )(20\d\d)"
_YEARLY = re.compile(rf"\$([\d,.]*\d) million,? (?:in|for) {_FY}(?! ?(?:-|–|to|through) ?(?:FY ?)?\d)", re.I)
_SPAN = re.compile(rf"\$([\d,.]*\d) million(?P<per> per year| annually| each year)?,? (?:to the General Fund,? )?"
                   rf"(?:in|for|from|between) {_FY} ?(?:-|–|to|through|and) ?(?:FY ?)?(20\d\d|\d\d)\b", re.I)
_EACH_YEAR = re.compile(r"\$([\d,.]*\d) million (?:per year|annually|each year)(?! ?(?:in|for|from|between) FY)", re.I)
_MONEY = re.compile(r"\$[\d,.]*\d (?:million|billion)")


@dataclass
class ActEstimate:
    act: str                                     # "Act 24, SLH 2026"
    part: int                                    # 1, or 2, 3 ... when a letter lists an act more than once
    about: str
    amounts: dict[int, float] = field(default_factory=dict)      # fiscal year -> $M
    review: str = ""


@dataclass
class Letter:
    letter_date: date
    general_fund: dict[int, tuple[int, float]]   # fiscal year -> ($ thousands, growth in percent)
    acts: list[ActEstimate]


class LetterError(ValueError):
    pass


def _number(s: str) -> float:
    return float(s.replace(",", ""))


def _amounts(text: str, forecast_years: list[int]) -> tuple[dict[int, float], str]:
    """The fiscal-year amounts in an act's paragraph, or none and why."""
    m = _CLAUSE.search(text)
    if not m:
        return {}, "no estimate sentence"
    start = text.rfind(". ", 0, m.start()) + 1
    tail = text[start:]
    words = {w.lower() for w in re.findall(r"\b(gain|loss|decline)(?:es|s)?\b(?= (?:to|due|is|per|from|in|for)\b)", tail, re.I)}
    words = {"loss" if w == "decline" else w for w in words}
    if len(words) != 1:
        return {}, "both a gain and a loss, or neither"
    sign = 1.0 if words == {"gain"} else -1.0
    out: dict[int, float] = {}
    used = 0
    for s in _SPAN.finditer(tail):
        first, last = int(s[3]), int(s[4]) if len(s[4]) == 4 else int(s[3][:2] + s[4])
        if not (s["per"] or re.search(r"\bannual\b", tail[:s.start()], re.I)):
            return {}, "a figure for several years that does not say whether it is per year"
        if not first < last <= first + 15:
            return {}, f"odd span of years, {first} to {last}"
        used += 1
        for fy in range(first, last + 1):
            out[fy] = sign * _number(s[1])
    for y in _YEARLY.finditer(tail):
        fy = int(y[2])
        if fy in out:
            return {}, f"FY {fy} has two figures"
        used += 1
        out[fy] = sign * _number(y[1])
    each = _EACH_YEAR.findall(tail)
    if not out and len(each) == 1:               # "$10 million per year": every year the letter forecasts
        used += 1
        out = {fy: sign * _number(each[0]) for fy in forecast_years}
    if used != len(_MONEY.findall(tail)):
        return {}, f"{len(_MONEY.findall(tail))} dollar figures, {used} placed in a fiscal year"
    return dict(sorted(out.items())), ""


def parse_letter(text: str) -> Letter:
    dated = _LETTER_DATE.search(text)
    if not dated:
        raise LetterError("no letter date")
    rows = _FUND_ROW.findall(text)
    printed = [int(r[0]) for r in rows]
    years = list(range(printed[0], printed[0] + len(rows))) if rows else []
    # Three letters (September 2024 to May 2025) print FY 2030 as "2020"; one slip in a run of years is read as the year it is.
    if len(rows) < 5 or sum(a != b for a, b in zip(printed, years, strict=True)) > 1:
        raise LetterError(f"General Fund table not read (fiscal years {printed})")
    fund = {fy: (int(_number(k)), -abs(float(g.strip("()-"))) if g[0] in "(-" else float(g))
            for fy, (_, k, g) in zip(years, rows, strict=True)}
    body = _PAGE_HEAD.sub("\n", text).replace("\f", "\n")
    body = re.split(r"\n\s*(?:The Department of Taxation has prepared|Please advise us)", body)[0]
    cuts = [m.start() for m in (list(_BULLET.finditer(body)) or _PLAIN.finditer(body))] + [len(body)]
    acts: list[ActEstimate] = []
    for a, b in zip(cuts, cuts[1:], strict=False):
        block = re.split(r"\n\s*\n\s*(?=(?:The|In) (?:Council|addition))", body[a:b])[0]
        para = re.sub(r"\s+", " ", block).strip(" •▪·●\uf0b7")
        name = _ACT.match(para)
        if not name:
            continue
        act = f"Act {name[1]}, {name[2]} {name[3]}"
        amounts, why = _amounts(para, sorted(fund))
        about = para[name.end():].strip(" ,")
        acts.append(ActEstimate(act, 1 + sum(x.act == act for x in acts), about[:160].rsplit(" ", 1)[0], amounts,
                                f"{why}: {para}" if why else ""))
    return Letter(datetime.strptime(dated[1], "%B %d, %Y").date(), fund, acts)
