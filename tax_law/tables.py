"""Bracket tables read from the text of HRS §235-51, codified or as an act amends it."""
from __future__ import annotations

import re

#: Filing status -> the words that open its subsection of §235-51.
OPENERS = {
    "married_filing_jointly": "There is hereby imposed on the taxable income of every: (1) Taxpayer who files a joint return",
    "head_of_household": "There is hereby imposed on the taxable income of every head of a household",
    "single": "There is hereby imposed on the taxable income of (1) every unmarried individual",
}
_HEADING = re.compile(r"In the case of any taxable year beginning after December 31, (\d{4}):")
_ROW = re.compile(r"Over \$([\d,]+)(?: but)? \$[\d,.]+ plus ([\d.]+) ?%")
_FIRST = re.compile(r"Not over \$([\d,]+) ([\d.]+) ?%")


def in_force(text: str) -> str:
    """The text an act leaves: [bracketed] matter is repealed."""
    while True:
        out = re.sub(r"\[[^\[\]]*\]", " ", text)
        if out == text:
            return re.sub(r"\s+", " ", text)
        text = out


def brackets(text: str, status: str, after: int) -> list[list[float]]:
    """``[[floor, rate %], ...]`` of the table for taxable years beginning after December 31, ``after``."""
    text = in_force(text)
    start = text.find(OPENERS[status])
    if start < 0:
        raise ValueError(f"no {status} subsection in the text")
    end = text.find("There is hereby imposed", start + 10)
    parts = _HEADING.split(text[start:] if end < 0 else text[start:end])
    found = {int(y): body for y, body in zip(parts[1::2], parts[2::2], strict=True)}
    if after not in found:
        raise ValueError(f"no {status} table for years after {after}; have {sorted(found)}")
    body = found[after]
    first = _FIRST.search(body)
    rows = [[float(f.replace(",", "")), float(r)] for f, r in _ROW.findall(body)]
    if first is None or not rows or rows[0][0] != float(first.group(1).replace(",", "")):
        raise ValueError(f"the {status} table for years after {after} does not read as a schedule")
    ceilings = [float(x.replace(",", "")) for x in re.findall(r"(?:Not|not) over \$([\d,]+)", body)]
    if ceilings != [f for f, _ in rows]:      # each bracket starts where the one below ends, so no row was missed
        raise ValueError(f"the {status} table for years after {after} has a gap")
    return [[0.0, float(first.group(2))], *rows]
