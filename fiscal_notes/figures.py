"""Percent, dollar and year figures in bill language, as digits or as the statute spells them.

Every function works on text whose [bracketed] (repealed) characters have been blanked out in
place (:func:`mask_repealed`), so positions found here are positions in the original.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_UNITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
          "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_TENS = ["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def _alt(words: list[str]) -> str:
    return "|".join(sorted(words, key=len, reverse=True))


_WORD = (rf"(?:(?:{_alt(_UNITS[1:10])})[\s-]+hundred|a\s+hundred|"
         rf"(?:{_alt(_TENS)})(?:[\s-]+(?:{_alt(_UNITS[1:10])}))?|{_alt(_UNITS)})")
_FRACTION = r"(?:one[\s-]+half|a[\s-]+half|half|one[\s-]+(?:quarter|fourth)|three[\s-]+(?:quarters|fourths))"
_DIGITS = r"(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)"
_UNIT = r"(?:%|per[\s-]?cent(?:um)?\b|(?:percentage[\s-]+)?points?\b)"

#: a percent or percentage-point figure
_PERCENT = re.compile(
    rf"(?<![\w.,$])(?:"
    rf"(?P<digits>{_DIGITS})[\s-]*"
    rf"|(?P<word>{_WORD})(?:\s+and\s+(?P<andfrac>{_FRACTION}))?[\s-]+"
    rf"|(?P<frac>{_FRACTION})(?:\s+of)?(?:\s+(?:a|one))?[\s-]+"
    rf"|(?P<article>a|an)(?:\s+(?:additional|full))?\s+(?=percentage)"
    rf"){_UNIT}", re.IGNORECASE)
#: "from 13 to 14 per cent": the first number has no unit of its own
_PAIR = re.compile(rf"\b(?:from|between)\s+(?P<first>{_DIGITS})\s+(?:to|and)\s+(?={_DIGITS}\s*{_UNIT})", re.IGNORECASE)

_SCALE = {"thousand": 1e3, "k": 1e3, "million": 1e6, "m": 1e6, "billion": 1e9}
_DOLLAR = re.compile(
    rf"\$\s?(?P<digits>{_DIGITS})(?:\s?(?P<scale>thousand|million|billion|[km]\b))?"
    rf"(?:\s?[-\u2013/]\s?(?P<digits2>\d{{1,3}}(?:,\d{{3}})+))?", re.IGNORECASE)
_DOLLAR_WORDS = re.compile(
    rf"\b(?P<word>{_WORD})\s+(?P<scale>thousand|million|billion)\s+dollars\b", re.IGNORECASE)


@dataclass(frozen=True)
class Figure:
    kind: str       # "percent" or "dollar"
    value: float
    start: int
    end: int
    shown: str


def _word_value(word: str) -> float:
    parts = re.split(r"[\s-]+", word.lower())
    if parts[-1] == "hundred":
        return 100.0 * (1 if parts[0] == "a" else _UNITS.index(parts[0]))
    total = 0.0
    for p in parts:
        total += (_TENS.index(p) + 2) * 10 if p in _TENS else _UNITS.index(p)
    return total


def _fraction_value(frac: str) -> float:
    f = frac.lower()
    if "half" in f:
        return 0.5
    return 0.75 if "three" in f else 0.25


def figures(text: str) -> list[Figure]:
    out: list[Figure] = []
    for m in _PERCENT.finditer(text):
        if m["digits"]:
            value = float(m["digits"].replace(",", ""))
        elif m["word"]:
            value = _word_value(m["word"]) + (_fraction_value(m["andfrac"]) if m["andfrac"] else 0.0)
        elif m["frac"]:
            value = _fraction_value(m["frac"])
        else:
            value = 1.0
        out.append(Figure("percent", value, m.start(), m.end(), m[0]))
    for m in _PAIR.finditer(text):
        out.append(Figure("percent", float(m["first"].replace(",", "")), m.start("first"), m.end("first"), m["first"]))
    for m in _DOLLAR.finditer(text):
        scale = _SCALE.get((m["scale"] or "").lower(), 1.0)
        value = float(m["digits"].replace(",", "")) * scale
        out.append(Figure("dollar", value, m.start(), m.end("scale") if m["scale"] else m.end("digits"),
                          text[m.start():m.end("scale") if m["scale"] else m.end("digits")]))
        if m["digits2"]:
            out.append(Figure("dollar", float(m["digits2"].replace(",", "")) * scale,
                              m.start("digits2"), m.end("digits2"), "$" + m["digits2"]))
    for m in _DOLLAR_WORDS.finditer(text):
        out.append(Figure("dollar", _word_value(m["word"]) * _SCALE[m["scale"].lower()], m.start(), m.end(), m[0]))
    return sorted(out, key=lambda f: f.start)


def has(found: list[Figure], kind: str, value: float) -> bool:
    return any(f.kind == kind and abs(f.value - value) < 1e-6 for f in found)


def collapse(text: str) -> str:
    return " ".join(text.split())


def mask_repealed(text: str) -> str:
    """``text`` with every matched [bracketed] span replaced by spaces, same length."""
    chars, stack = list(text), []
    for i, c in enumerate(text):
        if c == "[":
            stack.append(i)
        elif c == "]" and stack:
            start = stack.pop()
            chars[start:i + 1] = " " * (i + 1 - start)
    return "".join(chars)


def sentences(text: str) -> list[tuple[int, int]]:
    """(start, end) of each sentence or clause ending in a period or semicolon."""
    out, start = [], 0
    for m in re.finditer(r"(?<=[.;!?])\s+(?=[\"'(A-Z\[])", text):
        out.append((start, m.start()))
        start = m.end()
    out.append((start, len(text)))
    return out


def years_supported(text: str) -> set[int]:
    """The first tax years a date in ``text`` can support."""
    out = {int(y) for y in re.findall(r"(?<![\d,$.])((?:19|20)\d\d|3000)(?![\d%]|,\d)", text)}
    out |= {int(y) + 1 for y in re.findall(r"December\s+31,?\s+(\d{4})", text, re.IGNORECASE)}
    return out
