"""The tax department's own words: information releases, announcements, letter rulings and administrative rules.

Guidance says how the department reads the law. It is not the law, and an old release can rest on a statute since amended,
so every answer shows the date, what replaced it when the department says so, and ranks below the statute.
"""
from __future__ import annotations

import dataclasses
import re
from functools import cache

from tax_law import code, find
from tax_law.corpus import TEXT, LawError
from tax_law.search import Index

FOLDER = TEXT / "guidance"
KINDS = {"tir": "Tax Information Release", "announcement": "Tax Announcement", "letter": "Letter Ruling", "rule": "Administrative Rule"}
SHORT = {"tir": "TIR", "announcement": "Announcement", "letter": "Letter Ruling", "rule": "HAR §"}
RULES_THROUGH = "The rules are the department's unofficial compilation as of December 31, 2025; rules adopted in 2026 are in its announcements."
_NUMBER = r"(?:no\.?\s*)?(\d{2,4}-\d{1,2})\b"
_NAMED = {"tir": re.compile(rf"(?:\btir|tax information releases?)\s*{_NUMBER}", re.I),
          "announcement": re.compile(rf"\bann(?:ouncement)?\.?\s*{_NUMBER}", re.I),
          "letter": re.compile(rf"\bletter(?: ruling)?\s*{_NUMBER}", re.I),
          "rule": re.compile(r"\b(18-2\d\d[A-Z]?-[\d.]+(?:-[\d.]*\d)?)", re.I)}
_ASKS = re.compile(r"announcement|\btir\b|information release|guidance|administrative rule|letter ruling|department of taxation|dotax|\bhar\b", re.I)
_GONE = re.compile(r"supersed|obsolete|revoked|rescinded", re.I)


@dataclasses.dataclass(frozen=True)
class Document:
    kind: str
    number: str
    title: str
    url: str
    text: str

    @property
    def key(self) -> str:
        return f"{self.kind} {self.number}"

    @property
    def name(self) -> str:
        return f"HAR §{self.number}" if self.kind == "rule" else f"{SHORT[self.kind]} {self.number}"

    @property
    def year(self) -> int | None:
        found = re.findall(r"\b((?:19|20)\d\d)\)", self.title)
        return int(found[-1]) if found else None


@cache
def documents() -> dict[str, Document]:
    out = {}
    for kind in KINDS:
        for s in code.read(FOLDER / f"{kind}.txt"):
            d = Document(kind, s.number, s.heading, s.url, s.text)
            out[d.key] = d
    return out


@cache
def replaced() -> dict[str, str]:
    """``{key: what the department says replaced it}``: from its index, and from a later release that says it supersedes one."""
    out = {}
    for d in documents().values():
        if d.kind != "rule" and (m := _GONE.search(d.title)):
            out[d.key] = d.title[m.start():].split(" (")[0]
        if d.kind == "tir":
            for m in re.finditer(rf"\bsupersedes\s+(?:and replaces\s+)?(?:TIR|Tax Information Release)\s+{_NUMBER}", d.text, re.I):
                if f"tir {m[1]}" in documents() and m[1] != d.number:
                    out.setdefault(f"tir {m[1]}", f"superseded by TIR {d.number}")
    return out


@cache
def citing() -> dict[str, tuple[str, ...]]:
    """``{section of the tax code: documents that name it}``, newest first."""
    out: dict[str, list[str]] = {}
    for d in documents().values():
        for n in set(code._SECTION.findall(d.text if d.kind != "rule" else re.sub(r"18-2", "", d.text))):
            if n in code.sections():
                out.setdefault(n, []).append(d.key)
    newest = {k: d.year or 0 for k, d in documents().items()}
    return {n: tuple(sorted(keys, key=lambda k: (k in replaced(), -newest[k], k))) for n, keys in out.items()}


@cache
def _index() -> Index:
    return Index((k, d.title, d.text) for k, d in documents().items())


def named(question: str) -> list[str]:
    """Documents a question names: "TIR 2026-05", "Announcement 2026-06", "18-237-13-03"."""
    return [k for kind, p in _NAMED.items() for m in p.findall(question) if (k := f"{kind} {m.upper()}") in documents()]


#: Words that say where to look, or that something changed, not what about.
_SETTING = set(find._tokens("tir announcement guidance dotax department taxation information release letter ruling administrative rule say change new"))


def _words(question: str) -> list[str]:
    return [w for w in find._question(question) if w not in _SETTING]


def _together(words: list[str], text: str) -> float:
    """How many neighbours in the question also stand near each other in the text: "earned income" is not "income ... earned"."""
    pairs = list(zip(words, words[1:], strict=False))
    said = " ".join(find._tokens(text))
    return sum(bool(re.search(rf"\b{re.escape(a)} (?:\w+ ){{0,1}}{re.escape(b)}\b", said)) for a, b in pairs) / len(pairs) if pairs else 1.0


def search(question: str, limit: int = 4) -> list[str]:
    """Documents by name, by the section they cite, or by words: a close match first, and of those the later ones."""
    if keys := named(question):
        return keys[:limit]
    if numbers := [n for n in code._SECTION.findall(question) if n in citing()]:
        return list(dict.fromkeys(k for n in numbers for k in citing()[n]))[:limit]
    words, docs = _words(question), documents()
    scores = _index().scores(words)
    asked = {int(y) for y in re.findall(r"\b(?:19|20)\d\d\b", question)}
    newest = max(d.year or 0 for d in docs.values())

    def weight(k: str) -> float:
        share, close = scores[k]
        # rules stay in force until amended; a release is less likely to fit the law the older it is
        age = 5 if docs[k].kind == "rule" else newest - (docs[k].year or 1990)
        return close * share * (1 / (1 + age / 20)) * (1.5 if docs[k].year in asked else 1) * (0.4 if k in replaced() else 1)

    near = sorted(scores, key=lambda k: -weight(k))[:40]
    final = {k: weight(k) * (0.5 + _together(words, docs[k].title + " " + docs[k].text)) for k in near}
    return sorted(near, key=lambda k: -final[k])[:limit]


def unknown(question: str) -> list[str]:
    """Words of the question that no document uses."""
    return [w for w in _words(question) if w not in _index().times and not any(w in n for n in _index().names.values())]


def _line(d: Document) -> str:
    return f"* {d.name} {d.title}  {d.url}" + (f"\n  REPLACED, per the department: {replaced()[d.key]}" if d.key in replaced() else "")


def answer(question: str) -> str:
    words = find._question(question)
    out = ["## Tax department guidance (how the department reads the law; older items may rest on a statute since changed)"]
    for k in search(question):
        d = documents()[k]
        out += [_line(d), f"  {find._snippet(d.text, words) if words else d.text[:200]}"]
    if len(out) > 1 and not named(question) and (absent := unknown(question)):
        out.insert(1, f"No document held uses: {', '.join(absent)}. Those below match the other words only.")
    if len(out) == 1:
        if not _ASKS.search(question):
            return ""
        out.append("No document held has these words.")
    return "\n".join(out)


def on_section(number: str, limit: int = 8) -> str:
    """The guidance that names a section of the tax code."""
    keys = citing().get(code.base(number), ())
    if not keys:
        return ""
    more = f"\n({len(keys) - limit} more)" if len(keys) > limit else ""
    return "## Tax department guidance that names this section, newest first\n" + "\n".join(_line(documents()[k]) for k in keys[:limit]) + more


def document_text(key: str, word: str | None = None) -> str:
    try:
        d = documents()[key]
    except KeyError:
        raise LawError(f"no guidance document {key!r}") from None
    kept = [p for p in d.text.split("\n") if not word or word.lower() in p.lower()]
    return "\n".join([_line(d)[2:], "The department's guidance, not the statute." + (" " + RULES_THROUGH if d.kind == "rule" else ""), "", "\n".join(kept) or f"(no line holds {word!r})"])
