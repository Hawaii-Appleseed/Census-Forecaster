"""Turn the counties' ordinances and the tax department's guidance, saved from their sites, into the texts kept here.

    python -m tax_law gather counties <folder>     # honolulu.txt, maui.txt, kauai.txt, hawaii.txt as saved from the four codes
    python -m tax_law gather guidance <folder>     # index.json and the documents, each as text
    python -m tax_law gather rules <folder>        # 231.txt, 235.txt, 237.txt, 237D.txt, 238.txt

It reads files and never the web: the county sites refuse plain downloads, so a person's browser saves them. README.md says
where each comes from and how it is saved. Every file it writes is a header, then sections in the form ``code.py`` reads.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from tax_law.corpus import TEXT, squash

COUNTY, GUIDANCE = TEXT / "county", TEXT / "guidance"
URLS = {
    "honolulu": "https://codelibrary.amlegal.com/codes/honolulu/latest/honolulu/0-0-0-5451",
    "maui": "https://library.municode.com/hi/county_of_maui/codes/code_of_ordinances?nodeId=TIT3REFI_CH3.48REPRTA",
    "kauai": "https://ecode360.com/42666953",
    "hawaii": "https://www.hawaiicounty.gov/our-county/legislative/office-of-the-county-clerk/county-code",
}
#: Lines the sites add around the ordinances.
_BUTTONS = re.compile(r"^(modified|SHARE LINK TO SECTION|PRINT SECTION|DOWNLOAD \(DOCX\).*|EMAIL SECTION|COMPARE VERSIONS|EXPAND)$")
_MARK = re.compile(r"^\(?[0-9A-Za-z]{1,4}[.)]$")


def _lines(text: str) -> str:
    """Spaces collapsed, empty lines dropped, and an outline mark on its own line joined to the words it marks."""
    out: list[str] = []
    for line in (squash(x) for x in text.replace("\ufeff", "").splitlines()):
        if line and not _BUTTONS.match(line):
            if out and _MARK.match(out[-1]):
                out[-1] += " " + line
            else:
                out.append(line)
    return "\n".join(out)


def _longest(found: list[tuple[str, str, str, str]]) -> list[tuple[str, str, str, str]]:
    """One entry per number. Contents lists repeat a section's heading, so the entry with the most text is the section."""
    best: dict[str, tuple[str, str, str, str]] = {}
    for number, heading, url, text in found:
        if number not in best or len(text) > len(best[number][3]):
            best[number] = (number, heading, url, text)
    return sorted(best.values(), key=lambda s: [(int(n or 0), a) for n, a in re.findall(r"(\d*)([A-Z]*)", s[0]) if n or a])


def _split(text: str, head: re.Pattern, url: str) -> list[tuple[str, str, str, str]]:
    at = list(head.finditer(text))
    ends = [m.start() for m in at[1:]] + [len(text)]
    return [(m[1], squash(m[2]).rstrip("."), url, _lines(text[m.end():end])) for m, end in zip(at, ends, strict=True)]


def honolulu(raw: str) -> list[tuple[str, str, str, str]]:
    out = []
    for page in re.split(r"^@@ ", raw, flags=re.M)[1:]:
        url, body = page.split("\n", 1)
        body = body.split("\nDisclaimer: This Code of Ordinances")[0]
        out += _split(body, re.compile(r"^§ (8-\d+\.\d+[A-Z]?)\s+(.+)$", re.M), url)
    return _longest(out)


def kauai(raw: str) -> list[tuple[str, str, str, str]]:
    out = []
    for page in re.split(r"^@@ ", raw, flags=re.M)[1:]:
        url, body = page.split("\n", 1)
        body = body.split("By using eCode360 you agree")[0]
        out += _split(body, re.compile(r"^§\s*(5A-\d+A?\.\d+)\s*\n(.+)$", re.M), url)
    return _longest(out)


def maui(raw: str) -> list[tuple[str, str, str, str]]:
    body = raw.rsplit("Chapter 3.49 - SPECIAL", 1)[0]
    return _longest(_split(body, re.compile(r"^(3\.48\.\d+) - (.+)$", re.M), URLS["maui"]))


def hawaii(raw: str) -> list[tuple[str, str, str, str]]:
    junk = (r"^\[page \d+\]$", r"^.*UNOFFICIAL ADVANCE SHEET.*$", r"^.*\bSUPP\. \d+ \(\d+-\d{4}\).*$", r"^\s*REAL PROPERTY TAXES\s+§ 19-.*$",
            r"^\s*§ 19-\S+\s+HAWAI.I COUNTY CODE\s*$", r"^\s*19-\d+\s*$")
    for pattern in junk:
        raw = re.sub(pattern, "", raw, flags=re.M)
    return _longest(_split(raw, re.compile(r"^\s*Section (19-\d+(?:\.\d+)?)\.\s+(.+)$", re.M), URLS["hawaii"]))


def rules(raw: str, chapter: str) -> list[tuple[str, str, str, str]]:
    title = {"231": "ADMINISTRATION OF TAXES", "235": "INCOME TAX LAW", "237": "GENERAL EXCISE TAX LAW",
             "237D": "TRANSIENT ACCOMMODATIONS TAX", "238": "USE TAX LAW"}[chapter]
    raw = re.sub(rf"^.*{title}.*$", "", raw, flags=re.M)                                     # page headings
    raw = re.sub(r"^(?=.*\d)[\s\d,.$%-]+$", "", raw, flags=re.M)                             # rows of the withholding tables
    # the margin names the statute a rule carries out: "HRS §237-13(3)   §18-237-13-03   Tax upon contractors. (a) ..."
    head = re.compile(rf"^(?:\s*HRS\s+§+\s?\S+)?\s*§\s?(18-{chapter}-[\d.]+(?:-[\d.]+\d)?)\s+(?!to\b)([^\n]+)$", re.M)
    out = []
    for number, first, _, text in _split(raw, head, ""):
        whole = first + "\n" + text
        heading = re.split(r"\.\s|\.$|\n(?=\(a\))", whole, maxsplit=1)[0]
        out.append((number, squash(heading)[:160], f"https://files.hawaii.gov/tax/legal/har/har_{chapter.lower()}.pdf", whole))
    return [x for x in _longest(out) if len(x[3]) > 200 and "eserved" not in x[3][:40]]


def write(path: Path, header: str, found: list[tuple[str, str, str, str]], status: str = "in force") -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    parts = [header.strip() + "\n"]
    for number, heading, url, text in found:
        kind = "repealed" if re.match(r"\(?(reserved|repealed)", heading, re.I) else status
        parts.append(f"=== {number} | {heading.replace('|', '/')} | {kind} | {url}\n{text}\n")
    path.write_text("\n".join(parts), encoding="utf-8")
    return len(found)


def counties(folder: Path, saved: str) -> dict[str, int]:
    return {c: write(COUNTY / f"{c}.txt", f"URL: {URLS[c]}\nSaved: {saved}", globals()[c]((folder / f"{c}.txt").read_text(encoding="utf-8")))
            for c in URLS}


def all_rules(folder: Path, saved: str) -> int:
    found = [s for c in ("231", "235", "237", "237D", "238") for s in rules((folder / f"{c}.txt").read_text(encoding="utf-8"), c)]
    return write(GUIDANCE / "rule.txt", f"URL: https://tax.hawaii.gov/legal/taxlawandrules/\nSaved: {saved}", found)


def _letterhead(text: str) -> str:
    """Without the department's letterhead, which would make every document match "governor"."""
    top = re.search(r"(TAX INFORMATION RELEASE|TAX ANNOUNCEMENT|DEPARTMENT OF TAXATION ANNOUNCEMENT|ANNOUNCEMENT) NO", text[:4000], re.I)
    return text[top.start():] if top else text


def guidance(folder: Path, saved: str) -> dict[str, int]:
    """``index.json`` is a list of {kind, number, date, title, url, file}; ``file`` is the document as text."""
    out = {}
    index = json.loads((folder / "index.json").read_text(encoding="utf-8"))
    for kind in ("tir", "announcement", "letter"):
        found = []
        for d in (d for d in index if d["kind"] == kind):
            text = _lines(_letterhead((folder / d["file"]).read_text(encoding="utf-8", errors="replace")))
            found.append((d["number"], f"{d['title']} ({d['date']})", d["url"], text))
        out[kind] = write(GUIDANCE / f"{kind}.txt", f"URL: {index[0]['page']}\nSaved: {saved}", found)
    return out
