"""The copy of the records and the code that the staff hub answers from.

    python -m tax_law export-hub ~/repos/staff-updates-internal

The hub is JavaScript on Cloudflare and cannot run this package, so it holds the data and a small port of the lookup
(``assets/taxlaw.js`` there). What takes work is done here: the values in words, the word index, the words people say.
``dev/fixtures/taxlaw_golden.json`` holds this side's own answers; the hub's test fails if its answers differ by a letter.
Run it, and the hub's tests, whenever the records, the code or ``find`` changes.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

from tax_law import code, find, quiz
from tax_law.corpus import FIRST_TAX_YEAR, LATEST_SESSION
from tax_law.words import LABELS, cite

#: The last year the hub can be asked about. Nothing now in law changes after ``find.HORIZON``.
LAST = 2040
MORE = ["solar credit", "GET on groceries", "short-term rental", "235-51", "how do I get a refund", "zebra", "", "HRS §247-2(a)", "Oʻahu film credit",
        "what's the car's surcharge?", "federal and state EITC", "cigarettes and vaping", "taxes taxed"]


def _run(rid: str, first: int, last: int, r) -> dict:
    out = {"from": first, "to": last, "said": find.said(rid, first, r)}
    if r:
        out |= {"cite": cite(r), "use": find.USE[r.model], "sources": find.sources(r), "note": r.note}
    return out


def records() -> dict:
    words = find._record_words()
    return {"session": LATEST_SESSION, "exported": f"{dt.date.today():%Y-%m-%d}", "first": FIRST_TAX_YEAR, "last": LAST, "horizon": find.HORIZON,
            "sayings": [[k, find.SAYINGS[k]] for k in sorted(find.SAYINGS, key=len, reverse=True)],
            "outside": list(find.OUTSIDE.items()), "stop": sorted({find._stem(w) for w in find._STOP}), "common": sorted(find._COMMON),
            "provisions": [{"id": rid, "label": label, "name": sorted(words[rid][0]), "rest": sorted(words[rid][1]),
                            "sections": list(find.sections_of(rid)), "cited": find.cited(rid),
                            "runs": [_run(rid, a, b, r) for a, b, r in find.runs(rid, FIRST_TAX_YEAR, LAST)]} for rid, label in LABELS.items()]}


def index() -> dict[str, dict]:
    """The word index in small files, because the hub has 10 ms of CPU for a request and reading JSON is most of it.

    ``sections`` has each section with its length and the words of its heading; ``w-<letter>`` the words that start with it,
    each with ``[position in sections, times, position, times, ...]``.
    """
    times, length, names = find.index()
    at = {n: i for i, n in enumerate(length)}
    out: dict[str, dict] = {"sections": {"sections": list(length), "length": list(length.values()), "names": [sorted(names[n]) for n in length]}}
    for w, where in sorted(times.items()):
        out.setdefault(f"w-{w[0]}", {})[w] = [x for n, t in where.items() for x in (at[n], t)]
    return out


def section(s: code.Section) -> dict:
    """A section with the later acts that change it, and those that add a section to its chapter."""
    return {"number": s.number, "heading": s.heading, "status": s.status, "url": s.url, "text": s.text,
            "acts": [{"name": a.name, "url": a.url, "effective": a.effective, "text": a.text} for a in code.amended_by(s.number)],
            "adds": [{"name": a.name, "text": a.text[:160]} for a in code.amendments() if s.chapter in a.adds]}


def golden() -> dict:
    asked = [(q["ask"], q["year"]) for q in quiz.questions()] + [(q, 2027) for q in MORE]
    texts = [("237-24.3", "food"), ("235-51(a)", None), ("247-2", None), ("235-7", "pension"), ("235-110.91", None), ("235-55.75", "zebra")]
    return {"answers": [{"ask": q, "year": y, "answer": find.answer(q, y)} for q, y in asked],
            "texts": [{"section": n, "word": w, "text": find.section_text(n, w)} for n, w in texts]}


def write(hub: Path) -> list[Path]:
    if not (hub / "functions" / "api" / "mcp.js").exists():
        raise FileNotFoundError(f"{hub} is not a checkout of the staff hub")
    data = hub / "data" / "tax-law"
    files = {data / "records.json": records(), hub / "dev" / "fixtures" / "taxlaw_golden.json": golden()}
    files |= {data / "index" / f"{name}.json": part for name, part in index().items()}
    # "235-81 to 235-89" is one entry in the code, and repealed; nobody asks for it by that name
    files |= {data / "sections" / f"{s.number}.json": section(s) for s in code.sections().values() if " " not in s.number}
    for old in data.rglob("*.json"):
        if old not in files:
            old.unlink()                                       # a section or a word this export no longer has
    for path, content in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(content, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    return list(files)
