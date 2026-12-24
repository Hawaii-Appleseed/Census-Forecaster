"""Seven biennium budget books to one table of general fund lines by program.

    uv run --no-project --with pymupdf python -m state_spending.books BOOKS OCR CACHE [--links LINKS]

BOOKS holds ``<year>/<volume>.pdf`` and ``manifest.json``; OCR the output of ``vision.py``; CACHE keeps the text-layer words
between runs. LINKS ("title | url" per line) describes volumes the manifest does not list. Writes ``lines.csv``,
``totals.csv`` and ``books.csv`` to ``state_spending/data`` and applies the hand-settled figures in ``fixes.csv``.

Every cell is read twice. ``how`` says what settled each general fund figure: B both readings agree, S one reading
confirmed by the section's sum, R by the Requested Appropriations volume, D by the department total, U not settled.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
from statistics import median

from state_spending.pages import (
    COLUMNS,
    Word,
    fill_edges,
    header,
    header_edges,
    page_cells,
    request_rows,
    rows_of,
    sections,
    split_words,
)

DATA = Path(__file__).parent / "data"
YEARS = (2014, 2016, 2018, 2020, 2022, 2024, 2026)
SECTIONS = ("lease", "operating")          # capital is left out
RANK = "BSRDU"
GF = [f"gf{i + 1}" for i in range(COLUMNS)]
LINE_FIELDS = ["book", "dept", "program", "title", "page", *GF, "ps4", "op4", "lease4", "how"]
DEPARTMENTS = (  # (words in the volume's title, code); the first that matches
    ("Accounting", "AGS"), ("Agriculture", "AGR"), ("Attorney General", "ATG"), ("Budget and Finance", "BUF"),
    ("Business", "BED"), ("Commerce", "CCA"), ("Defense", "DEF"), ("Education", "EDN"), ("Lieutenant", "LTG"),
    ("Governor", "GOV"), ("Home", "HHL"), ("Human Resources", "HRD"), ("Human Services", "HMS"), ("Health", "HTH"),
    ("Labor", "LBR"), ("Land and Natural", "LNR"), ("Law Enforcement", "LAW"), ("Public Safety", "PSD"),
    ("Corrections", "PSD"), ("Taxation", "TAX"), ("Transportation", "TRN"), ("University", "UOH"), ("Subsidies", "SUB"),
)


def department(title: str) -> str | None:
    if title.startswith(("Requested", "Operating", "The ", "Appendix", "State ", "Tables")):
        return None
    return next((code for words, code in DEPARTMENTS if words in title), None)


# --- settling a figure -------------------------------------------------------------------------------------------------

def figure(reading: dict | None, section: str, k: int) -> int | None:
    """The general fund figure one reading prints; 0 for a blank cell, None when the reading lacks the page."""
    if reading is None:
        return None
    return reading.get(section, {}).get("funds", {}).get("GF", {}).get(k, 0)


def others_and_totals(readings: list[dict | None], section: str, k: int) -> tuple[set[int], set[int]]:
    """What the other funds add to, and what the section's total is said to be, over both readings."""
    others, totals = set(), set()
    for r in readings:
        part = (r or {}).get(section)
        if part is None:
            continue
        others.add(sum(v.get(k, 0) for name, v in part["funds"].items() if name != "GF"))
        if k in part["total"]:
            totals.add(part["total"][k])
        costs = sum(v.get(k, 0) for v in part["cost"].values())
        if costs:
            totals.add(costs)
    return others, totals or {0}


def settle(a: dict | None, b: dict | None, section: str, k: int, request: int | None = None) -> tuple[int, str]:
    """One general fund figure from two readings, by agreement, the section's sum, or the request volume."""
    x, y = figure(a, section, k), figure(b, section, k)
    if x is None and y is None:
        return 0, "U"
    if (x is None or y is None) and not (a or b or {}).get(section):
        return 0, "S"                                       # the only reading has no such section on the page
    if x == y:
        return x, "B"
    seen = [v for v in dict.fromkeys((y, x)) if v is not None]
    others, totals = others_and_totals([a, b], section, k)
    for tolerance in (0, 1) if k >= 4 else (0,):
        fits = [v for v in seen if any(abs(v + o - t) <= tolerance for o in others for t in totals)]
        if len(fits) == 1:
            return fits[0], "S"
        if fits:
            break
    if request is not None and request in seen:
        return request, "R"
    if request is not None and any(request + o == t for o in others for t in totals):
        return request, "R"
    return seen[0], "U"


def alternatives(a: dict | None, b: dict | None, section: str, k: int, request: int | None, value: int) -> set[int]:
    """Every other figure the page's own numbers could support for a cell."""
    others, totals = others_and_totals([a, b], section, k)
    found = {figure(a, section, k), figure(b, section, k), request} | {t - o for o in others for t in totals}
    return {v for v in found if v is not None and v >= 0} - {value}


def column4(a: dict | None, b: dict | None) -> dict[str, tuple[int, bool, set[int]]]:
    """ps4, op4, lease4 (all funds): the figure, whether agreement or arithmetic confirms it, and what else the page allows."""
    out = {}
    for name, section, line in (("ps4", "operating", "ps"), ("op4", "operating", None), ("lease4", "lease", None)):
        seen, checks = [], set()
        for r in (b, a):
            if r is None:
                continue
            part = r.get(section)
            if part is None:
                seen.append(0)
                continue
            costs = sum(v.get(3, 0) for v in part["cost"].values())
            funds = sum(v.get(3, 0) for v in part["funds"].values())
            if line:
                seen.append(part["cost"].get(line, {}).get(3, 0))
                rest = costs - seen[-1]
                checks |= {t - rest for t in (part["total"].get(3, 0), funds) if t}
            else:
                seen.append(part["total"].get(3, 0))
                checks |= {t for t in (costs, funds) if t}
        agreed = len(seen) == 2 and seen[0] == seen[1]
        backed = [v for v in seen if v in checks]
        value = backed[0] if backed else (seen or [0])[0]
        sure = agreed or bool(backed) or (not any(seen) and not checks)
        out[name] = (value, sure, {v for v in {*seen, *checks} if v >= 0} - {value})
    return out


def close_column4(extras: list[dict], total: int, name: str) -> bool:
    """Make the programs' ps4, op4 or lease4 add to the department's, by up to three figures their pages allow."""
    gap = total - sum(e[name][0] for e in extras)
    if not gap:
        return True
    swaps = [(e, v, v - e[name][0]) for e in extras for v in e[name][2]]
    for size in (1, 2, 3):
        fits = [c for c in combinations(swaps, size) if sum(w[2] for w in c) == gap and len({id(w[0]) for w in c}) == size]
        if len({tuple(sorted((id(e), v) for e, v, _ in c)) for c in fits}) == 1:
            for e, v, _ in fits[0]:
                e[name] = (v, True, set())
            return True
        if fits:
            return False
    return False


def tolerance(k: int, programs: int) -> float:
    """Columns 1-4 are dollars and add exactly; 5-8 are each program's figure rounded to thousands."""
    return 0 if k < 4 else programs / 2


def close_gap(programs: list[dict], total: int, k: int, limit: float) -> bool:
    """Make the programs add to the department total by one or two figures the pages support. True when they do."""
    gap = total - sum(p["gf"][k] for p in programs)
    if abs(gap) <= limit:
        return True
    swaps = [(p, s, v, v - p["cell"][s][k][0]) for p in programs for s in SECTIONS
             for v in alternatives(p["a"], p["b"], s, k, p["request"].get(s, {}).get(k), p["cell"][s][k][0])]
    printed = {id(p): {s: {figure(p["a"], s, k), figure(p["b"], s, k)} for s in SECTIONS} for p in programs}
    for size in (1, 2):
        fits = [c for c in combinations(swaps, size)
                if abs(gap - sum(w[3] for w in c)) <= limit and len({(id(w[0]), w[1]) for w in c}) == size]
        if len(fits) > 1:   # prefer figures a reading actually printed over ones only arithmetic suggests
            read = [c for c in fits if all(w[2] in printed[id(w[0])][w[1]] for w in c)]
            fits = read or fits
        if len(fits) == 1:
            for p, s, v, delta in fits[0]:
                p["cell"][s][k] = (v, "D")
                p["gf"][k] += delta
            return True
        if fits:
            return False
    return restore_dropped(programs, gap, k, limit)


def restore_dropped(programs: list[dict], gap: int, k: int, limit: float) -> bool:
    """Several general fund lines the recognition dropped at once: each is its section's total less the other funds, and
    the set taken must be the only one that adds to the department total."""
    found = []
    for p in programs:
        for s in SECTIONS:
            others, _ = others_and_totals([p["a"], p["b"]], s, k)
            totals = {r[s]["total"][k] for r in (p["a"], p["b"]) if r and k in r.get(s, {}).get("total", {})}
            value = p["cell"][s][k][0]
            if not value and len(others) == 1 and len(totals) == 1 and min(totals) - min(others) > 0:
                found.append((p, s, min(totals) - min(others)))
    if not found or len(found) > 18:
        return False
    fits = [c for size in range(1, len(found) + 1) for c in combinations(found, size)
            if abs(gap - sum(v for _, _, v in c)) <= limit]
    if len(fits) != 1:
        return False
    for p, s, v in fits[0]:
        p["cell"][s][k] = (v, "D")
        p["gf"][k] += v
    return True


# --- reading a volume --------------------------------------------------------------------------------------------------

def text_words(job: tuple[Path, Path]) -> str:
    """Cache one PDF's text layer: page number -> {"size": [w, h], "words": [...]}, in the page as shown."""
    import pymupdf

    pdf, out = job
    if out.exists():
        return ""
    pages = {}
    with pymupdf.open(pdf) as doc:
        for n, page in enumerate(doc, 1):
            words = []
            for w in page.get_text("words"):
                r = pymupdf.Rect(w[:4]) * page.rotation_matrix
                words.append([round(r.x0, 1), round(r.y0, 1), round(r.x1, 1), round(r.y1, 1), w[4]])
            pages[n] = {"size": [page.rect.width, page.rect.height], "words": words}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(pages), encoding="utf-8")
    return f"cached {out.parent.name}/{out.name}"


def read_rows(cache: Path, ocr: Path) -> list[dict[int, list]]:
    """Both readings of a volume as [text, recognition], each page number -> printed rows."""
    text = json.loads(cache.read_text(encoding="utf-8"))
    seen = json.loads(ocr.read_text(encoding="utf-8")) if ocr.exists() else {}
    out: list[dict[int, list]] = [{}, {}]
    for n, page in text.items():
        width, height = page["size"]
        layers = [[Word(*w) for w in page["words"]],
                  [Word(b[0] * width, b[1] * height, b[2] * width, b[3] * height, b[4]) for b in seen.get(n, [])]]
        for i, words in enumerate(layers):
            words = [w for w in split_words(words) if w.y < 0.945 * height]        # below is the page number
            if words:
                out[i][int(n)] = rows_of(words)
    return out


def templates(books: list[dict[int, list]], year: int, program_pages: bool = True) -> list[dict[int, float]]:
    """The usual right edge of each year column in each reading of a volume."""
    out = []
    for pages in books:
        found: dict[int, list[float]] = {}
        for rows in pages.values():
            if program_pages and header(rows) is None:
                continue                                    # other reports have year headers elsewhere
            for col, x in header_edges(rows, year).items():
                found.setdefault(col, []).append(x)
        out.append({c: median(v) for c, v in found.items()})
    return [other | mine for mine, other in zip(out, out[::-1], strict=True)]


def read_volume(job: tuple[int, str, Path, Path]) -> tuple[dict | None, list[dict]]:
    """The department's totals entry and its programs, each with both readings' sections."""
    year, volume, cache, ocr = job
    books = read_rows(cache, ocr)
    usual = templates(books, year)
    entries: dict[str, dict] = {}
    started = False
    for n in sorted(books[0].keys() | books[1].keys()):
        heads = [header(pages[n]) if n in pages else None for pages in books]
        found = [h for h in (heads[1], heads[0]) if h]
        if not found:
            continue
        program = next((h.program for h in found if h.program), None)
        if program:
            started = True
        elif any(h.structure for h in found) or started:
            started = True
            continue                                        # a roll-up by program area
        key = program or ""
        entry = entries.setdefault(key, {"program": key, "page": n, "title": "", "rows": [[], []], "have": [False, False]})
        titles = [h.title for h in (found if year < 2018 else found[::-1]) if h.title]   # later text layers are exact
        title = next((t for t in titles if t == t.upper()), "".join(titles[:1]).upper())
        entry["title"] = entry["title"] or re.sub("[·•]", "-", title).replace("HEAL TH", "HEALTH").replace("OPERA TING", "OPERATING")
        for i, pages in enumerate(books):
            if n not in pages:
                continue
            edges = fill_edges(header_edges(pages[n], year), usual[i])
            if len(edges) < 2:
                continue
            entry["have"][i] = True
            entry["rows"][i] += page_cells(pages[n], edges)
    for entry in entries.values():
        entry["a"], entry["b"] = (sections(r) if have else None for r, have in zip(entry.pop("rows"), entry.pop("have"), strict=True))
    return entries.pop("", None), list(entries.values())


def read_request(job: tuple[int, str, Path, Path]) -> list[dict]:
    """Each reading of the Requested Appropriations volume: program -> section -> {2: n, 3: n}."""
    year, volume, cache, ocr = job
    books = read_rows(cache, ocr)
    usual = templates(books, year, program_pages=False)
    out = []
    for i, pages in enumerate(books):
        state: dict = {"out": {}}
        for n in sorted(pages):
            edges = header_edges(pages[n], year) or usual[i]
            if len(edges) >= 2:
                request_rows(page_cells(pages[n], edges), state)
        out.append(state["out"])
    return out


def requested(readings: list[dict], a: dict | None, b: dict | None, program: str) -> dict:
    """The request volume's figures for a program: what both its readings print, or one that the program page shares."""
    out: dict[str, dict[int, int]] = {}
    for section in SECTIONS:
        for k in (2, 3):
            seen = [r.get(program, {}).get(section, {}).get(k) for r in readings]
            page = {figure(a, section, k), figure(b, section, k)}
            agreed = seen[0] if seen[0] == seen[1] else None
            value = next((v for v in seen if v is not None and v in page), agreed)
            if value is not None:
                out.setdefault(section, {})[k] = value
    return out


def settle_entry(entry: dict, request: dict) -> None:
    entry["request"] = request
    entry["cell"] = {s: [settle(entry["a"], entry["b"], s, k, request.get(s, {}).get(k)) for k in range(COLUMNS)]
                     for s in SECTIONS}
    entry["gf"] = [sum(entry["cell"][s][k][0] for s in SECTIONS) for k in range(COLUMNS)]


def worst(entry: dict, k: int) -> str:
    return max((entry["cell"][s][k][1] for s in SECTIONS), key=RANK.index)


# --- the whole thing ---------------------------------------------------------------------------------------------------

def volumes(books: Path, links: Path | None) -> list[dict]:
    listed = json.loads((books / "manifest.json").read_text(encoding="utf-8"))
    have = {(v["book"], v["volume"]) for v in listed}
    for line in links.read_text(encoding="utf-8").splitlines() if links else []:
        title, _, url = line.partition(" | ")
        m = re.search(r"/(\d\d)\.-[^/]*FB27-29[^/]*\.pdf$", url)
        if m and (2026, m.group(1)) not in have:
            listed.append({"book": 2026, "volume": m.group(1), "title": title.strip(), "url": url.strip()})
    out = []
    for v in listed:
        pdf = books / str(v["book"]) / f"{v['volume']}.pdf"
        dept = department(v["title"])
        if v["book"] not in YEARS or not (dept or v["title"].startswith("Requested")) or not pdf.exists():
            continue
        digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
        if v.get("sha256", digest) != digest:
            raise SystemExit(f"{v['book']}/{v['volume']}.pdf is not the file the manifest lists")
        out.append({"book": v["book"], "volume": v["volume"], "title": v["title"], "url": v["url"], "sha256": digest,
                    "dept": dept, "pdf": pdf})
    return sorted(out, key=lambda v: (v["book"], v["volume"]))


def fixes() -> list[dict]:
    path = DATA / "fixes.csv"
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write(name: str, fields: list[str], rows: list[dict]) -> None:
    with (DATA / name).open("w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, fields, extrasaction="ignore", lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def main(argv: list[str]) -> int:
    links = None
    if "--links" in argv:
        i = argv.index("--links")
        links, argv = Path(argv[i + 1]), argv[:i] + argv[i + 2:]
    books, ocr, cache = map(Path, argv)
    listed = volumes(books, links)
    jobs = [(v["book"], v["volume"], cache / str(v["book"]) / f"{v['volume']}.json",
             ocr / str(v["book"]) / f"{v['volume']}.json") for v in listed]
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(text_words, [(v["pdf"], j[2]) for v, j in zip(listed, jobs, strict=True)]))
        requests = {j[0]: r for v, j, r in zip(
            [v for v in listed if not v["dept"]], [j for v, j in zip(listed, jobs, strict=True) if not v["dept"]],
            pool.map(read_request, [j for v, j in zip(listed, jobs, strict=True) if not v["dept"]]), strict=True)}
        depts = [(v, j) for v, j in zip(listed, jobs, strict=True) if v["dept"]]
        results = list(pool.map(read_volume, [j for _, j in depts]))
    missing = [f"{j[0]}/{j[1]}" for j in jobs if not j[3].exists()]

    hand = fixes()
    lines, totals, report = [], [], {"gaps": [], "missing_recognition": missing, "problems": [], "cells": {}}
    for (vol, _), (total, programs) in zip(depts, results, strict=True):
        year, dept = vol["book"], vol["dept"]
        if total is None:
            report["problems"].append(f"{year} {dept}: no department total pages")
            total = {"program": "", "page": 0, "a": None, "b": None}
        for p in programs:
            settle_entry(p, requested(requests.get(year, [{}, {}]), p["a"], p["b"], p["program"]))
        settle_entry(total, {})
        for fix in hand:            # a program whose page the volume leaves out gets its figures by hand
            code = fix["program"]
            if (int(fix["book"]) == year and code != dept and code.startswith(dept)
                    and code not in {p["program"] for p in programs}):
                entry = {"program": code, "page": int(fix["page"]), "title": fix.get("title") or "", "a": None, "b": None}
                settle_entry(entry, requested(requests.get(year, [{}, {}]), None, None, code))
                entry["cell"] = {s: [(0, "B")] * COLUMNS for s in SECTIONS}
                entry["gf"] = [0] * COLUMNS
                programs.append(entry)
        for fix in hand:
            if int(fix["book"]) != year or fix["column"] not in GF:
                continue
            k = GF.index(fix["column"])
            for p in [total] if fix["program"] == dept else [p for p in programs if p["program"] == fix["program"]]:
                p["gf"][k] = int(fix["value"])
                p["cell"]["operating"][k] = (int(fix["value"]) - p["cell"]["lease"][k][0], "U")
                p.setdefault("fixed", set()).add(k)
        for k in range(COLUMNS):
            limit = tolerance(k, sum(1 for p in programs if p["gf"][k]))
            ok = close_gap(programs, total["gf"][k], k, limit)
            gap = sum(p["gf"][k] for p in programs) - total["gf"][k]
            if not ok:
                others = {v for s in SECTIONS
                          for v in alternatives(total["a"], total["b"], s, k, None, total["cell"][s][k][0])}
                lease = total["cell"]["lease"][k][0]
                for v in others:
                    if abs(sum(p["gf"][k] for p in programs) - v - lease) <= limit:
                        total["cell"]["operating"][k], total["gf"][k], ok = (v, "D"), v + lease, True
                        break
            if not ok:
                report["gaps"].append({"book": year, "dept": dept, "column": k + 1, "gap": gap, "total": total["gf"][k]})
            else:                                           # a figure nothing else settled is confirmed by the total
                for p in [*programs, total]:
                    p["cell"].update({s: [(v, "D" if j == k and how == "U" else how) for j, (v, how) in enumerate(p["cell"][s])]
                                      for s in SECTIONS})
        totals.append({"book": year, "dept": dept, **dict(zip(GF, total["gf"], strict=True))})
        printed = {p["program"] for p in programs}
        for reading in requests.get(year, [{}, {}])[1:]:        # the recognition
            report["problems"] += [f"{year} {code}: in the request volume with general funds, no program page"
                                   for code, v in reading.items() if code.startswith(dept) and code not in printed
                                   and any(x for part in v.values() for x in part.values())]
        for p in programs:                                  # columns 3 and 4 against the request volume
            for k in (2, 3):
                asked = [p["request"].get(s, {}).get(k) for s in SECTIONS]
                if any(v is not None for v in asked) and sum(v or 0 for v in asked) != p["gf"][k]:
                    report["problems"].append(f"{year} {p['program']} p{p['page']} gf{k + 1}: page {p['gf'][k]}, "
                                              f"request volume {sum(v or 0 for v in asked)}")
        report["cells"][f"{year} {dept} total"] = {"page": total["page"], "how": "".join(worst(total, k) for k in range(COLUMNS))}
        extras = [column4(p["a"], p["b"]) for p in programs]
        for p, extra in zip(programs, extras, strict=True):
            for fix in hand:
                if int(fix["book"]) == year and fix["program"] == p["program"] and fix["column"] in extra:
                    extra[fix["column"]] = (int(fix["value"]), True, set())
        whole = column4(total["a"], total["b"])
        for name, (value, _, _) in whole.items():
            if close_column4(extras, value, name):
                for e in extras:                            # the department's figure confirms every program's
                    e[name] = (e[name][0], True, set())
            else:
                report["problems"].append(f"{year} {dept} {name}: programs add to "
                                          f"{sum(e[name][0] for e in extras)}, the department prints {value}")
        for p, extra in zip(programs, extras, strict=True):
            if not any(p["gf"]):
                continue
            report["problems"] += [f"{year} {p['program']} p{p['page']}: {name} not confirmed ({value})"
                                   for name, (value, sure, _) in extra.items() if not sure]
            lines.append({"book": year, "dept": dept, "program": p["program"], "title": p["title"], "page": p["page"],
                          **dict(zip(GF, p["gf"], strict=True)), **{n: e[0] for n, e in extra.items()},
                          "how": "".join(worst(p, k) for k in range(COLUMNS))})
    lines.sort(key=lambda r: (r["book"], r["dept"], r["program"]))
    totals.sort(key=lambda r: (r["book"], r["dept"]))
    DATA.mkdir(exist_ok=True)
    write("lines.csv", LINE_FIELDS, lines)
    write("totals.csv", ["book", "dept", *GF], totals)
    write("books.csv", ["book", "volume", "title", "url", "sha256"], listed)
    (cache / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"{len(lines)} lines, {len(totals)} departments, {len(report['gaps'])} column gaps, "
          f"{len(report['problems'])} problems, recognition missing for {len(missing)} volumes: {missing}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
