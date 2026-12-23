"""Parse DOTAX "Individual Income Tax Statistics" Table A-4 (deductions by type and Hawaiʻi AGI class), with what splits its open top class.

The Department of Taxation's yearly workbook

    https://files.hawaii.gov/tax/stats/stats/indinc/{YEAR}indinc_tables.xlsx

carries, for taxable resident returns by Hawaiʻi AGI class:

    A-4 (sheets "A4-1", "A4-2")  medical, taxes, interest, charitable, casualty and miscellaneous deductions, the part
                                 the overall limitation disallows, allowable itemized deductions, standard deductions
                                 and all allowable deductions; twelve classes, the last "$400,000 and over"
    A-5 (sheet "A5")             personal exemption dollars, same classes
    A-8 (sheet "A8")             tax before credits and its effective rate on taxable income and on Hawaiʻi AGI, whose
                                 last four classes split $400,000 and over. The workbook holds the rates unrounded (the
                                 PDF prints 0.1 point), so tax / rate gives each class's taxable income and AGI

    curl -O https://files.hawaii.gov/tax/stats/stats/indinc/2023indinc_tables.xlsx
    .venv/bin/python scripts/parse_dotax_deductions.py 2023=2023indinc_tables.xlsx      # needs openpyxl

Writes packages/tax_modeler/src/tax_modeler/data/calibration/dotax_deductions_<year>.json with the workbook's SHA-256.
Checked: classes add to the printed totals; each class's five types less the disallowed part is its allowable itemized
amount, and that plus the standard deductions is its total.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parse_dotax_family_tables import OUT_DIR, REPO, URL, _class_of, sha256  # noqa: E402

# column of each type's number of returns; its dollars are two columns on (every other column is blank)
A4_1 = {"medical": 4, "taxes": 8, "interest": 12, "charitable": 16, "casualty_misc": 20}
A4_2 = {"disallowed": 4, "itemized": 8, "standard": 12, "total": 16}


def _num(c) -> float:
    return 0.0 if c is None or (isinstance(c, str) and c.strip() in ("", "-")) else float(c)


def _taxable(rows, columns: dict[str, int]) -> tuple[list[dict], dict]:
    """The taxable-resident block's classes and its printed total, ``<name>_n`` and ``<name>_M`` per column pair."""
    def read(r):
        return {f"{k}_{s}": _num(r[i + j]) for k, i in columns.items() for j, s in ((0, "n"), (2, "M"))}

    out, on = [], False
    for r in rows:
        head = " ".join(str(c) for c in r[:3] if c is not None).strip().upper()
        if head.startswith("TAXABLE RESIDENT"):
            on = True
        elif head.startswith("TOTAL RESIDENT TAXABLE"):
            return out, read(r)
        elif on and (cls := _class_of(r)):
            out.append({"lo": cls[1], "hi": cls[2], **read(r)})
    raise ValueError("no taxable-resident block with a total")


def _check(ok: bool, what: str) -> None:
    if not ok:
        raise ValueError(what)


def parse_workbook(path: Path) -> dict:
    import openpyxl

    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    sheets = {n: list(wb[n].iter_rows(values_only=True)) for n in ("A4-1", "A4-2", "A5", "A8")}
    (c1, t1), (c2, t2) = _taxable(sheets["A4-1"], A4_1), _taxable(sheets["A4-2"], A4_2)
    classes, total = [{**a, **b} for a, b in zip(c1, c2, strict=True)], {**t1, **t2}
    for k, v in total.items():
        _check(abs(sum(c[k] for c in classes) - v) < (5 if k.endswith("_n") else 0.01), f"A-4 {k}: classes do not add to {v}")
    for c in classes:
        gross = sum(c[f"{k}_M"] for k in A4_1)
        _check(abs(gross - c["disallowed_M"] - c["itemized_M"]) < 0.05, f"A-4 {c['lo']}: types less disallowed is not itemized")
        _check(abs(c["itemized_M"] + c["standard_M"] - c["total_M"]) < 0.01, f"A-4 {c['lo']}: itemized + standard is not the total")

    on = False
    exemptions = {}
    for r in sheets["A5"]:
        head = " ".join(str(c) for c in r[:3] if c is not None).strip().upper()
        on = head.startswith("TAXABLE RESIDENT") or (on and not head.startswith("TOTAL"))
        if on and (cls := _class_of(r)):
            exemptions[cls[1]] = [float(c) for c in r if isinstance(c, (int, float))][-1]
    for c in classes:
        c["exemptions_M"] = exemptions[c["lo"]]

    top = []
    for r in sheets["A8"]:
        cls = _class_of(r)
        if cls and cls[1] is not None and cls[1] >= 400_000:
            v = [float(c) for c in r[3:] if isinstance(c, (int, float))]
            # returns, tax before, average, tax after, average, then rates on taxable income and on AGI (before, after);
            # a numeric upper edge can sit in the third column, which r[3:] skips
            n, tax, rate_ti, rate_agi = v[0], v[1], v[5], v[7]
            top.append({"lo": cls[1], "hi": cls[2], "returns": n, "tax_before_M": tax,
                        "agi_M": tax / rate_agi, "taxable_income_M": tax / rate_ti})
    _check(len(top) == 4, "A-8: expected four classes from $400,000 up")
    _check(abs(sum(r["returns"] for r in top) - classes[-1]["total_n"]) < 30, "A-8's top returns are not A-4's")
    return {"a4_taxable_resident": {"classes": classes, "total": total}, "a8_top_classes": top}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("editions", nargs="+", help="YEAR=PATH to a downloaded workbook")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args(argv)
    for spec in args.editions:
        year, _, path = spec.partition("=")
        p = Path(path).expanduser()
        doc = {"source": {"title": "Individual Income Tax Statistics, Table A-4 (deductions of taxable resident returns by "
                                   "Hawaiʻi AGI class), with A-5's exemption dollars and A-8's classes from $400,000 up",
                          "publisher": "Hawaiʻi Department of Taxation, Office of Tax Research & Planning",
                          "url": URL.format(year=year), "file": p.name, "sha256": sha256(p),
                          "note": "_n is returns, _M is $ millions. a8_top_classes' AGI and taxable income are tax before "
                                  "credits over the workbook's unrounded effective rates."},
               "tax_year": int(year), **parse_workbook(p)}
        out = args.out_dir / f"dotax_deductions_{year}.json"
        out.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
        print(f"TY{year}: wrote {out.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
