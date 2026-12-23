"""Income of returns with $1 million or more of AGI, by type, state and year: IRS SOI Historic Table 2, TY2010 on.

The all-states workbooks hold the United States and every state side by side, by size of AGI:

    https://www.irs.gov/pub/irs-soi/{YY}in54cm.xlsx     TY2010-2017 (TY2012: 12in54cmcsv.csv)
    https://www.irs.gov/pub/irs-soi/{YY}in55cm.xlsx     TY2018 on

    uv run --no-project --with openpyxl python scripts/parse_irs_soi_top_income.py DIR     # DIR holds the files, named as above

Writes packages/tax_modeler/src/tax_modeler/data/calibration/irs_soi_top_income.csv: one row per state, year and class
("1m" for $1,000,000 or more, "500k" for $500,000 to $1,000,000, "all" for every return), amounts in $ thousands.
Counts are rounded to 10 by the IRS. A type of income not itemized in the table (or withheld) is left to ``other``.
Checked: the classes the file prints add to its all-returns AGI, state by state.
"""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "packages/tax_modeler/src/tax_modeler/data/calibration/irs_soi_top_income.csv"
YEARS = range(2010, 2024)
#: column -> start of the row label; "Amount" on the next row unless the label is a count
COUNTS = {"returns": "number of returns", "single": "number of single returns", "joint": "number of joint returns",
          "hoh": "number of head of household returns"}
AMOUNTS = {"wages": "salaries and wages", "interest": "taxable interest", "dividends": "ordinary dividends",
           "qualified_dividends": "qualified dividends", "business": "business or profession", "gains": "net capital gain",
           "ira": "taxable individual retirement", "pensions": "taxable pensions", "partnership_scorp": "partnership/s-corp"}
PARTS = [k for k in AMOUNTS if k != "qualified_dividends"]      # qualified dividends are inside ordinary dividends

_STATES_TEXT = (
    "US UNITED STATES;AL ALABAMA;AK ALASKA;AZ ARIZONA;AR ARKANSAS;CA CALIFORNIA;CO COLORADO;"
    "CT CONNECTICUT;DE DELAWARE;DC DISTRICT OF COLUMBIA;FL FLORIDA;GA GEORGIA;HI HAWAII;ID IDAHO;"
    "IL ILLINOIS;IN INDIANA;IA IOWA;KS KANSAS;KY KENTUCKY;LA LOUISIANA;ME MAINE;"
    "MD MARYLAND;MA MASSACHUSETTS;MI MICHIGAN;MN MINNESOTA;MS MISSISSIPPI;MO MISSOURI;MT MONTANA;"
    "NE NEBRASKA;NV NEVADA;NH NEW HAMPSHIRE;NJ NEW JERSEY;NM NEW MEXICO;NY NEW YORK;NC NORTH CAROLINA;"
    "ND NORTH DAKOTA;OH OHIO;OK OKLAHOMA;OR OREGON;PA PENNSYLVANIA;RI RHODE ISLAND;SC SOUTH CAROLINA;"
    "SD SOUTH DAKOTA;TN TENNESSEE;TX TEXAS;UT UTAH;VT VERMONT;VA VIRGINIA;WA WASHINGTON;"
    "WV WEST VIRGINIA;WI WISCONSIN;WY WYOMING;OA OTHER AREAS"
)
STATES = dict(p.split(" ", 1) for p in _STATES_TEXT.split(";"))


def _text(c) -> str:
    return " ".join(str(c or "").split())


def _num(c) -> float | None:
    if isinstance(c, (int, float)):
        return float(c)
    t = _text(c).replace(",", "")
    return float(t) if re.fullmatch(r"-?\d+(\.\d+)?", t) else None


CSV_CODES = {"returns": "N1", "single": "MARS1", "joint": "MARS2", "hoh": "MARS4", "agi": "A00100", "wages": "A00200",
             "interest": "A00300", "dividends": "A00600", "qualified_dividends": "A00650", "business": "A00900",
             "gains": "A01000", "ira": "A01400", "pensions": "A01700", "partnership_scorp": "A26270"}


def parse_csv(path: Path, names: dict[str, str], year: int) -> list[dict]:
    """TY2012, whose workbook does not open: the same table as a CSV, one row per state and size class (AGI_STUB)."""
    with path.open(encoding="latin-1", newline="") as f:
        rows = [{k.strip().upper(): v for k, v in r.items() if k} for r in csv.DictReader(f)]
    data = {(r["STATE"].strip().upper(), int(r["AGI_STUB"])): r for r in rows if (r["STATE"] or "").strip()}
    last = max(stub for _, stub in data)
    out = []
    for code in dict.fromkeys(c for c, _ in data):
        agi = [_num(data[code, n]["A00100"]) for n in range(last + 1)]
        if abs(sum(agi[1:]) - agi[0]) > max(100.0, 1e-6 * abs(agi[0])):
            raise ValueError(f"{year} {code}: AGI classes do not add to the total")
        for cls, stub in (("1m", last), ("500k", last - 1), ("all", 0)):
            v = {k: _num(data[code, stub][c]) for k, c in CSV_CODES.items()}
            out.append({"year": year, "state": names[code], "class": cls, **{k: v[k] for k in [*COUNTS, "agi", *AMOUNTS]},
                        "other": v["agi"] - sum(v[k] or 0.0 for k in PARTS)})
    return out


def parse(path: Path, year: int) -> list[dict]:
    import openpyxl

    ws = openpyxl.load_workbook(path, read_only=True, data_only=True).worksheets[0]
    rows = list(ws.iter_rows(values_only=True, max_row=160))
    head = next(i for i, r in enumerate(rows) if any(_text(c).upper().startswith("UNITED STATES") for c in r))
    starts = [(j, re.sub(r"\s*\[.*", "", _text(c)).upper()) for j, c in enumerate(rows[head]) if j and _text(c)]
    width = starts[1][0] - starts[0][0]
    label = [_text(r[0]).lower() for r in rows]
    where: dict[str, int] = {}
    for k, want in {**COUNTS, **AMOUNTS, "agi": "adjusted gross income (agi)"}.items():
        i = next((i for i in range(head, len(rows)) if label[i].startswith(want)), None)
        if i is None:
            continue                                            # partnership income is not in the first years
        if k in AMOUNTS:
            i = next(n for n in range(i, i + 3) if label[n].startswith("amount"))
        where[k] = i
    out = []
    for j, state in starts:
        total = _num(rows[where["agi"]][j])
        printed = sum(_num(rows[where["agi"]][j + n]) or 0.0 for n in range(1, width))
        if abs(printed - total) > max(100.0, 1e-6 * abs(total)):
            raise ValueError(f"{year} {state}: AGI classes add to {printed:,.0f}, printed {total:,.0f}")
        for cls, col in (("1m", j + width - 1), ("500k", j + width - 2), ("all", j)):
            v = {k: _num(rows[i][col]) for k, i in where.items()}
            row = {"year": year, "state": state, "class": cls, **{k: v.get(k) for k in [*COUNTS, "agi", *AMOUNTS]}}
            row["other"] = v["agi"] - sum(v.get(k) or 0.0 for k in PARTS)
            out.append(row)
    return out


def main() -> None:
    d = Path(sys.argv[1])
    rows = []
    for y in YEARS:
        if y == 2012:
            got = parse_csv(d / "12in54cmcsv.csv", STATES, y)
        else:
            got = parse(d / f"{y % 100:02d}in{'54' if y < 2018 else '55'}cm.xlsx", y)
        print(y, len({r['state'] for r in got}), "places")
        rows += got
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows({k: int(v) if isinstance(v, float) and v.is_integer() else "" if v is None else v for k, v in r.items()}
                    for r in rows)


if __name__ == "__main__":
    main()
