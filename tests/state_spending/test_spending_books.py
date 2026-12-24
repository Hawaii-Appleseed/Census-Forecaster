"""The budget book reader on small made-up pages, and the committed tables against the printed totals."""
import csv
from collections import defaultdict
from pathlib import Path

import pytest

from state_spending.books import column4, settle
from state_spending.pages import (
    Word,
    amount,
    cells,
    header,
    page_cells,
    rows_of,
    sections,
    split_words,
)

DATA = Path(__file__).resolve().parents[2] / "state_spending" / "data"
EDGES = {c: 250.0 + 65 * c for c in range(8)}
GF = [f"gf{i}" for i in range(1, 9)]


def word(text: str, right: float, y: float, width: float = 40.0) -> Word:
    return Word(right - width, y - 3, right, y + 3, text)


def line(label: str, y: float, **at) -> list[Word]:
    """A printed line: its label at the left, then amounts right-aligned under columns c0 .. c7."""
    return [Word(50, y - 3, 150, y + 3, label)] + [word(text, EDGES[int(c[1:])], y) for c, text in at.items()]


@pytest.mark.parametrize("text, value", [
    ("26,355,188", 26355188), ("4oo,ooo", 400000), ("4,1 25,902", 4125902), ("4.125.902", 4125902), ("7'178,893", 7178893),
    ("4,125,9021", 4125902), ("(1,500)", -1500), ("15,9З8", 15938), ("46.00*", None), ("2.0**", None), ("47.00", None),
    ("GENERAL", None), ("I", None), ("---------", None),
])
def test_amounts(text, value):
    if "З" in text:                                 # a Cyrillic letter from the recognition is folded first
        (text,) = [w.text for w in split_words([word(text, 100, 10)])]
    assert amount(text) == value


def test_a_number_read_with_a_space_stays_one_number():
    assert [w.text for w in split_words([word("26,355, 188 27,000", 200, 10, 90)])] == ["26,355,188", "27,000"]


def test_a_blank_cell_leaves_its_column_empty():
    label, values = cells(line("GENERAL FUND", 10, c0="1,000", c2="3,000", c3="4,000"), EDGES)
    assert (label, values) == ("GENERAL FUND", {0: 1000, 2: 3000, 3: 4000})


def test_a_tilted_line_stays_one_row():
    words = []
    for row in range(5):
        words += [Word(50 + 90 * i, 100 + 9 * row + 0.01 * 90 * i, 90 + 90 * i, 106 + 9 * row + 0.01 * 90 * i, f"{row}")
                  for i in range(8)]
    assert [[w.text for w in r] for r in rows_of(words)] == [[f"{row}"] * 8 for row in range(5)]


def test_amounts_that_slipped_off_their_line_go_back():
    rows = [line("GENERAL FUND", 100, c1="2,000"), [word("1,000", EDGES[0], 106)]]
    assert page_cells(rows, EDGES) == [("GENERAL FUND", {0: 1000, 1: 2000})]


def test_a_title_that_says_infrastructure_is_still_the_title():
    top = ["OPERATING AND CAPITAL EXPENDITURES REPORT: P61-A", "PROGRAM ID: AGS131", "PROGRAM STRUCTURE NO: 11030202",
           "PROGRAM TITLE: OPERATIONS & INFRASTRUCTURE", "PROGRAM EXPENDITURES"]
    assert header([line(t, 10 * i) for i, t in enumerate(top)]) == ("AGS131", "11030202", "OPERATIONS & INFRASTRUCTURE")


def page(gf="1,000", total="1,500"):
    rows = [("CURRENT LEASE PAYMENTS", {}), ("OTHER CURRENT EXPENSES", {0: 400}), ("TOTAL CURRENT LEASE PAYMENTS C", {0: 400}),
            ("BY MEANS OF FINANCING", {}), ("GENERAL FUND", {0: 400}), ("OPERATING COST", {}),
            ("PERSONAL SERVICES", {0: amount(total)}), ("TOTAL OPERATING COST", {0: amount(total)}),
            ("BY MEANS OF FINANCING", {}), ("GENERAl FUND", {0: amount(gf)}), ("SPECIAL FUND", {0: 500}),
            ("CAPITAL IMPROVEMENT COSTS", {}), ("CONSTRUCTION", {0: 9000}), ("TOTAL CAPITAL EXPENDITURES", {0: 9000}),
            ("BY MEANS OF FINANCING", {}), ("GENERAL FUND", {0: 9000})]
    return sections(rows)


def test_lease_and_operating_are_kept_apart_from_capital():
    found = page()
    assert {s: v["funds"]["GF"][0] for s, v in found.items()} == {"lease": 400, "operating": 1000, "capital": 9000}
    assert sum(settle(found, found, s, 0)[0] for s in ("lease", "operating")) == 1400


def test_the_section_sum_settles_a_disagreement():
    assert settle(page(gf="7,000"), page(), "operating", 0) == (1000, "S")
    assert settle(page(), page(gf="7,000"), "operating", 0) == (1000, "S")
    assert settle(page(gf="7,000"), page(gf="8,000"), "operating", 0)[1] == "U"
    assert settle(page(gf="7,000"), page(gf="8,000"), "operating", 0, request=8000) == (8000, "R")


def test_column_four_all_funds():
    rows = [("PERSONAL SERVICES", {3: 70}), ("OTHER CURRENT EXPENSES", {3: 30}), ("TOTAL OPERATING COST", {3: 100}),
            ("GENERAL FUND", {3: 100})]
    good, bad = sections(rows), sections([("PERSONAL SERVICES", {3: 10}), *rows[1:]])
    assert {n: v[:2] for n, v in column4(good, bad).items()} == {"ps4": (70, True), "op4": (100, True), "lease4": (0, True)}


# --- the committed tables ----------------------------------------------------------------------------------------------

def table(name: str) -> list[dict]:
    with (DATA / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


# The state's printed general fund operating totals for the two request years (volume 06 of each book).
STATEWIDE = {2014: (6478921662, 6800327855), 2016: (7377874492, 7528549483), 2018: (8046398833, 8295249850),
             2020: (7685972117, 7798266153), 2022: (9850278662, 9656913916), 2024: (10471559898, 10541723984),
             2026: (11411153527, 11836911837)}


def test_every_department_adds_to_its_printed_totals():
    sums, programs = defaultdict(lambda: [0] * 8), defaultdict(lambda: [0] * 8)
    for r in table("lines.csv"):
        for k, column in enumerate(GF):
            sums[r["book"], r["dept"]][k] += int(r[column])
            programs[r["book"], r["dept"]][k] += bool(int(r[column]))
    totals = {(r["book"], r["dept"]): [int(r[c]) for c in GF] for r in table("totals.csv")}
    assert set(sums) <= set(totals)
    off = [(key, k + 1, sums[key][k] - total[k]) for key, total in totals.items() for k in range(8)
           if abs(sums[key][k] - total[k]) > (0 if k < 4 else programs[key][k] / 2)]
    assert off == []                                # dollars exactly; thousands within their rounding


def test_statewide_request_years_match_the_state_totals():
    found = defaultdict(lambda: [0, 0])
    for r in table("lines.csv"):
        found[int(r["book"])][0] += int(r["gf3"])
        found[int(r["book"])][1] += int(r["gf4"])
    assert {book: tuple(v) for book, v in found.items()} == STATEWIDE


def test_one_line_per_book_and_program():
    rows = table("lines.csv")
    assert len({(r["book"], r["program"]) for r in rows}) == len(rows)
    assert all(len(r["how"]) == 8 and set(r["how"]) <= set("BSRDU") for r in rows)
    assert all(any(int(r[c]) for c in GF) for r in rows)


def test_books_are_listed_without_local_paths():
    rows = table("books.csv")
    assert {int(r["book"]) for r in rows} == set(STATEWIDE)
    assert all(r["url"].startswith("https://budget.hawaii.gov/") and len(r["sha256"]) == 64 for r in rows)
