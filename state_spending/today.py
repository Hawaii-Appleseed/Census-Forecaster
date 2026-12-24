"""The newest plan's flat lines, carried to the last plan year at 2, 3 and 4% a year."""
from __future__ import annotations

from state_spending import backtest

RATES = (0.02, 0.03, 0.04)
NAMES = {  # the largest lines in plain words; any other line prints its own title
    "EDN100": "School-based budgeting, the main school budget", "EDN150": "Special education and student support",
    "EDN400": "School support: meals, buses, repairs", "UOH100": "UH Mānoa", "UOH800": "UH community colleges",
    "EDN600": "Charter schools", "HTH430": "Adult mental health, inpatient", "HTH501": "Developmental disabilities",
    "HTH420": "Adult mental health, outpatient", "EDN200": "Instructional support",
    "HMS903": "General support for self-sufficiency services", "UOH900": "UH systemwide support",
    "HTH460": "Child and adolescent mental health", "HTH730": "Emergency medical services", "HMS301": "Child protective services",
}


def flat_lines(book: int | None = None) -> tuple[int, list[backtest.Line], float]:
    """The book, its flat lines (largest first) and the general fund total of every line in the second request year."""
    books, rules = backtest.load_lines(), backtest.read("rules.yaml")
    book = book or max(books)
    flat = [x for x in books[book].values() if backtest.held_flat(x, rules)]
    return book, sorted(flat, key=lambda x: -x.base), sum(x.base for x in books[book].values())


def added(lines: list[backtest.Line], rate: float, years: int = 4) -> float:
    return sum(x.base for x in lines) * ((1 + rate) ** years - 1)


def page(top: int = 15) -> str:
    book, lines, total = flat_lines()
    first, last = book + 3, book + 7
    held = sum(x.base for x in lines)

    def row(name: str, some: list[backtest.Line], bold: str = "") -> str:
        cells = [name, f"{sum(x.base for x in some) / 1e6:,.0f}", *(f"{added(some, r) / 1e6:,.0f}" for r in RATES)]
        return "| " + " | ".join(f"{bold}{c}{bold}" for c in cells) + " |"

    return "\n".join([
        f"The plan holds {len(lines)} general fund lines at their FY{first} amount through FY{last}: "
        f"${held / 1e9:.1f} billion of ${total / 1e9:.1f} billion. In millions of dollars:", "",
        f"| | FY{first} and FY{last} in the plan | Added in FY{last} at 2% a year | At 3% | At 4% |", "|---|---:|---:|---:|---:|",
        *[row(f"{NAMES.get(x.program, x.title.capitalize())} ({x.program})", [x]) for x in lines[:top]],
        row(f"The other {len(lines) - top} lines", lines[top:]), row("All flat lines", lines, "**")])
