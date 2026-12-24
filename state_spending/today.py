"""The newest plan's flat lines, carried to the last plan year at 2, 3 and 4% a year."""
from __future__ import annotations

from state_spending import backtest

RATES = (0.02, 0.03, 0.04)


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
    head = f"| | FY{first} | Added in FY{last} at 2% | 3% | 4% |\n|---|---|---|---|---|"

    def row(name: str, some: list[backtest.Line]) -> str:
        return f"| {name} | {sum(x.base for x in some) / 1e6:,.1f} | " + " | ".join(f"{added(some, r) / 1e6:,.1f}" for r in RATES) + " |"

    rows = [row(f"{x.title.title()} ({x.program})", [x]) for x in lines[:top]]
    return "\n".join([f"{len(lines)} general fund lines held flat, ${held / 1e9:.1f}B of ${total / 1e9:.1f}B in FY{first}. Millions of dollars.", "",
                      head, *rows, row(f"The other {len(lines) - top}", lines[top:]), row("All flat lines", lines)])
