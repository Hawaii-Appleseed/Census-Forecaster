"""Score three ways of carrying a flat budget line forward against the budgets later enacted. The rules are in rules.yaml."""
from __future__ import annotations

import csv
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from statistics import median

import yaml

HERE = Path(__file__).resolve().parent
LINES = HERE / "data" / "lines.csv"
LOOKED_AT_FIRST = ("EDN", "HMS", "UOH")


@dataclass(frozen=True)
class Line:
    """One program's general fund line in one book. ``gf`` is in dollars, for fiscal years book .. book + 7."""
    book: int
    program: str
    title: str
    gf: tuple[float, ...]
    payroll: float                                  # share of operating plus lease cost, all funds, second request year

    @property
    def enacted(self) -> float:
        return self.gf[1]

    @property
    def base(self) -> float:
        return self.gf[3]


def read(name: str) -> dict:
    return yaml.safe_load((HERE / name).read_text(encoding="utf-8"))


def load_lines(path: Path = LINES) -> dict[int, dict[str, Line]]:
    books: dict[int, dict[str, Line]] = {}
    with path.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            gf = [float(r[f"gf{i}"] or 0) * (1 if i <= 4 else 1000) for i in range(1, 9)]
            cost = float(r["op4"] or 0) + float(r["lease4"] or 0)
            line = Line(int(r["book"]), r["program"], r["title"], tuple(gf), float(r["ps4"] or 0) / cost if cost else 0.0)
            books.setdefault(line.book, {})[line.program] = line
    return books


def held_flat(line: Line, rules: dict) -> bool:
    r = rules["lines"]
    return line.base >= r["smallest_base"] and all(abs(x - line.base) <= r["flat_tolerance"] * line.base for x in line.gf[4:])


def same_program(line: Line, later: dict[str, Line], likeness: float) -> Line | None:
    """The line in a later book: same ID, or the one program with the same number and a like title in another department."""
    if line.program in later:
        return later[line.program]

    def plain(title: str) -> str:
        return re.sub(r"[^A-Z ]", "", title.upper())

    moved = [x for pid, x in later.items() if pid[3:] == line.program[3:]
             and SequenceMatcher(None, plain(x.title), plain(line.title)).ratio() >= likeness]
    return moved[0] if len(moved) == 1 else None


def trend(values: dict[int, float], last: int, window: int) -> float:
    return (values[last] / values[last - window]) ** (1 / window) - 1


@dataclass(frozen=True)
class Rates:
    """What the rule grows a line by, as known in the December a book came out."""
    book: int
    wages: float
    prices: float
    counts: dict[str, float]                        # yearly growth in each count that has a trend
    members: dict[int, float]                       # fiscal year -> projected Med-QUEST members, from the same book

    @classmethod
    def known(cls, book: int, inputs: dict, window: int) -> Rates:
        total, charter = inputs["school_enrollment"]["total"], inputs["school_enrollment"]["charter"]
        counts = {"schools_run_by_the_department": {y: total[y] - charter[y] for y in total}, "charter_schools": charter}
        return cls(book, trend(inputs["wages"]["values"], book - 1, window), trend(inputs["prices"]["values"], book - 1, window),
                   {name: trend(v, book, window) for name, v in counts.items()}, inputs["med_quest_members"]["projected"].get(book, {}))

    def growth(self, line: Line) -> float:
        return line.payroll * self.wages + (1 - line.payroll) * self.prices

    def caseload(self, program: str, years: int, rules: dict) -> float:
        counted = rules["models"]["rule"]["caseload"].get(program)
        if counted is None:
            return 1.0
        if counted["how"] == "trend":
            return (1 + self.counts[counted["count"]]) ** years
        request = self.book + 3
        return self.members[request + years] / self.members[request]


@dataclass(frozen=True)
class Comparison:
    book: int
    program: str
    title: str
    years: int
    base: float
    enacted: float
    moved_to: str                                   # the later ID when it changed
    forecasts: dict[str, float]


def compare(books: dict[int, dict[str, Line]], rules: dict, inputs: dict,
            window: int | None = None) -> tuple[list[Comparison], list[dict]]:
    """Every flat line against each later budget there is, and the flat lines with nothing to compare to."""
    out, lost = [], []
    window = window or rules["rates"]["window_years"]
    simple = rules["models"]["three_percent"]["growth"]
    for book in rules["plans"]:
        rates = Rates.known(book, inputs, window)
        for line in books[book].values():
            if not held_flat(line, rules):
                continue
            for years in rules["target"]["years_past_request"]:
                later = books.get(book + years + 2)            # its column 2 is fiscal year book + 3 + years
                if later is None:
                    continue
                then = same_program(line, later, rules["target"]["title_likeness"])
                if then is None or then.enacted <= 0:
                    lost.append({"book": book, "program": line.program, "title": line.title, "years": years, "base": line.base})
                    continue
                priced = line.base * (1 + rates.growth(line)) ** years
                out.append(Comparison(book, line.program, line.title, years, line.base, then.enacted,
                                      then.program if then.program != line.program else "", {
                    "flat": line.base,
                    "three_percent": line.base * (1 + simple) ** years,
                    "rule": priced * rates.caseload(line.program, years, rules),
                    "rule_without_caseload": priced,
                }))
    return out, lost


def miss(rows: Iterable[Comparison], forecast: str | Callable[[Comparison], float]) -> float:
    rows = list(rows)
    guess = forecast if callable(forecast) else lambda c: c.forecasts[forecast]
    return sum(abs(guess(c) - c.enacted) for c in rows) / sum(c.enacted for c in rows)


def typical_miss(rows: Iterable[Comparison], model: str) -> float:
    return median(abs(c.forecasts[model] - c.enacted) / c.enacted for c in rows)


def best_rate(rows: list[Comparison]) -> float:
    """The one yearly rate that would have missed by least. Known only afterwards."""
    return min((g / 1000 for g in range(-50, 151)), key=lambda g: miss(rows, lambda c: c.base * (1 + g) ** c.years))


def summary(rows: list[Comparison], rules: dict) -> dict:
    return {
        "comparisons": len(rows), "programs": len({c.program for c in rows}),
        "base": round(sum(c.base for c in rows)), "enacted": round(sum(c.enacted for c in rows)),
        "above_flat": round(sum(c.enacted for c in rows) / sum(c.base for c in rows) - 1, 4),
        "miss": {m: round(miss(rows, m), 4) for m in rules["models"]},
        "typical_miss": {m: round(typical_miss(rows, m), 4) for m in rules["models"]},
        "best_rate": best_rate(rows),
    }


def cells(rows: list[Comparison], rules: dict) -> dict[str, dict]:
    """The four the verdict rests on: two and four years past the request, with and without the December 2020 plan."""
    return {f"{years} years past, {name}": summary([c for c in rows if c.years == years and c.book not in out], rules)
            for name, out in (("all plans", ()), ("without December 2020", (2020,))) for years in rules["target"]["years_past_request"]}


def verdict(four: dict[str, dict], rules: dict) -> dict:
    by = rules["verdict"]["beats_by"]
    beats = {other: {name: c["miss"]["rule"] <= c["miss"][other] - by for name, c in four.items()} for other in ("flat", "three_percent")}
    return {"beats": beats, "passed": all(all(v.values()) for v in beats.values())}


def run(books: dict[int, dict[str, Line]] | None = None) -> dict:
    rules, inputs = read("rules.yaml"), read("inputs.yaml")
    books = books or load_lines()
    rows, lost = compare(books, rules, inputs)
    four = cells(rows, rules)
    low, high = 0.5, 2.0
    other = {
        "not_looked_at_before": cells([c for c in rows if not c.program.startswith(LOOKED_AT_FIRST)], rules),
        "without_moved_or_split": cells([c for c in rows if low <= c.enacted / c.base <= high], rules),
        "five_year_window": cells(compare(books, rules, inputs, window=5)[0], rules),
    }
    one_out = {f"without the December {b} plan": cells([c for c in rows if c.book != b], rules) for b in rules["plans"]}
    return {
        "verdict": verdict(four, rules),
        "passes_another_way": {name: verdict(block, rules)["passed"] for name, block in {**other, **one_out}.items()},
        "cells": four,
        "by_plan": {f"December {b}, {y} years past": summary(q, rules) for b in rules["plans"] for y in rules["target"]["years_past_request"]
                    if (q := [c for c in rows if c.book == b and c.years == y])},
        **other,
        "not_compared": lost,
        "changed_department": sorted({(c.book, c.program, c.moved_to) for c in rows if c.moved_to}),
    }
