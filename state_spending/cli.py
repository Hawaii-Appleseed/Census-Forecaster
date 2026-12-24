"""``python -m state_spending``: run the backtest, or price today's flat lines."""
from __future__ import annotations

import argparse
import json

from state_spending import backtest, today

RESULTS = backtest.HERE / "data" / "results.json"
SHORT = {"flat": "flat", "three_percent": "3% a year", "rule": "rule", "rule_without_caseload": "no caseload"}


def _show(title: str, block: dict[str, dict]) -> None:
    print(f"\n{title}\n{'':38}{'n':>5}{'above flat':>12}" + "".join(f"{SHORT[m]:>13}" for m in SHORT) + f"{'best rate':>11}")
    for name, c in block.items():
        print(f"{name:38}{c['comparisons']:>5}{c['above_flat']:>12.1%}" + "".join(f"{c['miss'][m]:>13.1%}" for m in SHORT) + f"{c['best_rate']:>11.1%}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m state_spending", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score", help="run the backtest")
    s.add_argument("--write", action="store_true", help="save it to data/results.json")
    sub.add_parser("today", help="the newest plan's flat lines at 2, 3 and 4%% a year")
    a = p.parse_args(argv)
    if a.cmd == "today":
        print(today.page())
        return 0
    r = backtest.run()
    _show("Miss as a share of the later budgets", r["cells"])
    _show("By plan", r["by_plan"])
    _show("Departments not looked at before", r["not_looked_at_before"])
    _show("Without lines under half or over double the base", r["without_moved_or_split"])
    _show("Five-year window", r["five_year_window"])
    print("\nverdict:", "pass" if r["verdict"]["passed"] else "stop")
    for other, by_cell in r["verdict"]["beats"].items():
        print(f"  beats {SHORT[other]} in {sum(by_cell.values())} of {len(by_cell)}")
    print("  passes another way:", [name for name, passed in r["passes_another_way"].items() if passed] or "no")
    print("flat lines with nothing to compare to:", len(r["not_compared"]), "| changed department:", r["changed_department"])
    if a.write:
        RESULTS.write_text(json.dumps(r, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0
