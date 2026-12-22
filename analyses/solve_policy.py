"""Search for the policy that reaches a goal, on the tax simulator's population.

Usage:
  # one unknown: the capital gains rate that raises $84M a year
  python analyses/solve_policy.py solve --lever capital_gains_rate --target 84
  # a package: what top rate pays for the credits in a reform file (net zero), with the bottom 80% checked
  python analyses/solve_policy.py solve --spec reforms/examples/renew_act163.yaml --lever top_rate --target 0 --protect 80
  # the other way round: the largest EITC a reform's revenue covers
  python analyses/solve_policy.py solve --spec my_plan.yaml --lever eitc_percent --afford --target 0
  # combinations of two levers that raise the same amount
  python analyses/solve_policy.py menu --lever capital_gains_rate --lever top_rate --target 84 --protect 80
  # does a plan still reach the goal under other assumptions?
  python analyses/solve_policy.py stress --spec my_plan.yaml --target 84
  # two drafts of a bill
  python analyses/solve_policy.py compare --spec before.yaml --spec after.yaml

Levers: capital_gains_rate, top_rate, top_bracket_start (joint dollars), eitc_percent, and rates_above:<joint dollars>
(the same points on every bracket from there up). Reform files are tax_modeler.reform.income_tax_spec, the format the
simulator page downloads.

Revenue is $M a year against current law (Act 24), residents only, MID scenario after the behavioral response, plus the
reform's credits; the average over the reform's years unless --every-year or --years says otherwise. The same functions
as analyses/forecast_custom.py and the simulator page, so a solved plan scores the same there. The capital gains page
(chain/forecast_cg_rate_options.py) uses its own response, gains only, so its figure for a gains rate differs a little.

Limits: the who-pays tables cover the income tax change, static; credits have no distribution on this population.
"stress" counts cases, it does not give a probability. Answers far from any rate a state has had are extrapolation.

Needs runs/tax_simulator/ (scripts/build_simulator_population.py). With --out DIR the result and a runnable reform file
(plan.json) are saved there.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))   # _forecast_common

from _forecast_common import RUNS_DIR, silence_noise  # noqa: E402


def _years(text: str) -> tuple[int, ...]:
    first, _, last = text.partition("-")
    try:
        years = tuple(range(int(first), int(last or first) + 1))
    except ValueError:
        years = ()
    if not years:
        raise argparse.ArgumentTypeError(f"{text!r}: a tax year or a range, 2027 or 2027-2031")
    return years


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--spec", action="append", default=None, help="reform file (.yaml/.json); compare takes two")
    common.add_argument("--first-year", type=int, default=2027, help="without --spec: the first tax year (default 2027)")
    common.add_argument("--years", type=_years, default=None, help="2027 or 2027-2031 (default: the reform's years)")
    common.add_argument("--population", default=str(RUNS_DIR / "tax_simulator"))
    common.add_argument("--out", default=None, help="directory for the result and the plan's reform file")
    goal = argparse.ArgumentParser(add_help=False)
    goal.add_argument("--target", type=float, required=True, help="$M a year over current law, credits included")
    goal.add_argument("--every-year", action="store_true", help="reach it in the worst year, not on average")
    goal.add_argument("--static", action="store_true", help="leave out the behavioral response")
    s = sub.add_parser("solve", parents=[common, goal], help="one lever to a goal")
    s.add_argument("--lever", action="append", required=True)
    s.add_argument("--afford", action="store_true", help="the furthest a lever that costs money can go")
    s.add_argument("--protect", type=int, choices=(20, 40, 60, 80), default=None, help="check that this bottom share pays no more")
    m = sub.add_parser("menu", parents=[common, goal], help="combinations of two levers")
    m.add_argument("--lever", action="append", required=True, help="twice: the first is stepped, the second solved")
    m.add_argument("--points", type=int, default=9)
    m.add_argument("--protect", type=int, choices=(20, 40, 60, 80), default=None)
    sub.add_parser("stress", parents=[common, goal], help="a plan under other assumptions")
    sub.add_parser("compare", parents=[common], help="two drafts")
    return ap


def _money(v: float) -> str:
    return f"{'-' if v < 0 else ''}${abs(v):,.1f}M"


def _table(rows: list[dict], columns: list[str]) -> str:
    import pandas as pd
    return pd.DataFrame(rows)[columns].to_string(index=False, float_format=lambda v: f"{v:,.2f}")


def _print_who_pays(rows: list[dict], year: int) -> None:
    print(f"\nWho pays, TY{year} (income tax only, before any response):")
    print(_table(rows, ["group", "avg_change_$", "pct_pay_more", "total_change_$M"]))


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    silence_noise()
    import yaml
    from tax_modeler.errors import ConfigError

    try:
        return _run(args)
    except OSError as e:
        print(f"ERROR: {e.filename or ''}: {e.strerror or e}", file=sys.stderr)
    except (ConfigError, ValueError, yaml.YAMLError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
    return 2


def _run(args) -> int:
    from tax_modeler.calibration.cg_anchor import gains_level_factors, typical_level_factors
    from tax_modeler.reform.income_tax_spec import IncomeTaxSpec, load_spec
    from tax_modeler.simulator.population import Population
    from tax_modeler.solve import search
    from tax_modeler.solve.levers import get_lever
    from tax_modeler.solve.scorer import Scorer

    pop_dir = Path(args.population)
    if not (pop_dir / "population.npz").exists():
        print(f"ERROR: no population in {pop_dir}; run scripts/build_simulator_population.py", file=sys.stderr)
        return 1
    t0 = time.perf_counter()
    specs = [load_spec(p) for p in args.spec or []]
    wanted = 2 if args.command == "compare" else 1
    if len(specs) > wanted or (args.command in ("compare", "stress") and len(specs) != wanted):
        raise ValueError(f"{args.command}: give --spec {'twice' if wanted == 2 else 'once'}")
    spec = specs[0] if specs else IncomeTaxSpec.from_dict({"name": "current_law", "first_year": args.first_year})
    pop = Population.load(pop_dir)
    credits_path = pop_dir / "credits.json"
    credit_table = json.loads(credits_path.read_text()) if credits_path.exists() else None
    years = args.years or tuple(y for y in pop.years if y >= min(s.first_year for s in specs or [spec]))
    if set(years) - set(pop.years):
        raise ValueError(f"--years: the population covers {pop.years[0]}-{pop.years[-1]}")
    scorer = Scorer(pop, credit_table)
    out: dict = {"command": args.command, "years": list(years)}
    plan = None

    if args.command == "compare":
        a, b = specs
        sa, sb = scorer.score(a, years), scorer.score(b, years)
        out["changes"] = search.text_changes(a, b, years)
        out["rows"] = [{"tax_year": y, "first_$M": sa[y].net(), "second_$M": sb[y].net(),
                        "difference_$M": sb[y].net() - sa[y].net()} for y in years]
        print(f"{a.label or a.name}  ->  {b.label or b.name}\n")
        print("\n".join(f"  {c}" for c in out["changes"]) or "  No change in the policy.")
        print("\nChange vs current law, $M, after response, credits included:")
        print(_table(out["rows"], ["tax_year", "first_$M", "second_$M", "difference_$M"]))
        n = len(years)
        print(f"Average a year: {sum(r['first_$M'] for r in out['rows']) / n:,.1f} -> "
              f"{sum(r['second_$M'] for r in out['rows']) / n:,.1f}")
        dy = max(years[0], a.first_year, b.first_year)
        pa, pb = search.who_pays(scorer, a.to_dict(), dy), search.who_pays(scorer, b.to_dict(), dy)
        out["who_pays"] = [{"group": x["group"], "first_avg_$": x["avg_change_$"], "second_avg_$": z["avg_change_$"]}
                           for x, z in zip(pa, pb, strict=True)]
        print(f"\nAverage income tax change per household vs current law, TY{dy}, before any response:")
        print(_table(out["who_pays"], ["group", "first_avg_$", "second_avg_$"]))
    else:
        goal = search.Goal(args.target, years, every_year=args.every_year, response=not args.static)
        how = f"{'every year' if goal.every_year else 'a year on average'}, TY{years[0]}" + (
            f"-{years[-1]}" if len(years) > 1 else "")
        base = spec.to_dict()
        out["target_$M"] = args.target
    if args.command == "solve":
        if len(args.lever) != 1:
            raise ValueError("solve: one --lever (menu takes two)")
        lever = get_lever(args.lever[0])
        s = (search.afford if args.afford else search.solve)(scorer, base, lever, goal)
        plan = {**s.spec, "name": f"{spec.name[:30]}_{lever.name.partition(':')[0]}_solved",
                "label": f"{(spec.label + '; ') if spec.label else ''}{lever.label} {lever.format(s.setting)}"[:200]}
        out.update(status=s.status, lever=lever.name, setting=s.setting, exact=s.exact, **{"raises_$M": s.value},
                   by_year=s.by_year, tries=s.tries)
        head = {search.REACHED: f"{lever.label}: {lever.format(s.setting)}",
                search.ALREADY: f"Already met with {lever.label} at {lever.format(s.setting)}",
                search.OUT_OF_REACH: f"Out of reach. The most this lever gets is with {lever.label} at {lever.format(s.setting)}"}
        print(f"Goal: ${args.target:,.0f}M {how}{' (static)' if args.static else ''}, over current law")
        print(f"{head[s.status]}, for {_money(s.value)}")
        print("By year, $M: " + ", ".join(f"{y} {v:,.1f}" for y, v in s.by_year.items()))
        dy = max(years[0], spec.first_year)
        fifths = out["who_pays"] = search.who_pays(scorer, plan, dy)
        _print_who_pays(fifths, dy)
        if args.protect:
            hurt = out["pays_more_in_protected"] = search.harmed(fifths, args.protect)
            print(f"Bottom {args.protect}%: " + ("pays no more" if not hurt else "some pay more: " + ", ".join(
                f"{r['group']} ({r['pct_pay_more']:.1f}% of households, ${r['avg_change_$'] / r['pct_pay_more'] * 100:,.0f} each on average)"
                for r in fifths if r["group"] in hurt)))
    elif args.command == "menu":
        if len(args.lever) != 2 or args.lever[0] == args.lever[1]:
            raise ValueError("menu: two different --lever")
        g, sv = map(get_lever, args.lever)
        low = Scorer(pop, credit_table, gains_level=gains_level_factors()["low"][1])
        rows = search.menu(scorer, base, g, sv, goal, points=args.points, protect_pct=args.protect, low_gains=low,
                           dist_year=max(years[0], spec.first_year))
        out["rows"] = rows
        print(f"Combinations that raise ${args.target:,.0f}M {how}, over current law")
        if not rows:
            print("None: out of reach for these two levers.")
        else:
            cols = [c for c in rows[0] if c != "spec"]
            print(_table(rows, cols))
            print("low_gains: the same plan if Hawaiʻi's gains, and the income they make up, fall to their lowest typical share (TY2022's).\n"
                  "best: nothing else listed both reaches fewer households and holds up better in a low year.")
    elif args.command == "stress":
        scorers = {f"{y} share": Scorer(pop, credit_table, gains_level=f) for y, f in typical_level_factors().items()}
        rows = out["rows"] = search.stress(scorers, base, goal)
        plan = base
        hit = sum(r["raises_$M"] >= args.target for r in rows)
        vals = sorted(r["raises_$M"] for r in rows)
        out.update(cases=len(rows), cases_reaching=hit)
        print(f"{spec.label or spec.name}: goal ${args.target:,.0f}M {how}")
        print(f"Reaches it in {hit} of {len(rows)} cases (not a probability). Range ${vals[0]:,.0f}M to ${vals[-1]:,.0f}M, "
              f"middle ${vals[len(vals) // 2]:,.0f}M\n")
        for col, label in (("gains_level", "Gains at Hawaiʻi's share of the nation's in"), ("response", "Response"),
                           ("top_incomes", "Top-income path")):
            print(f"{label}:")
            for k in dict.fromkeys(r[col] for r in rows):
                v = [r["raises_$M"] for r in rows if r[col] == k]
                print(f"  {k:11s} average ${sum(v) / len(v):,.0f}M, reaches it in {sum(x >= args.target for x in v)} of {len(v)}")

    out["seconds"] = round(time.perf_counter() - t0, 1)
    if args.out:
        from tax_modeler.runs import write_run_manifest
        d = Path(args.out)
        d.mkdir(parents=True, exist_ok=True)
        (d / "result.json").write_text(json.dumps(out, indent=2) + "\n")
        if plan is not None:
            (d / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
        man = pop_dir / "manifest.json"
        write_run_manifest(d, script="analyses/solve_policy.py " + args.command,
                           params={k: v for k, v in vars(args).items() if k != "out"},
                           inputs={"population": json.loads(man.read_text()) if man.exists() else str(pop_dir)})
        print(f"\nSaved {d}")
    print(f"\n{out['seconds']}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
