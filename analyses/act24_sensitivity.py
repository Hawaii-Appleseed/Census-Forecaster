"""Act 24 one-at-a-time sensitivity: which assumption moves the five-year figure most.

    uv run --no-sync python analyses/act24_sensitivity.py            # everything
    uv run --no-sync python analyses/act24_sensitivity.py --workers 2

Every case is the chain's own MID run (``chain/forecast_sb3125_enhanced.run_one_scenario``, CD2) with one assumption
moved to its low or high value and the rest left at MID. The published chain, ``runs/`` and ``data/artifacts/`` are not
written: calibrated bases go to a temporary directory. The MID case must reproduce ``site/data/act-24`` or this stops.

Ranges are the repo's own where it has them (LOW / HIGH of the chain, the B19013 projection's 90% interval, DOTAX's
single years for the $1M+ class). They are not equally likely, so the ranking says what the estimate leans on, not
what is probable. Interactions between assumptions are not measured.

Two conventions: MID's capital-gains factors are kept when a population assumption moves (as the chain does for LOW and
HIGH), and refitted when the calibrated base itself changes. The itemized-deduction scaling keeps its MID growth in the
income-growth cases.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import io
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "scripts"), str(REPO / "chain")]
OUT = REPO / "reports" / "act24_sensitivity"
SITE = REPO / "site" / "data" / "act-24" / "fiscal_by_scenario.csv"

# (assumption, low label, low change, high label, high change); a change is {kind: value}
CASES = [
    ("Taxable-income response (ETI)", "0.60", {"behav": {"eti": 0.60}}, "0.15", {"behav": {"eti": 0.15}}),
    ("Migration of $1M+ filers", "1% per point", {"behav": {"migration_elast": 0.01}},
     "0.1% per point", {"behav": {"migration_elast": 0.001}}),
    ("Capital-gains realization response", "2.6", {"behav": {"cg_beta": 2.6}}, "1.6", {"behav": {"cg_beta": 1.6}}),
    ("Top-tail shape (Pareto alpha)", "1.7", {"scen": {"alpha": 1.7}}, "1.4", {"scen": {"alpha": 1.4}}),
    ("Extra growth of incomes over $500K", "+0.3%/yr", {"scen": {"top_premium": 0.003}},
     "+2.3%/yr", {"scen": {"top_premium": 0.023}}),
    ("Income growth, all filers (90% interval)", "low bound", {"growth": "low"}, "high bound", {"growth": "high"}),
    ("Capital-gains level (income held)", "low year", {"gains": "low"}, "high year", {"gains": "high"}),
    ("Nonresident gains level", "TY2018-20", {"nonres": "low"}, "TY2021-22", {"nonres": "high"}),
    ("Solar credit demand after federal repeal", "2024 permit level", {"scen": {"reec": "permits_low"}},
     "no drop", {"scen": {"reec": "pre_obbba"}}),
    ("Solar credit: share used in the year", "50%", {"scen": {"reec_eff_share": 0.50}},
     "80%", {"scen": {"reec_eff_share": 0.80}}),
    ("Solar credit: income limit covers corporations", "yes", {"scen": {"corp_agi_limit": True}}, None, None),
    ("Solar credit: response to the cap", "0.5", {"scen": {"pro_rata_elasticity": 0.5}},
     "0.15", {"scen": {"pro_rata_elasticity": 0.15}}),
    ("Solar credit: reading of the TY2026 cap", "A", {"scen": {"interpretation": "A"}}, None, None),
    ("Solar credit: TY2031 carryforward", "$4M", {"scen": {"reec_cf_m": 4.0}}, "$9M", {"scen": {"reec_cf_m": 9.0}}),
    ("Capital goods credit growth", "1.0%/yr", {"scen": {"cgec_growth": 0.010}},
     "2.5%/yr", {"scen": {"cgec_growth": 0.025}}),
    ("Recession in 2027", "moderate", {"scen": {"macro_shock": "moderate"}}, None, None),
]
# DOTAX_TOP_CLASS_WINDOW per calibrated base; the first is the chain's
BASES = {"mid": "2019-2023", "low": "none", "high": "2022-2022"}
BASE_LABELS = {"low": "TY2023 alone", "high": "TY2022 alone"}
PARTS = {"bracket": "bracket_delta_post_$M", "nonresident": "nonresident_delta_post_$M", "credits": "credit_total_$M",
         "total": "total_impact_$M"}


def _use_pickle(path: Path):
    import _forecast_common as fc
    import forecast_sb3125_enhanced as chain

    fc.CALIBRATED_PKL = chain.CALIBRATED_PKL = path
    return fc, chain


def build_base(path: Path) -> None:
    """Calibrate under this process's DOTAX_TOP_CLASS_WINDOW and save the base at ``path``.

    Called directly, not through ``parallel.isolated``: a spawned process would import the chain again and write to
    ``data/artifacts``. The factors are fitted in another process (:func:`fit_factors`), because the rakes start
    native threads and the factors fork."""
    _, chain = _use_pickle(path)
    chain.calibrate("2")
    if not path.exists():
        raise SystemExit(f"the calibrated base was not written to {path}")


def fit_factors(path: Path) -> None:
    """The base's MID capital-gains factors, beside it."""
    from tax_modeler.calibration.dotax_base import tax_targets_M

    fc, chain = _use_pickle(path)
    mid = chain._scenario("MID")
    factors = fc.open_calibrated(shared=False).gains_factors(
        years=fc.TARGET_YEARS, alpha=mid["alpha"], top_premium=mid["top_premium"])
    path.with_suffix(".json").write_text(json.dumps(
        {"factors": factors, "top_tax_M": list(tax_targets_M().values())[-1]}))


@contextlib.contextmanager
def _patched(change: dict, chain):
    """MID with one assumption moved, in this process only."""
    from tax_modeler.projection import tax_unit_projector as proj
    from tax_modeler.scenarios.behavioral_response import BehavioralParams

    fetch, named, level = proj._fetch_growth_factor, BehavioralParams.__dict__["named"], dict(chain.NONRESIDENT_LEVEL)
    try:
        if "behav" in change:
            params = dataclasses.replace(BehavioralParams.mid(), **change["behav"])
            BehavioralParams.named = classmethod(lambda cls, name: params)
        if "growth" in change:
            bound = f"factor_ci90_{change['growth']}"

            def moved(*a, **k):
                r = fetch(*a, **k)
                return None if r is None else r._replace(factor=getattr(r, bound))
            proj._fetch_growth_factor = moved
        if "nonres" in change:
            chain.NONRESIDENT_LEVEL["MID"] = change["nonres"]
        yield
    finally:
        proj._fetch_growth_factor, BehavioralParams.named = fetch, named
        chain.NONRESIDENT_LEVEL.clear()
        chain.NONRESIDENT_LEVEL.update(level)


def run_case(job):
    """``(key, {part: five-year $M}, {year: total})`` for one case."""
    key, change, pkl = job
    from tax_modeler.calibration.cg_anchor import gains_level_factors

    fc, chain = _use_pickle(Path(pkl))
    factors = {int(y): k for y, k in json.loads(Path(pkl).with_suffix(".json").read_text())["factors"].items()}
    if "gains" in change:
        lv = gains_level_factors()[change["gains"]][1]
        factors = {y: {c: v * lv for c, v in k.items()} for y, k in factors.items()}
    scen = {**chain._scenario("MID"), **change.get("scen", {})}
    with _patched(change, chain), contextlib.redirect_stdout(io.StringIO()):
        rows = chain.run_one_scenario(fc.open_calibrated(shared=False), scenario=scen, target_years=fc.TARGET_YEARS,
                                      cd="2", gains_factors=factors)
    return key, {p: sum(r[c] for r in rows) for p, c in PARTS.items()}, {r["tax_year"]: r["total_impact_$M"] for r in rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--build-base", type=Path)
    ap.add_argument("--fit-factors", type=Path)
    args = ap.parse_args()
    if args.build_base:
        return build_base(args.build_base)
    if args.fit_factors:
        return fit_factors(args.fit_factors)

    import pandas as pd
    from tax_modeler.parallel import forking, process_pool

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="act24_sens_") as tmp:
        pkls = {k: Path(tmp) / f"{k}.pkl" for k in BASES}
        for k, window in BASES.items():   # one at a time: each rake uses every core
            for step in ("--build-base", "--fit-factors"):
                p = subprocess.run([sys.executable, "-W", "ignore", __file__, step, str(pkls[k])], capture_output=True,
                                   text=True, env={**os.environ, "DOTAX_TOP_CLASS_WINDOW": window})
                if p.returncode:
                    raise SystemExit(f"{step} failed for {k}:\n{p.stderr[-3000:]}")
            print(f"base {k} ({window}) {time.perf_counter() - t0:.0f}s", flush=True)
        top = {k: json.loads(p.with_suffix(".json").read_text())["top_tax_M"] for k, p in pkls.items()}
        jobs = [(("mid", "mid"), {}, str(pkls["mid"]))]
        jobs += [((name, side), ch, str(pkls["mid"])) for name, _, lo, _, hi in CASES
                 for side, ch in (("low", lo), ("high", hi)) if ch is not None]
        base_name = "Tax base of $1M+ filers"
        jobs += [((base_name, k), {}, str(pkls[k])) for k in ("low", "high")]
        with process_pool(args.workers) as pool:
            with forking():
                futs = [pool.submit(run_case, j) for j in jobs]
            res = {}
            for f in futs:
                key, parts, years = f.result()
                res[key] = (parts, years)
                print(f"{key[0]} [{key[1]}] {parts['total']:.1f}  {time.perf_counter() - t0:.0f}s", flush=True)

    mid, mid_years = res["mid", "mid"]
    pub = pd.read_csv(SITE).query("scenario == 'MID'").set_index("tax_year")["total_impact_$M"]
    off = {y: round(v - pub[y], 2) for y, v in mid_years.items() if abs(v - pub[y]) > 0.011}
    if off:
        raise SystemExit(f"MID does not reproduce {SITE.relative_to(REPO)}: {off}")
    print(f"MID reproduces the page: {mid['total']:.2f}")

    labels = {(n, "low"): a for n, a, *_ in CASES} | {(n, "high"): c for n, _, _, c, _ in CASES}
    labels |= {(base_name, k): f"{v} (${top[k]:,.0f}M)" for k, v in BASE_LABELS.items()}
    rows = [{"assumption": n, "side": s, "setting": labels[n, s], **{f"{p}_$M": round(v, 2) for p, v in parts.items()},
             **{f"d_{p}_$M": round(v - mid[p], 2) for p, v in parts.items()}}
            for (n, s), (parts, _) in res.items() if n != "mid"]
    df = pd.DataFrame(rows)
    df["swing_$M"] = df.groupby("assumption")["d_total_$M"].transform(lambda d: max(d.max(), 0) - min(d.min(), 0))
    df = df.sort_values(["swing_$M", "assumption", "side"], ascending=[False, True, False], kind="stable")
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "one_at_a_time.csv", index=False)
    (OUT / "mid.json").write_text(json.dumps({"five_year_$M": {k: round(v, 2) for k, v in mid.items()},
                                              "top_class_tax_$M": top}, indent=1) + "\n")
    print(df.drop(columns=[f"{p}_$M" for p in PARTS]).to_string(index=False))


if __name__ == "__main__":
    main()
