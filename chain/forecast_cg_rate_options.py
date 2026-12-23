"""Capital-gains rate options on top of Act 24 (SB 3125 CD2) — revenue + distribution.

Usage:
  python chain/forecast_cg_rate_options.py              # project TY2026-2031, score, plot
  python chain/forecast_cg_rate_options.py --plot-only  # redraw figures from saved CSVs

Question
--------
Act 24 (SLH 2026) added a 13% bracket above $1M (joint) / $750K (HoH) /
$500K (single) and raised the $350K-$1M rates, but left the 7.25% alternative
tax on net capital gains (HRS §235-51(f)) untouched. The gap between the top
rate on wages and the rate on capital gains therefore widened from 3.75 to
5.75 points. If the 2027 Legislature closes it, what does each option raise?

  - "cap9":     raise the alternative-tax rate from 7.25% to 9%
  - "ordinary": tax net capital gains at the ordinary bracket rates
                (repeal the alternative tax)

These are the two options in Hawaii Appleseed's Nov 2025 blog post, whose ITEP
figures ($44M / $85M, TY2026, residents only) were scored on Act 46 brackets.
TY2026 is re-scored here on Act 46 as a check against those figures, and every
Act 24 year is also scored on Act 46 brackets to isolate what Act 24 changed.

Method
------
Population: the same calibrated tax-unit base, $1M+ synthesis and CBO-aged
MID projection as chain/forecast_act24_vs_pre_act46.py.

Capital-gains base: the model's own CG shares come from IRS SOI "net capital
gain (less loss)", which includes short-term gains (already taxed at ordinary
rates) and, above $1M, national tier shares. Against DOTAX that puts ~30% too
much at the top and too little in the $200K-$400K range on this script's
population ($400K+, TY2026; anchor_check.csv). So the base is
re-anchored to DOTAX Table 21 (TY2023): resident net long-term capital gains
eligible for the alternative rate, by Hawaii AGI class, grown to the tax year
with the Hawaii-adjusted CBO capital-gains factor the projection itself uses.
Classes map onto the projected population by weighted income rank (DOTAX Table
A-8 return counts), so income growth does not push gains across fixed nominal
class lines. The model's CG shares set the distribution within each class,
except that TOP_SHARE_1M of the $400K+ class goes to $1M+ filers (see
_TOP_SHARE_NOTE). Gains below the $100K class (3% of the total) are left
unallocated: rates there are under 7.25%, so no option changes their tax.
The anchoring (the DOTAX tables, cg_growth, rank_classes, anchor_nltcg) lives
in tax_modeler.calibration.cg_anchor, shared with the tax simulator, which
scores the same base for every plan.

Tax: the statutory alternative tax rather than the min(bracket, 7.25% x gain)
shortcut that TaxCalculator keeps for the registry systems ("stacked") —
bracket tax on max(TI - NCG, TI taxed below the cap rate) plus the cap rate
on the rest, when that is lower than the regular tax
(tax_modeler.liability.cg_alternative.alternative_tax, which the simulator
uses too).

Behavioral response: realized gains fall by exp(-BETA x the rise in the state
marginal rate on gains). The federal rate is unchanged and state tax is
nondeductible at the margin for the affected filers (the SALT cap binds), so
the state rise is the rise in the combined rate. BETA = 2 (2% per point) is an
elasticity of ~0.6 with respect to the ~31% combined top rate (23.8% federal +
7.25%), mid-range of the long-run estimates from state tax changes (roughly
0.5-0.8). Static results are reported alongside.

Nonresidents: excluded from the headline, as in the ITEP figures, and scored
apart on returns of their own (tax_modeler.calibration.nonresident_cg): DOTAX
Table 21 and A-3 by Hawaii AGI class, which reproduce A-3's TY2018-2023 tax
within 1.2% in total. Their gains fill the brackets from the bottom of their Hawaii
income, and the part of a rate rise their home state credits back draws no
response. Three levels of gains (TY2018-2020, TY2023, TY2021-2022, each
repriced with the Hawaii house price index) and, at the central level, gains
with no other Hawaii income under them.

Level of gains: the base grows TY2023's gains on CBO's national path, which
keeps Hawaii's TY2023 share of the nation's realizations. That share has run
from 0.86x to 1.10x of TY2023's (TY2022 and TY2018) outside TY2019's one-year
spike (1.57x; cg_anchor.gains_level_factors), so the low and high levels score
the law in force at those shares
(gains_range.csv). Forecasts of realizations themselves miss by more: CBO's
own 2027 figure rose 20% between its January 2025 and February 2026 Outlooks.

Requires data/artifacts/sb3125_calibrated_base.pkl (run
chain/forecast_sb3125_enhanced.py --cd 2 first). A full run takes ~25 minutes.

Outputs (runs/cg_rate_options/):
  revenue_by_year.csv       $M by year x law x option x top-share variant
  distribution_ty2027_act24.csv  seven ITEP-style household groups (and
                                 _ty2026_act46, like-for-like with the blog)
  gains_range.csv           resident revenue at the central, low and high levels of
                            gains, law in force, central top share, $M
  nonresident_addon.csv     nonresident revenue by year x option x kind: low / central /
                            high levels and central_gains_only, $M
  anchor_check.csv          model vs DOTAX-anchored gains by class and year
  fig1_revenue_ty2027.png, fig2_distribution_ty2027.png,
  fig3_act24_effect_ty2027.png, fig4_revenue_by_year.png
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)

import numpy as np
import pandas as pd
from tax_modeler import current_law
from tax_modeler.calibration import nonresident_cg
from tax_modeler.calibration.cbo_aging import DEFAULT_VINTAGE

# The DOTAX-anchored gains base, shared with the tax simulator.
from tax_modeler.calibration.cg_anchor import (
    _TOP_SHARE_NOTE,
    BASE_YEAR,
    DOTAX_NLTCG_RES,
    DOTAX_RETURNS_2022,
    DOTAX_TOTAL_RETURNS_2022,
    TOP_SHARE_1M,
    TOP_SHARE_VARIANTS,
    anchor_factors,
    anchor_nltcg,
    cg_growth,
    gains_level_factors,
    income_with_gains,
    outlier_years,
    rank_classes,
)
from tax_modeler.scenarios import recalibrated_population
from tax_modeler.scenarios.act24_population import MID_ALPHA, MID_TOP_PREMIUM

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))   # _forecast_common
OUT_DIR = Path(os.environ.get("CF_RUNS_DIR") or REPO / "runs") / "cg_rate_options"

YEARS = [2026, 2027, 2028, 2029, 2030, 2031]
DIST_YEAR = 2027          # the charted year: a 2027 bill's first tax year
DIST_YEARS = (2026, DIST_YEAR)   # 2026 = like-for-like with the blog's Figure 2

CAP_CURRENT = current_law.GAINS_LIMIT                  # HRS §235-51(f)
OPTIONS = {"cap9": 0.09, "ordinary": None}  # None = no alternative tax
BETA = 2.0                                 # realization semi-elasticity, per unit of rate

# ITEP figures in the Nov 2025 blog post (TY2026, residents, Act 46 brackets).
ITEP_TY2026_M = {"cap9": 44.0, "ordinary": 85.0}

# Chart palette: the navy / slate of the blog's figures, sampled from its PNGs.
NAVY = "#2c304b"
SLATE = "#5b6f94"
INK = "#1a1a1a"
GRID = "#d4d4d4"


# ─────────────────────────────────────────────────────────────────────────────
# Population
# ─────────────────────────────────────────────────────────────────────────────

def build_base() -> pd.DataFrame:
    """Calibrated base + $1M+ synthesis, as chain/forecast_sb3125_vs_fy26base.py builds it
    (``scenarios.recalibrated_population``)."""
    from _forecast_common import open_calibrated

    units, tail_k = recalibrated_population.build_units(open_calibrated(shared=False),
                                                        alpha=MID_ALPHA)
    print(f"  tail_k={tail_k:.4f}", flush=True)
    return units


def project(units: pd.DataFrame, yr: int) -> pd.DataFrame:
    """MID projection to *yr* with target-year itemized deductions (weight > 0 rows only)."""
    projected, _ = recalibrated_population.project(units, year=yr, top_premium=MID_TOP_PREMIUM)
    projected = recalibrated_population.rescore(projected, year=yr)
    return projected[projected["weight"] > 0.01].reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# Tax under §235-51(f) with a given alternative-tax rate
# ─────────────────────────────────────────────────────────────────────────────

class Scorer:
    """Pre-credit Hawaii tax for one population under one bracket system."""

    def __init__(self, df: pd.DataFrame, cfg, calc):
        from tax_modeler.config.tax_system_config import itemized_deductions
        from tax_modeler.liability.hawaii import exemption_counts

        n = len(df)
        self.cfg = cfg
        self.status = df["filing_status"].to_numpy()
        # Same exemption count and deduction rules as TaxCalculator.unit_liabilities.
        ex = np.nan_to_num(exemption_counts(df), nan=1.0)
        sd = np.empty(n)
        for fs in np.unique(self.status):
            sd[self.status == fs] = calc.standard_deduction_for(cfg, fs)
        itemized = itemized_deductions(df)
        if itemized is None:
            itemized = np.zeros(n)
        self.subtract = np.maximum(sd, itemized) + ex * cfg.personal_exemption
        self.sched = {fs: calc._bracket_schedule(cfg, fs) for fs in np.unique(self.status)}

    @staticmethod
    def _bracket(ti, floors, rates, cum):
        idx = np.clip(np.searchsorted(floors, ti, side="right") - 1, 0, len(floors) - 1)
        return cum[idx] + (ti - floors[idx]) * rates[idx], rates[idx]

    def taxable(self, income):
        return np.maximum(0.0, income - self.subtract)

    def tax(self, income, nltcg, cap):
        """Regular tax, or the §235-51(f) alternative tax at rate *cap* if lower
        (``tax_modeler.liability.cg_alternative``, which the tax simulator's
        ``TaxCalculator`` path uses too)."""
        from tax_modeler.liability.cg_alternative import alternative_tax

        ti = self.taxable(income)
        out = np.zeros(len(ti))
        for fs, (floors, rates, cum) in self.sched.items():
            m = self.status == fs
            out[m] = alternative_tax(ti[m], nltcg[m], floors, rates, cum, cap)
        return out

    def marginal_rate(self, income):
        ti = self.taxable(income)
        out = np.zeros(len(ti))
        for fs, (floors, rates, cum) in self.sched.items():
            m = self.status == fs
            out[m] = self._bracket(ti[m], floors, rates, cum)[1]
        return out


def score_option(sc: Scorer, income, nltcg, cap_new, yr, *, behavioral: bool):
    """Per-unit change in pre-credit tax from moving the cap to *cap_new*."""
    base_tax = sc.tax(income, nltcg, CAP_CURRENT)
    if not behavioral:
        return sc.tax(income, nltcg, cap_new) - base_tax
    mr = sc.marginal_rate(income)
    state0 = np.minimum(mr, CAP_CURRENT)
    state1 = mr if cap_new is None else np.minimum(mr, cap_new)
    d_tau = np.maximum(0.0, state1 - state0)
    kept = nltcg * np.exp(-BETA * d_tau)
    income1 = income - (nltcg - kept)
    return sc.tax(income1, kept, cap_new) - base_tax


# ─────────────────────────────────────────────────────────────────────────────
# Distribution: ITEP-style household groups
# ─────────────────────────────────────────────────────────────────────────────

_GROUPS = [("Lowest 20%", 0.00, 0.20), ("Second 20%", 0.20, 0.40),
           ("Middle 20%", 0.40, 0.60), ("Fourth 20%", 0.60, 0.80),
           ("Next 15%", 0.80, 0.95), ("Next 4%", 0.95, 0.99), ("Top 1%", 0.99, 1.00)]


def distribution(df: pd.DataFrame, changes: dict[str, np.ndarray]) -> pd.DataFrame:
    """Average change per household by ITEP-style group.

    Households are ranked on summed total cash income (TCI) and cut at
    percentiles of the PUMS household weight (WGTP, which every unit of a
    household shares), as compute_quintile_breaks does for the repo's
    ITEP-anchored quintiles, so each group holds its share of households. As
    in generate_quintile_report, dollar totals are sums over tax units of
    each unit's calibrated filer weight x change, and per-household averages
    divide them by the group's WGTP households.
    """
    hh = df["hh_id"].to_numpy()
    col = "total_cash_income" if "total_cash_income" in df.columns else "income"
    frame = pd.DataFrame({"hh_id": hh, "tci": df[col].to_numpy(float),
                          "fw": df["weight"].to_numpy(float),
                          "hw": df["hh_weight"].to_numpy(float)})
    for k, v in changes.items():
        frame[k] = v * frame["fw"]            # weighted $ per unit
        frame[f"{k}_raw"] = v                 # the unit's own change
    agg = {"tci": "sum", "hw": "first", **{k: "sum" for k in changes},
           **{f"{k}_raw": "sum" for k in changes}}
    h = frame.groupby("hh_id").agg(agg).sort_values("tci").reset_index()
    cum = (h["hw"].cumsum() - h["hw"] / 2) / h["hw"].sum()
    rows = []
    for name, lo, hi in _GROUPS:
        m = (cum > lo) & (cum <= hi) if lo > 0 else (cum <= hi)
        g = h[m]
        row = {"group": name, "tci_lo": g["tci"].min(), "tci_hi": g["tci"].max(),
               "households": g["hw"].sum()}
        for k in changes:
            row[f"avg_{k}"] = g[k].sum() / g["hw"].sum()
            row[f"total_{k}_M"] = g[k].sum() / 1e6
            row[f"pct_hh_up_{k}"] = g.loc[g[f"{k}_raw"] >= 1.0, "hw"].sum() / g["hw"].sum() * 100
        rows.append(row)
    out = pd.DataFrame(rows)
    for k in changes:
        out[f"share_{k}"] = out[f"total_{k}_M"] / out[f"total_{k}_M"].sum()
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Driver
# ─────────────────────────────────────────────────────────────────────────────

def _nonresident_rows(yr: int, cfg) -> list[dict]:
    """Nonresidents' revenue by option under *cfg* (the law in force in *yr*),
    scored on their own returns (``tax_modeler.calibration.nonresident_cg``):
    three levels of gains and, at the central level, the gains-only placement."""
    rows = []
    for opt, cap in OPTIONS.items():
        cells = {}
        for level in nonresident_cg.LEVEL_YEARS:
            for placement in nonresident_cg.GAIN_PLACEMENTS:
                if placement != "central" and level != "central":
                    continue
                key = level if placement == "central" else f"{level}_{placement}"
                cells[key] = nonresident_cg.score(cfg, yr, cap, level=level, placement=placement, beta=BETA,
                                                  offset_share=None)
        for kind in ("static", "behavioral"):
            rows.append({"tax_year": yr, "option": opt, "kind": kind,
                         **{f"{k}_M": v[f"{kind}_M"] for k, v in cells.items()},
                         "gains_central_M": cells["central"]["gains_M"]})
    return rows


def run() -> None:
    from tax_modeler.config.tax_system_config import TaxCalculator
    from tax_modeler.config.tax_system_config import TaxSystemRegistry as R

    wall = time.perf_counter()
    print("Building calibrated base...", flush=True)
    units = build_base()
    calc = TaxCalculator()

    # Each year projects and scores the same base on its own, so the years
    # run in forked workers and come back in YEARS order.
    def one_year(yr):
        rev_rows, anchor_rows, nr_rows, range_rows, dists = [], [], [], [], {}
        t0 = time.perf_counter()
        print(f"  TY {yr}: projecting...", flush=True)
        df = project(units, yr)
        # Income with the central gains in it, as the Act 24 page and the simulator score it; the other top shares and
        # levels below move gains within that income.
        income = income_with_gains(df, anchor_factors(df, yr))
        w = df["weight"].to_numpy(float)
        laws = {"act46": R.get_act46_system(yr)}
        if yr >= 2027:
            laws["act24"] = R.get_sb3125_cd2_system(yr)
        headline = "act24" if yr >= 2027 else "act46"   # the law in force that year
        scorers = {law: Scorer(df, cfg, calc) for law, cfg in laws.items()}

        dist_changes = {}
        for variant, share in TOP_SHARE_VARIANTS.items():
            nltcg, _labels, rows = anchor_nltcg(df, yr, share)
            if variant == "central":
                anchor_rows += rows
            for law, sc in scorers.items():
                for opt, cap in OPTIONS.items():
                    stat = score_option(sc, income, nltcg, cap, yr, behavioral=False)
                    beh = score_option(sc, income, nltcg, cap, yr, behavioral=True)
                    rev_rows.append({
                        "tax_year": yr, "law": law, "option": opt, "top_share": variant,
                        "static_M": float((stat * w).sum() / 1e6),
                        "behavioral_M": float((beh * w).sum() / 1e6),
                        "nltcg_M": float((nltcg * w).sum() / 1e6),
                    })
                    if variant == "central" and law == headline and yr in DIST_YEARS:
                        dist_changes[f"{opt}_static"] = stat
                        dist_changes[f"{opt}_behavioral"] = beh
        levels = {"central": (BASE_YEAR, 1.0), **gains_level_factors()}
        for level, (share_year, factor) in levels.items():
            nltcg, _labels, _rows = anchor_nltcg(df, yr, TOP_SHARE_1M, level=factor)
            for opt, cap in OPTIONS.items():
                stat = score_option(scorers[headline], income, nltcg, cap, yr, behavioral=False)
                beh = score_option(scorers[headline], income, nltcg, cap, yr, behavioral=True)
                range_rows.append({
                    "tax_year": yr, "law": headline, "option": opt, "level": level,
                    "share_year": share_year, "level_factor": factor,
                    "static_M": float((stat * w).sum() / 1e6),
                    "behavioral_M": float((beh * w).sum() / 1e6),
                    "nltcg_M": float((nltcg * w).sum() / 1e6),
                })
        if dist_changes:
            dists[(yr, headline)] = distribution(df, dist_changes)
        nr_rows += _nonresident_rows(yr, laws[headline])
        print(f"    TY {yr} done in {time.perf_counter() - t0:.0f}s", flush=True)
        return rev_rows, anchor_rows, nr_rows, range_rows, dists

    from tax_modeler.parallel import fork_map
    rev_rows, anchor_rows, nr_rows, range_rows, dists = [], [], [], [], {}
    for yr_rev, yr_anchor, yr_nr, yr_range, yr_dists in fork_map(one_year, YEARS):
        rev_rows += yr_rev
        anchor_rows += yr_anchor
        nr_rows += yr_nr
        range_rows += yr_range
        dists.update(yr_dists)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rev = pd.DataFrame(rev_rows)
    rev.to_csv(OUT_DIR / "revenue_by_year.csv", index=False)
    pd.DataFrame(anchor_rows).to_csv(OUT_DIR / "anchor_check.csv", index=False)
    nr = pd.DataFrame(nr_rows)
    nr.to_csv(OUT_DIR / "nonresident_addon.csv", index=False)
    rng = pd.DataFrame(range_rows)
    rng.to_csv(OUT_DIR / "gains_range.csv", index=False)
    for (yr, law), frame in dists.items():
        frame.to_csv(OUT_DIR / f"distribution_ty{yr}_{law}.csv", index=False)
    _print_summary(rev, dists, nr, rng)
    plot_figures()

    from _forecast_common import cache_provenance
    from tax_modeler.runs import write_run_manifest
    write_run_manifest(
        OUT_DIR, script="chain/forecast_cg_rate_options.py",
        params={"years": YEARS, "dist_years": DIST_YEARS, "beta": BETA,
                "top_share_variants": TOP_SHARE_VARIANTS, "cap_current": CAP_CURRENT,
                "gains_levels": {"share_years": [min(DOTAX_NLTCG_RES), max(DOTAX_NLTCG_RES)],
                                 "outlier_years": outlier_years(),
                                 "central": {"share_year": BASE_YEAR, "factor": 1.0},
                                 **{k: {"share_year": y, "factor": f}
                                    for k, (y, f) in gains_level_factors().items()}},
                "options": dict(OPTIONS), "alpha": MID_ALPHA,
                "top_premium": MID_TOP_PREMIUM, "cbo_vintage": DEFAULT_VINTAGE},
        inputs={"tax_unit_cache": cache_provenance(),
                "dotax": "Hawaii Individual Income Tax Statistics TY2018-2023, Tables 21/A-1/A-3/A-8",
                "seller_origin": "Honolulu owner rolls 2023-12-05 and latest OWNINFO pull, scripts/nonresident_seller_origin.py"},
    )
    print(f"\nSaved to {OUT_DIR}/  ({time.perf_counter() - wall:.0f}s)", flush=True)


def _print_summary(rev: pd.DataFrame, dists: dict, nr: pd.DataFrame, rng: pd.DataFrame) -> None:
    pd.set_option("display.width", 200)
    c = rev[rev["top_share"] == "central"]
    print("\n" + "=" * 96)
    print("Capital-gains options — resident revenue, $M (central top share; static / behavioral)")
    print("=" * 96)
    for law in ["act46", "act24"]:
        sub = c[c["law"] == law]
        if sub.empty:
            continue
        print(f"\n{law.upper()} brackets")
        for yr, g in sub.groupby("tax_year"):
            cells = "  ".join(
                f"{opt:9s} {r.static_M:6.1f} / {r.behavioral_M:6.1f}"
                for opt, r in g.set_index("option").iterrows())
            print(f"  TY{yr}  base ${g['nltcg_M'].iloc[0]:,.0f}M   {cells}")
    ty26 = c[(c["tax_year"] == 2026) & (c["law"] == "act46")].set_index("option")
    print("\nTY2026 check vs ITEP (blog):",
          ", ".join(f"{o} static {ty26.loc[o, 'static_M']:.0f} / behavioral "
                    f"{ty26.loc[o, 'behavioral_M']:.0f} vs ITEP {ITEP_TY2026_M[o]:.0f}"
                    for o in OPTIONS))
    print("\nTop-share sensitivity, TY2027 Act 24 (behavioral):")
    s = rev[(rev["tax_year"] == 2027) & (rev["law"] == "act24")]
    print(s.pivot(index="top_share", columns="option", values="behavioral_M").round(1))
    for (yr, law), dist in dists.items():
        print(f"\nDistribution TY{yr} ({law}, ordinary rates):")
        print(dist[["group", "tci_lo", "tci_hi", "households", "avg_ordinary_static",
                    "avg_ordinary_behavioral", "share_ordinary_behavioral"]]
              .round(2).to_string(index=False))
    print("\nLevel of gains, law in force (behavioral):")
    print(rng.pivot_table(index=["tax_year", "option"], columns="level", values="behavioral_M").round(1))
    print("\nNonresident add-on, $M:")
    print(nr.round(1).to_string(index=False))


# ─────────────────────────────────────────────────────────────────────────────
# Figures — the blog's layout and palette
# ─────────────────────────────────────────────────────────────────────────────

def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 17, "axes.edgecolor": GRID, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK, "text.color": INK,
        "text.parse_math": False,          # "$31,600–$67,800" is money, not math
    })
    return plt


def _money(v: float) -> str:
    return f"${v:,.0f}"


def _columns(plt, path: Path, categories: list[str], series: list[tuple[str, str, list[float]]],
             *, width: float, step: float, label_fmt, tick_kw=None, legend=True) -> None:
    """Grouped columns in the blog's layout: legend on top, dollar gridlines, 1500x1000.

    *series* is [(legend label, color, values per category)]. Axes, ticks and
    legend are laid out first so the rounded data-ends can be sized in pixels.
    """
    from matplotlib.lines import Line2D
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as MPath
    from matplotlib.ticker import FuncFormatter, MultipleLocator

    fig, ax = plt.subplots(figsize=(10, 20 / 3), dpi=150)
    fig.patch.set_facecolor("white")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#8a8a8a")
    ax.yaxis.grid(True, color=GRID, linewidth=1.0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0, pad=8)

    n_cat, n_ser = len(categories), len(series)
    top = max(max(v) for _, _, v in series)
    ax.set_xlim(-0.6, n_cat - 0.4)
    ax.set_ylim(0, np.ceil(top * 1.12 / step) * step)
    ax.yaxis.set_major_locator(MultipleLocator(step))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: _money(v)))
    ax.set_xticks(range(n_cat))
    ax.set_xticklabels(categories, **(tick_kw or {}))
    if legend and n_ser > 1:
        handles = [Line2D([0], [0], marker="s", color="white", markerfacecolor=c,
                          markersize=16, label=lab) for lab, c, _ in series]
        ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0),
                  ncol=n_ser, frameon=False, handletextpad=0.4, columnspacing=1.6)
    fig.tight_layout()
    fig.canvas.draw()

    bbox = ax.get_window_extent()
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    px_x, px_y = (x1 - x0) / bbox.width, (y1 - y0) / bbox.height
    gap = 3 * px_x                                 # surface gap between touching columns
    for i, (_, color, values) in enumerate(series):
        for j, v in enumerate(values):
            x = j + (i - (n_ser - 1) / 2) * (width + gap)
            if v > 0:
                rx, ry = min(8 * px_x, width / 2), min(8 * px_y, v)
                lft, rgt = x - width / 2, x + width / 2
                verts = [(lft, 0), (lft, v - ry), (lft, v), (lft + rx, v), (rgt - rx, v),
                         (rgt, v), (rgt, v - ry), (rgt, 0), (lft, 0)]
                codes = [MPath.MOVETO, MPath.LINETO, MPath.CURVE3, MPath.CURVE3,
                         MPath.LINETO, MPath.CURVE3, MPath.CURVE3, MPath.LINETO,
                         MPath.CLOSEPOLY]
                ax.add_patch(PathPatch(MPath(verts, codes), facecolor=color, edgecolor="none"))
            ax.text(x, max(v, 0) + 10 * px_y, label_fmt(v), ha="center", va="bottom",
                    fontsize=16 if n_ser * n_cat <= 8 else 14, color=INK)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def plot_figures() -> None:
    plt = _style()
    rev = pd.read_csv(OUT_DIR / "revenue_by_year.csv")
    dist = pd.read_csv(OUT_DIR / f"distribution_ty{DIST_YEAR}_act24.csv")
    c = rev[rev["top_share"] == "central"].set_index(["tax_year", "law", "option"])
    val = lambda yr, law, opt: float(c.loc[(yr, law, opt), "behavioral_M"]) * 1e6  # noqa: E731
    names = {"cap9": "9% Rate", "ordinary": "Same Rate As Ordinary Income"}
    colors = {"cap9": NAVY, "ordinary": SLATE}
    to_million = lambda v: _money(round(v, -6))  # noqa: E731

    # Figure 1: the two options, first year under Act 24 brackets.
    _columns(plt, OUT_DIR / "fig1_revenue_ty2027.png", ["Revenue"],
             [(names[o], colors[o], [val(DIST_YEAR, "act24", o)]) for o in OPTIONS],
             width=0.3, step=25e6, label_fmt=to_million)

    # Figure 2: average increase per household under ordinary rates.
    # Cut points midway between adjacent groups, labeled the way ITEP's are.
    cuts = [round((a + b) / 2, -2) for a, b in zip(dist.tci_hi[:-1], dist.tci_lo[1:], strict=True)]
    labels = [f"Below ${cuts[0]:,.0f}", f"${cuts[0]:,.0f}–${cuts[1]:,.0f}"]
    labels += [f"${lo + 1:,.0f}–${hi:,.0f}" for lo, hi in zip(cuts[1:-1], cuts[2:], strict=True)]
    labels.append(f"${cuts[-1] + 1:,.0f} and Above")
    avg = dist["avg_ordinary_behavioral"].tolist()
    _columns(plt, OUT_DIR / "fig2_distribution_ty2027.png", labels,
             [("Same Rate As Ordinary Income", SLATE, avg)],
             width=0.62, step=5000 if max(avg) > 20000 else 2500,
             label_fmt=lambda v: _money(v),
             tick_kw={"rotation": 45, "ha": "right", "rotation_mode": "anchor", "fontsize": 15})

    # Figure 3: what Act 24 changed — the same tax year on old vs new brackets.
    laws = [("act46", "Act 46 rates\n(if Act 24 had not passed)"),
            ("act24", "Act 24 rates\n(current law)")]
    _columns(plt, OUT_DIR / "fig3_act24_effect_ty2027.png", [t for _, t in laws],
             [(names[o], colors[o], [val(DIST_YEAR, law, o) for law, _ in laws]) for o in OPTIONS],
             width=0.34, step=25e6, label_fmt=lambda v: f"${v / 1e6:,.0f}M")

    # Figure 4: the five-year window under Act 24.
    yrs = [y for y in YEARS if y >= 2027]
    _columns(plt, OUT_DIR / "fig4_revenue_by_year.png", [str(y) for y in yrs],
             [(names[o], colors[o], [val(y, "act24", o) for y in yrs]) for o in OPTIONS],
             width=0.36, step=50e6, label_fmt=lambda v: f"${v / 1e6:,.0f}M")
    print(f"Figures written to {OUT_DIR}/", flush=True)


def _parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--plot-only", action="store_true",
                   help="Redraw figures from the CSVs of a previous run.")
    return p.parse_args()


if __name__ == "__main__":
    if _parse_args().plot_only:
        plot_figures()
    else:
        run()
