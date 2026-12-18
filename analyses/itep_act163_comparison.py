#!/usr/bin/env python3
"""ITEP's estimate of the Act 163 credit sunset, set against this model's, and where the two part.

The Institute on Taxation and Economic Policy modelled the expiry of Act 163 (SLH 2023)'s expansion of the
earned income tax credit (40% back to 20% of the federal credit) and the food/excise credit (the prior table)
at 2027 incomes, for Hawaiʻi Appleseed in December 2026. Its figures, from the workbook's "Results Master"
sheet (the "Results" sheet prints them rounded to $1M), are in ``data/itep/act163_sunset_2027.csv``.

This script scores the same change at TY2027 on the working-family credits step's population
(``chain/forecast_working_family_credits.py``) four ways:

* **A**  as published: each credit's take-up factor fitted to DOTAX's dollars (it must reproduce the published
  TY2027 row of ``site/data/working-family-credits/revenue_by_year.csv``, or the script stops);
* **B**  every eligible tax unit claims both state credits (take-up 1);
* **C**  B, and the federal EITC at eligibility too (before the IRS-anchored federal take-up);
* **D**  C on the population's own weights, without the IRS rake.

Units counted are tax units with a smaller credit under the reverted law, as ITEP counts "returns with tax
increase". It also checks the full-take-up population against what DOTAX paid in the years it reports.

Outputs (``runs/itep_comparison/``, published to ``site/data/itep-comparison/`` by ``scripts/build_site.py
--import-runs itep-comparison``): comparison.csv, variants.csv, claims_check.csv, itep_figures.csv,
manifest.json. Not on the chain: rerun it after the working-family step's figures change.

    uv run python analyses/itep_act163_comparison.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "chain"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ITEP_CSV = REPO / "data" / "itep" / "act163_sunset_2027.csv"
PUBLISHED = REPO / "site" / "data" / "working-family-credits" / "revenue_by_year.csv"
YEAR = 2027


def score(u: pd.DataFrame, c: pd.DataFrame, p_eitc: float, p_food: float, variant: str) -> dict:
    """The sunset's cost and the units losing each credit, with take-up ``p_*`` applied as the step applies it."""
    w = u["weight"].to_numpy(dtype=float)
    out = {"variant": variant, "tax_units": w.sum()}
    for credit, p in (("eitc", p_eitc), ("food", p_food)):
        loss = (c[f"{credit}_expanded"] - c[f"{credit}_reverted"]).to_numpy()
        out[f"{credit}_loss_$M"] = float((loss * w).sum() * p / 1e6)
        out[f"{credit}_units_losing"] = float(w[loss > 0].sum() * min(p, 1.0))
    both = ((c["eitc_expanded"] - c["eitc_reverted"]) + (c["food_expanded"] - c["food_reverted"])).to_numpy()
    out["combined_loss_$M"] = out["eitc_loss_$M"] + out["food_loss_$M"]
    out["combined_units_losing"] = float(w[both > 0].sum())   # at full take-up; under A an upper bound
    return out


def claims_check(frames: dict, wfc) -> pd.DataFrame:
    """Every eligible unit claiming, against what DOTAX paid, in the year each credit is fitted to."""
    from tax_modeler.calibration import dotax_base

    rows = []
    for credit, year, dotax in (
        ("food", wfc.CAL_YEAR, {"claims": wfc.dotax()[wfc.CAL_YEAR]["food_claims"],
                                "dollars_M": wfc.dotax()[wfc.CAL_YEAR]["food_$M"]}),
        ("eitc", wfc.EITC_CAL_YEAR, dotax_base.eitc_new_credit(wfc.EITC_CAL_YEAR)),
    ):
        u, c = frames[year]
        w = u["weight"].to_numpy(dtype=float)
        x = c[f"{credit}_expanded"].to_numpy()
        rows.append({"credit": credit, "tax_year": year,
                     "eligible_units": float(w[x > 0].sum()), "eligible_$M": float((x * w).sum() / 1e6),
                     "dotax_claims": float(dotax["claims"]), "dotax_$M": float(dotax["dollars_M"])})
    return pd.DataFrame(rows)


def comparison(itep: pd.DataFrame, v: pd.DataFrame) -> pd.DataFrame:
    """ITEP against variants A to C, credit by credit, with the gap split into its parts."""
    by = v.set_index("variant")
    a, b, cc = by.loc["A"], by.loc["B"], by.loc["C"]
    rows = []
    for r in itep.itertuples():
        k = r.credit
        itep_m = r.tax_change_thousands / 1e3
        row = {"credit": k, "itep_$M": itep_m, "itep_headline_$M": r.headline_thousands / 1e3,
               "itep_units_losing": r.returns_with_increase, "itep_avg_loss": r.avg_increase,
               "itep_tax_units": r.returns_with_increase / r.share_of_returns_with_increase,
               "published_$M": a[f"{k}_loss_$M"], "full_takeup_$M": b[f"{k}_loss_$M"],
               "full_federal_$M": cc[f"{k}_loss_$M"],
               "full_takeup_units_losing": b[f"{k}_units_losing"]}
        row["full_takeup_avg_loss"] = row["full_takeup_$M"] * 1e6 / row["full_takeup_units_losing"]
        row["gap_$M"] = itep_m - row["published_$M"]
        row["gap_state_takeup_$M"] = row["full_takeup_$M"] - row["published_$M"]
        row["gap_federal_takeup_$M"] = row["full_federal_$M"] - row["full_takeup_$M"]
        row["gap_remaining_$M"] = itep_m - row["full_federal_$M"]
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args()

    from _forecast_common import save_run, silence_noise

    silence_noise()
    import forecast_working_family_credits as wfc
    import poverty_impact_report as pir

    base, _ = wfc.load_population()
    rake = wfc.irs_rake(base, per_replicate=False)    # the headline factors; replicates are not used here
    # The step builds its years in this order and ageing draws random numbers, so building them the same way is
    # what reproduces its TY2027 figures.
    frames = {}
    for yr in (y for y in wfc.YEARS if y <= YEAR):
        u = wfc.units_for_year(base, yr, rake)
        frames[yr] = (u, wfc.state_credits(u))
    p_eitc, p_food, _ = wfc.takeup_factors(frames)
    u27, c27 = frames[YEAR]
    _, pre = wfc._aged_and_reweighted(base, YEAR, rake)
    _, pre_nr = wfc._aged_and_reweighted(base, YEAR, None)
    del pir   # imported for the step's own sys.path setup only

    variants = pd.DataFrame([
        score(u27, c27, p_eitc, p_food, "A"),
        score(u27, c27, 1.0, 1.0, "B"),
        score(pre, wfc.state_credits(pre), 1.0, 1.0, "C"),
        score(pre_nr, wfc.state_credits(pre_nr), 1.0, 1.0, "D"),
    ])

    pub = pd.read_csv(PUBLISHED).set_index("tax_year").loc[YEAR]
    a = variants.iloc[0]
    for credit in ("eitc", "food"):
        if not np.isclose(a[f"{credit}_loss_$M"], pub[f"{credit}_loss_$M"], rtol=1e-6):
            raise SystemExit(f"variant A does not reproduce the published TY{YEAR} {credit} loss: "
                             f"{a[f'{credit}_loss_$M']:.4f} vs {pub[f'{credit}_loss_$M']:.4f}")

    itep = pd.read_csv(ITEP_CSV)
    run_dir = save_run(
        "itep_comparison",
        {"comparison.csv": comparison(itep, variants), "variants.csv": variants,
         "claims_check.csv": claims_check(frames, wfc), "itep_figures.csv": itep},
        script="analyses/itep_act163_comparison.py",
        params={"tax_year": YEAR, "takeup_eitc": round(p_eitc, 4), "takeup_food": round(p_food, 4),
                "variants": {"A": "published (take-up fitted to DOTAX dollars)",
                             "B": "state credits at full take-up",
                             "C": "B plus federal EITC at eligibility",
                             "D": "C without the IRS rake"}},
        inputs={"itep": "ITEP, Hawaii Expiration of EITC and Food Excise Credit Expansion Analysis, "
                        "December 2026 (data/itep/act163_sunset_2027.csv)",
                "published": "site/data/working-family-credits/revenue_by_year.csv"})
    print(variants.to_string(index=False))
    print(f"wrote {run_dir}")


if __name__ == "__main__":
    main()
