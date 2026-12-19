#!/usr/bin/env python3
"""ITEP's estimate of the Act 163 credit sunset, set against this model's, and where the two part.

The Institute on Taxation and Economic Policy modelled the expiry of Act 163 (SLH 2023)'s expansion of the
earned income tax credit (40% back to 20% of the federal credit) and the food/excise credit (the prior table)
at 2027 incomes, for Hawaiʻi Appleseed in December 2026. Its figures, from the workbook's "Results" and
"Results Master" sheets (the summary prints totals rounded to $1M), are in ``data/itep/``:
act163_sunset_2027.csv (totals), act163_by_income_group.csv and act163_by_race.csv.

This script scores the same change at TY2027 on the working-family credits step's population
(``chain/forecast_working_family_credits.py``) four ways:

* **A**  as published: each credit's take-up factor fitted to DOTAX's dollars (it must reproduce the published
  TY2027 row of ``site/data/working-family-credits/revenue_by_year.csv``, or the script stops);
* **B**  every eligible tax unit claims both state credits (take-up 1);
* **C**  B, and the federal EITC at eligibility too (before the IRS-anchored federal take-up);
* **D**  C on the population's own weights, without the IRS rake.

Units counted are tax units with a smaller credit under the reverted law, as ITEP counts "returns with tax
increase". Then, on A and B:

* by income group: tax units ranked by broad cash income (``total_cash_income``, which the step does not age,
  carried to 2027 by each unit's own AGI growth; units with no AGI take the average growth) into ITEP's groups
  (fifths, then the next 15%, next 4% and top 1%). ITEP ranks by its own broader income measure, so the groups
  hold the same shares of tax units but not the same units;
* by race and ethnicity of the primary filer, in ITEP's six groups, with successive-difference standard errors
  from the 80 replicate weights (each raked to the IRS counts on its own, as the step does);
* eligibility for the expanded credits in every year the step builds up to TY2027, at full take-up, which shows
  how the food/excise credit's fixed income limits shrink it as incomes grow;
* checks against the record: the model's TY2023 food/excise claims by DOTAX's income classes (Table A-11), DOTAX's
  food/excise claims 2015-2023 (``data/dotax/food_excise_claims_2015_2023.csv``, from the Department's "Tax Credits
  Claimed" workbooks) and DOTAX's own 2023 revenue estimate for HB1049 HD1 (``data/dotax/hb1049_hd1_revenue_estimate.csv``,
  from its March 1, 2023 testimony to House Finance);
* what the statute's limits on who may claim remove (``food_qualified_share``: dependents, nine-month presence);
* a backcast of TY2016-2022 claims under the old table: the TY2022 population with incomes scaled by Hawaiʻi's QCEW
  private-sector wage (``data/bls/qcew_hawaii_private_annual.csv``), at the TY2023 take-up factor.

Outputs (``runs/itep_comparison/``, published to ``site/data/itep-comparison/`` by ``scripts/build_site.py
--import-runs itep-comparison``): comparison.csv, variants.csv, claims_check.csv, by_income_group.csv,
by_race.csv, eligibility_by_year.csv, nhpi_reporting.csv, claims_by_agi_class.csv, statute_limits.csv,
backcast.csv, dotax_claims_history.csv, dotax_estimate_hb1049.csv, itep_figures.csv, itep_by_income_group.csv, itep_by_race.csv,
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

ITEP_DIR = REPO / "data" / "itep"
ITEP_CSV = ITEP_DIR / "act163_sunset_2027.csv"
ITEP_GROUPS_CSV = ITEP_DIR / "act163_by_income_group.csv"
ITEP_RACE_CSV = ITEP_DIR / "act163_by_race.csv"
DOTAX_HISTORY_CSV = REPO / "data" / "dotax" / "food_excise_claims_2015_2023.csv"
DOTAX_ESTIMATE_CSV = REPO / "data" / "dotax" / "hb1049_hd1_revenue_estimate.csv"
QCEW_CSV = REPO / "data" / "bls" / "qcew_hawaii_private_annual.csv"
PUBLISHED = REPO / "site" / "data" / "working-family-credits" / "revenue_by_year.csv"
YEAR = 2027
SDR = 4 / 80

# ITEP's income groups: shares of tax units, lowest first.
GROUPS = [("Bottom 20%", 0.20), ("Second 20%", 0.20), ("Third 20%", 0.20), ("Fourth 20%", 0.20),
          ("Next 15%", 0.15), ("Next 4%", 0.04), ("Top 1%", 0.01)]
RACES = ["White alone, non-Hispanic", "Asian alone, non-Hispanic",
         "Native Hawaiian/Pacific Islander alone, non-Hispanic", "Other single race alone, non-Hispanic",
         "Hispanic", "Multiple races, non-Hispanic"]


def losses(c: pd.DataFrame) -> dict[str, np.ndarray]:
    """Each unit's loss from each credit, before take-up."""
    out = {k: (c[f"{k}_expanded"] - c[f"{k}_reverted"]).to_numpy() for k in ("eitc", "food")}
    out["combined"] = out["eitc"] + out["food"]
    return out


def score(u: pd.DataFrame, c: pd.DataFrame, p_eitc: float, p_food: float, variant: str) -> dict:
    """The sunset's cost and the units losing each credit, with take-up ``p_*`` applied as the step applies it."""
    w = u["weight"].to_numpy(dtype=float)
    out = {"variant": variant, "tax_units": w.sum()}
    loss = losses(c)
    for credit, p in (("eitc", p_eitc), ("food", p_food)):
        out[f"{credit}_loss_$M"] = float((loss[credit] * w).sum() * p / 1e6)
        out[f"{credit}_units_losing"] = float(w[loss[credit] > 0].sum() * min(p, 1.0))
    out["combined_loss_$M"] = out["eitc_loss_$M"] + out["food_loss_$M"]
    out["combined_units_losing"] = float(w[loss["combined"] > 0].sum())   # at full take-up; under A an upper bound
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


def eligibility_by_year(frames: dict) -> pd.DataFrame:
    """Units eligible for each expanded credit, and what the expansion adds, at full take-up, by tax year."""
    rows = []
    for year, (u, c) in sorted(frames.items()):
        w = u["weight"].to_numpy(dtype=float)
        loss = losses(c)
        for credit in ("eitc", "food"):
            x = c[f"{credit}_expanded"].to_numpy()
            rows.append({"tax_year": year, "credit": credit, "eligible_units": float(w[x > 0].sum()),
                         "expanded_$M": float((x * w).sum() / 1e6),
                         "units_losing": float(w[loss[credit] > 0].sum()),
                         "loss_$M": float((loss[credit] * w).sum() / 1e6)})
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


def broad_income(u: pd.DataFrame) -> np.ndarray:
    """``total_cash_income`` carried from the PUMS year to ``u``'s year by each unit's own AGI growth
    (``income`` over ``income_base_year``)."""
    agi0, agi1 = u["income_base_year"].to_numpy(dtype=float), u["income"].to_numpy(dtype=float)
    w = u["weight"].to_numpy(dtype=float)
    pos = agi0 > 0
    average = np.average(agi1[pos], weights=w[pos]) / np.average(agi0[pos], weights=w[pos])
    growth = np.where(pos, agi1 / np.where(pos, agi0, 1.0), average)
    return u["total_cash_income"].fillna(0).to_numpy(dtype=float) * growth


def income_groups(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Each unit's group index (0 = bottom 20%) by weighted rank of ``x`` in ITEP's group shares."""
    order = np.argsort(x, kind="stable")
    cum = np.cumsum(w[order]) / w.sum()
    edges = np.cumsum([s for _, s in GROUPS])[:-1]
    g = np.empty(len(x), dtype=int)
    g[order] = np.searchsorted(edges, cum - 0.5 * w[order] / w.sum(), side="right")
    return g


def by_income_group(u, c, x, p_eitc, p_food) -> pd.DataFrame:
    w = u["weight"].to_numpy(dtype=float)
    g = income_groups(x, w)
    loss = losses(c)
    p = {"eitc": p_eitc, "food": p_food}
    total_pub = {k: (loss[k] * w).sum() * p[k] for k in p}
    rows = []
    for i, (name, share) in enumerate(GROUPS):
        m = g == i
        row = {"group": name, "share_of_units": share, "units": w[m].sum(), "income_lo": float(x[m].min()),
               "income_hi": float(x[m].max()), "avg_income": float(np.average(x[m], weights=w[m]))}
        for k in ("eitc", "food"):
            lose = m & (loss[k] > 0)
            row[f"{k}_pct_losing_full"] = 100 * w[lose].sum() / w[m].sum()
            row[f"{k}_avg_loss_losers"] = (loss[k] * w)[lose].sum() / w[lose].sum() if lose.any() else 0.0
            row[f"{k}_loss_full_$M"] = (loss[k] * w)[m].sum() / 1e6
            row[f"{k}_loss_published_$M"] = (loss[k] * w)[m].sum() * p[k] / 1e6
            row[f"{k}_share_of_loss"] = (loss[k] * w)[m].sum() * p[k] / total_pub[k]
        rows.append(row)
    return pd.DataFrame(rows)


def race_group(u: pd.DataFrame, persons: pd.DataFrame) -> np.ndarray:
    """ITEP's race and ethnicity groups, from the primary filer (PUMS RAC1P and HISP)."""
    p = persons.set_index("person_id")[["RAC1P", "HISP"]].reindex(u["primary_filer_id"])
    rac = p["RAC1P"].to_numpy(dtype=float)
    hisp = p["HISP"].to_numpy(dtype=float)
    if np.isnan(rac).any():
        raise SystemExit(f"{int(np.isnan(rac).sum())} tax units have no primary filer in the person file")
    out = np.where(rac == 1, RACES[0], np.where(rac == 6, RACES[1], np.where(rac == 7, RACES[2],
                   np.where(rac == 9, RACES[5], RACES[3]))))
    return np.where(hisp > 1, RACES[4], out)


def by_race(u, c, persons, x, reps, p_eitc, p_food) -> pd.DataFrame:
    """Each group's part of the loss (published basis) with SDR standard errors; averages at full take-up."""
    w = u["weight"].to_numpy(dtype=float)
    wr = w[None, :] * reps                                      # (80, n)
    race = race_group(u, persons)
    loss = losses(c)
    pub = {"eitc": loss["eitc"] * p_eitc, "food": loss["food"] * p_food}
    pub["combined"] = pub["eitc"] + pub["food"]

    def se(est: float, reps_est: np.ndarray) -> float:
        return float(np.sqrt(SDR * ((reps_est - est) ** 2).sum()))

    rows = []
    for r in [*RACES, "Total"]:
        m = np.ones(len(w), bool) if r == "Total" else race == r
        row = {"race": r, "sample_units": int(m.sum()), "units": w[m].sum(),
               "share_of_units": w[m].sum() / w.sum(), "avg_income": float(np.average(x[m], weights=w[m]))}
        for k in ("eitc", "food", "combined"):
            tot, tot_r = (pub[k] * w).sum(), wr @ pub[k]
            part, part_r = (pub[k] * w)[m].sum(), wr[:, m] @ pub[k][m]
            row[f"{k}_loss_published_$M"] = part / 1e6
            row[f"{k}_share_of_loss"] = part / tot
            row[f"{k}_share_of_loss_se"] = se(part / tot, part_r / tot_r)
            avg_full, avg_full_r = (loss[k] * w)[m].sum() / w[m].sum(), (wr[:, m] @ loss[k][m]) / wr[:, m].sum(1)
            row[f"{k}_avg_loss_per_unit_full"] = avg_full
            row[f"{k}_avg_loss_per_unit_full_se"] = se(avg_full, avg_full_r)
            lose = m & (loss[k] > 0)
            row[f"{k}_avg_loss_losers_full"] = (loss[k] * w)[lose].sum() / w[lose].sum() if lose.any() else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def claims_by_agi_class(frames: dict, p_food: float, year: int) -> pd.DataFrame:
    """The model's food/excise claims in ``year`` (eligible units times the take-up factor) by DOTAX's income
    classes, against the claims DOTAX reports (Table A-11, classed by Hawaiʻi AGI; the model classes by federal AGI,
    the credit's own test)."""
    u, c = frames[year]
    w = u["weight"].to_numpy(dtype=float)
    agi = u["federal_agi"].fillna(0).to_numpy(dtype=float)
    x = c["food_expanded"].to_numpy()
    hist = pd.read_csv(DOTAX_HISTORY_CSV).set_index("year").loc[year]
    classes = ["<10k", "10-30k", "30-60k", "60-100k", "100-200k", "200k+"]
    k = np.digitize(agi, [10_000, 30_000, 60_000, 100_000, 200_000])
    rows = []
    for i, cl in enumerate(classes):
        e = (k == i) & (x > 0)
        rows.append({"agi_class": cl, "model_eligible": w[e].sum(), "model_claims": w[e].sum() * p_food,
                     "model_$M": (x * w)[e].sum() * p_food / 1e6, "dotax_claims": hist[f"claims_{cl}"],
                     "dotax_returns_n11": hist[f"n11_{cl}"]})
    return pd.DataFrame(rows)


def statute_limits(frames: dict) -> pd.DataFrame:
    """What the food/excise statute's limits on who may claim remove, at full take-up, by tax year: filers who
    could be claimed as someone else's dependent, and members in Hawaiʻi nine months or less
    (``food_qualified_share``)."""
    from tax_modeler.credits.hi_food_excise import (
        ACT163_JOINT,
        ACT163_SINGLE,
        HawaiiFoodExciseParameters,
    )
    from tax_modeler.credits.hi_food_excise import compute_hi_food_excise_for_units as food

    act163 = HawaiiFoodExciseParameters(single=ACT163_SINGLE, joint=ACT163_JOINT)
    rows = []
    for year, (u, c) in sorted(frames.items()):
        w = u["weight"].to_numpy(dtype=float)
        share = u["food_qualified_share"].to_numpy(dtype=float)
        before = food(u.drop(columns="food_qualified_share"), params=act163, out_col="x")["x"].to_numpy()
        e = before > 0
        rows.append({"tax_year": year, "eligible_before": w[e].sum(), "dependents_removed": w[e & (share == 0)].sum(),
                     "exemption_share_not_present": 1 - np.average(share[e & (share > 0)], weights=w[e & (share > 0)]),
                     "eligible_after": w[c["food_expanded"].to_numpy() > 0].sum(),
                     "expanded_$M_before": (before * w).sum() / 1e6,
                     "expanded_$M_after": (c["food_expanded"].to_numpy() * w).sum() / 1e6})
    return pd.DataFrame(rows)


def backcast(frames: dict, p_food: float, wfc) -> pd.DataFrame:
    """TY2016-2022 food/excise claims under the table those years had: the TY2022 population with federal AGI
    scaled by Hawaiʻi's private-sector average weekly wage (QCEW) relative to 2022, at the take-up factor fitted
    to TY2023, against DOTAX's claims. The model does not age incomes back before 2022; this scales them."""
    from tax_modeler.credits.hi_food_excise import (
        PRIOR_JOINT,
        PRIOR_SINGLE,
        HawaiiFoodExciseParameters,
    )
    from tax_modeler.credits.hi_food_excise import compute_hi_food_excise_for_units as food

    prior = HawaiiFoodExciseParameters(single=PRIOR_SINGLE, joint=PRIOR_JOINT)
    wage = pd.read_csv(QCEW_CSV).set_index("year")["annual_avg_wkly_wage"]
    hist = pd.read_csv(DOTAX_HISTORY_CSV).set_index("year")
    u, _ = frames[2022]
    w = u["weight"].to_numpy(dtype=float)
    rows = []
    for year in range(2016, 2023):
        index = wage[year] / wage[2022]
        x = food(u.assign(federal_agi=u["federal_agi"] * index), params=prior, out_col="x")["x"].to_numpy()
        rows.append({"tax_year": year, "wage_index": index, "model_claims": float(w[x > 0].sum() * p_food),
                     "dotax_claims": float(hist.loc[year, "claims"]), "model_$M": float((x * w).sum() * p_food / 1e6),
                     "dotax_$M": float(hist.loc[year, "dollars_k"] / 1e3)})
    return pd.DataFrame(rows)


def nhpi_reporting(persons: pd.DataFrame) -> pd.DataFrame:
    """Residents who report Native Hawaiian or other Pacific Islander race, alone or with another race (person weights)."""
    w = persons["PWGTP"].to_numpy(dtype=float)
    anyp = ((persons["RACNH"] == 1) | (persons["RACPI"] == 1)).to_numpy()
    alone = (persons["RAC1P"] == 7).to_numpy()
    return pd.DataFrame([{"persons_nhpi_alone_or_in_combination": w[anyp].sum(), "persons_nhpi_alone": w[alone].sum(),
                          "share_reporting_another_race": 1 - w[alone].sum() / w[anyp].sum()}])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args()

    from _forecast_common import save_run, silence_noise

    silence_noise()
    import forecast_working_family_credits as wfc

    base, persons = wfc.load_population()
    ratios = wfc.unit_replicate_ratios(base)
    rake = wfc.irs_rake(base, ratios=ratios)   # with each replicate's own factors, as the step builds them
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

    x27 = broad_income(u27)
    reps = wfc._replicate_ratios(u27, ratios, rake.replicates)
    itep = pd.read_csv(ITEP_CSV)
    run_dir = save_run(
        "itep_comparison",
        {"comparison.csv": comparison(itep, variants), "variants.csv": variants,
         "claims_check.csv": claims_check(frames, wfc),
         "by_income_group.csv": by_income_group(u27, c27, x27, p_eitc, p_food),
         "by_race.csv": by_race(u27, c27, persons, x27, reps, p_eitc, p_food),
         "eligibility_by_year.csv": eligibility_by_year(frames), "nhpi_reporting.csv": nhpi_reporting(persons),
         "claims_by_agi_class.csv": claims_by_agi_class(frames, p_food, wfc.CAL_YEAR),
         "statute_limits.csv": statute_limits(frames), "backcast.csv": backcast(frames, p_food, wfc),
         "dotax_claims_history.csv": pd.read_csv(DOTAX_HISTORY_CSV),
         "dotax_estimate_hb1049.csv": pd.read_csv(DOTAX_ESTIMATE_CSV),
         "itep_figures.csv": itep, "itep_by_income_group.csv": pd.read_csv(ITEP_GROUPS_CSV),
         "itep_by_race.csv": pd.read_csv(ITEP_RACE_CSV)},
        script="analyses/itep_act163_comparison.py",
        params={"tax_year": YEAR, "takeup_eitc": round(p_eitc, 4), "takeup_food": round(p_food, 4),
                "variants": {"A": "published (take-up fitted to DOTAX dollars)",
                             "B": "state credits at full take-up",
                             "C": "B plus federal EITC at eligibility",
                             "D": "C without the IRS rake"},
                "income_measure": "total_cash_income aged by the unit's AGI growth",
                "race": "primary filer, RAC1P and HISP", "standard_errors": "SDR, 80 replicates, raked per replicate"},
        inputs={"itep": "ITEP, Hawaii Expiration of EITC and Food Excise Credit Expansion Analysis, "
                        "December 2026 (data/itep/)",
                "published": "site/data/working-family-credits/revenue_by_year.csv"})
    print(variants.to_string(index=False))
    print(f"wrote {run_dir}")


if __name__ == "__main__":
    main()
