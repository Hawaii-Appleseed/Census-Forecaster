"""Working-family tax credits after Act 163 expires: revenue, distribution, poverty.

Usage:
  python chain/forecast_working_family_credits.py                   # TY2022-2031, writes runs/working_family_credits/
  python chain/forecast_working_family_credits.py --no-irs-reweight # the figures published before 2026-11-05

Question
--------
Act 163 (SLH 2023) expanded three of Hawaii's working-family credits for tax
years 2023-2027:

  - Earned income tax credit (HRS §235-55.75): 20% -> 40% of the federal EITC
    (refundable since Act 114, 2022).
  - Refundable food/excise tax credit (HRS §235-55.85): the per-exemption table
    raised from $35-$110 to $70-$220 and extended $10,000 up the income scale.
  - Child and dependent care credit (HRS §235-55.6, §1 of the Act): the limit
    on employment-related expenses taken into account, subsection (c), raised
    from $2,400 (one qualifying individual) / $4,800 (two or more) to $10,000 /
    $20,000. Nothing else in the section changed: the credit was already
    refundable, and its percentage (25% to $25,000 of AGI, one point lower per
    further $5,000, 15% above $50,000) is the same under both limits.

Act 163 is repealed on December 31, 2027 and each section (for §235-55.6,
subsection (c)) is reenacted as it read before it (L 2023, c 163, §5). The 2026
session did not extend it (HB 2306's extension, which would also have rewritten
the care credit's percentages, was not enacted; Act 24 does not touch
§235-55.6). So from TY2028 the credits return to 20% of federal, the pre-2023
food/excise table and the $2,400 / $4,800 care limits. What do working families
lose, and what would renewing the expansions cost? The scenario keeps its name
(``act163_sunset``): all three expansions come from the same act and the same
repeal.

Method
------
Population: tax units built from the 2024 1-year Hawaii PUMS with real
dependents (scripts/poverty_impact_report.py's pipeline), projected to each
tax year with CBO per-component aging. The tax-unit weights are first fitted,
household by household, to the IRS's Hawaii returns in the seven AGI classes
from $1 to $500,000 (tax_modeler.calibration.irs_household_rake; the factors
are found on the population aged to TY2023, the IRS table's year, and carried
to every year); then short with-children EITC buckets are lifted to IRS Hawaii
targets (the production poverty pipeline's default) and federal EITC take-up is
anchored to IRS counts. Only the tax-unit weight moves: the Census household
and person weights behind the poverty and household-fifth figures do not.
Each of the 80 replicate weights is raked to the same IRS counts on its own, so
the standard errors measure the sampling of everything except those counts.
Federal EITC parameters past TY2025 are CPI-extrapolated.

State credits: each tax unit's credit under the expanded law (40%; Act 163
tables and limits) and the reverted law (20%; prior table and limits), computed from the statutory
schedules in tax_modeler.credits. The food/excise credit is tested on federal AGI and applies the statute's
limits on who may claim (no filer who could be claimed as someone else's dependent; only members present more
than nine months: ``food_qualified_share``). Tested against DOTAX's claims by AGI class in TY2023 (fitted) and
TY2022 (not), a claim rate that varies with filing or income added nothing once those limits were applied
(``analyses/itep_act163_comparison.py``). Take-up is a uniform factor per credit, held
constant, set so modeled dollars match DOTAX in the latest year it reports each
credit:
  - EITC: TY2024, DOTAX's Earned Income Tax Credit Report (Act 107), Table 1's
    NEW credit claimed for the year, all filers: $76.98M on 78,399 claims.
    New, not applied: applied ($78.5M) adds legacy nonrefundable carryforwards
    that the 40% rate does not touch and Act 25 (2025) ends.
  - Food/excise: TY2023, "Tax Credits Claimed by Hawaiʻi Taxpayers" Table A-1:
    $63.96M (the report that carries this credit).
  - Child and dependent care: TY2023, the same table, "Tax Credit for Child and
    Dependent Care Expenses": $14.82M on 18,119 claims. The latest edition is
    TY2023 (the TY2024 workbook is not yet published).
Checks: the EITC report's claims, its distribution by federal AGI range and by
filing status (eitc_check_ty2024.csv); the Credits Claimed claim counts; and,
out of sample, TY2023 EITC dollars, TY2022 food/excise dollars under the old
table ($24.96M) and TY2022 care-credit dollars under the old limits ($6.48M on
16,415 claims, the year before Act 163's limits applied).

Care credit, expenses and what is simplified (credits/hi_cdcc.py has the schedule):
the PUMS has no childcare spending, so a unit's expenses are drawn from Hawaii CPS ASEC
donors (SPM_CHILDCAREXPNS), pooled over ASEC 2022-2025 in calendar-2023 dollars (123 paying
of 848 families with a child under 13). The unit's credit is the probability that a family
at its AGI pays (hi_cdcc.pay_probability: the donors' 6.7% under $50,000, then the rates that
match IRS Table 2's federal child and dependent care credit returns, 22% to 41%) times the mean
of the statutory credit over the paying donors' spending for its number of children under 13
(bins: one, two or more), not the cell mean the SPM subtraction uses. A cell mean is about $400 for these families and puts nearly all of them under
the old $2,400 limit, so the expansion would be worth nothing and the old-law credit
would equal the new one (tried: $10.3M under either limit, against DOTAX's $6.5M and
$14.8M). Only 15% of Hawaii donor families with a child under 13 report any spending,
and a few report a great deal, which is what the $10,000 / $20,000 limits are for. The
donor sample is small, so income is not a bin for the amounts: the percentage (by AGI), the
payment probability and the earned-income limit carry the income gradient. Qualifying individuals
are dependents under 13 on the frame (disabled dependents, a disabled spouse and
student spouses' deemed income are not modeled), a unit must have earned income
(married joint filers: the lesser spouse's earnings, scaled to the aged total) and married
filing separately gets nothing. The §129 dependent care assistance exclusion that
reduces the limit, payments to relatives, the provider-ID requirement and nonresident
part-year rules are not modeled. Children's ages are the PUMS ages (not rolled forward to
the tax year) and the donor sample's spending is not indexed. The take-up factor, like
the others, is a dollar scale (here 0.763; the population's credits are 31% over the Department's
before it); the claim counts it implies are about four fifths of DOTAX's, because the CPS
sample's few payers pay more than the average claimant.

Food/excise amounts are fixed dollars and income ceilings are not indexed, so
the credit shrinks in real terms as incomes grow; the EITC follows the
inflation-indexed federal credit.

Poverty: SPM poverty in TY2028 with the expansions renewed (baseline) vs
expired (scenario ``act163_sunset``), through the same SPM resource pipeline
as the EITC revert analysis. Static: no labor-supply response. Money income,
credits, Hawaii and federal income tax and the SPM threshold are all in TY2028
dollars: money income is aged with the tax inputs, and federal tax parameters
and the threshold are indexed past their last published year by the same CPI
assumption as the federal credits. Not indexed: benefits use the package's
latest tables (TY2025; FY2024 for SNAP), and the medical, childcare and
work-expense deductions are CPS ASEC donor cell means ranked on base-year
income, in both cases. The childcare subtraction is capped at the lowest-earning
adult's earnings (the SPM rule; a couple's is the lesser spouse's, zero for a
one-earner couple): tax_modeler.benefits.childcare_expense.

Outputs (runs/working_family_credits/):
  revenue_by_year.csv      $M by year: expanded vs reverted, per credit (EITC, food/excise, child and dependent care), and claimants
  credit_by_fifth.csv      EITC and food/excise $M by year and household-income fifth (the fiscal notes' split)
  calibration.csv          take-up factors and the TY2022-TY2024 checks
  eitc_check_ty2024.csv    modeled EITC by federal AGI range and filing status vs DOTAX
  distribution_ty2028.csv  loss by household-income fifth
  by_family_type_ty2028.csv loss by family type (single, single parent, couple)
  by_credit_ty2028.csv     each credit's households that lose and average loss, and all three together
  poverty_ty2028.csv       SPM poverty with and without the expansions
  manifest.json
"""
from __future__ import annotations

import argparse
import functools
import logging
import os
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from tax_modeler import current_law

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
OUT_DIR = Path(os.environ.get("CF_RUNS_DIR") or REPO / "runs") / "working_family_credits"   # also population_agreement's
PUMS_DIR = REPO / "packages" / "data" / "raw" / "pums_2024_1yr"

YEARS = [2022, 2023, 2024, 2027, 2028, 2029, 2030, 2031]
SCORE_YEARS = [2028, 2029, 2030, 2031]
POVERTY_YEAR = 2028
CAL_YEAR = 2023         # food/excise and care credit: the year DOTAX's Credits Claimed report fits them to
EITC_CAL_YEAR = 2024    # EITC: the latest year of DOTAX's Earned Income Tax Credit Report
IRS_REWEIGHT = True     # fit the tax-unit weights to IRS returns (--no-irs-reweight: the pre-2026-11-05 figures)
IRS_RAKE_YEAR = 2023    # the population is aged to this year to find the factors; the IRS table's year (irs_soi_hi_table2.BASE_YEAR)
IRS_PER_REPLICATE = True  # rake each of the 80 replicates on its own (False: every replicate carries the headline's factor)

@functools.cache
def dotax() -> dict[int, dict[str, float]]:
    """DOTAX "Tax Credits Claimed by Hawaiʻi Taxpayers", Tables A-1 ($K) and A-2 (claims), for three credits.

    Read from ``data/calibration/dotax_credits_claimed.json`` (``scripts/parse_dotax_credits_claimed.py``
    writes it from the Department's workbooks), not typed here. A function and not a constant: this
    file imports no model code until it runs, which is what lets ``scripts/check_code_closure.py``
    tell what the cached population build imports. Dollars are rounded to three decimals
    of $M, the figures this step has always used, so its outputs do not change; the Department prints
    the 2023 food credit as 63,957.442 ($K) and the EITC as 77,054.16.

    The EITC rows here are the out-of-sample check for TY2023: the EITC report puts that
    year's credit applied at $75.6M, against Table A-1's $77.05M, so the two reports
    differ by about 2% for the same year.
    """
    from tax_modeler.calibration import dotax_credits_claimed as claimed

    return {
        year: {"eitc_$M": round(claimed.dollars_M("eitc", year), 3), "eitc_claims": claimed.claims("eitc", year),
               "food_$M": round(claimed.dollars_M("food_excise", year), 3),
               "food_claims": claimed.claims("food_excise", year),
               "cdcc_$M": round(claimed.dollars_M("cdcc", year), 3), "cdcc_claims": claimed.claims("cdcc", year)}
        for year in (2022, 2023)
    }

EITC_EXPANDED = current_law.fraction("credits.eitc.percent", current_law.ACT163_LAST_YEAR)
EITC_REVERTED = current_law.fraction("credits.eitc.percent", current_law.AFTER_ACT163)


# The code load_population's build runs, for its cache key (common.fingerprint.code_closure).
BUILD_CODE = ("poverty_impact_report", "tax_modeler.pipeline")


def load_population(pums_dir: Path = PUMS_DIR):
    """The tax units and persons, from a cache when its inputs are unchanged.

    ``pums_dir`` is the step's own file (PUMS_DIR) unless an analysis asks for another, which
    gets a cache of its own beside the step's.

    Building them from PUMS is ~40 s of CPU, most of this script, and the
    result moves only with PUMS, the model code or this script. A cache hit
    restores numpy's global generator to where the build leaves it: the PUMA
    0100 county imputation reseeds it per unit, so that state is the same on
    every build whatever it was on entry, and later draws depend on it.
    (Python's ``random`` is not reseeded on this path; its state after a
    build differs run to run, cached or not.)
    """
    import pickle

    from _forecast_common import ARTIFACT_DIR
    from common.fingerprint import closure_guard, fingerprint

    name = "working_family_units" if pums_dir == PUMS_DIR else f"working_family_units_{pums_dir.name}"
    cache = ARTIFACT_DIR / f"{name}.pkl"
    key_path = cache.with_suffix(".key")
    key = fingerprint(pums_dir, REPO / "scripts" / "poverty_impact_report.py", Path(__file__),
                      code=BUILD_CODE)
    if cache.exists() and key_path.exists() and key_path.read_text().strip() == key:
        with open(cache, "rb") as f:
            units, persons, np_state = pickle.load(f)
        np.random.set_state(np_state)
        print(f"  tax units from {cache.relative_to(REPO)} (inputs unchanged)", flush=True)
        return _with_food_qualified_share(units, persons), persons

    import poverty_impact_report as pir
    from tax_modeler.pipeline import enrich_with_spm_unit_id

    with closure_guard(BUILD_CODE):
        units, persons = pir._load_units(pums_dir, False, with_replicate_weights=True)
        units, persons = enrich_with_spm_unit_id(units, persons)
    key_path.unlink(missing_ok=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump((units, persons, np.random.get_state()), f,
                    protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(cache)
    key_path.write_text(key + "\n")
    return _with_food_qualified_share(units, persons), persons


def _with_food_qualified_share(units: pd.DataFrame, persons: pd.DataFrame) -> pd.DataFrame:
    """``units`` with ``food_qualified_share``: the share of each unit's exemptions the food/excise statute lets
    it claim (0 for a filer who could be claimed as someone else's dependent; members in Hawaii under nine months
    left out), which ``compute_hi_food_excise_for_units`` applies. From the person file, so computed here, after
    the cache, on the population as built; ageing and the reweights carry it."""
    from tax_modeler.credits.hi_food_excise import qualified_exemption_share

    return units.assign(food_qualified_share=qualified_exemption_share(units, persons))


class IrsRake:
    """Household factors fitted to IRS returns, and the 80 replicates' own.

    ``factors`` is indexed by household id; ``replicates`` is None when every
    replicate carries ``factors`` (the October 30 trial's method) or a frame of
    the same index with one column per replicate, each raked from the aged weight
    times the unit's own replicate ratio (:func:`unit_replicate_ratios`).
    """

    def __init__(self, factors: pd.Series, replicates: pd.DataFrame | None, info: dict,
                 replicate_info: dict | None = None):
        self.factors, self.replicates, self.info, self.replicate_info = factors, replicates, info, replicate_info


def unit_replicate_ratios(base: pd.DataFrame) -> pd.DataFrame:
    """Each tax unit's 80 replicate ratios, ``weight_rNN / weight``, from the built population.

    The unit constructor gives each unit replicate weights of the same kind as its
    main weight: the person's PWGTP_r for a one-person unit, the household's WGTP_r
    otherwise, times the same filing-status factor. Ageing and the reweights later
    rewrite ``weight`` without touching those columns, so the ratio is read here, on
    the population as built, and every later frame's replicate is its own final
    weight times this ratio (every adjustment after construction is a factor on the
    unit's weight). Indexed like ``base``; ageing keeps the index.
    """
    from tax_modeler import agreement

    cols = agreement.replicate_columns(base)
    if not cols:
        raise SystemExit("the tax units carry no weight_r01..weight_r80 columns; cannot build replicates")
    w = base["weight"].to_numpy(dtype=float)
    if (w <= 0).any():
        raise SystemExit("a tax unit has a non-positive weight; cannot build replicate ratios")
    return pd.DataFrame(base[cols].to_numpy(dtype=float) / w[:, None], index=base.index, columns=cols)


def _ratios_for(u: pd.DataFrame, ratios: pd.DataFrame) -> np.ndarray:
    """(80, n) replicate ratios for the units of ``u``, matched on the index."""
    r = ratios.reindex(u.index)
    if r.isna().any().any():
        raise SystemExit("tax units are missing from the built population; cannot match replicate ratios")
    return r.to_numpy(dtype=float).T


@functools.cache
def _households() -> pd.DataFrame:
    return pd.read_parquet(PUMS_DIR / "psam_h15.parquet",
                           columns=["SERIALNO", "WGTP", *[f"WGTP{i}" for i in range(1, 81)]])


def irs_rake(base: pd.DataFrame, *, year: int | None = None, per_replicate: bool | None = None,
             ratios: pd.DataFrame | None = None) -> IrsRake:
    """Fit the tax-unit weights to the IRS's Hawaii returns, once per run.

    The population is aged to ``year`` (IRS_RAKE_YEAR) from the cached base weights, before the
    EITC by-children reweight, and raked household by household to the seven IRS classes from
    $1 to $500,000 (``irs_household_rake``). The factors belong to households and are carried to
    every year. With ``per_replicate`` each replicate's weight (the aged weight times the
    unit's own replicate ratio, :func:`unit_replicate_ratios`) is raked to the same targets
    on its own.
    Ageing can draw random numbers; numpy's generator is put back, so the draws that follow
    are the ones they would have been.
    """
    import poverty_impact_report as pir
    from tax_modeler.calibration import irs_household_rake as rake

    year = IRS_RAKE_YEAR if year is None else year
    per_replicate = IRS_PER_REPLICATE if per_replicate is None else per_replicate
    state = np.random.get_state()
    try:
        aged = pir._build_units_for_tax_year(base, year, project=True, use_cbo_aging=True)
    finally:
        np.random.set_state(state)
    targets = rake.irs_targets()
    w = aged["weight"].to_numpy(dtype=float)
    factors, info = rake.household_factors(aged, w, targets=targets)
    reps, rep_info = None, None
    if per_replicate:
        rr = _ratios_for(aged, unit_replicate_ratios(base) if ratios is None else ratios)
        cols, errs, lo, hi = {}, [], [], []
        for r in range(80):
            fr, inf_r = rake.household_factors(aged, w * rr[r], targets=targets)
            cols[f"r{r + 1:02d}"] = fr.reindex(factors.index).to_numpy()
            errs.append(inf_r["max_abs_rel_error"])
            lo.append(inf_r["factor_min"])
            hi.append(inf_r["factor_max"])
        reps = pd.DataFrame(cols, index=factors.index)
        rep_info = {"max_abs_rel_error": float(max(errs)), "factor_min": float(min(lo)),
                    "factor_max": float(max(hi))}
    return IrsRake(factors, reps, info, rep_info)


def _with_replicates(u: pd.DataFrame, ratios: pd.DataFrame, rake: IrsRake | None) -> pd.DataFrame:
    """``u`` with ``weight_r01..weight_r80`` rebuilt from its final weight.

    Each replicate is the unit's final weight times its own replicate ratio
    (:func:`_replicate_ratios`, which also applies each replicate's IRS-rake factor).
    The columns ``u`` carries are left from before ageing and are not used.
    """
    out = u.copy()
    r = _replicate_ratios(out, ratios, None if rake is None else rake.replicates)
    out[list(ratios.columns)] = out["weight"].to_numpy(dtype=float)[:, None] * r.T
    return out


def _aged_and_reweighted(base: pd.DataFrame, year: int,
                         rake: IrsRake | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The population aged to ``year``, and the same with the IRS rake and the EITC by-children reweight."""
    import poverty_impact_report as pir
    from tax_modeler.calibration import irs_household_rake as rk

    aged = pir._build_units_for_tax_year(base, year, project=True, use_cbo_aging=True)
    u = aged if rake is None else rk.apply_household_factors(aged, rake.factors)
    # As in poverty_impact_report's default path: lift the short 1-/2-child
    # EITC buckets to IRS Hawaii counts.
    return aged, pir._apply_eitc_reweight(u, tax_year=year)


def units_for_year(base: pd.DataFrame, year: int, rake: IrsRake | None = None) -> pd.DataFrame:
    import poverty_impact_report as pir

    _, u = _aged_and_reweighted(base, year, rake)
    # Then apply IRS-anchored take-up.
    return pir._apply_credit_takeup(u, tax_year=year)


def state_credits(u: pd.DataFrame) -> pd.DataFrame:
    """Eligible (pre-take-up) state credits under both laws, per tax unit.

    The care credit's columns are expected values over the donor families' spending
    (``compute_hi_cdcc_expected``), with ``cdcc_*_claim_prob`` and ``cdcc_loss_prob``.
    """
    from tax_modeler.credits.hi_cdcc import ACT163_CAPS, PRIOR_CAPS, compute_hi_cdcc_expected
    from tax_modeler.credits.hi_food_excise import (
        ACT163_JOINT,
        ACT163_SINGLE,
        PRIOR_JOINT,
        PRIOR_SINGLE,
        HawaiiFoodExciseParameters,
        compute_hi_food_excise_for_units,
    )

    fed = u["eitc_amount"].fillna(0).clip(lower=0).to_numpy(dtype=float)
    act163 = HawaiiFoodExciseParameters(single=ACT163_SINGLE, joint=ACT163_JOINT)
    prior = HawaiiFoodExciseParameters(single=PRIOR_SINGLE, joint=PRIOR_JOINT)
    cdcc = compute_hi_cdcc_expected(u, expanded=ACT163_CAPS, reverted=PRIOR_CAPS, donors=cdcc_donors())
    return pd.DataFrame({
        "eitc_expanded": EITC_EXPANDED * fed,
        "eitc_reverted": EITC_REVERTED * fed,
        "food_expanded": compute_hi_food_excise_for_units(u, params=act163, out_col="x")["x"].to_numpy(),
        "food_reverted": compute_hi_food_excise_for_units(u, params=prior, out_col="x")["x"].to_numpy(),
        # expected credit over the donors' spending, before take-up; *_claim_prob is P(credit > 0),
        # cdcc_loss_prob is P(expanded > reverted)
        **{k: cdcc[k].to_numpy() for k in cdcc.columns},
    }, index=u.index)


@functools.cache
def cdcc_donors():
    """CPS ASEC Hawaii donors' childcare spending by number of children under 13 (hi_cdcc)."""
    from tax_modeler.credits.hi_cdcc import donor_expense_distribution

    return donor_expense_distribution()


def _totals(c: pd.DataFrame, w: np.ndarray, p_eitc: float, p_food: float, p_cdcc: float) -> dict:
    def m(col, p):
        return float((c[col] * w).sum() * p / 1e6)

    def n(col, p):
        return float(w[c[col] > 0].sum() * min(p, 1.0))

    return {
        "eitc_expanded_$M": m("eitc_expanded", p_eitc), "eitc_reverted_$M": m("eitc_reverted", p_eitc),
        "food_expanded_$M": m("food_expanded", p_food), "food_reverted_$M": m("food_reverted", p_food),
        "eitc_claimants": n("eitc_expanded", p_eitc),
        "food_claimants_expanded": n("food_expanded", p_food),
        "food_claimants_reverted": n("food_reverted", p_food),
        "cdcc_expanded_$M": m("cdcc_expanded", p_cdcc), "cdcc_reverted_$M": m("cdcc_reverted", p_cdcc),
        # claimants: units' probability of a positive credit, times the take-up factor (capped at one)
        "cdcc_claimants_expanded": float((c["cdcc_expanded_claim_prob"] * w).sum() * min(p_cdcc, 1.0)),
        "cdcc_claimants_reverted": float((c["cdcc_reverted_claim_prob"] * w).sum() * min(p_cdcc, 1.0)),
    }


def population_agreement(units: pd.DataFrame, out_dir: Path | None = None,
                         rake: IrsRake | None = None,
                         ratios: pd.DataFrame | None = None) -> pd.DataFrame | None:
    """Print how this population differs from the revenue base on what both measure.

    The revenue base is the pickle step 1 writes; without it there is nothing to
    compare and the check says so. The population is compared as the credits are
    scored on it: aged to the EITC calibration year, with the IRS rake and the EITC
    by-children reweight, before take-up. It reads both frames and changes neither, so
    no figure this step publishes depends on it. A failure here is reported and
    does not stop the run.
    """
    from _forecast_common import CALIBRATED_PKL

    if not CALIBRATED_PKL.exists():
        print(f"  population agreement skipped: {CALIBRATED_PKL.name} not found "
              "(run chain/forecast_sb3125_enhanced.py --cd 2 first)", flush=True)
        return None
    try:
        import numpy as np
        from tax_modeler import agreement
        from tax_modeler.scenarios.act24_population import CalibratedBase

        revenue_base = CalibratedBase.load(CALIBRATED_PKL).frame
        # The population as the credits are scored on it (before take-up), not as cached.
        # Ageing and the reweight can draw random numbers; the draws that follow in this
        # step must not move, so numpy's generator is put back.
        state = np.random.get_state()
        try:
            aged, reweighted = _aged_and_reweighted(units, EITC_CAL_YEAR, rake)
        finally:
            np.random.set_state(state)
        as_used = _with_replicates(reweighted, unit_replicate_ratios(units) if ratios is None else ratios,
                                   rake)
        table = agreement.compare_populations(revenue_base, as_used)
    except Exception as exc:  # noqa: BLE001 - a diagnostic must not stop the chain
        print(f"  population agreement check failed: {type(exc).__name__}: {exc}", flush=True)
        return None
    if out_dir is not None:
        table.to_csv(out_dir / "population_agreement.csv", index=False)
    print("\n" + agreement.summarize(table) + "\n", flush=True)
    return table


def takeup_factors(frames: dict[int, tuple[pd.DataFrame, pd.DataFrame]]) -> tuple[float, float, float]:
    """Take-up for the EITC, food/excise and care credits, from ``frames[year] = (units, state_credits)``.

    A uniform factor per credit matching DOTAX's dollars under Act 163, in the latest year it
    reports each credit (EITC_CAL_YEAR, CAL_YEAR for the other two).
    """
    from tax_modeler.calibration import dotax_base

    eitc_dotax = dotax_base.eitc_new_credit(EITC_CAL_YEAR)
    uE, cE = frames[EITC_CAL_YEAR]
    wE = uE["weight"].to_numpy(dtype=float)
    p_eitc = eitc_dotax["dollars_M"] * 1e6 / float((cE["eitc_expanded"] * wE).sum())
    uF, cF = frames[CAL_YEAR]
    wF = uF["weight"].to_numpy(dtype=float)
    p_food = dotax()[CAL_YEAR]["food_$M"] * 1e6 / float((cF["food_expanded"] * wF).sum())
    p_cdcc = dotax()[CAL_YEAR]["cdcc_$M"] * 1e6 / float((cF["cdcc_expanded"] * wF).sum())
    if not (0.5 < p_eitc <= 1.10 and 0.5 < p_food <= 1.10 and 0.5 < p_cdcc <= 1.10):
        raise SystemExit(f"implausible take-up factors: EITC {p_eitc:.3f}, food {p_food:.3f}, care {p_cdcc:.3f}")
    return p_eitc, p_food, p_cdcc


def with_expected_credits(u: pd.DataFrame, c: pd.DataFrame, p_eitc: float, p_food: float,
                          p_cdcc: float) -> pd.DataFrame:
    """``u`` with its expected state credits under Act 163 renewed, what each unit loses if it
    expires (``act163_sunset_loss``), and the claim probabilities the distribution and draws read."""
    u = u.copy()
    u["hi_eitc_amount"] = c["eitc_expanded"] * p_eitc
    u["hi_food_excise_amount"] = c["food_expanded"] * p_food
    # The care credit is refundable and not netted into hi_tax_liability, so compute_spm_resources
    # adds it once (poverty/spm.py, SPMColumns.hi_cdcc).
    u["hi_cdcc_amount"] = c["cdcc_expanded"] * p_cdcc
    u["act163_sunset_loss"] = ((c["eitc_expanded"] - c["eitc_reverted"]) * p_eitc
                               + (c["food_expanded"] - c["food_reverted"]) * p_food
                               + (c["cdcc_expanded"] - c["cdcc_reverted"]) * p_cdcc)
    q_eitc = np.where(c["eitc_expanded"] > 0, min(p_eitc, 1.0), 0.0)
    q_food = np.where(c["food_expanded"] > c["food_reverted"], min(p_food, 1.0), 0.0)
    q_cdcc = c["cdcc_loss_prob"].to_numpy(dtype=float) * min(p_cdcc, 1.0)
    u["_claim_prob"] = 1 - (1 - q_eitc) * (1 - q_food) * (1 - q_cdcc)
    u["_loss_eitc"] = (c["eitc_expanded"] - c["eitc_reverted"]) * p_eitc
    u["_loss_food"] = (c["food_expanded"] - c["food_reverted"]) * p_food
    u["_loss_cdcc"] = (c["cdcc_expanded"] - c["cdcc_reverted"]) * p_cdcc
    u["_q_eitc"], u["_q_food"], u["_q_cdcc"] = q_eitc, q_food, q_cdcc
    return u


def spm_frame(u: pd.DataFrame, persons: pd.DataFrame) -> pd.DataFrame:
    """One row per SPM unit in POVERTY_YEAR: the units of :func:`with_expected_credits` with
    their benefits, taxes and expenses, summed to SPM units."""
    import poverty_impact_report as pir
    from tax_modeler.benefits.childcare_expense import compute_childcare_expense_for_units
    from tax_modeler.benefits.moop import compute_moop_for_units
    from tax_modeler.benefits.school_lunch import compute_school_lunch_for_units
    from tax_modeler.benefits.work_expense import compute_work_expense_for_units
    from tax_modeler.liability.federal import compute_federal_income_tax_for_units
    from tax_modeler.poverty.spm_aggregation import aggregate_to_spm_units

    yr = POVERTY_YEAR
    # Income, taxes, credits and the poverty line are in TY2028 dollars. The projector
    # aged money income with the tax inputs (``spm_money_income``, which
    # compute_spm_resources reads in place of the base-year
    # ``total_cash_income``); the credits and Hawaii tax are TY2028 amounts;
    # federal income tax uses TY2028 brackets and standard deductions, and the
    # SPM threshold the last tabled year indexed to TY2028, both by the CPI
    # assumption the federal credits use past their last Rev. Proc.
    # SNAP is placed for TY2028 (Hawaiʻi's latest tabled rules, FY2027, and the
    # latest DHS caseload and issuance on file: poverty_impact_report._apply_snap).
    # The other benefits stay on the package's latest tables (TY2025, where school
    # meal rates stop), applied to TY2028 incomes; who eats free is TY2028's law
    # (Act 139: to 300% of poverty). Benefits
    # are identical in the renewed and expired cases, but they still move who
    # sits near the line and so how many people cross it. The MOOP,
    # childcare-expense and work-expense subtractions are CPS ASEC donor cell
    # means, not indexed to TY2028 either (they rank on base-year income).
    benefit_year = min(yr, 2025)
    u = pir._apply_arpa_ctc(u)
    u = pir._apply_snap(u, tax_year=yr)
    u = compute_federal_income_tax_for_units(u, tax_year=yr, extrapolate=True)
    u = compute_moop_for_units(u, persons, year=yr)
    u = pir._apply_housing_subsidy(u, tax_year=benefit_year)
    u = pir._apply_childcare_subsidy(u, tax_year=benefit_year)
    u = pir._apply_wic(u, tax_year=benefit_year)
    u = pir._apply_liheap(u, tax_year=benefit_year)
    u = compute_school_lunch_for_units(u, tax_year=benefit_year, law_year=yr, persons=persons)
    u = compute_childcare_expense_for_units(u)
    u = compute_work_expense_for_units(u)
    return aggregate_to_spm_units(u, persons)


def run(irs_reweight: bool | None = None) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print("Loading PUMS population...", flush=True)
    base, persons = load_population()
    irs_reweight = IRS_REWEIGHT if irs_reweight is None else irs_reweight
    ratios = unit_replicate_ratios(base)
    rake = irs_rake(base, ratios=ratios) if irs_reweight else None
    if rake is not None:
        i = rake.info
        print(f"  IRS rake (aged to TY{IRS_RAKE_YEAR}): {i['iterations']} iterations, max margin error "
              f"{i['max_abs_rel_error']:.1e}; household factors {i['factor_min']:.2f}-{i['factor_max']:.2f} "
              f"(1st-99th percentile {i['factor_p1']:.2f}-{i['factor_p99']:.2f}); effective sample "
              f"{i['ess_before']:,.0f} -> {i['ess_after']:,.0f}", flush=True)
        if rake.replicate_info:
            print(f"  per-replicate rake: 80 replicates, worst margin error "
                  f"{rake.replicate_info['max_abs_rel_error']:.1e}, factors "
                  f"{rake.replicate_info['factor_min']:.2f}-{rake.replicate_info['factor_max']:.2f}", flush=True)
    population_agreement(base, OUT_DIR, rake, ratios)

    frames: dict[int, tuple[pd.DataFrame, pd.DataFrame]] = {}
    for yr in YEARS:
        u = units_for_year(base, yr, rake)
        frames[yr] = (u, state_credits(u))
        print(f"  TY{yr} built ({time.perf_counter() - t0:.0f}s)", flush=True)

    # Take-up: a uniform factor per credit matching DOTAX's dollars under Act 163, in
    # the latest year it reports each credit (EITC_CAL_YEAR, CAL_YEAR for the other two). Below 1 it is a
    # claim probability (not every eligible household files). Above 1 it is a dollar
    # scale (the model's base runs short); claim probabilities are capped at 1 wherever
    # they are used.
    from tax_modeler.calibration import dotax_base
    from tax_modeler.credits.hi_cdcc import ACT163_CAPS, PRIOR_CAPS

    eitc_dotax = dotax_base.eitc_new_credit(EITC_CAL_YEAR)
    uE, cE = frames[EITC_CAL_YEAR]
    p_eitc, p_food, p_cdcc = takeup_factors(frames)

    rows = []
    for yr, (u, c) in frames.items():
        w = u["weight"].to_numpy(dtype=float)
        rows.append({"tax_year": yr, **_totals(c, w, p_eitc, p_food, p_cdcc)})
    rev = pd.DataFrame(rows)
    rev["eitc_loss_$M"] = rev["eitc_expanded_$M"] - rev["eitc_reverted_$M"]
    rev["food_loss_$M"] = rev["food_expanded_$M"] - rev["food_reverted_$M"]
    rev["cdcc_loss_$M"] = rev["cdcc_expanded_$M"] - rev["cdcc_reverted_$M"]
    rev["total_loss_$M"] = rev["eitc_loss_$M"] + rev["food_loss_$M"] + rev["cdcc_loss_$M"]

    r = rev.set_index("tax_year")
    r22, r23, r24 = r.loc[2022], r.loc[2023], r.loc[EITC_CAL_YEAR]
    cal = pd.DataFrame([
        {"check": "take-up factor, EITC", "model": p_eitc, "dotax": None},
        {"check": "take-up factor, food/excise", "model": p_food, "dotax": None},
        {"check": "take-up factor, child and dependent care", "model": p_cdcc, "dotax": None},
        {"check": "TY2024 EITC $M (fit)", "model": r24["eitc_expanded_$M"], "dotax": eitc_dotax["dollars_M"]},
        {"check": "TY2024 EITC claims", "model": r24["eitc_claimants"], "dotax": eitc_dotax["claims"]},
        {"check": "TY2023 EITC $M (out of sample)", "model": r23["eitc_expanded_$M"], "dotax": dotax()[2023]["eitc_$M"]},
        {"check": "TY2023 EITC claims (out of sample)", "model": r23["eitc_claimants"], "dotax": dotax()[2023]["eitc_claims"]},
        {"check": "TY2023 food/excise $M (fit)", "model": r23["food_expanded_$M"], "dotax": dotax()[2023]["food_$M"]},
        {"check": "TY2023 food/excise claims", "model": r23["food_claimants_expanded"], "dotax": dotax()[2023]["food_claims"]},
        {"check": "TY2022 food/excise $M, prior table (out of sample)", "model": r22["food_reverted_$M"], "dotax": dotax()[2022]["food_$M"]},
        {"check": "TY2022 food/excise claims, prior table", "model": r22["food_claimants_reverted"], "dotax": dotax()[2022]["food_claims"]},
        {"check": "TY2023 child and dependent care $M (fit)", "model": r23["cdcc_expanded_$M"], "dotax": dotax()[2023]["cdcc_$M"]},
        {"check": "TY2023 child and dependent care claims", "model": r23["cdcc_claimants_expanded"], "dotax": dotax()[2023]["cdcc_claims"]},
        {"check": "TY2022 child and dependent care $M, prior limits (out of sample)", "model": r22["cdcc_reverted_$M"], "dotax": dotax()[2022]["cdcc_$M"]},
        {"check": "TY2022 child and dependent care claims, prior limits", "model": r22["cdcc_claimants_reverted"], "dotax": dotax()[2022]["cdcc_claims"]},
    ])
    outputs = {
        "revenue_by_year.csv": rev,
        "calibration.csv": cal,
        "credit_by_fifth.csv": credit_by_fifth(frames, p_eitc, p_food, rev),
        f"eitc_check_ty{EITC_CAL_YEAR}.csv":
            eitc_check(uE, cE, p_eitc, dotax_base.load_eitc_report(EITC_CAL_YEAR)),
    }

    # Distribution and poverty, TY2028.
    u, c = frames[POVERTY_YEAR]
    u = with_expected_credits(u, c, p_eitc, p_food, p_cdcc)
    outputs[f"distribution_ty{POVERTY_YEAR}.csv"] = distribution(u)
    outputs[f"by_family_type_ty{POVERTY_YEAR}.csv"] = by_family_type(u)
    outputs[f"by_credit_ty{POVERTY_YEAR}.csv"] = by_credit(u)
    outputs[f"poverty_ty{POVERTY_YEAR}.csv"] = poverty(u, persons, draws=claim_draws(u, c, p_eitc, p_food, p_cdcc))
    outputs[f"sampling_error_ty{POVERTY_YEAR}.csv"] = sampling_error(
        frames, u, c, p_eitc, p_food, p_cdcc, eitc_dotax["dollars_M"], ratios,
        None if rake is None else rake.replicates)

    # population_agreement.csv is already in OUT_DIR, so the manifest lists it too.
    from _forecast_common import save_run
    save_run(
        OUT_DIR.name, outputs, script="chain/forecast_working_family_credits.py",
        params={"years": YEARS, "poverty_year": POVERTY_YEAR, "calibration_year": CAL_YEAR,
                "eitc_calibration_year": EITC_CAL_YEAR,
                "eitc_rates": [EITC_EXPANDED, EITC_REVERTED], "takeup_eitc": round(p_eitc, 4),
                "takeup_food": round(p_food, 4), "takeup_cdcc": round(p_cdcc, 4),
                "cdcc_caps": {"expanded": list(ACT163_CAPS), "reverted": list(PRIOR_CAPS)}, "dotax": dotax(),
                "irs_reweight": None if rake is None else {
                    "year": IRS_RAKE_YEAR, "per_replicate": rake.replicates is not None,
                    **{k: round(v, 4) if isinstance(v, float) else v for k, v in rake.info.items()}}},
        inputs={"pums": "HI 1-year 2024 (packages/data/raw/pums_2024_1yr)",
                "dotax": "Tax Credits Claimed by Hawaiʻi Taxpayers, TY2022-2023, Tables A-1/A-2 "
                         "(EITC, food/excise, child and dependent care)",
                "cps_donors": "CPS ASEC Hawaii 2022-2025 childcare spending (tax_modeler/data/cps_donor), families with a child under 13; payment probability by AGI class (care_pay_rates.json)",
                "dotax_eitc": "Earned Income Tax Credit Report, TY2024 (Act 107), Tables 1-4 "
                              "(data/calibration/dotax_eitc_2024.json)"},
    )
    _print_summary(rev, cal)
    print(f"\nDone in {time.perf_counter() - t0:.0f}s -> {OUT_DIR}")


EITC_RANGES = [("Under $15,000", -np.inf, 15_000), ("$15,000 to $29,999", 15_000, 30_000),
               ("$30,000 to $44,999", 30_000, 45_000), ("$45,000 to $54,999", 45_000, 55_000),
               ("$55,000 or more", 55_000, np.inf)]
# DOTAX Table 4's rows against the model's filing statuses (qualifying surviving spouses file jointly).
EITC_STATUS = [("Single", ("single",), ("Single",)),
               ("Joint", ("married_filing_jointly",), ("Joint", "Qualifying surviving spouse")),
               ("Married filing separately", ("married_filing_separately",), ("Married filing separately",)),
               ("Head of household", ("head_of_household",), ("Head of household",))]


def eitc_check(u: pd.DataFrame, c: pd.DataFrame, p_eitc: float, report: dict) -> pd.DataFrame:
    """The calibration year's modeled EITC against the report's distribution.

    By federal AGI range (Table 1's NEW credit, the quantity the factor is fitted
    to) in claims and dollars. By filing status (Table 4 reports the credit APPLIED,
    which includes legacy carryforwards) in shares of the total, since the levels
    differ by that. The model is the resident population: the report's N-11 returns
    are 94.6% of its claims and 97.3% of its dollars.
    """
    w = u["weight"].to_numpy(dtype=float)
    e = c["eitc_expanded"].to_numpy(dtype=float)
    claim = e > 0
    q = min(p_eitc, 1.0)
    agi = u["federal_agi"].to_numpy(dtype=float)
    rows = []
    for (label, lo, hi), r in zip(EITC_RANGES, report["table_1_by_federal_agi"]["ranges"], strict=True):
        m = claim & (agi >= lo) & (agi < hi)
        rows.append({"table": "federal AGI range", "group": label,
                     "dotax_claims": r["new"]["claims"], "dotax_$M": r["new"]["dollars"] / 1e6,
                     "model_claims": float(w[m].sum() * q), "model_$M": float((e * w)[m].sum() * p_eitc / 1e6)})
    t4 = report["table_4_filing_status"]
    fs = u["filing_status"].to_numpy()
    for label, mine, theirs in EITC_STATUS:
        m = claim & np.isin(fs, mine)
        rows.append({"table": "filing status", "group": label,
                     "dotax_claims": sum(t4[k]["claims"] for k in theirs),
                     "dotax_$M": sum(t4[k]["dollars"] for k in theirs) / 1e6,
                     "model_claims": float(w[m].sum() * q), "model_$M": float((e * w)[m].sum() * p_eitc / 1e6)})
    out = pd.DataFrame(rows)
    for col in ("claims", "$M"):
        for who in ("dotax", "model"):
            out[f"{who}_{col}_share"] = out.groupby("table")[f"{who}_{col}"].transform(lambda x: x / x.sum())
    return out


def _household_frame(u: pd.DataFrame, loss_col: str = "act163_sunset_loss",
                     prob_col: str = "_claim_prob") -> pd.DataFrame:
    """One row per household: summed loss, household income, weights, composition.

    ``loss_w`` is the household's weighted loss, each unit's loss times its
    own filer weight (they differ within a household), so group totals are
    the revenue table's; ``hh_weight`` (WGTP) counts households.
    """
    from tax_modeler.per_unit import group_sums

    income_col = "total_cash_income" if "total_cash_income" in u.columns else "income"
    g = u.groupby("hh_id", observed=True)
    income = g[income_col].sum()
    # A household loses if any of its tax units claims: q = 1 - prod(1 - q_unit),
    # each household's log sum as Series.sum adds it (group_sums).
    q = u[prob_col].to_numpy(dtype=float)
    log_miss = np.log1p(-np.where(q > 1 - 1e-12, 1 - 1e-12, q))
    codes = g.ngroup().to_numpy(dtype=float)
    kept = ~np.isnan(codes)                  # groupby drops units with no hh_id
    hh = pd.DataFrame({
        "income": income,
        "loss": g[loss_col].sum(),
        "loss_w": (u[loss_col] * u["weight"]).groupby(u["hh_id"], observed=True).sum(),
        "hh_weight": g["hh_weight"].first() if "hh_weight" in u.columns else g["weight"].first(),
        "children": g["num_dependents"].sum(),
        "joint": (u["filing_status"] == "married_filing_jointly").groupby(u["hh_id"], observed=True).any(),
        "claim_prob": 1 - np.exp(pd.Series(
            group_sums(log_miss[kept], codes[kept].astype(np.int64), g.ngroups), index=income.index)),
    })
    return hh


FIFTHS = ["Lowest 20%", "Second 20%", "Middle 20%", "Fourth 20%", "Top 20%"]


def _fifths(hh: pd.DataFrame) -> pd.DataFrame:
    """``hh`` (:func:`_household_frame`) sorted by income, with each household's fifth in ``group``."""
    hh = hh.sort_values("income")
    cum = hh["hh_weight"].cumsum() / hh["hh_weight"].sum()
    hh["group"] = pd.cut(cum, [0, .2, .4, .6, .8, 1.0001], labels=FIFTHS, include_lowest=True)
    return hh


def distribution(u: pd.DataFrame) -> pd.DataFrame:
    return _summarize(_fifths(_household_frame(u)), "group", FIFTHS)


def credit_by_fifth(frames: dict, p_eitc: float, p_food: float, rev: pd.DataFrame) -> pd.DataFrame:
    """The EITC and food/excise credit dollars under each law, by household-income fifth, for every year of
    ``rev`` (the revenue table): :func:`distribution`'s households, weights and income measure, on that year's
    population. Dollars are expected ones, with the run's take-up. Each year's fifths must add to ``rev``'s
    figures, which is what lets a reader of the file tell it belongs to the same run."""
    columns = (("eitc_expanded", p_eitc), ("eitc_reverted", p_eitc),
               ("food_expanded", p_food), ("food_reverted", p_food))
    out = []
    for r in rev.to_dict("records"):
        year = int(r["tax_year"])
        u, c = frames[year]
        hh = _household_frame(u.assign(_none=0.0), "_none", "_none")
        for col, p in columns:
            hh[col] = (c[col] * p * u["weight"]).groupby(u["hh_id"], observed=True).sum()
        hh = _fifths(hh)
        rows = []
        for key in FIFTHS:
            g = hh[hh["group"] == key]
            rows.append({"tax_year": year, "group": key, "households": float(g["hh_weight"].sum()),
                         "income_lo": float(g["income"].min()), "income_hi": float(g["income"].max()),
                         **{f"{col}_$M": float(g[col].sum()) / 1e6 for col, _ in columns}})
        for col, _ in columns:
            total, want = sum(x[f"{col}_$M"] for x in rows), float(r[f"{col}_$M"])
            if not np.isclose(total, want, rtol=1e-9, atol=1e-9):
                raise SystemExit(f"TY{year} {col}: the fifths add to {total}, the revenue table says {want}")
        out += rows
    return pd.DataFrame(out)


def by_credit(u: pd.DataFrame) -> pd.DataFrame:
    """Each credit's TY2028 loss on its own: all households, and the ones that receive less.

    The total in :func:`distribution` adds the three; this is each one's households and loss,
    with the same household rule (a household loses a credit if any of its units does).
    """
    out = []
    for name, loss, prob in (("Earned income tax credit", "_loss_eitc", "_q_eitc"),
                             ("Food/excise credit", "_loss_food", "_q_food"),
                             ("Child and dependent care credit", "_loss_cdcc", "_q_cdcc"),
                             ("All three", "act163_sunset_loss", "_claim_prob")):
        hh = _household_frame(u, loss, prob)
        hh["group"] = "All households"
        row = _summarize(hh, "group", ["All households"]).iloc[0].drop(["group", "income_lo", "income_hi"])
        out.append({"credit": name, **row.to_dict()})
    return pd.DataFrame(out)


def by_family_type(u: pd.DataFrame) -> pd.DataFrame:
    hh = _household_frame(u)
    hh["group"] = np.select(
        [(hh["children"] > 0) & ~hh["joint"], hh["children"] > 0, hh["joint"]],
        ["Single parent", "Couple with children", "Couple, no children"], "Single, no children")
    order = ["Single parent", "Couple with children", "Single, no children", "Couple, no children"]
    return _summarize(hh, "group", order)


def _summarize(hh: pd.DataFrame, col: str, order: list[str]) -> pd.DataFrame:
    out = []
    for key in order:
        g = hh[hh[col] == key]
        hw = g["hh_weight"]
        losers = (hw * g["claim_prob"] * (g["loss"] > 0)).sum()
        total = float(g["loss_w"].sum())
        out.append({
            "group": key, "households": float(hw.sum()),
            "income_lo": float(g["income"].min()), "income_hi": float(g["income"].max()),
            "total_loss_$M": total / 1e6,
            "avg_loss_per_household": total / hw.sum() if hw.sum() else 0.0,
            "pct_households_losing": 100 * losers / hw.sum() if hw.sum() else 0.0,
            "avg_loss_per_losing_household": total / losers if losers else 0.0,
        })
    return pd.DataFrame(out)


def _replicate_ratios(u: pd.DataFrame, ratios: pd.DataFrame,
                      rake_replicates: pd.DataFrame | None = None) -> np.ndarray:
    """(80, n_units) replicate ratios for the tax units of ``u``.

    Each unit's own ratio from the built population (:func:`unit_replicate_ratios`:
    PWGTP_r / PWGTP for a one-person unit, WGTP_r / WGTP otherwise). Every adjustment
    the model makes to a unit's weight after construction (ageing, the EITC by-children
    reweight, the dollar take-up scale) is a factor on that weight, so the final weight
    times this ratio is the replicate of the final weight. Until November 2026 every
    unit took its household's WGTP ratio, which is the wrong replicate for a one-person
    unit weighted by its person weight and overstated the errors.

    The IRS rake is a household factor, but each replicate is raked to the IRS counts on
    its own: with ``rake_replicates`` (household factors per replicate, from
    :func:`irs_rake`) every ratio is also multiplied by ``g_r / g``, ``g`` being the
    unit's ``irs_rake_factor`` (the headline's). Without it every replicate carries the
    headline's factor.
    """
    ratio = _ratios_for(u, ratios)
    if rake_replicates is not None:
        gr = rake_replicates.reindex(u["hh_id"]).to_numpy(dtype=float).T           # (80, n)
        g = u["irs_rake_factor"].to_numpy(dtype=float)
        ratio = ratio * np.where(np.isnan(gr), 1.0, gr / g)
    return ratio


def _household_ratios(u: pd.DataFrame, households: pd.DataFrame) -> np.ndarray:
    """(80, n_units) WGTP_r / WGTP of each unit's household, for household-weighted figures."""
    cols = [f"WGTP{i}" for i in range(1, 81)]
    h = households.drop_duplicates("SERIALNO").set_index("SERIALNO")
    keys = u["hh_id"].astype(str)
    base = h["WGTP"].reindex(keys).to_numpy(dtype=float)
    if np.isnan(base).mean() > 0.01:
        raise SystemExit("hh_id does not match PUMS SERIALNO; cannot build replicate ratios")
    reps = h[cols].reindex(keys).to_numpy(dtype=float).T
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(base > 0, reps / base, 1.0)
    return np.nan_to_num(ratio, nan=1.0)


def sampling_error(frames, u28: pd.DataFrame, c28: pd.DataFrame, p_eitc: float, p_food: float, p_cdcc: float,
                   eitc_target_m: float, ratios: pd.DataFrame,
                   rake_replicates: pd.DataFrame | None = None) -> pd.DataFrame:
    """Sampling error of the TY2028 loss figures, from the 80 ACS replicate weights.

    Each replicate re-fits the earned income tax credit, food/excise and care credit take-up
    to the Department of Taxation's dollars (as the headline does), so the error
    shown is for the loss given what the Department paid, not for the level.
    ``ratios``: each unit's replicate ratios (:func:`unit_replicate_ratios`); the count of
    households that receive less is household-weighted and uses the household's WGTP ratio.
    ``rake_replicates``: each replicate's own IRS-rake household factors (see ``_replicate_ratios``).
    90 percent margin = 1.645 standard errors, as the Census Bureau publishes.
    """
    households = _households()
    uE, cE = frames[EITC_CAL_YEAR]
    uF, cF = frames[CAL_YEAR]
    rE, rF, r28 = (_replicate_ratios(x, ratios, rake_replicates) for x in (uE, uF, u28))
    h28 = _household_ratios(u28, households)
    wE, wF, w28 = (x["weight"].to_numpy(dtype=float) for x in (uE, uF, u28))
    eitc_exp, food_exp = cE["eitc_expanded"].to_numpy(float), cF["food_expanded"].to_numpy(float)
    cdcc_exp = cF["cdcc_expanded"].to_numpy(float)
    dE = (c28["eitc_expanded"] - c28["eitc_reverted"]).to_numpy(float)
    dF = (c28["food_expanded"] - c28["food_reverted"]).to_numpy(float)
    dC = (c28["cdcc_expanded"] - c28["cdcc_reverted"]).to_numpy(float)
    eitc_target = eitc_target_m * 1e6
    food_target = dotax()[CAL_YEAR]["food_$M"] * 1e6
    cdcc_target = dotax()[CAL_YEAR]["cdcc_$M"] * 1e6
    hh = u28["hh_id"].to_numpy()
    hhw = (u28["hh_weight"] if "hh_weight" in u28.columns else u28["weight"]).to_numpy(float)
    q_e = np.where(c28["eitc_expanded"] > 0, 1.0, 0.0)
    q_f = np.where(c28["food_expanded"] > c28["food_reverted"], 1.0, 0.0)
    q_c = c28["cdcc_loss_prob"].to_numpy(float)

    def estimate(rE_, rF_, r28_, h28_):
        pe = eitc_target / float((eitc_exp * wE * rE_).sum())
        pf = food_target / float((food_exp * wF * rF_).sum())
        pc = cdcc_target / float((cdcc_exp * wF * rF_).sum())
        w = w28 * r28_
        eitc_loss = float((dE * pe * w).sum()) / 1e6
        food_loss = float((dF * pf * w).sum()) / 1e6
        cdcc_loss = float((dC * pc * w).sum()) / 1e6
        qe, qf, qc = q_e * min(pe, 1.0), q_f * min(pf, 1.0), q_c * min(pc, 1.0)
        claim = 1 - (1 - qe) * (1 - qf) * (1 - qc)
        # A household loses if any of its units claims; one unit per household is the
        # headline's own simplification here (the household frame uses the same rule).
        log_keep = pd.Series(np.log1p(-np.clip(claim, 0, 1 - 1e-12))).groupby(hh).sum()
        hw = pd.Series(hhw * h28_).groupby(hh).first()
        hh_losing = float((hw * (1 - np.exp(log_keep.reindex(hw.index)))).sum())
        return {"Total loss, $ millions": eitc_loss + food_loss + cdcc_loss,
                "Earned income tax credit loss, $ millions": eitc_loss,
                "Food/excise credit loss, $ millions": food_loss,
                "Child and dependent care credit loss, $ millions": cdcc_loss,
                "Households that receive less": hh_losing}

    head = estimate(np.ones_like(wE), np.ones_like(wF), np.ones_like(w28), np.ones_like(w28))
    reps = [estimate(rE[i], rF[i], r28[i], h28[i]) for i in range(80)]
    rows = []
    for k, v in head.items():
        th = np.array([r[k] for r in reps])
        se = float(np.sqrt(4 / 80 * ((th - v) ** 2).sum()))
        rows.append({"measure": k, "estimate": v, "standard_error": se, "margin_90": 1.645 * se,
                     "low": v - 1.645 * se, "high": v + 1.645 * se})
    return pd.DataFrame(rows)


#: Draws of who claims each credit behind the poverty headcounts (tax_modeler.poverty.draws): 2,000 give a Monte
#: Carlo standard error under 0.5% of the persons headcount (the rule is under 2%).
DRAW_COUNT = 2_000


def claim_draws(u: pd.DataFrame, c: pd.DataFrame, p_eitc: float, p_food: float, p_cdcc: float,
                n_draws: int = DRAW_COUNT):
    """Who claims each credit, as draws: every tax unit claims or not with the probability its take-up factor says
    (capped at one; a factor above one scales the dollars), and the household's claim is the same in the renewed and
    the expired case. The expected-credit headcount gave every unit ``probability x amount`` and put households near
    the line on one side of it; this gives each its probability of being poor.

    * earned income tax credit: claims with probability ``min(p_eitc, 1)`` where the renewed credit is positive;
    * food/excise credit: ``min(p_food, 1)`` where positive;
    * care credit: ``P(credit > 0) x min(p_cdcc, 1)``, the dollars if it claims being the conditional amount
      (expected credit over the claim probability).

    Same mean as the expectation for every unit. Returns a :class:`tax_modeler.poverty.draws.DrawSpec`."""
    from tax_modeler.poverty.draws import DEFAULT_SEED, ClaimBlock, DrawSpec

    sid = u["spm_unit_id"].to_numpy()
    blocks = []
    for ren_col, exp_col, prob_factor in (("eitc_expanded", "eitc_reverted", p_eitc), ("food_expanded", "food_reverted", p_food)):
        ren, exp_ = c[ren_col].to_numpy(dtype=float), c[exp_col].to_numpy(dtype=float)
        pc_, scale = min(prob_factor, 1.0), prob_factor / min(prob_factor, 1.0)
        blocks.append(ClaimBlock(sid, np.where(ren > 0, pc_, 0.0), ren * scale, {"act163_sunset": exp_ * scale}))
    q = np.clip(c["cdcc_expanded_claim_prob"].to_numpy(dtype=float), 0.0, 1.0)
    pc_, scale = min(p_cdcc, 1.0), p_cdcc / min(p_cdcc, 1.0)
    ren, exp_ = c["cdcc_expanded"].to_numpy(dtype=float), c["cdcc_reverted"].to_numpy(dtype=float)
    cond_ren = np.divide(ren, q, out=np.zeros(len(q)), where=q > 0) * scale
    cond_exp = np.divide(exp_, q, out=np.zeros(len(q)), where=q > 0) * scale
    blocks.append(ClaimBlock(sid, q * pc_, cond_ren, {"act163_sunset": cond_exp}))

    def without_credits(df: pd.DataFrame) -> np.ndarray:
        return (df["spm_resources"] - df["hi_eitc_amount"] - df["hi_food_excise_amount"] - df["hi_cdcc_amount"]).to_numpy(dtype=float)

    return DrawSpec(blocks=tuple(blocks), baseline_fixed=without_credits,
                    scenario_fixed={"act163_sunset": without_credits}, n_draws=n_draws, seed=DEFAULT_SEED)


def poverty(u: pd.DataFrame, persons: pd.DataFrame, draws=None) -> pd.DataFrame:
    """SPM poverty in POVERTY_YEAR, expansions renewed (baseline) vs expired. With ``draws`` (:func:`claim_draws`)
    the headcounts are means over draws of who claims each credit and of each unit's medical spending (drawn from
    its MOOP donor pool, benefits.moop); without, every unit gets its expected credits and MOOP."""
    import dataclasses

    from tax_modeler.benefits.moop import moop_resource_draws
    from tax_modeler.poverty.impact import compute_poverty_impact_with_se

    yr = POVERTY_YEAR
    frame = spm_frame(u, persons)
    if draws is not None:
        draws = dataclasses.replace(draws, resource_draws=moop_resource_draws(u, persons, year=yr))
    res = compute_poverty_impact_with_se(frame, tax_year=yr, scenarios=("act163_sunset",),
                                         extrapolate_thresholds=True, draws=draws)
    s = res.by_state.iloc[0]
    hoh = res.by_household_type
    row = {
        "tax_year": yr,
        "poverty_rate_renewed": float(s["poverty_rate_baseline"]),
        "poverty_rate_expired": float(s["poverty_rate_act163_sunset"]),
        "persons_into_poverty": float(s["persons_lifted_act163_sunset"]),
        "poverty_gap_increase_$M": float(s["gap_closed_act163_sunset_$"]) / 1e6,
        # Sampling standard errors from the 80 ACS replicate weights (SDR).
        "persons_into_poverty_se": float(s["persons_lifted_act163_sunset_se"]),
        "poverty_gap_increase_se_$M": float(s["gap_closed_act163_sunset_$_se"]) / 1e6,
    }
    # Children newly below the threshold (SPM-unit child counts): each unit's probability of being poor in the
    # expired case and not in the renewed one (0 or 1 for a unit when nothing is drawn).
    f = res.units
    thr = f["spm_threshold"].to_numpy(dtype=float)
    p_new = (f["poor_prob_act163_sunset"].to_numpy(dtype=float) if "poor_prob_act163_sunset" in f.columns
             else (f["spm_resources_act163_sunset"].to_numpy(dtype=float) < thr).astype(float))
    p_old = (f["poor_prob_baseline"].to_numpy(dtype=float) if "poor_prob_baseline" in f.columns
             else (f["spm_resources"].to_numpy(dtype=float) < thr).astype(float))
    newly = p_new - p_old
    kids = f["n_children"].fillna(0).to_numpy(dtype=float)
    row["children_into_poverty"] = float((kids * f["weight"].to_numpy(dtype=float) * newly).sum())
    rep_cols = [c for c in f.columns if c.startswith("weight_r") and c[8:].isdigit()]
    child_r = np.array([(kids * f[c].to_numpy(dtype=float) * newly).sum() for c in rep_cols])
    row["children_into_poverty_se"] = float(np.sqrt(4 / len(rep_cols) * ((child_r - row["children_into_poverty"]) ** 2).sum()))
    z = 1.645                      # 90 percent, as the Census Bureau publishes
    row["persons_into_poverty_low90"] = row["persons_into_poverty"] - z * row["persons_into_poverty_se"]
    row["persons_into_poverty_high90"] = row["persons_into_poverty"] + z * row["persons_into_poverty_se"]
    row["children_into_poverty_low90"] = row["children_into_poverty"] - z * row["children_into_poverty_se"]
    row["children_into_poverty_high90"] = row["children_into_poverty"] + z * row["children_into_poverty_se"]
    info = res.draw_info.get("act163_sunset")
    row["headcount_method"] = "mean over draws of who claims each credit" if info else "expected credits"
    if info:
        row["n_draws"] = info["n_draws"]
        row["draw_seed"] = info["seed"]
        row["persons_into_poverty_mc_se"] = info["persons_lifted_mc_se"]
        row["persons_into_poverty_expectation"] = info["persons_lifted_expectation"]
        row["children_into_poverty_mc_se"] = info["children_lifted_mc_se"]
        row["children_into_poverty_expectation"] = info["children_lifted_expectation"]
        # the gap above is the expectation of the gap over the draws; the gap of the expected resources (which
        # understates it where credits are drawn: a gap is convex at the line) is kept beside it
        row["poverty_gap_increase_expected_resources_$M"] = float(s["gap_closed_act163_sunset_expected_$"]) / 1e6
        row["poverty_gap_increase_expected_resources_se_$M"] = float(s["gap_closed_act163_sunset_expected_$_se"]) / 1e6
    # SPM household types: head_of_household = one adult with children.
    for _, r in hoh.iterrows():
        row[f"persons_into_poverty_{r['filing_status']}"] = float(r["persons_lifted_act163_sunset"])
        row[f"poverty_rate_renewed_{r['filing_status']}"] = float(r["poverty_rate_baseline"])
        row[f"poverty_rate_expired_{r['filing_status']}"] = float(r["poverty_rate_act163_sunset"])
    return pd.DataFrame([row])


def _print_summary(rev: pd.DataFrame, cal: pd.DataFrame) -> None:
    pd.set_option("display.width", 200)
    print("\nCalibration and checks:")
    print(cal.to_string(index=False, float_format=lambda v: f"{v:,.3f}"))
    print("\nState credits, $M (expanded = Act 163 renewed; reverted = current law from TY2028; "
          "cdcc = child and dependent care):")
    cols = ["tax_year", "eitc_expanded_$M", "eitc_reverted_$M", "food_expanded_$M", "food_reverted_$M",
            "cdcc_expanded_$M", "cdcc_reverted_$M", "eitc_loss_$M", "food_loss_$M", "cdcc_loss_$M", "total_loss_$M"]
    print(rev[cols].to_string(index=False, float_format=lambda v: f"{v:,.1f}"))


def main(argv: list[str] | None = None) -> None:
    global IRS_RAKE_YEAR, IRS_PER_REPLICATE
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--no-irs-reweight", action="store_true",
                    help="skip the IRS fit of the tax-unit weights: reproduces the figures published before 2026-11-05")
    ap.add_argument("--same-factor-replicates", action="store_true",
                    help="every replicate carries the headline's IRS factor (the October 30 trial's method) "
                         "instead of being raked on its own")
    ap.add_argument("--irs-rake-year", type=int, default=IRS_RAKE_YEAR,
                    help="year the population is aged to when the factors are found (default: the IRS table's year)")
    args = ap.parse_args(argv)
    IRS_RAKE_YEAR = args.irs_rake_year
    IRS_PER_REPLICATE = not args.same_factor_replicates
    run(irs_reweight=IRS_REWEIGHT and not args.no_irs_reweight)


if __name__ == "__main__":
    logging.disable(logging.WARNING)
    main()
