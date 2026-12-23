#!/usr/bin/env python3
"""Track record: what the model would have said before an enacted tax change, against what happened.

Not on the chain or the site. Method, leaks and refreshing: ``TRACK_RECORD_METHODOLOGY.md``.

    uv run python analyses/track_record.py                 # reports/track_record/{track_record.csv,summary.md,...}
    CF_MAX_WORKERS=2 uv run python analyses/track_record.py act163        # the PUMS run behind the Act 163 rows
    uv run python analyses/track_record.py register-act24  # freeze the published Act 24 estimates (once)

``build`` (the default) reads only committed files. ``act163`` needs the 2018-2022 five-year PUMS
(``packages/data/raw/pums``) and writes ``act163_model.csv``, which ``build`` reads. ``register-act24``
copies the published Act 24 figures into ``act24_registered.csv`` and refuses to overwrite it.
"""
from __future__ import annotations

import argparse
import functools
import json
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
OUT = REPO / "reports" / "track_record"
ACT163_MODEL = OUT / "act163_model.csv"
ACT24_REGISTERED = OUT / "act24_registered.csv"
COR_HISTORY = OUT / "cor_tat_error_history.csv"

CAL = "packages/tax_modeler/src/tax_modeler/data/calibration"
CREDITS_JSON = f"{CAL}/dotax_credits_claimed.json"
EITC_JSON = f"{CAL}/dotax_eitc_2024.json"
LEDGER = "packages/state_revenue/src/state_revenue/data/annual_collections.json"
MONTHLY = "packages/state_revenue/src/state_revenue/data/monthly_portal.json"
COR_JSON = "packages/state_revenue/src/state_revenue/data/cor_line_forecasts.json"
HB1049 = "data/dotax/hb1049_hd1_revenue_estimate.csv"
DOTAX24 = "packages/tax_modeler/src/tax_modeler/data/raw/dotax_act24_estimate.csv"
PUBLISHED24 = "site/data/act-24/fiscal_by_scenario.csv"

COLUMNS = [
    "act", "provision", "tax_type", "measure", "estimate_basis", "target_period", "information_cutoff",
    "horizon_years", "model_estimate", "model_low", "model_high", "range_kind", "actual", "actual_source",
    "last_pre_act_actual", "implied_effect_model", "implied_effect_actual", "official_ex_ante",
    "official_ex_ante_measure", "official_ex_ante_source", "error_pct", "status", "leakage", "notes",
]
STATUSES = ("scored", "pending_data", "not_scoreable")
ESTIMATE_BASES = ("level", "effect", "none")
NONE_LEAK = "none identified"
RANGE_TAT = "scenario range (hotel-demand elasticity 0 to -1.5), not a probability interval"
REGISTRATION_DATE = "2026-12-22"

CREDITS_CUTOFF = "reference period TY2022 and law before Act 163 (several TY2022 sources were published later)"
CARE_DONOR_YEARS = (2022, 2023)        # ASEC years, calendar 2021-2022


# ---------------------------------------------------------------------------
# rows and scoring (no model imports: tested on canned inputs)
# ---------------------------------------------------------------------------

def make_row(**kw) -> dict:
    """One row with every column; ``error_pct`` and the implied effects are derived, never typed."""
    extra = set(kw) - set(COLUMNS)
    if extra:
        raise ValueError(f"unknown columns: {sorted(extra)}")
    row = {c: kw.get(c) for c in COLUMNS}
    level = row["estimate_basis"] == "level"
    est, act, prior = row["model_estimate"], row["actual"], row["last_pre_act_actual"]
    if level and _has(est) and _has(prior):
        row["implied_effect_model"] = est - prior
    if level and _has(act) and _has(prior):
        row["implied_effect_actual"] = act - prior
    if row["status"] == "scored":
        if not (_has(est) and _has(act) and act != 0):
            raise ValueError(f"a scored row needs an estimate and a non-zero actual: {row['act']} {row['provision']}")
        row["error_pct"] = 100.0 * (est - act) / act
    return row


def _has(x) -> bool:
    return x is not None and not (isinstance(x, float) and np.isnan(x))


def validate(df: pd.DataFrame) -> list[str]:
    """Problems with a track-record table, empty when it is well formed."""
    bad = []
    if list(df.columns) != COLUMNS:
        return [f"columns differ: {list(df.columns)}"]
    for i, r in df.iterrows():
        tag = f"row {i} ({r['act']} / {r['provision']} / {r['target_period']})"
        if r["status"] not in STATUSES:
            bad.append(f"{tag}: unknown status {r['status']!r}")
        if r["estimate_basis"] not in ESTIMATE_BASES:
            bad.append(f"{tag}: unknown estimate_basis {r['estimate_basis']!r}")
        if pd.isna(r["leakage"]) or not str(r["leakage"]).strip():
            bad.append(f"{tag}: blank leakage (write '{NONE_LEAK}')")
        if r["status"] == "scored":
            for c in ("information_cutoff", "actual_source", "leakage", "model_estimate", "actual", "error_pct",
                      "horizon_years"):
                if pd.isna(r[c]) or not str(r[c]).strip():
                    bad.append(f"{tag}: scored row with blank {c}")
            if r["estimate_basis"] != "level":
                bad.append(f"{tag}: only levels are scored")
        elif pd.notna(r["error_pct"]):
            bad.append(f"{tag}: unscored row carries an error")
        if pd.notna(r["model_low"]) != pd.notna(r["model_high"]):
            bad.append(f"{tag}: one-sided range")
        if pd.notna(r["model_low"]) and pd.notna(r["model_high"]):
            if pd.isna(r["range_kind"]):
                bad.append(f"{tag}: range without range_kind")
            if pd.notna(r["model_estimate"]) and not r["model_low"] - 1e-9 <= r["model_estimate"] <= r["model_high"] + 1e-9:
                bad.append(f"{tag}: estimate outside its own range")
    if df.duplicated(["act", "provision", "target_period"]).any():
        bad.append("duplicate (act, provision, target_period)")
    return bad


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """Mean absolute percentage error of the scored rows by tax type and horizon, always with n."""
    s = df[df["status"] == "scored"]
    rows = []
    for (tax, h), g in s.groupby(["tax_type", "horizon_years"], sort=True):
        rows.append({"tax_type": tax, "horizon_years": int(h), "n": len(g),
                     "mean_abs_error_pct": float(g["error_pct"].abs().mean()),
                     "mean_error_pct": float(g["error_pct"].mean())})
    return pd.DataFrame(rows, columns=["tax_type", "horizon_years", "n", "mean_abs_error_pct", "mean_error_pct"])


def coverage(df: pd.DataFrame) -> tuple[int, int]:
    """(scored rows whose stated range holds the actual, scored rows that state a range)."""
    s = df[(df["status"] == "scored") & df["model_low"].notna()]
    inside = (s["actual"] >= s["model_low"]) & (s["actual"] <= s["model_high"])
    return int(inside.sum()), len(s)


# ---------------------------------------------------------------------------
# Act 163: the PUMS run
# ---------------------------------------------------------------------------

def run_act163(out: Path = ACT163_MODEL) -> None:
    """The population as of TY2022 information, aged to TY2022-2024; each credit's eligible dollars under the
    old and new law. Writes model quantities only; take-up is fitted in ``act163_rows``."""
    sys.path[:0] = [str(REPO / "scripts"), str(REPO / "chain"), str(HERE)]
    warnings.filterwarnings("ignore")
    import forecast_working_family_credits as wfc
    import poverty_impact_report as pir
    import wfc_targets_backtest as wtb
    from tax_modeler.calibration import irs_household_rake as rk
    from tax_modeler.credits.hi_cdcc import (
        ACT163_CAPS,
        DONOR_FAMILIES_PATH,
        PRIOR_CAPS,
        compute_hi_cdcc_expected,
        donor_expense_distribution,
    )
    from tax_modeler.credits.hi_food_excise import (
        ACT163_JOINT,
        ACT163_SINGLE,
        PRIOR_JOINT,
        PRIOR_SINGLE,
        HawaiiFoodExciseParameters,
        compute_hi_food_excise_for_units,
        qualified_exemption_share,
    )
    from tax_modeler.pipeline import apply_credit_takeup, compute_base_tax, enrich_with_spm_unit_id
    from tax_modeler.projection import tax_unit_projector as tup

    tup._DEFAULT_BASE_YEAR = 2022                              # the 2018-2022 file's incomes are in 2022 dollars
    rk.irs_targets = functools.partial(rk.irs_targets, 2022)   # rake to the TY2022 IRS table

    # wtb.build_base discards the person file, which the food credit's qualification share needs.
    kept = {}
    real_load = pir._load_units

    def load(*a, **kw):
        units, persons = real_load(*a, **kw)
        kept["persons"] = persons
        return units, persons

    pir._load_units = load
    try:
        base = wtb.build_base("new", wtb.PUMS_5YR_2018_2022)
    finally:
        pir._load_units = real_load
    base, persons = enrich_with_spm_unit_id(base, kept["persons"])     # adds the person ids, as the step does
    base = base.assign(food_qualified_share=qualified_exemption_share(base, persons))
    rake = wfc.irs_rake(base, year=2022, per_replicate=False)

    donors_file = out.parent / "_donors.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    fam = pd.read_parquet(DONOR_FAMILIES_PATH)
    fam[fam["asec_year"].isin(CARE_DONOR_YEARS)].to_parquet(donors_file)
    donors = donor_expense_distribution(donors_file)
    donors_file.unlink()

    prior = HawaiiFoodExciseParameters(single=PRIOR_SINGLE, joint=PRIOR_JOINT)
    act163 = HawaiiFoodExciseParameters(single=ACT163_SINGLE, joint=ACT163_JOINT)
    rows = []
    for year in (2022, 2023, 2024):
        # eitc_poverty_alpha=0: the optional poverty-rate EITC scaling reads ACS data through 2024.
        aged = pir._build_units_for_tax_year(base, year, project=True, use_cbo_aging=True, eitc_poverty_alpha=0.0)
        u2 = pir._apply_eitc_reweight(rk.apply_household_factors(aged, rake.factors), tax_year=2022)
        u = apply_credit_takeup(u2, year=2022, programs=("eitc",), scale_eitc_dollars=False)
        w = u["weight"].to_numpy(dtype=float)
        fed = u["eitc_amount"].fillna(0).clip(lower=0).to_numpy(dtype=float)
        # Old-law EITC was nonrefundable: capped at Hawaiʻi tax before credits. Only TY2022 is needed, the
        # year the take-up factor is fitted in.
        tax = (compute_base_tax(u, tax_year=2022)["hi_tax_before_credits"].fillna(0).clip(lower=0).to_numpy(float)
               if year == 2022 else np.full(len(u), np.nan))
        food_old = compute_hi_food_excise_for_units(u, params=prior, out_col="x")["x"].to_numpy()
        food_new = compute_hi_food_excise_for_units(u, params=act163, out_col="x")["x"].to_numpy()
        care = compute_hi_cdcc_expected(u, expanded=ACT163_CAPS, reverted=PRIOR_CAPS, donors=donors)
        capped = np.minimum(0.2 * fed, tax)                   # NaN outside TY2022

        def m(x, w=w):
            return float((x * w).sum() / 1e6)

        row = {
            "tax_year": year,
            "fed_eitc_$M": m(fed), "fed_eitc_claimants": float(w[fed > 0].sum()),
            "eitc20_uncapped_$M": m(0.2 * fed), "eitc20_nonrefundable_$M": m(capped),
            "eitc20_nonrefundable_claimants": float(w[capped > 0].sum()) if year == 2022 else np.nan,
            "eitc40_$M": m(0.4 * fed),
            "food_prior_$M": m(food_old), "food_prior_claimants": float(w[food_old > 0].sum()),
            "food_act163_$M": m(food_new), "food_act163_claimants": float(w[food_new > 0].sum()),
            "cdcc_prior_$M": m(care["cdcc_reverted"].to_numpy()),
            "cdcc_act163_$M": m(care["cdcc_expanded"].to_numpy()),
            "tax_units": float(w.sum()),
        }
        rows.append(row)
        print(row, flush=True)
    pd.DataFrame(rows).to_csv(out, index=False, float_format="%.6f")
    out.with_suffix(".json").write_text(json.dumps({
        "script": "analyses/track_record.py act163", "model_code_commit": _git_head(),
        "pums": "2018-2022 ACS 5-year, Hawaii", "cbo_vintage": "2026-02", "irs_rake_year": 2022,
        "cdcc_donor_asec_years": list(CARE_DONOR_YEARS), "rake_max_abs_rel_error": rake.info["max_abs_rel_error"],
    }, indent=1) + "\n")
    print(f"wrote {out}")


def _git_head() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True,
                          text=True, check=True).stdout.strip()


# ---------------------------------------------------------------------------
# Act 163 rows
# ---------------------------------------------------------------------------

def dotax_actuals() -> dict:
    """$M by credit and tax year, from the Department's parsed reports."""
    claimed = json.loads((REPO / CREDITS_JSON).read_text())["years"]
    out = {k: {int(y): v[k]["dollars_k"] / 1e3 for y, v in claimed.items()}
           for k in ("eitc", "food_excise", "cdcc")}
    rep = json.loads((REPO / EITC_JSON).read_text())
    out["eitc"][int(rep["tax_year"])] = rep["table_1_by_federal_agi"]["total"]["new"]["dollars"] / 1e6
    return out


def act163_estimates(model: pd.DataFrame, actuals: dict) -> dict:
    """Take-up fitted to DOTAX TY2022 under the old law, applied to the new law: ``{(credit, year): $M}`` and
    ``{credit: factor}``."""
    m = model.set_index("tax_year")
    fit = {"eitc": actuals["eitc"][2022] / m.loc[2022, "eitc20_nonrefundable_$M"],
           "food_excise": actuals["food_excise"][2022] / m.loc[2022, "food_prior_$M"],
           "cdcc": actuals["cdcc"][2022] / m.loc[2022, "cdcc_prior_$M"]}
    col = {"eitc": "eitc40_$M", "food_excise": "food_act163_$M", "cdcc": "cdcc_act163_$M"}
    est = {(c, y): float(fit[c] * m.loc[y, col[c]]) for c in fit for y in (2023, 2024)}
    return {"estimates": est, "factors": {k: float(v) for k, v in fit.items()}}


CREDIT_LEAKS = [
    "CBO February 2026 income growth by component (knows TY2023 and TY2024)",
    "2018-2022 five-year PUMS (published after TY2023 began)",
    "IRS SOI TY2022 returns and EITC-by-children counts and DOTAX TY2022 claims (published after TY2023 began)",
    "model structure built in 2026 with later data in view (claimant assignment, filing-status weights from the "
    "2024 PUMS, IRS household rake, food/excise qualification rules, Hawaii-to-CBO growth ratios)",
]


def act163_rows(model: pd.DataFrame, actuals: dict) -> list[dict]:
    prim = act163_estimates(model, actuals)
    m = model.set_index("tax_year")
    hd1 = pd.read_csv(REPO / HB1049).set_index("item")["FY2024"]
    hd1_note = ("DOTAX's estimate is for HB1049 HD1, a different draft (EITC at 30%, a food/excise table with "
                "indexing and a cliff reduction), not for the enacted act; it is a change in revenue, not a level.")
    spec = {
        "eitc": {
            "act": "Act 163 (2023) and Act 114 (2022)",
            "provision": "earned income tax credit: nonrefundable to refundable and 20% to 40% of federal",
            "measure": "state EITC claimed for the tax year by all filers ($M)",
            "extra": ["TY2024 federal EITC parameters (published November 2023)"],
            "official": ("eitc_30pct", "HB1049 HD1 revenue effect, FY2024, EITC at 30% ($M, negative = cost)"),
            "notes": "One combined row: the TY2023 jump holds both Act 114 (refundability) and Act 163 (rate).",
        },
        "food_excise": {
            "act": "Act 163 (2023)", "provision": "refundable food/excise tax credit: doubled table",
            "measure": "food/excise credit claimed for the tax year ($M)", "extra": [],
            "official": ("food_excise", "HB1049 HD1 revenue effect, FY2024, food/excise ($M, negative = cost)"),
            "notes": "Take-up held at its TY2022 old-law rate: a larger credit drawing more claimants is not modelled.",
        },
        "cdcc": {
            "act": "Act 163 (2023)", "provision": "dependent care credit: expense limits raised",
            "measure": "child and dependent care credit claimed for the tax year ($M)",
            "extra": ["care pay rates above $50,000 AGI fitted to IRS TY2023 returns",
                      "care spending donors (CPS ASEC 2022-2023) priced in 2023 dollars"],
            "official": None, "notes": "",
        },
    }
    rows = []
    for credit, s in spec.items():
        for year in (2023, 2024):
            has_actual = year in actuals[credit]
            leaks = CREDIT_LEAKS + [x for x in s["extra"]
                                    if not (credit == "eitc" and year == 2023 and x.startswith("TY2024"))]
            notes = [s["notes"], f"Take-up factor {prim['factors'][credit]:.3f}, DOTAX TY2022 over the model's "
                                 "TY2022 old-law dollars."]
            if credit == "eitc":
                uncapped = actuals["eitc"][2022] / m.loc[2022, "eitc20_uncapped_$M"]
                notes.append(f"Sensitivities, not the score: every modelled federal claimant claiming the state "
                             f"credit {m.loc[year, 'eitc40_$M']:.1f}; take-up fitted without the nonrefundable cap "
                             f"{uncapped * m.loc[year, 'eitc40_$M']:.1f}.")
                if year == 2024:
                    notes.append("Actual is the new credit in DOTAX's EITC report; TY2022-2023 are from Tax Credits "
                                 "Claimed, which differed from that report by about 2% for TY2023.")
            off = s["official"] if year == 2023 else None
            if off:
                notes.append(hd1_note)
            rows.append(make_row(
                act=s["act"], provision=s["provision"], tax_type="individual income tax credits",
                measure=s["measure"], estimate_basis="level", target_period=f"TY{year}",
                information_cutoff=CREDITS_CUTOFF, horizon_years=year - 2022,
                model_estimate=prim["estimates"][(credit, year)],
                actual=actuals[credit].get(year),
                actual_source=(EITC_JSON if credit == "eitc" and year == 2024 else CREDITS_JSON),
                last_pre_act_actual=actuals[credit][2022],
                official_ex_ante=float(hd1[off[0]]) if off else None,
                official_ex_ante_measure=off[1] if off else None,
                official_ex_ante_source=HB1049 if off else None,
                status="scored" if has_actual else "pending_data",
                leakage="; ".join(leaks),
                notes=" ".join(n for n in notes if n) + ("" if has_actual else
                      " Pending: DOTAX's TY2024 Tax Credits Claimed workbook."),
            ))
    return rows


# ---------------------------------------------------------------------------
# transient accommodations tax
# ---------------------------------------------------------------------------

#: act, the COR meeting used (before the Legislature passed the act), rate before, target fiscal years.
TAT_CASES = (
    ("Act 1 (2017 Special Session)", "2017-05-30", 0.0925, (2018, 2019), "9.25% to 10.25% from January 2018"),
    ("Act 96 (2025)", "2025-03-12", 0.1025, (2026, 2027), "10.25% to 11% from January 2026"),
)


def last_complete_fy(meeting: str) -> int:
    d = pd.Timestamp(meeting)
    return d.year if d.month >= 7 else d.year - 1


def tat_level(old_base: float, rate_ratio: float, new_rate: float, old_rate: float, elasticity: float) -> float:
    """Collections under the new rate from the old-law forecast, with ``state_revenue.excise.score_tat``'s
    response: quantity moves ``elasticity`` times the change in the price with tax. ``rate_ratio`` is the
    year's day-weighted rate over ``old_rate``; ``new_rate`` that day-weighted rate."""
    quantity = 1.0 + elasticity * ((1 + new_rate) / (1 + old_rate) - 1)
    return old_base * rate_ratio * quantity


PANDEMIC_YEARS = range(2020, 2023)      # target fiscal years left out of the placebo
PANDEMIC_MEETINGS = (2020, 2021)        # and meetings held in these calendar years


def cor_tat_history() -> pd.DataFrame:
    """The rows' own old-law method applied where no rate changed: each March and May Council meeting's TAT line
    plus the collections outside the general fund in the last complete year, against total collections. Leaves
    out the pandemic (targets in FY2020-2022, meetings in 2020-2021) and targets whose rate changed after the
    meeting."""
    from state_revenue.cor import load_cor_forecasts
    from state_revenue.ledger import load_ledger

    ledger = load_ledger("all")
    rows = []
    for f in load_cor_forecasts():
        if f.meeting.month not in (3, 5) or f.meeting.year in PANDEMIC_MEETINGS:
            continue
        done = last_complete_fy(f.meeting.isoformat())
        if done not in f.base or done not in ledger.years:
            continue
        non_gf = ledger[done].lines["transient_accommodations"] - f.base[done]["transient_accommodations"]
        for fy, v in f.estimates.items():
            rate_changed = (f.meeting.year < 2018 and fy >= 2018) or (done < 2025 and fy >= 2026)
            if fy not in ledger.years or fy in PANDEMIC_YEARS or rate_changed:
                continue
            est = v["transient_accommodations"] + non_gf
            act = ledger[fy].lines["transient_accommodations"]
            rows.append({"meeting": f.meeting.isoformat(), "fiscal_year": fy, "horizon_years": fy - done,
                         "method_forecast_k": est, "actual_k": act, "error_pct": 100 * (est / act - 1)})
    return pd.DataFrame(rows)


def tat_rows() -> list[dict]:
    from state_revenue.cor import load_cor_forecasts
    from state_revenue.elasticities import get
    from state_revenue.excise import rate_in
    from state_revenue.ledger import load_ledger
    from state_revenue.tracker import monthly_series

    cors = {f.meeting.isoformat(): f for f in load_cor_forecasts()}
    ledger = load_ledger("all")
    series, preliminary = monthly_series()
    els = dict(get("transient_accommodations").items())
    rows = []
    for act, meeting, old_rate, years, what in TAT_CASES:
        f = cors[meeting]
        done = last_complete_fy(meeting)
        total_done = ledger[done].lines["transient_accommodations"]
        non_gf = total_done - f.base[done]["transient_accommodations"]
        for fy in years:
            old_base = (f.estimates[fy]["transient_accommodations"] + non_gf) / 1e3
            new_rate = rate_in("transient_accommodations", fy)
            levels = {k: tat_level(old_base, new_rate / old_rate, new_rate, old_rate, e) for k, e in els.items()}
            months = [f"{fy - 1}-{m:02d}" for m in range(7, 13)] + [f"{fy}-{m:02d}" for m in range(1, 7)]
            complete = all(m in series for m in months)
            actual, source, prelim_n = None, LEDGER, 0
            if fy in ledger.years:
                actual = ledger[fy].lines["transient_accommodations"] / 1e3
            elif complete:
                actual = sum(series[m]["transient_accommodations"] for m in months) / 1e6
                prelim_n = sum(m in preliminary for m in months)
                source = MONTHLY
            static = old_base * new_rate / old_rate
            notes = [f"{what}. Old-law base: Council on Revenues general fund line at {meeting} "
                     f"({f.estimates[fy]['transient_accommodations'] / 1e3:.1f}) plus FY{done} collections outside "
                     f"the general fund ({non_gf / 1e3:.1f}), times the year's day-weighted rate over the old rate "
                     f"({new_rate / old_rate:.4f}). Estimate is the middle elasticity (-1.0); static "
                     f"{static:.1f}."]
            if actual is not None:
                notes.append(f"Static error {100 * (static / actual - 1):+.1f}% is, by construction, the error of "
                             "the old-law base forecast if the response is zero: one year's total cannot separate "
                             "the Council's baseline from the rate-change score.")
            if fy in (2018, 2026):
                notes.append("Half-year of the new rate; returns are filed a month in arrears, so cash carries "
                             "slightly less than half.")
            if fy >= 2026:
                notes.append("Act 96 also taxes cruise fares (enjoined December 31, 2025), not in this estimate.")
            if prelim_n:
                notes.append(f"Actual is preliminary: {prelim_n} months from the DOTAX Collections Portal.")
            if actual is None:
                notes.append(f"Pending: all of FY{fy}'s monthly collections.")
            leaks = ["actuals for the last complete fiscal year before the meeting read at their current vintage",
                     "method (meeting chosen, collections outside the general fund added flat) designed in 2026 with "
                     "the outcome in view"]
            if done == 2016:
                leaks.append("FY2016 ledger total includes any revision made after May 2017")
            rows.append(make_row(
                act=act, provision=f"transient accommodations tax rate, {what}",
                tax_type="transient accommodations tax",
                measure="state transient accommodations tax collections, all funds ($M)", estimate_basis="level",
                target_period=f"FY{fy}", information_cutoff=f"Council on Revenues meeting of {meeting}",
                horizon_years=fy - done, model_estimate=levels["mid"], model_low=min(levels.values()),
                model_high=max(levels.values()), range_kind=RANGE_TAT, actual=actual, actual_source=source,
                last_pre_act_actual=total_done / 1e3, status="scored" if actual is not None else "pending_data",
                leakage="; ".join(leaks), notes=" ".join(notes),
            ))
    return rows


# ---------------------------------------------------------------------------
# unscored and pre-registered rows
# ---------------------------------------------------------------------------

#: DOTAX's Act 46 loss by fiscal year, $M, as the Council's May 21, 2026 letter restates it
#: (quoted in SB3125_CD1_FORECAST.md, "Third check").
ACT46_DOTAX = {2026: -596.6, 2027: -740.1, 2028: -922.7, 2029: -1052.6, 2030: -1262.3, 2031: -1347.5,
               2032: -1453.2}


def pending_rows() -> list[dict]:
    rows = [make_row(
        act="Act 237 (2021)", provision="rental motor vehicle surcharge $5 to $5.50-$8 a day, 2022-2027",
        tax_type="rental motor vehicle surcharge", measure="surcharge collections ($M)", estimate_basis="none",
        target_period="FY2023", status="not_scoreable", leakage=NONE_LEAK,
        actual_source=LEDGER,
        notes="The Council does not forecast this line, and the ledger's history before the act (FY2019-2021) is "
              "mostly the pandemic. A base forecast built now would be a choice made knowing the outcome.",
    )]
    for fy, v in ACT46_DOTAX.items():
        rows.append(make_row(
            act="Act 46 (2024)", provision="income tax brackets and standard deduction", tax_type="individual income tax",
            measure="revenue effect of the act (not a level; realised collections give only a total)",
            estimate_basis="none", target_period=f"FY{fy}", status="pending_data", leakage=NONE_LEAK,
            official_ex_ante=v, official_ex_ante_measure="DOTAX revenue effect ($M, negative = cost)",
            official_ex_ante_source="SB3125_CD1_FORECAST.md (Council on Revenues letter, May 21, 2026)",
            notes="Restated by DOTAX in 2026, not necessarily its 2024 figure. To score: DOTAX's Individual Income "
                  "Tax Statistics for TY2024 on (returns by AGI class and filing status), so the realised "
                  "population can be taxed under both laws; that would test the incidence base, not observe "
                  "the counterfactual.",
        ))
    rows.append(make_row(
        act="Act 95 (2025)", provision="cigarette tax 16 to 18 cents each from January 2026", tax_type="cigarette tax",
        measure="cigarette tax collections ($M)", estimate_basis="none", target_period="FY2027",
        status="pending_data", leakage=NONE_LEAK,
        notes="To score: FY2027 cigarette collections (the first full year) and an ex-ante base from before May 2025.",
    ))
    return rows


_ACT24_LINES = {   # DOTAX line -> (label, the published columns that make the comparable figure)
    "brackets": ("brackets, residents and nonresidents", ("bracket_delta_post_$M", "nonresident_delta_post_$M")),
    "renewable_energy": ("renewable energy credit", ("reec_savings_$M",)),
    "capital_goods": ("capital goods credit", ("cgec_savings_$M",)),
    "research": ("research credit", ("tcra_savings_$M",)),
    "high_technology": ("high technology credit", ("htbitc_savings_$M",)),
    "other_credits": ("other credits", ()),
    "total": ("all provisions", ("total_impact_$M",)),
}


def register_act24(out: Path = ACT24_REGISTERED) -> None:
    """Freeze the published Act 24 figures and DOTAX's lines, once."""
    if out.exists():
        raise SystemExit(f"{out} exists: a registration is not rewritten")
    pub = pd.read_csv(REPO / PUBLISHED24)
    meta = json.loads((REPO / PUBLISHED24).with_name("manifest.json").read_text())
    dotax = pd.read_csv(REPO / DOTAX24, index_col="line")
    dotax.columns = dotax.columns.astype(int)
    dotax.loc["total"] = dotax.sum()
    rows = []
    for line, (_, cols) in _ACT24_LINES.items():
        for year in dotax.columns:
            rec = {"registered": REGISTRATION_DATE, "published_run_git_sha": meta["git_sha"], "line": line,
                   "tax_year": year, "dotax": round(float(dotax.loc[line, year]), 2)}
            for scen in ("MID", "LOW", "HIGH"):
                r = pub[(pub.scenario == scen) & (pub.tax_year == year)].iloc[0]
                rec[scen.lower()] = round(float(sum(r[c] for c in cols)), 2) if cols else None
            rows.append(rec)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out}")


def act24_rows(reg: pd.DataFrame) -> list[dict]:
    rows = []
    for r in reg.itertuples():
        label, cols = _ACT24_LINES[r.line]
        modelled = bool(cols)
        rows.append(make_row(
            act="Act 24 (2026)", provision=label, tax_type="individual income tax and credits",
            measure=f"revenue gained against the Act 46 baseline, {label} ($M, positive = gain)",
            estimate_basis="effect" if modelled else "none", target_period=f"TY{r.tax_year}",
            information_cutoff=(f"registered {r.registered}, published run {r.published_run_git_sha}"),
            horizon_years=r.tax_year - 2026,
            model_estimate=r.mid if modelled else None,
            model_low=min(r.low, r.high, r.mid) if modelled else None,
            model_high=max(r.low, r.high, r.mid) if modelled else None,
            range_kind="LOW and HIGH scenarios, not a probability interval" if modelled else None,
            implied_effect_model=None,
            official_ex_ante=r.dotax, official_ex_ante_measure="DOTAX estimate, same line, tax year ($M)",
            official_ex_ante_source=DOTAX24, actual_source=None, status="pending_data", leakage=NONE_LEAK,
            notes="Pre-registered before the act's first tax year. Frame: vs Act 46, not vs pre-Act-46 law. "
                  + ("The model's bracket figure is after behavioral response; DOTAX's is static. "
                     if r.line == "brackets" else "")
                  + "An effect against a counterfactual is never observed: what can be checked is DOTAX's TY2027+ "
                    "credit claims and return statistics by AGI class.",
        ))
        if modelled:
            rows[-1]["implied_effect_model"] = r.mid
    return rows


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------

def build_table() -> pd.DataFrame:
    rows = (act163_rows(pd.read_csv(ACT163_MODEL), dotax_actuals()) + tat_rows() + pending_rows()
            + act24_rows(pd.read_csv(ACT24_REGISTERED)))
    df = pd.DataFrame(rows, columns=COLUMNS)
    problems = validate(df)
    if problems:
        raise SystemExit("\n".join(problems))
    return df


def _fmt(x, spec=".1f") -> str:
    return "" if pd.isna(x) else format(x, spec)


def summary_md(df: pd.DataFrame, history: pd.DataFrame, takeup: dict, full_claim: float) -> str:
    s = df[df["status"] == "scored"]
    inside, ranged = coverage(df)
    out = ["# Track record: enacted tax changes, estimate against outcome", "",
           "Generated by `analyses/track_record.py`; method and leaks in `TRACK_RECORD_METHODOLOGY.md`. "
           "Not on the chain or the site.", "",
           f"**{len(s)} scored rows. That is too few for any calibration claim.** They come from "
           f"{s['act'].str.replace(' and Act 114 (2022)', '', regex=False).nunique()} acts, rows of one act share "
           "their errors, and every estimate was built after the outcome was known, with the leaks listed in "
           "`track_record.csv`.", "",
           "## Scored rows ($M)", "",
           "| Act | Line | Period | Horizon | Estimate | Range | Actual | Error |",
           "|---|---|---|--:|--:|--:|--:|--:|"]
    for r in s.itertuples():
        rng = "" if pd.isna(r.model_low) else f"{r.model_low:.1f} to {r.model_high:.1f}"
        out.append(f"| {r.act} | {r.measure.split(' claimed')[0].split(' ($M)')[0]} | {r.target_period} | "
                   f"{r.horizon_years:.0f} | {r.model_estimate:.1f} | {rng} | {r.actual:.1f} | {r.error_pct:+.1f}% |")
    out += ["", "## Mean absolute percentage error", "",
            "| Tax type | Horizon (years) | n | Mean absolute error | Mean error |", "|---|--:|--:|--:|--:|"]
    for r in aggregate(df).itertuples():
        out.append(f"| {r.tax_type} | {r.horizon_years} | {r.n} | {r.mean_abs_error_pct:.1f}% | "
                   f"{r.mean_error_pct:+.1f}% |")
    out += ["", f"Stated ranges containing the outcome: {inside} of {ranged}. The other "
                f"{len(s) - ranged} scored rows state no range. A range here is a set of scenarios, not an interval "
                "with a stated probability. The transient accommodations ranges vary only the demand response, "
                "which is small beside the error in the base forecast.", "",
            "## The largest miss", "",
            f"The state EITC estimate fits take-up to TY2022, when the credit was nonrefundable (factor "
            f"{takeup['eitc']:.3f}). Refundability drew more claimants, which that factor cannot know. Assuming "
            f"instead that every modelled federal claimant claims gives {full_claim:.1f} for TY2023; that is not "
            "the score, because choosing it now would be choosing with the outcome in view.", "",
            "## The same method where no rate changed", "",
            "The transient accommodations rows rest on a Council on Revenues forecast. The same old-law method "
            "(Council line plus collections outside the general fund), from March and May meetings, in years "
            "with no rate change and outside the pandemic:", "",
            "| Horizon (years) | n | Mean absolute error | Mean error |", "|--:|--:|--:|--:|"]
    for h, g in history[history["horizon_years"].between(1, 3)].groupby("horizon_years"):
        out.append(f"| {h} | {len(g)} | {g['error_pct'].abs().mean():.1f}% | {g['error_pct'].mean():+.1f}% |")
    out += ["", "## Not scored", "", "| Act | Status | Rows | Periods |", "|---|---|--:|---|"]
    rest = df[df["status"] != "scored"]
    for (act, status), g in rest.groupby(["act", "status"], sort=False):
        periods = list(dict.fromkeys(g["target_period"]))
        span = periods[0] if len(periods) == 1 else f"{periods[0]} to {periods[-1]}"
        out.append(f"| {act} | {status} | {len(g)} | {span} |")
    out += ["", "Act 24 rows are pre-registrations (`act24_registered.csv`): published figures and DOTAX's, "
                f"recorded {REGISTRATION_DATE}."]
    return "\n".join(out) + "\n"


def build(out_dir: Path = OUT) -> None:
    df = build_table()
    history = cor_tat_history()
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "track_record.csv", index=False, float_format="%.3f")
    history.to_csv(out_dir / COR_HISTORY.name, index=False, float_format="%.3f")
    model = pd.read_csv(ACT163_MODEL)
    takeup = act163_estimates(model, dotax_actuals())["factors"]
    full_claim = float(model.set_index("tax_year").loc[2023, "eitc40_$M"])
    (out_dir / "summary.md").write_text(summary_md(df, history, takeup, full_claim))
    print(df[df.status == "scored"][["act", "target_period", "model_estimate", "actual", "error_pct"]]
          .to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", default="build", choices=["build", "act163", "register-act24"])
    cmd = ap.parse_args().cmd
    {"build": build, "act163": run_act163, "register-act24": register_act24}[cmd]()


if __name__ == "__main__":
    main()
