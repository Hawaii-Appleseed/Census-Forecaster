"""Set the itemized-deduction tiers from $75,000 of AGI up to DOTAX Table A-4, class by class.

    uv run --no-sync python scripts/fit_deduction_tiers.py            # report the model against the table
    uv run --no-sync python scripts/fit_deduction_tiers.py --write    # and rewrite config/deduction_params.json

The model gives every unit its class's expected deduction (owning a home, giving and so on as probabilities), so the
number to match is Table A-4's allowable deductions per return, itemizers and non-itemizers together. In each class:

* mortgage interest, charitable giving and taxes are the table's dollars per return (interest divided by the class's
  mean ownership probability times the joint multiplier, giving by the claim rate), so the split by filing status stays
  the model's;
* ``other_deductions`` (a share of AGI) is solved so that the class's mean deduction, after the 3% limitation and with
  the standard deduction as a floor, is the table's. It holds casualty and miscellaneous deductions and the difference
  between the model's limitation and the table's.

The table stops at $400,000 and over. ``dotax_base.deduction_targets`` splits the total with Table A-8; by type, the
three classes under $1 million take the $300,000-$400,000 class's mix and $1 million and over the rest, where the old
tiers' relative sizes are kept. That class is matched as a share of AGI, because its income is set by a multi-year
window. Below $75,000 the tiers are unchanged: the standard deduction decides there.

Class means come from the calibrated base, whose weights depend on the deductions through tax, so after ``--write``
rebuild the base (chain step 1) and run the report again: it should be within 1% everywhere.
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "scripts")]
CONFIG = REPO / "packages" / "tax_modeler" / "config" / "deduction_params.json"
FLOOR = 75_000
TOP = 1_000_000


def population(pickle: Path):
    """(agi, status, weight, standard deduction) of the calibrated base with its $1M+ tail."""
    import _forecast_common as fc
    from tax_modeler.scenarios.act24_population import MID_ALPHA, MID_TOP_PREMIUM

    fc.CALIBRATED_PKL = pickle
    units, _ = fc.open_calibrated(shared=False).units(alpha=MID_ALPHA, top_premium=MID_TOP_PREMIUM)
    u = units[(units["weight"] > 0) & (units["income"] >= FLOOR)]
    from tax_modeler.liability.hawaii import calculate_hawaii_tax_for_units

    sd = calculate_hawaii_tax_for_units(u, tax_year=2023, deduction_params=None)["hi_standard_deduction"]
    return (u["income"].to_numpy(float), u["filing_status"].to_numpy(object), u["weight"].to_numpy(float),
            np.asarray(sd, dtype=float))


def class_means(pop, params) -> dict:
    from tax_modeler.calibration.dotax_base import deduction_targets
    from tax_modeler.liability.hawaii import _expected_itemized_arrays

    agi, status, w, sd = pop
    ded = np.maximum(sd, _expected_itemized_arrays(agi, status, params))
    out = {}
    for (lo, hi), t in deduction_targets().items():
        if lo < FLOOR:
            continue
        m = (agi >= lo) & (agi < hi)
        total, n, a = (ded * w)[m].sum(), w[m].sum(), (agi * w)[m].sum()
        out[lo, hi] = {"model": total / a if lo == TOP else total / n,
                       "dotax": t["agi_share"] if lo == TOP else t["per_return"]}
    return out


def by_type() -> dict:
    """Interest, taxes and giving per return and class, the $400,000+ class split as the module doc says."""
    from tax_modeler.calibration.dotax_base import deduction_targets, load_deductions

    a4 = {c["lo"]: c for c in load_deductions()["a4_taxable_resident"]["classes"]}
    kinds = ("interest", "taxes", "charitable")
    out = {lo: {k: c[f"{k}_M"] * 1e6 / c["total_n"] for k in kinds} for lo, c in a4.items() if FLOOR <= lo < 400_000}
    targets = {k[0]: v for k, v in deduction_targets().items()}
    left = {k: a4[400_000][f"{k}_M"] * 1e6 for k in kinds}
    for lo in (400_000, 500_000, 750_000):
        f = targets[lo]["per_return"] / targets[300_000]["per_return"]
        out[lo] = {k: out[300_000][k] * f for k in kinds}
        for k in kinds:
            left[k] -= out[lo][k] * targets[lo]["returns"]
    out[TOP] = {k: v / targets[TOP]["returns"] for k, v in left.items()}
    out[TOP]["agi"] = next(r["agi_M"] * 1e6 / r["returns"] for r in load_deductions()["a8_top_classes"] if r["lo"] == TOP)
    return out


def dump(params: dict) -> str:
    """The config's layout: one line per tier or status, whole dollars without a decimal."""
    whole = lambda o: ({k: whole(v) for k, v in o.items()} if isinstance(o, dict) else [whole(v) for v in o]  # noqa: E731
                       if isinstance(o, list) else int(o) if isinstance(o, float) and o.is_integer() and abs(o) >= 10 else o)
    text = json.dumps(whole(params), indent=2, ensure_ascii=False)
    return re.sub(r"\{\n\s+([^{}\[\]]*?)\n\s+\}",
                  lambda m: "{" + re.sub(r"\n\s+", " ", m[1]) + "}" if len(m[1]) < 130 and "_note" not in m[1] else m[0], text) + "\n"


def fit(params: dict, pop) -> dict:
    agi, status, w, _ = pop
    new, types = copy.deepcopy(params), by_type()
    joint = np.isin(status, ("married_filing_jointly", "qualifying_widow"))
    hoh = status == "head_of_household"
    p_own = np.zeros(len(agi))
    for name, m in (("joint", joint), ("hoh", hoh), ("other", ~joint & ~hoh)):
        h = params["homeownership"][name]
        p_own[m] = np.minimum(h["cap"], h["base"] + agi[m] / h["income_scale"] * h["slope"])
    p_own = p_own * np.where(joint, params["mortgage_interest_tiers"]["joint_multiplier"], 1.0)
    mean = lambda x, m: float((x * w)[m].sum() / w[m].sum())  # noqa: E731
    claim = params["charitable_giving"]["claim_rate"]
    classes = [(lo, hi) for lo, hi in class_means(pop, params) if lo < TOP]

    def tiers(section, rows, key, value, digits):
        """``rows`` with the classes from FLOOR to TOP replaced by ``value(lo, mask)``."""
        old = params[section][rows]
        mid = [{"max_agi": hi, key: round(value(lo, (agi >= lo) & (agi < hi)), digits)} for lo, hi in classes]
        new[section][rows] = [t for t in old if t["max_agi"] <= FLOOR] + mid + [t for t in old if t["max_agi"] > TOP]

    tiers("mortgage_interest_tiers", "tiers", "base_interest", lambda lo, m: types[lo]["interest"] / mean(p_own, m), -1)
    tiers("real_estate_taxes", "tiers", "amount", lambda lo, m: types[lo]["taxes"], -1)
    tiers("charitable_giving", "rates_by_agi", "rate",
          lambda lo, m: types[lo]["charitable"] / claim / mean(agi, m), 4)

    # $1 million and over: one factor on the old tiers of each type
    top = agi >= TOP
    from tax_modeler.liability.hawaii import _first_tier

    for section, rows, key, default, weight, target, digits in (
            ("mortgage_interest_tiers", "tiers", "base_interest", "default_base_interest", p_own, types[TOP]["interest"], -1),
            ("real_estate_taxes", "tiers", "amount", "default_amount", np.ones(len(agi)), types[TOP]["taxes"], -1),
            ("charitable_giving", "rates_by_agi", "rate", "default_rate", claim * agi,
             types[TOP]["charitable"] / types[TOP]["agi"] * mean(agi, top), 4)):
        s = params[section]
        f = target / mean(_first_tier(agi, s[rows], key, s[default]) * weight, top)
        for t in new[section][rows]:
            if t["max_agi"] > TOP:
                t[key] = round(t[key] * f, digits)
        new[section][default] = round(s[default] * f, digits)

    # the closing term, class by class
    other = {"rates_by_agi": [{"max_agi": FLOOR, "rate": 0.0}, *({"max_agi": hi, "rate": 0.0} for _, hi in classes)],
             "default_rate": 0.0}
    if note := params.get("other_deductions", {}).get("_note"):
        other = {"_note": note, **other}
    new["other_deductions"] = other
    for i, key in enumerate([*classes, (TOP, np.inf)]):
        def put(r, i=i):
            if i < len(classes):
                other["rates_by_agi"][i + 1]["rate"] = r
            else:
                other["default_rate"] = r
        lo, hi = -0.05, 0.10
        for _ in range(40):
            mid = (lo + hi) / 2
            put(mid)
            got = class_means(pop, new)[key]
            lo, hi = (mid, hi) if got["model"] < got["dotax"] else (lo, mid)
        put(round((lo + hi) / 2, 5))
    return new


def report(pop, params) -> float:
    worst = 0.0
    for (lo, _), r in class_means(pop, params).items():
        miss = r["model"] / r["dotax"] - 1
        worst = max(worst, abs(miss))
        f = "{:.4f}" if lo == TOP else "{:,.0f}"
        print(f"  ${lo:>9,}+  model {f.format(r['model']):>9}  DOTAX {f.format(r['dotax']):>9}  {100 * miss:+7.1f}%")
    return worst


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, default=REPO / "data" / "artifacts" / "sb3125_calibrated_base.pkl")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    params, pop = json.loads(CONFIG.read_text()), population(args.base)
    report(pop, params)
    if args.write:
        new = fit(params, pop)
        CONFIG.write_text(dump(new))
        print("rewritten:")
        report(pop, new)


if __name__ == "__main__":
    main()
