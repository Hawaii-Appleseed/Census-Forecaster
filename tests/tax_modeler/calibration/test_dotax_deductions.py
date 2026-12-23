"""Itemized deductions follow DOTAX Table A-4, and the base's status targets leave the $1M+ returns to the tail."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from tax_modeler.adjustments import itemized_deductions
from tax_modeler.adjustments.ultra_high_income_synthesizer_v2 import HIGH_INCOME_STATUS_SHARES
from tax_modeler.artifacts import load_canonical_deduction_params
from tax_modeler.calibration import act24_calibration, dotax_base, soi_top_anchor
from tax_modeler.liability.hawaii import _expected_itemized_arrays, _expected_itemized_deductions

TOP = (1_000_000, np.inf)
STATUSES = ("married_filing_jointly", "single", "head_of_household", "married_filing_separately")


def test_table_a4_adds_up():
    a4 = dotax_base.load_deductions()["a4_taxable_resident"]
    assert a4["total"]["total_M"] == pytest.approx(5_804.460335)
    for c in a4["classes"]:
        gross = sum(c[f"{k}_M"] for k in dotax_base.DEDUCTION_KINDS)
        assert gross - c["disallowed_M"] == pytest.approx(c["itemized_M"], abs=0.05)
        assert c["itemized_M"] + c["standard_M"] == pytest.approx(c["total_M"], abs=0.01)


def test_the_split_top_class_keeps_the_tables_total():
    t = dotax_base.deduction_targets()
    top = sum(v["per_return"] * v["returns"] for (lo, _), v in t.items() if lo >= 400_000)
    assert top / 1e6 == pytest.approx(670.16481)
    assert t[300_000, 400_000]["per_return"] == pytest.approx(151.451205e6 / 6_596)
    assert t[TOP]["agi_share"] == pytest.approx(0.088, abs=0.001)


def test_config_gives_each_class_its_table_deduction():
    """At DOTAX's own average income and filing-status mix of each class (Table A-2), without the calibrated base:
    the fit itself is on the base's incomes, so this is good to a few percent, not exact."""
    params = load_canonical_deduction_params()
    a2 = {r["lo"]: r for r in dotax_base.load_family()["a2_returns_by_status"]["taxable"]}
    for (lo, hi), t in dotax_base.deduction_targets().items():
        if lo < 75_000 or hi == np.inf:
            continue
        mix = a2[min(lo, 400_000)]
        w = np.array([mix["joint"], mix["single"], mix["hoh"]], dtype=float)
        agi = np.full(3, t["per_return"] / t["agi_share"])
        got = _expected_itemized_arrays(agi, np.array(STATUSES[:3], dtype=object), params)
        assert (got * w).sum() / w.sum() == pytest.approx(t["per_return"], rel=0.08), (lo, hi)


def test_scalar_and_arrays_agree_on_every_tier():
    params = load_canonical_deduction_params()
    agi = np.array([40e3, 80e3, 120e3, 180e3, 250e3, 350e3, 450e3, 600e3, 900e3, 1.5e6, 3e6, 8e6, 40e6])
    for s in STATUSES:
        arr = _expected_itemized_arrays(agi, np.full(len(agi), s, dtype=object), params)
        assert arr.tolist() == [_expected_itemized_deductions(float(a), s, params) for a in agi]


def test_hardcoded_fallback_is_the_config(tmp_path, monkeypatch):
    """The parameters used when the file cannot be read are the file's."""
    def strip(o):
        return {k: strip(v) for k, v in o.items() if not k.startswith("_")} if isinstance(o, dict) else o

    config = strip(json.loads(itemized_deductions._CONFIG_PATH.read_text()))
    monkeypatch.setattr(itemized_deductions, "_PARAMS", None)
    monkeypatch.setattr(itemized_deductions.fallbacks, "record", lambda *a: None)
    assert itemized_deductions._load_params(tmp_path / "missing.json") == config


def test_top_filing_mix_is_one_table():
    assert sum(HIGH_INCOME_STATUS_SHARES.values()) == pytest.approx(1.0)
    assert soi_top_anchor.HIGH_INCOME_STATUS_SHARES is HIGH_INCOME_STATUS_SHARES


def test_status_targets_leave_the_top_class_to_the_tail():
    """Table A-2's last class is $400,000 and over. The base holds units under $1M only, so the $1M+ joint returns
    come off the target; counted in, they put about 1,200 joint filers too many at $300,000 to $1 million."""
    agi = np.array([5e3, 15e3, 25e3, 35e3, 45e3, 6e4, 8e4, 12e4, 17e4, 25e4, 35e4, 45e4, 6e5, 8e5, 2e6])
    df = pd.DataFrame([{"agi": a, "filing_status": s, "hi_tax_before_credits": 1.0, "hi_state_tax": 1.0, "num_dependents": 2}
                       for a in agi for s in STATUSES])
    names, X, t = act24_calibration.constraints(df)
    target = dict(zip(names, t, strict=True))
    assert not X[df["agi"] >= 1e6].any()                       # no target counts a $1M+ unit
    under = sum(n for b, n in dotax_base.filer_targets().items() if b != TOP)
    assert sum(v for k, v in target.items() if k.startswith("status ")) == pytest.approx(under)
    joint = {k: v for k, v in target.items() if k.startswith("joint returns ")}
    assert sum(joint.values()) == pytest.approx(target["status married_filing_jointly"])
    a2_top = dotax_base.load_family()["a2_returns_by_status"]["taxable"][-1]["joint"]
    assert joint["joint returns 400k-1,000k"] == pytest.approx(a2_top - 1_704 * 0.765, rel=0.03)
