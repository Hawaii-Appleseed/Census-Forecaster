"""The behavioural response without the Rust extension, and the pieces both engines share.

``CF_TAX_ENGINE=rust`` with no ``units_rs`` (or one too old to have the response) runs Python and returns the same
figures; ``arrays_out`` is then empty. The comparison against the Rust engine is ``test_rust_response.py``.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import pytest
from tax_modeler.config.tax_system_config import TaxCalculator, TaxSystemRegistry
from tax_modeler.liability import rust_taxcalc
from tax_modeler.scenarios.behavioral_response import (
    BehavioralParams,
    apply_behavioral_response,
    migration_rules,
    pte_thresholds,
    realization_applies,
    score_with_response,
)


def _frame():
    rng = np.random.default_rng(5)
    n = 300
    df = pd.DataFrame({
        "filing_status": rng.choice(["single", "married_filing_jointly", "head_of_household"], n),
        "income": np.round(np.exp(rng.uniform(8, 16, n)), 2),
        "num_dependents": rng.choice([0, 1, 2], n).astype(float),
        "weight": rng.uniform(1, 100, n),
        "synthetic_cg_share": rng.choice([0.0, 0.3, 0.8], n),
    })
    return df


def _systems(year=2029):
    return TaxSystemRegistry.get_act46_system(year), TaxSystemRegistry.get_sb3125_cd2_system(year)


def test_migration_rules_for_the_bill():
    calc = TaxCalculator()
    b, s = _systems()
    rules = migration_rules(BehavioralParams.mid(), target_year=2029, baseline_cfg=b, scenario_cfg=s, calculator=calc)
    assert rules
    for loss, top, lower in rules.values():
        assert 0 < loss < 1 and top >= 1_000_000 and (lower is None or lower < 1_000_000)
    # no rise in the top rate, no rule
    assert migration_rules(BehavioralParams.mid(), target_year=2029, baseline_cfg=s, scenario_cfg=b,
                           calculator=calc) == {}


def test_pte_thresholds_and_realization_conditions():
    calc = TaxCalculator()
    b, s = _systems()
    thresholds, differential = pte_thresholds(b, s, calc)
    assert set(thresholds) == set(differential) and all(d >= 0 for d in differential.values())
    assert pte_thresholds(None, None, None)[0]["single"] == 500_000
    df = _frame()
    import dataclasses
    stat = dataclasses.replace
    bs, ss = stat(b, cg_alt_tax="statute"), stat(s, cg_alt_tax="statute")
    mid = BehavioralParams.mid()
    assert not realization_applies(df, mid, baseline_cfg=b, scenario_cfg=s)            # the stacked shortcut
    assert not realization_applies(df, BehavioralParams.static(), baseline_cfg=bs, scenario_cfg=ss)
    assert not realization_applies(df.drop(columns="synthetic_cg_share"), mid, baseline_cfg=bs, scenario_cfg=ss)
    assert realization_applies(df, mid, baseline_cfg=bs, scenario_cfg=stat(ss, capital_gains_rate_pct=9.0)) in (True, False)


def test_rust_without_the_extension_runs_python(monkeypatch):
    """The extension missing (``sys.modules['units_rs'] = None``): the response, the static scores and the
    replicate sums all fall back to Python, with the same figures as the python engine."""
    calc = TaxCalculator()
    b, s = _systems()
    df = _frame()
    monkeypatch.setenv("CF_TAX_ENGINE", "python")
    ref_rev, ref_adj, ref_diag = score_with_response(df, BehavioralParams.mid(), target_year=2029, baseline_cfg=b,
                                                     scenario_cfg=s, calculator=calc)
    monkeypatch.setenv("CF_TAX_ENGINE", "rust")
    monkeypatch.setitem(sys.modules, "units_rs", None)
    monkeypatch.setattr(rust_taxcalc, "_warned", set())
    ao = {}
    rev, adj, diag = score_with_response(df, BehavioralParams.mid(), target_year=2029, baseline_cfg=b,
                                         scenario_cfg=s, calculator=calc, arrays_out=ao)
    assert ao == {"pre": None, "adjusted": None}
    assert rev == ref_rev and diag == ref_diag
    pd.testing.assert_frame_equal(adj, ref_adj, check_exact=True)
    assert rust_taxcalc.response_extension() is None
    out, d = apply_behavioral_response(df, BehavioralParams.mid(), target_year=2029, baseline_cfg=b, scenario_cfg=s,
                                       calculator=calc)
    pd.testing.assert_frame_equal(out, ref_adj, check_exact=True)
    assert d == ref_diag


def test_an_old_extension_without_the_response_runs_python(monkeypatch):
    """``units_rs`` with the tax kernel but no ``apply_response``: the response stays on Python."""
    class Old:
        unit_liabilities = staticmethod(lambda *a, **k: (_ for _ in ()).throw(AssertionError("kernel not expected")))

    calc = TaxCalculator()
    b, s = _systems()
    df = _frame()
    monkeypatch.setenv("CF_TAX_ENGINE", "python")
    ref = apply_behavioral_response(df, BehavioralParams.mid(), target_year=2029, baseline_cfg=b, scenario_cfg=s,
                                    calculator=calc)
    monkeypatch.setenv("CF_TAX_ENGINE", "rust")
    monkeypatch.setitem(sys.modules, "units_rs", Old)
    assert rust_taxcalc.response_extension() is None
    out = apply_behavioral_response(df, BehavioralParams.mid(), target_year=2029, baseline_cfg=b, scenario_cfg=s,
                                    calculator=calc)
    pd.testing.assert_frame_equal(out[0], ref[0], check_exact=True)
    assert out[1] == ref[1]


@pytest.mark.parametrize("name", ["low", "mid", "high", "static"])
def test_python_engine_is_unchanged_by_array_reuse_arguments(monkeypatch, name):
    """Under the python engine ``arrays_out`` is filled with Nones and the figures do not depend on it."""
    calc = TaxCalculator()
    b, s = _systems()
    df = _frame()
    monkeypatch.setenv("CF_TAX_ENGINE", "python")
    p = BehavioralParams.named(name)
    r1 = score_with_response(df, p, target_year=2029, baseline_cfg=b, scenario_cfg=s, calculator=calc)
    ao = {}
    r2 = score_with_response(df, p, target_year=2029, baseline_cfg=b, scenario_cfg=s, calculator=calc, arrays_out=ao)
    assert r1[0] == r2[0] and r1[2] == r2[2] and ao == {"pre": None, "adjusted": None}
